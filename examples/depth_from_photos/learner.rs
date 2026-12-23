//! Learns the depth of a photo from two more photos of the same scene.

use crate::scene::{BASELINE, FOCAL, H, W};
use burn::tensor::activation::sigmoid;
use burn::tensor::{Device, Tensor, TensorData};
use burn_kornia::{
    depth_smoothness_loss, gaussian_blur2d, resize, ssim_map, warp_frame_depth, PaddingMode,
    WarpOptions,
};

/// Number of optimization steps.
pub const STEPS: usize = 300;
/// Range of depths that can be learned.
const NEAR: f32 = 1.2;
const FAR: f32 = 9.0;
/// Every pixel starts at about 3.3 m. The start matters: gradient descent finds the nearest good
/// match, so from much farther away the nearest sphere locks onto a wrong part of the photos.
const START: f32 = -1.0;
/// The depth is a sum of maps from coarse to fine. Each is `2^level` times smaller than the
/// photo, and joins in at its step.
const LEVELS: [(usize, usize); 5] = [(5, 0), (4, 40), (3, 80), (2, 130), (1, 180)];

/// One learned map, with the state of its Adam optimizer.
struct Level {
    start: usize,
    values: Tensor<4>,
    momentum: Tensor<4>,
    variance: Tensor<4>,
}

impl Level {
    fn new((level, start): (usize, usize), device: &Device) -> Self {
        let zeros = Tensor::zeros(
            [1, 1, H.div_ceil(1 << level), W.div_ceil(1 << level)],
            device,
        );
        Self {
            start,
            values: zeros.clone(),
            momentum: zeros.clone(),
            variance: zeros,
        }
    }

    fn update(&mut self, gradient: Tensor<4>, step: usize, rate: f32) {
        let t = (step - self.start + 1) as i32;
        self.momentum = self.momentum.clone() * 0.9 + gradient.clone() * 0.1;
        self.variance = self.variance.clone() * 0.99 + gradient.square() * 0.01;
        let momentum = self.momentum.clone() / (1.0 - 0.9f32.powi(t));
        let variance = self.variance.clone() / (1.0 - 0.99f32.powi(t));
        self.values = self.values.clone() - momentum * rate / (variance.sqrt() + 1e-8);
    }
}

/// A photo next to the one whose depth is learned.
struct Neighbor {
    photo: Tensor<4>,
    /// Takes points from the middle camera's frame to this camera's frame.
    motion: Tensor<3>,
}

pub struct DepthLearner {
    device: Device,
    middle: Tensor<4>,
    neighbors: [Neighbor; 2],
    camera: Tensor<3>,
    levels: Vec<Level>,
    step: usize,
}

impl DepthLearner {
    /// Start from the `[3, H, W]` pixels of the left, the middle and the right photo.
    pub fn new([left, middle, right]: [Vec<f32>; 3], base: &Device) -> Self {
        let device = base.clone().autodiff();
        let image = |pixels| Tensor::from_data(TensorData::new(pixels, [1, 3, H, W]), &device);
        let neighbor = |pixels, camera_x: f32| Neighbor {
            photo: image(pixels),
            // A point at `p` in the middle camera's frame is at `p - camera_x` in this one's.
            motion: Tensor::from_floats(
                [[
                    [1.0, 0.0, 0.0, -camera_x],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                ]],
                &device,
            ),
        };
        Self {
            middle: image(middle),
            neighbors: [neighbor(left, -BASELINE), neighbor(right, BASELINE)],
            camera: Tensor::from_floats(
                [[
                    [FOCAL, 0.0, (W - 1) as f32 / 2.0],
                    [0.0, FOCAL, (H - 1) as f32 / 2.0],
                    [0.0, 0.0, 1.0],
                ]],
                &device,
            ),
            levels: LEVELS.map(|level| Level::new(level, base)).into(),
            step: 0,
            device,
        }
    }

    /// Run one step of Adam. Returns the loss and the `[1, 1, H, W]` depth it started from.
    pub fn step(&mut self) -> (Tensor<1>, Tensor<4>) {
        let active = self.levels.iter().filter(|l| l.start <= self.step).count();
        let maps: Vec<Tensor<4>> = self.levels[..active]
            .iter()
            .map(|l| Tensor::from_inner(l.values.clone()).require_grad())
            .collect();
        let sum = maps
            .iter()
            .map(|map| resize(map.clone(), (H, W), WarpOptions::new()))
            .reduce(|a, b| a + b)
            .expect("at least one level");
        // Learn inverse depth: the shift between two photos is proportional to it.
        let inverse_depth = sigmoid(sum + START) * (1.0 / NEAR - 1.0 / FAR) + 1.0 / FAR;
        let depth = inverse_depth.clone().recip();

        // Compare blurred photos first, so that large shifts have a gradient to follow.
        let sigma = [4.0, 2.5, 1.5, 0.8, 0.0][active - 1];
        let target = blur(self.middle.clone(), sigma);
        // What one side camera cannot see, the other usually can: keep the better match, and
        // never use a photo where the pixel falls outside of it.
        let [left, right] = self.neighbors.each_ref().map(|neighbor| {
            let warp = |image, padding| {
                let (motion, camera) = (neighbor.motion.clone(), self.camera.clone());
                warp_frame_depth(image, depth.clone(), motion, camera, padding)
            };
            let rebuilt = warp(blur(neighbor.photo.clone(), sigma), PaddingMode::Border);
            let ones = Tensor::ones([1, 1, H, W], &self.device);
            let inside = warp(ones, PaddingMode::Zeros).detach();
            let structure = ssim_map(rebuilt.clone(), target.clone(), 7, 1.5);
            let color = (rebuilt - target.clone()).abs();
            let difference = ((structure.neg() + 1.0) * 0.425 + color * 0.15).mean_dim(1);
            difference + (inside.neg() + 1.0)
        });
        let average = inverse_depth.clone().mean().detach().reshape([1, 1, 1, 1]);
        let smoothness = depth_smoothness_loss(inverse_depth / average, self.middle.clone() * 10.0);
        let loss = left.min_pair(right).mean() + smoothness * 0.02;

        let progress = self.step as f32 / STEPS as f32;
        let rate = 0.04 * (1.0 + (std::f32::consts::PI * progress).cos()) / 2.0;
        let gradients = loss.backward();
        for (level, map) in self.levels.iter_mut().zip(&maps) {
            level.update(map.grad(&gradients).expect("gradient"), self.step, rate);
        }
        self.step += 1;
        (loss.inner(), depth.inner())
    }
}

fn blur(image: Tensor<4>, sigma: f32) -> Tensor<4> {
    if sigma == 0.0 {
        return image;
    }
    let kernel = 2 * (2.5 * sigma).ceil() as usize + 1;
    gaussian_blur2d(image, (kernel, kernel), (sigma, sigma), PaddingMode::Border)
}
