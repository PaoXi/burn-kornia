//! Learns the depth of a photo from two more photos of the same scene.

use crate::camera::{Cameras, Motion, Photos};
use crate::sweep::sweep;
use burn::tensor::activation::sigmoid;
use burn::tensor::{Device, Tensor, TensorData};
use burn_kornia::{
    depth_smoothness_loss, gaussian_blur2d, resize, ssim_map, warp_frame_depth, PaddingMode,
    WarpOptions,
};

/// The depth is a sum of maps from coarse to fine. Each is `2^level` times smaller than the
/// photo, and joins in after this many thirtieths of the steps.
const LEVELS: [(usize, usize); 5] = [(5, 0), (4, 4), (3, 8), (2, 13), (1, 18)];
/// Blur of the photos while the last of the active maps is the first, second, ...
const BLUR: [f32; 5] = [4.0, 2.5, 1.5, 0.8, 0.0];

/// What the learning starts from.
pub struct Start {
    photos: Photos,
    /// Of the left and the right photo.
    motions: [Motion; 2],
    /// Everything is nearly right already: use all maps and sharp photos from the first step, and
    /// learn small corrections of the motions too.
    refine: bool,
    /// For each pixel of the middle photo.
    inverse_depth: Vec<f32>,
    /// The smallest and the largest inverse depth that can be learned.
    range: [f32; 2],
    steps: usize,
    rate: f32,
    smoothness: f32,
    /// How much structure counts in the comparison of photos. The rest is color.
    structure: f32,
}

impl Start {
    /// The motions are known, and nothing about the depth: every pixel starts at 3.3 m.
    ///
    /// The start matters: gradient descent finds the nearest good match, so from much farther
    /// away the nearest sphere locks onto a wrong part of the photos.
    pub fn flat(photos: Photos, motions: [Motion; 2]) -> Self {
        Self {
            inverse_depth: vec![0.305; photos.height * photos.width],
            photos,
            motions,
            refine: false,
            range: [1.0 / 9.0, 1.0 / 1.2],
            steps: 300,
            rate: 0.04,
            smoothness: 0.07,
            structure: 0.85,
        }
    }

    /// Start from what [`find_cameras`](crate::camera::find_cameras) found, and from the depths
    /// that [`sweep`] finds with it.
    pub async fn found(mut photos: Photos, cameras: Cameras, device: &Device) -> Self {
        for (i, (gain, bias)) in [0, 2].into_iter().zip(cameras.brightness) {
            photos.pixels[i]
                .iter_mut()
                .for_each(|v| *v = (*v - bias) / gain);
        }
        let mut sorted = cameras.inverse_depth.clone();
        sorted.sort_by(f32::total_cmp);
        // The less the depth varies, the finer the steps, and the more a wrinkle matters.
        let relief = sorted[sorted.len() * 9 / 10] - sorted[sorted.len() / 10];
        let relief = relief.max(0.05);
        Self {
            inverse_depth: sweep(&photos, &cameras.motions, &cameras.inverse_depth, device).await,
            photos,
            motions: cameras.motions,
            refine: true,
            range: [0.02, 5.0],
            steps: 60,
            rate: 0.01 * relief,
            smoothness: 0.2 / relief,
            structure: 0.6,
        }
    }
}

/// Learned values, with the state of their Adam optimizer.
struct Learned<const D: usize> {
    start: usize,
    values: Tensor<D>,
    momentum: Tensor<D>,
    variance: Tensor<D>,
}

impl<const D: usize> Learned<D> {
    fn new(start: usize, shape: [usize; D], device: &Device) -> Self {
        let zeros = Tensor::zeros(shape, device);
        Self {
            start,
            values: zeros.clone(),
            momentum: zeros.clone(),
            variance: zeros,
        }
    }

    fn update(&mut self, gradient: Tensor<D>, step: usize, rate: f32) {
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
    /// `[1, 3, 3]`, before the correction.
    rotation: Tensor<3>,
    /// `[1, 3, 1]`, before the correction.
    translation: Tensor<3>,
    /// Correction of the motion: a turn, then a shift. Stays zero if it is not learned.
    correction: Learned<1>,
}

pub struct DepthLearner {
    device: Device,
    size: (usize, usize),
    middle: Tensor<4>,
    neighbors: [Neighbor; 2],
    camera: Tensor<3>,
    correct_motions: bool,
    /// The depth before anything is learned, as input of the sigmoid.
    start: Tensor<4>,
    range: [f32; 2],
    levels: Vec<Learned<4>>,
    step: usize,
    steps: usize,
    rate: f32,
    smoothness: f32,
    structure: f32,
}

impl DepthLearner {
    pub fn new(start: &Start, base: &Device) -> Self {
        let device = base.clone().autodiff();
        let (h, w) = (start.photos.height, start.photos.width);
        let image = |i: usize| {
            let data = TensorData::new(start.photos.pixels[i].clone(), [1, 3, h, w]);
            Tensor::from_data(data, &device)
        };
        let neighbor = |photo: usize, motion: &Motion| {
            let rotation: Vec<f32> = motion
                .rotation
                .iter()
                .flatten()
                .map(|v| *v as f32)
                .collect();
            let translation = motion.translation.map(|v| v as f32).to_vec();
            Neighbor {
                photo: image(photo),
                rotation: Tensor::from_data(TensorData::new(rotation, [1, 3, 3]), &device),
                translation: Tensor::from_data(TensorData::new(translation, [1, 3, 1]), &device),
                correction: Learned::new(0, [6], base),
            }
        };
        let [low, high] = start.range;
        let inverse_depth = start.inverse_depth.iter().map(|d| {
            let part = ((d - low) / (high - low)).clamp(0.002, 0.95);
            (part / (1.0 - part)).ln()
        });
        let inverse_depth = TensorData::new(inverse_depth.collect::<Vec<f32>>(), [1, 1, h, w]);
        let focal = start.photos.focal;
        Self {
            middle: image(1),
            neighbors: [
                neighbor(0, &start.motions[0]),
                neighbor(2, &start.motions[1]),
            ],
            camera: Tensor::from_floats(
                [[
                    [focal, 0.0, (w - 1) as f32 / 2.0],
                    [0.0, focal, (h - 1) as f32 / 2.0],
                    [0.0, 0.0, 1.0],
                ]],
                &device,
            ),
            correct_motions: start.refine,
            start: Tensor::from_data(inverse_depth, &device),
            range: start.range,
            levels: LEVELS
                .map(|(level, part)| {
                    let shape = [1, 1, h.div_ceil(1 << level), w.div_ceil(1 << level)];
                    let part = if start.refine { 0 } else { part };
                    Learned::new(start.steps * part / 30, shape, base)
                })
                .into(),
            step: 0,
            steps: start.steps,
            rate: start.rate,
            smoothness: start.smoothness,
            structure: start.structure,
            size: (h, w),
            device,
        }
    }

    /// Number of optimization steps.
    pub fn steps(&self) -> usize {
        self.steps
    }

    /// Run one step of Adam. Returns the loss and the `[1, 1, H, W]` depth it started from.
    pub fn step(&mut self) -> (Tensor<1>, Tensor<4>) {
        let (h, w) = self.size;
        let active = self.levels.iter().filter(|l| l.start <= self.step).count();
        let maps: Vec<Tensor<4>> = self.levels[..active]
            .iter()
            .map(|l| Tensor::from_inner(l.values.clone()).require_grad())
            .collect();
        let sum = maps
            .iter()
            .map(|map| resize(map.clone(), (h, w), WarpOptions::new()))
            .fold(self.start.clone(), |a, b| a + b);
        // Learn inverse depth: the shift between two photos is proportional to it.
        let [low, high] = self.range;
        let inverse_depth = sigmoid(sum) * (high - low) + low;
        let depth = inverse_depth.clone().recip();
        let corrections = self.neighbors.each_ref().map(|neighbor| {
            let correction = Tensor::from_inner(neighbor.correction.values.clone());
            if self.correct_motions {
                correction.require_grad()
            } else {
                correction
            }
        });

        // Compare blurred photos first, so that large shifts have a gradient to follow.
        let sigma = BLUR[active - 1];
        let target = blur(self.middle.clone(), sigma);
        // What one side camera cannot see, the other usually can: keep the better match, and
        // never use a photo where the pixel falls outside of it.
        let [left, right] = [0, 1].map(|i| {
            let neighbor = &self.neighbors[i];
            let motion = if self.correct_motions {
                corrected(neighbor, corrections[i].clone())
            } else {
                matrix(neighbor.rotation.clone(), neighbor.translation.clone())
            };
            let warp = |image, padding| {
                let camera = self.camera.clone();
                warp_frame_depth(image, depth.clone(), motion.clone(), camera, padding)
            };
            let rebuilt = warp(blur(neighbor.photo.clone(), sigma), PaddingMode::Border);
            let ones = Tensor::ones([1, 1, h, w], &self.device);
            let inside = warp(ones, PaddingMode::Zeros).detach();
            let structure = (ssim_map(rebuilt.clone(), target.clone(), 7, 1.5).neg() + 1.0) * 0.5;
            let color = (rebuilt - target.clone()).abs();
            let difference = structure * self.structure + color * (1.0 - self.structure);
            difference.mean_dim(1) + (inside.neg() + 1.0)
        });
        let smoothness = depth_smoothness_loss(inverse_depth, self.middle.clone() * 10.0);
        let loss = left.min_pair(right).mean() + smoothness * self.smoothness;

        let progress = self.step as f32 / self.steps as f32;
        let slowdown = (1.0 + (std::f32::consts::PI * progress).cos()) / 2.0;
        let gradients = loss.backward();
        for (level, map) in self.levels.iter_mut().zip(&maps) {
            let gradient = map.grad(&gradients).expect("gradient");
            level.update(gradient, self.step, self.rate * slowdown);
        }
        if self.correct_motions {
            for (neighbor, correction) in self.neighbors.iter_mut().zip(&corrections) {
                let gradient = correction.grad(&gradients).expect("gradient");
                neighbor
                    .correction
                    .update(gradient, self.step, 3e-4 * slowdown);
            }
        }
        self.step += 1;
        (loss.inner(), depth.inner())
    }
}

/// `[1, 4, 4]` motion from a `[1, 3, 3]` rotation and a `[1, 3, 1]` translation.
fn matrix(rotation: Tensor<3>, translation: Tensor<3>) -> Tensor<3> {
    let last = Tensor::from_floats([[[0.0, 0.0, 0.0, 1.0]]], &rotation.device());
    Tensor::cat(vec![Tensor::cat(vec![rotation, translation], 2), last], 1)
}

/// The motion of a neighbor, turned and shifted by a small correction.
fn corrected(neighbor: &Neighbor, correction: Tensor<1>) -> Tensor<3> {
    let device = correction.device();
    let correction = correction.reshape([1, 6, 1]);
    let turn = |i: usize| correction.clone().slice_dim(1, i..i + 1);
    let zero = || Tensor::<3>::zeros([1, 1, 1], &device);
    let rows = [
        vec![zero(), -turn(2), turn(1)],
        vec![turn(2), zero(), -turn(0)],
        vec![-turn(1), turn(0), zero()],
    ];
    let k = Tensor::cat(rows.map(|row| Tensor::cat(row, 2)).to_vec(), 1);
    // The first terms of the series of a rotation. The next one would be about 1e-6 here.
    let turned = neighbor.rotation.clone() + k.clone().matmul(neighbor.rotation.clone());
    let twice = k.clone().matmul(k.matmul(neighbor.rotation.clone())) * 0.5;
    let shift = correction.slice_dim(1, 3..6);
    matrix(turned + twice, neighbor.translation.clone() + shift)
}

fn blur(image: Tensor<4>, sigma: f32) -> Tensor<4> {
    if sigma == 0.0 {
        return image;
    }
    let kernel = 2 * (2.5 * sigma).ceil() as usize + 1;
    gaussian_blur2d(image, (kernel, kernel), (sigma, sigma), PaddingMode::Border)
}
