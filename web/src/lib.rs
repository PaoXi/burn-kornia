//! Two browser demos.
//!
//! [`Straighten`] is the browser version of `examples/straighten.rs`: the visitor tilts a card
//! by dragging its corners, and gradient descent learns the perspective transform that undoes
//! the tilt. [`DepthFromPhotos`] is `examples/depth_from_photos`: it learns the depth of a scene,
//! or of three photos from the visitor.
//!
//! Both also run natively, which is how `tests/converges.rs` checks them. The JavaScript
//! bindings are in `browser`.

#[cfg(target_family = "wasm")]
mod browser;
#[path = "../../examples/depth_from_photos/camera.rs"]
pub mod camera;
mod depth;
#[path = "../../examples/depth_from_photos/learner.rs"]
mod learner;
#[path = "../../examples/depth_from_photos/scene.rs"]
pub mod scene;
#[path = "../../examples/depth_from_photos/sweep.rs"]
mod sweep;

pub use depth::DepthFromPhotos;

use burn::tensor::{Device, Tensor, TensorData};
use burn_kornia::{
    gaussian_blur2d, get_perspective_transform, photometric_loss, resize, warp_perspective,
    PaddingMode, PhotometricLossConfig, WarpOptions,
};

/// Width and height of the card image and of its tilted copy.
pub const SOURCE: usize = 512;
/// Width and height of the learned output.
pub const SIZE: usize = 256;
/// Number of optimization steps.
pub const STEPS: usize = 240;

/// Corners of the card in `assets/card.png`, which has a margin around it. Normalized `(x, y)`
/// pairs, clockwise from the top left.
pub const CARD: [f32; 8] = [-0.656, -0.75, 0.656, -0.75, 0.656, 0.75, -0.656, 0.75];
const IDENTITY: [f32; 8] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];

/// A tilted card, and the state of the optimization that straightens it.
pub struct Straighten {
    device: Device,
    card: Tensor<4>,
    target: Tensor<4>,
    tilted: Tensor<4>,
    /// The learned 3x3 matrix without its last entry, which is 1.
    params: [f32; 8],
    momentum: [f32; 8],
    variance: [f32; 8],
    step: usize,
    loss: f32,
    output: Vec<f32>,
}

impl Straighten {
    /// Start from the pixels of the card: `SOURCE * SOURCE` RGBA values.
    pub fn new(rgba: &[u8], device: Device) -> Self {
        assert_eq!(rgba.len(), 4 * SOURCE * SOURCE, "size of the card image");
        let planes: Vec<f32> = (0..3)
            .flat_map(|c| rgba.chunks(4).map(move |pixel| pixel[c] as f32 / 255.0))
            .collect();
        let device = device.autodiff();
        let card = Tensor::from_data(TensorData::new(planes, [1, 3, SOURCE, SOURCE]), &device);
        Self {
            target: resize(card.clone(), (SIZE, SIZE), WarpOptions::new()),
            tilted: card.clone(),
            card,
            params: IDENTITY,
            momentum: [0.0; 8],
            variance: [0.0; 8],
            step: 0,
            loss: f32::NAN,
            output: Vec::new(),
            device,
        }
    }

    /// Tilt the card so that its corners land on `corners`, `(x, y)` pairs in `[-1, 1]`
    /// clockwise from the top left, and restart the optimization.
    pub fn tilt(&mut self, corners: [f32; 8]) {
        let points = |p: [f32; 8]| Tensor::<1>::from_floats(p, &self.device).reshape([1, 4, 2]);
        let to_card = get_perspective_transform(points(corners), points(CARD));
        self.tilted = warp_perspective(self.card.clone(), to_card, (SOURCE, SOURCE), options());
        self.params = IDENTITY;
        self.momentum = [0.0; 8];
        self.variance = [0.0; 8];
        self.step = 0;
        self.loss = f32::NAN;
    }

    /// Pixels of the tilted card, `[3, SOURCE, SOURCE]`.
    pub async fn tilted(&self) -> Vec<f32> {
        read(self.tilted.clone().reshape([-1])).await
    }

    /// Run one step of Adam and keep the image it started from in [`output`](Self::output).
    /// Returns whether there are steps left.
    pub async fn step(&mut self) -> bool {
        let params = Tensor::<1>::from_floats(self.params, &self.device).require_grad();
        let one = Tensor::<1>::from_floats([1.0], &self.device);
        let matrix = Tensor::cat(vec![params.clone(), one], 0).reshape([1, 3, 3]);
        let warped = warp_perspective(self.tilted.clone(), matrix, (SIZE, SIZE), options());

        let sigma = blur_sigma(self.step);
        let kernel = 2 * (2.0 * sigma).ceil() as usize + 1;
        let blur = |x| gaussian_blur2d(x, (kernel, kernel), (sigma, sigma), PaddingMode::Border);
        let loss = photometric_loss(
            blur(warped.clone()),
            blur(self.target.clone()),
            PhotometricLossConfig::default(),
        );
        let gradient = params.grad(&loss.backward()).expect("gradient");

        // One read instead of three: each one waits for the GPU.
        let warped = warped.inner().reshape([-1]);
        let mut values = read(Tensor::cat(vec![loss.inner(), gradient, warped], 0)).await;
        self.output = values.split_off(9);
        self.loss = values[0];
        self.adam(&values[1..]);
        self.step += 1;
        self.step < STEPS
    }

    fn adam(&mut self, gradient: &[f32]) {
        let t = (self.step + 1) as i32;
        let progress = self.step as f32 / STEPS as f32;
        let rate = 0.015 * 0.5 * (1.0 + (std::f32::consts::PI * progress).cos());
        for i in 0..8 {
            let g = gradient[i];
            self.momentum[i] = 0.9 * self.momentum[i] + 0.1 * g;
            self.variance[i] = 0.999 * self.variance[i] + 0.001 * g * g;
            let m = self.momentum[i] / (1.0 - 0.9f32.powi(t));
            let v = self.variance[i] / (1.0 - 0.999f32.powi(t));
            self.params[i] -= rate * m / (v.sqrt() + 1e-8);
        }
    }

    /// Pixels of the last output, `[3, SIZE, SIZE]`; empty before the first step.
    pub fn output(&self) -> &[f32] {
        &self.output
    }

    /// Loss of the last step.
    pub fn loss(&self) -> f32 {
        self.loss
    }

    /// The learned matrix without its last entry, which is 1.
    pub fn matrix(&self) -> [f32; 8] {
        self.params
    }

    /// Where the learned matrix expects the corners of the card in the tilted image. Equal to
    /// the corners passed to [`tilt`](Self::tilt) when the output is straight.
    pub fn corners(&self) -> [f32; 8] {
        project(self.params, CARD)
    }
}

/// Apply a 3x3 matrix (last entry 1) to four points.
fn project(m: [f32; 8], points: [f32; 8]) -> [f32; 8] {
    let mut out = [0.0; 8];
    for i in 0..4 {
        let (x, y) = (points[2 * i], points[2 * i + 1]);
        let w = m[6] * x + m[7] * y + 1.0;
        out[2 * i] = (m[0] * x + m[1] * y + m[2]) / w;
        out[2 * i + 1] = (m[3] * x + m[4] * y + m[5]) / w;
    }
    out
}

fn options() -> WarpOptions {
    WarpOptions::new().with_padding(PaddingMode::Border)
}

/// Blur schedule: large structures first, then details.
fn blur_sigma(step: usize) -> f32 {
    match step {
        0..=79 => 6.0,
        80..=139 => 3.0,
        _ => 1.0,
    }
}

async fn read(tensor: Tensor<1>) -> Vec<f32> {
    let data = tensor.into_data_async().await.expect("read from the GPU");
    data.try_to_vec::<f32>().expect("f32 values")
}
