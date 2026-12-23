//! Browser version of `examples/depth_from_photos`: learns the depth of a scene from three
//! photos of it, with the same code as the example.

use crate::learner::{DepthLearner, STEPS};
use crate::scene::{error_percent, Scene, BASELINE};
use burn::tensor::{Device, Tensor};

/// A scene, its photos, and the depth learned so far.
pub struct DepthFromPhotos {
    device: Device,
    /// Taken from the left, the middle and the right, `[3, H, W]` each.
    photos: [Vec<f32>; 3],
    truth: Vec<f32>,
    learner: DepthLearner,
    step: usize,
    loss: f32,
    depth: Vec<f32>,
}

impl DepthFromPhotos {
    /// Number of optimization steps.
    pub const STEPS: usize = STEPS;

    pub fn new(scene: &Scene, device: Device) -> Self {
        let (middle, truth) = scene.photo(0.0);
        let photos = [scene.photo(-BASELINE).0, middle, scene.photo(BASELINE).0];
        Self {
            learner: DepthLearner::new(photos.clone(), &device),
            device,
            photos,
            truth,
            step: 0,
            loss: f32::NAN,
            depth: Vec::new(),
        }
    }

    /// Take photos of another scene.
    pub fn set_scene(&mut self, scene: &Scene) {
        *self = Self::new(scene, self.device.clone());
    }

    /// Forget the learned depth.
    pub fn restart(&mut self) {
        self.learner = DepthLearner::new(self.photos.clone(), &self.device);
        self.step = 0;
    }

    /// Run `count` steps, then read the depth that the last one started from. Returns whether
    /// there are steps left.
    pub async fn advance(&mut self, count: usize) -> bool {
        for i in 1..=count {
            let (loss, depth) = self.learner.step();
            self.step += 1;
            let last = self.step > STEPS;
            if i == count || last {
                // One read instead of two: each one waits for the GPU.
                let mut values = crate::read(Tensor::cat(vec![loss, depth.reshape([-1])], 0)).await;
                self.depth = values.split_off(1);
                self.loss = values[0];
            }
            if last {
                return false;
            }
        }
        true
    }

    pub fn photos(&self) -> &[Vec<f32>; 3] {
        &self.photos
    }

    /// The learned `[H, W]` depth; empty before the first step.
    pub fn depth(&self) -> &[f32] {
        &self.depth
    }

    pub fn truth(&self) -> &[f32] {
        &self.truth
    }

    pub fn loss(&self) -> f32 {
        self.loss
    }

    /// Average error of the learned depth, in percent.
    pub fn error(&self) -> f32 {
        error_percent(&self.depth, &self.truth)
    }
}
