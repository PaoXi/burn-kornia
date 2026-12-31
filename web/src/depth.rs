//! Browser version of `examples/depth_from_photos`: learns the depth of a scene from three
//! photos of it, with the same code as the example.

use crate::camera::{find_cameras, Photos};
use crate::learner::{DepthLearner, Start};
use crate::scene::{depth_color, depth_colors, error_percent, side_by_side, Scene, FOCAL, H, W};
use burn::tensor::{Device, Tensor};

/// Three photos, and the depth learned so far.
pub struct DepthFromPhotos {
    device: Device,
    photos: Photos,
    /// Only known for rendered scenes.
    truth: Option<Vec<f32>>,
    start: Start,
    learner: DepthLearner,
    step: usize,
    loss: f32,
    depth: Vec<f32>,
}

impl DepthFromPhotos {
    pub fn new(scene: &Scene, device: Device) -> Self {
        let motions = side_by_side();
        let [left, right] = motions.map(|motion| scene.photo_from(&motion).0);
        let (middle, truth) = scene.photo();
        let photos = Photos {
            pixels: [left, middle, right],
            height: H,
            width: W,
            focal: FOCAL,
        };
        let start = Start::flat(photos.clone(), motions);
        Self::from_start(photos, Some(truth), start, device)
    }

    fn from_start(photos: Photos, truth: Option<Vec<f32>>, start: Start, device: Device) -> Self {
        Self {
            learner: DepthLearner::new(&start, &device),
            device,
            photos,
            truth,
            start,
            step: 0,
            loss: f32::NAN,
            depth: Vec::new(),
        }
    }

    /// Take photos of another scene.
    pub fn set_scene(&mut self, scene: &Scene) {
        *self = Self::new(scene, self.device.clone());
    }

    /// Use other photos. This finds out how the camera moved between them.
    ///
    /// # Errors
    /// Returns a message for the visitor if that is not possible, and keeps the old photos.
    pub async fn set_photos(&mut self, photos: Photos) -> Result<(), String> {
        let cameras = find_cameras(&photos, &self.device).await?;
        let start = Start::found(photos.clone(), cameras, &self.device).await;
        *self = Self::from_start(photos, None, start, self.device.clone());
        Ok(())
    }

    /// Forget the learned depth.
    pub fn restart(&mut self) {
        self.learner = DepthLearner::new(&self.start, &self.device);
        self.step = 0;
    }

    /// Run `count` steps, then read the depth that the last one started from. Returns whether
    /// there are steps left.
    pub async fn advance(&mut self, count: usize) -> bool {
        for i in 1..=count {
            let (loss, depth) = self.learner.step();
            self.step += 1;
            let last = self.step > self.steps();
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

    /// Number of optimization steps.
    pub fn steps(&self) -> usize {
        self.learner.steps()
    }

    pub fn photos(&self) -> &Photos {
        &self.photos
    }

    /// The learned `[H, W]` depth; empty before the first step.
    pub fn depth(&self) -> &[f32] {
        &self.depth
    }

    pub fn loss(&self) -> f32 {
        self.loss
    }

    /// Average error of the learned depth, in percent, if the true depth is known.
    pub fn error(&self) -> Option<f32> {
        let truth = self.truth.as_ref()?;
        Some(error_percent(&self.depth, truth))
    }

    /// Colors of the learned depth.
    pub fn depth_colors(&self) -> Vec<[f32; 3]> {
        match self.truth {
            Some(_) => self.depth.iter().map(|d| depth_color(*d)).collect(),
            None => depth_colors(&self.depth),
        }
    }

    /// Colors of the true depth, if it is known.
    pub fn truth_colors(&self) -> Option<Vec<[f32; 3]>> {
        let truth = self.truth.as_ref()?;
        Some(truth.iter().map(|d| depth_color(*d)).collect())
    }
}
