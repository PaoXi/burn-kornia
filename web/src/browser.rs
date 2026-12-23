//! JavaScript bindings.

use crate::scene::{depth_color, Scene, FOCAL, H, W};
use crate::{DepthFromPhotos, Straighten, SIZE, SOURCE, STEPS};
use burn::tensor::Device;
use wasm_bindgen::prelude::*;

extern "C" {
    fn __wasm_call_ctors();
}

/// Runs once, when the module is loaded.
///
/// Burn's shader compiler registers its parts in static constructors. Unless the program calls
/// them itself, the linker makes every call from JavaScript run all of them again, and a single
/// optimization step makes thousands of such calls: it then takes over a second.
#[wasm_bindgen(start)]
fn run_constructors() {
    // SAFETY: provided by the linker, and called only here, before anything else runs.
    unsafe { __wasm_call_ctors() };
}

/// The card demo, as seen from JavaScript. Await each call before making the next one.
#[wasm_bindgen]
pub struct Demo(Straighten);

#[wasm_bindgen]
impl Demo {
    /// Connect to the GPU and upload the card, `source() * source()` RGBA pixels.
    pub async fn start(card: Vec<u8>) -> Result<Demo, JsError> {
        console_error_panic_hook::set_once();
        let device = Device::wgpu_options().init_async().await?;
        Ok(Demo(Straighten::new(&card, device)))
    }

    /// Tilt the card and return its RGBA pixels.
    pub async fn tilt(&mut self, corners: Vec<f32>) -> Result<Vec<u8>, JsError> {
        self.0.tilt(corners.as_slice().try_into()?);
        Ok(rgba(&self.0.tilted().await))
    }

    /// Run one optimization step. Returns whether there are steps left.
    pub async fn step(&mut self) -> bool {
        self.0.step().await
    }

    /// RGBA pixels of the last output.
    pub fn output(&self) -> Vec<u8> {
        rgba(self.0.output())
    }

    pub fn loss(&self) -> f32 {
        self.0.loss()
    }

    pub fn matrix(&self) -> Vec<f32> {
        self.0.matrix().to_vec()
    }

    pub fn corners(&self) -> Vec<f32> {
        self.0.corners().to_vec()
    }

    pub fn source() -> usize {
        SOURCE
    }

    pub fn size() -> usize {
        SIZE
    }

    pub fn steps() -> usize {
        STEPS
    }
}

/// The depth demo, as seen from JavaScript. Await each call before making the next one.
#[wasm_bindgen]
pub struct DepthDemo(DepthFromPhotos);

#[wasm_bindgen]
impl DepthDemo {
    /// Connect to the GPU and take the photos of the first scene.
    pub async fn start() -> Result<DepthDemo, JsError> {
        console_error_panic_hook::set_once();
        let device = Device::wgpu_options().init_async().await?;
        Ok(DepthDemo(DepthFromPhotos::new(&Scene::default(), device)))
    }

    /// Take photos of a random scene. The same seed always gives the same scene.
    pub fn random_scene(&mut self, seed: u32) {
        self.0.set_scene(&Scene::random(seed));
    }

    pub fn restart(&mut self) {
        self.0.restart();
    }

    /// Run some optimization steps. Returns whether there are steps left.
    pub async fn advance(&mut self, count: usize) -> bool {
        self.0.advance(count).await
    }

    /// RGBA pixels of the left (0), middle (1) or right (2) photo.
    pub fn photo(&self, index: usize) -> Vec<u8> {
        rgba(&self.0.photos()[index])
    }

    /// The learned depth in meters, row by row.
    pub fn depth(&self) -> Vec<f32> {
        self.0.depth().to_vec()
    }

    /// RGBA pixels that show the learned depth.
    pub fn depth_image(&self) -> Vec<u8> {
        depth_rgba(self.0.depth())
    }

    /// RGBA pixels that show the true depth.
    pub fn truth_image(&self) -> Vec<u8> {
        depth_rgba(self.0.truth())
    }

    /// Average error of the learned depth, in percent.
    pub fn error(&self) -> f32 {
        self.0.error()
    }

    pub fn loss(&self) -> f32 {
        self.0.loss()
    }

    pub fn width() -> usize {
        W
    }

    pub fn height() -> usize {
        H
    }

    /// Focal length of the camera in pixels.
    pub fn focal() -> f32 {
        FOCAL
    }

    pub fn steps() -> usize {
        DepthFromPhotos::STEPS
    }
}

fn depth_rgba(depth: &[f32]) -> Vec<u8> {
    depth
        .iter()
        .flat_map(|d| {
            let [r, g, b] = depth_color(*d).map(|v| (v * 255.0).round() as u8);
            [r, g, b, 255]
        })
        .collect()
}

/// Planar `[3, H, W]` values in `[0, 1]` to RGBA bytes.
fn rgba(planes: &[f32]) -> Vec<u8> {
    let n = planes.len() / 3;
    let byte = |c: usize, i: usize| (planes[c * n + i].clamp(0.0, 1.0) * 255.0).round() as u8;
    (0..n)
        .flat_map(|i| [byte(0, i), byte(1, i), byte(2, i), 255])
        .collect()
}
