//! JavaScript bindings.

use crate::camera::Photos;
use crate::scene::Scene;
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

    /// Use three photos of the visitor, from left to right. They come as `width * height` RGBA
    /// pixels each, one after the other, in the size that [`Self::fit`] gives.
    ///
    /// Fails with a message for the visitor if the photos do not go together.
    pub async fn use_photos(
        &mut self,
        rgba: Vec<u8>,
        width: usize,
        height: usize,
    ) -> Result<(), JsError> {
        let size = 4 * width * height;
        if size == 0 || rgba.len() != 3 * size {
            return Err(JsError::new("Three photos of the same size are needed."));
        }
        let planes = |photo: &[u8]| {
            (0..3)
                .flat_map(|c| photo.chunks(4).map(move |pixel| pixel[c] as f32 / 255.0))
                .collect()
        };
        let photos = Photos {
            pixels: [0, 1, 2].map(|i| planes(&rgba[i * size..(i + 1) * size])),
            height,
            width,
            focal: Photos::phone_focal(width, height),
        };
        let result = self.0.set_photos(photos).await;
        result.map_err(|message| JsError::new(&message))
    }

    /// Width and height to which photos of this shape should be scaled.
    pub fn fit(width: usize, height: usize) -> Vec<usize> {
        let (width, height) = Photos::fit(width, height);
        vec![width, height]
    }

    /// RGBA pixels of the left (0), middle (1) or right (2) photo.
    pub fn photo(&self, index: usize) -> Vec<u8> {
        rgba(&self.0.photos().pixels[index])
    }

    /// The learned depth, row by row. In meters for a rendered scene. The size of a scene in
    /// photos is not known; there, a typical depth is 1.
    pub fn depth(&self) -> Vec<f32> {
        self.0.depth().to_vec()
    }

    /// RGBA pixels that show the learned depth.
    pub fn depth_image(&self) -> Vec<u8> {
        depth_rgba(self.0.depth_colors())
    }

    /// RGBA pixels that show the true depth, if it is known.
    pub fn truth_image(&self) -> Option<Vec<u8>> {
        self.0.truth_colors().map(depth_rgba)
    }

    /// Average error of the learned depth in percent, if the true depth is known.
    pub fn error(&self) -> Option<f32> {
        self.0.error()
    }

    pub fn loss(&self) -> f32 {
        self.0.loss()
    }

    pub fn width(&self) -> usize {
        self.0.photos().width
    }

    pub fn height(&self) -> usize {
        self.0.photos().height
    }

    /// Focal length of the camera in pixels.
    pub fn focal(&self) -> f32 {
        self.0.photos().focal
    }

    pub fn steps(&self) -> usize {
        self.0.steps()
    }
}

fn depth_rgba(colors: Vec<[f32; 3]>) -> Vec<u8> {
    colors
        .into_iter()
        .flat_map(|color| {
            let [r, g, b] = color.map(|v| (v * 255.0).round() as u8);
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
