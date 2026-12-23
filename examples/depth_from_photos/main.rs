//! Learn how far away everything is from three photos, by gradient descent.
//!
//! The photos are rendered here and show the same scene from three positions side by side. The
//! true depth is never used for learning. If a guess of the depth of the middle photo is right,
//! then moving the pixels of the other two photos accordingly rebuilds the middle one. The
//! difference between the rebuilt and the real photo flows back through `warp_frame_depth` into
//! the depth. This is how depth networks are trained on video without labels, with the network
//! left out.
//!
//! The learning is in `learner.rs`. The scene is made up, in `scene.rs`, so the true depth is
//! known and the result can be measured. Writes an animation (photo | learned depth | true
//! depth, near is bright):
//!
//! ```bash
//! cargo run --release --example depth_from_photos -- depth.gif
//! BURN_KORNIA_BACKEND=wgpu cargo run --release --features wgpu --example depth_from_photos
//! ```

#[path = "../common/mod.rs"]
mod common;
mod learner;
mod scene;

use burn::tensor::Tensor;
use common::select_base_device;
use image::codecs::gif::{GifEncoder, Repeat};
use image::{Delay, Frame, Rgba, RgbaImage};
use learner::{DepthLearner, STEPS};
use scene::{depth_color, error_percent, Scene, BASELINE, H, W};
use std::fs::File;

const GAP: usize = 8;

fn values<const D: usize>(t: Tensor<D>) -> Vec<f32> {
    t.into_data().try_to_vec::<f32>().expect("f32 values")
}

/// Lay out the photo and the two depth maps side by side.
fn draw(photo: &[f32], learned: &[f32], truth: &[f32]) -> RgbaImage {
    let size = ((3 * W + 2 * GAP) as u32, H as u32);
    let mut frame = RgbaImage::from_pixel(size.0, size.1, Rgba([0x0d, 0x11, 0x17, 0xff]));
    for y in 0..H {
        for x in 0..W {
            let i = y * W + x;
            let panels = [
                [0, 1, 2].map(|c| photo[c * H * W + i]),
                depth_color(learned[i]),
                depth_color(truth[i]),
            ];
            for (p, color) in panels.into_iter().enumerate() {
                let [r, g, b] = color.map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8);
                let out_x = (p * (W + GAP) + x) as u32;
                frame.put_pixel(out_x, y as u32, Rgba([r, g, b, 0xff]));
            }
        }
    }
    frame
}

fn main() {
    let path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "depth_from_photos.gif".to_string());

    let scene = Scene::default();
    let (left, _) = scene.photo(-BASELINE);
    let (middle, truth) = scene.photo(0.0);
    let (right, _) = scene.photo(BASELINE);
    let mut learner = DepthLearner::new([left, middle.clone(), right], &select_base_device());

    let mut gif = GifEncoder::new_with_speed(File::create(&path).expect("output file"), 10);
    gif.set_repeat(Repeat::Infinite).unwrap();
    for step in 0..=STEPS {
        let (loss, depth) = learner.step();
        let show_every = if step < 200 { 5 } else { 20 };
        if step % show_every == 0 {
            let learned = values(depth);
            let pause = if step == 0 || step == STEPS { 1500 } else { 60 };
            let frame = draw(&middle, &learned, &truth);
            let delay = Delay::from_numer_denom_ms(pause, 1);
            gif.encode_frame(Frame::from_parts(frame, 0, 0, delay))
                .unwrap();
            if step % 50 == 0 {
                let error = error_percent(&learned, &truth);
                let loss = loss.into_scalar::<f32>();
                println!("step {step:3}  loss {loss:.4}  average depth error {error:.1}%");
            }
        }
    }
    println!("wrote {path}");
}
