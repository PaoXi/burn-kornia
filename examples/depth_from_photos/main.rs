//! Learn how far away everything is from three photos, by gradient descent.
//!
//! If a guess of the depth of the middle photo is right, then moving the pixels of the other two
//! photos accordingly rebuilds the middle one. The difference between the rebuilt and the real
//! photo flows back through `warp_frame_depth` into the depth. This is how depth networks are
//! trained on video without labels, with the network left out.
//!
//! Without photos of your own, it renders a scene from three positions side by side. The scene is
//! made up, in `scene.rs`, so the true depth is known and the result can be measured. It is never
//! used for learning. Writes an animation (photo | learned depth | true depth, near is bright):
//!
//! ```bash
//! cargo run --release --example depth_from_photos -- depth.gif
//! BURN_KORNIA_BACKEND=wgpu cargo run --release --features wgpu --example depth_from_photos
//! ```
//!
//! With three photos, it first finds out how the camera moved, in `camera.rs`. Take them of
//! something that does not move, with things at different distances, from left to right. Move the
//! camera sideways by about a twentieth of the distance each time, and do not zoom. The animation
//! shows the photo and the learned depth:
//!
//! ```bash
//! cargo run --release --example depth_from_photos -- depth.gif left.jpg middle.jpg right.jpg
//! ```
//!
//! Then it tries many depths for each pixel, in `sweep.rs`, and starts learning from the best ones.
//!
//! The learning is in `learner.rs`.

mod camera;
#[path = "../common/mod.rs"]
mod common;
mod learner;
mod scene;
mod sweep;

use burn::tensor::Tensor;
use camera::{find_cameras, Photos};
use common::select_base_device;
use image::codecs::gif::{GifEncoder, Repeat};
use image::imageops::FilterType;
use image::{Delay, DynamicImage, Frame, ImageDecoder, ImageReader, Rgba, RgbaImage};
use learner::{DepthLearner, Start};
use scene::{depth_color, depth_colors, error_percent, side_by_side, Scene, FOCAL, H, W};
use std::fs::File;

const GAP: usize = 8;

fn values<const D: usize>(t: Tensor<D>) -> Vec<f32> {
    t.into_data().try_to_vec::<f32>().expect("f32 values")
}

/// Read three photos of the same shape, and make them small.
fn load(paths: &[String]) -> Photos {
    let [left, middle, right] = [0, 1, 2].map(|i| {
        let path = &paths[i];
        let reader = ImageReader::open(path).unwrap_or_else(|e| panic!("{path}: {e}"));
        let mut decoder = reader.into_decoder().expect("a JPEG or PNG file");
        let orientation = decoder.orientation().expect("orientation");
        let mut photo = DynamicImage::from_decoder(decoder).expect("a complete photo");
        photo.apply_orientation(orientation);
        let (w, h) = Photos::fit(photo.width() as usize, photo.height() as usize);
        photo
            .resize_exact(w as u32, h as u32, FilterType::Triangle)
            .to_rgb8()
    });
    let size = middle.dimensions();
    assert!(
        left.dimensions() == size && right.dimensions() == size,
        "the photos must have the same shape"
    );
    let (width, height) = (size.0 as usize, size.1 as usize);
    let planes = |photo: image::RgbImage| {
        let channel = |c: usize| photo.pixels().map(move |p| p[c] as f32 / 255.0);
        (0..3).flat_map(channel).collect()
    };
    Photos {
        pixels: [planes(left), planes(middle), planes(right)],
        height,
        width,
        focal: Photos::phone_focal(width, height),
    }
}

/// Lay out the panels, each `[H, W]` colors, side by side.
fn draw(panels: &[Vec<[f32; 3]>], h: usize, w: usize) -> RgbaImage {
    let width = panels.len() * (w + GAP) - GAP;
    let background = Rgba([0x0d, 0x11, 0x17, 0xff]);
    let mut frame = RgbaImage::from_pixel(width as u32, h as u32, background);
    for (p, panel) in panels.iter().enumerate() {
        for (i, color) in panel.iter().enumerate() {
            let [r, g, b] = color.map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8);
            let (x, y) = (p * (w + GAP) + i % w, i / w);
            frame.put_pixel(x as u32, y as u32, Rgba([r, g, b, 0xff]));
        }
    }
    frame
}

fn main() {
    let mut paths: Vec<String> = std::env::args().skip(1).collect();
    if paths.is_empty() {
        paths.push("depth_from_photos.gif".to_string());
    }
    let path = paths.remove(0);
    let device = select_base_device();

    let (photos, truth, start) = match paths.len() {
        0 => {
            let scene = Scene::default();
            let motions = side_by_side();
            let [left, right] = motions.map(|motion| scene.photo_from(&motion).0);
            let (middle, truth) = scene.photo();
            let photos = Photos {
                pixels: [left, middle, right],
                height: H,
                width: W,
                focal: FOCAL,
            };
            (photos.clone(), Some(truth), Start::flat(photos, motions))
        }
        3 => {
            let photos = load(&paths);
            let cameras = pollster::block_on(find_cameras(&photos, &device));
            let cameras = cameras.unwrap_or_else(|message| {
                eprintln!("{message}");
                std::process::exit(1);
            });
            let start = pollster::block_on(Start::found(photos.clone(), cameras, &device));
            (photos, None, start)
        }
        n => panic!("expected no photos or three, got {n}"),
    };
    let (h, w) = (photos.height, photos.width);
    let middle = &photos.pixels[1];
    let photo: Vec<[f32; 3]> = (0..h * w)
        .map(|i| [0, 1, 2].map(|c| middle[c * h * w + i]))
        .collect();
    let mut learner = DepthLearner::new(&start, &device);
    let steps = learner.steps();

    let mut gif = GifEncoder::new_with_speed(File::create(&path).expect("output file"), 10);
    gif.set_repeat(Repeat::Infinite).unwrap();
    for step in 0..=steps {
        let (loss, depth) = learner.step();
        let show_every = if step < 200 { 5 } else { 20 };
        if step % show_every != 0 {
            continue;
        }
        let learned = values(depth);
        let panels = match &truth {
            Some(truth) => {
                let colors = |depth: &[f32]| depth.iter().map(|d| depth_color(*d)).collect();
                vec![photo.clone(), colors(&learned), colors(truth)]
            }
            None => vec![photo.clone(), depth_colors(&learned)],
        };
        let pause = if step == 0 || step == steps { 1500 } else { 60 };
        let delay = Delay::from_numer_denom_ms(pause, 1);
        gif.encode_frame(Frame::from_parts(draw(&panels, h, w), 0, 0, delay))
            .unwrap();
        if step % 50 == 0 {
            let loss = loss.into_scalar::<f32>();
            print!("step {step:3}  loss {loss:.4}");
            match &truth {
                Some(truth) => {
                    let error = error_percent(&learned, truth);
                    println!("  average depth error {error:.1}%");
                }
                None => println!(),
            }
        }
    }
    println!("wrote {path}");
}
