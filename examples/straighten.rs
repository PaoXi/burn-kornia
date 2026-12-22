//! Straighten a tilted picture by gradient descent.
//!
//! A card is tilted in 3D with a perspective transform. Starting from "do nothing", Adam
//! learns the 8 numbers of the transform that undoes the tilt, using only the gradients that
//! flow from an image loss back through `warp_perspective`.
//!
//! Writes the optimization as an animation (input | learning | target):
//!
//! ```bash
//! cargo run --release --example straighten -- straighten.gif
//! ```

use burn::tensor::{Device, Tensor, TensorData};
use burn_kornia::{
    gaussian_blur2d, photometric_loss, resize, warp_perspective, PaddingMode,
    PhotometricLossConfig, WarpOptions,
};
use image::codecs::gif::{GifEncoder, Repeat};
use image::{Delay, Frame, RgbaImage};
use std::fs::File;

/// Resolution of the source card and its tilted copy.
const SOURCE: usize = 512;
/// Resolution of the learned output and of each panel.
const SIZE: usize = 256;
const STEPS: usize = 240;
const GAP: usize = 8;

/// Tilt applied to the card: normalized output coordinates to normalized input coordinates.
const TILT: [f32; 9] = [
    1.047, -0.671, 0.022, 1.158, 1.097, 0.079, 0.392, 0.204, 1.000,
];

/// Blur (sigma) schedule: large structures first, then details.
fn blur_sigma(step: usize) -> f32 {
    match step {
        0..=79 => 6.0,
        80..=139 => 3.0,
        _ => 1.0,
    }
}

fn load_card(device: &Device) -> Tensor<4> {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/assets/card.png");
    let rgb = image::open(path).expect("assets/card.png").to_rgb8();
    assert_eq!(rgb.dimensions(), (SOURCE as u32, SOURCE as u32));
    let mut data = vec![0.0f32; 3 * SOURCE * SOURCE];
    for (i, pixel) in rgb.pixels().enumerate() {
        for c in 0..3 {
            data[c * SOURCE * SOURCE + i] = pixel[c] as f32 / 255.0;
        }
    }
    Tensor::from_data(TensorData::new(data, [1, 3, SOURCE, SOURCE]), device)
}

/// The 8 free parameters become a 3x3 matrix whose last entry is fixed to 1.
fn matrix(params: Tensor<1>, device: &Device) -> Tensor<3> {
    let one = Tensor::<1>::from_floats([1.0], device);
    Tensor::cat(vec![params, one], 0).reshape([1, 3, 3])
}

fn values<const D: usize>(t: Tensor<D>) -> Vec<f32> {
    t.into_data().try_to_vec::<f32>().unwrap()
}

/// Lay out equally sized panels side by side on a dark background.
fn draw(panels: [&[f32]; 3]) -> RgbaImage {
    let width = 3 * SIZE + 2 * GAP;
    let mut frame = RgbaImage::from_pixel(
        width as u32,
        SIZE as u32,
        image::Rgba([0x0d, 0x11, 0x17, 0xff]),
    );
    for (p, panel) in panels.iter().enumerate() {
        for y in 0..SIZE {
            for x in 0..SIZE {
                let at = |c: usize| {
                    (panel[(c * SIZE + y) * SIZE + x].clamp(0.0, 1.0) * 255.0).round() as u8
                };
                let out_x = (p * (SIZE + GAP) + x) as u32;
                frame.put_pixel(out_x, y as u32, image::Rgba([at(0), at(1), at(2), 0xff]));
            }
        }
    }
    frame
}

fn main() {
    let path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "straighten.gif".to_string());
    let device = Device::flex().autodiff();
    let options = WarpOptions::new().with_padding(PaddingMode::Border);

    let card = load_card(&device);
    let target = resize(card.clone(), (SIZE, SIZE), WarpOptions::new());
    let tilt = Tensor::<1>::from_floats(TILT, &device).reshape([1, 3, 3]);
    let tilted = warp_perspective(card, tilt, (SOURCE, SOURCE), options);
    let target_px = values(target.clone());
    let tilted_px = values(resize(tilted.clone(), (SIZE, SIZE), WarpOptions::new()));

    // Start from the identity, which leaves the tilted card as it is.
    let mut params = [1.0f32, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
    let (mut m, mut v) = ([0.0f32; 8], [0.0f32; 8]);

    let mut gif = GifEncoder::new_with_speed(File::create(&path).expect("output file"), 10);
    gif.set_repeat(Repeat::Infinite).unwrap();
    let mut show = |warped: &[f32], millis: u32| {
        let frame = Frame::from_parts(
            draw([&tilted_px, warped, &target_px]),
            0,
            0,
            Delay::from_numer_denom_ms(millis, 1),
        );
        gif.encode_frame(frame).unwrap();
    };

    for step in 0..=STEPS {
        let p = Tensor::<1>::from_floats(params, &device).require_grad();
        let warped = warp_perspective(
            tilted.clone(),
            matrix(p.clone(), &device),
            (SIZE, SIZE),
            options,
        );

        // Motion is fastest early on, so sample those steps more densely.
        let every = if step < 80 { 2 } else { 8 };
        if step == 0 || step == STEPS {
            show(&values(warped.clone()), 1200);
        } else if step % every == 0 {
            show(&values(warped.clone()), 50);
        }

        let sigma = blur_sigma(step);
        let kernel = 2 * (2.0 * sigma).ceil() as usize + 1;
        let blur = |x| gaussian_blur2d(x, (kernel, kernel), (sigma, sigma), PaddingMode::Border);
        let loss = photometric_loss(
            blur(warped),
            blur(target.clone()),
            PhotometricLossConfig::default(),
        );
        if step % 20 == 0 {
            println!("step {step:3}  loss {:.5}", values(loss.clone())[0]);
        }

        // Adam, written out so the only moving parts are Burn and burn-kornia.
        let grad = values(p.grad(&loss.backward()).unwrap());
        let t = (step + 1) as i32;
        let lr = 0.015 * 0.5 * (1.0 + (std::f32::consts::PI * step as f32 / STEPS as f32).cos());
        for i in 0..8 {
            m[i] = 0.9 * m[i] + 0.1 * grad[i];
            v[i] = 0.999 * v[i] + 0.001 * grad[i] * grad[i];
            let m_hat = m[i] / (1.0 - 0.9f32.powi(t));
            let v_hat = v[i] / (1.0 - 0.999f32.powi(t));
            params[i] -= lr * m_hat / (v_hat.sqrt() + 1e-8);
        }
    }
    println!("wrote {path}");
}
