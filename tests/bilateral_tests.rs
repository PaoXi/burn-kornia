//! Tests for `bilateral_blur`. The Kornia comparison is in `kornia_parity.rs`.

mod common;

use burn::tensor::Tensor;
use burn_kornia::{bilateral_blur, gaussian_blur2d, ColorDistance, PaddingMode};
use common::*;

const PADDINGS: [PaddingMode; 3] = [
    PaddingMode::Zeros,
    PaddingMode::Border,
    PaddingMode::Reflection,
];

fn image(shape: [usize; 4]) -> Tensor<4> {
    let data: Vec<f32> = (0..shape.iter().product())
        .map(|i| ((i * 37) % 61) as f32 / 61.0)
        .collect();
    tensor4(&data, shape)
}

#[test]
fn a_very_large_color_sigma_gives_a_gaussian_blur() {
    let x = image([2, 3, 8, 7]);
    for padding in PADDINGS {
        for distance in [ColorDistance::L1, ColorDistance::L2] {
            let out = bilateral_blur(x.clone(), (5, 3), 1e4, (1.2, 0.8), padding, distance);
            let blur = gaussian_blur2d(x.clone(), (5, 3), (1.2, 0.8), padding);
            assert_close(&to_vec(&out), &to_vec(&blur), 1e-5, 0.0, "gaussian");
        }
    }
}

#[test]
fn a_step_stays_sharp_while_noise_on_both_sides_is_smoothed() {
    // Dark on the left, bright on the right, with a small checkerboard on top.
    let (h, w) = (8, 12);
    let data: Vec<f32> = (0..h * w)
        .map(|i| {
            let (y, x) = (i / w, i % w);
            let side = if x < w / 2 { 0.2 } else { 0.8 };
            side + if (x + y) % 2 == 0 { 0.02 } else { -0.02 }
        })
        .collect();
    let x = tensor4(&data, [1, 1, h, w]);
    let (kernel, space) = ((5, 5), (1.5, 1.5));
    let out = to_vec(&bilateral_blur(
        x.clone(),
        kernel,
        0.1,
        space,
        PaddingMode::Reflection,
        ColorDistance::L1,
    ));
    for (i, v) in out.iter().enumerate() {
        let side = if i % w < w / 2 { 0.2 } else { 0.8 };
        assert!(
            (v - side).abs() < 0.005,
            "pixel {i}: {v} is not near {side}"
        );
    }
    // The same blur without the color weight washes the step out.
    let blur = to_vec(&gaussian_blur2d(x, kernel, space, PaddingMode::Reflection));
    assert!(blur[w / 2 - 1] > 0.3 && blur[w / 2] < 0.7);
}

#[test]
fn channels_share_one_weight() {
    // The edge is only in the first channel, but it also separates the pixels of the second.
    let x = tensor4(&[0.0, 0.0, 9.0, 9.0, 0.1, 0.1, 0.4, 0.4], [1, 2, 1, 4]);
    for distance in [ColorDistance::L1, ColorDistance::L2] {
        let out = bilateral_blur(
            x.clone(),
            (1, 3),
            0.5,
            (1.0, 1.0),
            PaddingMode::Border,
            distance,
        );
        assert_close(&to_vec(&out), &to_vec(&x), 1e-5, 0.0, "edge");
    }
}

#[test]
fn small_kernels_and_images() {
    let x = image([2, 3, 4, 5]);
    let blur =
        |x, kernel, padding| bilateral_blur(x, kernel, 0.2, (1.0, 1.0), padding, ColorDistance::L2);
    let same = blur(x.clone(), (1, 1), PaddingMode::Zeros);
    assert_close(&to_vec(&same), &to_vec(&x), 1e-6, 0.0, "1x1 kernel");
    let one = blur(image([1, 1, 1, 1]) + 0.3, (3, 5), PaddingMode::Border);
    assert_close(&to_vec(&one), &[0.3], 1e-6, 0.0, "1x1 image");
}

#[test]
fn gradient_of_a_constant_image_is_finite() {
    // Every color distance is 0 here, where the absolute value has no derivative.
    for distance in [ColorDistance::L1, ColorDistance::L2] {
        let x = tensor4_on(&[0.5; 50], [1, 2, 5, 5], &autodiff_device()).require_grad();
        let out = bilateral_blur(
            x.clone(),
            (3, 3),
            0.1,
            (1.0, 1.0),
            PaddingMode::Border,
            distance,
        );
        let grad = to_vec(&x.grad(&out.sum().backward()).unwrap());
        assert_close(&[grad.iter().sum()], &[50.0], 1e-3, 0.0, "gradient sum");
        assert!(grad.iter().all(|g| g.is_finite()));
    }
}

#[test]
#[should_panic(expected = "bilateral_blur: sigma_color must be finite and > 0")]
fn zero_color_sigma_panics() {
    let (padding, distance) = (PaddingMode::Border, ColorDistance::L1);
    bilateral_blur(
        image([1, 1, 4, 4]),
        (3, 3),
        0.0,
        (1.0, 1.0),
        padding,
        distance,
    );
}

#[test]
#[should_panic(expected = "bilateral_blur: kernel_size must be odd")]
fn even_kernel_panics() {
    let (padding, distance) = (PaddingMode::Border, ColorDistance::L1);
    bilateral_blur(
        image([1, 1, 4, 4]),
        (2, 3),
        0.1,
        (1.0, 1.0),
        padding,
        distance,
    );
}
