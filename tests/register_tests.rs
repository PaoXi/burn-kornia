//! Tests for `register_images`: it must find transforms that are known exactly.

mod common;

use burn::tensor::Tensor;
use burn_kornia::{
    register_images, register_images_async, warp_perspective, RegistrationFit, RegistrationModel,
    WarpOptions,
};
use common::*;

const H: usize = 48;
const W: usize = 64;

type Matrix = [[f32; 3]; 3];

const SHIFT: Matrix = [[1.0, 0.0, 0.15], [0.0, 1.0, -0.1], [0.0, 0.0, 1.0]];
/// A turn by 0.15 radians and a scale of 1.1, in pixels: hence the ratio of the sides.
const TURN: Matrix = [
    [1.08765, -0.12329, 0.08],
    [0.21918, 1.08765, 0.05],
    [0.0, 0.0, 1.0],
];
const SHEAR: Matrix = [[1.1, 0.12, -0.06], [-0.05, 0.92, 0.08], [0.0, 0.0, 1.0]];
const TILT: Matrix = [[1.05, 0.08, 0.05], [-0.06, 0.95, -0.04], [0.08, -0.06, 1.0]];

/// A smooth picture without repetition, at any normalized position.
fn picture(x: f32, y: f32, channel: usize) -> f32 {
    let blobs = [
        (-0.5, -0.4, 0.25, 0.5),
        (0.4, -0.5, 0.35, -0.3),
        (0.1, 0.3, 0.2, 0.4),
        (-0.6, 0.6, 0.3, -0.35),
        (0.7, 0.5, 0.25, 0.3),
        (-0.1, -0.1, 0.15, -0.3),
        (1.1, 0.0, 0.3, 0.3),
        (-1.1, 0.1, 0.3, 0.25),
    ];
    let sum: f32 = blobs
        .iter()
        .map(|(cx, cy, size, height)| {
            let squared = (x - cx).powi(2) + (y - cy).powi(2);
            height * (-squared / (2.0 * size * size)).exp()
        })
        .sum();
    0.5 + sum * (1.0 - 0.3 * channel as f32)
}

/// The picture as seen after a transform: a target pixel at `x` is at `matrix * x` in the result.
fn seen(matrix: Matrix, channels: usize) -> Vec<f32> {
    // Look up each pixel with the inverse. The cyclic indices take care of the signs.
    let at = |r: usize, c: usize| {
        let (i, j, k, l) = ((c + 1) % 3, (c + 2) % 3, (r + 1) % 3, (r + 2) % 3);
        matrix[i][k] * matrix[j][l] - matrix[i][l] * matrix[j][k]
    };
    let mut out = Vec::new();
    for channel in 0..channels {
        for row in 0..H {
            for column in 0..W {
                let x = (2.0 * column as f32 + 1.0) / W as f32 - 1.0;
                let y = (2.0 * row as f32 + 1.0) / H as f32 - 1.0;
                let [px, py, pz] = [0, 1, 2].map(|r| at(r, 0) * x + at(r, 1) * y + at(r, 2));
                out.push(picture(px / pz, py / pz, channel));
            }
        }
    }
    out
}

const NONE: Matrix = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

fn image(values: &[f32], channels: usize) -> Tensor<4> {
    tensor4(values, [values.len() / (channels * H * W), channels, H, W])
}

/// The largest distance in pixels between the corners moved by two matrices.
fn corner_error(found: &[f32], expected: Matrix) -> f32 {
    let mut worst = 0.0f32;
    for (x, y) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
        let place = |m: &[f32]| {
            let [px, py, pz] = [0, 1, 2].map(|r| m[3 * r] * x + m[3 * r + 1] * y + m[3 * r + 2]);
            (px / pz * W as f32 / 2.0, py / pz * H as f32 / 2.0)
        };
        let (a, b) = (place(found), place(expected.as_flattened()));
        worst = worst.max((a.0 - b.0).hypot(a.1 - b.1));
    }
    worst
}

/// Register one pair and check the transform.
fn check(
    source: &[f32],
    channels: usize,
    expected: Matrix,
    model: RegistrationModel,
    pixels: f32,
) -> RegistrationFit {
    let target = image(&seen(NONE, channels), channels);
    let (matrix, fits) = register_images(image(source, channels), target, model);
    assert_eq!(matrix.dims(), [1, 3, 3]);
    assert_eq!(fits.len(), 1);
    let error = corner_error(&to_vec(&matrix), expected);
    assert!(
        error < pixels,
        "{model:?}: corners off by {error} pixels, {fits:?}"
    );
    fits[0]
}

#[test]
fn finds_each_kind_of_motion() {
    for (expected, model) in [
        (SHIFT, RegistrationModel::Translation),
        (TURN, RegistrationModel::Similarity),
        (SHEAR, RegistrationModel::Affine),
        (TILT, RegistrationModel::Homography),
    ] {
        let fit = check(&seen(expected, 1), 1, expected, model, 0.1);
        assert!(fit.error < 0.003 && fit.overlap > 0.7, "{fit:?}");
        assert!(
            (fit.gain - 1.0).abs() < 0.02 && fit.bias.abs() < 0.02,
            "{fit:?}"
        );
    }
}

#[test]
fn simple_models_stay_simple() {
    let target = image(&seen(NONE, 1), 1);
    let source = image(&seen(TILT, 1), 1);
    let find = |model| to_vec(&register_images(source.clone(), target.clone(), model).0);

    let m = find(RegistrationModel::Translation);
    let expected = [1.0, 0.0, m[2], 0.0, 1.0, m[5], 0.0, 0.0, 1.0];
    assert_close(&m, &expected, 1e-6, 0.0, "shift only");

    let m = find(RegistrationModel::Similarity);
    // The same scale along both axes, and a rotation in pixels.
    let ratio = W as f32 / H as f32;
    let expected = [
        m[0],
        -m[3] / (ratio * ratio),
        m[2],
        m[3],
        m[0],
        m[5],
        0.0,
        0.0,
        1.0,
    ];
    assert_close(&m, &expected, 1e-5, 0.0, "similarity");

    let m = find(RegistrationModel::Affine);
    assert_close(&m[6..], &[0.0, 0.0, 1.0], 1e-6, 0.0, "affine");
}

#[test]
fn identical_images_do_not_move() {
    let fit = check(&seen(NONE, 3), 3, NONE, RegistrationModel::Homography, 0.01);
    assert!(fit.error < 1e-4, "{fit:?}");
}

#[test]
fn finds_a_large_shift() {
    // More than a quarter of the image.
    let far = [[1.0, 0.0, 0.55], [0.0, 1.0, 0.4], [0.0, 0.0, 1.0]];
    let fit = check(&seen(far, 1), 1, far, RegistrationModel::Translation, 0.1);
    let overlap = (1.0 - 0.55 / 2.0) * (1.0 - 0.4 / 2.0);
    assert!((fit.overlap - overlap).abs() < 0.08, "{fit:?}");
}

#[test]
fn measures_a_change_in_brightness() {
    let source: Vec<f32> = seen(TILT, 3).iter().map(|v| 0.4 * v + 0.2).collect();
    let fit = check(&source, 3, TILT, RegistrationModel::Homography, 0.1);
    assert!(
        (fit.gain - 0.4).abs() < 0.01 && (fit.bias - 0.2).abs() < 0.01,
        "{fit:?}"
    );
}

#[test]
fn the_range_of_the_values_does_not_matter() {
    let expected = corner_error(&find(1.0), TILT);
    assert!(expected < 0.1);
    assert!((corner_error(&find(255.0), TILT) - expected).abs() < 0.02);

    fn find(scale: f32) -> Vec<f32> {
        let scaled = |m| image(&seen(m, 1), 1) * scale;
        to_vec(&register_images(scaled(TILT), scaled(NONE), RegistrationModel::Homography).0)
    }
}

#[test]
fn ignores_something_that_covers_part_of_the_image() {
    let mut source = seen(SHIFT, 1);
    for row in 18..34 {
        for column in 24..46 {
            source[row * W + column] = 0.95;
        }
    }
    check(&source, 1, SHIFT, RegistrationModel::Similarity, 0.15);
}

#[test]
fn each_pair_in_a_batch_gets_its_own_transform() {
    let motions = [TILT, SHIFT, NONE];
    let sources: Vec<f32> = motions.iter().flat_map(|&m| seen(m, 2)).collect();
    let targets = seen(NONE, 2).repeat(3);
    let model = RegistrationModel::Homography;
    let (matrix, fits) = register_images(image(&sources, 2), image(&targets, 2), model);
    assert_eq!((matrix.dims(), fits.len()), ([3, 3, 3], 3));
    for (found, expected) in to_vec(&matrix).chunks(9).zip(motions) {
        let error = corner_error(found, expected);
        assert!(error < 0.15, "corners off by {error} pixels");
    }
}

#[test]
fn the_matrix_fits_warp_perspective() {
    let (source, target) = (image(&seen(TILT, 1), 1), image(&seen(NONE, 1), 1));
    let model = RegistrationModel::Homography;
    let (matrix, _) = register_images(source.clone(), target.clone(), model);
    let aligned = warp_perspective(source.clone(), matrix, (H, W), WarpOptions::default());
    // Compare the middle, which the source covers.
    let middle = |x: Tensor<4>| to_vec(&x.slice([0..1, 0..1, 10..38, 12..52]));
    let target = middle(target);
    assert!(max_abs_diff(&middle(source), &target) > 0.1);
    assert!(max_abs_diff(&middle(aligned), &target) < 0.01);
}

#[test]
fn async_gives_the_same_result() {
    let (source, target) = (image(&seen(SHEAR, 1), 1), image(&seen(NONE, 1), 1));
    let model = RegistrationModel::Affine;
    let (a, fits) = register_images(source.clone(), target.clone(), model);
    let (b, fits_async) = pollster::block_on(register_images_async(source, target, model));
    assert_close(&to_vec(&b), &to_vec(&a), 1e-4, 0.0, "matrix");
    assert_eq!(fits.len(), fits_async.len());
}

#[test]
fn works_on_an_autodiff_device() {
    let device = autodiff_device();
    let on = |m| tensor4_on(&seen(m, 1), [1, 1, H, W], &device);
    let source = on(SHIFT).require_grad();
    let (matrix, _) = register_images(source.clone(), on(NONE), RegistrationModel::Translation);
    assert!(corner_error(&to_vec(&matrix), SHIFT) < 0.1);

    // The result can be the starting point of a learnable matrix.
    let matrix = matrix.require_grad();
    let warped = warp_perspective(source, matrix.clone(), (H, W), WarpOptions::default());
    let grads = warped.powi_scalar(2).sum().backward();
    assert!(to_vec(&matrix.grad(&grads).unwrap())
        .iter()
        .any(|v| *v != 0.0));
}

#[test]
fn images_without_texture_give_a_finite_result() {
    for (a, b) in [(0.0, 0.0), (0.5, 0.5), (0.2, 0.9)] {
        let flat = |v| Tensor::<4>::full([1, 1, 20, 9], v, &base_device());
        let (matrix, fits) = register_images(flat(a), flat(b), RegistrationModel::Homography);
        assert!(to_vec(&matrix).iter().all(|v| v.is_finite()));
        assert!(fits[0].error.is_finite() && fits[0].overlap > 0.0);
    }
}

#[test]
fn values_that_are_not_finite_do_not_hang_or_panic() {
    let bad = Tensor::<4>::full([1, 1, 16, 16], f32::NAN, &base_device());
    let (matrix, fits) = register_images(bad.clone(), bad, RegistrationModel::Affine);
    assert!(to_vec(&matrix).iter().all(|v| v.is_finite()));
    assert!(!fits[0].error.is_finite());
}

#[test]
#[should_panic(expected = "register_images: expected two images of the same shape")]
fn different_shapes_panic() {
    let image = |w| Tensor::<4>::zeros([1, 1, 16, w], &base_device());
    register_images(image(16), image(17), RegistrationModel::Affine);
}

#[test]
#[should_panic(expected = "register_images: expected two images of the same shape")]
fn tiny_images_panic() {
    let image = Tensor::<4>::zeros([1, 1, 7, 16], &base_device());
    register_images(image.clone(), image, RegistrationModel::Affine);
}
