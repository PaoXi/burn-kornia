//! Tests for `total_variation` and `depth_smoothness_loss`. The Kornia comparison is in
//! `kornia_parity.rs`.

mod common;

use burn_kornia::{depth_smoothness_loss, total_variation, Reduction};
use common::*;

#[test]
fn total_variation_of_a_known_image() {
    // Vertical differences 3, 3, 4 and horizontal 1, 2, 1, 1.
    let image = tensor4(&[0.0, 1.0, 3.0, 3.0, 4.0, 7.0], [1, 1, 2, 3]);
    let sum = total_variation(image.clone(), Reduction::default());
    assert_close(&to_vec(&sum), &[10.0 + 7.0], 1e-6, 0.0, "sum");
    let mean = total_variation(image, Reduction::Mean);
    assert_close(&to_vec(&mean), &[10.0 / 3.0 + 7.0 / 4.0], 1e-6, 0.0, "mean");
}

#[test]
fn an_image_one_pixel_wide_or_high_gives_no_nan() {
    let values = [0.0, 1.0, 3.0];
    for reduction in [Reduction::Sum, Reduction::Mean] {
        let expected = if reduction == Reduction::Sum {
            3.0
        } else {
            1.5
        };
        for shape in [[1, 1, 3, 1], [1, 1, 1, 3]] {
            let out = total_variation(tensor4(&values, shape), reduction);
            assert_close(&to_vec(&out), &[expected], 1e-6, 0.0, "line");
        }
        let pixel = total_variation(tensor4(&values, [1, 3, 1, 1]), reduction);
        assert_eq!(to_vec(&pixel), [0.0; 3]);
    }
    let line = tensor4(&values, [1, 1, 1, 3]);
    let loss = depth_smoothness_loss(line.clone(), line.zeros_like());
    assert_close(&to_vec(&loss), &[1.5], 1e-6, 0.0, "depth");
}

#[test]
fn an_image_edge_makes_a_depth_edge_cheaper() {
    let step = tensor4(&[0.0, 0.0, 1.0, 1.0], [1, 1, 1, 4]);
    let flat = step.zeros_like();
    let plain = scalar(&depth_smoothness_loss(step.clone(), flat));
    let edge = scalar(&depth_smoothness_loss(step.clone(), step * 3.0));
    assert_close(&[edge], &[plain * (-3.0f32).exp()], 1e-6, 0.0, "weight");
}

#[test]
#[should_panic(expected = "depth_smoothness_loss: batch and spatial sizes must match")]
fn mismatched_sizes_panic() {
    let depth = tensor4(&[0.0; 12], [1, 1, 3, 4]);
    let _ = depth_smoothness_loss(depth, tensor4(&[0.0; 12], [1, 1, 4, 3]));
}
