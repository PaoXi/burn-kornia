//! Tests for `pyrdown` and `build_pyramid`. The Kornia comparison is in `kornia_parity.rs`.

mod common;

use burn::tensor::Tensor;
use burn_kornia::{build_pyramid, pyrdown};
use common::*;

fn image(shape: [usize; 4]) -> Tensor<4> {
    let data: Vec<f32> = (0..shape.iter().product())
        .map(|i| ((i * 37) % 61) as f32 / 61.0)
        .collect();
    tensor4(&data, shape)
}

#[test]
fn levels_halve_and_round_down() {
    let x = image([2, 3, 21, 8]);
    let pyramid = build_pyramid(x.clone(), 4);
    let sizes: Vec<_> = pyramid.iter().map(|x| x.dims()).collect();
    assert_eq!(
        sizes,
        [[2, 3, 21, 8], [2, 3, 10, 4], [2, 3, 5, 2], [2, 3, 2, 1]]
    );
    assert_eq!(to_vec(&pyramid[0]), to_vec(&x));
    let next = pyrdown(pyramid[1].clone());
    assert_eq!(to_vec(&pyramid[2]), to_vec(&next));
}

#[test]
fn a_constant_image_stays_constant() {
    for level in build_pyramid(Tensor::full([1, 2, 16, 16], 0.7, &base_device()), 5) {
        let values = to_vec(&level);
        assert_close(&values, &vec![0.7; values.len()], 1e-6, 0.0, "constant");
    }
}

#[test]
fn a_checkerboard_disappears() {
    let data: Vec<f32> = (0..256).map(|i| ((i / 16 + i % 16) % 2) as f32).collect();
    let out = to_vec(&pyrdown(tensor4(&data, [1, 1, 16, 16])));
    assert_close(&out, &[0.5; 64], 1e-6, 0.0, "gray");
}

#[test]
fn the_smallest_image_is_one_pixel() {
    // Reflecting a pair of pixels repeats it, so each has half of the weight.
    let out = pyrdown(tensor4(&[0.0, 1.0, 2.0, 7.0], [1, 1, 2, 2]));
    assert_close(&to_vec(&out), &[2.5], 1e-6, 0.0, "mean");
    assert_eq!(build_pyramid(image([1, 1, 1, 9]), 1).len(), 1);
}

#[test]
#[should_panic(expected = "an image of 8x5 has at most 3 levels, got 4")]
fn too_many_levels_panic() {
    build_pyramid(image([1, 1, 8, 5]), 4);
}

#[test]
#[should_panic(expected = "levels must be >= 1")]
fn zero_levels_panic() {
    build_pyramid(image([1, 1, 8, 5]), 0);
}

#[test]
#[should_panic(expected = "pyrdown: expected an image")]
fn a_single_row_cannot_shrink() {
    pyrdown(image([1, 1, 1, 9]));
}
