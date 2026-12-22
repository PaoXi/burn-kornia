//! Tests for `get_perspective_transform`.

mod common;

use burn::tensor::Tensor;
use burn_kornia::{get_perspective_transform, warp_perspective, WarpOptions};
use common::*;

fn points(p: &[[f32; 2]]) -> Tensor<3> {
    tensor3(&p.concat(), [p.len() / 4, 4, 2])
}

#[test]
fn maps_each_source_point_onto_its_destination() {
    let src = [
        [-1.0, -1.0],
        [1.0, -1.0],
        [1.0, 1.0],
        [-1.0, 1.0],
        [10.0, 20.0],
        [90.0, 15.0],
        [100.0, 70.0],
        [5.0, 60.0],
    ];
    let dst = [
        [-0.8, -0.6],
        [0.9, -0.9],
        [0.7, 0.8],
        [-0.9, 0.5],
        [0.0, 0.0],
        [64.0, 0.0],
        [64.0, 48.0],
        [0.0, 48.0],
    ];
    let m = to_vec(&get_perspective_transform(points(&src), points(&dst)));
    for (i, ([x, y], q)) in src.iter().zip(&dst).enumerate() {
        let m = &m[9 * (i / 4)..];
        let d = m[6] * x + m[7] * y + m[8];
        let p = [
            (m[0] * x + m[1] * y + m[2]) / d,
            (m[3] * x + m[4] * y + m[5]) / d,
        ];
        assert_close(&p, q, 1e-3, 1e-4, "mapped point");
    }
}

#[test]
fn same_points_give_the_identity() {
    let p = [[-0.9, -1.0], [1.0, -0.7], [0.8, 0.9], [-1.0, 1.0]];
    let m = get_perspective_transform(points(&p), points(&p));
    let identity = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    assert_close(&to_vec(&m), &identity, 1e-5, 0.0, "identity");
}

#[test]
fn a_loss_on_the_warped_image_reaches_the_corners() {
    let device = autodiff_device();
    let data: Vec<f32> = (0..64).map(|i| ((i * 13) % 17) as f32 / 17.0).collect();
    let image = tensor4_on(&data, [1, 1, 8, 8], &device);
    let square = [-1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0];
    let output = tensor3_on(&square, [1, 4, 2], &device);
    let input = (tensor3_on(&square, [1, 4, 2], &device) * 0.7).require_grad();
    let matrix = get_perspective_transform(output, input.clone());
    let out = warp_perspective(image, matrix, (6, 6), WarpOptions::default());
    let grads = out.powi_scalar(2).sum().backward();
    let g = to_vec(&input.grad(&grads).unwrap());
    assert!(g.iter().all(|v| v.is_finite() && *v != 0.0), "{g:?}");
}

#[test]
#[should_panic(expected = "get_perspective_transform")]
fn rejects_the_wrong_number_of_points() {
    let p = tensor3(&[0.0; 6], [1, 3, 2]);
    let _ = get_perspective_transform(p.clone(), p);
}
