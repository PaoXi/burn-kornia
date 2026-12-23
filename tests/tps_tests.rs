//! Tests for thin-plate splines. The Kornia comparison is in `kornia_parity.rs`.

mod common;

use burn::tensor::Tensor;
use burn_kornia::{
    get_tps_transform, get_tps_transform_async, warp_image_tps, warp_points_tps, WarpOptions,
};
use common::*;

const SOURCE: [[f32; 2]; 6] = [
    [-0.9, -0.8],
    [0.8, -0.9],
    [0.9, 0.7],
    [-0.7, 0.9],
    [0.1, -0.2],
    [-0.3, 0.3],
];

fn points(p: &[[f32; 2]]) -> Tensor<3> {
    tensor3(&p.concat(), [1, p.len(), 2])
}

#[test]
fn spline_passes_through_every_point() {
    let target = SOURCE.map(|[x, y]| [x + 0.2 * (5.0 * y).sin(), y - 0.1 * (4.0 * x).cos()]);
    let (kernel, affine) = get_tps_transform(points(&SOURCE), points(&target));
    let moved = warp_points_tps(points(&SOURCE), points(&SOURCE), kernel, affine);
    assert_close(&to_vec(&moved), &target.concat(), 1e-5, 0.0, "points");
}

#[test]
fn async_version_gives_the_same_result() {
    let target = SOURCE.map(|[x, y]| [x + 0.1 * y * y, y - 0.2 * x * x]);
    let (kernel, affine) = get_tps_transform(points(&SOURCE), points(&target));
    let fit = get_tps_transform_async(points(&SOURCE), points(&target));
    let (k, a) = pollster::block_on(fit);
    assert_eq!(to_vec(&k), to_vec(&kernel));
    assert_eq!(to_vec(&a), to_vec(&affine));
}

#[test]
fn an_affine_map_needs_no_bending() {
    let map = |[x, y]: [f32; 2]| [0.5 + 1.5 * x - 0.3 * y, -0.2 + 0.4 * x + 0.8 * y];
    let (kernel, affine) = get_tps_transform(points(&SOURCE), points(&SOURCE.map(map)));
    assert_close(&to_vec(&kernel), &[0.0; 12], 1e-5, 0.0, "kernel");
    let expected = [0.5, -0.2, 1.5, 0.4, -0.3, 0.8];
    assert_close(&to_vec(&affine), &expected, 1e-5, 0.0, "affine");
}

#[test]
fn identity_spline_keeps_the_image_and_can_resize_it() {
    let data: Vec<f32> = (0..2 * 6 * 8).map(|i| ((i * 7) % 11) as f32).collect();
    let image = tensor4(&data, [1, 2, 6, 8]);
    let p = points(&SOURCE);
    let (kernel, affine) = get_tps_transform(p.clone(), p.clone());
    let warp = |hw| {
        let options = WarpOptions::default();
        warp_image_tps(
            image.clone(),
            p.clone(),
            kernel.clone(),
            affine.clone(),
            hw,
            options,
        )
    };
    assert_close(&to_vec(&warp((6, 8))), &data, 1e-4, 0.0, "identity");
    assert_eq!(warp((3, 5)).dims(), [1, 2, 3, 5]);
}

#[test]
fn works_in_pixel_coordinates() {
    let pixels = |p: [[f32; 2]; 6]| p.map(|[x, y]| [320.0 * (x + 1.0), 240.0 * (y + 1.0)]);
    let source = pixels(SOURCE);
    let target = source.map(|[x, y]| [x + 0.05 * y, y - 12.0 * (x / 90.0).sin()]);
    let (kernel, affine) = get_tps_transform(points(&source), points(&target));
    let moved = warp_points_tps(points(&source), points(&source), kernel, affine);
    assert_close(&to_vec(&moved), &target.concat(), 0.05, 0.0, "pixels");
}

#[test]
#[should_panic(expected = "not all on one line")]
fn rejects_points_on_the_y_axis() {
    let p = SOURCE.map(|[_, y]| [0.0, y]);
    let _ = get_tps_transform(points(&p), points(&SOURCE));
}

#[test]
#[should_panic(expected = "not all on one line")]
fn rejects_points_on_a_line() {
    let line = [[0.0, 0.0], [0.1, 0.2], [0.2, 0.4], [0.5, 1.0]];
    let _ = get_tps_transform(points(&line), points(&line));
}

#[test]
#[should_panic(expected = "distinct")]
fn rejects_repeated_points() {
    let mut p = SOURCE;
    p[1] = p[0];
    let _ = get_tps_transform(points(&p), points(&SOURCE));
}

#[test]
#[should_panic(expected = "get_tps_transform")]
fn rejects_two_points() {
    let _ = get_tps_transform(points(&SOURCE[..2]), points(&SOURCE[..2]));
}
