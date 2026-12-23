//! Tests for `depth_to_3d` and `warp_frame_depth`. The Kornia comparison is in
//! `kornia_parity.rs`.

mod common;

use burn::tensor::Tensor;
use burn_kornia::{depth_to_3d, warp_frame_depth, PaddingMode};
use common::*;

const H: usize = 6;
const W: usize = 8;
const FOCAL: f32 = 10.0;

fn camera() -> Tensor<3> {
    let (cx, cy) = ((W - 1) as f32 / 2.0, (H - 1) as f32 / 2.0);
    let values = [FOCAL, 0.0, cx, 0.0, FOCAL, cy, 0.0, 0.0, 1.0];
    tensor3(&values, [1, 3, 3])
}

fn translation(x: f32, y: f32, z: f32) -> [f32; 16] {
    [
        1.0, 0.0, 0.0, x, 0.0, 1.0, 0.0, y, 0.0, 0.0, 1.0, z, 0.0, 0.0, 0.0, 1.0,
    ]
}

fn pixels() -> Vec<f32> {
    (0..H * W).map(|i| ((i * 7) % 11) as f32 / 11.0).collect()
}

fn warp(depth: f32, motion: [f32; 16], padding: PaddingMode) -> Vec<f32> {
    let image = tensor4(&pixels(), [1, 1, H, W]);
    let depth = image.full_like(depth);
    to_vec(&warp_frame_depth(
        image,
        depth,
        tensor3(&motion, [1, 4, 4]),
        camera(),
        padding,
    ))
}

#[test]
fn no_motion_returns_the_image() {
    let out = warp(3.0, translation(0.0, 0.0, 0.0), PaddingMode::Zeros);
    assert_close(&out, &pixels(), 1e-5, 0.0, "identity");
}

#[test]
fn sideways_motion_shifts_by_focal_length_over_depth() {
    // 10 px focal length * 0.4 m / 2 m = 2 px.
    let out = warp(2.0, translation(0.4, 0.0, 0.0), PaddingMode::Zeros);
    let image = pixels();
    let expected: Vec<f32> = (0..H * W)
        .map(|i| if i % W + 2 < W { image[i + 2] } else { 0.0 })
        .collect();
    assert_close(&out, &expected, 1e-4, 0.0, "shift");
}

#[test]
fn points_have_the_given_depth_and_project_back() {
    let depth: Vec<f32> = (0..H * W).map(|i| 1.0 + i as f32 * 0.1).collect();
    let points = to_vec(&depth_to_3d(tensor4(&depth, [1, 1, H, W]), camera()));
    let n = H * W;
    assert_eq!(points[2 * n..], depth);
    for i in 0..n {
        let x = points[i] / depth[i] * FOCAL + (W - 1) as f32 / 2.0;
        let y = points[n + i] / depth[i] * FOCAL + (H - 1) as f32 / 2.0;
        let expected = [(i % W) as f32, (i / W) as f32];
        assert_close(&[x, y], &expected, 1e-4, 0.0, "pixel");
    }
}

#[test]
fn points_at_or_behind_the_camera_are_outside_the_image() {
    // Moved back by 2 m and more, points 2 m away end up on or behind the camera. A plain
    // projection would show those behind it upside down.
    for z in [-2.0, -2.0 - 1e-7, -3.0, -4.0] {
        let out = warp(2.0, translation(0.0, 0.0, z), PaddingMode::Zeros);
        assert_eq!(out, vec![0.0; H * W], "z = {z}");
    }
}

#[test]
fn gradients_are_finite_with_points_all_around_the_camera() {
    let device = autodiff_device();
    let depth: Vec<f32> = (0..H * W).map(|i| (i % 5) as f32 * 0.5).collect();
    for padding in [PaddingMode::Zeros, PaddingMode::Border] {
        let image = tensor4_on(&pixels(), [1, 1, H, W], &device).require_grad();
        let depth = tensor4_on(&depth, [1, 1, H, W], &device).require_grad();
        let motion = tensor3_on(&translation(0.1, 0.0, -1.0), [1, 4, 4], &device).require_grad();
        let camera = tensor3_on(&to_vec(&camera()), [1, 3, 3], &device).require_grad();
        let out = warp_frame_depth(
            image.clone(),
            depth.clone(),
            motion.clone(),
            camera.clone(),
            padding,
        );
        assert!(to_vec(&out).iter().all(|v| v.is_finite()));
        let grads = out.sum().backward();
        let all = [
            to_vec(&image.grad(&grads).unwrap()),
            to_vec(&depth.grad(&grads).unwrap()),
            to_vec(&motion.grad(&grads).unwrap()),
            to_vec(&camera.grad(&grads).unwrap()),
        ]
        .concat();
        assert!(all.iter().all(|v| v.is_finite()), "{all:?}");
    }
}

#[test]
fn single_pixel_image_works() {
    let image = tensor4(&[0.7], [1, 1, 1, 1]);
    let camera = tensor3(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], [1, 3, 3]);
    let run = |x: f32| {
        let motion = tensor3(&translation(x, 0.0, 0.0), [1, 4, 4]);
        let depth = image.ones_like();
        warp_frame_depth(
            image.clone(),
            depth,
            motion,
            camera.clone(),
            PaddingMode::Zeros,
        )
    };
    assert_close(&to_vec(&run(0.0)), &[0.7], 1e-6, 0.0, "still");
    assert_close(&to_vec(&run(5.0)), &[0.0], 1e-6, 0.0, "moved out of view");
}

#[test]
#[should_panic(expected = "warp_frame_depth: expected image shape [1, C, 6, 8]")]
fn mismatched_image_size_panics() {
    let image = tensor4(&[0.0; 16], [1, 1, 4, 4]);
    let depth = tensor4(&[1.0; H * W], [1, 1, H, W]);
    let motion = tensor3(&translation(0.0, 0.0, 0.0), [1, 4, 4]);
    let _ = warp_frame_depth(image, depth, motion, camera(), PaddingMode::Zeros);
}

#[test]
#[should_panic(expected = "depth_to_3d: expected camera matrix shape [2, 3, 3]")]
fn missing_camera_panics() {
    let _ = depth_to_3d(tensor4(&[1.0; 8], [2, 1, 2, 2]), camera());
}
