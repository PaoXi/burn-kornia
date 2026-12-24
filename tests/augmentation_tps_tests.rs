//! Tests for `random_thin_plate_spline`. The Kornia comparison is in `kornia_parity.rs`.

mod common;

use burn::tensor::Tensor;
use burn_kornia::{
    get_tps_transform, random_thin_plate_spline, warp_image_tps, PaddingMode,
    RandomThinPlateSplineConfig, WarpOptions,
};
use common::*;

fn image(n: usize, h: usize, w: usize) -> Tensor<4> {
    let data: Vec<f32> = (0..n * 2 * h * w)
        .map(|i| ((i * 29) % 53) as f32 / 53.0)
        .collect();
    tensor4(&data, [n, 2, h, w])
}

#[test]
fn same_seed_replays_and_images_differ() {
    let x = image(3, 8, 12);
    let config = RandomThinPlateSplineConfig::default();
    let (a, pa) = random_thin_plate_spline(x.clone(), config, 4);
    let (b, pb) = random_thin_plate_spline(x.clone(), config, 4);
    assert_eq!(pa, pb);
    assert_eq!(to_vec(&a), to_vec(&b));
    assert!(pa[0] != pa[1] && pa[1] != pa[2] && pa[0] != pa[2]);
    assert_ne!(pa, random_thin_plate_spline(x.clone(), config, 5).1);

    let config = RandomThinPlateSplineConfig {
        same_on_batch: true,
        ..config
    };
    let same = random_thin_plate_spline(x, config, 4).1;
    assert_eq!(same, vec![pa[0]; 3]);
}

#[test]
fn zero_scale_is_the_identity() {
    for (h, w) in [(8, 12), (1, 7), (6, 1), (1, 1)] {
        let x = image(2, h, w);
        for align_corners in [false, true] {
            let config = RandomThinPlateSplineConfig {
                scale: 0.0,
                align_corners,
                ..Default::default()
            };
            let (out, params) = random_thin_plate_spline(x.clone(), config, 1);
            assert_eq!(params[0].points_src, params[0].points_dst);
            assert_close(&to_vec(&out), &to_vec(&x), 1e-5, 0.0, "identity");
        }
    }
}

#[test]
fn returned_points_repeat_the_deformation() {
    let x = image(2, 9, 14);
    for (seed, scale) in [(1, 0.2), (2, 0.5), (3, 0.5)] {
        let config = RandomThinPlateSplineConfig {
            scale,
            padding: PaddingMode::Border,
            ..Default::default()
        };
        let (out, params) = random_thin_plate_spline(x.clone(), config, seed);
        for p in &params {
            for (from, to) in p.points_src.iter().zip(&p.points_dst) {
                assert!((0..2).all(|axis| (from[axis] - to[axis]).abs() <= scale));
            }
        }
        let points = |f: fn(&burn_kornia::RandomThinPlateSplineParams) -> [[f32; 2]; 5]| {
            let data: Vec<f32> = params.iter().flat_map(|p| f(p).concat()).collect();
            tensor3(&data, [2, 5, 2])
        };
        let (src, dst) = (points(|p| p.points_src), points(|p| p.points_dst));
        let (kernel, affine) = get_tps_transform(dst.clone(), src);
        let options = WarpOptions::new().with_padding(PaddingMode::Border);
        let again = warp_image_tps(x.clone(), dst, kernel, affine, (9, 14), options);
        assert_close(&to_vec(&out), &to_vec(&again), 1e-4, 0.0, "replay");
    }
}

#[test]
fn gradient_reaches_the_image() {
    let x = tensor4_on(&to_vec(&image(2, 6, 6)), [2, 2, 6, 6], &autodiff_device()).require_grad();
    let config = RandomThinPlateSplineConfig {
        padding: PaddingMode::Border,
        ..Default::default()
    };
    let (out, _) = random_thin_plate_spline(x.clone(), config, 2);
    let g = to_vec(&x.grad(&out.sum().backward()).unwrap());
    assert!(g.iter().all(|v| v.is_finite()));
    // Each output pixel is a weighted average, so the weights add up to the pixel count.
    assert_close(&[g.iter().sum()], &[144.0], 1e-2, 0.0, "gradient sum");
}

#[test]
#[should_panic(expected = "scale must be in [0, 0.5]")]
fn rejects_a_large_scale() {
    let config = RandomThinPlateSplineConfig {
        scale: 0.6,
        ..Default::default()
    };
    random_thin_plate_spline(image(1, 4, 4), config, 0);
}
