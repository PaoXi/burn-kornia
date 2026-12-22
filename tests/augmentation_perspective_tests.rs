//! Tests for `random_perspective`. The Kornia comparison is in `kornia_parity.rs`.

mod common;

use burn::tensor::Tensor;
use burn_kornia::{
    get_perspective_transform, random_perspective, PaddingMode, RandomPerspectiveConfig,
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
    let config = RandomPerspectiveConfig::default();
    let (a, pa) = random_perspective(x.clone(), config, 4);
    let (b, pb) = random_perspective(x.clone(), config, 4);
    assert_eq!(pa, pb);
    assert_eq!(to_vec(&a), to_vec(&b));
    assert!(pa[0] != pa[1] && pa[1] != pa[2] && pa[0] != pa[2]);
    assert_ne!(pa, random_perspective(x.clone(), config, 5).1);

    let config = RandomPerspectiveConfig {
        same_on_batch: true,
        ..config
    };
    assert_eq!(random_perspective(x, config, 4).1, vec![pa[0]; 3]);
}

#[test]
fn zero_distortion_is_the_identity() {
    for (h, w) in [(8, 12), (1, 7), (6, 1), (1, 1)] {
        let x = image(2, h, w);
        for align_corners in [false, true] {
            let config = RandomPerspectiveConfig {
                distortion_scale: 0.0,
                align_corners,
                ..Default::default()
            };
            let (out, _) = random_perspective(x.clone(), config, 1);
            assert_close(&to_vec(&out), &to_vec(&x), 1e-4, 0.0, "identity");
        }
    }
}

#[test]
fn corners_stay_in_range_and_agree_with_the_matrix() {
    let (h, w) = (10usize, 20usize);
    let config = RandomPerspectiveConfig {
        distortion_scale: 0.8,
        ..Default::default()
    };
    let start = [[0.5, 0.5], [19.5, 0.5], [19.5, 9.5], [0.5, 9.5]];
    for seed in 0..20 {
        let (_, params) = random_perspective(image(1, h, w), config, seed);
        let p = params[0];
        for (c, s) in p.corners.iter().zip(&start) {
            assert!((c[0] - s[0]).abs() <= 8.0 && (c[1] - s[1]).abs() <= 4.0);
            assert!((0.0..=20.0).contains(&c[0]) && (0.0..=10.0).contains(&c[1]));
        }
        let normalized = |corners: [[f32; 2]; 4]| {
            let v = corners.map(|[x, y]| [x / 10.0 - 1.0, y / 5.0 - 1.0]);
            tensor3(&v.concat(), [1, 4, 2])
        };
        let m = get_perspective_transform(normalized(p.corners), normalized(start));
        assert_close(&p.matrix.concat(), &to_vec(&m), 1e-3, 1e-3, "matrix");
    }
}

#[test]
fn gradient_reaches_the_image() {
    let x = tensor4_on(&to_vec(&image(2, 6, 6)), [2, 2, 6, 6], &autodiff_device()).require_grad();
    let config = RandomPerspectiveConfig {
        padding: PaddingMode::Border,
        ..Default::default()
    };
    let (out, _) = random_perspective(x.clone(), config, 2);
    let g = to_vec(&x.grad(&out.sum().backward()).unwrap());
    assert!(g.iter().all(|v| v.is_finite()));
    // Each output pixel is a weighted average, so the weights add up to the pixel count.
    assert_close(&[g.iter().sum()], &[144.0], 1e-2, 0.0, "gradient sum");
}

#[test]
#[should_panic(expected = "distortion_scale must be in [0, 1]")]
fn rejects_distortion_above_one() {
    let config = RandomPerspectiveConfig {
        distortion_scale: 1.5,
        ..Default::default()
    };
    let _ = random_perspective(image(1, 4, 4), config, 0);
}
