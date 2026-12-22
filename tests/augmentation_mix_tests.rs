//! Tests for `random_mixup` and `random_cutmix`.

mod common;

use burn::tensor::Tensor;
use burn_kornia::{random_cutmix, random_mixup, MixConfig};
use common::*;

const DIMS: [usize; 4] = [5, 2, 8, 12];
const LEN: usize = 2 * 8 * 12;

fn values() -> Vec<f32> {
    (0..DIMS[0] * LEN)
        .map(|i| ((i * 29) % 997) as f32 / 997.0)
        .collect()
}

fn sorted(mut v: Vec<usize>) -> Vec<usize> {
    v.sort();
    v
}

fn alpha(alpha: f32) -> MixConfig {
    MixConfig {
        alpha,
        ..Default::default()
    }
}

#[test]
fn mixup_is_the_weighted_average_of_each_pair() {
    let x = values();
    for seed in 0..5 {
        let (out, params) = random_mixup(tensor4(&x, DIMS), alpha(1.0), seed);
        assert_eq!(
            sorted(params.iter().map(|p| p.partner).collect()),
            [0, 1, 2, 3, 4]
        );
        let expected: Vec<f32> = (0..x.len())
            .map(|k| {
                let p = params[k / LEN];
                p.lambda * x[k] + (1.0 - p.lambda) * x[p.partner * LEN + k % LEN]
            })
            .collect();
        assert_close(&to_vec(&out), &expected, 1e-6, 0.0, "mixup");
    }
}

#[test]
fn cutmix_pastes_the_rectangle_and_reports_its_area() {
    let x = values();
    for seed in 0..20 {
        let (out, params) = random_cutmix(tensor4(&x, DIMS), alpha(1.0), seed);
        let out = to_vec(&out);
        let mut kept = [0; DIMS[0]];
        for (k, v) in out.iter().enumerate() {
            let p = params[k / LEN];
            let (row, col) = (k / 12 % 8, k % 12);
            let inside = (p.top..p.top + p.height).contains(&row)
                && (p.left..p.left + p.width).contains(&col);
            let source = if inside { p.partner } else { k / LEN };
            assert_eq!(*v, x[source * LEN + k % LEN]);
            kept[k / LEN] += usize::from(!inside);
        }
        for (p, kept) in params.iter().zip(kept) {
            assert!(p.top + p.height <= 8 && p.left + p.width <= 12);
            assert_close(&[p.lambda], &[kept as f32 / LEN as f32], 1e-6, 0.0, "area");
        }
    }
}

#[test]
fn cutmix_rectangles_reach_every_edge() {
    let mut touched = [false; 4];
    for seed in 0..100 {
        for p in random_cutmix(tensor4(&values(), DIMS), alpha(1.0), seed).1 {
            if p.height > 0 && p.height < 8 && p.width > 0 && p.width < 12 {
                touched[0] |= p.top == 0;
                touched[1] |= p.top + p.height == 8;
                touched[2] |= p.left == 0;
                touched[3] |= p.left + p.width == 12;
            }
        }
    }
    assert_eq!(touched, [true; 4], "top, bottom, left, right");
}

#[test]
fn weights_follow_the_beta_distribution() {
    let n = 20_000;
    let x = Tensor::<4>::zeros([n, 1, 1, 1], &base_device());
    for a in [0.001, 0.2, 1.0, 4.0] {
        let (_, params) = random_mixup(x.clone(), alpha(a), 1);
        let l: Vec<f64> = params.iter().map(|p| p.lambda as f64).collect();
        assert!(l.iter().all(|v| (0.0..=1.0).contains(v)));
        let mean = l.iter().sum::<f64>() / n as f64;
        let variance = l.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n as f64;
        // Beta(a, a) has mean 1/2 and variance 1 / (4 (2a + 1)).
        let expected = 1.0 / (4.0 * (2.0 * a as f64 + 1.0));
        assert!((mean - 0.5).abs() < 0.015, "alpha {a}: mean {mean}");
        assert!(
            (variance / expected - 1.0).abs() < 0.03,
            "alpha {a}: variance {variance}, expected {expected}"
        );
    }
}

#[test]
fn seed_and_same_on_batch() {
    let x = tensor4(&values(), DIMS);
    let shared = MixConfig {
        same_on_batch: true,
        ..Default::default()
    };
    let (a, pa) = random_mixup(x.clone(), alpha(1.0), 3);
    let (b, pb) = random_mixup(x.clone(), alpha(1.0), 3);
    assert_eq!((to_vec(&a), &pa), (to_vec(&b), &pb));
    assert_ne!(pa, random_mixup(x.clone(), alpha(1.0), 4).1);
    assert_ne!(pa[0].lambda, pa[1].lambda);
    let (_, p) = random_mixup(x.clone(), shared, 3);
    assert!(p.iter().all(|q| q.lambda == p[0].lambda));

    let (a, pa) = random_cutmix(x.clone(), alpha(1.0), 3);
    let (b, pb) = random_cutmix(x.clone(), alpha(1.0), 3);
    assert_eq!((to_vec(&a), &pa), (to_vec(&b), &pb));
    let (_, p) = random_cutmix(x, shared, 3);
    let area = |i: usize| (p[i].top, p[i].left, p[i].height, p[i].width);
    assert!((0..p.len()).all(|i| area(i) == area(0)));
}

#[test]
fn gradient_goes_to_both_images_of_a_pair() {
    for cut in [false, true] {
        let x = tensor4_on(&values(), DIMS, &autodiff_device()).require_grad();
        // Only the first output counts, so gradients reach image 0 and its partner.
        let (out, partner, lambda) = (0..20)
            .find_map(|seed| {
                let (out, partner, lambda) = if cut {
                    let (out, p) = random_cutmix(x.clone(), alpha(1.0), seed);
                    (out, p[0].partner, p[0].lambda)
                } else {
                    let (out, p) = random_mixup(x.clone(), alpha(1.0), seed);
                    (out, p[0].partner, p[0].lambda)
                };
                (partner != 0).then_some((out, partner, lambda))
            })
            .unwrap();
        let grads = out.slice_dim(0, 0..1).sum().backward();
        let g = to_vec(&x.grad(&grads).unwrap());
        let total = |i: usize| g[i * LEN..(i + 1) * LEN].iter().sum::<f32>() / LEN as f32;
        assert_close(
            &[total(0), total(partner)],
            &[lambda, 1.0 - lambda],
            1e-4,
            0.0,
            "gradient share",
        );
    }
}

#[test]
#[should_panic(expected = "random_mixup: alpha must be finite and > 0")]
fn mixup_rejects_zero_alpha() {
    let _ = random_mixup(tensor4(&values(), DIMS), alpha(0.0), 0);
}

#[test]
#[should_panic(expected = "random_cutmix: alpha must be finite and > 0")]
fn cutmix_rejects_nan_alpha() {
    let _ = random_cutmix(tensor4(&values(), DIMS), alpha(f32::NAN), 0);
}
