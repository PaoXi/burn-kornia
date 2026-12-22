//! Tests for seeded, differentiable random erasing (`random_erasing`).

mod common;

use std::panic::{catch_unwind, AssertUnwindSafe};

use burn::tensor::{Device, Tensor};
use burn_kornia::{EraseRegion, RandomErasingConfig};

use common::*;

/// `random_erasing` with one draw for the whole batch, which every image must report.
fn random_erasing(
    image: Tensor<4>,
    config: RandomErasingConfig,
    seed: u64,
) -> (Tensor<4>, Option<EraseRegion>) {
    let n = image.dims()[0];
    let config = RandomErasingConfig {
        same_on_batch: true,
        ..config
    };
    let (out, params) = burn_kornia::random_erasing(image, config, seed);
    assert_eq!(params, vec![params[0]; n]);
    (out, params[0])
}

fn cfg(p: f32, area: (f32, f32), aspect: (f32, f32), value: f32) -> RandomErasingConfig {
    RandomErasingConfig {
        p,
        area,
        aspect,
        value,
        same_on_batch: false,
    }
}

/// Deterministic input tensor `[N, C, H, W]` with distinct values in `[-2, 2]`.
fn make_input(n: usize, c: usize, h: usize, w: usize) -> Tensor<4> {
    let total = n * c * h * w;
    let data: Vec<f32> = (0..total).map(|i| ((i % 37) as f32 - 18.0) / 9.0).collect();
    tensor4(&data, [n, c, h, w])
}

fn inside(r: &EraseRegion, row: usize, col: usize) -> bool {
    row >= r.top && row < r.top + r.height && col >= r.left && col < r.left + r.width
}

#[test]
fn determinism_same_seed_same_region_and_output() {
    let image = make_input(2, 3, 8, 10);
    let config = cfg(1.0, (0.05, 0.3), (0.5, 2.0), 0.0);
    let (out_a, reg_a) = random_erasing(image.clone(), config, 1234);
    let (out_b, reg_b) = random_erasing(image.clone(), config, 1234);
    assert!(reg_a.is_some());
    assert_eq!(reg_a, reg_b, "same seed must give the same region");
    assert_eq!(
        to_vec(&out_a),
        to_vec(&out_b),
        "same seed must give identical output"
    );
    assert_eq!(out_a.dims(), image.dims());
}

#[test]
fn p_zero_returns_none_and_identity_exact() {
    let image = make_input(1, 3, 5, 6);
    let config = cfg(0.0, (0.02, 0.2), (0.3, 3.3), -1.0);
    for seed in [0u64, 1, 7, 99, u64::MAX] {
        let (out, region) = random_erasing(image.clone(), config, seed);
        assert!(region.is_none(), "p=0 must never erase (seed {seed})");
        let a = to_vec(&out);
        let b = to_vec(&image);
        assert_eq!(a, b, "p=0 output must be bit-identical to input");
        assert_eq!(max_abs_diff(&a, &b), 0.0);
    }
}

#[test]
fn p_one_always_some_and_region_in_bounds() {
    let (h, w) = (9usize, 13usize);
    let image = make_input(1, 3, h, w);
    let config = RandomErasingConfig {
        p: 1.0,
        ..RandomErasingConfig::default()
    };
    for seed in 0u64..40 {
        let (_out, region) = random_erasing(image.clone(), config, seed);
        let r = region.unwrap_or_else(|| panic!("p=1 must return Some for seed {seed}"));
        assert!(
            r.height >= 1 && r.width >= 1,
            "region dims must be >= 1: {r:?}"
        );
        assert!(
            r.height <= h && r.width <= w,
            "region must fit in image: {r:?}"
        );
        assert!(r.top + r.height <= h, "top+height out of bounds: {r:?}");
        assert!(r.left + r.width <= w, "left+width out of bounds: {r:?}");
    }
}

#[test]
fn different_seeds_likely_differ() {
    let image = make_input(1, 3, 16, 16);
    let config = cfg(1.0, (0.1, 0.4), (0.5, 2.0), 0.0);
    let mut regions = Vec::new();
    for seed in 0u64..8 {
        let (_out, r) = random_erasing(image.clone(), config, seed);
        regions.push(r.unwrap());
    }
    assert!(
        regions.iter().any(|r| *r != regions[0]),
        "different seeds should produce different regions: {regions:?}"
    );
}

#[test]
fn fixed_area_and_aspect_region_rounding() {
    // 10x10 image, area fixed at 0.05 -> target_area = 5, ratio 1 -> h=w=round(sqrt(5))=2.
    let image = make_input(1, 1, 10, 10);
    let config = cfg(1.0, (0.05, 0.05), (1.0, 1.0), 0.0);
    let (_out, region) = random_erasing(image, config, 3);
    let r = region.unwrap();
    assert_eq!(
        (r.height, r.width),
        (2, 2),
        "round(sqrt(5)) = 2 for both dims: {r:?}"
    );
    // Area is 4 vs target 5: within rounding tolerance of the target area.
    let area = (r.height * r.width) as f32;
    assert!((area - 5.0).abs() <= 1.5, "region area {area} should be ~5");
}

#[test]
fn default_area_aspect_bounds_hold() {
    // Sweep seeds with a non-degenerate area/aspect range and check sampled region
    // stays within the configured area/aspect envelope up to pixel rounding.
    let (h, w) = (20usize, 20usize);
    let image = make_input(1, 3, h, w);
    let area = (0.05, 0.25);
    let aspect = (0.5, 2.0);
    let config = cfg(1.0, area, aspect, 0.0);
    let total = (h * w) as f32;
    for seed in 0u64..30 {
        let (_out, region) = random_erasing(image.clone(), config, seed);
        let r = region.unwrap();
        let got_area = (r.height * r.width) as f32 / total;
        let got_aspect = r.width as f32 / r.height as f32;
        // Rounding of h and w can shift area/aspect slightly from the sampled targets.
        assert!(
            got_area >= area.0 * 0.5 && got_area <= area.1 * 1.5,
            "seed {seed}: area fraction {got_area} outside envelope {area:?} ({r:?})"
        );
        assert!(
            got_aspect >= aspect.0 * 0.5 && got_aspect <= aspect.1 * 1.5,
            "seed {seed}: aspect {got_aspect} outside envelope {aspect:?} ({r:?})"
        );
    }
}

#[test]
fn fill_semantics_value_and_batch() {
    let (n, c, h, w) = (2usize, 3usize, 7usize, 9usize);
    let value = -1.5f32;
    let image = make_input(n, c, h, w);
    let config = cfg(1.0, (0.1, 0.1), (1.0, 1.0), value);
    let (out, region) = random_erasing(image.clone(), config, 42);
    let r = region.expect("p=1 must erase");
    let inp = to_vec(&image);
    let got = to_vec(&out);
    let mut erased_count = 0usize;
    for batch in 0..n {
        for ch in 0..c {
            for row in 0..h {
                for col in 0..w {
                    let idx = ((batch * c + ch) * h + row) * w + col;
                    if inside(&r, row, col) {
                        assert!(
                            (got[idx] - value).abs() <= 1e-6,
                            "inside region idx {idx} (b={batch},c={ch},r={row},c={col}): got {} expected {value}",
                            got[idx]
                        );
                        erased_count += 1;
                    } else {
                        assert!(
                            (got[idx] - inp[idx]).abs() <= 1e-6,
                            "outside region idx {idx}: got {} expected {}",
                            got[idx],
                            inp[idx]
                        );
                    }
                }
            }
        }
    }
    assert!(erased_count > 0, "test region must be non-empty");
    assert!(
        erased_count < n * c * h * w,
        "region must not cover the whole image here"
    );
}

#[test]
fn gradient_one_outside_zero_inside() {
    let device: Device = autodiff_device();
    let (n, c, h, w) = (2usize, 2usize, 6usize, 7usize);
    let total = n * c * h * w;
    let data: Vec<f32> = (0..total).map(|i| (i as f32) * 0.25 - 3.0).collect();
    let leaf = tensor4_on(&data, [n, c, h, w], &device).require_grad();
    let config = cfg(1.0, (0.2, 0.2), (1.0, 1.0), 2.5);
    let (out, region) = random_erasing(leaf.clone(), config, 7);
    let r = region.expect("p=1 must erase");

    let loss = out.sum();
    let grads = loss.backward();
    let grad = leaf.grad(&grads).expect("input must receive a gradient");
    let g = to_vec(&grad);
    assert_eq!(g.len(), total);
    for batch in 0..n {
        for ch in 0..c {
            for row in 0..h {
                for col in 0..w {
                    let idx = ((batch * c + ch) * h + row) * w + col;
                    let expected = if inside(&r, row, col) { 0.0 } else { 1.0 };
                    assert!(
                        (g[idx] - expected).abs() <= 1e-6,
                        "grad idx {idx} (r={row},c={col}) = {} expected {expected} (region {r:?})",
                        g[idx]
                    );
                }
            }
        }
    }
}

#[test]
fn gradient_weighted_loss_matches_mask() {
    // loss = sum(output * weights) => d loss / d input = mask * weights.
    let device: Device = autodiff_device();
    let (n, c, h, w) = (1usize, 3usize, 5usize, 6usize);
    let total = n * c * h * w;
    let data: Vec<f32> = (0..total).map(|i| ((i % 11) as f32) * 0.3 - 0.7).collect();
    let weights: Vec<f32> = (0..total).map(|i| 0.5 + (i % 5) as f32 * 0.25).collect();
    let leaf = tensor4_on(&data, [n, c, h, w], &device).require_grad();
    let w_tensor = tensor4_on(&weights, [n, c, h, w], &device);
    let config = cfg(1.0, (0.15, 0.15), (1.0, 1.0), -0.25);
    let (out, region) = random_erasing(leaf.clone(), config, 11);
    let r = region.unwrap();

    let loss = out.mul(w_tensor).sum();
    let grads = loss.backward();
    let g = to_vec(&leaf.grad(&grads).unwrap());
    for batch in 0..n {
        for ch in 0..c {
            for row in 0..h {
                for col in 0..w {
                    let idx = ((batch * c + ch) * h + row) * w + col;
                    let expected = if inside(&r, row, col) {
                        0.0
                    } else {
                        weights[idx]
                    };
                    assert!(
                        (g[idx] - expected).abs() <= 1e-5,
                        "weighted grad idx {idx} = {} expected {expected}",
                        g[idx]
                    );
                }
            }
        }
    }
}

#[test]
fn finite_difference_matches_inside_and_outside() {
    let (n, c, h, w) = (1usize, 2usize, 4usize, 5usize);
    let total = n * c * h * w;
    let data: Vec<f32> = (0..total).map(|i| (i as f32) * 0.37 - 2.0).collect();
    let config = cfg(1.0, (0.2, 0.2), (1.0, 1.0), 1.25);
    let seed = 5;

    // Autodiff gradient on the autodiff device.
    let ad_leaf = tensor4_on(&data, [n, c, h, w], &autodiff_device()).require_grad();
    let (ad_out, region) = random_erasing(ad_leaf.clone(), config, seed);
    let r = region.unwrap();
    let grads = ad_out.sum().backward();
    let analytic = to_vec(&ad_leaf.grad(&grads).unwrap());

    let eval = |x: &[f32]| -> f32 {
        let img = tensor4(x, [n, c, h, w]);
        let (out, reg) = random_erasing(img, config, seed);
        assert_eq!(reg, Some(r), "region must be independent of pixel values");
        to_vec(&out).iter().sum()
    };

    // Exact analytic expectations: 1 outside, 0 inside.
    let mut n_inside = 0usize;
    for batch in 0..n {
        for ch in 0..c {
            for row in 0..h {
                for col in 0..w {
                    let idx = ((batch * c + ch) * h + row) * w + col;
                    let expected = if inside(&r, row, col) {
                        n_inside += 1;
                        0.0
                    } else {
                        1.0
                    };
                    assert!(
                        (analytic[idx] - expected).abs() <= 1e-6,
                        "analytic idx {idx} = {} expected {expected}",
                        analytic[idx]
                    );
                }
            }
        }
    }
    assert!(
        n_inside > 0 && n_inside < total,
        "test must cover inside and outside pixels"
    );

    // Central finite differences (eps = 1e-3) on one representative outside pixel and
    // one representative inside pixel. The output is linear in the input with a
    // constant mask, so the true derivative is exact (1 / 0); with f32 arithmetic and
    // eps = 1e-3 the FD error is up to ~2e-2 on the ~5-unit sum (the perturbed value
    // near the erased `value` loses precision). Tolerance: atol=2e-2, rtol=1e-2,
    // reported via assert_grad_close. (A single-coordinate FD call is used so the sum
    // magnitude and f32 cancellation match exactly what is documented here.)
    let eps = 1e-3f32;
    let outside_idx = (0..total)
        .find(|&i| {
            let ch = i / (h * w);
            let rem = i % (h * w);
            let row = rem / w;
            let col = rem % w;
            let _ = ch;
            !inside(&r, row, col)
        })
        .expect("there must be an outside pixel");
    let inside_idx = (0..total)
        .find(|&i| {
            let rem = i % (h * w);
            let row = rem / w;
            let col = rem % w;
            inside(&r, row, col)
        })
        .expect("there must be an inside pixel");
    for &(idx, label) in &[(outside_idx, "outside"), (inside_idx, "inside")] {
        let mut xp = data.clone();
        let mut xm = data.clone();
        xp[idx] += eps;
        xm[idx] -= eps;
        let fd = (eval(&xp) - eval(&xm)) / (2.0 * eps);
        let one = [analytic[idx]];
        let two = [fd];
        assert_grad_close(
            &one,
            &two,
            2e-2,
            1e-2,
            &format!("random_erasing FD {label} idx {idx}"),
        );
    }
}

#[test]
fn tiny_image_clamps_region_to_one_by_one() {
    let config = cfg(1.0, (0.5, 0.5), (1.0, 1.0), -2.0);
    for (h, w) in [(1usize, 1usize), (2usize, 2usize)] {
        let image = make_input(1, 1, h, w);
        for seed in 0u64..10 {
            let (out, region) = random_erasing(image.clone(), config, seed);
            let r = region.unwrap_or_else(|| panic!("p=1 must erase on {h}x{w}"));
            assert!(r.height >= 1 && r.width >= 1);
            assert!(r.top + r.height <= h && r.left + r.width <= w);
            if h == 1 && w == 1 {
                assert_eq!((r.top, r.left, r.height, r.width), (0, 0, 1, 1));
            }
            let vals = to_vec(&out);
            assert!(vals.iter().all(|v| v.is_finite()));
        }
    }
}

#[test]
fn non_square_uses_width_and_height_correctly() {
    // H=4, W=12, area=1.0, aspect=W/H=3.0 -> h=round(sqrt(48/3))=4, w=round(sqrt(48*3))=12.
    let (h, w) = (4usize, 12usize);
    let image = make_input(1, 2, h, w);
    let config = cfg(1.0, (1.0, 1.0), (3.0, 3.0), 7.0);
    let (out, region) = random_erasing(image, config, 61);
    let r = region.unwrap();
    assert_eq!(
        r,
        EraseRegion {
            top: 0,
            left: 0,
            height: 4,
            width: 12
        },
        "full-image erasure should cover H=4 x W=12"
    );
    let vals = to_vec(&out);
    assert!(vals.iter().all(|v| (v - 7.0).abs() <= 1e-6));

    // A second non-square check: region must respect W (larger) and H (smaller) bounds.
    let image2 = make_input(1, 1, h, w);
    let config2 = cfg(1.0, (0.25, 0.25), (1.0, 1.0), 0.0);
    for seed in 0u64..20 {
        let (_o, region) = random_erasing(image2.clone(), config2, seed);
        let r = region.unwrap();
        assert!(r.top + r.height <= h, "H bound violated: {r:?}");
        assert!(r.left + r.width <= w, "W bound violated: {r:?}");
        assert!(r.height <= h && r.width <= w);
        // target area = 0.25 * 48 = 12, square-ish -> h=w=round(sqrt(12))=3.
        assert_eq!(
            (r.height, r.width),
            (3, 3),
            "aspect 1 on 4x12 should give 3x3: {r:?}"
        );
    }
}

fn assert_panics_containing<F: FnOnce()>(ctx: &str, expected: &str, f: F) {
    let result = catch_unwind(AssertUnwindSafe(f));
    match result {
        Ok(_) => panic!("{ctx}: expected panic containing {expected:?}, but no panic occurred"),
        Err(payload) => {
            let msg = if let Some(s) = payload.downcast_ref::<&str>() {
                (*s).to_string()
            } else if let Some(s) = payload.downcast_ref::<String>() {
                s.clone()
            } else {
                String::from("<non-string panic payload>")
            };
            assert!(
                msg.contains(expected),
                "{ctx}: panic message {msg:?} does not contain {expected:?}"
            );
        }
    }
}

#[test]
fn panic_on_invalid_config_and_dims() {
    let image = make_input(1, 1, 4, 4);
    let base = RandomErasingConfig::default();

    // p outside [0, 1].
    for p in [-0.1f32, 1.1, f32::NAN, f32::INFINITY] {
        let img = image.clone();
        assert_panics_containing("invalid p", "random_erasing", move || {
            let _ = random_erasing(img, RandomErasingConfig { p, ..base }, 0);
        });
    }

    // area min > max or max > 1, negative min, non-finite.
    for area in [
        (0.3f32, 0.1f32),
        (0.0, 1.5),
        (-0.1, 0.2),
        (f32::NAN, 0.2),
        (0.1, f32::INFINITY),
    ] {
        let img = image.clone();
        assert_panics_containing("invalid area", "random_erasing", move || {
            let _ = random_erasing(img, RandomErasingConfig { area, ..base }, 0);
        });
    }

    // aspect min <= 0 or min > max, non-finite.
    for aspect in [
        (0.0f32, 1.0f32),
        (-1.0, 2.0),
        (3.0, 1.0),
        (f32::NAN, 1.0),
        (0.5, f32::INFINITY),
    ] {
        let img = image.clone();
        assert_panics_containing("invalid aspect", "random_erasing", move || {
            let _ = random_erasing(img, RandomErasingConfig { aspect, ..base }, 0);
        });
    }

    // Non-finite value.
    for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let img = image.clone();
        assert_panics_containing("invalid value", "random_erasing", move || {
            let _ = random_erasing(img, RandomErasingConfig { value, ..base }, 0);
        });
    }

    // Zero-sized image dims.
    for shape in [[0usize, 1, 4, 4], [1, 0, 4, 4], [1, 1, 0, 4], [1, 1, 4, 0]] {
        let img: Tensor<4> = Tensor::zeros(shape, &base_device());
        assert_panics_containing("zero-dim image", "random_erasing", move || {
            let _ = random_erasing(img, base, 0);
        });
    }
}

#[test]
fn default_config_matches_documented_defaults() {
    let d = RandomErasingConfig::default();
    assert_eq!(d.p, 0.5);
    assert_eq!(d.area, (0.02, 0.2));
    assert_eq!(d.aspect, (0.3, 3.3));
    assert_eq!(d.value, 0.0);
}

#[test]
fn p_one_with_zero_value_zeroes_region_and_keeps_outside() {
    let image = make_input(1, 3, 6, 6);
    let config = cfg(1.0, (0.1, 0.1), (1.0, 1.0), 0.0);
    let (out, region) = random_erasing(image.clone(), config, 9);
    let r = region.unwrap();
    let inp = to_vec(&image);
    let got = to_vec(&out);
    for ch in 0..3 {
        for row in 0..6 {
            for col in 0..6 {
                let idx = (ch * 6 + row) * 6 + col;
                if inside(&r, row, col) {
                    assert!(got[idx].abs() <= 1e-6, "inside must be 0, got {}", got[idx]);
                } else {
                    assert!((got[idx] - inp[idx]).abs() <= 1e-6);
                }
            }
        }
    }
}

#[test]
fn region_can_touch_every_image_edge() {
    let img = make_input(1, 1, 4, 6);
    let mut touched = [false; 4];
    for seed in 0..500 {
        let (_, r) = random_erasing(img.clone(), cfg(1.0, (0.05, 0.2), (0.5, 2.0), 0.0), seed);
        let r = r.unwrap();
        assert!(r.height < 4 && r.width < 6);
        touched[0] |= r.top == 0;
        touched[1] |= r.top + r.height == 4;
        touched[2] |= r.left == 0;
        touched[3] |= r.left + r.width == 6;
    }
    assert_eq!(touched, [true; 4], "top, bottom, left, right");
}
