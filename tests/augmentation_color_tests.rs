//! Tests for seeded differentiable color jitter.

mod common;

use burn::tensor::Tensor;
use burn_kornia::{ColorJitterConfig, ColorJitterParams};
use common::*;

/// `color_jitter` with one draw for the whole batch, which every image must report.
fn color_jitter(
    image: Tensor<4>,
    config: ColorJitterConfig,
    seed: u64,
) -> (Tensor<4>, ColorJitterParams) {
    let n = image.dims()[0];
    let config = ColorJitterConfig {
        same_on_batch: true,
        ..config
    };
    let (out, params) = burn_kornia::color_jitter(image, config, seed);
    assert_eq!(params, vec![params[0]; n]);
    (out, params[0])
}

fn identity() -> ColorJitterConfig {
    ColorJitterConfig::default()
}

fn config(
    brightness: (f32, f32),
    contrast: (f32, f32),
    saturation: (f32, f32),
    hue: (f32, f32),
) -> ColorJitterConfig {
    ColorJitterConfig {
        brightness,
        contrast,
        saturation,
        hue,
        same_on_batch: false,
    }
}

/// Small deterministic [1, 3, 2, 2] RGB image in [0, 1].
fn small_image() -> (Vec<f32>, [usize; 4]) {
    let vals = vec![
        // R: 4 pixels
        0.10, 0.40, 0.70, 0.90, // G
        0.20, 0.50, 0.30, 0.80, // B
        0.30, 0.60, 0.20, 0.70,
    ];
    (vals, [1, 3, 2, 2])
}

#[test]
fn default_config_fields() {
    let c = ColorJitterConfig::default();
    assert_eq!(c.brightness, (1.0, 1.0));
    assert_eq!(c.contrast, (1.0, 1.0));
    assert_eq!(c.saturation, (1.0, 1.0));
    assert_eq!(c.hue, (0.0, 0.0));
}

#[test]
fn determinism_same_seed_same_result_different_seed_differs() {
    let (vals, shape) = small_image();
    let cfg = config((0.5, 1.8), (0.5, 1.8), (0.5, 1.8), (-180.0, 180.0));

    let img = tensor4(&vals, shape);
    let (a, pa) = color_jitter(img.clone(), cfg, 1234);
    let (b, pb) = color_jitter(img.clone(), cfg, 1234);
    let (c, pc) = color_jitter(img.clone(), cfg, 9999);

    assert_eq!(pa, pb, "same seed must sample identical params");
    assert_close(&to_vec(&a), &to_vec(&b), 0.0, 0.0, "same seed outputs");

    assert_ne!(pa, pc, "different seeds should sample different params");
    assert!(
        max_abs_diff(&to_vec(&a), &to_vec(&c)) > 1e-6,
        "different seeds should produce different outputs"
    );
}

#[test]
fn ranges_respected_over_multiple_seeds() {
    let (vals, shape) = small_image();
    let cfg = config((0.75, 0.85), (1.2, 1.4), (0.3, 0.6), (-30.0, -10.0));
    for seed in 0..64u64 {
        let img = tensor4(&vals, shape);
        let (_, p) = color_jitter(img, cfg, seed);
        assert!((0.75..=0.85).contains(&p.brightness), "brightness {p:?}");
        assert!((1.2..=1.4).contains(&p.contrast), "contrast {p:?}");
        assert!((0.3..=0.6).contains(&p.saturation), "saturation {p:?}");
        assert!((-30.0..=-10.0).contains(&p.hue_deg), "hue {p:?}");
    }
}

#[test]
fn ranges_respected_fixed_boundaries() {
    let (vals, shape) = small_image();
    // Fixed (min == max) config must sample exactly the endpoint.
    let cfg = config((0.5, 0.5), (2.0, 2.0), (0.0, 0.0), (120.0, 120.0));
    for seed in [0u64, 1, 7, 42, 123456789] {
        let img = tensor4(&vals, shape);
        let (_, p) = color_jitter(img, cfg, seed);
        assert_eq!(p.brightness, 0.5);
        assert_eq!(p.contrast, 2.0);
        assert_eq!(p.saturation, 0.0);
        assert_eq!(p.hue_deg, 120.0);
    }
}

#[test]
fn identity_config_returns_input_unchanged() {
    let cases: Vec<(Vec<f32>, [usize; 4], &str)> = vec![
        (small_image().0, [1, 3, 2, 2], "mixed small"),
        (vec![0.0; 27], [1, 3, 3, 3], "dark/black [1,3,3,3]"),
        (vec![1.0; 27], [1, 3, 3, 3], "bright/white [1,3,3,3]"),
        (
            {
                let mut v = Vec::new();
                for _ in 0..2 {
                    for _ in 0..3 {
                        for p in 0..4 {
                            let g = 0.1 + 0.2 * (p as f32);
                            v.push(g);
                        }
                    }
                }
                v
            },
            [2, 3, 2, 2],
            "gray [2,3,2,2]",
        ),
    ];
    for (vals, shape, name) in cases {
        let img = tensor4(&vals, shape);
        let (out, p) = color_jitter(img, identity(), 42);
        assert_eq!(
            p,
            ColorJitterParams {
                brightness: 1.0,
                contrast: 1.0,
                saturation: 1.0,
                hue_deg: 0.0
            }
        );
        assert_close(&to_vec(&out), &vals, 1e-5, 0.0, name);
    }
}

#[test]
fn brightness_hand_value() {
    let (vals, shape) = small_image();
    let cfg = config((1.5, 1.5), (1.0, 1.0), (1.0, 1.0), (0.0, 0.0));
    for seed in [0u64, 17, 999] {
        let img = tensor4(&vals, shape);
        let (out, p) = color_jitter(img, cfg, seed);
        assert_eq!(p.brightness, 1.5);
        let expected: Vec<f32> = vals.iter().map(|v| v * 1.5).collect();
        assert_close(&to_vec(&out), &expected, 1e-5, 0.0, "brightness *1.5");
    }
}

#[test]
fn contrast_hand_formula() {
    // [1, 3, 2, 2]: per-image mean over C,H,W.
    let vals = vec![
        0.10, 0.40, 0.70, 0.90, // R
        0.20, 0.50, 0.30, 0.80, // G
        0.30, 0.60, 0.20, 0.70, // B
    ];
    let shape = [1, 3, 2, 2];
    let cfg = config((1.0, 1.0), (2.0, 2.0), (1.0, 1.0), (0.0, 0.0));
    let mean: f32 = vals.iter().sum::<f32>() / (vals.len() as f32);
    let expected: Vec<f32> = vals.iter().map(|x| (x - mean) * 2.0 + mean).collect();

    let img = tensor4(&vals, shape);
    let (out, p) = color_jitter(img, cfg, 7);
    assert_eq!(p.contrast, 2.0);
    assert_close(&to_vec(&out), &expected, 1e-4, 0.0, "contrast 2x");
}

#[test]
fn contrast_mean_is_per_image_not_global() {
    // Two images with different means: batch of 2.
    let n = 2usize;
    let vals: Vec<f32> = (0..n * 3 * 2 * 2).map(|i| (i as f32) * 0.02).collect();
    let shape = [n, 3, 2, 2];
    let cfg = config((1.0, 1.0), (1.5, 1.5), (1.0, 1.0), (0.0, 0.0));
    let plane = 3 * 2 * 2;
    let mut expected = Vec::new();
    for i in 0..n {
        let chunk = &vals[i * plane..(i + 1) * plane];
        let mean: f32 = chunk.iter().sum::<f32>() / plane as f32;
        for x in chunk {
            expected.push((x - mean) * 1.5 + mean);
        }
    }
    let img = tensor4(&vals, shape);
    let (out, _) = color_jitter(img, cfg, 3);
    assert_close(&to_vec(&out), &expected, 1e-4, 0.0, "per-image contrast");
}

#[test]
fn saturation_zero_gives_bt601_gray() {
    let (vals, shape) = small_image();
    let cfg = config((1.0, 1.0), (1.0, 1.0), (0.0, 0.0), (0.0, 0.0));
    let img = tensor4(&vals, shape);
    let (out, p) = color_jitter(img, cfg, 5);
    assert_eq!(p.saturation, 0.0);
    let out_vals = to_vec(&out);
    // [1,3,2,2]: channel c plane starts at c*4, pixel p at p.
    for p_idx in 0..4 {
        let r = vals[p_idx];
        let g = vals[4 + p_idx];
        let b = vals[8 + p_idx];
        let gray = 0.299 * r + 0.587 * g + 0.114 * b;
        let expected = [gray, gray, gray];
        for (c, e) in expected.iter().enumerate() {
            let a = out_vals[c * 4 + p_idx];
            assert!(
                (a - e).abs() < 1e-5,
                "pixel {p_idx} channel {c}: got {a}, expected {e}"
            );
        }
    }
}

#[test]
fn saturation_two_extrapolates() {
    let (vals, shape) = small_image();
    let cfg = config((1.0, 1.0), (1.0, 1.0), (2.0, 2.0), (0.0, 0.0));
    let img = tensor4(&vals, shape);
    let (out, _) = color_jitter(img, cfg, 5);
    let out_vals = to_vec(&out);
    let mut expected = vec![0.0f32; vals.len()];
    for p_idx in 0..4 {
        let r = vals[p_idx];
        let g = vals[4 + p_idx];
        let b = vals[8 + p_idx];
        let gray = 0.299 * r + 0.587 * g + 0.114 * b;
        expected[p_idx] = gray + (r - gray) * 2.0;
        expected[4 + p_idx] = gray + (g - gray) * 2.0;
        expected[8 + p_idx] = gray + (b - gray) * 2.0;
    }
    assert_close(&out_vals, &expected, 1e-5, 0.0, "saturation 2x");
}

#[test]
fn hue_zero_is_identity() {
    let (vals, shape) = small_image();
    let cfg = config((1.0, 1.0), (1.0, 1.0), (1.0, 1.0), (0.0, 0.0));
    let img = tensor4(&vals, shape);
    let (out, p) = color_jitter(img, cfg, 11);
    assert_eq!(p.hue_deg, 0.0);
    assert_close(&to_vec(&out), &vals, 1e-5, 0.0, "hue 0 identity");
}

#[test]
fn hue_preserves_gray_pixels() {
    // Neutral gray image: same value in R, G, B for each pixel.
    let grays = [0.0f32, 0.2, 0.5, 0.8, 1.0, 0.35];
    let mut vals = Vec::new();
    for _c in 0..3 {
        vals.extend_from_slice(&grays);
    }
    let shape = [1, 3, 2, 3];
    for hue in [120.0f32, 240.0, 180.0, -60.0] {
        let cfg = config((1.0, 1.0), (1.0, 1.0), (1.0, 1.0), (hue, hue));
        let img = tensor4(&vals, shape);
        let (out, _) = color_jitter(img, cfg, 21);
        // Gray must stay gray: all channels equal per pixel (within tolerance).
        let ov = to_vec(&out);
        for p_idx in 0..grays.len() {
            let r = ov[p_idx];
            let g = ov[6 + p_idx];
            let b = ov[12 + p_idx];
            assert!(
                (r - g).abs() < 1e-5 && (r - b).abs() < 1e-5,
                "hue {hue}: pixel {p_idx} not gray: {r}, {g}, {b}"
            );
        }
    }
}

/// Reference combined YIQ hue matrix computed in the test from the documented
/// formula (f64).
fn ref_hue_matrix(hue_deg: f32) -> [[f64; 3]; 3] {
    let t = (hue_deg as f64).to_radians();
    let (s, c) = (t.sin(), t.cos());
    let fwd = [
        [0.299, 0.587, 0.114],
        [0.596, -0.274, -0.322],
        [0.211, -0.523, 0.312],
    ];
    let rot = [[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]];
    let inv = [
        [1.0, 0.956, 0.621],
        [1.0, -0.272, -0.647],
        [1.0, -1.106, 1.703],
    ];
    let mul = |a: [[f64; 3]; 3], b: [[f64; 3]; 3]| {
        let mut o = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                o[i][j] = (0..3).map(|k| a[i][k] * b[k][j]).sum();
            }
        }
        o
    };
    mul(inv, mul(rot, fwd))
}

#[test]
fn hue_180_pure_red_matches_yiq_reference() {
    let vals = vec![1.0f32, 0.0, 0.0]; // [1,3,1,1] pure red
    let shape = [1, 3, 1, 1];
    let cfg = config((1.0, 1.0), (1.0, 1.0), (1.0, 1.0), (180.0, 180.0));
    let img = tensor4(&vals, shape);
    let (out, p) = color_jitter(img, cfg, 2);
    assert_eq!(p.hue_deg, 180.0);

    let m = ref_hue_matrix(180.0);
    let rgb = [1.0f64, 0.0, 0.0];
    let expected: Vec<f32> = (0..3)
        .map(|i| (0..3).map(|j| m[i][j] * rgb[j]).sum::<f64>() as f32)
        .collect();
    assert_close(&to_vec(&out), &expected, 1e-4, 0.0, "hue 180 pure red");
}

#[test]
fn hue_preserves_chroma_magnitude_in_iq() {
    // A saturated color: chroma magnitude sqrt(I^2+Q^2) must be preserved by rotation.
    let rgb = [0.85f32, 0.25, 0.55];
    let vals = vec![rgb[0], rgb[1], rgb[2]];
    let shape = [1, 3, 1, 1];
    let iq = |r: f32, g: f32, b: f32| -> (f64, f64) {
        (
            0.596 * r as f64 - 0.274 * g as f64 - 0.322 * b as f64,
            0.211 * r as f64 - 0.523 * g as f64 + 0.312 * b as f64,
        )
    };
    let (i0, q0) = iq(rgb[0], rgb[1], rgb[2]);
    let mag0 = (i0 * i0 + q0 * q0).sqrt();

    for hue in [37.0f32, 120.0, -90.0, 215.5] {
        let cfg = config((1.0, 1.0), (1.0, 1.0), (1.0, 1.0), (hue, hue));
        let img = tensor4(&vals, shape);
        let (out, _) = color_jitter(img, cfg, 31);
        let ov = to_vec(&out);
        let (i1, q1) = iq(ov[0], ov[1], ov[2]);
        let mag1 = (i1 * i1 + q1 * q1).sqrt();
        // The 3x3 RGB matrix is rounded to f32 on the host, so allow ~2e-3.
        assert!(
            (mag1 - mag0).abs() < 2e-3,
            "hue {hue}: chroma magnitude not preserved: {mag0} vs {mag1}"
        );
    }
}

#[test]
fn gradient_finite_difference_mixed_config() {
    let shape = [1, 3, 3, 3];
    let n = 3 * 3 * 3;
    let base: Vec<f32> = (0..n)
        .map(|i| 0.08 + 0.11 * ((i * 7 % 11) as f32) + 0.03 * (i as f32))
        .collect();

    let cfg = config((0.7, 1.4), (0.8, 1.3), (0.6, 1.5), (30.0, 90.0));
    let seed = 2026u64;
    let weights: Vec<f32> = (0..n).map(|i| 1.0 + 0.13 * ((i % 5) as f32)).collect();

    // Fixed params from a forward call on the plain device.
    let (_, params) = color_jitter(tensor4(&base, shape), cfg, seed);
    assert!(params.brightness != 1.0 || params.contrast != 1.0 || params.saturation != 1.0);
    assert!(params.hue_deg != 0.0);

    // Reuse the sampled params by building a degenerate config (min == max).
    let fixed = config(
        (params.brightness, params.brightness),
        (params.contrast, params.contrast),
        (params.saturation, params.saturation),
        (params.hue_deg, params.hue_deg),
    );

    let loss = |vals: &[f32]| -> f32 {
        let t = tensor4(vals, shape);
        let (out, _) = color_jitter(t, fixed, seed);
        to_vec(&out)
            .iter()
            .zip(weights.iter())
            .map(|(a, w)| a * w)
            .sum::<f32>()
    };

    // Autodiff gradient.
    let dev = autodiff_device();
    let leaf = tensor4_on(&base, shape, &dev).require_grad();
    let (out, _) = color_jitter(leaf.clone(), fixed, seed);
    let loss_t = (out.reshape([n]).mul(tensor1_on(&weights, &dev)).sum()).reshape([1]);
    let grads = loss_t.backward();
    let analytic = to_vec(&leaf.grad(&grads).expect("image grad"));

    let numeric = central_diff(&base, 1e-2, loss);
    assert_grad_close(
        &analytic,
        &numeric,
        5e-3,
        2e-3,
        "color_jitter mixed-config grad",
    );
}

#[test]
#[should_panic(expected = "color_jitter")]
fn panic_wrong_channels() {
    let img = tensor4(&[0.5f32; 4 * 2 * 2], [1, 4, 2, 2]);
    let _ = color_jitter(img, identity(), 0);
}

#[test]
#[should_panic(expected = "color_jitter")]
fn panic_zero_n() {
    let img = tensor4(&[], [0, 3, 2, 2]);
    let _ = color_jitter(img, identity(), 0);
}

#[test]
#[should_panic(expected = "color_jitter")]
fn panic_zero_h() {
    let img = tensor4(&[], [1, 3, 0, 2]);
    let _ = color_jitter(img, identity(), 0);
}

#[test]
#[should_panic(expected = "color_jitter")]
fn panic_zero_w() {
    let img = tensor4(&[], [1, 3, 2, 0]);
    let _ = color_jitter(img, identity(), 0);
}

#[test]
#[should_panic(expected = "color_jitter")]
fn panic_min_greater_than_max() {
    let (vals, shape) = small_image();
    let img = tensor4(&vals, shape);
    let cfg = config((0.5, 1.5), (2.0, 1.0), (1.0, 1.0), (0.0, 0.0));
    let _ = color_jitter(img, cfg, 0);
}

#[test]
#[should_panic(expected = "color_jitter")]
fn panic_negative_brightness() {
    let (vals, shape) = small_image();
    let img = tensor4(&vals, shape);
    let cfg = config((-0.1, 1.0), (1.0, 1.0), (1.0, 1.0), (0.0, 0.0));
    let _ = color_jitter(img, cfg, 0);
}

#[test]
#[should_panic(expected = "color_jitter")]
fn panic_negative_contrast() {
    let (vals, shape) = small_image();
    let img = tensor4(&vals, shape);
    let cfg = config((1.0, 1.0), (-1.0, 1.0), (1.0, 1.0), (0.0, 0.0));
    let _ = color_jitter(img, cfg, 0);
}

#[test]
#[should_panic(expected = "color_jitter")]
fn panic_negative_saturation() {
    let (vals, shape) = small_image();
    let img = tensor4(&vals, shape);
    let cfg = config((1.0, 1.0), (1.0, 1.0), (-2.0, 1.0), (0.0, 0.0));
    let _ = color_jitter(img, cfg, 0);
}

#[test]
#[should_panic(expected = "color_jitter")]
fn panic_non_finite_brightness() {
    let (vals, shape) = small_image();
    let img = tensor4(&vals, shape);
    let cfg = config((f32::NAN, 1.0), (1.0, 1.0), (1.0, 1.0), (0.0, 0.0));
    let _ = color_jitter(img, cfg, 0);
}

#[test]
#[should_panic(expected = "color_jitter")]
fn panic_non_finite_hue() {
    let (vals, shape) = small_image();
    let img = tensor4(&vals, shape);
    let cfg = config((1.0, 1.0), (1.0, 1.0), (1.0, 1.0), (0.0, f32::INFINITY));
    let _ = color_jitter(img, cfg, 0);
}

#[test]
#[should_panic(expected = "color_jitter")]
fn panic_non_finite_contrast() {
    let (vals, shape) = small_image();
    let img = tensor4(&vals, shape);
    let cfg = config((1.0, 1.0), (f32::NEG_INFINITY, 1.0), (1.0, 1.0), (0.0, 0.0));
    let _ = color_jitter(img, cfg, 0);
}

#[test]
#[should_panic(expected = "color_jitter")]
fn panic_non_finite_saturation() {
    let (vals, shape) = small_image();
    let img = tensor4(&vals, shape);
    let cfg = config((1.0, 1.0), (1.0, 1.0), (0.0, f32::NAN), (0.0, 0.0));
    let _ = color_jitter(img, cfg, 0);
}
