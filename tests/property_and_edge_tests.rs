//! Property and edge-case hardening tests.
//!
//! Covers invariants across deterministic pseudo-random shapes and tiny edge sizes,
//! plus representative `#[should_panic]` checks across ops, losses and augmentations.
//! Uses only the public `burn_kornia` API and the shared `common` helpers.
//!
//! Tolerances (documented where used):
//! * Identity geometry (warp/resize/crop/flip/rot90) is exact up to f32 rounding:
//!   `atol = 1e-5` (rtol = 0).
//! * Constant-image filters (gaussian Border / sobel / laplacian) and rgb_to_gray
//!   weights: `atol = 1e-5`.
//! * Keypoint roundtrip through `params` and a synthetic inverse params:
//!   `atol = 1e-3` (coordinate magnitudes O(H/W), f32 inverse arithmetic).
//! * Symmetry comparisons (ssim/psnr/charbonnier/ms_ssim): exact same graph order
//!   swapped => `atol = 1e-5`.
//!
//! All pseudo-random data comes from a deterministic LCG implemented below (no `rand`).

mod common;

use burn::tensor::{Device, Tensor, TensorData};
use burn_kornia::{
    charbonnier, color_jitter, crop, flip, gaussian_blur2d, laplacian, ms_ssim, psnr, rand_augment,
    random_affine, random_erasing, resize, rgb_to_gray, rot90, sobel, ssim, transform_bboxes,
    transform_keypoints, warp_affine, BBox, ColorJitterConfig, FlipAxis, Interpolation,
    PaddingMode, RandAugmentConfig, RandomAffineConfig, RandomAffineParams, RandomErasingConfig,
    WarpOptions,
};
use common::*;

// ---------------------------------------------------------------------------
// Deterministic LCG (no external crate)
// ---------------------------------------------------------------------------

/// Simple 64-bit linear congruential generator (Numerical Recipes constants).
struct Lcg(u64);

impl Lcg {
    fn new(seed: u64) -> Self {
        Self(
            seed.wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407),
        )
    }
    fn next_u32(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }
    /// Uniform f32 in `[-1, 1)` (keeps values bounded so losses stay well-conditioned).
    fn next_f32(&mut self) -> f32 {
        let u = (self.next_u32() as f32) / (u32::MAX as f32 + 1.0);
        2.0 * u - 1.0
    }
    /// Uniform f32 in `[0, 1)`.
    fn unit(&mut self) -> f32 {
        0.5 * (self.next_f32() + 1.0)
    }
}

/// Deterministic pseudo-random image `[N, C, H, W]` with values in `[-1, 1)`.
fn random_image(seed: u64, shape: [usize; 4]) -> Vec<f32> {
    let len = shape.iter().product();
    let mut rng = Lcg::new(seed);
    (0..len).map(|_| rng.next_f32()).collect()
}

/// Pseudo-random positive image `[N, C, H, W]` with values in `[0.05, 1.0)`.
fn random_positive(seed: u64, shape: [usize; 4]) -> Vec<f32> {
    let len = shape.iter().product();
    let mut rng = Lcg::new(seed);
    (0..len).map(|_| 0.05 + 0.95 * rng.unit()).collect()
}

fn affine_identity_tensor(n: usize, device: &Device) -> Tensor<3> {
    // `[N, 2, 3]` with the identity 2x3 matrix repeated per batch element.
    let mut data = Vec::with_capacity(n * 6);
    for _ in 0..n {
        data.extend_from_slice(&[1.0f32, 0.0, 0.0, 0.0, 1.0, 0.0]);
    }
    Tensor::from_data(TensorData::new(data, [n, 2, 3]), device)
}

/// Representative shape list: N in {1,2}, C in {1,3}, tiny and non-square H/W.
const SHAPES: [[usize; 4]; 10] = [
    [1, 1, 1, 1],
    [1, 1, 1, 5],
    [1, 1, 5, 1],
    [1, 1, 2, 3],
    [2, 1, 3, 8],
    [1, 3, 8, 5],
    [2, 3, 5, 2],
    [2, 3, 8, 8],
    [1, 1, 4, 1],
    [2, 3, 1, 4],
];

fn bilinear(align_corners: bool) -> WarpOptions {
    WarpOptions {
        interpolation: Interpolation::Bilinear,
        padding: PaddingMode::Zeros,
        align_corners,
    }
}

// ---------------------------------------------------------------------------
// Invariants over random shapes
// ---------------------------------------------------------------------------

#[test]
fn warp_affine_identity_reproduces_input_both_align_corners() {
    let dev = base_device();
    for (i, shape) in SHAPES.iter().enumerate() {
        let data = random_image(100 + i as u64, *shape);
        let img = tensor4_on(&data, *shape, &dev);
        let n = shape[0];
        let (h, w) = (shape[2], shape[3]);
        for align_corners in [false, true] {
            let aff = affine_identity_tensor(n, &dev);
            let out = warp_affine(
                img.clone(),
                aff,
                (h, w),
                WarpOptions {
                    interpolation: Interpolation::Bilinear,
                    padding: PaddingMode::Zeros,
                    align_corners,
                },
            );
            assert_eq!(out.dims(), *shape, "shape changed for {shape:?}");
            let v = to_vec(&out);
            // Bilinear grid sampling at exact pixel centers: f32 rounding only.
            assert_close(
                &v,
                &data,
                1e-5,
                0.0,
                &format!("warp_affine identity {shape:?} ac={align_corners}"),
            );
        }
        // Nearest identity also reproduces input (interior exact); Flex-only forward.
        if !nearest_supported() {
            continue;
        }
        let out = warp_affine(
            img.clone(),
            affine_identity_tensor(n, &dev),
            (h, w),
            WarpOptions {
                interpolation: Interpolation::Nearest,
                padding: PaddingMode::Zeros,
                align_corners: false,
            },
        );
        assert_close(
            &to_vec(&out),
            &data,
            1e-5,
            0.0,
            &format!("warp_affine nearest {shape:?}"),
        );
    }
}

#[test]
fn resize_same_out_hw_reproduces_input() {
    let dev = base_device();
    for (i, shape) in SHAPES.iter().enumerate() {
        let data = random_image(200 + i as u64, *shape);
        let img = tensor4_on(&data, *shape, &dev);
        let (h, w) = (shape[2], shape[3]);
        for align_corners in [false, true] {
            let out = resize(img.clone(), (h, w), bilinear(align_corners));
            assert_eq!(out.dims(), *shape);
            assert_close(
                &to_vec(&out),
                &data,
                1e-5,
                0.0,
                &format!("resize identity {shape:?} ac={align_corners}"),
            );
        }
    }
}

#[test]
fn flip_twice_rot90_four_crop_full_are_identities() {
    let dev = base_device();
    for (i, shape) in SHAPES.iter().enumerate() {
        let data = random_image(300 + i as u64, *shape);
        let img = tensor4_on(&data, *shape, &dev);
        let (h, w) = (shape[2], shape[3]);

        for axis in [FlipAxis::Horizontal, FlipAxis::Vertical, FlipAxis::Both] {
            let out = flip(flip(img.clone(), axis), axis);
            assert_eq!(out.dims(), *shape);
            assert_close(
                &to_vec(&out),
                &data,
                1e-6,
                0.0,
                &format!("flip twice {shape:?} {axis:?}"),
            );
        }

        // rot90 applied 4 times returns input (also after 1,2,3 turns shape is expected).
        let mut x = img.clone();
        for k in 0..4 {
            x = rot90(x, 1);
            // After k+1 quarter turns: odd number of turns swaps H and W.
            let expected = if k % 2 == 0 {
                vec![shape[0], shape[1], shape[3], shape[2]]
            } else {
                vec![shape[0], shape[1], shape[2], shape[3]]
            };
            assert_eq!(
                x.dims().to_vec(),
                expected,
                "rot90 k={k} shape for {shape:?}"
            );
        }
        assert_close(
            &to_vec(&x),
            &data,
            1e-6,
            0.0,
            &format!("rot90 x4 {shape:?}"),
        );
        // Negative k is equivalent modulo 4.
        assert_close(
            &to_vec(&rot90(img.clone(), -1)),
            &to_vec(&rot90(img.clone(), 3)),
            0.0,
            0.0,
            "rot90 -1 vs 3",
        );

        let cropped = crop(img.clone(), 0, 0, h, w);
        assert_eq!(cropped.dims(), *shape);
        assert_close(
            &to_vec(&cropped),
            &data,
            0.0,
            0.0,
            &format!("crop full {shape:?}"),
        );
    }
}

#[test]
fn rgb_to_gray_shape_and_weights_on_random_pixels() {
    let dev = base_device();
    let shapes = [[1, 3, 1, 1], [1, 3, 2, 3], [2, 3, 5, 8], [2, 3, 8, 5]];
    for (i, shape) in shapes.iter().enumerate() {
        let data = random_image(400 + i as u64, *shape);
        let img = tensor4_on(&data, *shape, &dev);
        let gray = rgb_to_gray(img);
        let expected_shape = [shape[0], 1, shape[2], shape[3]];
        assert_eq!(gray.dims(), expected_shape);
        let mut expected = Vec::with_capacity(shape[0] * shape[2] * shape[3]);
        let hw = shape[2] * shape[3];
        for b in 0..shape[0] {
            let base = b * 3 * hw;
            for p in 0..hw {
                let r = data[base + p];
                let g = data[base + hw + p];
                let bl = data[base + 2 * hw + p];
                expected.push(0.299 * r + 0.587 * g + 0.114 * bl);
            }
        }
        // Exact weights: f32 evaluation of the same expression, atol 1e-5.
        assert_close(
            &to_vec(&gray),
            &expected,
            1e-5,
            0.0,
            &format!("rgb_to_gray {shape:?}"),
        );
    }
}

#[test]
fn filters_constant_preservation_and_zero_derivatives() {
    let shapes = [[1, 1, 1, 1], [1, 1, 3, 5], [2, 3, 8, 5], [1, 3, 5, 5]];
    for shape in shapes.iter() {
        let len: usize = shape.iter().product();
        for c in [0.0f32, 1.5, -2.25] {
            let img = tensor4(&vec![c; len], *shape);

            // gaussian_blur2d Border preserves a constant image (window sums to 1).
            let g = gaussian_blur2d(img.clone(), (3, 3), (1.0, 1.0), PaddingMode::Border);
            assert_eq!(g.dims(), *shape);
            assert_close(
                &to_vec(&g),
                &vec![c; len],
                1e-5,
                0.0,
                &format!("gaussian Border const {shape:?} c={c}"),
            );

            // sobel / laplacian are zero on a constant image (gradient of constant = 0).
            let (gx, gy) = sobel(img.clone());
            assert_eq!(gx.dims(), *shape);
            assert_eq!(gy.dims(), *shape);
            assert_close(
                &to_vec(&gx),
                &vec![0.0; len],
                1e-5,
                0.0,
                &format!("sobel gx const {shape:?}"),
            );
            assert_close(
                &to_vec(&gy),
                &vec![0.0; len],
                1e-5,
                0.0,
                &format!("sobel gy const {shape:?}"),
            );
            let lap = laplacian(img);
            assert_eq!(lap.dims(), *shape);
            assert_close(
                &to_vec(&lap),
                &vec![0.0; len],
                1e-5,
                0.0,
                &format!("laplacian const {shape:?}"),
            );
        }
    }
}

#[test]
fn loss_symmetry_and_nonnegativity() {
    let shapes = [[1, 1, 8, 8], [1, 3, 8, 5], [2, 1, 5, 8], [2, 3, 16, 16]];
    for (i, shape) in shapes.iter().enumerate() {
        let a = tensor4(&random_image(500 + i as u64, *shape), *shape);
        let b = tensor4(&random_image(600 + i as u64, *shape), *shape);

        // SSIM symmetry; ssim = 1 - mean(map), so >= -eps (map in (0,1] up to fp).
        let s_ab = scalar(&ssim(a.clone(), b.clone(), 3, 1.0));
        let s_ba = scalar(&ssim(b.clone(), a.clone(), 3, 1.0));
        assert!(s_ab.is_finite());
        assert!(
            (s_ab - s_ba).abs() <= 1e-5,
            "ssim asym {shape:?}: {s_ab} vs {s_ba}"
        );

        // PSNR symmetry & >= 0 (max_val = 2.0, images in [-1,1]).
        let p_ab = scalar(&psnr(a.clone(), b.clone(), 2.0));
        let p_ba = scalar(&psnr(b.clone(), a.clone(), 2.0));
        assert!(
            p_ab.is_finite() && p_ab >= 0.0,
            "psnr negative/non-finite {p_ab}"
        );
        assert!(
            (p_ab - p_ba).abs() <= 1e-5,
            "psnr asym {shape:?}: {p_ab} vs {p_ba}"
        );

        // Charbonnier symmetry & >= eps.
        let c_ab = scalar(&charbonnier(a.clone(), b.clone(), 1e-3));
        let c_ba = scalar(&charbonnier(b.clone(), a.clone(), 1e-3));
        assert!(c_ab.is_finite() && c_ab >= 0.0);
        assert!(
            (c_ab - c_ba).abs() <= 1e-5,
            "charbonnier asym {shape:?}: {c_ab} vs {c_ba}"
        );

        // MS-SSIM symmetry at >= 16x16 (only checked at [2,3,16,16]; SSIM-based
        // losses assume non-negative image-domain data, see below).
        if shape[2] >= 16 && shape[3] >= 16 {
            let pa = tensor4(&random_positive(700 + i as u64, *shape), *shape);
            let pb = tensor4(&random_positive(800 + i as u64, *shape), *shape);
            let m_ab = scalar(&ms_ssim(pa.clone(), pb.clone(), 3, 1.0));
            let m_ba = scalar(&ms_ssim(pb.clone(), pa.clone(), 3, 1.0));
            assert!(m_ab.is_finite(), "ms_ssim non-finite: {m_ab}");
            assert!(
                (m_ab - m_ba).abs() <= 1e-5,
                "ms_ssim asym: {m_ab} vs {m_ba}"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Augmentation invariants
// ---------------------------------------------------------------------------

#[test]
fn random_affine_replay_params_bounds_and_identity_config() {
    let dev = base_device();
    let shape = [2, 3, 8, 5];
    let data = random_image(700, shape);
    let img = tensor4_on(&data, shape, &dev);
    let cfg = RandomAffineConfig {
        degrees: (-25.0, 35.0),
        translate: (0.2, 0.1),
        scale: (0.7, 1.3),
        padding: PaddingMode::Border,
        interpolation: Interpolation::Bilinear,
        align_corners: false,
        same_on_batch: false,
    };
    for seed in 0..8u64 {
        let (a, pa) = random_affine(img.clone(), cfg, seed);
        let (b, pb) = random_affine(img.clone(), cfg, seed);
        assert_eq!(pa, pb, "same seed must replay params (seed {seed})");
        assert_eq!(a.dims(), shape);
        assert_eq!(
            to_vec(&a),
            to_vec(&b),
            "same seed must replay image (seed {seed})"
        );
        assert_eq!(pa.len(), shape[0]);
        for pa in &pa {
            assert!(pa.angle_deg >= -25.0 && pa.angle_deg <= 35.0);
            assert!(pa.translate_x >= -0.2 && pa.translate_x <= 0.2);
            assert!(pa.translate_y >= -0.1 && pa.translate_y <= 0.1);
            assert!(pa.scale >= 0.7 && pa.scale <= 1.3);
            // The image center moves by the sampled fraction of the width and height.
            let (h, w) = (shape[2] as f32, shape[3] as f32);
            let hw = (shape[2], shape[3]);
            let q = transform_keypoints(&[[w / 2.0, h / 2.0]], pa, hw, hw)[0];
            assert_close(
                &q,
                &[w / 2.0 + pa.translate_x * w, h / 2.0 + pa.translate_y * h],
                1e-4,
                0.0,
                "center translation",
            );
        }
    }

    // Identity config (0 degrees, 0 translate, scale 1) reproduces the input.
    let id_cfg = RandomAffineConfig {
        degrees: (0.0, 0.0),
        translate: (0.0, 0.0),
        scale: (1.0, 1.0),
        padding: PaddingMode::Zeros,
        interpolation: Interpolation::Bilinear,
        align_corners: false,
        same_on_batch: false,
    };
    let (out, p) = random_affine(img, id_cfg, 42);
    assert!(p.iter().all(|p| p.angle_deg == 0.0));
    assert_close(
        &to_vec(&out),
        &data,
        1e-5,
        0.0,
        "random_affine identity config",
    );
}

#[test]
fn color_jitter_identity_config_and_replay() {
    let dev = base_device();
    let shapes = [[1, 3, 1, 1], [1, 3, 2, 3], [2, 3, 5, 8]];
    for (i, shape) in shapes.iter().enumerate() {
        let data = random_positive(800 + i as u64, *shape);
        let img = tensor4_on(&data, *shape, &dev);
        let (out, params) = color_jitter(img.clone(), ColorJitterConfig::default(), 11);
        assert_eq!(out.dims(), *shape);
        let v = to_vec(&out);
        assert!(
            v.iter().all(|x| x.is_finite()),
            "non-finite color_jitter output"
        );
        assert_eq!(params.len(), shape[0]);
        for p in &params {
            assert!((p.brightness - 1.0).abs() < 1e-6);
            assert!((p.contrast - 1.0).abs() < 1e-6);
            assert!((p.saturation - 1.0).abs() < 1e-6);
            assert!(p.hue_deg.abs() < 1e-6);
        }
        // All-identity params => unchanged within 1e-5.
        assert_close(
            &v,
            &data,
            1e-5,
            0.0,
            &format!("color_jitter identity {shape:?}"),
        );

        // Same seed replay with non-trivial config.
        let cfg = ColorJitterConfig {
            brightness: (0.6, 1.4),
            contrast: (0.7, 1.3),
            saturation: (0.5, 1.5),
            hue: (-20.0, 20.0),
            same_on_batch: false,
        };
        let (a, pa) = color_jitter(img.clone(), cfg, 99);
        let (b, pb) = color_jitter(img.clone(), cfg, 99);
        assert_eq!(pa, pb);
        assert_eq!(to_vec(&a), to_vec(&b));
        for p in &pa {
            assert!(p.brightness >= 0.6 && p.brightness <= 1.4);
            assert!(p.hue_deg >= -20.0 && p.hue_deg <= 20.0);
        }
    }
}

#[test]
fn random_erasing_p0_none_and_p1_some_and_replay() {
    let dev = base_device();
    let shape = [2, 3, 6, 4];
    let data = random_image(900, shape);
    let img = tensor4_on(&data, shape, &dev);

    let p0 = RandomErasingConfig {
        p: 0.0,
        ..RandomErasingConfig::default()
    };
    for seed in 0..10u64 {
        let (out, region) = random_erasing(img.clone(), p0, seed);
        assert_eq!(region, [None; 2], "p=0 must return None (seed {seed})");
        assert_eq!(out.dims(), shape);
        assert_eq!(to_vec(&out), data, "p=0 must leave image unchanged");
    }

    let p1 = RandomErasingConfig {
        p: 1.0,
        ..RandomErasingConfig::default()
    };
    for seed in 0..10u64 {
        let (a, ra) = random_erasing(img.clone(), p1, seed);
        let (b, rb) = random_erasing(img.clone(), p1, seed);
        assert_eq!(ra, rb);
        assert_eq!(to_vec(&a), to_vec(&b));
        for r in ra {
            let r = r.expect("p=1 must return Some(region)");
            assert!(r.height >= 1 && r.height <= shape[2]);
            assert!(r.width >= 1 && r.width <= shape[3]);
            assert!(r.top + r.height <= shape[2]);
            assert!(r.left + r.width <= shape[3]);
        }
    }
}

#[test]
fn rand_augment_determinism_bounds_and_num_ops_zero() {
    let dev = base_device();
    let shape = [2, 3, 8, 8];
    let data = random_image(1000, shape);
    let img = tensor4_on(&data, shape, &dev);
    let cfg = RandAugmentConfig {
        num_ops: 4,
        affine: RandomAffineConfig {
            degrees: (-10.0, 10.0),
            translate: (0.05, 0.05),
            scale: (0.9, 1.1),
            ..RandomAffineConfig::default()
        },
        color: ColorJitterConfig {
            brightness: (0.8, 1.2),
            contrast: (0.8, 1.2),
            saturation: (0.8, 1.2),
            hue: (-10.0, 10.0),
            same_on_batch: false,
        },
        erasing: RandomErasingConfig {
            p: 0.5,
            ..RandomErasingConfig::default()
        },
    };
    for seed in [0u64, 1, 7, 123456789] {
        let ra = rand_augment(img.clone(), cfg, seed);
        let rb = rand_augment(img.clone(), cfg, seed);
        assert_eq!(ra.ops.len(), 4);
        assert_eq!(ra.ops, rb.ops, "ops must replay for seed {seed}");
        assert_eq!(ra.image.dims(), shape);
        assert_eq!(to_vec(&ra.image), to_vec(&rb.image));
        assert!(to_vec(&ra.image).iter().all(|x| x.is_finite()));
    }

    // num_ops = 0 returns a clone and empty ops, draws no RNG.
    let zero = RandAugmentConfig { num_ops: 0, ..cfg };
    let r = rand_augment(img.clone(), zero, 123);
    assert!(r.ops.is_empty());
    assert_eq!(to_vec(&r.image), data);
}

// ---------------------------------------------------------------------------
// Label helpers
// ---------------------------------------------------------------------------

#[test]
fn keypoint_roundtrip_with_synthetic_inverse_params() {
    let dev = base_device();
    let in_hw = (5usize, 8usize);
    let out_hw = (9usize, 6usize);
    let img = tensor4(&random_image(1100, [1, 1, 5, 8]), [1, 1, 5, 8]);
    let cfg = RandomAffineConfig {
        degrees: (-30.0, 30.0),
        translate: (0.15, 0.15),
        scale: (0.8, 1.2),
        padding: PaddingMode::Border,
        interpolation: Interpolation::Bilinear,
        align_corners: false,
        same_on_batch: false,
    };
    let mut lcg = Lcg::new(42);
    for seed in 0..6u64 {
        let (_warped, params) = random_affine(img.clone(), cfg, seed);
        let params = params[0];
        let points: Vec<[f32; 2]> = (0..8)
            .map(|_| [lcg.unit() * in_hw.1 as f32, lcg.unit() * in_hw.0 as f32])
            .collect();
        // Forward: input pixels -> output pixels (uses params.inverse() internally).
        let out_pts = transform_keypoints(&points, &params, in_hw, out_hw);
        // Synthetic params whose matrix is params.inverse(); transform_keypoints then
        // applies (synthetic.inverse()) = params.matrix, with dims swapped.
        let inv_matrix = params.inverse();
        let synthetic = RandomAffineParams {
            align_corners: false,
            angle_deg: 0.0,
            translate_x: 0.0,
            translate_y: 0.0,
            scale: 1.0,
            matrix: inv_matrix,
        };
        let back = transform_keypoints(&out_pts, &synthetic, out_hw, in_hw);
        for (p, q) in points.iter().zip(back.iter()) {
            assert!(
                (p[0] - q[0]).abs() <= 1e-3 && (p[1] - q[1]).abs() <= 1e-3,
                "keypoint roundtrip seed {seed}: input {p:?} -> back {q:?} (tol 1e-3)"
            );
        }
    }
    let _ = &dev;
}

#[test]
fn bbox_clamped_within_output_bounds() {
    let dev = base_device();
    let img = tensor4(&random_image(1200, [1, 1, 5, 8]), [1, 1, 5, 8]);
    let in_hw = (5usize, 8usize);
    let out_hw = (4usize, 6usize);
    let (out_w, out_h) = (out_hw.1 as f32, out_hw.0 as f32);
    let cfg = RandomAffineConfig {
        degrees: (-45.0, 45.0),
        translate: (0.4, 0.4),
        scale: (0.5, 1.8),
        padding: PaddingMode::Zeros,
        interpolation: Interpolation::Bilinear,
        align_corners: false,
        same_on_batch: false,
    };
    let mut lcg = Lcg::new(77);
    for seed in 0..12u64 {
        let (_w, params) = random_affine(img.clone(), cfg, seed);
        let params = params[0];
        // Boxes deliberately near/over the borders, plus in-bounds boxes.
        let boxes = vec![
            BBox {
                x_min: 0.0,
                y_min: 0.0,
                x_max: 8.0,
                y_max: 5.0,
            },
            BBox {
                x_min: -3.0,
                y_min: -2.0,
                x_max: 2.0,
                y_max: 1.0,
            },
            BBox {
                x_min: 6.0,
                y_min: 4.0,
                x_max: 12.0,
                y_max: 9.0,
            },
            BBox {
                x_min: lcg.unit() * 4.0,
                y_min: lcg.unit() * 3.0,
                x_max: 4.0 + lcg.unit() * 4.0,
                y_max: 3.0 + lcg.unit() * 2.0,
            },
        ];
        let out = transform_bboxes(&boxes, &params, in_hw, out_hw);
        assert_eq!(out.len(), boxes.len());
        for (j, b) in out.iter().enumerate() {
            assert!(
                b.x_min.is_finite()
                    && b.y_min.is_finite()
                    && b.x_max.is_finite()
                    && b.y_max.is_finite()
            );
            assert!(
                b.x_min >= 0.0 && b.x_max <= out_w,
                "bbox {j} x out of bounds: {b:?}"
            );
            assert!(
                b.y_min >= 0.0 && b.y_max <= out_h,
                "bbox {j} y out of bounds: {b:?}"
            );
            assert!(
                b.x_min <= b.x_max && b.y_min <= b.y_max,
                "bbox {j} inverted: {b:?}"
            );
        }
    }
    let _ = &dev;
}

// ---------------------------------------------------------------------------
// Edge sizes
// ---------------------------------------------------------------------------

#[test]
fn edge_1x1_identities() {
    let dev = base_device();
    let data = vec![0.375f32];
    let shape = [1, 1, 1, 1];
    let img = tensor4_on(&data, shape, &dev);

    for align_corners in [false, true] {
        let w = warp_affine(
            img.clone(),
            affine_identity_tensor(1, &dev),
            (1, 1),
            bilinear(align_corners),
        );
        assert_close(
            &to_vec(&w),
            &data,
            1e-5,
            0.0,
            &format!("1x1 warp ac={align_corners}"),
        );
        let r = resize(img.clone(), (1, 1), bilinear(align_corners));
        assert_close(
            &to_vec(&r),
            &data,
            1e-5,
            0.0,
            &format!("1x1 resize ac={align_corners}"),
        );
    }
    let c = crop(img.clone(), 0, 0, 1, 1);
    assert_close(&to_vec(&c), &data, 0.0, 0.0, "1x1 crop");
    for axis in [FlipAxis::Horizontal, FlipAxis::Vertical, FlipAxis::Both] {
        let f = flip(img.clone(), axis);
        assert_close(&to_vec(&f), &data, 0.0, 0.0, "1x1 flip");
    }
    for k in [0, 1, 2, 3, -1] {
        let r = rot90(img.clone(), k);
        assert_eq!(r.dims(), shape);
        assert_close(&to_vec(&r), &data, 0.0, 0.0, &format!("1x1 rot90 k={k}"));
    }
}

#[test]
fn edge_strip_rot90_swaps_shape() {
    let dev = base_device();
    let data_1x4 = vec![1.0f32, 2.0, 3.0, 4.0];
    let img = tensor4_on(&data_1x4, [1, 1, 1, 4], &dev);
    let r1 = rot90(img.clone(), 1);
    assert_eq!(r1.dims(), [1, 1, 4, 1]);
    // 90 CCW of [1,2,3,4] row is a column [4?] per mapping out[j,i]=x[i,W-1-j]:
    // out[y',x'] = x[x', W-1-y'] = x[0, 4-1-y'] => y'=0 -> 4, y'=1 -> 3, y'=2 -> 2, y'=3 -> 1.
    assert_eq!(to_vec(&r1), vec![4.0, 3.0, 2.0, 1.0]);
    let back = rot90(r1.clone(), 3);
    assert_eq!(back.dims(), [1, 1, 1, 4]);
    assert_eq!(to_vec(&back), data_1x4);

    let data_4x1 = vec![1.0f32, 2.0, 3.0, 4.0];
    let col = tensor4_on(&data_4x1, [1, 1, 4, 1], &dev);
    let rc = rot90(col.clone(), 1);
    assert_eq!(rc.dims(), [1, 1, 1, 4]);
    // out[y',x'] = x[x', W-1-y']; W=1 => x[0,0] for y'=0..3, x'=0..3: out[0,x'] = x[x',0] = 1,2,3,4.
    assert_eq!(to_vec(&rc), vec![1.0, 2.0, 3.0, 4.0]);
    let back_c = rot90(rc, 3);
    assert_eq!(back_c.dims(), [1, 1, 4, 1]);
    assert_eq!(to_vec(&back_c), data_4x1);
}

#[test]
fn edge_1x1_filters_losses_and_augmentations() {
    let img = tensor4(&[0.5f32], [1, 1, 1, 1]);

    // gaussian Zeros and Border on 1x1 are finite; Border preserves the constant.
    // Reflection padding is rejected by Burn when the pad (1) >= dim (1), so only
    // Zeros and Border are exercised at 1x1.
    for pad in [PaddingMode::Zeros, PaddingMode::Border] {
        let g = gaussian_blur2d(img.clone(), (3, 3), (1.0, 1.0), pad);
        assert_eq!(g.dims(), [1, 1, 1, 1]);
        let v = to_vec(&g);
        assert!(v[0].is_finite(), "gaussian 1x1 pad={pad:?} non-finite");
        if pad == PaddingMode::Border {
            assert!(
                (v[0] - 0.5).abs() <= 1e-5,
                "gaussian Border 1x1 constant: {}",
                v[0]
            );
        }
    }
    let (gx, gy) = sobel(img.clone());
    assert!(to_vec(&gx)[0].is_finite() && to_vec(&gy)[0].is_finite());
    assert!(to_vec(&laplacian(img.clone()))[0].is_finite());

    // ssim 1x1 window 3 is finite (reflect-padded conv, C1/C2 constants).
    let s = scalar(&ssim(img.clone(), img.clone(), 3, 1.0));
    assert!(s.is_finite(), "ssim 1x1 window 3 non-finite: {s}");
    assert!(s.abs() <= 1e-4, "ssim(x,x) should be ~0, got {s}");
    let m = scalar(&ssim(
        img.clone(),
        tensor4(&[-0.5f32], [1, 1, 1, 1]),
        3,
        1.0,
    ));
    assert!(m.is_finite());
    let smap = burn_kornia::ssim_map(img.clone(), img.clone(), 3, 1.0);
    assert_eq!(smap.dims(), [1, 1, 1, 1]);
    assert!(to_vec(&smap).iter().all(|x| x.is_finite()));

    // psnr/charbonnier on 1x1: charbonnier(x,x) == eps; psnr(x,x) is +inf by formula
    // 10*log10(max_val^2 / mse) with mse=0 (correct degenerate limit), so check a
    // non-identical pair is finite and non-negative instead.
    let psnr_diff = scalar(&psnr(img.clone(), tensor4(&[0.0f32], [1, 1, 1, 1]), 1.0));
    assert!(
        psnr_diff.is_finite() && psnr_diff >= 0.0,
        "psnr 1x1 finite: {psnr_diff}"
    );
    let ch = scalar(&charbonnier(img.clone(), img.clone(), 1e-3));
    assert!(
        (ch - 1e-3).abs() <= 1e-5,
        "charbonnier(x,x) expected eps, got {ch}"
    );

    // ms_ssim 16x16 finite.
    let shape = [1, 1, 16, 16];
    let small = tensor4(&random_positive(1300, shape), shape);
    let other = tensor4(&random_positive(1301, shape), shape);
    let ms = scalar(&ms_ssim(small.clone(), other.clone(), 3, 1.0));
    assert!(ms.is_finite(), "ms_ssim 16x16 non-finite: {ms}");

    // random_erasing 1x1 p=1 -> Some region {0,0,1,1}, fills with value.
    let er = random_erasing(
        img.clone(),
        RandomErasingConfig {
            p: 1.0,
            value: 0.0,
            ..RandomErasingConfig::default()
        },
        5,
    );
    let r = er.1[0].expect("p=1 1x1 must erase");
    assert_eq!((r.top, r.left, r.height, r.width), (0, 0, 1, 1));
    assert_eq!(to_vec(&er.0), vec![0.0]);

    // color_jitter [1,3,1,1] finite with non-trivial config.
    let rgb1 = tensor4(&[0.2f32, 0.4, 0.8], [1, 3, 1, 1]);
    let cj = color_jitter(
        rgb1,
        ColorJitterConfig {
            brightness: (0.5, 1.5),
            contrast: (0.5, 1.5),
            saturation: (0.5, 1.5),
            hue: (-30.0, 30.0),
            same_on_batch: false,
        },
        3,
    );
    assert_eq!(cj.0.dims(), [1, 3, 1, 1]);
    assert!(to_vec(&cj.0).iter().all(|x| x.is_finite()));
}

// ---------------------------------------------------------------------------
// Panic checks (representative invalid shapes/configs across ops/losses/aug)
// ---------------------------------------------------------------------------

#[test]
#[should_panic]
fn panic_warp_affine_wrong_affine_shape() {
    let dev = base_device();
    let img = tensor4(&[0.0; 4], [1, 1, 2, 2]);
    // affine [1,3,3] instead of [1,2,3].
    let aff = Tensor::<3>::zeros([1, 3, 3], &dev);
    let _ = warp_affine(img, aff, (2, 2), WarpOptions::default());
}

#[test]
#[should_panic]
fn panic_warp_affine_zero_out_hw() {
    let dev = base_device();
    let img = tensor4(&[0.0; 4], [1, 1, 2, 2]);
    let _ = warp_affine(
        img,
        affine_identity_tensor(1, &dev),
        (0, 2),
        WarpOptions::default(),
    );
}

#[test]
#[should_panic]
fn panic_warp_perspective_wrong_matrix_shape() {
    let dev = base_device();
    let img = tensor4(&[0.0; 4], [1, 1, 2, 2]);
    // matrix must be [N,3,3]; pass [1,2,3] instead.
    let m = Tensor::<3>::zeros([1, 2, 3], &dev);
    let _ = burn_kornia::warp_perspective(img, m, (2, 2), WarpOptions::default());
}

#[test]
#[should_panic]
fn panic_remap_wrong_grid_last_dim() {
    let dev = base_device();
    let img = tensor4(&[0.0; 4], [1, 1, 2, 2]);
    let grid = Tensor::<4>::zeros([1, 2, 2, 3], &dev);
    let _ = burn_kornia::remap(img, grid, WarpOptions::default());
}

#[test]
#[should_panic]
fn panic_resize_zero_out_hw() {
    let img = tensor4(&[0.0; 4], [1, 1, 2, 2]);
    let _ = resize(img, (2, 0), WarpOptions::default());
}

#[test]
#[should_panic]
fn panic_crop_out_of_bounds() {
    let img = tensor4(&[0.0; 4], [1, 1, 2, 2]);
    let _ = crop(img, 0, 0, 3, 2);
}

#[test]
#[should_panic]
fn panic_crop_zero_size() {
    let img = tensor4(&[0.0; 4], [1, 1, 2, 2]);
    let _ = crop(img, 0, 0, 0, 2);
}

#[test]
#[should_panic]
fn panic_gaussian_even_kernel() {
    let img = tensor4(&[0.0; 4], [1, 1, 2, 2]);
    let _ = gaussian_blur2d(img, (2, 3), (1.0, 1.0), PaddingMode::Zeros);
}

#[test]
#[should_panic]
fn panic_gaussian_sigma_nonpositive() {
    let img = tensor4(&[0.0; 4], [1, 1, 2, 2]);
    let _ = gaussian_blur2d(img, (3, 3), (0.0, 1.0), PaddingMode::Zeros);
}

#[test]
#[should_panic]
fn panic_rgb_to_gray_wrong_channels() {
    let img = tensor4(&[0.0; 4], [1, 1, 2, 2]);
    let _ = rgb_to_gray(img);
}

#[test]
#[should_panic]
fn panic_ssim_shape_mismatch() {
    let a = tensor4(&[0.0; 4], [1, 1, 2, 2]);
    let b = tensor4(&[0.0; 6], [1, 1, 2, 3]);
    let _ = ssim(a, b, 3, 1.0);
}

#[test]
#[should_panic]
fn panic_ssim_even_window() {
    let a = tensor4(&[0.0; 4], [1, 1, 2, 2]);
    let _ = ssim(a.clone(), a, 4, 1.0);
}

#[test]
#[should_panic]
fn panic_ms_ssim_small_hw() {
    let a = tensor4(&[0.0; 64], [1, 1, 8, 8]);
    let _ = ms_ssim(a.clone(), a, 3, 1.0);
}

#[test]
#[should_panic]
fn panic_psnr_nonpositive_max_val() {
    let a = tensor4(&[0.0; 4], [1, 1, 2, 2]);
    let _ = psnr(a.clone(), a, 0.0);
}

#[test]
#[should_panic]
fn panic_charbonnier_nonpositive_eps() {
    let a = tensor4(&[0.0; 4], [1, 1, 2, 2]);
    let _ = charbonnier(a.clone(), a, 0.0);
}

#[test]
#[should_panic]
fn panic_random_affine_bad_scale_range() {
    let img = tensor4(&[0.0; 4], [1, 1, 2, 2]);
    let cfg = RandomAffineConfig {
        scale: (1.5, 1.0),
        ..RandomAffineConfig::default()
    };
    let _ = random_affine(img, cfg, 1);
}

#[test]
#[should_panic]
fn panic_color_jitter_wrong_channels() {
    let img = tensor4(&[0.0; 4], [1, 1, 2, 2]);
    let _ = color_jitter(img, ColorJitterConfig::default(), 1);
}

#[test]
#[should_panic]
fn panic_color_jitter_negative_brightness() {
    let img = tensor4(&[0.0; 12], [1, 3, 2, 2]);
    let cfg = ColorJitterConfig {
        brightness: (-0.1, 1.0),
        ..ColorJitterConfig::default()
    };
    let _ = color_jitter(img, cfg, 1);
}

#[test]
#[should_panic]
fn panic_random_erasing_bad_area() {
    let img = tensor4(&[0.0; 4], [1, 1, 2, 2]);
    let cfg = RandomErasingConfig {
        area: (0.5, 0.2),
        ..RandomErasingConfig::default()
    };
    let _ = random_erasing(img, cfg, 1);
}

#[test]
#[should_panic]
fn panic_random_erasing_p_out_of_range() {
    let img = tensor4(&[0.0; 4], [1, 1, 2, 2]);
    let cfg = RandomErasingConfig {
        p: 1.5,
        ..RandomErasingConfig::default()
    };
    let _ = random_erasing(img, cfg, 1);
}

#[test]
#[should_panic]
fn panic_rand_augment_non_rgb() {
    let img = tensor4(&[0.0; 4], [1, 1, 2, 2]);
    let _ = rand_augment(img, RandAugmentConfig::default(), 1);
}

#[test]
#[should_panic]
fn panic_rand_augment_num_ops_too_large() {
    let img = tensor4(&[0.0; 12], [1, 3, 2, 2]);
    let cfg = RandAugmentConfig {
        num_ops: 17,
        ..RandAugmentConfig::default()
    };
    let _ = rand_augment(img, cfg, 1);
}
