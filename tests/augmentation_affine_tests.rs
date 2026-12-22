//! Tests for seeded random affine augmentation and label helpers.

mod common;

use burn::tensor::{Device, Tensor};
use burn_kornia::augmentation::{
    transform_bboxes, transform_keypoints, transform_mask, BBox, RandomAffineConfig,
    RandomAffineParams,
};
use burn_kornia::ops::warp_affine;
use burn_kornia::{Interpolation, PaddingMode, WarpOptions};
use common::*;

/// `random_affine` with one draw for the whole batch, which every image must report.
fn random_affine(
    image: Tensor<4>,
    config: RandomAffineConfig,
    seed: u64,
) -> (Tensor<4>, RandomAffineParams) {
    let n = image.dims()[0];
    let config = RandomAffineConfig {
        same_on_batch: true,
        ..config
    };
    let (out, params) = burn_kornia::random_affine(image, config, seed);
    assert_eq!(params, vec![params[0]; n]);
    (out, params[0])
}

fn affine_from_matrix(matrix: [[f32; 3]; 2], n: usize, device: &Device) -> Tensor<3> {
    let mut data = Vec::with_capacity(n * 6);
    for _ in 0..n {
        data.extend_from_slice(&matrix[0]);
        data.extend_from_slice(&matrix[1]);
    }
    Tensor::from_data(burn::tensor::TensorData::new(data, [n, 2, 3]), device)
}

fn compose3(a: [[f32; 3]; 2], b: [[f32; 3]; 2]) -> [[f32; 3]; 3] {
    let a3 = [
        [a[0][0], a[0][1], a[0][2]],
        [a[1][0], a[1][1], a[1][2]],
        [0.0, 0.0, 1.0],
    ];
    let b3 = [
        [b[0][0], b[0][1], b[0][2]],
        [b[1][0], b[1][1], b[1][2]],
        [0.0, 0.0, 1.0],
    ];
    let mut out = [[0.0f32; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = (0..3).map(|k| a3[i][k] * b3[k][j]).sum();
        }
    }
    out
}

#[test]
fn determinism_same_seed_and_different_seed() {
    let dev = base_device();
    let img = tensor4(&[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], [1, 1, 3, 3]);
    let cfg = RandomAffineConfig::default();

    let (out_a, p_a) = random_affine(img.clone(), cfg, 12345);
    let (out_b, p_b) = random_affine(img.clone(), cfg, 12345);
    assert_eq!(p_a, p_b);
    let va = to_vec(&out_a);
    let vb = to_vec(&out_b);
    assert_eq!(va, vb);
    assert_eq!(out_a.dims(), [1, 1, 3, 3]);

    // Different seeds must change at least one sampled parameter.
    for seed in [12346u64, 7, 999] {
        let (_, p_c) = random_affine(img.clone(), cfg, seed);
        assert!(
            p_a != p_c,
            "seed {seed} produced identical params to seed 12345: {p_a:?}"
        );
    }
    let _ = dev;
}

#[test]
fn sampled_params_within_configured_ranges() {
    let img = tensor4(&[0.0; 16], [1, 1, 4, 4]);
    let cfg = RandomAffineConfig {
        degrees: (-30.0, 40.0),
        translate: (0.25, 0.15),
        scale: (0.5, 2.0),
        padding: PaddingMode::Border,
        interpolation: Interpolation::Bilinear,
        align_corners: false,
        same_on_batch: false,
    };
    for seed in 0..20u64 {
        let (_out, p) = random_affine(img.clone(), cfg, seed);
        assert!(
            p.angle_deg >= -30.0 && p.angle_deg <= 40.0,
            "seed {seed}: angle {} out of range",
            p.angle_deg
        );
        assert!(
            p.translate_x >= -0.25 && p.translate_x <= 0.25,
            "seed {seed}: tx {} out of range",
            p.translate_x
        );
        assert!(
            p.translate_y >= -0.15 && p.translate_y <= 0.15,
            "seed {seed}: ty {} out of range",
            p.translate_y
        );
        assert!(
            p.scale >= 0.5 && p.scale <= 2.0,
            "seed {seed}: scale {} out of range",
            p.scale
        );
    }
}

#[test]
fn identity_config_matches_input() {
    let data: Vec<f32> = (0..36).map(|i| i as f32 * 0.1 - 1.0).collect();
    let img = tensor4(&data, [1, 3, 3, 4]);
    for align_corners in [false, true] {
        let cfg = RandomAffineConfig {
            degrees: (0.0, 0.0),
            translate: (0.0, 0.0),
            scale: (1.0, 1.0),
            padding: PaddingMode::Zeros,
            interpolation: Interpolation::Bilinear,
            align_corners,
            same_on_batch: false,
        };
        let (out, p) = random_affine(img.clone(), cfg, 42);
        assert_eq!(p.angle_deg, 0.0);
        assert_eq!(p.translate_x, 0.0);
        assert_eq!(p.translate_y, 0.0);
        assert_eq!(p.scale, 1.0);
        assert_eq!(p.matrix, [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);
        assert_eq!(out.dims(), img.dims());
        assert_close(
            &to_vec(&out),
            &to_vec(&img),
            1e-5,
            0.0,
            &format!("identity align_corners={align_corners}"),
        );
    }
}

#[test]
fn known_90_degree_rotation_align_corners_true() {
    // 3x3 image with distinct values 1..9.
    let data: Vec<f32> = (1..=9).map(|v| v as f32).collect();
    let img = tensor4(&data, [1, 1, 3, 3]);
    let cfg = RandomAffineConfig {
        degrees: (90.0, 90.0),
        translate: (0.0, 0.0),
        scale: (1.0, 1.0),
        padding: PaddingMode::Zeros,
        interpolation: Interpolation::Bilinear,
        align_corners: true,
        same_on_batch: false,
    };
    let (out, p) = random_affine(img.clone(), cfg, 0);
    let c = (90.0f32.to_radians()).cos();
    let s = (90.0f32.to_radians()).sin();
    // Matrix formula, numerically checked (cos 90 ~ 0, sin 90 ~ 1).
    assert!(c.abs() < 1e-6, "cos(90) = {c}");
    assert!((s - 1.0).abs() < 1e-6, "sin(90) = {s}");
    let expect_m = [
        [c / p.scale, s / p.scale, 0.0],
        [-s / p.scale, c / p.scale, 0.0],
    ];
    for r in 0..2 {
        for col in 0..3 {
            assert!((p.matrix[r][col] - expect_m[r][col]).abs() < 1e-6);
        }
    }
    // mapping: clockwise, so x_in = y_out, y_in = -x_out (align_corners=true on 3x3 -> -1,0,1).
    let mut expected = vec![0.0f32; 9];
    for oy in 0..3usize {
        for ox in 0..3usize {
            let x_out = ox as f32 - 1.0;
            let y_out = oy as f32 - 1.0;
            let x_in = y_out;
            let y_in = -x_out;
            let ix = (x_in + 1.0) as usize;
            let iy = (y_in + 1.0) as usize;
            expected[oy * 3 + ox] = data[iy * 3 + ix];
        }
    }
    assert_close(&to_vec(&out), &expected, 1e-4, 0.0, "known 90deg rotation");

    // Also compare directly against warp_affine with the same matrix.
    let direct = warp_affine(
        img,
        affine_from_matrix(p.matrix, 1, &base_device()),
        (3, 3),
        WarpOptions {
            interpolation: Interpolation::Bilinear,
            padding: PaddingMode::Zeros,
            align_corners: true,
        },
    );
    assert_close(&to_vec(&out), &to_vec(&direct), 1e-6, 0.0, "vs direct warp");
}

#[test]
fn gradient_matches_finite_difference_wrt_image() {
    let dev = autodiff_device();
    let data = vec![0.2f32, 0.5, 0.1, 0.8, 0.4, 0.9, 0.3, 0.7, 0.6];
    let cfg = RandomAffineConfig {
        degrees: (-20.0, 20.0),
        translate: (0.1, 0.1),
        scale: (0.9, 1.1),
        padding: PaddingMode::Zeros,
        interpolation: Interpolation::Bilinear,
        align_corners: false,
        same_on_batch: false,
    };
    let seed = 7u64;
    let weights = [0.5f32, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5];

    let leaf = Tensor::<4>::from_data(
        burn::tensor::TensorData::new(data.clone(), [1, 1, 3, 3]),
        &dev,
    )
    .require_grad();
    let (out, _p) = random_affine(leaf.clone(), cfg, seed);
    let w = Tensor::<4>::from_data(
        burn::tensor::TensorData::new(weights.to_vec(), [1, 1, 3, 3]),
        &base_device(),
    );
    let loss = (out * w).sum();
    let grads = loss.backward();
    let analytic = to_vec(&leaf.grad(&grads).expect("image gradient must exist"));

    let plain_dev = base_device();
    let f = |x: &[f32]| -> f32 {
        let img = tensor4_on(x, [1, 1, 3, 3], &plain_dev);
        let (o, _) = random_affine(img, cfg, seed);
        let v = to_vec(&o);
        v.iter().zip(weights.iter()).map(|(a, b)| a * b).sum()
    };
    let numeric = central_diff(&data, 1e-2, f);
    // Central-difference error O(eps^2) plus f32 roundoff; eps=1e-2, tolerance ~2e-2.
    assert_grad_close(&analytic, &numeric, 2e-2, 2e-2, "random_affine image grad");
}

#[test]
fn inverse_composition_and_hand_checked_inverse() {
    let cfg = RandomAffineConfig::default();
    let img = tensor4(&[0.1f32; 16], [1, 1, 4, 4]);
    let (_, p) = random_affine(img, cfg, 2026);
    let inv = p.inverse();
    let ident = compose3(p.matrix, inv);
    let expected_ident = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for i in 0..3 {
        for j in 0..3 {
            assert!(
                (ident[i][j] - expected_ident[i][j]).abs() < 1e-4,
                "compose mismatch at [{i}][{j}]: {} vs {}",
                ident[i][j],
                expected_ident[i][j]
            );
        }
    }
    let ident2 = compose3(inv, p.matrix);
    for i in 0..3 {
        for j in 0..3 {
            assert!((ident2[i][j] - expected_ident[i][j]).abs() < 1e-4);
        }
    }

    // Hand-checked: matrix = [[0,-1,0.2],[1,0,-0.1]], det = 1.
    let known = RandomAffineParams {
        align_corners: false,
        angle_deg: 90.0,
        translate_x: 0.2,
        translate_y: -0.1,
        scale: 1.0,
        matrix: [[0.0, -1.0, 0.2], [1.0, 0.0, -0.1]],
    };
    let ki = known.inverse();
    // L_inv = [[0,1],[-1,0]], t_inv = -L_inv*[0.2,-0.1] = [0.1, 0.2].
    let expected_ki = [[0.0, 1.0, 0.1], [-1.0, 0.0, 0.2]];
    for r in 0..2 {
        for col in 0..3 {
            assert!(
                (ki[r][col] - expected_ki[r][col]).abs() < 1e-6,
                "inverse[{r}][{col}]: got {}, expected {}",
                ki[r][col],
                expected_ki[r][col]
            );
        }
    }
}

#[test]
fn labels_identity_preserves_bboxes_and_keypoints() {
    let params = RandomAffineParams {
        align_corners: false,
        angle_deg: 0.0,
        translate_x: 0.0,
        translate_y: 0.0,
        scale: 1.0,
        matrix: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
    };
    let boxes = [
        BBox {
            x_min: 1.0,
            y_min: 2.0,
            x_max: 5.0,
            y_max: 7.0,
        },
        BBox {
            x_min: 0.5,
            y_min: 0.25,
            x_max: 9.5,
            y_max: 3.75,
        },
    ];
    let out_boxes = transform_bboxes(&boxes, &params, (20, 12), (20, 12));
    assert_eq!(out_boxes.len(), 2);
    for (a, b) in boxes.iter().zip(out_boxes.iter()) {
        assert!((a.x_min - b.x_min).abs() < 1e-4);
        assert!((a.y_min - b.y_min).abs() < 1e-4);
        assert!((a.x_max - b.x_max).abs() < 1e-4);
        assert!((a.y_max - b.y_max).abs() < 1e-4);
    }
    let pts = [[3.0f32, 4.0], [11.5, 0.5]];
    let out_pts = transform_keypoints(&pts, &params, (20, 12), (20, 12));
    for (a, b) in pts.iter().zip(out_pts.iter()) {
        assert!((a[0] - b[0]).abs() < 1e-4);
        assert!((a[1] - b[1]).abs() < 1e-4);
    }
}

#[test]
fn labels_translation_and_scale_hand_computed() {
    // Matrix maps output->input with tx = -0.2, so inverse maps input->output with +0.2.
    let inv_tx = RandomAffineParams {
        align_corners: false,
        angle_deg: 0.0,
        translate_x: -0.2,
        translate_y: 0.0,
        scale: 1.0,
        matrix: [[1.0, 0.0, -0.2], [0.0, 1.0, 0.0]],
    };
    let in_hw = (10, 20);
    let out_hw = (10, 20);
    let pts = [[10.0f32, 5.0], [2.0, 2.0]];
    let out = transform_keypoints(&pts, &inv_tx, in_hw, out_hw);
    // x shifts by +0.2 * W/2 = +2.0 px for W=20.
    assert_close(&out[0], &[12.0, 5.0], 1e-4, 0.0, "tx=+0.2 keypoint 0");
    assert_close(&out[1], &[4.0, 2.0], 1e-4, 0.0, "tx=+0.2 keypoint 1");

    // Opposite sign: matrix tx = +0.2 shifts input->output x by -2.0 px.
    let fwd_tx = RandomAffineParams {
        align_corners: false,
        angle_deg: 0.0,
        translate_x: 0.2,
        translate_y: 0.0,
        scale: 1.0,
        matrix: [[1.0, 0.0, 0.2], [0.0, 1.0, 0.0]],
    };
    let out2 = transform_keypoints(&pts, &fwd_tx, in_hw, out_hw);
    assert_close(&out2[0], &[8.0, 5.0], 1e-4, 0.0, "tx=+0.2 forward keypoint");

    // Uniform scale 2 in matrix (output->input): inverse scales input->output by 0.5
    // around the image center (normalized 0 => pixel center W/2, H/2).
    let scale2 = RandomAffineParams {
        align_corners: false,
        angle_deg: 0.0,
        translate_x: 0.0,
        translate_y: 0.0,
        scale: 2.0,
        matrix: [[2.0, 0.0, 0.0], [0.0, 2.0, 0.0]],
    };
    let out3 = transform_keypoints(&[[12.0f32, 6.0]], &scale2, (10, 20), (10, 20));
    // nx_in = 2*12/20 - 1 = 0.2 -> nx_out = 0.1 -> ox = (1.1)*20/2 = 11.
    // ny_in = 2*6/10 - 1 = 0.2 -> ny_out = 0.1 -> oy = 1.1*10/2 = 5.5.
    assert_close(
        &out3[0],
        &[11.0, 5.5],
        1e-4,
        0.0,
        "scale 0.5 inverse keypoint",
    );

    // BBoxes: transformed corners then clamped, order preserved.
    let boxes = [
        BBox {
            x_min: 1.0,
            y_min: 1.0,
            x_max: 5.0,
            y_max: 5.0,
        },
        BBox {
            x_min: 15.0,
            y_min: 2.0,
            x_max: 19.0,
            y_max: 8.0,
        },
        BBox {
            x_min: 19.0,
            y_min: 0.0,
            x_max: 20.0,
            y_max: 10.0,
        },
    ];
    // Pure translation inverse tx=+0.2 -> +2 px, clamp at W=20.
    let tb = transform_bboxes(&boxes, &inv_tx, in_hw, out_hw);
    assert_eq!(tb.len(), 3);
    assert_close(
        &[tb[0].x_min, tb[0].y_min, tb[0].x_max, tb[0].y_max],
        &[3.0, 1.0, 7.0, 5.0],
        1e-4,
        0.0,
        "bbox0",
    );
    // Second box shifts to [17,21] x [2,8], clamped right edge to 20.
    assert_close(
        &[tb[1].x_min, tb[1].y_min, tb[1].x_max, tb[1].y_max],
        &[17.0, 2.0, 20.0, 8.0],
        1e-4,
        0.0,
        "bbox1 clamped",
    );
    // Third box shifts fully outside [21,22] -> collapses to [20,20].
    assert_close(
        &[tb[2].x_min, tb[2].y_min, tb[2].x_max, tb[2].y_max],
        &[20.0, 0.0, 20.0, 10.0],
        1e-4,
        0.0,
        "bbox2 collapsed",
    );

    // Keypoints are NOT clamped.
    let far = transform_keypoints(&[[20.0f32, 10.0]], &inv_tx, in_hw, out_hw);
    assert!(
        (far[0][0] - 22.0).abs() < 1e-4,
        "keypoint should not be clamped, got {:?}",
        far[0]
    );
    assert!((far[0][1] - 10.0).abs() < 1e-4);

    // Rotation-ish 90-degree inverse: check transformed corners match direct formula.
    let rot = RandomAffineParams {
        align_corners: false,
        angle_deg: 90.0,
        translate_x: 0.0,
        translate_y: 0.0,
        scale: 1.0,
        matrix: [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0]],
    };
    let rb = transform_bboxes(
        &[BBox {
            x_min: 0.0,
            y_min: 0.0,
            x_max: 20.0,
            y_max: 10.0,
        }],
        &rot,
        (10, 20),
        (10, 20),
    );
    // inverse maps input (px,py) -> output (py+? ) compute via normalized:
    // nx_in = px/10 - 1, ny_in = py/5 -1; inv = [[0,1,0],[-1,0,0]]
    // nx_out = ny_in, ny_out = -nx_in -> ox = (ny_in+1)*10 = 2*py, oy = (1-nx_in)*5 = 10 - px/2? wait W_out=20 => ox=(ny_in+1)*10 = py*2
    // oy = (-nx_in+1)*5 = (1 - (px/10 -1))*5 = (2 - px/10)*5 = 10 - px/2.
    // corners (0,0)->(0,10), (20,0)->(0,0), (20,10)->(20,0), (0,10)->(20,10)
    // => min (0,0), max (20,10).
    assert_close(
        &[rb[0].x_min, rb[0].y_min, rb[0].x_max, rb[0].y_max],
        &[0.0, 0.0, 20.0, 10.0],
        1e-4,
        0.0,
        "rotated bbox",
    );
}

#[test]
fn transform_mask_identity_and_resize() {
    if !nearest_supported() {
        skip_nearest("transform_mask_identity_and_resize");
        return;
    }
    let dev = base_device();
    let mask_data = vec![
        1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0,
    ];
    let mask = tensor4(&mask_data, [1, 1, 4, 4]);
    let identity = RandomAffineParams {
        align_corners: false,
        angle_deg: 0.0,
        translate_x: 0.0,
        translate_y: 0.0,
        scale: 1.0,
        matrix: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
    };
    let out = transform_mask(mask.clone(), &[identity], (4, 4), PaddingMode::Zeros);
    assert_eq!(out.dims(), [1, 1, 4, 4]);
    assert_close(&to_vec(&out), &mask_data, 1e-6, 0.0, "identity mask exact");

    // out_hw resize works (shape + nearest values from input).
    let resized = transform_mask(mask.clone(), &[identity], (2, 2), PaddingMode::Zeros);
    assert_eq!(resized.dims(), [1, 1, 2, 2]);
    let rv = to_vec(&resized);
    // Every output value must be an exact input value under nearest interpolation.
    for v in &rv {
        assert!(
            mask_data.iter().any(|m| (m - v).abs() < 1e-6),
            "nearest mask produced non-input value {v}"
        );
    }
    // Constant mask stays constant when resized.
    let const_mask = tensor4(&[3.5f32; 32], [1, 2, 4, 4]);
    let rc = transform_mask(const_mask, &[identity], (3, 5), PaddingMode::Border);
    assert_eq!(rc.dims(), [1, 2, 3, 5]);
    assert_close(
        &to_vec(&rc),
        &[3.5f32; 30],
        1e-6,
        0.0,
        "constant mask resize",
    );

    // Translation via matrix: output samples input shifted. Matrix tx=0.5
    // (normalized out->in) equals exactly one pixel at W=4 under half-pixel
    // grid sampling, so output(x,y) = input(x+1,y) with zero padding at the edge.
    let shifted_params = RandomAffineParams {
        align_corners: false,
        angle_deg: 0.0,
        translate_x: 0.5,
        translate_y: 0.0,
        scale: 1.0,
        matrix: [[1.0, 0.0, 0.5], [0.0, 1.0, 0.0]],
    };
    let shifted = transform_mask(mask, &[shifted_params], (4, 4), PaddingMode::Zeros);
    assert_eq!(shifted.dims(), [1, 1, 4, 4]);
    let expected_shifted = vec![
        2.0f32, 3.0, 4.0, 0.0, 6.0, 7.0, 8.0, 0.0, 10.0, 11.0, 12.0, 0.0, 14.0, 15.0, 16.0, 0.0,
    ];
    assert_close(
        &to_vec(&shifted),
        &expected_shifted,
        1e-6,
        0.0,
        "shifted nearest mask exact",
    );
    let _ = dev;
}

#[test]
#[should_panic(expected = "random_affine")]
fn panic_invalid_scale_min_non_positive() {
    let img = tensor4(&[0.0; 4], [1, 1, 2, 2]);
    let cfg = RandomAffineConfig {
        scale: (0.0, 1.0),
        ..Default::default()
    };
    let _ = random_affine(img, cfg, 0);
}

#[test]
#[should_panic(expected = "degrees min must be <= max")]
fn panic_invalid_degrees_order() {
    let img = tensor4(&[0.0; 4], [1, 1, 2, 2]);
    let cfg = RandomAffineConfig {
        degrees: (10.0, -10.0),
        ..Default::default()
    };
    let _ = random_affine(img, cfg, 0);
}

#[test]
#[should_panic(expected = "translate maximums must be >= 0")]
fn panic_negative_translate() {
    let img = tensor4(&[0.0; 4], [1, 1, 2, 2]);
    let cfg = RandomAffineConfig {
        translate: (-0.1, 0.1),
        ..Default::default()
    };
    let _ = random_affine(img, cfg, 0);
}

#[test]
#[should_panic(expected = "random_affine")]
fn panic_zero_image_dims() {
    let dev = base_device();
    let img = Tensor::<4>::zeros([1, 1, 0, 2], &dev);
    let _ = random_affine(img, RandomAffineConfig::default(), 0);
}

#[test]
#[should_panic(expected = "singular affine matrix")]
fn panic_singular_inverse() {
    let p = RandomAffineParams {
        align_corners: false,
        angle_deg: 0.0,
        translate_x: 0.0,
        translate_y: 0.0,
        scale: 0.0,
        matrix: [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
    };
    let _ = p.inverse();
}

#[test]
#[should_panic(expected = "bbox requires x_min <= x_max")]
fn panic_invalid_bbox() {
    let p = RandomAffineParams {
        align_corners: false,
        angle_deg: 0.0,
        translate_x: 0.0,
        translate_y: 0.0,
        scale: 1.0,
        matrix: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
    };
    let boxes = [BBox {
        x_min: 5.0,
        y_min: 0.0,
        x_max: 2.0,
        y_max: 4.0,
    }];
    let _ = transform_bboxes(&boxes, &p, (10, 10), (10, 10));
}

#[test]
#[should_panic(expected = "transform_keypoints")]
fn panic_zero_hw_keypoints() {
    let p = RandomAffineParams {
        align_corners: false,
        angle_deg: 0.0,
        translate_x: 0.0,
        translate_y: 0.0,
        scale: 1.0,
        matrix: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
    };
    let _ = transform_keypoints(&[[1.0, 1.0]], &p, (10, 0), (10, 10));
}

#[test]
#[should_panic(expected = "transform_mask")]
fn panic_zero_out_hw_mask() {
    let mask = tensor4(&[0.0f32; 16], [1, 1, 4, 4]);
    let p = RandomAffineParams {
        align_corners: false,
        angle_deg: 0.0,
        translate_x: 0.0,
        translate_y: 0.0,
        scale: 1.0,
        matrix: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
    };
    let _ = transform_mask(mask, &[p], (0, 4), PaddingMode::Zeros);
}

#[test]
fn rotation_keeps_lengths_and_angles_on_non_square_images() {
    let hw = (100, 200);
    let img = Tensor::<4>::zeros([1, 1, hw.0, hw.1], &base_device());
    for align_corners in [false, true] {
        let cfg = RandomAffineConfig {
            degrees: (90.0, 90.0),
            translate: (0.0, 0.0),
            scale: (1.0, 1.0),
            align_corners,
            ..Default::default()
        };
        let (_, p) = random_affine(img.clone(), cfg, 0);
        // A 40x20 box around the center becomes 20x40.
        let b = BBox {
            x_min: 80.0,
            y_min: 40.0,
            x_max: 120.0,
            y_max: 60.0,
        };
        let r = transform_bboxes(&[b], &p, hw, hw)[0];
        assert_close(
            &[r.x_min, r.y_min, r.x_max, r.y_max],
            &[90.0, 30.0, 110.0, 70.0],
            1e-3,
            0.0,
            "rotated box",
        );
    }
}

#[test]
fn keypoints_follow_the_image_for_both_align_corners() {
    let (h, w) = (24, 40);
    let mut data = vec![0.0; h * w];
    // A 2x2 blob whose center is the corner shared by its pixels.
    let (x, y) = (24usize, 10usize);
    for (row, col) in [(y - 1, x - 1), (y - 1, x), (y, x - 1), (y, x)] {
        data[row * w + col] = 1.0;
    }
    let img = tensor4(&data, [1, 1, h, w]);
    for align_corners in [false, true] {
        for seed in 0..6 {
            let cfg = RandomAffineConfig {
                degrees: (-30.0, 30.0),
                align_corners,
                ..Default::default()
            };
            let (out, p) = random_affine(img.clone(), cfg, seed);
            let q = transform_keypoints(&[[x as f32, y as f32]], &p, (h, w), (h, w))[0];
            let (mut sum, mut cx, mut cy) = (0.0, 0.0, 0.0);
            for (i, v) in to_vec(&out).into_iter().enumerate() {
                sum += v;
                cx += v * ((i % w) as f32 + 0.5);
                cy += v * ((i / w) as f32 + 0.5);
            }
            assert_close(&[cx / sum, cy / sum], &q, 0.1, 0.0, "blob center");
        }
    }
}
