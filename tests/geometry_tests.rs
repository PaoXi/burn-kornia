//! Geometry convention, value, gradient and panic tests for
//! `resize`, `crop`, `flip` and `rot90`.

mod common;

use burn::tensor::Tensor;
use burn_kornia::{crop, flip, resize, rot90, FlipAxis, Interpolation, PaddingMode, WarpOptions};
use common::*;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Independent host reference for bilinear resize with edge clamping.
///
/// Implements the convention documented on `resize`:
/// * `align_corners = false`: `src = (dst + 0.5) * src_size / dst_size - 0.5`
/// * `align_corners = true`:  `src = dst * (src_size - 1) / (dst_size - 1)`
///   (0 when `dst_size == 1`)
///
/// Computed in f64; out-of-bounds taps read the nearest edge pixel. Input/output are flat
/// `[N, C, H, W]`.
fn host_resize_bilinear(
    input: &[f32],
    [n, c, ih, iw]: [usize; 4],
    (oh, ow): (usize, usize),
    align_corners: bool,
) -> Vec<f32> {
    let mut out = vec![0.0f32; n * c * oh * ow];
    let coord = |dst: usize, d_in: usize, d_out: usize| -> f64 {
        if align_corners {
            if d_out > 1 {
                dst as f64 * (d_in - 1) as f64 / (d_out - 1) as f64
            } else {
                0.0
            }
        } else {
            (dst as f64 + 0.5) * d_in as f64 / d_out as f64 - 0.5
        }
    };
    for b in 0..n {
        for ch in 0..c {
            let plane = (b * c + ch) * ih * iw;
            for y in 0..oh {
                let sy = coord(y, ih, oh);
                let y0 = sy.floor() as i64;
                let fy = sy - sy.floor();
                for x in 0..ow {
                    let sx = coord(x, iw, ow);
                    let x0 = sx.floor() as i64;
                    let fx = sx - sx.floor();
                    let get = |yy: i64, xx: i64| -> f64 {
                        let yy = yy.clamp(0, ih as i64 - 1) as usize;
                        let xx = xx.clamp(0, iw as i64 - 1) as usize;
                        input[plane + yy * iw + xx] as f64
                    };
                    let val = get(y0, x0) * (1.0 - fx) * (1.0 - fy)
                        + get(y0, x0 + 1) * fx * (1.0 - fy)
                        + get(y0 + 1, x0) * (1.0 - fx) * fy
                        + get(y0 + 1, x0 + 1) * fx * fy;
                    out[((b * c + ch) * oh + y) * ow + x] = val as f32;
                }
            }
        }
    }
    out
}

/// Deterministic varied weight pattern for scalar losses `sum(out * w)`.
/// All weights are strictly positive and vary with the index so gradient
/// entries do not cancel or coincide.
fn weight_pattern(len: usize) -> Vec<f32> {
    (0..len)
        .map(|i| 1.0 + 0.25 * (i % 7) as f32 - 0.5 * (i % 3) as f32)
        .collect()
}

/// Finite-difference + autodiff gradient check of a geometry op w.r.t. the
/// input image. The scalar loss is `sum(op(image) * weights)` where `weights`
/// is the deterministic pattern from [`weight_pattern`].
///
/// All four ops are affine (linear) in the image values with fixed weights,
/// so the central difference is algebraically exact; the residual is f32
/// rounding amplified by `1 / eps`. `eps = 1e-2` with tolerance 1e-3 is used.
fn check_input_grad<F>(
    x: &[f32],
    shape: [usize; 4],
    out_shape: [usize; 4],
    eps: f32,
    ctx: &str,
    f: F,
) where
    F: Fn(Tensor<4>) -> Tensor<4>,
{
    let out_len: usize = out_shape.iter().product();
    let weights = weight_pattern(out_len);

    // Autodiff path.
    let dev = autodiff_device();
    let leaf = tensor4_on(x, shape, &dev).require_grad();
    let out = f(leaf.clone());
    assert_eq!(out.dims(), out_shape, "{ctx}: output shape");
    let wt = tensor4_on(&weights, out_shape, &dev);
    let loss = (out * wt).sum();
    let grads = loss.backward();
    let analytic = to_vec(&leaf.grad(&grads).expect("image grad"));

    // Numeric path on the plain device.
    let f_plain = |v: &[f32]| -> f32 {
        let img = tensor4(v, shape);
        let o = f(img);
        let vals = to_vec(&o);
        vals.iter().zip(weights.iter()).map(|(a, b)| a * b).sum()
    };
    let numeric = central_diff(x, eps, f_plain);

    assert_grad_close(&analytic, &numeric, 1e-3, 1e-3, ctx);
}

// ---------------------------------------------------------------------------
// resize
// ---------------------------------------------------------------------------

#[test]
fn resize_same_size_is_identity_both_conventions() {
    let data = [
        1.0f32, -2.0, 3.5, 0.25, 7.0, -0.5, 4.0, 2.0, -1.25, 6.0, 0.75, -3.0,
    ];
    let shape = [2, 2, 1, 3]; // non-square, multi batch/channel
    let img = tensor4(&data, shape);
    for align in [false, true] {
        for mode in [Interpolation::Bilinear, Interpolation::Nearest] {
            if mode == Interpolation::Nearest && !nearest_supported() {
                eprintln!("[skip] resize same-size nearest (align={align}): backend lacks nearest");
                continue;
            }
            let o = WarpOptions::default()
                .with_align_corners(align)
                .with_interpolation(mode);
            let out = resize(img.clone(), (1, 3), o);
            assert_eq!(out.dims(), shape, "same-size resize shape");
            let got = to_vec(&out);
            // Identity resize samples each pixel center exactly; f32 grid
            // round-trip error is < 1e-6.
            assert_close(
                &got,
                &data,
                1e-5,
                1e-5,
                &format!("identity align={align} mode={mode:?}"),
            );
        }
    }
}

#[test]
fn resize_constant_stays_constant_for_every_padding() {
    // Edge clamping must hold whatever `options.padding` says: zeros would darken borders.
    let img = tensor4(&[3.5], [1, 1, 1, 1]);
    for align in [false, true] {
        for padding in [
            PaddingMode::Zeros,
            PaddingMode::Border,
            PaddingMode::Reflection,
        ] {
            let o = WarpOptions::default()
                .with_padding(padding)
                .with_align_corners(align);
            let out = resize(img.clone(), (4, 5), o);
            assert_eq!(out.dims(), [1, 1, 4, 5]);
            assert_close(
                &to_vec(&out),
                &[3.5f32; 20],
                1e-5,
                1e-5,
                &format!("1x1 {padding:?} align={align}"),
            );
        }
    }
}

#[test]
fn resize_bilinear_half_pixel_matches_host_reference() {
    // 3x3 -> 4x4, align_corners=false, bilinear.
    // Coordinates: src = (dst + 0.5) * 3 / 4 - 0.5 = 0.25*dst - 0.125
    // (exact in binary => grid f32 round-trip is exact).
    let data = [1.0f32, 2.0, -1.0, 0.5, 3.5, 4.0, 2.25, -0.75, 1.5];
    let img = tensor4(&data, [1, 1, 3, 3]);
    let o = WarpOptions::default(); // bilinear, align_corners=false
    let out = resize(img, (4, 4), o);
    assert_eq!(out.dims(), [1, 1, 4, 4]);
    let got = to_vec(&out);
    let expected = host_resize_bilinear(&data, [1, 1, 3, 3], (4, 4), false);
    // Tolerance 1e-5: flex computes in f64, difference only from f32 storage.
    assert_close(
        &got,
        &expected,
        1e-5,
        1e-5,
        "resize 3x3->4x4 half-pixel ref",
    );
}

#[test]
fn resize_bilinear_half_pixel_2x2_to_4x4_reference() {
    // 2x2 -> 4x4, align_corners=false: src = (dst + 0.5) * 2 / 4 - 0.5
    // = 0.5*dst - 0.25 => coords [-0.25, 0.25, 0.75, 1.25] (exact in binary).
    // Multi-batch/channel input to confirm per-plane independence.
    let data = [
        1.0f32, 2.0, 3.0, 4.0, // n0 c0
        0.0, -1.0, 2.5, 5.0, // n0 c1
        2.0, 4.0, 6.0, 8.0, // n1 c0
        1.5, -2.5, 3.5, 0.5, // n1 c1
    ];
    let img = tensor4(&data, [2, 2, 2, 2]);
    let out = resize(img, (4, 4), WarpOptions::default());
    assert_eq!(out.dims(), [2, 2, 4, 4]);
    let got = to_vec(&out);
    let expected = host_resize_bilinear(&data, [2, 2, 2, 2], (4, 4), false);
    assert_close(
        &got,
        &expected,
        1e-5,
        1e-5,
        "resize 2x2->4x4 half-pixel ref",
    );
}

#[test]
fn resize_align_corners_true_2x2_to_3x3_hand_computed() {
    // align_corners=true: src = dst * (2 - 1) / (3 - 1) = dst / 2
    // => sample coords [0.0, 0.5, 1.0] on both axes; bilinear averages.
    // Input [[1,2],[3,4]] =>
    //   row0: 1.0, 1.5, 2.0
    //   row1: 2.0, 2.5, 3.0
    //   row2: 3.0, 3.5, 4.0
    let data = [1.0f32, 2.0, 3.0, 4.0];
    let img = tensor4(&data, [1, 1, 2, 2]);
    let o = WarpOptions::default().with_align_corners(true);
    let out = resize(img, (3, 3), o);
    assert_eq!(out.dims(), [1, 1, 3, 3]);
    let got = to_vec(&out);
    let expected = [1.0f32, 1.5, 2.0, 2.0, 2.5, 3.0, 3.0, 3.5, 4.0];
    assert_close(
        &got,
        &expected,
        1e-5,
        1e-5,
        "resize align_corners=true 2x2->3x3",
    );
    // Also check against independent host reference.
    let href = host_resize_bilinear(&data, [1, 1, 2, 2], (3, 3), true);
    assert_close(&got, &href, 1e-5, 1e-5, "resize align_corners=true ref");
}

#[test]
fn resize_align_corners_true_3x3_to_5x5_reference() {
    // align_corners=true: src = dst * 2 / 4 = 0.5*dst => coords 0, 0.5, 1, 1.5, 2.
    let data = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
    let img = tensor4(&data, [1, 1, 3, 3]);
    let o = WarpOptions::default().with_align_corners(true);
    let out = resize(img, (5, 5), o);
    assert_eq!(out.dims(), [1, 1, 5, 5]);
    let got = to_vec(&out);
    let expected = host_resize_bilinear(&data, [1, 1, 3, 3], (5, 5), true);
    assert_close(
        &got,
        &expected,
        1e-5,
        1e-5,
        "resize align_corners=true 3x3->5x5",
    );
}

#[test]
fn resize_nearest_2x2_to_4x4_half_pixel() {
    if !nearest_supported() {
        skip_nearest("resize_nearest_2x2_to_4x4_half_pixel");
        return;
    }
    // align_corners=false, nearest: src coords [-0.25, 0.25, 0.75, 1.25]
    // round to even => indices [0, 0, 1, 1] on both axes => each pixel 2x2.
    let data = [1.0f32, 2.0, 3.0, 4.0];
    let img = tensor4(&data, [1, 1, 2, 2]);
    let o = WarpOptions::default().with_interpolation(Interpolation::Nearest);
    let out = resize(img, (4, 4), o);
    assert_eq!(out.dims(), [1, 1, 4, 4]);
    let got = to_vec(&out);
    let expected = [
        1.0f32, 1.0, 2.0, 2.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0, 3.0, 3.0, 4.0, 4.0,
    ];
    assert_close(&got, &expected, 0.0, 0.0, "resize nearest 2x2->4x4");
}

#[test]
fn resize_grad_finite_difference() {
    let data: Vec<f32> = (0..12).map(|i| (i as f32 - 4.0) * 0.37 + 1.0).collect();
    check_input_grad(
        &data,
        [1, 2, 2, 3],
        [1, 2, 3, 2],
        1e-2,
        "resize 2x3->3x2 align=false grad",
        |img| resize(img, (3, 2), WarpOptions::default()),
    );
    check_input_grad(
        &data,
        [1, 2, 2, 3],
        [1, 2, 3, 3],
        1e-2,
        "resize 2x3->3x3 align=false grad",
        |img| resize(img, (3, 3), WarpOptions::default()),
    );
    check_input_grad(
        &data,
        [1, 2, 2, 3],
        [1, 2, 3, 3],
        1e-2,
        "resize 2x3->3x3 align=true grad",
        |img| resize(img, (3, 3), WarpOptions::default().with_align_corners(true)),
    );
}

#[test]
#[should_panic(expected = "resize: out_hw must have both dimensions > 0")]
fn resize_panics_on_zero_out_h() {
    let img = tensor4(&[1.0, 2.0, 3.0, 4.0], [1, 1, 2, 2]);
    let _ = resize(img, (0, 4), WarpOptions::default());
}

#[test]
#[should_panic(expected = "resize: out_hw must have both dimensions > 0")]
fn resize_panics_on_zero_out_w() {
    let img = tensor4(&[1.0, 2.0, 3.0, 4.0], [1, 1, 2, 2]);
    let _ = resize(img, (4, 0), WarpOptions::default());
}

#[test]
#[should_panic(expected = "resize: image dims [N, C, H, W] must all be > 0")]
fn resize_panics_on_zero_input_spatial_dim() {
    // Zero-width input tensor: must be rejected before grid sampling.
    let img = Tensor::<4>::from_data(
        burn::tensor::TensorData::new(Vec::<f32>::new(), [1, 1, 2, 0]),
        &base_device(),
    );
    let _ = resize(img, (4, 4), WarpOptions::default());
}

// ---------------------------------------------------------------------------
// crop
// ---------------------------------------------------------------------------

#[test]
fn crop_exact_window_values() {
    // 3x4 image with distinct values 1..12:
    // [[ 1,  2,  3,  4],
    //  [ 5,  6,  7,  8],
    //  [ 9, 10, 11, 12]]
    // crop(top=1, left=1, height=2, width=2) => [[6, 7], [10, 11]]
    let data: Vec<f32> = (1..=12).map(|v| v as f32).collect();
    let img = tensor4(&data, [1, 1, 3, 4]);
    let out = crop(img, 1, 1, 2, 2);
    assert_eq!(out.dims(), [1, 1, 2, 2]);
    assert_close(
        &to_vec(&out),
        &[6.0, 7.0, 10.0, 11.0],
        0.0,
        0.0,
        "crop window",
    );
}

#[test]
fn crop_multi_batch_channel() {
    // Shape [2, 2, 3, 3], values 0..36 in row-major order.
    let data: Vec<f32> = (0..36).map(|v| v as f32).collect();
    let img = tensor4(&data, [2, 2, 3, 3]);
    let out = crop(img, 0, 1, 2, 2);
    assert_eq!(out.dims(), [2, 2, 2, 2]);
    // Expected by index arithmetic on the flat source.
    let mut expected = Vec::new();
    for b in 0..2 {
        for c in 0..2 {
            for y in 0..2 {
                for x in 0..2 {
                    let src_y = y;
                    let src_x = 1 + x;
                    expected.push(data[((b * 2 + c) * 3 + src_y) * 3 + src_x]);
                }
            }
        }
    }
    assert_close(
        &to_vec(&out),
        &expected,
        0.0,
        0.0,
        "crop multi batch/channel",
    );
}

#[test]
fn crop_full_image_and_edges() {
    let data: Vec<f32> = (0..24).map(|v| v as f32).collect();
    let img = tensor4(&data, [1, 2, 3, 4]);
    // Full crop == input.
    let full = crop(img.clone(), 0, 0, 3, 4);
    assert_close(&to_vec(&full), &data, 0.0, 0.0, "crop full image");
    // Bottom-right single pixel: row 2, col 3 of each plane.
    let corner = crop(img, 2, 3, 1, 1);
    assert_eq!(corner.dims(), [1, 2, 1, 1]);
    assert_close(
        &to_vec(&corner),
        &[11.0, 23.0],
        0.0,
        0.0,
        "crop corner pixel",
    );
}

#[test]
fn crop_grad_finite_difference() {
    let data: Vec<f32> = (0..24).map(|i| i as f32 * 0.5 - 2.0).collect();
    // Output [1,2,2,3] crop from [1,2,3,4] image at top=1,left=1.
    check_input_grad(
        &data,
        [1, 2, 3, 4],
        [1, 2, 2, 3],
        1e-2,
        "crop grad",
        |img| crop(img, 1, 1, 2, 3),
    );
}

#[test]
#[should_panic(expected = "crop: window")]
fn crop_panics_when_window_exceeds_height() {
    let img = tensor4(&(0..6).map(|v| v as f32).collect::<Vec<_>>(), [1, 1, 2, 3]);
    let _ = crop(img, 1, 0, 2, 1); // top=1 + height=2 > H=2
}

#[test]
#[should_panic(expected = "crop: window")]
fn crop_panics_when_window_exceeds_width() {
    let img = tensor4(&(0..6).map(|v| v as f32).collect::<Vec<_>>(), [1, 1, 2, 3]);
    let _ = crop(img, 0, 2, 1, 2); // left=2 + width=2 > W=3
}

#[test]
#[should_panic(expected = "crop: crop size must be > 0")]
fn crop_panics_on_zero_height() {
    let img = tensor4(&[1.0, 2.0, 3.0, 4.0], [1, 1, 2, 2]);
    let _ = crop(img, 0, 0, 0, 1);
}

#[test]
#[should_panic(expected = "crop: crop size must be > 0")]
fn crop_panics_on_zero_width() {
    let img = tensor4(&[1.0, 2.0, 3.0, 4.0], [1, 1, 2, 2]);
    let _ = crop(img, 0, 0, 1, 0);
}

// ---------------------------------------------------------------------------
// flip
// ---------------------------------------------------------------------------

#[test]
fn flip_exact_matrices_non_square() {
    // 2x3 image: [[1, 2, 3], [4, 5, 6]]
    let data = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let img = tensor4(&data, [1, 1, 2, 3]);
    let h = flip(img.clone(), FlipAxis::Horizontal);
    let v = flip(img.clone(), FlipAxis::Vertical);
    let both = flip(img, FlipAxis::Both);
    assert_eq!(h.dims(), [1, 1, 2, 3]);
    assert_eq!(v.dims(), [1, 1, 2, 3]);
    assert_eq!(both.dims(), [1, 1, 2, 3]);
    assert_close(
        &to_vec(&h),
        &[3.0, 2.0, 1.0, 6.0, 5.0, 4.0],
        0.0,
        0.0,
        "flip horizontal",
    );
    assert_close(
        &to_vec(&v),
        &[4.0, 5.0, 6.0, 1.0, 2.0, 3.0],
        0.0,
        0.0,
        "flip vertical",
    );
    assert_close(
        &to_vec(&both),
        &[6.0, 5.0, 4.0, 3.0, 2.0, 1.0],
        0.0,
        0.0,
        "flip both",
    );
}

#[test]
fn flip_multi_batch_channel_planes_independent() {
    // [2, 2, 2, 3]: each plane has its own pattern; flipping only touches dims 2/3.
    let data: Vec<f32> = (0..24).map(|v| v as f32).collect();
    let img = tensor4(&data, [2, 2, 2, 3]);
    let out = flip(img, FlipAxis::Horizontal);
    assert_eq!(out.dims(), [2, 2, 2, 3]);
    let mut expected = data.clone();
    for b in 0..2 {
        for c in 0..2 {
            for y in 0..2 {
                let base = ((b * 2 + c) * 2 + y) * 3;
                expected.swap(base, base + 2);
                // middle stays
            }
        }
    }
    assert_close(&to_vec(&out), &expected, 0.0, 0.0, "flip multi-plane");
}

#[test]
fn flip_grad_finite_difference() {
    let data: Vec<f32> = (0..24).map(|i| i as f32 * 0.25 - 1.5).collect();
    for (name, axis) in [
        ("horizontal", FlipAxis::Horizontal),
        ("vertical", FlipAxis::Vertical),
        ("both", FlipAxis::Both),
    ] {
        check_input_grad(
            &data,
            [2, 1, 3, 4],
            [2, 1, 3, 4],
            1e-2,
            &format!("flip {name} grad"),
            |img| flip(img, axis),
        );
    }
}

// ---------------------------------------------------------------------------
// rot90
// ---------------------------------------------------------------------------

#[test]
fn rot90_2x2_exact_all_k() {
    // [[1, 2], [3, 4]]:
    // k=0 [[1,2],[3,4]] | k=1 CCW [[2,4],[1,3]] | k=2 [[4,3],[2,1]] | k=3 [[3,1],[4,2]]
    let data = [1.0f32, 2.0, 3.0, 4.0];
    let img = tensor4(&data, [1, 1, 2, 2]);
    let expected: [[f32; 4]; 4] = [
        [1.0, 2.0, 3.0, 4.0],
        [2.0, 4.0, 1.0, 3.0],
        [4.0, 3.0, 2.0, 1.0],
        [3.0, 1.0, 4.0, 2.0],
    ];
    for k in 0..4 {
        let out = rot90(img.clone(), k);
        assert_eq!(out.dims(), [1, 1, 2, 2]);
        assert_close(
            &to_vec(&out),
            &expected[k as usize],
            0.0,
            0.0,
            &format!("rot90 2x2 k={k}"),
        );
    }
    // Negative and >4 values normalize modulo 4: -1 == 3, 5 == 1, -2 == 2.
    assert_close(
        &to_vec(&rot90(img.clone(), -1)),
        &expected[3],
        0.0,
        0.0,
        "rot90 k=-1",
    );
    assert_close(
        &to_vec(&rot90(img.clone(), 5)),
        &expected[1],
        0.0,
        0.0,
        "rot90 k=5",
    );
    assert_close(
        &to_vec(&rot90(img.clone(), -2)),
        &expected[2],
        0.0,
        0.0,
        "rot90 k=-2",
    );
    assert_close(&to_vec(&rot90(img, 4)), &expected[0], 0.0, 0.0, "rot90 k=4");
}

#[test]
fn rot90_2x3_exact_all_k_and_shape_swap() {
    // 2x3 input: [[1, 2, 3], [4, 5, 6]]
    let data = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let img = tensor4(&data, [1, 1, 2, 3]);
    // k=0: [2,3] [[1,2,3],[4,5,6]]
    let k0 = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    // k=1 (90 CCW): [3,2] [[3,6],[2,5],[1,4]]
    let k1 = [3.0f32, 6.0, 2.0, 5.0, 1.0, 4.0];
    // k=2 (180): [2,3] [[6,5,4],[3,2,1]]
    let k2 = [6.0f32, 5.0, 4.0, 3.0, 2.0, 1.0];
    // k=3 (90 CW): [3,2] [[4,1],[5,2],[6,3]]
    let k3 = [4.0f32, 1.0, 5.0, 2.0, 6.0, 3.0];

    let out0 = rot90(img.clone(), 0);
    assert_eq!(out0.dims(), [1, 1, 2, 3]);
    assert_close(&to_vec(&out0), &k0, 0.0, 0.0, "rot90 2x3 k=0");

    let out1 = rot90(img.clone(), 1);
    assert_eq!(out1.dims(), [1, 1, 3, 2], "odd k swaps H/W");
    assert_close(&to_vec(&out1), &k1, 0.0, 0.0, "rot90 2x3 k=1");

    let out2 = rot90(img.clone(), 2);
    assert_eq!(out2.dims(), [1, 1, 2, 3]);
    assert_close(&to_vec(&out2), &k2, 0.0, 0.0, "rot90 2x3 k=2");

    let out3 = rot90(img.clone(), 3);
    assert_eq!(out3.dims(), [1, 1, 3, 2], "odd k swaps H/W");
    assert_close(&to_vec(&out3), &k3, 0.0, 0.0, "rot90 2x3 k=3");

    // k=-1 == k=3, k=5 == k=1.
    let out_neg1 = rot90(img.clone(), -1);
    assert_eq!(out_neg1.dims(), [1, 1, 3, 2]);
    assert_close(&to_vec(&out_neg1), &k3, 0.0, 0.0, "rot90 2x3 k=-1");
    let out_5 = rot90(img, 5);
    assert_eq!(out_5.dims(), [1, 1, 3, 2]);
    assert_close(&to_vec(&out_5), &k1, 0.0, 0.0, "rot90 2x3 k=5");
}

#[test]
fn rot90_roundtrip_k1_four_times_is_identity() {
    // Multi batch/channel non-square input.
    let data: Vec<f32> = (0..24).map(|v| v as f32 * 0.5).collect();
    let img = tensor4(&data, [2, 2, 2, 3]);
    let mut cur = img;
    for _ in 0..4 {
        cur = rot90(cur, 1);
    }
    assert_eq!(cur.dims(), [2, 2, 2, 3]);
    assert_close(
        &to_vec(&cur),
        &data,
        0.0,
        0.0,
        "rot90 four times == identity",
    );
}

#[test]
fn rot90_grad_finite_difference() {
    let data: Vec<f32> = (0..24).map(|i| i as f32 * 0.25 - 1.5).collect();
    for k in [0, 1, 2, 3] {
        let out_shape = if k % 2 == 1 {
            [2, 1, 4, 3]
        } else {
            [2, 1, 3, 4]
        };
        check_input_grad(
            &data,
            [2, 1, 3, 4],
            out_shape,
            1e-2,
            &format!("rot90 k={k} grad"),
            |img| rot90(img, k),
        );
    }
}
