//! Tests for gaussian_blur2d, sobel, laplacian (src/ops/filters.rs)
//! and rgb_to_gray (src/ops/color.rs).
//!
//! Tolerances:
//! - Forward value checks use f32 with atol ~1e-5..1e-4 (accumulation over a
//!   few multiply-adds; documented per test).
//! - Central finite differences use eps = 1e-3; autodiff vs FD tolerance is
//!   atol 1e-2, rtol 1e-2 because f32 FD on smooth (Gaussian) or linear
//!   (Sobel/Laplacian/gray) ops has rounding error ~eps-machine/eps.

mod common;
use burn_kornia::ops::color::rgb_to_gray;
use burn_kornia::ops::filters::{gaussian_blur2d, laplacian, sobel};
use burn_kornia::PaddingMode;
use common::*;

// ---------------------------------------------------------------------------
// Reference helpers (host-side, test only)
// ---------------------------------------------------------------------------

fn gauss1d(k: usize, sigma: f32) -> Vec<f32> {
    let half = (k - 1) as f32 / 2.0;
    let raw: Vec<f32> = (0..k)
        .map(|i| {
            let d = i as f32 - half;
            (-(d * d) / (2.0 * sigma * sigma)).exp()
        })
        .collect();
    let s: f32 = raw.iter().sum();
    raw.into_iter().map(|v| v / s).collect()
}

fn gauss2d(kh: usize, kw: usize, sh: f32, sw: f32) -> Vec<f32> {
    let wh = gauss1d(kh, sh);
    let ww = gauss1d(kw, sw);
    let mut out = vec![0.0f32; kh * kw];
    for y in 0..kh {
        for x in 0..kw {
            out[y * kw + x] = wh[y] * ww[x];
        }
    }
    out
}

/// Hand reference 2D depthwise filter on a single-channel `[H, W]` plane
/// with the requested padding. `kernel` is row-major `[kh, kw]`.
fn ref_conv2d_plane(
    plane: &[f32],
    h: usize,
    w: usize,
    kernel: &[f32],
    kh: usize,
    kw: usize,
    padding: PaddingMode,
) -> Vec<f32> {
    let ph = kh / 2;
    let pw = kw / 2;
    let mut out = vec![0.0f32; h * w];
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0.0f32;
            for ky in 0..kh {
                for kx in 0..kw {
                    let sy = y as isize + ky as isize - ph as isize;
                    let sx = x as isize + kx as isize - pw as isize;
                    let v = sample(plane, h, w, sy, sx, padding);
                    acc += v * kernel[ky * kw + kx];
                }
            }
            out[y * w + x] = acc;
        }
    }
    out
}

fn sample(plane: &[f32], h: usize, w: usize, sy: isize, sx: isize, padding: PaddingMode) -> f32 {
    match padding {
        PaddingMode::Zeros => {
            if sy < 0 || sx < 0 || sy >= h as isize || sx >= w as isize {
                0.0
            } else {
                plane[sy as usize * w + sx as usize]
            }
        }
        PaddingMode::Border => {
            let yy = sy.clamp(0, h as isize - 1) as usize;
            let xx = sx.clamp(0, w as isize - 1) as usize;
            plane[yy * w + xx]
        }
        PaddingMode::Reflection => {
            // Reflect without repeating the boundary (torch reflect / Burn Reflect).
            let yy = reflect(sy, h);
            let xx = reflect(sx, w);
            plane[yy * w + xx]
        }
    }
}

fn reflect(i: isize, n: usize) -> usize {
    let n = n as isize;
    let mut v = i;
    if n == 1 {
        return 0;
    }
    // Fold into [0, n-1] with mirror at boundary (period 2*(n-1)).
    let period = 2 * (n - 1);
    v = ((v % period) + period) % period;
    if v >= n {
        v = period - v;
    }
    v as usize
}

// ---------------------------------------------------------------------------
// gaussian_blur2d
// ---------------------------------------------------------------------------

#[test]
fn gaussian_constant_image_stays_constant_border() {
    // A normalized kernel sums to 1, so a constant image is unchanged with
    // Border padding. Tolerance 1e-5 (f32 accumulation).
    let h = 4;
    let w = 5;
    let c = 2;
    let val = 0.7f32;
    let data = vec![val; c * h * w];
    let img = tensor4(&data, [1, c, h, w]);
    let out = gaussian_blur2d(img, (5, 3), (1.2, 0.8), PaddingMode::Border);
    assert_eq!(out.dims(), [1, c, h, w]);
    let got = to_vec(&out);
    let exp = vec![val; c * h * w];
    assert_close(&got, &exp, 1e-5, 1e-5, "gaussian constant border");
}

#[test]
fn gaussian_constant_image_shrinks_at_border_with_zeros_padding() {
    // With Zeros padding the kernel still sums to 1, but samples outside the
    // image read 0, so border pixels lose the weight of the out-of-range taps
    // and shrink: a constant image of 2.0 is NOT preserved at the border.
    // For a 3x3 sigma=1 kernel, normalized 1D weights are
    //   w = [0.2740686, 0.4518628, 0.2740686].
    // Top-left corner (0,0) only sees in-range taps (ky,kx) in {1,2}x{1,2}:
    //   out(0,0) = 2.0 * (w[1]+w[2]) * (w[1]+w[2]).
    let (h, w) = (3, 4);
    let val = 2.0f32;
    let data = vec![val; h * w];
    let img = tensor4(&data, [1, 1, h, w]);
    let out = gaussian_blur2d(img, (3, 3), (1.0, 1.0), PaddingMode::Zeros);
    let k1 = gauss1d(3, 1.0);
    let expect_corner = val * (k1[1] + k1[2]) * (k1[1] + k1[2]);
    let got = to_vec(&out);
    assert!(
        (got[0] - expect_corner).abs() < 1e-5,
        "zeros corner {} != {}",
        got[0],
        expect_corner
    );
    // Interior pixel (1,1) sees all 9 taps in range -> full constant.
    assert!(
        (got[w + 1] - val).abs() < 1e-5,
        "interior should stay constant"
    );
}

#[test]
fn gaussian_impulse_center_matches_hand_computed_3x3_sigma1() {
    // 5x5 image with a 1.0 delta at center (2,2), 3x3 kernel sigma=(1,1),
    // Border padding. Kernel is outer product of normalized 1D weights.
    // Response at (y,x) = w[y-2+1] * w[x-2+1] for offsets in {-1,0,1};
    // outside the 3x3 neighborhood the result is 0.
    let h = 5;
    let w = 5;
    let mut img = vec![0.0f32; h * w];
    img[2 * w + 2] = 1.0;
    let img = tensor4(&img, [1, 1, h, w]);
    let out = gaussian_blur2d(img, (3, 3), (1.0, 1.0), PaddingMode::Border);
    let k = gauss2d(3, 3, 1.0, 1.0);
    // Only the 3x3 centered at (2,2) is nonzero.
    let mut exp = vec![0.0f32; h * w];
    for dy in 0..3 {
        for dx in 0..3 {
            exp[(1 + dy) * w + (1 + dx)] = k[dy * 3 + dx];
        }
    }
    assert_close(&to_vec(&out), &exp, 1e-6, 1e-5, "gaussian impulse center");
    // Also check the kernel sums to 1.
    let ks: f32 = k.iter().sum();
    assert!((ks - 1.0).abs() < 1e-6, "kernel sum {ks}");
}

#[test]
fn gaussian_1d_row_matches_separable_reference_border() {
    // Single row [1,1,1,7] -> separable 1D (along width) with 3x3 kernel,
    // sigma=(1.0, 1.0), Border padding. Hand apply the 1D weights with edge
    // replication along width (height padding has no effect on a 1-row image
    // when Border-clamped: all rows are identical).
    let vals = [1.0f32, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0];
    let w = vals.len();
    let img = tensor4(&vals, [1, 1, 1, w]);
    let out = gaussian_blur2d(img, (3, 3), (1.0, 1.0), PaddingMode::Border);
    let ww = gauss1d(3, 1.0);
    let mut exp = vec![0.0f32; w];
    for x in 0..w {
        let mut acc = 0.0f32;
        for kx in 0..3 {
            let sx = (x as isize + kx as isize - 1).clamp(0, w as isize - 1) as usize;
            acc += vals[sx] * ww[kx];
        }
        exp[x] = acc;
    }
    assert_close(
        &to_vec(&out),
        &exp,
        1e-5,
        1e-5,
        "gaussian 1D row separable border",
    );
}

#[test]
fn gaussian_zeros_padding_shrinks_boundary_corner() {
    // 1x1x3x3 impulse at the top-left corner (0,0) with a 3x3 sigma=1
    // kernel and Zeros padding. Pixel (y,x) reads input at (y+ky-1, x+kx-1),
    // so the impulse at (0,0) contributes when ky = 1-y and kx = 1-x:
    //   out(0,0) = k[1,1], out(0,1) = k[1,0], out(1,0) = k[0,1], out(1,1) = k[0,0].
    let mut data = vec![0.0f32; 9];
    data[0] = 1.0;
    let img = tensor4(&data, [1, 1, 3, 3]);
    let out = gaussian_blur2d(img, (3, 3), (1.0, 1.0), PaddingMode::Zeros);
    let k = gauss2d(3, 3, 1.0, 1.0);
    // out(0,0)=k[1*3+1]=k[4], out(0,1)=k[4-1]=k[3], out(1,0)=k[1], out(1,1)=k[0].
    let exp = vec![k[4], k[3], 0.0, k[1], k[0], 0.0, 0.0, 0.0, 0.0];
    assert_close(&to_vec(&out), &exp, 1e-6, 1e-6, "gaussian zeros corner");
    // Corner is clearly smaller than the interior center weight.
    assert!(
        k[0] < k[4],
        "corner weight {} should be < center weight {}",
        k[0],
        k[4]
    );
}

#[test]
fn gaussian_reflection_matches_manual_reflected_sample() {
    // 1x1x4x4 plane, 3x3 kernel sigma=1, Reflection padding. Compare every
    // pixel against the manual fold-reflect reference (torch/Burn reflect).
    let data: Vec<f32> = (0..16).map(|i| i as f32 + 1.0).collect();
    let img = tensor4(&data, [1, 1, 4, 4]);
    let out = gaussian_blur2d(img, (3, 3), (1.0, 1.0), PaddingMode::Reflection);
    let k = gauss2d(3, 3, 1.0, 1.0);
    let exp = ref_conv2d_plane(&data, 4, 4, &k, 3, 3, PaddingMode::Reflection);
    assert_close(
        &to_vec(&out),
        &exp,
        1e-5,
        1e-5,
        "gaussian reflection manual",
    );

    // Spot check one boundary pixel explicitly: pixel (0,0) of the 4x4
    // plane sees the reflected top row (row 1 of the image) and reflected
    // left column (col 1):
    //   padded neighborhood = [[6,5,6],[6,5,6],[10,9,10]]
    // computed as data[reflect(y)] over rows {1,0,1} cols {1,0,1}.
    let rows = [1usize, 0, 1];
    let cols = [1usize, 0, 1];
    let mut corner = 0.0f32;
    for (ky, &ry) in rows.iter().enumerate() {
        for (kx, &cx) in cols.iter().enumerate() {
            corner += data[ry * 4 + cx] * k[ky * 3 + kx];
        }
    }
    let got = to_vec(&out)[0];
    assert!(
        (got - corner).abs() < 1e-5,
        "reflection corner got {got} expected {corner}"
    );
}

#[test]
fn gaussian_grad_fd_small_image_border_and_reflection() {
    // Central FD (eps=1e-3) vs autodiff on [1,2,3,3], kernel (3,3), sigma
    // (1,1), scalar loss = sum(out * weights). Tolerance atol=1e-2, rtol=1e-2
    // (f32 FD on Gaussian weights; see module docs).
    let andev = autodiff_device();
    let base: Vec<f32> = (0..18).map(|i| ((i as f32) * 0.37).sin()).collect();
    let weights: Vec<f32> = (0..18).map(|i| 0.5 + (i as f32) * 0.11).collect();

    for (tag, pad) in [
        ("border", PaddingMode::Border),
        ("reflection", PaddingMode::Reflection),
    ] {
        let img = tensor4_on(&base, [1, 2, 3, 3], &andev).require_grad();
        let out = gaussian_blur2d(img.clone(), (3, 3), (1.0, 1.0), pad);
        assert_eq!(out.dims(), [1, 2, 3, 3]);
        let loss = (out * tensor4_on(&weights, [1, 2, 3, 3], &andev)).sum();
        let grads = loss.backward();
        let g = to_vec(&img.grad(&grads).expect("gaussian grad"));

        let f = |v: &[f32]| -> f32 {
            let x = tensor4(v, [1, 2, 3, 3]);
            let o = gaussian_blur2d(x, (3, 3), (1.0, 1.0), pad);
            to_vec::<4>(&o)
                .iter()
                .zip(weights.iter())
                .map(|(a, b)| a * b)
                .sum()
        };
        let num = central_diff(&base, 1e-3, f);
        assert_grad_close(&g, &num, 1e-2, 1e-2, &format!("gaussian grad {tag}"));
    }
}

#[test]
fn gaussian_anisotropic_kernel_and_sigma() {
    // Asymmetric kernel (3,5) with sigma (0.7, 1.3): compare against manual
    // reference on a 1x1x4x6 plane with Border padding.
    let (h, w) = (4, 6);
    let data: Vec<f32> = (0..h * w).map(|i| (i as f32 * 0.31).cos()).collect();
    let img = tensor4(&data, [1, 1, h, w]);
    let out = gaussian_blur2d(img, (3, 5), (0.7, 1.3), PaddingMode::Border);
    let k = gauss2d(3, 5, 0.7, 1.3);
    let exp = ref_conv2d_plane(&data, h, w, &k, 3, 5, PaddingMode::Border);
    assert_close(
        &to_vec(&out),
        &exp,
        1e-5,
        1e-5,
        "gaussian anisotropic border",
    );
}

#[test]
#[should_panic(expected = "gaussian_blur2d")]
fn gaussian_even_kernel_panics() {
    let img = tensor4(&[1.0; 9], [1, 1, 3, 3]);
    let _ = gaussian_blur2d(img, (4, 3), (1.0, 1.0), PaddingMode::Border);
}

#[test]
#[should_panic(expected = "gaussian_blur2d")]
fn gaussian_zero_kernel_panics() {
    let img = tensor4(&[1.0; 9], [1, 1, 3, 3]);
    let _ = gaussian_blur2d(img, (3, 0), (1.0, 1.0), PaddingMode::Border);
}

#[test]
#[should_panic(expected = "gaussian_blur2d")]
fn gaussian_nonpositive_sigma_panics() {
    let img = tensor4(&[1.0; 9], [1, 1, 3, 3]);
    let _ = gaussian_blur2d(img, (3, 3), (1.0, 0.0), PaddingMode::Border);
}

#[test]
#[should_panic(expected = "gaussian_blur2d")]
fn gaussian_nonfinite_sigma_panics() {
    let img = tensor4(&[1.0; 9], [1, 1, 3, 3]);
    let _ = gaussian_blur2d(img, (3, 3), (f32::INFINITY, 1.0), PaddingMode::Border);
}

// ---------------------------------------------------------------------------
// sobel
// ---------------------------------------------------------------------------

#[test]
fn sobel_constant_image_is_zero() {
    let data = vec![3.5f32; 3 * 4 * 4];
    let img = tensor4(&data, [1, 3, 4, 4]);
    let (gx, gy) = sobel(img);
    let zeros = vec![0.0f32; data.len()];
    assert_close(&to_vec(&gx), &zeros, 1e-5, 1e-5, "sobel constant gx");
    assert_close(&to_vec(&gy), &zeros, 1e-5, 1e-5, "sobel constant gy");
}

#[test]
fn sobel_horizontal_step_edge_interior() {
    // Horizontal step: left half 0, right half 1. For x-gradient with
    // Kx = [[-1,0,1],[-2,0,2],[-1,0,1]], an interior pixel straddling the
    // step (x=1 on a 4-wide row [0,0,1,1]) sees columns [0,1,1]:
    //   (-1*0 + 1*1) + (-2*0 + 2*1) + (-1*0 + 1*1) = 4.
    // Vertical gradient Ky on this vertical edge is 0.
    let h = 3;
    let w = 4;
    let mut data = vec![0.0f32; h * w];
    for y in 0..h {
        for x in 2..w {
            data[y * w + x] = 1.0;
        }
    }
    let img = tensor4(&data, [1, 1, h, w]);
    let (gx, gy) = sobel(img);
    let kx = [-1.0f32, 0.0, 1.0, -2.0, 0.0, 2.0, -1.0, 0.0, 1.0];
    let ky = [-1.0f32, -2.0, -1.0, 0.0, 0.0, 0.0, 1.0, 2.0, 1.0];
    let exp_x = ref_conv2d_plane(&data, h, w, &kx, 3, 3, PaddingMode::Border);
    let exp_y = ref_conv2d_plane(&data, h, w, &ky, 3, 3, PaddingMode::Border);
    assert_close(&to_vec(&gx), &exp_x, 1e-5, 1e-5, "sobel step gx vs ref");
    assert_close(&to_vec(&gy), &exp_y, 1e-5, 1e-5, "sobel step gy vs ref");
    // Interior pixel (y=1, x=1) is the step boundary: gx = 4.
    assert!(
        (to_vec(&gx)[w + 1] - 4.0).abs() < 1e-5,
        "interior gx should be 4"
    );
    // Interior pixel (y=1, x=0) sees all-zero left neighborhood -> gx = 0.
    assert!(to_vec(&gx)[w].abs() < 1e-5, "gx at flat 0 side should be 0");
}

#[test]
fn sobel_vertical_step_edge_interior() {
    // Vertical step: top rows 0, bottom rows 1 on a 4x4 image.
    // Ky at the transition row (y=1) sees rows [0,0,1]:
    //   (-1-2-1)*0 + 0 + (1+2+1)*1 = 4.
    let h = 4;
    let w = 4;
    let mut data = vec![0.0f32; h * w];
    for y in 2..h {
        for x in 0..w {
            data[y * w + x] = 1.0;
        }
    }
    let img = tensor4(&data, [1, 1, h, w]);
    let (gx, gy) = sobel(img);
    let kx = [-1.0f32, 0.0, 1.0, -2.0, 0.0, 2.0, -1.0, 0.0, 1.0];
    let ky = [-1.0f32, -2.0, -1.0, 0.0, 0.0, 0.0, 1.0, 2.0, 1.0];
    let exp_x = ref_conv2d_plane(&data, h, w, &kx, 3, 3, PaddingMode::Border);
    let exp_y = ref_conv2d_plane(&data, h, w, &ky, 3, 3, PaddingMode::Border);
    assert_close(&to_vec(&gx), &exp_x, 1e-5, 1e-5, "sobel vstep gx vs ref");
    assert_close(&to_vec(&gy), &exp_y, 1e-5, 1e-5, "sobel vstep gy vs ref");
    assert!(
        (to_vec(&gy)[w + 1] - 4.0).abs() < 1e-5,
        "interior gy should be 4"
    );
    assert!(
        to_vec(&gx)[w + 1].abs() < 1e-5,
        "gx on vertical edge should be 0"
    );
}

#[test]
fn sobel_exact_3x3_hand_computed() {
    // 3x3 plane, single channel, Border padding. Compare exact hand
    // arithmetic for the center pixel (1,1) (no padding involved there) and
    // the corner pixel (0,0) (padding involved).
    // Plane:
    //   1 2 3
    //   4 5 6
    //   7 8 9
    // Center (1,1): gx = (6-4)*1 + (3-1)*2? careful: Kx rows [-1,0,1] top,
    // [-2,0,2] mid, [-1,0,1] bottom:
    //   gx = (3-1) + (6-4)*2 + (9-7) = 2 + 4 + 2 = 8
    //   gy = (7-1) + (8-2)*2 + (9-3) = 6 + 12 + 6 = 24
    let data = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
    let img = tensor4(&data, [1, 1, 3, 3]);
    let (gx, gy) = sobel(img);
    let gx_v = to_vec(&gx);
    let gy_v = to_vec(&gy);
    assert!((gx_v[4] - 8.0).abs() < 1e-5, "center gx {} != 8", gx_v[4]);
    assert!((gy_v[4] - 24.0).abs() < 1e-5, "center gy {} != 24", gy_v[4]);
    // Corner (0,0): border-replicated neighborhood:
    //   [1 1 2; 1 1 2; 4 4 5]
    //   gx = (2-1) + (2-1)*2 + (5-4) = 4
    //   gy = (4-1) + (4-1)*2 + (5-2) = 12
    assert!((gx_v[0] - 4.0).abs() < 1e-5, "corner gx {} != 4", gx_v[0]);
    assert!((gy_v[0] - 12.0).abs() < 1e-5, "corner gy {} != 12", gy_v[0]);
}

#[test]
fn sobel_grad_fd() {
    // Autodiff grad of sum(gx*wx + gy*wy) vs central FD, eps=1e-3,
    // tolerance 1e-2 (Sobel is linear in the image; FD is near-exact).
    let andev = autodiff_device();
    let shape = [1, 2, 4, 4];
    let n = shape.iter().product::<usize>();
    let base: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.53).sin()).collect();
    let wx: Vec<f32> = (0..n).map(|i| 0.5 + (i as f32) * 0.07).collect();
    let wy: Vec<f32> = (0..n).map(|i| 0.3 + (i as f32) * 0.05).collect();

    let img = tensor4_on(&base, shape, &andev).require_grad();
    let (gx, gy) = sobel(img.clone());
    let loss =
        (gx * tensor4_on(&wx, shape, &andev)).sum() + (gy * tensor4_on(&wy, shape, &andev)).sum();
    let grads = loss.backward();
    let g = to_vec(&img.grad(&grads).expect("sobel grad"));

    let f = |v: &[f32]| -> f32 {
        let x = tensor4(v, shape);
        let (ox, oy) = sobel(x);
        let sx: f32 = to_vec::<4>(&ox)
            .iter()
            .zip(wx.iter())
            .map(|(a, b)| a * b)
            .sum();
        let sy: f32 = to_vec::<4>(&oy)
            .iter()
            .zip(wy.iter())
            .map(|(a, b)| a * b)
            .sum();
        sx + sy
    };
    let num = central_diff(&base, 1e-3, f);
    assert_grad_close(&g, &num, 1e-2, 1e-2, "sobel grad");
}

// ---------------------------------------------------------------------------
// laplacian
// ---------------------------------------------------------------------------

#[test]
fn laplacian_constant_is_zero() {
    let data = vec![2.5f32; 2 * 3 * 4 * 4];
    let img = tensor4(&data, [2, 3, 4, 4]);
    let out = laplacian(img);
    let zeros = vec![0.0f32; data.len()];
    assert_close(&to_vec(&out), &zeros, 1e-5, 1e-5, "laplacian constant");
}

#[test]
fn laplacian_linear_ramp_interior_is_zero() {
    // Plane f(y,x) = 3y + 5x + 1: the 4-neighbor Laplacian is 0 everywhere
    // in the interior; with Border padding the border-replicated copy of the
    // edge has the same linear extrapolation evaluated one step outside? No:
    // border replicate gives f(edge) instead of f(edge ± 1), so the border
    // pixels are NOT zero. Check interior (y in 1..H-1, x in 1..W-1) only.
    let (h, w) = (5, 6);
    let data: Vec<f32> = (0..h * w)
        .map(|i| {
            let y = (i / w) as f32;
            let x = (i % w) as f32;
            3.0 * y + 5.0 * x + 1.0
        })
        .collect();
    let img = tensor4(&data, [1, 1, h, w]);
    let out = to_vec(&laplacian(img));
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let v = out[y * w + x];
            assert!(
                v.abs() < 1e-5,
                "laplacian linear interior ({y},{x}) = {v}, expected 0"
            );
        }
    }
}

#[test]
fn laplacian_delta_center_hand_computed() {
    // 5x5 impulse at center, Border padding: center = -4, its 4-neighbors = 1,
    // all other pixels 0.
    let (h, w) = (5, 5);
    let mut data = vec![0.0f32; h * w];
    data[2 * w + 2] = 1.0;
    let img = tensor4(&data, [1, 1, h, w]);
    let out = to_vec(&laplacian(img));
    let mut exp = vec![0.0f32; h * w];
    exp[2 * w + 2] = -4.0;
    exp[w + 2] = 1.0;
    exp[3 * w + 2] = 1.0;
    exp[2 * w + 1] = 1.0;
    exp[2 * w + 3] = 1.0;
    assert_close(&out, &exp, 1e-5, 1e-5, "laplacian delta center");
}

#[test]
fn laplacian_matches_manual_reference_border() {
    let (h, w) = (4, 5);
    let data: Vec<f32> = (0..h * w).map(|i| ((i as f32) * 0.41).sin()).collect();
    let img = tensor4(&data, [1, 1, h, w]);
    let out = laplacian(img);
    let k = [0.0f32, 1.0, 0.0, 1.0, -4.0, 1.0, 0.0, 1.0, 0.0];
    let exp = ref_conv2d_plane(&data, h, w, &k, 3, 3, PaddingMode::Border);
    assert_close(&to_vec(&out), &exp, 1e-5, 1e-5, "laplacian manual border");
}

#[test]
fn laplacian_grad_fd() {
    let andev = autodiff_device();
    let shape = [1, 2, 4, 4];
    let n = shape.iter().product::<usize>();
    let base: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.29).cos()).collect();
    let weights: Vec<f32> = (0..n).map(|i| 0.4 + (i as f32) * 0.09).collect();

    let img = tensor4_on(&base, shape, &andev).require_grad();
    let out = laplacian(img.clone());
    let loss = (out * tensor4_on(&weights, shape, &andev)).sum();
    let grads = loss.backward();
    let g = to_vec(&img.grad(&grads).expect("laplacian grad"));

    let f = |v: &[f32]| -> f32 {
        let x = tensor4(v, shape);
        let o = laplacian(x);
        to_vec::<4>(&o)
            .iter()
            .zip(weights.iter())
            .map(|(a, b)| a * b)
            .sum()
    };
    let num = central_diff(&base, 1e-3, f);
    assert_grad_close(&g, &num, 1e-2, 1e-2, "laplacian grad");
}

// ---------------------------------------------------------------------------
// rgb_to_gray
// ---------------------------------------------------------------------------

#[test]
fn rgb_to_gray_pure_colors_and_mixed_pixel() {
    // Pure red -> 0.299, pure green -> 0.587, pure blue -> 0.114,
    // mixed pixel (0.2, 0.4, 0.8) -> 0.299*0.2 + 0.587*0.4 + 0.114*0.8.
    // Image [1,3,1,4] with 4 pixels: red, green, blue, mixed.
    let data = [
        // R channel
        1.0f32, 0.0, 0.0, 0.2, // G channel
        0.0, 1.0, 0.0, 0.4, // B channel
        0.0, 0.0, 1.0, 0.8,
    ];
    let img = tensor4(&data, [1, 3, 1, 4]);
    let out = rgb_to_gray(img);
    assert_eq!(out.dims(), [1, 1, 1, 4]);
    let exp = [
        0.299f32,
        0.587,
        0.114,
        0.299 * 0.2 + 0.587 * 0.4 + 0.114 * 0.8,
    ];
    assert_close(&to_vec(&out), &exp, 1e-6, 1e-6, "rgb_to_gray hand values");
}

#[test]
fn rgb_to_gray_grad_fd() {
    // Loss = sum(gray * weights); grad wrt channel 0 must be 0.299*w,
    // channel 1 0.587*w, channel 2 0.114*w. Check both autodiff and FD.
    let andev = autodiff_device();
    let shape = [1, 3, 2, 3];
    let n = shape.iter().product::<usize>();
    let base: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.61).sin()).collect();
    let nout = 6;
    let weights: Vec<f32> = (0..nout).map(|i| 0.5 + (i as f32) * 0.17).collect();

    let img = tensor4_on(&base, shape, &andev).require_grad();
    let gray = rgb_to_gray(img.clone());
    let loss = (gray * tensor4_on(&weights, [1, 1, 2, 3], &andev)).sum();
    let grads = loss.backward();
    let g = to_vec(&img.grad(&grads).expect("gray grad"));

    // Analytic expectation.
    let mut exp = vec![0.0f32; n];
    let coeff = [0.299f32, 0.587, 0.114];
    for c in 0..3 {
        for p in 0..nout {
            exp[c * nout + p] = coeff[c] * weights[p];
        }
    }
    assert_grad_close(&g, &exp, 1e-5, 1e-5, "rgb_to_gray analytic grad");

    let f = |v: &[f32]| -> f32 {
        let x = tensor4(v, shape);
        let o = rgb_to_gray(x);
        to_vec::<4>(&o)
            .iter()
            .zip(weights.iter())
            .map(|(a, b)| a * b)
            .sum()
    };
    let num = central_diff(&base, 1e-3, f);
    assert_grad_close(&g, &num, 1e-2, 1e-2, "rgb_to_gray grad FD");
}

#[test]
#[should_panic(expected = "rgb_to_gray")]
fn rgb_to_gray_wrong_channels_panics() {
    let img = tensor4(&[1.0; 14], [1, 1, 2, 7]);
    let _ = rgb_to_gray(img);
}

#[test]
#[should_panic(expected = "rgb_to_gray")]
fn rgb_to_gray_four_channels_panics() {
    let img = tensor4(&[1.0; 32], [1, 4, 2, 4]);
    let _ = rgb_to_gray(img);
}
