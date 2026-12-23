//! Tests for `warp_affine`, `warp_perspective` and `remap`.

mod common;
use common::*;

use burn::tensor::Tensor;
use burn_kornia::{remap, warp_affine, warp_perspective};
use burn_kornia::{Interpolation, PaddingMode, WarpOptions};

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn identity_affine(n: usize) -> Vec<f32> {
    let mut v = Vec::with_capacity(n * 6);
    for _ in 0..n {
        v.extend_from_slice(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
    }
    v
}

fn options(align_corners: bool) -> WarpOptions {
    WarpOptions::default().with_align_corners(align_corners)
}

/// A ramp image `[N, C, H, W]` with distinct values per (n, c, y, x):
/// value = 1 + n*1000 + c*100 + y*10 + x.
fn ramp_image(n: usize, c: usize, h: usize, w: usize) -> Vec<f32> {
    let mut v = Vec::with_capacity(n * c * h * w);
    for ni in 0..n {
        for ci in 0..c {
            for y in 0..h {
                for x in 0..w {
                    v.push((1 + ni * 1000 + ci * 100 + y * 10 + x) as f32);
                }
            }
        }
    }
    v
}

/// Independent host reference for bilinear `grid_sample` with
/// `align_corners = true` and zero padding. Coordinates are assumed strictly
/// inside `(-1, 1)` so boundary rules do not matter.
fn host_bilinear_align_corners_true(
    image: &[f32],
    dims: [usize; 4],
    grid: &[(f32, f32)],
    out_hw: (usize, usize),
) -> Vec<f32> {
    let [n, c, h, w] = dims;
    let (oh, ow) = out_hw;
    assert_eq!(grid.len(), n * oh * ow);
    let mut out = Vec::with_capacity(n * c * oh * ow);
    for ni in 0..n {
        for ci in 0..c {
            for oy in 0..oh {
                for ox in 0..ow {
                    let (gx, gy) = grid[ni * oh * ow + oy * ow + ox];
                    let ix = (gx + 1.0) * (w - 1) as f32 / 2.0;
                    let iy = (gy + 1.0) * (h - 1) as f32 / 2.0;
                    let x0 = ix.floor() as i32;
                    let y0 = iy.floor() as i32;
                    let fx = ix - x0 as f32;
                    let fy = iy - y0 as f32;
                    let mut acc = 0.0f32;
                    for (dy, wy) in [(0, 1.0 - fy), (1, fy)] {
                        for (dx, wx) in [(0, 1.0 - fx), (1, fx)] {
                            let yy = y0 + dy;
                            let xx = x0 + dx;
                            if yy >= 0 && yy < h as i32 && xx >= 0 && xx < w as i32 {
                                let idx = ((ni * c + ci) * h + yy as usize) * w + xx as usize;
                                acc += image[idx] * wx * wy;
                            }
                        }
                    }
                    out.push(acc);
                }
            }
        }
    }
    out
}

/// Normalized coordinate of pixel center `i` for size `size`.
fn center_coord(i: usize, size: usize, align_corners: bool) -> f32 {
    if align_corners {
        if size > 1 {
            2.0 * i as f32 / (size - 1) as f32 - 1.0
        } else {
            0.0
        }
    } else {
        (2.0 * i as f32 + 1.0) / size as f32 - 1.0
    }
}

// ---------------------------------------------------------------------------
// Identity affine
// ---------------------------------------------------------------------------

#[test]
fn identity_affine_exact_align_corners_false_and_true() {
    // Non-square shapes 2x3 and 3x2, batch N=2 with different channel counts.
    for &(c, h, w) in &[(3usize, 2usize, 3usize), (2usize, 3usize, 2usize)] {
        let n = 2;
        let img = ramp_image(n, c, h, w);
        let img_t = tensor4(&img, [n, c, h, w]);
        for align in [false, true] {
            let aff = tensor3(&identity_affine(n), [n, 2, 3]);
            let out = warp_affine(img_t.clone(), aff, (h, w), options(align));
            assert_eq!(out.dims(), [n, c, h, w]);
            let got = to_vec(&out);
            assert_close(
                &got,
                &img,
                1e-5,
                0.0,
                &format!("identity affine align={align} c={c}"),
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Pixel-center / half-pixel geometry
// ---------------------------------------------------------------------------

#[test]
fn half_pixel_center_formula_selects_exact_pixels() {
    // align_corners = false: pixel center i maps to (2i+1)/size - 1.
    // Build an explicit remap grid using that formula and check exact pixels.
    let (h, w) = (2usize, 3usize);
    let img = vec![10.0f32, 20.0, 30.0, 40.0, 50.0, 60.0];
    let img_t = tensor4(&img, [1, 1, h, w]);
    let mut grid = Vec::with_capacity(h * w * 2);
    for y in 0..h {
        for x in 0..w {
            grid.push(center_coord(x, w, false));
            grid.push(center_coord(y, h, false));
        }
    }
    let grid_t = tensor4(&grid, [1, h, w, 2]);
    let out = remap(img_t.clone(), grid_t, options(false));
    assert_eq!(out.dims(), [1, 1, h, w]);
    assert_close(
        &to_vec(&out),
        &img,
        1e-6,
        0.0,
        "remap at half-pixel centers",
    );

    // Identity affine with align_corners=false also reproduces exact pixels.
    let aff = tensor3(&identity_affine(1), [1, 2, 3]);
    let out2 = warp_affine(img_t, aff, (h, w), options(false));
    assert_close(
        &to_vec(&out2),
        &img,
        1e-5,
        0.0,
        "identity affine half-pixel",
    );
}

#[test]
fn align_corners_true_corner_coords_select_corner_pixels() {
    // 3x3 image; remap 2x2 grid with normalized coords exactly {-1, 1} selects
    // the four corner pixels.
    let img: Vec<f32> = (1..=9).map(|v| v as f32).collect();
    let img_t = tensor4(&img, [1, 1, 3, 3]);
    // grid order: (row0,col0) -> (-1,-1) = pixel (0,0)=1;
    // (row0,col1) -> (1,-1) = pixel (0,2)=3;
    // (row1,col0) -> (-1,1) = pixel (2,0)=7;
    // (row1,col1) -> (1,1) = pixel (2,2)=9.
    let grid = vec![-1.0f32, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0];
    let grid_t = tensor4(&grid, [1, 2, 2, 2]);
    let out = remap(img_t.clone(), grid_t, options(true));
    assert_close(
        &to_vec(&out),
        &[1.0, 3.0, 7.0, 9.0],
        1e-6,
        0.0,
        "corner coords align_corners=true",
    );

    // Identity affine align_corners=true returns the input exactly.
    let aff = tensor3(&identity_affine(1), [1, 2, 3]);
    let out2 = warp_affine(img_t, aff, (3, 3), options(true));
    assert_close(
        &to_vec(&out2),
        &img,
        1e-5,
        0.0,
        "identity affine align_corners=true",
    );
}

// ---------------------------------------------------------------------------
// Translation / scale and fractional bilinear samples (hand-computed)
// ---------------------------------------------------------------------------

#[test]
fn translation_and_scale_hand_computed_align_corners_true() {
    // 3x3 image [[1,2,3],[4,5,6],[7,8,9]], align_corners=true, W=3.
    let img: Vec<f32> = (1..=9).map(|v| v as f32).collect();
    let img_t = tensor4(&img, [1, 1, 3, 3]);

    // Translation by +1 pixel in x: dx = 2/(W-1) = 1.0 normalized.
    // x_in = x + 1 samples one column to the right; right column out of
    // bounds -> zeros padding.
    let aff_t = tensor3(&[1.0f32, 0.0, 1.0, 0.0, 1.0, 0.0], [1, 2, 3]);
    let out_t = warp_affine(img_t.clone(), aff_t, (3, 3), options(true));
    assert_close(
        &to_vec(&out_t),
        &[2.0, 3.0, 0.0, 5.0, 6.0, 0.0, 8.0, 9.0, 0.0],
        1e-5,
        0.0,
        "translation +1 px",
    );

    // Translation by half a pixel: dx = 0.5 normalized = 0.5 pixel in a 2-px
    // span? For W=3, 1 normalized unit = 1 pixel, so dx=0.5 shifts half a
    // pixel. Row 1 becomes [4, 4.5, 5.5] (last col blends 5? derive below).
    // x_in for output cols 0,1,2 = -0.5, 0.5, 1.5:
    //   col0: ix = (-0.5+1)*1 = 0.5 -> 0.5*4 + 0.5*5 = 4.5? Wait row1 cols 0,1
    //   are 4,5 -> 4.5. col1: ix = 1.5 -> 0.5*5 + 0.5*6 = 5.5, col2: ix=2.5
    //   out of range -> 0.5*6 (pixel 2 weight 0.5, pixel 3 zero) = 3.0.
    let aff_half = tensor3(&[1.0f32, 0.0, 0.5, 0.0, 1.0, 0.0], [1, 2, 3]);
    let out_half = warp_affine(img_t.clone(), aff_half, (3, 3), options(true));
    assert_close(
        &to_vec(&out_half),
        &[1.5, 2.5, 1.5, 4.5, 5.5, 3.0, 7.5, 8.5, 4.5],
        1e-5,
        0.0,
        "translation +0.5 normalized",
    );

    // Scale by 0.5 in x and y: x_in = 0.5 x, y_in = 0.5 y.
    // For W=3, align_corners=true: ix = (gx+1)*(W-1)/2 = gx + 1, so output
    // cols x=-1,0,1 give ix = 0.5, 1, 1.5 (and the same for rows).
    // Per-row bilinear samples: row0 [1.5, 2, 2.5], row1 [4.5, 5, 5.5],
    // row2 [7.5, 8, 8.5].
    // Output row iy=0.5 = 0.5*row0 + 0.5*row1 = [3.0, 3.5, 4.0];
    // iy=1 = row1 = [4.5, 5, 5.5]; iy=1.5 = 0.5*row1 + 0.5*row2 = [6.0, 6.5, 7.0].
    let aff_scale = tensor3(&[0.5f32, 0.0, 0.0, 0.0, 0.5, 0.0], [1, 2, 3]);
    let out_scale = warp_affine(img_t, aff_scale, (3, 3), options(true));
    assert_close(
        &to_vec(&out_scale),
        &[3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0],
        1e-5,
        0.0,
        "scale 0.5",
    );
}

#[test]
fn fractional_bilinear_sample_hand_computed() {
    // 3x3 image, align_corners=true, 1x1 output -> base grid (0,0).
    // affine translation a02 = -0.5 gives x_in = -0.5 -> ix = 0.5 in W=3,
    // y_in = 0 -> iy = 1.0 (row 1). Row 1 is [4,5,6] -> 0.5*(4+5) = 4.5.
    let img: Vec<f32> = (1..=9).map(|v| v as f32).collect();
    let img_t = tensor4(&img, [1, 1, 3, 3]);
    let aff = tensor3(&[1.0f32, 0.0, -0.5, 0.0, 1.0, 0.0], [1, 2, 3]);
    let out = warp_affine(img_t.clone(), aff, (1, 1), options(true));
    assert_close(
        &to_vec(&out),
        &[4.5],
        1e-5,
        0.0,
        "fractional bilinear align_corners=true",
    );

    // align_corners=false, 1x1 output base grid is (0,0). For W=3, x_in=0 maps
    // to ix = ((0+1)*3 - 1)/2 = 1.0 (center col 1); with a02=0.25,
    // ix = ((0.25+1)*3 - 1)/2 = 1.375 -> 0.625*5 + 0.375*6 = 5.375.
    let aff2 = tensor3(&[1.0f32, 0.0, 0.25, 0.0, 1.0, 0.0], [1, 2, 3]);
    let out2 = warp_affine(img_t, aff2, (1, 1), options(false));
    assert_close(
        &to_vec(&out2),
        &[5.375],
        1e-5,
        0.0,
        "fractional bilinear align_corners=false",
    );
}

// ---------------------------------------------------------------------------
// Perspective
// ---------------------------------------------------------------------------

#[test]
fn perspective_identity_and_affine_equivalence() {
    let n = 2;
    let (c, h, w) = (2usize, 3usize, 4usize);
    let img = ramp_image(n, c, h, w);
    let img_t = tensor4(&img, [n, c, h, w]);

    // Identity 3x3 returns exact input for both align_corners settings.
    let mut ident = Vec::new();
    for _ in 0..n {
        ident.extend_from_slice(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
    }
    let m_t = tensor3(&ident, [n, 3, 3]);
    for align in [false, true] {
        let out = warp_perspective(img_t.clone(), m_t.clone(), (h, w), options(align));
        assert_eq!(out.dims(), [n, c, h, w]);
        assert_close(
            &to_vec(&out),
            &img,
            1e-5,
            0.0,
            &format!("perspective identity align={align}"),
        );
    }

    // Bottom row [0,0,1] makes perspective equivalent to affine.
    let mut affine_vals = Vec::new();
    let mut mat_vals = Vec::new();
    for i in 0..n {
        let a = [0.8f32, 0.05, 0.07 + 0.02 * i as f32, -0.04, 0.75, -0.06];
        affine_vals.extend_from_slice(&a);
        mat_vals.extend_from_slice(&[a[0], a[1], a[2], a[3], a[4], a[5], 0.0, 0.0, 1.0]);
    }
    let aff_t = tensor3(&affine_vals, [n, 2, 3]);
    let mat_t = tensor3(&mat_vals, [n, 3, 3]);
    for align in [false, true] {
        let out_a = warp_affine(img_t.clone(), aff_t.clone(), (3, 3), options(align));
        let out_p = warp_perspective(img_t.clone(), mat_t.clone(), (3, 3), options(align));
        assert_close(
            &to_vec(&out_p),
            &to_vec(&out_a),
            1e-5,
            0.0,
            &format!("perspective == affine for bottom row [0,0,1] align={align}"),
        );
    }
}

#[test]
fn perspective_projective_matches_host_reference() {
    // 3x3 image, 3x3 output, align_corners=true. Matrix keeps all sampled
    // coordinates strictly inside (-1,1).
    let img: Vec<f32> = (1..=9).map(|v| v as f32).collect();
    let img_t = tensor4(&img, [1, 1, 3, 3]);
    let m = [0.8f32, 0.0, 0.0, 0.0, 0.8, 0.0, 0.1, 0.0, 1.0];
    let m_t = tensor3(&m, [1, 3, 3]);

    // Independent host reference: compute host grid from perspective formula.
    let (oh, ow) = (3usize, 3usize);
    let mut grid = Vec::new();
    for oy in 0..oh {
        let y = center_coord(oy, oh, true);
        for ox in 0..ow {
            let x = center_coord(ox, ow, true);
            let den = m[6] * x + m[7] * y + m[8];
            let gx = (m[0] * x + m[1] * y + m[2]) / den;
            let gy = (m[3] * x + m[4] * y + m[5]) / den;
            assert!(
                gx > -1.0 && gx < 1.0 && gy > -1.0 && gy < 1.0,
                "test matrix must stay interior"
            );
            grid.push((gx, gy));
        }
    }
    let expected = host_bilinear_align_corners_true(&img, [1, 1, 3, 3], &grid, (oh, ow));
    let out = warp_perspective(img_t, m_t, (oh, ow), options(true));
    assert_close(
        &to_vec(&out),
        &expected,
        1e-5,
        1e-5,
        "perspective vs host reference",
    );
}

// ---------------------------------------------------------------------------
// Gradient checks (central finite differences)
// ---------------------------------------------------------------------------

/// Tolerance note: bilinear grid_sample is piecewise-linear, so its derivative
/// is piecewise constant with kinks at integer pixel coordinates and at the
/// image boundary. We choose generic (non-integer) coordinates strictly inside
/// the image so all FD samples stay on one linear piece. Central FD step is
/// eps = 1e-2, and we accept atol = 2e-2, rtol = 2e-2 (f32 roundoff plus tiny
/// curvature from the grid analyticity).
const FD_EPS: f32 = 1e-2;
const GRAD_ATOL: f32 = 2e-2;
const GRAD_RTOL: f32 = 2e-2;

fn weighted_sum_loss(warped: &Tensor<4>, weights: &Tensor<4>) -> Tensor<1> {
    (warped.clone() * weights.clone()).sum()
}

#[test]
fn warp_affine_gradients_vs_fd_image_and_affine() {
    let dev = autodiff_device();
    let base = base_device();
    let (n, c, h, w) = (1usize, 2usize, 5usize, 5usize);
    let out_hw = (3usize, 3usize);
    let img_vals: Vec<f32> = (0..n * c * h * w)
        .map(|i| ((i * 7 % 11) as f32) * 0.37 - 1.3)
        .collect();
    let aff_vals = [0.62f32, 0.07, 0.11, -0.05, 0.67, -0.09];
    let out_elems = n * c * out_hw.0 * out_hw.1;
    let weights: Vec<f32> = (0..out_elems)
        .map(|i| ((i * 5 % 9) as f32) * 0.23 + 0.4)
        .collect();
    let opts = options(true);

    let img = tensor4_on(&img_vals, [n, c, h, w], &dev).require_grad();
    let aff = tensor3_on(&aff_vals, [n, 2, 3], &dev).require_grad();
    let w_t = tensor4_on(&weights, [n, c, out_hw.0, out_hw.1], &base);
    let out = warp_affine(img.clone(), aff.clone(), out_hw, opts);
    let loss = weighted_sum_loss(&out, &w_t);
    let grads = loss.backward();
    let g_img = to_vec(&img.grad(&grads).expect("image grad"));
    let g_aff = to_vec(&aff.grad(&grads).expect("affine grad"));
    assert_eq!(g_img.len(), img_vals.len());
    assert_eq!(g_aff.len(), aff_vals.len());

    let weights_plain = tensor4(&weights, [n, c, out_hw.0, out_hw.1]);
    let loss_img = |v: &[f32]| -> f32 {
        let it = tensor4(v, [n, c, h, w]);
        let at = tensor3(&aff_vals, [n, 2, 3]);
        let o = warp_affine(it, at, out_hw, opts);
        scalar(&weighted_sum_loss(&o, &weights_plain))
    };
    let loss_aff = |v: &[f32]| -> f32 {
        let it = tensor4(&img_vals, [n, c, h, w]);
        let at = tensor3(v, [n, 2, 3]);
        let o = warp_affine(it, at, out_hw, opts);
        scalar(&weighted_sum_loss(&o, &weights_plain))
    };
    let fd_img = central_diff(&img_vals, FD_EPS, loss_img);
    let fd_aff = central_diff(&aff_vals, FD_EPS, loss_aff);
    assert_grad_close(
        &g_img,
        &fd_img,
        GRAD_ATOL,
        GRAD_RTOL,
        "warp_affine image grad",
    );
    assert_grad_close(
        &g_aff,
        &fd_aff,
        GRAD_ATOL,
        GRAD_RTOL,
        "warp_affine affine grad",
    );
}

#[test]
fn warp_perspective_gradients_vs_fd_image_and_matrix() {
    let dev = autodiff_device();
    let base = base_device();
    let (n, c, h, w) = (1usize, 2usize, 5usize, 5usize);
    let out_hw = (3usize, 3usize);
    let img_vals: Vec<f32> = (0..n * c * h * w)
        .map(|i| ((i * 3 % 13) as f32) * 0.29 - 1.1)
        .collect();
    let mat_vals = [0.55f32, 0.05, 0.10, -0.04, 0.60, -0.08, 0.05, -0.03, 1.0];
    let out_elems = n * c * out_hw.0 * out_hw.1;
    let weights: Vec<f32> = (0..out_elems)
        .map(|i| ((i * 4 % 7) as f32) * 0.31 + 0.2)
        .collect();
    let opts = options(true);

    let img = tensor4_on(&img_vals, [n, c, h, w], &dev).require_grad();
    let mat = tensor3_on(&mat_vals, [n, 3, 3], &dev).require_grad();
    let w_t = tensor4_on(&weights, [n, c, out_hw.0, out_hw.1], &base);
    let out = warp_perspective(img.clone(), mat.clone(), out_hw, opts);
    let loss = weighted_sum_loss(&out, &w_t);
    let grads = loss.backward();
    let g_img = to_vec(&img.grad(&grads).expect("image grad"));
    let g_mat = to_vec(&mat.grad(&grads).expect("matrix grad"));

    let weights_plain = tensor4(&weights, [n, c, out_hw.0, out_hw.1]);
    let loss_img = |v: &[f32]| -> f32 {
        let it = tensor4(v, [n, c, h, w]);
        let mt = tensor3(&mat_vals, [n, 3, 3]);
        let o = warp_perspective(it, mt, out_hw, opts);
        scalar(&weighted_sum_loss(&o, &weights_plain))
    };
    let loss_mat = |v: &[f32]| -> f32 {
        let it = tensor4(&img_vals, [n, c, h, w]);
        let mt = tensor3(v, [n, 3, 3]);
        let o = warp_perspective(it, mt, out_hw, opts);
        scalar(&weighted_sum_loss(&o, &weights_plain))
    };
    let fd_img = central_diff(&img_vals, FD_EPS, loss_img);
    let fd_mat = central_diff(&mat_vals, FD_EPS, loss_mat);
    assert_grad_close(
        &g_img,
        &fd_img,
        GRAD_ATOL,
        GRAD_RTOL,
        "warp_perspective image grad",
    );
    assert_grad_close(
        &g_mat,
        &fd_mat,
        GRAD_ATOL,
        GRAD_RTOL,
        "warp_perspective matrix grad",
    );
}

#[test]
fn remap_gradients_vs_fd_image_and_grid() {
    let dev = autodiff_device();
    let base = base_device();
    let [n, c, h, w] = [1usize, 2usize, 3usize, 4usize];
    let [oh, ow] = [2usize, 2usize];
    let img_vals: Vec<f32> = (0..n * c * h * w)
        .map(|i| ((i * 5 % 11) as f32) * 0.41 - 0.7)
        .collect();
    // Generic interior coordinates with non-integer pixel positions (W=4,H=3,
    // align_corners=true -> ix=(x+1)*1.5, iy=(y+1)*1.0).
    let grid_vals = vec![-0.63f32, -0.37, 0.21, -0.41, -0.27, 0.33, 0.56, 0.42];
    let out_elems = n * c * oh * ow;
    let weights: Vec<f32> = (0..out_elems)
        .map(|i| ((i * 7 % 5) as f32) * 0.37 + 0.3)
        .collect();
    let opts = options(true);

    let img = tensor4_on(&img_vals, [n, c, h, w], &dev).require_grad();
    let grid = tensor4_on(&grid_vals, [n, oh, ow, 2], &dev).require_grad();
    let w_t = tensor4_on(&weights, [n, c, oh, ow], &base);
    let out = remap(img.clone(), grid.clone(), opts);
    let loss = weighted_sum_loss(&out, &w_t);
    let grads = loss.backward();
    let g_img = to_vec(&img.grad(&grads).expect("image grad"));
    let g_grid = to_vec(&grid.grad(&grads).expect("grid grad"));

    let weights_plain = tensor4(&weights, [n, c, oh, ow]);
    let loss_img = |v: &[f32]| -> f32 {
        let it = tensor4(v, [n, c, h, w]);
        let gt = tensor4(&grid_vals, [n, oh, ow, 2]);
        let o = remap(it, gt, opts);
        scalar(&weighted_sum_loss(&o, &weights_plain))
    };
    let loss_grid = |v: &[f32]| -> f32 {
        let it = tensor4(&img_vals, [n, c, h, w]);
        let gt = tensor4(v, [n, oh, ow, 2]);
        let o = remap(it, gt, opts);
        scalar(&weighted_sum_loss(&o, &weights_plain))
    };
    let fd_img = central_diff(&img_vals, FD_EPS, loss_img);
    let fd_grid = central_diff(&grid_vals, FD_EPS, loss_grid);
    assert_grad_close(&g_img, &fd_img, GRAD_ATOL, GRAD_RTOL, "remap image grad");
    assert_grad_close(&g_grid, &fd_grid, GRAD_ATOL, GRAD_RTOL, "remap grid grad");
}

// ---------------------------------------------------------------------------
// Panic / validation tests
// ---------------------------------------------------------------------------

#[test]
#[should_panic(expected = "warp_affine")]
fn warp_affine_wrong_shape_panics() {
    let img = tensor4(&[0.0; 2 * 2], [1, 1, 2, 2]);
    let aff = tensor3(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0], [1, 3, 3]);
    let _ = warp_affine(img, aff, (2, 2), options(false));
}

#[test]
#[should_panic(expected = "warp_affine")]
fn warp_affine_zero_out_hw_panics() {
    let img = tensor4(&[0.0; 2 * 2], [1, 1, 2, 2]);
    let aff = tensor3(&identity_affine(1), [1, 2, 3]);
    let _ = warp_affine(img, aff, (0, 2), options(false));
}

#[test]
#[should_panic(expected = "warp_affine")]
fn warp_affine_batch_mismatch_panics() {
    let img = tensor4(&[0.0; 2 * 2 * 2], [2, 1, 2, 2]);
    let aff = tensor3(&identity_affine(1), [1, 2, 3]);
    let _ = warp_affine(img, aff, (2, 2), options(false));
}

#[test]
#[should_panic(expected = "warp_perspective")]
fn warp_perspective_wrong_shape_panics() {
    let img = tensor4(&[0.0; 2 * 2], [1, 1, 2, 2]);
    let mat = tensor3(&identity_affine(1), [1, 2, 3]);
    let _ = warp_perspective(img, mat, (2, 2), options(false));
}

#[test]
#[should_panic(expected = "warp_perspective")]
fn warp_perspective_zero_out_hw_panics() {
    let img = tensor4(&[0.0; 2 * 2], [1, 1, 2, 2]);
    let mat = tensor3(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], [1, 3, 3]);
    let _ = warp_perspective(img, mat, (2, 0), options(false));
}

#[test]
#[should_panic(expected = "remap")]
fn remap_wrong_grid_shape_panics() {
    let img = tensor4(&[0.0; 2 * 2], [1, 1, 2, 2]);
    let grid = tensor4(&[0.0; 2 * 2 * 3], [1, 2, 2, 3]);
    let _ = remap(img, grid, options(false));
}

#[test]
#[should_panic(expected = "remap")]
fn remap_batch_mismatch_panics() {
    let img = tensor4(&[0.0; 2 * 2 * 2], [2, 1, 2, 2]);
    let grid = tensor4(&[0.0; 2 * 2 * 2], [1, 2, 2, 2]);
    let _ = remap(img, grid, options(false));
}

#[test]
#[should_panic(expected = "remap")]
fn remap_zero_grid_hw_panics() {
    let img = tensor4(&[0.0; 2 * 2], [1, 1, 2, 2]);
    let grid = tensor4(&[], [1, 0, 2, 2]);
    let _ = remap(img, grid, options(false));
}

#[test]
#[should_panic(expected = "warp_affine")]
fn warp_affine_empty_image_panics() {
    let img = tensor4(&[], [1, 1, 0, 2]);
    let aff = tensor3(&identity_affine(1), [1, 2, 3]);
    let _ = warp_affine(img, aff, (2, 2), options(false));
}

// Silence unused-import warning for helpers intentionally exposed for docs.
#[test]
fn interpolation_and_padding_options_smoke() {
    if !nearest_supported() {
        skip_nearest("interpolation_and_padding_options_smoke");
        return;
    }
    // A nearest/zeros identity pass should also be exact on pixel centers.
    let img = vec![1.0f32, 2.0, 3.0, 4.0];
    let img_t = tensor4(&img, [1, 1, 2, 2]);
    let opts = WarpOptions::new()
        .with_interpolation(Interpolation::Nearest)
        .with_padding(PaddingMode::Zeros)
        .with_align_corners(true);
    let aff = tensor3(&identity_affine(1), [1, 2, 3]);
    let out = warp_affine(img_t, aff, (2, 2), opts);
    assert_close(&to_vec(&out), &img, 1e-6, 0.0, "nearest identity");
}

// ---------------------------------------------------------------------------
// Edge guards: degenerate perspective denominator
// ---------------------------------------------------------------------------

/// Bottom row `[0, 0, 0]` -> denominator is zero everywhere, so the perspective
/// divide produces NaN/inf coordinates. Those are replaced by a large
/// out-of-range fallback before grid_sample, so with zeros padding the output
/// is all zeros (shape preserved, finite, no panic).
#[test]
fn perspective_degenerate_zero_bottom_row_zeros_output() {
    let (n, c, h, w) = (1usize, 2usize, 4usize, 4usize);
    let img = ramp_image(n, c, h, w);
    let img_t = tensor4(&img, [n, c, h, w]);
    let m = [1.0f32, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0];
    let m_t = tensor3(&m, [n, 3, 3]);
    for align in [false, true] {
        let out = warp_perspective(img_t.clone(), m_t.clone(), (h, w), options(align));
        assert_eq!(out.dims(), [n, c, h, w]);
        let vals = to_vec(&out);
        assert!(
            vals.iter().all(|v| v.is_finite()),
            "degenerate perspective output must be finite align={align}: {vals:?}"
        );
        assert!(
            vals.iter().all(|v| *v == 0.0),
            "degenerate perspective + zeros padding must be all zero align={align}: {vals:?}"
        );
    }
}

/// Degenerate case on the autodiff device: the forward output stays finite
/// and backward does not panic. The guard is forward-only: the image gradient
/// is finite (zeros padding contributes nothing), while the matrix gradient
/// flows through the `0/0` perspective divide and may be NaN, so it is not
/// asserted finite .
#[test]
fn perspective_degenerate_backward_runs_and_output_finite() {
    let dev = autodiff_device();
    let (n, c, h, w) = (1usize, 1usize, 4usize, 4usize);
    let img_vals = ramp_image(n, c, h, w);
    let mat_vals = [1.0f32, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0];
    let img = tensor4_on(&img_vals, [n, c, h, w], &dev).require_grad();
    let mat = tensor3_on(&mat_vals, [n, 3, 3], &dev).require_grad();
    let out = warp_perspective(img.clone(), mat.clone(), (h, w), options(false));
    let vals = to_vec(&out.clone());
    assert!(
        vals.iter().all(|v| v.is_finite()),
        "degenerate perspective autodiff output must be finite: {vals:?}"
    );
    let loss = out.sum();
    let grads = loss.backward();
    if let Some(g) = img.grad(&grads) {
        let gv = to_vec(&g);
        assert!(
            gv.iter().all(|v| v.is_finite()),
            "degenerate perspective image grad must be finite: {gv:?}"
        );
    }
    // Matrix grad flows through the singular divide; only require it exists.
    let _ = mat.grad(&grads);
}

#[test]
fn perspective_gradients_stay_finite_when_the_denominator_is_zero() {
    let device = autodiff_device();
    let image = Tensor::<4>::ones([1, 1, 5, 5], &device).require_grad();
    // The denominator is x + 1, which is 0 in the first column.
    let m = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0];
    let matrix = tensor3_on(&m, [1, 3, 3], &device).require_grad();
    let out = warp_perspective(image.clone(), matrix.clone(), (5, 5), options(true));
    assert!(to_vec(&out).iter().all(|v| v.is_finite()));
    let grads = out.sum().backward();
    for g in [
        to_vec(&image.grad(&grads).unwrap()),
        to_vec(&matrix.grad(&grads).unwrap()),
    ] {
        assert!(g.iter().all(|v| v.is_finite()), "{g:?}");
    }
}

#[test]
fn remap_accepts_a_permuted_grid() {
    // Flow networks return `[N, 2, H, W]`. After `permute`, x and y are not neighbors in memory.
    let (h, w) = (3, 4);
    let center = |i: usize, size: usize| (2 * i + 1) as f32 / size as f32 - 1.0;
    let mut coordinates: Vec<f32> = (0..h * w).map(|i| center(i % w, w)).collect();
    coordinates.extend((0..h * w).map(|i| center(i / w, h)));
    let pixels: Vec<f32> = (0..h * w).map(|i| i as f32).collect();
    for device in [base_device(), base_device().autodiff()] {
        let image = tensor4_on(&pixels, [1, 1, h, w], &device);
        let grid = tensor4_on(&coordinates, [1, 2, h, w], &device).permute([0, 2, 3, 1]);
        let out = remap(image, grid, WarpOptions::default());
        assert_close(&to_vec(&out), &pixels, 1e-5, 0.0, &format!("{device:?}"));
    }
}
