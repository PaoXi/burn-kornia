//! Differentiable image warping operations built on `grid_sample_2d`.

use crate::ops::grid::normalized_base_grid;
use crate::types::WarpOptions;
use burn::tensor::Tensor;

/// Validate common image / output-size preconditions for the warp ops.
fn validate_image_and_out(image: &Tensor<4>, out_hw: (usize, usize), func: &str) {
    let [n, c, h, w] = image.dims();
    assert!(
        n > 0 && c > 0 && h > 0 && w > 0,
        "{func}: image dims [N,C,H,W] must all be > 0, got [{n},{c},{h},{w}]"
    );
    let (out_h, out_w) = out_hw;
    assert!(
        out_h > 0 && out_w > 0,
        "{func}: out_hw dimensions must both be > 0, got ({out_h},{out_w})"
    );
}

/// Extract a per-batch column of the affine matrix as a `[N,1,1]` tensor.
fn affine_col(affine: &Tensor<3>, row: usize, col: usize, n: usize) -> Tensor<3> {
    affine.clone().slice([0..n, row..row + 1, col..col + 1])
}

/// Warp an image with a per-sample affine matrix.
///
/// # Arguments
/// * `image` — `[N, C, H, W]` float tensor.
/// * `affine` — `[N, 2, 3]` tensor mapping **normalized output coordinates**
///   `(x_out, y_out)` to **normalized input coordinates**
///   `(x_in, y_in) = A [x_out, y_out, 1]^T` (PyTorch `affine_grid` / STN
///   convention), i.e. `x_in = a00*x + a01*y + a02` and
///   `y_in = a10*x + a11*y + a12`. Both `image` and `affine` receive
///   gradients.
/// * `out_hw` — output spatial size `(H_out, W_out)`.
/// * `options` — interpolation, padding and `align_corners` convention.
///
/// # Returns
/// `[N, C, H_out, W_out]` warped image.
///
/// # Panics
/// Panics if the image dims `[N, C, H, W]` are not all `> 0`, if `out_hw`
/// has a zero dimension, if `affine` does not have shape `[N, 2, 3]`, or if
/// its batch dimension differs from the image batch.
pub fn warp_affine(
    image: Tensor<4>,
    affine: Tensor<3>,
    out_hw: (usize, usize),
    options: WarpOptions,
) -> Tensor<4> {
    let [n, _c, _h, _w] = image.dims();
    validate_image_and_out(&image, out_hw, "warp_affine");
    let ad = affine.dims();
    assert!(
        ad[0] == n && ad[1] == 2 && ad[2] == 3,
        "warp_affine: expected affine shape [N,2,3] with N={n}, got [{},{},{}]",
        ad[0],
        ad[1],
        ad[2]
    );

    let grid = normalized_base_grid(n, out_hw, options.align_corners, &image.device());
    let x = grid
        .clone()
        .slice([0..n, 0..out_hw.0, 0..out_hw.1, 0..1])
        .squeeze_dims::<3>(&[3]);
    let y = grid
        .clone()
        .slice([0..n, 0..out_hw.0, 0..out_hw.1, 1..2])
        .squeeze_dims::<3>(&[3]);

    let a00 = affine_col(&affine, 0, 0, n);
    let a01 = affine_col(&affine, 0, 1, n);
    let a02 = affine_col(&affine, 0, 2, n);
    let a10 = affine_col(&affine, 1, 0, n);
    let a11 = affine_col(&affine, 1, 1, n);
    let a12 = affine_col(&affine, 1, 2, n);

    let x_in = a00 * x.clone() + a01 * y.clone() + a02;
    let y_in = a10 * x + a11 * y + a12;

    let out_grid = Tensor::stack::<4>(vec![x_in, y_in], 3);
    image.grid_sample_2d(out_grid, options.to_burn_options())
}

/// Warp an image with a per-sample projective (perspective) transform.
///
/// # Arguments
/// * `image` — `[N, C, H, W]` float tensor.
/// * `matrix` — `[N, 3, 3]` homogeneous transform mapping **normalized output
///   coordinates** `(x_out, y_out, 1)` to **normalized input homogeneous
///   coordinates**, i.e. `x_in = (m00 x + m01 y + m02) / den` and
///   `y_in = (m10 x + m11 y + m12) / den` where
///   `den = m20 x + m21 y + m22`, using the same normalized grid convention as
///   [`warp_affine`]. Both `image` and `matrix` receive gradients.
/// * `out_hw` — output spatial size `(H_out, W_out)`.
/// * `options` — interpolation, padding and `align_corners` convention.
///
/// # Returns
/// `[N, C, H_out, W_out]` warped image.
///
/// # Degenerate transforms
/// The perspective divide `num / den` can produce `NaN` or `±inf` grid
/// coordinates when the denominator `den = m20 x + m21 y + m22` vanishes at
/// some output locations (e.g. a bottom row `[0, 0, 0]` makes `den == 0`
/// everywhere). Such non-finite coordinates are replaced by the large
/// out-of-range fallback value `1_000_000.0` before `grid_sample_2d`, so
/// `NaN`/`inf` never leak into the output or the gradients. With zeros padding the affected
/// outputs are `0`; the output shape is preserved and stays finite. Normal
/// (finite-denominator) transforms are unaffected, as are their gradients.
///
/// # Panics
/// Panics if the image dims `[N, C, H, W]` are not all `> 0`, if `out_hw`
/// has a zero dimension, if `matrix` does not have shape `[N, 3, 3]`, or if
/// its batch dimension differs from the image batch.
pub fn warp_perspective(
    image: Tensor<4>,
    matrix: Tensor<3>,
    out_hw: (usize, usize),
    options: WarpOptions,
) -> Tensor<4> {
    let [n, _c, _h, _w] = image.dims();
    validate_image_and_out(&image, out_hw, "warp_perspective");
    let md = matrix.dims();
    assert!(
        md[0] == n && md[1] == 3 && md[2] == 3,
        "warp_perspective: expected matrix shape [N,3,3] with N={n}, got [{},{},{}]",
        md[0],
        md[1],
        md[2]
    );

    let grid = normalized_base_grid(n, out_hw, options.align_corners, &image.device());
    let x = grid
        .clone()
        .slice([0..n, 0..out_hw.0, 0..out_hw.1, 0..1])
        .squeeze_dims::<3>(&[3]);
    let y = grid
        .clone()
        .slice([0..n, 0..out_hw.0, 0..out_hw.1, 1..2])
        .squeeze_dims::<3>(&[3]);

    let m00 = affine_col(&matrix, 0, 0, n);
    let m01 = affine_col(&matrix, 0, 1, n);
    let m02 = affine_col(&matrix, 0, 2, n);
    let m10 = affine_col(&matrix, 1, 0, n);
    let m11 = affine_col(&matrix, 1, 1, n);
    let m12 = affine_col(&matrix, 1, 2, n);
    let m20 = affine_col(&matrix, 2, 0, n);
    let m21 = affine_col(&matrix, 2, 1, n);
    let m22 = affine_col(&matrix, 2, 2, n);

    let den = m20 * x.clone() + m21 * y.clone() + m22;
    // Divide by 1 instead of 0: hiding the result afterwards would still leave NaN gradients.
    let degenerate = den.clone().abs().lower_elem(1e-8);
    let den = den.mask_fill(degenerate.clone(), 1.0);
    let x_in = (m00 * x.clone() + m01 * y.clone() + m02) / den.clone();
    let y_in = (m10 * x + m11 * y + m12) / den;

    // Replace non-finite coordinates from degenerate denominators (den == 0)
    // with a large finite out-of-range value so NaN/inf never reach grid_sample.
    const FALLBACK_COORD: f32 = 1_000_000.0f32;
    let nonfinite = x_in
        .clone()
        .is_finite()
        .bool_and(y_in.clone().is_finite())
        .bool_not()
        .bool_or(degenerate);
    let x_in = x_in.mask_fill(nonfinite.clone(), FALLBACK_COORD);
    let y_in = y_in.mask_fill(nonfinite, FALLBACK_COORD);

    let out_grid = Tensor::stack::<4>(vec![x_in, y_in], 3);
    image.grid_sample_2d(out_grid, options.to_burn_options())
}

/// Sample an image on an explicit normalized sampling grid (dense flow remap).
///
/// # Arguments
/// * `image` — `[N, C, H, W]` float tensor.
/// * `grid` — `[N, H_out, W_out, 2]` sampling grid in `[-1, 1]` with last
///   dimension `(x, y)` in the `grid_sample_2d` convention (`x = -1` is the
///   left edge, `y = -1` is the top edge). Both `image` and `grid` receive
///   gradients.
/// * `options` — interpolation, padding and `align_corners` convention.
///
/// # Returns
/// `[N, C, H_out, W_out]` remapped image.
///
/// # Panics
/// Panics if the image dims `[N, C, H, W]` are not all `> 0`, if `grid` does
/// not have shape `[N, H_out, W_out, 2]` with `H_out > 0`, `W_out > 0`, or if
/// its batch dimension differs from the image batch.
pub fn remap(image: Tensor<4>, grid: Tensor<4>, options: WarpOptions) -> Tensor<4> {
    let [n, _c, _h, _w] = image.dims();
    assert!(
        n > 0 && _c > 0 && _h > 0 && _w > 0,
        "remap: image dims [N,C,H,W] must all be > 0, got [{n},{_c},{_h},{_w}]"
    );
    let gd = grid.dims();
    assert!(
        gd[0] == n && gd[3] == 2 && gd[1] > 0 && gd[2] > 0,
        "remap: expected grid shape [N, H_out>0, W_out>0, 2] matching image batch N={n}, got [{},{},{},{}]",
        gd[0],
        gd[1],
        gd[2],
        gd[3]
    );
    // Burn 0.22.1 expects x and y next to each other in memory on the GPU, and samples the wrong
    // places when they are not, as in a permuted `[N, 2, H, W]` flow. `cat` lays them out again.
    // Not needed once we use a Burn release with https://github.com/tracel-ai/burn/pull/6606.
    let [x, y] = [0, 1].map(|i| grid.clone().slice_dim(3, i..i + 1));
    let grid = Tensor::cat(vec![x, y], 3);
    image.grid_sample_2d(grid, options.to_burn_options())
}
