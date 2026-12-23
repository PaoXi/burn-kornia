//! Label-aware helpers synchronized with [`crate::random_affine`] and
//! [`crate::random_resized_crop`].

use crate::augmentation::random_affine::{half_extent, matrix_batch};
use crate::ops::warp_affine;
use crate::types::{Interpolation, PaddingMode, WarpOptions};
use burn::tensor::Tensor;

/// Parameters of an augmentation that moves the image by an affine map, so that labels can
/// follow it.
///
/// [`RandomAffineParams`](crate::RandomAffineParams) and
/// [`RandomResizedCropParams`](crate::RandomResizedCropParams) implement it. Implement it for your
/// own type to use [`transform_bboxes`], [`transform_keypoints`] and [`transform_mask`] with
/// images that you warped with [`warp_affine`](crate::warp_affine).
pub trait AffineParams {
    /// Affine matrix mapping normalized output coordinates to normalized input coordinates, in
    /// row-major form `[[a00, a01, a02], [a10, a11, a12]]`.
    fn matrix(&self) -> [[f32; 3]; 2];

    /// `align_corners` convention that the matrix was built for.
    fn align_corners(&self) -> bool;

    /// Inverse affine matrix mapping normalized input coordinates to normalized output
    /// coordinates.
    ///
    /// For `M = [[a00, a01, a02], [a10, a11, a12]]` with `det = a00*a11 - a01*a10`,
    /// the inverse linear part is `(1/det) * [[a11, -a01], [-a10, a00]]` and the inverse
    /// translation is `-L_inv * [a02, a12]`.
    ///
    /// # Panics
    /// Panics if the linear part is singular (`|det| < 1e-12`).
    fn inverse(&self) -> [[f32; 3]; 2] {
        let [[a00, a01, a02], [a10, a11, a12]] = self.matrix();
        let det = a00 * a11 - a01 * a10;
        assert!(
            det.abs() >= 1e-12,
            "AffineParams::inverse: singular affine matrix (det={det})"
        );
        let inv_det = 1.0 / det;
        let i00 = a11 * inv_det;
        let i01 = -a01 * inv_det;
        let i10 = -a10 * inv_det;
        let i11 = a00 * inv_det;
        let i02 = -(i00 * a02 + i01 * a12);
        let i12 = -(i10 * a02 + i11 * a12);
        [[i00, i01, i02], [i10, i11, i12]]
    }
}

/// Axis-aligned bounding box in continuous pixel coordinates (`[0,W] x [0,H]`).
///
/// The pixel in column `i` and row `j` has its center at `(i + 0.5, j + 0.5)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BBox {
    /// Left edge in pixels.
    pub x_min: f32,
    /// Top edge in pixels.
    pub y_min: f32,
    /// Right edge in pixels.
    pub x_max: f32,
    /// Bottom edge in pixels.
    pub y_max: f32,
}

/// Validate that both dimensions of a spatial size are non-zero.
fn validate_hw(hw: (usize, usize), func: &str, name: &str) {
    let (h, w) = hw;
    assert!(
        h > 0 && w > 0,
        "{func}: {name} dimensions must both be > 0, got ({h},{w})"
    );
}

/// Map one input pixel point `(px, py)` to output pixel coordinates.
///
/// The point is normalized around the image center using the `align_corners` convention of
/// `params`, transformed by `inv` (that is, `params.inverse()`), and converted back.
fn map_point(
    p: [f32; 2],
    inv: &[[f32; 3]; 2],
    align_corners: bool,
    in_hw: (usize, usize),
    out_hw: (usize, usize),
) -> [f32; 2] {
    let normalize =
        |v: f32, size: usize| (v - size as f32 / 2.0) / half_extent(size, align_corners);
    let to_pixels = |v: f32, size: usize| v * half_extent(size, align_corners) + size as f32 / 2.0;
    let nx_in = normalize(p[0], in_hw.1);
    let ny_in = normalize(p[1], in_hw.0);
    let nx_out = inv[0][0] * nx_in + inv[0][1] * ny_in + inv[0][2];
    let ny_out = inv[1][0] * nx_in + inv[1][1] * ny_in + inv[1][2];
    [to_pixels(nx_out, out_hw.1), to_pixels(ny_out, out_hw.0)]
}

/// Transform the bounding boxes of one image from input-image pixel coordinates to
/// output-image pixel coordinates using the inverse of the affine augmentation, then clamp to
/// output bounds.
///
/// Each box is transformed by mapping its four corners through
/// [`AffineParams::inverse`] (pixel centers are at `i + 0.5`), taking the axis-aligned
/// min/max, and clamping to `[0, out_w] x [0, out_h]`. A box that falls entirely outside can
/// collapse to zero area. Output order and length match the input.
///
/// # Panics
/// Panics if any input/output dimension is zero, if a box has non-finite coordinates, or
/// if `x_min > x_max` or `y_min > y_max`.
pub fn transform_bboxes(
    bboxes: &[BBox],
    params: &impl AffineParams,
    in_hw: (usize, usize),
    out_hw: (usize, usize),
) -> Vec<BBox> {
    validate_hw(in_hw, "transform_bboxes", "in_hw");
    validate_hw(out_hw, "transform_bboxes", "out_hw");
    let inv = params.inverse();
    let out_w = out_hw.1 as f32;
    let out_h = out_hw.0 as f32;

    bboxes
        .iter()
        .map(|b| {
            assert!(
                b.x_min.is_finite()
                    && b.y_min.is_finite()
                    && b.x_max.is_finite()
                    && b.y_max.is_finite(),
                "transform_bboxes: bbox coordinates must be finite, got {b:?}"
            );
            assert!(
                b.x_min <= b.x_max && b.y_min <= b.y_max,
                "transform_bboxes: bbox requires x_min <= x_max and y_min <= y_max, got {b:?}"
            );
            let corners = [
                [b.x_min, b.y_min],
                [b.x_max, b.y_min],
                [b.x_max, b.y_max],
                [b.x_min, b.y_max],
            ];
            let mut x_lo = f32::INFINITY;
            let mut y_lo = f32::INFINITY;
            let mut x_hi = f32::NEG_INFINITY;
            let mut y_hi = f32::NEG_INFINITY;
            for corner in corners {
                let q = map_point(corner, &inv, params.align_corners(), in_hw, out_hw);
                x_lo = x_lo.min(q[0]);
                y_lo = y_lo.min(q[1]);
                x_hi = x_hi.max(q[0]);
                y_hi = y_hi.max(q[1]);
            }
            BBox {
                x_min: x_lo.clamp(0.0, out_w),
                y_min: y_lo.clamp(0.0, out_h),
                x_max: x_hi.clamp(0.0, out_w),
                y_max: y_hi.clamp(0.0, out_h),
            }
        })
        .collect()
}

/// Transform the keypoints of one image (pixel coordinates, `[[x, y], ...]`) from input to
/// output image coordinates using the inverse affine augmentation (not clamped).
///
/// Pixel centers are at `i + 0.5`. Points are normalized, transformed by
/// [`AffineParams::inverse`], and mapped back to output pixels. Output points may
/// fall outside the output image. Order and length match the input.
///
/// # Panics
/// Panics if any input/output dimension is zero or a point has non-finite coordinates.
pub fn transform_keypoints(
    points: &[[f32; 2]],
    params: &impl AffineParams,
    in_hw: (usize, usize),
    out_hw: (usize, usize),
) -> Vec<[f32; 2]> {
    validate_hw(in_hw, "transform_keypoints", "in_hw");
    validate_hw(out_hw, "transform_keypoints", "out_hw");
    let inv = params.inverse();
    points
        .iter()
        .map(|p| {
            assert!(
                p[0].is_finite() && p[1].is_finite(),
                "transform_keypoints: point coordinates must be finite, got {p:?}"
            );
            map_point(*p, &inv, params.align_corners(), in_hw, out_hw)
        })
        .collect()
}

/// Warp a batch of label masks with nearest-neighbor interpolation, using the parameters
/// that [`crate::random_affine`] or [`crate::random_resized_crop`] returned for each image.
///
/// Mask `i` is warped with `params[i]` and the supplied padding mode. The output has shape
/// `[N, C, out_h, out_w]`.
/// Burn autodiff only supports bilinear grid sampling, so call this on a plain
/// (non-autodiff) Flex device for label masks.
///
/// # Panics
/// Panics if any mask dimension is zero, if `out_hw` has a zero dimension, if `params` does
/// not have one entry per mask, or if the entries mix `align_corners` conventions.
pub fn transform_mask(
    mask: Tensor<4>,
    params: &[impl AffineParams],
    out_hw: (usize, usize),
    padding: PaddingMode,
) -> Tensor<4> {
    let [n, c, h, w] = mask.dims();
    assert!(
        n > 0 && c > 0 && h > 0 && w > 0,
        "transform_mask: mask dims [N,C,H,W] must all be > 0, got [{n},{c},{h},{w}]"
    );
    validate_hw(out_hw, "transform_mask", "out_hw");
    let device = mask.device();
    assert!(
        params.len() == n,
        "transform_mask: expected one set of parameters per mask ({n}), got {}",
        params.len()
    );
    let align_corners = params[0].align_corners();
    assert!(
        params.iter().all(|p| p.align_corners() == align_corners),
        "transform_mask: params must share one align_corners convention"
    );
    let affine = matrix_batch(params, &device);
    let options = WarpOptions {
        interpolation: Interpolation::Nearest,
        padding,
        align_corners,
    };
    warp_affine(mask, affine, out_hw, options)
}
