//! Label-aware helpers synchronized with [`crate::augmentation::random_affine::random_affine`].

use crate::augmentation::random_affine::{repeated_affine_tensor, RandomAffineParams};
use crate::ops::warp_affine;
use crate::types::{Interpolation, PaddingMode, WarpOptions};
use burn::tensor::Tensor;

/// Axis-aligned bounding box in continuous pixel coordinates (`[0,W] x [0,H]`).
///
/// Pixel `(i, j)` has its center at `(i + 0.5, j + 0.5)` under the default half-pixel
/// (`align_corners = false`) warp convention.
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
/// Input pixel coordinates are converted to normalized coordinates
/// `nx_in = 2*px/W_in - 1`, `ny_in = 2*py/H_in - 1`, transformed by `params.inverse()`,
/// and converted back to output pixels `ox = (nx_out + 1)*W_out/2`,
/// `oy = (ny_out + 1)*H_out/2`.
fn map_point(
    p: [f32; 2],
    inv: &[[f32; 3]; 2],
    in_hw: (usize, usize),
    out_hw: (usize, usize),
) -> [f32; 2] {
    let (in_h, in_w) = (in_hw.0 as f32, in_hw.1 as f32);
    let (out_h, out_w) = (out_hw.0 as f32, out_hw.1 as f32);
    let nx_in = 2.0 * p[0] / in_w - 1.0;
    let ny_in = 2.0 * p[1] / in_h - 1.0;
    let nx_out = inv[0][0] * nx_in + inv[0][1] * ny_in + inv[0][2];
    let ny_out = inv[1][0] * nx_in + inv[1][1] * ny_in + inv[1][2];
    [(nx_out + 1.0) * out_w / 2.0, (ny_out + 1.0) * out_h / 2.0]
}

/// Transform bounding boxes from input-image pixel coordinates to output-image pixel
/// coordinates using the inverse of the affine augmentation, then clamp to output bounds.
///
/// Each box is transformed by mapping its four corners through
/// [`RandomAffineParams::inverse`] (using the half-pixel coordinate convention, pixel
/// centers at `i + 0.5`), taking the axis-aligned min/max, and clamping to
/// `[0, out_w] x [0, out_h]`. A box that falls entirely outside can collapse to zero area.
/// Output order and length match the input.
///
/// # Panics
/// Panics if any input/output dimension is zero, if a box has non-finite coordinates, or
/// if `x_min > x_max` or `y_min > y_max`.
pub fn transform_bboxes(
    bboxes: &[BBox],
    params: &RandomAffineParams,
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
                let q = map_point(corner, &inv, in_hw, out_hw);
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

/// Transform keypoints (pixel coordinates, `[[x, y], ...]`) from input to output image
/// coordinates using the inverse affine augmentation (not clamped).
///
/// Points are mapped with the half-pixel coordinate convention: continuous pixel
/// coordinates are normalized (`2*p/size - 1`), transformed by
/// [`RandomAffineParams::inverse`], and mapped back to output pixels. Output points may
/// fall outside the output image. Order and length match the input.
///
/// # Panics
/// Panics if any input/output dimension is zero or a point has non-finite coordinates.
pub fn transform_keypoints(
    points: &[[f32; 2]],
    params: &RandomAffineParams,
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
            map_point(*p, &inv, in_hw, out_hw)
        })
        .collect()
}

/// Warp a label mask with nearest-neighbor interpolation using the same affine transform
/// as [`crate::augmentation::random_affine::random_affine`].
///
/// Uses `align_corners = false` and the supplied padding mode. The affine matrix
/// `params.matrix` is repeated for every batch element and applied through
/// [`crate::ops::warp_affine`], so the output has shape `[N, C, out_h, out_w]`.
/// Burn autodiff only supports bilinear grid sampling, so call this on a plain
/// (non-autodiff) Flex device for label masks.
///
/// # Panics
/// Panics if any mask dimension is zero or if `out_hw` has a zero dimension.
pub fn transform_mask(
    mask: Tensor<4>,
    params: &RandomAffineParams,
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
    let affine = repeated_affine_tensor(params.matrix, n, &device);
    let options = WarpOptions {
        interpolation: Interpolation::Nearest,
        padding,
        align_corners: false,
    };
    warp_affine(mask, affine, out_hw, options)
}
