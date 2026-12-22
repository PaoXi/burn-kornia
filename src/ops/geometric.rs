//! Differentiable crop, flip and 90-degree rotation operations.

use crate::types::FlipAxis;
use burn::tensor::Tensor;

/// Crop a spatial window from an image.
///
/// Implemented with differentiable slicing (`narrow` on dimensions 2 and 3),
/// so gradients flow back to the cropped region of `image` and are zero
/// elsewhere.
///
/// # Arguments
/// * `image` — `[N, C, H, W]` float tensor.
/// * `top` — top row offset.
/// * `left` — left column offset.
/// * `height` — crop height.
/// * `width` — crop width.
///
/// # Returns
/// `[N, C, height, width]` crop; gradients flow to `image`.
///
/// # Panics
/// Panics if `image` has any zero dimension (`N`, `C`, `H` or `W`), if
/// `height == 0` or `width == 0`, or if the window exceeds the image
/// (`top + height > H` or `left + width > W`). Panic messages include the
/// function name and the offending geometry.
pub fn crop(image: Tensor<4>, top: usize, left: usize, height: usize, width: usize) -> Tensor<4> {
    let dims = image.dims();
    let [n, c, h, w] = dims;
    assert!(
        n > 0 && c > 0 && h > 0 && w > 0,
        "crop: image dims [N, C, H, W] must all be > 0, got {dims:?}"
    );
    assert!(
        height > 0 && width > 0,
        "crop: crop size must be > 0, got height={height}, width={width}"
    );
    assert!(
        top + height <= h && left + width <= w,
        "crop: window top={top}, left={left}, height={height}, width={width} \
         exceeds image spatial size H={h}, W={w}"
    );

    image.narrow(2, top, height).narrow(3, left, width)
}

/// Flip an image along the selected axis/axes.
///
/// Uses Burn's `Tensor::flip` with axes `[3]` for [`FlipAxis::Horizontal`],
/// `[2]` for [`FlipAxis::Vertical`], and `[2, 3]` for [`FlipAxis::Both`].
/// Gradients flow to `image`.
///
/// # Arguments
/// * `image` — `[N, C, H, W]` float tensor.
/// * `axis` — horizontal (width), vertical (height), or both.
///
/// # Returns
/// `[N, C, H, W]` flipped image; gradients flow to `image`.
///
/// # Panics
/// Panics if `image` has any zero dimension (`N`, `C`, `H` or `W`). Panic
/// messages include the function name and the offending dimensions.
pub fn flip(image: Tensor<4>, axis: FlipAxis) -> Tensor<4> {
    let dims = image.dims();
    let [n, c, h, w] = dims;
    assert!(
        n > 0 && c > 0 && h > 0 && w > 0,
        "flip: image dims [N, C, H, W] must all be > 0, got {dims:?}"
    );

    match axis {
        FlipAxis::Horizontal => image.flip([3]),
        FlipAxis::Vertical => image.flip([2]),
        FlipAxis::Both => image.flip([2, 3]),
    }
}

/// Rotate an image counter-clockwise by `k * 90` degrees.
///
/// `k` is normalized modulo 4 (negative values rotate clockwise; e.g. `k = -1`
/// and `k = 3` are equivalent). For odd `k` the output has shape
/// `[N, C, W, H]`; for even `k` it keeps `[N, C, H, W]`.
///
/// Exact element mapping for input `[N, C, H, W]` with value `x[i, j]`
/// (`i` = row/height, `j` = column/width), per batch/channel:
/// * `k = 0`: identity, `out[i, j] = x[i, j]`.
/// * `k = 1` (90° CCW): `out[j, i] = x[i, W - 1 - j]`, i.e. output shape
///   `[W, H]` with `out[y', x'] = x[x', W - 1 - y']`. Example:
///   `[[1, 2], [3, 4]] -> [[2, 4], [1, 3]]`.
/// * `k = 2` (180°): `out[i, j] = x[H - 1 - i, W - 1 - j]` (flip both axes).
/// * `k = 3` (270° CCW / 90° CW): `out[j, i] = x[H - 1 - i, j]`, i.e. output
///   shape `[W, H]` with `out[y', x'] = x[H - 1 - x', y']`.
///
/// Implemented with `swap_dims(2, 3)` (transpose H/W) and `flip`
/// (k=1: swap then flip dim 2; k=2: flip dims `[2, 3]`; k=3: swap then flip
/// dim 3), with no host data roundtrip. Gradients flow to `image`.
///
/// # Arguments
/// * `image` — `[N, C, H, W]` float tensor.
/// * `k` — number of counter-clockwise quarter turns.
///
/// # Returns
/// `[N, C, H, W]` rotated image for even `k`, `[N, C, W, H]` for odd `k`;
/// gradients flow to `image`.
///
/// # Panics
/// Panics if `image` has any zero dimension (`N`, `C`, `H` or `W`). Panic
/// messages include the function name and the offending dimensions.
pub fn rot90(image: Tensor<4>, k: i32) -> Tensor<4> {
    let dims = image.dims();
    let [n, c, h, w] = dims;
    assert!(
        n > 0 && c > 0 && h > 0 && w > 0,
        "rot90: image dims [N, C, H, W] must all be > 0, got {dims:?}"
    );

    match k.rem_euclid(4) {
        0 => image,
        1 => image.swap_dims(2, 3).flip([2]),
        2 => image.flip([2, 3]),
        _ => image.swap_dims(2, 3).flip([3]),
    }
}
