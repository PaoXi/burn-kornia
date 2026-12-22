//! Differentiable color conversions.

use burn::tensor::Tensor;

/// Convert an RGB image to grayscale with ITU-R BT.601 luma weights
/// (`0.299 R + 0.587 G + 0.114 B`).
///
/// The conversion is a pure tensor linear combination (no host reads), so
/// gradients flow back to every input channel with weights `0.299`, `0.587`
/// and `0.114` respectively.
///
/// # Arguments
/// * `image` — `[N, 3, H, W]` RGB float tensor.
///
/// # Returns
/// `[N, 1, H, W]` grayscale image; gradients flow to `image`.
///
/// # Panics
/// Panics if the tensor rank-4 shape does not have three channels, i.e. if
/// `C != 3` (message includes `rgb_to_gray`, the expected channel count and
/// the actual shape).
pub fn rgb_to_gray(image: Tensor<4>) -> Tensor<4> {
    let dims = image.dims();
    assert!(
        dims[1] == 3,
        "rgb_to_gray: expected channel dim C == 3 for shape [N, 3, H, W], got shape {dims:?}"
    );
    let r = image.clone().slice_dim(1, 0..1);
    let g = image.clone().slice_dim(1, 1..2);
    let b = image.slice_dim(1, 2..3);
    r.mul_scalar(0.299) + g.mul_scalar(0.587) + b.mul_scalar(0.114)
}
