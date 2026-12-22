//! Differentiable pixel-wise losses: PSNR and Charbonnier.

use burn::tensor::Tensor;

/// Peak signal-to-noise ratio in decibels.
///
/// Computes `20 * log10(max_val) - 10 * log10(mse)` where `mse` is the mean
/// squared error over all elements of `pred - target` (equivalently
/// `10 * log10(max_val^2 / mse)`, evaluated without squaring `max_val`).
/// The MSE is floored at `1e-12` before the logarithm so identical inputs
/// (`mse == 0`) yield a finite value (~`120 dB` for `max_val = 1.0`)
/// instead of `+inf`/`NaN`; for typical losses (`mse >> 1e-12`) the floor
/// does not change the result. The result is differentiable with respect to
/// both inputs (no detach is performed); gradients are finite (zero when the
/// MSE floor is active).
///
/// # Arguments
/// * `pred` — prediction tensor of shape `[N, C, H, W]`.
/// * `target` — target tensor (same shape as `pred`).
/// * `max_val` — maximum representable value of the data range (e.g. `1.0`).
///   Must be finite and strictly positive.
///
/// # Returns
/// Scalar `[1]` PSNR value (higher is better; this is a metric, not a
/// negated loss).
///
/// # Panics
/// Panics if `pred.dims() != target.dims()`, if any dimension is zero
/// (empty tensor), or if `max_val <= 0` or `max_val` is not finite.
pub fn psnr(pred: Tensor<4>, target: Tensor<4>, max_val: f32) -> Tensor<1> {
    let pred_dims = pred.dims();
    let target_dims = target.dims();
    assert_eq!(
        pred_dims, target_dims,
        "psnr: shape mismatch: pred shape {:?} != target shape {:?}",
        pred_dims, target_dims
    );
    assert!(
        pred_dims.iter().all(|&d| d > 0),
        "psnr: tensors must be non-empty (all dims > 0), got shape {:?}",
        pred_dims
    );
    assert!(
        max_val > 0.0 && max_val.is_finite(),
        "psnr: max_val must be finite and > 0, got {}",
        max_val
    );

    let diff = pred - target;
    let mse = (diff.clone() * diff).mean();
    // Floor MSE so identical inputs do not produce log(0) = -inf.
    let mse_safe = mse.clamp_min(1e-12f32);
    // 20 * log10(max_val) is computed on the host (log10 avoids squaring max_val in f32,
    // which would overflow for large max_val).
    let peak_db = 20.0f32 * max_val.log10();
    mse_safe
        .log()
        .div_scalar(std::f32::consts::LN_10)
        .mul_scalar(-10.0)
        .add_scalar(peak_db)
}

/// Charbonnier penalty (smooth L1).
///
/// Computes `mean(sqrt((pred - target)^2 + eps^2))` over all elements. The
/// result is differentiable with respect to both inputs (no detach is
/// performed).
///
/// # Arguments
/// * `pred` — prediction tensor of shape `[N, C, H, W]`.
/// * `target` — target tensor (same shape as `pred`).
/// * `eps` — positive smoothness constant (e.g. `1e-3`). Must be finite and
///   strictly positive.
///
/// # Returns
/// Scalar `[1]` mean Charbonnier loss.
///
/// # Panics
/// Panics if `pred.dims() != target.dims()`, if any dimension is zero
/// (empty tensor), or if `eps <= 0` or `eps` is not finite.
pub fn charbonnier(pred: Tensor<4>, target: Tensor<4>, eps: f32) -> Tensor<1> {
    let pred_dims = pred.dims();
    let target_dims = target.dims();
    assert_eq!(
        pred_dims, target_dims,
        "charbonnier: shape mismatch: pred shape {:?} != target shape {:?}",
        pred_dims, target_dims
    );
    assert!(
        pred_dims.iter().all(|&d| d > 0),
        "charbonnier: tensors must be non-empty (all dims > 0), got shape {:?}",
        pred_dims
    );
    assert!(
        eps > 0.0 && eps.is_finite(),
        "charbonnier: eps must be finite and > 0, got {}",
        eps
    );

    let diff = pred - target;
    let sq = diff.clone() * diff;
    (sq + eps * eps).sqrt().mean()
}
