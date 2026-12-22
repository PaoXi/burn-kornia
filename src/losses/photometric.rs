//! Combined photometric loss for self-supervised / warped-frame training.

use burn::tensor::Tensor;

/// Configuration for [`photometric_loss`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PhotometricLossConfig {
    /// Weight of the SSIM loss term; the Charbonnier term gets `1 - alpha`.
    /// Must be in `[0, 1]`.
    pub alpha: f32,
    /// Odd Gaussian window size passed to SSIM.
    pub window_size: usize,
    /// Gaussian sigma passed to SSIM.
    pub sigma: f32,
    /// Smoothness constant passed to the Charbonnier penalty.
    pub eps: f32,
}

impl Default for PhotometricLossConfig {
    fn default() -> Self {
        Self {
            alpha: 0.5,
            window_size: 11,
            sigma: 1.5,
            eps: 1e-3,
        }
    }
}

/// Combined photometric loss: `alpha * ssim_loss + (1 - alpha) * charbonnier`.
///
/// Uses [`super::ssim::ssim`] (SSIM dissimilarity `1 - mean SSIM`) and
/// [`crate::losses::charbonnier`]. Differentiable with respect to both inputs
/// (no detach is performed); gradients flow to `pred` and `target`.
///
/// # Arguments
/// * `pred` — `[N, C, H, W]` prediction tensor.
/// * `target` — `[N, C, H, W]` target tensor (same shape as `pred`).
/// * `config` — [`PhotometricLossConfig`] with `alpha`, `window_size`,
///   `sigma`, and `eps`.
///
/// # Returns
/// Scalar `[1]` combined photometric loss.
///
/// # Panics
/// Panics if `pred` and `target` shapes differ or any dimension is zero,
/// if `config.alpha` is outside `[0, 1]` or non-finite, or if the SSIM
/// (`window_size` positive/odd, `sigma` positive/finite) or Charbonnier
/// (`eps` positive/finite) preconditions fail.
pub fn photometric_loss(
    pred: Tensor<4>,
    target: Tensor<4>,
    config: PhotometricLossConfig,
) -> Tensor<1> {
    let pred_dims = pred.dims();
    let target_dims = target.dims();
    assert_eq!(
        pred_dims, target_dims,
        "photometric_loss: shape mismatch: pred shape {:?} != target shape {:?}",
        pred_dims, target_dims
    );
    assert!(
        pred_dims.iter().all(|&d| d > 0),
        "photometric_loss: tensors must be non-empty (all dims > 0), got shape {:?}",
        pred_dims
    );
    assert!(
        config.alpha.is_finite() && (0.0..=1.0).contains(&config.alpha),
        "photometric_loss: alpha must be finite and in [0, 1], got {}",
        config.alpha
    );

    let ssim_term = super::ssim::ssim(
        pred.clone(),
        target.clone(),
        config.window_size,
        config.sigma,
    );
    let charbonnier_term = super::pixel::charbonnier(pred, target, config.eps);

    ssim_term
        .mul_scalar(config.alpha)
        .add(charbonnier_term.mul_scalar(1.0 - config.alpha))
}
