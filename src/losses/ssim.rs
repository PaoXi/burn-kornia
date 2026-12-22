//! Differentiable structural similarity (SSIM) loss.

use crate::ops::filters::GaussianFilter;
use burn::tensor::{Int, Tensor, TensorData};

/// Unit-range SSIM stabilization constant `C1 = 0.01^2`.
pub(crate) const C1: f32 = 0.0001;
/// Unit-range SSIM stabilization constant `C2 = 0.03^2`.
pub(crate) const C2: f32 = 0.0009;

/// Validate inputs shared by SSIM / MS-SSIM.
///
/// `name` is the public function name used in panic messages.
pub(crate) fn validate_ssim_inputs(
    name: &str,
    pred: &Tensor<4>,
    target: &Tensor<4>,
    window_size: usize,
    sigma: f32,
) {
    let pd = pred.dims();
    let td = target.dims();
    assert!(
        pd == td,
        "{name}: pred and target must have the same shape, got pred {:?} vs target {:?}",
        pd,
        td
    );
    assert!(
        pd.iter().all(|&d| d > 0),
        "{name}: all tensor dimensions must be > 0, got {:?}",
        pd
    );
    assert!(
        window_size > 0 && window_size % 2 == 1,
        "{name}: window_size must be positive and odd, got {window_size}"
    );
    assert!(
        sigma > 0.0 && sigma.is_finite(),
        "{name}: sigma must be positive and finite, got {sigma}"
    );
}

/// Extend dimension `dim` by `pad` on both sides, mirroring around the edge pixels.
///
/// Unlike `PadMode::Reflect`, this accepts any `pad`, including `pad >= size`, which
/// MS-SSIM needs at its coarsest scales.
fn reflect_pad(x: Tensor<4>, dim: usize, pad: usize) -> Tensor<4> {
    let size = x.dims()[dim] as i64;
    let pad = pad as i64;
    let period = (2 * (size - 1)).max(1);
    let indices: Vec<i64> = (-pad..size + pad)
        .map(|i| {
            let i = i.rem_euclid(period);
            i.min(period - i).min(size - 1)
        })
        .collect();
    let len = indices.len();
    let indices = Tensor::<1, Int>::from_data(TensorData::new(indices, [len]), &x.device());
    x.select(dim, indices)
}

/// Gaussian-weighted local mean with reflect padding, which keeps the shape of `x`.
pub(crate) fn local_mean(x: Tensor<4>, filter: &GaussianFilter, pad: usize) -> Tensor<4> {
    filter.apply(reflect_pad(reflect_pad(x, 2, pad), 3, pad))
}

/// Compute the per-pixel SSIM map given a prebuilt Gaussian filter and its padding.
fn ssim_map_with_filter(
    pred: Tensor<4>,
    target: Tensor<4>,
    filter: &GaussianFilter,
    pad: usize,
) -> Tensor<4> {
    let mu_x = local_mean(pred.clone(), filter, pad);
    let mu_y = local_mean(target.clone(), filter, pad);
    let mu_x2 = local_mean(pred.clone() * pred.clone(), filter, pad);
    let mu_y2 = local_mean(target.clone() * target.clone(), filter, pad);
    let mu_xy = local_mean(pred * target, filter, pad);

    let mu_x_sq = mu_x.clone() * mu_x.clone();
    let mu_y_sq = mu_y.clone() * mu_y.clone();
    let mu_xy_prod = mu_x.clone() * mu_y.clone();

    let sigma_x2 = mu_x2 - mu_x_sq.clone();
    let sigma_y2 = mu_y2 - mu_y_sq.clone();
    let sigma_xy = mu_xy - mu_xy_prod.clone();

    let numerator = (mu_xy_prod * 2.0 + C1) * (sigma_xy * 2.0 + C2);
    let denominator = (mu_x_sq + mu_y_sq + C1) * (sigma_x2 + sigma_y2 + C2);
    numerator / denominator
}

/// Mean SSIM structural dissimilarity loss: `1 - mean(ssim_map)`.
///
/// The SSIM map is computed per channel with a normalized 2D Gaussian window
/// of size `window_size x window_size` (`sigma`), using **reflect padding**
/// (`window_size / 2` on each side, as in Kornia) and biased (non-Bessel-corrected)
/// statistics:
/// `mu_x = W * x`, `sigma_x2 = W * x^2 - mu_x^2`,
/// `sigma_xy = W * (x y) - mu_x * mu_y`,
/// `C1 = 0.01^2`, `C2 = 0.03^2` (unit data range `max_val = 1`),
/// `SSIM = ((2 mu_x mu_y + C1)(2 sigma_xy + C2)) / ((mu_x^2 + mu_y^2 + C1)(sigma_x2 +
/// sigma_y2 + C2))`.
///
/// # Arguments
/// * `pred` — `[N, C, H, W]` prediction tensor.
/// * `target` — `[N, C, H, W]` target tensor (same shape as `pred`).
/// * `window_size` — odd positive Gaussian window size.
/// * `sigma` — positive Gaussian standard deviation.
///
/// # Returns
/// Scalar `[1]` SSIM loss (`1 - mean SSIM`); gradients flow to both inputs.
///
/// # Panics
/// Panics if shapes differ, any dimension is zero, `window_size` is zero/even,
/// or `sigma <= 0` / non-finite.
pub fn ssim(pred: Tensor<4>, target: Tensor<4>, window_size: usize, sigma: f32) -> Tensor<1> {
    validate_ssim_inputs("ssim", &pred, &target, window_size, sigma);
    let map = ssim_map(pred, target, window_size, sigma);
    map.mean().neg().add_scalar(1.0)
}

/// Per-pixel, per-channel SSIM map with values in approximately `[-1, 1]`.
///
/// Uses the same Gaussian window and reflect-padding convention as [`ssim`],
/// with unit data range constants `C1 = 0.01^2`, `C2 = 0.03^2`.
///
/// # Arguments
/// * `pred` — `[N, C, H, W]` prediction tensor.
/// * `target` — `[N, C, H, W]` target tensor (same shape as `pred`).
/// * `window_size` — odd positive Gaussian window size.
/// * `sigma` — positive Gaussian standard deviation.
///
/// # Returns
/// `[N, C, H, W]` SSIM map.
///
/// # Panics
/// Panics if shapes differ, any dimension is zero, `window_size` is zero/even,
/// or `sigma <= 0` / non-finite.
pub fn ssim_map(pred: Tensor<4>, target: Tensor<4>, window_size: usize, sigma: f32) -> Tensor<4> {
    validate_ssim_inputs("ssim_map", &pred, &target, window_size, sigma);
    let window = (window_size, window_size);
    let filter = GaussianFilter::new(window, (sigma, sigma), pred.dims()[1], &pred.device());
    ssim_map_with_filter(pred, target, &filter, window_size / 2)
}
