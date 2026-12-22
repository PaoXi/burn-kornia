//! Differentiable structural similarity (SSIM) loss.

use burn::tensor::module::conv2d;
use burn::tensor::ops::ConvOptions;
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

/// Build a normalized 2D Gaussian depthwise kernel of shape `[C, 1, k, k]` on `device`.
///
/// 1D weights `w_i = exp(-((i - (k-1)/2)^2) / (2 sigma^2))` are normalized to sum 1;
/// the 2D kernel is their outer product (which sums to 1) and is replicated for every
/// channel so it can be used with a depthwise convolution (`groups = C`).
pub(crate) fn gaussian_kernel(
    channels: usize,
    window_size: usize,
    sigma: f32,
    device: &burn::tensor::Device,
) -> Tensor<4> {
    let k = window_size;
    let center = (k as f32 - 1.0) / 2.0;
    let mut w1 = Vec::with_capacity(k);
    let mut sum = 0.0f64;
    for i in 0..k {
        let d = i as f32 - center;
        let v = (-(d * d) / (2.0 * sigma * sigma)).exp();
        w1.push(v);
        sum += v as f64;
    }
    for v in w1.iter_mut() {
        *v = (*v as f64 / sum) as f32;
    }
    let mut kernel = vec![0.0f32; k * k];
    for y in 0..k {
        for x in 0..k {
            kernel[y * k + x] = w1[y] * w1[x];
        }
    }
    let mut data = Vec::with_capacity(channels * k * k);
    for _ in 0..channels {
        data.extend_from_slice(&kernel);
    }
    Tensor::<4>::from_data(TensorData::new(data, [channels, 1, k, k]), device)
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

/// Apply the depthwise Gaussian filter with reflect padding and stride 1.
///
/// Preserves the `[N, C, H, W]` shape of `x`.
pub(crate) fn gaussian_filter(
    x: Tensor<4>,
    kernel: &Tensor<4>,
    pad: usize,
    groups: usize,
) -> Tensor<4> {
    let padded = reflect_pad(reflect_pad(x, 2, pad), 3, pad);
    conv2d(
        padded,
        kernel.clone(),
        None,
        ConvOptions::new([1, 1], [0, 0], [1, 1], groups),
    )
}

/// Compute the per-pixel SSIM map given a prebuilt depthwise Gaussian kernel and pad.
pub(crate) fn ssim_map_with_kernel(
    pred: Tensor<4>,
    target: Tensor<4>,
    kernel: &Tensor<4>,
    pad: usize,
    groups: usize,
) -> Tensor<4> {
    let mu_x = gaussian_filter(pred.clone(), kernel, pad, groups);
    let mu_y = gaussian_filter(target.clone(), kernel, pad, groups);
    let mu_x2 = gaussian_filter(pred.clone() * pred.clone(), kernel, pad, groups);
    let mu_y2 = gaussian_filter(target.clone() * target.clone(), kernel, pad, groups);
    let mu_xy = gaussian_filter(pred * target, kernel, pad, groups);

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
    let dims = pred.dims();
    let channels = dims[1];
    let device = pred.device();
    let kernel = gaussian_kernel(channels, window_size, sigma, &device);
    ssim_map_with_kernel(pred, target, &kernel, window_size / 2, channels)
}
