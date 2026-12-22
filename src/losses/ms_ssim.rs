//! Differentiable multi-scale SSIM (MS-SSIM) loss.

use burn::tensor::module::avg_pool2d;
use burn::tensor::ops::AvgPoolOptions;
use burn::tensor::Tensor;

use super::ssim::{gaussian_filter, gaussian_kernel, validate_ssim_inputs, C1, C2};

/// Standard 5-scale MS-SSIM weights.
const MS_SSIM_WEIGHTS: [f32; 5] = [0.0448, 0.2856, 0.3001, 0.2363, 0.1333];

/// Minimum value applied to each scalar base before the fractional power.
///
/// Anti-correlated or signed inputs can make the mean `cs` (or the last-scale
/// luminance-times-cs product) zero or negative; raising a negative base to a
/// fractional weight yields `NaN`, and `0^w` has an infinite derivative.
/// Clamping each base to `1e-6` keeps the loss and its gradients finite.
const POW_FLOOR: f32 = 1e-6;

/// Multi-scale SSIM structural dissimilarity loss: `1 - MS-SSIM`.
///
/// Uses 5 scales with standard MS-SSIM weights
/// `[0.0448, 0.2856, 0.3001, 0.2363, 0.1333]`. Each scale uses a normalized
/// Gaussian window (`window_size`, `sigma`) with reflect padding, unit data range
/// constants `C1 = 0.01^2`, `C2 = 0.03^2`, and biased statistics as in
/// [`super::ssim::ssim`]. At scale 0, the per-pixel contrast-structure term
/// `cs = (2 sigma_xy + C2) / (sigma_x2 + sigma_y2 + C2)` is averaged to a
/// scalar; at each subsequent scale the spatial size is halved with 2x2
/// average pooling (stride 2, floor mode), and `cs` is recomputed. The last
/// scale contributes `(mean(luminance_4) * mean(cs_4))^w_4`; earlier scales
/// contribute `mean(cs_j)^w_j`. `MS-SSIM = prod_j term_j^{w_j}`, with scalar
/// means per scale over `N, C, H, W`.
///
/// Each scalar base (the mean `cs_j` for scales 0..=3, and
/// `mean(l_4) * mean(cs_4)` for the last scale) is floored to `1e-6` before
/// the fractional power. For normal inputs (all bases `> 1e-6`) this is a
/// no-op (results unchanged); for signed, anti-correlated or degenerate
/// inputs it prevents `NaN` from a negative fractional power and keeps the
/// loss and gradients finite.
///
/// Requires input spatial dimensions `>= 16` so all 5 scales are non-empty.
///
/// # Arguments
/// * `pred` — `[N, C, H, W]` prediction tensor.
/// * `target` — `[N, C, H, W]` target tensor (same shape as `pred`).
/// * `window_size` — odd positive Gaussian window size.
/// * `sigma` — positive Gaussian standard deviation.
///
/// # Returns
/// Scalar `[1]` MS-SSIM loss (`1 - MS-SSIM`); gradients flow to both inputs.
///
/// # Panics
/// Panics if shapes differ, any dimension is zero, `H < 16`, `W < 16`,
/// `window_size` is zero/even, or `sigma <= 0` / non-finite.
pub fn ms_ssim(pred: Tensor<4>, target: Tensor<4>, window_size: usize, sigma: f32) -> Tensor<1> {
    validate_ssim_inputs("ms_ssim", &pred, &target, window_size, sigma);
    let dims = pred.dims();
    let (h, w) = (dims[2], dims[3]);
    assert!(
        h >= 16 && w >= 16,
        "ms_ssim: input spatial dimensions must be >= 16x16 for 5 scales, got H={} W={}",
        h,
        w
    );
    let channels = dims[1];
    let device = pred.device();
    let kernel = gaussian_kernel(channels, window_size, sigma, &device);
    let pad = window_size / 2;
    let pool_opts = AvgPoolOptions::new([2, 2]).with_stride([2, 2]);

    let mut x = pred;
    let mut y = target;
    let mut ms = Tensor::<1>::ones([1], &device);

    for scale in 0..5 {
        let mu_x = gaussian_filter(x.clone(), &kernel, pad, channels);
        let mu_y = gaussian_filter(y.clone(), &kernel, pad, channels);
        let mu_x2 = gaussian_filter(x.clone() * x.clone(), &kernel, pad, channels);
        let mu_y2 = gaussian_filter(y.clone() * y.clone(), &kernel, pad, channels);
        let mu_xy = gaussian_filter(x.clone() * y.clone(), &kernel, pad, channels);

        let mu_x_sq = mu_x.clone() * mu_x.clone();
        let mu_y_sq = mu_y.clone() * mu_y.clone();
        let mu_xy_prod = mu_x * mu_y;

        let sigma_x2 = mu_x2 - mu_x_sq.clone();
        let sigma_y2 = mu_y2 - mu_y_sq.clone();
        let sigma_xy = mu_xy - mu_xy_prod.clone();

        let cs_map = (sigma_xy * 2.0 + C2) / (sigma_x2 + sigma_y2 + C2);
        let mean_cs = cs_map.mean();

        let term = if scale == 4 {
            let l_map = (mu_xy_prod * 2.0 + C1) / (mu_x_sq + mu_y_sq + C1);
            let mean_l = l_map.mean();
            (mean_l * mean_cs)
                .clamp_min(POW_FLOOR)
                .powf_scalar(MS_SSIM_WEIGHTS[scale])
        } else {
            mean_cs
                .clamp_min(POW_FLOOR)
                .powf_scalar(MS_SSIM_WEIGHTS[scale])
        };
        ms = ms * term;

        if scale < 4 {
            x = avg_pool2d(x, pool_opts.clone());
            y = avg_pool2d(y, pool_opts.clone());
        }
    }

    ms.neg().add_scalar(1.0)
}
