//! Differentiable image filters: Gaussian blur, sharpening, Sobel and Laplacian.

use crate::types::PaddingMode;
use burn::tensor::module::conv2d;
use burn::tensor::ops::ConvOptions;
use burn::tensor::{Device, Tensor, TensorData};

/// Build the normalized 1D Gaussian weights for a kernel of size `k` and
/// standard deviation `sigma`: `w_i = exp(-((i - (k-1)/2)^2)/(2*sigma^2))`,
/// normalized so the weights sum to 1.
fn gaussian_1d(k: usize, sigma: f32) -> Vec<f32> {
    let half = (k - 1) as f32 / 2.0;
    let mut w = Vec::with_capacity(k);
    let mut sum = 0.0f64;
    for i in 0..k {
        let d = i as f32 - half;
        let v = (-(d * d) / (2.0 * sigma * sigma)).exp() as f64;
        w.push(v);
        sum += v;
    }
    // Normalize in f64 for accuracy, return f32.
    w.into_iter().map(|v| (v / sum) as f32).collect()
}

/// Build a depthwise `[C, 1, kh, kw]` weight tensor where every one of the
/// `C` groups holds the same `[kh, kw]` kernel.
fn depthwise_weight(kernel: &[f32], kh: usize, kw: usize, c: usize, device: &Device) -> Tensor<4> {
    assert_eq!(kernel.len(), kh * kw);
    let mut data = Vec::with_capacity(c * kh * kw);
    for _ in 0..c {
        data.extend_from_slice(kernel);
    }
    Tensor::<4>::from_data(TensorData::new(data, [c, 1, kh, kw]), device)
}

/// A Gaussian filter as two depthwise passes, vertical then horizontal.
///
/// Gives the same result as one pass with the outer product of the two kernels, with
/// `kh + kw` instead of `kh * kw` multiplications per pixel.
pub(crate) struct GaussianFilter {
    vertical: Tensor<4>,
    horizontal: Tensor<4>,
}

impl GaussianFilter {
    pub(crate) fn new(
        (kh, kw): (usize, usize),
        sigma: (f32, f32),
        channels: usize,
        device: &Device,
    ) -> Self {
        Self {
            vertical: depthwise_weight(&gaussian_1d(kh, sigma.0), kh, 1, channels, device),
            horizontal: depthwise_weight(&gaussian_1d(kw, sigma.1), 1, kw, channels, device),
        }
    }

    /// Filter an image that is already padded, without padding it further.
    pub(crate) fn apply(&self, padded: Tensor<4>) -> Tensor<4> {
        [&self.vertical, &self.horizontal]
            .into_iter()
            .fold(padded, |x, weight| {
                let groups = weight.dims()[0];
                let options = ConvOptions::new([1, 1], [0, 0], [1, 1], groups);
                conv2d(x, weight.clone(), None, options)
            })
    }
}

/// Shape validation shared by all filters: every dimension must be > 0.
fn assert_non_empty(name: &str, image: &Tensor<4>) {
    let dims = image.dims();
    assert!(
        dims.iter().all(|&d| d > 0),
        "{name}: expected all image dims [N, C, H, W] > 0, got shape {dims:?}"
    );
}

/// Apply a 2D Gaussian blur to each channel.
///
/// The Gaussian kernel is the normalized outer product of two 1D Gaussian
/// kernels with standard deviations `sigma.0` (height) and `sigma.1` (width).
/// For kernel coordinate `i in 0..k`, the 1D weight is
/// `exp(-((i - (k - 1)/2)^2) / (2 * sigma^2))` normalized to sum to 1. Both
/// kernel dimensions must be odd and positive; `sigma` values must be finite
/// and `> 0`. The input is padded with `padding`, so the output keeps the
/// input spatial size, and filtered in two one-dimensional passes.
///
/// Padding is applied to the height and width dimensions only (matching the
/// `kh/2` and `kw/2` halves of the kernel), using `PaddingMode::Zeros`
/// (constant 0), `PaddingMode::Border` (edge replicate) or
/// `PaddingMode::Reflection` (reflect).
///
/// # Arguments
/// * `image` — `[N, C, H, W]` float tensor.
/// * `kernel_size` — `(kh, kw)`, both odd and `> 0`.
/// * `sigma` — `(sigma_h, sigma_w)`, both finite and `> 0`.
/// * `padding` — `Zeros`, `Border` (edge replicate) or `Reflection`. For
///   `Reflection`, Burn requires `padding < spatial_size`.
///
/// # Returns
/// `[N, C, H, W]` blurred image; gradients flow to `image`.
///
/// # Panics
/// Panics if the kernel sizes are zero/even, sigmas are non-positive or
/// non-finite, the image has a zero dimension, or the reflection padding
/// constraint is violated.
pub fn gaussian_blur2d(
    image: Tensor<4>,
    kernel_size: (usize, usize),
    sigma: (f32, f32),
    padding: PaddingMode,
) -> Tensor<4> {
    let (kh, kw) = kernel_size;
    assert!(
        kh > 0 && kw > 0,
        "gaussian_blur2d: kernel_size must be > 0, got ({kh}, {kw})"
    );
    assert!(
        kh % 2 == 1 && kw % 2 == 1,
        "gaussian_blur2d: kernel_size must be odd, got ({kh}, {kw})"
    );
    assert!(
        sigma.0.is_finite() && sigma.1.is_finite(),
        "gaussian_blur2d: sigma must be finite, got ({}, {})",
        sigma.0,
        sigma.1
    );
    assert!(
        sigma.0 > 0.0 && sigma.1 > 0.0,
        "gaussian_blur2d: sigma must be > 0, got ({}, {})",
        sigma.0,
        sigma.1
    );
    let dims = image.dims();
    assert_non_empty("gaussian_blur2d", &image);
    let c = dims[1];

    let filter = GaussianFilter::new(kernel_size, sigma, c, &image.device());
    let (pad_h, pad_w) = (kh / 2, kw / 2);
    filter.apply(image.pad([(pad_h, pad_h), (pad_w, pad_w)], padding.to_burn_pad_mode()))
}

/// Sharpen an image by adding back the detail that a Gaussian blur removes:
/// `2 * image - gaussian_blur2d(image, ..)`.
///
/// The output is not clamped, so it can leave the value range of the input near edges.
///
/// # Arguments
/// The same as for [`gaussian_blur2d`]. A larger `sigma` sharpens coarser detail.
///
/// # Returns
/// `[N, C, H, W]` sharpened image; gradients flow to `image`.
///
/// # Panics
/// Panics under the conditions of [`gaussian_blur2d`].
pub fn unsharp_mask(
    image: Tensor<4>,
    kernel_size: (usize, usize),
    sigma: (f32, f32),
    padding: PaddingMode,
) -> Tensor<4> {
    image.clone() * 2.0 - gaussian_blur2d(image, kernel_size, sigma, padding)
}

/// Apply a 3x3 Sobel filter with edge-replicating (`Border`) padding.
///
/// Uses the standard kernels
/// `Kx = [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]` and
/// `Ky = [[-1, -2, -1], [0, 0, 0], [1, 2, 1]]`, applied depthwise per channel
/// (`groups = C`). The input is padded by one pixel on each side using edge
/// replication so the output keeps the input spatial size.
///
/// # Arguments
/// * `image` — `[N, C, H, W]` float tensor.
///
/// # Returns
/// A tuple `(gx, gy)` of `[N, C, H, W]` tensors; gradients flow to `image`.
///
/// # Panics
/// Panics if any image dimension is zero.
pub fn sobel(image: Tensor<4>) -> (Tensor<4>, Tensor<4>) {
    assert_non_empty("sobel", &image);
    let c = image.dims()[1];
    let device = image.device();
    let kx = [-1.0f32, 0.0, 1.0, -2.0, 0.0, 2.0, -1.0, 0.0, 1.0];
    let ky = [-1.0f32, -2.0, -1.0, 0.0, 0.0, 0.0, 1.0, 2.0, 1.0];
    let wx = depthwise_weight(&kx, 3, 3, c, &device);
    let wy = depthwise_weight(&ky, 3, 3, c, &device);

    let padded = image
        .clone()
        .pad((1, 1, 1, 1), PaddingMode::Border.to_burn_pad_mode());
    let gx = conv2d(
        padded.clone(),
        wx,
        None,
        ConvOptions::new([1, 1], [0, 0], [1, 1], c),
    );
    let gy = conv2d(
        padded,
        wy,
        None,
        ConvOptions::new([1, 1], [0, 0], [1, 1], c),
    );
    (gx, gy)
}

/// Apply the 3x3 Laplacian filter with edge-replicating (`Border`) padding.
///
/// Uses the kernel `[[0, 1, 0], [1, -4, 1], [0, 1, 0]]`, applied depthwise per
/// channel (`groups = C`). The input is padded by one pixel on each side
/// using edge replication so the output keeps the input spatial size.
///
/// # Arguments
/// * `image` — `[N, C, H, W]` float tensor.
///
/// # Returns
/// `[N, C, H, W]` response; gradients flow to `image`.
///
/// # Panics
/// Panics if any image dimension is zero.
pub fn laplacian(image: Tensor<4>) -> Tensor<4> {
    assert_non_empty("laplacian", &image);
    let c = image.dims()[1];
    let device = image.device();
    let k = [0.0f32, 1.0, 0.0, 1.0, -4.0, 1.0, 0.0, 1.0, 0.0];
    let w = depthwise_weight(&k, 3, 3, c, &device);
    let padded = image.pad((1, 1, 1, 1), PaddingMode::Border.to_burn_pad_mode());
    conv2d(padded, w, None, ConvOptions::new([1, 1], [0, 0], [1, 1], c))
}
