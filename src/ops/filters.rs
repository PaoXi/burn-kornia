//! Differentiable image filters: Gaussian and bilateral blur, sharpening, Sobel and Laplacian.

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
        let (vertical, horizontal) = (gaussian_1d(kh, sigma.0), gaussian_1d(kw, sigma.1));
        Self::from_weights(&vertical, &horizontal, channels, device)
    }

    /// Use the same one-dimensional weights for every channel.
    pub(crate) fn from_weights(
        vertical: &[f32],
        horizontal: &[f32],
        channels: usize,
        device: &Device,
    ) -> Self {
        let (kh, kw) = (vertical.len(), horizontal.len());
        Self {
            vertical: depthwise_weight(vertical, kh, 1, channels, device),
            horizontal: depthwise_weight(horizontal, 1, kw, channels, device),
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

/// Validation shared by the filters with a Gaussian kernel.
pub(crate) fn assert_gaussian(name: &str, (kh, kw): (usize, usize), sigma: (f32, f32)) {
    assert!(
        kh > 0 && kw > 0,
        "{name}: kernel_size must be > 0, got ({kh}, {kw})"
    );
    assert!(
        kh % 2 == 1 && kw % 2 == 1,
        "{name}: kernel_size must be odd, got ({kh}, {kw})"
    );
    assert!(
        sigma.0.is_finite() && sigma.1.is_finite(),
        "{name}: sigma must be finite, got ({}, {})",
        sigma.0,
        sigma.1
    );
    assert!(
        sigma.0 > 0.0 && sigma.1 > 0.0,
        "{name}: sigma must be > 0, got ({}, {})",
        sigma.0,
        sigma.1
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
    assert_gaussian("gaussian_blur2d", kernel_size, sigma);
    let (kh, kw) = kernel_size;
    let dims = image.dims();
    assert_non_empty("gaussian_blur2d", &image);
    let c = dims[1];

    let filter = GaussianFilter::new(kernel_size, sigma, c, &image.device());
    let (pad_h, pad_w) = (kh / 2, kw / 2);
    filter.apply(image.pad([(pad_h, pad_h), (pad_w, pad_w)], padding.to_burn_pad_mode()))
}

/// [`gaussian_blur2d`] with a different sigma for each image, `None` to leave it unchanged.
pub(crate) fn gaussian_blur_each(
    image: Tensor<4>,
    (kh, kw): (usize, usize),
    sigmas: &[Option<f32>],
    padding: PaddingMode,
) -> Tensor<4> {
    let [n, c, h, w] = image.dims();
    let device = image.device();
    let weights = |k: usize, shape: [usize; 4]| {
        let kernels = sigmas.iter().flat_map(|sigma| {
            let kernel = match sigma {
                Some(sigma) => gaussian_1d(k, *sigma),
                None => (0..k).map(|i| f32::from(i == k / 2)).collect(),
            };
            kernel.repeat(c)
        });
        Tensor::from_data(TensorData::new(kernels.collect::<Vec<_>>(), shape), &device)
    };
    // One group per channel of every image.
    let filter = GaussianFilter {
        vertical: weights(kh, [n * c, 1, kh, 1]),
        horizontal: weights(kw, [n * c, 1, 1, kw]),
    };
    let padded = image.reshape([1, n * c, h, w]).pad(
        [(kh / 2, kh / 2), (kw / 2, kw / 2)],
        padding.to_burn_pad_mode(),
    );
    filter.apply(padded).reshape([n, c, h, w])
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

/// How [`bilateral_blur`] measures the difference between two colors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ColorDistance {
    /// Sum of the absolute differences of the channels (the default, as in Kornia).
    #[default]
    L1,
    /// Euclidean distance.
    L2,
}

/// Blur an image but keep its edges sharp (bilateral filter).
///
/// Each pixel becomes a weighted average of its neighbours. The weight of a neighbour is that of
/// [`gaussian_blur2d`] with `sigma_space`, multiplied by `exp(-d^2 / (2 * sigma_color^2))`, where
/// `d` is the distance between its color and the color of the center pixel. A neighbour on the
/// other side of an edge therefore counts little. All channels of a pixel share one weight.
///
/// The cost grows with `kh * kw`. So does the memory with autodiff, which keeps several
/// intermediate images for every kernel position; without it, the memory does not depend on the
/// kernel size.
///
/// # Arguments
/// * `image` — `[N, C, H, W]` float tensor.
/// * `kernel_size` — `(kh, kw)`, both odd and `> 0`.
/// * `sigma_color` — finite and `> 0`, in the units of the image. Smaller values keep more edges.
/// * `sigma_space` — `(sigma_h, sigma_w)` in pixels, both finite and `> 0`.
/// * `padding` — as in [`gaussian_blur2d`]; Kornia's default is `Reflection`.
/// * `distance` — how the channels are combined into `d`.
///
/// # Returns
/// `[N, C, H, W]` blurred image; gradients flow to `image`, also through the weights.
///
/// # Panics
/// Panics if `sigma_color` is not finite or not `> 0`, or under the conditions of
/// [`gaussian_blur2d`].
pub fn bilateral_blur(
    image: Tensor<4>,
    kernel_size: (usize, usize),
    sigma_color: f32,
    sigma_space: (f32, f32),
    padding: PaddingMode,
    distance: ColorDistance,
) -> Tensor<4> {
    assert_gaussian("bilateral_blur", kernel_size, sigma_space);
    assert!(
        sigma_color.is_finite() && sigma_color > 0.0,
        "bilateral_blur: sigma_color must be finite and > 0, got {sigma_color}"
    );
    assert_non_empty("bilateral_blur", &image);
    let (kh, kw) = kernel_size;
    let [_, _, h, w] = image.dims();
    let (pad_h, pad_w) = (kh / 2, kw / 2);
    let padded = image
        .clone()
        .pad([(pad_h, pad_h), (pad_w, pad_w)], padding.to_burn_pad_mode());
    let (space_h, space_w) = (
        gaussian_1d(kh, sigma_space.0),
        gaussian_1d(kw, sigma_space.1),
    );

    // The center pixel has a color distance of 0.
    let center = space_h[pad_h] * space_w[pad_w];
    let mut sum = image.clone() * center;
    let mut total = image.clone().slice_dim(1, 0..1).zeros_like() + center;
    for (dy, dx) in (0..kh).flat_map(|dy| (0..kw).map(move |dx| (dy, dx))) {
        if (dy, dx) == (pad_h, pad_w) {
            continue;
        }
        let neighbour = padded
            .clone()
            .slice_dim(2, dy..dy + h)
            .slice_dim(3, dx..dx + w);
        let difference = neighbour.clone() - image.clone();
        let squared = match distance {
            ColorDistance::L1 => difference.abs().sum_dim(1).square(),
            ColorDistance::L2 => difference.square().sum_dim(1),
        };
        let color = (squared * (-0.5 / (sigma_color * sigma_color))).exp();
        let weight = color * (space_h[dy] * space_w[dx]);
        sum = sum + neighbour * weight.clone();
        total = total + weight;
    }
    sum / total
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
