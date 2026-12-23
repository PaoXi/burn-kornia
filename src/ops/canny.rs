//! Canny edge detection.

use crate::ops::{gaussian_blur2d, rgb_to_gray, sobel};
use crate::types::PaddingMode;
use burn::tensor::module::max_pool2d;
use burn::tensor::ops::{MaxPoolOptions, PadMode};
use burn::tensor::{Bool, Tensor};
use std::f32::consts::FRAC_PI_4;

/// Keeps the gradient of the square root finite where the image is flat.
const EPS: f32 = 1e-6;
/// Hysteresis steps between two checks for convergence. Each check waits for the device.
const STEPS_PER_CHECK: usize = 8;

/// Options for [`canny`]. The defaults are those of Kornia.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CannyOptions {
    /// Pixels with a gradient magnitude above this are weak edges (default `0.1`).
    pub low_threshold: f32,
    /// Pixels with a gradient magnitude above this are strong edges (default `0.2`).
    pub high_threshold: f32,
    /// Size `(kh, kw)` of the Gaussian blur, both odd (default `(5, 5)`).
    pub kernel_size: (usize, usize),
    /// Standard deviation `(sigma_h, sigma_w)` of the blur (default `(1.0, 1.0)`).
    pub sigma: (f32, f32),
    /// Keep only the weak edges that connect to a strong one (default `true`). Without it, the
    /// edge map marks weak edges with 0.5 and strong ones with 1.
    pub hysteresis: bool,
}

impl Default for CannyOptions {
    fn default() -> Self {
        Self {
            low_threshold: 0.1,
            high_threshold: 0.2,
            kernel_size: (5, 5),
            sigma: (1.0, 1.0),
            hysteresis: true,
        }
    }
}

/// Detect edges with the Canny algorithm: blur, Sobel gradient, non-maximum suppression and
/// two thresholds.
///
/// RGB images are converted to grayscale first. The gradient is not normalized: on an image
/// in `[0, 1]`, a full black to white step has a magnitude of about 2.6 with the default blur.
///
/// Following weak edges to a strong one repeats until nothing changes, which has to be read
/// back from the device every few steps. Set `hysteresis` to `false` to avoid that. In a browser,
/// where waiting is not possible, use [`canny_async`].
///
/// # Arguments
/// * `image` — `[N, 1, H, W]` or `[N, 3, H, W]` float tensor.
/// * `options` — thresholds, blur and hysteresis.
///
/// # Returns
/// Two `[N, 1, H, W]` tensors:
/// 1. The gradient magnitude, zero except on the ridges. Gradients flow to `image`.
/// 2. The edge map with values 0 and 1. It has no gradient.
///
/// # Panics
/// Panics if the image does not have 1 or 3 channels or has a zero dimension, if the
/// thresholds are not finite with `0 <= low <= high`, or if [`gaussian_blur2d`] rejects the
/// blur. Its reflect padding needs an image larger than half the kernel.
pub fn canny(image: Tensor<4>, options: CannyOptions) -> (Tensor<4>, Tensor<4>) {
    let (magnitude, mut strong, weak) = thresholds(image, options);
    if !options.hysteresis {
        return (magnitude, (weak + strong) * 0.5);
    }
    loop {
        let (grown, changed) = connect(strong, &weak);
        strong = grown;
        if !changed.into_scalar::<bool>() {
            return (magnitude, strong);
        }
    }
}

/// Like [`canny`], for programs that cannot block while they wait for the device, such as
/// WebAssembly in a browser.
///
/// # Panics
/// Panics like [`canny`], or if reading from the device fails.
pub async fn canny_async(image: Tensor<4>, options: CannyOptions) -> (Tensor<4>, Tensor<4>) {
    let (magnitude, mut strong, weak) = thresholds(image, options);
    if !options.hysteresis {
        return (magnitude, (weak + strong) * 0.5);
    }
    loop {
        let (grown, changed) = connect(strong, &weak);
        strong = grown;
        let changed = changed.into_scalar_async::<bool>().await;
        if !changed.expect("canny_async: read from the device") {
            return (magnitude, strong);
        }
    }
}

/// The gradient magnitude on the ridges, and the pixels above the high and the low threshold.
fn thresholds(image: Tensor<4>, options: CannyOptions) -> (Tensor<4>, Tensor<4>, Tensor<4>) {
    let dims = image.dims();
    assert!(
        dims.iter().all(|&d| d > 0) && (dims[1] == 1 || dims[1] == 3),
        "canny: expected an image of shape [N, 1 or 3, H, W], got {dims:?}"
    );
    let (low, high) = (options.low_threshold, options.high_threshold);
    assert!(
        low.is_finite() && high.is_finite() && 0.0 <= low && low <= high,
        "canny: thresholds must be finite with 0 <= low <= high, got ({low}, {high})"
    );

    let gray = if dims[1] == 3 {
        rgb_to_gray(image)
    } else {
        image
    };
    let blurred = gaussian_blur2d(
        gray,
        options.kernel_size,
        options.sigma,
        PaddingMode::Reflection,
    );
    let (gx, gy) = sobel(blurred);
    let ridge = ridges(gx.clone().detach(), gy.clone().detach());
    let magnitude = magnitude(gx, gy) * ridge.float();

    let weak = magnitude.clone().detach().greater_elem(low).float();
    let strong = magnitude.clone().detach().greater_elem(high).float();
    (magnitude, strong, weak)
}

fn magnitude(gx: Tensor<4>, gy: Tensor<4>) -> Tensor<4> {
    (gx.clone() * gx + gy.clone() * gy + EPS).sqrt()
}

/// Pixels whose magnitude is a local maximum along the gradient direction.
fn ridges(gx: Tensor<4>, gy: Tensor<4>) -> Tensor<4, Bool> {
    let [_, _, h, w] = gx.dims();
    // There is no gradient outside the image.
    let pad = |g: Tensor<4>| g.pad([(1, 1), (1, 1)], PadMode::Constant(0.0));
    let padded = magnitude(pad(gx.clone()), pad(gy.clone()));
    let at = |dy: usize, dx: usize| {
        padded
            .clone()
            .slice_dim(2, dy..dy + h)
            .slice_dim(3, dx..dx + w)
    };
    let center = at(1, 1);
    let above = |dy, dx| center.clone().greater(at(dy, dx));

    // Gradient direction as a multiple of 45 degrees, ignoring its sign.
    let angle = gy.atan2(gx);
    let undefined = angle.clone().is_nan();
    let sector = (angle.mask_fill(undefined, 0.0) / FRAC_PI_4)
        .round()
        .remainder_scalar(4.0);
    let is = |s: f32| sector.clone().equal_elem(s);

    // Of two equal pixels across a step, the left or upper one is kept, as in OpenCV.
    let horizontal = above(1, 0).bool_and(center.clone().greater_equal(at(1, 2)));
    let vertical = above(0, 1).bool_and(center.clone().greater_equal(at(2, 1)));
    let falling = above(0, 0).bool_and(above(2, 2));
    let rising = above(0, 2).bool_and(above(2, 0));
    is(0.0)
        .bool_and(horizontal)
        .bool_or(is(1.0).bool_and(falling))
        .bool_or(is(2.0).bool_and(vertical))
        .bool_or(is(3.0).bool_and(rising))
}

/// Grow the strong edges through their weak neighbours by a few steps. Also returns whether that
/// changed anything.
fn connect(mut strong: Tensor<4>, weak: &Tensor<4>) -> (Tensor<4>, Tensor<1, Bool>) {
    let neighbours = MaxPoolOptions::new([3, 3])
        .with_stride([1, 1])
        .with_padding([1, 1]);
    let before = strong.clone();
    for _ in 0..STEPS_PER_CHECK {
        let grown = max_pool2d(strong, neighbours.clone());
        strong = grown * weak.clone();
    }
    let changed = strong.clone().not_equal(before).any();
    (strong, changed)
}
