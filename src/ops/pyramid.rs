//! Gaussian image pyramids.

use crate::ops::filters::GaussianFilter;
use crate::ops::resize;
use crate::types::{PaddingMode, WarpOptions};
use burn::tensor::Tensor;

/// Blur an image and shrink it to half its size: one level down in a Gaussian pyramid.
///
/// Like Kornia's `pyrdown` with its defaults, this filters with `[1, 4, 6, 4, 1] / 16` along both
/// axes, with reflection padding, and then resizes bilinearly. An odd size is rounded down.
/// OpenCV's `pyrDown` differs: it keeps every second pixel and rounds up.
///
/// # Arguments
/// * `image` — `[N, C, H, W]` float tensor.
///
/// # Returns
/// `[N, C, H / 2, W / 2]` image; gradients flow to `image`.
///
/// # Panics
/// Panics if `N` or `C` is zero, or if `H` or `W` is smaller than 2.
pub fn pyrdown(image: Tensor<4>) -> Tensor<4> {
    let [n, c, h, w] = image.dims();
    assert!(
        n > 0 && c > 0 && h >= 2 && w >= 2,
        "pyrdown: expected an image [N, C, H, W] with N and C > 0 and H and W >= 2, got [{n}, {c}, {h}, {w}]"
    );
    let weights = [1.0, 4.0, 6.0, 4.0, 1.0].map(|v| v / 16.0);
    let filter = GaussianFilter::from_weights(&weights, &weights, c, &image.device());
    let blurred = filter.apply(reflect_by_two(reflect_by_two(image, 2), 3));
    resize(blurred, (h / 2, w / 2), WarpOptions::default())
}

/// Build a Gaussian pyramid: the image at full, half, quarter resolution and so on.
///
/// Comparing two images at several scales, the smallest first, helps gradient descent to find
/// large motions.
///
/// # Arguments
/// * `image` — `[N, C, H, W]` float tensor.
/// * `levels` — number of images to return, `>= 1`. This is `max_level` in Kornia.
///
/// # Returns
/// `levels` images. The first is `image` itself, and each of the others is [`pyrdown`] of the one
/// before. Gradients flow to `image`.
///
/// # Panics
/// Panics if `levels` is zero, if `image` has a zero dimension, or if it is too small: `H` and `W`
/// must be at least `2^(levels - 1)`.
///
/// # Example
/// ```
/// use burn::tensor::{Device, Tensor};
/// use burn_kornia::build_pyramid;
///
/// let image = Tensor::<4>::zeros([1, 3, 60, 80], &Device::flex());
/// let sizes: Vec<_> = build_pyramid(image, 3).iter().map(|x| x.dims()).collect();
/// assert_eq!(sizes, [[1, 3, 60, 80], [1, 3, 30, 40], [1, 3, 15, 20]]);
/// ```
pub fn build_pyramid(image: Tensor<4>, levels: usize) -> Vec<Tensor<4>> {
    let dims = image.dims();
    assert!(levels > 0, "build_pyramid: levels must be >= 1");
    assert!(
        dims.iter().all(|&d| d > 0),
        "build_pyramid: image dims [N, C, H, W] must all be > 0, got {dims:?}"
    );
    // The number of times that the shorter side can be halved, plus the image itself.
    let most = dims[2].min(dims[3]).ilog2() as usize + 1;
    assert!(
        levels <= most,
        "build_pyramid: an image of {}x{} has at most {most} levels, got {levels}",
        dims[2],
        dims[3]
    );
    let mut pyramid = vec![image];
    for level in 1..levels {
        pyramid.push(pyrdown(pyramid[level - 1].clone()));
    }
    pyramid
}

/// Pad an axis by 2 on both sides with reflection. Its size must be at least 2.
fn reflect_by_two(x: Tensor<4>, dim: usize) -> Tensor<4> {
    // Burn only reflects by less than the size of the axis. For a size of 2, reflecting by 1
    // twice gives the same result.
    let steps: &[usize] = if x.dims()[dim] == 2 { &[1, 1] } else { &[2] };
    steps.iter().fold(x, |x, &pad| {
        let mut pads = [(0, 0); 2];
        pads[dim - 2] = (pad, pad);
        x.pad(pads, PaddingMode::Reflection.to_burn_pad_mode())
    })
}
