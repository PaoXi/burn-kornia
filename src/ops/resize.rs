//! Differentiable image resizing.

use crate::ops::filters::gaussian_blur2d;
use crate::types::{PaddingMode, WarpOptions};
use burn::tensor::Tensor;

/// Resize an image to `out_hw` with a differentiable grid-sample resize.
///
/// Coordinates follow the selected convention: `options.align_corners = false`
/// (default) uses half-pixel centers `src = (dst + 0.5) * src_size / dst_size - 0.5`;
/// `options.align_corners = true` maps corners directly
/// `src = dst * (src_size - 1) / (dst_size - 1)` (with the `dst_size == 1`
/// case mapping to coordinate `0`). Interpolation comes from `options`.
///
/// Samples that fall outside the image are clamped to the nearest edge pixel, matching
/// PyTorch, Kornia and OpenCV. `options.padding` is ignored: zero padding would blend
/// black into the borders when upsampling.
///
/// The sampling grid is the normalized identity grid over the output pixels
/// (built by the shared `grid::normalized_base_grid` helper) and the image is
/// sampled with [`Tensor::grid_sample_2d`], so interpolation is
/// `options.interpolation` (bilinear by default) and gradients flow to `image`.
///
/// Each output pixel reads only the pixels around one point, so shrinking by more than a factor
/// of 2 skips input pixels. Use [`resize_antialiased`] for that.
///
/// # Arguments
/// * `image` — `[N, C, H, W]` float tensor.
/// * `out_hw` — output spatial size `(H_out, W_out)`.
/// * `options` — interpolation and `align_corners` convention.
///
/// # Returns
/// `[N, C, H_out, W_out]` resized image; gradients flow to `image`.
///
/// # Panics
/// Panics if `image` has any zero dimension (`N`, `C`, `H` or `W`), or if
/// `out_hw` has a zero dimension (`H_out` or `W_out`). Panic messages include
/// the function name and the offending dimensions.
pub fn resize(image: Tensor<4>, out_hw: (usize, usize), options: WarpOptions) -> Tensor<4> {
    let dims = image.dims();
    let [n, c, h, w] = dims;
    assert!(
        n > 0 && c > 0 && h > 0 && w > 0,
        "resize: image dims [N, C, H, W] must all be > 0, got {dims:?}"
    );
    let (out_h, out_w) = out_hw;
    assert!(
        out_h > 0 && out_w > 0,
        "resize: out_hw must have both dimensions > 0, got ({out_h}, {out_w})"
    );

    let device = image.device();
    let grid = crate::ops::grid::normalized_base_grid(n, out_hw, options.align_corners, &device);
    // With `align_corners`, a single output pixel samples coordinate 0, as in PyTorch. The
    // shared grid would sample the image center.
    let first = |on: bool, coord: Tensor<4>| if on { coord.full_like(-1.0) } else { coord };
    let x = first(
        options.align_corners && out_w == 1,
        grid.clone().slice_dim(3, 0..1),
    );
    let y = first(options.align_corners && out_h == 1, grid.slice_dim(3, 1..2));
    let grid = Tensor::cat(vec![x, y], 3);
    let options = options.with_padding(PaddingMode::Border);
    image.grid_sample_2d(grid, options.to_burn_options())
}

/// Resize an image like [`resize`], blurring it first along each axis that shrinks.
///
/// The blur removes detail that is too fine for the output, which would otherwise show up as
/// jagged edges and false patterns. It matches Kornia's `resize(.., antialias=True)`: a Gaussian
/// with `sigma = (factor - 1) / 2` for an axis that shrinks by `factor`, with reflection
/// padding. An axis that does not shrink is not blurred.
///
/// # Arguments
/// The same as for [`resize`].
///
/// # Returns
/// `[N, C, H_out, W_out]` resized image; gradients flow to `image`.
///
/// # Panics
/// Panics under the conditions of [`resize`].
pub fn resize_antialiased(
    image: Tensor<4>,
    out_hw: (usize, usize),
    options: WarpOptions,
) -> Tensor<4> {
    let [_, _, h, w] = image.dims();
    // `resize` reports sizes of zero.
    let shrinks = (h > out_hw.0 || w > out_hw.1) && image.dims().iter().all(|&d| d > 0);
    if !shrinks || out_hw.0 == 0 || out_hw.1 == 0 {
        return resize(image, out_hw, options);
    }
    let (kh, sigma_h) = antialias_kernel(h, out_hw.0);
    let (kw, sigma_w) = antialias_kernel(w, out_hw.1);
    let (kernel, sigma) = ((kh, kw), (sigma_h, sigma_w));
    let blurred = gaussian_blur2d(image, kernel, sigma, PaddingMode::Reflection);
    resize(blurred, out_hw, options)
}

/// Kernel size and sigma of the blur along one axis; size 1 where the axis does not shrink.
fn antialias_kernel(size: usize, out: usize) -> (usize, f32) {
    if size <= out {
        return (1, 1.0);
    }
    let sigma = (size as f64 / out as f64 - 1.0) / 2.0;
    let kernel = (4.0 * sigma).max(3.0) as usize;
    (kernel | 1, sigma.max(0.001) as f32)
}
