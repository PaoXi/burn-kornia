//! Differentiable smoothness losses.

use burn::tensor::Tensor;

/// How [`total_variation`] combines the differences within a channel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Reduction {
    /// Add them up (default). The result grows with the image size.
    #[default]
    Sum,
    /// Average the vertical and the horizontal differences separately, then add the two.
    Mean,
}

/// Total variation: the absolute differences between neighbouring pixels.
///
/// Add it to a loss to keep a predicted image free of noise. The two directions are added
/// without a square root (anisotropic total variation).
///
/// # Arguments
/// * `image` — `[N, C, H, W]` float tensor.
/// * `reduction` — [`Reduction::Sum`] or [`Reduction::Mean`].
///
/// # Returns
/// `[N, C]` values, one for each image and channel; gradients flow to `image`. A direction in
/// which the image is a single pixel wide contributes 0.
///
/// # Panics
/// Panics if any image dimension is zero.
pub fn total_variation(image: Tensor<4>, reduction: Reduction) -> Tensor<2> {
    let dims = image.dims();
    assert!(
        dims.iter().all(|&d| d > 0),
        "total_variation: image dims [N, C, H, W] must all be > 0, got {dims:?}"
    );
    let [n, c, _, _] = dims;
    let device = image.device();
    [2, 3]
        .into_iter()
        .filter_map(|axis| difference(image.clone(), axis))
        .map(|difference| {
            let values = difference.abs().reshape([n as i32, c as i32, -1]);
            let total = match reduction {
                Reduction::Sum => values.sum_dim(2),
                Reduction::Mean => values.mean_dim(2),
            };
            total.reshape([n, c])
        })
        .fold(Tensor::zeros([n, c], &device), |sum, term| sum + term)
}

/// Edge-aware smoothness of a depth map, for self-supervised depth estimation.
///
/// Penalizes differences between neighbouring depths, less so where the image has an edge as
/// well: each difference is weighted by `exp(-mean over channels of |image difference|)`. This
/// is Kornia's `inverse_depth_smoothness_loss`, and it is usually applied to inverse depth
/// (disparity) divided by its mean, so that the network cannot lower the loss by shrinking
/// the depth.
///
/// # Arguments
/// * `depth` — `[N, D, H, W]` float tensor, usually with `D = 1`.
/// * `image` — `[N, C, H, W]` float tensor.
///
/// # Returns
/// Scalar `[1]`: the mean over the horizontal differences plus the mean over the vertical
/// ones; gradients flow to both inputs. A direction in which the image is a single pixel wide
/// contributes 0.
///
/// # Panics
/// Panics if any dimension is zero, or if the batch or spatial sizes differ.
pub fn depth_smoothness_loss(depth: Tensor<4>, image: Tensor<4>) -> Tensor<1> {
    let (depth_dims, image_dims) = (depth.dims(), image.dims());
    assert!(
        depth_dims.iter().chain(&image_dims).all(|&d| d > 0),
        "depth_smoothness_loss: all dims must be > 0, got depth {depth_dims:?} and image {image_dims:?}"
    );
    assert!(
        depth_dims[0] == image_dims[0] && depth_dims[2..] == image_dims[2..],
        "depth_smoothness_loss: batch and spatial sizes must match, got depth {depth_dims:?} and image {image_dims:?}"
    );
    let device = depth.device();
    [2, 3]
        .into_iter()
        .filter_map(|axis| {
            let weight = difference(image.clone(), axis)?
                .abs()
                .mean_dim(1)
                .neg()
                .exp();
            Some((difference(depth.clone(), axis)?.abs() * weight).mean())
        })
        .fold(Tensor::zeros([1], &device), |sum, term| sum + term)
}

/// Each pixel minus the previous one along `axis`, or `None` if there is only one.
fn difference(x: Tensor<4>, axis: usize) -> Option<Tensor<4>> {
    let size = x.dims()[axis];
    (size > 1).then(|| x.clone().slice_dim(axis, 1..size) - x.slice_dim(axis, 0..size - 1))
}
