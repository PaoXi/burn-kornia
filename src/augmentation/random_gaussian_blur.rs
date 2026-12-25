//! Seeded random Gaussian blur.

use crate::augmentation::rng::{sample_batch, Rng};
use crate::ops::filters::{assert_gaussian, gaussian_blur_each};
use crate::types::PaddingMode;
use burn::tensor::Tensor;

/// Configuration for [`random_gaussian_blur`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RandomGaussianBlurConfig {
    /// Probability that an image is blurred, in `[0, 1]` (default `0.5`).
    pub p: f32,
    /// Kernel height and width, both odd (default `(5, 5)`). For the blur to keep its shape, use
    /// about 6 times the largest sigma.
    pub kernel_size: (usize, usize),
    /// Smallest and largest standard deviation in pixels (default `(0.1, 2.0)`).
    pub sigma: (f32, f32),
    /// How the image continues past its edges (default [`PaddingMode::Reflection`], as in Kornia).
    pub padding: PaddingMode,
    /// Apply the first image's parameters to the whole batch (default `false`: each image
    /// gets its own).
    pub same_on_batch: bool,
}

impl Default for RandomGaussianBlurConfig {
    fn default() -> Self {
        Self {
            p: 0.5,
            kernel_size: (5, 5),
            sigma: (0.1, 2.0),
            padding: PaddingMode::Reflection,
            same_on_batch: false,
        }
    }
}

/// Blur each image with probability `p` and its own random strength, returning the augmented
/// batch and the sigma of each image (`None` if it was not blurred).
///
/// A blurred image equals [`gaussian_blur2d`](crate::gaussian_blur2d) with the returned sigma for
/// both axes, and the others are unchanged.
///
/// The draw order is fixed. For each image, a deterministic SplitMix64 `Rng` seeded with `seed`
/// draws one uniform value, which selects the image if it is below `p`, then, only if selected,
/// its sigma, uniform in the configured range. With `same_on_batch`, this happens once.
///
/// Gradients flow to `image`. The returned `Vec` has `N` entries, also when `same_on_batch` is
/// set.
///
/// # Panics
/// Panics if any image dimension is zero, if `p` is outside `[0, 1]`, if the largest sigma is
/// smaller than the smallest, or if the kernel size, the sigmas or the padding are not valid for
/// [`gaussian_blur2d`](crate::gaussian_blur2d).
pub fn random_gaussian_blur(
    image: Tensor<4>,
    config: RandomGaussianBlurConfig,
    seed: u64,
) -> (Tensor<4>, Vec<Option<f32>>) {
    let dims = image.dims();
    assert!(
        dims.iter().all(|&d| d > 0),
        "random_gaussian_blur: image dims [N, C, H, W] must all be > 0, got {dims:?}"
    );
    let RandomGaussianBlurConfig { p, sigma, .. } = config;
    assert!(
        (0.0..=1.0).contains(&p),
        "random_gaussian_blur: p must be in [0, 1], got {p}"
    );
    assert_gaussian("random_gaussian_blur", config.kernel_size, sigma);
    assert!(
        sigma.0 <= sigma.1,
        "random_gaussian_blur: sigma must be (min, max) with min <= max, got {sigma:?}"
    );

    let mut rng = Rng::new(seed);
    let sigmas = sample_batch(dims[0], config.same_on_batch, || {
        (rng.next_f32() < p).then(|| rng.range(sigma.0, sigma.1))
    });
    if sigmas.iter().all(Option::is_none) {
        return (image, sigmas);
    }
    let out = gaussian_blur_each(image, config.kernel_size, &sigmas, config.padding);
    (out, sigmas)
}
