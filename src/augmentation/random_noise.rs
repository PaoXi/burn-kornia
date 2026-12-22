//! Seeded additive Gaussian noise.

use crate::augmentation::rng::Rng;
use burn::tensor::{Tensor, TensorData};

/// Configuration for [`random_gaussian_noise`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GaussianNoiseConfig {
    /// Probability that an image gets noise, in `[0, 1]` (default `0.5`).
    pub p: f32,
    /// Mean of the noise (default `0.0`).
    pub mean: f32,
    /// Standard deviation of the noise (`>= 0`, default `0.1`, meant for images in `[0, 1]`).
    pub std: f32,
    /// Give every image of the batch the same noise (default `false`).
    pub same_on_batch: bool,
}

impl Default for GaussianNoiseConfig {
    fn default() -> Self {
        Self {
            p: 0.5,
            mean: 0.0,
            std: 0.1,
            same_on_batch: false,
        }
    }
}

/// Add seeded Gaussian noise to each image with probability `p`, returning the noisy batch and
/// the noise.
///
/// The output is `image + noise` and is not clamped. The noise is `[N, C, H, W]`, zero for the
/// images that were skipped. It is drawn on the host from a deterministic SplitMix64
/// generator, so a seed gives the same noise on every backend.
///
/// The draw order is fixed. For each image: one uniform value, which selects the image if it is
/// below `p`, then, only if selected, `C * H * W` normal values (Box-Muller) in memory order.
/// With `same_on_batch`, this happens once.
///
/// Gradients flow to `image`.
///
/// # Panics
/// Panics if any image dimension is zero, if `p` is outside `[0, 1]`, if `mean` or `std` is not
/// finite, or if `std` is negative.
pub fn random_gaussian_noise(
    image: Tensor<4>,
    config: GaussianNoiseConfig,
    seed: u64,
) -> (Tensor<4>, Tensor<4>) {
    let dims = image.dims();
    let GaussianNoiseConfig { p, mean, std, .. } = config;
    assert!(
        dims.iter().all(|&d| d > 0),
        "random_gaussian_noise: image dims [N, C, H, W] must all be > 0, got {dims:?}"
    );
    assert!(
        (0.0..=1.0).contains(&p),
        "random_gaussian_noise: p must be in [0, 1], got {p}"
    );
    assert!(
        mean.is_finite() && std.is_finite() && std >= 0.0,
        "random_gaussian_noise: mean must be finite and std finite and >= 0, got {mean} and {std}"
    );

    let [n, c, h, w] = dims;
    let size = c * h * w;
    let mut rng = Rng::new(seed);
    let mut draw = || -> Vec<f32> {
        if rng.next_f32() < p {
            let mut sample = || (mean as f64 + std as f64 * rng.normal()) as f32;
            (0..size).map(|_| sample()).collect()
        } else {
            vec![0.0; size]
        }
    };
    let noise = if config.same_on_batch {
        draw().repeat(n)
    } else {
        (0..n).flat_map(|_| draw()).collect()
    };
    let noise = Tensor::<4>::from_data(TensorData::new(noise, dims), &image.device());
    (image + noise.clone(), noise)
}
