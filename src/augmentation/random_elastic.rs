//! Seeded random elastic deformation.

use crate::augmentation::rng::Rng;
use crate::ops::{elastic_transform2d, ElasticOptions};
use burn::tensor::{Tensor, TensorData};

/// Apply a seeded random elastic deformation, returning the deformed batch and the noise it
/// was made from.
///
/// The noise is uniform in `[-1, 1)` as in Kornia's `RandomElasticTransform`, and different
/// for each image. It is drawn from a deterministic SplitMix64 generator, so it is the same on
/// every backend. Pass the returned `[N, 2, H, W]` noise to [`elastic_transform2d`] to deform
/// a matching mask or depth map in the same way.
///
/// Smoothing makes the displacements much smaller than the noise. If the effect is too weak,
/// raise `alpha` or lower `sigma` in the options.
///
/// # Panics
/// Panics under the conditions of [`elastic_transform2d`].
pub fn random_elastic_transform(
    image: Tensor<4>,
    options: ElasticOptions,
    seed: u64,
) -> (Tensor<4>, Tensor<4>) {
    let [n, _c, h, w] = image.dims();
    let mut rng = Rng::new(seed);
    let data: Vec<f32> = (0..2 * n * h * w).map(|_| rng.range(-1.0, 1.0)).collect();
    let noise = Tensor::from_data(TensorData::new(data, [n, 2, h, w]), &image.device());
    (elastic_transform2d(image, noise.clone(), options), noise)
}
