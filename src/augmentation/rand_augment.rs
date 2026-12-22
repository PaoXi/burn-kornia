//! Seeded RandAugment-style sequential augmentation policy.

use crate::augmentation::color_jitter::{color_jitter, ColorJitterConfig, ColorJitterParams};
use crate::augmentation::random_affine::{random_affine, RandomAffineConfig, RandomAffineParams};
use crate::augmentation::random_erasing::{random_erasing, EraseRegion, RandomErasingConfig};
use burn::tensor::Tensor;

/// Configuration for [`rand_augment`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RandAugmentConfig {
    /// Number of operations applied sequentially (must be `<= 16`; default `2`).
    pub num_ops: usize,
    /// Configuration forwarded to [`random_affine`].
    pub affine: RandomAffineConfig,
    /// Configuration forwarded to [`color_jitter`] (default: brightness, contrast and
    /// saturation in `(0.8, 1.2)`, hue in `(-18.0, 18.0)` degrees).
    pub color: ColorJitterConfig,
    /// Configuration forwarded to [`random_erasing`].
    pub erasing: RandomErasingConfig,
}

impl Default for RandAugmentConfig {
    fn default() -> Self {
        Self {
            num_ops: 2,
            affine: RandomAffineConfig::default(),
            color: ColorJitterConfig {
                brightness: (0.8, 1.2),
                contrast: (0.8, 1.2),
                saturation: (0.8, 1.2),
                hue: (-18.0, 18.0),
                ..Default::default()
            },
            erasing: RandomErasingConfig::default(),
        }
    }
}

/// Record of one augmentation applied by [`rand_augment`], with the parameters sampled for
/// each image.
#[derive(Debug, Clone, PartialEq)]
pub enum AppliedAugment {
    /// A random affine warp with its sampled parameters.
    RandomAffine(Vec<RandomAffineParams>),
    /// A color jitter with its sampled parameters.
    ColorJitter(Vec<ColorJitterParams>),
    /// A random erasing with the region erased from each image, if any.
    RandomErasing(Vec<Option<EraseRegion>>),
}

/// Result of [`rand_augment`]: augmented image and the ordered applied operations.
#[derive(Debug, Clone)]
pub struct RandAugmentResult {
    /// Augmented `[N, 3, H, W]` image.
    pub image: Tensor<4>,
    /// Ordered operations applied to the input.
    pub ops: Vec<AppliedAugment>,
}

/// Apply a seeded sequence of random augmentations to an `[N, 3, H, W]` RGB image.
///
/// Each step picks affine, color jitter or erasing uniformly with SplitMix64, then draws a
/// child seed for it. The whole batch goes through the same sequence of operations, while
/// each image gets its own parameters unless a sub-configuration sets `same_on_batch`. The
/// same seed always yields the same operations and parameters.
///
/// # Panics
/// Panics if the image is not `[N, 3, H, W]` with non-zero dimensions, if `num_ops > 16`,
/// or if a selected operation rejects its sub-configuration.
pub fn rand_augment(image: Tensor<4>, config: RandAugmentConfig, seed: u64) -> RandAugmentResult {
    let dims = image.dims();
    assert!(
        dims[0] > 0 && dims[1] == 3 && dims[2] > 0 && dims[3] > 0,
        "rand_augment: expected image dims [N, 3, H, W] with all dims > 0, got {dims:?}"
    );
    assert!(
        config.num_ops <= 16,
        "rand_augment: num_ops must be <= 16, got {}",
        config.num_ops
    );

    if config.num_ops == 0 {
        return RandAugmentResult {
            image,
            ops: Vec::new(),
        };
    }

    let mut rng = crate::augmentation::rng::Rng::new(seed);
    let mut out = image;
    let mut ops = Vec::with_capacity(config.num_ops);
    for _ in 0..config.num_ops {
        // op pool order: 0 = RandomAffine, 1 = ColorJitter, 2 = RandomErasing
        let idx = ((rng.next_u64() >> 32) as usize) % 3;
        let child_seed = rng.next_u64();
        match idx {
            0 => {
                let (img, p) = random_affine(out, config.affine, child_seed);
                out = img;
                ops.push(AppliedAugment::RandomAffine(p));
            }
            1 => {
                let (img, p) = color_jitter(out, config.color, child_seed);
                out = img;
                ops.push(AppliedAugment::ColorJitter(p));
            }
            _ => {
                let (img, r) = random_erasing(out, config.erasing, child_seed);
                out = img;
                ops.push(AppliedAugment::RandomErasing(r));
            }
        }
    }
    RandAugmentResult { image: out, ops }
}
