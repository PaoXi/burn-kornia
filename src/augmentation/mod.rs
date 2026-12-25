//! Seeded, deterministic augmentations and label-aware helpers.
//!
//! All augmentations are driven by a deterministic SplitMix64 RNG in the internal `rng`
//! module and return the sampled parameters so callers can replay or use them for label
//! transforms.

mod color_jitter;
mod labels;
mod mix;
mod rand_augment;
mod random_affine;
mod random_elastic;
mod random_erasing;
mod random_gaussian_blur;
mod random_noise;
mod random_perspective;
mod random_resized_crop;
mod random_thin_plate_spline;
mod rng;

pub use color_jitter::{color_jitter, ColorJitterConfig, ColorJitterParams};
pub use labels::{transform_bboxes, transform_keypoints, transform_mask, AffineParams, BBox};
pub use mix::{random_cutmix, random_mixup, CutMixParams, MixConfig, MixUpParams};
pub use rand_augment::{rand_augment, AppliedAugment, RandAugmentConfig, RandAugmentResult};
pub use random_affine::{random_affine, RandomAffineConfig, RandomAffineParams};
pub use random_elastic::random_elastic_transform;
pub use random_erasing::{random_erasing, EraseRegion, RandomErasingConfig};
pub use random_gaussian_blur::{random_gaussian_blur, RandomGaussianBlurConfig};
pub use random_noise::{random_gaussian_noise, GaussianNoiseConfig};
pub use random_perspective::{
    random_perspective, RandomPerspectiveConfig, RandomPerspectiveParams,
};
pub use random_resized_crop::{
    random_resized_crop, RandomResizedCropConfig, RandomResizedCropParams,
};
pub use random_thin_plate_spline::{
    random_thin_plate_spline, RandomThinPlateSplineConfig, RandomThinPlateSplineParams,
};
