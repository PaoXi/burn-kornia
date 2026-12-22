//! Seeded, deterministic augmentations and label-aware helpers (Phase 2).
//!
//! All augmentations are driven by a deterministic SplitMix64 RNG in the internal `rng`
//! module and return the sampled parameters so callers can replay or use them for label
//! transforms.

pub mod color_jitter;
pub mod labels;
pub mod rand_augment;
pub mod random_affine;
pub mod random_erasing;
pub(crate) mod rng;

pub use color_jitter::{color_jitter, ColorJitterConfig, ColorJitterParams};
pub use labels::{transform_bboxes, transform_keypoints, transform_mask, BBox};
pub use rand_augment::{
    rand_augment, AppliedAugment, AugmentOp, RandAugmentConfig, RandAugmentResult,
};
pub use random_affine::{random_affine, RandomAffineConfig, RandomAffineParams};
pub use random_erasing::{random_erasing, EraseRegion, RandomErasingConfig};
