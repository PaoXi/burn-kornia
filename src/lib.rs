#![doc = include_str!("../README.md")]
#![warn(missing_docs)]

pub mod augmentation;
pub mod losses;
pub mod ops;
mod types;

pub use augmentation::{
    color_jitter, rand_augment, random_affine, random_cutmix, random_elastic_transform,
    random_erasing, random_mixup, random_perspective, transform_bboxes, transform_keypoints,
    transform_mask, AppliedAugment, BBox, ColorJitterConfig, ColorJitterParams, CutMixParams,
    EraseRegion, MixConfig, MixUpParams, RandAugmentConfig, RandAugmentResult, RandomAffineConfig,
    RandomAffineParams, RandomErasingConfig, RandomPerspectiveConfig, RandomPerspectiveParams,
};
pub use losses::{
    charbonnier, ms_ssim, photometric_loss, psnr, ssim, ssim_map, PhotometricLossConfig,
};
pub use ops::{
    canny, crop, elastic_transform2d, flip, gaussian_blur2d, get_perspective_transform,
    get_tps_transform, laplacian, remap, resize, rgb_to_gray, rot90, sobel, warp_affine,
    warp_image_tps, warp_perspective, warp_points_tps, CannyOptions, ElasticOptions,
};
pub use types::{FlipAxis, Interpolation, PaddingMode, WarpOptions};
