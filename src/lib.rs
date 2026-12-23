#![doc = include_str!("../README.md")]
#![warn(missing_docs)]

pub mod augmentation;
pub mod losses;
pub mod ops;
mod types;

pub use augmentation::{
    color_jitter, rand_augment, random_affine, random_cutmix, random_elastic_transform,
    random_erasing, random_gaussian_noise, random_mixup, random_perspective, transform_bboxes,
    transform_keypoints, transform_mask, AppliedAugment, BBox, ColorJitterConfig,
    ColorJitterParams, CutMixParams, EraseRegion, GaussianNoiseConfig, MixConfig, MixUpParams,
    RandAugmentConfig, RandAugmentResult, RandomAffineConfig, RandomAffineParams,
    RandomErasingConfig, RandomPerspectiveConfig, RandomPerspectiveParams,
};
pub use losses::{
    charbonnier, depth_smoothness_loss, ms_ssim, photometric_loss, psnr, ssim, ssim_map,
    total_variation, PhotometricLossConfig, Reduction,
};
pub use ops::{
    canny, crop, depth_to_3d, elastic_transform2d, flip, gaussian_blur2d,
    get_perspective_transform, get_tps_transform, laplacian, remap, resize, resize_antialiased,
    rgb_to_gray, rot90, sobel, unsharp_mask, warp_affine, warp_frame_depth, warp_image_tps,
    warp_perspective, warp_points_tps, CannyOptions, ElasticOptions,
};
pub use types::{FlipAxis, Interpolation, PaddingMode, WarpOptions};
