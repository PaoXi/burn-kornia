#![doc = include_str!("../README.md")]
#![warn(missing_docs)]

pub mod augmentation;
pub mod losses;
pub mod ops;
mod types;

pub use augmentation::{
    color_jitter, rand_augment, random_affine, random_cutmix, random_elastic_transform,
    random_erasing, random_gaussian_blur, random_gaussian_noise, random_mixup, random_perspective,
    random_resized_crop, random_thin_plate_spline, transform_bboxes, transform_keypoints,
    transform_mask, AffineParams, AppliedAugment, BBox, ColorJitterConfig, ColorJitterParams,
    CutMixParams, EraseRegion, GaussianNoiseConfig, MixConfig, MixUpParams, RandAugmentConfig,
    RandAugmentResult, RandomAffineConfig, RandomAffineParams, RandomErasingConfig,
    RandomGaussianBlurConfig, RandomPerspectiveConfig, RandomPerspectiveParams,
    RandomResizedCropConfig, RandomResizedCropParams, RandomThinPlateSplineConfig,
    RandomThinPlateSplineParams,
};
pub use losses::{
    charbonnier, depth_smoothness_loss, ms_ssim, photometric_loss, psnr, ssim, ssim_map,
    total_variation, PhotometricLossConfig, Reduction,
};
pub use ops::{
    bilateral_blur, build_pyramid, canny, canny_async, crop, depth_to_3d, elastic_transform2d,
    flip, gaussian_blur2d, get_perspective_transform, get_tps_transform, get_tps_transform_async,
    laplacian, pyrdown, register_images, register_images_async, remap, resize, resize_antialiased,
    rgb_to_gray, rot90, sobel, unsharp_mask, warp_affine, warp_frame_depth, warp_image_tps,
    warp_perspective, warp_points_tps, CannyOptions, ColorDistance, ElasticOptions,
    RegistrationFit, RegistrationModel,
};
pub use types::{FlipAxis, Interpolation, PaddingMode, WarpOptions};
