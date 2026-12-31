# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- The depth demo in the browser and the `depth_from_photos` example also work with three photos of
  your own. They first find out how the camera moved, then try many depths for each pixel, and
  improve the best ones with gradient descent.
- The depth demo in the browser can save the scene as a 3D file (`.glb`), for example for Blender.

### Changed

- `warp_frame_depth`: the gradient of the motion is much faster on GPUs.

### Fixed

- About 1 in 430 random scenes of the depth demo had a broken pixel, and nothing was learned.

## [0.4.0] - 2026-12-28

### Added

- `bilateral_blur`: smooths an image but keeps its edges sharp.
- `pyrdown` and `build_pyramid`: an image at half, quarter, ... resolution.
- `random_thin_plate_spline`: a smooth random deformation, made by moving five points.
- `register_images` and `register_images_async`: find the transform that lines up two images.
- `random_gaussian_blur`: blurs each image with a probability and its own random strength.

## [0.3.0] - 2026-12-23

### Added

- `depth_to_3d` and `warp_frame_depth`: rebuild one camera view from another with a depth map.
- `random_resized_crop`: a random crop per image, resized to a fixed size.
- `AffineParams`: a trait for the parameters that `transform_bboxes`, `transform_keypoints` and
  `transform_mask` accept, so that labels can follow a crop or your own affine warp.
- `canny_async` and `get_tps_transform_async`, which also work in a browser.
- Example `depth_from_photos`: learns a depth map from three views, without depth labels. It
  also runs in the browser, where the photo turns into 3D while it learns.

### Fixed

- `remap` on WGPU and CUDA gave a wrong image, without an error, when the grid came from `permute`
  (for example from a `[N, 2, H, W]` flow) and the device had no autodiff, as in inference. This
  works around a bug in Burn 0.22.1.

## [0.2.0] - 2026-12-22

### Added

- `get_perspective_transform`: homography from four point pairs, with gradients to the points.
- `random_perspective`: seeded perspective distortion, matching Kornia's `RandomPerspective`.
- Browser demo in `web/`, running on WebGPU.
- Example `stn_mnist`: a Spatial Transformer Network trained on rotated digits.
- Thin-plate splines: `get_tps_transform`, `warp_points_tps` and `warp_image_tps`.
- `elastic_transform2d`, and `random_elastic_transform` with a seed.
- `canny` edge detection, with a differentiable gradient magnitude.
- `random_mixup` and `random_cutmix`, which return each image's partner and label weight.
- `total_variation` and `depth_smoothness_loss`.
- `unsharp_mask`, and `resize_antialiased` for shrinking images without aliasing.
- `random_gaussian_noise`.

### Changed

- `ssim`, `ms_ssim`, `photometric_loss` and `gaussian_blur2d` filter in two one-dimensional passes.
- **Breaking:** `random_affine`, `color_jitter`, `random_erasing` and `rand_augment` draw separate
  parameters for each image and return them as a `Vec` with one entry per image. Set the new
  `same_on_batch` config field for the previous behaviour. The first image of a batch keeps the
  parameters it had in 0.1.0 for the same seed.
- **Breaking:** `transform_mask` takes a slice with the parameters of each mask.
  `transform_bboxes` and `transform_keypoints` still work on one image at a time.

## [0.1.0] - 2026-12-22

First public version.

- Geometry: `warp_affine`, `warp_perspective`, `remap`, `resize`, `crop`, `flip`, `rot90`.
- Filters: `gaussian_blur2d`, `sobel`, `laplacian`, `rgb_to_gray`.
- Losses and metrics: `ssim`, `ssim_map`, `ms_ssim`, `charbonnier`, `photometric_loss`, `psnr`.
- Seeded augmentations: `random_affine`, `color_jitter`, `random_erasing`, `rand_augment`, with
  `transform_bboxes`, `transform_keypoints` and `transform_mask` for labels.
- Output and gradient tests against PyTorch 2.16 and Kornia 0.9.2.
- `straighten` example: learns a perspective transform and writes the animation.
