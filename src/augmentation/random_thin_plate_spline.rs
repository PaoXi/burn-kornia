//! Seeded random thin-plate spline augmentation.

use crate::augmentation::rng::{sample_batch, Rng};
use crate::ops::{host_tps_transform, warp_image_tps};
use crate::types::{Interpolation, PaddingMode, WarpOptions};
use burn::tensor::{Tensor, TensorData};

/// The four corners and the center, in normalized coordinates, in Kornia's order.
const POINTS: [[f32; 2]; 5] = [
    [-1.0, -1.0],
    [-1.0, 1.0],
    [1.0, -1.0],
    [1.0, 1.0],
    [0.0, 0.0],
];

/// Configuration for [`random_thin_plate_spline`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RandomThinPlateSplineConfig {
    /// How far each point can move along each axis, in `[0, 0.5]` (default `0.2`). The image is 2
    /// wide and 2 high in these units.
    pub scale: f32,
    /// Out-of-bounds padding mode passed to the warp (default [`PaddingMode::Zeros`]).
    pub padding: PaddingMode,
    /// Interpolation passed to the warp (default [`Interpolation::Bilinear`]; use
    /// `Bilinear` for autodiff).
    pub interpolation: Interpolation,
    /// `align_corners` convention passed to the warp (default `false`).
    pub align_corners: bool,
    /// Apply the first image's parameters to the whole batch (default `false`: each image
    /// gets its own).
    pub same_on_batch: bool,
}

impl Default for RandomThinPlateSplineConfig {
    fn default() -> Self {
        Self {
            scale: 0.2,
            padding: PaddingMode::Zeros,
            interpolation: Interpolation::Bilinear,
            align_corners: false,
            same_on_batch: false,
        }
    }
}

/// Parameters sampled by [`random_thin_plate_spline`] for one image: five points as `(x, y)` in
/// normalized coordinates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RandomThinPlateSplineParams {
    /// The points before the deformation: top left, bottom left, top right and bottom right corner,
    /// then the center. The same for every image.
    pub points_src: [[f32; 2]; 5],
    /// Where the content at these points ends up.
    pub points_dst: [[f32; 2]; 5],
}

/// Apply a seeded random smooth deformation, returning the augmented batch and the parameters
/// sampled for each image.
///
/// The four corners and the center of the image move by random amounts and the content follows, as
/// in Kornia's `RandomThinPlateSpline`. For each image in turn, a deterministic SplitMix64 `Rng`
/// seeded with `seed` draws the x and y offset of each point, in the order of
/// [`RandomThinPlateSplineParams::points_src`], each uniform in `[-scale, scale)`.
///
/// The output has the same `[N, C, H, W]` shape as the input and is differentiable with
/// respect to the image; the sampled parameters are host constants. The returned `Vec` has
/// `N` entries, also when `same_on_batch` is set.
///
/// # Panics
/// Panics if any image dimension is zero or if `scale` is outside `[0, 0.5]`. A larger scale could
/// move the center onto a corner.
///
/// # Example
/// Deform a mask in the same way as its image:
///
/// ```
/// use burn::tensor::{Device, Tensor};
/// use burn_kornia::{
///     get_tps_transform, random_thin_plate_spline, warp_image_tps, RandomThinPlateSplineConfig,
///     WarpOptions,
/// };
///
/// let device = Device::flex();
/// let image = Tensor::<4>::ones([1, 3, 32, 32], &device);
/// let mask = Tensor::<4>::ones([1, 1, 32, 32], &device);
/// let config = RandomThinPlateSplineConfig::default();
/// let (image, params) = random_thin_plate_spline(image, config, 42);
///
/// let src = Tensor::<3>::from_floats([params[0].points_src], &device);
/// let dst = Tensor::<3>::from_floats([params[0].points_dst], &device);
/// let (kernel, affine) = get_tps_transform(dst.clone(), src);
/// let mask = warp_image_tps(mask, dst, kernel, affine, (32, 32), WarpOptions::default());
/// # let difference = (image.slice_dim(1, 0..1) - mask).abs().max().into_data();
/// # assert!(difference.try_to_vec::<f32>().unwrap()[0] < 1e-4);
/// ```
pub fn random_thin_plate_spline(
    image: Tensor<4>,
    config: RandomThinPlateSplineConfig,
    seed: u64,
) -> (Tensor<4>, Vec<RandomThinPlateSplineParams>) {
    let [n, c, h, w] = image.dims();
    assert!(
        n > 0 && c > 0 && h > 0 && w > 0,
        "random_thin_plate_spline: image dims [N,C,H,W] must all be > 0, got [{n},{c},{h},{w}]"
    );
    let scale = config.scale;
    assert!(
        (0.0..=0.5).contains(&scale),
        "random_thin_plate_spline: scale must be in [0, 0.5], got {scale}"
    );

    let mut rng = Rng::new(seed);
    let params = sample_batch(n, config.same_on_batch, || RandomThinPlateSplineParams {
        points_src: POINTS,
        points_dst: POINTS.map(|point| point.map(|v| v + rng.range(-scale, scale))),
    });

    // The warp looks up where each output pixel comes from, so fit from the moved points back.
    let weights: Vec<f32> = params
        .iter()
        .flat_map(|p| host_tps_transform(&p.points_dst, &p.points_src))
        .collect();
    let centers = params.iter().flat_map(|p| p.points_dst.concat()).collect();
    let tensor = |data: Vec<f32>, rows| {
        Tensor::<3>::from_data(TensorData::new(data, [n, rows, 2]), &image.device())
    };
    let (weights, centers) = (tensor(weights, 8), tensor(centers, 5));
    let (kernel, affine) = (
        weights.clone().slice_dim(1, 0..5),
        weights.slice_dim(1, 5..8),
    );
    let options = WarpOptions {
        interpolation: config.interpolation,
        padding: config.padding,
        align_corners: config.align_corners,
    };
    let out = warp_image_tps(image, centers, kernel, affine, (h, w), options);
    (out, params)
}
