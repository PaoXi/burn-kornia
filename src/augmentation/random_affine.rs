//! Seeded random affine augmentation.

use crate::augmentation::rng::Rng;
use crate::ops::warp_affine;
use crate::types::{Interpolation, PaddingMode, WarpOptions};
use burn::tensor::{Tensor, TensorData};

/// Configuration for [`random_affine`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RandomAffineConfig {
    /// Minimum/maximum rotation in degrees, positive clockwise (default `(-15.0, 15.0)`).
    pub degrees: (f32, f32),
    /// Maximum absolute translation in x and y, as a fraction of the image width and height
    /// (`>= 0`, default `(0.1, 0.1)`).
    pub translate: (f32, f32),
    /// Minimum/maximum uniform scale factor; values above 1 enlarge the content
    /// (`0 < min <= max`, default `(0.9, 1.1)`).
    pub scale: (f32, f32),
    /// Out-of-bounds padding mode passed to the warp (default [`PaddingMode::Zeros`]).
    pub padding: PaddingMode,
    /// Interpolation passed to the warp (default [`Interpolation::Bilinear`]; use
    /// `Bilinear` for autodiff).
    pub interpolation: Interpolation,
    /// `align_corners` convention passed to the warp (default `false`).
    pub align_corners: bool,
}

impl Default for RandomAffineConfig {
    fn default() -> Self {
        Self {
            degrees: (-15.0, 15.0),
            translate: (0.1, 0.1),
            scale: (0.9, 1.1),
            padding: PaddingMode::Zeros,
            interpolation: Interpolation::Bilinear,
            align_corners: false,
        }
    }
}

/// Parameters sampled by [`random_affine`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RandomAffineParams {
    /// Sampled rotation in degrees, positive clockwise.
    pub angle_deg: f32,
    /// Sampled x translation as a fraction of the image width, positive to the right.
    pub translate_x: f32,
    /// Sampled y translation as a fraction of the image height, positive downwards.
    pub translate_y: f32,
    /// Sampled uniform scale factor; above 1 enlarges the content.
    pub scale: f32,
    /// Affine matrix mapping normalized output coordinates to normalized input coordinates,
    /// in row-major form `[[a00, a01, a02], [a10, a11, a12]]`.
    pub matrix: [[f32; 3]; 2],
    /// `align_corners` convention that `matrix` was built for.
    pub align_corners: bool,
}

impl RandomAffineParams {
    /// Inverse affine matrix mapping normalized input coordinates to normalized output
    /// coordinates.
    ///
    /// For `M = [[a00, a01, a02], [a10, a11, a12]]` with `det = a00*a11 - a01*a10`,
    /// the inverse linear part is `(1/det) * [[a11, -a01], [-a10, a00]]` and the inverse
    /// translation is `-L_inv * [a02, a12]`.
    ///
    /// # Panics
    /// Panics if the linear part is singular (`|det| < 1e-12`).
    pub fn inverse(&self) -> [[f32; 3]; 2] {
        let a00 = self.matrix[0][0];
        let a01 = self.matrix[0][1];
        let a02 = self.matrix[0][2];
        let a10 = self.matrix[1][0];
        let a11 = self.matrix[1][1];
        let a12 = self.matrix[1][2];
        let det = a00 * a11 - a01 * a10;
        assert!(
            det.abs() >= 1e-12,
            "RandomAffineParams::inverse: singular affine matrix (det={det})"
        );
        let inv_det = 1.0 / det;
        let i00 = a11 * inv_det;
        let i01 = -a01 * inv_det;
        let i10 = -a10 * inv_det;
        let i11 = a00 * inv_det;
        let i02 = -(i00 * a02 + i01 * a12);
        let i12 = -(i10 * a02 + i11 * a12);
        [[i00, i01, i02], [i10, i11, i12]]
    }
}

/// Validate an image and [`RandomAffineConfig`], panicking with `func` and the reason.
fn validate(image: &Tensor<4>, config: &RandomAffineConfig, func: &str) {
    let [n, c, h, w] = image.dims();
    assert!(
        n > 0 && c > 0 && h > 0 && w > 0,
        "{func}: image dims [N,C,H,W] must all be > 0, got [{n},{c},{h},{w}]"
    );
    let (dmin, dmax) = config.degrees;
    let (tmax_x, tmax_y) = config.translate;
    let (smin, smax) = config.scale;
    assert!(
        dmin.is_finite() && dmax.is_finite(),
        "{func}: degrees must be finite, got ({dmin}, {dmax})"
    );
    assert!(
        dmin <= dmax,
        "{func}: degrees min must be <= max, got ({dmin}, {dmax})"
    );
    assert!(
        tmax_x.is_finite() && tmax_y.is_finite(),
        "{func}: translate must be finite, got ({tmax_x}, {tmax_y})"
    );
    assert!(
        tmax_x >= 0.0 && tmax_y >= 0.0,
        "{func}: translate maximums must be >= 0, got ({tmax_x}, {tmax_y})"
    );
    assert!(
        smin.is_finite() && smax.is_finite(),
        "{func}: scale must be finite, got ({smin}, {smax})"
    );
    assert!(
        smin > 0.0 && smin <= smax,
        "{func}: scale must satisfy 0 < min <= max, got ({smin}, {smax})"
    );
}

/// Half the pixel distance that normalized coordinates `[-1, 1]` span along an axis.
pub(crate) fn half_extent(size: usize, align_corners: bool) -> f32 {
    if align_corners {
        (size.max(2) - 1) as f32 / 2.0
    } else {
        size as f32 / 2.0
    }
}

/// Output-to-input matrix, in normalized coordinates, that rotates, scales and shifts the
/// content rigidly in pixels.
fn sampling_matrix(
    (h, w): (usize, usize),
    angle_deg: f32,
    (translate_x, translate_y): (f32, f32),
    scale: f32,
    align_corners: bool,
) -> [[f32; 3]; 2] {
    let (hw, hh) = (half_extent(w, align_corners), half_extent(h, align_corners));
    let (s, c) = angle_deg.to_radians().sin_cos();
    let (tx, ty) = (translate_x * w as f32 / hw, translate_y * h as f32 / hh);
    let (a00, a01) = (c / scale, s / scale * hh / hw);
    let (a10, a11) = (-s / scale * hw / hh, c / scale);
    [
        [a00, a01, -(a00 * tx + a01 * ty)],
        [a10, a11, -(a10 * tx + a11 * ty)],
    ]
}

/// Build a `[N, 2, 3]` tensor repeating `matrix` for every batch element on `device`.
pub(crate) fn repeated_affine_tensor(
    matrix: [[f32; 3]; 2],
    n: usize,
    device: &burn::tensor::Device,
) -> Tensor<3> {
    let mut data = Vec::with_capacity(n * 6);
    for _ in 0..n {
        data.extend_from_slice(&matrix[0]);
        data.extend_from_slice(&matrix[1]);
    }
    Tensor::from_data(TensorData::new(data, [n, 2, 3]), device)
}

/// Apply a seeded random affine warp, returning the augmented image and sampled parameters.
///
/// Draws are taken in the fixed order `angle_deg`, `translate_x`, `translate_y`, `scale`
/// from a deterministic SplitMix64 `Rng` seeded with `seed`:
/// - `angle_deg = range(degrees.0, degrees.1)`
/// - `translate_x = range(-translate.0, translate.0)`
/// - `translate_y = range(-translate.1, translate.1)`
/// - `scale = range(scale.0, scale.1)`
///
/// The content is scaled and rotated around the image center, then shifted, with the same
/// meaning as in Kornia's `RandomAffine`: positive angles turn clockwise, scales above 1
/// enlarge, and positive translations move right and down. This happens in pixel space, so
/// non-square images are not sheared. [`RandomAffineParams::matrix`] holds the matching
/// warp matrix. Every image in the batch gets the same transform. The output has the same `[N, C, H, W]` shape as the input
/// and is differentiable with respect to the image; the sampled parameters are host
/// constants.
///
/// # Panics
/// Panics if any image dimension is zero, if any config range endpoint is non-finite, if
/// `degrees.0 > degrees.1`, if either `translate` maximum is negative, or if
/// `scale.0 <= 0` or `scale.0 > scale.1`.
pub fn random_affine(
    image: Tensor<4>,
    config: RandomAffineConfig,
    seed: u64,
) -> (Tensor<4>, RandomAffineParams) {
    validate(&image, &config, "random_affine");
    let [n, _c, h, w] = image.dims();

    let mut rng = Rng::new(seed);
    let angle_deg = rng.range(config.degrees.0, config.degrees.1);
    let translate_x = rng.range(-config.translate.0, config.translate.0);
    let translate_y = rng.range(-config.translate.1, config.translate.1);
    let scale = rng.range(config.scale.0, config.scale.1);

    let matrix = sampling_matrix(
        (h, w),
        angle_deg,
        (translate_x, translate_y),
        scale,
        config.align_corners,
    );

    let device = image.device();
    let affine = repeated_affine_tensor(matrix, n, &device);
    let options = WarpOptions {
        interpolation: config.interpolation,
        padding: config.padding,
        align_corners: config.align_corners,
    };
    let out = warp_affine(image, affine, (h, w), options);

    (
        out,
        RandomAffineParams {
            angle_deg,
            translate_x,
            translate_y,
            scale,
            matrix,
            align_corners: config.align_corners,
        },
    )
}
