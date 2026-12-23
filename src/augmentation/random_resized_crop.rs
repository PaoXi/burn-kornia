//! Seeded random crop, resized to a fixed size.

use crate::augmentation::labels::AffineParams;
use crate::augmentation::rng::{sample_batch, Rng};
use crate::types::{Interpolation, WarpOptions};
use burn::tensor::{Tensor, TensorData};

/// Configuration for [`random_resized_crop`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RandomResizedCropConfig {
    /// Minimum/maximum area of the crop, as a fraction of the image area
    /// (`0 < min <= max <= 1`, default `(0.08, 1.0)`).
    pub scale: (f32, f32),
    /// Minimum/maximum width of the crop divided by its height (`0 < min <= max`, default
    /// `(3/4, 4/3)`).
    pub ratio: (f32, f32),
    /// Interpolation used for resizing (default [`Interpolation::Bilinear`]; use `Bilinear`
    /// for autodiff).
    pub interpolation: Interpolation,
    /// Apply the first image's crop to the whole batch (default `false`: each image gets its
    /// own).
    pub same_on_batch: bool,
}

impl Default for RandomResizedCropConfig {
    fn default() -> Self {
        Self {
            scale: (0.08, 1.0),
            ratio: (3.0 / 4.0, 4.0 / 3.0),
            interpolation: Interpolation::Bilinear,
            same_on_batch: false,
        }
    }
}

/// The crop that [`random_resized_crop`] sampled for one image.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RandomResizedCropParams {
    /// First row of the crop.
    pub top: usize,
    /// First column of the crop.
    pub left: usize,
    /// Number of rows in the crop.
    pub height: usize,
    /// Number of columns in the crop.
    pub width: usize,
    /// Affine matrix mapping normalized output coordinates to normalized input coordinates,
    /// for `align_corners = false`. Works for any output size.
    pub matrix: [[f32; 3]; 2],
}

impl AffineParams for RandomResizedCropParams {
    fn matrix(&self) -> [[f32; 3]; 2] {
        self.matrix
    }

    fn align_corners(&self) -> bool {
        false
    }
}

/// Crop a random part of each image and resize it to `out_hw`, returning the new batch and the
/// crop sampled for each image.
///
/// This is the usual augmentation for training image classifiers, with the same sampling as
/// Kornia's and torchvision's `RandomResizedCrop`. For each image in turn, a deterministic
/// SplitMix64 `Rng` seeded with `seed` draws an area from `scale` and, uniformly in its
/// logarithm, a shape from `ratio`. The first of up to 10 such crops that fits into the image is
/// used. If none fits, it is the largest crop with a shape in `ratio`. The position is drawn
/// last, uniformly over all whole pixels.
///
/// The result is the same as [`crop`](crate::crop) followed by [`resize`](crate::resize) with
/// `align_corners = false`, for a different crop per image: pixels outside of the crop are never
/// read. As with `resize`, shrinking by more than a factor of 2 skips pixels.
///
/// Boxes, keypoints and masks follow the crop with
/// [`transform_bboxes`](crate::transform_bboxes),
/// [`transform_keypoints`](crate::transform_keypoints) and
/// [`transform_mask`](crate::transform_mask).
///
/// The output has shape `[N, C, out_h, out_w]` and is differentiable with respect to the image;
/// the sampled crops are host constants. The returned `Vec` has `N` entries, also when
/// `same_on_batch` is set.
///
/// # Panics
/// Panics if any image or output dimension is zero, if `scale` does not satisfy
/// `0 < min <= max <= 1`, or if `ratio` is not finite with `0 < min <= max`.
///
/// # Example
/// ```
/// use burn::tensor::{Device, Distribution, Tensor};
/// use burn_kornia::{random_resized_crop, transform_keypoints, RandomResizedCropConfig};
///
/// let device = Device::flex();
/// let images = Tensor::<4>::random([8, 3, 60, 80], Distribution::Default, &device);
/// let (out, crops) =
///     random_resized_crop(images, (32, 32), RandomResizedCropConfig::default(), 7);
/// assert_eq!(out.dims(), [8, 3, 32, 32]);
///
/// // The top left corner of the first crop is now the top left corner of the first image.
/// let corner = [crops[0].left as f32, crops[0].top as f32];
/// let moved = transform_keypoints(&[corner], &crops[0], (60, 80), (32, 32));
/// assert!(moved[0][0].abs() < 1e-3 && moved[0][1].abs() < 1e-3);
/// ```
pub fn random_resized_crop(
    image: Tensor<4>,
    out_hw: (usize, usize),
    config: RandomResizedCropConfig,
    seed: u64,
) -> (Tensor<4>, Vec<RandomResizedCropParams>) {
    let [n, c, h, w] = image.dims();
    assert!(
        n > 0 && c > 0 && h > 0 && w > 0,
        "random_resized_crop: image dims [N,C,H,W] must all be > 0, got [{n},{c},{h},{w}]"
    );
    assert!(
        out_hw.0 > 0 && out_hw.1 > 0,
        "random_resized_crop: out_hw must have both dimensions > 0, got {out_hw:?}"
    );
    let (scale, ratio) = (config.scale, config.ratio);
    assert!(
        scale.0 > 0.0 && scale.0 <= scale.1 && scale.1 <= 1.0,
        "random_resized_crop: scale must satisfy 0 < min <= max <= 1, got {scale:?}"
    );
    assert!(
        ratio.0 > 0.0 && ratio.0 <= ratio.1 && ratio.1.is_finite(),
        "random_resized_crop: ratio must be finite with 0 < min <= max, got {ratio:?}"
    );

    let mut rng = Rng::new(seed);
    let params = sample_batch(n, config.same_on_batch, || {
        sample_crop(&mut rng, &config, (h, w))
    });

    // One row of x and one column of y per image are enough: the crops are axis-aligned.
    let device = image.device();
    let axis = |out: usize, size: usize, crop: fn(&RandomResizedCropParams) -> (usize, usize)| {
        let coordinates: Vec<f32> = params
            .iter()
            .flat_map(|p| sample_positions(crop(p), size, out))
            .collect();
        TensorData::new(coordinates, [n, out])
    };
    let (out_h, out_w) = out_hw;
    let x = Tensor::<2>::from_data(axis(out_w, w, |p| (p.left, p.width)), &device);
    let y = Tensor::<2>::from_data(axis(out_h, h, |p| (p.top, p.height)), &device);
    let grid = Tensor::cat(
        vec![
            x.reshape([n, 1, out_w, 1]).expand([n, out_h, out_w, 1]),
            y.reshape([n, out_h, 1, 1]).expand([n, out_h, out_w, 1]),
        ],
        3,
    );
    let options = WarpOptions::new().with_interpolation(config.interpolation);
    let out = image.grid_sample_2d(grid, options.to_burn_options());
    (out, params)
}

/// Normalized input coordinate of each output pixel along one axis, for a crop given as
/// `(start, length)`.
fn sample_positions(
    (start, length): (usize, usize),
    size: usize,
    out: usize,
) -> impl Iterator<Item = f32> {
    let (start, length, size) = (start as f64, length as f64, size as f64);
    (0..out).map(move |i| {
        let inside = (i as f64 + 0.5) * length / out as f64;
        // Between the centers of the first and the last pixel of the crop, so that bilinear
        // sampling does not mix in the pixels next to it.
        let position = start + inside.clamp(0.5, length - 0.5);
        (2.0 * position / size - 1.0) as f32
    })
}

fn sample_crop(
    rng: &mut Rng,
    config: &RandomResizedCropConfig,
    (h, w): (usize, usize),
) -> RandomResizedCropParams {
    let (min, max) = (config.ratio.0 as f64, config.ratio.1 as f64);
    let (width, height) = (0..10)
        .find_map(|_| {
            let area = rng.range(config.scale.0, config.scale.1) as f64 * (h * w) as f64;
            let ratio = (rng.range(min.ln() as f32, max.ln() as f32) as f64).exp();
            let width = (area * ratio).sqrt().round_ties_even() as usize;
            let height = (area / ratio).sqrt().round_ties_even() as usize;
            let fits = (1..=w).contains(&width) && (1..=h).contains(&height);
            fits.then_some((width, height))
        })
        .unwrap_or_else(|| {
            let image_ratio = w as f64 / h as f64;
            if image_ratio < min {
                (w, ((w as f64 / min).round_ties_even() as usize).clamp(1, h))
            } else if image_ratio > max {
                (((h as f64 * max).round_ties_even() as usize).clamp(1, w), h)
            } else {
                (w, h)
            }
        });
    let left = rng.below(w - width + 1);
    let top = rng.below(h - height + 1);

    // From [-1, 1] over the crop to [-1, 1] over the image.
    let axis = |start: usize, length: usize, size: usize| {
        let shift = (2 * start + length) as f64 / size as f64 - 1.0;
        ((length as f64 / size as f64) as f32, shift as f32)
    };
    let (scale_x, shift_x) = axis(left, width, w);
    let (scale_y, shift_y) = axis(top, height, h);
    RandomResizedCropParams {
        top,
        left,
        height,
        width,
        matrix: [[scale_x, 0.0, shift_x], [0.0, scale_y, shift_y]],
    }
}
