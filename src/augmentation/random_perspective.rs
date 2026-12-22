//! Seeded random perspective augmentation.

use crate::augmentation::random_affine::half_extent;
use crate::augmentation::rng::{sample_batch, Rng};
use crate::ops::{host_perspective_transform, warp_perspective};
use crate::types::{Interpolation, PaddingMode, WarpOptions};
use burn::tensor::{Tensor, TensorData};

/// Configuration for [`random_perspective`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RandomPerspectiveConfig {
    /// Strength of the distortion in `[0, 1]` (default `0.5`). Each corner moves inwards by
    /// up to this fraction of half the width and height.
    pub distortion_scale: f32,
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

impl Default for RandomPerspectiveConfig {
    fn default() -> Self {
        Self {
            distortion_scale: 0.5,
            padding: PaddingMode::Zeros,
            interpolation: Interpolation::Bilinear,
            align_corners: false,
            same_on_batch: false,
        }
    }
}

/// Parameters sampled by [`random_perspective`] for one image.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RandomPerspectiveParams {
    /// Where the centers of the four corner pixels end up, as `(x, y)` in pixels: top left,
    /// top right, bottom right, bottom left. Pixel centers are at `i + 0.5`.
    pub corners: [[f32; 2]; 4],
    /// Homography mapping normalized output coordinates to normalized input coordinates, as
    /// [`warp_perspective`](crate::warp_perspective) takes it.
    pub matrix: [[f32; 3]; 3],
    /// `align_corners` convention that `matrix` was built for.
    pub align_corners: bool,
}

/// Apply a seeded random perspective distortion, returning the augmented batch and the
/// parameters sampled for each image.
///
/// The four corners of the image move inwards by random amounts and the content follows, as
/// in Kornia's `RandomPerspective` with its default `basic` sampling. For each image in turn,
/// a deterministic SplitMix64 `Rng` seeded with `seed` draws the x and y offset of the top
/// left, top right, bottom right and bottom left corner, each uniform in
/// `[0, distortion_scale * size / 2)`. An axis with a single pixel is not distorted.
///
/// The output has the same `[N, C, H, W]` shape as the input and is differentiable with
/// respect to the image; the sampled parameters are host constants. The returned `Vec` has
/// `N` entries, also when `same_on_batch` is set.
///
/// # Panics
/// Panics if any image dimension is zero or if `distortion_scale` is outside `[0, 1]`.
pub fn random_perspective(
    image: Tensor<4>,
    config: RandomPerspectiveConfig,
    seed: u64,
) -> (Tensor<4>, Vec<RandomPerspectiveParams>) {
    let [n, c, h, w] = image.dims();
    assert!(
        n > 0 && c > 0 && h > 0 && w > 0,
        "random_perspective: image dims [N,C,H,W] must all be > 0, got [{n},{c},{h},{w}]"
    );
    assert!(
        (0.0..=1.0).contains(&config.distortion_scale),
        "random_perspective: distortion_scale must be in [0, 1], got {}",
        config.distortion_scale
    );

    let mut rng = Rng::new(seed);
    let params = sample_batch(n, config.same_on_batch, || {
        sample_corners(&mut rng, &config, (h, w))
    });

    let data: Vec<f32> = params
        .iter()
        .flat_map(|p| p.matrix.into_iter().flatten())
        .collect();
    let matrix = Tensor::from_data(TensorData::new(data, [n, 3, 3]), &image.device());
    let options = WarpOptions {
        interpolation: config.interpolation,
        padding: config.padding,
        align_corners: config.align_corners,
    };
    (warp_perspective(image, matrix, (h, w), options), params)
}

fn sample_corners(
    rng: &mut Rng,
    config: &RandomPerspectiveConfig,
    (h, w): (usize, usize),
) -> RandomPerspectiveParams {
    let size = [w, h];
    // Offset of a corner along an axis; a single pixel still gets a unit extent to map.
    let last = size.map(|s| if s > 1 { s - 1 } else { 1 } as f32);
    let reach = size.map(|s| {
        if s > 1 {
            config.distortion_scale * s as f32 / 2.0
        } else {
            0.0
        }
    });

    let start = [[0.0, 0.0], [last[0], 0.0], last, [0.0, last[1]]];
    let end = start.map(|corner| {
        [0, 1].map(|axis| {
            let offset = rng.next_f32() * reach[axis];
            if corner[axis] == 0.0 {
                offset
            } else {
                corner[axis] - offset
            }
        })
    });

    // Pixel indices to normalized coordinates.
    let normalize = |corners: [[f32; 2]; 4]| {
        corners.map(|p| {
            [0, 1].map(|axis| {
                let center = (size[axis] as f64 - 1.0) / 2.0;
                (p[axis] as f64 - center) / half_extent(size[axis], config.align_corners) as f64
            })
        })
    };
    let matrix = host_perspective_transform(normalize(end), normalize(start));
    RandomPerspectiveParams {
        corners: end.map(|p| p.map(|v| v + 0.5)),
        matrix: matrix.map(|row| row.map(|v| v as f32)),
        align_corners: config.align_corners,
    }
}
