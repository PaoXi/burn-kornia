//! Seeded differentiable random erasing.
//!
//! In each image, a rectangular region is
//! replaced by a constant fill value with probability `p`. The mask is a
//! constant tensor, so the output is differentiable with respect to the input
//! image (gradient `1` outside the erased region, `0` inside it).

use burn::tensor::{Device, Tensor, TensorData};

use crate::augmentation::rng::{sample_batch, Rng};

/// Configuration for [`random_erasing`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RandomErasingConfig {
    /// Probability of erasing, in `[0, 1]`. Default `0.5`.
    pub p: f32,
    /// Erased area fraction range `(min, max)` within `[0, 1]`. Default `(0.02, 0.2)`.
    pub area: (f32, f32),
    /// Width/height aspect ratio range `(min, max)` (positive). Default `(0.3, 3.3)`.
    pub aspect: (f32, f32),
    /// Constant fill value. Default `0.0`.
    pub value: f32,
    /// Apply the first image's parameters to the whole batch (default `false`: each image
    /// gets its own).
    pub same_on_batch: bool,
}

impl Default for RandomErasingConfig {
    fn default() -> Self {
        Self {
            p: 0.5,
            area: (0.02, 0.2),
            aspect: (0.3, 3.3),
            value: 0.0,
            same_on_batch: false,
        }
    }
}

/// Rectangular region erased by [`random_erasing`], in pixel coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EraseRegion {
    /// Top row offset, in `[0, H - height]`.
    pub top: usize,
    /// Left column offset, in `[0, W - width]`.
    pub left: usize,
    /// Region height, in `[1, H]`.
    pub height: usize,
    /// Region width, in `[1, W]`.
    pub width: usize,
}

/// Validate the image and config preconditions, panicking with the function
/// name and a clear reason on any violation.
fn validate(image: &Tensor<4>, config: &RandomErasingConfig) {
    let dims = image.dims();
    assert!(
        dims.iter().all(|&d| d > 0),
        "random_erasing: image dimensions must all be > 0, got shape {dims:?}"
    );
    assert!(
        config.p.is_finite() && (0.0..=1.0).contains(&config.p),
        "random_erasing: p must be finite and in [0, 1], got {}",
        config.p
    );
    let (amin, amax) = config.area;
    assert!(
        amin.is_finite() && amax.is_finite() && 0.0 <= amin && amin <= amax && amax <= 1.0,
        "random_erasing: area must be finite with 0 <= min <= max <= 1, got ({amin}, {amax})"
    );
    let (rmin, rmax) = config.aspect;
    assert!(
        rmin.is_finite() && rmax.is_finite() && rmin > 0.0 && rmin <= rmax,
        "random_erasing: aspect must be finite with 0 < min <= max, got ({rmin}, {rmax})"
    );
    assert!(
        config.value.is_finite(),
        "random_erasing: value must be finite, got {}",
        config.value
    );
}

/// Apply seeded random erasing to an `[N, C, H, W]` image tensor, returning the erased region
/// of each image, or `None` where it was left unchanged.
///
/// Returns the augmented image and the erased pixel region, if any.
///
/// # Semantics
/// A fresh `Rng` is created from `seed`. The draw order is fixed:
/// 1. `u = next_f32()`. If `u >= p`, the image is left unchanged, with no
///    further draws.
/// 2. `frac = range(area.0, area.1)`, `ratio = range(aspect.0, aspect.1)`.
/// 3. `target_area = frac * H * W`;
///    `h = round(sqrt(target_area / ratio))`, `w = round(sqrt(target_area * ratio))`,
///    each clamped to `[1, H]` / `[1, W]`.
/// 4. `top = floor((H - h + 1) * next_f32())`, clamped to `[0, H - h]`;
///    `left = floor((W - w + 1) * next_f32())`, clamped to `[0, W - w]`.
///
/// The erased rectangle is `[top, top + height) x [left, left + width)` across
/// all `C` channels. The fill is computed with tensor ops as
/// `image * mask + (1 - mask) * value`, where `mask` is a constant `[N, 1, H, W]`
/// tensor (ones outside, zeros inside) broadcast to `[N, C, H, W]` on
/// `image.device()`. It is differentiable with respect to `image`: the gradient
/// is `1` outside the erased region and `0` inside.
///
/// The same `seed` yields the same regions and output. The returned `Vec` has `N` entries,
/// also when `same_on_batch` is set.
///
/// # Panics
/// Panics with `random_erasing:` prefix if:
/// - any image dimension is `0`;
/// - `p` is non-finite or outside `[0, 1]`;
/// - `area` endpoints are non-finite, negative, or violate `min <= max <= 1`;
/// - `aspect` endpoints are non-finite, non-positive, or violate `min <= max`;
/// - `value` is non-finite.
pub fn random_erasing(
    image: Tensor<4>,
    config: RandomErasingConfig,
    seed: u64,
) -> (Tensor<4>, Vec<Option<EraseRegion>>) {
    validate(&image, &config);

    let [n, c, h_img, w_img] = image.dims();
    let mut rng = Rng::new(seed);

    let regions = sample_batch(n, config.same_on_batch, || {
        sample_region(&mut rng, &config, h_img, w_img)
    });
    if regions.iter().all(Option::is_none) {
        return (image, regions);
    }

    // Constant [N, 1, H, W] mask: 1 outside the region, 0 inside.
    let mut mask = vec![1.0f32; n * h_img * w_img];
    for (i, region) in regions.iter().enumerate() {
        let Some(r) = region else { continue };
        for row in r.top..r.top + r.height {
            let start = (i * h_img + row) * w_img + r.left;
            mask[start..start + r.width].fill(0.0);
        }
    }
    let device: Device = image.device();
    let mask = Tensor::<4>::from_data(TensorData::new(mask, [n, 1, h_img, w_img]), &device)
        .expand([n, c, h_img, w_img]);

    let filled = mask.clone().neg().add_scalar(1.0).mul_scalar(config.value);
    (image.mul(mask).add(filled), regions)
}

/// Draw the region to erase from one image, or `None` to leave it unchanged.
fn sample_region(
    rng: &mut Rng,
    config: &RandomErasingConfig,
    h_img: usize,
    w_img: usize,
) -> Option<EraseRegion> {
    if rng.next_f32() >= config.p {
        return None;
    }

    let frac = rng.range(config.area.0, config.area.1);
    let ratio = rng.range(config.aspect.0, config.aspect.1);

    let target_area = frac * (h_img as f32) * (w_img as f32);
    let height = ((target_area / ratio).sqrt().round() as usize).clamp(1, h_img);
    let width = ((target_area * ratio).sqrt().round() as usize).clamp(1, w_img);

    let mut offset = |max: usize| (((max + 1) as f32 * rng.next_f32()) as usize).min(max);
    let top = offset(h_img - height);
    let left = offset(w_img - width);

    Some(EraseRegion {
        top,
        left,
        height,
        width,
    })
}
