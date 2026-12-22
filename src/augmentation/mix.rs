//! Seeded MixUp and CutMix, which combine pairs of images from a batch.

use crate::augmentation::rng::{sample_batch, Rng};
use burn::tensor::{Int, Tensor, TensorData};

/// Configuration for [`random_mixup`] and [`random_cutmix`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MixConfig {
    /// Parameter of the `Beta(alpha, alpha)` distribution of the mixing weight (`> 0`,
    /// default `1.0`, which is uniform). Small values keep most images nearly unmixed.
    pub alpha: f32,
    /// Share one mixing weight, and for CutMix one rectangle, across the batch (default
    /// `false`). Images are still paired at random.
    pub same_on_batch: bool,
}

impl Default for MixConfig {
    fn default() -> Self {
        Self {
            alpha: 1.0,
            same_on_batch: false,
        }
    }
}

/// How [`random_mixup`] mixed one image.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MixUpParams {
    /// Batch index of the image that was blended in. It can be the image itself.
    pub partner: usize,
    /// Weight of the original image and its label, in `[0, 1]`. The partner gets the rest.
    pub lambda: f32,
}

/// How [`random_cutmix`] mixed one image.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CutMixParams {
    /// Batch index of the image that the rectangle came from. It can be the image itself.
    pub partner: usize,
    /// Top row of the rectangle.
    pub top: usize,
    /// Left column of the rectangle.
    pub left: usize,
    /// Height of the rectangle, which can be 0.
    pub height: usize,
    /// Width of the rectangle, which can be 0.
    pub width: usize,
    /// Fraction of the pixels that still belong to the original image, and so the weight of
    /// its label. The partner gets the rest.
    pub lambda: f32,
}

fn validate(image: &Tensor<4>, config: &MixConfig, func: &str) {
    let dims = image.dims();
    assert!(
        dims.iter().all(|&d| d > 0),
        "{func}: image dims [N,C,H,W] must all be > 0, got {dims:?}"
    );
    assert!(
        config.alpha.is_finite() && config.alpha > 0.0,
        "{func}: alpha must be finite and > 0, got {}",
        config.alpha
    );
}

fn select_images(image: &Tensor<4>, order: &[usize]) -> Tensor<4> {
    let order: Vec<i64> = order.iter().map(|&i| i as i64).collect();
    let data = TensorData::new(order, [image.dims()[0]]);
    let order = Tensor::<1, Int>::from_data(data, &image.device());
    image.clone().select(0, order)
}

/// Blend each image with another one from the batch (MixUp, Zhang et al. 2018).
///
/// The output is `lambda * image + (1 - lambda) * image[partner]`, with `lambda` drawn from
/// `Beta(alpha, alpha)`. Mix the labels the same way, usually by weighting the two losses:
///
/// ```text
/// loss[i] = lambda * criterion(output[i], label[i])
///         + (1 - lambda) * criterion(output[i], label[partner])
/// ```
///
/// A deterministic SplitMix64 `Rng` seeded with `seed` first shuffles the batch to choose the
/// partners, then draws one `lambda` per image. The output has the shape of the input and is
/// differentiable with respect to it. The returned `Vec` has one entry per image.
///
/// # Panics
/// Panics if any image dimension is zero or if `alpha` is not finite and positive.
pub fn random_mixup(
    image: Tensor<4>,
    config: MixConfig,
    seed: u64,
) -> (Tensor<4>, Vec<MixUpParams>) {
    validate(&image, &config, "random_mixup");
    let n = image.dims()[0];

    let mut rng = Rng::new(seed);
    let partners = rng.permutation(n);
    let lambdas = sample_batch(n, config.same_on_batch, || rng.symmetric_beta(config.alpha));

    let mixed_in = select_images(&image, &partners);
    let data = TensorData::new(lambdas.clone(), [n, 1, 1, 1]);
    let weight = Tensor::<4>::from_data(data, &image.device());
    let out = image * weight.clone() + mixed_in * (weight.neg() + 1.0);

    let params = partners
        .into_iter()
        .zip(lambdas)
        .map(|(partner, lambda)| MixUpParams { partner, lambda })
        .collect();
    (out, params)
}

/// Paste a rectangle of another image from the batch into each image (CutMix, Yun et al.
/// 2019).
///
/// The rectangle covers about `1 - b` of the image, with `b` drawn from `Beta(alpha, alpha)`,
/// keeps the aspect ratio of the image, and lies fully inside it. `lambda` is computed from
/// the pixels that were really replaced. Mix the labels as described in [`random_mixup`].
///
/// A deterministic SplitMix64 `Rng` seeded with `seed` first shuffles the batch to choose the
/// partners, then draws `b`, the top and the left of each rectangle. The output has the shape
/// of the input and is differentiable with respect to it. The returned `Vec` has one entry
/// per image.
///
/// # Panics
/// Panics if any image dimension is zero or if `alpha` is not finite and positive.
pub fn random_cutmix(
    image: Tensor<4>,
    config: MixConfig,
    seed: u64,
) -> (Tensor<4>, Vec<CutMixParams>) {
    validate(&image, &config, "random_cutmix");
    let [n, _c, h, w] = image.dims();

    let mut rng = Rng::new(seed);
    let partners = rng.permutation(n);
    let boxes = sample_batch(n, config.same_on_batch, || {
        let side = (1.0 - rng.symmetric_beta(config.alpha)).sqrt();
        let height = (side * h as f32) as usize;
        let width = (side * w as f32) as usize;
        let top = rng.below(h - height + 1);
        let left = rng.below(w - width + 1);
        [top, left, height, width]
    });

    // 1 where the original image stays, 0 inside the rectangle.
    let mut keep = vec![1.0f32; n * h * w];
    for (i, [top, left, height, width]) in boxes.iter().enumerate() {
        for row in *top..top + height {
            let start = (i * h + row) * w + left;
            keep[start..start + width].fill(0.0);
        }
    }
    let pasted = select_images(&image, &partners);
    let keep = Tensor::<4>::from_data(TensorData::new(keep, [n, 1, h, w]), &image.device());
    let out = image * keep.clone() + pasted * (keep.neg() + 1.0);

    let params = partners
        .into_iter()
        .zip(boxes)
        .map(|(partner, [top, left, height, width])| CutMixParams {
            partner,
            top,
            left,
            height,
            width,
            lambda: 1.0 - (height * width) as f32 / (h * w) as f32,
        })
        .collect();
    (out, params)
}
