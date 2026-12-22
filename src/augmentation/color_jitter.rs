//! Seeded, differentiable color jitter for RGB images.
//!
//! Seeded sampling of brightness,
//! contrast, saturation and hue parameters, followed by a fixed-order chain of
//! pure tensor operations (no host reads of tensor values) so gradients flow
//! back to the input image.

use burn::tensor::{Tensor, TensorData};

use crate::augmentation::rng::{sample_batch, Rng};

/// Configuration for [`color_jitter`].
///
/// Each field is an inclusive `(min, max)` range sampled uniformly by
/// [`color_jitter`]. Use the identity ranges below (i.e. [`Default`]) to leave
/// the image unchanged.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ColorJitterConfig {
    /// Multiplicative brightness factor range (`min >= 0`); default `(1.0, 1.0)`.
    pub brightness: (f32, f32),
    /// Multiplicative contrast factor range (`min >= 0`); default `(1.0, 1.0)`.
    pub contrast: (f32, f32),
    /// Multiplicative saturation factor range (`min >= 0`); default `(1.0, 1.0)`.
    pub saturation: (f32, f32),
    /// Hue shift range in degrees, applied by rotating chroma in YIQ space;
    /// default `(0.0, 0.0)`.
    pub hue: (f32, f32),
    /// Apply the first image's parameters to the whole batch (default `false`: each image
    /// gets its own).
    pub same_on_batch: bool,
}

impl Default for ColorJitterConfig {
    fn default() -> Self {
        Self {
            brightness: (1.0, 1.0),
            contrast: (1.0, 1.0),
            saturation: (1.0, 1.0),
            hue: (0.0, 0.0),
            same_on_batch: false,
        }
    }
}

/// Parameters sampled by [`color_jitter`] for one image.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ColorJitterParams {
    /// Sampled brightness factor (multiplies the whole image).
    pub brightness: f32,
    /// Sampled contrast factor (scales deviation from the per-image mean).
    pub contrast: f32,
    /// Sampled saturation factor (scales chroma around BT.601 gray).
    pub saturation: f32,
    /// Sampled hue shift in degrees (rotation of chroma in YIQ space).
    pub hue_deg: f32,
}

/// Validate the image shape and configuration ranges for [`color_jitter`].
fn validate(image: &Tensor<4>, config: &ColorJitterConfig) {
    let dims = image.dims();
    assert!(
        dims[0] > 0 && dims[2] > 0 && dims[3] > 0,
        "color_jitter: all image dims must be > 0 for shape [N, 3, H, W], got shape {dims:?}"
    );
    assert!(
        dims[1] == 3,
        "color_jitter: expected channel dim C == 3 for shape [N, 3, H, W], got shape {dims:?}"
    );

    let check_range = |name: &str, (min, max): (f32, f32), require_nonneg: bool| {
        assert!(
            min.is_finite() && max.is_finite(),
            "color_jitter: {name} range endpoints must be finite, got ({min}, {max})"
        );
        assert!(
            min <= max,
            "color_jitter: {name} range requires min <= max, got ({min}, {max})"
        );
        if require_nonneg {
            assert!(
                min >= 0.0,
                "color_jitter: {name} range requires min >= 0, got ({min}, {max})"
            );
        }
    };
    check_range("brightness", config.brightness, true);
    check_range("contrast", config.contrast, true);
    check_range("saturation", config.saturation, true);
    check_range("hue", config.hue, false);
}

/// Compute the combined 3x3 RGB hue-rotation matrix for `hue_deg` degrees.
///
/// Composes `M = YIQ_INV * Rot(theta) * YIQ_FWD` in `f64` on the host and casts
/// to `f32`; `hue_deg == 0` yields the exact identity matrix.
fn hue_matrix(hue_deg: f32) -> [[f32; 3]; 3] {
    if hue_deg == 0.0 {
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    }
    let theta = (hue_deg as f64).to_radians();
    let (sin, cos) = (theta.sin(), theta.cos());
    let fwd = [
        [0.299, 0.587, 0.114],
        [0.596, -0.274, -0.322],
        [0.211, -0.523, 0.312],
    ];
    let rot = [[1.0, 0.0, 0.0], [0.0, cos, -sin], [0.0, sin, cos]];
    let inv = [
        [1.0, 0.956, 0.621],
        [1.0, -0.272, -0.647],
        [1.0, -1.106, 1.703],
    ];
    let mul = |a: [[f64; 3]; 3], b: [[f64; 3]; 3]| {
        let mut out = [[0.0f64; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                out[i][j] = (0..3).map(|k| a[i][k] * b[k][j]).sum();
            }
        }
        out
    };
    let m = mul(inv, mul(rot, fwd));
    let mut out = [[0.0f32; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = m[i][j] as f32;
        }
    }
    out
}

/// Multiply the RGB channels of each image by its own 3x3 matrix.
fn apply_rgb_matrices(x: Tensor<4>, matrices: &[[[f32; 3]; 3]]) -> Tensor<4> {
    let [n, c, h, w] = x.dims();
    let data: Vec<f32> = matrices.iter().flatten().flatten().copied().collect();
    let m = Tensor::<3>::from_data(TensorData::new(data, [n, 3, 3]), &x.device());
    m.matmul(x.reshape([n, c, h * w])).reshape([n, c, h, w])
}

/// Apply seeded, differentiable color jitter to an `[N, 3, H, W]` RGB tensor.
///
/// Parameters are sampled from `config` with a deterministic SplitMix64 `Rng` in the
/// fixed draw order:
/// `brightness`, `contrast`, `saturation`, `hue_deg`, for each image in turn. The returned
/// `Vec` holds the sampled values of each image and has `N` entries, also when
/// `same_on_batch` is set. The same `seed` and config always produce identical parameters and
/// outputs.
///
/// The sampled parameters are then applied to the image in this fixed order,
/// using only tensor operations (no host reads of tensor values; the result is
/// differentiable with respect to `image`):
/// 1. **brightness**: `x = x * brightness`.
/// 2. **contrast**: per-image mean `m` over `(C, H, W)` (shape `[N, 1, 1, 1]`
///    broadcast), `x = (x - m) * contrast + m`.
/// 3. **saturation**: BT.601 gray `gray = 0.299 R + 0.587 G + 0.114 B` (shape
///    `[N, 1, H, W]` broadcast over channels),
///    `x = gray + (x - gray) * saturation`.
/// 4. **hue**: rotate chroma around the achromatic axis in YIQ space by
///    `hue_deg`: `I' = cos θ I - sin θ Q`, `Q' = sin θ I + cos θ Q`, implemented
///    as a host-computed 3x3 RGB matrix per image. A zero hue shift (including the
///    all-default config) leaves the image unchanged.
///
/// The result is not clamped, so it can leave `[0, 1]`.
///
/// # Panics
/// Panics if the image shape is not `[N, 3, H, W]` (in particular `C != 3`),
/// if any dimension is zero, if any config range endpoint is non-finite, if any
/// range has `min > max`, or if a brightness/contrast/saturation range has
/// `min < 0`. Panic messages are prefixed with `color_jitter:`.
pub fn color_jitter(
    image: Tensor<4>,
    config: ColorJitterConfig,
    seed: u64,
) -> (Tensor<4>, Vec<ColorJitterParams>) {
    validate(&image, &config);

    let n = image.dims()[0];
    let device = image.device();

    // Fixed RNG draw order: brightness, contrast, saturation, hue_deg.
    let mut rng = Rng::new(seed);
    let params = sample_batch(n, config.same_on_batch, || ColorJitterParams {
        brightness: rng.range(config.brightness.0, config.brightness.1),
        contrast: rng.range(config.contrast.0, config.contrast.1),
        saturation: rng.range(config.saturation.0, config.saturation.1),
        hue_deg: rng.range(config.hue.0, config.hue.1),
    });
    // One factor per image, as an [N, 1, 1, 1] tensor.
    let factor = |get: fn(&ColorJitterParams) -> f32| {
        let data: Vec<f32> = params.iter().map(get).collect();
        Tensor::<4>::from_data(TensorData::new(data, [n, 1, 1, 1]), &device)
    };

    // 1. Brightness: multiplicative factor.
    let mut x = image.mul(factor(|p| p.brightness));

    // 2. Contrast around the per-image mean over (C, H, W).
    let mean = x.clone().mean_dims(&[1, 2, 3]); // [N, 1, 1, 1]
    x = x.sub(mean.clone()).mul(factor(|p| p.contrast)).add(mean);

    // 3. Saturation around BT.601 gray.
    let r = x.clone().slice_dim(1, 0..1);
    let g = x.clone().slice_dim(1, 1..2);
    let b = x.clone().slice_dim(1, 2..3);
    let gray = r
        .mul_scalar(0.299)
        .add(g.mul_scalar(0.587))
        .add(b.mul_scalar(0.114));
    x = gray.clone().add(x.sub(gray).mul(factor(|p| p.saturation)));

    // 4. Hue rotation in YIQ space via host-computed 3x3 RGB matrices.
    if params.iter().any(|p| p.hue_deg != 0.0) {
        let matrices: Vec<_> = params.iter().map(|p| hue_matrix(p.hue_deg)).collect();
        x = apply_rgb_matrices(x, &matrices);
    }

    (x, params)
}
