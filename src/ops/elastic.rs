//! Elastic deformation by a smoothed displacement field.

use crate::ops::filters::GaussianFilter;
use crate::ops::grid::normalized_base_grid;
use crate::ops::remap;
use crate::types::WarpOptions;
use burn::tensor::ops::PadMode;
use burn::tensor::Tensor;

/// Options for [`elastic_transform2d`]. The defaults are those of Kornia.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ElasticOptions {
    /// Size `(kh, kw)` of the Gaussian that smooths the noise, both odd (default `(63, 63)`).
    pub kernel_size: (usize, usize),
    /// Standard deviation `(sigma_h, sigma_w)` of that Gaussian (default `(32.0, 32.0)`).
    /// Larger values give smoother and smaller displacements.
    pub sigma: (f32, f32),
    /// Strength of the deformation in `(x, y)` (default `(1.0, 1.0)`).
    pub alpha: (f32, f32),
    /// Interpolation, padding and `align_corners` convention of the warp.
    pub warp: WarpOptions,
}

impl Default for ElasticOptions {
    fn default() -> Self {
        Self {
            kernel_size: (63, 63),
            sigma: (32.0, 32.0),
            alpha: (1.0, 1.0),
            warp: WarpOptions::default(),
        }
    }
}

/// Deform an image with a displacement field made from noise (Simard et al. 2003).
///
/// The noise is smoothed with a Gaussian (zero padding), scaled by `alpha` and added to the
/// sampling grid. The result is in normalized coordinates: an x displacement of 1 samples the
/// image half a width further to the right, so the content moves left.
///
/// For random deformations from a seed, see
/// [`random_elastic_transform`](crate::random_elastic_transform).
///
/// # Arguments
/// * `image` — `[N, C, H, W]` float tensor.
/// * `noise` — `[N, 2, H, W]` displacements before smoothing: channel 0 is x, channel 1 is y.
/// * `options` — smoothing, strength and warp options.
///
/// # Returns
/// `[N, C, H, W]` deformed image; gradients flow to `image` and `noise`.
///
/// # Panics
/// Panics if an image dimension is zero, if `noise` does not have shape `[N, 2, H, W]`, if a
/// kernel size is even, if a `sigma` is not finite and positive, or if an `alpha` is not
/// finite.
pub fn elastic_transform2d(
    image: Tensor<4>,
    noise: Tensor<4>,
    options: ElasticOptions,
) -> Tensor<4> {
    let [n, c, h, w] = image.dims();
    assert!(
        n > 0 && c > 0 && h > 0 && w > 0,
        "elastic_transform2d: image dims [N,C,H,W] must all be > 0, got [{n},{c},{h},{w}]"
    );
    assert!(
        noise.dims() == [n, 2, h, w],
        "elastic_transform2d: expected noise of shape [{n},2,{h},{w}], got {:?}",
        noise.dims()
    );
    let (kh, kw) = options.kernel_size;
    assert!(
        kh % 2 == 1 && kw % 2 == 1,
        "elastic_transform2d: kernel_size must be odd, got ({kh}, {kw})"
    );
    let (sh, sw) = options.sigma;
    assert!(
        sh.is_finite() && sw.is_finite() && sh > 0.0 && sw > 0.0,
        "elastic_transform2d: sigma must be finite and > 0, got ({sh}, {sw})"
    );
    let (ax, ay) = options.alpha;
    assert!(
        ax.is_finite() && ay.is_finite(),
        "elastic_transform2d: alpha must be finite, got ({ax}, {ay})"
    );

    let device = image.device();
    let padded = noise.pad([(kh / 2, kh / 2), (kw / 2, kw / 2)], PadMode::Constant(0.0));
    let smooth = GaussianFilter::new((kh, kw), (sh, sw), 2, &device).apply(padded);
    let alpha = Tensor::<4>::from_floats([[[[ax, ay]]]], &device);
    let displacement = smooth.permute([0, 2, 3, 1]) * alpha;

    let grid = normalized_base_grid(n, (h, w), options.warp.align_corners, &device);
    remap(image, grid + displacement, options.warp)
}
