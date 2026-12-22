//! Shared option types and enums for `burn-kornia` operations.

use burn::tensor::ops::{GridSampleOptions, GridSamplePaddingMode, InterpolateMode, PadMode};

/// Interpolation mode used when sampling an image at fractional coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Interpolation {
    /// Nearest-neighbor interpolation (piecewise constant).
    ///
    /// Burn's autodiff `grid_sample_2d` reference implementation only supports
    /// bilinear sampling, and Burn's CubeCL backends (CUDA/WGPU/CubeCL CPU) do not
    /// implement nearest grid sampling in this version: using `Nearest` there panics.
    /// Use `Nearest` only for forward-only work on a plain `Device::flex()` device,
    /// and `Bilinear` for differentiable warps and non-Flex backends.
    Nearest,
    /// Bilinear interpolation (the default).
    #[default]
    Bilinear,
}

/// How out-of-bounds sampling coordinates are handled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PaddingMode {
    /// Coordinates outside the image sample zero (the default, PyTorch `zeros`).
    #[default]
    Zeros,
    /// Coordinates outside the image are clamped to the nearest border pixel.
    Border,
    /// Coordinates outside the image are reflected at the image boundary
    /// (PyTorch `reflection` semantics).
    Reflection,
}

/// Options controlling grid-sampling based geometry operations.
///
/// The default is bilinear interpolation, zero padding, and
/// `align_corners = false` (half-pixel centers).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WarpOptions {
    /// Interpolation used for sampling.
    pub interpolation: Interpolation,
    /// Out-of-bounds padding behavior.
    pub padding: PaddingMode,
    /// If `true`, normalized coordinates `-1` and `1` refer to the centers of
    /// the corner pixels. If `false` (default), they refer to the outer
    /// corners of the corner pixels (half-pixel convention).
    pub align_corners: bool,
}

impl Default for WarpOptions {
    fn default() -> Self {
        Self {
            interpolation: Interpolation::Bilinear,
            padding: PaddingMode::Zeros,
            align_corners: false,
        }
    }
}

impl WarpOptions {
    /// Create default options (bilinear, zero padding, `align_corners = false`).
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the interpolation mode.
    pub fn with_interpolation(mut self, interpolation: Interpolation) -> Self {
        self.interpolation = interpolation;
        self
    }

    /// Set the out-of-bounds padding mode.
    pub fn with_padding(mut self, padding: PaddingMode) -> Self {
        self.padding = padding;
        self
    }

    /// Set the `align_corners` convention.
    pub fn with_align_corners(mut self, align_corners: bool) -> Self {
        self.align_corners = align_corners;
        self
    }

    /// Convert to Burn's grid-sample options.
    pub(crate) fn to_burn_options(self) -> GridSampleOptions {
        let mode = match self.interpolation {
            Interpolation::Nearest => InterpolateMode::Nearest,
            Interpolation::Bilinear => InterpolateMode::Bilinear,
        };
        let padding_mode = match self.padding {
            PaddingMode::Zeros => GridSamplePaddingMode::Zeros,
            PaddingMode::Border => GridSamplePaddingMode::Border,
            PaddingMode::Reflection => GridSamplePaddingMode::Reflection,
        };
        GridSampleOptions::new(mode)
            .with_padding_mode(padding_mode)
            .with_align_corners(self.align_corners)
    }
}

impl PaddingMode {
    /// Convert to Burn's padding mode for `Tensor::pad` (used by 2D filters).
    pub(crate) fn to_burn_pad_mode(self) -> PadMode {
        match self {
            PaddingMode::Zeros => PadMode::Constant(0.0),
            PaddingMode::Border => PadMode::Edge,
            PaddingMode::Reflection => PadMode::Reflect,
        }
    }
}

/// Axis selection for [`crate::ops::flip`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FlipAxis {
    /// Flip left-right (along width, dimension 3).
    Horizontal,
    /// Flip top-bottom (along height, dimension 2).
    Vertical,
    /// Flip both horizontally and vertically.
    Both,
}
