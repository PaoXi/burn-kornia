//! Differentiable vision operations on `[N, C, H, W]` tensors.

pub mod color;
pub mod filters;
pub mod geometric;
pub(crate) mod grid;
pub mod resize;
pub mod warp;

pub use color::rgb_to_gray;
pub use filters::{gaussian_blur2d, laplacian, sobel};
pub use geometric::{crop, flip, rot90};
pub use resize::resize;
pub use warp::{remap, warp_affine, warp_perspective};
