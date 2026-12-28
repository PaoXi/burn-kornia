//! Differentiable vision operations on `[N, C, H, W]` tensors.

mod canny;
mod color;
mod depth;
mod elastic;
pub(crate) mod filters;
mod geometric;
pub(crate) mod grid;
mod homography;
mod pyramid;
mod register;
mod resize;
mod tps;
mod warp;

pub use canny::{canny, canny_async, CannyOptions};
pub use color::rgb_to_gray;
pub use depth::{depth_to_3d, warp_frame_depth};
pub use elastic::{elastic_transform2d, ElasticOptions};
pub use filters::{bilateral_blur, gaussian_blur2d, laplacian, sobel, unsharp_mask, ColorDistance};
pub use geometric::{crop, flip, rot90};
pub use homography::get_perspective_transform;
pub(crate) use homography::host_perspective_transform;
pub use pyramid::{build_pyramid, pyrdown};
pub use register::{register_images, register_images_async, RegistrationFit, RegistrationModel};
pub use resize::{resize, resize_antialiased};
pub(crate) use tps::host_tps_transform;
pub use tps::{get_tps_transform, get_tps_transform_async, warp_image_tps, warp_points_tps};
pub use warp::{remap, warp_affine, warp_perspective};
