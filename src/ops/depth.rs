//! Warping between camera views with a depth map.

use crate::ops::remap;
use crate::types::{PaddingMode, WarpOptions};
use burn::tensor::{Device, Tensor, TensorData};

/// Turn a depth map into 3D points, one for each pixel.
///
/// # Arguments
/// * `depth` — `[N, 1, H, W]` distance from the camera along its viewing direction (z), not
///   along the ray.
/// * `camera_matrix` — `[N, 3, 3]` intrinsics `[[fx, 0, cx], [0, fy, cy], [0, 0, 1]]` in
///   pixels, where the center of the top left pixel is at `(0, 0)`. Only `fx`, `fy`, `cx` and
///   `cy` are read.
///
/// # Returns
/// `[N, 3, H, W]` points `(x, y, z)` in the camera's frame: x to the right, y down, z forward.
/// Gradients flow to both inputs.
///
/// # Panics
/// Panics if a dimension is zero or the shapes do not match the ones above.
pub fn depth_to_3d(depth: Tensor<4>, camera_matrix: Tensor<3>) -> Tensor<4> {
    validate("depth_to_3d", &depth, &camera_matrix);
    let [_, _, h, w] = depth.dims();
    let device = depth.device();
    let [fx, fy, cx, cy] = intrinsics(camera_matrix);
    let x = (pixel_indices(w, [1, 1, 1, w], &device) - cx) / fx * depth.clone();
    let y = (pixel_indices(h, [1, 1, h, 1], &device) - cy) / fy * depth.clone();
    Tensor::cat(vec![x, y, depth], 1)
}

/// Rebuild the view of one camera from the picture of another.
///
/// For each pixel of the destination view, its depth gives a 3D point, the camera motion moves
/// that point into the source view, and the source image is sampled where the point lands. If
/// depth and motion are right, the result looks like the destination image. Comparing the two
/// with [`photometric_loss`](crate::photometric_loss), and keeping the depth smooth with
/// [`depth_smoothness_loss`](crate::depth_smoothness_loss), is how depth and camera motion can
/// be learned from video without labels.
///
/// Points at or behind the source camera, and points that land outside its image, are filled
/// according to `padding`. To find those pixels, warp an image of ones with
/// [`PaddingMode::Zeros`]. Surfaces that the source camera cannot see because something is in
/// front of them are not detected: they get the color of what hides them.
///
/// # Arguments
/// * `image_src` — `[N, C, H, W]` picture from the source camera.
/// * `depth_dst` — `[N, 1, H, W]` depth of the destination view, see [`depth_to_3d`].
/// * `src_trans_dst` — `[N, 4, 4]` rigid motion that takes points from the destination
///   camera's frame to the source camera's frame, `[[R, t], [0, 1]]`. The last row is not read.
/// * `camera_matrix` — `[N, 3, 3]` intrinsics of both cameras, see [`depth_to_3d`].
/// * `padding` — how to fill what the source camera does not see. Kornia uses `Zeros`.
///   `Border` is common for training.
///
/// # Returns
/// `[N, C, H, W]` the destination view; gradients flow to all four inputs.
///
/// # Panics
/// Panics if a dimension is zero or the shapes do not match the ones above.
///
/// # Example
/// Move the camera 10 cm to the right, in front of a wall 2 m away:
///
/// ```
/// use burn::tensor::{Device, Tensor};
/// use burn_kornia::{warp_frame_depth, PaddingMode};
///
/// let device = Device::flex();
/// let image = Tensor::<4>::ones([1, 3, 48, 64], &device);
/// let depth = Tensor::<4>::full([1, 1, 48, 64], 2.0, &device);
/// let camera = Tensor::<3>::from_floats(
///     [[[60.0, 0.0, 31.5], [0.0, 60.0, 23.5], [0.0, 0.0, 1.0]]],
///     &device,
/// );
/// // Seen from the first camera, everything the second one sees is 10 cm further right.
/// let motion = Tensor::<3>::from_floats(
///     [[
///         [1.0, 0.0, 0.0, 0.1],
///         [0.0, 1.0, 0.0, 0.0],
///         [0.0, 0.0, 1.0, 0.0],
///         [0.0, 0.0, 0.0, 1.0],
///     ]],
///     &device,
/// );
/// let moved = warp_frame_depth(image, depth, motion, camera, PaddingMode::Zeros);
/// assert_eq!(moved.dims(), [1, 3, 48, 64]);
/// ```
pub fn warp_frame_depth(
    image_src: Tensor<4>,
    depth_dst: Tensor<4>,
    src_trans_dst: Tensor<3>,
    camera_matrix: Tensor<3>,
    padding: PaddingMode,
) -> Tensor<4> {
    validate("warp_frame_depth", &depth_dst, &camera_matrix);
    let [n, _, h, w] = depth_dst.dims();
    let image_dims = image_src.dims();
    assert!(
        image_dims[1] > 0 && image_dims == [n, image_dims[1], h, w],
        "warp_frame_depth: expected image shape [{n}, C, {h}, {w}] to match the depth, got {image_dims:?}"
    );
    assert!(
        src_trans_dst.dims() == [n, 4, 4],
        "warp_frame_depth: expected motion shape [{n}, 4, 4], got {:?}",
        src_trans_dst.dims()
    );

    // Row by row: the gradient of the motion sums over all pixels, and GPUs are slow at sums over
    // one long axis.
    let points = depth_to_3d(depth_dst, camera_matrix.clone()).swap_dims(1, 2);
    let motion = src_trans_dst.slice_dim(1, 0..3).unsqueeze_dim::<4>(1);
    let rotation = motion.clone().slice_dim(3, 0..3);
    let points = (rotation.matmul(points) + motion.slice_dim(3, 3..4)).swap_dims(1, 2);

    let z = points.clone().slice_dim(1, 2..3);
    // Divide by 1 instead of 0: hiding the result afterwards would still leave NaN gradients.
    let behind = z.clone().lower_equal_elem(1e-8);
    let z = z.mask_fill(behind.clone(), 1.0);
    let [fx, fy, cx, cy] = intrinsics(camera_matrix);
    // Pixels to [-1, 1] with `align_corners = false`, where pixel centers are at `i + 0.5`.
    let normalized = |axis: usize, focal: Tensor<4>, center: Tensor<4>, size: usize| {
        let pixel = points.clone().slice_dim(1, axis..axis + 1) / z.clone() * focal + center;
        let coordinate = (pixel * 2.0 + 1.0) / size as f32 - 1.0;
        // Far outside is far enough: larger values would overflow the sampler's indices.
        coordinate
            .clamp(-FAR_OUTSIDE, FAR_OUTSIDE)
            .mask_fill(behind.clone(), FAR_OUTSIDE)
    };
    let grid = Tensor::cat(vec![normalized(0, fx, cx, w), normalized(1, fy, cy, h)], 1);
    let options = WarpOptions::new().with_padding(padding);
    remap(image_src, grid.permute([0, 2, 3, 1]), options)
}

/// A normalized coordinate that no image contains.
const FAR_OUTSIDE: f32 = 1e4;

fn validate(func: &str, depth: &Tensor<4>, camera_matrix: &Tensor<3>) {
    let [n, c, h, w] = depth.dims();
    assert!(
        n > 0 && c == 1 && h > 0 && w > 0,
        "{func}: expected depth shape [N, 1, H, W] with N, H, W > 0, got [{n}, {c}, {h}, {w}]"
    );
    assert!(
        camera_matrix.dims() == [n, 3, 3],
        "{func}: expected camera matrix shape [{n}, 3, 3], got {:?}",
        camera_matrix.dims()
    );
}

/// `fx`, `fy`, `cx` and `cy`, each `[N, 1, 1, 1]`.
fn intrinsics(camera_matrix: Tensor<3>) -> [Tensor<4>; 4] {
    [(0, 0), (1, 1), (0, 2), (1, 2)].map(|(row, col)| {
        camera_matrix
            .clone()
            .slice_dim(1, row..row + 1)
            .slice_dim(2, col..col + 1)
            .unsqueeze_dim(3)
    })
}

fn pixel_indices(size: usize, shape: [usize; 4], device: &Device) -> Tensor<4> {
    let indices: Vec<f32> = (0..size).map(|i| i as f32).collect();
    Tensor::from_data(TensorData::new(indices, shape), device)
}
