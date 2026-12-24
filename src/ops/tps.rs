//! Thin-plate spline warping.

use crate::ops::grid::normalized_base_grid;
use crate::ops::remap;
use crate::types::WarpOptions;
use burn::tensor::{Tensor, TensorData};

/// Fit a thin-plate spline that maps source points exactly onto destination points.
///
/// The spline bends as little as possible between the points (Bookstein 1989). Use it with
/// [`warp_points_tps`] or [`warp_image_tps`]. In both, `kernel_centers` must be the
/// `points_src` that were passed here.
///
/// The linear system is inverted on the host in `f64`, which waits for the device once per
/// call. Gradients still flow to both sets of points on every backend. In a browser, where waiting
/// is not possible, use [`get_tps_transform_async`].
///
/// # Arguments
/// * `points_src` — `[N, K, 2]` points as `(x, y)`, in any coordinate system.
/// * `points_dst` — `[N, K, 2]` points, matched to `points_src` by index.
///
/// # Returns
/// * `[N, K, 2]` kernel weights.
/// * `[N, 3, 2]` affine weights: the translation, then the 2x2 matrix that multiplies a point
///   from the right.
///
/// # Panics
/// Panics if the shapes differ or are not `[N, K, 2]` with `N > 0` and `K >= 3`, or if the
/// source points do not define a spline: all on one line, repeated, or not finite.
pub fn get_tps_transform(points_src: Tensor<3>, points_dst: Tensor<3>) -> (Tensor<3>, Tensor<3>) {
    let (system, target) = linear_system(points_src, points_dst);
    let values = system.clone().detach().into_data();
    solve(system, target, values)
}

/// Like [`get_tps_transform`], for programs that cannot block while they wait for the device,
/// such as WebAssembly in a browser.
///
/// # Panics
/// Panics like [`get_tps_transform`], or if reading from the device fails.
pub async fn get_tps_transform_async(
    points_src: Tensor<3>,
    points_dst: Tensor<3>,
) -> (Tensor<3>, Tensor<3>) {
    let (system, target) = linear_system(points_src, points_dst);
    let values = system.clone().detach().into_data_async().await;
    let values = values.expect("get_tps_transform_async: read from the device");
    solve(system, target, values)
}

/// The matrix and the right-hand side of the equations for the weights.
fn linear_system(points_src: Tensor<3>, points_dst: Tensor<3>) -> (Tensor<3>, Tensor<3>) {
    let [n, k, d] = points_src.dims();
    assert!(
        n > 0 && k >= 3 && d == 2 && points_dst.dims() == [n, k, d],
        "get_tps_transform: expected two sets of points of the same shape [N, K >= 3, 2], got {:?} and {:?}",
        points_src.dims(),
        points_dst.dims()
    );
    let device = points_src.device();

    // [ K   P ] [ kernel weights ]   [ points_dst ]
    // [ P^T 0 ] [ affine weights ] = [     0      ]
    let kernel = kernel_matrix(points_src.clone(), points_src.clone());
    let p = Tensor::cat(vec![Tensor::ones([n, k, 1], &device), points_src], 2);
    let top = Tensor::cat(vec![kernel, p.clone()], 2);
    let bottom = Tensor::cat(
        vec![p.swap_dims(1, 2), Tensor::zeros([n, 3, 3], &device)],
        2,
    );
    let system = Tensor::cat(vec![top, bottom], 1);
    let target = Tensor::cat(vec![points_dst, Tensor::zeros([n, 3, 2], &device)], 1);
    (system, target)
}

/// Move points with a thin-plate spline from [`get_tps_transform`].
///
/// # Arguments
/// * `points` — `[N, M, 2]` points to move, as `(x, y)`.
/// * `kernel_centers` — `[N, K, 2]` points the spline was fitted from (`points_src`).
/// * `kernel_weights`, `affine_weights` — `[N, K, 2]` and `[N, 3, 2]` weights of the spline.
///
/// # Returns
/// `[N, M, 2]` moved points; gradients flow to all inputs.
///
/// # Panics
/// Panics if the shapes do not match the ones above.
pub fn warp_points_tps(
    points: Tensor<3>,
    kernel_centers: Tensor<3>,
    kernel_weights: Tensor<3>,
    affine_weights: Tensor<3>,
) -> Tensor<3> {
    let [n, _, d] = points.dims();
    let k = kernel_centers.dims()[1];
    assert!(
        d == 2
            && kernel_centers.dims() == [n, k, 2]
            && kernel_weights.dims() == [n, k, 2]
            && affine_weights.dims() == [n, 3, 2],
        "warp_points_tps: expected points [N,M,2], centers [N,K,2], kernel weights [N,K,2] and affine weights [N,3,2], got {:?}, {:?}, {:?} and {:?}",
        points.dims(),
        kernel_centers.dims(),
        kernel_weights.dims(),
        affine_weights.dims()
    );
    let bend = kernel_matrix(points.clone(), kernel_centers).matmul(kernel_weights);
    let shift = affine_weights.clone().slice_dim(1, 0..1);
    bend + points.matmul(affine_weights.slice_dim(1, 1..3)) + shift
}

/// Warp an image with a thin-plate spline.
///
/// The spline maps normalized **output** coordinates to normalized **input** coordinates, like
/// the matrices of the other warps. To move points of the input onto new positions, fit it
/// from the new positions to the old ones.
///
/// # Arguments
/// * `image` — `[N, C, H, W]` float tensor.
/// * `kernel_centers` — `[N, K, 2]` points the spline was fitted from, in `[-1, 1]`.
/// * `kernel_weights`, `affine_weights` — `[N, K, 2]` and `[N, 3, 2]` weights of the spline.
/// * `out_hw` — output spatial size `(H_out, W_out)`.
/// * `options` — interpolation, padding and `align_corners` convention.
///
/// # Returns
/// `[N, C, H_out, W_out]` warped image; gradients flow to the image and the spline.
///
/// # Panics
/// Panics if `out_hw` has a zero dimension or under the conditions of [`warp_points_tps`] and
/// [`remap`].
///
/// # Example
/// Pull the center of an image to the right and keep the corners in place:
///
/// ```
/// use burn::tensor::{Device, Tensor};
/// use burn_kornia::{get_tps_transform, warp_image_tps, WarpOptions};
///
/// let device = Device::flex();
/// let image = Tensor::<4>::zeros([1, 3, 64, 64], &device);
/// let corners = [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]];
/// let points = |center: [f32; 2]| {
///     let [a, b, c, d] = corners;
///     Tensor::<3>::from_floats([[a, b, c, d, center]], &device)
/// };
/// let (from, to) = (points([0.0, 0.0]), points([0.3, 0.0]));
///
/// let (kernel, affine) = get_tps_transform(to.clone(), from);
/// let warped = warp_image_tps(image, to, kernel, affine, (64, 64), WarpOptions::default());
/// assert_eq!(warped.dims(), [1, 3, 64, 64]);
/// ```
pub fn warp_image_tps(
    image: Tensor<4>,
    kernel_centers: Tensor<3>,
    kernel_weights: Tensor<3>,
    affine_weights: Tensor<3>,
    out_hw: (usize, usize),
    options: WarpOptions,
) -> Tensor<4> {
    let n = image.dims()[0];
    let (h, w) = out_hw;
    let grid = normalized_base_grid(n, out_hw, options.align_corners, &image.device());
    let points = grid.reshape([n, h * w, 2]);
    let grid = warp_points_tps(points, kernel_centers, kernel_weights, affine_weights);
    remap(image, grid.reshape([n, h, w, 2]), options)
}

/// `r^2 ln(r)` for the distance `r` between every point and every center: `[N, M, K]`.
fn kernel_matrix(points: Tensor<3>, centers: Tensor<3>) -> Tensor<3> {
    let difference = points.unsqueeze_dim::<4>(2) - centers.unsqueeze_dim::<4>(1);
    let squared = (difference.clone() * difference)
        .sum_dim(3)
        .squeeze_dims::<3>(&[3]);
    // ln(1) instead of ln(0) gives the limit 0, and a finite gradient.
    let coincident = squared.clone().equal_elem(0.0);
    let ln = squared.clone().mask_fill(coincident, 1.0).log();
    squared * ln * 0.5
}

/// Solve `a x = b` for a batch of small square systems, with gradients to `a` and `b`. `values`
/// are the values of `a`. Returns the kernel weights and the 3 rows of affine weights.
fn solve(a: Tensor<3>, b: Tensor<3>, values: TensorData) -> (Tensor<3>, Tensor<3>) {
    let [n, size, _] = a.dims();
    let values: Vec<f64> = values.iter::<f64>().collect();
    let inverse: Vec<f32> = values
        .chunks(size * size)
        .flat_map(|m| invert(m, size))
        .map(|v| v as f32)
        .collect();
    let inverse = Tensor::<3>::from_data(TensorData::new(inverse, [n, size, size]), &a.device());

    // One step of iterative refinement. With the inverse and the first estimate held constant,
    // its derivative is `inverse (db - da x)`, which is that of the exact solution.
    let x = inverse.clone().matmul(b.clone().detach());
    let weights = x.clone() + inverse.matmul(b - a.matmul(x));
    (
        weights.clone().slice_dim(1, 0..size - 3),
        weights.slice_dim(1, size - 3..size),
    )
}

/// Like [`get_tps_transform`], for one set of points on the host. Returns the kernel weights, then
/// the 3 rows of affine weights, all as `(x, y)` pairs.
pub(crate) fn host_tps_transform(points_src: &[[f32; 2]], points_dst: &[[f32; 2]]) -> Vec<f32> {
    let k = points_src.len();
    let size = k + 3;
    let mut system = vec![0.0; size * size];
    for (i, a) in points_src.iter().map(|p| p.map(f64::from)).enumerate() {
        for (j, b) in points_src.iter().map(|p| p.map(f64::from)).enumerate() {
            let squared = (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2);
            if squared > 0.0 {
                system[i * size + j] = squared * squared.ln() * 0.5;
            }
        }
        for (j, v) in [1.0, a[0], a[1]].into_iter().enumerate() {
            system[i * size + k + j] = v;
            system[(k + j) * size + i] = v;
        }
    }
    let inverse = invert(&system, size);
    // The last 3 rows of the right-hand side are 0.
    let weight = |row: &[f64], axis: usize| -> f64 {
        let target = points_dst.iter().map(|p| p[axis] as f64);
        row.iter().zip(target).map(|(a, b)| a * b).sum()
    };
    inverse
        .chunks(size)
        .flat_map(|row| [weight(row, 0) as f32, weight(row, 1) as f32])
        .collect()
}

/// Invert a symmetric row-major matrix by Gauss-Jordan elimination with partial pivoting.
fn invert(matrix: &[f64], n: usize) -> Vec<f64> {
    // In pixel coordinates the kernel block is many orders of magnitude larger than the affine
    // one. Scale row and column `i` by `scale[i]` until every row has a largest entry near 1,
    // so that a small pivot means a singular matrix whatever the units of the points.
    let mut a = matrix.to_vec();
    let mut scale = vec![1.0; n];
    for _ in 0..8 {
        let step: Vec<f64> = a
            .chunks(n)
            .map(|row| {
                row.iter()
                    .fold(0.0f64, |m, v| m.max(v.abs()))
                    .sqrt()
                    .recip()
            })
            .collect();
        for i in 0..n {
            scale[i] *= step[i];
            for j in 0..n {
                a[i * n + j] *= step[i] * step[j];
            }
        }
    }

    let mut inverse = vec![0.0; n * n];
    for i in 0..n {
        inverse[i * n + i] = 1.0;
    }
    for col in 0..n {
        let pivot = (col..n)
            .max_by(|&i, &j| a[i * n + col].abs().total_cmp(&a[j * n + col].abs()))
            .unwrap();
        let p = a[pivot * n + col];
        assert!(
            p.is_finite() && p.abs() > 1e-9,
            "get_tps_transform: the source points must be finite, distinct and not all on one line"
        );
        for m in [&mut a, &mut inverse] {
            for j in 0..n {
                m.swap(col * n + j, pivot * n + j);
                m[col * n + j] /= p;
            }
        }
        for row in (0..n).filter(|&row| row != col) {
            let factor = a[row * n + col];
            for m in [&mut a, &mut inverse] {
                for j in 0..n {
                    m[row * n + j] -= factor * m[col * n + j];
                }
            }
        }
    }
    for i in 0..n {
        for j in 0..n {
            inverse[i * n + j] *= scale[i] * scale[j];
        }
    }
    inverse
}
