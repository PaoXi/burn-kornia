//! Homographies from point correspondences.

use burn::tensor::Tensor;
use std::ops::{Add, Div, Mul, Sub};

/// Homography that maps four source points onto four destination points.
///
/// Uses Heckbert's closed form (unit square to quadrilateral, applied to both sides), so it
/// needs no linear solver. Gradients flow to both sets of points, which lets a network predict
/// corner positions instead of matrix entries.
///
/// The points can be in any coordinate system. [`warp_perspective`](crate::warp_perspective)
/// needs a matrix from normalized **output** to normalized **input** coordinates, so to use
/// the result there, pass the output corners as `points_src` and the input corners as
/// `points_dst`, both in `[-1, 1]`.
///
/// # Arguments
/// * `points_src` — `[N, 4, 2]` points as `(x, y)`.
/// * `points_dst` — `[N, 4, 2]` points as `(x, y)`, matched to `points_src` by index.
///
/// # Returns
/// `[N, 3, 3]` homographies, scaled so that the bottom-right entry is 1.
///
/// The result is not finite when three of the source points lie on a line, or when the
/// homography sends the origin of the source coordinates to infinity.
///
/// # Panics
/// Panics if the shapes are not `[N, 4, 2]` with the same `N > 0`.
///
/// # Example
/// Cut a tilted rectangle out of an image and straighten it:
///
/// ```
/// use burn::tensor::{Device, Tensor};
/// use burn_kornia::{get_perspective_transform, warp_perspective, WarpOptions};
///
/// let device = Device::flex();
/// let image = Tensor::<4>::zeros([1, 3, 100, 200], &device);
///
/// // Corners in the image, in pixels: top left, top right, bottom right, bottom left.
/// let corners = [[40.0, 20.0], [150.0, 30.0], [160.0, 80.0], [30.0, 70.0]];
/// // Pixels to [-1, 1]; pixel centers are at i + 0.5.
/// let input = corners.map(|[x, y]: [f32; 2]| [2.0 * x / 200.0 - 1.0, 2.0 * y / 100.0 - 1.0]);
/// let output = [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]];
///
/// let matrix = get_perspective_transform(
///     Tensor::from_floats([output], &device),
///     Tensor::from_floats([input], &device),
/// );
/// let straight = warp_perspective(image, matrix, (64, 128), WarpOptions::default());
/// assert_eq!(straight.dims(), [1, 3, 64, 128]);
/// ```
pub fn get_perspective_transform(points_src: Tensor<3>, points_dst: Tensor<3>) -> Tensor<3> {
    let (src, dst) = (points_src.dims(), points_dst.dims());
    assert!(
        src[0] > 0 && src == [src[0], 4, 2] && src == dst,
        "get_perspective_transform: expected two sets of points of the same shape [N, 4, 2], got {src:?} and {dst:?}"
    );
    let n = src[0];
    let one = Tensor::ones([n, 1, 1], &points_src.device());
    let corners = |p: Tensor<3>| {
        [0, 1, 2, 3].map(|i| [0, 1].map(|axis| p.clone().slice([0..n, i..i + 1, axis..axis + 1])))
    };
    let from_square = square_to_quad(corners(points_dst), one.clone());
    let to_square = adjugate(square_to_quad(corners(points_src), one));
    let m = stack3x3(from_square).matmul(stack3x3(to_square));
    let scale = m.clone().slice([0..n, 2..3, 2..3]);
    m / scale
}

/// [`get_perspective_transform`] for one set of host values.
pub(crate) fn host_perspective_transform(src: [[f64; 2]; 4], dst: [[f64; 2]; 4]) -> [[f64; 3]; 3] {
    let from_square = square_to_quad(dst, 1.0);
    let to_square = adjugate(square_to_quad(src, 1.0));
    let m = from_square
        .map(|row| [0, 1, 2].map(|c| (0..3).map(|k| row[k] * to_square[k][c]).sum::<f64>()));
    m.map(|row| row.map(|v| v / m[2][2]))
}

/// Concatenate `[N, 1, 1]` entries into `[N, 3, 3]` matrices.
fn stack3x3(m: [[Tensor<3>; 3]; 3]) -> Tensor<3> {
    Tensor::cat(m.map(|row| Tensor::cat(row.to_vec(), 2)).to_vec(), 1)
}

/// Arithmetic shared by host scalars and batches of tensor entries.
trait Entry:
    Clone + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> + Div<Output = Self>
{
}

impl Entry for f64 {}
impl Entry for Tensor<3> {}

/// Homography from the unit square `(0,0), (1,0), (1,1), (0,1)` to four points.
fn square_to_quad<T: Entry>(points: [[T; 2]; 4], one: T) -> [[T; 3]; 3] {
    let [[x0, y0], [x1, y1], [x2, y2], [x3, y3]] = points;

    let (dx1, dy1) = (x1.clone() - x2.clone(), y1.clone() - y2.clone());
    let (dx2, dy2) = (x3.clone() - x2.clone(), y3.clone() - y2.clone());
    let sx = x0.clone() - x1.clone() + x2 - x3.clone();
    let sy = y0.clone() - y1.clone() + y2 - y3.clone();

    let den = dx1.clone() * dy2.clone() - dy1.clone() * dx2.clone();
    let g = (sx.clone() * dy2 - sy.clone() * dx2) / den.clone();
    let h = (dx1 * sy - dy1 * sx) / den;
    [
        [
            x1.clone() - x0.clone() + g.clone() * x1,
            x3.clone() - x0.clone() + h.clone() * x3,
            x0,
        ],
        [
            y1.clone() - y0.clone() + g.clone() * y1,
            y3.clone() - y0.clone() + h.clone() * y3,
            y0,
        ],
        [g, h, one],
    ]
}

/// Adjugate, which is the inverse up to a scale factor.
fn adjugate<T: Entry>(m: [[T; 3]; 3]) -> [[T; 3]; 3] {
    // Cofactor of the entry in row `c`, column `r`; cyclic indices take care of the sign.
    let entry = |r: usize, c: usize| {
        let (i, j) = ((c + 1) % 3, (c + 2) % 3);
        let (k, l) = ((r + 1) % 3, (r + 2) % 3);
        m[i][k].clone() * m[j][l].clone() - m[i][l].clone() * m[j][k].clone()
    };
    [0, 1, 2].map(|r| [0, 1, 2].map(|c| entry(r, c)))
}
