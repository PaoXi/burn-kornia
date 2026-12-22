//! Homographies from point correspondences.

use burn::tensor::Tensor;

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
    let m =
        stack3x3(square_to_quad(points_dst)).matmul(stack3x3(adjugate(square_to_quad(points_src))));
    let scale = m.clone().slice([0..src[0], 2..3, 2..3]);
    m / scale
}

/// Rows of a batch of 3x3 matrices, each entry an `[N, 1, 1]` tensor.
type Mat3 = [[Tensor<3>; 3]; 3];

fn stack3x3(m: Mat3) -> Tensor<3> {
    Tensor::cat(m.map(|row| Tensor::cat(row.to_vec(), 2)).to_vec(), 1)
}

/// Homography from the unit square `(0,0), (1,0), (1,1), (0,1)` to four points.
fn square_to_quad(points: Tensor<3>) -> Mat3 {
    let n = points.dims()[0];
    let at = |i: usize, axis: usize| points.clone().slice([0..n, i..i + 1, axis..axis + 1]);
    let [x0, x1, x2, x3] = [0, 1, 2, 3].map(|i| at(i, 0));
    let [y0, y1, y2, y3] = [0, 1, 2, 3].map(|i| at(i, 1));

    let (dx1, dy1) = (x1.clone() - x2.clone(), y1.clone() - y2.clone());
    let (dx2, dy2) = (x3.clone() - x2.clone(), y3.clone() - y2.clone());
    let sx = x0.clone() - x1.clone() + x2 - x3.clone();
    let sy = y0.clone() - y1.clone() + y2 - y3.clone();

    let den = dx1.clone() * dy2.clone() - dy1.clone() * dx2.clone();
    let g = (sx.clone() * dy2 - sy.clone() * dx2) / den.clone();
    let h = (dx1 * sy - dy1 * sx) / den;
    let one = g.ones_like();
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
fn adjugate(m: Mat3) -> Mat3 {
    // Cofactor of the entry in row `c`, column `r`; cyclic indices take care of the sign.
    let entry = |r: usize, c: usize| {
        let (i, j) = ((c + 1) % 3, (c + 2) % 3);
        let (k, l) = ((r + 1) % 3, (r + 2) % 3);
        m[i][k].clone() * m[j][l].clone() - m[i][l].clone() * m[j][k].clone()
    };
    [0, 1, 2].map(|r| [0, 1, 2].map(|c| entry(r, c)))
}
