//! Dense flow remapping example: `remap` forward and backward through both the
//! image and the sampling grid.
//!
//! Builds a small `[1, 1, H, W]` image and a `[1, H, W, 2]` normalized
//! `(x, y)` sampling grid (identity grid plus a small spatially varying flow
//! offset, clamped to `[-1, 1]`), remaps the image, forms a weighted-sum
//! scalar loss, and checks that both the image and the grid receive finite,
//! non-zero gradients.
//!
//! Run with: `cargo run --example flow_warp`

use burn::tensor::{Device, Tensor, TensorData};
use burn_kornia::{remap, WarpOptions};

const H: usize = 8;
const W: usize = 8;

/// Deterministic smooth test image `[1, 1, H, W]` with values in `[0, 1]`.
fn make_image() -> Vec<f32> {
    let mut v = Vec::with_capacity(H * W);
    for y in 0..H {
        for x in 0..W {
            let fx = x as f32 / (W - 1) as f32;
            let fy = y as f32 / (H - 1) as f32;
            v.push(0.5 + 0.35 * (std::f32::consts::PI * fx).sin() + 0.1 * fy);
        }
    }
    v
}

/// Identity sampling grid in the default half-pixel (`align_corners = false`)
/// convention plus a small spatially varying flow offset, clamped to `[-1, 1]`.
fn make_flow_grid() -> Vec<f32> {
    let mut g = Vec::with_capacity(H * W * 2);
    for y in 0..H {
        for x in 0..W {
            let ix = (2.0 * x as f32 + 1.0) / W as f32 - 1.0;
            let iy = (2.0 * y as f32 + 1.0) / H as f32 - 1.0;
            let dx = 0.12 * ((y as f32) * 0.7).sin();
            let dy = 0.12 * ((x as f32) * 0.5).cos();
            g.push((ix + dx).clamp(-1.0, 1.0));
            g.push((iy + dy).clamp(-1.0, 1.0));
        }
    }
    g
}

/// L2 norm of a slice.
fn l2_norm(v: &[f32]) -> f32 {
    v.iter().map(|x| x * x).sum::<f32>().sqrt()
}

/// Max absolute value of a slice.
fn max_abs(v: &[f32]) -> f32 {
    v.iter().fold(0.0f32, |m, x| m.max(x.abs()))
}

fn main() {
    let device = Device::flex().autodiff();

    let image: Tensor<4> =
        Tensor::from_data(TensorData::new(make_image(), [1, 1, H, W]), &device).require_grad();

    let grid: Tensor<4> =
        Tensor::from_data(TensorData::new(make_flow_grid(), [1, H, W, 2]), &device).require_grad();

    let warped = remap(image.clone(), grid.clone(), WarpOptions::default());

    // Position-dependent weights so the loss is a weighted sum of every output pixel.
    let n = (H * W) as f32;
    let weights_vec: Vec<f32> = (0..H * W).map(|i| 1.0 + i as f32 / n).collect();
    let weights = Tensor::<4>::from_data(TensorData::new(weights_vec, [1, 1, H, W]), &device);
    let loss = (warped.clone() * weights).sum();

    let grads = loss.backward();
    let image_grad = image
        .grad(&grads)
        .expect("flow_warp: image should receive gradients");
    let grid_grad = grid
        .grad(&grads)
        .expect("flow_warp: grid should receive gradients");

    let warped_vals = warped
        .to_data()
        .try_to_vec::<f32>()
        .expect("warped output is f32");
    let loss_val = loss.to_data().try_to_vec::<f32>().expect("loss is f32")[0];
    let ig = image_grad
        .to_data()
        .try_to_vec::<f32>()
        .expect("image grad is f32");
    let gg = grid_grad
        .to_data()
        .try_to_vec::<f32>()
        .expect("grid grad is f32");

    let ig_norm = l2_norm(&ig);
    let gg_norm = l2_norm(&gg);

    println!("warped shape: {:?}", warped.dims());
    println!("loss: {loss_val:.6}");
    println!(
        "d(loss)/d(image): ||g||_2 = {ig_norm:.6}, max |g| = {:.6}",
        max_abs(&ig)
    );
    println!(
        "d(loss)/d(grid):  ||g||_2 = {gg_norm:.6}, max |g| = {:.6}",
        max_abs(&gg)
    );

    assert_eq!(
        warped.dims(),
        [1, 1, H, W],
        "remap output shape must match the input image shape"
    );
    assert!(
        warped_vals.iter().all(|v| v.is_finite()),
        "remapped values must be finite"
    );
    assert!(loss_val.is_finite(), "loss must be finite");
    assert!(
        ig.iter().all(|v| v.is_finite()) && ig_norm > 1e-6,
        "image gradient must be finite and non-zero, norm={ig_norm}"
    );
    assert!(
        gg.iter().all(|v| v.is_finite()) && gg_norm > 1e-6,
        "grid gradient must be finite and non-zero, norm={gg_norm}"
    );
    println!("flow_warp OK: image and grid gradients are finite and non-zero");
}
