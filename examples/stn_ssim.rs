//! STN-style example: learnable affine warp + SSIM backward into the affine matrix.
//!
//! Run with: `cargo run --example stn_ssim`

use burn::tensor::{Device, Tensor, TensorData};
use burn_kornia::losses::ssim;
use burn_kornia::ops::warp_affine;
use burn_kornia::WarpOptions;

fn main() {
    let device = Device::flex().autodiff();

    // 1x1x8x8 synthetic image: a smooth vertical gradient.
    let mut image_data = Vec::with_capacity(64);
    for y in 0..8 {
        for x in 0..8 {
            image_data.push((x as f32 + 2.0 * y as f32) / 21.0);
        }
    }
    let image: Tensor<4> =
        Tensor::from_data(TensorData::new(image_data.clone(), [1, 1, 8, 8]), &device)
            .require_grad();

    // Learnable 2x3 affine matrix (normalized output -> normalized input coords).
    let affine: Tensor<3> =
        Tensor::from_floats([[[1.0f32, 0.0, 0.05], [0.0, 1.0, -0.03]]], &device).require_grad();

    // Target image is the same gradient shifted by a small translation.
    let target: Tensor<4> = Tensor::from_data(TensorData::new(image_data, [1, 1, 8, 8]), &device);

    let warped = warp_affine(
        image.clone(),
        affine.clone(),
        (8, 8),
        WarpOptions::default(),
    );
    let loss = ssim(warped, target, 3, 1.0);

    let grads = loss.backward();
    let affine_grad = affine
        .grad(&grads)
        .expect("affine matrix should receive gradients");
    let image_grad = image.grad(&grads).expect("image should receive gradients");

    let loss_val: Vec<f32> = loss.to_data().try_to_vec().unwrap();
    let affine_grad_val: Vec<f32> = affine_grad.to_data().try_to_vec().unwrap();
    let image_grad_val: Vec<f32> = image_grad.to_data().try_to_vec().unwrap();

    println!("SSIM loss: {loss_val:?}");
    println!("d(loss)/d(affine) = {affine_grad_val:?}");
    println!(
        "image gradient has {} elements, max |g| = {:.6}",
        image_grad_val.len(),
        image_grad_val.iter().fold(0.0f32, |m, v| m.max(v.abs()))
    );

    assert!(affine_grad_val.iter().any(|g| g.abs() > 1e-6));
    assert!(image_grad_val.iter().any(|g| g.abs() > 1e-6));
}
