mod common;
use burn::tensor::ops::{GridSampleOptions, GridSamplePaddingMode, InterpolateMode};
use burn::tensor::Tensor;
use common::*;

#[test]
fn smoke_autodiff_grad_and_fd() {
    let dev = autodiff_device();
    let x = tensor1_on(&[1.0, 2.0, 3.0], &dev).require_grad();
    let y = (x.clone() * x.clone()).sum();
    let grads = y.backward();
    let g = to_vec(&x.grad(&grads).expect("grad"));
    assert_close(&g, &[2.0, 4.0, 6.0], 1e-5, 1e-5, "analytic grad");
    let f = |v: &[f32]| -> f32 { v.iter().map(|z| z * z).sum() };
    let num = central_diff(&[1.0, 2.0, 3.0], 1e-3, f);
    assert_grad_close(&g, &num, 1e-3, 1e-3, "x^2 grad");
}

#[test]
fn smoke_grid_sample_backward() {
    let dev = autodiff_device();
    let img = tensor4_on(&[1.0, 2.0, 3.0, 4.0], [1, 1, 2, 2], &dev).require_grad();
    let grid = tensor4_on(
        &[0.25, -0.25, -0.25, 0.5, 0.5, 0.25, -0.5, -0.5],
        [1, 2, 2, 2],
        &dev,
    )
    .require_grad();
    let opts = GridSampleOptions::new(InterpolateMode::Bilinear)
        .with_padding_mode(GridSamplePaddingMode::Zeros)
        .with_align_corners(true);
    let out = img.clone().grid_sample_2d(grid.clone(), opts);
    let loss = (out * tensor4_on(&[1.0, 2.0, 3.0, 4.0], [1, 1, 2, 2], &dev)).sum();
    let grads = loss.backward();
    let gi = to_vec(&img.grad(&grads).expect("img grad"));
    let gg = to_vec(&grid.grad(&grads).expect("grid grad"));
    eprintln!("img grad={gi:?} grid grad={gg:?}");
    assert!(gi.iter().any(|v| v.abs() > 1e-6));
    assert!(gg.iter().any(|v| v.abs() > 1e-6));
    let _ = Tensor::<4>::zeros([2, 3, 4, 5], &base_device());
}
