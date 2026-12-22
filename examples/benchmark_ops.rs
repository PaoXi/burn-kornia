//! Timing benchmark for core burn-kornia ops (forward and backward) using only
//! `std::time::Instant` — no extra dependencies.
//!
//! Times `warp_affine` and `gaussian_blur2d` on `[1, 3, 32, 32]` and `ssim` on
//! `[1, 1, 64, 64]`. Each op runs a few warmup iterations, then a few timed
//! iterations; outputs are checked for finiteness and averages are printed in
//! milliseconds per op.
//!
//! Run with: `cargo run --example benchmark_ops`

use std::hint::black_box;
use std::time::Instant;

use burn::tensor::{Device, Tensor, TensorData};
use burn_kornia::{gaussian_blur2d, ssim, warp_affine, PaddingMode, WarpOptions};

const WARMUP: usize = 2;
const ITERS: usize = 3;

/// Deterministic smooth image `[1, C, H, W]` with values in `[0, 1]`.
fn make_image(c: usize, h: usize, w: usize) -> Vec<f32> {
    let mut v = Vec::with_capacity(c * h * w);
    for ch in 0..c {
        for y in 0..h {
            for x in 0..w {
                let fx = x as f32 / (w - 1) as f32;
                let fy = y as f32 / (h - 1) as f32;
                v.push((0.2 + 0.5 * fx + 0.2 * fy + 0.05 * ch as f32).sin().abs());
            }
        }
    }
    v
}

/// Average a list of per-iteration durations in milliseconds.
fn avg_ms(total: std::time::Duration, iters: usize) -> f64 {
    total.as_secs_f64() * 1000.0 / iters as f64
}

/// Benchmark `warp_affine` forward + backward on `[1, 3, 32, 32]`.
fn bench_warp_affine(device: &Device) {
    let shape = [1, 3, 32, 32];
    let image: Tensor<4> =
        Tensor::from_data(TensorData::new(make_image(3, 32, 32), shape), device).require_grad();
    let affine: Tensor<3> =
        Tensor::from_floats([[[1.0f32, 0.05, 0.02], [-0.05, 1.0, -0.02]]], device).require_grad();
    let opts = WarpOptions::default();

    let mut fwd_total = std::time::Duration::ZERO;
    let mut bwd_total = std::time::Duration::ZERO;
    for iter in 0..(WARMUP + ITERS) {
        let t0 = Instant::now();
        let out = warp_affine(image.clone(), affine.clone(), (32, 32), opts);
        let out_vals = out.to_data().try_to_vec::<f32>().expect("output is f32");
        let fwd = t0.elapsed();

        let t1 = Instant::now();
        let loss = out.sum();
        let grads = loss.backward();
        let g = image.grad(&grads).expect("image grad");
        let g_vals = g.to_data().try_to_vec::<f32>().expect("grad is f32");
        let bwd = t1.elapsed();

        assert!(
            out_vals.iter().all(|v| v.is_finite()) && g_vals.iter().all(|v| v.is_finite()),
            "warp_affine outputs and grads must be finite"
        );
        black_box(&out_vals);
        black_box(&g_vals);

        if iter >= WARMUP {
            fwd_total += fwd;
            bwd_total += bwd;
        }
    }
    println!(
        "warp_affine [1,3,32,32]:      forward {:.3} ms/op, backward {:.3} ms/op",
        avg_ms(fwd_total, ITERS),
        avg_ms(bwd_total, ITERS)
    );
}

/// Benchmark `gaussian_blur2d` forward + backward on `[1, 3, 32, 32]`.
fn bench_gaussian_blur2d(device: &Device) {
    let shape = [1, 3, 32, 32];
    let image: Tensor<4> =
        Tensor::from_data(TensorData::new(make_image(3, 32, 32), shape), device).require_grad();

    let mut fwd_total = std::time::Duration::ZERO;
    let mut bwd_total = std::time::Duration::ZERO;
    for iter in 0..(WARMUP + ITERS) {
        let t0 = Instant::now();
        let out = gaussian_blur2d(image.clone(), (5, 5), (1.0, 1.0), PaddingMode::Border);
        let out_vals = out.to_data().try_to_vec::<f32>().expect("output is f32");
        let fwd = t0.elapsed();

        let t1 = Instant::now();
        let loss = out.sum();
        let grads = loss.backward();
        let g = image.grad(&grads).expect("image grad");
        let g_vals = g.to_data().try_to_vec::<f32>().expect("grad is f32");
        let bwd = t1.elapsed();

        assert!(
            out_vals.iter().all(|v| v.is_finite()) && g_vals.iter().all(|v| v.is_finite()),
            "gaussian_blur2d outputs and grads must be finite"
        );
        black_box(&out_vals);
        black_box(&g_vals);

        if iter >= WARMUP {
            fwd_total += fwd;
            bwd_total += bwd;
        }
    }
    println!(
        "gaussian_blur2d [1,3,32,32]:  forward {:.3} ms/op, backward {:.3} ms/op",
        avg_ms(fwd_total, ITERS),
        avg_ms(bwd_total, ITERS)
    );
}

/// Benchmark `ssim` forward + backward on `[1, 1, 64, 64]`.
fn bench_ssim(device: &Device) {
    let shape = [1, 1, 64, 64];
    let pred: Tensor<4> =
        Tensor::from_data(TensorData::new(make_image(1, 64, 64), shape), device).require_grad();
    let target_vals: Vec<f32> = make_image(1, 64, 64)
        .into_iter()
        .map(|v| (v * 0.9 + 0.05).clamp(0.0, 1.0))
        .collect();
    let target: Tensor<4> = Tensor::from_data(TensorData::new(target_vals, shape), device);

    let mut fwd_total = std::time::Duration::ZERO;
    let mut bwd_total = std::time::Duration::ZERO;
    for iter in 0..(WARMUP + ITERS) {
        let t0 = Instant::now();
        let loss = ssim(pred.clone(), target.clone(), 11, 1.5);
        let loss_vals = loss.to_data().try_to_vec::<f32>().expect("loss is f32");
        let fwd = t0.elapsed();

        let t1 = Instant::now();
        let grads = loss.backward();
        let g = pred.grad(&grads).expect("pred grad");
        let g_vals = g.to_data().try_to_vec::<f32>().expect("grad is f32");
        let bwd = t1.elapsed();

        assert!(
            loss_vals.iter().all(|v| v.is_finite()) && g_vals.iter().all(|v| v.is_finite()),
            "ssim loss and grads must be finite"
        );
        black_box(&loss_vals);
        black_box(&g_vals);

        if iter >= WARMUP {
            fwd_total += fwd;
            bwd_total += bwd;
        }
    }
    println!(
        "ssim [1,1,64,64] (k=11):      forward {:.3} ms/op, backward {:.3} ms/op",
        avg_ms(fwd_total, ITERS),
        avg_ms(bwd_total, ITERS)
    );
}

fn main() {
    let device = Device::flex().autodiff();
    println!(
        "benchmark_ops: {WARMUP} warmup + {ITERS} timed iterations per op (debug-friendly sizes)"
    );
    bench_warp_affine(&device);
    bench_gaussian_blur2d(&device);
    bench_ssim(&device);
    println!("benchmark_ops OK: all outputs and gradients finite");
}
