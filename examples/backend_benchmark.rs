//! Device-selectable micro-benchmark for CPU/Flex, CUDA, and WGPU backends.
//!
//! Select the backend with `BURN_KORNIA_BACKEND` (`flex`, `cuda`, `wgpu`, `cpu`; default
//! `flex`). The corresponding crate feature must be enabled at compile time, e.g.:
//!
//! ```bash
//! BURN_KORNIA_BACKEND=cuda cargo run --release --features cuda --example backend_benchmark
//! ```
//!
//! Prints forward/backward milliseconds per op for `warp_affine`, `gaussian_blur2d`, and
//! `ssim`. Uses only `std::time::Instant` (no extra dependencies).

use burn::tensor::{Device, Tensor, TensorData};
use burn_kornia::losses::ssim;
use burn_kornia::ops::{gaussian_blur2d, warp_affine};
use burn_kornia::{PaddingMode, WarpOptions};
use std::time::Instant;

fn select_base_device() -> Device {
    let backend = std::env::var("BURN_KORNIA_BACKEND")
        .unwrap_or_else(|_| "flex".to_string())
        .trim()
        .to_lowercase();
    match backend.as_str() {
        "" | "flex" => {
            #[cfg(feature = "flex")]
            {
                Device::flex()
            }
            #[cfg(not(feature = "flex"))]
            {
                panic!("BURN_KORNIA_BACKEND=flex but crate built without `flex` feature");
            }
        }
        "cuda" => {
            #[cfg(feature = "cuda")]
            {
                Device::cuda(0)
            }
            #[cfg(not(feature = "cuda"))]
            {
                panic!("BURN_KORNIA_BACKEND=cuda but crate built without `cuda` feature");
            }
        }
        "wgpu" => {
            #[cfg(feature = "wgpu")]
            {
                Device::wgpu(burn::tensor::DeviceKind::DefaultDevice)
            }
            #[cfg(not(feature = "wgpu"))]
            {
                panic!("BURN_KORNIA_BACKEND=wgpu but crate built without `wgpu` feature");
            }
        }
        "cpu" => {
            #[cfg(feature = "cpu")]
            {
                Device::cpu()
            }
            #[cfg(not(feature = "cpu"))]
            {
                panic!("BURN_KORNIA_BACKEND=cpu but crate built without `cpu` feature");
            }
        }
        other => panic!("unsupported BURN_KORNIA_BACKEND={other}; expected flex|cuda|wgpu|cpu"),
    }
}

fn data4(n: usize, c: usize, h: usize, w: usize) -> Tensor<4> {
    let len = n * c * h * w;
    let vals: Vec<f32> = (0..len).map(|i| ((i * 37 % 101) as f32) / 101.0).collect();
    let device = select_base_device();
    Tensor::from_data(TensorData::new(vals, [n, c, h, w]), &device)
}

fn main() {
    let backend = std::env::var("BURN_KORNIA_BACKEND")
        .unwrap_or_else(|_| "flex".to_string())
        .trim()
        .to_lowercase();
    let backend = if backend.is_empty() {
        "flex".to_string()
    } else {
        backend
    };
    println!("backend_benchmark: backend={backend}, warmup=2, timed=5 iterations per op");

    // warp_affine [1,3,32,32]
    {
        let device = select_base_device().autodiff();
        let image = Tensor::<4>::from_data(
            TensorData::new(
                (0..3 * 32 * 32)
                    .map(|i| ((i * 37 % 101) as f32) / 101.0)
                    .collect::<Vec<f32>>(),
                [1, 3, 32, 32],
            ),
            &device,
        )
        .require_grad();
        let affine = Tensor::<3>::from_floats([[[1.0f32, 0.0, 0.05], [0.0, 1.0, -0.03]]], &device)
            .require_grad();
        let mut fwd = 0.0f64;
        let mut bwd = 0.0f64;
        for it in 0..7 {
            let t0 = Instant::now();
            let warped = warp_affine(
                image.clone(),
                affine.clone(),
                (32, 32),
                WarpOptions::default(),
            );
            let _ = warped.to_data();
            if it >= 2 {
                fwd += t0.elapsed().as_secs_f64();
            }
            let t1 = Instant::now();
            let loss = warped.sum();
            let grads = loss.backward();
            let _ = image.grad(&grads).expect("image grad");
            let _ = affine.grad(&grads).expect("affine grad");
            if it >= 2 {
                bwd += t1.elapsed().as_secs_f64();
            }
        }
        println!(
            "warp_affine [1,3,32,32]:      forward {:.3} ms/op, backward {:.3} ms/op",
            fwd / 5.0 * 1000.0,
            bwd / 5.0 * 1000.0
        );
    }

    // gaussian_blur2d [1,3,32,32]
    {
        let device = select_base_device().autodiff();
        let image = Tensor::<4>::from_data(
            TensorData::new(
                (0..3 * 32 * 32)
                    .map(|i| ((i * 37 % 101) as f32) / 101.0)
                    .collect::<Vec<f32>>(),
                [1, 3, 32, 32],
            ),
            &device,
        )
        .require_grad();
        let mut fwd = 0.0f64;
        let mut bwd = 0.0f64;
        for it in 0..7 {
            let t0 = Instant::now();
            let blurred =
                gaussian_blur2d(image.clone(), (5, 5), (1.0, 1.0), PaddingMode::Reflection);
            let _ = blurred.to_data();
            if it >= 2 {
                fwd += t0.elapsed().as_secs_f64();
            }
            let t1 = Instant::now();
            let loss = blurred.sum();
            let grads = loss.backward();
            let _ = image.grad(&grads).expect("image grad");
            if it >= 2 {
                bwd += t1.elapsed().as_secs_f64();
            }
        }
        println!(
            "gaussian_blur2d [1,3,32,32]:  forward {:.3} ms/op, backward {:.3} ms/op",
            fwd / 5.0 * 1000.0,
            bwd / 5.0 * 1000.0
        );
    }

    // ssim [1,1,64,64], window 11
    {
        let pred = data4(1, 1, 64, 64).autodiff().require_grad();
        let target = data4(1, 1, 64, 64).autodiff();
        let mut fwd = 0.0f64;
        let mut bwd = 0.0f64;
        for it in 0..7 {
            let t0 = Instant::now();
            let loss = ssim(pred.clone(), target.clone(), 11, 1.5);
            let _ = loss.to_data();
            if it >= 2 {
                fwd += t0.elapsed().as_secs_f64();
            }
            let t1 = Instant::now();
            let grads = loss.backward();
            let _ = pred.grad(&grads).expect("pred grad");
            if it >= 2 {
                bwd += t1.elapsed().as_secs_f64();
            }
        }
        println!(
            "ssim [1,1,64,64] (k=11):      forward {:.3} ms/op, backward {:.3} ms/op",
            fwd / 5.0 * 1000.0,
            bwd / 5.0 * 1000.0
        );
    }

    println!("backend_benchmark OK: backend={backend}");
}
