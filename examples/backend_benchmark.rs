//! Time operations on a batch of 8 RGB 256x256 images.
//!
//! Select the backend with `BURN_KORNIA_BACKEND` (`flex`, `wgpu`, `cuda` or `cpu`) and enable
//! the matching feature:
//!
//! ```bash
//! BURN_KORNIA_BACKEND=wgpu cargo run --release --features wgpu --example backend_benchmark
//! ```
//!
//! Prints the median time of the forward pass alone and of forward plus backward. Each
//! measurement ends by reading one scalar back, so queued GPU work is included.

use burn::tensor::{Device, Distribution, Tensor};
use burn_kornia::{
    color_jitter, gaussian_blur2d, ms_ssim, photometric_loss, resize, ssim, warp_affine,
    warp_perspective, ColorJitterConfig, PaddingMode, PhotometricLossConfig, WarpOptions,
};
use std::time::Instant;

const BATCH: usize = 8;
const SIZE: usize = 256;
const WARMUP: usize = 5;
const RUNS: usize = 30;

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

fn sync(t: Tensor<1>) {
    let value = t.into_data().try_to_vec::<f32>().unwrap()[0];
    assert!(value.is_finite());
}

fn median_ms(mut run: impl FnMut()) -> f64 {
    let mut times: Vec<f64> = (0..WARMUP + RUNS)
        .map(|_| {
            let start = Instant::now();
            run();
            start.elapsed().as_secs_f64() * 1e3
        })
        .skip(WARMUP)
        .collect();
    times.sort_by(f64::total_cmp);
    times[RUNS / 2]
}

/// `op` reduces its result to a scalar; gradients are taken with respect to the image.
fn bench(name: &str, image: &Tensor<4>, op: impl Fn(Tensor<4>) -> Tensor<1>) {
    let forward = median_ms(|| sync(op(image.clone().inner())));
    let train = median_ms(|| {
        let x = image.clone().detach().require_grad();
        let grads = op(x.clone()).backward();
        sync(x.grad(&grads).unwrap().sum());
    });
    println!("| `{name}` | {forward:.2} | {train:.2} |");
}

fn main() {
    let device = select_base_device().autodiff();
    let shape = [BATCH, 3, SIZE, SIZE];
    let image = Tensor::<4>::random(shape, Distribution::Default, &device);
    let hw = (SIZE, SIZE);
    // Operands must live on the same kind of device (plain or autodiff) as the image.
    let on = |x: &Tensor<4>| x.device();
    let target = |x: &Tensor<4>| Tensor::<4>::ones(shape, &on(x)) * 0.5;

    println!("| Operation | Forward (ms) | Forward + backward (ms) |");
    println!("|---|---|---|");
    bench("warp_affine", &image, |x| {
        let m = Tensor::<3>::from_floats([[[0.9, 0.2, 0.05], [-0.2, 0.9, -0.03]]], &on(&x))
            .expand([BATCH, 2, 3]);
        warp_affine(x, m, hw, WarpOptions::new()).mean()
    });
    bench("warp_perspective", &image, |x| {
        let m = Tensor::<3>::from_floats(
            [[[0.9, 0.2, 0.05], [-0.2, 0.9, -0.03], [0.1, 0.05, 1.0]]],
            &on(&x),
        )
        .expand([BATCH, 3, 3]);
        warp_perspective(x, m, hw, WarpOptions::new()).mean()
    });
    bench("resize to 512x512", &image, |x| {
        resize(x, (2 * SIZE, 2 * SIZE), WarpOptions::new()).mean()
    });
    bench("gaussian_blur2d 5x5", &image, |x| {
        gaussian_blur2d(x, (5, 5), (1.0, 1.0), PaddingMode::Reflection).mean()
    });
    bench("color_jitter", &image, |x| {
        let config = ColorJitterConfig {
            brightness: (0.8, 1.2),
            contrast: (0.8, 1.2),
            saturation: (0.8, 1.2),
            hue: (-15.0, 15.0),
            same_on_batch: false,
        };
        color_jitter(x, config, 7).0.mean()
    });
    bench("ssim", &image, |x| ssim(x.clone(), target(&x), 11, 1.5));
    bench("ms_ssim", &image, |x| {
        ms_ssim(x.clone(), target(&x), 11, 1.5)
    });
    bench("photometric_loss", &image, |x| {
        photometric_loss(x.clone(), target(&x), PhotometricLossConfig::default())
    });
}
