//! Shared by the examples.

use burn::tensor::Device;

/// Device named by the environment variable `BURN_KORNIA_BACKEND` (default `flex`, the CPU).
pub fn select_base_device() -> Device {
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
