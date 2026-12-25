//! Shared test helpers for burn-kornia integration tests.
#![allow(dead_code)]

#[allow(unused_imports)]
use burn::tensor::{Device, DeviceKind, Tensor, TensorData};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

/// Backend requested via `BURN_KORNIA_BACKEND` (`flex` default, `cuda`, `wgpu`, `cpu`).
pub fn selected_backend() -> String {
    let b = std::env::var("BURN_KORNIA_BACKEND")
        .unwrap_or_else(|_| "flex".to_string())
        .trim()
        .to_lowercase();
    if b.is_empty() {
        "flex".to_string()
    } else {
        b
    }
}

/// Whether the selected backend supports nearest-neighbor `grid_sample_2d` forward.
///
/// Burn's Flex backend implements it natively, but Burn's CubeCL backends (CUDA, WGPU,
/// CubeCL CPU) panic for `InterpolateMode::Nearest` in this version. Tests that exercise
/// nearest forward on the plain device skip on those backends; bilinear coverage still runs.
pub fn nearest_supported() -> bool {
    selected_backend() == "flex"
}

/// Print a consistent skip message for tests skipped due to backend limitations.
pub fn skip_nearest(test_name: &str) {
    eprintln!(
        "[skip] {test_name}: nearest grid_sample_2d is unsupported on backend `{}` (Flex-only forward)",
        selected_backend()
    );
}

/// Waits for the GPU when the thread of a test ends.
///
/// A test that only checks a shape, or that panics, can leave work in the queue. If the program
/// exits while WGPU still has work to do, it can crash in the driver.
struct WaitForDevice(Device);

/// Number of test threads that use a device right now.
static ACTIVE: AtomicUsize = AtomicUsize::new(0);

impl WaitForDevice {
    fn new(device: Device) -> Self {
        ACTIVE.fetch_add(1, Ordering::SeqCst);
        Self(device)
    }
}

impl Drop for WaitForDevice {
    fn drop(&mut self) {
        // Burn's thread-locals may already be gone on this thread, so wait from a new one.
        let device = self.0.clone();
        let wait = std::thread::spawn(move || device.sync());
        if !matches!(wait.join(), Ok(Ok(()))) {
            eprintln!("could not wait for the device");
        }
        // The NVIDIA driver goes on compiling shaders in a thread of its own, and also crashes if
        // the program exits meanwhile. Nothing can wait for that, so pause when this may be the
        // last test.
        if ACTIVE.fetch_sub(1, Ordering::SeqCst) == 1 && selected_backend() == "wgpu" {
            std::thread::sleep(Duration::from_secs(3));
        }
    }
}

thread_local! {
    static WAIT_FOR_DEVICE: std::cell::OnceCell<WaitForDevice> =
        const { std::cell::OnceCell::new() };
}

/// Plain (non-autodiff) device for forward / finite-difference evaluations.
///
/// Defaults to CPU/Flex; set `BURN_KORNIA_BACKEND=cuda|wgpu|cpu` and compile with the
/// matching crate feature to run the same test suite on another backend.
pub fn base_device() -> Device {
    let device = open_device();
    WAIT_FOR_DEVICE.with(|wait| {
        wait.get_or_init(|| WaitForDevice::new(device.clone()));
    });
    device
}

fn open_device() -> Device {
    match selected_backend().as_str() {
        "flex" => {
            #[cfg(feature = "flex")]
            {
                Device::flex()
            }
            #[cfg(not(feature = "flex"))]
            {
                panic!("BURN_KORNIA_BACKEND=flex requires the `flex` feature");
            }
        }
        "cuda" => {
            #[cfg(feature = "cuda")]
            {
                Device::cuda(0)
            }
            #[cfg(not(feature = "cuda"))]
            {
                panic!("BURN_KORNIA_BACKEND=cuda requires compiling with --features cuda");
            }
        }
        "wgpu" => {
            #[cfg(feature = "wgpu")]
            {
                Device::wgpu(DeviceKind::DefaultDevice)
            }
            #[cfg(not(feature = "wgpu"))]
            {
                panic!("BURN_KORNIA_BACKEND=wgpu requires compiling with --features wgpu");
            }
        }
        "cpu" => {
            #[cfg(feature = "cpu")]
            {
                Device::cpu()
            }
            #[cfg(not(feature = "cpu"))]
            {
                panic!("BURN_KORNIA_BACKEND=cpu requires compiling with --features cpu");
            }
        }
        other => panic!("unsupported BURN_KORNIA_BACKEND={other}; expected flex|cuda|wgpu|cpu"),
    }
}

/// Autodiff-enabled device for backward passes (same backend as [`base_device`]).
pub fn autodiff_device() -> Device {
    base_device().autodiff()
}

/// Build a rank-1 f32 tensor from a slice on the plain Flex device.
pub fn tensor1(data: &[f32]) -> Tensor<1> {
    Tensor::from_data(TensorData::new(data.to_vec(), [data.len()]), &base_device())
}

/// Build a rank-3 f32 tensor from a flat slice on the plain Flex device.
pub fn tensor3(data: &[f32], shape: [usize; 3]) -> Tensor<3> {
    Tensor::from_data(TensorData::new(data.to_vec(), shape), &base_device())
}

/// Build a rank-4 f32 tensor from a flat slice on the plain Flex device.
pub fn tensor4(data: &[f32], shape: [usize; 4]) -> Tensor<4> {
    Tensor::from_data(TensorData::new(data.to_vec(), shape), &base_device())
}

/// Build a rank-1 f32 tensor on the supplied device (autodiff or plain).
pub fn tensor1_on(data: &[f32], device: &Device) -> Tensor<1> {
    Tensor::from_data(TensorData::new(data.to_vec(), [data.len()]), device)
}

/// Build a rank-3 f32 tensor on the supplied device (autodiff or plain).
pub fn tensor3_on(data: &[f32], shape: [usize; 3], device: &Device) -> Tensor<3> {
    Tensor::from_data(TensorData::new(data.to_vec(), shape), device)
}

/// Build a rank-4 f32 tensor on the supplied device (autodiff or plain).
pub fn tensor4_on(data: &[f32], shape: [usize; 4], device: &Device) -> Tensor<4> {
    Tensor::from_data(TensorData::new(data.to_vec(), shape), device)
}

/// Extract tensor values as `Vec<f32>` (works for plain and autodiff tensors).
pub fn to_vec<const D: usize>(t: &Tensor<D>) -> Vec<f32> {
    t.to_data()
        .try_to_vec::<f32>()
        .expect("tensor must contain f32 values")
}

/// Extract a scalar value from a `[1]` tensor.
pub fn scalar(t: &Tensor<1>) -> f32 {
    to_vec(t)[0]
}

/// Maximum absolute difference between two equally-sized slices.
pub fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(
        a.len(),
        b.len(),
        "max_abs_diff: length mismatch {} vs {}",
        a.len(),
        b.len()
    );
    a.iter()
        .zip(b)
        .fold(0.0f32, |m, (x, y)| m.max((x - y).abs()))
}

/// Assert element-wise closeness `|a - b| <= atol + rtol * |b|` with a descriptive message.
pub fn assert_close(actual: &[f32], expected: &[f32], atol: f32, rtol: f32, ctx: &str) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "{ctx}: length mismatch {} vs {}",
        actual.len(),
        expected.len()
    );
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        let err = (a - e).abs();
        let tol = atol + rtol * e.abs();
        assert!(
            err <= tol && a.is_finite() && e.is_finite(),
            "{ctx}: mismatch at index {i}: actual={a} expected={e} abs_err={err} tol={tol}"
        );
    }
}

/// Central finite differences of a scalar function `f` at `x` with step `eps`.
pub fn central_diff<F: Fn(&[f32]) -> f32>(x: &[f32], eps: f32, f: F) -> Vec<f32> {
    let mut out = Vec::with_capacity(x.len());
    for i in 0..x.len() {
        let mut xp = x.to_vec();
        let mut xm = x.to_vec();
        xp[i] += eps;
        xm[i] -= eps;
        out.push((f(&xp) - f(&xm)) / (2.0 * eps));
    }
    out
}

/// Compare analytic/autodiff gradients against numeric finite differences.
/// Returns `(max_abs_error, max_rel_error)` and panics if outside tolerance.
pub fn assert_grad_close(analytic: &[f32], numeric: &[f32], atol: f32, rtol: f32, ctx: &str) {
    assert_eq!(analytic.len(), numeric.len(), "{ctx}: grad length mismatch");
    let mut max_abs = 0.0f32;
    let mut max_rel = 0.0f32;
    for (i, (a, n)) in analytic.iter().zip(numeric).enumerate() {
        let err = (a - n).abs();
        let rel = err / (n.abs().max(1e-6));
        max_abs = max_abs.max(err);
        max_rel = max_rel.max(rel);
        let tol = atol + rtol * n.abs();
        assert!(
            err <= tol && a.is_finite() && n.is_finite(),
            "{ctx}: grad mismatch at index {i}: autodiff={a} numeric={n} abs_err={err} rel_err={rel} tol={tol}"
        );
    }
    eprintln!("[grad-check] {ctx}: max_abs_err={max_abs:.6e} max_rel_err={max_rel:.6e}");
}
