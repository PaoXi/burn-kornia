//! Tests for the combined photometric loss.

mod common;

use burn::tensor::Tensor;
use burn_kornia::{charbonnier, photometric_loss, ssim, PhotometricLossConfig};
use common::*;

fn cfg(alpha: f32, window_size: usize, sigma: f32, eps: f32) -> PhotometricLossConfig {
    PhotometricLossConfig {
        alpha,
        window_size,
        sigma,
        eps,
    }
}

fn small_inputs() -> ([f32; 25], [f32; 25]) {
    let pred = [
        0.10, 0.35, 0.60, 0.80, 0.25, 0.45, 0.70, 0.90, 0.15, 0.50, 0.20, 0.55, 0.85, 0.30, 0.65,
        0.40, 0.75, 0.05, 0.60, 0.95, 0.30, 0.50, 0.70, 0.20, 0.80,
    ];
    let target = [
        0.15, 0.30, 0.55, 0.75, 0.35, 0.40, 0.65, 0.85, 0.25, 0.45, 0.25, 0.50, 0.80, 0.35, 0.60,
        0.35, 0.70, 0.10, 0.55, 0.90, 0.25, 0.45, 0.75, 0.25, 0.75,
    ];
    (pred, target)
}

/// alpha = 1.0 must equal the SSIM term alone.
/// Tolerance 1e-6 (exact same tensor arithmetic up to scalar multiply by 1.0).
#[test]
fn photometric_alpha_one_equals_ssim() {
    let (p, t) = small_inputs();
    let pred = tensor4(&p, [1, 1, 5, 5]);
    let target = tensor4(&t, [1, 1, 5, 5]);
    let got = scalar(&photometric_loss(
        pred.clone(),
        target.clone(),
        cfg(1.0, 3, 1.0, 0.1),
    ));
    let expected = scalar(&ssim(pred, target, 3, 1.0));
    assert!(
        (got - expected).abs() < 1e-6,
        "alpha=1: photometric={got} vs ssim={expected}"
    );
}

/// alpha = 0.0 must equal the Charbonnier term alone.
/// Tolerance 1e-6.
#[test]
fn photometric_alpha_zero_equals_charbonnier() {
    let (p, t) = small_inputs();
    let pred = tensor4(&p, [1, 1, 5, 5]);
    let target = tensor4(&t, [1, 1, 5, 5]);
    let got = scalar(&photometric_loss(
        pred.clone(),
        target.clone(),
        cfg(0.0, 3, 1.0, 0.1),
    ));
    let expected = scalar(&charbonnier(pred, target, 0.1));
    assert!(
        (got - expected).abs() < 1e-6,
        "alpha=0: photometric={got} vs charbonnier={expected}"
    );
}

/// alpha = 0.5 must equal 0.5 * (ssim + charbonnier).
/// Tolerance 1e-5 (f32 accumulation across mixing and summation order).
#[test]
fn photometric_alpha_half_is_average() {
    let (p, t) = small_inputs();
    let pred = tensor4(&p, [1, 1, 5, 5]);
    let target = tensor4(&t, [1, 1, 5, 5]);
    let got = scalar(&photometric_loss(
        pred.clone(),
        target.clone(),
        cfg(0.5, 3, 1.0, 0.1),
    ));
    let s = scalar(&ssim(pred.clone(), target.clone(), 3, 1.0));
    let c = scalar(&charbonnier(pred, target, 0.1));
    let expected = 0.5 * (s + c);
    assert!(
        (got - expected).abs() < 1e-5,
        "alpha=0.5: photometric={got} vs 0.5*(ssim+c)={expected} (ssim={s}, charb={c})"
    );
}

/// Default config field values.
#[test]
fn photometric_default_fields() {
    let d = PhotometricLossConfig::default();
    assert_eq!(d.alpha, 0.5);
    assert_eq!(d.window_size, 11);
    assert_eq!(d.sigma, 1.5);
    assert_eq!(d.eps, 1e-3);
}

/// Default config runs on a 16x16 input and is finite.
#[test]
fn photometric_default_runs_on_16x16() {
    let n = 16 * 16;
    let pred_data: Vec<f32> = (0..n)
        .map(|i| (i as f32 * 0.013).sin() * 0.5 + 0.5)
        .collect();
    let target_data: Vec<f32> = (0..n)
        .map(|i| (i as f32 * 0.017 + 0.2).cos() * 0.5 + 0.5)
        .collect();
    let pred = tensor4(&pred_data, [1, 1, 16, 16]);
    let target = tensor4(&target_data, [1, 1, 16, 16]);
    let val = scalar(&photometric_loss(
        pred,
        target,
        PhotometricLossConfig::default(),
    ));
    assert!(
        val.is_finite(),
        "default photometric loss must be finite, got {val}"
    );
    assert!(
        val >= 0.0,
        "photometric loss should be non-negative, got {val}"
    );
}

/// Photometric loss is symmetric in (pred, target).
#[test]
fn photometric_symmetric() {
    let (p, t) = small_inputs();
    let a = tensor4(&p, [1, 1, 5, 5]);
    let b = tensor4(&t, [1, 1, 5, 5]);
    let ab = scalar(&photometric_loss(
        a.clone(),
        b.clone(),
        cfg(0.25, 3, 1.0, 0.1),
    ));
    let ba = scalar(&photometric_loss(b, a, cfg(0.25, 3, 1.0, 0.1)));
    assert!((ab - ba).abs() < 1e-5, "symmetry: {ab} vs {ba}");
}

// ---------------------------------------------------------------------------
// Gradient checks
// ---------------------------------------------------------------------------

fn t4_autodiff(data: &[f32], shape: [usize; 4], device: &burn::tensor::Device) -> Tensor<4> {
    tensor4_on(data, shape, device).require_grad()
}

/// Autodiff gradients vs central finite differences for alpha=0.25 and alpha=0.5,
/// w.r.t. both pred and target.
///
/// f32 central FD with h=1e-2 (as prescribed for the SSIM branch; the loss is
/// smooth but f32 cancellation limits smaller h). Tolerance: atol=5e-3,
/// rtol=2e-2 — the SSIM term mixes conv outputs and products so its f32 FD
/// error is larger than the pure pixel loss, and the documented tolerance
/// absorbs f32 accumulation. Max errors are printed via assert_grad_close.
#[test]
fn photometric_grad_alpha_025_and_05() {
    let pred_data = [
        0.20f32, 0.55, 0.80, 0.35, 0.60, 0.90, 0.15, 0.45, 0.70, 0.25, 0.50, 0.85, 0.40, 0.65,
        0.10, 0.75,
    ];
    let target_data = [
        0.30f32, 0.45, 0.65, 0.50, 0.50, 0.75, 0.25, 0.60, 0.55, 0.35, 0.45, 0.70, 0.55, 0.55,
        0.20, 0.65,
    ];
    let shape = [1, 1, 4, 4];
    let h = 1e-2f32;
    let window = 3usize;
    let sigma = 1.0f32;
    let eps = 0.1f32;

    for &alpha in &[0.25f32, 0.5f32] {
        let config = cfg(alpha, window, sigma, eps);

        let dev = autodiff_device();
        let pred = t4_autodiff(&pred_data, shape, &dev);
        let target = t4_autodiff(&target_data, shape, &dev);
        let loss = photometric_loss(pred.clone(), target.clone(), config);
        let grads = loss.backward();
        let grad_pred = to_vec(&pred.grad(&grads).expect("pred grad must exist"));
        let grad_target = to_vec(&target.grad(&grads).expect("target grad must exist"));

        let num_pred = central_diff(&pred_data, h, |x| {
            scalar(&photometric_loss(
                tensor4(x, shape),
                tensor4(&target_data, shape),
                config,
            ))
        });
        let num_target = central_diff(&target_data, h, |x| {
            scalar(&photometric_loss(
                tensor4(&pred_data, shape),
                tensor4(x, shape),
                config,
            ))
        });

        assert_grad_close(
            &grad_pred,
            &num_pred,
            5e-3,
            2e-2,
            &format!("photometric alpha={alpha} grad wrt pred"),
        );
        assert_grad_close(
            &grad_target,
            &num_target,
            5e-3,
            2e-2,
            &format!("photometric alpha={alpha} grad wrt target"),
        );
    }
}

// ---------------------------------------------------------------------------
// Panic / precondition tests
// ---------------------------------------------------------------------------

#[test]
#[should_panic(expected = "photometric_loss")]
fn photometric_panics_alpha_gt_one() {
    let a = tensor4(&[0.5f32; 25], [1, 1, 5, 5]);
    let b = tensor4(&[0.5f32; 25], [1, 1, 5, 5]);
    let _ = photometric_loss(a, b, cfg(1.01, 3, 1.0, 0.1));
}

#[test]
#[should_panic(expected = "photometric_loss")]
fn photometric_panics_alpha_lt_zero() {
    let a = tensor4(&[0.5f32; 25], [1, 1, 5, 5]);
    let b = tensor4(&[0.5f32; 25], [1, 1, 5, 5]);
    let _ = photometric_loss(a, b, cfg(-0.01, 3, 1.0, 0.1));
}

#[test]
#[should_panic(expected = "photometric_loss")]
fn photometric_panics_alpha_nan() {
    let a = tensor4(&[0.5f32; 25], [1, 1, 5, 5]);
    let b = tensor4(&[0.5f32; 25], [1, 1, 5, 5]);
    let _ = photometric_loss(a, b, cfg(f32::NAN, 3, 1.0, 0.1));
}

#[test]
#[should_panic(expected = "photometric_loss")]
fn photometric_panics_shape_mismatch() {
    let a = tensor4(&[0.5f32; 25], [1, 1, 5, 5]);
    let b = tensor4(&[0.5f32; 20], [1, 1, 4, 5]);
    let _ = photometric_loss(a, b, cfg(0.5, 3, 1.0, 0.1));
}

#[test]
#[should_panic(expected = "photometric_loss")]
fn photometric_panics_zero_dim() {
    // [1, 1, 0, 5] has no elements; TensorData with zero-sized dim.
    let a = tensor4(&[], [1, 1, 0, 5]);
    let b = tensor4(&[], [1, 1, 0, 5]);
    let _ = photometric_loss(a, b, cfg(0.5, 3, 1.0, 0.1));
}

#[test]
#[should_panic(expected = "eps must be finite and > 0")]
fn photometric_panics_invalid_eps() {
    let a = tensor4(&[0.5f32; 25], [1, 1, 5, 5]);
    let b = tensor4(&[0.5f32; 25], [1, 1, 5, 5]);
    let _ = photometric_loss(a, b, cfg(0.5, 3, 1.0, 0.0));
}

#[test]
#[should_panic(expected = "window_size must be positive and odd")]
fn photometric_panics_invalid_window_even() {
    let a = tensor4(&[0.5f32; 25], [1, 1, 5, 5]);
    let b = tensor4(&[0.5f32; 25], [1, 1, 5, 5]);
    let _ = photometric_loss(a, b, cfg(0.5, 4, 1.0, 0.1));
}

#[test]
#[should_panic(expected = "window_size must be positive and odd")]
fn photometric_panics_invalid_window_zero() {
    let a = tensor4(&[0.5f32; 25], [1, 1, 5, 5]);
    let b = tensor4(&[0.5f32; 25], [1, 1, 5, 5]);
    let _ = photometric_loss(a, b, cfg(0.5, 0, 1.0, 0.1));
}

#[test]
#[should_panic(expected = "sigma must be positive and finite")]
fn photometric_panics_invalid_sigma() {
    let a = tensor4(&[0.5f32; 25], [1, 1, 5, 5]);
    let b = tensor4(&[0.5f32; 25], [1, 1, 5, 5]);
    let _ = photometric_loss(a, b, cfg(0.5, 3, 0.0, 0.1));
}

#[test]
#[should_panic(expected = "sigma must be positive and finite")]
fn photometric_panics_sigma_nan() {
    let a = tensor4(&[0.5f32; 25], [1, 1, 5, 5]);
    let b = tensor4(&[0.5f32; 25], [1, 1, 5, 5]);
    let _ = photometric_loss(a, b, cfg(0.5, 3, f32::NAN, 0.1));
}
