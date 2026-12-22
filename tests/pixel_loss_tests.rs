//! Tests for pixel-wise losses: PSNR and Charbonnier.

mod common;

use burn::tensor::Tensor;
use burn_kornia::{charbonnier, psnr};
use common::*;

// ---------------------------------------------------------------------------
// PSNR forward values
// ---------------------------------------------------------------------------

/// Constant error d=0.1 with max_val=1 -> 10*log10(1/0.01) = 20 dB.
/// Tolerance 1e-3 on the dB value (plenty for f32 log).
#[test]
fn psnr_constant_diff_20db() {
    let shape = [1, 1, 2, 2];
    let n = 4;
    let pred = tensor4(&vec![0.0f32; n], shape);
    let target = tensor4(&vec![0.1f32; n], shape);
    let val = scalar(&psnr(pred, target, 1.0));
    let expected = 20.0f32;
    assert!(
        (val - expected).abs() < 1e-3,
        "psnr constant diff: got {val}, expected {expected}"
    );
}

/// max_val=2, constant diff d=0.1 -> 10*log10(4 / 0.01) = 26.0206 dB.
#[test]
fn psnr_max_val_two() {
    let shape = [1, 2, 2, 2];
    let n = 8;
    let pred = tensor4(&vec![0.3f32; n], shape);
    let target = tensor4(&vec![0.2f32; n], shape);
    let val = scalar(&psnr(pred, target, 2.0));
    let expected = 10.0f32 * (4.0f32 / 0.01f32).log10();
    assert!(
        (val - expected).abs() < 1e-3,
        "psnr max_val=2: got {val}, expected {expected}"
    );
}

/// Variable errors: manual MSE and closed-form PSNR.
/// pred-target diffs = [0.1, -0.2, 0.3, -0.1], mse = (0.01+0.04+0.09+0.01)/4 = 0.0375.
/// max_val = 1.0 -> 10*log10(1/0.0375). Tolerance 1e-3.
#[test]
fn psnr_variable_errors_manual_mean() {
    let shape = [1, 1, 2, 2];
    let pred = tensor4(&[0.5, 0.3, 0.8, 0.2], shape);
    let target = tensor4(&[0.4, 0.5, 0.5, 0.3], shape);
    let diffs = [0.1f32, -0.2, 0.3, -0.1];
    let mse: f32 = diffs.iter().map(|d| d * d).sum::<f32>() / diffs.len() as f32;
    let expected = 10.0 * (1.0 / mse).log10();
    let val = scalar(&psnr(pred, target, 1.0));
    assert!(
        (val - expected).abs() < 1e-3,
        "psnr variable errors: got {val}, expected {expected} (mse={mse})"
    );
}

/// PSNR is symmetric in (pred, target).
#[test]
fn psnr_symmetric() {
    let shape = [1, 1, 2, 2];
    let a = tensor4(&[0.1, 0.4, 0.9, 0.3], shape);
    let b = tensor4(&[0.2, 0.7, 0.4, 0.8], shape);
    let ab = scalar(&psnr(a.clone(), b.clone(), 1.0));
    let ba = scalar(&psnr(b, a, 1.0));
    assert!(
        (ab - ba).abs() < 1e-5,
        "psnr symmetry: psnr(a,b)={ab} vs psnr(b,a)={ba}"
    );
}

// ---------------------------------------------------------------------------
// Charbonnier forward values
// ---------------------------------------------------------------------------

/// Constant diff d=0.1, eps=1e-3 -> sqrt(0.01 + 1e-6) = 0.100004999875...
/// Tolerance 1e-6.
#[test]
fn charbonnier_constant_diff() {
    let shape = [1, 1, 2, 2];
    let n = 4;
    let pred = tensor4(&vec![0.2f32; n], shape);
    let target = tensor4(&vec![0.1f32; n], shape);
    let val = scalar(&charbonnier(pred, target, 1e-3));
    let expected = (0.1f32 * 0.1 + 1e-6f32).sqrt();
    assert!(
        (val - expected).abs() < 1e-6,
        "charbonnier constant diff: got {val}, expected {expected}"
    );
}

/// Mixed diffs with manual mean, eps=1e-3. Tolerance 1e-6.
#[test]
fn charbonnier_mixed_diffs_manual_mean() {
    let shape = [1, 1, 2, 2];
    let pred = tensor4(&[0.4, 0.9, 0.1, 0.6], shape);
    let target = tensor4(&[0.3, 0.5, 0.4, 0.2], shape);
    let diffs = [0.1f32, 0.4, -0.3, 0.4];
    let eps = 1e-3f32;
    let expected: f32 = diffs
        .iter()
        .map(|d| (d * d + eps * eps).sqrt())
        .sum::<f32>()
        / diffs.len() as f32;
    let val = scalar(&charbonnier(pred, target, eps));
    assert!(
        (val - expected).abs() < 1e-6,
        "charbonnier mixed diffs: got {val}, expected {expected}"
    );
}

/// Large eps=0.1 with small diffs: sqrt(d^2 + 0.01), tolerance 1e-6.
#[test]
fn charbonnier_large_eps_small_diff() {
    let shape = [1, 1, 2, 2];
    let pred = tensor4(&[0.01, -0.01, 0.02, 0.0], shape);
    let target = tensor4(&[0.0f32; 4], shape);
    let eps = 0.1f32;
    let diffs = [0.01f32, -0.01, 0.02, 0.0];
    let expected: f32 = diffs
        .iter()
        .map(|d| (d * d + eps * eps).sqrt())
        .sum::<f32>()
        / diffs.len() as f32;
    let val = scalar(&charbonnier(pred, target, eps));
    assert!(
        (val - expected).abs() < 1e-6,
        "charbonnier eps=0.1: got {val}, expected {expected}"
    );
}

/// Charbonnier is symmetric in (pred, target).
#[test]
fn charbonnier_symmetric() {
    let shape = [1, 1, 2, 2];
    let a = tensor4(&[0.1, 0.4, 0.9, 0.3], shape);
    let b = tensor4(&[0.2, 0.7, 0.4, 0.8], shape);
    let ab = scalar(&charbonnier(a.clone(), b.clone(), 1e-3));
    let ba = scalar(&charbonnier(b, a, 1e-3));
    assert!(
        (ab - ba).abs() < 1e-6,
        "charbonnier symmetry: charb(a,b)={ab} vs charb(b,a)={ba}"
    );
}

// ---------------------------------------------------------------------------
// Gradient checks (central finite differences, autodiff leaves)
// ---------------------------------------------------------------------------

/// Build a `[1,1,3,3]` tensor on the autodiff device from flat data.
fn t4_autodiff(data: &[f32], device: &burn::tensor::Device) -> Tensor<4> {
    tensor4_on(data, [1, 1, 3, 3], device).require_grad()
}

/// PSNR gradient w.r.t. pred and target vs central finite differences.
///
/// f32 central FD with h=1e-2 (PSNR has strong curvature near small MSE, so
/// h=1e-3 loses precision). Value range ~0.2..0.9 -> mse ~0.1, gradients ~O(1).
/// Tolerance: atol=5e-3, rtol=2e-2 (documented f32 FD tolerance).
#[test]
fn psnr_grad_pred_and_target() {
    let pred_data = [0.2f32, 0.5, 0.8, 0.3, 0.6, 0.9, 0.1, 0.4, 0.7];
    let target_data = [0.3f32, 0.4, 0.6, 0.5, 0.5, 0.7, 0.2, 0.6, 0.4];
    let max_val = 1.0f32;
    let h = 1e-2f32;

    // Autodiff gradients.
    let dev = autodiff_device();
    let pred = t4_autodiff(&pred_data, &dev);
    let target = t4_autodiff(&target_data, &dev);
    let loss = psnr(pred.clone(), target.clone(), max_val);
    let grads = loss.backward();
    let grad_pred = to_vec(&pred.grad(&grads).expect("pred grad must exist"));
    let grad_target = to_vec(&target.grad(&grads).expect("target grad must exist"));

    // Numeric gradients (plain device).
    let num_pred = central_diff(&pred_data, h, |x| {
        scalar(&psnr(
            tensor4(x, [1, 1, 3, 3]),
            tensor4(&target_data, [1, 1, 3, 3]),
            max_val,
        ))
    });
    let num_target = central_diff(&target_data, h, |x| {
        scalar(&psnr(
            tensor4(&pred_data, [1, 1, 3, 3]),
            tensor4(x, [1, 1, 3, 3]),
            max_val,
        ))
    });

    assert_grad_close(&grad_pred, &num_pred, 5e-3, 2e-2, "psnr grad wrt pred");
    assert_grad_close(
        &grad_target,
        &num_target,
        5e-3,
        2e-2,
        "psnr grad wrt target",
    );
}

/// Charbonnier gradient w.r.t. pred and target vs central finite differences.
///
/// f32 central FD with h=1e-3 (smooth loss). Tolerance: atol=1e-5, rtol=1e-3.
#[test]
fn charbonnier_grad_pred_and_target() {
    let pred_data = [0.2f32, 0.5, 0.8, 0.3, 0.6, 0.9, 0.1, 0.4, 0.7];
    let target_data = [0.3f32, 0.4, 0.6, 0.5, 0.5, 0.7, 0.2, 0.6, 0.4];
    let eps = 1e-3f32;
    let h = 1e-3f32;

    let dev = autodiff_device();
    let pred = t4_autodiff(&pred_data, &dev);
    let target = t4_autodiff(&target_data, &dev);
    let loss = charbonnier(pred.clone(), target.clone(), eps);
    let grads = loss.backward();
    let grad_pred = to_vec(&pred.grad(&grads).expect("pred grad must exist"));
    let grad_target = to_vec(&target.grad(&grads).expect("target grad must exist"));

    let num_pred = central_diff(&pred_data, h, |x| {
        scalar(&charbonnier(
            tensor4(x, [1, 1, 3, 3]),
            tensor4(&target_data, [1, 1, 3, 3]),
            eps,
        ))
    });
    let num_target = central_diff(&target_data, h, |x| {
        scalar(&charbonnier(
            tensor4(&pred_data, [1, 1, 3, 3]),
            tensor4(x, [1, 1, 3, 3]),
            eps,
        ))
    });

    assert_grad_close(
        &grad_pred,
        &num_pred,
        1e-5,
        1e-3,
        "charbonnier grad wrt pred",
    );
    assert_grad_close(
        &grad_target,
        &num_target,
        1e-5,
        1e-3,
        "charbonnier grad wrt target",
    );
}

// ---------------------------------------------------------------------------
// Panic / precondition tests
// ---------------------------------------------------------------------------

#[test]
#[should_panic(expected = "psnr")]
fn psnr_panics_on_shape_mismatch() {
    let pred = tensor4(&[0.0f32; 4], [1, 1, 2, 2]);
    let target = tensor4(&[0.0f32; 6], [1, 1, 2, 3]);
    let _ = psnr(pred, target, 1.0);
}

#[test]
#[should_panic(expected = "psnr")]
fn psnr_panics_on_nonpositive_max_val() {
    let pred = tensor4(&[0.0f32; 4], [1, 1, 2, 2]);
    let target = tensor4(&[0.1f32; 4], [1, 1, 2, 2]);
    let _ = psnr(pred, target, 0.0);
}

#[test]
#[should_panic(expected = "psnr")]
fn psnr_panics_on_negative_max_val() {
    let pred = tensor4(&[0.0f32; 4], [1, 1, 2, 2]);
    let target = tensor4(&[0.1f32; 4], [1, 1, 2, 2]);
    let _ = psnr(pred, target, -1.0);
}

#[test]
#[should_panic(expected = "charbonnier")]
fn charbonnier_panics_on_shape_mismatch() {
    let pred = tensor4(&[0.0f32; 4], [1, 1, 2, 2]);
    let target = tensor4(&[0.0f32; 8], [1, 2, 2, 2]);
    let _ = charbonnier(pred, target, 1e-3);
}

#[test]
#[should_panic(expected = "charbonnier")]
fn charbonnier_panics_on_nonpositive_eps() {
    let pred = tensor4(&[0.0f32; 4], [1, 1, 2, 2]);
    let target = tensor4(&[0.1f32; 4], [1, 1, 2, 2]);
    let _ = charbonnier(pred, target, 0.0);
}

#[test]
#[should_panic(expected = "charbonnier")]
fn charbonnier_panics_on_negative_eps() {
    let pred = tensor4(&[0.0f32; 4], [1, 1, 2, 2]);
    let target = tensor4(&[0.1f32; 4], [1, 1, 2, 2]);
    let _ = charbonnier(pred, target, -1e-3);
}

// ---------------------------------------------------------------------------
// Edge guards: MSE floor for identical inputs, large max_val
// ---------------------------------------------------------------------------

/// Identical inputs -> mse == 0 is floored to 1e-12, giving
/// 20*log10(1) - 10*log10(1e-12) = 120 dB (finite, tolerance 1e-2).
#[test]
fn psnr_identical_inputs_finite_120db() {
    let shape = [1, 1, 2, 2];
    let pred = tensor4(&[0.1f32, 0.5, 0.9, 0.3], shape);
    let target = pred.clone();
    let val = scalar(&psnr(pred, target, 1.0));
    assert!(
        val.is_finite(),
        "identical-input psnr must be finite, got {val}"
    );
    let expected = 120.0f32;
    assert!(
        (val - expected).abs() < 1e-2,
        "identical-input psnr: got {val}, expected {expected}"
    );
}

/// Identical inputs on the autodiff device: loss and gradients must be finite
/// (gradient may be zero because the MSE floor clamps).
#[test]
fn psnr_identical_inputs_grad_finite() {
    let data = [0.2f32, 0.5, 0.8, 0.3, 0.6, 0.9, 0.1, 0.4, 0.7];
    let dev = autodiff_device();
    let pred = t4_autodiff(&data, &dev);
    let target = t4_autodiff(&data, &dev);
    let loss = psnr(pred.clone(), target.clone(), 1.0);
    let val = scalar(&loss);
    assert!(val.is_finite(), "identical-input psnr loss must be finite");
    let grads = loss.backward();
    let grad_pred = to_vec(&pred.grad(&grads).expect("pred grad must exist"));
    let grad_target = to_vec(&target.grad(&grads).expect("target grad must exist"));
    assert!(
        grad_pred.iter().all(|g| g.is_finite()),
        "identical-input psnr pred grad must be finite: {grad_pred:?}"
    );
    assert!(
        grad_target.iter().all(|g| g.is_finite()),
        "identical-input psnr target grad must be finite: {grad_target:?}"
    );
}

/// Large max_val (1e30) must not overflow by squaring max_val in f32:
/// 20*log10(1e30) - 10*log10(1e-12) = 600 + 120 = 720 dB.
#[test]
fn psnr_large_max_val_finite() {
    let shape = [1, 1, 2, 2];
    let pred = tensor4(&[0.5f32; 4], shape);
    let target = tensor4(&[0.5f32; 4], shape);
    let val = scalar(&psnr(pred, target, 1.0e30));
    assert!(
        val.is_finite(),
        "large max_val psnr must be finite, got {val}"
    );
    let expected = 720.0f32;
    assert!(
        (val - expected).abs() < 1e-1,
        "large max_val psnr: got {val}, expected {expected}"
    );

    // Nonzero MSE with large max_val also finite.
    let target2 = tensor4(&[0.6f32; 4], shape);
    let val2 = scalar(&psnr(tensor4(&[0.5f32; 4], shape), target2, 1.0e30));
    assert!(
        val2.is_finite(),
        "large max_val nonzero-mse psnr must be finite, got {val2}"
    );
}
