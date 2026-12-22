//! Manual SGD example: optimize a single-channel image `pred` toward a fixed
//! `target` by minimizing `ssim(pred, target, 3, 1.0)`.
//!
//! Each step builds a fresh leaf tensor from host values with `require_grad`,
//! runs `ssim` forward, calls `backward()`, reads `grad(&grads)`, and applies a
//! plain SGD update `pred <- pred - lr * grad` on the host values.
//!
//! Run with: `cargo run --example ssim_training`

use burn::tensor::{Device, Tensor, TensorData};
use burn_kornia::ssim;

const H: usize = 16;
const W: usize = 16;
const STEPS: usize = 20;
const LR: f32 = 0.5;

/// Fixed target image: smooth gradient plus a sinusoidal texture, values in `[0, 1]`.
fn make_target() -> Vec<f32> {
    let mut v = Vec::with_capacity(H * W);
    for y in 0..H {
        for x in 0..W {
            let fx = x as f32 / (W - 1) as f32;
            let fy = y as f32 / (H - 1) as f32;
            v.push(
                0.15 + 0.6 * (0.5 * fx + 0.5 * fy)
                    + 0.15 * (std::f32::consts::TAU * fx * 1.5).sin(),
            );
        }
    }
    v
}

/// Initial prediction: mid-gray with a small reversed texture so that the
/// initial variance is non-zero (a perfectly constant image has zero gradient
/// through the variance term of SSIM).
fn make_init() -> Vec<f32> {
    let mut v = Vec::with_capacity(H * W);
    for y in 0..H {
        for x in 0..W {
            let fx = x as f32 / (W - 1) as f32;
            let fy = y as f32 / (H - 1) as f32;
            v.push(0.5 + 0.15 * (std::f32::consts::TAU * fy * 1.5).cos() + 0.05 * (fx - 0.5));
        }
    }
    v
}

fn main() {
    let device = Device::flex().autodiff();
    let shape = [1, 1, H, W];
    let target: Tensor<4> = Tensor::from_data(TensorData::new(make_target(), shape), &device);

    let mut values = make_init();
    let mut initial_loss = f32::NAN;
    let mut final_loss = f32::NAN;

    for step in 0..=STEPS {
        let pred: Tensor<4> =
            Tensor::from_data(TensorData::new(values.clone(), shape), &device).require_grad();
        let loss = ssim(pred.clone(), target.clone(), 3, 1.0);
        let loss_val = loss.to_data().try_to_vec::<f32>().expect("loss is f32")[0];
        assert!(loss_val.is_finite(), "loss must be finite at step {step}");

        if step == 0 {
            initial_loss = loss_val;
        }
        if step == STEPS {
            final_loss = loss_val;
            println!("final step {step:2}: loss = {loss_val:.6}");
            break;
        }

        let grads = loss.backward();
        let grad = pred
            .grad(&grads)
            .expect("ssim_training: pred should receive gradients")
            .to_data()
            .try_to_vec::<f32>()
            .expect("grad is f32");
        assert!(
            grad.iter().all(|g| g.is_finite()),
            "grad must be finite at step {step}"
        );
        for (v, g) in values.iter_mut().zip(grad.iter()) {
            *v -= LR * g;
        }

        let done = step + 1;
        if step == 0 || (done % 5 == 0 && done < STEPS) {
            println!("after {done:2} step(s): loss = {loss_val:.6}");
        }
    }

    println!("initial loss: {initial_loss:.6}");
    println!("final loss:   {final_loss:.6}");
    println!("delta:        {:.6}", initial_loss - final_loss);

    assert!(
        final_loss < initial_loss,
        "SSIM loss should decrease: initial={initial_loss}, final={final_loss}"
    );
    println!("ssim_training OK: loss decreased over {STEPS} manual SGD steps (lr={LR})");
}
