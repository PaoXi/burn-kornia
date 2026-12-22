//! Tests for `random_gaussian_noise`.

mod common;

use burn::tensor::Tensor;
use burn_kornia::{random_gaussian_noise, GaussianNoiseConfig};
use common::*;

fn always() -> GaussianNoiseConfig {
    GaussianNoiseConfig {
        p: 1.0,
        ..Default::default()
    }
}

fn gray(shape: [usize; 4]) -> Tensor<4> {
    tensor4(&vec![0.5; shape.iter().product()], shape)
}

#[test]
fn noise_has_the_requested_mean_and_deviation() {
    let config = GaussianNoiseConfig {
        mean: 0.2,
        std: 0.3,
        ..always()
    };
    let noise = to_vec(&random_gaussian_noise(gray([1, 1, 300, 300]), config, 7).1);
    let n = noise.len() as f64;
    let mean = noise.iter().map(|&v| v as f64).sum::<f64>() / n;
    let deviations = noise.iter().map(|&v| (v as f64 - mean) / 0.3);
    let moment = |k: i32| deviations.clone().map(|d| d.powi(k)).sum::<f64>() / n;
    // Five standard errors for each: 0.3 / 300, then sqrt(2), sqrt(6) and sqrt(96) over 300.
    assert!((mean - 0.2).abs() < 0.005, "mean {mean}");
    assert!((moment(2) - 1.0).abs() < 0.024, "variance {}", moment(2));
    assert!(moment(3).abs() < 0.07, "skewness {}", moment(3));
    assert!((moment(4) - 3.0).abs() < 0.17, "kurtosis {}", moment(4));
}

#[test]
fn the_seed_decides_the_noise() {
    let run = |seed| to_vec(&random_gaussian_noise(gray([2, 3, 8, 9]), always(), seed).0);
    assert_eq!(run(3), run(3));
    assert_ne!(run(3), run(4));
}

#[test]
fn output_is_the_image_plus_the_returned_noise() {
    let image = gray([4, 1, 5, 5]);
    let (out, noise) = random_gaussian_noise(image.clone(), always(), 1);
    assert_close(&to_vec(&out), &to_vec(&(image + noise)), 1e-6, 0.0, "sum");
}

#[test]
fn images_are_selected_one_by_one() {
    let noise = random_gaussian_noise(gray([200, 1, 2, 2]), Default::default(), 5).1;
    let noisy = to_vec(&noise)
        .chunks(4)
        .filter(|image| image.iter().any(|&v| v != 0.0))
        .count();
    assert!((70..=130).contains(&noisy), "{noisy} of 200 with p = 0.5");

    let never = GaussianNoiseConfig { p: 0.0, ..always() };
    let out = random_gaussian_noise(gray([2, 1, 3, 3]), never, 5).0;
    assert_eq!(to_vec(&out), [0.5; 18]);
}

#[test]
fn same_on_batch_repeats_the_noise() {
    let split = |same_on_batch| {
        let config = GaussianNoiseConfig {
            same_on_batch,
            ..always()
        };
        let noise = to_vec(&random_gaussian_noise(gray([2, 1, 4, 4]), config, 9).1);
        (noise[..16].to_vec(), noise[16..].to_vec())
    };
    let (a, b) = split(true);
    assert_eq!(a, b);
    let (a, b) = split(false);
    assert_ne!(a, b);
}

#[test]
fn gradient_reaches_the_image() {
    let image = tensor4_on(&[0.5; 9], [1, 1, 3, 3], &autodiff_device()).require_grad();
    let out = random_gaussian_noise(image.clone(), always(), 2).0;
    let grads = out.sum().backward();
    assert_eq!(to_vec(&image.grad(&grads).unwrap()), [1.0; 9]);
}

#[test]
#[should_panic(expected = "std finite and >= 0")]
fn negative_std_panics() {
    let config = GaussianNoiseConfig {
        std: -0.1,
        ..always()
    };
    let _ = random_gaussian_noise(gray([1, 1, 2, 2]), config, 0);
}
