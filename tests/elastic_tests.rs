//! Tests for the elastic transform. The Kornia comparison is in `kornia_parity.rs`.

mod common;

use burn::tensor::Tensor;
use burn_kornia::{elastic_transform2d, random_elastic_transform, ElasticOptions, WarpOptions};
use common::*;

fn image() -> Tensor<4> {
    let data: Vec<f32> = (0..2 * 3 * 20 * 30)
        .map(|i| ((i * 29) % 53) as f32 / 53.0)
        .collect();
    tensor4(&data, [2, 3, 20, 30])
}

#[test]
fn zero_noise_is_the_identity() {
    for align_corners in [false, true] {
        let options = ElasticOptions {
            warp: WarpOptions::default().with_align_corners(align_corners),
            ..Default::default()
        };
        let noise = Tensor::zeros([2, 2, 20, 30], &base_device());
        let out = elastic_transform2d(image(), noise, options);
        assert_close(&to_vec(&out), &to_vec(&image()), 1e-4, 0.0, "identity");
    }
}

#[test]
fn seed_replays_and_images_get_different_noise() {
    let options = ElasticOptions::default();
    let (a, na) = random_elastic_transform(image(), options, 3);
    let (b, nb) = random_elastic_transform(image(), options, 3);
    assert_eq!(to_vec(&a), to_vec(&b));
    assert_eq!(to_vec(&na), to_vec(&nb));
    let (_, other) = random_elastic_transform(image(), options, 4);
    assert_ne!(to_vec(&na), to_vec(&other));

    let n = to_vec(&na);
    let (first, second) = n.split_at(n.len() / 2);
    assert_ne!(first, second);
    assert!(n.iter().all(|v| (-1.0..1.0).contains(v)));
    assert!(max_abs_diff(&to_vec(&a), &to_vec(&image())) > 0.05);

    let again = elastic_transform2d(image(), na, options);
    assert_eq!(to_vec(&again), to_vec(&a));
}

#[test]
#[should_panic(expected = "expected noise of shape [2,2,20,30]")]
fn rejects_noise_of_another_size() {
    let noise = Tensor::zeros([2, 2, 20, 20], &base_device());
    let _ = elastic_transform2d(image(), noise, ElasticOptions::default());
}

#[test]
#[should_panic(expected = "kernel_size must be odd")]
fn rejects_even_kernels() {
    let options = ElasticOptions {
        kernel_size: (4, 5),
        ..Default::default()
    };
    let _ = random_elastic_transform(image(), options, 0);
}
