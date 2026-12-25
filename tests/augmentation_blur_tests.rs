//! Tests for `random_gaussian_blur`. The Kornia comparison is in `kornia_parity.rs`.

mod common;

use burn::tensor::Tensor;
use burn_kornia::{gaussian_blur2d, random_gaussian_blur, PaddingMode, RandomGaussianBlurConfig};
use common::*;

fn image(shape: [usize; 4]) -> Tensor<4> {
    let data: Vec<f32> = (0..shape.iter().product())
        .map(|i| ((i * 37) % 61) as f32 / 61.0)
        .collect();
    tensor4(&data, shape)
}

#[test]
fn each_image_equals_gaussian_blur2d_with_its_sigma() {
    let x = image([12, 3, 9, 7]);
    for padding in [
        PaddingMode::Zeros,
        PaddingMode::Border,
        PaddingMode::Reflection,
    ] {
        let config = RandomGaussianBlurConfig {
            kernel_size: (5, 3),
            padding,
            ..Default::default()
        };
        let (out, sigmas) = random_gaussian_blur(x.clone(), config, 3);
        let blurred: Vec<f32> = sigmas.iter().flatten().copied().collect();
        assert!((1..12).contains(&blurred.len()), "a mix of both");
        assert!(blurred.iter().all(|s| (0.1..=2.0).contains(s)));
        assert!(blurred.windows(2).all(|s| s[0] != s[1]));

        for (i, sigma) in sigmas.iter().enumerate() {
            let one = |t: &Tensor<4>| t.clone().slice_dim(0, i..i + 1);
            match sigma {
                Some(s) => {
                    let expected = gaussian_blur2d(one(&x), (5, 3), (*s, *s), padding);
                    assert_close(&to_vec(&one(&out)), &to_vec(&expected), 1e-6, 0.0, "blur");
                }
                None => assert_eq!(to_vec(&one(&out)), to_vec(&one(&x))),
            }
        }
    }
}

#[test]
fn the_seed_decides_the_blur() {
    let run = |seed| {
        let (out, sigmas) = random_gaussian_blur(image([4, 1, 6, 6]), Default::default(), seed);
        (to_vec(&out), sigmas)
    };
    assert_eq!(run(7), run(7));
    assert_ne!(run(7).1, run(8).1);
}

#[test]
fn p_is_the_share_of_blurred_images() {
    let count = |p| {
        let config = RandomGaussianBlurConfig {
            p,
            ..Default::default()
        };
        let sigmas = random_gaussian_blur(image([400, 1, 3, 3]), config, 5).1;
        sigmas.iter().flatten().count()
    };
    assert_eq!((count(0.0), count(1.0)), (0, 400));
    // Five standard deviations: 5 * sqrt(400 * 0.3 * 0.7) = 46.
    assert!((74..=166).contains(&count(0.3)));
}

#[test]
fn same_on_batch_shares_the_sigma() {
    let config = RandomGaussianBlurConfig {
        p: 1.0,
        same_on_batch: true,
        ..Default::default()
    };
    let sigmas = random_gaussian_blur(image([3, 1, 5, 5]), config, 9).1;
    assert!(sigmas[0].is_some());
    assert_eq!(sigmas, vec![sigmas[0]; 3]);
}

#[test]
fn gradient_reaches_the_image() {
    let (data, shape) = (to_vec(&image([4, 2, 6, 6])), [4, 2, 6, 6]);
    let x = tensor4_on(&data, shape, &autodiff_device()).require_grad();
    let config = RandomGaussianBlurConfig {
        padding: PaddingMode::Border,
        ..Default::default()
    };
    let (out, sigmas) = random_gaussian_blur(x.clone(), config, 3);
    assert!(sigmas.iter().any(Option::is_some) && sigmas.iter().any(Option::is_none));
    let g = to_vec(&x.grad(&out.sum().backward()).unwrap());
    // Each output pixel is a weighted average, so the weights add up to the pixel count.
    for (image, sigma) in g.chunks(72).zip(&sigmas) {
        assert_close(&[image.iter().sum()], &[72.0], 1e-3, 0.0, "gradient sum");
        if sigma.is_none() {
            assert_eq!(image, [1.0; 72]);
        }
    }
}

#[test]
#[should_panic(expected = "random_gaussian_blur: sigma must be (min, max) with min <= max")]
fn reversed_sigma_range_panics() {
    let config = RandomGaussianBlurConfig {
        sigma: (2.0, 0.1),
        ..Default::default()
    };
    random_gaussian_blur(image([1, 1, 5, 5]), config, 0);
}

#[test]
#[should_panic(expected = "random_gaussian_blur: kernel_size must be odd")]
fn even_kernel_panics() {
    let config = RandomGaussianBlurConfig {
        kernel_size: (4, 5),
        ..Default::default()
    };
    random_gaussian_blur(image([1, 1, 5, 5]), config, 0);
}
