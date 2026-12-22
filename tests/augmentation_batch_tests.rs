//! Each image of a batch gets its own augmentation parameters.

mod common;

use burn::tensor::{Tensor, TensorData};
use burn_kornia::{
    color_jitter, rand_augment, random_affine, random_erasing, transform_mask, warp_affine,
    AppliedAugment, ColorJitterConfig, PaddingMode, RandAugmentConfig, RandomAffineConfig,
    RandomErasingConfig, WarpOptions,
};
use common::*;

const N: usize = 4;
const HW: (usize, usize) = (9, 13);

/// The same image repeated `N` times, with values in `[0.1, 0.9]`.
fn batch() -> Tensor<4> {
    let len = 3 * HW.0 * HW.1;
    let image: Vec<f32> = (0..len)
        .map(|i| 0.1 + 0.8 * ((i * 37) % 101) as f32 / 100.0)
        .collect();
    tensor4(&image.repeat(N), [N, 3, HW.0, HW.1])
}

fn image(x: &Tensor<4>, i: usize) -> Tensor<4> {
    x.clone().slice_dim(0, i..i + 1)
}

fn all_distinct<T: PartialEq>(items: &[T]) -> bool {
    (0..items.len()).all(|i| !items[..i].contains(&items[i]))
}

#[test]
fn affine_warps_each_image_with_its_own_matrix() {
    let x = batch();
    let (out, params) = random_affine(x.clone(), RandomAffineConfig::default(), 5);
    assert_eq!(params.len(), N);
    assert!(all_distinct(&params));
    for (i, p) in params.iter().enumerate() {
        let data = TensorData::new(p.matrix.concat(), [1, 2, 3]);
        let matrix = Tensor::<3>::from_data(data, &base_device());
        let alone = warp_affine(image(&x, i), matrix, HW, WarpOptions::default());
        assert_close(
            &to_vec(&image(&out, i)),
            &to_vec(&alone),
            1e-5,
            0.0,
            "affine",
        );
    }
}

#[test]
fn jitter_colors_each_image_with_its_own_factors() {
    let x = batch();
    let config = ColorJitterConfig {
        brightness: (0.6, 1.4),
        contrast: (0.6, 1.4),
        saturation: (0.6, 1.4),
        hue: (-40.0, 40.0),
        ..Default::default()
    };
    let (out, params) = color_jitter(x.clone(), config, 5);
    assert_eq!(params.len(), N);
    assert!(all_distinct(&params));
    for (i, p) in params.iter().enumerate() {
        let fixed = ColorJitterConfig {
            brightness: (p.brightness, p.brightness),
            contrast: (p.contrast, p.contrast),
            saturation: (p.saturation, p.saturation),
            hue: (p.hue_deg, p.hue_deg),
            ..Default::default()
        };
        let (alone, _) = color_jitter(image(&x, i), fixed, 0);
        assert_close(
            &to_vec(&image(&out, i)),
            &to_vec(&alone),
            1e-5,
            0.0,
            "jitter",
        );
    }
}

#[test]
fn erasing_uses_a_separate_region_and_chance_per_image() {
    let x = batch();
    let (mut erased, mut kept) = (0, 0);
    for seed in 0..10 {
        let (out, regions) = random_erasing(x.clone(), RandomErasingConfig::default(), seed);
        assert_eq!(regions.len(), N);
        let (before, after) = (to_vec(&x), to_vec(&out));
        for (k, (a, b)) in after.iter().zip(&before).enumerate() {
            let (i, row, col) = (k / (3 * HW.0 * HW.1), k / HW.1 % HW.0, k % HW.1);
            let inside = regions[i].is_some_and(|r| {
                (r.top..r.top + r.height).contains(&row)
                    && (r.left..r.left + r.width).contains(&col)
            });
            assert_eq!(*a, if inside { 0.0 } else { *b });
        }
        erased += regions.iter().flatten().count();
        kept += regions.iter().filter(|r| r.is_none()).count();
    }
    assert!(erased > 5 && kept > 5, "erased {erased}, kept {kept}");
}

#[test]
fn first_image_does_not_depend_on_the_batch_size() {
    let x = batch();
    let (_, all) = random_affine(x.clone(), RandomAffineConfig::default(), 9);
    let (_, one) = random_affine(image(&x, 0), RandomAffineConfig::default(), 9);
    assert_eq!(all[0], one[0]);
}

#[test]
fn rand_augment_reports_parameters_for_each_image() {
    let config = RandAugmentConfig {
        num_ops: 6,
        ..Default::default()
    };
    for op in rand_augment(batch(), config, 3).ops {
        match op {
            AppliedAugment::RandomAffine(p) => assert!(p.len() == N && all_distinct(&p)),
            AppliedAugment::ColorJitter(p) => assert!(p.len() == N && all_distinct(&p)),
            AppliedAugment::RandomErasing(r) => assert_eq!(r.len(), N),
        }
    }
}

#[test]
fn mask_follows_each_image() {
    if !nearest_supported() {
        skip_nearest("mask_follows_each_image");
        return;
    }
    let x = batch();
    let (_, params) = random_affine(x.clone(), RandomAffineConfig::default(), 5);
    let out = transform_mask(x.clone(), &params, HW, PaddingMode::Zeros);
    for (i, p) in params.iter().enumerate() {
        let alone = transform_mask(image(&x, i), &[*p], HW, PaddingMode::Zeros);
        assert_eq!(to_vec(&image(&out, i)), to_vec(&alone));
    }
}

#[test]
#[should_panic(expected = "one set of parameters per mask")]
fn mask_rejects_the_wrong_number_of_parameters() {
    let (_, params) = random_affine(batch(), RandomAffineConfig::default(), 5);
    let _ = transform_mask(batch(), &params[..2], HW, PaddingMode::Zeros);
}
