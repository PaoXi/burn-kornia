//! Tests for `random_resized_crop`. The Kornia comparison is in `kornia_parity.rs`.

mod common;

use burn::tensor::Tensor;
use burn_kornia::{
    crop, random_resized_crop, resize, transform_bboxes, transform_keypoints, transform_mask, BBox,
    Interpolation, PaddingMode, RandomResizedCropConfig, WarpOptions,
};
use common::*;

fn image(n: usize, h: usize, w: usize) -> Tensor<4> {
    let data: Vec<f32> = (0..n * 2 * h * w)
        .map(|i| ((i * 29) % 53) as f32 / 53.0)
        .collect();
    tensor4(&data, [n, 2, h, w])
}

#[test]
fn equals_crop_then_resize() {
    let x = image(4, 13, 17);
    for (seed, out_hw) in [(1, (9, 9)), (2, (30, 21)), (3, (4, 1)), (4, (13, 17))] {
        let (out, crops) = random_resized_crop(x.clone(), out_hw, Default::default(), seed);
        for (i, p) in crops.iter().enumerate() {
            let one = x.clone().slice_dim(0, i..i + 1);
            let cropped = crop(one, p.top, p.left, p.height, p.width);
            let expected = resize(cropped, out_hw, WarpOptions::new());
            let actual = out.clone().slice_dim(0, i..i + 1);
            assert_close(&to_vec(&actual), &to_vec(&expected), 2e-5, 0.0, "crop");
        }
    }
}

#[test]
fn crops_stay_in_the_image_and_in_range() {
    let (h, w) = (90usize, 120usize);
    let config = RandomResizedCropConfig {
        scale: (0.2, 0.6),
        ratio: (0.5, 1.5),
        ..Default::default()
    };
    let x = Tensor::<4>::zeros([200, 1, h, w], &base_device());
    let (_, crops) = random_resized_crop(x, (4, 4), config, 11);
    let (mut areas, mut ratios) = (Vec::new(), Vec::new());
    for p in &crops {
        assert!(p.top + p.height <= h && p.left + p.width <= w, "{p:?}");
        areas.push((p.height * p.width) as f32 / (h * w) as f32);
        ratios.push(p.width as f32 / p.height as f32);
    }
    // Whole pixels move both a little beyond the limits.
    for (values, (min, max)) in [(areas, (0.2, 0.6)), (ratios, (0.5, 1.5))] {
        let low = values.iter().copied().fold(f32::INFINITY, f32::min);
        let high = values.iter().copied().fold(0.0, f32::max);
        assert!(low > min - 0.02 && high < max + 0.03, "{low} {high}");
        assert!(low < min + 0.1 && high > max - 0.1, "{low} {high}");
    }
    // Both ends of the image are reached.
    assert!(crops.iter().any(|p| p.left == 0));
    assert!(crops.iter().any(|p| p.left + p.width == w));
}

#[test]
fn same_seed_replays_and_images_differ() {
    let x = image(3, 20, 24);
    let config = RandomResizedCropConfig::default();
    let (a, pa) = random_resized_crop(x.clone(), (8, 8), config, 4);
    let (b, pb) = random_resized_crop(x.clone(), (8, 8), config, 4);
    assert_eq!(pa, pb);
    assert_eq!(to_vec(&a), to_vec(&b));
    assert!(pa[0] != pa[1] && pa[1] != pa[2] && pa[0] != pa[2]);
    assert_ne!(pa, random_resized_crop(x.clone(), (8, 8), config, 5).1);

    let config = RandomResizedCropConfig {
        same_on_batch: true,
        ..config
    };
    let shared = random_resized_crop(x, (8, 8), config, 4).1;
    assert_eq!(shared, vec![pa[0]; 3]);
}

#[test]
fn falls_back_to_the_largest_crop_with_an_allowed_shape() {
    let config = RandomResizedCropConfig {
        scale: (1.0, 1.0),
        ratio: (0.7, 1.4),
        ..Default::default()
    };
    // The whole area with an allowed shape does not fit into images this long.
    for ((h, w), expected) in [((10, 40), (10, 14)), ((40, 10), (14, 10)), ((1, 9), (1, 1))] {
        let (_, crops) = random_resized_crop(image(5, h, w), (3, 3), config, 2);
        for p in crops {
            assert_eq!((p.height, p.width), expected, "{h}x{w}");
        }
    }
}

#[test]
fn labels_follow_the_crop() {
    let in_hw = (40, 60);
    let out_hw = (20, 16);
    let (_, crops) = random_resized_crop(image(6, 40, 60), out_hw, Default::default(), 9);
    for p in crops {
        let (left, top) = (p.left as f32, p.top as f32);
        let (right, bottom) = (left + p.width as f32, top + p.height as f32);
        let points = [[left, top], [right, bottom], [(left + right) / 2.0, top]];
        let moved = transform_keypoints(&points, &p, in_hw, out_hw);
        assert_close(
            &moved.concat(),
            &[0.0, 0.0, 16.0, 20.0, 8.0, 0.0],
            1e-3,
            0.0,
            "keypoints",
        );

        // A box around the whole image is cut down to the output.
        let all = BBox {
            x_min: 0.0,
            y_min: 0.0,
            x_max: 60.0,
            y_max: 40.0,
        };
        let b = transform_bboxes(&[all], &p, in_hw, out_hw)[0];
        assert_close(
            &[b.x_min, b.y_min, b.x_max, b.y_max],
            &[0.0, 0.0, 16.0, 20.0],
            1e-3,
            0.0,
            "box",
        );
    }
}

#[test]
fn masks_follow_the_crop() {
    if !nearest_supported() {
        skip_nearest("masks_follow_the_crop");
        return;
    }
    // No output pixel lands exactly between two input pixels with these sizes.
    let mask = image(3, 21, 18);
    let config = RandomResizedCropConfig {
        interpolation: Interpolation::Nearest,
        ..Default::default()
    };
    let (expected, crops) = random_resized_crop(mask.clone(), (16, 32), config, 5);
    let actual = transform_mask(mask, &crops, (16, 32), PaddingMode::Zeros);
    assert_eq!(to_vec(&actual), to_vec(&expected));
}

#[test]
fn gradient_is_zero_outside_the_crop() {
    let x = image(2, 12, 12);
    let x = Tensor::<4>::from_inner(x).require_grad();
    let config = RandomResizedCropConfig {
        scale: (0.2, 0.4),
        ..Default::default()
    };
    let (out, crops) = random_resized_crop(x.clone(), (24, 24), config, 3);
    let gradient = to_vec(&x.grad(&out.sum().backward()).unwrap());
    for (i, g) in gradient.iter().enumerate() {
        let (p, row, column) = (crops[i / 288], i / 12 % 12, i % 12);
        let inside = (p.top..p.top + p.height).contains(&row)
            && (p.left..p.left + p.width).contains(&column);
        assert_eq!(
            g.abs() > 1e-4,
            inside,
            "image {}: {row} {column} {g}",
            i / 288
        );
    }
}

#[test]
#[should_panic(expected = "scale must satisfy")]
fn scale_above_one_panics() {
    let config = RandomResizedCropConfig {
        scale: (0.5, 1.5),
        ..Default::default()
    };
    random_resized_crop(image(1, 8, 8), (4, 4), config, 0);
}

#[test]
#[should_panic(expected = "out_hw must have")]
fn empty_output_panics() {
    random_resized_crop(image(1, 8, 8), (0, 4), Default::default(), 0);
}
