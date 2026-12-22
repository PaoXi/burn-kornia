//! Tests for `unsharp_mask` and `resize_antialiased`. The Kornia comparison is in
//! `kornia_parity.rs`.

mod common;

use burn_kornia::{resize, resize_antialiased, unsharp_mask, PaddingMode, WarpOptions};
use common::*;

#[test]
fn unsharp_mask_keeps_a_constant_image() {
    let image = tensor4(&[0.4; 2 * 6 * 7], [1, 2, 6, 7]);
    for padding in [PaddingMode::Border, PaddingMode::Reflection] {
        let out = unsharp_mask(image.clone(), (5, 3), (1.0, 2.0), padding);
        assert_close(&to_vec(&out), &[0.4; 84], 1e-6, 0.0, "constant");
    }
}

#[test]
fn unsharp_mask_makes_an_edge_steeper() {
    let image = tensor4(&[0.2, 0.2, 0.2, 0.8, 0.8, 0.8], [1, 1, 1, 6]);
    let out = to_vec(&unsharp_mask(
        image,
        (1, 3),
        (1.0, 1.0),
        PaddingMode::Border,
    ));
    assert!(out[2] < 0.15 && out[3] > 0.85, "{out:?}");
}

#[test]
fn shrinking_a_checkerboard_gives_gray() {
    // Columns alternate between 0 and 1. A plain resize by an odd factor reads single columns.
    let data: Vec<f32> = (0..45 * 45).map(|i| ((i % 45) % 2) as f32).collect();
    let image = tensor4(&data, [1, 1, 45, 45]);
    let spread = |v: Vec<f32>| v.iter().fold(0.0f32, |m, x| m.max((x - 0.5).abs()));
    let plain = resize(image.clone(), (9, 9), WarpOptions::new());
    let smooth = resize_antialiased(image, (9, 9), WarpOptions::new());
    assert!(spread(to_vec(&plain)) > 0.4);
    assert!(spread(to_vec(&smooth)) < 0.05, "{:?}", to_vec(&smooth));
}

#[test]
fn enlarging_is_the_same_as_resize() {
    let data: Vec<f32> = (0..20).map(|i| (i * i % 7) as f32).collect();
    let image = tensor4(&data, [1, 1, 4, 5]);
    let options = WarpOptions::new();
    let expected = resize(image.clone(), (9, 5), options);
    let out = resize_antialiased(image, (9, 5), options);
    assert_eq!(to_vec(&out), to_vec(&expected));
}

#[test]
#[should_panic(expected = "resize: out_hw must have both dimensions > 0")]
fn zero_output_size_panics() {
    let image = tensor4(&[0.0; 16], [1, 1, 4, 4]);
    let _ = resize_antialiased(image, (0, 2), WarpOptions::new());
}
