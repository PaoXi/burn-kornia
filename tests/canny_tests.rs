//! Tests for `canny`. The Kornia comparison is in `kornia_parity.rs`.

mod common;

use burn::tensor::Tensor;
use burn_kornia::{canny, canny_async, CannyOptions};
use common::*;

fn draw(h: usize, w: usize, f: impl Fn(usize, usize) -> f32) -> Tensor<4> {
    let data: Vec<f32> = (0..h * w).map(|i| f(i / w, i % w)).collect();
    tensor4(&data, [1, 1, h, w])
}

#[test]
fn a_step_gives_one_line_of_edges() {
    for horizontal in [false, true] {
        let step = |row, col| f32::from(u8::from(if horizontal { row } else { col } >= 6));
        let (magnitude, edges) = canny(draw(12, 12, step), CannyOptions::default());
        let (magnitude, edges) = (to_vec(&magnitude), to_vec(&edges));
        for along in 0..12 {
            let line: Vec<usize> = (0..12)
                .map(|across| {
                    if horizontal {
                        across * 12 + along
                    } else {
                        along * 12 + across
                    }
                })
                .collect();
            let found: Vec<usize> = (0..12).filter(|&k| edges[line[k]] == 1.0).collect();
            // The step lies between pixels 5 and 6. Their magnitudes are equal up to rounding.
            assert!(found == [5] || found == [6], "line {along}: {found:?}");
            assert!((0..12).all(|k| (magnitude[line[k]] > 0.0) == (k == found[0])));
        }
    }
}

#[test]
fn a_flat_image_has_no_edges_and_no_nan() {
    let x = Tensor::<4>::ones([2, 3, 9, 7], &autodiff_device()).require_grad();
    let (magnitude, edges) = canny(x.clone(), CannyOptions::default());
    assert_eq!(magnitude.dims(), [2, 1, 9, 7]);
    assert!(to_vec(&magnitude)
        .iter()
        .chain(&to_vec(&edges))
        .all(|v| *v == 0.0));
    let g = to_vec(&x.grad(&magnitude.sum().backward()).unwrap());
    assert!(g.iter().all(|v| v.is_finite()));
}

#[test]
fn hysteresis_follows_a_long_weak_edge_to_a_strong_one() {
    // The contrast of a vertical edge fades from `top` to 0.3, where it stays for much longer
    // than the number of steps between two convergence checks.
    let (h, w) = (90, 12);
    let image = |top: f32| {
        draw(h, w, move |row, col| {
            if col < 6 {
                0.0
            } else {
                (top - 0.02 * row as f32).max(0.3)
            }
        })
    };
    let options = CannyOptions {
        low_threshold: 0.4,
        high_threshold: 1.5,
        ..Default::default()
    };
    let last_row = |edges: Tensor<4>| to_vec(&edges)[(h - 1) * w..].iter().sum::<f32>();
    assert_eq!(last_row(canny(image(1.0), options).1), 1.0);
    // Without a strong part, the same weak edge disappears.
    assert_eq!(last_row(canny(image(0.3), options).1), 0.0);
}

#[test]
fn async_version_gives_the_same_result() {
    let image = draw(40, 30, |row, col| {
        ((row * 7 + col * col) % 23) as f32 / 23.0
    });
    for hysteresis in [true, false] {
        let options = CannyOptions {
            hysteresis,
            ..Default::default()
        };
        let (magnitude, edges) = canny(image.clone(), options);
        let (m, e) = pollster::block_on(canny_async(image.clone(), options));
        assert_eq!(to_vec(&m), to_vec(&magnitude));
        assert_eq!(to_vec(&e), to_vec(&edges));
        assert!(to_vec(&e).contains(&1.0));
    }
}

#[test]
#[should_panic(expected = "canny: thresholds must be finite with 0 <= low <= high")]
fn rejects_swapped_thresholds() {
    let options = CannyOptions {
        low_threshold: 0.5,
        high_threshold: 0.2,
        ..Default::default()
    };
    let _ = canny(draw(8, 8, |_, _| 0.0), options);
}

#[test]
#[should_panic(expected = "canny: expected an image of shape [N, 1 or 3, H, W]")]
fn rejects_two_channels() {
    let x = Tensor::zeros([1, 2, 8, 8], &base_device());
    let _ = canny(x, CannyOptions::default());
}
