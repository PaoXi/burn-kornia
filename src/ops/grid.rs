//! Shared grid-construction helpers used by geometry operations.

use burn::tensor::{Device, Tensor, TensorData};

/// Build a normalized sampling grid of shape `[batch, out_h, out_w, 2]` whose
/// coordinates are `(x, y)` in the `[-1, 1]` range expected by
/// `Tensor::grid_sample_2d`.
///
/// When `align_corners` is `true`, pixel centers of the output grid map to
/// `2 * i / (size - 1) - 1` (and `0` when `size == 1`). When `false`, the
/// half-pixel convention maps pixel centers to `(2 * i + 1) / size - 1`.
/// The batch dimension is replicated: every batch element receives the same
/// identity sampling grid.
pub(crate) fn normalized_base_grid(
    batch: usize,
    out_hw: (usize, usize),
    align_corners: bool,
    device: &Device,
) -> Tensor<4> {
    let (out_h, out_w) = out_hw;
    assert!(batch > 0, "normalized_base_grid: batch must be > 0");
    assert!(
        out_h > 0 && out_w > 0,
        "normalized_base_grid: output spatial dimensions must be > 0"
    );

    let mut data = Vec::with_capacity(batch * out_h * out_w * 2);
    for _ in 0..batch {
        for y in 0..out_h {
            let ny = if align_corners {
                if out_h > 1 {
                    2.0 * y as f32 / (out_h - 1) as f32 - 1.0
                } else {
                    0.0
                }
            } else {
                (2.0 * y as f32 + 1.0) / out_h as f32 - 1.0
            };
            for x in 0..out_w {
                let nx = if align_corners {
                    if out_w > 1 {
                        2.0 * x as f32 / (out_w - 1) as f32 - 1.0
                    } else {
                        0.0
                    }
                } else {
                    (2.0 * x as f32 + 1.0) / out_w as f32 - 1.0
                };
                data.push(nx);
                data.push(ny);
            }
        }
    }

    let shape = [batch, out_h, out_w, 2];
    Tensor::<4>::from_data(TensorData::new(data, shape), device)
}
