//! Seeded augmentation replay example.
//!
//! Demonstrates that the same seed and config always produce identical
//! parameters and pixel outputs for `random_affine`, `color_jitter` and
//! `rand_augment`, and shows the label helpers `transform_bboxes` and
//! `transform_keypoints` staying consistent with the sampled affine params.
//!
//! Run with: `cargo run --example augmentation_replay`

use burn::tensor::{Device, Tensor, TensorData};
use burn_kornia::{
    color_jitter, rand_augment, random_affine, transform_bboxes, transform_keypoints, BBox,
    ColorJitterConfig, RandAugmentConfig, RandomAffineConfig,
};

const H: usize = 16;
const W: usize = 16;
const SEED: u64 = 42;

/// Deterministic RGB image `[1, 3, H, W]` with values in `[0, 1]`.
fn make_rgb() -> Tensor<4> {
    let device = Device::flex();
    let mut v = Vec::with_capacity(3 * H * W);
    for c in 0..3 {
        for y in 0..H {
            for x in 0..W {
                let fx = x as f32 / (W - 1) as f32;
                let fy = y as f32 / (H - 1) as f32;
                v.push(0.2 + 0.6 * fx * (1.0 - 0.3 * fy) + 0.1 * c as f32);
            }
        }
    }
    Tensor::from_data(TensorData::new(v, [1, 3, H, W]), &device)
}

/// Read a tensor's values as `Vec<f32>`.
fn host<const D: usize>(t: &Tensor<D>) -> Vec<f32> {
    t.to_data().try_to_vec::<f32>().expect("tensor is f32")
}

/// Maximum absolute difference between two slices (panics on length mismatch).
fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "max_abs_diff: length mismatch");
    a.iter()
        .zip(b)
        .fold(0.0f32, |m, (x, y)| m.max((x - y).abs()))
}

fn main() {
    let image = make_rgb();
    assert_eq!(image.dims(), [1, 3, H, W]);

    // ---- random_affine: same seed replays identical params + image ----------
    let affine_cfg = RandomAffineConfig::default();
    let (a1, p1) = random_affine(image.clone(), affine_cfg, SEED);
    let (a2, p2) = random_affine(image.clone(), affine_cfg, SEED);
    assert_eq!(p1, p2, "random_affine params must replay for the same seed");
    let a_diff = max_abs_diff(&host(&a1), &host(&a2));
    assert!(
        a_diff <= 1e-6,
        "random_affine output must replay, diff={a_diff}"
    );
    println!(
        "random_affine seed={SEED}: angle={:.3}deg translate=({:.4}, {:.4}) scale={:.4} => out {:?}, replay_diff={a_diff:.3e}",
        p1.angle_deg, p1.translate_x, p1.translate_y, p1.scale, a1.dims()
    );

    // ---- label helpers use the sampled affine params ------------------------
    let bboxes = [
        BBox {
            x_min: 4.0,
            y_min: 3.0,
            x_max: 10.0,
            y_max: 11.0,
        },
        BBox {
            x_min: 0.0,
            y_min: 0.0,
            x_max: 2.5,
            y_max: 4.0,
        },
    ];
    let tb1 = transform_bboxes(&bboxes, &p1, (H, W), (H, W));
    let tb2 = transform_bboxes(&bboxes, &p2, (H, W), (H, W));
    assert_eq!(
        tb1.len(),
        bboxes.len(),
        "transform_bboxes must preserve length"
    );
    assert_eq!(
        tb1, tb2,
        "transformed bboxes must replay for the same params"
    );
    for b in &tb1 {
        assert!(
            b.x_min.is_finite()
                && b.y_min.is_finite()
                && b.x_max.is_finite()
                && b.y_max.is_finite(),
            "transformed bbox must be finite: {b:?}"
        );
        assert!(
            b.x_min <= b.x_max && b.y_min <= b.y_max,
            "bbox min<=max: {b:?}"
        );
        assert!(
            b.x_min >= 0.0 && b.y_min >= 0.0 && b.x_max <= W as f32 && b.y_max <= H as f32,
            "transformed bbox must stay inside output bounds [0,{W}]x[0,{H}]: {b:?}"
        );
    }
    println!("transform_bboxes: {} boxes -> {}", bboxes.len(), tb1.len());
    for (i, b) in tb1.iter().enumerate() {
        println!(
            "  bbox[{i}]: x=[{:.2}, {:.2}] y=[{:.2}, {:.2}]",
            b.x_min, b.x_max, b.y_min, b.y_max
        );
    }

    let points = [[6.0f32, 7.0], [12.0, 9.5], [1.5, 14.0]];
    let kp1 = transform_keypoints(&points, &p1, (H, W), (H, W));
    let kp2 = transform_keypoints(&points, &p2, (H, W), (H, W));
    assert_eq!(
        kp1.len(),
        points.len(),
        "transform_keypoints must preserve length"
    );
    assert_eq!(
        kp1, kp2,
        "transformed keypoints must replay for the same params"
    );
    for (i, p) in kp1.iter().enumerate() {
        assert!(
            p[0].is_finite() && p[1].is_finite(),
            "keypoint[{i}] must be finite: {p:?}"
        );
    }
    println!(
        "transform_keypoints: {} points -> first ({:.2}, {:.2})",
        points.len(),
        kp1[0][0],
        kp1[0][1]
    );

    // ---- color_jitter: same seed replays identical params + image -----------
    let cj_cfg = ColorJitterConfig {
        brightness: (0.8, 1.2),
        contrast: (0.8, 1.2),
        saturation: (0.8, 1.2),
        hue: (-15.0, 15.0),
    };
    let (c1, cp1) = color_jitter(image.clone(), cj_cfg, SEED);
    let (c2, cp2) = color_jitter(image.clone(), cj_cfg, SEED);
    assert_eq!(
        cp1, cp2,
        "color_jitter params must replay for the same seed"
    );
    let c_diff = max_abs_diff(&host(&c1), &host(&c2));
    assert!(
        c_diff <= 1e-6,
        "color_jitter output must replay, diff={c_diff}"
    );
    assert_eq!(c1.dims(), image.dims(), "color_jitter must preserve shape");
    println!(
        "color_jitter seed={SEED}: brightness={:.4} contrast={:.4} saturation={:.4} hue={:.3}deg, replay_diff={c_diff:.3e}",
        cp1.brightness, cp1.contrast, cp1.saturation, cp1.hue_deg
    );

    // ---- rand_augment: same seed replays identical ops + image --------------
    let ra_cfg = RandAugmentConfig {
        num_ops: 4,
        ..Default::default()
    };
    let r1 = rand_augment(image.clone(), ra_cfg, SEED);
    let r2 = rand_augment(image.clone(), ra_cfg, SEED);
    assert_eq!(
        r1.ops.len(),
        ra_cfg.num_ops,
        "rand_augment must apply num_ops ops"
    );
    assert_eq!(
        r1.ops, r2.ops,
        "rand_augment ops must replay for the same seed"
    );
    assert_eq!(
        r1.image.dims(),
        image.dims(),
        "rand_augment must preserve shape"
    );
    let r_diff = max_abs_diff(&host(&r1.image), &host(&r2.image));
    assert!(
        r_diff <= 1e-6,
        "rand_augment output must replay, diff={r_diff}"
    );
    println!(
        "rand_augment seed={SEED} num_ops={}: {} ops applied, replay_diff={r_diff:.3e}",
        ra_cfg.num_ops,
        r1.ops.len()
    );
    for (i, op) in r1.ops.iter().enumerate() {
        match op {
            burn_kornia::AppliedAugment::RandomAffine(p) => println!(
                "  op[{i}]: RandomAffine angle={:.3}deg translate=({:.4}, {:.4}) scale={:.4}",
                p.angle_deg, p.translate_x, p.translate_y, p.scale
            ),
            burn_kornia::AppliedAugment::ColorJitter(p) => println!(
                "  op[{i}]: ColorJitter brightness={:.4} contrast={:.4} saturation={:.4} hue={:.3}deg",
                p.brightness, p.contrast, p.saturation, p.hue_deg
            ),
            burn_kornia::AppliedAugment::RandomErasing(region) => match region {
                Some(r) => println!(
                    "  op[{i}]: RandomErasing region top={} left={} h={} w={}",
                    r.top, r.left, r.height, r.width
                ),
                None => println!("  op[{i}]: RandomErasing skipped"),
            },
        }
    }

    println!("augmentation_replay OK: identical seeds replay identical params, outputs and labels");
}
