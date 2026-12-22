//! Tests for the seeded sequential RandAugment policy (`rand_augment`).

mod common;

use burn::tensor::Tensor;
use burn_kornia::{
    color_jitter, rand_augment, random_affine, random_erasing, AppliedAugment, AugmentOp,
    ColorJitterConfig, RandAugmentConfig, RandomAffineConfig, RandomErasingConfig,
};
use common::*;

/// Deterministic `[N, 3, H, W]` image with varied finite values in `[-1.5, 1.5]`.
fn make_image(n: usize, h: usize, w: usize) -> Vec<f32> {
    let total = n * 3 * h * w;
    (0..total)
        .map(|i| (((i * 13 + 5) % 29) as f32 - 14.0) / 10.0)
        .collect()
}

fn shape_of(n: usize, h: usize, w: usize) -> [usize; 4] {
    [n, 3, h, w]
}

/// SplitMix64 reference copy of the RNG in `src/augmentation/rng.rs`.
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

/// A config whose sub-configs are all non-trivial so every op visibly changes the image.
fn active_config(num_ops: usize) -> RandAugmentConfig {
    RandAugmentConfig {
        num_ops,
        affine: RandomAffineConfig {
            degrees: (-20.0, 20.0),
            translate: (0.15, 0.15),
            scale: (0.85, 1.15),
            ..RandomAffineConfig::default()
        },
        color: ColorJitterConfig {
            brightness: (0.7, 1.3),
            contrast: (0.7, 1.3),
            saturation: (0.7, 1.3),
            hue: (-20.0, 20.0),
        },
        erasing: RandomErasingConfig {
            p: 0.8,
            area: (0.05, 0.3),
            aspect: (0.5, 2.0),
            value: 0.25,
        },
    }
}

#[test]
fn num_ops_zero_is_identity_and_empty_ops() {
    let vals = make_image(1, 4, 5);
    let shape = shape_of(1, 4, 5);
    let cfg = RandAugmentConfig {
        num_ops: 0,
        ..active_config(0)
    };
    let input = tensor4(&vals, shape);
    let res = rand_augment(input, cfg, 42);
    assert!(res.ops.is_empty(), "num_ops=0 must produce empty ops");
    assert_eq!(res.image.dims(), shape);
    assert_eq!(to_vec(&res.image), vals, "num_ops=0 must be bit-identical");
    assert_eq!(max_abs_diff(&to_vec(&res.image), &vals), 0.0);
}

#[test]
fn ops_len_and_shape_preserved_for_various_counts() {
    let vals = make_image(2, 6, 7);
    let shape = shape_of(2, 6, 7);
    for num_ops in [1usize, 2, 3, 5] {
        let cfg = active_config(num_ops);
        for seed in [0u64, 7, 12345] {
            let res = rand_augment(tensor4(&vals, shape), cfg, seed);
            assert_eq!(res.ops.len(), num_ops, "ops.len() must equal num_ops");
            assert_eq!(res.image.dims(), shape, "shape must be preserved");
            let out = to_vec(&res.image);
            assert!(out.iter().all(|v| v.is_finite()), "outputs must be finite");
            for op in &res.ops {
                let variant = match op {
                    AppliedAugment::RandomAffine(_) => AugmentOp::RandomAffine,
                    AppliedAugment::ColorJitter(_) => AugmentOp::ColorJitter,
                    AppliedAugment::RandomErasing(_) => AugmentOp::RandomErasing,
                };
                // Every record is one of the three allowed variants.
                assert!(matches!(
                    variant,
                    AugmentOp::RandomAffine | AugmentOp::ColorJitter | AugmentOp::RandomErasing
                ));
            }
        }
    }
}

#[test]
fn deterministic_replay_and_seed_sensitivity() {
    let vals = make_image(1, 6, 6);
    let shape = shape_of(1, 6, 6);
    let cfg = active_config(3);
    for seed in [1u64, 777, 0xdead_beef] {
        let a = rand_augment(tensor4(&vals, shape), cfg, seed);
        let b = rand_augment(tensor4(&vals, shape), cfg, seed);
        assert_eq!(
            a.ops, b.ops,
            "same seed must give identical ops (seed {seed})"
        );
        assert_eq!(a.image.dims(), b.image.dims());
        assert_close(
            &to_vec(&a.image),
            &to_vec(&b.image),
            1e-6,
            0.0,
            "replay image",
        );
    }
    // Different seeds differ for at least one of several pairs.
    let mut any_diff = false;
    let seeds = [1u64, 2, 3, 4, 5, 6];
    for pair in seeds.chunks(2) {
        let a = rand_augment(tensor4(&vals, shape), cfg, pair[0]);
        let b = rand_augment(tensor4(&vals, shape), cfg, pair[1]);
        if a.ops != b.ops || max_abs_diff(&to_vec(&a.image), &to_vec(&b.image)) > 0.0 {
            any_diff = true;
        }
    }
    assert!(any_diff, "different seeds should produce different results");
}

/// Strong parity: independently derive idx + child seeds via a SplitMix64 copy and replay the
/// individual public ops sequentially; must match `rand_augment` exactly (tol 1e-6).
#[test]
fn parity_with_manual_splitmix64_replay() {
    let vals = make_image(2, 5, 6);
    let shape = shape_of(2, 5, 6);
    for (num_ops, seed) in [(1usize, 11u64), (3, 2026), (5, 999_983)] {
        let cfg = active_config(num_ops);
        let res = rand_augment(tensor4(&vals, shape), cfg, seed);

        let mut rng = SplitMix64::new(seed);
        let mut img = tensor4(&vals, shape);
        let mut ops = Vec::new();
        for _ in 0..num_ops {
            let idx = ((rng.next_u64() >> 32) as usize) % 3;
            let child_seed = rng.next_u64();
            match idx {
                0 => {
                    let (next, p) = random_affine(img, cfg.affine, child_seed);
                    img = next;
                    ops.push(AppliedAugment::RandomAffine(p));
                }
                1 => {
                    let (next, p) = color_jitter(img, cfg.color, child_seed);
                    img = next;
                    ops.push(AppliedAugment::ColorJitter(p));
                }
                _ => {
                    let (next, r) = random_erasing(img, cfg.erasing, child_seed);
                    img = next;
                    ops.push(AppliedAugment::RandomErasing(r));
                }
            }
        }
        assert_eq!(
            res.ops, ops,
            "ops must match manual replay (num_ops={num_ops}, seed={seed})"
        );
        assert_close(
            &to_vec(&res.image),
            &to_vec(&img),
            1e-6,
            0.0,
            "image must match manual replay",
        );
    }
}

/// Finite-difference gradient check through the composed sequential policy.
/// For fixed params (only the seed determines them) the composition is linear in the image,
/// so central differences with eps=1e-3 match the autodiff gradient tightly.
#[test]
fn gradient_finite_difference_through_policy() {
    let shape = shape_of(1, 4, 4);
    let n = 3 * 4 * 4;
    // Keep away from zeros so erasing fill=0 is distinguishable.
    let base: Vec<f32> = (0..n)
        .map(|i| 0.2 + 0.1 * ((i * 11 % 17) as f32) + 0.02 * (i as f32))
        .collect();
    let cfg = active_config(2);
    let seed = 4242u64;
    let weights: Vec<f32> = (0..n).map(|i| 1.0 + 0.1 * ((i % 7) as f32)).collect();

    // Pick the seed region and verify the output is finite/non-trivial.
    let probe = rand_augment(tensor4(&base, shape), cfg, seed);
    assert!(to_vec(&probe.image).iter().all(|v| v.is_finite()));
    assert_eq!(probe.ops.len(), 2);

    let loss = |vals: &[f32]| -> f32 {
        let res = rand_augment(tensor4(vals, shape), cfg, seed);
        to_vec(&res.image)
            .iter()
            .zip(weights.iter())
            .map(|(a, w)| a * w)
            .sum::<f32>()
    };

    let dev = autodiff_device();
    let leaf = tensor4_on(&base, shape, &dev).require_grad();
    let res = rand_augment(leaf.clone(), cfg, seed);
    let loss_t = res.image.reshape([n]).mul(tensor1_on(&weights, &dev)).sum();
    let grads = loss_t.backward();
    let analytic = to_vec(&leaf.grad(&grads).expect("image grad"));

    // The affine's bilinear sampling has kinks (grid/sample boundaries), so use the
    // documented grid/warp central-difference step eps=1e-2 and a gradient tolerance of
    // 5e-3 + 2e-3*|g| (same as the affine tests).
    let numeric = central_diff(&base, 1e-2, loss);
    assert_grad_close(&analytic, &numeric, 5e-3, 2e-3, "rand_augment grad");
}

#[test]
#[should_panic(expected = "rand_augment")]
fn rejects_non_rgb_channel_count() {
    let vals = vec![0.5f32; 4 * 4];
    let _ = rand_augment(
        tensor4(&vals, [1, 1, 4, 4]),
        RandAugmentConfig::default(),
        1,
    );
}

#[test]
#[should_panic(expected = "rand_augment")]
fn rejects_num_ops_above_16() {
    let vals = make_image(1, 4, 4);
    let cfg = RandAugmentConfig {
        num_ops: 17,
        ..active_config(17)
    };
    let _ = rand_augment(tensor4(&vals, shape_of(1, 4, 4)), cfg, 1);
}

#[test]
#[should_panic(expected = "rand_augment")]
fn rejects_zero_height() {
    let vals: Vec<f32> = Vec::new();
    let _ = rand_augment(
        Tensor::<4>::from_data(
            burn::tensor::TensorData::new(vals, [1, 3, 0, 4]),
            &base_device(),
        ),
        RandAugmentConfig::default(),
        1,
    );
}

#[test]
#[should_panic(expected = "rand_augment")]
fn rejects_zero_width() {
    let vals: Vec<f32> = Vec::new();
    let _ = rand_augment(
        Tensor::<4>::from_data(
            burn::tensor::TensorData::new(vals, [1, 3, 4, 0]),
            &base_device(),
        ),
        RandAugmentConfig::default(),
        1,
    );
}

/// Delegated validation: whichever sub-config the seed selects, an invalid one must panic
/// (all three sub-configs are invalid here, and num_ops=1 draws exactly one op).
#[test]
fn sub_config_validation_is_delegated() {
    let vals = make_image(1, 4, 4);
    let bad = RandAugmentConfig {
        num_ops: 1,
        affine: RandomAffineConfig {
            scale: (-1.0, -0.5),
            ..RandomAffineConfig::default()
        },
        color: ColorJitterConfig {
            brightness: (-1.0, -0.5),
            ..ColorJitterConfig::default()
        },
        erasing: RandomErasingConfig {
            p: 1.5,
            ..RandomErasingConfig::default()
        },
    };
    // Panic comes from the selected op (its message names that op, not "rand_augment");
    // check all three possible selected ops abort.
    for seed in 0u64..8 {
        let res = std::panic::catch_unwind(|| {
            let _ = rand_augment(tensor4(&vals, shape_of(1, 4, 4)), bad, seed);
        });
        assert!(
            res.is_err(),
            "invalid selected sub-config must panic (seed {seed})"
        );
    }
}
