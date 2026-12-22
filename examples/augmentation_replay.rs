//! Augment a batch, move each image's labels with it, and replay the result from the seed.
//!
//! Run with: `cargo run --example augmentation_replay`

use burn::tensor::{Device, Distribution, Tensor};
use burn_kornia::{
    rand_augment, random_affine, transform_bboxes, transform_keypoints, AppliedAugment, BBox,
    RandAugmentConfig, RandomAffineConfig,
};

const HW: (usize, usize) = (48, 64);
const SEED: u64 = 42;

fn main() {
    let device = Device::flex();
    let images = Tensor::<4>::random([3, 3, HW.0, HW.1], Distribution::Default, &device);

    // One box and one keypoint per image, in pixels.
    let boxes = [BBox {
        x_min: 20.0,
        y_min: 12.0,
        x_max: 44.0,
        y_max: 36.0,
    }];
    let points = [[32.0, 24.0]];

    // Every image gets its own rotation, translation and scale.
    let (_warped, params) = random_affine(images.clone(), RandomAffineConfig::default(), SEED);
    for (i, p) in params.iter().enumerate() {
        let b = transform_bboxes(&boxes, p, HW, HW)[0];
        let [x, y] = transform_keypoints(&points, p, HW, HW)[0];
        println!(
            "image {i}: angle {:6.2} deg, scale {:.3} | box ({:.1}, {:.1})-({:.1}, {:.1}) | point ({x:.1}, {y:.1})",
            p.angle_deg, p.scale, b.x_min, b.y_min, b.x_max, b.y_max
        );
    }

    // A random sequence of augmentations, reported with the parameters of each image.
    let config = RandAugmentConfig {
        num_ops: 4,
        ..Default::default()
    };
    let first = rand_augment(images.clone(), config, SEED);
    for op in &first.ops {
        match op {
            AppliedAugment::RandomAffine(p) => {
                let angles: Vec<_> = p.iter().map(|p| p.angle_deg).collect();
                println!("affine:  angles {angles:.1?}");
            }
            AppliedAugment::ColorJitter(p) => {
                let brightness: Vec<_> = p.iter().map(|p| p.brightness).collect();
                println!("jitter:  brightness {brightness:.2?}");
            }
            AppliedAugment::RandomErasing(regions) => {
                let erased = regions.iter().flatten().count();
                println!("erasing: {erased} of {} images", regions.len());
            }
        }
    }

    // The same seed gives the same result.
    let second = rand_augment(images, config, SEED);
    assert_eq!(first.ops, second.ops);
    assert_eq!(first.image.to_data(), second.image.to_data());
    println!("replay with seed {SEED}: identical");
}
