//! Tilts that a visitor can make should all end up straight, and the depth of random scenes
//! should be learned. Needs a GPU:
//! `cargo test --release -- --ignored --nocapture`

use burn::tensor::{Device, DeviceKind};
use burn_kornia_web::scene::Scene;
use burn_kornia_web::{DepthFromPhotos, Straighten, CARD, SIZE};

/// How far each corner can be dragged. Same as in `index.html`.
const REACH: f32 = 0.25;

const TRIALS: usize = 60;
const SCENES: u32 = 60;

#[test]
#[ignore = "needs a GPU"]
fn random_tilts_end_up_straight() {
    let card = image::open("../assets/card.png").unwrap().to_rgba8();
    let mut demo = Straighten::new(&card, Device::wgpu(DeviceKind::DefaultDevice));
    let mut state = 1u64;
    let mut random = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 40) as f32 / (1u64 << 23) as f32 - 1.0
    };
    let mut failed = 0;
    for trial in 0..TRIALS {
        let corners = CARD.map(|c| (c + REACH * random()).clamp(-1.0, 1.0));
        demo.tilt(corners);
        while pollster::block_on(demo.step()) {}
        let worst = corners
            .iter()
            .zip(demo.corners())
            .map(|(a, b)| (a - b).abs() * SIZE as f32 / 2.0)
            .fold(0.0, f32::max);
        println!(
            "{trial:2}  loss {:.4}  corner error {worst:.2} px",
            demo.loss()
        );
        failed += (worst > 2.0) as usize;
    }
    assert_eq!(failed, 0, "{failed} of {TRIALS} tilts were not undone");
}

#[test]
#[ignore = "needs a GPU"]
fn depth_of_random_scenes_is_learned() {
    let device = Device::wgpu(DeviceKind::DefaultDevice);
    let mut demo = DepthFromPhotos::new(&Scene::default(), device);
    let mut errors = Vec::new();
    for seed in 0..SCENES {
        demo.set_scene(&Scene::random(seed));
        while pollster::block_on(demo.advance(50)) {}
        println!(
            "{seed:2}  loss {:.4}  depth error {:.1}%",
            demo.loss(),
            demo.error()
        );
        errors.push(demo.error());
    }
    errors.sort_by(f32::total_cmp);
    println!("median {:.1}%", errors[errors.len() / 2]);
    let failed = errors.iter().filter(|e| **e > 10.0).count();
    assert_eq!(
        failed, 0,
        "the depth of {failed} of {SCENES} scenes is wrong"
    );
}
