//! `examples/depth_from_photos` finds out how a camera moved, and a first depth. Check both on
//! scenes where they are known.

mod common;

#[allow(dead_code)]
#[path = "../examples/depth_from_photos/camera.rs"]
mod camera;
#[allow(dead_code)]
#[path = "../examples/depth_from_photos/scene.rs"]
mod scene;
#[path = "../examples/depth_from_photos/sweep.rs"]
mod sweep;

use camera::{find_cameras, length, Photos, Vec3, CELL};
use common::base_device;
use scene::{held_by_hand, Scene, FOCAL, H, W};
use sweep::sweep;

fn photos(scene: &Scene, seed: u32) -> Photos {
    let [left, right] = held_by_hand(seed).map(|motion| scene.photo_from(&motion).0);
    Photos {
        pixels: [left, scene.photo().0, right],
        height: H,
        width: W,
        focal: FOCAL,
    }
}

fn degrees_between(a: Vec3, b: Vec3) -> f64 {
    let cosine = (0..3).map(|k| a[k] * b[k]).sum::<f64>() / (length(a) * length(b));
    cosine.clamp(-1.0, 1.0).acos().to_degrees()
}

#[test]
fn finds_cameras_held_by_hand() {
    let device = base_device();
    // One is enough here, `web/tests/converges.rs` has many more.
    for seed in [3] {
        let scene = Scene::random(seed);
        let mut photos = photos(&scene, seed);
        // The right photo is darker.
        photos.pixels[2]
            .iter_mut()
            .for_each(|v| *v = 0.85 * *v + 0.02);
        let cameras = pollster::block_on(find_cameras(&photos, &device)).unwrap();
        let truth = held_by_hand(seed);
        for (found, truth) in cameras.motions.iter().zip(&truth) {
            for (a, b) in found.rotation.iter().zip(&truth.rotation) {
                let error = degrees_between(*a, *b);
                assert!(
                    error < 0.3,
                    "seed {seed}: turned wrong by {error:.2} degrees"
                );
            }
            let error = degrees_between(found.translation, truth.translation);
            assert!(error < 3.0, "seed {seed}: moved {error:.1} degrees off");
        }
        let ratio = |m: &[camera::Motion; 2]| length(m[0].translation) / length(m[1].translation);
        let ratio = ratio(&cameras.motions) / ratio(&truth);
        assert!((ratio - 1.0).abs() < 0.03, "seed {seed}: lengths {ratio}");
        assert!((cameras.brightness[1].0 - 0.85).abs() < 0.05);

        // The rough depth is right up to the size of the scene, except next to edges.
        let depth = scene.photo().1;
        let size = length(truth[0].translation) / length(cameras.motions[0].translation);
        let columns = W.div_ceil(CELL);
        let good = (0..cameras.inverse_depth.len())
            .filter(|i| {
                let (x, y) = (i % columns * CELL + CELL / 2, i / columns * CELL + CELL / 2);
                let found = size as f32 / cameras.inverse_depth[*i];
                (found / depth[y * W + x] - 1.0).abs() < 0.1
            })
            .count();
        let share = good as f32 / cameras.inverse_depth.len() as f32;
        assert!(
            share > 0.8,
            "seed {seed}: only {share} of the depths are right"
        );
    }
}

#[test]
fn photos_of_different_scenes_are_an_error() {
    let mut photos = photos(&Scene::random(1), 1);
    photos.pixels[2] = Scene::random(7).photo().0;
    assert!(pollster::block_on(find_cameras(&photos, &base_device())).is_err());
}

#[test]
fn photos_without_texture_are_an_error() {
    let mut photos = photos(&Scene::random(1), 1);
    photos.pixels = [0.2, 0.4, 0.6].map(|v| vec![v; 3 * H * W]);
    assert!(pollster::block_on(find_cameras(&photos, &base_device())).is_err());
}

#[test]
fn photos_from_one_place_are_an_error() {
    let mut photos = photos(&Scene::random(1), 1);
    photos.pixels = [0, 1, 2].map(|_| photos.pixels[1].clone());
    let result = pollster::block_on(find_cameras(&photos, &base_device()));
    assert!(result.err().unwrap().contains("moved too little"));
}
#[test]
fn rendered_photos_have_no_nan() {
    // The tops of spheres in these scenes: `asin` of a little more than 1.
    for seed in [146, 1196, 1633, 2932] {
        let (pixels, _) = Scene::random(seed).photo();
        assert!(pixels.iter().all(|v| v.is_finite()), "scene {seed}");
    }
}

#[test]
fn sweep_finds_the_depth_of_most_pixels() {
    let scene = Scene::random(3);
    let photos = photos(&scene, 3);
    let truth: Vec<f32> = scene.photo().1.iter().map(|depth| 1.0 / depth).collect();
    // In units of a typical depth, like the result of `find_cameras`.
    let typical = truth.iter().sum::<f32>() / truth.len() as f32;
    let motions = held_by_hand(3).map(|m| camera::Motion {
        translation: m.translation.map(|t| t * typical as f64),
        ..m
    });
    // The rough depth only tells how near things can be, not where.
    let nearest = truth.iter().copied().fold(0.0, f32::max) / typical;
    let rough = vec![nearest; H.div_ceil(CELL) * W.div_ceil(CELL)];
    let found = pollster::block_on(sweep(&photos, &motions, &rough, &base_device()));
    let good = found
        .iter()
        .zip(&truth)
        .filter(|(found, truth)| (*found * typical / *truth - 1.0).abs() < 0.1)
        .count();
    let share = good as f32 / truth.len() as f32;
    assert!(share > 0.93, "only {share} of the depths are right");
}
