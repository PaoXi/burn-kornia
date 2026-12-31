//! A scene of spheres on a floor, and a camera that photographs it.

use crate::camera::{rotation, Mat3, Motion, IDENTITY};

/// Width and height of the photos.
pub const W: usize = 224;
pub const H: usize = 168;
/// Focal length in pixels.
pub const FOCAL: f32 = 200.0;
/// Distance between neighbouring cameras. The unit of length is a meter.
pub const BASELINE: f64 = 0.25;

const FLOOR: f32 = 1.0;
const WALL: f32 = 7.0;

type Vec3 = [f32; 3];

fn dot(a: Vec3, b: Vec3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// The left and the right camera, exactly to the sides of the middle one.
pub fn side_by_side() -> [Motion; 2] {
    // A point at `p` in the middle camera's frame is at `p - x` in the frame of one at `x`.
    [BASELINE, -BASELINE].map(|x| Motion {
        rotation: IDENTITY,
        translation: [x, 0.0, 0.0],
    })
}

/// The left and the right camera as if held by hand: up to a third nearer or farther, a few
/// centimeters off in height and distance, and turned by up to 4 degrees around each axis.
#[allow(dead_code)] // For tests.
pub fn held_by_hand(seed: u32) -> [Motion; 2] {
    let mut state = u64::from(seed) + 1;
    let mut random = |size: f64| {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        size * ((state >> 40) as f64 / (1u64 << 23) as f64 - 1.0)
    };
    [-BASELINE, BASELINE].map(|x| {
        let position = [x + random(0.08), random(0.06), random(0.08)];
        let turn = rotation([random(0.07), random(0.07), random(0.07)]);
        Motion {
            rotation: turn,
            translation: turn.map(|r| -(0..3).map(|k| r[k] * position[k]).sum::<f64>()),
        }
    })
}

/// Smooth random values in `[0, 1]`, a different pattern for each seed.
fn noise(x: f32, y: f32, seed: u32) -> f32 {
    let corner = |ix: i32, iy: i32| {
        let mut h = (ix as u32).wrapping_mul(0x9e37_79b1)
            ^ (iy as u32).wrapping_mul(0x85eb_ca77)
            ^ seed.wrapping_mul(0xc2b2_ae3d);
        h = (h ^ (h >> 15)).wrapping_mul(0x2c1b_3c6d);
        h = (h ^ (h >> 12)).wrapping_mul(0x297a_2d39);
        (h ^ (h >> 15)) as f32 / u32::MAX as f32
    };
    let (ix, iy) = (x.floor(), y.floor());
    let ease = |t: f32| t * t * (3.0 - 2.0 * t);
    let (tx, ty) = (ease(x - ix), ease(y - iy));
    let (ix, iy) = (ix as i32, iy as i32);
    let top = corner(ix, iy) * (1.0 - tx) + corner(ix + 1, iy) * tx;
    let bottom = corner(ix, iy + 1) * (1.0 - tx) + corner(ix + 1, iy + 1) * tx;
    top * (1.0 - ty) + bottom * ty
}

#[derive(Clone, Debug)]
struct Sphere {
    /// x to the right, y down, z away from the camera.
    center: Vec3,
    radius: f32,
    color: Vec3,
}

/// Spheres of different sizes in front of a wall.
#[derive(Clone, Debug)]
pub struct Scene {
    spheres: Vec<Sphere>,
    /// Selects the patterns on all surfaces.
    seed: u32,
}

impl Default for Scene {
    fn default() -> Self {
        let sphere = |center, radius, color| Sphere {
            center,
            radius,
            color,
        };
        Self {
            spheres: vec![
                sphere([-0.85, 0.45, 2.9], 0.55, COLORS[0]),
                sphere([0.75, 0.55, 2.3], 0.45, COLORS[1]),
                sphere([0.25, 0.05, 4.3], 0.95, COLORS[2]),
                sphere([1.9, -0.6, 5.2], 0.70, COLORS[3]),
            ],
            seed: 0,
        }
    }
}

const COLORS: [Vec3; 5] = [
    [1.0, 0.48, 0.24],
    [1.0, 0.82, 0.40],
    [0.72, 0.20, 0.50],
    [0.30, 0.62, 0.80],
    [0.45, 0.72, 0.42],
];

impl Scene {
    /// Three to five spheres at random places in view, none closer than 1.8 m.
    #[allow(dead_code)] // The example shows the default scene, the browser demo also this one.
    pub fn random(seed: u32) -> Self {
        let mut state = u64::from(seed) + 1;
        let mut random = |from: f32, to: f32| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            from + (to - from) * (state >> 40) as f32 / (1u64 << 24) as f32
        };
        let count = random(3.0, 6.0) as usize;
        let first_color = random(0.0, 5.0) as usize;
        let mut spheres: Vec<Sphere> = Vec::new();
        for _ in 0..200 {
            if spheres.len() == count {
                break;
            }
            let radius = random(0.35, 0.95);
            let z = random(1.8 + radius, 5.6);
            let x = random(-0.45, 0.45) * z;
            // Most of them lie on the floor.
            let y = (FLOOR - radius) - random(-1.2, 1.0).max(0.0);
            let center = [x, y, z];
            let apart = spheres.iter().all(|other| {
                let d = [0, 1, 2].map(|k| center[k] - other.center[k]);
                dot(d, d).sqrt() > radius + other.radius + 0.1
            });
            if apart {
                let color = COLORS[(first_color + spheres.len()) % COLORS.len()];
                spheres.push(Sphere {
                    center,
                    radius,
                    color,
                });
            }
        }
        Self {
            spheres,
            seed: seed.wrapping_mul(100),
        }
    }

    /// Color and depth seen from `from` in direction `ray`, which has a length of 1 along the
    /// direction in which the camera looks.
    fn trace(&self, from: Vec3, ray: Vec3) -> (Vec3, f32) {
        // The ray reaches depth `z` at `from + z * ray`.
        let mut depth = (WALL - from[2]) / ray[2];
        let mut on_wall = true;
        if ray[1] > 0.0 && (FLOOR - from[1]) / ray[1] < depth {
            (depth, on_wall) = ((FLOOR - from[1]) / ray[1], false);
        }
        let mut hit_sphere = None;
        for (i, Sphere { center, radius, .. }) in self.spheres.iter().enumerate() {
            let to = [0, 1, 2].map(|k| center[k] - from[k]);
            let (a, b) = (dot(ray, ray), dot(ray, to));
            let discriminant = b * b - a * (dot(to, to) - radius * radius);
            if discriminant > 0.0 {
                let z = (b - discriminant.sqrt()) / a;
                if z > 0.0 && z < depth {
                    (depth, hit_sphere) = (z, Some(i));
                }
            }
        }

        let hit = [0, 1, 2].map(|k| from[k] + depth * ray[k]);
        let texture = |u: f32, v: f32, seed: u32| {
            let seed = self.seed.wrapping_add(seed);
            0.5 * noise(u, v, seed)
                + 0.3 * noise(2.7 * u, 2.7 * v, seed + 1)
                + 0.2 * noise(6.1 * u, 6.1 * v, seed + 2)
        };
        let (base, pattern, light) = if let Some(i) = hit_sphere {
            let sphere = &self.spheres[i];
            let normal = [0, 1, 2].map(|k| (hit[k] - sphere.center[k]) / sphere.radius);
            let light = 0.55 + 0.45 * dot(normal, [-0.48, -0.64, -0.6]).max(0.0);
            // Rounding can make it a little longer than 1.
            let v = normal[1].clamp(-1.0, 1.0).asin();
            let u = normal[0].atan2(-normal[2]);
            let pattern = texture(4.0 * u, 4.0 * v, 10 * i as u32);
            (sphere.color, pattern, light)
        } else if !on_wall {
            let pattern = texture(3.0 * hit[0], 3.0 * hit[2], 50);
            ([0.86, 0.80, 0.72], pattern, 0.9)
        } else {
            let pattern = texture(1.6 * hit[0], 1.6 * hit[1], 60);
            ([0.42, 0.38, 0.62], pattern, 0.9)
        };
        let shade = light * (0.35 + 0.9 * pattern);
        (base.map(|c| (c * shade).clamp(0.0, 1.0)), depth)
    }

    /// Take a photo with the middle camera: `[3, H, W]` colors, and the `[H, W]` true depth.
    pub fn photo(&self) -> (Vec<f32>, Vec<f32>) {
        self.photo_from(&Motion {
            rotation: IDENTITY,
            translation: [0.0; 3],
        })
    }

    /// Take a photo with another camera.
    pub fn photo_from(&self, camera: &Motion) -> (Vec<f32>, Vec<f32>) {
        // The camera sees the point `rotation * p + translation` at its origin.
        let back: Mat3 = [0, 1, 2].map(|r| [0, 1, 2].map(|c| camera.rotation[c][r]));
        let t = camera.translation;
        let from = back.map(|r| -(r[0] * t[0] + r[1] * t[1] + r[2] * t[2]) as f32);
        let back = back.map(|r| r.map(|v| v as f32));
        let mut pixels = vec![0.0; 3 * H * W];
        let mut depths = Vec::with_capacity(H * W);
        let ray = |x: f32, y: f32| {
            let x = (x - (W - 1) as f32 / 2.0) / FOCAL;
            let y = (y - (H - 1) as f32 / 2.0) / FOCAL;
            back.map(|r| dot(r, [x, y, 1.0]))
        };
        for y in 0..H {
            for x in 0..W {
                // Average 3x3 rays, like a sensor does, so that edges are smooth.
                for i in 0..9 {
                    let (dx, dy) = ((i % 3 - 1) as f32 / 3.0, (i / 3 - 1) as f32 / 3.0);
                    let (color, _) = self.trace(from, ray(x as f32 + dx, y as f32 + dy));
                    for c in 0..3 {
                        pixels[(c * H + y) * W + x] += color[c] / 9.0;
                    }
                }
                depths.push(self.trace(from, ray(x as f32, y as f32)).1);
            }
        }
        (pixels, depths)
    }
}

/// Average of `|learned - true| / true`, in percent.
pub fn error_percent(learned: &[f32], truth: &[f32]) -> f32 {
    let sum: f32 = learned
        .iter()
        .zip(truth)
        .map(|(l, t)| (l - t).abs() / t)
        .sum();
    100.0 * sum / truth.len() as f32
}

/// Near is bright, far is dark. Linear in inverse depth, like the shift between the photos.
pub fn depth_color(depth: f32) -> [f32; 3] {
    let far = 1.0 / 7.5;
    color((1.0 / depth - far) / (1.0 / 1.8 - far))
}

/// Colors for a scene with other depths: from its farthest to its nearest parts.
pub fn depth_colors(depth: &[f32]) -> Vec<[f32; 3]> {
    let mut sorted: Vec<f32> = depth.iter().map(|d| 1.0 / d).collect();
    sorted.sort_by(f32::total_cmp);
    let far = sorted[sorted.len() / 50];
    let near = sorted[sorted.len() - 1 - sorted.len() / 50];
    let range = (near - far).max(1e-6);
    depth
        .iter()
        .map(|d| color((1.0 / d - far) / range))
        .collect()
}

/// From dark at 0 to bright at 1.
fn color(t: f32) -> [f32; 3] {
    const COLORS: [[f32; 3]; 5] = [
        [0.05, 0.03, 0.15],
        [0.30, 0.10, 0.45],
        [0.72, 0.20, 0.50],
        [1.00, 0.48, 0.24],
        [1.00, 0.93, 0.62],
    ];
    let t = t.clamp(0.0, 1.0) * (COLORS.len() - 1) as f32;
    let i = (t as usize).min(COLORS.len() - 2);
    [0, 1, 2].map(|c| COLORS[i][c] + (COLORS[i + 1][c] - COLORS[i][c]) * (t - i as f32))
}
