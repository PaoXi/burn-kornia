//! A first depth for every pixel, from the photos and the motions of their cameras.
//!
//! 1. Each of 48 depths is tried for the whole photo at once: move the pixels of the side photos as
//!    if everything were that far away, and compare them with the middle photo (plane sweep).
//! 2. A single pixel matches at many depths. So each one gets the depth that fits it and also its
//!    neighbors in eight directions (semi-global matching).
//! 3. What neither side photo shows cannot be matched. It is usually behind something, so it gets
//!    the depth of the farther surfaces around it.

use crate::camera::{Motion, Photos, CELL};
use burn::tensor::{Device, Tensor, TensorData};
use burn_kornia::{ssim_map, warp_frame_depth, PaddingMode};

/// How many depths are tried.
const DEPTHS: usize = 48;
/// The smallest inverse depth that is tried. A typical one is 1.
const FARTHEST: f32 = 0.15;
/// A worse match than this says nothing about the depth.
const WORST: f32 = 0.3;
/// How much it costs to differ from the rough depth. Only matters where all depths match.
const ROUGH: f32 = 0.05;
/// What a neighbor costs that is one step nearer or farther, and any other neighbor.
const NEXT: f32 = 0.02;
const JUMP: f32 = 0.2;
/// If the pixels around one match worse than this, on average, its depth is not known.
const BAD: f32 = 0.15;
/// Smaller surfaces than this many pixels are mistakes.
const SMALLEST: usize = 150;

const DIRECTIONS: [(isize, isize); 8] = [
    (1, 0),
    (-1, 0),
    (0, 1),
    (0, -1),
    (1, 1),
    (-1, -1),
    (-1, 1),
    (1, -1),
];

/// The size of a photo.
#[derive(Clone, Copy)]
struct Size {
    h: usize,
    w: usize,
}

impl Size {
    /// The pixel `(dx, dy)` away from pixel `i`, if there is one.
    fn step(self, i: usize, (dx, dy): (isize, isize)) -> Option<usize> {
        let x = (i % self.w).checked_add_signed(dx)?;
        let y = (i / self.w).checked_add_signed(dy)?;
        (x < self.w && y < self.h).then_some(y * self.w + x)
    }

    /// The pixels at most `reach` away from pixel `i` in each direction.
    fn around(self, i: usize, reach: isize) -> impl Iterator<Item = usize> {
        (-reach..=reach)
            .flat_map(move |dy| (-reach..=reach).map(move |dx| (dx, dy)))
            .filter_map(move |offset| self.step(i, offset))
    }
}

/// Inverse depth of each pixel of the middle photo. `rough` has one for each cell of [`CELL`]
/// pixels.
pub async fn sweep(
    photos: &Photos,
    motions: &[Motion; 2],
    rough: &[f32],
    device: &Device,
) -> Vec<f32> {
    let size = Size {
        h: photos.height,
        w: photos.width,
    };
    let n = size.h * size.w;
    let nearest = 1.2 * rough.iter().copied().fold(0.5, f32::max);
    let step = (nearest - FARTHEST) / (DEPTHS - 1) as f32;
    let levels: Vec<f32> = (0..DEPTHS).map(|d| FARTHEST + step * d as f32).collect();
    let rough: Vec<f32> = (0..n)
        .map(|i| rough[i / size.w / CELL * size.w.div_ceil(CELL) + i % size.w / CELL])
        .collect();

    let mut costs = compare(photos, motions, &levels, device).await;
    for (costs, rough) in costs.chunks_mut(DEPTHS).zip(&rough) {
        for (cost, level) in costs.iter_mut().zip(&levels) {
            *cost += ROUGH * ((level - rough).abs() / (nearest - FARTHEST)).min(0.3);
        }
    }
    let gray: Vec<f32> = (0..n)
        .map(|i| {
            let color = |c: usize| photos.pixels[1][c * n + i];
            0.299 * color(0) + 0.587 * color(1) + 0.114 * color(2)
        })
        .collect();
    let steps = agree(&costs, &gray, size);
    let mut inverse_depth: Vec<f32> = steps.iter().map(|s| FARTHEST + step * s).collect();

    let match_cost: Vec<f32> = steps
        .iter()
        .zip(costs.chunks(DEPTHS))
        .map(|(s, costs)| costs[(s.round() as usize).min(DEPTHS - 1)])
        .collect();
    let seen = motions
        .each_ref()
        .map(|motion| seen(&inverse_depth, motion, photos.focal, size));
    let mut known: Vec<bool> = (0..n)
        .map(|i| {
            let (sum, count) = size.around(i, 2).fold((0.0, 0.0), |(sum, count), j| {
                (sum + match_cost[j], count + 1.0)
            });
            (seen[0][i] || seen[1][i]) && sum / count <= BAD
        })
        .collect();
    forget_small(&mut known, &inverse_depth, 1.5 * step, size);
    fill(&mut inverse_depth, &known, &rough, size);

    // Single wrong pixels are left.
    (0..n)
        .map(|i| {
            let mut near: Vec<f32> = size.around(i, 2).map(|j| inverse_depth[j]).collect();
            near.sort_by(f32::total_cmp);
            near[near.len() / 2]
        })
        .collect()
}

/// How badly each pixel matches at each depth: `DEPTHS` values for the first pixel, then for the
/// next.
async fn compare(
    photos: &Photos,
    motions: &[Motion; 2],
    levels: &[f32],
    device: &Device,
) -> Vec<f32> {
    let (h, w) = (photos.height, photos.width);
    let image = |i: usize| {
        let data = TensorData::new(photos.pixels[i].clone(), [1, 3, h, w]);
        Tensor::<4>::from_data(data, device)
    };
    let middle = image(1);
    let sides = [(0, &motions[0]), (2, &motions[1])].map(|(i, motion)| {
        let mut matrix = [[0.0; 4]; 4];
        for (row, (r, t)) in motion.rotation.iter().zip(motion.translation).enumerate() {
            matrix[row] = [r[0], r[1], r[2], t].map(|v| v as f32);
        }
        matrix[3][3] = 1.0;
        (image(i), Tensor::<3>::from_floats([matrix], device))
    });
    let focal = photos.focal;
    let camera = Tensor::<3>::from_floats(
        [[
            [focal, 0.0, (w - 1) as f32 / 2.0],
            [0.0, focal, (h - 1) as f32 / 2.0],
            [0.0, 0.0, 1.0],
        ]],
        device,
    );
    let costs = levels.iter().map(|level| {
        let depth = Tensor::<4>::full([1, 1, h, w], 1.0 / level, device);
        let [left, right] = sides.each_ref().map(|(photo, motion)| {
            let warp = |image, padding| {
                warp_frame_depth(
                    image,
                    depth.clone(),
                    motion.clone(),
                    camera.clone(),
                    padding,
                )
            };
            let rebuilt = warp(photo.clone(), PaddingMode::Border);
            let inside = warp(Tensor::ones([1, 1, h, w], device), PaddingMode::Zeros);
            let structure = (ssim_map(rebuilt.clone(), middle.clone(), 7, 1.5).neg() + 1.0) * 0.5;
            let color = (rebuilt - middle.clone()).abs();
            (structure * 0.6 + color * 0.4).mean_dim(1) + (inside.neg() + 1.0)
        });
        left.min_pair(right).clamp_max(WORST)
    });
    let costs = Tensor::cat(costs.collect(), 1).permute([0, 2, 3, 1]);
    let costs = costs.into_data_async().await.expect("read the costs");
    costs.try_to_vec().expect("f32 values")
}

/// Choose a depth for each pixel, as a fraction of steps between the levels.
///
/// Along each direction, the best cost of a pixel at a depth is its own, plus the best one of the
/// pixel before it at any depth, plus what it costs to change from that depth to this one.
fn agree(costs: &[f32], gray: &[f32], size: Size) -> Vec<f32> {
    let n = gray.len();
    let mut total = vec![0.0; costs.len()];
    for (dx, dy) in DIRECTIONS {
        let mut path = costs.to_vec();
        let forward = dy > 0 || (dy == 0 && dx > 0);
        for i in 0..n {
            let i = if forward { i } else { n - 1 - i };
            if let Some(j) = size.step(i, (-dx, -dy)) {
                let before: [f32; DEPTHS] = std::array::from_fn(|d| path[j * DEPTHS + d]);
                let best = before.iter().copied().fold(f32::INFINITY, f32::min);
                // Depth often jumps where the color changes.
                let jump = (JUMP / (1.0 + 10.0 * (gray[i] - gray[j]).abs())).max(1.5 * NEXT);
                for (d, value) in path[i * DEPTHS..][..DEPTHS].iter_mut().enumerate() {
                    let mut change = before[d].min(best + jump);
                    if d > 0 {
                        change = change.min(before[d - 1] + NEXT);
                    }
                    if d + 1 < DEPTHS {
                        change = change.min(before[d + 1] + NEXT);
                    }
                    *value += change - best;
                }
            }
        }
        total.iter_mut().zip(&path).for_each(|(t, p)| *t += p);
    }
    total
        .chunks(DEPTHS)
        .map(|total| {
            let best = (0..DEPTHS)
                .min_by(|a, b| total[*a].total_cmp(&total[*b]))
                .expect("some depths");
            if best == 0 || best + 1 == DEPTHS {
                return best as f32;
            }
            // The lowest point of the parabola through the best cost and the two next to it.
            let [before, after] = [best - 1, best + 1].map(|d| total[d] - total[best]);
            best as f32 + (before - after) / (before + after).max(1e-9) / 2.0
        })
        .collect()
}

/// Whether a side photo shows each pixel. If not, something nearer is in front of it there, or it
/// is outside.
fn seen(inverse_depth: &[f32], motion: &Motion, focal: f32, size: Size) -> Vec<bool> {
    let focal = focal as f64;
    let center = [size.w, size.h].map(|s| (s - 1) as f64 / 2.0);
    // The pixel of the side photo, and the inverse depth there.
    let landed: Vec<Option<(usize, f64)>> = inverse_depth
        .iter()
        .enumerate()
        .map(|(i, inverse)| {
            let depth = 1.0 / *inverse as f64;
            let x = ((i % size.w) as f64 - center[0]) / focal * depth;
            let y = ((i / size.w) as f64 - center[1]) / focal * depth;
            let [x, y, z] = [0, 1, 2].map(|k| {
                let r = motion.rotation[k];
                r[0] * x + r[1] * y + r[2] * depth + motion.translation[k]
            });
            let u = (x / z * focal + center[0]).round();
            let v = (y / z * focal + center[1]).round();
            let inside = z > 0.0 && u >= 0.0 && v >= 0.0 && u < size.w as f64 && v < size.h as f64;
            inside.then(|| (v as usize * size.w + u as usize, 1.0 / z))
        })
        .collect();
    let mut nearest = vec![0.0; inverse_depth.len()];
    for (pixel, inverse) in landed.iter().flatten() {
        nearest[*pixel] = inverse.max(nearest[*pixel]);
    }
    // A surface that is larger in the side photo has gaps there: close them.
    let closed: Vec<f64> = (0..nearest.len())
        .map(|i| {
            let at = |offset| size.step(i, offset).map_or(0.0, |j| nearest[j]);
            let across = at((-1, 0)).min(at((1, 0)));
            let down = at((0, -1)).min(at((0, 1)));
            nearest[i].max(across).max(down)
        })
        .collect();
    landed
        .iter()
        .map(|l| l.is_some_and(|(pixel, inverse)| inverse > 0.95 * closed[pixel]))
        .collect()
}

/// Mark surfaces of a few pixels as not known. Within a surface, neighbors differ by less than
/// `step`.
fn forget_small(known: &mut [bool], inverse_depth: &[f32], step: f32, size: Size) {
    let mut visited = vec![false; known.len()];
    for start in 0..known.len() {
        if visited[start] || !known[start] {
            continue;
        }
        visited[start] = true;
        let mut surface = vec![start];
        let mut next = 0;
        while let Some(&i) = surface.get(next) {
            next += 1;
            for j in DIRECTIONS[..4].iter().filter_map(|d| size.step(i, *d)) {
                let close = (inverse_depth[i] - inverse_depth[j]).abs() < step;
                if known[j] && !visited[j] && close {
                    visited[j] = true;
                    surface.push(j);
                }
            }
        }
        if surface.len() < SMALLEST {
            surface.into_iter().for_each(|i| known[i] = false);
        }
    }
}

/// Give each pixel that is not known the depth of the surfaces around it, one of the farthest.
fn fill(inverse_depth: &mut [f32], known: &[bool], rough: &[f32], size: Size) {
    for i in (0..known.len()).filter(|i| !known[*i]) {
        // Only known pixels are read here, and only the others are written.
        let mut around: Vec<f32> = DIRECTIONS
            .iter()
            .filter_map(|direction| {
                std::iter::successors(size.step(i, *direction), |j| size.step(*j, *direction))
                    .find(|j| known[*j])
            })
            .map(|j| inverse_depth[j])
            .collect();
        around.sort_by(f32::total_cmp);
        inverse_depth[i] = around.get(around.len() / 5).copied().unwrap_or(rough[i]);
    }
}
