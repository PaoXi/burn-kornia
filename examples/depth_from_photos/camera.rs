//! Finds out how the camera moved between three photos.
//!
//! 1. `register_images` lines up each side photo with the middle one, roughly.
//! 2. From there, small patches around corners of the middle photo are followed into the side
//!    photos, to a fraction of a pixel.
//! 3. The motions, and the depth of each corner, are chosen so that the corners land where they
//!    were found (bundle adjustment).
//!
//! Photos do not tell how large a scene is. Lengths are in units of a typical depth: the average
//! inverse depth of the corners is 1.

use burn::tensor::{Device, Tensor, TensorData};
use burn_kornia::{register_images_async, RegistrationModel};

pub type Vec3 = [f64; 3];
pub type Mat3 = [[f64; 3]; 3];

/// Pixels per cell of the grid of rough depths.
pub const CELL: usize = 8;
/// The best corner of each square of this size is followed.
const SPACING: usize = 7;
/// A patch reaches this many pixels to each side of its center.
const REACH: isize = 4;
/// Sizes at which a patch is followed, each half the previous one.
const SIZES: usize = 3;
/// A typical error of a followed corner, in pixels. Much larger ones hardly count.
const TYPICAL_ERROR: f64 = 0.3;
/// Fewer corners than this are not enough to trust the result.
const FEWEST: usize = 30;

/// Three photos of the same size, and the focal length of their camera in pixels.
#[derive(Clone)]
pub struct Photos {
    /// From the left, the middle and the right, `[3, height, width]` each.
    pub pixels: [Vec<f32>; 3],
    pub height: usize,
    pub width: usize,
    pub focal: f32,
}

/// Takes points from the middle camera's frame to another camera's frame.
#[derive(Clone, Copy, Debug)]
pub struct Motion {
    pub rotation: Mat3,
    pub translation: Vec3,
}

/// What the photos tell about the cameras.
pub struct Cameras {
    /// Of the left and the right photo.
    pub motions: [Motion; 2],
    /// Gain and bias that turn the brightness of the middle photo into that of the other two.
    pub brightness: [(f32, f32); 2],
    /// Rough inverse depth of the middle photo, for each cell of [`CELL`] pixels, row by row.
    pub inverse_depth: Vec<f32>,
}

impl Photos {
    /// A size with the shape of `width x height` and about as many pixels as the rendered
    /// scenes, in whole cells.
    #[allow(dead_code)] // Only for photos from files.
    pub fn fit(width: usize, height: usize) -> (usize, usize) {
        let scale = ((224 * 168) as f64 / (width * height) as f64).sqrt() / CELL as f64;
        let cells = |size: usize| ((size as f64 * scale).round() as usize).max(8);
        (cells(width) * CELL, cells(height) * CELL)
    }

    /// Focal length in pixels of the main camera of a typical phone, 28 mm on 35 mm film.
    #[allow(dead_code)]
    pub fn phone_focal(width: usize, height: usize) -> f32 {
        28.0 / 43.27 * (width as f32).hypot(height as f32)
    }
}

/// Find the cameras of the left and the right photo, relative to the middle one.
///
/// # Errors
/// Returns a message for the user if the photos have too little in common.
pub async fn find_cameras(photos: &Photos, device: &Device) -> Result<Cameras, String> {
    let (h, w) = (photos.height, photos.width);
    let focal = photos.focal as f64;
    let center = [(w - 1) as f64 / 2.0, (h - 1) as f64 / 2.0];
    let ray = |p: [f64; 2]| [(p[0] - center[0]) / focal, (p[1] - center[1]) / focal];
    let image = |i: usize| {
        let data = TensorData::new(photos.pixels[i].clone(), [1, 3, h, w]);
        Tensor::<4>::from_data(data, device)
    };

    let middle = pyramid(Gray::new(&photos.pixels[1], h, w, (1.0, 0.0)));
    let corners = corners(&middle[0]);
    let mut brightness = [(1.0, 0.0); 2];
    let mut first = [IDENTITY; 2];
    let mut found: [Vec<Option<[f64; 2]>>; 2] = [vec![], vec![]];
    for (side, photo) in [0, 2].into_iter().enumerate() {
        let (matrix, fit) =
            register_images_async(image(photo), image(1), RegistrationModel::Homography).await;
        let matrix = matrix.into_data_async().await.expect("read the matrix");
        let m = matrix.try_to_vec::<f32>().expect("f32 values");
        let m: Vec<f64> = m.into_iter().map(f64::from).collect();
        // Where a pixel of the middle photo is in this one, if the scene were flat.
        let guess = |p: [f64; 2]| {
            let x = (2.0 * p[0] + 1.0) / w as f64 - 1.0;
            let y = (2.0 * p[1] + 1.0) / h as f64 - 1.0;
            let [u, v, z] = [0, 3, 6].map(|r| m[r] * x + m[r + 1] * y + m[r + 2]);
            [
                ((u / z + 1.0) * w as f64 - 1.0) / 2.0,
                ((v / z + 1.0) * h as f64 - 1.0) / 2.0,
            ]
        };
        brightness[side] = (fit[0].gain, fit[0].bias);
        let gray = pyramid(Gray::new(&photos.pixels[photo], h, w, brightness[side]));
        found[side] = corners
            .iter()
            .map(|&p| follow_and_return(&middle, &gray, p, guess(p)).map(ray))
            .collect();
        if found[side].iter().flatten().count() < FEWEST {
            let name = ["first", "last"][side];
            return Err(format!(
                "The {name} photo has too little in common with the middle one."
            ));
        }
        // Start as if the camera had only turned.
        let [x, y] = ray(guess(center));
        let right = guess([center[0] + 20.0, center[1]]);
        let roll = (right[1] - guess(center)[1]).atan2(right[0] - guess(center)[0]);
        first[side] = product(&rotation([-y, x, 0.0]), &rotation([0.0, 0.0, roll]));
    }

    let seen = |i: usize| found[0][i].is_some() || found[1][i].is_some();
    let kept: Vec<usize> = (0..corners.len()).filter(|&i| seen(i)).collect();
    let rays: Vec<[f64; 2]> = kept.iter().map(|&i| ray(corners[i])).collect();
    let found = found.map(|f| kept.iter().map(|&i| f[i]).collect::<Vec<_>>());
    let (motions, inverse_depths) = solve_motions(&rays, &found, first, TYPICAL_ERROR / focal)?;

    // Each cell gets the median of the corners next to it.
    let mut inverse_depth = Vec::new();
    for y in 0..h.div_ceil(CELL) {
        for x in 0..w.div_ceil(CELL) {
            let middle = |i: usize| (i * CELL) as f64 + (CELL - 1) as f64 / 2.0;
            let [cx, cy] = ray([middle(x), middle(y)]);
            let mut near: Vec<(f64, f64)> = rays
                .iter()
                .zip(&inverse_depths)
                .map(|(r, &d)| ((r[0] - cx).hypot(r[1] - cy), d))
                .collect();
            near.select_nth_unstable_by(6, |a, b| a.0.total_cmp(&b.0));
            inverse_depth.push(median(near[..7].iter().map(|n| n.1).collect()) as f32);
        }
    }
    Ok(Cameras {
        motions,
        brightness,
        inverse_depth,
    })
}

// Following corners.

struct Gray {
    pixels: Vec<f32>,
    h: usize,
    w: usize,
}

impl Gray {
    /// Undoes the change in brightness.
    fn new(rgb: &[f32], h: usize, w: usize, (gain, bias): (f32, f32)) -> Self {
        let n = h * w;
        let gray = |i: usize| 0.299 * rgb[i] + 0.587 * rgb[n + i] + 0.114 * rgb[2 * n + i];
        let pixels = (0..n).map(|i| (gray(i) - bias) / gain).collect();
        Self { pixels, h, w }
    }

    /// The nearest pixel, for coordinates outside.
    fn pixel(&self, x: isize, y: isize) -> f32 {
        let x = x.clamp(0, self.w as isize - 1) as usize;
        let y = y.clamp(0, self.h as isize - 1) as usize;
        self.pixels[y * self.w + x]
    }

    fn sample(&self, x: f64, y: f64) -> f64 {
        let (ix, iy) = (x.floor(), y.floor());
        let (tx, ty) = (x - ix, y - iy);
        let at = |dx, dy| self.pixel(ix as isize + dx, iy as isize + dy) as f64;
        let row = |dy| at(0, dy) * (1.0 - tx) + at(1, dy) * tx;
        row(0) * (1.0 - ty) + row(1) * ty
    }

    fn map(&self, pixel: impl Fn(isize, isize) -> f32) -> Self {
        let (h, w) = (self.h, self.w);
        let pixels = (0..h * w)
            .map(|i| pixel((i % w) as isize, (i / w) as isize))
            .collect();
        Self { pixels, h, w }
    }

    fn blur(&self) -> Self {
        const WEIGHTS: [(isize, f32); 5] =
            [(-2, 0.0625), (-1, 0.25), (0, 0.375), (1, 0.25), (2, 0.0625)];
        let rows = self.map(|x, y| WEIGHTS.iter().map(|(d, k)| k * self.pixel(x + d, y)).sum());
        rows.map(|x, y| WEIGHTS.iter().map(|(d, k)| k * rows.pixel(x, y + d)).sum())
    }

    fn half(&self) -> Self {
        let blurred = self.blur();
        let (h, w) = (self.h / 2, self.w / 2);
        let average = |i: usize| {
            let (x, y) = (2 * (i % w) as isize, 2 * (i / w) as isize);
            let sum = blurred.pixel(x, y) + blurred.pixel(x + 1, y);
            (sum + blurred.pixel(x, y + 1) + blurred.pixel(x + 1, y + 1)) / 4.0
        };
        let pixels = (0..h * w).map(average).collect();
        Self { pixels, h, w }
    }
}

fn pyramid(photo: Gray) -> Vec<Gray> {
    let mut sizes = vec![photo];
    for _ in 1..SIZES {
        sizes.push(sizes[sizes.len() - 1].half());
    }
    sizes
}

/// The pixel of each square whose surroundings change most in every direction.
fn corners(photo: &Gray) -> Vec<[f64; 2]> {
    let photo = photo.blur();
    let (h, w) = (photo.h, photo.w);
    let slope = |x: isize, y: isize| {
        let dx = (photo.pixel(x + 1, y) - photo.pixel(x - 1, y)) as f64 / 2.0;
        let dy = (photo.pixel(x, y + 1) - photo.pixel(x, y - 1)) as f64 / 2.0;
        [dx * dx, dx * dy, dy * dy]
    };
    let slopes: Vec<[f64; 3]> = (0..h * w)
        .map(|i| slope((i % w) as isize, (i / w) as isize))
        .collect();
    // How much a patch changes in the direction in which it changes least.
    let strength = |x: usize, y: usize| {
        let mut sum = [0.0; 3];
        for row in y - 2..=y + 2 {
            for s in &slopes[row * w + x - 2..=row * w + x + 2] {
                sum = [0, 1, 2].map(|k| sum[k] + s[k]);
            }
        }
        let [xx, xy, yy] = sum;
        (xx + yy) / 2.0 - ((xx - yy) / 2.0).hypot(xy)
    };
    let margin = REACH as usize + 2;
    let mut best = Vec::new();
    for top in (margin..h - margin).step_by(SPACING) {
        for left in (margin..w - margin).step_by(SPACING) {
            let rows = top..(top + SPACING).min(h - margin);
            let strongest = rows
                .flat_map(|y| (left..(left + SPACING).min(w - margin)).map(move |x| (x, y)))
                .map(|(x, y)| (strength(x, y), [x as f64, y as f64]))
                .max_by(|a, b| a.0.total_cmp(&b.0));
            best.extend(strongest);
        }
    }
    let limit = best.iter().map(|b| b.0).fold(0.2, f64::max) * 1e-3;
    best.retain(|b| b.0 > limit);
    best.into_iter().map(|b| b.1).collect()
}

/// Follow a patch to the other photo and back. It must end up where it started.
fn follow_and_return(
    from: &[Gray],
    to: &[Gray],
    start: [f64; 2],
    guess: [f64; 2],
) -> Option<[f64; 2]> {
    let end = follow(from, to, start, guess)?;
    let back = [0, 1].map(|k| start[k] + end[k] - guess[k]);
    let back = follow(to, from, end, back)?;
    ((back[0] - start[0]).hypot(back[1] - start[1]) < 0.7).then_some(end)
}

/// Follow the patch around `start` to the other photo, from a guess of where it is there
/// (Lucas and Kanade). Patches are compared without their average brightness.
fn follow(from: &[Gray], to: &[Gray], start: [f64; 2], guess: [f64; 2]) -> Option<[f64; 2]> {
    const PIXELS: f64 = ((2 * REACH + 1) * (2 * REACH + 1)) as f64;
    let mut shift = [guess[0] - start[0], guess[1] - start[1]];
    let mut difference = f64::INFINITY;
    for level in (0..SIZES).rev() {
        let (from, to) = (&from[level], &to[level]);
        let scale = (1 << level) as f64;
        let [cx, cy] = start.map(|v| (v + 0.5) / scale - 0.5);
        let mut moved = shift.map(|v| v / scale);

        // Offset, brightness and its slope for each pixel of the patch.
        let mut patch = Vec::with_capacity(PIXELS as usize);
        for dy in -REACH..=REACH {
            for dx in -REACH..=REACH {
                let (dx, dy) = (dx as f64, dy as f64);
                let at = |x, y| from.sample(cx + dx + x, cy + dy + y);
                let slope_x = (at(1.0, 0.0) - at(-1.0, 0.0)) / 2.0;
                let slope_y = (at(0.0, 1.0) - at(0.0, -1.0)) / 2.0;
                patch.push(([dx, dy], [at(0.0, 0.0), slope_x, slope_y]));
            }
        }
        let average = [0, 1, 2].map(|k| patch.iter().map(|p| p.1[k]).sum::<f64>() / PIXELS);
        for p in &mut patch {
            p.1 = [0, 1, 2].map(|k| p.1[k] - average[k]);
        }
        let sum = |a: usize, b: usize| patch.iter().map(|p| p.1[a] * p.1[b]).sum::<f64>();
        let (contrast, xx, xy, yy) = (sum(0, 0), sum(1, 1), sum(1, 2), sum(2, 2));
        let determinant = xx * yy - xy * xy;
        if determinant < 1e-9 {
            // Nothing to see at this size.
            continue;
        }
        for _ in 0..15 {
            let sample = |d: &[f64; 2]| to.sample(cx + moved[0] + d[0], cy + moved[1] + d[1]);
            let there: Vec<f64> = patch.iter().map(|p| sample(&p.0)).collect();
            let average = there.iter().sum::<f64>() / PIXELS;
            let (mut squares, mut bx, mut by) = (0.0, 0.0, 0.0);
            for ((_, [here, slope_x, slope_y]), there) in patch.iter().zip(&there) {
                let d = there - average - here;
                squares += d * d;
                bx += d * slope_x;
                by += d * slope_y;
            }
            let step = [
                (yy * bx - xy * by) / determinant,
                (xx * by - xy * bx) / determinant,
            ];
            moved = [0, 1].map(|k| moved[k] - step[k].clamp(-2.0, 2.0));
            if level == 0 {
                difference = squares / contrast.max(1e-12);
            }
            if step[0].hypot(step[1]) < 0.01 {
                break;
            }
        }
        shift = moved.map(|v| v * scale);
    }
    let [x, y] = [0, 1].map(|k| start[k] + shift[k]);
    let inside = x > 2.0 && y > 2.0 && x < to[0].w as f64 - 3.0 && y < to[0].h as f64 - 3.0;
    (inside && difference < 0.5).then_some([x, y])
}

// Solving for the motions.

/// Where each corner was found in one photo, as the ray `(x, y, 1)` of that camera.
type Found = Vec<Option<[f64; 2]>>;

/// Both motions, scaled so that the average of the inverse depths, also returned, is 1.
fn solve_motions(
    rays: &[[f64; 2]],
    found: &[Found; 2],
    first: [Mat3; 2],
    typical: f64,
) -> Result<([Motion; 2], Vec<f64>), String> {
    // One photo at a time, from every direction in which the camera can have moved: from a wrong
    // one, the search can end at a scene that is turned inside out.
    let alone = [0, 1].map(|side| {
        let mut best: Option<Fit<1>> = None;
        for i in (0..27).filter(|i| *i != 13) {
            let direction = [i % 3 - 1, i / 3 % 3 - 1, i / 9 - 1].map(f64::from);
            let motion = Motion {
                rotation: first[side],
                translation: direction.map(|d| 0.1 * d / length(direction)),
            };
            let mut fit = Fit::new([motion], [&found[side]], rays, typical);
            fit.improve(60);
            if best.as_ref().is_none_or(|b| fit.cost < b.cost) {
                best = Some(fit);
            }
        }
        best.expect("26 directions")
    });

    // Each result has its own scale. Corners that are in both photos tell how they compare.
    let [left, right] = alone;
    let ratios: Vec<f64> = (0..rays.len())
        .filter(|&i| found[0][i].is_some() && found[1][i].is_some())
        .map(|i| right.inverse_depths[i] / left.inverse_depths[i])
        .collect();
    if ratios.len() < FEWEST / 2 {
        return Err("Too little of the middle photo is in both of the others.".into());
    }
    let ratio = median(ratios);
    let mut motions = [left.motions[0], right.motions[0]];
    motions[1].translation = motions[1].translation.map(|t| t * ratio);

    let mut fit = Fit::new(motions, [&found[0], &found[1]], rays, typical);
    fit.inverse_depths = left.inverse_depths;
    fit.cost = fit.measure(&fit.motions, &fit.inverse_depths);
    fit.improve(100);
    let average = fit.inverse_depths.iter().sum::<f64>() / rays.len() as f64;
    let motions = fit.motions.map(|m| Motion {
        translation: m.translation.map(|t| t * average),
        ..m
    });
    // How far something at a typical distance seems to move. Nothing can be learned from less.
    let pixel = typical / TYPICAL_ERROR;
    if motions.iter().any(|m| length(m.translation) < pixel) {
        return Err(
            "The camera moved too little. Step sideways between the photos, do not only turn."
                .into(),
        );
    }
    let inverse_depths = fit.inverse_depths.iter().map(|d| d / average).collect();
    Ok((motions, inverse_depths))
}

/// Motions of `N` cameras and the inverse depth of each corner, with how well they fit.
struct Fit<'a, const N: usize> {
    motions: [Motion; N],
    inverse_depths: Vec<f64>,
    cost: f64,
    found: [&'a Found; N],
    rays: &'a [[f64; 2]],
    typical: f64,
}

/// Keeps inverse depths near 1, just enough to settle the scale.
const PULL: f64 = 1e-3;

impl<'a, const N: usize> Fit<'a, N> {
    fn new(
        motions: [Motion; N],
        found: [&'a Found; N],
        rays: &'a [[f64; 2]],
        typical: f64,
    ) -> Self {
        let mut fit = Self {
            motions,
            inverse_depths: vec![1.0; rays.len()],
            cost: 0.0,
            found,
            rays,
            typical,
        };
        fit.cost = fit.measure(&fit.motions, &fit.inverse_depths);
        fit
    }

    /// The point on ray `i` in the frame of a camera, first only turned, then also moved. It is
    /// divided by the depth, which does not change where the camera sees it.
    fn point(&self, motion: &Motion, inverse_depth: f64, i: usize) -> (Vec3, Vec3) {
        let [x, y] = self.rays[i];
        let turned = motion.rotation.map(|r| r[0] * x + r[1] * y + r[2]);
        let moved = [0, 1, 2].map(|k| turned[k] + inverse_depth * motion.translation[k]);
        (turned, moved)
    }

    fn measure(&self, motions: &[Motion; N], inverse_depths: &[f64]) -> f64 {
        let mut cost = 0.0;
        for (motion, found) in motions.iter().zip(self.found) {
            for (i, target) in found.iter().enumerate() {
                let Some(target) = target else { continue };
                let (_, [x, y, z]) = self.point(motion, inverse_depths[i], i);
                cost += if z < 0.05 {
                    10.0
                } else {
                    let error = (x / z - target[0]).hypot(y / z - target[1]) / self.typical;
                    (1.0 + error * error).ln()
                };
            }
        }
        let pull = |d: &f64| PULL * (d - 1.0) * (d - 1.0);
        cost + inverse_depths.iter().map(pull).sum::<f64>()
    }

    /// Levenberg-Marquardt steps. Each inverse depth only depends on the motions, so it can be
    /// eliminated, which leaves six unknowns per camera.
    fn improve(&mut self, steps: usize) {
        let size = 6 * N;
        let mut damping = 1e-3;
        for _ in 0..steps {
            let mut system = vec![vec![0.0; size + 1]; size];
            let mut eliminated = Vec::with_capacity(self.rays.len());
            for i in 0..self.rays.len() {
                let depth = self.inverse_depths[i];
                let (mut curvature, mut slope) = (PULL, PULL * (depth - 1.0));
                let mut mixed = vec![0.0; size];
                for (camera, (motion, found)) in self.motions.iter().zip(self.found).enumerate() {
                    let Some(target) = found[i] else { continue };
                    let (p, [x, y, z]) = self.point(motion, depth, i);
                    if z < 0.05 {
                        continue;
                    }
                    let error = [x / z - target[0], y / z - target[1]];
                    let squares = error[0] * error[0] + error[1] * error[1];
                    let weight = 1.0 / (self.typical * self.typical + squares);
                    // How the point moves with each unknown: three turns, three shifts.
                    let moves = [
                        [0.0, -p[2], p[1]],
                        [p[2], 0.0, -p[0]],
                        [-p[1], p[0], 0.0],
                        [depth, 0.0, 0.0],
                        [0.0, depth, 0.0],
                        [0.0, 0.0, depth],
                    ];
                    let views = [[1.0 / z, 0.0, -x / (z * z)], [0.0, 1.0 / z, -y / (z * z)]];
                    for (view, error) in views.iter().zip(error) {
                        let by = moves.map(|m| dot(*view, m));
                        let by_depth = dot(*view, motion.translation);
                        for a in 0..6 {
                            let row = &mut system[6 * camera + a];
                            for b in 0..6 {
                                row[6 * camera + b] += weight * by[a] * by[b];
                            }
                            row[size] -= weight * by[a] * error;
                            mixed[6 * camera + a] += weight * by[a] * by_depth;
                        }
                        curvature += weight * by_depth * by_depth;
                        slope += weight * by_depth * error;
                    }
                }
                curvature *= 1.0 + damping;
                for a in 0..size {
                    for b in 0..size {
                        system[a][b] -= mixed[a] * mixed[b] / curvature;
                    }
                    system[a][size] += mixed[a] * slope / curvature;
                }
                eliminated.push((curvature, slope, mixed));
            }
            for (a, row) in system.iter_mut().enumerate().take(size) {
                row[a] = row[a] * (1.0 + damping) + 1e-6;
            }

            let Some(change) = solve(system) else {
                damping *= 10.0;
                continue;
            };
            let motions = std::array::from_fn(|camera| {
                let c = &change[6 * camera..6 * camera + 6];
                let Motion {
                    rotation: r,
                    translation: t,
                } = self.motions[camera];
                Motion {
                    rotation: product(&rotation([c[0], c[1], c[2]]), &r),
                    translation: [t[0] + c[3], t[1] + c[4], t[2] + c[5]],
                }
            });
            let inverse_depths: Vec<f64> = self
                .inverse_depths
                .iter()
                .zip(&eliminated)
                .map(|(d, (curvature, slope, mixed))| {
                    let mixed: f64 = mixed.iter().zip(&change).map(|(m, c)| m * c).sum();
                    (d - (slope + mixed) / curvature).clamp(0.01, 20.0)
                })
                .collect();
            let cost = self.measure(&motions, &inverse_depths);
            if cost < self.cost {
                let settled = self.cost - cost < 1e-6 * self.cost;
                (self.motions, self.inverse_depths, self.cost) = (motions, inverse_depths, cost);
                damping = (damping / 10.0).max(1e-9);
                if settled {
                    break;
                }
            } else {
                damping *= 10.0;
                if damping > 1e6 {
                    break;
                }
            }
        }
    }
}

// Small matrices.

pub const IDENTITY: Mat3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

fn dot(a: Vec3, b: Vec3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub fn length(a: Vec3) -> f64 {
    dot(a, a).sqrt()
}

pub fn product(a: &Mat3, b: &Mat3) -> Mat3 {
    a.map(|row| [0, 1, 2].map(|c| row[0] * b[0][c] + row[1] * b[1][c] + row[2] * b[2][c]))
}

/// Turn around the axis `w`, by its length in radians.
pub fn rotation(w: Vec3) -> Mat3 {
    let angle = length(w);
    let (a, b) = if angle < 1e-9 {
        (1.0, 0.5)
    } else {
        (angle.sin() / angle, (1.0 - angle.cos()) / (angle * angle))
    };
    let k = [[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]];
    let k2 = product(&k, &k);
    [0, 1, 2].map(|r| [0, 1, 2].map(|c| IDENTITY[r][c] + a * k[r][c] + b * k2[r][c]))
}

/// Solve linear equations, given with their right-hand side as the last column.
fn solve(mut m: Vec<Vec<f64>>) -> Option<Vec<f64>> {
    let n = m.len();
    for i in 0..n {
        let pivot = (i..n).max_by(|&a, &b| m[a][i].abs().total_cmp(&m[b][i].abs()))?;
        m.swap(i, pivot);
        if m[i][i].is_nan() || m[i][i].abs() < 1e-14 {
            return None;
        }
        for r in (0..n).filter(|r| *r != i) {
            let factor = m[r][i] / m[i][i];
            for c in i..=n {
                m[r][c] -= factor * m[i][c];
            }
        }
    }
    Some((0..n).map(|i| m[i][n] / m[i][i]).collect())
}

fn median(mut values: Vec<f64>) -> f64 {
    let middle = values.len() / 2;
    *values.select_nth_unstable_by(middle, f64::total_cmp).1
}
