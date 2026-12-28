//! Image registration: find the transform that lines up two images.

use crate::ops::grid::normalized_base_grid;
use crate::ops::{build_pyramid, warp_perspective};
use crate::types::WarpOptions;
use burn::tensor::ops::PadMode;
use burn::tensor::{Tensor, TensorData};

/// The coarsest level of the pyramids has at least this many pixels along its shorter side.
const COARSEST: usize = 16;
/// Most evaluations of one stage. Most stages need far fewer.
const MAX_EVALUATIONS: usize = 50;
/// A stage ends after this many steps in a row that made the match worse.
const MAX_REJECTED: usize = 4;
/// A stage ends when a step moves no corner by more than this many pixels.
const SMALLEST_STEP: f64 = 0.005;
/// Transforms that leave less than this share of the target covered are rejected.
const MIN_OVERLAP: f64 = 0.2;
/// A stage ends when a step makes the match better by less than this share.
const SMALLEST_GAIN: f64 = 1e-3;
/// A pixel has half of its weight when its error is this many times the typical one.
const CUTOFF: f32 = 1.5;
/// The search starts from a square of shifts: this many to each side of no shift.
const SHIFTS: i32 = 2;
/// Distance between them, where the image is 2 wide. The coarsest level covers about this much.
const SHIFT: f64 = 0.3;
/// Geometric parameters of the full model.
const GEOMETRY: usize = 8;
/// All unknowns: the geometry, the gain and the bias.
const UNKNOWNS: usize = GEOMETRY + 2;
/// Values read back per image: the equations, two kinds of error and the overlap.
const READ: usize = UNKNOWNS * UNKNOWNS + UNKNOWNS + 3;

type Matrix = [[f64; 3]; 3];
const IDENTITY: Matrix = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

/// Which motion [`register_images`] looks for. Fewer parameters are more reliable, so take the
/// simplest one that fits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RegistrationModel {
    /// Shift only: 2 parameters.
    Translation,
    /// Shift, rotation and one scale: 4 parameters. For scans, or a camera looking straight down.
    Similarity,
    /// Any affine transform: 6 parameters.
    Affine,
    /// Any perspective transform: 8 parameters (the default). For photos of something flat, or
    /// taken by turning the camera on the spot.
    #[default]
    Homography,
}

impl RegistrationModel {
    /// Each free parameter, as its effect on the entries of the matrix in row order. The last
    /// entry stays 1.
    fn directions(self) -> &'static [[f64; GEOMETRY]] {
        const SIMILARITY: [[f64; GEOMETRY]; 4] = [
            [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        ];
        const EACH: [[f64; GEOMETRY]; GEOMETRY] = {
            let mut m = [[0.0; GEOMETRY]; GEOMETRY];
            let mut i = 0;
            while i < GEOMETRY {
                m[i][i] = 1.0;
                i += 1;
            }
            m
        };
        match self {
            Self::Translation => &SIMILARITY[..2],
            Self::Similarity => &SIMILARITY,
            Self::Affine => &EACH[..6],
            Self::Homography => &EACH,
        }
    }
}

/// How well [`register_images`] lined up one pair of images.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RegistrationFit {
    /// Mean absolute difference that is left where the images overlap, after matching the
    /// brightness. In the units of the source image.
    pub error: f32,
    /// Share of the target that the aligned source covers, from 0 to 1.
    pub overlap: f32,
    /// Contrast of the source relative to the target: `source = gain * target + bias`.
    pub gain: f32,
    /// Brightness of the source relative to the target.
    pub bias: f32,
}

/// Find the transform that lines up `source` with `target`.
///
/// Warping the source with the result gives an image that lies on top of the target. The images are
/// compared directly, without detecting keypoints, at a small size first and then at larger ones.
/// Each step solves a least-squares problem (the inverse compositional method of Baker and
/// Matthews, 2004), so no learning rate is needed. A difference in brightness and contrast is
/// estimated along the way, and pixels that do not fit, such as something that moved, count less.
///
/// It needs images that already overlap for the most part. It can settle on a wrong transform when
/// the motion is large, or when there is little texture. Check [`RegistrationFit`], or look at the
/// result.
///
/// The matrix is in normalized coordinates and does not depend on the resolution. To save time and
/// memory, register small copies of large photos, and use the matrix on the originals.
///
/// The search runs outside autodiff: no gradients flow to the images. To train through the
/// alignment, use the matrix as the starting point of a learnable one. This function waits for the
/// device many times. In a browser, where waiting is not possible, use [`register_images_async`].
///
/// # Arguments
/// * `source` — `[N, C, H, W]` float tensor, the images to move.
/// * `target` — `[N, C, H, W]` float tensor, the images to line them up with. Each pair in the
///   batch gets its own transform.
/// * `model` — the kind of motion to look for.
///
/// # Returns
/// * `[N, 3, 3]` matrices from normalized target coordinates to normalized source coordinates,
///   for [`warp_perspective`] with `align_corners = false`. The bottom-right entry is 1.
/// * One [`RegistrationFit`] per pair.
///
/// # Panics
/// Panics if the shapes differ, if `N` or `C` is zero, or if `H` or `W` is smaller than 8.
///
/// # Example
/// ```
/// use burn::tensor::{Device, Tensor};
/// use burn_kornia::{register_images, warp_perspective, RegistrationModel, WarpOptions};
///
/// let device = Device::flex();
/// // A bright blob in the middle, and the same blob 3 pixels further right.
/// let blob = |cx: f32| {
///     let x = Tensor::arange(0..32, &device).float().reshape([1, 1, 1, 32]) - cx;
///     let y = Tensor::arange(0..32, &device).float().reshape([1, 1, 32, 1]) - 16.0;
///     (-(x.powi_scalar(2) + y.powi_scalar(2)) / 40.0).exp()
/// };
/// let (source, target): (Tensor<4>, Tensor<4>) = (blob(19.0), blob(16.0));
///
/// let (matrix, fits) =
///     register_images(source.clone(), target, RegistrationModel::Translation);
/// let aligned = warp_perspective(source, matrix.clone(), (32, 32), WarpOptions::default());
/// assert_eq!(aligned.dims(), [1, 1, 32, 32]);
/// assert!(fits[0].error < 0.01);
/// // 3 of 32 pixels, in units where the image is 2 wide.
/// let shift = matrix.slice([0..1, 0..1, 2..3]).into_scalar::<f32>();
/// assert!((shift - 3.0 * 2.0 / 32.0).abs() < 0.005);
/// ```
pub fn register_images(
    source: Tensor<4>,
    target: Tensor<4>,
    model: RegistrationModel,
) -> (Tensor<3>, Vec<RegistrationFit>) {
    let mut search = Search::new(source, target, model);
    while let Some(equations) = search.next() {
        search.update(equations.into_data());
    }
    search.finish()
}

/// Like [`register_images`], for programs that cannot block while they wait for the device, such as
/// WebAssembly in a browser.
///
/// # Panics
/// Panics like [`register_images`], or if reading from the device fails.
pub async fn register_images_async(
    source: Tensor<4>,
    target: Tensor<4>,
    model: RegistrationModel,
) -> (Tensor<3>, Vec<RegistrationFit>) {
    let mut search = Search::new(source, target, model);
    while let Some(equations) = search.next() {
        let data = equations.into_data_async().await;
        search.update(data.expect("register_images_async: read from the device"));
    }
    search.finish()
}

/// One size of the two images, with everything about the target that stays the same.
///
/// The pixels stay in `C * H` rows of `W`: GPUs take very long to add up one long row.
#[derive(Clone)]
struct Level {
    /// The source with a channel of ones, which shows where it covers the target.
    source: Tensor<4>,
    /// `[N, C * H, 1, W]` target.
    target: Tensor<4>,
    /// `[N, C * H, UNKNOWNS, W]` derivatives of the target by each unknown.
    jacobian: Tensor<4>,
    /// `[1, 1, H, W]`: 0 on the outermost pixels, which have no central difference.
    inside: Tensor<4>,
}

/// A transform with the brightness that goes with it, and how it did.
#[derive(Clone, Copy)]
struct Guess {
    /// From target to source, in coordinates with the same scale along both axes.
    matrix: Matrix,
    gain: f64,
    bias: f64,
}

/// The least-squares problem around a guess.
#[derive(Clone)]
struct Equations {
    normal: [[f64; UNKNOWNS]; UNKNOWNS],
    right: [f64; UNKNOWNS],
    error: f64,
    overlap: f64,
    /// Like `error`, but almost without the pixels that do not fit.
    typical: f64,
}

/// The search for one pair of images.
struct Pair {
    guess: Guess,
    best: Option<(Guess, Equations)>,
    damping: f64,
    rejected: usize,
    done: bool,
}

struct Search {
    /// From the largest to the smallest. Used up from the end.
    levels: Vec<Level>,
    /// Models still to be fitted on the last level, in reverse order.
    models: Vec<RegistrationModel>,
    model: RegistrationModel,
    evaluations: usize,
    pairs: Vec<Pair>,
    /// Number of starts per pair of images. They are next to each other in `pairs`.
    starts: usize,
    /// Half the width and height of the image, where the longer side is 2.
    half: [f64; 2],
}

impl Search {
    fn new(source: Tensor<4>, target: Tensor<4>, model: RegistrationModel) -> Self {
        let dims @ [n, c, h, w] = target.dims();
        assert!(
            source.dims() == dims && n > 0 && c > 0 && h >= 8 && w >= 8,
            "register_images: expected two images of the same shape [N, C, H >= 8, W >= 8], got {:?} and {dims:?}",
            source.dims()
        );
        let longer = h.max(w) as f64;
        let half = [w as f64 / longer, h as f64 / longer];
        let levels = (h.min(w) / COARSEST).max(1).ilog2() as usize + 1;
        let mut levels: Vec<Level> = build_pyramid(source.detach(), levels)
            .into_iter()
            .zip(build_pyramid(target.detach(), levels))
            .map(|(source, target)| Level::new(source, target, half))
            .collect();
        let mut starts = Vec::new();
        for y in -SHIFTS..=SHIFTS {
            for x in -SHIFTS..=SHIFTS {
                let mut matrix = IDENTITY;
                matrix[0][2] = x as f64 * SHIFT * half[0];
                matrix[1][2] = y as f64 * SHIFT * half[1];
                starts.push(Guess {
                    matrix,
                    gain: 1.0,
                    bias: 0.0,
                });
            }
        }
        // All starts are tried on the smallest images. Images with a single level go through it
        // once more afterwards, without the copies.
        let smallest = levels.pop().expect("at least one level");
        let only = levels.is_empty().then(|| smallest.clone());
        levels.extend(only);
        levels.push(smallest.repeat(starts.len()));
        // Get close with simple models first: they are less likely to go astray.
        let mut models = vec![model];
        for simpler in [
            RegistrationModel::Similarity,
            RegistrationModel::Translation,
        ] {
            if simpler.directions().len() < model.directions().len() {
                models.push(simpler);
            }
        }
        let first = models.pop().expect("at least one model");
        Self {
            levels,
            models,
            model: first,
            evaluations: 0,
            pairs: (0..n)
                .flat_map(|_| starts.iter().map(|&s| Pair::new(s)))
                .collect(),
            starts: starts.len(),
            half,
        }
    }

    /// The equations to read from the device next, or `None` at the end.
    fn next(&mut self) -> Option<Tensor<3>> {
        if self.evaluations == MAX_EVALUATIONS || self.pairs.iter().all(|p| p.done) {
            if let Some(model) = self.models.pop() {
                self.model = model;
            } else if self.levels.len() > 1 {
                self.levels.pop();
                self.keep_best_start();
            } else {
                return None;
            }
            self.evaluations = 0;
            for pair in &mut self.pairs {
                *pair = Pair::new(pair.best.as_ref().map_or(pair.guess, |b| b.0));
            }
        }
        self.evaluations += 1;
        let guesses: Vec<Guess> = self.pairs.iter().map(|p| p.guess).collect();
        let level = self.levels.last().expect("at least one level");
        Some(level.equations(&guesses, self.half))
    }

    /// Keep the most promising of the starts of each pair of images.
    fn keep_best_start(&mut self) {
        let mut left = std::mem::take(&mut self.pairs).into_iter().peekable();
        while left.peek().is_some() {
            let starts = left.by_ref().take(self.starts);
            let best = starts.min_by(|a, b| a.rank().total_cmp(&b.rank()));
            self.pairs.extend(best);
        }
        self.starts = 1;
    }

    fn update(&mut self, data: TensorData) {
        let values = data
            .convert::<f32>()
            .try_to_vec::<f32>()
            .expect("register_images: read f32 values");
        let [_, _, h, w] = self
            .levels
            .last()
            .expect("at least one level")
            .source
            .dims();
        for (pair, values) in self.pairs.iter_mut().zip(values.as_chunks::<READ>().0) {
            if !pair.done {
                let pixels = h.max(w) as f64 / 2.0;
                pair.update(Equations::new(values), self.model, self.half, pixels);
            }
        }
    }

    fn finish(self) -> (Tensor<3>, Vec<RegistrationFit>) {
        let device = self.levels[0].source.device();
        let mut matrices = Vec::with_capacity(9 * self.pairs.len());
        let mut fits = Vec::with_capacity(self.pairs.len());
        for pair in &self.pairs {
            let (guess, equations) = pair.best.as_ref().expect("evaluated at least once");
            matrices.extend(normalized(&guess.matrix, self.half));
            fits.push(RegistrationFit {
                error: equations.error as f32,
                overlap: equations.overlap as f32,
                gain: guess.gain as f32,
                bias: guess.bias as f32,
            });
        }
        let data = TensorData::new(matrices, [self.pairs.len(), 3, 3]);
        (Tensor::from_data(data, &device), fits)
    }
}

impl Level {
    fn new(source: Tensor<4>, target: Tensor<4>, half: [f64; 2]) -> Self {
        let [n, c, h, w] = target.dims();
        let device = target.device();
        let rows = |x: Tensor<4>| x.reshape([n, c * h, 1, w]);

        let grid = normalized_base_grid(1, (h, w), false, &device);
        let [u, v] = [0, 1].map(|i| {
            let axis = grid.clone().slice_dim(3, i..i + 1) * half[i] as f32;
            axis.reshape([1, 1, h, w])
        });
        // Central differences per unit of `u` and `v`. A pixel is `2 * half / size` wide.
        let gx = central(target.clone(), 3) * (w as f64 / (2.0 * half[0])) as f32;
        let gy = central(target.clone(), 2) * (h as f64 / (2.0 * half[1])) as f32;
        let radial = u.clone() * gx.clone() + v.clone() * gy.clone();
        let columns = vec![
            rows(u.clone() * gx.clone()),
            rows(v.clone() * gx.clone()),
            rows(gx),
            rows(u.clone() * gy.clone()),
            rows(v.clone() * gy.clone()),
            rows(gy),
            rows(-u * radial.clone()),
            rows(-v * radial),
            rows(target.clone()),
            Tensor::ones([n, c * h, 1, w], &device),
        ];
        let inside = Tensor::<4>::ones([1, 1, h - 2, w - 2], &device)
            .pad([(1, 1), (1, 1)], PadMode::Constant(0.0));
        Self {
            source: Tensor::cat(vec![source, Tensor::ones([n, 1, h, w], &device)], 1),
            target: rows(target),
            jacobian: Tensor::cat(columns, 2),
            inside,
        }
    }

    /// Repeat each pair of images.
    fn repeat(self, times: usize) -> Self {
        let each = |x: Tensor<4>| {
            let [n, c, h, w] = x.dims();
            let x: Tensor<5> = x.unsqueeze_dim(1);
            x.expand([n, times, c, h, w]).reshape([n * times, c, h, w])
        };
        Self {
            source: each(self.source),
            target: each(self.target),
            jacobian: each(self.jacobian),
            inside: self.inside,
        }
    }

    /// `[N, 1, READ]` values for [`Equations::new`].
    fn equations(&self, guesses: &[Guess], half: [f64; 2]) -> Tensor<3> {
        let [n, channels, h, w] = self.source.dims();
        let c = channels - 1;
        let device = self.source.device();
        let matrices: Vec<f32> = guesses
            .iter()
            .flat_map(|g| normalized(&g.matrix, half))
            .collect();
        let matrices = Tensor::from_data(TensorData::new(matrices, [n, 3, 3]), &device);
        let each = |value: fn(&Guess) -> f64| {
            let values: Vec<f32> = guesses.iter().map(|g| value(g) as f32).collect();
            Tensor::<4>::from_data(TensorData::new(values, [n, 1, 1, 1]), &device)
        };
        let gain = each(|g| g.gain);
        let bias = each(|g| g.bias);

        let warped = warp_perspective(
            self.source.clone(),
            matrices,
            (h, w),
            WarpOptions::default(),
        );
        // Use only pixels that do not mix with the padding.
        let covered = warped.clone().slice_dim(1, c..c + 1).greater_elem(0.999);
        let covered = covered.float() * self.inside.clone();
        let mask = covered.expand([n, c, h, w]).reshape([n, c * h, 1, w]);
        let warped = warped.slice_dim(1, 0..c).reshape([n, c * h, 1, w]);
        let residual = (warped - self.target.clone() * gain - bias) * mask.clone();

        // Cauchy weights: a pixel counts for less the further it is from the typical error. The
        // second estimate of that error already ignores most of the outliers.
        let total = |x: Tensor<4>| x.sum_dim(3).sum_dim(1);
        let size = residual.clone().abs();
        let count = total(mask.clone());
        let error = total(size.clone()) / count.clone().clamp_min(1.0);
        let weights = |typical: Tensor<4>| {
            let ratio = size.clone() / (typical * CUTOFF).clamp_min(1e-12);
            (ratio.clone() * ratio + 1.0).recip() * mask.clone()
        };
        let rough = weights(error.clone());
        let typical = total(rough.clone() * size.clone()) / total(rough).clamp_min(1.0);
        let weighted = self.jacobian.clone() * weights(typical.clone());

        let pixels = (c * h * w) as f32;
        let products = |x: Tensor<4>| weighted.clone().matmul(x.swap_dims(2, 3)).sum_dim(1);
        let normal = products(self.jacobian.clone()) / pixels;
        let right = products(residual) / pixels;
        let values = vec![
            normal.reshape([n, 1, UNKNOWNS * UNKNOWNS]),
            right.reshape([n, 1, UNKNOWNS]),
            error.reshape([n, 1, 1]),
            (count / pixels).reshape([n, 1, 1]),
            typical.reshape([n, 1, 1]),
        ];
        Tensor::cat(values, 2)
    }
}

impl Equations {
    fn new(values: &[f32; READ]) -> Self {
        let at = |i: usize| values[i] as f64;
        let rest = UNKNOWNS * UNKNOWNS;
        Self {
            normal: std::array::from_fn(|r| std::array::from_fn(|c| at(r * UNKNOWNS + c))),
            right: std::array::from_fn(|i| at(rest + i)),
            error: at(rest + UNKNOWNS),
            overlap: at(rest + UNKNOWNS + 1),
            typical: at(rest + UNKNOWNS + 2),
        }
    }

    /// The next guess after `guess`, or `None` if the image has too little texture to tell.
    fn step(
        &self,
        guess: &Guess,
        model: RegistrationModel,
        damping: f64,
    ) -> Option<(Guess, Matrix)> {
        // Keep only the directions of the model.
        let mut directions: Vec<[f64; UNKNOWNS]> = Vec::with_capacity(UNKNOWNS);
        for d in model.directions() {
            directions.push(std::array::from_fn(|i| d.get(i).copied().unwrap_or(0.0)));
        }
        let geometry = directions.len();
        for i in GEOMETRY..UNKNOWNS {
            directions.push(std::array::from_fn(|k| if k == i { 1.0 } else { 0.0 }));
        }
        let k = directions.len();
        let mut system = vec![vec![0.0; k + 1]; k];
        for (row, a) in system.iter_mut().zip(&directions) {
            let product: [f64; UNKNOWNS] =
                std::array::from_fn(|c| (0..UNKNOWNS).map(|r| a[r] * self.normal[r][c]).sum());
            for (value, b) in row.iter_mut().zip(&directions) {
                *value = product.iter().zip(b).map(|(x, y)| x * y).sum();
            }
            row[k] = a.iter().zip(&self.right).map(|(x, y)| x * y).sum();
        }
        for i in 0..geometry {
            system[i][i] *= 1.0 + damping;
        }
        let solution = solve(system)?;

        let gain = guess.gain + solution[k - 2];
        // A gain near zero would mean that the images have nothing in common.
        if gain < 0.05 * guess.gain {
            return None;
        }
        let mut entries = [0.0; GEOMETRY];
        for (d, x) in directions[..geometry].iter().zip(&solution) {
            for (entry, d) in entries.iter_mut().zip(d) {
                // The gain that the derivatives belong to is the one of the current guess.
                *entry += d * x / guess.gain;
            }
        }
        let [a, b, tx, c, d, ty, g, h] = entries;
        // This moves the target. Moving the source the other way round does the same.
        let moved = inverse([[1.0 + a, b, tx], [c, 1.0 + d, ty], [g, h, 1.0]])?;
        let next = Guess {
            matrix: scaled(product(&guess.matrix, &moved))?,
            gain,
            bias: guess.bias + solution[k - 1],
        };
        Some((next, moved))
    }
}

impl Pair {
    fn new(guess: Guess) -> Self {
        Self {
            guess,
            best: None,
            damping: 1e-3,
            rejected: 0,
            done: false,
        }
    }

    /// The error to compare different starts by; lower is better. A small overlap and a low gain
    /// make the plain error small without a real match.
    fn rank(&self) -> f64 {
        self.best.as_ref().map_or(f64::INFINITY, |(guess, best)| {
            best.typical / (guess.gain.sqrt() * best.overlap)
        })
    }

    /// Take or reject the current guess, and choose the next one.
    fn update(
        &mut self,
        equations: Equations,
        model: RegistrationModel,
        half: [f64; 2],
        pixels: f64,
    ) {
        let better = self.best.as_ref().is_none_or(|(_, best)| {
            equations.typical < best.typical && equations.overlap >= MIN_OVERLAP
        });
        let mut settled = false;
        if better {
            if let Some((_, best)) = &self.best {
                settled = equations.typical > best.typical * (1.0 - SMALLEST_GAIN);
            }
            self.best = Some((self.guess, equations));
            self.damping = (self.damping / 10.0).max(1e-7);
            self.rejected = 0;
        } else {
            self.damping *= 10.0;
            self.rejected += 1;
        }
        let (best, equations) = self.best.as_ref().expect("the first guess is always taken");
        let next = equations.step(best, model, self.damping);
        match next {
            Some((next, moved))
                if !settled
                    && self.rejected < MAX_REJECTED
                    && in_front(&next.matrix, half)
                    && largest_move(&moved, half) * pixels > SMALLEST_STEP =>
            {
                self.guess = next;
            }
            _ => self.done = true,
        }
    }
}

/// Central differences along an axis, per pixel. Zero on the first and last pixel.
fn central(x: Tensor<4>, dim: usize) -> Tensor<4> {
    let size = x.dims()[dim];
    let next = x.clone().slice_dim(dim, 2..size);
    let previous = x.slice_dim(dim, 0..size - 2);
    let mut pads = [(0, 0); 2];
    pads[dim - 2] = (1, 1);
    ((next - previous) * 0.5).pad(pads, PadMode::Constant(0.0))
}

fn corners([x, y]: [f64; 2]) -> [[f64; 2]; 4] {
    [[-x, -y], [x, -y], [x, y], [-x, y]]
}

/// Whether all of the image is on the near side of the horizon.
fn in_front(m: &Matrix, half: [f64; 2]) -> bool {
    corners(half)
        .iter()
        .all(|[x, y]| m[2][0] * x + m[2][1] * y + m[2][2] > 0.05)
}

/// The largest distance by which a corner moves.
fn largest_move(m: &Matrix, half: [f64; 2]) -> f64 {
    let moves = corners(half).map(|[x, y]| {
        let [px, py, pz] = m.map(|row| row[0] * x + row[1] * y + row[2]);
        (px / pz - x).hypot(py / pz - y)
    });
    moves.into_iter().fold(0.0, f64::max)
}

/// Change a matrix to coordinates from -1 to 1 along both axes.
fn normalized(m: &Matrix, [x, y]: [f64; 2]) -> impl Iterator<Item = f32> {
    let half = [x, y, 1.0];
    let m = *m;
    (0..9).map(move |i| (m[i / 3][i % 3] * half[i % 3] / half[i / 3]) as f32)
}

fn product(a: &Matrix, b: &Matrix) -> Matrix {
    a.map(|row| std::array::from_fn(|c| (0..3).map(|k| row[k] * b[k][c]).sum()))
}

/// Scale a matrix so that its last entry is 1.
fn scaled(m: Matrix) -> Option<Matrix> {
    let last = m[2][2];
    let m = m.map(|row| row.map(|v| v / last));
    m.iter().flatten().all(|v| v.is_finite()).then_some(m)
}

fn inverse(m: Matrix) -> Option<Matrix> {
    // Cyclic indices take care of the signs.
    let cofactor = |r: usize, c: usize| {
        let (i, j, k, l) = ((r + 1) % 3, (r + 2) % 3, (c + 1) % 3, (c + 2) % 3);
        m[i][k] * m[j][l] - m[i][l] * m[j][k]
    };
    // The scale does not matter for a homography.
    scaled(std::array::from_fn(|r| {
        std::array::from_fn(|c| cofactor(c, r))
    }))
}

/// Solve a symmetric positive definite system, given with its right-hand side as the last column.
fn solve(mut m: Vec<Vec<f64>>) -> Option<Vec<f64>> {
    let k = m.len();
    // Scale the unknowns to compare the pivots with each other.
    let scale: Vec<f64> = (0..k).map(|i| m[i][i].sqrt()).collect();
    if !scale.iter().all(|&s| s.is_finite() && s > 0.0) {
        return None;
    }
    for r in 0..k {
        for c in 0..k {
            m[r][c] /= scale[r] * scale[c];
        }
        m[r][k] /= scale[r];
    }
    for i in 0..k {
        if m[i][i].is_nan() || m[i][i] < 1e-7 {
            return None;
        }
        for r in i + 1..k {
            let factor = m[r][i] / m[i][i];
            for c in i..=k {
                m[r][c] -= factor * m[i][c];
            }
        }
    }
    let mut x = vec![0.0; k];
    for i in (0..k).rev() {
        let known: f64 = (i + 1..k).map(|c| m[i][c] * x[c]).sum();
        x[i] = (m[i][k] - known) / m[i][i];
    }
    Some(x.iter().zip(&scale).map(|(x, s)| x / s).collect())
}
