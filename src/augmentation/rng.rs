//! Deterministic seeded RNG (SplitMix64) for augmentations.
//!
//! The same seed and draw order always produce identical samples.

/// Deterministic SplitMix64 generator.
#[derive(Debug, Clone)]
pub(crate) struct Rng {
    state: u64,
}

impl Rng {
    /// Create a generator from a 64-bit seed.
    pub(crate) fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Next 64-bit output (SplitMix64).
    pub(crate) fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform `f32` in `[0, 1)` using the top 24 bits.
    pub(crate) fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u64 << 24) as f32)
    }

    /// Uniform `f32` in `[min, max]` when `max > min`, otherwise returns `min`.
    pub(crate) fn range(&mut self, min: f32, max: f32) -> f32 {
        if max > min {
            min + (max - min) * self.next_f32()
        } else {
            min
        }
    }

    /// Uniform index in `[0, n)`.
    pub(crate) fn below(&mut self, n: usize) -> usize {
        ((self.next_f64() * n as f64) as usize).min(n - 1)
    }

    /// Random order of `0..n` (Fisher-Yates).
    pub(crate) fn permutation(&mut self, n: usize) -> Vec<usize> {
        let mut order: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            order.swap(i, self.below(i + 1));
        }
        order
    }

    /// Sample from `Beta(alpha, alpha)`.
    pub(crate) fn symmetric_beta(&mut self, alpha: f32) -> f32 {
        // The ratio of two gamma samples, in logarithms because both can underflow to 0 when
        // `alpha` is small.
        let (a, b) = (self.ln_gamma_sample(alpha), self.ln_gamma_sample(alpha));
        (1.0 / (1.0 + (b - a).exp())) as f32
    }

    /// Uniform `f64` in `[0, 1)`.
    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Standard normal sample (Box-Muller).
    pub(crate) fn normal(&mut self) -> f64 {
        let radius = (-2.0 * (1.0 - self.next_f64()).ln()).sqrt();
        radius * (std::f64::consts::TAU * self.next_f64()).cos()
    }

    /// Logarithm of a sample from `Gamma(shape, 1)` (Marsaglia and Tsang, 2000).
    fn ln_gamma_sample(&mut self, shape: f32) -> f64 {
        // Sample `Gamma(shape + 1)`, where the method works for any `shape`, then correct.
        let d = shape as f64 + 1.0 - 1.0 / 3.0;
        let c = 1.0 / (9.0 * d).sqrt();
        loop {
            let x = self.normal();
            let v = (1.0 + c * x).powi(3);
            if v <= 0.0 {
                continue;
            }
            let u = 1.0 - self.next_f64();
            if u.ln() < 0.5 * x * x + d - d * v + d * v.ln() {
                return (d * v).ln() + (1.0 - self.next_f64()).ln() / shape as f64;
            }
        }
    }
}

/// Draw parameters for `n` images: one draw each, or a single repeated draw.
pub(crate) fn sample_batch<T: Clone>(
    n: usize,
    same_on_batch: bool,
    mut draw: impl FnMut() -> T,
) -> Vec<T> {
    if same_on_batch {
        vec![draw(); n]
    } else {
        (0..n).map(|_| draw()).collect()
    }
}
