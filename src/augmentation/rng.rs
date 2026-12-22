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
