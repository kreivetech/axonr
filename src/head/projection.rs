//! 65-D cross projection output head replacing full-vocabulary `d x V` LM heads.
//!
//! Implements Section 4.2 and the projection gradients of Section 4.4 of the `axonr`
//! mathematical specification:
//!
//! ```text
//! p_bit = W_bit * y_t + d_bit   in R^64
//! p_r   = w_r^T * y_t + d_r     in R
//! ```
//!
//! For `d = 80`, this entire output layer requires only `5,265` parameters (~10.5 KB in 16-bit).

use crate::backend::{ComputeBackend, CpuBackend};
use crate::config::BITMASK_BITS;
use crate::error::{AxonError, ErrorCode, Result};

/// Raw pre-clip 65-D coordinate prediction emitted by [`CrossHead::forward`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeadPrediction {
    /// Continuous 64-channel bitmask logits `p_bit` (binarized at `>= 0.0` during inference).
    pub bit_logits: [f32; BITMASK_BITS],
    /// Continuous fine intra-subcategory coordinate prediction `p_r`.
    pub r_pred: f32,
}

/// Gradient accumulator matching all trainable parameters of [`CrossHead`].
#[derive(Debug, Clone)]
pub struct HeadGrads {
    /// Gradient for `W_bit` (`64 x d`, row-major).
    pub d_w_bit: Vec<f32>,
    /// Gradient for `d_bit` (`64`).
    pub d_d_bit: [f32; BITMASK_BITS],
    /// Gradient for `w_r` (`d`).
    pub d_w_r: Vec<f32>,
    /// Gradient for `d_r` (scalar).
    pub d_d_r: f32,
}

impl HeadGrads {
    /// Allocates zero-initialized gradients for hidden dimension `dim`.
    pub fn zeros(dim: usize) -> Self {
        Self {
            d_w_bit: vec![0.0; BITMASK_BITS * dim],
            d_d_bit: [0.0; BITMASK_BITS],
            d_w_r: vec![0.0; dim],
            d_d_r: 0.0,
        }
    }

    /// Resets all accumulated gradients to zero without reallocating.
    pub fn zero_out(&mut self) {
        self.d_w_bit.fill(0.0);
        self.d_d_bit.fill(0.0);
        self.d_w_r.fill(0.0);
        self.d_d_r = 0.0;
    }
}

/// Compact 65-D linear cross projection mapping `y_t in R^d` to `(p_bit, p_r)`.
#[derive(Debug, Clone)]
pub struct CrossHead {
    dim: usize,
    /// `W_bit` stored row-major (`64 x dim`).
    pub w_bit: Vec<f32>,
    /// Bitmask bias vector `d_bit` (`64`).
    pub d_bit: [f32; BITMASK_BITS],
    /// Fine coordinate weight vector `w_r` (`dim`).
    pub w_r: Vec<f32>,
    /// Fine coordinate bias scalar `d_r`.
    pub d_r: f32,
}

impl CrossHead {
    /// Constructs a deterministically initialized 65-D `CrossHead` for hidden width `dim`.
    pub fn new(dim: usize, seed: u64) -> Result<Self> {
        if dim <= BITMASK_BITS {
            return Err(AxonError::new(ErrorCode::InvalidModelDimension));
        }

        let mut rng = SplitMix64::new(seed);
        let scale = 0.5 / (dim as f32).sqrt();
        let w_bit = (0..BITMASK_BITS * dim)
            .map(|_| rng.next_signed() * scale)
            .collect();
        let w_r = (0..dim).map(|_| rng.next_signed() * scale).collect();

        Ok(Self {
            dim,
            w_bit,
            d_bit: [0.0; BITMASK_BITS],
            w_r,
            d_r: 0.5,
        })
    }

    /// Returns expected input vector dimension `d`.
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Returns total number of scalar trainable parameters (`65 * d + 65`).
    pub const fn param_count(&self) -> usize {
        (BITMASK_BITS + 1) * self.dim + BITMASK_BITS + 1
    }

    /// Projects `y_t` (`d`) into the 65-D coordinate prediction `(p_bit, p_r)` on CPU.
    pub fn forward(&self, y: &[f32]) -> Result<HeadPrediction> {
        self.forward_with_backend(y, &CpuBackend::single_thread())
    }

    /// Projects `y_t` (`d`) into `(p_bit, p_r)` dispatching `W_bit * y_t` through `backend`.
    pub fn forward_with_backend(
        &self,
        y: &[f32],
        backend: &dyn ComputeBackend,
    ) -> Result<HeadPrediction> {
        if y.len() != self.dim {
            return Err(AxonError::new(ErrorCode::DimensionMismatch));
        }

        let mut bit_logits = [0.0f32; BITMASK_BITS];
        backend.matvec(&self.w_bit, BITMASK_BITS, self.dim, y, &mut bit_logits)?;
        for i in 0..BITMASK_BITS {
            bit_logits[i] += self.d_bit[i];
        }

        let mut r_pred = self.d_r;
        for j in 0..self.dim {
            r_pred += self.w_r[j] * y[j];
        }

        Ok(HeadPrediction { bit_logits, r_pred })
    }

    /// Accumulates gradients into `grads` and returns upstream input gradient `dy_t` (`d`) on CPU.
    pub fn backward(
        &self,
        y: &[f32],
        d_p_bit: &[f32; BITMASK_BITS],
        d_p_r: f32,
        grads: &mut HeadGrads,
    ) -> Result<Vec<f32>> {
        self.backward_with_backend(y, d_p_bit, d_p_r, grads, &CpuBackend::single_thread())
    }

    /// Accumulates gradients into `grads` and returns `dy_t` (`d`) dispatching matrix ops
    /// through `backend`.
    pub fn backward_with_backend(
        &self,
        y: &[f32],
        d_p_bit: &[f32; BITMASK_BITS],
        d_p_r: f32,
        grads: &mut HeadGrads,
        backend: &dyn ComputeBackend,
    ) -> Result<Vec<f32>> {
        if y.len() != self.dim || grads.d_w_r.len() != self.dim {
            return Err(AxonError::new(ErrorCode::DimensionMismatch));
        }

        for i in 0..BITMASK_BITS {
            grads.d_d_bit[i] += d_p_bit[i];
        }

        backend.accumulate_outer(&mut grads.d_w_bit, d_p_bit, y)?;
        let mut dy = vec![0.0f32; self.dim];
        backend.matvec_transpose(&self.w_bit, BITMASK_BITS, self.dim, d_p_bit, &mut dy)?;

        grads.d_d_r += d_p_r;
        if d_p_r != 0.0 {
            for j in 0..self.dim {
                grads.d_w_r[j] += d_p_r * y[j];
                dy[j] += self.w_r[j] * d_p_r;
            }
        }

        Ok(dy)
    }
}

struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_signed(&mut self) -> f32 {
        let bits = (self.next_u64() >> 40) as u32;
        let unit = (bits as f32) / ((1u32 << 24) as f32);
        unit * 2.0 - 1.0
    }
}
