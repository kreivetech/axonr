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

type HiddenActivations = (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>);

/// Cached intermediate activations for a batched [`CrossHead`] forward/backward pass.
#[derive(Debug, Clone)]
pub(crate) struct BatchHeadCache {
    pre1: Vec<f32>,
    h1: Vec<f32>,
    pre2: Vec<f32>,
    h2: Vec<f32>,
}

/// Raw pre-clip 66-D coordinate prediction emitted by [`CrossHead::forward`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeadPrediction {
    /// Continuous 64-channel bitmask logits `p_bit` (binarized at `>= 0.0` during inference).
    pub bit_logits: [f32; BITMASK_BITS],
    /// Continuous fine intra-subcategory coordinate prediction `p_r`.
    pub r_pred: f32,
    /// Structural single leading-space logit `p_space` (`>= 0.0` emits a leading space).
    pub space_logit: f32,
}

/// Gradient accumulator matching all trainable parameters of [`CrossHead`].
#[derive(Debug, Clone)]
pub struct HeadGrads {
    /// Gradient for 1st residual mixing matrix `W_mix` (`d x d`, row-major).
    pub d_w_mix: Vec<f32>,
    /// Gradient for 1st residual mixing bias `b_mix` (`d`).
    pub d_b_mix: Vec<f32>,
    /// Gradient for 2nd residual mixing matrix `W_mix2` (`d x d`, row-major).
    pub d_w_mix2: Vec<f32>,
    /// Gradient for 2nd residual mixing bias `b_mix2` (`d`).
    pub d_b_mix2: Vec<f32>,
    /// Gradient for `W_bit` (`64 x d`, row-major).
    pub d_w_bit: Vec<f32>,
    /// Gradient for `d_bit` (`64`).
    pub d_d_bit: [f32; BITMASK_BITS],
    /// Gradient for `w_r` (`d`).
    pub d_w_r: Vec<f32>,
    /// Gradient for `d_r` (scalar).
    pub d_d_r: f32,
    /// Gradient for `w_space` (`d`).
    pub d_w_space: Vec<f32>,
    /// Gradient for `d_space` (scalar).
    pub d_d_space: f32,
}

impl HeadGrads {
    /// Allocates zero-initialized gradients for hidden dimension `dim`.
    pub fn zeros(dim: usize) -> Self {
        Self {
            d_w_mix: vec![0.0; dim * dim],
            d_b_mix: vec![0.0; dim],
            d_w_mix2: vec![0.0; dim * dim],
            d_b_mix2: vec![0.0; dim],
            d_w_bit: vec![0.0; BITMASK_BITS * dim],
            d_d_bit: [0.0; BITMASK_BITS],
            d_w_r: vec![0.0; dim],
            d_d_r: 0.0,
            d_w_space: vec![0.0; dim],
            d_d_space: 0.0,
        }
    }

    /// Resets all accumulated gradients to zero without reallocating.
    pub fn zero_out(&mut self) {
        self.d_w_mix.fill(0.0);
        self.d_b_mix.fill(0.0);
        self.d_w_mix2.fill(0.0);
        self.d_b_mix2.fill(0.0);
        self.d_w_bit.fill(0.0);
        self.d_d_bit.fill(0.0);
        self.d_w_r.fill(0.0);
        self.d_d_r = 0.0;
        self.d_w_space.fill(0.0);
        self.d_d_space = 0.0;
    }
}

/// Compact 3-layer non-linear 66-D cross projection (`h1 = y + softsign(W_mix y + b_mix)`,
/// `h2 = h1 + softsign(W_mix2 h1 + b_mix2)`) mapping `y_t in R^d` to `(p_bit, p_r, p_space)`.
#[derive(Debug, Clone)]
pub struct CrossHead {
    dim: usize,
    /// 1st residual mixing matrix `W_mix` stored row-major (`dim x dim`).
    pub w_mix: Vec<f32>,
    /// 1st residual mixing bias `b_mix` (`dim`).
    pub b_mix: Vec<f32>,
    /// 2nd residual mixing matrix `W_mix2` stored row-major (`dim x dim`).
    pub w_mix2: Vec<f32>,
    /// 2nd residual mixing bias `b_mix2` (`dim`).
    pub b_mix2: Vec<f32>,
    /// `W_bit` stored row-major (`64 x dim`).
    pub w_bit: Vec<f32>,
    /// Bitmask bias vector `d_bit` (`64`).
    pub d_bit: [f32; BITMASK_BITS],
    /// Fine coordinate weight vector `w_r` (`dim`).
    pub w_r: Vec<f32>,
    /// Fine coordinate bias scalar `d_r`.
    pub d_r: f32,
    /// Structural leading-space weight vector `w_space` (`dim`).
    pub w_space: Vec<f32>,
    /// Structural leading-space bias scalar `d_space`.
    pub d_space: f32,
}

impl CrossHead {
    /// Constructs a deterministically initialized 2-layer 66-D `CrossHead` for hidden width `dim`.
    pub fn new(dim: usize, seed: u64) -> Result<Self> {
        if dim <= BITMASK_BITS {
            return Err(AxonError::new(ErrorCode::InvalidModelDimension));
        }

        let mut rng = SplitMix64::new(seed);
        let scale = 0.5 / (dim as f32).sqrt();
        let mix_scale = 0.25 / (dim as f32).sqrt();
        let w_mix = (0..dim * dim)
            .map(|_| rng.next_signed() * mix_scale)
            .collect();
        let w_mix2 = (0..dim * dim)
            .map(|_| rng.next_signed() * mix_scale)
            .collect();
        let w_bit = (0..BITMASK_BITS * dim)
            .map(|_| rng.next_signed() * scale)
            .collect();
        let w_r = (0..dim).map(|_| rng.next_signed() * scale).collect();
        let w_space = (0..dim).map(|_| rng.next_signed() * scale).collect();

        Ok(Self {
            dim,
            w_mix,
            b_mix: vec![0.0; dim],
            w_mix2,
            b_mix2: vec![0.0; dim],
            w_bit,
            d_bit: [0.0; BITMASK_BITS],
            w_r,
            d_r: 0.5,
            w_space,
            d_space: 0.0,
        })
    }

    /// Returns expected input vector dimension `d`.
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Returns total number of scalar trainable parameters.
    pub const fn param_count(&self) -> usize {
        2 * (self.dim * self.dim + self.dim) + (BITMASK_BITS + 2) * self.dim + BITMASK_BITS + 2
    }

    #[inline]
    fn compute_hidden(
        &self,
        y: &[f32],
        backend: &dyn ComputeBackend,
    ) -> Result<HiddenActivations> {
        let mut pre1 = vec![0.0f32; self.dim];
        backend.matvec(&self.w_mix, self.dim, self.dim, y, &mut pre1)?;
        let mut h1 = vec![0.0f32; self.dim];
        for j in 0..self.dim {
            let p = pre1[j] + self.b_mix[j];
            pre1[j] = p;
            h1[j] = y[j] + p / (1.0 + p.abs());
        }

        let mut pre2 = vec![0.0f32; self.dim];
        backend.matvec(&self.w_mix2, self.dim, self.dim, &h1, &mut pre2)?;
        let mut h2 = vec![0.0f32; self.dim];
        for j in 0..self.dim {
            let p = pre2[j] + self.b_mix2[j];
            pre2[j] = p;
            h2[j] = h1[j] + p / (1.0 + p.abs());
        }

        Ok((pre1, h1, pre2, h2))
    }

    /// Projects `y_t` (`d`) into the 66-D prediction `(p_bit, p_r, p_space)` on CPU.
    pub fn forward(&self, y: &[f32]) -> Result<HeadPrediction> {
        self.forward_with_backend(y, &CpuBackend::single_thread())
    }

    /// Projects `y_t` (`d`) into `(p_bit, p_r, p_space)` dispatching matrix ops through `backend`.
    pub fn forward_with_backend(
        &self,
        y: &[f32],
        backend: &dyn ComputeBackend,
    ) -> Result<HeadPrediction> {
        if y.len() != self.dim {
            return Err(AxonError::new(ErrorCode::DimensionMismatch));
        }

        let (_, _, _, h) = self.compute_hidden(y, backend)?;
        let mut bit_logits = [0.0f32; BITMASK_BITS];
        backend.matvec(&self.w_bit, BITMASK_BITS, self.dim, &h, &mut bit_logits)?;
        for (logit, &bias) in bit_logits.iter_mut().zip(self.d_bit.iter()).take(BITMASK_BITS) {
            *logit += bias;
        }

        let mut r_pred = self.d_r;
        let mut space_logit = self.d_space;
        for (j, &hj) in h.iter().enumerate().take(self.dim) {
            r_pred += self.w_r[j] * hj;
            space_logit += self.w_space[j] * hj;
        }

        Ok(HeadPrediction {
            bit_logits,
            r_pred,
            space_logit,
        })
    }

    /// Accumulates gradients into `grads` (with `d_p_space = 0.0`) and returns upstream
    /// input gradient `dy_t` (`d`) on CPU.
    pub fn backward(
        &self,
        y: &[f32],
        d_p_bit: &[f32; BITMASK_BITS],
        d_p_r: f32,
        grads: &mut HeadGrads,
    ) -> Result<Vec<f32>> {
        self.backward_with_space_and_backend(
            y,
            d_p_bit,
            d_p_r,
            0.0,
            grads,
            &CpuBackend::single_thread(),
        )
    }

    /// Accumulates gradients into `grads` (with `d_p_space = 0.0`) dispatching through `backend`.
    pub fn backward_with_backend(
        &self,
        y: &[f32],
        d_p_bit: &[f32; BITMASK_BITS],
        d_p_r: f32,
        grads: &mut HeadGrads,
        backend: &dyn ComputeBackend,
    ) -> Result<Vec<f32>> {
        self.backward_with_space_and_backend(y, d_p_bit, d_p_r, 0.0, grads, backend)
    }

    /// Accumulates all 66-D head gradients `(d_p_bit, d_p_r, d_p_space)` into `grads`
    /// and returns `dy_t` (`d`) dispatching matrix ops through `backend`.
    pub fn backward_with_space_and_backend(
        &self,
        y: &[f32],
        d_p_bit: &[f32; BITMASK_BITS],
        d_p_r: f32,
        d_p_space: f32,
        grads: &mut HeadGrads,
        backend: &dyn ComputeBackend,
    ) -> Result<Vec<f32>> {
        if y.len() != self.dim
            || grads.d_w_r.len() != self.dim
            || grads.d_w_space.len() != self.dim
            || grads.d_w_mix.len() != self.dim * self.dim
            || grads.d_b_mix.len() != self.dim
            || grads.d_w_mix2.len() != self.dim * self.dim
            || grads.d_b_mix2.len() != self.dim
        {
            return Err(AxonError::new(ErrorCode::DimensionMismatch));
        }

        let (pre1, h1, pre2, h2) = self.compute_hidden(y, backend)?;

        for (d_bit, &g_bit) in grads.d_d_bit.iter_mut().zip(d_p_bit.iter()).take(BITMASK_BITS) {
            *d_bit += g_bit;
        }

        backend.accumulate_outer(&mut grads.d_w_bit, d_p_bit, &h2)?;
        let mut dh2 = vec![0.0f32; self.dim];
        backend.matvec_transpose(&self.w_bit, BITMASK_BITS, self.dim, d_p_bit, &mut dh2)?;

        grads.d_d_r += d_p_r;
        if d_p_r != 0.0 {
            for j in 0..self.dim {
                grads.d_w_r[j] += d_p_r * h2[j];
                dh2[j] += self.w_r[j] * d_p_r;
            }
        }

        grads.d_d_space += d_p_space;
        if d_p_space != 0.0 {
            for j in 0..self.dim {
                grads.d_w_space[j] += d_p_space * h2[j];
                dh2[j] += self.w_space[j] * d_p_space;
            }
        }

        let mut d_pre2 = vec![0.0f32; self.dim];
        for j in 0..self.dim {
            let denom = 1.0 + pre2[j].abs();
            let dp = dh2[j] / (denom * denom);
            d_pre2[j] = dp;
            grads.d_b_mix2[j] += dp;
        }
        backend.accumulate_outer(&mut grads.d_w_mix2, &d_pre2, &h1)?;
        let mut dh1 = vec![0.0f32; self.dim];
        backend.matvec_transpose(&self.w_mix2, self.dim, self.dim, &d_pre2, &mut dh1)?;
        for j in 0..self.dim {
            dh1[j] += dh2[j];
        }

        let mut d_pre1 = vec![0.0f32; self.dim];
        for j in 0..self.dim {
            let denom = 1.0 + pre1[j].abs();
            let dp = dh1[j] / (denom * denom);
            d_pre1[j] = dp;
            grads.d_b_mix[j] += dp;
        }
        backend.accumulate_outer(&mut grads.d_w_mix, &d_pre1, y)?;
        let mut dy_mix = vec![0.0f32; self.dim];
        backend.matvec_transpose(&self.w_mix, self.dim, self.dim, &d_pre1, &mut dy_mix)?;
        for j in 0..self.dim {
            dh1[j] += dy_mix[j];
        }

        Ok(dh1)
    }

    pub(crate) fn forward_batch_with_cache(
        &self,
        ys_flat: &[f32],
        count: usize,
        backend: &dyn ComputeBackend,
    ) -> Result<(Vec<HeadPrediction>, BatchHeadCache)> {
        if ys_flat.len() != count.saturating_mul(self.dim) {
            return Err(AxonError::new(ErrorCode::DimensionMismatch));
        }
        if count == 0 {
            return Ok((
                Vec::new(),
                BatchHeadCache {
                    pre1: Vec::new(),
                    h1: Vec::new(),
                    pre2: Vec::new(),
                    h2: Vec::new(),
                },
            ));
        }

        let total_elems = count * self.dim;
        let mut pre1 = vec![0.0f32; total_elems];
        backend.batch_matvec(&self.w_mix, self.dim, self.dim, ys_flat, count, &mut pre1)?;
        let mut h1 = vec![0.0f32; total_elems];
        for n in 0..count {
            let base = n * self.dim;
            for j in 0..self.dim {
                let p = pre1[base + j] + self.b_mix[j];
                pre1[base + j] = p;
                h1[base + j] = ys_flat[base + j] + p / (1.0 + p.abs());
            }
        }

        let mut pre2 = vec![0.0f32; total_elems];
        backend.batch_matvec(&self.w_mix2, self.dim, self.dim, &h1, count, &mut pre2)?;
        let mut h2 = vec![0.0f32; total_elems];
        for n in 0..count {
            let base = n * self.dim;
            for j in 0..self.dim {
                let p = pre2[base + j] + self.b_mix2[j];
                pre2[base + j] = p;
                h2[base + j] = h1[base + j] + p / (1.0 + p.abs());
            }
        }

        let mut bit_logits_flat = vec![0.0f32; count * BITMASK_BITS];
        backend.batch_matvec(
            &self.w_bit,
            BITMASK_BITS,
            self.dim,
            &h2,
            count,
            &mut bit_logits_flat,
        )?;

        let mut preds = Vec::with_capacity(count);
        for n in 0..count {
            let mut bit_logits = [0.0f32; BITMASK_BITS];
            let b_base = n * BITMASK_BITS;
            for j in 0..BITMASK_BITS {
                bit_logits[j] = bit_logits_flat[b_base + j] + self.d_bit[j];
            }
            let h_base = n * self.dim;
            let mut r_pred = self.d_r;
            let mut space_logit = self.d_space;
            for j in 0..self.dim {
                let hj = h2[h_base + j];
                r_pred += self.w_r[j] * hj;
                space_logit += self.w_space[j] * hj;
            }
            preds.push(HeadPrediction {
                bit_logits,
                r_pred,
                space_logit,
            });
        }

        Ok((preds, BatchHeadCache { pre1, h1, pre2, h2 }))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn backward_batch_with_cache(
        &self,
        ys_flat: &[f32],
        cache: &BatchHeadCache,
        d_p_bit_flat: &[f32],
        d_p_r: &[f32],
        d_p_space: &[f32],
        grads: &mut HeadGrads,
        backend: &dyn ComputeBackend,
    ) -> Result<Vec<f32>> {
        let count = d_p_r.len();
        let total_elems = count.saturating_mul(self.dim);
        if ys_flat.len() != total_elems
            || cache.pre1.len() != total_elems
            || cache.h1.len() != total_elems
            || cache.pre2.len() != total_elems
            || cache.h2.len() != total_elems
            || d_p_bit_flat.len() != count.saturating_mul(BITMASK_BITS)
            || d_p_space.len() != count
            || grads.d_w_r.len() != self.dim
            || grads.d_w_space.len() != self.dim
            || grads.d_w_mix.len() != self.dim * self.dim
            || grads.d_b_mix.len() != self.dim
            || grads.d_w_mix2.len() != self.dim * self.dim
            || grads.d_b_mix2.len() != self.dim
        {
            return Err(AxonError::new(ErrorCode::DimensionMismatch));
        }
        if count == 0 {
            return Ok(Vec::new());
        }

        for n in 0..count {
            let b_base = n * BITMASK_BITS;
            for j in 0..BITMASK_BITS {
                grads.d_d_bit[j] += d_p_bit_flat[b_base + j];
            }
        }

        backend.batch_accumulate_outer_deferred(
            &mut grads.d_w_bit,
            d_p_bit_flat,
            &cache.h2,
            BITMASK_BITS,
            self.dim,
            count,
        )?;
        let mut dh2 = vec![0.0f32; total_elems];
        backend.batch_matvec_transpose(
            &self.w_bit,
            BITMASK_BITS,
            self.dim,
            d_p_bit_flat,
            count,
            &mut dh2,
        )?;

        for n in 0..count {
            let dr = d_p_r[n];
            let ds = d_p_space[n];
            grads.d_d_r += dr;
            grads.d_d_space += ds;
            if dr != 0.0 || ds != 0.0 {
                let base = n * self.dim;
                for j in 0..self.dim {
                    let hj = cache.h2[base + j];
                    if dr != 0.0 {
                        grads.d_w_r[j] += dr * hj;
                        dh2[base + j] += self.w_r[j] * dr;
                    }
                    if ds != 0.0 {
                        grads.d_w_space[j] += ds * hj;
                        dh2[base + j] += self.w_space[j] * ds;
                    }
                }
            }
        }

        let mut d_pre2 = vec![0.0f32; total_elems];
        for n in 0..count {
            let base = n * self.dim;
            for j in 0..self.dim {
                let denom = 1.0 + cache.pre2[base + j].abs();
                let dp = dh2[base + j] / (denom * denom);
                d_pre2[base + j] = dp;
                grads.d_b_mix2[j] += dp;
            }
        }
        backend.batch_accumulate_outer_deferred(
            &mut grads.d_w_mix2,
            &d_pre2,
            &cache.h1,
            self.dim,
            self.dim,
            count,
        )?;
        let mut dh1 = vec![0.0f32; total_elems];
        backend.batch_matvec_transpose(
            &self.w_mix2,
            self.dim,
            self.dim,
            &d_pre2,
            count,
            &mut dh1,
        )?;
        for i in 0..total_elems {
            dh1[i] += dh2[i];
        }

        let mut d_pre1 = vec![0.0f32; total_elems];
        for n in 0..count {
            let base = n * self.dim;
            for j in 0..self.dim {
                let denom = 1.0 + cache.pre1[base + j].abs();
                let dp = dh1[base + j] / (denom * denom);
                d_pre1[base + j] = dp;
                grads.d_b_mix[j] += dp;
            }
        }
        backend.batch_accumulate_outer_deferred(
            &mut grads.d_w_mix,
            &d_pre1,
            ys_flat,
            self.dim,
            self.dim,
            count,
        )?;
        let mut dy_mix = vec![0.0f32; total_elems];
        backend.batch_matvec_transpose(
            &self.w_mix,
            self.dim,
            self.dim,
            &d_pre1,
            count,
            &mut dy_mix,
        )?;
        for i in 0..total_elems {
            dh1[i] += dy_mix[i];
        }

        backend.flush_grad(&mut grads.d_w_bit)?;
        backend.flush_grad(&mut grads.d_w_mix2)?;
        backend.flush_grad(&mut grads.d_w_mix)?;

        Ok(dh1)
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
