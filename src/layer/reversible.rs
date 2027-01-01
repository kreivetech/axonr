//! Low-rank Softsign reversible neural block (`F` and `G`) with exact inversion
//! and local gradient accumulation.
//!
//! Implements Section 3.4 of the `axonr` mathematical specification:
//!
//! ```text
//! phi(u) = u / (1 + |u|)     in (-1, 1),    phi'(u) = 1 / (1 + |u|)^2 > 0
//! z_t = F(x^(2), ctx_t) = phi(w_x * x^(2) + w_ctx * ctx_t + U_1 (V_1 (x^(2) + ctx_t)))
//! y^(1) = x^(1) + z_t
//! y^(2) = x^(2) + G(y^(1))
//! ```
//!
//! Reversing a layer reconstructs `x = [x^(1) || x^(2)]` directly from `y` and `Q_8(ctx_t)`
//! with `O(1)` activation memory across depth `L`.

use crate::backend::{ComputeBackend, CpuBackend};
use crate::error::{AxonError, ErrorCode, Result};
use crate::layer::context::read_context_with_content;
use crate::layer::state::{LayerState, StepTrace};
use crate::tensor::{dequantize_slice_i16, quantize_slice_i16};
use crate::tokenizer::SenseCoord;

/// Smooth, exponential-free Softsign activation `phi(u) = u / (1 + |u|)` in `(-1, 1)`.
#[inline]
pub fn softsign(u: f32) -> f32 {
    u / (1.0 + u.abs())
}

/// Strictly positive derivative `phi'(u) = 1 / (1 + |u|)^2 > 0` (prevents dead neurons).
#[inline]
pub fn softsign_deriv(u: f32) -> f32 {
    let denom = 1.0 + u.abs();
    1.0 / (denom * denom)
}

/// Gradient accumulator matching all trainable parameters of a [`ReversibleLayer`].
#[derive(Debug, Clone)]
pub struct LayerGrads {
    /// Gradient for `V_1` (`rank x half_dim`).
    pub d_v1: Vec<f32>,
    /// Gradient for `U_1` (`half_dim x rank`).
    pub d_u1: Vec<f32>,
    /// Gradient for `V_2` (`rank x half_dim`).
    pub d_v2: Vec<f32>,
    /// Gradient for `U_2` (`half_dim x rank`).
    pub d_u2: Vec<f32>,
    /// Gradient for `w_x` (`half_dim`).
    pub d_wx: Vec<f32>,
    /// Gradient for `w_ctx` (`half_dim`).
    pub d_wctx: Vec<f32>,
    /// Gradient for `w_g` (`half_dim`).
    pub d_wg: Vec<f32>,
    /// Gradient for category retention vector `rho_c` (`half_dim`).
    pub d_rho_c: Vec<f32>,
    /// Gradient for global retention vector `rho_g` (`half_dim`).
    pub d_rho_g: Vec<f32>,
}

impl LayerGrads {
    /// Allocates zero-initialized gradient buffers for a layer with `(half_dim, rank)`.
    pub fn zeros(half_dim: usize, rank: usize) -> Self {
        let mat = half_dim * rank;
        Self {
            d_v1: vec![0.0; mat],
            d_u1: vec![0.0; mat],
            d_v2: vec![0.0; mat],
            d_u2: vec![0.0; mat],
            d_wx: vec![0.0; half_dim],
            d_wctx: vec![0.0; half_dim],
            d_wg: vec![0.0; half_dim],
            d_rho_c: vec![0.0; half_dim],
            d_rho_g: vec![0.0; half_dim],
        }
    }

    /// Resets all accumulated gradients to zero without reallocating.
    pub fn zero_out(&mut self) {
        self.d_v1.fill(0.0);
        self.d_u1.fill(0.0);
        self.d_v2.fill(0.0);
        self.d_u2.fill(0.0);
        self.d_wx.fill(0.0);
        self.d_wctx.fill(0.0);
        self.d_wg.fill(0.0);
        self.d_rho_c.fill(0.0);
        self.d_rho_g.fill(0.0);
    }

    /// Accumulates `scale * other` in place into this gradient buffer.
    pub fn add_scaled(&mut self, other: &Self, scale: f32) -> Result<()> {
        if self.d_v1.len() != other.d_v1.len() || self.d_wx.len() != other.d_wx.len() {
            return Err(AxonError::new(ErrorCode::DimensionMismatch));
        }
        add_scaled_slice(&mut self.d_v1, &other.d_v1, scale);
        add_scaled_slice(&mut self.d_u1, &other.d_u1, scale);
        add_scaled_slice(&mut self.d_v2, &other.d_v2, scale);
        add_scaled_slice(&mut self.d_u2, &other.d_u2, scale);
        add_scaled_slice(&mut self.d_wx, &other.d_wx, scale);
        add_scaled_slice(&mut self.d_wctx, &other.d_wctx, scale);
        add_scaled_slice(&mut self.d_wg, &other.d_wg, scale);
        add_scaled_slice(&mut self.d_rho_c, &other.d_rho_c, scale);
        add_scaled_slice(&mut self.d_rho_g, &other.d_rho_g, scale);
        Ok(())
    }
}

#[inline]
fn add_scaled_slice(dst: &mut [f32], src: &[f32], scale: f32) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += s * scale;
    }
}

/// A single reversible low-rank Softsign sparse-categorical memory layer.
#[derive(Debug, Clone)]
pub struct ReversibleLayer {
    half_dim: usize,
    rank: usize,
    /// `V_1` stored row-major (`rank x half_dim`).
    pub v1: Vec<f32>,
    /// `U_1` stored row-major (`half_dim x rank`).
    pub u1: Vec<f32>,
    /// `V_2` stored row-major (`rank x half_dim`).
    pub v2: Vec<f32>,
    /// `U_2` stored row-major (`half_dim x rank`).
    pub u2: Vec<f32>,
    /// Direct residual weight `w_x` (`half_dim`).
    pub w_x: Vec<f32>,
    /// Context gating weight `w_ctx` (`half_dim`).
    pub w_ctx: Vec<f32>,
    /// Second-block direct weight `w_g` (`half_dim`).
    pub w_g: Vec<f32>,
    /// Category memory retention factor `rho_c` in `(0, 1)` (`half_dim`).
    pub rho_c: Vec<f32>,
    /// Global memory retention factor `rho_g` in `(0, 1)` (`half_dim`).
    pub rho_g: Vec<f32>,
}

impl ReversibleLayer {
    /// Constructs a deterministically initialized `ReversibleLayer` from `seed`.
    pub fn new(half_dim: usize, rank: usize, seed: u64) -> Result<Self> {
        if half_dim == 0 || rank == 0 || rank > half_dim {
            return Err(AxonError::new(ErrorCode::InvalidRank));
        }

        let mut rng = SplitMix64::new(seed);
        let scale_v = 0.5 / (half_dim as f32).sqrt();
        let scale_u = 0.5 / (rank as f32).sqrt();
        let mat_len = half_dim * rank;

        let v1 = (0..mat_len).map(|_| rng.next_signed() * scale_v).collect();
        let u1 = (0..mat_len).map(|_| rng.next_signed() * scale_u).collect();
        let v2 = (0..mat_len).map(|_| rng.next_signed() * scale_v).collect();
        let u2 = (0..mat_len).map(|_| rng.next_signed() * scale_u).collect();

        Ok(Self {
            half_dim,
            rank,
            v1,
            u1,
            v2,
            u2,
            w_x: vec![0.25; half_dim],
            w_ctx: vec![0.25; half_dim],
            w_g: vec![0.25; half_dim],
            rho_c: multi_scale_retention(half_dim, 0.70, 0.9999),
            rho_g: multi_scale_retention(half_dim, 0.65, 0.9995),
        })
    }

    /// Returns half dimension `d_h`.
    pub const fn half_dim(&self) -> usize {
        self.half_dim
    }

    /// Returns full layer input/output dimension `d = 2 * d_h`.
    pub const fn model_dim(&self) -> usize {
        self.half_dim * 2
    }

    /// Returns low-rank bottleneck dimension `r`.
    pub const fn rank(&self) -> usize {
        self.rank
    }

    /// Returns total number of trainable scalar parameters (`4 * d_h * r + 5 * d_h`).
    pub const fn param_count(&self) -> usize {
        4 * self.half_dim * self.rank + 5 * self.half_dim
    }

    /// Evaluates block `F(x2, ctx)` on the single-thread CPU backend, returning `(z_t, pre_act, hidden)`.
    pub fn eval_f(&self, x2: &[f32], ctx: &[f32]) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        self.eval_f_with_backend(x2, ctx, &CpuBackend::single_thread())
    }

    /// Evaluates block `F(x2, ctx)` dispatching matrix products through `backend`.
    pub fn eval_f_with_backend(
        &self,
        x2: &[f32],
        ctx: &[f32],
        backend: &dyn ComputeBackend,
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        if x2.len() != self.half_dim || ctx.len() != self.half_dim {
            return Err(AxonError::new(ErrorCode::DimensionMismatch));
        }

        let mut sum_in = vec![0.0f32; self.half_dim];
        for j in 0..self.half_dim {
            sum_in[j] = x2[j] + ctx[j];
        }

        let mut hidden = vec![0.0f32; self.rank];
        backend.matvec(&self.v1, self.rank, self.half_dim, &sum_in, &mut hidden)?;
        let mut proj = vec![0.0f32; self.half_dim];
        backend.matvec(&self.u1, self.half_dim, self.rank, &hidden, &mut proj)?;

        let mut pre_act = vec![0.0f32; self.half_dim];
        let mut z_t = vec![0.0f32; self.half_dim];
        for j in 0..self.half_dim {
            let p = self.w_x[j] * x2[j] + self.w_ctx[j] * ctx[j] + proj[j];
            pre_act[j] = p;
            z_t[j] = softsign(p);
        }

        Ok((z_t, pre_act, hidden))
    }

    /// Evaluates block `G(y1)` on the single-thread CPU backend, returning `(g_out, pre_act, hidden)`.
    pub fn eval_g(&self, y1: &[f32]) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        self.eval_g_with_backend(y1, &CpuBackend::single_thread())
    }

    /// Evaluates block `G(y1)` dispatching matrix products through `backend`.
    pub fn eval_g_with_backend(
        &self,
        y1: &[f32],
        backend: &dyn ComputeBackend,
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        if y1.len() != self.half_dim {
            return Err(AxonError::new(ErrorCode::DimensionMismatch));
        }

        let mut hidden = vec![0.0f32; self.rank];
        backend.matvec(&self.v2, self.rank, self.half_dim, y1, &mut hidden)?;
        let mut proj = vec![0.0f32; self.half_dim];
        backend.matvec(&self.u2, self.half_dim, self.rank, &hidden, &mut proj)?;

        let mut pre_act = vec![0.0f32; self.half_dim];
        let mut g_out = vec![0.0f32; self.half_dim];
        for j in 0..self.half_dim {
            let p = self.w_g[j] * y1[j] + proj[j];
            pre_act[j] = p;
            g_out[j] = softsign(p);
        }

        Ok((g_out, pre_act, hidden))
    }

    /// Executes one reversible forward token step on the default CPU backend.
    pub fn forward_token(
        &self,
        x: &[f32],
        sense: &SenseCoord,
        state: &mut LayerState,
        lambda: f32,
    ) -> Result<(Vec<f32>, StepTrace)> {
        self.forward_token_with_backend(x, sense, state, lambda, &CpuBackend::single_thread())
    }

    /// Executes one reversible forward token step dispatching projections through `backend`.
    ///
    /// Evaluates `F` on the dequantized `Q_8(ctx_t)` so [`Self::reverse_token_with_backend`]
    /// recovers `x_t` with full floating-point precision from `ctx_i8` alone.
    pub fn forward_token_with_backend(
        &self,
        x: &[f32],
        sense: &SenseCoord,
        state: &mut LayerState,
        lambda: f32,
        backend: &dyn ComputeBackend,
    ) -> Result<(Vec<f32>, StepTrace)> {
        let (y1, trace) = self.forward_f_step(x, sense, state, lambda, backend)?;
        let (g_out, _, _) = self.eval_g_with_backend(&y1, backend)?;

        let d = self.model_dim();
        let (_, x2) = x.split_at(self.half_dim);
        let mut y = Vec::with_capacity(d);
        y.extend_from_slice(&y1);
        for j in 0..self.half_dim {
            y.push(x2[j] + g_out[j]);
        }
        Ok((y, trace))
    }

    pub(crate) fn forward_f_step(
        &self,
        x: &[f32],
        sense: &SenseCoord,
        state: &mut LayerState,
        lambda: f32,
        backend: &dyn ComputeBackend,
    ) -> Result<(Vec<f32>, StepTrace)> {
        let d = self.model_dim();
        if x.len() != d || state.half_dim() != self.half_dim {
            return Err(AxonError::new(ErrorCode::DimensionMismatch));
        }

        let (x1, x2) = x.split_at(self.half_dim);
        let mut ctx_raw = vec![0.0f32; self.half_dim];
        let (z_ctx, active_weights) =
            read_context_with_content(state, sense, x2, lambda, &mut ctx_raw)?;

        let mut ctx_i16 = vec![0i16; self.half_dim];
        quantize_slice_i16(&ctx_raw, &mut ctx_i16)?;
        let mut ctx_hat = vec![0.0f32; self.half_dim];
        dequantize_slice_i16(&ctx_i16, &mut ctx_hat)?;

        let (z_t, _, _) = self.eval_f_with_backend(x2, &ctx_hat, backend)?;
        let mut y1 = vec![0.0f32; self.half_dim];
        for j in 0..self.half_dim {
            y1[j] = x1[j] + z_t[j];
        }

        let (slot_update, prev_g_i16, prev_slot_i16) =
            state.update(sense, &z_t, &self.rho_c, &self.rho_g)?;

        Ok((
            y1,
            StepTrace {
                ctx_i16,
                z_ctx,
                active_weights,
                slot_update,
                prev_g_i16,
                prev_slot_i16,
            },
        ))
    }

    /// Reconstructs input `x_t = [x^(1) || x^(2)]` and `z_t` from output `y_t` and `ctx_i16`
    /// on the default CPU backend.
    pub fn reverse_token(&self, y: &[f32], ctx_i16: &[i16]) -> Result<(Vec<f32>, Vec<f32>)> {
        self.reverse_token_with_backend(y, ctx_i16, &CpuBackend::single_thread())
    }

    /// Reconstructs input `x_t = [x^(1) || x^(2)]` and `z_t` dispatching through `backend`.
    pub fn reverse_token_with_backend(
        &self,
        y: &[f32],
        ctx_i16: &[i16],
        backend: &dyn ComputeBackend,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let d = self.model_dim();
        if y.len() != d || ctx_i16.len() != self.half_dim {
            return Err(AxonError::new(ErrorCode::DimensionMismatch));
        }

        let (y1, y2) = y.split_at(self.half_dim);
        let (g_out, _, _) = self.eval_g_with_backend(y1, backend)?;

        let mut x = vec![0.0f32; d];
        for j in 0..self.half_dim {
            x[self.half_dim + j] = y2[j] - g_out[j];
        }

        let mut ctx_hat = vec![0.0f32; self.half_dim];
        dequantize_slice_i16(ctx_i16, &mut ctx_hat)?;

        let (z_t, _, _) = self.eval_f_with_backend(&x[self.half_dim..], &ctx_hat, backend)?;
        for j in 0..self.half_dim {
            x[j] = y1[j] - z_t[j];
        }

        Ok((x, z_t))
    }

    /// Accumulates gradients for block `G` on the default CPU backend.
    pub fn backward_g(
        &self,
        y1: &[f32],
        dg_out: &[f32],
        grads: &mut LayerGrads,
    ) -> Result<Vec<f32>> {
        self.backward_g_with_backend(y1, dg_out, grads, &CpuBackend::single_thread())
    }

    /// Accumulates gradients for block `G` (`d_wg`, `d_u2`, `d_v2`) dispatching matrix
    /// operations through `backend` and returns `(dG / dy1)^T * dg_out`.
    pub fn backward_g_with_backend(
        &self,
        y1: &[f32],
        dg_out: &[f32],
        grads: &mut LayerGrads,
        backend: &dyn ComputeBackend,
    ) -> Result<Vec<f32>> {
        if y1.len() != self.half_dim || dg_out.len() != self.half_dim {
            return Err(AxonError::new(ErrorCode::DimensionMismatch));
        }

        let (_, pre_act, hidden) = self.eval_g_with_backend(y1, backend)?;
        let mut d_pre = vec![0.0f32; self.half_dim];
        for j in 0..self.half_dim {
            d_pre[j] = dg_out[j] * softsign_deriv(pre_act[j]);
            grads.d_wg[j] += d_pre[j] * y1[j];
        }

        backend.accumulate_outer(&mut grads.d_u2, &d_pre, &hidden)?;
        let mut d_hidden = vec![0.0f32; self.rank];
        backend.matvec_transpose(&self.u2, self.half_dim, self.rank, &d_pre, &mut d_hidden)?;
        backend.accumulate_outer(&mut grads.d_v2, &d_hidden, y1)?;
        let mut d_y1_proj = vec![0.0f32; self.half_dim];
        backend.matvec_transpose(&self.v2, self.rank, self.half_dim, &d_hidden, &mut d_y1_proj)?;

        let mut d_y1 = vec![0.0f32; self.half_dim];
        for j in 0..self.half_dim {
            d_y1[j] = d_pre[j] * self.w_g[j] + d_y1_proj[j];
        }

        Ok(d_y1)
    }

    /// Accumulates gradients for block `F` on the default CPU backend.
    pub fn backward_f(
        &self,
        x2: &[f32],
        ctx: &[f32],
        df_out: &[f32],
        grads: &mut LayerGrads,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        self.backward_f_with_backend(x2, ctx, df_out, grads, &CpuBackend::single_thread())
    }

    /// Accumulates gradients for block `F` (`d_wx`, `d_wctx`, `d_u1`, `d_v1`) dispatching
    /// matrix operations through `backend` and returns `(d_x2_from_f, d_ctx)`.
    pub fn backward_f_with_backend(
        &self,
        x2: &[f32],
        ctx: &[f32],
        df_out: &[f32],
        grads: &mut LayerGrads,
        backend: &dyn ComputeBackend,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        if x2.len() != self.half_dim || ctx.len() != self.half_dim || df_out.len() != self.half_dim
        {
            return Err(AxonError::new(ErrorCode::DimensionMismatch));
        }

        let (_, pre_act, hidden) = self.eval_f_with_backend(x2, ctx, backend)?;
        self.backward_f_with_cache_step(
            x2,
            ctx,
            df_out,
            &pre_act,
            &hidden,
            grads,
            backend,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn backward_f_with_cache_step(
        &self,
        x2: &[f32],
        ctx: &[f32],
        df_out: &[f32],
        pre_act: &[f32],
        hidden: &[f32],
        grads: &mut LayerGrads,
        backend: &dyn ComputeBackend,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        if x2.len() != self.half_dim
            || ctx.len() != self.half_dim
            || df_out.len() != self.half_dim
            || pre_act.len() != self.half_dim
            || hidden.len() != self.rank
        {
            return Err(AxonError::new(ErrorCode::DimensionMismatch));
        }

        let mut d_pre = vec![0.0f32; self.half_dim];
        let mut sum_in = vec![0.0f32; self.half_dim];
        for j in 0..self.half_dim {
            d_pre[j] = df_out[j] * softsign_deriv(pre_act[j]);
            grads.d_wx[j] += d_pre[j] * x2[j];
            grads.d_wctx[j] += d_pre[j] * ctx[j];
            sum_in[j] = x2[j] + ctx[j];
        }

        backend.accumulate_outer(&mut grads.d_u1, &d_pre, hidden)?;
        let mut d_hidden = vec![0.0f32; self.rank];
        backend.matvec_transpose(&self.u1, self.half_dim, self.rank, &d_pre, &mut d_hidden)?;
        backend.accumulate_outer(&mut grads.d_v1, &d_hidden, &sum_in)?;
        let mut d_sum = vec![0.0f32; self.half_dim];
        backend.matvec_transpose(&self.v1, self.rank, self.half_dim, &d_hidden, &mut d_sum)?;

        let mut d_x2 = vec![0.0f32; self.half_dim];
        let mut d_ctx = vec![0.0f32; self.half_dim];
        for j in 0..self.half_dim {
            d_x2[j] = d_pre[j] * self.w_x[j] + d_sum[j];
            d_ctx[j] = d_pre[j] * self.w_ctx[j] + d_sum[j];
        }

        Ok((d_x2, d_ctx))
    }

    pub(crate) fn eval_g_batch_with_backend(
        &self,
        y1_flat: &[f32],
        count: usize,
        backend: &dyn ComputeBackend,
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let total = count.saturating_mul(self.half_dim);
        if y1_flat.len() != total {
            return Err(AxonError::new(ErrorCode::DimensionMismatch));
        }
        if count == 0 {
            return Ok((Vec::new(), Vec::new(), Vec::new()));
        }

        let mut hidden = vec![0.0f32; count * self.rank];
        backend.batch_matvec(&self.v2, self.rank, self.half_dim, y1_flat, count, &mut hidden)?;
        let mut proj = vec![0.0f32; total];
        backend.batch_matvec(&self.u2, self.half_dim, self.rank, &hidden, count, &mut proj)?;

        let mut pre_act = vec![0.0f32; total];
        let mut g_out = vec![0.0f32; total];
        for n in 0..count {
            let base = n * self.half_dim;
            for j in 0..self.half_dim {
                let p = self.w_g[j] * y1_flat[base + j] + proj[base + j];
                pre_act[base + j] = p;
                g_out[base + j] = softsign(p);
            }
        }

        Ok((g_out, pre_act, hidden))
    }

    pub(crate) fn eval_f_batch_with_backend(
        &self,
        x2_flat: &[f32],
        ctx_flat: &[f32],
        count: usize,
        backend: &dyn ComputeBackend,
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let total = count.saturating_mul(self.half_dim);
        if x2_flat.len() != total || ctx_flat.len() != total {
            return Err(AxonError::new(ErrorCode::DimensionMismatch));
        }
        if count == 0 {
            return Ok((Vec::new(), Vec::new(), Vec::new()));
        }

        let mut sum_in = vec![0.0f32; total];
        for i in 0..total {
            sum_in[i] = x2_flat[i] + ctx_flat[i];
        }

        let mut hidden = vec![0.0f32; count * self.rank];
        backend.batch_matvec(&self.v1, self.rank, self.half_dim, &sum_in, count, &mut hidden)?;
        let mut proj = vec![0.0f32; total];
        backend.batch_matvec(&self.u1, self.half_dim, self.rank, &hidden, count, &mut proj)?;

        let mut pre_act = vec![0.0f32; total];
        let mut z_t = vec![0.0f32; total];
        for n in 0..count {
            let base = n * self.half_dim;
            for j in 0..self.half_dim {
                let p = self.w_x[j] * x2_flat[base + j]
                    + self.w_ctx[j] * ctx_flat[base + j]
                    + proj[base + j];
                pre_act[base + j] = p;
                z_t[base + j] = softsign(p);
            }
        }

        Ok((z_t, pre_act, hidden))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn backward_g_batch_with_cache(
        &self,
        y1_flat: &[f32],
        dg_out_flat: &[f32],
        pre_act: &[f32],
        hidden: &[f32],
        count: usize,
        grads: &mut LayerGrads,
        backend: &dyn ComputeBackend,
    ) -> Result<Vec<f32>> {
        let total = count.saturating_mul(self.half_dim);
        if y1_flat.len() != total
            || dg_out_flat.len() != total
            || pre_act.len() != total
            || hidden.len() != count.saturating_mul(self.rank)
        {
            return Err(AxonError::new(ErrorCode::DimensionMismatch));
        }
        if count == 0 {
            return Ok(Vec::new());
        }

        let mut d_pre = vec![0.0f32; total];
        for n in 0..count {
            let base = n * self.half_dim;
            for j in 0..self.half_dim {
                let dp = dg_out_flat[base + j] * softsign_deriv(pre_act[base + j]);
                d_pre[base + j] = dp;
                grads.d_wg[j] += dp * y1_flat[base + j];
            }
        }

        backend.batch_accumulate_outer_deferred(
            &mut grads.d_u2,
            &d_pre,
            hidden,
            self.half_dim,
            self.rank,
            count,
        )?;
        let mut d_hidden = vec![0.0f32; count * self.rank];
        backend.batch_matvec_transpose(&self.u2, self.half_dim, self.rank, &d_pre, count, &mut d_hidden)?;
        backend.batch_accumulate_outer_deferred(
            &mut grads.d_v2,
            &d_hidden,
            y1_flat,
            self.rank,
            self.half_dim,
            count,
        )?;
        let mut d_y1_proj = vec![0.0f32; total];
        backend.batch_matvec_transpose(&self.v2, self.rank, self.half_dim, &d_hidden, count, &mut d_y1_proj)?;

        let mut d_y1 = vec![0.0f32; total];
        for n in 0..count {
            let base = n * self.half_dim;
            for j in 0..self.half_dim {
                d_y1[base + j] = d_pre[base + j] * self.w_g[j] + d_y1_proj[base + j];
            }
        }

        Ok(d_y1)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn backward_f_batch_with_cache(
        &self,
        x2_flat: &[f32],
        ctx_flat: &[f32],
        df_out_flat: &[f32],
        pre_act: &[f32],
        hidden: &[f32],
        count: usize,
        grads: &mut LayerGrads,
        backend: &dyn ComputeBackend,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let total = count.saturating_mul(self.half_dim);
        if x2_flat.len() != total
            || ctx_flat.len() != total
            || df_out_flat.len() != total
            || pre_act.len() != total
            || hidden.len() != count.saturating_mul(self.rank)
        {
            return Err(AxonError::new(ErrorCode::DimensionMismatch));
        }
        if count == 0 {
            return Ok((Vec::new(), Vec::new()));
        }

        let mut d_pre = vec![0.0f32; total];
        let mut sum_in = vec![0.0f32; total];
        for n in 0..count {
            let base = n * self.half_dim;
            for j in 0..self.half_dim {
                let dp = df_out_flat[base + j] * softsign_deriv(pre_act[base + j]);
                d_pre[base + j] = dp;
                grads.d_wx[j] += dp * x2_flat[base + j];
                grads.d_wctx[j] += dp * ctx_flat[base + j];
                sum_in[base + j] = x2_flat[base + j] + ctx_flat[base + j];
            }
        }

        backend.batch_accumulate_outer_deferred(
            &mut grads.d_u1,
            &d_pre,
            hidden,
            self.half_dim,
            self.rank,
            count,
        )?;
        let mut d_hidden = vec![0.0f32; count * self.rank];
        backend.batch_matvec_transpose(
            &self.u1,
            self.half_dim,
            self.rank,
            &d_pre,
            count,
            &mut d_hidden,
        )?;
        backend.batch_accumulate_outer_deferred(
            &mut grads.d_v1,
            &d_hidden,
            &sum_in,
            self.rank,
            self.half_dim,
            count,
        )?;
        let mut d_sum = vec![0.0f32; total];
        backend.batch_matvec_transpose(
            &self.v1,
            self.rank,
            self.half_dim,
            &d_hidden,
            count,
            &mut d_sum,
        )?;

        let mut d_x2 = vec![0.0f32; total];
        let mut d_ctx = vec![0.0f32; total];
        for n in 0..count {
            let base = n * self.half_dim;
            for j in 0..self.half_dim {
                d_x2[base + j] = d_pre[base + j] * self.w_x[j] + d_sum[base + j];
                d_ctx[base + j] = d_pre[base + j] * self.w_ctx[j] + d_sum[base + j];
            }
        }

        Ok((d_x2, d_ctx))
    }
}

/// Minimal deterministic SplitMix64 generator for reproducible zero-dependency weight init.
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

    /// Returns a uniform float in `[-1.0, 1.0]`.
    fn next_signed(&mut self) -> f32 {
        let bits = (self.next_u64() >> 40) as u32;
        let unit = (bits as f32) / ((1u32 << 24) as f32);
        unit * 2.0 - 1.0
    }
}

/// Initializes a multi-scale retention spectrum spanning fast local syntax (`rho_min`)
/// through long-horizon document retention (`rho_max`, e.g. `0.9999` for 32k-1M context)
/// spaced geometrically in `log(1 - rho)`.
fn multi_scale_retention(half_dim: usize, rho_min: f32, rho_max: f32) -> Vec<f32> {
    if half_dim <= 1 {
        return vec![0.5 * (rho_min + rho_max); half_dim];
    }
    let log_min = (1.0 - rho_min).ln();
    let log_max = (1.0 - rho_max).ln();
    let denom = (half_dim - 1) as f32;
    (0..half_dim)
        .map(|i| {
            let t = i as f32 / denom;
            let one_minus_rho = (log_min + t * (log_max - log_min)).exp();
            (1.0 - one_minus_rho).clamp(0.05, 0.99995)
        })
        .collect()
}
