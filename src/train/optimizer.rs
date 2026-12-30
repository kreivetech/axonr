//! Factored adaptive optimizer (`O(m + n)` variance state for `m x n` matrices)
//! paired with Active-Only sparse updates for Phase 2 modulation tables.
//!
//! Implements Sections 5.4 and 5.5 of the `axonr` mathematical specification:
//! preserves continuous gradient magnitude and adaptive per-coordinate scaling
//! without FP32 master copies or full `m x n` second-moment matrices.

use std::collections::HashMap;

use crate::config::{BITMASK_BITS, ModelConfig, TrainConfig};
use crate::error::{AxonError, ErrorCode, Result};
use crate::head::{CrossHead, HeadGrads};
use crate::layer::{LayerGrads, LayerStack, ReversibleLayer};
use crate::tensor::{AffineModulation, ModulationGrads};

/// Row/column factored second-moment state (`m + n` floats instead of `m * n`).
#[derive(Debug, Clone)]
pub struct FactoredMatrixState {
    rows: usize,
    cols: usize,
    v_row: Vec<f32>,
    v_col: Vec<f32>,
}

impl FactoredMatrixState {
    /// Creates a zero-initialized factored state for a `rows x cols` matrix.
    pub fn new(rows: usize, cols: usize) -> Result<Self> {
        if rows == 0 || cols == 0 {
            return Err(AxonError::new(ErrorCode::OptimizerStateMismatch));
        }
        Ok(Self {
            rows,
            cols,
            v_row: vec![0.0; rows],
            v_col: vec![0.0; cols],
        })
    }

    /// Returns total scalar state elements (`rows + cols`).
    pub fn state_len(&self) -> usize {
        self.v_row.len() + self.v_col.len()
    }

    /// Applies one factored adaptive step with RMS update clipping and decoupled weight decay.
    pub fn step(&mut self, weights: &mut [f32], grad: &[f32], cfg: &TrainConfig) -> Result<()> {
        let total = self.rows * self.cols;
        if weights.len() != total || grad.len() != total {
            return Err(AxonError::new(ErrorCode::OptimizerStateMismatch));
        }
        if !grad.iter().all(|v| v.is_finite()) {
            return Err(AxonError::new(ErrorCode::NonFiniteGradient));
        }

        let b2 = cfg.beta2;
        let one_minus_b2 = 1.0 - b2;
        let inv_cols = 1.0 / (self.cols as f32);
        let inv_rows = 1.0 / (self.rows as f32);

        for i in 0..self.rows {
            let row = &grad[i * self.cols..(i + 1) * self.cols];
            let sq_mean: f32 = row.iter().map(|g| g * g).sum::<f32>() * inv_cols;
            self.v_row[i] = b2 * self.v_row[i] + one_minus_b2 * sq_mean;
        }

        for j in 0..self.cols {
            let mut sq_sum = 0.0f32;
            for i in 0..self.rows {
                let g = grad[i * self.cols + j];
                sq_sum += g * g;
            }
            self.v_col[j] = b2 * self.v_col[j] + one_minus_b2 * (sq_sum * inv_rows);
        }

        let mean_v_row = self.v_row.iter().sum::<f32>() * inv_rows + cfg.epsilon;
        let inv_mean_v_row = 1.0 / mean_v_row;

        // Streaming pass 1: compute global RMS norm of factored updates with zero heap allocation
        let mut sq_delta_sum = 0.0f32;
        for i in 0..self.rows {
            let vr = self.v_row[i] * inv_mean_v_row;
            let row_off = i * self.cols;
            for j in 0..self.cols {
                let v_hat = vr * self.v_col[j];
                let step_val = grad[row_off + j] / (v_hat.sqrt() + cfg.epsilon);
                sq_delta_sum += step_val * step_val;
            }
        }

        let rms = (sq_delta_sum / (total as f32)).sqrt();
        let clip_scale = 1.0 / (rms / cfg.rms_clip).max(1.0);

        // Streaming pass 2: apply clipped update and decoupled weight decay in place
        for i in 0..self.rows {
            let vr = self.v_row[i] * inv_mean_v_row;
            let row_off = i * self.cols;
            for j in 0..self.cols {
                let idx = row_off + j;
                let v_hat = vr * self.v_col[j];
                let step_val = grad[idx] / (v_hat.sqrt() + cfg.epsilon);
                let upd = clip_scale * step_val + cfg.weight_decay * weights[idx];
                weights[idx] -= cfg.learning_rate * upd;
            }
        }

        Ok(())
    }
}

const MOMENTUM_BETA1: f32 = 0.9;

/// Per-coordinate 1st-moment momentum and RMS second-moment state for 1D parameter vectors.
#[derive(Debug, Clone)]
pub struct VectorRmsState {
    m: Vec<f32>,
    v: Vec<f32>,
}

impl VectorRmsState {
    /// Creates a zero-initialized 1D adaptive momentum + RMS state of length `len`.
    pub fn new(len: usize) -> Self {
        Self {
            m: vec![0.0; len],
            v: vec![0.0; len],
        }
    }

    /// Applies one adaptive momentum + RMS update with decoupled weight decay.
    pub fn step(
        &mut self,
        weights: &mut [f32],
        grad: &[f32],
        cfg: &TrainConfig,
        clamp_bounds: Option<(f32, f32)>,
    ) -> Result<()> {
        if weights.len() != self.v.len() || grad.len() != self.v.len() {
            return Err(AxonError::new(ErrorCode::OptimizerStateMismatch));
        }
        if !grad.iter().all(|v| v.is_finite()) {
            return Err(AxonError::new(ErrorCode::NonFiniteGradient));
        }

        let b1 = MOMENTUM_BETA1;
        let one_minus_b1 = 1.0 - b1;
        let b2 = cfg.beta2;
        let one_minus_b2 = 1.0 - b2;

        for j in 0..weights.len() {
            let g = grad[j];
            self.m[j] = b1 * self.m[j] + one_minus_b1 * g;
            self.v[j] = b2 * self.v[j] + one_minus_b2 * g * g;
            let scaled = self.m[j] / (self.v[j].sqrt() + cfg.epsilon);
            let upd = scaled + cfg.weight_decay * weights[j];
            let mut next = weights[j] - cfg.learning_rate * upd;
            if let Some((lo, hi)) = clamp_bounds {
                next = next.clamp(lo, hi);
            }
            weights[j] = next;
        }

        Ok(())
    }
}

#[derive(Debug, Clone)]
struct LayerOptimState {
    v1: FactoredMatrixState,
    u1: FactoredMatrixState,
    v2: FactoredMatrixState,
    u2: FactoredMatrixState,
    w_x: VectorRmsState,
    w_ctx: VectorRmsState,
    w_g: VectorRmsState,
    rho_c: VectorRmsState,
    rho_g: VectorRmsState,
}

impl LayerOptimState {
    fn new(half_dim: usize, rank: usize) -> Result<Self> {
        Ok(Self {
            v1: FactoredMatrixState::new(rank, half_dim)?,
            u1: FactoredMatrixState::new(half_dim, rank)?,
            v2: FactoredMatrixState::new(rank, half_dim)?,
            u2: FactoredMatrixState::new(half_dim, rank)?,
            w_x: VectorRmsState::new(half_dim),
            w_ctx: VectorRmsState::new(half_dim),
            w_g: VectorRmsState::new(half_dim),
            rho_c: VectorRmsState::new(half_dim),
            rho_g: VectorRmsState::new(half_dim),
        })
    }

    fn step(
        &mut self,
        layer: &mut ReversibleLayer,
        grads: &LayerGrads,
        cfg: &TrainConfig,
    ) -> Result<()> {
        self.v1.step(&mut layer.v1, &grads.d_v1, cfg)?;
        self.u1.step(&mut layer.u1, &grads.d_u1, cfg)?;
        self.v2.step(&mut layer.v2, &grads.d_v2, cfg)?;
        self.u2.step(&mut layer.u2, &grads.d_u2, cfg)?;
        self.w_x.step(&mut layer.w_x, &grads.d_wx, cfg, None)?;
        self.w_ctx.step(&mut layer.w_ctx, &grads.d_wctx, cfg, None)?;
        self.w_g.step(&mut layer.w_g, &grads.d_wg, cfg, None)?;
        self.rho_c
            .step(&mut layer.rho_c, &grads.d_rho_c, cfg, Some((0.05, 0.99995)))?;
        self.rho_g
            .step(&mut layer.rho_g, &grads.d_rho_g, cfg, Some((0.05, 0.99995)))?;
        Ok(())
    }
}

#[derive(Debug, Clone)]
struct HeadOptimState {
    w_mix: FactoredMatrixState,
    b_mix: VectorRmsState,
    w_mix2: FactoredMatrixState,
    b_mix2: VectorRmsState,
    w_bit: FactoredMatrixState,
    d_bit: VectorRmsState,
    w_r: VectorRmsState,
    d_r: VectorRmsState,
    w_space: VectorRmsState,
    d_space: VectorRmsState,
}

impl HeadOptimState {
    fn new(dim: usize) -> Result<Self> {
        Ok(Self {
            w_mix: FactoredMatrixState::new(dim, dim)?,
            b_mix: VectorRmsState::new(dim),
            w_mix2: FactoredMatrixState::new(dim, dim)?,
            b_mix2: VectorRmsState::new(dim),
            w_bit: FactoredMatrixState::new(BITMASK_BITS, dim)?,
            d_bit: VectorRmsState::new(BITMASK_BITS),
            w_r: VectorRmsState::new(dim),
            d_r: VectorRmsState::new(1),
            w_space: VectorRmsState::new(dim),
            d_space: VectorRmsState::new(1),
        })
    }

    fn step(&mut self, head: &mut CrossHead, grads: &HeadGrads, cfg: &TrainConfig) -> Result<()> {
        self.w_mix.step(&mut head.w_mix, &grads.d_w_mix, cfg)?;
        self.b_mix
            .step(&mut head.b_mix, &grads.d_b_mix, cfg, None)?;
        self.w_mix2.step(&mut head.w_mix2, &grads.d_w_mix2, cfg)?;
        self.b_mix2
            .step(&mut head.b_mix2, &grads.d_b_mix2, cfg, None)?;
        self.w_bit.step(&mut head.w_bit, &grads.d_w_bit, cfg)?;
        self.d_bit.step(&mut head.d_bit, &grads.d_d_bit, cfg, None)?;
        self.w_r.step(&mut head.w_r, &grads.d_w_r, cfg, None)?;
        let mut dr_slice = [head.d_r];
        self.d_r.step(&mut dr_slice, &[grads.d_d_r], cfg, None)?;
        head.d_r = dr_slice[0];
        self.w_space
            .step(&mut head.w_space, &grads.d_w_space, cfg, None)?;
        let mut ds_slice = [head.d_space];
        self.d_space
            .step(&mut ds_slice, &[grads.d_d_space], cfg, None)?;
        head.d_space = ds_slice[0];
        Ok(())
    }
}

/// Complete Phase 5 factored adaptive optimizer with Active-Only sparse modulation updates.
#[derive(Debug, Clone)]
pub struct FactoredOptimizer {
    config: TrainConfig,
    dim: usize,
    layer_states: Vec<LayerOptimState>,
    head_state: HeadOptimState,
    v_gamma: HashMap<u32, VectorRmsState>,
    v_beta: HashMap<u32, VectorRmsState>,
    step_count: u64,
}

impl FactoredOptimizer {
    /// Creates a factored optimizer matching `model_cfg` and validated `train_cfg`.
    pub fn new(model_cfg: &ModelConfig, train_cfg: TrainConfig) -> Result<Self> {
        model_cfg.validate()?;
        train_cfg.validate()?;

        let dim = model_cfg.model_dim();
        let half_dim = model_cfg.half_dim();
        let mut layer_states = Vec::with_capacity(model_cfg.num_layers);
        for _ in 0..model_cfg.num_layers {
            layer_states.push(LayerOptimState::new(half_dim, model_cfg.rank)?);
        }

        Ok(Self {
            config: train_cfg,
            dim,
            layer_states,
            head_state: HeadOptimState::new(dim)?,
            v_gamma: HashMap::new(),
            v_beta: HashMap::new(),
            step_count: 0,
        })
    }

    /// Returns the number of completed optimizer steps.
    pub const fn step_count(&self) -> u64 {
        self.step_count
    }

    /// Returns the active learning rate.
    pub const fn learning_rate(&self) -> f32 {
        self.config.learning_rate
    }

    /// Updates the learning rate in place while preserving all accumulated factored
    /// second-moment states (`v_row`, `v_col`, `v_gamma`, `v_beta`) and `step_count`.
    pub fn set_learning_rate(&mut self, learning_rate: f32) -> Result<()> {
        if !learning_rate.is_finite() || learning_rate <= 0.0 {
            return Err(AxonError::new(ErrorCode::InvalidHyperparameter));
        }
        self.config.learning_rate = learning_rate;
        Ok(())
    }

    /// Updates all model parameters in place:
    /// - Active-Only updates on `modulation` (`gamma_c` and `beta_s` touched by the batch)
    /// - Factored `O(m + n)` updates on all reversible layer matrices and 65-D output head.
    pub fn step(
        &mut self,
        modulation: &mut AffineModulation,
        stack: &mut LayerStack,
        head: &mut CrossHead,
        mod_grads: &ModulationGrads,
        layer_grads: &[LayerGrads],
        head_grads: &HeadGrads,
    ) -> Result<()> {
        if stack.layers().len() != self.layer_states.len()
            || layer_grads.len() != self.layer_states.len()
        {
            return Err(AxonError::new(ErrorCode::OptimizerStateMismatch));
        }

        self.step_active_modulation(modulation, mod_grads)?;

        for ((state, layer), grads) in self
            .layer_states
            .iter_mut()
            .zip(stack.layers_mut().iter_mut())
            .zip(layer_grads.iter())
        {
            state.step(layer, grads, &self.config)?;
        }

        self.head_state.step(head, head_grads, &self.config)?;
        self.step_count += 1;
        Ok(())
    }

    fn step_active_modulation(
        &mut self,
        modulation: &mut AffineModulation,
        grads: &ModulationGrads,
    ) -> Result<()> {
        for (&cat_id, g_grad) in grads.d_gamma() {
            let row = modulation.gamma_row_mut(cat_id)?;
            let state = self
                .v_gamma
                .entry(cat_id)
                .or_insert_with(|| VectorRmsState::new(self.dim));
            state.step(row, g_grad, &self.config, None)?;
        }

        for (&sub_id, b_grad) in grads.d_beta() {
            let row = modulation.beta_row_mut(sub_id)?;
            let state = self
                .v_beta
                .entry(sub_id)
                .or_insert_with(|| VectorRmsState::new(self.dim));
            state.step(row, b_grad, &self.config, None)?;
        }

        Ok(())
    }
}

/// Computes an exponential-free and trig-free algebraic learning rate with optional
/// linear warmup followed by smooth hyperbolic decay:
///
/// - `step < warmup_steps`: linear ramp from `min_lr` to `base_lr`.
/// - `step >= warmup_steps`: `min_lr + (base_lr - min_lr) / (1 + decay_rate * (step - warmup_steps))`.
#[inline]
pub fn algebraic_lr(
    base_lr: f32,
    min_lr: f32,
    step: u64,
    warmup_steps: u64,
    decay_rate: f32,
) -> f32 {
    let hi = base_lr.max(min_lr);
    let lo = min_lr.max(0.0);
    if warmup_steps > 0 && step < warmup_steps {
        let frac = ((step + 1) as f32) / (warmup_steps as f32);
        return lo + (hi - lo) * frac;
    }
    let post = step.saturating_sub(warmup_steps) as f32;
    let rate = decay_rate.max(0.0);
    lo + (hi - lo) / (1.0 + rate * post)
}
