//! Phase 3: Reversible sparse categorical memory layers replacing dense `Q, K, V` heads,
//! quadratic `O(T^2)` attention, `softmax`, `LayerNorm`, and `4d` MLPs.

pub mod context;
pub mod reversible;
pub mod state;
pub(crate) mod temporal_bridge;

use crate::backend::{ComputeBackend, CpuBackend};
use crate::config::ModelConfig;
use crate::error::{AxonError, ErrorCode, Result};
use crate::tokenizer::ResolvedToken;

pub use context::{read_context, slot_affinity};
pub use reversible::{LayerGrads, ReversibleLayer, softsign, softsign_deriv};
pub use state::{CategorySlot, LayerState, SlotUpdateKind, StepTrace};

/// Output returned by [`LayerStack::forward_sequence`] and [`LayerStack::forward_sequence_with_backend`].
pub type SequenceForwardOutput = (Vec<Vec<f32>>, Vec<Vec<StepTrace>>);

/// Output returned by batched [`LayerStack::forward_batch_with_backend`]:
/// `(per_seq_final_outputs, per_seq_layer_traces)`.
pub type BatchForwardOutput = (Vec<Vec<Vec<f32>>>, Vec<Vec<Vec<StepTrace>>>);

/// Stack of `L` reversible sparse categorical memory layers.
#[derive(Debug, Clone)]
pub struct LayerStack {
    layers: Vec<ReversibleLayer>,
    half_dim: usize,
    k_max: usize,
    lambda: f32,
    energy_decay: f32,
}

impl LayerStack {
    /// Creates `config.num_layers` deterministically seeded [`ReversibleLayer`] blocks.
    pub fn new(config: &ModelConfig, seed: u64) -> Result<Self> {
        config.validate()?;
        let half_dim = config.half_dim();
        let mut layers = Vec::with_capacity(config.num_layers);

        for idx in 0..config.num_layers {
            let layer_seed = seed.wrapping_add((idx as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            layers.push(ReversibleLayer::new(half_dim, config.rank, layer_seed)?);
        }

        Ok(Self {
            layers,
            half_dim,
            k_max: config.k_max,
            lambda: config.lambda,
            energy_decay: config.energy_decay,
        })
    }

    /// Reconstructs a [`LayerStack`] from validated `config` and pre-loaded `layers`.
    pub fn from_layers(config: &ModelConfig, layers: Vec<ReversibleLayer>) -> Result<Self> {
        config.validate()?;
        let half_dim = config.half_dim();
        if layers.len() != config.num_layers {
            return Err(AxonError::new(ErrorCode::CheckpointFormatInvalid));
        }
        for layer in &layers {
            if layer.half_dim() != half_dim || layer.rank() != config.rank {
                return Err(AxonError::new(ErrorCode::CheckpointFormatInvalid));
            }
        }
        Ok(Self {
            layers,
            half_dim,
            k_max: config.k_max,
            lambda: config.lambda,
            energy_decay: config.energy_decay,
        })
    }

    /// Returns read-only slice of all stacked layers.
    pub fn layers(&self) -> &[ReversibleLayer] {
        &self.layers
    }

    /// Returns mutable slice of all stacked layers (for Phase 5 optimizer updates).
    pub fn layers_mut(&mut self) -> &mut [ReversibleLayer] {
        &mut self.layers
    }

    /// Returns total scalar parameter count across all `L` layers.
    pub fn total_param_count(&self) -> usize {
        self.layers.iter().map(ReversibleLayer::param_count).sum()
    }

    /// Returns fixed `i8` context vector bytes per layer (`(1 + K_max) * d_h`).
    pub const fn state_vector_bytes_per_layer(&self) -> usize {
        (1 + self.k_max) * self.half_dim
    }

    /// Allocates one fixed-size [`LayerState`] per layer (`L` states total) for `O(1)`
    /// incremental token-by-token inference with zero growing KV cache.
    pub fn new_states(&self) -> Result<Vec<LayerState>> {
        let mut states = Vec::with_capacity(self.layers.len());
        for _ in 0..self.layers.len() {
            states.push(LayerState::new(self.half_dim, self.k_max, self.energy_decay)?);
        }
        Ok(states)
    }

    /// Advances a single token `x_t` through all `L` reversible layers in `O(1)` time and
    /// `O(1)` memory, updating `states[0..L]` in place.
    pub fn forward_token_with_states(
        &self,
        x_t: &[f32],
        coord: &crate::tokenizer::SenseCoord,
        states: &mut [LayerState],
        backend: &dyn ComputeBackend,
    ) -> Result<Vec<f32>> {
        if states.len() != self.layers.len() {
            return Err(AxonError::new(ErrorCode::DimensionMismatch));
        }

        let mut current = x_t.to_vec();
        for (layer, state) in self.layers.iter().zip(states.iter_mut()) {
            let (y_t, _) = layer.forward_token_with_backend(
                &current,
                coord,
                state,
                self.lambda,
                backend,
            )?;
            current = y_t;
        }
        Ok(current)
    }

    /// Runs a full sequence `xs` (`T x d`) through all `L` reversible layers on the
    /// single-thread CPU backend.
    pub fn forward_sequence(
        &self,
        xs: &[Vec<f32>],
        tokens: &[ResolvedToken],
    ) -> Result<SequenceForwardOutput> {
        self.forward_sequence_with_backend(xs, tokens, &CpuBackend::single_thread())
    }

    /// Runs a full sequence `xs` (`T x d`) through all `L` reversible layers dispatching
    /// matrix operations through `backend` (CPU, iGPU, or GPU).
    ///
    /// Returns `(final_outputs, layer_traces)` where `layer_traces[l][t]` stores only the
    /// compact quantized `StepTrace` needed by Phase 5 (never saving intermediate `x_t`).
    pub fn forward_sequence_with_backend(
        &self,
        xs: &[Vec<f32>],
        tokens: &[ResolvedToken],
        backend: &dyn ComputeBackend,
    ) -> Result<SequenceForwardOutput> {
        if xs.is_empty() || tokens.is_empty() {
            return Err(AxonError::new(ErrorCode::EmptyInput));
        }
        if xs.len() != tokens.len() {
            return Err(AxonError::new(ErrorCode::DimensionMismatch));
        }

        let seq_len = xs.len();
        let mut current = xs.to_vec();
        let mut all_traces = Vec::with_capacity(self.layers.len());
        let mut state = LayerState::new(self.half_dim, self.k_max, self.energy_decay)?;

        for layer in &self.layers {
            state.reset();
            let mut y1_flat = Vec::with_capacity(seq_len * self.half_dim);
            let mut traces = Vec::with_capacity(seq_len);

            for (x_t, tok) in current.iter().zip(tokens.iter()) {
                let (y1_t, trace) = layer.forward_f_step(
                    x_t,
                    &tok.coord,
                    &mut state,
                    self.lambda,
                    backend,
                )?;
                y1_flat.extend_from_slice(&y1_t);
                traces.push(trace);
            }

            let (g_out_flat, _, _) =
                layer.eval_g_batch_with_backend(&y1_flat, seq_len, backend)?;
            let mut next = Vec::with_capacity(seq_len);
            for (t, x_t) in current.iter().enumerate() {
                let base = t * self.half_dim;
                let x2 = &x_t[self.half_dim..];
                let mut y_t = Vec::with_capacity(self.half_dim * 2);
                y_t.extend_from_slice(&y1_flat[base..base + self.half_dim]);
                for j in 0..self.half_dim {
                    y_t.push(x2[j] + g_out_flat[base + j]);
                }
                next.push(y_t);
            }

            current = next;
            all_traces.push(traces);
        }

        Ok((current, all_traces))
    }

    /// Runs a batch of sequences `batch_xs` through all `L` reversible layers, batching
    /// `F` across active sequences at each step `t` and `G` across all tokens per layer.
    pub fn forward_batch_with_backend(
        &self,
        batch_xs: &[Vec<Vec<f32>>],
        batch_tokens: &[&[ResolvedToken]],
        backend: &dyn ComputeBackend,
    ) -> Result<BatchForwardOutput> {
        let batch_size = batch_xs.len();
        if batch_size == 0 || batch_tokens.len() != batch_size {
            return Err(AxonError::new(ErrorCode::EmptyInput));
        }

        let mut max_len = 0usize;
        let mut total_tokens = 0usize;
        for (xs, toks) in batch_xs.iter().zip(batch_tokens.iter()) {
            if xs.is_empty() || xs.len() != toks.len() {
                return Err(AxonError::new(ErrorCode::DimensionMismatch));
            }
            max_len = max_len.max(xs.len());
            total_tokens += xs.len();
        }

        let mut current: Vec<Vec<Vec<f32>>> = batch_xs.to_vec();
        let mut per_seq_traces: Vec<Vec<Vec<StepTrace>>> = batch_xs
            .iter()
            .map(|_| Vec::with_capacity(self.layers.len()))
            .collect();
        let mut states: Vec<LayerState> = Vec::new();
        let mut ctx_raw = vec![0.0f32; self.half_dim];
        let mut ctx_hat = vec![0.0f32; self.half_dim];

        for layer in &self.layers {
            if let Some((y1_all_flat, mut layer_traces)) =
                temporal_bridge::try_layer_temporal_forward(
                    layer,
                    &current,
                    batch_tokens,
                    self.k_max,
                    self.lambda,
                    self.energy_decay,
                    total_tokens,
                    backend,
                )?
            {
                let (g_out_all, _, _) =
                    layer.eval_g_batch_with_backend(&y1_all_flat, total_tokens, backend)?;
                let mut offset = 0usize;
                for s in 0..batch_size {
                    for cur_t in &mut current[s] {
                        let base = offset * self.half_dim;
                        let x2 = &cur_t[self.half_dim..];
                        let mut y_t = Vec::with_capacity(self.half_dim * 2);
                        y_t.extend_from_slice(&y1_all_flat[base..base + self.half_dim]);
                        for j in 0..self.half_dim {
                            y_t.push(x2[j] + g_out_all[base + j]);
                        }
                        *cur_t = y_t;
                        offset += 1;
                    }
                    per_seq_traces[s].push(std::mem::take(&mut layer_traces[s]));
                }
                continue;
            }

            if states.is_empty() {
                states = (0..batch_size)
                    .map(|_| LayerState::new(self.half_dim, self.k_max, self.energy_decay))
                    .collect::<Result<Vec<_>>>()?;
            } else {
                for state in &mut states {
                    state.reset();
                }
            }

            let mut seq_y1s: Vec<Vec<Vec<f32>>> = current
                .iter()
                .map(|xs| Vec::with_capacity(xs.len()))
                .collect();
            let mut layer_traces: Vec<Vec<StepTrace>> = current
                .iter()
                .map(|xs| Vec::with_capacity(xs.len()))
                .collect();

            let mut active_indices = Vec::with_capacity(batch_size);
            let mut x2_step = Vec::with_capacity(batch_size * self.half_dim);
            let mut ctx_step = Vec::with_capacity(batch_size * self.half_dim);
            let mut ctx_i16_step = Vec::with_capacity(batch_size);
            let mut z_ctx_step = Vec::with_capacity(batch_size);
            let mut weights_step = Vec::with_capacity(batch_size);

            for t in 0..max_len {
                active_indices.clear();
                x2_step.clear();
                ctx_step.clear();
                ctx_i16_step.clear();
                z_ctx_step.clear();
                weights_step.clear();

                for s in 0..batch_size {
                    if t >= current[s].len() {
                        continue;
                    }
                    let x_t = &current[s][t];
                    if x_t.len() != self.half_dim * 2 {
                        return Err(AxonError::new(ErrorCode::DimensionMismatch));
                    }
                    let (_, x2) = x_t.split_at(self.half_dim);
                    ctx_raw.fill(0.0);
                    let (z_ctx, active_weights) = context::read_context_with_content(
                        &states[s],
                        &batch_tokens[s][t].coord,
                        x2,
                        self.lambda,
                        &mut ctx_raw,
                    )?;
                    let mut ctx_i16 = vec![0i16; self.half_dim];
                    crate::tensor::quantize_slice_i16(&ctx_raw, &mut ctx_i16)?;
                    crate::tensor::dequantize_slice_i16(&ctx_i16, &mut ctx_hat)?;

                    active_indices.push(s);
                    x2_step.extend_from_slice(x2);
                    ctx_step.extend_from_slice(&ctx_hat);
                    ctx_i16_step.push(ctx_i16);
                    z_ctx_step.push(z_ctx);
                    weights_step.push(active_weights);
                }

                let active_count = active_indices.len();
                let (z_step, _, _) =
                    layer.eval_f_batch_with_backend(&x2_step, &ctx_step, active_count, backend)?;

                for (idx, &s) in active_indices.iter().enumerate() {
                    let base = idx * self.half_dim;
                    let z_t = &z_step[base..base + self.half_dim];
                    let x1 = &current[s][t][..self.half_dim];
                    let mut y1 = Vec::with_capacity(self.half_dim);
                    for j in 0..self.half_dim {
                        y1.push(x1[j] + z_t[j]);
                    }
                    let (slot_update, prev_g_i16, prev_slot_i16) = states[s].update(
                        &batch_tokens[s][t].coord,
                        z_t,
                        &layer.rho_c,
                        &layer.rho_g,
                    )?;
                    seq_y1s[s].push(y1);
                    layer_traces[s].push(StepTrace {
                        ctx_i16: std::mem::take(&mut ctx_i16_step[idx]),
                        z_ctx: z_ctx_step[idx],
                        active_weights: std::mem::take(&mut weights_step[idx]),
                        slot_update,
                        prev_g_i16,
                        prev_slot_i16,
                    });
                }
            }

            let mut y1_all_flat = Vec::with_capacity(total_tokens * self.half_dim);
            for y1s in &seq_y1s {
                for y1 in y1s {
                    y1_all_flat.extend_from_slice(y1);
                }
            }
            let (g_out_all, _, _) =
                layer.eval_g_batch_with_backend(&y1_all_flat, total_tokens, backend)?;

            let mut g_offset = 0usize;
            for s in 0..batch_size {
                let seq_len = current[s].len();
                for t in 0..seq_len {
                    let x2 = &current[s][t][self.half_dim..];
                    let mut y_t = Vec::with_capacity(self.half_dim * 2);
                    y_t.extend_from_slice(&seq_y1s[s][t]);
                    for j in 0..self.half_dim {
                        y_t.push(x2[j] + g_out_all[g_offset + j]);
                    }
                    current[s][t] = y_t;
                    g_offset += self.half_dim;
                }
                per_seq_traces[s].push(std::mem::take(&mut layer_traces[s]));
            }
        }

        Ok((current, per_seq_traces))
    }
}
