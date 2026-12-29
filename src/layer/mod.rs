//! Phase 3: Reversible sparse categorical memory layers replacing dense `Q, K, V` heads,
//! quadratic `O(T^2)` attention, `softmax`, `LayerNorm`, and `4d` MLPs.

pub mod context;
pub mod reversible;
pub mod state;

use crate::backend::{ComputeBackend, CpuBackend};
use crate::config::ModelConfig;
use crate::error::{AxonError, ErrorCode, Result};
use crate::tokenizer::ResolvedToken;

pub use context::{read_context, slot_affinity};
pub use reversible::{LayerGrads, ReversibleLayer, softsign, softsign_deriv};
pub use state::{CategorySlot, LayerState, SlotUpdateKind, StepTrace};

/// Output returned by [`LayerStack::forward_sequence`] and [`LayerStack::forward_sequence_with_backend`].
pub type SequenceForwardOutput = (Vec<Vec<f32>>, Vec<Vec<StepTrace>>);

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
}
