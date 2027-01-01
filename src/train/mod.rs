//! Phase 5: End-to-end training orchestrator uniting Phase 2 tensor synthesis,
//! Phase 3 reversible sparse categorical layers, Phase 4 65-D output head,
//! exact full-sequence reverse scan backward, and the factored adaptive optimizer.

pub mod backward;
pub mod checkpoint;
pub mod optimizer;

use std::path::Path;

use crate::backend::{ActiveBackend, ComputeBackend, CpuBackend, HardwareDetector};
use crate::config::{ModelConfig, TrainConfig};
use crate::error::{AxonError, ErrorCode, Result};
use crate::head::{
    DecodeOptions, DecodedPrediction, HeadGrads, HeadPrediction, OutputHead, decode_prediction,
};
use crate::layer::{LayerGrads, LayerStack, LayerState};
use crate::tensor::{InitialTensorEncoder, ModulationGrads};
use crate::tokenizer::{CausalContextTracker, HybridTokenizer, Lexicon, ResolvedToken};

pub use backward::{
    backward_stack, backward_stack_batch_with_backend, backward_stack_with_backend,
};
pub use checkpoint::{
    CHECKPOINT_MAGIC, CHECKPOINT_VERSION, load_checkpoint, load_model_bundle, save_checkpoint,
    save_model_bundle,
};
pub use optimizer::{FactoredMatrixState, FactoredOptimizer, VectorRmsState, algebraic_lr};

/// Fixed-size `O(1)` incremental inference session holding one [`LayerState`] per layer
/// (`~5 KB` total for the default 12-layer architecture) with zero growing KV cache.
///
/// Allows generating tokens one step at a time without recomputing previous prompt or
/// generated tokens, while reusing Phase 1 and Phase 2 caches for whitespace and punctuation.
#[derive(Debug, Clone)]
pub struct GenerationSession {
    states: Vec<LayerState>,
    steps_processed: usize,
    context_tracker: CausalContextTracker,
}

impl GenerationSession {
    /// Returns the total number of tokens fed into this session so far.
    pub const fn steps_processed(&self) -> usize {
        self.steps_processed
    }

    /// Resets all layer states to zero so the session can be reused without reallocating.
    pub fn reset(&mut self) {
        for state in &mut self.states {
            state.reset();
        }
        self.steps_processed = 0;
        self.context_tracker.reset();
    }
}

/// End-to-end `axonr` neural model combining Phases 2, 3, and 4.
#[derive(Debug, Clone)]
pub struct AxonModel {
    config: ModelConfig,
    encoder: InitialTensorEncoder,
    stack: LayerStack,
    head: OutputHead,
}

impl AxonModel {
    /// Builds an [`AxonModel`] with dynamic modulation capacity initialized from
    /// `(initial_categories, initial_subcategories)` and deterministic `seed`.
    pub fn new(
        mut config: ModelConfig,
        initial_categories: usize,
        initial_subcategories: usize,
        seed: u64,
    ) -> Result<Self> {
        config.k_max = config.k_max.max(initial_categories);
        config.validate()?;
        let encoder = InitialTensorEncoder::new(&config, initial_categories, initial_subcategories)?;
        let stack = LayerStack::new(&config, seed)?;
        let head = OutputHead::new(&config, seed.wrapping_add(0xD1B5_4A32_D192_ED03))?;

        Ok(Self {
            config,
            encoder,
            stack,
            head,
        })
    }

    /// Reconstructs an [`AxonModel`] directly from pre-validated component parts.
    pub(crate) const fn from_parts(
        config: ModelConfig,
        encoder: InitialTensorEncoder,
        stack: LayerStack,
        head: OutputHead,
    ) -> Self {
        Self {
            config,
            encoder,
            stack,
            head,
        }
    }

    /// Saves this model's weights and configuration to a compact binary `.axon` file.
    pub fn save_checkpoint(&self, path: impl AsRef<Path>) -> Result<()> {
        save_checkpoint(self, path.as_ref())
    }

    /// Loads an [`AxonModel`] from a compact binary `.axon` file.
    pub fn load_checkpoint(path: impl AsRef<Path>) -> Result<Self> {
        load_checkpoint(path.as_ref())
    }

    /// Saves a complete portable model bundle (`model.axon`, `config.json`, `lexicon/`)
    /// ready for Hugging Face or local deployment.
    pub fn save_bundle(&self, lexicon: &Lexicon, dir: impl AsRef<Path>) -> Result<()> {
        save_model_bundle(self, lexicon, dir.as_ref())
    }

    /// Loads a complete model bundle (`model.axon` + `lexicon/`) from `dir`.
    pub fn load_bundle(dir: impl AsRef<Path>) -> Result<(Self, Lexicon)> {
        load_model_bundle(dir.as_ref())
    }

    /// Returns the validated [`ModelConfig`].
    pub const fn config(&self) -> &ModelConfig {
        &self.config
    }

    /// Returns a read-only reference to the Phase 2 [`InitialTensorEncoder`].
    pub fn encoder(&self) -> &InitialTensorEncoder {
        &self.encoder
    }

    /// Returns a mutable reference to the Phase 2 [`InitialTensorEncoder`] (reusing its cache).
    pub fn encoder_mut(&mut self) -> &mut InitialTensorEncoder {
        &mut self.encoder
    }

    /// Returns a read-only reference to the Phase 3 [`LayerStack`].
    pub fn stack(&self) -> &LayerStack {
        &self.stack
    }

    /// Returns a read-only reference to the Phase 4 [`OutputHead`].
    pub fn head(&self) -> &OutputHead {
        &self.head
    }

    /// Returns total scalar parameter count across Phases 2, 3, and 4.
    pub fn total_param_count(&self) -> usize {
        let mod_params = (self.encoder.modulation().num_categories()
            + self.encoder.modulation().num_subcategories())
            * self.config.model_dim();
        mod_params + self.stack.total_param_count() + self.head.projection().param_count()
    }

    /// Runs inference over `tokens` on the default CPU backend and predicts the next token.
    pub fn predict_next(&mut self, tokens: &[ResolvedToken]) -> Result<HeadPrediction> {
        self.predict_next_with_backend(tokens, &CpuBackend::single_thread())
    }

    /// Runs inference over `tokens` dispatching through `backend` (CPU, iGPU, or GPU).
    pub fn predict_next_with_backend(
        &mut self,
        tokens: &[ResolvedToken],
        backend: &dyn ComputeBackend,
    ) -> Result<HeadPrediction> {
        if tokens.is_empty() {
            return Err(AxonError::new(ErrorCode::EmptyInput));
        }
        let xs = self.encoder.encode_sequence(tokens)?;
        let (ys, _) = self
            .stack
            .forward_sequence_with_backend(&xs, tokens, backend)?;
        let last_y = ys
            .last()
            .ok_or_else(|| AxonError::new(ErrorCode::EmptyInput))?;
        self.head.forward_with_backend(last_y, backend)
    }

    /// Runs inference over `tokens` on CPU and decodes the next token into `target_lang`.
    pub fn decode_next(
        &mut self,
        tokens: &[ResolvedToken],
        lexicon: &Lexicon,
        target_lang: &str,
    ) -> Result<DecodedPrediction> {
        self.decode_next_with_backend(tokens, lexicon, target_lang, &CpuBackend::single_thread())
    }

    /// Runs inference over `tokens` through `backend` and decodes directly into `target_lang`.
    pub fn decode_next_with_backend(
        &mut self,
        tokens: &[ResolvedToken],
        lexicon: &Lexicon,
        target_lang: &str,
        backend: &dyn ComputeBackend,
    ) -> Result<DecodedPrediction> {
        let pred = self.predict_next_with_backend(tokens, backend)?;
        self.head.decode(&pred, lexicon, target_lang)
    }

    /// Runs inference over `tokens` on CPU and decodes with explicit [`DecodeOptions`]
    /// and linear repetition damping against `recent_terms`.
    pub fn decode_next_with_options(
        &mut self,
        tokens: &[ResolvedToken],
        lexicon: &Lexicon,
        target_lang: &str,
        recent_terms: &[&str],
        options: &DecodeOptions,
    ) -> Result<DecodedPrediction> {
        self.decode_next_with_options_and_backend(
            tokens,
            lexicon,
            target_lang,
            recent_terms,
            options,
            &CpuBackend::single_thread(),
        )
    }

    /// Runs inference over `tokens` through `backend` and decodes with explicit
    /// [`DecodeOptions`] and linear repetition damping against `recent_terms`.
    pub fn decode_next_with_options_and_backend(
        &mut self,
        tokens: &[ResolvedToken],
        lexicon: &Lexicon,
        target_lang: &str,
        recent_terms: &[&str],
        options: &DecodeOptions,
        backend: &dyn ComputeBackend,
    ) -> Result<DecodedPrediction> {
        let pred = self.predict_next_with_backend(tokens, backend)?;
        self.head
            .decode_with_options(&pred, lexicon, target_lang, recent_terms, options)
    }

    /// Starts a new fixed-memory `O(1)` [`GenerationSession`] for incremental generation
    /// with zero growing KV cache.
    pub fn start_session(&self) -> Result<GenerationSession> {
        Ok(GenerationSession {
            states: self.stack.new_states()?,
            steps_processed: 0,
            context_tracker: CausalContextTracker::with_decay(
                self.config.lambda,
                self.config.context_decay,
            ),
        })
    }

    /// Advances `session` by a single `token` on CPU in `O(1)` time (using Phase 2's `h_t`
    /// pointer cache) and returns the next-token 65-D [`HeadPrediction`].
    pub fn step_session(
        &mut self,
        session: &mut GenerationSession,
        token: &ResolvedToken,
    ) -> Result<HeadPrediction> {
        self.step_session_with_backend(session, token, &CpuBackend::single_thread())
    }

    /// Advances `session` by a single `token` dispatching through `backend` in `O(1)` time.
    pub fn step_session_with_backend(
        &mut self,
        session: &mut GenerationSession,
        token: &ResolvedToken,
        backend: &dyn ComputeBackend,
    ) -> Result<HeadPrediction> {
        let tracked_ctx = session.context_tracker.step(&token.coord);
        let mut tok_with_ctx = *token;
        if tok_with_ctx.context_id == 0 {
            tok_with_ctx.context_id = tracked_ctx;
        }
        let x_t = self.encoder.encode_token(&tok_with_ctx)?;
        let y_t = self.stack.forward_token_with_states(
            &x_t,
            &tok_with_ctx.coord,
            &mut session.states,
            backend,
        )?;
        session.steps_processed += 1;
        self.head.forward_with_backend(&y_t, backend)
    }

    /// Feeds an entire prompt sequence once into `session`, leaving it ready for `O(1)`
    /// single-token continuation steps, and returns the prediction after the final prompt token.
    pub fn feed_prompt_session(
        &mut self,
        session: &mut GenerationSession,
        tokens: &[ResolvedToken],
    ) -> Result<HeadPrediction> {
        self.feed_prompt_session_with_backend(session, tokens, &CpuBackend::single_thread())
    }

    /// Feeds a prompt sequence into `session` through `backend` and returns the final prediction.
    pub fn feed_prompt_session_with_backend(
        &mut self,
        session: &mut GenerationSession,
        tokens: &[ResolvedToken],
        backend: &dyn ComputeBackend,
    ) -> Result<HeadPrediction> {
        if tokens.is_empty() {
            return Err(AxonError::new(ErrorCode::EmptyInput));
        }
        let mut last_pred = None;
        for tok in tokens {
            last_pred = Some(self.step_session_with_backend(session, tok, backend)?);
        }
        last_pred.ok_or_else(|| AxonError::new(ErrorCode::EmptyInput))
    }

    /// Streams tokens incrementally until `eos_token` is emitted (or `max_tokens` is reached
    /// when `Some(limit)` is provided; `None` imposes no output length cap).
    pub fn generate_until_eos(
        &mut self,
        prompt: &[ResolvedToken],
        tokenizer: &mut HybridTokenizer,
        lang: &str,
        eos_token: &str,
        max_tokens: Option<usize>,
    ) -> Result<String> {
        let mut session = self.start_session()?;
        let mut pred = self.feed_prompt_session(&mut session, prompt)?;
        let mut out = String::new();
        let mut generated = 0usize;

        loop {
            if let Some(limit) = max_tokens
                && generated >= limit
            {
                break;
            }
            let decoded = decode_prediction(&pred, tokenizer.lexicon(), lang)?;
            if decoded.term == eos_token {
                break;
            }
            if decoded.leading_space && !out.is_empty() {
                out.push(' ');
            }
            out.push_str(&decoded.term);
            generated += 1;

            let next_tok = tokenizer.tokenize(lang, &decoded.term)?[0];
            pred = self.step_session(&mut session, &next_tok)?;
        }

        Ok(out)
    }
}

/// Metrics returned after one completed [`Trainer::train_step`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrainStepReport {
    /// Optimizer step index (1-based).
    pub step: u64,
    /// Mean combined Squared Hinge + Huber loss across all next-token positions.
    pub mean_loss: f32,
    /// Mean 64-bit Squared Hinge loss component.
    pub mean_bit_loss: f32,
    /// Mean fine-coordinate Huber loss component.
    pub mean_r_loss: f32,
    /// Number of active categories updated in Phase 2 (`|C_batch|`).
    pub active_categories: usize,
    /// Number of active subcategories updated in Phase 2 (`|S_batch|`).
    pub active_subcategories: usize,
}

/// Phase 5 training loop orchestrator owning the [`FactoredOptimizer`] and active
/// [`ActiveBackend`] (CPU, iGPU, or GPU).
#[derive(Debug, Clone)]
pub struct Trainer {
    optimizer: FactoredOptimizer,
    backend: ActiveBackend,
}

impl Trainer {
    /// Creates a [`Trainer`] that automatically selects [`ActiveBackend::DiscreteGpu`],
    /// [`ActiveBackend::CpuAndIgpu`], or [`ActiveBackend::Cpu`] based on host hardware,
    /// using `train_cfg.max_threads` for host CPU worker threads.
    pub fn new(model_cfg: &ModelConfig, train_cfg: TrainConfig) -> Result<Self> {
        let hw = HardwareDetector::new().detect_system();
        let backend = ActiveBackend::from_hardware(&hw, train_cfg.max_threads);
        Self::with_backend(model_cfg, train_cfg, backend)
    }

    /// Creates a [`Trainer`] bound explicitly to the caller-chosen [`ActiveBackend`].
    pub fn with_backend(
        model_cfg: &ModelConfig,
        train_cfg: TrainConfig,
        backend: ActiveBackend,
    ) -> Result<Self> {
        let optimizer = FactoredOptimizer::new(model_cfg, train_cfg)?;
        Ok(Self { optimizer, backend })
    }

    /// Returns a read-only reference to the underlying [`FactoredOptimizer`].
    pub fn optimizer(&self) -> &FactoredOptimizer {
        &self.optimizer
    }

    /// Returns the active [`ActiveBackend`] used to execute training steps.
    pub fn backend(&self) -> &ActiveBackend {
        &self.backend
    }

    /// Returns the current learning rate of the underlying [`FactoredOptimizer`].
    pub const fn learning_rate(&self) -> f32 {
        self.optimizer.learning_rate()
    }

    /// Updates the learning rate in place while preserving accumulated factored variance
    /// state across training stages or schedules.
    pub fn set_learning_rate(&mut self, learning_rate: f32) -> Result<()> {
        self.optimizer.set_learning_rate(learning_rate)
    }

    /// Executes one full next-token training step over `tokens` (`len >= 2`) dispatched
    /// through the active [`ActiveBackend`] (CPU, iGPU, or GPU).
    pub fn train_step(
        &mut self,
        model: &mut AxonModel,
        tokens: &[ResolvedToken],
    ) -> Result<TrainStepReport> {
        self.train_batch(model, &[tokens])
    }

    /// Accumulates exact next-token gradients across a slice of sequences in `O(1)` memory
    /// relative to batch size and applies one factored optimizer step.
    ///
    /// Returns [`ErrorCode::EmptySequence`] if `batch` is empty or any sequence has `< 2` tokens.
    pub fn train_batch(
        &mut self,
        model: &mut AxonModel,
        batch: &[&[ResolvedToken]],
    ) -> Result<TrainStepReport> {
        if batch.is_empty() {
            return Err(AxonError::new(ErrorCode::EmptySequence));
        }

        let mut total_preds = 0usize;
        for seq in batch {
            if seq.len() < 2 {
                return Err(AxonError::new(ErrorCode::EmptySequence));
            }
            total_preds += seq.len() - 1;
        }

        let inv_n = 1.0 / (total_preds as f32);
        let dim = model.config.model_dim();
        let half_dim = model.config.half_dim();
        let rank = model.config.rank;
        let num_layers = model.config.num_layers;

        let mut acc_head = HeadGrads::zeros(dim);
        let mut acc_layers: Vec<LayerGrads> = (0..num_layers)
            .map(|_| LayerGrads::zeros(half_dim, rank))
            .collect();
        let mut acc_mod = ModulationGrads::new(dim)?;

        let mut batch_xs = Vec::with_capacity(batch.len());
        for &tokens in batch {
            batch_xs.push(model.encoder.encode_sequence(tokens)?);
        }

        let (batch_final_ys, batch_traces) =
            model
                .stack
                .forward_batch_with_backend(&batch_xs, batch, &self.backend)?;

        let mut ys_flat = Vec::with_capacity(total_preds * dim);
        let mut head_targets = Vec::with_capacity(total_preds);
        for (&tokens, final_ys) in batch.iter().zip(batch_final_ys.iter()) {
            let pred_count = tokens.len() - 1;
            for t in 0..pred_count {
                ys_flat.extend_from_slice(&final_ys[t]);
                let target_tok = &tokens[t + 1];
                head_targets.push((&target_tok.coord, target_tok.leading_space));
            }
        }

        let (total_loss, total_bit_loss, total_r_loss, d_ys_flat) =
            model.head.loss_and_backward_batch_with_space_and_backend(
                &ys_flat,
                &head_targets,
                &mut acc_head,
                &self.backend,
            )?;

        let mut batch_dys = Vec::with_capacity(batch.len());
        let mut dy_offset = 0usize;
        for &tokens in batch {
            let seq_len = tokens.len();
            let pred_count = seq_len - 1;
            let mut d_ys = vec![vec![0.0f32; dim]; seq_len];
            for dy_slot in d_ys.iter_mut().take(pred_count) {
                let src = &d_ys_flat[dy_offset..dy_offset + dim];
                for (dst, &val) in dy_slot.iter_mut().zip(src.iter()) {
                    *dst = val * inv_n;
                }
                dy_offset += dim;
            }
            batch_dys.push(d_ys);
        }

        let (batch_d_xs, batch_layer_grads) = backward_stack_batch_with_backend(
            &model.stack,
            &batch_final_ys,
            &batch_dys,
            &batch_traces,
            model.config.k_max,
            &self.backend,
        )?;

        for (acc, layer_g) in acc_layers.iter_mut().zip(batch_layer_grads.iter()) {
            acc.add_scaled(layer_g, 1.0)?;
        }

        for (&tokens, d_xs) in batch.iter().zip(batch_d_xs.iter()) {
            let seq_mod_grads = model.encoder.backward_sequence(tokens, d_xs)?;
            acc_mod.add_scaled(&seq_mod_grads, 1.0)?;
        }

        scale_head_grads(&mut acc_head, inv_n);

        let active_categories = acc_mod.d_gamma().len();
        let active_subcategories = acc_mod.d_beta().len();

        self.optimizer.step(
            model.encoder.modulation_mut(),
            &mut model.stack,
            model.head.projection_mut(),
            &acc_mod,
            &acc_layers,
            &acc_head,
        )?;
        self.backend.invalidate_cache();

        Ok(TrainStepReport {
            step: self.optimizer.step_count(),
            mean_loss: total_loss * inv_n,
            mean_bit_loss: total_bit_loss * inv_n,
            mean_r_loss: total_r_loss * inv_n,
            active_categories,
            active_subcategories,
        })
    }
}

fn scale_head_grads(grads: &mut HeadGrads, scale: f32) {
    for v in &mut grads.d_w_mix {
        *v *= scale;
    }
    for v in &mut grads.d_b_mix {
        *v *= scale;
    }
    for v in &mut grads.d_w_mix2 {
        *v *= scale;
    }
    for v in &mut grads.d_b_mix2 {
        *v *= scale;
    }
    for v in &mut grads.d_w_bit {
        *v *= scale;
    }
    for v in &mut grads.d_d_bit {
        *v *= scale;
    }
    for v in &mut grads.d_w_r {
        *v *= scale;
    }
    grads.d_d_r *= scale;
    for v in &mut grads.d_w_space {
        *v *= scale;
    }
    grads.d_d_space *= scale;
}
