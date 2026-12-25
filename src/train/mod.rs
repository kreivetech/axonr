//! Phase 5: End-to-end training orchestrator uniting Phase 2 tensor synthesis,
//! Phase 3 reversible sparse categorical layers, Phase 4 65-D output head,
//! exact full-sequence reverse scan backward, and the factored adaptive optimizer.

pub mod backward;
pub mod optimizer;

use crate::config::{ModelConfig, TrainConfig};
use crate::error::{AxonError, ErrorCode, Result};
use crate::head::{DecodedPrediction, HeadGrads, HeadPrediction, OutputHead};
use crate::layer::LayerStack;
use crate::tensor::InitialTensorEncoder;
use crate::tokenizer::{Lexicon, ResolvedToken};

pub use backward::backward_stack;
pub use optimizer::{FactoredMatrixState, FactoredOptimizer, VectorRmsState};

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
        config: ModelConfig,
        initial_categories: usize,
        initial_subcategories: usize,
        seed: u64,
    ) -> Result<Self> {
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

    /// Returns the validated [`ModelConfig`].
    pub const fn config(&self) -> &ModelConfig {
        &self.config
    }

    /// Returns a read-only reference to the Phase 2 [`InitialTensorEncoder`].
    pub fn encoder(&self) -> &InitialTensorEncoder {
        &self.encoder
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

    /// Runs inference over `tokens` and predicts the 65-D coordinate of the next token.
    pub fn predict_next(&mut self, tokens: &[ResolvedToken]) -> Result<HeadPrediction> {
        if tokens.is_empty() {
            return Err(AxonError::new(ErrorCode::EmptyInput));
        }
        let xs = self.encoder.encode_sequence(tokens)?;
        let (ys, _) = self.stack.forward_sequence(&xs, tokens)?;
        let last_y = ys
            .last()
            .ok_or_else(|| AxonError::new(ErrorCode::EmptyInput))?;
        self.head.forward(last_y)
    }

    /// Runs inference over `tokens` and decodes the next token directly into `target_lang`.
    pub fn decode_next(
        &mut self,
        tokens: &[ResolvedToken],
        lexicon: &Lexicon,
        target_lang: &str,
    ) -> Result<DecodedPrediction> {
        let pred = self.predict_next(tokens)?;
        self.head.decode(&pred, lexicon, target_lang)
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

/// Phase 5 training loop orchestrator owning the [`FactoredOptimizer`].
#[derive(Debug, Clone)]
pub struct Trainer {
    optimizer: FactoredOptimizer,
}

impl Trainer {
    /// Creates a new [`Trainer`] configured for `model_cfg` and `train_cfg`.
    pub fn new(model_cfg: &ModelConfig, train_cfg: TrainConfig) -> Result<Self> {
        let optimizer = FactoredOptimizer::new(model_cfg, train_cfg)?;
        Ok(Self { optimizer })
    }

    /// Returns a read-only reference to the underlying [`FactoredOptimizer`].
    pub fn optimizer(&self) -> &FactoredOptimizer {
        &self.optimizer
    }

    /// Executes one full next-token training step over `tokens` (`len >= 2`):
    /// 1. Phase 2 dynamic tensor encoding (`encode_sequence`)
    /// 2. Phase 3 reversible forward stack (`forward_sequence`)
    /// 3. Phase 4 65-D output projection and Squared Hinge + Huber loss for `t = 0..T-1`
    /// 4. Phase 5 exact layer reversal + full-sequence linear reverse scan (`backward_stack`)
    /// 5. Phase 2 zero-activation sparse backward (`backward_sequence`)
    /// 6. Factored `O(m + n)` and Active-Only parameter update.
    pub fn train_step(
        &mut self,
        model: &mut AxonModel,
        tokens: &[ResolvedToken],
    ) -> Result<TrainStepReport> {
        if tokens.len() < 2 {
            return Err(AxonError::new(ErrorCode::EmptySequence));
        }

        let seq_len = tokens.len();
        let pred_count = seq_len - 1;
        let inv_n = 1.0 / (pred_count as f32);
        let dim = model.config.model_dim();

        let xs = model.encoder.encode_sequence(tokens)?;
        let (final_ys, traces) = model.stack.forward_sequence(&xs, tokens)?;

        let mut head_grads = HeadGrads::zeros(dim);
        let mut d_ys = vec![vec![0.0f32; dim]; seq_len];
        let mut total_loss = 0.0f32;
        let mut total_bit_loss = 0.0f32;
        let mut total_r_loss = 0.0f32;

        for t in 0..pred_count {
            let target = &tokens[t + 1].coord;
            let (loss_out, mut dy_t) =
                model
                    .head
                    .loss_and_backward(&final_ys[t], target, &mut head_grads)?;
            total_loss += loss_out.total;
            total_bit_loss += loss_out.bit_loss;
            total_r_loss += loss_out.r_loss;
            for v in &mut dy_t {
                *v *= inv_n;
            }
            d_ys[t] = dy_t;
        }

        scale_head_grads(&mut head_grads, inv_n);

        let (d_xs, layer_grads) = backward_stack(
            &model.stack,
            &final_ys,
            &d_ys,
            &traces,
            model.config.k_max,
        )?;

        let mod_grads = model.encoder.backward_sequence(tokens, &d_xs)?;
        let active_categories = mod_grads.d_gamma().len();
        let active_subcategories = mod_grads.d_beta().len();

        self.optimizer.step(
            model.encoder.modulation_mut(),
            &mut model.stack,
            model.head.projection_mut(),
            &mod_grads,
            &layer_grads,
            &head_grads,
        )?;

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
}
