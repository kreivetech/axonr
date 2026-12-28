//! Phase 4: Compact 65-D output head, exponential-free hybrid loss (Squared Hinge + Huber),
//! and microsecond `POPCNT` + binary search decoding with direct multilingual translation.

pub mod decode;
pub mod loss;
pub mod projection;

use crate::backend::{ComputeBackend, CpuBackend};
use crate::config::ModelConfig;
use crate::error::{AxonError, ErrorCode, Result};
use crate::tokenizer::{Lexicon, SenseCoord};

pub use decode::{
    DecodeOptions, DecodedPrediction, binarize_logits, bipolar_margin_score, decode_prediction,
    decode_prediction_with_options,
};
pub use loss::{LossOutput, R_LOSS_SCALE, SPACE_LOSS_WEIGHT, hybrid_loss, hybrid_loss_with_space};
pub use projection::{CrossHead, HeadGrads, HeadPrediction};

/// High-level Phase 4 orchestrator wrapping [`CrossHead`], hybrid loss hyperparameters,
/// and direct lexical decoding.
#[derive(Debug, Clone)]
pub struct OutputHead {
    projection: CrossHead,
    lambda: f32,
    huber_delta: f32,
}

impl OutputHead {
    /// Creates an [`OutputHead`] validated against `config` and deterministically seeded.
    pub fn new(config: &ModelConfig, seed: u64) -> Result<Self> {
        config.validate()?;
        let projection = CrossHead::new(config.model_dim(), seed)?;
        Ok(Self {
            projection,
            lambda: config.lambda,
            huber_delta: config.huber_delta,
        })
    }

    /// Reconstructs an [`OutputHead`] from validated `config` and a pre-loaded [`CrossHead`].
    pub fn from_projection(config: &ModelConfig, projection: CrossHead) -> Result<Self> {
        config.validate()?;
        if projection.dim() != config.model_dim() {
            return Err(AxonError::new(ErrorCode::CheckpointFormatInvalid));
        }
        Ok(Self {
            projection,
            lambda: config.lambda,
            huber_delta: config.huber_delta,
        })
    }

    /// Returns a read-only reference to the underlying 65-D [`CrossHead`].
    pub fn projection(&self) -> &CrossHead {
        &self.projection
    }

    /// Returns a mutable reference to the underlying 65-D [`CrossHead`].
    pub fn projection_mut(&mut self) -> &mut CrossHead {
        &mut self.projection
    }

    /// Computes the 65-D coordinate prediction from final layer output `y_t` on CPU.
    pub fn forward(&self, y: &[f32]) -> Result<HeadPrediction> {
        self.forward_with_backend(y, &CpuBackend::single_thread())
    }

    /// Computes the 65-D coordinate prediction dispatching through `backend`.
    pub fn forward_with_backend(
        &self,
        y: &[f32],
        backend: &dyn ComputeBackend,
    ) -> Result<HeadPrediction> {
        self.projection.forward_with_backend(y, backend)
    }

    /// Runs forward projection, computes hybrid Squared Hinge + Huber loss against `target`,
    /// accumulates parameter gradients into `grads`, and returns `(LossOutput, dy_t)` on CPU.
    pub fn loss_and_backward(
        &self,
        y: &[f32],
        target: &SenseCoord,
        grads: &mut HeadGrads,
    ) -> Result<(LossOutput, Vec<f32>)> {
        self.loss_and_backward_with_backend(y, target, grads, &CpuBackend::single_thread())
    }

    /// Runs forward projection, hybrid loss, and backward projection dispatching through `backend`.
    pub fn loss_and_backward_with_backend(
        &self,
        y: &[f32],
        target: &SenseCoord,
        grads: &mut HeadGrads,
        backend: &dyn ComputeBackend,
    ) -> Result<(LossOutput, Vec<f32>)> {
        let pred = self.projection.forward_with_backend(y, backend)?;
        let loss_out = hybrid_loss(&pred, target, self.lambda, self.huber_delta)?;
        let dy = self.projection.backward_with_space_and_backend(
            y,
            &loss_out.d_p_bit,
            loss_out.d_p_r,
            loss_out.d_p_space,
            grads,
            backend,
        )?;
        Ok((loss_out, dy))
    }

    /// Runs forward projection, full 66-D hybrid loss (including structural `leading_space`),
    /// and backward projection dispatching through `backend`.
    pub fn loss_and_backward_with_space_and_backend(
        &self,
        y: &[f32],
        target: &SenseCoord,
        target_leading_space: bool,
        grads: &mut HeadGrads,
        backend: &dyn ComputeBackend,
    ) -> Result<(LossOutput, Vec<f32>)> {
        let pred = self.projection.forward_with_backend(y, backend)?;
        let loss_out = hybrid_loss_with_space(
            &pred,
            target,
            target_leading_space,
            self.lambda,
            self.huber_delta,
        )?;
        let dy = self.projection.backward_with_space_and_backend(
            y,
            &loss_out.d_p_bit,
            loss_out.d_p_r,
            loss_out.d_p_space,
            grads,
            backend,
        )?;
        Ok((loss_out, dy))
    }

    /// Decodes a 65-D prediction directly into the closest word or symbol in `target_lang`.
    pub fn decode(
        &self,
        prediction: &HeadPrediction,
        lexicon: &Lexicon,
        target_lang: &str,
    ) -> Result<DecodedPrediction> {
        let opts = DecodeOptions {
            lambda: self.lambda,
            ..DecodeOptions::default()
        };
        decode_prediction_with_options(prediction, lexicon, target_lang, &[], &opts)
    }

    /// Decodes a 65-D prediction using explicit [`DecodeOptions`] and `recent_terms`
    /// for exponential-free linear repetition damping.
    pub fn decode_with_options(
        &self,
        prediction: &HeadPrediction,
        lexicon: &Lexicon,
        target_lang: &str,
        recent_terms: &[&str],
        options: &DecodeOptions,
    ) -> Result<DecodedPrediction> {
        decode_prediction_with_options(prediction, lexicon, target_lang, recent_terms, options)
    }
}
