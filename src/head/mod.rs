//! Phase 4: Compact 65-D output head, exponential-free hybrid loss (Squared Hinge + Huber),
//! and microsecond `POPCNT` + binary search decoding with direct multilingual translation.

pub mod decode;
pub mod loss;
pub mod projection;

use crate::backend::{ComputeBackend, CpuBackend};
use crate::config::ModelConfig;
use crate::error::{AxonError, ErrorCode, Result};
use crate::BITMASK_BITS;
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

    /// Computes `count` batched 66-D coordinate predictions over flattened `ys_flat`
    /// (`count * dim`) dispatching through `backend`.
    pub fn forward_batch_with_backend(
        &self,
        ys_flat: &[f32],
        count: usize,
        backend: &dyn ComputeBackend,
    ) -> Result<Vec<HeadPrediction>> {
        if count == 0 {
            return Ok(Vec::new());
        }
        let (preds, _) = self.projection.forward_batch_with_cache(ys_flat, count, backend)?;
        Ok(preds)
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

    /// Runs batched forward projection, full 66-D hybrid loss, and backward projection
    /// over `targets.len()` flattened output states `ys_flat` (`targets.len() * dim`),
    /// returning `(sum_total_loss, sum_bit_loss, sum_r_loss, d_ys_flat)`.
    pub fn loss_and_backward_batch_with_space_and_backend(
        &self,
        ys_flat: &[f32],
        targets: &[(&crate::tokenizer::SenseCoord, bool)],
        grads: &mut HeadGrads,
        backend: &dyn ComputeBackend,
    ) -> Result<(f32, f32, f32, Vec<f32>)> {
        let count = targets.len();
        if count == 0 {
            return Ok((0.0, 0.0, 0.0, Vec::new()));
        }
        let (preds, cache) = self
            .projection
            .forward_batch_with_cache(ys_flat, count, backend)?;

        let mut total_loss = 0.0f32;
        let mut total_bit_loss = 0.0f32;
        let mut total_r_loss = 0.0f32;
        let mut d_p_bit_flat = vec![0.0f32; count * BITMASK_BITS];
        let mut d_p_r = vec![0.0f32; count];
        let mut d_p_space = vec![0.0f32; count];

        let (bit_chunks, _) = d_p_bit_flat.as_chunks_mut::<BITMASK_BITS>();
        for (n, ((pred, (target, target_space)), bit_dst)) in preds
            .iter()
            .zip(targets.iter().copied())
            .zip(bit_chunks.iter_mut())
            .enumerate()
        {
            let loss_out = hybrid_loss_with_space(
                pred,
                target,
                target_space,
                self.lambda,
                self.huber_delta,
            )?;
            total_loss += loss_out.total;
            total_bit_loss += loss_out.bit_loss;
            total_r_loss += loss_out.r_loss;
            bit_dst.copy_from_slice(&loss_out.d_p_bit);
            d_p_r[n] = loss_out.d_p_r;
            d_p_space[n] = loss_out.d_p_space;
        }

        let dy_flat = self.projection.backward_batch_with_cache(
            ys_flat,
            &cache,
            &d_p_bit_flat,
            &d_p_r,
            &d_p_space,
            grads,
            backend,
        )?;
        Ok((total_loss, total_bit_loss, total_r_loss, dy_flat))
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
