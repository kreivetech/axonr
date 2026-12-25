//! Phase 2: Initial tensor generation via analytical synthesis (`u64` bipolar unpack
//! plus Chebyshev polynomial basis) and dynamic per-category/per-subcategory affine
//! micro-modulation, with zero vocabulary embedding table and zero saved activations.

pub mod modulation;
pub mod quant;
pub mod synthesis;

use crate::config::ModelConfig;
use crate::error::{AxonError, ErrorCode, Result};
use crate::tokenizer::ResolvedToken;

pub use modulation::{AffineModulation, ModulationGrads};
pub use quant::{
    I8_INV_SCALE, I8_SCALE, dequantize_i8, dequantize_slice_i8, quantize_i8, quantize_slice_i8,
};
pub use synthesis::{
    chebyshev_basis, synthesize_base, synthesize_base_into, unpack_bitmask_bipolar,
};

/// High-level Phase 2 orchestrator transforming Phase 1 [`ResolvedToken`] sequences
/// into initial model tensors `X` of shape `(T, d)` and computing sparse gradients
/// without storing intermediate activations.
#[derive(Debug, Clone)]
pub struct InitialTensorEncoder {
    modulation: AffineModulation,
}

impl InitialTensorEncoder {
    /// Creates an encoder configured from `config` and initial dynamic counts `|C|`, `|S|`.
    pub fn new(
        config: &ModelConfig,
        initial_categories: usize,
        initial_subcategories: usize,
    ) -> Result<Self> {
        config.validate()?;
        let modulation =
            AffineModulation::new(config.model_dim(), initial_categories, initial_subcategories)?;
        Ok(Self { modulation })
    }

    /// Reconstructs an encoder directly from a pre-loaded [`AffineModulation`].
    pub const fn from_modulation(modulation: AffineModulation) -> Self {
        Self { modulation }
    }

    /// Returns a read-only reference to the underlying [`AffineModulation`] parameters.
    pub fn modulation(&self) -> &AffineModulation {
        &self.modulation
    }

    /// Returns a mutable reference to the underlying [`AffineModulation`] parameters.
    pub fn modulation_mut(&mut self) -> &mut AffineModulation {
        &mut self.modulation
    }

    /// Encodes a sequence of `T` resolved tokens into `T` vectors of length `d = 64 + K_r`.
    ///
    /// Automatically grows `gamma` and `beta` for any dynamically created Phase 1 categories
    /// or subcategories.
    pub fn encode_sequence(&mut self, tokens: &[ResolvedToken]) -> Result<Vec<Vec<f32>>> {
        if tokens.is_empty() {
            return Err(AxonError::new(ErrorCode::EmptyInput));
        }

        let dim = self.modulation.dim();
        let mut base_buf = vec![0.0f32; dim];
        let mut outputs = Vec::with_capacity(tokens.len());

        for tok in tokens {
            let mut x = vec![0.0f32; dim];
            self.modulation
                .forward_into(&tok.coord, &mut base_buf, &mut x)?;
            outputs.push(x);
        }

        Ok(outputs)
    }

    /// Computes sparse active-only gradients `d_gamma` and `d_beta` for a token sequence
    /// given upstream gradients `d_xs`, recomputing `h_t` on the fly (zero saved activations).
    pub fn backward_sequence(
        &self,
        tokens: &[ResolvedToken],
        d_xs: &[Vec<f32>],
    ) -> Result<ModulationGrads> {
        if tokens.is_empty() {
            return Err(AxonError::new(ErrorCode::EmptyInput));
        }
        if tokens.len() != d_xs.len() {
            return Err(AxonError::new(ErrorCode::DimensionMismatch));
        }

        let dim = self.modulation.dim();
        let mut base_buf = vec![0.0f32; dim];
        let mut grads = ModulationGrads::new(dim)?;

        for (tok, dx) in tokens.iter().zip(d_xs.iter()) {
            grads.accumulate_token(&tok.coord, dx, &mut base_buf)?;
        }

        Ok(grads)
    }
}
