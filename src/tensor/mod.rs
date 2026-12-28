//! Phase 2: Initial tensor generation via analytical synthesis (`u64` bipolar unpack
//! plus Chebyshev polynomial basis), bounded `h_t` base-tensor pointer caching, and
//! dynamic per-category/per-subcategory affine micro-modulation, with zero vocabulary
//! embedding table and zero saved activations.

pub mod modulation;
pub mod quant;
pub mod synthesis;

use std::collections::HashMap;

use crate::backend::hardware::dynamic_cache_entry_budget;
use crate::config::{BITMASK_BITS, ModelConfig};
use crate::error::{AxonError, ErrorCode, Result};
use crate::tokenizer::{ResolvedToken, SenseCoord};

pub use modulation::{AffineModulation, ModulationGrads};
pub use quant::{
    I8_INV_SCALE, I8_SCALE, I16_INV_SCALE, I16_SCALE, dequantize_i8, dequantize_i16,
    dequantize_slice_i8, dequantize_slice_i16, quantize_i8, quantize_i16, quantize_slice_i8,
    quantize_slice_i16,
};
pub use synthesis::{
    chebyshev_basis, synthesize_base, synthesize_base_into, unpack_bitmask_bipolar,
};

/// High-level Phase 2 orchestrator transforming Phase 1 [`ResolvedToken`] sequences
/// into initial model tensors `X` of shape `(T, d)` and computing sparse gradients
/// without storing intermediate activations.
///
/// Maintains a dynamic `O(1)` base-tensor cache (`h_t`) keyed by `(bitmask, r_bits)` so
/// repeated tokens (such as whitespace, punctuation, and frequent words) never recompute
/// bipolar unpacking or Chebyshev polynomials, sized automatically from available host RAM.
#[derive(Debug, Clone)]
pub struct InitialTensorEncoder {
    modulation: AffineModulation,
    base_cache: HashMap<(u64, u32), Vec<f32>>,
    max_base_cache_entries: usize,
}

impl InitialTensorEncoder {
    /// Creates an encoder configured from `config` and initial dynamic counts `|C|`, `|S|`.
    pub fn new(
        config: &ModelConfig,
        initial_categories: usize,
        initial_subcategories: usize,
    ) -> Result<Self> {
        config.validate()?;
        let dim = config.model_dim();
        let modulation =
            AffineModulation::new(dim, initial_categories, initial_subcategories)?;
        Ok(Self {
            modulation,
            base_cache: HashMap::new(),
            max_base_cache_entries: dynamic_cache_entry_budget(dim * 4 + 64),
        })
    }

    /// Reconstructs an encoder directly from a pre-loaded [`AffineModulation`].
    pub fn from_modulation(modulation: AffineModulation) -> Self {
        let dim = modulation.dim();
        Self {
            modulation,
            base_cache: HashMap::new(),
            max_base_cache_entries: dynamic_cache_entry_budget(dim * 4 + 64),
        }
    }

    /// Returns a read-only reference to the underlying [`AffineModulation`] parameters.
    pub fn modulation(&self) -> &AffineModulation {
        &self.modulation
    }

    /// Returns a mutable reference to the underlying [`AffineModulation`] parameters.
    pub fn modulation_mut(&mut self) -> &mut AffineModulation {
        &mut self.modulation
    }

    /// Returns the number of cached base tensors `h_t`.
    pub fn base_cache_len(&self) -> usize {
        self.base_cache.len()
    }

    /// Clears the bounded `h_t` base-tensor cache.
    pub fn clear_base_cache(&mut self) {
        self.base_cache.clear();
    }

    /// Encodes a single resolved token into its `d`-dimensional vector `x_t`,
    /// pointing directly to the cached `h_t` base tensor when already synthesized.
    pub fn encode_token(&mut self, token: &ResolvedToken) -> Result<Vec<f32>> {
        let dim = self.modulation.dim();
        let mut x = vec![0.0f32; dim];
        let key = base_cache_key(&token.coord);

        if let Some(cached_base) = self.base_cache.get(&key) {
            if token.context_id != 0 {
                let mut base = cached_base.clone();
                apply_context_to_base(token.context_id, token.context_weight, &mut base)?;
                self.modulation
                    .forward_from_base(&token.coord, &base, &mut x)?;
            } else {
                self.modulation
                    .forward_from_base(&token.coord, cached_base, &mut x)?;
            }
            return Ok(x);
        }

        let mut base = vec![0.0f32; dim];
        synthesize_base_into(&token.coord, &mut base)?;
        if self.base_cache.len() < self.max_base_cache_entries {
            self.base_cache.insert(key, base.clone());
        }
        if token.context_id != 0 {
            apply_context_to_base(token.context_id, token.context_weight, &mut base)?;
        }
        self.modulation
            .forward_from_base(&token.coord, &base, &mut x)?;
        Ok(x)
    }

    /// Encodes a sequence of `T` resolved tokens into `T` vectors of length `d = 64 + K_r`.
    ///
    /// Automatically grows `gamma` and `beta` for any dynamically created Phase 1 categories
    /// or subcategories and reuses cached `h_t` base tensors across repeated tokens.
    pub fn encode_sequence(&mut self, tokens: &[ResolvedToken]) -> Result<Vec<Vec<f32>>> {
        if tokens.is_empty() {
            return Err(AxonError::new(ErrorCode::EmptyInput));
        }

        let mut outputs = Vec::with_capacity(tokens.len());
        for tok in tokens {
            outputs.push(self.encode_token(tok)?);
        }

        Ok(outputs)
    }

    /// Computes sparse active-only gradients `d_gamma` and `d_beta` for a token sequence
    /// given upstream gradients `d_xs`, reusing cached `h_t` entries when available and
    /// recomputing on the fly otherwise (zero saved forward activations).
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
            let key = base_cache_key(&tok.coord);
            if let Some(cached_base) = self.base_cache.get(&key) {
                if tok.context_id != 0 {
                    base_buf.copy_from_slice(cached_base);
                    apply_context_to_base(tok.context_id, tok.context_weight, &mut base_buf)?;
                    grads.accumulate_token_from_base(&tok.coord, &base_buf, dx)?;
                } else {
                    grads.accumulate_token_from_base(&tok.coord, cached_base, dx)?;
                }
            } else {
                synthesize_base_into(&tok.coord, &mut base_buf)?;
                if tok.context_id != 0 {
                    apply_context_to_base(tok.context_id, tok.context_weight, &mut base_buf)?;
                }
                grads.accumulate_token_from_base(&tok.coord, &base_buf, dx)?;
            }
        }

        Ok(grads)
    }
}

#[inline]
fn apply_context_to_base(context_id: u64, context_weight: f32, base: &mut [f32]) -> Result<()> {
    if context_id == 0 || context_weight <= 0.0 || base.len() <= BITMASK_BITS {
        return Ok(());
    }
    // Keep base[0..64] pure for the token's own bitmask; embed all 64 bits of context_id into base[64..].
    for (i, slot) in base[BITMASK_BITS..].iter_mut().enumerate() {
        let bit_sign = if ((context_id >> (i % BITMASK_BITS)) & 1) == 1 {
            1.0f32
        } else {
            -1.0f32
        };
        *slot = (*slot + context_weight * bit_sign).clamp(-1.0, 1.0);
    }
    Ok(())
}

#[inline]
fn base_cache_key(coord: &SenseCoord) -> (u64, u32) {
    (coord.bitmask, coord.coord.to_bits())
}
