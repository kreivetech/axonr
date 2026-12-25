//! Dynamic per-category and per-subcategory affine micro-modulation (`gamma`, `beta`)
//! and zero-activation sparse backward accumulation.
//!
//! Implements Section 2.2 (step 4) and Section 2.3 of the `axonr` specification:
//!
//! ```text
//! x_t = gamma_{c_t} * h_t + beta_{s_t}
//! d_gamma_c += dx_t * h_t
//! d_beta_s  += dx_t
//! ```
//!
//! New categories and subcategories created dynamically in Phase 1 are initialized
//! automatically to `(1_d, 0_d)` so `x_t^(0) = h_t` preserves geometry from step zero.

use std::collections::HashMap;

use crate::config::BITMASK_BITS;
use crate::error::{AxonError, ErrorCode, Result};
use crate::tensor::synthesis::synthesize_base_into;
use crate::tokenizer::SenseCoord;

/// Sparse active-only gradients for [`AffineModulation`].
///
/// Only categories and subcategories actually encountered in the current batch
/// receive entries, enabling active-only updates in Phase 5.
#[derive(Debug, Clone)]
pub struct ModulationGrads {
    dim: usize,
    d_gamma: HashMap<u16, Vec<f32>>,
    d_beta: HashMap<u16, Vec<f32>>,
}

impl ModulationGrads {
    /// Creates an empty sparse gradient accumulator for tensors of width `dim`.
    pub fn new(dim: usize) -> Result<Self> {
        if dim <= BITMASK_BITS {
            return Err(AxonError::new(ErrorCode::InvalidModelDimension));
        }

        Ok(Self {
            dim,
            d_gamma: HashMap::new(),
            d_beta: HashMap::new(),
        })
    }

    /// Returns the hidden dimension `d`.
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Returns active category gradients keyed by category id `c`.
    pub fn d_gamma(&self) -> &HashMap<u16, Vec<f32>> {
        &self.d_gamma
    }

    /// Returns active subcategory gradients keyed by subcategory id `s`.
    pub fn d_beta(&self) -> &HashMap<u16, Vec<f32>> {
        &self.d_beta
    }

    /// Clears all accumulated gradients while keeping allocated map capacity.
    pub fn clear(&mut self) {
        self.d_gamma.clear();
        self.d_beta.clear();
    }

    /// Merges `scale * other` into this sparse active-only gradient accumulator.
    pub fn add_scaled(&mut self, other: &Self, scale: f32) -> Result<()> {
        if self.dim != other.dim {
            return Err(AxonError::new(ErrorCode::DimensionMismatch));
        }
        for (&cat_id, src) in &other.d_gamma {
            let dst = self
                .d_gamma
                .entry(cat_id)
                .or_insert_with(|| vec![0.0f32; self.dim]);
            for (d, &s) in dst.iter_mut().zip(src.iter()) {
                *d += s * scale;
            }
        }
        for (&sub_id, src) in &other.d_beta {
            let dst = self
                .d_beta
                .entry(sub_id)
                .or_insert_with(|| vec![0.0f32; self.dim]);
            for (d, &s) in dst.iter_mut().zip(src.iter()) {
                *d += s * scale;
            }
        }
        Ok(())
    }

    /// Accumulates `d_gamma[c] += dx * h` and `d_beta[s] += dx` using zero saved
    /// forward activations (`h` is recomputed in place from `sense`).
    pub fn accumulate_token(
        &mut self,
        sense: &SenseCoord,
        dx: &[f32],
        base_buf: &mut [f32],
    ) -> Result<()> {
        if dx.len() != self.dim || base_buf.len() != self.dim {
            return Err(AxonError::new(ErrorCode::DimensionMismatch));
        }

        synthesize_base_into(sense, base_buf)?;
        self.accumulate_token_from_base(sense, base_buf, dx)
    }

    /// Accumulates `d_gamma[c] += dx * h` and `d_beta[s] += dx` directly from a pre-synthesized
    /// cached base tensor `base` (`h_t`), avoiding redundant Chebyshev recomputation.
    pub fn accumulate_token_from_base(
        &mut self,
        sense: &SenseCoord,
        base: &[f32],
        dx: &[f32],
    ) -> Result<()> {
        if dx.len() != self.dim || base.len() != self.dim {
            return Err(AxonError::new(ErrorCode::DimensionMismatch));
        }

        let g_row = self
            .d_gamma
            .entry(sense.category)
            .or_insert_with(|| vec![0.0f32; self.dim]);
        let b_row = self
            .d_beta
            .entry(sense.subcategory)
            .or_insert_with(|| vec![0.0f32; self.dim]);

        for j in 0..self.dim {
            g_row[j] += dx[j] * base[j];
            b_row[j] += dx[j];
        }

        Ok(())
    }
}

/// Dynamic affine micro-modulation tables indexed by category `c` (`gamma`)
/// and subcategory `s` (`beta`).
#[derive(Debug, Clone)]
pub struct AffineModulation {
    dim: usize,
    num_categories: usize,
    num_subcategories: usize,
    gamma: Vec<f32>,
    beta: Vec<f32>,
}

impl AffineModulation {
    /// Creates dynamic modulation tables with geometry-preserving initialization
    /// (`gamma = 1.0`, `beta = 0.0`).
    pub fn new(
        dim: usize,
        initial_categories: usize,
        initial_subcategories: usize,
    ) -> Result<Self> {
        if dim <= BITMASK_BITS {
            return Err(AxonError::new(ErrorCode::InvalidModelDimension));
        }

        Ok(Self {
            dim,
            num_categories: initial_categories,
            num_subcategories: initial_subcategories,
            gamma: vec![1.0f32; initial_categories * dim],
            beta: vec![0.0f32; initial_subcategories * dim],
        })
    }

    /// Returns the hidden dimension `d`.
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Returns the number of allocated category rows `|C|`.
    pub const fn num_categories(&self) -> usize {
        self.num_categories
    }

    /// Returns the number of allocated subcategory rows `|S|`.
    pub const fn num_subcategories(&self) -> usize {
        self.num_subcategories
    }

    /// Returns total parameter memory in bytes for `bytes_per_param` storage width.
    pub const fn parameter_bytes(&self, bytes_per_param: usize) -> usize {
        (self.num_categories + self.num_subcategories) * self.dim * bytes_per_param
    }

    /// Returns the flat row-major `gamma` slice (`|C| * d`).
    pub fn gamma_data(&self) -> &[f32] {
        &self.gamma
    }

    /// Returns the flat row-major `beta` slice (`|S| * d`).
    pub fn beta_data(&self) -> &[f32] {
        &self.beta
    }

    /// Reconstructs an [`AffineModulation`] directly from validated checkpoint weight buffers.
    pub fn from_raw(
        dim: usize,
        num_categories: usize,
        num_subcategories: usize,
        gamma: Vec<f32>,
        beta: Vec<f32>,
    ) -> Result<Self> {
        if dim <= BITMASK_BITS {
            return Err(AxonError::new(ErrorCode::InvalidModelDimension));
        }
        if gamma.len() != num_categories.saturating_mul(dim)
            || beta.len() != num_subcategories.saturating_mul(dim)
        {
            return Err(AxonError::new(ErrorCode::CheckpointFormatInvalid));
        }
        Ok(Self {
            dim,
            num_categories,
            num_subcategories,
            gamma,
            beta,
        })
    }

    /// Dynamically grows `gamma` (filled with `1.0`) and `beta` (filled with `0.0`)
    /// so `category` and `subcategory` are always in bounds.
    pub fn ensure_capacity(&mut self, category: u16, subcategory: u16) {
        let req_cats = usize::from(category) + 1;
        if req_cats > self.num_categories {
            self.gamma.resize(req_cats * self.dim, 1.0f32);
            self.num_categories = req_cats;
        }

        let req_subs = usize::from(subcategory) + 1;
        if req_subs > self.num_subcategories {
            self.beta.resize(req_subs * self.dim, 0.0f32);
            self.num_subcategories = req_subs;
        }
    }

    /// Returns a read-only slice for `gamma[category]`.
    pub fn gamma_row(&self, category: u16) -> Result<&[f32]> {
        let idx = usize::from(category);
        if idx >= self.num_categories {
            return Err(AxonError::new(ErrorCode::ModulationIndexOutOfBounds));
        }
        let start = idx * self.dim;
        Ok(&self.gamma[start..start + self.dim])
    }

    /// Returns a mutable slice for `gamma[category]` (for Phase 5 active-only updates).
    pub fn gamma_row_mut(&mut self, category: u16) -> Result<&mut [f32]> {
        let idx = usize::from(category);
        if idx >= self.num_categories {
            return Err(AxonError::new(ErrorCode::ModulationIndexOutOfBounds));
        }
        let start = idx * self.dim;
        Ok(&mut self.gamma[start..start + self.dim])
    }

    /// Returns a read-only slice for `beta[subcategory]`.
    pub fn beta_row(&self, subcategory: u16) -> Result<&[f32]> {
        let idx = usize::from(subcategory);
        if idx >= self.num_subcategories {
            return Err(AxonError::new(ErrorCode::ModulationIndexOutOfBounds));
        }
        let start = idx * self.dim;
        Ok(&self.beta[start..start + self.dim])
    }

    /// Returns a mutable slice for `beta[subcategory]` (for Phase 5 active-only updates).
    pub fn beta_row_mut(&mut self, subcategory: u16) -> Result<&mut [f32]> {
        let idx = usize::from(subcategory);
        if idx >= self.num_subcategories {
            return Err(AxonError::new(ErrorCode::ModulationIndexOutOfBounds));
        }
        let start = idx * self.dim;
        Ok(&mut self.beta[start..start + self.dim])
    }

    /// Computes `x_t = gamma[c_t] * h_t + beta[s_t]` into `out`, automatically growing
    /// dynamic tables if Phase 1 introduced a new category or subcategory.
    pub fn forward_into(
        &mut self,
        sense: &SenseCoord,
        base_buf: &mut [f32],
        out: &mut [f32],
    ) -> Result<()> {
        self.ensure_capacity(sense.category, sense.subcategory);
        self.forward_read_only(sense, base_buf, out)
    }

    /// Computes `x_t = gamma[c_t] * base + beta[s_t]` directly from a cached `h_t` slice,
    /// automatically growing dynamic tables when needed and skipping `synthesize_base_into`.
    pub fn forward_from_base(
        &mut self,
        sense: &SenseCoord,
        base: &[f32],
        out: &mut [f32],
    ) -> Result<()> {
        if base.len() != self.dim || out.len() != self.dim {
            return Err(AxonError::new(ErrorCode::DimensionMismatch));
        }
        self.ensure_capacity(sense.category, sense.subcategory);
        let gamma = self.gamma_row(sense.category)?;
        let beta = self.beta_row(sense.subcategory)?;

        for j in 0..self.dim {
            out[j] = gamma[j] * base[j] + beta[j];
        }

        Ok(())
    }

    /// Computes `x_t = gamma[c_t] * h_t + beta[s_t]` without mutating table sizes.
    ///
    /// Returns [`ErrorCode::ModulationIndexOutOfBounds`] if `c_t` or `s_t` has not been
    /// allocated yet, or [`ErrorCode::DimensionMismatch`] if buffer lengths differ from `d`.
    pub fn forward_read_only(
        &self,
        sense: &SenseCoord,
        base_buf: &mut [f32],
        out: &mut [f32],
    ) -> Result<()> {
        if base_buf.len() != self.dim || out.len() != self.dim {
            return Err(AxonError::new(ErrorCode::DimensionMismatch));
        }

        synthesize_base_into(sense, base_buf)?;
        let gamma = self.gamma_row(sense.category)?;
        let beta = self.beta_row(sense.subcategory)?;

        for j in 0..self.dim {
            out[j] = gamma[j] * base_buf[j] + beta[j];
        }

        Ok(())
    }
}
