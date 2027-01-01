//! Static `K_max` categorical slot buffer in `i8` with energy decay and absorbed eviction.
//!
//! Implements Sections 3.2 and 3.5 of the `axonr` mathematical specification:
//! - Strictly `O(1)` memory with respect to sequence length `T` (zero dynamic allocation).
//! - Global state `g_t` and category slots `M_t[1..K_max]` quantized in `i8` (`[-127, 127]`).
//! - When full, the lowest-energy slot is absorbed into `g_t` and overwritten in place.

use crate::error::{AxonError, ErrorCode, Result};
use crate::tensor::{I16_INV_SCALE, dequantize_i16, quantize_i16, quantize_slice_i16};
use crate::tokenizer::SenseCoord;

/// A single static category slot inside a layer's `i8` context buffer.
#[derive(Debug, Clone)]
pub struct CategorySlot {
    /// Active category identifier `c_k`.
    pub category: u32,
    /// 64-bit semantic bitmask `b_k` for `AND + POPCNT` affinity.
    pub bitmask: u64,
    /// Recency energy `E_k` in `[0.0, 1.0]` (`0.0` denotes an empty slot).
    pub energy: f32,
    /// Quantized category memory vector `M_t[k]` of length `d_h` in `i16`.
    pub state: Vec<i16>,
    /// Sub-LSB residual error feedback for slow long-context retention (`32k-1M` tokens).
    err: Vec<f32>,
}

impl CategorySlot {
    const fn empty() -> Self {
        Self {
            category: 0,
            bitmask: 0,
            energy: 0.0,
            state: Vec::new(),
            err: Vec::new(),
        }
    }

    fn ensure_allocated(&mut self, half_dim: usize) {
        if self.state.len() != half_dim {
            self.state.resize(half_dim, 0);
            self.err.resize(half_dim, 0.0);
        }
    }

    /// Returns `true` if this slot currently holds an active category.
    #[inline]
    pub fn is_active(&self) -> bool {
        self.energy > 0.0
    }
}

/// Records which branch of Section 3.5 occurred at step `t` for exact Phase 5 reverse scan.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SlotUpdateKind {
    /// Existing category slot `slot_idx` was updated with retention `rho_c`.
    UpdatedExisting { slot_idx: usize },
    /// Empty slot `slot_idx` was allocated with `Q_8(z_t)`.
    AllocatedEmpty { slot_idx: usize },
    /// Lowest-energy slot `slot_idx` was absorbed into `g_t` and overwritten with `Q_8(z_t)`.
    EvictedAndAbsorbed {
        slot_idx: usize,
        evicted_energy: f32,
    },
}

/// Compact per-step trace stored for exact layer reversal and linear reverse scan in Phase 5.
///
/// Stores only quantized `i16` vectors (`ctx_i16`, `prev_g_i16`, `prev_slot_i16`) plus sparse
/// routing metadata (no `f32` intermediate layer inputs `x_t` are ever saved).
#[derive(Debug, Clone)]
pub struct StepTrace {
    /// Quantized convex context `Q_16(ctx_t)` of length `d_h`.
    pub ctx_i16: Vec<i16>,
    /// Normalization denominator `Z_ctx = 1 + sum w_{t,k}`.
    pub z_ctx: f32,
    /// Non-zero `(slot_idx, weight)` pairs that contributed to `ctx_t`.
    pub active_weights: Vec<(usize, f32)>,
    /// Slot update branch executed at step `t`.
    pub slot_update: SlotUpdateKind,
    /// Previous quantized global state `g_{t-1}` (for exact `d_rho_g`).
    pub prev_g_i16: Vec<i16>,
    /// Previous quantized target slot state `M_{t-1}[k]` (for exact `d_rho_c` or eviction).
    pub prev_slot_i16: Vec<i16>,
}

/// Static `O(1)` context state buffer owned by a single reversible layer.
#[derive(Debug, Clone)]
pub struct LayerState {
    half_dim: usize,
    energy_decay: f32,
    high_water: usize,
    global: Vec<i16>,
    global_err: Vec<f32>,
    slots: Vec<CategorySlot>,
}

impl LayerState {
    /// Allocates a fixed-size layer state with `k_max` empty `i16` slots of width `half_dim`.
    pub fn new(half_dim: usize, k_max: usize, energy_decay: f32) -> Result<Self> {
        if half_dim == 0 || k_max == 0 || !energy_decay.is_finite() || !(0.0..1.0).contains(&energy_decay) {
            return Err(AxonError::new(ErrorCode::InvalidLayerState));
        }

        let slots = (0..k_max).map(|_| CategorySlot::empty()).collect();
        Ok(Self {
            half_dim,
            energy_decay,
            high_water: 0,
            global: vec![0i16; half_dim],
            global_err: vec![0.0f32; half_dim],
            slots,
        })
    }

    /// Resets global memory and all touched slots to empty without reallocating memory.
    pub fn reset(&mut self) {
        self.global.fill(0);
        self.global_err.fill(0.0);
        for slot in &mut self.slots[..self.high_water] {
            slot.category = 0;
            slot.bitmask = 0;
            slot.energy = 0.0;
            slot.state.fill(0);
            slot.err.fill(0.0);
        }
        self.high_water = 0;
    }

    /// Returns the half dimension `d_h`.
    pub const fn half_dim(&self) -> usize {
        self.half_dim
    }

    /// Returns the fixed slot budget `K_max`.
    pub fn k_max(&self) -> usize {
        self.slots.len()
    }

    /// Returns the quantized global context vector `g_t` (`i16`).
    pub fn global(&self) -> &[i16] {
        &self.global
    }

    /// Returns the fixed slice of `K_max` category slots.
    pub fn slots(&self) -> &[CategorySlot] {
        &self.slots
    }

    /// Returns the populated prefix `slots[..high_water]`; all slots beyond this prefix
    /// are guaranteed empty (`energy == 0.0`).
    pub fn populated_slots(&self) -> &[CategorySlot] {
        &self.slots[..self.high_water]
    }

    /// Returns exact vector storage footprint in bytes (`(1 + K_max) * d_h * 2` bytes in `i16`).
    pub fn vector_bytes(&self) -> usize {
        (1 + self.slots.len()) * self.half_dim * std::mem::size_of::<i16>()
    }

    /// Updates `g_t` and the category slot buffer in place per Section 3.5.
    ///
    /// Returns `(slot_update_kind, prev_g_i16, prev_slot_i16)` for Phase 5 exact reverse scan.
    pub fn update(
        &mut self,
        sense: &SenseCoord,
        z_t: &[f32],
        rho_c: &[f32],
        rho_g: &[f32],
    ) -> Result<(SlotUpdateKind, Vec<i16>, Vec<i16>)> {
        if z_t.len() != self.half_dim
            || rho_c.len() != self.half_dim
            || rho_g.len() != self.half_dim
        {
            return Err(AxonError::new(ErrorCode::DimensionMismatch));
        }

        let prev_g = self.global.clone();

        for slot in &mut self.slots[..self.high_water] {
            if slot.is_active() {
                slot.energy *= self.energy_decay;
            }
        }

        for j in 0..self.half_dim {
            let g_prev = dequantize_i16(self.global[j]);
            let rg = rho_g[j];
            let next = rg * g_prev + (1.0 - rg) * z_t[j] + self.global_err[j];
            let q = quantize_i16(next.clamp(-1.0, 1.0))?;
            self.global_err[j] = (next - dequantize_i16(q)).clamp(-I16_INV_SCALE, I16_INV_SCALE);
            self.global[j] = q;
        }

        if let Some(idx) = self.find_category_slot(sense.category) {
            let prev_slot = self.slots[idx].state.clone();
            self.update_existing_slot(idx, sense.bitmask, z_t, rho_c)?;
            return Ok((SlotUpdateKind::UpdatedExisting { slot_idx: idx }, prev_g, prev_slot));
        }

        if let Some(idx) = self.find_empty_slot() {
            let prev_slot = vec![0i16; self.half_dim];
            self.write_fresh_slot(idx, sense, z_t)?;
            return Ok((SlotUpdateKind::AllocatedEmpty { slot_idx: idx }, prev_g, prev_slot));
        }

        let evict_idx = self.find_lowest_energy_slot();
        let evicted_energy = self.slots[evict_idx].energy;
        let prev_slot = self.slots[evict_idx].state.clone();

        for (g_slot, &p_slot) in self.global.iter_mut().zip(prev_slot.iter()).take(self.half_dim) {
            let g_curr = dequantize_i16(*g_slot);
            let m_evict = dequantize_i16(p_slot);
            let absorbed = (g_curr + evicted_energy * m_evict).clamp(-1.0, 1.0);
            *g_slot = quantize_i16(absorbed)?;
        }

        self.write_fresh_slot(evict_idx, sense, z_t)?;

        Ok((
            SlotUpdateKind::EvictedAndAbsorbed {
                slot_idx: evict_idx,
                evicted_energy,
            },
            prev_g,
            prev_slot,
        ))
    }

    fn find_category_slot(&self, category: u32) -> Option<usize> {
        self.slots[..self.high_water]
            .iter()
            .position(|slot| slot.is_active() && slot.category == category)
    }

    fn find_empty_slot(&mut self) -> Option<usize> {
        if let Some(idx) = self.slots[..self.high_water]
            .iter()
            .position(|slot| !slot.is_active())
        {
            return Some(idx);
        }
        if self.high_water < self.slots.len() {
            let idx = self.high_water;
            self.high_water += 1;
            return Some(idx);
        }
        None
    }

    fn find_lowest_energy_slot(&self) -> usize {
        let bound = self.high_water.max(1).min(self.slots.len());
        let mut best_idx = 0usize;
        let mut min_energy = self.slots[0].energy;
        for (idx, slot) in self.slots[..bound].iter().enumerate().skip(1) {
            if slot.energy < min_energy {
                min_energy = slot.energy;
                best_idx = idx;
            }
        }
        best_idx
    }

    fn update_existing_slot(
        &mut self,
        idx: usize,
        bitmask: u64,
        z_t: &[f32],
        rho_c: &[f32],
    ) -> Result<()> {
        let half_dim = self.half_dim;
        let slot = &mut self.slots[idx];
        slot.ensure_allocated(half_dim);
        for j in 0..half_dim {
            let m_prev = dequantize_i16(slot.state[j]);
            let rc = rho_c[j];
            let next = rc * m_prev + (1.0 - rc) * z_t[j] + slot.err[j];
            let q = quantize_i16(next.clamp(-1.0, 1.0))?;
            slot.err[j] = (next - dequantize_i16(q)).clamp(-I16_INV_SCALE, I16_INV_SCALE);
            slot.state[j] = q;
        }
        slot.bitmask = bitmask;
        slot.energy = 1.0;
        Ok(())
    }

    fn write_fresh_slot(&mut self, idx: usize, sense: &SenseCoord, z_t: &[f32]) -> Result<()> {
        let half_dim = self.half_dim;
        if idx >= self.high_water {
            self.high_water = idx + 1;
        }
        let slot = &mut self.slots[idx];
        slot.ensure_allocated(half_dim);
        slot.category = sense.category;
        slot.bitmask = sense.bitmask;
        slot.energy = 1.0;
        slot.err.fill(0.0);
        quantize_slice_i16(z_t, &mut slot.state)
    }
}
