//! Sparse `AND + POPCNT` convex context reader over the static `K_max` slot buffer.
//!
//! Implements Section 3.3 of the `axonr` mathematical specification:
//!
//! ```text
//! Z_ctx = 1 + sum_{k=1..K_max} I(E_k > 0) * w_{t,k}
//! ctx_t = (1 / Z_ctx) * (g_hat_{t-1} + sum_{k=1..K_max} I(E_k > 0) * w_{t,k} * M_hat_{t-1}[k])
//! ```
//!
//! Because all weights are non-negative and sum to `1`, `ctx_t` is mathematically
//! guaranteed to remain strictly within `[-1.0, 1.0]^{d_h}` with zero `softmax` and
//! zero `LayerNorm`.

use crate::error::{AxonError, ErrorCode, Result};
use crate::layer::state::{CategorySlot, LayerState};
use crate::tensor::dequantize_i16;
use crate::tokenizer::SenseCoord;

/// Computes the sparse routing affinity `w_{t,k}` in `[0.0, 1.0]` between token `sense`
/// and a category slot using the 1-cycle `AND + POPCNT` short-circuit rule.
#[inline]
pub fn slot_affinity(sense: &SenseCoord, slot: &CategorySlot, lambda: f32) -> f32 {
    if !slot.is_active() {
        return 0.0;
    }

    if slot.category == sense.category {
        return 1.0;
    }

    let inter = sense.bitmask & slot.bitmask;
    if inter == 0 {
        return 0.0;
    }

    let union = sense.bitmask | slot.bitmask;
    lambda * (inter.count_ones() as f32 / union.count_ones() as f32)
}

/// Reads the normalized convex context vector `ctx_t` into `out_ctx` (length `d_h`),
/// routing slots solely by category/bitmask `slot_affinity`.
pub fn read_context(
    state: &LayerState,
    sense: &SenseCoord,
    lambda: f32,
    out_ctx: &mut [f32],
) -> Result<(f32, Vec<(usize, f32)>)> {
    read_context_inner(state, sense, None, lambda, out_ctx)
}

/// Reads the normalized convex context vector `ctx_t` into `out_ctx` (length `d_h`),
/// combining 1-cycle `AND + POPCNT` category affinity with content-based slot gating
/// between `x2` (the layer's current representation) and `M_hat[k]`.
pub fn read_context_with_content(
    state: &LayerState,
    sense: &SenseCoord,
    x2: &[f32],
    lambda: f32,
    out_ctx: &mut [f32],
) -> Result<(f32, Vec<(usize, f32)>)> {
    if x2.len() != state.half_dim() {
        return Err(AxonError::new(ErrorCode::DimensionMismatch));
    }
    read_context_inner(state, sense, Some(x2), lambda, out_ctx)
}

const MAX_READ_SLOTS: usize = 4;

fn read_context_inner(
    state: &LayerState,
    sense: &SenseCoord,
    x2_opt: Option<&[f32]>,
    lambda: f32,
    out_ctx: &mut [f32],
) -> Result<(f32, Vec<(usize, f32)>)> {
    let half_dim = state.half_dim();
    if out_ctx.len() != half_dim {
        return Err(AxonError::new(ErrorCode::DimensionMismatch));
    }

    let global = state.global();
    for j in 0..half_dim {
        out_ctx[j] = dequantize_i16(global[j]);
    }

    let mut candidates: Vec<(usize, f32)> = Vec::new();
    let x2_norm = x2_opt
        .map(|x2| x2.iter().map(|v| v * v).sum::<f32>().sqrt())
        .unwrap_or(0.0);

    for (k, slot) in state.populated_slots().iter().enumerate() {
        let base_w = slot_affinity(sense, slot, lambda);
        if base_w > 0.0 {
            let w = if let Some(x2) = x2_opt {
                let mut dot = 0.0f32;
                let mut slot_sq = 0.0f32;
                for (&x2_j, &slot_q) in x2.iter().zip(slot.state.iter()).take(half_dim) {
                    let s = dequantize_i16(slot_q);
                    dot += x2_j * s;
                    slot_sq += s * s;
                }
                let denom = x2_norm * slot_sq.sqrt() + 1e-6;
                let cos_sim = (dot / denom).clamp(-1.0, 1.0);
                let gate = 0.5 + 0.5 * cos_sim;
                base_w * gate * gate
            } else {
                base_w
            };
            candidates.push((k, w));
        }
    }

    if x2_opt.is_some() && candidates.len() > MAX_READ_SLOTS {
        candidates.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        candidates.truncate(MAX_READ_SLOTS);
    }

    let mut z_ctx = 1.0f32;
    let slots = state.slots();
    for &(k, w) in &candidates {
        z_ctx += w;
        for (out_j, &slot_q) in out_ctx.iter_mut().zip(slots[k].state.iter()).take(half_dim) {
            *out_j += w * dequantize_i16(slot_q);
        }
    }

    let inv_z = 1.0 / z_ctx;
    for val in out_ctx.iter_mut() {
        *val = (*val * inv_z).clamp(-1.0, 1.0);
    }

    Ok((z_ctx, candidates))
}
