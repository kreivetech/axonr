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
use crate::tensor::dequantize_i8;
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

/// Reads the normalized convex context vector `ctx_t` into `out_ctx` (length `d_h`).
///
/// Returns `(z_ctx, active_weights)` where `active_weights` contains only slots with
/// strictly positive affinity `w_{t,k} > 0.0`.
pub fn read_context(
    state: &LayerState,
    sense: &SenseCoord,
    lambda: f32,
    out_ctx: &mut [f32],
) -> Result<(f32, Vec<(usize, f32)>)> {
    let half_dim = state.half_dim();
    if out_ctx.len() != half_dim {
        return Err(AxonError::new(ErrorCode::DimensionMismatch));
    }

    let global = state.global();
    for j in 0..half_dim {
        out_ctx[j] = dequantize_i8(global[j]);
    }

    let mut z_ctx = 1.0f32;
    let mut active_weights = Vec::new();

    for (k, slot) in state.slots().iter().enumerate() {
        let w = slot_affinity(sense, slot, lambda);
        if w > 0.0 {
            z_ctx += w;
            active_weights.push((k, w));
            for j in 0..half_dim {
                out_ctx[j] += w * dequantize_i8(slot.state[j]);
            }
        }
    }

    let inv_z = 1.0 / z_ctx;
    for val in out_ctx.iter_mut() {
        *val = (*val * inv_z).clamp(-1.0, 1.0);
    }

    Ok((z_ctx, active_weights))
}
