//! Zero-parameter analytical tensor synthesis from 16-byte `SenseCoord` tokens.
//!
//! Implements Section 2.2 (steps 1 to 3) of the `axonr` mathematical specification:
//!
//! ```text
//! u_bit,i(b_t) = 2 * b_{t,i} - 1          in {-1, +1}   for i in 0..64
//! z_t = 2 * r_t - 1                       in [-1, 1)
//! T_0(z) = 1, T_1(z) = z, T_{k+1}(z) = 2 * z * T_k(z) - T_{k-1}(z)
//! h_t = [ u_bit(b_t) || (T_1(z_t), ..., T_{K_r}(z_t)) ] in [-1, 1]^d
//! ```

use crate::config::BITMASK_BITS;
use crate::error::{AxonError, ErrorCode, Result};
use crate::tokenizer::SenseCoord;

/// Unpacks a 64-bit semantic bitmask into bipolar values in `{-1.0, +1.0}`.
///
/// Requires `dst.len() == 64` ([`BITMASK_BITS`]).
pub fn unpack_bitmask_bipolar(bitmask: u64, dst: &mut [f32]) -> Result<()> {
    if dst.len() != BITMASK_BITS {
        return Err(AxonError::new(ErrorCode::DimensionMismatch));
    }

    for (i, slot) in dst.iter_mut().enumerate() {
        *slot = if ((bitmask >> i) & 1) == 1 {
            1.0
        } else {
            -1.0
        };
    }

    Ok(())
}

/// Evaluates the Chebyshev polynomial basis `(T_1(z), T_2(z), ..., T_{K_r}(z))`
/// where `z = 2 * r - 1` for `r` in `[0.0, 1.0)`.
///
/// Uses only multiplications and subtractions (no transcendental functions).
/// Every output entry is guaranteed to lie within `[-1.0, 1.0]`.
pub fn chebyshev_basis(r: f32, dst: &mut [f32]) -> Result<()> {
    if !r.is_finite() || !(0.0..1.0).contains(&r) {
        return Err(AxonError::new(ErrorCode::InvalidHyperparameter));
    }
    if dst.is_empty() {
        return Err(AxonError::new(ErrorCode::InvalidModelDimension));
    }

    let z = 2.0 * r - 1.0;
    let two_z = 2.0 * z;

    let mut t_prev2 = 1.0f32;
    let mut t_prev1 = z;
    dst[0] = t_prev1;

    for slot in dst.iter_mut().skip(1) {
        let t_curr = (two_z * t_prev1 - t_prev2).clamp(-1.0, 1.0);
        *slot = t_curr;
        t_prev2 = t_prev1;
        t_prev1 = t_curr;
    }

    Ok(())
}

/// Synthesizes the structural base vector `h_t` in `[-1.0, 1.0]^d` directly into `dst`
/// without heap allocation (`d = 64 + K_r`, `K_r >= 1`).
///
/// Because `h_t` is deterministically recomputable in nanoseconds from `SenseCoord`,
/// Phase 2 requires zero saved activations for the backward pass.
pub fn synthesize_base_into(sense: &SenseCoord, dst: &mut [f32]) -> Result<()> {
    if dst.len() <= BITMASK_BITS {
        return Err(AxonError::new(ErrorCode::DimensionMismatch));
    }

    let (bit_part, cheb_part) = dst.split_at_mut(BITMASK_BITS);
    unpack_bitmask_bipolar(sense.bitmask, bit_part)?;
    chebyshev_basis(sense.coord, cheb_part)?;
    Ok(())
}

/// Allocates and returns the structural base vector `h_t` of length `64 + chebyshev_order`.
pub fn synthesize_base(sense: &SenseCoord, chebyshev_order: usize) -> Result<Vec<f32>> {
    if chebyshev_order == 0 {
        return Err(AxonError::new(ErrorCode::InvalidModelDimension));
    }

    let mut out = vec![0.0f32; BITMASK_BITS + chebyshev_order];
    synthesize_base_into(sense, &mut out)?;
    Ok(out)
}
