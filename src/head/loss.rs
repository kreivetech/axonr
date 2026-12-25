//! Hybrid exponential-free loss combining Squared Hinge (64-bit semantic signature)
//! and Huber loss (fine coordinate `r`).
//!
//! Implements Sections 4.3 and 4.4 of the `axonr` mathematical specification:
//!
//! ```text
//! L_t = (lambda / 64) * sum_{i=0..63} max(0, 1 - u*_i * p_bit,i)^2
//!     + (1 - lambda) * Huber_delta(p_r - r_{t+1})
//! ```
//!
//! Uses zero `softmax`, zero `exp()`, and zero `log()`.

use crate::config::BITMASK_BITS;
use crate::error::{AxonError, ErrorCode, Result};
use crate::head::projection::HeadPrediction;
use crate::tokenizer::SenseCoord;

/// Scalar loss breakdown and exact analytical gradients `(d_p_bit, d_p_r)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LossOutput {
    /// Combined hybrid loss `bit_loss + r_loss`.
    pub total: f32,
    /// Weighted Squared Hinge component over the 64 bitmask channels.
    pub bit_loss: f32,
    /// Weighted Huber component over the fine coordinate `r`.
    pub r_loss: f32,
    /// Exact gradient `dL / dp_bit` (`64`).
    pub d_p_bit: [f32; BITMASK_BITS],
    /// Exact gradient `dL / dp_r`.
    pub d_p_r: f32,
}

/// Computes the hybrid Squared Hinge + Huber loss and its exact gradients with respect
/// to `prediction = (p_bit, p_r)` given target coordinate `target`.
///
/// Validates finiteness of all prediction channels and returns
/// [`ErrorCode::InvalidPredictionShape`] if any value is non-finite.
pub fn hybrid_loss(
    prediction: &HeadPrediction,
    target: &SenseCoord,
    lambda: f32,
    huber_delta: f32,
) -> Result<LossOutput> {
    if !prediction.r_pred.is_finite()
        || !prediction.bit_logits.iter().all(|v| v.is_finite())
    {
        return Err(AxonError::new(ErrorCode::InvalidPredictionShape));
    }

    if !lambda.is_finite()
        || !(0.0..1.0).contains(&lambda)
        || lambda == 0.0
        || !huber_delta.is_finite()
        || huber_delta <= 0.0
    {
        return Err(AxonError::new(ErrorCode::InvalidHyperparameter));
    }

    let bit_scale = lambda / (BITMASK_BITS as f32);
    let mut bit_sq_sum = 0.0f32;
    let mut d_p_bit = [0.0f32; BITMASK_BITS];

    for i in 0..BITMASK_BITS {
        let u_star = if ((target.bitmask >> i) & 1) == 1 {
            1.0f32
        } else {
            -1.0f32
        };
        let margin = (1.0 - u_star * prediction.bit_logits[i]).max(0.0);
        if margin > 0.0 {
            bit_sq_sum += margin * margin;
            d_p_bit[i] = -2.0 * bit_scale * u_star * margin;
        }
    }

    let bit_loss = bit_scale * bit_sq_sum;

    let err = prediction.r_pred - target.coord;
    let abs_err = err.abs();
    let huber = if abs_err <= huber_delta {
        0.5 * err * err
    } else {
        huber_delta * (abs_err - 0.5 * huber_delta)
    };
    let r_weight = 1.0 - lambda;
    let r_loss = r_weight * huber;
    let d_p_r = r_weight * err.clamp(-huber_delta, huber_delta);

    Ok(LossOutput {
        total: bit_loss + r_loss,
        bit_loss,
        r_loss,
        d_p_bit,
        d_p_r,
    })
}
