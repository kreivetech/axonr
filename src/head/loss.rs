//! Hybrid exponential-free loss combining Squared Hinge (64-bit semantic signature),
//! Huber loss (fine coordinate `r`), and Squared Hinge on the structural leading-space
//! channel (`p_space`).
//!
//! Implements Sections 4.3 and 4.4 of the `axonr` mathematical specification:
//!
//! ```text
//! L_t = (lambda / 64) * sum_{i=0..63} max(0, 1 - u*_i * p_bit,i)^2
//!     + (1 - lambda) * Huber_delta(p_r - r_{t+1})
//!     + w_space * max(0, 1 - m_sp * p_space)^2
//! ```
//!
//! Uses zero `softmax`, zero `exp()`, and zero `log()`.

use crate::config::BITMASK_BITS;
use crate::error::{AxonError, ErrorCode, Result};
use crate::head::projection::HeadPrediction;
use crate::tokenizer::SenseCoord;

/// Default weight on the structural leading-space Squared Hinge channel.
pub const SPACE_LOSS_WEIGHT: f32 = 0.15;

/// Scale multiplier on the fine coordinate `r` Huber loss so small inflection offsets remain
/// well-conditioned relative to the 64-bit bitmask loss.
pub const R_LOSS_SCALE: f32 = 4.0;

/// Scalar loss breakdown and exact analytical gradients `(d_p_bit, d_p_r, d_p_space)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LossOutput {
    /// Combined hybrid loss `bit_loss + r_loss + space_loss`.
    pub total: f32,
    /// Weighted Squared Hinge component over the 64 bitmask channels.
    pub bit_loss: f32,
    /// Weighted Huber component over the fine coordinate `r`.
    pub r_loss: f32,
    /// Weighted Squared Hinge component on the structural leading-space channel.
    pub space_loss: f32,
    /// Exact gradient `dL / dp_bit` (`64`).
    pub d_p_bit: [f32; BITMASK_BITS],
    /// Exact gradient `dL / dp_r`.
    pub d_p_r: f32,
    /// Exact gradient `dL / dp_space`.
    pub d_p_space: f32,
}

/// Computes the semantic Squared Hinge + Huber loss (`space_loss = 0.0`) with respect
/// to `prediction` given target coordinate `target`.
pub fn hybrid_loss(
    prediction: &HeadPrediction,
    target: &SenseCoord,
    lambda: f32,
    huber_delta: f32,
) -> Result<LossOutput> {
    compute_hybrid_loss(prediction, target, None, lambda, huber_delta)
}

/// Computes the complete 66-D hybrid loss including the exponential-free Squared Hinge
/// term for `target_leading_space`.
pub fn hybrid_loss_with_space(
    prediction: &HeadPrediction,
    target: &SenseCoord,
    target_leading_space: bool,
    lambda: f32,
    huber_delta: f32,
) -> Result<LossOutput> {
    compute_hybrid_loss(
        prediction,
        target,
        Some(target_leading_space),
        lambda,
        huber_delta,
    )
}

fn compute_hybrid_loss(
    prediction: &HeadPrediction,
    target: &SenseCoord,
    target_leading_space: Option<bool>,
    lambda: f32,
    huber_delta: f32,
) -> Result<LossOutput> {
    if !prediction.r_pred.is_finite()
        || !prediction.space_logit.is_finite()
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

    for (i, (grad_slot, &logit)) in d_p_bit
        .iter_mut()
        .zip(prediction.bit_logits.iter())
        .enumerate()
        .take(BITMASK_BITS)
    {
        let u_star = if ((target.bitmask >> i) & 1) == 1 {
            1.0f32
        } else {
            -1.0f32
        };
        let margin = (1.0 - u_star * logit).max(0.0);
        if margin > 0.0 {
            bit_sq_sum += margin * margin;
            *grad_slot = -2.0 * bit_scale * u_star * margin;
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
    let r_weight = R_LOSS_SCALE * (1.0 - lambda);
    let r_loss = r_weight * huber;
    let d_p_r = r_weight * err.clamp(-huber_delta, huber_delta);

    let (space_loss, d_p_space) = match target_leading_space {
        Some(has_space) => {
            let m_sp = if has_space { 1.0f32 } else { -1.0f32 };
            let margin = (1.0 - m_sp * prediction.space_logit).max(0.0);
            if margin > 0.0 {
                (
                    SPACE_LOSS_WEIGHT * margin * margin,
                    -2.0 * SPACE_LOSS_WEIGHT * m_sp * margin,
                )
            } else {
                (0.0, 0.0)
            }
        }
        None => (0.0, 0.0),
    };

    Ok(LossOutput {
        total: bit_loss + r_loss + space_loss,
        bit_loss,
        r_loss,
        space_loss,
        d_p_bit,
        d_p_r,
        d_p_space,
    })
}
