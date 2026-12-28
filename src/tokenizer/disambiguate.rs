//! Local-window contextual disambiguation with Top-1 collapsed output.
//!
//! Implements Section 1.7 of the `axonr` mathematical specification:
//!
//! ```text
//! psi_t^(j) = alpha_t^(j) * (1 + sum_{k in N(t)} (1 / |k - t|) * max_q Prox(e_t^(j), e_k^(q)))
//! alpha_tilde_t^(j) = psi_t^(j) / sum_{j'} psi_t^(j')
//! j* = argmax_j alpha_tilde_t^(j)
//! ```

use crate::error::{AxonError, ErrorCode, Result};
use crate::tokenizer::sense::{ResolvedToken, SenseCandidate, proximity};

/// Disambiguates a sequence of candidate sense lists into Top-1 collapsed tokens.
///
/// Unambiguous positions (`candidates.len() == 1`) short-circuit at zero cost with
/// `confidence = 1.0`. Polysemous positions score each sense against neighboring
/// positions within `1 <= |k - t| <= window`.
pub fn disambiguate_sequence(
    sequence: &[Vec<SenseCandidate>],
    window: usize,
    lambda: f32,
) -> Result<Vec<ResolvedToken>> {
    if sequence.is_empty() {
        return Err(AxonError::new(ErrorCode::EmptyInput));
    }

    let len = sequence.len();
    let mut resolved = Vec::with_capacity(len);

    for (t, candidates) in sequence.iter().enumerate() {
        let token = resolve_position(sequence, t, candidates, window, lambda)?;
        resolved.push(token);
    }

    Ok(resolved)
}

fn resolve_position(
    sequence: &[Vec<SenseCandidate>],
    t: usize,
    candidates: &[SenseCandidate],
    window: usize,
    lambda: f32,
) -> Result<ResolvedToken> {
    if candidates.is_empty() {
        return Err(AxonError::new(ErrorCode::LexiconLookupFailed));
    }

    if candidates.len() == 1 {
        return Ok(ResolvedToken {
            coord: candidates[0].coord,
            confidence: 1.0,
            leading_space: false,
            context_id: 0,
            context_weight: 0.20,
        });
    }

    let start = t.saturating_sub(window);
    let end = (t + window + 1).min(sequence.len());
    let prior_sum: f32 = candidates.iter().map(|c| c.prior).sum();
    let inv_prior_sum = if prior_sum > 0.0 {
        1.0 / prior_sum
    } else {
        1.0 / (candidates.len() as f32)
    };

    let mut scores = Vec::with_capacity(candidates.len());
    let mut score_sum = 0.0f32;

    for cand in candidates {
        let mut support = 0.0f32;
        for (k, neighbor_senses) in sequence.iter().enumerate().take(end).skip(start) {
            if k == t {
                continue;
            }
            let dist = k.abs_diff(t) as f32;
            let best_prox = max_neighbor_proximity(cand, neighbor_senses, lambda);
            support += best_prox / dist;
        }

        let norm_prior = cand.prior * inv_prior_sum;
        let psi = norm_prior * (1.0 + support);
        scores.push(psi);
        score_sum += psi;
    }

    let mut best_idx = 0usize;
    let mut best_score = scores[0];
    for (idx, &score) in scores.iter().enumerate().skip(1) {
        if score > best_score {
            best_score = score;
            best_idx = idx;
        }
    }

    let confidence = if score_sum > 0.0 {
        (best_score / score_sum).clamp(0.0, 1.0)
    } else {
        1.0 / candidates.len() as f32
    };

    Ok(ResolvedToken {
        coord: candidates[best_idx].coord,
        confidence,
        leading_space: false,
        context_id: 0,
        context_weight: 0.20,
    })
}

/// Causal context tracker maintaining a 64-bit causal SimHash (`context_id: u64`)
/// via decaying `f64` bit votes over the preceding token sequence.
#[derive(Debug, Clone)]
pub struct CausalContextTracker {
    anchor_count: usize,
    decay: f64,
    bit_votes: [f64; 64],
}

impl CausalContextTracker {
    /// Creates a new empty tracker with default decay `0.94` (`lambda` retained for API compatibility).
    pub fn new(lambda: f32) -> Self {
        Self::with_decay(lambda, 0.94)
    }

    /// Creates a new empty tracker with explicit per-step `decay` in `(0, 1)`.
    pub fn with_decay(_lambda: f32, decay: f32) -> Self {
        let clamped_decay = f64::from(decay).clamp(1e-6, 1.0 - 1e-6);
        Self {
            anchor_count: 0,
            decay: clamped_decay,
            bit_votes: [0.0; 64],
        }
    }

    /// Resets accumulated context state to sequence start.
    pub fn reset(&mut self) {
        self.anchor_count = 0;
        self.bit_votes = [0.0; 64];
    }

    /// Computes the 64-bit causal `context_id` SimHash for `coord` given all
    /// preceding tokens, then updates the tracker state with `coord`.
    pub fn step(&mut self, coord: &crate::tokenizer::sense::SenseCoord) -> u64 {
        let fast_alpha = 1.0 - self.decay;
        let slow_decay = 1.0 - fast_alpha * 0.1;
        let slow_alpha = 1.0 - slow_decay;
        let mixed_mask = coord.bitmask
            ^ coord
                .bitmask
                .rotate_left(((coord.coord * 63.0) as u32) + 1);
        if self.anchor_count == 0 {
            self.anchor_count = 1;
            for (b, vote) in self.bit_votes.iter_mut().enumerate() {
                let bit_sign = if ((mixed_mask >> b) & 1) == 1 {
                    1.0
                } else {
                    -1.0
                };
                // Odd bits anchor the prompt prefix; even bits track local phrasing.
                *vote = if b % 2 == 1 {
                    bit_sign
                } else {
                    fast_alpha * bit_sign
                };
            }
            return 0;
        }

        let mut context_id = 0u64;
        for (b, &vote) in self.bit_votes.iter().enumerate() {
            if vote > 0.0 {
                context_id |= 1u64 << b;
            }
        }

        self.anchor_count += 1;
        for (b, vote) in self.bit_votes.iter_mut().enumerate() {
            let bit_sign = if ((mixed_mask >> b) & 1) == 1 {
                1.0
            } else {
                -1.0
            };
            if b % 2 == 1 {
                *vote = slow_decay * *vote + slow_alpha * bit_sign;
            } else {
                *vote = self.decay * *vote + fast_alpha * bit_sign;
            }
        }

        context_id
    }
}

/// Assigns 64-bit causal `context_id` values across `tokens` in place using default decay.
pub fn assign_causal_context(tokens: &mut [ResolvedToken], lambda: f32) {
    assign_causal_context_with_decay(tokens, lambda, 0.94);
}

/// Assigns 64-bit causal `context_id` values across `tokens` in place using explicit `decay`.
pub fn assign_causal_context_with_decay(tokens: &mut [ResolvedToken], lambda: f32, decay: f32) {
    let mut tracker = CausalContextTracker::with_decay(lambda, decay);
    for tok in tokens.iter_mut() {
        tok.context_id = tracker.step(&tok.coord);
    }
}

#[inline]
fn max_neighbor_proximity(
    target: &SenseCandidate,
    neighbors: &[SenseCandidate],
    lambda: f32,
) -> f32 {
    let mut max_p = 0.0f32;
    for nb in neighbors {
        let p = proximity(&target.coord, &nb.coord, lambda);
        if p > max_p {
            max_p = p;
        }
    }
    max_p
}
