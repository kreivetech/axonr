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
            context_id: 0.0,
            context_weight: 0.35,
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
        context_id: 0.0,
        context_weight: 0.35,
    })
}

const MAX_CONTEXT_HISTORY: usize = 64;

/// Causal context tracker that anchors to the full prefix (e.g. `User:` prompt),
/// tracks local phrasing via a fast EMA, and weights each token by its joint
/// semantic proximity to the active context window.
#[derive(Debug, Clone)]
pub struct CausalContextTracker {
    lambda: f32,
    anchor_phase: f64,
    anchor_count: usize,
    topic_x: f32,
    topic_y: f32,
    fast_ema: f32,
    history: std::collections::VecDeque<crate::tokenizer::sense::SenseCoord>,
}

impl CausalContextTracker {
    /// Creates a new empty tracker using proximity scale separation `lambda`.
    pub fn new(lambda: f32) -> Self {
        Self {
            lambda,
            anchor_phase: 0.0,
            anchor_count: 0,
            topic_x: 0.0,
            topic_y: 0.0,
            fast_ema: 0.0,
            history: std::collections::VecDeque::with_capacity(MAX_CONTEXT_HISTORY),
        }
    }

    /// Resets accumulated context state to sequence start.
    pub fn reset(&mut self) {
        self.anchor_phase = 0.0;
        self.anchor_count = 0;
        self.topic_x = 0.0;
        self.topic_y = 0.0;
        self.fast_ema = 0.0;
        self.history.clear();
    }

    /// Computes the causal `context_id` in `[0.0, 1.0)` for `coord` given all
    /// preceding tokens, then updates the tracker state with `coord`.
    pub fn step(&mut self, coord: &crate::tokenizer::sense::SenseCoord) -> f32 {
        const GOLDEN: f64 = 0.618_033_988_749_894_9;
        let sig = coord_signature(coord);
        let theta = sig * std::f32::consts::TAU;
        let (sin_t, cos_t) = theta.sin_cos();
        if self.anchor_count == 0 {
            self.anchor_phase = ((sig as f64) * GOLDEN).fract();
            self.anchor_count = 1;
            self.topic_x = cos_t;
            self.topic_y = sin_t;
            self.fast_ema = sig;
            self.history.push_back(*coord);
            return 0.0;
        }

        let topic_angle = if self.topic_x.abs() < 1e-6 && self.topic_y.abs() < 1e-6 {
            0.5
        } else {
            ((self.topic_y.atan2(self.topic_x) / std::f32::consts::TAU) + 0.5)
                .clamp(0.0, 0.999_999)
        };
        let anchor_spread = self.anchor_phase as f32;
        let mut prox_sum = 0.0f32;
        let mut prox_max = 0.0f32;
        for prev in &self.history {
            let raw_p = proximity(coord, prev, self.lambda);
            let p = if coord.subcategory == prev.subcategory || self.lambda <= 0.0 {
                raw_p
            } else {
                // Subtract random 32-of-64 bitmask baseline (~0.30) to sharpen cross-subcategory contrast.
                let norm_j = (raw_p / self.lambda).clamp(0.0, 1.0);
                self.lambda * ((norm_j - 0.30) / 0.70).clamp(0.0, 1.0)
            };
            prox_sum += p;
            if p > prox_max {
                prox_max = p;
            }
        }
        let mean_prox = prox_sum / (self.history.len() as f32);
        let joint_prox = 0.5 * mean_prox + 0.5 * prox_max;
        let ctx_id = (0.45 * topic_angle
            + 0.25 * joint_prox
            + 0.15 * self.fast_ema
            + 0.15 * anchor_spread)
            .clamp(0.0, 0.999_999);

        self.anchor_phase = (self.anchor_phase + (sig as f64) * GOLDEN).fract();
        self.anchor_count += 1;
        self.topic_x = 0.92 * self.topic_x + 0.08 * cos_t;
        self.topic_y = 0.92 * self.topic_y + 0.08 * sin_t;
        self.fast_ema = 0.80 * self.fast_ema + 0.20 * sig;
        if self.history.len() >= MAX_CONTEXT_HISTORY {
            self.history.pop_front();
        }
        self.history.push_back(*coord);

        ctx_id
    }
}

/// Assigns causal `context_id` values in `[0.0, 1.0)` across `tokens` in place.
pub fn assign_causal_context(tokens: &mut [ResolvedToken], lambda: f32) {
    let mut tracker = CausalContextTracker::new(lambda);
    for tok in tokens.iter_mut() {
        tok.context_id = tracker.step(&tok.coord);
    }
}

#[inline]
fn coord_signature(coord: &crate::tokenizer::sense::SenseCoord) -> f32 {
    let hash_norm =
        ((coord.bitmask.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40) as f32) / 16_777_216.0;
    (0.5 * coord.coord + 0.5 * hash_norm).clamp(0.0, 0.999_999)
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
