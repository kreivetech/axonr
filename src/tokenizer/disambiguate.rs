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
    })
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
