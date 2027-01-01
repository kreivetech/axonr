//! Microsecond CPU decoding via confidence-weighted bipolar margin alignment and binary
//! search on the fine coordinate `r`, enabling direct multilingual output with zero
//! `V`-way `softmax` and zero exponentials.
//!
//! Implements Section 4.5 of the `axonr` mathematical specification with margin-aligned
//! geometric scoring (the exact dual of Phase 4 Squared Hinge loss) and linear
//! repetition damping.

use crate::config::BITMASK_BITS;
use crate::error::{AxonError, ErrorCode, Result};
use crate::head::projection::HeadPrediction;
use crate::tokenizer::Lexicon;

/// Configuration for geometric Phase 4 decoding with zero exponentials or `softmax`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DecodeOptions {
    /// Balance `lambda` in `[0.0, 1.0]` between 64-bit bipolar margin alignment and
    /// fine-coordinate proximity `1 - |r_term - r_hat|` (matches Phase 1 proximity).
    pub lambda: f32,
    /// Number of top candidate subcategories (`M`) evaluated jointly with binary search on `r`.
    pub candidate_subcategories: usize,
    /// Linear damping subtracted per recent occurrence of a candidate term (`>= 0.0`).
    ///
    /// Setting `0.0` disables repetition damping for purely stateless decoding.
    pub repetition_penalty: f32,
    /// Trailing window length in `recent_terms` inspected by linear repetition damping.
    pub repetition_window: usize,
}

impl Default for DecodeOptions {
    fn default() -> Self {
        Self {
            lambda: 0.75,
            candidate_subcategories: 8,
            repetition_penalty: 0.0,
            repetition_window: 8,
        }
    }
}

impl DecodeOptions {
    /// Validates decoding options before execution.
    pub fn validate(&self) -> Result<()> {
        if !self.lambda.is_finite() || !(0.0..=1.0).contains(&self.lambda) {
            return Err(AxonError::new(ErrorCode::InvalidHyperparameter));
        }
        if self.candidate_subcategories == 0 {
            return Err(AxonError::new(ErrorCode::InvalidHyperparameter));
        }
        if !self.repetition_penalty.is_finite() || self.repetition_penalty < 0.0 {
            return Err(AxonError::new(ErrorCode::InvalidHyperparameter));
        }
        Ok(())
    }
}

/// Decoded lexical output produced from a 66-D [`HeadPrediction`].
#[derive(Debug, Clone, PartialEq)]
pub struct DecodedPrediction {
    /// Nearest term in the requested `target_lang`.
    pub term: String,
    /// Predicted structural leading-space flag (`true` prepends a single space).
    pub leading_space: bool,
    /// Winning subcategory identifier `s*`.
    pub subcategory: u32,
    /// Binarized 64-bit signature `b_hat`.
    pub bitmask: u64,
    /// Clipped fine coordinate `r_hat` in `[0.0, 1.0]`.
    pub r_hat: f32,
    /// Binary Jaccard similarity between `b_hat` and `b_{s*}` in `[0.0, 1.0]`.
    pub jaccard_score: f32,
    /// Confidence-weighted bipolar margin alignment in `[0.0, 1.0]`.
    pub margin_score: f32,
}

impl DecodedPrediction {
    /// Formats this decoded token with its predicted structural spacing
    /// (prepends `" "` when `self.leading_space` is `true`, otherwise returns `self.term`).
    pub fn format_piece(&self) -> String {
        if self.leading_space {
            let mut out = String::with_capacity(self.term.len() + 1);
            out.push(' ');
            out.push_str(&self.term);
            out
        } else {
            self.term.clone()
        }
    }
}

/// Binarizes continuous 64-channel logits `p_bit` into a packed `u64` signature
/// (`bit_i = 1` iff `p_bit[i] >= 0.0`).
#[inline]
pub fn binarize_logits(bit_logits: &[f32; BITMASK_BITS]) -> u64 {
    let mut mask = 0u64;
    for (i, &val) in bit_logits.iter().enumerate() {
        if val >= 0.0 {
            mask |= 1u64 << i;
        }
    }
    mask
}

/// Computes bounded bipolar margin alignment in `[0.0, 1.0]` between clamped 64-channel
/// logits `clamped` (whose sum is `total_w`) and subcategory bitmask `target_mask`.
///
/// Exact dual of Phase 4 Squared Hinge loss:
/// `align = (1/64) * sum_{i=0}^{63} (2 * bit_i - 1) * clamp(p_bit[i], -1, 1)`
/// computed using `trailing_zeros()` over set bits only.
#[inline]
pub fn bipolar_margin_score(
    clamped: &[f32; BITMASK_BITS],
    total_w: f32,
    target_mask: u64,
) -> f32 {
    let mut sum_ones = 0.0f32;
    let mut bits = target_mask;
    while bits != 0 {
        let idx = bits.trailing_zeros() as usize;
        sum_ones += clamped[idx];
        bits &= bits - 1;
    }
    let align = (2.0 * sum_ones - total_w) / (BITMASK_BITS as f32);
    (0.5 * (align + 1.0)).clamp(0.0, 1.0)
}

/// Decodes a 65-D [`HeadPrediction`] directly into the closest word or symbol in
/// `target_lang` using default [`DecodeOptions`] (confidence-weighted bipolar margin
/// alignment + `O(log |D_l(s)|)` binary search on `r`, zero repetition damping).
///
/// Returns [`ErrorCode::InvalidPredictionShape`] if any prediction channel is non-finite,
/// or [`ErrorCode::DecodeFailed`] if `lexicon` has no decodable entries for `target_lang`.
pub fn decode_prediction(
    prediction: &HeadPrediction,
    lexicon: &Lexicon,
    target_lang: &str,
) -> Result<DecodedPrediction> {
    decode_prediction_with_options(
        prediction,
        lexicon,
        target_lang,
        &[],
        &DecodeOptions::default(),
    )
}

/// Decodes a 65-D [`HeadPrediction`] using explicit [`DecodeOptions`] and an optional
/// slice of `recent_terms` for exponential-free linear repetition damping.
///
/// Evaluates the top-`M` subcategories ranked by bipolar margin alignment, performs
/// `O(log |D_l(s)|)` binary search on `r` inside each candidate subcategory (inspecting up
/// to 4 local neighbors when repetition damping is active), and selects the candidate
/// maximizing `lambda * margin_score + (1 - lambda) * (1 - |r_term - r_hat|) - linear_decay`.
pub fn decode_prediction_with_options(
    prediction: &HeadPrediction,
    lexicon: &Lexicon,
    target_lang: &str,
    recent_terms: &[&str],
    options: &DecodeOptions,
) -> Result<DecodedPrediction> {
    options.validate()?;

    if !prediction.r_pred.is_finite()
        || !prediction.space_logit.is_finite()
        || !prediction.bit_logits.iter().all(|v| v.is_finite())
    {
        return Err(AxonError::new(ErrorCode::InvalidPredictionShape));
    }

    let b_hat = binarize_logits(&prediction.bit_logits);
    let r_hat = prediction.r_pred.clamp(0.0, 1.0);

    let mut clamped = [0.0f32; BITMASK_BITS];
    let mut total_w = 0.0f32;
    for (c, &logit) in clamped
        .iter_mut()
        .zip(prediction.bit_logits.iter())
        .take(BITMASK_BITS)
    {
        let w = logit.clamp(-1.0, 1.0);
        *c = w;
        total_w += w;
    }

    let Some(by_sub) = lexicon.decode_tables_for_lang(target_lang) else {
        return Err(AxonError::new(ErrorCode::DecodeFailed));
    };

    // Maintain a small sorted top-M list of candidate subcategories by bipolar margin score,
    // probing `by_sub` only when a subcategory's margin score qualifies for top-M.
    let cap = options.candidate_subcategories;
    let mut top_subs: Vec<(u32, u64, f32)> = Vec::with_capacity(cap + 1);
    for sub in lexicon.subcategories() {
        let m_score = bipolar_margin_score(&clamped, total_w, sub.bitmask);
        if top_subs.len() < cap {
            if !by_sub.get(&sub.id).is_some_and(|t| !t.is_empty()) {
                continue;
            }
            top_subs.push((sub.id, sub.bitmask, m_score));
            if top_subs.len() == cap {
                top_subs.sort_unstable_by(|a, b| b.2.total_cmp(&a.2));
            }
        } else if let Some(worst) = top_subs.last()
            && m_score > worst.2
        {
            if !by_sub.get(&sub.id).is_some_and(|t| !t.is_empty()) {
                continue;
            }
            top_subs.pop();
            let pos = top_subs.partition_point(|entry| entry.2 > m_score);
            top_subs.insert(pos, (sub.id, sub.bitmask, m_score));
        }
    }

    if top_subs.is_empty() {
        return Err(AxonError::new(ErrorCode::DecodeFailed));
    }
    if top_subs.len() < cap {
        top_subs.sort_unstable_by(|a, b| b.2.total_cmp(&a.2));
    }

    let recent_slice = if options.repetition_penalty > 0.0 && options.repetition_window > 0 {
        let start = recent_terms
            .len()
            .saturating_sub(options.repetition_window);
        &recent_terms[start..]
    } else {
        &[]
    };

    let lambda = options.lambda;
    let one_minus_lambda = 1.0 - lambda;
    let neighbor_radius = if recent_slice.is_empty() { 1usize } else { 2usize };

    let mut best: Option<(f32, u32, u64, f32, String)> = None;

    for &(sub_id, sub_mask, margin_score) in &top_subs {
        let Some(table) = by_sub.get(&sub_id) else {
            continue;
        };
        let pos = table.partition_point(|(r, _)| *r < r_hat);
        let lo = pos.saturating_sub(neighbor_radius);
        let hi = (pos + neighbor_radius).min(table.len());

        for (r_term, term) in &table[lo..hi] {
            let r_prox = (1.0 - (r_hat - *r_term).abs()).clamp(0.0, 1.0);
            let mut score = lambda * margin_score + one_minus_lambda * r_prox;
            if !recent_slice.is_empty() {
                let repeats = recent_slice
                    .iter()
                    .filter(|&&prev| prev.eq_ignore_ascii_case(term))
                    .count();
                if repeats > 0 {
                    score -= options.repetition_penalty * (repeats as f32);
                }
            }

            let replace = match &best {
                Some((best_score, _, _, _, _)) => score > *best_score,
                None => true,
            };
            if replace {
                best = Some((score, sub_id, sub_mask, margin_score, term.clone()));
            }
        }
    }

    let Some((_, sub_id, sub_mask, margin_score, term)) = best else {
        return Err(AxonError::new(ErrorCode::DecodeFailed));
    };

    Ok(DecodedPrediction {
        term,
        leading_space: prediction.space_logit >= 0.0,
        subcategory: sub_id,
        bitmask: b_hat,
        r_hat,
        jaccard_score: binary_jaccard(b_hat, sub_mask),
        margin_score,
    })
}

#[inline]
fn binary_jaccard(a: u64, b: u64) -> f32 {
    let union = a | b;
    if union == 0 {
        return 1.0;
    }
    (a & b).count_ones() as f32 / union.count_ones() as f32
}
