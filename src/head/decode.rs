//! Microsecond CPU decoding via `AND + POPCNT` subcategory selection and binary search
//! on the fine coordinate `r`, enabling direct multilingual output without `V`-way softmax.
//!
//! Implements Section 4.5 of the `axonr` mathematical specification.

use crate::config::BITMASK_BITS;
use crate::error::{AxonError, ErrorCode, Result};
use crate::head::projection::HeadPrediction;
use crate::tokenizer::Lexicon;

/// Decoded lexical output produced from a 65-D [`HeadPrediction`].
#[derive(Debug, Clone, PartialEq)]
pub struct DecodedPrediction {
    /// Nearest term in the requested `target_lang`.
    pub term: String,
    /// Winning subcategory identifier `s*`.
    pub subcategory: u16,
    /// Binarized 64-bit signature `b_hat`.
    pub bitmask: u64,
    /// Clipped fine coordinate `r_hat` in `[0.0, 1.0]`.
    pub r_hat: f32,
    /// Binary Jaccard similarity between `b_hat` and `b_{s*}` in `[0.0, 1.0]`.
    pub jaccard_score: f32,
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

/// Decodes a 65-D [`HeadPrediction`] directly into the closest word or symbol in
/// `target_lang` using `AND + POPCNT` over `lexicon.subcategories()` followed by
/// `O(log |D_l(s*)|)` binary search on `r`.
///
/// Returns [`ErrorCode::InvalidPredictionShape`] if any prediction channel is non-finite,
/// or [`ErrorCode::DecodeFailed`] if `lexicon` has no decodable entries for `target_lang`.
pub fn decode_prediction(
    prediction: &HeadPrediction,
    lexicon: &Lexicon,
    target_lang: &str,
) -> Result<DecodedPrediction> {
    if !prediction.r_pred.is_finite()
        || !prediction.bit_logits.iter().all(|v| v.is_finite())
    {
        return Err(AxonError::new(ErrorCode::InvalidPredictionShape));
    }

    let b_hat = binarize_logits(&prediction.bit_logits);
    let r_hat = prediction.r_pred.clamp(0.0, 1.0);

    let mut best_sub: Option<(u16, f32)> = None;
    for sub in lexicon.subcategories() {
        let Some(table) = lexicon.decode_table(target_lang, sub.id) else {
            continue;
        };
        if table.is_empty() {
            continue;
        }

        let score = binary_jaccard(b_hat, sub.bitmask);
        let replace = match best_sub {
            Some((_, best_score)) => score > best_score,
            None => true,
        };
        if replace {
            best_sub = Some((sub.id, score));
        }
    }

    let Some((sub_id, jaccard_score)) = best_sub else {
        return Err(AxonError::new(ErrorCode::DecodeFailed));
    };

    let Some(table) = lexicon.decode_table(target_lang, sub_id) else {
        return Err(AxonError::new(ErrorCode::DecodeFailed));
    };

    let term = binary_search_nearest(table, r_hat)
        .ok_or_else(|| AxonError::new(ErrorCode::DecodeFailed))?;

    Ok(DecodedPrediction {
        term,
        subcategory: sub_id,
        bitmask: b_hat,
        r_hat,
        jaccard_score,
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

/// Finds the entry in a sorted `(r, term)` slice minimizing `|r - r_hat|` in `O(log n)`.
fn binary_search_nearest(sorted_table: &[(f32, String)], r_hat: f32) -> Option<String> {
    if sorted_table.is_empty() {
        return None;
    }

    let pos = sorted_table.partition_point(|(r, _)| *r < r_hat);
    if pos == 0 {
        return Some(sorted_table[0].1.clone());
    }
    if pos >= sorted_table.len() {
        return Some(sorted_table[sorted_table.len() - 1].1.clone());
    }

    let left = &sorted_table[pos - 1];
    let right = &sorted_table[pos];
    if (r_hat - left.0).abs() <= (right.0 - r_hat).abs() {
        Some(left.1.clone())
    } else {
        Some(right.1.clone())
    }
}
