//! Orthographic proximity (Damerau-Levenshtein), deletion-signature candidate lookup,
//! and natural dynamic subcategory composition.
//!
//! Implements Sections 1.3 and 1.4 of the `axonr` mathematical specification.

use std::collections::HashSet;

use crate::error::Result;
use crate::tokenizer::lexicon::{
    Lexicon, balanced_subcategory_mask, fnv1a64, normalize_key, omit_one,
};
use crate::tokenizer::sense::{SenseCandidate, SenseCoord};

/// Computes the Damerau-Levenshtein distance `d_DL(a, b)` over Unicode scalar values.
///
/// Counts single-character insertions, deletions, substitutions, and adjacent
/// transpositions (`"ab"` <-> `"ba"`).
pub fn damerau_levenshtein(a: &str, b: &str) -> usize {
    let a_chars: Vec<char> = a.chars().collect();
    let b_chars: Vec<char> = b.chars().collect();
    let m = a_chars.len();
    let n = b_chars.len();

    if m == 0 {
        return n;
    }
    if n == 0 {
        return m;
    }

    let width = n + 1;
    let mut dp = vec![0usize; (m + 1) * width];
    for i in 0..=m {
        dp[i * width] = i;
    }
    for j in 0..=n {
        dp[j] = j;
    }

    for i in 1..=m {
        for j in 1..=n {
            let cost = usize::from(a_chars[i - 1] != b_chars[j - 1]);
            let del = dp[(i - 1) * width + j] + 1;
            let ins = dp[i * width + (j - 1)] + 1;
            let sub = dp[(i - 1) * width + (j - 1)] + cost;
            let mut best = del.min(ins).min(sub);

            if i > 1
                && j > 1
                && a_chars[i - 1] == b_chars[j - 2]
                && a_chars[i - 2] == b_chars[j - 1]
            {
                let trans = dp[(i - 2) * width + (j - 2)] + 1;
                best = best.min(trans);
            }

            dp[i * width + j] = best;
        }
    }

    dp[m * width + n]
}

/// Computes normalized orthographic similarity `s_ort(w, w*)` in `[0.0, 1.0]`.
///
/// Defined as `1.0 - d_DL(w, w*) / max(|w|, |w*|)`.
pub fn orthographic_similarity(a: &str, b: &str) -> f32 {
    let max_len = a.chars().count().max(b.chars().count());
    if max_len == 0 {
        return 1.0;
    }

    let dist = damerau_levenshtein(a, b);
    (1.0 - (dist as f32 / max_len as f32)).clamp(0.0, 1.0)
}

/// Resolves a raw term against `lexicon` using exact match, orthographic proximity,
/// language-agnostic close-root variation, dynamic composite subcategory derivation, or
/// bounded dynamic bucketing before emission (Section 1.3).
pub fn resolve_term_candidates(
    lexicon: &mut Lexicon,
    lang: &str,
    raw_term: &str,
    similarity_threshold: f32,
) -> Result<Vec<SenseCandidate>> {
    let key = normalize_key(raw_term);

    if let Some(exact) = lookup_with_en_fallback(lexicon, lang, &key) {
        return Ok(exact.to_vec());
    }

    if let Some(near) = find_nearest_entry(lexicon, lang, &key, similarity_threshold) {
        return Ok(near);
    }

    // Compound identifiers with camelCase transitions (e.g. "userName") or internal symbols
    // (e.g. "user_name") compose naturally from their dictionary components first.
    if has_composite_boundary(raw_term)
        && let Some(composed) = try_compose_from_components(lexicon, lang, &key)?
    {
        return Ok(vec![SenseCandidate::new(composed, 1.0)?]);
    }

    // Section 1.3 item 1: close-root variation (1..=3 chars longer than a known root)
    // stays in the root's subcategory with shifted r, without hardcoded language rules.
    if let Some(inflected) = find_morphological_variation(lexicon, lang, &key) {
        return Ok(inflected);
    }

    if let Some(composed) = try_compose_from_components(lexicon, lang, &key)? {
        return Ok(vec![SenseCandidate::new(composed, 1.0)?]);
    }

    let created = create_novel_subcategory(lexicon, lang, &key)?;
    Ok(vec![SenseCandidate::new(created, 1.0)?])
}

#[inline]
fn has_composite_boundary(raw_term: &str) -> bool {
    let mut prev_lower = false;
    for ch in raw_term.chars() {
        if !ch.is_alphanumeric() {
            return true;
        }
        if prev_lower && ch.is_uppercase() {
            return true;
        }
        prev_lower = ch.is_lowercase();
    }
    false
}

fn lookup_with_en_fallback<'a>(
    lexicon: &'a Lexicon,
    lang: &str,
    key: &str,
) -> Option<&'a [SenseCandidate]> {
    lexicon
        .lookup_exact(lang, key)
        .or_else(|| {
            if !lang.eq_ignore_ascii_case("en") {
                lexicon.lookup_exact("en", key)
            } else {
                None
            }
        })
}

fn find_nearest_entry(
    lexicon: &Lexicon,
    lang: &str,
    key: &str,
    threshold: f32,
) -> Option<Vec<SenseCandidate>> {
    let mut best: Option<(f32, Vec<SenseCandidate>)> = None;
    search_lang_nearest(lexicon, lang, key, threshold, &mut best);

    if best.is_none() && !lang.eq_ignore_ascii_case("en") {
        search_lang_nearest(lexicon, "en", key, threshold, &mut best);
    }

    best.map(|(_, candidates)| candidates)
}

fn search_lang_nearest(
    lexicon: &Lexicon,
    lang: &str,
    key: &str,
    threshold: f32,
    best: &mut Option<(f32, Vec<SenseCandidate>)>,
) {
    let Some(entries) = lexicon.entries_for_lang(lang) else {
        return;
    };

    let candidates = gather_deletion_candidates(lexicon, lang, key);
    for cand_term in &candidates {
        evaluate_candidate(entries, key, cand_term, threshold, best);
    }
}

fn find_morphological_variation(
    lexicon: &Lexicon,
    lang: &str,
    key: &str,
) -> Option<Vec<SenseCandidate>> {
    let mut best: Option<(f32, Vec<SenseCandidate>)> = None;
    search_lang_morphology(lexicon, lang, key, &mut best);

    if best.is_none() && !lang.eq_ignore_ascii_case("en") {
        search_lang_morphology(lexicon, "en", key, &mut best);
    }

    best.map(|(_, candidates)| candidates)
}

fn search_lang_morphology(
    lexicon: &Lexicon,
    lang: &str,
    key: &str,
    best: &mut Option<(f32, Vec<SenseCandidate>)>,
) {
    let Some(entries) = lexicon.entries_for_lang(lang) else {
        return;
    };

    // Language-agnostic O(3) root-prefix probe (Section 1.3 item 1):
    // checks if `key` extends a known >= 3-char root by 1..=3 characters,
    // without hardcoded per-language suffix tables.
    let chars: Vec<char> = key.chars().collect();
    let len = chars.len();
    if len < 4 || !chars.iter().all(|ch| ch.is_alphabetic()) {
        return;
    }

    for drop in 1..=3usize {
        if len <= drop || (len - drop) < 3 {
            continue;
        }
        let prefix: String = chars[..(len - drop)].iter().collect();
        if let Some(senses) = entries.get(&prefix) {
            let sim = orthographic_similarity(key, &prefix);
            let replace = match best {
                Some((best_sim, _)) => sim > *best_sim,
                None => true,
            };
            if replace {
                *best = Some((sim, apply_variation_shift(senses, key, &prefix)));
            }
        }
    }
}

fn gather_deletion_candidates(lexicon: &Lexicon, lang: &str, key: &str) -> HashSet<String> {
    let mut pool = HashSet::new();
    let Some(del_index) = lexicon.deletions_for_lang(lang) else {
        return pool;
    };

    if let Some(direct) = del_index.get(key) {
        pool.extend(direct.iter().cloned());
    }

    let chars: Vec<char> = key.chars().collect();
    let len = chars.len();
    if len <= 1 {
        return pool;
    }

    for i in 0..len {
        let del1 = omit_one(&chars, i);
        if let Some(hit) = del_index.get(&del1) {
            pool.extend(hit.iter().cloned());
        }
        if let Some(entries) = lexicon.entries_for_lang(lang)
            && entries.contains_key(&del1)
        {
            pool.insert(del1);
        }
    }

    pool
}

fn evaluate_candidate(
    entries: &std::collections::HashMap<String, Vec<SenseCandidate>>,
    key: &str,
    cand_term: &str,
    threshold: f32,
    best: &mut Option<(f32, Vec<SenseCandidate>)>,
) {
    let sim = orthographic_similarity(key, cand_term);
    if sim < threshold {
        return;
    }

    let replace = match best {
        Some((best_sim, _)) => sim > *best_sim,
        None => true,
    };

    if replace && let Some(senses) = entries.get(cand_term) {
        let shifted = apply_variation_shift(senses, key, cand_term);
        *best = Some((sim, shifted));
    }
}

/// Keeps the same category and subcategory for a near variation while applying a small
/// deterministic offset on `r` so `"break"` and `"breaking"` stay close yet distinct.
fn apply_variation_shift(
    senses: &[SenseCandidate],
    query: &str,
    matched: &str,
) -> Vec<SenseCandidate> {
    if query == matched {
        return senses.to_vec();
    }

    let offset = deterministic_tiny_offset(query);
    senses
        .iter()
        .map(|s| {
            let mut coord = s.coord;
            coord.coord = (coord.coord + offset).rem_euclid(1.0 - f32::EPSILON);
            SenseCandidate {
                coord,
                prior: s.prior,
            }
        })
        .collect()
}

/// Scans `key` from left to right for longest known lexicon components (words and symbols)
/// and derives a composite subcategory (`b_comp = b_1 | ... | b_q`, `r_comp = mean(r_i)`).
fn try_compose_from_components(
    lexicon: &mut Lexicon,
    lang: &str,
    key: &str,
) -> Result<Option<SenseCoord>> {
    let chars: Vec<char> = key.chars().collect();
    let n = chars.len();
    if n < 2 {
        return Ok(None);
    }

    let mut components: Vec<SenseCoord> = Vec::new();
    let mut pos = 0;

    while pos < n {
        let mut matched: Option<(usize, SenseCoord)> = None;
        for end in (pos + 1..=n).rev() {
            // Prevent false 1-letter alphabetic slices inside contiguous words
            // (e.g. "tom" -> "to" + "m"), while still allowing 1-char symbols/digits
            // and isolated 1-letter identifiers next to symbols (e.g. "a_b").
            if end - pos == 1 && chars[pos].is_alphabetic() {
                let left_alpha = pos > 0 && chars[pos - 1].is_alphabetic();
                let right_alpha = end < n && chars[end].is_alphabetic();
                if left_alpha || right_alpha {
                    continue;
                }
            }
            let slice: String = chars[pos..end].iter().collect();
            if let Some(senses) = lookup_with_en_fallback(lexicon, lang, &slice)
                && let Some(primary) = primary_sense(senses)
            {
                matched = Some((end, primary));
                break;
            }
        }

        match matched {
            Some((next_pos, coord)) => {
                components.push(coord);
                pos = next_pos;
            }
            None => return Ok(None),
        }
    }

    if components.len() >= 2 {
        let composed = lexicon.get_or_create_composite(lang, key, &components)?;
        return Ok(Some(composed));
    }

    Ok(None)
}

fn primary_sense(senses: &[SenseCandidate]) -> Option<SenseCoord> {
    senses
        .iter()
        .max_by(|a, b| a.prior.total_cmp(&b.prior))
        .map(|s| s.coord)
}

/// Assigns an unseen term to an emergent structural-root subcategory (`p3` prefix with
/// `p2` hierarchical 32-of-64 bitmask sharing, or numeric length bucket), distinguished by
/// fine coordinate `r`. Works identically for any language (`en`, `pt`, etc.) with zero
/// external dictionary required.
fn create_novel_subcategory(lexicon: &mut Lexicon, lang: &str, key: &str) -> Result<SenseCoord> {
    let cat = lexicon.get_or_create_category("dynamic")?;
    let (group_parent, sub_name) = emergent_structural_bucket(key);
    let bitmask = balanced_subcategory_mask(&group_parent, &sub_name);
    let r = deterministic_unit_coord(key);
    let sub_id = lexicon.get_or_create_subcategory(cat, &sub_name, bitmask)?;
    let coord = SenseCoord::new(cat, sub_id, r, bitmask)?;
    lexicon.insert_entry(lang, key, SenseCandidate::new(coord, 1.0)?, Some(key))?;
    Ok(coord)
}

fn emergent_structural_bucket(key: &str) -> (String, String) {
    if key.chars().all(|c| c.is_ascii_digit()) {
        let len_bucket = key.len().min(4);
        return ("num".to_string(), format!("num_{len_bucket}"));
    }

    let chars: Vec<char> = key.chars().filter(|c| c.is_alphanumeric()).collect();
    if chars.len() >= 3 {
        let p2: String = chars[..2].iter().collect();
        let p3: String = chars[..3].iter().collect();
        return (format!("root_{p2}"), format!("root_{p3}"));
    }
    if chars.len() == 2 {
        let p2: String = chars.iter().collect();
        return (format!("root_{p2}"), format!("short_{p2}"));
    }
    ("short".to_string(), "short_1".to_string())
}

fn deterministic_tiny_offset(text: &str) -> f32 {
    let h = fnv1a64(text);
    (((h % 99) + 1) as f32) * 0.0005
}

fn deterministic_unit_coord(text: &str) -> f32 {
    let h = fnv1a64(text);
    ((h % 10_000) as f32) / 10_000.0
}
