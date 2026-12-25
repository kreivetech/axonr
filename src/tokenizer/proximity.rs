//! Orthographic proximity (Damerau-Levenshtein), deletion-signature candidate lookup,
//! and natural dynamic subcategory composition.
//!
//! Implements Sections 1.3 and 1.4 of the `axonr` mathematical specification.

use std::collections::HashSet;

use crate::error::Result;
use crate::tokenizer::lexicon::{
    Lexicon, balanced_mask_from_text, fnv1a64, normalize_key, omit_one,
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
/// dynamic composite subcategory derivation, or morphological variation before emission.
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

    if let Some(composed) = try_compose_from_components(lexicon, lang, &key)? {
        return Ok(vec![SenseCandidate::new(composed, 1.0)?]);
    }

    if let Some(inflected) = find_morphological_variation(lexicon, lang, &key) {
        return Ok(inflected);
    }

    let created = create_novel_subcategory(lexicon, lang, &key)?;
    Ok(vec![SenseCandidate::new(created, 1.0)?])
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

    // O(1) direct root/stem probes instead of an O(|D|) linear scan over the entire lexicon.
    let chars: Vec<char> = key.chars().collect();
    let len = chars.len();
    if len < 4 {
        return;
    }

    let mut consider = |cand_term: &str| {
        if let Some(senses) = entries.get(cand_term) {
            let sim = orthographic_similarity(key, cand_term);
            let replace = match best {
                Some((best_sim, _)) => sim > *best_sim,
                None => true,
            };
            if replace {
                *best = Some((sim, apply_variation_shift(senses, key, cand_term)));
            }
        }
    };

    // 1. Direct prefix stripping (1..=4 chars, e.g., "breaking" -> "break", "hills" -> "hill")
    for drop in 1..=4usize {
        if len > drop && (len - drop) >= 3 {
            let prefix: String = chars[..(len - drop)].iter().collect();
            consider(&prefix);
        }
    }

    // 2. Common English spelling-change stems (O(1) probes)
    if let Some(stem) = key.strip_suffix("ies").or_else(|| key.strip_suffix("ied"))
        && stem.chars().count() >= 2
    {
        let mut root = String::with_capacity(stem.len() + 1);
        root.push_str(stem);
        root.push('y');
        consider(&root);
    }

    if let Some(stem) = key.strip_suffix("ing").or_else(|| key.strip_suffix("ed"))
        && stem.chars().count() >= 2
    {
        // Dropped silent 'e': "making" -> "make", "decided" -> "decide"
        let mut with_e = String::with_capacity(stem.len() + 1);
        with_e.push_str(stem);
        with_e.push('e');
        consider(&with_e);

        // Doubled final consonant: "running" -> "run", "stopped" -> "stop"
        let stem_chars: Vec<char> = stem.chars().collect();
        let slen = stem_chars.len();
        if slen >= 3 && stem_chars[slen - 1] == stem_chars[slen - 2] {
            let undoubled: String = stem_chars[..(slen - 1)].iter().collect();
            consider(&undoubled);
        }
    }

    if let Some(stem) = key.strip_suffix("es")
        && stem.chars().count() >= 2
    {
        consider(stem);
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
            pool.insert(del1.clone());
        }

        if len >= 3 && len <= 16 {
            let del1_chars: Vec<char> = del1.chars().collect();
            for j in i..del1_chars.len() {
                let del2 = omit_one(&del1_chars, j);
                if let Some(hit) = del_index.get(&del2) {
                    pool.extend(hit.iter().cloned());
                }
            }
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

/// Creates a deterministic dynamic subcategory for a completely unseen novel term.
fn create_novel_subcategory(lexicon: &mut Lexicon, lang: &str, key: &str) -> Result<SenseCoord> {
    let cat = lexicon.get_or_create_category("dynamic")?;
    let bitmask = fnv1a_sparse_mask(key);
    let r = deterministic_unit_coord(key);
    let sub_id = lexicon.get_or_create_subcategory(cat, key, bitmask)?;
    let coord = SenseCoord::new(cat, sub_id, r, bitmask)?;
    lexicon.insert_entry(lang, key, SenseCandidate::new(coord, 1.0)?, Some(key))?;
    Ok(coord)
}

fn deterministic_tiny_offset(text: &str) -> f32 {
    let h = fnv1a64(text);
    ((h % 100) as f32) * 0.0005
}

fn deterministic_unit_coord(text: &str) -> f32 {
    let h = fnv1a64(text);
    ((h % 10_000) as f32) / 10_000.0
}

/// Produces a balanced 64-bit signature (32 ones, 32 zeros) from FNV-1a hash
/// so dynamic subcategories never suffer sparse-bit bias during decoding.
fn fnv1a_sparse_mask(text: &str) -> u64 {
    balanced_mask_from_text(text)
}
