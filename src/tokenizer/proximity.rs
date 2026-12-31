//! Orthographic proximity (Damerau-Levenshtein), deletion-signature candidate lookup,
//! and natural dynamic subcategory composition.
//!
//! Implements Sections 1.3 and 1.4 of the `axonr` mathematical specification.

use std::cell::RefCell;
use std::collections::HashSet;

use crate::error::Result;
use crate::tokenizer::lexicon::{Lexicon, fnv1a64, normalize_key, omit_one};
use crate::tokenizer::sense::{SenseCandidate, SenseCoord};

struct SubcatVoteScratch {
    votes: Vec<u8>,
    epoch: Vec<u32>,
    touched: Vec<u32>,
    cur_epoch: u32,
}

impl SubcatVoteScratch {
    const fn new() -> Self {
        Self {
            votes: Vec::new(),
            epoch: Vec::new(),
            touched: Vec::new(),
            cur_epoch: 0,
        }
    }
}

thread_local! {
    static SUBCAT_VOTE_SCRATCH: RefCell<SubcatVoteScratch> = const { RefCell::new(SubcatVoteScratch::new()) };
    static DL_DP_SCRATCH: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
}

fn dl_distance<T: PartialEq>(a: &[T], b: &[T]) -> usize {
    let m = a.len();
    let n = b.len();

    if m == 0 {
        return n;
    }
    if n == 0 {
        return m;
    }

    let width = n + 1;
    let needed = (m + 1) * width;
    DL_DP_SCRATCH.with(|cell| {
        let mut dp = cell.borrow_mut();
        if dp.len() < needed {
            dp.resize(needed, 0);
        }
        for i in 0..=m {
            dp[i * width] = i;
        }
        for (j, cell_val) in dp.iter_mut().enumerate().take(n + 1) {
            *cell_val = j;
        }

        for i in 1..=m {
            for j in 1..=n {
                let cost = usize::from(a[i - 1] != b[j - 1]);
                let del = dp[(i - 1) * width + j] + 1;
                let ins = dp[i * width + (j - 1)] + 1;
                let sub = dp[(i - 1) * width + (j - 1)] + cost;
                let mut best = del.min(ins).min(sub);

                if i > 1 && j > 1 && a[i - 1] == b[j - 2] && a[i - 2] == b[j - 1] {
                    let trans = dp[(i - 2) * width + (j - 2)] + 1;
                    best = best.min(trans);
                }

                dp[i * width + j] = best;
            }
        }

        dp[m * width + n]
    })
}

/// Computes the Damerau-Levenshtein distance `d_DL(a, b)` over Unicode scalar values.
///
/// Counts single-character insertions, deletions, substitutions, and adjacent
/// transpositions (`"ab"` <-> `"ba"`).
pub fn damerau_levenshtein(a: &str, b: &str) -> usize {
    if a.is_ascii() && b.is_ascii() {
        return dl_distance(a.as_bytes(), b.as_bytes());
    }
    let a_chars: Vec<char> = a.chars().collect();
    let b_chars: Vec<char> = b.chars().collect();
    dl_distance(&a_chars, &b_chars)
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
    resolve_term_candidates_with_key(lexicon, lang, raw_term, &key, similarity_threshold)
}

pub(crate) fn resolve_term_candidates_with_key(
    lexicon: &mut Lexicon,
    lang: &str,
    raw_term: &str,
    key: &str,
    similarity_threshold: f32,
) -> Result<Vec<SenseCandidate>> {
    if let Some(exact) = lookup_with_en_fallback(lexicon, lang, key) {
        return Ok(exact.to_vec());
    }

    if let Some((cand_term, near)) = find_nearest_entry(lexicon, lang, key, similarity_threshold) {
        if is_alphabetic_extension(key, &cand_term) {
            register_extension_entries(lexicon, lang, key, &near)?;
            return Ok(near);
        }
        if is_transposition(key, &cand_term) {
            return Ok(near);
        }
    }

    // Compound identifiers with camelCase transitions (e.g. "userName") or internal symbols
    // (e.g. "user_name") compose naturally from their dictionary components first.
    if has_composite_boundary(raw_term)
        && let Some(composed) = try_compose_from_components(lexicon, lang, key)?
    {
        return Ok(vec![SenseCandidate::new(composed, 1.0)?]);
    }

    // Section 1.3 item 1: close-root variation (1..=3 chars longer than a known root)
    // stays in the root's subcategory with shifted r, and registers in decode_table so
    // inflected forms (e.g. "apples", "breaking") can also be generated on output.
    if let Some(inflected) = find_morphological_variation(lexicon, lang, key) {
        register_extension_entries(lexicon, lang, key, &inflected)?;
        return Ok(inflected);
    }

    if let Some(composed) = try_compose_from_components(lexicon, lang, key)? {
        return Ok(vec![SenseCandidate::new(composed, 1.0)?]);
    }

    let created = create_novel_subcategory(lexicon, lang, key)?;
    Ok(vec![SenseCandidate::new(created, 1.0)?])
}

#[inline]
fn is_transposition(a: &str, b: &str) -> bool {
    if a == b {
        return false;
    }
    if a.is_ascii() && b.is_ascii() {
        if a.len() != b.len() {
            return false;
        }
        let mut counts = [0i32; 128];
        for &byte in a.as_bytes() {
            counts[byte as usize] += 1;
        }
        for &byte in b.as_bytes() {
            counts[byte as usize] -= 1;
        }
        return counts.iter().all(|&c| c == 0);
    }
    let mut ca: Vec<char> = a.chars().collect();
    let mut cb: Vec<char> = b.chars().collect();
    if ca.len() != cb.len() {
        return false;
    }
    ca.sort_unstable();
    cb.sort_unstable();
    ca == cb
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

#[inline]
fn is_alphabetic_extension(key: &str, root: &str) -> bool {
    key.len() > root.len()
        && key.starts_with(root)
        && root.chars().count() >= 4
        && key.chars().all(|c| c.is_alphabetic())
}

fn register_extension_entries(
    lexicon: &mut Lexicon,
    lang: &str,
    key: &str,
    candidates: &[SenseCandidate],
) -> Result<()> {
    let en_anchor = if lang.eq_ignore_ascii_case("en") {
        Some(key)
    } else {
        None
    };
    for cand in candidates {
        lexicon.insert_entry(lang, key, *cand, en_anchor)?;
    }
    Ok(())
}

fn find_nearest_entry(
    lexicon: &Lexicon,
    lang: &str,
    key: &str,
    threshold: f32,
) -> Option<(String, Vec<SenseCandidate>)> {
    let mut best: Option<(f32, String, Vec<SenseCandidate>)> = None;
    search_lang_nearest(lexicon, lang, key, threshold, &mut best);

    if best.is_none() && !lang.eq_ignore_ascii_case("en") {
        search_lang_nearest(lexicon, "en", key, threshold, &mut best);
    }

    best.map(|(_, term, candidates)| (term, candidates))
}

fn search_lang_nearest(
    lexicon: &Lexicon,
    lang: &str,
    key: &str,
    threshold: f32,
    best: &mut Option<(f32, String, Vec<SenseCandidate>)>,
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
    // checks if `key` extends a known >= 4-char root by 1..=3 characters,
    // without hardcoded per-language suffix tables.
    if key.is_ascii() {
        let bytes = key.as_bytes();
        let len = bytes.len();
        if len < 5 || !bytes.iter().all(|b| b.is_ascii_alphabetic()) {
            return;
        }
        for drop in 1..=3usize {
            if len <= drop || (len - drop) < 4 {
                continue;
            }
            let prefix = &key[..(len - drop)];
            if let Some(senses) = entries.get(prefix) {
                let sim = orthographic_similarity(key, prefix);
                let replace = match best {
                    Some((best_sim, _)) => sim > *best_sim,
                    None => true,
                };
                if replace {
                    *best = Some((sim, apply_variation_shift(senses, key, prefix)));
                }
            }
        }
        return;
    }

    let chars: Vec<char> = key.chars().collect();
    let len = chars.len();
    if len < 5 || !chars.iter().all(|ch| ch.is_alphabetic()) {
        return;
    }

    for drop in 1..=3usize {
        if len <= drop || (len - drop) < 4 {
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
    best: &mut Option<(f32, String, Vec<SenseCandidate>)>,
) {
    let sim = orthographic_similarity(key, cand_term);
    if sim < threshold {
        return;
    }

    let replace = match best {
        Some((best_sim, _, _)) => sim > *best_sim,
        None => true,
    };

    if replace && let Some(senses) = entries.get(cand_term) {
        let shifted = apply_variation_shift(senses, key, cand_term);
        *best = Some((sim, cand_term.to_string(), shifted));
    }
}

/// Keeps the same category and subcategory for a near variation while applying an
/// edit-distance-ordered offset on `r` so closer inflections stay strictly nearer the root.
fn apply_variation_shift(
    senses: &[SenseCandidate],
    query: &str,
    matched: &str,
) -> Vec<SenseCandidate> {
    if query == matched {
        return senses.to_vec();
    }

    senses
        .iter()
        .map(|s| {
            let mut coord = s.coord;
            coord.coord = proximity_shifted_coord(coord.coord, query, matched);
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

const SUBCATEGORY_JOIN_JACCARD: f32 = 0.60;
const CATEGORY_JOIN_JACCARD: f32 = 0.50;

fn new_emergent_category(
    lexicon: &mut Lexicon,
    key: &str,
    term_mask: u64,
) -> Result<(u32, u32, u64, f32)> {
    let cat_name = format!("c_{}", lexicon.categories().len());
    let cat_id = lexicon.get_or_create_category(&cat_name)?;
    let sub_name = format!("s_{}", lexicon.subcategories().len());
    let sub_id = lexicon.get_or_create_subcategory(cat_id, &sub_name, term_mask)?;
    Ok((cat_id, sub_id, term_mask, deterministic_unit_coord(key)))
}

/// Resolves an unseen term purely via live binary Jaccard proximity (Section 1.6) against
/// existing categories and subcategories:
/// - `jaccard >= 0.60` and within list-size distance gate: joins the closest `(category, subcategory)`.
/// - `0.50 <= jaccard < 0.60`: creates a new subcategory inside the closest existing macro category.
/// - Otherwise: creates a new emergent macro category automatically.
fn create_novel_subcategory(lexicon: &mut Lexicon, lang: &str, key: &str) -> Result<SenseCoord> {
    let term_mask = emergent_term_mask(key);
    let closest = find_closest_subcategory(lexicon, term_mask);
    let is_single_char = key.chars().count() == 1;
    let (cat, sub_id, final_mask, r) = match closest {
        Some((sub_id, cat_id, sub_mask, jaccard))
            if !is_single_char && jaccard >= SUBCATEGORY_JOIN_JACCARD =>
        {
            if let Some(anchored_r) = anchor_coord_in_subcategory(lexicon, lang, sub_id, key) {
                (cat_id, sub_id, sub_mask, anchored_r)
            } else {
                new_emergent_category(lexicon, key, term_mask)?
            }
        }
        Some((_, cat_id, sub_mask, jaccard)) if jaccard >= CATEGORY_JOIN_JACCARD => {
            let sub_name = format!("s_{}", lexicon.subcategories().len());
            let blended = blend_balanced_masks(sub_mask, term_mask);
            let sub_id = lexicon.get_or_create_subcategory(cat_id, &sub_name, blended)?;
            (cat_id, sub_id, blended, deterministic_unit_coord(key))
        }
        _ => new_emergent_category(lexicon, key, term_mask)?,
    };

    let coord = SenseCoord::new(cat, sub_id, r, final_mask)?;
    lexicon.insert_entry(lang, key, SenseCandidate::new(coord, 1.0)?, Some(key))?;
    Ok(coord)
}

#[inline]
fn bitmask_jaccard(a: u64, b: u64) -> f32 {
    let union = (a | b).count_ones();
    if union == 0 {
        0.0
    } else {
        (a & b).count_ones() as f32 / union as f32
    }
}

fn find_closest_subcategory(lexicon: &Lexicon, mask: u64) -> Option<(u32, u32, u64, f32)> {
    let subs = lexicon.subcategories();
    if subs.is_empty() {
        return None;
    }

    if subs.len() <= 256 || mask == 0 {
        let mut best: Option<(u32, u32, u64, f32)> = None;
        for sub in subs {
            let j = bitmask_jaccard(mask, sub.bitmask);
            let replace = match best {
                None => true,
                Some((_, _, _, best_j)) => j > best_j,
            };
            if replace {
                best = Some((sub.id, sub.category, sub.bitmask, j));
            }
        }
        return best;
    }

    // Use the 64-bit inverted index to score only subcategories sharing high bit overlap.
    let buckets = lexicon.subcategory_bit_buckets();
    SUBCAT_VOTE_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        if scratch.votes.len() < subs.len() {
            scratch.votes.resize(subs.len(), 0);
            scratch.epoch.resize(subs.len(), 0);
        }
        if scratch.cur_epoch == u32::MAX {
            scratch.epoch.fill(0);
            scratch.cur_epoch = 1;
        } else {
            scratch.cur_epoch += 1;
        }
        let cur_epoch = scratch.cur_epoch;
        scratch.touched.clear();

        let mut max_votes = 0u8;
        let SubcatVoteScratch {
            votes,
            epoch,
            touched,
            ..
        } = &mut *scratch;

        for (b, bucket) in buckets.iter().enumerate() {
            if ((mask >> b) & 1) == 1 {
                for &sub_id in bucket {
                    let idx = sub_id as usize;
                    let v = if epoch[idx] != cur_epoch {
                        epoch[idx] = cur_epoch;
                        votes[idx] = 1;
                        touched.push(sub_id);
                        1
                    } else {
                        let next = votes[idx].saturating_add(1);
                        votes[idx] = next;
                        next
                    };
                    if v > max_votes {
                        max_votes = v;
                    }
                }
            }
        }

        let min_votes = max_votes.saturating_sub(6).max(1);
        let mut best: Option<(u32, u32, u64, f32)> = None;
        for &sub_id in touched.iter() {
            let idx = sub_id as usize;
            if votes[idx] < min_votes {
                continue;
            }
            let sub = &subs[idx];
            let j = bitmask_jaccard(mask, sub.bitmask);
            let replace = match best {
                None => true,
                Some((best_id, _, _, best_j)) => {
                    j > best_j || (j == best_j && sub.id < best_id)
                }
            };
            if replace {
                best = Some((sub.id, sub.category, sub.bitmask, j));
            }
        }
        best
    })
}

/// Computes a balanced 32-of-64 structural bitmask from character n-gram votes so related
/// terms naturally share bits and yield high live Jaccard proximity without hardcoded buckets.
fn emergent_term_mask(key: &str) -> u64 {
    let mut votes = [0i32; 64];

    let mut accumulate_feature = |seed: u64, weight: i32, steps: usize| {
        let mut h = seed;
        for _ in 0..steps {
            h ^= h >> 12;
            h ^= h << 25;
            h ^= h >> 27;
            let bit = (h.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 58) as usize;
            votes[bit] += weight;
        }
    };

    if key.is_ascii() {
        let bytes = key.as_bytes();
        let key_steps = if bytes.len() <= 3 { 20 } else { 12 };
        accumulate_feature(fnv1a64(key), 8, key_steps);
        if bytes.len() >= 3 {
            let buf = [b'p', b'3', b':', bytes[0], bytes[1], bytes[2]];
            if let Ok(s) = std::str::from_utf8(&buf) {
                accumulate_feature(fnv1a64(s), 4, 8);
            }
        }
        if bytes.len() >= 4 {
            let buf = [b'p', b'4', b':', bytes[0], bytes[1], bytes[2], bytes[3]];
            if let Ok(s) = std::str::from_utf8(&buf) {
                accumulate_feature(fnv1a64(s), 5, 8);
            }
        }
        for w in bytes.windows(2) {
            if let Ok(s) = std::str::from_utf8(w) {
                accumulate_feature(fnv1a64(s), 2, 8);
            }
        }
        for w in bytes.windows(3) {
            if let Ok(s) = std::str::from_utf8(w) {
                accumulate_feature(fnv1a64(s), 4, 8);
            }
        }
        if bytes.iter().all(|b| b.is_ascii_digit()) {
            accumulate_feature(0x9E37_79B9_7F4A_7C15_u64, 3, 16);
        }
        return select_top_32_bits(&votes, fnv1a64(key));
    }

    let chars: Vec<char> = key.chars().collect();
    let key_steps = if chars.len() <= 3 { 20 } else { 12 };
    accumulate_feature(fnv1a64(key), 8, key_steps);
    if chars.len() >= 3 {
        let prefix3: String = chars[..3].iter().collect();
        accumulate_feature(fnv1a64(&format!("p3:{prefix3}")), 4, 8);
    }
    if chars.len() >= 4 {
        let prefix4: String = chars[..4].iter().collect();
        accumulate_feature(fnv1a64(&format!("p4:{prefix4}")), 5, 8);
    }
    for w in chars.windows(2) {
        let s: String = w.iter().collect();
        accumulate_feature(fnv1a64(&s), 2, 8);
    }
    for w in chars.windows(3) {
        let s: String = w.iter().collect();
        accumulate_feature(fnv1a64(&s), 4, 8);
    }
    if key.chars().all(|c| c.is_ascii_digit()) {
        accumulate_feature(0x9E37_79B9_7F4A_7C15_u64, 3, 16);
    }

    select_top_32_bits(&votes, fnv1a64(key))
}

/// Blends an existing subcategory mask with a new term's mask while preserving exactly 32 bits
/// and ensuring the resulting subcategory mask stays distinct from `parent_mask` whenever
/// `parent_mask != term_mask`.
fn blend_balanced_masks(parent_mask: u64, term_mask: u64) -> u64 {
    let mut votes = [0i32; 64];
    for (bit, vote) in votes.iter_mut().enumerate() {
        let p = ((parent_mask >> bit) & 1) as i32;
        let t = ((term_mask >> bit) & 1) as i32;
        *vote = p + t;
    }
    let blended = select_top_32_bits(&votes, parent_mask ^ term_mask);
    if blended == parent_mask && term_mask != parent_mask {
        // Flip one bit from parent-only to term-only so sibling subcategories never collide
        let drop_bit = (parent_mask & !term_mask).trailing_zeros();
        let add_bit = (term_mask & !parent_mask).trailing_zeros();
        if drop_bit < 64 && add_bit < 64 {
            return (blended & !(1u64 << drop_bit)) | (1u64 << add_bit);
        }
    }
    blended
}

fn select_top_32_bits(votes: &[i32; 64], tie_seed: u64) -> u64 {
    let mut order: [usize; 64] = core::array::from_fn(|i| i);
    order.sort_unstable_by(|&a, &b| {
        votes[b].cmp(&votes[a]).then_with(|| {
            let ta = ((tie_seed >> a) & 1) ^ (a as u64 & 1);
            let tb = ((tie_seed >> b) & 1) ^ (b as u64 & 1);
            tb.cmp(&ta).then_with(|| a.cmp(&b))
        })
    });
    let mut mask = 0u64;
    for &bit in &order[..32] {
        mask |= 1u64 << bit;
    }
    mask
}

fn anchor_coord_in_subcategory(
    lexicon: &Lexicon,
    lang: &str,
    sub_id: u32,
    key: &str,
) -> Option<f32> {
    let table = lexicon
        .decode_table(lang, sub_id)
        .or_else(|| (!lang.eq_ignore_ascii_case("en")).then(|| lexicon.decode_table("en", sub_id)).flatten())?;
    let mut best: Option<(f32, usize, f32, &str)> = None;
    for (r_anchor, term) in table {
        let sim = orthographic_similarity(key, term);
        let dist = damerau_levenshtein(key, term);
        let replace = match best {
            None => true,
            Some((best_sim, best_dist, _, _)) => sim > best_sim || (sim == best_sim && dist < best_dist),
        };
        if replace {
            best = Some((sim, dist, *r_anchor, term.as_str()));
        }
    }
    let min_sim = 1.0 - 1.0 / (table.len() as f32 + 1.0);
    best.filter(|(best_sim, _, _, _)| *best_sim >= min_sim)
        .map(|(_, _, anchor_r, anchor_term)| proximity_shifted_coord(anchor_r, key, anchor_term))
}

fn proximity_shifted_coord(base_r: f32, query: &str, anchor: &str) -> f32 {
    if query == anchor {
        return base_r;
    }
    let dist = damerau_levenshtein(query, anchor);
    let h = fnv1a64(query);
    let offset = match dist {
        0 => 0.0,
        1 => 0.06 + ((h % 30) as f32) * 0.001,
        2 => 0.10 + ((h % 30) as f32) * 0.001,
        _ => 0.14 + ((h % 35) as f32) * 0.001,
    };
    let shifted = base_r + offset;
    if shifted < 1.0 - f32::EPSILON {
        shifted
    } else {
        (base_r - offset).max(0.0)
    }
}

fn deterministic_unit_coord(text: &str) -> f32 {
    let h = fnv1a64(text);
    ((h % 10_000) as f32) / 10_000.0
}
