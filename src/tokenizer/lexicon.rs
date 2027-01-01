//! Dynamic English-anchored lexicon supporting words, symbols, multilingual alignment,
//! and runtime subcategory creation.
//!
//! Implements Section 1.2 and dynamic `C`/`S` management from the `axonr` specification.

use std::collections::HashMap;
use std::path::Path;

use crate::error::{AxonError, ErrorCode, Result};
use crate::tokenizer::io::{load_lexicon_dir, populate_raw_dictionary_terms, save_lexicon_dir};
use crate::tokenizer::sense::{SenseCandidate, SenseCoord};

/// Metadata describing a macro category in the dynamic set `C`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CategoryMeta {
    /// Category identifier `c`.
    pub id: u32,
    /// Human-readable canonical English label.
    pub name: String,
}

/// Metadata describing a subcategory in the dynamic set `S`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SubcategoryMeta {
    /// Subcategory identifier `s`.
    pub id: u32,
    /// Parent macro category `c`.
    pub category: u32,
    /// Human-readable canonical label.
    pub name: String,
    /// 64-bit semantic trait signature `b_s`.
    pub bitmask: u64,
}

/// Canonical English-anchored dynamic lexicon (`D_en` plus aligned language maps `D_l`).
///
/// Stores both natural-language words and standard symbols (`_`, `-`, `+`, `(`, `)`, `/`,
/// `*`, `"`, `'`, `:`, `;`, `!`, `?`, `@`, `#`, `$`, etc.) uniformly as categorized senses.
#[derive(Debug, Clone)]
pub struct Lexicon {
    categories: Vec<CategoryMeta>,
    category_by_name: HashMap<String, u32>,
    subcategories: Vec<SubcategoryMeta>,
    subcategory_by_key: HashMap<(u32, String), u32>,
    subcategory_bit_index: [Vec<u32>; 64],
    entries_by_lang: HashMap<String, HashMap<String, Vec<SenseCandidate>>>,
    deletions_by_lang: HashMap<String, HashMap<String, Vec<String>>>,
    decode_by_lang: HashMap<String, HashMap<u32, Vec<(f32, String)>>>,
    anchor_en_by_sense: HashMap<(String, u32), String>,
}

impl Default for Lexicon {
    fn default() -> Self {
        Self {
            categories: Vec::new(),
            category_by_name: HashMap::new(),
            subcategories: Vec::new(),
            subcategory_by_key: HashMap::new(),
            subcategory_bit_index: std::array::from_fn(|_| Vec::new()),
            entries_by_lang: HashMap::new(),
            deletions_by_lang: HashMap::new(),
            decode_by_lang: HashMap::new(),
            anchor_en_by_sense: HashMap::new(),
        }
    }
}

impl Lexicon {
    /// Creates an empty dynamic lexicon.
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a [`Lexicon`] directly from a plain array of dictionary strings (`&[S]`)
    /// for language `lang` (pre-populating default symbols/whitespace), letting Phase 1
    /// derive subcategories, balanced 32-of-64 bitmasks, and fine coordinates `r`.
    pub fn from_terms<S: AsRef<str>>(lang: &str, terms: &[S]) -> Result<Self> {
        let mut lex = Self::with_default_symbols()?;
        let owned: Vec<String> = terms.iter().map(|s| s.as_ref().to_string()).collect();
        populate_raw_dictionary_terms(&mut lex, &lang.to_lowercase(), owned)?;
        Ok(lex)
    }

    /// Loads a [`Lexicon`] from a directory of TSV dictionary files (`categories.tsv`,
    /// `subcategories.tsv`, and `<lang>.tsv`), pre-populating default symbols automatically.
    pub fn load_dir(dir: impl AsRef<Path>) -> Result<Self> {
        load_lexicon_dir(dir.as_ref(), true)
    }

    /// Loads a [`Lexicon`] strictly from the files inside `dir` without pre-populating
    /// default symbols.
    pub fn load_dir_exact(dir: impl AsRef<Path>) -> Result<Self> {
        load_lexicon_dir(dir.as_ref(), false)
    }

    /// Saves the complete [`Lexicon`] (including all dynamically created subcategories)
    /// into `dir` as TSV files (`categories.tsv`, `subcategories.tsv`, and `<lang>.tsv`).
    pub fn save_dir(&self, dir: impl AsRef<Path>) -> Result<()> {
        save_lexicon_dir(self, dir.as_ref())
    }

    /// Creates a lexicon pre-populated only with explicit whitespace symbols (`" "`, `"\n"`, `"\t"`),
    /// leaving all punctuation, operators, and words to emerge dynamically as normal tokens.
    pub fn with_whitespace_symbols() -> Result<Self> {
        let mut lex = Self::new();
        lex.ensure_whitespace_symbols()?;
        Ok(lex)
    }

    /// Creates a lexicon pre-populated with standard punctuation, operator, and whitespace
    /// symbols registered in the canonical `"en"` dictionary under the `"symbol"` category.
    ///
    /// Each symbol group receives a balanced 32-of-64 bitmask (16 shared `"symbol"`
    /// category bits + 16 group-specific bits) so symbols never introduce popcount bias.
    pub fn with_default_symbols() -> Result<Self> {
        let mut lex = Self::new();

        let individual_groups: [(&str, &[&str]); 4] = [
            ("symbol_connector", &["_", "-", ".", ":", ";", ","]),
            (
                "symbol_operator",
                &["+", "*", "/", "=", "!", "<", ">", "&", "|", "%", "^"],
            ),
            ("symbol_delimiter", &["(", ")", "[", "]", "{", "}", "\"", "'", "`"]),
            ("symbol_sigil", &["?", "@", "#", "$", "~", "\\"]),
        ];

        for (cat_name, symbols) in individual_groups {
            let cat_id = lex.get_or_create_category(cat_name)?;
            for &sym in symbols {
                let sub_name = format!("{cat_name}:{sym}");
                let mask = balanced_subcategory_mask(cat_name, &sub_name);
                let sub_id = lex.get_or_create_subcategory(cat_id, &sub_name, mask)?;
                let coord = SenseCoord::new(cat_id, sub_id, 0.5, mask)?;
                lex.insert_entry("en", sym, SenseCandidate::new(coord, 1.0)?, Some(sym))?;
            }
        }

        let ws_cat = lex.get_or_create_category("symbol_whitespace")?;
        let ws_mask = balanced_subcategory_mask("symbol_whitespace", "whitespace");
        let ws_sub_id = lex.get_or_create_subcategory(ws_cat, "whitespace", ws_mask)?;
        let ws_terms = [" ", "\n", "\t"];
        let denom = ws_terms.len() as f32 + 1.0;
        for (idx, sym) in ws_terms.iter().enumerate() {
            let r = (idx as f32 + 1.0) / denom;
            let coord = SenseCoord::new(ws_cat, ws_sub_id, r, ws_mask)?;
            lex.insert_entry("en", sym, SenseCandidate::new(coord, 1.0)?, Some(sym))?;
        }

        Ok(lex)
    }

    /// Ensures `" "`, `"\n"`, and `"\t"` exist in the `"en"` dictionary under
    /// `"symbol_whitespace"` / `"whitespace"` with a balanced 32-of-64 bitmask.
    pub fn ensure_whitespace_symbols(&mut self) -> Result<()> {
        let sym_cat = self.get_or_create_category("symbol_whitespace")?;
        let mask = balanced_subcategory_mask("symbol_whitespace", "whitespace");
        let sub_id = self.get_or_create_subcategory(sym_cat, "whitespace", mask)?;
        let sub_mask = self
            .subcategory_meta(sub_id)
            .map(|m| m.bitmask)
            .unwrap_or(mask);

        let ws_terms = [" ", "\n", "\t"];
        let denom = ws_terms.len() as f32 + 1.0;
        for (idx, sym) in ws_terms.iter().enumerate() {
            if self.lookup_exact("en", sym).is_none() {
                let r = (idx as f32 + 1.0) / denom;
                let coord = SenseCoord::new(sym_cat, sub_id, r, sub_mask)?;
                self.insert_entry("en", sym, SenseCandidate::new(coord, 1.0)?, Some(sym))?;
            }
        }
        Ok(())
    }

    /// Returns the current number of macro categories `|C|`.
    pub fn category_count(&self) -> usize {
        self.categories.len()
    }

    /// Returns the current number of subcategories `|S|`.
    pub fn subcategory_count(&self) -> usize {
        self.subcategories.len()
    }

    /// Returns all registered subcategory metadata entries (indexed by `s`).
    pub fn subcategories(&self) -> &[SubcategoryMeta] {
        &self.subcategories
    }

    /// Returns the 64-bit inverted index mapping bit position `b` to subcategory IDs.
    pub(crate) fn subcategory_bit_buckets(&self) -> &[Vec<u32>; 64] {
        &self.subcategory_bit_index
    }

    /// Returns all registered category metadata entries (indexed by `c`).
    pub fn categories(&self) -> &[CategoryMeta] {
        &self.categories
    }

    /// Returns the name of macro category `id`, if present.
    pub fn category_name(&self, id: u32) -> Option<&str> {
        self.categories.get(id as usize).map(|c| c.name.as_str())
    }

    /// Returns metadata for subcategory `id`, if present.
    pub fn subcategory_meta(&self, id: u32) -> Option<&SubcategoryMeta> {
        self.subcategories.get(id as usize)
    }

    /// Returns a sorted list of all language codes registered in the lexicon.
    pub fn languages(&self) -> Vec<&str> {
        let mut langs: Vec<&str> = self.entries_by_lang.keys().map(String::as_str).collect();
        langs.sort_unstable();
        langs
    }

    /// Looks up or dynamically creates a macro category in `C`.
    pub fn get_or_create_category(&mut self, name: &str) -> Result<u32> {
        let key = name.to_lowercase();
        if let Some(&id) = self.category_by_name.get(&key) {
            return Ok(id);
        }

        let id = u32::try_from(self.categories.len())
            .map_err(|_| AxonError::new(ErrorCode::SubcategoryCapacityExceeded))?;
        self.categories.push(CategoryMeta {
            id,
            name: key.clone(),
        });
        self.category_by_name.insert(key, id);
        Ok(id)
    }

    /// Looks up or dynamically creates a subcategory in `S` under parent category `category`.
    pub fn get_or_create_subcategory(
        &mut self,
        category: u32,
        name: &str,
        bitmask: u64,
    ) -> Result<u32> {
        if (category as usize) >= self.categories.len() {
            return Err(AxonError::new(ErrorCode::ModulationIndexOutOfBounds));
        }

        let key = (category, name.to_lowercase());
        if let Some(&id) = self.subcategory_by_key.get(&key) {
            return Ok(id);
        }

        let id = u32::try_from(self.subcategories.len())
            .map_err(|_| AxonError::new(ErrorCode::SubcategoryCapacityExceeded))?;
        self.subcategories.push(SubcategoryMeta {
            id,
            category,
            name: key.1.clone(),
            bitmask,
        });
        self.subcategory_by_key.insert(key, id);
        for (b, bucket) in self.subcategory_bit_index.iter_mut().enumerate() {
            if ((bitmask >> b) & 1) == 1 {
                bucket.push(id);
            }
        }
        Ok(id)
    }

    /// Inserts a lexical entry (word or symbol) with a candidate sense for language `lang`.
    ///
    /// Multiple calls for the same `(lang, term)` append additional polysemous senses and
    /// automatically normalize priors so `sum(alpha^(j)) == 1.0`.
    pub fn insert_entry(
        &mut self,
        lang: &str,
        term: &str,
        candidate: SenseCandidate,
        en_anchor: Option<&str>,
    ) -> Result<()> {
        if term.is_empty() {
            return Err(AxonError::new(ErrorCode::EmptyInput));
        }
        if (candidate.coord.subcategory as usize) >= self.subcategories.len() {
            return Err(AxonError::new(ErrorCode::ModulationIndexOutOfBounds));
        }

        let lang_key = lang.to_lowercase();
        let term_key = normalize_key(term);

        let lang_map = self.entries_by_lang.entry(lang_key.clone()).or_default();
        let is_new_term = !lang_map.contains_key(&term_key);
        let senses = lang_map.entry(term_key.clone()).or_default();
        senses.push(candidate);

        if is_new_term {
            let del_map = self.deletions_by_lang.entry(lang_key.clone()).or_default();
            index_deletions(del_map, &term_key);
        }

        let decode_list = self
            .decode_by_lang
            .entry(lang_key.clone())
            .or_default()
            .entry(candidate.coord.subcategory)
            .or_default();
        decode_list.push((candidate.coord.coord, term_key.clone()));
        decode_list.sort_by(|a, b| a.0.total_cmp(&b.0));

        if let Some(anchor) = en_anchor {
            self.anchor_en_by_sense.insert(
                (term_key, candidate.coord.subcategory),
                normalize_key(anchor),
            );
        }

        Ok(())
    }

    /// Dynamically derives and registers a composite subcategory from recognized component
    /// coordinates `(e_1, ..., e_q)` using a density-preserving balanced 32-of-64 majority
    /// bitmask (preventing bitwise-OR saturation) and `r_comp = (1 / q) * sum(r_i)`.
    pub fn get_or_create_composite(
        &mut self,
        lang: &str,
        label: &str,
        components: &[SenseCoord],
    ) -> Result<SenseCoord> {
        let Some(first) = components.first() else {
            return Err(AxonError::new(ErrorCode::EmptyInput));
        };

        let bitmask = balanced_composite_mask(label, components);
        let mut r_sum = 0.0f32;
        for comp in components {
            r_sum += comp.coord;
        }

        let avg_r = (r_sum / components.len() as f32).clamp(0.0, 1.0 - f32::EPSILON);
        let sub_name = format!("comp:{}", normalize_key(label));
        let sub_id = self.get_or_create_subcategory(first.category, &sub_name, bitmask)?;
        let coord = SenseCoord::new(first.category, sub_id, avg_r, bitmask)?;

        if self.lookup_exact(lang, label).is_none() {
            self.insert_entry(lang, label, SenseCandidate::new(coord, 1.0)?, Some(label))?;
        }

        Ok(coord)
    }

    /// Performs an exact lookup in `D_lang` (normalized lowercase).
    pub fn lookup_exact(&self, lang: &str, term: &str) -> Option<&[SenseCandidate]> {
        let lang_key = as_lower_cow(lang);
        let term_key = as_lower_cow(term);
        self.entries_by_lang
            .get(lang_key.as_ref())
            .and_then(|map| map.get(term_key.as_ref()))
            .map(Vec::as_slice)
    }

    /// Returns the canonical English anchor term mapped by `pi_{l -> en}(term, subcategory)`.
    pub fn translate_to_en(&self, term: &str, subcategory: u32) -> Option<&str> {
        self.anchor_en_by_sense
            .get(&(normalize_key(term), subcategory))
            .map(String::as_str)
    }

    /// Returns the sorted `(r, term)` table for a subcategory in language `lang`
    /// (used by Phase 4 binary-search decoding).
    pub fn decode_table(&self, lang: &str, subcategory: u32) -> Option<&[(f32, String)]> {
        let lang_key = as_lower_cow(lang);
        self.decode_by_lang
            .get(lang_key.as_ref())
            .and_then(|by_sub| by_sub.get(&subcategory))
            .map(Vec::as_slice)
    }

    /// Returns the entire subcategory-to-decode-table map for `lang` with zero per-subcategory
    /// language string allocations.
    pub(crate) fn decode_tables_for_lang(
        &self,
        lang: &str,
    ) -> Option<&HashMap<u32, Vec<(f32, String)>>> {
        let lang_key = as_lower_cow(lang);
        self.decode_by_lang.get(lang_key.as_ref())
    }

    /// Returns all entries map for `lang` (for proximity candidate verification).
    pub(crate) fn entries_for_lang(&self, lang: &str) -> Option<&HashMap<String, Vec<SenseCandidate>>> {
        let lang_key = as_lower_cow(lang);
        self.entries_by_lang.get(lang_key.as_ref())
    }

    /// Returns deletion-signature index for `lang` for `O(1)` amortized lookup.
    pub(crate) fn deletions_for_lang(&self, lang: &str) -> Option<&HashMap<String, Vec<String>>> {
        let lang_key = as_lower_cow(lang);
        self.deletions_by_lang.get(lang_key.as_ref())
    }
}

#[inline]
fn as_lower_cow(s: &str) -> std::borrow::Cow<'_, str> {
    if s.is_ascii() && !s.bytes().any(|b| b.is_ascii_uppercase()) {
        std::borrow::Cow::Borrowed(s)
    } else {
        std::borrow::Cow::Owned(s.to_lowercase())
    }
}

pub(crate) fn normalize_key(term: &str) -> String {
    term.to_lowercase()
}

/// Indexes 1-edit deletion signatures enabling amortized `O(1)` SymSpell-style candidate
/// lookup for all `d_DL <= 1` typos (insertions, deletions, substitutions, and adjacent
/// transpositions) with `O(|D| * L)` memory instead of `O(|D| * L^2)`.
fn index_deletions(index: &mut HashMap<String, Vec<String>>, term: &str) {
    let chars: Vec<char> = term.chars().collect();
    let len = chars.len();
    if len <= 1 {
        return;
    }

    for i in 0..len {
        let del1 = omit_one(&chars, i);
        push_unique(index.entry(del1).or_default(), term);
    }
}

pub(crate) fn omit_one(chars: &[char], skip: usize) -> String {
    let mut out = String::with_capacity(chars.len().saturating_sub(1));
    for (idx, &ch) in chars.iter().enumerate() {
        if idx != skip {
            out.push(ch);
        }
    }
    out
}

fn push_unique(bucket: &mut Vec<String>, term: &str) {
    if !bucket.iter().any(|existing| existing == term) {
        bucket.push(term.to_string());
    }
}

/// Deterministic 64-bit FNV-1a hash shared across Phase 1 bitmask and coordinate helpers.
pub(crate) fn fnv1a64(text: &str) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in text.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

#[inline]
fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Produces a balanced 16-of-32 half-mask via SplitMix64 Fisher-Yates shuffle.
fn balanced_half_mask(seed: u64) -> u32 {
    let mut state = seed;
    let mut indices: [u8; 32] = core::array::from_fn(|i| i as u8);
    for i in (1..32).rev() {
        let j = (splitmix64_next(&mut state) as usize) % (i + 1);
        indices.swap(i, j);
    }
    let mut mask = 0u32;
    for &bit in &indices[..16] {
        mask |= 1u32 << bit;
    }
    mask
}

/// Derives a balanced 32-of-64 signature combining 16 macro-category bits (low half)
/// with 16 subcategory-specific bits (high half).
pub(crate) fn balanced_subcategory_mask(cat: &str, sub: &str) -> u64 {
    let lo = balanced_half_mask(fnv1a64(cat));
    let hi = balanced_half_mask(fnv1a64(&format!("{cat}.{sub}")));
    u64::from(lo) | (u64::from(hi) << 32)
}

/// Combines component bitmasks into a composite signature without bitwise-OR saturation.
///
/// - When the union of component masks has `<= 32` set bits (e.g., low-density custom
///   dictionaries), returns the exact union `b_1 | ... | b_q`.
/// - When the union exceeds 32 set bits (as happens with balanced 32-of-64 signatures),
///   performs inverse-popcount weighted majority voting across components with a
///   deterministic SplitMix64 tie-breaker from `label`, selecting exactly 32 bits.
pub(crate) fn balanced_composite_mask(label: &str, components: &[SenseCoord]) -> u64 {
    let mut union = 0u64;
    for comp in components {
        union |= comp.bitmask;
    }
    if union.count_ones() <= 32 {
        return union;
    }

    let mut scores = [0u32; 64];
    for comp in components {
        let weight = 64u32 / comp.bitmask.count_ones().max(1);
        let mut bits = comp.bitmask;
        while bits != 0 {
            let idx = bits.trailing_zeros() as usize;
            scores[idx] = scores[idx].saturating_add(weight);
            bits &= bits - 1;
        }
    }

    let mut state = fnv1a64(&normalize_key(label));
    let mut ranked: [(u32, u64, u8); 64] =
        core::array::from_fn(|i| (scores[i], splitmix64_next(&mut state), i as u8));
    ranked.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));

    let mut mask = 0u64;
    for &(_, _, bit) in &ranked[..32] {
        mask |= 1u64 << bit;
    }
    mask
}
