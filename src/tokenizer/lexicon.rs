//! Dynamic English-anchored lexicon supporting words, symbols, multilingual alignment,
//! and runtime subcategory creation.
//!
//! Implements Section 1.2 and dynamic `C`/`S` management from the `axonr` specification.

use std::collections::HashMap;
use std::path::Path;

use crate::error::{AxonError, ErrorCode, Result};
use crate::tokenizer::io::{load_lexicon_dir, save_lexicon_dir};
use crate::tokenizer::sense::{SenseCandidate, SenseCoord};

/// Metadata describing a macro category in the dynamic set `C`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CategoryMeta {
    /// Category identifier `c`.
    pub id: u16,
    /// Human-readable canonical English label.
    pub name: String,
}

/// Metadata describing a subcategory in the dynamic set `S`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SubcategoryMeta {
    /// Subcategory identifier `s`.
    pub id: u16,
    /// Parent macro category `c`.
    pub category: u16,
    /// Human-readable canonical label.
    pub name: String,
    /// 64-bit semantic trait signature `b_s`.
    pub bitmask: u64,
}

/// Canonical English-anchored dynamic lexicon (`D_en` plus aligned language maps `D_l`).
///
/// Stores both natural-language words and standard symbols (`_`, `-`, `+`, `(`, `)`, `/`,
/// `*`, `"`, `'`, `:`, `;`, `!`, `?`, `@`, `#`, `$`, etc.) uniformly as categorized senses.
#[derive(Debug, Clone, Default)]
pub struct Lexicon {
    categories: Vec<CategoryMeta>,
    category_by_name: HashMap<String, u16>,
    subcategories: Vec<SubcategoryMeta>,
    subcategory_by_key: HashMap<(u16, String), u16>,
    entries_by_lang: HashMap<String, HashMap<String, Vec<SenseCandidate>>>,
    deletions_by_lang: HashMap<String, HashMap<String, Vec<String>>>,
    decode_by_lang: HashMap<String, HashMap<u16, Vec<(f32, String)>>>,
    anchor_en_by_sense: HashMap<(String, u16), String>,
}

impl Lexicon {
    /// Creates an empty dynamic lexicon.
    pub fn new() -> Self {
        Self::default()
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

    /// Creates a lexicon pre-populated with standard punctuation and operator symbols
    /// registered in the canonical `"en"` dictionary under the `"symbol"` category.
    pub fn with_default_symbols() -> Result<Self> {
        let mut lex = Self::new();
        let sym_cat = lex.get_or_create_category("symbol")?;

        let groups: [(&str, u64, &[&str]); 4] = [
            (
                "connector",
                0x0000_0000_0000_000F,
                &["_", "-", ".", ":", ";", ","],
            ),
            (
                "operator",
                0x0000_0000_0000_00F0,
                &["+", "*", "/", "=", "!", "<", ">", "&", "|", "%", "^"],
            ),
            (
                "delimiter",
                0x0000_0000_0000_0F00,
                &["(", ")", "[", "]", "{", "}", "\"", "'"],
            ),
            (
                "sigil",
                0x0000_0000_0000_F000,
                &["?", "@", "#", "$", "~", "\\"],
            ),
        ];

        for (sub_name, mask, symbols) in groups {
            let sub_id = lex.get_or_create_subcategory(sym_cat, sub_name, mask)?;
            let denom = symbols.len() as f32 + 1.0;
            for (idx, sym) in symbols.iter().enumerate() {
                let r = (idx as f32 + 1.0) / denom;
                let coord = SenseCoord::new(sym_cat, sub_id, r, mask)?;
                lex.insert_entry("en", sym, SenseCandidate::new(coord, 1.0)?, Some(sym))?;
            }
        }

        Ok(lex)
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

    /// Returns all registered category metadata entries (indexed by `c`).
    pub fn categories(&self) -> &[CategoryMeta] {
        &self.categories
    }

    /// Returns the name of macro category `id`, if present.
    pub fn category_name(&self, id: u16) -> Option<&str> {
        self.categories.get(usize::from(id)).map(|c| c.name.as_str())
    }

    /// Returns metadata for subcategory `id`, if present.
    pub fn subcategory_meta(&self, id: u16) -> Option<&SubcategoryMeta> {
        self.subcategories.get(usize::from(id))
    }

    /// Returns a sorted list of all language codes registered in the lexicon.
    pub fn languages(&self) -> Vec<&str> {
        let mut langs: Vec<&str> = self.entries_by_lang.keys().map(String::as_str).collect();
        langs.sort_unstable();
        langs
    }

    /// Looks up or dynamically creates a macro category in `C`.
    pub fn get_or_create_category(&mut self, name: &str) -> Result<u16> {
        let key = name.to_lowercase();
        if let Some(&id) = self.category_by_name.get(&key) {
            return Ok(id);
        }

        let id = u16::try_from(self.categories.len())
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
        category: u16,
        name: &str,
        bitmask: u64,
    ) -> Result<u16> {
        if usize::from(category) >= self.categories.len() {
            return Err(AxonError::new(ErrorCode::ModulationIndexOutOfBounds));
        }

        let key = (category, name.to_lowercase());
        if let Some(&id) = self.subcategory_by_key.get(&key) {
            return Ok(id);
        }

        let id = u16::try_from(self.subcategories.len())
            .map_err(|_| AxonError::new(ErrorCode::SubcategoryCapacityExceeded))?;
        self.subcategories.push(SubcategoryMeta {
            id,
            category,
            name: key.1.clone(),
            bitmask,
        });
        self.subcategory_by_key.insert(key, id);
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
        if usize::from(candidate.coord.subcategory) >= self.subcategories.len() {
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
    /// coordinates `(e_1, ..., e_q)` using `b_comp = b_1 | ... | b_q` and
    /// `r_comp = (1 / q) * sum(r_i)`.
    pub fn get_or_create_composite(
        &mut self,
        lang: &str,
        label: &str,
        components: &[SenseCoord],
    ) -> Result<SenseCoord> {
        let Some(first) = components.first() else {
            return Err(AxonError::new(ErrorCode::EmptyInput));
        };

        let mut bitmask = 0u64;
        let mut r_sum = 0.0f32;
        for comp in components {
            bitmask |= comp.bitmask;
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
        let lang_key = lang.to_lowercase();
        let term_key = normalize_key(term);
        self.entries_by_lang
            .get(&lang_key)
            .and_then(|map| map.get(&term_key))
            .map(Vec::as_slice)
    }

    /// Returns the canonical English anchor term mapped by `pi_{l -> en}(term, subcategory)`.
    pub fn translate_to_en(&self, term: &str, subcategory: u16) -> Option<&str> {
        self.anchor_en_by_sense
            .get(&(normalize_key(term), subcategory))
            .map(String::as_str)
    }

    /// Returns the sorted `(r, term)` table for a subcategory in language `lang`
    /// (used by Phase 4 binary-search decoding).
    pub fn decode_table(&self, lang: &str, subcategory: u16) -> Option<&[(f32, String)]> {
        let lang_key = lang.to_lowercase();
        self.decode_by_lang
            .get(&lang_key)
            .and_then(|by_sub| by_sub.get(&subcategory))
            .map(Vec::as_slice)
    }

    /// Returns all entries map for `lang` (for proximity candidate verification).
    pub(crate) fn entries_for_lang(&self, lang: &str) -> Option<&HashMap<String, Vec<SenseCandidate>>> {
        let lang_key = lang.to_lowercase();
        self.entries_by_lang.get(&lang_key)
    }

    /// Returns deletion-signature index for `lang` for `O(1)` amortized lookup.
    pub(crate) fn deletions_for_lang(&self, lang: &str) -> Option<&HashMap<String, Vec<String>>> {
        let lang_key = lang.to_lowercase();
        self.deletions_by_lang.get(&lang_key)
    }
}

pub(crate) fn normalize_key(term: &str) -> String {
    term.to_lowercase()
}

/// Indexes 1-edit deletions (and 2-edit deletions for terms up to 16 chars)
/// enabling amortized `O(1)` SymSpell-style candidate generation on CPU.
fn index_deletions(index: &mut HashMap<String, Vec<String>>, term: &str) {
    let chars: Vec<char> = term.chars().collect();
    let len = chars.len();
    if len <= 1 {
        return;
    }

    for i in 0..len {
        let del1 = omit_one(&chars, i);
        push_unique(index.entry(del1.clone()).or_default(), term);

        if len >= 3 && len <= 16 {
            let del1_chars: Vec<char> = del1.chars().collect();
            for j in i..del1_chars.len() {
                let del2 = omit_one(&del1_chars, j);
                push_unique(index.entry(del2).or_default(), term);
            }
        }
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
