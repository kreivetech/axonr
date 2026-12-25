//! Phase 1: Hybrid proximity tokenizer with dynamic categories, subcategories,
//! 64-bit semantic bitmasks, multilingual alignment, `O(1)` ASCII symbol/whitespace
//! pointer caching, and Top-1 collapsed 16-byte output.

pub mod disambiguate;
pub mod io;
pub mod lexicon;
pub mod proximity;
pub mod sense;

use std::collections::HashMap;
use std::path::Path;

use crate::config::ModelConfig;
use crate::error::{AxonError, ErrorCode, Result};

pub use disambiguate::disambiguate_sequence;
pub use io::{load_lexicon_dir, save_lexicon_dir};
pub use lexicon::{CategoryMeta, Lexicon, SubcategoryMeta};
pub use proximity::{damerau_levenshtein, orthographic_similarity, resolve_term_candidates};
pub use sense::{ResolvedToken, SenseCandidate, SenseCoord, proximity};

/// Default normalized orthographic similarity acceptance threshold (`tau`).
pub const DEFAULT_SIMILARITY_THRESHOLD: f32 = 0.75;

const MAX_RESOLVE_CACHE_ENTRIES: usize = 32_768;

/// Phase 1 hybrid tokenizer orchestrator.
///
/// Combines a dynamic English-anchored [`Lexicon`] (words, symbols, and whitespace),
/// `O(1)` direct pointer caching for repeated ASCII symbols/whitespace and resolved terms,
/// orthographic proximity with natural composite subcategory creation, and local-window
/// Top-1 disambiguation.
#[derive(Debug, Clone)]
pub struct HybridTokenizer {
    lexicon: Lexicon,
    lambda: f32,
    window: usize,
    similarity_threshold: f32,
    preserve_whitespace: bool,
    ascii_fast_cache: [Option<ResolvedToken>; 128],
    resolve_cache: HashMap<(String, String), Vec<SenseCandidate>>,
}

impl HybridTokenizer {
    /// Creates a new `HybridTokenizer` validated against `config`.
    pub fn new(lexicon: Lexicon, config: &ModelConfig, similarity_threshold: f32) -> Result<Self> {
        config.validate()?;
        if !similarity_threshold.is_finite() || !(0.0..=1.0).contains(&similarity_threshold) {
            return Err(AxonError::new(ErrorCode::InvalidHyperparameter));
        }

        let ascii_fast_cache = build_ascii_fast_cache(&lexicon);
        Ok(Self {
            lexicon,
            lambda: config.lambda,
            window: config.disambiguate_window,
            similarity_threshold,
            preserve_whitespace: false,
            ascii_fast_cache,
            resolve_cache: HashMap::new(),
        })
    }

    /// Creates a tokenizer initialized with default symbols/whitespace and
    /// [`DEFAULT_SIMILARITY_THRESHOLD`].
    pub fn with_defaults(config: &ModelConfig) -> Result<Self> {
        let lexicon = Lexicon::with_default_symbols()?;
        Self::new(lexicon, config, DEFAULT_SIMILARITY_THRESHOLD)
    }

    /// Creates a tokenizer by loading a multilingual dictionary folder directly from disk.
    pub fn from_lexicon_dir(dir: impl AsRef<Path>, config: &ModelConfig) -> Result<Self> {
        let lexicon = Lexicon::load_dir(dir)?;
        Self::new(lexicon, config, DEFAULT_SIMILARITY_THRESHOLD)
    }

    /// Enables or disables explicit whitespace tokens (`" "`, `"\n"`, `"\t"`) via builder style.
    ///
    /// When enabled, automatically ensures whitespace entries exist in the `"en"` lexicon
    /// and populates the `O(1)` ASCII direct pointer cache.
    pub fn with_whitespace_tokens(mut self, enabled: bool) -> Result<Self> {
        self.set_preserve_whitespace(enabled)?;
        Ok(self)
    }

    /// Toggles explicit whitespace token emission (`" "`, `"\n"`, `"\t"`).
    pub fn set_preserve_whitespace(&mut self, enabled: bool) -> Result<()> {
        if enabled {
            self.lexicon.ensure_whitespace_symbols()?;
            self.refresh_caches();
        }
        self.preserve_whitespace = enabled;
        Ok(())
    }

    /// Returns whether explicit whitespace tokens are emitted by [`Self::tokenize`].
    pub const fn preserve_whitespace(&self) -> bool {
        self.preserve_whitespace
    }

    /// Rebuilds the `O(1)` ASCII symbol/whitespace pointer table and clears the term cache
    /// (call after mutating [`Self::lexicon_mut`] directly).
    pub fn refresh_caches(&mut self) {
        self.ascii_fast_cache = build_ascii_fast_cache(&self.lexicon);
        self.resolve_cache.clear();
    }

    /// Performs an `O(1)` array lookup for any single-sense ASCII symbol or whitespace token
    /// (`' '`, `'\n'`, `'\t'`, `'.'`, `','`, `':'`, etc.) with zero hashing or allocation.
    #[inline]
    pub fn fast_ascii_token(&self, ch: char) -> Option<ResolvedToken> {
        if ch.is_ascii() {
            self.ascii_fast_cache[ch as usize]
        } else {
            None
        }
    }

    /// Returns the current number of cached resolved multi-character terms.
    pub fn resolve_cache_len(&self) -> usize {
        self.resolve_cache.len()
    }

    /// Returns a read-only reference to the underlying dynamic [`Lexicon`].
    pub fn lexicon(&self) -> &Lexicon {
        &self.lexicon
    }

    /// Returns a mutable reference to the underlying dynamic [`Lexicon`].
    pub fn lexicon_mut(&mut self) -> &mut Lexicon {
        &mut self.lexicon
    }

    /// Tokenizes input text in language `lang` into Top-1 collapsed 16-byte
    /// [`ResolvedToken`] coordinates, using `self.preserve_whitespace` mode.
    ///
    /// Separates outer boundary punctuation cleanly (`"lily."` -> `"lily"` + `"."`) while
    /// preserving internal composites (`"userName"`, `"user_name"`, `"don't"`, `"90-60=30"`).
    pub fn tokenize(&mut self, lang: &str, text: &str) -> Result<Vec<ResolvedToken>> {
        self.tokenize_mode(lang, text, self.preserve_whitespace)
    }

    /// Tokenizes input text explicitly emitting `" "`, `"\n"`, and `"\t"` tokens via `O(1)`
    /// direct pointer lookup, ensuring whitespace symbols exist in the lexicon.
    pub fn tokenize_with_whitespace(
        &mut self,
        lang: &str,
        text: &str,
    ) -> Result<Vec<ResolvedToken>> {
        if self.fast_ascii_token(' ').is_none()
            || self.fast_ascii_token('\n').is_none()
            || self.fast_ascii_token('\t').is_none()
        {
            self.lexicon.ensure_whitespace_symbols()?;
            self.refresh_caches();
        }
        self.tokenize_mode(lang, text, true)
    }

    fn tokenize_mode(
        &mut self,
        lang: &str,
        text: &str,
        emit_whitespace: bool,
    ) -> Result<Vec<ResolvedToken>> {
        let pieces = segment_text(text, emit_whitespace);
        if pieces.is_empty() {
            return Err(AxonError::new(ErrorCode::EmptyInput));
        }

        let lang_norm = lang.to_lowercase();
        let mut slot_kinds: Vec<SlotKind> = Vec::with_capacity(pieces.len());
        let mut non_ws_candidates: Vec<Vec<SenseCandidate>> = Vec::with_capacity(pieces.len());

        for piece in pieces {
            if let Some(ws_tok) = fast_whitespace_token(&self.ascii_fast_cache, piece) {
                slot_kinds.push(SlotKind::Direct(ws_tok));
                continue;
            }

            if let Some(sym_tok) = fast_single_ascii_token(&self.ascii_fast_cache, piece) {
                let idx = non_ws_candidates.len();
                non_ws_candidates.push(vec![SenseCandidate {
                    coord: sym_tok.coord,
                    prior: 1.0,
                }]);
                slot_kinds.push(SlotKind::Disambiguated(idx));
                continue;
            }

            let key = piece.to_lowercase();
            let candidates =
                if let Some(cached) = self.resolve_cache.get(&(lang_norm.clone(), key.clone())) {
                    cached.clone()
                } else {
                    let resolved = resolve_term_candidates(
                        &mut self.lexicon,
                        &lang_norm,
                        piece,
                        self.similarity_threshold,
                    )?;
                    if self.resolve_cache.len() < MAX_RESOLVE_CACHE_ENTRIES {
                        self.resolve_cache
                            .insert((lang_norm.clone(), key), resolved.clone());
                    }
                    resolved
                };

            let idx = non_ws_candidates.len();
            non_ws_candidates.push(candidates);
            slot_kinds.push(SlotKind::Disambiguated(idx));
        }

        // Disambiguate non-whitespace tokens so whitespace never dilutes context windows
        let resolved_non_ws = if non_ws_candidates.is_empty() {
            Vec::new()
        } else {
            disambiguate_sequence(&non_ws_candidates, self.window, self.lambda)?
        };

        let mut output = Vec::with_capacity(slot_kinds.len());
        for kind in slot_kinds {
            match kind {
                SlotKind::Direct(tok) => output.push(tok),
                SlotKind::Disambiguated(idx) => {
                    let tok = resolved_non_ws
                        .get(idx)
                        .copied()
                        .ok_or_else(|| AxonError::new(ErrorCode::LexiconLookupFailed))?;
                    output.push(tok);
                }
            }
        }

        Ok(output)
    }
}

#[derive(Debug, Clone, Copy)]
enum SlotKind {
    Direct(ResolvedToken),
    Disambiguated(usize),
}

fn build_ascii_fast_cache(lexicon: &Lexicon) -> [Option<ResolvedToken>; 128] {
    let mut table = [None; 128];
    for byte in 0u8..128 {
        let ch = byte as char;
        if ch.is_ascii_alphanumeric() {
            continue;
        }
        let mut buf = [0u8; 4];
        let s = ch.encode_utf8(&mut buf);
        if let Some(senses) = lexicon.lookup_exact("en", s)
            && senses.len() == 1
        {
            table[byte as usize] = Some(ResolvedToken {
                coord: senses[0].coord,
                confidence: 1.0,
            });
        }
    }
    table
}

#[inline]
fn fast_whitespace_token(
    cache: &[Option<ResolvedToken>; 128],
    piece: &str,
) -> Option<ResolvedToken> {
    let bytes = piece.as_bytes();
    if bytes.len() == 1 && matches!(bytes[0], b' ' | b'\n' | b'\t') {
        return cache[bytes[0] as usize];
    }
    None
}

#[inline]
fn fast_single_ascii_token(
    cache: &[Option<ResolvedToken>; 128],
    piece: &str,
) -> Option<ResolvedToken> {
    let bytes = piece.as_bytes();
    if bytes.len() == 1 && bytes[0] < 128 {
        return cache[bytes[0] as usize];
    }
    None
}

/// Segments raw text into lexical pieces while preserving internal composites
/// (`userName`, `user_name`, `don't`, `90-60=30`) and cleanly splitting outer
/// boundary punctuation (`"lily."` -> `["lily", "."]`, `"$100"` -> `["$", "100"]`).
///
/// When `emit_whitespace` is `true`, emits `" "`, `"\n"`, and `"\t"` tokens explicitly.
pub fn segment_text(text: &str, emit_whitespace: bool) -> Vec<&str> {
    let mut out = Vec::new();
    let bytes = text.as_bytes();
    let n = bytes.len();
    let mut i = 0usize;

    while i < n {
        let b = bytes[i];
        if b == b'\r' {
            i += 1;
            continue;
        }
        if b == b' ' || b == b'\n' || b == b'\t' {
            if emit_whitespace {
                out.push(&text[i..i + 1]);
            }
            i += 1;
            continue;
        }

        // Check non-ASCII whitespace safely
        let rest = &text[i..];
        let Some(first_ch) = rest.chars().next() else {
            break;
        };
        if first_ch.is_whitespace() {
            if emit_whitespace {
                out.push(" ");
            }
            i += first_ch.len_utf8();
            continue;
        }

        // Collect contiguous non-whitespace run
        let start = i;
        while i < n {
            let Some(ch) = text[i..].chars().next() else {
                break;
            };
            if ch.is_whitespace() {
                break;
            }
            i += ch.len_utf8();
        }
        let chunk = &text[start..i];
        split_outer_punctuation(chunk, &mut out);
    }

    out
}

/// Separates leading and trailing non-alphanumeric punctuation from `chunk` while leaving
/// internal composites (`user_name`, `don't`, `90-60=30`, `3.14`) intact.
fn split_outer_punctuation<'a>(chunk: &'a str, out: &mut Vec<&'a str>) {
    let mut start = 0usize;
    let mut end = chunk.len();

    // Emit leading punctuation one character at a time
    while start < end {
        let Some(ch) = chunk[start..end].chars().next() else {
            break;
        };
        if ch.is_alphanumeric() {
            break;
        }
        let next = start + ch.len_utf8();
        out.push(&chunk[start..next]);
        start = next;
    }

    if start >= end {
        return;
    }

    // Collect trailing punctuation slices (reversed, then pushed in order after core)
    let mut trailing: Vec<&'a str> = Vec::new();
    while end > start {
        let Some(ch) = chunk[start..end].chars().next_back() else {
            break;
        };
        if ch.is_alphanumeric() {
            break;
        }
        let prev = end - ch.len_utf8();
        trailing.push(&chunk[prev..end]);
        end = prev;
    }

    if start < end {
        out.push(&chunk[start..end]);
    }
    for tok in trailing.into_iter().rev() {
        out.push(tok);
    }
}
