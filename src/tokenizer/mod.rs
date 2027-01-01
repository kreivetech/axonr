//! Phase 1: Hybrid proximity tokenizer with dynamic categories, subcategories,
//! 64-bit semantic bitmasks, multilingual alignment, `O(1)` ASCII symbol/whitespace
//! pointer caching, structural `leading_space` preservation, and Top-1 collapsed output.

pub mod disambiguate;
pub mod io;
pub mod lexicon;
pub mod proximity;
pub mod sense;
pub mod stream;

use std::borrow::Cow;
use std::collections::HashMap;
use std::path::Path;

use unicode_segmentation::UnicodeSegmentation;

use crate::backend::hardware::dynamic_cache_entry_budget;
use crate::config::ModelConfig;
use crate::error::{AxonError, ErrorCode, Result};

pub use disambiguate::disambiguate_sequence;
pub use io::{load_lexicon_dir, save_lexicon_dir};
pub use lexicon::{CategoryMeta, Lexicon, SubcategoryMeta};
pub use proximity::{damerau_levenshtein, orthographic_similarity, resolve_term_candidates};
pub use disambiguate::{
    CausalContextTracker, assign_causal_context, assign_causal_context_with_decay,
};
pub use sense::{ResolvedToken, SenseCandidate, SenseCoord, proximity};
pub use stream::{ChunkPrefetcher, length_bucketed_indices, warm_lexicon_from_path};

/// Default normalized orthographic similarity acceptance threshold (`tau`).
pub const DEFAULT_SIMILARITY_THRESHOLD: f32 = 0.75;

/// A single lexical segment produced by [`segment_text`] carrying its structural
/// `leading_space` flag without duplicating dictionary words or doubling sequence length `T`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SegmentedPiece<'a> {
    /// Underlying text slice (word, composite identifier, symbol, `\n`, `\t`, or extra space).
    pub text: &'a str,
    /// `true` when preceded by a single space in the source text; `false` when attached.
    pub leading_space: bool,
}

/// Phase 1 hybrid tokenizer orchestrator.
///
/// Combines a dynamic English-anchored [`Lexicon`] (words, symbols, and whitespace),
/// `O(1)` direct pointer caching for repeated ASCII symbols/whitespace and resolved terms,
/// structural `leading_space` tracking (always active by default, zero vocabulary
/// duplication), orthographic proximity with natural composite subcategory creation, and
/// local-window Top-1 disambiguation.
#[derive(Debug, Clone)]
pub struct HybridTokenizer {
    lexicon: Lexicon,
    lambda: f32,
    context_decay: f32,
    window: usize,
    similarity_threshold: f32,
    ascii_fast_cache: [Option<ResolvedToken>; 128],
    resolve_cache: HashMap<String, HashMap<String, Vec<SenseCandidate>>>,
    resolve_cache_entries: usize,
    max_resolve_cache_entries: usize,
    special_tokens: Vec<String>,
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
            context_decay: config.context_decay,
            window: config.disambiguate_window,
            similarity_threshold,
            ascii_fast_cache,
            resolve_cache: HashMap::new(),
            resolve_cache_entries: 0,
            max_resolve_cache_entries: dynamic_cache_entry_budget(160),
            special_tokens: Vec::new(),
        })
    }

    /// Registers an atomic special token (such as `"<think>"`, `"</think>"`, or `"<eos>"`)
    /// so segmentation never splits it and both encoding and decoding treat it as one unit.
    pub fn register_special_token(&mut self, token: &str) -> Result<()> {
        let trimmed = token.trim();
        if trimmed.is_empty() {
            return Err(AxonError::new(ErrorCode::EmptyInput));
        }
        if !self.special_tokens.iter().any(|s| s == trimmed) {
            self.special_tokens.push(trimmed.to_string());
            // Match longest special tokens first during segmentation.
            self.special_tokens
                .sort_unstable_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
        }
        let candidates = resolve_term_candidates(
            &mut self.lexicon,
            "en",
            trimmed,
            self.similarity_threshold,
        )?;
        let lang_map = self.resolve_cache.entry("en".to_string()).or_default();
        if lang_map
            .insert(trimmed.to_lowercase(), candidates)
            .is_none()
        {
            self.resolve_cache_entries += 1;
        }
        Ok(())
    }

    /// Creates a tokenizer initialized with an empty lexicon and
    /// [`DEFAULT_SIMILARITY_THRESHOLD`], letting all words, punctuation, and whitespace emerge dynamically.
    pub fn with_defaults(config: &ModelConfig) -> Result<Self> {
        Self::new(Lexicon::new(), config, DEFAULT_SIMILARITY_THRESHOLD)
    }

    /// Creates a tokenizer by loading a multilingual dictionary folder directly from disk.
    pub fn from_lexicon_dir(dir: impl AsRef<Path>, config: &ModelConfig) -> Result<Self> {
        let lexicon = Lexicon::load_dir(dir)?;
        Self::new(lexicon, config, DEFAULT_SIMILARITY_THRESHOLD)
    }

    /// Rebuilds the `O(1)` ASCII symbol/whitespace pointer table and clears the term cache
    /// (call after mutating [`Self::lexicon_mut`] directly).
    pub fn refresh_caches(&mut self) {
        self.ascii_fast_cache = build_ascii_fast_cache(&self.lexicon);
        self.resolve_cache.clear();
        self.resolve_cache_entries = 0;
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
        self.resolve_cache_entries
    }

    /// Returns a read-only reference to the underlying dynamic [`Lexicon`].
    pub fn lexicon(&self) -> &Lexicon {
        &self.lexicon
    }

    /// Returns a mutable reference to the underlying dynamic [`Lexicon`].
    pub fn lexicon_mut(&mut self) -> &mut Lexicon {
        &mut self.lexicon
    }

    /// Tokenizes input text in language `lang` into Top-1 collapsed [`ResolvedToken`]s.
    ///
    /// Always preserves exact spacing structure:
    /// - Single spaces between tokens set `leading_space = true` on the following token
    ///   without duplicating dictionary entries or doubling sequence length `T`.
    /// - Newlines (`"\n"`), tabs (`"\t"`), and extra indentation spaces emit explicit
    ///   `"symbol" / "whitespace"` tokens via `O(1)` ASCII pointer lookup.
    /// - Outer punctuation splits cleanly (`"lily."` -> `"lily"`, `"."`) while preserving
    ///   internal composites (`"userName"`, `"user_name"`, `"don't"`, `"90-60=30"`).
    pub fn tokenize(&mut self, lang: &str, text: &str) -> Result<Vec<ResolvedToken>> {
        let lang_norm: Cow<'_, str> = lowercase_cow(lang);
        let pieces = segment_text_inner(
            text,
            Some((&self.lexicon, lang_norm.as_ref())),
            &self.special_tokens,
        );
        if pieces.is_empty() {
            return Err(AxonError::new(ErrorCode::EmptyInput));
        }
        let mut slot_kinds: Vec<(SlotKind, bool, f32)> = Vec::with_capacity(pieces.len());
        let mut non_ws_candidates: Vec<Vec<SenseCandidate>> = Vec::with_capacity(pieces.len());

        for piece in pieces {
            let ctx_weight = 0.20f32;
            if is_explicit_whitespace(piece.text)
                && let Some(cached) = fast_whitespace_token(&self.ascii_fast_cache, piece.text)
            {
                slot_kinds.push((SlotKind::Direct(cached), piece.leading_space, ctx_weight));
                continue;
            }

            if let Some(sym_tok) = fast_single_ascii_token(&self.ascii_fast_cache, piece.text) {
                let idx = non_ws_candidates.len();
                non_ws_candidates.push(vec![SenseCandidate {
                    coord: sym_tok.coord,
                    prior: 1.0,
                }]);
                slot_kinds.push((SlotKind::Disambiguated(idx), piece.leading_space, ctx_weight));
                continue;
            }

            let key = lowercase_cow(piece.text);
            let candidates = if let Some(cached) = self
                .resolve_cache
                .get(lang_norm.as_ref())
                .and_then(|m| m.get(key.as_ref()))
            {
                cached.clone()
            } else {
                let resolved = proximity::resolve_term_candidates_with_key(
                    &mut self.lexicon,
                    lang_norm.as_ref(),
                    piece.text,
                    key.as_ref(),
                    self.similarity_threshold,
                )?;
                if self.resolve_cache_entries < self.max_resolve_cache_entries {
                    let lang_map = if let Some(m) = self.resolve_cache.get_mut(lang_norm.as_ref()) {
                        m
                    } else {
                        self.resolve_cache
                            .entry(lang_norm.as_ref().to_string())
                            .or_default()
                    };
                    if lang_map
                        .insert(key.into_owned(), resolved.clone())
                        .is_none()
                    {
                        self.resolve_cache_entries += 1;
                    }
                }
                resolved
            };

            let idx = non_ws_candidates.len();
            non_ws_candidates.push(candidates);
            slot_kinds.push((SlotKind::Disambiguated(idx), piece.leading_space, ctx_weight));
        }

        // Disambiguate non-whitespace tokens so explicit newlines/tabs/indentation never
        // dilute contextual neighbor windows.
        let resolved_non_ws = if non_ws_candidates.is_empty() {
            Vec::new()
        } else {
            disambiguate_sequence(&non_ws_candidates, self.window, self.lambda)?
        };

        let mut output = Vec::with_capacity(slot_kinds.len());
        for (kind, leading_space, ctx_weight) in slot_kinds {
            let mut tok = match kind {
                SlotKind::Direct(t) => t,
                SlotKind::Disambiguated(idx) => resolved_non_ws
                    .get(idx)
                    .copied()
                    .ok_or_else(|| AxonError::new(ErrorCode::LexiconLookupFailed))?,
            };
            tok.leading_space = leading_space;
            tok.context_weight = ctx_weight;
            output.push(tok);
        }

        assign_causal_context_with_decay(&mut output, self.lambda, self.context_decay);
        Ok(output)
    }
}

#[inline]
fn lowercase_cow(s: &str) -> Cow<'_, str> {
    if s.is_ascii() && !s.bytes().any(|b| b.is_ascii_uppercase()) {
        Cow::Borrowed(s)
    } else {
        Cow::Owned(s.to_lowercase())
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
                leading_space: false,
                context_id: 0,
                context_weight: 0.20,
            });
        }
    }
    table
}

#[inline]
fn is_explicit_whitespace(piece: &str) -> bool {
    let bytes = piece.as_bytes();
    bytes.len() == 1 && matches!(bytes[0], b' ' | b'\n' | b'\t')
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

/// Segments raw text into lossless [`SegmentedPiece`] slices:
/// - Returns empty when `text` contains only whitespace.
/// - Single spaces attach as `leading_space = true` on the next non-whitespace token.
/// - Consecutive spaces (e.g. code indentation `"    x"`) emit explicit `" "` tokens for
///   extra spaces plus `leading_space = true` on `"x"`.
/// - Newlines (`"\n"`) and tabs (`"\t"`) always emit explicit tokens.
/// - Outer boundary punctuation splits cleanly (`"lily."` -> `"lily"` + `"."`, `"$100"` ->
///   `"$"` + `"100"`) while internal composites (`"userName"`, `"user_name"`, `"don't"`,
///   `"90-60=30"`) remain intact.
pub fn segment_text(text: &str) -> Vec<SegmentedPiece<'_>> {
    segment_text_inner(text, None, &[])
}

/// Segments raw text while consulting `lexicon` before splitting outer boundary
/// punctuation (Section 1.3 -> 1.4), so registered terms like `"dr."` or `"c++"` remain whole.
pub fn segment_text_with_lexicon<'a>(
    text: &'a str,
    lexicon: &Lexicon,
    lang: &str,
) -> Vec<SegmentedPiece<'a>> {
    segment_text_inner(text, Some((lexicon, lang)), &[])
}

fn segment_text_inner<'a>(
    text: &'a str,
    lex_ctx: Option<(&Lexicon, &str)>,
    special_tokens: &[String],
) -> Vec<SegmentedPiece<'a>> {
    if text.trim().is_empty() {
        return Vec::new();
    }

    let mut out = Vec::new();
    let bytes = text.as_bytes();
    let n = bytes.len();
    let mut i = 0usize;
    let mut pending_space = false;

    while i < n {
        let b = bytes[i];
        if b == b'\r' {
            i += 1;
            continue;
        }
        if b == b' ' {
            if pending_space {
                out.push(SegmentedPiece {
                    text: " ",
                    leading_space: false,
                });
            } else {
                pending_space = true;
            }
            i += 1;
            continue;
        }
        if b == b'\n' || b == b'\t' {
            if pending_space {
                out.push(SegmentedPiece {
                    text: " ",
                    leading_space: false,
                });
                pending_space = false;
            }
            out.push(SegmentedPiece {
                text: &text[i..i + 1],
                leading_space: false,
            });
            i += 1;
            continue;
        }

        let rest = &text[i..];
        if let Some(sp) = special_tokens.iter().find(|s| rest.starts_with(s.as_str())) {
            out.push(SegmentedPiece {
                text: &text[i..i + sp.len()],
                leading_space: pending_space,
            });
            pending_space = false;
            i += sp.len();
            continue;
        }
        let Some(first_ch) = rest.chars().next() else {
            break;
        };
        if first_ch.is_whitespace() {
            if pending_space {
                out.push(SegmentedPiece {
                    text: " ",
                    leading_space: false,
                });
            } else {
                pending_space = true;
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
        if let Some((lex, lang)) = lex_ctx
            && has_exact_entry(lex, lang, chunk)
        {
            out.push(SegmentedPiece {
                text: chunk,
                leading_space: pending_space,
            });
        } else {
            segment_chunk_unicode(chunk, pending_space, &mut out);
        }
        pending_space = false;
    }

    if pending_space {
        out.push(SegmentedPiece {
            text: " ",
            leading_space: false,
        });
    }

    out
}

/// Splits `chunk` using Unicode UAX #29 word boundaries (`unicode-segmentation`),
/// also breaking `'_'` so code identifiers (`user_name`), operations (`20*40`),
/// equations (`90-60=30`), and glued prose punctuation (`there,he`, `says...butterfly`)
/// all resolve into clean atomic tokens while preserving contractions (`don't`) and
/// decimals (`3.14`). Only the first emitted piece receives `leading_space`.
fn segment_chunk_unicode<'a>(
    chunk: &'a str,
    mut leading_space: bool,
    out: &mut Vec<SegmentedPiece<'a>>,
) {
    for word_bound in chunk.split_word_bounds() {
        if word_bound.is_empty() {
            continue;
        }
        let is_decimal = word_bound.chars().all(|c| c.is_ascii_digit() || c == '.');
        let needs_split =
            word_bound.contains('_') || (!is_decimal && word_bound.contains('.'));
        if !needs_split {
            out.push(SegmentedPiece {
                text: word_bound,
                leading_space,
            });
            leading_space = false;
            continue;
        }
        let mut start = 0usize;
        for (idx, ch) in word_bound.char_indices() {
            if ch == '_' || (!is_decimal && ch == '.') {
                if start < idx {
                    out.push(SegmentedPiece {
                        text: &word_bound[start..idx],
                        leading_space,
                    });
                    leading_space = false;
                }
                out.push(SegmentedPiece {
                    text: &word_bound[idx..idx + 1],
                    leading_space,
                });
                leading_space = false;
                start = idx + 1;
            }
        }
        if start < word_bound.len() {
            out.push(SegmentedPiece {
                text: &word_bound[start..],
                leading_space,
            });
            leading_space = false;
        }
    }
}

#[inline]
fn has_exact_entry(lexicon: &Lexicon, lang: &str, chunk: &str) -> bool {
    let key = chunk.to_lowercase();
    lexicon.lookup_exact(lang, &key).is_some()
        || (!lang.eq_ignore_ascii_case("en") && lexicon.lookup_exact("en", &key).is_some())
}
