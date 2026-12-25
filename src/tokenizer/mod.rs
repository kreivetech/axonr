//! Phase 1: Hybrid proximity tokenizer with dynamic categories, subcategories,
//! 64-bit semantic bitmasks, multilingual alignment, and Top-1 collapsed 16-byte output.

pub mod disambiguate;
pub mod io;
pub mod lexicon;
pub mod proximity;
pub mod sense;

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

/// Phase 1 hybrid tokenizer orchestrator.
///
/// Combines a dynamic English-anchored [`Lexicon`] (words and symbols), orthographic
/// proximity with natural composite subcategory creation, and local-window Top-1
/// disambiguation.
#[derive(Debug, Clone)]
pub struct HybridTokenizer {
    lexicon: Lexicon,
    lambda: f32,
    window: usize,
    similarity_threshold: f32,
}

impl HybridTokenizer {
    /// Creates a new `HybridTokenizer` validated against `config`.
    pub fn new(lexicon: Lexicon, config: &ModelConfig, similarity_threshold: f32) -> Result<Self> {
        config.validate()?;
        if !similarity_threshold.is_finite() || !(0.0..=1.0).contains(&similarity_threshold) {
            return Err(AxonError::new(ErrorCode::InvalidHyperparameter));
        }

        Ok(Self {
            lexicon,
            lambda: config.lambda,
            window: config.disambiguate_window,
            similarity_threshold,
        })
    }

    /// Creates a tokenizer initialized with default symbols and [`DEFAULT_SIMILARITY_THRESHOLD`].
    pub fn with_defaults(config: &ModelConfig) -> Result<Self> {
        let lexicon = Lexicon::with_default_symbols()?;
        Self::new(lexicon, config, DEFAULT_SIMILARITY_THRESHOLD)
    }

    /// Creates a tokenizer by loading a multilingual dictionary folder directly from disk.
    pub fn from_lexicon_dir(dir: impl AsRef<Path>, config: &ModelConfig) -> Result<Self> {
        let lexicon = Lexicon::load_dir(dir)?;
        Self::new(lexicon, config, DEFAULT_SIMILARITY_THRESHOLD)
    }

    /// Returns a read-only reference to the underlying dynamic [`Lexicon`].
    pub fn lexicon(&self) -> &Lexicon {
        &self.lexicon
    }

    /// Returns a mutable reference to the underlying dynamic [`Lexicon`].
    pub fn lexicon_mut(&mut self) -> &mut Lexicon {
        &mut self.lexicon
    }

    /// Tokenizes raw whitespace-delimited input text in language `lang` into Top-1
    /// collapsed 16-byte [`ResolvedToken`] coordinates.
    ///
    /// Dynamically creates composite subcategories when a term combines recognized
    /// dictionary elements (words or symbols) before emitting final tokens.
    pub fn tokenize(&mut self, lang: &str, text: &str) -> Result<Vec<ResolvedToken>> {
        let raw_terms: Vec<&str> = text.split_whitespace().collect();
        if raw_terms.is_empty() {
            return Err(AxonError::new(ErrorCode::EmptyInput));
        }

        let mut candidate_seq = Vec::with_capacity(raw_terms.len());
        for raw in raw_terms {
            let candidates = resolve_term_candidates(
                &mut self.lexicon,
                lang,
                raw,
                self.similarity_threshold,
            )?;
            candidate_seq.push(candidates);
        }

        disambiguate_sequence(&candidate_seq, self.window, self.lambda)
    }
}
