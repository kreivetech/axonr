//! Directory-based lexicon persistence (`load_dir` and `save_dir`) using a lightweight,
//! human-inspectable format with zero external dependencies.
//!
//! Point training or inference directly at a directory containing either:
//! - A pure string-array dictionary (`<lang>.json` as `["word1", "word2", ...]`,
//!   `<lang>.txt`, or 1-column `<lang>.tsv`), from which Phase 1 derives categories,
//!   granular subcategories (`<= 48` terms), balanced 32-of-64 bitmasks, and fine
//!   coordinates `r` directly in Rust; or
//! - A saved/structured lexicon (`categories.tsv`, `subcategories.tsv`, and 5/6-column
//!   `<lang>.tsv`: `term \t category \t subcategory \t r \t prior [\t en_anchor]`).
//!
//! Blank lines and lines starting with `#` are ignored.

use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};

use crate::error::{AxonError, ErrorCode, Result};
use crate::tokenizer::lexicon::{Lexicon, balanced_subcategory_mask};
use crate::tokenizer::sense::{SenseCandidate, SenseCoord};

const CATEGORIES_FILE: &str = "categories.tsv";
const SUBCATEGORIES_FILE: &str = "subcategories.tsv";
const RAW_SUBCAT_BUCKET_SIZE: usize = 48;

/// Loads a [`Lexicon`] from a directory of TSV dictionary files, pre-populating default
/// symbols before applying directory definitions.
///
/// Loads `categories.tsv` and `subcategories.tsv` first when present (preserving exact
/// category/subcategory IDs and bitmasks across save/load cycles), followed by `en.tsv`
/// and all remaining `<lang>.tsv` files in deterministic alphabetical order.
pub fn load_lexicon_dir(dir: &Path, include_default_symbols: bool) -> Result<Lexicon> {
    if !dir.is_dir() {
        return Err(AxonError::new(ErrorCode::LexiconIoFailed));
    }

    let mut lex = if include_default_symbols {
        Lexicon::with_default_symbols()?
    } else {
        Lexicon::new()
    };

    let cat_path = dir.join(CATEGORIES_FILE);
    if cat_path.is_file() {
        load_categories_file(&mut lex, &cat_path)?;
    }

    let sub_path = dir.join(SUBCATEGORIES_FILE);
    if sub_path.is_file() {
        load_subcategories_file(&mut lex, &sub_path)?;
    }

    let lang_files = collect_language_files(dir)?;
    if lang_files.is_empty() {
        return Err(AxonError::new(ErrorCode::LexiconIoFailed));
    }

    for (lang, path) in lang_files {
        load_language_file(&mut lex, &lang, &path)?;
    }

    Ok(lex)
}

/// Saves a [`Lexicon`] (including all dynamically created categories and composite
/// subcategories) to `dir` as `categories.tsv`, `subcategories.tsv`, and `<lang>.tsv`.
pub fn save_lexicon_dir(lex: &Lexicon, dir: &Path) -> Result<()> {
    fs::create_dir_all(dir).map_err(|_| AxonError::new(ErrorCode::LexiconIoFailed))?;

    write_categories_file(lex, &dir.join(CATEGORIES_FILE))?;
    write_subcategories_file(lex, &dir.join(SUBCATEGORIES_FILE))?;

    for lang in lex.languages() {
        let path = dir.join(format!("{lang}.tsv"));
        write_language_file(lex, lang, &path)?;
    }

    Ok(())
}

fn collect_language_files(dir: &Path) -> Result<Vec<(String, PathBuf)>> {
    let entries = fs::read_dir(dir).map_err(|_| AxonError::new(ErrorCode::LexiconIoFailed))?;
    let mut lang_files: Vec<(String, PathBuf)> = Vec::new();

    for entry_res in entries {
        let entry = entry_res.map_err(|_| AxonError::new(ErrorCode::LexiconIoFailed))?;
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let Some(fname) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if fname == CATEGORIES_FILE || fname == SUBCATEGORIES_FILE {
            continue;
        }
        if let Some(stem) = fname
            .strip_suffix(".tsv")
            .or_else(|| fname.strip_suffix(".txt"))
            .or_else(|| fname.strip_suffix(".json"))
            && !stem.is_empty()
        {
            lang_files.push((stem.to_lowercase(), path));
        }
    }

    // Load canonical "en" first, then remaining languages in deterministic sorted order.
    lang_files.sort_by(|(a, _), (b, _)| {
        let a_is_en = a == "en";
        let b_is_en = b == "en";
        b_is_en.cmp(&a_is_en).then_with(|| a.cmp(b))
    });

    Ok(lang_files)
}

fn load_categories_file(lex: &mut Lexicon, path: &Path) -> Result<()> {
    let file = File::open(path).map_err(|_| AxonError::new(ErrorCode::LexiconIoFailed))?;
    for line_res in BufReader::new(file).lines() {
        let line = line_res.map_err(|_| AxonError::new(ErrorCode::LexiconIoFailed))?;
        let trimmed = line.trim();
        if trimmed.is_empty() || (trimmed.starts_with('#') && !trimmed.starts_with("#\t")) {
            continue;
        }
        lex.get_or_create_category(trimmed)?;
    }
    Ok(())
}

fn load_subcategories_file(lex: &mut Lexicon, path: &Path) -> Result<()> {
    let file = File::open(path).map_err(|_| AxonError::new(ErrorCode::LexiconIoFailed))?;
    for line_res in BufReader::new(file).lines() {
        let line = line_res.map_err(|_| AxonError::new(ErrorCode::LexiconIoFailed))?;
        let trimmed = line.trim();
        if trimmed.is_empty() || (trimmed.starts_with('#') && !trimmed.starts_with("#\t")) {
            continue;
        }

        let cols: Vec<&str> = trimmed.split('\t').collect();
        if cols.len() != 3 {
            return Err(AxonError::new(ErrorCode::LexiconParseFailed));
        }

        let cat_id = lex.get_or_create_category(cols[0].trim())?;
        let mask = parse_hex_mask(cols[2].trim())?;
        lex.get_or_create_subcategory(cat_id, cols[1].trim(), mask)?;
    }
    Ok(())
}

fn load_language_file(lex: &mut Lexicon, lang: &str, path: &Path) -> Result<()> {
    if path.extension().and_then(|s| s.to_str()) == Some("json") {
        let content = fs::read_to_string(path).map_err(|_| AxonError::new(ErrorCode::LexiconIoFailed))?;
        let terms = parse_json_string_array(&content)?;
        return populate_raw_dictionary_terms(lex, lang, terms);
    }

    let file = File::open(path).map_err(|_| AxonError::new(ErrorCode::LexiconIoFailed))?;
    let mut raw_terms: Vec<String> = Vec::new();

    for line_res in BufReader::new(file).lines() {
        let line = line_res.map_err(|_| AxonError::new(ErrorCode::LexiconIoFailed))?;
        let trimmed = line.trim();
        if trimmed.is_empty() || (trimmed.starts_with('#') && !trimmed.starts_with("#\t")) {
            continue;
        }

        if !trimmed.contains('\t') {
            let term = unescape_tsv_term(trimmed);
            if !term.is_empty() {
                raw_terms.push(term);
            }
            continue;
        }

        let cols: Vec<&str> = trimmed.split('\t').collect();
        if cols.len() < 5 || cols.len() > 6 {
            return Err(AxonError::new(ErrorCode::LexiconParseFailed));
        }

        let term = unescape_tsv_term(cols[0].trim());
        let cat_name = cols[1].trim();
        let sub_name = cols[2].trim();
        let coord_r = cols[3]
            .trim()
            .parse::<f32>()
            .map_err(|_| AxonError::new(ErrorCode::LexiconParseFailed))?;
        let prior = cols[4]
            .trim()
            .parse::<f32>()
            .map_err(|_| AxonError::new(ErrorCode::LexiconParseFailed))?;
        let anchor_owned = cols
            .get(5)
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .map(unescape_tsv_term);
        let en_anchor = anchor_owned
            .as_deref()
            .or(if lang == "en" { Some(term.as_str()) } else { None });

        let cat_id = lex.get_or_create_category(cat_name)?;
        let default_mask = deterministic_subcategory_mask(cat_name, sub_name);
        let sub_id = lex.get_or_create_subcategory(cat_id, sub_name, default_mask)?;
        let sub_mask = lex
            .subcategory_meta(sub_id)
            .map(|m| m.bitmask)
            .ok_or_else(|| AxonError::new(ErrorCode::LexiconLookupFailed))?;

        let coord = SenseCoord::new(cat_id, sub_id, coord_r, sub_mask)
            .map_err(|_| AxonError::new(ErrorCode::LexiconParseFailed))?;
        let cand = SenseCandidate::new(coord, prior)
            .map_err(|_| AxonError::new(ErrorCode::LexiconParseFailed))?;

        // Avoid duplicating identical pre-loaded default symbol entries on reload.
        let already_exact = lex
            .lookup_exact(lang, &term)
            .is_some_and(|list| list.iter().any(|s| s.coord == coord));
        if !already_exact {
            lex.insert_entry(lang, &term, cand, en_anchor)?;
        }
    }

    if !raw_terms.is_empty() {
        populate_raw_dictionary_terms(lex, lang, raw_terms)?;
    }
    Ok(())
}

/// Groups plain string-array dictionary entries inside Phase 1 itself into
/// granular subcategories (`<= RAW_SUBCAT_BUCKET_SIZE` terms) with balanced 32-of-64
/// bitmasks and evenly spaced fine coordinates `r`.
pub(crate) fn populate_raw_dictionary_terms(
    lex: &mut Lexicon,
    lang: &str,
    mut raw_terms: Vec<String>,
) -> Result<()> {
    for term in &mut raw_terms {
        *term = term.to_lowercase();
    }
    raw_terms.sort();
    raw_terms.dedup();
    raw_terms.retain(|term| lex.lookup_exact(lang, term).is_none());

    if raw_terms.is_empty() {
        return Ok(());
    }

    let cat_id = lex.get_or_create_category("lexical")?;
    for (bucket_idx, chunk) in raw_terms.chunks(RAW_SUBCAT_BUCKET_SIZE).enumerate() {
        let sub_name = format!("lex_{bucket_idx:04}");
        let mask = balanced_subcategory_mask("lexical", &sub_name);
        let sub_id = lex.get_or_create_subcategory(cat_id, &sub_name, mask)?;
        let denom = chunk.len() as f32 + 1.0;

        for (idx, term) in chunk.iter().enumerate() {
            let r = (idx as f32 + 1.0) / denom;
            let coord = SenseCoord::new(cat_id, sub_id, r, mask)?;
            let cand = SenseCandidate::new(coord, 1.0)?;
            let anchor = if lang == "en" {
                Some(term.as_str())
            } else {
                None
            };
            lex.insert_entry(lang, term, cand, anchor)?;
        }
    }

    Ok(())
}

fn write_categories_file(lex: &Lexicon, path: &Path) -> Result<()> {
    let file = File::create(path).map_err(|_| AxonError::new(ErrorCode::LexiconIoFailed))?;
    let mut writer = BufWriter::new(file);
    writeln!(writer, "# category_name")
        .map_err(|_| AxonError::new(ErrorCode::LexiconIoFailed))?;
    for cat in lex.categories() {
        writeln!(writer, "{}", cat.name)
            .map_err(|_| AxonError::new(ErrorCode::LexiconIoFailed))?;
    }
    writer
        .flush()
        .map_err(|_| AxonError::new(ErrorCode::LexiconIoFailed))
}

fn write_subcategories_file(lex: &Lexicon, path: &Path) -> Result<()> {
    let file = File::create(path).map_err(|_| AxonError::new(ErrorCode::LexiconIoFailed))?;
    let mut writer = BufWriter::new(file);
    writeln!(writer, "# category\tsubcategory\tbitmask_hex")
        .map_err(|_| AxonError::new(ErrorCode::LexiconIoFailed))?;

    for sub in lex.subcategories() {
        let cat_name = lex
            .category_name(sub.category)
            .ok_or_else(|| AxonError::new(ErrorCode::LexiconLookupFailed))?;
        writeln!(
            writer,
            "{}\t{}\t0x{:016X}",
            cat_name, sub.name, sub.bitmask
        )
        .map_err(|_| AxonError::new(ErrorCode::LexiconIoFailed))?;
    }

    writer
        .flush()
        .map_err(|_| AxonError::new(ErrorCode::LexiconIoFailed))
}

fn write_language_file(lex: &Lexicon, lang: &str, path: &Path) -> Result<()> {
    let Some(entries) = lex.entries_for_lang(lang) else {
        return Ok(());
    };

    let file = File::create(path).map_err(|_| AxonError::new(ErrorCode::LexiconIoFailed))?;
    let mut writer = BufWriter::new(file);
    writeln!(writer, "# term\tcategory\tsubcategory\tr\tprior\ten_anchor")
        .map_err(|_| AxonError::new(ErrorCode::LexiconIoFailed))?;

    let mut terms: Vec<&String> = entries.keys().collect();
    terms.sort();

    for term in terms {
        if let Some(senses) = entries.get(term) {
            for cand in senses {
                let cat_name = lex
                    .category_name(cand.coord.category)
                    .ok_or_else(|| AxonError::new(ErrorCode::LexiconLookupFailed))?;
                let sub_name = lex
                    .subcategory_meta(cand.coord.subcategory)
                    .map(|m| m.name.as_str())
                    .ok_or_else(|| AxonError::new(ErrorCode::LexiconLookupFailed))?;
                let anchor = lex
                    .translate_to_en(term, cand.coord.subcategory)
                    .unwrap_or("");
                writeln!(
                    writer,
                    "{}\t{}\t{}\t{:.6}\t{:.6}\t{}",
                    escape_tsv_term(term),
                    cat_name,
                    sub_name,
                    cand.coord.coord,
                    cand.prior,
                    escape_tsv_term(anchor)
                )
                .map_err(|_| AxonError::new(ErrorCode::LexiconIoFailed))?;
            }
        }
    }

    writer
        .flush()
        .map_err(|_| AxonError::new(ErrorCode::LexiconIoFailed))
}

fn parse_hex_mask(raw: &str) -> Result<u64> {
    let hex = raw
        .strip_prefix("0x")
        .or_else(|| raw.strip_prefix("0X"))
        .unwrap_or(raw);
    u64::from_str_radix(hex, 16).map_err(|_| AxonError::new(ErrorCode::LexiconParseFailed))
}

/// Derives a balanced 64-bit signature (16 category bits + 16 subcategory bits = 32 ones)
/// when a `<lang>.tsv` file omits an explicit `subcategories.tsv` definition.
fn deterministic_subcategory_mask(cat: &str, sub: &str) -> u64 {
    balanced_subcategory_mask(cat, sub)
}

/// Escapes whitespace and backslash characters for lossless TSV persistence
/// (`" "` -> `\s`, `"\t"` -> `\t`, `"\n"` -> `\n`, `"\\"` -> `\\`).
fn escape_tsv_term(term: &str) -> String {
    let mut out = String::with_capacity(term.len());
    for ch in term.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            ' ' => out.push_str("\\s"),
            '\t' => out.push_str("\\t"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            other => out.push(other),
        }
    }
    out
}

/// Parses a JSON array of strings (`["word1", "word2", ...]`) with zero dependencies.
fn parse_json_string_array(raw: &str) -> Result<Vec<String>> {
    let bytes = raw.as_bytes();
    let n = bytes.len();
    let mut i = skip_ws(bytes, 0);
    if i >= n || bytes[i] != b'[' {
        return Err(AxonError::new(ErrorCode::LexiconParseFailed));
    }
    i = skip_ws(bytes, i + 1);
    let mut out = Vec::new();
    if i < n && bytes[i] == b']' {
        i = skip_ws(bytes, i + 1);
        if i == n {
            return Ok(out);
        }
        return Err(AxonError::new(ErrorCode::LexiconParseFailed));
    }

    loop {
        if i >= n || bytes[i] != b'"' {
            return Err(AxonError::new(ErrorCode::LexiconParseFailed));
        }
        let (s, next_i) = parse_json_string(raw, i + 1)?;
        if !s.is_empty() {
            out.push(s);
        }
        i = skip_ws(bytes, next_i);
        if i >= n {
            return Err(AxonError::new(ErrorCode::LexiconParseFailed));
        }
        match bytes[i] {
            b',' => {
                i = skip_ws(bytes, i + 1);
            }
            b']' => {
                i = skip_ws(bytes, i + 1);
                if i == n {
                    return Ok(out);
                }
                return Err(AxonError::new(ErrorCode::LexiconParseFailed));
            }
            _ => return Err(AxonError::new(ErrorCode::LexiconParseFailed)),
        }
    }
}

#[inline]
fn skip_ws(bytes: &[u8], mut i: usize) -> usize {
    while i < bytes.len() && bytes[i].is_ascii_whitespace() {
        i += 1;
    }
    i
}

fn parse_json_string(raw: &str, start: usize) -> Result<(String, usize)> {
    let mut out = String::new();
    let mut chars = raw[start..].char_indices();
    while let Some((off, ch)) = chars.next() {
        if ch == '"' {
            return Ok((out, start + off + 1));
        }
        if ch == '\\' {
            let Some((_, esc)) = chars.next() else {
                return Err(AxonError::new(ErrorCode::LexiconParseFailed));
            };
            match esc {
                '"' => out.push('"'),
                '\\' => out.push('\\'),
                '/' => out.push('/'),
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                'b' => out.push('\u{0008}'),
                'f' => out.push('\u{000C}'),
                'u' => {
                    let mut hex = String::with_capacity(4);
                    for _ in 0..4 {
                        let Some((_, h)) = chars.next() else {
                            return Err(AxonError::new(ErrorCode::LexiconParseFailed));
                        };
                        hex.push(h);
                    }
                    let code = u32::from_str_radix(&hex, 16)
                        .map_err(|_| AxonError::new(ErrorCode::LexiconParseFailed))?;
                    let decoded = char::from_u32(code)
                        .ok_or_else(|| AxonError::new(ErrorCode::LexiconParseFailed))?;
                    out.push(decoded);
                }
                _ => return Err(AxonError::new(ErrorCode::LexiconParseFailed)),
            }
        } else {
            out.push(ch);
        }
    }
    Err(AxonError::new(ErrorCode::LexiconParseFailed))
}

/// Unescapes TSV-encoded terms while remaining backward-compatible with raw `\` entries.
fn unescape_tsv_term(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut chars = raw.chars();
    while let Some(ch) = chars.next() {
        if ch == '\\' {
            match chars.next() {
                Some('\\') => out.push('\\'),
                Some('s') => out.push(' '),
                Some('t') => out.push('\t'),
                Some('n') => out.push('\n'),
                Some('r') => out.push('\r'),
                Some(other) => {
                    out.push('\\');
                    out.push(other);
                }
                None => out.push('\\'),
            }
        } else {
            out.push(ch);
        }
    }
    out
}
