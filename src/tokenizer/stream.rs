//! Bounded-memory streaming corpus warm-up and background chunk prefetching.

use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver};
use std::thread::{self, JoinHandle};

use crate::error::{AxonError, ErrorCode, Result};
use crate::tokenizer::HybridTokenizer;
use crate::tokenizer::sense::ResolvedToken;

/// Pre-populates `tok`'s lexicon and caches by streaming `path` once without retaining
/// all tokenized sequences in memory.
pub fn warm_lexicon_from_path(
    tok: &mut HybridTokenizer,
    path: &Path,
    lang: &str,
) -> Result<(usize, usize)> {
    let file = File::open(path).map_err(|_| AxonError::new(ErrorCode::LexiconIoFailed))?;
    let mut reader = BufReader::new(file);
    let mut line_buf = String::new();
    let mut lines_seen = 0usize;
    let mut tokens_seen = 0usize;

    loop {
        line_buf.clear();
        let n = reader
            .read_line(&mut line_buf)
            .map_err(|_| AxonError::new(ErrorCode::LexiconIoFailed))?;
        if n == 0 {
            break;
        }
        let trimmed = line_buf.trim();
        if trimmed.is_empty() {
            continue;
        }
        lines_seen += 1;
        if let Ok(tokens) = tok.tokenize(lang, trimmed)
            && tokens.len() >= 4
        {
            tokens_seen += tokens.len();
        }
    }

    Ok((lines_seen, tokens_seen))
}

/// Background-threaded chunk reader and tokenizer with bounded channel backpressure.
pub struct ChunkPrefetcher {
    rx: Option<Receiver<Vec<Vec<ResolvedToken>>>>,
    handle: Option<JoinHandle<()>>,
}

impl ChunkPrefetcher {
    /// Spawns a worker thread that reads `chunk_lines` non-empty lines from `path`,
    /// tokenizes sequences of length `>= 4`, and buffers up to `prefetch_depth` chunks.
    pub fn spawn(
        mut tok: HybridTokenizer,
        path: PathBuf,
        lang: String,
        chunk_lines: usize,
        prefetch_depth: usize,
    ) -> Result<Self> {
        let file = File::open(&path).map_err(|_| AxonError::new(ErrorCode::LexiconIoFailed))?;
        let (tx, rx) = mpsc::sync_channel(prefetch_depth.max(1));
        let limit = chunk_lines.max(1);

        let handle = thread::spawn(move || {
            let mut reader = BufReader::new(file);
            let mut line_buf = String::new();
            let mut eof = false;

            while !eof {
                let mut chunk = Vec::with_capacity(limit);
                for _ in 0..limit {
                    line_buf.clear();
                    let Ok(n) = reader.read_line(&mut line_buf) else {
                        eof = true;
                        break;
                    };
                    if n == 0 {
                        eof = true;
                        break;
                    }
                    let trimmed = line_buf.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    if let Ok(tokens) = tok.tokenize(&lang, trimmed)
                        && tokens.len() >= 4
                    {
                        chunk.push(tokens);
                    }
                }
                if !chunk.is_empty() && tx.send(chunk).is_err() {
                    break;
                }
            }
        });

        Ok(Self {
            rx: Some(rx),
            handle: Some(handle),
        })
    }
}

impl Iterator for ChunkPrefetcher {
    type Item = Vec<Vec<ResolvedToken>>;

    fn next(&mut self) -> Option<Self::Item> {
        self.rx.as_ref()?.recv().ok()
    }
}

impl Drop for ChunkPrefetcher {
    fn drop(&mut self) {
        self.rx.take();
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

/// Orders sequence indices into length-homogeneous batches of `batch_size` (minimizing
/// max-length tail imbalance within each batch) and deterministically shuffles the
/// order of batches using `seed`.
pub fn length_bucketed_indices(
    seqs: &[Vec<ResolvedToken>],
    batch_size: usize,
    seed: u64,
) -> Vec<usize> {
    if seqs.is_empty() {
        return Vec::new();
    }
    let bsize = batch_size.max(1);
    let mut sorted: Vec<usize> = (0..seqs.len()).collect();
    sorted.sort_by_key(|&i| seqs[i].len());

    let num_batches = sorted.len().div_ceil(bsize);
    let mut batch_order: Vec<usize> = (0..num_batches).collect();
    let mut state = seed;
    for i in (1..batch_order.len()).rev() {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let j = (z as usize) % (i + 1);
        batch_order.swap(i, j);
    }

    let mut out = Vec::with_capacity(sorted.len());
    for b in batch_order {
        let start = b * bsize;
        let end = (start + bsize).min(sorted.len());
        out.extend_from_slice(&sorted[start..end]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::ModelConfig;

    #[test]
    fn warm_lexicon_and_prefetcher_preserve_chunks_in_order() {
        let dir = std::env::temp_dir().join("axonr_stream_test");
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("sample.txt");
        std::fs::write(
            &path,
            "hello world from axonr\n\nsecond line has four words\nthird line also works fine\n",
        )
        .expect("write sample");

        let cfg = ModelConfig::default();
        let mut tok = HybridTokenizer::with_defaults(&cfg).expect("tokenizer");
        let (lines, tokens) = warm_lexicon_from_path(&mut tok, &path, "en").expect("warm");
        assert_eq!(lines, 3);
        assert!(tokens >= 12);
        let subs_before = tok.lexicon().subcategory_count();

        let prefetcher = ChunkPrefetcher::spawn(tok.clone(), path.clone(), "en".into(), 2, 2)
            .expect("spawn prefetcher");
        let chunks: Vec<Vec<Vec<ResolvedToken>>> = prefetcher.collect();
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].len(), 1);
        assert_eq!(chunks[1].len(), 2);
        assert_eq!(tok.lexicon().subcategory_count(), subs_before);

        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_dir(&dir);
    }

    #[test]
    fn length_bucketed_indices_groups_similar_lengths_and_covers_all_sequences() {
        let cfg = ModelConfig::default();
        let mut tok = HybridTokenizer::with_defaults(&cfg).expect("tokenizer");
        let lines = [
            "a b c d e f g h i j k l m n o p",
            "one two",
            "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu",
            "short text",
            "tiny",
            "medium length sentence with seven words",
            "another medium sentence with seven words",
            "x y",
        ];
        let seqs: Vec<Vec<ResolvedToken>> = lines
            .iter()
            .map(|l| tok.tokenize("en", l).expect("tok"))
            .collect();

        let order = length_bucketed_indices(&seqs, 2, 12345);
        assert_eq!(order.len(), seqs.len());
        assert_eq!(order, length_bucketed_indices(&seqs, 2, 12345));

        let mut seen = order.clone();
        seen.sort_unstable();
        assert_eq!(seen, (0..seqs.len()).collect::<Vec<_>>());

        // Longest sequence and shortest sequence should never share a 2-sequence bucket
        let shortest_idx = (0..seqs.len()).min_by_key(|&i| seqs[i].len()).expect("min");
        let longest_idx = (0..seqs.len()).max_by_key(|&i| seqs[i].len()).expect("max");
        for batch in order.chunks(2) {
            assert!(!(batch.contains(&shortest_idx) && batch.contains(&longest_idx)));
        }
    }
}
