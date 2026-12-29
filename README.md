# axonr

> A memory-efficient neural model training library written in Rust, engineered from first principles to train capable models fast on CPUs, integrated GPUs (iGPUs), and consumer GPUs without requiring datacenter H100 hardware.

## Core Capabilities

* **Zero-Dictionary Hybrid Proximity Tokenization:** Starts with an empty emergent lexicon (`Lexicon::new()`), derives 64-bit semantic bitmasks from character n-grams, orders morphological/proximity coordinates `r` by Damerau-Levenshtein distance, indexes subcategories by 64-bit inverted buckets, tracks structural `leading_space` without duplicating words, and computes a collision-resistant 64-bit causal `context_id: u64`.
* **Zero Vocabulary Embedding Table:** Synthesizes initial tensors directly from pure 64-bit bipolar bitmasks, Chebyshev polynomials $T_k(2r - 1)$, `u64` causal context modulation, and active-only per-category/per-subcategory affine modulation, with host-RAM-aware dynamic caching.
* **Reversible Sparse Categorical Memory:** Replaces dense attention heads, quadratic `Q K^T`, `softmax`, and growing KV caches with fixed `i16` (`Q_16`) context slots, scale-invariant cosine top-4 routing, and low-rank Softsign reversible blocks.
* **Compact 66-D Output Head:** Replaces full-vocabulary `V`-dimensional logits and cross-entropy with a 2-block residual Softsign `CrossHead`, 66-D `(p_bit, p_r, p_space)` Squared Hinge + Huber loss (`R_LOSS_SCALE = 4.0`, `SPACE_LOSS_WEIGHT = 0.15`), and microsecond `POPCNT` + binary search decoding.
* **Memory-Efficient Exact Training:** Combines layer-wise reversal, exact linear reverse scan over full sequences, active-only sparse modulation updates, a row/column factored adaptive optimizer, and `.axon` v4 model bundles.

## Quick Start

Requires a recent Rust toolchain (`cargo` and `rustc`).

```toml
# Zero-dependency CPU core
[dependencies]
axonr = "0.3"

# Integrated or discrete GPU acceleration via Vulkan, Metal, or DX12 (Intel, AMD, Apple, NVIDIA)
# axonr = { version = "0.3", features = ["igpu"] }
```

```bash
cargo check
cargo test
cargo test --features igpu
```

## Library Usage Examples

### 1. Zero-Dictionary Tokenization, Training, and Next-Token Decoding

```rust
use axonr::{ModelConfig, TrainConfig};
use axonr::tokenizer::HybridTokenizer;
use axonr::train::{AxonModel, Trainer, algebraic_lr};

fn main() -> axonr::Result<()> {
    let mut model_cfg = ModelConfig::default();
    model_cfg.chebyshev_order = 64; // model_dim = 64 + 64 = 128
    model_cfg.num_layers = 4;
    model_cfg.rank = 32;

    let mut tokenizer = HybridTokenizer::with_defaults(&model_cfg)?;

    let corpus = [
        "user: what is 2 + 2? assistant: 4",
        "user: rust function sum assistant: fn sum(a: i32, b: i32) -> i32 { a + b }",
    ];
    let sequences: Vec<_> = corpus
        .iter()
        .map(|line| tokenizer.tokenize("en", line))
        .collect::<axonr::Result<Vec<_>>>()?;

    let mut model = AxonModel::new(
        model_cfg.clone(),
        tokenizer.lexicon().category_count(),
        tokenizer.lexicon().subcategory_count(),
        42,
    )?;

    let mut trainer = Trainer::new(&model_cfg, TrainConfig::default())?;
    let seq_refs: Vec<&[_]> = sequences.iter().map(Vec::as_slice).collect();

    for step in 0..200 {
        let lr = algebraic_lr(3e-2, 3e-4, step, 10, 0.015);
        trainer.set_learning_rate(lr)?;
        let report = trainer.train_batch(&mut model, &seq_refs)?;
        if step % 50 == 0 {
            println!("step={} mean_loss={:.4}", report.step, report.mean_loss);
        }
    }

    let prompt = tokenizer.tokenize("en", "user: what is 2 + 2? assistant:")?;
    let next = model.decode_next(&prompt, tokenizer.lexicon(), "en")?;
    println!("predicted='{}' leading_space={}", next.term, next.leading_space);
    Ok(())
}
```

### 2. Incremental `O(1)` Streaming Session & Bundle Persistence

```rust
use std::path::Path;
use axonr::head::decode_prediction;
use axonr::tokenizer::HybridTokenizer;
use axonr::train::AxonModel;

fn stream_and_save(model: &mut AxonModel, tokenizer: &mut HybridTokenizer) -> axonr::Result<()> {
    let prompt = tokenizer.tokenize("en", "user: hello assistant:")?;
    let mut session = model.start_session()?;
    let mut pred = model.feed_prompt_session(&mut session, &prompt)?;

    let mut generated = String::new();
    for _ in 0..16 {
        let decoded = decode_prediction(&pred, tokenizer.lexicon(), "en")?;
        if decoded.leading_space && !generated.is_empty() {
            generated.push(' ');
        }
        generated.push_str(&decoded.term);

        let next_tok = tokenizer.tokenize("en", &decoded.term)?[0];
        pred = model.step_session(&mut session, &next_tok)?;
    }

    model.save_bundle(tokenizer.lexicon(), Path::new("runs/my_model"))?;
    let (_loaded_model, _loaded_lexicon) = AxonModel::load_bundle(Path::new("runs/my_model"))?;
    Ok(())
}
```

### 3. Reasoning Tokens (`<think>`, `</think>`) & Unbounded `<eos>` Generation

```rust
use axonr::ModelConfig;
use axonr::tokenizer::HybridTokenizer;
use axonr::train::AxonModel;

fn generate_reasoning(model: &mut AxonModel, cfg: &ModelConfig) -> axonr::Result<String> {
    let mut tok = HybridTokenizer::with_defaults(cfg)?;
    tok.register_special_token("<think>")?;
    tok.register_special_token("</think>")?;
    tok.register_special_token("<eos>")?;

    // Set `cfg.context_decay = 0.99` when training long reasoning chains.
    let prompt = tok.tokenize("en", "user: sum two and three assistant:")?;
    model.generate_until_eos(&prompt, &mut tok, "en", "<eos>", None)
}
```

## Architecture

```text
axonr/
├── Cargo.toml                  # Crate configuration and hardened release profile
├── LICENSE                     # Custom MIT-based license with entity exclusion
├── README.md                   # Project overview, quick start, and library examples
├── MATHEMATICAL_ARCHITECTURE.md # End-to-end mathematical specification (English)
├── CHANGELOG.md                # Release and development history
├── SUMMARY.md                  # Repository directory map
├── ERROR_CODES.md              # Sanitized error code catalog
├── src/
│   ├── lib.rs                  # Public crate facade and re-exports
│   ├── error.rs                # Sanitized AxonError and ErrorCode definitions
│   ├── config.rs               # Validated ModelConfig and TrainConfig
│   ├── backend/                # Compute abstractions (CPU, wgpu GPU/iGPU, host RAM budget)
│   ├── tokenizer/              # Phase 1: emergent proximity, ordered r, 64-bit index, u64 context
│   ├── tensor/                 # Phase 2: i16/i8 quant, synthesis, dynamic modulation
│   ├── layer/                  # Phase 3: i16 slot buffer, cosine top-4 read, reversible blocks
│   ├── head/                   # Phase 4: 2-block Softsign CrossHead, 66-D loss, fast decode
│   └── train/                  # Phase 5: reversible backward, linear scan, optimizer, .axon v4
├── examples/                   # End-to-end chat and HuggingFace training examples
└── tests/                      # Phase-by-phase integration and numerical verification tests
```

## Documentation

* [Mathematical Architecture](MATHEMATICAL_ARCHITECTURE.md)
* [Error Codes Catalog](ERROR_CODES.md)
* [Directory Map](SUMMARY.md)
* [Changelog](CHANGELOG.md)

## License

Copyright (c) 2026 [Kreive Tech](https://kreive.com.br) (`contact@kreive.com.br`). Licensed under a custom MIT-based license with an express entity exclusion for Anthropic, PBC and its affiliates. See [LICENSE](LICENSE) for full terms.
