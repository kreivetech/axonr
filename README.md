# axonr

> A memory-efficient neural model training library written in Rust, engineered from first principles to train capable models fast on CPUs, integrated GPUs (iGPUs), and consumer GPUs without requiring datacenter H100 hardware.

## Core Capabilities

* **Hybrid Proximity Tokenization:** Uses an English-anchored dictionary (words and symbols) with Damerau-Levenshtein proximity, dynamic subcategory creation, 64-bit semantic bitmasks, and Top-1 collapsed 16-byte token coordinates.
* **Zero Vocabulary Embedding Table:** Synthesizes initial tensors directly from bipolar bitmasks and Chebyshev polynomials with dynamic per-category and per-subcategory affine modulation.
* **Reversible Sparse Categorical Memory:** Replaces dense attention heads, quadratic `Q K^T`, `softmax`, and growing KV caches with fixed `i8` context slots, `AND + POPCNT` routing, and low-rank Softsign reversible blocks.
* **Compact 65-D Output Head:** Replaces full-vocabulary `V`-dimensional logits and cross-entropy with a 65-D cross projection, Squared Hinge + Huber loss, and microsecond `POPCNT` + binary search decoding.
* **Memory-Efficient Exact Training:** Combines layer-wise reversal, exact linear reverse scan over full sequences, active-only sparse modulation updates, and a row/column factored adaptive optimizer.

## Quick Start

Requires a recent Rust toolchain (`cargo` and `rustc`).

```toml
# Zero-dependency CPU core
[dependencies]
axonr = "0.2"

# Integrated or discrete GPU acceleration via Vulkan, Metal, or DX12 (Intel, AMD, Apple, NVIDIA)
# axonr = { version = "0.2", features = ["igpu"] }
```

```bash
cargo check
cargo test
cargo test --features igpu
```

## Architecture

```text
axonr/
├── Cargo.toml                  # Crate configuration and hardened release profile
├── LICENSE                     # Custom MIT-based license with entity exclusion
├── README.md                   # Project overview and quick start
├── CHANGELOG.md                # Release and development history
├── SUMMARY.md                  # Repository directory map
├── ERROR_CODES.md              # Sanitized error code catalog
├── src/
│   ├── lib.rs                  # Public crate facade and re-exports
│   ├── error.rs                # Sanitized AxonError and ErrorCode definitions
│   ├── config.rs               # Validated ModelConfig and TrainConfig
│   ├── backend/                # Compute abstractions (CPU native and wgpu GPU/iGPU)
│   ├── tokenizer/              # Phase 1: proximity, dynamic subcategories, disambiguation
│   ├── tensor/                 # Phase 2: i8 quantization, synthesis, dynamic modulation
│   ├── layer/                  # Phase 3: fixed i8 slot buffer, sparse context, reversible blocks
│   ├── head/                   # Phase 4: 65-D projection, hybrid loss, fast decode
│   └── train/                  # Phase 5: reversible backward, linear scan, optimizer, .axon checkpoints
├── examples/                   # End-to-end training benchmark and bundle export example
└── tests/                      # Phase-by-phase integration and numerical verification tests
```

## Documentation

* [Error Codes Catalog](ERROR_CODES.md)
* [Directory Map](SUMMARY.md)
* [Changelog](CHANGELOG.md)

## License

Copyright (c) 2026 [Kreive Tech](https://kreive.com.br) (`contact@kreive.com.br`). Licensed under a custom MIT-based license with an express entity exclusion for Anthropic, PBC and its affiliates. See [LICENSE](LICENSE) for full terms.
