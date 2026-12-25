# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

## [0.2.1] - 2026-12-25

### Added
- Native `.axon` binary checkpoint and complete model bundle persistence (`src/train/checkpoint.rs`: `save_checkpoint`, `load_checkpoint`, `save_model_bundle`, `load_model_bundle`, `AxonModel::save_bundle`, `AxonModel::load_bundle`) writing `model.axon`, `config.json`, and `lexicon/` with sanitized error codes `ERR-0600004` and `ERR-0600005`.
- Exact lexicon directory loader (`Lexicon::load_dir_exact`) for faithful bundle and custom balanced dictionary reloads.
- End-to-end training benchmark and model bundle exporter example (`examples/train_hf.rs`).

### Changed
- Upgraded automatic dynamic and directory-fallback 64-bit signatures (`src/tokenizer/proximity.rs` and `src/tokenizer/io.rs`) to balanced 32-of-64 bitmasks to eliminate sparse-bit majority-zero bias during training and Jaccard decoding.

## [0.2.0] - 2026-12-25

### Added
- Real portable GPU and integrated GPU (iGPU) compute backend (`src/backend/gpu.rs`) powered by optional `wgpu 24` (`features = ["igpu"]` / `["wgpu"]`) with reusable scratch buffers and 5 native WGSL kernels (`matvec`, `matvec_transpose`, `accumulate_outer`, 64-bit `bitmask_jaccard`, `linear_scan`).
- Zero-dependency cross-platform CPU, RAM, and GPU/UMA hardware profiler (`src/backend/hardware.rs`) and `ActiveBackend::auto_detect()` (`src/backend/mod.rs`).
- Directory-based lexicon persistence (`src/tokenizer/io.rs`, `Lexicon::load_dir`, `Lexicon::save_dir`, `HybridTokenizer::from_lexicon_dir`) preserving dynamic categories, subcategories, bitmasks, and multilingual alignments in lightweight TSV files.
- End-to-end `ComputeBackend` / `ActiveBackend` dispatch wired directly into `ReversibleLayer`, `LayerStack`, `CrossHead`, `OutputHead`, `backward_stack`, `AxonModel`, and `Trainer` with verified CPU vs. real iGPU training parity.

### Changed
- Clarified repository and crate positioning to emphasize memory-efficient training of capable models across CPU, iGPU, and consumer GPU hardware without requiring datacenter GPUs.

### Fixed
- Preserved insertion-order invariance of polysemous sense priors by normalizing prior weights during local disambiguation instead of mutating raw weights on each `Lexicon::insert_entry` call.

## [0.1.0] - 2026-12-25

### Added
- Modular Rust crate scaffolding (`Cargo.toml`, `src/` modules, and `tests/` placeholders).
- Core error sanitization (`src/error.rs`) and catalog (`ERROR_CODES.md`).
- Validated model and training configuration structures (`src/config.rs`) and crate facade (`src/lib.rs`).
- Repository documentation (`README.md`, `CHANGELOG.md`, `SUMMARY.md`).
- Custom MIT-based `LICENSE` by Kreive Tech excluding Anthropic, PBC and its affiliates, wired via `license-file` in `Cargo.toml`.
- Phase 1 hybrid proximity tokenizer (`src/tokenizer/` and `tests/phase1_tokenizer.rs`) with 16-byte `SenseCoord`, `AND + POPCNT` proximity, dynamic categories/subcategories, symbols in lexicon, Damerau-Levenshtein matching, and Top-1 local disambiguation.
- Phase 2 initial tensor generation (`src/tensor/` and `tests/phase2_tensor.rs`) with symmetric `i8` quantization (`Q_8`), bipolar bitmask + Chebyshev synthesis, dynamic `gamma`/`beta` modulation, and zero-activation sparse backward gradients.
- Phase 3 reversible sparse categorical layers (`src/layer/` and `tests/phase3_layer.rs`) with static `K_max` `i8` slot buffer, energy decay/absorption eviction, `AND + POPCNT` convex context reader, and low-rank Softsign reversible blocks.
- Phase 4 compact 65-D output head (`src/head/` and `tests/phase4_head.rs`) with cross projection, Squared Hinge + Huber loss, and `POPCNT` + binary-search multilingual decoding.
- Phase 5 end-to-end training (`src/train/` and `tests/phase5_train.rs`) with `AxonModel`, `Trainer`, exact layer reversal + full-sequence linear reverse scan, `O(m + n)` factored adaptive optimizer, and Active-Only sparse modulation updates.
- Compute backend abstractions (`src/backend/`) with zero-dependency native CPU backend (`POPCNT`, SIMD-friendly loops, scoped thread cap, linear prefix scan) and portable WGSL GPU/iGPU kernel interface.
