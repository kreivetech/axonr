# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added
- Explicit runtime execution environment separation (`ExecutionEnvironment::{DiscreteGpu, CpuAndIgpu, CpuOnly}` in `src/backend/hardware.rs` and `ActiveBackend::{DiscreteGpu, CpuAndIgpu, Cpu}` in `src/backend/mod.rs`), pairing dedicated VRAM GPUs with full VRAM residency, UMA integrated GPUs with thresholded cooperative CPU+iGPU execution (`IGPU_DISPATCH_MIN_OPS`), and CPU-only hosts with calibrated multi-threading (`resolve_thread_count` and `AXONR_THREADS`).
- Single-dispatch dedicated-GPU temporal scan engine (`src/backend/gpu_temporal.rs`, `src/backend/gpu_temporal_shaders.rs`, `src/layer/temporal_bridge.rs`) running full-sequence block-`F` forward and reverse scans inside VRAM to eliminate per-token PCIe `Maintain::Wait` round-trips, alongside extracted `wgpu` dispatch helpers (`src/backend/gpu_dispatch.rs`).
- Streaming corpus lexicon warm-up, bounded background chunk prefetcher, and length-bucketed batch ordering (`warm_lexicon_from_path`, `ChunkPrefetcher`, and `length_bucketed_indices` in `src/tokenizer/stream.rs`).
- Batched backend-dispatched head inference (`OutputHead::forward_batch_with_backend` and `AxonModel::encoder_mut`).

### Changed
- Widened category and subcategory identifiers from `u16` to `u32` across `SenseCoord`, `Lexicon`, modulation tables, layer slots, decoding, and checkpoints.
- Added high-water active-slot tracking and lazy slot buffer allocation in `LayerState` (`src/layer/state.rs`, `src/layer/context.rs`) plus touched-slot gradient sizing and deferred outer-product accumulation across `backward_g_batch_with_cache` and `CrossHead::backward_batch_with_cache`.
- Eliminated per-subcategory language string allocations and redundant decode-table hash probes in `decode_prediction_with_options` (`src/head/decode.rs`, `src/tokenizer/lexicon.rs`), and upgraded `evaluate_heldout` in `examples/train_chat.rs` to run batched on the active backend.

## [0.3.1] - 2026-12-29

### Added
- Batched compute primitives (`batch_matvec`, `batch_matvec_transpose`, `batch_accumulate_outer`, `invalidate_cache`) on `ComputeBackend`, multi-threaded batching in `CpuBackend`, and 2D WGSL shaders (`WGSL_BATCH_MATVEC`, `WGSL_BATCH_MATVEC_TRANSPOSE`, `WGSL_BATCH_OUTER_ACC`) in `GpuBackend`.
- Bounded VRAM weight-buffer cache (`WeightCache` in `src/backend/gpu_cache.rs`) avoiding repeated host-to-VRAM matrix uploads within a training step while staying a zero-cost no-op on CPU.

### Changed
- Batched `CrossHead` (`OutputHead::loss_and_backward_batch_with_space_and_backend`), `ReversibleLayer` block `G` forward/backward, and active-sequence `F` forward/backward across `LayerStack::forward_batch_with_backend` and `backward_stack_batch_with_backend`.
- Updated `examples/train_chat.rs` to auto-select hardware GPU/iGPU via `Trainer::new` and `scripts/colab_train.sh` to reuse/cache the UltraChat corpus in Google Drive.

## [0.3.0] - 2026-12-28

### Added
- 64-bit causal `context_id: u64` SimHash tracker (`CausalContextTracker`) with `f64` bit-vote accumulators, injecting 64-bit topic context directly into Chebyshev channels `base[64..]` while keeping `base[0..64]` pure for token bitmasks.
- 64-bit inverted subcategory index (`subcategory_bit_index`) in `Lexicon` for fast candidate filtering in `find_closest_subcategory`.
- Host-RAM-aware dynamic cache sizing (`dynamic_cache_entry_budget`) reserving at least `1024 MiB` free for the OS in `HybridTokenizer` and `InitialTensorEncoder`.
- English mathematical specification (`MATHEMATICAL_ARCHITECTURE.md`) at repository root alongside updated `README.md` library usage examples and `SUMMARY.md`.
- Atomic special-token registration (`HybridTokenizer::register_special_token` for `<think>`, `</think>`, `<eos>`), configurable `context_decay` in `ModelConfig`, and unbounded `AxonModel::generate_until_eos` decoding.
- Streaming `HuggingFaceH4/ultrachat_200k` dataset fetcher (`scripts/fetch_training_data.py`), streaming `examples/train_chat.rs`, and one-shot Colab GPU trainer (`scripts/colab_train.sh`).

### Changed
- Upgraded `LayerState` and `StepTrace` from `i8` to `i16` (`Q_16`) and updated `read_context_inner` to scale-invariant cosine similarity top-4 routing (`MAX_READ_SLOTS = 4`).
- Added a second residual `softsign` nonlinear block (`w_mix2`, `b_mix2`) to `CrossHead` (`CHECKPOINT_VERSION = 4`, backward-compatible with `v1`-`v3`).
- Ordered intra-subcategory `r` coordinates by `damerau_levenshtein` edit distance without wrap-around (`proximity_shifted_coord`) and set `R_LOSS_SCALE = 4.0` in hybrid loss.
- Removed hardcoded punctuation/whitespace defaults and fixed `32_768`/`8_192` cache caps; `AxonModel::new` auto-scales `k_max` for emergent categories.
- Achieved `10/10` exact matches on both the zero-dictionary 10-line dynamic `eval_chat` benchmark and the 10-line `<think> ... </think> ... <eos>` reasoning benchmark (`zero_dictionary_think_10_lines_learns_reasoning_and_eos`).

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
