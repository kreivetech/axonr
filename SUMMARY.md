# Repository Summary

Directory map for quick navigation across `axonr`.

## Root

- `Cargo.toml`: Crate manifest, zero-dependency core setup, custom license reference, and stripped release profile.
- `LICENSE`: Custom MIT-based software license by Kreive Tech with express exclusion of Anthropic, PBC and affiliates.
- `README.md`: Project overview, capabilities, quick start, and Rust library usage examples.
- `MATHEMATICAL_ARCHITECTURE.md`: Complete English mathematical specification of all five `axonr` phases.
- `BENCHMARK.md`: Measured Tesla T4 training throughput, VRAM footprint, and comparison against PyTorch and Rust ML baselines.
- `CHANGELOG.md`: Keep a Changelog history of project changes.
- `SUMMARY.md`: Concise map of repository files and modules.
- `ERROR_CODES.md`: Internal catalog of domain-grouped sanitized error codes.

## Main Directories

- `src/`: Rust library implementation organized by pipeline phase.
  - `lib.rs`: Public API facade and module wiring.
  - `error.rs`: `ErrorCode`, `AxonError`, `Result<T>`, and centralized error sanitizer.
  - `config.rs`: `ModelConfig` and `TrainConfig` with strict validation.
  - `backend/`: Environment-separated compute backends (`mod.rs`), native multi-thread CPU (`cpu.rs`), portable `wgpu` GPU/iGPU (`gpu.rs`), `wgpu` scratch/readback dispatch helpers (`gpu_dispatch.rs`), single-dispatch dedicated-GPU temporal scan engine (`gpu_temporal.rs`, `gpu_temporal_shaders.rs`), 2D/1D WGSL shaders (`gpu_shaders.rs`), VRAM weight/gradient caches (`gpu_cache.rs`), and host hardware/environment profiler (`hardware.rs`).
  - `tokenizer/`: Phase 1 hybrid proximity tokenizer (`sense.rs`, `lexicon.rs`, `io.rs`, `proximity.rs`, `disambiguate.rs`, and streaming warm-up/prefetcher `stream.rs`).
  - `tensor/`: Phase 2 initial tensor generation (`quant.rs`, `synthesis.rs`, `modulation.rs`).
  - `layer/`: Phase 3 reversible sparse categorical layers (`state.rs`, `context.rs`, `reversible.rs`, and VRAM temporal trace bridge `temporal_bridge.rs`).
  - `head/`: Phase 4 65-D output head, loss, and decode (`projection.rs`, `loss.rs`, `decode.rs`).
  - `train/`: Phase 5 reversible backward, linear scan, factored optimizer, and `.axon` checkpoint persistence (`backward.rs`, `optimizer.rs`, `checkpoint.rs`).
- `examples/`: End-to-end training benchmark and bundle exporter (`train_hf.rs`).
- `tests/`: Integration and numerical verification suites (`phase1_tokenizer.rs` through `phase5_train.rs`).
