# `axonr` vs. Traditional Training Pipelines (Tesla T4 Benchmark)

Measured training performance of `axonr` (`v0.3.1+`, `c16ae55`) on an NVIDIA Tesla T4 (`16 GB` VRAM, Google Colab `T4 High-RAM` runtime, `8` CPU cores, `52 GB` host RAM) using pure portable `wgpu` (Vulkan, zero CUDA) in `FP32`, compared against typical PyTorch (`nanoGPT` / Hugging Face) and Rust (`Candle` / `Burn`) Transformer training baselines on the same hardware class.

---

## 1. Observed `axonr` Training Metrics (`Tesla T4`, `batch_size = 32`)

- **Model architecture:** `L = 12`, `d = 128`, `half_dim = 64`, `r = 32`, `29,884` categories, `337,247` active subcategories, `O(1)` reversible `i16` state (`205.6 MB` `.axon` checkpoint).
- **Corpus:** `HuggingFaceH4/ultrachat_200k` (`230,599,973` tokens warmed up across `stage_b_chat.txt` + `eval_chat.txt`).
- **Execution environment:** `ExecutionEnvironment::DiscreteGpu` with single-dispatch VRAM temporal `F` forward/reverse scan fusion, length-bucketed batching, and batched held-out evaluation.

| Step | Elapsed Time | Batch Tokens | Mean Loss | Bit Loss | Cumulative Throughput | Host RAM (`VmRSS`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `25` | `325.51 s` | `18,690` | `0.690557` | `0.631251` | `3,085.4 tok/s` | `4.69 GB` |
| `50` | `429.25 s` | `7,706` | `0.702286` | `0.641097` | `4,147.6 tok/s` | `4.45 GB` |
| `75` | `543.73 s` | `16,299` | `0.703176` | `0.642900` | `4,862.6 tok/s` | `4.45 GB` |
| `100` | `657.63 s` | `27,943` | `0.696842` | `0.636602` | `5,285.0 tok/s` | `4.51 GB` |

- **GPU utilization:** `~83%` SM utilization on Tesla T4 with **`~600 MiB` VRAM** (`~4%` of `15 GB`).
- **Speedup from environment separation + VRAM temporal fusion:** time to `step 100` dropped from `8,463.58 s` (~`2h 21m` at `412.6 tok/s`) to **`657.63 s` (~`11m` at `5,285.0 tok/s` cumulative)** — a **12.9x wall-clock speedup**.

---

## 2. Comparison Against Traditional Frameworks (Tesla T4, `FP32`)

| Metric | `axonr` (`wgpu` Vulkan, zero CUDA) | PyTorch (`nanoGPT` / HF Trainer) | Rust `Candle` / `Burn` |
| :--- | :--- | :--- | :--- |
| **T4 Throughput (`FP32`)** | **`5,285` to `~7,400 tok/s`** (measured) | `5,000` to `15,000 tok/s` (native CUDA / cuBLAS) | `Candle` is inference-first (CUDA for fast GPU; `wgpu` lags behind CUDA); `Burn` (`wgpu`) relies on generic autodiff |
| **VRAM Footprint** | **`~600 MiB` (`0.6 GB`)** | `6 GB` to `9+ GB` (attention `O(T^2)` + activations + AdamW) | `4 GB` to `10+ GB` (autodiff graph + vocabulary logits) |
| **`337,247`-Entry Output Space** | **Fits in `~600 MiB` VRAM** (66-D geometric head, zero `softmax`) | **OOM on `16 GB` T4** (`32 x 1024 x 337k` `FP32` logits alone require `~44 GB` VRAM) | **OOM on `16 GB` T4** under standard Transformer `softmax` over `337k` classes |
| **Hardware Portability** | **Zero CUDA lock-in** (NVIDIA, AMD, Intel iGPU, Apple Metal, multi-thread CPU) | Requires CUDA/ROCm + heavy Python runtime | `Candle` fast path requires CUDA/Metal; `wgpu` lacks fused recurrent temporal scans |

---

## 3. Why the Resource Profile Differs

1. **Zero `O(T^2)` KV/attention matrices:** Reversible `F`/`G` blocks with `O(1)` `i16` categorical memory keep VRAM constant across long conversations instead of growing quadratically with sequence length.
2. **Zero `V`-way `softmax` bottleneck:** The 66-D CrossHead predicts a 64-bit semantic signature, fine coordinate `r`, and spacing flag, avoiding multi-gigabyte vocabulary logit tensors during both forward and backward passes.
3. **Environment-calibrated execution:** `DiscreteGpu` keeps full-sequence `F` scans resident in VRAM, `CpuAndIgpu` splits micro-ops and heavy parallel batches across shared UMA memory, and `CpuOnly` scales cleanly across host threads (`N - 1` or `AXONR_THREADS`).
