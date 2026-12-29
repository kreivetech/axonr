---
title: "Mathematical Architecture of axonr"
version: "0.3.0"
author: "Kreive Tech <contact@kreive.com.br>"
organization: "Kreive Tech"
homepage: "https://kreive.com.br"
repository: "https://github.com/kreivetech/axonr"
license: "MIT-based custom license (see LICENSE)"
---

# Mathematical Architecture of `axonr`

> Copyright (c) Kreive Tech (`https://kreive.com.br`). Proprietary mathematical architecture and formulation of the `axonr` engine (`v0.3.0`), from raw text tokenization to reversible training and microsecond inference on CPUs, integrated GPUs (iGPUs), and consumer GPUs.

---

## Architecture Overview

| Phase | Module | Core Mechanism | Complexity / Memory |
| --- | --- | --- | --- |
| 1 | `src/tokenizer/` | Zero-dictionary emergent proximity, 64-bit semantic bitmasks, edit-distance ordered `r`, `u64` causal `context_id` | $16\text{ B}$ `SenseCoord` + $O(1)$ bit-indexed lookup |
| 2 | `src/tensor/` | Pure `bitmask` bipolar unpack + Chebyshev polynomial basis $T_k(2r - 1)$ + `u64` context modulation + active-only $\gamma_c, \beta_s$ | Zero $V \times d$ embedding table |
| 3 | `src/layer/` | Reversible low-rank Softsign coupling + `i16` (`Q_16`) fixed-slot memory + scale-invariant cosine top-4 context read | $O(1)$ state per layer, zero KV cache growth |
| 4 | `src/head/` | 2-block residual Softsign `CrossHead` + 66-D output `(p_bit, p_r, p_space)` + Squared Hinge & Huber loss (`R_LOSS_SCALE = 4.0`) | Zero $V$-dim softmax, `< 2 us` CPU decode |
| 5 | `src/train/` | Exact layer reversal ($L \to 1$) + full-sequence linear reverse scan ($T \to 1$) + factored adaptive optimizer + `.axon` v4 bundles | $O(m + n)$ optimizer state per 2D matrix |

---

## 1. Phase 1: Hybrid Proximity Tokenization (`src/tokenizer/`)

### 1.1 Zero-Dictionary Emergent Lexicon & Structural Spacing

`HybridTokenizer::with_defaults` starts with an empty `Lexicon::new()` without hardcoded word, symbol, or whitespace tables. Every word, punctuation mark, number, code identifier, and explicit whitespace character (`' '`, `'\n'`, `'\t'`) emerges dynamically from input text.

Single-space separation is tracked structurally outside `SenseCoord` via `leading_space: bool`:

- `"water"` and `" water"` map to the exact same `SenseCoord` (same `category`, `subcategory`, `bitmask`, and `coord`).
- Vocabulary duplication is zero while sequence length $T$ is preserved without inserting extra space tokens for normal single spaces.

### 1.2 Compact 16-Byte Token Representation (`SenseCoord`)

Each resolved sense is a 16-byte stack value (`#[repr(C)]` layout verified at `16 bytes`):

$$e_t = (c_t,\; s_t,\; r_t,\; b_t) \in \mathbb{N} \times \mathbb{N} \times [0, 1) \times \{0, 1\}^{64}$$

- `category: u16` ($c_t$): Emergent macro category index.
- `subcategory: u16` ($s_t$): Emergent subcategory index.
- `coord: f32` ($r_t$): Fine continuous intra-subcategory coordinate in $[0.0, 1.0)$.
- `bitmask: u64` ($b_t$): Balanced 32-of-64 structural bitmask computed from character n-gram votes (`emergent_term_mask`), plus an integer digit-class vote when all characters are ASCII digits.

### 1.3 Hybrid Proximity Metric

For scale separation hyperparameter $\lambda \in (0, 1)$ (default $\lambda = 0.75$):

$$\text{Prox}(e_a, e_b) = \begin{cases} \lambda + (1 - \lambda)\bigl(1 - |r_a - r_b|\bigr) & \text{if } s_a = s_b \\[6pt] 0 & \text{if } (b_a \mathbin{\&} b_b) = 0 \\[6pt] \lambda \dfrac{\operatorname{popcnt}(b_a \mathbin{\&} b_b)}{\operatorname{popcnt}(b_a \mathbin{|} b_b)} & \text{otherwise} \end{cases}$$

This guarantees symmetry $\text{Prox}(e_a, e_b) = \text{Prox}(e_b, e_a)$, identity $\text{Prox}(e, e) = 1.0$, and strict hierarchy separation: same-subcategory terms lie in $[\lambda, 1.0]$, while distinct related subcategories lie in $(0.0, \lambda]$.

### 1.4 Edit-Distance Ordered `r` Coordinates & 64-Bit Subcategory Index

When a token enters an existing subcategory via morphological variation (`find_morphological_variation` with root length $\ge 4$) or emergent Jaccard join (`jaccard >= 0.60`), its fine coordinate $r$ is anchored to the closest existing entry $r_{\text{anchor}}$ in that subcategory using `proximity_shifted_coord`:

$$d = \text{DamerauLevenshtein}(\text{query}, \text{anchor})$$

$$\Delta(d) = \begin{cases} 0 & d = 0 \\ 0.060 + (h \bmod 30) \cdot 0.001 \in [0.060, 0.089] & d = 1 \\ 0.100 + (h \bmod 30) \cdot 0.001 \in [0.100, 0.129] & d = 2 \\ 0.140 + (h \bmod 35) \cdot 0.001 \in [0.140, 0.174] & d \ge 3 \end{cases}$$

$$r_{\text{new}} = \begin{cases} r_{\text{anchor}} + \Delta(d) & \text{if } r_{\text{anchor}} + \Delta(d) < 1 - \epsilon \\ \max(0,\, r_{\text{anchor}} - \Delta(d)) & \text{otherwise} \end{cases}$$

This prevents wrap-around across $1.0$ and guarantees strict monotonic ordering by edit distance ($d=1 < d=2 < d \ge 3$) while preserving $\text{Prox} > 0.95$ at $\lambda = 0.75$.

For fast lookup on large vocabularies:
- `Lexicon` maintains a 64-bit inverted index (`subcategory_bit_index: [Vec<u16>; 64]`). When $|S| > 256$, `find_closest_subcategory` scores only candidate subcategories sharing high bit overlap with the query mask.
- `resolve_cache` uses `dynamic_cache_entry_budget`, sizing automatically from host RAM while keeping at least `1024 MiB` free for the OS.

### 1.5 Causal 64-Bit Context Signature (`context_id: u64`)

`CausalContextTracker` computes a collision-resistant 64-bit causal SimHash (`context_id: u64`) from preceding tokens using `f64` bit votes $v \in \mathbb{R}^{64}$:

1. Mix token `bitmask` with its fine coordinate rotation:
   $$m_t = b_t \oplus \operatorname{rotl}\bigl(b_t,\, \lfloor 63 r_t \rfloor + 1\bigr)$$
2. Emit `context_id_0 = 0` at $t = 0$; for $t \ge 1$, bit $i$ of `context_id_t` is $1$ iff $v_i > 0$.
3. Update votes after emitting `context_id_t` (preserving strict causality):
   $$v_i \leftarrow 0.94\, v_i + 0.06\, (2 m_{t,i} - 1)$$

This yields $C(64, 32) \approx 1.8 \times 10^{18}$ balanced 64-bit states with zero 1D bucket collisions.

---

## 2. Phase 2: Analytical Tensor Synthesis & Dynamic Affine Modulation (`src/tensor/`)

Given model dimension $d = 64 + K_r$ (with $K_r \ge 1$):

1. **Pure Bitmask Unpack (`base[0..64]`):**
   $$u_{\text{bit}, i}(b_t) = 2 b_{t, i} - 1 \in \{-1, +1\}, \quad i \in \{0, \dots, 63\}$$
   These 64 channels remain 100% pure for the token's own semantic bitmask.

2. **Chebyshev Polynomial Basis (`base[64..d]`):**
   With $z_t = 2 r_t - 1 \in [-1, 1)$, evaluate $T_1(z_t), \dots, T_{K_r}(z_t)$ via the recurrence $T_0 = 1$, $T_1 = z_t$, $T_{k+1} = \operatorname{clamp}(2 z_t T_k - T_{k-1}, -1, 1)$.

3. **Causal `u64` Context Injection (`base[64..d]`):**
   When `context_id != 0`, each channel $j \in \{0, \dots, K_r - 1\}$ receives the corresponding bit of `context_id: u64` weighted by `context_weight` (default $0.20$):
   $$h_{t, 64+j} = \operatorname{clamp}\Bigl(T_{j+1}(z_t) + w_{\text{ctx}}\bigl(2\, \text{bit}(context\_id, j \bmod 64) - 1\bigr),\; -1,\; 1\Bigr)$$

4. **Dynamic Per-Category & Per-Subcategory Affine Modulation:**
   $$\mathbf{x}_t = \boldsymbol{\gamma}_{c_t} \odot \mathbf{h}_t + \boldsymbol{\beta}_{s_t}$$
   where $\boldsymbol{\gamma}_c$ initializes to $\mathbf{1}$ and $\boldsymbol{\beta}_s$ initializes to $\mathbf{0}$, growing dynamically whenever Phase 1 creates new categories or subcategories. `base_cache` scales dynamically with host RAM via `dynamic_cache_entry_budget`.

---

## 3. Phase 3: Reversible Sparse Categorical Layers (`src/layer/`)

Each layer $l \in \{1, \dots, L\}$ splits the $d$-dimensional state into two halves $(\mathbf{x}_{1,t}, \mathbf{x}_{2,t}) \in \mathbb{R}^{d/2} \times \mathbb{R}^{d/2}$ and maintains a static `LayerState`:

- **Precision:** Slot states, global summary, and `StepTrace` snapshots are quantized in **`i16`** (`Q_16`, `I16_SCALE = 32_767.0`) to prevent quantization freeze across long retention horizons while preserving `O(1)` compact memory.
- **Auto-scaled Capacity:** `ModelConfig::k_max` automatically scales up at model creation (`k_max.max(initial_categories)`) to accommodate emergent Phase 1 categories.

### 3.1 Scale-Invariant Cosine Top-4 Sparse Context Read

For each active slot $k$ with stored mask $b_k$ and energy $E_k$, baseline affinity is:

$$w_{\text{base}, k} = \text{Prox}_{\text{slot}}(b_t, b_k) \cdot E_k$$

When query vector $\mathbf{x}_{2,t}$ is available, a scale-invariant cosine similarity gates each candidate slot:

$$\cos(\mathbf{x}_{2,t}, \mathbf{m}_k) = \operatorname{clamp}\left(\frac{\langle \mathbf{x}_{2,t}, \mathbf{m}_k \rangle}{\|\mathbf{x}_{2,t}\|_2 \|\mathbf{m}_k\|_2 + 10^{-6}},\; -1,\; 1\right)$$

$$g_k = 0.5 + 0.5 \cos(\mathbf{x}_{2,t}, \mathbf{m}_k), \qquad w_k = w_{\text{base}, k} \cdot g_k^2$$

Only the **top-4** (`MAX_READ_SLOTS = 4`) highest-weight slots are retained and normalized:

$$\mathbf{c}_t = \operatorname{clamp}\left(\frac{\sum_{k \in \text{Top4}} w_k \mathbf{m}_k}{1 + \sum_{k \in \text{Top4}} w_k},\; -1,\; 1\right)$$

### 3.2 Reversible Low-Rank Softsign Coupling

With low-rank factors $\mathbf{U}_1, \mathbf{V}_1, \mathbf{U}_2, \mathbf{V}_2 \in \mathbb{R}^{(d/2) \times r_{\text{rank}}}$ and $\phi(u) = \frac{u}{1 + |u|}$ (`softsign`):

$$\mathbf{y}_{1,t} = \mathbf{x}_{1,t} + F(\mathbf{x}_{2,t}, \mathbf{c}_t), \qquad \mathbf{y}_{2,t} = \mathbf{x}_{2,t} + G(\mathbf{y}_{1,t})$$

Because $F$ and $G$ form an exact algebraic bijection, inputs $(\mathbf{x}_{1,t}, \mathbf{x}_{2,t})$ are reconstructed during Phase 5 backward with zero saved layer activations.

---

## 4. Phase 4: 66-D Cross Output Head, Hybrid Loss & Fast Decode (`src/head/`)

### 4.1 Two-Block Residual Nonlinear `CrossHead`

From final layer output $\mathbf{y}_t \in \mathbb{R}^d$, `CrossHead` applies two residual `softsign` mixing blocks before projecting to 66 outputs:

$$\mathbf{h}_1 = \mathbf{y}_t + \phi(\mathbf{W}_{\text{mix}} \mathbf{y}_t + \mathbf{b}_{\text{mix}})$$
$$\mathbf{h}_2 = \mathbf{h}_1 + \phi(\mathbf{W}_{\text{mix2}} \mathbf{h}_1 + \mathbf{b}_{\text{mix2}})$$

$$\mathbf{p}_{\text{bit}} = \mathbf{W}_{\text{bit}} \mathbf{h}_2 + \mathbf{d}_{\text{bit}} \in \mathbb{R}^{64}, \qquad p_r = \mathbf{w}_r^\top \mathbf{h}_2 + d_r \in \mathbb{R}, \qquad p_{\text{space}} = \mathbf{w}_{\text{space}}^\top \mathbf{h}_2 + d_{\text{space}} \in \mathbb{R}$$

### 4.2 Exponential-Free 66-D Hybrid Loss

Given target `SenseCoord` $(b^*, r^*)$ and `leading_space` $s^* \in \{-1, +1\}$:

1. **Bitmask Squared Hinge (`64-D`):**
   $$\mathcal{L}_{\text{bit}} = \frac{\lambda}{64} \sum_{i=0}^{63} \max\bigl(0,\; 1 - (2 b^*_i - 1) p_{\text{bit}, i}\bigr)^2$$

2. **Fine Coordinate Huber Loss (`1-D`, scaled by `R_LOSS_SCALE = 4.0`):**
   $$\mathcal{L}_r = 4.0 (1 - \lambda) \cdot \text{Huber}_\delta(p_r - r^*)$$
   At default $\lambda = 0.75$, effective $r$-weight is $4.0 \times 0.25 = 1.00$, keeping fine-coordinate gradients strong for close morphological inflections.

3. **Structural Leading-Space Squared Hinge (`1-D`, `SPACE_LOSS_WEIGHT = 0.15`):**
   $$\mathcal{L}_{\text{space}} = 0.15 \cdot \max\bigl(0,\; 1 - s^* p_{\text{space}}\bigr)^2$$

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{bit}} + \mathcal{L}_r + \mathcal{L}_{\text{space}}$$

### 4.3 Fast Decoding

`decode_prediction` scores candidate subcategories via bipolar margin matching over clamped $\mathbf{p}_{\text{bit}}$ (`bipolar_margin_score`), runs binary search on `r_pred` inside the top candidate `decode_table` entries, and resolves `leading_space = p_space >= 0.0`.

---

## 5. Phase 5: Reversible Backward, Factored Optimizer & Checkpoints (`src/train/`)

- **Exact Layer Reversal & Full-Sequence Linear Scan:** Backward reverses layers $L \to 1$ and propagates state gradients across the entire sequence $T \to 1$ without temporal truncation.
- **Active-Only Sparse Modulation Gradients:** Only categories and subcategories active in the batch are updated.
- **Factored Adaptive Optimizer (`FactoredOptimizer`):** Tracks row and column second-moment statistics ($O(m + n)$ memory) for 2D parameter matrices (`w_bit`, `w_mix`, `w_mix2`, low-rank `U`/`V`), and vector RMS state for 1D biases and active $\boldsymbol{\gamma}_c, \boldsymbol{\beta}_s$ rows.
- **Checkpoints (`.axon` v4):** `CHECKPOINT_VERSION = 4` serializes the full model including `w_mix2`/`b_mix2` while maintaining backward-compatible loading for `v1`, `v2`, and `v3`.
