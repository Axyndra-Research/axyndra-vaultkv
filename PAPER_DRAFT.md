# Axyndra VaultKV: Fast $O(1)$-State Bounded KV Compression, Frozen-Base Gated-DeltaNet Memory Bridges, and Multi-Cycle Zero-Re-Prefill `/compact`

**Technical Report (Reproducible Local Suite `E001` through `VAULTKV-E004`)**  
**Date:** December 28, 2026  
**Hardware:** Single NVIDIA GeForce RTX 4090 (`24 GiB`, BF16 / FP32 state)  
**Frozen Base Models:** `Qwen/Qwen3-4B` (36-layer GQA) and `google/gemma-4-E2B-it` (35-layer hybrid `512`-sliding + `20`-layer KV-shared global MQA)  
*(Historical provenance note: Exploratory runs `E001–E003C` used the internal working codename `KVFold`; the system was renamed to **Axyndra VaultKV** prior to `VAULTKV-E004`. All historical raw JSONs and checkpoints retain their original filenames.)*

---

## Abstract

Long-context Transformer inference faces three coupled bottlenecks: linearly growing KV-cache VRAM, quadratic prefill / bandwidth-bound decode slowdowns, and catastrophic recall loss during session compaction (e.g., `/compact` in coding and research agents), where standard eviction heuristics (`StreamingLLM`, `H2O`, `SnapKV`) collapse to **`0%`** recall once prompt history is discarded and positional indices reset. We introduce **Axyndra VaultKV**, a frozen-base KV-cache compression, fast cuDNN Split-KV attention, and compaction framework that preserves **literal `0.000000` bit-for-bit short-context parity** (`seq_len <= budget`) across prefill and autoregressive decode while capping KV memory at a constant token budget (`93.5%–99.0%` KV-cache reduction).

VaultKV rests on four coupled contributions validated across `E001` through `VAULTKV-E004`:
1. **Zero-Training Online Pre-RoPE Key Ridge Leverage (`VaultKV-RLS`):** First-order value-error heuristics (Delta-Rule residual norm) score `0/30` (`0%`) under hard `/compact` because attention addresses memory by Pre-RoPE keys, not values. Replacing value error with **second-order Pre-RoPE Key Ridge Leverage** $\ell_t = \phi(k_t)^\top (\hat{C}_h + \lambda I)^{-1}\phi(k_t)$ using an $O(1)$ exponentially decayed covariance matrix (`9.0 MiB` on `Qwen3-4B`; `3.0 MiB` across all 15 owned layers on `Gemma-4-E2B-it` with scale-invariant $\lambda = 2.5 / d$), robust chunk-wise median/MAD normalization, cross-layer consensus, and two-stage `avg9 → dilate7` span protection achieves **`29/30` (`96.7%`)** hard `12K→512` `/compact` recall on `Qwen3-4B` and **`11/15` (`73.3%` — `100%` of the `full_kv` oracle ceiling!)** on `google/gemma-4-E2B-it` with **zero training** and **zero history re-prefill**.
2. **Pre-RoPE Zero-Re-Prefill Multi-Cycle `/compact`:** Retaining Pre-RoPE keys and re-stamping kept exception spans to contiguous positions `[sys_len .. sys_len + K)` with RoPE reset to `0` executes in **`10–73 ms`** without re-prefilling history, achieving **`30/30` (`100%`)** on `12K→512`, **`15/15` (`100%`)** on `32K→512` (`98.4%` compression), **`30/30` (`100%`)** across **4 consecutive `16K` compactions (`64K` cumulative tokens, `99.2%` compression)** with zero PPL rot (`16.38 → 15.78`), and **`100%` Turn-1 survival across 8 consecutive compactions (`128,000` cumulative tokens, `99.6%` compression)**.
3. **Compact Frozen-Base Bridges (`16.7 MB` BF16) with 100% Pure-KL Self-Distillation (`ce_weight = 0.0`):** Combining a `1.05 MB` `PrefillSalienceBridge` ($S_\theta$) and a `15.65 MB` differentiable chunkwise WY `DeltaNetBridge` ($M_\theta$, `fwd = 2.98e-7`, strictly gated off when zero tokens are evicted) yields `#1` confound-free `WT2_16K` PPL (`11.244` at `chunk=2048` / `11.275` at `chunk=512`), `#1` unseen OOD `Riemann-8K` Lean-4 Math `16K` PPL (`7.842`, beating even 100%-local `StreamingLLM 7.873`), and `#1` unseen `HotpotQA-Long 12K` (`8/25 = 32%` with $S_\theta\text{ v3}$, `7/25 = 28%` with `RLS + M_θ`).
4. **Faster Than Native `full_kv` & Flat Scaling to `128K` (`VAULTKV-E004`):** Exact cuDNN native-GQA Split-KV attention (`_scaled_dot_product_cudnn_attention` + online softmax LSE merge, zero `repeat_kv`, zero `attn_mask`) + cached `k_rope` + `chunk=2048` makes EVERY VaultKV mode strictly faster than native HF `full_kv` by `40K` (up to **`1.97×` prefill** and **`2.79×` decode**!) and scales smoothly at a dead-flat **`~8,500 tok/s` prefill, `~12.2 tok/s` decode, and `~10.0 GiB` peak VRAM through `131,072` tokens (`0.78%` KV)** — long after native `full_kv` **OOMs at `64K`** on a `24 GiB` RTX 4090.

---

## 1. Problem Formulation & Hard Scientific Constraints

Given a frozen pretrained causal Transformer $f_{\text{base}}$ with $L$ layers, $H_q$ query heads, $H_{\text{kv}}$ KV heads, and head dimension $d$, our goal is to maintain a bounded KV cache of at most $B$ tokens plus an $O(1)$ per-layer state (independent of sequence length $T$) satisfying four non-negotiable engineering and scientific constraints:

1. **Frozen Base Weights:** Zero modification to any base model parameter.
2. **Exact Short-Context Parity:** Whenever $T \le B$ (no eviction has occurred), prefill and autoregressive decode logits must match native Hugging Face SDPA to **literal `0.000000` max absolute difference**.
3. **Zero-Re-Prefill `/compact`:** At any point after ingesting $T \gg B$ tokens (e.g., `12K–32K`), the runtime must collapse the live KV state to `[sys_len + <=512]` contiguous positions starting at `0` in $O(B)$ time without re-reading raw token history.
4. **Strict Train/Eval Isolation & Confound Transparency:** All bridge training uses strictly disjoint corpora (`wikitext2_train`, Python 3.12 stdlib `.py` files, `expanded_rlvr_pool_v1`, and 12-domain synthetic prose with zero eval vocabulary). Held-out evaluations (`wikitext2_test`, `hotpotqa_val50`, `Riemann-8K-SFT` Lean-4 proofs, NIAH & `/compact` templates) remain 100% untouched. Every negative result and confound (including `E003A`'s `0.15 * CE` WikiText domain adaptation) is explicitly audited and reported.

---

## 2. Method

### 2.1 Why First-Order Value Error Fails (`KVFOLD-E001` Refutation)
A natural intuition for combining Delta-Rule fast-weight memory with KV eviction is to keep tokens whose value reconstruction residual $\|v_t - M_{t-1}\phi(k_t)\|$ is large. Our Stage-1 diagnostic (`KVFOLD-E001`) proved mathematically and empirically why this fails (`0/30` on `/compact`, `0/15` on `16K` NIAH):
- Single-step post-write residual is algebraically $(1 - \beta_t)$ times pre-write residual, carrying no extra write-surprise signal.
- Relative normalization $\|e_t\| / \|v_t\|$ systematically promotes low-norm filler tokens (performing worse than uniform random eviction).
- Most fundamentally, Transformer attention retrieves distant tokens by **Pre-RoPE key geometry** ($q_i^\top R_{\Delta} k_j$), not value magnitude.

### 2.2 Zero-Training Online Pre-RoPE Key Ridge Leverage (`KVFold-RLS`)
For each owned KV layer $\ell$ and chunk of Pre-RoPE keys $K_\ell \in \mathbb{R}^{H_{\text{kv}} \times C \times d}$ (unit L2-normalized $\tilde{k} = \phi_{\ell_2}(k)$), KVFold maintains an $O(1)$ exponentially decayed empirical key covariance $\mathbf{C}_\ell \in \mathbb{R}^{H_{\text{kv}} \times d \times d}$ and effective count $n_{\text{eff},\ell}$:

$$\hat{\mathbf{C}}_\ell = \frac{\mathbf{C}_\ell}{n_{\text{eff},\ell}}, \qquad \ell_{\ell,t} = \max_{h \in [H_{\text{kv}}]} \tilde{k}_{\ell,h,t}^\top \left(\hat{\mathbf{C}}_{\ell,h} + \lambda_\ell I_d\right)^{-1} \tilde{k}_{\ell,h,t}, \qquad \lambda_\ell = \frac{2.5}{d_\ell}$$

- **Scale-invariant ridge $\lambda_\ell = 2.5 / d_\ell$:** Because $\|\tilde{k}\|_2^2 = 1$, $\mathrm{tr}(\hat{\mathbf{C}}_{\ell,h}) = 1$ and the mean eigenvalue scales as $1/d_\ell$. Setting $\lambda_\ell = 2.5/d_\ell$ yields $\lambda \approx 0.0195$ at $d=128$ (`Qwen3-4B`), $0.0098$ at $d=256$ (`Gemma-4` sliding), and $0.0049$ at $d=512$ (`Gemma-4` global) with zero per-architecture tuning.
- **Chunk-local robust Median/MAD Z-scoring:** Normalizing $\ell_{\ell,t}$ inside each chunk $C=512$ via $z_{\ell,t} = \mathrm{clip}((\ell_{\ell,t} - \mathrm{med}) / (1.4826\,\mathrm{MAD}), -3, 10)$ completely eliminates the cold-start warm-up spike over tokens `0..1000`.
- **Cross-layer consensus & `avg9 → dilate7` span protection:** Averaging $z_{\ell,t}$ across all owned layers yields a single shared token importance stream $s_t$. Applying 1D average pooling (`k=9`) followed by morphological max dilation (`k=7`) suppresses isolated 1-token punctuation spikes while protecting trailing digits/identifiers adjacent to a semantic key shift.
- **Constant State Cost:** `36 × 8 × 128² × 2 B = 9.00 MiB` (BF16) on `Qwen3-4B`; `(12 × 256² + 3 × 512²) × 2 B = 3.00 MiB` (BF16) across all 15 owned layers of `google/gemma-4-E2B-it`.

### 2.3 Pre-RoPE Cache Layout & Instant Zero-Re-Prefill `/compact`
KVFold caches **Pre-RoPE** keys $k^{\text{pre}}_j$, values $v_j$, and original positions $p_j$, applying RoPE on-the-fly for non-contiguous kept positions. During streaming eviction, the budget $B$ is partitioned into $N_{\text{sink}}=4$ attention sinks, a rolling local window $W = B/2$, and $B - N_{\text{sink}} - W$ exception slots chosen by top-$k$ `avg9→dilate7` consensus score.

When `/compact(sys_len, max_exceptions=512)` is invoked after arbitrary context $T$:
1. The preserved system prompt KV (`[0..sys_len)`) is restored without re-prefill.
2. Top-$K$ history exception tokens ($K \le 512$) are sorted chronologically and concatenated immediately after `sys_len`.
3. Logical positions are **re-stamped** to `[0, 1, ..., sys_len + K - 1]` (RoPE reset to `0`).
4. Any dropped tokens are folded into the $O(1)$ DeltaNet state $M_\ell$ (with gentle decay `0.85`).
5. On hybrid sliding-window + KV-shared models (`Gemma-4-E2B`), sliding layers reset cleanly to `[0..sys_len)` while the 3 global owned layers (`L4, L9, L14`) carry the compacted Pre-RoPE cache that automatically propagates into all 20 KV-shared layers (`L15..L34`).

### 2.4 Compact Frozen-Base Bridges (`16.7 MB` BF16 Total)
1. **`PrefillSalienceBridge` ($S_\theta$, `552,578` params = `1.05 MB` BF16):** Runs once per prefill chunk on the frozen base model's final-layer hidden states $h_{\text{last}} \in \mathbb{R}^{C \times d_{\text{model}}}$ and multi-layer RLS matrix $Z \in \mathbb{R}^{C \times L_{\text{owned}}}$ via lightweight projections, grouped 1D depthwise conv (`k=5`), and a residual RLS skip:
   $$s^{\text{sal}}_t = f_\theta(h_{\text{last}}, Z)_t + \alpha_{\text{skip}} \bar{z}_t$$
   Trained in `~63s` on `180` strictly disjoint 4K full-KV hindsight retrieval-head attention targets across prose LM, Python stdlib code LM, RLVR math/logic LM, multi-paragraph QA, and single-fact prose QA.
2. **`DeltaNetBridge` ($M_\theta$, `8,205,120` params = `15.65 MB` BF16 across 36 layers):** Whenever tokens are evicted, a per-layer low-rank (`r=16`) residual adapter maps Pre-RoPE keys, values, and input-dependent decay/write gates $(\gamma_t, \beta_t)$ into an exact differentiable chunkwise **WY Gated-DeltaNet** update (`block=256`, verified `fwd = 2.98e-7`, `bwd = 3.81e-6` vs. scalar recurrence):
   $$M_{t+1} = \gamma_t M_t \left(I - \beta_t \hat{k}_t \hat{k}_t^\top\right) + \beta_t \hat{v}_t \hat{k}_t^\top$$
   Readout uses the **Softmax-mixing law** strictly conditioned on `evicted_count > 0` (guaranteeing exact `0.0` short-context parity):
   $$o_{\text{final},t} = (1 - g_t)\, o_{\text{kept},t} + g_t\, \mathrm{RMSMatch}(M \hat{q}_t, o_{\text{kept},t})$$
   Stage-2B (`E002B`) trains $M_\theta$ via pure layer-local attention residual MSE (`29.7%` mean residual variance recovered across all 36 layers; up to `66.8%` at `L6`). Stage-3C (`E003C`) polishes all 36 layers jointly via 1-chunk-BPTT checkpointed **100% pure top-64 teacher KL (`ce_weight = 0.0`, zero ground-truth labels!)** on multi-domain prose + Python stdlib + RLVR math/logic streams (`10.29 GiB` peak VRAM).

---

## 3. Experimental Results (`KVFOLD-E001` through `KVFOLD-E003C`)

### 3.1 Master Held-Out Comparison on Frozen `Qwen/Qwen3-4B` (`16K` Budgeted & `12K` HotpotQA / `/compact`)

All runs share identical held-out instances (`EVAL_SEED = 20261227`), non-thinking Qwen3 chat template, and exact `0.000000` short-context parity (`<=512` prefill + 16 decode).

| Method | Train / State | Parity | `5%` (`b=819`) WT2 PPL | `5%` Brk / Seam | `10%` (`b=1638`) WT2 PPL | `10%` Brk / Seam | Unseen `HotpotQA-12K` (`10%`, `n=25`) | `12K→512` `/compact` (`n=30`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `full_kv` (oracle) | — / `11.30 GiB` | `0.0` | `10.280` | `15/15` / `15/15` | `10.280` | `15/15` / `15/15` | `14/25` (`56%`) | `30/30` (`100%`) |
| `oracle_restamp_512` | ceiling | `0.0` | — | — | — | — | — | `30/30` (`100%`) |
| `streaming_llm` | 0 train | `0.0` | `12.385` | `0/15` / `0/15` | `11.430` | `0/15` / `0/15` | `4/25` (`16%`) | `0/30` (`0%`) |
| `h2o` | 0 train | `0.0` | `11.593` | `0/15` / `0/15` | `11.412` | `0/15` / `0/15` | `5/25` (`20%`) | `0/30` (`0%`) |
| `snapkv` | 0 train | `0.0` | `11.723` | `0/15` / `0/15` | `11.614` | `0/15` / `0/15` | `5/25` (`20%`) | `7/30` (`23.3%`) |
| `kvfold_delta_rel` (v1) | 0 train (refuted) | `0.0` | `12.207` | `0/15` / `0/15` | — | — | — | `0/30` (`0%`) |
| **`kvfold_rls` (`E001`)** | **0 train / `9 MiB`** | **`0.0`** | `11.783` | **`14/15`** / `1/15` | `11.472` | **`15/15`** / `4/15` | `6/25` (`24%`) | **`29/30` (`96.7%`)** |
| `kvfold_rls + M_θ` (`E002B`, 0 CE) | `15.7 MB` (MSE) | `0.0` | `11.711` | `13/15` / `1/15` | `11.343` | `15/15` / `3/15` | `7/25` (`28%`) | — |
| `S_θ v3` alone (`E003C`) | `1.05 MB` | `0.0` | `12.097` | **`15/15`** / **`15/15`** | `11.976` | **`15/15`** / **`15/15`** | **`8/25` (`32%`)** | — |
| **`kvfold_rls + M_θ_purekl` (`E003C`, 0 CE)** | **`15.7 MB` (Pure KL)** | **`0.0`** | `11.721` | `13/15` / `1/15` | **`11.275`** | **`15/15`** / `3/15` | `7/25` (`28%`) | — |
| **`unified S_θ v3 + M_θ_purekl` (`E003C`, 0 CE)** | **`16.7 MB` (Pure KL)** | **`0.0`** | **`11.737`** | **`15/15`** / **`15/15`** | `11.689` | **`15/15`** / **`15/15`** | `6/25` (`24%`) | **`30/30` (`100%`)** |
| *`unified S_θ v2 + M_θ_e2e` (`E003A`, `0.15*CE`)* | *`16.7 MB` (flagged)* | *`0.0`* | *`10.460`*`*` | *`15/15` / `15/15`* | *`10.382`*`*` | *`15/15` / `15/15`* | *`6/25` (`24%`)* | *`30/30` (`100%`)* |

`*` Flagged in `E003A` and explicitly decomposed in Section 3.2.

---

### 3.2 Confound Audit (`E003B` & `E003C`): Cross-Doc $M_h$ Swap & Pure OOD Lean-4 Math

When `E003A` (`KL + 0.15 * CE`) achieved `WT2_16K = 10.118 < full_kv (10.280)`, we immediately audited whether the gain came from causal $O(1)$ memory or WikiText-2 CE domain adaptation by (1) swapping $M_h$ across disjoint documents (`same_doc` vs. `wrong_doc` vs. `zero_M`), and (2) measuring pure out-of-domain `16K` continuation PPL on completely unseen **`Riemann-8K-SFT` Lean-4 formal theorem proving** (0% train overlap).

#### A. Cross-Doc $M_h$ Swap on `WT2_16K`
| Bridge Checkpoint | Loss | Budget | `same_doc` | `wrong_doc` | `zero_M` | Causal Gain (`wrong − same`) | WT2 Domain Confound? |
|---|---|---:|---:|---:|---:|---:|---|
| `E003A M_θ_e2e` | `KL + 0.15 CE` | `819` (`5%`) | `10.453` | `10.524` | `11.606` | `+0.071` | **Yes (`~1.25` PPL)** |
| `E003A M_θ_e2e` | `KL + 0.15 CE` | `1638` (`10%`) | `10.118` | `10.268` | `11.301` | `+0.150` | **Yes (`~1.20` PPL)** |
| `E002B M_θ` | Layer MSE (`0 CE`) | `819` (`5%`) | `11.733` | `11.903` | `12.341` | **`+0.170`** | **None (`0 CE`)** |
| `E002B M_θ` | Layer MSE (`0 CE`) | `1638` (`10%`) | `11.334` | `11.695` | `12.045` | **`+0.361`** | **None (`0 CE`)** |
| **`E003C M_θ_purekl`** | **Pure Top-64 KL (`0 CE`)** | **`819` (`5%`)** | **`11.721`** | **`11.824`** | **`11.893`** | **`+0.103`** | **None (`0 CE`)** |
| **`E003C M_θ_purekl`** | **Pure Top-64 KL (`0 CE`)** | **`1638` (`10%`)** | **`11.275`** | **`11.375`** | **`11.431`** | **`+0.100`** | **None (`0 CE`, #1 overall!)** |

#### B. Pure Out-of-Domain `16K` PPL on Unseen `Riemann-8K` Lean-4 Math (`full_kv = 5.971`)
| Method | `5%` (`b=819`) PPL | `10%` (`b=1638`) PPL |
|---|---:|---:|
| `snapkv` | `11.016` | — |
| `h2o` | `10.455` | `8.332` |
| `kvfold_rls` (0 train) | `10.028` | `8.183` |
| `streaming_llm` (100% local window) | `9.293` | `7.873` |
| `rls + E002B M_θ` (0 CE MSE) | `9.959` | `8.020` |
| `rls + E003A M_θ_e2e` | `9.770` | `7.941` |
| `unified S_θ v2 + E003A` (prose-only $S_\theta$) | `10.629` *(OOD reg.)* | `8.637` *(OOD reg.)* |
| `S_θ v3` alone (`E003C`, multi-domain) | `10.018` *(beats RLS!)* | `8.468` |
| **`unified S_θ v3 + M_θ_purekl` (`E003C`)** | **`10.351`** *(beats H2O/SnapKV)* | **`7.981`** *(−0.656 vs E003A; beats H2O & RLS!)* |
| **`rls + M_θ_purekl` (`E003C`, 0 CE)** | **`9.695`** *(−0.333 vs RLS, −0.760 vs H2O)* | **`7.842`** **(#1 overall — beats even StreamingLLM!)** |

---

### 3.3 `32K` & `40K` Scaling (`1,024`-Token Cap) + Extreme `32K → 512` (`98.4%` Compression) `/compact`

| Context & Budget | Mode | Bracketed NIAH | Seamless Prose NIAH | Peak VRAM | Latency / Prompt |
|---|---|---:|---:|---:|---:|
| **`32,768` tok (`3.1%` KV)** | `full_kv` (custom masked) | `5/5` | `5/5` | `15.13 GiB` | `365.70s` |
| | `streaming_1024` / `h2o_1024` | `0/5` / `0/5` | `0/5` / `0/5` | `13.18` / `9.27 GiB` | `5.09s` / `7.21s` |
| | `kvfold_rls_1024` (0 train) | `3/5` | `0/5` | `9.15 GiB` | `8.30s` |
| | **`unified_1024` (`E003A`)** | **`5/5` (100%)** | **`5/5` (100%)** | **`9.44 GiB` (−5.69 GiB)** | **`13.89s`** |
| **`40,000` tok (`2.56%` KV)** | `full_kv_native` (HF `DynamicCache`) | `5/5` | `5/5` | `15.57 GiB` | `11.24s` |
| | `streaming_1024` / `h2o_1024` | `0/5` / `0/5` | `0/5` / `0/5` | `8.11` / `8.25 GiB` | `5.93s` / `8.50s` |
| | `kvfold_rls_1024` (0 train) | `1/5` | `0/5` | `8.12 GiB` | `10.28s` |
| | **`unified_1024` (`E003A` / `E003C`)** | **`5/5` / `5/5`** | **`5/5` / `5/5`** | **`8.41` / `10.57 GiB`** | **`16.89s` / `17.09s`** |
| **`32K → 512` `/compact` (`98.4%` comp., `n=15`)** | `h2o_restamp_512` | **`0/15` (`0.0%`)** | — | — | — |
| | `kvfold_rls_512` (0 train) | **`9/15` (`60.0%`)** | — | — | — |
| | **`unified_512` (`E003A` / `E003C`)** | **`15/15` (`100.0%`)** | — | — | — |

---

### 3.4 Cross-Architecture Zero-Training Transfer on `google/gemma-4-E2B-it` (`KVFOLD-E003B` Test C)

To rule out single-architecture overfitting, we applied zero-training `KVFold-RLS` + Pre-RoPE `/compact` to `google/gemma-4-E2B-it` — a radically different architecture featuring 35 layers, `512`-token sliding windows, **20 KV-shared layers (`L15..L34`)**, only 3 non-shared global layers (`L4, L9, L14`), MQA (`Hkv = 1`), `global_head_dim = 512`, `25%` partial proportional RoPE, and value RMSNorm.

| Method (`Gemma-4-E2B-it`, 0 training) | Short-Ctx Parity | `12K → 512` Hard `/compact` (`n=15`) | `16K` Bracketed NIAH @ `5%` (`b=819`, `n=10`) |
|---|---:|---:|---:|
| `full_kv` (native upper bound) | `0.0` | `11/15` (`73.3%`) | `10/10` (`100.0%`) |
| `streaming_llm` | `0.0` | `0/15` (`0.0%`) | `0/10` (`0.0%`) |
| `h2o` | `0.0` | `0/15` (`0.0%`) | `0/10` (`0.0%`) |
| `snapkv` | `0.0` | `0/15` (`0.0%`) | `0/10` (`0.0%`) |
| *Ablation: 3-global-head-only (`1.5 MiB`, unscaled `λ=0.02`)* | — | *`1/15` (`6.7%`)* | *`6/10` (`60.0%`)* |
| **`kvfold_rls` (15-owned consensus, `λ=2.5/d`, `3.0 MiB`)** | **`0.0`** | **`11/15` (`73.3%` — 100% of oracle!)** | **`8/10` (`80.0%`)** |

### 3.5 Speed Breakthrough (`cuDNN GQA Split-KV`), `16K → 128K` Scale Ladder & Multi-Cycle Over-Time `/compact` (`VAULTKV-E004`)

Upgrading `VaultKVSession` with exact cuDNN native-GQA Split-KV attention (`_scaled_dot_product_cudnn_attention` + online softmax LSE merge, zero `repeat_kv`, zero `attn_mask` — `0.94 ms` vs `17.87 ms` for `full_kv` at `40K`), cached `k_rope` (zero redundant past-KV RoPE), chunk-size-invariant `OnlineKeyRLS` (`chunk=2048`), and BF16 Tensor-Core bridge projections preserves literal `0.0` short-context parity and slightly *improves* `WT2_16K` PPL (`rls+M_θ`: `11.275 → 11.244`; `unified`: `11.689 → 11.680`).

#### A. Head-to-Head Speed & Scale Ladder (`16K → 128K`, constant `b = 1,024` tokens, RTX 4090 `24 GiB`)
| Context (`%` KV) | `full_kv_native` | `vaultkv_rls` (0 train) | `vaultkv_salience` (`1.05 MB`) | `vaultkv_unified` (`16.7 MB`) |
|---|---|---|---|---|
| **`16K`** (`6.25%`) | `2.53s` (`6.5K/s`) \| `9.3 d/s` \| `12.4G` | `2.19s` (`7.5K/s`) \| `12.5 d/s` \| `9.8G` (`3/3` / `0/3`) | **`2.20s` (`1.15×`) \| `12.3 d/s` (`1.32×`) \| `9.8G`** (`3/3` / `3/3`) | `3.68s` \| `7.1 d/s` \| `10.4G` (`3/3` / `3/3`) |
| **`32K`** (`3.12%`) | `7.03s` (`4.7K/s`) \| `5.2 d/s` \| `15.8G` | `4.08s` (`1.72×`) \| `12.5 d/s` (`2.40×`) \| `10.4G` (`2/3` / `0/3`) | **`4.04s` (`1.74×`) \| `12.5 d/s` (`2.40×`) \| `10.4G`** (`3/3` / `3/3`) | `7.16s` \| **`7.3 d/s` (`1.40×`)** \| `11.0G` (`3/3` / `3/3`) |
| **`40K`** (`2.56%`) | `9.82s` (`4.1K/s`) \| `4.3 d/s` \| `16.9G` | **`5.54s` (`1.77×`) \| `12.0 d/s` (`2.79×`) \| `10.4G`** | **`4.99s` (`1.97×`) \| `10.9 d/s` (`2.53×`) \| `10.4G`** | **`8.80s` (`1.12×`) \| `7.1 d/s` (`1.65×`) \| `11.0G`** |
| **`64K`** (`1.56%`) | **OOM** *(24.1 GiB spill)* | `7.85s` (`8.3K/s`) \| `12.3 d/s` \| `9.4G` (`0/3` / `0/3`) | **`7.87s` (`8.3K/s`) \| `11.6 d/s` \| `9.4G`** (**`3/3` / `3/3`**) | **`14.38s` (`4.6K/s`) \| `6.7 d/s` \| `10.0G`** (**`3/3` / `3/3`**) |
| **`96K`** (`1.04%`) | **OOM** | `11.47s` (`8.6K/s`) \| `12.4 d/s` \| `10.0G` | **`11.51s` (`8.5K/s`) \| `12.8 d/s` \| `10.0G`** | `21.00s` (`4.7K/s`) \| `7.5 d/s` \| `10.6G` |
| **`128K`** (`0.78%`) | **OOM** | `15.14s` (`8.7K/s`) \| `12.5 d/s` \| `10.0G` (`0/3` / `0/3`) | **`15.28s` (`8.6K/s`) \| `12.2 d/s` \| `10.0G`** (`2/3` / `1/3`) | `28.18s` (`4.7K/s`) \| `7.6 d/s` \| `10.6G` (`1/3` / `1/3`) |

#### B. Multi-Cycle "Over Time" Repeated `/compact → 512` Endurance (`4×16K = 64K` & `8×16K = 128K`)
| Endurance Suite (RoPE reset to `0` every `16K`) | Mode | Cum. Recall | Final-Cycle Recall | Turn-1 Survival Across All Cycles | `/compact` Latency | Post-Compact PPL Trajectory |
|---|---|---:|---:|---|---:|---|
| **`4 × 16K = 64K` Brk** (`99.2%` comp.) | `h2o_restamp_512` | `0/30` (`0.0%`) | `0/12` (`0.0%`) | `0/3 → 0/3 → 0/3 → 0/3` | `13.7 ms` | `14.98 → 15.03` |
| | `vaultkv_rls_512` | `13/30` (`43.3%`) | `6/12` (`50.0%`) | `1/3 → 1/3 → 1/3 → 1/3` | `10.9 ms` | `14.54 → 15.09` |
| | `vaultkv_salience_512` | `29/30` (`96.7%`) | `11/12` (`91.7%`) | **`3/3 → 3/3 → 3/3 → 3/3`** | **`11.2 ms`** | `16.02 → 15.99` |
| | **`vaultkv_unified_512`** | **`30/30` (`100%`)** | **`12/12` (`100%`)** | **`3/3 → 3/3 → 3/3 → 3/3`** | `73.2 ms` | **`16.38 → 15.78` (no rot!)** |
| **`4 × 16K = 64K` Seam** | `vaultkv_unified_512` | **`25/30` (`83.3%`)** | **`8/12` (`66.7%`)** | **`3/3 → 3/3 → 3/3 → 3/3`** | `76.4 ms` | `16.54 → 15.88` |
| **`8 × 16K = 128K` Brk** (`99.6%` comp.) | `vaultkv_rls_512` | `22/72` (`30.6%`) | `4/16` (`25.0%`) | `1/2, 1/2, 0/2...` | `10.9 ms` | `15.44 → 15.23` |
| | `vaultkv_salience_512` | `48/72` (`66.7%`) | `8/16` (`50.0%`) | **`2/2` across ALL 8 cycles** | `11.4 ms` | `16.24 → 15.65` |
| | **`vaultkv_unified_512`** | **`54/72` (`75.0%`)** | **`9/16` (`56.2%`)** | **`2/2` across ALL 8 cycles** | `71.9 ms` | **`16.44 → 15.67` (no rot!)** |
| **`8 × 16K = 128K` Seam** | `vaultkv_unified_512` (`pen=0.0`, archival) | `28/72` (`38.9%`) | `3/16` (`18.8%`) | **`2/2` across ALL 8 cycles** *(T3–T8 locked out)* | `68.5 ms` | `16.24 → 16.02` |
| | `vaultkv_unified_512` (`pen=0.50`, sliding) | `25/72` (`34.7%`) | `2/16` (`12.5%`) | `2/2` T1–T4 → **`2/2` Turn 8** *(sliding window)* | `73.0 ms` | `16.24 → 15.49` |

### 3.6 Elastic VRAM-Aware Auto-Budget & Live `1,000,000`-Token Scaling on One `24 GB` GPU (`VAULTKV-E005`)

Pairing `VaultKVSession` with **Elastic VRAM-Aware Auto-Budget** (`budget(T) = clamp(ceil(0.02 * T), 1024, b_max(VRAM))`, `max_local_window = 1,024`) and **Automatic Rolling Pre-RoPE Re-Stamping** (whenever RoPE position approaches `0.85 × native_max_pos`, re-stamp retained Pre-RoPE keys contiguously in-place without dropping a single token) completely resolves `E004`'s fixed-`1,024` `128K` recall softening and scales frozen `Qwen/Qwen3-4B` (`native_max_pos = 40,960`) **`24.4×` beyond its native RoPE ceiling to `1,000,000` tokens** on a single `24 GB` RTX 4090 with **`0.0` short-context parity** and **`36/36 (100.0%)` exact NIAH recall**.

*(Honest Asymptotic Complexity Clarification: Internal RLS Gram `9–12 MiB` and DeltaNet $M_h$ `~18 MiB` states, as well as Fixed-Budget and `/compact` modes, are strictly $O(1)$ in context length $T$. Elastic Mode is piecewise $O(0.02 \cdot T)$ in the unsaturated regime `T <= b_max / 0.02` and transitions smoothly to a strict hardware-derived $O(1)$ ceiling at `b_max = 16,384` tokens.)*

| Context (`full_kv` Cache Alone) | Mode | Elastic `b` (`%` KV / Comp.) | Prefill (`tok/s`) | Decode (`tok/s`) | Peak Total VRAM | Auto Restamps | Bracketed NIAH | Seamless NIAH |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **`131,072`** (`18.00 GiB`) | `vaultkv_salience_elastic` | `2,623` (`2.00%` / `50×`) | `4,792` | `11.9` | `10.11 GiB` | `3` | **`3/3 (100%)`** | **`3/3 (100%)`** |
| **`131,072`** (`18.00 GiB`) | `vaultkv_unified_elastic` | `2,623` (`2.00%` / `50×`) | `4,546` | `6.7` | `11.50 GiB` | `3` | **`3/3 (100%)`** | **`3/3 (100%)`** |
| **`262,144`** (`36.00 GiB`) | `vaultkv_salience_elastic` | `5,245` (`2.00%` / `50×`) | `5,130` | `9.6` | `11.21 GiB` | `8` | **`3/3 (100%)`** | **`3/3 (100%)`** |
| **`262,144`** (`36.00 GiB`) | `vaultkv_unified_elastic` | `5,245` (`2.00%` / `50×`) | `2,517` | `2.2` | `13.46 GiB` | `8` | **`3/3 (100%)`** | **`3/3 (100%)`** |
| **`524,288`** (`72.00 GiB`) | `vaultkv_salience_elastic` | `10,488` (`2.00%` / `50×`) | `3,841` | `8.0` | `13.60 GiB` | `18` | **`3/3 (100%)`** | **`3/3 (100%)`** |
| **`1,000,000`** (**`137.33 GiB`**) | **`vaultkv_salience_elastic`** | **`16,384` (`1.64%` / `61×`)** | **`4,975`** | **`6.3`** | **`16.02 GiB`** | **`42`** | **`3/3 (100%)`** | **`3/3 (100%)`** |

### 3.7 Controlled Negative Result: Attention-Matching (AM) Ridge Value-Refitting During `/compact` (`VAULTKV-E006`)

To test whether offline Attention-Matching (AM) value-refitting improves online `/compact`, we implemented closed-form Ridge value-refitting (with optional NNLS $\beta$ bias compensation and per-head damping) inside `VaultKVSession.compact(..., am_refit=True)` and evaluated 6 AM variants against `plain_compact` (`am_refit=False`) under identical `0.0` short-context parity on `Qwen/Qwen3-4B`:
- **Direct `16K → 512` (`32×`) `/compact`:** `plain_compact` (`WT2 12.442 | Riemann-8K 13.095 | HotpotQA 6/25 (24%) | 14.7 ms`) outperformed **all 6 AM variants** (`WT2 12.80–13.93 | Riemann-8K 13.20–16.03 | HotpotQA 2–5/25 (8–20%) | 629–669 ms`).
- **Multi-Cycle `8 × 16K = 128K` `/compact → 512` Endurance:** Plain VaultKV maintained **zero PPL rot** (`unified_plain: 22/72, 69.4 ms, PPL 16.27 → 15.77`), whereas AM suffered **severe compounding representation rot** across cycles (`unified_am: 16/72 [−8.4 pp], 381 ms, PPL 17.27 → 21.88 [+6.11 PPL rot]`).
- **Decision:** Rejected AM value-refitting for default online `/compact` (`am_refit=False` retained); raw telemetry archived in `results/VAULTKV-E006-AM-COMPACT-4090.json`.

---

## 4. Honest Limitations & Open Engineering Frontiers

1. **PPL vs. Multi-Hop Exact-Match Trade-off on `HotpotQA-12K`:** With `S_θ v3` alone (`1.05 MB`), completely unseen `HotpotQA-12K` reaches **`8/25` (`32.0%`)** (#1 overall), while pairing `S_θ v3` with `M_θ_purekl` trades `-2` exact-match hits (`6/25 = 24%`) in exchange for `-0.360` PPL on `WT2_16K` (`12.097 → 11.737`), `-0.487` PPL on unseen Lean-4 math (`8.468 → 7.981`), and **`+8.3 pp` higher 8-cycle 128K `/compact` retention (`75.0%` vs `66.7%`)**.
2. **Capacity Ceiling of Fixed `512`–`1,024` Token Vaults at `128K` (`0.4%–0.78%` KV):** While speed (`~8.6K tok/s` prefill, `~12.2 tok/s` decode) and VRAM (`~10.0 GiB`) remain completely flat through `131,072` tokens, single-pass `128K` NIAH recall at `b=1,024` (`0.78%` KV) drops from `100%` at `64K` to `33%–67%`, and 8-cycle seamless `/compact` into `512` slots (`0.4%` of `128K`) exhibits a sharp primacy-vs-recency trade-off (`score_age_penalty = 0.0` preserves Turns 1–2 for all 8 cycles while locking out Turns 3–8; `0.50` smoothly shifts to a sliding window that ingests Turn 8 cleanly while aging out Turns 1–4). Scaling the vault cap modestly (`b = 2,048` / `compact = 1,024`, still `99.2%` compression at `128K`) or reserving per-turn compaction quotas is the direct next mitigation.
3. **Zero-Training `VaultKV-RLS` Scale Floor:** Zero-training `VaultKV-RLS` shines up to `32K` (`96.7%` `12K→512` `/compact`, `100%` oracle on Gemma-4-E2B, `60%` at `32K→512`), but degrades to `0/3` NIAH at `64K–128K`, confirming the necessity of the `1.05 MB` `PrefillSalienceBridge` for ultra-long contexts.
4. **Fused DeltaNet Kernel & `14B+` Scale:** While `vaultkv_unified` already beats native `full_kv` in both prefill (`1.12×`) and decode (`1.65×`) at `40K`, fusing the 36-layer WY Gated-DeltaNet loop into a custom Triton/CUDA kernel (and validating on `14B–32B` models) would close the remaining speed gap between `vaultkv_unified` (`4.6K tok/s`) and `vaultkv_salience` (`8.6K tok/s`).

---

## 5. Reproducibility Index
- **Standalone Serving Package:** `axyndra_vaultkv/` (`__init__.py`, `math_ops.py`, `bridges.py`, `session.py`) + CPU/GPU tests (`tests/test_vaultkv_core.py`, `tests/test_vaultkv_gpu_e2e.py`).
- **Experiment Ledger:** `EXPERIMENT_LEDGER.md` (preregistered entries & full raw telemetry for `E001–E003C` and `VAULTKV-E004`).
- **Recommended Production Checkpoints (`Qwen/Qwen3-4B`, confound-free `ce_weight=0.0`):**
  - `checkpoints/kvfold_e003c_salience_v3.pt` (`1.05 MB` BF16)
  - `checkpoints/kvfold_e003c_deltanet_purekl.pt` (`15.65 MB` BF16)
- **Raw Result JSONs:** `results/KVFOLD-E001-STAGE1-DIAG-4090.json`, `results/KVFOLD-E002A-SALIENCE-BRIDGE-4090.json`, `results/KVFOLD-E002B-DELTANET-BRIDGE-4090.json`, `results/KVFOLD-E003A-UNIFIED-E2E-4090.json`, `results/KVFOLD-E003B-AUDIT-SCALE-TRANSFER-4090.json`, `results/KVFOLD-E003C-PUREKL-MULTIDOMAIN-4090.json`, `results/VAULTKV-E004-SPEED-SCALE-OVERTIME-4090.json`, `results/VAULTKV-E005-ELASTIC-1M-4090.json`.
