# Axyndra VaultKV

**Fast $O(1)$-State Bounded KV Compression, Frozen-Base Gated-DeltaNet Memory Bridges, and Instant Zero-Re-Prefill `/compact` for Off-the-Shelf Transformers.**

Axyndra VaultKV keeps the base LLM **100% frozen** and preserves **literal `0.000000` bit-for-bit short-context parity** whenever `seq_len <= budget`, while cutting KV-cache memory by **`93.5%–99.0%` (`15×–103×` smaller)** and running **strictly faster than native Hugging Face `full_kv` in both prefill and decode** via cuDNN native-GQA Split-KV attention + cached RoPE.

## Key Capabilities
1. **Live `1,000,000` (`1M`) Token Context on a Single `24 GB` RTX 4090 (`VAULTKV-E005`):**
   - With **Elastic VRAM-Aware Auto-Budget** (`budget(T) = clamp(ceil(0.02 * T), 1024, b_max(VRAM))`, piecewise $O(0.02 \cdot T)$ up to the hardware-derived $O(1)$ cap `b_max = 16,384`, while internal RLS Gram + DeltaNet $M_h$ states and Fixed-Budget/`/compact` modes remain strictly $O(1)$) + **Automatic Rolling Pre-RoPE Re-Stamping** (`auto_restamp_max_pos`), frozen `Qwen/Qwen3-4B` (`40K` native RoPE limit!) scales **`24.4×` past its native RoPE ceiling** to **`1,000,000` tokens** (`full_kv` cache alone = **`137.33 GiB`**) in just **`16.02 GiB` peak total VRAM** (`61×` / `98.36%` KV compression, `b = 16,384`, `42` automatic re-stamps, **`4,975 tok/s` prefill**, **`6.3 tok/s` decode**).
   - Achieves **`36 / 36 (100.0%)`** exact NIAH recall (both bracketed and seamless at `15% / 50% / 85%` depths) across **`128K`, `256K`, `512K`, and `1,000,000` tokens** while preserving **literal `0.0` short-context parity**.
2. **Faster Than Native `full_kv` & Flat to `128K` (`VAULTKV-E004`):**
   - At **`40K` tokens (`2.56%` KV)** on an RTX 4090 (`Qwen/Qwen3-4B`): `vaultkv_salience` runs **`1.97×` faster prefill** (`4.99s` vs `9.82s`) and **`2.53×` faster decode** (`10.9` vs `4.3 tok/s`) with **`-6.56 GiB`** peak VRAM; even full dual-bridge `vaultkv_unified` beats `full_kv` in both prefill (`1.12×`) and decode (`1.65×`).
   - While native `full_kv` **OOMs at `64K`**, VaultKV scales linearly at a dead-flat **`~8,500 tok/s` prefill, `~12.2 tok/s` decode, and `~10.0 GiB` VRAM all the way to `131,072` tokens (`0.78%` KV)** — holding **`100%` bracketed & seamless NIAH at `64K` (`1.56%` KV)**.
3. **Instant Multi-Cycle Zero-Re-Prefill `/compact` (and `VAULTKV-E006` Attention-Matching Negative):**
   - Re-stamps retained Pre-RoPE exceptions to contiguous positions `[sys_len .. sys_len + K)` with RoPE reset to `0` in **`10–73 ms`** (zero history re-prefill!).
   - Survives **`4 × 16K = 64,000` cumulative tokens (`4` consecutive compactions, `99.2%` compression)** at **`30/30` (`100%`)** bracketed / **`25/30` (`83.3%`)** seamless with zero PPL rot (`16.38 → 15.78`), and keeps **`100%` of Turn-1 facts alive across `8` consecutive compactions (`128,000` tokens, `99.6%` compression)**.
   - In **`VAULTKV-E006`**, closed-form Attention-Matching (AM) Ridge value-refitting during `/compact` (`am_refit=True`) was tested across 6 variants and **rejected for default online compaction** (`am_refit=False`): plain VaultKV beat all 6 AM variants on direct `16K→512` (`WT2 12.442` vs `12.80–13.93`, `HotpotQA 24%` vs `8–20%`, `14.7 ms` vs `629–669 ms`), and across `8 × 16K = 128K` cycles AM suffered severe compounding representation rot (`PPL 17.27 → 21.88`, `−8.4 pp` recall) vs zero PPL rot (`16.27 → 15.77`) for plain VaultKV.
4. **Cross-Architecture Zero-Training Transfer (`google/gemma-4-E2B-it`) & `VaultKV-MLA` (`tencent/Hy4.1-flash`):**
   - Literal **`0.0` short-context parity** across hybrid `512`-sliding + `20`-layer KV-shared global layers (`3.00 MiB` $O(1)$ RLS state), matching **`100%` of the `full_kv` oracle ceiling (`11/15`)** on `12K → 512` `/compact` (vs `0/15` for StreamingLLM, H2O, and SnapKV) and `8/10` (`80%`) on `16K` `5%` NIAH.
   - `axyndra_vaultkv/hy41_mla.py` extends VaultKV to Gated Multi-Head Latent Attention (`Hy4.1-flash`), operating Pre-RoPE `OnlineLatentRLS` directly on compressed `k_pass [512]` latents (`12.0 MiB` $O(1)$ Gram state) with exact learnable-sink cuDNN FlashAttention (`AttnWithSink = O_cudnn * sigmoid(LSE - s_h)`).
5. **Confound-Free Pure-KL Bridges (`16.7 MB` BF16 total, `ce_weight = 0.0`):**
   - `#1` confound-free `WT2_16K` PPL (`11.275`), `#1` completely unseen OOD `Riemann-8K` Lean-4 Math `16K` PPL (`7.842`, beating even 100%-local `StreamingLLM 7.873`), and `#1` unseen `HotpotQA-Long 12K` (`8/25 = 32%` with `S_θ v3`, `7/25 = 28%` with `rls + M_θ`).

## Repository Layout
- `axyndra_vaultkv/` — Standalone drop-in serving package (`VaultKVConfig`, `VaultKVSession`, `PrefillSalienceBridge`, `DeltaNetBridgeLayer`, `OnlineKeyRLS`, `wy_gdn_step`).
- `tests/test_vaultkv_core.py` & `tests/test_vaultkv_gpu_e2e.py` — CPU + live RTX 4090 GPU verification suites.
- `scripts/` — Full reproducible experiment suite (`E001 → E003C` + `VAULTKV-E004` / `E004B`).
- `checkpoints/` — Saved frozen-base bridge checkpoints (`E003C` pure-KL recommended).
- `results/` — Raw JSON telemetry for every run.
- `EXPERIMENT_LEDGER.md` — Preregistered experiment log with all controls, ablations, and honest limitations.
- `PAPER_DRAFT.md` — Complete publication-grade technical report.

## Quickstart

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from axyndra_vaultkv import VaultKVConfig, VaultKVSession

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-4B", dtype="bfloat16").cuda().eval()

# Option A: Zero-training VaultKV-RLS (works out of the box on Qwen3 AND Gemma-4-E2B!)
cfg = VaultKVConfig(mode="vaultkv_rls", budget=1024, chunk_size=2048)

# Option B: Fast 100%-recall salience mode (1.05 MB bridge, ~8.5K tok/s prefill, 12.2 tok/s decode!)
# cfg = VaultKVConfig(mode="vaultkv_salience", budget=1024, chunk_size=2048,
#                     salience_ckpt="checkpoints/kvfold_e003c_salience_v3.pt")

# Option C: Full dual-bridge unified mode (16.7 MB total, pure-KL zero-CE!)
# cfg = VaultKVConfig(mode="vaultkv_unified", budget=1024, chunk_size=2048,
#                     salience_ckpt="checkpoints/kvfold_e003c_salience_v3.pt",
#                     deltanet_ckpt="checkpoints/kvfold_e003c_deltanet_purekl.pt")

with VaultKVSession(model, tok, cfg) as sess:
    sys_ids = tok.encode("<|im_start|>system\nYou are a concise assistant.<|im_end|>\n", add_special_tokens=False)
    doc_ids = tok.encode("... 64,000 tokens of history ...", add_special_tokens=False)
    sess.prefill(sys_ids + doc_ids, sys_len=len(sys_ids))

    # Instant zero-re-prefill /compact (~11-73 ms; set score_age_penalty=0.50 for sliding recency!)
    kept = sess.compact(sys_len=len(sys_ids), max_exceptions=512, score_age_penalty=0.0)

    q_ids = tok.encode("<|im_start|>user\nSummarize the key IDs.<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False)
    _, reply = sess.generate(q_ids, max_new_tokens=64)
    print(reply)
```

## Running Tests
```powershell
python tests/test_vaultkv_core.py
python tests/test_vaultkv_gpu_e2e.py
```
