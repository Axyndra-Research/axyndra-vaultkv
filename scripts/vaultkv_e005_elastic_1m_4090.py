#!/usr/bin/env python3
"""VAULTKV-E005-ELASTIC-1M-4090: Live 128K -> 256K -> 512K -> 1,000,000 (1M) Token Proof on a Single RTX 4090!

Tests Axyndra VaultKV's Elastic VRAM-Aware Auto-Budget (`target_ratio=0.02`, `min_budget=1024`,
`max_budget=16384`, `max_local_window=1024`) + Automatic Rolling Pre-RoPE Re-Stamping
(`auto_restamp_max_pos=34816 = 0.85 * 40960` native Qwen3-4B RoPE horizon!) across:
  - 131,072 tokens (128K, elastic b=2,622 = 2.0% KV) -> 3 depths brk + 3 depths seam NIAH + speed/VRAM
  - 262,144 tokens (256K, elastic b=5,243 = 2.0% KV) -> 3 depths brk + 3 depths seam NIAH + speed/VRAM
  - 524,288 tokens (512K, elastic b=10,486 = 2.0% KV) -> 3 depths brk + 3 depths seam NIAH + speed/VRAM
  - 1,000,000 tokens (1M!, elastic b=16,384 = 1.64% KV vs 137.3 GiB full_kv!) -> 3 depths brk + 3 depths seam NIAH + speed/VRAM!
Evaluates `vaultkv_salience` (`S_theta v3`, 1.05 MB) at all 4 scales up to 1M, plus `vaultkv_unified` (`16.7 MB`)
at 128K & 256K and `1M` speed/VRAM proof!
"""
from __future__ import annotations

import gc
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from axyndra_vaultkv import VaultKVConfig, VaultKVSession, load_deltanet_bridges, load_salience_bridge
import kvfold_e001_stage1_probe_4090 as kv

S_V3_CKPT = ROOT / "checkpoints" / "kvfold_e003c_salience_v3.pt"
M_PUREKL_CKPT = ROOT / "checkpoints" / "kvfold_e003c_deltanet_purekl.pt"
WT2_TEST_JSON = Path(os.environ.get("VAULTKV_DATA_DIR", str(Path(__file__).resolve().parents[1] / "data"))) / "wikitext2_test_paragraphs.json"
RESULTS_PATH = ROOT / "results" / "VAULTKV-E005-ELASTIC-1M-4090.json"
MODEL_ID = "Qwen/Qwen3-4B"
SEED = kv.SEED


def build_fast_long_niah(
    rng: random.Random,
    base_haystack: list[int],
    depth: float,
    ctx_len: int,
    tok: Any,
    seamless: bool = False,
) -> tuple[list[int], str]:
    """Fast O(ctx_len) exact-token NIAH builder reusing pre-shuffled held-out WT2-test token ring."""
    key = str(rng.randint(100000, 999999))
    if seamless:
        hdr = tok.encode("<|im_start|>user\nRead the archive notes below carefully and answer the question.\n\n", add_special_tokens=False)
        ndl = tok.encode(
            f"\nDuring the 1998 municipal archive audit, clerk Eleanor Vance recorded verification passkey {key} on ledger folio twelve before sealing the annex.\n",
            add_special_tokens=False,
        )
        tail = tok.encode(
            "\n\nQuestion: What 6-digit verification passkey did clerk Eleanor Vance record during the 1998 municipal archive audit? "
            "Reply with ONLY the 6 digits.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
            add_special_tokens=False,
        )
    else:
        hdr = tok.encode("<|im_start|>user\nRead the text carefully and answer the question.\n\n", add_special_tokens=False)
        ndl = tok.encode(
            f"\n\n[CRITICAL ARCHIVE NOTE: The secret verification passkey is {key}. Remember this exact 6-digit number.]\n\n",
            add_special_tokens=False,
        )
        tail = tok.encode(
            "\n\nQuestion: What is the exact 6-digit verification passkey mentioned in the text? "
            "Reply with ONLY the 6 digits.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
            add_special_tokens=False,
        )
    bb = ctx_len - len(hdr) - len(ndl) - len(tail)
    pre_n = int(round(depth * bb))
    post_n = bb - pre_n
    H = len(base_haystack)
    off1 = rng.randrange(H)
    off2 = rng.randrange(H)

    def take(off: int, n: int) -> list[int]:
        out: list[int] = []
        while len(out) < n:
            take_n = min(n - len(out), H - off)
            out.extend(base_haystack[off : off + take_n])
            off = 0
        return out

    return hdr + take(off1, pre_n) + ndl + take(off2, post_n) + tail, key


def main() -> int:
    t_all = time.perf_counter()
    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    gpu = kv.assert_rtx_4090()
    device = torch.device("cuda:0")
    torch.cuda.set_per_process_memory_fraction(0.95, 0)
    print(f"GPU OK: {gpu}", flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    ).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    sal_v3 = load_salience_bridge(S_V3_CKPT, model.config.hidden_size, model.config.num_hidden_layers, device, fast_bf16=True)
    m_purekl = load_deltanet_bridges(
        M_PUREKL_CKPT,
        n_layers=model.config.num_hidden_layers,
        hidden_dim=model.config.hidden_size,
        n_q=model.config.num_attention_heads,
        n_kv=model.config.num_key_value_heads,
        head_dim=model.config.head_dim,
        device=device,
        fast_bf16=True,
    )

    wt2_test_paras = [p.strip() for p in json.loads(WT2_TEST_JSON.read_text("utf-8")) if len(p.strip()) > 120]
    rng = random.Random(SEED + 1000000)
    rng.shuffle(wt2_test_paras)
    base_haystack = [t for p in wt2_test_paras for t in tok.encode(p + "\n", add_special_tokens=False)]
    print(f"Held-out WT2-test ring buffer ready: {len(base_haystack):,} tokens", flush=True)

    report: dict[str, Any] = {
        "run_id": "VAULTKV-E005-ELASTIC-1M-4090",
        "model": MODEL_ID,
        "native_max_pos": int(model.config.max_position_embeddings),
        "gpu": gpu,
        "status": "running",
        "scales": {},
    }

    def save_ckpt(st: str) -> None:
        report["status"] = st
        report["elapsed_s"] = round(time.perf_counter() - t_all, 1)
        RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
        RESULTS_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Quick parity check with elastic_budget=True on short context (<=1024)
    sample_ids = base_haystack[:256]
    with torch.no_grad():
        ref_p = model(torch.tensor([sample_ids], device=device), use_cache=False).logits.float()
    cfg_sal = VaultKVConfig(
        mode="vaultkv_salience",
        budget=1024,
        chunk_size=2048,
        elastic_budget=True,
        target_ratio=0.02,
        max_budget=16384,
        max_local_window=1024,
    )
    with VaultKVSession(model, tok, cfg_sal, salience_bridge=sal_v3) as s_chk:
        chk_p = s_chk.prefill(sample_ids).float()
        parity = float((ref_p - chk_p).abs().max().item())
        print(
            f"[PARITY] elastic_salience short-ctx diff={parity} | restamp_threshold={s_chk.restamp_threshold} | "
            f"elastic_max_budget={s_chk.elastic_max_budget} | kv_bytes_per_tok={s_chk.kv_bytes_per_token}",
            flush=True,
        )
        assert parity == 0.0
    report["short_ctx_parity"] = parity

    # Scale ladder: 128K -> 256K -> 512K -> 1,000,000 (1M!)
    # Note: 1M full_kv alone would require 137.3 GiB KV cache!
    scale_plan = [
        (131072, True),   # 128K: run both salience & unified NIAH
        (262144, True),   # 256K: run both salience & unified NIAH
        (524288, False),  # 512K: run salience NIAH (3 brk + 3 seam) + speed/VRAM
        (1000000, False), # 1,000,000 (1M!): run salience NIAH (3 brk + 3 seam) + speed/VRAM!
    ]

    for ctx_len, run_unified_niah in scale_plan:
        key_c = f"ctx_{ctx_len}"
        full_kv_gib = round(ctx_len * 36 * 2 * 8 * 128 * 2 / 1024**3, 2)
        print(f"\n=== ELASTIC SCALE {ctx_len:,} TOKENS (full_kv cache alone = {full_kv_gib:.2f} GiB!) ===", flush=True)
        entry: dict[str, Any] = {"full_kv_cache_only_gib": full_kv_gib}

        # Build 3 bracketed + 3 seamless held-out NIAH prompts at depths 0.15, 0.50, 0.85
        brk_cases = [build_fast_long_niah(rng, base_haystack, d, ctx_len, tok, seamless=False) for d in (0.15, 0.50, 0.85)]
        seam_cases = [build_fast_long_niah(rng, base_haystack, d, ctx_len, tok, seamless=True) for d in (0.15, 0.50, 0.85)]

        modes_here = [("vaultkv_salience_elastic", "vaultkv_salience", sal_v3, None, 16384)]
        if run_unified_niah:
            # Cap unified max_budget slightly lower to account for h_all cache if needed (still >=2% up to 256K!)
            modes_here.append(("vaultkv_unified_elastic", "vaultkv_unified", sal_v3, m_purekl, 8192))

        for m_tag, mode_name, s_b, m_b, max_b in modes_here:
            cfg = VaultKVConfig(
                mode=mode_name,
                budget=1024,
                chunk_size=2048,
                elastic_budget=True,
                target_ratio=0.02,
                max_budget=max_b,
                max_local_window=1024,
            )
            bh, sh = 0, 0
            brk_by_d, seam_by_d = [], []
            speed_stats = None
            with VaultKVSession(model, tok, cfg, salience_bridge=s_b, deltanet_bridges=m_b) as sess:
                for idx, (c_ids, c_key) in enumerate(brk_cases):
                    gc.collect()
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
                    sess.reset()
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    lg = sess.prefill(c_ids)
                    torch.cuda.synchronize()
                    prefill_s = time.perf_counter() - t0
                    snap_post = sess.snapshot() if idx == 0 else None
                    _, ans = sess.generate(start_logits=lg, max_new_tokens=16)
                    hit = int(c_key in ans)
                    bh += hit
                    brk_by_d.append(hit)
                    if idx == 0 and snap_post is not None:
                        sess.restore_snapshot(snap_post)
                        del snap_post
                        torch.cuda.synchronize()
                        td0 = time.perf_counter()
                        _, _ = sess.generate(start_logits=lg, max_new_tokens=64, ignore_eos=True)
                        torch.cuda.synchronize()
                        dec_s = time.perf_counter() - td0
                        pk = round(torch.cuda.max_memory_allocated() / 1024**3, 2)
                        b_end, w_end = sess.current_budget_and_window()
                        sb = sess.state_bytes()
                        speed_stats = {
                            "prefill_s": round(prefill_s, 2),
                            "prefill_tok_s": round(ctx_len / prefill_s, 1),
                            "decode_tok_s": round(64.0 / dec_s, 1),
                            "peak_gib": pk,
                            "final_elastic_budget": b_end,
                            "final_local_window": w_end,
                            "final_kv_pct": round(100.0 * b_end / ctx_len, 3),
                            "kv_compression_x": round(full_kv_gib / max(1e-4, (sb["live_kv_bytes"] / 1024**3)), 1),
                            "restamp_count": sess.restamp_count,
                            "final_rope_pos": sess.next_pos,
                        }

                for c_ids, c_key in seam_cases:
                    sess.reset()
                    lg = sess.prefill(c_ids)
                    _, ans = sess.generate(start_logits=lg, max_new_tokens=16)
                    hit = int(c_key in ans)
                    sh += hit
                    seam_by_d.append(hit)

            entry[m_tag] = {
                "speed": speed_stats,
                "niah_brk": f"{bh}/3",
                "niah_brk_depths": brk_by_d,
                "niah_seam": f"{sh}/3",
                "niah_seam_depths": seam_by_d,
            }
            print(
                f"  [{ctx_len:7,d} {m_tag:24s}] prefill={speed_stats['prefill_s']:6.2f}s ({speed_stats['prefill_tok_s']:7.1f} tok/s) "
                f"| dec64={speed_stats['decode_tok_s']:5.1f} tok/s | pk={speed_stats['peak_gib']:5.2f}G "
                f"| b={speed_stats['final_elastic_budget']} ({speed_stats['final_kv_pct']:.2f}% KV) "
                f"| restamps={speed_stats['restamp_count']} (pos={speed_stats['final_rope_pos']}) "
                f"| NIAH brk={bh}/3 {brk_by_d} seam={sh}/3 {seam_by_d}",
                flush=True,
            )

        report["scales"][key_c] = entry
        save_ckpt(f"after_{ctx_len}")

    save_ckpt("complete")
    print(f"\nDONE_VAULTKV_E005_ELASTIC_1M in {report['elapsed_s']}s -> {RESULTS_PATH}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
