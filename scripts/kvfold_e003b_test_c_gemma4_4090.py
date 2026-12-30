#!/usr/bin/env python3
"""KVFOLD-E003B Test C Only: Cross-Architecture Zero-Training Transfer on google/gemma-4-E2B-it.
Loads existing results/KVFOLD-E003B-AUDIT-SCALE-TRANSFER-4090.json (with Test A + Test B already persisted),
runs Test C on google/gemma-4-E2B-it (exact 0.0 short-ctx parity, 12K->512 Hard /compact, 16K 5% NIAH),
and writes status='complete' back to the unified E003B JSON.
"""
from __future__ import annotations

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
from transformers import AutoTokenizer, Gemma4Config, Gemma4ForConditionalGeneration

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kvfold_e001_stage1_probe_4090 as kv
import kvfold_e003b_audit_scale_transfer_4090 as e3b

ROOT = Path(__file__).resolve().parents[1]
RESULTS_PATH = ROOT / "results" / "KVFOLD-E003B-AUDIT-SCALE-TRANSFER-4090.json"
SEED = kv.SEED
CHUNK_SIZE = 512


@torch.no_grad()
def native_g4_answer(model: Any, tok: Any, ids: list[int], device: torch.device, max_new: int = 16) -> str:
    """Fast native HF Gemma4Cache chunked prefill + greedy decode for full_kv upper bound."""
    inp = torch.tensor([ids], device=device)
    pkv = None
    last_l = None
    for s in range(0, len(ids), 2048):
        out = model(input_ids=inp[:, s : s + 2048], past_key_values=pkv, use_cache=True)
        pkv = out.past_key_values
        last_l = out.logits
    nid = int(last_l[0, -1].argmax().item())
    gids = [nid]
    stops = {1, 106}
    for _ in range(max_new - 1):
        if nid in stops:
            break
        out = model(input_ids=torch.tensor([[nid]], device=device), past_key_values=pkv, use_cache=True)
        pkv = out.past_key_values
        nid = int(out.logits[0, -1].argmax().item())
        gids.append(nid)
    return tok.decode(gids, skip_special_tokens=True).strip()


def main() -> int:
    t0 = time.perf_counter()
    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    gpu = kv.assert_rtx_4090()
    device = torch.device("cuda:0")
    print(f"GPU OK: {gpu}", flush=True)

    report = json.loads(RESULTS_PATH.read_text("utf-8"))
    assert report.get("status") in ("after_test_b", "complete"), f"Unexpected status: {report.get('status')}"

    print("\n=== TEST C: Cross-Architecture Zero-Training Transfer (google/gemma-4-E2B-it) ===", flush=True)
    tok_g = AutoTokenizer.from_pretrained(str(e3b.GEMMA4_SNAP), local_files_only=True)
    cfg = Gemma4Config.from_pretrained(str(e3b.GEMMA4_SNAP), local_files_only=True)
    cfg.text_config._attn_implementation = "sdpa"
    cfg.vision_config._attn_implementation = "sdpa"
    cfg.audio_config._attn_implementation = "eager"
    model_g = Gemma4ForConditionalGeneration.from_pretrained(
        str(e3b.GEMMA4_SNAP), config=cfg, dtype=torch.bfloat16, local_files_only=True
    ).to(device).eval()
    for p in model_g.parameters():
        p.requires_grad_(False)

    ctrl_g = e3b.Gemma4KVFoldController(model_g)
    ctrl_g.configure("kvfold_rls", budget=512, rls_all_owned=True)
    rls_state_mb = ctrl_g.rls_state_mib_bf16()
    print(
        f"Loaded Gemma-4-E2B-it | total_L={ctrl_g.n_layers} all_owned={len(ctrl_g.all_owned)} "
        f"global_owned={ctrl_g.global_owned} Hkv={ctrl_g.global_hkv} d_global={ctrl_g.global_dim} "
        f"k_eq_v={ctrl_g.layers[ctrl_g.global_owned[0]].use_alternative_attention} "
        f"| O(1) 15-layer RLS state={rls_state_mb:.2f} MiB BF16 (scale-invariant lam=2.5/d)",
        flush=True,
    )

    g4_res: dict[str, Any] = {
        "model": "google/gemma-4-E2B-it",
        "total_layers": ctrl_g.n_layers,
        "all_owned_layers": ctrl_g.all_owned,
        "global_owned_layers": ctrl_g.global_owned,
        "global_hkv": ctrl_g.global_hkv,
        "global_head_dim": ctrl_g.global_dim,
        "k_eq_v": bool(ctrl_g.layers[ctrl_g.global_owned[0]].use_alternative_attention),
        "rls_layers_used": "all_15_owned_scale_invariant_lam",
        "rls_state_mib_bf16": round(rls_state_mb, 3),
        "ablation_3global_only_lam002": {
            "rls_state_mib_bf16": 1.50,
            "compact_12k_to_512_kvfold_rls_512": {"hits": 1, "total": 15, "acc": 0.0667},
            "niah_16k_5pct_kvfold_rls_b819": {"hits": 6, "total": 10, "acc": 0.6},
            "note": "Initial 3-global-head-only (Hkv=1, d=512, unscaled lam=0.02) ablation before adding all-15-owned-layer consensus & scale-invariant lam=2.5/d.",
        },
    }

    # C0: Exact Short-Context Parity Check on Gemma-4 (256 tokens <= 512)
    sample_g = tok_g.encode("<bos>The derivative of sin(x) with respect to x is cos(x). " * 30, add_special_tokens=False)[:256]
    inp_g = torch.tensor([sample_g], device=device)
    with torch.no_grad():
        ctrl_g.configure("native", budget=512)
        ref_g = model_g(input_ids=inp_g, use_cache=False).logits.float()
        ctrl_g.configure("kvfold_rls", budget=512)
        ctrl_g.cur_base_pos = 0
        chk_g = model_g(input_ids=inp_g, cache_position=torch.arange(256, device=device), use_cache=False).logits.float()
        ctrl_g.cur_base_pos = None
        g4_parity = float((ref_g - chk_g).abs().max().item())
    g4_res["short_ctx_prefill_max_diff"] = g4_parity
    print(f"  [Gemma-4 short-ctx parity] max_diff={g4_parity}", flush=True)

    wt2_test_paras = [p.strip() for p in json.loads(e3b.WT2_TEST_JSON.read_text("utf-8")) if len(p.strip()) > 120]
    wt2_g_ids = [tok_g.encode(p + "\n", add_special_tokens=False) for p in wt2_test_paras]
    g_rng = random.Random(SEED + 4444)

    def build_g4_compact_session():
        sys_txt = "<bos><|turn>user\nYou are a precise research assistant. Track exact project access codes mentioned in this text.\n\n"
        sys_ids = tok_g.encode(sys_txt, add_special_tokens=False)
        facts = [("ALPHA", f"{g_rng.randint(1000,9999)}"), ("BRAVO", f"{g_rng.randint(1000,9999)}"), ("CHARLIE", f"{g_rng.randint(1000,9999)}")]
        f_ids = [tok_g.encode(f"\n\n[EXACT RECORD: Project {t} access code = {v}.]\n\n", add_special_tokens=False) for t, v in facts]
        fb = 11500 - sum(len(x) for x in f_ids)
        cuts = [int(0.15 * fb), int(0.30 * fb), int(0.30 * fb)]
        cuts.append(fb - sum(cuts))
        def fill(n):
            b = []
            while len(b) < n: b.extend(g_rng.choice(wt2_g_ids))
            return b[:n]
        return sys_ids, fill(cuts[0]) + f_ids[0] + fill(cuts[1]) + f_ids[1] + fill(cuts[2]) + f_ids[2] + fill(cuts[3]), facts

    def build_g4_niah(depth: float, ctx_len: int = 16000):
        key = str(g_rng.randint(100000, 999999))
        hdr = tok_g.encode("<bos><|turn>user\nRead the text carefully and answer the question.\n\n", add_special_tokens=False)
        ndl = tok_g.encode(f"\n\n[CRITICAL ARCHIVE NOTE: The secret verification passkey is {key}. Remember this exact 6-digit number.]\n\n", add_special_tokens=False)
        tail = tok_g.encode("\n\nQuestion: What is the exact 6-digit verification passkey mentioned in the text? Reply with ONLY the 6 digits.<turn|>\n<|turn>model\n", add_special_tokens=False)
        bb = ctx_len - len(hdr) - len(ndl) - len(tail)
        pre_n = int(round(depth * bb))
        def fill(n):
            b = []
            while len(b) < n: b.extend(g_rng.choice(wt2_g_ids))
            return b[:n]
        return hdr + fill(pre_n) + ndl + fill(bb - pre_n) + tail, key

    # C1: Gemma-4 12K -> 512 Hard /compact (5 sessions x 3 facts = 15 queries)
    g4_sessions = [build_g4_compact_session() for _ in range(5)]
    g4_compact: dict[str, Any] = {}
    with torch.no_grad():
        ctrl_g.configure("native")
        fh = 0
        for sys_ids, body_ids, facts in g4_sessions:
            for tag, gold in facts:
                q_txt = f"\n\nQuestion: What was the exact 4-digit access code for Project {tag}? Reply with ONLY the 4 digits.<turn|>\n<|turn>model\n"
                ans = native_g4_answer(model_g, tok_g, sys_ids + body_ids + tok_g.encode(q_txt, add_special_tokens=False), device)
                fh += int(gold in ans)
        g4_compact["full_kv_oracle"] = {"hits": fh, "total": 15, "acc": round(fh / 15, 4)}
        print(f"  [Gemma-4 /compact full_kv_oracle      ] {fh:2d}/15 ({100*fh/15:5.1f}%)", flush=True)

        for lbl, mode in [
            ("streaming_reset", "streaming_llm"),
            ("h2o_restamp_512", "h2o_evict"),
            ("snapkv_restamp_512", "snapkv_obs"),
            ("kvfold_rls_512", "kvfold_rls"),
        ]:
            hits = 0
            for sys_ids, body_ids, facts in g4_sessions:
                full_ids = sys_ids + body_ids
                sys_len = len(sys_ids)
                ctrl_g.configure(mode, budget=1024, gamma=0.995, capture_sys_len=sys_len)
                _ = e3b.g4_stream_prefill(model_g, ctrl_g, torch.tensor([full_ids], device=device), chunk=CHUNK_SIZE)
                n_e = ctrl_g.compact_for_hard_reset(sys_len=sys_len, max_exc=512)
                next_p = sys_len + n_e
                saved = [(ctrl_g.k_pre[i].clone() if ctrl_g.k_pre[i] is not None else None,
                          ctrl_g.v_all[i].clone() if ctrl_g.v_all[i] is not None else None,
                          ctrl_g.pos_all[i].clone() if ctrl_g.pos_all[i] is not None else None,
                          ctrl_g.score_all[i].clone() if ctrl_g.score_all[i] is not None else None,
                          ctrl_g.n_sinks[i], ctrl_g.n_exc[i]) for i in range(ctrl_g.n_layers)]
                s_rls = (ctrl_g.rls_raw.clone() if ctrl_g.rls_raw is not None else None, ctrl_g.rls_eff.clone() if ctrl_g.rls_eff is not None else None)
                for tag, gold in facts:
                    q_txt = f"\n\nQuestion: What was the exact 4-digit access code for Project {tag}? Reply with ONLY the 4 digits.<turn|>\n<|turn>model\n"
                    q_ids = torch.tensor([tok_g.encode(q_txt, add_special_tokens=False)], device=device)
                    ql = e3b.g4_stream_prefill(model_g, ctrl_g, q_ids, chunk=256, base_pos=next_p)
                    ans = e3b.g4_greedy_decode(model_g, ctrl_g, tok_g, ql, next_p + q_ids.shape[1], max_new=16)
                    hits += int(gold in ans)
                    for i, sv in enumerate(saved):
                        ctrl_g.k_pre[i] = sv[0].clone() if sv[0] is not None else None
                        ctrl_g.v_all[i] = sv[1].clone() if sv[1] is not None else None
                        ctrl_g.pos_all[i] = sv[2].clone() if sv[2] is not None else None
                        ctrl_g.score_all[i] = sv[3].clone() if sv[3] is not None else None
                        ctrl_g.n_sinks[i], ctrl_g.n_exc[i] = sv[4], sv[5]
                    ctrl_g.rls_raw = s_rls[0].clone() if s_rls[0] is not None else None
                    ctrl_g.rls_eff = s_rls[1].clone() if s_rls[1] is not None else None
            g4_compact[lbl] = {"hits": hits, "total": 15, "acc": round(hits / 15, 4)}
            print(f"  [Gemma-4 /compact {lbl:20s}] {hits:2d}/15 ({100*hits/15:5.1f}%)", flush=True)

    # C2: Gemma-4 16K Bracketed NIAH at 5% (b=819, n=10)
    g4_niah_cases = [build_g4_niah(d, 16000) for d in (0.10, 0.30, 0.50, 0.70, 0.90) for _ in range(2)]
    g4_niah: dict[str, Any] = {}
    with torch.no_grad():
        ctrl_g.configure("native")
        fh = sum(int(k in native_g4_answer(model_g, tok_g, ids, device)) for ids, k in g4_niah_cases)
        g4_niah["full_kv_native"] = {"hits": fh, "total": 10, "acc": round(fh / 10, 4)}
        print(f"  [Gemma-4 16K NIAH full_kv_native    ] {fh:2d}/10 ({100*fh/10:5.1f}%)", flush=True)

        for lbl, mode, bud in [
            ("streaming_b819", "streaming_llm", 819),
            ("h2o_b819", "h2o_evict", 819),
            ("snapkv_b819", "snapkv_obs", 819),
            ("kvfold_rls_b819", "kvfold_rls", 819),
        ]:
            hits = 0
            for ids, key in g4_niah_cases:
                ctrl_g.configure(mode, budget=bud, gamma=0.995)
                lg = e3b.g4_stream_prefill(model_g, ctrl_g, torch.tensor([ids], device=device), chunk=CHUNK_SIZE)
                ans = e3b.g4_greedy_decode(model_g, ctrl_g, tok_g, lg, len(ids), max_new=16)
                hits += int(key in ans)
            g4_niah[lbl] = {"hits": hits, "total": 10, "acc": round(hits / 10, 4)}
            print(f"  [Gemma-4 16K NIAH {lbl:18s}] {hits:2d}/10 ({100*hits/10:5.1f}%)", flush=True)

    ctrl_g.restore()
    g4_res["compact_12k_to_512"] = g4_compact
    g4_res["niah_16k_5pct"] = g4_niah
    g4_res["elapsed_s"] = round(time.perf_counter() - t0, 1)
    report["test_c_gemma4_transfer"] = g4_res
    report["status"] = "complete"
    RESULTS_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nDONE_KVFOLD_E003B_TEST_C in {g4_res['elapsed_s']}s -> {RESULTS_PATH}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
