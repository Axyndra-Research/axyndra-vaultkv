#!/usr/bin/env python3
"""Finisher for KVFOLD-E003B: merges saved Test A + verified 32K rows, then completes:
  - 40K (40,000 tok) Scaling @ constant 1,024-tok cap (2.56% KV!) using native DynamicCache for full_kv (~2.5 min)
  - 32K -> 512 (98.4% compression!) Hard /compact Survival (5 sessions x 3 facts = 15 queries, ~2 min)
  - Test C: Cross-Architecture Zero-Training Transfer on google/gemma-4-E2B-it (~4 min)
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
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer, Gemma4ForConditionalGeneration

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kvfold_e001_stage1_probe_4090 as kv
import kvfold_e002a_salience_bridge_4090 as e2a
import kvfold_e002b_deltanet_bridge_4090 as e2b
import kvfold_e003b_audit_scale_transfer_4090 as e3b

e2b.GDN_BLOCK = 256
ROOT = Path(__file__).resolve().parents[1]
RESULTS_PATH = ROOT / "results" / "KVFOLD-E003B-AUDIT-SCALE-TRANSFER-4090.json"
SEED = kv.SEED
CHUNK_SIZE = 512


@torch.no_grad()
def native_full_kv_answer(model: Any, tok: Any, ids: list[int], device: torch.device, max_new: int = 16, stop_ids: set[int] | None = None) -> str:
    """Fast native HF DynamicCache chunked prefill + greedy decode for full_kv upper bound."""
    inp = torch.tensor([ids], device=device)
    pkv = None
    last_l = None
    for s in range(0, len(ids), 2048):
        out = model(input_ids=inp[:, s : s + 2048], past_key_values=pkv, use_cache=True)
        pkv = out.past_key_values
        last_l = out.logits
    nid = int(last_l[0, -1].argmax().item())
    gids = [nid]
    stops = stop_ids or {tok.eos_token_id}
    for _ in range(max_new - 1):
        if nid in stops:
            break
        out = model(input_ids=torch.tensor([[nid]], device=device), past_key_values=pkv, use_cache=True)
        pkv = out.past_key_values
        nid = int(out.logits[0, -1].argmax().item())
        gids.append(nid)
    return tok.decode(gids, skip_special_tokens=True).strip()


def main() -> int:
    t_all = time.perf_counter()
    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    gpu = kv.assert_rtx_4090()
    device = torch.device("cuda:0")

    report = json.loads(RESULTS_PATH.read_text("utf-8"))
    # Preserve the already-verified 32K scaling rows from task-14829!
    scale_res: dict[str, Any] = {
        "mbridge_used": "E003A_e2e",
        "ctx_32768": {
            "full_kv": {"oom": False, "brk": "5/5", "seam": "5/5", "peak_gib": 15.13, "sec_per_prompt": 365.70},
            "streaming_1024": {"oom": False, "brk": "0/5", "seam": "0/5", "peak_gib": 13.18, "sec_per_prompt": 5.09},
            "h2o_1024": {"oom": False, "brk": "0/5", "seam": "0/5", "peak_gib": 9.27, "sec_per_prompt": 7.21},
            "kvfold_rls_1024": {"oom": False, "brk": "3/5", "seam": "0/5", "peak_gib": 9.15, "sec_per_prompt": 8.30},
            "unified_1024": {"oom": False, "brk": "5/5", "seam": "5/5", "peak_gib": 9.44, "sec_per_prompt": 13.89},
        },
    }

    def save_ckpt(st: str) -> None:
        report["status"] = st
        report["test_b_32k_40k_scaling"] = scale_res
        RESULTS_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # =========================================================================
    # PART 1: Qwen3-4B 40K Scaling (2.56% KV!) + 32K->512 Hard /compact (98.4% comp!)
    # =========================================================================
    tok_q = AutoTokenizer.from_pretrained(e3b.QWEN_ID, local_files_only=True)
    model_q = AutoModelForCausalLM.from_pretrained(
        e3b.QWEN_ID, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    ).to(device).eval()
    for p in model_q.parameters():
        p.requires_grad_(False)

    salience_v2 = e2a.PrefillSalienceBridge(model_q.config.hidden_size, model_q.config.num_hidden_layers).to(device)
    salience_v2.load_state_dict(torch.load(e3b.S_V2_CKPT, map_location=device, weights_only=True)["state_dict"])
    salience_v2.eval()

    m_e003a = nn.ModuleList([
        e2b.DeltaNetBridgeLayer(
            model_q.config.hidden_size, model_q.config.num_attention_heads,
            model_q.config.num_key_value_heads, model_q.config.head_dim, rank=16,
        )
        for _ in range(model_q.config.num_hidden_layers)
    ]).to(device)
    m_e003a.load_state_dict(torch.load(e3b.M_E2E_CKPT, map_location=device, weights_only=True)["state_dict"])
    m_e003a.eval()

    ctrl_q = e2b.DualBridgeKVFoldController(model_q, salience_v2, m_e003a)
    wt2_test_paras = [p.strip() for p in json.loads(e3b.WT2_TEST_JSON.read_text("utf-8")) if len(p.strip()) > 120]
    wt2_test_para_ids = [tok_q.encode(p + "\n", add_special_tokens=False) for p in wt2_test_paras]

    # Exact same RNG advance past 32K cases so 40K & 32K-compact match original seed!
    sc_rng = random.Random(SEED + 32000)
    for _ in range(10):
        _ = kv.build_exact_token_niah(sc_rng, wt2_test_para_ids, 0.5, 32768, tok_q, seamless=False)

    print("\n=== TEST B1: 40,000-Token Scaling @ Constant 1,024-Token Cap (2.56% KV!) ===", flush=True)
    brk_40k = [kv.build_exact_token_niah(sc_rng, wt2_test_para_ids, d, 40000, tok_q, seamless=False) for d in (0.10, 0.30, 0.50, 0.70, 0.90)]
    seam_40k = [kv.build_exact_token_niah(sc_rng, wt2_test_para_ids, d, 40000, tok_q, seamless=True) for d in (0.10, 0.30, 0.50, 0.70, 0.90)]
    scale_res["ctx_40000"] = {}
    with torch.no_grad():
        # Fast native full_kv baseline at 40K
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        ctrl_q.configure("native")
        b_h = sum(int(k in native_full_kv_answer(model_q, tok_q, ids, device)) for ids, k in brk_40k)
        s_h = sum(int(k in native_full_kv_answer(model_q, tok_q, ids, device)) for ids, k in seam_40k)
        pk = round(torch.cuda.max_memory_allocated() / 1024**3, 2)
        dt = round((time.perf_counter() - t0) / 10.0, 2)
        scale_res["ctx_40000"]["full_kv_native"] = {"oom": False, "brk": f"{b_h}/5", "seam": f"{s_h}/5", "peak_gib": pk, "sec_per_prompt": dt}
        print(f"  [SCALE 40000 full_kv_native  ] brk={b_h}/5 seam={s_h}/5 pk={pk:5.2f}G ({dt:.2f}s/prompt)", flush=True)

        for lbl, mode, bud in [
            ("streaming_1024", "streaming_llm", 1024),
            ("h2o_1024", "h2o_evict", 1024),
            ("kvfold_rls_1024", "kvfold_rls", 1024),
            ("unified_1024", "kvfold_salience_mbridge", 1024),
        ]:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            b_hits, s_hits = 0, 0
            for ids, key in brk_40k:
                ctrl_q.configure(mode, budget=bud, gamma=0.995)
                lg = kv.stream_prefill(model_q, ctrl_q, torch.tensor([ids], device=device), chunk=CHUNK_SIZE)
                ans = kv.greedy_decode_answer(model_q, ctrl_q, tok_q, lg, len(ids), max_new=16)
                b_hits += int(key in ans)
            for ids, key in seam_40k:
                ctrl_q.configure(mode, budget=bud, gamma=0.995)
                lg = kv.stream_prefill(model_q, ctrl_q, torch.tensor([ids], device=device), chunk=CHUNK_SIZE)
                ans = kv.greedy_decode_answer(model_q, ctrl_q, tok_q, lg, len(ids), max_new=16)
                s_hits += int(key in ans)
            pk = round(torch.cuda.max_memory_allocated() / 1024**3, 2)
            dt = round((time.perf_counter() - t0) / 10.0, 2)
            scale_res["ctx_40000"][lbl] = {"oom": False, "brk": f"{b_hits}/5", "seam": f"{s_hits}/5", "peak_gib": pk, "sec_per_prompt": dt}
            print(f"  [SCALE 40000 {lbl:16s}] brk={b_hits}/5 seam={s_hits}/5 pk={pk:5.2f}G ({dt:.2f}s/prompt)", flush=True)

        print("\n=== TEST B2: Extreme 32K -> 512 (98.4% Compression!) Hard /compact Survival ===", flush=True)
        c32_sessions = [kv.build_exact_compact_session(sc_rng, wt2_test_para_ids, tok_q, target_body=32000) for _ in range(5)]
        c32_res: dict[str, Any] = {}
        for lbl, pmode, cmode in [
            ("h2o_restamp_512", "h2o_evict", "h2o_restamp"),
            ("kvfold_rls_512", "kvfold_rls", "kvfold_rls"),
            ("unified_512", "kvfold_salience_mbridge", "kvfold_rls_full"),
        ]:
            hits = 0
            for sys_ids, body_ids, facts, spans in c32_sessions:
                full_ids = sys_ids + body_ids
                sys_len = len(sys_ids)
                ctrl_q.configure(pmode, budget=1024, gamma=0.995, capture_sys_len=sys_len)
                _ = kv.stream_prefill(model_q, ctrl_q, torch.tensor([full_ids], device=device), chunk=CHUNK_SIZE)
                n_e = ctrl_q.compact_all_layers(sys_len=sys_len, max_exc=512, decay_m=0.85, mode=cmode)
                next_p = sys_len + n_e
                saved = [(st.k_pre.clone(), st.v.clone(), st.pos.clone(), st.score.clone(), st.n_sinks, st.n_exc, st.M.clone(), st.err_count) for st in ctrl_q.states]
                saved_hc = [hc.clone() if hc is not None else None for hc in ctrl_q.h_caches]
                saved_rls = (ctrl_q.rls_raw_scores.clone() if ctrl_q.rls_raw_scores is not None else None, ctrl_q.rls_eff_scores.clone() if ctrl_q.rls_eff_scores is not None else None)
                for tag, gold in facts:
                    q_txt = f"\n\nQuestion: What was the exact 4-digit access code for Project {tag}? Reply with ONLY the 4 digits.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
                    q_ids = torch.tensor([tok_q.encode(q_txt, add_special_tokens=False)], device=device)
                    ql = kv.stream_prefill(model_q, ctrl_q, q_ids, chunk=256, base_pos=next_p)
                    ans = kv.greedy_decode_answer(model_q, ctrl_q, tok_q, ql, next_p + q_ids.shape[1], max_new=16)
                    hits += int(gold in ans)
                    for li, (st, sv) in enumerate(zip(ctrl_q.states, saved)):
                        st.k_pre, st.v, st.pos, st.score, st.n_sinks, st.n_exc, st.M, st.err_count = sv[0].clone(), sv[1].clone(), sv[2].clone(), sv[3].clone(), sv[4], sv[5], sv[6].clone(), sv[7]
                        ctrl_q.h_caches[li] = saved_hc[li].clone() if saved_hc[li] is not None else None
                    ctrl_q.rls_raw_scores = saved_rls[0].clone() if saved_rls[0] is not None else None
                    ctrl_q.rls_eff_scores = saved_rls[1].clone() if saved_rls[1] is not None else None
            c32_res[lbl] = {"hits": hits, "total": 15, "acc": round(hits / 15, 4)}
            print(f"  [32K->512 /compact {lbl:18s}] {hits:2d}/15 ({100*hits/15:5.1f}%)", flush=True)
        scale_res["compact_32k_to_512"] = c32_res

    save_ckpt("after_test_b")

    # Unload Qwen3-4B cleanly
    ctrl_q.restore()
    del ctrl_q, model_q, salience_v2, m_e003a
    gc.collect()
    torch.cuda.empty_cache()

    # =========================================================================
    # TEST C: Cross-Architecture Zero-Training Transfer on google/gemma-4-E2B-it!
    # =========================================================================
    print("\n=== TEST C: Cross-Architecture Zero-Training Transfer (google/gemma-4-E2B-it) ===", flush=True)
    tok_g = AutoTokenizer.from_pretrained(str(e3b.GEMMA4_SNAP), local_files_only=True)
    model_g = Gemma4ForConditionalGeneration.from_pretrained(
        str(e3b.GEMMA4_SNAP), dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    ).to(device).eval()
    for p in model_g.parameters():
        p.requires_grad_(False)
    ctrl_g = e3b.Gemma4KVFoldController(model_g)
    rls_state_mb = len(ctrl_g.global_owned) * ctrl_g.global_hkv * ctrl_g.global_dim * ctrl_g.global_dim * 2 / 1024**2
    print(
        f"Loaded Gemma-4-E2B-it | total_L={ctrl_g.n_layers} global_owned={ctrl_g.global_owned} "
        f"Hkv={ctrl_g.global_hkv} d={ctrl_g.global_dim} | O(1) RLS state={rls_state_mb:.2f} MiB BF16",
        flush=True,
    )

    g4_res: dict[str, Any] = {
        "model": "google/gemma-4-E2B-it",
        "global_owned_layers": ctrl_g.global_owned,
        "rls_state_mib_bf16": round(rls_state_mb, 3),
    }

    # C0: Short-context parity check on Gemma-4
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
        # Fast native full_kv oracle
        ctrl_g.configure("native")
        fh = 0
        for sys_ids, body_ids, facts in g4_sessions:
            for tag, gold in facts:
                q_txt = f"\n\nQuestion: What was the exact 4-digit access code for Project {tag}? Reply with ONLY the 4 digits.<turn|>\n<|turn>model\n"
                ans = native_full_kv_answer(model_g, tok_g, sys_ids + body_ids + tok_g.encode(q_txt, add_special_tokens=False), device, stop_ids={1, 106})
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
        fh = sum(int(k in native_full_kv_answer(model_g, tok_g, ids, device, stop_ids={1, 106})) for ids, k in g4_niah_cases)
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
    report["test_c_gemma4_transfer"] = g4_res
    report["finisher_elapsed_s"] = round(time.perf_counter() - t_all, 1)
    save_ckpt("complete")
    print(f"\nDONE_KVFOLD_E003B_FINISHER in {report['finisher_elapsed_s']}s -> {RESULTS_PATH}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
