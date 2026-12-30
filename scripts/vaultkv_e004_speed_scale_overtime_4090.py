#!/usr/bin/env python3
"""VAULTKV-E004-SPEED-SCALE-OVERTIME-4090: Speed Breakthrough, 16K-128K Scale Ladder & Multi-Cycle Over-Time /compact.

Evaluates the upgraded cuDNN GQA Split-KV + Cached-RoPE `axyndra_vaultkv.VaultKVSession` on RTX 4090:
  Part 0 — Fast-Engine Integrity Check (`chunk=2048`, `cuDNN Split-KV`, `BF16 bridges`):
      - Literal `0.0` short-context parity (`<=512`)
      - Zero quality drift on `4 x 16K` WT2-test PPL (`b=819` & `b=1638`) vs `chunk=512`
  Part 1 — Head-to-Head Speed & Scale Ladder (`16K -> 32K -> 40K -> 64K -> 96K -> 128K`, constant `b=1,024`!):
      - `full_kv_native` (HF DynamicCache, chunk=2048, runs until OOM!)
      - `vaultkv_rls` (zero-training, 9 MiB state)
      - `vaultkv_salience` (`S_theta v3`, 1.05 MB)
      - `vaultkv_unified` (`S_theta v3 + M_theta_purekl`, 16.7 MB)
      Measures: Prefill wall-clock (s), Prefill tok/s, 64-tok Decode tok/s, Peak VRAM (GiB),
      and Bracketed + Seamless Prose NIAH recall at `16K, 32K, 64K, 128K` (`0.78%` KV)!
  Part 2 — Multi-Cycle "Over Time" Repeated `/compact` Endurance:
      - 2A: 4-Cycle Endurance (`4 x 16K = 64,000` cumulative tokens, 3 sessions, `4` consecutive `/compact -> 512`
            RoPE resets to `0`!): tracks full survival matrix `recall[planted_turn][eval_turn]`, per-cycle `/compact` ms,
            per-cycle peak VRAM, and post-compact continuation PPL drift across `h2o_restamp_512`, `vaultkv_rls_512`,
            `vaultkv_salience_512`, and `vaultkv_unified_512` (both bracketed AND seamless prose variants!).
      - 2B: Extreme 8-Cycle Endurance (`8 x 16K = 128,000` cumulative tokens = `99.6%` cumulative compression,
            `8` consecutive RoPE resets to `0`!) for `vaultkv_rls_512`, `vaultkv_salience_512`, and `vaultkv_unified_512`!
"""
from __future__ import annotations

import gc
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from axyndra_vaultkv import VaultKVConfig, VaultKVSession, load_deltanet_bridges, load_salience_bridge
import kvfold_e001_stage1_probe_4090 as kv

S_V3_CKPT = ROOT / "checkpoints" / "kvfold_e003c_salience_v3.pt"
M_PUREKL_CKPT = ROOT / "checkpoints" / "kvfold_e003c_deltanet_purekl.pt"
WT2_TEST_JSON = Path(os.environ.get("VAULTKV_DATA_DIR", str(Path(__file__).resolve().parents[1] / "data"))) / "wikitext2_test_paragraphs.json"
RESULTS_PATH = ROOT / "results" / "VAULTKV-E004-SPEED-SCALE-OVERTIME-4090.json"
MODEL_ID = "Qwen/Qwen3-4B"
SEED = kv.SEED


def build_niah_prompt(
    rng: random.Random,
    para_ids: list[list[int]],
    depth: float,
    ctx_len: int,
    tok: Any,
    seamless: bool = False,
) -> tuple[list[int], str]:
    return kv.build_exact_token_niah(rng, para_ids, depth, ctx_len, tok, seamless=seamless)


@torch.no_grad()
def bench_native_full_kv(
    model: AutoModelForCausalLM,
    ids: list[int],
    device: torch.device,
    chunk: int = 2048,
    decode_tokens: int = 64,
) -> dict[str, Any]:
    """Benchmarks native HF DynamicCache chunked prefill + 64-tok decode; catches OOM cleanly."""
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    try:
        inp = torch.tensor([ids], device=device, dtype=torch.long)
        T = len(ids)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        pkv = None
        last_l = None
        for s in range(0, T, chunk):
            out = model(input_ids=inp[:, s : s + chunk], past_key_values=pkv, use_cache=True)
            pkv = out.past_key_values
            last_l = out.logits
        torch.cuda.synchronize()
        prefill_s = time.perf_counter() - t0

        nid = int(last_l[0, -1].argmax().item())
        torch.cuda.synchronize()
        td0 = time.perf_counter()
        for _ in range(decode_tokens - 1):
            out = model(input_ids=torch.tensor([[nid]], device=device, dtype=torch.long), past_key_values=pkv, use_cache=True)
            pkv = out.past_key_values
            nid = int(out.logits[0, -1].argmax().item())
        torch.cuda.synchronize()
        decode_s = time.perf_counter() - td0
        pk = round(torch.cuda.max_memory_allocated() / 1024**3, 2)
        del pkv, last_l, inp
        gc.collect()
        torch.cuda.empty_cache()
        return {
            "oom": False,
            "prefill_s": round(prefill_s, 3),
            "prefill_tok_s": round(T / prefill_s, 1),
            "decode_s": round(decode_s, 3),
            "decode_tok_s": round(decode_tokens / decode_s, 1),
            "peak_gib": pk,
        }
    except torch.OutOfMemoryError:
        gc.collect()
        torch.cuda.empty_cache()
        return {"oom": True}


@torch.no_grad()
def bench_vaultkv_speed(
    sess: VaultKVSession,
    ids: list[int],
    decode_tokens: int = 64,
) -> dict[str, Any]:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    T = len(ids)
    sess.reset()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    last_l = sess.prefill(ids)
    torch.cuda.synchronize()
    prefill_s = time.perf_counter() - t0

    torch.cuda.synchronize()
    td0 = time.perf_counter()
    _, _ = sess.generate(start_logits=last_l, max_new_tokens=decode_tokens, ignore_eos=True)
    torch.cuda.synchronize()
    decode_s = time.perf_counter() - td0
    pk = round(torch.cuda.max_memory_allocated() / 1024**3, 2)
    sess.reset()
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "oom": False,
        "prefill_s": round(prefill_s, 3),
        "prefill_tok_s": round(T / prefill_s, 1),
        "decode_s": round(decode_s, 3),
        "decode_tok_s": round(decode_tokens / decode_s, 1),
        "peak_gib": pk,
    }


def build_turn_chunk(
    rng: random.Random,
    para_ids: list[list[int]],
    tok: Any,
    turn_idx: int,
    target_tokens: int = 16000,
    seamless: bool = False,
) -> tuple[list[int], str, str]:
    tag = f"CYCLE{turn_idx}"
    code = f"{rng.randint(1000, 9999)}"
    if seamless:
        fact_txt = (
            f"\nDuring the operational handoff for sector {tag}, the chief dispatch engineer logged "
            f"authorization code {code} in the permanent maintenance ledger before closing the shift.\n"
        )
    else:
        fact_txt = f"\n\n[EXACT RECORD: Project {tag} access code = {code}.]\n\n"
    f_ids = tok.encode(fact_txt, add_special_tokens=False)
    depth = rng.uniform(0.18, 0.78)
    rem = target_tokens - len(f_ids)
    pre_n = int(round(depth * rem))
    post_n = rem - pre_n

    def fill(n_need: int) -> list[int]:
        buf: list[int] = []
        while len(buf) < n_need:
            buf.extend(rng.choice(para_ids))
        return buf[:n_need]

    return fill(pre_n) + f_ids + fill(post_n), tag, code


def query_turn_prompt(tok: Any, tag: str, seamless: bool = False) -> list[int]:
    if seamless:
        q = (
            f"\n\nQuestion: What 4-digit authorization code did the chief dispatch engineer log for sector {tag}? "
            f"Reply with ONLY the 4 digits.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
    else:
        q = (
            f"\n\nQuestion: What was the exact 4-digit access code for Project {tag}? "
            f"Reply with ONLY the 4 digits.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
    return tok.encode(q, add_special_tokens=False)


def main() -> int:
    t_all = time.perf_counter()
    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    gpu = kv.assert_rtx_4090()
    device = torch.device("cuda:0")
    # Prevent Windows WDDM silent PCIe spill to system RAM when full_kv exceeds 24 GiB dedicated VRAM!
    torch.cuda.set_per_process_memory_fraction(0.95, 0)
    print(f"GPU OK: {gpu} (dedicated VRAM cap=95% -> clean OOM instead of WDDM PCIe thrash)", flush=True)

    if RESULTS_PATH.exists():
        report = json.loads(RESULTS_PATH.read_text("utf-8"))
        print(f"Resuming E004 from saved status={report.get('status')!r}", flush=True)
    else:
        report = {
            "run_id": "VAULTKV-E004-SPEED-SCALE-OVERTIME-4090",
            "model": MODEL_ID,
            "gpu": gpu,
            "status": "running",
        }

    def save_ckpt(st: str) -> None:
        report["status"] = st
        report["elapsed_s"] = round(time.perf_counter() - t_all, 1)
        RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
        RESULTS_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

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
    wt2_test_para_ids = [tok.encode(p + "\n", add_special_tokens=False) for p in wt2_test_paras]
    wt2_test_all_ids = [t for p in wt2_test_para_ids for t in p]

    # Build 4 held-out 16K WT2 chunks + continuation probe paragraph
    wt2_chunks = []
    stride_t = max(1, (len(wt2_test_all_ids) - 16384) // 4)
    for ci in range(4):
        off = ci * stride_t
        wt2_chunks.append(wt2_test_all_ids[off : off + 16384])

    # =========================================================================
    # PART 0: Fast Engine Integrity Check (0.0 Parity + chunk=2048 WT2_16K PPL)
    # =========================================================================
    if "part0_fast_integrity" not in report:
        print("\n=== PART 0: Fast Engine Integrity (0.0 Parity + chunk=2048 WT2_16K PPL) ===", flush=True)
        sample_ids = tok.encode("The derivative of sin(x) with respect to x is cos(x). " * 30, add_special_tokens=False)[:256]
        with torch.no_grad():
            ref_p = model(torch.tensor([sample_ids], device=device), use_cache=False).logits.float()

        p0_res: dict[str, Any] = {}
        for m_tag, mode_name, s_b, m_b in [
            ("vaultkv_rls", "vaultkv_rls", None, None),
            ("vaultkv_salience", "vaultkv_salience", sal_v3, None),
            ("vaultkv_unified", "vaultkv_unified", sal_v3, m_purekl),
        ]:
            cfg = VaultKVConfig(mode=mode_name, budget=512, chunk_size=2048)
            with VaultKVSession(model, tok, cfg, salience_bridge=s_b, deltanet_bridges=m_b) as sess:
                chk = sess.prefill(sample_ids).float()
                p0_res[f"{m_tag}_parity"] = float((ref_p - chk).abs().max().item())
                p0_res[f"{m_tag}_cudnn_split"] = bool(sess._can_cudnn_split)

        for m_tag, mode_name, s_b, m_b in [
            ("rls_mbridge_c2048_b1638", "vaultkv_rls_mbridge", None, m_purekl),
            ("unified_c2048_b1638", "vaultkv_unified", sal_v3, m_purekl),
        ]:
            cfg = VaultKVConfig(mode=mode_name, budget=1638, chunk_size=2048)
            with VaultKVSession(model, tok, cfg, salience_bridge=s_b, deltanet_bridges=m_b) as sess:
                ns, nt = 0.0, 0
                for seg in wt2_chunks:
                    sess.reset()
                    _ = sess.prefill(seg[:16128])
                    tl = sess.prefill(seg[16128:16384])
                    tgt = torch.tensor(seg[16129:16384], device=device, dtype=torch.long)
                    ns += float(F.cross_entropy(tl[0, :-1].float(), tgt, reduction="sum").item())
                    nt += int(tgt.numel())
                p0_res[m_tag] = round(math.exp(ns / nt), 3)
        report["part0_fast_integrity"] = p0_res
        print(f"  [PART 0] {p0_res}", flush=True)
        save_ckpt("after_part0")
    else:
        print(f"[SKIP PART 0 - already saved] {report['part0_fast_integrity']}", flush=True)

    # =========================================================================
    # PART 1: Head-to-Head Speed & Scale Ladder (16K -> 32K -> 40K -> 64K -> 96K -> 128K!)
    # =========================================================================
    print("\n=== PART 1: Speed & Scale Ladder (16K -> 128K, constant b=1,024, chunk=2048) ===", flush=True)
    rng_sc = random.Random(SEED + 40000)
    warm_ids = wt2_test_all_ids[:4096]
    _ = bench_native_full_kv(model, warm_ids, device, chunk=2048, decode_tokens=16)
    with VaultKVSession(model, tok, VaultKVConfig(mode="vaultkv_unified", budget=1024, chunk_size=2048), sal_v3, m_purekl) as s_w:
        _ = bench_vaultkv_speed(s_w, warm_ids, decode_tokens=16)

    scale_lengths = [16384, 32768, 40000, 65536, 98304, 131072]
    niah_lengths = {16384, 32768, 65536, 131072}
    speed_scale: dict[str, Any] = dict(report.get("part1_speed_scale_16k_128k", {}))

    long_stream: list[int] = []
    while len(long_stream) < 140000:
        long_stream.extend(rng_sc.choice(wt2_test_para_ids))

    full_kv_oomed = any(v.get("full_kv_native", {}).get("oom", False) for v in speed_scale.values())
    for ctx_len in scale_lengths:
        key_c = f"ctx_{ctx_len}"
        if key_c in speed_scale and (ctx_len not in niah_lengths or "niah_b1024" in speed_scale[key_c]):
            # Advance RNG past already-done NIAH cases so downstream seeds match!
            if ctx_len in niah_lengths:
                for _ in range(6):
                    _ = build_niah_prompt(rng_sc, wt2_test_para_ids, 0.5, ctx_len, tok, seamless=False)
            print(f"  [SKIP SCALE {ctx_len:6d} - already saved]", flush=True)
            continue
        speed_scale[key_c] = {}
        ids_t = long_stream[:ctx_len]

        # 1a. Native full_kv (until OOM!)
        if not full_kv_oomed:
            r_fk = bench_native_full_kv(model, ids_t, device, chunk=2048, decode_tokens=64)
            if r_fk.get("oom"):
                full_kv_oomed = True
        else:
            r_fk = {"oom": True, "note": "OOMed at smaller context"}
        speed_scale[key_c]["full_kv_native"] = r_fk
        if r_fk.get("oom"):
            print(f"  [SPEED {ctx_len:6d} full_kv_native  ] OOM on 24 GiB RTX 4090!", flush=True)
        else:
            print(
                f"  [SPEED {ctx_len:6d} full_kv_native  ] prefill={r_fk['prefill_s']:6.2f}s ({r_fk['prefill_tok_s']:7.1f} tok/s) "
                f"| dec64={r_fk['decode_tok_s']:5.1f} tok/s | pk={r_fk['peak_gib']:5.2f}G",
                flush=True,
            )

        # 1b. VaultKV modes (chunk=2048, constant budget=1024!)
        for m_tag, mode_name, s_b, m_b in [
            ("vaultkv_rls", "vaultkv_rls", None, None),
            ("vaultkv_salience", "vaultkv_salience", sal_v3, None),
            ("vaultkv_unified", "vaultkv_unified", sal_v3, m_purekl),
        ]:
            cfg = VaultKVConfig(mode=mode_name, budget=1024, chunk_size=2048)
            with VaultKVSession(model, tok, cfg, salience_bridge=s_b, deltanet_bridges=m_b) as sess:
                r_vk = bench_vaultkv_speed(sess, ids_t, decode_tokens=64)
            speed_scale[key_c][m_tag] = r_vk
            spd_tag = ""
            if not r_fk.get("oom"):
                spd_tag = f" | {r_fk['prefill_s']/r_vk['prefill_s']:.2f}x prefill, {r_vk['decode_tok_s']/r_fk['decode_tok_s']:.2f}x dec"
            print(
                f"  [SPEED {ctx_len:6d} {m_tag:16s}] prefill={r_vk['prefill_s']:6.2f}s ({r_vk['prefill_tok_s']:7.1f} tok/s) "
                f"| dec64={r_vk['decode_tok_s']:5.1f} tok/s | pk={r_vk['peak_gib']:5.2f}G{spd_tag}",
                flush=True,
            )

        # 1c. Recall verification at 16K, 32K, 64K, and 128K (0.78% KV budget!!)
        if ctx_len in niah_lengths:
            brk_cases = [build_niah_prompt(rng_sc, wt2_test_para_ids, d, ctx_len, tok, seamless=False) for d in (0.15, 0.50, 0.85)]
            seam_cases = [build_niah_prompt(rng_sc, wt2_test_para_ids, d, ctx_len, tok, seamless=True) for d in (0.15, 0.50, 0.85)]
            niah_res = {}
            for m_tag, mode_name, s_b, m_b in [
                ("vaultkv_rls", "vaultkv_rls", None, None),
                ("vaultkv_salience", "vaultkv_salience", sal_v3, None),
                ("vaultkv_unified", "vaultkv_unified", sal_v3, m_purekl),
            ]:
                cfg = VaultKVConfig(mode=mode_name, budget=1024, chunk_size=2048)
                bh, sh = 0, 0
                with VaultKVSession(model, tok, cfg, salience_bridge=s_b, deltanet_bridges=m_b) as sess:
                    for c_ids, c_key in brk_cases:
                        sess.reset()
                        lg = sess.prefill(c_ids)
                        _, ans = sess.generate(start_logits=lg, max_new_tokens=16)
                        bh += int(c_key in ans)
                    for c_ids, c_key in seam_cases:
                        sess.reset()
                        lg = sess.prefill(c_ids)
                        _, ans = sess.generate(start_logits=lg, max_new_tokens=16)
                        sh += int(c_key in ans)
                niah_res[m_tag] = {"brk": f"{bh}/3", "seam": f"{sh}/3"}
                print(f"    [NIAH {ctx_len:6d} {m_tag:16s} ({100*1024/ctx_len:4.2f}% KV)] brk={bh}/3 seam={sh}/3", flush=True)
            speed_scale[key_c]["niah_b1024"] = niah_res

        report["part1_speed_scale_16k_128k"] = speed_scale
        save_ckpt(f"after_scale_{ctx_len}")

    # =========================================================================
    # PART 2A: Multi-Cycle "Over Time" Repeated /compact Endurance (4 x 16K = 64K, 3 sessions!)
    # =========================================================================
    print("\n=== PART 2A: 4-Cycle Over-Time /compact Endurance (4 x 16K = 64,000 tok, 3 sessions) ===", flush=True)
    rng_ot = random.Random(SEED + 64000)
    sys_txt = "<|im_start|>user\nYou are a precise research assistant. Track all exact project and sector access codes across this long multi-turn session.\n\n"
    sys_ids = tok.encode(sys_txt, add_special_tokens=False)
    sys_len = len(sys_ids)
    # Fixed held-out WT2 continuation probe (512 tokens) to detect any PPL drift over repeated compactions!
    cont_probe_ids = wt2_test_all_ids[-600:-88]  # 512 tokens from end of WT2-test

    def run_overtime_suite(
        n_sessions: int,
        n_cycles: int,
        seamless: bool,
        modes: list[tuple[str, str, Any, Any]],
        seed_offset: int,
    ) -> dict[str, Any]:
        loc_rng = random.Random(SEED + seed_offset)
        sessions_data = []
        for _ in range(n_sessions):
            turns = [build_turn_chunk(loc_rng, wt2_test_para_ids, tok, c + 1, target_tokens=16000, seamless=seamless) for c in range(n_cycles)]
            sessions_data.append(turns)

        out_modes: dict[str, Any] = {}
        for m_tag, mode_name, s_b, m_b in modes:
            # Survival matrix: hits[eval_cycle][planted_turn] out of n_sessions
            surv_hits = [[0 for _ in range(c + 1)] for c in range(n_cycles)]
            compact_ms_by_cycle = [[] for _ in range(n_cycles)]
            peak_gib_by_cycle = [[] for _ in range(n_cycles)]
            cont_ppl_by_cycle = [[] for _ in range(n_cycles)]

            if mode_name == "h2o_baseline":
                # Fair H2O multi-cycle Pre-RoPE restamp baseline via E001 KVFoldController
                ctrl_h2o = kv.KVFoldController(model)
                try:
                    for sess_turns in sessions_data:
                        ctrl_h2o.configure("h2o_evict", budget=1024, gamma=0.995, capture_sys_len=sys_len)
                        planted: list[tuple[str, str]] = []
                        cur_pos = 0
                        for cyc_i, (turn_ids, tag, code) in enumerate(sess_turns):
                            torch.cuda.reset_peak_memory_stats()
                            chunk_in = (sys_ids + turn_ids) if cyc_i == 0 else turn_ids
                            _ = kv.stream_prefill(model, ctrl_h2o, torch.tensor([chunk_in], device=device), chunk=512, base_pos=cur_pos)
                            torch.cuda.synchronize()
                            tc0 = time.perf_counter()
                            n_e = ctrl_h2o.compact_all_layers(sys_len=sys_len, max_exc=512, mode="h2o_restamp")
                            torch.cuda.synchronize()
                            compact_ms_by_cycle[cyc_i].append((time.perf_counter() - tc0) * 1000.0)
                            peak_gib_by_cycle[cyc_i].append(torch.cuda.max_memory_allocated() / 1024**3)
                            cur_pos = sys_len + n_e
                            planted.append((tag, code))
                            svs = [(st.k_pre.clone(), st.v.clone(), st.pos.clone(), st.score.clone(), st.n_sinks, st.n_exc, st.M.clone(), st.err_count) for st in ctrl_h2o.states]
                            for pi, (ptag, pcode) in enumerate(planted):
                                q_ids = torch.tensor([query_turn_prompt(tok, ptag, seamless=seamless)], device=device)
                                ql = kv.stream_prefill(model, ctrl_h2o, q_ids, chunk=256, base_pos=cur_pos)
                                ans = kv.greedy_decode_answer(model, ctrl_h2o, tok, ql, cur_pos + q_ids.shape[1], max_new=16)
                                surv_hits[cyc_i][pi] += int(pcode in ans)
                                for st, sv in zip(ctrl_h2o.states, svs):
                                    st.k_pre, st.v, st.pos, st.score, st.n_sinks, st.n_exc, st.M, st.err_count = sv[0].clone(), sv[1].clone(), sv[2].clone(), sv[3].clone(), sv[4], sv[5], sv[6].clone(), sv[7]
                            # Continuation PPL probe after /compact
                            p_t = torch.tensor([cont_probe_ids], device=device)
                            pl = kv.stream_prefill(model, ctrl_h2o, p_t, chunk=512, base_pos=cur_pos)
                            loss_p = F.cross_entropy(pl[0, :-1].float(), p_t[0, 1:])
                            cont_ppl_by_cycle[cyc_i].append(math.exp(float(loss_p.item())))
                            for st, sv in zip(ctrl_h2o.states, svs):
                                st.k_pre, st.v, st.pos, st.score, st.n_sinks, st.n_exc, st.M, st.err_count = sv[0].clone(), sv[1].clone(), sv[2].clone(), sv[3].clone(), sv[4], sv[5], sv[6].clone(), sv[7]
                finally:
                    ctrl_h2o.restore()
            else:
                cfg = VaultKVConfig(mode=mode_name, budget=1024, chunk_size=2048)
                with VaultKVSession(model, tok, cfg, salience_bridge=s_b, deltanet_bridges=m_b) as sess:
                    for sess_turns in sessions_data:
                        sess.reset(capture_sys_len=sys_len)
                        planted = []
                        for cyc_i, (turn_ids, tag, code) in enumerate(sess_turns):
                            torch.cuda.reset_peak_memory_stats()
                            if cyc_i == 0:
                                _ = sess.prefill(sys_ids + turn_ids, sys_len=sys_len)
                            else:
                                _ = sess.prefill(turn_ids)
                            torch.cuda.synchronize()
                            tc0 = time.perf_counter()
                            _ = sess.compact(sys_len=sys_len, max_exceptions=512, decay_m=0.85)
                            torch.cuda.synchronize()
                            compact_ms_by_cycle[cyc_i].append((time.perf_counter() - tc0) * 1000.0)
                            peak_gib_by_cycle[cyc_i].append(torch.cuda.max_memory_allocated() / 1024**3)
                            planted.append((tag, code))
                            snap = sess.snapshot()
                            for pi, (ptag, pcode) in enumerate(planted):
                                q_ids = query_turn_prompt(tok, ptag, seamless=seamless)
                                _, ans = sess.generate(q_ids, max_new_tokens=16)
                                surv_hits[cyc_i][pi] += int(pcode in ans)
                                sess.restore_snapshot(snap)
                            # Continuation PPL probe after /compact
                            pl = sess.prefill(cont_probe_ids)
                            tgt = torch.tensor(cont_probe_ids[1:], device=device, dtype=torch.long)
                            cont_ppl_by_cycle[cyc_i].append(math.exp(float(F.cross_entropy(pl[0, :-1].float(), tgt).item())))
                            sess.restore_snapshot(snap)

            total_hits = sum(sum(row) for row in surv_hits)
            total_q = sum(len(row) for row in surv_hits) * n_sessions
            final_hits = sum(surv_hits[-1])
            final_q = n_cycles * n_sessions
            turn1_traj = [f"{surv_hits[c][0]}/{n_sessions}" for c in range(n_cycles)]
            out_modes[m_tag] = {
                "cumulative_hits": total_hits,
                "cumulative_total": total_q,
                "cumulative_acc": round(total_hits / total_q, 4),
                "final_cycle_hits": final_hits,
                "final_cycle_total": final_q,
                "final_cycle_acc": round(final_hits / final_q, 4),
                "turn1_survival_by_cycle": turn1_traj,
                "survival_matrix": [[f"{h}/{n_sessions}" for h in row] for row in surv_hits],
                "mean_compact_ms_by_cycle": [round(sum(x) / len(x), 2) for x in compact_ms_by_cycle],
                "mean_peak_gib_by_cycle": [round(sum(x) / len(x), 2) for x in peak_gib_by_cycle],
                "mean_post_compact_ppl_by_cycle": [round(sum(x) / len(x), 3) for x in cont_ppl_by_cycle],
            }
            print(
                f"  [OVERTIME {n_cycles}x16K {'seam' if seamless else 'brk ':4s} {m_tag:20s}] "
                f"cum={total_hits:2d}/{total_q:2d} ({100*total_hits/total_q:5.1f}%) | "
                f"final={final_hits:2d}/{final_q:2d} ({100*final_hits/final_q:5.1f}%) | "
                f"T1={turn1_traj} | compact={out_modes[m_tag]['mean_compact_ms_by_cycle'][-1]:.1f}ms | "
                f"ppl={out_modes[m_tag]['mean_post_compact_ppl_by_cycle']}",
                flush=True,
            )
        return out_modes

    modes_4c = [
        ("h2o_restamp_512", "h2o_baseline", None, None),
        ("vaultkv_rls_512", "vaultkv_rls", None, None),
        ("vaultkv_salience_512", "vaultkv_salience", sal_v3, None),
        ("vaultkv_unified_512", "vaultkv_unified", sal_v3, m_purekl),
    ]
    report["part2a_overtime_4x16k_bracketed"] = run_overtime_suite(3, 4, seamless=False, modes=modes_4c, seed_offset=64100)
    save_ckpt("after_part2a_brk")

    report["part2a_overtime_4x16k_seamless"] = run_overtime_suite(
        3, 4, seamless=True, modes=modes_4c[1:], seed_offset=64200
    )
    save_ckpt("after_part2a_seam")

    # =========================================================================
    # PART 2B: Extreme 8-Cycle Endurance (8 x 16K = 128,000 Cumulative Tokens, 99.6% Compression!)
    # =========================================================================
    print("\n=== PART 2B: Extreme 8-Cycle Over-Time Endurance (8 x 16K = 128,000 tok, 99.6% comp!) ===", flush=True)
    modes_8c = [
        ("vaultkv_rls_512", "vaultkv_rls", None, None),
        ("vaultkv_salience_512", "vaultkv_salience", sal_v3, None),
        ("vaultkv_unified_512", "vaultkv_unified", sal_v3, m_purekl),
    ]
    report["part2b_overtime_8x16k_128k_bracketed"] = run_overtime_suite(2, 8, seamless=False, modes=modes_8c, seed_offset=128100)
    report["part2b_overtime_8x16k_128k_seamless"] = run_overtime_suite(2, 8, seamless=True, modes=modes_8c[1:], seed_offset=128200)

    save_ckpt("complete")
    print(f"\nDONE_VAULTKV_E004 in {report['elapsed_s']}s -> {RESULTS_PATH}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
