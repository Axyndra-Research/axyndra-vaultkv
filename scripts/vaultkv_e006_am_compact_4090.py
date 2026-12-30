#!/usr/bin/env python3
"""VAULTKV-E006-AM-COMPACT-4090: Closed-Form Attention-Matching (AM) Ridge Value-Refitting During `/compact`.

Runs in parallel on local RTX 4090 while DGX Spark streams Hy4.1-flash!
Evaluates closed-form AM value-refitting (Zweiger et al. 2026 adapted to VaultKV `/compact`):
  Part 0 — Short-context parity gate (`diff == 0.0` even with `am_refit=True` before `/compact`)
  Part 1 — Direct 32x Single-Shot `/compact` (`16K -> 512`, full 16K cache visible to AM at compaction time!):
      * Held-out `WT2-test` (`4` docs: prefill `14,336` -> `/compact -> 512` -> eval `2,048`-tok continuation PPL!)
      * Unseen OOD `Riemann-8K` Lean-4 Math (`4` docs: prefill `14,336` -> `/compact -> 512` -> eval `2,048`-tok continuation PPL!)
      * Unseen `HotpotQA-Long` (`n=25` docs: prefill `12K` -> `/compact -> 512` -> greedy QA exact-match / substring!)
      Compares:
        - `plain_compact` (Control 0: standard VaultKV `/compact`, `am_refit=False`)
        - `am_cv_orig_lam{0.01,0.1,1.0}` (pure `C_v*` ridge refit, `beta=0`, zero inference kernel overhead!)
        - `am_cv_restamp_lam0.1` (pure `C_v*` solved in post-compact re-stamped RoPE frame!)
        - `am_beta_cv_lam0.1` (full AM: NNLS attention-mass log-bias `beta` + `C_v*`!)
  Part 2 — Multi-Cycle Over-Time `/compact -> 512` Endurance (`4 x 16K = 64K` brk & seam, `8 x 16K = 128K` seam):
      Tests whether best AM config + `vaultkv_salience` and `vaultkv_unified` (`M_theta_purekl`) preserves 100%
      verbatim needle recall AND improves post-compact continuation PPL without smearing passkeys!
"""
from __future__ import annotations

import gc
import json
import math
import os
import random
import re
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
import kvfold_e003b_audit_scale_transfer_4090 as e3b
import vaultkv_e004_speed_scale_overtime_4090 as e04

S_V3_CKPT = ROOT / "checkpoints" / "kvfold_e003c_salience_v3.pt"
M_PUREKL_CKPT = ROOT / "checkpoints" / "kvfold_e003c_deltanet_purekl.pt"
WT2_TEST_JSON = Path(os.environ.get("VAULTKV_DATA_DIR", str(Path(__file__).resolve().parents[1] / "data"))) / "wikitext2_test_paragraphs.json"
HOTPOT_VAL_JSON = Path(os.environ.get("VAULTKV_DATA_DIR", str(Path(__file__).resolve().parents[1] / "data"))) / "hotpotqa_val50.json"
RESULTS_PATH = ROOT / "results" / "VAULTKV-E006-AM-COMPACT-4090.json"
MODEL_ID = "Qwen/Qwen3-4B"
SEED = 20261228


def norm_ans(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"[^\w\s]", " ", s)
    return " ".join(s.split())


def build_hotpot_12k_cases(tok: Any, wt2_paras: list[list[int]], n_cases: int = 25) -> list[dict[str, Any]]:
    """Build exact 12K HotpotQA-Long multi-hop contexts with 2 gold paragraphs embedded inside WT2-test haystack."""
    rng = random.Random(SEED + 12000)
    rows = json.loads(HOTPOT_VAL_JSON.read_text("utf-8"))[:n_cases]
    sys_txt = "<|im_start|>user\nRead the following documents carefully and answer the final question accurately and concisely.\n\n"
    sys_ids = tok.encode(sys_txt, add_special_tokens=False)
    cases = []
    for r in rows:
        q = r["question"]
        ans = r["answer"]
        # Extract supporting paragraphs or all context paragraphs
        ctx_paras = []
        if isinstance(r.get("context"), list):
            for item in r["context"]:
                if isinstance(item, list) and len(item) >= 2:
                    title, sents = item[0], item[1]
                    txt = f"{title}: " + (" ".join(sents) if isinstance(sents, list) else str(sents))
                    ctx_paras.append(tok.encode(txt + "\n\n", add_special_tokens=False))
                elif isinstance(item, str):
                    ctx_paras.append(tok.encode(item + "\n\n", add_special_tokens=False))
        elif isinstance(r.get("context"), str):
            ctx_paras.append(tok.encode(r["context"] + "\n\n", add_special_tokens=False))

        # Place context paragraphs at ~25% and ~70% inside ~12K WT2 haystack
        q_ids = tok.encode(f"\n\nQuestion: {q}\nAnswer concisely:<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n", add_special_tokens=False)
        target_body = 12000 - len(sys_ids)
        # Split context paragraphs into two halves embedded at 25% and 70%
        mid = max(1, len(ctx_paras) // 2)
        g1 = [t for p in ctx_paras[:mid] for t in p]
        g2 = [t for p in ctx_paras[mid:] for t in p]
        need_hay = max(0, target_body - len(g1) - len(g2))
        hay: list[int] = []
        while len(hay) < need_hay:
            hay.extend(rng.choice(wt2_paras))
        hay = hay[:need_hay]
        i1 = int(need_hay * 0.25)
        i2 = int(need_hay * 0.70)
        doc_ids = sys_ids + hay[:i1] + g1 + hay[i1:i2] + g2 + hay[i2:]
        cases.append({"doc_ids": doc_ids, "sys_len": len(sys_ids), "q_ids": q_ids, "gold": ans})
    return cases


@torch.no_grad()
def eval_direct_compact_ppl(
    model: AutoModelForCausalLM,
    tok: Any,
    sal_v3: Any,
    m_purekl: Any,
    chunks: list[list[int]],
    sys_ids: list[int],
    arm_cfg: VaultKVConfig,
    device: torch.device,
    max_exc: int = 512,
    cont_len: int = 2048,
) -> dict[str, Any]:
    """Prefill `sys_ids + doc[:14336]` -> `/compact -> max_exc` -> evaluate NLL on `doc[14336:14336+cont_len]`!"""
    sys_len = len(sys_ids)
    nll_sum = 0.0
    tok_cnt = 0
    comp_ms = []
    with VaultKVSession(
        model,
        tok,
        arm_cfg,
        salience_bridge=sal_v3 if arm_cfg.mode in ("vaultkv_salience", "vaultkv_unified") else None,
        deltanet_bridges=m_purekl if arm_cfg.mode in ("vaultkv_rls_mbridge", "vaultkv_unified") else None,
    ) as sess:
        for seg in chunks:
            doc_len = len(seg) - cont_len
            sess.reset(capture_sys_len=sys_len)
            _ = sess.prefill(sys_ids + seg[:doc_len], sys_len=sys_len)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = sess.compact(sys_len=sys_len, max_exceptions=max_exc, decay_m=0.85)
            torch.cuda.synchronize()
            comp_ms.append((time.perf_counter() - t0) * 1000.0)
            cont = seg[doc_len : doc_len + cont_len]
            logits = sess.prefill(cont)
            tgt = torch.tensor(cont[1:], device=device, dtype=torch.long)
            nll_sum += float(F.cross_entropy(logits[0, :-1].float(), tgt, reduction="sum").item())
            tok_cnt += int(tgt.numel())
    nll = nll_sum / max(1, tok_cnt)
    return {
        "ppl": round(math.exp(nll), 4),
        "nll": round(nll, 5),
        "mean_compact_ms": round(sum(comp_ms) / max(1, len(comp_ms)), 1),
    }


@torch.no_grad()
def eval_direct_compact_hotpot(
    model: AutoModelForCausalLM,
    tok: Any,
    sal_v3: Any,
    m_purekl: Any,
    cases: list[dict[str, Any]],
    arm_cfg: VaultKVConfig,
    max_exc: int = 512,
) -> dict[str, Any]:
    hits = 0
    comp_ms = []
    with VaultKVSession(
        model,
        tok,
        arm_cfg,
        salience_bridge=sal_v3 if arm_cfg.mode in ("vaultkv_salience", "vaultkv_unified") else None,
        deltanet_bridges=m_purekl if arm_cfg.mode in ("vaultkv_rls_mbridge", "vaultkv_unified") else None,
    ) as sess:
        for c in cases:
            sess.reset(capture_sys_len=c["sys_len"])
            _ = sess.prefill(c["doc_ids"], sys_len=c["sys_len"])
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = sess.compact(sys_len=c["sys_len"], max_exceptions=max_exc, decay_m=0.85)
            torch.cuda.synchronize()
            comp_ms.append((time.perf_counter() - t0) * 1000.0)
            _, ans = sess.generate(c["q_ids"], max_new_tokens=32)
            g = norm_ans(c["gold"])
            p = norm_ans(ans)
            hits += int(bool(g) and (g in p))
    return {
        "hits": hits,
        "total": len(cases),
        "pct": round(100.0 * hits / max(1, len(cases)), 1),
        "mean_compact_ms": round(sum(comp_ms) / max(1, len(comp_ms)), 1),
    }


@torch.no_grad()
def eval_multicycle_endurance(
    model: AutoModelForCausalLM,
    tok: Any,
    sal_v3: Any,
    m_purekl: Any,
    wt2_para_ids: list[list[int]],
    cont_probe_ids: list[int],
    sys_ids: list[int],
    n_sessions: int,
    n_cycles: int,
    seamless: bool,
    arm_cfg: VaultKVConfig,
    device: torch.device,
    seed_offset: int,
) -> dict[str, Any]:
    loc_rng = random.Random(kv.SEED + seed_offset)
    sessions_data = [
        [e04.build_turn_chunk(loc_rng, wt2_para_ids, tok, c + 1, target_tokens=16000, seamless=seamless) for c in range(n_cycles)]
        for _ in range(n_sessions)
    ]
    sys_len = len(sys_ids)
    surv_hits = [[0 for _ in range(c + 1)] for c in range(n_cycles)]
    comp_ms = [[] for _ in range(n_cycles)]
    cont_ppl = [[] for _ in range(n_cycles)]

    with VaultKVSession(
        model,
        tok,
        arm_cfg,
        salience_bridge=sal_v3 if arm_cfg.mode in ("vaultkv_salience", "vaultkv_unified") else None,
        deltanet_bridges=m_purekl if arm_cfg.mode in ("vaultkv_rls_mbridge", "vaultkv_unified") else None,
    ) as sess:
        for sess_turns in sessions_data:
            sess.reset(capture_sys_len=sys_len)
            planted: list[tuple[str, str]] = []
            for cyc_i, (turn_ids, tag, code) in enumerate(sess_turns):
                if cyc_i == 0:
                    _ = sess.prefill(sys_ids + turn_ids, sys_len=sys_len)
                else:
                    _ = sess.prefill(turn_ids)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                _ = sess.compact(sys_len=sys_len, max_exceptions=512, decay_m=0.85)
                torch.cuda.synchronize()
                comp_ms[cyc_i].append((time.perf_counter() - t0) * 1000.0)
                planted.append((tag, code))
                snap = sess.snapshot()
                for pi, (ptag, pcode) in enumerate(planted):
                    q_ids = e04.query_turn_prompt(tok, ptag, seamless=seamless)
                    _, ans = sess.generate(q_ids, max_new_tokens=16)
                    surv_hits[cyc_i][pi] += int(pcode in ans)
                    sess.restore_snapshot(snap)
                pl = sess.prefill(cont_probe_ids)
                tgt = torch.tensor(cont_probe_ids[1:], device=device, dtype=torch.long)
                cont_ppl[cyc_i].append(math.exp(float(F.cross_entropy(pl[0, :-1].float(), tgt).item())))
                sess.restore_snapshot(snap)

    tot_h = sum(sum(r) for r in surv_hits)
    tot_q = sum(len(r) for r in surv_hits) * n_sessions
    fin_h = sum(surv_hits[-1])
    fin_q = n_cycles * n_sessions
    return {
        "cumulative": f"{tot_h}/{tot_q} ({100*tot_h/tot_q:.1f}%)",
        "cumulative_acc": round(tot_h / tot_q, 4),
        "final_cycle": f"{fin_h}/{fin_q} ({100*fin_h/fin_q:.1f}%)",
        "turn1_traj": [f"{surv_hits[c][0]}/{n_sessions}" for c in range(n_cycles)],
        "mean_compact_ms": round(sum(sum(x) for x in comp_ms) / sum(len(x) for x in comp_ms), 1),
        "ppl_by_cycle": [round(sum(x) / len(x), 3) for x in cont_ppl],
    }


def main():
    t_start = time.perf_counter()
    gpu = kv.assert_rtx_4090()
    torch.cuda.set_per_process_memory_fraction(0.95, 0)
    device = torch.device("cuda:0")
    print(f"GPU OK: {gpu}", flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16).to(device).eval()
    n_layers = len(model.model.layers)
    sal_v3 = load_salience_bridge(S_V3_CKPT, hidden_dim=int(model.config.hidden_size), n_layers=n_layers, device=device, fast_bf16=True)
    m_purekl = load_deltanet_bridges(M_PUREKL_CKPT, n_layers=n_layers, hidden_dim=int(model.config.hidden_size), n_q=int(model.config.num_attention_heads), n_kv=int(model.config.num_key_value_heads), head_dim=128, device=device, fast_bf16=True)

    # Load held-out datasets
    wt2_paras = [p.strip() for p in json.loads(WT2_TEST_JSON.read_text("utf-8")) if len(p.strip()) > 120]
    wt2_para_ids = [tok.encode(p + "\n", add_special_tokens=False) for p in wt2_paras]
    wt2_all_ids = [t for p in wt2_para_ids for t in p]
    wt2_chunks = []
    stride_t = max(1, (len(wt2_all_ids) - 16384) // 4)
    for ci in range(4):
        wt2_chunks.append(wt2_all_ids[ci * stride_t : ci * stride_t + 16384])

    riemann_chunks = e3b.load_riemann_16k_chunks(tok, n_chunks=4, chunk_len=16384)
    hotpot_cases = build_hotpot_12k_cases(tok, wt2_para_ids, n_cases=25)
    sys_txt = "<|im_start|>user\nYou are a precise research assistant. Track all exact details across this long session.\n\n"
    sys_ids = tok.encode(sys_txt, add_special_tokens=False)
    cont_probe_ids = wt2_all_ids[-600:-88]

    report: dict[str, Any] = {"run_id": "VAULTKV-E006-AM-COMPACT-4090", "model": MODEL_ID, "gpu": gpu}

    # Part 0: Short-context parity gate (`am_refit=True`, `am_use_beta=True` MUST STILL BE LITERAL 0.0!)
    sample_ids = tok.encode("The derivative of sin(x) with respect to x is cos(x). " * 30, add_special_tokens=False)[:256]
    with torch.no_grad():
        ref_l = model(torch.tensor([sample_ids], device=device), use_cache=False).logits.float()
    cfg_par = VaultKVConfig(mode="vaultkv_salience", budget=512, chunk_size=2048, am_refit=True, am_use_beta=True)
    with VaultKVSession(model, tok, cfg_par, salience_bridge=sal_v3) as sess:
        chk_l = sess.prefill(sample_ids).float()
    par_diff = float((ref_l - chk_l).abs().max().item())
    report["short_ctx_parity"] = par_diff
    print(f"[PART 0] Short-ctx parity with am_refit=True, am_use_beta=True: diff={par_diff}", flush=True)
    assert par_diff == 0.0, f"Parity violated: {par_diff}"

    # Part 1: Direct 32x Single-Shot `/compact` (`budget=16384` during prefill -> `/compact -> 512`!)
    # AM sees ALL 14,336 tokens at compaction time (true 28x-32x Attention Matching)!
    print("\n=== PART 1: Direct Single-Shot 16K -> 512 /compact (WT2, Unseen Riemann-8K Lean-4, Unseen HotpotQA-12K) ===", flush=True)
    direct_arms = [
        ("plain_compact",        VaultKVConfig(mode="vaultkv_salience", budget=16384, chunk_size=2048, am_refit=False)),
        ("am_cv_orig_lam0.01",   VaultKVConfig(mode="vaultkv_salience", budget=16384, chunk_size=2048, am_refit=True, am_ridge=0.01, am_use_beta=False, am_frame="orig")),
        ("am_cv_orig_lam0.1",    VaultKVConfig(mode="vaultkv_salience", budget=16384, chunk_size=2048, am_refit=True, am_ridge=0.10, am_use_beta=False, am_frame="orig")),
        ("am_cv_orig_lam1.0",    VaultKVConfig(mode="vaultkv_salience", budget=16384, chunk_size=2048, am_refit=True, am_ridge=1.00, am_use_beta=False, am_frame="orig")),
        ("am_cv_restamp_lam0.1", VaultKVConfig(mode="vaultkv_salience", budget=16384, chunk_size=2048, am_refit=True, am_ridge=0.10, am_use_beta=False, am_frame="restamped")),
        ("am_beta_cv_lam0.1",    VaultKVConfig(mode="vaultkv_salience", budget=16384, chunk_size=2048, am_refit=True, am_ridge=0.10, am_use_beta=True,  am_frame="orig")),
        ("am_beta_restamp_0.1",  VaultKVConfig(mode="vaultkv_salience", budget=16384, chunk_size=2048, am_refit=True, am_ridge=0.10, am_use_beta=True,  am_frame="restamped")),
    ]
    p1: dict[str, Any] = {}
    best_arm_name = "plain_compact"
    best_arm_cfg = direct_arms[0][1]
    best_ppl_sum = float("inf")

    for name, cfg in direct_arms:
        wt_r = eval_direct_compact_ppl(model, tok, sal_v3, m_purekl, wt2_chunks, sys_ids, cfg, device, max_exc=512, cont_len=2048)
        rm_r = eval_direct_compact_ppl(model, tok, sal_v3, m_purekl, riemann_chunks, sys_ids, cfg, device, max_exc=512, cont_len=2048)
        hp_r = eval_direct_compact_hotpot(model, tok, sal_v3, m_purekl, hotpot_cases, cfg, max_exc=512)
        p1[name] = {"wt2_16k_to_512": wt_r, "riemann_16k_to_512": rm_r, "hotpot_12k_to_512": hp_r}
        print(
            f"  [{name:20s}] WT2={wt_r['ppl']:6.3f} | Riemann={rm_r['ppl']:6.3f} | "
            f"Hotpot={hp_r['hits']:2d}/25 ({hp_r['pct']:4.1f}%) | compact={wt_r['mean_compact_ms']:5.1f}ms",
            flush=True,
        )
        if name != "plain_compact" and (wt_r["ppl"] + rm_r["ppl"]) < best_ppl_sum:
            best_ppl_sum = wt_r["ppl"] + rm_r["ppl"]
            best_arm_name = name
            best_arm_cfg = cfg
        report["part1_direct_16k_to_512"] = p1
        RESULTS_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"  --> Best AM arm on Direct 16K->512 PPL: {best_arm_name}", flush=True)

    # Part 2: Multi-Cycle Over-Time `/compact -> 512` Endurance (`4x16K=64K` brk/seam & `8x16K=128K` seam)
    # Streaming bounded vault (`budget=1024`) AND wider vault (`budget=2048`) to see exact AM refit impact!
    print(f"\n=== PART 2: Multi-Cycle Over-Time /compact Endurance (plain vs {best_arm_name}) ===", flush=True)
    p2: dict[str, Any] = {}
    ot_arms = [
        ("salience_plain_b1024",  VaultKVConfig(mode="vaultkv_salience", budget=1024, chunk_size=2048, am_refit=False)),
        ("salience_am_b1024",     VaultKVConfig(mode="vaultkv_salience", budget=1024, chunk_size=2048, am_refit=True, am_ridge=best_arm_cfg.am_ridge, am_use_beta=best_arm_cfg.am_use_beta, am_frame=best_arm_cfg.am_frame)),
        ("unified_plain_b1024",   VaultKVConfig(mode="vaultkv_unified",  budget=1024, chunk_size=2048, am_refit=False)),
        ("unified_am_b1024",      VaultKVConfig(mode="vaultkv_unified",  budget=1024, chunk_size=2048, am_refit=True, am_ridge=best_arm_cfg.am_ridge, am_use_beta=best_arm_cfg.am_use_beta, am_frame=best_arm_cfg.am_frame)),
    ]
    for suite_name, n_sess, n_cyc, seam, s_off in [
        ("4x16k_brk",  3, 4, False, 64000),
        ("4x16k_seam", 3, 4, True,  65000),
        ("8x16k_seam", 2, 8, True,  129000),
    ]:
        p2[suite_name] = {}
        for aname, acfg in ot_arms:
            r = eval_multicycle_endurance(model, tok, sal_v3, m_purekl, wt2_para_ids, cont_probe_ids, sys_ids, n_sess, n_cyc, seam, acfg, device, s_off)
            p2[suite_name][aname] = r
            print(
                f"  [{suite_name:10s} {aname:20s}] cum={r['cumulative']:14s} | fin={r['final_cycle']:13s} | "
                f"T1={r['turn1_traj']} | comp={r['mean_compact_ms']:5.1f}ms | ppl={r['ppl_by_cycle'][0]}->{r['ppl_by_cycle'][-1]}",
                flush=True,
            )
        report["part2_multicycle_endurance"] = p2
        RESULTS_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    report["best_am_arm"] = best_arm_name
    report["elapsed_s"] = round(time.perf_counter() - t_start, 1)
    RESULTS_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nDONE_VAULTKV_E006 in {report['elapsed_s']}s -> {RESULTS_PATH}", flush=True)


if __name__ == "__main__":
    main()
