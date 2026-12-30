#!/usr/bin/env python3
"""VAULTKV-E004B: Logit-Space Aging Ablation (`score_age_penalty`) to Cure Multi-Cycle Vault Fossilization.

Diagnoses exact score distribution of compacted tokens across cycles and evaluates shift-invariant
logit-space aging (`score_age_penalty` subtracted per `/compact`) on the EXACT same `4x16K (64K)` seamless
and `8x16K (128K)` bracketed + seamless multi-cycle sessions from VAULTKV-E004, merging results into
`results/VAULTKV-E004-SPEED-SCALE-OVERTIME-4090.json`.
"""
from __future__ import annotations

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
import vaultkv_e004_speed_scale_overtime_4090 as e4

RESULTS_PATH = ROOT / "results" / "VAULTKV-E004-SPEED-SCALE-OVERTIME-4090.json"


def main() -> int:
    t0 = time.perf_counter()
    gpu = kv.assert_rtx_4090()
    device = torch.device("cuda:0")
    torch.cuda.set_per_process_memory_fraction(0.95, 0)

    tok = AutoTokenizer.from_pretrained(e4.MODEL_ID, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        e4.MODEL_ID, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    ).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    sal_v3 = load_salience_bridge(e4.S_V3_CKPT, model.config.hidden_size, model.config.num_hidden_layers, device, fast_bf16=True)
    m_purekl = load_deltanet_bridges(
        e4.M_PUREKL_CKPT,
        n_layers=model.config.num_hidden_layers,
        hidden_dim=model.config.hidden_size,
        n_q=model.config.num_attention_heads,
        n_kv=model.config.num_key_value_heads,
        head_dim=model.config.head_dim,
        device=device,
        fast_bf16=True,
    )

    wt2_test_paras = [p.strip() for p in json.loads(e4.WT2_TEST_JSON.read_text("utf-8")) if len(p.strip()) > 120]
    wt2_test_para_ids = [tok.encode(p + "\n", add_special_tokens=False) for p in wt2_test_paras]
    wt2_test_all_ids = [t for p in wt2_test_para_ids for t in p]
    cont_probe_ids = wt2_test_all_ids[-600:-88]

    sys_txt = "<|im_start|>user\nYou are a precise research assistant. Track all exact project and sector access codes across this long multi-turn session.\n\n"
    sys_ids = tok.encode(sys_txt, add_special_tokens=False)
    sys_len = len(sys_ids)

    def eval_aged(n_sessions: int, n_cycles: int, seamless: bool, seed_offset: int, age_penalty: float, use_m: bool) -> dict[str, Any]:
        loc_rng = random.Random(e4.SEED + seed_offset)
        sessions_data = [
            [e4.build_turn_chunk(loc_rng, wt2_test_para_ids, tok, c + 1, target_tokens=16000, seamless=seamless) for c in range(n_cycles)]
            for _ in range(n_sessions)
        ]
        surv_hits = [[0 for _ in range(c + 1)] for c in range(n_cycles)]
        score_stats = []
        ppl_by_c = [[] for _ in range(n_cycles)]
        mode = "vaultkv_unified" if use_m else "vaultkv_salience"
        cfg = VaultKVConfig(mode=mode, budget=1024, chunk_size=2048)
        with VaultKVSession(model, tok, cfg, salience_bridge=sal_v3, deltanet_bridges=(m_purekl if use_m else None)) as sess:
            for si, sess_turns in enumerate(sessions_data):
                sess.reset(capture_sys_len=sys_len)
                planted: list[tuple[str, str]] = []
                for cyc_i, (turn_ids, tag, code) in enumerate(sess_turns):
                    if cyc_i == 0:
                        _ = sess.prefill(sys_ids + turn_ids, sys_len=sys_len)
                    else:
                        _ = sess.prefill(turn_ids)
                    _ = sess.compact(sys_len=sys_len, max_exceptions=512, decay_m=0.85, score_age_penalty=age_penalty)
                    if si == 0:
                        sc = sess.score_eff[sys_len:]
                        score_stats.append({
                            "cycle": cyc_i + 1,
                            "min": round(float(sc.min().item()), 3),
                            "med": round(float(sc.median().item()), 3),
                            "max": round(float(sc.max().item()), 3),
                        })
                    planted.append((tag, code))
                    snap = sess.snapshot()
                    for pi, (ptag, pcode) in enumerate(planted):
                        q_ids = e4.query_turn_prompt(tok, ptag, seamless=seamless)
                        _, ans = sess.generate(q_ids, max_new_tokens=16)
                        surv_hits[cyc_i][pi] += int(pcode in ans)
                        sess.restore_snapshot(snap)
                    pl = sess.prefill(cont_probe_ids)
                    tgt = torch.tensor(cont_probe_ids[1:], device=device, dtype=torch.long)
                    ppl_by_c[cyc_i].append(math.exp(float(F.cross_entropy(pl[0, :-1].float(), tgt).item())))
                    sess.restore_snapshot(snap)

        tot_h = sum(sum(r) for r in surv_hits)
        tot_q = sum(len(r) for r in surv_hits) * n_sessions
        fin_h = sum(surv_hits[-1])
        fin_q = n_cycles * n_sessions
        t1 = [f"{surv_hits[c][0]}/{n_sessions}" for c in range(n_cycles)]
        res = {
            "mode": mode,
            "score_age_penalty": age_penalty,
            "cumulative_hits": tot_h,
            "cumulative_total": tot_q,
            "cumulative_acc": round(tot_h / tot_q, 4),
            "final_cycle_hits": fin_h,
            "final_cycle_total": fin_q,
            "final_cycle_acc": round(fin_h / fin_q, 4),
            "turn1_survival_by_cycle": t1,
            "survival_matrix": [[f"{h}/{n_sessions}" for h in row] for row in surv_hits],
            "mean_post_compact_ppl_by_cycle": [round(sum(x) / len(x), 3) for x in ppl_by_c],
            "kept_score_stats_s0": score_stats,
        }
        print(
            f"  [AGED pen={age_penalty:.2f} {n_cycles}x16K {'seam' if seamless else 'brk ':4s} {mode:16s}] "
            f"cum={tot_h:2d}/{tot_q:2d} ({100*tot_h/tot_q:5.1f}%) | final={fin_h:2d}/{fin_q:2d} ({100*fin_h/fin_q:5.1f}%) | "
            f"T1={t1} | final_row={res['survival_matrix'][-1]}",
            flush=True,
        )
        return res

    print("\n=== PART 2C: Logit-Space Aging Ablation (Curing Multi-Cycle Vault Fossilization!) ===", flush=True)
    aging_res: dict[str, Any] = {}
    # First inspect score range + test penalty 0.50 & 1.00 on 4x16K seamless (fast salience) then 8x16K unified!
    for pen in (0.50, 1.00):
        aging_res[f"4x16k_seam_salience_pen{pen:.2f}"] = eval_aged(3, 4, seamless=True, seed_offset=64200, age_penalty=pen, use_m=False)
    best_pen = max((0.50, 1.00), key=lambda p: aging_res[f"4x16k_seam_salience_pen{p:.2f}"]["cumulative_acc"])
    print(f"  -> Selected best score_age_penalty={best_pen:.2f} for 8x16K (128K) unified & salience endurance!", flush=True)
    aging_res[f"4x16k_seam_unified_pen{best_pen:.2f}"] = eval_aged(3, 4, seamless=True, seed_offset=64200, age_penalty=best_pen, use_m=True)
    aging_res[f"8x16k_brk_unified_pen{best_pen:.2f}"] = eval_aged(2, 8, seamless=False, seed_offset=128100, age_penalty=best_pen, use_m=True)
    aging_res[f"8x16k_seam_unified_pen{best_pen:.2f}"] = eval_aged(2, 8, seamless=True, seed_offset=128200, age_penalty=best_pen, use_m=True)
    aging_res[f"8x16k_brk_salience_pen{best_pen:.2f}"] = eval_aged(2, 8, seamless=False, seed_offset=128100, age_penalty=best_pen, use_m=False)
    aging_res[f"8x16k_seam_salience_pen{best_pen:.2f}"] = eval_aged(2, 8, seamless=True, seed_offset=128200, age_penalty=best_pen, use_m=False)
    aging_res["selected_best_penalty"] = best_pen
    aging_res["elapsed_s"] = round(time.perf_counter() - t0, 1)

    report = json.loads(RESULTS_PATH.read_text("utf-8"))
    report["part2c_overtime_aging_ablation"] = aging_res
    RESULTS_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nDONE_VAULTKV_E004B_AGING in {aging_res['elapsed_s']}s -> {RESULTS_PATH}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
