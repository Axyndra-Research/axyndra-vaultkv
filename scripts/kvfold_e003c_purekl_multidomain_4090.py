#!/usr/bin/env python3
"""KVFOLD-E003C-PUREKL-MULTIDOMAIN-4090: Clean Paper-Grade Unified Checkpoint.

Eliminates BOTH honest limitations flagged by our E003B audit on 100% frozen Qwen/Qwen3-4B:
  1. Phase 1 — Multi-Domain PrefillSalienceBridge (S_theta v3, ~1.05 MB BF16):
       180 strictly disjoint 4K teacher-attention docs:
         * 60 wikitext2_train contiguous prose LM docs
         * 30 Python 3.12 stdlib real source code LM docs (multi-KB .py files!)
         * 20 expanded_rlvr_pool_v1 math/logic/MBPP stream LM docs (ZERO Riemann-8K!)
         * 35 multi-paragraph WT2-train QA docs (ZERO HotpotQA / WT2-test!)
         * 35 single-sentence 12-domain prose QA docs (ZERO eval template words!)
       Includes mild L2 regularization on s_learned + rls_skip >= 0.90 anchor so OOD formal domains stay well-calibrated.
  2. Phase 2 — 100% Pure-KL Zero-CE (ce_weight = 0.0!) Multi-Domain E2E Polish of DeltaNetBridge (M_theta_purekl, ~15.65 MB):
       Warm-starts from ZERO-CE E002B M_theta (zero contamination from E003A's 0.15*CE!).
       64 disjoint 4K docs (56 train / 8 val): 32 WT2-train + 20 Python stdlib code + 12 expanded_rlvr math/logic.
       Optimizes STRICTLY full-vocab top-64 frozen full_kv teacher KL (ce_weight=0.0 -> mathematically impossible to
       domain-adapt below full_kv!). Checkpoint selected strictly by lowest pure val_KL.
  3. Phase 3 — Complete Reviewer-Proof Held-Out Evaluation Suite (identical EVAL_SEED=20261227!):
       * Exact 0.0 short-context parity (prefill + 16 decode <= 512)
       * Cross-Doc M_h Swap confound check on WT2_16K (b=819 & b=1638)
       * Pure Out-of-Domain 16K PPL on unseen Riemann-8K Lean-4 Math (b=819 & b=1638)
       * 4x16K WT2-test PPL + 16K Bracketed & Seamless Prose NIAH (5% & 10%, n=15 each)
       * Completely Unseen HotpotQA-Long 12K (10% b=1228, n=25)
       * 12K->512 Hard /compact (30 queries) + 32K->512 Extreme /compact (15 queries) + 40K (2.56% KV) NIAH!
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
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kvfold_e001_stage1_probe_4090 as kv
import kvfold_e002a_salience_bridge_4090 as e2a
import kvfold_e002b_deltanet_bridge_4090 as e2b
import kvfold_e003a_unified_e2e_4090 as e3a
import kvfold_e003b_audit_scale_transfer_4090 as e3b

e2b.GDN_BLOCK = 256

ROOT = Path(__file__).resolve().parents[1]
E002B_CKPT = ROOT / "checkpoints" / "kvfold_e002b_deltanet_bridge.pt"
S_V3_CKPT = ROOT / "checkpoints" / "kvfold_e003c_salience_v3.pt"
M_PUREKL_CKPT = ROOT / "checkpoints" / "kvfold_e003c_deltanet_purekl.pt"
RESULTS_PATH = ROOT / "results" / "KVFOLD-E003C-PUREKL-MULTIDOMAIN-4090.json"

WT2_TRAIN_JSON = Path(os.environ.get("VAULTKV_DATA_DIR", str(Path(__file__).resolve().parents[1] / "data"))) / "wikitext2_train_paragraphs.json"
WT2_TEST_JSON = Path(os.environ.get("VAULTKV_DATA_DIR", str(Path(__file__).resolve().parents[1] / "data"))) / "wikitext2_test_paragraphs.json"
HOTPOT_VAL_JSON = Path(os.environ.get("VAULTKV_DATA_DIR", str(Path(__file__).resolve().parents[1] / "data"))) / "hotpotqa_val50.json"
RLVR_POOL_JSON = Path(os.environ.get("VAULTKV_DATA_DIR", str(Path(__file__).resolve().parents[1] / "data"))) / "expanded_rlvr_pool_v1.json"
MODEL_ID = "Qwen/Qwen3-4B"

TRAIN_SEED = 20261230
EVAL_SEED = kv.SEED
CHUNK_SIZE = 512


def build_stdlib_python_stream(tok: Any, rng: random.Random) -> list[list[int]]:
    """Loads real contiguous multi-KB Python 3.12 stdlib source files (100% disjoint from Riemann-8K Lean-4!)."""
    stdlib_dir = Path(os.path.dirname(os.__file__))
    py_files = [p for p in sorted(stdlib_dir.glob("*.py")) if p.stat().st_size >= 10_000]
    rng.shuffle(py_files)
    docs: list[list[int]] = []
    for p in py_files:
        try:
            txt = p.read_text("utf-8", errors="ignore")
        except Exception:
            continue
        ids = tok.encode(txt, add_special_tokens=False)
        if len(ids) >= 4200:
            docs.append(ids)
    assert len(docs) >= 35, f"Expected >= 35 large stdlib .py files, got {len(docs)}"
    return docs


def build_rlvr_math_logic_stream(tok: Any, rng: random.Random) -> list[int]:
    """Builds a contiguous token stream from expanded_rlvr_pool_v1 (MATH/GSM8K/MBPP/Logic; ZERO Riemann-8K!)."""
    rows = json.loads(RLVR_POOL_JSON.read_text("utf-8"))
    rng.shuffle(rows)
    stream: list[int] = []
    for r in rows:
        dom = r.get("domain", "")
        prob = r.get("raw_problem") or r.get("prompt_user") or ""
        gold = r.get("gold") or ""
        txt = f"### Domain: {dom}\nProblem:\n{prob}\nAnswer:\n{gold}\n\n"
        stream.extend(tok.encode(txt, add_special_tokens=False))
        if len(stream) >= 260_000:
            break
    assert len(stream) >= 200_000
    return stream


def sample_code_lm(rng: random.Random, py_docs: list[list[int]], ctx_len: int = 3072, fut_len: int = 512) -> tuple[list[int], list[int]]:
    need = ctx_len + fut_len
    ids = rng.choice(py_docs)
    off = rng.randint(0, max(0, len(ids) - need - 1))
    seg = ids[off : off + need]
    return seg[:ctx_len], seg[ctx_len:]


def sample_stream_lm(rng: random.Random, stream: list[int], ctx_len: int = 3072, fut_len: int = 512) -> tuple[list[int], list[int]]:
    need = ctx_len + fut_len
    off = rng.randint(0, len(stream) - need - 1)
    seg = stream[off : off + need]
    return seg[:ctx_len], seg[ctx_len:]


@torch.no_grad()
def eval_cross_doc_swap(
    model: AutoModelForCausalLM,
    ctrl: e2b.DualBridgeKVFoldController,
    wt2_chunks: list[list[int]],
    bud: int,
    device: torch.device,
) -> dict[str, float]:
    """Cross-Doc M_h Swap & Zero-M Control on WT2_16K to verify zero domain-adaptation confound."""
    saved_ms: list[list[torch.Tensor]] = []
    nll_same, nll_tok = 0.0, 0
    for seg in wt2_chunks:
        ctrl.configure("kvfold_rls_mbridge", budget=bud, gamma=0.995)
        p_ids = torch.tensor([seg[:16128]], device=device)
        t_ids = torch.tensor([seg[16128:16384]], device=device)
        _ = kv.stream_prefill(model, ctrl, p_ids, chunk=CHUNK_SIZE)
        saved_ms.append([st.M.detach().clone() for st in ctrl.states])
        tl = kv.stream_prefill(model, ctrl, t_ids, chunk=256, base_pos=16128)
        nll_same += float(F.cross_entropy(tl[0, :-1].float(), t_ids[0, 1:], reduction="sum").item())
        nll_tok += int(t_ids[0, 1:].numel())

    nll_wrong, nll_zero = 0.0, 0.0
    for ci, seg in enumerate(wt2_chunks):
        wrong_ms = saved_ms[(ci + 1) % len(wt2_chunks)]
        for kind in ("wrong", "zero"):
            ctrl.configure("kvfold_rls_mbridge", budget=bud, gamma=0.995)
            p_ids = torch.tensor([seg[:16128]], device=device)
            t_ids = torch.tensor([seg[16128:16384]], device=device)
            _ = kv.stream_prefill(model, ctrl, p_ids, chunk=CHUNK_SIZE)
            for li, st in enumerate(ctrl.states):
                if kind == "wrong":
                    st.M.copy_(wrong_ms[li])
                else:
                    st.M.zero_()
            tl = kv.stream_prefill(model, ctrl, t_ids, chunk=256, base_pos=16128)
            lv = float(F.cross_entropy(tl[0, :-1].float(), t_ids[0, 1:], reduction="sum").item())
            if kind == "wrong":
                nll_wrong += lv
            else:
                nll_zero += lv

    p_same = round(math.exp(nll_same / nll_tok), 3)
    p_wrong = round(math.exp(nll_wrong / nll_tok), 3)
    p_zero = round(math.exp(nll_zero / nll_tok), 3)
    return {
        "same_doc_ppl": p_same,
        "wrong_doc_ppl": p_wrong,
        "zero_M_ppl": p_zero,
        "causal_memory_gain_ppl": round(p_wrong - p_same, 3),
    }


def main() -> int:
    t_all = time.perf_counter()
    random.seed(TRAIN_SEED)
    torch.manual_seed(TRAIN_SEED)
    torch.cuda.manual_seed_all(TRAIN_SEED)
    gpu = kv.assert_rtx_4090()
    device = torch.device("cuda:0")
    fwd_err, bwd_err = e2b.verify_gdn_forward_and_backward(device)
    print(f"GPU OK: {gpu} | GDN_BLOCK={e2b.GDN_BLOCK} exactness fwd={fwd_err:.2e} bwd={bwd_err:.2e}", flush=True)

    report: dict[str, Any] = {
        "run_id": "KVFOLD-E003C-PUREKL-MULTIDOMAIN-4090",
        "model": MODEL_ID,
        "gpu": gpu,
        "ce_weight": 0.0,
        "kl_topk": 64,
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

    tr_rng = random.Random(TRAIN_SEED)
    wt2_train_paras = [p.strip() for p in json.loads(WT2_TRAIN_JSON.read_text("utf-8")) if len(p.strip()) > 120]
    wt2_train_para_ids = [tok.encode(p + "\n", add_special_tokens=False) for p in wt2_train_paras]
    wt2_train_stream = [t for p in wt2_train_para_ids for t in p]

    wt2_test_paras = [p.strip() for p in json.loads(WT2_TEST_JSON.read_text("utf-8")) if len(p.strip()) > 120]
    wt2_test_para_ids = [tok.encode(p + "\n", add_special_tokens=False) for p in wt2_test_paras]
    wt2_test_all_ids = [t for p in wt2_test_para_ids for t in p]

    py_docs = build_stdlib_python_stream(tok, tr_rng)
    rlvr_stream = build_rlvr_math_logic_stream(tok, tr_rng)
    print(f"Disjoint train pools ready: WT2={len(wt2_train_stream):,} tok | PyStdlib={len(py_docs)} files | RLVR={len(rlvr_stream):,} tok", flush=True)

    # =========================================================================
    # PHASE 1: Multi-Domain PrefillSalienceBridge (S_theta v3)
    # =========================================================================
    t_p1 = time.perf_counter()
    salience_v3 = e2a.PrefillSalienceBridge(model.config.hidden_size, model.config.num_hidden_layers).to(device)
    ctrl_ext = kv.KVFoldController(model)

    N_PROSE, N_CODE, N_MATH, N_MP, N_SQ = 60, 30, 20, 35, 35
    dataset: list[dict[str, Any]] = []
    print(f"\n[PHASE 1] Extracting {N_PROSE+N_CODE+N_MATH+N_MP+N_SQ} multi-domain 4K teacher-attention samples...", flush=True)
    for i in range(N_PROSE):
        ctx_ids, fut_ids = e2a.build_lm_continuation_example(tr_rng, wt2_train_stream, ctx_len=3072, fut_len=512)
        h35, z_rls, tgt = e2a.extract_teacher_sample(model, ctrl_ext, ctx_ids, fut_ids, device, exclude_tail=384)
        dataset.append({"kind": "lm_prose", "h35": h35, "z_rls": z_rls, "tgt": tgt, "span": None})
        if (i + 1) % 20 == 0:
            print(f"  LM-Prose {i+1:2d}/{N_PROSE} ({time.perf_counter()-t_p1:.1f}s)", flush=True)
    for i in range(N_CODE):
        ctx_ids, fut_ids = sample_code_lm(tr_rng, py_docs, ctx_len=3072, fut_len=512)
        h35, z_rls, tgt = e2a.extract_teacher_sample(model, ctrl_ext, ctx_ids, fut_ids, device, exclude_tail=384)
        dataset.append({"kind": "lm_code", "h35": h35, "z_rls": z_rls, "tgt": tgt, "span": None})
        if (i + 1) % 15 == 0:
            print(f"  LM-Code  {i+1:2d}/{N_CODE} ({time.perf_counter()-t_p1:.1f}s)", flush=True)
    for i in range(N_MATH):
        ctx_ids, fut_ids = sample_stream_lm(tr_rng, rlvr_stream, ctx_len=3072, fut_len=512)
        h35, z_rls, tgt = e2a.extract_teacher_sample(model, ctrl_ext, ctx_ids, fut_ids, device, exclude_tail=384)
        dataset.append({"kind": "lm_math", "h35": h35, "z_rls": z_rls, "tgt": tgt, "span": None})
        if (i + 1) % 10 == 0:
            print(f"  LM-Math  {i+1:2d}/{N_MATH} ({time.perf_counter()-t_p1:.1f}s)", flush=True)
    for i in range(N_MP):
        ctx_ids, q_ids, span = e3a.build_multiparagraph_wt2_qa(tr_rng, wt2_train_paras, wt2_train_para_ids, tok, ctx_len=3400)
        h35, z_rls, tgt = e2a.extract_teacher_sample(model, ctrl_ext, ctx_ids, q_ids, device, exclude_tail=0)
        dataset.append({"kind": "mp", "h35": h35, "z_rls": z_rls, "tgt": tgt, "span": span})
        if (i + 1) % 15 == 0 or i + 1 == N_MP:
            print(f"  MP-QA    {i+1:2d}/{N_MP} ({time.perf_counter()-t_p1:.1f}s)", flush=True)
    for i in range(N_SQ):
        ctx_ids, q_ids, span = e2a.build_disjoint_qa_example(tr_rng, wt2_train_para_ids, tok, ctx_len=3400)
        h35, z_rls, tgt = e2a.extract_teacher_sample(model, ctrl_ext, ctx_ids, q_ids, device, exclude_tail=0)
        dataset.append({"kind": "sq", "h35": h35, "z_rls": z_rls, "tgt": tgt, "span": span})
        if (i + 1) % 15 == 0 or i + 1 == N_SQ:
            print(f"  SQ-QA    {i+1:2d}/{N_SQ} ({time.perf_counter()-t_p1:.1f}s)", flush=True)

    # Stratified split
    by_k = {k: [d for d in dataset if d["kind"] == k] for k in ("lm_prose", "lm_code", "lm_math", "mp", "sq")}
    train_s = by_k["lm_prose"][:52] + by_k["lm_code"][:26] + by_k["lm_math"][:17] + by_k["mp"][:30] + by_k["sq"][:30]
    val_s = by_k["lm_prose"][52:] + by_k["lm_code"][26:] + by_k["lm_math"][17:] + by_k["mp"][30:] + by_k["sq"][30:]

    t_s_tr = time.perf_counter()
    opt_s = torch.optim.AdamW(salience_v3.parameters(), lr=1.1e-3, weight_decay=2.5e-2)
    n_ep_s = 16
    sched_s = torch.optim.lr_scheduler.CosineAnnealingLR(opt_s, T_max=n_ep_s * len(train_s))
    kind_w = {"lm_prose": 1.30, "lm_code": 1.45, "lm_math": 1.45, "mp": 1.15, "sq": 0.90}

    best_s_metric = -1.0
    best_s_state = None
    s_train_log = []
    for ep in range(n_ep_s):
        salience_v3.train()
        tr_rng.shuffle(train_s)
        tr_l = 0.0
        for item in train_s:
            h35 = item["h35"].to(device=device, dtype=torch.float32)
            z = item["z_rls"].to(device=device, dtype=torch.float32)
            tgt = item["tgt"].to(device)
            pred = salience_v3(h35, z)
            s_learned = pred - salience_v3.rls_skip * z.mean(dim=-1)
            p, y = pred[16:], tgt[16:]
            y = y / y.sum().clamp(min=1e-8)
            loss_kl = F.kl_div(F.log_softmax(p, dim=0), y, reduction="sum")
            k_top = max(8, int(0.05 * y.numel()))
            thr = torch.topk(y, k=k_top).values[-1]
            loss_bce = F.binary_cross_entropy_with_logits(p, (y >= thr).float(), pos_weight=torch.tensor(10.0, device=device))
            # Mild calibration anchor: keep rls_skip >= 0.90 & bound s_learned magnitude for OOD formal syntax!
            reg = 0.15 * F.relu(0.90 - salience_v3.rls_skip).pow(2) + 0.005 * s_learned.pow(2).mean()
            loss = kind_w[item["kind"]] * (loss_kl + 0.30 * loss_bce) + reg
            opt_s.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(salience_v3.parameters(), 1.0)
            opt_s.step()
            sched_s.step()
            tr_l += float(loss.item())

        salience_v3.eval()
        v_pr, v_cm, v_mp, v_sq = [], [], [], []
        with torch.no_grad():
            for item in val_s:
                pred = salience_v3(item["h35"].to(device=device, dtype=torch.float32), item["z_rls"].to(device=device, dtype=torch.float32))
                y = item["tgt"].to(device)[16:]
                y = y / y.sum().clamp(min=1e-8)
                k5 = max(8, int(0.05 * y.numel()))
                ret = float(y[torch.topk(pred[16:], k=k5).indices].sum().item())
                if item["kind"] == "lm_prose":
                    v_pr.append(ret)
                elif item["kind"] in ("lm_code", "lm_math"):
                    v_cm.append(ret)
                elif item["kind"] == "mp":
                    v_mp.append(ret)
                else:
                    fa, fb = item["span"]
                    sm = kv.bandpass_dilate_1d(pred, avg_k=9, dil_k=7)
                    kept = set((16 + torch.topk(sm[16:], k=k5).indices).tolist())
                    v_sq.append(len(set(range(fa, fb)) & kept) / max(1, fb - fa))
        m_pr = sum(v_pr) / len(v_pr)
        m_cm = sum(v_cm) / len(v_cm)
        m_mp = sum(v_mp) / len(v_mp)
        m_sq = sum(v_sq) / len(v_sq)
        score = m_pr + 1.2 * m_cm + m_mp + 0.8 * m_sq
        if score > best_s_metric:
            best_s_metric = score
            best_s_state = {k: v.detach().cpu().clone() for k, v in salience_v3.state_dict().items()}
        if (ep + 1) in (1, 4, 8, 12, 16):
            rec = {
                "ep": ep + 1, "tr_loss": round(tr_l / len(train_s), 4),
                "val_prose5": round(m_pr, 4), "val_codemath5": round(m_cm, 4),
                "val_mp5": round(m_mp, 4), "val_sq_cov5": round(m_sq, 4),
                "rls_skip": round(float(salience_v3.rls_skip.item()), 4),
            }
            s_train_log.append(rec)
            print(f"  [S_v3 ep {ep+1:2d}/{n_ep_s}] {rec}", flush=True)

    assert best_s_state is not None
    salience_v3.load_state_dict(best_s_state)
    salience_v3.eval()
    for p in salience_v3.parameters():
        p.requires_grad_(False)
    torch.save({"state_dict": best_s_state, "train_log": s_train_log}, S_V3_CKPT)
    report["s_v3_train_log"] = s_train_log
    save_ckpt("after_phase1_s_v3")
    print(f"[PHASE 1 DONE] Saved S_theta v3 ({time.perf_counter()-t_s_tr:.1f}s train) -> {S_V3_CKPT}", flush=True)
    del dataset, by_k, train_s, val_s

    # =========================================================================
    # PHASE 2: 100% Pure-KL Zero-CE (ce_weight = 0.0!) Multi-Domain E2E Polish
    # =========================================================================
    t_p2 = time.perf_counter()
    mem_bridges = nn.ModuleList([
        e2b.DeltaNetBridgeLayer(
            hidden_dim=model.config.hidden_size,
            n_q=model.config.num_attention_heads,
            n_kv=model.config.num_key_value_heads,
            head_dim=model.config.head_dim,
            rank=16,
        )
        for _ in range(model.config.num_hidden_layers)
    ]).to(device)
    # Strictly warm-start from ZERO-CE E002B M_theta (zero E003A CE contamination!)
    mem_bridges.load_state_dict(torch.load(E002B_CKPT, map_location=device, weights_only=True)["state_dict"])
    print(f"\n[PHASE 2] Warm-started M_theta from ZERO-CE {E002B_CKPT}", flush=True)

    # 64 disjoint 4K docs (56 train / 8 val): 32 WT2-train + 20 Python stdlib code + 12 RLVR math/logic
    DOC_LEN = 4096
    e2e_raw_docs: list[tuple[str, list[int]]] = []
    stride_w = (len(wt2_train_stream) - DOC_LEN) // 32
    for i in range(32):
        e2e_raw_docs.append(("prose", wt2_train_stream[i * stride_w : i * stride_w + DOC_LEN]))
    for i in range(20):
        ids = py_docs[i % len(py_docs)]
        off = tr_rng.randint(0, max(0, len(ids) - DOC_LEN - 1))
        e2e_raw_docs.append(("code", ids[off : off + DOC_LEN]))
    stride_r = (len(rlvr_stream) - DOC_LEN) // 12
    for i in range(12):
        e2e_raw_docs.append(("math", rlvr_stream[i * stride_r : i * stride_r + DOC_LEN]))
    tr_rng.shuffle(e2e_raw_docs)

    print(f"[PHASE 2] Caching full_kv top-64 teacher logits + RLS/S_v3 scores for {len(e2e_raw_docs)} multi-domain 4K docs...", flush=True)
    e2e_cache: list[dict[str, Any]] = []
    with torch.no_grad():
        for di, (dom_k, doc_ids) in enumerate(e2e_raw_docs):
            inp = torch.tensor([doc_ids], device=device)
            captured_h35: list[torch.Tensor] = []
            def h_hook(mod, i, o):
                t = o[0] if isinstance(o, tuple) else o
                captured_h35.append(t[0].detach().float())
            hh = model.model.layers[-1].register_forward_hook(h_hook)
            ctrl_ext.configure("full_kv", budget=25000, gamma=0.995)
            top_v_chunks, top_i_chunks = [], []
            z_mat = torch.zeros((DOC_LEN, ctrl_ext.n_layers), device=device, dtype=torch.float32)
            for s in range(0, DOC_LEN, CHUNK_SIZE):
                e = min(DOC_LEN, s + CHUNK_SIZE)
                ctrl_ext.cur_base_pos = s
                cp = torch.arange(s, e, device=device, dtype=torch.long)
                lg = model(input_ids=inp[:, s:e], cache_position=cp, use_cache=False).logits[0]
                tv, ti = torch.topk(lg, k=64, dim=-1)
                top_v_chunks.append(tv.to(torch.float16).cpu())
                top_i_chunks.append(ti.to(torch.int32).cpu())
                for li, st in enumerate(ctrl_ext.states):
                    z_mat[s:e, li] = st.update_rls_and_score(st.k_pre[:, :, s:e, :])
            ctrl_ext.cur_base_pos = None
            hh.remove()
            h35_doc = torch.cat(captured_h35, dim=0)
            e2e_cache.append({
                "dom": dom_k,
                "ids": doc_ids,
                "top_v": torch.cat(top_v_chunks, dim=0),
                "top_i": torch.cat(top_i_chunks, dim=0),
                "rls_sc": z_mat.mean(dim=-1).cpu(),
                "sal_sc": salience_v3(h35_doc, z_mat).detach().cpu(),
            })
            if (di + 1) % 16 == 0:
                print(f"  Cached {di+1:2d}/{len(e2e_raw_docs)} multi-domain teacher docs ({time.perf_counter()-t_p2:.1f}s)", flush=True)

    ctrl_ext.restore()
    e2e_train = e2e_cache[:56]
    e2e_val = e2e_cache[56:]

    tctrl = e3a.TrainableMBridgeController(model, mem_bridges)
    tctrl.active = True

    def eval_e2e_val(budget_v: int = 819, use_sal: bool = False) -> tuple[float, float]:
        mem_bridges.eval()
        kl_s, ce_s, n_ch = 0.0, 0.0, 0
        with torch.no_grad():
            for item in e2e_val:
                inp = torch.tensor([item["ids"]], device=device)
                sc = (item["sal_sc"] if use_sal else item["rls_sc"]).to(device)
                steps = e3a.build_chunk_evict_steps(sc, budget=budget_v, chunk=CHUNK_SIZE)
                tctrl.reset(device)
                for ci, (keep_i, ev_i) in enumerate(steps):
                    s, e = ci * CHUNK_SIZE, min(DOC_LEN, (ci + 1) * CHUNK_SIZE)
                    lg = tctrl.forward_chunk_checkpointed(inp[:, s:e], base_pos=s, require_grad=False)[0]
                    if ci >= 2:
                        tv = item["top_v"][s:e].to(device)
                        ti = item["top_i"][s:e].to(device=device, dtype=torch.long)
                        kl_s += float(e3a.sparse_topk_kl(lg, tv, ti, temp=1.0).item())
                        ce_s += float(F.cross_entropy(lg[:-1].float(), inp[0, s + 1 : e]).item())
                        n_ch += 1
                    tctrl.commit_and_evict(keep_i, ev_i)
        return round(kl_s / max(1, n_ch), 4), round(math.exp(ce_s / max(1, n_ch)), 3)

    b_r_kl, b_r_ppl = eval_e2e_val(819, use_sal=False)
    b_s_kl, b_s_ppl = eval_e2e_val(819, use_sal=True)
    print(f"[PHASE 2 PRE-POLISH VAL 4K b=819] rls: KL={b_r_kl} PPL={b_r_ppl} | sal_v3: KL={b_s_kl} PPL={b_s_ppl}", flush=True)

    # Pure-KL optimizer (ce_weight = 0.0! Higher lr=6e-4 since pure KL magnitude ~0.095 vs E003A's 0.50!)
    opt_m = torch.optim.AdamW(mem_bridges.parameters(), lr=6e-4, weight_decay=1e-2)
    n_ep_m = 2
    sched_m = torch.optim.lr_scheduler.CosineAnnealingLR(opt_m, T_max=n_ep_m * len(e2e_train), eta_min=5e-5)

    best_val_kl = 0.5 * (b_r_kl + b_s_kl)
    best_m_state = {k: v.detach().cpu().clone() for k, v in mem_bridges.state_dict().items()}
    m_e2e_log = [{"ep": 0, "val_rls_kl": b_r_kl, "val_rls_ppl": b_r_ppl, "val_sal_kl": b_s_kl, "val_sal_ppl": b_s_ppl}]

    grad_verified = False
    for ep in range(n_ep_m):
        ep_t0 = time.perf_counter()
        tr_rng.shuffle(e2e_train)
        mem_bridges.train()
        ep_kl, n_doc_ch = 0.0, 0
        for di, item in enumerate(e2e_train):
            inp = torch.tensor([item["ids"]], device=device)
            use_sal = (di % 2 == 1)
            bud = (819, 1228, 1638)[di % 3]
            sc = (item["sal_sc"] if use_sal else item["rls_sc"]).to(device)
            steps = e3a.build_chunk_evict_steps(sc, budget=bud, chunk=CHUNK_SIZE)
            tctrl.reset(device)
            opt_m.zero_grad()
            active_chunks = [ci for ci in range(len(steps)) if ci >= 2]
            denom = max(1, len(active_chunks))

            for ci, (keep_i, ev_i) in enumerate(steps):
                s, e = ci * CHUNK_SIZE, min(DOC_LEN, (ci + 1) * CHUNK_SIZE)
                need_g = (ci >= 2) and any(tctrl.has_evicted[l] or tctrl.pending_ev[l] is not None for l in range(tctrl.n_layers))
                lg = tctrl.forward_chunk_checkpointed(inp[:, s:e], base_pos=s, require_grad=need_g)[0]
                if need_g:
                    tv = item["top_v"][s:e].to(device)
                    ti = item["top_i"][s:e].to(device=device, dtype=torch.long)
                    # STRICTLY 100% PURE TEACHER KL (ce_weight = 0.0!)
                    l_kl = e3a.sparse_topk_kl(lg, tv, ti, temp=1.0)
                    (l_kl / denom).backward()
                    ep_kl += float(l_kl.detach().item())
                    n_doc_ch += 1
                tctrl.commit_and_evict(keep_i, ev_i)

            if not grad_verified:
                g_w0 = float(mem_bridges[0].w_beta.weight.grad.abs().max().item()) if mem_bridges[0].w_beta.weight.grad is not None else 0.0
                g_r35 = float(mem_bridges[-1].w_gate.weight.grad.abs().max().item()) if mem_bridges[-1].w_gate.weight.grad is not None else 0.0
                print(f"  [PURE-KL GRAD CHECK] L0 write_beta={g_w0:.3e} | L35 read_gate={g_r35:.3e} | pk={torch.cuda.max_memory_allocated()/1024**3:.2f}G", flush=True)
                assert g_w0 > 0.0 and g_r35 > 0.0
                grad_verified = True

            torch.nn.utils.clip_grad_norm_(mem_bridges.parameters(), 1.0)
            opt_m.step()
            sched_m.step()

            if (di + 1) % 14 == 0:
                print(f"  [PURE-KL ep {ep+1}/{n_ep_m} doc {di+1:2d}/{len(e2e_train)}] tr_KL={ep_kl/max(1,n_doc_ch):.4f} ({time.perf_counter()-ep_t0:.1f}s)", flush=True)

        vr_kl, vr_ppl = eval_e2e_val(819, use_sal=False)
        vs_kl, vs_ppl = eval_e2e_val(819, use_sal=True)
        rec = {
            "ep": ep + 1, "tr_kl": round(ep_kl / max(1, n_doc_ch), 4),
            "val_rls_kl": vr_kl, "val_rls_ppl": vr_ppl,
            "val_sal_kl": vs_kl, "val_sal_ppl": vs_ppl,
            "ep_s": round(time.perf_counter() - ep_t0, 1),
        }
        m_e2e_log.append(rec)
        print(f"[PURE-KL EPOCH {ep+1}/{n_ep_m} DONE] {rec}", flush=True)
        cur_kl = 0.5 * (vr_kl + vs_kl)
        if cur_kl < best_val_kl:
            best_val_kl = cur_kl
            best_m_state = {k: v.detach().cpu().clone() for k, v in mem_bridges.state_dict().items()}

    mem_bridges.load_state_dict(best_m_state)
    mem_bridges.eval()
    for p in mem_bridges.parameters():
        p.requires_grad_(False)
    tctrl.restore()
    torch.save({"state_dict": best_m_state, "e2e_log": m_e2e_log, "ce_weight": 0.0, "kl_topk": 64}, M_PUREKL_CKPT)
    report["m_purekl_log"] = m_e2e_log
    save_ckpt("after_phase2_m_purekl")
    print(f"[PHASE 2 DONE] Saved M_theta_purekl ({time.perf_counter()-t_p2:.1f}s) -> {M_PUREKL_CKPT}", flush=True)
    del e2e_cache, e2e_train, e2e_val
    torch.cuda.empty_cache()

    # =========================================================================
    # PHASE 3: COMPLETE REVIEWER-PROOF HELD-OUT EVALUATION SUITE
    # =========================================================================
    ctrl = e2b.DualBridgeKVFoldController(model, salience_v3, mem_bridges)

    # 3.1 Exact 0.0 short-context parity
    sample_ids = tok.encode("The derivative of sin(x) with respect to x is cos(x). " * 30, add_special_tokens=False)[:256]
    inp_p = torch.tensor([sample_ids], device=device)
    short_parity: dict[str, float] = {}
    with torch.no_grad():
        ctrl.configure("native", budget=512)
        out0 = model(input_ids=inp_p, use_cache=True)
        ref_prefill = out0.logits.float()
        ref_kv = out0.past_key_values
        ref_toks = [ref_prefill[:, -1:, :].argmax(dim=-1)]
        ref_step_logits = [ref_prefill[:, -1:, :]]
        for _ in range(1, 16):
            out_n = model(input_ids=ref_toks[-1], past_key_values=ref_kv, use_cache=True)
            ref_kv = out_n.past_key_values
            ref_step_logits.append(out_n.logits.float())
            ref_toks.append(out_n.logits.argmax(dim=-1))
        for mname in ("kvfold_salience", "kvfold_rls_mbridge", "kvfold_salience_mbridge"):
            ctrl.configure(mname, budget=512)
            ctrl.cur_base_pos = 0
            pl = model(input_ids=inp_p, cache_position=torch.arange(256, device=device), use_cache=False).logits.float()
            p_diff = float((ref_prefill - pl).abs().max().item())
            d_diff = float((pl[:, -1:, :] - ref_step_logits[0]).abs().max().item())
            for step in range(1, 16):
                ctrl.cur_base_pos = 255 + step
                sl = model(input_ids=ref_toks[step - 1], cache_position=torch.tensor([255 + step], device=device), use_cache=False).logits.float()
                d_diff = max(d_diff, float((sl - ref_step_logits[step]).abs().max().item()))
            ctrl.cur_base_pos = None
            short_parity[f"{mname}_prefill"] = p_diff
            short_parity[f"{mname}_decode16"] = d_diff
    report["short_ctx_parity"] = short_parity
    print(f"\n[EVAL 1 short-ctx parity] {short_parity}", flush=True)

    # Identical held-out eval sets to E001-E003B
    eval_rng = random.Random(EVAL_SEED)
    compact_sessions = [kv.build_exact_compact_session(eval_rng, wt2_test_para_ids, tok) for _ in range(10)]
    niah_bracket, niah_seamless = [], []
    for depth in (0.10, 0.30, 0.50, 0.70, 0.90):
        for _ in range(3):
            ids_b, key_b = kv.build_exact_token_niah(eval_rng, wt2_test_para_ids, depth, 16000, tok, seamless=False)
            niah_bracket.append({"depth": depth, "key": key_b, "ids": ids_b})
            ids_s, key_s = kv.build_exact_token_niah(eval_rng, wt2_test_para_ids, depth, 16000, tok, seamless=True)
            niah_seamless.append({"depth": depth, "key": key_s, "ids": ids_s})

    wt2_chunks = []
    stride_t = max(1, (len(wt2_test_all_ids) - 16384) // 4)
    for c_i in range(4):
        off = c_i * stride_t
        if off + 16384 <= len(wt2_test_all_ids):
            wt2_chunks.append(wt2_test_all_ids[off : off + 16384])

    riemann_chunks = e3b.load_riemann_16k_chunks(tok, n_chunks=4, chunk_len=16384)
    hotpot_raw = json.loads(HOTPOT_VAL_JSON.read_text("utf-8"))
    hp_rng = random.Random(EVAL_SEED + 999)
    hp_cases = e2a.build_hotpot_long_12k(hotpot_raw, wt2_test_para_ids, tok, hp_rng, n_eval=25, target_ctx=12000)

    # 3.2 Confound Verification (Cross-Doc M_h Swap on WT2_16K) & Pure OOD Riemann-8K Lean-4 16K PPL
    swap_res = {}
    ood_riemann = {}
    with torch.no_grad():
        for bud in (819, 1638):
            swap_res[f"E003C_pureKL_b{bud}"] = eval_cross_doc_swap(model, ctrl, wt2_chunks, bud, device)
            print(f"[EVAL 2A M-SWAP E003C_pureKL b={bud}] {swap_res[f'E003C_pureKL_b{bud}']}", flush=True)

        for tag, mname in [
            ("salience_v3_only", "kvfold_salience"),
            ("rls_mbridge_purekl", "kvfold_rls_mbridge"),
            ("unified_v3_purekl", "kvfold_salience_mbridge"),
        ]:
            for bud in (819, 1638):
                ns, nt = 0.0, 0
                for seg in riemann_chunks:
                    ctrl.configure(mname, budget=bud, gamma=0.995)
                    p_ids = torch.tensor([seg[:16128]], device=device)
                    t_ids = torch.tensor([seg[16128:16384]], device=device)
                    _ = kv.stream_prefill(model, ctrl, p_ids, chunk=CHUNK_SIZE)
                    tl = kv.stream_prefill(model, ctrl, t_ids, chunk=256, base_pos=16128)
                    ns += float(F.cross_entropy(tl[0, :-1].float(), t_ids[0, 1:], reduction="sum").item())
                    nt += int(t_ids[0, 1:].numel())
                ppl = round(math.exp(ns / nt), 3)
                ood_riemann[f"{tag}_b{bud}"] = ppl
                print(f"[EVAL 2B OOD RIEMANN-8K {tag:20s} b={bud:4d}] PPL={ppl:.3f}", flush=True)
    report["confound_swap_wt2_16k"] = swap_res
    report["ood_riemann_16k_ppl"] = ood_riemann
    save_ckpt("after_eval2_audit_ood")

    # 3.3 Full 16K Suite (WT2_16K + Bracketed + Seamless Prose NIAH)
    eval_16k: dict[str, Any] = {}
    with torch.no_grad():
        for tag, mname in [
            ("salience_v3_only", "kvfold_salience"),
            ("rls_mbridge_purekl", "kvfold_rls_mbridge"),
            ("unified_v3_purekl", "kvfold_salience_mbridge"),
        ]:
            for bud in (819, 1638):
                t_e = time.perf_counter()
                ns, nt = 0.0, 0
                for seg in wt2_chunks:
                    ctrl.configure(mname, budget=bud, gamma=0.995)
                    p_ids = torch.tensor([seg[:16128]], device=device)
                    t_ids = torch.tensor([seg[16128:16384]], device=device)
                    _ = kv.stream_prefill(model, ctrl, p_ids, chunk=CHUNK_SIZE)
                    tl = kv.stream_prefill(model, ctrl, t_ids, chunk=256, base_pos=16128)
                    ns += float(F.cross_entropy(tl[0, :-1].float(), t_ids[0, 1:], reduction="sum").item())
                    nt += int(t_ids[0, 1:].numel())
                wt2_ppl = round(math.exp(ns / nt), 3)

                b_hits = 0
                for case in niah_bracket:
                    ctrl.configure(mname, budget=bud, gamma=0.995)
                    inp_c = torch.tensor([case["ids"]], device=device)
                    lg = kv.stream_prefill(model, ctrl, inp_c, chunk=CHUNK_SIZE)
                    b_hits += int(case["key"] in kv.greedy_decode_answer(model, ctrl, tok, lg, inp_c.shape[1], max_new=16))

                s_hits = 0
                for case in niah_seamless:
                    ctrl.configure(mname, budget=bud, gamma=0.995)
                    inp_c = torch.tensor([case["ids"]], device=device)
                    lg = kv.stream_prefill(model, ctrl, inp_c, chunk=CHUNK_SIZE)
                    s_hits += int(case["key"] in kv.greedy_decode_answer(model, ctrl, tok, lg, inp_c.shape[1], max_new=16))

                label = f"{tag}_b{bud}"
                eval_16k[label] = {
                    "budget": bud,
                    "wt2_16k_cont_ppl": wt2_ppl,
                    "niah_bracket_hits": b_hits,
                    "niah_bracket_acc": round(b_hits / 15, 4),
                    "niah_seamless_hits": s_hits,
                    "niah_seamless_acc": round(s_hits / 15, 4),
                    "elapsed_s": round(time.perf_counter() - t_e, 1),
                }
                print(
                    f"[EVAL 3 {label:24s}] WT2_16K={wt2_ppl:6.3f} | brk={b_hits:2d}/15 ({100*b_hits/15:5.1f}%) "
                    f"| seam={s_hits:2d}/15 ({100*s_hits/15:5.1f}%) ({eval_16k[label]['elapsed_s']}s)",
                    flush=True,
                )
    report["eval_16k"] = eval_16k
    save_ckpt("after_eval3_16k")

    # 3.4 HotpotQA-Long 12K (n=25, b=1228)
    hp_results: dict[str, Any] = {}
    with torch.no_grad():
        for tag, mname in [
            ("salience_v3_only", "kvfold_salience"),
            ("rls_mbridge_purekl", "kvfold_rls_mbridge"),
            ("unified_v3_purekl", "kvfold_salience_mbridge"),
        ]:
            t_h = time.perf_counter()
            hits = 0
            for c in hp_cases:
                ctrl.configure(mname, budget=1228, gamma=0.995)
                inp_c = torch.tensor([c["ids"]], device=device)
                lg = kv.stream_prefill(model, ctrl, inp_c, chunk=CHUNK_SIZE)
                ans = kv.greedy_decode_answer(model, ctrl, tok, lg, inp_c.shape[1], max_new=24)
                hits += int(e2a.hotpot_match(ans, c["answer"]))
            hp_results[f"{tag}_b1228"] = {"hits": hits, "total": 25, "acc": round(hits / 25, 4), "elapsed_s": round(time.perf_counter() - t_h, 1)}
            print(f"[EVAL 4 HotpotQA-12K {tag:20s}] {hits:2d}/25 ({100*hits/25:5.1f}%)", flush=True)
    report["hotpotqa_12k"] = hp_results

    # 3.5 Hard /compact (12K->512, 30 queries) + Extreme 32K->512 (15 queries) + 40K Scaling (2.56% KV)
    def run_compact_eval(sessions: list[Any], total_q: int) -> dict[str, Any]:
        hits, by_f = 0, {"ALPHA": 0, "BRAVO": 0, "CHARLIE": 0}
        with torch.no_grad():
            for sys_ids, body_ids, facts, _ in sessions:
                full_ids = sys_ids + body_ids
                sys_len = len(sys_ids)
                ctrl.configure("kvfold_salience_mbridge", budget=1024, gamma=0.995, capture_sys_len=sys_len)
                _ = kv.stream_prefill(model, ctrl, torch.tensor([full_ids], device=device), chunk=CHUNK_SIZE)
                n_e = ctrl.compact_all_layers(sys_len=sys_len, max_exc=512, decay_m=0.85, mode="kvfold_rls_full")
                next_p = sys_len + n_e
                svs = [(st.k_pre.clone(), st.v.clone(), st.pos.clone(), st.score.clone(), st.n_sinks, st.n_exc, st.M.clone(), st.err_count) for st in ctrl.states]
                srls = (ctrl.rls_raw_scores.clone(), ctrl.rls_eff_scores.clone())
                shc = [hc.clone() if hc is not None else None for hc in ctrl.h_caches]
                for tag, gold in facts:
                    q_txt = f"\n\nQuestion: What was the exact 4-digit access code for Project {tag}? Reply with ONLY the 4 digits.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
                    q_ids = torch.tensor([tok.encode(q_txt, add_special_tokens=False)], device=device)
                    ql = kv.stream_prefill(model, ctrl, q_ids, chunk=256, base_pos=next_p)
                    ok = int(gold in kv.greedy_decode_answer(model, ctrl, tok, ql, next_p + q_ids.shape[1], max_new=16))
                    hits += ok
                    by_f[tag] += ok
                    for li, (st, sv) in enumerate(zip(ctrl.states, svs)):
                        st.k_pre, st.v, st.pos, st.score, st.n_sinks, st.n_exc, st.M, st.err_count = sv[0].clone(), sv[1].clone(), sv[2].clone(), sv[3].clone(), sv[4], sv[5], sv[6].clone(), sv[7]
                        ctrl.h_caches[li] = shc[li].clone() if shc[li] is not None else None
                    ctrl.rls_raw_scores, ctrl.rls_eff_scores = srls[0].clone(), srls[1].clone()
        return {"hits": hits, "total": total_q, "acc": round(hits / total_q, 4), "by_fact": by_f}

    c12 = run_compact_eval(compact_sessions, 30)
    print(f"[EVAL 5A /compact 12K->512 unified_v3_purekl] {c12['hits']}/30 ({100*c12['acc']:.1f}%) | {c12['by_fact']}", flush=True)

    # Exact same 40K & 32K->512 seed stream as E003B!
    sc_rng = random.Random(EVAL_SEED + 32000)
    for _ in range(10):
        _ = kv.build_exact_token_niah(sc_rng, wt2_test_para_ids, 0.5, 32768, tok, seamless=False)
    brk_40k = [kv.build_exact_token_niah(sc_rng, wt2_test_para_ids, d, 40000, tok, seamless=False) for d in (0.10, 0.30, 0.50, 0.70, 0.90)]
    seam_40k = [kv.build_exact_token_niah(sc_rng, wt2_test_para_ids, d, 40000, tok, seamless=True) for d in (0.10, 0.30, 0.50, 0.70, 0.90)]
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t40 = time.perf_counter()
    b40, s40 = 0, 0
    with torch.no_grad():
        for ids, key in brk_40k:
            ctrl.configure("kvfold_salience_mbridge", budget=1024, gamma=0.995)
            lg = kv.stream_prefill(model, ctrl, torch.tensor([ids], device=device), chunk=CHUNK_SIZE)
            b40 += int(key in kv.greedy_decode_answer(model, ctrl, tok, lg, len(ids), max_new=16))
        for ids, key in seam_40k:
            ctrl.configure("kvfold_salience_mbridge", budget=1024, gamma=0.995)
            lg = kv.stream_prefill(model, ctrl, torch.tensor([ids], device=device), chunk=CHUNK_SIZE)
            s40 += int(key in kv.greedy_decode_answer(model, ctrl, tok, lg, len(ids), max_new=16))
    pk40 = round(torch.cuda.max_memory_allocated() / 1024**3, 2)
    dt40 = round((time.perf_counter() - t40) / 10.0, 2)
    print(f"[EVAL 5B 40K unified_v3_purekl b=1024] brk={b40}/5 seam={s40}/5 pk={pk40:.2f}G ({dt40:.2f}s/prompt)", flush=True)

    c32_sessions = [kv.build_exact_compact_session(sc_rng, wt2_test_para_ids, tok, target_body=32000) for _ in range(5)]
    c32 = run_compact_eval(c32_sessions, 15)
    print(f"[EVAL 5C /compact 32K->512 unified_v3_purekl] {c32['hits']}/15 ({100*c32['acc']:.1f}%) | {c32['by_fact']}", flush=True)

    ctrl.restore()
    report["compact_12k_to_512"] = c12
    report["scale_40k_b1024"] = {"brk": f"{b40}/5", "seam": f"{s40}/5", "peak_gib": pk40, "sec_per_prompt": dt40}
    report["compact_32k_to_512"] = c32
    save_ckpt("complete")
    print(f"\nDONE_KVFOLD_E003C in {report['elapsed_s']}s -> {RESULTS_PATH}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
