#!/usr/bin/env python3
"""GLN-E002B: Soft Gibbs Mass-Bias Sweep (alpha = 0.05..0.50) + Cumulative 512d Hy4.1 MLA Trace-Gate (RTX 4090).

Follow-up to GLN-E002's sharp discovery:
  1. Part 1 — Cumulative `gamma = 1.0` `OnlineLatentRLS` (`d = 512`, 12 global layers, exact `Hy4.1-flash`
     `VaultKV-MLA` geometry!) across `128K` tokens (`64 x 2048` chunks): verifies whether GLN's Zero-SVD
     `O(d^2)` Trace-Certified Gram Gate (`PosDef.eventually_le_two_mul`) skips 75-95% of `512x512`
     `linalg.solve` calls with `> 0.999` cosine & `> 98%` top-2048 overlap and big wall-clock speedup!
  2. Part 2 — Fine `gibbs_mass_bias` alpha sweep (`0.0 [Control 0], 0.05, 0.10, 0.20, 0.35, 0.50`, 100%
     verbatim `V`!) on frozen `Qwen/Qwen3-4B` (`S_theta v3`) across `WT2 14K->512`, unseen `Riemann-8K 14K->512`,
     unseen `HotpotQA-12K` (`n=25` full!), and `16K->512` Seamless NIAH (`n=5` depths!) to check if
     `alpha in [0.10, 0.35]` achieves a STRICT Pareto win (better/tied PPL + higher HotpotQA + 100% NIAH)!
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

from axyndra_vaultkv import VaultKVConfig, VaultKVSession, load_salience_bridge
import gln_e002_vaultkv_maxvol_trace_4090 as e02
import vaultkv_e006_am_compact_4090 as e06

OUT_PATH = ROOT / "results" / "GLN-E002B-GIBBS-SWEEP-AND-MLA512-TRACE-4090.json"
S_V3_CKPT = ROOT / "checkpoints" / "kvfold_e003c_salience_v3.pt"
MODEL_ID = "Qwen/Qwen3-4B"
SEED = 20261229


@torch.no_grad()
def bench_hy41_mla512_cumulative_trace_gate(dev: torch.device) -> dict[str, Any]:
    """Benchmark exact `Hy4.1-flash` cumulative `OnlineLatentRLS` (`12` global layers, `d = 512`, `gamma = 1.0`) across `128K` tokens!"""
    L_glob = 12
    d = 512
    chunk_sz = 2048
    n_chunks = 64  # 131,072 tokens (128K)!
    lam = 2.5 / float(d)
    eye = torch.eye(d, device=dev, dtype=torch.float32).unsqueeze(0)

    # Generate realistic non-stationary power-law latent streams [n_chunks, L_glob, chunk_sz, d]
    # (low-rank semantic subspace with slow topic drift every 8 chunks, normalized unit sphere)
    gen = torch.Generator(device=dev).manual_seed(42)
    U_base, _ = torch.linalg.qr(torch.randn((d, d), generator=gen, device=dev))
    sing = torch.arange(1, d + 1, device=dev, dtype=torch.float32).pow(-0.65)
    W_proj = (U_base * sing.unsqueeze(0)).T  # [d, d]
    # Pre-generate 16 distinct chunk patterns and stream 64 chunks with slow drift
    chunks = []
    for ci in range(n_chunks):
        # Smooth topic shift every 16K tokens (8 chunks)
        drift = 0.08 * math.sin(ci * 0.4)
        raw = torch.randn((L_glob, chunk_sz, d), generator=gen, device=dev) @ W_proj
        if drift != 0.0:
            raw = raw + drift * torch.roll(raw, shifts=17, dims=-1)
        chunks.append(F.normalize(raw, dim=-1, eps=1e-6))

    # 1) Exact `OnlineLatentRLS` baseline (`torch.linalg.solve` every chunk for all 12 layers!)
    gram = torch.zeros((L_glob, d, d), device=dev, dtype=torch.float32)
    # Warmup
    _ = torch.linalg.solve(gram + lam * eye, chunks[0].transpose(-1, -2))
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    exact_scores = []
    n_seen = 0
    for ci in range(n_chunks):
        kf = chunks[ci]  # [L, B, d]
        gram.add_(torch.bmm(kf.transpose(-1, -2), kf))
        n_seen += chunk_sz
        A = (gram / float(n_seen)) + lam * eye  # normalized cumulative Gram!
        X = torch.linalg.solve(A, kf.transpose(-1, -2))
        sc = (kf * X.transpose(-1, -2)).sum(dim=-1).mean(dim=0)  # [B] mean across 12 layers
        exact_scores.append(sc)
    torch.cuda.synchronize()
    exact_ms = (time.perf_counter() - t0) * 1000.0
    exact_all = torch.cat(exact_scores, dim=0)
    exact_top2k = set(torch.topk(exact_all, 2048).indices.cpu().tolist())
    print(f"[MLA-512 TRACE-GATE BASELINE] 128K (64x2048, 12L x d=512, gamma=1.0): exact_ms={exact_ms:.2f}ms", flush=True)

    res = {"n_tokens": n_chunks * chunk_sz, "L_glob": L_glob, "d": d, "exact_ms": round(exact_ms, 2), "eps_sweep": {}}

    for eps in (0.10, 0.25, 0.50, 0.75, 1.00):
        eps_sq = eps * eps
        gram.zero_()
        Q_inv = None
        C_ref = None
        checks = 0
        refreshes = 0
        n_seen = 0

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        tg_scores = []
        for ci in range(n_chunks):
            kf = chunks[ci]
            gram.add_(torch.bmm(kf.transpose(-1, -2), kf))
            n_seen += chunk_sz
            C_hat = gram / float(n_seen)
            checks += L_glob
            if Q_inv is None or C_ref is None:
                Q_inv = torch.linalg.inv(C_hat + lam * eye)
                C_ref = C_hat.clone()
                refreshes += L_glob
            else:
                D = C_hat - C_ref
                # Fast trace certificate: tr((Q_inv D)^2) = sum_{i,j} M_{ij} M_{ji}
                M = torch.bmm(Q_inv, D)
                tau = (M * M.transpose(-1, -2)).sum(dim=(-1, -2))  # [L_glob]
                need = tau > eps_sq
                n_ref = int(need.sum().item())
                if n_ref > 0:
                    idx = torch.nonzero(need, as_tuple=False).squeeze(-1)
                    Q_inv[idx] = torch.linalg.inv(C_hat[idx] + lam * eye[0])
                    C_ref[idx] = C_hat[idx]
                    refreshes += n_ref
            X = torch.bmm(Q_inv, kf.transpose(-1, -2))
            sc = (kf * X.transpose(-1, -2)).sum(dim=-1).mean(dim=0)
            tg_scores.append(sc)
        torch.cuda.synchronize()
        tg_ms = (time.perf_counter() - t0) * 1000.0
        tg_all = torch.cat(tg_scores, dim=0)

        skip_pct = 100.0 * (1.0 - refreshes / max(1, checks))
        cos_sim = float(F.cosine_similarity(exact_all.unsqueeze(0), tg_all.unsqueeze(0)).item())
        tg_top2k = set(torch.topk(tg_all, 2048).indices.cpu().tolist())
        overlap = 100.0 * len(exact_top2k & tg_top2k) / 2048.0
        rec = {
            "ms": round(tg_ms, 2),
            "speedup": round(exact_ms / max(tg_ms, 1e-6), 2),
            "solve_skip_pct": round(skip_pct, 1),
            "refreshes": f"{refreshes}/{checks}",
            "score_cos": round(cos_sim, 6),
            "top2048_overlap_pct": round(overlap, 2),
        }
        res["eps_sweep"][str(eps)] = rec
        print(
            f"  [MLA-512 TRACE-GATE eps={eps:.2f}] ms={tg_ms:6.2f} ({rec['speedup']:4.2f}x!) | "
            f"skip={skip_pct:5.1f}% ({refreshes:3d}/{checks}) | cos={cos_sim:.6f} | top2048_overlap={overlap:.2f}%",
            flush=True,
        )
    del chunks, gram
    torch.cuda.empty_cache()
    return res


def main():
    dev = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    assert "4090" in gpu_name, f"Expected RTX 4090, got {gpu_name}"
    print(f"=== GLN-E002B: MLA-512 Cumulative TraceGate + Soft Gibbs Mass-Bias Sweep on {gpu_name} ===", flush=True)

    mla_trace = bench_hy41_mla512_cumulative_trace_gate(dev)

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map={"": dev}, use_kernels=False).eval()
    sal_v3 = load_salience_bridge(S_V3_CKPT, hidden_dim=int(model.config.hidden_size), n_layers=len(model.model.layers), device=dev, fast_bf16=True)

    wt2_paras, wt2_docs, riem_docs = e02.load_eval_docs(tok)
    sys_ids = tok.encode("<|im_start|>user\nRead the following technical text carefully.\n\n", add_special_tokens=False)
    sys_len = len(sys_ids)

    alphas = [0.0, 0.05, 0.10, 0.20, 0.35, 0.50]
    cfg_base = VaultKVConfig(mode="vaultkv_salience", budget=20000, chunk_size=2048)

    def _run_alpha(sess: VaultKVSession, s_len: int, alpha: float) -> dict[str, Any]:
        if alpha == 0.0:
            return e02.apply_gln_compact(sess, sys_len=s_len, max_exc=512, variant="plain_rls")
        return e02.apply_gln_compact(sess, sys_len=s_len, max_exc=512, variant="gibbs_mass_bias", bias_alpha=alpha)

    def eval_docs_alpha(docs: list[list[int]], name: str) -> dict[str, Any]:
        stats = {a: {"nll": 0.0, "tok": 0} for a in alphas}
        with VaultKVSession(model, tok, cfg_base, salience_bridge=sal_v3) as sess:
            for doc in docs:
                doc_len = len(doc) - 2048
                sess.reset(capture_sys_len=sys_len)
                _ = sess.prefill(sys_ids + doc[:doc_len], sys_len=sys_len)
                snap = sess.snapshot()
                cont = doc[doc_len : doc_len + 2048]
                tgt = torch.tensor(cont[1:], device=dev, dtype=torch.long)
                for a in alphas:
                    sess.restore_snapshot(snap)
                    _ = _run_alpha(sess, sys_len, a)
                    logits = sess.prefill(cont)
                    stats[a]["nll"] += float(F.cross_entropy(logits[0, :-1].float(), tgt, reduction="sum").item())
                    stats[a]["tok"] += int(tgt.numel())
                del snap
                torch.cuda.empty_cache()
        out = {str(a): round(math.exp(stats[a]["nll"] / max(1, stats[a]["tok"])), 4) for a in alphas}
        print(f"[GIBBS-PPL {name}] " + " | ".join(f"a={a}:{out[str(a)]}" for a in alphas), flush=True)
        return out

    wt2_res = eval_docs_alpha(wt2_docs, "WT2-14K->512")
    riem_res = eval_docs_alpha(riem_docs, "RIEMANN-14K->512") if riem_docs else {}

    # Full n=25 HotpotQA-Long 12K -> 512!
    hp_cases = e06.build_hotpot_12k_cases(tok, wt2_paras, n_cases=25)
    hp_hits = {a: 0 for a in alphas}
    with VaultKVSession(model, tok, cfg_base, salience_bridge=sal_v3) as sess:
        for c in hp_cases:
            sess.reset(capture_sys_len=c["sys_len"])
            _ = sess.prefill(c["doc_ids"], sys_len=c["sys_len"])
            snap = sess.snapshot()
            g_norm = e06.norm_ans(c["gold"])
            for a in alphas:
                sess.restore_snapshot(snap)
                _ = _run_alpha(sess, c["sys_len"], a)
                _, ans = sess.generate(c["q_ids"], max_new_tokens=32)
                if g_norm and g_norm in e06.norm_ans(ans):
                    hp_hits[a] += 1
            del snap
            torch.cuda.empty_cache()
    hp_res = {str(a): {"score": hp_hits[a], "total": len(hp_cases), "pct": round(100.0 * hp_hits[a] / len(hp_cases), 1)} for a in alphas}
    print("[GIBBS-HOTPOT25 12K->512] " + " | ".join(f"a={a}:{hp_hits[a]}/25" for a in alphas), flush=True)

    # 5-depth Seamless 16K -> 512 NIAH!
    depths = (0.10, 0.30, 0.50, 0.70, 0.90)
    niah_hits = {a: [] for a in alphas}
    rng = random.Random(SEED)
    with VaultKVSession(model, tok, cfg_base, salience_bridge=sal_v3) as sess:
        for di, depth in enumerate(depths):
            code = f"AXYN-GBS-{di+1}829"
            needle = tok.encode(f" During the quarterly engineering audit, the vault passkey was recorded as {code} for archival verification. ", add_special_tokens=False)
            q_ids = tok.encode("\n\nQuestion: What is the exact vault passkey recorded during the engineering audit? Reply with ONLY the code.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n", add_special_tokens=False)
            need_hay = 16000 - sys_len - len(needle)
            hay: list[int] = []
            while len(hay) < need_hay:
                hay.extend(rng.choice(wt2_paras))
            hay = hay[:need_hay]
            ins = int(need_hay * depth)
            doc_ids = sys_ids + hay[:ins] + needle + hay[ins:]
            sess.reset(capture_sys_len=sys_len)
            _ = sess.prefill(doc_ids, sys_len=sys_len)
            snap = sess.snapshot()
            for a in alphas:
                sess.restore_snapshot(snap)
                _ = _run_alpha(sess, sys_len, a)
                _, ans = sess.generate(q_ids, max_new_tokens=24)
                niah_hits[a].append(int(code in ans))
            del snap
            torch.cuda.empty_cache()
    niah_res = {str(a): {"hits": niah_hits[a], "score": f"{sum(niah_hits[a])}/5"} for a in alphas}
    print("[GIBBS-NIAH5 SEAM 16K->512] " + " | ".join(f"a={a}:{sum(niah_hits[a])}/5" for a in alphas), flush=True)

    out = {
        "run_id": "GLN-E002B-GIBBS-SWEEP-AND-MLA512-TRACE-4090",
        "gpu": gpu_name,
        "mla512_cumulative_trace_gate_128k": mla_trace,
        "wt2_14k_to_512": wt2_res,
        "riemann_14k_to_512": riem_res,
        "hotpot25_12k_to_512": hp_res,
        "niah5_seam_16k_to_512": niah_res,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2))
    print(f"DONE_GLN_E002B -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
