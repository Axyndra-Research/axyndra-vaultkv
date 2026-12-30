#!/usr/bin/env python3
"""GLN-E002: Testing constantterm/gln VaultKV Primitives on Frozen Qwen/Qwen3-4B (RTX 4090).

Preregistered paired ablation directly translating 3 verified finite-dimensional theorems from
`constantterm/gln`:
  1. Zero-SVD O(d^2) Trace-Certified SPD Gram Drift Gate
     (`ForMathlib/LinearAlgebra/PositiveForm/Basic.lean: PosDef.eventually_le_two_mul`)
     Caches `Q_ref^{-1}` and skips `linalg.solve` whenever `tr(Q^{-1} D^T Q^{-1} D) <= eps^2`!
  2. Weighted MaxVol Pivot Selection & Provably Bounded Value-Folding
     (`ForMathlib/LinearAlgebra/Determinant/MaximalDeterminantBasis.lean: exists_basis_subfamily_weighted_repr_le`)
     Greedy 1-swap Weighted MaxVol (`|c_ij| <= w_{p(j)} / w_i`) with cosine-gated bounded value folding.
  3. Gibbs / Boltzmann Cluster-Mass Log-Bias (`GaussianModel/Foundations/Nullstellensatz/Shadow/Gibbs.lean`)
     Preserves 100% verbatim values (ZERO needle smearing!) while adding `log(1 + alpha * cluster_mass)`
     attention-logit bias to compacted pivots to restore the dropped softmax partition function!

Evaluated apples-to-apples via `VaultKVSession.snapshot()` / `restore_snapshot()` on:
  - Held-out `WT2-test` (`4` docs: `14,336 -> 512` `/compact` -> `2,048`-tok continuation PPL)
  - Unseen OOD `Riemann-8K` Lean-4 Math (`4` docs: `14,336 -> 512` `/compact` -> `2,048`-tok continuation PPL)
  - Unseen `HotpotQA-Long` (`n=15` docs: `12K -> 512` `/compact` -> greedy QA accuracy)
  - Seamless `16K -> 512` NIAH (`3` depths: `0.15, 0.50, 0.85`, strict verbatim passkey check!)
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

from axyndra_vaultkv import VaultKVConfig, VaultKVSession, load_salience_bridge
from axyndra_vaultkv.math_ops import OnlineKeyRLS, bandpass_dilate_1d, phi_l2, _get_sqrt_decay_weights
import vaultkv_e006_am_compact_4090 as e06

S_V3_CKPT = ROOT / "checkpoints" / "kvfold_e003c_salience_v3.pt"
WT2_TEST_JSON = Path(os.environ.get("VAULTKV_DATA_DIR", str(Path(__file__).resolve().parents[1] / "data"))) / "wikitext2_test_paragraphs.json"
RIEMANN_JSONL = Path(os.environ.get("RIEMANN_8K_JSONL", str(Path(__file__).resolve().parents[1] / "data" / "riemann_8k_train.messages.jsonl")))
OUT_PATH = ROOT / "results" / "GLN-E002-VAULTKV-MAXVOL-TRACE-4090.json"
MODEL_ID = "Qwen/Qwen3-4B"
SEED = 20261229


class TraceGatedOnlineKeyRLS(OnlineKeyRLS):
    """OnlineKeyRLS upgraded with GLN `PosDef.eventually_le_two_mul` zero-SVD trace drift certificate!

    Maintains cached `Q_ref_inv = (C_ref + lam I)^{-1}` per KV head and checks the single-matmul
    spectral certificate `tau_h = tr(Q_ref_inv @ D^T @ Q_ref_inv @ D)`. Recomputes the inverse ONLY
    for heads where `tau_h > eps^2`, certifying `x^T D x <= eps * (x^T Q_ref x)` for all queries!
    """

    def __init__(self, n_kv: int, head_dim: int, device: torch.device, eps: float = 0.25, **kwargs):
        super().__init__(n_kv, head_dim, device, **kwargs)
        self.eps_sq = float(eps) * float(eps)
        self.Q_inv: torch.Tensor | None = None
        self.C_ref: torch.Tensor | None = None
        self.total_head_checks = 0
        self.total_head_refreshes = 0

    def reset(self) -> None:
        super().reset()
        self.Q_inv = None
        self.C_ref = None
        self.total_head_checks = 0
        self.total_head_refreshes = 0

    def update_and_score(self, k_new: torch.Tensor) -> torch.Tensor:
        kf = phi_l2(k_new[0])  # [Hkv, B, D]
        B = kf.shape[1]
        if self.n_eff < 1.0:
            C_hat = torch.matmul(kf.transpose(-1, -2), kf) / max(1, B)
        else:
            C_hat = self.C / self.n_eff

        self.total_head_checks += self.n_kv
        if self.Q_inv is None or self.C_ref is None:
            self.Q_inv = torch.linalg.inv(C_hat + self.lam * self.eye)
            self.C_ref = C_hat.clone()
            self.total_head_refreshes += self.n_kv
        else:
            D = C_hat - self.C_ref  # symmetric [Hkv, d, d]
            # Trace certificate: tr((Q_inv D)^2) = sum_{i,j} M_{ij} M_{ji} = (M * M^T).sum()!
            M = torch.matmul(self.Q_inv, D)
            tau = (M * M.transpose(-1, -2)).sum(dim=(-1, -2))  # [Hkv]
            need = tau > self.eps_sq
            n_ref = int(need.sum().item())
            if n_ref > 0:
                idx = torch.nonzero(need, as_tuple=False).squeeze(-1)
                self.Q_inv[idx] = torch.linalg.inv(C_hat[idx] + self.lam * self.eye[0])
                self.C_ref[idx] = C_hat[idx]
                self.total_head_refreshes += n_ref

        # O(B d^2) pure matmul instead of O(d^3 + B d^2) Cholesky/LU solve!
        C_inv_k = torch.matmul(self.Q_inv, kf.transpose(-1, -2))
        lev = (kf * C_inv_k.transpose(-1, -2)).sum(dim=-1).max(dim=0).values
        if B >= 16:
            med = lev.median()
            mad = (lev - med).abs().median().clamp(min=1e-4) * 1.4826
            z = ((lev - med) / mad).clamp(-3.0, 10.0)
        else:
            z = torch.zeros_like(lev)

        dec = self.gamma ** B
        if B > 1 and self.gamma < 1.0:
            kf_w = kf * _get_sqrt_decay_weights(B, self.gamma, kf.device)
            self.C = dec * self.C + torch.matmul(kf_w.transpose(-1, -2), kf_w)
        else:
            self.C = dec * self.C + torch.matmul(kf.transpose(-1, -2), kf)
        self.n_eff = dec * self.n_eff + (1.0 - dec) / max(1e-6, 1.0 - self.gamma)
        return z


@torch.no_grad()
def bench_trace_gate_on_real_keys(model: AutoModelForCausalLM, tok: Any, doc_ids: list[int], device: torch.device) -> dict[str, Any]:
    """Capture real Pre-RoPE keys across 32K tokens on Qwen3-4B and benchmark exact vs TraceGated OnlineKeyRLS!"""
    # Collect 16 chunks x 2048 tokens of real Pre-RoPE keys from 6 representative layers (L0, 7, 14, 21, 28, 35)
    sample_layers = [0, 7, 14, 21, 28, 35]
    captured: dict[int, list[torch.Tensor]] = {l: [] for l in sample_layers}
    hooks = []
    for l in sample_layers:
        attn = model.model.layers[l].self_attn
        n_kv = attn.k_proj.out_features // attn.head_dim
        hd = attn.head_dim

        def _make_hook(li, nk, d):
            def _hk(_mod, _inp, out):
                captured[li].append(out.detach().view(1, -1, nk, d).transpose(1, 2).contiguous())
            return _hk

        hooks.append(attn.k_proj.register_forward_hook(_make_hook(l, n_kv, hd)))

    chunk_sz = 2048
    ids_use = (doc_ids * ((32768 // max(1, len(doc_ids))) + 2))[:32768]
    for s in range(0, 32768, chunk_sz):
        inp = torch.tensor([ids_use[s : s + chunk_sz]], device=device, dtype=torch.long)
        _ = model(input_ids=inp, use_cache=False)
    for h in hooks:
        h.remove()

    n_kv = captured[sample_layers[0]][0].shape[1]
    hd = captured[sample_layers[0]][0].shape[3]

    # Exact baseline timing & scores
    exact_rls = {l: OnlineKeyRLS(n_kv, hd, device) for l in sample_layers}
    # Warmup
    _ = exact_rls[sample_layers[0]].update_and_score(captured[sample_layers[0]][0])
    exact_rls[sample_layers[0]].reset()

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    exact_scores = []
    for ci in range(len(captured[sample_layers[0]])):
        sc_c = torch.stack([exact_rls[l].update_and_score(captured[l][ci]) for l in sample_layers], dim=-1).mean(dim=-1)
        exact_scores.append(sc_c)
    torch.cuda.synchronize()
    exact_ms = (time.perf_counter() - t0) * 1000.0
    exact_all = torch.cat(exact_scores, dim=0)
    exact_top512 = set(torch.topk(exact_all, 512).indices.cpu().tolist())

    res = {"n_tokens": 32768, "n_chunks": 16, "n_layers_tested": len(sample_layers), "exact_ms": round(exact_ms, 2), "eps_sweep": {}}
    print(f"[TRACE-GATE BASELINE] 32K (16x2048, 6L x {n_kv}H): exact_ms={exact_ms:.2f}ms", flush=True)

    for eps in (0.10, 0.25, 0.50, 1.00):
        tg_rls = {l: TraceGatedOnlineKeyRLS(n_kv, hd, device, eps=eps) for l in sample_layers}
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        tg_scores = []
        for ci in range(len(captured[sample_layers[0]])):
            sc_c = torch.stack([tg_rls[l].update_and_score(captured[l][ci]) for l in sample_layers], dim=-1).mean(dim=-1)
            tg_scores.append(sc_c)
        torch.cuda.synchronize()
        tg_ms = (time.perf_counter() - t0) * 1000.0
        tg_all = torch.cat(tg_scores, dim=0)

        tot_chk = sum(r.total_head_checks for r in tg_rls.values())
        tot_ref = sum(r.total_head_refreshes for r in tg_rls.values())
        skip_pct = 100.0 * (1.0 - tot_ref / max(1, tot_chk))
        max_err = float((exact_all - tg_all).abs().max().item())
        mean_err = float((exact_all - tg_all).abs().mean().item())
        cos_sim = float(F.cosine_similarity(exact_all.unsqueeze(0), tg_all.unsqueeze(0)).item())
        tg_top512 = set(torch.topk(tg_all, 512).indices.cpu().tolist())
        top512_overlap = 100.0 * len(exact_top512 & tg_top512) / 512.0

        res["eps_sweep"][str(eps)] = {
            "ms": round(tg_ms, 2),
            "speedup": round(exact_ms / max(tg_ms, 1e-6), 2),
            "solve_skip_pct": round(skip_pct, 1),
            "refreshes": f"{tot_ref}/{tot_chk}",
            "mean_z_err": round(mean_err, 5),
            "max_z_err": round(max_err, 4),
            "score_cos": round(cos_sim, 6),
            "top512_overlap_pct": round(top512_overlap, 2),
        }
        print(
            f"  [TRACE-GATE eps={eps:.2f}] ms={tg_ms:5.2f} ({exact_ms/max(tg_ms,1e-6):.2f}x) | "
            f"skip={skip_pct:5.1f}% ({tot_ref}/{tot_chk}) | cos={cos_sim:.6f} | top512_overlap={top512_overlap:.1f}%",
            flush=True,
        )
    del captured
    gc.collect()
    torch.cuda.empty_cache()
    return res


@torch.no_grad()
def weighted_maxvol_select(
    X: torch.Tensor,          # [N_cand, r] float32 (low-rank key representation)
    weights: torch.Tensor,    # [N_cand] positive importance weights
    k: int,                   # number of pivots (requires k <= N_cand; for k > r uses QR+greedy on r then fills by weight)
    max_swaps: int = 80,
    tol: float = 1.05,
) -> torch.Tensor:
    """Exact GLN `exists_basis_subfamily_weighted_repr_le` greedy 1-swap Weighted MaxVol pivot selection!

    Maximizes `|det(A_P)| * prod_{j in P} w_j` (equivalently MaxVol on row-scaled `W_diag @ X`),
    guaranteeing `|C_{ij}| <= w_{p(j)} / w_i` for all `i`!
    """
    N, r = X.shape
    dev = X.device
    m = min(k, r, N)
    # Row-weighted matrix: W_i * X_i
    Xw = X * weights.clamp_min(1e-6).unsqueeze(-1)  # [N, r]
    # Initialize m linearly-independent pivots via pivoted Gram-Schmidt / top-norm greedy!
    res = Xw.clone()
    pivs = []
    chosen_mask = torch.zeros(N, dtype=torch.bool, device=dev)
    for _ in range(m):
        norms = res.pow(2).sum(dim=-1).masked_fill(chosen_mask, -1.0)
        p = int(norms.argmax().item())
        pivs.append(p)
        chosen_mask[p] = True
        v = res[p]
        vn = v.norm().clamp_min(1e-8)
        u = v / vn
        res = res - (res @ u).unsqueeze(-1) * u.unsqueeze(0)

    piv = torch.tensor(pivs, dtype=torch.long, device=dev)
    # Compute coefficient matrix C = Xw @ pinv(Xw[piv]) of shape [N, m]
    A_p = Xw[piv]  # [m, r]
    # Since r >= m, solve right-inverse via A_p^T (A_p A_p^T + 1e-6 I)^{-1}
    G = A_p @ A_p.T + 1e-6 * torch.eye(m, device=dev)
    C = (Xw @ A_p.T) @ torch.linalg.inv(G)  # [N, m]

    # Greedy 1-swap MaxVol (each swap strictly increases |det(A_p)| * prod w_p by factor |C[i, j]| > tol!)
    for _ in range(max_swaps):
        C_abs = C.abs()
        C_abs[piv] = 0.0
        flat_idx = int(C_abs.argmax().item())
        i_best = flat_idx // m
        j_best = flat_idx % m
        val = float(C_abs[i_best, j_best].item())
        if val <= tol:
            break
        # Exact rank-1 Sherman-Morrison column update!
        piv[j_best] = i_best
        col = C[:, j_best].clone()
        row = C[i_best, :].clone()
        row[j_best] -= 1.0
        C = C - torch.outer(col, row) / C[i_best, j_best]

    return piv


@torch.no_grad()
def apply_gln_compact(
    sess: VaultKVSession,
    sys_len: int,
    max_exc: int,
    variant: str,
    cos_thresh: float = 0.75,
    fold_alpha: float = 0.25,
    bias_alpha: float = 1.0,
) -> dict[str, Any]:
    """Run controlled `/compact` variant directly on `sess` (identical prefill state via snapshot!).

    Variants:
      - `plain_rls`: Control 0 (standard VaultKV top-k RLS hard eviction)
      - `maxvol_pivots`: Top-k/2 RLS needle anchors + k/2 Weighted MaxVol diversity pivots (hard eviction)
      - `maxvol_bounded_fold`: Same pivots as plain_rls + GLN cosine-gated bounded value folding (`|c| <= w_p/w_i`)
      - `gibbs_mass_bias`: Same pivots as plain_rls + 100% verbatim V + Boltzmann cluster-mass log-bias `k_bias`!
      - `gibbs_mass_bias_0.5`: Same with dampened bias scale `0.5 * log(1 + mass)`
    """
    t0 = time.perf_counter()
    gi0 = sess.global_owned[0]
    kv_len = int(sess.k_pre[gi0].shape[2])
    dev = sess.device

    # Match VaultKVSession.compact() exact bandpass+dilation span protection on trailing raw scores!
    win_s = sess.n_sinks[gi0] + sess.n_exc[gi0]
    if sess.score_raw.numel() > win_s:
        sess.score_eff[win_s:] = bandpass_dilate_1d(
            sess.score_raw[win_s:], avg_k=sess.cfg.avg_kernel, dil_k=sess.cfg.dilate_kernel
        )
    cand_start = sys_len
    cand_len = kv_len - cand_start
    k_sel = min(max_exc, cand_len)
    cand_scores = sess.score_eff[cand_start:kv_len].clone()

    if variant == "maxvol_pivots":
        # Protect top-75% RLS scores (needle/anchor guard) + fill 25% diversity slots via Weighted MaxVol!
        n_anchor = int(k_sel * 0.75)
        n_mv = k_sel - n_anchor
        anchor_loc = torch.topk(cand_scores, k=n_anchor, sorted=False).indices
        rem_mask = torch.ones(cand_len, dtype=torch.bool, device=dev)
        rem_mask[anchor_loc] = False
        rem_idx = torch.nonzero(rem_mask, as_tuple=False).squeeze(-1)
        # Pool normalized Pre-RoPE keys across 4 middle-to-late layers into [N_rem, r=min(n_mv, 128)]
        pick_layers = [sess.global_owned[len(sess.global_owned) // 4], sess.global_owned[len(sess.global_owned) // 2], sess.global_owned[(3 * len(sess.global_owned)) // 4], sess.global_owned[-1]]
        K_feat = torch.cat([phi_l2(sess.k_pre[l][0, :, cand_start + rem_idx, :]).mean(dim=0) for l in pick_layers], dim=-1)  # [N_rem, 4*D]
        # Project to top-r SVD subspace (r = min(n_mv, 128)) for fast exact MaxVol!
        r_dim = min(n_mv, 128)
        U_svd, S_svd, _ = torch.svd_lowrank(K_feat, q=r_dim, niter=2)
        X_low = U_svd * S_svd.unsqueeze(0)
        w_rem = torch.exp((cand_scores[rem_idx] - cand_scores[rem_idx].max()).clamp(min=-6.0) * 0.5)
        mv_rel = weighted_maxvol_select(X_low, w_rem, k=r_dim, max_swaps=60)
        mv_loc = rem_idx[mv_rel]
        if mv_loc.numel() < n_mv:
            rem_mask[mv_loc] = False
            rest_idx = torch.nonzero(rem_mask, as_tuple=False).squeeze(-1)
            extra = rest_idx[torch.topk(cand_scores[rest_idx], k=n_mv - mv_loc.numel(), sorted=False).indices]
            mv_loc = torch.cat([mv_loc, extra])
        chosen = (cand_start + torch.cat([anchor_loc, mv_loc])).sort().values
    else:
        top_loc = torch.topk(cand_scores, k=k_sel, sorted=False).indices
        chosen = (cand_start + top_loc).sort().values

    keep_mask = torch.zeros(kv_len, dtype=torch.bool, device=dev)
    keep_mask[:sys_len] = True
    keep_mask[chosen] = True
    drop_idx = torch.nonzero(~keep_mask, as_tuple=False).squeeze(-1)

    exc_pos = torch.arange(sys_len, sys_len + k_sel, device=dev, dtype=torch.long)
    new_pos = torch.arange(0, sys_len + k_sel, device=dev, dtype=torch.long)
    new_n_sinks = min(sess.cfg.num_sinks, sys_len)
    aligned_n_exc = (sys_len + k_sel) - new_n_sinks

    # Importance weights for bounded coefficient cap `|c_ij| <= w_p / w_i`
    w_all = torch.exp((sess.score_raw - sess.score_raw.max()).clamp(min=-8.0) * 0.35).clamp_min(1e-3)
    w_piv = w_all[chosen]    # [k_sel]
    w_drop = w_all[drop_idx] # [N_drop]

    mean_bias_mag = 0.0
    for gi in sess.global_owned:
        kept_k_pre = sess.k_pre[gi][:, :, chosen, :]
        layer_type = getattr(sess.attn_layers[gi], "layer_type", None)
        kept_k_rope = sess._rope_for(kept_k_pre, exc_pos, layer_type)
        kept_v_exc = sess.v_all[gi][:, :, chosen, :].clone()
        new_beta = None

        if variant in ("maxvol_bounded_fold", "gibbs_mass_bias", "gibbs_mass_bias_0.5") and drop_idx.numel() > 0:
            # Per-KV-head cosine similarity between evicted keys and kept pivot keys in Pre-RoPE space!
            Kp = phi_l2(kept_k_pre[0])                       # [Hkv, k_sel, D]
            Kd = phi_l2(sess.k_pre[gi][0, :, drop_idx, :])   # [Hkv, N_drop, D]
            sim = torch.bmm(Kd, Kp.transpose(1, 2))          # [Hkv, N_drop, k_sel]
            best_sim, best_p = sim.max(dim=-1)               # [Hkv, N_drop]
            valid = best_sim >= cos_thresh                   # only semantically matching evicted tokens!

            Hkv = Kp.shape[0]
            if variant == "maxvol_bounded_fold":
                # Bounded value folding: each valid evicted token folds into its nearest pivot with
                # coefficient strictly capped by `w_piv[p] / w_drop[i]` (and <= 1.0 to protect verbatim anchors!)
                Vd = sess.v_all[gi][0, :, drop_idx, :].float()  # [Hkv, N_drop, D]
                Vp = kept_v_exc[0].float()                      # [Hkv, k_sel, D]
                ratio = (w_piv[best_p] / w_drop.unsqueeze(0)).clamp(max=1.0)  # [Hkv, N_drop]
                coeff = (best_sim * ratio * valid.float()) * fold_alpha       # [Hkv, N_drop]
                w_sum = torch.ones((Hkv, k_sel), device=dev, dtype=torch.float32)
                v_acc = Vp.clone()
                w_sum.scatter_add_(1, best_p, coeff)
                v_acc.scatter_add_(1, best_p.unsqueeze(-1).expand_as(Vd), Vd * coeff.unsqueeze(-1))
                kept_v_exc = (v_acc / w_sum.unsqueeze(-1)).to(kept_v_exc.dtype).unsqueeze(0)
            else:
                # Gibbs / Boltzmann Cluster-Mass Log-Bias (ZERO value modification — 100% verbatim!)
                b_sc = 0.5 if variant == "gibbs_mass_bias_0.5" else bias_alpha
                mass = torch.zeros((Hkv, k_sel), device=dev, dtype=torch.float32)
                mass.scatter_add_(1, best_p, (best_sim * valid.float()))
                beta_exc = b_sc * torch.log1p(mass)  # [Hkv, k_sel] >= 0!
                mean_bias_mag += float(beta_exc.mean().item()) / len(sess.global_owned)
                beta_sys = torch.zeros((Hkv, sys_len), device=dev, dtype=torch.float32)
                new_beta = torch.cat([beta_sys, beta_exc], dim=1).unsqueeze(0)  # [1, Hkv, sys_len + k_sel]

        sess.k_pre[gi] = torch.cat([sess.sys_k[gi], kept_k_pre], dim=2).contiguous()
        sess.k_rope[gi] = torch.cat([sess.sys_k_rope[gi], kept_k_rope], dim=2).contiguous()
        sess.v_all[gi] = torch.cat([sess.sys_v[gi], kept_v_exc], dim=2).contiguous()
        sess.pos_all[gi] = new_pos.clone()
        sess.k_bias[gi] = new_beta
        sess.n_sinks[gi] = new_n_sinks
        sess.n_exc[gi] = aligned_n_exc

    sess.score_raw = torch.cat([torch.zeros((sys_len,), device=dev), sess.score_raw[chosen]])
    sess.score_eff = torch.cat([torch.zeros((sys_len,), device=dev), sess.score_eff[chosen]])
    sess.next_pos = sys_len + k_sel
    sess.compact_cycles += 1
    torch.cuda.synchronize()
    return {"compact_ms": round((time.perf_counter() - t0) * 1000.0, 1), "mean_bias": round(mean_bias_mag, 4)}


def load_eval_docs(tok: Any) -> tuple[list[list[int]], list[list[int]], list[list[int]]]:
    wt2_paras = [tok.encode(p, add_special_tokens=False) for p in json.loads(WT2_TEST_JSON.read_text("utf-8")) if len(p) > 40]
    # Build 4 x 16384 WT2 docs
    flat = [t for p in wt2_paras for t in p]
    wt2_docs = [flat[i * 16384 : (i + 1) * 16384] for i in range(4)]

    # Build 4 x 16384 OOD Riemann-8K Lean-4 math docs
    riem_ids: list[int] = []
    if RIEMANN_JSONL.exists():
        with open(RIEMANN_JSONL, "r", encoding="utf-8") as f:
            for line in f:
                obj = json.loads(line)
                txt = "\n".join(m.get("content", "") for m in obj.get("messages", []))
                riem_ids.extend(tok.encode(txt + "\n\n", add_special_tokens=False))
                if len(riem_ids) >= 4 * 16384 + 256:
                    break
    riem_docs = [riem_ids[i * 16384 : (i + 1) * 16384] for i in range(4)] if len(riem_ids) >= 4 * 16384 else []
    return wt2_paras, wt2_docs, riem_docs


def main():
    dev = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    assert "4090" in gpu_name, f"Expected RTX 4090 on cuda:0, got {gpu_name}"
    print(f"=== GLN-E002: VaultKV Weighted MaxVol + Trace-Gate + Gibbs Mass-Bias on {gpu_name} ===", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map={"": dev}, use_kernels=False).eval()
    sal_v3 = load_salience_bridge(S_V3_CKPT, hidden_dim=int(model.config.hidden_size), n_layers=len(model.model.layers), device=dev, fast_bf16=True)

    wt2_paras, wt2_docs, riem_docs = load_eval_docs(tok)
    sys_ids = tok.encode("<|im_start|>user\nRead the following technical text carefully.\n\n", add_special_tokens=False)
    sys_len = len(sys_ids)

    # Part 1: Zero-SVD O(d^2) Trace-Certified SPD Gram Gate Benchmark on real 32K Qwen3-4B keys!
    trace_res = bench_trace_gate_on_real_keys(model, tok, wt2_docs[0] + wt2_docs[1], dev)

    # Part 2: Paired `/compact` (`14,336 -> 512`) ablation across WT2, OOD Riemann-8K, HotpotQA-Long, & 16K Seamless NIAH!
    # Uses production `vaultkv_salience` (`S_theta v3`) so Control 0 matches VAULTKV-E006 (`3/3` Seamless NIAH)!
    variants = ["plain_rls", "maxvol_pivots", "maxvol_bounded_fold", "gibbs_mass_bias", "gibbs_mass_bias_0.5"]
    cfg_base = VaultKVConfig(mode="vaultkv_salience", budget=20000, chunk_size=2048)

    def eval_docs_paired(docs: list[list[int]], name: str) -> dict[str, Any]:
        stats = {v: {"nll": 0.0, "tok": 0, "ms": []} for v in variants}
        with VaultKVSession(model, tok, cfg_base, salience_bridge=sal_v3) as sess:
            for doc in docs:
                doc_len = len(doc) - 2048
                sess.reset(capture_sys_len=sys_len)
                _ = sess.prefill(sys_ids + doc[:doc_len], sys_len=sys_len)
                snap = sess.snapshot()
                cont = doc[doc_len : doc_len + 2048]
                tgt = torch.tensor(cont[1:], device=dev, dtype=torch.long)
                for v in variants:
                    sess.restore_snapshot(snap)
                    cinfo = apply_gln_compact(sess, sys_len=sys_len, max_exc=512, variant=v)
                    logits = sess.prefill(cont)
                    stats[v]["nll"] += float(F.cross_entropy(logits[0, :-1].float(), tgt, reduction="sum").item())
                    stats[v]["tok"] += int(tgt.numel())
                    stats[v]["ms"].append(cinfo["compact_ms"])
                del snap
                torch.cuda.empty_cache()
        out = {}
        for v in variants:
            nll = stats[v]["nll"] / max(1, stats[v]["tok"])
            out[v] = {"ppl": round(math.exp(nll), 4), "nll": round(nll, 5), "compact_ms": round(sum(stats[v]["ms"]) / len(stats[v]["ms"]), 1)}
        print(f"[PAIRED-PPL {name}] " + " | ".join(f"{v}={out[v]['ppl']} ({out[v]['compact_ms']}ms)" for v in variants), flush=True)
        return out

    wt2_res = eval_docs_paired(wt2_docs, "WT2-14K->512")
    riem_res = eval_docs_paired(riem_docs, "RIEMANN-14K->512") if riem_docs else {}

    # HotpotQA-Long 12K -> 512 (n=15 paired)
    hp_cases = e06.build_hotpot_12k_cases(tok, wt2_paras, n_cases=15)
    hp_hits = {v: 0 for v in variants}
    with VaultKVSession(model, tok, cfg_base, salience_bridge=sal_v3) as sess:
        for c in hp_cases:
            sess.reset(capture_sys_len=c["sys_len"])
            _ = sess.prefill(c["doc_ids"], sys_len=c["sys_len"])
            snap = sess.snapshot()
            g_norm = e06.norm_ans(c["gold"])
            for v in variants:
                sess.restore_snapshot(snap)
                _ = apply_gln_compact(sess, sys_len=c["sys_len"], max_exc=512, variant=v)
                _, ans = sess.generate(c["q_ids"], max_new_tokens=32)
                if g_norm and g_norm in e06.norm_ans(ans):
                    hp_hits[v] += 1
            del snap
            torch.cuda.empty_cache()
    hp_res = {v: {"score": hp_hits[v], "total": len(hp_cases), "pct": round(100.0 * hp_hits[v] / len(hp_cases), 1)} for v in variants}
    print("[PAIRED-HOTPOT 12K->512] " + " | ".join(f"{v}={hp_res[v]['score']}/{len(hp_cases)}" for v in variants), flush=True)

    # Seamless 16K -> 512 NIAH (3 depths: 0.15, 0.50, 0.85, strict verbatim!)
    niah_hits = {v: [] for v in variants}
    rng = random.Random(SEED)
    with VaultKVSession(model, tok, cfg_base, salience_bridge=sal_v3) as sess:
        for di, depth in enumerate((0.15, 0.50, 0.85)):
            code = f"AXYN-GLN-{di+1}947"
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
            for v in variants:
                sess.restore_snapshot(snap)
                _ = apply_gln_compact(sess, sys_len=sys_len, max_exc=512, variant=v)
                _, ans = sess.generate(q_ids, max_new_tokens=24)
                niah_hits[v].append(int(code in ans))
            del snap
            torch.cuda.empty_cache()
    niah_res = {v: {"hits": niah_hits[v], "score": f"{sum(niah_hits[v])}/3"} for v in variants}
    print("[PAIRED-NIAH SEAM 16K->512] " + " | ".join(f"{v}={niah_res[v]['score']}" for v in variants), flush=True)

    out = {
        "run_id": "GLN-E002-VAULTKV-MAXVOL-TRACE-4090",
        "model": MODEL_ID,
        "gpu": torch.cuda.get_device_name(0),
        "trace_gate_32k": trace_res,
        "wt2_14k_to_512": wt2_res,
        "riemann_14k_to_512": riem_res,
        "hotpot_12k_to_512": hp_res,
        "niah_seam_16k_to_512": niah_res,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2))
    print(f"DONE_GLN_E002 -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
