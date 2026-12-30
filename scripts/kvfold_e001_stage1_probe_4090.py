#!/usr/bin/env python3
"""KVFOLD-E001-STAGE1-DIAG-4090 (v4): Complete Stage-1 Zero-Training Diagnostic + Online KVFold-RLS.

Target model: cached Qwen/Qwen3-4B (36 pure-Softmax GQA layers, Hq=32, Hkv=8, d=128, QK-Norm, BF16).
Strictly pinned to RTX 4090 (CUDA_DEVICE_ORDER=PCI_BUS_ID, CUDA_VISIBLE_DEVICES=1).

Methods benchmarked (all exact matched KV budgets, Qwen3 non-thinking chat template):
  - full_kv            : Exact BF16 SDPA upper bound
  - streaming_llm      : 4 attention sinks + sliding window
  - h2o_evict          : 4 sinks + window/2 + exact cumulative-attention heavy hitters
  - snapkv_obs         : 4 sinks + window/2 + observation-window (64q, kernel=13) pooled heavy hitters
  - kvfold_delta_rel   : Original v1 first-order Delta-Rule post-write relative error (||v - M_B k|| / ||v||)
  - kvfold_rls         : Online 2nd-order Key Ridge Leverage k^T (C_hat + lam I)^-1 k (9.0 MiB O(1) state),
                         robust per-chunk median/MAD normalization, 36-layer consensus + avg9->dilate7 span pooling
  - kvfold_rls_full    : kvfold_rls + zero-shot O(1) Pre-RoPE Delta-Rule fast-weight readout M_h (alpha_mem=0.05)

Benchmarks:
  - Test 1: Exact 0.0000 short-context bit-for-bit parity (prefill + 16 decode steps <= budget=512).
  - Test 2: Full 16K per-layer Delta-Rule absorption profile (phi="l2" vs "elu", gamma in {0.99, 0.999}).
  - Test 4: Hard /compact survival (10 sessions x 3 facts = 30 queries, 12K -> 512 Pre-RoPE tokens, RoPE reset to 0,
            ZERO history re-prefill!), including oracle_restamp_512 ceiling + fair 512-token controls.
  - Test 3: Matched 5% (819 tok) & 10% (1,638 tok) 16K KV-VRAM benchmarks:
            (a) Bracketed 16K NIAH (5 depths x 3 seeds = 15)
            (b) Seamless In-Domain 16K NIAH (5 depths x 3 seeds = 15, no brackets!)
            (c) 4 x 16K WikiText-2 continuation NLL (16,128 -> 256 target)
"""
from __future__ import annotations

import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen3.modeling_qwen3 import Qwen3Attention, apply_rotary_pos_emb, repeat_kv

ROOT = Path(__file__).resolve().parents[1]
RESULTS_PATH = ROOT / "results" / "KVFOLD-E001-STAGE1-DIAG-4090.json"
WT2_JSON = Path(os.environ.get("VAULTKV_DATA_DIR", str(Path(__file__).resolve().parents[1] / "data"))) / "wikitext2_test_paragraphs.json"
MODEL_ID = "Qwen/Qwen3-4B"

SEED = 20261227
VRAM_GUARD_GB = 22.0
NUM_SINKS = 4
CHUNK_SIZE = 512
WY_BLOCK = 256
SPAN_KERNEL = 13


def assert_rtx_4090() -> dict[str, Any]:
    assert torch.cuda.is_available(), "CUDA unavailable"
    name = torch.cuda.get_device_name(0)
    assert "4090" in name, f"Refusing to run on non-4090 GPU: {name}"
    props = torch.cuda.get_device_properties(0)
    return {
        "name": name,
        "total_gib": round(props.total_memory / (1024 ** 3), 3),
        "cc": f"{props.major}.{props.minor}",
    }


def phi_elu(x: torch.Tensor) -> torch.Tensor:
    return F.normalize(F.elu(x.float()) + 1.0, p=2, dim=-1, eps=1e-6)


def phi_l2(x: torch.Tensor) -> torch.Tensor:
    return F.normalize(x.float(), p=2, dim=-1, eps=1e-6)


def get_phi_fn(name: str):
    if name == "l2":
        return phi_l2
    if name == "elu":
        return phi_elu
    raise ValueError(f"Unknown phi: {name}")


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope_positions(
    x: torch.Tensor, positions: torch.Tensor, inv_freq: torch.Tensor, attention_scaling: float = 1.0
) -> torch.Tensor:
    pos_f = positions.to(device=x.device, dtype=torch.float32)
    freqs = pos_f[:, None] * inv_freq[None, :]
    emb = torch.cat((freqs, freqs), dim=-1)
    cos = (emb.cos() * attention_scaling).to(dtype=x.dtype).unsqueeze(0).unsqueeze(0)
    sin = (emb.sin() * attention_scaling).to(dtype=x.dtype).unsqueeze(0).unsqueeze(0)
    return (x * cos) + (rotate_half(x) * sin)


_WY_CACHE: dict[tuple[int, float, str], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]] = {}


def _get_wy_tables(B: int, gamma: float, device: torch.device):
    key = (B, gamma, str(device))
    cached = _WY_CACHE.get(key)
    if cached is not None:
        return cached
    idx = torch.arange(B, device=device, dtype=torch.float32)
    g_t = torch.tensor(gamma, device=device, dtype=torch.float32)
    g_pow_t1 = torch.pow(g_t, idx + 1.0)[None, :, None]
    g_tail = torch.pow(g_t, (B - 1.0) - idx)[None, :, None]
    diff = idx[:, None] - idx[None, :]
    decay_lt = torch.where(diff > 0, torch.pow(g_t, diff.clamp(min=0.0)), torch.zeros_like(diff)).unsqueeze(0)
    eye = torch.eye(B, device=device, dtype=torch.float32).unsqueeze(0)
    g_B = float(gamma ** B)
    val = (g_pow_t1, g_tail, decay_lt, eye, g_B)
    _WY_CACHE[key] = val
    return val


def _wy_delta_block(
    M: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    gamma: float,
    beta: float,
    need_rel: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    H, B, D = K.shape
    g_pow_t1, g_tail, decay_lt, eye, g_B = _get_wy_tables(B, gamma, K.device)
    gram = torch.matmul(K, K.transpose(-1, -2))
    A = eye + (beta * decay_lt) * gram
    pred0 = torch.matmul(K, M.transpose(-1, -2)) * g_pow_t1
    R = beta * (V - pred0)
    U = torch.linalg.solve_triangular(A, R, upper=False, unitriangular=True)
    delta = U * (1.0 / beta)
    U_w = U * g_tail
    M_new = g_B * M + torch.matmul(U_w.transpose(-1, -2), K)

    pre_delta_norm = delta.norm(dim=-1)
    if not need_rel:
        return M_new, pre_delta_norm, None, None
    v_norm = V.norm(dim=-1).clamp(min=1e-6)
    pre_rel_err = pre_delta_norm / v_norm
    pred_chunk_post = torch.matmul(K, M_new.transpose(-1, -2))
    chunk_post_rel = (V - pred_chunk_post).norm(dim=-1) / v_norm
    return M_new, pre_delta_norm, pre_rel_err, chunk_post_rel


def verify_wy_equivalence(device: torch.device) -> float:
    g = torch.Generator(device=device).manual_seed(123)
    H, B, D = 8, WY_BLOCK, 128
    gamma, beta = 0.995, 0.5
    M0 = torch.randn((H, D, D), device=device, generator=g) * 0.05
    K = phi_l2(torch.randn((H, B, D), device=device, generator=g))
    V = torch.randn((H, B, D), device=device, generator=g)

    M_wy, pre_wy, _, _ = _wy_delta_block(M0.clone(), K, V, gamma, beta, need_rel=True)
    M_ref = M0.clone()
    pre_ref = torch.empty((H, B), device=device)
    for t in range(B):
        kt = K[:, t, :]
        vt = V[:, t, :]
        delta = vt - gamma * torch.einsum("hde,he->hd", M_ref, kt)
        pre_ref[:, t] = delta.norm(dim=-1)
        M_ref = gamma * M_ref + beta * torch.einsum("hd,he->hde", delta, kt)
    err = max(float((M_wy - M_ref).abs().max().item()), float((pre_wy - pre_ref).abs().max().item()))
    assert err < 1e-4, f"WY equivalence check failed: {err}"
    return err


def span_pool_1d(scores: torch.Tensor, kernel: int = SPAN_KERNEL) -> torch.Tensor:
    if scores.numel() <= 1 or kernel <= 1:
        return scores
    k = min(kernel, int(scores.numel()))
    if k % 2 == 0:
        k = max(1, k - 1)
    pad = k // 2
    pooled = F.max_pool1d(scores.view(1, 1, -1), kernel_size=k, stride=1, padding=pad).view(-1)
    return pooled + 1e-3 * scores


def bandpass_dilate_1d(scores: torch.Tensor, avg_k: int = 9, dil_k: int = 7) -> torch.Tensor:
    """Coherent-span bandpass (avg9) + boundary dilation (max7) so fact digits are never clipped."""
    n = int(scores.numel())
    if n <= 1:
        return scores
    ak = min(avg_k, n)
    if ak % 2 == 0:
        ak = max(1, ak - 1)
    avg = F.avg_pool1d(scores.view(1, 1, -1), kernel_size=ak, stride=1, padding=ak // 2, count_include_pad=False).view(-1)
    dk = min(dil_k, n)
    if dk % 2 == 0:
        dk = max(1, dk - 1)
    dil = F.max_pool1d(avg.view(1, 1, -1), kernel_size=dk, stride=1, padding=dk // 2).view(-1)
    return dil + 1e-3 * avg


class LayerCacheState:
    """Per-layer Pre-RoPE streaming cache (zero host-device syncs in hot loop)."""

    def __init__(
        self,
        n_kv: int,
        d: int,
        device: torch.device,
        dtype: torch.dtype,
        gamma: float = 0.995,
        beta: float = 0.5,
        phi_name: str = "l2",
        rls_lam: float = 0.02,
    ) -> None:
        self.n_kv = n_kv
        self.d = d
        self.device = device
        self.dtype = dtype
        self.gamma = gamma
        self.beta = beta
        self.phi_name = phi_name
        self.rls_lam = rls_lam
        self.eye_d = torch.eye(d, device=device, dtype=torch.float32).unsqueeze(0)

        self.k_pre: torch.Tensor | None = None
        self.v: torch.Tensor | None = None
        self.pos: torch.Tensor | None = None
        self.score: torch.Tensor | None = None
        self.n_sinks: int = 0
        self.n_exc: int = 0
        # O(1) fast-weight states (9.0 MiB total across 36 layers in BF16)
        self.M = torch.zeros((n_kv, d, d), device=device, dtype=torch.float32)
        self.C = torch.zeros((n_kv, d, d), device=device, dtype=torch.float32)
        self.n_eff: float = 0.0

        self.sys_k_pre: torch.Tensor | None = None
        self.sys_v: torch.Tensor | None = None
        self.rand_k_pre: torch.Tensor | None = None
        self.rand_v: torch.Tensor | None = None
        self.rand_pos: torch.Tensor | None = None

        self.pre_rel_sum = torch.zeros((), device=device, dtype=torch.float64)
        self.post_rel_sum = torch.zeros((), device=device, dtype=torch.float64)
        self.pre_abs_sum = torch.zeros((), device=device, dtype=torch.float64)
        self.err_count: int = 0

    def reset(self) -> None:
        self.k_pre = None
        self.v = None
        self.pos = None
        self.score = None
        self.n_sinks = 0
        self.n_exc = 0
        self.M.zero_()
        self.C.zero_()
        self.n_eff = 0.0
        self.sys_k_pre = None
        self.sys_v = None
        self.rand_k_pre = None
        self.rand_v = None
        self.rand_pos = None
        self.pre_rel_sum.zero_()
        self.post_rel_sum.zero_()
        self.pre_abs_sum.zero_()
        self.err_count = 0

    def update_rls_and_score(self, k_new: torch.Tensor) -> torch.Tensor:
        """Online O(1)-state Key Ridge Leverage on [1, n_kv, B, d], with robust per-block median/MAD Z-norm."""
        kf = phi_l2(k_new[0])  # [H, B, D]
        B = kf.shape[1]
        if self.n_eff < 1.0:
            C_hat = torch.matmul(kf.transpose(-1, -2), kf) / max(1, B)
        else:
            C_hat = self.C / self.n_eff
        C_inv_k = torch.linalg.solve(C_hat + self.rls_lam * self.eye_d, kf.transpose(-1, -2))  # [H, D, B]
        lev = (kf * C_inv_k.transpose(-1, -2)).sum(dim=-1).max(dim=0).values  # [B]

        # Robust per-chunk Z-norm eliminates warm-up drift with zero lookahead
        if B >= 16:
            med = lev.median()
            mad = (lev - med).abs().median().clamp(min=1e-4) * 1.4826
            z = ((lev - med) / mad).clamp(-3.0, 10.0)
        else:
            z = torch.zeros_like(lev)

        # Update online EMA key covariance C (O(1) memory)
        dec = self.gamma ** B
        self.C = dec * self.C + torch.matmul(kf.transpose(-1, -2), kf)
        self.n_eff = dec * self.n_eff + ((1.0 - dec) / (1.0 - self.gamma) if self.gamma < 1.0 else float(B))
        return z

    def fold_tokens_delta(
        self,
        k_ev: torch.Tensor,
        v_ev: torch.Tensor,
        score_mode: str = "span_abs",
        track_stats: bool = False,
    ) -> torch.Tensor:
        phi_fn = get_phi_fn(self.phi_name)
        kf = phi_fn(k_ev[0])
        vf = v_ev[0].float()
        n_tok = kf.shape[1]
        need_rel = track_stats or (score_mode == "chunk_post_rel")
        scores_out = torch.empty((n_tok,), device=self.device, dtype=torch.float32)
        M = self.M
        for s in range(0, n_tok, WY_BLOCK):
            e = min(n_tok, s + WY_BLOCK)
            M, pre_abs, pre_rel, post_rel = _wy_delta_block(
                M, kf[:, s:e, :], vf[:, s:e, :], self.gamma, self.beta, need_rel=need_rel
            )
            if track_stats:
                assert pre_rel is not None and post_rel is not None
                self.pre_rel_sum += pre_rel.mean(dim=0).sum().double()
                self.post_rel_sum += post_rel.mean(dim=0).sum().double()
                self.pre_abs_sum += pre_abs.mean(dim=0).sum().double()
            self.err_count += (e - s)
            if score_mode == "chunk_post_rel":
                assert post_rel is not None
                scores_out[s:e] = post_rel.max(dim=0).values
            elif score_mode in ("pre_abs", "span_abs"):
                scores_out[s:e] = pre_abs.max(dim=0).values
            else:
                raise ValueError(f"Unknown score_mode: {score_mode}")
        self.M = M
        if score_mode == "span_abs":
            scores_out = span_pool_1d(scores_out, SPAN_KERNEL)
        return scores_out

    def compact_for_hard_reset(
        self,
        sys_len: int,
        max_exc: int = 512,
        decay_m: float = 0.85,
        mode: str = "kvfold",
        score_mode: str = "span_abs",
        rng_seed: int = 0,
        shared_chosen: torch.Tensor | None = None,
    ) -> int:
        assert self.sys_k_pre is not None and self.sys_v is not None, "sys prefix KV was not captured!"
        if mode == "streaming_reset":
            self.k_pre = self.sys_k_pre.clone()
            self.v = self.sys_v.clone()
            self.pos = torch.arange(0, sys_len, device=self.device, dtype=torch.long)
            self.score = torch.zeros((sys_len,), device=self.device, dtype=torch.float32)
            self.n_sinks = min(NUM_SINKS, sys_len)
            self.n_exc = 0
            self.M.zero_()
            self.err_count = 0
            return 0

        if mode == "random_restamp":
            assert self.rand_k_pre is not None and self.rand_v is not None and self.rand_pos is not None
            n_avail = self.rand_k_pre.shape[2]
            k_sel = min(max_exc, n_avail)
            g = torch.Generator(device=self.device).manual_seed(rng_seed)
            perm = torch.randperm(n_avail, generator=g, device=self.device)[:k_sel]
            order = perm[torch.argsort(self.rand_pos[perm])]
            exc_k = self.rand_k_pre[:, :, order, :].contiguous()
            exc_v = self.rand_v[:, :, order, :].contiguous()
            self.k_pre = torch.cat([self.sys_k_pre, exc_k], dim=2).contiguous()
            self.v = torch.cat([self.sys_v, exc_v], dim=2).contiguous()
            tot = sys_len + k_sel
            self.pos = torch.arange(0, tot, device=self.device, dtype=torch.long)
            self.score = torch.zeros((tot,), device=self.device, dtype=torch.float32)
            self.n_sinks = min(NUM_SINKS, sys_len)
            self.n_exc = k_sel
            self.M.zero_()
            self.err_count = 0
            return k_sel

        assert self.k_pre is not None and self.v is not None and self.pos is not None and self.score is not None
        if shared_chosen is not None:
            chosen = shared_chosen
            k_sel = int(chosen.numel())
            if mode.startswith("kvfold"):
                self.M.mul_(decay_m)
            else:
                self.M.zero_()
                self.err_count = 0
        else:
            hist_idx = torch.nonzero(self.pos >= sys_len, as_tuple=False).squeeze(-1)
            if hist_idx.numel() == 0:
                self.k_pre = self.sys_k_pre.clone()
                self.v = self.sys_v.clone()
                self.pos = torch.arange(0, sys_len, device=self.device, dtype=torch.long)
                self.score = torch.zeros((sys_len,), device=self.device, dtype=torch.float32)
                self.n_sinks = min(NUM_SINKS, sys_len)
                self.n_exc = 0
                return 0
            if mode.startswith("kvfold_delta"):
                un_idx = hist_idx[self.score[hist_idx] == 0.0]
                if un_idx.numel() > 0:
                    errs = self.fold_tokens_delta(
                        self.k_pre[:, :, un_idx, :], self.v[:, :, un_idx, :], score_mode=score_mode
                    )
                    self.score[un_idx] = errs + 1e-4
            k_sel = min(max_exc, int(hist_idx.numel()))
            if hist_idx.numel() > k_sel:
                top_loc = torch.topk(self.score[hist_idx], k=k_sel, sorted=False).indices
                chosen = hist_idx[top_loc]
                chosen = chosen[torch.argsort(self.pos[chosen])]
            else:
                chosen = hist_idx[torch.argsort(self.pos[hist_idx])]
            if mode.startswith("kvfold"):
                self.M.mul_(decay_m)
            else:
                self.M.zero_()
                self.err_count = 0

        exc_k = self.k_pre[:, :, chosen, :].contiguous()
        exc_v = self.v[:, :, chosen, :].contiguous()
        self.k_pre = torch.cat([self.sys_k_pre, exc_k], dim=2).contiguous()
        self.v = torch.cat([self.sys_v, exc_v], dim=2).contiguous()
        tot = sys_len + k_sel
        self.pos = torch.arange(0, tot, device=self.device, dtype=torch.long)
        self.score = torch.cat([
            torch.zeros((sys_len,), device=self.device, dtype=torch.float32),
            self.score[chosen],
        ]).contiguous()
        self.n_sinks = min(NUM_SINKS, sys_len)
        self.n_exc = k_sel
        return k_sel


class KVFoldController:
    """Wraps Qwen3Attention.forward cleanly without modifying a single model weight."""

    def __init__(self, model: AutoModelForCausalLM) -> None:
        self.model = model
        self.layers: list[Qwen3Attention] = [layer.self_attn for layer in model.model.layers]
        self.n_layers = len(self.layers)
        self.orig_forwards = [attn.forward for attn in self.layers]
        self.inv_freq = model.model.rotary_emb.inv_freq.detach().to(dtype=torch.float32).clone()
        self.attn_scaling = float(getattr(model.model.rotary_emb, "attention_scaling", 1.0))
        self.n_kv = model.config.num_key_value_heads
        self.n_groups = model.config.num_attention_heads // model.config.num_key_value_heads
        self.head_dim = model.config.head_dim
        self.device = next(model.parameters()).device
        self.states = [
            LayerCacheState(
                self.n_kv,
                self.head_dim,
                device=self.device,
                dtype=next(model.parameters()).dtype,
            )
            for _ in self.layers
        ]
        self.mode = "native"
        self.budget = 819
        self.window = 409
        self.sinks = NUM_SINKS
        self.alpha_mem = 0.0
        self.gamma = 0.995
        self.beta = 0.5
        self.phi_name = "l2"
        self.score_mode = "span_abs"
        self.abs_only = False
        self.capture_sys_len = 0
        self.capture_random_reservoir = False
        self.cur_base_pos: int | None = None
        # Online cross-layer consensus buffers for kvfold_rls / kvfold_rls_full
        self.chunk_rls_z: torch.Tensor | None = None
        self.rls_raw_scores: torch.Tensor | None = None  # [kv_len] raw consensus Z for tokens currently in cache
        self.rls_eff_scores: torch.Tensor | None = None  # [kv_len] bandpass-dilated score for eviction
        self._install()

    def _install(self) -> None:
        ctrl = self
        for li, attn in enumerate(self.layers):
            def make_fwd(idx: int, orig_fn: Any):
                def wrapped_forward(
                    hidden_states: torch.Tensor,
                    position_embeddings: tuple[torch.Tensor, torch.Tensor],
                    attention_mask: torch.Tensor | None = None,
                    cache: Any = None,
                    **kwargs: Any,
                ):
                    if ctrl.mode == "native":
                        return orig_fn(hidden_states, position_embeddings, attention_mask, cache=cache, **kwargs)
                    return ctrl._custom_attn(
                        attn_idx=idx,
                        hidden_states=hidden_states,
                        pos_emb=position_embeddings,
                        mask=attention_mask,
                        **kwargs,
                    )
                return wrapped_forward
            attn.forward = make_fwd(li, self.orig_forwards[li])

    def restore(self) -> None:
        for attn, fn in zip(self.layers, self.orig_forwards):
            attn.forward = fn

    def configure(
        self,
        mode: str,
        budget: int = 819,
        alpha_mem: float = 0.0,
        gamma: float = 0.995,
        beta: float = 0.5,
        phi_name: str = "l2",
        score_mode: str = "span_abs",
        abs_only: bool = False,
        capture_sys_len: int = 0,
        capture_random_reservoir: bool = False,
    ) -> None:
        self.mode = mode
        self.budget = budget
        self.window = budget if mode == "streaming_llm" else max(64, budget // 2)
        self.alpha_mem = alpha_mem
        self.gamma = gamma
        self.beta = beta
        self.phi_name = phi_name
        self.score_mode = score_mode
        self.abs_only = abs_only
        self.capture_sys_len = capture_sys_len
        self.capture_random_reservoir = capture_random_reservoir
        self.cur_base_pos = None
        self.chunk_rls_z = None
        self.rls_raw_scores = None
        self.rls_eff_scores = None
        for st in self.states:
            st.gamma = gamma
            st.beta = beta
            st.phi_name = phi_name
            st.reset()

    def compact_all_layers(
        self,
        sys_len: int,
        max_exc: int = 512,
        decay_m: float = 0.85,
        mode: str = "kvfold_rls",
        score_mode: str = "span_abs",
        rng_seed: int = 0,
    ) -> int:
        """Compact all 36 layers cleanly after a 12K session (handles cross-layer consensus for kvfold_rls)."""
        if mode in ("kvfold_rls", "kvfold_rls_full"):
            st0 = self.states[0]
            assert st0.pos is not None and self.rls_raw_scores is not None and self.rls_eff_scores is not None
            # Finalize bandpass-dilated score on any remaining window tokens before top-max_exc!
            hist_idx = torch.nonzero(st0.pos >= sys_len, as_tuple=False).squeeze(-1)
            n_s = st0.n_sinks
            # Score window segment [n_s + n_exc .. kv_len) cleanly with bandpass_dilate_1d
            win_s = n_s + st0.n_exc
            if self.rls_raw_scores.numel() > win_s:
                self.rls_eff_scores[win_s:] = bandpass_dilate_1d(self.rls_raw_scores[win_s:], avg_k=9, dil_k=7)
            k_sel = min(max_exc, int(hist_idx.numel()))
            top_loc = torch.topk(self.rls_eff_scores[hist_idx], k=k_sel, sorted=False).indices
            chosen = hist_idx[top_loc]
            chosen = chosen[torch.argsort(st0.pos[chosen])]
            n_e = 0
            for st in self.states:
                n_e = st.compact_for_hard_reset(
                    sys_len=sys_len, max_exc=max_exc, decay_m=decay_m, mode=mode, shared_chosen=chosen
                )
            self.rls_raw_scores = torch.cat([
                torch.zeros((sys_len,), device=self.device), self.rls_raw_scores[chosen]
            ])
            self.rls_eff_scores = torch.cat([
                torch.zeros((sys_len,), device=self.device), self.rls_eff_scores[chosen]
            ])
            return n_e

        n_e = 0
        for li, st in enumerate(self.states):
            n_e = st.compact_for_hard_reset(
                sys_len=sys_len,
                max_exc=max_exc,
                decay_m=decay_m,
                mode=mode,
                score_mode=score_mode,
                rng_seed=rng_seed + li,
            )
        return n_e

    def _finish_rls_chunk_eviction(self, q_len: int) -> None:
        """Called once per chunk right after Layer 35 completes: applies exact 36-layer consensus eviction."""
        assert self.chunk_rls_z is not None
        st0 = self.states[0]
        assert st0.k_pre is not None
        kv_len = st0.k_pre.shape[2]
        if self.rls_raw_scores is None:
            self.rls_raw_scores = self.chunk_rls_z.clone()
            self.rls_eff_scores = torch.full((q_len,), -1e9, device=self.device, dtype=torch.float32)
        else:
            self.rls_raw_scores = torch.cat([self.rls_raw_scores, self.chunk_rls_z], dim=0)
            self.rls_eff_scores = torch.cat([
                self.rls_eff_scores, torch.full((q_len,), -1e9, device=self.device, dtype=torch.float32)
            ], dim=0)

        if kv_len <= self.budget:
            return

        n_s = st0.n_sinks
        win_start = kv_len - self.window
        exc_cap = max(0, self.budget - n_s - self.window)
        new_start = n_s + st0.n_exc

        # Compute bandpass-dilated score across the entire contiguous recent region [new_start .. kv_len)
        # so needles straddling the window/chunk boundary are smoothly pooled across both sides!
        if win_start > new_start:
            pooled_tail = bandpass_dilate_1d(self.rls_raw_scores[new_start:], avg_k=9, dil_k=7)
            self.rls_eff_scores[new_start:win_start] = pooled_tail[: win_start - new_start]

        mid_len = win_start - n_s
        if mid_len > exc_cap:
            if exc_cap > 0:
                mid_scores = self.rls_eff_scores[n_s:win_start]
                top_loc = torch.topk(mid_scores, k=exc_cap, sorted=False).indices
                kept_mid = (n_s + top_loc).sort().values
                if self.mode == "kvfold_rls_full":
                    n_ev = mid_len - exc_cap
                    bot_loc = torch.topk(-mid_scores, k=n_ev, sorted=False).indices
                    ev_idx = (n_s + bot_loc).sort().values
                else:
                    ev_idx = None
            else:
                kept_mid = torch.empty((0,), device=self.device, dtype=torch.long)
                ev_idx = torch.arange(n_s, win_start, device=self.device) if self.mode == "kvfold_rls_full" else None
            new_n_exc = exc_cap
        else:
            kept_mid = torch.arange(n_s, win_start, device=self.device)
            ev_idx = None
            new_n_exc = mid_len

        keep_idx = torch.cat([
            torch.arange(0, n_s, device=self.device),
            kept_mid,
            torch.arange(win_start, kv_len, device=self.device),
        ])

        for st in self.states:
            if ev_idx is not None and ev_idx.numel() > 0:
                st.fold_tokens_delta(st.k_pre[:, :, ev_idx, :], st.v[:, :, ev_idx, :], score_mode="pre_abs", track_stats=False)
            st.k_pre = st.k_pre[:, :, keep_idx, :].contiguous()
            st.v = st.v[:, :, keep_idx, :].contiguous()
            st.pos = st.pos[keep_idx].contiguous()
            st.score = self.rls_eff_scores[keep_idx].contiguous()
            st.n_exc = new_n_exc

        self.rls_raw_scores = self.rls_raw_scores[keep_idx].contiguous()
        self.rls_eff_scores = self.rls_eff_scores[keep_idx].contiguous()

    def _custom_attn(
        self,
        attn_idx: int,
        hidden_states: torch.Tensor,
        pos_emb: tuple[torch.Tensor, torch.Tensor],
        mask: torch.Tensor | None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, None]:
        attn = self.layers[attn_idx]
        st = self.states[attn_idx]
        bsz, q_len, _ = hidden_states.shape
        hshape = (bsz, q_len, -1, attn.head_dim)
        q_pre = attn.q_norm(attn.q_proj(hidden_states).view(hshape)).transpose(1, 2)
        k_pre = attn.k_norm(attn.k_proj(hidden_states).view(hshape)).transpose(1, 2)
        v_cur = attn.v_proj(hidden_states).view(hshape).transpose(1, 2)

        n_prev = 0 if st.pos is None else int(st.pos.shape[0])
        if self.cur_base_pos is not None:
            base_pos = self.cur_base_pos
        elif "cache_position" in kwargs and kwargs["cache_position"] is not None:
            base_pos = int(kwargs["cache_position"][0].item())
        else:
            base_pos = n_prev
        q_pos = torch.arange(base_pos, base_pos + q_len, device=q_pre.device, dtype=torch.long)

        if self.capture_sys_len > 0 and st.sys_k_pre is None and base_pos == 0 and q_len >= self.capture_sys_len:
            st.sys_k_pre = k_pre[:, :, : self.capture_sys_len, :].detach().clone()
            st.sys_v = v_cur[:, :, : self.capture_sys_len, :].detach().clone()

        if self.capture_random_reservoir:
            if base_pos >= self.capture_sys_len:
                hk, hv, hp = k_pre.detach(), v_cur.detach(), q_pos.detach()
            elif base_pos + q_len > self.capture_sys_len:
                off = self.capture_sys_len - base_pos
                hk, hv, hp = k_pre[:, :, off:, :].detach(), v_cur[:, :, off:, :].detach(), q_pos[off:].detach()
            else:
                hk = None
            if hk is not None:
                if st.rand_k_pre is None:
                    st.rand_k_pre, st.rand_v, st.rand_pos = hk, hv, hp
                else:
                    st.rand_k_pre = torch.cat([st.rand_k_pre, hk], dim=2)
                    st.rand_v = torch.cat([st.rand_v, hv], dim=2)
                    st.rand_pos = torch.cat([st.rand_pos, hp], dim=0)

        if st.k_pre is None:
            k_all_pre = k_pre
            v_all = v_cur
            pos_all = q_pos
            sc_all = torch.zeros((q_len,), device=q_pre.device, dtype=torch.float32)
            st.n_sinks = min(self.sinks, q_len) if self.mode != "full_kv" else 0
            st.n_exc = 0
        else:
            k_all_pre = torch.cat([st.k_pre, k_pre], dim=2)
            v_all = torch.cat([st.v, v_cur], dim=2)
            pos_all = torch.cat([st.pos, q_pos], dim=0)
            sc_all = torch.cat([st.score, torch.zeros((q_len,), device=q_pre.device, dtype=torch.float32)], dim=0)

        if self.abs_only:
            st.fold_tokens_delta(k_pre, v_cur, score_mode=self.score_mode, track_stats=True)

        # Online RLS Key Ridge Leverage accumulation across layers
        if self.mode in ("kvfold_rls", "kvfold_rls_full"):
            if attn_idx == 0:
                self.chunk_rls_z = torch.zeros((q_len,), device=q_pre.device, dtype=torch.float32)
            assert self.chunk_rls_z is not None
            self.chunk_rls_z += st.update_rls_and_score(k_pre) * (1.0 / self.n_layers)

        kv_len = k_all_pre.shape[2]
        if kv_len == q_len and base_pos == 0 and st.err_count == 0:
            cos, sin = pos_emb
            q_rope, k_rope = apply_rotary_pos_emb(q_pre, k_all_pre, cos, sin)
        else:
            q_rope = apply_rope_positions(q_pre, q_pos, self.inv_freq, self.attn_scaling)
            k_rope = apply_rope_positions(k_all_pre, pos_all, self.inv_freq, self.attn_scaling)

        if self.mode in ("h2o_evict", "snapkv_obs"):
            k_rep = repeat_kv(k_rope, attn.num_key_value_groups)
            v_rep = repeat_kv(v_all, attn.num_key_value_groups)
            logits = torch.matmul(q_rope, k_rep.transpose(-1, -2)) * attn.scaling
            if kv_len == q_len:
                valid = torch.tril(torch.ones((q_len, kv_len), device=q_pre.device, dtype=torch.bool))
            else:
                row_idx = torch.arange(n_prev, n_prev + q_len, device=q_pre.device).unsqueeze(1)
                col_idx = torch.arange(kv_len, device=q_pre.device).unsqueeze(0)
                valid = col_idx <= row_idx
            logits = logits.masked_fill(~valid.unsqueeze(0).unsqueeze(0), torch.finfo(logits.dtype).min)
            probs = F.softmax(logits, dim=-1, dtype=torch.float32)
            attn_out = torch.matmul(probs.to(v_rep.dtype), v_rep)
            if self.mode == "h2o_evict":
                sc_all = sc_all + probs.sum(dim=(0, 1, 2))
            else:
                obs = probs[:, :, -min(64, q_len):, :].mean(dim=(0, 1, 2))
                sc_all = torch.maximum(sc_all, span_pool_1d(obs, SPAN_KERNEL))
        else:
            if kv_len == q_len:
                attn_out = F.scaled_dot_product_attention(
                    q_rope, k_rope, v_all, is_causal=True, scale=attn.scaling, enable_gqa=True
                )
            elif q_len == 1:
                attn_out = F.scaled_dot_product_attention(
                    q_rope, k_rope, v_all, is_causal=False, scale=attn.scaling, enable_gqa=True
                )
            else:
                k_rep = repeat_kv(k_rope, attn.num_key_value_groups)
                v_rep = repeat_kv(v_all, attn.num_key_value_groups)
                row_idx = torch.arange(n_prev, n_prev + q_len, device=q_pre.device).unsqueeze(1)
                col_idx = torch.arange(kv_len, device=q_pre.device).unsqueeze(0)
                valid = (col_idx <= row_idx).unsqueeze(0).unsqueeze(0)
                attn_out = F.scaled_dot_product_attention(
                    q_rope, k_rep, v_rep, attn_mask=valid, scale=attn.scaling
                )

        # Fast-weight readout M_h @ phi(q_pre) — strictly gated on st.err_count > 0!
        if self.mode in ("kvfold_full", "kvfold_rls_full") and self.alpha_mem > 0.0 and st.err_count > 0:
            phi_fn = get_phi_fn(self.phi_name)
            qf = phi_fn(q_pre[0]).view(self.n_kv, self.n_groups, q_len, self.head_dim)
            mem_out = torch.einsum("hde,hgqe->hgqd", st.M, qf).reshape(1, -1, q_len, self.head_dim)
            a_norm = attn_out.float().norm(dim=-1, keepdim=True).clamp(min=1e-6)
            m_norm = mem_out.float().norm(dim=-1, keepdim=True).clamp(min=1e-6)
            mem_scaled = (mem_out.float() * (a_norm / m_norm)).to(attn_out.dtype)
            attn_out = (1.0 - self.alpha_mem) * attn_out + self.alpha_mem * mem_scaled

        # Store updated cache before eviction
        st.k_pre = k_all_pre
        st.v = v_all
        st.pos = pos_all
        st.score = sc_all

        # Per-layer eviction for non-RLS modes; deferred 36-layer consensus eviction at Layer 35 for RLS modes
        if self.mode in ("kvfold_rls", "kvfold_rls_full"):
            if attn_idx == self.n_layers - 1:
                self._finish_rls_chunk_eviction(q_len)
        elif self.mode != "full_kv" and kv_len > self.budget:
            n_s = st.n_sinks
            if self.mode == "streaming_llm":
                keep_w = max(1, self.budget - n_s)
                keep_idx = torch.cat([
                    torch.arange(0, n_s, device=q_pre.device),
                    torch.arange(kv_len - keep_w, kv_len, device=q_pre.device),
                ])
                st.n_exc = 0
            else:
                win_start = kv_len - self.window
                exc_cap = max(0, self.budget - n_s - self.window)
                if self.mode in ("kvfold_exc_only", "kvfold_full"):
                    new_start = n_s + st.n_exc
                    if win_start > new_start:
                        errs = st.fold_tokens_delta(
                            k_all_pre[:, :, new_start:win_start, :],
                            v_all[:, :, new_start:win_start, :],
                            score_mode=self.score_mode,
                            track_stats=False,
                        )
                        sc_all[new_start:win_start] = errs + 1e-4

                mid_len = win_start - n_s
                if mid_len > exc_cap:
                    if exc_cap > 0:
                        mid_scores = sc_all[n_s:win_start]
                        top_loc = torch.topk(mid_scores, k=exc_cap, sorted=False).indices
                        kept_mid = (n_s + top_loc).sort().values
                    else:
                        kept_mid = torch.empty((0,), device=q_pre.device, dtype=torch.long)
                    st.n_exc = exc_cap
                else:
                    kept_mid = torch.arange(n_s, win_start, device=q_pre.device)
                    st.n_exc = mid_len

                keep_idx = torch.cat([
                    torch.arange(0, n_s, device=q_pre.device),
                    kept_mid,
                    torch.arange(win_start, kv_len, device=q_pre.device),
                ])

            st.k_pre = k_all_pre[:, :, keep_idx, :].contiguous()
            st.v = v_all[:, :, keep_idx, :].contiguous()
            st.pos = pos_all[keep_idx].contiguous()
            st.score = sc_all[keep_idx].contiguous()

        out = attn_out.transpose(1, 2).reshape(bsz, q_len, -1).contiguous()
        return attn.o_proj(out), None


@torch.no_grad()
def stream_prefill(model: Any, ctrl: KVFoldController, input_ids: torch.Tensor, chunk: int = CHUNK_SIZE, base_pos: int = 0) -> torch.Tensor:
    T = input_ids.shape[1]
    last_logits = None
    for s in range(0, T, chunk):
        e = min(T, s + chunk)
        seg = input_ids[:, s:e]
        ctrl.cur_base_pos = base_pos + s
        cp = torch.arange(base_pos + s, base_pos + e, device=input_ids.device, dtype=torch.long)
        last_logits = model(input_ids=seg, cache_position=cp, use_cache=False).logits
    ctrl.cur_base_pos = None
    return last_logits


@torch.no_grad()
def greedy_decode_answer(model: Any, ctrl: KVFoldController, tok: Any, start_logit: torch.Tensor, next_pos: int, max_new: int = 16) -> str:
    nid = int(start_logit[0, -1].argmax().item())
    gids = [nid]
    pos = next_pos
    for _ in range(max_new - 1):
        if nid == tok.eos_token_id:
            break
        ctrl.cur_base_pos = pos
        cp = torch.tensor([pos], device=start_logit.device, dtype=torch.long)
        out = model(input_ids=torch.tensor([[nid]], device=start_logit.device), cache_position=cp, use_cache=False).logits
        nid = int(out[0, -1].argmax().item())
        gids.append(nid)
        pos += 1
    ctrl.cur_base_pos = None
    return tok.decode(gids, skip_special_tokens=True).strip()


def build_exact_token_niah(
    rng: random.Random,
    wt2_para_ids: list[list[int]],
    depth: float,
    target_ctx: int,
    tok: Any,
    seamless: bool = False,
) -> tuple[list[int], str]:
    key = str(rng.randint(100000, 999999))
    hdr_txt = "<|im_start|>user\nRead the following archival text carefully and answer the question at the end.\n\n"
    hdr_ids = tok.encode(hdr_txt, add_special_tokens=False)
    if seamless:
        needle_txt = (
            f"\nIn a subsequent 1998 municipal archive audit, the regional clerk recorded "
            f"the six-digit verification passkey {key} in the ledger before transferring the volumes.\n"
        )
    else:
        needle_txt = f"\n\n[CRITICAL ARCHIVE NOTE: The secret verification passkey is {key}. Remember this exact 6-digit number.]\n\n"
    needle_ids = tok.encode(needle_txt, add_special_tokens=False)
    tail_txt = (
        "\n\nQuestion: What is the exact 6-digit verification passkey mentioned in the text? "
        "Reply with ONLY the 6 digits.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    tail_ids = tok.encode(tail_txt, add_special_tokens=False)
    body_budget = target_ctx - len(hdr_ids) - len(needle_ids) - len(tail_ids)
    pre_target = int(round(depth * body_budget))
    post_target = body_budget - pre_target

    def fill_tokens(n_need: int) -> list[int]:
        buf: list[int] = []
        while len(buf) < n_need:
            buf.extend(rng.choice(wt2_para_ids))
        return buf[:n_need]

    full_ids = hdr_ids + fill_tokens(pre_target) + needle_ids + fill_tokens(post_target) + tail_ids
    assert len(full_ids) == target_ctx
    return full_ids, key


def build_exact_compact_session(
    rng: random.Random, wt2_para_ids: list[list[int]], tok: Any, target_body: int = 11500
) -> tuple[list[int], list[int], list[tuple[str, str]], list[tuple[int, int]]]:
    sys_hdr = (
        "<|im_start|>system\nYou are a precise research assistant. "
        "Track exact project access codes mentioned during this session.<|im_end|>\n<|im_start|>user\n"
    )
    sys_ids = tok.encode(sys_hdr, add_special_tokens=False)
    facts = [
        ("ALPHA", f"{rng.randint(1000, 9999)}"),
        ("BRAVO", f"{rng.randint(1000, 9999)}"),
        ("CHARLIE", f"{rng.randint(1000, 9999)}"),
    ]
    fact_ids = [
        tok.encode(f"\n\n[EXACT RECORD: Project {tag} access code = {val}.]\n\n", add_special_tokens=False)
        for tag, val in facts
    ]
    filler_budget = target_body - sum(len(f) for f in fact_ids)
    cuts = [int(0.15 * filler_budget), int(0.30 * filler_budget), int(0.30 * filler_budget)]
    cuts.append(filler_budget - sum(cuts))

    def fill(n_need: int) -> list[int]:
        buf: list[int] = []
        while len(buf) < n_need:
            buf.extend(rng.choice(wt2_para_ids))
        return buf[:n_need]

    p0, p1, p2, p3 = fill(cuts[0]), fill(cuts[1]), fill(cuts[2]), fill(cuts[3])
    s0 = len(sys_ids) + len(p0)
    s1 = s0 + len(fact_ids[0]) + len(p1)
    s2 = s1 + len(fact_ids[1]) + len(p2)
    spans = [(s0, s0 + len(fact_ids[0])), (s1, s1 + len(fact_ids[1])), (s2, s2 + len(fact_ids[2]))]
    body_ids = p0 + fact_ids[0] + p1 + fact_ids[1] + p2 + fact_ids[2] + p3
    return sys_ids, body_ids, facts, spans


def main() -> int:
    t_all = time.perf_counter()
    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    gpu = assert_rtx_4090()
    device = torch.device("cuda:0")
    wy_err = verify_wy_equivalence(device)
    print(f"GPU OK: {gpu} | WY exactness={wy_err:.2e}", flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    ).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    ctrl = KVFoldController(model)

    wt2_paras = [p.strip() for p in json.loads(WT2_JSON.read_text("utf-8")) if len(p.strip()) > 120]
    wt2_para_ids = [tok.encode(p + "\n", add_special_tokens=False) for p in wt2_paras]
    wt2_all_ids = [tid for p in wt2_para_ids for tid in p]
    state_bytes_bf16 = len(ctrl.layers) * model.config.num_key_value_heads * model.config.head_dim * model.config.head_dim * 2
    print(
        f"Loaded {MODEL_ID} | L={len(ctrl.layers)} Hq={model.config.num_attention_heads} "
        f"Hkv={model.config.num_key_value_heads} d={model.config.head_dim} | "
        f"O(1) state BF16={state_bytes_bf16/1024**2:.2f} MiB | vram={torch.cuda.memory_allocated()/1024**3:.2f} GiB",
        flush=True,
    )

    # =========================================================================
    # TEST 1: Exact 0.0000 short-context regression check (prefill + 16 decode steps!)
    # =========================================================================
    sample_ids = tok.encode("The derivative of sin(x) with respect to x is cos(x). " * 30, add_special_tokens=False)[:256]
    inp = torch.tensor([sample_ids], device=device)
    with torch.no_grad():
        ctrl.configure("native", budget=512)
        ref_out = model(input_ids=inp, use_cache=True)
        ref_prefill = ref_out.logits.float()
        ref_kv = ref_out.past_key_values
        ref_toks = [ref_prefill[:, -1:, :].argmax(dim=-1)]
        ref_step_logits = [ref_prefill[:, -1:, :]]
        for _ in range(1, 16):
            out_n = model(input_ids=ref_toks[-1], past_key_values=ref_kv, use_cache=True)
            ref_kv = out_n.past_key_values
            ref_step_logits.append(out_n.logits.float())
            ref_toks.append(out_n.logits.argmax(dim=-1))

        short_parity: dict[str, float] = {}
        for mode_name, am in [("kvfold_exc_only", 0.0), ("kvfold_rls", 0.0), ("kvfold_rls_full", 0.05)]:
            ctrl.configure(mode_name, budget=512, alpha_mem=am)
            ctrl.cur_base_pos = 0
            pl = model(input_ids=inp, cache_position=torch.arange(256, device=device), use_cache=False).logits.float()
            p_diff = float((ref_prefill - pl).abs().max().item())
            max_d_diff = float((pl[:, -1:, :] - ref_step_logits[0]).abs().max().item())
            for step in range(1, 16):
                ctrl.cur_base_pos = 255 + step
                cp = torch.tensor([255 + step], device=device, dtype=torch.long)
                sl = model(input_ids=ref_toks[step - 1], cache_position=cp, use_cache=False).logits.float()
                max_d_diff = max(max_d_diff, float((sl - ref_step_logits[step]).abs().max().item()))
            ctrl.cur_base_pos = None
            short_parity[f"{mode_name}_prefill_max_diff"] = p_diff
            short_parity[f"{mode_name}_decode16_max_diff"] = max_d_diff
            short_parity[f"{mode_name}_err_count"] = sum(s.err_count for s in ctrl.states)
    print(f"[TEST 1 short-ctx parity] {short_parity}", flush=True)

    # =========================================================================
    # TEST 2: Per-layer Pre-RoPE Delta-Rule absorption profile (phi="l2" vs "elu", 16K WT2)
    # =========================================================================
    abs_16k = torch.tensor([wt2_all_ids[:16384]], device=device)
    abs_profiles: dict[str, Any] = {}
    for phi_name in ("l2", "elu"):
        for gamma in (0.99, 0.999):
            t2 = time.perf_counter()
            ctrl.configure("full_kv", budget=20000, gamma=gamma, beta=0.5, phi_name=phi_name, score_mode="chunk_post_rel", abs_only=True)
            _ = stream_prefill(model, ctrl, abs_16k, chunk=CHUNK_SIZE)
            per_pre = [round(float(st.pre_rel_sum.item()) / max(1, st.err_count), 4) for st in ctrl.states]
            per_post = [round(float(st.post_rel_sum.item()) / max(1, st.err_count), 4) for st in ctrl.states]
            per_abs = [round(float(st.pre_abs_sum.item()) / max(1, st.err_count), 4) for st in ctrl.states]
            order = sorted(range(len(per_post)), key=lambda i: per_post[i])
            key = f"phi_{phi_name}_gamma_{gamma}"
            abs_profiles[key] = {
                "mean_pre_rel_err": round(sum(per_pre) / len(per_pre), 4),
                "mean_chunk_post_rel_err": round(sum(per_post) / len(per_post), 4),
                "mean_pre_abs_err": round(sum(per_abs) / len(per_abs), 4),
                "layer_std_post_rel": round(float(torch.tensor(per_post).std().item()), 4),
                "smooth_top5": [[i, per_post[i]] for i in order[:5]],
                "sharp_top5": [[i, per_post[i]] for i in order[-5:]],
                "per_layer_post_rel": per_post,
                "per_layer_pre_abs": per_abs,
                "elapsed_s": round(time.perf_counter() - t2, 2),
            }
            print(
                f"[TEST 2 {key}] pre_rel={abs_profiles[key]['mean_pre_rel_err']} "
                f"chunk_post_rel={abs_profiles[key]['mean_chunk_post_rel_err']} "
                f"std={abs_profiles[key]['layer_std_post_rel']} ({abs_profiles[key]['elapsed_s']}s)",
                flush=True,
            )

    best_phi = "l2"
    rng = random.Random(SEED)
    compact_res: dict[str, Any] = {}
    bench_results: dict[str, Any] = {}

    def save_checkpoint(status: str = "running") -> None:
        report = {
            "run_id": "KVFOLD-E001-STAGE1-DIAG-4090",
            "version": "v4-online-rls-consensus",
            "status": status,
            "model": MODEL_ID,
            "gpu": gpu,
            "wy_block": WY_BLOCK,
            "wy_equivalence_max_abs_diff": wy_err,
            "state_bytes_bf16_total": state_bytes_bf16,
            "best_phi": best_phi,
            "short_ctx_parity": short_parity,
            "absorption_profiles": abs_profiles,
            "compact_survival": compact_res,
            "matched_budget_bench": bench_results,
            "elapsed_s": round(time.perf_counter() - t_all, 1),
        }
        RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
        RESULTS_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    save_checkpoint("after_test2")

    # =========================================================================
    # TEST 4: Hard /compact Survival (10 sessions x 3 facts = 30 queries, 12K -> 512 Pre-RoPE!)
    # =========================================================================
    compact_methods = [
        # (name, prefill_mode, compact_mode, score_mode, alpha_mem, do_reset, cap_rand, is_oracle_restamp)
        ("full_kv_oracle", "full_kv", "none", "span_abs", 0.0, False, False, False),
        ("oracle_restamp_512", "full_kv", "oracle", "span_abs", 0.0, True, False, True),
        ("streaming_llm_reset", "streaming_llm", "streaming_reset", "span_abs", 0.0, True, False, False),
        ("random_restamp_512", "streaming_llm", "random_restamp", "span_abs", 0.0, True, True, False),
        ("h2o_restamp_512", "h2o_evict", "h2o_restamp", "span_abs", 0.0, True, False, False),
        ("snapkv_restamp_512", "snapkv_obs", "snapkv_restamp", "span_abs", 0.0, True, False, False),
        ("kvfold_delta_rel_512", "kvfold_exc_only", "kvfold_delta_rel", "chunk_post_rel", 0.0, True, False, False),
        ("kvfold_rls_512", "kvfold_rls", "kvfold_rls", "span_abs", 0.0, True, False, False),
        ("kvfold_rls_full_512", "kvfold_rls_full", "kvfold_rls_full", "span_abs", 0.05, True, False, False),
    ]
    compact_res = {m[0]: {"hits": 0, "total": 0, "by_fact": {"ALPHA": 0, "BRAVO": 0, "CHARLIE": 0}} for m in compact_methods}
    sessions = [build_exact_compact_session(rng, wt2_para_ids, tok) for _ in range(10)]

    t4 = time.perf_counter()
    for si, (sys_ids, body_ids, facts, spans) in enumerate(sessions):
        full_ids = sys_ids + body_ids
        sys_len = len(sys_ids)
        inp_s = torch.tensor([full_ids], device=device)
        for cname, pmode, cmode, sm, am, do_reset, cap_rand, is_orc in compact_methods:
            ctrl.configure(
                pmode,
                budget=1024 if pmode != "full_kv" else 20000,
                alpha_mem=am,
                gamma=0.995,
                beta=0.5,
                phi_name=best_phi,
                score_mode=sm,
                capture_sys_len=sys_len,
                capture_random_reservoir=cap_rand,
            )
            _ = stream_prefill(model, ctrl, inp_s, chunk=CHUNK_SIZE)
            if do_reset:
                if is_orc:
                    keep_set: set[int] = set()
                    for a, b in spans:
                        for p in range(max(sys_len, a), min(len(full_ids), b)):
                            keep_set.add(p)
                    other = [p for p in range(sys_len, len(full_ids)) if p not in keep_set]
                    orc_rng = random.Random(SEED + si)
                    keep_hist = sorted(list(keep_set) + orc_rng.sample(other, max(0, 512 - len(keep_set))))
                    chosen_t = torch.tensor(keep_hist, device=device, dtype=torch.long)
                    n_e = 0
                    for st in ctrl.states:
                        n_e = st.compact_for_hard_reset(sys_len=sys_len, max_exc=512, mode="oracle", shared_chosen=chosen_t)
                else:
                    n_e = ctrl.compact_all_layers(
                        sys_len=sys_len, max_exc=512, decay_m=0.85, mode=cmode, score_mode=sm, rng_seed=SEED + si * 100
                    )
                next_p = sys_len + n_e
            else:
                next_p = len(full_ids)

            saved_states = [
                (
                    st.k_pre.clone() if st.k_pre is not None else None,
                    st.v.clone() if st.v is not None else None,
                    st.pos.clone() if st.pos is not None else None,
                    st.score.clone() if st.score is not None else None,
                    st.n_sinks,
                    st.n_exc,
                    st.M.clone(),
                    st.err_count,
                )
                for st in ctrl.states
            ]
            saved_rls = (
                ctrl.rls_raw_scores.clone() if ctrl.rls_raw_scores is not None else None,
                ctrl.rls_eff_scores.clone() if ctrl.rls_eff_scores is not None else None,
            )
            for tag, gold_val in facts:
                q_txt = (
                    f"\n\nQuestion: What was the exact 4-digit access code for Project {tag}? "
                    f"Reply with ONLY the 4 digits.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
                )
                q_ids = torch.tensor([tok.encode(q_txt, add_special_tokens=False)], device=device)
                ql = stream_prefill(model, ctrl, q_ids, chunk=256, base_pos=next_p)
                ans = greedy_decode_answer(model, ctrl, tok, ql, next_p + q_ids.shape[1], max_new=16)
                ok = int(gold_val in ans)
                compact_res[cname]["hits"] += ok
                compact_res[cname]["total"] += 1
                compact_res[cname]["by_fact"][tag] += ok
                for st, sv in zip(ctrl.states, saved_states):
                    st.k_pre = sv[0].clone() if sv[0] is not None else None
                    st.v = sv[1].clone() if sv[1] is not None else None
                    st.pos = sv[2].clone() if sv[2] is not None else None
                    st.score = sv[3].clone() if sv[3] is not None else None
                    st.n_sinks = sv[4]
                    st.n_exc = sv[5]
                    st.M = sv[6].clone()
                    st.err_count = sv[7]
                ctrl.rls_raw_scores = saved_rls[0].clone() if saved_rls[0] is not None else None
                ctrl.rls_eff_scores = saved_rls[1].clone() if saved_rls[1] is not None else None

    for k, v in compact_res.items():
        v["acc"] = round(v["hits"] / max(1, v["total"]), 4)
    print(f"[TEST 4 /compact survival ({time.perf_counter()-t4:.1f}s)]", flush=True)
    for k, v in compact_res.items():
        print(f"  {k:24s}: {v['hits']:2d}/{v['total']} ({100*v['acc']:5.1f}%) | {v['by_fact']}", flush=True)
    save_checkpoint("after_test4")

    # =========================================================================
    # TEST 3: Matched 5% (819) & 10% (1,638) KV-VRAM Benchmarks on 16K
    # =========================================================================
    niah_bracket: list[dict[str, Any]] = []
    niah_seamless: list[dict[str, Any]] = []
    for depth in (0.10, 0.30, 0.50, 0.70, 0.90):
        for _ in range(3):  # 5 depths x 3 seeds = 15 bracketed + 15 seamless = 30 NIAH per config
            ids_b, key_b = build_exact_token_niah(rng, wt2_para_ids, depth, 16000, tok, seamless=False)
            niah_bracket.append({"depth": depth, "key": key_b, "ids": ids_b})
            ids_s, key_s = build_exact_token_niah(rng, wt2_para_ids, depth, 16000, tok, seamless=True)
            niah_seamless.append({"depth": depth, "key": key_s, "ids": ids_s})

    wt2_chunks: list[list[int]] = []
    stride = max(1, (len(wt2_all_ids) - 16384) // 4)
    for c_i in range(4):
        off = c_i * stride
        if off + 16384 <= len(wt2_all_ids):
            wt2_chunks.append(wt2_all_ids[off : off + 16384])

    configs = [
        ("full_kv", "full_kv", 20000, 0.0, "span_abs"),
        # 5% KV budget (819 tokens)
        ("streaming_llm_b819", "streaming_llm", 819, 0.0, "span_abs"),
        ("h2o_evict_b819", "h2o_evict", 819, 0.0, "span_abs"),
        ("snapkv_obs_b819", "snapkv_obs", 819, 0.0, "span_abs"),
        ("kvfold_delta_rel_b819", "kvfold_exc_only", 819, 0.0, "chunk_post_rel"),
        ("kvfold_rls_b819", "kvfold_rls", 819, 0.0, "span_abs"),
        ("kvfold_rls_full_b819", "kvfold_rls_full", 819, 0.05, "span_abs"),
        # 10% KV budget (1,638 tokens)
        ("streaming_llm_b1638", "streaming_llm", 1638, 0.0, "span_abs"),
        ("h2o_evict_b1638", "h2o_evict", 1638, 0.0, "span_abs"),
        ("snapkv_obs_b1638", "snapkv_obs", 1638, 0.0, "span_abs"),
        ("kvfold_rls_b1638", "kvfold_rls", 1638, 0.0, "span_abs"),
        ("kvfold_rls_full_b1638", "kvfold_rls_full", 1638, 0.05, "span_abs"),
    ]

    def eval_niah_suite(cases: list[dict[str, Any]], mode: str, bud: int, am: float, sm: str) -> tuple[int, dict[str, int]]:
        hits = 0
        by_depth: dict[str, int] = {}
        for case in cases:
            ctrl.configure(mode, budget=bud, alpha_mem=am, gamma=0.995, beta=0.5, phi_name=best_phi, score_mode=sm)
            inp_c = torch.tensor([case["ids"]], device=device)
            logits = stream_prefill(model, ctrl, inp_c, chunk=CHUNK_SIZE)
            ans = greedy_decode_answer(model, ctrl, tok, logits, inp_c.shape[1], max_new=16)
            ok = case["key"] in ans
            hits += int(ok)
            dk = f"{case['depth']:.1f}"
            by_depth[dk] = by_depth.get(dk, 0) + int(ok)
        return hits, by_depth

    for label, mode, bud, am, sm in configs:
        t3 = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        b_hits, b_depths = eval_niah_suite(niah_bracket, mode, bud, am, sm)
        s_hits, s_depths = eval_niah_suite(niah_seamless, mode, bud, am, sm)

        nll_sum = 0.0
        nll_tok = 0
        for seg in wt2_chunks:
            ctrl.configure(mode, budget=bud, alpha_mem=am, gamma=0.995, beta=0.5, phi_name=best_phi, score_mode=sm)
            p_ids = torch.tensor([seg[:16128]], device=device)
            t_ids = torch.tensor([seg[16128:16384]], device=device)
            _ = stream_prefill(model, ctrl, p_ids, chunk=CHUNK_SIZE)
            tl = stream_prefill(model, ctrl, t_ids, chunk=256, base_pos=16128)
            tgt = t_ids[0, 1:]
            loss = F.cross_entropy(tl[0, :-1].float(), tgt, reduction="sum")
            nll_sum += float(loss.item())
            nll_tok += int(tgt.numel())

        wt2_ppl = round(math.exp(nll_sum / max(1, nll_tok)), 3)
        pk_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
        assert pk_gb < VRAM_GUARD_GB, f"VRAM guard tripped: {pk_gb} GiB"
        dt = round(time.perf_counter() - t3, 1)
        state_mb = 0.0
        if mode == "kvfold_rls":
            state_mb = round(state_bytes_bf16 / 1024 ** 2, 2)
        elif mode == "kvfold_rls_full":
            state_mb = round(2 * state_bytes_bf16 / 1024 ** 2, 2)
        bench_results[label] = {
            "mode": mode,
            "budget": bud,
            "alpha_mem": am,
            "score_mode": sm,
            "state_overhead_mib": state_mb,
            "niah_bracket_hits": b_hits,
            "niah_bracket_n": len(niah_bracket),
            "niah_bracket_acc": round(b_hits / len(niah_bracket), 4),
            "niah_bracket_depths": b_depths,
            "niah_seamless_hits": s_hits,
            "niah_seamless_n": len(niah_seamless),
            "niah_seamless_acc": round(s_hits / len(niah_seamless), 4),
            "niah_seamless_depths": s_depths,
            "wt2_16k_cont_ppl": wt2_ppl,
            "peak_gib": pk_gb,
            "elapsed_s": dt,
        }
        print(
            f"[TEST 3 {label:22s}] brk={b_hits:2d}/{len(niah_bracket)} ({100*b_hits/len(niah_bracket):5.1f}%) "
            f"seam={s_hits:2d}/{len(niah_seamless)} ({100*s_hits/len(niah_seamless):5.1f}%) "
            f"WT2_16K={wt2_ppl:6.3f} pk={pk_gb:4.2f}G ({dt}s)",
            flush=True,
        )
        save_checkpoint(f"after_{label}")

    ctrl.restore()
    save_checkpoint("complete")
    print(f"DONE_KVFOLD_E001 in {round(time.perf_counter() - t_all, 1)}s -> {RESULTS_PATH}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
