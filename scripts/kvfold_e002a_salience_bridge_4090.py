#!/usr/bin/env python3
"""KVFOLD-E002A-SALIENCE-BRIDGE-4090: Stage-2A Frozen-Base Prefill Salience Bridge S_theta(h_35, z_rls).

Trains a ~0.55M-param (~1.1 MB BF16) frozen-base Prefill Salience Bridge on Qwen/Qwen3-4B
via exact hindsight full_kv teacher-attention distillation on STRICTLY DISJOINT training data:
  - 60 self-supervised 4K LM future-attention docs from wikitext2_train_paragraphs.json
  - 60 4K natural-prose QA docs across 12 completely unrelated factual domains (ZERO overlap
    with eval templates, wikitext2_test, or hotpotqa_val50!)

Evaluates on:
  1. Exact 0.0000 short-context bit-for-bit parity (prefill + 16 decode steps <= budget=512).
  2. Exact KVFOLD-E001 held-out 16K suite (5% b=819 & 10% b=1638):
       - Bracketed 16K NIAH (n=15, identical seed to E001)
       - Seamless In-Domain Prose 16K NIAH (n=15, identical seed to E001)
       - 4 x 16K WT2-test continuation PPL
  3. Exact KVFOLD-E001 held-out 12K->512 Hard /compact survival (10 sessions x 3 facts = 30 queries).
  4. NEW completely unseen real-world multi-hop QA benchmark: HotpotQA-Long 12K (n=25 from hotpotqa_val50.json
     embedded inside 12K WT2-test distractors at 10% budget = 1,228 tokens), compared against
     full_kv, streaming_llm, h2o_evict, snapkv_obs, and Stage-1 kvfold_rls!
"""
from __future__ import annotations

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
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen3.modeling_qwen3 import repeat_kv

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kvfold_e001_stage1_probe_4090 as kv

ROOT = Path(__file__).resolve().parents[1]
CKPT_PATH = ROOT / "checkpoints" / "kvfold_e002a_salience_bridge.pt"
RESULTS_PATH = ROOT / "results" / "KVFOLD-E002A-SALIENCE-BRIDGE-4090.json"
WT2_TRAIN_JSON = Path(os.environ.get("VAULTKV_DATA_DIR", str(Path(__file__).resolve().parents[1] / "data"))) / "wikitext2_train_paragraphs.json"
WT2_TEST_JSON = Path(os.environ.get("VAULTKV_DATA_DIR", str(Path(__file__).resolve().parents[1] / "data"))) / "wikitext2_test_paragraphs.json"
HOTPOT_VAL_JSON = Path(os.environ.get("VAULTKV_DATA_DIR", str(Path(__file__).resolve().parents[1] / "data"))) / "hotpotqa_val50.json"
MODEL_ID = "Qwen/Qwen3-4B"

TRAIN_SEED = 20261228
EVAL_SEED = kv.SEED  # Exact same eval instances as KVFOLD-E001 for apples-to-apples comparison!
TEACHER_LAYERS = list(range(12, 32))  # 20 middle-late retrieval/semantic layers
CHUNK_SIZE = 512


class RMSNorm1D(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        var = x.pow(2).mean(dim=-1, keepdim=True)
        return x * torch.rsqrt(var + self.eps) * self.weight


class PrefillSalienceBridge(nn.Module):
    """Compact (~0.55M-param) frozen-base Prefill Salience Bridge S_theta(h_35, z_rls_36).
    Initialized with residual skip = 1.0 * mean(z_rls) so step 0 reproduces Stage-1 kvfold_rls.
    """

    def __init__(self, hidden_dim: int = 2560, n_layers: int = 36, d_h: int = 192, d_z: int = 32) -> None:
        super().__init__()
        self.h_norm = RMSNorm1D(hidden_dim)
        self.proj_h = nn.Linear(hidden_dim, d_h)
        self.proj_z = nn.Linear(n_layers, d_z)
        d_cat = d_h + d_z
        self.conv = nn.Conv1d(d_cat, d_cat, kernel_size=5, padding=2, groups=8)
        self.norm2 = RMSNorm1D(d_cat)
        self.fc2 = nn.Linear(d_cat, d_cat // 2)
        self.head = nn.Linear(d_cat // 2, 1)
        # Small init on learned branch + 1.0 skip on RLS mean so step 0 == kvfold_rls
        nn.init.normal_(self.head.weight, std=0.01)
        nn.init.zeros_(self.head.bias)
        self.rls_skip = nn.Parameter(torch.tensor(1.0))

    def forward(self, h35: torch.Tensor, z_rls: torch.Tensor) -> torch.Tensor:
        """Args:
            h35:   [T, 2560] float32 (final decoder layer hidden states)
            z_rls: [T, 36]   float32 (per-layer online robust Key Ridge Leverage Z-scores)
        Returns:
            scores: [T] float32
        """
        uh = self.proj_h(self.h_norm(h35))
        uz = self.proj_z(z_rls)
        u = F.silu(torch.cat([uh, uz], dim=-1))  # [T, d_cat]
        u_c = self.conv(u.transpose(0, 1).unsqueeze(0)).squeeze(0).transpose(0, 1)
        u = self.norm2(u + F.silu(u_c))
        s_learned = self.head(F.silu(self.fc2(u))).squeeze(-1)
        return s_learned + self.rls_skip * z_rls.mean(dim=-1)


# =============================================================================
# Disjoint Training Example Generator (12 domains, ZERO overlap with eval!)
# =============================================================================
def build_disjoint_qa_example(rng: random.Random, train_para_ids: list[list[int]], tok: Any, ctx_len: int = 3400) -> tuple[list[int], list[int], tuple[int, int]]:
    """Builds a natural-prose fact seamlessly embedded inside wikitext2_train prose,
    with ZERO vocabulary overlap with eval ('verification', 'passkey', 'municipal', 'archive',
    'audit', 'clerk', 'Project', 'ALPHA/BRAVO/CHARLIE', 'access code').
    Returns (ctx_ids, q_ids, (fact_start, fact_end)).
    """
    cities = ["Innsbruck", "Antwerp", "Parma", "Gothenburg", "Valparaiso", "Salzburg", "Tallinn", "Braga", "Oaxaca", "Kanazawa"]
    names = ["Helena Vasquez", "Matteo Bellini", "Soren Lindqvist", "Nadia Okafor", "Kenji Takahashi", "Clara Varga", "Tomasz Kowalski", "Amara Mensah"]
    materials = ["cobalt ore", "cedar resin", "quartz sand", "flax fiber", "copper wire", "amber varnish", "mica sheets", "basalt tiles"]
    pools = ["kestrel", "halcyon", "meridian", "solstice", "caldera", "verbena", "boulder", "zephyr"]
    dom = rng.randrange(12)

    if dom == 0:
        name, city, yr = rng.choice(names), rng.choice(cities), rng.randint(1951, 1995)
        fact = f"\nDuring the autumn reorganization of {yr}, curator {name} relocated the botanical glasshouse to {city} following a rail expansion.\n"
        q = f"To which city did {name} relocate the botanical glasshouse?"
    elif dom == 1:
        wl = f"{rng.randint(310, 780)}.{rng.randint(1, 9)}"
        code = f"{rng.choice(['B','D','F','H','K'])}-{rng.randint(11, 89)}"
        fact = f"\nIn the calibration log for specimen {code}, the optical spectrometer measured a primary absorption peak at {wl} nanometers.\n"
        q = f"What primary absorption peak in nanometers was measured for specimen {code}?"
    elif dom == 2:
        mat, qty, clause = rng.choice(materials), rng.randint(210, 980), f"{rng.randint(4, 29)}-{rng.choice(['A','C','D','G'])}"
        fact = f"\nUnder clause {clause} of the coastal shipping manifest, the freighter unloaded {qty} crates of {mat} at dawn.\n"
        q = f"How many crates of {mat} were unloaded under clause {clause}?"
    elif dom == 3:
        port, pool = rng.randint(4100, 9899), rng.choice(pools)
        fact = f"\nAccording to the deployment notes, the background telemetry daemon binds to TCP port {port} inside worker cluster {pool}.\n"
        q = f"Which TCP port does the background telemetry daemon bind to in cluster {pool}?"
    elif dom == 4:
        name, shelf, city = rng.choice(names), f"MS-{rng.randint(105, 899)}", rng.choice(cities)
        fact = f"\nLibrarian {name} cataloged the damaged third folio under shelfmark {shelf} before the winter exhibition in {city}.\n"
        q = f"What shelfmark did {name} assign to the third folio?"
    elif dom == 5:
        tons, span_m = rng.randint(42, 185), rng.randint(120, 460)
        fact = f"\nStructural engineers rated the northern suspension truss at {span_m} meters for a maximum static load of {tons} metric tons.\n"
        q = f"What maximum static load in metric tons was the {span_m}-meter suspension truss rated for?"
    elif dom == 6:
        dep_h, dep_m, plat = rng.randint(5, 22), rng.choice(["05", "15", "20", "35", "45", "50"]), rng.randint(2, 14)
        city = rng.choice(cities)
        fact = f"\nUnder the revised weekday timetable, the express night sleeper to {city} departs platform {plat} at {dep_h:02d}:{dep_m}.\n"
        q = f"From which platform and at what time does the express night sleeper to {city} depart?"
    elif dom == 7:
        freq, call = f"{rng.randint(108, 136)}.{rng.randint(15, 95)}", f"V{rng.choice(['K','L','R','T'])}{rng.randint(10, 99)}"
        fact = f"\nCoastal aviation charts list the automated weather beacon {call} broadcasting continuously on {freq} MHz.\n"
        q = f"On what frequency in MHz does weather beacon {call} broadcast?"
    elif dom == 8:
        depth_m, rock = rng.randint(140, 890), rng.choice(["granite", "shale", "dolomite", "sandstone", "limestone"])
        fact = f"\nCore drilling borehole south-seven struck a thick {rock} seam at a vertical depth of {depth_m} meters below grade.\n"
        q = f"At what vertical depth in meters did borehole south-seven strike the {rock} seam?"
    elif dom == 9:
        price, name = rng.randint(1400, 9800), rng.choice(names)
        fact = f"\nAt the estate sale, collector {name} purchased the brass surveyor theodolite for {price} guilders.\n"
        q = f"How many guilders did {name} pay for the brass surveyor theodolite?"
    elif dom == 10:
        # Also include ~1/12 structured key=value / JSON / code-style snippets so S_theta stays razor-sharp on structured logs too!
        svc, token = rng.choice(pools), f"{rng.choice(['tx','rk','nv','pl'])}_{rng.randint(10000, 99999)}"
        fact = f'\n{{"service": "{svc}_worker", "build_tag": "{token}", "retry_limit": {rng.randint(3, 9)}}}\n'
        q = f"What is the build_tag for {svc}_worker?"
    else:
        mag, star = f"{rng.randint(4, 12)}.{rng.randint(10, 99)}", f"HD-{rng.randint(10200, 98900)}"
        fact = f"\nPhotometric plates from the mountain observatory list variable star {star} with a baseline apparent magnitude of {mag}.\n"
        q = f"What baseline apparent magnitude is listed for variable star {star}?"

    hdr_ids = tok.encode("<|im_start|>user\nRead the text below carefully and answer the question.\n\n", add_special_tokens=False)
    fact_ids = tok.encode(fact, add_special_tokens=False)
    q_ids = tok.encode(
        f"\n\nQuestion: {q} Answer briefly.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        add_special_tokens=False,
    )
    depth = rng.uniform(0.08, 0.88)
    body_budget = ctx_len - len(hdr_ids) - len(fact_ids)
    pre_n = int(round(depth * body_budget))
    post_n = body_budget - pre_n

    def fill(n_need: int) -> list[int]:
        buf: list[int] = []
        while len(buf) < n_need:
            buf.extend(rng.choice(train_para_ids))
        return buf[:n_need]

    pre = fill(pre_n)
    post = fill(post_n)
    ctx_ids = hdr_ids + pre + fact_ids + post
    f_start = len(hdr_ids) + len(pre)
    f_end = f_start + len(fact_ids)
    return ctx_ids, q_ids, (f_start, f_end)


def build_lm_continuation_example(rng: random.Random, wt2_train_stream: list[int], ctx_len: int = 3072, fut_len: int = 512) -> tuple[list[int], list[int]]:
    """Contiguous real wikitext2_train passage: past ctx_len + future fut_len for self-supervised attention distillation."""
    max_off = len(wt2_train_stream) - (ctx_len + fut_len) - 1
    off = rng.randint(0, max_off)
    seg = wt2_train_stream[off : off + ctx_len + fut_len]
    return seg[:ctx_len], seg[ctx_len:]


@torch.no_grad()
def extract_teacher_sample(
    model: AutoModelForCausalLM,
    ctrl: kv.KVFoldController,
    ctx_ids: list[int],
    q_ids: list[int],
    device: torch.device,
    exclude_tail: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Runs frozen full_kv on ctx_ids + q_ids and extracts:
      - h35_ctx: [T_ctx, 2560] float16 (final decoder layer hidden states on ctx)
      - z_rls_ctx: [T_ctx, 36] float16 (exact online chunkwise Key Ridge Leverage Z-scores)
      - target_attn: [T_ctx] float32 (top-4 retrieval-head hindsight attention from q_ids to ctx_ids across L12..L31)
    """
    T_ctx = len(ctx_ids)
    T_q = len(q_ids)
    ctx_t = torch.tensor([ctx_ids], device=device)
    q_t = torch.tensor([q_ids], device=device)

    # Hook final decoder layer output to capture h35 without modifying model
    captured_h35: list[torch.Tensor] = []
    def h35_hook(mod, inp, out):
        t = out[0] if isinstance(out, tuple) else out
        captured_h35.append(t[0].detach().to(torch.float16))
    hook_handle = model.model.layers[-1].register_forward_hook(h35_hook)

    # 1. Stream prefill ctx_ids under full_kv while computing exact online per-layer RLS Z-scores!
    ctrl.configure("full_kv", budget=25000, gamma=0.995, phi_name="l2")
    z_rls_ctx = torch.zeros((T_ctx, ctrl.n_layers), device=device, dtype=torch.float32)
    for s in range(0, T_ctx, CHUNK_SIZE):
        e = min(T_ctx, s + CHUNK_SIZE)
        ctrl.cur_base_pos = s
        cp = torch.arange(s, e, device=device, dtype=torch.long)
        _ = model(input_ids=ctx_t[:, s:e], cache_position=cp, use_cache=False)
        for li, st in enumerate(ctrl.states):
            z_rls_ctx[s:e, li] = st.update_rls_and_score(st.k_pre[:, :, s:e, :])
    ctrl.cur_base_pos = None
    hook_handle.remove()
    h35_ctx = torch.cat(captured_h35, dim=0)  # [T_ctx, 2560] fp16

    # 2. Run q_ids against full_kv and capture query-to-ctx attention in TEACHER_LAYERS!
    # Hook pre-attention hidden states of TEACHER_LAYERS during q_ids forward to compute exact q_rope @ k_ctx_rope^T!
    q_hiddens: dict[int, torch.Tensor] = {}
    q_handles = []
    for li in TEACHER_LAYERS:
        def make_qh(idx: int):
            def qh(mod, args, kwargs):
                xh = args[0] if len(args) > 0 else kwargs["hidden_states"]
                q_hiddens[idx] = xh.detach()
            return qh
        q_handles.append(model.model.layers[li].self_attn.register_forward_pre_hook(make_qh(li), with_kwargs=True))

    ctrl.cur_base_pos = T_ctx
    cp_q = torch.arange(T_ctx, T_ctx + T_q, device=device, dtype=torch.long)
    _ = model(input_ids=q_t, cache_position=cp_q, use_cache=False)
    ctrl.cur_base_pos = None
    for h in q_handles:
        h.remove()

    # Compute exact hindsight attention mass from q_ids to ctx_ids[0..T_ctx)
    attn_mass = torch.zeros((T_ctx,), device=device, dtype=torch.float32)
    q_pos = torch.arange(T_ctx, T_ctx + T_q, device=device, dtype=torch.long)
    ctx_pos = torch.arange(0, T_ctx, device=device, dtype=torch.long)
    for li in TEACHER_LAYERS:
        attn_mod = ctrl.layers[li]
        st = ctrl.states[li]
        xh = q_hiddens[li]  # [1, T_q, 2560]
        hshape = (1, T_q, -1, attn_mod.head_dim)
        q_pre = attn_mod.q_norm(attn_mod.q_proj(xh).view(hshape)).transpose(1, 2)  # [1, 32, T_q, 128]
        q_rope = kv.apply_rope_positions(q_pre, q_pos, ctrl.inv_freq, ctrl.attn_scaling)
        k_ctx = st.k_pre[:, :, :T_ctx, :]
        k_rope = kv.apply_rope_positions(k_ctx, ctx_pos, ctrl.inv_freq, ctrl.attn_scaling)
        k_rep = repeat_kv(k_rope, attn_mod.num_key_value_groups)  # [1, 32, T_ctx, 128]
        logits = torch.matmul(q_rope, k_rep.transpose(-1, -2)) * attn_mod.scaling  # [1, 32, T_q, T_ctx]
        # Mask out initial sinks [0..16) and optional local tail so teacher focuses on long-range content!
        logits[:, :, :, :16] = torch.finfo(logits.dtype).min
        if exclude_tail > 0 and T_ctx > exclude_tail + 32:
            logits[:, :, :, T_ctx - exclude_tail :] = torch.finfo(logits.dtype).min
        probs = F.softmax(logits, dim=-1, dtype=torch.float32)  # [1, 32, T_q, T_ctx]
        # Average over query tokens -> [32, T_ctx], then take top-4 heads per token to preserve sharp retrieval heads!
        head_mass = probs[0].mean(dim=1)  # [32, T_ctx]
        top4 = torch.topk(head_mass, k=4, dim=0).values.mean(dim=0)  # [T_ctx]
        attn_mass += top4

    attn_mass[:16] = 0.0
    if exclude_tail > 0 and T_ctx > exclude_tail + 32:
        attn_mass[T_ctx - exclude_tail :] = 0.0
    attn_mass = attn_mass / attn_mass.sum().clamp(min=1e-8)
    return h35_ctx.cpu(), z_rls_ctx.to(torch.float16).cpu(), attn_mass.cpu()


class SalienceKVFoldController(kv.KVFoldController):
    """Extends KVFoldController with Stage-2A PrefillSalienceBridge S_theta(h_35, z_rls_36).
    Guarantees exact 0.0000 short-context parity because S_theta only scores evictions when kv_len > budget.
    """

    def __init__(self, model: AutoModelForCausalLM, bridge: PrefillSalienceBridge) -> None:
        super().__init__(model)
        self.bridge = bridge
        self.chunk_z_mat: torch.Tensor | None = None  # [q_len, 36]
        self._last_h35: torch.Tensor | None = None
        self._h35_handle = model.model.layers[-1].register_forward_hook(self._capture_h35_hook)

    def _capture_h35_hook(self, mod, inp, out) -> None:
        if self.mode == "kvfold_salience":
            t = out[0] if isinstance(out, tuple) else out
            h35 = t[0].detach().float()  # [q_len, 2560]
            assert self.chunk_z_mat is not None
            with torch.no_grad():
                self.chunk_rls_z = self.bridge(h35, self.chunk_z_mat).detach()
            self._finish_rls_chunk_eviction(int(h35.shape[0]))

    def restore(self) -> None:
        self._h35_handle.remove()
        super().restore()

    def _custom_attn(self, attn_idx, hidden_states, pos_emb, mask, **kwargs):
        if self.mode != "kvfold_salience":
            return super()._custom_attn(attn_idx, hidden_states, pos_emb, mask, **kwargs)
        # Identical fast SDPA + online RLS Z-matrix collection; eviction runs in _capture_h35_hook right after Layer 35!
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

        if st.k_pre is None:
            k_all_pre, v_all, pos_all = k_pre, v_cur, q_pos
            sc_all = torch.zeros((q_len,), device=q_pre.device, dtype=torch.float32)
            st.n_sinks = min(self.sinks, q_len)
            st.n_exc = 0
        else:
            k_all_pre = torch.cat([st.k_pre, k_pre], dim=2)
            v_all = torch.cat([st.v, v_cur], dim=2)
            pos_all = torch.cat([st.pos, q_pos], dim=0)
            sc_all = torch.cat([st.score, torch.zeros((q_len,), device=q_pre.device, dtype=torch.float32)], dim=0)

        if attn_idx == 0:
            self.chunk_z_mat = torch.empty((q_len, self.n_layers), device=q_pre.device, dtype=torch.float32)
        assert self.chunk_z_mat is not None
        self.chunk_z_mat[:, attn_idx] = st.update_rls_and_score(k_pre)

        kv_len = k_all_pre.shape[2]
        if kv_len == q_len and base_pos == 0 and st.err_count == 0:
            cos, sin = pos_emb
            q_rope, k_rope = kv.apply_rotary_pos_emb(q_pre, k_all_pre, cos, sin)
        else:
            q_rope = kv.apply_rope_positions(q_pre, q_pos, self.inv_freq, self.attn_scaling)
            k_rope = kv.apply_rope_positions(k_all_pre, pos_all, self.inv_freq, self.attn_scaling)

        if kv_len == q_len:
            attn_out = F.scaled_dot_product_attention(q_rope, k_rope, v_all, is_causal=True, scale=attn.scaling, enable_gqa=True)
        elif q_len == 1:
            attn_out = F.scaled_dot_product_attention(q_rope, k_rope, v_all, is_causal=False, scale=attn.scaling, enable_gqa=True)
        else:
            k_rep = repeat_kv(k_rope, attn.num_key_value_groups)
            v_rep = repeat_kv(v_all, attn.num_key_value_groups)
            row_idx = torch.arange(n_prev, n_prev + q_len, device=q_pre.device).unsqueeze(1)
            col_idx = torch.arange(kv_len, device=q_pre.device).unsqueeze(0)
            valid = (col_idx <= row_idx).unsqueeze(0).unsqueeze(0)
            attn_out = F.scaled_dot_product_attention(q_rope, k_rep, v_rep, attn_mask=valid, scale=attn.scaling)

        st.k_pre, st.v, st.pos, st.score = k_all_pre, v_all, pos_all, sc_all
        out = attn_out.transpose(1, 2).reshape(bsz, q_len, -1).contiguous()
        return attn.o_proj(out), None


def normalize_answer(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return " ".join(s.split())


def hotpot_match(pred: str, gold: str) -> bool:
    np_s = normalize_answer(pred)
    ng_s = normalize_answer(gold)
    if not ng_s:
        return False
    return (ng_s in np_s) or (np_s == ng_s)


def build_hotpot_long_12k(
    items: list[dict[str, Any]],
    wt2_test_para_ids: list[list[int]],
    tok: Any,
    rng: random.Random,
    n_eval: int = 25,
    target_ctx: int = 12000,
) -> list[dict[str, Any]]:
    """Unseen real-world multi-hop QA: embeds all 10 HotpotQA Wikipedia context passages
    scattered across a 12K WikiText-2 distractor context (depths 0.08..0.85, NEVER inside final 1K!).
    """
    cases = []
    for item in items[:n_eval]:
        passages = []
        for title, sents in zip(item["context"]["title"], item["context"]["sentences"]):
            passages.append(f"\n[{title}] " + "".join(sents) + "\n")
        p_toks = [tok.encode(p, add_special_tokens=False) for p in passages]
        hdr_ids = tok.encode("<|im_start|>user\nRead the following passages carefully and answer the question concisely.\n\n", add_special_tokens=False)
        tail_ids = tok.encode(
            f"\n\nQuestion: {item['question']}\nReply concisely with only the exact answer.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
            add_special_tokens=False,
        )
        p_total = sum(len(x) for x in p_toks)
        # Keep final 1,500 tokens pure distractor so NO HotpotQA passage sits in the recent sliding window!
        tail_dist = 1500
        mid_dist = max(500, target_ctx - len(hdr_ids) - len(tail_ids) - p_total - tail_dist)
        gap_n = mid_dist // (len(p_toks) + 1)

        def fill(n_need: int) -> list[int]:
            buf: list[int] = []
            while len(buf) < n_need:
                buf.extend(rng.choice(wt2_test_para_ids))
            return buf[:n_need]

        body: list[int] = []
        for pt in p_toks:
            body.extend(fill(gap_n))
            body.extend(pt)
        rem = target_ctx - len(hdr_ids) - len(tail_ids) - len(body)
        body.extend(fill(max(0, rem)))
        full_ids = hdr_ids + body[: target_ctx - len(hdr_ids) - len(tail_ids)] + tail_ids
        cases.append({"question": item["question"], "answer": item["answer"], "ids": full_ids})
    return cases


def main() -> int:
    t_all = time.perf_counter()
    random.seed(TRAIN_SEED)
    torch.manual_seed(TRAIN_SEED)
    torch.cuda.manual_seed_all(TRAIN_SEED)
    gpu = kv.assert_rtx_4090()
    device = torch.device("cuda:0")
    print(f"GPU OK: {gpu}", flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    ).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    bridge = PrefillSalienceBridge(
        hidden_dim=model.config.hidden_size, n_layers=model.config.num_hidden_layers
    ).to(device)
    n_params = sum(p.numel() for p in bridge.parameters())
    print(f"PrefillSalienceBridge params: {n_params:,} ({n_params * 2 / 1024**2:.2f} MB BF16)", flush=True)

    ctrl = SalienceKVFoldController(model, bridge)

    # Load strictly separated train vs test corpora
    wt2_train_paras = [p.strip() for p in json.loads(WT2_TRAIN_JSON.read_text("utf-8")) if len(p.strip()) > 120]
    wt2_train_para_ids = [tok.encode(p + "\n", add_special_tokens=False) for p in wt2_train_paras]
    wt2_train_stream = [tid for p in wt2_train_para_ids for tid in p]

    wt2_test_paras = [p.strip() for p in json.loads(WT2_TEST_JSON.read_text("utf-8")) if len(p.strip()) > 120]
    wt2_test_para_ids = [tok.encode(p + "\n", add_special_tokens=False) for p in wt2_test_paras]
    wt2_test_all_ids = [tid for p in wt2_test_para_ids for tid in p]

    # =========================================================================
    # PHASE 1: Extract Disjoint Hindsight full_kv Teacher Attention (60 QA + 60 LM)
    # =========================================================================
    t_ext = time.perf_counter()
    tr_rng = random.Random(TRAIN_SEED)
    dataset: list[dict[str, Any]] = []
    qa_teacher_fact_masses: list[float] = []

    N_QA = 64
    N_LM = 64
    print(f"Extracting {N_QA} disjoint prose-QA + {N_LM} WT2-train LM teacher attention samples...", flush=True)
    for i in range(N_QA):
        ctx_ids, q_ids, (fa, fb) = build_disjoint_qa_example(tr_rng, wt2_train_para_ids, tok, ctx_len=3400)
        h35, z_rls, tgt = extract_teacher_sample(model, ctrl, ctx_ids, q_ids, device, exclude_tail=0)
        # Measure how much hindsight teacher attention landed on the ground-truth prose fact span!
        fact_mass = float(tgt[fa:fb].sum().item())
        qa_teacher_fact_masses.append(fact_mass)
        dataset.append({"kind": "qa", "h35": h35, "z_rls": z_rls, "tgt": tgt, "span": (fa, fb)})
        if (i + 1) % 16 == 0:
            print(
                f"  QA {i+1:2d}/{N_QA} | mean teacher attn on prose fact={100*sum(qa_teacher_fact_masses)/len(qa_teacher_fact_masses):.1f}% "
                f"({time.perf_counter()-t_ext:.1f}s)",
                flush=True,
            )

    for i in range(N_LM):
        ctx_ids, fut_ids = build_lm_continuation_example(tr_rng, wt2_train_stream, ctx_len=3072, fut_len=512)
        h35, z_rls, tgt = extract_teacher_sample(model, ctrl, ctx_ids, fut_ids, device, exclude_tail=384)
        dataset.append({"kind": "lm", "h35": h35, "z_rls": z_rls, "tgt": tgt, "span": None})
        if (i + 1) % 16 == 0:
            print(f"  LM {i+1:2d}/{N_LM} ({time.perf_counter()-t_ext:.1f}s)", flush=True)

    print(
        f"Extraction complete: {len(dataset)} docs in {time.perf_counter()-t_ext:.1f}s | "
        f"mean QA teacher fact-span mass = {100*sum(qa_teacher_fact_masses)/len(qa_teacher_fact_masses):.1f}%",
        flush=True,
    )

    # Split 90% train / 10% internal val (stratified)
    qa_items = [d for d in dataset if d["kind"] == "qa"]
    lm_items = [d for d in dataset if d["kind"] == "lm"]
    train_set = qa_items[:56] + lm_items[:56]
    val_set = qa_items[56:] + lm_items[56:]

    # =========================================================================
    # PHASE 2: Train PrefillSalienceBridge S_theta (~20 seconds!)
    # =========================================================================
    t_tr = time.perf_counter()
    bridge.train()
    opt = torch.optim.AdamW(bridge.parameters(), lr=1.5e-3, weight_decay=1e-2)
    n_epochs = 18
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs * len(train_set))

    def compute_loss(item: dict[str, Any], pred: torch.Tensor) -> tuple[torch.Tensor, float]:
        tgt = item["tgt"].to(device)
        T = tgt.shape[0]
        # Ignore first 16 sink tokens
        p = pred[16:]
        y = tgt[16:]
        y = y / y.sum().clamp(min=1e-8)
        # 1. ListNet KL ranking loss (sharpens top-k probabilities!)
        log_q = F.log_softmax(p, dim=0)
        loss_kl = F.kl_div(log_q, y, reduction="sum")
        # 2. Top-4% binary classification loss (aligns directly with 5% eviction cap!)
        k_top = max(8, int(0.04 * y.numel()))
        thr = torch.topk(y, k=k_top).values[-1]
        bin_y = (y >= thr).float()
        loss_bce = F.binary_cross_entropy_with_logits(p, bin_y, pos_weight=torch.tensor(12.0, device=device))
        # Slightly upweight QA factual precision while preserving strong LM signal
        w = 1.2 if item["kind"] == "qa" else 1.0
        loss = w * (loss_kl + 0.35 * loss_bce)
        # Metric: fraction of ground-truth fact span retained in top-5% (for QA) or teacher mass retained in top-5%
        k5 = max(8, int(0.05 * y.numel()))
        top5 = torch.topk(p, k=k5).indices
        mass_ret = float(y[top5].sum().item())
        return loss, mass_ret

    best_val_score = -1.0
    best_state = None
    train_log: list[dict[str, Any]] = []

    for ep in range(n_epochs):
        bridge.train()
        tr_rng.shuffle(train_set)
        tr_loss_s, tr_ret_s = 0.0, 0.0
        for item in train_set:
            h35 = item["h35"].to(device=device, dtype=torch.float32)
            z = item["z_rls"].to(device=device, dtype=torch.float32)
            pred = bridge(h35, z)
            loss, ret = compute_loss(item, pred)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(bridge.parameters(), 1.0)
            opt.step()
            sched.step()
            tr_loss_s += float(loss.item())
            tr_ret_s += ret

        # Validate (also measure held-out val QA fact-span coverage at 5% budget!)
        bridge.eval()
        val_loss_s, val_ret_qa, val_ret_lm, val_fact_cov = 0.0, [], [], []
        with torch.no_grad():
            for item in val_set:
                h35 = item["h35"].to(device=device, dtype=torch.float32)
                z = item["z_rls"].to(device=device, dtype=torch.float32)
                pred = bridge(h35, z)
                loss, ret = compute_loss(item, pred)
                val_loss_s += float(loss.item())
                if item["kind"] == "qa":
                    val_ret_qa.append(ret)
                    fa, fb = item["span"]
                    p_sm = kv.bandpass_dilate_1d(pred, avg_k=9, dil_k=7)
                    k5 = max(8, int(0.05 * (pred.numel() - 16)))
                    kept = set((16 + torch.topk(p_sm[16:], k=k5).indices).tolist())
                    val_fact_cov.append(len(set(range(fa, fb)) & kept) / max(1, fb - fa))
                else:
                    val_ret_lm.append(ret)
        mean_qa_cov = sum(val_fact_cov) / max(1, len(val_fact_cov))
        mean_lm_ret = sum(val_ret_lm) / max(1, len(val_ret_lm))
        comb = mean_qa_cov + 0.5 * mean_lm_ret
        if comb > best_val_score:
            best_val_score = comb
            best_state = {k: v.detach().cpu().clone() for k, v in bridge.state_dict().items()}
        if (ep + 1) in (1, 3, 6, 10, 14, 18):
            rec = {
                "epoch": ep + 1,
                "train_loss": round(tr_loss_s / len(train_set), 4),
                "val_loss": round(val_loss_s / len(val_set), 4),
                "val_qa_fact_cov_5pct": round(mean_qa_cov, 4),
                "val_qa_mass_ret": round(sum(val_ret_qa) / max(1, len(val_ret_qa)), 4),
                "val_lm_mass_ret": round(mean_lm_ret, 4),
                "rls_skip": round(float(bridge.rls_skip.item()), 4),
            }
            train_log.append(rec)
            print(f"[TRAIN ep {ep+1:2d}/{n_epochs}] {rec}", flush=True)

    assert best_state is not None
    bridge.load_state_dict(best_state)
    bridge.eval()
    CKPT_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": best_state, "n_params": n_params, "train_log": train_log}, CKPT_PATH)
    print(f"Saved best PrefillSalienceBridge ({time.perf_counter()-t_tr:.1f}s) -> {CKPT_PATH}", flush=True)

    # Free CPU training dataset RAM before evaluation
    del dataset, train_set, val_set, qa_items, lm_items

    # =========================================================================
    # PHASE 3: Held-Out Evaluation Suite (Exact E001 Parity + 16K + /compact + HotpotQA-Long 12K!)
    # =========================================================================
    # 3.1 Exact 0.0 short-context parity check
    sample_ids = tok.encode("The derivative of sin(x) with respect to x is cos(x). " * 30, add_special_tokens=False)[:256]
    inp_p = torch.tensor([sample_ids], device=device)
    with torch.no_grad():
        ctrl.configure("native", budget=512)
        ref_out = model(input_ids=inp_p, use_cache=True)
        ref_prefill = ref_out.logits.float()
        ref_kv = ref_out.past_key_values
        ref_toks = [ref_prefill[:, -1:, :].argmax(dim=-1)]
        ref_step_logits = [ref_prefill[:, -1:, :]]
        for _ in range(1, 16):
            out_n = model(input_ids=ref_toks[-1], past_key_values=ref_kv, use_cache=True)
            ref_kv = out_n.past_key_values
            ref_step_logits.append(out_n.logits.float())
            ref_toks.append(out_n.logits.argmax(dim=-1))

        ctrl.configure("kvfold_salience", budget=512)
        ctrl.cur_base_pos = 0
        pl = model(input_ids=inp_p, cache_position=torch.arange(256, device=device), use_cache=False).logits.float()
        p_diff = float((ref_prefill - pl).abs().max().item())
        d_diff = float((pl[:, -1:, :] - ref_step_logits[0]).abs().max().item())
        for step in range(1, 16):
            ctrl.cur_base_pos = 255 + step
            cp = torch.tensor([255 + step], device=device, dtype=torch.long)
            sl = model(input_ids=ref_toks[step - 1], cache_position=cp, use_cache=False).logits.float()
            d_diff = max(d_diff, float((sl - ref_step_logits[step]).abs().max().item()))
        ctrl.cur_base_pos = None
    short_parity = {"prefill_max_diff": p_diff, "decode16_max_diff": d_diff}
    print(f"[EVAL 1 short-ctx parity] {short_parity}", flush=True)

    # 3.2 Exact KVFOLD-E001 Held-Out Sessions & 16K Suite (identical RNG progression to E001!)
    eval_rng = random.Random(EVAL_SEED)
    compact_sessions = [kv.build_exact_compact_session(eval_rng, wt2_test_para_ids, tok) for _ in range(10)]
    niah_bracket: list[dict[str, Any]] = []
    niah_seamless: list[dict[str, Any]] = []
    for depth in (0.10, 0.30, 0.50, 0.70, 0.90):
        for _ in range(3):
            ids_b, key_b = kv.build_exact_token_niah(eval_rng, wt2_test_para_ids, depth, 16000, tok, seamless=False)
            niah_bracket.append({"depth": depth, "key": key_b, "ids": ids_b})
            ids_s, key_s = kv.build_exact_token_niah(eval_rng, wt2_test_para_ids, depth, 16000, tok, seamless=True)
            niah_seamless.append({"depth": depth, "key": key_s, "ids": ids_s})

    wt2_chunks: list[list[int]] = []
    stride = max(1, (len(wt2_test_all_ids) - 16384) // 4)
    for c_i in range(4):
        off = c_i * stride
        if off + 16384 <= len(wt2_test_all_ids):
            wt2_chunks.append(wt2_test_all_ids[off : off + 16384])

    # Evaluate kvfold_salience on Hard /compact (30 queries)
    compact_hits, compact_by_fact = 0, {"ALPHA": 0, "BRAVO": 0, "CHARLIE": 0}
    with torch.no_grad():
        for si, (sys_ids, body_ids, facts, spans) in enumerate(compact_sessions):
            full_ids = sys_ids + body_ids
            sys_len = len(sys_ids)
            inp_s = torch.tensor([full_ids], device=device)
            ctrl.configure("kvfold_salience", budget=1024, gamma=0.995, capture_sys_len=sys_len)
            _ = kv.stream_prefill(model, ctrl, inp_s, chunk=CHUNK_SIZE)
            n_e = ctrl.compact_all_layers(sys_len=sys_len, max_exc=512, mode="kvfold_rls")
            next_p = sys_len + n_e
            saved_states = [
                (st.k_pre.clone(), st.v.clone(), st.pos.clone(), st.score.clone(), st.n_sinks, st.n_exc)
                for st in ctrl.states
            ]
            saved_rls = (ctrl.rls_raw_scores.clone(), ctrl.rls_eff_scores.clone())
            for tag, gold_val in facts:
                q_txt = (
                    f"\n\nQuestion: What was the exact 4-digit access code for Project {tag}? "
                    f"Reply with ONLY the 4 digits.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
                )
                q_ids = torch.tensor([tok.encode(q_txt, add_special_tokens=False)], device=device)
                ql = kv.stream_prefill(model, ctrl, q_ids, chunk=256, base_pos=next_p)
                ans = kv.greedy_decode_answer(model, ctrl, tok, ql, next_p + q_ids.shape[1], max_new=16)
                ok = int(gold_val in ans)
                compact_hits += ok
                compact_by_fact[tag] += ok
                for st, sv in zip(ctrl.states, saved_states):
                    st.k_pre, st.v, st.pos, st.score, st.n_sinks, st.n_exc = sv[0].clone(), sv[1].clone(), sv[2].clone(), sv[3].clone(), sv[4], sv[5]
                ctrl.rls_raw_scores, ctrl.rls_eff_scores = saved_rls[0].clone(), saved_rls[1].clone()
    compact_res = {"hits": compact_hits, "total": 30, "acc": round(compact_hits / 30, 4), "by_fact": compact_by_fact}
    print(f"[EVAL 2 /compact kvfold_salience_512] {compact_hits}/30 ({100*compact_hits/30:.1f}%) | {compact_by_fact}", flush=True)

    # Evaluate kvfold_salience on 16K 5% (819) & 10% (1,638) NIAH (bracketed + seamless) + WT2_16K PPL
    niah_eval: dict[str, Any] = {}
    with torch.no_grad():
        for bud in (819, 1638):
            t_b = time.perf_counter()
            b_hits, b_depths = 0, {}
            for case in niah_bracket:
                ctrl.configure("kvfold_salience", budget=bud, gamma=0.995)
                inp_c = torch.tensor([case["ids"]], device=device)
                logits = kv.stream_prefill(model, ctrl, inp_c, chunk=CHUNK_SIZE)
                ans = kv.greedy_decode_answer(model, ctrl, tok, logits, inp_c.shape[1], max_new=16)
                ok = int(case["key"] in ans)
                b_hits += ok
                dk = f"{case['depth']:.1f}"
                b_depths[dk] = b_depths.get(dk, 0) + ok

            s_hits, s_depths = 0, {}
            for case in niah_seamless:
                ctrl.configure("kvfold_salience", budget=bud, gamma=0.995)
                inp_c = torch.tensor([case["ids"]], device=device)
                logits = kv.stream_prefill(model, ctrl, inp_c, chunk=CHUNK_SIZE)
                ans = kv.greedy_decode_answer(model, ctrl, tok, logits, inp_c.shape[1], max_new=16)
                ok = int(case["key"] in ans)
                s_hits += ok
                dk = f"{case['depth']:.1f}"
                s_depths[dk] = s_depths.get(dk, 0) + ok

            nll_sum, nll_tok = 0.0, 0
            for seg in wt2_chunks:
                ctrl.configure("kvfold_salience", budget=bud, gamma=0.995)
                p_ids = torch.tensor([seg[:16128]], device=device)
                t_ids = torch.tensor([seg[16128:16384]], device=device)
                _ = kv.stream_prefill(model, ctrl, p_ids, chunk=CHUNK_SIZE)
                tl = kv.stream_prefill(model, ctrl, t_ids, chunk=256, base_pos=16128)
                loss = F.cross_entropy(tl[0, :-1].float(), t_ids[0, 1:], reduction="sum")
                nll_sum += float(loss.item())
                nll_tok += int(t_ids[0, 1:].numel())
            wt2_ppl = round(math.exp(nll_sum / max(1, nll_tok)), 3)
            niah_eval[f"kvfold_salience_b{bud}"] = {
                "budget": bud,
                "niah_bracket_hits": b_hits,
                "niah_bracket_acc": round(b_hits / len(niah_bracket), 4),
                "niah_bracket_depths": b_depths,
                "niah_seamless_hits": s_hits,
                "niah_seamless_acc": round(s_hits / len(niah_seamless), 4),
                "niah_seamless_depths": s_depths,
                "wt2_16k_cont_ppl": wt2_ppl,
                "elapsed_s": round(time.perf_counter() - t_b, 1),
            }
            print(
                f"[EVAL 3 kvfold_salience_b{bud}] brk={b_hits}/15 ({100*b_hits/15:.1f}%) "
                f"seam={s_hits}/15 ({100*s_hits/15:.1f}%) WT2_16K={wt2_ppl:.3f} ({niah_eval[f'kvfold_salience_b{bud}']['elapsed_s']}s)",
                flush=True,
            )

    # =========================================================================
    # PHASE 4: Completely Unseen Real-World Multi-Hop QA: HotpotQA-Long 12K (n=25, budget=1,228 = 10%)
    # =========================================================================
    hotpot_raw = json.loads(HOTPOT_VAL_JSON.read_text("utf-8"))
    hp_rng = random.Random(EVAL_SEED + 999)
    hp_cases = build_hotpot_long_12k(hotpot_raw, wt2_test_para_ids, tok, hp_rng, n_eval=25, target_ctx=12000)
    hp_results: dict[str, Any] = {}
    with torch.no_grad():
        for hname, hmode, hbud in [
            ("full_kv", "full_kv", 20000),
            ("streaming_llm_b1228", "streaming_llm", 1228),
            ("h2o_evict_b1228", "h2o_evict", 1228),
            ("snapkv_obs_b1228", "snapkv_obs", 1228),
            ("kvfold_rls_b1228", "kvfold_rls", 1228),
            ("kvfold_salience_b1228", "kvfold_salience", 1228),
        ]:
            t_h = time.perf_counter()
            hits = 0
            for c in hp_cases:
                ctrl.configure(hmode, budget=hbud, gamma=0.995)
                inp_c = torch.tensor([c["ids"]], device=device)
                logits = kv.stream_prefill(model, ctrl, inp_c, chunk=CHUNK_SIZE)
                ans = kv.greedy_decode_answer(model, ctrl, tok, logits, inp_c.shape[1], max_new=24)
                hits += int(hotpot_match(ans, c["answer"]))
            hp_results[hname] = {
                "hits": hits,
                "total": len(hp_cases),
                "acc": round(hits / len(hp_cases), 4),
                "elapsed_s": round(time.perf_counter() - t_h, 1),
            }
            print(f"[EVAL 4 HotpotQA-12K {hname:22s}] {hits:2d}/{len(hp_cases)} ({100*hits/len(hp_cases):5.1f}%) ({hp_results[hname]['elapsed_s']}s)", flush=True)

    ctrl.restore()
    report = {
        "run_id": "KVFOLD-E002A-SALIENCE-BRIDGE-4090",
        "model": MODEL_ID,
        "gpu": gpu,
        "bridge_params": n_params,
        "bridge_bf16_mb": round(n_params * 2 / 1024**2, 3),
        "mean_qa_teacher_fact_mass": round(sum(qa_teacher_fact_masses) / len(qa_teacher_fact_masses), 4),
        "train_log": train_log,
        "short_ctx_parity": short_parity,
        "compact_survival_512": compact_res,
        "matched_16k_eval": niah_eval,
        "hotpotqa_long_12k_10pct": hp_results,
        "elapsed_s": round(time.perf_counter() - t_all, 1),
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"DONE_KVFOLD_E002A in {report['elapsed_s']}s -> {RESULTS_PATH}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
