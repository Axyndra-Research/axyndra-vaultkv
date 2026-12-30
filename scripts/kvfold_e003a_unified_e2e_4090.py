#!/usr/bin/env python3
"""KVFOLD-E003A-UNIFIED-E2E-4090: Unified Pareto Stage-3A Checkpoint (S_theta v2 + End-to-End Logit KL Polish of M_theta).

Eliminates the two remaining Stage-2 gaps on 100% frozen Qwen/Qwen3-4B with exact 0.0 short-context parity:
  Phase 1 — Balanced Multi-Doc PrefillSalienceBridge (S_theta v2, ~1.05 MB BF16):
      Trains on 150 strictly disjoint 4K teacher-attention samples:
        * 80 (53%) self-supervised wikitext2_train LM future-attention docs
        * 35 (23.5%) multi-paragraph Wikipedia cluster QA docs (built purely from wikitext2_train, ZERO HotpotQA/WT2-test overlap)
        * 35 (23.5%) single-sentence 12-domain natural prose QA docs (ZERO eval template words)
      Weighted 1.3x LM + 1.2x Multi-Paragraph + 0.85x Single-Fact with soft RLS skip anchor.
  Phase 2 — End-to-End full_kv Top-32 Logit KL + CE Polish of DeltaNetBridge (M_theta_e2e, ~15.65 MB BF16):
      Warm-starts from E002B M_theta and polishes ALL 36 layers jointly through checkpointed frozen Qwen3DecoderLayers
      with 1-chunk BPTT (gradients flow end-to-end into BOTH write gates/adapters AND read/mix gates!).
      Alternates kvfold_rls & kvfold_salience_v2 eviction schedules and budgets {819, 1228, 1638}.
  Phase 3 — Full Held-Out Evaluation (identical seeds/prompts to E001/E002A/E002B, GDN_BLOCK=256 fast eval):
      * Exact 0.0 short-context bit-for-bit parity (prefill + 16 decode steps <= 512)
      * 4 x 16K WT2-test PPL + 16K Bracketed & Seamless Prose NIAH at 5% (819) & 10% (1,638)
      * Unseen HotpotQA-Long 12K (10% b=1228, n=25)
      * Hard /compact (12K -> 512, RoPE reset to 0, zero history re-prefill, 30 queries)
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
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb, repeat_kv

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kvfold_e001_stage1_probe_4090 as kv
import kvfold_e002a_salience_bridge_4090 as e2a
import kvfold_e002b_deltanet_bridge_4090 as e2b

# Speed up exact WY Gated-DeltaNet inference & training (~3x faster, identical math!)
e2b.GDN_BLOCK = 256

ROOT = Path(__file__).resolve().parents[1]
E002B_CKPT = ROOT / "checkpoints" / "kvfold_e002b_deltanet_bridge.pt"
S_V2_CKPT = ROOT / "checkpoints" / "kvfold_e003a_salience_v2.pt"
M_E2E_CKPT = ROOT / "checkpoints" / "kvfold_e003a_deltanet_e2e.pt"
RESULTS_PATH = ROOT / "results" / "KVFOLD-E003A-UNIFIED-E2E-4090.json"
WT2_TRAIN_JSON = Path(os.environ.get("VAULTKV_DATA_DIR", str(Path(__file__).resolve().parents[1] / "data"))) / "wikitext2_train_paragraphs.json"
WT2_TEST_JSON = Path(os.environ.get("VAULTKV_DATA_DIR", str(Path(__file__).resolve().parents[1] / "data"))) / "wikitext2_test_paragraphs.json"
HOTPOT_VAL_JSON = Path(os.environ.get("VAULTKV_DATA_DIR", str(Path(__file__).resolve().parents[1] / "data"))) / "hotpotqa_val50.json"
MODEL_ID = "Qwen/Qwen3-4B"

TRAIN_SEED = 20261229
EVAL_SEED = kv.SEED
CHUNK_SIZE = 512


# =============================================================================
# Phase 1 Helper: Disjoint Multi-Paragraph Encyclopedia QA (purely from WT2-train!)
# =============================================================================
def build_multiparagraph_wt2_qa(
    rng: random.Random,
    wt2_train_paras: list[str],
    wt2_train_para_ids: list[list[int]],
    tok: Any,
    ctx_len: int = 3400,
) -> tuple[list[int], list[int], tuple[int, int]]:
    """Selects a real multi-sentence encyclopedia paragraph from wikitext2_train (~120-260 tokens)
    containing a clear proper-noun topic lead, embeds it alongside 2 other WT2-train paragraphs
    scattered in a 3.4K haystack, and asks a factual recall question about that paragraph!
    Zero overlap with HotpotQA-val50 or wikitext2_test.
    """
    # Find a paragraph with at least 2 sentences and a clear capitalized entity lead
    for _ in range(50):
        idx = rng.randrange(len(wt2_train_paras))
        p_txt = wt2_train_paras[idx]
        p_ids = wt2_train_para_ids[idx]
        if 80 <= len(p_ids) <= 240 and ". " in p_txt:
            lead = " ".join(p_txt.split()[:6]).strip(" ,.;:\"'()[]{}")
            if any(c.isupper() for c in lead) and len(lead) >= 10:
                break
    else:
        idx = rng.randrange(len(wt2_train_paras))
        p_txt = wt2_train_paras[idx]
        p_ids = wt2_train_para_ids[idx][:200]
        lead = " ".join(p_txt.split()[:6])

    hdr_ids = tok.encode("<|im_start|>user\nRead the following encyclopedia excerpts carefully and answer the question.\n\n", add_special_tokens=False)
    q_ids = tok.encode(
        f'\n\nQuestion: According to the passage beginning "{lead}", what key facts and dates are described? Answer concisely.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n',
        add_special_tokens=False,
    )
    depth = rng.uniform(0.08, 0.80)
    body_budget = ctx_len - len(hdr_ids) - len(p_ids)
    pre_n = int(round(depth * body_budget))
    post_n = body_budget - pre_n

    def fill(n_need: int) -> list[int]:
        buf: list[int] = []
        while len(buf) < n_need:
            j = rng.randrange(len(wt2_train_para_ids))
            if abs(j - idx) > 3:  # avoid picking adjacent paragraphs from same article
                buf.extend(wt2_train_para_ids[j])
        return buf[:n_need]

    pre = fill(pre_n)
    post = fill(post_n)
    ctx_ids = hdr_ids + pre + p_ids + post
    f_start = len(hdr_ids) + len(pre)
    f_end = f_start + len(p_ids)
    return ctx_ids, q_ids, (f_start, f_end)


# =============================================================================
# Phase 2 Helper: Checkpointed End-to-End 1-Chunk-BPTT Controller for M_theta KL Polish
# =============================================================================
class TrainableMBridgeController:
    """Temporarily wraps Qwen3Attention.forward during E2E KL polish so gradients flow cleanly
    through all 36 checkpointed frozen Qwen3DecoderLayers into DeltaNetBridgeLayer parameters
    (BOTH write-side folding AND read/mix-side readout!).
    """

    def __init__(self, model: AutoModelForCausalLM, mem_bridges: nn.ModuleList) -> None:
        self.model = model
        self.layers = [layer.self_attn for layer in model.model.layers]
        self.n_layers = len(self.layers)
        self.mem_bridges = mem_bridges
        self.inv_freq = model.model.rotary_emb.inv_freq.detach().to(dtype=torch.float32).clone()
        self.attn_scaling = float(getattr(model.model.rotary_emb, "attention_scaling", 1.0))
        self.n_kv = model.config.num_key_value_heads
        self.head_dim = model.config.head_dim
        self.orig_forwards = [attn.forward for attn in self.layers]

        # Per-layer cache state during chunked forward
        self.k_pre: list[torch.Tensor | None] = [None] * self.n_layers
        self.v_all: list[torch.Tensor | None] = [None] * self.n_layers
        self.h_all: list[torch.Tensor | None] = [None] * self.n_layers
        self.pos_all: list[torch.Tensor | None] = [None] * self.n_layers
        self.M: list[torch.Tensor] = []
        self.has_evicted: list[bool] = [False] * self.n_layers
        # Pending evicted tokens from previous chunk (folded differentiably inside chunk c!)
        self.pending_ev: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None] = [None] * self.n_layers
        self.active = False
        self.cur_base_pos = 0
        self._install()

    def _install(self) -> None:
        ctrl = self
        for li, attn in enumerate(self.layers):
            def make_fwd(idx: int, orig_fn: Any):
                def wrapped_forward(hidden_states, position_embeddings, attention_mask=None, cache=None, **kwargs):
                    if not ctrl.active:
                        return orig_fn(hidden_states, position_embeddings, attention_mask, cache=cache, **kwargs)
                    return ctrl._attn_train(idx, hidden_states, position_embeddings)
                return wrapped_forward
            attn.forward = make_fwd(li, self.orig_forwards[li])

    def restore(self) -> None:
        for attn, fn in zip(self.layers, self.orig_forwards):
            attn.forward = fn

    def reset(self, device: torch.device) -> None:
        self.k_pre = [None] * self.n_layers
        self.v_all = [None] * self.n_layers
        self.h_all = [None] * self.n_layers
        self.pos_all = [None] * self.n_layers
        self.M = [torch.zeros((self.n_kv, self.head_dim, self.head_dim), device=device, dtype=torch.float32) for _ in range(self.n_layers)]
        self.has_evicted = [False] * self.n_layers
        self.pending_ev = [None] * self.n_layers
        self.cur_base_pos = 0

    def _attn_train(self, li: int, hidden_states: torch.Tensor, pos_emb: tuple[torch.Tensor, torch.Tensor]):
        attn = self.layers[li]
        bridge_l: e2b.DeltaNetBridgeLayer = self.mem_bridges[li]  # type: ignore
        bsz, q_len, _ = hidden_states.shape
        hshape = (bsz, q_len, -1, attn.head_dim)
        q_pre = attn.q_norm(attn.q_proj(hidden_states).view(hshape)).transpose(1, 2)
        k_new = attn.k_norm(attn.k_proj(hidden_states).view(hshape)).transpose(1, 2)
        v_new = attn.v_proj(hidden_states).view(hshape).transpose(1, 2)

        q_pos = torch.arange(self.cur_base_pos, self.cur_base_pos + q_len, device=q_pre.device, dtype=torch.long)
        if self.k_pre[li] is None:
            k_cat, v_cat, pos_cat = k_new, v_new, q_pos
            n_prev = 0
        else:
            k_cat = torch.cat([self.k_pre[li], k_new], dim=2)
            v_cat = torch.cat([self.v_all[li], v_new], dim=2)
            pos_cat = torch.cat([self.pos_all[li], q_pos], dim=0)
            n_prev = int(self.pos_all[li].shape[0])

        kv_len = k_cat.shape[2]
        if kv_len == q_len and self.cur_base_pos == 0:
            cos, sin = pos_emb
            q_rope, k_rope = apply_rotary_pos_emb(q_pre, k_cat, cos, sin)
        else:
            q_rope = kv.apply_rope_positions(q_pre, q_pos, self.inv_freq, self.attn_scaling)
            k_rope = kv.apply_rope_positions(k_cat, pos_cat, self.inv_freq, self.attn_scaling)

        if kv_len == q_len:
            attn_out = F.scaled_dot_product_attention(q_rope, k_rope, v_cat, is_causal=True, scale=attn.scaling, enable_gqa=True)
        else:
            k_rep = repeat_kv(k_rope, attn.num_key_value_groups)
            v_rep = repeat_kv(v_cat, attn.num_key_value_groups)
            row_idx = torch.arange(n_prev, n_prev + q_len, device=q_pre.device).unsqueeze(1)
            col_idx = torch.arange(kv_len, device=q_pre.device).unsqueeze(0)
            valid = (col_idx <= row_idx).unsqueeze(0).unsqueeze(0)
            attn_out = F.scaled_dot_product_attention(q_rope, k_rep, v_rep, attn_mask=valid, scale=attn.scaling)

        # Differentiable 1-chunk-BPTT: fold pending evicted tokens from previous chunk into M_prev.detach(), then mix readout!
        M_cur = self.M[li]
        ev = self.pending_ev[li]
        has_ev = self.has_evicted[li]
        if ev is not None:
            ev_k, ev_v, ev_h = ev
            M_cur = bridge_l.fold_evicted(M_cur, ev_k, ev_v, ev_h)
            has_ev = True

        if has_ev:
            mixed = bridge_l.mix_readout(M_cur, q_pre[0].float(), hidden_states[0].float(), attn_out[0].float())
            attn_out = mixed.to(attn_out.dtype).unsqueeze(0)

        # Save detached new KV/H/M ONLY on non-recompute forward pass (checkpoint runs forward twice!)
        if not torch.is_grad_enabled() or not getattr(self, "_in_recompute", False):
            self._last_layer_kv[li] = (k_new.detach(), v_new.detach(), hidden_states[0].detach(), q_pos.detach(), M_cur.detach(), has_ev)

        out = attn_out.transpose(1, 2).reshape(bsz, q_len, -1).contiguous()
        return attn.o_proj(out), None

    def forward_chunk_checkpointed(self, seg_ids: torch.Tensor, base_pos: int, require_grad: bool) -> torch.Tensor:
        """Runs a 512-token chunk through frozen Qwen3Model with gradient checkpointing across all 36 layers."""
        device = seg_ids.device
        q_len = seg_ids.shape[1]
        self.cur_base_pos = base_pos
        self._last_layer_kv: list[Any] = [None] * self.n_layers

        with torch.set_grad_enabled(require_grad):
            h = self.model.model.embed_tokens(seg_ids)
            if require_grad:
                # Ensure grad flows into checkpointed layers cleanly
                h = h.detach().requires_grad_(True)
            pos_ids = torch.arange(base_pos, base_pos + q_len, device=device, dtype=torch.long).unsqueeze(0)
            pos_emb = self.model.model.rotary_emb(h, pos_ids)

            for li, layer in enumerate(self.model.model.layers):
                if require_grad:
                    def make_fn(lay, idx):
                        def fn(x_in, cos_in, sin_in):
                            # Checkpointing calls fn twice (1st without grad, 2nd during backward with grad);
                            # only capture detached cache on the forward pass when _last_layer_kv[idx] is None!
                            self._in_recompute = self._last_layer_kv[idx] is not None
                            out = lay(x_in, position_embeddings=(cos_in, sin_in), attention_mask=None, use_cache=False)
                            self._in_recompute = False
                            return out[0] if isinstance(out, tuple) else out
                        return fn
                    h = checkpoint(make_fn(layer, li), h, pos_emb[0], pos_emb[1], use_reentrant=False)
                else:
                    self._in_recompute = False
                    out = layer(h, position_embeddings=pos_emb, attention_mask=None, use_cache=False)
                    h = out[0] if isinstance(out, tuple) else out

            h = self.model.model.norm(h)
            logits = self.model.lm_head(h)
        return logits

    def commit_and_evict(self, keep_idx: torch.Tensor | None, ev_idx: torch.Tensor | None) -> None:
        """Commits detached chunk KV and schedules evicted tokens for differentiable folding on the next chunk!"""
        for li in range(self.n_layers):
            k_new, v_new, h_new, q_pos, M_det, has_ev = self._last_layer_kv[li]
            self.M[li] = M_det
            self.has_evicted[li] = has_ev
            if self.k_pre[li] is None:
                k_cat, v_cat, h_cat, pos_cat = k_new, v_new, h_new, q_pos
            else:
                k_cat = torch.cat([self.k_pre[li], k_new], dim=2)
                v_cat = torch.cat([self.v_all[li], v_new], dim=2)
                h_cat = torch.cat([self.h_all[li], h_new], dim=0)
                pos_cat = torch.cat([self.pos_all[li], q_pos], dim=0)

            if ev_idx is not None and ev_idx.numel() > 0:
                self.pending_ev[li] = (
                    k_cat[0, :, ev_idx, :].float().contiguous(),
                    v_cat[0, :, ev_idx, :].float().contiguous(),
                    h_cat[ev_idx, :].float().contiguous(),
                )
            else:
                self.pending_ev[li] = None

            if keep_idx is not None:
                self.k_pre[li] = k_cat[:, :, keep_idx, :].contiguous()
                self.v_all[li] = v_cat[:, :, keep_idx, :].contiguous()
                self.h_all[li] = h_cat[keep_idx, :].contiguous()
                self.pos_all[li] = pos_cat[keep_idx].contiguous()
            else:
                self.k_pre[li], self.v_all[li], self.h_all[li], self.pos_all[li] = k_cat, v_cat, h_cat, pos_cat


def build_chunk_evict_steps(scores_raw: torch.Tensor, budget: int, chunk: int = 512, n_sinks: int = 4) -> list[tuple[torch.Tensor | None, torch.Tensor | None]]:
    """Returns per-chunk (keep_idx, ev_idx) in LOCAL cache coordinates for exact online eviction."""
    T = int(scores_raw.numel())
    device = scores_raw.device
    window = max(64, budget // 2)
    cur_raw = torch.empty((0,), device=device, dtype=torch.float32)
    cur_eff = torch.empty((0,), device=device, dtype=torch.float32)
    n_exc = 0
    steps = []
    for s in range(0, T, chunk):
        e = min(T, s + chunk)
        cur_raw = torch.cat([cur_raw, scores_raw[s:e]], dim=0)
        cur_eff = torch.cat([cur_eff, torch.full((e - s,), -1e9, device=device, dtype=torch.float32)], dim=0)
        kv_len = int(cur_raw.numel())
        if kv_len <= budget:
            steps.append((None, None))
            continue
        win_start = kv_len - window
        exc_cap = max(0, budget - n_sinks - window)
        new_start = n_sinks + n_exc
        if win_start > new_start:
            pooled = kv.bandpass_dilate_1d(cur_raw[new_start:], avg_k=9, dil_k=7)
            cur_eff[new_start:win_start] = pooled[: win_start - new_start]
        mid_len = win_start - n_sinks
        if mid_len > exc_cap:
            mid_sc = cur_eff[n_sinks:win_start]
            top_loc = torch.topk(mid_sc, k=exc_cap, sorted=False).indices
            kept_mid = (n_sinks + top_loc).sort().values
            bot_loc = torch.topk(-mid_sc, k=mid_len - exc_cap, sorted=False).indices
            ev_idx = (n_sinks + bot_loc).sort().values
            n_exc = exc_cap
        else:
            kept_mid = torch.arange(n_sinks, win_start, device=device)
            ev_idx = None
            n_exc = mid_len
        keep_idx = torch.cat([
            torch.arange(0, n_sinks, device=device),
            kept_mid,
            torch.arange(win_start, kv_len, device=device),
        ])
        cur_raw = cur_raw[keep_idx]
        cur_eff = cur_eff[keep_idx]
        steps.append((keep_idx, ev_idx))
    return steps


def sparse_topk_kl(student_logits: torch.Tensor, topk_vals: torch.Tensor, topk_idx: torch.Tensor, temp: float = 1.0) -> torch.Tensor:
    """Memory-efficient exact sparse top-K KL divergence between student logits [T, V] and full_kv teacher top-K [T, K]."""
    log_p_s = F.log_softmax(student_logits.float() / temp, dim=-1)
    log_p_s_k = torch.gather(log_p_s, dim=-1, index=topk_idx)  # [T, K]
    p_t = F.softmax(topk_vals.float() / temp, dim=-1)          # [T, K]
    log_p_t = F.log_softmax(topk_vals.float() / temp, dim=-1)
    return (p_t * (log_p_t - log_p_s_k)).sum(dim=-1).mean() * (temp * temp)


def main() -> int:
    t_all = time.perf_counter()
    random.seed(TRAIN_SEED)
    torch.manual_seed(TRAIN_SEED)
    torch.cuda.manual_seed_all(TRAIN_SEED)
    gpu = kv.assert_rtx_4090()
    device = torch.device("cuda:0")
    fwd_err, bwd_err = e2b.verify_gdn_forward_and_backward(device)
    print(f"GPU OK: {gpu} | GDN_BLOCK={e2b.GDN_BLOCK} exactness fwd={fwd_err:.2e} bwd={bwd_err:.2e}", flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    ).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    wt2_train_paras = [p.strip() for p in json.loads(WT2_TRAIN_JSON.read_text("utf-8")) if len(p.strip()) > 120]
    wt2_train_para_ids = [tok.encode(p + "\n", add_special_tokens=False) for p in wt2_train_paras]
    wt2_train_stream = [tid for p in wt2_train_para_ids for tid in p]

    wt2_test_paras = [p.strip() for p in json.loads(WT2_TEST_JSON.read_text("utf-8")) if len(p.strip()) > 120]
    wt2_test_para_ids = [tok.encode(p + "\n", add_special_tokens=False) for p in wt2_test_paras]
    wt2_test_all_ids = [tid for p in wt2_test_para_ids for tid in p]

    # =========================================================================
    # PHASE 1: Train Balanced Multi-Doc PrefillSalienceBridge S_theta v2
    # =========================================================================
    salience_v2 = e2a.PrefillSalienceBridge(
        hidden_dim=model.config.hidden_size, n_layers=model.config.num_hidden_layers
    ).to(device)
    ctrl_ext = kv.KVFoldController(model)

    t_p1 = time.perf_counter()
    tr_rng = random.Random(TRAIN_SEED)
    dataset: list[dict[str, Any]] = []
    N_LM, N_MP, N_SQ = 80, 35, 35
    print(f"[PHASE 1] Extracting {N_LM} WT2-LM + {N_MP} Multi-Paragraph QA + {N_SQ} Single-Fact QA disjoint samples...", flush=True)
    for i in range(N_LM):
        ctx_ids, fut_ids = e2a.build_lm_continuation_example(tr_rng, wt2_train_stream, ctx_len=3072, fut_len=512)
        h35, z_rls, tgt = e2a.extract_teacher_sample(model, ctrl_ext, ctx_ids, fut_ids, device, exclude_tail=384)
        dataset.append({"kind": "lm", "h35": h35, "z_rls": z_rls, "tgt": tgt, "span": None})
        if (i + 1) % 20 == 0:
            print(f"  LM {i+1:2d}/{N_LM} ({time.perf_counter()-t_p1:.1f}s)", flush=True)
    for i in range(N_MP):
        ctx_ids, q_ids, span = build_multiparagraph_wt2_qa(tr_rng, wt2_train_paras, wt2_train_para_ids, tok, ctx_len=3400)
        h35, z_rls, tgt = e2a.extract_teacher_sample(model, ctrl_ext, ctx_ids, q_ids, device, exclude_tail=0)
        dataset.append({"kind": "mp", "h35": h35, "z_rls": z_rls, "tgt": tgt, "span": span})
        if (i + 1) % 15 == 0 or i + 1 == N_MP:
            print(f"  MP {i+1:2d}/{N_MP} ({time.perf_counter()-t_p1:.1f}s)", flush=True)
    for i in range(N_SQ):
        ctx_ids, q_ids, span = e2a.build_disjoint_qa_example(tr_rng, wt2_train_para_ids, tok, ctx_len=3400)
        h35, z_rls, tgt = e2a.extract_teacher_sample(model, ctrl_ext, ctx_ids, q_ids, device, exclude_tail=0)
        dataset.append({"kind": "sq", "h35": h35, "z_rls": z_rls, "tgt": tgt, "span": span})
        if (i + 1) % 15 == 0 or i + 1 == N_SQ:
            print(f"  SQ {i+1:2d}/{N_SQ} ({time.perf_counter()-t_p1:.1f}s)", flush=True)

    # Stratified 88/12 train/val split
    lms = [d for d in dataset if d["kind"] == "lm"]
    mps = [d for d in dataset if d["kind"] == "mp"]
    sqs = [d for d in dataset if d["kind"] == "sq"]
    train_s = lms[:70] + mps[:30] + sqs[:30]
    val_s = lms[70:] + mps[30:] + sqs[30:]

    t_s_tr = time.perf_counter()
    opt_s = torch.optim.AdamW(salience_v2.parameters(), lr=1.2e-3, weight_decay=2e-2)
    n_ep_s = 16
    sched_s = torch.optim.lr_scheduler.CosineAnnealingLR(opt_s, T_max=n_ep_s * len(train_s))
    kind_w = {"lm": 1.35, "mp": 1.20, "sq": 0.85}

    best_s_metric = -1.0
    best_s_state = None
    s_train_log = []
    for ep in range(n_ep_s):
        salience_v2.train()
        tr_rng.shuffle(train_s)
        tr_l = 0.0
        for item in train_s:
            h35 = item["h35"].to(device=device, dtype=torch.float32)
            z = item["z_rls"].to(device=device, dtype=torch.float32)
            tgt = item["tgt"].to(device)
            pred = salience_v2(h35, z)
            p, y = pred[16:], tgt[16:]
            y = y / y.sum().clamp(min=1e-8)
            loss_kl = F.kl_div(F.log_softmax(p, dim=0), y, reduction="sum")
            k_top = max(8, int(0.05 * y.numel()))
            thr = torch.topk(y, k=k_top).values[-1]
            loss_bce = F.binary_cross_entropy_with_logits(p, (y >= thr).float(), pos_weight=torch.tensor(10.0, device=device))
            # Mild anchor on rls_skip >= 0.85 so RLS diversity is preserved
            reg_skip = 0.1 * F.relu(0.90 - salience_v2.rls_skip).pow(2)
            loss = kind_w[item["kind"]] * (loss_kl + 0.30 * loss_bce) + reg_skip
            opt_s.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(salience_v2.parameters(), 1.0)
            opt_s.step()
            sched_s.step()
            tr_l += float(loss.item())

        salience_v2.eval()
        v_lm, v_mp, v_sq_cov = [], [], []
        with torch.no_grad():
            for item in val_s:
                pred = salience_v2(item["h35"].to(device=device, dtype=torch.float32), item["z_rls"].to(device=device, dtype=torch.float32))
                y = item["tgt"].to(device)[16:]
                y = y / y.sum().clamp(min=1e-8)
                k5 = max(8, int(0.05 * y.numel()))
                ret = float(y[torch.topk(pred[16:], k=k5).indices].sum().item())
                if item["kind"] == "lm":
                    v_lm.append(ret)
                elif item["kind"] == "mp":
                    v_mp.append(ret)
                else:
                    fa, fb = item["span"]
                    sm = kv.bandpass_dilate_1d(pred, avg_k=9, dil_k=7)
                    kept = set((16 + torch.topk(sm[16:], k=k5).indices).tolist())
                    v_sq_cov.append(len(set(range(fa, fb)) & kept) / max(1, fb - fa))
        m_lm = sum(v_lm) / len(v_lm)
        m_mp = sum(v_mp) / len(v_mp)
        m_sq = sum(v_sq_cov) / len(v_sq_cov)
        score = m_lm + m_mp + 0.8 * m_sq
        if score > best_s_metric:
            best_s_metric = score
            best_s_state = {k: v.detach().cpu().clone() for k, v in salience_v2.state_dict().items()}
        if (ep + 1) in (1, 4, 8, 12, 16):
            rec = {"ep": ep + 1, "tr_loss": round(tr_l / len(train_s), 4), "val_lm5": round(m_lm, 4), "val_mp5": round(m_mp, 4), "val_sq_cov5": round(m_sq, 4), "rls_skip": round(float(salience_v2.rls_skip.item()), 4)}
            s_train_log.append(rec)
            print(f"  [S_v2 ep {ep+1:2d}/{n_ep_s}] {rec}", flush=True)

    assert best_s_state is not None
    salience_v2.load_state_dict(best_s_state)
    salience_v2.eval()
    for p in salience_v2.parameters():
        p.requires_grad_(False)
    torch.save({"state_dict": best_s_state, "train_log": s_train_log}, S_V2_CKPT)
    print(f"[PHASE 1 DONE] Saved S_theta v2 ({time.perf_counter()-t_s_tr:.1f}s train) -> {S_V2_CKPT}", flush=True)
    del dataset, lms, mps, sqs, train_s, val_s

    # =========================================================================
    # PHASE 2: End-to-End Logit KL + CE Polish of DeltaNetBridge M_theta (36 layers jointly!)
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
    e002b_data = torch.load(E002B_CKPT, map_location=device, weights_only=True)
    mem_bridges.load_state_dict(e002b_data["state_dict"])
    print(f"[PHASE 2] Warm-started M_theta from {E002B_CKPT}", flush=True)

    # Extract 64 disjoint 4K WT2-train docs (56 train / 8 val) with exact full_kv top-32 teacher logits + RLS & S_v2 scores!
    N_E2E_TR, N_E2E_VA, DOC_LEN = 56, 8, 4096
    stride_e = (len(wt2_train_stream) - DOC_LEN) // (N_E2E_TR + N_E2E_VA)
    e2e_raw_docs = [wt2_train_stream[i * stride_e : i * stride_e + DOC_LEN] for i in range(N_E2E_TR + N_E2E_VA)]
    tr_rng.shuffle(e2e_raw_docs)

    print(f"[PHASE 2] Caching full_kv top-32 teacher logits + RLS/S_v2 scores for {len(e2e_raw_docs)} x 4K docs...", flush=True)
    e2e_cache: list[dict[str, Any]] = []
    with torch.no_grad():
        for di, doc_ids in enumerate(e2e_raw_docs):
            inp = torch.tensor([doc_ids], device=device)
            captured_h35: list[torch.Tensor] = []
            def h_hook(mod, i, o):
                t = o[0] if isinstance(o, tuple) else o
                captured_h35.append(t[0].detach().float())
            hh = model.model.layers[-1].register_forward_hook(h_hook)
            ctrl_ext.configure("full_kv", budget=25000, gamma=0.995)
            # Run in 512-token chunks to keep teacher logits peak VRAM tiny!
            top_v_chunks, top_i_chunks = [], []
            z_mat = torch.zeros((DOC_LEN, ctrl_ext.n_layers), device=device, dtype=torch.float32)
            for s in range(0, DOC_LEN, CHUNK_SIZE):
                e = min(DOC_LEN, s + CHUNK_SIZE)
                ctrl_ext.cur_base_pos = s
                cp = torch.arange(s, e, device=device, dtype=torch.long)
                lg = model(input_ids=inp[:, s:e], cache_position=cp, use_cache=False).logits[0]  # [512, V]
                tv, ti = torch.topk(lg, k=32, dim=-1)
                top_v_chunks.append(tv.to(torch.float16).cpu())
                top_i_chunks.append(ti.to(torch.int32).cpu())
                for li, st in enumerate(ctrl_ext.states):
                    z_mat[s:e, li] = st.update_rls_and_score(st.k_pre[:, :, s:e, :])
            ctrl_ext.cur_base_pos = None
            hh.remove()
            h35_doc = torch.cat(captured_h35, dim=0)  # [4096, 2560]
            rls_sc = z_mat.mean(dim=-1).cpu()
            sal_sc = salience_v2(h35_doc, z_mat).detach().cpu()
            e2e_cache.append({
                "ids": doc_ids,
                "top_v": torch.cat(top_v_chunks, dim=0),
                "top_i": torch.cat(top_i_chunks, dim=0),
                "rls_sc": rls_sc,
                "sal_sc": sal_sc,
            })
            if (di + 1) % 16 == 0:
                print(f"  Cached {di+1:2d}/{len(e2e_raw_docs)} teacher docs ({time.perf_counter()-t_p2:.1f}s)", flush=True)

    ctrl_ext.restore()
    e2e_train = e2e_cache[:N_E2E_TR]
    e2e_val = e2e_cache[N_E2E_TR:]

    # Install TrainableMBridgeController for 36-layer checkpointed E2E KL polish!
    tctrl = TrainableMBridgeController(model, mem_bridges)
    tctrl.active = True

    def eval_e2e_val(budget_v: int = 819, use_sal: bool = False) -> tuple[float, float]:
        mem_bridges.eval()
        kl_s, ce_s, n_ch = 0.0, 0.0, 0
        with torch.no_grad():
            for item in e2e_val:
                inp = torch.tensor([item["ids"]], device=device)
                sc = (item["sal_sc"] if use_sal else item["rls_sc"]).to(device)
                steps = build_chunk_evict_steps(sc, budget=budget_v, chunk=CHUNK_SIZE)
                tctrl.reset(device)
                for ci, (keep_i, ev_i) in enumerate(steps):
                    s, e = ci * CHUNK_SIZE, min(DOC_LEN, (ci + 1) * CHUNK_SIZE)
                    lg = tctrl.forward_chunk_checkpointed(inp[:, s:e], base_pos=s, require_grad=False)[0]
                    if ci >= 2:  # post-eviction chunks!
                        tv = item["top_v"][s:e].to(device)
                        ti = item["top_i"][s:e].to(device=device, dtype=torch.long)
                        kl_s += float(sparse_topk_kl(lg, tv, ti, temp=1.0).item())
                        ce_s += float(F.cross_entropy(lg[:-1].float(), inp[0, s + 1 : e]).item())
                        n_ch += 1
                    tctrl.commit_and_evict(keep_i, ev_i)
        return round(kl_s / max(1, n_ch), 4), round(math.exp(ce_s / max(1, n_ch)), 3)

    base_rls_kl, base_rls_ppl = eval_e2e_val(819, use_sal=False)
    base_sal_kl, base_sal_ppl = eval_e2e_val(819, use_sal=True)
    print(f"[PHASE 2 PRE-POLISH VAL 4K b=819] rls: KL={base_rls_kl} PPL={base_rls_ppl} | sal_v2: KL={base_sal_kl} PPL={base_sal_ppl}", flush=True)

    # Fine-tune M_theta end-to-end with conservative LR (warm-started!) + gradient accumulation across chunks
    opt_m = torch.optim.AdamW(mem_bridges.parameters(), lr=4e-4, weight_decay=1e-2)
    n_ep_m = 2
    sched_m = torch.optim.lr_scheduler.CosineAnnealingLR(opt_m, T_max=n_ep_m * len(e2e_train), eta_min=5e-5)

    best_m_ppl = 0.5 * (base_rls_ppl + base_sal_ppl)
    best_m_state = {k: v.detach().cpu().clone() for k, v in mem_bridges.state_dict().items()}
    m_e2e_log = [{"ep": 0, "val_rls_kl": base_rls_kl, "val_rls_ppl": base_rls_ppl, "val_sal_kl": base_sal_kl, "val_sal_ppl": base_sal_ppl}]

    # Verify non-zero end-to-end gradients into BOTH write side (layer 0 k_up/w_beta) & read side (layer 35 w_gate) on doc 0!
    grad_verified = False
    for ep in range(n_ep_m):
        ep_t0 = time.perf_counter()
        tr_rng.shuffle(e2e_train)
        mem_bridges.train()
        ep_kl, ep_ce, n_doc_ch = 0.0, 0.0, 0
        for di, item in enumerate(e2e_train):
            inp = torch.tensor([item["ids"]], device=device)
            use_sal = (di % 2 == 1)
            bud = (819, 1228, 1638)[di % 3]
            sc = (item["sal_sc"] if use_sal else item["rls_sc"]).to(device)
            steps = build_chunk_evict_steps(sc, budget=bud, chunk=CHUNK_SIZE)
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
                    l_kl = sparse_topk_kl(lg, tv, ti, temp=1.0)
                    l_ce = F.cross_entropy(lg[:-1].float(), inp[0, s + 1 : e])
                    loss_c = (l_kl + 0.15 * l_ce) / denom
                    loss_c.backward()
                    ep_kl += float(l_kl.detach().item())
                    ep_ce += float(l_ce.detach().item())
                    n_doc_ch += 1
                tctrl.commit_and_evict(keep_i, ev_i)

            if not grad_verified:
                g_w0 = float(mem_bridges[0].w_beta.weight.grad.abs().max().item()) if mem_bridges[0].w_beta.weight.grad is not None else 0.0
                g_r35 = float(mem_bridges[-1].w_gate.weight.grad.abs().max().item()) if mem_bridges[-1].w_gate.weight.grad is not None else 0.0
                print(f"  [GRAD CHECK] L0 write_beta_grad={g_w0:.3e} | L35 read_gate_grad={g_r35:.3e} | pk={torch.cuda.max_memory_allocated()/1024**3:.2f}G", flush=True)
                assert g_w0 > 0.0 and g_r35 > 0.0, "Missing E2E gradients!"
                grad_verified = True

            torch.nn.utils.clip_grad_norm_(mem_bridges.parameters(), 1.0)
            opt_m.step()
            sched_m.step()

            if (di + 1) % 14 == 0:
                print(
                    f"  [E2E ep {ep+1}/{n_ep_m} doc {di+1:2d}/{len(e2e_train)}] "
                    f"tr_KL={ep_kl/max(1,n_doc_ch):.4f} tr_PPL={math.exp(ep_ce/max(1,n_doc_ch)):.3f} "
                    f"pk={torch.cuda.max_memory_allocated()/1024**3:.2f}G ({time.perf_counter()-ep_t0:.1f}s)",
                    flush=True,
                )

        vr_kl, vr_ppl = eval_e2e_val(819, use_sal=False)
        vs_kl, vs_ppl = eval_e2e_val(819, use_sal=True)
        avg_ppl = 0.5 * (vr_ppl + vs_ppl)
        if avg_ppl < best_m_ppl:
            best_m_ppl = avg_ppl
            best_m_state = {k: v.detach().cpu().clone() for k, v in mem_bridges.state_dict().items()}
        rec = {"ep": ep + 1, "val_rls_kl": vr_kl, "val_rls_ppl": vr_ppl, "val_sal_kl": vs_kl, "val_sal_ppl": vs_ppl, "elapsed_s": round(time.perf_counter() - ep_t0, 1)}
        m_e2e_log.append(rec)
        print(f"[E2E EPOCH {ep+1}/{n_ep_m}] {rec}", flush=True)

    tctrl.active = False
    tctrl.restore()
    mem_bridges.load_state_dict(best_m_state)
    mem_bridges.eval()
    for p in mem_bridges.parameters():
        p.requires_grad_(False)
    torch.save({"state_dict": best_m_state, "e2e_log": m_e2e_log}, M_E2E_CKPT)
    print(f"[PHASE 2 DONE] Saved best M_theta_e2e ({time.perf_counter()-t_p2:.1f}s total) -> {M_E2E_CKPT}", flush=True)
    del e2e_cache, e2e_train, e2e_val
    torch.cuda.empty_cache()

    # =========================================================================
    # PHASE 3: Full Held-Out Evaluation (Exact E001/E002A/E002B apples-to-apples!)
    # =========================================================================
    ctrl = e2b.DualBridgeKVFoldController(model, salience_v2, mem_bridges)

    # 3.1 Short-context bit-for-bit 0.0 parity
    sample_ids = tok.encode("The derivative of sin(x) with respect to x is cos(x). " * 30, add_special_tokens=False)[:256]
    inp_p = torch.tensor([sample_ids], device=device)
    short_parity: dict[str, float] = {}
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

        for mname in ("kvfold_salience", "kvfold_rls_mbridge", "kvfold_salience_mbridge"):
            ctrl.configure(mname, budget=512)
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
            short_parity[f"{mname}_prefill"] = p_diff
            short_parity[f"{mname}_decode16"] = d_diff
    print(f"[EVAL 1 short-ctx parity] {short_parity}", flush=True)

    # Identical held-out eval instances to E001 / E002A / E002B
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

    hotpot_raw = json.loads(HOTPOT_VAL_JSON.read_text("utf-8"))
    hp_rng = random.Random(EVAL_SEED + 999)
    hp_cases = e2a.build_hotpot_long_12k(hotpot_raw, wt2_test_para_ids, tok, hp_rng, n_eval=25, target_ctx=12000)

    # 3.2 16K Suite: S_v2 alone, rls + M_e2e, and unified S_v2 + M_e2e!
    eval_16k: dict[str, Any] = {}
    with torch.no_grad():
        for tag, mname in [
            ("salience_v2_only", "kvfold_salience"),
            ("rls_mbridge_e2e", "kvfold_rls_mbridge"),
            ("unified_s2_m_e2e", "kvfold_salience_mbridge"),
        ]:
            for bud in (819, 1638):
                t_e = time.perf_counter()
                nll_sum, nll_tok = 0.0, 0
                for seg in wt2_chunks:
                    ctrl.configure(mname, budget=bud, gamma=0.995)
                    p_ids = torch.tensor([seg[:16128]], device=device)
                    t_ids = torch.tensor([seg[16128:16384]], device=device)
                    _ = kv.stream_prefill(model, ctrl, p_ids, chunk=CHUNK_SIZE)
                    tl = kv.stream_prefill(model, ctrl, t_ids, chunk=256, base_pos=16128)
                    loss = F.cross_entropy(tl[0, :-1].float(), t_ids[0, 1:], reduction="sum")
                    nll_sum += float(loss.item())
                    nll_tok += int(t_ids[0, 1:].numel())
                wt2_ppl = round(math.exp(nll_sum / max(1, nll_tok)), 3)

                b_hits = 0
                for case in niah_bracket:
                    ctrl.configure(mname, budget=bud, gamma=0.995)
                    inp_c = torch.tensor([case["ids"]], device=device)
                    logits = kv.stream_prefill(model, ctrl, inp_c, chunk=CHUNK_SIZE)
                    ans = kv.greedy_decode_answer(model, ctrl, tok, logits, inp_c.shape[1], max_new=16)
                    b_hits += int(case["key"] in ans)

                s_hits = 0
                for case in niah_seamless:
                    ctrl.configure(mname, budget=bud, gamma=0.995)
                    inp_c = torch.tensor([case["ids"]], device=device)
                    logits = kv.stream_prefill(model, ctrl, inp_c, chunk=CHUNK_SIZE)
                    ans = kv.greedy_decode_answer(model, ctrl, tok, logits, inp_c.shape[1], max_new=16)
                    s_hits += int(case["key"] in ans)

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
                    f"[EVAL 2 {label:24s}] WT2_16K={wt2_ppl:6.3f} | brk={b_hits:2d}/15 ({100*b_hits/15:5.1f}%) "
                    f"| seam={s_hits:2d}/15 ({100*s_hits/15:5.1f}%) ({eval_16k[label]['elapsed_s']}s)",
                    flush=True,
                )

    # 3.3 HotpotQA-12K (n=25, b=1228)
    hp_results: dict[str, Any] = {}
    with torch.no_grad():
        for tag, mname in [
            ("salience_v2_only", "kvfold_salience"),
            ("rls_mbridge_e2e", "kvfold_rls_mbridge"),
            ("unified_s2_m_e2e", "kvfold_salience_mbridge"),
        ]:
            t_h = time.perf_counter()
            hits = 0
            for c in hp_cases:
                ctrl.configure(mname, budget=1228, gamma=0.995)
                inp_c = torch.tensor([c["ids"]], device=device)
                logits = kv.stream_prefill(model, ctrl, inp_c, chunk=CHUNK_SIZE)
                ans = kv.greedy_decode_answer(model, ctrl, tok, logits, inp_c.shape[1], max_new=24)
                hits += int(e2a.hotpot_match(ans, c["answer"]))
            hp_results[f"{tag}_b1228"] = {"hits": hits, "total": 25, "acc": round(hits / 25, 4), "elapsed_s": round(time.perf_counter() - t_h, 1)}
            print(f"[EVAL 3 HotpotQA-12K {tag:20s}] {hits:2d}/25 ({100*hits/25:5.1f}%) ({hp_results[f'{tag}_b1228']['elapsed_s']}s)", flush=True)

    # 3.4 Hard /compact (30 queries) for unified S_v2 + M_e2e
    compact_hits, compact_by_fact = 0, {"ALPHA": 0, "BRAVO": 0, "CHARLIE": 0}
    with torch.no_grad():
        for si, (sys_ids, body_ids, facts, spans) in enumerate(compact_sessions):
            full_ids = sys_ids + body_ids
            sys_len = len(sys_ids)
            inp_s = torch.tensor([full_ids], device=device)
            ctrl.configure("kvfold_salience_mbridge", budget=1024, gamma=0.995, capture_sys_len=sys_len)
            _ = kv.stream_prefill(model, ctrl, inp_s, chunk=CHUNK_SIZE)
            n_e = ctrl.compact_all_layers(sys_len=sys_len, max_exc=512, decay_m=0.85, mode="kvfold_rls_full")
            next_p = sys_len + n_e
            saved_states = [
                (st.k_pre.clone(), st.v.clone(), st.pos.clone(), st.score.clone(), st.n_sinks, st.n_exc, st.M.clone(), st.err_count)
                for st in ctrl.states
            ]
            saved_rls = (ctrl.rls_raw_scores.clone(), ctrl.rls_eff_scores.clone())
            saved_hc = [hc.clone() if hc is not None else None for hc in ctrl.h_caches]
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
                for li, (st, sv) in enumerate(zip(ctrl.states, saved_states)):
                    st.k_pre, st.v, st.pos, st.score, st.n_sinks, st.n_exc, st.M, st.err_count = (
                        sv[0].clone(), sv[1].clone(), sv[2].clone(), sv[3].clone(), sv[4], sv[5], sv[6].clone(), sv[7]
                    )
                    ctrl.h_caches[li] = saved_hc[li].clone() if saved_hc[li] is not None else None
                ctrl.rls_raw_scores, ctrl.rls_eff_scores = saved_rls[0].clone(), saved_rls[1].clone()
    compact_res = {"hits": compact_hits, "total": 30, "acc": round(compact_hits / 30, 4), "by_fact": compact_by_fact}
    print(f"[EVAL 4 /compact unified_s2_m_e2e_512] {compact_hits}/30 ({100*compact_hits/30:.1f}%) | {compact_by_fact}", flush=True)

    ctrl.restore()
    report = {
        "run_id": "KVFOLD-E003A-UNIFIED-E2E-4090",
        "model": MODEL_ID,
        "gpu": gpu,
        "gdn_block": e2b.GDN_BLOCK,
        "s_v2_train_log": s_train_log,
        "m_e2e_log": m_e2e_log,
        "short_ctx_parity": short_parity,
        "eval_16k": eval_16k,
        "hotpotqa_12k": hp_results,
        "compact_survival_512": compact_res,
        "elapsed_s": round(time.perf_counter() - t_all, 1),
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"DONE_KVFOLD_E003A in {report['elapsed_s']}s -> {RESULTS_PATH}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
