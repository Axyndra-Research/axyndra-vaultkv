"""Unit tests for Axyndra VaultKV-MLA (exact learnable-sink SDPA, matrix-absorbed MLA, bounded cache)."""
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from axyndra_vaultkv.hy41_mla import (
    OnlineLatentRLS,
    VaultKVMLACache,
    VaultKVMLAConfig,
    absorbed_mla_decode_attn,
    exact_sink_sdpa,
)


def test_sink_and_absorbed_mla_parity():
    torch.manual_seed(42)
    B, H, Sq, Sk, d_nope, d_rot, d_v, d_c = 1, 8, 5, 64, 48, 16, 64, 128
    scaling = (d_nope + d_rot) ** -0.5

    class DummyAttn(nn.Module):
        def __init__(self):
            super().__init__()
            self.kv_lora_rank = d_c
            self.qk_nope_head_dim = d_nope
            self.qk_rope_head_dim = d_rot
            self.v_head_dim = d_v
            self.kv_b_proj = nn.Linear(d_c, H * (d_nope + d_v), bias=False)

    attn = DummyAttn().eval()
    q_pass = torch.randn(B, H, Sq, d_nope)
    q_rot = torch.randn(B, H, Sq, d_rot)
    k_pass = torch.randn(B, 1, Sk, d_c)
    k_rot = torch.randn(B, 1, Sk, d_rot)
    sinks = torch.randn(H) * 2.0

    # Reference HF expand_kv + eager_attention_forward with learnable sinks
    kv_exp = attn.kv_b_proj(k_pass).view(B, Sk, H, d_nope + d_v).transpose(1, 2)
    k_nope, v = torch.split(kv_exp, [d_nope, d_v], dim=-1)
    k = torch.cat([k_nope, k_rot.expand(-1, H, -1, -1)], dim=-1)
    q = torch.cat([q_pass, q_rot], dim=-1)
    past = Sk - Sq
    qi = torch.arange(Sq).unsqueeze(1) + past
    ki = torch.arange(Sk).unsqueeze(0)
    mask = torch.where(ki > qi, float("-inf"), 0.0).view(1, 1, Sq, Sk)
    w = torch.matmul(q, k.transpose(-2, -1)) * scaling + mask
    w_s = torch.cat([w, sinks.view(1, H, 1, 1).expand(B, H, Sq, 1)], dim=-1)
    w_s = w_s - w_s.max(dim=-1, keepdim=True).values
    p = F.softmax(w_s, dim=-1)[..., :-1]
    ref = torch.matmul(p, v).transpose(1, 2).contiguous()

    out_sdpa = exact_sink_sdpa(q, k, v, sinks, scaling, is_causal=True)
    out_abs = absorbed_mla_decode_attn(attn, q_pass, q_rot, k_pass, k_rot, sinks, scaling, is_causal=True)
    err_sdpa = (ref - out_sdpa).abs().max().item()
    err_abs = (ref - out_abs).abs().max().item()
    print(f"MATH_PARITY_CPU: exact_sink_sdpa_err={err_sdpa:.2e} | absorbed_mla_err={err_abs:.2e}")
    assert err_sdpa < 1e-6, f"SDPA sink mismatch: {err_sdpa}"
    assert err_abs < 1e-5, f"Absorbed MLA mismatch: {err_abs}"


def test_vaultkv_mla_cache_invariants():
    class DummyCfg:
        num_hidden_layers = 6
        layer_types = [
            "indexed_attention", "sliding_attention", "sliding_attention",
            "indexed_attention", "sliding_attention", "indexed_attention",
        ]
        sliding_window = 16
        kv_lora_rank = 32
        qk_rope_head_dim = 8

    cache = VaultKVMLACache(
        DummyCfg(),
        VaultKVMLAConfig(budget=64, elastic_budget=False, local_window=16, sink_tokens=4),
        device="cpu",
    )
    for step in range(4):
        kp = torch.randn(1, 1, 32, 32)
        kr = torch.randn(1, 1, 32, 8)
        for l in range(6):
            cache.update_layer(l, kp, kr)
        cache.seen_tokens += 32
        ev = cache.maybe_evict_global()
        if step <= 1:
            assert not ev, "Must NOT evict while <= budget!"
            assert cache.k_pass[0].shape[2] == (step + 1) * 32
        else:
            assert ev, "Must evict when > budget!"
            assert cache.k_pass[0].shape[2] == 64
    assert cache.k_pass[1].shape[2] == 16
    print(
        f"CACHE_OK: seen={cache.seen_tokens} global_len={cache.k_pass[0].shape[2]} "
        f"swa_len={cache.k_pass[1].shape[2]} compactions={cache.compaction_events} bytes={cache.kv_bytes()}"
    )


def test_vaultkv_mla_speculative_rollback():
    """Verify speculative 8-token append + rollback_tail matches 3-token append bit-identically on SWA & Global + RLS!"""
    torch.manual_seed(7)

    class DummyCfg:
        num_hidden_layers = 4
        layer_types = ["indexed_attention", "sliding_attention", "indexed_attention", "sliding_attention"]
        sliding_window = 16
        kv_lora_rank = 32
        qk_rope_head_dim = 8

    cfg = DummyCfg()
    vcfg = VaultKVMLAConfig(budget=64, elastic_budget=False, local_window=16, sink_tokens=4)
    c_ref = VaultKVMLACache(cfg, vcfg, device="cpu")
    c_spec = VaultKVMLACache(cfg, vcfg, device="cpu")

    # Prefill 24 tokens (> sliding_window=16!) into both caches identically
    kp_pf = [torch.randn(1, 1, 24, 32) for _ in range(4)]
    kr_pf = [torch.randn(1, 1, 24, 8) for _ in range(4)]
    for l in range(4):
        c_ref.update_layer(l, kp_pf[l], kr_pf[l])
        c_spec.update_layer(l, kp_pf[l].clone(), kr_pf[l].clone())
    c_ref.seen_tokens = 24
    c_spec.seen_tokens = 24
    c_ref.global_pos = torch.arange(24)
    c_spec.global_pos = torch.arange(24)

    # Speculate 8 tokens, accept only 3 (drop 5)
    kp_8 = [torch.randn(1, 1, 8, 32) for _ in range(4)]
    kr_8 = [torch.randn(1, 1, 8, 8) for _ in range(4)]
    for l in range(4):
        c_ref.update_layer(l, kp_8[l][:, :, :3, :], kr_8[l][:, :, :3, :], update_rls=True)
        c_spec.update_layer(l, kp_8[l], kr_8[l], update_rls=False)
    c_ref.seen_tokens += 3
    c_ref.global_pos = torch.cat([c_ref.global_pos, torch.arange(24, 27)])
    c_spec.seen_tokens += 8
    c_spec.global_pos = torch.cat([c_spec.global_pos, torch.arange(24, 32)])
    c_spec.rollback_tail(n_drop=5, n_commit_rls=3)

    assert c_spec.seen_tokens == c_ref.seen_tokens == 27
    assert torch.equal(c_spec.global_pos, c_ref.global_pos)
    for l in range(4):
        assert torch.equal(c_spec.k_pass[l], c_ref.k_pass[l]), f"k_pass mismatch layer {l}"
        assert torch.equal(c_spec.k_rot[l], c_ref.k_rot[l]), f"k_rot mismatch layer {l}"
    assert torch.allclose(c_spec.rls.gram, c_ref.rls.gram, atol=1e-6), "RLS Gram mismatch after rollback!"


def test_online_latent_rls_trace_gate():
    """Verify GLN zero-SVD trace gate skips >= 50% of solves across 16 cumulative chunks with > 0.999 cosine!"""
    torch.manual_seed(123)
    d = 64
    r_exact = OnlineLatentRLS(num_global_layers=2, kv_lora_rank=d, trace_gate_eps=0.0, device="cpu")
    r_gated = OnlineLatentRLS(num_global_layers=2, kv_lora_rank=d, trace_gate_eps=0.25, device="cpu")
    s_ex, s_gt = [], []
    for _ in range(32):
        kp = torch.randn(1, 1, 512, d)
        for l in range(2):
            r_exact.update(l, kp)
            r_gated.update(l, kp)
        s_ex.append(r_exact.score_layer(0, kp))
        s_gt.append(r_gated.score_layer(0, kp))
    v_ex = torch.cat(s_ex)
    v_gt = torch.cat(s_gt)
    cos = float(F.cosine_similarity(v_ex.unsqueeze(0), v_gt.unsqueeze(0)).item())
    skip_pct = 100.0 * (1.0 - r_gated.gate_refreshes / max(1, r_gated.gate_checks))
    print(f"TRACE_GATE_OK: skip={skip_pct:.1f}% ({r_gated.gate_refreshes}/{r_gated.gate_checks}) cos={cos:.6f}")
    assert skip_pct >= 75.0, f"Expected >=75% skip, got {skip_pct}"
    assert cos >= 0.9999, f"Expected >=0.9999 cosine, got {cos}"


if __name__ == "__main__":
    test_sink_and_absorbed_mla_parity()
    test_vaultkv_mla_cache_invariants()
    test_vaultkv_mla_speculative_rollback()
    test_online_latent_rls_trace_gate()
    print("ALL_HY41_MLA_TESTS_PASSED")
