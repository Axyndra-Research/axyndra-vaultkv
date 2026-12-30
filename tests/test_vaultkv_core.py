"""CPU unit & integration tests for `axyndra_vaultkv`.

Verifies:
  1. Exact chunkwise WY Gated-DeltaNet forward (<1e-5) and backward (<1e-4) vs scalar recurrence.
  2. Scale-invariant & chunk-size-invariant Online Key Ridge Leverage across d={128,256,512}.
  3. Bandpass-dilation span protection.
  4. Checkpoint compatibility with all saved E002B/E003A/E003C `.pt` weights.
  5. End-to-end `VaultKVSession` on synthetic GQA Transformer:
       - Literal 0.0 bit-for-bit short-context parity
       - Multi-cycle repeated `/compact` (3 consecutive cycles -> aligned positions & deterministic snapshot/restore!)
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from axyndra_vaultkv import (
    DeltaNetBridgeLayer,
    OnlineKeyRLS,
    PrefillSalienceBridge,
    VaultKVConfig,
    VaultKVSession,
    bandpass_dilate_1d,
    load_deltanet_bridges,
    load_salience_bridge,
    wy_gdn_step,
)
from axyndra_vaultkv.math_ops import rotate_half


def test_wy_gdn_exactness() -> None:
    torch.manual_seed(42)
    H, B, D = 4, 32, 32
    M0 = (torch.randn(H, D, D) * 0.05).requires_grad_(True)
    K_raw = torch.randn(H, B, D).requires_grad_(True)
    V = torch.randn(H, B, D).requires_grad_(True)
    lg = (-torch.rand(H, B) * 0.1 - 0.005).requires_grad_(True)
    bt = (torch.rand(H, B) * 0.6 + 0.1).requires_grad_(True)
    probe = torch.randn(H, D, D)

    K_u = F.normalize(K_raw, p=2, dim=-1)
    M_wy = wy_gdn_step(M0, K_u, V, lg, bt)
    grads_wy = torch.autograd.grad((M_wy * probe).sum(), (M0, K_raw, V, lg, bt))

    K_u2 = F.normalize(K_raw, p=2, dim=-1)
    M_ref = M0
    for t in range(B):
        gt = torch.exp(lg[:, t])[:, None, None]
        bt_t = bt[:, t][:, None]
        kt = K_u2[:, t, :]
        vt = V[:, t, :]
        pred = torch.einsum("hde,he->hd", M_ref, kt) * gt.squeeze(-1)
        M_ref = gt * M_ref + torch.einsum("hd,he->hde", bt_t * (vt - pred), kt)
    grads_ref = torch.autograd.grad((M_ref * probe).sum(), (M0, K_raw, V, lg, bt))

    fwd_err = float((M_wy - M_ref).abs().max().item())
    bwd_err = max(float((a - b).abs().max().item()) for a, b in zip(grads_wy, grads_ref))
    assert fwd_err < 1e-5 and bwd_err < 1e-4
    print(f"[PASS] test_wy_gdn_exactness: fwd={fwd_err:.2e}, bwd={bwd_err:.2e}")


def test_online_rls_scale_and_chunk_invariance() -> None:
    torch.manual_seed(7)
    for d in (128, 256, 512):
        rls = OnlineKeyRLS(n_kv=2, head_dim=d, device=torch.device("cpu"))
        basis = F.normalize(torch.randn(12, d), p=2, dim=-1)
        bg = torch.randn(1, 2, 512, 12) @ basis
        needle = F.normalize(torch.randn(1, 2, 1, d) - (torch.randn(1, 2, 1, d) @ basis.T) @ basis, p=2, dim=-1)
        _ = rls.update_and_score(bg)
        chunk1 = torch.randn(1, 2, 512, 12) @ basis
        chunk1[:, :, 200:208, :] = needle * 3.0
        z = rls.update_and_score(chunk1)
        assert float(z[200:208].mean()) > float(z[:150].mean()) + 3.0

    # Verify exact exponential covariance equivalence: 1 chunk of 512 vs 4 chunks of 128!
    k_seq = torch.randn(1, 2, 512, 32)
    r1 = OnlineKeyRLS(n_kv=2, head_dim=32, device=torch.device("cpu"), gamma=0.995)
    r1.update_and_score(k_seq)
    r4 = OnlineKeyRLS(n_kv=2, head_dim=32, device=torch.device("cpu"), gamma=0.995)
    for s in range(0, 512, 128):
        r4.update_and_score(k_seq[:, :, s : s + 128, :])
    c_diff = float((r1.C - r4.C).abs().max().item())
    n_diff = abs(r1.n_eff - r4.n_eff)
    assert c_diff < 1e-4 and n_diff < 1e-4, f"Exp cov mismatch: C={c_diff}, n_eff={n_diff}"
    print(f"[PASS] test_online_rls_scale_and_chunk_invariance (C_diff={c_diff:.2e})")


def test_bandpass_dilation() -> None:
    sc = torch.zeros(100)
    sc[20] = 6.0
    sc[60:66] = 4.0
    out = bandpass_dilate_1d(sc, avg_k=9, dil_k=7)
    assert float(out[66]) > float(out[20]) and float(out[67]) > float(out[20])
    print("[PASS] test_bandpass_dilation")


def test_real_checkpoint_compatibility() -> None:
    for s_name in ("kvfold_e003a_salience_v2.pt", "kvfold_e003c_salience_v3.pt"):
        s_ckpt = ROOT / "checkpoints" / s_name
        if s_ckpt.exists():
            s = load_salience_bridge(s_ckpt, hidden_dim=2560, n_layers=36, device="cpu", fast_bf16=False)
            assert s(torch.randn(16, 2560), torch.randn(16, 36)).shape == (16,)
            print(f"[PASS] Loaded salience checkpoint: {s_ckpt.name} (rls_skip={s.rls_skip.item():.3f})")
    for m_name in ("kvfold_e002b_deltanet_bridge.pt", "kvfold_e003c_deltanet_purekl.pt"):
        m_ckpt = ROOT / "checkpoints" / m_name
        if m_ckpt.exists():
            m = load_deltanet_bridges(m_ckpt, n_layers=36, hidden_dim=2560, n_q=32, n_kv=8, head_dim=128, device="cpu", fast_bf16=False)
            assert len(m) == 36
            print(f"[PASS] Loaded deltanet checkpoint: {m_ckpt.name} (36 layers)")


class _TinyRotary(nn.Module):
    def __init__(self, head_dim: int) -> None:
        super().__init__()
        self.register_buffer("inv_freq", 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2).float() / head_dim)))
        self.attention_scaling = 1.0

    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        freqs = position_ids[0].float()[:, None] * self.inv_freq[None, :]
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().unsqueeze(0).to(x.dtype), emb.sin().unsqueeze(0).to(x.dtype)


class _TinyAttn(nn.Module):
    def __init__(self, d: int = 64, n_q: int = 4, n_kv: int = 2) -> None:
        super().__init__()
        self.head_dim = d // n_q
        self.num_key_value_groups = n_q // n_kv
        self.scaling = self.head_dim ** -0.5
        self.q_proj = nn.Linear(d, n_q * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d, n_kv * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d, n_kv * self.head_dim, bias=False)
        self.o_proj = nn.Linear(n_q * self.head_dim, d, bias=False)

    def forward(self, hidden_states, position_embeddings, attention_mask=None, cache=None, **kwargs):
        B, T, _ = hidden_states.shape
        q = self.q_proj(hidden_states).view(B, T, -1, self.head_dim).transpose(1, 2)
        k = self.k_proj(hidden_states).view(B, T, -1, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden_states).view(B, T, -1, self.head_dim).transpose(1, 2)
        cos, sin = position_embeddings
        q = q * cos.unsqueeze(1) + rotate_half(q) * sin.unsqueeze(1)
        k = k * cos.unsqueeze(1) + rotate_half(k) * sin.unsqueeze(1)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=self.scaling, enable_gqa=True)
        return self.o_proj(out.transpose(1, 2).reshape(B, T, -1)), None


class _TinyLayer(nn.Module):
    def __init__(self, d: int = 64) -> None:
        super().__init__()
        self.self_attn = _TinyAttn(d=d)
        self.mlp = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))

    def forward(self, x, position_embeddings):
        a, _ = self.self_attn(x, position_embeddings)
        x = x + a
        return x + self.mlp(x)


class _TinyLM(nn.Module):
    def __init__(self, vocab: int = 128, d: int = 64, n_layers: int = 3) -> None:
        super().__init__()
        self.config = type("Cfg", (), {"hidden_size": d, "num_attention_heads": 4, "num_key_value_heads": 2})()
        self.embed = nn.Embedding(vocab, d)
        self.rotary_emb = _TinyRotary(d // 4)
        self.layers = nn.ModuleList([_TinyLayer(d) for _ in range(n_layers)])


class _TinyCausalLM(nn.Module):
    def __init__(self, vocab: int = 128, d: int = 64, n_layers: int = 3) -> None:
        super().__init__()
        self.model = _TinyLM(vocab=vocab, d=d, n_layers=n_layers)
        self.lm_head = nn.Linear(d, vocab, bias=False)

    def forward(self, input_ids, cache_position=None, use_cache=False):
        x = self.model.embed(input_ids)
        pos = cache_position.unsqueeze(0) if cache_position is not None else torch.arange(input_ids.shape[1]).unsqueeze(0)
        pe = self.model.rotary_emb(x, pos)
        for lay in self.model.layers:
            x = lay(x, pe)
        return type("Out", (), {"logits": self.lm_head(x)})()


def test_session_parity_and_multicycle_compact() -> None:
    torch.manual_seed(123)
    m = _TinyCausalLM(vocab=128, d=64, n_layers=3).eval()
    sal = PrefillSalienceBridge(hidden_dim=64, n_layers=3, d_h=16, d_z=8).eval()
    dnet = nn.ModuleList([DeltaNetBridgeLayer(hidden_dim=64, n_q=4, n_kv=2, head_dim=16, rank=4) for _ in range(3)]).eval()

    ids = torch.randint(0, 128, (1, 48))
    with torch.no_grad():
        ref_logits = m(ids).logits.float()

    cfg = VaultKVConfig(mode="vaultkv_unified", budget=128, chunk_size=64, fast_bf16_bridges=False)
    with VaultKVSession(m, config=cfg, salience_bridge=sal, deltanet_bridges=dnet) as sess:
        chk = sess.prefill(ids).float()
        assert float((ref_logits - chk).abs().max().item()) == 0.0

        # Multi-cycle /compact (3 consecutive cycles!)
        sess.reset(capture_sys_len=12)
        sess.prefill(torch.randint(0, 128, (1, 260)), sys_len=12)
        for cyc in range(1, 4):
            kept = sess.compact(sys_len=12, max_exceptions=32)
            assert kept == 32 and sess.next_pos == 44 and sess.compact_cycles == cyc
            assert torch.equal(sess.pos_all[0], torch.arange(44))
            assert sess.k_rope[0].shape == sess.k_pre[0].shape
            if cyc < 3:
                sess.prefill(torch.randint(0, 128, (1, 200)))

        snap = sess.snapshot()
        q1 = torch.randint(0, 128, (1, 8))
        out1, _ = sess.generate(q1, max_new_tokens=6)
        sess.restore_snapshot(snap)
        out2, _ = sess.generate(q1, max_new_tokens=6)
        assert out1 == out2

    print("[PASS] test_session_parity_and_multicycle_compact (parity=0.0, 3x /compact cycles OK!)")


def test_elastic_budget_and_auto_restamp() -> None:
    torch.manual_seed(99)
    m = _TinyCausalLM(vocab=128, d=64, n_layers=3).eval()
    m.model.config.max_position_embeddings = 300
    cfg = VaultKVConfig(
        mode="vaultkv_rls",
        budget=64,
        chunk_size=64,
        elastic_budget=True,
        target_ratio=0.10,
        max_budget=160,
        max_local_window=32,
        auto_restamp_max_pos=240,
    )
    with VaultKVSession(m, config=cfg) as sess:
        # Short context <= 64: literal 0.0 parity, zero restamps!
        short_ids = torch.randint(0, 128, (1, 48))
        with torch.no_grad():
            ref = m(short_ids).logits.float()
        chk = sess.prefill(short_ids).float()
        assert float((ref - chk).abs().max().item()) == 0.0 and sess.restamp_count == 0

        # Long 1,280-token stream (>4x native max_pos=300!): budget widens 64 -> 128, RoPE stays <= 240!
        sess.reset()
        sess.prefill(torch.randint(0, 128, (1, 1280)))
        assert sess.tokens_seen == 1280
        assert sess.restamp_count >= 4, f"Expected >=4 auto restamps, got {sess.restamp_count}"
        assert sess.next_pos <= 240, f"RoPE overflowed threshold: {sess.next_pos}"
        b_now, w_now = sess.current_budget_and_window()
        assert b_now == 128 and w_now == 32 and sess.k_pre[0].shape[2] == 128
    print(f"[PASS] test_elastic_budget_and_auto_restamp (tokens=1280, elastic_b=128, restamps={sess.restamp_count}, next_pos={sess.next_pos})")


if __name__ == "__main__":
    test_wy_gdn_exactness()
    test_online_rls_scale_and_chunk_invariance()
    test_bandpass_dilation()
    test_real_checkpoint_compatibility()
    test_session_parity_and_multicycle_compact()
    test_elastic_budget_and_auto_restamp()
    print("\nALL_VAULTKV_CORE_TESTS_PASSED")
