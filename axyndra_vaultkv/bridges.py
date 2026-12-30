"""Compact Frozen-Base Bridge Modules for Axyndra VaultKV.

100% weight-key compatible with saved checkpoints (`kvfold_e002a/e002b/e003a/e003c_*.pt`):
  - `PrefillSalienceBridge` (`S_theta`, ~0.55M params = 1.05 MB BF16)
  - `DeltaNetBridgeLayer` (`M_theta`, ~8.21M params across 36 layers = 15.65 MB BF16)

Supports fast BF16 Tensor-Core inference projections (`fast_bf16=True` when in eval mode on CUDA)
while preserving FP32 numerical stability inside the WY `solve_triangular` core and state matrix `M`.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from .math_ops import fold_gdn_blocks


class RMSNorm1D(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        var = x.float().pow(2).mean(dim=-1, keepdim=True)
        return (x.float() * torch.rsqrt(var + self.eps)).to(x.dtype) * self.weight.to(x.dtype)


class PrefillSalienceBridge(nn.Module):
    """Lightweight prefill-only token salience predictor `S_theta(h_last, z_rls)`."""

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
        nn.init.normal_(self.head.weight, std=0.01)
        nn.init.zeros_(self.head.bias)
        self.rls_skip = nn.Parameter(torch.tensor(1.0))

    def forward(self, h_last: torch.Tensor, z_rls: torch.Tensor) -> torch.Tensor:
        dt = self.proj_h.weight.dtype
        uh = self.proj_h(self.h_norm(h_last.to(dt)))
        uz = self.proj_z(z_rls.to(dt))
        u = F.silu(torch.cat([uh, uz], dim=-1))
        u_c = self.conv(u.transpose(0, 1).unsqueeze(0)).squeeze(0).transpose(0, 1)
        u = self.norm2(u + F.silu(u_c))
        s_learned = self.head(F.silu(self.fc2(u))).squeeze(-1).float()
        return s_learned + self.rls_skip.float() * z_rls.float().mean(dim=-1)


class DeltaNetBridgeLayer(nn.Module):
    """Per-layer Frozen-Base Gated-DeltaNet Fast-Weight Memory Bridge `M_theta`."""

    def __init__(
        self,
        hidden_dim: int = 2560,
        n_q: int = 32,
        n_kv: int = 8,
        head_dim: int = 128,
        rank: int = 16,
        gdn_block: int = 256,
    ) -> None:
        super().__init__()
        self.n_q = n_q
        self.n_kv = n_kv
        self.n_groups = n_q // n_kv
        self.head_dim = head_dim
        self.gdn_block = gdn_block

        self.k_down = nn.Parameter(torch.randn(n_kv, head_dim, rank) * (1.0 / math.sqrt(head_dim)))
        self.k_up = nn.Parameter(torch.zeros(n_kv, rank, head_dim))
        self.q_down = nn.Parameter(torch.randn(n_kv, head_dim, rank) * (1.0 / math.sqrt(head_dim)))
        self.q_up = nn.Parameter(torch.zeros(n_kv, rank, head_dim))
        self.v_down = nn.Parameter(torch.randn(n_kv, head_dim, rank) * (1.0 / math.sqrt(head_dim)))
        self.v_up = nn.Parameter(torch.zeros(n_kv, rank, head_dim))

        self.h_norm = RMSNorm1D(hidden_dim)
        self.w_gamma = nn.Linear(hidden_dim, n_kv)
        self.w_beta = nn.Linear(hidden_dim, n_kv)
        nn.init.zeros_(self.w_gamma.weight)
        nn.init.constant_(self.w_gamma.bias, 5.0)
        nn.init.zeros_(self.w_beta.weight)
        nn.init.constant_(self.w_beta.bias, -1.0)

        self.mem_rms = nn.Parameter(torch.ones(n_q, head_dim))
        self.w_gate = nn.Linear(hidden_dim, n_q)
        self.w_mscale = nn.Parameter(torch.zeros(n_q))
        nn.init.zeros_(self.w_gate.weight)
        nn.init.constant_(self.w_gate.bias, -4.5)

    def map_k(self, k_pre: torch.Tensor) -> torch.Tensor:
        dt = self.k_down.dtype
        kp = k_pre.to(dt)
        r = F.silu(torch.bmm(kp, self.k_down))
        dk = torch.bmm(r, self.k_up)
        return F.normalize((kp + dk).float(), p=2, dim=-1, eps=1e-6)

    def map_v(self, v_cur: torch.Tensor) -> torch.Tensor:
        dt = self.v_down.dtype
        vc = v_cur.to(dt)
        r = F.silu(torch.bmm(vc, self.v_down))
        return (vc + torch.bmm(r, self.v_up)).float()

    def map_q(self, q_pre: torch.Tensor) -> torch.Tensor:
        dt = self.q_down.dtype
        T = q_pre.shape[1]
        qg = q_pre.to(dt).reshape(self.n_kv, self.n_groups * T, self.head_dim)
        r = F.silu(torch.bmm(qg, self.q_down))
        dq = torch.bmm(r, self.q_up)
        return F.normalize((qg + dq).float(), p=2, dim=-1, eps=1e-6).reshape(self.n_kv, self.n_groups, T, self.head_dim)

    def write_gates(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        dt = self.w_gamma.weight.dtype
        hn = self.h_norm(h.to(dt))
        lg = F.logsigmoid(self.w_gamma(hn).float()).clamp(min=-2.0, max=-1e-4).transpose(0, 1)
        bt = torch.sigmoid(self.w_beta(hn).float()).clamp(min=1e-3, max=0.999).transpose(0, 1)
        return lg, bt

    def fold_evicted(self, M: torch.Tensor, k_ev: torch.Tensor, v_ev: torch.Tensor, h_ev: torch.Tensor) -> torch.Tensor:
        kf = self.map_k(k_ev)
        vf = self.map_v(v_ev)
        lg, bt = self.write_gates(h_ev)
        return fold_gdn_blocks(M, kf, vf, lg, bt, block_size=self.gdn_block)

    def mix_readout(self, M: torch.Tensor, q_pre: torch.Tensor, h_q: torch.Tensor, o_kept: torch.Tensor) -> torch.Tensor:
        qf = self.map_q(q_pre)  # [Hkv, G, T, D] float32
        T = q_pre.shape[1]
        # Fast batched bmm for readout: [Hkv, G*T, D] @ [Hkv, D, D] -> [Hq, T, D]
        qf_flat = qf.reshape(self.n_kv, self.n_groups * T, self.head_dim)
        mem_raw = torch.bmm(qf_flat, M.transpose(-1, -2)).reshape(self.n_q, T, self.head_dim)

        ok_f = o_kept.float()
        m_rms = mem_raw.pow(2).mean(dim=-1, keepdim=True).add(1e-6).rsqrt()
        k_rms = ok_f.pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
        mem_out = (mem_raw * m_rms) * (k_rms * self.mem_rms.float()[:, None, :])

        m_strength = torch.log1p(mem_raw.norm(dim=-1).clamp(min=0.0))
        dt = self.w_gate.weight.dtype
        hn = self.h_norm(h_q.to(dt))
        g_logits = self.w_gate(hn).float().transpose(0, 1) + self.w_mscale.float()[:, None] * m_strength
        g = torch.sigmoid(g_logits).unsqueeze(-1)
        return ((1.0 - g) * ok_f + g * mem_out).to(o_kept.dtype)


def load_salience_bridge(
    ckpt_path: Union[str, Path],
    hidden_dim: int,
    n_layers: int,
    device: Union[str, torch.device],
    fast_bf16: bool = True,
) -> PrefillSalienceBridge:
    bridge = PrefillSalienceBridge(hidden_dim=hidden_dim, n_layers=n_layers).to(device)
    payload = torch.load(str(ckpt_path), map_location=device, weights_only=True)
    state_dict = payload["state_dict"] if isinstance(payload, dict) and "state_dict" in payload else payload
    bridge.load_state_dict(state_dict)
    if fast_bf16 and torch.device(device).type == "cuda":
        bridge = bridge.to(dtype=torch.bfloat16)
    bridge.eval()
    for p in bridge.parameters():
        p.requires_grad_(False)
    return bridge


def load_deltanet_bridges(
    ckpt_path: Union[str, Path],
    n_layers: int,
    hidden_dim: int,
    n_q: int,
    n_kv: int,
    head_dim: int,
    device: Union[str, torch.device],
    rank: int = 16,
    gdn_block: int = 256,
    fast_bf16: bool = True,
) -> nn.ModuleList:
    bridges = nn.ModuleList([
        DeltaNetBridgeLayer(
            hidden_dim=hidden_dim,
            n_q=n_q,
            n_kv=n_kv,
            head_dim=head_dim,
            rank=rank,
            gdn_block=gdn_block,
        )
        for _ in range(n_layers)
    ]).to(device)
    payload = torch.load(str(ckpt_path), map_location=device, weights_only=True)
    state_dict = payload["state_dict"] if isinstance(payload, dict) and "state_dict" in payload else payload
    bridges.load_state_dict(state_dict)
    if fast_bf16 and torch.device(device).type == "cuda":
        bridges = bridges.to(dtype=torch.bfloat16)
    bridges.eval()
    for p in bridges.parameters():
        p.requires_grad_(False)
    return bridges
