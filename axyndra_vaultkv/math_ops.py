"""Core mathematical primitives for Axyndra VaultKV.

Implements:
  - Exact differentiable chunkwise WY Gated-DeltaNet state updates (`wy_gdn_step`, `fold_gdn_blocks`)
  - O(1)-state Online Key Ridge Leverage (`OnlineKeyRLS`) with scale-invariant ridge `lambda = 2.5 / head_dim`
    and exact exponentially-weighted chunk covariance updates (invariant to `chunk_size` 512 vs 2048!)
  - Bandpass-dilation span protection (`bandpass_dilate_1d`)
  - Arbitrary-position Pre-RoPE rotation (`apply_rope_positions`) for zero-re-prefill `/compact`
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

_STRICT_LOWER_CACHE: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]] = {}
_EXP_DECAY_CACHE: dict[tuple[int, float, str], torch.Tensor] = {}


def _get_block_masks(B: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    key = (B, str(device))
    cached = _STRICT_LOWER_CACHE.get(key)
    if cached is not None:
        return cached
    idx = torch.arange(B, device=device)
    strict_lower = (idx[:, None] > idx[None, :]).unsqueeze(0)  # [1, B, B]
    eye = torch.eye(B, device=device, dtype=torch.float32).unsqueeze(0)
    _STRICT_LOWER_CACHE[key] = (strict_lower, eye)
    return strict_lower, eye


def _get_sqrt_decay_weights(B: int, gamma: float, device: torch.device) -> torch.Tensor:
    key = (B, gamma, str(device))
    cached = _EXP_DECAY_CACHE.get(key)
    if cached is not None:
        return cached
    exps = torch.arange(B - 1, -1, -1, device=device, dtype=torch.float32)
    w_sqrt = torch.pow(gamma, 0.5 * exps).view(1, B, 1)
    _EXP_DECAY_CACHE[key] = w_sqrt
    return w_sqrt


def phi_l2(x: torch.Tensor) -> torch.Tensor:
    """Unit L2-normalized key feature map in float32."""
    return F.normalize(x.float(), p=2, dim=-1, eps=1e-6)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope_positions(
    x: torch.Tensor,
    positions: torch.Tensor,
    inv_freq: torch.Tensor,
    attention_scaling: float = 1.0,
) -> torch.Tensor:
    """Applies RoPE at arbitrary non-contiguous 1D token positions `[T]` to Pre-RoPE tensor `[B, H, T, D]`."""
    freqs = positions.to(device=x.device, dtype=torch.float32)[:, None] * inv_freq.to(
        device=x.device, dtype=torch.float32
    )[None, :]
    emb = torch.cat((freqs, freqs), dim=-1)
    cos = (emb.cos() * attention_scaling).to(dtype=x.dtype).unsqueeze(0).unsqueeze(0)
    sin = (emb.sin() * attention_scaling).to(dtype=x.dtype).unsqueeze(0).unsqueeze(0)
    return (x * cos) + (rotate_half(x) * sin)


def bandpass_dilate_1d(scores: torch.Tensor, avg_k: int = 9, dil_k: int = 7) -> torch.Tensor:
    """Two-stage 1D bandpass + morphological dilation protecting multi-token spans (IDs, numbers, names)."""
    n = scores.numel()
    if n < 3:
        return scores.clone()
    x = scores.view(1, 1, n)
    if avg_k > 1 and n >= avg_k:
        x = F.avg_pool1d(x, kernel_size=avg_k, stride=1, padding=avg_k // 2)[..., :n]
    if dil_k > 1 and n >= dil_k:
        x = F.max_pool1d(x, kernel_size=dil_k, stride=1, padding=dil_k // 2)[..., :n]
    return x.view(n)


def wy_gdn_step(
    M: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    log_gamma: torch.Tensor,
    beta: torch.Tensor,
) -> torch.Tensor:
    """Exact differentiable chunkwise WY Gated-DeltaNet recurrence:
        M_{t+1} = gamma_t * M_t * (I - beta_t * k_t k_t^T) + beta_t * v_t k_t^T
    """
    _, B, _ = K.shape
    strict_lower, eye = _get_block_masks(B, K.device)
    G = log_gamma.cumsum(dim=-1)
    diff_G = G[:, :, None] - G[:, None, :]
    decay_lt = torch.where(strict_lower, torch.exp(diff_G.clamp(min=-30.0, max=0.0)), torch.zeros_like(diff_G))
    gram = torch.matmul(K, K.transpose(-1, -2))
    A = eye + (beta[:, :, None] * decay_lt) * gram

    exp_G = torch.exp(G.clamp(min=-30.0, max=0.0))
    pred0 = torch.matmul(K, M.transpose(-1, -2)) * exp_G[:, :, None]
    R = beta[:, :, None] * (V - pred0)
    U = torch.linalg.solve_triangular(A, R, upper=False, unitriangular=True)

    G_last = G[:, -1:]
    tail_dec = torch.exp((G_last - G).clamp(min=-30.0, max=0.0))
    U_w = U * tail_dec[:, :, None]
    M_new = torch.exp(G_last.clamp(min=-30.0, max=0.0))[:, :, None] * M + torch.matmul(U_w.transpose(-1, -2), K)
    return M_new


def fold_gdn_blocks(
    M: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    log_gamma: torch.Tensor,
    beta: torch.Tensor,
    block_size: int = 256,
) -> torch.Tensor:
    """Folds an arbitrary-length evicted block `[H, N, D]` into `[H, D, D]` via chunkwise WY blocks."""
    N = K.shape[1]
    for s in range(0, N, block_size):
        e = min(N, s + block_size)
        M = wy_gdn_step(M, K[:, s:e, :], V[:, s:e, :], log_gamma[:, s:e], beta[:, s:e])
    return M


class OnlineKeyRLS:
    """O(1)-state per-layer Online Key Ridge Leverage estimator with robust median/MAD normalization.

    Maintains a single exponentially decayed empirical key covariance `C` of shape `[Hkv, D, D]`
    per layer (constant memory regardless of sequence length!). Uses scale-invariant ridge
    `lambda = ridge_scale / D` (default `2.5 / D`) and exact per-token exponentially-weighted
    covariance updates so `chunk_size=2048` matches the effective horizon of `chunk_size=512`
    with 4x fewer batched linear solves.
    """

    def __init__(
        self,
        n_kv: int,
        head_dim: int,
        device: torch.device,
        gamma: float = 0.995,
        ridge_scale: float = 2.5,
    ) -> None:
        self.n_kv = n_kv
        self.head_dim = head_dim
        self.device = device
        self.gamma = gamma
        self.lam = ridge_scale / float(head_dim)
        self.eye = torch.eye(head_dim, device=device, dtype=torch.float32).unsqueeze(0)
        self.C = torch.zeros((n_kv, head_dim, head_dim), device=device, dtype=torch.float32)
        self.n_eff = 0.0

    def reset(self) -> None:
        self.C.zero_()
        self.n_eff = 0.0

    def state_bytes(self, dtype_bytes: int = 2) -> int:
        return self.n_kv * self.head_dim * self.head_dim * dtype_bytes

    def update_and_score(self, k_new: torch.Tensor) -> torch.Tensor:
        """Scores a chunk of Pre-RoPE keys `k_new: [1, Hkv, B, D]` and updates O(1) covariance `C`."""
        kf = phi_l2(k_new[0])  # [Hkv, B, D]
        B = kf.shape[1]
        if self.n_eff < 1.0:
            C_hat = torch.matmul(kf.transpose(-1, -2), kf) / max(1, B)
        else:
            C_hat = self.C / self.n_eff
        C_inv_k = torch.linalg.solve(C_hat + self.lam * self.eye, kf.transpose(-1, -2))
        lev = (kf * C_inv_k.transpose(-1, -2)).sum(dim=-1).max(dim=0).values  # [B]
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

    def clone_state(self) -> tuple[torch.Tensor, float]:
        return self.C.clone(), self.n_eff

    def load_state(self, state: tuple[torch.Tensor, float]) -> None:
        self.C.copy_(state[0])
        self.n_eff = float(state[1])
