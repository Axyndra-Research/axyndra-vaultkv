"""Axyndra VaultKV: Fast O(1)-State Bounded KV Compression, Gated-DeltaNet Memory Bridges, and Zero-Re-Prefill /compact.

Quickstart:
    from axyndra_vaultkv import VaultKVConfig, VaultKVSession

    cfg = VaultKVConfig(
        mode="vaultkv_rls",     # zero-training! Or "vaultkv_unified" with salience + deltanet checkpoints
        budget=1024,            # constant KV token cap (e.g. 2.56% of 40K context, 0.8% of 128K!)
        chunk_size=2048,        # cuDNN GQA Split-KV + cached RoPE -> faster than full_kv at 32K+!
    )
    with VaultKVSession(model, tokenizer, cfg) as sess:
        sess.prefill(long_prompt_ids, sys_len=len(system_ids))
        kept = sess.compact(sys_len=len(system_ids), max_exceptions=512)
        _, reply = sess.generate(followup_question_ids, max_new_tokens=64)
"""
from __future__ import annotations

from .bridges import (
    DeltaNetBridgeLayer,
    PrefillSalienceBridge,
    RMSNorm1D,
    load_deltanet_bridges,
    load_salience_bridge,
)
from .math_ops import (
    OnlineKeyRLS,
    apply_rope_positions,
    bandpass_dilate_1d,
    fold_gdn_blocks,
    phi_l2,
    rotate_half,
    wy_gdn_step,
)
from .session import VaultKVConfig, VaultKVSession

__all__ = [
    "VaultKVConfig",
    "VaultKVSession",
    "PrefillSalienceBridge",
    "DeltaNetBridgeLayer",
    "RMSNorm1D",
    "load_salience_bridge",
    "load_deltanet_bridges",
    "OnlineKeyRLS",
    "wy_gdn_step",
    "fold_gdn_blocks",
    "bandpass_dilate_1d",
    "apply_rope_positions",
    "rotate_half",
    "phi_l2",
]
