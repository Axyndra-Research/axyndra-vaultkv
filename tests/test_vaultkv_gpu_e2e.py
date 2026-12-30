"""GPU end-to-end verification of `axyndra_vaultkv.VaultKVSession` on real frozen models:
  1. `Qwen/Qwen3-4B` + `E003C` unified bridges (`S_theta v3` + `M_theta_purekl`):
       - Literal `0.0` short-context parity (`seq_len <= budget`)
       - Live cuDNN GQA Split-KV prefill + zero-re-prefill `/compact` exact recall
  2. `google/gemma-4-E2B-it` zero-training `vaultkv_rls`:
       - Literal `0.0` short-context parity across hybrid sliding + KV-shared layers (`3.00 MiB` state)
"""
from __future__ import annotations

import gc
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, Gemma4Config, Gemma4ForConditionalGeneration

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from axyndra_vaultkv import VaultKVConfig, VaultKVSession

GEMMA4_SNAP = os.environ.get("GEMMA4_MODEL_ID", "google/gemma-4-E2B-it")


def main() -> int:
    device = torch.device("cuda:0")
    print(f"GPU: {torch.cuda.get_device_name(device)}")

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B", local_files_only=True)
    m = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen3-4B", dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    ).to(device).eval()
    ids = tok.encode("The derivative of sin(x) with respect to x is cos(x). " * 20, add_special_tokens=False)[:256]
    with torch.no_grad():
        ref = m(torch.tensor([ids], device=device), use_cache=False).logits.float()

    cfg = VaultKVConfig(
        mode="vaultkv_unified",
        budget=512,
        chunk_size=1024,
        salience_ckpt=ROOT / "checkpoints" / "kvfold_e003c_salience_v3.pt",
        deltanet_ckpt=ROOT / "checkpoints" / "kvfold_e003c_deltanet_purekl.pt",
    )
    with VaultKVSession(m, tok, cfg) as sess:
        assert sess._can_cudnn_split, "Expected cuDNN Split-KV GQA active on RTX 4090!"
        chk = sess.prefill(ids).float()
        diff = float((ref - chk).abs().max().item())
        assert diff == 0.0, f"Qwen3 short-ctx parity failed: {diff}"
        sb = sess.state_bytes()
        print(
            f"[GPU PASS] Qwen3-4B VaultKVSession unified (cudnn_split=True): parity={diff} | "
            f"rls={sb['rls_bf16_bytes']/1024**2:.2f} MiB | M={sb['deltanet_M_bf16_bytes']/1024**2:.2f} MiB"
        )

        sys_txt = "<|im_start|>user\nYou are a precise assistant. Track exact project access codes.\n\n"
        body = (
            " ".join(["The regional railway timetable was updated in autumn."] * 140)
            + "\n\n[EXACT RECORD: Project DELTA access code = 7391.]\n\n"
            + " ".join(["Additional maintenance notes covered track ballast and signaling."] * 140)
        )
        sids = tok.encode(sys_txt, add_special_tokens=False)
        bids = tok.encode(body, add_special_tokens=False)
        sess.reset(capture_sys_len=len(sids))
        sess.prefill(sids + bids, sys_len=len(sids))
        kept = sess.compact(sys_len=len(sids), max_exceptions=128)
        qids = tok.encode(
            "\n\nQuestion: What is the exact 4-digit access code for Project DELTA? Reply with ONLY the 4 digits.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
            add_special_tokens=False,
        )
        _, ans = sess.generate(qids, max_new_tokens=16)
        print(f"[GPU PASS] Qwen3-4B /compact ({len(sids)+len(bids)} -> {len(sids)+kept} tok): answer={ans!r}")
        assert "7391" in ans, f"Expected 7391 in {ans!r}"

    del m
    gc.collect()
    torch.cuda.empty_cache()

    tok_g = AutoTokenizer.from_pretrained(str(GEMMA4_SNAP), local_files_only=True)
    gcfg = Gemma4Config.from_pretrained(str(GEMMA4_SNAP), local_files_only=True)
    gcfg.text_config._attn_implementation = "sdpa"
    gcfg.vision_config._attn_implementation = "sdpa"
    gcfg.audio_config._attn_implementation = "eager"
    mg = Gemma4ForConditionalGeneration.from_pretrained(
        str(GEMMA4_SNAP), config=gcfg, dtype=torch.bfloat16, local_files_only=True
    ).to(device).eval()

    gids = tok_g.encode("<bos>The derivative of sin(x) with respect to x is cos(x). " * 20, add_special_tokens=False)[:256]
    with torch.no_grad():
        ref_g = mg(torch.tensor([gids], device=device), use_cache=False).logits.float()

    with VaultKVSession(mg, tok_g, VaultKVConfig(mode="vaultkv_rls", budget=512)) as sg:
        chk_g = sg.prefill(gids).float()
        diff_g = float((ref_g - chk_g).abs().max().item())
        assert diff_g == 0.0, f"Gemma-4 short-ctx parity failed: {diff_g}"
        sbg = sg.state_bytes()
        print(
            f"[GPU PASS] Gemma-4-E2B VaultKVSession rls: parity={diff_g} | "
            f"rls={sbg['rls_bf16_bytes']/1024**2:.2f} MiB (all 15 owned layers)"
        )

    print("\nALL_VAULTKV_GPU_CHECKS_PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
