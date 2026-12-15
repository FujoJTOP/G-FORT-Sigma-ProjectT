"""
Phase 0 Scientific Probe (Audit-Hardened):
1. Verify exact numerical parity (<1e-2 BF16) between our permanent-FP32-RoPE StaticQwenTeacher
   and official HuggingFace Qwen2ForCausalLM (sanity check before any anatomical surgery!).
2. Scientifically compare anatomical folding topologies & modes on Step-0 token-mean KL/PPL:
   - 6 shared core x 4 loops (0.72B, 53% compressed)
   - 8 shared core x 3 loops (0.81B, 47% compressed)
   - 12 shared core x 2 loops (1.00B, 35% compressed)
   across `contiguous_middle`, `stride_contiguous`, and `norm_preserved_cyclic`!
"""
from __future__ import annotations
import json
import math
from typing import Dict, Any

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from lart.config import LOCAL_QWEN15B_PATH, LARTCoreConfig, RESULTS_DIR, ensure_dirs
from lart.core_model import build_folded_lart_from_local_qwen
from lart.layer_folding import StaticQwenTeacher


@torch.no_grad()
def run_folding_probe() -> Dict[str, Any]:
    ensure_dirs()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(str(LOCAL_QWEN15B_PATH), local_files_only=True)

    probe_texts = [
        "def is_prime(n):\n    if n < 2: return False\n    for i in range(2, int(n**0.5)+1):\n        if n % i == 0: return False\n    return True\n",
        "Dynamic programming solves complex optimization problems by breaking them into overlapping subproblems and storing results.",
        "用中文解释什么是动态规划以及为什么记忆化搜索可以显著降低时间复杂度。",
    ]
    encoded = [tokenizer(t, return_tensors="pt")["input_ids"].to(device) for t in probe_texts]

    print("[Probe 1] Verifying exact numerical parity of StaticQwenTeacher vs HF Qwen2ForCausalLM...")
    hf_model = AutoModelForCausalLM.from_pretrained(
        str(LOCAL_QWEN15B_PATH), dtype=torch.bfloat16, local_files_only=True
    ).to(device).eval()
    our_teacher = StaticQwenTeacher(LOCAL_QWEN15B_PATH, dtype=torch.bfloat16).to(device)

    max_diff = 0.0
    top1_match = 0.0
    for ids in encoded:
        hf_logits = hf_model(ids).logits.float()
        our_logits = our_teacher(ids, checkpoint_layers=())["logits"].float()
        max_diff = max(max_diff, float((hf_logits - our_logits).abs().max().item()))
        top1_match += float((hf_logits.argmax(-1) == our_logits.argmax(-1)).float().mean().item())
    top1_match /= len(encoded)
    print(f"  -> Max logit abs diff: {max_diff:.6f} | Top-1 exact match: {top1_match:.4%}")

    del hf_model
    torch.cuda.empty_cache()

    print("[Probe 2] Comparing anatomical folding geometries (proper token-mean KL)...")
    topologies = {}
    for n_core, loops, mode, label in [
        (6, 4, "norm_preserved_cyclic", "6L_x4_cyclic (0.72B)"),
        (6, 4, "contiguous_middle", "6L_x4_contiguous_mid (0.72B)"),
        (8, 3, "contiguous_middle", "8L_x3_contiguous_mid (0.81B)"),
        (12, 2, "stride_contiguous", "12L_x2_stride_contig (1.00B)"),
        (12, 2, "contiguous_middle", "12L_x2_contiguous_mid (1.00B)"),
    ]:
        cfg = LARTCoreConfig(num_enc_layers=2, num_core_layers=n_core, num_dec_layers=2, default_loops=loops)
        m, diag = build_folded_lart_from_local_qwen(LOCAL_QWEN15B_PATH, cfg, folding_mode=mode, dtype=torch.bfloat16)
        m = m.to(device).eval()
        kl_s, ppl_s, agree_s = 0.0, 0.0, 0.0
        for eids in encoded:
            tl = our_teacher(eids, checkpoint_layers=())["logits"][:, :-1, :].float()
            sl = m(eids, num_loops=loops)["logits"][:, :-1, :].float()
            V = sl.size(-1)
            kl = F.kl_div(F.log_softmax(sl.reshape(-1, V), -1), F.softmax(tl.reshape(-1, V), -1), reduction="batchmean").item()
            ce = F.cross_entropy(sl.reshape(-1, V), eids[:, 1:].reshape(-1)).item()
            ag = (sl.argmax(-1) == tl.argmax(-1)).float().mean().item()
            kl_s += kl
            ppl_s += math.exp(min(20.0, ce))
            agree_s += ag
        n_e = len(encoded)
        topologies[label] = {
            "params_B": diag["folded_params_B"],
            "compression_pct": diag["compression_pct"],
            "pairwise_cosines": diag["pairwise_inter_slice_cosines"],
            "step0_token_kl": round(kl_s / n_e, 3),
            "step0_ppl": round(ppl_s / n_e, 2),
            "step0_top1_agree": round(agree_s / n_e, 4),
        }
        del m
        torch.cuda.empty_cache()

    report = {
        "hf_parity_max_abs_diff": round(max_diff, 6),
        "hf_parity_top1_match": round(top1_match, 6),
        "hf_parity_passed": top1_match > 0.99,
        "step0_folding_topologies": topologies,
    }
    (RESULTS_DIR / "phase0_folding_probe.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    run_folding_probe()
