"""
Export the 8 BI-pruned Qwen2.5-1.5B FFN layers ([12..17, 24, 25], 330.3M params = 630 MB BF16)
into 1.58-bit Ternary (5-trits/byte) L2 Micro-Experts (~63.1 MB total — fits completely inside
AMD Ryzen 9 7945HX's 64 MB L3 Cache!) and persist to L3 Channel B (D: NVMe knowledge shard).
"""
from __future__ import annotations
import json
import time
from pathlib import Path
from typing import Dict, Any

import numpy as np
from safetensors.torch import load_file as safetensors_load_file

from lart.config import LARTCoreConfig, L3_KNOWLEDGE_SHARD_D, LOCAL_QWEN15B_PATH, RESULTS_DIR, ensure_dirs
from lart.l2_ternary_experts import L2TernaryCoProcessor


def export_pruned_layers_to_l2_1p58bit() -> Dict[str, Any]:
    ensure_dirs()
    cfg = LARTCoreConfig()
    pruned_ids = list(cfg.pruned_layer_indices)
    t0 = time.perf_counter()

    print(f"[L2 Export] Loading local Qwen2.5-1.5B safetensors on CPU for pruned layers {pruned_ids}...")
    sd = safetensors_load_file(str(LOCAL_QWEN15B_PATH / "model.safetensors"), device="cpu")
    coproc = L2TernaryCoProcessor(hidden_dim=1536, num_threads=16)

    total_params = 0
    total_bf16_bytes = 0
    total_packed_bytes = 0
    save_arrays: Dict[str, np.ndarray] = {}
    meta_gammas: Dict[str, Dict[str, float]] = {}

    for idx in pruned_ids:
        wg = sd[f"model.layers.{idx}.mlp.gate_proj.weight"]
        wu = sd[f"model.layers.{idx}.mlp.up_proj.weight"]
        wd = sd[f"model.layers.{idx}.mlp.down_proj.weight"]
        exp = coproc.register_swiglu_from_tensors(f"qwen_pruned_L{idx}", wg, wu, wd)
        total_params += exp.num_params
        total_bf16_bytes += exp.num_params * 2
        total_packed_bytes += exp.packed_bytes
        save_arrays[f"L{idx}_gate"] = exp.w_gate
        save_arrays[f"L{idx}_up"] = exp.w_up
        save_arrays[f"L{idx}_down"] = exp.w_down
        meta_gammas[f"L{idx}"] = {
            "gamma_gate": exp.gamma_gate,
            "gamma_up": exp.gamma_up,
            "gamma_down": exp.gamma_down,
        }

    # Benchmark live inference of a real pruned Qwen layer expert sitting inside 64 MB L3!
    rng = np.random.default_rng(7)
    x_probe = rng.standard_normal((1536,)).astype(np.float32)
    sample_exp = coproc.swiglu_experts[f"qwen_pruned_L{pruned_ids[0]}"]
    for _ in range(5):
        _ = sample_exp.forward(x_probe, num_threads=16)
    tb = time.perf_counter()
    for _ in range(20):
        _ = sample_exp.forward(x_probe, num_threads=16)
    avg_ms = (time.perf_counter() - tb) * 1000.0 / 20.0

    # Persist packed 1.58-bit archive onto Channel B (D: NVMe knowledge shard)
    out_npz = L3_KNOWLEDGE_SHARD_D / "pruned_8layers_1p58bit.npz"
    np.savez(out_npz, **save_arrays)
    (L3_KNOWLEDGE_SHARD_D / "pruned_8layers_gammas.json").write_text(
        json.dumps(meta_gammas, indent=2), encoding="utf-8"
    )
    coproc.shutdown()

    packed_mb = total_packed_bytes / (1024 ** 2)
    bf16_mb = total_bf16_bytes / (1024 ** 2)
    res = {
        "pruned_layer_indices": pruned_ids,
        "total_pruned_ffn_params": total_params,
        "total_pruned_ffn_params_M": round(total_params / 1e6, 2),
        "bf16_size_mb": round(bf16_mb, 2),
        "packed_1p58bit_size_mb": round(packed_mb, 2),
        "compression_ratio": round(bf16_mb / max(1e-6, packed_mb), 2),
        "all_8_experts_fit_inside_64mb_l3": packed_mb < 64.0,
        "real_pruned_layer_41M_latency_ms": round(avg_ms, 3),
        "saved_shard_path": str(out_npz),
        "export_elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (RESULTS_DIR / "l2_pruned_export_report.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    export_pruned_layers_to_l2_1p58bit()
