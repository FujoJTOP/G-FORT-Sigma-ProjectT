# -*- coding: utf-8 -*-
"""
Tier-3 v2 Frontier Specialist Chart Downloader (12-Thread Resumable HTTP Range)
===============================================================================
Downloads two specialized frontier 4-bit foundation charts onto E:\ProjectT\hf_cache\charts:
  4. chart_prover_v2_7b : unsloth/DeepSeek-Prover-V2-7B-bnb-4bit       (6.91B, ~4.48 GiB)
     -> Dedicated Lean 4 formal theorem prover with subgoal decomposition!
  5. chart_r1_qwen3_8b  : unsloth/DeepSeek-R1-0528-Qwen3-8B-bnb-4bit   (8.19B, ~5.66 GiB)
     -> Frontier RL reasoning model (<think>) for unguided physics, deep ToM, and hard coding!

Combined with existing 3 live charts (VL-3B 3.75B + Whisper 0.244B + Qwen2.5-7B 7.61B):
  -> 5 Live Dynamically Paged Charts = 26.704B real pretrained parameters (49.85 GiB raw BF16 = 4.53x RTX 4080 11 GiB VRAM!)
  -> Including Tier-1 1.54B baseline = 28.244B total real pretrained parameters evaluated on one laptop!
"""

import json
import sys
import time
from pathlib import Path
if r"e:\ProjectT" not in sys.path:
    sys.path.insert(0, r"e:\ProjectT")
from tier3_live.download_charts import (
    BASE_DIR,
    list_repo_files,
    download_small_file,
    download_large_file_parallel,
)

V2_MODELS = [
    ("chart_prover_v2_7b", "unsloth/DeepSeek-Prover-V2-7B-bnb-4bit", (".bin", ".h5", ".msgpack", ".onnx")),
    ("chart_r1_qwen3_8b", "unsloth/DeepSeek-R1-0528-Qwen3-8B-bnb-4bit", (".bin", ".h5", ".msgpack", ".onnx")),
]


def main():
    BASE_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = Path(r"e:\ProjectT\tier3_live\results\charts_manifest_v2.json")
    manifest = {}
    for key, repo, ignore in V2_MODELS:
        t0 = time.perf_counter()
        local_dir = BASE_DIR / key
        local_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n>>> Syncing [{key}] {repo} -> {local_dir}", flush=True)
        files = list_repo_files(repo, ignore)
        for fn, sz in files:
            url = f"https://huggingface.co/{repo}/resolve/main/{fn}"
            dst = local_dir / fn
            if sz >= 16 * 1024 * 1024 or fn.endswith(".safetensors"):
                download_large_file_parallel(url, dst, sz, n_threads=12)
            else:
                if not (dst.exists() and (sz == 0 or dst.stat().st_size == sz)):
                    download_small_file(url, dst)
        total_b = sum(f.stat().st_size for f in local_dir.rglob("*") if f.is_file())
        dt = time.perf_counter() - t0
        manifest[key] = {
            "repo_id": repo,
            "local_dir": str(local_dir),
            "size_GiB": round(total_b / (1024 ** 3), 4),
            "sync_s": round(dt, 1),
        }
        print(f"<<< READY [{key}]: {total_b/(1024**3):.3f} GiB ({dt:.1f}s)", flush=True)

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("\n=== TIER-3 V2 SPECIALIST CHARTS DOWNLOADED & VERIFIED ===", flush=True)
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
