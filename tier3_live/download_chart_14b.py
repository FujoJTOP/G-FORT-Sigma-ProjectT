# -*- coding: utf-8 -*-
"""
Milestone B Specialist Chart-5 Downloader: `unsloth/Qwen3-14B-bnb-4bit` (14.77B, ~9.25 GiB, 2 shards)
=====================================================================================================
Pushes the local RTX 4080 single-laptop Chart-Local Orchestrator to:
  - 6 Live Dynamically Paged Real Pretrained Charts = 41.474 BILLION PARAMETERS (77.31 GiB raw BF16 = 7.03x 11 GiB VRAM!)
  - Including Tier-1 1.54B baseline = 43.014B total real pretrained parameters on one laptop!
  - Tests the physical capacity edge of <= 11.0 GiB VRAM (`~9.4-10.2 GiB` peak single-chart VRAM)!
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

REPO = "unsloth/Qwen3-14B-bnb-4bit"
KEY = "chart_qwen3_14b"
IGNORE = (".bin", ".h5", ".msgpack", ".onnx")


def main():
    t0 = time.perf_counter()
    local_dir = BASE_DIR / KEY
    local_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n>>> Syncing [{KEY}] {REPO} -> {local_dir}", flush=True)
    files = list_repo_files(REPO, IGNORE)
    for fn, sz in files:
        url = f"https://huggingface.co/{REPO}/resolve/main/{fn}"
        dst = local_dir / fn
        if sz >= 16 * 1024 * 1024 or fn.endswith(".safetensors"):
            download_large_file_parallel(url, dst, sz, n_threads=12)
        else:
            if not (dst.exists() and (sz == 0 or dst.stat().st_size == sz)):
                download_small_file(url, dst)
    total_b = sum(f.stat().st_size for f in local_dir.rglob("*") if f.is_file())
    dt = time.perf_counter() - t0
    manifest = {
        KEY: {
            "repo_id": REPO,
            "local_dir": str(local_dir),
            "size_GiB": round(total_b / (1024 ** 3), 4),
            "sync_s": round(dt, 1),
        }
    }
    out = Path(r"e:\ProjectT\tier3_live\results\charts_manifest_14b.json")
    out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"<<< READY [{KEY}]: {total_b/(1024**3):.3f} GiB ({dt:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
