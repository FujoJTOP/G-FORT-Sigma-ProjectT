# -*- coding: utf-8 -*-
"""
Rock-Solid 8-Thread Resumable `urllib` Range Downloader for Real Pretrained Charts
==================================================================================
Bypasses huggingface_hub XetHub CDN proxy hangs completely by using Python `urllib`
(which honors Windows system proxy natively) with 8-thread HTTP Range chunking,
automatic retry, exact Content-Length verification, and disk-resumable `.part` files!

Downloads to E:\ProjectT\hf_cache\charts:
  1. chart_audio_whisper : openai/whisper-small                       (~0.90 GiB)
  2. chart_vl_3b         : unsloth/Qwen2.5-VL-3B-Instruct-bnb-4bit    (~2.29 GiB)
  3. chart_reason_7b     : unsloth/Qwen2.5-7B-Instruct-bnb-4bit       (~5.17 GiB)
Total download: ~8.36 GiB -> Combined with local Qwen2.5-1.5B = 13.14B real pretrained params!
"""

import json
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List, Tuple

MODELS = [
    ("chart_audio_whisper", "openai/whisper-small", (".bin", ".h5", ".msgpack", ".ot", ".onnx", ".tflite")),
    ("chart_vl_3b", "unsloth/Qwen2.5-VL-3B-Instruct-bnb-4bit", (".bin", ".h5", ".msgpack", ".onnx")),
    ("chart_reason_7b", "unsloth/Qwen2.5-7B-Instruct-bnb-4bit", (".bin", ".h5", ".msgpack", ".onnx")),
]

BASE_DIR = Path(r"e:\ProjectT\hf_cache\charts")
CHUNK_SIZE = 4 * 1024 * 1024  # 4 MiB per Range chunk
HEADERS = {"User-Agent": "Mozilla/5.0"}


def list_repo_files(repo_id: str, ignore_exts: Tuple[str, ...]) -> List[Tuple[str, int]]:
    api_url = f"https://huggingface.co/api/models/{repo_id}?blobs=true"
    req = urllib.request.Request(api_url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=20) as r:
        data = json.loads(r.read().decode("utf-8"))
    files = []
    for sib in data.get("siblings", []):
        fn = sib.get("rfilename", "")
        if not fn or fn.startswith(".") or "/" in fn:
            # Keep root-level files (safetensors, json, txt, jinja)
            if not fn.endswith((".safetensors", ".json", ".txt", ".jinja", ".model")):
                continue
        if any(fn.endswith(ext) for ext in ignore_exts):
            continue
        if fn.lower().startswith("readme") or fn.endswith((".md", ".gitattributes")):
            continue
        sz = int(sib.get("size") or 0)
        files.append((fn, sz))
    return files


def download_small_file(url: str, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(5):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=30) as r:
                data = r.read()
            dst.write_bytes(data)
            return
        except Exception as e:
            if attempt == 4:
                raise
            time.sleep(2 * (attempt + 1))


def download_large_file_parallel(url: str, dst: Path, expected_size: int, n_threads: int = 8):
    """Downloads a large file with 8 parallel Range requests into a pre-allocated file with exact verification."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size == expected_size:
        print(f"    [SKIP-VERIFIED] {dst.name} ({expected_size / (1024**3):.3f} GiB)", flush=True)
        return

    # Resolve real total size via a 1-byte Range probe if API size was 0
    if expected_size <= 0:
        req = urllib.request.Request(url, headers={**HEADERS, "Range": "bytes=0-0"})
        with urllib.request.urlopen(req, timeout=20) as r:
            cr = r.headers.get("Content-Range", "")
            expected_size = int(cr.split("/")[-1])

    part = dst.with_suffix(dst.suffix + ".part")
    done_meta = dst.with_suffix(dst.suffix + ".chunks.json")
    n_chunks = (expected_size + CHUNK_SIZE - 1) // CHUNK_SIZE

    completed = set()
    if part.exists() and part.stat().st_size == expected_size and done_meta.exists():
        try:
            completed = set(json.loads(done_meta.read_text(encoding="utf-8")))
        except Exception:
            completed = set()
    else:
        # Pre-allocate exact sparse/sized file on NVMe
        with open(part, "wb") as f:
            f.seek(expected_size - 1)
            f.write(b"\x00")
        completed = set()

    pending = [i for i in range(n_chunks) if i not in completed]
    print(f"    [DL] {dst.name}: {expected_size / (1024**3):.3f} GiB ({len(pending)}/{n_chunks} chunks remaining, {n_threads} threads)", flush=True)

    def fetch_chunk(idx: int) -> Tuple[int, bytes]:
        s = idx * CHUNK_SIZE
        e = min(expected_size - 1, s + CHUNK_SIZE - 1)
        for attempt in range(6):
            try:
                req = urllib.request.Request(url, headers={**HEADERS, "Range": f"bytes={s}-{e}"})
                with urllib.request.urlopen(req, timeout=35) as r:
                    buf = r.read()
                if len(buf) == (e - s + 1):
                    return idx, buf
            except Exception:
                pass
            time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"Failed chunk {idx} after 6 retries for {dst.name}")

    t0 = time.perf_counter()
    bytes_this_run = 0
    last_print = t0
    with open(part, "r+b") as fh:
        with ThreadPoolExecutor(max_workers=n_threads) as ex:
            futs = {ex.submit(fetch_chunk, i): i for i in pending}
            for fut in as_completed(futs):
                idx, buf = fut.result()
                fh.seek(idx * CHUNK_SIZE)
                fh.write(buf)
                completed.add(idx)
                bytes_this_run += len(buf)
                now = time.perf_counter()
                if now - last_print >= 15.0 or len(completed) == n_chunks:
                    pct = 100.0 * len(completed) / n_chunks
                    mbps = (bytes_this_run / (1024 ** 2)) / max(now - t0, 0.1)
                    eta_s = ((n_chunks - len(completed)) * CHUNK_SIZE / (1024 ** 2)) / max(mbps, 0.05)
                    print(f"      {dst.name}: {pct:5.1f}% ({len(completed)}/{n_chunks}) | {mbps:.2f} MiB/s | ETA {eta_s/60:.1f}m", flush=True)
                    done_meta.write_text(json.dumps(sorted(completed)), encoding="utf-8")
                    last_print = now

    assert len(completed) == n_chunks
    assert part.stat().st_size == expected_size
    if dst.exists():
        dst.unlink()
    part.rename(dst)
    if done_meta.exists():
        done_meta.unlink()
    dt = time.perf_counter() - t0
    print(f"    [VERIFIED] {dst.name} complete in {dt:.1f}s ({(expected_size/(1024**2))/max(dt,0.1):.2f} MiB/s)", flush=True)


def main():
    BASE_DIR.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for key, repo, ignore in MODELS:
        t0 = time.perf_counter()
        local_dir = BASE_DIR / key
        local_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n>>> Syncing [{key}] {repo} -> {local_dir}", flush=True)
        files = list_repo_files(repo, ignore)
        for fn, sz in files:
            url = f"https://huggingface.co/{repo}/resolve/main/{fn}"
            dst = local_dir / fn
            if sz >= 16 * 1024 * 1024 or fn.endswith(".safetensors"):
                download_large_file_parallel(url, dst, sz, n_threads=8)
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

    out = Path(r"e:\ProjectT\tier3_live\results\charts_manifest.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("\n=== ALL REAL PRETRAINED FOUNDATION CHARTS DOWNLOADED & VERIFIED ===", flush=True)
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
