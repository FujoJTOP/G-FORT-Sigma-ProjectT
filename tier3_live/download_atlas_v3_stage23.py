#!/usr/bin/env python3
"""
G-FORT-Sigma v3 (2026) Stage 2 & Stage 3 Accelerated Downloader
24-Stream Dual-Mirror (huggingface.co + hf-mirror.com) with Zero-Loss Resume & SHA-256 Verification!
Downloads:
  - Stage 2A: unsloth/gemma-4-26B-A4B-it-GGUF (UD-IQ4_XS + mmproj-F16)          [14.79 GB]
  - Stage 2B: mradermacher/Goedel-Prover-V2-8B-GGUF (Q4_K_M)                     [ 5.03 GB]
  - Stage 3A: unsloth/gemma-4-E4B-it-GGUF (Q4_K_M + mmproj-F16)                  [ 5.97 GB]
  - Stage 3B: unsloth/Qwen3.5-9B-GGUF (Q4_K_M + mmproj-F16)                      [ 6.60 GB]
  - Stage 3C: microsoft/bitnet-b1.58-2B-4T-gguf (ggml-model-i2_s.gguf)           [ 1.19 GB]
"""
import argparse
import concurrent.futures
import hashlib
import json
import os
import ssl
import threading
import time
import urllib.request
from pathlib import Path
from typing import List, Tuple

ROOT = Path(r"e:\ProjectT")
CACHE_ROOT = ROOT / "hf_cache" / "atlas_v3_2026"
CACHE_ROOT.mkdir(parents=True, exist_ok=True)

CHUNK_SIZE = 8 * 1024 * 1024  # 8 MiB
N_WORKERS = 24

STAGE2_SPECS: List[Tuple[str, str, str]] = [
    ("gemma4_26b_a4b", "unsloth/gemma-4-26B-A4B-it-GGUF", "mmproj-F16.gguf"),
    ("gemma4_26b_a4b", "unsloth/gemma-4-26B-A4B-it-GGUF", "gemma-4-26B-A4B-it-UD-IQ4_XS.gguf"),
    ("goedel_prover_v2_8b", "mradermacher/Goedel-Prover-V2-8B-GGUF", "Goedel-Prover-V2-8B.Q4_K_M.gguf"),
]

STAGE3_SPECS: List[Tuple[str, str, str]] = [
    ("gemma4_e4b_omni", "unsloth/gemma-4-E4B-it-GGUF", "mmproj-F16.gguf"),
    ("gemma4_e4b_omni", "unsloth/gemma-4-E4B-it-GGUF", "gemma-4-E4B-it-Q4_K_M.gguf"),
    ("qwen35_9b", "unsloth/Qwen3.5-9B-GGUF", "mmproj-F16.gguf"),
    ("qwen35_9b", "unsloth/Qwen3.5-9B-GGUF", "Qwen3.5-9B-Q4_K_M.gguf"),
    ("bitnet_158_2b", "microsoft/bitnet-b1.58-2B-4T-gguf", "ggml-model-i2_s.gguf"),
]


def _make_ssl_ctx():
    return ssl.create_default_context(cafile=os.environ.get("SSL_CERT_FILE"))


def _get_hf_lfs_sha256(repo_id: str, rel_file: str, ctx) -> str:
    try:
        req = urllib.request.Request(
            f"https://huggingface.co/api/models/{repo_id}?blobs=true",
            headers={"User-Agent": "ProjectT-V3/1.0"},
        )
        with urllib.request.urlopen(req, context=ctx, timeout=20) as r:
            info = json.loads(r.read().decode("utf-8"))
        for s in info.get("siblings", []):
            if s.get("rfilename") == rel_file:
                return str((s.get("lfs") or {}).get("sha256") or "").lower()
    except Exception:
        pass
    return ""


def download_repo_file(local_subdir: str, repo_id: str, rel_file: str):
    dst = CACHE_ROOT / local_subdir / rel_file
    dst.parent.mkdir(parents=True, exist_ok=True)
    mirrors = [
        f"https://huggingface.co/{repo_id}/resolve/main",
        f"https://hf-mirror.com/{repo_id}/resolve/main",
    ]
    ctx = _make_ssl_ctx()
    req = urllib.request.Request(f"{mirrors[0]}/{rel_file}", method="HEAD", headers={"User-Agent": "ProjectT-V3/1.0"})
    with urllib.request.urlopen(req, context=ctx, timeout=30) as r:
        total = int(r.headers["Content-Length"])
    expected_etag = _get_hf_lfs_sha256(repo_id, rel_file, ctx)

    if dst.exists() and dst.stat().st_size == total:
        print(f"[SKIP] {local_subdir}/{dst.name} already complete ({total/1e9:.3f} GB)", flush=True)
        return

    n_chunks = (total + CHUNK_SIZE - 1) // CHUNK_SIZE
    part = dst.with_suffix(dst.suffix + ".part")
    state_file = dst.with_suffix(dst.suffix + ".chunks.json")

    done_chunks = set()
    if state_file.exists():
        try:
            st = json.loads(state_file.read_text(encoding="utf-8"))
            if st.get("total") == total and st.get("chunk_size") == CHUNK_SIZE:
                done_chunks = set(st.get("done", []))
        except Exception:
            done_chunks = set()

    if not part.exists():
        with open(part, "wb") as f:
            f.seek(total - 1)
            f.write(b"\0")
    elif part.stat().st_size < total:
        with open(part, "r+b") as f:
            f.seek(total - 1)
            f.write(b"\0")

    pending = [i for i in range(n_chunks) if i not in done_chunks]
    print(f"[START] {local_subdir}/{dst.name} ({total/1e9:.3f} GB | {len(done_chunks)}/{n_chunks} done | {N_WORKERS} streams)", flush=True)

    write_lock = threading.Lock()
    stats_lock = threading.Lock()
    session_bytes = [0]
    completed_bytes = [sum(min(CHUNK_SIZE, total - i * CHUNK_SIZE) for i in done_chunks)]
    t0 = time.time()
    last_log = [t0]
    last_save = [t0]
    fh = open(part, "r+b")

    def _fetch(cidx: int):
        start = cidx * CHUNK_SIZE
        end = min(total - 1, start + CHUNK_SIZE - 1)
        expected_len = end - start + 1
        local_ctx = _make_ssl_ctx()
        last_err = None
        for attempt in range(10):
            url = f"{mirrors[(cidx + attempt) % len(mirrors)]}/{rel_file}"
            try:
                req_c = urllib.request.Request(
                    url, headers={"User-Agent": "ProjectT-V3/1.0", "Range": f"bytes={start}-{end}"}
                )
                with urllib.request.urlopen(req_c, context=local_ctx, timeout=45) as resp:
                    buf = bytearray()
                    while len(buf) < expected_len:
                        piece = resp.read(min(1024 * 1024, expected_len - len(buf)))
                        if not piece:
                            break
                        buf.extend(piece)
                if len(buf) != expected_len:
                    raise IOError(f"Short read {len(buf)} != {expected_len}")
                with write_lock:
                    fh.seek(start)
                    fh.write(buf)
                with stats_lock:
                    done_chunks.add(cidx)
                    session_bytes[0] += expected_len
                    completed_bytes[0] += expected_len
                    now = time.time()
                    if now - last_save[0] >= 10.0:
                        state_file.write_text(
                            json.dumps({"total": total, "chunk_size": CHUNK_SIZE, "done": sorted(done_chunks)}),
                            encoding="utf-8",
                        )
                        last_save[0] = now
                    if now - last_log[0] >= 12.0:
                        mbps = session_bytes[0] / 1e6 / max(now - t0, 1e-3)
                        pct = 100.0 * completed_bytes[0] / total
                        eta_m = ((total - completed_bytes[0]) / 1e6 / max(mbps, 0.1)) / 60.0
                        print(f"    {dst.name}: {completed_bytes[0]/1e9:.2f}/{total/1e9:.2f} GB ({pct:.1f}%) @ {mbps:.1f} MB/s | ETA {eta_m:.1f} min", flush=True)
                        last_log[0] = now
                return True
            except Exception as e:
                last_err = e
                time.sleep(min(4.0, 0.5 * (attempt + 1)))
        raise RuntimeError(f"Chunk {cidx} failed: {last_err}")

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=N_WORKERS) as ex:
            futs = [ex.submit(_fetch, ci) for ci in pending]
            for fut in concurrent.futures.as_completed(futs):
                fut.result()
    finally:
        fh.flush()
        fh.close()
        state_file.write_text(
            json.dumps({"total": total, "chunk_size": CHUNK_SIZE, "done": sorted(done_chunks)}),
            encoding="utf-8",
        )

    assert len(done_chunks) == n_chunks
    if len(expected_etag) == 64:
        h = hashlib.sha256()
        with open(part, "rb") as vf:
            while True:
                b = vf.read(16 * 1024 * 1024)
                if not b:
                    break
                h.update(b)
        got = h.hexdigest().lower()
        assert got == expected_etag, f"SHA-256 mismatch on {dst.name}: {got} != {expected_etag}"
        print(f"[SHA-256 OK] {local_subdir}/{dst.name} ({got[:16]}...)", flush=True)

    part.replace(dst)
    state_file.unlink(missing_ok=True)
    dt = time.time() - t0
    print(f"[COMPLETE] {local_subdir}/{dst.name} ({total/1e9:.3f} GB) in {dt/60.0:.1f} min", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["2", "3", "all"], default="all")
    args = ap.parse_args()
    specs = []
    if args.stage in ("2", "all"):
        specs.extend(STAGE2_SPECS)
    if args.stage in ("3", "all"):
        specs.extend(STAGE3_SPECS)
    for sub, repo, fn in specs:
        download_repo_file(sub, repo, fn)
    print("\n=== ATLAS V3 STAGE DOWNLOAD COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
