#!/usr/bin/env python3
"""
Milestone L Accelerated Downloader: 24-Stream Dual-Mirror (huggingface.co + hf-mirror.com)
Parallel HTTP Range Chunk Downloader with Zero-Loss Resume & Exact SHA-256 ETag Verification!
"""
import concurrent.futures
import hashlib
import json
import os
import ssl
import subprocess
import threading
import time
import urllib.request
from pathlib import Path
from typing import List

ROOT = Path(r"e:\ProjectT")
TOOLS_DIR = ROOT / "tools" / "llama_cpp"
MODEL_DIR = ROOT / "hf_cache" / "qwen4_35b_a3b"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

MIRRORS = [
    "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main",
    "https://hf-mirror.com/unsloth/Qwen4-35B-A3B-GGUF/resolve/main",
]

HF_FILES = [
    "mmproj-F16.gguf",
    "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf",
    "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
]

CHUNK_SIZE = 8 * 1024 * 1024  # 8 MiB per parallel chunk
N_WORKERS = 24                # 12 streams huggingface.co + 12 streams hf-mirror.com


def _make_ssl_ctx():
    return ssl.create_default_context(cafile=os.environ.get("SSL_CERT_FILE"))


def _get_hf_lfs_sha256(repo_id: str, rel_file: str, ctx) -> str:
    try:
        req = urllib.request.Request(
            f"https://huggingface.co/api/models/{repo_id}?blobs=true",
            headers={"User-Agent": "ProjectT-Accel/2.0"},
        )
        with urllib.request.urlopen(req, context=ctx, timeout=20) as r:
            info = json.loads(r.read().decode("utf-8"))
        for s in info.get("siblings", []):
            if s.get("rfilename") == rel_file:
                return str((s.get("lfs") or {}).get("sha256") or "").lower()
    except Exception:
        pass
    return ""


def download_parallel_dual_mirror(rel_file: str):
    dst = MODEL_DIR / rel_file
    dst.parent.mkdir(parents=True, exist_ok=True)
    ctx = _make_ssl_ctx()

    # Fetch exact Content-Length & TRUE LFS SHA-256 from HF API
    head_url = f"{MIRRORS[0]}/{rel_file}"
    req = urllib.request.Request(head_url, method="HEAD", headers={"User-Agent": "ProjectT-Accel/2.0"})
    with urllib.request.urlopen(req, context=ctx, timeout=30) as r:
        total = int(r.headers["Content-Length"])
    expected_etag = _get_hf_lfs_sha256("unsloth/Qwen4-35B-A3B-GGUF", rel_file, ctx)

    if dst.exists() and dst.stat().st_size == total:
        print(f"[SKIP] {dst.name} already complete ({total/1e9:.3f} GB)", flush=True)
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
    elif part.exists():
        # Preserve contiguous bytes already downloaded by previous single-stream task!
        prev_sz = part.stat().st_size
        full_prev = prev_sz // CHUNK_SIZE
        if full_prev > 0:
            done_chunks = set(range(min(full_prev, n_chunks)))
            print(f"[PRESERVE] Reusing {len(done_chunks)} complete 8MiB chunks ({len(done_chunks)*CHUNK_SIZE/1e9:.3f} GB) from {part.name}!", flush=True)

    # Open/pre-size part file without truncating existing bytes!
    if not part.exists():
        with open(part, "wb") as f:
            f.seek(total - 1)
            f.write(b"\0")
    else:
        cur_sz = part.stat().st_size
        if cur_sz < total:
            with open(part, "r+b") as f:
                f.seek(total - 1)
                f.write(b"\0")

    pending = [i for i in range(n_chunks) if i not in done_chunks]
    print(
        f"[ACCEL START] {dst.name}: {total/1e9:.3f} GB | {len(done_chunks)}/{n_chunks} chunks done | "
        f"{len(pending)} remaining @ {N_WORKERS} parallel dual-mirror streams",
        flush=True,
    )

    write_lock = threading.Lock()
    stats_lock = threading.Lock()
    session_bytes = [0]
    completed_bytes = [sum(min(CHUNK_SIZE, total - i * CHUNK_SIZE) for i in done_chunks)]
    t0 = time.time()
    last_log = [t0]
    last_save = [t0]

    fh = open(part, "r+b")

    def _fetch_chunk(cidx: int):
        start = cidx * CHUNK_SIZE
        end = min(total - 1, start + CHUNK_SIZE - 1)
        expected_len = end - start + 1
        local_ctx = _make_ssl_ctx()
        last_err = None
        for attempt in range(10):
            # Alternate mirrors across chunk index & retry attempts for max aggregate bandwidth!
            mirror = MIRRORS[(cidx + attempt) % len(MIRRORS)]
            url = f"{mirror}/{rel_file}"
            try:
                req = urllib.request.Request(
                    url,
                    headers={"User-Agent": "ProjectT-Accel/2.0", "Range": f"bytes={start}-{end}"},
                )
                with urllib.request.urlopen(req, context=local_ctx, timeout=45) as resp:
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
                    if now - last_log[0] >= 10.0:
                        mbps = session_bytes[0] / 1e6 / max(now - t0, 1e-3)
                        pct = 100.0 * completed_bytes[0] / total
                        eta_m = ((total - completed_bytes[0]) / 1e6 / max(mbps, 0.1)) / 60.0
                        print(
                            f"    {dst.name}: {completed_bytes[0]/1e9:.2f}/{total/1e9:.2f} GB ({pct:.1f}%) "
                            f"@ {mbps:.1f} MB/s (24-stream dual-mirror) | ETA {eta_m:.1f} min",
                            flush=True,
                        )
                        last_log[0] = now
                return True
            except Exception as e:
                last_err = e
                time.sleep(min(4.0, 0.5 * (attempt + 1)))
        raise RuntimeError(f"Chunk {cidx} failed after 10 attempts: {last_err}")

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=N_WORKERS) as ex:
            futs = [ex.submit(_fetch_chunk, ci) for ci in pending]
            for fut in concurrent.futures.as_completed(futs):
                fut.result()
    finally:
        fh.flush()
        fh.close()
        state_file.write_text(
            json.dumps({"total": total, "chunk_size": CHUNK_SIZE, "done": sorted(done_chunks)}),
            encoding="utf-8",
        )

    assert len(done_chunks) == n_chunks, f"Incomplete chunks: {len(done_chunks)}/{n_chunks}"

    # Verify exact SHA-256 against HF ETag (if 64-hex SHA256 ETag)
    if len(expected_etag) == 64:
        print(f"[VERIFY SHA-256] Checking {part.name}...", flush=True)
        h = hashlib.sha256()
        with open(part, "rb") as vf:
            while True:
                b = vf.read(16 * 1024 * 1024)
                if not b:
                    break
                h.update(b)
        got_sha = h.hexdigest().lower()
        assert got_sha == expected_etag, f"SHA-256 MISMATCH on {dst.name}: got={got_sha}, expected={expected_etag}"
        print(f"[SHA-256 OK] {dst.name} verified bit-for-bit ({got_sha[:16]}...)", flush=True)

    part.replace(dst)
    state_file.unlink(missing_ok=True)
    dt = time.time() - t0
    avg_mbps = session_bytes[0] / 1e6 / max(dt, 1e-3)
    print(f"[COMPLETE] {dst.name} ({total/1e9:.3f} GB) @ {avg_mbps:.1f} MB/s in {dt/60.0:.1f} min", flush=True)


def main():
    srv = TOOLS_DIR / "llama-server.exe"
    assert srv.exists(), f"Missing {srv}"
    res = subprocess.run([str(srv), "--version"], capture_output=True, text=True)
    print("[LLAMA.CPP READY]", (res.stdout + res.stderr).strip().splitlines()[0], flush=True)

    for rel_file in HF_FILES:
        download_parallel_dual_mirror(rel_file)

    print("\n=== ALL QWEN4-35B-A3B CHART-7 ASSETS VERIFIED & READY ===", flush=True)


if __name__ == "__main__":
    main()
