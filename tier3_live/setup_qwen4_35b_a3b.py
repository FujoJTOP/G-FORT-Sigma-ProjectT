#!/usr/bin/env python3
"""
Milestone L Setup: Download official ggml-org/llama.cpp b13346 (Win CUDA 12.4 x64)
and unsloth/Qwen4-35B-A3B-GGUF (UD-IQ4_XS split 2-shard + mmproj-F16.gguf)
into e:\ProjectT\tools\llama_cpp and e:\ProjectT\hf_cache\qwen4_35b_a3b.
"""
import os
import ssl
import subprocess
import time
import urllib.request
import zipfile
from pathlib import Path
from huggingface_hub import hf_hub_download

ROOT = Path(r"e:\ProjectT")
TOOLS_DIR = ROOT / "tools" / "llama_cpp"
MODEL_DIR = ROOT / "hf_cache" / "qwen4_35b_a3b"
TOOLS_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

LLAMA_URLS = [
    ("llama-b13346-bin-win-cuda-12.4-x64.zip",
     "https://github.com/ggml-org/llama.cpp/releases/download/b13346/llama-b13346-bin-win-cuda-12.4-x64.zip"),
    ("cudart-llama-bin-win-cuda-12.4-x64.zip",
     "https://github.com/ggml-org/llama.cpp/releases/download/b13346/cudart-llama-bin-win-cuda-12.4-x64.zip"),
]

HF_REPO = "unsloth/Qwen4-35B-A3B-GGUF"
HF_FILES = [
    "mmproj-F16.gguf",
    "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf",
    "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
]


def download_file(url: str, dst: Path):
    if dst.exists() and dst.stat().st_size > 10_000_000:
        print(f"[SKIP] {dst.name} already exists ({dst.stat().st_size/1e6:.1f} MB)", flush=True)
        return
    ctx = ssl.create_default_context(cafile=os.environ.get("SSL_CERT_FILE"))
    req = urllib.request.Request(url, headers={"User-Agent": "ProjectT-Research/1.0"})
    t0 = time.time()
    tmp = dst.with_suffix(dst.suffix + ".part")
    with urllib.request.urlopen(req, context=ctx, timeout=120) as resp, open(tmp, "wb") as f:
        total = int(resp.headers.get("Content-Length", "0"))
        done = 0
        last_log = time.time()
        while True:
            chunk = resp.read(4 * 1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            now = time.time()
            if now - last_log >= 5.0:
                mbps = done / 1e6 / max(now - t0, 1e-3)
                pct = (100.0 * done / total) if total else 0.0
                print(f"  {dst.name}: {done/1e6:.1f}/{total/1e6:.1f} MB ({pct:.1f}%) @ {mbps:.1f} MB/s", flush=True)
                last_log = now
    tmp.replace(dst)
    print(f"[OK] Downloaded {dst.name} ({dst.stat().st_size/1e6:.1f} MB) in {time.time()-t0:.1f}s", flush=True)


def main():
    print("=== STEP 1: Download & Extract llama.cpp b13346 Win CUDA 12.4 ===", flush=True)
    server_exe = TOOLS_DIR / "llama-server.exe"
    if not server_exe.exists():
        for fname, url in LLAMA_URLS:
            zpath = TOOLS_DIR / fname
            download_file(url, zpath)
            print(f"[EXTRACT] {fname} -> {TOOLS_DIR}", flush=True)
            with zipfile.ZipFile(zpath, "r") as zf:
                zf.extractall(TOOLS_DIR)
            zpath.unlink(missing_ok=True)
    else:
        print(f"[SKIP] {server_exe} already extracted.", flush=True)

    # Verify llama-server.exe
    candidates = list(TOOLS_DIR.rglob("llama-server.exe"))
    print(f"[CHECK] llama-server.exe candidates: {[str(c) for c in candidates]}", flush=True)
    if candidates:
        res = subprocess.run([str(candidates[0]), "--version"], capture_output=True, text=True)
        print("[VERSION]", (res.stdout + res.stderr).strip()[:300], flush=True)

    print("\n=== STEP 2: Download unsloth/Qwen4-35B-A3B-GGUF (UD-IQ4_XS + mmproj-F16) ===", flush=True)
    for rel_file in HF_FILES:
        t0 = time.time()
        print(f"[HF] Downloading {HF_REPO}/{rel_file} ...", flush=True)
        local_path = hf_hub_download(
            repo_id=HF_REPO,
            filename=rel_file,
            local_dir=str(MODEL_DIR),
        )
        sz = Path(local_path).stat().st_size
        print(f"[OK] {rel_file} -> {local_path} ({sz/1e9:.2f} GB) in {time.time()-t0:.1f}s", flush=True)

    print("\n=== ALL MILESTONE L ASSETS READY ===", flush=True)


if __name__ == "__main__":
    main()
