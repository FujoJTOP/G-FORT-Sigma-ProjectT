#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
G-FORT-Sigma Chart 7 Adapter: Qwen/Qwen4-35B-A3B (~57B total: 35B MoE [3.8B active] + 20.5B PLE/Engram + Native Vision)
========================================================================================================================
Integrates `unsloth/Qwen4-35B-A3B-GGUF` (UD-IQ4_XS + mmproj-F16.gguf) via official `ggml-org/llama.cpp`
(`llama-server.exe`) into G-FORT-Sigma's strict `<= 11.0 GiB` RTX 4080 single-chart paging discipline:

  - Offloads the entire 20.5B Per-Layer N-gram Embedding (PLE / Engram) table to DDR5 / NVMe mmap
    via `-ot "per_layer_token_embd=CPU"` (0.00 GiB VRAM!).
  - Offloads layers 13..39 routed MoE experts (`blk\.(1[3-9]|[23][0-9])\.ffn_.*_exps\.=CPU`) to 32 GiB DDR5
    (Ryzen 9 7945HX AVX-512), pinning layers 0..12 MoE experts + Attention + Gated DeltaNet + Shared Experts +
    KV Cache (+ optional mmproj vision encoder) strictly inside RTX 4080 VRAM (`<= 11.0 GiB`, enforced live via `nvidia-smi`!).
  - Clean deterministic `start()` / `stop()` lifecycle guarantees 0.00 GiB cross-chart VRAM collision
    when paging between PyTorch charts (`chart_qwen3_14b`, etc.) and Chart 7 (`chart_qwen4_35b_a3b`).
"""

from __future__ import annotations
import base64
import gc
import json
import os
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

ROOT = Path(r"e:\ProjectT")
DEFAULT_LLAMA_DIR = ROOT / "tools" / "llama_cpp"
DEFAULT_MODEL_GGUF = ROOT / "hf_cache" / "qwen4_35b_a3b" / "UD-IQ4_XS" / "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
DEFAULT_MMPROJ_GGUF = ROOT / "hf_cache" / "qwen4_35b_a3b" / "mmproj-F16.gguf"


def query_nvidia_smi_vram_gib() -> float:
    """Queries live physical GPU VRAM used (GiB) across ALL processes via nvidia-smi."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        mib = float(out.splitlines()[0].strip())
        return round(mib / 1024.0, 4)
    except Exception:
        return -1.0


def find_llama_server_exe(tools_dir: Path = DEFAULT_LLAMA_DIR) -> Path:
    cands = list(tools_dir.rglob("llama-server.exe"))
    if not cands:
        raise FileNotFoundError(f"llama-server.exe not found under {tools_dir}")
    return cands[0]


class Qwen4Chart7Server:
    """
    Managed lifecycle wrapper for `chart_qwen4_35b_a3b` via `llama-server.exe` OpenAI HTTP API.
    Strictly enforces hardware `nvidia-smi` VRAM < `vram_limit_gib` (default 11.0 GiB).
    """

    CHART_NAME = "chart_qwen4_35b_a3b"
    PARAMS_B = 57.0          # ~35B MoE + 20.5B PLE/Engram + ~1.5B Vision/MTP
    ACTIVE_PARAMS_B = 3.8
    BF16_GIB = 112.81        # Exact sum of BF16 GGUF shards (36.11 + 35.74 + 40.96 GB)

    def __init__(
        self,
        model_path: Path = DEFAULT_MODEL_GGUF,
        mmproj_path: Optional[Path] = DEFAULT_MMPROJ_GGUF,
        port: int = 18084,
        ctx_size: int = 8192,
        n_threads: int = 14,
        vram_limit_gib: float = 11.0,
        enable_vision: bool = True,
        extra_tensor_overrides: Optional[List[str]] = None,
        n_gpu_layers: int = 99,
    ):
        self.model_path = Path(model_path)
        self.mmproj_path = Path(mmproj_path) if (mmproj_path and enable_vision) else None
        self.port = port
        self.ctx_size = ctx_size
        self.n_threads = n_threads
        self.vram_limit_gib = vram_limit_gib
        self.enable_vision = enable_vision
        self.n_gpu_layers = n_gpu_layers
        self.extra_tensor_overrides = extra_tensor_overrides or [
            "per_layer_token_embd=CPU",
            r"blk\.(1[3-9]|[23][0-9])\.ffn_.*_exps\.=CPU",
        ]
        self.proc: Optional[subprocess.Popen] = None
        self.log_path: Optional[Path] = None
        self.peak_nvidia_smi_vram_gib: float = 0.0
        self.load_seconds: float = 0.0
        self.calls: int = 0
        self.total_completion_tokens: int = 0
        self.total_gen_seconds: float = 0.0

    def _record_vram(self) -> float:
        used = query_nvidia_smi_vram_gib()
        if used > self.peak_nvidia_smi_vram_gib:
            self.peak_nvidia_smi_vram_gib = used
        assert used < self.vram_limit_gib, (
            f"HARD VRAM CAP VIOLATED by Chart 7 ({self.CHART_NAME}): "
            f"{used:.4f} GiB >= {self.vram_limit_gib:.2f} GiB!"
        )
        return used

    def start(self, timeout_s: float = 240.0) -> Dict[str, Any]:
        if self.proc is not None and self.proc.poll() is None:
            return {"status": "already_running", "vram_gib": self._record_vram()}

        # Ensure PyTorch CUDA cache is completely flushed before launching llama-server
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()

        server_exe = find_llama_server_exe()
        assert self.model_path.exists(), f"Missing Qwen4 GGUF: {self.model_path}"

        cmd = [
            str(server_exe),
            "-m", str(self.model_path),
            "--host", "127.0.0.1",
            "--port", str(self.port),
            "-c", str(self.ctx_size),
            "-ngl", str(self.n_gpu_layers),
            "-t", str(self.n_threads),
            "-tb", str(self.n_threads),
            "-fa", "on",
            "-np", "1",
        ]
        if self.extra_tensor_overrides:
            cmd.extend(["-ot", ",".join(self.extra_tensor_overrides)])
        if self.mmproj_path is not None and self.mmproj_path.exists():
            cmd.extend(["--mmproj", str(self.mmproj_path), "--image-min-tokens", "1024"])

        log_dir = ROOT / "tier3_live" / "results"
        log_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = log_dir / f"llama_server_qwen4_{self.port}.log"
        log_f = open(self.log_path, "w", encoding="utf-8", errors="replace")

        t0 = time.perf_counter()
        vram_before = query_nvidia_smi_vram_gib()
        print(f"  [Chart7-Start] Launching Qwen4-35B-A3B (~57B total / 3.8B active, vision={self.mmproj_path is not None})...", flush=True)
        self.proc = subprocess.Popen(
            cmd,
            stdout=log_f,
            stderr=subprocess.STDOUT,
            cwd=str(server_exe.parent),
        )

        # Wait for /health == 200 (strictly direct localhost, bypassing any system HTTP_PROXY!)
        local_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        health_url = f"http://127.0.0.1:{self.port}/health"
        ready = False
        while time.perf_counter() - t0 < timeout_s:
            if self.proc.poll() is not None:
                log_f.close()
                tail = self.log_path.read_text(encoding="utf-8", errors="replace")[-1500:]
                raise RuntimeError(f"llama-server exited prematurely (rc={self.proc.returncode}):\n{tail}")
            try:
                with local_opener.open(health_url, timeout=2.0) as r:
                    if r.status == 200:
                        body = json.loads(r.read().decode("utf-8", errors="replace"))
                        if body.get("status") == "ok":
                            ready = True
                            break
            except Exception:
                pass
            time.sleep(0.5)

        if not ready:
            self.stop()
            raise TimeoutError(f"llama-server did not become ready within {timeout_s}s")

        self.load_seconds = round(time.perf_counter() - t0, 2)
        vram_after = self._record_vram()
        print(
            f"  [Chart7-Ready] {self.CHART_NAME} loaded in {self.load_seconds:.2f}s | "
            f"nvidia-smi VRAM: {vram_before:.2f} -> {vram_after:.2f} GiB (Peak={self.peak_nvidia_smi_vram_gib:.2f} GiB < {self.vram_limit_gib:.1f} GiB)",
            flush=True,
        )
        return {
            "chart": self.CHART_NAME,
            "load_s": self.load_seconds,
            "vram_before_GiB": vram_before,
            "vram_after_GiB": vram_after,
            "peak_nvidia_smi_vram_GiB": self.peak_nvidia_smi_vram_gib,
            "strictly_under_11GiB": bool(self.peak_nvidia_smi_vram_gib < self.vram_limit_gib),
        }

    def stop(self):
        if self.proc is not None:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=10)
            except Exception:
                try:
                    self.proc.kill()
                    self.proc.wait(timeout=5)
                except Exception:
                    pass
            self.proc = None
            time.sleep(1.0)
            vram_post = query_nvidia_smi_vram_gib()
            print(f"  [Chart7-Evict] {self.CHART_NAME} stopped | nvidia-smi VRAM={vram_post:.2f} GiB", flush=True)

    def _post_chat(self, payload: Dict[str, Any], timeout_s: float = 300.0) -> Tuple[str, str, float, Dict[str, Any]]:
        assert self.proc is not None and self.proc.poll() is None, "Qwen4 server is not running!"
        local_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        url = f"http://127.0.0.1:{self.port}/v1/chat/completions"
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
        t0 = time.perf_counter()
        with local_opener.open(req, timeout=timeout_s) as resp:
            raw = json.loads(resp.read().decode("utf-8", errors="replace"))
        dt = time.perf_counter() - t0
        self._record_vram()

        msg = raw["choices"][0]["message"]
        content = (msg.get("content") or "").strip()
        reasoning = (msg.get("reasoning_content") or "").strip()
        # Handle inline <think>...</think> fallback if server didn't split reasoning_content
        if "</think>" in content and not reasoning:
            pre, post = content.split("</think>", 1)
            reasoning = pre.replace("<think>", "").strip()
            content = post.strip()

        usage = raw.get("usage", {})
        comp_toks = int(usage.get("completion_tokens", 0))
        self.calls += 1
        self.total_completion_tokens += comp_toks
        self.total_gen_seconds += dt
        return content, reasoning, dt, usage

    def generate_text(
        self,
        system_prompt: str,
        user_prompt: str,
        max_new_tokens: int = 1024,
        temperature: float = 0.0,
        enable_thinking: bool = False,
        reasoning_budget: Optional[int] = None,
    ) -> Tuple[str, float]:
        payload: Dict[str, Any] = {
            "model": self.CHART_NAME,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "max_tokens": max_new_tokens,
            "temperature": temperature,
            "chat_template_kwargs": {"enable_thinking": bool(enable_thinking)},
        }
        if temperature > 0.0:
            payload["top_p"] = 0.9
        if reasoning_budget is not None:
            payload["reasoning_budget"] = int(reasoning_budget)
        content, reasoning, dt, _ = self._post_chat(payload)
        # If thinking consumed max_tokens and left content empty, return reasoning cleanly
        out = content if content else reasoning
        return out, dt

    def generate_vision(
        self,
        image_path: str,
        user_prompt: str,
        system_prompt: str = "You are a precise robotics visual safety inspector.",
        max_new_tokens: int = 256,
        enable_thinking: bool = False,
    ) -> Tuple[str, float]:
        b64 = base64.b64encode(Path(image_path).read_bytes()).decode("ascii")
        payload: Dict[str, Any] = {
            "model": self.CHART_NAME,
            "messages": [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                        {"type": "text", "text": user_prompt},
                    ],
                },
            ],
            "max_tokens": max_new_tokens,
            "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": bool(enable_thinking)},
        }
        content, reasoning, dt, _ = self._post_chat(payload)
        return (content if content else reasoning), dt

    def summary(self) -> Dict[str, Any]:
        tps = (self.total_completion_tokens / self.total_gen_seconds) if self.total_gen_seconds > 1e-6 else 0.0
        return {
            "chart": self.CHART_NAME,
            "total_params_B": self.PARAMS_B,
            "active_params_B": self.ACTIVE_PARAMS_B,
            "bf16_GiB": self.BF16_GIB,
            "tensor_overrides": self.extra_tensor_overrides,
            "vision_enabled": self.mmproj_path is not None,
            "load_s": self.load_seconds,
            "calls": self.calls,
            "total_completion_tokens": self.total_completion_tokens,
            "mean_decode_tok_s": round(tps, 2),
            "peak_nvidia_smi_vram_GiB": self.peak_nvidia_smi_vram_gib,
            "strictly_under_11GiB": bool(0.0 < self.peak_nvidia_smi_vram_gib < self.vram_limit_gib),
        }


if __name__ == "__main__":
    srv = Qwen4Chart7Server(enable_vision=True)
    try:
        info = srv.start()
        print("START INFO:", json.dumps(info, indent=2))
        ans, dt = srv.generate_text(
            "You are a concise mathematician.",
            "Prove in 2 sentences why 2*a*b <= a^2 + b^2 for all integers a, b.",
            max_new_tokens=160,
            enable_thinking=False,
        )
        print(f"TEXT ({dt:.2f}s):", ans)
        print("SUMMARY:", json.dumps(srv.summary(), indent=2))
    finally:
        srv.stop()
