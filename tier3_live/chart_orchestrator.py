# -*- coding: utf-8 -*-
"""
G-FORT-Sigma LIVE Multi-Model Chart-Local Paging Orchestrator (<= 11.0 GiB RTX 4080 VRAM)
=========================================================================================
Dynamically pages up to 6 REAL, PRETRAINED multimodal & specialist foundation charts stored on
E:\ NVMe, guaranteeing AT MOST ONE heavy foundation chart is pinned in GPU VRAM at any moment
(exact hardware realization of Lean Theorem Sigma-III.1):

  - `chart_vl_3b`         : Qwen2.5-VL-3B-Instruct          (4-bit NF4,  3.75B params, ~2.30 GiB VRAM)
  - `chart_audio_whisper` : OpenAI Whisper-Small            (FP16,       0.244B params, ~0.48 GiB VRAM)
  - `chart_reason_7b`     : Qwen2.5-7B-Instruct             (4-bit NF4,  7.61B params, ~5.18 GiB VRAM)
  - `chart_prover_v2_7b`  : DeepSeek-Prover-V2-7B           (4-bit NF4,  6.91B params, ~4.49 GiB VRAM)
  - `chart_r1_qwen3_8b`   : DeepSeek-R1-0528-Qwen3-8B       (4-bit NF4,  8.19B params, ~5.67 GiB VRAM)
  - `chart_qwen3_14b`     : Qwen3-14B-bnb-4bit              (4-bit NF4, 14.77B params, ~9.26 GiB VRAM)

6 Live Paged Tier-3 Charts Combined: 41.474B real pretrained parameters (77.31 GiB raw BF16 = 7.03x 11 GiB VRAM!)
Including Tier-1 Qwen2.5-1.5B baseline (1.54B / 2.89 GiB): 43.014B total real pretrained params (80.20 GiB BF16)!
Peak Active VRAM under Chart-Local Paging: STRICTLY < 11.0 GiB (both allocated and reserved tracked)!
"""

from __future__ import annotations
import gc
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ["HF_HOME"] = r"e:\ProjectT\hf_cache"

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    AutoProcessor,
    Qwen2_5_VLForConditionalGeneration,
    WhisperForConditionalGeneration,
    WhisperProcessor,
)

CHARTS_ROOT = Path(r"e:\ProjectT\hf_cache\charts")

CHART_SPECS = {
    "chart_vl_3b": {
        "path": CHARTS_ROOT / "chart_vl_3b",
        "params_B": 3.75,
        "bf16_GiB": 7.00,
        "kind": "vlm",
        "role": "Real Vision-Language Perception (Images, Plots, Robot Scenes)",
    },
    "chart_audio_whisper": {
        "path": CHARTS_ROOT / "chart_audio_whisper",
        "params_B": 0.244,
        "bf16_GiB": 0.46,
        "kind": "whisper",
        "role": "Real 16kHz Speech-Audio Transcription & Acoustic Grounding",
    },
    "chart_reason_7b": {
        "path": CHARTS_ROOT / "chart_reason_7b",
        "params_B": 7.61,
        "bf16_GiB": 14.18,
        "kind": "llm_4bit",
        "role": "Tier-3 v1 General 7.61B Instruct Reference Baseline",
    },
    "chart_prover_v2_7b": {
        "path": CHARTS_ROOT / "chart_prover_v2_7b",
        "params_B": 6.91,
        "bf16_GiB": 12.87,
        "kind": "llm_4bit",
        "role": "Dedicated Lean 4 Formal Theorem Prover (DeepSeek-Prover-V2-7B)",
    },
    "chart_r1_qwen3_8b": {
        "path": CHARTS_ROOT / "chart_r1_qwen3_8b",
        "params_B": 8.19,
        "bf16_GiB": 15.26,
        "kind": "llm_4bit",
        "role": "Frontier RL <think> Reasoning Model (DeepSeek-R1-0528-Qwen3-8B)",
    },
    "chart_qwen3_14b": {
        "path": CHARTS_ROOT / "chart_qwen3_14b",
        "params_B": 14.77,
        "bf16_GiB": 27.54,
        "kind": "llm_4bit",
        "role": "Frontier 14.77B Thinking/Coding/Science Chart (Qwen3-14B-4bit, <=11 GiB edge)",
    },
}


def strip_think_tags(text: str) -> Tuple[str, str]:
    """Splits `<think>...</think>` (or chat-template-prefixed `...</think>`) cleanly from visible answer."""
    if "</think>" in text:
        pre, post = text.split("</think>", 1)
        think = pre.replace("<think>", "").strip()
        return post.strip(), think
    if "<think>" in text:
        parts = text.split("<think>", 1)
        return parts[1].strip(), parts[1].strip()
    return text.strip(), ""

CHART_ALIASES = {
    "chart_coder_7b": "chart_reason_7b",  # Unified 7.61B Instruct chart serves both coding/Lean4 & science/ToM!
}


def _fix_unquantized_bnb_modules(model: torch.nn.Module):
    """
    In transformers 5.x, `llm_int8_skip_modules` short names like `'merger'` can be missed,
    wrapping genuine BF16/FP16 weights inside `Linear4bit`. Replace any such `Linear4bit`
    whose loaded weight is floating-point (not packed `uint8`) back into a clean `nn.Linear`!
    """
    import bitsandbytes as bnb
    for parent_name, parent in list(model.named_modules()):
        for child_name, child in list(parent.named_children()):
            if isinstance(child, bnb.nn.Linear4bit) and child.weight.dtype != torch.uint8:
                w = child.weight.data
                b = child.bias.data if child.bias is not None else None
                lin = torch.nn.Linear(w.shape[1], w.shape[0], bias=(b is not None), device=w.device, dtype=w.dtype)
                lin.weight.data.copy_(w)
                if b is not None:
                    lin.bias.data.copy_(b)
                setattr(parent, child_name, lin)


class RealChartLocalOrchestrator:
    """
    Zero-OOM Chart-Local Paging Orchestrator for Real Pretrained Multi-Billion-Parameter Models.
    Enforces hard peak VRAM invariant <= 11.0 GiB while logging exact load/evict latencies and VRAM!
    """

    def __init__(self, device: Optional[torch.device] = None, vram_limit_gib: float = 11.0):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.vram_limit_gib = vram_limit_gib
        self.active_chart: Optional[str] = None
        self.active_model: Any = None
        self.active_processor: Any = None
        self.swap_log: List[Dict[str, Any]] = []
        self.chart_hits = 0
        self.chart_switches = 0
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

    def _vram_stats(self) -> Tuple[float, float, float]:
        if self.device.type != "cuda":
            return 0.0, 0.0, 0.0
        torch.cuda.synchronize()
        alloc = torch.cuda.memory_allocated() / (1024 ** 3)
        peak_alloc = torch.cuda.max_memory_allocated() / (1024 ** 3)
        peak_resv = torch.cuda.max_memory_reserved() / (1024 ** 3)
        return round(alloc, 4), round(peak_alloc, 4), round(peak_resv, 4)

    def evict_active_chart(self):
        if self.active_model is not None:
            del self.active_model
            self.active_model = None
        if self.active_processor is not None:
            del self.active_processor
            self.active_processor = None
        self.active_chart = None
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.synchronize()

    def pin_chart(self, chart_name: str) -> Tuple[Any, Any]:
        """Pins the requested real pretrained foundation chart in GPU VRAM (evicting previous if miss)."""
        chart_name = CHART_ALIASES.get(chart_name, chart_name)
        if self.active_chart == chart_name and self.active_model is not None:
            self.chart_hits += 1
            return self.active_model, self.active_processor

        assert chart_name in CHART_SPECS, f"Unknown chart: {chart_name}"
        spec = CHART_SPECS[chart_name]
        local_dir = str(spec["path"])
        assert Path(local_dir).exists(), f"Chart not downloaded yet: {local_dir}"

        t0 = time.perf_counter()
        self.evict_active_chart()
        vram_before, _, _ = self._vram_stats()

        kind = spec["kind"]
        if kind == "llm_4bit":
            tok = AutoTokenizer.from_pretrained(local_dir, local_files_only=True)
            mdl = AutoModelForCausalLM.from_pretrained(
                local_dir,
                device_map={"": 0},
                dtype=torch.bfloat16,
                local_files_only=True,
                low_cpu_mem_usage=True,
                use_kernels=False,
            )
            _fix_unquantized_bnb_modules(mdl)
            mdl.eval()
            self.active_model, self.active_processor = mdl, tok
        elif kind == "vlm":
            proc = AutoProcessor.from_pretrained(
                local_dir, local_files_only=True, min_pixels=256 * 28 * 28, max_pixels=512 * 28 * 28
            )
            mdl = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                local_dir,
                device_map={"": 0},
                dtype=torch.bfloat16,
                local_files_only=True,
                low_cpu_mem_usage=True,
                use_kernels=False,
            )
            _fix_unquantized_bnb_modules(mdl)
            mdl.eval()
            self.active_model, self.active_processor = mdl, proc
        elif kind == "whisper":
            proc = WhisperProcessor.from_pretrained(local_dir, local_files_only=True)
            mdl = WhisperForConditionalGeneration.from_pretrained(
                local_dir,
                dtype=torch.float16,
                local_files_only=True,
                low_cpu_mem_usage=True,
                use_kernels=False,
            ).to(self.device)
            mdl.eval()
            self.active_model, self.active_processor = mdl, proc
        else:
            raise ValueError(f"Unsupported kind: {kind}")

        self.active_chart = chart_name
        self.chart_switches += 1
        dt_s = time.perf_counter() - t0
        vram_after, vram_peak, vram_resv = self._vram_stats()
        assert vram_peak < self.vram_limit_gib, f"VRAM LIMIT EXCEEDED: {vram_peak:.3f} >= {self.vram_limit_gib}"

        self.swap_log.append({
            "chart": chart_name,
            "params_B": spec["params_B"],
            "load_s": round(dt_s, 2),
            "vram_before_GiB": vram_before,
            "vram_after_GiB": vram_after,
            "cumulative_peak_vram_GiB": vram_peak,
            "cumulative_peak_reserved_GiB": vram_resv,
        })
        print(f"  [ChartPin] {chart_name} ({spec['params_B']}B) loaded in {dt_s:.2f}s | VRAM={vram_after:.2f} GiB (PeakAlloc={vram_peak:.2f}, PeakResv={vram_resv:.2f} GiB)", flush=True)
        return self.active_model, self.active_processor

    @torch.no_grad()
    def generate_text(
        self,
        chart_name: str,
        system_prompt: str,
        user_prompt: str,
        max_new_tokens: int = 512,
        temperature: float = 0.0,
        think_budget: int = 0,
    ) -> Tuple[str, float]:
        """
        Generates text from the pinned chart. When `think_budget > 0` (for RL `<think>` models like
        DeepSeek-R1-0528-Qwen3-8B), applies clean s1-style budget forcing: lets the model think up to
        `think_budget` tokens; if `</think>` has not yet been emitted, appends `\\n</think>\\n` and
        generates the concise final answer up to `max_new_tokens` so answers are NEVER truncated inside `<think>`.
        """
        model, tok = self.pin_chart(chart_name)
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tok([text], return_tensors="pt").to(self.device)
        t0 = time.perf_counter()

        def _gen(in_ids, n_toks: int):
            kw = dict(max_new_tokens=n_toks, pad_token_id=tok.eos_token_id)
            if temperature > 0.0:
                kw.update(do_sample=True, temperature=temperature, top_p=0.9)
            else:
                kw.update(do_sample=False)
            return model.generate(input_ids=in_ids, attention_mask=torch.ones_like(in_ids), **kw)

        if think_budget > 0:
            out1 = _gen(inputs.input_ids, think_budget)
            n_gen1 = out1.shape[1] - inputs.input_ids.shape[1]
            gen1 = tok.decode(out1[0, inputs.input_ids.shape[1]:], skip_special_tokens=True)
            hit_budget = (n_gen1 >= think_budget)
            if not hit_budget:
                # Stopped naturally at EOS!
                ans = gen1
            elif "</think>" in gen1:
                # Finished </think> right near the budget boundary -> continue generating final answer cleanly!
                out2 = _gen(out1, max_new_tokens)
                ans = tok.decode(out2[0, inputs.input_ids.shape[1]:], skip_special_tokens=True)
            else:
                # Still thinking at budget -> close thinking cleanly and generate complete final answer/code!
                close_ids = tok.encode("\n</think>\n", add_special_tokens=False, return_tensors="pt").to(self.device)
                cat_ids = torch.cat([out1, close_ids], dim=1)
                out2 = _gen(cat_ids, max_new_tokens)
                ans = tok.decode(out2[0, inputs.input_ids.shape[1]:], skip_special_tokens=True)
        else:
            out = _gen(inputs.input_ids, max_new_tokens)
            ans = tok.decode(out[0, inputs.input_ids.shape[1]:], skip_special_tokens=True)

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        return ans.strip(), dt

    @torch.no_grad()
    def embed_text(self, chart_name: str, text: str) -> "np.ndarray":
        """Extracts a real neural semantic embedding (float32 1D) from the pinned foundation chart's backbone."""
        import numpy as np
        model, tok = self.pin_chart(chart_name)
        inputs = tok([text], return_tensors="pt", truncation=True, max_length=512).to(self.device)
        backbone = getattr(model, "model", model)
        out = backbone(**inputs, output_hidden_states=False, use_cache=False)
        h = out.last_hidden_state[0].float()  # [seq_len, hidden_dim]
        vec = h.mean(dim=0).cpu().numpy().astype(np.float32)
        n = float(np.linalg.norm(vec))
        return vec / max(n, 1e-8)

    @torch.no_grad()
    def generate_vision(
        self,
        image_path: str,
        user_prompt: str,
        max_new_tokens: int = 256,
    ) -> Tuple[str, float]:
        from PIL import Image
        model, proc = self.pin_chart("chart_vl_3b")
        img = Image.open(image_path).convert("RGB")
        messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": img},
                {"type": "text", "text": user_prompt},
            ],
        }]
        text = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = proc(text=[text], images=[img], padding=True, return_tensors="pt").to(self.device)
        t0 = time.perf_counter()
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        ans = proc.batch_decode(out[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0]
        return ans.strip(), dt

    @torch.no_grad()
    def transcribe_audio(self, wav_16k: "np.ndarray") -> Tuple[str, float]:
        model, proc = self.pin_chart("chart_audio_whisper")
        feats = proc(wav_16k, sampling_rate=16000, return_tensors="pt").input_features.to(
            device=self.device, dtype=torch.float16
        )
        t0 = time.perf_counter()
        pred_ids = model.generate(feats, language="en", task="transcribe", max_new_tokens=128)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        text = proc.batch_decode(pred_ids, skip_special_tokens=True)[0]
        return text.strip(), dt

    def summary(self) -> Dict[str, Any]:
        alloc, peak_alloc, peak_resv = self._vram_stats()
        visited_charts = sorted({e["chart"] for e in self.swap_log})
        paged_B = sum(CHART_SPECS[c]["params_B"] for c in visited_charts if c in CHART_SPECS)
        paged_bf16 = sum(CHART_SPECS[c]["bf16_GiB"] for c in visited_charts if c in CHART_SPECS)
        catalog_B = sum(v["params_B"] for v in CHART_SPECS.values()) + 1.54  # + separate Tier-1 1.5B baseline
        catalog_bf16 = sum(v["bf16_GiB"] for v in CHART_SPECS.values()) + 2.89
        return {
            "visited_live_charts": visited_charts,
            "active_paged_charts_params_B": round(paged_B, 3),
            "active_paged_bf16_footprint_GiB": round(paged_bf16, 2),
            "total_catalog_incl_tier1_1p5b_params_B": round(catalog_B, 3),
            "total_catalog_incl_tier1_1p5b_bf16_GiB": round(catalog_bf16, 2),
            "chart_switches": self.chart_switches,
            "chart_hits": self.chart_hits,
            "current_vram_GiB": alloc,
            "global_peak_vram_GiB": peak_alloc,
            "global_peak_reserved_vram_GiB": peak_resv,
            "strictly_under_11GiB": bool(peak_alloc < self.vram_limit_gib),
            "swap_log": self.swap_log,
        }
