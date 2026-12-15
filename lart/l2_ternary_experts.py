"""
L2 Heterogeneous 1.58-bit Ternary Micro-Expert Co-Processor (Ryzen 9 7945HX AVX-512 + 32GiB DDR5).

Interfaces with compiled Rust DLL (`lart_ternary.dll`) built with `-C target-cpu=native` (Zen 4 AVX-512):
- Packs 5 ternary weights {-1, 0, +1} per byte (1.60 bits/param, 10x smaller than BF16).
- Runs zero-multiply 243-entry L2-resident LUT GEMV across 16 physical cores in DDR5 / 64MB L3.
- Supports asynchronous lookahead execution overlapped with RTX 4080 GPU loops, returning
  compact KB-scale low-rank residual deltas via pinned host memory over PCIe 4.0 x16.
"""
from __future__ import annotations
import ctypes
import time
from concurrent.futures import ThreadPoolExecutor, Future
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from lart.config import NATIVE_TERNARY_DLL


def _load_dll() -> ctypes.CDLL:
    if not NATIVE_TERNARY_DLL.exists():
        raise FileNotFoundError(
            f"Native ternary DLL not found at {NATIVE_TERNARY_DLL}. "
            "Build it with: cd native_ternary && cargo build --release"
        )
    dll = ctypes.CDLL(str(NATIVE_TERNARY_DLL))

    c_f32_p = ctypes.POINTER(ctypes.c_float)
    c_u8_p = ctypes.POINTER(ctypes.c_uint8)
    c_sz = ctypes.c_size_t

    dll.ternary_quantize_pack.argtypes = [c_f32_p, c_sz, c_sz, c_u8_p]
    dll.ternary_quantize_pack.restype = ctypes.c_float

    dll.ternary_gemv_f32.argtypes = [c_u8_p, c_f32_p, c_f32_p, c_sz, c_sz, ctypes.c_float, c_sz]
    dll.ternary_gemv_f32.restype = None

    dll.ternary_swiglu_expert_f32.argtypes = [
        c_u8_p, ctypes.c_float,
        c_u8_p, ctypes.c_float,
        c_u8_p, ctypes.c_float,
        c_f32_p, c_f32_p,
        c_sz, c_sz, c_sz,
    ]
    dll.ternary_swiglu_expert_f32.restype = None

    dll.ternary_lowrank_expert_f32.argtypes = [
        c_u8_p, ctypes.c_float,
        c_u8_p, ctypes.c_float,
        c_f32_p, c_f32_p,
        c_sz, c_sz, c_sz,
    ]
    dll.ternary_lowrank_expert_f32.restype = None

    return dll


_DLL: Optional[ctypes.CDLL] = None


def get_dll() -> ctypes.CDLL:
    global _DLL
    if _DLL is None:
        _DLL = _load_dll()
    return _DLL


def pack_ternary_matrix(weight_f32: np.ndarray) -> Tuple[np.ndarray, float]:
    """Quantize [out, in] float32 array to 1.58-bit packed uint8 [out, ceil(in/5)] + gamma."""
    w = np.ascontiguousarray(weight_f32, dtype=np.float32)
    out_f, in_f = w.shape
    p_cols = (in_f + 4) // 5
    packed = np.empty((out_f, p_cols), dtype=np.uint8)
    gamma = get_dll().ternary_quantize_pack(
        w.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out_f,
        in_f,
        packed.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
    )
    return packed, float(gamma)


def ternary_gemv(packed: np.ndarray, gamma: float, x: np.ndarray, in_features: int, num_threads: int = 16) -> np.ndarray:
    x_c = np.ascontiguousarray(x, dtype=np.float32)
    out_f = packed.shape[0]
    y = np.empty((out_f,), dtype=np.float32)
    get_dll().ternary_gemv_f32(
        packed.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        x_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        y.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out_f,
        in_features,
        float(gamma),
        num_threads,
    )
    return y


@dataclass
class TernarySwiGLUExpert:
    """Full 1.58-bit SwiGLU cold expert living in L2 DDR5 / 64MB L3."""
    name: str
    domain_key: np.ndarray  # [hidden_dim] normalized routing signature
    hidden_dim: int
    inter_dim: int
    w_gate: np.ndarray
    gamma_gate: float
    w_up: np.ndarray
    gamma_up: float
    w_down: np.ndarray
    gamma_down: float

    @property
    def packed_bytes(self) -> int:
        return self.w_gate.nbytes + self.w_up.nbytes + self.w_down.nbytes

    @property
    def num_params(self) -> int:
        return 3 * self.hidden_dim * self.inter_dim

    def forward(self, x: np.ndarray, num_threads: int = 16) -> np.ndarray:
        x_c = np.ascontiguousarray(x, dtype=np.float32)
        y = np.empty((self.hidden_dim,), dtype=np.float32)
        get_dll().ternary_swiglu_expert_f32(
            self.w_gate.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            self.gamma_gate,
            self.w_up.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            self.gamma_up,
            self.w_down.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            self.gamma_down,
            x_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            y.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.hidden_dim,
            self.inter_dim,
            num_threads,
        )
        return y


@dataclass
class TernaryLowRankSkillExpert:
    """Compact Sleep-crystallized 1.58-bit low-rank micro-skill adapter living in L2 DDR5."""
    name: str
    domain_tags: List[str]
    signature: np.ndarray  # [hidden_dim] normalized routing centroid
    hidden_dim: int
    rank: int
    w_down: np.ndarray
    gamma_down: float
    w_up: np.ndarray
    gamma_up: float
    scale: float = 0.15

    @property
    def packed_bytes(self) -> int:
        return self.w_down.nbytes + self.w_up.nbytes

    def forward(self, x: np.ndarray, num_threads: int = 8) -> np.ndarray:
        x_c = np.ascontiguousarray(x, dtype=np.float32)
        y = np.empty((self.hidden_dim,), dtype=np.float32)
        get_dll().ternary_lowrank_expert_f32(
            self.w_down.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            self.gamma_down,
            self.w_up.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            self.gamma_up,
            x_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            y.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.hidden_dim,
            self.rank,
            num_threads,
        )
        return y * self.scale


class L2TernaryCoProcessor:
    """
    Asynchronous L2 DDR5/7945HX Co-Processor with Lookahead Prefetch & Pinned PCIe DMA.
    GPU submits a lightweight query vector (6 KB for d=1536 fp32) -> CPU routes & evaluates
    top-k 1.58-bit micro-experts concurrently while GPU runs recurrent loops -> returns
    a pinned low-rank Delta vector back to RTX 4080 over PCIe 4.0 x16 in microseconds!
    """
    def __init__(self, hidden_dim: int = 1536, num_threads: int = 16):
        self.hidden_dim = hidden_dim
        self.num_threads = num_threads
        self.swiglu_experts: Dict[str, TernarySwiGLUExpert] = {}
        self.skill_experts: Dict[str, TernaryLowRankSkillExpert] = {}
        self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="lart_l2_cpu")
        self._pinned_out = torch.empty((hidden_dim,), dtype=torch.float32, pin_memory=torch.cuda.is_available())

    def register_swiglu_from_tensors(
        self, name: str, w_gate: torch.Tensor, w_up: torch.Tensor, w_down: torch.Tensor, domain_key: Optional[np.ndarray] = None
    ) -> TernarySwiGLUExpert:
        pg, gg = pack_ternary_matrix(w_gate.detach().float().cpu().numpy())
        pu, gu = pack_ternary_matrix(w_up.detach().float().cpu().numpy())
        pd, gd = pack_ternary_matrix(w_down.detach().float().cpu().numpy())
        inter_dim, hidden_dim = w_gate.shape
        if domain_key is None:
            key = w_gate.detach().float().cpu().mean(dim=0).numpy()
            key = key / (np.linalg.norm(key) + 1e-8)
        else:
            key = domain_key / (np.linalg.norm(domain_key) + 1e-8)
        exp = TernarySwiGLUExpert(name, key.astype(np.float32), hidden_dim, inter_dim, pg, gg, pu, gu, pd, gd)
        self.swiglu_experts[name] = exp
        return exp

    def crystallize_lora_to_ternary_skill(
        self,
        name: str,
        domain_tags: List[str],
        lora_a: torch.Tensor,  # [rank, hidden_dim]
        lora_b: torch.Tensor,  # [hidden_dim, rank]
        centroid: np.ndarray,
        scale: float = 0.15,
    ) -> TernaryLowRankSkillExpert:
        """Sleep-phase crystallization: freeze a verified LoRA adapter into 1.58-bit L2 DDR5 skill."""
        pd, gd = pack_ternary_matrix(lora_a.detach().float().cpu().numpy())
        pu, gu = pack_ternary_matrix(lora_b.detach().float().cpu().numpy())
        rank, hidden_dim = lora_a.shape
        sig = centroid.astype(np.float32)
        sig = sig / (np.linalg.norm(sig) + 1e-8)
        skill = TernaryLowRankSkillExpert(
            name=name,
            domain_tags=domain_tags,
            signature=sig,
            hidden_dim=hidden_dim,
            rank=rank,
            w_down=pd,
            gamma_down=gd,
            w_up=pu,
            gamma_up=gu,
            scale=scale,
        )
        self.skill_experts[name] = skill
        return skill

    def _compute_top_skills(self, x_np: np.ndarray, top_k: int = 2) -> np.ndarray:
        if not self.skill_experts:
            return np.zeros((self.hidden_dim,), dtype=np.float32)
        x_norm = x_np / (np.linalg.norm(x_np) + 1e-8)
        scored = []
        for sk in self.skill_experts.values():
            sim = float(np.dot(x_norm, sk.signature))
            scored.append((sim, sk))
        scored.sort(key=lambda t: t[0], reverse=True)
        chosen = scored[:top_k]
        weights = np.array([max(0.0, s) for s, _ in chosen], dtype=np.float32)
        wsum = float(weights.sum())
        if wsum < 1e-5:
            return np.zeros((self.hidden_dim,), dtype=np.float32)
        weights /= wsum
        acc = np.zeros((self.hidden_dim,), dtype=np.float32)
        for w, (_, sk) in zip(weights, chosen):
            acc += w * sk.forward(x_np, num_threads=min(8, self.num_threads))
        return acc

    def submit_async_delta(self, gpu_hidden_vec: torch.Tensor, top_k: int = 2) -> Future:
        """Non-blocking lookahead request from RTX 4080 to Ryzen 9 7945HX L2."""
        x_np = gpu_hidden_vec.detach().float().cpu().numpy()
        return self._executor.submit(self._compute_top_skills, x_np, top_k)

    def collect_delta_to_gpu(self, fut: Future, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        arr = fut.result()
        self._pinned_out.copy_(torch.from_numpy(arr))
        return self._pinned_out.to(device=device, dtype=dtype, non_blocking=True)

    def total_packed_mb(self) -> float:
        total = sum(e.packed_bytes for e in self.swiglu_experts.values())
        total += sum(s.packed_bytes for s in self.skill_experts.values())
        return round(total / (1024 ** 2), 3)

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False)


def benchmark_l2_coprocessor(hidden_dim: int = 1536, inter_dim: int = 8960, n_iters: int = 25) -> Dict:
    """
    Real hardware verification of Gate 4:
    1. Numerical exactness of 1.58-bit 5-in-1 LUT GEMV vs FP32 dequantized reference.
    2. Full Qwen2.5-1.5B-sized SwiGLU expert (41.3M params = 8.26MB packed, fits inside 64MB L3!) latency.
    3. Low-rank skill expert latency + PCIe 4.0 x16 pinned DMA roundtrip to RTX 4080.
    4. Simulated 14 GiB DDR5 capacity projection (how many 1.58-bit params fit in L2 RAM).
    """
    rng = np.random.default_rng(42)
    # 1. Exactness check on small matrix
    w_test = rng.standard_normal((512, 1536)).astype(np.float32) * 0.05
    x_test = rng.standard_normal((1536,)).astype(np.float32)
    packed, gamma = pack_ternary_matrix(w_test)
    y_rust = ternary_gemv(packed, gamma, x_test, 1536, num_threads=16)
    # Pure NumPy ternary reference
    w_q = np.clip(np.round(w_test / gamma), -1, 1) * gamma
    y_ref = w_q @ x_test
    max_abs_err = float(np.max(np.abs(y_rust - y_ref)))

    # 2. Full Qwen-sized SwiGLU expert (3 * 1536 * 8960 = 41.29M params!)
    wg = torch.randn(inter_dim, hidden_dim) * 0.02
    wu = torch.randn(inter_dim, hidden_dim) * 0.02
    wd = torch.randn(hidden_dim, inter_dim) * 0.02

    coproc = L2TernaryCoProcessor(hidden_dim=hidden_dim, num_threads=16)
    exp = coproc.register_swiglu_from_tensors("bench_qwen_ffn_expert", wg, wu, wd)
    x_vec = rng.standard_normal((hidden_dim,)).astype(np.float32)

    # Warmup (pulls 8.26MB packed expert into 7945HX 64MB L3 cache!)
    for _ in range(5):
        _ = exp.forward(x_vec, num_threads=16)

    t0 = time.perf_counter()
    for _ in range(n_iters):
        _ = exp.forward(x_vec, num_threads=16)
    swiglu_ms = (time.perf_counter() - t0) * 1000.0 / n_iters

    # 3. Low-rank Sleep-crystallized skill expert (rank=128) + PCIe 4.0 roundtrip to RTX 4080
    la = torch.randn(128, hidden_dim) * 0.02
    lb = torch.randn(hidden_dim, 128) * 0.02
    sk = coproc.crystallize_lora_to_ternary_skill("bench_skill_r128", ["math"], la, lb, x_vec)
    for _ in range(5):
        _ = sk.forward(x_vec, num_threads=8)

    t0 = time.perf_counter()
    for _ in range(100):
        _ = sk.forward(x_vec, num_threads=8)
    skill_ms = (time.perf_counter() - t0) * 1000.0 / 100.0

    # Measure pinned PCIe 4.0 x16 DMA transfer for 128 KB low-rank Delta payload (e.g. B=20 parallel branches)
    pcie_us = 0.0
    if torch.cuda.is_available():
        host_buf = torch.randn(32768, dtype=torch.float32, pin_memory=True)  # 128 KB
        gpu_buf = torch.empty(32768, dtype=torch.float32, device="cuda")
        for _ in range(20):
            gpu_buf.copy_(host_buf, non_blocking=True)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(500):
            gpu_buf.copy_(host_buf, non_blocking=True)
        torch.cuda.synchronize()
        pcie_us = (time.perf_counter() - t0) * 1e6 / 500.0

    bf16_mb = (exp.num_params * 2) / (1024 ** 2)
    packed_mb = exp.packed_bytes / (1024 ** 2)
    compression_vs_bf16 = bf16_mb / packed_mb
    # How many params fit in 14 GiB L2 DDR5 at 1.60 bits/param?
    params_in_14gib_billions = (14.0 * (1024 ** 3) / 0.2) / 1e9

    coproc.shutdown()
    return {
        "exactness_max_abs_err": round(max_abs_err, 7),
        "exactness_passed": max_abs_err < 1e-4,
        "swiglu_expert_params": exp.num_params,
        "swiglu_bf16_mb": round(bf16_mb, 2),
        "swiglu_packed_1p58bit_mb": round(packed_mb, 2),
        "compression_ratio_vs_bf16": round(compression_vs_bf16, 2),
        "fits_in_7945hx_64mb_l3": packed_mb < 64.0,
        "swiglu_41M_latency_ms": round(swiglu_ms, 3),
        "lowrank_r128_skill_packed_kb": round(sk.packed_bytes / 1024.0, 2),
        "lowrank_r128_skill_latency_ms": round(skill_ms, 3),
        "pcie4_128kb_dma_us": round(pcie_us, 2),
        "l2_14gib_ddr5_capacity_billions_params": round(params_in_14gib_billions, 1),
    }


if __name__ == "__main__":
    import json
    res = benchmark_l2_coprocessor()
    print(json.dumps(res, indent=2))
