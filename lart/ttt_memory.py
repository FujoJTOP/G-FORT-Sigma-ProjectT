"""
In-Layer Differentiable Test-Time Training (TTT) Online Fast-Weight Memory.

Audit-hardened implementation (fixes P0 #1 BF16/FP32 crash & P0 #2 causal leakage):
- Strictly CAUSAL chunked prefix-scan during both training and prefill evaluation:
  chunk c reads ONLY W_{<c} built strictly from tokens in earlier chunks (ZERO future leakage!).
- `w_fast` is kept permanently in float32 via custom `_apply` override so `.to(torch.bfloat16)`
  never silently downcasts online state or causes float32@bfloat16 crashes.
- Identical norm clamping (Lyapunov Frobenius bound) in both train and eval modes.
- Zero-initialized `out_gate` allows surgical non-destructive insertion into pretrained Qwen2.5-1.5B.
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


class TTTFastWeightLayer(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        rank: int = 64,
        base_lr: float = 0.08,
        decay: float = 0.01,
        max_frob_norm: float = 8.0,
        chunk_size: int = 32,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.rank = rank
        self.base_lr = base_lr
        self.decay = decay
        self.max_frob_norm = max_frob_norm
        self.chunk_size = chunk_size

        self.norm = nn.RMSNorm(hidden_size, eps=1e-6)
        self.proj_k = nn.Linear(hidden_size, rank, bias=False)
        self.proj_v = nn.Linear(hidden_size, rank, bias=False)
        self.proj_q = nn.Linear(hidden_size, rank, bias=False)
        self.proj_o = nn.Linear(rank, hidden_size, bias=False)
        # Learnable slow initial fast-weight prior W0 (kept small & well-conditioned)
        self.w0 = nn.Parameter(torch.eye(rank) * 0.05)
        self.lr_gate = nn.Linear(hidden_size, 1, bias=True)
        nn.init.constant_(self.lr_gate.bias, -1.0)
        # Zero-init output residual gate for surgical identity insertion
        self.out_gate = nn.Parameter(torch.tensor(0.0))

        # Permanent FP32 runtime episodic fast-weight state (protected from .to(bfloat16)!)
        self._w_fast_fp32: torch.Tensor = torch.eye(rank, dtype=torch.float32) * 0.05
        self._fast_initialized = False

    def _apply(self, fn):
        """Move _w_fast_fp32 across devices without ever downcasting it out of float32."""
        super()._apply(fn)
        self._w_fast_fp32 = self._w_fast_fp32.to(device=self.w0.device, dtype=torch.float32)
        return self

    def reset_fast_weights(self) -> None:
        with torch.no_grad():
            self._w_fast_fp32 = self.w0.detach().to(device=self.w0.device, dtype=torch.float32).clone()
            self._fast_initialized = True

    def _get_w_fast(self, device: torch.device) -> torch.Tensor:
        if not self._fast_initialized or self._w_fast_fp32.device != device or self._w_fast_fp32.dtype != torch.float32:
            self._w_fast_fp32 = self.w0.detach().to(device=device, dtype=torch.float32).clone()
            self._fast_initialized = True
        return self._w_fast_fp32

    def _clamp_frob(self, w: torch.Tensor) -> torch.Tensor:
        fnorm = w.norm(p="fro", dim=(-2, -1), keepdim=True)
        scale = torch.clamp(self.max_frob_norm / (fnorm + 1e-6), max=1.0)
        return w * scale

    def _causal_chunk_step(
        self,
        k: torch.Tensor,      # [B, C, r] fp32
        v: torch.Tensor,      # [B, C, r] fp32
        eta: torch.Tensor,    # [B, 1, 1] fp32
        w: torch.Tensor,      # [B, r, r] fp32
    ) -> torch.Tensor:
        # Self-supervised associative recall gradient strictly within chunk C
        pred = torch.bmm(k, w.transpose(1, 2))  # [B, C, r]
        err = pred - v
        grad = torch.bmm(err.transpose(1, 2), k) / float(max(1, k.shape[1]))  # [B, r, r]
        w_new = (1.0 - self.decay) * w - eta * grad
        return self._clamp_frob(w_new)

    def forward(
        self,
        x: torch.Tensor,
        update_online: bool = False,
        plasticity_scale: float = 1.0,
    ) -> torch.Tensor:
        """
        Strictly CAUSAL chunked TTT forward pass (FP32 inner state, BF16-safe outer activations):
        - Chunk 0 reads prior W_init (zero leakage from tokens in chunk 0!).
        - Chunk c reads W_{<c} updated strictly from chunks 0..c-1!
        - When `update_online=True` in eval mode, persists final causal state W_{<=S} into _w_fast_fp32.
        """
        B, S, _ = x.shape
        orig_dtype = x.dtype
        h = self.norm(x.to(self.norm.weight.dtype))
        k = F.normalize(self.proj_k(h).float(), dim=-1)
        v = self.proj_v(h).float()
        q = F.normalize(self.proj_q(h).float(), dim=-1)
        eta_tok = torch.sigmoid(self.lr_gate(h).float()) * (self.base_lr * plasticity_scale)  # [B, S, 1]

        if self.training:
            w = self.w0.float().unsqueeze(0).expand(B, -1, -1)
        else:
            w = self._get_w_fast(x.device).unsqueeze(0).expand(B, -1, -1)

        # Single-token decode step (S == 1): read current causal fast-weight state directly!
        if S == 1:
            readout = torch.bmm(q, w.transpose(1, 2))  # [B, 1, r]
            if (not self.training) and update_online:
                with torch.no_grad():
                    w_next = self._causal_chunk_step(k, v, eta_tok, w)
                    self._w_fast_fp32 = w_next.mean(dim=0).detach().clone()
            out_proj = self.proj_o(readout.to(self.proj_o.weight.dtype))
            return x + (self.out_gate.to(out_proj.dtype) * out_proj).to(orig_dtype)

        # Multi-token sequence (training or prefill): strictly causal chunk-lagged scan!
        readouts = []
        cs = self.chunk_size
        do_update = self.training or update_online
        for start in range(0, S, cs):
            end = min(S, start + cs)
            q_c = q[:, start:end, :]
            # Read BEFORE updating on this chunk -> guarantees ZERO future-token leakage!
            readouts.append(torch.bmm(q_c, w.transpose(1, 2)))
            if do_update:
                k_c = k[:, start:end, :]
                v_c = v[:, start:end, :]
                eta_c = eta_tok[:, start:end, :].mean(dim=1, keepdim=True)  # [B, 1, 1]
                w = self._causal_chunk_step(k_c, v_c, eta_c, w)

        if (not self.training) and update_online:
            with torch.no_grad():
                # Persist batch-mean causal adapted state in permanent FP32 buffer
                self._w_fast_fp32 = w.mean(dim=0).detach().clone()

        readout_all = torch.cat(readouts, dim=1)
        out_proj = self.proj_o(readout_all.to(self.proj_o.weight.dtype))
        return x + (self.out_gate.to(out_proj.dtype) * out_proj).to(orig_dtype)

    @torch.no_grad()
    def fast_weight_drift(self) -> float:
        """L2 norm distance between online adapted fast weights and slow prior W0."""
        if not self._fast_initialized:
            return 0.0
        return float((self._w_fast_fp32 - self.w0.detach().to(device=self._w_fast_fp32.device, dtype=torch.float32)).norm().item())
