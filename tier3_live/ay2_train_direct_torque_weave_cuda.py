#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Isolated RTX 4080 CUDA trainer for `AY2-A` Direct-Torque Active-Transport Weave Controller
(`15 -> 96 -> 96 -> 5` unbounded linear raw motor torques `tau[0..4]`, ZERO IK/PD/qfrc_bias at eval!).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

AY2_TAU5_SCALE = np.array([25.0, 45.0, 40.0, 16.0, 8.0], dtype=np.float32)


class DirectTorqueWeaveMLP(nn.Module):
    def __init__(self, in_dim: int = 15, hidden: int = 96) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.fc3 = nn.Linear(hidden, 5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc3(F.silu(self.fc2(F.silu(self.fc1(x)))))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, required=True)
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--epochs", type=int, default=160)
    ap.add_argument("--seed", type=int, default=55700)
    args = ap.parse_args()

    t0 = time.perf_counter()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    d = np.load(args.data)
    X = d["X"].astype(np.float32)
    Y = d["Y"].astype(np.float32)
    n = len(X)
    perm = np.random.default_rng(args.seed).permutation(n)
    n_val = max(512, n // 8)
    va_i, tr_i = perm[:n_val], perm[n_val:]

    x_mean = X[tr_i].mean(axis=0).astype(np.float32)
    x_std = np.maximum(X[tr_i].std(axis=0), 1e-3).astype(np.float32)

    X_tr = torch.from_numpy((X[tr_i] - x_mean) / x_std).to(device)
    Y_tr = torch.from_numpy(Y[tr_i] / AY2_TAU5_SCALE).to(device)
    X_va = torch.from_numpy((X[va_i] - x_mean) / x_std).to(device)
    Y_va = torch.from_numpy(Y[va_i] / AY2_TAU5_SCALE).to(device)

    net = DirectTorqueWeaveMLP().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=2.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-4)
    best_v, best_sd = 1e9, None
    bs = 1024
    rng_b = np.random.default_rng(args.seed + 1)

    for _ in range(args.epochs):
        net.train()
        p = rng_b.permutation(len(X_tr))
        for i in range(0, len(X_tr), bs):
            idx = p[i:i + bs]
            pred = net(X_tr[idx] + 0.01 * torch.randn_like(X_tr[idx]))
            loss = 0.6 * F.smooth_l1_loss(pred, Y_tr[idx], beta=0.15) + 0.4 * F.mse_loss(pred, Y_tr[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()
        net.eval()
        with torch.no_grad():
            vp = net(X_va)
            vl = float(F.mse_loss(vp, Y_va).item())
            if vl < best_v:
                best_v = vl
                best_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    net_cpu = DirectTorqueWeaveMLP().cpu()
    net_cpu.load_state_dict(best_sd)
    net_cpu.eval()
    sd = net_cpu.state_dict()
    w_out = {
        "x_mean": x_mean, "x_std": x_std,
        "w1": sd["fc1.weight"].numpy().astype(np.float32), "b1": sd["fc1.bias"].numpy().astype(np.float32),
        "w2": sd["fc2.weight"].numpy().astype(np.float32), "b2": sd["fc2.bias"].numpy().astype(np.float32),
        "w3": sd["fc3.weight"].numpy().astype(np.float32), "b3": sd["fc3.bias"].numpy().astype(np.float32),
    }

    # Parity check CPU float32 vs pure-NumPy float64
    xt = X[va_i[:64]]
    with torch.no_grad():
        t_out = net_cpu(torch.from_numpy((xt - x_mean) / x_std)).numpy().astype(np.float64) * AY2_TAU5_SCALE.astype(np.float64)
    w64 = {k: v.astype(np.float64) for k, v in w_out.items()}
    xn = (xt.astype(np.float64) - w64["x_mean"]) / w64["x_std"]
    def _silu(z): return z / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))
    n_out = (_silu(_silu(xn @ w64["w1"].T + w64["b1"]) @ w64["w2"].T + w64["b2"]) @ w64["w3"].T + w64["b3"]) * AY2_TAU5_SCALE.astype(np.float64)
    max_diff = float(np.max(np.abs(t_out - n_out)))
    assert max_diff < 1e-3, f"Parity failed: {max_diff}"

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, **w_out)
    print("[AY2-CUDA-WEAVE-TRAIN]", json.dumps({
        "param_count": int(sum(p.numel() for p in net_cpu.parameters())),
        "samples": int(n), "best_val_mse": round(best_v, 6),
        "torch_vs_numpy_tau_Nm_max_diff": round(max_diff, 8),
        "wall_s": round(time.perf_counter() - t0, 2),
    }), flush=True)


if __name__ == "__main__":
    main()
