#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Isolated RTX 4080 CUDA Subprocess Trainer for Milestone AV1 (`TACT-2` Recurrent GRU
Joint-Space Visuo-Proprioceptive-Tactile Neural Cerebellum, ZERO `articulated_ik_5dof`):
========================================================================================
Trains a 1-layer Recurrent GRU (`28 -> 128`) + LayerNorm/SiLU MLP (`128 -> 128 -> 6`)
over full episode trajectories using RTX 4080 CUDA (`< 0.3 GiB` VRAM) with strict
Best-Val early stopping, exporting exact pure-NumPy `.npz` weights consumable by
`PureNumpyJointTact2Cerebellum` (zero `torch` in parent/sim!).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn


class RecurrentJointTact2CerebellumNet(nn.Module):
    def __init__(self, obs_dim: int = 28, hidden: int = 128, act_dim: int = 6) -> None:
        super().__init__()
        self.gru = nn.GRU(input_size=obs_dim, hidden_size=hidden, num_layers=1, batch_first=True)
        self.ln = nn.LayerNorm(hidden)
        self.fc1 = nn.Linear(hidden, hidden)
        self.ln2 = nn.LayerNorm(hidden)
        self.fc_out = nn.Linear(hidden, act_dim)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor, act_scale: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x)
        h = self.act(self.ln(out))
        h = h + self.act(self.ln2(self.fc1(h)))
        return torch.tanh(self.fc_out(h)) * act_scale


def export_numpy_weights(
    net: RecurrentJointTact2CerebellumNet,
    obs_mean: np.ndarray,
    obs_std: np.ndarray,
    act_scale: np.ndarray,
    out_npz: Path,
) -> None:
    sd = {k: v.detach().cpu().numpy().astype(np.float64) for k, v in net.state_dict().items()}
    payload: Dict[str, np.ndarray] = {
        "arch": np.array(["gru_v1"]),
        "obs_mean": obs_mean.astype(np.float64),
        "obs_std": obs_std.astype(np.float64),
        "act_scale": act_scale.astype(np.float64),
        "w_ih": sd["gru.weight_ih_l0"],
        "w_hh": sd["gru.weight_hh_l0"],
        "b_ih": sd["gru.bias_ih_l0"],
        "b_hh": sd["gru.bias_hh_l0"],
        "ln_w": sd["ln.weight"],
        "ln_b": sd["ln.bias"],
        "fc1_w": sd["fc1.weight"],
        "fc1_b": sd["fc1.bias"],
        "ln2_w": sd["ln2.weight"],
        "ln2_b": sd["ln2.bias"],
        "out_w": sd["fc_out.weight"],
        "out_b": sd["fc_out.bias"],
    }
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(str(out_npz), **payload)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-npz", required=True)
    ap.add_argument("--out-npz", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--epochs", type=int, default=160)
    ap.add_argument("--lr", type=float, default=3.0e-3)
    ap.add_argument("--seed", type=int, default=52001)
    ap.add_argument("--hidden", type=int, default=128)
    args = ap.parse_args()

    t0 = time.perf_counter()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    raw = np.load(args.data_npz)
    X_all = raw["obs"].astype(np.float32)
    Y_all = raw["act"].astype(np.float32)
    ep_lens = raw["ep_lens"].astype(np.int64)
    assert X_all.ndim == 2 and X_all.shape[1] == 28
    assert Y_all.ndim == 2 and Y_all.shape[1] == 6

    # Split cleanly by episode (strictly zero temporal leakage between train & val episodes!)
    eps_x: List[np.ndarray] = []
    eps_y: List[np.ndarray] = []
    pos = 0
    for L in ep_lens:
        L_i = int(L)
        if L_i > 10:
            eps_x.append(X_all[pos:pos + L_i])
            eps_y.append(Y_all[pos:pos + L_i])
        pos += L_i

    n_eps = len(eps_x)
    perm = np.random.default_rng(args.seed).permutation(n_eps)
    n_val_ep = max(2, int(round(0.18 * n_eps)))
    val_ids = set(int(i) for i in perm[:n_val_ep])
    trn_eps = [(eps_x[i], eps_y[i]) for i in range(n_eps) if i not in val_ids]
    val_eps = [(eps_x[i], eps_y[i]) for i in range(n_eps) if i in val_ids]

    X_trn_cat = np.concatenate([e[0] for e in trn_eps], axis=0)
    obs_mean = X_trn_cat.mean(axis=0).astype(np.float32)
    obs_std = np.maximum(X_trn_cat.std(axis=0), 1e-3).astype(np.float32)
    act_scale = np.array([2.2, 2.2, 2.2, 2.2, 2.2, 1.0], dtype=np.float32)

    def _pad_batch(ep_list):
        max_T = max(len(e[0]) for e in ep_list)
        B = len(ep_list)
        xb = np.zeros((B, max_T, 28), dtype=np.float32)
        yb = np.zeros((B, max_T, 6), dtype=np.float32)
        mb = np.zeros((B, max_T, 1), dtype=np.float32)
        for bi, (ex, ey) in enumerate(ep_list):
            L = len(ex)
            xb[bi, :L] = np.clip((ex - obs_mean) / obs_std, -6.0, 6.0)
            yb[bi, :L] = ey
            mb[bi, :L, 0] = 1.0
        return (
            torch.from_numpy(xb).to(device),
            torch.from_numpy(yb).to(device),
            torch.from_numpy(mb).to(device),
        )

    xt, yt, mt = _pad_batch(trn_eps)
    xv, yv, mv = _pad_batch(val_eps)
    act_scale_t = torch.from_numpy(act_scale).to(device)

    net = RecurrentJointTact2CerebellumNet(obs_dim=28, hidden=args.hidden, act_dim=6).to(device)
    param_count = int(sum(p.numel() for p in net.parameters()))
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1.5e-4)

    best_val_mse = float("inf")
    best_epoch = 0
    best_state = None
    trn_denom = float(mt.sum().item() * 6.0)
    val_denom = float(mv.sum().item() * 6.0)

    for ep in range(1, args.epochs + 1):
        net.train()
        # Mild Gaussian sensory jitter + small random initial offset for closed-loop robustness
        xb_noisy = xt + 0.025 * torch.randn_like(xt) * mt
        pred = net(xb_noisy, act_scale_t)
        diff = (pred - yt) * mt
        loss = torch.nn.functional.smooth_l1_loss(diff, torch.zeros_like(diff), beta=0.12, reduction="sum") / trn_denom
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        opt.step()
        sched.step()

        net.eval()
        with torch.no_grad():
            pv = net(xv, act_scale_t)
            val_mse = float((((pv - yv) * mv) ** 2).sum().item() / val_denom)
        if val_mse < best_val_mse:
            best_val_mse = val_mse
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    assert best_state is not None
    net.load_state_dict(best_state)
    export_numpy_weights(net, obs_mean, obs_std, act_scale, Path(args.out_npz))

    peak_vram_gib = (
        float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 3)
        if device.type == "cuda" else 0.0
    )
    summary = {
        "arch": "Recurrent_GRU_128_JointSpace_TACT2",
        "device": str(device),
        "gpu_name": (torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"),
        "param_count": param_count,
        "total_episodes": int(n_eps),
        "train_episodes": int(len(trn_eps)),
        "val_episodes": int(len(val_eps)),
        "total_samples": int(len(X_all)),
        "epochs": int(args.epochs),
        "best_epoch": int(best_epoch),
        "best_val_mse": round(best_val_mse, 6),
        "peak_cuda_allocated_GiB": round(peak_vram_gib, 4),
        "out_npz": str(args.out_npz),
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[AV1-CUDA-GRU-TRAIN] {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
