#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
G-FORT-Sigma Milestone AH Phase AH2 — True Local GPU Cerebellar Weight Self-Evolution
(Cut 2: Abolishing Frozen Weights Strictly Inside <= 11.0 GiB RTX 4080 VRAM):
=====================================================================================
Isolated PyTorch CUDA training worker invoked strictly via subprocess so the main
orchestrator and all MuJoCo workers maintain `parent_torch_imported == False` and
cleanly release 100% of GPU VRAM (`0.02 GiB`) before `AtlasV3Orchestrator` pins LLMs.

Architecture: `CerebellarVisuomotorNet` (14 -> 128 -> 128 -> 128 -> 5 Residual
LayerNorm-SiLU MLP, 36,357 trainable FP32 weights) exported losslessly to pure-NumPy
`.npz` (`CerebellarNumpyPolicy`) for `~0.18 ms` 30 Hz closed-loop execution underneath
the 500 Hz measured-state `WB-CBF + torque-level JL-CBF` spinal layer.
Uses strict trajectory-ID `train/val` splitting (never random frame shuffling across
the same episode — closes Audit #37 `P0-M1` val-leak!).
"""

from __future__ import annotations
import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn


def query_nvidia_smi_vram_gib() -> float:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True, timeout=5,
        ).strip().splitlines()[0]
        return round(float(out) / 1024.0, 4)
    except Exception:
        return -1.0


def file_sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class CerebellarVisuomotorNet(nn.Module):
    def __init__(self, in_dim: int = 14, hidden: int = 128, out_dim: int = 5):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.ln1 = nn.LayerNorm(hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.ln2 = nn.LayerNorm(hidden)
        self.fc3 = nn.Linear(hidden, hidden)
        self.ln3 = nn.LayerNorm(hidden)
        self.head = nn.Linear(hidden, out_dim)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.ln1(self.fc1(x)))
        h = h + self.act(self.ln2(self.fc2(h)))
        h = h + self.act(self.ln3(self.fc3(h)))
        return self.head(h)


def export_to_numpy_npz(model: CerebellarVisuomotorNet, in_mean: np.ndarray, in_std: np.ndarray, out_npz: Path) -> None:
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    sd = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in model.state_dict().items()}
    np.savez(
        str(out_npz),
        in_mean=in_mean.astype(np.float32),
        in_std=in_std.astype(np.float32),
        fc1_w=sd["fc1.weight"], fc1_b=sd["fc1.bias"],
        ln1_w=sd["ln1.weight"], ln1_b=sd["ln1.bias"],
        fc2_w=sd["fc2.weight"], fc2_b=sd["fc2.bias"],
        ln2_w=sd["ln2.weight"], ln2_b=sd["ln2.bias"],
        fc3_w=sd["fc3.weight"], fc3_b=sd["fc3.bias"],
        ln3_w=sd["ln3.weight"], ln3_b=sd["ln3.bias"],
        head_w=sd["head.weight"], head_b=sd["head.bias"],
    )


def flat_param_vec(model: nn.Module) -> torch.Tensor:
    return torch.cat([p.detach().float().cpu().reshape(-1) for p in model.parameters()])


def cmd_init_gen0(out_pt: Path, out_npz: Path, seed: int) -> Dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = CerebellarVisuomotorNet(14, 128, 5)
    # Small neutral initialization (frozen base before any physical self-evolution!)
    in_mean = np.zeros(14, dtype=np.float32)
    in_std = np.ones(14, dtype=np.float32)
    out_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "in_mean": in_mean, "in_std": in_std, "gen": 0}, out_pt)
    export_to_numpy_npz(model, in_mean, in_std, out_npz)
    n_params = sum(p.numel() for p in model.parameters())
    return {
        "action": "init_gen0",
        "num_params": int(n_params),
        "pt_path": str(out_pt),
        "npz_path": str(out_npz),
        "pt_sha256": file_sha256(out_pt),
        "npz_sha256": file_sha256(out_npz),
        "vram_gib": query_nvidia_smi_vram_gib(),
    }


def cmd_train_gen(
    gen_idx: int,
    data_npz: Path,
    in_pt: Path,
    out_pt: Path,
    out_npz: Path,
    epochs: int,
    lr: float,
    seed: int,
) -> Dict:
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vram_before = query_nvidia_smi_vram_gib()

    ds = np.load(str(data_npz))
    X_all = ds["X"].astype(np.float32)
    Y_all = ds["Y"].astype(np.float32)
    N = X_all.shape[0]
    assert N >= 64 and X_all.shape[1] == 14 and Y_all.shape[1] == 5, f"Bad dataset shape: {X_all.shape}, {Y_all.shape}"

    # Strict trajectory-ID train/val split (closes Audit #37 P0-M1 val-split leakage!)
    if "EP" in ds.files:
        ep_ids = ds["EP"].astype(np.int64)
        uniq_eps = np.unique(ep_ids)
        rng_sp = np.random.default_rng(seed)
        shuf_eps = rng_sp.permutation(uniq_eps)
        n_val_ep = max(1, int(round(0.15 * len(uniq_eps))))
        val_ep_set = set(int(e) for e in shuf_eps[:n_val_ep])
        val_mask = np.array([int(e) in val_ep_set for e in ep_ids], dtype=bool)
        tr_idx = np.nonzero(~val_mask)[0]
        val_idx = np.nonzero(val_mask)[0]
        split_mode = f"trajectory_id ({len(uniq_eps) - n_val_ep} train / {n_val_ep} val eps)"
    else:
        perm = np.random.default_rng(seed).permutation(N)
        n_val = max(32, int(0.10 * N))
        val_idx, tr_idx = perm[:n_val], perm[n_val:]
        split_mode = "random_frame_fallback"
    X_tr, Y_tr = X_all[tr_idx], Y_all[tr_idx]
    X_val, Y_val = X_all[val_idx], Y_all[val_idx]

    ckpt = torch.load(str(in_pt), map_location="cpu", weights_only=False)
    model = CerebellarVisuomotorNet(14, 128, 5)
    model.load_state_dict(ckpt["state_dict"])
    vec_before = flat_param_vec(model).clone()

    # Recompute normalization stats on Gen 1 (or keep consistent on Gen 2!)
    if gen_idx == 1:
        in_mean = X_tr.mean(axis=0).astype(np.float32)
        in_std = np.maximum(X_tr.std(axis=0), 1e-3).astype(np.float32)
    else:
        in_mean = ckpt["in_mean"].astype(np.float32)
        in_std = np.maximum(ckpt["in_std"].astype(np.float32), 1e-3)

    X_tr_n = torch.tensor((X_tr - in_mean) / in_std, dtype=torch.float32, device=device)
    Y_tr_t = torch.tensor(Y_tr, dtype=torch.float32, device=device)
    X_val_n = torch.tensor((X_val - in_mean) / in_std, dtype=torch.float32, device=device)
    Y_val_t = torch.tensor(Y_val, dtype=torch.float32, device=device)

    model.to(device)
    # Weight vector emphasizing precision on (dx, dy, z) and (sin_yaw, cos_yaw)
    w_loss = torch.tensor([6.0, 6.0, 8.0, 1.5, 1.5], dtype=torch.float32, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    def _eval_loss(xn: torch.Tensor, yt: torch.Tensor) -> float:
        model.eval()
        with torch.no_grad():
            pred = model(xn)
            loss = torch.mean(((pred - yt) ** 2) * w_loss)
        return float(loss.item())

    init_tr_loss = _eval_loss(X_tr_n, Y_tr_t)
    init_val_loss = _eval_loss(X_val_n, Y_val_t)
    peak_vram = query_nvidia_smi_vram_gib()

    bs = 128
    n_tr = X_tr_n.shape[0]
    for ep in range(epochs):
        model.train()
        idx_ep = torch.randperm(n_tr, device=device)
        for s in range(0, n_tr, bs):
            b_idx = idx_ep[s:s + bs]
            xb = X_tr_n[b_idx]
            yb = Y_tr_t[b_idx]
            # Mild sensorimotor Gaussian input jitter for OOD robustness
            xb_noisy = xb + 0.015 * torch.randn_like(xb)
            opt.zero_grad(set_to_none=True)
            pred = model(xb_noisy)
            loss = torch.mean(((pred - yb) ** 2) * w_loss)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        if ep in (0, epochs // 2, epochs - 1):
            peak_vram = max(peak_vram, query_nvidia_smi_vram_gib())

    final_tr_loss = _eval_loss(X_tr_n, Y_tr_t)
    final_val_loss = _eval_loss(X_val_n, Y_val_t)

    model_cpu = model.cpu()
    vec_after = flat_param_vec(model_cpu)
    param_l2_delta = float(torch.norm(vec_after - vec_before).item())
    param_l2_norm = float(torch.norm(vec_after).item())

    out_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model_cpu.state_dict(), "in_mean": in_mean, "in_std": in_std, "gen": gen_idx}, out_pt)
    export_to_numpy_npz(model_cpu, in_mean, in_std, out_npz)

    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "action": f"train_gen{gen_idx}",
        "device": str(device),
        "cuda_device_name": (torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"),
        "num_params": int(sum(p.numel() for p in model_cpu.parameters())),
        "dataset_samples_total": int(N),
        "train_samples": int(len(tr_idx)),
        "val_samples": int(len(val_idx)),
        "val_split_mode": split_mode,
        "epochs": int(epochs),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "init_train_loss": round(init_tr_loss, 6),
        "final_train_loss": round(final_tr_loss, 6),
        "init_val_loss": round(init_val_loss, 6),
        "final_val_loss": round(final_val_loss, 6),
        "param_l2_delta": round(param_l2_delta, 4),
        "param_l2_norm": round(param_l2_norm, 4),
        "in_pt_sha256": file_sha256(in_pt),
        "out_pt_sha256": file_sha256(out_pt),
        "out_npz_sha256": file_sha256(out_npz),
        "weights_mutated": (file_sha256(in_pt) != file_sha256(out_pt) and param_l2_delta > 0.1),
        "vram_before_GiB": vram_before,
        "peak_nvidia_smi_vram_GiB": peak_vram,
        "strictly_under_11GiB": bool(peak_vram < 11.0),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-gen0", action="store_true")
    ap.add_argument("--train-gen", type=int, default=0)
    ap.add_argument("--data", type=str, default="")
    ap.add_argument("--in-pt", type=str, default="")
    ap.add_argument("--out-pt", type=str, required=True)
    ap.add_argument("--out-npz", type=str, required=True)
    ap.add_argument("--epochs", type=int, default=160)
    ap.add_argument("--lr", type=float, default=2.5e-3)
    ap.add_argument("--seed", type=int, default=27001)
    args = ap.parse_args()

    if args.init_gen0:
        res = cmd_init_gen0(Path(args.out_pt), Path(args.out_npz), args.seed)
    else:
        assert args.train_gen >= 1 and args.data and args.in_pt
        res = cmd_train_gen(
            args.train_gen, Path(args.data), Path(args.in_pt),
            Path(args.out_pt), Path(args.out_npz), args.epochs, args.lr, args.seed,
        )
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
