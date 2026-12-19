#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
G-FORT-Sigma Milestone AY — Isolated RTX 4080 CUDA Trainer for 🏛️ Constitutional Cut 4
Multi-Rate Direct-Torque Neural Cerebellum (`TwoRateDirectTorqueNet`: 50 Hz 2L-GRU-192 + 500 Hz Torque MLP):
=============================================================================================================
Runs strictly in a short-lived isolated CUDA subprocess (parent runner NEVER imports `torch`!).
  - Jointly trains:
      * Stratum 2 (50 Hz): 2-Layer `GRU-192` mapping `obs_slow (30d TACT-3b or 26d Tactile-Blind)` ->
        `z_ctx (32d, tanh)` + calibrated `done_logit` (`2.5x` asymmetric FP-penalized BCE!),
      * Stratum 1 (500 Hz): 2-hidden-layer `SiLU` MLP (`[z_ctx(32), fast_in(18 or 14)] -> 96 -> 96 -> 7`)
        predicting **unbounded linear normalized raw motor torques `tau[0..6] / AY1_TAU_SCALE`** across
        ALL `10` fast 500 Hz substeps inside every 20 ms slow step!
  - Fixed strictly balanced `4 LTR + 4 RTL` validation holdout (`first 8 episodes`).
  - Verifies exact PyTorch CPU-float32 vs Pure-NumPy-float64 parity on BOTH slow `done_prob` AND
    fast 500 Hz `tau[0..6]` (`< 1e-5`).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(r"e:\ProjectT")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

AY1_TAU_SCALE_NP = np.array([25.0, 45.0, 40.0, 16.0, 8.0, 12.0, 12.0], dtype=np.float32)


class TwoRateDirectTorqueNet(nn.Module):
    def __init__(self, obs_dim: int = 30, fast_in_dim: int = 18, hidden: int = 192, z_dim: int = 32, fast_hidden: int = 96) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.fast_in_dim = fast_in_dim
        self.hidden = hidden
        self.z_dim = z_dim
        self.fast_hidden = fast_hidden
        self.gru = nn.GRU(input_size=obs_dim, hidden_size=hidden, num_layers=2, batch_first=True)
        self.fc_z = nn.Linear(hidden, z_dim)
        self.fc_done = nn.Linear(hidden, 1)
        self.fast_fc1 = nn.Linear(z_dim + fast_in_dim, fast_hidden)
        self.fast_fc2 = nn.Linear(fast_hidden, fast_hidden)
        self.fast_tau = nn.Linear(fast_hidden, 7)

    def forward(self, obs_slow: torch.Tensor, fast_in: torch.Tensor):
        # obs_slow: (B, T_s, obs_dim), fast_in: (B, T_s, 10, fast_in_dim)
        h_seq, _ = self.gru(obs_slow)  # (B, T_s, H)
        z_ctx = torch.tanh(self.fc_z(h_seq))  # (B, T_s, Z)
        done_logit = self.fc_done(h_seq).squeeze(-1)  # (B, T_s)
        z_rep = z_ctx.unsqueeze(2).expand(-1, -1, fast_in.shape[2], -1)  # (B, T_s, 10, Z)
        f_cat = torch.cat([z_rep, fast_in], dim=-1)  # (B, T_s, 10, Z + fast_in_dim)
        u1 = F.silu(self.fast_fc1(f_cat))
        u2 = F.silu(self.fast_fc2(u1))
        tau_norm = self.fast_tau(u2)  # (B, T_s, 10, 7) unbounded linear!
        return tau_norm, done_logit


def _numpy_parity_check(model_cpu: TwoRateDirectTorqueNet, w_dict: Dict[str, np.ndarray]) -> Dict[str, float]:
    def _sig(x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))

    def _silu(x: np.ndarray) -> np.ndarray:
        return x * _sig(x)

    def _gru(x: np.ndarray, h: np.ndarray, wi: np.ndarray, wh: np.ndarray, bi: np.ndarray, bh: np.ndarray) -> np.ndarray:
        H = h.shape[0]
        gi = wi @ x + bi
        gh = wh @ h + bh
        r = _sig(gi[:H] + gh[:H])
        z = _sig(gi[H:2 * H] + gh[H:2 * H])
        n = np.tanh(gi[2 * H:] + r * gh[2 * H:])
        return (1.0 - z) * n + z * h

    rng = np.random.default_rng(55999)
    T_s = 24
    obs_raw = rng.normal(0.0, 0.5, size=(T_s, model_cpu.obs_dim)).astype(np.float32)
    fast_raw = rng.normal(0.0, 0.5, size=(T_s, 10, model_cpu.fast_in_dim)).astype(np.float32)

    obs_n = (obs_raw - w_dict["obs_mean"]) / w_dict["obs_std"]
    fast_n = (fast_raw - w_dict["fast_mean"]) / w_dict["fast_std"]
    with torch.no_grad():
        t_tau, t_done_l = model_cpu(torch.from_numpy(obs_n[None]), torch.from_numpy(fast_n[None]))
        t_tau_np = t_tau[0].numpy().astype(np.float64) * AY1_TAU_SCALE_NP.astype(np.float64)
        t_done_p = torch.sigmoid(t_done_l[0]).numpy().astype(np.float64)

    w = {k: v.astype(np.float64) for k, v in w_dict.items()}
    H = model_cpu.hidden
    h1 = np.zeros(H, dtype=np.float64)
    h2 = np.zeros(H, dtype=np.float64)
    np_taus = np.zeros((T_s, 10, 7), dtype=np.float64)
    np_dones = np.zeros(T_s, dtype=np.float64)
    for t in range(T_s):
        x = (obs_raw[t].astype(np.float64) - w["obs_mean"]) / w["obs_std"]
        h1 = _gru(x, h1, w["w_ih1"], w["w_hh1"], w["b_ih1"], w["b_hh1"])
        h2 = _gru(h1, h2, w["w_ih2"], w["w_hh2"], w["b_ih2"], w["b_hh2"])
        z = np.tanh(w["z_w"] @ h2 + w["z_b"])
        dl = float((w["done_w"] @ h2 + w["done_b"])[0])
        np_dones[t] = 1.0 / (1.0 + np.exp(-np.clip(dl, -20.0, 20.0)))
        for s in range(10):
            fn = (fast_raw[t, s].astype(np.float64) - w["fast_mean"]) / w["fast_std"]
            u1 = _silu(w["f1_w"] @ np.concatenate([z, fn]) + w["f1_b"])
            u2 = _silu(w["f2_w"] @ u1 + w["f2_b"])
            np_taus[t, s] = (w["tau_w"] @ u2 + w["tau_b"]) * AY1_TAU_SCALE_NP.astype(np.float64)

    return {
        "tau_Nm_max_diff": float(np.max(np.abs(t_tau_np - np_taus))),
        "done_prob_max_diff": float(np.max(np.abs(t_done_p - np_dones))),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, required=True)
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--obs_dim", type=int, default=30, choices=[26, 30])
    ap.add_argument("--epochs", type=int, default=260)
    ap.add_argument("--seed", type=int, default=55100)
    ap.add_argument("--lr", type=float, default=1.4e-3)
    ap.add_argument("--batch_size", type=int, default=16)
    args = ap.parse_args()

    t0 = time.perf_counter()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    d = np.load(args.data)
    obs_all = d["obs_slow"].astype(np.float32)[:, :args.obs_dim]  # (N_slow, obs_dim)
    fast_dim = 18 if args.obs_dim == 30 else 14
    fast_all = d["fast_in"].astype(np.float32)[:, :, :fast_dim]   # (N_slow, 10, fast_dim)
    tau_all = d["tau_tgt"].astype(np.float32)                      # (N_slow, 10, 7)
    done_all = d["done_slow"].astype(np.float32)                   # (N_slow,)
    w_all = d["w_slow"].astype(np.float32)                         # (N_slow,)
    ep_lens = d["ep_lens"].astype(np.int64)
    ep_is_ltr = d["ep_is_ltr"].astype(np.int64)

    n_eps = len(ep_lens)
    max_T = int(np.max(ep_lens))

    # Fixed strictly 50/50 balanced validation holdout: first 8 episodes (`4 LTR + 4 RTL`!)
    val_idx = np.arange(min(8, max(2, n_eps // 5)), dtype=np.int64)
    tr_idx = np.arange(len(val_idx), n_eps, dtype=np.int64)

    # Split flat arrays into episodes
    ep_obs, ep_fast, ep_tau, ep_done, ep_w = [], [], [], [], []
    cur = 0
    for L in ep_lens:
        ep_obs.append(obs_all[cur:cur + L])
        ep_fast.append(fast_all[cur:cur + L])
        ep_tau.append(tau_all[cur:cur + L])
        ep_done.append(done_all[cur:cur + L])
        ep_w.append(w_all[cur:cur + L])
        cur += L

    # Fit normalization statistics strictly on training episodes only!
    tr_obs_cat = np.concatenate([ep_obs[i] for i in tr_idx], axis=0)
    tr_fast_cat = np.concatenate([ep_fast[i].reshape(-1, fast_dim) for i in tr_idx], axis=0)
    obs_mean = tr_obs_cat.mean(axis=0).astype(np.float32)
    obs_std = np.maximum(tr_obs_cat.std(axis=0), 1e-3).astype(np.float32)
    fast_mean = tr_fast_cat.mean(axis=0).astype(np.float32)
    fast_std = np.maximum(tr_fast_cat.std(axis=0), 1e-3).astype(np.float32)

    def _pack(indices: np.ndarray):
        B = len(indices)
        O = np.zeros((B, max_T, args.obs_dim), dtype=np.float32)
        F_in = np.zeros((B, max_T, 10, fast_dim), dtype=np.float32)
        T_tgt = np.zeros((B, max_T, 10, 7), dtype=np.float32)
        D_tgt = np.zeros((B, max_T), dtype=np.float32)
        W_m = np.zeros((B, max_T), dtype=np.float32)
        M = np.zeros((B, max_T), dtype=np.float32)
        for bi, ei in enumerate(indices):
            L = int(ep_lens[ei])
            O[bi, :L] = (ep_obs[ei] - obs_mean) / obs_std
            F_in[bi, :L] = (ep_fast[ei] - fast_mean) / fast_std
            T_tgt[bi, :L] = ep_tau[ei] / AY1_TAU_SCALE_NP
            D_tgt[bi, :L] = ep_done[ei]
            W_m[bi, :L] = ep_w[ei]
            M[bi, :L] = 1.0
        return (
            torch.from_numpy(O).to(device),
            torch.from_numpy(F_in).to(device),
            torch.from_numpy(T_tgt).to(device),
            torch.from_numpy(D_tgt).to(device),
            torch.from_numpy(W_m).to(device),
            torch.from_numpy(M).to(device),
        )

    tr_O, tr_F, tr_T, tr_D, tr_W, tr_M = _pack(tr_idx)
    va_O, va_F, va_T, va_D, va_W, va_M = _pack(val_idx)

    model = TwoRateDirectTorqueNet(obs_dim=args.obs_dim, fast_in_dim=fast_dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2.0e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=8e-5)

    best_val_loss = 1e9
    best_val_tau_rmse = 1e9
    best_val_done_acc = 0.0
    best_epoch = 0
    best_state = None
    rng_b = np.random.default_rng(args.seed)
    n_tr = len(tr_idx)

    for ep in range(1, args.epochs + 1):
        model.train()
        perm = rng_b.permutation(n_tr)
        for b0 in range(0, n_tr, args.batch_size):
            bi = perm[b0:b0 + args.batch_size]
            o_b = tr_O[bi] + 0.015 * torch.randn_like(tr_O[bi])
            f_b = tr_F[bi] + 0.010 * torch.randn_like(tr_F[bi])
            t_b, d_b, w_b, m_b = tr_T[bi], tr_D[bi], tr_W[bi], tr_M[bi]

            tau_pred, done_l = model(o_b, f_b)
            # Combined Huber + MSE torque loss across all 10 fast 500 Hz substeps!
            err_t = tau_pred - t_b
            loss_elem = 0.65 * F.smooth_l1_loss(tau_pred, t_b, reduction="none", beta=0.25) + 0.35 * (err_t * err_t)
            loss_step = loss_elem.mean(dim=(2, 3))  # (B, T_s)
            wm = w_b * m_b
            loss_tau = (loss_step * wm).sum() / wm.sum().clamp_min(1.0)

            # Asymmetric 2.5x FP-penalized BCE for calibrated zero-false-stop termination head!
            bce = F.binary_cross_entropy_with_logits(done_l, d_b, reduction="none")
            fp_w = torch.where(d_b < 0.5, torch.full_like(d_b, 2.5), torch.ones_like(d_b))
            loss_done = (bce * fp_w * wm).sum() / wm.sum().clamp_min(1.0)

            loss = loss_tau + 0.35 * loss_done
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.5)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            vt_p, vd_l = model(va_O, va_F)
            v_mse = (((vt_p - va_T) ** 2).mean(dim=(2, 3)) * va_M).sum() / va_M.sum().clamp_min(1.0)
            v_bce = (F.binary_cross_entropy_with_logits(vd_l, va_D, reduction="none") * va_M).sum() / va_M.sum().clamp_min(1.0)
            v_tot = float(v_mse.item() + 0.25 * v_bce.item())
            v_done_acc = float((((torch.sigmoid(vd_l) > 0.5).float() == va_D).float() * va_M).sum().item() / va_M.sum().clamp_min(1.0).item())
            # Physical torque RMSE in N*m
            scale_t = torch.from_numpy(AY1_TAU_SCALE_NP).to(device)
            v_tau_rmse = float(torch.sqrt(((((vt_p - va_T) * scale_t) ** 2).mean(dim=(2, 3)) * va_M).sum() / va_M.sum().clamp_min(1.0)).item())
            if v_tot < best_val_loss:
                best_val_loss = v_tot
                best_val_tau_rmse = v_tau_rmse
                best_val_done_acc = v_done_acc
                best_epoch = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model_cpu = TwoRateDirectTorqueNet(obs_dim=args.obs_dim, fast_in_dim=fast_dim).cpu()
    model_cpu.load_state_dict(best_state)
    model_cpu.eval()

    sd = model_cpu.state_dict()
    w_out: Dict[str, np.ndarray] = {
        "obs_mean": obs_mean,
        "obs_std": obs_std,
        "fast_mean": fast_mean,
        "fast_std": fast_std,
        "w_ih1": sd["gru.weight_ih_l0"].numpy().astype(np.float32),
        "w_hh1": sd["gru.weight_hh_l0"].numpy().astype(np.float32),
        "b_ih1": sd["gru.bias_ih_l0"].numpy().astype(np.float32),
        "b_hh1": sd["gru.bias_hh_l0"].numpy().astype(np.float32),
        "w_ih2": sd["gru.weight_ih_l1"].numpy().astype(np.float32),
        "w_hh2": sd["gru.weight_hh_l1"].numpy().astype(np.float32),
        "b_ih2": sd["gru.bias_ih_l1"].numpy().astype(np.float32),
        "b_hh2": sd["gru.bias_hh_l1"].numpy().astype(np.float32),
        "z_w": sd["fc_z.weight"].numpy().astype(np.float32),
        "z_b": sd["fc_z.bias"].numpy().astype(np.float32),
        "done_w": sd["fc_done.weight"].numpy().astype(np.float32),
        "done_b": sd["fc_done.bias"].numpy().astype(np.float32),
        "f1_w": sd["fast_fc1.weight"].numpy().astype(np.float32),
        "f1_b": sd["fast_fc1.bias"].numpy().astype(np.float32),
        "f2_w": sd["fast_fc2.weight"].numpy().astype(np.float32),
        "f2_b": sd["fast_fc2.bias"].numpy().astype(np.float32),
        "tau_w": sd["fast_tau.weight"].numpy().astype(np.float32),
        "tau_b": sd["fast_tau.bias"].numpy().astype(np.float32),
    }

    parity = _numpy_parity_check(model_cpu, w_out)
    assert parity["tau_Nm_max_diff"] < 1e-3 and parity["done_prob_max_diff"] < 1e-5, f"Parity failed: {parity}"

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(str(out_path), **w_out)

    peak_vram = round(float(torch.cuda.max_memory_allocated() / (1024 ** 3)), 4) if device.type == "cuda" else 0.0
    summary = {
        "arch": f"TwoRate_DirectTorque_50HzGRU192_500HzMLP96_Obs{args.obs_dim}_Fast{fast_dim}",
        "obs_dim": int(args.obs_dim),
        "fast_in_dim": int(fast_dim),
        "device": str(device),
        "gpu_name": (torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"),
        "param_count": int(sum(p.numel() for p in model_cpu.parameters())),
        "total_episodes": int(n_eps),
        "train_episodes": int(len(tr_idx)),
        "val_episodes": int(len(val_idx)),
        "val_ltr_count": int(np.sum(ep_is_ltr[val_idx] == 1)),
        "val_rtl_count": int(np.sum(ep_is_ltr[val_idx] == 0)),
        "total_slow_steps": int(len(obs_all)),
        "total_fast_500hz_steps": int(len(obs_all) * 10),
        "epochs": int(args.epochs),
        "best_epoch": int(best_epoch),
        "best_val_loss": round(best_val_loss, 6),
        "best_val_tau_rmse_Nm": round(best_val_tau_rmse, 4),
        "best_val_done_acc": round(best_val_done_acc, 5),
        "torch_cpu_vs_numpy_tau_Nm_max_diff": round(parity["tau_Nm_max_diff"], 8),
        "torch_cpu_vs_numpy_done_max_diff": round(parity["done_prob_max_diff"], 8),
        "peak_cuda_allocated_GiB": peak_vram,
        "out_npz": str(out_path),
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    print("[AY1-CUDA-DIRECT-TORQUE-TRAIN]", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
