#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Isolated RTX 4080 CUDA Subprocess Trainer for Milestone AX1 (Constitutional Cut 3 Closure:
2-Layer Recurrent `GRU-192` Unbounded Joint-Target + Calibrated Learned Termination Head):
==========================================================================================
Supports training BOTH:
  1. `obs_dim=28` (`TACT-3a` full Visuo-Proprioceptive-Tactile 2-Layer GRU-192)
  2. `obs_dim=24` (`Tactile-Blind` separately retrained 2-Layer GRU-192 control)

Outputs 7-dim unbounded linear joint targets `q_tgt[0..4]` + `grip_cmd` + calibrated
`done_logit` (ZERO architectural joint-limit clamping!). Uses a strictly balanced
`4 LTR + 4 RTL` (`8` episode) fixed validation holdout identical across Gen-1 BC and
Gen-2 Safety-DAgger, with exact PyTorch-CPU-float32 vs Pure-NumPy-float64 parity check!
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


class TwoLayerGRUCut3CerebellumNet(nn.Module):
    def __init__(self, obs_dim: int = 28, hidden: int = 192) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.gru = nn.GRU(input_size=obs_dim, hidden_size=hidden, num_layers=2, batch_first=True)
        self.ln = nn.LayerNorm(hidden)
        self.fc1 = nn.Linear(hidden, hidden)
        self.ln2 = nn.LayerNorm(hidden)
        self.fc_act = nn.Linear(hidden, 6)
        self.fc_done = nn.Linear(hidden, 1)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor):
        out, _ = self.gru(x)
        h = self.act(self.ln(out))
        h = h + self.act(self.ln2(self.fc1(h)))
        act_pred = self.fc_act(h)
        done_logit = self.fc_done(h).squeeze(-1)
        return act_pred, done_logit


def export_numpy_weights(
    net: TwoLayerGRUCut3CerebellumNet,
    obs_mean: np.ndarray,
    obs_std: np.ndarray,
    obs_dim: int,
    out_npz: Path,
) -> None:
    sd = {k: v.detach().cpu().numpy().astype(np.float64) for k, v in net.state_dict().items()}
    payload: Dict[str, np.ndarray] = {
        "arch": np.array(["gru2layer_tact3a_qtgt_unbounded_v1"]),
        "obs_dim": np.array([obs_dim], dtype=np.int64),
        "obs_mean": obs_mean.astype(np.float64),
        "obs_std": obs_std.astype(np.float64),
        "w_ih_l0": sd["gru.weight_ih_l0"],
        "w_hh_l0": sd["gru.weight_hh_l0"],
        "b_ih_l0": sd["gru.bias_ih_l0"],
        "b_hh_l0": sd["gru.bias_hh_l0"],
        "w_ih_l1": sd["gru.weight_ih_l1"],
        "w_hh_l1": sd["gru.weight_hh_l1"],
        "b_ih_l1": sd["gru.bias_ih_l1"],
        "b_hh_l1": sd["gru.bias_hh_l1"],
        "ln_w": sd["ln.weight"],
        "ln_b": sd["ln.bias"],
        "fc1_w": sd["fc1.weight"],
        "fc1_b": sd["fc1.bias"],
        "ln2_w": sd["ln2.weight"],
        "ln2_b": sd["ln2.bias"],
        "act_w": sd["fc_act.weight"],
        "act_b": sd["fc_act.bias"],
        "done_w": sd["fc_done.weight"],
        "done_b": sd["fc_done.bias"],
    }
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(str(out_npz), **payload)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-npz", required=True)
    ap.add_argument("--out-npz", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--obs-dim", type=int, default=28, choices=[24, 28])
    ap.add_argument("--epochs", type=int, default=280)
    ap.add_argument("--lr", type=float, default=1.8e-3)
    ap.add_argument("--seed", type=int, default=54001)
    ap.add_argument("--hidden", type=int, default=192)
    args = ap.parse_args()

    t0 = time.perf_counter()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    raw = np.load(args.data_npz)
    X_all = raw["obs"][:, :args.obs_dim].astype(np.float32)
    Y_all = raw["act"].astype(np.float32)
    W_all = raw["weights"].astype(np.float32) if "weights" in raw.files else np.ones(len(X_all), dtype=np.float32)
    ep_lens = raw["ep_lens"].astype(np.int64)
    ep_is_ltr = raw["ep_is_ltr"].astype(np.int64) if "ep_is_ltr" in raw.files else np.array([i % 2 == 0 for i in range(len(ep_lens))], dtype=np.int64)
    assert X_all.ndim == 2 and X_all.shape[1] == args.obs_dim
    assert Y_all.ndim == 2 and Y_all.shape[1] == 7

    eps_x: List[np.ndarray] = []
    eps_y: List[np.ndarray] = []
    eps_w: List[np.ndarray] = []
    eps_ltr: List[int] = []
    pos = 0
    for ei, L in enumerate(ep_lens):
        L_i = int(L)
        if L_i > 10:
            eps_x.append(X_all[pos:pos + L_i])
            eps_y.append(Y_all[pos:pos + L_i])
            eps_w.append(W_all[pos:pos + L_i])
            eps_ltr.append(int(ep_is_ltr[ei]))
        pos += L_i

    # Fixed strictly balanced validation holdout: first 4 LTR + first 4 RTL episodes (identical across Gen-1 & Gen-2!)
    val_ltr_ids = [i for i, fl in enumerate(eps_ltr) if fl == 1][:4]
    val_rtl_ids = [i for i, fl in enumerate(eps_ltr) if fl == 0][:4]
    val_ids = set(val_ltr_ids + val_rtl_ids)
    trn_eps = [(eps_x[i], eps_y[i], eps_w[i]) for i in range(len(eps_x)) if i not in val_ids]
    val_eps = [(eps_x[i], eps_y[i], eps_w[i]) for i in range(len(eps_x)) if i in val_ids]

    X_trn_cat = np.concatenate([e[0] for e in trn_eps], axis=0)
    obs_mean = X_trn_cat.mean(axis=0).astype(np.float32)
    obs_std = np.maximum(X_trn_cat.std(axis=0), 1e-3).astype(np.float32)

    def _pad_batch(ep_list):
        max_T = max(len(e[0]) for e in ep_list)
        B = len(ep_list)
        xb = np.zeros((B, max_T, args.obs_dim), dtype=np.float32)
        yb = np.zeros((B, max_T, 6), dtype=np.float32)
        db = np.zeros((B, max_T), dtype=np.float32)
        mb = np.zeros((B, max_T), dtype=np.float32)
        wb = np.zeros((B, max_T), dtype=np.float32)
        for bi, (ex, ey, ew) in enumerate(ep_list):
            L = len(ex)
            xb[bi, :L] = np.clip((ex - obs_mean) / obs_std, -6.0, 6.0)
            yb[bi, :L] = ey[:, :6]
            db[bi, :L] = ey[:, 6]
            mb[bi, :L] = 1.0
            wb[bi, :L] = ew
        return (
            torch.from_numpy(xb).to(device),
            torch.from_numpy(yb).to(device),
            torch.from_numpy(db).to(device),
            torch.from_numpy(mb).to(device),
            torch.from_numpy(wb).to(device),
        )

    xt, yt, dt_lbl, mt, wt = _pad_batch(trn_eps)
    xv, yv, dv_lbl, mv, wv = _pad_batch(val_eps)

    net = TwoLayerGRUCut3CerebellumNet(obs_dim=args.obs_dim, hidden=args.hidden).to(device)
    param_count = int(sum(p.numel() for p in net.parameters()))
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=8.0e-5)

    best_val_loss = float("inf")
    best_val_mse = float("inf")
    best_val_done_acc = 0.0
    best_epoch = 0
    best_state = None
    val_m_sum = float(mv.sum().item())
    batch_sz = min(20, len(trn_eps))

    for ep in range(1, args.epochs + 1):
        net.train()
        idx_perm = torch.randperm(len(trn_eps), device=device)
        for start in range(0, len(trn_eps), batch_sz):
            b_idx = idx_perm[start:start + batch_sz]
            xb_b = xt[b_idx]
            yb_b = yt[b_idx]
            db_b = dt_lbl[b_idx]
            mb_b = mt[b_idx]
            wb_b = wt[b_idx]
            xb_noisy = xb_b + 0.03 * torch.randn_like(xb_b) * mb_b.unsqueeze(-1)
            act_pred, done_logit = net(xb_noisy)
            per_elem_l1 = torch.nn.functional.smooth_l1_loss(act_pred, yb_b, beta=0.04, reduction="none").mean(dim=-1)
            w_den = float((mb_b * wb_b).sum().item())
            loss_act = (per_elem_l1 * mb_b * wb_b).sum() / max(w_den, 1.0)
            # Asymmetric BCE: penalize false-positive done (db==0 predicted >0.5) 2.5x harder!
            per_step_bce = torch.nn.functional.binary_cross_entropy_with_logits(done_logit, db_b, reduction="none")
            fp_weight = torch.where(db_b < 0.5, torch.full_like(db_b, 2.5), torch.ones_like(db_b))
            loss_done = (per_step_bce * fp_weight * mb_b * wb_b).sum() / max(w_den, 1.0)
            loss = loss_act + 0.30 * loss_done
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
        sched.step()

        net.eval()
        with torch.no_grad():
            pv, dv_log = net(xv)
            val_mse = float((((pv - yv) ** 2).mean(dim=-1) * mv).sum().item() / max(val_m_sum, 1.0))
            val_bce = float((torch.nn.functional.binary_cross_entropy_with_logits(dv_log, dv_lbl, reduction="none") * mv).sum().item() / max(val_m_sum, 1.0))
            val_total = val_mse + 0.15 * val_bce
            pred_done = (torch.sigmoid(dv_log) > 0.5).float()
            done_acc = float(((pred_done == dv_lbl).float() * mv).sum().item() / max(val_m_sum, 1.0))
        if val_total < best_val_loss:
            best_val_loss = val_total
            best_val_mse = val_mse
            best_val_done_acc = done_acc
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    assert best_state is not None
    net.load_state_dict(best_state)
    export_numpy_weights(net, obs_mean, obs_std, args.obs_dim, Path(args.out_npz))

    # Exact PyTorch-CPU-float32 vs Pure-NumPy-float64 parity check (zero TF32 confound!)
    net_cpu = net.cpu().eval()
    with torch.no_grad():
        seq_raw = val_eps[0][0][:40]
        seq_n = np.clip((seq_raw - obs_mean) / obs_std, -6.0, 6.0)
        p_t, d_t = net_cpu(torch.from_numpy(seq_n[None, :, :]))
        p_t_np = p_t[0].numpy().astype(np.float64)
        d_t_np = d_t[0].numpy().astype(np.float64)

    w = np.load(str(args.out_npz))
    H = int(args.hidden)
    h0 = np.zeros(H, dtype=np.float64)
    h1 = np.zeros(H, dtype=np.float64)
    p_np, d_np = [], []
    for t in range(len(seq_raw)):
        xn = np.clip((seq_raw[t].astype(np.float64) - w["obs_mean"]) / w["obs_std"], -6.0, 6.0)
        # Layer 0
        gi0 = w["w_ih_l0"] @ xn + w["b_ih_l0"]
        gh0 = w["w_hh_l0"] @ h0 + w["b_hh_l0"]
        r0 = 1.0 / (1.0 + np.exp(-np.clip(gi0[0:H] + gh0[0:H], -20.0, 20.0)))
        z0 = 1.0 / (1.0 + np.exp(-np.clip(gi0[H:2 * H] + gh0[H:2 * H], -20.0, 20.0)))
        n0 = np.tanh(gi0[2 * H:3 * H] + r0 * gh0[2 * H:3 * H])
        h0 = (1.0 - z0) * n0 + z0 * h0
        # Layer 1
        gi1 = w["w_ih_l1"] @ h0 + w["b_ih_l1"]
        gh1 = w["w_hh_l1"] @ h1 + w["b_hh_l1"]
        r1 = 1.0 / (1.0 + np.exp(-np.clip(gi1[0:H] + gh1[0:H], -20.0, 20.0)))
        z1 = 1.0 / (1.0 + np.exp(-np.clip(gi1[H:2 * H] + gh1[H:2 * H], -20.0, 20.0)))
        n1 = np.tanh(gi1[2 * H:3 * H] + r1 * gh1[2 * H:3 * H])
        h1 = (1.0 - z1) * n1 + z1 * h1
        mu1 = float(np.mean(h1))
        v1 = float(np.mean((h1 - mu1) ** 2))
        ho = ((h1 - mu1) / np.sqrt(v1 + 1e-5)) * w["ln_w"] + w["ln_b"]
        ho = ho / (1.0 + np.exp(-np.clip(ho, -20.0, 20.0)))
        fc = w["fc1_w"] @ ho + w["fc1_b"]
        mu2 = float(np.mean(fc))
        v2 = float(np.mean((fc - mu2) ** 2))
        h2 = ((fc - mu2) / np.sqrt(v2 + 1e-5)) * w["ln2_w"] + w["ln2_b"]
        ho = ho + h2 / (1.0 + np.exp(-np.clip(h2, -20.0, 20.0)))
        p_np.append(w["act_w"] @ ho + w["act_b"])
        d_np.append(float((w["done_w"] @ ho + w["done_b"])[0]))
    parity_act = float(np.max(np.abs(np.array(p_np) - p_t_np)))
    parity_done = float(np.max(np.abs(np.array(d_np) - d_t_np)))

    peak_vram_gib = (
        float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 3)
        if device.type == "cuda" else 0.0
    )
    summary = {
        "arch": f"TwoLayer_GRU_{args.hidden}_Cut3_Obs{args.obs_dim}_CalibratedDone",
        "obs_dim": int(args.obs_dim),
        "device": str(device),
        "gpu_name": (torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"),
        "param_count": param_count,
        "total_episodes": int(len(eps_x)),
        "train_episodes": int(len(trn_eps)),
        "val_episodes": int(len(val_eps)),
        "val_ltr_count": len(val_ltr_ids),
        "val_rtl_count": len(val_rtl_ids),
        "total_samples": int(len(X_all)),
        "epochs": int(args.epochs),
        "best_epoch": int(best_epoch),
        "best_val_mse": round(best_val_mse, 6),
        "best_val_done_acc": round(best_val_done_acc, 5),
        "torch_cpu_vs_numpy_act_max_diff": round(parity_act, 9),
        "torch_cpu_vs_numpy_done_max_diff": round(parity_done, 9),
        "peak_cuda_allocated_GiB": round(peak_vram_gib, 4),
        "out_npz": str(args.out_npz),
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[AX1-CUDA-2LGRU-TRAIN] {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
