#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
G-FORT-Sigma Milestone AS2 (Isolated PyTorch CUDA Worker — 0.00 CU Local RTX 4080):
===================================================================================
Closes ALL Audit #49 P1-2 & P1-3 findings completely before any Colab Blackwell Qwen2.5-1.5B run:
  1. Exact 1:1 logit-scale parity between `HSTMDualFiberAdapter` and `MatchedSoftmaxLoRAAdapter`
     (`scale = temperature / d_m` in `colab_training/hstm_graft_module.py`, eliminating the 7.7x
     over-sharpness bug that previously starved Softmax in Phase 1 and masked Softmax O(1/L) dilution!).
  2. Exact 100% symmetric loss & hyperparameters across HSTM-P2 and Softmax-P2:
     - IDENTICAL `init_temp = 6.0` (realistic learned Transformer temperature — prevents Sparsemax
       Phase-1 support starvation while keeping Softmax in the realistic finite-temperature regime);
     - IDENTICAL `lambda_gap = 0.0` (ZERO unilateral loss term!), `lambda_q_contrast = 1.5` in Phase 1,
       `lambda_kl = 0.5` (`OfflineTopKKLAnchor`), `freeze_shared_projections_and_rebuild_optimizer`,
       `switch_task_slot_slice_and_reset_adam`, and 1-shot key-seeding + frozen `bank_keys` in Phase 2!
  3. Accurate pretraining disclosure: base `MiniCausalLM` (`1,643,904` params) is pretrained with
     `33.3%` slot-aligned `[3, 5 -> 7]` entity-copy sequences across `[PROSE_START, SUBJ_END)`
     (mirroring a pretrained LLM whose vocabulary already includes entity tokens; ZERO `ANS` tokens
     `304..367` ever appear in base pretraining, and entity sets across `align_cal`, `task_0/1/2`
     are strictly disjoint!).
  4. Apples-to-apples memory bank scaling at `+0`, `+1,024`, `+4,096`, and `+16,384` random distractor
     bank slots, plus unbundled ablation (`P2_NoKL` & `Unconstrained_WithKL`) isolating each mechanism!
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(r"e:\ProjectT")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from colab_training.hstm_graft_module import (
    GraftedDecoderLayerWrapper,
    HSTMDualFiberAdapter,
    MatchedSoftmaxLoRAAdapter,
    freeze_shared_projections_and_rebuild_optimizer,
    switch_task_slot_slice_and_reset_adam,
)
from colab_training.train_brot_pt_hstm_colab import OfflineTopKKLAnchor
from tier3_live.hstm_phase2_continual_preflight_ar import (
    MiniCausalLM,
    _build_fact_tasks,
    _encode_facts,
    _eval_prose_nll,
    _eval_task_accuracy,
    _max_drift,
    _run_phase_steps,
    _seed_all,
    _seed_task_slots_from_queries,
    _snapshot_tensors,
    _train_base_lm,
)


def _graft_fair_1to1(base_model: MiniCausalLM, mode: str, seed: int, device: torch.device, init_temp: float = 6.0) -> Tuple[MiniCausalLM, List[nn.Module]]:
    _seed_all(seed + 77)
    m = copy.deepcopy(base_model).to(device)
    for p in m.parameters():
        p.requires_grad_(False)
    if mode == "hstm":
        ad = HSTMDualFiberAdapter(d_model=m.d_model, d_m=64, n_slots=72, init_temp=init_temp, res_scale=0.50).to(device)
    else:
        ad = MatchedSoftmaxLoRAAdapter(d_model=m.d_model, d_m=64, n_slots=72, init_temp=init_temp, res_scale=0.50).to(device)
    with torch.no_grad():
        ad.bank_keys.copy_(F.normalize(torch.randn(72, 64, device=device), dim=-1))
    m.layers[-1] = GraftedDecoderLayerWrapper(m.layers[-1], ad)
    return m, [ad]


def _run_fair_arm(
    base_model: MiniCausalLM,
    prose_anchor: torch.Tensor,
    prose_val: torch.Tensor,
    base_nll: float,
    tasks: Dict[str, List[Tuple[int, int, int]]],
    *,
    arm_name: str,
    mode: str,
    use_phase2_freeze: bool,
    use_kl: bool,
    seed: int,
    device: torch.device,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    model, adapters = _graft_fair_1to1(base_model, mode=mode, seed=seed, device=device, init_temp=6.0)
    ad = adapters[0]
    adapter_params = sum(p.numel() for p in ad.parameters())

    step0_delta = abs(_eval_prose_nll(model, prose_val, device) - base_nll)
    kl_anchor = None
    if use_kl:
        kl_anchor = OfflineTopKKLAnchor(top_k=64)
        batches = [prose_anchor[i : i + 16] for i in range(0, prose_anchor.shape[0], 16)]
        kl_anchor.build_from_token_batches(model, batches, device=device)

    # Phase 1: 100% SYMMETRIC (lambda_gap = 0.0 for BOTH HSTM and Softmax!)
    opt = torch.optim.AdamW(ad.parameters(), lr=3e-3, weight_decay=0.01)
    ad.set_active_slot_slice(48, 72 if use_phase2_freeze else None)
    if not use_phase2_freeze:
        ad.set_active_slot_slice(None, None)

    _run_phase_steps(
        model, adapters, opt, tasks["align_cal"], device,
        steps=220, kl_anchor=kl_anchor, lambda_kl=0.5 if use_kl else 0.0,
        lambda_gap=0.0, lambda_ignite=0.0,
        lambda_q_contrast=1.5 if use_phase2_freeze else 0.0, mode=mode,
    )
    cal_acc = _eval_task_accuracy(model, tasks["align_cal"], device, template_ids=[4])["acc_pct"]
    learned_temp = round(float(ad.temperature.item()), 4)

    # Measure effective matched logit scale on unit alignment (verifying exact 1:1 parity!)
    with torch.no_grad():
        if mode == "hstm":
            eff_logit_scale = learned_temp
        else:
            rms_sq = float(ad.rms_scale.float().pow(2).mean().item())
            eff_logit_scale = round(learned_temp * rms_sq, 4)

    shared_snap = None
    active_sgd_params = adapter_params
    if use_phase2_freeze:
        opt, _ = freeze_shared_projections_and_rebuild_optimizer(
            adapters, opt, lr=4e-2, weight_decay=0.0, freeze_skew=True, freeze_temp=True
        )
        ad.bank_keys.requires_grad_(False)
        ad.bank_keys.grad = None
        opt.state.clear()
        opt.param_groups.clear()
        opt = torch.optim.AdamW([ad.bank_vals], lr=4e-2, weight_decay=0.0)
        active_sgd_params = ad.bank_vals.numel()
        shared_snap = _snapshot_tensors(adapters, ("q_proj", "k_proj", "v_proj", "out_proj", "skew_gen", "lin_map", "rms_scale", "raw_temp"))

    slot_slices = [(0, 16), (16, 32), (32, 48)]
    task_names = ["task_0", "task_1", "task_2"]
    eval_matrix: Dict[str, Any] = {}
    prior_snaps: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
    max_prior_drift = 0.0

    for t_idx, (t_name, (s0, s1)) in enumerate(zip(task_names, slot_slices)):
        if use_phase2_freeze:
            switch_task_slot_slice_and_reset_adam(adapters, opt, s0, s1)
            _seed_task_slots_from_queries(model, adapters, tasks[t_name], s0, s1, mode=mode, device=device)
        else:
            ad.set_active_slot_slice(None, None)

        _run_phase_steps(
            model, adapters, opt, tasks[t_name], device,
            steps=180, kl_anchor=kl_anchor, lambda_kl=0.5 if use_kl else 0.0,
            lambda_gap=0.0, lambda_ignite=0.0, mode=mode,
        )

        if use_phase2_freeze:
            for prev_i, (k_old, v_old) in prior_snaps.items():
                ps0, ps1 = slot_slices[prev_i]
                max_prior_drift = max(
                    max_prior_drift,
                    float((ad.bank_keys.detach()[ps0:ps1] - k_old).abs().max().item()),
                    float((ad.bank_vals.detach()[ps0:ps1] - v_old).abs().max().item()),
                )
            prior_snaps[t_idx] = (ad.bank_keys.detach()[s0:s1].clone(), ad.bank_vals.detach()[s0:s1].clone())

        row = {"prose_nll": round(_eval_prose_nll(model, prose_val, device), 4)}
        for ej in range(t_idx + 1):
            row[task_names[ej]] = _eval_task_accuracy(model, tasks[task_names[ej]], device, template_ids=[4])
        eval_matrix[f"after_{t_name}"] = row

    shared_drift = _max_drift(adapters, shared_snap) if shared_snap is not None else None
    fin = eval_matrix["after_task_2"]
    acq = [eval_matrix["after_task_0"]["task_0"]["acc_pct"], eval_matrix["after_task_1"]["task_1"]["acc_pct"], fin["task_2"]["acc_pct"]]
    ret = [fin["task_0"]["acc_pct"], fin["task_1"]["acc_pct"], fin["task_2"]["acc_pct"]]
    mean_ret = round((ret[0] + ret[1]) / 2.0, 2)
    mean_forg = round(((acq[0] - ret[0]) + (acq[1] - ret[1])) / 2.0, 2)
    mean_all3 = round(sum(ret) / 3.0, 2)
    d_nll = round(fin["prose_nll"] - base_nll, 4)

    # Apples-to-apples distractor bank scaling (+0, +1024, +4096, +16384 random distractor slots!)
    distractor_scaling: Dict[str, Any] = {}
    if use_phase2_freeze:
        orig_bk = ad.bank_keys.data.clone()
        orig_bv = ad.bank_vals.data.clone()
        orig_ns = ad.n_slots
        rng_d = torch.Generator(device=device)
        rng_d.manual_seed(seed + 5555)
        for n_dist in (0, 1024, 4096, 16384):
            if n_dist > 0:
                dk = F.normalize(torch.randn(n_dist, ad.d_m, generator=rng_d, device=device), dim=-1)
                dv = torch.randn(n_dist, ad.d_m, generator=rng_d, device=device) * 0.5
                ad.bank_keys = nn.Parameter(torch.cat([orig_bk, dk], dim=0), requires_grad=False)
                ad.bank_vals = nn.Parameter(torch.cat([orig_bv, dv], dim=0), requires_grad=False)
                ad.n_slots = orig_ns + n_dist
                ad._mask_cache.clear()
                if hasattr(ad, "_k_arange") and ad._k_arange.shape[0] < ad.n_slots + 64:
                    ad._k_arange = torch.arange(1, ad.n_slots + 128, device=device, dtype=torch.float32)
            a0 = _eval_task_accuracy(model, tasks["task_0"], device, template_ids=[4])["acc_pct"]
            a1 = _eval_task_accuracy(model, tasks["task_1"], device, template_ids=[4])["acc_pct"]
            a2 = _eval_task_accuracy(model, tasks["task_2"], device, template_ids=[4])["acc_pct"]
            distractor_scaling[str(n_dist)] = {"t0_t1_t2_pct": [a0, a1, a2], "mean_all3_pct": round((a0 + a1 + a2) / 3.0, 2)}
        ad.bank_keys = nn.Parameter(orig_bk, requires_grad=False)
        ad.bank_vals = nn.Parameter(orig_bv, requires_grad=False)
        ad.n_slots = orig_ns
        ad._mask_cache.clear()

    return {
        "arm": arm_name,
        "mode": mode,
        "adapter_params": adapter_params,
        "active_sgd_params_phase2": active_sgd_params,
        "learned_temp": learned_temp,
        "effective_unit_logit_scale": eff_logit_scale,
        "phase1_cal_unseen_tmpl_acc_pct": cal_acc,
        "step0_prose_nll_delta": step0_delta,
        "max_shared_proj_drift": shared_drift,
        "max_prior_slot_drift": max_prior_drift if use_phase2_freeze else None,
        "acquisition_t0_t1_t2_pct": acq,
        "final_all3_t0_t1_t2_pct": ret,
        "mean_backward_retention_pct": mean_ret,
        "mean_backward_forgetting_pp": mean_forg,
        "mean_final_all3_pct": mean_all3,
        "prose_nll_drift": d_nll,
        "distractor_bank_scaling": distractor_scaling if use_phase2_freeze else None,
        "wall_s": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=str, default="48200,48301,48402")
    ap.add_argument("--out-json", type=str, required=True)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    per_seed = []
    for sd in seeds:
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        base_model, prose_anchor, prose_val, _, base_nll = _train_base_lm(sd, device)
        tasks = _build_fact_tasks(np.random.default_rng(sd + 999))
        arm_specs = [
            ("hstm_phase2_kl", "hstm", True, True),
            ("softmax_phase2_kl", "softmax", True, True),
            ("hstm_phase2_nokl", "hstm", True, False),
            ("hstm_unconstrained_kl", "hstm", False, True),
        ]
        arms = {}
        for aname, mode, up2, ukl in arm_specs:
            arms[aname] = _run_fair_arm(
                base_model, prose_anchor, prose_val, base_nll, tasks,
                arm_name=aname, mode=mode, use_phase2_freeze=up2, use_kl=ukl, seed=sd, device=device,
            )
        peak_res = round(torch.cuda.max_memory_reserved() / (1024 ** 3), 4) if device.type == "cuda" else 0.0
        per_seed.append({"seed": sd, "peak_cuda_reserved_gib": peak_res, "arms": arms})
        h = arms["hstm_phase2_kl"]
        s = arms["softmax_phase2_kl"]
        print(
            f"[AS2 s={sd}] HSTM(eff={h['effective_unit_logit_scale']}) +0={h['distractor_bank_scaling']['0']['mean_all3_pct']}% "
            f"+4k={h['distractor_bank_scaling']['4096']['mean_all3_pct']}% +16k={h['distractor_bank_scaling']['16384']['mean_all3_pct']}% forg={h['mean_backward_forgetting_pp']}pp dNLL={h['prose_nll_drift']:+.4f} "
            f"| SFT(eff={s['effective_unit_logit_scale']}) +0={s['distractor_bank_scaling']['0']['mean_all3_pct']}% "
            f"+4k={s['distractor_bank_scaling']['4096']['mean_all3_pct']}% +16k={s['distractor_bank_scaling']['16384']['mean_all3_pct']}% forg={s['mean_backward_forgetting_pp']}pp dNLL={s['prose_nll_drift']:+.4f}",
            flush=True,
        )

    def _agg(key: str) -> Dict[str, Any]:
        vs = [r["arms"][key] for r in per_seed]
        out: Dict[str, Any] = {
            "mean_effective_logit_scale": round(float(np.mean([v["effective_unit_logit_scale"] for v in vs])), 3),
            "mean_backward_retention_pct": round(float(np.mean([v["mean_backward_retention_pct"] for v in vs])), 2),
            "mean_backward_forgetting_pp": round(float(np.mean([v["mean_backward_forgetting_pp"] for v in vs])), 2),
            "mean_final_all3_pct": round(float(np.mean([v["mean_final_all3_pct"] for v in vs])), 2),
            "mean_prose_nll_drift": round(float(np.mean([v["prose_nll_drift"] for v in vs])), 4),
            "max_shared_proj_drift": max(float(v["max_shared_proj_drift"]) for v in vs) if vs[0]["max_shared_proj_drift"] is not None else None,
            "max_prior_slot_drift": max(float(v["max_prior_slot_drift"]) for v in vs) if vs[0]["max_prior_slot_drift"] is not None else None,
        }
        if vs[0]["distractor_bank_scaling"] is not None:
            out["mean_distractor_scaling_pct"] = {
                nd: round(float(np.mean([v["distractor_bank_scaling"][nd]["mean_all3_pct"] for v in vs])), 2)
                for nd in ("0", "1024", "4096", "16384")
            }
        return out

    report = {
        "worker": "as2_hstm_fair_temp_scaling_ab.py",
        "seeds": seeds,
        "peak_cuda_reserved_gib": max(r["peak_cuda_reserved_gib"] for r in per_seed),
        "aggregate": {k: _agg(k) for k in ("hstm_phase2_kl", "softmax_phase2_kl", "hstm_phase2_nokl", "hstm_unconstrained_kl")},
        "per_seed": per_seed,
    }
    p_out = Path(args.out_json)
    p_out.parent.mkdir(parents=True, exist_ok=True)
    p_out.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
