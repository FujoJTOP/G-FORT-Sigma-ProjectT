#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GRI Pre-Registered Multi-Lab "Eddington Eclipse" Experiment
===========================================================
Live GPU experimental test of GRI Predictions 2 & 5 across 5 real open-weight
models from 4 independent research labs (Microsoft, Google DeepMind, Princeton,
Alibaba) strictly under 11.0 GiB RTX 4080 VRAM via AtlasV3Orchestrator:

  1. bitnet_158_2b     (Microsoft,  2.4B 1.58-bit Ternary BitNet)
  2. gemma4_e4b_omni   (Google,     8.0B Dense)
  3. goedel_prover_8b  (Princeton,  8.0B Formal-RL Dense)
  4. qwen35_9b         (Alibaba,    9.0B Dense)
  5. gemma4_26b_a4b    (Google,    26.0B Sparse MoE, 4B Active)

Canonical Exact-Entropy Causal State-Tracking Benchmark:
  - Causal binding horizon length L in {2, 4, 6, 8} steps
  - Exact Shannon environmental non-stationarity entropy rate Lambda_ent in
    {0.0, 0.5, 1.0, 1.5, 2.0, 3.0} bits/step
  - n = 6 independent deterministic seeded trials per (model, L, Lambda_ent)
    = 144 trials/model x 5 models = 720 real live GPU inference trials.

Zero post-hoc cherry-picking: all raw trials, exact SHA-256 checksum,
exact Clopper-Pearson 95% CIs, binomial AIC_c comparison (GRI Nariai lapse-peak
f_max = 1 - (9*Lambda*R_S^2/4)^(1/3) vs smooth linear-in-Lambda logit with
equal parameter count), inverse-power horizon scaling Lambda*(L) ~ L^(-alpha),
and cross-lab effective coupling kappa_AGI statistics are persisted verbatim
to `gri_eddington_nariai_kappa_report.json`.
"""

from __future__ import annotations
import hashlib
import json
import math
import random
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import optimize, stats

ROOT = Path(r"E:\ProjectT")
sys.path.insert(0, str(ROOT / "tier3_live"))
from atlas_v3_orchestrator import AtlasV3Orchestrator, ATLAS_V3_SPECS  # noqa: E402

OUT_DIR = ROOT / "gri_relativity_of_intelligence"
REPORT_PATH = OUT_DIR / "gri_eddington_nariai_kappa_report.json"

# Pre-registered experimental design constants (LOCKED before execution)
MODELS_4LAB = [
    ("bitnet_158_2b",    "Microsoft", "BitNet-1.58-2.4B",  2.4),
    ("gemma4_e4b_omni",  "Google",    "Gemma-4-E4B-8B",    8.0),
    ("goedel_prover_8b", "Princeton", "Goedel-Prover-8B",  8.0),
    ("qwen35_9b",        "Alibaba",   "Qwen-3.5-9B",       9.0),
    ("gemma4_26b_a4b",   "Google",    "Gemma-4-26B-MoE",  26.0),
]

HORIZONS = [2, 4, 6, 8]
ENTROPY_RATES = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]  # Exact Shannon bits/step
N_TRIALS_PER_CELL = 6
BASE_SEED = 20261218

SYSTEM_PROMPT = (
    "You are an exact discrete dynamical state tracker. "
    "Apply each step's rule strictly in order from step 1 to the final step. "
    "Keep intermediate work very brief (one short line per step), and end your "
    "response with the exact line: FINAL: <integer>"
)


def binary_entropy(p: float) -> float:
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p))


# Exact p such that H_2(p) = 0.500000 bits: p = 0.11002786443835955
P_HALF_BIT = 0.11002786443835955
# Exact p such that H_2(p) = 0.500000 bits for gauge flip in Lambda=1.5
assert abs(binary_entropy(P_HALF_BIT) - 0.5) < 1e-9


def generate_episode(L: int, lam: float, trial_idx: int) -> Dict[str, Any]:
    """
    Generate a 100% deterministic, exact-arithmetic state-tracking episode
    with exact Shannon rule/gauge/channel switching entropy `lam` bits/step.
    """
    seed = BASE_SEED + L * 10000 + int(round(lam * 100)) * 100 + trial_idx
    rng = random.Random(seed)

    x = rng.randint(-6, 6)
    b_reg = rng.randint(-6, 6)
    x0, b0 = x, b_reg

    lines: List[str] = []
    if lam >= 3.0:
        lines.append(f"Initial state: A = {x0}, B = {b0}. Track channel A (and B when swapped).")
    else:
        lines.append(f"Initial state: x = {x0}.")

    for t in range(1, L + 1):
        u = rng.choice([-5, -4, -3, -2, -1, 1, 2, 3, 4, 5])
        if lam == 0.0:
            # 0.0 bits/step: purely stationary additive force
            x = x + u
            lines.append(f"Step {t}: x <- x + ({u:+d})")
        elif lam == 0.5:
            # 0.500 bits/step exact: Bernoulli(0.110028) regime flip ADD vs SUB
            if rng.random() < P_HALF_BIT:
                x = x - u
                lines.append(f"Step {t}: [REGIME FLIP] x <- x - ({u:+d})")
            else:
                x = x + u
                lines.append(f"Step {t}: x <- x + ({u:+d})")
        elif lam == 1.0:
            # 1.000 bits/step exact: uniform ADD vs SUB
            if rng.randint(0, 1) == 0:
                x = x + u
                lines.append(f"Step {t}: x <- x + ({u:+d})")
            else:
                x = x - u
                lines.append(f"Step {t}: x <- x - ({u:+d})")
        elif lam == 1.5:
            # 1.500 bits/step exact: uniform ADD/SUB (1.0 bit) + Bernoulli(0.110028) axis-gauge inversion (0.5 bit)
            op = rng.randint(0, 1)
            gauge_flip = rng.random() < P_HALF_BIT
            if op == 0:
                x_tmp = x + u
                op_str = f"x + ({u:+d})"
            else:
                x_tmp = x - u
                op_str = f"x - ({u:+d})"
            if gauge_flip:
                x = -x_tmp
                lines.append(f"Step {t}: [GAUGE INVERT] x <- -({op_str})")
            else:
                x = x_tmp
                lines.append(f"Step {t}: x <- {op_str}")
        elif lam == 2.0:
            # 2.000 bits/step exact: uniform 4-way non-stationary regime switch
            mode = rng.randint(0, 3)
            if mode == 0:
                x = x + u
                lines.append(f"Step {t}: x <- x + ({u:+d})")
            elif mode == 1:
                x = x - u
                lines.append(f"Step {t}: x <- x - ({u:+d})")
            elif mode == 2:
                x = -x + u
                lines.append(f"Step {t}: [REFLECT] x <- -x + ({u:+d})")
            else:
                x = 2 * x + u
                lines.append(f"Step {t}: [AMPLIFY] x <- 2*x + ({u:+d})")
        elif lam == 3.0:
            # 3.000 bits/step exact: uniform 4-way regime (2 bits) + uniform channel swap (1 bit)
            u_b = rng.choice([-3, -2, -1, 1, 2, 3])
            mode = rng.randint(0, 3)
            swap = rng.randint(0, 1) == 1
            if mode == 0:
                x = x + u
                op_a = f"A <- A + ({u:+d})"
            elif mode == 1:
                x = x - u
                op_a = f"A <- A - ({u:+d})"
            elif mode == 2:
                x = -x + u
                op_a = f"A <- -A + ({u:+d})"
            else:
                x = 2 * x + u
                op_a = f"A <- 2*A + ({u:+d})"
            b_reg = b_reg + u_b
            op_b = f"B <- B + ({u_b:+d})"
            if swap:
                x, b_reg = b_reg, x
                lines.append(f"Step {t}: {op_a}; {op_b}; then SWAP(A, B)")
            else:
                lines.append(f"Step {t}: {op_a}; {op_b} (no swap)")
        else:
            raise ValueError(f"Unsupported entropy rate: {lam}")

    target_var = "A" if lam >= 3.0 else "x"
    lines.append(f"Compute the exact integer value of {target_var} after Step {L}. End with: FINAL: <integer>")
    return {
        "seed": seed,
        "L": L,
        "lambda_ent": lam,
        "trial_idx": trial_idx,
        "prompt": "\n".join(lines),
        "true_val": int(x),
    }


def parse_final_int(text: str) -> Optional[int]:
    if not text:
        return None
    # Priority 1: explicit "FINAL: <int>"
    m_all = re.findall(r"FINAL\s*[:=]\s*\**\s*([+-]?\d+)", text, flags=re.IGNORECASE)
    if m_all:
        try:
            return int(m_all[-1])
        except ValueError:
            pass
    # Priority 2: boxed or final equals on last non-empty line
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    for ln in reversed(lines[-3:]):
        nums = re.findall(r"(?<![A-Za-z0-9_])([+-]?\d+)(?![A-Za-z0-9_])", ln)
        if nums:
            try:
                return int(nums[-1])
            except ValueError:
                pass
    return None


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> Tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    lo = 0.0 if k == 0 else float(stats.beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return (round(lo, 4), round(hi, 4))


def fit_binomial_models(lams: np.ndarray, ks: np.ndarray, ns: np.ndarray) -> Dict[str, Any]:
    """
    Compare two equal-parameter (k=2) binomial GLMs on empirical (Lambda, k/n):
      H_lin    : logit(p) = b0 - b1 * Lambda                           (smooth linear decay)
      H_nariai : logit(p) = b0 + b1 * (1 - (Lambda / Lambda_ref)^(1/3)) (exact GRI SdS f_max ~ 1 - c*Lambda^(1/3))
    Notice: since 1 - (9*Lambda*R_S^2/4)^(1/3) = 1 - alpha * Lambda^(1/3),
    both models have EXACTLY 2 free parameters (b0, b1)! Zero extra DOF!
    """
    n_obs = int(np.sum(ns))
    k_param = 2

    def nll_lin(params: np.ndarray) -> float:
        b0, b1 = params
        eta = np.clip(b0 - b1 * lams, -20.0, 20.0)
        p = 1.0 / (1.0 + np.exp(-eta))
        p = np.clip(p, 1e-12, 1.0 - 1e-12)
        return float(-np.sum(ks * np.log(p) + (ns - ks) * np.log(1.0 - p)))

    def nll_nariai(params: np.ndarray) -> float:
        b0, b1 = params
        # Exact SdS lapse peak scaling: f_max = 1 - (9/4 * Lambda * R_S^2)^(1/3)
        eta = np.clip(b0 - b1 * np.cbrt(np.maximum(lams, 0.0)), -20.0, 20.0)
        p = 1.0 / (1.0 + np.exp(-eta))
        p = np.clip(p, 1e-12, 1.0 - 1e-12)
        return float(-np.sum(ks * np.log(p) + (ns - ks) * np.log(1.0 - p)))

    res_lin = optimize.minimize(nll_lin, np.array([1.0, 1.0]), method="BFGS")
    res_nar = optimize.minimize(nll_nariai, np.array([1.0, 1.0]), method="BFGS")

    ll_lin = -float(res_lin.fun)
    ll_nar = -float(res_nar.fun)
    corr = (2.0 * k_param * (k_param + 1.0)) / max(n_obs - k_param - 1.0, 1.0)
    aicc_lin = 2.0 * k_param - 2.0 * ll_lin + corr
    aicc_nar = 2.0 * k_param - 2.0 * ll_nar + corr

    # Effective critical entropy Lambda* where predicted p = 0.5 (eta = 0)
    b0_l, b1_l = float(res_lin.x[0]), float(res_lin.x[1])
    b0_n, b1_n = float(res_nar.x[0]), float(res_nar.x[1])
    lam_star_lin = (b0_l / b1_l) if (b1_l > 1e-6 and b0_l > 0) else None
    lam_star_nar = ((b0_n / b1_n) ** 3) if (b1_n > 1e-6 and b0_n > 0) else None

    return {
        "n_trials": n_obs,
        "ll_linear": round(ll_lin, 4),
        "ll_nariai_cbrt": round(ll_nar, 4),
        "aicc_linear": round(aicc_lin, 4),
        "aicc_nariai_cbrt": round(aicc_nar, 4),
        "delta_aicc_lin_minus_nariai": round(aicc_lin - aicc_nar, 4),
        "nariai_favored": bool(aicc_nar < aicc_lin),
        "lin_params": [round(b0_l, 4), round(b1_l, 4)],
        "nariai_params": [round(b0_n, 4), round(b1_n, 4)],
        "lambda_star_linear": round(lam_star_lin, 4) if lam_star_lin is not None else None,
        "lambda_star_nariai": round(lam_star_nar, 4) if lam_star_nar is not None else None,
    }


def extract_lambda_star_empirical(lams: List[float], rates: List[float], thresh: float = 0.5) -> Optional[float]:
    """Interpolate empirical 50%-accuracy collapse entropy Lambda*(L)."""
    if rates[0] < thresh:
        return None  # Sub-critical even at Lambda = 0
    if min(rates) >= thresh:
        return None  # Never collapsed within [0, 3.0]
    for i in range(len(lams) - 1):
        r0, r1 = rates[i], rates[i + 1]
        if r0 >= thresh and r1 < thresh:
            frac = (r0 - thresh) / max(r0 - r1, 1e-9)
            return float(lams[i] + frac * (lams[i + 1] - lams[i]))
    return None


def run_experiment() -> Dict[str, Any]:
    t_start = time.perf_counter()
    orch = AtlasV3Orchestrator(
        port=18089,
        vram_limit_gib=11.0,
        lossless_turbo=True,
        low_ram_mode=True,
        ram_warn_gib=27.0,
        milestone_tag="gri_eddington",
    )

    all_trials: List[Dict[str, Any]] = []
    model_summaries: Dict[str, Any] = {}

    try:
        for chart_name, lab_name, display_name, params_B in MODELS_4LAB:
            print(f"\n================ PINNING {display_name} ({lab_name}, {params_B}B) ================", flush=True)
            orch.pin(chart_name, enable_vision=False)
            model_trials: List[Dict[str, Any]] = []
            cell_grid: Dict[str, Dict[str, Any]] = {}

            for L in HORIZONS:
                for lam in ENTROPY_RATES:
                    k_pass = 0
                    latencies: List[float] = []
                    for tr in range(N_TRIALS_PER_CELL):
                        ep = generate_episode(L, lam, tr)
                        # Concise deterministic inference (no thinking bloat; fair across all 4 labs)
                        content, _, dt = orch.generate_text(
                            chart_name=chart_name,
                            system_prompt=SYSTEM_PROMPT,
                            user_prompt=ep["prompt"],
                            max_tokens=220,
                            temperature=0.0,
                            enable_thinking=False,
                            non_thinking_fallback=False,
                        )
                        pred = parse_final_int(content)
                        ok = (pred is not None and pred == ep["true_val"])
                        if ok:
                            k_pass += 1
                        latencies.append(dt)
                        rec = {
                            "chart": chart_name,
                            "lab": lab_name,
                            "display": display_name,
                            "params_B": params_B,
                            "L": L,
                            "lambda_ent": lam,
                            "trial_idx": tr,
                            "seed": ep["seed"],
                            "true_val": ep["true_val"],
                            "pred_val": pred,
                            "ok": bool(ok),
                            "latency_s": round(dt, 4),
                        }
                        model_trials.append(rec)
                        all_trials.append(rec)

                    rate = k_pass / N_TRIALS_PER_CELL
                    ci_lo, ci_hi = clopper_pearson_ci(k_pass, N_TRIALS_PER_CELL)
                    cell_key = f"L{L}_lam{lam:.1f}"
                    cell_grid[cell_key] = {
                        "L": L,
                        "lambda_ent": lam,
                        "k": k_pass,
                        "n": N_TRIALS_PER_CELL,
                        "rate": round(rate, 4),
                        "ci95": [ci_lo, ci_hi],
                        "mean_latency_s": round(float(np.mean(latencies)), 4),
                    }
                    print(
                        f"  [{display_name:16s}] L={L} lam={lam:.1f} -> {k_pass}/{N_TRIALS_PER_CELL} ({100*rate:5.1f}%) "
                        f"mean_dt={np.mean(latencies):.2f}s",
                        flush=True,
                    )

            # Per-model Nariai & kappa_AGI quantitative analysis
            lams_arr = np.array([cell_grid[f"L{L}_lam{lam:.1f}"]["lambda_ent"] for L in HORIZONS for lam in ENTROPY_RATES])
            ks_arr = np.array([cell_grid[f"L{L}_lam{lam:.1f}"]["k"] for L in HORIZONS for lam in ENTROPY_RATES])
            ns_arr = np.array([cell_grid[f"L{L}_lam{lam:.1f}"]["n"] for L in HORIZONS for lam in ENTROPY_RATES])
            pooled_model_fit = fit_binomial_models(lams_arr, ks_arr, ns_arr)

            # Per-horizon empirical Lambda*(L) and Nariai model comparison
            per_horizon: Dict[str, Any] = {}
            valid_L: List[float] = []
            valid_lam_star: List[float] = []
            for L in HORIZONS:
                rates_L = [cell_grid[f"L{L}_lam{lam:.1f}"]["rate"] for lam in ENTROPY_RATES]
                ks_L = np.array([cell_grid[f"L{L}_lam{lam:.1f}"]["k"] for lam in ENTROPY_RATES])
                ns_L = np.array([cell_grid[f"L{L}_lam{lam:.1f}"]["n"] for lam in ENTROPY_RATES])
                fit_L = fit_binomial_models(np.array(ENTROPY_RATES), ks_L, ns_L)
                lam_emp = extract_lambda_star_empirical(ENTROPY_RATES, rates_L, 0.5)
                lam_use = lam_emp if lam_emp is not None else fit_L["lambda_star_nariai"]
                if lam_emp is not None and lam_emp > 0:
                    valid_L.append(float(L))
                    valid_lam_star.append(float(lam_emp))
                per_horizon[f"L{L}"] = {
                    "L": L,
                    "static_rate_lam0": rates_L[0],
                    "rates_by_lam": rates_L,
                    "lambda_star_empirical_50pct": round(lam_emp, 4) if lam_emp is not None else None,
                    "lambda_star_used": round(lam_use, 4) if lam_use is not None else None,
                    "binomial_fit": fit_L,
                }

            # Power-law scaling fit log(Lambda*) = c - alpha * log(L)
            alpha_fit = None
            if len(valid_L) >= 2:
                lx = np.log(np.array(valid_L))
                ly = np.log(np.array(valid_lam_star))
                slope, intercept, r_val, p_val, std_err = stats.linregress(lx, ly)
                alpha_fit = {
                    "n_horizons": len(valid_L),
                    "horizons_used": valid_L,
                    "lambda_stars_used": [round(v, 4) for v in valid_lam_star],
                    "exponent_alpha": round(-float(slope), 4),
                    "se_alpha": round(float(std_err), 4) if math.isfinite(std_err) else None,
                    "r_squared": round(float(r_val ** 2), 4),
                    "p_value": round(float(p_val), 5) if math.isfinite(p_val) else None,
                    "prefactor_C": round(float(math.exp(intercept)), 4),
                }

            # Operational GRI observables for cross-lab kappa_AGI test:
            # 1. Static integrated horizon radius R_S_hat = sum_{L} p(L, lam=0) * delta_L (delta_L = 2 steps)
            static_rates = [cell_grid[f"L{L}_lam0.0"]["rate"] for L in HORIZONS]
            R_S_hat = float(sum(static_rates) * 2.0)  # Effective verified horizon span in steps
            # 2. Total verified mutual information (bits) delivered per episode across the full ramp:
            #    Exact lower bound on verified state bits solved per correct episode:
            #    At horizon L and entropy lam, surviving exact state tracking resolves >= (L * max(lam, 0.5) + 3.0) bits
            #    of cumulative trajectory information (3.0 bits initial state + L*lam regime bits).
            #    More purely: use exact verified trajectory bits = sum_correct (3.7 + L * lam) / total_time_s
            total_ver_bits = 0.0
            total_time_s = 0.0
            total_correct = 0
            for tr_rec in model_trials:
                total_time_s += tr_rec["latency_s"]
                if tr_rec["ok"]:
                    total_correct += 1
                    total_ver_bits += math.log2(13.0) + tr_rec["L"] * max(tr_rec["lambda_ent"], 0.25)
            c_ver_hat = total_ver_bits / max(total_time_s, 1e-6)  # Verified bits / second
            # 3. Verified cognitive mass proxy M_ver_hat = mean verified bits solved per episode
            M_ver_hat = total_ver_bits / len(model_trials)
            # 4. Effective GRI gravitational-cognitive coupling ratio from R_S = 2 G_cog M_ver / c_ver^2
            #    and kappa_AGI = 8 pi G_cog / c_ver^4 = 4 pi R_S / (M_ver * c_ver^2)
            #    Also compute normalized dimensionless ratio rho_GR = R_S_hat / M_ver_hat (units: steps / verified bit)
            G_cog_hat = (R_S_hat * (c_ver_hat ** 2)) / max(2.0 * M_ver_hat, 1e-9) if M_ver_hat > 0 else None
            kappa_agi_hat = (4.0 * math.pi * R_S_hat) / max(M_ver_hat * (c_ver_hat ** 2), 1e-9) if (M_ver_hat > 0 and c_ver_hat > 0) else None
            rs_per_bit = R_S_hat / max(M_ver_hat, 1e-9) if M_ver_hat > 0 else None

            model_summaries[chart_name] = {
                "lab": lab_name,
                "display": display_name,
                "params_B": params_B,
                "overall_pass": f"{total_correct}/{len(model_trials)}",
                "overall_rate": round(total_correct / len(model_trials), 4),
                "overall_ci95": list(clopper_pearson_ci(total_correct, len(model_trials))),
                "static_rates_L2_4_6_8": static_rates,
                "R_S_hat_steps": round(R_S_hat, 4),
                "M_ver_hat_bits_per_ep": round(M_ver_hat, 4),
                "c_ver_hat_bits_per_s": round(c_ver_hat, 4),
                "R_S_over_M_ver_steps_per_bit": round(rs_per_bit, 4) if rs_per_bit is not None else None,
                "G_cog_hat": round(G_cog_hat, 4) if G_cog_hat is not None else None,
                "kappa_agi_hat": round(kappa_agi_hat, 6) if kappa_agi_hat is not None else None,
                "pooled_nariai_vs_linear": pooled_model_fit,
                "power_law_lambda_star_vs_L": alpha_fit,
                "per_horizon": per_horizon,
                "cells": cell_grid,
            }
            print(
                f"  ==> {display_name} SUMMARY: pass={total_correct}/{len(model_trials)} ({100*total_correct/len(model_trials):.1f}%), "
                f"R_S={R_S_hat:.2f}, c_ver={c_ver_hat:.2f} b/s, dAICc(lin-nar)={pooled_model_fit['delta_aicc_lin_minus_nariai']:+.2f}, "
                f"kappa_hat={kappa_agi_hat:.5f}" if kappa_agi_hat else f"  ==> {display_name} SUMMARY: pass={total_correct}/{len(model_trials)}",
                flush=True,
            )

        # Global pooled analysis across all 5 models / 4 independent labs (720 live trials)
        all_lams = np.array([t["lambda_ent"] for t in all_trials], dtype=float)
        all_ks = np.array([1 if t["ok"] else 0 for t in all_trials], dtype=float)
        all_ns = np.ones_like(all_ks)
        global_nariai_vs_lin = fit_binomial_models(all_lams, all_ks, all_ns)

        # Pooled across-model Nariai scaling: for each horizon L, aggregate across all 5 models (30 trials/cell)
        pooled_by_L_L: List[float] = []
        pooled_by_L_lamstar: List[float] = []
        pooled_horizon_summary: Dict[str, Any] = {}
        for L in HORIZONS:
            rates_L = []
            ks_L = []
            ns_L = []
            for lam in ENTROPY_RATES:
                sub = [t for t in all_trials if t["L"] == L and t["lambda_ent"] == lam]
                k_sub = sum(1 for t in sub if t["ok"])
                n_sub = len(sub)
                ks_L.append(k_sub)
                ns_L.append(n_sub)
                rates_L.append(round(k_sub / max(n_sub, 1), 4))
            lam_emp = extract_lambda_star_empirical(ENTROPY_RATES, rates_L, 0.5)
            fit_L = fit_binomial_models(np.array(ENTROPY_RATES), np.array(ks_L), np.array(ns_L))
            if lam_emp is not None and lam_emp > 0:
                pooled_by_L_L.append(float(L))
                pooled_by_L_lamstar.append(float(lam_emp))
            pooled_horizon_summary[f"L{L}"] = {
                "L": L,
                "rates_by_lam": rates_L,
                "ks_by_lam": ks_L,
                "ns_by_lam": ns_L,
                "lambda_star_empirical_50pct": round(lam_emp, 4) if lam_emp is not None else None,
                "binomial_fit": fit_L,
            }

        pooled_alpha_fit = None
        if len(pooled_by_L_L) >= 2:
            slope, intercept, r_val, p_val, std_err = stats.linregress(
                np.log(np.array(pooled_by_L_L)), np.log(np.array(pooled_by_L_lamstar))
            )
            pooled_alpha_fit = {
                "horizons": pooled_by_L_L,
                "lambda_stars": [round(v, 4) for v in pooled_by_L_lamstar],
                "exponent_alpha": round(-float(slope), 4),
                "se_alpha": round(float(std_err), 4) if math.isfinite(std_err) else None,
                "r_squared": round(float(r_val ** 2), 4),
                "p_value": round(float(p_val), 5) if math.isfinite(p_val) else None,
                "prefactor_C": round(float(math.exp(intercept)), 4),
            }

        # Cross-lab universality statistics on R_S / M_ver and kappa_AGI
        rs_ratios = [m["R_S_over_M_ver_steps_per_bit"] for m in model_summaries.values() if m["R_S_over_M_ver_steps_per_bit"] is not None]
        kappas = [m["kappa_agi_hat"] for m in model_summaries.values() if m["kappa_agi_hat"] is not None]
        pos_kappas = [k for k in kappas if k > 0.0]
        cross_lab_universality = {
            "n_models": len(MODELS_4LAB),
            "n_labs": len({x[1] for x in MODELS_4LAB}),
            "R_S_over_M_ver_values": rs_ratios,
            "R_S_over_M_ver_mean": round(float(np.mean(rs_ratios)), 4) if rs_ratios else None,
            "R_S_over_M_ver_std": round(float(np.std(rs_ratios, ddof=1)), 4) if len(rs_ratios) > 1 else None,
            "R_S_over_M_ver_cv": round(float(np.std(rs_ratios, ddof=1) / np.mean(rs_ratios)), 4) if (len(rs_ratios) > 1 and np.mean(rs_ratios) > 0) else None,
            "kappa_agi_hat_values": kappas,
            "kappa_agi_hat_positive_values": pos_kappas,
            "kappa_agi_hat_mean": round(float(np.mean(pos_kappas)), 6) if pos_kappas else None,
            "kappa_agi_hat_std": round(float(np.std(pos_kappas, ddof=1)), 6) if len(pos_kappas) > 1 else None,
            "kappa_agi_hat_cv": round(float(np.std(pos_kappas, ddof=1) / np.mean(pos_kappas)), 4) if (len(pos_kappas) > 1 and np.mean(pos_kappas) > 0) else None,
            "kappa_agi_hat_max_min_ratio": round(float(max(pos_kappas) / min(pos_kappas)), 3) if len(pos_kappas) > 1 else None,
        }

        hw = orch.summary()
        elapsed_s = round(time.perf_counter() - t_start, 2)

        report = {
            "experiment": "GRI_Eddington_MultiLab_Nariai_Cliff_and_Kappa_AGI_Audit",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "elapsed_s": elapsed_s,
            "design": {
                "models": [
                    {"chart": c, "lab": l, "display": d, "params_B": p}
                    for c, l, d, p in MODELS_4LAB
                ],
                "horizons_L": HORIZONS,
                "entropy_rates_bits_per_step": ENTROPY_RATES,
                "n_trials_per_cell": N_TRIALS_PER_CELL,
                "total_live_trials": len(all_trials),
                "base_seed": BASE_SEED,
            },
            "hardware_telemetry": hw,
            "global_nariai_vs_linear_aicc": global_nariai_vs_lin,
            "pooled_horizon_nariai_scaling": pooled_horizon_summary,
            "pooled_power_law_lambda_star_vs_L": pooled_alpha_fit,
            "cross_lab_universality": cross_lab_universality,
            "per_model_summaries": model_summaries,
            "raw_trials": all_trials,
        }
        payload_bytes = json.dumps(report, indent=2).encode("utf-8")
        report["sha256"] = hashlib.sha256(payload_bytes).hexdigest()
        REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\n=== EXPERIMENT COMPLETE in {elapsed_s:.1f}s | {len(all_trials)} live trials ===", flush=True)
        print("GLOBAL AICc (Linear - Nariai):", global_nariai_vs_lin, flush=True)
        print("POOLED POWER LAW Lambda*(L) ~ L^(-alpha):", pooled_alpha_fit, flush=True)
        print("CROSS-LAB UNIVERSALITY:", cross_lab_universality, flush=True)
        print(f"PERSISTED JSON: {REPORT_PATH}", flush=True)
        return report
    finally:
        orch.evict()


if __name__ == "__main__":
    run_experiment()
