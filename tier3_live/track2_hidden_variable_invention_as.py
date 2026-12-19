#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
G-FORT-Sigma Milestone AS1 (Track 2 — Hidden-Variable Scientific Concept Invention Benchmark):
==============================================================================================
Pure NumPy/SciPy (ZERO `torch` imports, `0.00 CU` local CPU) empirical prototype for Track 2:
In all 3 benchmark systems, a crucial physical state/entity variable is COMPLETELY OMITTED from
the observed input table. The algorithm must autonomously invent compact latent concepts strictly
from training observations via MDL (Minimum Description Length) and prove BOTH:
  (a) Strict MDL compression gain (`mdl_invented < mdl_base_primitives` & `< mdl_memorized`);
  (b) Held-out OOD generalization (`OOD R^2 >= 0.985`) where base-primitive-only baselines fail;
  (c) High canonical correlation (`|r| >= 0.98`) between invented latent concepts and the true
      unobserved physical variables (evaluated ONLY post-hoc for scientific audit, NEVER seen
      during discovery!).

Three Systems (3 independent noise seeds `{49200, 49301, 49402}`):
  1. `sys1_hidden_mass_and_charge`: Multi-object dynamics `a = (q_i E - k x - c v) / m_i` where
     both mass `m_i` and charge `q_i` are omitted! Low-rank SVD + MDL invents `k* = 2` latent
     object properties (`1/m_i` and `q_i/m_i`), enabling 2-shot OOD prediction on brand-new unseen
     objects across unseen high-field regimes!
  2. `sys2_hidden_thermal_state`: Softening oscillator `F = -k_0(1 - alpha T(t)) x - c v` where
     internal temperature `T(t)` evolves via unobserved ODE `dT/dt = g u(t)^2 - b T(t)`!
     Causal exponential-accumulator MDL search invents the hidden thermal state `Z_tau(t)` and
     generalizes to an unseen step-pulse drive profile!
  3. `sys3_hidden_perturber_neptune`: Inner planet perturbed by an unobserved outer planet
     ("Neptune")! Spectral residual discovery + inverse-square perturber MDL invents the hidden
     body's `(M_hid, R_hid, omega_hid, phi_0)` on `t in [0, T_tr]` and predicts unseen future-epoch
     perturbation residuals on `t in [T_tr, 2*T_tr]`!
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.optimize import minimize

assert "torch" not in sys.modules, "AS1 must remain strictly zero-torch!"


def _r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2)) + 1e-12
    return 1.0 - ss_res / ss_tot


def _bic_mdl(n: int, ss_res: float, k_params: int) -> float:
    """Two-part Rissanen/BIC MDL proxy (nats): (n/2)*ln(MSE) + (k/2)*ln(n)."""
    mse = max(ss_res / max(1, n), 1e-12)
    return 0.5 * n * math.log(mse) + 0.5 * k_params * math.log(max(2, n))


def _abs_corr(a: np.ndarray, b: np.ndarray) -> float:
    a0 = a - np.mean(a)
    b0 = b - np.mean(b)
    denom = float(np.linalg.norm(a0) * np.linalg.norm(b0))
    if denom < 1e-12:
        return 0.0
    return abs(float(np.dot(a0, b0) / denom))


# =============================================================================
# SYSTEM 1: HIDDEN INERTIAL MASS m_i & CHARGE q_i (Multi-Object Bilinear SVD + MDL)
# =============================================================================

def run_sys1_hidden_mass_charge(seed: int) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    k_true, c_true = 2.4, 0.55
    noise_std = 0.03

    # 12 training objects + 6 brand-new unseen OOD test objects
    n_train_obj, n_ood_obj = 12, 6
    n_obs_per_tr = 40

    def _sample_objects(n_obj: int) -> Tuple[np.ndarray, np.ndarray]:
        masses = rng.uniform(0.5, 3.0, size=n_obj)
        charges = rng.uniform(-2.5, 2.5, size=n_obj)
        return masses, charges

    m_tr, q_tr = _sample_objects(n_train_obj)
    m_ood, q_ood = _sample_objects(n_ood_obj)

    # Training observations: (obj_id, E, x, v) -> a (STRICTLY omitting m_i and q_i!)
    E_tr = rng.uniform(-2.0, 2.0, size=(n_train_obj, n_obs_per_tr))
    x_tr = rng.uniform(-1.5, 1.5, size=(n_train_obj, n_obs_per_tr))
    v_tr = rng.uniform(-1.5, 1.5, size=(n_train_obj, n_obs_per_tr))
    a_tr = (q_tr[:, None] * E_tr - k_true * x_tr - c_true * v_tr) / m_tr[:, None] + rng.normal(0.0, noise_std, size=(n_train_obj, n_obs_per_tr))

    # OOD objects: ONLY 2 noisy calibration probes per unseen object in moderate range,
    # then evaluated on 40 held-out HIGH-FIELD OOD probes (E in [2.5, 5.0], x in [1.8, 3.2])!
    n_cal = 2
    n_eval = 40
    E_cal = rng.uniform(-2.0, 2.0, size=(n_ood_obj, n_cal))
    # Ensure non-degenerate 2-probe design (vary E and x across the 2 probes)
    E_cal[:, 0] = rng.uniform(0.8, 1.8, size=n_ood_obj)
    E_cal[:, 1] = rng.uniform(-1.8, -0.8, size=n_ood_obj)
    x_cal = np.column_stack([rng.uniform(0.8, 1.5, size=n_ood_obj), rng.uniform(0.6, 1.4, size=n_ood_obj)])
    v_cal = rng.uniform(-1.0, 1.0, size=(n_ood_obj, n_cal))
    a_cal = (q_ood[:, None] * E_cal - k_true * x_cal - c_true * v_cal) / m_ood[:, None] + rng.normal(0.0, noise_std, size=(n_ood_obj, n_cal))

    E_ev = rng.uniform(2.5, 5.0, size=(n_ood_obj, n_eval)) * rng.choice([-1.0, 1.0], size=(n_ood_obj, n_eval))
    x_ev = rng.uniform(1.8, 3.2, size=(n_ood_obj, n_eval)) * rng.choice([-1.0, 1.0], size=(n_ood_obj, n_eval))
    v_ev = rng.uniform(-2.5, 2.5, size=(n_ood_obj, n_eval))
    a_ev_true = (q_ood[:, None] * E_ev - k_true * x_ev - c_true * v_ev) / m_ood[:, None]

    # --- Baseline 1: Base Primitives Only (global OLS over [E, x, v], zero latent concepts) ---
    X_tr_flat = np.column_stack([E_tr.ravel(), x_tr.ravel(), v_tr.ravel()])
    y_tr_flat = a_tr.ravel()
    w_glob, *_ = np.linalg.lstsq(X_tr_flat, y_tr_flat, rcond=None)
    ss_glob = float(np.sum((y_tr_flat - X_tr_flat @ w_glob) ** 2))
    mdl_glob = _bic_mdl(len(y_tr_flat), ss_glob, k_params=3)
    X_ev_flat = np.column_stack([E_ev.ravel(), x_ev.ravel(), v_ev.ravel()])
    r2_ood_glob = _r2_score(a_ev_true.ravel(), X_ev_flat @ w_glob)

    # --- Baseline 2: Uncompressed Per-Object Table (independent 3-param OLS per object; underdetermined on 2-shot OOD!) ---
    W_obj = np.zeros((n_train_obj, 3), dtype=np.float64)
    ss_mem = 0.0
    for i in range(n_train_obj):
        Xi = np.column_stack([E_tr[i], x_tr[i], v_tr[i]])
        wi, *_ = np.linalg.lstsq(Xi, a_tr[i], rcond=None)
        W_obj[i] = wi
        ss_mem += float(np.sum((a_tr[i] - Xi @ wi) ** 2))
    mdl_mem = _bic_mdl(len(y_tr_flat), ss_mem, k_params=3 * n_train_obj)
    # On 2-shot OOD objects, 3-param min-norm lstsq is underdetermined (2 eqs, 3 unknowns)!
    preds_mem_ood = []
    for i in range(n_ood_obj):
        Xc = np.column_stack([E_cal[i], x_cal[i], v_cal[i]])
        wi_c, *_ = np.linalg.lstsq(Xc, a_cal[i], rcond=None)
        Xe = np.column_stack([E_ev[i], x_ev[i], v_ev[i]])
        preds_mem_ood.append(Xe @ wi_c)
    r2_ood_mem = _r2_score(a_ev_true.ravel(), np.concatenate(preds_mem_ood))

    # --- Track-2 Latent-Concept Inventor: SVD Rank Selection via MDL over W_obj ---
    # Model: W_obj (N_obj x 3) ~= Z (N_obj x r) @ B (r x 3); params = r*(N_obj + 3 - r)
    U, S, Vt = np.linalg.svd(W_obj, full_matrices=False)
    best_r = 1
    best_mdl = float("inf")
    best_B = None
    best_Z = None
    rank_mdls: Dict[int, float] = {}
    for r in (1, 2, 3):
        B_r = Vt[:r, :]  # (r x 3) universal physical interaction basis!
        Z_r = U[:, :r] * S[:r]  # (N_obj x r) invented latent object concepts!
        W_hat = Z_r @ B_r
        ss_r = 0.0
        for i in range(n_train_obj):
            Xi = np.column_stack([E_tr[i], x_tr[i], v_tr[i]])
            ss_r += float(np.sum((a_tr[i] - Xi @ W_hat[i]) ** 2))
        k_eff = r * (n_train_obj + 3 - r)
        mdl_r = _bic_mdl(len(y_tr_flat), ss_r, k_params=k_eff)
        rank_mdls[r] = round(mdl_r, 2)
        if mdl_r < best_mdl:
            best_mdl = mdl_r
            best_r = r
            best_B = B_r
            best_Z = Z_r

    # Few-shot (2-probe!) latent concept inference on brand-new unseen OOD objects using invented basis B_{k*}!
    preds_lat_ood = []
    Z_ood_inferred = np.zeros((n_ood_obj, best_r), dtype=np.float64)
    for i in range(n_ood_obj):
        Xc = np.column_stack([E_cal[i], x_cal[i], v_cal[i]])
        # Feature matrix in invented latent space: Xc @ B^T (2 x r)
        Phi_c = Xc @ best_B.T
        zi, *_ = np.linalg.lstsq(Phi_c, a_cal[i], rcond=None)
        Z_ood_inferred[i] = zi
        Xe = np.column_stack([E_ev[i], x_ev[i], v_ev[i]])
        preds_lat_ood.append((Xe @ best_B.T) @ zi)
    r2_ood_lat = _r2_score(a_ev_true.ravel(), np.concatenate(preds_lat_ood))

    # Post-hoc scientific audit ONLY: check subspace R^2 of true (1/m_i, q_i/m_i) from invented Z_tr
    inv_m_tr = 1.0 / m_tr
    qm_tr = q_tr / m_tr
    Z_aug = np.column_stack([best_Z, np.ones(n_train_obj)])
    c1, *_ = np.linalg.lstsq(Z_aug, inv_m_tr, rcond=None)
    c2, *_ = np.linalg.lstsq(Z_aug, qm_tr, rcond=None)
    corr_inv_mass = _abs_corr(inv_m_tr, Z_aug @ c1)
    corr_q_over_m = _abs_corr(qm_tr, Z_aug @ c2)

    passed = bool(best_r == 2 and best_mdl < mdl_glob and best_mdl < mdl_mem and r2_ood_lat >= 0.985 and corr_inv_mass >= 0.98 and corr_q_over_m >= 0.98)
    return {
        "system": "sys1_hidden_mass_and_charge",
        "seed": seed,
        "invented_latent_dim": best_r,
        "true_latent_dim": 2,
        "rank_mdls": rank_mdls,
        "mdl_global_base": round(mdl_glob, 2),
        "mdl_per_object_table": round(mdl_mem, 2),
        "mdl_invented_latent": round(best_mdl, 2),
        "ood_r2_global_base": round(r2_ood_glob, 5),
        "ood_r2_per_object_2shot": round(r2_ood_mem, 5),
        "ood_r2_invented_latent_2shot": round(r2_ood_lat, 5),
        "posthoc_latent_corr_inv_mass": round(corr_inv_mass, 5),
        "posthoc_latent_corr_charge_over_mass": round(corr_q_over_m, 5),
        "passed": passed,
    }


# =============================================================================
# SYSTEM 2: HIDDEN INTERNAL THERMAL STATE T(t) (Causal ODE Accumulator Invention)
# =============================================================================

def _simulate_thermal_oscillator(u_drive: np.ndarray, x: np.ndarray, v: np.ndarray, dt: float, rng: np.random.Generator, noise_std: float = 0.03) -> Tuple[np.ndarray, np.ndarray]:
    """Unobserved internal temperature T(t): dT/dt = 0.85 * u^2 - (1/tau_true) * T, tau_true = 2.5 s."""
    tau_true = 2.5
    T = np.zeros_like(u_drive)
    for k in range(1, len(u_drive)):
        T[k] = T[k - 1] + dt * (0.85 * (u_drive[k - 1] ** 2) - T[k - 1] / tau_true)
    # Softening stiffness modulated by hidden temperature T(t): F = -(3.2 - 0.55 * T) * x - 0.4 * v
    F_clean = -(3.2 - 0.55 * T) * x - 0.4 * v
    F_obs = F_clean + rng.normal(0.0, noise_std, size=len(u_drive))
    return F_obs, T


def _causal_ema(sig: np.ndarray, tau: float, dt: float) -> np.ndarray:
    z = np.zeros_like(sig)
    alpha = dt / max(tau, 1e-4)
    decay = math.exp(-alpha)
    for k in range(1, len(sig)):
        z[k] = decay * z[k - 1] + dt * sig[k - 1]
    return z


def run_sys2_hidden_thermal_state(seed: int) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    dt = 0.05
    n_tr, n_te = 400, 300
    t_tr = np.arange(n_tr) * dt
    t_te = np.arange(n_te) * dt

    # Train drive: multi-burst sinusoidal modulation; OOD test drive: unseen square-wave high-amplitude heating bursts!
    u_tr = 1.4 * np.sin(0.55 * t_tr) + 0.7 * np.cos(1.3 * t_tr)
    x_tr = 1.6 * np.sin(3.1 * t_tr)
    v_tr = 1.6 * 3.1 * np.cos(3.1 * t_tr) * 0.25
    F_tr, T_tr = _simulate_thermal_oscillator(u_tr, x_tr, v_tr, dt, rng, noise_std=0.03)

    u_te = np.where((t_te % 6.0) < 3.2, 2.2, 0.0)  # Unseen step-burst heating + cooling regime!
    x_te = 1.9 * np.sin(2.7 * t_te + 0.4)
    v_te = 1.9 * 2.7 * np.cos(2.7 * t_te + 0.4) * 0.25
    F_te_obs, T_te = _simulate_thermal_oscillator(u_te, x_te, v_te, dt, rng, noise_std=0.0)  # clean OOD target

    # --- Baseline: Memoryless Base Primitives [x, v, x*u, x*u^2, u^2] (NO latent state) ---
    Phi_tr_base = np.column_stack([x_tr, v_tr, x_tr * u_tr, x_tr * (u_tr ** 2), u_tr ** 2])
    w_base, *_ = np.linalg.lstsq(Phi_tr_base, F_tr, rcond=None)
    ss_base = float(np.sum((F_tr - Phi_tr_base @ w_base) ** 2))
    mdl_base = _bic_mdl(n_tr, ss_base, k_params=5)
    Phi_te_base = np.column_stack([x_te, v_te, x_te * u_te, x_te * (u_te ** 2), u_te ** 2])
    r2_ood_base = _r2_score(F_te_obs, Phi_te_base @ w_base)

    # --- Track-2 Dynamical Latent-State Inventor: Search causal accumulator source phi(u) & timescale tau via MDL ---
    source_candidates = [
        ("u", lambda u: u),
        ("abs_u", lambda u: np.abs(u)),
        ("u_sq", lambda u: u ** 2),
    ]
    best_mdl = float("inf")
    best_cfg = None
    best_w = None

    for sname, sfn in source_candidates:
        sig_tr = sfn(u_tr)

        def _obj(log_tau_arr: np.ndarray) -> float:
            tau_v = float(np.exp(np.clip(log_tau_arr[0], -2.5, 3.0)))
            z_tr = _causal_ema(sig_tr, tau_v, dt)
            Phi = np.column_stack([x_tr, v_tr, z_tr * x_tr])
            w, *_ = np.linalg.lstsq(Phi, F_tr, rcond=None)
            return float(np.sum((F_tr - Phi @ w) ** 2))

        res = minimize(_obj, x0=np.array([0.0]), method="Nelder-Mead", options={"maxiter": 80})
        tau_opt = float(np.exp(np.clip(res.x[0], -2.5, 3.0)))
        z_tr = _causal_ema(sig_tr, tau_opt, dt)
        Phi = np.column_stack([x_tr, v_tr, z_tr * x_tr])
        w_opt, *_ = np.linalg.lstsq(Phi, F_tr, rcond=None)
        ss_opt = float(np.sum((F_tr - Phi @ w_opt) ** 2))
        # k_params = 4 (3 linear coeffs + 1 invented latent decay constant tau)
        mdl_opt = _bic_mdl(n_tr, ss_opt, k_params=4)
        if mdl_opt < best_mdl:
            best_mdl = mdl_opt
            best_cfg = (sname, sfn, tau_opt)
            best_w = w_opt

    sname, sfn, tau_opt = best_cfg
    z_tr_best = _causal_ema(sfn(u_tr), tau_opt, dt)
    z_te_best = _causal_ema(sfn(u_te), tau_opt, dt)
    Phi_te_inv = np.column_stack([x_te, v_te, z_te_best * x_te])
    r2_ood_inv = _r2_score(F_te_obs, Phi_te_inv @ best_w)
    corr_T_tr = _abs_corr(T_tr, z_tr_best)
    corr_T_te = _abs_corr(T_te, z_te_best)

    passed = bool(best_mdl < mdl_base and r2_ood_inv >= 0.99 and corr_T_te >= 0.99)
    return {
        "system": "sys2_hidden_thermal_state",
        "seed": seed,
        "invented_source_law": sname,
        "invented_tau_s": round(tau_opt, 4),
        "true_tau_s": 2.5,
        "mdl_memoryless_base": round(mdl_base, 2),
        "mdl_invented_latent_state": round(best_mdl, 2),
        "ood_r2_memoryless_base": round(r2_ood_base, 5),
        "ood_r2_invented_latent_state": round(r2_ood_inv, 5),
        "posthoc_corr_hidden_T_train": round(corr_T_tr, 5),
        "posthoc_corr_hidden_T_ood": round(corr_T_te, 5),
        "passed": passed,
    }


# =============================================================================
# SYSTEM 3: HIDDEN OUTER PERTURBER ("NEPTUNE" DISCOVERY FROM ORBITAL RESIDUALS)
# =============================================================================

def run_sys3_hidden_neptune(seed: int) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    # Inner planet orbit (known radius r_in = 1.0, omega_in = 2.1 rad/s), central GM = 4.41
    # Unobserved outer planet ("Neptune"): GM_hid = 1.25, R_hid = 2.35, omega_hid = 0.62, phi0 = 0.85
    GM_sun = 4.41
    r_in, w_in = 1.0, 2.1
    GM_hid_true, R_hid_true, w_hid_true, phi0_true = 1.25, 2.35, 0.62, 0.85
    noise_std = 0.008

    dt = 0.05
    n_tr, n_te = 360, 360  # Train: t in [0, 18 s]; OOD Future Epoch: t in [18, 36 s]!
    t_all = np.arange(n_tr + n_te, dtype=np.float64) * dt
    x_in = r_in * np.cos(w_in * t_all)
    y_in = r_in * np.sin(w_in * t_all)

    # Hidden outer planet trajectory (NEVER given to the agent!)
    x_hid = R_hid_true * np.cos(w_hid_true * t_all + phi0_true)
    y_hid = R_hid_true * np.sin(w_hid_true * t_all + phi0_true)

    dx = x_hid - x_in
    dy = y_hid - y_in
    d_cube = (dx ** 2 + dy ** 2) ** 1.5
    # Observed total 2D acceleration of inner planet: Sun + Hidden Planet
    r_cube = (x_in ** 2 + y_in ** 2) ** 1.5
    ax_clean = -GM_sun * x_in / r_cube + GM_hid_true * dx / d_cube
    ay_clean = -GM_sun * y_in / r_cube + GM_hid_true * dy / d_cube

    ax_obs = ax_clean + rng.normal(0.0, noise_std, size=len(t_all))
    ay_obs = ay_clean + rng.normal(0.0, noise_std, size=len(t_all))

    # Split strictly into training [0:n_tr] and unseen future epoch [n_tr:]
    sl_tr = slice(0, n_tr)
    sl_te = slice(n_tr, n_tr + n_te)

    # --- Baseline: Base Kepler Sun-Only Gravity (fit GM_sun on training window) ---
    ux_tr = -x_in[sl_tr] / r_cube[sl_tr]
    uy_tr = -y_in[sl_tr] / r_cube[sl_tr]
    GM_hat = float(np.dot(np.concatenate([ux_tr, uy_tr]), np.concatenate([ax_obs[sl_tr], ay_obs[sl_tr]])) / np.sum(np.concatenate([ux_tr, uy_tr]) ** 2))
    res_x_tr = ax_obs[sl_tr] - GM_hat * ux_tr
    res_y_tr = ay_obs[sl_tr] - GM_hat * uy_tr
    ss_base = float(np.sum(res_x_tr ** 2 + res_y_tr ** 2))
    mdl_base = _bic_mdl(2 * n_tr, ss_base, k_params=1)

    # Evaluate residual R^2 on future epoch [n_tr:] (Kepler-only predicts 0 residual -> R^2 = 0.0!)
    ux_te = -x_in[sl_te] / r_cube[sl_te]
    uy_te = -y_in[sl_te] / r_cube[sl_te]
    true_pert_te = np.concatenate([ax_clean[sl_te] - (-GM_sun * x_in[sl_te] / r_cube[sl_te]),
                                   ay_clean[sl_te] - (-GM_sun * y_in[sl_te] / r_cube[sl_te])])
    base_pert_pred_te = np.concatenate([(GM_hat - GM_sun) * ux_te, (GM_hat - GM_sun) * uy_te])
    r2_pert_ood_base = _r2_score(true_pert_te, base_pert_pred_te)

    # --- Track-2 Hidden-Body Inventor: Complex FFT frequency initialization + Inverse-Square Perturber Optimization ---
    z_res = res_x_tr + 1j * res_y_tr
    freqs = np.fft.fftfreq(n_tr, d=dt) * 2.0 * math.pi
    spec = np.abs(np.fft.fft(z_res))
    # Pick dominant positive angular frequency (excluding DC)
    pos_mask = freqs > 0.15
    w_init = float(freqs[pos_mask][int(np.argmax(spec[pos_mask]))])

    def _pert_vec(params: np.ndarray, t_v: np.ndarray, xi: np.ndarray, yi: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        gm_h, R_h, w_h, ph_h = params
        xh = R_h * np.cos(w_h * t_v + ph_h)
        yh = R_h * np.sin(w_h * t_v + ph_h)
        ddx, ddy = xh - xi, yh - yi
        dc = (ddx ** 2 + ddy ** 2 + 1e-6) ** 1.5
        return gm_h * ddx / dc, gm_h * ddy / dc

    def _loss4(p: np.ndarray) -> float:
        if p[0] <= 0.01 or p[1] <= 1.25 or p[1] > 6.0 or p[2] <= 0.05:
            return 1e9
        px, py = _pert_vec(p, t_all[sl_tr], x_in[sl_tr], y_in[sl_tr])
        return float(np.sum((res_x_tr - px) ** 2 + (res_y_tr - py) ** 2))

    # Stage 2a: Multi-start 4-param initializer on residual strictly on training data
    best_init = None
    for ph0 in (0.0, 1.57, 3.14, 4.71):
        for r0 in (1.8, 2.5):
            r = minimize(_loss4, x0=np.array([1.0, r0, w_init, ph0]), method="Nelder-Mead", options={"maxiter": 600})
            if best_init is None or r.fun < best_init.fun:
                best_init = r

    # Stage 2b: Joint 5-parameter refinement [GM_sun, GM_hid, R_hid, omega_hid, phi0] directly against total
    # observed acceleration (ax_obs, ay_obs) on training split (matches k_params=5 in BIC; closes Audit #50 P0-M1!)
    def _loss5(p5: np.ndarray) -> float:
        gm_s, gm_h, R_h, w_h, ph_h = p5
        if gm_s <= 0.1 or gm_h <= 0.01 or R_h <= 1.25 or R_h > 6.0 or w_h <= 0.05:
            return 1e9
        px, py = _pert_vec(p5[1:], t_all[sl_tr], x_in[sl_tr], y_in[sl_tr])
        pred_x = gm_s * ux_tr + px
        pred_y = gm_s * uy_tr + py
        return float(np.sum((ax_obs[sl_tr] - pred_x) ** 2 + (ay_obs[sl_tr] - pred_y) ** 2))

    res5 = minimize(
        _loss5,
        x0=np.concatenate([[GM_hat], best_init.x]),
        method="Nelder-Mead",
        options={"maxiter": 5000, "xatol": 1e-6, "fatol": 1e-8},
    )
    gm_s_joint = float(res5.x[0])
    p_opt = res5.x[1:]
    ss_inv = float(res5.fun)
    # 5 total params: [GM_sun_joint, GM_hid, R_hid, omega_hid, phi_0]
    mdl_inv = _bic_mdl(2 * n_tr, ss_inv, k_params=5)

    # STRICTLY SYMMETRIC OOD SCORING (ZERO oracle GM_sun substitution!):
    # Both baseline and invented model are scored by subtracting true central Kepler from their ACTUAL total prediction!
    px_te, py_te = _pert_vec(p_opt, t_all[sl_te], x_in[sl_te], y_in[sl_te])
    tot_true_te = np.concatenate([ax_clean[sl_te], ay_clean[sl_te]])
    tot_base_te = np.concatenate([GM_hat * ux_te, GM_hat * uy_te])
    tot_inv_te = np.concatenate([gm_s_joint * ux_te + px_te, gm_s_joint * uy_te + py_te])
    r2_tot_ood_base = _r2_score(tot_true_te, tot_base_te)
    r2_tot_ood_inv = _r2_score(tot_true_te, tot_inv_te)

    pred_pert_te_sym = np.concatenate([
        (gm_s_joint - GM_sun) * ux_te + px_te,
        (gm_s_joint - GM_sun) * uy_te + py_te,
    ])
    r2_pert_ood_inv = _r2_score(true_pert_te, pred_pert_te_sym)

    # Post-hoc audit: correlation between invented hidden planet position and true Neptune position on future epoch!
    xh_pred = p_opt[1] * np.cos(p_opt[2] * t_all[sl_te] + p_opt[3])
    yh_pred = p_opt[1] * np.sin(p_opt[2] * t_all[sl_te] + p_opt[3])
    pos_corr_ood = 0.5 * (_abs_corr(x_hid[sl_te], xh_pred) + _abs_corr(y_hid[sl_te], yh_pred))

    passed = bool(mdl_inv < mdl_base and r2_pert_ood_inv >= 0.985 and pos_corr_ood >= 0.99)
    return {
        "system": "sys3_hidden_perturber_neptune",
        "seed": seed,
        "fft_omega_init": round(w_init, 4),
        "GM_sun_base_hat": round(GM_hat, 5),
        "GM_sun_joint_hat": round(gm_s_joint, 5),
        "GM_sun_true": GM_sun,
        "invented_params": {
            "GM_hid": round(float(p_opt[0]), 4),
            "R_hid": round(float(p_opt[1]), 4),
            "omega_hid": round(float(p_opt[2]), 4),
            "phi0": round(float(p_opt[3] % (2.0 * math.pi)), 4),
        },
        "true_params": {"GM_hid": GM_hid_true, "R_hid": R_hid_true, "omega_hid": w_hid_true, "phi0": phi0_true},
        "mdl_kepler_base": round(mdl_base, 2),
        "mdl_invented_hidden_body": round(mdl_inv, 2),
        "ood_total_acc_r2_base": round(r2_tot_ood_base, 5),
        "ood_total_acc_r2_inv": round(r2_tot_ood_inv, 5),
        "ood_perturbation_r2_kepler_base": round(r2_pert_ood_base, 5),
        "ood_perturbation_r2_invented_body": round(r2_pert_ood_inv, 5),
        "posthoc_hidden_body_pos_corr_ood": round(pos_corr_ood, 5),
        "passed": passed,
    }


def run_track2_benchmark(seeds: List[int]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    records = []
    for sd in seeds:
        records.append(run_sys1_hidden_mass_charge(sd))
        records.append(run_sys2_hidden_thermal_state(sd))
        records.append(run_sys3_hidden_neptune(sd))

    n_pass = sum(1 for r in records if r["passed"])
    by_sys = {}
    for sname in ("sys1_hidden_mass_and_charge", "sys2_hidden_thermal_state", "sys3_hidden_perturber_neptune"):
        sub = [r for r in records if r["system"] == sname]
        entry: Dict[str, Any] = {
            "pass_count": f"{sum(1 for r in sub if r['passed'])}/{len(sub)}",
            "mean_ood_r2_base": round(float(np.mean([r.get("ood_r2_global_base", r.get("ood_r2_memoryless_base", r.get("ood_perturbation_r2_kepler_base"))) for r in sub])), 5),
            "mean_ood_r2_invented": round(float(np.mean([r.get("ood_r2_invented_latent_2shot", r.get("ood_r2_invented_latent_state", r.get("ood_perturbation_r2_invented_body"))) for r in sub])), 5),
        }
        if sname == "sys1_hidden_mass_and_charge":
            entry["mean_ood_r2_per_object_2shot"] = round(float(np.mean([r["ood_r2_per_object_2shot"] for r in sub])), 5)
        by_sys[sname] = entry

    return {
        "benchmark": "Milestone_AS1_Track2_Hidden_Variable_Invention",
        "torch_in_sys_modules": "torch" in sys.modules,
        "seeds": seeds,
        "overall_pass": f"{n_pass}/{len(records)}",
        "by_system": by_sys,
        "wall_s": round(time.perf_counter() - t0, 2),
        "records": records,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=str, default="49200,49301,49402")
    ap.add_argument("--out-json", type=str, default=str(Path(r"e:\ProjectT\tier3_live\results\as1_track2_hidden_variable_report.json")))
    args = ap.parse_args()
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    res = run_track2_benchmark(seeds)
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps({"overall_pass": res["overall_pass"], "by_system": res["by_system"], "wall_s": res["wall_s"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
