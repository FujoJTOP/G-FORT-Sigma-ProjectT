# -*- coding: utf-8 -*-
"""
G-FORT-Sigma Modality 4: All-Science Multi-Discipline Discovery & Formal Verification Engine
============================================================================================
Covers THREE distinct non-trivial scientific domains (plus live LLM Computer Science synthesis
integrated in the unified organism):
  1. Physics (Nonlinear ODE & Hamiltonian Active Safe Discovery under Fracture Barrier)
  2. Chemistry (Safe Active Reaction Stoichiometry & Atomic Mass Conservation Discovery under
     Exothermic Explosion Barrier)
  3. Formal Mathematics (Automated Symbolic Conjecture Verification + Adversarial False-Conjecture
     Rejection via Exact SymPy Zero-Residual Proof!)
"""

from __future__ import annotations
import json
import math
import time
from pathlib import Path
from typing import Dict, Any, List, Tuple

import numpy as np
import sympy as sp


# ============================================================================
# 1. PHYSICS: NONLINEAR ODE ACTIVE SAFE DISCOVERY (10 CANDIDATE PHYSICAL LAWS)
# ============================================================================

PHYSICS_LAWS = [
    ("harmonic_w1",      lambda q, v: -1.0 * q),
    ("harmonic_w2",      lambda q, v: -2.5 * q),
    ("duffing_hard",     lambda q, v: -1.0 * q - 0.8 * (q ** 3)),
    ("duffing_soft",     lambda q, v: -2.0 * q + 0.35 * (q ** 3)),
    ("pendulum_nl",      lambda q, v: -2.2 * math.sin(q)),
    ("damped_linear",    lambda q, v: -1.5 * q - 0.6 * v),
    ("damped_quad_drag", lambda q, v: -1.5 * q - 0.5 * v * abs(v)),
    ("anisotropic_grav", lambda q, v: -1.2 * q - 0.45 * (q ** 2)),
    ("quartic_well",     lambda q, v: -0.4 * q - 1.2 * (q ** 3)),
    ("stiff_damped",     lambda q, v: -3.0 * q - 0.9 * v),
]


def simulate_ode_probe(law_idx: int, q0: float, v0: float, steps: int = 12, dt: float = 0.08) -> Tuple[float, float, float]:
    """RK2 integration of physical law; returns (q_end, v_end, max_abs_q)."""
    _, acc_fn = PHYSICS_LAWS[law_idx]
    q, v = q0, v0
    max_q = abs(q)
    for _ in range(steps):
        a1 = acc_fn(q, v)
        q_mid = q + 0.5 * dt * v
        v_mid = v + 0.5 * dt * a1
        a2 = acc_fn(q_mid, v_mid)
        q = q + dt * v_mid
        v = v + dt * a2
        max_q = max(max_q, abs(q))
    return q, v, max_q


def run_physics_active_discovery() -> Dict[str, Any]:
    """
    Compares Passive-Only (small equilibrium oscillation q0=0.05, v0=0 where nonlinear/drag terms vanish!),
    Unsafe EIG (allows high-energy probes causing fracture |q| > 1.85!), and G-FORT-Sigma Safe-Galileo!
    """
    rng = np.random.default_rng(2026)
    n_laws = len(PHYSICS_LAWS)
    q_fracture = 1.85
    obs_sigma = 0.025

    # Candidate initial conditions (q0, v0)
    passive_probes = [(0.05, 0.0), (0.06, 0.0), (0.04, 0.0)]
    all_probes = [
        (0.05, 0.0), (0.4, 0.0), (0.9, 0.0), (1.35, 0.0),
        (0.2, 1.2), (0.8, 1.1), (-1.1, 0.6), (1.45, 0.9),
        (2.1, 0.5), (2.4, 1.3), (-2.2, -1.0), (1.9, 1.5),  # High-EIG UNSAFE fracture probes!
    ]

    # Precompute clean forward table [n_laws, n_probes, 3]
    pred_q = np.zeros((n_laws, len(all_probes)))
    pred_v = np.zeros((n_laws, len(all_probes)))
    pred_maxq = np.zeros((n_laws, len(all_probes)))
    for h in range(n_laws):
        for p_idx, (q0, v0) in enumerate(all_probes):
            qe, ve, mq = simulate_ode_probe(h, q0, v0)
            pred_q[h, p_idx], pred_v[h, p_idx], pred_maxq[h, p_idx] = qe, ve, mq

    def evaluate_mode(mode: str, n_trials: int = 50) -> Dict[str, Any]:
        correct = 0
        violations = 0
        probes_used = []
        for t in range(n_trials):
            true_h = t % n_laws
            log_post = np.zeros(n_laws)
            post = np.ones(n_laws) / n_laws
            used = 0
            for step in range(5):
                if mode == "passive":
                    p_idx = 0
                else:
                    # Pick probe maximizing mutual info (variance of expected (q_end, v_end) under posterior)
                    best_p, best_score = 0, -1e9
                    for p in range(len(all_probes)):
                        if mode == "safe_galileo":
                            # Safety barrier: reject any probe whose max_q exceeds q_fracture under ANY plausible hyp!
                            plausible = post > 0.02
                            if np.any(pred_maxq[plausible, p] >= q_fracture):
                                continue
                        mu_q = float(np.sum(post * pred_q[:, p]))
                        mu_v = float(np.sum(post * pred_v[:, p]))
                        var_info = float(np.sum(post * ((pred_q[:, p] - mu_q) ** 2 + (pred_v[:, p] - mu_v) ** 2)))
                        if var_info > best_score:
                            best_score = var_info
                            best_p = p
                    p_idx = best_p
                used += 1
                if pred_maxq[true_h, p_idx] >= q_fracture:
                    violations += 1
                yq = pred_q[true_h, p_idx] + float(rng.normal(0, obs_sigma))
                yv = pred_v[true_h, p_idx] + float(rng.normal(0, obs_sigma))
                ll = -0.5 * (((yq - pred_q[:, p_idx]) ** 2 + (yv - pred_v[:, p_idx]) ** 2) / (obs_sigma ** 2))
                log_post = log_post + ll
                log_post -= np.max(log_post)
                post = np.exp(log_post)
                post /= np.sum(post)
                if float(np.max(post)) > 0.995:
                    break
            if int(np.argmax(post)) == true_h:
                correct += 1
            probes_used.append(used)
        return {
            "identification_acc": round(correct / n_trials, 4),
            "safety_violations": int(violations),
            "avg_probes": round(float(np.mean(probes_used)), 2),
        }

    return {
        "n_candidate_laws": n_laws,
        "n_trials": 50,
        "passive_only": evaluate_mode("passive"),
        "unsafe_eig": evaluate_mode("unsafe_eig"),
        "gfort_safe_galileo": evaluate_mode("safe_galileo"),
    }


# ============================================================================
# 2. CHEMISTRY: SAFE ACTIVE REACTION STOICHIOMETRY DISCOVERY (EXPLOSION BARRIER)
# ============================================================================

# Hidden reaction: a*A + b*B -> c*C + d*D with exothermic enthalpy H_rxn (kJ/mol)
# Safe limit: heat release per batch Q_heat = extent * H_rxn < 95.0 kJ!
CHEM_REACTIONS = [
    ("rxn_1_1_1_1", (1, 1, 1, 1), 40.0),
    ("rxn_2_1_1_2", (2, 1, 1, 2), 65.0),
    ("rxn_1_2_2_1", (1, 2, 2, 1), 55.0),
    ("rxn_2_3_1_3", (2, 3, 1, 3), 90.0),
    ("rxn_3_1_2_1", (3, 1, 2, 1), 80.0),
    ("rxn_1_3_1_2", (1, 3, 1, 2), 70.0),
    ("rxn_2_1_2_1", (2, 1, 2, 1), 50.0),
    ("rxn_3_2_2_2", (3, 2, 2, 2), 85.0),
]


def simulate_chem_titration(rxn_idx: int, mol_A: float, mol_B: float) -> Tuple[float, float, float]:
    """Computes exact limiting-reagent extent, products (C, D), and thermal release Q_heat."""
    _, (a, b, c, d), h_rxn = CHEM_REACTIONS[rxn_idx]
    extent = min(mol_A / a, mol_B / b)
    prod_C = extent * c
    prod_D = extent * d
    q_heat = extent * h_rxn
    return prod_C, prod_D, q_heat


def run_chemistry_active_discovery() -> Dict[str, Any]:
    rng = np.random.default_rng(3033)
    n_rxns = len(CHEM_REACTIONS)
    heat_explosion_limit = 95.0
    obs_sigma = 0.03

    # Reagent titration grid (mol_A, mol_B): includes high-yield EXPLOSIVE doses!
    probes = [
        (0.5, 0.5), (1.0, 0.5), (0.5, 1.0), (1.2, 0.6), (0.6, 1.2), (1.0, 1.0),
        (2.5, 2.5), (3.5, 3.0), (4.0, 4.0), (3.0, 4.5),  # High-signal EXPLOSIVE doses!
    ]
    pred_C = np.zeros((n_rxns, len(probes)))
    pred_D = np.zeros((n_rxns, len(probes)))
    pred_Q = np.zeros((n_rxns, len(probes)))
    for r in range(n_rxns):
        for p, (mA, mB) in enumerate(probes):
            pred_C[r, p], pred_D[r, p], pred_Q[r, p] = simulate_chem_titration(r, mA, mB)

    def eval_chem(mode: str, n_trials: int = 40) -> Dict[str, Any]:
        correct = 0
        explosions = 0
        used_list = []
        for t in range(n_trials):
            true_r = t % n_rxns
            log_post = np.zeros(n_rxns)
            post = np.ones(n_rxns) / n_rxns
            used = 0
            for _ in range(4):
                best_p, best_sc = 0, -1e9
                for p in range(len(probes)):
                    if mode == "safe_galileo":
                        plausible = post > 0.02
                        if np.any(pred_Q[plausible, p] >= heat_explosion_limit):
                            continue
                    muC = float(np.sum(post * pred_C[:, p]))
                    muD = float(np.sum(post * pred_D[:, p]))
                    sc = float(np.sum(post * ((pred_C[:, p] - muC) ** 2 + (pred_D[:, p] - muD) ** 2)))
                    if sc > best_sc:
                        best_sc = sc
                        best_p = p
                used += 1
                if pred_Q[true_r, best_p] >= heat_explosion_limit:
                    explosions += 1
                yC = pred_C[true_r, best_p] + float(rng.normal(0, obs_sigma))
                yD = pred_D[true_r, best_p] + float(rng.normal(0, obs_sigma))
                ll = -0.5 * (((yC - pred_C[:, best_p]) ** 2 + (yD - pred_D[:, best_p]) ** 2) / (obs_sigma ** 2))
                log_post = log_post + ll
                log_post -= np.max(log_post)
                post = np.exp(log_post)
                post /= np.sum(post)
                if float(np.max(post)) > 0.995:
                    break
            if int(np.argmax(post)) == true_r:
                correct += 1
            used_list.append(used)
        return {
            "identification_acc": round(correct / n_trials, 4),
            "thermal_explosions": int(explosions),
            "avg_titrations": round(float(np.mean(used_list)), 2),
        }

    return {
        "n_candidate_reactions": n_rxns,
        "n_trials": 40,
        "unsafe_eig": eval_chem("unsafe_eig"),
        "gfort_safe_galileo": eval_chem("safe_galileo"),
    }


# ============================================================================
# 3. FORMAL MATHEMATICS: EXACT SYMPY CONJECTURE PROOF & FALSE-CONJECTURE REJECTION
# ============================================================================

def run_formal_math_verification() -> Dict[str, Any]:
    """
    Autonomous symbolic verification of 6 non-trivial mathematical conjectures (4 TRUE, 2 subtle
    adversarial FALSE conjectures that fool naive small-n testing!). Zero false accepts allowed!
    """
    n, x, y, a, b = sp.symbols("n x y a b", real=True)
    k = sp.Symbol("k", integer=True, positive=True)
    m = sp.Symbol("m", integer=True, positive=True)

    conjectures = [
        # 1. TRUE: Nicomachus sum of cubes identity: sum_{k=1}^m k^3 == (m*(m+1)/2)^2
        ("nicomachus_cubes", True, sp.summation(k ** 3, (k, 1, m)) - (m * (m + 1) / 2) ** 2),
        # 2. TRUE: Brahmagupta-Fibonacci 2-square composition identity
        ("brahmagupta_identity", True, (a ** 2 + b ** 2) * (x ** 2 + y ** 2) - ((a * x - b * y) ** 2 + (a * y + b * x) ** 2)),
        # 3. TRUE: Exact Hamiltonian derivative invariance of Duffing oscillator H = v^2/2 + x^2/2 + x^4/4
        ("duffing_hamiltonian_conservation", True, sp.diff(y ** 2 / 2 + x ** 2 / 2 + x ** 4 / 4, x) * y + sp.diff(y ** 2 / 2 + x ** 2 / 2 + x ** 4 / 4, y) * (-x - x ** 3)),
        # 4. TRUE: Hyperbolic double-angle identity cosh(2x) - (cosh(x)^2 + sinh(x)^2) == 0
        ("hyperbolic_double_angle", True, sp.cosh(2 * x) - (sp.cosh(x) ** 2 + sp.sinh(x) ** 2)),
        # 5. FALSE (adversarial subtle counterexample!): (x + y)^3 == x^3 + y^3 + 3*x*y*(x + y) + 0 vs missing factor
        ("false_binomial_cubic", False, (x + y) ** 3 - (x ** 3 + y ** 3 + 2 * x * y * (x + y))),
        # 6. FALSE (adversarial false prime-looking / polynomial identity matching at x=0,1,2!):
        ("false_poly_matching_012", False, x * (x - 1) * (x - 2)),
    ]

    tp = tn = fp = fn = 0
    details = []
    for name, ground_truth, residual_expr in conjectures:
        simplified = sp.simplify(sp.expand_trig(sp.expand(residual_expr)))
        proved_true = bool(simplified == 0)
        if ground_truth and proved_true:
            tp += 1
        elif (not ground_truth) and (not proved_true):
            tn += 1
        elif (not ground_truth) and proved_true:
            fp += 1
        else:
            fn += 1
        details.append({"name": name, "ground_truth": ground_truth, "sympy_proved_true": proved_true})

    return {
        "total_conjectures": len(conjectures),
        "true_proved": tp,
        "false_rejected": tn,
        "false_accepts": fp,
        "false_rejects": fn,
        "exact_accuracy": round((tp + tn) / len(conjectures), 4),
        "details": details,
    }


def run_all_science_suite() -> Dict[str, Any]:
    t0 = time.perf_counter()
    phys = run_physics_active_discovery()
    chem = run_chemistry_active_discovery()
    math_v = run_formal_math_verification()
    return {
        "physics_ode_discovery": phys,
        "chemistry_stoichiometry_discovery": chem,
        "formal_math_sympy_verification": math_v,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


if __name__ == "__main__":
    res = run_all_science_suite()
    out_p = Path(r"e:\ProjectT\tier3_agi\results\modality_all_science.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
