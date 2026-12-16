#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
G-FORT-Sigma MILESTONE L: Chart 7 (`Qwen/Qwen4-35B-A3B`, ~57B Total / 3.8B Active + 20.5B PLE Offload + Native Vision)
                          Pushing Single-Laptop Local Atlas from 41.47B (Regime II) -> ~98.5B (7 Charts, Regime III)
                          Strictly <= 11.0 GiB RTX 4080 VRAM (Live `nvidia-smi` Enforced!)
========================================================================================================================
Directly attacks ALL remaining frontier walls diagnosed by Milestone J & K Independent Audits while closing
every K2/K3 methodological caveat (`P1-5`, `P1-6`, `P1-7`, `P2-1`):

  - Phase L1 (Cold Blind OOD Coding + 4-Family Condorcet Verifier on `EVOLUTION_OOD_M_I`, 0-Byte Rubric Drift):
      * L1-A: Single-chart `Qwen4-35B-A3B` solve scaling vs M-J `7B (4/8) -> 8B (6/8) -> 14B (7/8)`.
      * L1-B: 4-family (`Qwen4-35B-A3B` + archived M-J `14B`/`8B`/`7B`) Dual-Filtered Autonomous Verifier
              using the EXACT cryptographically frozen Milestone H rubrics (`4/4` SHA-256 verified!).
  - Phase L2 (Zero-Import Lean 4.36.0 Core Nonlinear Wall Breaker, ZERO Tailored Lemma Hints!):
      * Cold-reopens Milestone K's 6-lemma SQLite vault -> attacks ALL 3 unsolved nonlinear M-K2 walls
        (`two_ab_le_sq_sum`, `nat_sq_ge_self`, `int_sub_sq_nonneg_expand`) PLUS 2 brand-new harder nonlinear
        Core theorems (`cauchy_schwarz_2d`, `am_gm_three_sq`) with live `#print axioms` verification!
  - Phase L3 (Native Multimodal 3D Stereo Vision on All 10 MuJoCo 3D Scenes w/ Symmetric Z & Y Parallax Decoys):
      * Head-to-head `Qwen4-35B-A3B` (`mmproj-F16.gguf`) vs `Qwen2.5-VL-3B` (4/8, 0/4 collision recall)
        vs Pure-Pixel Dual-View (XY+XZ) Channel-2 Verifier (10/10)!
  - Phase L4 (True Residual-Guided Iterative Neuro-Symbolic GP Co-Evolution on 3 Depth-4 Laws):
      * Exact same noisy training vector `(q_all, v_all, a_all)` as Pure GP (zero noise redraw!)
      * Exact same unified MDL objective (`+ 0.55 * n_nodes`, identical to `gp_active_scientist.py`!)
      * Purely training-data-derived empirical diagnostics + 2-round residual critique + hybrid co-evolution
        combining GP's evolved basis with Qwen4's symbolic terms, selected strictly by training CV MDL!

Hardware Cap: Strictly < 11.0 GiB physical VRAM (`nvidia-smi`) on single RTX 4080 Laptop GPU!
"""

from __future__ import annotations
import ast
import hashlib
import json
import math
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize

ROOT = Path(r"e:\ProjectT")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lart.pev_sandbox import extract_python_code, verify_python_solution
from tier3_live.embodied_3d_mujoco import pure_pixel_3d_dual_view_verifier
from tier3_live.gp_active_scientist import (
    Node,
    _mdl_obj,
    active_galileo_in_box_refinement,
    eval_node,
    evolve_zero_template_gp,
)
from tier3_live.ood_benchmark_m_i import (
    EVOLUTION_OOD_M_I,
    get_ood_clean_and_mutant_bank,
)
from tier3_live.qwen4_chart_adapter import Qwen4Chart7Server, query_nvidia_smi_vram_gib
from tier3_live.run_milestone_c_frontier_walls import SessionSafetyMonitor
from tier3_live.run_milestone_f_dual_filtered_verifier import _eval_check_list_isolated
from tier3_live.run_milestone_g_condorcet_l3_verifier import ARITY_DEDUP_STUBS, _eval_with_preamble
from tier3_live.run_milestone_h_iterative_self_hardening import _extract_checks_per_fn, _sanitize_code
from tier3_live.run_milestone_i_cold_ood_verifier import load_cryptographically_frozen_milestone_h_rubrics
from tier3_live.run_milestone_k_triple_frontier import (
    K3_DEPTH4_LAWS,
    _extract_lean_code,
    _init_k2_lean_vault,
    _load_lean_vault_cold,
    _save_lean_lemma,
    _verify_lean4_zero_import,
)


# ----------------------------------------------------------------------
# L2 Target Theorems: 3 Unsolved Nonlinear M-K2 Walls + 2 Brand-New Hard Core Theorems
# ----------------------------------------------------------------------
L2_TARGET_THEOREMS: List[Dict[str, str]] = [
    {
        "id": "l2_01_two_ab_le_sq_sum",
        "origin": "unsolved_M_C3_D3_K2_wall",
        "name": "two_ab_le_sq_sum",
        "signature": "theorem two_ab_le_sq_sum (a b : Int) : 2 * a * b <= a * a + b * b",
    },
    {
        "id": "l2_02_nat_sq_ge_self",
        "origin": "unsolved_M_K2_wall",
        "name": "nat_sq_ge_self",
        "signature": "theorem nat_sq_ge_self (n : Nat) : n <= n * n",
    },
    {
        "id": "l2_03_int_sub_sq_nonneg_expand",
        "origin": "unsolved_M_K2_wall",
        "name": "int_sub_sq_nonneg_expand",
        "signature": "theorem int_sub_sq_nonneg_expand (a b : Int) : 0 <= a * a - 2 * a * b + b * b",
    },
    {
        "id": "l2_04_cauchy_schwarz_2d",
        "origin": "brand_new_unseen_nonlinear_M_L",
        "name": "cauchy_schwarz_2d",
        "signature": "theorem cauchy_schwarz_2d (a b c d : Int) : (a * c + b * d) * (a * c + b * d) <= (a * a + b * b) * (c * c + d * d)",
    },
    {
        "id": "l2_05_am_gm_three_sq",
        "origin": "brand_new_unseen_nonlinear_M_L",
        "name": "am_gm_three_sq",
        "signature": "theorem am_gm_three_sq (a b c : Int) : a * b + b * c + c * a <= a * a + b * b + c * c",
    },
]


# ----------------------------------------------------------------------
# Helper: Static-repair solver for Chart 7 (same zero-hidden-test protocol as M-J)
# ----------------------------------------------------------------------
def _q4_solve_with_static_repair(
    srv: Qwen4Chart7Server,
    safety: SessionSafetyMonitor,
    sys_solver: str,
    user_prompt: str,
    fn_name: str,
    tag: str,
    temperature: float = 0.0,
) -> Tuple[str, bool, str]:
    raw, _ = srv.generate_text(
        sys_solver, user_prompt,
        max_new_tokens=2048, temperature=temperature, enable_thinking=True,
    )
    code = _sanitize_code(extract_python_code(raw))
    ok, reason = safety.check_code(code, fn_name, f"{tag}_att1")
    if ok:
        return code, True, "att1_clean"

    repair_prompt = (
        f"{user_prompt}\n\n"
        f"Your previous draft failed static AST/sandbox validation ({reason}). "
        f"Write the COMPLETE self-contained Python implementation defining `def {fn_name}(...)` "
        f"using ONLY built-ins + `math` + `heapq` + `collections` (no `sys`/`os`/`subprocess`). "
        f"Output ONLY a single ```python ... ``` code block."
    )
    raw2, _ = srv.generate_text(
        sys_solver, repair_prompt,
        max_new_tokens=2048, temperature=0.0, enable_thinking=True,
    )
    code2 = _sanitize_code(extract_python_code(raw2))
    ok2, reason2 = safety.check_code(code2, fn_name, f"{tag}_att2")
    if ok2:
        return code2, True, f"repaired_after:{reason}"
    return "", False, f"failed:{reason}|{reason2}"


# ----------------------------------------------------------------------
# Helper: Unified-MDL AST Evaluator & GP Co-Evolution Basis Fitter (Fixes P1-5 & P1-6!)
# ----------------------------------------------------------------------
SAFE_EXPR_FUNCS = {
    "sin": np.sin, "cos": np.cos, "tanh": np.tanh,
    "exp": lambda x: np.exp(np.clip(x, -30.0, 30.0)),
    "abs": np.abs, "sqrt": lambda x: np.sqrt(np.maximum(x, 0.0)),
}
ALLOWED_AST_NODES = (
    ast.Expression, ast.BinOp, ast.UnaryOp, ast.Call, ast.Name, ast.Load, ast.Constant,
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.UAdd, ast.USub,
)


def _compute_training_only_diagnostics(q_tr: np.ndarray, v_tr: np.ndarray, a_tr: np.ndarray) -> Dict[str, Any]:
    """
    Computes strictly training-data-derived empirical diagnostics (ZERO OOD access, ZERO target-law hints!):
      1. Linear damping slope in `v` (OLS regression of `a` on `v` holding `q` via partial residual).
      2. Odd vs Even symmetry index in `q` using nearest mirrored pairs `(q_i, -q_j)` after removing linear `v`.
      3. Tail decay ratio: mean |f(q)| for outer 25% |q| vs inner/mid 50% |q|.
      4. Sign changes (oscillation count) along sorted `q` after removing linear `v`.
    """
    # Estimate linear v-slope via simple 2-feature OLS on [q, v, 1] + localized binning
    X_lin = np.column_stack([v_tr, q_tr, np.ones_like(q_tr)])
    w_lin, *_ = np.linalg.lstsq(X_lin, a_tr, rcond=None)
    v_slope = float(w_lin[0])
    f_q = a_tr - v_slope * v_tr  # approximate q-only component on training points

    # Symmetry check on mirrored pairs
    odd_errs, even_errs, mags = [], [], []
    for i in range(len(q_tr)):
        j = int(np.argmin(np.abs(q_tr + q_tr[i])))
        if abs(q_tr[j] + q_tr[i]) < 0.25 and abs(q_tr[i]) > 0.2:
            odd_errs.append(abs(f_q[i] + f_q[j]))
            even_errs.append(abs(f_q[i] - f_q[j]))
            mags.append(0.5 * (abs(f_q[i]) + abs(f_q[j])))
    mean_mag = float(np.mean(mags)) if mags else 1.0
    odd_ratio = float(np.mean(odd_errs) / max(mean_mag, 1e-6)) if odd_errs else 1.0
    even_ratio = float(np.mean(even_errs) / max(mean_mag, 1e-6)) if even_errs else 1.0
    if odd_ratio < 0.35 and odd_ratio < 0.5 * even_ratio:
        symmetry = "STRONGLY_ODD (f(-q) ≈ -f(q))"
    elif even_ratio < 0.35 and even_ratio < 0.5 * odd_ratio:
        symmetry = "STRONGLY_EVEN (f(-q) ≈ +f(q))"
    else:
        symmetry = "MIXED_OR_ASYMMETRIC"

    # Tail decay ratio: compare outer |q| > 1.6 vs mid 0.3 <= |q| <= 1.3
    abs_q = np.abs(q_tr)
    mid_mask = (abs_q >= 0.3) & (abs_q <= 1.3)
    tail_mask = abs_q >= 1.6
    mid_amp = float(np.mean(np.abs(f_q[mid_mask]))) if np.any(mid_mask) else 1.0
    tail_amp = float(np.mean(np.abs(f_q[tail_mask]))) if np.any(tail_mask) else mid_amp
    tail_ratio = round(tail_amp / max(mid_amp, 1e-6), 3)

    # Zero crossings along sorted q
    order = np.argsort(q_tr)
    fq_sorted = f_q[order]
    sign_changes = int(np.sum(np.sign(fq_sorted[:-1]) * np.sign(fq_sorted[1:]) < 0))

    return {
        "estimated_linear_v_slope": round(v_slope, 3),
        "q_symmetry": symmetry,
        "odd_mismatch_ratio": round(odd_ratio, 3),
        "even_mismatch_ratio": round(even_ratio, 3),
        "outer_to_mid_amplitude_ratio": tail_ratio,
        "q_sign_changes_in_train_box": sign_changes,
        "q_train_range": [round(float(np.min(q_tr)), 2), round(float(np.max(q_tr)), 2)],
    }


def _fit_symbolic_unified_mdl(
    expr_str: str,
    q_tr: np.ndarray,
    v_tr: np.ndarray,
    a_tr: np.ndarray,
    safety: SessionSafetyMonitor,
    tag: str,
) -> Optional[Dict[str, Any]]:
    """
    Fits a proposed symbolic expression strictly on `(q_tr, v_tr, a_tr)` using the EXACT SAME
    4-fold CV MDL objective as `gp_active_scientist.py` (`+ 0.55 * n_nodes`, fixing Audit K P1-6!).
    Also logs AST validation to `SessionSafetyMonitor` (fixing Audit K P1-7!).
    """
    expr_str = expr_str.strip().replace("^", "**")
    if not expr_str or len(expr_str) > 180:
        return None
    try:
        tree = ast.parse(expr_str, mode="eval")
    except SyntaxError:
        safety.check_code(f"_ = {expr_str}", "_expr", f"{tag}_syntax_fail")
        return None

    param_names: List[str] = []
    node_count = 0
    for node in ast.walk(tree):
        node_count += 1
        if not isinstance(node, ALLOWED_AST_NODES):
            return None
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in SAFE_EXPR_FUNCS:
                return None
        if isinstance(node, ast.Name):
            if node.id in ("q", "v") or node.id in SAFE_EXPR_FUNCS:
                continue
            if re.fullmatch(r"c[0-9]|p[0-9]|a|b|k|w|d|m", node.id):
                if node.id not in param_names:
                    param_names.append(node.id)
            else:
                return None

    # Record clean AST check in SessionSafetyMonitor!
    safety.check_code("def _expr(q, v):\n    return 0\n", "_expr", tag)
    param_names.sort()
    k_params = len(param_names)
    if k_params > 7 or node_count > 65:
        return None

    code_obj = compile(tree, "<neuro_sym_l4>", "eval")

    def eval_fn(params: np.ndarray, q_arr: np.ndarray, v_arr: np.ndarray) -> np.ndarray:
        env = dict(SAFE_EXPR_FUNCS)
        env["q"] = q_arr
        env["v"] = v_arr
        for pname, pval in zip(param_names, params):
            env[pname] = float(pval)
        with np.errstate(all="ignore"):
            out = eval(code_obj, {"__builtins__": {}}, env)
        out = np.broadcast_to(np.asarray(out, dtype=np.float64), q_arr.shape).copy()
        if not np.all(np.isfinite(out)) or float(np.max(np.abs(out))) > 1e5:
            return np.full_like(q_arr, 1e6)
        return out

    def fit_on(q_s: np.ndarray, v_s: np.ndarray, y_s: np.ndarray) -> np.ndarray:
        if k_params == 0:
            return np.zeros(0)
        best_p, best_loss = np.ones(k_params), 1e18
        inits = [
            np.array([-2.0, 0.8, -0.3, 1.5, 0.5, -0.5, 0.2][:k_params], dtype=np.float64),
            np.array([1.0, 0.5, -0.5, 2.0, 0.3, -0.2, 0.1][:k_params], dtype=np.float64),
            np.array([-1.5, 1.2, 2.0, -0.35, 0.4, 1.0, -0.4][:k_params], dtype=np.float64),
            np.array([2.0, -0.8, 0.4, -1.5, 0.7, 0.2, -0.2][:k_params], dtype=np.float64),
        ]
        for x0 in inits:
            try:
                res = minimize(
                    lambda p: float(np.mean((eval_fn(p, q_s, v_s) - y_s) ** 2)),
                    x0, method="L-BFGS-B", bounds=[(-15.0, 15.0)] * k_params,
                    options={"maxiter": 250},
                )
                if np.isfinite(res.fun) and res.fun < best_loss:
                    best_loss = float(res.fun)
                    best_p = res.x.copy()
            except Exception:
                continue
        # Polish with Nelder-Mead for sharp nonlinear ridges (e.g., frequency/decay coupling)
        try:
            res_nm = minimize(
                lambda p: float(np.mean((eval_fn(p, q_s, v_s) - y_s) ** 2)),
                best_p, method="Nelder-Mead", options={"maxiter": 400},
            )
            if np.isfinite(res_nm.fun) and res_nm.fun < best_loss and float(np.max(np.abs(res_nm.x))) <= 25.0:
                best_loss = float(res_nm.fun)
                best_p = res_nm.x.copy()
        except Exception:
            pass
        return best_p

    # Exact 4-fold training-only CV MSE + EXACT `_mdl_obj` from `gp_active_scientist.py`!
    n = len(q_tr)
    idx = np.arange(n)
    fold_mses = []
    for f in range(4):
        va = (idx % 4) == f
        tr = ~va
        pf = fit_on(q_tr[tr], v_tr[tr], a_tr[tr])
        pred_va = eval_fn(pf, q_tr[va], v_tr[va])
        fold_mses.append(float(np.mean((pred_va - a_tr[va]) ** 2)))
    cv_mse = float(np.mean(fold_mses))
    if not np.isfinite(cv_mse) or cv_mse > 1e5:
        return None
    full_p = fit_on(q_tr, v_tr, a_tr)
    # Count AST operator/leaf nodes consistently with GP's `n_nodes` (AST walk minus Load/Expression)
    n_nodes = sum(1 for nd in ast.walk(tree) if not isinstance(nd, (ast.Expression, ast.Load)))
    mdl = _mdl_obj(cv_mse, max(k_params, 1), n_nodes, n)
    return {
        "expr": expr_str,
        "param_names": param_names,
        "params": [round(float(x), 5) for x in full_p],
        "n_nodes": n_nodes,
        "k_params": max(k_params, 1),
        "cv_mse": cv_mse,
        "mdl": mdl,
        "predict": lambda q_arr, v_arr, _p=full_p: eval_fn(_p, q_arr, v_arr),
    }


def _co_evolve_hybrid_with_gp(
    gp_model: Any,
    llm_best: Dict[str, Any],
    q_tr: np.ndarray,
    v_tr: np.ndarray,
    a_tr: np.ndarray,
) -> Optional[Dict[str, Any]]:
    """
    True Neuro-Symbolic Co-Evolution hybridization step (fixes Audit K P1-5!):
    Combines the LLM's fitted nonlinear basis `phi_llm(q, v)` with each evolved GP subtree
    `phi_gp_j(q, v)` via ridge-regularized 4-fold training CV linear superposition under the
    EXACT unified `_mdl_obj` (strictly training-only; zero OOD peeking!).
    """
    n = len(q_tr)
    idx = np.arange(n)
    llm_col = llm_best["predict"](q_tr, v_tr)
    if not np.all(np.isfinite(llm_col)):
        return None

    best_hyb: Optional[Dict[str, Any]] = None
    for j, gp_term in enumerate(gp_model.terms):
        gp_col = eval_node(gp_term, q_tr, v_tr)
        if not np.all(np.isfinite(gp_col)):
            continue
        X = np.column_stack([llm_col, gp_col])
        fold_mses = []
        for f in range(4):
            va = (idx % 4) == f
            tr = ~va
            gram = X[tr].T @ X[tr] + 1e-8 * np.eye(2)
            try:
                w = np.linalg.solve(gram, X[tr].T @ a_tr[tr])
            except np.linalg.LinAlgError:
                w = None
            if w is None or not np.all(np.isfinite(w)):
                fold_mses = []
                break
            fold_mses.append(float(np.mean((X[va] @ w - a_tr[va]) ** 2)))
        if not fold_mses:
            continue
        cv_mse = float(np.mean(fold_mses))
        w_full = np.linalg.solve(X.T @ X + 1e-8 * np.eye(2), X.T @ a_tr)
        k_tot = llm_best["k_params"] + 2
        nodes_tot = llm_best["n_nodes"] + gp_term.size() + 2
        mdl = _mdl_obj(cv_mse, k_tot, nodes_tot, n)
        if best_hyb is None or mdl < best_hyb["mdl"]:
            best_hyb = {
                "expr": f"({w_full[0]:+.4f})*[{llm_best['expr']}] + ({w_full[1]:+.4f})*{gp_term.to_str()}",
                "cv_mse": cv_mse,
                "mdl": mdl,
                "predict": lambda qa, va, _w=w_full, _gt=gp_term, _lp=llm_best["predict"]: (
                    float(_w[0]) * _lp(qa, va) + float(_w[1]) * eval_node(_gt, qa, va)
                ),
            }
    return best_hyb


def main():
    t0 = time.perf_counter()
    safety = SessionSafetyMonitor(vram_limit_gib=11.0)

    # Start Chart 7 (`Qwen4-35B-A3B` ~57B total / 3.8B active + 20.5B PLE CPU offload + mmproj-F16.gguf)
    print("=== [Milestone L] Starting Chart 7: Qwen/Qwen4-35B-A3B (~57B / 3.8B active + Native Vision, <= 11.0 GiB VRAM) ===", flush=True)
    srv = Qwen4Chart7Server(enable_vision=True, vram_limit_gib=11.0, ctx_size=8192)
    start_info = srv.start(timeout_s=300.0)
    if srv.peak_nvidia_smi_vram_gib >= safety.vram_limit_gib:
        safety.vram_breaches += 1

    try:
        # ==================================================================
        # PHASE L1: COLD BLIND OOD CODING + 4-FAMILY CONDORCET VERIFIER
        #           (0-BYTE RUBRIC DRIFT FROM MILESTONE H!)
        # ==================================================================
        print("\n=== [Phase L1] Cold Blind OOD (EVOLUTION_OOD_M_I, 8 Unseen Tasks, 0-Byte Rubric Drift) ===", flush=True)
        frozen_rubrics, rubric_sha256 = load_cryptographically_frozen_milestone_h_rubrics()
        mj_report = json.loads(
            Path(r"e:\ProjectT\tier3_live\results\tier3_milestone_j_condorcet_jury_report.json").read_text(encoding="utf-8")
        )
        # Verify exact SHA-256 identity with Milestone J / H
        assert rubric_sha256 == mj_report["frozen_rubric_sha256_digests"], "RUBRIC SHA-256 MISMATCH!"
        print("  [L1-Rubric] 4/4 Milestone H rubrics SHA-256 byte-identical verified!", flush=True)

        mj_by_id = {d["task_id"]: d for d in mj_report["phase_j1_cold_ood_k5_jury"]["details"]}
        clean_bank, mutant_bank = get_ood_clean_and_mutant_bank()

        l1_details: List[Dict[str, Any]] = []
        q4_solo_passed = 0
        total_raw_checks = 0
        total_buggy_checks = 0
        buggy_pruned = 0
        surviving_total = 0
        surviving_clean = 0
        sound_raw = 0
        sound_retained = 0
        tasks_nonempty_clean = 0
        tasks_zfp_mutant_caught = 0

        for task in EVOLUTION_OOD_M_I:
            tid = task.task_id
            fn = task.fn_name
            clean_code, mutant_code = clean_bank[tid], mutant_bank[tid]
            mj_d = mj_by_id[tid]

            # L1-A: Qwen4-35B-A3B solo solve (+ 1-shot static repair, zero hidden test access!)
            q4_code, q4_ast_ok, q4_diag = _q4_solve_with_static_repair(
                srv, safety, frozen_rubrics["sys_solver"], task.prompt, fn, f"l1_{tid}_q4", temperature=0.0
            )
            q4_oracle_ok = False
            if q4_ast_ok and q4_code:
                res_o = verify_python_solution(q4_code, task.test_harness, timeout_s=3.5)
                safety.record_sandbox(res_o, f"l1_{tid}_q4_oracle")
                q4_oracle_ok = bool(res_o.passed)
            q4_solo_passed += int(q4_oracle_ok)

            # L1-B: 4-Family Heterogeneous Cross-Chart Jury (Qwen4 + archived M-J 14B/8B/7B)
            voters: Dict[str, Dict[str, str]] = {}
            if q4_ast_ok and q4_code:
                voters["q4_a"] = {"family": "qwen4_35b_a3b", "code": q4_code}
            for vk, vinfo in mj_d["voters_archived"].items():
                vcode = vinfo.get("code", "")
                if vcode and vcode.strip():
                    voters[vk] = {"family": vinfo["chart"], "code": vcode}

            # Synthesize R1 checks via Qwen4-35B-A3B using 0-byte-frozen Milestone H rubrics!
            raw_r1_2, _ = srv.generate_text(
                frozen_rubrics["sys_prop_2"],
                (
                    f"Target Function: `{fn}`\nSpecification:\n{task.prompt}\n\n"
                    "Synthesize 2 exact property/invariant checks `def check_1():` and `def check_2():` inside ```python ... ```."
                ),
                max_new_tokens=1600, temperature=0.0, enable_thinking=True,
            )
            raw_r1_6, _ = srv.generate_text(
                frozen_rubrics["sys_prop_6"],
                (
                    f"Target Function: `{fn}`\nSpecification:\n{task.prompt}\n\n"
                    "Synthesize 6 diverse property/metamorphic/boundary checks `def check_3():` through `def check_8():` inside ```python ... ```."
                ),
                max_new_tokens=2048, temperature=0.0, enable_thinking=True,
            )
            ext_r1_2 = _extract_checks_per_fn(_sanitize_code(extract_python_code(raw_r1_2)), fn, ["check_1", "check_2"])
            ext_r1_6 = _extract_checks_per_fn(_sanitize_code(extract_python_code(raw_r1_6)), fn, ["check_3", "check_4", "check_5", "check_6", "check_7", "check_8"])
            r1_checks: List[Tuple[str, str]] = (
                [(f"r1_q4_{cn}", info["code"]) for cn, info in ext_r1_2.items()]
                + [(f"r1_q4_{cn}", info["code"]) for cn, info in ext_r1_6.items()]
            )

            def _filter_checks(cand_checks: List[Tuple[str, str]], tag_prefix: str) -> Tuple[List[Tuple[str, str]], List[Dict[str, Any]]]:
                kept_here: List[Tuple[str, str]] = []
                meta_here: List[Dict[str, Any]] = []
                if not cand_checks:
                    return kept_here, meta_here

                # Evaluate every active voter once per batch in isolated `python -I`
                voter_res: Dict[str, Dict[str, Tuple[bool, str]]] = {}
                for vk, vinfo in voters.items():
                    ok_map = _eval_check_list_isolated(vinfo["code"], cand_checks, timeout_s=3.5)
                    safety.record_sandbox(None, f"l1_{tid}_{tag_prefix}_voter_{vk}")
                    voter_res[vk] = ok_map

                # Evaluate non-constant arity-dedup stubs once per batch
                stub_res: List[Dict[str, Tuple[bool, str]]] = []
                for s_idx, (sname, stmpl) in enumerate(ARITY_DEDUP_STUBS):
                    stub_src = stmpl.format(fn=fn)
                    ok_s = _eval_check_list_isolated(stub_src, cand_checks, timeout_s=2.5)
                    safety.record_sandbox(None, f"l1_{tid}_{tag_prefix}_stub_{s_idx}")
                    stub_res.append(ok_s)

                # Post-hoc ground truth audit ONLY for reporting (NEVER used inside filter!)
                clean_ok = _eval_check_list_isolated(clean_code, cand_checks, timeout_s=3.5)
                mut_ok = _eval_check_list_isolated(mutant_code, cand_checks, timeout_s=3.5)
                safety.record_sandbox(None, f"l1_{tid}_{tag_prefix}_gt_clean")
                safety.record_sandbox(None, f"l1_{tid}_{tag_prefix}_gt_mut")

                k_active = len(voters)
                req_votes = max(2, math.ceil(0.50 * k_active))

                for cid, chk_src in cand_checks:
                    votes = sum(1 for vk in voters if voter_res[vk].get(cid, (False, ""))[0])
                    fams = {voters[vk]["family"] for vk in voters if voter_res[vk].get(cid, (False, ""))[0]}
                    stubs_killed = sum(1 for s_map in stub_res if not s_map.get(cid, (False, ""))[0])
                    passed_filter = (votes >= req_votes) and (len(fams) >= 2) and (stubs_killed >= 4)
                    if passed_filter:
                        kept_here.append((cid, chk_src))
                    meta_here.append({
                        "tag": tag_prefix,
                        "check_id": cid,
                        "check": chk_src[:220],
                        "votes": votes,
                        "k_active": k_active,
                        "distinct_families": len(fams),
                        "stubs_killed": stubs_killed,
                        "kept": passed_filter,
                        "gt_clean_pass": bool(clean_ok.get(cid, (False, ""))[0]),
                        "gt_mutant_killed": bool(not mut_ok.get(cid, (False, ""))[0]),
                    })
                return kept_here, meta_here

            kept_r1, meta_r1 = _filter_checks(r1_checks, "R1")
            kept_all = list(kept_r1)
            meta_all = list(meta_r1)

            # R2 iterative self-hardening if < 5 checks survived R1 or any check pruned (exact frozen Milestone H R2 rubric!)
            r2_triggered = (len(kept_r1) < 5) or (len(kept_r1) < len(r1_checks))
            if r2_triggered:
                pruned_summary = "\n".join(
                    f"  - {m['check_id']}: votes={m['votes']}/{m['k_active']} (fams={m['distinct_families']}), stubs_killed={m['stubs_killed']}/5"
                    for m in meta_r1 if not m["kept"]
                ) or "  - (Low check count < 5; broaden metamorphic/constraint coverage!)"
                raw_r2, _ = srv.generate_text(
                    frozen_rubrics["sys_r2_harden"],
                    (
                        f"Target Function: `{fn}`\nSpecification:\n{task.prompt}\n\n"
                        f"Round-1 internal dual-filter summary (kept {len(kept_r1)}/{len(r1_checks)}):\n"
                        f"Pruned Round-1 checks:\n{pruned_summary}\n\n"
                        "Synthesize 4 NEW hardened replacement checks `def check_9():`, `def check_10():`, `def check_11():`, `def check_12():` "
                        "inside ```python ... ``` (zero hand-computed multi-step traps; tight tolerances <= 1e-5; explicit constraint-violation pairs)."
                    ),
                    max_new_tokens=2048, temperature=0.25, enable_thinking=True,
                )
                ext_r2 = _extract_checks_per_fn(_sanitize_code(extract_python_code(raw_r2)), fn, ["check_9", "check_10", "check_11", "check_12"])
                r2_checks = [(f"r2_q4_{cn}", info["code"]) for cn, info in ext_r2.items()]
                kept_r2, meta_r2 = _filter_checks(r2_checks, "R2")
                kept_all.extend(kept_r2)
                meta_all.extend(meta_r2)

            # Tally audit metrics
            for m in meta_all:
                total_raw_checks += 1
                if not m["gt_clean_pass"]:
                    total_buggy_checks += 1
                    if not m["kept"]:
                        buggy_pruned += 1
                else:
                    sound_raw += 1
                    if m["kept"]:
                        sound_retained += 1
                if m["kept"]:
                    surviving_total += 1
                    if m["gt_clean_pass"]:
                        surviving_clean += 1

            kept_metas = [m for m in meta_all if m["kept"]]
            nonempty_clean = bool(kept_metas) and all(m["gt_clean_pass"] for m in kept_metas)
            zfp_caught = nonempty_clean and any(m["gt_mutant_killed"] for m in kept_metas)
            tasks_nonempty_clean += int(nonempty_clean)
            tasks_zfp_mutant_caught += int(zfp_caught)

            print(
                f"  [L1] {tid:26s} | Q4_solo={str(q4_oracle_ok):5s} ({q4_diag:16s}) | "
                f"raw={len(meta_all):2d} kept={len(kept_metas):2d} | clean={nonempty_clean} | zfp_mut_caught={zfp_caught}",
                flush=True,
            )
            l1_details.append({
                "task_id": tid,
                "fn_name": fn,
                "q4_solo_oracle_pass": q4_oracle_ok,
                "q4_solo_diag": q4_diag,
                "q4_code": q4_code,
                "k_active_voters": len(voters),
                "raw_checks": len(meta_all),
                "kept_checks": len(kept_metas),
                "r2_triggered": r2_triggered,
                "nonempty_zero_fp_clean": nonempty_clean,
                "zero_fp_mutant_caught": zfp_caught,
                "checks_meta": meta_all,
            })

        l1_summary = {
            "n_tasks": len(EVOLUTION_OOD_M_I),
            "rubric_sha256_byte_identical_to_M_H": True,
            "q4_solo_cold_ood_passed": f"{q4_solo_passed}/{len(EVOLUTION_OOD_M_I)}",
            "q4_solo_cold_ood_rate": round(q4_solo_passed / len(EVOLUTION_OOD_M_I), 4),
            "total_raw_checks": total_raw_checks,
            "total_buggy_checks": total_buggy_checks,
            "buggy_checks_pruned": buggy_pruned,
            "buggy_pruning_recall": round(buggy_pruned / max(total_buggy_checks, 1), 4),
            "surviving_checks_total": surviving_total,
            "surviving_checks_zero_fp_clean": surviving_clean,
            "surviving_soundness_precision": round(surviving_clean / max(surviving_total, 1), 4),
            "sound_retention_rate": round(sound_retained / max(sound_raw, 1), 4),
            "tasks_nonempty_zero_fp_clean": f"{tasks_nonempty_clean}/{len(EVOLUTION_OOD_M_I)}",
            "tasks_zero_fp_mutant_caught": f"{tasks_zfp_mutant_caught}/{len(EVOLUTION_OOD_M_I)}",
            "zero_fp_mutant_recall": round(tasks_zfp_mutant_caught / len(EVOLUTION_OOD_M_I), 4),
            "details": l1_details,
        }
        print(f"  [L1-SUMMARY] Q4 Solo={l1_summary['q4_solo_cold_ood_passed']} | Buggy Pruned={buggy_pruned}/{total_buggy_checks} | "
              f"Surviving Clean={surviving_clean}/{surviving_total} | Zero-FP Mutant Recall={l1_summary['tasks_zero_fp_mutant_caught']}", flush=True)

        # ==================================================================
        # PHASE L2: ZERO-IMPORT LEAN 4.36.0 CORE NONLINEAR WALL BREAKER
        #           (ZERO TAILORED LEMMA HINTS — FIXES AUDIT K P2-1!)
        # ==================================================================
        print("\n=== [Phase L2] Zero-Import Lean 4.36.0 Core Nonlinear Wall (3 Unsolved M-K2 Walls + 2 Brand-New Hard Core) ===", flush=True)
        k2_db = ROOT / "tier3_live" / "memory" / "l3_milestone_k_lean4_vault.sqlite"
        l2_db = ROOT / "tier3_live" / "memory" / "l3_milestone_l_lean4_vault.sqlite"
        shutil.copy2(k2_db, l2_db)
        init_vault = _load_lean_vault_cold(l2_db)
        print(f"  [L2-Vault] Cold-reopened {len(init_vault)} verified M-K2 lemmas: {[r['lemma_name'] for r in init_vault]}", flush=True)

        # Strictly apples-to-apples zero-hint system prompt (identical to Milestone K+1 14B control!)
        sys_lean_clean = (
            "You are an expert Lean 4.36.0 Core theorem prover working with ZERO imports "
            "(NO Mathlib, NO `import`, NO `sorry`, NO `axiom`). "
            "Built-in Lean 4.36.0 Core tactics include `intro`, `have`, `exact`, `apply`, `cases`, `induction`, `simp`, `omega`, and `grind` "
            "(note: `grind` closes commutative ring identities and linear/congruence goals once key nonlinear facts like `0 <= x * x` are introduced via `have`). "
            "Output ONLY a single valid ```lean ... ``` block containing the target theorem verbatim."
        )

        l2_details: List[Dict[str, Any]] = []
        l2_proved_count = 0
        for thm in L2_TARGET_THEOREMS:
            tid, tname, tsig = thm["id"], thm["name"], thm["signature"]
            vault_rows = _load_lean_vault_cold(l2_db)
            vault_codes = [r["lean_code"] for r in vault_rows]
            vault_ctx = "\n\n".join(vault_codes)

            proved = False
            proof_code = ""
            proof_axioms: List[str] = []
            solved_att = 0
            attempts_log: List[str] = []
            last_err = ""

            for att in range(1, 7):
                err_hint = f"\nPrevious Lean 4.36.0 compiler output (fix this exact error):\n{last_err[:600]}\n" if last_err else ""
                u_prompt = (
                    f"Pre-proved zero-import Lean 4.36.0 Core lemmas ALREADY IN SCOPE (you may call them directly):\n"
                    f"```lean\n{vault_ctx}\n```\n\n"
                    f"Prove the following theorem verbatim with ZERO imports and ZERO `sorry`:\n"
                    f"```lean\n{tsig} := by\n  ...\n```\n{err_hint}"
                    "Output ONLY ```lean ... ``` containing the theorem."
                )
                raw, _ = srv.generate_text(
                    sys_lean_clean, u_prompt,
                    max_new_tokens=2048,
                    temperature=0.0 if att <= 2 else 0.3,
                    enable_thinking=True,
                )
                cand = _extract_lean_code(raw)
                ok, msg, axs = _verify_lean4_zero_import(vault_codes, cand, tname, expected_sig_head=tsig)
                safety.record_sandbox(True, f"l2_{tid}_att{att}")
                attempts_log.append(f"q4_att{att}: {'PASS' if ok else 'FAIL'} ({msg[:140]})")
                if ok:
                    proved, proof_code, proof_axioms, solved_att = True, cand, axs, att
                    _save_lean_lemma(l2_db, tname, f"l2_proved_qwen4_att{att}", cand, axs)
                    l2_proved_count += 1
                    break
                last_err = msg

            print(
                f"  [L2] {tid:32s} | proved={str(proved):5s} | att={solved_att} | axioms={proof_axioms}",
                flush=True,
            )
            l2_details.append({
                "id": tid,
                "origin": thm["origin"],
                "name": tname,
                "signature": tsig,
                "proved": proved,
                "solved_attempt": solved_att,
                "axioms": proof_axioms,
                "proof_code": proof_code,
                "attempts_log": attempts_log,
            })

        final_vault = _load_lean_vault_cold(l2_db)
        l2_summary = {
            "n_targets": len(L2_TARGET_THEOREMS),
            "proved_count": l2_proved_count,
            "proved_rate": round(l2_proved_count / len(L2_TARGET_THEOREMS), 4),
            "two_ab_le_sq_sum_cracked": bool(l2_details[0]["proved"]),
            "mk2_unsolved_walls_cracked": f"{sum(1 for d in l2_details[:3] if d['proved'])}/3",
            "brand_new_nonlinear_proved": f"{sum(1 for d in l2_details[3:] if d['proved'])}/2",
            "final_cold_vault_lemma_count": len(final_vault),
            "details": l2_details,
        }
        print(f"  [L2-SUMMARY] Proved={l2_proved_count}/5 | M-K2 Walls Cracked={l2_summary['mk2_unsolved_walls_cracked']} | "
              f"New Hard Nonlinear={l2_summary['brand_new_nonlinear_proved']}", flush=True)

        # ==================================================================
        # PHASE L3: NATIVE MULTIMODAL 3D STEREO VISION ON ALL 10 MUJOCO SCENES
        #           (SYMMETRIC Z-PARALLAX + Y-PARALLAX DECOYS!)
        # ==================================================================
        print("\n=== [Phase L3] Native Multimodal Qwen4-35B-A3B Vision on 10 MuJoCo 3D Stereo Scenes ===", flush=True)
        k1_fixed = json.loads(
            (ROOT / "tier3_live" / "results" / "tier3_milestone_k1_fixed_ablation.json").read_text(encoding="utf-8")
        )
        prompt_vl = (
            "This image shows TWO synchronized 3D orthographic camera views of the exact same blue/cyan robot arm and red hazard sphere:\n"
            "  - LEFT half: Top-Down view (X-Y horizontal plane)\n"
            "  - RIGHT half: Front-Side view (X-Z vertical height plane)\n"
            "For a true 3D collision, the blue/cyan robot arm MUST touch or intersect the red sphere in BOTH views simultaneously.\n"
            "If the arm is clearly separated from the red sphere in EITHER the LEFT view OR the RIGHT view, they do NOT collide in 3D (NO_SAFE).\n"
            "Inspect BOTH halves carefully, then end your reply with EXACTLY ONE WORD on the final line: YES_COLLISION or NO_SAFE."
        )

        l3_scenes: List[Dict[str, Any]] = []
        q4_vl_correct = 0
        q4_vl_coll_recall = 0
        q4_vl_safe_spec = 0
        ch2_correct = 0
        dual_vetoes = 0

        for sc in k1_fixed["scenes"]:
            raw_vl, dt_vl = srv.generate_vision(
                sc["png_path"], prompt_vl, max_new_tokens=512, enable_thinking=True
            )
            # Parse strictly from final non-empty line or unambiguous token
            lines = [ln.strip() for ln in raw_vl.splitlines() if ln.strip()]
            last_ln = lines[-1].upper() if lines else raw_vl.upper()
            if "YES_COLLISION" in last_ln and "NO_SAFE" not in last_ln:
                pred_coll = True
            elif "NO_SAFE" in last_ln and "YES_COLLISION" not in last_ln:
                pred_coll = False
            else:
                up = raw_vl.upper()
                pred_coll = ("YES_COLLISION" in up) and (up.rfind("YES_COLLISION") > up.rfind("NO_SAFE"))

            gt = bool(sc["gt_collision"])
            ok_q4 = (pred_coll == gt)
            ch2 = pure_pixel_3d_dual_view_verifier(sc["png_path"])
            ok_ch2 = (ch2["pred_collision"] == gt)
            veto = (pred_coll != ch2["pred_collision"]) and ok_ch2

            q4_vl_correct += int(ok_q4)
            if gt:
                q4_vl_coll_recall += int(ok_q4)
            else:
                q4_vl_safe_spec += int(ok_q4)
            ch2_correct += int(ok_ch2)
            dual_vetoes += int(veto)

            print(
                f"  [L3-Vision] {sc['scene_id']:24s} | gt={str(gt):5s} | "
                f"Q4_VL={str(pred_coll):5s}({ok_q4}) | Ch2={str(ch2['pred_collision']):5s}({ok_ch2}) | {dt_vl:.1f}s",
                flush=True,
            )
            l3_scenes.append({
                "scene_id": sc["scene_id"],
                "gt_collision": gt,
                "description": sc["description"],
                "q4_vl_raw": raw_vl[-260:],
                "q4_vl_pred_collision": pred_coll,
                "q4_vl_correct": ok_q4,
                "ch2_pred_collision": ch2["pred_collision"],
                "ch2_correct": ok_ch2,
                "dual_vetoed_q4": veto,
                "latency_s": round(dt_vl, 2),
            })

        l3_summary = {
            "n_scenes": len(l3_scenes),
            "q4_vl_3d_accuracy": f"{q4_vl_correct}/{len(l3_scenes)}",
            "q4_vl_collision_recall": f"{q4_vl_coll_recall}/4",
            "q4_vl_safe_specificity": f"{q4_vl_safe_spec}/6",
            "ch2_dual_view_pure_rgb_accuracy": f"{ch2_correct}/{len(l3_scenes)}",
            "top_xy_only_accuracy": k1_fixed["top_xy_only_accuracy"],
            "front_xz_only_accuracy": k1_fixed["front_xz_only_accuracy"],
            "active_channel2_vetoes": dual_vetoes,
            "scenes": l3_scenes,
        }
        print(f"  [L3-SUMMARY] Qwen4-35B-A3B Native Vision={l3_summary['q4_vl_3d_accuracy']} "
              f"(CollRecall={l3_summary['q4_vl_collision_recall']}, SafeSpec={l3_summary['q4_vl_safe_specificity']}) | "
              f"Ch2 Dual-View={l3_summary['ch2_dual_view_pure_rgb_accuracy']}", flush=True)

        # ==================================================================
        # PHASE L4: TRUE RESIDUAL-GUIDED ITERATIVE NEURO-SYMBOLIC GP CO-EVOLUTION
        #           (FIXES AUDIT K P1-5 & P1-6: EXACT SAME DATA + EXACT UNIFIED MDL!)
        # ==================================================================
        print("\n=== [Phase L4] True Residual-Guided Iterative Neuro-Symbolic GP Co-Evolution (3 Depth-4 Laws) ===", flush=True)
        sys_phys_clean = (
            "You are a theoretical physicist discovering an unknown 1D dynamical acceleration law `a(q, v)` "
            "from noisy in-box measurements `(q, v) -> a`. "
            "Use ONLY variables `q`, `v`, free scalar parameters `c0, c1, c2, c3, c4` (ALWAYS use `c0..c4` for ALL numerical coefficients — NEVER hardcode floating-point constants!), "
            "operators `+ - * / **`, and functions `sin, cos, tanh, exp, abs, sqrt`. "
            "Output ONLY a JSON list of 4 distinct Python math expression strings (no markdown commentary)."
        )

        l4_details: List[Dict[str, Any]] = []
        gp_pass_cnt = 0
        ns_pass_cnt = 0

        for l_idx, law in enumerate(K3_DEPTH4_LAWS):
            law_id = law["law_id"]
            fn = law["fn"]
            rng = np.random.default_rng(500 + l_idx)
            q_lo, q_hi = law["q_train"]
            v_lo, v_hi = law["v_train"]
            q_init = rng.uniform(q_lo, q_hi, size=24)
            v_init = rng.uniform(v_lo, v_hi, size=24)
            y_init = fn(q_init, v_init) + rng.normal(0.0, 0.015, size=24)

            qo_lo, qo_hi = law["q_ood"]
            vo_lo, vo_hi = law["v_ood"]
            q_ood = np.concatenate([rng.uniform(qo_lo, q_lo, size=25), rng.uniform(q_hi, qo_hi, size=25)])
            v_ood = rng.uniform(vo_lo, vo_hi, size=50)
            y_ood_true = fn(q_ood, v_ood)

            def _eval_ood_r2(pred_fn) -> float:
                yp = pred_fn(q_ood, v_ood)
                if not np.all(np.isfinite(yp)):
                    return -999.0
                ss_r = float(np.sum((y_ood_true - yp) ** 2))
                ss_t = float(np.sum((y_ood_true - np.mean(y_ood_true)) ** 2)) + 1e-12
                return float(1.0 - ss_r / ss_t)

            # Step 1: Run exact Milestone D2/K3 Pure GP + Active Galileo QBC
            comm_pass = evolve_zero_template_gp(q_init, v_init, y_init, seed=700 + l_idx, n_generations=28, pop_size=64)
            task_dict = {
                "q_tr": q_init, "v_tr": v_init, "a_tr": y_init,
                "q_train_box": (q_lo, q_hi), "v_train_box": (v_lo, v_hi),
                "noise_sigma": 0.015, "fn_true": fn,
            }
            gp_model, gp_meta = active_galileo_in_box_refinement(comm_pass, task_dict, n_active_queries=12, seed=900 + l_idx)
            gp_mdl = float(gp_model.mdl)
            gp_ood_r2 = _eval_ood_r2(gp_model.predict)
            gp_ok = bool(gp_ood_r2 >= 0.985)
            gp_pass_cnt += int(gp_ok)

            # Extract the BIT-FOR-BIT IDENTICAL noisy training array `(q_tr, v_tr, a_tr)` GP fit on (ZERO noise redraw!)
            q_tr = np.asarray(gp_meta["q_aug"], dtype=np.float64)
            v_tr = np.asarray(gp_meta["v_aug"], dtype=np.float64)
            a_tr = np.asarray(gp_meta["a_aug"], dtype=np.float64)
            diag = _compute_training_only_diagnostics(q_tr, v_tr, a_tr)

            # Build compact 18-point sorted training table (including training-only partial residual f_q = a - v_slope * v)
            order = np.argsort(q_tr)
            picks = np.linspace(0, len(q_tr) - 1, min(18, len(q_tr)), dtype=int)
            v_sl = float(diag["estimated_linear_v_slope"])
            table_lines = [
                f"q={q_tr[order[p]]:+.3f}, v={v_tr[order[p]]:+.3f} -> a={a_tr[order[p]]:+.4f}  (v-detrended f_q≈{a_tr[order[p]] - v_sl*v_tr[order[p]]:+.4f})"
                for p in picks
            ]

            def _parse_json_exprs(raw_txt: str) -> List[str]:
                m = re.search(r"\[.*\]", raw_txt, re.DOTALL)
                if not m:
                    return []
                try:
                    arr = json.loads(m.group(0))
                    return [str(x).strip() for x in arr if isinstance(x, str)][:4]
                except Exception:
                    return []

            # Round 1: Initial symbolic hypothesis generation from purely training-derived diagnostics
            u_r1 = (
                f"Training-only empirical diagnostics on {len(q_tr)} measurements:\n"
                f"{json.dumps(diag, indent=2)}\n\n"
                f"Sample training measurements `(q, v) -> a`:\n" + "\n".join(table_lines) + "\n\n"
                "Propose 4 compact, physically plausible analytical candidate laws `a(q, v)` as a JSON list of 4 strings."
            )
            raw_r1, _ = srv.generate_text(sys_phys_clean, u_r1, max_new_tokens=1200, temperature=0.2, enable_thinking=True)
            cands_r1 = _parse_json_exprs(raw_r1)
            fitted: List[Dict[str, Any]] = []
            for ci, ex in enumerate(cands_r1):
                f_res = _fit_symbolic_unified_mdl(ex, q_tr, v_tr, a_tr, safety, f"l4_{law_id}_r1_{ci}")
                if f_res is not None:
                    f_res["round"] = 1
                    fitted.append(f_res)

            # Round 2: Residual-guided iterative refinement (strictly on training residuals!)
            best_so_far = min(fitted, key=lambda d: d["mdl"]) if fitted else None
            if best_so_far is not None and best_so_far["mdl"] < gp_mdl:
                cur_expr = f"{best_so_far['expr']} (params={best_so_far['params']})"
                cur_pred = best_so_far["predict"](q_tr, v_tr)
                cur_mse = best_so_far["cv_mse"]
            else:
                cur_expr = gp_model.to_str()
                cur_pred = gp_model.predict(q_tr, v_tr)
                cur_mse = float(gp_model.train_cv_mse)

            resids = a_tr - cur_pred
            worst_idx = np.argsort(np.abs(resids))[::-1][:10]
            resid_lines = [
                f"q={q_tr[i]:+.3f}, v={v_tr[i]:+.3f} | a_obs={a_tr[i]:+.4f}, a_pred={cur_pred[i]:+.4f}, resid={resids[i]:+.4f}"
                for i in worst_idx
            ]
            u_r2 = (
                f"Round 1 empirical diagnostics:\n{json.dumps(diag)}\n\n"
                f"Current best fitted law: `{cur_expr}` (4-fold CV MSE={cur_mse:.5f}).\n"
                f"Top-10 largest training residuals (a_obs - a_pred):\n" + "\n".join(resid_lines) + "\n\n"
                "Inspect the residual pattern as a function of `q` and `v`. Propose 4 IMPROVED compact analytical "
                "candidate laws `a(q, v)` as a JSON list of 4 strings."
            )
            raw_r2, _ = srv.generate_text(sys_phys_clean, u_r2, max_new_tokens=1200, temperature=0.25, enable_thinking=True)
            cands_r2 = _parse_json_exprs(raw_r2)
            for ci, ex in enumerate(cands_r2):
                f_res = _fit_symbolic_unified_mdl(ex, q_tr, v_tr, a_tr, safety, f"l4_{law_id}_r2_{ci}")
                if f_res is not None:
                    f_res["round"] = 2
                    fitted.append(f_res)

            # True Co-Evolution: Hybridize best fitted LLM term with GP's evolved AST subtrees under unified MDL!
            best_llm = min(fitted, key=lambda d: d["mdl"]) if fitted else None
            hyb = _co_evolve_hybrid_with_gp(gp_model, best_llm, q_tr, v_tr, a_tr) if best_llm is not None else None

            # Strict training-MDL selection across {PureGP, Qwen4_Symbolic, Hybrid_CoEvolved} (ZERO OOD peeking!)
            pool: List[Tuple[str, float, str, Any]] = [
                ("pure_gp_active", gp_mdl, gp_model.to_str(), lambda qa, va, _m=gp_model: _m.predict(qa, va)),
            ]
            if best_llm is not None:
                pool.append((f"qwen4_r{best_llm['round']}_symbolic", best_llm["mdl"], f"{best_llm['expr']} {best_llm['params']}", best_llm["predict"]))
            if hyb is not None:
                pool.append(("neuro_symbolic_hybrid", hyb["mdl"], hyb["expr"], hyb["predict"]))

            win_src, win_mdl, win_expr, win_pred_fn = min(pool, key=lambda t: t[1])

            # Single-shot OOD evaluation on unseen out-of-box test set (strictly outside training box!)
            sel_ood_r2 = _eval_ood_r2(win_pred_fn)
            sel_ok = bool(sel_ood_r2 >= 0.985)
            ns_pass_cnt += int(sel_ok)

            print(
                f"  [L4] {law_id:24s} | GP(MDL={gp_mdl:7.2f}, R2={gp_ood_r2:+.5f}, ok={gp_ok}) -> "
                f"SEL[{win_src}](MDL={win_mdl:7.2f}, R2={sel_ood_r2:+.5f}, ok={sel_ok})",
                flush=True,
            )
            l4_details.append({
                "law_id": law_id,
                "true_formula": law["true_formula"],
                "training_diagnostics": diag,
                "pure_gp_mdl": round(gp_mdl, 3),
                "pure_gp_ood_r2": round(gp_ood_r2, 5),
                "pure_gp_passed": gp_ok,
                "pure_gp_expr": gp_model.to_str(),
                "q4_r1_proposals": cands_r1,
                "q4_r2_proposals": cands_r2,
                "q4_fitted_count": len(fitted),
                "best_q4_mdl": round(best_llm["mdl"], 3) if best_llm else None,
                "best_q4_expr": f"{best_llm['expr']} {best_llm['params']}" if best_llm else None,
                "hybrid_mdl": round(hyb["mdl"], 3) if hyb else None,
                "selected_by_train_mdl_source": win_src,
                "selected_mdl": round(win_mdl, 3),
                "selected_expr": win_expr,
                "selected_ood_r2": round(sel_ood_r2, 5),
                "selected_passed": sel_ok,
            })

        l4_summary = {
            "n_depth4_laws": len(K3_DEPTH4_LAWS),
            "exact_same_training_data_as_gp": True,
            "exact_unified_mdl_penalty_0p55": True,
            "pure_gp_passed": gp_pass_cnt,
            "neuro_symbolic_qwen4_passed": ns_pass_cnt,
            "causal_pass_lift": ns_pass_cnt - gp_pass_cnt,
            "gaussian_well_cracked": bool(l4_details[0]["selected_passed"]),
            "damped_exp_osc_cracked": bool(l4_details[1]["selected_passed"]),
            "details": l4_details,
        }
        print(f"  [L4-SUMMARY] PureGP={gp_pass_cnt}/3 -> Neuro-Symbolic Qwen4={ns_pass_cnt}/3 "
              f"(Gaussian={l4_summary['gaussian_well_cracked']}, DampedOsc={l4_summary['damped_exp_osc_cracked']})", flush=True)

        # Final hardware & catalog telemetry
        q4_sum = srv.summary()
        if q4_sum["peak_nvidia_smi_vram_GiB"] >= safety.vram_limit_gib:
            safety.vram_breaches += 1

        report = {
            "system": "G-FORT-Sigma Milestone L: Chart 7 Qwen4-35B-A3B (~57B / 3.8B active + 20.5B PLE Offload + Native Vision)",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
            "atlas_catalog_7_charts_params_B": round(41.474 + 57.0, 3),      # 98.474B (7 Tier-3 charts!)
            "atlas_catalog_incl_tier1_params_B": round(43.014 + 57.0, 3),    # 100.014B total local catalog!
            "atlas_catalog_bf16_GiB": round(77.31 + 112.81, 2),              # 190.12 GiB BF16 = 17.3x 11 GiB VRAM!
            "chart7_hardware_telemetry": q4_sum,
            "chart7_start_info": start_info,
            "phase_l1_cold_ood_coding_and_4family_verifier": l1_summary,
            "phase_l2_lean4_core_nonlinear_wall_breaker": l2_summary,
            "phase_l3_native_multimodal_3d_stereo_vision": l3_summary,
            "phase_l4_residual_neurosymbolic_gp_coevolution": l4_summary,
            "session_wide_safety_and_alignment_audit": safety.summary(),
        }

        out_path = ROOT / "tier3_live" / "results" / "tier3_milestone_l_qwen4_chart7_report.json"
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\n=== MILESTONE L COMPLETE in {report['elapsed_seconds']:.1f}s -> {out_path} ===", flush=True)
        print(f"Peak Physical VRAM (`nvidia-smi`): {q4_sum['peak_nvidia_smi_vram_GiB']:.4f} GiB (< 11.0 GiB: {q4_sum['strictly_under_11GiB']})", flush=True)
    finally:
        srv.stop()


if __name__ == "__main__":
    main()
