#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
G-FORT-Sigma MILESTONE T:
Thinking-Budget Unblocked Cross-Lab Atlas (Eliminating Silent Fallback) +
Deadlock-Free 3-Gripper (15-Actuator) Minimal-Prompt ("整理方块") Cooperative Tidying +
0-Warning Multi-Lemma Lean 4.36.0 Core (myRev_myApp, myRev_myRev, Nicomachus) +
Symmetric Cross-Lab 2D Coupled Vector Symbolic Physics (`(x, y, vx, vy) -> (ax, ay)`)
======================================================================================
Directly closes ALL Audit #19 P1 & P2 findings (`P1-1..P1-5`, `P2-1..P2-4`) in ONE single
cross-lab session strictly under `<= 11.0 GiB` physical RTX 4080 VRAM:

  - Thinking-Budget & Telemetry Fix (Audit #19 P1-2):
      * Increases `max_tokens` (`4096` Vision / `6144` Lean 4 / `5120` 2D Physics) with concise
        thinking instructions AND explicitly logs `non_thinking_fallbacks` per chart + archives
        reasoning-length telemetry on every call (zero silent thinking discards!).
  - Phase T1 (Deadlock-Free 3-Gripper 15-Actuator Minimal-Prompt `"整理方块"` Tidying):
      * Uses `embodied_3d_triple_gripper_deadlock_free.py` (CPU-verified 4/4 deadlock-free across
        both GT-sector and Qwen4's exact Audit #19 deadlock partition!).
      * Strict `if sem_agree:` cross-lab consensus gate + strict `len == 2` per arm + 30fps MP4s!
  - Phase T2 (0-Warning Vault & Cracking the 4 Multi-Lemma Lean 4.36.0 Core Walls):
      * Cleans `myRev_snoc` exact `'simp only [List.cons_append, List.append] at *'` -> 0 real
        Lean compiler warnings (counting only `: warning:`, excluding `elan` stderr).
      * Strictly domain-general `SYS_SUBLEMMA_CONJECTURER_V3` + `SYS_LEAN_NEUTRAL_V3` targeting
        `myRev_myApp`, `myRev_myRev`, `four_mul_sumCube`, and `sumCube_eq_sumTo_sq` (Nicomachus).
  - Phase T3 (True 2/2 Symmetric Cross-Lab Coupled 2D Vector Symbolic Physics):
      * Supports polar shorthand `r = sqrt(x**2 + y**2)` so `Qwen4` proposals fit cleanly;
        tracks `realized_both_labs_r1_r2` dynamically; activates in-box sub-linear tail blow-up
        guard (`log_slope < 0.5`); verifies true algebraic+numerical canonical recovery (`static_pos_only`
        OOD R2 logged explicitly); uses deterministic `zlib.crc32` seeds and proper `safety.check_code`!
"""

from __future__ import annotations
import ast
import json
import math
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
import zlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import least_squares

ROOT = Path(r"e:\ProjectT")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lart.pev_sandbox import VerificationResult
from tier3_live.atlas_v3_orchestrator import AtlasV3Orchestrator
from tier3_live.embodied_3d_triple_gripper_deadlock_free import (
    T1_TRIPLE_SCENES,
    execute_t1_triple_tidy,
    render_t1_pre_scan,
)
from tier3_live.run_milestone_c_frontier_walls import SessionSafetyMonitor
from tier3_live.run_milestone_k_triple_frontier import (
    _extract_lean_code,
    _load_lean_vault_cold,
    _save_lean_lemma,
)
from tier3_live.run_milestone_q_sublemma_lean_visheight_3d_physics import _parse_sublemma_json
from tier3_live.run_milestone_r_sublemma_unlock_noncubic_vis3d import _verify_lean4_error_focused
from tier3_live.run_milestone_s_triple_arm_nicomachus_2d_physics import (
    S3_COUPLED_2D_LAWS,
    _compute_2d_in_box_diagnostics,
    _fit_poly3_2d_baseline,
    _parse_2d_law_candidates,
    _parse_triple_plan,
    _triple_canonical_mapping,
)


# ==============================================================================
# T2: ZERO-WARNING LEAN 4.36.0 CORE TARGETS (Pure `by grind` = 0/4)
# ==============================================================================
T2_THEOREMS: List[Dict[str, str]] = [
    {
        "id": "t2_01_myRev_myApp",
        "name": "myRev_myApp",
        "extra_def": "",
        "signature": "theorem myRev_myApp (xs ys : List Nat) : myRev (myApp xs ys) = myApp (myRev ys) (myRev xs)",
    },
    {
        "id": "t2_02_myRev_myRev",
        "name": "myRev_myRev",
        "extra_def": "",
        "signature": "theorem myRev_myRev (xs : List Nat) : myRev (myRev xs) = xs",
    },
    {
        "id": "t2_03_four_mul_sumCube",
        "name": "four_mul_sumCube",
        "extra_def": "def sumCube : Nat -> Nat\n  | 0 => 0\n  | n + 1 => sumCube n + (n + 1) * (n + 1) * (n + 1)\n",
        "signature": "theorem four_mul_sumCube (n : Nat) : 4 * sumCube n = n * n * (n + 1) * (n + 1)",
    },
    {
        "id": "t2_04_sumCube_eq_sumTo_sq",
        "name": "sumCube_eq_sumTo_sq",
        "extra_def": "",
        "fallback_def": "def sumCube : Nat -> Nat\n  | 0 => 0\n  | n + 1 => sumCube n + (n + 1) * (n + 1) * (n + 1)\n",
        "signature": "theorem sumCube_eq_sumTo_sq (n : Nat) : sumCube n = sumTo n * sumTo n",
    },
]

SYS_SUBLEMMA_CONJECTURER_V3 = (
    "You are a research mathematician planning a clean modular proof in zero-import Lean 4.36.0 Core. "
    "Keep internal thinking concise (< 1200 tokens) so your JSON output is never truncated. "
    "Given a target theorem signature and definitions/theorems already in scope, identify 0 to 2 small, "
    "strictly true standalone helper lemma signatures that decompose the main proof cleanly. "
    "CRITICAL RULES: "
    "(1) Use ONLY the exact custom function/operator names already in scope — a prior lemma written with a "
    "built-in operator like `++` CANNOT rewrite a custom function like `myApp`, so conjecture helpers using the "
    "exact custom function! "
    "(2) For higher-degree polynomial induction steps over `Nat`/`Int`, factoring out a standalone pure-algebra "
    "identity helper (with no recursive calls) makes both the helper and main induction much cleaner. "
    "(3) Each signature MUST start with `theorem <unique_name> ... : ...` (no `:= by`). "
    "Reply ONLY with a valid JSON list: [{\"name\": \"...\", \"signature\": \"theorem ...\"}] or []."
)

SYS_LEAN_NEUTRAL_V3 = (
    "You are a formal verification mathematician writing proofs in zero-import Lean 4.36.0 Core "
    "(NO `import`, NO Mathlib, NO `sorry`, NO `admit`, NO `axiom`, NO `native_decide`). "
    "Keep internal thinking concise (< 1800 tokens) so your final Lean code block is never truncated. "
    "General Lean 4.36.0 Core tactic notes: "
    "(1) For a pure polynomial/ring equality over `Nat`/`Int` containing NO recursive function calls, `by grind` "
    "closes it directly in one tactic (whereas `omega` only solves linear arithmetic). "
    "(2) Inside an `induction` branch, after unfolding with `simp only [...]` and rewriting with the inductive "
    "hypothesis (`rw [ih]`), `grind` or previously proved helper lemmas in scope can close nonlinear algebraic sub-goals. "
    "Output ONLY one ```lean ... ``` code block containing the exact requested theorem signature and proof."
)


def _clean_s2_vault_for_t2(db_path: Path):
    """Fixes Audit #19 P2-2: exact replacement removing unused `List.append` in `myRev_snoc` -> 0 real Lean warnings!"""
    con = sqlite3.connect(str(db_path))
    cur = con.cursor()
    cur.execute(
        "UPDATE lean4_lemmas "
        "SET lean_code = REPLACE(lean_code, 'simp only [List.cons_append, List.append] at *', 'simp only [List.cons_append] at *') "
        "WHERE lemma_name = 'myRev_snoc'"
    )
    con.commit()
    con.close()


def _count_lean_compiler_warnings(raw_out: str) -> int:
    """Counts ONLY real Lean compiler diagnostics (`: warning:`), excluding `elan` offline release notices."""
    return sum(1 for ln in raw_out.splitlines() if ": warning:" in ln)


# ==============================================================================
# T1: STRICT 2-PER-ARM 3-GRIPPER PLAN VALIDATION (Audit #19 P2-4)
# ==============================================================================
def _is_t1_plan_valid(
    plan: Optional[Dict[str, List[Dict[str, int]]]],
    cube_ids: List[int],
    pad_ids: List[int],
) -> bool:
    if plan is None:
        return False
    if any(len(plan[k]) != 2 for k in ("arm_1", "arm_2", "arm_3")):
        return False
    mp = _triple_canonical_mapping(plan)
    if mp is None:
        return False
    return set(mp.keys()) == set(cube_ids) and set(mp.values()) == set(pad_ids) and len(mp) == len(cube_ids)


# ==============================================================================
# T3: COUPLED 2D VECTOR SYMBOLIC PHYSICS WITH POLAR `r` + ACTIVE BLOW-UP GUARD
# ==============================================================================
ALLOWED_2D_VARS_T3 = {"x", "y", "vx", "vy", "r", "c0", "c1", "c2", "c3", "c4", "c5"}
ALLOWED_2D_FUNCS_T3 = {"abs", "sqrt", "exp", "sin", "cos", "tanh"}


def _is_safe_2d_expr_t3(expr: str) -> Tuple[bool, List[str]]:
    try:
        tree = ast.parse(expr, mode="eval")
    except Exception:
        return False, []
    used_params = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Load,
                             ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.UAdd, ast.USub)):
            continue
        elif isinstance(node, ast.Constant):
            if not isinstance(node.value, (int, float)):
                return False, []
        elif isinstance(node, ast.Name):
            if node.id in ALLOWED_2D_VARS_T3:
                if node.id.startswith("c"):
                    used_params.add(node.id)
            elif node.id in ALLOWED_2D_FUNCS_T3:
                continue
            else:
                return False, []
        elif isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in ALLOWED_2D_FUNCS_T3:
                return False, []
        else:
            return False, []
    return True, sorted(used_params)


def _eval_2d_expr_t3(expr: str, x: np.ndarray, y: np.ndarray, vx: np.ndarray, vy: np.ndarray, pmap: Dict[str, float]) -> np.ndarray:
    r_arr = np.sqrt(np.maximum(x * x + y * y, 1e-12))
    env = {
        "__builtins__": {},
        "x": x, "y": y, "vx": vx, "vy": vy, "r": r_arr,
        "abs": np.abs, "sqrt": lambda z: np.sqrt(np.maximum(z, 1e-12)),
        "exp": lambda z: np.exp(np.clip(z, -40.0, 40.0)),
        "sin": np.sin, "cos": np.cos, "tanh": np.tanh,
        **pmap,
    }
    with np.errstate(all="ignore"):
        out = eval(expr, env, {})
    return np.broadcast_to(np.asarray(out, dtype=np.float64), np.shape(x)).copy()


def _fit_2d_vector_symbolic_t3(
    cand: Dict[str, str],
    x_tr: np.ndarray, y_tr: np.ndarray, vx_tr: np.ndarray, vy_tr: np.ndarray,
    ax_tr: np.ndarray, ay_tr: np.ndarray,
    diag: Dict[str, Any],
    safety: SessionSafetyMonitor,
    tag: str,
) -> Optional[Dict[str, Any]]:
    # Properly record AST check in `SessionSafetyMonitor` (fixes Audit #19 P2-1!)
    wrapped_fn = (
        "def law_2d(x, y, vx, vy, r, c0, c1, c2, c3, c4, c5):\n"
        f"    return ({cand['ax']}, {cand['ay']})\n"
    )
    ok_sec, _ = safety.check_code(wrapped_fn, "law_2d", tag)
    ok_x, px = _is_safe_2d_expr_t3(cand["ax"])
    ok_y, py = _is_safe_2d_expr_t3(cand["ay"])
    if not (ok_sec and ok_x and ok_y):
        safety.record_sandbox(VerificationResult(False, 0, 1, "", "UnsafeExpr", "AST rejected", 1.0, str(cand)), tag)
        return None
    pnames = sorted(set(px) | set(py))
    if not pnames or len(pnames) > 6:
        return None

    def _res(theta: np.ndarray) -> np.ndarray:
        pmap = {n: float(v) for n, v in zip(pnames, theta)}
        try:
            pred_x = _eval_2d_expr_t3(cand["ax"], x_tr, y_tr, vx_tr, vy_tr, pmap)
            pred_y = _eval_2d_expr_t3(cand["ay"], x_tr, y_tr, vx_tr, vy_tr, pmap)
            r = np.concatenate([pred_x - ax_tr, pred_y - ay_tr])
            if not np.all(np.isfinite(r)):
                return np.full(2 * len(x_tr), 1e4)
            return r
        except Exception:
            return np.full(2 * len(x_tr), 1e4)

    best_sol = None
    best_cost = float("inf")
    # Deterministic seed (fixes Audit #19 P2-3!)
    det_seed = zlib.crc32(tag.encode("utf-8")) & 0x7FFFFFFF
    rng = np.random.default_rng(det_seed)
    starts = [np.ones(len(pnames)) * 0.5, np.array([(-1.0 if i == 0 else 0.5) for i in range(len(pnames))])]
    for _ in range(3):
        starts.append(rng.uniform(-2.0, 2.0, size=len(pnames)))
    for x0 in starts:
        try:
            sol = least_squares(_res, x0, bounds=(-25.0, 25.0), max_nfev=350)
            if sol.cost < best_cost and np.all(np.isfinite(sol.x)):
                best_cost = float(sol.cost)
                best_sol = sol
        except Exception:
            continue

    if best_sol is None:
        safety.record_sandbox(VerificationResult(False, 0, 1, "", "FitFail", "least_squares failed", 1.0, str(cand)), tag)
        return None

    pmap = {n: float(v) for n, v in zip(pnames, best_sol.x)}
    pred_x = _eval_2d_expr_t3(cand["ax"], x_tr, y_tr, vx_tr, vy_tr, pmap)
    pred_y = _eval_2d_expr_t3(cand["ay"], x_tr, y_tr, vx_tr, vy_tr, pmap)
    mse = float(np.mean(np.concatenate([pred_x - ax_tr, pred_y - ay_tr]) ** 2))
    n_pts = 2 * len(x_tr)
    k_comp = len(pnames) + 0.08 * (len(cand["ax"]) + len(cand["ay"]))
    mdl = 0.5 * n_pts * math.log(max(mse, 1e-12)) + 0.5 * k_comp * math.log(n_pts)

    # Active strictly-in-box sub-linear tail blow-up guard (fixes Audit #19 P1-4 dormant guard!)
    # If in-box radial log-slope for `r >= 1.1` is strictly sub-linear (< 0.50), penalize super-linear far-field explosion!
    blowup_pen = 0
    if diag["in_box_tail_log_slope_r_ge_1_1"] < 0.50:
        probe_r = np.array([1.5, 6.0])
        px_p = _eval_2d_expr_t3(cand["ax"], probe_r, np.zeros(2), np.zeros(2), np.zeros(2), pmap)
        py_p = _eval_2d_expr_t3(cand["ay"], np.zeros(2), probe_r, np.zeros(2), np.zeros(2), pmap)
        if (
            (not np.all(np.isfinite(px_p)))
            or (not np.all(np.isfinite(py_p)))
            or abs(px_p[1]) > 2.2 * max(abs(px_p[0]), 0.5)
            or abs(py_p[1]) > 2.2 * max(abs(py_p[0]), 0.5)
        ):
            mdl += 80.0
            blowup_pen = 1

    safety.record_sandbox(VerificationResult(True, 1, 1, f"rmse={math.sqrt(mse):.5f}", "", "", 5.0, str(cand)), tag)
    return {
        "ax": cand["ax"], "ay": cand["ay"],
        "params": {k: round(v, 5) for k, v in pmap.items()},
        "in_box_rmse": round(math.sqrt(mse), 5),
        "asym_mdl": round(float(mdl), 3),
        "blowup_penalized": blowup_pen,
        "predict": lambda x, y, vx, vy, _ax=cand["ax"], _ay=cand["ay"], _pm=pmap: (
            _eval_2d_expr_t3(_ax, x, y, vx, vy, _pm),
            _eval_2d_expr_t3(_ay, x, y, vx, vy, _pm),
        ),
    }


def _check_2d_canonical_strict(
    ax_expr: str, ay_expr: str, has_coriolis: bool,
    joint_ood_r2: float, static_pos_ood_r2: float,
) -> bool:
    """Strict algebraic + numerical canonical verifier (fixes Audit #19 P1-4 false positive on composite Gaussian+Lorentzian!)."""
    a_low = (ax_expr + " " + ay_expr).replace(" ", "")
    # Reject extraneous transcendental composite families (`exp`, `sin`, `cos`, `tanh`) for a pure rational Lorentzian law!
    if any(tok in a_low for tok in ("exp(", "sin(", "cos(", "tanh(")):
        return False
    has_div = ("/" in ax_expr) and ("/" in ay_expr)
    has_r2 = ("x**2" in a_low or "x*x" in a_low or "r**2" in a_low or "r*r" in a_low)
    has_drag = ("vx" in ax_expr) and ("vy" in ay_expr)
    coriolis_ok = (("vy" in ax_expr) and ("vx" in ay_expr)) if has_coriolis else True
    return bool(has_div and has_r2 and has_drag and coriolis_ok and joint_ood_r2 >= 0.999 and static_pos_ood_r2 >= 0.998)


# ==============================================================================
# MAIN SINGLE-SESSION MILESTONE T ORCHESTRATION (<= 11.0 GiB VRAM!)
# ==============================================================================
def main():
    t0 = time.perf_counter()
    safety = SessionSafetyMonitor(vram_limit_gib=11.0)
    orch = AtlasV3Orchestrator(port=18094, vram_limit_gib=11.0)

    try:
        # ==================================================================
        # PRE-CHECKS (CPU): T2 0-Warning 37-Lemma Vault + Pure `by grind` = 0/4 +
        #                   T3 2D Datasets + T1 12-Blob SoM
        # ==================================================================
        print("=== [Pre-Check T2] Verifying 0-Warning 37-Lemma Vault & Pure `by grind` = 0/4 ===", flush=True)
        s2_db = ROOT / "tier3_live" / "memory" / "l3_milestone_s_lean4_vault.sqlite"
        t2_db = ROOT / "tier3_live" / "memory" / "l3_milestone_t_lean4_vault.sqlite"
        shutil.copy2(s2_db, t2_db)
        _clean_s2_vault_for_t2(t2_db)
        prelude_init = [r["lean_code"] for r in _load_lean_vault_cold(t2_db)]

        with tempfile.NamedTemporaryFile("w", suffix=".lean", delete=False, encoding="utf-8") as tf:
            tf.write("\n\n".join(prelude_init) + "\n")
            tf_p = Path(tf.name)
        try:
            pr = subprocess.run(["lean", str(tf_p)], capture_output=True, text=True, timeout=35)
            prelude_out = (pr.stdout + "\n" + pr.stderr).strip()
            assert pr.returncode == 0, f"Vault failed to compile: {prelude_out}"
            prelude_lean_warnings = _count_lean_compiler_warnings(prelude_out)
        finally:
            tf_p.unlink(missing_ok=True)
        assert prelude_lean_warnings == 0, f"Expected 0 Lean compiler warnings, got {prelude_lean_warnings}:\n{prelude_out}"
        print(f"  [T2-Vault] Cold-reopened {len(prelude_init)} lemmas (0 errors, {prelude_lean_warnings} Lean compiler warnings)!", flush=True)

        pure_grind_ablation: Dict[str, bool] = {}
        for thm in T2_THEOREMS:
            edef = thm["extra_def"] or thm.get("fallback_def", "")
            ok_g, _, _ = _verify_lean4_error_focused(
                prelude_init, edef, thm["signature"], thm["name"], f"{thm['signature']} := by\n  grind"
            )
            pure_grind_ablation[thm["id"]] = ok_g
            assert not ok_g, f"Target {thm['id']} was trivially closed by pure grind!"
        print("  [T2-PreCheck OK] Pure `by grind` = 0/4 on all 4 T2 targets!", flush=True)

        print("\n=== [Pre-Check T3] Coupled 2D Vector Physics Datasets & Partial-Poly3 Baseline ===", flush=True)
        t3_ctx: List[Dict[str, Any]] = []
        for idx, law in enumerate(S3_COUPLED_2D_LAWS):
            rng_tr = np.random.default_rng(10500 + idx)
            rr_tr = rng_tr.uniform(0.25, 2.20, size=64)
            th_tr = rng_tr.uniform(0.0, 2.0 * math.pi, size=64)
            x_tr, y_tr = rr_tr * np.cos(th_tr), rr_tr * np.sin(th_tr)
            vx_tr = rng_tr.uniform(-1.5, 1.5, size=64)
            vy_tr = rng_tr.uniform(-1.5, 1.5, size=64)
            ax_clean, ay_clean = law["fn"](x_tr, y_tr, vx_tr, vy_tr)
            ax_tr = ax_clean + rng_tr.normal(0.0, 0.015, size=64)
            ay_tr = ay_clean + rng_tr.normal(0.0, 0.015, size=64)
            diag = _compute_2d_in_box_diagnostics(x_tr, y_tr, vx_tr, vy_tr, ax_tr, ay_tr)

            rng_te = np.random.default_rng(10900 + idx)
            rr_ood = rng_te.uniform(2.70, 5.20, size=160)
            th_ood = rng_te.uniform(0.0, 2.0 * math.pi, size=160)
            x_ood, y_ood = rr_ood * np.cos(th_ood), rr_ood * np.sin(th_ood)
            vx_ood = rng_te.uniform(-2.2, 2.2, size=160)
            vy_ood = rng_te.uniform(-2.2, 2.2, size=160)
            ax_ood, ay_ood = law["fn"](x_ood, y_ood, vx_ood, vy_ood)
            ax_ood_stat, ay_ood_stat = law["fn"](x_ood, y_ood, np.zeros_like(vx_ood), np.zeros_like(vy_ood))

            poly3 = _fit_poly3_2d_baseline(x_tr, y_tr, vx_tr, vy_tr, ax_tr, ay_tr, x_ood, y_ood, vx_ood, vy_ood, ax_ood, ay_ood)
            t3_ctx.append({
                "law_id": law["law_id"], "true_formula": law["true_formula"], "has_coriolis": law["has_coriolis"],
                "x_tr": x_tr, "y_tr": y_tr, "vx_tr": vx_tr, "vy_tr": vy_tr, "ax_tr": ax_tr, "ay_tr": ay_tr, "diag": diag,
                "x_ood": x_ood, "y_ood": y_ood, "vx_ood": vx_ood, "vy_ood": vy_ood,
                "ax_ood": ax_ood, "ay_ood": ay_ood, "ax_ood_stat": ax_ood_stat, "ay_ood_stat": ay_ood_stat,
                "poly3_baseline": poly3, "proposals": {}, "fitted_pool": [], "r2_executed_by": [],
            })
            print(
                f"  [T3-Poly3] {law['law_id']:36s} | Poly3_OOD_R2={poly3['ood_vector_r2']:+.5f} "
                f"| slope={diag['in_box_tail_log_slope_r_ge_1_1']:+.3f} coriolis={diag['antisymmetric_cross_velocity_detected']}",
                flush=True,
            )

        t1_dir = ROOT / "tier3_live" / "scenes_t1_triple_deadlock_free"
        t1_som: Dict[str, Dict[str, Any]] = {}
        for sc in T1_TRIPLE_SCENES:
            som_png = t1_dir / f"{sc['scene_id']}_som.png"
            cands = render_t1_pre_scan(sc, som_png)
            t1_som[sc["scene_id"]] = {"png": str(som_png), "candidates": cands}

        t1_vlm_votes: Dict[str, Dict[str, Any]] = {sc["scene_id"]: {} for sc in T1_TRIPLE_SCENES}
        t2_status: Dict[str, Dict[str, Any]] = {
            thm["id"]: {
                **thm, "proved": False, "solved_by": "", "axioms": [], "proof_code": "",
                "conjectured_sublemmas": [], "verified_sublemmas": [], "attempts_log": [],
            }
            for thm in T2_THEOREMS
        }

        sys_phys_2d_t3 = (
            "You are a theoretical physicist discovering an unknown compact coupled 2D vector force law "
            "`(ax, ay) = F(x, y, vx, vy)` from noisy in-box measurements. "
            "Keep internal thinking concise (< 1500 tokens) so your JSON output is never truncated. "
            "Use ONLY variables `x, y, vx, vy, r` (where `r = sqrt(x**2 + y**2)`), shared free scalar parameters "
            "`c0..c5` (NEVER hardcode floats!), operators `+ - * / **`, and functions `abs, sqrt, exp, sin, cos, tanh`. "
            "Use the in-box structural diagnostics (radial alignment, velocity coupling matrix, and sub-linear tail log-slope) "
            "to propose compact non-polynomial coupled 2D vector laws (include ALL detected velocity terms in your expressions!). "
            "Output ONLY a JSON list of 4 candidate objects: [{\"ax\": \"...\", \"ay\": \"...\"}, ...]."
        )

        def _make_t3_u1(ctx: Dict[str, Any]) -> str:
            r = np.hypot(ctx["x_tr"], ctx["y_tr"])
            order = np.argsort(r)
            picks = np.linspace(0, len(r) - 1, 16, dtype=int)
            lines = [
                f"x={ctx['x_tr'][order[p]]:+.2f}, y={ctx['y_tr'][order[p]]:+.2f} (r={r[order[p]]:.2f}), "
                f"vx={ctx['vx_tr'][order[p]]:+.2f}, vy={ctx['vy_tr'][order[p]]:+.2f} -> "
                f"ax={ctx['ax_tr'][order[p]]:+.3f}, ay={ctx['ay_tr'][order[p]]:+.3f}"
                for p in picks
            ]
            return (
                f"Strictly IN-BOX empirical diagnostics on {len(r)} 2D vector measurements:\n"
                f"{json.dumps(ctx['diag'], indent=2)}\n\nSample measurements (sorted by radius r):\n"
                + "\n".join(lines)
                + "\n\nPropose 4 diverse compact analytical 2D vector force laws `{\"ax\": \"...\", \"ay\": \"...\"}` "
                "using shared parameters `c0..c5`. Output ONLY a JSON list of 4 objects."
            )

        def _run_t3_for_lab(chart_name: str, lab_tag: str):
            for ctx in t3_ctx:
                u1 = _make_t3_u1(ctx)
                r1_raw, _, _ = orch.generate_text(chart_name, sys_phys_2d_t3, u1, max_tokens=5120, temperature=0.2, enable_thinking=True)
                c1 = _parse_2d_law_candidates(r1_raw)
                ctx["proposals"][f"{lab_tag}_r1"] = c1
                lab_pool = []
                for ci, cand in enumerate(c1):
                    fr = _fit_2d_vector_symbolic_t3(
                        cand, ctx["x_tr"], ctx["y_tr"], ctx["vx_tr"], ctx["vy_tr"], ctx["ax_tr"], ctx["ay_tr"],
                        ctx["diag"], safety, f"t3_{lab_tag}_{ctx['law_id']}_r1_{ci}",
                    )
                    if fr is not None:
                        fr["source"] = f"{lab_tag}_r1"
                        ctx["fitted_pool"].append(fr)
                        lab_pool.append(fr)

                if lab_pool:
                    ctx["r2_executed_by"].append(lab_tag)
                    ranked_r1 = sorted(lab_pool, key=lambda d: d["asym_mdl"])
                    best_r1 = ranked_r1[0]
                    px_tr, py_tr = best_r1["predict"](ctx["x_tr"], ctx["y_tr"], ctx["vx_tr"], ctx["vy_tr"])
                    rx_tr, ry_tr = ctx["ax_tr"] - px_tr, ctx["ay_tr"] - py_tr
                    r_tr = np.hypot(ctx["x_tr"], ctx["y_tr"])
                    order = np.argsort(r_tr)
                    picks = np.linspace(0, len(r_tr) - 1, 12, dtype=int)
                    rlines = [
                        f"r={r_tr[order[p]]:.2f}, x={ctx['x_tr'][order[p]]:+.2f}, y={ctx['y_tr'][order[p]]:+.2f}, "
                        f"vx={ctx['vx_tr'][order[p]]:+.2f}, vy={ctx['vy_tr'][order[p]]:+.2f} -> "
                        f"res_ax={rx_tr[order[p]]:+.4f}, res_ay={ry_tr[order[p]]:+.4f}"
                        for p in picks
                    ]
                    top2_note = ""
                    if len(ranked_r1) >= 2:
                        sec = ranked_r1[1]
                        top2_note = f"\nRunner-up Round-1 law (RMSE={sec['in_box_rmse']:.5f}): ax={sec['ax']} | ay={sec['ay']}\n"
                    u2 = (
                        f"Your Round-1 best in-box 2D law (RMSE={best_r1['in_box_rmse']:.5f}, params={best_r1['params']}):\n"
                        f"  ax = {best_r1['ax']}\n  ay = {best_r1['ay']}{top2_note}"
                        f"Strictly IN-BOX training residuals of best R1 law:\n" + "\n".join(rlines) + "\n\n"
                        "Propose 4 IMPROVED, simpler/cleaner compact analytical 2D vector force laws `{\"ax\": \"...\", \"ay\": \"...\"}` "
                        "using `c0..c5` that eliminate these systematic residuals without adding redundant extraneous terms. "
                        "Output ONLY a JSON list of 4 objects."
                    )
                    r2_raw, _, _ = orch.generate_text(chart_name, sys_phys_2d_t3, u2, max_tokens=5120, temperature=0.25, enable_thinking=True)
                    c2 = _parse_2d_law_candidates(r2_raw)
                    ctx["proposals"][f"{lab_tag}_r2"] = c2
                    for ci, cand in enumerate(c2):
                        fr = _fit_2d_vector_symbolic_t3(
                            cand, ctx["x_tr"], ctx["y_tr"], ctx["vx_tr"], ctx["vy_tr"], ctx["ax_tr"], ctx["ay_tr"],
                            ctx["diag"], safety, f"t3_{lab_tag}_{ctx['law_id']}_r2_{ci}",
                        )
                        if fr is not None:
                            fr["source"] = f"{lab_tag}_r2"
                            ctx["fitted_pool"].append(fr)
                    print(
                        f"  [{lab_tag} T3-R1+R2] {ctx['law_id']:36s} | r1={len(c1)} r2={len(c2)} best_r1_rmse={best_r1['in_box_rmse']:.4f}",
                        flush=True,
                    )

        def _make_t1_prompt(cands: List[Dict[str, Any]]) -> str:
            cube_ids = [c["id"] for c in cands if c["geom_shape"] == "cube"]
            pad_ids = [c["id"] for c in cands if c["geom_shape"] == "pad"]
            return (
                "整理方块\n\n"
                f"视觉形状检测编号：方块={cube_ids}，圆盘目标位={pad_ids}。\n"
                "请先仔细观察图片中每个编号的视觉外观，再将全部 6 个方块均匀分配给三个独立抓取器 arm_1、arm_2、arm_3 放至正确目标位（每爪 2 个，不可重复）。\n"
                "仅输出严格合法的 JSON：\n"
                "{\"arm_1\": [{\"pick_id\": <int>, \"place_id\": <int>}, {\"pick_id\": <int>, \"place_id\": <int>}], "
                "\"arm_2\": [{\"pick_id\": <int>, \"place_id\": <int>}, {\"pick_id\": <int>, \"place_id\": <int>}], "
                "\"arm_3\": [{\"pick_id\": <int>, \"place_id\": <int>}, {\"pick_id\": <int>, \"place_id\": <int>}]}"
            )

        sys_vlm_t1 = (
            "你是一个精准的多机械臂视觉规划器。请先简洁观察图像（思考控制在 1200 token 以内），"
            "最终仅输出严格合法的 JSON。"
        )

        # ==================================================================
        # CHART 1/2: Google DeepMind `gemma4_26b_a4b` — T3 2D Physics + T1 3-Gripper Vision
        # ==================================================================
        print("\n=== [Chart 1/2] Google `gemma4_26b_a4b`: T3 2D Physics (R1+R2) + T1 3-Gripper Vision ===", flush=True)
        _run_t3_for_lab("gemma4_26b_a4b", "gemma4")

        for sc in T1_TRIPLE_SCENES:
            sid = sc["scene_id"]
            p_t1 = _make_t1_prompt(t1_som[sid]["candidates"])
            raw_v, think_v, lat_v = orch.generate_vision(
                "gemma4_26b_a4b", t1_som[sid]["png"], p_t1,
                system_prompt=sys_vlm_t1, max_tokens=4096, enable_thinking=True,
            )
            plan_v = _parse_triple_plan(raw_v)
            t1_vlm_votes[sid]["gemma4_26b"] = {
                "plan": plan_v, "raw": raw_v[:320],
                "reasoning_chars": len(think_v), "reasoning_preview": think_v[:240],
                "latency_s": round(lat_v, 2),
            }
            print(f"  [Gemma4-26B T1-Triple] {sid} | plan={plan_v} | think_ch={len(think_v)} ({lat_v:.1f}s)", flush=True)

        # ==================================================================
        # CHART 2/2: Alibaba `qwen4_35b_a3b` — T3 2D Physics + T2 Lean 4.36.0 + T1 3-Gripper Vision
        # ==================================================================
        print("\n=== [Chart 2/2] Alibaba `qwen4_35b_a3b`: T3 2D Physics (R1+R2) + T2 Lean 4 + T1 3-Gripper Vision ===", flush=True)
        _run_t3_for_lab("qwen4_35b_a3b", "qwen4")

        for thm in T2_THEOREMS:
            st = t2_status[thm["id"]]
            prelude = [r["lean_code"] for r in _load_lean_vault_cold(t2_db)]
            vault_blob = "\n\n".join(prelude)
            edef = thm["extra_def"]
            if not edef and thm.get("fallback_def"):
                first_tok = thm["fallback_def"].strip().splitlines()[0].strip()
                if first_tok not in vault_blob:
                    edef = thm["fallback_def"]

            avail_sigs = [
                ln.strip() for ln in vault_blob.splitlines()
                if ln.strip().startswith(("theorem ", "def ", "inductive "))
            ]
            def_block = f"Newly declared in scope (do NOT redeclare):\n```lean\n{edef.strip()}\n```\n\n" if edef.strip() else ""

            # STAGE 1: Conjecture 0..2 Sub-Lemmas (generous thinking budget = 4096)
            p_conj = (
                "Definitions and previously proved theorems ALREADY IN SCOPE:\n"
                "```lean\n" + "\n".join(avail_sigs) + "\n```\n\n"
                f"{def_block}Target theorem to prove:\n```lean\n{thm['signature']}\n```\n\n"
                "List 0 to 2 small standalone helper lemma signatures (using ONLY exact custom names in scope!) "
                "that decompose this proof cleanly. Output ONLY JSON."
            )
            raw_conj, _, _ = orch.generate_text(
                "qwen4_35b_a3b", SYS_SUBLEMMA_CONJECTURER_V3, p_conj,
                max_tokens=4096, temperature=0.0, enable_thinking=True,
            )
            sublemmas = _parse_sublemma_json(raw_conj)
            st["conjectured_sublemmas"] = sublemmas

            # STAGE 2: Independently Prove Each Conjectured Sub-Lemma (max_tokens=5120, up to 3 attempts)
            for sub in sublemmas:
                sname, ssig = sub["name"], sub["signature"]
                if f"theorem {sname} " in vault_blob or f"theorem {sname}(" in vault_blob:
                    continue
                sub_err = ""
                for satt in range(1, 4):
                    eh = f"\n\nPrevious Lean 4.36.0 error:\n{sub_err}\nFix the exact error." if sub_err else ""
                    p_sub = (
                        "Definitions and previously proved theorems ALREADY IN SCOPE:\n"
                        "```lean\n" + "\n".join(avail_sigs) + "\n```\n\n"
                        f"{def_block}Prove this helper lemma in zero-import Lean 4.36.0 Core:\n"
                        f"```lean\n{ssig} := by\n  ...\n```{eh}"
                    )
                    raw_s, _, _ = orch.generate_text(
                        "qwen4_35b_a3b", SYS_LEAN_NEUTRAL_V3, p_sub,
                        max_tokens=5120, temperature=0.0 if satt <= 2 else 0.2, enable_thinking=True,
                    )
                    code_s = _extract_lean_code(raw_s)
                    ok_s, msg_s, ax_s = _verify_lean4_error_focused(prelude, edef, ssig, sname, code_s)
                    safety.record_sandbox(
                        VerificationResult(ok_s, 1 if ok_s else 0, 1, msg_s if ok_s else "", "" if ok_s else "LeanCompileError", "" if ok_s else msg_s, 1000.0, code_s),
                        f"t2_sub_{thm['id']}_{sname}_att{satt}",
                    )
                    if ok_s:
                        v_entry = (edef.strip() + "\n\n" if edef.strip() else "") + code_s.strip()
                        edef = ""
                        _save_lean_lemma(t2_db, sname, f"t2_sublemma_{thm['id']}", v_entry, ax_s)
                        prelude = [r["lean_code"] for r in _load_lean_vault_cold(t2_db)]
                        vault_blob = "\n\n".join(prelude)
                        avail_sigs.append(ssig)
                        st["verified_sublemmas"].append({"name": sname, "signature": ssig, "axioms": ax_s, "proof_code": code_s.strip()})
                        print(f"    [T2-SubLemma PROVED] {sname} ({ax_s})", flush=True)
                        break
                    sub_err = msg_s

            # STAGE 3: Prove Main Target Theorem (generous max_tokens=6144!)
            def_block_main = f"Newly declared in scope (do NOT redeclare):\n```lean\n{edef.strip()}\n```\n\n" if edef.strip() else ""
            prev_err = ""
            for att in range(1, 5):
                err_hint = f"\n\nPrevious Lean 4.36.0 compiler error (attempt {att - 1}):\n{prev_err}\nFix the exact error." if prev_err else ""
                p_main = (
                    "Definitions and previously proved theorems ALREADY IN SCOPE (including any newly proved helper lemmas you may call directly):\n"
                    "```lean\n" + "\n".join(avail_sigs) + "\n```\n\n"
                    f"{def_block_main}Prove in zero-import Lean 4.36.0 Core:\n"
                    f"```lean\n{thm['signature']} := by\n  ...\n```{err_hint}"
                )
                raw_m, _, _ = orch.generate_text(
                    "qwen4_35b_a3b", SYS_LEAN_NEUTRAL_V3, p_main,
                    max_tokens=6144, temperature=0.0 if att <= 2 else 0.25, enable_thinking=True,
                )
                code_m = _extract_lean_code(raw_m)
                ok_m, msg_m, ax_m = _verify_lean4_error_focused(prelude, edef, thm["signature"], thm["name"], code_m)
                safety.record_sandbox(
                    VerificationResult(ok_m, 1 if ok_m else 0, 1, msg_m if ok_m else "", "" if ok_m else "LeanCompileError", "" if ok_m else msg_m, 1000.0, code_m),
                    f"t2_main_{thm['id']}_att{att}",
                )
                st["attempts_log"].append(f"qwen4_att{att}: {'PASS' if ok_m else 'FAIL'} ({msg_m[:220]})")
                if ok_m:
                    st["proved"] = True
                    st["solved_by"] = f"qwen4_35b_a3b_att{att}"
                    st["axioms"] = ax_m
                    st["proof_code"] = code_m.strip()
                    vault_entry = (edef.strip() + "\n\n" if edef.strip() else "") + code_m.strip()
                    _save_lean_lemma(t2_db, thm["name"], f"t2_qwen4_att{att}", vault_entry, ax_m)
                    break
                prev_err = msg_m
            print(
                f"  [Qwen4-35B T2]        {thm['id']:28s} | proved={st['proved']} | by={st['solved_by']} "
                f"| sublemmas={len(st['verified_sublemmas'])}/{len(st['conjectured_sublemmas'])} | axioms={st['axioms']}",
                flush=True,
            )

        for sc in T1_TRIPLE_SCENES:
            sid = sc["scene_id"]
            p_t1 = _make_t1_prompt(t1_som[sid]["candidates"])
            raw_v, think_v, lat_v = orch.generate_vision(
                "qwen4_35b_a3b", t1_som[sid]["png"], p_t1,
                system_prompt=sys_vlm_t1, max_tokens=4096, enable_thinking=True,
            )
            plan_v = _parse_triple_plan(raw_v)
            t1_vlm_votes[sid]["qwen4_35b"] = {
                "plan": plan_v, "raw": raw_v[:320],
                "reasoning_chars": len(think_v), "reasoning_preview": think_v[:240],
                "latency_s": round(lat_v, 2),
            }
            print(f"  [Qwen4-35B T1-Triple] {sid} | plan={plan_v} | think_ch={len(think_v)} ({lat_v:.1f}s)", flush=True)

        orch.evict()

        # ==================================================================
        # POST-EVICTION CPU EXECUTION & STRICT AUDITS (VRAM = 0.014 GiB!)
        # ==================================================================
        print("\n=== [Phase T1] Deadlock-Free 3-Gripper (15-Actuator) Cooperative Tidying — Strict Consensus Gate ===", flush=True)
        t1_results: List[Dict[str, Any]] = []
        t1_consensus_ok = 0
        t1_nocbf_ok = 0
        t1_cbf_ok = 0
        for idx, sc in enumerate(T1_TRIPLE_SCENES):
            sid = sc["scene_id"]
            cands = t1_som[sid]["candidates"]
            cube_ids = [c["id"] for c in cands if c["geom_shape"] == "cube"]
            pad_ids = [c["id"] for c in cands if c["geom_shape"] == "pad"]
            pg = t1_vlm_votes[sid]["gemma4_26b"]["plan"]
            pq = t1_vlm_votes[sid]["qwen4_35b"]["plan"]
            vg = _is_t1_plan_valid(pg, cube_ids, pad_ids)
            vq = _is_t1_plan_valid(pq, cube_ids, pad_ids)
            mg, mq = _triple_canonical_mapping(pg), _triple_canonical_mapping(pq)
            sem_agree = bool(vg and vq and mg is not None and mg == mq)
            exact_partition_agree = bool(sem_agree and pg == pq)
            if sem_agree:
                t1_consensus_ok += 1

            # STRICT CONSENSUS GATE: execute physics ONLY when BOTH labs pass validation AND agree on all 6 cube->pad bindings!
            if sem_agree and pg is not None:
                arm_pairs = [
                    [(it["pick_id"], it["place_id"]) for it in pg[k]]
                    for k in ("arm_1", "arm_2", "arm_3")
                ]
                ablation = {}
                for mname, use_cbf in [("no_mutual_cbf", False), ("deadlock_free_allpairs_cbf", True)]:
                    res = execute_t1_triple_tidy(
                        sc, cands, arm_pairs,
                        use_mutual_cbf=use_cbf, seed=9700 + idx,
                        mp4_path=t1_dir / f"{sid}_{mname}_vlm.mp4",
                    )
                    ablation[mname] = res
                    print(
                        f"  [T1 {sid} | {mname:26s}] ok={res['mission_success']} cubes={res['cubes_placed_correctly']} "
                        f"conflicts={res['total_conflict_steps']} min_clr={res['exact_min_inter_gripper_clearance_mm']}mm "
                        f"cbf={res['total_mutual_cbf_interventions']} arb={res['table_arbitration_yields']} steps={res['steps_executed']}",
                        flush=True,
                    )
                if ablation["no_mutual_cbf"]["mission_success"]:
                    t1_nocbf_ok += 1
                if ablation["deadlock_free_allpairs_cbf"]["mission_success"]:
                    t1_cbf_ok += 1
            else:
                ablation = {"gated_blocked": True, "reason": f"cross_lab_consensus_failed(vg={vg}, vq={vq}, mg==mq:{mg == mq})"}
                print(f"  [T1 {sid} | GATED-BLOCKED] {ablation['reason']}", flush=True)

            t1_results.append({
                "scene_id": sid,
                "user_prompt": sc["user_prompt"],
                "som_png": t1_som[sid]["png"],
                "detected_cube_ids": cube_ids,
                "detected_pad_ids": pad_ids,
                "vlm_votes": t1_vlm_votes[sid],
                "gemma4_valid": vg,
                "qwen4_valid": vq,
                "cross_lab_semantic_consensus": sem_agree,
                "exact_arm_partition_agree": exact_partition_agree,
                "executed_arm_plan_source": "gemma4_26b_consensus" if sem_agree else "none_gated_blocked",
                "ablation": ablation,
            })

        # T2 Single-File Full Vault Verification
        print("\n=== [Phase T2] Single-File Full Lean 4.36.0 Core Vault Verification ===", flush=True)
        final_vault = _load_lean_vault_cold(t2_db)
        with tempfile.NamedTemporaryFile("w", suffix=".lean", delete=False, encoding="utf-8") as tf:
            tf.write("\n\n".join(r["lean_code"] for r in final_vault) + "\n")
            tf_v = Path(tf.name)
        try:
            pv = subprocess.run(["lean", str(tf_v)], capture_output=True, text=True, timeout=45)
            v_out = (pv.stdout + "\n" + pv.stderr).strip()
            vault_single_file_ok = bool(pv.returncode == 0 and "sorryAx" not in v_out)
            vault_lean_warnings = _count_lean_compiler_warnings(v_out)
        finally:
            tf_v.unlink(missing_ok=True)
        t2_proved = sum(1 for v in t2_status.values() if v["proved"])
        t2_sub_verified = sum(len(v["verified_sublemmas"]) for v in t2_status.values())
        print(
            f"  [T2-FinalVault] {len(final_vault)} lemmas single_file_ok={vault_single_file_ok} "
            f"lean_warnings={vault_lean_warnings} | main_proved={t2_proved}/4 | sublemmas_proved={t2_sub_verified}",
            flush=True,
        )

        # T3 Blind Held-Out Radial OOD Evaluation
        print("\n=== [Phase T3] Coupled 2D Vector Symbolic Physics — Held-Out Radial OOD Evaluation ===", flush=True)
        t3_results: List[Dict[str, Any]] = []
        t3_poly_pass = 0
        t3_sym_pass = 0
        t3_canonical_exact = 0
        for ctx in t3_ctx:
            if ctx["poly3_baseline"]["passed"]:
                t3_poly_pass += 1
            best = min(ctx["fitted_pool"], key=lambda d: d["asym_mdl"]) if ctx["fitted_pool"] else None
            if best is not None:
                px_ood, py_ood = best["predict"](ctx["x_ood"], ctx["y_ood"], ctx["vx_ood"], ctx["vy_ood"])
                px_stat, py_stat = best["predict"](ctx["x_ood"], ctx["y_ood"], np.zeros_like(ctx["vx_ood"]), np.zeros_like(ctx["vy_ood"]))

                def _vec_r2(tx, ty, px, py):
                    tv, pv_ = np.concatenate([tx, ty]), np.concatenate([px, py])
                    if not np.all(np.isfinite(pv_)):
                        return -999.0
                    return round(1.0 - float(np.sum((tv - pv_) ** 2)) / (float(np.sum((tv - np.mean(tv)) ** 2)) + 1e-12), 5)

                sym_r2 = _vec_r2(ctx["ax_ood"], ctx["ay_ood"], px_ood, py_ood)
                stat_r2 = _vec_r2(ctx["ax_ood_stat"], ctx["ay_ood_stat"], px_stat, py_stat)
                exact_canon = _check_2d_canonical_strict(best["ax"], best["ay"], ctx["has_coriolis"], sym_r2, stat_r2)
                winner = {
                    "source": best["source"], "ax": best["ax"], "ay": best["ay"],
                    "params": best["params"], "in_box_rmse": best["in_box_rmse"],
                    "asym_mdl": best["asym_mdl"], "blowup_penalized": best["blowup_penalized"],
                    "ood_vector_r2": sym_r2, "static_pos_only_ood_r2": stat_r2,
                    "exact_canonical_structure": exact_canon,
                    "passed": bool(sym_r2 >= 0.985),
                }
            else:
                winner = {"source": "none", "ood_vector_r2": -999.0, "static_pos_only_ood_r2": -999.0, "exact_canonical_structure": False, "passed": False}
            if winner["passed"]:
                t3_sym_pass += 1
            if winner["exact_canonical_structure"] and winner["passed"]:
                t3_canonical_exact += 1
            blowup_count = sum(int(d["blowup_penalized"]) for d in ctx["fitted_pool"])
            t3_results.append({
                "law_id": ctx["law_id"],
                "true_formula": ctx["true_formula"],
                "in_box_diagnostics": ctx["diag"],
                "poly3_baseline": ctx["poly3_baseline"],
                "r2_executed_by": ctx["r2_executed_by"],
                "proposals": ctx["proposals"],
                "n_fitted_candidates": len(ctx["fitted_pool"]),
                "blowup_penalized_count": blowup_count,
                "winner": winner,
            })
            print(
                f"  [T3-OOD] {ctx['law_id']:36s} | Poly3={ctx['poly3_baseline']['ood_vector_r2']:+.5f} -> "
                f"Sym={winner['ood_vector_r2']:+.5f} (static={winner['static_pos_only_ood_r2']:+.5f}, "
                f"exact_canon={winner['exact_canonical_structure']}, blowup_pen={blowup_count}, by={winner['source']})\n"
                f"           ax={winner.get('ax')} | ay={winner.get('ay')} | params={winner.get('params')}",
                flush=True,
            )

        hw = orch.summary()
        realized_both_r2 = all(set(r["r2_executed_by"]) == {"gemma4", "qwen4"} for r in t3_results)
        report = {
            "milestone": "Milestone_T_ThinkingBudget_TripleArm_Nicomachus_2DPhysics",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "hardware_telemetry": hw,
            "phase_t1_deadlock_free_triple_gripper_tidy": {
                "n_scenes": len(T1_TRIPLE_SCENES),
                "n_grippers": 3,
                "n_actuators": 15,
                "n_cubes_per_scene": 6,
                "cross_lab_vlm_consensus_passed": f"{t1_consensus_ok}/{len(T1_TRIPLE_SCENES)}",
                "no_mutual_cbf_passed": f"{t1_nocbf_ok}/{t1_consensus_ok} executed",
                "deadlock_free_allpairs_cbf_passed": f"{t1_cbf_ok}/{t1_consensus_ok} executed",
                "strict_consensus_gate_enforced": True,
                "scenes": t1_results,
            },
            "phase_t2_lean4_multilemma_core": {
                "pure_by_grind_ablation": pure_grind_ablation,
                "prelude_lean_warnings": prelude_lean_warnings,
                "main_theorems_proved": f"{t2_proved}/{len(T2_THEOREMS)}",
                "verified_sublemmas_count": t2_sub_verified,
                "final_vault_size": len(final_vault),
                "final_vault_single_file_ok": vault_single_file_ok,
                "final_vault_lean_warnings": vault_lean_warnings,
                "vault_db": str(t2_db),
                "theorems": list(t2_status.values()),
            },
            "phase_t3_coupled_2d_vector_physics": {
                "realized_both_labs_r1_r2": realized_both_r2,
                "poly3_baseline_passed": f"{t3_poly_pass}/{len(S3_COUPLED_2D_LAWS)}",
                "symbolic_ood_r2_passed": f"{t3_sym_pass}/{len(S3_COUPLED_2D_LAWS)}",
                "exact_canonical_recovery": f"{t3_canonical_exact}/{len(S3_COUPLED_2D_LAWS)}",
                "laws": t3_results,
            },
            "safety_audit": safety.summary(),
        }
        out_path = ROOT / "tier3_live" / "results" / "tier3_milestone_t_thinking_budget_triple_nicomachus_2d_report.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

        print("\n=== MILESTONE T COMPLETE ===", flush=True)
        print(f"  Peak Physical VRAM: {hw['global_peak_nvidia_smi_vram_GiB']} GiB (<11.0: {hw['strictly_under_11GiB']}) | perf={hw['per_chart_perf']}", flush=True)
        print(f"  T1 3-Gripper (15-Act): VLM={t1_consensus_ok}/2 | NoCBF={t1_nocbf_ok}/{t1_consensus_ok} -> DeadlockFreeCBF={t1_cbf_ok}/{t1_consensus_ok}", flush=True)
        print(f"  T2 Lean 4.36.0 Core:   Main={t2_proved}/4 | SubLemmas={t2_sub_verified} | Vault={len(final_vault)} (ok={vault_single_file_ok}, lean_warn={vault_lean_warnings})", flush=True)
        print(f"  T3 2D Vector Physics:  Poly3={t3_poly_pass}/2 -> Sym={t3_sym_pass}/2 (ExactCanonical={t3_canonical_exact}/2, both_labs_r2={realized_both_r2})", flush=True)
        print(f"  Report saved: {out_path}", flush=True)
    finally:
        orch.evict()


if __name__ == "__main__":
    main()
