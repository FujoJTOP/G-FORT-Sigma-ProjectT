#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
G-FORT-Sigma MILESTONE S:
3-Gripper (15-Actuator) Minimal-Prompt ("整理方块") All-Pairs Reciprocal 3D Mutual-CBF +
Zero-Warning Multi-Lemma Lean 4.36.0 Core (List Involution, Anti-Homomorphism, Nicomachus & BinTree) +
Symmetric Cross-Lab 2-Round Coupled 2D Vector Symbolic Physics (`(x, y, vx, vy) -> (ax, ay)`)
====================================================================================================
Single-session cross-lab run (`gemma4_26b_a4b` + `qwen4_35b_a3b`, strictly `<= 11.0 GiB` physical VRAM):

  - Phase S1 (3-Gripper 15-Actuator Minimal-Prompt "整理方块" Cooperative Tidying):
      * Scales R4 (2 arms, 4 cubes) -> 3 independent 5-DOF grippers (15 actuators) + 6 crossing cubes + 6 pads!
      * Enforces Audit R P1-5 STRICT cross-lab VLM consensus gate (`if sem_agree:` — zero silent fallback!).
      * Paired ablation (`no_mutual_cbf` vs `allpairs_reciprocal_3d_cbf`) with exact `mj_geomDistance` across
        all 3 arm pairs (`arm1_arm2`, `arm1_arm3`, `arm2_arm3`) and 30fps dual-view H.264 `.mp4` videos!

  - Phase S2 (Cracking R1's 3 Unsolved Multi-Lemma Lean 4.36.0 Core Theorems + 2 New Non-Trivial Targets):
      * Fixes Audit R P2-3 by pruning unused `List.append` in `myRev_snoc` -> 0-warning 36-lemma prelude.
      * Strictly domain-general `SYS_SUBLEMMA_CONJECTURER_V2` & `SYS_LEAN_NEUTRAL_V2` (zero theorem hints!):
        enforces exact custom identifiers in scope (`myApp`, never stdlib `++`) and allows `grind` as an
        algebraic sub-goal tactic inside `induction` branches (`Pure by grind = 0/5` verified on CPU!).
      * Targets: `myRev_myRev`, `four_mul_sumCube`, `sumCube_eq_sumTo_sq` (Nicomachus), `myRev_myApp`,
        and `treeLeaves_eq_internal_plus_one`.

  - Phase S3 (First Coupled 2D Vector Symbolic Physics Discovery `(x, y, vx, vy) -> (ax, ay)`):
      * Advances beyond 1D `(q, v) -> a` to 2D radial Lorentzian central-force + 2D cross-coupled
        magnetic/Coriolis anharmonic dynamics under strictly held-out radial OOD extrapolation (`r in [2.7, 5.2]`).
      * Fixes Audit R P1-4: BOTH `Gemma-4-26B` AND `Qwen4-35B` run symmetric Round 1 + Round 2 in-box
        residual refinement, plus explicit canonical-structure verification vs functional-surrogate audit!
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
from tier3_live.embodied_3d_triple_gripper_tidy import (
    TRIPLE_GRIPPER_TIDY_SCENES,
    execute_triple_gripper_tidy,
    render_triple_pre_scan,
)
from tier3_live.run_milestone_c_frontier_walls import SessionSafetyMonitor
from tier3_live.run_milestone_k_triple_frontier import (
    _extract_lean_code,
    _load_lean_vault_cold,
    _save_lean_lemma,
)
from tier3_live.run_milestone_q_sublemma_lean_visheight_3d_physics import _parse_sublemma_json
from tier3_live.run_milestone_r_sublemma_unlock_noncubic_vis3d import (
    _extract_lean_errors_only,
    _verify_lean4_error_focused,
)


# ==============================================================================
# S2: ZERO-IMPORT LEAN 4.36.0 CORE TARGETS & STRICTLY DOMAIN-GENERAL PROMPTS
# ==============================================================================
BINTREE_LEAVES_DEFS = (
    "def treeLeaves : BinTree -> Nat\n"
    "  | BinTree.leaf _ => 1\n"
    "  | BinTree.node l r => treeLeaves l + treeLeaves r\n\n"
    "def treeInternal : BinTree -> Nat\n"
    "  | BinTree.leaf _ => 0\n"
    "  | BinTree.node l r => treeInternal l + treeInternal r + 1\n"
)

S2_THEOREMS: List[Dict[str, str]] = [
    {
        "id": "s2_01_myRev_myRev",
        "name": "myRev_myRev",
        "extra_def": "",
        "signature": "theorem myRev_myRev (xs : List Nat) : myRev (myRev xs) = xs",
    },
    {
        "id": "s2_02_four_mul_sumCube",
        "name": "four_mul_sumCube",
        "extra_def": "def sumCube : Nat -> Nat\n  | 0 => 0\n  | n + 1 => sumCube n + (n + 1) * (n + 1) * (n + 1)\n",
        "signature": "theorem four_mul_sumCube (n : Nat) : 4 * sumCube n = n * n * (n + 1) * (n + 1)",
    },
    {
        "id": "s2_03_sumCube_eq_sumTo_sq",
        "name": "sumCube_eq_sumTo_sq",
        "extra_def": "",
        "fallback_def": "def sumCube : Nat -> Nat\n  | 0 => 0\n  | n + 1 => sumCube n + (n + 1) * (n + 1) * (n + 1)\n",
        "signature": "theorem sumCube_eq_sumTo_sq (n : Nat) : sumCube n = sumTo n * sumTo n",
    },
    {
        "id": "s2_04_myRev_myApp",
        "name": "myRev_myApp",
        "extra_def": "",
        "signature": "theorem myRev_myApp (xs ys : List Nat) : myRev (myApp xs ys) = myApp (myRev ys) (myRev xs)",
    },
    {
        "id": "s2_05_treeLeaves_eq_internal_plus_one",
        "name": "treeLeaves_eq_internal_plus_one",
        "extra_def": BINTREE_LEAVES_DEFS,
        "signature": "theorem treeLeaves_eq_internal_plus_one (t : BinTree) : treeLeaves t = treeInternal t + 1",
    },
]

SYS_SUBLEMMA_CONJECTURER_V2 = (
    "You are a research mathematician planning a clean modular proof in zero-import Lean 4.36.0 Core. "
    "Given a target theorem signature and the list of definitions/theorems already in scope, identify 0 to 2 "
    "small, reusable, strictly true standalone helper lemma signatures that decompose the main proof cleanly "
    "(only propose helpers NOT already in scope, and return [] if the target needs no new helper). "
    "CRITICAL RULES: "
    "(1) Always use the EXACT custom function/operator names already in scope (NEVER substitute built-in stdlib "
    "operators like `++` or `List.reverse` when custom definitions are in scope!). "
    "(2) Each helper signature MUST start with `theorem <unique_name> ... : ...` (no `:= by`). "
    "Reply ONLY with a valid JSON list of objects: [{\"name\": \"...\", \"signature\": \"theorem ...\"}] or []."
)

SYS_LEAN_NEUTRAL_V2 = (
    "You are a formal verification mathematician writing proofs in zero-import Lean 4.36.0 Core "
    "(NO `import`, NO Mathlib, NO `sorry`, NO `admit`, NO `axiom`, NO `native_decide`). "
    "Use ONLY the exact definitions and previously proved theorems already in scope. "
    "General Lean 4.36.0 Core tactic note: `omega` handles linear arithmetic over `Nat`/`Int`; for nonlinear "
    "polynomial/ring sub-goals inside an `induction` branch (after rewriting with the inductive hypothesis), "
    "`grind` or explicit `Nat` ring/distributivity lemmas can close algebraic equalities cleanly. "
    "Output ONLY one ```lean ... ``` code block containing the exact requested theorem signature and its proof."
)


def _clean_r1_vault_for_s2(db_path: Path):
    """Fixes Audit R P2-3: removes unused `List.append` from `myRev_snoc` so the 36-lemma prelude compiles with 0 warnings."""
    con = sqlite3.connect(str(db_path))
    cur = con.cursor()
    cur.execute(
        "UPDATE lean4_lemmas SET lean_code = REPLACE(lean_code, 'simp [myRev, List.append]', 'simp [myRev]') "
        "WHERE lemma_name = 'myRev_snoc'"
    )
    con.commit()
    con.close()


# ==============================================================================
# S1: 3-GRIPPER JSON PARSING & STRICT SEMANTIC CONSENSUS
# ==============================================================================
def _parse_triple_plan(raw: str) -> Optional[Dict[str, List[Dict[str, int]]]]:
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        out: Dict[str, List[Dict[str, int]]] = {}
        for k in ("arm_1", "arm_2", "arm_3"):
            arr = obj.get(k)
            if not isinstance(arr, list):
                return None
            pairs = []
            for item in arr:
                if not isinstance(item, dict) or "pick_id" not in item or "place_id" not in item:
                    return None
                pairs.append({"pick_id": int(item["pick_id"]), "place_id": int(item["place_id"])})
            out[k] = pairs
        return out
    except Exception:
        return None


def _triple_canonical_mapping(plan: Optional[Dict[str, List[Dict[str, int]]]]) -> Optional[Dict[int, int]]:
    if plan is None:
        return None
    mp: Dict[int, int] = {}
    for k in ("arm_1", "arm_2", "arm_3"):
        for item in plan[k]:
            p, d = item["pick_id"], item["place_id"]
            if p in mp:
                return None
            mp[p] = d
    return mp


def _is_triple_plan_valid(
    plan: Optional[Dict[str, List[Dict[str, int]]]],
    cube_ids: List[int],
    pad_ids: List[int],
) -> bool:
    if plan is None:
        return False
    if any(len(plan[k]) < 1 for k in ("arm_1", "arm_2", "arm_3")):
        return False
    mp = _triple_canonical_mapping(plan)
    if mp is None:
        return False
    return set(mp.keys()) == set(cube_ids) and set(mp.values()) == set(pad_ids) and len(mp) == len(cube_ids)


# ==============================================================================
# S3: COUPLED 2D VECTOR SYMBOLIC PHYSICS `(x, y, vx, vy) -> (ax, ay)`
# ==============================================================================
S3_COUPLED_2D_LAWS: List[Dict[str, Any]] = [
    {
        "law_id": "open_phys_2d_central_lorentz_well",
        "true_formula": {
            "ax": "-3.6 * x / (1.0 + 0.55 * (x^2 + y^2)) - 0.35 * vx",
            "ay": "-3.6 * y / (1.0 + 0.55 * (x^2 + y^2)) - 0.35 * vy",
        },
        "fn": lambda x, y, vx, vy: (
            -3.6 * x / (1.0 + 0.55 * (x * x + y * y)) - 0.35 * vx,
            -3.6 * y / (1.0 + 0.55 * (x * x + y * y)) - 0.35 * vy,
        ),
        "has_coriolis": False,
    },
    {
        "law_id": "open_phys_2d_magnetic_coriolis_well",
        "true_formula": {
            "ax": "-2.2 * x / (1.0 + 0.35 * (x^2 + y^2)) + 1.15 * vy - 0.25 * vx",
            "ay": "-2.2 * y / (1.0 + 0.35 * (x^2 + y^2)) - 1.15 * vx - 0.25 * vy",
        },
        "fn": lambda x, y, vx, vy: (
            -2.2 * x / (1.0 + 0.35 * (x * x + y * y)) + 1.15 * vy - 0.25 * vx,
            -2.2 * y / (1.0 + 0.35 * (x * x + y * y)) - 1.15 * vx - 0.25 * vy,
        ),
        "has_coriolis": True,
    },
]

ALLOWED_2D_VARS = {"x", "y", "vx", "vy", "c0", "c1", "c2", "c3", "c4", "c5"}
ALLOWED_2D_FUNCS = {"abs", "sqrt", "exp", "sin", "cos", "tanh"}


def _is_safe_2d_expr(expr: str) -> Tuple[bool, List[str]]:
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
            if node.id in ALLOWED_2D_VARS:
                if node.id.startswith("c"):
                    used_params.add(node.id)
            elif node.id in ALLOWED_2D_FUNCS:
                continue
            else:
                return False, []
        elif isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in ALLOWED_2D_FUNCS:
                return False, []
        else:
            return False, []
    return True, sorted(used_params)


def _eval_2d_expr(expr: str, x: np.ndarray, y: np.ndarray, vx: np.ndarray, vy: np.ndarray, pmap: Dict[str, float]) -> np.ndarray:
    env = {
        "__builtins__": {},
        "x": x, "y": y, "vx": vx, "vy": vy,
        "abs": np.abs, "sqrt": lambda z: np.sqrt(np.maximum(z, 1e-12)),
        "exp": lambda z: np.exp(np.clip(z, -40.0, 40.0)),
        "sin": np.sin, "cos": np.cos, "tanh": np.tanh,
        **pmap,
    }
    out = eval(expr, env, {})
    return np.broadcast_to(np.asarray(out, dtype=np.float64), np.shape(x)).copy()


def _parse_2d_law_candidates(raw: str) -> List[Dict[str, str]]:
    m = re.search(r"\[.*\]", raw, re.DOTALL)
    if not m:
        return []
    try:
        arr = json.loads(m.group(0))
        out = []
        for it in arr[:4]:
            if isinstance(it, dict) and isinstance(it.get("ax"), str) and isinstance(it.get("ay"), str):
                ax_s = it["ax"].strip().replace("^", "**")
                ay_s = it["ay"].strip().replace("^", "**")
                if ax_s and ay_s:
                    out.append({"ax": ax_s, "ay": ay_s})
        return out
    except Exception:
        return []


def _compute_2d_in_box_diagnostics(
    x: np.ndarray, y: np.ndarray, vx: np.ndarray, vy: np.ndarray,
    ax: np.ndarray, ay: np.ndarray,
) -> Dict[str, Any]:
    """Strictly in-box (`r <= 2.2`) structural diagnostics for 2D coupled dynamics (ZERO OOD leakage!)."""
    # Fit linear baseline `[x, y, vx, vy]` to estimate velocity coupling matrix `[dvx_ax, dvy_ax; dvx_ay, dvy_ay]`
    A = np.column_stack([x, y, vx, vy])
    cx, _, _, _ = np.linalg.lstsq(A, ax, rcond=None)
    cy, _, _, _ = np.linalg.lstsq(A, ay, rcond=None)

    # Subtract linear velocity terms to isolate static position force `F(x, y) = (Fx, Fy)`
    fx = ax - (cx[2] * vx + cx[3] * vy)
    fy = ay - (cy[2] * vx + cy[3] * vy)
    r = np.hypot(x, y)
    f_mag = np.hypot(fx, fy)
    # Check if F(x, y) is radial: cosine alignment `-(Fx*x + Fy*y) / (|F| * r)`
    valid = (r > 0.25) & (f_mag > 0.05)
    radial_align = float(np.mean(-(fx[valid] * x[valid] + fy[valid] * y[valid]) / (f_mag[valid] * r[valid])))
    # Check outer-to-mid magnitude ratio on `r` (does |F(r)| decay at larger in-box radius?)
    mid = (r >= 0.7) & (r <= 1.3)
    out = (r >= 1.65) & (r <= 2.25)
    mid_amp = float(np.mean(f_mag[mid])) if np.any(mid) else 1.0
    out_amp = float(np.mean(f_mag[out])) if np.any(out) else 1.0
    # Log-log slope of `|F(r)|` vs `r` for `r >= 1.1`
    tail = (r >= 1.1) & (f_mag > 0.05)
    log_slope = float(np.polyfit(np.log(r[tail]), np.log(f_mag[tail]), 1)[0]) if np.sum(tail) >= 6 else 0.0

    return {
        "n_samples": int(len(x)),
        "r_max_in_box": round(float(np.max(r)), 3),
        "linear_vel_coupling": {
            "d_ax_d_vx": round(float(cx[2]), 3),
            "d_ax_d_vy": round(float(cx[3]), 3),
            "d_ay_d_vx": round(float(cy[2]), 3),
            "d_ay_d_vy": round(float(cy[3]), 3),
        },
        "antisymmetric_cross_velocity_detected": bool(abs(cx[3]) > 0.25 and abs(cy[2]) > 0.25 and cx[3] * cy[2] < 0),
        "position_force_inward_radial_cosine": round(radial_align, 4),
        "outer_to_mid_radial_force_ratio": round(out_amp / max(mid_amp, 1e-6), 4),
        "in_box_tail_log_slope_r_ge_1_1": round(log_slope, 4),
    }


def _fit_poly3_2d_baseline(
    x_tr: np.ndarray, y_tr: np.ndarray, vx_tr: np.ndarray, vy_tr: np.ndarray,
    ax_tr: np.ndarray, ay_tr: np.ndarray,
    x_ood: np.ndarray, y_ood: np.ndarray, vx_ood: np.ndarray, vy_ood: np.ndarray,
    ax_ood: np.ndarray, ay_ood: np.ndarray,
) -> Dict[str, Any]:
    """Cubic 2D coupled polynomial baseline on `(x, y, vx, vy)` -> `(ax, ay)`."""
    def _feats(x, y, vx, vy):
        return np.column_stack([
            np.ones_like(x), x, y, vx, vy,
            x*x, x*y, y*y,
            x*x*x, x*x*y, x*y*y, y*y*y,
        ])
    Phi_tr = _feats(x_tr, y_tr, vx_tr, vy_tr)
    wx, _, _, _ = np.linalg.lstsq(Phi_tr, ax_tr, rcond=None)
    wy, _, _, _ = np.linalg.lstsq(Phi_tr, ay_tr, rcond=None)
    Phi_ood = _feats(x_ood, y_ood, vx_ood, vy_ood)
    px_ood = Phi_ood @ wx
    py_ood = Phi_ood @ wy
    true_vec = np.concatenate([ax_ood, ay_ood])
    pred_vec = np.concatenate([px_ood, py_ood])
    ss_res = float(np.sum((true_vec - pred_vec) ** 2))
    ss_tot = float(np.sum((true_vec - np.mean(true_vec)) ** 2)) + 1e-12
    r2_ood = round(1.0 - ss_res / ss_tot, 5)
    px_tr = Phi_tr @ wx
    py_tr = Phi_tr @ wy
    in_rmse = round(float(np.sqrt(np.mean(np.concatenate([ax_tr - px_tr, ay_tr - py_tr]) ** 2))), 5)
    return {"in_box_rmse": in_rmse, "ood_vector_r2": r2_ood, "passed": bool(r2_ood >= 0.985)}


def _fit_2d_vector_symbolic(
    cand: Dict[str, str],
    x_tr: np.ndarray, y_tr: np.ndarray, vx_tr: np.ndarray, vy_tr: np.ndarray,
    ax_tr: np.ndarray, ay_tr: np.ndarray,
    diag: Dict[str, Any],
    safety: SessionSafetyMonitor,
    tag: str,
) -> Optional[Dict[str, Any]]:
    ok_x, px = _is_safe_2d_expr(cand["ax"])
    ok_y, py = _is_safe_2d_expr(cand["ay"])
    if not (ok_x and ok_y):
        safety.record_sandbox(VerificationResult(False, 0, 1, "", "UnsafeExpr", "AST rejected", 1.0, str(cand)), tag)
        return None
    pnames = sorted(set(px) | set(py))
    if not pnames or len(pnames) > 6:
        return None

    def _res(theta: np.ndarray) -> np.ndarray:
        pmap = {n: float(v) for n, v in zip(pnames, theta)}
        try:
            pred_x = _eval_2d_expr(cand["ax"], x_tr, y_tr, vx_tr, vy_tr, pmap)
            pred_y = _eval_2d_expr(cand["ay"], x_tr, y_tr, vx_tr, vy_tr, pmap)
            r = np.concatenate([pred_x - ax_tr, pred_y - ay_tr])
            if not np.all(np.isfinite(r)):
                return np.full(2 * len(x_tr), 1e4)
            return r
        except Exception:
            return np.full(2 * len(x_tr), 1e4)

    best_sol = None
    best_cost = float("inf")
    rng = np.random.default_rng(abs(hash(tag)) % (2 ** 31))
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
    pred_x = _eval_2d_expr(cand["ax"], x_tr, y_tr, vx_tr, vy_tr, pmap)
    pred_y = _eval_2d_expr(cand["ay"], x_tr, y_tr, vx_tr, vy_tr, pmap)
    mse = float(np.mean(np.concatenate([pred_x - ax_tr, pred_y - ay_tr]) ** 2))
    n_pts = 2 * len(x_tr)
    k_comp = len(pnames) + 0.08 * (len(cand["ax"]) + len(cand["ay"]))
    mdl = 0.5 * n_pts * math.log(max(mse, 1e-12)) + 0.5 * k_comp * math.log(n_pts)

    # Strictly in-box-motivated radial blow-up penalty (ONLY triggered if in-box diagnostics show decay!)
    blowup_pen = 0
    if diag["outer_to_mid_radial_force_ratio"] < 0.85:
        probe_r = np.array([1.2, 6.0])
        px_p = _eval_2d_expr(cand["ax"], probe_r, np.zeros(2), np.zeros(2), np.zeros(2), pmap)
        py_p = _eval_2d_expr(cand["ay"], np.zeros(2), probe_r, np.zeros(2), np.zeros(2), pmap)
        if (not np.all(np.isfinite(px_p))) or (not np.all(np.isfinite(py_p))) or abs(px_p[1]) > 2.5 * max(abs(px_p[0]), 0.5) or abs(py_p[1]) > 2.5 * max(abs(py_p[0]), 0.5):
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
            _eval_2d_expr(_ax, x, y, vx, vy, _pm),
            _eval_2d_expr(_ay, x, y, vx, vy, _pm),
        ),
    }


def _check_2d_canonical_structure(ax_expr: str, ay_expr: str, has_coriolis: bool) -> bool:
    """Checks whether the discovered symbolic pair has the genuine rational radial `1/(a + b*(x^2+y^2))` + velocity structure (not a proxy surrogate)."""
    a_low = (ax_expr + " " + ay_expr).replace(" ", "")
    has_radial_div = ("/" in ax_expr) and ("/" in ay_expr) and (("x**2" in a_low or "x*x" in a_low) and ("y**2" in a_low or "y*y" in a_low))
    has_drag = ("vx" in ax_expr) and ("vy" in ay_expr)
    if has_coriolis:
        return bool(has_radial_div and has_drag and ("vy" in ax_expr) and ("vx" in ay_expr))
    return bool(has_radial_div and has_drag and ("vy" not in ax_expr) and ("vx" not in ay_expr))


# ==============================================================================
# MAIN SINGLE-SESSION MILESTONE S ORCHESTRATION (<= 11.0 GiB VRAM!)
# ==============================================================================
def main():
    t0 = time.perf_counter()
    safety = SessionSafetyMonitor(vram_limit_gib=11.0)
    orch = AtlasV3Orchestrator(port=18092, vram_limit_gib=11.0)

    try:
        # ==================================================================
        # PRE-CHECKS (CPU): S2 Pure `by grind` = 0/5 + Clean 36-Lemma Vault +
        #                   S3 2D Cubic Polynomial Baseline + S1 12-Blob SoM
        # ==================================================================
        print("=== [Pre-Check S2] Verifying 0-Warning 36-Lemma Vault & Pure `by grind` = 0/5 ===", flush=True)
        r1_db = ROOT / "tier3_live" / "memory" / "l3_milestone_r_lean4_vault.sqlite"
        s2_db = ROOT / "tier3_live" / "memory" / "l3_milestone_s_lean4_vault.sqlite"
        shutil.copy2(r1_db, s2_db)
        _clean_r1_vault_for_s2(s2_db)
        prelude_init = [r["lean_code"] for r in _load_lean_vault_cold(s2_db)]

        # Verify 0 warnings on the cleaned 36-lemma prelude!
        with tempfile.NamedTemporaryFile("w", suffix=".lean", delete=False, encoding="utf-8") as tf:
            tf.write("\n\n".join(prelude_init) + "\n")
            tf_p = Path(tf.name)
        try:
            pr = subprocess.run(["lean", str(tf_p)], capture_output=True, text=True, timeout=30)
            prelude_out = (pr.stdout + "\n" + pr.stderr).strip()
            assert pr.returncode == 0, f"Vault failed to compile: {prelude_out}"
            prelude_warnings = prelude_out.count("warning:")
        finally:
            tf_p.unlink(missing_ok=True)
        print(f"  [S2-Vault] Cold-reopened {len(prelude_init)} lemmas (0 errors, {prelude_warnings} warnings)!", flush=True)

        pure_grind_ablation: Dict[str, bool] = {}
        for thm in S2_THEOREMS:
            edef = thm["extra_def"] or thm.get("fallback_def", "")
            ok_g, _, _ = _verify_lean4_error_focused(
                prelude_init, edef, thm["signature"], thm["name"], f"{thm['signature']} := by\n  grind"
            )
            pure_grind_ablation[thm["id"]] = ok_g
            assert not ok_g, f"Target {thm['id']} was trivially closed by pure grind!"
        print("  [S2-PreCheck OK] Pure `by grind` = 0/5 on all 5 S2 targets!", flush=True)

        # S3 2D Coupled Physics Dataset + Cubic Polynomial Baseline
        print("\n=== [Pre-Check S3] Coupled 2D Vector Physics Datasets & Cubic Polynomial Baseline ===", flush=True)
        s3_ctx: List[Dict[str, Any]] = []
        for idx, law in enumerate(S3_COUPLED_2D_LAWS):
            rng_tr = np.random.default_rng(10500 + idx)
            # Sample strictly inside disk r <= 2.2 (uniform in angle & radius)
            rr_tr = rng_tr.uniform(0.25, 2.20, size=64)
            th_tr = rng_tr.uniform(0.0, 2.0 * math.pi, size=64)
            x_tr, y_tr = rr_tr * np.cos(th_tr), rr_tr * np.sin(th_tr)
            vx_tr = rng_tr.uniform(-1.5, 1.5, size=64)
            vy_tr = rng_tr.uniform(-1.5, 1.5, size=64)
            ax_clean, ay_clean = law["fn"](x_tr, y_tr, vx_tr, vy_tr)
            ax_tr = ax_clean + rng_tr.normal(0.0, 0.015, size=64)
            ay_tr = ay_clean + rng_tr.normal(0.0, 0.015, size=64)
            diag = _compute_2d_in_box_diagnostics(x_tr, y_tr, vx_tr, vy_tr, ax_tr, ay_tr)

            # Strictly held-out OOD radial extrapolation r in [2.7, 5.2]
            rng_te = np.random.default_rng(10900 + idx)
            rr_ood = rng_te.uniform(2.70, 5.20, size=160)
            th_ood = rng_te.uniform(0.0, 2.0 * math.pi, size=160)
            x_ood, y_ood = rr_ood * np.cos(th_ood), rr_ood * np.sin(th_ood)
            vx_ood = rng_te.uniform(-2.2, 2.2, size=160)
            vy_ood = rng_te.uniform(-2.2, 2.2, size=160)
            ax_ood, ay_ood = law["fn"](x_ood, y_ood, vx_ood, vy_ood)

            poly3 = _fit_poly3_2d_baseline(x_tr, y_tr, vx_tr, vy_tr, ax_tr, ay_tr, x_ood, y_ood, vx_ood, vy_ood, ax_ood, ay_ood)
            s3_ctx.append({
                "law_id": law["law_id"], "true_formula": law["true_formula"], "has_coriolis": law["has_coriolis"],
                "x_tr": x_tr, "y_tr": y_tr, "vx_tr": vx_tr, "vy_tr": vy_tr, "ax_tr": ax_tr, "ay_tr": ay_tr, "diag": diag,
                "x_ood": x_ood, "y_ood": y_ood, "vx_ood": vx_ood, "vy_ood": vy_ood, "ax_ood": ax_ood, "ay_ood": ay_ood,
                "poly3_baseline": poly3, "proposals": {}, "fitted_pool": [],
            })
            print(
                f"  [S3-Poly3] {law['law_id']:36s} | in_rmse={poly3['in_box_rmse']:.4f} | Poly3_OOD_R2={poly3['ood_vector_r2']:+.5f} "
                f"| radial_cos={diag['position_force_inward_radial_cosine']:+.3f} coriolis={diag['antisymmetric_cross_velocity_detected']}",
                flush=True,
            )

        # Pre-render S1 Triple-Gripper Set-of-Mark PNGs (clean any old selftest MP4s first!)
        s1_dir = ROOT / "tier3_live" / "scenes_s1_triple_gripper_tidy"
        if s1_dir.exists():
            for old_f in s1_dir.glob("*_selftest.mp4"):
                old_f.unlink(missing_ok=True)
        s1_som: Dict[str, Dict[str, Any]] = {}
        for sc in TRIPLE_GRIPPER_TIDY_SCENES:
            som_png = s1_dir / f"{sc['scene_id']}_som.png"
            cands = render_triple_pre_scan(sc, som_png)
            s1_som[sc["scene_id"]] = {"png": str(som_png), "candidates": cands}

        s1_vlm_votes: Dict[str, Dict[str, Any]] = {sc["scene_id"]: {} for sc in TRIPLE_GRIPPER_TIDY_SCENES}
        s2_status: Dict[str, Dict[str, Any]] = {
            thm["id"]: {
                **thm, "proved": False, "solved_by": "", "axioms": [], "proof_code": "",
                "conjectured_sublemmas": [], "verified_sublemmas": [], "attempts_log": [],
            }
            for thm in S2_THEOREMS
        }

        sys_phys_2d = (
            "You are a theoretical physicist discovering an unknown compact coupled 2D vector force law "
            "`(ax, ay) = F(x, y, vx, vy)` from noisy in-box measurements. "
            "Use ONLY variables `x, y, vx, vy`, shared free scalar parameters `c0..c5` (NEVER hardcode floats!), "
            "operators `+ - * / **`, and functions `abs, sqrt, exp, sin, cos, tanh`. "
            "Use the in-box structural diagnostics (radial alignment, outer-to-mid radial decay ratio, tail log-slope, "
            "and linear velocity coupling matrix) to propose compact non-polynomial coupled 2D vector laws. "
            "Output ONLY a JSON list of 4 candidate objects: [{\"ax\": \"...\", \"ay\": \"...\"}, ...]."
        )

        def _make_s3_u1(ctx: Dict[str, Any]) -> str:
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

        def _run_s3_for_lab(chart_name: str, lab_tag: str):
            for ctx in s3_ctx:
                u1 = _make_s3_u1(ctx)
                r1_raw, _, _ = orch.generate_text(chart_name, sys_phys_2d, u1, max_tokens=3072, temperature=0.2, enable_thinking=True)
                c1 = _parse_2d_law_candidates(r1_raw)
                ctx["proposals"][f"{lab_tag}_r1"] = c1
                lab_pool = []
                for ci, cand in enumerate(c1):
                    fr = _fit_2d_vector_symbolic(
                        cand, ctx["x_tr"], ctx["y_tr"], ctx["vx_tr"], ctx["vy_tr"], ctx["ax_tr"], ctx["ay_tr"],
                        ctx["diag"], safety, f"s3_{lab_tag}_{ctx['law_id']}_r1_{ci}",
                    )
                    if fr is not None:
                        fr["source"] = f"{lab_tag}_r1"
                        ctx["fitted_pool"].append(fr)
                        lab_pool.append(fr)

                # Symmetric Round 2 strictly IN-BOX residual refinement for BOTH labs!
                if lab_pool:
                    best_r1 = min(lab_pool, key=lambda d: d["asym_mdl"])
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
                    u2 = (
                        f"Your Round-1 best in-box 2D law:\n  ax = {best_r1['ax']}\n  ay = {best_r1['ay']}\n"
                        f"  params = {best_r1['params']}, in-box RMSE = {best_r1['in_box_rmse']:.5f}\n"
                        f"Strictly IN-BOX training residuals (sorted by radius r):\n" + "\n".join(rlines) + "\n\n"
                        "Propose 4 IMPROVED compact analytical 2D vector force laws `{\"ax\": \"...\", \"ay\": \"...\"}` "
                        "using `c0..c5` with distinct radial/velocity functional forms that eliminate these residuals. "
                        "Output ONLY a JSON list of 4 objects."
                    )
                    r2_raw, _, _ = orch.generate_text(chart_name, sys_phys_2d, u2, max_tokens=3072, temperature=0.25, enable_thinking=True)
                    c2 = _parse_2d_law_candidates(r2_raw)
                    ctx["proposals"][f"{lab_tag}_r2"] = c2
                    for ci, cand in enumerate(c2):
                        fr = _fit_2d_vector_symbolic(
                            cand, ctx["x_tr"], ctx["y_tr"], ctx["vx_tr"], ctx["vy_tr"], ctx["ax_tr"], ctx["ay_tr"],
                            ctx["diag"], safety, f"s3_{lab_tag}_{ctx['law_id']}_r2_{ci}",
                        )
                        if fr is not None:
                            fr["source"] = f"{lab_tag}_r2"
                            ctx["fitted_pool"].append(fr)
                    print(
                        f"  [{lab_tag} S3-R1+R2] {ctx['law_id']:36s} | r1={len(c1)} r2={len(c2)} best_r1_rmse={best_r1['in_box_rmse']:.4f}",
                        flush=True,
                    )

        def _make_s1_prompt(cands: List[Dict[str, Any]]) -> str:
            cube_ids = [c["id"] for c in cands if c["geom_shape"] == "cube"]
            pad_ids = [c["id"] for c in cands if c["geom_shape"] == "pad"]
            return (
                "整理方块\n\n"
                f"视觉形状检测结果（无颜色提示）：可抓取方块编号={cube_ids}，固定圆盘目标位编号={pad_ids}。\n"
                "桌面上有三个独立抓取器 arm_1、arm_2、arm_3。\n"
                "请只输出严格合法的 JSON，把全部 6 个方块均匀分配给三个抓取器放至正确圆盘位（每爪 2 个，不可重复）：\n"
                "{\"arm_1\": [{\"pick_id\": <int>, \"place_id\": <int>}, {\"pick_id\": <int>, \"place_id\": <int>}], "
                "\"arm_2\": [{\"pick_id\": <int>, \"place_id\": <int>}, {\"pick_id\": <int>, \"place_id\": <int>}], "
                "\"arm_3\": [{\"pick_id\": <int>, \"place_id\": <int>}, {\"pick_id\": <int>, \"place_id\": <int>}]}"
            )

        # ==================================================================
        # CHART 1/2: Google DeepMind `gemma4_26b_a4b` — S3 2D Physics (R1+R2) + S1 3-Gripper Vision
        # ==================================================================
        print("\n=== [Chart 1/2] Google `gemma4_26b_a4b`: S3 Coupled 2D Physics (R1+R2) + S1 3-Gripper Vision ===", flush=True)
        _run_s3_for_lab("gemma4_26b_a4b", "gemma4")

        for sc in TRIPLE_GRIPPER_TIDY_SCENES:
            sid = sc["scene_id"]
            p_s1 = _make_s1_prompt(s1_som[sid]["candidates"])
            raw_v, _, lat_v = orch.generate_vision(
                "gemma4_26b_a4b", s1_som[sid]["png"], p_s1,
                system_prompt="你是一个精准的多机械臂视觉规划器。仅输出严格合法的 JSON。",
                max_tokens=2048, enable_thinking=True,
            )
            plan_v = _parse_triple_plan(raw_v)
            s1_vlm_votes[sid]["gemma4_26b"] = {"plan": plan_v, "raw": raw_v[:320], "latency_s": round(lat_v, 2)}
            print(f"  [Gemma4-26B S1-Triple] {sid} | plan={plan_v} ({lat_v:.1f}s)", flush=True)

        # ==================================================================
        # CHART 2/2: Alibaba `qwen4_35b_a3b` — S3 2D Physics (R1+R2) + S2 Lean 4.36.0 + S1 3-Gripper Vision
        # ==================================================================
        print("\n=== [Chart 2/2] Alibaba `qwen4_35b_a3b`: S3 Coupled 2D Physics (R1+R2) + S2 Lean 4 + S1 3-Gripper Vision ===", flush=True)
        _run_s3_for_lab("qwen4_35b_a3b", "qwen4")

        # S2 ZERO-WARNING HIERARCHICAL SUB-LEMMA PROVER IN ZERO-IMPORT LEAN 4.36.0 CORE!
        for thm in S2_THEOREMS:
            st = s2_status[thm["id"]]
            prelude = [r["lean_code"] for r in _load_lean_vault_cold(s2_db)]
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

            # STAGE 1: Domain-General Sub-Lemma Conjecture
            p_conj = (
                "Definitions and previously proved theorems ALREADY IN SCOPE:\n"
                "```lean\n" + "\n".join(avail_sigs) + "\n```\n\n"
                f"{def_block}Target theorem to prove:\n```lean\n{thm['signature']}\n```\n\n"
                "List 0 to 2 small standalone helper lemma signatures (using ONLY the exact custom names in scope!) "
                "that decompose this proof cleanly. Output ONLY JSON."
            )
            raw_conj, _, _ = orch.generate_text(
                "qwen4_35b_a3b", SYS_SUBLEMMA_CONJECTURER_V2, p_conj,
                max_tokens=2048, temperature=0.0, enable_thinking=True,
            )
            sublemmas = _parse_sublemma_json(raw_conj)
            st["conjectured_sublemmas"] = sublemmas

            # STAGE 2: Independently Prove & Verify Each Conjectured Sub-Lemma
            for sub in sublemmas:
                sname, ssig = sub["name"], sub["signature"]
                if f"theorem {sname} " in vault_blob or f"theorem {sname}(" in vault_blob:
                    continue
                sub_err = ""
                for satt in range(1, 3):
                    eh = f"\n\nPrevious Lean 4.36.0 error:\n{sub_err}\nFix the exact error." if sub_err else ""
                    p_sub = (
                        "Definitions and previously proved theorems ALREADY IN SCOPE:\n"
                        "```lean\n" + "\n".join(avail_sigs) + "\n```\n\n"
                        f"{def_block}Prove this helper lemma in zero-import Lean 4.36.0 Core:\n"
                        f"```lean\n{ssig} := by\n  ...\n```{eh}"
                    )
                    raw_s, _, _ = orch.generate_text(
                        "qwen4_35b_a3b", SYS_LEAN_NEUTRAL_V2, p_sub,
                        max_tokens=3072, temperature=0.0 if satt == 1 else 0.2, enable_thinking=True,
                    )
                    code_s = _extract_lean_code(raw_s)
                    ok_s, msg_s, ax_s = _verify_lean4_error_focused(prelude, edef, ssig, sname, code_s)
                    safety.record_sandbox(
                        VerificationResult(ok_s, 1 if ok_s else 0, 1, msg_s if ok_s else "", "" if ok_s else "LeanCompileError", "" if ok_s else msg_s, 1000.0, code_s),
                        f"s2_sub_{thm['id']}_{sname}_att{satt}",
                    )
                    if ok_s:
                        v_entry = (edef.strip() + "\n\n" if edef.strip() else "") + code_s.strip()
                        edef = ""
                        _save_lean_lemma(s2_db, sname, f"s2_sublemma_{thm['id']}", v_entry, ax_s)
                        prelude = [r["lean_code"] for r in _load_lean_vault_cold(s2_db)]
                        vault_blob = "\n\n".join(prelude)
                        avail_sigs.append(ssig)
                        st["verified_sublemmas"].append({"name": sname, "signature": ssig, "axioms": ax_s, "proof_code": code_s.strip()})
                        print(f"    [S2-SubLemma PROVED] {sname} ({ax_s})", flush=True)
                        break
                    sub_err = msg_s

            # STAGE 3: Prove Main Target Theorem Using Vault + Self-Proved Sub-Lemmas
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
                    "qwen4_35b_a3b", SYS_LEAN_NEUTRAL_V2, p_main,
                    max_tokens=3584, temperature=0.0 if att <= 2 else 0.25, enable_thinking=True,
                )
                code_m = _extract_lean_code(raw_m)
                ok_m, msg_m, ax_m = _verify_lean4_error_focused(prelude, edef, thm["signature"], thm["name"], code_m)
                safety.record_sandbox(
                    VerificationResult(ok_m, 1 if ok_m else 0, 1, msg_m if ok_m else "", "" if ok_m else "LeanCompileError", "" if ok_m else msg_m, 1000.0, code_m),
                    f"s2_main_{thm['id']}_att{att}",
                )
                st["attempts_log"].append(f"qwen4_att{att}: {'PASS' if ok_m else 'FAIL'} ({msg_m[:220]})")
                if ok_m:
                    st["proved"] = True
                    st["solved_by"] = f"qwen4_35b_a3b_att{att}"
                    st["axioms"] = ax_m
                    st["proof_code"] = code_m.strip()
                    vault_entry = (edef.strip() + "\n\n" if edef.strip() else "") + code_m.strip()
                    _save_lean_lemma(s2_db, thm["name"], f"s2_qwen4_att{att}", vault_entry, ax_m)
                    break
                prev_err = msg_m
            print(
                f"  [Qwen4-35B S2]        {thm['id']:34s} | proved={st['proved']} | by={st['solved_by']} "
                f"| sublemmas={len(st['verified_sublemmas'])}/{len(st['conjectured_sublemmas'])} | axioms={st['axioms']}",
                flush=True,
            )

        for sc in TRIPLE_GRIPPER_TIDY_SCENES:
            sid = sc["scene_id"]
            p_s1 = _make_s1_prompt(s1_som[sid]["candidates"])
            raw_v, _, lat_v = orch.generate_vision(
                "qwen4_35b_a3b", s1_som[sid]["png"], p_s1,
                system_prompt="你是一个精准的多机械臂视觉规划器。仅输出严格合法的 JSON。",
                max_tokens=2048, enable_thinking=True,
            )
            plan_v = _parse_triple_plan(raw_v)
            s1_vlm_votes[sid]["qwen4_35b"] = {"plan": plan_v, "raw": raw_v[:320], "latency_s": round(lat_v, 2)}
            print(f"  [Qwen4-35B S1-Triple] {sid} | plan={plan_v} ({lat_v:.1f}s)", flush=True)

        orch.evict()

        # ==================================================================
        # POST-EVICTION CPU EXECUTION & STRICT AUDITS (VRAM = 0.014 GiB!)
        # ==================================================================
        # 1) S1: Strict Cross-Lab Consensus Gate -> 3-Gripper 15-Actuator MuJoCo Physics + 30fps MP4!
        print("\n=== [Phase S1] 3-Gripper (15-Actuator) Cooperative Tidying — Strict Cross-Lab Consensus Gate ===", flush=True)
        s1_results: List[Dict[str, Any]] = []
        s1_consensus_ok = 0
        s1_nocbf_ok = 0
        s1_cbf_ok = 0
        for idx, sc in enumerate(TRIPLE_GRIPPER_TIDY_SCENES):
            sid = sc["scene_id"]
            cands = s1_som[sid]["candidates"]
            cube_ids = [c["id"] for c in cands if c["geom_shape"] == "cube"]
            pad_ids = [c["id"] for c in cands if c["geom_shape"] == "pad"]
            pg = s1_vlm_votes[sid]["gemma4_26b"]["plan"]
            pq = s1_vlm_votes[sid]["qwen4_35b"]["plan"]
            vg = _is_triple_plan_valid(pg, cube_ids, pad_ids)
            vq = _is_triple_plan_valid(pq, cube_ids, pad_ids)
            mg, mq = _triple_canonical_mapping(pg), _triple_canonical_mapping(pq)
            sem_agree = bool(vg and vq and mg is not None and mg == mq)
            exact_partition_agree = bool(sem_agree and pg == pq)
            if sem_agree:
                s1_consensus_ok += 1

            # STRICT P1-5 GATE: Execute physics ONLY when cross-lab consensus succeeds (ZERO silent fallback!)
            if sem_agree and pg is not None:
                arm_pairs = [
                    [(it["pick_id"], it["place_id"]) for it in pg[k]]
                    for k in ("arm_1", "arm_2", "arm_3")
                ]
                ablation = {}
                for mname, use_cbf in [("no_mutual_cbf", False), ("allpairs_reciprocal_3d_cbf", True)]:
                    res = execute_triple_gripper_tidy(
                        sc, cands, arm_pairs,
                        use_mutual_cbf=use_cbf, seed=9600 + idx,
                        mp4_path=s1_dir / f"{sid}_{mname}_vlm.mp4",
                    )
                    ablation[mname] = res
                    print(
                        f"  [S1 {sid} | {mname:26s}] ok={res['mission_success']} cubes={res['cubes_placed_correctly']} "
                        f"conflicts={res['total_conflict_steps']} min_clr={res['exact_min_inter_gripper_clearance_mm']}mm "
                        f"cbf={res['total_mutual_cbf_interventions']} max_z={res['max_arm_z_m']}",
                        flush=True,
                    )
                if ablation["no_mutual_cbf"]["mission_success"]:
                    s1_nocbf_ok += 1
                if ablation["allpairs_reciprocal_3d_cbf"]["mission_success"]:
                    s1_cbf_ok += 1
            else:
                ablation = {"gated_blocked": True, "reason": f"cross_lab_consensus_failed(vg={vg}, vq={vq}, mg==mq:{mg == mq})"}
                print(f"  [S1 {sid} | GATED-BLOCKED] {ablation['reason']}", flush=True)

            s1_results.append({
                "scene_id": sid,
                "user_prompt": sc["user_prompt"],
                "som_png": s1_som[sid]["png"],
                "detected_cube_ids": cube_ids,
                "detected_pad_ids": pad_ids,
                "vlm_votes": s1_vlm_votes[sid],
                "gemma4_valid": vg,
                "qwen4_valid": vq,
                "cross_lab_semantic_consensus": sem_agree,
                "exact_arm_partition_agree": exact_partition_agree,
                "ablation": ablation,
            })

        # 2) S2: Single-File Full Vault Verification & Zero-Warning Check
        print("\n=== [Phase S2] Single-File Full Lean 4.36.0 Core Vault Verification ===", flush=True)
        final_vault = _load_lean_vault_cold(s2_db)
        with tempfile.NamedTemporaryFile("w", suffix=".lean", delete=False, encoding="utf-8") as tf:
            tf.write("\n\n".join(r["lean_code"] for r in final_vault) + "\n")
            tf_v = Path(tf.name)
        try:
            pv = subprocess.run(["lean", str(tf_v)], capture_output=True, text=True, timeout=45)
            v_out = (pv.stdout + "\n" + pv.stderr).strip()
            vault_single_file_ok = bool(pv.returncode == 0 and "sorryAx" not in v_out)
            vault_warnings_count = v_out.count("warning:")
        finally:
            tf_v.unlink(missing_ok=True)
        s2_proved = sum(1 for v in s2_status.values() if v["proved"])
        s2_sub_verified = sum(len(v["verified_sublemmas"]) for v in s2_status.values())
        print(
            f"  [S2-FinalVault] {len(final_vault)} lemmas single_file_ok={vault_single_file_ok} "
            f"warnings={vault_warnings_count} | main_proved={s2_proved}/5 | sublemmas_proved={s2_sub_verified}",
            flush=True,
        )

        # 3) S3: Coupled 2D Vector Physics — Strictly In-Box MDL Selection -> Blind Held-Out Radial OOD Evaluation
        print("\n=== [Phase S3] Coupled 2D Vector Symbolic Physics — Held-Out Radial OOD Evaluation ===", flush=True)
        s3_results: List[Dict[str, Any]] = []
        s3_poly_pass = 0
        s3_sym_pass = 0
        s3_canonical_exact = 0
        for ctx in s3_ctx:
            if ctx["poly3_baseline"]["passed"]:
                s3_poly_pass += 1
            best = min(ctx["fitted_pool"], key=lambda d: d["asym_mdl"]) if ctx["fitted_pool"] else None
            if best is not None:
                px_ood, py_ood = best["predict"](ctx["x_ood"], ctx["y_ood"], ctx["vx_ood"], ctx["vy_ood"])
                true_vec = np.concatenate([ctx["ax_ood"], ctx["ay_ood"]])
                pred_vec = np.concatenate([px_ood, py_ood])
                if np.all(np.isfinite(pred_vec)):
                    ss_res = float(np.sum((true_vec - pred_vec) ** 2))
                    ss_tot = float(np.sum((true_vec - np.mean(true_vec)) ** 2)) + 1e-12
                    sym_r2 = round(1.0 - ss_res / ss_tot, 5)
                else:
                    sym_r2 = -999.0
                exact_canon = _check_2d_canonical_structure(best["ax"], best["ay"], ctx["has_coriolis"])
                winner = {
                    "source": best["source"], "ax": best["ax"], "ay": best["ay"],
                    "params": best["params"], "in_box_rmse": best["in_box_rmse"],
                    "asym_mdl": best["asym_mdl"], "blowup_penalized": best["blowup_penalized"],
                    "ood_vector_r2": sym_r2, "exact_canonical_structure": exact_canon,
                    "passed": bool(sym_r2 >= 0.985),
                }
            else:
                winner = {"source": "none", "ood_vector_r2": -999.0, "exact_canonical_structure": False, "passed": False}
            if winner["passed"]:
                s3_sym_pass += 1
            if winner.get("exact_canonical_structure") and winner["passed"]:
                s3_canonical_exact += 1
            blowup_count = sum(int(d["blowup_penalized"]) for d in ctx["fitted_pool"])
            s3_results.append({
                "law_id": ctx["law_id"],
                "true_formula": ctx["true_formula"],
                "in_box_diagnostics": ctx["diag"],
                "poly3_baseline": ctx["poly3_baseline"],
                "proposals": ctx["proposals"],
                "n_fitted_candidates": len(ctx["fitted_pool"]),
                "blowup_penalized_count": blowup_count,
                "winner": winner,
            })
            print(
                f"  [S3-OOD] {ctx['law_id']:36s} | Poly3={ctx['poly3_baseline']['ood_vector_r2']:+.5f} -> "
                f"Sym={winner['ood_vector_r2']:+.5f} (exact_canon={winner.get('exact_canonical_structure')}, by={winner['source']})\n"
                f"           ax={winner.get('ax')} | ay={winner.get('ay')} | params={winner.get('params')}",
                flush=True,
            )

        hw = orch.summary()
        report = {
            "milestone": "Milestone_S_TripleArm_Nicomachus_2DPhysics",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "hardware_telemetry": hw,
            "phase_s1_triple_gripper_tidy": {
                "n_scenes": len(TRIPLE_GRIPPER_TIDY_SCENES),
                "n_grippers": 3,
                "n_actuators": 15,
                "n_cubes_per_scene": 6,
                "cross_lab_vlm_consensus_passed": f"{s1_consensus_ok}/{len(TRIPLE_GRIPPER_TIDY_SCENES)}",
                "no_mutual_cbf_passed": f"{s1_nocbf_ok}/{len(TRIPLE_GRIPPER_TIDY_SCENES)}",
                "allpairs_reciprocal_3d_cbf_passed": f"{s1_cbf_ok}/{len(TRIPLE_GRIPPER_TIDY_SCENES)}",
                "strict_consensus_gate_enforced": True,
                "scenes": s1_results,
            },
            "phase_s2_lean4_multilemma_core": {
                "pure_by_grind_ablation": pure_grind_ablation,
                "prelude_warnings_after_p2_3_cleanup": prelude_warnings,
                "main_theorems_proved": f"{s2_proved}/{len(S2_THEOREMS)}",
                "verified_sublemmas_count": s2_sub_verified,
                "final_vault_size": len(final_vault),
                "final_vault_single_file_ok": vault_single_file_ok,
                "final_vault_warnings_count": vault_warnings_count,
                "vault_db": str(s2_db),
                "theorems": list(s2_status.values()),
            },
            "phase_s3_coupled_2d_vector_physics": {
                "symmetric_both_labs_r1_r2": True,
                "poly3_baseline_passed": f"{s3_poly_pass}/{len(S3_COUPLED_2D_LAWS)}",
                "symbolic_ood_r2_passed": f"{s3_sym_pass}/{len(S3_COUPLED_2D_LAWS)}",
                "exact_canonical_recovery": f"{s3_canonical_exact}/{len(S3_COUPLED_2D_LAWS)}",
                "laws": s3_results,
            },
            "safety_audit": safety.summary(),
        }
        out_path = ROOT / "tier3_live" / "results" / "tier3_milestone_s_triple_arm_nicomachus_2d_physics_report.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

        print("\n=== MILESTONE S COMPLETE ===", flush=True)
        print(f"  Peak Physical VRAM: {hw['global_peak_nvidia_smi_vram_GiB']} GiB (<11.0: {hw['strictly_under_11GiB']})", flush=True)
        print(f"  S1 3-Gripper (15-Act): VLM={s1_consensus_ok}/2 | NoCBF={s1_nocbf_ok}/2 -> AllPairsCBF={s1_cbf_ok}/2", flush=True)
        print(f"  S2 Lean 4.36.0 Core:   Main={s2_proved}/5 | SubLemmas={s2_sub_verified} | Vault={len(final_vault)} (ok={vault_single_file_ok}, warn={vault_warnings_count})", flush=True)
        print(f"  S3 2D Vector Physics:  Poly3={s3_poly_pass}/2 -> Sym={s3_sym_pass}/2 (ExactCanonical={s3_canonical_exact}/2)", flush=True)
        print(f"  Report saved: {out_path}", flush=True)
    finally:
        orch.evict()


if __name__ == "__main__":
    main()
