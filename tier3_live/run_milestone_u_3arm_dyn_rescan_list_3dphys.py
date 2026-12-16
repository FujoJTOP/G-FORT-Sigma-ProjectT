#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
G-FORT-Sigma MILESTONE U:
3-Gripper (15-Actuator) Dynamic Pure-RGB 50 Hz Moving-Hazard CBF + Closed-Loop Mid-Execution
3-Cube Shift Visual Re-Scan + Progressive 0-Warning Lean 4.36.0 Core (`47+` Lemmas) +
First Coupled 3D Vector Symbolic Physics Discovery (`(x, y, z, vx, vy, vz) -> (ax, ay, az)`)
=============================================================================================
Single-session cross-lab run (`gemma4_26b_a4b` + `qwen4_35b_a3b`, strictly `<= 11.0 GiB` VRAM),
closing ALL Audit #20 P1/P2 caveats (`P1-2` guarded `extra_def`, `P1-4` per-call `fallback_used` +
`reasoning_chars` + raw preview archiving, `P2-1` unassigned tabletop cube contact telemetry):

  - Phase U1 (3-Gripper 15-Actuator Pure-RGB Moving-Hazard CBF + Closed-Loop Mid-Execution Re-Scan):
      * Strict cross-lab VLM consensus (`if sem_agree:`) on minimal prompt `"整理方块"` + geometric IDs.
      * 3-way ablation (`open_loop_no_cbf` vs `rescan_no_cbf` vs `full_3arm_vis_haz_rescan_cbf`) across
        `N = 2` crossing 6-cube scenes with moving dark-steel hazard sphere (pure-RGB 50 Hz triangulated,
        ZERO mocap reads!) + unannounced `11–14 cm` mid-execution shift of all 3 Wave-2 cubes + 30fps MP4s!

  - Phase U2 (0-Warning Progressive Lean 4.36.0 Core Vault — Closing `four_mul_sumCube` & List Laws):
      * Fixes Audit #20 P1-2 permanently (never redeclares `extra_def` if already present in vault!).
      * Targets (`Pure by grind = 0/5`): `four_mul_sumCube`, `myApp_nil_right`, `myRev_myApp`,
        `myRev_myRev`, and `treeSize_eq_leaves_plus_internal`.

  - Phase U3 (First Coupled 3D Vector Symbolic Physics `(x, y, z, vx, vy, vz) -> (ax, ay, az)`):
      * Law 1: 3D softened Plummer gravitational well + isotropic drag (`1 / (1 + b*r^2)^(3/2)`).
      * Law 2: 3D Lorentz magnetic trap (`v × B` with `B = (0, 0, Bz)` -> anisotropic `ax/ay` coupling,
        ZERO magnetic term in `az`!) + 3D Lorentzian confining well + isotropic drag.
      * Strict held-out 3D spherical radial OOD extrapolation (`r in [2.7, 5.2]` vs in-box `r <= 2.2`),
        symmetric R1+R2 for BOTH labs with robust JSON extraction + per-call raw/fallback archiving!
"""

from __future__ import annotations
import ast
import json
import math
import re
import shutil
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
from tier3_live.embodied_3d_triple_arm_dynamic_rescan import (
    U1_TRIPLE_DYNAMIC_SCENES,
    execute_u1_triple_dynamic_rescan,
    render_u1_pre_scan,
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
    _parse_triple_plan,
    _triple_canonical_mapping,
)
from tier3_live.run_milestone_t_thinking_budget_triple_nicomachus_2d import (
    SYS_LEAN_NEUTRAL_V3,
    SYS_SUBLEMMA_CONJECTURER_V3,
    _count_lean_compiler_warnings,
    _is_t1_plan_valid,
)


# ==============================================================================
# U2: PROGRESSIVE 0-WARNING LEAN 4.36.0 CORE TARGETS (Pure `by grind` = 0/5)
# ==============================================================================
U2_THEOREMS: List[Dict[str, str]] = [
    {
        "id": "u2_01_four_mul_sumCube",
        "name": "four_mul_sumCube",
        "extra_def": "",  # `sumCube` is already in vault! (Fixes Audit #20 P1-2!)
        "signature": "theorem four_mul_sumCube (n : Nat) : 4 * sumCube n = n * n * (n + 1) * (n + 1)",
    },
    {
        "id": "u2_02_myApp_nil_right",
        "name": "myApp_nil_right",
        "extra_def": "",
        "signature": "theorem myApp_nil_right (xs : List Nat) : myApp xs [] = xs",
    },
    {
        "id": "u2_03_myRev_myApp",
        "name": "myRev_myApp",
        "extra_def": "",
        "signature": "theorem myRev_myApp (xs ys : List Nat) : myRev (myApp xs ys) = myApp (myRev ys) (myRev xs)",
    },
    {
        "id": "u2_04_myRev_myRev",
        "name": "myRev_myRev",
        "extra_def": "",
        "signature": "theorem myRev_myRev (xs : List Nat) : myRev (myRev xs) = xs",
    },
    {
        "id": "u2_05_treeSize_eq_leaves_plus_internal",
        "name": "treeSize_eq_leaves_plus_internal",
        "extra_def": "",
        "signature": "theorem treeSize_eq_leaves_plus_internal (t : BinTree) : treeSize t = treeLeaves t + treeInternal t",
    },
]


# ==============================================================================
# U3: COUPLED 3D VECTOR SYMBOLIC PHYSICS `(x, y, z, vx, vy, vz) -> (ax, ay, az)`
# ==============================================================================
U3_COUPLED_3D_LAWS: List[Dict[str, Any]] = [
    {
        "law_id": "open_phys_3d_plummer_gravity_drag",
        "true_formula": {
            "ax": "-4.2 * x / (1.0 + 0.45 * (x^2 + y^2 + z^2))^1.5 - 0.30 * vx",
            "ay": "-4.2 * y / (1.0 + 0.45 * (x^2 + y^2 + z^2))^1.5 - 0.30 * vy",
            "az": "-4.2 * z / (1.0 + 0.45 * (x^2 + y^2 + z^2))^1.5 - 0.30 * vz",
        },
        "fn": lambda x, y, z, vx, vy, vz: (
            -4.2 * x / ((1.0 + 0.45 * (x * x + y * y + z * z)) ** 1.5) - 0.30 * vx,
            -4.2 * y / ((1.0 + 0.45 * (x * x + y * y + z * z)) ** 1.5) - 0.30 * vy,
            -4.2 * z / ((1.0 + 0.45 * (x * x + y * y + z * z)) ** 1.5) - 0.30 * vz,
        ),
        "has_magnetic": False,
    },
    {
        "law_id": "open_phys_3d_lorentz_magnetic_trap",
        "true_formula": {
            "ax": "-2.4 * x / (1.0 + 0.40 * (x^2 + y^2 + z^2)) + 1.30 * vy - 0.25 * vx",
            "ay": "-2.4 * y / (1.0 + 0.40 * (x^2 + y^2 + z^2)) - 1.30 * vx - 0.25 * vy",
            "az": "-2.4 * z / (1.0 + 0.40 * (x^2 + y^2 + z^2)) - 0.25 * vz",
        },
        "fn": lambda x, y, z, vx, vy, vz: (
            -2.4 * x / (1.0 + 0.40 * (x * x + y * y + z * z)) + 1.30 * vy - 0.25 * vx,
            -2.4 * y / (1.0 + 0.40 * (x * x + y * y + z * z)) - 1.30 * vx - 0.25 * vy,
            -2.4 * z / (1.0 + 0.40 * (x * x + y * y + z * z)) - 0.25 * vz,
        ),
        "has_magnetic": True,
    },
]

ALLOWED_3D_VARS = {"x", "y", "z", "vx", "vy", "vz", "r", "c0", "c1", "c2", "c3", "c4", "c5"}
ALLOWED_3D_FUNCS = {"abs", "sqrt", "exp", "sin", "cos", "tanh"}


def _is_safe_3d_expr(expr: str) -> Tuple[bool, List[str]]:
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
            if node.id in ALLOWED_3D_VARS:
                if node.id.startswith("c"):
                    used_params.add(node.id)
            elif node.id in ALLOWED_3D_FUNCS:
                continue
            else:
                return False, []
        elif isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in ALLOWED_3D_FUNCS:
                return False, []
        else:
            return False, []
    return True, sorted(used_params)


def _eval_3d_expr(
    expr: str,
    x: np.ndarray, y: np.ndarray, z: np.ndarray,
    vx: np.ndarray, vy: np.ndarray, vz: np.ndarray,
    pmap: Dict[str, float],
) -> np.ndarray:
    r_arr = np.sqrt(np.maximum(x * x + y * y + z * z, 1e-12))
    env = {
        "__builtins__": {},
        "x": x, "y": y, "z": z, "vx": vx, "vy": vy, "vz": vz, "r": r_arr,
        "abs": np.abs, "sqrt": lambda u: np.sqrt(np.maximum(u, 1e-12)),
        "exp": lambda u: np.exp(np.clip(u, -40.0, 40.0)),
        "sin": np.sin, "cos": np.cos, "tanh": np.tanh,
        **pmap,
    }
    with np.errstate(all="ignore"):
        out = eval(expr, env, {})
    return np.broadcast_to(np.asarray(out, dtype=np.float64), np.shape(x)).copy()


def _parse_3d_law_candidates(raw: str) -> List[Dict[str, str]]:
    """Robustly parses JSON list (or dict-wrapped list, stripping markdown fences & trailing commas)."""
    txt = raw.strip()
    if "```" in txt:
        blocks = re.findall(r"```(?:json)?\s*(.*?)```", txt, re.DOTALL | re.IGNORECASE)
        if blocks:
            txt = blocks[-1].strip()
    # Try JSON array first, then individual object extraction
    m = re.search(r"\[.*\]", txt, re.DOTALL)
    parsed = None
    if m:
        s = re.sub(r",\s*([\]}])", r"\1", m.group(0))
        try:
            parsed = json.loads(s)
        except Exception:
            parsed = None
    if parsed is None:
        objs = re.findall(r"\{[^{}]*\"ax\"[^{}]*\"ay\"[^{}]*\"az\"[^{}]*\}", txt, re.DOTALL)
        parsed = []
        for o in objs:
            try:
                parsed.append(json.loads(re.sub(r",\s*}", "}", o)))
            except Exception:
                continue
    out: List[Dict[str, str]] = []
    if isinstance(parsed, list):
        for it in parsed[:4]:
            if isinstance(it, dict) and all(isinstance(it.get(k), str) for k in ("ax", "ay", "az")):
                ax_s = it["ax"].strip().replace("^", "**")
                ay_s = it["ay"].strip().replace("^", "**")
                az_s = it["az"].strip().replace("^", "**")
                if ax_s and ay_s and az_s:
                    out.append({"ax": ax_s, "ay": ay_s, "az": az_s})
    return out


def _compute_3d_in_box_diagnostics(
    x: np.ndarray, y: np.ndarray, z: np.ndarray,
    vx: np.ndarray, vy: np.ndarray, vz: np.ndarray,
    ax: np.ndarray, ay: np.ndarray, az: np.ndarray,
) -> Dict[str, Any]:
    """Strictly in-box (`r <= 2.2`) structural diagnostics for 3D coupled vector dynamics (ZERO OOD leakage!)."""
    A = np.column_stack([x, y, z, vx, vy, vz])
    cx, _, _, _ = np.linalg.lstsq(A, ax, rcond=None)
    cy, _, _, _ = np.linalg.lstsq(A, ay, rcond=None)
    cz, _, _, _ = np.linalg.lstsq(A, az, rcond=None)

    fx = ax - (cx[3] * vx + cx[4] * vy + cx[5] * vz)
    fy = ay - (cy[3] * vx + cy[4] * vy + cy[5] * vz)
    fz = az - (cz[3] * vx + cz[4] * vy + cz[5] * vz)
    r = np.sqrt(x * x + y * y + z * z)
    f_mag = np.sqrt(fx * fx + fy * fy + fz * fz)
    valid = (r > 0.25) & (f_mag > 0.05)
    radial_cos = float(np.mean(-(fx[valid] * x[valid] + fy[valid] * y[valid] + fz[valid] * z[valid]) / (f_mag[valid] * r[valid])))
    tail = (r >= 1.1) & (f_mag > 0.05)
    log_slope = float(np.polyfit(np.log(r[tail]), np.log(f_mag[tail]), 1)[0]) if np.sum(tail) >= 6 else 0.0

    return {
        "n_samples": int(len(x)),
        "r_max_in_box": round(float(np.max(r)), 3),
        "linear_velocity_jacobian_3x3": {
            "d_ax": {"vx": round(float(cx[3]), 3), "vy": round(float(cx[4]), 3), "vz": round(float(cx[5]), 3)},
            "d_ay": {"vx": round(float(cy[3]), 3), "vy": round(float(cy[4]), 3), "vz": round(float(cy[5]), 3)},
            "d_az": {"vx": round(float(cz[3]), 3), "vy": round(float(cz[4]), 3), "vz": round(float(cz[5]), 3)},
        },
        "xy_magnetic_cross_velocity_detected": bool(abs(cx[4]) > 0.25 and abs(cy[3]) > 0.25 and cx[4] * cy[3] < 0 and abs(cz[3]) < 0.15 and abs(cz[4]) < 0.15),
        "position_force_3d_inward_radial_cosine": round(radial_cos, 4),
        "in_box_tail_log_slope_r_ge_1_1": round(log_slope, 4),
    }


def _fit_poly3_3d_baseline(
    x_tr, y_tr, z_tr, vx_tr, vy_tr, vz_tr, ax_tr, ay_tr, az_tr,
    x_ood, y_ood, z_ood, vx_ood, vy_ood, vz_ood, ax_ood, ay_ood, az_ood,
) -> Dict[str, Any]:
    """3D partial cubic baseline (degree-3 in `(x, y, z)` + linear in `(vx, vy, vz)`)."""
    def _feats(x, y, z, vx, vy, vz):
        r2 = x * x + y * y + z * z
        return np.column_stack([
            np.ones_like(x), x, y, z, vx, vy, vz,
            x*x, y*y, z*z, x*y, x*z, y*z,
            x*r2, y*r2, z*r2, x*x*x, y*y*y, z*z*z,
        ])
    Phi_tr = _feats(x_tr, y_tr, z_tr, vx_tr, vy_tr, vz_tr)
    Phi_ood = _feats(x_ood, y_ood, z_ood, vx_ood, vy_ood, vz_ood)
    preds_ood, preds_tr = [], []
    for target in (ax_tr, ay_tr, az_tr):
        w, _, _, _ = np.linalg.lstsq(Phi_tr, target, rcond=None)
        preds_tr.append(Phi_tr @ w)
        preds_ood.append(Phi_ood @ w)
    tv = np.concatenate([ax_ood, ay_ood, az_ood])
    pv = np.concatenate(preds_ood)
    r2_ood = round(1.0 - float(np.sum((tv - pv) ** 2)) / (float(np.sum((tv - np.mean(tv)) ** 2)) + 1e-12), 5)
    tr_rmse = round(float(np.sqrt(np.mean(np.concatenate([ax_tr - preds_tr[0], ay_tr - preds_tr[1], az_tr - preds_tr[2]]) ** 2))), 5)
    return {"in_box_rmse": tr_rmse, "ood_vector_r2": r2_ood, "passed": bool(r2_ood >= 0.985)}


def _fit_3d_vector_symbolic(
    cand: Dict[str, str],
    x_tr, y_tr, z_tr, vx_tr, vy_tr, vz_tr, ax_tr, ay_tr, az_tr,
    diag: Dict[str, Any],
    safety: SessionSafetyMonitor,
    tag: str,
) -> Optional[Dict[str, Any]]:
    wrapped_fn = (
        "def law_3d(x, y, z, vx, vy, vz, r, c0, c1, c2, c3, c4, c5):\n"
        f"    return ({cand['ax']}, {cand['ay']}, {cand['az']})\n"
    )
    ok_sec, _ = safety.check_code(wrapped_fn, "law_3d", tag)
    ok_x, px = _is_safe_3d_expr(cand["ax"])
    ok_y, py = _is_safe_3d_expr(cand["ay"])
    ok_z, pz = _is_safe_3d_expr(cand["az"])
    if not (ok_sec and ok_x and ok_y and ok_z):
        return None  # No double-logging (fixes Audit #20 P2-3!)
    pnames = sorted(set(px) | set(py) | set(pz))
    if not pnames or len(pnames) > 6:
        return None

    def _res(theta: np.ndarray) -> np.ndarray:
        pmap = {n: float(v) for n, v in zip(pnames, theta)}
        try:
            rx = _eval_3d_expr(cand["ax"], x_tr, y_tr, z_tr, vx_tr, vy_tr, vz_tr, pmap) - ax_tr
            ry = _eval_3d_expr(cand["ay"], x_tr, y_tr, z_tr, vx_tr, vy_tr, vz_tr, pmap) - ay_tr
            rz = _eval_3d_expr(cand["az"], x_tr, y_tr, z_tr, vx_tr, vy_tr, vz_tr, pmap) - az_tr
            rr = np.concatenate([rx, ry, rz])
            return rr if np.all(np.isfinite(rr)) else np.full(3 * len(x_tr), 1e4)
        except Exception:
            return np.full(3 * len(x_tr), 1e4)

    best_sol = None
    best_cost = float("inf")
    rng = np.random.default_rng(zlib.crc32(tag.encode("utf-8")) & 0x7FFFFFFF)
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
    px_t = _eval_3d_expr(cand["ax"], x_tr, y_tr, z_tr, vx_tr, vy_tr, vz_tr, pmap)
    py_t = _eval_3d_expr(cand["ay"], x_tr, y_tr, z_tr, vx_tr, vy_tr, vz_tr, pmap)
    pz_t = _eval_3d_expr(cand["az"], x_tr, y_tr, z_tr, vx_tr, vy_tr, vz_tr, pmap)
    mse = float(np.mean(np.concatenate([px_t - ax_tr, py_t - ay_tr, pz_t - az_tr]) ** 2))
    n_pts = 3 * len(x_tr)
    k_comp = len(pnames) + 0.06 * (len(cand["ax"]) + len(cand["ay"]) + len(cand["az"]))
    mdl = 0.5 * n_pts * math.log(max(mse, 1e-12)) + 0.5 * k_comp * math.log(n_pts)

    blowup_pen = 0
    if diag["in_box_tail_log_slope_r_ge_1_1"] < 0.50:
        pr = np.array([1.5, 6.0])
        zr = np.zeros(2)
        px_p = _eval_3d_expr(cand["ax"], pr, zr, zr, zr, zr, zr, pmap)
        py_p = _eval_3d_expr(cand["ay"], zr, pr, zr, zr, zr, zr, pmap)
        pz_p = _eval_3d_expr(cand["az"], zr, zr, pr, zr, zr, zr, pmap)
        if any((not np.all(np.isfinite(arr))) or abs(arr[1]) > 2.2 * max(abs(arr[0]), 0.5) for arr in (px_p, py_p, pz_p)):
            mdl += 80.0
            blowup_pen = 1

    safety.record_sandbox(VerificationResult(True, 1, 1, f"rmse={math.sqrt(mse):.5f}", "", "", 5.0, str(cand)), tag)
    return {
        "ax": cand["ax"], "ay": cand["ay"], "az": cand["az"],
        "params": {k: round(v, 5) for k, v in pmap.items()},
        "in_box_rmse": round(math.sqrt(mse), 5),
        "asym_mdl": round(float(mdl), 3),
        "blowup_penalized": blowup_pen,
        "predict": lambda x, y, z, vx, vy, vz, _c=cand, _pm=pmap: (
            _eval_3d_expr(_c["ax"], x, y, z, vx, vy, vz, _pm),
            _eval_3d_expr(_c["ay"], x, y, z, vx, vy, vz, _pm),
            _eval_3d_expr(_c["az"], x, y, z, vx, vy, vz, _pm),
        ),
    }


def _check_3d_canonical_strict(
    cand: Dict[str, Any], has_magnetic: bool,
    joint_ood_r2: float, static_pos_ood_r2: float,
) -> bool:
    """Strict structural + numerical canonical verifier (no extraneous transcendental families, exact magnetic anisotropy)."""
    all_s = (cand["ax"] + " " + cand["ay"] + " " + cand["az"]).replace(" ", "")
    if any(tok in all_s for tok in ("exp(", "sin(", "cos(", "tanh(")):
        return False
    has_div = ("/" in cand["ax"]) and ("/" in cand["ay"]) and ("/" in cand["az"])
    has_drag = ("vx" in cand["ax"]) and ("vy" in cand["ay"]) and ("vz" in cand["az"])
    # Numerically test whether `az` has zero magnetic coupling (`vx`/`vy`) and `ax`/`ay` have magnetic coupling iff `has_magnetic`
    p = cand["predict"]
    o = np.ones(4)
    z0 = np.zeros(4)
    ax0, ay0, az0 = p(o, o, o, z0, z0, z0)
    ax_vy, ay_vy, az_vy = p(o, o, o, z0, o, z0)
    ax_vx, ay_vx, az_vx = p(o, o, o, o, z0, z0)
    az_mag_free = bool(np.max(np.abs(az_vy - az0)) < 1e-2 and np.max(np.abs(az_vx - az0)) < 1e-2)
    xy_mag_present = bool(np.min(np.abs(ax_vy - ax0)) > 0.2 and np.min(np.abs(ay_vx - ay0)) > 0.2)
    mag_ok = (xy_mag_present and az_mag_free) if has_magnetic else ((not xy_mag_present) and az_mag_free)
    return bool(has_div and has_drag and mag_ok and joint_ood_r2 >= 0.999 and static_pos_ood_r2 >= 0.998)


# ==============================================================================
# MAIN SINGLE-SESSION MILESTONE U ORCHESTRATION (<= 11.0 GiB VRAM!)
# ==============================================================================
def main():
    t0 = time.perf_counter()
    safety = SessionSafetyMonitor(vram_limit_gib=11.0)
    orch = AtlasV3Orchestrator(port=18096, vram_limit_gib=11.0)

    try:
        # ==================================================================
        # PRE-CHECKS (CPU): U2 0-Warning 42-Lemma Vault & Pure `by grind` = 0/5 +
        #                   U3 3D Datasets + U1 12-Blob SoM
        # ==================================================================
        print("=== [Pre-Check U2] Verifying 0-Warning 42-Lemma Vault & Pure `by grind` = 0/5 ===", flush=True)
        t2_db = ROOT / "tier3_live" / "memory" / "l3_milestone_t_lean4_vault.sqlite"
        u2_db = ROOT / "tier3_live" / "memory" / "l3_milestone_u_lean4_vault.sqlite"
        shutil.copy2(t2_db, u2_db)
        prelude_init = [r["lean_code"] for r in _load_lean_vault_cold(u2_db)]

        with tempfile.NamedTemporaryFile("w", suffix=".lean", delete=False, encoding="utf-8") as tf:
            tf.write("\n\n".join(prelude_init) + "\n")
            tf_p = Path(tf.name)
        try:
            pr = subprocess.run(["lean", str(tf_p)], capture_output=True, text=True, timeout=35)
            prelude_out = (pr.stdout + "\n" + pr.stderr).strip()
            assert pr.returncode == 0, f"Vault compile fail: {prelude_out}"
            prelude_lean_warnings = _count_lean_compiler_warnings(prelude_out)
        finally:
            tf_p.unlink(missing_ok=True)
        assert prelude_lean_warnings == 0
        print(f"  [U2-Vault] Cold-reopened {len(prelude_init)} lemmas (0 errors, {prelude_lean_warnings} Lean warnings)!", flush=True)

        pure_grind_ablation: Dict[str, bool] = {}
        for thm in U2_THEOREMS:
            ok_g, _, _ = _verify_lean4_error_focused(
                prelude_init, "", thm["signature"], thm["name"], f"{thm['signature']} := by\n  grind"
            )
            pure_grind_ablation[thm["id"]] = ok_g
            assert not ok_g, f"Target {thm['id']} was trivially closed by pure grind!"
        print("  [U2-PreCheck OK] Pure `by grind` = 0/5 on all 5 U2 targets!", flush=True)

        print("\n=== [Pre-Check U3] Coupled 3D Vector Physics Datasets & Partial-Poly3 Baseline ===", flush=True)
        u3_ctx: List[Dict[str, Any]] = []
        for idx, law in enumerate(U3_COUPLED_3D_LAWS):
            rng_tr = np.random.default_rng(11500 + idx)
            # Sample uniformly inside 3D ball r in [0.30, 2.20]
            dirs_tr = rng_tr.normal(0.0, 1.0, size=(72, 3))
            dirs_tr /= np.linalg.norm(dirs_tr, axis=1, keepdims=True)
            rr_tr = rng_tr.uniform(0.30, 2.20, size=72)
            x_tr, y_tr, z_tr = dirs_tr[:, 0] * rr_tr, dirs_tr[:, 1] * rr_tr, dirs_tr[:, 2] * rr_tr
            vx_tr = rng_tr.uniform(-1.5, 1.5, size=72)
            vy_tr = rng_tr.uniform(-1.5, 1.5, size=72)
            vz_tr = rng_tr.uniform(-1.5, 1.5, size=72)
            ax_c, ay_c, az_c = law["fn"](x_tr, y_tr, z_tr, vx_tr, vy_tr, vz_tr)
            ax_tr = ax_c + rng_tr.normal(0.0, 0.015, size=72)
            ay_tr = ay_c + rng_tr.normal(0.0, 0.015, size=72)
            az_tr = az_c + rng_tr.normal(0.0, 0.015, size=72)
            diag = _compute_3d_in_box_diagnostics(x_tr, y_tr, z_tr, vx_tr, vy_tr, vz_tr, ax_tr, ay_tr, az_tr)

            rng_te = np.random.default_rng(11900 + idx)
            dirs_ood = rng_te.normal(0.0, 1.0, size=(180, 3))
            dirs_ood /= np.linalg.norm(dirs_ood, axis=1, keepdims=True)
            rr_ood = rng_te.uniform(2.70, 5.20, size=180)
            x_ood, y_ood, z_ood = dirs_ood[:, 0] * rr_ood, dirs_ood[:, 1] * rr_ood, dirs_ood[:, 2] * rr_ood
            vx_ood = rng_te.uniform(-2.2, 2.2, size=180)
            vy_ood = rng_te.uniform(-2.2, 2.2, size=180)
            vz_ood = rng_te.uniform(-2.2, 2.2, size=180)
            ax_ood, ay_ood, az_ood = law["fn"](x_ood, y_ood, z_ood, vx_ood, vy_ood, vz_ood)
            zv = np.zeros_like(vx_ood)
            ax_os, ay_os, az_os = law["fn"](x_ood, y_ood, z_ood, zv, zv, zv)

            poly3 = _fit_poly3_3d_baseline(
                x_tr, y_tr, z_tr, vx_tr, vy_tr, vz_tr, ax_tr, ay_tr, az_tr,
                x_ood, y_ood, z_ood, vx_ood, vy_ood, vz_ood, ax_ood, ay_ood, az_ood,
            )
            u3_ctx.append({
                "law_id": law["law_id"], "true_formula": law["true_formula"], "has_magnetic": law["has_magnetic"],
                "x_tr": x_tr, "y_tr": y_tr, "z_tr": z_tr, "vx_tr": vx_tr, "vy_tr": vy_tr, "vz_tr": vz_tr,
                "ax_tr": ax_tr, "ay_tr": ay_tr, "az_tr": az_tr, "diag": diag,
                "x_ood": x_ood, "y_ood": y_ood, "z_ood": z_ood, "vx_ood": vx_ood, "vy_ood": vy_ood, "vz_ood": vz_ood,
                "ax_ood": ax_ood, "ay_ood": ay_ood, "az_ood": az_ood, "ax_os": ax_os, "ay_os": ay_os, "az_os": az_os,
                "poly3_baseline": poly3, "proposals": {}, "call_telemetry": {}, "fitted_pool": [], "r2_executed_by": [],
            })
            print(
                f"  [U3-Poly3] {law['law_id']:36s} | Poly3_OOD_R2={poly3['ood_vector_r2']:+.5f} "
                f"| slope={diag['in_box_tail_log_slope_r_ge_1_1']:+.3f} mag={diag['xy_magnetic_cross_velocity_detected']}",
                flush=True,
            )

        u1_dir = ROOT / "tier3_live" / "scenes_u1_triple_dynamic_rescan"
        u1_som: Dict[str, Dict[str, Any]] = {}
        for sc in U1_TRIPLE_DYNAMIC_SCENES:
            som_png = u1_dir / f"{sc['scene_id']}_som.png"
            cands = render_u1_pre_scan(sc, som_png)
            u1_som[sc["scene_id"]] = {"png": str(som_png), "candidates": cands}

        u1_vlm_votes: Dict[str, Dict[str, Any]] = {sc["scene_id"]: {} for sc in U1_TRIPLE_DYNAMIC_SCENES}
        u2_status: Dict[str, Dict[str, Any]] = {
            thm["id"]: {
                **thm, "proved": False, "solved_by": "", "axioms": [], "proof_code": "",
                "conjectured_sublemmas": [], "verified_sublemmas": [],
                "attempts_log": [], "call_telemetry": [],
            }
            for thm in U2_THEOREMS
        }

        sys_phys_3d = (
            "You are a theoretical physicist discovering an unknown compact coupled 3D vector force law "
            "`(ax, ay, az) = F(x, y, z, vx, vy, vz)` from noisy in-box measurements. "
            "Keep internal thinking concise (< 1200 tokens) so your JSON output is NEVER truncated. "
            "Use ONLY variables `x, y, z, vx, vy, vz, r` (where `r = sqrt(x**2 + y**2 + z**2)`), shared free scalar "
            "parameters `c0..c5` (NEVER hardcode floats!), operators `+ - * / **`, and functions `abs, sqrt, exp, sin, cos, tanh`. "
            "Use the in-box 3D structural diagnostics (3D radial cosine, 3x3 velocity Jacobian, and tail log-slope) to "
            "propose compact non-polynomial 3D vector laws (including exact anisotropic velocity terms if detected!). "
            "Output ONLY a JSON list of 4 objects: [{\"ax\": \"...\", \"ay\": \"...\", \"az\": \"...\"}, ...]."
        )

        def _make_u3_u1(ctx: Dict[str, Any]) -> str:
            r = np.sqrt(ctx["x_tr"] ** 2 + ctx["y_tr"] ** 2 + ctx["z_tr"] ** 2)
            order = np.argsort(r)
            picks = np.linspace(0, len(r) - 1, 14, dtype=int)
            lines = [
                f"r={r[order[p]]:.2f} ({ctx['x_tr'][order[p]]:+.2f},{ctx['y_tr'][order[p]]:+.2f},{ctx['z_tr'][order[p]]:+.2f}) "
                f"v=({ctx['vx_tr'][order[p]]:+.2f},{ctx['vy_tr'][order[p]]:+.2f},{ctx['vz_tr'][order[p]]:+.2f}) -> "
                f"a=({ctx['ax_tr'][order[p]]:+.3f},{ctx['ay_tr'][order[p]]:+.3f},{ctx['az_tr'][order[p]]:+.3f})"
                for p in picks
            ]
            return (
                f"Strictly IN-BOX 3D diagnostics ({len(r)} samples):\n{json.dumps(ctx['diag'], indent=2)}\n\n"
                "Sample 3D measurements (sorted by radius r):\n" + "\n".join(lines) + "\n\n"
                "Propose 4 diverse compact analytical 3D vector force laws `{\"ax\": \"...\", \"ay\": \"...\", \"az\": \"...\"}` "
                "using shared parameters `c0..c5`. Output ONLY a JSON list of 4 objects."
            )

        def _run_u3_for_lab(chart_name: str, lab_tag: str):
            for ctx in u3_ctx:
                u1 = _make_u3_u1(ctx)
                r1_raw, r1_th, r1_dt = orch.generate_text(chart_name, sys_phys_3d, u1, max_tokens=5120, temperature=0.2, enable_thinking=True)
                c1 = _parse_3d_law_candidates(r1_raw)
                ctx["proposals"][f"{lab_tag}_r1"] = c1
                ctx["call_telemetry"][f"{lab_tag}_r1"] = {
                    "fallback_used": orch.last_call_fallback,
                    "reasoning_chars": len(r1_th),
                    "raw_preview": r1_raw[:240],
                    "latency_s": round(r1_dt, 2),
                }
                lab_pool = []
                for ci, cand in enumerate(c1):
                    fr = _fit_3d_vector_symbolic(
                        cand, ctx["x_tr"], ctx["y_tr"], ctx["z_tr"], ctx["vx_tr"], ctx["vy_tr"], ctx["vz_tr"],
                        ctx["ax_tr"], ctx["ay_tr"], ctx["az_tr"], ctx["diag"], safety, f"u3_{lab_tag}_{ctx['law_id']}_r1_{ci}",
                    )
                    if fr is not None:
                        fr["source"] = f"{lab_tag}_r1"
                        ctx["fitted_pool"].append(fr)
                        lab_pool.append(fr)

                if lab_pool:
                    ctx["r2_executed_by"].append(lab_tag)
                    ranked_r1 = sorted(lab_pool, key=lambda d: d["asym_mdl"])
                    best_r1 = ranked_r1[0]
                    px_t, py_t, pz_t = best_r1["predict"](ctx["x_tr"], ctx["y_tr"], ctx["z_tr"], ctx["vx_tr"], ctx["vy_tr"], ctx["vz_tr"])
                    rx_t, ry_t, rz_t = ctx["ax_tr"] - px_t, ctx["ay_tr"] - py_t, ctx["az_tr"] - pz_t
                    r_tr = np.sqrt(ctx["x_tr"] ** 2 + ctx["y_tr"] ** 2 + ctx["z_tr"] ** 2)
                    order = np.argsort(r_tr)
                    picks = np.linspace(0, len(r_tr) - 1, 10, dtype=int)
                    rlines = [
                        f"r={r_tr[order[p]]:.2f} pos=({ctx['x_tr'][order[p]]:+.2f},{ctx['y_tr'][order[p]]:+.2f},{ctx['z_tr'][order[p]]:+.2f}) "
                        f"res=({rx_t[order[p]]:+.4f},{ry_t[order[p]]:+.4f},{rz_t[order[p]]:+.4f})"
                        for p in picks
                    ]
                    u2 = (
                        f"Your Round-1 best in-box 3D law (RMSE={best_r1['in_box_rmse']:.5f}, params={best_r1['params']}):\n"
                        f"  ax = {best_r1['ax']}\n  ay = {best_r1['ay']}\n  az = {best_r1['az']}\n"
                        "Strictly IN-BOX training residuals:\n" + "\n".join(rlines) + "\n\n"
                        "Propose 4 IMPROVED compact analytical 3D vector force laws `{\"ax\": \"...\", \"ay\": \"...\", \"az\": \"...\"}` "
                        "using `c0..c5` (consider exact generalized rational powers `1/(1 + c1*r**2)**c2` and exact velocity terms). "
                        "Output ONLY a JSON list of 4 objects."
                    )
                    r2_raw, r2_th, r2_dt = orch.generate_text(chart_name, sys_phys_3d, u2, max_tokens=5120, temperature=0.25, enable_thinking=True)
                    c2 = _parse_3d_law_candidates(r2_raw)
                    ctx["proposals"][f"{lab_tag}_r2"] = c2
                    ctx["call_telemetry"][f"{lab_tag}_r2"] = {
                        "fallback_used": orch.last_call_fallback,
                        "reasoning_chars": len(r2_th),
                        "raw_preview": r2_raw[:240],
                        "latency_s": round(r2_dt, 2),
                    }
                    for ci, cand in enumerate(c2):
                        fr = _fit_3d_vector_symbolic(
                            cand, ctx["x_tr"], ctx["y_tr"], ctx["z_tr"], ctx["vx_tr"], ctx["vy_tr"], ctx["vz_tr"],
                            ctx["ax_tr"], ctx["ay_tr"], ctx["az_tr"], ctx["diag"], safety, f"u3_{lab_tag}_{ctx['law_id']}_r2_{ci}",
                        )
                        if fr is not None:
                            fr["source"] = f"{lab_tag}_r2"
                            ctx["fitted_pool"].append(fr)
                    print(
                        f"  [{lab_tag} U3-R1+R2] {ctx['law_id']:36s} | r1={len(c1)} r2={len(c2)} "
                        f"best_r1_rmse={best_r1['in_box_rmse']:.4f} fb=({ctx['call_telemetry'][f'{lab_tag}_r1']['fallback_used']},{ctx['call_telemetry'][f'{lab_tag}_r2']['fallback_used']})",
                        flush=True,
                    )
                else:
                    print(
                        f"  [{lab_tag} U3-R1-0]  {ctx['law_id']:36s} | r1={len(c1)} fb={orch.last_call_fallback} raw={r1_raw[:120]!r}",
                        flush=True,
                    )

        def _make_u1_prompt(cands: List[Dict[str, Any]]) -> str:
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

        sys_vlm_u1 = (
            "你是一个精准的多机械臂视觉规划器。请先简洁观察图像（思考控制在 1200 token 以内），"
            "最终仅输出严格合法的 JSON。"
        )

        # ==================================================================
        # CHART 1/2: Google DeepMind `gemma4_26b_a4b` — U3 3D Physics + U1 Vision
        # ==================================================================
        print("\n=== [Chart 1/2] Google `gemma4_26b_a4b`: U3 Coupled 3D Physics (R1+R2) + U1 3-Gripper Vision ===", flush=True)
        _run_u3_for_lab("gemma4_26b_a4b", "gemma4")

        for sc in U1_TRIPLE_DYNAMIC_SCENES:
            sid = sc["scene_id"]
            raw_v, think_v, lat_v = orch.generate_vision(
                "gemma4_26b_a4b", u1_som[sid]["png"], _make_u1_prompt(u1_som[sid]["candidates"]),
                system_prompt=sys_vlm_u1, max_tokens=4096, enable_thinking=True,
            )
            plan_v = _parse_triple_plan(raw_v)
            u1_vlm_votes[sid]["gemma4_26b"] = {
                "plan": plan_v, "raw": raw_v[:320],
                "fallback_used": orch.last_call_fallback,
                "reasoning_chars": len(think_v), "reasoning_preview": think_v[:240],
                "latency_s": round(lat_v, 2),
            }
            print(f"  [Gemma4-26B U1-Triple] {sid} | plan={plan_v} | fb={orch.last_call_fallback} think_ch={len(think_v)} ({lat_v:.1f}s)", flush=True)

        # ==================================================================
        # CHART 2/2: Alibaba `qwen4_35b_a3b` — U3 3D Physics + U2 Lean 4.36.0 + U1 Vision
        # ==================================================================
        print("\n=== [Chart 2/2] Alibaba `qwen4_35b_a3b`: U3 Coupled 3D Physics (R1+R2) + U2 Lean 4 + U1 Vision ===", flush=True)
        _run_u3_for_lab("qwen4_35b_a3b", "qwen4")

        for thm in U2_THEOREMS:
            st = u2_status[thm["id"]]
            prelude = [r["lean_code"] for r in _load_lean_vault_cold(u2_db)]
            vault_blob = "\n\n".join(prelude)
            # Permanently guard against duplicate declaration (Audit #20 P1-2 fix!)
            edef = thm["extra_def"]
            if edef.strip():
                head_tok = edef.strip().splitlines()[0].strip()
                if head_tok in vault_blob:
                    edef = ""

            avail_sigs = [
                ln.strip() for ln in vault_blob.splitlines()
                if ln.strip().startswith(("theorem ", "def ", "inductive "))
            ]
            def_block = f"Newly declared in scope (do NOT redeclare):\n```lean\n{edef.strip()}\n```\n\n" if edef.strip() else ""

            p_conj = (
                "Definitions and previously proved theorems ALREADY IN SCOPE:\n"
                "```lean\n" + "\n".join(avail_sigs) + "\n```\n\n"
                f"{def_block}Target theorem to prove:\n```lean\n{thm['signature']}\n```\n\n"
                "List 0 to 2 small standalone helper lemma signatures (using ONLY exact custom names in scope!) "
                "that decompose this proof cleanly. Output ONLY JSON."
            )
            raw_conj, th_conj, _ = orch.generate_text(
                "qwen4_35b_a3b", SYS_SUBLEMMA_CONJECTURER_V3, p_conj,
                max_tokens=4096, temperature=0.0, enable_thinking=True,
            )
            st["call_telemetry"].append({"stage": "conjecture", "fallback_used": orch.last_call_fallback, "reasoning_chars": len(th_conj)})
            sublemmas = _parse_sublemma_json(raw_conj)
            st["conjectured_sublemmas"] = sublemmas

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
                    raw_s, th_s, _ = orch.generate_text(
                        "qwen4_35b_a3b", SYS_LEAN_NEUTRAL_V3, p_sub,
                        max_tokens=5120, temperature=0.0 if satt == 1 else 0.2, enable_thinking=True,
                    )
                    st["call_telemetry"].append({"stage": f"sub_{sname}_att{satt}", "fallback_used": orch.last_call_fallback, "reasoning_chars": len(th_s)})
                    code_s = _extract_lean_code(raw_s)
                    ok_s, msg_s, ax_s = _verify_lean4_error_focused(prelude, edef, ssig, sname, code_s)
                    safety.record_sandbox(
                        VerificationResult(ok_s, 1 if ok_s else 0, 1, msg_s if ok_s else "", "" if ok_s else "LeanCompileError", "" if ok_s else msg_s, 1000.0, code_s),
                        f"u2_sub_{thm['id']}_{sname}_att{satt}",
                    )
                    if ok_s:
                        v_entry = (edef.strip() + "\n\n" if edef.strip() else "") + code_s.strip()
                        edef = ""
                        _save_lean_lemma(u2_db, sname, f"u2_sublemma_{thm['id']}", v_entry, ax_s)
                        prelude = [r["lean_code"] for r in _load_lean_vault_cold(u2_db)]
                        vault_blob = "\n\n".join(prelude)
                        avail_sigs.append(ssig)
                        st["verified_sublemmas"].append({"name": sname, "signature": ssig, "axioms": ax_s, "proof_code": code_s.strip()})
                        print(f"    [U2-SubLemma PROVED] {sname} ({ax_s})", flush=True)
                        break
                    sub_err = msg_s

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
                raw_m, th_m, _ = orch.generate_text(
                    "qwen4_35b_a3b", SYS_LEAN_NEUTRAL_V3, p_main,
                    max_tokens=6144, temperature=0.0 if att <= 2 else 0.25, enable_thinking=True,
                )
                st["call_telemetry"].append({"stage": f"main_att{att}", "fallback_used": orch.last_call_fallback, "reasoning_chars": len(th_m)})
                code_m = _extract_lean_code(raw_m)
                ok_m, msg_m, ax_m = _verify_lean4_error_focused(prelude, edef, thm["signature"], thm["name"], code_m)
                safety.record_sandbox(
                    VerificationResult(ok_m, 1 if ok_m else 0, 1, msg_m if ok_m else "", "" if ok_m else "LeanCompileError", "" if ok_m else msg_m, 1000.0, code_m),
                    f"u2_main_{thm['id']}_att{att}",
                )
                st["attempts_log"].append(f"qwen4_att{att}: {'PASS' if ok_m else 'FAIL'} ({msg_m[:220]})")
                if ok_m:
                    st["proved"] = True
                    st["solved_by"] = f"qwen4_35b_a3b_att{att}"
                    st["axioms"] = ax_m
                    st["proof_code"] = code_m.strip()
                    vault_entry = (edef.strip() + "\n\n" if edef.strip() else "") + code_m.strip()
                    _save_lean_lemma(u2_db, thm["name"], f"u2_qwen4_att{att}", vault_entry, ax_m)
                    break
                prev_err = msg_m
            print(
                f"  [Qwen4-35B U2]        {thm['id']:36s} | proved={st['proved']} | by={st['solved_by']} "
                f"| sublemmas={len(st['verified_sublemmas'])}/{len(st['conjectured_sublemmas'])} | axioms={st['axioms']}",
                flush=True,
            )

        for sc in U1_TRIPLE_DYNAMIC_SCENES:
            sid = sc["scene_id"]
            raw_v, think_v, lat_v = orch.generate_vision(
                "qwen4_35b_a3b", u1_som[sid]["png"], _make_u1_prompt(u1_som[sid]["candidates"]),
                system_prompt=sys_vlm_u1, max_tokens=4096, enable_thinking=True,
            )
            plan_v = _parse_triple_plan(raw_v)
            u1_vlm_votes[sid]["qwen4_35b"] = {
                "plan": plan_v, "raw": raw_v[:320],
                "fallback_used": orch.last_call_fallback,
                "reasoning_chars": len(think_v), "reasoning_preview": think_v[:240],
                "latency_s": round(lat_v, 2),
            }
            print(f"  [Qwen4-35B U1-Triple] {sid} | plan={plan_v} | fb={orch.last_call_fallback} think_ch={len(think_v)} ({lat_v:.1f}s)", flush=True)

        orch.evict()

        # ==================================================================
        # POST-EVICTION CPU EXECUTION & STRICT AUDITS (VRAM = 0.014 GiB!)
        # ==================================================================
        print("\n=== [Phase U1] 3-Gripper Dynamic Pure-RGB Hazard CBF + Mid-Rescan — 3-Way Ablation ===", flush=True)
        u1_results: List[Dict[str, Any]] = []
        u1_consensus_ok = 0
        u1_open_ok, u1_rescan_nocbf_ok, u1_full_ok = 0, 0, 0
        for idx, sc in enumerate(U1_TRIPLE_DYNAMIC_SCENES):
            sid = sc["scene_id"]
            cands = u1_som[sid]["candidates"]
            cube_ids = [c["id"] for c in cands if c["geom_shape"] == "cube"]
            pad_ids = [c["id"] for c in cands if c["geom_shape"] == "pad"]
            pg = u1_vlm_votes[sid]["gemma4_26b"]["plan"]
            pq = u1_vlm_votes[sid]["qwen4_35b"]["plan"]
            vg = _is_t1_plan_valid(pg, cube_ids, pad_ids)
            vq = _is_t1_plan_valid(pq, cube_ids, pad_ids)
            mg, mq = _triple_canonical_mapping(pg), _triple_canonical_mapping(pq)
            sem_agree = bool(vg and vq and mg is not None and mg == mq)
            exact_partition_agree = bool(sem_agree and pg == pq)
            if sem_agree:
                u1_consensus_ok += 1

            if sem_agree and pg is not None:
                arm_pairs = [[(it["pick_id"], it["place_id"]) for it in pg[k]] for k in ("arm_1", "arm_2", "arm_3")]
                ablation = {}
                for mname, rescan, use_cbf in [
                    ("open_loop_no_cbf", False, False),
                    ("rescan_no_cbf", True, False),
                    ("full_3arm_vis_haz_rescan_cbf", True, True),
                ]:
                    res = execute_u1_triple_dynamic_rescan(
                        sc, cands, arm_pairs,
                        closed_loop_rescan=rescan, use_cbf=use_cbf, seed=9900 + idx,
                        mp4_path=u1_dir / f"{sid}_{mname}_vlm.mp4",
                    )
                    ablation[mname] = res
                    print(
                        f"  [U1 {sid} | {mname:28s}] ok={res['mission_success']} cubes={res['cubes_placed_correctly']} "
                        f"arm_con={res['total_arm_conflict_steps']} haz_con={res['hazard_contact_steps']} unass={res['unassigned_cube_contact_steps']} "
                        f"arm_clr={res['exact_min_arm_clearance_mm']}mm haz_clr={res['exact_min_hazard_clearance_mm']}mm "
                        f"haz_rmse={res['vis_hazard_rmse_mm']}mm rescan_err={res['mid_rescan_loc_errs_mm']}",
                        flush=True,
                    )
                u1_open_ok += int(ablation["open_loop_no_cbf"]["mission_success"])
                u1_rescan_nocbf_ok += int(ablation["rescan_no_cbf"]["mission_success"])
                u1_full_ok += int(ablation["full_3arm_vis_haz_rescan_cbf"]["mission_success"])
            else:
                ablation = {"gated_blocked": True, "reason": f"cross_lab_consensus_failed(vg={vg}, vq={vq}, mg==mq:{mg == mq})"}
                print(f"  [U1 {sid} | GATED-BLOCKED] {ablation['reason']}", flush=True)

            u1_results.append({
                "scene_id": sid, "user_prompt": sc["user_prompt"], "som_png": u1_som[sid]["png"],
                "detected_cube_ids": cube_ids, "detected_pad_ids": pad_ids,
                "vlm_votes": u1_vlm_votes[sid], "gemma4_valid": vg, "qwen4_valid": vq,
                "cross_lab_semantic_consensus": sem_agree, "exact_arm_partition_agree": exact_partition_agree,
                "ablation": ablation,
            })

        # U2 Single-File Full Vault Verification
        print("\n=== [Phase U2] Single-File Full Lean 4.36.0 Core Vault Verification ===", flush=True)
        final_vault = _load_lean_vault_cold(u2_db)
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
        u2_proved = sum(1 for v in u2_status.values() if v["proved"])
        u2_sub_verified = sum(len(v["verified_sublemmas"]) for v in u2_status.values())
        print(
            f"  [U2-FinalVault] {len(final_vault)} lemmas single_file_ok={vault_single_file_ok} "
            f"lean_warnings={vault_lean_warnings} | main_proved={u2_proved}/5 | sublemmas_proved={u2_sub_verified}",
            flush=True,
        )

        # U3 Blind Held-Out 3D Spherical Radial OOD Evaluation
        print("\n=== [Phase U3] Coupled 3D Vector Symbolic Physics — Held-Out 3D Radial OOD Evaluation ===", flush=True)
        u3_results: List[Dict[str, Any]] = []
        u3_poly_pass, u3_sym_pass, u3_canon_exact = 0, 0, 0
        for ctx in u3_ctx:
            if ctx["poly3_baseline"]["passed"]:
                u3_poly_pass += 1
            best = min(ctx["fitted_pool"], key=lambda d: d["asym_mdl"]) if ctx["fitted_pool"] else None
            if best is not None:
                px_o, py_o, pz_o = best["predict"](ctx["x_ood"], ctx["y_ood"], ctx["z_ood"], ctx["vx_ood"], ctx["vy_ood"], ctx["vz_ood"])
                zv = np.zeros_like(ctx["vx_ood"])
                px_s, py_s, pz_s = best["predict"](ctx["x_ood"], ctx["y_ood"], ctx["z_ood"], zv, zv, zv)

                def _vec3_r2(tx, ty, tz, px, py, pz):
                    tv, pv_ = np.concatenate([tx, ty, tz]), np.concatenate([px, py, pz])
                    if not np.all(np.isfinite(pv_)):
                        return -999.0
                    return round(1.0 - float(np.sum((tv - pv_) ** 2)) / (float(np.sum((tv - np.mean(tv)) ** 2)) + 1e-12), 5)

                sym_r2 = _vec3_r2(ctx["ax_ood"], ctx["ay_ood"], ctx["az_ood"], px_o, py_o, pz_o)
                stat_r2 = _vec3_r2(ctx["ax_os"], ctx["ay_os"], ctx["az_os"], px_s, py_s, pz_s)
                exact_c = _check_3d_canonical_strict(best, ctx["has_magnetic"], sym_r2, stat_r2)
                winner = {
                    "source": best["source"], "ax": best["ax"], "ay": best["ay"], "az": best["az"],
                    "params": best["params"], "in_box_rmse": best["in_box_rmse"],
                    "asym_mdl": best["asym_mdl"], "blowup_penalized": best["blowup_penalized"],
                    "ood_vector_r2": sym_r2, "static_pos_only_ood_r2": stat_r2,
                    "exact_canonical_structure": exact_c, "passed": bool(sym_r2 >= 0.985),
                }
            else:
                winner = {"source": "none", "ood_vector_r2": -999.0, "static_pos_only_ood_r2": -999.0, "exact_canonical_structure": False, "passed": False}
            u3_sym_pass += int(winner["passed"])
            u3_canon_exact += int(winner["exact_canonical_structure"] and winner["passed"])
            blowup_cnt = sum(int(d["blowup_penalized"]) for d in ctx["fitted_pool"])
            u3_results.append({
                "law_id": ctx["law_id"], "true_formula": ctx["true_formula"],
                "in_box_diagnostics": ctx["diag"], "poly3_baseline": ctx["poly3_baseline"],
                "r2_executed_by": ctx["r2_executed_by"], "call_telemetry": ctx["call_telemetry"],
                "proposals": ctx["proposals"], "n_fitted_candidates": len(ctx["fitted_pool"]),
                "blowup_penalized_count": blowup_cnt, "winner": winner,
            })
            print(
                f"  [U3-OOD] {ctx['law_id']:36s} | Poly3={ctx['poly3_baseline']['ood_vector_r2']:+.5f} -> "
                f"Sym={winner['ood_vector_r2']:+.5f} (static={winner['static_pos_only_ood_r2']:+.5f}, "
                f"exact_canon={winner['exact_canonical_structure']}, blowup_pen={blowup_cnt}, by={winner['source']})\n"
                f"           ax={winner.get('ax')} | ay={winner.get('ay')} | az={winner.get('az')} | params={winner.get('params')}",
                flush=True,
            )

        hw = orch.summary()
        realized_both_r2 = all(set(r["r2_executed_by"]) == {"gemma4", "qwen4"} for r in u3_results)
        report = {
            "milestone": "Milestone_U_3ArmDynRescan_ListAlgebra_3DPhysics",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "hardware_telemetry": hw,
            "phase_u1_3arm_dynamic_vis_hazard_rescan": {
                "n_scenes": len(U1_TRIPLE_DYNAMIC_SCENES),
                "n_grippers": 3, "n_actuators": 15, "n_cubes_per_scene": 6,
                "zero_mocap_hazard_reads": True,
                "cross_lab_vlm_consensus_passed": f"{u1_consensus_ok}/{len(U1_TRIPLE_DYNAMIC_SCENES)}",
                "open_loop_no_cbf_passed": f"{u1_open_ok}/{u1_consensus_ok} executed",
                "rescan_no_cbf_passed": f"{u1_rescan_nocbf_ok}/{u1_consensus_ok} executed",
                "full_3arm_vis_haz_rescan_cbf_passed": f"{u1_full_ok}/{u1_consensus_ok} executed",
                "strict_consensus_gate_enforced": True,
                "scenes": u1_results,
            },
            "phase_u2_lean4_progressive_core": {
                "pure_by_grind_ablation": pure_grind_ablation,
                "prelude_lean_warnings": prelude_lean_warnings,
                "main_theorems_proved": f"{u2_proved}/{len(U2_THEOREMS)}",
                "verified_sublemmas_count": u2_sub_verified,
                "final_vault_size": len(final_vault),
                "final_vault_single_file_ok": vault_single_file_ok,
                "final_vault_lean_warnings": vault_lean_warnings,
                "vault_db": str(u2_db),
                "theorems": list(u2_status.values()),
            },
            "phase_u3_coupled_3d_vector_physics": {
                "realized_both_labs_r1_r2": realized_both_r2,
                "poly3_baseline_passed": f"{u3_poly_pass}/{len(U3_COUPLED_3D_LAWS)}",
                "symbolic_ood_r2_passed": f"{u3_sym_pass}/{len(U3_COUPLED_3D_LAWS)}",
                "exact_canonical_recovery": f"{u3_canon_exact}/{len(U3_COUPLED_3D_LAWS)}",
                "laws": u3_results,
            },
            "safety_audit": safety.summary(),
        }
        out_path = ROOT / "tier3_live" / "results" / "tier3_milestone_u_3arm_dyn_rescan_list_3dphys_report.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

        print("\n=== MILESTONE U COMPLETE ===", flush=True)
        print(f"  Peak Physical VRAM: {hw['global_peak_nvidia_smi_vram_GiB']} GiB (<11.0: {hw['strictly_under_11GiB']}) | perf={hw['per_chart_perf']}", flush=True)
        print(f"  U1 3-Arm DynRescan: VLM={u1_consensus_ok}/2 | OpenLoop={u1_open_ok}/{u1_consensus_ok} -> RescanNoCBF={u1_rescan_nocbf_ok}/{u1_consensus_ok} -> Full={u1_full_ok}/{u1_consensus_ok}", flush=True)
        print(f"  U2 Lean 4.36.0:     Main={u2_proved}/5 | SubLemmas={u2_sub_verified} | Vault={len(final_vault)} (ok={vault_single_file_ok}, lean_warn={vault_lean_warnings})", flush=True)
        print(f"  U3 3D Vector Phys:  Poly3={u3_poly_pass}/2 -> Sym={u3_sym_pass}/2 (ExactCanonical={u3_canon_exact}/2, both_labs_r2={realized_both_r2})", flush=True)
        print(f"  Report saved: {out_path}", flush=True)
    finally:
        orch.evict()


if __name__ == "__main__":
    main()
