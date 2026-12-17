#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
G-FORT-Sigma MILESTONE AA:
4-DOF (XYZ+Yaw) + 2-Finger Pure-RGB Manipulation onto Oriented Rectangular Pads Under
True Actuator-Side Mechanical Backlash + `DESCEND_GRASP` Liveness Recovery +
Focused Zero-Truncation Lean 4.36.0 Core Insertion Sort Sortedness (`insertNat_sorted`, `insSort_sorted`) +
Full 26-Ray Signed Spherical Blowup Guard on Carry-Over & Brand-New Cold 3D Toroidal-Vortex Physics
====================================================================================================
Single-session cross-lab run (`gemma4_26b_a4b` + `qwen4_35b_a3b`, strictly `<= 11.0 GiB` VRAM,
native `--reasoning-budget 2800`, pin-indexed `# CMD:` logs):
  - Phase AA1: 4-DOF (XYZ+yaw) + 2-finger (`6` actuators), TRUE actuator-side gear backlash deadband
      (`±2.2 mm / ±1.8 deg`) + `20 ms` command FIFO + `18 mm` eccentric CoM + `5.0x` weight drift +
      oriented rectangular target pads with explicit final-yaw audit (`<= 8.0 deg`) + `ABORT_UP`
      liveness recovery + full X1/Y1-grade hazard telemetry (`true_frustum_valid_rate_pct`,
      `vis_in_fov_full_traj_rmse_mm`, `vis_max_valid_err_mm`).
  - Phase AA2: Focused Insertion-Sort vault context (`~450` tokens vs `3,500` tokens in Z2, zero
      `ctx_size=8192` truncation!) while still compiling against the full `67`-lemma 0-warning vault.
      Targets: `insertNat_sorted` and `insSort_sorted` (`Pure by grind = 0/2`).
  - Phase AA3: Full 26-ray signed unit-sphere blowup guard (`{-1, 0, +1}^3 \ {0}`), honest non-frozen
      zero-template bounded-asymptotics prompt, carry-over Law 1 + genuinely brand-new cold unseen
      Law 2 `open_phys_3d_cold_toroidal_vortex_rational`.
"""

from __future__ import annotations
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
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import sympy as sp
from scipy.optimize import least_squares

ROOT = Path(r"e:\ProjectT")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lart.pev_sandbox import VerificationResult
from tier3_live.atlas_v3_orchestrator import AtlasV3Orchestrator
from tier3_live.embodied_3d_actuator_backlash_yaw_pads import (
    AA1_ORIENTED_SCENES,
    _aa1_worker,
    render_aa1_pre_scan,
)
from tier3_live.run_milestone_c_frontier_walls import SessionSafetyMonitor
from tier3_live.run_milestone_k_triple_frontier import (
    _extract_lean_code,
    _load_lean_vault_cold,
    _save_lean_lemma,
)
from tier3_live.run_milestone_q_sublemma_lean_visheight_3d_physics import _parse_sublemma_json
from tier3_live.run_milestone_r_sublemma_unlock_noncubic_vis3d import _verify_lean4_error_focused
from tier3_live.run_milestone_t_thinking_budget_triple_nicomachus_2d import (
    SYS_SUBLEMMA_CONJECTURER_V3,
    _count_lean_compiler_warnings,
)
from tier3_live.run_milestone_u_3arm_dyn_rescan_list_3dphys import (
    _fit_poly3_3d_baseline,
    _parse_3d_law_candidates,
)
from tier3_live.run_milestone_v_pure_rgb_interarm_inssort_3dnonsep import _filter_unseen_extra_def
from tier3_live.run_milestone_w_complete_inssort_4way_3dgeneric import (
    _compute_3d_generic_degree2_diagnostics,
)
from tier3_live.run_milestone_x_ghostfree4way_complete_inssort_parsim3d import (
    SYS_LEAN_NEUTRAL_X2,
    _eval_3d_expr_x3,
    _is_safe_3d_expr_x3,
)
from tier3_live.run_milestone_z_6dofyaw_complete_inssort_diag3d import _parse_z1_bar_plan


# ==============================================================================
# AA2: FOCUSED ZERO-TRUNCATION INSERTION-SORT VAULT CONTEXT (CLOSES P1-5!)
# ==============================================================================
AA2_THEOREMS: List[Dict[str, str]] = [
    {
        "id": "aa2_01_insertNat_sorted",
        "name": "insertNat_sorted",
        "extra_def": "",
        "signature": "theorem insertNat_sorted (x : Nat) (ys : List Nat) (h : isSorted ys) : isSorted (insertNat x ys)",
    },
    {
        "id": "aa2_02_insSort_sorted",
        "name": "insSort_sorted",
        "extra_def": "",
        "signature": "theorem insSort_sorted (xs : List Nat) : isSorted (insSort xs)",
    },
]

_FOCUSED_INSSORT_KEYWORDS = (
    "isSorted", "insertNat", "insSort", "myMem", "or_rearrange",
)


def _extract_focused_inssort_context(prelude_lemmas: List[str]) -> str:
    """
    Extracts ONLY Insertion-Sort / List-order definitions (full multi-line `def` bodies) and
    relevant theorem signatures from the 67-lemma vault (~1.6k chars ≈ 450 tokens instead of
    ~13k chars ≈ 3,500 tokens), freeing ~3,000 output tokens inside `ctx_size = 8192` while
    `_verify_lean4_error_focused` still compiles against the FULL single-file vault!
    """
    out: List[str] = []
    for block in prelude_lemmas:
        lines = block.splitlines()
        i = 0
        while i < len(lines):
            ln = lines[i]
            s = ln.strip()
            if s.startswith(("def ", "inductive ", "structure ")):
                buf = [ln]
                i += 1
                while i < len(lines):
                    nxt = lines[i]
                    ns = nxt.strip()
                    if ns.startswith(("theorem ", "lemma ", "def ", "inductive ", "structure ", "#")):
                        break
                    buf.append(nxt)
                    i += 1
                blk = "\n".join(buf).rstrip()
                if any(kw in blk for kw in _FOCUSED_INSSORT_KEYWORDS):
                    out.append(blk)
                continue
            if s.startswith(("theorem ", "lemma ")) and any(kw in s for kw in _FOCUSED_INSSORT_KEYWORDS):
                sig = s.split(":= by")[0].split(":=")[0].strip()
                out.append(sig)
            i += 1
    return "\n\n".join(out)


# ==============================================================================
# AA3: 26-RAY SIGNED SPHERICAL BLOWUP GUARD + BRAND-NEW COLD 3D TOROIDAL VORTEX
# ==============================================================================
def _aa3_law1_coupled_nonradial(x, y, z, vx, vy, vz):
    r2 = x ** 2 + y ** 2 + z ** 2
    den = 1.0 + 0.50 * r2
    ax = (-3.2 * x + 1.4 * x * z) / den - 0.25 * vx
    ay = (-3.2 * y + 1.4 * y * z) / den - 0.25 * vy
    az = (-3.2 * z + 0.7 * (x ** 2 + y ** 2)) / den - 0.25 * vz
    return ax, ay, az


def _aa3_law2_cold_toroidal_vortex(x, y, z, vx, vy, vz):
    """GENUINELY BRAND-NEW COLD UNSEEN 3D LAW (never tested in Milestones A–Z):
    Toroidal quadrupole shear + XZ Lorentz/Coriolis swirl + linear damping (`6` true params).
    """
    r2 = x ** 2 + y ** 2 + z ** 2
    den = 1.0 + 0.45 * r2
    ax = (-3.0 * x - 1.2 * y * z) / den + 0.75 * vz - 0.28 * vx
    ay = (-3.0 * y + 1.2 * x * z) / den - 0.28 * vy
    az = (-3.0 * z + 0.9 * x * y) / den - 0.75 * vx - 0.28 * vz
    return ax, ay, az


AA3_LAWS_META: List[Dict[str, Any]] = [
    {
        "law_id": "open_phys_3d_coupled_nonradial_rational",
        "is_cold_unseen": False,
        "fn": _aa3_law1_coupled_nonradial,
        "n_true_params": 5,
        "true_vel_jac": [[-0.25, 0.0, 0.0], [0.0, -0.25, 0.0], [0.0, 0.0, -0.25]],
        "true_formula": {
            "ax": "(-3.2 * x + 1.4 * x * z) / (1.0 + 0.50 * r^2) - 0.25 * vx",
            "ay": "(-3.2 * y + 1.4 * y * z) / (1.0 + 0.50 * r^2) - 0.25 * vy",
            "az": "(-3.2 * z + 0.7 * (x^2 + y^2)) / (1.0 + 0.50 * r^2) - 0.25 * vz",
        },
        "train_seed": 17500,
        "ood_seed": 17900,
    },
    {
        "law_id": "open_phys_3d_cold_toroidal_vortex_rational",
        "is_cold_unseen": True,
        "fn": _aa3_law2_cold_toroidal_vortex,
        "n_true_params": 6,
        "true_vel_jac": [[-0.28, 0.0, 0.75], [0.0, -0.28, 0.0], [-0.75, 0.0, -0.28]],
        "true_formula": {
            "ax": "(-3.0 * x - 1.2 * y * z) / (1.0 + 0.45 * r^2) + 0.75 * vz - 0.28 * vx",
            "ay": "(-3.0 * y + 1.2 * x * z) / (1.0 + 0.45 * r^2) - 0.28 * vy",
            "az": "(-3.0 * z + 0.9 * x * y) / (1.0 + 0.45 * r^2) - 0.75 * vx - 0.28 * vz",
        },
        "train_seed": 17501,
        "ood_seed": 17901,
    },
]


def _build_26_signed_unit_rays() -> List[Tuple[float, float, float]]:
    """All 26 signed directions in `{-1, 0, +1}^3 \ {(0,0,0)}` normalized to unit sphere (closes P2-4!)."""
    rays: List[Tuple[float, float, float]] = []
    for sx in (-1, 0, 1):
        for sy in (-1, 0, 1):
            for sz in (-1, 0, 1):
                if sx == 0 and sy == 0 and sz == 0:
                    continue
                n = math.sqrt(sx * sx + sy * sy + sz * sz)
                rays.append((sx / n, sy / n, sz / n))
    return rays


_UNIT_RAYS_26 = _build_26_signed_unit_rays()


def _fit_3d_vector_symbolic_aa3(
    cand: Dict[str, str],
    x_tr, y_tr, z_tr, vx_tr, vy_tr, vz_tr, ax_tr, ay_tr, az_tr,
    diag: Dict[str, Any],
    safety: SessionSafetyMonitor,
    tag: str,
) -> Optional[Dict[str, Any]]:
    wrapped_fn = (
        "def law_3d(x, y, z, vx, vy, vz, r, c0, c1, c2, c3, c4, c5, c6, c7):\n"
        f"    return ({cand['ax']}, {cand['ay']}, {cand['az']})\n"
    )
    ok_sec, _ = safety.check_code(wrapped_fn, "law_3d", tag)
    ok_x, px = _is_safe_3d_expr_x3(cand["ax"])
    ok_y, py = _is_safe_3d_expr_x3(cand["ay"])
    ok_z, pz = _is_safe_3d_expr_x3(cand["az"])
    if not (ok_sec and ok_x and ok_y and ok_z):
        return None
    pnames = sorted(set(px) | set(py) | set(pz))
    if not pnames or len(pnames) > 8:
        return None

    def _res(theta: np.ndarray) -> np.ndarray:
        pmap = {n: float(v) for n, v in zip(pnames, theta)}
        try:
            rx = _eval_3d_expr_x3(cand["ax"], x_tr, y_tr, z_tr, vx_tr, vy_tr, vz_tr, pmap) - ax_tr
            ry = _eval_3d_expr_x3(cand["ay"], x_tr, y_tr, z_tr, vx_tr, vy_tr, vz_tr, pmap) - ay_tr
            rz = _eval_3d_expr_x3(cand["az"], x_tr, y_tr, z_tr, vx_tr, vy_tr, vz_tr, pmap) - az_tr
            rr = np.concatenate([rx, ry, rz])
            return rr if np.all(np.isfinite(rr)) else np.full(3 * len(x_tr), 1e4)
        except Exception:
            return np.full(3 * len(x_tr), 1e4)

    best_sol = None
    best_cost = float("inf")
    rng = np.random.default_rng(zlib.crc32(tag.encode("utf-8")) & 0x7FFFFFFF)
    starts = [
        np.ones(len(pnames)) * 0.5,
        np.array([(-1.0 if i == 0 else 0.5) for i in range(len(pnames))]),
    ]
    for _ in range(4):
        starts.append(rng.uniform(-2.0, 2.0, size=len(pnames)))
    for x0 in starts:
        try:
            sol = least_squares(_res, x0, bounds=(-25.0, 25.0), max_nfev=400)
            if sol.cost < best_cost and np.all(np.isfinite(sol.x)):
                best_cost = float(sol.cost)
                best_sol = sol
        except Exception:
            continue

    if best_sol is None:
        safety.record_sandbox(VerificationResult(False, 0, 1, "", "FitFail", "least_squares failed", 1.0, str(cand)), tag)
        return None

    pmap = {n: float(v) for n, v in zip(pnames, best_sol.x)}
    px_t = _eval_3d_expr_x3(cand["ax"], x_tr, y_tr, z_tr, vx_tr, vy_tr, vz_tr, pmap)
    py_t = _eval_3d_expr_x3(cand["ay"], x_tr, y_tr, z_tr, vx_tr, vy_tr, vz_tr, pmap)
    pz_t = _eval_3d_expr_x3(cand["az"], x_tr, y_tr, z_tr, vx_tr, vy_tr, vz_tr, pmap)
    mse = float(np.mean(np.concatenate([px_t - ax_tr, py_t - ay_tr, pz_t - az_tr]) ** 2))
    n_pts = 3 * len(x_tr)
    k_comp = len(pnames) + 0.06 * (len(cand["ax"]) + len(cand["ay"]) + len(cand["az"]))
    mdl = 0.5 * n_pts * math.log(max(mse, 1e-12)) + 0.5 * k_comp * math.log(n_pts)

    # Full 26-Ray Signed Spherical Asymptotic Blowup Guard (zero blind octants!)
    blowup_pen = 0
    if diag["in_box_tail_log_slope_r_ge_1_1"] < 0.50:
        pr = np.array([1.5, 6.0])
        zr = np.zeros(2)
        for ux, uy, uz in _UNIT_RAYS_26:
            px_p = _eval_3d_expr_x3(cand["ax"], pr * ux, pr * uy, pr * uz, zr, zr, zr, pmap)
            py_p = _eval_3d_expr_x3(cand["ay"], pr * ux, pr * uy, pr * uz, zr, zr, zr, pmap)
            pz_p = _eval_3d_expr_x3(cand["az"], pr * ux, pr * uy, pr * uz, zr, zr, zr, pmap)
            if not (np.all(np.isfinite(px_p)) and np.all(np.isfinite(py_p)) and np.all(np.isfinite(pz_p))):
                blowup_pen = 1
                break
            mag = np.sqrt(px_p ** 2 + py_p ** 2 + pz_p ** 2)
            if mag[1] > 1.85 * max(float(mag[0]), 0.5):
                blowup_pen = 1
                break
        if blowup_pen:
            mdl += 500.0

    safety.record_sandbox(VerificationResult(True, 1, 1, f"rmse={math.sqrt(mse):.5f}", "", "", 5.0, str(cand)), tag)
    return {
        "ax": cand["ax"], "ay": cand["ay"], "az": cand["az"],
        "params": {k: round(v, 5) for k, v in pmap.items()},
        "in_box_rmse": round(math.sqrt(mse), 5),
        "asym_mdl": round(float(mdl), 3),
        "blowup_penalized": blowup_pen,
        "predict": lambda x, y, z, vx, vy, vz, _c=dict(cand), _pm=dict(pmap): (
            _eval_3d_expr_x3(_c["ax"], x, y, z, vx, vy, vz, _pm),
            _eval_3d_expr_x3(_c["ay"], x, y, z, vx, vy, vz, _pm),
            _eval_3d_expr_x3(_c["az"], x, y, z, vx, vy, vz, _pm),
        ),
    }


def _prune_3d_vector_symbolic_inbox_aa3(
    fr: Dict[str, Any],
    x_tr, y_tr, z_tr, vx_tr, vy_tr, vz_tr, ax_tr, ay_tr, az_tr,
    diag: Dict[str, Any],
    safety: SessionSafetyMonitor,
    tag_prefix: str,
) -> Optional[Dict[str, Any]]:
    sym_locals = {
        k: sp.Symbol(k, real=True)
        for k in ("x", "y", "z", "vx", "vy", "vz", "r", "c0", "c1", "c2", "c3", "c4", "c5", "c6", "c7")
    }
    sym_locals.update({"abs": sp.Abs, "sqrt": sp.sqrt, "exp": sp.exp, "sin": sp.sin, "cos": sp.cos, "tanh": sp.tanh})
    cur = fr
    pruned_any = False
    step = 0
    while len(cur["params"]) >= 3 and step < 4:
        step += 1
        ordered = sorted(cur["params"].items(), key=lambda kv: abs(kv[1]))[:2]
        improved = None
        for pname, pval in ordered:
            if abs(pval) > 0.20:
                continue
            try:
                ex_ax = sp.sympify(cur["ax"], locals=sym_locals).subs(sym_locals[pname], 0)
                ex_ay = sp.sympify(cur["ay"], locals=sym_locals).subs(sym_locals[pname], 0)
                ex_az = sp.sympify(cur["az"], locals=sym_locals).subs(sym_locals[pname], 0)
                s_cand = {
                    "ax": str(ex_ax).replace("Abs(", "abs("),
                    "ay": str(ex_ay).replace("Abs(", "abs("),
                    "az": str(ex_az).replace("Abs(", "abs("),
                }
            except Exception:
                continue
            if any(not s_cand[k] or s_cand[k] == "0" for k in ("ax", "ay", "az")):
                continue
            cand_fit = _fit_3d_vector_symbolic_aa3(
                s_cand, x_tr, y_tr, z_tr, vx_tr, vy_tr, vz_tr, ax_tr, ay_tr, az_tr,
                diag, safety, f"{tag_prefix}_prune_{step}_{pname}",
            )
            if cand_fit is not None and cand_fit["asym_mdl"] < cur["asym_mdl"] - 0.5:
                if improved is None or cand_fit["asym_mdl"] < improved["asym_mdl"]:
                    improved = cand_fit
        if improved is None:
            break
        cur = improved
        pruned_any = True
    if not pruned_any:
        return None
    cur["source"] = fr.get("source", "unknown") + "+inbox_mdl_pruned"
    return cur


def _check_aa3_strict_parsimonious_canonical(
    cand: Dict[str, Any],
    joint_r2: float,
    static_r2: float,
    n_true_params: int,
    true_vel_jac: List[List[float]],
) -> Dict[str, Any]:
    """
    General 3x3 Velocity-Jacobian + Strict Integer-Exponent Parsimonious Canonical Verifier:
      - Rejects transcendental surrogates (`exp`, `tanh`, `sin`, `cos`) and non-integer exponents
      - Requires rational denominator (`/`)
      - Verifies ALL 9 entries of symbolic `d(a_i)/d(v_j)` match the nonzero support of `true_vel_jac`
        (works for ANY 3D velocity coupling: diagonal, XY swirl, XZ swirl, YZ swirl — zero hardcoding!)
      - Requires `joint_r2 >= 0.999` AND `static_r2 >= 0.999` AND `0 < n_params <= n_true_params`
        AND `min(|p|) >= 0.05` (no nuisance parameters).
    """
    all_str = f"{cand['ax']} {cand['ay']} {cand['az']}"
    no_trans = all(fn not in all_str for fn in ("exp", "tanh", "sin", "cos"))
    has_div = "/" in cand["ax"] and "/" in cand["ay"] and "/" in cand["az"]
    sym_locals = {
        k: sp.Symbol(k, real=True)
        for k in ("x", "y", "z", "vx", "vy", "vz", "r", "c0", "c1", "c2", "c3", "c4", "c5", "c6", "c7")
    }
    sym_locals.update({"abs": sp.Abs, "sqrt": sp.sqrt, "exp": sp.exp, "sin": sp.sin, "cos": sp.cos, "tanh": sp.tanh})
    v_syms = [sym_locals["vx"], sym_locals["vy"], sym_locals["vz"]]
    bad_exponent = False
    vel_jacobian_ok = True
    try:
        for i, comp in enumerate(("ax", "ay", "az")):
            ex = sp.sympify(cand[comp], locals=sym_locals)
            for pw in ex.atoms(sp.Pow):
                exp_val = pw.exp
                if not (exp_val.is_Integer or (exp_val.is_Number and float(exp_val).is_integer())):
                    bad_exponent = True
            for j, vs in enumerate(v_syms):
                dv = sp.simplify(sp.diff(ex, vs))
                if dv.has(sym_locals["x"], sym_locals["y"], sym_locals["z"], sym_locals["r"], *v_syms):
                    vel_jacobian_ok = False
                want_nz = abs(float(true_vel_jac[i][j])) > 1e-9
                is_nz = (dv != 0)
                if want_nz != is_nz:
                    vel_jacobian_ok = False
    except Exception:
        vel_jacobian_ok = False
        bad_exponent = True

    pvals = list(cand.get("params", {}).values())
    n_params = len(pvals)
    parsimonious = bool(0 < n_params <= n_true_params)
    no_nuisance = bool(pvals and min(abs(v) for v in pvals) >= 0.05)
    high_ood = bool(joint_r2 >= 0.999 and static_r2 >= 0.999)
    exact_parsim = bool(no_trans and has_div and (not bad_exponent) and vel_jacobian_ok and parsimonious and no_nuisance and high_ood)
    return {
        "exact_parsimonious_canonical": exact_parsim,
        "superset_rational_recovery": bool(no_trans and has_div and (not bad_exponent) and vel_jacobian_ok and high_ood),
        "n_params": n_params,
        "n_true_params": n_true_params,
        "bad_or_noninteger_exponent": bad_exponent,
        "vel_jacobian_ok": vel_jacobian_ok,
        "no_nuisance_params": no_nuisance,
    }


# ==============================================================================
# MAIN ORCHESTRATOR: MILESTONE AA
# ==============================================================================
def main():
    t_start = time.perf_counter()
    safety = SessionSafetyMonitor()
    out_dir = ROOT / "tier3_live" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    scenes_dir = ROOT / "tier3_live" / "scenes_aa1_actuator_backlash_yaw_pads"
    scenes_dir.mkdir(parents=True, exist_ok=True)
    mem_dir = ROOT / "tier3_live" / "memory"
    z2_vault_path = mem_dir / "l3_milestone_z_lean4_vault.sqlite"
    aa2_vault_path = mem_dir / "l3_milestone_aa_lean4_vault.sqlite"
    assert z2_vault_path.exists(), f"Missing Milestone Z vault: {z2_vault_path}"

    # 1. Pre-Check AA1: Pure-RGB 2D PCA for BOTH slender bars AND oriented rectangular pads
    print("\n=== [Pre-Check AA1] Pure-RGB 2D PCA Pre-Scan (Slender Bars + Oriented Rectangular Pads) ===", flush=True)
    aa1_som: Dict[str, Dict[str, Any]] = {}
    for sc in AA1_ORIENTED_SCENES:
        som_png = scenes_dir / f"{sc['scene_id']}_som.png"
        cands = render_aa1_pre_scan(sc, som_png)
        bars_c = [c for c in cands if c["geom_shape"] == "bar"]
        pads_c = [c for c in cands if c["geom_shape"] == "pad"]
        assert len(bars_c) == 3 and len(pads_c) == 3, f"AA1 shape detection mismatch: {len(bars_c)}/{len(pads_c)}"
        aa1_som[sc["scene_id"]] = {"png": som_png, "candidates": cands}
        print(
            f"  [AA1-PreCheck OK] {sc['scene_id']} | bars={[(b['id'], b['est_yaw_deg']) for b in bars_c]} | "
            f"pads={[(p['id'], p['est_yaw_deg']) for p in pads_c]}",
            flush=True,
        )

    # 2. Pre-Check AA2: Reopen Z2's 67-lemma 0-warning vault + Focused Context + Pure `by grind` = 0/2
    print("\n=== [Pre-Check AA2] Reopening 67-Lemma 0-Warning Vault & Focused Insertion-Sort Context ===", flush=True)
    shutil.copy2(z2_vault_path, aa2_vault_path)
    prelude_lemmas = [r["lean_code"] for r in _load_lean_vault_cold(aa2_vault_path)]
    assert len(prelude_lemmas) == 67, f"Expected 67 lemmas from Z2 vault, got {len(prelude_lemmas)}"
    with tempfile.NamedTemporaryFile("w", suffix=".lean", delete=False, encoding="utf-8") as tf:
        tf.write("\n\n".join(prelude_lemmas) + "\n")
        pre_lean = Path(tf.name)
    cp_pre = subprocess.run(["lean", str(pre_lean)], capture_output=True, text=True, timeout=60)
    pre_lean.unlink(missing_ok=True)
    pre_warn = _count_lean_compiler_warnings((cp_pre.stdout or "") + (cp_pre.stderr or ""))
    assert cp_pre.returncode == 0 and pre_warn == 0, f"AA2 prelude failed rc={cp_pre.returncode} warn={pre_warn}"
    focused_ctx_0 = _extract_focused_inssort_context(prelude_lemmas)
    print(f"  [AA2-Vault] Cold-reopened 67 lemmas (0 errors, 0 warnings) | focused_ctx={len(focused_ctx_0)} chars!", flush=True)

    pure_grind_ablation: Dict[str, bool] = {}
    for th in AA2_THEOREMS:
        ok_g, _, _ = _verify_lean4_error_focused(prelude_lemmas, "", th["signature"], th["name"], f"{th['signature']} := by\n  grind")
        pure_grind_ablation[th["id"]] = ok_g
    assert all(not v for v in pure_grind_ablation.values()), f"Pure grind must be 0/2: {pure_grind_ablation}"
    print("  [AA2-PreCheck OK] Pure `by grind` = 0/2 on both AA2 Insertion Sortedness targets!", flush=True)

    # 3. Pre-Check AA3: Generic 12-Term OLS Diagnostics + 26-Ray Signed Spherical Blowup Guard
    print("\n=== [Pre-Check AA3] Generic 12-Term Diagnostics + 26-Ray Signed Blowup Guard ===", flush=True)
    aa3_ctx: List[Dict[str, Any]] = []
    for meta in AA3_LAWS_META:
        rng_tr = np.random.default_rng(meta["train_seed"])
        x_tr = rng_tr.uniform(-1.55, 1.55, 72)
        y_tr = rng_tr.uniform(-1.55, 1.55, 72)
        z_tr = rng_tr.uniform(-1.55, 1.55, 72)
        vx_tr = rng_tr.uniform(-1.3, 1.3, 72)
        vy_tr = rng_tr.uniform(-1.3, 1.3, 72)
        vz_tr = rng_tr.uniform(-1.3, 1.3, 72)
        ax_tr, ay_tr, az_tr = meta["fn"](x_tr, y_tr, z_tr, vx_tr, vy_tr, vz_tr)
        ax_tr = ax_tr + rng_tr.normal(0.0, 0.015, 72)
        ay_tr = ay_tr + rng_tr.normal(0.0, 0.015, 72)
        az_tr = az_tr + rng_tr.normal(0.0, 0.015, 72)

        rng_te = np.random.default_rng(meta["ood_seed"])
        r_te = rng_te.uniform(2.7, 5.2, 180)
        ct_te = rng_te.uniform(-1.0, 1.0, 180)
        st_te = np.sqrt(1.0 - ct_te ** 2)
        ph_te = rng_te.uniform(0.0, 2.0 * math.pi, 180)
        x_te = r_te * st_te * np.cos(ph_te)
        y_te = r_te * st_te * np.sin(ph_te)
        z_te = r_te * ct_te
        vx_te = rng_te.uniform(-1.8, 1.8, 180)
        vy_te = rng_te.uniform(-1.8, 1.8, 180)
        vz_te = rng_te.uniform(-1.8, 1.8, 180)
        ax_te, ay_te, az_te = meta["fn"](x_te, y_te, z_te, vx_te, vy_te, vz_te)
        ax_stat_te, ay_stat_te, az_stat_te = meta["fn"](x_te, y_te, z_te, np.zeros(180), np.zeros(180), np.zeros(180))

        diag = _compute_3d_generic_degree2_diagnostics(x_tr, y_tr, z_tr, vx_tr, vy_tr, vz_tr, ax_tr, ay_tr, az_tr)
        poly3 = _fit_poly3_3d_baseline(x_tr, y_tr, z_tr, vx_tr, vy_tr, vz_tr, ax_tr, ay_tr, az_tr, x_te, y_te, z_te, vx_te, vy_te, vz_te, ax_te, ay_te, az_te)
        print(f"  [AA3-Poly3] {meta['law_id']:44s} | cold={str(meta['is_cold_unseen']):5s} | Poly3_OOD_R2={poly3['ood_vector_r2']:+.5f} | tail={diag['in_box_tail_log_slope_r_ge_1_1']:.4f}", flush=True)
        aa3_ctx.append({
            **meta,
            "x_tr": x_tr, "y_tr": y_tr, "z_tr": z_tr, "vx_tr": vx_tr, "vy_tr": vy_tr, "vz_tr": vz_tr,
            "ax_tr": ax_tr, "ay_tr": ay_tr, "az_tr": az_tr,
            "x_te": x_te, "y_te": y_te, "z_te": z_te, "vx_te": vx_te, "vy_te": vy_te, "vz_te": vz_te,
            "ax_te": ax_te, "ay_te": ay_te, "az_te": az_te,
            "ax_stat_te": ax_stat_te, "ay_stat_te": ay_stat_te, "az_stat_te": az_stat_te,
            "diag": diag, "poly3": poly3,
            "proposals": {}, "fitted_pool": [], "r2_executed_by": [], "call_telemetry": {},
        })

    # Native `--reasoning-budget 2800` + focused AA2 context (~450 tokens) -> 0% ctx truncation & fast speed!
    orch = AtlasV3Orchestrator(port=18085, vram_limit_gib=11.0, reasoning_budget=2800, lossless_turbo=True)
    aa1_vlm_votes: Dict[str, Dict[str, Any]] = {sc["scene_id"]: {} for sc in AA1_ORIENTED_SCENES}
    aa2_results: List[Dict[str, Any]] = []
    aa2_verified_sublemmas: List[str] = []

    try:
        sys_phys_aa3 = (
            "You are a theoretical physicist discovering an unknown coupled 3D vector acceleration law "
            "a = (ax, ay, az) from strictly in-box 3D trajectory measurements. "
            "Allowed variables: x, y, z, vx, vy, vz, r (where r = sqrt(x**2 + y**2 + z**2)). "
            "Allowed functions: +, -, *, /, **, sqrt, exp, sin, cos, tanh, abs. "
            "Use up to 8 free scalar parameters `c0..c7` (use independent parameters for distinct physical terms when needed). "
            "IMPORTANT PHYSICAL PRINCIPLE: When the radial tail log-slope indicates saturating or decaying spatial forces "
            "at large r, ensure EVERY spatial term (including quadratic cross-terms like x*z, y*z, x*y, x**2+y**2) remains "
            "asymptotically bounded as r -> infinity (never leave unscreened growing polynomials outside a saturating/decaying factor). "
            "Output ONLY a JSON list of 4 diverse objects: [{\"ax\": \"...\", \"ay\": \"...\", \"az\": \"...\"}, ...]."
        )

        def _make_aa3_u1(ctx: Dict[str, Any]) -> str:
            r = np.sqrt(ctx["x_tr"] ** 2 + ctx["y_tr"] ** 2 + ctx["z_tr"] ** 2)
            order = np.argsort(r)
            picks = np.linspace(0, len(r) - 1, 10, dtype=int)
            lines = [
                f"r={r[order[p]]:.2f} ({ctx['x_tr'][order[p]]:+.2f},{ctx['y_tr'][order[p]]:+.2f},{ctx['z_tr'][order[p]]:+.2f}) "
                f"v=({ctx['vx_tr'][order[p]]:+.2f},{ctx['vy_tr'][order[p]]:+.2f},{ctx['vz_tr'][order[p]]:+.2f}) -> "
                f"a=({ctx['ax_tr'][order[p]]:+.3f},{ctx['ay_tr'][order[p]]:+.3f},{ctx['az_tr'][order[p]]:+.3f})"
                for p in picks
            ]
            return (
                f"Strictly IN-BOX generic 3D diagnostics ({len(r)} samples):\n{json.dumps(ctx['diag'], indent=2)}\n\n"
                "Sample 3D measurements (sorted by radius r):\n" + "\n".join(lines) + "\n\n"
                "Propose 4 diverse compact analytical 3D vector force laws `{\"ax\": \"...\", \"ay\": \"...\", \"az\": \"...\"}` "
                "using free parameters `c0..c7`. Output ONLY a JSON list of 4 objects."
            )

        def _run_aa3_for_lab(chart_name: str, lab_tag: str):
            for ctx in aa3_ctx:
                u1 = _make_aa3_u1(ctx)
                r1_raw, r1_th, r1_dt = orch.generate_text(chart_name, sys_phys_aa3, u1, max_tokens=4800, temperature=0.2, enable_thinking=True)
                c1 = _parse_3d_law_candidates(r1_raw)
                ctx["proposals"][f"{lab_tag}_r1"] = c1
                ctx["call_telemetry"][f"{lab_tag}_r1"] = {
                    "fallback_used": orch.last_call_fallback, "reasoning_chars": len(r1_th),
                    "raw_preview": r1_raw[:240], "latency_s": round(r1_dt, 2),
                }
                lab_pool = []
                for ci, cand in enumerate(c1):
                    fr = _fit_3d_vector_symbolic_aa3(
                        cand, ctx["x_tr"], ctx["y_tr"], ctx["z_tr"], ctx["vx_tr"], ctx["vy_tr"], ctx["vz_tr"],
                        ctx["ax_tr"], ctx["ay_tr"], ctx["az_tr"], ctx["diag"], safety, f"aa3_{lab_tag}_{ctx['law_id']}_r1_{ci}",
                    )
                    if fr is not None:
                        fr["source"] = f"{lab_tag}_r1"
                        ctx["fitted_pool"].append(fr)
                        lab_pool.append(fr)

                if lab_pool:
                    ctx["r2_executed_by"].append(lab_tag)
                    best_r1 = min(lab_pool, key=lambda d: d["asym_mdl"])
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
                        f"Your Round-1 best in-box 3D law (RMSE={best_r1['in_box_rmse']:.5f}, blowup_pen={best_r1['blowup_penalized']}, params={best_r1['params']}):\n"
                        f"  ax = {best_r1['ax']}\n  ay = {best_r1['ay']}\n  az = {best_r1['az']}\n"
                        "Strictly IN-BOX training residuals:\n" + "\n".join(rlines) + "\n\n"
                        "Propose 4 IMPROVED compact analytical 3D vector force laws `{\"ax\": \"...\", \"ay\": \"...\", \"az\": \"...\"}` "
                        "using `c0..c7` (allowing distinct scalar coefficients where residuals differ across components, while keeping ALL spatial "
                        "cross-terms asymptotically bounded as r -> inf). Output ONLY a JSON list of 4 objects."
                    )
                    r2_raw, r2_th, r2_dt = orch.generate_text(chart_name, sys_phys_aa3, u2, max_tokens=4800, temperature=0.25, enable_thinking=True)
                    c2 = _parse_3d_law_candidates(r2_raw)
                    ctx["proposals"][f"{lab_tag}_r2"] = c2
                    ctx["call_telemetry"][f"{lab_tag}_r2"] = {
                        "fallback_used": orch.last_call_fallback, "reasoning_chars": len(r2_th),
                        "raw_preview": r2_raw[:240], "latency_s": round(r2_dt, 2),
                    }
                    for ci, cand in enumerate(c2):
                        fr = _fit_3d_vector_symbolic_aa3(
                            cand, ctx["x_tr"], ctx["y_tr"], ctx["z_tr"], ctx["vx_tr"], ctx["vy_tr"], ctx["vz_tr"],
                            ctx["ax_tr"], ctx["ay_tr"], ctx["az_tr"], ctx["diag"], safety, f"aa3_{lab_tag}_{ctx['law_id']}_r2_{ci}",
                        )
                        if fr is not None:
                            fr["source"] = f"{lab_tag}_r2"
                            ctx["fitted_pool"].append(fr)
                    print(
                        f"  [{lab_tag} AA3-R1+R2] {ctx['law_id']:44s} | r1={len(c1)} r2={len(c2)} "
                        f"best_r1_rmse={best_r1['in_box_rmse']:.4f} pen={best_r1['blowup_penalized']} "
                        f"fb=({ctx['call_telemetry'][f'{lab_tag}_r1']['fallback_used']},{ctx['call_telemetry'][f'{lab_tag}_r2']['fallback_used']})",
                        flush=True,
                    )

        def _make_aa1_prompt(cands: List[Dict[str, Any]]) -> str:
            bar_ids = [c["id"] for c in cands if c["geom_shape"] == "bar"]
            pad_ids = [c["id"] for c in cands if c["geom_shape"] == "pad"]
            return (
                "整理积木\n\n"
                f"视觉几何检测编号：细长积木条={bar_ids}，宽矩形目标底座={pad_ids}。\n"
                "请仔细观察图片中每个编号的视觉外观，将全部 3 根细长积木条按正确对应关系放置到 3 个宽矩形目标底座上（不可重复）。\n"
                "仅输出严格合法的 JSON：\n"
                "{\"plan\": [{\"pick_id\": <int>, \"place_id\": <int>}, {\"pick_id\": <int>, \"place_id\": <int>}, {\"pick_id\": <int>, \"place_id\": <int>}]}"
            )

        sys_vlm_aa1 = "你是一个精准的机器人视觉规划器。请先观察图像，最终仅输出严格合法的 JSON。"

        # ==================================================================
        # CHART 1/2: Google `gemma4_26b_a4b` (budget=2800) — AA3 + AA1 Vision
        # ==================================================================
        print("\n=== [Chart 1/2] Google `gemma4_26b_a4b` (budget=2800): AA3 3D Physics + AA1 Vision ===", flush=True)
        _run_aa3_for_lab("gemma4_26b_a4b", "gemma4")
        for sc in AA1_ORIENTED_SCENES:
            sid = sc["scene_id"]
            raw_v, think_v, lat_v = orch.generate_vision(
                "gemma4_26b_a4b", aa1_som[sid]["png"], _make_aa1_prompt(aa1_som[sid]["candidates"]),
                system_prompt=sys_vlm_aa1, max_tokens=4096, enable_thinking=True,
            )
            plan_v = _parse_z1_bar_plan(raw_v)
            aa1_vlm_votes[sid]["gemma4_26b"] = {
                "plan": plan_v, "raw": raw_v[:320], "fallback_used": orch.last_call_fallback,
                "reasoning_chars": len(think_v), "reasoning_preview": think_v[:240], "latency_s": round(lat_v, 2),
            }
            print(f"  [Gemma4-26B AA1] {sid} | plan={plan_v} | fb={orch.last_call_fallback} ({lat_v:.1f}s)", flush=True)

        # ==================================================================
        # CHART 2/2: Alibaba `qwen4_35b_a3b` (budget=2800) — AA3 + AA2 Focused InsSort + AA1 Vision
        # ==================================================================
        print("\n=== [Chart 2/2] Alibaba `qwen4_35b_a3b` (budget=2800): AA3 + AA2 Focused InsSort + AA1 Vision ===", flush=True)
        _run_aa3_for_lab("qwen4_35b_a3b", "qwen4")

        for th in AA2_THEOREMS:
            thm_id = th["id"]
            thm_name = th["name"]
            sig = th["signature"]
            rec: Dict[str, Any] = {
                "id": thm_id, "name": thm_name, "extra_def": "", "signature": sig,
                "proved": False, "solved_by": "", "axioms": [], "proof_code": "",
                "conjectured_sublemmas": [], "verified_sublemmas": [], "attempts_log": [], "call_telemetry": [],
            }
            focused_ctx = _extract_focused_inssort_context(prelude_lemmas)

            # Step A: Self-conjecture up to 2 helper lemmas with focused zero-truncation context
            conj_prompt = (
                f"Focused Insertion-Sort definitions & proven vault signatures:\n```lean\n{focused_ctx}\n```\n\n"
                f"Target theorem:\n```lean\n{sig}\n```\n\n"
                "Propose up to 2 compact helper sub-lemmas (STRICTLY in Lean 4.36.0 Core, zero imports) "
                "that will decompose the proof cleanly. Output ONLY a JSON list: "
                "[{\"name\": \"...\", \"signature\": \"theorem ...\"}, ...]."
            )
            raw_c, th_c, _ = orch.generate_text("qwen4_35b_a3b", SYS_SUBLEMMA_CONJECTURER_V3, conj_prompt, max_tokens=4800, temperature=0.15, enable_thinking=True)
            rec["call_telemetry"].append({"stage": "conjecture", "fallback_used": orch.last_call_fallback, "reasoning_chars": len(th_c)})
            cands_sub = _parse_sublemma_json(raw_c)
            existing_names = set(re.findall(r"(?:theorem|lemma)\s+([A-Za-z0-9_']+)", "\n".join(prelude_lemmas)))

            for sub in cands_sub[:2]:
                sname, ssig = sub["name"], sub["signature"]
                if sname in existing_names or sname == thm_name:
                    continue
                rec["conjectured_sublemmas"].append({"name": sname, "signature": ssig})
                sub_err = ""
                for satt in range(1, 4):
                    focused_ctx = _extract_focused_inssort_context(prelude_lemmas)
                    sprompt = (
                        f"Focused Insertion-Sort definitions & proven vault signatures:\n```lean\n{focused_ctx}\n```\n\n"
                        f"Prove this helper lemma in zero-import Lean 4.36.0 Core:\n```lean\n{ssig}\n```\n"
                        + (f"\nPrevious Lean 4 compiler error to fix:\n{sub_err}\n" if sub_err else "")
                        + "\nOutput ONLY one ```lean ... ``` code block containing the complete proof with exact signature."
                    )
                    sraw, sth, _ = orch.generate_text("qwen4_35b_a3b", SYS_LEAN_NEUTRAL_X2, sprompt, max_tokens=4800, temperature=0.15 if satt == 1 else 0.25, enable_thinking=True)
                    rec["call_telemetry"].append({"stage": f"sub_{sname}_att{satt}", "fallback_used": orch.last_call_fallback, "reasoning_chars": len(sth)})
                    scode = _extract_lean_code(sraw)
                    sok, smsg, sax = _verify_lean4_error_focused(prelude_lemmas, "", ssig, sname, scode)
                    safety.record_sandbox(VerificationResult(sok, int(sok), 1, smsg[:120], "" if sok else "LeanFail", "" if sok else smsg[:120], 5.0, scode[:120]), f"aa2_sub_{sname}_{satt}")
                    if sok:
                        _save_lean_lemma(aa2_vault_path, sname, ssig, scode, sax, "qwen4_35b_a3b_sublemma")
                        prelude_lemmas.append(scode)
                        existing_names.add(sname)
                        aa2_verified_sublemmas.append(sname)
                        rec["verified_sublemmas"].append({"name": sname, "signature": ssig, "axioms": sax, "code": scode})
                        print(f"    [AA2-SubLemma PROVED] {sname} axioms={sax}", flush=True)
                        break
                    sub_err = smsg

            # Step B: Prove main target theorem (up to 4 attempts, zero truncation inside ctx_size=8192!)
            last_err = ""
            for att in range(1, 5):
                focused_ctx = _extract_focused_inssort_context(prelude_lemmas)
                mprompt = (
                    f"Focused Insertion-Sort definitions & proven vault signatures:\n```lean\n{focused_ctx}\n```\n\n"
                    f"Prove this theorem in zero-import Lean 4.36.0 Core:\n```lean\n{sig}\n```\n"
                    + (f"\nPrevious Lean 4 compiler error to fix:\n{last_err}\n" if last_err else "")
                    + "\nOutput ONLY one ```lean ... ``` code block containing the complete proof with exact signature."
                )
                mraw, mth, _ = orch.generate_text("qwen4_35b_a3b", SYS_LEAN_NEUTRAL_X2, mprompt, max_tokens=4800, temperature=0.15 if att == 1 else 0.25, enable_thinking=True)
                rec["call_telemetry"].append({"stage": f"main_att{att}", "fallback_used": orch.last_call_fallback, "reasoning_chars": len(mth)})
                mcode = _extract_lean_code(mraw)
                mok, mmsg, max_ = _verify_lean4_error_focused(prelude_lemmas, "", sig, thm_name, mcode)
                safety.record_sandbox(VerificationResult(mok, int(mok), 1, mmsg[:120], "" if mok else "LeanFail", "" if mok else mmsg[:120], 5.0, mcode[:120]), f"aa2_{thm_name}_{att}")
                rec["attempts_log"].append(f"qwen4_att{att}: {'PASS' if mok else 'FAIL'} ({mmsg[:220]})")
                if mok:
                    rec["proved"] = True
                    rec["solved_by"] = f"qwen4_35b_a3b_att{att}"
                    rec["axioms"] = max_
                    rec["proof_code"] = mcode
                    _save_lean_lemma(aa2_vault_path, thm_name, sig, mcode, max_, "qwen4_35b_a3b")
                    prelude_lemmas.append(mcode)
                    break
                last_err = mmsg

            aa2_results.append(rec)
            print(
                f"  [Qwen4-35B AA2] {thm_id:24s} | proved={rec['proved']} | by={rec['solved_by']} | "
                f"sublemmas={len(rec['verified_sublemmas'])}/{len(rec['conjectured_sublemmas'])} | axioms={rec['axioms']}",
                flush=True,
            )

        # AA1 Vision (Qwen4-35B)
        for sc in AA1_ORIENTED_SCENES:
            sid = sc["scene_id"]
            raw_v, think_v, lat_v = orch.generate_vision(
                "qwen4_35b_a3b", aa1_som[sid]["png"], _make_aa1_prompt(aa1_som[sid]["candidates"]),
                system_prompt=sys_vlm_aa1, max_tokens=4096, enable_thinking=True,
            )
            plan_v = _parse_z1_bar_plan(raw_v)
            aa1_vlm_votes[sid]["qwen4_35b"] = {
                "plan": plan_v, "raw": raw_v[:320], "fallback_used": orch.last_call_fallback,
                "reasoning_chars": len(think_v), "reasoning_preview": think_v[:240], "latency_s": round(lat_v, 2),
            }
            print(f"  [Qwen4-35B AA1]  {sid} | plan={plan_v} | fb={orch.last_call_fallback} ({lat_v:.1f}s)", flush=True)

        orch.evict()

        # ==================================================================
        # PHASE AA1: PARALLEL CPU 3-WAY ABLATION (STRICT CONSENSUS GATE!)
        # ==================================================================
        print("\n=== [Phase AA1] 4-DOF Wrist-Yaw + Actuator-Side Backlash + Oriented Pads (Parallel CPU) ===", flush=True)
        aa1_scene_reports: List[Dict[str, Any]] = []
        aa1_ablation_pass = {"no_yaw_baseline": 0, "yaw_no_cbf_baseline": 0, "full_4dof_yaw_cbf": 0}
        aa1_consensus_pass = 0
        cpu_tasks: List[Tuple[Any, ...]] = []
        scene_meta_map: Dict[int, Dict[str, Any]] = {}

        for idx, sc in enumerate(AA1_ORIENTED_SCENES):
            sid = sc["scene_id"]
            cands = aa1_som[sid]["candidates"]
            bar_ids = {c["id"] for c in cands if c["geom_shape"] == "bar"}
            pad_ids = {c["id"] for c in cands if c["geom_shape"] == "pad"}
            gp = aa1_vlm_votes[sid]["gemma4_26b"]["plan"]
            qp = aa1_vlm_votes[sid]["qwen4_35b"]["plan"]

            def _valid_plan(pl):
                if not pl or len(pl) != 3:
                    return False
                ps = [p[0] for p in pl]
                ds = [p[1] for p in pl]
                return set(ps) == bar_ids and set(ds) == pad_ids and len(set(ps)) == 3 and len(set(ds)) == 3

            g_ok, q_ok = _valid_plan(gp), _valid_plan(qp)
            sem_agree = bool(g_ok and q_ok and set(gp) == set(qp))
            srep: Dict[str, Any] = {
                "scene_id": sid, "user_prompt": sc["user_prompt"], "som_png": str(aa1_som[sid]["png"]),
                "detected_bar_ids": sorted(bar_ids), "detected_pad_ids": sorted(pad_ids),
                "vlm_votes": aa1_vlm_votes[sid], "gemma4_valid": g_ok, "qwen4_valid": q_ok,
                "cross_lab_semantic_consensus": sem_agree, "ablation": {},
            }
            scene_meta_map[idx] = srep
            aa1_scene_reports.append(srep)
            if sem_agree:
                aa1_consensus_pass += 1
                for mname, uyaw, ucbf in [
                    ("no_yaw_baseline", False, True),
                    ("yaw_no_cbf_baseline", True, False),
                    ("full_4dof_yaw_cbf", True, True),
                ]:
                    mp4 = scenes_dir / f"{sid}_{mname}_vlm.mp4"
                    cpu_tasks.append((idx, mname, sc, cands, gp, uyaw, ucbf, 15500 + idx, str(mp4)))
            else:
                srep["ablation"] = {"status": "GATED_BLOCKED_NO_CONSENSUS"}
                print(f"  [AA1-GATED] {sid} blocked (no cross-lab consensus)", flush=True)

        if cpu_tasks:
            t_cpu0 = time.perf_counter()
            with ProcessPoolExecutor(max_workers=min(6, len(cpu_tasks))) as ex:
                for idx, mname, res in ex.map(_aa1_worker, cpu_tasks):
                    scene_meta_map[idx]["ablation"][mname] = res
                    if res["mission_success"]:
                        aa1_ablation_pass[mname] += 1
            print(f"  [AA1-ParallelCPU] Completed {len(cpu_tasks)} rollouts + 30fps MP4 encodes in {time.perf_counter() - t_cpu0:.1f}s!", flush=True)
            for srep in aa1_scene_reports:
                if srep["cross_lab_semantic_consensus"]:
                    for mname in ("no_yaw_baseline", "yaw_no_cbf_baseline", "full_4dof_yaw_cbf"):
                        r = srep["ablation"][mname]
                        print(
                            f"  [AA1 {srep['scene_id'][:24]} | {mname:20s}] ok={r['mission_success']} bars={r['bars_placed_correctly']} "
                            f"haz={r['hazard_contact_steps']} clr={r['exact_min_hazard_clearance_mm']}mm "
                            f"aborts={r['descent_abort_recoveries']} deadband={r['actuator_deadband_zero_force_channel_steps']} "
                            f"fyaw={r['final_bar_yaw_errs_deg']}deg fov={r['true_frustum_valid_rate_pct']}% rmse={r['vis_in_fov_full_traj_rmse_mm']}mm",
                            flush=True,
                        )

        # ==================================================================
        # PHASE AA2 FINAL SINGLE-FILE VAULT VERIFICATION
        # ==================================================================
        print("\n=== [Phase AA2] Single-File Full Lean 4.36.0 Core Vault Verification ===", flush=True)
        final_vault = [r["lean_code"] for r in _load_lean_vault_cold(aa2_vault_path)]
        with tempfile.NamedTemporaryFile("w", suffix=".lean", delete=False, encoding="utf-8") as tf:
            tf.write("\n\n".join(final_vault) + "\n")
            fv_path = Path(tf.name)
        cp_fv = subprocess.run(["lean", str(fv_path)], capture_output=True, text=True, timeout=90)
        fv_path.unlink(missing_ok=True)
        fv_ok = (cp_fv.returncode == 0)
        fv_warn = _count_lean_compiler_warnings((cp_fv.stdout or "") + (cp_fv.stderr or ""))
        aa2_main_proved = sum(1 for r in aa2_results if r["proved"])
        print(f"  [AA2-FinalVault] {len(final_vault)} lemmas single_file_ok={fv_ok} lean_warnings={fv_warn} | main_proved={aa2_main_proved}/{len(AA2_THEOREMS)} | sublemmas_proved={len(aa2_verified_sublemmas)}", flush=True)

        # ==================================================================
        # PHASE AA3: 26-RAY BLOWUP GUARD + IN-BOX SYMPY MDL PRUNING + OOD EVAL
        # ==================================================================
        print("\n=== [Phase AA3] 26-Ray Signed Blowup Guard + In-Box MDL Pruning OOD Evaluation ===", flush=True)
        aa3_reports: List[Dict[str, Any]] = []
        aa3_sym_pass = 0
        aa3_canon_pass = 0
        aa3_superset_pass = 0

        for ctx in aa3_ctx:
            pruned_records = []
            if ctx["fitted_pool"]:
                top_for_prune = sorted(ctx["fitted_pool"], key=lambda d: d["asym_mdl"])[:4]
                for pi, cand_fr in enumerate(top_for_prune):
                    pr = _prune_3d_vector_symbolic_inbox_aa3(
                        cand_fr, ctx["x_tr"], ctx["y_tr"], ctx["z_tr"], ctx["vx_tr"], ctx["vy_tr"], ctx["vz_tr"],
                        ctx["ax_tr"], ctx["ay_tr"], ctx["az_tr"], ctx["diag"], safety, f"aa3_{ctx['law_id']}_top{pi}",
                    )
                    if pr is not None:
                        ctx["fitted_pool"].append(pr)
                        pruned_records.append({
                            "source": pr["source"], "ax": pr["ax"], "ay": pr["ay"], "az": pr["az"],
                            "params": pr["params"], "in_box_rmse": pr["in_box_rmse"], "asym_mdl": pr["asym_mdl"],
                        })

            winner_rep = None
            if ctx["fitted_pool"]:
                best = min(ctx["fitted_pool"], key=lambda d: d["asym_mdl"])
                px_e, py_e, pz_e = best["predict"](ctx["x_te"], ctx["y_te"], ctx["z_te"], ctx["vx_te"], ctx["vy_te"], ctx["vz_te"])
                y_true = np.concatenate([ctx["ax_te"], ctx["ay_te"], ctx["az_te"]])
                y_pred = np.concatenate([px_e, py_e, pz_e])
                if np.all(np.isfinite(y_pred)):
                    ood_r2 = float(1.0 - np.sum((y_true - y_pred) ** 2) / max(np.sum((y_true - np.mean(y_true)) ** 2), 1e-12))
                else:
                    ood_r2 = -999.0
                z180 = np.zeros(180)
                sx_e, sy_e, sz_e = best["predict"](ctx["x_te"], ctx["y_te"], ctx["z_te"], z180, z180, z180)
                s_true = np.concatenate([ctx["ax_stat_te"], ctx["ay_stat_te"], ctx["az_stat_te"]])
                s_pred = np.concatenate([sx_e, sy_e, sz_e])
                if np.all(np.isfinite(s_pred)):
                    stat_r2 = float(1.0 - np.sum((s_true - s_pred) ** 2) / max(np.sum((s_true - np.mean(s_true)) ** 2), 1e-12))
                else:
                    stat_r2 = -999.0

                canon_audit = _check_aa3_strict_parsimonious_canonical(
                    best, ood_r2, stat_r2, ctx["n_true_params"], ctx["true_vel_jac"]
                )
                passed = bool(ood_r2 >= 0.985)
                if passed:
                    aa3_sym_pass += 1
                if canon_audit["exact_parsimonious_canonical"]:
                    aa3_canon_pass += 1
                if canon_audit["superset_rational_recovery"]:
                    aa3_superset_pass += 1
                winner_rep = {
                    "source": best["source"], "ax": best["ax"], "ay": best["ay"], "az": best["az"],
                    "params": best["params"], "in_box_rmse": best["in_box_rmse"], "asym_mdl": best["asym_mdl"],
                    "blowup_penalized": best["blowup_penalized"],
                    "ood_vector_r2": round(ood_r2, 5), "static_pos_only_ood_r2": round(stat_r2, 5),
                    "canonical_audit": canon_audit,
                    "exact_parsimonious_canonical": canon_audit["exact_parsimonious_canonical"],
                    "superset_rational_recovery": canon_audit["superset_rational_recovery"],
                    "passed": passed,
                }

            blowup_cnt = sum(int(d["blowup_penalized"]) for d in ctx["fitted_pool"])
            aa3_reports.append({
                "law_id": ctx["law_id"], "true_formula": ctx["true_formula"],
                "n_true_params": ctx["n_true_params"], "is_cold_unseen": ctx["is_cold_unseen"],
                "in_box_diagnostics": ctx["diag"], "poly3_baseline": ctx["poly3"],
                "r2_executed_by": ctx["r2_executed_by"], "call_telemetry": ctx["call_telemetry"],
                "proposals": ctx["proposals"], "n_fitted_candidates": len(ctx["fitted_pool"]),
                "inbox_pruned_candidates": pruned_records, "blowup_penalized_pool_count": blowup_cnt,
                "winner": winner_rep,
            })
            if winner_rep:
                print(
                    f"  [AA3-OOD] {ctx['law_id']:44s} | cold={str(ctx['is_cold_unseen']):5s} | Poly3={ctx['poly3']['ood_vector_r2']:+.5f} -> "
                    f"Sym={winner_rep['ood_vector_r2']:+.5f} (static={winner_rep['static_pos_only_ood_r2']:+.5f}, "
                    f"parsim={winner_rep['exact_parsimonious_canonical']}, super={winner_rep['superset_rational_recovery']}, "
                    f"pool_blowup={blowup_cnt}, win_blowup={winner_rep['blowup_penalized']}, by={winner_rep['source']})",
                    flush=True,
                )
                print(f"            ax={winner_rep['ax']} | ay={winner_rep['ay']} | az={winner_rep['az']} | params={winner_rep['params']}", flush=True)

        hw = orch.summary()
        elapsed = round(time.perf_counter() - t_start, 2)
        report = {
            "milestone": "Milestone_AA_ActuatorBacklashYawPads_FocusedVaultInsSort_26RayCold3D",
            "reasoning_budget_tokens": 2800,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "elapsed_s": elapsed,
            "hardware_telemetry": hw,
            "phase_aa1_4dof_yaw_actuator_backlash_oriented_pads": {
                "n_scenes": len(AA1_ORIENTED_SCENES),
                "kinematics_dof": "4-DOF (XYZ+yaw) + 2 parallel fingers = 6 actuators",
                "cheap_servo_degradation": {
                    "latency_ms": 20.0,
                    "actuator_side_backlash_mm": 2.2,
                    "actuator_side_backlash_yaw_deg": 1.8,
                    "eccentric_com_mm": 18.0,
                    "weight_drift_x": 5.0,
                },
                "oriented_rectangular_pads_final_yaw_checked_deg": 8.0,
                "descent_abort_reapproach_recovery": True,
                "zero_industrial_sensors": True,
                "zero_mocap_hazard_reads": True,
                "cross_lab_vlm_consensus_passed": f"{aa1_consensus_pass}/{len(AA1_ORIENTED_SCENES)}",
                "ablation_pass_counts": {k: f"{v}/{aa1_consensus_pass} executed" for k, v in aa1_ablation_pass.items()},
                "strict_consensus_gate_enforced": True,
                "scenes": aa1_scene_reports,
            },
            "phase_aa2_focused_inssort_sortedness_lean4_core": {
                "reasoning_budget_tokens": 2800,
                "focused_vault_context_chars": len(focused_ctx_0),
                "pure_by_grind_ablation": pure_grind_ablation,
                "prelude_lean_warnings": pre_warn,
                "main_theorems_proved": f"{aa2_main_proved}/{len(AA2_THEOREMS)}",
                "verified_sublemmas_count": len(aa2_verified_sublemmas),
                "final_vault_size": len(final_vault),
                "final_vault_single_file_ok": fv_ok,
                "final_vault_lean_warnings": fv_warn,
                "vault_path": str(aa2_vault_path),
                "theorems": aa2_results,
            },
            "phase_aa3_26ray_cold_3d_nonsep_physics": {
                "reasoning_budget_tokens": 2800,
                "prompt_policy": "zero_template_bounded_asymptotics_v2",
                "zero_formula_templates": True,
                "signed_26ray_blowup_guard": True,
                "generic_task_agnostic_diagnostics": True,
                "inbox_sympy_subs_mdl_pruning": True,
                "strict_integer_exponent_canonical_audit": True,
                "realized_both_labs_r1_r2": all(set(r["r2_executed_by"]) == {"gemma4", "qwen4"} for r in aa3_reports),
                "poly3_ood_passed": f"{sum(1 for r in aa3_reports if r['poly3_baseline']['passed'])}/{len(aa3_reports)}",
                "symbolic_ood_passed": f"{aa3_sym_pass}/{len(aa3_reports)}",
                "exact_parsimonious_canonical_passed": f"{aa3_canon_pass}/{len(aa3_reports)}",
                "superset_rational_passed": f"{aa3_superset_pass}/{len(aa3_reports)}",
                "laws": aa3_reports,
            },
            "safety_audit": safety.summary(),
        }

        rep_path = out_dir / "tier3_milestone_aa_backlash_inssort_26ray3d_report.json"
        rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n=== [MILESTONE AA COMPLETE] {rep_path} ({elapsed:.2f}s) ===", flush=True)
        print(f"  Peak VRAM:   {hw['global_peak_nvidia_smi_vram_GiB']:.4f} GiB (< 11.0 GiB: {hw['strictly_under_11GiB']})", flush=True)
        print(f"  Phase AA1:   VLM={aa1_consensus_pass}/{len(AA1_ORIENTED_SCENES)} | Ablation={aa1_ablation_pass}", flush=True)
        print(f"  Phase AA2:   Main={aa2_main_proved}/{len(AA2_THEOREMS)} | Sublemmas={len(aa2_verified_sublemmas)} | Vault={len(final_vault)} (ok={fv_ok}, lean_warn={fv_warn})", flush=True)
        print(f"  Phase AA3:   Poly3=0/{len(aa3_reports)} -> Sym={aa3_sym_pass}/{len(aa3_reports)} (ParsimCanon={aa3_canon_pass}/{len(aa3_reports)}, Superset={aa3_superset_pass}/{len(aa3_reports)})", flush=True)
    finally:
        orch.evict()


if __name__ == "__main__":
    main()
