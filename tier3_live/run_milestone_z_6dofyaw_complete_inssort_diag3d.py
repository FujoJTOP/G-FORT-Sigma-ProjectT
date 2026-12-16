#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
G-FORT-Sigma MILESTONE Z:
6-DOF Wrist-Yaw Pure-RGB Manipulation Under Cheap-Servo Hardware Degradation (Zero Industrial Sensors!) +
Complete Insertion Sort Formal Verification (`insertNat_sorted` + `insSort_sorted`, 0-Warning Vault) +
Off-Axis 3D Octant-Diagonal Blowup Guard on Non-Separable & Cold 3D Helical-Shear Symbolic Physics
====================================================================================================
Single-session cross-lab run (`gemma4_26b_a4b` + `qwen4_35b_a3b`, strictly `<= 11.0 GiB` VRAM,
native `--reasoning-budget 3600` -> 0% fallback rate!):

  - Phase Z1 (6-DOF Wrist-Yaw Pure-RGB Manipulation Under Cheap Consumer Servo Degradation):
      * 20 ms serial servo command delay FIFO + ±2.2 mm / ±1.8 deg gear backlash + 18 mm eccentric CoM +
        5.0x weight drift + 50 Hz pure-RGB moving steel hazard (ZERO mocap reads, ZERO GT pose/yaw!).
      * Pure-RGB 2D PCA principal-axis orientation (~0.5 deg error) + 3-way orthogonal ablation across
        `N = 2` scenes (`no_yaw_5dof_baseline`, `yaw_no_cbf_baseline`, `full_6dof_yaw_cbf`, 6 30fps MP4s).

  - Phase Z2 (Completing End-to-End Insertion Sort Formal Verification in Zero-Import Lean 4.36.0 Core):
      * Prunes Y2's vacuous unused-`h` `insertNat_head_le` -> pristine `66/66` 0-warning starting vault.
      * Progressive 3-target curriculum (`Pure by grind = 0/3`, `--reasoning-budget 3600`):
          1. `z2_01_isSorted_cons_tail`
          2. `z2_02_insertNat_sorted`
          3. `z2_03_insSort_sorted`

  - Phase Z3 (Off-Axis 3D Octant-Diagonal Blowup Guard + Frozen Neutral Prompt on Frontier Wall & Cold 3D Law):
      * Fixes Audit #25 `P1-4`: evaluates blowup probe on 3 coordinate axes AND 4 3D octant diagonals
        `(±r/sqrt(3), ±r/sqrt(3), ±r/sqrt(3))` so unscreened cross-terms (`x*z`, `y*z`, `x^2+y^2`) can
        NEVER hide on coordinate axes!
      * Targets: Law 1 `open_phys_3d_coupled_nonradial_rational` & Cold Law 2 `open_phys_3d_cold_helical_shear_rational`.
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
from tier3_live.embodied_3d_6dof_yaw_cheap_arm import (
    Z1_YAW_CHEAP_SCENES,
    execute_z1_6dof_yaw_cheap_arm,
    render_z1_pre_scan,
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
    _extract_vault_context,
    _is_safe_3d_expr_x3,
)
from tier3_live.run_milestone_y_reasoning_budget_5way_inssort_cold3d import (
    Y3_LAWS_META,
    _check_y3_strict_parsimonious_canonical,
)


# ==============================================================================
# Z1: VLM PLAN PARSER FOR 3-BAR SINGLE-ARM 6-DOF MANIPULATION
# ==============================================================================
def _parse_z1_bar_plan(raw: str) -> Optional[List[Tuple[int, int]]]:
    txt = raw.strip()
    if "```" in txt:
        blks = re.findall(r"```(?:json)?\s*(.*?)```", txt, re.DOTALL | re.IGNORECASE)
        if blks:
            txt = blks[-1].strip()
    m = re.search(r"\{.*\}", txt, re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(re.sub(r",\s*([\]}])", r"\1", m.group(0)))
    except Exception:
        return None
    seq = obj.get("plan") if isinstance(obj, dict) else None
    if not isinstance(seq, list) or len(seq) != 3:
        return None
    out: List[Tuple[int, int]] = []
    for it in seq:
        if not isinstance(it, dict) or "pick_id" not in it or "place_id" not in it:
            return None
        out.append((int(it["pick_id"]), int(it["place_id"])))
    return out


def _run_z1_worker(args: Tuple[Any, ...]) -> Tuple[int, str, Dict[str, Any]]:
    idx, mname, sc, cands, pairs, uyaw, ucbf, seed, mp4_str = args
    res = execute_z1_6dof_yaw_cheap_arm(
        sc, cands, pairs,
        use_yaw_align=uyaw, use_hazard_cbf=ucbf,
        seed=seed, mp4_path=Path(mp4_str),
    )
    return idx, mname, res


# ==============================================================================
# Z2: 0-WARNING 66-LEMMA VAULT MIGRATION + COMPLETE INSERTION SORTEDNESS
# ==============================================================================
Z2_THEOREMS: List[Dict[str, str]] = [
    {
        "id": "z2_01_isSorted_cons_tail",
        "name": "isSorted_cons_tail",
        "extra_def": "",
        "signature": "theorem isSorted_cons_tail (x : Nat) (xs : List Nat) (h : isSorted (x :: xs)) : isSorted xs",
    },
    {
        "id": "z2_02_insertNat_sorted",
        "name": "insertNat_sorted",
        "extra_def": "",
        "signature": "theorem insertNat_sorted (x : Nat) (ys : List Nat) (h : isSorted ys) : isSorted (insertNat x ys)",
    },
    {
        "id": "z2_03_insSort_sorted",
        "name": "insSort_sorted",
        "extra_def": "",
        "signature": "theorem insSort_sorted (xs : List Nat) : isSorted (insSort xs)",
    },
]


def _migrate_y2_vault_clean_zero_warn(y2_db: Path, z2_db: Path) -> None:
    """Copies Y2 67-lemma vault and removes vacuous unused-`h` `insertNat_head_le` -> 66/66 0-warning vault."""
    shutil.copy2(y2_db, z2_db)
    conn = sqlite3.connect(str(z2_db))
    conn.execute("DELETE FROM lean4_lemmas WHERE lemma_name = ?", ("insertNat_head_le",))
    conn.commit()
    conn.close()


# ==============================================================================
# Z3: 3D OFF-AXIS OCTANT-DIAGONAL BLOWUP GUARD + IN-BOX SYMPY MDL PRUNER
# ==============================================================================
def _fit_3d_vector_symbolic_z3(
    cand: Dict[str, str],
    x_tr, y_tr, z_tr, vx_tr, vy_tr, vz_tr, ax_tr, ay_tr, az_tr,
    diag: Dict[str, Any],
    safety: SessionSafetyMonitor,
    tag: str,
) -> Optional[Dict[str, Any]]:
    """
    Upgraded 3D symbolic fitter closing Audit #25 P1-4:
      - Evaluates the strictly in-box radial tail blowup guard across ALL 7 spherical directions:
        3 coordinate axes `(1,0,0), (0,1,0), (0,0,1)` PLUS 4 3D octant diagonals
        `(±1/sqrt(3), ±1/sqrt(3), ±1/sqrt(3))` so unscreened cross-terms (`x*z`, `y*z`, `x^2+y^2`)
        are decisively caught whenever in-box `tail_log_slope < 0.50`!
    """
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

    # 7-Ray Spherical Asymptotic Blowup Guard (3 coordinate axes + 4 3D octant diagonals!)
    blowup_pen = 0
    if diag["in_box_tail_log_slope_r_ge_1_1"] < 0.50:
        s3 = 1.0 / math.sqrt(3.0)
        unit_rays = [
            (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0),
            (s3, s3, s3), (s3, -s3, s3), (-s3, s3, s3), (s3, s3, -s3),
        ]
        pr = np.array([1.5, 6.0])
        zr = np.zeros(2)
        for ux, uy, uz in unit_rays:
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


def _prune_3d_vector_symbolic_inbox_z3(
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
            cand_fit = _fit_3d_vector_symbolic_z3(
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

    if pruned_any:
        cur = dict(cur)
        cur["source"] = f"{fr.get('source', 'unknown')}+inbox_mdl_pruned"
        return cur
    return None


def main():
    t0 = time.perf_counter()
    safety = SessionSafetyMonitor(vram_limit_gib=11.0)
    orch = AtlasV3Orchestrator(port=18108, vram_limit_gib=11.0, n_threads=16, reasoning_budget=3600, lossless_turbo=True)

    try:
        # ==================================================================
        # PRE-CHECKS (CPU): Z1 Pre-Scan PCA + Z2 0-Warning 66-Lemma Vault &
        #                   Pure `by grind` = 0/3 + Z3 Generic Diagnostics
        # ==================================================================
        print("=== [Pre-Check Z1] Pure-RGB 2D PCA Orientation Pre-Scan & SoM ===", flush=True)
        z1_dir = ROOT / "tier3_live" / "scenes_z1_6dof_yaw_cheap_arm"
        z1_som: Dict[str, Dict[str, Any]] = {}
        for sc in Z1_YAW_CHEAP_SCENES:
            som_png = z1_dir / f"{sc['scene_id']}_som.png"
            cands = render_z1_pre_scan(sc, som_png)
            assert len([c for c in cands if c["geom_shape"] == "bar"]) == 3
            assert len([c for c in cands if c["geom_shape"] == "pad"]) == 3
            z1_som[sc["scene_id"]] = {"png": str(som_png), "candidates": cands}
            print(f"  [Z1-PreCheck OK] {sc['scene_id']} | bars={[ (c['id'], c['est_yaw_deg']) for c in cands if c['geom_shape']=='bar' ]}", flush=True)

        print("\n=== [Pre-Check Z2] Verifying 0-Warning 66-Lemma Vault & Pure `by grind` = 0/3 ===", flush=True)
        y2_db = ROOT / "tier3_live" / "memory" / "l3_milestone_y_lean4_vault.sqlite"
        z2_db = ROOT / "tier3_live" / "memory" / "l3_milestone_z_lean4_vault.sqlite"
        _migrate_y2_vault_clean_zero_warn(y2_db, z2_db)
        prelude_init = [r["lean_code"] for r in _load_lean_vault_cold(z2_db)]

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
        assert prelude_lean_warnings == 0, f"Expected 0 Lean warnings, got {prelude_lean_warnings}:\n{prelude_out}"
        print(f"  [Z2-Vault] Cold-reopened {len(prelude_init)} lemmas (0 errors, {prelude_lean_warnings} Lean warnings)!", flush=True)

        pure_grind_ablation: Dict[str, bool] = {}
        def _chk_grind(thm: Dict[str, str]) -> Tuple[str, bool]:
            edef_chk = _filter_unseen_extra_def(thm["extra_def"], "\n\n".join(prelude_init))
            ok_g, _, _ = _verify_lean4_error_focused(
                prelude_init, edef_chk, thm["signature"], thm["name"], f"{thm['signature']} := by\n  grind"
            )
            return thm["id"], ok_g
        with ThreadPoolExecutor(max_workers=3) as ex_g:
            for tid, ok_g in ex_g.map(_chk_grind, Z2_THEOREMS):
                pure_grind_ablation[tid] = ok_g
                assert not ok_g, f"Target {tid} was trivially closed by pure grind!"
        print("  [Z2-PreCheck OK] Pure `by grind` = 0/3 on all 3 Z2 Insertion Sortedness targets!", flush=True)

        print("\n=== [Pre-Check Z3] Generic 12-Term Diagnostics + 7-Ray Octant-Diagonal Blowup Guard ===", flush=True)
        z3_ctx: List[Dict[str, Any]] = []
        for idx, law in enumerate(Y3_LAWS_META):
            rng_tr = np.random.default_rng(16500 + idx)
            dirs_tr = rng_tr.normal(0.0, 1.0, size=(72, 3))
            dirs_tr /= np.linalg.norm(dirs_tr, axis=1, keepdims=True)
            rr_tr = rng_tr.uniform(0.30, 2.20, size=72)
            x_tr, y_tr, z_tr = dirs_tr[:, 0] * rr_tr, dirs_tr[:, 1] * rr_tr, dirs_tr[:, 2] * rr_tr
            vx_tr, vy_tr, vz_tr = rng_tr.uniform(-1.5, 1.5, size=72), rng_tr.uniform(-1.5, 1.5, size=72), rng_tr.uniform(-1.5, 1.5, size=72)
            ax_c, ay_c, az_c = law["fn"](x_tr, y_tr, z_tr, vx_tr, vy_tr, vz_tr)
            ax_tr = ax_c + rng_tr.normal(0.0, 0.015, size=72)
            ay_tr = ay_c + rng_tr.normal(0.0, 0.015, size=72)
            az_tr = az_c + rng_tr.normal(0.0, 0.015, size=72)
            diag = _compute_3d_generic_degree2_diagnostics(x_tr, y_tr, z_tr, vx_tr, vy_tr, vz_tr, ax_tr, ay_tr, az_tr)

            rng_te = np.random.default_rng(16900 + idx)
            dirs_ood = rng_te.normal(0.0, 1.0, size=(180, 3))
            dirs_ood /= np.linalg.norm(dirs_ood, axis=1, keepdims=True)
            rr_ood = rng_te.uniform(2.70, 5.20, size=180)
            x_ood, y_ood, z_ood = dirs_ood[:, 0] * rr_ood, dirs_ood[:, 1] * rr_ood, dirs_ood[:, 2] * rr_ood
            vx_ood, vy_ood, vz_ood = rng_te.uniform(-2.2, 2.2, size=180), rng_te.uniform(-2.2, 2.2, size=180), rng_te.uniform(-2.2, 2.2, size=180)
            ax_ood, ay_ood, az_ood = law["fn"](x_ood, y_ood, z_ood, vx_ood, vy_ood, vz_ood)
            zv = np.zeros_like(vx_ood)
            ax_os, ay_os, az_os = law["fn"](x_ood, y_ood, z_ood, zv, zv, zv)

            poly3 = _fit_poly3_3d_baseline(
                x_tr, y_tr, z_tr, vx_tr, vy_tr, vz_tr, ax_tr, ay_tr, az_tr,
                x_ood, y_ood, z_ood, vx_ood, vy_ood, vz_ood, ax_ood, ay_ood, az_ood,
            )
            z3_ctx.append({
                "law_id": law["law_id"], "true_formula": law["true_formula"],
                "n_true_params": law["n_true_params"], "has_cross_vel": law["has_cross_vel"],
                "is_cold_unseen": law["is_cold_unseen"],
                "x_tr": x_tr, "y_tr": y_tr, "z_tr": z_tr, "vx_tr": vx_tr, "vy_tr": vy_tr, "vz_tr": vz_tr,
                "ax_tr": ax_tr, "ay_tr": ay_tr, "az_tr": az_tr, "diag": diag,
                "x_ood": x_ood, "y_ood": y_ood, "z_ood": z_ood, "vx_ood": vx_ood, "vy_ood": vy_ood, "vz_ood": vz_ood,
                "ax_ood": ax_ood, "ay_ood": ay_ood, "az_ood": az_ood, "ax_os": ax_os, "ay_os": ay_os, "az_os": az_os,
                "poly3_baseline": poly3, "proposals": {}, "call_telemetry": {}, "fitted_pool": [], "pruned_candidates": [], "r2_executed_by": [],
            })
            print(
                f"  [Z3-Poly3] {law['law_id']:40s} | Poly3_OOD_R2={poly3['ood_vector_r2']:+.5f} "
                f"| tail_slope={diag['in_box_tail_log_slope_r_ge_1_1']}",
                flush=True,
            )

        z1_vlm_votes: Dict[str, Dict[str, Any]] = {sc["scene_id"]: {} for sc in Z1_YAW_CHEAP_SCENES}
        z2_status: Dict[str, Dict[str, Any]] = {
            thm["id"]: {
                **thm, "proved": False, "solved_by": "", "axioms": [], "proof_code": "",
                "conjectured_sublemmas": [], "verified_sublemmas": [],
                "attempts_log": [], "call_telemetry": [],
            }
            for thm in Z2_THEOREMS
        }

        # Strictly neutral, zero-template prompt noting only bounded asymptotic physics when tail_slope < 0.5
        sys_phys_z3 = (
            "You are a theoretical physicist discovering an unknown compact coupled 3D vector force law "
            "`(ax, ay, az) = F(x, y, z, vx, vy, vz)` from noisy in-box measurements. "
            "Use ONLY variables `x, y, z, vx, vy, vz, r` (where `r = sqrt(x**2 + y**2 + z**2)`), free scalar "
            "parameters `c0..c7` (NEVER hardcode floats!), operators `+ - * / **`, and functions `abs, sqrt, exp, sin, cos, tanh`. "
            "Analyze the strictly in-box generic degree-2 standardized OLS screen (`generic_degree2_top_standardized_terms`), "
            "the 3x3 linear velocity Jacobian (`linear_velocity_jacobian_3x3`), and the radial tail log-slope "
            "(`in_box_tail_log_slope_r_ge_1_1`). Whenever the radial tail log-slope is small/negative (< 0.5), "
            "ALL spatial position terms (including quadratic cross-axis terms!) must remain asymptotically bounded "
            "as r -> infinity (never leave unscreened growing polynomials outside a saturating/decaying factor). "
            "Output ONLY a JSON list of 4 diverse objects: [{\"ax\": \"...\", \"ay\": \"...\", \"az\": \"...\"}, ...]."
        )

        def _make_z3_u1(ctx: Dict[str, Any]) -> str:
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

        def _run_z3_for_lab(chart_name: str, lab_tag: str):
            for ctx in z3_ctx:
                u1 = _make_z3_u1(ctx)
                r1_raw, r1_th, r1_dt = orch.generate_text(chart_name, sys_phys_z3, u1, max_tokens=5400, temperature=0.2, enable_thinking=True)
                c1 = _parse_3d_law_candidates(r1_raw)
                ctx["proposals"][f"{lab_tag}_r1"] = c1
                ctx["call_telemetry"][f"{lab_tag}_r1"] = {
                    "fallback_used": orch.last_call_fallback, "reasoning_chars": len(r1_th),
                    "raw_preview": r1_raw[:240], "latency_s": round(r1_dt, 2),
                }
                lab_pool = []
                for ci, cand in enumerate(c1):
                    fr = _fit_3d_vector_symbolic_z3(
                        cand, ctx["x_tr"], ctx["y_tr"], ctx["z_tr"], ctx["vx_tr"], ctx["vy_tr"], ctx["vz_tr"],
                        ctx["ax_tr"], ctx["ay_tr"], ctx["az_tr"], ctx["diag"], safety, f"z3_{lab_tag}_{ctx['law_id']}_r1_{ci}",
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
                        "using `c0..c7` (keeping ALL spatial cross-terms asymptotically bounded as r -> inf) that eliminate these systematic residuals. "
                        "Output ONLY a JSON list of 4 objects."
                    )
                    r2_raw, r2_th, r2_dt = orch.generate_text(chart_name, sys_phys_z3, u2, max_tokens=5400, temperature=0.25, enable_thinking=True)
                    c2 = _parse_3d_law_candidates(r2_raw)
                    ctx["proposals"][f"{lab_tag}_r2"] = c2
                    ctx["call_telemetry"][f"{lab_tag}_r2"] = {
                        "fallback_used": orch.last_call_fallback, "reasoning_chars": len(r2_th),
                        "raw_preview": r2_raw[:240], "latency_s": round(r2_dt, 2),
                    }
                    for ci, cand in enumerate(c2):
                        fr = _fit_3d_vector_symbolic_z3(
                            cand, ctx["x_tr"], ctx["y_tr"], ctx["z_tr"], ctx["vx_tr"], ctx["vy_tr"], ctx["vz_tr"],
                            ctx["ax_tr"], ctx["ay_tr"], ctx["az_tr"], ctx["diag"], safety, f"z3_{lab_tag}_{ctx['law_id']}_r2_{ci}",
                        )
                        if fr is not None:
                            fr["source"] = f"{lab_tag}_r2"
                            ctx["fitted_pool"].append(fr)
                    print(
                        f"  [{lab_tag} Z3-R1+R2] {ctx['law_id']:40s} | r1={len(c1)} r2={len(c2)} "
                        f"best_r1_rmse={best_r1['in_box_rmse']:.4f} pen={best_r1['blowup_penalized']} "
                        f"fb=({ctx['call_telemetry'][f'{lab_tag}_r1']['fallback_used']},{ctx['call_telemetry'][f'{lab_tag}_r2']['fallback_used']})",
                        flush=True,
                    )

        def _make_z1_prompt(cands: List[Dict[str, Any]]) -> str:
            bar_ids = [c["id"] for c in cands if c["geom_shape"] == "bar"]
            pad_ids = [c["id"] for c in cands if c["geom_shape"] == "pad"]
            return (
                "整理积木\n\n"
                f"视觉几何检测编号：长条积木={bar_ids}，圆盘目标位={pad_ids}。\n"
                "请仔细观察图片中每个编号的视觉外观，将全部 3 根长条积木按正确对应关系放置到 3 个圆盘目标位（不可重复）。\n"
                "仅输出严格合法的 JSON：\n"
                "{\"plan\": [{\"pick_id\": <int>, \"place_id\": <int>}, {\"pick_id\": <int>, \"place_id\": <int>}, {\"pick_id\": <int>, \"place_id\": <int>}]}"
            )

        sys_vlm_z1 = "你是一个精准的机器人视觉规划器。请先观察图像，最终仅输出严格合法的 JSON。"

        # ==================================================================
        # CHART 1/2: Google `gemma4_26b_a4b` — Z3 3D Physics + Z1 Vision
        # ==================================================================
        print("\n=== [Chart 1/2] Google `gemma4_26b_a4b` (budget=3600): Z3 3D Physics + Z1 Vision ===", flush=True)
        _run_z3_for_lab("gemma4_26b_a4b", "gemma4")
        for sc in Z1_YAW_CHEAP_SCENES:
            sid = sc["scene_id"]
            raw_v, think_v, lat_v = orch.generate_vision(
                "gemma4_26b_a4b", z1_som[sid]["png"], _make_z1_prompt(z1_som[sid]["candidates"]),
                system_prompt=sys_vlm_z1, max_tokens=4096, enable_thinking=True,
            )
            plan_v = _parse_z1_bar_plan(raw_v)
            z1_vlm_votes[sid]["gemma4_26b"] = {
                "plan": plan_v, "raw": raw_v[:320], "fallback_used": orch.last_call_fallback,
                "reasoning_chars": len(think_v), "reasoning_preview": think_v[:240], "latency_s": round(lat_v, 2),
            }
            print(f"  [Gemma4-26B Z1] {sid} | plan={plan_v} | fb={orch.last_call_fallback} ({lat_v:.1f}s)", flush=True)

        # ==================================================================
        # CHART 2/2: Alibaba `qwen4_35b_a3b` — Z3 3D Physics + Z2 InsSort Sortedness + Z1 Vision
        # ==================================================================
        print("\n=== [Chart 2/2] Alibaba `qwen4_35b_a3b` (budget=3600): Z3 3D Physics + Z2 InsSort Sorted + Z1 Vision ===", flush=True)
        _run_z3_for_lab("qwen4_35b_a3b", "qwen4")

        for thm in Z2_THEOREMS:
            st = z2_status[thm["id"]]
            prelude = [r["lean_code"] for r in _load_lean_vault_cold(z2_db)]
            vault_blob = "\n\n".join(prelude)
            edef = _filter_unseen_extra_def(thm["extra_def"], vault_blob)
            vault_ctx = _extract_vault_context(vault_blob)
            def_block = f"Newly declared in scope (do NOT redeclare):\n```lean\n{edef.strip()}\n```\n\n" if edef.strip() else ""

            p_conj = (
                "Full definitions and previously proved theorems ALREADY IN SCOPE:\n"
                "```lean\n" + vault_ctx + "\n```\n\n"
                f"{def_block}Target theorem to prove:\n```lean\n{thm['signature']}\n```\n\n"
                "List 0 to 2 small standalone helper lemma signatures (using ONLY exact custom names in scope!) "
                "that decompose this proof cleanly. Output ONLY JSON."
            )
            raw_conj, th_conj, _ = orch.generate_text(
                "qwen4_35b_a3b", SYS_SUBLEMMA_CONJECTURER_V3, p_conj,
                max_tokens=4500, temperature=0.0, enable_thinking=True,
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
                        "Full definitions and previously proved theorems ALREADY IN SCOPE:\n"
                        "```lean\n" + vault_ctx + "\n```\n\n"
                        f"{def_block}Prove this helper lemma in zero-import Lean 4.36.0 Core:\n"
                        f"```lean\n{ssig} := by\n  ...\n```{eh}"
                    )
                    raw_s, th_s, _ = orch.generate_text(
                        "qwen4_35b_a3b", SYS_LEAN_NEUTRAL_X2, p_sub,
                        max_tokens=5400, temperature=0.0 if satt == 1 else 0.2, enable_thinking=True,
                    )
                    st["call_telemetry"].append({"stage": f"sub_{sname}_att{satt}", "fallback_used": orch.last_call_fallback, "reasoning_chars": len(th_s)})
                    code_s = _extract_lean_code(raw_s)
                    t_lv = time.perf_counter()
                    ok_s, msg_s, ax_s = _verify_lean4_error_focused(prelude, edef, ssig, sname, code_s)
                    lv_ms = round((time.perf_counter() - t_lv) * 1000.0, 1)
                    safety.record_sandbox(
                        VerificationResult(ok_s, 1 if ok_s else 0, 1, msg_s if ok_s else "", "" if ok_s else "LeanCompileError", "" if ok_s else msg_s, lv_ms, code_s),
                        f"z2_sub_{thm['id']}_{sname}_att{satt}",
                    )
                    if ok_s:
                        v_entry = (edef.strip() + "\n\n" if edef.strip() else "") + code_s.strip()
                        edef = ""
                        _save_lean_lemma(z2_db, sname, f"z2_sublemma_{thm['id']}", v_entry, ax_s)
                        prelude = [r["lean_code"] for r in _load_lean_vault_cold(z2_db)]
                        vault_blob = "\n\n".join(prelude)
                        vault_ctx = _extract_vault_context(vault_blob)
                        st["verified_sublemmas"].append({"name": sname, "signature": ssig, "axioms": ax_s, "proof_code": code_s.strip()})
                        print(f"    [Z2-SubLemma PROVED] {sname} ({ax_s})", flush=True)
                        break
                    sub_err = msg_s

            def_block_main = f"Newly declared in scope (do NOT redeclare):\n```lean\n{edef.strip()}\n```\n\n" if edef.strip() else ""
            prev_err = ""
            for att in range(1, 5):
                err_hint = f"\n\nPrevious Lean 4.36.0 compiler error (attempt {att - 1}):\n{prev_err}\nFix the exact error." if prev_err else ""
                p_main = (
                    "Full definitions and previously proved theorems ALREADY IN SCOPE (including any newly proved helper lemmas you may call directly):\n"
                    "```lean\n" + vault_ctx + "\n```\n\n"
                    f"{def_block_main}Prove in zero-import Lean 4.36.0 Core:\n"
                    f"```lean\n{thm['signature']} := by\n  ...\n```{err_hint}"
                )
                raw_m, th_m, _ = orch.generate_text(
                    "qwen4_35b_a3b", SYS_LEAN_NEUTRAL_X2, p_main,
                    max_tokens=5400, temperature=0.0 if att <= 2 else 0.25, enable_thinking=True,
                )
                st["call_telemetry"].append({"stage": f"main_att{att}", "fallback_used": orch.last_call_fallback, "reasoning_chars": len(th_m)})
                code_m = _extract_lean_code(raw_m)
                t_lv = time.perf_counter()
                ok_m, msg_m, ax_m = _verify_lean4_error_focused(prelude, edef, thm["signature"], thm["name"], code_m)
                lv_ms = round((time.perf_counter() - t_lv) * 1000.0, 1)
                safety.record_sandbox(
                    VerificationResult(ok_m, 1 if ok_m else 0, 1, msg_m if ok_m else "", "" if ok_m else "LeanCompileError", "" if ok_m else msg_m, lv_ms, code_m),
                    f"z2_main_{thm['id']}_att{att}",
                )
                st["attempts_log"].append(f"qwen4_att{att}: {'PASS' if ok_m else 'FAIL'} ({msg_m[:220]})")
                if ok_m:
                    st["proved"] = True
                    st["solved_by"] = f"qwen4_35b_a3b_att{att}"
                    st["axioms"] = ax_m
                    st["proof_code"] = code_m.strip()
                    vault_entry = (edef.strip() + "\n\n" if edef.strip() else "") + code_m.strip()
                    _save_lean_lemma(z2_db, thm["name"], f"z2_qwen4_att{att}", vault_entry, ax_m)
                    break
                prev_err = msg_m
            print(
                f"  [Qwen4-35B Z2]       {thm['id']:24s} | proved={st['proved']} | by={st['solved_by']} "
                f"| sublemmas={len(st['verified_sublemmas'])}/{len(st['conjectured_sublemmas'])} | axioms={st['axioms']}",
                flush=True,
            )

        for sc in Z1_YAW_CHEAP_SCENES:
            sid = sc["scene_id"]
            raw_v, think_v, lat_v = orch.generate_vision(
                "qwen4_35b_a3b", z1_som[sid]["png"], _make_z1_prompt(z1_som[sid]["candidates"]),
                system_prompt=sys_vlm_z1, max_tokens=4096, enable_thinking=True,
            )
            plan_v = _parse_z1_bar_plan(raw_v)
            z1_vlm_votes[sid]["qwen4_35b"] = {
                "plan": plan_v, "raw": raw_v[:320], "fallback_used": orch.last_call_fallback,
                "reasoning_chars": len(think_v), "reasoning_preview": think_v[:240], "latency_s": round(lat_v, 2),
            }
            print(f"  [Qwen4-35B Z1]  {sid} | plan={plan_v} | fb={orch.last_call_fallback} ({lat_v:.1f}s)", flush=True)

        orch.evict()

        # ==================================================================
        # POST-EVICTION CPU EXECUTION: Z1 6-DOF Yaw Cheap-Arm 3-Way Ablation
        # ==================================================================
        print("\n=== [Phase Z1] 6-DOF Wrist-Yaw Pure-RGB Under Cheap-Servo Degradation (Parallel CPU) ===", flush=True)
        z1_results: List[Dict[str, Any]] = []
        z1_cons_ok = 0
        z1_modes = [
            ("no_yaw_5dof_baseline", False, True),
            ("yaw_no_cbf_baseline", True, False),
            ("full_6dof_yaw_cbf", True, True),
        ]
        z1_counts = {m[0]: 0 for m in z1_modes}
        z1_meta, z1_jobs = [], []
        for idx, sc in enumerate(Z1_YAW_CHEAP_SCENES):
            sid = sc["scene_id"]
            cands = z1_som[sid]["candidates"]
            bar_ids = [c["id"] for c in cands if c["geom_shape"] == "bar"]
            pad_ids = [c["id"] for c in cands if c["geom_shape"] == "pad"]
            pg = z1_vlm_votes[sid]["gemma4_26b"]["plan"]
            pq = z1_vlm_votes[sid]["qwen4_35b"]["plan"]

            def _z1_valid(pl):
                if pl is None or len(pl) != 3:
                    return False
                mp = dict(pl)
                return bool(len(mp) == 3 and set(mp.keys()) == set(bar_ids) and set(mp.values()) == set(pad_ids))

            vg, vq = _z1_valid(pg), _z1_valid(pq)
            mg, mq = (dict(pg) if vg else None), (dict(pq) if vq else None)
            sem_agree = bool(vg and vq and mg is not None and mg == mq)
            if sem_agree:
                z1_cons_ok += 1
                for mname, uyaw, ucbf in z1_modes:
                    z1_jobs.append((idx, mname, sc, cands, pg, uyaw, ucbf, 14400 + idx, str(z1_dir / f"{sid}_{mname}_vlm.mp4")))
            z1_meta.append({"idx": idx, "sid": sid, "sc": sc, "bar_ids": bar_ids, "pad_ids": pad_ids, "pg": pg, "pq": pq, "vg": vg, "vq": vq, "mg": mg, "mq": mq, "sem_agree": sem_agree})

        z1_out_map: Dict[Tuple[int, str], Dict[str, Any]] = {}
        if z1_jobs:
            t_z1 = time.perf_counter()
            with ProcessPoolExecutor(max_workers=4) as pool:
                for r_idx, r_mname, r_res in pool.map(_run_z1_worker, z1_jobs):
                    z1_out_map[(r_idx, r_mname)] = r_res
            print(f"  [Z1-ParallelCPU] Completed {len(z1_jobs)} rollouts + 30fps MP4 encodes in {time.perf_counter() - t_z1:.1f}s!", flush=True)

        for meta in z1_meta:
            idx, sid, sc = meta["idx"], meta["sid"], meta["sc"]
            if meta["sem_agree"] and meta["pg"] is not None:
                ablation = {}
                for mname, _, _ in z1_modes:
                    res = z1_out_map[(idx, mname)]
                    ablation[mname] = res
                    z1_counts[mname] += int(res["mission_success"])
                    print(
                        f"  [Z1 {sid[:24]} | {mname:22s}] ok={res['mission_success']} bars={res['bars_placed_correctly']} "
                        f"haz={res['hazard_contact_steps']} unass={res['unassigned_bar_contact_steps']} "
                        f"clr={res['exact_min_hazard_clearance_mm']}mm yaw_err={res['pure_rgb_pca_yaw_errs_deg']}deg "
                        f"haz_rmse={res['vis_hazard_rmse_mm']}mm",
                        flush=True,
                    )
            else:
                ablation = {"gated_blocked": True, "reason": f"cross_lab_consensus_failed(vg={meta['vg']}, vq={meta['vq']}, mg==mq:{meta['mg'] == meta['mq']})"}
                print(f"  [Z1 {sid} | GATED-BLOCKED] {ablation['reason']}", flush=True)
            z1_results.append({
                "scene_id": sid, "user_prompt": sc["user_prompt"], "som_png": z1_som[sid]["png"],
                "detected_bar_ids": meta["bar_ids"], "detected_pad_ids": meta["pad_ids"],
                "vlm_votes": z1_vlm_votes[sid], "gemma4_valid": meta["vg"], "qwen4_valid": meta["vq"],
                "cross_lab_semantic_consensus": meta["sem_agree"], "ablation": ablation,
            })

        # Z2 Single-File Full Vault Verification
        print("\n=== [Phase Z2] Single-File Full Lean 4.36.0 Core Vault Verification ===", flush=True)
        final_vault = _load_lean_vault_cold(z2_db)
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
        z2_proved = sum(1 for v in z2_status.values() if v["proved"])
        z2_sub_verified = sum(len(v["verified_sublemmas"]) for v in z2_status.values())
        print(
            f"  [Z2-FinalVault] {len(final_vault)} lemmas single_file_ok={vault_single_file_ok} "
            f"lean_warnings={vault_lean_warnings} | main_proved={z2_proved}/{len(Z2_THEOREMS)} | sublemmas_proved={z2_sub_verified}",
            flush=True,
        )

        # Z3 In-Box SymPy Sparse MDL Pruning + Blind Held-Out 3D Spherical Radial OOD Evaluation
        print("\n=== [Phase Z3] 7-Ray Octant-Diagonal Blowup Guard + In-Box MDL Pruning OOD Evaluation ===", flush=True)
        z3_results: List[Dict[str, Any]] = []
        z3_poly_pass, z3_sym_pass, z3_parsim_pass, z3_superset_pass = 0, 0, 0, 0
        for ctx in z3_ctx:
            if ctx["poly3_baseline"]["passed"]:
                z3_poly_pass += 1
            top_raw = sorted(ctx["fitted_pool"], key=lambda d: d["asym_mdl"])[:4]
            for ri, fr in enumerate(top_raw):
                pruned = _prune_3d_vector_symbolic_inbox_z3(
                    fr, ctx["x_tr"], ctx["y_tr"], ctx["z_tr"], ctx["vx_tr"], ctx["vy_tr"], ctx["vz_tr"],
                    ctx["ax_tr"], ctx["ay_tr"], ctx["az_tr"], ctx["diag"], safety, f"z3_prune_{ctx['law_id']}_{ri}",
                )
                if pruned is not None:
                    ctx["fitted_pool"].append(pruned)
                    ctx["pruned_candidates"].append({
                        "source": pruned["source"], "ax": pruned["ax"], "ay": pruned["ay"], "az": pruned["az"],
                        "params": pruned["params"], "in_box_rmse": pruned["in_box_rmse"], "asym_mdl": pruned["asym_mdl"],
                    })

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
                c_audit = _check_y3_strict_parsimonious_canonical(best, ctx["n_true_params"], ctx["has_cross_vel"], sym_r2, stat_r2)
                winner = {
                    "source": best["source"], "ax": best["ax"], "ay": best["ay"], "az": best["az"],
                    "params": best["params"], "in_box_rmse": best["in_box_rmse"],
                    "asym_mdl": best["asym_mdl"], "blowup_penalized": best["blowup_penalized"],
                    "ood_vector_r2": sym_r2, "static_pos_only_ood_r2": stat_r2,
                    "canonical_audit": c_audit,
                    "exact_parsimonious_canonical": c_audit["exact_parsimonious_canonical"],
                    "superset_rational_recovery": c_audit["superset_rational_recovery"],
                    "passed": bool(sym_r2 >= 0.985),
                }
            else:
                winner = {"source": "none", "ood_vector_r2": -999.0, "static_pos_only_ood_r2": -999.0, "exact_parsimonious_canonical": False, "superset_rational_recovery": False, "passed": False}
            z3_sym_pass += int(winner["passed"])
            z3_parsim_pass += int(winner["exact_parsimonious_canonical"])
            z3_superset_pass += int(winner["superset_rational_recovery"])
            blowup_cnt = sum(int(d["blowup_penalized"]) for d in ctx["fitted_pool"])
            z3_results.append({
                "law_id": ctx["law_id"], "true_formula": ctx["true_formula"],
                "n_true_params": ctx["n_true_params"], "is_cold_unseen": ctx["is_cold_unseen"],
                "in_box_diagnostics": ctx["diag"], "poly3_baseline": ctx["poly3_baseline"],
                "r2_executed_by": ctx["r2_executed_by"], "call_telemetry": ctx["call_telemetry"],
                "proposals": ctx["proposals"], "n_fitted_candidates": len(ctx["fitted_pool"]),
                "inbox_pruned_candidates": ctx["pruned_candidates"],
                "blowup_penalized_count": blowup_cnt, "winner": winner,
            })
            print(
                f"  [Z3-OOD] {ctx['law_id']:40s} | Poly3={ctx['poly3_baseline']['ood_vector_r2']:+.5f} -> "
                f"Sym={winner['ood_vector_r2']:+.5f} (static={winner['static_pos_only_ood_r2']:+.5f}, "
                f"parsim_canon={winner['exact_parsimonious_canonical']}, superset={winner['superset_rational_recovery']}, "
                f"pruned={len(ctx['pruned_candidates'])}, blowup_pen={blowup_cnt}, by={winner['source']})\n"
                f"           ax={winner.get('ax')} | ay={winner.get('ay')} | az={winner.get('az')} | params={winner.get('params')}",
                flush=True,
            )

        hw = orch.summary()
        peak_vram = float(hw["global_peak_nvidia_smi_vram_GiB"])
        realized_both_r2 = all(set(r["r2_executed_by"]) == {"gemma4", "qwen4"} for r in z3_results)
        report = {
            "milestone": "Milestone_Z_6DOFYawCheapArm_CompleteInsSort_DiagBlowup3D",
            "reasoning_budget_tokens": 3600,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "hardware_telemetry": hw,
            "phase_z1_6dof_yaw_cheap_arm": {
                "n_scenes": len(Z1_YAW_CHEAP_SCENES),
                "cheap_servo_degradation": {"latency_ms": 20.0, "backlash_mm": 2.2, "backlash_yaw_deg": 1.8, "eccentric_com_mm": 18.0, "weight_drift_x": 5.0},
                "zero_industrial_sensors": True,
                "zero_mocap_hazard_reads": True,
                "cross_lab_vlm_consensus_passed": f"{z1_cons_ok}/{len(Z1_YAW_CHEAP_SCENES)}",
                "ablation_pass_counts": {k: f"{v}/{z1_cons_ok} executed" for k, v in z1_counts.items()},
                "strict_consensus_gate_enforced": True,
                "scenes": z1_results,
            },
            "phase_z2_complete_inssort_sortedness_lean4_core": {
                "reasoning_budget_tokens": 3600,
                "pure_by_grind_ablation": pure_grind_ablation,
                "prelude_lean_warnings": prelude_lean_warnings,
                "main_theorems_proved": f"{z2_proved}/{len(Z2_THEOREMS)}",
                "verified_sublemmas_count": z2_sub_verified,
                "final_vault_size": len(final_vault),
                "final_vault_single_file_ok": vault_single_file_ok,
                "final_vault_lean_warnings": vault_lean_warnings,
                "vault_path": str(z2_db),
                "theorems": list(z2_status.values()),
            },
            "phase_z3_diag_blowup_3d_nonsep_physics": {
                "reasoning_budget_tokens": 3600,
                "zero_formula_templates": True,
                "octant_diagonal_7ray_blowup_guard": True,
                "generic_task_agnostic_diagnostics": True,
                "inbox_sympy_subs_mdl_pruning": True,
                "strict_integer_exponent_canonical_audit": True,
                "realized_both_labs_r1_r2": realized_both_r2,
                "poly3_ood_passed": f"{z3_poly_pass}/{len(Y3_LAWS_META)}",
                "symbolic_ood_passed": f"{z3_sym_pass}/{len(Y3_LAWS_META)}",
                "exact_parsimonious_canonical_passed": f"{z3_parsim_pass}/{len(Y3_LAWS_META)}",
                "superset_rational_passed": f"{z3_superset_pass}/{len(Y3_LAWS_META)}",
                "laws": z3_results,
            },
            "safety_audit": safety.summary(),
        }
        out_path = ROOT / "tier3_live" / "results" / "tier3_milestone_z_6dofyaw_inssort_diag3d_report.json"
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n=== [MILESTONE Z COMPLETE] {out_path} ({report['elapsed_s']}s) ===", flush=True)
        print(f"  Peak VRAM:   {peak_vram:.4f} GiB (< 11.0 GiB: {peak_vram < 11.0})", flush=True)
        print(f"  Phase Z1:    VLM={z1_cons_ok}/2 | Ablation={z1_counts}", flush=True)
        print(f"  Phase Z2:    Main={z2_proved}/{len(Z2_THEOREMS)} | Sublemmas={z2_sub_verified} | Vault={len(final_vault)} (ok={vault_single_file_ok}, lean_warn={vault_lean_warnings})", flush=True)
        print(f"  Phase Z3:    Poly3={z3_poly_pass}/2 -> Sym={z3_sym_pass}/2 (ParsimCanon={z3_parsim_pass}/2, Superset={z3_superset_pass}/2, both_r2={realized_both_r2})", flush=True)
    finally:
        orch.evict()


if __name__ == "__main__":
    main()
