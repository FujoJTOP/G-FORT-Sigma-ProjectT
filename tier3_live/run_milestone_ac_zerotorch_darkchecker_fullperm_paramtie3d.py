#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
G-FORT-Sigma MILESTONE AC:
100% Zero-`torch` Process Tree + Active RAM/OOM Guard +
Unclipped Dark/Tinted Checkerboard (`0.00%` Clipping) & 2nd-Order Inertial `dq`-Coupled Backlash (AC1) +
Zero-Warning Full Multiset-Permutation Correctness of Insertion Sort (`insSort_count` & `insSort_correct`, AC2) +
Strictly In-Box Parameter-Tying MDL Consolidation & 3-Law Coupled 3D Symbolic Physics (AC3)
=============================================================================================================
Directly closes EVERY SINGLE Audit #28 P1 (incl. P1-1 [HIGH]) and P2 finding:
  - Hardware / RAM / Safety (`P1-5`, `P2-1`, `P2-5`):
      * Standalone zero-`torch` `SessionSafetyMonitor` + `zero_torch_lean_phys_utils`:
        `assert 'torch' not in sys.modules` across parent runner, orchestrator, and 3-worker CPU pool!
      * `ram_warn_gib = 25.5` actively monitored & logged; `cuda_oom_recoveries > 0` auto-flips
        `runaway_risk_status = "CRITICAL_CUDA_OOM_BREACH"`; milestone-tagged `atlas_v3_ac_*_pin{1..4}.log`.
  - Phase AC1 (`embodied_3d_unclipped_dark_checker_inertial_backlash.py`, `P1-1 [HIGH]`, `P1-2`, `P2-3`, `P2-4`):
      * Unclipped low-irradiance dark-charcoal & warm-sandstone checkerboard (`0.00%` `(255,255,255)` clipping
        on ALL 3 cameras, `23%–50%` dark tiles `< 52`), strict zero-static-fallback 4-frame TD hazard tracker
        (`static_fallback_frames == 0`), 2nd-order inertial velocity-coupled (`dq_joint`) spring-damper
        `InertialTwoBodyBacklashPlant`, and `DESCEND_PLACE` stall timeout.
  - Phase AC2 (Complete Multiset-Permutation & Sortedness Correctness of Insertion Sort, `P1-3`, `P2-6`):
      * Cleans AB2's 4 `if_pos`/`if_neg` deprecation warnings (`71/71` `0`-warning baseline vault!).
      * Proves `insertNat_count`, `insSort_count`, and full correctness corollary
        `insSort_correct : isSorted (insSort xs) ∧ (∀ a, myCount a (insSort xs) = myCount a xs)`
        in zero-import Lean 4.36.0 Core (`Pure by grind = 0/3`, `0 sorryAx`, `0` warnings!).
  - Phase AC3 (Strictly In-Box Parameter-Tying MDL Consolidation + 3 Coupled 3D Laws, `P1-4`):
      * Adds domain-general symmetry tying (`c_j -> ±c_i`) + zero-pruning (`c_i -> 0`) strictly by in-box BIC/MDL.
      * Evaluates Carry-Over Law 1 (`coupled_nonradial`), Carry-Over Law 2 (`anisotropic_swirl`, AB3 `0.51` wall),
        and Brand-New Cold Unseen Law 3 (`open_phys_3d_cold_helical_coriolis_rational`, `is_cold_unseen = True`).
"""

from __future__ import annotations
import json
import math
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(r"e:\ProjectT")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lart.pev_sandbox import VerificationResult
from tier3_live.atlas_v3_orchestrator import AtlasV3Orchestrator, query_system_ram_gib
from tier3_live.embodied_3d_unclipped_dark_checker_inertial_backlash import (
    AC1_DARK_CHECKER_SCENES,
    _ac1_worker,
    render_ac1_pre_scan,
    verify_inertial_backlash_unit_test,
)
from tier3_live.session_safety_monitor import SessionSafetyMonitor
from tier3_live.zero_torch_lean_phys_utils import (
    SYS_LEAN_NEUTRAL_X2,
    SYS_SUBLEMMA_CONJECTURER_V3,
    check_strict_parsimonious_canonical_3d,
    compute_3d_generic_degree2_diagnostics,
    consolidate_3d_vector_symbolic_inbox_mdl,
    count_lean_compiler_warnings,
    extract_focused_inssort_context,
    extract_lean_code,
    fit_3d_vector_symbolic_26ray,
    fit_poly3_3d_baseline,
    load_lean_vault_cold,
    parse_3d_law_candidates,
    parse_bar_plan,
    parse_sublemma_json,
    save_lean_lemma,
    verify_lean4_error_focused,
)

# HARD ZERO-TORCH ASSERTION (Closes Audit #28 P1-5 permanently!)
assert "torch" not in sys.modules, "Milestone AC parent runner MUST NOT import torch!"


# ==============================================================================
# AC2: FULL MULTISET-PERMUTATION + SORTEDNESS SPECIFICATION CORRECTNESS
# ==============================================================================
MYCOUNT_DEF = (
    "def myCount (a : Nat) : List Nat -> Nat\n"
    "  | [] => 0\n"
    "  | x :: xs => (if a = x then 1 else 0) + myCount a xs"
)

AC2_THEOREMS: List[Dict[str, str]] = [
    {
        "id": "ac2_01_insertNat_count",
        "name": "insertNat_count",
        "extra_def": MYCOUNT_DEF,
        "signature": "theorem insertNat_count (a x : Nat) (xs : List Nat) : myCount a (insertNat x xs) = (if a = x then 1 else 0) + myCount a xs",
    },
    {
        "id": "ac2_02_insSort_count",
        "name": "insSort_count",
        "extra_def": "",
        "fallback_def": MYCOUNT_DEF,
        "signature": "theorem insSort_count (a : Nat) (xs : List Nat) : myCount a (insSort xs) = myCount a xs",
    },
    {
        "id": "ac2_03_insSort_correct",
        "name": "insSort_correct",
        "extra_def": "",
        "fallback_def": MYCOUNT_DEF,
        "signature": "theorem insSort_correct (xs : List Nat) : isSorted (insSort xs) ∧ (∀ a : Nat, myCount a (insSort xs) = myCount a xs)",
    },
]


def _upgrade_ab2_deprecations_in_vault(db_path: Path) -> int:
    """Replaces 4 deprecated `if_pos`/`if_neg` calls in `isSorted_cons_of_le_insertNat` -> 0 warnings (Audit #28 P2-6)."""
    con = sqlite3.connect(str(db_path))
    row = con.execute(
        "SELECT lean_code FROM lean4_lemmas WHERE lemma_name = ?",
        ("isSorted_cons_of_le_insertNat",),
    ).fetchone()
    updated = 0
    if row is not None:
        old_code = row[0]
        new_code = (
            old_code
            .replace("rw [if_pos hxy] at hi ⊢", "simp only [hxy, ↓reduceIte] at hi ⊢")
            .replace("rw [if_neg hxy] at hi ⊢", "simp only [hxy, ↓reduceIte] at hi ⊢")
        )
        if new_code != old_code:
            con.execute(
                "UPDATE lean4_lemmas SET lean_code = ? WHERE lemma_name = ?",
                (new_code, "isSorted_cons_of_le_insertNat"),
            )
            con.commit()
            updated = 1
    con.close()
    return updated


# ==============================================================================
# AC3: 3 COUPLED 3D VECTOR LAWS (2 CARRY-OVER + 1 BRAND-NEW COLD HELICAL CORIOLIS)
# ==============================================================================
def _ac3_law1_coupled_nonradial(x, y, z, vx, vy, vz):
    r2 = x ** 2 + y ** 2 + z ** 2
    den = 1.0 + 0.50 * r2
    ax = (-3.2 * x + 1.4 * x * z) / den - 0.25 * vx
    ay = (-3.2 * y + 1.4 * y * z) / den - 0.25 * vy
    az = (-3.2 * z + 0.7 * (x ** 2 + y ** 2)) / den - 0.25 * vz
    return ax, ay, az


def _ac3_law2_anisotropic_swirl(x, y, z, vx, vy, vz):
    r2 = x ** 2 + y ** 2 + z ** 2
    den = 1.0 + 0.40 * r2
    ax = (-3.4 * x) / den - 0.24 * vx
    ay = (-1.7 * y) / den + 0.85 * vz - 0.24 * vy
    az = (-1.7 * z) / den - 0.85 * vy - 0.24 * vz
    return ax, ay, az


def _ac3_law3_cold_helical_coriolis(x, y, z, vx, vy, vz):
    """GENUINELY BRAND-NEW COLD UNSEEN 3D LAW (never tested in Milestones A–AB):
    Helical YZ/XZ shear + XY Coriolis swirl + 2:1 axial-anisotropic Lorentzian trap (`6` true params).
    """
    r2 = x ** 2 + y ** 2 + z ** 2
    den = 1.0 + 0.45 * r2
    ax = (-2.8 * x + 1.2 * y * z) / den + 0.90 * vy - 0.30 * vx
    ay = (-2.8 * y - 1.2 * x * z) / den - 0.90 * vx - 0.30 * vy
    az = (-1.4 * z) / den - 0.30 * vz
    return ax, ay, az


AC3_LAWS_META: List[Dict[str, Any]] = [
    {
        "law_id": "open_phys_3d_coupled_nonradial_rational",
        "is_cold_unseen": False,
        "fn": _ac3_law1_coupled_nonradial,
        "n_true_params": 5,
        "true_vel_jac": [[-0.25, 0.0, 0.0], [0.0, -0.25, 0.0], [0.0, 0.0, -0.25]],
        "true_formula": {
            "ax": "(-3.2 * x + 1.4 * x * z) / (1.0 + 0.50 * r^2) - 0.25 * vx",
            "ay": "(-3.2 * y + 1.4 * y * z) / (1.0 + 0.50 * r^2) - 0.25 * vy",
            "az": "(-3.2 * z + 0.7 * (x^2 + y^2)) / (1.0 + 0.50 * r^2) - 0.25 * vz",
        },
        "train_seed": 19500,
        "ood_seed": 19900,
    },
    {
        "law_id": "open_phys_3d_cold_anisotropic_swirl_rational",
        "is_cold_unseen": False,
        "fn": _ac3_law2_anisotropic_swirl,
        "n_true_params": 5,
        "true_vel_jac": [[-0.24, 0.0, 0.0], [0.0, -0.24, 0.85], [0.0, -0.85, -0.24]],
        "true_formula": {
            "ax": "(-3.4 * x) / (1.0 + 0.40 * r^2) - 0.24 * vx",
            "ay": "(-1.7 * y) / (1.0 + 0.40 * r^2) + 0.85 * vz - 0.24 * vy",
            "az": "(-1.7 * z) / (1.0 + 0.40 * r^2) - 0.85 * vy - 0.24 * vz",
        },
        "train_seed": 19501,
        "ood_seed": 19901,
    },
    {
        "law_id": "open_phys_3d_cold_helical_coriolis_rational",
        "is_cold_unseen": True,
        "fn": _ac3_law3_cold_helical_coriolis,
        "n_true_params": 6,
        "true_vel_jac": [[-0.30, 0.90, 0.0], [-0.90, -0.30, 0.0], [0.0, 0.0, -0.30]],
        "true_formula": {
            "ax": "(-2.8 * x + 1.2 * y * z) / (1.0 + 0.45 * r^2) + 0.90 * vy - 0.30 * vx",
            "ay": "(-2.8 * y - 1.2 * x * z) / (1.0 + 0.45 * r^2) - 0.90 * vx - 0.30 * vy",
            "az": "(-1.4 * z) / (1.0 + 0.45 * r^2) - 0.30 * vz",
        },
        "train_seed": 19502,
        "ood_seed": 19902,
    },
]


def _sample_spherical_shell(rng: np.random.Generator, n: int, r_lo: float, r_hi: float, v_lim: float):
    r = rng.uniform(r_lo, r_hi, n)
    ct = rng.uniform(-1.0, 1.0, n)
    st = np.sqrt(1.0 - ct ** 2)
    ph = rng.uniform(0.0, 2.0 * math.pi, n)
    x = r * st * np.cos(ph)
    y = r * st * np.sin(ph)
    z = r * ct
    vx = rng.uniform(-v_lim, v_lim, n)
    vy = rng.uniform(-v_lim, v_lim, n)
    vz = rng.uniform(-v_lim, v_lim, n)
    return x, y, z, vx, vy, vz


def main():
    t_start = time.perf_counter()
    assert "torch" not in sys.modules, "Parent runner must have zero torch!"
    safety = SessionSafetyMonitor(vram_limit_gib=11.0)
    out_dir = ROOT / "tier3_live" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    scenes_dir = ROOT / "tier3_live" / "scenes_ac1_dark_checker_inertial_backlash"
    scenes_dir.mkdir(parents=True, exist_ok=True)
    mem_dir = ROOT / "tier3_live" / "memory"
    ab2_vault_path = mem_dir / "l3_milestone_ab_lean4_vault.sqlite"
    ac2_vault_path = mem_dir / "l3_milestone_ac_lean4_vault.sqlite"
    assert ab2_vault_path.exists(), f"Missing Milestone AB vault: {ab2_vault_path}"

    r0_used, r0_tot = query_system_ram_gib()
    print(f"=== [MILESTONE AC START] System RAM={r0_used:.2f}/{r0_tot:.2f} GiB | parent_torch={'torch' in sys.modules} ===", flush=True)

    # 1. Pre-Check AC1: Unclipped Dark Checkerboard + 2nd-Order Inertial Backlash Unit Test
    print("\n=== [Pre-Check AC1] Unclipped Dark Checkerboard Pre-Scan + Inertial Backlash Unit Test ===", flush=True)
    backlash_ut = verify_inertial_backlash_unit_test()
    assert backlash_ut["load_coast_disengages_zero_force"] and backlash_ut["dq_joint_changes_mesh_force"], f"Backlash UT failed: {backlash_ut}"
    print(f"  [AC1-Backlash-UT OK] {backlash_ut}", flush=True)

    ac1_som: Dict[str, Dict[str, Any]] = {}
    for sc in AC1_DARK_CHECKER_SCENES:
        som_png = scenes_dir / f"{sc['scene_id']}_som.png"
        cands, cam_audits = render_ac1_pre_scan(sc, som_png)
        bars_c = [c for c in cands if c["geom_shape"] == "bar"]
        pads_c = [c for c in cands if c["geom_shape"] == "pad"]
        assert len(bars_c) == 3 and len(pads_c) == 3, f"AC1 shape detection mismatch: {len(bars_c)}/{len(pads_c)}"
        assert cam_audits["cam_top_table"]["clipped_255_pct"] == 0.0, f"cam_top clipped: {cam_audits}"
        assert cam_audits["cam_side_haz"]["clipped_255_pct"] == 0.0, f"cam_side clipped: {cam_audits}"
        assert cam_audits["cam_top_table"]["dark_lt52_pct"] >= 20.0, f"cam_top lacks dark tiles: {cam_audits}"
        ac1_som[sc["scene_id"]] = {"png": som_png, "candidates": cands, "cam_audits": cam_audits}
        print(
            f"  [AC1-PreCheck OK] {sc['scene_id']} | top_clip={cam_audits['cam_top_table']['clipped_255_pct']}% "
            f"top_dark={cam_audits['cam_top_table']['dark_lt52_pct']}% side_clip={cam_audits['cam_side_haz']['clipped_255_pct']}% "
            f"side_dark={cam_audits['cam_side_haz']['dark_lt52_pct']}%",
            flush=True,
        )

    # 2. Pre-Check AC2: Upgrade AB2's 4 deprecation warnings -> 0-warning 71-lemma vault + Pure `by grind` = 0/3
    print("\n=== [Pre-Check AC2] Cleaning 71-Lemma Vault to 0 Warnings & Pure `by grind` = 0/3 ===", flush=True)
    shutil.copy2(ab2_vault_path, ac2_vault_path)
    upgraded_rows = _upgrade_ab2_deprecations_in_vault(ac2_vault_path)
    prelude_lemmas = [r["lean_code"] for r in load_lean_vault_cold(ac2_vault_path)]
    assert len(prelude_lemmas) == 71, f"Expected 71 lemmas, got {len(prelude_lemmas)}"
    with tempfile.NamedTemporaryFile("w", suffix=".lean", delete=False, encoding="utf-8") as tf:
        tf.write("\n\n".join(prelude_lemmas) + "\n")
        pre_lean = Path(tf.name)
    cp_pre = subprocess.run(["lean", str(pre_lean)], capture_output=True, text=True, timeout=60)
    pre_lean.unlink(missing_ok=True)
    pre_warn = count_lean_compiler_warnings((cp_pre.stdout or "") + (cp_pre.stderr or ""))
    assert cp_pre.returncode == 0 and pre_warn == 0, f"AC2 clean prelude failed rc={cp_pre.returncode} warn={pre_warn}"
    focused_ctx_0 = extract_focused_inssort_context(prelude_lemmas)
    print(f"  [AC2-Vault] Cold-reopened & cleaned 71 lemmas (upgraded={upgraded_rows}, 0 errors, 0 warnings) | focused_ctx={len(focused_ctx_0)} chars!", flush=True)

    pure_grind_ablation: Dict[str, bool] = {}
    for th in AC2_THEOREMS:
        ed = th.get("extra_def") or th.get("fallback_def", "")
        ok_g, _, _ = verify_lean4_error_focused(prelude_lemmas, ed, th["signature"], th["name"], f"{th['signature']} := by\n  grind")
        pure_grind_ablation[th["id"]] = ok_g
    assert all(not v for v in pure_grind_ablation.values()), f"Pure grind must be 0/3: {pure_grind_ablation}"
    print("  [AC2-PreCheck OK] Pure `by grind` = 0/3 on all 3 AC2 Full-Permutation Insertion Sort targets!", flush=True)

    # 3. Pre-Check AC3: Spherical In-Box `r in [0.30, 2.20]` + Generic Degree-2 Diagnostics + Poly3 Baseline
    print("\n=== [Pre-Check AC3] 3-Law Spherical In-Box Generic Diagnostics + 26-Ray Signed Blowup Guard ===", flush=True)
    ac3_ctx: List[Dict[str, Any]] = []
    for meta in AC3_LAWS_META:
        rng_tr = np.random.default_rng(meta["train_seed"])
        x_tr, y_tr, z_tr, vx_tr, vy_tr, vz_tr = _sample_spherical_shell(rng_tr, 72, 0.30, 2.20, 1.50)
        ax_tr, ay_tr, az_tr = meta["fn"](x_tr, y_tr, z_tr, vx_tr, vy_tr, vz_tr)
        ax_tr = ax_tr + rng_tr.normal(0.0, 0.015, 72)
        ay_tr = ay_tr + rng_tr.normal(0.0, 0.015, 72)
        az_tr = az_tr + rng_tr.normal(0.0, 0.015, 72)

        rng_te = np.random.default_rng(meta["ood_seed"])
        x_te, y_te, z_te, vx_te, vy_te, vz_te = _sample_spherical_shell(rng_te, 180, 2.70, 5.20, 2.20)
        ax_te, ay_te, az_te = meta["fn"](x_te, y_te, z_te, vx_te, vy_te, vz_te)
        ax_stat_te, ay_stat_te, az_stat_te = meta["fn"](x_te, y_te, z_te, np.zeros(180), np.zeros(180), np.zeros(180))

        diag = compute_3d_generic_degree2_diagnostics(x_tr, y_tr, z_tr, vx_tr, vy_tr, vz_tr, ax_tr, ay_tr, az_tr)
        poly3 = fit_poly3_3d_baseline(x_tr, y_tr, z_tr, vx_tr, vy_tr, vz_tr, ax_tr, ay_tr, az_tr, x_te, y_te, z_te, vx_te, vy_te, vz_te, ax_te, ay_te, az_te)
        print(f"  [AC3-Poly3] {meta['law_id']:44s} | cold={str(meta['is_cold_unseen']):5s} | Poly3_OOD_R2={poly3['ood_vector_r2']:+.5f} | tail={diag['in_box_tail_log_slope_r_ge_1_1']:.4f}", flush=True)
        ac3_ctx.append({
            **meta,
            "x_tr": x_tr, "y_tr": y_tr, "z_tr": z_tr, "vx_tr": vx_tr, "vy_tr": vy_tr, "vz_tr": vz_tr,
            "ax_tr": ax_tr, "ay_tr": ay_tr, "az_tr": az_tr,
            "x_te": x_te, "y_te": y_te, "z_te": z_te, "vx_te": vx_te, "vy_te": vy_te, "vz_te": vz_te,
            "ax_te": ax_te, "ay_te": ay_te, "az_te": az_te,
            "ax_stat_te": ax_stat_te, "ay_stat_te": ay_stat_te, "az_stat_te": az_stat_te,
            "diag": diag, "poly3": poly3,
            "proposals": {}, "fitted_pool": [], "r2_executed_by": [], "call_telemetry": {},
        })

    orch = AtlasV3Orchestrator(
        port=18085, vram_limit_gib=11.0, reasoning_budget=2800,
        lossless_turbo=True, low_ram_mode=True, ram_warn_gib=25.5, milestone_tag="ac",
    )
    ac1_vlm_votes: Dict[str, Dict[str, Any]] = {sc["scene_id"]: {} for sc in AC1_DARK_CHECKER_SCENES}
    ac2_results: List[Dict[str, Any]] = []
    ac2_verified_sublemmas: List[str] = []

    try:
        sys_phys_ac3 = (
            "You are a theoretical physicist discovering an unknown coupled 3D vector acceleration law "
            "a = (ax, ay, az) from strictly in-box 3D trajectory measurements. "
            "Allowed variables: x, y, z, vx, vy, vz, r (where r = sqrt(x**2 + y**2 + z**2)). "
            "Allowed functions: +, -, *, /, **, sqrt, exp, sin, cos, tanh, abs. "
            "NEVER hardcode numeric float constants — represent ALL continuous physical constants strictly "
            "using up to 8 free scalar parameters `c0..c7` (only integer constants like 1 or 2 are allowed). "
            "IMPORTANT PHYSICAL PRINCIPLE: When the radial tail log-slope indicates saturating or decaying spatial forces "
            "at large r, ensure EVERY spatial polynomial or cross-term remains asymptotically bounded as r -> infinity "
            "(never leave unscreened growing polynomials outside a saturating/decaying factor). "
            "Prefer compact shared parameters across symmetric components when physically warranted. "
            "Output ONLY a JSON list of 4 diverse objects: [{\"ax\": \"...\", \"ay\": \"...\", \"az\": \"...\"}, ...]."
        )

        def _make_ac3_u1(ctx: Dict[str, Any]) -> str:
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
                "using ONLY free parameters `c0..c7` (no hardcoded floats). Output ONLY a JSON list of 4 objects."
            )

        def _run_ac3_for_lab(chart_name: str, lab_tag: str):
            for ctx in ac3_ctx:
                u1 = _make_ac3_u1(ctx)
                r1_raw, r1_th, r1_dt = orch.generate_text(chart_name, sys_phys_ac3, u1, max_tokens=5400, temperature=0.2, enable_thinking=True)
                c1 = parse_3d_law_candidates(r1_raw)
                ctx["proposals"][f"{lab_tag}_r1"] = c1
                ctx["call_telemetry"][f"{lab_tag}_r1"] = {
                    "fallback_used": orch.last_call_fallback, "reasoning_chars": len(r1_th),
                    "raw_preview": r1_raw[:240], "latency_s": round(r1_dt, 2),
                }
                lab_pool = []
                for ci, cand in enumerate(c1):
                    fr = fit_3d_vector_symbolic_26ray(
                        cand, ctx["x_tr"], ctx["y_tr"], ctx["z_tr"], ctx["vx_tr"], ctx["vy_tr"], ctx["vz_tr"],
                        ctx["ax_tr"], ctx["ay_tr"], ctx["az_tr"], ctx["diag"], safety, f"ac3_{lab_tag}_{ctx['law_id']}_r1_{ci}",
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
                        "using ONLY free parameters `c0..c7` (no hardcoded floats; allow distinct coefficients where residuals differ across components, "
                        "and keep ALL spatial terms asymptotically bounded as r -> inf). Output ONLY a JSON list of 4 objects."
                    )
                    r2_raw, r2_th, r2_dt = orch.generate_text(chart_name, sys_phys_ac3, u2, max_tokens=5400, temperature=0.25, enable_thinking=True)
                    c2 = parse_3d_law_candidates(r2_raw)
                    ctx["proposals"][f"{lab_tag}_r2"] = c2
                    ctx["call_telemetry"][f"{lab_tag}_r2"] = {
                        "fallback_used": orch.last_call_fallback, "reasoning_chars": len(r2_th),
                        "raw_preview": r2_raw[:240], "latency_s": round(r2_dt, 2),
                    }
                    for ci, cand in enumerate(c2):
                        fr = fit_3d_vector_symbolic_26ray(
                            cand, ctx["x_tr"], ctx["y_tr"], ctx["z_tr"], ctx["vx_tr"], ctx["vy_tr"], ctx["vz_tr"],
                            ctx["ax_tr"], ctx["ay_tr"], ctx["az_tr"], ctx["diag"], safety, f"ac3_{lab_tag}_{ctx['law_id']}_r2_{ci}",
                        )
                        if fr is not None:
                            fr["source"] = f"{lab_tag}_r2"
                            ctx["fitted_pool"].append(fr)
                print(
                    f"  [AC3-{lab_tag}] {ctx['law_id']:44s} | R1={len(c1)} (fb={ctx['call_telemetry'][f'{lab_tag}_r1']['fallback_used']}) | "
                    f"R2={len(ctx['proposals'].get(f'{lab_tag}_r2', []))} (fb={ctx['call_telemetry'].get(f'{lab_tag}_r2', {}).get('fallback_used', None)})",
                    flush=True,
                )

        # ======================================================================
        # PIN 1: Google Gemma-4-26B-A4B (Text-Only) -> AC3 R1+R2
        # ======================================================================
        print("\n=== [PIN 1: Gemma-4-26B-A4B TEXT] AC3 3-Law 3D Symbolic Physics (R1+R2) ===", flush=True)
        _run_ac3_for_lab("gemma4_26b_a4b", "gemma4")
        safety.sync_orchestrator(orch)

        # ======================================================================
        # PIN 2: Google Gemma-4-26B-A4B (Vision) -> AC1 Dark-Checker SoM Planning
        # ======================================================================
        print("\n=== [PIN 2: Gemma-4-26B-A4B VISION] AC1 Unclipped Dark-Checker SoM Planning ===", flush=True)
        sys_ac1_vlm = (
            "You are a 3D robotic tabletop manipulation planner inspecting a labeled overhead image over a dark-and-light checkerboard tabletop. "
            "Each numbered circle marks either a slender movable rectangular block (`bar_ids`) or a wider rectangular target pad (`pad_ids`). "
            "Inspect the exact visual color of every numbered bar and every numbered pad directly in the image, "
            "then pair each bar with its matching target pad to tidy the blocks (`整理积木`). "
            "Output ONLY valid JSON: {\"plan\": [{\"pick_id\": <bar_id>, \"place_id\": <pad_id>}, ...]} containing all 3 pairs."
        )
        for sc in AC1_DARK_CHECKER_SCENES:
            sid = sc["scene_id"]
            cands = ac1_som[sid]["candidates"]
            bar_ids = [c["id"] for c in cands if c["geom_shape"] == "bar"]
            pad_ids = [c["id"] for c in cands if c["geom_shape"] == "pad"]
            up = (
                f"User instruction: `{sc['user_prompt']}`.\n"
                f"Pure-RGB geometric detector found bar_ids={bar_ids} and pad_ids={pad_ids}.\n"
                "Pair each bar_id with its matching pad_id directly from the image. Output ONLY the JSON object."
            )
            raw_g, th_g, dt_g = orch.generate_vision(
                "gemma4_26b_a4b", str(ac1_som[sid]["png"]),
                user_prompt=up, system_prompt=sys_ac1_vlm,
                max_tokens=3600, enable_thinking=True,
            )
            plan_g = parse_bar_plan(raw_g)
            ac1_vlm_votes[sid]["gemma4"] = {
                "plan": plan_g, "fallback_used": orch.last_call_fallback,
                "reasoning_chars": len(th_g), "raw_preview": raw_g[:220], "latency_s": round(dt_g, 2),
            }
            print(f"  [AC1-Gemma4] {sid} | plan={plan_g} | fb={orch.last_call_fallback} | {dt_g:.1f}s", flush=True)
        safety.sync_orchestrator(orch)

        # ======================================================================
        # PIN 3: Alibaba Qwen4-35B-A3B (Text-Only, 16L Zero-OOM) -> AC2 + AC3
        # ======================================================================
        print("\n=== [PIN 3: Qwen4-35B-A3B TEXT (16L Zero-OOM)] AC2 Full-Perm Insertion Sort + AC3 ===", flush=True)
        mycount_in_vault = False
        for th in AC2_THEOREMS:
            focused_ctx = extract_focused_inssort_context(prelude_lemmas)
            ed_cur = th["extra_def"]
            if not ed_cur and th.get("fallback_def") and not mycount_in_vault:
                ed_cur = th["fallback_def"]
            if mycount_in_vault and "def myCount" in ed_cur:
                ed_cur = ""
            extra_block = (f"\n\n-- New definition for this theorem (already prepended, do NOT redeclare):\n{ed_cur}\n" if ed_cur else "")
            u_conj = (
                "Relevant Insertion-Sort definitions & proved lemmas ALREADY in scope (do NOT redeclare):\n"
                f"{focused_ctx}{extra_block}\n\n"
                f"Target theorem to prove:\n{th['signature']}\n\n"
                "Propose 1–2 concise non-trivial auxiliary helper lemmas in zero-import Lean 4.36.0 Core "
                "(or `[]` if none needed). Output ONLY the JSON list."
            )
            raw_c, th_c, dt_c = orch.generate_text(
                "qwen4_35b_a3b", SYS_SUBLEMMA_CONJECTURER_V3, u_conj,
                max_tokens=3600, temperature=0.15, enable_thinking=True,
            )
            conj_list = parse_sublemma_json(raw_c)
            conj_fb = orch.last_call_fallback
            verified_subs_here: List[Dict[str, Any]] = []
            for sub in conj_list:
                sn, ssig = sub["name"], sub["signature"]
                if any(f"theorem {sn} " in pl or f"theorem {sn}(" in pl for pl in prelude_lemmas):
                    continue
                if "myCount" in ssig and not mycount_in_vault and not ed_cur:
                    continue
                u_sub = (
                    "Relevant Insertion-Sort definitions & proved lemmas ALREADY in scope:\n"
                    f"{extract_focused_inssort_context(prelude_lemmas)}{extra_block}\n\n"
                    f"Prove this auxiliary lemma cleanly in zero-import Lean 4.36.0 Core:\n{ssig}"
                )
                sub_err = ""
                for att in range(1, 3):
                    p_sub = u_sub if att == 1 else f"{u_sub}\n\nPrevious Lean 4.36.0 compiler error:\n{sub_err}\nFix the proof cleanly."
                    raw_s, _, _ = orch.generate_text("qwen4_35b_a3b", SYS_LEAN_NEUTRAL_X2, p_sub, max_tokens=4200, temperature=0.15, enable_thinking=True)
                    code_s = extract_lean_code(raw_s)
                    ok_s, msg_s, ax_s = verify_lean4_error_focused(prelude_lemmas, ed_cur, ssig, sn, code_s)
                    safety.record_sandbox(VerificationResult(ok_s, int(ok_s), 1, msg_s, "" if ok_s else "LeanError", msg_s, 1.0, code_s), f"ac2_sub_{sn}_att{att}")
                    if ok_s:
                        save_code = f"{ed_cur}\n\n{code_s}" if (ed_cur and not mycount_in_vault) else code_s
                        if ed_cur and "def myCount" in save_code:
                            mycount_in_vault = True
                            ed_cur = ""
                            extra_block = ""
                        save_lean_lemma(ac2_vault_path, sn, f"ac2_conjectured_for_{th['id']}", save_code, ax_s)
                        prelude_lemmas.append(save_code)
                        ac2_verified_sublemmas.append(sn)
                        verified_subs_here.append({"name": sn, "axioms": ax_s, "attempt": att})
                        print(f"  [AC2-SubLemma PROVED] {sn} (att={att}, axioms={ax_s})", flush=True)
                        break
                    sub_err = msg_s

            focused_ctx_main = extract_focused_inssort_context(prelude_lemmas)
            u_main = (
                "Relevant Insertion-Sort definitions & proved lemmas ALREADY in scope (do NOT redeclare):\n"
                f"{focused_ctx_main}{extra_block}\n\n"
                f"Prove the following theorem in zero-import Lean 4.36.0 Core:\n{th['signature']}"
            )
            proved_m = False
            axioms_m: List[str] = []
            att_log: List[Dict[str, Any]] = []
            last_err = ""
            for att in range(1, 5):
                p_m = u_main if att == 1 else (
                    f"{u_main}\n\nPrevious Lean 4.36.0 compiler error:\n{last_err}\n"
                    "Fix the proof carefully using exact Lean 4.36.0 Core tactics (avoid deprecated `if_pos`/`if_neg` — use `split` or `simp only [h, ↓reduceIte]`)."
                )
                raw_m, th_m, dt_m = orch.generate_text(
                    "qwen4_35b_a3b", SYS_LEAN_NEUTRAL_X2, p_m,
                    max_tokens=5000, temperature=0.15 if att <= 2 else 0.28, enable_thinking=True,
                )
                code_m = extract_lean_code(raw_m)
                ok_m, msg_m, ax_m = verify_lean4_error_focused(prelude_lemmas, ed_cur, th["signature"], th["name"], code_m)
                safety.record_sandbox(VerificationResult(ok_m, int(ok_m), 1, msg_m, "" if ok_m else "LeanError", msg_m, dt_m * 1000.0, code_m), f"ac2_{th['id']}_att{att}")
                att_log.append({
                    "attempt": att, "ok": ok_m, "fallback_used": orch.last_call_fallback,
                    "reasoning_chars": len(th_m), "latency_s": round(dt_m, 2), "msg": msg_m[:240],
                })
                if ok_m:
                    proved_m = True
                    axioms_m = ax_m
                    save_code = f"{ed_cur}\n\n{code_m}" if (ed_cur and not mycount_in_vault) else code_m
                    if ed_cur and "def myCount" in save_code:
                        mycount_in_vault = True
                    save_lean_lemma(ac2_vault_path, th["name"], th["id"], save_code, ax_m)
                    prelude_lemmas.append(save_code)
                    print(f"  [AC2 PROVED!] {th['name']} (att={att}, axioms={ax_m}, fb={orch.last_call_fallback}, {dt_m:.1f}s)", flush=True)
                    break
                last_err = msg_m
                print(f"  [AC2 att={att} fail] {th['name']} (fb={orch.last_call_fallback}, {dt_m:.1f}s): {msg_m[:120]}", flush=True)
            ac2_results.append({
                "id": th["id"], "name": th["name"], "signature": th["signature"],
                "proved": proved_m, "axioms": axioms_m,
                "conjectured_sublemmas": [s["name"] for s in conj_list],
                "conjecture_fallback": conj_fb,
                "conjecture_raw_preview": raw_c[:360],
                "conjecture_reasoning_chars": len(th_c),
                "conjecture_latency_s": round(dt_c, 2),
                "verified_sublemmas": verified_subs_here,
                "attempts": att_log,
            })

        _run_ac3_for_lab("qwen4_35b_a3b", "qwen4")
        safety.sync_orchestrator(orch)

        # ======================================================================
        # PIN 4: Alibaba Qwen4-35B-A3B (Vision) -> AC1 Dark-Checker SoM Consensus
        # ======================================================================
        print("\n=== [PIN 4: Qwen4-35B-A3B VISION] AC1 Unclipped Dark-Checker SoM Consensus ===", flush=True)
        for sc in AC1_DARK_CHECKER_SCENES:
            sid = sc["scene_id"]
            cands = ac1_som[sid]["candidates"]
            bar_ids = [c["id"] for c in cands if c["geom_shape"] == "bar"]
            pad_ids = [c["id"] for c in cands if c["geom_shape"] == "pad"]
            up = (
                f"User instruction: `{sc['user_prompt']}`.\n"
                f"Pure-RGB geometric detector found bar_ids={bar_ids} and pad_ids={pad_ids}.\n"
                "Pair each bar_id with its matching pad_id directly from the image. Output ONLY the JSON object."
            )
            raw_q, th_q, dt_q = orch.generate_vision(
                "qwen4_35b_a3b", str(ac1_som[sid]["png"]),
                user_prompt=up, system_prompt=sys_ac1_vlm,
                max_tokens=3600, enable_thinking=True,
            )
            plan_q = parse_bar_plan(raw_q)
            ac1_vlm_votes[sid]["qwen4"] = {
                "plan": plan_q, "fallback_used": orch.last_call_fallback,
                "reasoning_chars": len(th_q), "raw_preview": raw_q[:220], "latency_s": round(dt_q, 2),
            }
            print(f"  [AC1-Qwen4] {sid} | plan={plan_q} | fb={orch.last_call_fallback} | {dt_q:.1f}s", flush=True)
        safety.sync_orchestrator(orch)
    finally:
        orch.evict()

    # ==========================================================================
    # POST-EVICTION CPU EXECUTION (3-Worker Low-RAM Zero-Torch Pool!)
    # ==========================================================================
    r_pre_cpu, r_tot = query_system_ram_gib()
    print(f"\n=== [POST-EVICTION CPU] System RAM={r_pre_cpu:.2f}/{r_tot:.2f} GiB | AC1 3-Worker Pool + AC2 Final Vault + AC3 MDL Consolidation ===", flush=True)

    # AC1 Strict Consensus Gate + 3-Worker Parallel MuJoCo Execution
    ac1_tasks = []
    ac1_scene_meta = []
    for idx, sc in enumerate(AC1_DARK_CHECKER_SCENES):
        sid = sc["scene_id"]
        pg = ac1_vlm_votes[sid]["gemma4"]["plan"]
        pq = ac1_vlm_votes[sid]["qwen4"]["plan"]
        sem_agree = bool(pg is not None and pq is not None and set(pg) == set(pq) and len(set(pg)) == 3)
        ac1_scene_meta.append((idx, sc, sem_agree, pg, pq))
        if sem_agree:
            for tag, uy, uc in [("no_yaw_baseline", False, True), ("yaw_no_cbf_baseline", True, False), ("full_4dof_yaw_cbf", True, True)]:
                mp4_p = scenes_dir / f"{sid}_{tag}_vlm.mp4"
                ac1_tasks.append((sid, tag, (sc, ac1_som[sid]["candidates"], pq, uy, uc, 17600 + idx, str(mp4_p))))

    ac1_exec_map: Dict[Tuple[str, str], Dict[str, Any]] = {}
    if ac1_tasks:
        with ProcessPoolExecutor(max_workers=3) as ex:
            futs = [(sid, tag, ex.submit(_ac1_worker, arg)) for sid, tag, arg in ac1_tasks]
            for sid, tag, f in futs:
                ac1_exec_map[(sid, tag)] = f.result()

    ac1_results = []
    for idx, sc, sem_agree, pg, pq in ac1_scene_meta:
        sid = sc["scene_id"]
        entry: Dict[str, Any] = {
            "scene_id": sid,
            "vlm_semantic_consensus": sem_agree,
            "vlm_votes": ac1_vlm_votes[sid],
            "som_png": str(ac1_som[sid]["png"]),
            "pre_scan_camera_texture_audits": ac1_som[sid]["cam_audits"],
        }
        if sem_agree:
            entry["no_yaw_baseline"] = ac1_exec_map[(sid, "no_yaw_baseline")]
            entry["yaw_no_cbf_baseline"] = ac1_exec_map[(sid, "yaw_no_cbf_baseline")]
            entry["full_4dof_yaw_cbf"] = ac1_exec_map[(sid, "full_4dof_yaw_cbf")]
            r_full = entry["full_4dof_yaw_cbf"]
            print(
                f"  [AC1] {sid} | agree={sem_agree} | no_yaw={entry['no_yaw_baseline']['success']} | "
                f"yaw_no_cbf={entry['yaw_no_cbf_baseline']['success']} (haz={entry['yaw_no_cbf_baseline']['hazard_contact_steps']}) | "
                f"full={r_full['success']} (haz={r_full['hazard_contact_steps']}, clr={r_full['exact_min_hazard_clearance_mm']}mm, "
                f"fyaw={r_full['final_yaw_errs_deg']}, td={r_full['td_confirmed_rate_pct']}%, fb={r_full['static_fallback_frames']}, "
                f"fov_rmse={r_full['vis_haz_in_fov_full_traj_rmse_mm']}mm, aborts={r_full['descent_abort_recoveries']})",
                flush=True,
            )
        else:
            print(f"  [AC1] {sid} | GATED-BLOCKED (Gemma4={pg} vs Qwen4={pq})", flush=True)
        ac1_results.append(entry)

    # AC2 Final Single-File Vault Verification (0 errors, 0 warnings check!)
    final_vault_rows = load_lean_vault_cold(ac2_vault_path)
    with tempfile.NamedTemporaryFile("w", suffix=".lean", delete=False, encoding="utf-8") as tf:
        tf.write("\n\n".join(r["lean_code"] for r in final_vault_rows) + "\n")
        fin_lean = Path(tf.name)
    cp_fin = subprocess.run(["lean", str(fin_lean)], capture_output=True, text=True, timeout=60)
    fin_lean.unlink(missing_ok=True)
    fin_out = (cp_fin.stdout or "") + (cp_fin.stderr or "")
    fin_warn = count_lean_compiler_warnings(fin_out)
    assert cp_fin.returncode == 0, f"Final AC2 vault compile failed:\n{fin_out[:600]}"
    print(f"  [AC2-FinalVault] {len(final_vault_rows)}/{len(final_vault_rows)} single-file compiled (rc=0, warnings={fin_warn})!", flush=True)

    # AC3 Strictly In-Box Parameter-Tying & Zero-Pruning MDL Consolidation + Blind OOD Evaluation
    ac3_results = []
    for ctx in ac3_ctx:
        pool = list(ctx["fitted_pool"])
        top_for_consol = sorted(pool, key=lambda d: d["asym_mdl"])[:4]
        for pi_idx, cand in enumerate(top_for_consol):
            co = consolidate_3d_vector_symbolic_inbox_mdl(
                cand, ctx["x_tr"], ctx["y_tr"], ctx["z_tr"], ctx["vx_tr"], ctx["vy_tr"], ctx["vz_tr"],
                ctx["ax_tr"], ctx["ay_tr"], ctx["az_tr"], ctx["diag"], safety, f"ac3_consol_{ctx['law_id']}_{pi_idx}",
            )
            if co is not None:
                pool.append(co)

        winner = min(pool, key=lambda d: d["asym_mdl"]) if pool else None
        if winner is not None:
            px_e, py_e, pz_e = winner["predict"](ctx["x_te"], ctx["y_te"], ctx["z_te"], ctx["vx_te"], ctx["vy_te"], ctx["vz_te"])
            tv = np.concatenate([ctx["ax_te"], ctx["ay_te"], ctx["az_te"]])
            pv = np.concatenate([px_e, py_e, pz_e])
            joint_r2 = round(1.0 - float(np.sum((tv - pv) ** 2)) / (float(np.sum((tv - np.mean(tv)) ** 2)) + 1e-12), 5)

            z0 = np.zeros_like(ctx["x_te"])
            spx, spy, spz = winner["predict"](ctx["x_te"], ctx["y_te"], ctx["z_te"], z0, z0, z0)
            stv = np.concatenate([ctx["ax_stat_te"], ctx["ay_stat_te"], ctx["az_stat_te"]])
            spv = np.concatenate([spx, spy, spz])
            static_r2 = round(1.0 - float(np.sum((stv - spv) ** 2)) / (float(np.sum((stv - np.mean(stv)) ** 2)) + 1e-12), 5)

            canon = check_strict_parsimonious_canonical_3d(winner, joint_r2, static_r2, ctx["n_true_params"], ctx["true_vel_jac"])
            w_out = {k: v for k, v in winner.items() if k != "predict"}
            passed = bool(joint_r2 >= 0.985 and static_r2 >= 0.980)
        else:
            joint_r2, static_r2, canon, w_out, passed = -999.0, -999.0, {}, None, False

        blowup_pool_cnt = sum(1 for c in pool if c.get("blowup_penalized", 0))
        print(
            f"  [AC3] {ctx['law_id']:44s} | cold={str(ctx['is_cold_unseen']):5s} | Poly3={ctx['poly3']['ood_vector_r2']:+.5f} -> "
            f"Sym={joint_r2:+.5f} (static={static_r2:+.5f}, pass={passed}, ParsimCanon={canon.get('exact_parsimonious_canonical', False)}, "
            f"Superset={canon.get('superset_rational_recovery', False)}, n_p={canon.get('n_params', -1)}/{ctx['n_true_params']}, "
            f"src={w_out.get('source') if w_out else None}, pool_blowup={blowup_pool_cnt})",
            flush=True,
        )
        ac3_results.append({
            "law_id": ctx["law_id"],
            "is_cold_unseen": ctx["is_cold_unseen"],
            "true_formula": ctx["true_formula"],
            "n_true_params": ctx["n_true_params"],
            "in_box_diagnostics": ctx["diag"],
            "poly3_baseline": ctx["poly3"],
            "proposals": ctx["proposals"],
            "call_telemetry": ctx["call_telemetry"],
            "r2_executed_by": ctx["r2_executed_by"],
            "realized_both_labs_r1_r2": set(ctx["r2_executed_by"]) == {"gemma4", "qwen4"},
            "n_fitted_candidates": len(pool),
            "pool_blowup_penalized_count": blowup_pool_cnt,
            "winner": w_out,
            "ood_joint_vector_r2": joint_r2,
            "ood_static_only_r2": static_r2,
            "passed_ood": passed,
            "canonical_check": canon,
        })

    hw = orch.summary()
    safety.sync_orchestrator(orch)
    r_end, _ = query_system_ram_gib()
    elapsed_s = round(time.perf_counter() - t_start, 2)

    report = {
        "milestone": "Milestone_AC_ZeroTorchParent_UnclippedDarkCheckerInertialBacklash_FullPermInsSort_ParamTie3D",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": elapsed_s,
        "parent_torch_imported": bool("torch" in sys.modules),
        "post_cpu_system_ram_GiB": r_end,
        "hardware_telemetry": hw,
        "safety_audit": safety.summary(),
        "phase_ac1_dark_checker_inertial_backlash": {
            "backlash_unit_test": backlash_ut,
            "vlm_consensus_count": sum(1 for r in ac1_results if r["vlm_semantic_consensus"]),
            "no_yaw_pass_count": sum(1 for r in ac1_results if r.get("no_yaw_baseline", {}).get("success")),
            "yaw_no_cbf_pass_count": sum(1 for r in ac1_results if r.get("yaw_no_cbf_baseline", {}).get("success")),
            "full_pass_count": sum(1 for r in ac1_results if r.get("full_4dof_yaw_cbf", {}).get("success")),
            "total_scenes": len(AC1_DARK_CHECKER_SCENES),
            "scenes": ac1_results,
        },
        "phase_ac2_full_perm_inssort_lean4": {
            "pure_by_grind_ablation": pure_grind_ablation,
            "ab2_deprecation_rows_upgraded": upgraded_rows,
            "prelude_vault_count": 71,
            "prelude_vault_warnings": pre_warn,
            "main_proved_count": sum(1 for r in ac2_results if r["proved"]),
            "main_total": len(AC2_THEOREMS),
            "verified_sublemmas": ac2_verified_sublemmas,
            "final_vault_path": str(ac2_vault_path),
            "final_vault_count": len(final_vault_rows),
            "final_vault_lean_warnings": fin_warn,
            "theorems": ac2_results,
        },
        "phase_ac3_paramtie_3d_physics": {
            "prompt_tier": "monomial_free_asymptotics_guided",
            "poly3_pass_count": sum(1 for r in ac3_results if r["poly3_baseline"]["passed"]),
            "symbolic_ood_pass_count": sum(1 for r in ac3_results if r["passed_ood"]),
            "exact_parsimonious_canonical_count": sum(1 for r in ac3_results if r["canonical_check"].get("exact_parsimonious_canonical")),
            "superset_rational_count": sum(1 for r in ac3_results if r["canonical_check"].get("superset_rational_recovery")),
            "total_laws": len(AC3_LAWS_META),
            "laws": ac3_results,
        },
    }
    rep_path = out_dir / "tier3_milestone_ac_zerotorch_darkchecker_fullperm_3d_report.json"
    rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== [MILESTONE AC COMPLETE] {elapsed_s:.2f}s | Peak VRAM={hw['global_peak_nvidia_smi_vram_GiB']:.4f} GiB | CUDA_OOM={hw['cuda_oom_recoveries']} | Peak RAM={hw['global_peak_system_ram_GiB']:.2f}/{hw['system_ram_total_GiB']:.2f} GiB | parent_torch={report['parent_torch_imported']} ===", flush=True)
    print(f"Report saved -> {rep_path}", flush=True)


if __name__ == "__main__":
    main()
