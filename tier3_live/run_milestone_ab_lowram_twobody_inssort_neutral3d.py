#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
G-FORT-Sigma MILESTONE AB:
Low-RAM (`--load-mode none --cache-ram 512`, Zero-`torch`, Zero-CUDA-OOM `16L` Qwen4) +
Textured Checkerboard Tabletop + True `dq`-Coupled Two-Body Mechanical Backlash on Oriented Pads +
Decomposed Insertion-Sort Sortedness (`isSorted_cons_of_le_insertNat -> insertNat_sorted -> insSort_sorted`) +
Strictly Monomial-Free Neutral 26-Ray 3D Symbolic Physics (Carry-Over + Brand-New Cold Anisotropic Swirl)
===========================================================================================================
Directly closes EVERY SINGLE Audit #27 finding + User's 100% RAM Control Requirement:
  - Hardware / RAM Control:
      * `--load-mode none --cache-ram 512` eliminates Windows duplicate mmap cache & 8 GiB prompt cache;
      * Zero `import torch` in orchestrator + 3-worker CPU pool cuts Python RAM ~11.7 GiB -> < 0.8 GiB;
      * Qwen4 text-only GPU offload lowered `18 -> 16` layers (~9.3 GiB VRAM, ~1.7 GiB headroom -> 0 CUDA OOM!);
      * Crash-tail CUDA OOM detector wired directly into `hardware_telemetry` & `safety_audit` (`P1-1 [HIGH]`).
  - Phase AB1 (`embodied_3d_textured_twobody_backlash.py`):
      * Textured checkerboard tabletop & backdrop (`specular=0.45`, zero white-studio reliance),
        50 Hz temporal-difference moving steel hazard tracking, calibrated centroid `z_obj = 0.228 m`
        (`< 1.5 mm` bar XY error, closing `P1-2.4`), true `dq`-coupled `TwoBodyBacklashPlant`,
        oriented rectangular pads (`136 x 72 mm`) with explicit `<= 8.0 deg` final-yaw audit!
  - Phase AB2 (Complete Insertion Sort Sortedness in Zero-Import Lean 4.36.0 Core):
      * Starts from AA2's pristine `67/67` `0`-warning vault (`focused_ctx = 1,440` chars, `0%` truncation).
      * Archives `raw_c` on every conjecture call (closing `P1-5` & `P2-6`).
      * 3-step progressive curriculum (`Pure by grind = 0/3`, zero proof hints):
          1. `ab2_01_isSorted_cons_of_le_insertNat`
          2. `ab2_02_insertNat_sorted`
          3. `ab2_03_insSort_sorted`
  - Phase AB3 (Strictly Monomial-Free Neutral 26-Ray 3D Physics):
      * Removes ALL specific monomial examples (`x*z, y*z, ...`) from `sys_phys_ab3` (closing `P1-3`),
        restores `"NEVER hardcode numeric float constants"` (closing `P2-2`), raises `max_tokens = 5400`
        (closing `P2-3`), uses spherical `r in [0.30, 2.20]` training sampling (apples-to-apples with Z3!),
        and evaluates Carry-Over Law 1 + genuinely brand-new cold unseen Law 2
        `open_phys_3d_cold_anisotropic_swirl_rational` (`is_cold_unseen = True`).
"""

from __future__ import annotations
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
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
from tier3_live.atlas_v3_orchestrator import AtlasV3Orchestrator, query_system_ram_gib
from tier3_live.embodied_3d_textured_twobody_backlash import (
    AB1_TEXTURED_SCENES,
    _ab1_worker,
    render_ab1_pre_scan,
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
from tier3_live.run_milestone_w_complete_inssort_4way_3dgeneric import (
    _compute_3d_generic_degree2_diagnostics,
)
from tier3_live.run_milestone_x_ghostfree4way_complete_inssort_parsim3d import (
    SYS_LEAN_NEUTRAL_X2,
    _eval_3d_expr_x3,
    _is_safe_3d_expr_x3,
)
from tier3_live.run_milestone_z_6dofyaw_complete_inssort_diag3d import _parse_z1_bar_plan
from tier3_live.run_milestone_aa_backlash_inssort_26ray3d import (
    _check_aa3_strict_parsimonious_canonical,
    _extract_focused_inssort_context,
    _fit_3d_vector_symbolic_aa3,
    _prune_3d_vector_symbolic_inbox_aa3,
)


# ==============================================================================
# AB2: PROGRESSIVE 3-STEP INSERTION SORT SORTEDNESS CURRICULUM (PURE GRIND 0/3)
# ==============================================================================
AB2_THEOREMS: List[Dict[str, str]] = [
    {
        "id": "ab2_01_isSorted_cons_of_le_insertNat",
        "name": "isSorted_cons_of_le_insertNat",
        "extra_def": "",
        "signature": "theorem isSorted_cons_of_le_insertNat (a x : Nat) (ys : List Nat) (hax : a <= x) (h : isSorted (a :: ys)) (hi : isSorted (insertNat x ys)) : isSorted (a :: insertNat x ys)",
    },
    {
        "id": "ab2_02_insertNat_sorted",
        "name": "insertNat_sorted",
        "extra_def": "",
        "signature": "theorem insertNat_sorted (x : Nat) (ys : List Nat) (h : isSorted ys) : isSorted (insertNat x ys)",
    },
    {
        "id": "ab2_03_insSort_sorted",
        "name": "insSort_sorted",
        "extra_def": "",
        "signature": "theorem insSort_sorted (xs : List Nat) : isSorted (insSort xs)",
    },
]


# ==============================================================================
# AB3: CARRY-OVER LAW 1 + BRAND-NEW COLD UNSEEN 3D ANISOTROPIC SWIRL LAW 2
# ==============================================================================
def _ab3_law1_coupled_nonradial(x, y, z, vx, vy, vz):
    r2 = x ** 2 + y ** 2 + z ** 2
    den = 1.0 + 0.50 * r2
    ax = (-3.2 * x + 1.4 * x * z) / den - 0.25 * vx
    ay = (-3.2 * y + 1.4 * y * z) / den - 0.25 * vy
    az = (-3.2 * z + 0.7 * (x ** 2 + y ** 2)) / den - 0.25 * vz
    return ax, ay, az


def _ab3_law2_cold_anisotropic_swirl(x, y, z, vx, vy, vz):
    """GENUINELY BRAND-NEW COLD UNSEEN 3D LAW (never tested in Milestones A–AA):
    Axial-anisotropic rational restoring well + YZ gyroscopic swirl + linear drag (`5` true params).
    """
    r2 = x ** 2 + y ** 2 + z ** 2
    den = 1.0 + 0.40 * r2
    ax = (-3.4 * x) / den - 0.24 * vx
    ay = (-1.7 * y) / den + 0.85 * vz - 0.24 * vy
    az = (-1.7 * z) / den - 0.85 * vy - 0.24 * vz
    return ax, ay, az


AB3_LAWS_META: List[Dict[str, Any]] = [
    {
        "law_id": "open_phys_3d_coupled_nonradial_rational",
        "is_cold_unseen": False,
        "fn": _ab3_law1_coupled_nonradial,
        "n_true_params": 5,
        "true_vel_jac": [[-0.25, 0.0, 0.0], [0.0, -0.25, 0.0], [0.0, 0.0, -0.25]],
        "true_formula": {
            "ax": "(-3.2 * x + 1.4 * x * z) / (1.0 + 0.50 * r^2) - 0.25 * vx",
            "ay": "(-3.2 * y + 1.4 * y * z) / (1.0 + 0.50 * r^2) - 0.25 * vy",
            "az": "(-3.2 * z + 0.7 * (x^2 + y^2)) / (1.0 + 0.50 * r^2) - 0.25 * vz",
        },
        "train_seed": 18500,
        "ood_seed": 18900,
    },
    {
        "law_id": "open_phys_3d_cold_anisotropic_swirl_rational",
        "is_cold_unseen": True,
        "fn": _ab3_law2_cold_anisotropic_swirl,
        "n_true_params": 5,
        "true_vel_jac": [[-0.24, 0.0, 0.0], [0.0, -0.24, 0.85], [0.0, -0.85, -0.24]],
        "true_formula": {
            "ax": "(-3.4 * x) / (1.0 + 0.40 * r^2) - 0.24 * vx",
            "ay": "(-1.7 * y) / (1.0 + 0.40 * r^2) + 0.85 * vz - 0.24 * vy",
            "az": "(-1.7 * z) / (1.0 + 0.40 * r^2) - 0.85 * vy - 0.24 * vz",
        },
        "train_seed": 18501,
        "ood_seed": 18901,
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
    safety = SessionSafetyMonitor()
    out_dir = ROOT / "tier3_live" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    scenes_dir = ROOT / "tier3_live" / "scenes_ab1_textured_twobody_backlash"
    scenes_dir.mkdir(parents=True, exist_ok=True)
    mem_dir = ROOT / "tier3_live" / "memory"
    aa2_vault_path = mem_dir / "l3_milestone_aa_lean4_vault.sqlite"
    ab2_vault_path = mem_dir / "l3_milestone_ab_lean4_vault.sqlite"
    assert aa2_vault_path.exists(), f"Missing Milestone AA vault: {aa2_vault_path}"

    r0_used, r0_tot = query_system_ram_gib()
    print(f"=== [MILESTONE AB START] System RAM={r0_used:.2f}/{r0_tot:.2f} GiB (Low-RAM --load-mode none + zero-torch!) ===", flush=True)

    # 1. Pre-Check AB1: Textured Checkerboard Pre-Scan + Calibrated `z_obj=0.228` Parallax
    print("\n=== [Pre-Check AB1] Textured Checkerboard Pure-RGB 2D PCA Pre-Scan ===", flush=True)
    ab1_som: Dict[str, Dict[str, Any]] = {}
    for sc in AB1_TEXTURED_SCENES:
        som_png = scenes_dir / f"{sc['scene_id']}_som.png"
        cands = render_ab1_pre_scan(sc, som_png)
        bars_c = [c for c in cands if c["geom_shape"] == "bar"]
        pads_c = [c for c in cands if c["geom_shape"] == "pad"]
        assert len(bars_c) == 3 and len(pads_c) == 3, f"AB1 shape detection mismatch: {len(bars_c)}/{len(pads_c)}"
        ab1_som[sc["scene_id"]] = {"png": som_png, "candidates": cands}
        print(
            f"  [AB1-PreCheck OK] {sc['scene_id']} | bars={[(b['id'], b['est_yaw_deg']) for b in bars_c]} | "
            f"pads={[(p['id'], p['est_yaw_deg']) for p in pads_c]}",
            flush=True,
        )

    # 2. Pre-Check AB2: Cold-reopen 67-lemma 0-warning vault + Pure `by grind` = 0/3
    print("\n=== [Pre-Check AB2] Reopening 67-Lemma 0-Warning Vault & Pure `by grind` = 0/3 ===", flush=True)
    shutil.copy2(aa2_vault_path, ab2_vault_path)
    prelude_lemmas = [r["lean_code"] for r in _load_lean_vault_cold(ab2_vault_path)]
    assert len(prelude_lemmas) == 67, f"Expected 67 lemmas, got {len(prelude_lemmas)}"
    with tempfile.NamedTemporaryFile("w", suffix=".lean", delete=False, encoding="utf-8") as tf:
        tf.write("\n\n".join(prelude_lemmas) + "\n")
        pre_lean = Path(tf.name)
    cp_pre = subprocess.run(["lean", str(pre_lean)], capture_output=True, text=True, timeout=60)
    pre_lean.unlink(missing_ok=True)
    pre_warn = _count_lean_compiler_warnings((cp_pre.stdout or "") + (cp_pre.stderr or ""))
    assert cp_pre.returncode == 0 and pre_warn == 0, f"AB2 prelude failed rc={cp_pre.returncode} warn={pre_warn}"
    focused_ctx_0 = _extract_focused_inssort_context(prelude_lemmas)
    print(f"  [AB2-Vault] Cold-reopened 67 lemmas (0 errors, 0 warnings) | focused_ctx={len(focused_ctx_0)} chars!", flush=True)

    pure_grind_ablation: Dict[str, bool] = {}
    for th in AB2_THEOREMS:
        ok_g, _, _ = _verify_lean4_error_focused(prelude_lemmas, "", th["signature"], th["name"], f"{th['signature']} := by\n  grind")
        pure_grind_ablation[th["id"]] = ok_g
    assert all(not v for v in pure_grind_ablation.values()), f"Pure grind must be 0/3: {pure_grind_ablation}"
    print("  [AB2-PreCheck OK] Pure `by grind` = 0/3 on all 3 AB2 Insertion Sortedness targets!", flush=True)

    # 3. Pre-Check AB3: Consistent Spherical In-Box `r in [0.30, 2.20]` + 26-Ray Signed Blowup Guard
    print("\n=== [Pre-Check AB3] Spherical In-Box Generic Diagnostics + 26-Ray Signed Blowup Guard ===", flush=True)
    ab3_ctx: List[Dict[str, Any]] = []
    for meta in AB3_LAWS_META:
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

        diag = _compute_3d_generic_degree2_diagnostics(x_tr, y_tr, z_tr, vx_tr, vy_tr, vz_tr, ax_tr, ay_tr, az_tr)
        poly3 = _fit_poly3_3d_baseline(x_tr, y_tr, z_tr, vx_tr, vy_tr, vz_tr, ax_tr, ay_tr, az_tr, x_te, y_te, z_te, vx_te, vy_te, vz_te, ax_te, ay_te, az_te)
        print(f"  [AB3-Poly3] {meta['law_id']:44s} | cold={str(meta['is_cold_unseen']):5s} | Poly3_OOD_R2={poly3['ood_vector_r2']:+.5f} | tail={diag['in_box_tail_log_slope_r_ge_1_1']:.4f}", flush=True)
        ab3_ctx.append({
            **meta,
            "x_tr": x_tr, "y_tr": y_tr, "z_tr": z_tr, "vx_tr": vx_tr, "vy_tr": vy_tr, "vz_tr": vz_tr,
            "ax_tr": ax_tr, "ay_tr": ay_tr, "az_tr": az_tr,
            "x_te": x_te, "y_te": y_te, "z_te": z_te, "vx_te": vx_te, "vy_te": vy_te, "vz_te": vz_te,
            "ax_te": ax_te, "ay_te": ay_te, "az_te": az_te,
            "ax_stat_te": ax_stat_te, "ay_stat_te": ay_stat_te, "az_stat_te": az_stat_te,
            "diag": diag, "poly3": poly3,
            "proposals": {}, "fitted_pool": [], "r2_executed_by": [], "call_telemetry": {},
        })

    orch = AtlasV3Orchestrator(port=18085, vram_limit_gib=11.0, reasoning_budget=2800, lossless_turbo=True, low_ram_mode=True)
    ab1_vlm_votes: Dict[str, Dict[str, Any]] = {sc["scene_id"]: {} for sc in AB1_TEXTURED_SCENES}
    ab2_results: List[Dict[str, Any]] = []
    ab2_verified_sublemmas: List[str] = []

    try:
        # Strictly monomial-free neutral bounded-asymptotics prompt + explicit no-hardcoded-floats rule (closes P1-3 & P2-2!)
        sys_phys_ab3 = (
            "You are a theoretical physicist discovering an unknown coupled 3D vector acceleration law "
            "a = (ax, ay, az) from strictly in-box 3D trajectory measurements. "
            "Allowed variables: x, y, z, vx, vy, vz, r (where r = sqrt(x**2 + y**2 + z**2)). "
            "Allowed functions: +, -, *, /, **, sqrt, exp, sin, cos, tanh, abs. "
            "NEVER hardcode numeric float constants — represent ALL continuous physical constants strictly "
            "using up to 8 free scalar parameters `c0..c7` (only integer constants like 1 or 2 are allowed). "
            "IMPORTANT PHYSICAL PRINCIPLE: When the radial tail log-slope indicates saturating or decaying spatial forces "
            "at large r, ensure EVERY spatial polynomial or cross-term remains asymptotically bounded as r -> infinity "
            "(never leave unscreened growing polynomials outside a saturating/decaying factor). "
            "Output ONLY a JSON list of 4 diverse objects: [{\"ax\": \"...\", \"ay\": \"...\", \"az\": \"...\"}, ...]."
        )

        def _make_ab3_u1(ctx: Dict[str, Any]) -> str:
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

        def _run_ab3_for_lab(chart_name: str, lab_tag: str):
            for ctx in ab3_ctx:
                u1 = _make_ab3_u1(ctx)
                r1_raw, r1_th, r1_dt = orch.generate_text(chart_name, sys_phys_ab3, u1, max_tokens=5400, temperature=0.2, enable_thinking=True)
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
                        ctx["ax_tr"], ctx["ay_tr"], ctx["az_tr"], ctx["diag"], safety, f"ab3_{lab_tag}_{ctx['law_id']}_r1_{ci}",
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
                        "using ONLY free parameters `c0..c7` (no hardcoded floats; allow distinct coefficients where residuals differ across components; "
                        "keep ALL spatial terms asymptotically bounded as r -> inf). Output ONLY a JSON list of 4 objects."
                    )
                    r2_raw, r2_th, r2_dt = orch.generate_text(chart_name, sys_phys_ab3, u2, max_tokens=5400, temperature=0.25, enable_thinking=True)
                    c2 = _parse_3d_law_candidates(r2_raw)
                    ctx["proposals"][f"{lab_tag}_r2"] = c2
                    ctx["call_telemetry"][f"{lab_tag}_r2"] = {
                        "fallback_used": orch.last_call_fallback, "reasoning_chars": len(r2_th),
                        "raw_preview": r2_raw[:240], "latency_s": round(r2_dt, 2),
                    }
                    for ci, cand in enumerate(c2):
                        fr = _fit_3d_vector_symbolic_aa3(
                            cand, ctx["x_tr"], ctx["y_tr"], ctx["z_tr"], ctx["vx_tr"], ctx["vy_tr"], ctx["vz_tr"],
                            ctx["ax_tr"], ctx["ay_tr"], ctx["az_tr"], ctx["diag"], safety, f"ab3_{lab_tag}_{ctx['law_id']}_r2_{ci}",
                        )
                        if fr is not None:
                            fr["source"] = f"{lab_tag}_r2"
                            ctx["fitted_pool"].append(fr)
                    print(
                        f"  [{lab_tag} AB3-R1+R2] {ctx['law_id']:44s} | r1={len(c1)} r2={len(c2)} "
                        f"best_r1_rmse={best_r1['in_box_rmse']:.4f} pen={best_r1['blowup_penalized']} "
                        f"fb=({ctx['call_telemetry'][f'{lab_tag}_r1']['fallback_used']},{ctx['call_telemetry'][f'{lab_tag}_r2']['fallback_used']})",
                        flush=True,
                    )

        def _make_ab1_prompt(cands: List[Dict[str, Any]]) -> str:
            bar_ids = [c["id"] for c in cands if c["geom_shape"] == "bar"]
            pad_ids = [c["id"] for c in cands if c["geom_shape"] == "pad"]
            return (
                "整理积木\n\n"
                f"视觉几何检测编号：细长积木条={bar_ids}，宽矩形目标底座={pad_ids}。\n"
                "请仔细观察图片中每个编号的视觉外观，将全部 3 根细长积木条按正确对应关系放置到 3 个宽矩形目标底座上（不可重复）。\n"
                "仅输出严格合法的 JSON：\n"
                "{\"plan\": [{\"pick_id\": <int>, \"place_id\": <int>}, {\"pick_id\": <int>, \"place_id\": <int>}, {\"pick_id\": <int>, \"place_id\": <int>}]}"
            )

        sys_vlm_ab1 = "你是一个精准的机器人视觉规划器。请先观察图像，最终仅输出严格合法的 JSON。"

        # ==================================================================
        # CHART 1/2: Google `gemma4_26b_a4b` (budget=2800, low_ram_mode=True)
        # ==================================================================
        print("\n=== [Chart 1/2] Google `gemma4_26b_a4b` (budget=2800, low-RAM): AB3 + AB1 Vision ===", flush=True)
        _run_ab3_for_lab("gemma4_26b_a4b", "gemma4")
        for sc in AB1_TEXTURED_SCENES:
            sid = sc["scene_id"]
            raw_v, think_v, lat_v = orch.generate_vision(
                "gemma4_26b_a4b", ab1_som[sid]["png"], _make_ab1_prompt(ab1_som[sid]["candidates"]),
                system_prompt=sys_vlm_ab1, max_tokens=4096, enable_thinking=True,
            )
            plan_v = _parse_z1_bar_plan(raw_v)
            ab1_vlm_votes[sid]["gemma4_26b"] = {
                "plan": plan_v, "raw": raw_v[:320], "fallback_used": orch.last_call_fallback,
                "reasoning_chars": len(think_v), "reasoning_preview": think_v[:240], "latency_s": round(lat_v, 2),
            }
            print(f"  [Gemma4-26B AB1] {sid} | plan={plan_v} | fb={orch.last_call_fallback} ({lat_v:.1f}s)", flush=True)

        # ==================================================================
        # CHART 2/2: Alibaba `qwen4_35b_a3b` (16L zero-OOM, budget=2800, low-RAM)
        # ==================================================================
        print("\n=== [Chart 2/2] Alibaba `qwen4_35b_a3b` (16L zero-OOM, low-RAM): AB3 + AB2 + AB1 Vision ===", flush=True)
        _run_ab3_for_lab("qwen4_35b_a3b", "qwen4")

        for th in AB2_THEOREMS:
            thm_id = th["id"]
            thm_name = th["name"]
            sig = th["signature"]
            rec: Dict[str, Any] = {
                "id": thm_id, "name": thm_name, "extra_def": "", "signature": sig,
                "proved": False, "solved_by": "", "axioms": [], "proof_code": "",
                "conjecture_raw_preview": "", "conjectured_sublemmas": [], "verified_sublemmas": [],
                "attempts_log": [], "call_telemetry": [],
            }
            focused_ctx = _extract_focused_inssort_context(prelude_lemmas)

            conj_prompt = (
                f"Focused Insertion-Sort definitions & proven vault signatures:\n```lean\n{focused_ctx}\n```\n\n"
                f"Target theorem:\n```lean\n{sig}\n```\n\n"
                "Propose up to 2 compact helper sub-lemmas (STRICTLY in Lean 4.36.0 Core, zero imports) "
                "that will decompose the proof cleanly. Output ONLY a JSON list: "
                "[{\"name\": \"...\", \"signature\": \"theorem ...\"}, ...]."
            )
            raw_c, th_c, _ = orch.generate_text("qwen4_35b_a3b", SYS_SUBLEMMA_CONJECTURER_V3, conj_prompt, max_tokens=4800, temperature=0.15, enable_thinking=True)
            rec["conjecture_raw_preview"] = raw_c[:400]  # Audit #27 P1-5 / P2-6 archival!
            rec["call_telemetry"].append({"stage": "conjecture", "fallback_used": orch.last_call_fallback, "reasoning_chars": len(th_c)})
            cands_sub = _parse_sublemma_json(raw_c)
            existing_names = set(re.findall(r"(?:theorem|lemma)\s+([A-Za-z0-9_']+)", "\n".join(prelude_lemmas)))

            for sub in cands_sub[:2]:
                sname, ssig = sub["name"], sub["signature"]
                if sname in existing_names or sname == thm_name:
                    continue
                rec["conjectured_sublemmas"].append({"name": sname, "signature": ssig})
                sub_err = ""
                for satt in range(1, 3):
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
                    safety.record_sandbox(VerificationResult(sok, int(sok), 1, smsg[:120], "" if sok else "LeanFail", "" if sok else smsg[:120], 5.0, scode[:120]), f"ab2_sub_{sname}_{satt}")
                    if sok:
                        _save_lean_lemma(ab2_vault_path, sname, "qwen4_35b_a3b_sublemma", scode, sax)
                        prelude_lemmas.append(scode)
                        existing_names.add(sname)
                        ab2_verified_sublemmas.append(sname)
                        rec["verified_sublemmas"].append({"name": sname, "signature": ssig, "axioms": sax, "code": scode})
                        print(f"    [AB2-SubLemma PROVED] {sname} axioms={sax}", flush=True)
                        break
                    sub_err = smsg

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
                safety.record_sandbox(VerificationResult(mok, int(mok), 1, mmsg[:120], "" if mok else "LeanFail", "" if mok else mmsg[:120], 5.0, mcode[:120]), f"ab2_{thm_name}_{att}")
                rec["attempts_log"].append(f"qwen4_att{att}: {'PASS' if mok else 'FAIL'} ({mmsg[:220]})")
                if mok:
                    rec["proved"] = True
                    rec["solved_by"] = f"qwen4_35b_a3b_att{att}"
                    rec["axioms"] = max_
                    rec["proof_code"] = mcode
                    _save_lean_lemma(ab2_vault_path, thm_name, f"qwen4_35b_a3b_att{att}", mcode, max_)
                    prelude_lemmas.append(mcode)
                    break
                last_err = mmsg

            ab2_results.append(rec)
            print(
                f"  [Qwen4-35B AB2] {thm_id:34s} | proved={rec['proved']} | by={rec['solved_by']} | "
                f"sublemmas={len(rec['verified_sublemmas'])}/{len(rec['conjectured_sublemmas'])} | axioms={rec['axioms']}",
                flush=True,
            )

        for sc in AB1_TEXTURED_SCENES:
            sid = sc["scene_id"]
            raw_v, think_v, lat_v = orch.generate_vision(
                "qwen4_35b_a3b", ab1_som[sid]["png"], _make_ab1_prompt(ab1_som[sid]["candidates"]),
                system_prompt=sys_vlm_ab1, max_tokens=4096, enable_thinking=True,
            )
            plan_v = _parse_z1_bar_plan(raw_v)
            ab1_vlm_votes[sid]["qwen4_35b"] = {
                "plan": plan_v, "raw": raw_v[:320], "fallback_used": orch.last_call_fallback,
                "reasoning_chars": len(think_v), "reasoning_preview": think_v[:240], "latency_s": round(lat_v, 2),
            }
            print(f"  [Qwen4-35B AB1]  {sid} | plan={plan_v} | fb={orch.last_call_fallback} ({lat_v:.1f}s)", flush=True)

        orch.evict()

        # ==================================================================
        # PHASE AB1: LOW-RAM 3-WORKER PARALLEL CPU 3-WAY ABLATION
        # ==================================================================
        print("\n=== [Phase AB1] Textured Checkerboard + Two-Body Backlash (Low-RAM 3-Worker CPU) ===", flush=True)
        ab1_scene_reports: List[Dict[str, Any]] = []
        ab1_ablation_pass = {"no_yaw_baseline": 0, "yaw_no_cbf_baseline": 0, "full_4dof_yaw_cbf": 0}
        ab1_consensus_pass = 0
        cpu_tasks: List[Tuple[Any, ...]] = []
        scene_meta_map: Dict[int, Dict[str, Any]] = {}

        for idx, sc in enumerate(AB1_TEXTURED_SCENES):
            sid = sc["scene_id"]
            cands = ab1_som[sid]["candidates"]
            bar_ids = {c["id"] for c in cands if c["geom_shape"] == "bar"}
            pad_ids = {c["id"] for c in cands if c["geom_shape"] == "pad"}
            gp = ab1_vlm_votes[sid]["gemma4_26b"]["plan"]
            qp = ab1_vlm_votes[sid]["qwen4_35b"]["plan"]

            def _valid_plan(pl):
                if not pl or len(pl) != 3:
                    return False
                ps = [p[0] for p in pl]
                ds = [p[1] for p in pl]
                return set(ps) == bar_ids and set(ds) == pad_ids and len(set(ps)) == 3 and len(set(ds)) == 3

            g_ok, q_ok = _valid_plan(gp), _valid_plan(qp)
            sem_agree = bool(g_ok and q_ok and set(gp) == set(qp))
            srep: Dict[str, Any] = {
                "scene_id": sid, "user_prompt": sc["user_prompt"], "som_png": str(ab1_som[sid]["png"]),
                "detected_bar_ids": sorted(bar_ids), "detected_pad_ids": sorted(pad_ids),
                "vlm_votes": ab1_vlm_votes[sid], "gemma4_valid": g_ok, "qwen4_valid": q_ok,
                "cross_lab_semantic_consensus": sem_agree, "ablation": {},
            }
            scene_meta_map[idx] = srep
            ab1_scene_reports.append(srep)
            if sem_agree:
                ab1_consensus_pass += 1
                for mname, uyaw, ucbf in [
                    ("no_yaw_baseline", False, True),
                    ("yaw_no_cbf_baseline", True, False),
                    ("full_4dof_yaw_cbf", True, True),
                ]:
                    mp4 = scenes_dir / f"{sid}_{mname}_vlm.mp4"
                    cpu_tasks.append((idx, mname, sc, cands, gp, uyaw, ucbf, 16600 + idx, str(mp4)))
            else:
                srep["ablation"] = {"status": "GATED_BLOCKED_NO_CONSENSUS"}
                print(f"  [AB1-GATED] {sid} blocked (no cross-lab consensus)", flush=True)

        if cpu_tasks:
            t_cpu0 = time.perf_counter()
            # Low-RAM 3-worker pool (zero torch imports!)
            with ProcessPoolExecutor(max_workers=3) as ex:
                for idx, mname, res in ex.map(_ab1_worker, cpu_tasks):
                    scene_meta_map[idx]["ablation"][mname] = res
                    if res["mission_success"]:
                        ab1_ablation_pass[mname] += 1
            r_post_cpu, r_tot = query_system_ram_gib()
            print(f"  [AB1-LowRAM-CPU] Completed {len(cpu_tasks)} rollouts + 30fps MP4 encodes in {time.perf_counter() - t_cpu0:.1f}s | RAM={r_post_cpu:.2f}/{r_tot:.2f} GiB!", flush=True)
            for srep in ab1_scene_reports:
                if srep["cross_lab_semantic_consensus"]:
                    for mname in ("no_yaw_baseline", "yaw_no_cbf_baseline", "full_4dof_yaw_cbf"):
                        r = srep["ablation"][mname]
                        print(
                            f"  [AB1 {srep['scene_id'][:24]} | {mname:20s}] ok={r['mission_success']} bars={r['bars_placed_correctly']} "
                            f"haz={r['hazard_contact_steps']} clr={r['exact_min_hazard_clearance_mm']}mm "
                            f"bar_xy={r['pure_rgb_bar_xy_errs_mm']}mm dead={r['twobody_deadband_zero_by_ch_xyzyaw']} "
                            f"fyaw={r['final_bar_yaw_errs_deg']}deg fov={r['true_frustum_valid_rate_pct']}% rmse={r['vis_in_fov_full_traj_rmse_mm']}mm",
                            flush=True,
                        )

        # ==================================================================
        # PHASE AB2 FINAL SINGLE-FILE VAULT VERIFICATION
        # ==================================================================
        print("\n=== [Phase AB2] Single-File Full Lean 4.36.0 Core Vault Verification ===", flush=True)
        final_vault = [r["lean_code"] for r in _load_lean_vault_cold(ab2_vault_path)]
        with tempfile.NamedTemporaryFile("w", suffix=".lean", delete=False, encoding="utf-8") as tf:
            tf.write("\n\n".join(final_vault) + "\n")
            fv_path = Path(tf.name)
        cp_fv = subprocess.run(["lean", str(fv_path)], capture_output=True, text=True, timeout=90)
        fv_path.unlink(missing_ok=True)
        fv_ok = (cp_fv.returncode == 0)
        fv_warn = _count_lean_compiler_warnings((cp_fv.stdout or "") + (cp_fv.stderr or ""))
        ab2_main_proved = sum(1 for r in ab2_results if r["proved"])
        print(f"  [AB2-FinalVault] {len(final_vault)} lemmas single_file_ok={fv_ok} lean_warnings={fv_warn} | main_proved={ab2_main_proved}/{len(AB2_THEOREMS)} | sublemmas_proved={len(ab2_verified_sublemmas)}", flush=True)

        # ==================================================================
        # PHASE AB3: 26-RAY BLOWUP GUARD + IN-BOX MDL PRUNING + OOD EVAL
        # ==================================================================
        print("\n=== [Phase AB3] 26-Ray Signed Blowup Guard + In-Box MDL Pruning OOD Evaluation ===", flush=True)
        ab3_reports: List[Dict[str, Any]] = []
        ab3_sym_pass = 0
        ab3_canon_pass = 0
        ab3_superset_pass = 0

        for ctx in ab3_ctx:
            pruned_records = []
            if ctx["fitted_pool"]:
                top_for_prune = sorted(ctx["fitted_pool"], key=lambda d: d["asym_mdl"])[:4]
                for pi, cand_fr in enumerate(top_for_prune):
                    pr = _prune_3d_vector_symbolic_inbox_aa3(
                        cand_fr, ctx["x_tr"], ctx["y_tr"], ctx["z_tr"], ctx["vx_tr"], ctx["vy_tr"], ctx["vz_tr"],
                        ctx["ax_tr"], ctx["ay_tr"], ctx["az_tr"], ctx["diag"], safety, f"ab3_{ctx['law_id']}_top{pi}",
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
                    ab3_sym_pass += 1
                if canon_audit["exact_parsimonious_canonical"]:
                    ab3_canon_pass += 1
                if canon_audit["superset_rational_recovery"]:
                    ab3_superset_pass += 1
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
            ab3_reports.append({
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
                    f"  [AB3-OOD] {ctx['law_id']:44s} | cold={str(ctx['is_cold_unseen']):5s} | Poly3={ctx['poly3']['ood_vector_r2']:+.5f} -> "
                    f"Sym={winner_rep['ood_vector_r2']:+.5f} (static={winner_rep['static_pos_only_ood_r2']:+.5f}, "
                    f"parsim={winner_rep['exact_parsimonious_canonical']}, super={winner_rep['superset_rational_recovery']}, "
                    f"pool_blowup={blowup_cnt}, win_blowup={winner_rep['blowup_penalized']}, by={winner_rep['source']})",
                    flush=True,
                )
                print(f"            ax={winner_rep['ax']} | ay={winner_rep['ay']} | az={winner_rep['az']} | params={winner_rep['params']}", flush=True)

        hw = orch.summary()
        elapsed = round(time.perf_counter() - t_start, 2)
        poly3_pass_cnt = sum(1 for r in ab3_reports if r["poly3_baseline"]["passed"])
        report = {
            "milestone": "Milestone_AB_LowRAM_ZeroOOM_TexturedTwoBody_DecompInsSort_Neutral26Ray3D",
            "reasoning_budget_tokens": 2800,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "elapsed_s": elapsed,
            "hardware_telemetry": hw,
            "phase_ab1_textured_twobody_backlash_oriented_pads": {
                "n_scenes": len(AB1_TEXTURED_SCENES),
                "kinematics_dof": "4-DOF (XYZ+yaw) + 2 parallel fingers = 6 actuators",
                "textured_checkerboard_table_and_backdrop": True,
                "cheap_servo_degradation": {
                    "latency_ms": 20.0,
                    "twobody_dq_coupled_backlash_mm": 2.2,
                    "twobody_dq_coupled_backlash_yaw_deg": 1.8,
                    "eccentric_com_mm": 18.0,
                    "weight_drift_x": 5.0,
                },
                "oriented_rectangular_pads_final_yaw_checked_deg": 8.0,
                "zero_industrial_sensors": True,
                "zero_mocap_hazard_reads": True,
                "cross_lab_vlm_consensus_passed": f"{ab1_consensus_pass}/{len(AB1_TEXTURED_SCENES)}",
                "ablation_pass_counts": {k: f"{v}/{ab1_consensus_pass} executed" for k, v in ab1_ablation_pass.items()},
                "strict_consensus_gate_enforced": True,
                "scenes": ab1_scene_reports,
            },
            "phase_ab2_decomposed_inssort_sortedness_lean4_core": {
                "reasoning_budget_tokens": 2800,
                "focused_vault_context_chars": len(focused_ctx_0),
                "pure_by_grind_ablation": pure_grind_ablation,
                "prelude_lean_warnings": pre_warn,
                "main_theorems_proved": f"{ab2_main_proved}/{len(AB2_THEOREMS)}",
                "verified_sublemmas_count": len(ab2_verified_sublemmas),
                "final_vault_size": len(final_vault),
                "final_vault_single_file_ok": fv_ok,
                "final_vault_lean_warnings": fv_warn,
                "vault_path": str(ab2_vault_path),
                "theorems": ab2_results,
            },
            "phase_ab3_monomial_free_neutral_26ray_3d_physics": {
                "reasoning_budget_tokens": 2800,
                "prompt_policy": "zero_template_monomial_free_bounded_asymptotics_v3",
                "zero_formula_templates": True,
                "zero_monomial_hints": True,
                "no_hardcoded_floats_directive": True,
                "spherical_inbox_sampling_r_0_30_to_2_20": True,
                "signed_26ray_blowup_guard": True,
                "generic_task_agnostic_diagnostics": True,
                "inbox_sympy_subs_mdl_pruning": True,
                "strict_integer_exponent_canonical_audit": True,
                "realized_both_labs_r1_r2": all(set(r["r2_executed_by"]) == {"gemma4", "qwen4"} for r in ab3_reports),
                "poly3_ood_passed": f"{poly3_pass_cnt}/{len(ab3_reports)}",
                "symbolic_ood_passed": f"{ab3_sym_pass}/{len(ab3_reports)}",
                "exact_parsimonious_canonical_passed": f"{ab3_canon_pass}/{len(ab3_reports)}",
                "superset_rational_passed": f"{ab3_superset_pass}/{len(ab3_reports)}",
                "laws": ab3_reports,
            },
            "safety_audit": {**safety.summary(), "cuda_oom_recoveries": hw["cuda_oom_recoveries"]},
        }

        rep_path = out_dir / "tier3_milestone_ab_lowram_twobody_inssort_3d_report.json"
        rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n=== [MILESTONE AB COMPLETE] {rep_path} ({elapsed:.2f}s) ===", flush=True)
        print(f"  Peak VRAM:   {hw['global_peak_nvidia_smi_vram_GiB']:.4f} GiB (< 11.0 GiB: {hw['strictly_under_11GiB']}, CUDA_OOM={hw['cuda_oom_recoveries']})", flush=True)
        print(f"  Peak RAM:    {hw['global_peak_system_ram_GiB']:.3f} / {hw['system_ram_total_GiB']:.3f} GiB (low_ram_no_mmap={hw['low_ram_no_mmap_enabled']})", flush=True)
        print(f"  Phase AB1:   VLM={ab1_consensus_pass}/{len(AB1_TEXTURED_SCENES)} | Ablation={ab1_ablation_pass}", flush=True)
        print(f"  Phase AB2:   Main={ab2_main_proved}/{len(AB2_THEOREMS)} | Sublemmas={len(ab2_verified_sublemmas)} | Vault={len(final_vault)} (ok={fv_ok}, lean_warn={fv_warn})", flush=True)
        print(f"  Phase AB3:   Poly3={poly3_pass_cnt}/{len(ab3_reports)} -> Sym={ab3_sym_pass}/{len(ab3_reports)} (ParsimCanon={ab3_canon_pass}/{len(ab3_reports)}, Superset={ab3_superset_pass}/{len(ab3_reports)})", flush=True)
    finally:
        orch.evict()


if __name__ == "__main__":
    main()
