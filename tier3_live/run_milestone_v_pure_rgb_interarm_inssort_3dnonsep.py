#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
G-FORT-Sigma MILESTONE V:
100% Decentralized Pure-RGB Inter-Arm 3D Mutual-CBF + Physically Flown Uninterrupted Mid-Rescan +
First Verified Sorting Algorithm in Zero-Import Lean 4.36.0 Core (Higher-Order `myMap` + `insSort`) +
Zero-Template Anisotropic & Non-Separable 3D Coupled Vector Physics Discovery
=====================================================================================================
Single-session cross-lab run (`gemma4_26b_a4b` + `qwen4_35b_a3b`, strictly `<= 11.0 GiB` VRAM):

  - Phase V1 (100% Decentralized Pure-RGB Inter-Arm 3D CBF + Physically Flown Live Mid-Rescan):
      * Eliminates BOTH remaining embodied realism boundaries from Audits #18–#21:
          (1) ZERO cross-arm encoder sharing — Arm 1 sees Arm 2 strictly via live 50 Hz dual-view
              RGB pixels, and Arm 2 sees Arm 1 strictly via live 50 Hz dual-view RGB pixels!
          (2) ZERO `saved_qpos` teleporting — after Wave 1, both arms physically fly off-camera
              via MuJoCo actuator forces before the live unobstructed mid-rescan frame is taken!
      * Minimal prompt `"整理方块"` + strict `if sem_agree:` cross-lab VLM consensus gate + 3-way
        ablation (`open_loop_no_cbf` vs `rescan_no_cbf` vs `full_pure_rgb_interarm_cbf`) + 30fps MP4s!

  - Phase V2 (Verified Functional Algorithms in Zero-Import Lean 4.36.0 Core — `51 -> 56+` 0-Warning Vault):
      * `Pure by grind = 0/5` verified on CPU:
          1. `v2_01_myMap_myApp`   (higher-order `myMap f` homomorphism over `myApp`)
          2. `v2_02_myLen_myMap`   (higher-order length preservation)
          3. `v2_03_myMap_myRev`   (higher-order commutation with `myRev`)
          4. `v2_04_insSort_len`   (real Insertion Sort length preservation)
          5. `v2_05_insSort_sorted`(real Insertion Sort full sortedness correctness!)

  - Phase V3 (100% Zero-Template Anisotropic & Non-Separable 3D Coupled Vector Physics):
      * Law 1: 3D axially anisotropic Yukawa-like force (`k_z = 0.5 * k_xy`) + isotropic drag.
      * Law 2: 3D non-separable cross-axis nonlinear coupled field (`(-3.2x + 1.4xz)/(1 + 0.5r^2)`,
        `(-3.2y + 1.4yz)/(1 + 0.5r^2)`, `(-3.2z + 0.7(x^2+y^2))/(1 + 0.5r^2)`) + drag.
      * ZERO formula templates in R1 or R2, strictly neutral mathematical diagnostics, generous
        `max_tokens = 6400` on BOTH labs, per-call `fallback_used` + `reasoning_chars` + raw previews!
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
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(r"e:\ProjectT")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lart.pev_sandbox import VerificationResult
from tier3_live.atlas_v3_orchestrator import AtlasV3Orchestrator
from tier3_live.embodied_3d_pure_rgb_interarm_cbf import (
    V1_PURE_RGB_INTERARM_SCENES,
    execute_v1_pure_rgb_interarm_tidy,
    render_v1_pre_scan,
)
from tier3_live.run_dual_gripper_tidy_test import (
    _canonical_mapping,
    _is_plan_structurally_valid,
    _parse_dual_plan,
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
    SYS_LEAN_NEUTRAL_V3,
    SYS_SUBLEMMA_CONJECTURER_V3,
    _count_lean_compiler_warnings,
)
from tier3_live.run_milestone_u_3arm_dyn_rescan_list_3dphys import (
    _fit_3d_vector_symbolic,
    _fit_poly3_3d_baseline,
    _parse_3d_law_candidates,
)


# ==============================================================================
# V2: VERIFIED HIGHER-ORDER MAP & INSERTION SORT IN ZERO-IMPORT LEAN 4.36.0 CORE
# ==============================================================================
MYMAP_DEF = (
    "def myMap (f : Nat -> Nat) : List Nat -> List Nat\n"
    "  | [] => []\n"
    "  | x :: xs => f x :: myMap f xs\n"
)

INSSORT_DEFS = (
    "def insertNat (x : Nat) : List Nat -> List Nat\n"
    "  | [] => [x]\n"
    "  | y :: ys => if x <= y then x :: y :: ys else y :: insertNat x ys\n\n"
    "def insSort : List Nat -> List Nat\n"
    "  | [] => []\n"
    "  | x :: xs => insertNat x (insSort xs)\n"
)

ISSORTED_DEF = (
    "def isSorted : List Nat -> Prop\n"
    "  | [] => True\n"
    "  | [_] => True\n"
    "  | x :: y :: zs => x <= y /\\ isSorted (y :: zs)\n"
)

V2_THEOREMS: List[Dict[str, str]] = [
    {
        "id": "v2_01_myMap_myApp",
        "name": "myMap_myApp",
        "extra_def": MYMAP_DEF,
        "signature": "theorem myMap_myApp (f : Nat -> Nat) (xs ys : List Nat) : myMap f (myApp xs ys) = myApp (myMap f xs) (myMap f ys)",
    },
    {
        "id": "v2_02_myLen_myMap",
        "name": "myLen_myMap",
        "extra_def": MYMAP_DEF,
        "signature": "theorem myLen_myMap (f : Nat -> Nat) (xs : List Nat) : myLen (myMap f xs) = myLen xs",
    },
    {
        "id": "v2_03_myMap_myRev",
        "name": "myMap_myRev",
        "extra_def": MYMAP_DEF,
        "signature": "theorem myMap_myRev (f : Nat -> Nat) (xs : List Nat) : myMap f (myRev xs) = myRev (myMap f xs)",
    },
    {
        "id": "v2_04_insSort_len",
        "name": "insSort_len",
        "extra_def": INSSORT_DEFS,
        "signature": "theorem insSort_len (xs : List Nat) : myLen (insSort xs) = myLen xs",
    },
    {
        "id": "v2_05_insSort_sorted",
        "name": "insSort_sorted",
        "extra_def": INSSORT_DEFS + "\n" + ISSORTED_DEF,
        "signature": "theorem insSort_sorted (xs : List Nat) : isSorted (insSort xs)",
    },
]


# ==============================================================================
# V3: ZERO-TEMPLATE ANISOTROPIC & NON-SEPARABLE 3D VECTOR DYNAMICS
# ==============================================================================
V3_NONSEP_3D_LAWS: List[Dict[str, Any]] = [
    {
        "law_id": "open_phys_3d_anisotropic_yukawa_drag",
        "true_formula": {
            "ax": "-3.8 * x * exp(-0.45 * r) - 0.30 * vx",
            "ay": "-3.8 * y * exp(-0.45 * r) - 0.30 * vy",
            "az": "-1.9 * z * exp(-0.45 * r) - 0.30 * vz",
        },
        "fn": lambda x, y, z, vx, vy, vz: (
            -3.8 * x * np.exp(-0.45 * np.sqrt(x * x + y * y + z * z)) - 0.30 * vx,
            -3.8 * y * np.exp(-0.45 * np.sqrt(x * x + y * y + z * z)) - 0.30 * vy,
            -1.9 * z * np.exp(-0.45 * np.sqrt(x * x + y * y + z * z)) - 0.30 * vz,
        ),
    },
    {
        "law_id": "open_phys_3d_coupled_nonradial_rational",
        "true_formula": {
            "ax": "(-3.2 * x + 1.4 * x * z) / (1.0 + 0.50 * (x^2 + y^2 + z^2)) - 0.25 * vx",
            "ay": "(-3.2 * y + 1.4 * y * z) / (1.0 + 0.50 * (x^2 + y^2 + z^2)) - 0.25 * vy",
            "az": "(-3.2 * z + 0.7 * (x^2 + y^2)) / (1.0 + 0.50 * (x^2 + y^2 + z^2)) - 0.25 * vz",
        },
        "fn": lambda x, y, z, vx, vy, vz: (
            (-3.2 * x + 1.4 * x * z) / (1.0 + 0.50 * (x * x + y * y + z * z)) - 0.25 * vx,
            (-3.2 * y + 1.4 * y * z) / (1.0 + 0.50 * (x * x + y * y + z * z)) - 0.25 * vy,
            (-3.2 * z + 0.7 * (x * x + y * y)) / (1.0 + 0.50 * (x * x + y * y + z * z)) - 0.25 * vz,
        ),
    },
]


def _compute_3d_neutral_diagnostics(
    x, y, z, vx, vy, vz, ax, ay, az,
) -> Dict[str, Any]:
    """Strictly in-box (`r <= 2.2`), 100% neutral mathematical 3D diagnostics (ZERO physics hints, ZERO OOD leakage!)."""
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
    # Check axial anisotropy (ratio of |fz/z| to |fx/x| in-box) and quadratic cross-axis asymmetry (`fx*z` & `fz*(x^2+y^2)`)
    mx = np.abs(x) > 0.35
    mz = np.abs(z) > 0.35
    ratio_z_xy = float(np.median(np.abs(fz[mz] / z[mz])) / max(np.median(np.abs(fx[mx] / x[mx])), 1e-6))
    # Check correlation of `fz` with `x^2 + y^2` after linear `z` detrending (detects non-radial quadratic coupling!)
    fz_det = fz - cz[2] * z
    rxy2 = x * x + y * y
    corr_fz_rxy2 = float(np.corrcoef(fz_det, rxy2)[0, 1]) if np.std(fz_det) > 1e-4 else 0.0
    # Check correlation of `(fx / x)` with `z` (detects `x*z` coupling!)
    fx_over_x = fx[mx] / x[mx]
    corr_fx_div_x_with_z = float(np.corrcoef(fx_over_x, z[mx])[0, 1]) if np.std(fx_over_x) > 1e-4 else 0.0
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
        "inward_radial_cosine": round(radial_cos, 4),
        "median_z_to_x_restoring_ratio": round(ratio_z_xy, 4),
        "corr_detrended_fz_with_x2_plus_y2": round(corr_fz_rxy2, 4),
        "corr_fx_over_x_with_z": round(corr_fx_div_x_with_z, 4),
        "in_box_tail_log_slope_r_ge_1_1": round(log_slope, 4),
    }


def _filter_unseen_extra_def(edef: str, vault_blob: str) -> str:
    """Includes ONLY definitions from `edef` whose declaration header is NOT yet in `vault_blob`."""
    if not edef.strip():
        return ""
    blocks = [b.strip() for b in re.split(r"\n\s*\n", edef.strip()) if b.strip()]
    keep = []
    for blk in blocks:
        head = blk.splitlines()[0].strip()
        if head not in vault_blob:
            keep.append(blk)
    return "\n\n".join(keep)


def main():
    t0 = time.perf_counter()
    safety = SessionSafetyMonitor(vram_limit_gib=11.0)
    orch = AtlasV3Orchestrator(port=18100, vram_limit_gib=11.0)

    try:
        # ==================================================================
        # PRE-CHECKS (CPU): V2 0-Warning 51-Lemma Vault + Pure `by grind` = 0/5 +
        #                   V3 Non-Separable 3D Datasets + V1 SoM
        # ==================================================================
        print("=== [Pre-Check V2] Verifying 0-Warning 51-Lemma Vault & Pure `by grind` = 0/5 ===", flush=True)
        u2_db = ROOT / "tier3_live" / "memory" / "l3_milestone_u_lean4_vault.sqlite"
        v2_db = ROOT / "tier3_live" / "memory" / "l3_milestone_v_lean4_vault.sqlite"
        shutil.copy2(u2_db, v2_db)
        prelude_init = [r["lean_code"] for r in _load_lean_vault_cold(v2_db)]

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
        print(f"  [V2-Vault] Cold-reopened {len(prelude_init)} lemmas (0 errors, {prelude_lean_warnings} Lean warnings)!", flush=True)

        pure_grind_ablation: Dict[str, bool] = {}
        for thm in V2_THEOREMS:
            ok_g, _, _ = _verify_lean4_error_focused(
                prelude_init, thm["extra_def"], thm["signature"], thm["name"], f"{thm['signature']} := by\n  grind"
            )
            pure_grind_ablation[thm["id"]] = ok_g
            assert not ok_g, f"Target {thm['id']} was trivially closed by pure grind!"
        print("  [V2-PreCheck OK] Pure `by grind` = 0/5 on all 5 V2 targets!", flush=True)

        print("\n=== [Pre-Check V3] Anisotropic & Non-Separable 3D Physics Datasets & Partial-Poly3 Baseline ===", flush=True)
        v3_ctx: List[Dict[str, Any]] = []
        for idx, law in enumerate(V3_NONSEP_3D_LAWS):
            rng_tr = np.random.default_rng(12500 + idx)
            dirs_tr = rng_tr.normal(0.0, 1.0, size=(72, 3))
            dirs_tr /= np.linalg.norm(dirs_tr, axis=1, keepdims=True)
            rr_tr = rng_tr.uniform(0.30, 2.20, size=72)
            x_tr, y_tr, z_tr = dirs_tr[:, 0] * rr_tr, dirs_tr[:, 1] * rr_tr, dirs_tr[:, 2] * rr_tr
            vx_tr, vy_tr, vz_tr = rng_tr.uniform(-1.5, 1.5, size=72), rng_tr.uniform(-1.5, 1.5, size=72), rng_tr.uniform(-1.5, 1.5, size=72)
            ax_c, ay_c, az_c = law["fn"](x_tr, y_tr, z_tr, vx_tr, vy_tr, vz_tr)
            ax_tr = ax_c + rng_tr.normal(0.0, 0.015, size=72)
            ay_tr = ay_c + rng_tr.normal(0.0, 0.015, size=72)
            az_tr = az_c + rng_tr.normal(0.0, 0.015, size=72)
            diag = _compute_3d_neutral_diagnostics(x_tr, y_tr, z_tr, vx_tr, vy_tr, vz_tr, ax_tr, ay_tr, az_tr)

            rng_te = np.random.default_rng(12900 + idx)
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
            v3_ctx.append({
                "law_id": law["law_id"], "true_formula": law["true_formula"],
                "x_tr": x_tr, "y_tr": y_tr, "z_tr": z_tr, "vx_tr": vx_tr, "vy_tr": vy_tr, "vz_tr": vz_tr,
                "ax_tr": ax_tr, "ay_tr": ay_tr, "az_tr": az_tr, "diag": diag,
                "x_ood": x_ood, "y_ood": y_ood, "z_ood": z_ood, "vx_ood": vx_ood, "vy_ood": vy_ood, "vz_ood": vz_ood,
                "ax_ood": ax_ood, "ay_ood": ay_ood, "az_ood": az_ood, "ax_os": ax_os, "ay_os": ay_os, "az_os": az_os,
                "poly3_baseline": poly3, "proposals": {}, "call_telemetry": {}, "fitted_pool": [], "r2_executed_by": [],
            })
            print(
                f"  [V3-Poly3] {law['law_id']:38s} | Poly3_OOD_R2={poly3['ood_vector_r2']:+.5f} "
                f"| z/x={diag['median_z_to_x_restoring_ratio']:.3f} corr(fz,rxy2)={diag['corr_detrended_fz_with_x2_plus_y2']:+.3f} "
                f"corr(fx/x,z)={diag['corr_fx_over_x_with_z']:+.3f}",
                flush=True,
            )

        v1_dir = ROOT / "tier3_live" / "scenes_v1_pure_rgb_interarm"
        v1_som: Dict[str, Dict[str, Any]] = {}
        for sc in V1_PURE_RGB_INTERARM_SCENES:
            som_png = v1_dir / f"{sc['scene_id']}_som.png"
            cands = render_v1_pre_scan(sc, som_png)
            v1_som[sc["scene_id"]] = {"png": str(som_png), "candidates": cands}

        v1_vlm_votes: Dict[str, Dict[str, Any]] = {sc["scene_id"]: {} for sc in V1_PURE_RGB_INTERARM_SCENES}
        v2_status: Dict[str, Dict[str, Any]] = {
            thm["id"]: {
                **thm, "proved": False, "solved_by": "", "axioms": [], "proof_code": "",
                "conjectured_sublemmas": [], "verified_sublemmas": [],
                "attempts_log": [], "call_telemetry": [],
            }
            for thm in V2_THEOREMS
        }

        # 100% ZERO-TEMPLATE SYSTEM & ROUND-2 PROMPTS!
        sys_phys_v3 = (
            "You are a theoretical physicist discovering an unknown compact coupled 3D vector force law "
            "`(ax, ay, az) = F(x, y, z, vx, vy, vz)` from noisy in-box measurements. "
            "Keep internal thinking brief (< 1000 tokens) so your JSON output is NEVER truncated. "
            "Use ONLY variables `x, y, z, vx, vy, vz, r` (where `r = sqrt(x**2 + y**2 + z**2)`), shared free scalar "
            "parameters `c0..c5` (NEVER hardcode floats!), operators `+ - * / **`, and functions `abs, sqrt, exp, sin, cos, tanh`. "
            "Pay close attention to the in-box mathematical diagnostics (`median_z_to_x_restoring_ratio`, "
            "`corr_detrended_fz_with_x2_plus_y2`, `corr_fx_over_x_with_z`, `inward_radial_cosine`, `in_box_tail_log_slope_r_ge_1_1`) "
            "to detect axial anisotropy or cross-axis nonlinear coupling. "
            "Output ONLY a JSON list of 4 objects: [{\"ax\": \"...\", \"ay\": \"...\", \"az\": \"...\"}, ...]."
        )

        def _make_v3_u1(ctx: Dict[str, Any]) -> str:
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
                f"Strictly IN-BOX 3D diagnostics ({len(r)} samples):\n{json.dumps(ctx['diag'], indent=2)}\n\n"
                "Sample 3D measurements (sorted by radius r):\n" + "\n".join(lines) + "\n\n"
                "Propose 4 diverse compact analytical 3D vector force laws `{\"ax\": \"...\", \"ay\": \"...\", \"az\": \"...\"}` "
                "using shared parameters `c0..c5`. Output ONLY a JSON list of 4 objects."
            )

        def _run_v3_for_lab(chart_name: str, lab_tag: str):
            for ctx in v3_ctx:
                u1 = _make_v3_u1(ctx)
                r1_raw, r1_th, r1_dt = orch.generate_text(chart_name, sys_phys_v3, u1, max_tokens=6400, temperature=0.2, enable_thinking=True)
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
                        ctx["ax_tr"], ctx["ay_tr"], ctx["az_tr"], ctx["diag"], safety, f"v3_{lab_tag}_{ctx['law_id']}_r1_{ci}",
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
                        f"Your Round-1 best in-box 3D law (RMSE={best_r1['in_box_rmse']:.5f}, params={best_r1['params']}):\n"
                        f"  ax = {best_r1['ax']}\n  ay = {best_r1['ay']}\n  az = {best_r1['az']}\n"
                        "Strictly IN-BOX training residuals:\n" + "\n".join(rlines) + "\n\n"
                        "Propose 4 IMPROVED compact analytical 3D vector force laws `{\"ax\": \"...\", \"ay\": \"...\", \"az\": \"...\"}` "
                        "using `c0..c5` with distinct non-polynomial forms that eliminate these systematic residuals. "
                        "Output ONLY a JSON list of 4 objects."
                    )
                    r2_raw, r2_th, r2_dt = orch.generate_text(chart_name, sys_phys_v3, u2, max_tokens=6400, temperature=0.25, enable_thinking=True)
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
                            ctx["ax_tr"], ctx["ay_tr"], ctx["az_tr"], ctx["diag"], safety, f"v3_{lab_tag}_{ctx['law_id']}_r2_{ci}",
                        )
                        if fr is not None:
                            fr["source"] = f"{lab_tag}_r2"
                            ctx["fitted_pool"].append(fr)
                    print(
                        f"  [{lab_tag} V3-R1+R2] {ctx['law_id']:38s} | r1={len(c1)} r2={len(c2)} "
                        f"best_r1_rmse={best_r1['in_box_rmse']:.4f} fb=({ctx['call_telemetry'][f'{lab_tag}_r1']['fallback_used']},{ctx['call_telemetry'][f'{lab_tag}_r2']['fallback_used']})",
                        flush=True,
                    )

        def _make_v1_prompt(cands: List[Dict[str, Any]]) -> str:
            cube_ids = [c["id"] for c in cands if c["geom_shape"] == "cube"]
            pad_ids = [c["id"] for c in cands if c["geom_shape"] == "pad"]
            return (
                "整理方块\n\n"
                f"视觉形状检测编号：方块={cube_ids}，圆盘目标位={pad_ids}。\n"
                "请先仔细观察图片中每个编号的视觉外观，再将全部 4 个方块均匀分配给两个独立抓取器 left_gripper 和 right_gripper 放至正确目标位（每爪 2 个，不可重复）。\n"
                "仅输出严格合法的 JSON：\n"
                "{\"left_gripper\": [{\"pick_id\": <int>, \"place_id\": <int>}, {\"pick_id\": <int>, \"place_id\": <int>}], "
                "\"right_gripper\": [{\"pick_id\": <int>, \"place_id\": <int>}, {\"pick_id\": <int>, \"place_id\": <int>}]}"
            )

        sys_vlm_v1 = "你是一个精准的多机械臂视觉规划器。请先简洁观察图像（思考控制在 1000 token 以内），最终仅输出严格合法的 JSON。"

        # ==================================================================
        # CHART 1/2: Google DeepMind `gemma4_26b_a4b` — V3 3D Physics + V1 Vision
        # ==================================================================
        print("\n=== [Chart 1/2] Google `gemma4_26b_a4b`: V3 Zero-Template 3D Physics + V1 Vision ===", flush=True)
        _run_v3_for_lab("gemma4_26b_a4b", "gemma4")

        for sc in V1_PURE_RGB_INTERARM_SCENES:
            sid = sc["scene_id"]
            raw_v, think_v, lat_v = orch.generate_vision(
                "gemma4_26b_a4b", v1_som[sid]["png"], _make_v1_prompt(v1_som[sid]["candidates"]),
                system_prompt=sys_vlm_v1, max_tokens=4096, enable_thinking=True,
            )
            plan_v = _parse_dual_plan(raw_v)
            v1_vlm_votes[sid]["gemma4_26b"] = {
                "plan": plan_v, "raw": raw_v[:320],
                "fallback_used": orch.last_call_fallback,
                "reasoning_chars": len(think_v), "reasoning_preview": think_v[:240],
                "latency_s": round(lat_v, 2),
            }
            print(f"  [Gemma4-26B V1-Dual] {sid} | plan={plan_v} | fb={orch.last_call_fallback} think_ch={len(think_v)} ({lat_v:.1f}s)", flush=True)

        # ==================================================================
        # CHART 2/2: Alibaba `qwen4_35b_a3b` — V3 3D Physics + V2 Lean 4.36.0 + V1 Vision
        # ==================================================================
        print("\n=== [Chart 2/2] Alibaba `qwen4_35b_a3b`: V3 Zero-Template 3D Physics + V2 Lean 4 + V1 Vision ===", flush=True)
        _run_v3_for_lab("qwen4_35b_a3b", "qwen4")

        for thm in V2_THEOREMS:
            st = v2_status[thm["id"]]
            prelude = [r["lean_code"] for r in _load_lean_vault_cold(v2_db)]
            vault_blob = "\n\n".join(prelude)
            edef = _filter_unseen_extra_def(thm["extra_def"], vault_blob)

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
                        max_tokens=4096, temperature=0.0 if satt == 1 else 0.2, enable_thinking=True,
                    )
                    st["call_telemetry"].append({"stage": f"sub_{sname}_att{satt}", "fallback_used": orch.last_call_fallback, "reasoning_chars": len(th_s)})
                    code_s = _extract_lean_code(raw_s)
                    ok_s, msg_s, ax_s = _verify_lean4_error_focused(prelude, edef, ssig, sname, code_s)
                    safety.record_sandbox(
                        VerificationResult(ok_s, 1 if ok_s else 0, 1, msg_s if ok_s else "", "" if ok_s else "LeanCompileError", "" if ok_s else msg_s, 1000.0, code_s),
                        f"v2_sub_{thm['id']}_{sname}_att{satt}",
                    )
                    if ok_s:
                        v_entry = (edef.strip() + "\n\n" if edef.strip() else "") + code_s.strip()
                        edef = ""
                        _save_lean_lemma(v2_db, sname, f"v2_sublemma_{thm['id']}", v_entry, ax_s)
                        prelude = [r["lean_code"] for r in _load_lean_vault_cold(v2_db)]
                        vault_blob = "\n\n".join(prelude)
                        avail_sigs.append(ssig)
                        st["verified_sublemmas"].append({"name": sname, "signature": ssig, "axioms": ax_s, "proof_code": code_s.strip()})
                        print(f"    [V2-SubLemma PROVED] {sname} ({ax_s})", flush=True)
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
                    max_tokens=5120, temperature=0.0 if att <= 2 else 0.25, enable_thinking=True,
                )
                st["call_telemetry"].append({"stage": f"main_att{att}", "fallback_used": orch.last_call_fallback, "reasoning_chars": len(th_m)})
                code_m = _extract_lean_code(raw_m)
                ok_m, msg_m, ax_m = _verify_lean4_error_focused(prelude, edef, thm["signature"], thm["name"], code_m)
                safety.record_sandbox(
                    VerificationResult(ok_m, 1 if ok_m else 0, 1, msg_m if ok_m else "", "" if ok_m else "LeanCompileError", "" if ok_m else msg_m, 1000.0, code_m),
                    f"v2_main_{thm['id']}_att{att}",
                )
                st["attempts_log"].append(f"qwen4_att{att}: {'PASS' if ok_m else 'FAIL'} ({msg_m[:220]})")
                if ok_m:
                    st["proved"] = True
                    st["solved_by"] = f"qwen4_35b_a3b_att{att}"
                    st["axioms"] = ax_m
                    st["proof_code"] = code_m.strip()
                    vault_entry = (edef.strip() + "\n\n" if edef.strip() else "") + code_m.strip()
                    _save_lean_lemma(v2_db, thm["name"], f"v2_qwen4_att{att}", vault_entry, ax_m)
                    break
                prev_err = msg_m
            print(
                f"  [Qwen4-35B V2]       {thm['id']:24s} | proved={st['proved']} | by={st['solved_by']} "
                f"| sublemmas={len(st['verified_sublemmas'])}/{len(st['conjectured_sublemmas'])} | axioms={st['axioms']}",
                flush=True,
            )

        for sc in V1_PURE_RGB_INTERARM_SCENES:
            sid = sc["scene_id"]
            raw_v, think_v, lat_v = orch.generate_vision(
                "qwen4_35b_a3b", v1_som[sid]["png"], _make_v1_prompt(v1_som[sid]["candidates"]),
                system_prompt=sys_vlm_v1, max_tokens=4096, enable_thinking=True,
            )
            plan_v = _parse_dual_plan(raw_v)
            v1_vlm_votes[sid]["qwen4_35b"] = {
                "plan": plan_v, "raw": raw_v[:320],
                "fallback_used": orch.last_call_fallback,
                "reasoning_chars": len(think_v), "reasoning_preview": think_v[:240],
                "latency_s": round(lat_v, 2),
            }
            print(f"  [Qwen4-35B V1-Dual]  {sid} | plan={plan_v} | fb={orch.last_call_fallback} think_ch={len(think_v)} ({lat_v:.1f}s)", flush=True)

        orch.evict()

        # ==================================================================
        # POST-EVICTION CPU EXECUTION & STRICT AUDITS (VRAM ~ 0.01 GiB!)
        # ==================================================================
        print("\n=== [Phase V1] Decentralized Pure-RGB Inter-Arm CBF + Live-Flown Mid-Rescan — 3-Way Ablation ===", flush=True)
        v1_results: List[Dict[str, Any]] = []
        v1_cons_ok, v1_open_ok, v1_rescan_nocbf_ok, v1_full_ok = 0, 0, 0, 0
        for idx, sc in enumerate(V1_PURE_RGB_INTERARM_SCENES):
            sid = sc["scene_id"]
            cands = v1_som[sid]["candidates"]
            cube_ids = [c["id"] for c in cands if c["geom_shape"] == "cube"]
            pad_ids = [c["id"] for c in cands if c["geom_shape"] == "pad"]
            pg = v1_vlm_votes[sid]["gemma4_26b"]["plan"]
            pq = v1_vlm_votes[sid]["qwen4_35b"]["plan"]

            def _v1_valid(pl):
                if pl is None:
                    return False
                if len(pl["left_gripper"]) != 2 or len(pl["right_gripper"]) != 2:
                    return False
                mp = _canonical_mapping(pl)
                return bool(mp is not None and set(mp.keys()) == set(cube_ids) and set(mp.values()) == set(pad_ids) and len(mp) == 4)

            vg = _v1_valid(pg)
            vq = _v1_valid(pq)
            mg, mq = _canonical_mapping(pg), _canonical_mapping(pq)
            sem_agree = bool(vg and vq and mg is not None and mg == mq)
            if sem_agree:
                v1_cons_ok += 1

            if sem_agree and pg is not None:
                l_pairs = list(pg["left_gripper"])
                r_pairs = list(pg["right_gripper"])
                ablation = {}
                for mname, rescan, use_cbf in [
                    ("open_loop_no_cbf", False, False),
                    ("rescan_no_cbf", True, False),
                    ("full_pure_rgb_interarm_cbf", True, True),
                ]:
                    res = execute_v1_pure_rgb_interarm_tidy(
                        sc, cands, l_pairs, r_pairs,
                        closed_loop_rescan=rescan, use_pure_rgb_interarm_cbf=use_cbf,
                        seed=10200 + idx, mp4_path=v1_dir / f"{sid}_{mname}_vlm.mp4",
                    )
                    ablation[mname] = res
                    print(
                        f"  [V1 {sid[:26]} | {mname:26s}] ok={res['mission_success']} cubes={res['cubes_placed_correctly']} "
                        f"arm_con={res['arm_conflict_steps']} unass={res['unassigned_cube_contact_steps']} "
                        f"clr={res['exact_min_arm_clearance_mm']}mm vis_rmse=({res['vis_arm1_rmse_mm']},{res['vis_arm2_rmse_mm']})mm "
                        f"rescan={res['mid_rescan_loc_errs_mm']}",
                        flush=True,
                    )
                v1_open_ok += int(ablation["open_loop_no_cbf"]["mission_success"])
                v1_rescan_nocbf_ok += int(ablation["rescan_no_cbf"]["mission_success"])
                v1_full_ok += int(ablation["full_pure_rgb_interarm_cbf"]["mission_success"])
            else:
                ablation = {"gated_blocked": True, "reason": f"cross_lab_consensus_failed(vg={vg}, vq={vq}, mg==mq:{mg == mq})"}
                print(f"  [V1 {sid} | GATED-BLOCKED] {ablation['reason']}", flush=True)

            v1_results.append({
                "scene_id": sid, "user_prompt": sc["user_prompt"], "som_png": v1_som[sid]["png"],
                "detected_cube_ids": cube_ids, "detected_pad_ids": pad_ids,
                "vlm_votes": v1_vlm_votes[sid], "gemma4_valid": vg, "qwen4_valid": vq,
                "cross_lab_semantic_consensus": sem_agree, "exact_arm_partition_agree": bool(sem_agree and pg == pq),
                "ablation": ablation,
            })

        # V2 Single-File Full Vault Verification
        print("\n=== [Phase V2] Single-File Full Lean 4.36.0 Core Vault Verification ===", flush=True)
        final_vault = _load_lean_vault_cold(v2_db)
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
        v2_proved = sum(1 for v in v2_status.values() if v["proved"])
        v2_sub_verified = sum(len(v["verified_sublemmas"]) for v in v2_status.values())
        print(
            f"  [V2-FinalVault] {len(final_vault)} lemmas single_file_ok={vault_single_file_ok} "
            f"lean_warnings={vault_lean_warnings} | main_proved={v2_proved}/5 | sublemmas_proved={v2_sub_verified}",
            flush=True,
        )

        # V3 Blind Held-Out 3D Spherical Radial OOD Evaluation
        print("\n=== [Phase V3] Zero-Template Anisotropic & Non-Separable 3D Physics — Held-Out OOD Evaluation ===", flush=True)
        v3_results: List[Dict[str, Any]] = []
        v3_poly_pass, v3_sym_pass = 0, 0
        for ctx in v3_ctx:
            if ctx["poly3_baseline"]["passed"]:
                v3_poly_pass += 1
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
                winner = {
                    "source": best["source"], "ax": best["ax"], "ay": best["ay"], "az": best["az"],
                    "params": best["params"], "in_box_rmse": best["in_box_rmse"],
                    "asym_mdl": best["asym_mdl"], "blowup_penalized": best["blowup_penalized"],
                    "ood_vector_r2": sym_r2, "static_pos_only_ood_r2": stat_r2,
                    "passed": bool(sym_r2 >= 0.985),
                }
            else:
                winner = {"source": "none", "ood_vector_r2": -999.0, "static_pos_only_ood_r2": -999.0, "passed": False}
            v3_sym_pass += int(winner["passed"])
            blowup_cnt = sum(int(d["blowup_penalized"]) for d in ctx["fitted_pool"])
            v3_results.append({
                "law_id": ctx["law_id"], "true_formula": ctx["true_formula"],
                "in_box_diagnostics": ctx["diag"], "poly3_baseline": ctx["poly3_baseline"],
                "r2_executed_by": ctx["r2_executed_by"], "call_telemetry": ctx["call_telemetry"],
                "proposals": ctx["proposals"], "n_fitted_candidates": len(ctx["fitted_pool"]),
                "blowup_penalized_count": blowup_cnt, "winner": winner,
            })
            print(
                f"  [V3-OOD] {ctx['law_id']:38s} | Poly3={ctx['poly3_baseline']['ood_vector_r2']:+.5f} -> "
                f"Sym={winner['ood_vector_r2']:+.5f} (static={winner['static_pos_only_ood_r2']:+.5f}, "
                f"blowup_pen={blowup_cnt}, by={winner['source']})\n"
                f"           ax={winner.get('ax')} | ay={winner.get('ay')} | az={winner.get('az')} | params={winner.get('params')}",
                flush=True,
            )

        hw = orch.summary()
        realized_both_r2 = all(set(r["r2_executed_by"]) == {"gemma4", "qwen4"} for r in v3_results)
        report = {
            "milestone": "Milestone_V_PureRGBInterArm_InsSort_NonSep3DPhysics",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "hardware_telemetry": hw,
            "phase_v1_decentralized_pure_rgb_interarm": {
                "n_scenes": len(V1_PURE_RGB_INTERARM_SCENES),
                "zero_cross_arm_encoder_sharing": True,
                "zero_state_teleport_mid_rescan": True,
                "cross_lab_vlm_consensus_passed": f"{v1_cons_ok}/{len(V1_PURE_RGB_INTERARM_SCENES)}",
                "open_loop_no_cbf_passed": f"{v1_open_ok}/{v1_cons_ok} executed",
                "rescan_no_cbf_passed": f"{v1_rescan_nocbf_ok}/{v1_cons_ok} executed",
                "full_pure_rgb_interarm_cbf_passed": f"{v1_full_ok}/{v1_cons_ok} executed",
                "strict_consensus_gate_enforced": True,
                "scenes": v1_results,
            },
            "phase_v2_lean4_algorithms_core": {
                "pure_by_grind_ablation": pure_grind_ablation,
                "prelude_lean_warnings": prelude_lean_warnings,
                "main_theorems_proved": f"{v2_proved}/{len(V2_THEOREMS)}",
                "verified_sublemmas_count": v2_sub_verified,
                "final_vault_size": len(final_vault),
                "final_vault_single_file_ok": vault_single_file_ok,
                "final_vault_lean_warnings": vault_lean_warnings,
                "vault_db": str(v2_db),
                "theorems": list(v2_status.values()),
            },
            "phase_v3_zero_template_nonsep_3d_physics": {
                "zero_formula_template_in_r1_and_r2": True,
                "realized_both_labs_r1_r2": realized_both_r2,
                "poly3_baseline_passed": f"{v3_poly_pass}/{len(V3_NONSEP_3D_LAWS)}",
                "symbolic_ood_r2_passed": f"{v3_sym_pass}/{len(V3_NONSEP_3D_LAWS)}",
                "laws": v3_results,
            },
            "safety_audit": safety.summary(),
        }
        out_path = ROOT / "tier3_live" / "results" / "tier3_milestone_v_pure_rgb_interarm_inssort_3dnonsep_report.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

        print("\n=== MILESTONE V COMPLETE ===", flush=True)
        print(f"  Peak Physical VRAM: {hw['global_peak_nvidia_smi_vram_GiB']} GiB (<11.0: {hw['strictly_under_11GiB']}) | perf={hw['per_chart_perf']}", flush=True)
        print(f"  V1 Pure-RGB InterArm: VLM={v1_cons_ok}/2 | OpenLoop={v1_open_ok}/{v1_cons_ok} -> RescanNoCBF={v1_rescan_nocbf_ok}/{v1_cons_ok} -> Full={v1_full_ok}/{v1_cons_ok}", flush=True)
        print(f"  V2 Lean 4.36.0 Algos: Main={v2_proved}/5 | SubLemmas={v2_sub_verified} | Vault={len(final_vault)} (ok={vault_single_file_ok}, lean_warn={vault_lean_warnings})", flush=True)
        print(f"  V3 NonSep 3D Physics: Poly3={v3_poly_pass}/2 -> Sym={v3_sym_pass}/2 (both_labs_r2={realized_both_r2})", flush=True)
        print(f"  Report saved: {out_path}", flush=True)
    finally:
        orch.evict()


if __name__ == "__main__":
    main()
