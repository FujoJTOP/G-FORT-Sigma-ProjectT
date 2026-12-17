#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
G-FORT-Sigma MILESTONE AD:
FIRST LIVE DEPLOYMENT OF OUR NEW SUPER-THEORIES (PICAT-Vision Channel 3 + EFBL-SR Neuro-Symbolic 3D) +
Zero-Warning Binary Search Tree (`BST`) Formal Verification in Zero-Import Lean 4.36.0 Core +
100% Zero-`torch` Process Tree & Tightened Qwen4 Vision Offload (`15L` GPU / `cache-ram 256`)
=====================================================================================================
Directly deploys our Audit-#29-verified Super-Theories AND closes every remaining Audit #29 finding:
  - Phase AD1 (`embodied_3d_picat_achromatic_3d_prominence.py`):
      * FIRST LIVE PICAT-Vision Channel 3 (Multi-View Overhead Stereo 3D Geometric Prominence) over
        ZERO-SATURATION achromatic neutral-tone bars & raised trays (`max_scene_sat <= 16`,
        `legacy_sat55_blobs_detected == 0 / 6`!), `0.000%` white clipping across all 3 cameras,
        ghost-free strict TD hazard tracker (`est[2] >= 0.244`, `85 mm` jump gate, closing `P2-4`),
        2nd-order inertial velocity-coupled (`dq_joint`) backlash, AND **TRUE minimal prompt `"整理积木"`**
        (zero English color hints, closing `P1-4`)!
  - Phase AD2 (Zero-Warning `75/75` Cleanup + Binary Search Tree Invariant Preservation in Lean 4.36.0 Core):
      * Cleans AC2's single `if_neg` warning (`insertNat_count_cons_gt`) -> `75/75` `0`-warning baseline!
      * Launches brand-new `BST` data-structure verification (`Pure by grind = 0/3`, zero proof hints):
          1. `ad2_01_bstMem_insert`: membership preservation under `insertBST`
          2. `ad2_02_bstAll_insert`: universal node-predicate preservation under `insertBST`
          3. `ad2_03_insertBST_isBST`: complete BST order-invariant preservation!
  - Phase AD3 (FIRST LIVE NEURO-SYMBOLIC `EFBL-SR` + Cross-Lab LLM 3D Discovery + 3-Way Ablation):
      * Compares `Poly3` vs `EFBL-Linear-Only` vs `Neuro-Symbolic EFBL-SR + Cross-Lab LLM` (with strictly
        in-box Stage-I Velocity-Gauge `D_sym + A_skew` & Stage-II 5-envelope 1D radial BIC screening +
        in-box parameter-tying consolidation + 26-ray signed blowup guard, ZERO OOD leakage!).
      * Evaluates:
          1. Carry-over Law 1 (`open_phys_3d_coupled_nonradial_rational`, quadratic `x*z, y*z, x^2+y^2` -> EFBL-Linear FAILS!)
          2. Carry-over Law 2 (`open_phys_3d_cold_anisotropic_swirl_rational`, AB3 `0.51` / AC3 `0.95` wall!)
          3. GENUINELY STRUCTURALLY NOVEL Cold Unseen Law 3 (`open_phys_3d_cold_yukawa_quadrupole_swirl`,
             `exp(-0.45*r)` Yukawa screening + XY quadrupole `(x^2-y^2, -2xy)` + XZ swirl — NEVER seen before!)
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
from scipy.optimize import least_squares

ROOT = Path(r"e:\ProjectT")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lart.pev_sandbox import VerificationResult
from tier3_live.atlas_v3_orchestrator import AtlasV3Orchestrator, query_system_ram_gib
from tier3_live.embodied_3d_picat_achromatic_3d_prominence import (
    AD1_PICAT_ACHROMATIC_SCENES,
    _ad1_worker,
    render_ad1_pre_scan,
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

# HARD ZERO-TORCH ASSERTION!
assert "torch" not in sys.modules, "Milestone AD parent runner MUST NOT import torch!"


# ==============================================================================
# AD2: ZERO-WARNING 75-VAULT CLEANUP + BINARY SEARCH TREE (`BST`) FORMALIZATION
# ==============================================================================
BST_DEFS = (
    "inductive BST where\n"
    "  | empty : BST\n"
    "  | node : BST -> Nat -> BST -> BST\n\n"
    "def insertBST (x : Nat) : BST -> BST\n"
    "  | BST.empty => BST.node BST.empty x BST.empty\n"
    "  | BST.node l v r => if x <= v then BST.node (insertBST x l) v r else BST.node l v (insertBST x r)\n\n"
    "def bstMem (a : Nat) : BST -> Prop\n"
    "  | BST.empty => False\n"
    "  | BST.node l v r => a = v \\/ bstMem a l \\/ bstMem a r\n\n"
    "def bstAll (P : Nat -> Prop) : BST -> Prop\n"
    "  | BST.empty => True\n"
    "  | BST.node l v r => P v /\\ bstAll P l /\\ bstAll P r\n\n"
    "def isBST : BST -> Prop\n"
    "  | BST.empty => True\n"
    "  | BST.node l v r => bstAll (fun u => u <= v) l /\\ bstAll (fun u => v < u) r /\\ isBST l /\\ isBST r"
)

AD2_THEOREMS: List[Dict[str, str]] = [
    {
        "id": "ad2_01_bstMem_insert",
        "name": "bstMem_insert",
        "extra_def": BST_DEFS,
        "signature": "theorem bstMem_insert (a x : Nat) (t : BST) : bstMem a (insertBST x t) <-> (a = x \\/ bstMem a t)",
    },
    {
        "id": "ad2_02_bstAll_insert",
        "name": "bstAll_insert",
        "extra_def": "",
        "fallback_def": BST_DEFS,
        "signature": "theorem bstAll_insert (P : Nat -> Prop) (x : Nat) (t : BST) (hx : P x) (ht : bstAll P t) : bstAll P (insertBST x t)",
    },
    {
        "id": "ad2_03_insertBST_isBST",
        "name": "insertBST_isBST",
        "extra_def": "",
        "fallback_def": BST_DEFS,
        "signature": "theorem insertBST_isBST (x : Nat) (t : BST) (h : isBST t) : isBST (insertBST x t)",
    },
]


def _upgrade_ac2_warning_in_vault(db_path: Path) -> int:
    con = sqlite3.connect(str(db_path))
    row = con.execute(
        "SELECT lean_code FROM lean4_lemmas WHERE lemma_name = ?",
        ("insertNat_count_cons_gt",),
    ).fetchone()
    updated = 0
    if row is not None:
        old_c = row[0]
        new_c = old_c.replace("rw [insertNat_cons, if_neg hgt]", "rw [insertNat_cons]; simp only [hgt, ↓reduceIte]")
        if new_c != old_c:
            con.execute("UPDATE lean4_lemmas SET lean_code = ? WHERE lemma_name = ?", (new_c, "insertNat_count_cons_gt"))
            con.commit()
            updated = 1
    con.close()
    return updated


def _extract_focused_bst_context(prelude_lemmas: List[str]) -> str:
    kws = ("BST", "insertBST", "bstMem", "bstAll", "isBST")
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
                if any(kw in blk for kw in kws):
                    out.append(blk)
                continue
            if s.startswith(("theorem ", "lemma ")) and any(kw in s for kw in kws):
                out.append(s.split(":= by")[0].split(":=")[0].strip())
            i += 1
    return "\n\n".join(out)


# ==============================================================================
# AD3: EFBL-SR STAGE-I/II IN-BOX DIAGNOSTICS + 3 DISTINCT 3D VECTOR LAWS
# ==============================================================================
def _ad3_law1_coupled_nonradial(x, y, z, vx, vy, vz):
    r2 = x ** 2 + y ** 2 + z ** 2
    den = 1.0 + 0.50 * r2
    ax = (-3.2 * x + 1.4 * x * z) / den - 0.25 * vx
    ay = (-3.2 * y + 1.4 * y * z) / den - 0.25 * vy
    az = (-3.2 * z + 0.7 * (x ** 2 + y ** 2)) / den - 0.25 * vz
    return ax, ay, az


def _ad3_law2_anisotropic_swirl(x, y, z, vx, vy, vz):
    r2 = x ** 2 + y ** 2 + z ** 2
    den = 1.0 + 0.40 * r2
    ax = (-3.4 * x) / den - 0.24 * vx
    ay = (-1.7 * y) / den + 0.85 * vz - 0.24 * vy
    az = (-1.7 * z) / den - 0.85 * vy - 0.24 * vz
    return ax, ay, az


def _ad3_law3_cold_yukawa_quadrupole_swirl(x, y, z, vx, vy, vz):
    """GENUINELY STRUCTURALLY NOVEL COLD UNSEEN 3D LAW (never tested in Milestones A–AC):
    Exponential Yukawa screening `exp(-0.45*r)` + XY harmonic quadrupole `(x^2-y^2, -2*x*y)` +
    XZ gyroscopic swirl + 3:2 axial anisotropy + isotropic drag (`6` true params).
    """
    r = np.sqrt(x ** 2 + y ** 2 + z ** 2)
    env = np.exp(-0.45 * r)
    ax = (-3.0 * x + 1.1 * (x ** 2 - y ** 2)) * env + 0.80 * vz - 0.25 * vx
    ay = (-3.0 * y - 2.2 * x * y) * env - 0.25 * vy
    az = (-2.0 * z) * env - 0.80 * vx - 0.25 * vz
    return ax, ay, az


AD3_LAWS_META: List[Dict[str, Any]] = [
    {
        "law_id": "open_phys_3d_coupled_nonradial_rational",
        "is_cold_unseen": False,
        "is_rational": True,
        "fn": _ad3_law1_coupled_nonradial,
        "n_true_params": 5,
        "true_vel_jac": [[-0.25, 0.0, 0.0], [0.0, -0.25, 0.0], [0.0, 0.0, -0.25]],
        "true_formula": {
            "ax": "(-3.2 * x + 1.4 * x * z) / (1.0 + 0.50 * r^2) - 0.25 * vx",
            "ay": "(-3.2 * y + 1.4 * y * z) / (1.0 + 0.50 * r^2) - 0.25 * vy",
            "az": "(-3.2 * z + 0.7 * (x^2 + y^2)) / (1.0 + 0.50 * r^2) - 0.25 * vz",
        },
        "train_seed": 20500,
        "ood_seed": 20900,
    },
    {
        "law_id": "open_phys_3d_cold_anisotropic_swirl_rational",
        "is_cold_unseen": False,
        "is_rational": True,
        "fn": _ad3_law2_anisotropic_swirl,
        "n_true_params": 5,
        "true_vel_jac": [[-0.24, 0.0, 0.0], [0.0, -0.24, 0.85], [0.0, -0.85, -0.24]],
        "true_formula": {
            "ax": "(-3.4 * x) / (1.0 + 0.40 * r^2) - 0.24 * vx",
            "ay": "(-1.7 * y) / (1.0 + 0.40 * r^2) + 0.85 * vz - 0.24 * vy",
            "az": "(-1.7 * z) / (1.0 + 0.40 * r^2) - 0.85 * vy - 0.24 * vz",
        },
        "train_seed": 20501,
        "ood_seed": 20901,
    },
    {
        "law_id": "open_phys_3d_cold_yukawa_quadrupole_swirl",
        "is_cold_unseen": True,
        "is_rational": False,
        "fn": _ad3_law3_cold_yukawa_quadrupole_swirl,
        "n_true_params": 6,
        "true_vel_jac": [[-0.25, 0.0, 0.80], [0.0, -0.25, 0.0], [-0.80, 0.0, -0.25]],
        "true_formula": {
            "ax": "(-3.0 * x + 1.1 * (x^2 - y^2)) * exp(-0.45 * r) + 0.80 * vz - 0.25 * vx",
            "ay": "(-3.0 * y - 2.2 * x * y) * exp(-0.45 * r) - 0.25 * vy",
            "az": "(-2.0 * z) * exp(-0.45 * r) - 0.80 * vx - 0.25 * vz",
        },
        "train_seed": 20502,
        "ood_seed": 20902,
    },
]


def _efbl_stage12_inbox_diagnostics_and_linear_baseline(
    x_tr, y_tr, z_tr, vx_tr, vy_tr, vz_tr, ax_tr, ay_tr, az_tr,
    x_te, y_te, z_te, vx_te, vy_te, vz_te, ax_te, ay_te, az_te,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Strictly IN-BOX EFBL-SR Stage-I Velocity-Gauge (D_sym + A_skew) + Stage-II 1D Radial Envelope Screen
    (over generic degree-2 spatial basis for envelope diagnosis, ZERO OOD leakage!), PLUS an honest
    `efbl_linear_only_baseline` evaluated on OOD to isolate Stage-III quadratic LLM synthesis!
    """
    X_quad = np.column_stack([
        x_tr, y_tr, z_tr, x_tr ** 2, y_tr ** 2, z_tr ** 2, x_tr * y_tr, x_tr * z_tr, y_tr * z_tr,
        vx_tr, vy_tr, vz_tr,
    ])
    Jv = np.zeros((3, 3))
    for i, tgt in enumerate((ax_tr, ay_tr, az_tr)):
        beta, _, _, _ = np.linalg.lstsq(X_quad, tgt, rcond=None)
        Jv[i, :] = beta[9:12]
    Jv_clean = np.where(np.abs(Jv) >= 0.05, Jv, 0.0)
    D_sym = 0.5 * (Jv_clean + Jv_clean.T)
    A_skew = 0.5 * (Jv_clean - Jv_clean.T)

    V_tr = np.column_stack([vx_tr, vy_tr, vz_tr])
    F_stat_tr = np.column_stack([ax_tr, ay_tr, az_tr]) - V_tr @ Jv_clean.T
    r_tr = np.sqrt(x_tr ** 2 + y_tr ** 2 + z_tr ** 2)
    X_lin = np.column_stack([x_tr, y_tr, z_tr])
    X_deg2 = np.column_stack([x_tr, y_tr, z_tr, x_tr ** 2, y_tr ** 2, z_tr ** 2, x_tr * y_tr, x_tr * z_tr, y_tr * z_tr])

    envelopes = {
        "1/(1 + c*r)":      lambda r, c: 1.0 / (1.0 + abs(c) * r),
        "1/(1 + c*r**2)":   lambda r, c: 1.0 / (1.0 + abs(c) * (r ** 2)),
        "1/(1 + c*r**3)":   lambda r, c: 1.0 / (1.0 + abs(c) * (r ** 3)),
        "exp(-c*r)":        lambda r, c: np.exp(-abs(c) * r),
        "exp(-c*r**2)":     lambda r, c: np.exp(-abs(c) * (r ** 2)),
    }
    env_diag = {}
    best_lin_mdl = float("inf")
    best_lin_ood = -999.0
    best_lin_name = ""
    best_lin_rmse = 999.0
    n_pts = 3 * len(x_tr)

    for ename, efn in envelopes.items():
        # Stage-II in-box envelope screen using generic degree-2 spatial basis (strictly in-box!)
        def _res_deg2(c_arr):
            phi = efn(r_tr, float(c_arr[0]))
            PhiX = X_deg2 * phi[:, None]
            B, _, _, _ = np.linalg.lstsq(PhiX, F_stat_tr, rcond=None)
            return (F_stat_tr - PhiX @ B).ravel()
        sol2 = least_squares(_res_deg2, [0.5], bounds=(0.02, 8.0), max_nfev=150)
        c2 = float(sol2.x[0])
        mse2 = float(np.mean(_res_deg2([c2]) ** 2))
        mdl2 = 0.5 * n_pts * math.log(max(mse2, 1e-12)) + 0.5 * 28.0 * math.log(n_pts)
        env_diag[ename] = {
            "inbox_deg2_rmse": round(math.sqrt(mse2), 5),
            "inbox_deg2_mdl": round(mdl2, 2),
            "inbox_c_est": round(c2, 4),
        }

        # Linear-only ablation baseline (strictly linear `[x,y,z]` tensor + Jv, evaluated on OOD!)
        def _res_lin(c_arr):
            phi = efn(r_tr, float(c_arr[0]))
            PhiX = X_lin * phi[:, None]
            P, _, _, _ = np.linalg.lstsq(PhiX, F_stat_tr, rcond=None)
            return (F_stat_tr - PhiX @ P).ravel()
        sol1 = least_squares(_res_lin, [0.5], bounds=(0.02, 8.0), max_nfev=150)
        c1 = float(sol1.x[0])
        phi1 = efn(r_tr, c1)
        P1, _, _, _ = np.linalg.lstsq(X_lin * phi1[:, None], F_stat_tr, rcond=None)
        mse1 = float(np.mean((F_stat_tr - (X_lin * phi1[:, None]) @ P1) ** 2))
        mdl1 = 0.5 * n_pts * math.log(max(mse1, 1e-12)) + 0.5 * 10.0 * math.log(n_pts)
        if mdl1 < best_lin_mdl:
            best_lin_mdl = mdl1
            best_lin_name = ename
            best_lin_rmse = math.sqrt(mse1)
            r_te = np.sqrt(x_te ** 2 + y_te ** 2 + z_te ** 2)
            pred_te = (np.column_stack([x_te, y_te, z_te]) * efn(r_te, c1)[:, None]) @ P1 + np.column_stack([vx_te, vy_te, vz_te]) @ Jv_clean.T
            tv = np.column_stack([ax_te, ay_te, az_te]).ravel()
            best_lin_ood = round(1.0 - float(np.sum((tv - pred_te.ravel()) ** 2)) / (float(np.sum((tv - np.mean(tv)) ** 2)) + 1e-12), 5)

    best_env_deg2 = min(env_diag.items(), key=lambda kv: kv[1]["inbox_deg2_mdl"])[0]
    efbl_diag = {
        "stage1_D_sym_diag": [round(float(D_sym[i, i]), 3) for i in range(3)],
        "stage1_A_skew_offdiag": {
            "xy": round(float(A_skew[0, 1]), 3),
            "xz": round(float(A_skew[0, 2]), 3),
            "yz": round(float(A_skew[1, 2]), 3),
        },
        "stage2_inbox_envelope_screen": env_diag,
        "stage2_best_inbox_envelope": best_env_deg2,
    }
    lin_baseline = {
        "best_linear_envelope": best_lin_name,
        "in_box_rmse": round(best_lin_rmse, 5),
        "ood_vector_r2": best_lin_ood,
        "passed": bool(best_lin_ood >= 0.985),
    }
    return efbl_diag, lin_baseline


def _sample_spherical_shell(rng: np.random.Generator, n: int, r_lo: float, r_hi: float, v_lim: float):
    r = rng.uniform(r_lo, r_hi, n)
    ct = rng.uniform(-1.0, 1.0, n)
    st = np.sqrt(1.0 - ct ** 2)
    ph = rng.uniform(0.0, 2.0 * math.pi, n)
    return (
        r * st * np.cos(ph), r * st * np.sin(ph), r * ct,
        rng.uniform(-v_lim, v_lim, n), rng.uniform(-v_lim, v_lim, n), rng.uniform(-v_lim, v_lim, n),
    )


def main():
    t_start = time.perf_counter()
    assert "torch" not in sys.modules, "Parent runner must have zero torch!"
    safety = SessionSafetyMonitor(vram_limit_gib=11.0)
    out_dir = ROOT / "tier3_live" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    scenes_dir = ROOT / "tier3_live" / "scenes_ad1_picat_achromatic_stereo3d"
    scenes_dir.mkdir(parents=True, exist_ok=True)
    mem_dir = ROOT / "tier3_live" / "memory"
    ac2_vault_path = mem_dir / "l3_milestone_ac_lean4_vault.sqlite"
    ad2_vault_path = mem_dir / "l3_milestone_ad_lean4_vault.sqlite"
    assert ac2_vault_path.exists(), f"Missing Milestone AC vault: {ac2_vault_path}"

    r0_used, r0_tot = query_system_ram_gib()
    print(f"=== [MILESTONE AD START] System RAM={r0_used:.2f}/{r0_tot:.2f} GiB | parent_torch={'torch' in sys.modules} ===", flush=True)

    # 1. Pre-Check AD1: PICAT-Vision Channel 3 Stereo 3D Achromatic Pre-Scan (`legacy_sat55 == 0`!)
    print("\n=== [Pre-Check AD1] PICAT Channel 3 Stereo 3D Achromatic Pre-Scan ===", flush=True)
    backlash_ut = verify_inertial_backlash_unit_test()
    assert backlash_ut["load_coast_disengages_zero_force"] and backlash_ut["dq_joint_changes_mesh_force"]
    ad1_som: Dict[str, Dict[str, Any]] = {}
    for sc in AD1_PICAT_ACHROMATIC_SCENES:
        som_png = scenes_dir / f"{sc['scene_id']}_som.png"
        cands, picat_aud = render_ad1_pre_scan(sc, som_png)
        bars_c = [c for c in cands if c["geom_shape"] == "bar"]
        pads_c = [c for c in cands if c["geom_shape"] == "pad"]
        assert len(bars_c) == 3 and len(pads_c) == 3, f"AD1 PICAT stereo mismatch: {len(bars_c)}/{len(pads_c)}"
        assert picat_aud["legacy_sat55_blobs_detected"] == 0, "Scene must defeat sat>55!"
        assert picat_aud["cam_top_texture_audit"]["clipped_255_pct"] == 0.0
        assert picat_aud["cam_side_texture_audit"]["clipped_255_pct"] == 0.0
        ad1_som[sc["scene_id"]] = {"png": som_png, "candidates": cands, "picat_audit": picat_aud}
        print(
            f"  [AD1-PICAT OK] {sc['scene_id']} | max_sat={picat_aud['max_scene_pixel_saturation']} | "
            f"legacy_sat55=0/6 -> PICAT_stereo3d=6/6 | top_clip=0.0% | side_clip=0.0%",
            flush=True,
        )

    # 2. Pre-Check AD2: Clean 75-Lemma Vault (`0` warnings!) + Pure `by grind` = 0/3 on BST targets
    print("\n=== [Pre-Check AD2] Cleaning 75-Lemma Vault to 0 Warnings & Pure `by grind` = 0/3 on BST ===", flush=True)
    shutil.copy2(ac2_vault_path, ad2_vault_path)
    upgraded_rows = _upgrade_ac2_warning_in_vault(ad2_vault_path)
    prelude_lemmas = [r["lean_code"] for r in load_lean_vault_cold(ad2_vault_path)]
    assert len(prelude_lemmas) == 75
    with tempfile.NamedTemporaryFile("w", suffix=".lean", delete=False, encoding="utf-8") as tf:
        tf.write("\n\n".join(prelude_lemmas) + "\n")
        pre_lean = Path(tf.name)
    cp_pre = subprocess.run(["lean", str(pre_lean)], capture_output=True, text=True, timeout=60)
    pre_lean.unlink(missing_ok=True)
    pre_warn = count_lean_compiler_warnings((cp_pre.stdout or "") + (cp_pre.stderr or ""))
    assert cp_pre.returncode == 0 and pre_warn == 0, f"AD2 clean prelude failed rc={cp_pre.returncode} warn={pre_warn}"
    print(f"  [AD2-Vault] Cold-reopened & cleaned 75 lemmas (upgraded={upgraded_rows}, 0 errors, 0 warnings)!", flush=True)

    pure_grind_ablation: Dict[str, bool] = {}
    for th in AD2_THEOREMS:
        ed = th.get("extra_def") or th.get("fallback_def", "")
        ok_g, _, _ = verify_lean4_error_focused(prelude_lemmas, ed, th["signature"], th["name"], f"{th['signature']} := by\n  grind")
        pure_grind_ablation[th["id"]] = ok_g
    assert all(not v for v in pure_grind_ablation.values()), f"Pure grind must be 0/3: {pure_grind_ablation}"
    print("  [AD2-PreCheck OK] Pure `by grind` = 0/3 on all 3 AD2 BST targets!", flush=True)

    # 3. Pre-Check AD3: EFBL-SR Stage-I/II In-Box Diagnostics + Poly3 + EFBL-Linear Ablation
    print("\n=== [Pre-Check AD3] EFBL-SR Stage-I/II In-Box Diagnostics + Poly3 & EFBL-Linear Ablations ===", flush=True)
    ad3_ctx: List[Dict[str, Any]] = []
    for meta in AD3_LAWS_META:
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
        efbl_diag, efbl_lin = _efbl_stage12_inbox_diagnostics_and_linear_baseline(
            x_tr, y_tr, z_tr, vx_tr, vy_tr, vz_tr, ax_tr, ay_tr, az_tr,
            x_te, y_te, z_te, vx_te, vy_te, vz_te, ax_te, ay_te, az_te,
        )
        poly3 = fit_poly3_3d_baseline(x_tr, y_tr, z_tr, vx_tr, vy_tr, vz_tr, ax_tr, ay_tr, az_tr, x_te, y_te, z_te, vx_te, vy_te, vz_te, ax_te, ay_te, az_te)
        print(
            f"  [AD3-Pre] {meta['law_id']:44s} | cold={str(meta['is_cold_unseen']):5s} | "
            f"Poly3={poly3['ood_vector_r2']:+.4f} | EFBL-Lin={efbl_lin['ood_vector_r2']:+.5f} (pass={efbl_lin['passed']}) | "
            f"best_env={efbl_diag['stage2_best_inbox_envelope']}",
            flush=True,
        )
        ad3_ctx.append({
            **meta,
            "x_tr": x_tr, "y_tr": y_tr, "z_tr": z_tr, "vx_tr": vx_tr, "vy_tr": vy_tr, "vz_tr": vz_tr,
            "ax_tr": ax_tr, "ay_tr": ay_tr, "az_tr": az_tr,
            "x_te": x_te, "y_te": y_te, "z_te": z_te, "vx_te": vx_te, "vy_te": vy_te, "vz_te": vz_te,
            "ax_te": ax_te, "ay_te": ay_te, "az_te": az_te,
            "ax_stat_te": ax_stat_te, "ay_stat_te": ay_stat_te, "az_stat_te": az_stat_te,
            "diag": diag, "efbl_diag": efbl_diag, "efbl_linear_baseline": efbl_lin, "poly3": poly3,
            "proposals": {}, "fitted_pool": [], "r2_executed_by": [], "call_telemetry": {},
        })

    orch = AtlasV3Orchestrator(
        port=18085, vram_limit_gib=11.0, reasoning_budget=2800,
        lossless_turbo=True, low_ram_mode=True, ram_warn_gib=25.5, milestone_tag="ad",
    )
    ad1_vlm_votes: Dict[str, Dict[str, Any]] = {sc["scene_id"]: {} for sc in AD1_PICAT_ACHROMATIC_SCENES}
    ad2_results: List[Dict[str, Any]] = []
    ad2_verified_sublemmas: List[str] = []

    try:
        # Strictly monomial-free EFBL-SR guided prompt (reports ONLY in-box Stage-I/II diagnostics!)
        sys_phys_ad3 = (
            "You are a theoretical physicist executing Equivariant Fiber-Bundle Law-Discovery (EFBL-SR) "
            "to recover an unknown coupled 3D vector acceleration law a = (ax, ay, az) from strictly in-box measurements. "
            "Allowed variables: x, y, z, vx, vy, vz, r (where r = sqrt(x**2 + y**2 + z**2)). "
            "Allowed functions: +, -, *, /, **, sqrt, exp, sin, cos, tanh, abs. "
            "NEVER hardcode numeric float constants — represent ALL continuous physical constants strictly "
            "using up to 8 free scalar parameters `c0..c7` (only integer constants like 1 or 2 are allowed). "
            "EFBL-SR PRINCIPLE: Factorize the field as `(velocity gauge D_sym*v + A_skew*v) + Phi(r) * T_spatial(x,y,z)`, "
            "using the in-box Stage-I velocity gauge and Stage-II 1D radial envelope BIC screen to guide Phi(r), "
            "and synthesizing compact shared-parameter spatial terms `T_spatial` so EVERY spatial term is screened by Phi(r). "
            "Output ONLY a JSON list of 4 diverse objects: [{\"ax\": \"...\", \"ay\": \"...\", \"az\": \"...\"}, ...]."
        )

        def _make_ad3_u1(ctx: Dict[str, Any]) -> str:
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
                f"Strictly IN-BOX EFBL-SR Stage-I/II Fiber Diagnostics:\n{json.dumps(ctx['efbl_diag'], indent=2)}\n\n"
                "Sample 3D measurements (sorted by radius r):\n" + "\n".join(lines) + "\n\n"
                "Propose 4 diverse compact analytical 3D vector force laws `{\"ax\": \"...\", \"ay\": \"...\", \"az\": \"...\"}` "
                "using ONLY free parameters `c0..c7` (no hardcoded floats). Output ONLY a JSON list of 4 objects."
            )

        def _run_ad3_for_lab(chart_name: str, lab_tag: str):
            for ctx in ad3_ctx:
                u1 = _make_ad3_u1(ctx)
                r1_raw, r1_th, r1_dt = orch.generate_text(chart_name, sys_phys_ad3, u1, max_tokens=5400, temperature=0.2, enable_thinking=True)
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
                        ctx["ax_tr"], ctx["ay_tr"], ctx["az_tr"], ctx["diag"], safety, f"ad3_{lab_tag}_{ctx['law_id']}_r1_{ci}",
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
                        f"Stage-II best in-box envelope was `{ctx['efbl_diag']['stage2_best_inbox_envelope']}`.\n"
                        "Strictly IN-BOX training residuals:\n" + "\n".join(rlines) + "\n\n"
                        "Propose 4 IMPROVED compact analytical 3D vector force laws `{\"ax\": \"...\", \"ay\": \"...\", \"az\": \"...\"}` "
                        "using ONLY free parameters `c0..c7` (no hardcoded floats; match every residual component cleanly and keep all spatial terms screened by Phi(r)). "
                        "Output ONLY a JSON list of 4 objects."
                    )
                    r2_raw, r2_th, r2_dt = orch.generate_text(chart_name, sys_phys_ad3, u2, max_tokens=5400, temperature=0.25, enable_thinking=True)
                    c2 = parse_3d_law_candidates(r2_raw)
                    ctx["proposals"][f"{lab_tag}_r2"] = c2
                    ctx["call_telemetry"][f"{lab_tag}_r2"] = {
                        "fallback_used": orch.last_call_fallback, "reasoning_chars": len(r2_th),
                        "raw_preview": r2_raw[:240], "latency_s": round(r2_dt, 2),
                    }
                    for ci, cand in enumerate(c2):
                        fr = fit_3d_vector_symbolic_26ray(
                            cand, ctx["x_tr"], ctx["y_tr"], ctx["z_tr"], ctx["vx_tr"], ctx["vy_tr"], ctx["vz_tr"],
                            ctx["ax_tr"], ctx["ay_tr"], ctx["az_tr"], ctx["diag"], safety, f"ad3_{lab_tag}_{ctx['law_id']}_r2_{ci}",
                        )
                        if fr is not None:
                            fr["source"] = f"{lab_tag}_r2"
                            ctx["fitted_pool"].append(fr)
                print(
                    f"  [AD3-{lab_tag}] {ctx['law_id']:44s} | R1={len(c1)} (fb={ctx['call_telemetry'][f'{lab_tag}_r1']['fallback_used']}) | "
                    f"R2={len(ctx['proposals'].get(f'{lab_tag}_r2', []))} (fb={ctx['call_telemetry'].get(f'{lab_tag}_r2', {}).get('fallback_used', None)})",
                    flush=True,
                )

        # ======================================================================
        # PIN 1: Google Gemma-4-26B-A4B (Text-Only) -> AD3 EFBL-SR 3-Law Physics
        # ======================================================================
        print("\n=== [PIN 1: Gemma-4-26B-A4B TEXT] AD3 EFBL-SR 3-Law 3D Physics (R1+R2) ===", flush=True)
        _run_ad3_for_lab("gemma4_26b_a4b", "gemma4")
        safety.sync_orchestrator(orch)

        # ======================================================================
        # PIN 2: Google Gemma-4-26B-A4B (Vision) -> AD1 Minimal-Prompt Achromatic SoM
        # ======================================================================
        print("\n=== [PIN 2: Gemma-4-26B-A4B VISION] AD1 PICAT Achromatic Minimal-Prompt (`整理积木`) ===", flush=True)
        # TRUE minimal prompt (ZERO color/material/tone hints! Closes Audit #29 P1-4!)
        sys_ad1_vlm = (
            "You are a 3D robotic tabletop manipulation planner inspecting a labeled overhead image. "
            "Each numbered circle marks either a movable slender block (`bar_ids`) or a wider target tray (`pad_ids`). "
            "Inspect the visual appearance of every numbered object directly in the image and decide how to fulfill the user's instruction. "
            "Output ONLY valid JSON: {\"plan\": [{\"pick_id\": <bar_id>, \"place_id\": <pad_id>}, ...]} containing all 3 pairs."
        )
        for sc in AD1_PICAT_ACHROMATIC_SCENES:
            sid = sc["scene_id"]
            cands = ad1_som[sid]["candidates"]
            bar_ids = [c["id"] for c in cands if c["geom_shape"] == "bar"]
            pad_ids = [c["id"] for c in cands if c["geom_shape"] == "pad"]
            up = (
                f"User instruction: `{sc['user_prompt']}`.\n"
                f"Pure-RGB 3D stereo detector found bar_ids={bar_ids} and pad_ids={pad_ids}.\n"
                "Output ONLY the JSON object pairing each bar_id with its target pad_id."
            )
            raw_g, th_g, dt_g = orch.generate_vision(
                "gemma4_26b_a4b", str(ad1_som[sid]["png"]),
                user_prompt=up, system_prompt=sys_ad1_vlm,
                max_tokens=3600, enable_thinking=True,
            )
            plan_g = parse_bar_plan(raw_g)
            ad1_vlm_votes[sid]["gemma4"] = {
                "plan": plan_g, "fallback_used": orch.last_call_fallback,
                "reasoning_chars": len(th_g), "raw_preview": raw_g[:220], "latency_s": round(dt_g, 2),
            }
            print(f"  [AD1-Gemma4] {sid} | plan={plan_g} | fb={orch.last_call_fallback} | {dt_g:.1f}s", flush=True)
        safety.sync_orchestrator(orch)

        # ======================================================================
        # PIN 3: Alibaba Qwen4-35B-A3B (Text-Only, 16L Zero-OOM) -> AD2 BST + AD3
        # ======================================================================
        print("\n=== [PIN 3: Qwen4-35B-A3B TEXT (16L Zero-OOM)] AD2 BST Invariants + AD3 EFBL-SR ===", flush=True)
        bst_in_vault = False
        for th in AD2_THEOREMS:
            focused_ctx = _extract_focused_bst_context(prelude_lemmas)
            ed_cur = th["extra_def"]
            if not ed_cur and th.get("fallback_def") and not bst_in_vault:
                ed_cur = th["fallback_def"]
            if bst_in_vault and "inductive BST" in ed_cur:
                ed_cur = ""
            extra_block = (f"\n\n-- New definitions for this theorem (already prepended, do NOT redeclare):\n{ed_cur}\n" if ed_cur else "")
            u_conj = (
                "Relevant BST definitions & proved lemmas ALREADY in scope (do NOT redeclare):\n"
                f"{focused_ctx}{extra_block}\n\n"
                f"Target theorem to prove:\n{th['signature']}\n\n"
                "Propose 1–2 concise non-trivial auxiliary helper lemmas in zero-import Lean 4.36.0 Core "
                "(or `[]` if none needed; omit `:= by` from signatures). Output ONLY the JSON list."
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
                u_sub = (
                    "Relevant BST definitions & proved lemmas ALREADY in scope:\n"
                    f"{_extract_focused_bst_context(prelude_lemmas)}{extra_block}\n\n"
                    f"Prove this auxiliary lemma cleanly in zero-import Lean 4.36.0 Core "
                    f"(avoid deprecated `if_pos`/`if_neg` — use `split` or `simp only [h, ↓reduceIte]`):\n{ssig}"
                )
                sub_err = ""
                for att in range(1, 3):
                    p_sub = u_sub if att == 1 else f"{u_sub}\n\nPrevious Lean 4.36.0 compiler error:\n{sub_err}\nFix the proof cleanly."
                    raw_s, _, _ = orch.generate_text("qwen4_35b_a3b", SYS_LEAN_NEUTRAL_X2, p_sub, max_tokens=4200, temperature=0.15, enable_thinking=True)
                    code_s = extract_lean_code(raw_s)
                    ok_s, msg_s, ax_s = verify_lean4_error_focused(prelude_lemmas, ed_cur, ssig, sn, code_s)
                    safety.record_sandbox(VerificationResult(ok_s, int(ok_s), 1, msg_s, "" if ok_s else "LeanError", msg_s, 1.0, code_s), f"ad2_sub_{sn}_att{att}")
                    if ok_s:
                        save_code = f"{ed_cur}\n\n{code_s}" if (ed_cur and not bst_in_vault) else code_s
                        if ed_cur and "inductive BST" in save_code:
                            bst_in_vault = True
                            ed_cur = ""
                            extra_block = ""
                        save_lean_lemma(ad2_vault_path, sn, f"ad2_conjectured_for_{th['id']}", save_code, ax_s)
                        prelude_lemmas.append(save_code)
                        ad2_verified_sublemmas.append(sn)
                        verified_subs_here.append({"name": sn, "axioms": ax_s, "attempt": att})
                        print(f"  [AD2-SubLemma PROVED] {sn} (att={att}, axioms={ax_s})", flush=True)
                        break
                    sub_err = msg_s

            focused_ctx_main = _extract_focused_bst_context(prelude_lemmas)
            u_main = (
                "Relevant BST definitions & proved lemmas ALREADY in scope (do NOT redeclare):\n"
                f"{focused_ctx_main}{extra_block}\n\n"
                f"Prove the following theorem in zero-import Lean 4.36.0 Core "
                f"(avoid deprecated `if_pos`/`if_neg` — use `split` or `simp only [h, ↓reduceIte]`):\n{th['signature']}"
            )
            proved_m = False
            axioms_m: List[str] = []
            att_log: List[Dict[str, Any]] = []
            last_err = ""
            for att in range(1, 5):
                p_m = u_main if att == 1 else f"{u_main}\n\nPrevious Lean 4.36.0 compiler error:\n{last_err}\nFix the proof carefully."
                raw_m, th_m, dt_m = orch.generate_text(
                    "qwen4_35b_a3b", SYS_LEAN_NEUTRAL_X2, p_m,
                    max_tokens=5000, temperature=0.15 if att <= 2 else 0.28, enable_thinking=True,
                )
                code_m = extract_lean_code(raw_m)
                ok_m, msg_m, ax_m = verify_lean4_error_focused(prelude_lemmas, ed_cur, th["signature"], th["name"], code_m)
                safety.record_sandbox(VerificationResult(ok_m, int(ok_m), 1, msg_m, "" if ok_m else "LeanError", msg_m, dt_m * 1000.0, code_m), f"ad2_{th['id']}_att{att}")
                att_log.append({
                    "attempt": att, "ok": ok_m, "fallback_used": orch.last_call_fallback,
                    "reasoning_chars": len(th_m), "latency_s": round(dt_m, 2), "msg": msg_m[:240],
                })
                if ok_m:
                    proved_m = True
                    axioms_m = ax_m
                    save_code = f"{ed_cur}\n\n{code_m}" if (ed_cur and not bst_in_vault) else code_m
                    if ed_cur and "inductive BST" in save_code:
                        bst_in_vault = True
                    save_lean_lemma(ad2_vault_path, th["name"], th["id"], save_code, ax_m)
                    prelude_lemmas.append(save_code)
                    print(f"  [AD2 PROVED!] {th['name']} (att={att}, axioms={ax_m}, fb={orch.last_call_fallback}, {dt_m:.1f}s)", flush=True)
                    break
                last_err = msg_m
                print(f"  [AD2 att={att} fail] {th['name']} (fb={orch.last_call_fallback}, {dt_m:.1f}s): {msg_m[:120]}", flush=True)
            ad2_results.append({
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

        _run_ad3_for_lab("qwen4_35b_a3b", "qwen4")
        safety.sync_orchestrator(orch)

        # ======================================================================
        # PIN 4: Alibaba Qwen4-35B-A3B (Vision, 15L GPU) -> AD1 Consensus
        # ======================================================================
        print("\n=== [PIN 4: Qwen4-35B-A3B VISION (15L GPU)] AD1 PICAT Achromatic Consensus ===", flush=True)
        for sc in AD1_PICAT_ACHROMATIC_SCENES:
            sid = sc["scene_id"]
            cands = ad1_som[sid]["candidates"]
            bar_ids = [c["id"] for c in cands if c["geom_shape"] == "bar"]
            pad_ids = [c["id"] for c in cands if c["geom_shape"] == "pad"]
            up = (
                f"User instruction: `{sc['user_prompt']}`.\n"
                f"Pure-RGB 3D stereo detector found bar_ids={bar_ids} and pad_ids={pad_ids}.\n"
                "Output ONLY the JSON object pairing each bar_id with its target pad_id."
            )
            raw_q, th_q, dt_q = orch.generate_vision(
                "qwen4_35b_a3b", str(ad1_som[sid]["png"]),
                user_prompt=up, system_prompt=sys_ad1_vlm,
                max_tokens=3600, enable_thinking=True,
            )
            plan_q = parse_bar_plan(raw_q)
            ad1_vlm_votes[sid]["qwen4"] = {
                "plan": plan_q, "fallback_used": orch.last_call_fallback,
                "reasoning_chars": len(th_q), "raw_preview": raw_q[:220], "latency_s": round(dt_q, 2),
            }
            print(f"  [AD1-Qwen4] {sid} | plan={plan_q} | fb={orch.last_call_fallback} | {dt_q:.1f}s", flush=True)
        safety.sync_orchestrator(orch)
    finally:
        orch.evict()

    # ==========================================================================
    # POST-EVICTION CPU EXECUTION (3-Worker Zero-Torch Pool)
    # ==========================================================================
    r_pre_cpu, r_tot = query_system_ram_gib()
    print(f"\n=== [POST-EVICTION CPU] System RAM={r_pre_cpu:.2f}/{r_tot:.2f} GiB | AD1 + AD2 Vault + AD3 MDL ===", flush=True)

    ad1_tasks, ad1_scene_meta = [], []
    for idx, sc in enumerate(AD1_PICAT_ACHROMATIC_SCENES):
        sid = sc["scene_id"]
        pg = ad1_vlm_votes[sid]["gemma4"]["plan"]
        pq = ad1_vlm_votes[sid]["qwen4"]["plan"]
        sem_agree = bool(pg is not None and pq is not None and set(pg) == set(pq) and len(set(pg)) == 3)
        ad1_scene_meta.append((idx, sc, sem_agree, pg, pq))
        if sem_agree:
            for tag, uy, uc in [("no_yaw_baseline", False, True), ("yaw_no_cbf_baseline", True, False), ("full_4dof_yaw_cbf", True, True)]:
                mp4_p = scenes_dir / f"{sid}_{tag}_vlm.mp4"
                ad1_tasks.append((sid, tag, (sc, ad1_som[sid]["candidates"], pq, uy, uc, 18600 + idx, str(mp4_p))))

    ad1_exec_map: Dict[Tuple[str, str], Dict[str, Any]] = {}
    if ad1_tasks:
        with ProcessPoolExecutor(max_workers=3) as ex:
            futs = [(sid, tag, ex.submit(_ad1_worker, arg)) for sid, tag, arg in ad1_tasks]
            for sid, tag, f in futs:
                ad1_exec_map[(sid, tag)] = f.result()

    ad1_results = []
    for idx, sc, sem_agree, pg, pq in ad1_scene_meta:
        sid = sc["scene_id"]
        entry: Dict[str, Any] = {
            "scene_id": sid,
            "vlm_semantic_consensus": sem_agree,
            "vlm_votes": ad1_vlm_votes[sid],
            "som_png": str(ad1_som[sid]["png"]),
            "picat_pre_scan_audit": ad1_som[sid]["picat_audit"],
        }
        if sem_agree:
            entry["no_yaw_baseline"] = ad1_exec_map[(sid, "no_yaw_baseline")]
            entry["yaw_no_cbf_baseline"] = ad1_exec_map[(sid, "yaw_no_cbf_baseline")]
            entry["full_4dof_yaw_cbf"] = ad1_exec_map[(sid, "full_4dof_yaw_cbf")]
            rf = entry["full_4dof_yaw_cbf"]
            print(
                f"  [AD1] {sid} | agree={sem_agree} | no_yaw={entry['no_yaw_baseline']['success']} | "
                f"yaw_no_cbf={entry['yaw_no_cbf_baseline']['success']} (haz={entry['yaw_no_cbf_baseline']['hazard_contact_steps']}, max_err={entry['yaw_no_cbf_baseline']['vis_haz_max_valid_err_mm']}mm) | "
                f"full={rf['success']} (haz={rf['hazard_contact_steps']}, clr={rf['exact_min_hazard_clearance_mm']}mm, fyaw={rf['final_yaw_errs_deg']}, td={rf['td_confirmed_rate_pct']}%, max_err={rf['vis_haz_max_valid_err_mm']}mm)",
                flush=True,
            )
        else:
            print(f"  [AD1] {sid} | GATED-BLOCKED (Gemma4={pg} vs Qwen4={pq})", flush=True)
        ad1_results.append(entry)

    # AD2 Final Vault Compile Check
    final_vault_rows = load_lean_vault_cold(ad2_vault_path)
    with tempfile.NamedTemporaryFile("w", suffix=".lean", delete=False, encoding="utf-8") as tf:
        tf.write("\n\n".join(r["lean_code"] for r in final_vault_rows) + "\n")
        fin_lean = Path(tf.name)
    cp_fin = subprocess.run(["lean", str(fin_lean)], capture_output=True, text=True, timeout=60)
    fin_lean.unlink(missing_ok=True)
    fin_out = (cp_fin.stdout or "") + (cp_fin.stderr or "")
    fin_warn = count_lean_compiler_warnings(fin_out)
    assert cp_fin.returncode == 0, f"Final AD2 vault compile failed:\n{fin_out[:600]}"
    print(f"  [AD2-FinalVault] {len(final_vault_rows)}/{len(final_vault_rows)} single-file compiled (rc=0, warnings={fin_warn})!", flush=True)

    # AD3 In-Box Parameter-Tying MDL Consolidation + Blind OOD Evaluation
    ad3_results = []
    for ctx in ad3_ctx:
        pool = list(ctx["fitted_pool"])
        for pi_idx, cand in enumerate(sorted(pool, key=lambda d: d["asym_mdl"])[:4]):
            co = consolidate_3d_vector_symbolic_inbox_mdl(
                cand, ctx["x_tr"], ctx["y_tr"], ctx["z_tr"], ctx["vx_tr"], ctx["vy_tr"], ctx["vz_tr"],
                ctx["ax_tr"], ctx["ay_tr"], ctx["az_tr"], ctx["diag"], safety, f"ad3_consol_{ctx['law_id']}_{pi_idx}",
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

            canon = check_strict_parsimonious_canonical_3d(winner, joint_r2, static_r2, ctx["n_true_params"], ctx["true_vel_jac"]) if ctx["is_rational"] else {
                "exact_parsimonious_canonical": bool(joint_r2 >= 0.999 and static_r2 >= 0.999 and len(winner["params"]) <= ctx["n_true_params"] and "exp" in winner["ax"]),
                "superset_rational_recovery": False,
                "superset_yukawa_recovery": bool(joint_r2 >= 0.999 and static_r2 >= 0.999 and "exp" in winner["ax"]),
                "n_params": len(winner["params"]), "n_true_params": ctx["n_true_params"],
            }
            w_out = {k: v for k, v in winner.items() if k != "predict"}
            passed = bool(joint_r2 >= 0.985 and static_r2 >= 0.980)
        else:
            joint_r2, static_r2, canon, w_out, passed = -999.0, -999.0, {}, None, False

        blowup_pool_cnt = sum(1 for c in pool if c.get("blowup_penalized", 0))
        print(
            f"  [AD3] {ctx['law_id']:44s} | cold={str(ctx['is_cold_unseen']):5s} | Poly3={ctx['poly3']['ood_vector_r2']:+.4f} | "
            f"EFBL-Lin={ctx['efbl_linear_baseline']['ood_vector_r2']:+.5f} -> EFBL+LLM={joint_r2:+.5f} (static={static_r2:+.5f}, "
            f"pass={passed}, Parsim={canon.get('exact_parsimonious_canonical', False)}, n_p={canon.get('n_params', -1)}/{ctx['n_true_params']}, "
            f"src={w_out.get('source') if w_out else None}, pool_blowup={blowup_pool_cnt})",
            flush=True,
        )
        ad3_results.append({
            "law_id": ctx["law_id"],
            "is_cold_unseen": ctx["is_cold_unseen"],
            "true_formula": ctx["true_formula"],
            "n_true_params": ctx["n_true_params"],
            "in_box_diagnostics": ctx["diag"],
            "efbl_stage12_diagnostics": ctx["efbl_diag"],
            "efbl_linear_baseline": ctx["efbl_linear_baseline"],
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
        "milestone": "Milestone_AD_PICAT_Achromatic3DProminence_BSTLean4_EFBL3D",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": elapsed_s,
        "parent_torch_imported": bool("torch" in sys.modules),
        "post_cpu_system_ram_GiB": r_end,
        "hardware_telemetry": hw,
        "safety_audit": safety.summary(),
        "phase_ad1_picat_achromatic_stereo3d": {
            "backlash_unit_test": backlash_ut,
            "vlm_consensus_count": sum(1 for r in ad1_results if r["vlm_semantic_consensus"]),
            "no_yaw_pass_count": sum(1 for r in ad1_results if r.get("no_yaw_baseline", {}).get("success")),
            "yaw_no_cbf_pass_count": sum(1 for r in ad1_results if r.get("yaw_no_cbf_baseline", {}).get("success")),
            "full_pass_count": sum(1 for r in ad1_results if r.get("full_4dof_yaw_cbf", {}).get("success")),
            "total_scenes": len(AD1_PICAT_ACHROMATIC_SCENES),
            "scenes": ad1_results,
        },
        "phase_ad2_bst_lean4": {
            "pure_by_grind_ablation": pure_grind_ablation,
            "ac2_warning_rows_upgraded": upgraded_rows,
            "prelude_vault_count": 75,
            "prelude_vault_warnings": pre_warn,
            "main_proved_count": sum(1 for r in ad2_results if r["proved"]),
            "main_total": len(AD2_THEOREMS),
            "verified_sublemmas": ad2_verified_sublemmas,
            "final_vault_path": str(ad2_vault_path),
            "final_vault_count": len(final_vault_rows),
            "final_vault_lean_warnings": fin_warn,
            "theorems": ad2_results,
        },
        "phase_ad3_efbl_neurosymbolic_3d_physics": {
            "prompt_tier": "efbl_stage12_inbox_guided_monomial_free",
            "poly3_pass_count": sum(1 for r in ad3_results if r["poly3_baseline"]["passed"]),
            "efbl_linear_only_pass_count": sum(1 for r in ad3_results if r["efbl_linear_baseline"]["passed"]),
            "efbl_neurosymbolic_llm_pass_count": sum(1 for r in ad3_results if r["passed_ood"]),
            "exact_parsimonious_canonical_count": sum(1 for r in ad3_results if r["canonical_check"].get("exact_parsimonious_canonical")),
            "total_laws": len(AD3_LAWS_META),
            "laws": ad3_results,
        },
    }
    rep_path = out_dir / "tier3_milestone_ad_picat_bst_efbl3d_report.json"
    rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== [MILESTONE AD COMPLETE] {elapsed_s:.2f}s | Peak VRAM={hw['global_peak_nvidia_smi_vram_GiB']:.4f} GiB | CUDA_OOM={hw['cuda_oom_recoveries']} | Peak RAM={hw['global_peak_system_ram_GiB']:.2f}/{hw['system_ram_total_GiB']:.2f} GiB | parent_torch={report['parent_torch_imported']} ===", flush=True)
    print(f"Report saved -> {rep_path}", flush=True)


if __name__ == "__main__":
    main()
