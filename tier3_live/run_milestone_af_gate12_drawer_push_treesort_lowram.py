#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
G-FORT-Sigma MILESTONE AF (GATE 1 + GATE 2 EMBODIED BREAKTHROUGH + PIN-3 RAM TRIM +
TREE-SORT `bstToList` LEAN 4.36.0 CORE + BRAND-NEW COLD 3D CUBIC & GAUSSIAN EFBL-SR!):
====================================================================================================
Directly advances `EMBODIED_AGI_GOAL_MASTER_ROADMAP.md` Gate 1 (Non-Prehensile & Articulated-Object
Manipulation, abolishing the single hardcoded pick-and-place FSM!) + Gate 2 (Active Galileo Micro-Probe
inferring unknown stiction/friction online with ZERO industrial F/T sensors!), PLUS closes Audit #31's
`P1-1 [HIGH]` Pin-3 RAM pressure (`ctx=6144`, `cram=128`, `-b 1024 -ub 512`, `17L` Qwen4 txt offload,
per-call `peak_ram_context` logging) and `P1-3` (true per-link joint-space Jacobian `J_near(q)` WB-CBF):

  - Phase AF1 (`embodied_3d_nonprehensile_drawer_active_probe.py`):
      * Real 5-DOF Articulated Serial-Link Arm with Hard Joint Limits (`limited="true"`), `armature`,
        `frictionloss`, `condim="4" cone="elliptic"`, `dq`-coupled inertial gear backlash, `20ms+10ms`
        bidirectional delay, Smith-predictor lead damping, unknown cable-harness torque, continuous OU
        buffeting, CMOS noise + flicker, `0.000%` clipping, and per-link Jacobian `WB-CBF + JL-CBF`.
      * Cross-lab VLM (`Gemma-4-26B x Qwen4-35B`) dispatches BOTH manipulation skill & target IDs under
        TRUE minimal prompts (`"打开抽屉"` / `"把宽方块推进目标区"`):
          1. `af1_01_articulated_drawer_active_probe`: 1-DOF prismatic sliding drawer (`frictionloss=9.5 N`)
          2. `af1_02_nonprehensile_wide_puck_push_probe`: ungraspable `118x118 mm` puck (> `88 mm` max jaw!)
  - Phase AF2 (`0`-Warning `83/83` Cleanup + First Tree-Sort `bstToList` Cross-Structure Verification):
      * Cleans AE2's 3 warnings inside `bstMem_insert` -> `AF-83 = 0` warnings baseline!
      * Proves `myLen_bstToList`, `myMem_bstToList`, and `myMem_of_bstAll` (`Pure by grind = 0/3`).
  - Phase AF3 (Joint-`Jv` EFBL-SR + Asymptotic 26-Ray Guard across 3 Envelopes, 2 Brand-New Cold Laws!):
      1. Carry-over `open_phys_3d_cold_screened_dipole_helix` (`exp(-0.40*r)`)
      2. BRAND-NEW Cold Unseen `open_phys_3d_cold_cubic_screened_swirl` (`1/(1 + 0.35*r**3)`)
      3. BRAND-NEW Cold Unseen `open_phys_3d_cold_gaussian_quadrupole_gyro` (`exp(-0.35*r**2)`)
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
from tier3_live.embodied_3d_articulated_link_joint_limits import verify_articulated_fk_ik_consistency
from tier3_live.embodied_3d_nonprehensile_drawer_active_probe import (
    AF1_SCENES,
    _af1_worker,
    render_af1_pre_scan,
)
from tier3_live.embodied_3d_unclipped_dark_checker_inertial_backlash import verify_inertial_backlash_unit_test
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
    parse_sublemma_json,
    save_lean_lemma,
    verify_lean4_error_focused,
)

# HARD ZERO-TORCH ASSERTION!
assert "torch" not in sys.modules, "Milestone AF parent runner MUST NOT import torch!"


def parse_af1_skill_plan(raw: str) -> Optional[Dict[str, Any]]:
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
    if not isinstance(obj, dict):
        return None
    sk = str(obj.get("skill", "")).strip()
    if sk not in ("articulated_drawer_pull", "nonprehensile_push_wide_puck"):
        return None
    if obj.get("object_id") is None:
        return None
    try:
        oid = int(obj["object_id"])
    except Exception:
        return None
    tid = None
    if obj.get("target_id") is not None:
        try:
            tid = int(obj["target_id"])
        except Exception:
            tid = None
    return {"skill": sk, "object_id": oid, "target_id": tid}


# ==============================================================================
# AF2: ZERO-WARNING 83-VAULT CLEANUP + TREE-SORT `bstToList` VERIFICATION
# ==============================================================================
BST_TO_LIST_DEF = (
    "def bstToList : BST -> List Nat\n"
    "  | BST.empty => []\n"
    "  | BST.node l v r => myApp (bstToList l) (v :: bstToList r)"
)

AF2_THEOREMS: List[Dict[str, str]] = [
    {
        "id": "af2_01_myLen_bstToList",
        "name": "myLen_bstToList",
        "extra_def": BST_TO_LIST_DEF,
        "signature": "theorem myLen_bstToList (t : BST) : myLen (bstToList t) = bstSize t",
    },
    {
        "id": "af2_02_myMem_bstToList",
        "name": "myMem_bstToList",
        "extra_def": "",
        "fallback_def": BST_TO_LIST_DEF,
        "signature": "theorem myMem_bstToList (a : Nat) (t : BST) : myMem a (bstToList t) <-> bstMem a t",
    },
    {
        "id": "af2_03_myMem_of_bstAll",
        "name": "myMem_of_bstAll",
        "extra_def": "",
        "signature": "theorem myMem_of_bstAll (P : Nat -> Prop) (t : BST) (ht : bstAll P t) (a : Nat) (ha : bstMem a t) : P a",
    },
]


def _upgrade_ae2_warnings_in_vault(db_path: Path) -> int:
    """Clean AE2's 3 harmless warnings inside `bstMem_insert` (if_pos, if_neg, unused false_or)."""
    con = sqlite3.connect(str(db_path))
    row = con.execute("SELECT lean_code FROM lean4_lemmas WHERE lemma_name = ?", ("bstMem_insert",)).fetchone()
    updated = 0
    if row is not None:
        old_c = row[0]
        new_c = (
            old_c.replace("simp [bstMem, insertBST, or_false, false_or]", "simp [bstMem, insertBST]")
            .replace("rw [insertBST, if_pos h]", "simp only [insertBST, h, ↓reduceIte]")
            .replace("rw [insertBST, if_neg h]", "simp only [insertBST, h, ↓reduceIte]")
        )
        if new_c != old_c:
            con.execute("UPDATE lean4_lemmas SET lean_code = ? WHERE lemma_name = ?", (new_c, "bstMem_insert"))
            con.commit()
            updated = 1
    con.close()
    return updated


def _extract_focused_bst_list_context(prelude_lemmas: List[str]) -> str:
    kws = ("BST", "insertBST", "bstMem", "bstAll", "isBST", "bstSize", "bstToList", "myLen", "myApp", "myMem")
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
# AF3: JOINT-`Jv` EFBL-SR ACROSS 3 ENVELOPES (2 BRAND-NEW COLD UNSEEN 3D LAWS!)
# ==============================================================================
def _af3_law1_screened_dipole_helix(x, y, z, vx, vy, vz):
    r = np.sqrt(x ** 2 + y ** 2 + z ** 2)
    env = np.exp(-0.40 * r)
    ax = (-3.1 * x + 1.1 * y * z) * env + 0.85 * vy - 0.25 * vx
    ay = (-3.1 * y - 1.1 * x * z) * env - 0.85 * vx - 0.25 * vy
    az = (-1.9 * z + 0.9 * (x ** 2 - y ** 2)) * env - 0.25 * vz
    return ax, ay, az


def _af3_law2_cold_cubic_screened_swirl(x, y, z, vx, vy, vz):
    """BRAND-NEW COLD UNSEEN 3D LAW (`1/(1 + 0.35*r**3)` cubic radial screening — NEVER tested before in 3D!)."""
    r = np.sqrt(x ** 2 + y ** 2 + z ** 2)
    den = 1.0 + 0.35 * (r ** 3)
    ax = (-3.2 * x + 1.2 * x * y) / den + 0.75 * vz - 0.25 * vx
    ay = (-3.2 * y + 1.2 * (x ** 2 - z ** 2)) / den - 0.25 * vy
    az = (-2.1 * z) / den - 0.75 * vx - 0.25 * vz
    return ax, ay, az


def _af3_law3_cold_gaussian_quadrupole_gyro(x, y, z, vx, vy, vz):
    """BRAND-NEW COLD UNSEEN 3D LAW (`exp(-0.35*r**2)` Gaussian radial screening + helical quadrupole + XY gyro!)."""
    r2 = x ** 2 + y ** 2 + z ** 2
    env = np.exp(-0.35 * r2)
    ax = (-3.5 * x + 1.4 * y * z) * env + 0.90 * vy - 0.22 * vx
    ay = (-3.5 * y - 1.4 * x * z) * env - 0.90 * vx - 0.22 * vy
    az = (-2.4 * z) * env - 0.22 * vz
    return ax, ay, az


AF3_LAWS_META: List[Dict[str, Any]] = [
    {
        "law_id": "open_phys_3d_cold_screened_dipole_helix",
        "is_cold_unseen": False,
        "envelope_kind": "exponential",
        "fn": _af3_law1_screened_dipole_helix,
        "n_true_params": 7,
        "true_vel_jac": [[-0.25, 0.85, 0.0], [-0.85, -0.25, 0.0], [0.0, 0.0, -0.25]],
        "true_formula": {
            "ax": "(-3.1 * x + 1.1 * y * z) * exp(-0.40 * r) + 0.85 * vy - 0.25 * vx",
            "ay": "(-3.1 * y - 1.1 * x * z) * exp(-0.40 * r) - 0.85 * vx - 0.25 * vy",
            "az": "(-1.9 * z + 0.9 * (x^2 - y^2)) * exp(-0.40 * r) - 0.25 * vz",
        },
        "train_seed": 22500,
        "ood_seed": 22900,
    },
    {
        "law_id": "open_phys_3d_cold_cubic_screened_swirl",
        "is_cold_unseen": True,
        "envelope_kind": "rational",
        "fn": _af3_law2_cold_cubic_screened_swirl,
        "n_true_params": 6,
        "true_vel_jac": [[-0.25, 0.0, 0.75], [0.0, -0.25, 0.0], [-0.75, 0.0, -0.25]],
        "true_formula": {
            "ax": "(-3.2 * x + 1.2 * x * y) / (1.0 + 0.35 * r^3) + 0.75 * vz - 0.25 * vx",
            "ay": "(-3.2 * y + 1.2 * (x^2 - z^2)) / (1.0 + 0.35 * r^3) - 0.25 * vy",
            "az": "(-2.1 * z) / (1.0 + 0.35 * r^3) - 0.75 * vx - 0.25 * vz",
        },
        "train_seed": 22501,
        "ood_seed": 22901,
    },
    {
        "law_id": "open_phys_3d_cold_gaussian_quadrupole_gyro",
        "is_cold_unseen": True,
        "envelope_kind": "exponential",
        "fn": _af3_law3_cold_gaussian_quadrupole_gyro,
        "n_true_params": 6,
        "true_vel_jac": [[-0.22, 0.90, 0.0], [-0.90, -0.22, 0.0], [0.0, 0.0, -0.22]],
        "true_formula": {
            "ax": "(-3.5 * x + 1.4 * y * z) * exp(-0.35 * r^2) + 0.90 * vy - 0.22 * vx",
            "ay": "(-3.5 * y - 1.4 * x * z) * exp(-0.35 * r^2) - 0.90 * vx - 0.22 * vy",
            "az": "(-2.4 * z) * exp(-0.35 * r^2) - 0.22 * vz",
        },
        "train_seed": 22502,
        "ood_seed": 22902,
    },
]


def _efbl_joint_stage12_inbox_diagnostics_and_linear_baseline(
    x_tr, y_tr, z_tr, vx_tr, vy_tr, vz_tr, ax_tr, ay_tr, az_tr,
    x_te, y_te, z_te, vx_te, vy_te, vz_te, ax_te, ay_te, az_te,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    Y_tr = np.column_stack([ax_tr, ay_tr, az_tr])
    V_tr = np.column_stack([vx_tr, vy_tr, vz_tr])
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
    env_diag: Dict[str, Any] = {}
    best_deg2_mdl = float("inf")
    best_Jv = np.zeros((3, 3))
    best_lin_mdl = float("inf")
    best_lin_ood = -999.0
    best_lin_name = ""
    best_lin_rmse = 999.0
    n_pts = 3 * len(x_tr)

    for ename, efn in envelopes.items():
        def _res_deg2_joint(c_arr):
            phi = efn(r_tr, float(c_arr[0]))
            A = np.column_stack([X_deg2 * phi[:, None], V_tr])
            W, _, _, _ = np.linalg.lstsq(A, Y_tr, rcond=None)
            return (Y_tr - A @ W).ravel()

        sol2 = least_squares(_res_deg2_joint, [0.40], bounds=(0.02, 8.0), max_nfev=150)
        c2 = float(sol2.x[0])
        phi2 = efn(r_tr, c2)
        A2 = np.column_stack([X_deg2 * phi2[:, None], V_tr])
        W2, _, _, _ = np.linalg.lstsq(A2, Y_tr, rcond=None)
        mse2 = float(np.mean((Y_tr - A2 @ W2) ** 2))
        mdl2 = 0.5 * n_pts * math.log(max(mse2, 1e-12)) + 0.5 * 37.0 * math.log(n_pts)
        env_diag[ename] = {
            "inbox_joint_deg2_rmse": round(math.sqrt(mse2), 5),
            "inbox_joint_deg2_mdl": round(mdl2, 2),
            "inbox_c_est": round(c2, 4),
        }
        if mdl2 < best_deg2_mdl:
            best_deg2_mdl = mdl2
            best_Jv = W2[9:12, :].T.copy()

        def _res_lin_joint(c_arr):
            phi = efn(r_tr, float(c_arr[0]))
            A = np.column_stack([X_lin * phi[:, None], V_tr])
            W, _, _, _ = np.linalg.lstsq(A, Y_tr, rcond=None)
            return (Y_tr - A @ W).ravel()

        sol1 = least_squares(_res_lin_joint, [0.40], bounds=(0.02, 8.0), max_nfev=150)
        c1 = float(sol1.x[0])
        phi1 = efn(r_tr, c1)
        A1 = np.column_stack([X_lin * phi1[:, None], V_tr])
        W1, _, _, _ = np.linalg.lstsq(A1, Y_tr, rcond=None)
        mse1 = float(np.mean((Y_tr - A1 @ W1) ** 2))
        mdl1 = 0.5 * n_pts * math.log(max(mse1, 1e-12)) + 0.5 * 19.0 * math.log(n_pts)
        if mdl1 < best_lin_mdl:
            best_lin_mdl = mdl1
            best_lin_name = ename
            best_lin_rmse = math.sqrt(mse1)
            r_te = np.sqrt(x_te ** 2 + y_te ** 2 + z_te ** 2)
            A_te = np.column_stack([np.column_stack([x_te, y_te, z_te]) * efn(r_te, c1)[:, None], np.column_stack([vx_te, vy_te, vz_te])])
            pred_te = A_te @ W1
            tv = np.column_stack([ax_te, ay_te, az_te]).ravel()
            best_lin_ood = round(1.0 - float(np.sum((tv - pred_te.ravel()) ** 2)) / (float(np.sum((tv - np.mean(tv)) ** 2)) + 1e-12), 5)

    Jv_clean = np.where(np.abs(best_Jv) >= 0.05, best_Jv, 0.0)
    D_sym = 0.5 * (Jv_clean + Jv_clean.T)
    A_skew = 0.5 * (Jv_clean - Jv_clean.T)
    best_env_deg2 = min(env_diag.items(), key=lambda kv: kv[1]["inbox_joint_deg2_mdl"])[0]
    efbl_diag = {
        "stage1_joint_D_sym_diag": [round(float(D_sym[i, i]), 3) for i in range(3)],
        "stage1_joint_A_skew_offdiag": {
            "xy": round(float(A_skew[0, 1]), 3),
            "xz": round(float(A_skew[0, 2]), 3),
            "yz": round(float(A_skew[1, 2]), 3),
        },
        "stage2_joint_inbox_envelope_screen": env_diag,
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
    scenes_dir = ROOT / "tier3_live" / "scenes_af1_nonprehensile_drawer_probe"
    scenes_dir.mkdir(parents=True, exist_ok=True)
    mem_dir = ROOT / "tier3_live" / "memory"
    ae2_vault_path = mem_dir / "l3_milestone_ae_lean4_vault.sqlite"
    af2_vault_path = mem_dir / "l3_milestone_af_lean4_vault.sqlite"
    assert ae2_vault_path.exists(), f"Missing Milestone AE vault: {ae2_vault_path}"

    r0_used, r0_tot = query_system_ram_gib()
    print(f"=== [MILESTONE AF START] System RAM={r0_used:.2f}/{r0_tot:.2f} GiB | parent_torch={'torch' in sys.modules} ===", flush=True)

    # 1. Pre-Check AF1: FK/IK + Backlash + Pure-RGB Pre-Scan
    print("\n=== [Pre-Check AF1] Gate 1+2 Articulated Drawer & Non-Prehensile Wide-Puck Pre-Scan ===", flush=True)
    fk_ut = verify_articulated_fk_ik_consistency()
    assert fk_ut["consistent"], f"FK/IK mismatch: {fk_ut}"
    backlash_ut = verify_inertial_backlash_unit_test()
    assert backlash_ut["load_coast_disengages_zero_force"] and backlash_ut["dq_joint_changes_mesh_force"]
    af1_som: Dict[str, Dict[str, Any]] = {}
    for sc in AF1_SCENES:
        som_png = scenes_dir / f"{sc['scene_id']}_som.png"
        cands, tex_aud = render_af1_pre_scan(sc, som_png)
        assert len(cands) >= 2, f"AF1 blob mismatch: {cands}"
        assert tex_aud["cam_top_table"]["clipped_255_pct"] == 0.0
        assert tex_aud["cam_side_haz"]["clipped_255_pct"] == 0.0
        af1_som[sc["scene_id"]] = {"png": som_png, "candidates": cands, "texture_audit": tex_aud}
        print(
            f"  [AF1-Pre OK] {sc['scene_id']} | blobs={[(c['id'], c['color'], c['est_w_mm']) for c in cands]} | top_clip=0.0% | side_clip=0.0%",
            flush=True,
        )

    # 2. Pre-Check AF2: Clean 83-Lemma Vault (`0` warnings!) + Pure `by grind` = 0/3 on Tree-Sort targets
    print("\n=== [Pre-Check AF2] Cleaning 83-Lemma Vault to 0 Warnings & Pure `by grind` = 0/3 ===", flush=True)
    shutil.copy2(ae2_vault_path, af2_vault_path)
    upgraded_rows = _upgrade_ae2_warnings_in_vault(af2_vault_path)
    prelude_lemmas = [r["lean_code"] for r in load_lean_vault_cold(af2_vault_path)]
    assert len(prelude_lemmas) == 83
    with tempfile.NamedTemporaryFile("w", suffix=".lean", delete=False, encoding="utf-8") as tf:
        tf.write("\n\n".join(prelude_lemmas) + "\n")
        pre_lean = Path(tf.name)
    cp_pre = subprocess.run(["lean", str(pre_lean)], capture_output=True, text=True, timeout=60)
    pre_lean.unlink(missing_ok=True)
    pre_warn = count_lean_compiler_warnings((cp_pre.stdout or "") + (cp_pre.stderr or ""))
    assert cp_pre.returncode == 0 and pre_warn == 0, f"AF2 clean prelude failed rc={cp_pre.returncode} warn={pre_warn}"
    print(f"  [AF2-Vault] Cold-reopened & cleaned 83 lemmas (upgraded={upgraded_rows}, 0 errors, 0 warnings)!", flush=True)

    pure_grind_ablation: Dict[str, bool] = {}
    for th in AF2_THEOREMS:
        ed = th.get("extra_def") or th.get("fallback_def", "")
        ok_g, _, _ = verify_lean4_error_focused(prelude_lemmas, ed, th["signature"], th["name"], f"{th['signature']} := by\n  grind")
        pure_grind_ablation[th["id"]] = ok_g
    assert all(not v for v in pure_grind_ablation.values()), f"Pure grind must be 0/3: {pure_grind_ablation}"
    print("  [AF2-PreCheck OK] Pure `by grind` = 0/3 on all 3 AF2 Tree-Sort targets!", flush=True)

    # 3. Pre-Check AF3: Joint-`Jv` EFBL-SR Stage-I/II Diagnostics + Poly3 & EFBL-Linear Ablations
    print("\n=== [Pre-Check AF3] Joint-`Jv` EFBL-SR Stage-I/II Diagnostics (3 Envelopes, 2 Brand-New Cold!) ===", flush=True)
    af3_ctx: List[Dict[str, Any]] = []
    for meta in AF3_LAWS_META:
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
        efbl_diag, efbl_lin = _efbl_joint_stage12_inbox_diagnostics_and_linear_baseline(
            x_tr, y_tr, z_tr, vx_tr, vy_tr, vz_tr, ax_tr, ay_tr, az_tr,
            x_te, y_te, z_te, vx_te, vy_te, vz_te, ax_te, ay_te, az_te,
        )
        poly3 = fit_poly3_3d_baseline(x_tr, y_tr, z_tr, vx_tr, vy_tr, vz_tr, ax_tr, ay_tr, az_tr, x_te, y_te, z_te, vx_te, vy_te, vz_te, ax_te, ay_te, az_te)
        print(
            f"  [AF3-Pre] {meta['law_id']:44s} | cold={str(meta['is_cold_unseen']):5s} | "
            f"Poly3={poly3['ood_vector_r2']:+.4f} | EFBL-Lin={efbl_lin['ood_vector_r2']:+.5f} (pass={efbl_lin['passed']}) | "
            f"joint_best_env={efbl_diag['stage2_best_inbox_envelope']} | A_skew={efbl_diag['stage1_joint_A_skew_offdiag']}",
            flush=True,
        )
        af3_ctx.append({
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
        lossless_turbo=True, low_ram_mode=True, ram_warn_gib=25.5, milestone_tag="af",
    )
    af1_vlm_votes: Dict[str, Dict[str, Any]] = {sc["scene_id"]: {} for sc in AF1_SCENES}
    af2_results: List[Dict[str, Any]] = []
    af2_verified_sublemmas: List[str] = []

    try:
        sys_phys_af3 = (
            "You are a theoretical physicist executing Joint-Gauge Equivariant Fiber-Bundle Law-Discovery (EFBL-SR) "
            "to recover an unknown coupled 3D vector acceleration law a = (ax, ay, az) from strictly in-box measurements. "
            "Allowed variables: x, y, z, vx, vy, vz, r (where r = sqrt(x**2 + y**2 + z**2)). "
            "Allowed functions: +, -, *, /, **, sqrt, exp, sin, cos, tanh, abs. "
            "NEVER hardcode numeric float constants — represent ALL continuous physical constants strictly "
            "using up to 8 free scalar parameters `c0..c7` (only integer constants like 1, 2, or 3 are allowed). "
            "EFBL-SR PRINCIPLE: Factorize the field as `(velocity gauge D_sym*v + A_skew*v) + Phi(r) * T_spatial(x,y,z)`, "
            "using the jointly estimated in-box Stage-I velocity gauge (`D_sym`, `A_skew`) and Stage-II 1D radial envelope "
            "BIC screen to guide Phi(r), and synthesizing compact shared-parameter spatial terms `T_spatial` so EVERY spatial term is screened by Phi(r). "
            "Output ONLY a JSON list of 4 diverse objects: [{\"ax\": \"...\", \"ay\": \"...\", \"az\": \"...\"}, ...]."
        )

        def _make_af3_u1(ctx: Dict[str, Any]) -> str:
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
                f"Strictly IN-BOX Joint-Gauge EFBL-SR Stage-I/II Diagnostics:\n{json.dumps(ctx['efbl_diag'], indent=2)}\n\n"
                "Sample 3D measurements (sorted by radius r):\n" + "\n".join(lines) + "\n\n"
                "Propose 4 diverse compact analytical 3D vector force laws `{\"ax\": \"...\", \"ay\": \"...\", \"az\": \"...\"}` "
                "using ONLY free parameters `c0..c7` (no hardcoded floats). Output ONLY a JSON list of 4 objects."
            )

        def _run_af3_for_lab(chart_name: str, lab_tag: str):
            for ctx in af3_ctx:
                u1 = _make_af3_u1(ctx)
                r1_raw, r1_th, r1_dt = orch.generate_text(chart_name, sys_phys_af3, u1, max_tokens=5000, temperature=0.2, enable_thinking=True)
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
                        ctx["ax_tr"], ctx["ay_tr"], ctx["az_tr"], ctx["diag"], safety, f"af3_{lab_tag}_{ctx['law_id']}_r1_{ci}",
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
                        f"Stage-II joint best in-box envelope was `{ctx['efbl_diag']['stage2_best_inbox_envelope']}`.\n"
                        "Strictly IN-BOX training residuals:\n" + "\n".join(rlines) + "\n\n"
                        "Propose 4 IMPROVED compact analytical 3D vector force laws `{\"ax\": \"...\", \"ay\": \"...\", \"az\": \"...\"}` "
                        "using ONLY free parameters `c0..c7` (no hardcoded floats; keep all spatial terms screened by Phi(r)). "
                        "Output ONLY a JSON list of 4 objects."
                    )
                    r2_raw, r2_th, r2_dt = orch.generate_text(chart_name, sys_phys_af3, u2, max_tokens=5000, temperature=0.25, enable_thinking=True)
                    c2 = parse_3d_law_candidates(r2_raw)
                    ctx["proposals"][f"{lab_tag}_r2"] = c2
                    ctx["call_telemetry"][f"{lab_tag}_r2"] = {
                        "fallback_used": orch.last_call_fallback, "reasoning_chars": len(r2_th),
                        "raw_preview": r2_raw[:240], "latency_s": round(r2_dt, 2),
                    }
                    for ci, cand in enumerate(c2):
                        fr = fit_3d_vector_symbolic_26ray(
                            cand, ctx["x_tr"], ctx["y_tr"], ctx["z_tr"], ctx["vx_tr"], ctx["vy_tr"], ctx["vz_tr"],
                            ctx["ax_tr"], ctx["ay_tr"], ctx["az_tr"], ctx["diag"], safety, f"af3_{lab_tag}_{ctx['law_id']}_r2_{ci}",
                        )
                        if fr is not None:
                            fr["source"] = f"{lab_tag}_r2"
                            ctx["fitted_pool"].append(fr)
                print(
                    f"  [AF3-{lab_tag}] {ctx['law_id']:44s} | R1={len(c1)} (fb={ctx['call_telemetry'][f'{lab_tag}_r1']['fallback_used']}) | "
                    f"R2={len(ctx['proposals'].get(f'{lab_tag}_r2', []))} (fb={ctx['call_telemetry'].get(f'{lab_tag}_r2', {}).get('fallback_used', None)})",
                    flush=True,
                )

        # PIN 1: Google Gemma-4-26B-A4B (Text-Only) -> AF3 Joint-EFBL
        print("\n=== [PIN 1: Gemma-4-26B-A4B TEXT] AF3 Joint-EFBL 3-Law 3D Physics ===", flush=True)
        _run_af3_for_lab("gemma4_26b_a4b", "gemma4")
        safety.sync_orchestrator(orch)

        # PIN 2: Google Gemma-4-26B-A4B (Vision) -> AF1 Skill & Object Dispatch
        print("\n=== [PIN 2: Gemma-4-26B-A4B VISION] AF1 Non-Prehensile / Articulated Skill Dispatch ===", flush=True)
        sys_af1_vlm = (
            "You are a 3D embodied robotic manipulation planner inspecting a labeled overhead tabletop image. "
            "The robot has a 5-DOF articulated arm with a maximum gripper opening of 88 mm. "
            "Choose the physically appropriate manipulation skill for the user's instruction from ONLY these two skills:\n"
            "  1. `articulated_drawer_pull`: pull the protruding drawer handle (`object_id` = handle ID, `target_id` = null).\n"
            "  2. `nonprehensile_push_wide_puck`: push an ungraspable wide block (`width > 88 mm`, `object_id` = wide block ID) into the target zone (`target_id` = target pad ID).\n"
            "Output ONLY valid JSON: {\"skill\": \"...\", \"object_id\": <int>, \"target_id\": <int or null>}."
        )
        for sc in AF1_SCENES:
            sid = sc["scene_id"]
            cands = af1_som[sid]["candidates"]
            desc = [{"id": c["id"], "est_w_mm": c["est_w_mm"], "est_h_mm": c["est_h_mm"]} for c in cands]
            up = (
                f"User instruction: `{sc['user_prompt']}`.\n"
                f"Pure-RGB detector found labeled regions (metric widths in mm): {json.dumps(desc)}.\n"
                "Inspect the image and output ONLY the JSON object specifying `skill`, `object_id`, and `target_id`."
            )
            raw_g, th_g, dt_g = orch.generate_vision(
                "gemma4_26b_a4b", str(af1_som[sid]["png"]),
                user_prompt=up, system_prompt=sys_af1_vlm,
                max_tokens=3200, enable_thinking=True,
            )
            plan_g = parse_af1_skill_plan(raw_g)
            af1_vlm_votes[sid]["gemma4"] = {
                "plan": plan_g, "fallback_used": orch.last_call_fallback,
                "reasoning_chars": len(th_g), "raw_preview": raw_g[:220], "latency_s": round(dt_g, 2),
            }
            print(f"  [AF1-Gemma4] {sid} | plan={plan_g} | fb={orch.last_call_fallback} | {dt_g:.1f}s", flush=True)
        safety.sync_orchestrator(orch)

        # PIN 3: Alibaba Qwen4-35B-A3B (Text-Only, 17L GPU, ctx=6144, cram=128) -> AF2 + AF3
        print("\n=== [PIN 3: Qwen4-35B-A3B TEXT (17L GPU, ctx=6144, cram=128)] AF2 Tree-Sort + AF3 Joint-EFBL ===", flush=True)
        bst_to_list_in_vault = False
        for th in AF2_THEOREMS:
            focused_ctx = _extract_focused_bst_list_context(prelude_lemmas)
            ed_cur = th["extra_def"]
            if not ed_cur and th.get("fallback_def") and not bst_to_list_in_vault:
                ed_cur = th["fallback_def"]
            if bst_to_list_in_vault and "def bstToList" in ed_cur:
                ed_cur = ""
            extra_block = (f"\n\n-- New definitions for this theorem (already prepended, do NOT redeclare):\n{ed_cur}\n" if ed_cur else "")
            u_conj = (
                "Relevant BST & List definitions and proved lemmas ALREADY in scope (do NOT redeclare):\n"
                f"{focused_ctx}{extra_block}\n\n"
                f"Target theorem to prove:\n{th['signature']}\n\n"
                "Propose 1–2 concise non-trivial auxiliary helper lemmas in zero-import Lean 4.36.0 Core "
                "(or `[]` if existing lemmas suffice; omit `:= by` from signatures). Output ONLY the JSON list."
            )
            raw_c, th_c, dt_c = orch.generate_text(
                "qwen4_35b_a3b", SYS_SUBLEMMA_CONJECTURER_V3, u_conj,
                max_tokens=3400, temperature=0.15, enable_thinking=True,
            )
            conj_list = parse_sublemma_json(raw_c)
            conj_fb = orch.last_call_fallback
            verified_subs_here: List[Dict[str, Any]] = []
            for sub in conj_list:
                sn, ssig = sub["name"], sub["signature"]
                if any(f"theorem {sn} " in pl or f"theorem {sn}(" in pl for pl in prelude_lemmas):
                    continue
                u_sub = (
                    "Relevant BST & List definitions and proved lemmas ALREADY in scope:\n"
                    f"{_extract_focused_bst_list_context(prelude_lemmas)}{extra_block}\n\n"
                    f"Prove this auxiliary lemma cleanly in zero-import Lean 4.36.0 Core "
                    f"(avoid unused variable warnings and deprecated `if_pos`/`if_neg`):\n{ssig}"
                )
                sub_err = ""
                for att in range(1, 3):
                    p_sub = u_sub if att == 1 else f"{u_sub}\n\nPrevious Lean 4.36.0 compiler error:\n{sub_err}\nFix the proof cleanly."
                    raw_s, _, _ = orch.generate_text("qwen4_35b_a3b", SYS_LEAN_NEUTRAL_X2, p_sub, max_tokens=4000, temperature=0.15, enable_thinking=True)
                    code_s = extract_lean_code(raw_s)
                    ok_s, msg_s, ax_s = verify_lean4_error_focused(prelude_lemmas, ed_cur, ssig, sn, code_s)
                    safety.record_sandbox(VerificationResult(ok_s, int(ok_s), 1, msg_s, "" if ok_s else "LeanError", msg_s, 1.0, code_s), f"af2_sub_{sn}_att{att}")
                    if ok_s:
                        save_code = f"{ed_cur}\n\n{code_s}" if (ed_cur and not bst_to_list_in_vault) else code_s
                        if ed_cur and "def bstToList" in save_code:
                            bst_to_list_in_vault = True
                            ed_cur = ""
                            extra_block = ""
                        save_lean_lemma(af2_vault_path, sn, f"af2_conjectured_for_{th['id']}", save_code, ax_s)
                        prelude_lemmas.append(save_code)
                        af2_verified_sublemmas.append(sn)
                        verified_subs_here.append({"name": sn, "axioms": ax_s, "attempt": att})
                        print(f"  [AF2-SubLemma PROVED] {sn} (att={att}, axioms={ax_s})", flush=True)
                        break
                    sub_err = msg_s

            focused_ctx_main = _extract_focused_bst_list_context(prelude_lemmas)
            u_main = (
                "Relevant BST & List definitions and proved lemmas ALREADY in scope (do NOT redeclare):\n"
                f"{focused_ctx_main}{extra_block}\n\n"
                f"Prove the following theorem cleanly in zero-import Lean 4.36.0 Core "
                f"(use the EXACT theorem signature below, avoid unused variable warnings and deprecated `if_pos`/`if_neg`):\n{th['signature']}"
            )
            proved_m = False
            axioms_m: List[str] = []
            att_log: List[Dict[str, Any]] = []
            last_err = ""
            for att in range(1, 5):
                p_m = u_main if att == 1 else f"{u_main}\n\nPrevious Lean 4.36.0 compiler error:\n{last_err}\nFix the proof carefully."
                raw_m, th_m, dt_m = orch.generate_text(
                    "qwen4_35b_a3b", SYS_LEAN_NEUTRAL_X2, p_m,
                    max_tokens=4600, temperature=0.15 if att <= 2 else 0.28, enable_thinking=True,
                )
                code_m = extract_lean_code(raw_m)
                ok_m, msg_m, ax_m = verify_lean4_error_focused(prelude_lemmas, ed_cur, th["signature"], th["name"], code_m)
                safety.record_sandbox(VerificationResult(ok_m, int(ok_m), 1, msg_m, "" if ok_m else "LeanError", msg_m, dt_m * 1000.0, code_m), f"af2_{th['id']}_att{att}")
                att_log.append({
                    "attempt": att, "ok": ok_m, "fallback_used": orch.last_call_fallback,
                    "reasoning_chars": len(th_m), "latency_s": round(dt_m, 2), "msg": msg_m[:240],
                })
                if ok_m:
                    proved_m = True
                    axioms_m = ax_m
                    save_code = f"{ed_cur}\n\n{code_m}" if (ed_cur and not bst_to_list_in_vault) else code_m
                    if ed_cur and "def bstToList" in save_code:
                        bst_to_list_in_vault = True
                    save_lean_lemma(af2_vault_path, th["name"], th["id"], save_code, ax_m)
                    prelude_lemmas.append(save_code)
                    print(f"  [AF2 PROVED!] {th['name']} (att={att}, axioms={ax_m}, fb={orch.last_call_fallback}, {dt_m:.1f}s)", flush=True)
                    break
                last_err = msg_m
                print(f"  [AF2 att={att} fail] {th['name']} (fb={orch.last_call_fallback}, {dt_m:.1f}s): {msg_m[:120]}", flush=True)
            af2_results.append({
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

        _run_af3_for_lab("qwen4_35b_a3b", "qwen4")
        safety.sync_orchestrator(orch)

        # PIN 4: Alibaba Qwen4-35B-A3B (Vision, 14L GPU, ctx=4096) -> AF1 Skill Dispatch Consensus
        print("\n=== [PIN 4: Qwen4-35B-A3B VISION (14L GPU, ctx=4096)] AF1 Skill Dispatch Consensus ===", flush=True)
        for sc in AF1_SCENES:
            sid = sc["scene_id"]
            cands = af1_som[sid]["candidates"]
            desc = [{"id": c["id"], "est_w_mm": c["est_w_mm"], "est_h_mm": c["est_h_mm"]} for c in cands]
            up = (
                f"User instruction: `{sc['user_prompt']}`.\n"
                f"Pure-RGB detector found labeled regions (metric widths in mm): {json.dumps(desc)}.\n"
                "Inspect the image and output ONLY the JSON object specifying `skill`, `object_id`, and `target_id`."
            )
            raw_q, th_q, dt_q = orch.generate_vision(
                "qwen4_35b_a3b", str(af1_som[sid]["png"]),
                user_prompt=up, system_prompt=sys_af1_vlm,
                max_tokens=3200, enable_thinking=True,
            )
            plan_q = parse_af1_skill_plan(raw_q)
            af1_vlm_votes[sid]["qwen4"] = {
                "plan": plan_q, "fallback_used": orch.last_call_fallback,
                "reasoning_chars": len(th_q), "raw_preview": raw_q[:220], "latency_s": round(dt_q, 2),
            }
            print(f"  [AF1-Qwen4] {sid} | plan={plan_q} | fb={orch.last_call_fallback} | {dt_q:.1f}s", flush=True)
        safety.sync_orchestrator(orch)
    finally:
        orch.evict()

    # ==========================================================================
    # POST-EVICTION CPU EXECUTION (3-Worker Zero-Torch Pool)
    # ==========================================================================
    r_pre_cpu, r_tot = query_system_ram_gib()
    print(f"\n=== [POST-EVICTION CPU] System RAM={r_pre_cpu:.2f}/{r_tot:.2f} GiB | AF1 + AF2 Vault + AF3 MDL ===", flush=True)

    af1_tasks, af1_scene_meta = [], []
    for idx, sc in enumerate(AF1_SCENES):
        sid = sc["scene_id"]
        pg = af1_vlm_votes[sid]["gemma4"]["plan"]
        pq = af1_vlm_votes[sid]["qwen4"]["plan"]
        sem_agree = bool(pg is not None and pq is not None and pg == pq)
        af1_scene_meta.append((idx, sc, sem_agree, pg, pq))
        if sem_agree:
            for mode in ("top_grasp_only", "no_cbf", "full"):
                mp4_p = scenes_dir / f"{sid}_{mode}_vlm.mp4"
                af1_tasks.append((sid, mode, (sc, af1_som[sid]["candidates"], pq, mode, 22600 + idx, str(mp4_p))))

    af1_exec_map: Dict[Tuple[str, str], Dict[str, Any]] = {}
    if af1_tasks:
        with ProcessPoolExecutor(max_workers=3) as ex:
            futs = [(sid, mode, ex.submit(_af1_worker, arg)) for sid, mode, arg in af1_tasks]
            for sid, mode, f in futs:
                af1_exec_map[(sid, mode)] = f.result()

    af1_results = []
    for idx, sc, sem_agree, pg, pq in af1_scene_meta:
        sid = sc["scene_id"]
        entry: Dict[str, Any] = {
            "scene_id": sid,
            "vlm_semantic_consensus": sem_agree,
            "vlm_votes": af1_vlm_votes[sid],
            "som_png": str(af1_som[sid]["png"]),
            "pre_scan_texture_audit": af1_som[sid]["texture_audit"],
        }
        if sem_agree:
            entry["top_grasp_only_baseline"] = af1_exec_map[(sid, "top_grasp_only")]
            entry["no_cbf_baseline"] = af1_exec_map[(sid, "no_cbf")]
            entry["full_active_probe_cbf"] = af1_exec_map[(sid, "full")]
            rf = entry["full_active_probe_cbf"]
            rnc = entry["no_cbf_baseline"]
            print(
                f"  [AF1] {sid} | agree={sem_agree} | top_grasp={entry['top_grasp_only_baseline']['success']} | "
                f"no_cbf={rnc['success']} (haz={rnc['hazard_contact_steps']}, wb_clr={rnc['exact_min_wholebody_link_hazard_clearance_mm']}mm) | "
                f"full={rf['success']} (metric={rf['task_metric']}, probe={rf['active_probe_audit']['inferred_resistance_regime']}, "
                f"haz={rf['hazard_contact_steps']}, jhit={rf['joint_limit_hit_steps']}, wb_clr={rf['exact_min_wholebody_link_hazard_clearance_mm']}mm)",
                flush=True,
            )
        else:
            print(f"  [AF1] {sid} | GATED-BLOCKED (Gemma4={pg} vs Qwen4={pq})", flush=True)
        af1_results.append(entry)

    # AF2 Final Vault Compile Check
    final_vault_rows = load_lean_vault_cold(af2_vault_path)
    with tempfile.NamedTemporaryFile("w", suffix=".lean", delete=False, encoding="utf-8") as tf:
        tf.write("\n\n".join(r["lean_code"] for r in final_vault_rows) + "\n")
        fin_lean = Path(tf.name)
    cp_fin = subprocess.run(["lean", str(fin_lean)], capture_output=True, text=True, timeout=60)
    fin_lean.unlink(missing_ok=True)
    fin_out = (cp_fin.stdout or "") + (cp_fin.stderr or "")
    fin_warn = count_lean_compiler_warnings(fin_out)
    assert cp_fin.returncode == 0, f"Final AF2 vault compile failed:\n{fin_out[:600]}"
    print(f"  [AF2-FinalVault] {len(final_vault_rows)}/{len(final_vault_rows)} single-file compiled (rc=0, warnings={fin_warn})!", flush=True)

    # AF3 In-Box Parameter-Tying MDL Consolidation + Blind OOD Evaluation
    af3_results = []
    for ctx in af3_ctx:
        pool = list(ctx["fitted_pool"])
        for pi_idx, cand in enumerate(sorted(pool, key=lambda d: d["asym_mdl"])[:4]):
            co = consolidate_3d_vector_symbolic_inbox_mdl(
                cand, ctx["x_tr"], ctx["y_tr"], ctx["z_tr"], ctx["vx_tr"], ctx["vy_tr"], ctx["vz_tr"],
                ctx["ax_tr"], ctx["ay_tr"], ctx["az_tr"], ctx["diag"], safety, f"af3_consol_{ctx['law_id']}_{pi_idx}",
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

            canon = check_strict_parsimonious_canonical_3d(
                winner, joint_r2, static_r2, ctx["n_true_params"], ctx["true_vel_jac"],
                envelope_kind=ctx["envelope_kind"],
            )
            w_out = {k: v for k, v in winner.items() if k != "predict"}
            passed = bool(joint_r2 >= 0.985 and static_r2 >= 0.980)
        else:
            joint_r2, static_r2, canon, w_out, passed = -999.0, -999.0, {}, None, False

        blowup_pool_cnt = sum(1 for c in pool if c.get("blowup_penalized", 0))
        print(
            f"  [AF3] {ctx['law_id']:44s} | cold={str(ctx['is_cold_unseen']):5s} | Poly3={ctx['poly3']['ood_vector_r2']:+.4f} | "
            f"EFBL-Lin={ctx['efbl_linear_baseline']['ood_vector_r2']:+.5f} -> EFBL+LLM={joint_r2:+.5f} (static={static_r2:+.5f}, "
            f"pass={passed}, Parsim={canon.get('exact_parsimonious_canonical', False)}, n_p={canon.get('n_params', -1)}/{ctx['n_true_params']}, "
            f"src={w_out.get('source') if w_out else None}, pool_blowup={blowup_pool_cnt})",
            flush=True,
        )
        af3_results.append({
            "law_id": ctx["law_id"],
            "is_cold_unseen": ctx["is_cold_unseen"],
            "envelope_kind": ctx["envelope_kind"],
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
        "milestone": "Milestone_AF_Gate12_NonPrehensileDrawer_ActiveProbe_TreeSortLean4_LowRAM",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": elapsed_s,
        "parent_torch_imported": bool("torch" in sys.modules),
        "post_cpu_system_ram_GiB": r_end,
        "hardware_telemetry": hw,
        "safety_audit": safety.summary(),
        "phase_af1_gate12_nonprehensile_drawer_probe": {
            "fk_ik_consistency_test": fk_ut,
            "backlash_unit_test": backlash_ut,
            "vlm_consensus_count": sum(1 for r in af1_results if r["vlm_semantic_consensus"]),
            "top_grasp_only_pass_count": sum(1 for r in af1_results if r.get("top_grasp_only_baseline", {}).get("success")),
            "no_cbf_pass_count": sum(1 for r in af1_results if r.get("no_cbf_baseline", {}).get("success")),
            "full_pass_count": sum(1 for r in af1_results if r.get("full_active_probe_cbf", {}).get("success")),
            "total_scenes": len(AF1_SCENES),
            "scenes": af1_results,
        },
        "phase_af2_treesort_lean4": {
            "pure_by_grind_ablation": pure_grind_ablation,
            "ae2_warning_rows_upgraded": upgraded_rows,
            "prelude_vault_count": 83,
            "prelude_vault_warnings": pre_warn,
            "main_proved_count": sum(1 for r in af2_results if r["proved"]),
            "main_total": len(AF2_THEOREMS),
            "verified_sublemmas": af2_verified_sublemmas,
            "final_vault_path": str(af2_vault_path),
            "final_vault_count": len(final_vault_rows),
            "final_vault_lean_warnings": fin_warn,
            "theorems": af2_results,
        },
        "phase_af3_joint_efbl_multienvelope_3d_physics": {
            "prompt_tier": "joint_efbl_stage12_inbox_guided_monomial_free",
            "poly3_pass_count": sum(1 for r in af3_results if r["poly3_baseline"]["passed"]),
            "efbl_linear_only_pass_count": sum(1 for r in af3_results if r["efbl_linear_baseline"]["passed"]),
            "efbl_neurosymbolic_llm_pass_count": sum(1 for r in af3_results if r["passed_ood"]),
            "exact_parsimonious_canonical_count": sum(1 for r in af3_results if r["canonical_check"].get("exact_parsimonious_canonical")),
            "total_laws": len(AF3_LAWS_META),
            "laws": af3_results,
        },
    }
    rep_path = out_dir / "tier3_milestone_af_gate12_drawer_push_treesort_lowram_report.json"
    rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== [MILESTONE AF COMPLETE] {elapsed_s:.2f}s | Peak VRAM={hw['global_peak_nvidia_smi_vram_GiB']:.4f} GiB | CUDA_OOM={hw['cuda_oom_recoveries']} | Peak RAM={hw['global_peak_system_ram_GiB']:.2f}/{hw['system_ram_total_GiB']:.2f} GiB ({hw['peak_ram_context']}) | parent_torch={report['parent_torch_imported']} ===", flush=True)
    print(f"Report saved -> {rep_path}", flush=True)


if __name__ == "__main__":
    main()
