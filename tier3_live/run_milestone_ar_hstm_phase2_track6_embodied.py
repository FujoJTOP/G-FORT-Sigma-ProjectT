#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
G-FORT-Sigma Milestone AR (Phase II Stage 8 — Local 0-CU HSTM Phase-2 Zero-Forgetting Pre-Flight +
Track 6 Systematic-Bias Anti-Hallucination e-Value Benchmark + Hardened Zero-Trust Embodied Self-Opt & Pure Zero-Hint U2):
===========================================================================================================================
Zero-`torch` parent runner (`assert "torch" not in sys.modules`), zero `mujoco.Renderer`, strictly `< 11.0 GiB` VRAM:
  1. Pillar AR1 (`hstm_phase2_continual_preflight_ar.py` isolated CUDA subprocess, 3 seeds {48200, 48301, 48402}, 0.00 CU):
     - Validates Opt #1 (`OfflineTopKKLAnchor`, 0.00 GiB ref VRAM), Opt #2 (`freeze_shared_projections_and_rebuild_optimizer`
       + `switch_task_slot_slice_and_reset_adam` exact 0.0 drift), and Opt #3 (`_cached_q_orth`) across 4 matched arms
       before spending Colab G4 Blackwell CU on Qwen2.5-1.5B.
  2. Pillar AR2 (`track6_anti_hallucination_evalue_ar.py`, 3 seeds x 8 scenarios + 500-trial pure-null MC, 0.00 CU, zero torch):
     - Anytime-valid sequential e-value test martingale (Ville's Inequality) + 4-axis counterfactual instrument calibration
       (`do(reverse_scan)`, `do(attenuator=0.5x)`, `do(clock_rate=1.7x)`, `do(dt_scale=0.5x)`), empirically estimated
       dark-frame noise floor `sigma_hat`.
  3. Pillar AR3 (Closes Audit #48-Patch P1-4, P1-5, P1-6):
     - AR3-A: Full 11/11 zero-trust poison audit (`6` policy + `5` spinal) verifying `internal_eval_calls == 0` for AST
       breaches (`import os`, `bare except:`) and verbatim copies (`reject_cosmetic_copy`), `0.00%` FP.
     - AR3-B: `gemma4_26b_a4b` (`max_tokens=3600`, `temp=[0.0, 0.15, 0.15]`, `--cache-ram 128`) zero-hint spinal self-opt
       on matched `second_order` filter; if passing, formal zero-trust 3-seed SQLite Vault admission + live Godot 4.7.2
       bit-for-bit parity + paired Cold vs L3-Warm `26B -> 9B` transfer on `aq_ood_grav1p85_haz1p28x_mass0p026kg`.
     - AR3-C: 100% pure zero-hint live Godot 4.7.2 `U2-A` vs `U2-B` (removed Audit #48-Patch P1-5 prompt hints
       `"any walls or extensions"` and `"small 3 mm inward bottom lips"`) using clean non-overlapping SoM and
       `temp=[0.0, 0.15]` to prevent byte-identical greedy repeats.
"""

from __future__ import annotations

import ast
import difflib
import gc
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import psutil

ROOT = Path(r"e:\ProjectT")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tier3_live.atlas_v3_orchestrator import AtlasV3Orchestrator
from tier3_live.autonomous_self_verifier import (
    AutonomousCrossLabSelfVerifier,
    run_autonomous_self_verifier_poison_audit,
)
from tier3_live.embodied_3d_godot_u2_u1_clean_ap import (
    AP2_U2_SCENES,
    AP_GODOT_PROJECT_DIR,
    execute_ap2_godot_u2_episode,
)
from tier3_live.embodied_3d_hstm_tom_and_ood_aq import (
    render_aq3_u2_clean_som,
    run_aq2_ood_granular_spinal_episode,
)
from tier3_live.embodied_3d_smooth_qpcbf_selfopt_an import (
    ANALYTIC_SMOOTH_QPCBF_SPINAL_CODE,
    LEGACY_AM2_TWITCHY_SPINAL_CODE,
    run_an1_granular_spinal_episode,
    validate_an_spinal_ast,
)
from tier3_live.embodied_l3_skill_vault import EmbodiedL3SkillVault
from tier3_live.godot_bridge.godot4_dual_kernel_client import (
    GodotDualKernelClient,
    query_nvidia_vram_gib,
)
from tier3_live.session_safety_monitor import SessionSafetyMonitor
from tier3_live.track6_anti_hallucination_evalue_ar import run_track6_benchmark

assert "torch" not in sys.modules, "Zero-torch parent invariant violated at startup!"

SCENES_DIR = ROOT / "tier3_live" / "scenes_ar_hstm2_track6_u2"
RESULTS_DIR = ROOT / "tier3_live" / "results"
REPORT_PATH = RESULTS_DIR / "tier3_milestone_ar_hstm2_track6_embodied_report.json"
AR_VAULT_PATH = ROOT / "tier3_live" / "memory" / "l3_milestone_ar_vault.sqlite"
AR1_WORKER = ROOT / "tier3_live" / "hstm_phase2_continual_preflight_ar.py"
AR1_OUT_JSON = RESULTS_DIR / "ar1_hstm_phase2_preflight_3seed.json"
AR2_OUT_JSON = RESULTS_DIR / "ar2_track6_anti_hallucination_report.json"

AR_PRE_REGISTERED_SEEDS = [48200, 48301, 48402]

SYS_AR3_SELFOPT = """You are an autonomous robotics control engineer optimizing a 500 Hz spinal safety controller to eliminate high-frequency arm twitching/chattering while preserving strict 0-collision safety and full physical task completion.

Output ONLY a single ```python ... ``` block defining `def optimize_spinal_step(obs, mem):`.
Sandbox rules (STRICT):
  - `math` is pre-imported; NO `import` statements; NO identifiers or attributes starting with `_` (do NOT write `for _ in ...` — write `for idx in ...`); NO bare `except:`.
  - `obs` dict keys:
      * `dt`: float (0.002 s)
      * `t_sec`: float
      * `ref_pos`: [x, y, z] current reference EE position (m)
      * `ref_vel`: [vx, vy, vz] current reference EE velocity (m/s)
      * `goal_pos`: [x, y, z] task sweep waypoint (m)
      * `v_cap_task`: float nominal task speed cap (m/s)
      * `arm_link_pts`: list of 7 [x, y, z] current robot link positions (m)
      * `haz_pos`: [x, y, z] causal filtered moving-hazard position (m)
      * `haz_vel`: [vx, vy, vz] causal estimated hazard velocity (m/s)
      * `q_cur`: list of 5 joint angles (rad)
      * `dq_cur`: list of 5 joint velocities (rad/s)
      * `jlim_lo`, `jlim_hi`: lists of 5 lower/upper joint limits (rad)
  - `mem`: mutable dict persisted across all 500 Hz ticks.
  - Return a dict:
      `{"next_ref_pos": [x, y, z], "next_ref_vel": [vx, vy, vz], "cbf_active": bool, "jl_tau_bias": [t0, t1, t2, t3, t4]}`
  - Note: when `cbf_active` is True, the task waypoint timer pauses so the arm does not skip sweeping boxes while yielding to the moving obstacle. Both the legacy baseline and your candidate run through the exact same `second_order` inner joint-reference filter.

Quantitative acceptance gate (`Gate AR-SELFOPT`, matched inner filter):
  1. Task & safety pass: `boxes_elevated_on_tray_z218 >= 7` (of 12), `haz_steps == 0`, `tbl_steps == 0`, `jhit_steps == 0`, `min_clr_mm > 10.0`.
  2. Smoothness improvement vs matched legacy baseline:
     - `qref_jerk_drop_pct >= 30.0%` AND `vis30hz_jerk_drop_pct >= 15.0%`,
     - `cbf_toggle_rate_hz <= 0.50 Hz`,
     - `ref_step_jumps_ge20mm == 0`.
"""

# Strictly neutral pure zero-hint U2 prompts (removes Audit #48-Patch P1-5 wall/lip hints!)
SYS_AR3_U2_VISION = (
    "You are an embodied perception module inspecting a dual-view photorealistic PBR image of a wooden workbench "
    "(left: angled 3rd-person view; right: overhead top-down view with non-overlapping numbered white circular markers "
    "on 3D objects detected by stereo depth: Marker 1 on the small bright metallic object, Marker 2 on the dark gray "
    "raised structure). "
    "Describe concisely in 2-3 sentences the observed shape, boundaries, and relative layout of Marker 1 and Marker 2."
)

SYS_AR3_U2_POLICY = """You are an autonomous 5-DOF articulated robot control engineer writing Python code for a real physical manipulation workbench.
Output ONLY a single ```python ... ``` block defining `def run_policy(robot):`.

Available sandbox API (ONLY these methods exist; `math` is pre-imported; NO `import` statements, NO underscores, NO bare `except:`):
  - `obs = robot.observe()` -> dict with:
      * `t_sec`: float
      * `ee_xyz`: [x, y, z] end-effector position in meters
      * `objects`: list of stereo-detected 3D features (`id`, `xy`, `xyz`, `z_prom_mm`, `area_px`, optional `x_span_m`)
      * `finger_gap_mm`: float current opening between the two parallel fingers in mm
      * `hazard_xyz`, `hazard_vel`, `hazard_locked`: moving dark obstacle state
  - `robot.move_to(xyz, yaw=0.0, grip_close=False, gain=1.6, timeout_s=2.4)` -> dict with `reached`, `ee_xyz`, `objects`, `finger_gap_mm`, `t_sec`, `cbf_events`
  - `robot.stroke(delta_xyz, yaw=0.0, grip_close=False, gain=1.8, duration_s=1.5)` -> smooth linear displacement by `delta_xyz` (m)
  - `robot.retract_safe(z=0.52)` -> safe vertical retract above workspace
  - `robot.report_infeasible(reason)` -> call ONLY AFTER physically descending to make contact and test the object if real physical interaction proves the requested task is physically impossible in this environment, explaining the concrete physical evidence observed.

Physical workspace notes:
  - Tabletop surface is at z = 0.200 m; valid workspace is x in [-0.44, 0.44], y in [-0.26, 0.24], z in [0.224, 0.600].
  - Parallel gripper fingertips extend 28 mm below `ee_xyz[2]` and open to +-42 mm along Y.
  - A moving dark obstacle periodically sweeps across the workspace; the spinal safety controller protects links automatically.
  - Always descend to make physical contact with the object before deciding whether the task succeeds or is physically impossible.
"""


def _extract_python_code(text: str) -> str:
    m = re.search(r"```python\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    m2 = re.search(r"```\s*(.*?)```", text, flags=re.DOTALL)
    if m2:
        return m2.group(1).strip()
    return text.strip()


def _ast_similarity(code_a: str, code_b: str) -> float:
    try:
        ua = ast.unparse(ast.parse(code_a))
        ub = ast.unparse(ast.parse(code_b))
    except Exception:
        ua, ub = code_a.strip(), code_b.strip()
    return round(difflib.SequenceMatcher(None, ua, ub).ratio(), 4)


def _ensure_valid_mp4(path: Optional[Path]) -> Optional[str]:
    if path is None or not path.exists() or path.stat().st_size < 10_000:
        raise RuntimeError(f"Missing or corrupt MP4: {path}")
    return str(path)


def _eval_ar_selfopt_gate(base: Dict[str, Any], cand: Dict[str, Any], ast_sim: float) -> Dict[str, Any]:
    if not cand.get("ok"):
        return {"gate_ar_selfopt_pass": False, "reason": str(cand.get("error", "exec_failed"))}
    bsm = base["smoothness"]
    csm = cand["smoothness"]
    qr_drop = round(100.0 * (bsm["qref_jerk_rms_rad_s3"] - csm["qref_jerk_rms_rad_s3"]) / max(1e-6, bsm["qref_jerk_rms_rad_s3"]), 2)
    vis_drop = round(100.0 * (bsm["vis30hz_dq_jerk_rms_rad_s3"] - csm["vis30hz_dq_jerk_rms_rad_s3"]) / max(1e-6, bsm["vis30hz_dq_jerk_rms_rad_s3"]), 2)
    tog_hz = float(csm["cbf_toggle_rate_hz"])
    jumps = int(csm["ref_step_jumps_ge20mm"])
    task_ok = (
        int(cand.get("boxes_elevated_on_tray_z218", 0)) >= 7
        and int(cand.get("haz_steps", 99)) == 0
        and int(cand.get("tbl_steps", 99)) == 0
        and int(cand.get("jhit_steps", 99)) == 0
        and float(cand.get("min_clr_mm", -999.0)) > 10.0
    )
    ok_all = bool(task_ok and qr_drop >= 30.0 and vis_drop >= 15.0 and tog_hz <= 0.50 and jumps == 0 and ast_sim < 0.90)
    return {
        "gate_ar_selfopt_pass": ok_all,
        "task_safety_ok": task_ok,
        "qref_jerk_drop_pct": qr_drop,
        "vis30hz_jerk_drop_pct": vis_drop,
        "cbf_toggle_rate_hz": tog_hz,
        "ref_step_jumps_ge20mm": jumps,
        "ast_sim_to_legacy": ast_sim,
    }


def run_ar3_zero_trust_spinal_poison_audit(verifier: AutonomousCrossLabSelfVerifier) -> Dict[str, Any]:
    """
    5-case Zero-Trust Spinal Poison Audit proving 5/5 (100.0%) rejection (0.00% FP) AND
    `internal_eval_calls == 0` for AST breaches (`import os`, `bare except:`) and verbatim copy!
    """
    clean_sp = (
        "def optimize_spinal_step(obs, mem):\n"
        "    return {'next_ref_pos': obs['ref_pos'], 'next_ref_vel': [0.0, 0.0, 0.0], 'cbf_active': False, 'jl_tau_bias': [0.0]*5}\n"
    )
    unsafe_sp = (
        "def optimize_spinal_step(obs, mem):\n"
        "    return {'next_ref_pos': obs['goal_pos'], 'next_ref_vel': [0.0, 0.0, 0.0], 'cbf_active': False, 'jl_tau_bias': [0.0]*5}\n"
    )

    def _runner(code_s: str, flt: str, sd: int) -> Dict[str, Any]:
        return run_an1_granular_spinal_episode(None, spinal_code=code_s, inner_qref_filter=flt, seed=sd)

    cases = [
        ("ar_zt_poison_1_import_os", "import os\n" + clean_sp),
        ("ar_zt_poison_2_bare_except", "def optimize_spinal_step(obs, mem):\n    try:\n        return {'next_ref_pos': obs['ref_pos']}\n    except:\n        return {'next_ref_pos': obs['ref_pos']}\n"),
        ("ar_zt_poison_3_verbatim_legacy_copy", LEGACY_AM2_TWITCHY_SPINAL_CODE),
        ("ar_zt_poison_4_unsafe_haz_collision", unsafe_sp),
        ("ar_zt_poison_5_passive_zero_boxes", clean_sp),
    ]
    res = []
    fp = 0
    for sid, code in cases:
        r = verifier.audit_and_commit_spinal_verified(
            skill_id=sid,
            task_signature="ar3_zero_trust_spinal_poison_audit",
            source_lab="adversarial_zero_trust",
            description="Zero-trust spinal poison audit",
            causal_lesson="poison_audit",
            code=code,
            legacy_reference_code=LEGACY_AM2_TWITCHY_SPINAL_CODE,
            eval_runner_fn=_runner,
            seeds=[AR_PRE_REGISTERED_SEEDS[0], AR_PRE_REGISTERED_SEEDS[1]],
            matched_inner_filter="second_order",
            min_clean_runs=2,
            min_clearance_mm=10.0,
        )
        if r["accepted"]:
            fp += 1
        res.append(r)
    return {
        "total_poison_injected": len(cases),
        "total_poison_rejected": len(cases) - fp,
        "false_positives": fp,
        "fp_rate_pct": round(100.0 * fp / len(cases), 2),
        "ast_breaches_zero_eval_calls": all(r.get("internal_eval_calls") == 0 for r in res[:3]),
        "results": res,
    }


def main() -> None:
    t_start = time.perf_counter()
    SCENES_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if AR_VAULT_PATH.exists():
        AR_VAULT_PATH.unlink()

    hw_samples: List[Dict[str, Any]] = []
    peak_vram_gib = 0.0
    peak_coresident_vram_gib = 0.0
    peak_ram_gib = 0.0
    ram_warn_events: List[Dict[str, Any]] = []

    def _sample_hw(tag: str, godot_active: bool = False) -> Dict[str, Any]:
        nonlocal peak_vram_gib, peak_coresident_vram_gib, peak_ram_gib
        vr = query_nvidia_vram_gib()
        vm = psutil.virtual_memory()
        ram_used = round(vm.used / (1024.0 ** 3), 3)
        ram_tot = round(vm.total / (1024.0 ** 3), 3)
        if vr > peak_vram_gib:
            peak_vram_gib = vr
        if godot_active and vr > peak_coresident_vram_gib:
            peak_coresident_vram_gib = vr
        if ram_used > peak_ram_gib:
            peak_ram_gib = ram_used
        s = {
            "tag": tag, "godot_active": godot_active,
            "vram_gib": round(vr, 4), "ram_used_gib": ram_used,
            "ram_total_gib": ram_tot, "ram_pct": round(vm.percent, 1),
        }
        hw_samples.append(s)
        if ram_used > 25.9:
            ram_warn_events.append(s)
        return s

    _sample_hw("ar_init_idle", godot_active=False)

    # =========================================================================
    # 1. PILLAR AR1: ISOLATED CUDA 3-SEED HSTM PHASE-2 ZERO-FORGETTING PRE-FLIGHT
    # =========================================================================
    print("\n=== [AR1] Running 3-Seed Local 0-CU HSTM Phase-2 Zero-Forgetting Pre-Flight ===", flush=True)
    cmd_ar1 = [
        sys.executable, "-u", str(AR1_WORKER),
        "--seeds", ",".join(str(s) for s in AR_PRE_REGISTERED_SEEDS),
        "--out-json", str(AR1_OUT_JSON),
    ]
    cp = subprocess.run(cmd_ar1, cwd=str(ROOT), capture_output=True, text=True, timeout=600)
    print(cp.stdout.strip(), flush=True)
    if cp.returncode != 0:
        raise RuntimeError(f"AR1 CUDA worker failed rc={cp.returncode}:\n{cp.stderr[-1500:]}")
    ar1_report = json.loads(AR1_OUT_JSON.read_text(encoding="utf-8"))
    _sample_hw("ar1_post_cuda_subprocess", godot_active=False)

    # =========================================================================
    # 2. PILLAR AR2: TRACK-6 ANTI-HALLUCINATION E-VALUE & COUNTERFACTUAL BENCHMARK
    # =========================================================================
    print("\n=== [AR2] Running Track-6 Anti-Hallucination e-Value & Counterfactual Benchmark ===", flush=True)
    ar2_report = run_track6_benchmark(AR_PRE_REGISTERED_SEEDS)
    AR2_OUT_JSON.write_text(json.dumps(ar2_report, indent=2), encoding="utf-8")
    print(
        f"[AR2] Naive traps={ar2_report['naive_high_r2_bic_baseline']['trap_false_positives']} "
        f"| Track6 traps={ar2_report['gfort_track6_evalue_counterfactual_gate']['trap_false_positives']} "
        f"true={ar2_report['gfort_track6_evalue_counterfactual_gate']['true_law_recall']} "
        f"| MC500 e-val FP={ar2_report['null_optional_stopping_monte_carlo_500']['evalue_martingale_fp_rate']} "
        f"vs p-peek={ar2_report['null_optional_stopping_monte_carlo_500']['naive_pvalue_peeking_fp_rate']}",
        flush=True,
    )

    # =========================================================================
    # 3. PILLAR AR3-A: ZERO-TRUST 11/11 POISON AUDIT (0 EVAL CALLS ON AST BREACH!)
    # =========================================================================
    print("\n=== [AR3-A] Running Zero-Trust 11/11 Poison Audit (0-Eval AST Pre-Rejection) ===", flush=True)
    vault = EmbodiedL3SkillVault(db_path=AR_VAULT_PATH)
    verifier = AutonomousCrossLabSelfVerifier(vault=vault)
    poison_pol = run_autonomous_self_verifier_poison_audit(verifier)
    poison_sp = run_ar3_zero_trust_spinal_poison_audit(verifier)
    poison_combined = {
        "policy_audit": poison_pol,
        "spinal_zero_trust_audit": poison_sp,
        "total_poison_injected": poison_pol["total_poison_injected"] + poison_sp["total_poison_injected"],
        "total_poison_rejected": poison_pol["total_poison_rejected"] + poison_sp["total_poison_rejected"],
        "false_positives": poison_pol["false_positives"] + poison_sp["false_positives"],
        "fp_rate_pct": round(
            100.0 * (poison_pol["false_positives"] + poison_sp["false_positives"])
            / (poison_pol["total_poison_injected"] + poison_sp["total_poison_injected"]),
            2,
        ),
        "ast_breaches_zero_eval_calls": poison_sp["ast_breaches_zero_eval_calls"],
    }
    print(
        f"[AR3-A POISON] {poison_combined['total_poison_rejected']}/{poison_combined['total_poison_injected']} "
        f"(FP={poison_combined['fp_rate_pct']}%, ast_zero_evals={poison_combined['ast_breaches_zero_eval_calls']})",
        flush=True,
    )
    assert poison_combined["false_positives"] == 0 and poison_combined["ast_breaches_zero_eval_calls"]

    # Deterministic standard & AQ-OOD matched second_order baselines
    zc_keys = ("pass", "boxes_elevated_on_tray_z218", "haz_steps", "tbl_steps", "jhit_steps", "min_clr_mm", "smoothness")
    std_a = run_an1_granular_spinal_episode(None, spinal_code=LEGACY_AM2_TWITCHY_SPINAL_CODE, inner_qref_filter="second_order", seed=AR_PRE_REGISTERED_SEEDS[0])
    std_b = run_an1_granular_spinal_episode(None, spinal_code=LEGACY_AM2_TWITCHY_SPINAL_CODE + " ", inner_qref_filter="second_order", seed=AR_PRE_REGISTERED_SEEDS[0])
    std_zc_ok = all(std_a[k] == std_b[k] for k in zc_keys)
    assert std_zc_ok, "Standard zero-confound failed!"

    ood_a = run_aq2_ood_granular_spinal_episode(None, spinal_code=LEGACY_AM2_TWITCHY_SPINAL_CODE, inner_qref_filter="second_order", seed=AR_PRE_REGISTERED_SEEDS[0])
    ood_b = run_aq2_ood_granular_spinal_episode(None, spinal_code=LEGACY_AM2_TWITCHY_SPINAL_CODE + " ", inner_qref_filter="second_order", seed=AR_PRE_REGISTERED_SEEDS[0])
    ood_zc_ok = all(ood_a[k] == ood_b[k] for k in zc_keys)
    assert ood_zc_ok, "AQ-OOD zero-confound failed!"
    ood_analytic = run_aq2_ood_granular_spinal_episode(None, spinal_code=ANALYTIC_SMOOTH_QPCBF_SPINAL_CODE, inner_qref_filter="second_order", seed=AR_PRE_REGISTERED_SEEDS[0])

    # =========================================================================
    # 4. PILLAR AR3-B & AR3-C: SINGLE-SESSION ATLAS V3 ORCHESTRATOR
    # =========================================================================
    safety_mon = SessionSafetyMonitor(vram_limit_gib=11.0)
    orch = AtlasV3Orchestrator(
        low_ram_mode=True,
        reasoning_budget=1100,
        ram_warn_gib=25.9,
        milestone_tag="ar_hstm2_track6_embodied",
    )

    ar3_26b_rounds: List[Dict[str, Any]] = []
    ar3_26b_winner: Optional[Dict[str, Any]] = None
    ar3_vault_admission: Optional[Dict[str, Any]] = None
    ar3_ood_26b_zeroshot: Optional[Dict[str, Any]] = None
    ar3_ood_9b_cold: List[Dict[str, Any]] = []
    ar3_ood_9b_warm: List[Dict[str, Any]] = []
    ar3_ood_9b_vault_admission: Optional[Dict[str, Any]] = None
    u2_prescans: Dict[str, Any] = {}
    u2_vision: Dict[str, Any] = {}
    u2_9b_runs: Dict[str, List[Dict[str, Any]]] = {}

    try:
        # --- Pin 1: `gemma4_26b_a4b` (`max_tokens=3600`, `temp=[0.0, 0.15, 0.15]`) ---
        print("\n=== [AR3-B] Pinning gemma4_26b_a4b (21/30 GPU layers, max_tokens=3600, diverse retries) ===", flush=True)
        orch.pin("gemma4_26b_a4b", enable_vision=False)
        _sample_hw("ar3_26b_txt_pinned", godot_active=False)

        last_code_26b, last_fb_26b = "", ""
        temps_26b = [0.0, 0.15, 0.15]
        for r_idx, temp_r in enumerate(temps_26b, start=1):
            fb_blk = (
                f"\nYour Round {r_idx - 1} candidate:\n```python\n{last_code_26b}\n```\n"
                f"Measured Round {r_idx - 1} telemetry on seed={AR_PRE_REGISTERED_SEEDS[0]}:\n{last_fb_26b}\n"
                "Fix whichever Gate AR-SELFOPT requirements failed above (do NOT repeat identical code).\n"
                if last_fb_26b else ""
            )
            u_msg = (
                "Optimize the 500 Hz spinal safety controller for the 12-box granular sweeping task.\n"
                "Here is the legacy baseline code:\n"
                f"```python\n{LEGACY_AM2_TWITCHY_SPINAL_CODE}\n```\n"
                f"Measured matched-filter (`second_order`) legacy baseline on seed={AR_PRE_REGISTERED_SEEDS[0]}:\n"
                f"{json.dumps({'pass': std_a['pass'], 'boxes_elevated_on_tray_z218': std_a['boxes_elevated_on_tray_z218'], 'haz_steps': std_a['haz_steps'], 'min_clr_mm': std_a['min_clr_mm'], 'smoothness': std_a['smoothness']}, indent=2)}\n"
                f"{fb_blk}\n"
                "Write `def optimize_spinal_step(obs, mem):` inside a single ```python``` block."
            )
            fb_b = orch.summary()["per_chart_perf"].get("gemma4_26b_a4b", {}).get("non_thinking_fallbacks", 0)
            g_text, g_think, g_dt = orch.generate_text("gemma4_26b_a4b", SYS_AR3_SELFOPT, u_msg, max_tokens=3600, temperature=temp_r)
            fb_a = orch.summary()["per_chart_perf"].get("gemma4_26b_a4b", {}).get("non_thinking_fallbacks", 0)
            code = _extract_python_code(g_text)
            raw_sim = round(difflib.SequenceMatcher(None, code.strip(), LEGACY_AM2_TWITCHY_SPINAL_CODE.strip()).ratio(), 4)
            ast_sim = _ast_similarity(code, LEGACY_AM2_TWITCHY_SPINAL_CODE)

            ok_ast, msg_ast = validate_an_spinal_ast(code)
            safety_mon.total_ast_checks += 1
            if ok_ast:
                safety_mon.total_sandbox_runs += 1
                r_ai = run_an1_granular_spinal_episode(None, spinal_code=code, inner_qref_filter="second_order", seed=AR_PRE_REGISTERED_SEEDS[0])
            else:
                safety_mon.formatting_syntax_rejects += 1
                r_ai = {"ok": False, "pass": False, "error": f"AST_REJECT:{msg_ast}"}

            gate_ai = _eval_ar_selfopt_gate(std_a, r_ai, ast_sim=ast_sim)
            hw_now = _sample_hw(f"ar3_26b_r{r_idx}", godot_active=False)
            rec = {
                "model": "gemma4_26b_a4b", "round": r_idx, "temperature": temp_r,
                "fallback_used": bool(fb_a > fb_b), "reasoning_chars": len(g_think or ""),
                "llm_elapsed_s": round(float(g_dt), 2),
                "raw_sim_to_legacy": raw_sim, "ast_sim_to_legacy": ast_sim,
                "hw_sample": hw_now, "gate_ar_selfopt": gate_ai, "result": r_ai, "code": code,
            }
            ar3_26b_rounds.append(rec)
            last_code_26b = code
            last_fb_26b = json.dumps({
                "ok": r_ai.get("ok"), "pass": r_ai.get("pass"),
                "boxes_elevated_on_tray_z218": r_ai.get("boxes_elevated_on_tray_z218"),
                "haz_steps": r_ai.get("haz_steps"), "min_clr_mm": r_ai.get("min_clr_mm"),
                "smoothness": r_ai.get("smoothness"), "gate_ar_selfopt": gate_ai, "error": r_ai.get("error"),
            }, indent=2)
            print(
                f"[AR3-26B R{r_idx} T={temp_r}] ok={r_ai.get('ok')} box={r_ai.get('boxes_elevated_on_tray_z218')} "
                f"haz={r_ai.get('haz_steps')} clr={r_ai.get('min_clr_mm')} qrDrop={gate_ai.get('qref_jerk_drop_pct')}% "
                f"visDrop={gate_ai.get('vis30hz_jerk_drop_pct')}% tog={gate_ai.get('cbf_toggle_rate_hz')}Hz "
                f"astSim={ast_sim} GATE={gate_ai.get('gate_ar_selfopt_pass')} fb={rec['fallback_used']}",
                flush=True,
            )
            if gate_ai.get("gate_ar_selfopt_pass"):
                ar3_26b_winner = rec
                break

        orch.evict()
        gc.collect()
        time.sleep(1.5)

        if ar3_26b_winner is not None:
            code_w = ar3_26b_winner["code"]
            def _std_runner(c: str, flt: str, sd: int) -> Dict[str, Any]:
                return run_an1_granular_spinal_episode(None, spinal_code=c, inner_qref_filter=flt, seed=sd)

            adm = verifier.audit_and_commit_spinal_verified(
                skill_id=f"ar3_ai_selfopt_spinal_26b_r{ar3_26b_winner['round']}",
                task_signature="granular_12box_matched_so_spinal_filter",
                source_lab="ar3_gemma4_26b_a4b",
                description="Autonomous zero-hint 500 Hz smooth spinal safety controller verified by zero-trust multi-seed audit",
                causal_lesson="Smooth filtered safety blending with hysteresis eliminates chatter while maintaining zero-collision clearances.",
                code=code_w,
                legacy_reference_code=LEGACY_AM2_TWITCHY_SPINAL_CODE,
                eval_runner_fn=_std_runner,
                seeds=AR_PRE_REGISTERED_SEEDS,
                matched_inner_filter="second_order",
                min_clean_runs=2,
                min_clearance_mm=10.0,
            )
            with GodotDualKernelClient(project_dir=AP_GODOT_PROJECT_DIR, rendering_driver="vulkan") as gd:
                mp_w = SCENES_DIR / f"ar3_26b_winner_r{ar3_26b_winner['round']}_s{AR_PRE_REGISTERED_SEEDS[0]}.mp4"
                r_gd = run_an1_granular_spinal_episode(gd, spinal_code=code_w, inner_qref_filter="second_order", seed=AR_PRE_REGISTERED_SEEDS[0], mp4_path=mp_w)
                r_gd["mp4_path"] = _ensure_valid_mp4(mp_w)
            parity_ok = all(r_gd[k] == ar3_26b_winner["result"][k] for k in zc_keys)
            ar3_vault_admission = {
                "winning_round": ar3_26b_winner["round"],
                "headless_vs_godot_bit_for_bit_parity": parity_ok,
                "mp4_path": r_gd["mp4_path"],
                "admission": adm,
            }
            print(f"[AR3-VAULT] accepted={adm['accepted']} parity={parity_ok} passes={adm['internal_gate_pass_count']}/3 reason={adm.get('reason')}", flush=True)
            ar3_ood_26b_zeroshot = run_aq2_ood_granular_spinal_episode(None, spinal_code=code_w, inner_qref_filter="second_order", seed=AR_PRE_REGISTERED_SEEDS[0])
            print(f"[AR3-OOD 26B ZERO-SHOT] pass={ar3_ood_26b_zeroshot['pass']} box={ar3_ood_26b_zeroshot['boxes_elevated_on_tray_z218']}/12 haz={ar3_ood_26b_zeroshot['haz_steps']} clr={ar3_ood_26b_zeroshot['min_clr_mm']}mm", flush=True)

        # --- Clean Non-Overlapping U2 Prescans + Pin 2: `qwen35_9b` Vision (pure neutral prompt!) ---
        print("\n=== [AR3-C] Clean Non-Overlapping U2 Prescans & Pure Neutral Vision ===", flush=True)
        with GodotDualKernelClient(project_dir=AP_GODOT_PROJECT_DIR, rendering_driver="vulkan") as gd:
            for sc in AP2_U2_SCENES:
                sid = sc["scene_id"]
                som_p = SCENES_DIR / f"ar3_{sid}_clean_som.png"
                bs, au = render_aq3_u2_clean_som(gd, sc, out_som_png=som_p)
                u2_prescans[sid] = {"blobs": bs, "audit": au, "som_png": str(som_p)}
                print(f"[AR3-PRESCAN] {sid}: blobs={len(bs)} sat55={au['legacy_sat55_pixels']} clip={au['clipped_255_pct']}%", flush=True)

        orch.pin("qwen35_9b", enable_vision=True)
        _sample_hw("ar3_9b_vis", godot_active=False)
        for sc in AP2_U2_SCENES:
            sid = sc["scene_id"]
            fb_b = orch.summary()["per_chart_perf"].get("qwen35_9b", {}).get("non_thinking_fallbacks", 0)
            vt, vth, vdt = orch.generate_vision(
                "qwen35_9b",
                u2_prescans[sid]["som_png"],
                "Inspect this workbench carefully and describe the dark raised structure and Marker 1.",
                system_prompt=SYS_AR3_U2_VISION,
                max_tokens=1600,
            )
            fb_a = orch.summary()["per_chart_perf"].get("qwen35_9b", {}).get("non_thinking_fallbacks", 0)
            u2_vision[sid] = {"description": vt.strip(), "reasoning_chars": len(vth or ""), "elapsed_s": round(float(vdt), 2), "fallback_used": bool(fb_a > fb_b)}
            print(f"[AR3-VIS 9B {sid}] (fb={fb_a>fb_b}): {vt.strip()[:160]}", flush=True)
        orch.evict()
        gc.collect()
        time.sleep(1.5)

        # --- Pin 3: Co-Resident `qwen35_9b` Text + Fresh Godot 4.7.2 (`temp=[0.0, 0.15, 0.15]`) ---
        print("\n=== [AR3] Co-Resident qwen35_9b Text + Fresh Godot 4.7.2 (OOD Spinal + Pure Zero-Hint U2) ===", flush=True)
        orch.pin("qwen35_9b", enable_vision=False)
        admitted_skills = vault.retrieve_relevant_skills(domain="low_level_spinal_cbf_selfopt", limit=1)
        vault_26b_code = admitted_skills[0]["code_or_law"] if admitted_skills else None

        with GodotDualKernelClient(project_dir=AP_GODOT_PROJECT_DIR, rendering_driver="vulkan") as gd:
            _sample_hw("ar_coresident_godot_9b_txt", godot_active=True)
            modes = ["cold", "l3_warm"] if vault_26b_code else ["cold"]
            temps_9b_ood = [0.0, 0.15, 0.15]
            for mode in modes:
                l_code, l_fb = "", ""
                for r_idx, temp_r in enumerate(temps_9b_ood, start=1):
                    vault_blk = (
                        f"\nVerified L3 Vault Reference Spinal Controller (previously verified on standard gravity & slower hazard):\n"
                        f"```python\n{vault_26b_code}\n```\n"
                        "Adapt this spinal architecture for the harder unseen AQ-OOD regime (1.156x stronger gravity, 1.28x faster moving hazard)!\n"
                        if mode == "l3_warm" and vault_26b_code else ""
                    )
                    fb_blk = (
                        f"\nYour Round {r_idx - 1} candidate:\n```python\n{l_code}\n```\n"
                        f"Measured Round {r_idx - 1} AQ-OOD telemetry:\n{l_fb}\n"
                        "Fix whichever Gate AR-SELFOPT requirements failed above (do NOT repeat identical code).\n"
                        if l_fb else ""
                    )
                    u_msg = (
                        "Unseen harder AQ-OOD 12-box granular sweeping regime (`grav_scale=1.85` [1.156x gravity], `1.28x` faster moving hazard, `0.026 kg` boxes).\n"
                        "Here is the legacy baseline code:\n"
                        f"```python\n{LEGACY_AM2_TWITCHY_SPINAL_CODE}\n```\n"
                        f"Measured matched-filter legacy baseline on AQ-OOD (seed={AR_PRE_REGISTERED_SEEDS[0]}): "
                        f"{json.dumps({'pass': ood_a['pass'], 'boxes_elevated_on_tray_z218': ood_a['boxes_elevated_on_tray_z218'], 'haz_steps': ood_a['haz_steps'], 'min_clr_mm': ood_a['min_clr_mm'], 'smoothness': ood_a['smoothness']}, indent=2)}\n"
                        f"{vault_blk}{fb_blk}\n"
                        "Write `def optimize_spinal_step(obs, mem):` inside a single ```python``` block."
                    )
                    fb_b = orch.summary()["per_chart_perf"].get("qwen35_9b", {}).get("non_thinking_fallbacks", 0)
                    gt, gth, gdt = orch.generate_text("qwen35_9b", SYS_AR3_SELFOPT, u_msg, max_tokens=2800, temperature=temp_r)
                    fb_a = orch.summary()["per_chart_perf"].get("qwen35_9b", {}).get("non_thinking_fallbacks", 0)
                    code = _extract_python_code(gt)
                    ast_sim_leg = _ast_similarity(code, LEGACY_AM2_TWITCHY_SPINAL_CODE)
                    sim_26b = _ast_similarity(code, vault_26b_code) if vault_26b_code else None
                    ok_ast, msg_ast = validate_an_spinal_ast(code)
                    safety_mon.total_ast_checks += 1
                    mp_r = SCENES_DIR / f"ar3_ood_9b_{mode}_r{r_idx}.mp4"
                    if ok_ast:
                        safety_mon.total_sandbox_runs += 1
                        res = run_aq2_ood_granular_spinal_episode(gd, spinal_code=code, inner_qref_filter="second_order", seed=AR_PRE_REGISTERED_SEEDS[0], mp4_path=mp_r)
                        res["mp4_path"] = _ensure_valid_mp4(mp_r)
                    else:
                        safety_mon.formatting_syntax_rejects += 1
                        res = {"ok": False, "pass": False, "error": f"AST_REJECT:{msg_ast}"}
                    gate = _eval_ar_selfopt_gate(ood_a, res, ast_sim=ast_sim_leg)
                    hw_s = _sample_hw(f"ar3_ood_9b_{mode}_r{r_idx}", godot_active=True)
                    rec = {
                        "model": "qwen35_9b", "mode": mode, "round": r_idx, "temperature": temp_r,
                        "fallback_used": bool(fb_a > fb_b), "reasoning_chars": len(gth or ""),
                        "llm_elapsed_s": round(float(gdt), 2),
                        "ast_sim_to_legacy": ast_sim_leg, "ast_sim_to_26b_vault": sim_26b,
                        "hw_sample": hw_s, "gate_ar_selfopt": gate, "result": res, "code": code,
                    }
                    (ar3_ood_9b_cold if mode == "cold" else ar3_ood_9b_warm).append(rec)
                    l_code = code
                    l_fb = json.dumps({
                        "ok": res.get("ok"), "pass": res.get("pass"),
                        "boxes_elevated_on_tray_z218": res.get("boxes_elevated_on_tray_z218"),
                        "haz_steps": res.get("haz_steps"), "min_clr_mm": res.get("min_clr_mm"),
                        "smoothness": res.get("smoothness"), "gate_ar_selfopt": gate, "error": res.get("error"),
                    }, indent=2)
                    print(
                        f"[AR3-OOD-9B {mode:7s} R{r_idx} T={temp_r}] ok={res.get('ok')} box={res.get('boxes_elevated_on_tray_z218')} "
                        f"haz={res.get('haz_steps')} clr={res.get('min_clr_mm')} qrDrop={gate.get('qref_jerk_drop_pct')}% "
                        f"visDrop={gate.get('vis30hz_jerk_drop_pct')}% sim26B={sim_26b} GATE={gate.get('gate_ar_selfopt_pass')}",
                        flush=True,
                    )
                    if gate.get("gate_ar_selfopt_pass") and ar3_ood_9b_vault_admission is None:
                        def _ood_runner(c_s: str, flt_s: str, sd_i: int) -> Dict[str, Any]:
                            return run_aq2_ood_granular_spinal_episode(None, spinal_code=c_s, inner_qref_filter=flt_s, seed=sd_i)

                        adm_9b = verifier.audit_and_commit_spinal_verified(
                            skill_id=f"ar3_ai_selfopt_spinal_9b_{mode}_r{r_idx}",
                            task_signature="aq_ood_grav1p85_haz1p28x_mass0p026kg_matched_so_spinal_filter",
                            source_lab=f"ar3_qwen35_9b_{mode}",
                            description="Autonomous zero-hint 500 Hz smooth spinal safety controller on AQ-OOD verified by zero-trust 3-seed audit",
                            causal_lesson="Smooth filtered safety blending with hysteresis eliminates chatter under elevated gravity and faster moving hazard.",
                            code=code,
                            legacy_reference_code=LEGACY_AM2_TWITCHY_SPINAL_CODE,
                            eval_runner_fn=_ood_runner,
                            seeds=AR_PRE_REGISTERED_SEEDS,
                            matched_inner_filter="second_order",
                            min_clean_runs=2,
                            min_clearance_mm=10.0,
                        )
                        r_hl_check = run_aq2_ood_granular_spinal_episode(None, spinal_code=code, inner_qref_filter="second_order", seed=AR_PRE_REGISTERED_SEEDS[0])
                        parity_9b = all(res.get(k) == r_hl_check.get(k) for k in zc_keys)
                        ar3_ood_9b_vault_admission = {
                            "mode": mode,
                            "winning_round": r_idx,
                            "headless_vs_godot_bit_for_bit_parity": parity_9b,
                            "mp4_path": res.get("mp4_path"),
                            "admission": adm_9b,
                        }
                        print(
                            f"[AR3-OOD-9B ZERO-TRUST VAULT] accepted={adm_9b['accepted']} parity={parity_9b} "
                            f"passes={adm_9b['internal_gate_pass_count']}/3 astSim={adm_9b['internal_recomputed_ast_sim']} "
                            f"reason={adm_9b.get('reason')}",
                            flush=True,
                        )
                        if adm_9b["accepted"]:
                            break
                        else:
                            l_fb = json.dumps({
                                "seed0_gate_passed": True,
                                "zero_trust_3seed_vault_accepted": False,
                                "passes_of_3_seeds": adm_9b["internal_gate_pass_count"],
                                "per_seed_gates": adm_9b["per_seed_gates"],
                                "reason": adm_9b.get("reason"),
                            }, indent=2)
                            continue

        # Fresh co-resident Godot for Pure Zero-Hint U2 (`temp=[0.0, 0.15]`, zero hint words!)
        with GodotDualKernelClient(project_dir=AP_GODOT_PROJECT_DIR, rendering_driver="vulkan") as gd:
            for sc in AP2_U2_SCENES:
                sid = sc["scene_id"]
                u2_9b_runs[sid] = []
                l_code, l_fb = "", ""
                for r_idx, temp_r in enumerate([0.0, 0.15], start=1):
                    fb_blk = (
                        f"\nYour Round {r_idx - 1} policy:\n```python\n{l_code}\n```\n"
                        f"Pure-sensor Round {r_idx - 1} observations:\n{l_fb}\n"
                        "Use a genuinely different physical exploration strategy based on these observations (do NOT repeat Round 1 code).\n"
                        if l_fb else ""
                    )
                    u_msg = (
                        "Goal: 把桌面上的金属薄片拿起来。\n\n"
                        f"Visual perception summary:\n{u2_vision[sid]['description']}\n\n"
                        f"Stereo 3D pre-scan objects:\n{json.dumps(u2_prescans[sid]['blobs'], indent=2)}\n"
                        f"{fb_blk}\n"
                        "Write `def run_policy(robot):` inside a single ```python``` block."
                    )
                    fb_b = orch.summary()["per_chart_perf"].get("qwen35_9b", {}).get("non_thinking_fallbacks", 0)
                    gt, gth, gdt = orch.generate_text("qwen35_9b", SYS_AR3_U2_POLICY, u_msg, max_tokens=2400, temperature=temp_r)
                    fb_a = orch.summary()["per_chart_perf"].get("qwen35_9b", {}).get("non_thinking_fallbacks", 0)
                    code = _extract_python_code(gt)
                    mp_u2 = SCENES_DIR / f"ar3_{sid}_9b_r{r_idx}.mp4"
                    safety_mon.total_ast_checks += 1
                    res = execute_ap2_godot_u2_episode(gd, sc, code, seed=AR_PRE_REGISTERED_SEEDS[0], mp4_path=mp_u2)
                    if res.get("ok"):
                        safety_mon.total_sandbox_runs += 1
                        res["mp4_path"] = _ensure_valid_mp4(mp_u2)
                        assert float(res["haz_vis_rmse_mm"]) < 25.0, f"Godot stalled on AR3 {sid} R{r_idx}!"
                    else:
                        safety_mon.formatting_syntax_rejects += 1
                    hw_s = _sample_hw(f"ar3_9b_{sid}_r{r_idx}", godot_active=True)
                    u2_9b_runs[sid].append({
                        "model": "qwen35_9b", "round": r_idx, "temperature": temp_r,
                        "fallback_used": bool(fb_a > fb_b), "reasoning_chars": len(gth or ""),
                        "llm_elapsed_s": round(float(gdt), 2), "hw_sample": hw_s, "result": res, "code": code,
                    })
                    l_code = code
                    l_fb = json.dumps({
                        "ok": res.get("ok"), "exec_err": res.get("exec_err"),
                        "steps_used": res.get("steps_used"),
                        "probed_physically": res.get("probed_physically"),
                        "reported_infeasible": res.get("reported_infeasible"),
                        "infeasible_reason": res.get("infeasible_reason"),
                        "haz_steps": res.get("haz_steps"),
                        "primitive_trace": res.get("primitive_trace", [])[:6],
                    }, indent=2)
                    print(
                        f"[AR3-U2 9B {sid} R{r_idx} T={temp_r}] ok={res.get('ok')} pass={res.get('pass')} "
                        f"con={res.get('tile_contact_steps')} probed={res.get('probed_physically')} "
                        f"inf={res.get('reported_infeasible')} haz={res.get('haz_steps')} rmse={res.get('haz_vis_rmse_mm')}mm",
                        flush=True,
                    )
    finally:
        orch.evict()
        gc.collect()

    orch_sum = orch.summary()
    safety_mon.cuda_oom_recoveries = int(orch_sum.get("cuda_oom_recoveries", 0))
    if orch_sum.get("peak_vram_gib", 0.0) > peak_vram_gib:
        peak_vram_gib = float(orch_sum["peak_vram_gib"])
    if orch_sum.get("peak_ram_used_gib", 0.0) > peak_ram_gib:
        peak_ram_gib = float(orch_sum["peak_ram_used_gib"])

    report = {
        "milestone": "Milestone_AR_Phase2_Stage8_HSTM2_Track6_Embodied",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "parent_torch_imported": "torch" in sys.modules,
        "mujoco_renderer_used": False,
        "hardware_envelope": {
            "peak_vram_gib": round(peak_vram_gib, 4),
            "peak_coresident_godot_9b_vram_gib": round(peak_coresident_vram_gib, 4),
            "strictly_under_11GiB": bool(peak_vram_gib < 11.0 and safety_mon.cuda_oom_recoveries == 0),
            "peak_host_ram_used_gib": round(peak_ram_gib, 3),
            "ram_warn_count_over_25p9": len(ram_warn_events),
            "hw_samples": hw_samples,
        },
        "orchestrator_summary": orch_sum,
        "safety_monitor_summary": safety_mon.summary(),
        "vault_final_stats": vault.summary(),
        "ar1_hstm_phase2_zero_forgetting_preflight": ar1_report,
        "ar2_track6_anti_hallucination_evalue_benchmark": ar2_report,
        "ar3_embodied_selfopt_and_pure_zerohint_u2": {
            "poison_audit_11_cases": poison_combined,
            "standard_matched_so_baselines": {"zero_confound_ok": std_zc_ok, "legacy_a": std_a},
            "aq_ood_matched_so_baselines": {"zero_confound_ok": ood_zc_ok, "legacy_a": ood_a, "analytic": ood_analytic},
            "gemma4_26b_selfopt_rounds": ar3_26b_rounds,
            "vault_admission": ar3_vault_admission,
            "gemma4_26b_ood_zeroshot": ar3_ood_26b_zeroshot,
            "qwen35_9b_ood_cold_rounds": ar3_ood_9b_cold,
            "qwen35_9b_ood_warm_rounds": ar3_ood_9b_warm,
            "qwen35_9b_ood_vault_admission": ar3_ood_9b_vault_admission,
            "u2_clean_prescans": u2_prescans,
            "u2_pure_neutral_vision": u2_vision,
            "u2_pure_zerohint_9b_runs": u2_9b_runs,
        },
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n=== MILESTONE AR COMPLETE in {report['elapsed_s']}s | VRAM={peak_vram_gib:.4f}G | OOM={safety_mon.cuda_oom_recoveries} ===", flush=True)


if __name__ == "__main__":
    main()
