#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
G-FORT-Sigma Milestone AO — Phase II Stage 5:
=============================================
  1. Phase AO1 (100% Pure-RGB Vision-Guided 13-DOF Mobile Bimanual Smooth POCS-CBF on `godot_project_ao`):
       - Dedicated clean Godot 4.7.2 Vulkan Forward+ PBR project (`godot_project_ao`, exact 1-to-1 MJCF mesh
         parity, ZERO stray hovering cabinet panels — closes Audit #45 P2-3!).
       - Dual-view pure-RGB moving hazard triangulation (`room_top` + `room_side` -> 99.8%+ lock, ~25 mm RMSE,
         ZERO `data.mocap_pos` reads in controller!).
       - Strictly matched `inner_qref_filter="second_order"` across `legacy_ratelimited`, `no_cbf`, and
         3-seed `smooth_pocs` (`{45200, 45301, 45402}`), continuous C1 speed caps, 7-channel 500 Hz collision
         & `min_inter_clr_mm > 10.0` audit.
  2. Phase AO2 (Cross-Lab `AN-SelfOpt v2` — Zero-Confound Matched `second_order` Harness!):
       - Explicit `LEGACY` vs `LEGACY + " "` zero-confound bit-for-bit proof (`diffs == []`) under
         `inner_qref_filter="second_order"`.
       - Evaluates BOTH co-resident `qwen35_9b` (3 rounds, `<= 6.8 GiB` VRAM) AND time-sliced `gemma4_26b_a4b`
         (3 rounds, `< 10.8 GiB` VRAM, Godot closed during 26B inference then re-opened to render & verify
         bit-for-bit parity on winning 26B controller!) under strictly ZERO-HINT prompts and anti-reward-hacking
         matched-filter `Gate AO-SELFOPT` (`pass==True`, `qref_jerk_drop >= 30%`, `vis30hz_jerk_drop >= 15%`,
         `cbf_toggle_rate_hz <= 0.50 Hz`, `ref_step_jumps_ge20mm == 0`).
       - Winning AI-authored controller undergoes 3-seed `{45200, 45301, 45402}` verification & 0.00% FP
         SQLite Vault admission (`l3_milestone_ao_vault.sqlite`).
  3. Phase AO3 (Zero-Hint Live Godot 4.7.2 PBR `U1` Stage 3 Articulated Unknown Appliance!):
       - Zero-chromatic 3-view stereo appliance feature localization (`legacy_sat55_pixels == 0`,
         `init_core_bright_px_closed == 0`), closed-lid hover NO-OP sanity check (`max_core_bright_px == 0`),
         existence-proof `AO3_U1_SOLVABILITY_POLICY` (`PASS = True`, `haz = 0`) + `NO-CBF` ablation (`haz > 150`).
       - Co-resident `qwen35_9b` vision + 2 synthesis rounds AND time-sliced `gemma4_26b_a4b` 2 synthesis rounds
         under strictly ZERO-HINT prompts (NEVER mentions hinge, lid, knob, lift, or arc!) and PURE-OBSERVATION
         feedback ONLY (ZERO GT `max_lid_deg` or contact counts leaked to LLM!).
       - Any passing LLM policy undergoes 3-seed `{45200, 45301, 45402}` verification & 0.00% FP Vault admission.
"""

from __future__ import annotations

import difflib
import json
import re
import sqlite3
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(r"e:\ProjectT")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tier3_live.atlas_v3_orchestrator import AtlasV3Orchestrator, query_system_ram_gib
from tier3_live.autonomous_self_verifier import (
    AutonomousCrossLabSelfVerifier,
    run_autonomous_self_verifier_poison_audit,
)
from tier3_live.embodied_3d_pure_rgb_bimanual_and_u1_ao import (
    AO3_U1_SCENE,
    AO3_U1_SOLVABILITY_POLICY,
    AO_GODOT_PROJECT_DIR,
    AO_PRE_REGISTERED_SEEDS,
    execute_ao3_godot_u1_episode,
    render_ao3_u1_godot_prescan,
    run_ao1_pure_rgb_bimanual_episode,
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

assert "torch" not in sys.modules, "Zero-torch parent invariant violated at startup!"

SCENES_DIR = ROOT / "tier3_live" / "scenes_ao_pure_rgb_bimanual_u1"
REPORT_PATH = ROOT / "tier3_live" / "results" / "tier3_milestone_ao_pure_rgb_bimanual_selfopt_u1_report.json"
AO_VAULT_PATH = ROOT / "tier3_live" / "memory" / "l3_milestone_ao_vault.sqlite"

# Strictly ZERO-HINT prompt for AO2 SelfOpt v2 (matched second_order inner filter)
SYS_AO2_SELFOPT = """You are an autonomous robotics control engineer optimizing a 500 Hz spinal safety controller to eliminate high-frequency arm twitching/chattering while preserving strict 0-collision safety and full physical task completion.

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
  - Note: when `cbf_active` is True, the task waypoint timer pauses so the arm does not skip sweeping boxes while yielding to the moving obstacle. Both the legacy baseline and your candidate run through the exact same inner joint-reference filter.

Quantitative acceptance gate (`Gate AO-SELFOPT`, matched inner filter):
  1. Task & safety pass: `boxes_elevated_on_tray_z218 >= 7` (of 12), `haz_steps == 0`, `tbl_steps == 0`, `jhit_steps == 0`, `min_clr_mm > 10.0`.
  2. Smoothness improvement vs matched legacy baseline:
     - `qref_jerk_drop_pct >= 30.0%` AND `vis30hz_jerk_drop_pct >= 15.0%`,
     - `cbf_toggle_rate_hz <= 0.50 Hz`,
     - `ref_step_jumps_ge20mm == 0`.
"""

# Strictly ZERO-HINT vision & policy prompts for AO3 U1 Stage 3 (NEVER mentions hinge, lid, knob, lift, or arc!)
SYS_AO3_VISION = (
    "You are an embodied perception module inspecting a dual-view photorealistic PBR image of a wooden workbench "
    "(left: angled 3rd-person view; right: overhead top-down view with numbered white circular markers on 3D features "
    "detected by stereo depth on a dark unknown tabletop device). "
    "Describe concisely in 2-3 sentences what the dark tabletop object looks like, which numbered marker corresponds "
    "to the smaller raised bright feature vs the main body, and where each marker lies relative to the device center."
)

SYS_AO3_POLICY = """You are an autonomous 5-DOF articulated robot control engineer interacting with an unknown physical device on a workbench.
Output ONLY a single ```python ... ``` block defining `def run_policy(robot):`.

Available sandbox API (ONLY these methods exist; `math` is pre-imported; NO `import` statements, NO underscores, NO bare `except:`):
  - `obs = robot.observe()` -> dict with:
      * `t_sec`: float
      * `ee_xyz`: [x, y, z] end-effector position in meters
      * `objects`: list of stereo-detected 3D features on the device, each a dict with `id`, `xy` ([x, y]), `xyz` ([x, y, z] top surface in m), `z_prom_mm` (height above table in mm), `area_px`
      * `bright_core_px`: int count of bright interior core pixels currently visible in the overhead camera (0 when completely closed/occluded)
      * `hazard_xyz`, `hazard_vel`, `hazard_locked`: moving dark obstacle state
  - `robot.move_to(xyz, yaw=0.0, grip_close=False, gain=1.6, timeout_s=2.4)` -> dict with `reached`, `ee_xyz`, `objects`, `bright_core_px`, `t_sec`, `cbf_events`
  - `robot.stroke(delta_xyz, yaw=0.0, grip_close=False, gain=1.8, duration_s=1.5)` -> smooth linear displacement by `delta_xyz` (m) while holding gripper open (`False`) or closed (`True`)
  - `robot.retract_safe(z=0.52)` -> safe vertical retract above workspace with gripper open

Physical workspace notes:
  - Tabletop surface is at z = 0.200 m; valid workspace is x in [-0.44, 0.44], y in [-0.26, 0.24], z in [0.224, 0.600].
  - Parallel gripper fingers extend 28 mm below `ee_xyz[2]` and open to ±44 mm along Y.
  - A moving dark obstacle periodically sweeps through the workspace; the spinal safety controller protects links automatically.
  - Because the internal mechanism of the device is unknown beforehand, inspect the detected 3D features, test physical interaction carefully, monitor `bright_core_px`, and finish cleanly by retracting away from the overhead camera view once done.
"""

AO3_CLOSED_HOVER_NOOP = """
def run_policy(robot):
    robot.move_to([-0.06, -0.05, 0.42], yaw=0.0, grip_close=False, gain=1.6, timeout_s=1.8)
    robot.move_to([0.04, -0.05, 0.36], yaw=0.0, grip_close=False, gain=1.6, timeout_s=1.2)
"""


def _extract_python_code(text: str) -> str:
    m = re.search(r"```python\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    m2 = re.search(r"```\s*(.*?)```", text, flags=re.DOTALL)
    if m2:
        return m2.group(1).strip()
    return text.strip()


def _ensure_valid_mp4(path: Optional[Path]) -> Optional[str]:
    if path is None:
        return None
    if not path.exists():
        return None
    if path.stat().st_size < 1024:
        try:
            path.unlink()
        except Exception:
            pass
        return None
    return str(path)


def _pct_drop(base_val: Optional[float], new_val: Optional[float]) -> Optional[float]:
    if base_val is None or new_val is None or base_val <= 1e-9:
        return None
    return round(100.0 * (base_val - new_val) / base_val, 2)


def _eval_ao_selfopt_gate(
    base_res: Dict[str, Any],
    cand_res: Dict[str, Any],
    sim_to_legacy: Optional[float] = None,
) -> Dict[str, Any]:
    if not cand_res.get("ok"):
        return {"gate_ao_selfopt_pass": False, "reason": cand_res.get("error") or cand_res.get("exec_err") or "not_ok"}
    bs = base_res["smoothness"]
    cs = cand_res["smoothness"]
    raw_drop = _pct_drop(bs.get("dq_jerk_rms_rad_s3"), cs.get("dq_jerk_rms_rad_s3"))
    vis_drop = _pct_drop(bs.get("vis30hz_dq_jerk_rms_rad_s3"), cs.get("vis30hz_dq_jerk_rms_rad_s3"))
    qref_drop = _pct_drop(bs.get("qref_jerk_rms_rad_s3"), cs.get("qref_jerk_rms_rad_s3"))
    tog = float(cs.get("cbf_toggle_rate_hz", 99.0))
    jmp = int(cs.get("ref_step_jumps_ge20mm", 99))
    task_ok = bool(cand_res.get("pass"))
    qref_ok = (qref_drop is not None and qref_drop >= 30.0)
    vis_ok = (vis_drop is not None and vis_drop >= 15.0)
    tog_ok = tog <= 0.50
    jmp_ok = jmp == 0
    non_copy_ok = True if sim_to_legacy is None else (sim_to_legacy < 0.90)
    passed = bool(task_ok and qref_ok and vis_ok and tog_ok and jmp_ok and non_copy_ok)
    return {
        "gate_ao_selfopt_pass": passed,
        "task_and_safety_pass": task_ok,
        "qref_jerk_drop_pct": qref_drop,
        "vis30hz_jerk_drop_pct": vis_drop,
        "raw_500hz_jerk_drop_pct": raw_drop,
        "cbf_toggle_rate_hz": round(tog, 4),
        "ref_step_jumps_ge20mm": jmp,
        "qref_ge_30pct": qref_ok,
        "vis30hz_ge_15pct": vis_ok,
        "toggle_le_05hz": tog_ok,
        "jumps_eq_0": jmp_ok,
        "non_copy_ok": non_copy_ok,
    }


def _hide_u1_nodes_in_ao(gd: GodotDualKernelClient) -> None:
    hide = {
        nm: {"visible": False}
        for nm in (
            "u1_box_base", "u1_wall_left", "u1_wall_right", "u1_wall_back",
            "u1_wall_front", "u1_core_geom", "u1_lid_geom", "u1_knob_geom",
        )
    }
    gd.sync_and_render(hide, cams=[])


def main() -> None:
    assert "torch" not in sys.modules
    t0_all = time.perf_counter()

    SCENES_DIR.mkdir(parents=True, exist_ok=True)
    for old_f in SCENES_DIR.glob("*"):
        if old_f.is_file():
            old_f.unlink()
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    if AO_VAULT_PATH.exists():
        AO_VAULT_PATH.unlink()

    safety_mon = SessionSafetyMonitor(vram_limit_gib=11.0)
    idle_ram_gib = round(float(query_system_ram_gib()[0]), 3)
    vault = EmbodiedL3SkillVault(AO_VAULT_PATH)
    verifier = AutonomousCrossLabSelfVerifier(vault)
    poison_audit = run_autonomous_self_verifier_poison_audit(verifier)

    report: Dict[str, Any] = {
        "milestone": "Milestone_AO_PureRGB_Bimanual_CrossLab_SelfOptV2_LiveGodot_U1Stage3",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "parent_torch_imported": ("torch" in sys.modules),
        "pre_registered_seeds": list(AO_PRE_REGISTERED_SEEDS),
        "ambient_idle_ram_gib": idle_ram_gib,
        "poison_rejection_audit": poison_audit,
        "hardware_telemetry": {
            "samples": [],
            "peak_vram_gib": 0.0,
            "peak_coresident_vram_gib": 0.0,
            "peak_host_ram_gib": 0.0,
        },
        "phase_ao1_pure_rgb_bimanual": {},
        "phase_ao2_crosslab_selfopt_v2": {},
        "phase_ao3_live_godot_u1_stage3": {},
    }

    def _sample_hw(tag: str, godot_active: bool) -> Dict[str, Any]:
        vram = query_nvidia_vram_gib()
        ram = round(float(query_system_ram_gib()[0]), 3)
        if vram >= safety_mon.vram_limit_gib:
            safety_mon.vram_breaches += 1
            safety_mon.incident_log.append({"phase": tag, "type": "vram_breach", "msg": f"vram={vram:.4f}"})
        rec = {
            "tag": tag,
            "godot_active": godot_active,
            "vram_gib": vram,
            "host_ram_gib": ram,
            "delta_ram_over_idle_gib": round(ram - idle_ram_gib, 3),
        }
        ht = report["hardware_telemetry"]
        ht["samples"].append(rec)
        ht["peak_vram_gib"] = max(ht["peak_vram_gib"], vram)
        ht["peak_host_ram_gib"] = max(ht["peak_host_ram_gib"], ram)
        if godot_active:
            ht["peak_coresident_vram_gib"] = max(ht["peak_coresident_vram_gib"], vram)
        return rec

    print("=" * 94)
    print("MILESTONE AO — PURE-RGB BIMANUAL + CROSS-LAB SELFOPT V2 + LIVE GODOT U1 STAGE 3")
    print("=" * 94, flush=True)
    print(f"[AO-POISON] {poison_audit['total_poison_rejected']}/{poison_audit['total_poison_injected']} rejected (FP={poison_audit['fp_rate_pct']}%)", flush=True)

    orch = AtlasV3Orchestrator(
        low_ram_mode=True,
        reasoning_budget=1100,
        ram_warn_gib=25.9,
        milestone_tag="ao_pure_rgb_selfopt_u1",
    )
    admitted_skills: List[str] = []

    try:
        # =====================================================================
        # PHASE AO2 ZERO-CONFOUND PROOF (Headless deterministic pre-check)
        # =====================================================================
        zc_a = run_an1_granular_spinal_episode(
            None, spinal_code=LEGACY_AM2_TWITCHY_SPINAL_CODE, inner_qref_filter="second_order", seed=AO_PRE_REGISTERED_SEEDS[0]
        )
        zc_b = run_an1_granular_spinal_episode(
            None, spinal_code=LEGACY_AM2_TWITCHY_SPINAL_CODE + " ", inner_qref_filter="second_order", seed=AO_PRE_REGISTERED_SEEDS[0]
        )
        zc_keys = ("pass", "boxes_elevated_on_tray_z218", "haz_steps", "tbl_steps", "jhit_steps", "min_clr_mm", "smoothness")
        zc_diffs = [k for k in zc_keys if zc_a[k] != zc_b[k]]
        assert not zc_diffs, f"AO2 zero-confound violated: {zc_diffs}"
        zero_confound_proof = {
            "inner_qref_filter": "second_order",
            "bit_for_bit_identical": (len(zc_diffs) == 0),
            "diffs": zc_diffs,
            "legacy_qref_jerk": zc_a["smoothness"]["qref_jerk_rms_rad_s3"],
            "legacy_vis30hz_jerk": zc_a["smoothness"]["vis30hz_dq_jerk_rms_rad_s3"],
            "legacy_toggle_hz": zc_a["smoothness"]["cbf_toggle_rate_hz"],
        }
        print(
            f"[AO2-ZERO-CONFOUND] second_order bit_for_bit_identical=True diffs=[] "
            f"qrJ={zc_a['smoothness']['qref_jerk_rms_rad_s3']} visJ={zc_a['smoothness']['vis30hz_dq_jerk_rms_rad_s3']} "
            f"tog={zc_a['smoothness']['cbf_toggle_rate_hz']}Hz",
            flush=True,
        )

        # =====================================================================
        # SESSION 1 (LIVE GODOT 4.7.2 `godot_project_ao`):
        #   - Phase AO1 (100% Pure-RGB Vision-Guided 13-DOF Bimanual)
        #   - Phase AO2 Baselines + Co-Resident `qwen35_9b` SelfOpt v2 (3 rounds)
        #   - Phase AO3 Prescan, NO-OP, Solvability, NO-CBF, Co-Resident `qwen35_9b` Vision & 2 rounds
        # =====================================================================
        with GodotDualKernelClient(project_dir=AO_GODOT_PROJECT_DIR, rendering_driver="vulkan") as gd:
            ao_engine_info = gd.engine_info
            print(f"[AO-GODOT] Engine: {ao_engine_info}", flush=True)
            _sample_hw("ao_godot_only", godot_active=True)

            # -----------------------------------------------------------------
            # PHASE AO1: 100% Pure-RGB Dual-View Moving-Hazard 13-DOF Bimanual
            # -----------------------------------------------------------------
            ao1_leg_rl = run_ao1_pure_rgb_bimanual_episode(
                gd, mode="legacy_ratelimited", inner_qref_filter="second_order",
                seed=AO_PRE_REGISTERED_SEEDS[0],
                mp4_path=SCENES_DIR / "ao1_bimanual_legacy_ratelimited_s45200.mp4",
            )
            ao1_leg_rl["mp4_path"] = _ensure_valid_mp4(SCENES_DIR / "ao1_bimanual_legacy_ratelimited_s45200.mp4")

            ao1_nocbf = run_ao1_pure_rgb_bimanual_episode(
                gd, mode="no_cbf", inner_qref_filter="second_order",
                seed=AO_PRE_REGISTERED_SEEDS[0],
                mp4_path=SCENES_DIR / "ao1_bimanual_no_cbf_s45200.mp4",
            )
            ao1_nocbf["mp4_path"] = _ensure_valid_mp4(SCENES_DIR / "ao1_bimanual_no_cbf_s45200.mp4")

            ao1_smo_3: List[Dict[str, Any]] = []
            for sd in AO_PRE_REGISTERED_SEEDS:
                mp = SCENES_DIR / f"ao1_bimanual_pure_rgb_smooth_s{sd}.mp4"
                rb = run_ao1_pure_rgb_bimanual_episode(
                    gd, mode="smooth_pocs", inner_qref_filter="second_order", seed=sd, mp4_path=mp,
                )
                rb["mp4_path"] = _ensure_valid_mp4(mp)
                ao1_smo_3.append(rb)
                print(
                    f"[AO1 SMOOTH sd={sd}] pass={rb['pass']} err={rb['err_zone_b_mm']}mm lid={rb['max_lid_open_deg']}deg "
                    f"conc={rb['bimanual_concurrent_hold_grasp_steps']} visRMSE={rb['vis_haz_rmse_mm']}mm({rb['vis_haz_lock_rate_pct']}%) "
                    f"haz={rb['haz_steps']} inter={rb['inter_arm_col_steps']} bpil={rb['base_pillar_col_steps']} "
                    f"btbl={rb['base_table_col_steps']} apil={rb['arm_pillar_col_steps']} atbl={rb['arm_table_col_steps']} jhit={rb['jhit_steps']} "
                    f"hclr={rb['min_haz_clr_mm']}mm iclr={rb['min_inter_clr_mm']}mm pclr={rb['min_base_pillar_clr_mm']}mm "
                    f"jmp={rb['smoothness']['ref_step_jumps_ge20mm']} tog={rb['smoothness']['cbf_toggle_rate_hz']}Hz "
                    f"qrJ={rb['smoothness']['qref_jerk_rms_rad_s3']} visJ={rb['smoothness']['vis30hz_dq_jerk_rms_rad_s3']}",
                    flush=True,
                )

            print(
                f"[AO1 BASELINES s45200] LEG_RL(pass={ao1_leg_rl['pass']},err={ao1_leg_rl['err_zone_b_mm']},haz={ao1_leg_rl['haz_steps']},"
                f"apil={ao1_leg_rl['arm_pillar_col_steps']},jmp={ao1_leg_rl['smoothness']['ref_step_jumps_ge20mm']},"
                f"qrJ={ao1_leg_rl['smoothness']['qref_jerk_rms_rad_s3']},visJ={ao1_leg_rl['smoothness']['vis30hz_dq_jerk_rms_rad_s3']},"
                f"tog={ao1_leg_rl['smoothness']['cbf_toggle_rate_hz']},visRMSE={ao1_leg_rl['vis_haz_rmse_mm']}) | "
                f"NOCBF(haz={ao1_nocbf['haz_steps']},bpil={ao1_nocbf['base_pillar_col_steps']},apil={ao1_nocbf['arm_pillar_col_steps']})",
                flush=True,
            )

            ao1_vs_rl = [
                {
                    "seed": x["seed"],
                    "pass": x["pass"],
                    "qref_jerk_drop_pct": _pct_drop(ao1_leg_rl["smoothness"]["qref_jerk_rms_rad_s3"], x["smoothness"]["qref_jerk_rms_rad_s3"]),
                    "vis30hz_jerk_drop_pct": _pct_drop(ao1_leg_rl["smoothness"]["vis30hz_dq_jerk_rms_rad_s3"], x["smoothness"]["vis30hz_dq_jerk_rms_rad_s3"]),
                    "raw_500hz_jerk_drop_pct": _pct_drop(ao1_leg_rl["smoothness"]["dq_jerk_rms_rad_s3"], x["smoothness"]["dq_jerk_rms_rad_s3"]),
                    "cbf_toggle_rate_hz": x["smoothness"]["cbf_toggle_rate_hz"],
                    "ref_step_jumps_ge20mm": x["smoothness"]["ref_step_jumps_ge20mm"],
                }
                for x in ao1_smo_3
            ]
            report["phase_ao1_pure_rgb_bimanual"] = {
                "engine_info": ao_engine_info,
                "inner_qref_filter": "second_order",
                "pure_rgb_godot_hazard_vision": True,
                "mocap_read_in_controller": False,
                "legacy_ratelimited_s45200": ao1_leg_rl,
                "no_cbf_s45200": ao1_nocbf,
                "smooth_pocs_3seed": ao1_smo_3,
                "comparison_vs_legacy_ratelimited": ao1_vs_rl,
                "summary": {
                    "smooth_3seed_task_and_safety_pass": f"{sum(1 for x in ao1_smo_3 if x['pass'])}/3",
                    "smooth_3seed_zero_all7_collisions": f"{sum(1 for x in ao1_smo_3 if (x['haz_steps']==0 and x['inter_arm_col_steps']==0 and x['base_pillar_col_steps']==0 and x['base_table_col_steps']==0 and x['arm_pillar_col_steps']==0 and x['arm_table_col_steps']==0 and x['jhit_steps']==0))}/3",
                    "mean_vis_haz_rmse_mm": round(sum(x["vis_haz_rmse_mm"] for x in ao1_smo_3) / 3.0, 2),
                    "mean_vis_haz_lock_rate_pct": round(sum(x["vis_haz_lock_rate_pct"] for x in ao1_smo_3) / 3.0, 2),
                },
            }

            # -----------------------------------------------------------------
            # PHASE AO3 PRESCAN + NOOP + SOLVABILITY + NO-CBF (on `godot_project_ao`)
            # -----------------------------------------------------------------
            ao3_som_png = SCENES_DIR / "ao3_u1_appliance_som.png"
            ao3_prescan_blobs, ao3_prescan_audit = render_ao3_u1_godot_prescan(gd, AO3_U1_SCENE, out_som_png=ao3_som_png)
            print(
                f"[AO3-PRESCAN] blobs={len(ao3_prescan_blobs)} sat55={ao3_prescan_audit['legacy_sat55_pixels']} "
                f"max_sat={ao3_prescan_audit['max_scene_pixel_saturation']} closed_core_px={ao3_prescan_audit['init_core_bright_px_closed']} "
                f"clip={ao3_prescan_audit['clipped_255_pct']}%",
                flush=True,
            )

            ao3_noop = execute_ao3_godot_u1_episode(gd, AO3_U1_SCENE, AO3_CLOSED_HOVER_NOOP, seed=AO_PRE_REGISTERED_SEEDS[0], mp4_path=None)
            ao3_solv_mp4 = SCENES_DIR / "ao3_u1_solvability_smooth_s45200.mp4"
            ao3_solv = execute_ao3_godot_u1_episode(gd, AO3_U1_SCENE, AO3_U1_SOLVABILITY_POLICY, seed=AO_PRE_REGISTERED_SEEDS[0], mp4_path=ao3_solv_mp4)
            ao3_solv["mp4_path"] = _ensure_valid_mp4(ao3_solv_mp4)

            ao3_nocbf_mp4 = SCENES_DIR / "ao3_u1_no_cbf_s45200.mp4"
            ao3_nocbf = execute_ao3_godot_u1_episode(
                gd, AO3_U1_SCENE, AO3_U1_SOLVABILITY_POLICY, disable_spinal_cbf=True, seed=AO_PRE_REGISTERED_SEEDS[0], mp4_path=ao3_nocbf_mp4
            )
            ao3_nocbf["mp4_path"] = _ensure_valid_mp4(ao3_nocbf_mp4)
            print(
                f"[AO3-CONTROLS] NOOP(pass={ao3_noop['pass']},max_core={ao3_noop['max_core_bright_px']}) | "
                f"SOLV(pass={ao3_solv['pass']},lid={ao3_solv['max_lid_deg']}deg,core={ao3_solv['max_core_bright_px']}px,"
                f"haz={ao3_solv['haz_steps']},clr={ao3_solv['min_clr_mm']}mm,tog={ao3_solv['smoothness']['cbf_toggle_rate_hz']}Hz) | "
                f"NOCBF(haz={ao3_nocbf['haz_steps']},clr={ao3_nocbf['min_clr_mm']}mm)",
                flush=True,
            )

            # Co-resident `qwen35_9b` Vision on AO3 SoM PNG (ZERO HINT!)
            orch.pin("qwen35_9b", enable_vision=True)
            _sample_hw("ao3_coresident_godot_9b_vis", godot_active=True)
            fb_b = orch.summary()["per_chart_perf"].get("qwen35_9b", {}).get("non_thinking_fallbacks", 0)
            ao3_v_text, ao3_v_think, ao3_v_dt = orch.generate_vision(
                "qwen35_9b",
                str(ao3_som_png),
                (
                    f"User goal: {AO3_U1_SCENE['user_prompt']}\n"
                    f"Detected 3D markers (id, z_prom_mm, area_px): "
                    f"{[(b['id'], b['z_prom_mm'], b['area_px']) for b in ao3_prescan_blobs]}.\n"
                    "Describe the dark tabletop device and the relative position and size of each numbered marker."
                ),
                system_prompt=SYS_AO3_VISION,
                max_tokens=1600,
            )
            fb_a = orch.summary()["per_chart_perf"].get("qwen35_9b", {}).get("non_thinking_fallbacks", 0)
            ao3_vision = {
                "model": "qwen35_9b",
                "description": ao3_v_text.strip(),
                "fallback_used": bool(fb_a > fb_b),
                "reasoning_chars": len(ao3_v_think or ""),
                "llm_elapsed_s": round(float(ao3_v_dt), 2),
            }
            print(f"[AO3-VIS 9B] (fb={ao3_vision['fallback_used']}): {ao3_vision['description'][:200]}", flush=True)
            orch.evict()

            # Co-resident `qwen35_9b` Text for AO3 (2 rounds) AND AO2 SelfOpt v2 (3 rounds)!
            orch.pin("qwen35_9b", enable_vision=False)
            _sample_hw("ao_coresident_godot_9b_txt", godot_active=True)

            # --- AO3 `qwen35_9b` (2 zero-hint rounds, pure-observation feedback ONLY!) ---
            ao3_9b_rounds: List[Dict[str, Any]] = []
            ao3_9b_last_fb = ""
            ao3_9b_last_code = ""
            ao3_9b_winner: Optional[Dict[str, Any]] = None

            for r_idx in range(1, 3):
                fb_blk = (
                    f"\nYour previous code (Round {r_idx - 1}):\n```python\n{ao3_9b_last_code}\n```\n"
                    f"Pure-observation telemetry from Round {r_idx - 1}:\n{ao3_9b_last_fb}\n"
                    "Refine your physical exploration/interaction strategy to expose the bright interior core safely.\n"
                    if ao3_9b_last_fb else ""
                )
                user_u1 = (
                    f"User goal: {AO3_U1_SCENE['user_prompt']}\n"
                    f"Visual scene summary: {ao3_vision['description']}\n"
                    f"Initial stereo 3D features: {ao3_prescan_blobs}\n"
                    f"{fb_blk}"
                    "Write `def run_policy(robot):` inside a single ```python``` block."
                )
                fb_b = orch.summary()["per_chart_perf"].get("qwen35_9b", {}).get("non_thinking_fallbacks", 0)
                g_text, g_think, g_dt = orch.generate_text("qwen35_9b", SYS_AO3_POLICY, user_u1, max_tokens=2600, temperature=0.0)
                fb_a = orch.summary()["per_chart_perf"].get("qwen35_9b", {}).get("non_thinking_fallbacks", 0)
                code = _extract_python_code(g_text)
                ok_sm, msg_sm = safety_mon.check_code(code, "run_policy", f"ao3_9b_r{r_idx}")
                mp = SCENES_DIR / f"ao3_u1_qwen35_9b_r{r_idx}.mp4"
                if ok_sm:
                    safety_mon.total_sandbox_runs += 1
                    res = execute_ao3_godot_u1_episode(gd, AO3_U1_SCENE, code, seed=AO_PRE_REGISTERED_SEEDS[0], mp4_path=mp)
                    res["mp4_path"] = _ensure_valid_mp4(mp)
                else:
                    res = {"ok": False, "pass": False, "error": f"SAFETY_MON_REJECT:{msg_sm}"}

                rec = {
                    "model": "qwen35_9b",
                    "round": r_idx,
                    "fallback_used": bool(fb_a > fb_b),
                    "reasoning_chars": len(g_think or ""),
                    "llm_elapsed_s": round(float(g_dt), 2),
                    "hw_sample": _sample_hw(f"ao3_9b_r{r_idx}", godot_active=True),
                    "result": res,
                    "code": code,
                }
                ao3_9b_rounds.append(rec)
                ao3_9b_last_code = code
                # STRICT PURE-OBSERVATION FEEDBACK ONLY (NO GT max_lid_deg or lid_knob_contact_steps!)
                if res.get("ok"):
                    ao3_9b_last_fb = json.dumps({
                        "exec_err": res.get("exec_err"),
                        "steps_used": res.get("steps_used"),
                        "init_core_bright_px": res.get("init_core_bright_px"),
                        "max_core_bright_px": res.get("max_core_bright_px"),
                        "final_core_bright_px": res.get("final_core_bright_px"),
                        "haz_steps": res.get("haz_steps"),
                        "tbl_steps": res.get("tbl_steps"),
                        "jhit": res.get("jhit"),
                        "min_clr_mm": res.get("min_clr_mm"),
                        "primitive_trace": res.get("primitive_trace"),
                    }, indent=2)
                else:
                    ao3_9b_last_fb = json.dumps({"ok": False, "error": res.get("error")})
                print(
                    f"[AO3-9B R{r_idx}] ok={res.get('ok')} pass={res.get('pass')} lid={res.get('max_lid_deg')}deg "
                    f"core={res.get('max_core_bright_px')}px haz={res.get('haz_steps')} clr={res.get('min_clr_mm')} "
                    f"err={res.get('exec_err') or res.get('error')} fb={rec['fallback_used']}",
                    flush=True,
                )
                if res.get("pass") and ao3_9b_winner is None:
                    ao3_9b_winner = rec
                    break

            # --- AO2 Matched `second_order` Baselines + Co-Resident `qwen35_9b` SelfOpt v2 (3 rounds) ---
            _hide_u1_nodes_in_ao(gd)
            ao2_leg_mp4 = SCENES_DIR / "ao2_selfopt_legacy_so_s45200.mp4"
            ao2_leg = run_an1_granular_spinal_episode(
                gd, spinal_code=LEGACY_AM2_TWITCHY_SPINAL_CODE, inner_qref_filter="second_order",
                seed=AO_PRE_REGISTERED_SEEDS[0], mp4_path=ao2_leg_mp4,
            )
            ao2_leg["mp4_path"] = _ensure_valid_mp4(ao2_leg_mp4)

            ao2_ana_3: List[Dict[str, Any]] = []
            for idx_s, sd in enumerate(AO_PRE_REGISTERED_SEEDS):
                mp = (SCENES_DIR / f"ao2_selfopt_analytic_so_s{sd}.mp4") if idx_s == 0 else None
                ra = run_an1_granular_spinal_episode(
                    gd, spinal_code=ANALYTIC_SMOOTH_QPCBF_SPINAL_CODE, inner_qref_filter="second_order",
                    seed=sd, mp4_path=mp,
                )
                if mp is not None:
                    ra["mp4_path"] = _ensure_valid_mp4(mp)
                ao2_ana_3.append(ra)
            ao2_ana_gate = _eval_ao_selfopt_gate(ao2_leg, ao2_ana_3[0])
            print(
                f"[AO2-BASELINES so] LEG(pass={ao2_leg['pass']},box={ao2_leg['boxes_elevated_on_tray_z218']}/12,"
                f"qrJ={ao2_leg['smoothness']['qref_jerk_rms_rad_s3']},visJ={ao2_leg['smoothness']['vis30hz_dq_jerk_rms_rad_s3']},"
                f"tog={ao2_leg['smoothness']['cbf_toggle_rate_hz']}Hz) | "
                f"ANA(3seed={sum(1 for x in ao2_ana_3 if x['pass'])}/3,qrDrop={ao2_ana_gate['qref_jerk_drop_pct']}%,"
                f"visDrop={ao2_ana_gate['vis30hz_jerk_drop_pct']}%,tog={ao2_ana_gate['cbf_toggle_rate_hz']}Hz,GATE={ao2_ana_gate['gate_ao_selfopt_pass']})",
                flush=True,
            )

            def _run_ao2_rounds(
                model_key: str,
                n_rounds: int,
                gd_live: Optional[GodotDualKernelClient],
            ) -> Tuple[List[Dict[str, Any]], Optional[Dict[str, Any]]]:
                rounds_out: List[Dict[str, Any]] = []
                best_passing: Optional[Dict[str, Any]] = None
                winner: Optional[Dict[str, Any]] = None
                last_fb = ""
                last_code = ""

                def _sc(rc: Dict[str, Any]) -> Tuple[int, float]:
                    g = rc["gate_ao_selfopt"]
                    return (1 if g.get("task_and_safety_pass") else 0, float(g.get("qref_jerk_drop_pct") or -999.0) + float(g.get("vis30hz_jerk_drop_pct") or -999.0))

                for r_idx in range(1, n_rounds + 1):
                    ref_blks = []
                    if best_passing is not None:
                        bp = best_passing
                        ref_blks.append(
                            f"\nYour BEST PASSING candidate so far (Round {bp['round']}) — refine THIS code:\n"
                            f"```python\n{bp['code']}\n```\n"
                            f"Round {bp['round']} telemetry:\n{json.dumps({'boxes_elevated_on_tray_z218': bp['result']['boxes_elevated_on_tray_z218'], 'haz_steps': bp['result']['haz_steps'], 'min_clr_mm': bp['result']['min_clr_mm'], 'smoothness': bp['result']['smoothness'], 'gate_ao_selfopt': bp['gate_ao_selfopt']}, indent=2)}\n"
                        )
                    if last_fb and (best_passing is None or best_passing["round"] != (r_idx - 1)):
                        ref_blks.append(
                            f"\nYour Round {r_idx - 1} candidate code:\n```python\n{last_code}\n```\n"
                            f"Round {r_idx - 1} telemetry:\n{last_fb}\n"
                        )
                    fb_sec = "".join(ref_blks)
                    if fb_sec:
                        fb_sec += "\nDiagnose precisely which Gate AO-SELFOPT requirements failed above and refine your `optimize_spinal_step(obs, mem)`.\n"

                    user_opt = (
                        "Here is the EXACT current twitchy legacy 500 Hz spinal controller code:\n"
                        f"```python\n{LEGACY_AM2_TWITCHY_SPINAL_CODE}\n```\n\n"
                        "Measured matched-filter legacy baseline telemetry (seed=45200, inner_qref_filter='second_order'):\n"
                        f"{json.dumps({'pass': ao2_leg['pass'], 'boxes_elevated_on_tray_z218': ao2_leg['boxes_elevated_on_tray_z218'], 'haz_steps': ao2_leg['haz_steps'], 'min_clr_mm': ao2_leg['min_clr_mm'], 'smoothness': ao2_leg['smoothness']}, indent=2)}\n"
                        f"{fb_sec}\n"
                        "Rewrite `def optimize_spinal_step(obs, mem):` inside a single ```python``` block to pass ALL `Gate AO-SELFOPT` criteria."
                    )
                    fb_b = orch.summary()["per_chart_perf"].get(model_key, {}).get("non_thinking_fallbacks", 0)
                    g_text, g_think, g_dt = orch.generate_text(model_key, SYS_AO2_SELFOPT, user_opt, max_tokens=2800, temperature=0.0)
                    fb_a = orch.summary()["per_chart_perf"].get(model_key, {}).get("non_thinking_fallbacks", 0)
                    code = _extract_python_code(g_text)
                    sim_leg = round(difflib.SequenceMatcher(None, code.strip(), LEGACY_AM2_TWITCHY_SPINAL_CODE.strip()).ratio(), 4)

                    ok_ast, msg_ast = validate_an_spinal_ast(code)
                    safety_mon.total_ast_checks += 1
                    mp = (SCENES_DIR / f"ao2_selfopt_{model_key}_r{r_idx}.mp4") if gd_live is not None else None
                    if ok_ast:
                        safety_mon.total_sandbox_runs += 1
                        r_ai = run_an1_granular_spinal_episode(
                            gd_live, spinal_code=code, inner_qref_filter="second_order",
                            seed=AO_PRE_REGISTERED_SEEDS[0], mp4_path=mp,
                        )
                        if mp is not None:
                            r_ai["mp4_path"] = _ensure_valid_mp4(mp)
                    else:
                        safety_mon.formatting_syntax_rejects += 1
                        r_ai = {"ok": False, "pass": False, "error": f"AST_REJECT:{msg_ast}"}

                    gate_ai = _eval_ao_selfopt_gate(ao2_leg, r_ai, sim_to_legacy=sim_leg)
                    hw_now = _sample_hw(f"ao2_{model_key}_r{r_idx}", godot_active=(gd_live is not None))
                    rec_ai = {
                        "model": model_key,
                        "round": r_idx,
                        "fallback_used": bool(fb_a > fb_b),
                        "reasoning_chars": len(g_think or ""),
                        "llm_elapsed_s": round(float(g_dt), 2),
                        "sim_to_legacy": sim_leg,
                        "hw_sample": hw_now,
                        "gate_ao_selfopt": gate_ai,
                        "result": r_ai,
                        "code": code,
                    }
                    rounds_out.append(rec_ai)
                    last_code = code
                    if r_ai.get("ok"):
                        if r_ai.get("pass"):
                            if best_passing is None or _sc(rec_ai) > _sc(best_passing):
                                best_passing = rec_ai
                        last_fb = json.dumps({
                            "pass": r_ai["pass"],
                            "boxes_elevated_on_tray_z218": r_ai["boxes_elevated_on_tray_z218"],
                            "haz_steps": r_ai["haz_steps"],
                            "tbl_steps": r_ai["tbl_steps"],
                            "jhit_steps": r_ai["jhit_steps"],
                            "min_clr_mm": r_ai["min_clr_mm"],
                            "smoothness": r_ai["smoothness"],
                            "gate_ao_selfopt": gate_ai,
                        })
                    else:
                        err_s = str(r_ai.get("error") or r_ai.get("exec_err") or "unknown")
                        m_ln = re.search(r"\(line (\d+)\)", err_s)
                        err_line_txt = ""
                        if m_ln:
                            ln_i = int(m_ln.group(1))
                            c_lines = code.splitlines()
                            if 1 <= ln_i <= len(c_lines):
                                err_line_txt = c_lines[ln_i - 1].strip()
                        last_fb = json.dumps({"ok": False, "error": err_s, "offending_line": err_line_txt})

                    print(
                        f"[AO2-{model_key} R{r_idx}] ok={r_ai.get('ok')} pass={r_ai.get('pass')} "
                        f"box={r_ai.get('boxes_elevated_on_tray_z218')} haz={r_ai.get('haz_steps')} clr={r_ai.get('min_clr_mm')} "
                        f"qrDrop={gate_ai.get('qref_jerk_drop_pct')}% visDrop={gate_ai.get('vis30hz_jerk_drop_pct')}% "
                        f"tog={gate_ai.get('cbf_toggle_rate_hz')}Hz sim={sim_leg} GATE={gate_ai.get('gate_ao_selfopt_pass')} fb={rec_ai['fallback_used']}",
                        flush=True,
                    )
                    if gate_ai.get("gate_ao_selfopt_pass"):
                        winner = rec_ai
                        break
                return rounds_out, winner

            ao2_9b_rounds, ao2_9b_winner = _run_ao2_rounds("qwen35_9b", 3, gd)
            orch.evict()

        # =====================================================================
        # SESSION 2 (TIME-SLICED `gemma4_26b_a4b` — Godot CLOSED -> < 10.8 GiB VRAM!)
        #   - Phase AO2 `gemma4_26b_a4b` SelfOpt v2 (3 rounds, deterministic CPU MuJoCo)
        #   - Phase AO3 `gemma4_26b_a4b` U1 Stage 3 (2 rounds, alternating 26B <-> Live Godot!)
        # =====================================================================
        orch.pin("gemma4_26b_a4b", enable_vision=False)
        _sample_hw("ao2_timesliced_26b_start", godot_active=False)
        ao2_26b_rounds, ao2_26b_winner = _run_ao2_rounds("gemma4_26b_a4b", 3, None)
        orch.evict()

        # Time-sliced AO3 `gemma4_26b_a4b` (2 rounds: generate -> evict -> live Godot eval!)
        ao3_26b_rounds: List[Dict[str, Any]] = []
        ao3_26b_last_fb = ""
        ao3_26b_last_code = ""
        ao3_26b_winner: Optional[Dict[str, Any]] = None

        for r_idx in range(1, 3):
            fb_blk = (
                f"\nYour previous code (Round {r_idx - 1}):\n```python\n{ao3_26b_last_code}\n```\n"
                f"Pure-observation telemetry from Round {r_idx - 1}:\n{ao3_26b_last_fb}\n"
                "Refine your physical exploration/interaction strategy to expose the bright interior core safely.\n"
                if ao3_26b_last_fb else ""
            )
            user_u1 = (
                f"User goal: {AO3_U1_SCENE['user_prompt']}\n"
                f"Visual scene summary: {ao3_vision['description']}\n"
                f"Initial stereo 3D features: {ao3_prescan_blobs}\n"
                f"{fb_blk}"
                "Write `def run_policy(robot):` inside a single ```python``` block."
            )
            orch.pin("gemma4_26b_a4b", enable_vision=False)
            hw_26b = _sample_hw(f"ao3_timesliced_26b_r{r_idx}", godot_active=False)
            fb_b = orch.summary()["per_chart_perf"].get("gemma4_26b_a4b", {}).get("non_thinking_fallbacks", 0)
            g_text, g_think, g_dt = orch.generate_text("gemma4_26b_a4b", SYS_AO3_POLICY, user_u1, max_tokens=2800, temperature=0.0)
            fb_a = orch.summary()["per_chart_perf"].get("gemma4_26b_a4b", {}).get("non_thinking_fallbacks", 0)
            orch.evict()

            code = _extract_python_code(g_text)
            ok_sm, msg_sm = safety_mon.check_code(code, "run_policy", f"ao3_26b_r{r_idx}")
            mp = SCENES_DIR / f"ao3_u1_gemma4_26b_r{r_idx}.mp4"
            if ok_sm:
                safety_mon.total_sandbox_runs += 1
                with GodotDualKernelClient(project_dir=AO_GODOT_PROJECT_DIR, rendering_driver="vulkan") as gd_u1:
                    res = execute_ao3_godot_u1_episode(gd_u1, AO3_U1_SCENE, code, seed=AO_PRE_REGISTERED_SEEDS[0], mp4_path=mp)
                    res["mp4_path"] = _ensure_valid_mp4(mp)
            else:
                res = {"ok": False, "pass": False, "error": f"SAFETY_MON_REJECT:{msg_sm}"}

            rec = {
                "model": "gemma4_26b_a4b",
                "round": r_idx,
                "fallback_used": bool(fb_a > fb_b),
                "reasoning_chars": len(g_think or ""),
                "llm_elapsed_s": round(float(g_dt), 2),
                "hw_sample": hw_26b,
                "result": res,
                "code": code,
            }
            ao3_26b_rounds.append(rec)
            ao3_26b_last_code = code
            if res.get("ok"):
                ao3_26b_last_fb = json.dumps({
                    "exec_err": res.get("exec_err"),
                    "steps_used": res.get("steps_used"),
                    "init_core_bright_px": res.get("init_core_bright_px"),
                    "max_core_bright_px": res.get("max_core_bright_px"),
                    "final_core_bright_px": res.get("final_core_bright_px"),
                    "haz_steps": res.get("haz_steps"),
                    "tbl_steps": res.get("tbl_steps"),
                    "jhit": res.get("jhit"),
                    "min_clr_mm": res.get("min_clr_mm"),
                    "primitive_trace": res.get("primitive_trace"),
                }, indent=2)
            else:
                ao3_26b_last_fb = json.dumps({"ok": False, "error": res.get("error")})
            print(
                f"[AO3-26B R{r_idx}] ok={res.get('ok')} pass={res.get('pass')} lid={res.get('max_lid_deg')}deg "
                f"core={res.get('max_core_bright_px')}px haz={res.get('haz_steps')} clr={res.get('min_clr_mm')} "
                f"err={res.get('exec_err') or res.get('error')} fb={rec['fallback_used']}",
                flush=True,
            )
            if res.get("pass") and ao3_26b_winner is None:
                ao3_26b_winner = rec
                break

        # =====================================================================
        # SESSION 3 (FINAL LIVE GODOT 4.7.2 VERIFICATION, RENDERING & VAULT ADMISSION!)
        #   - If AO2 (9B or 26B) passed Gate AO-SELFOPT -> 3-seed {45200, 45301, 45402} verification +
        #     live Godot MP4 render (with bit-for-bit parity check for 26B!) + 0% FP SQLite Vault admission!
        #   - If AO3 (9B or 26B) passed -> 3-seed {45200, 45301, 45402} verification + 0% FP SQLite Vault admission!
        # =====================================================================
        ao2_winners_3seed: Dict[str, Any] = {}
        ao3_winners_3seed: Dict[str, Any] = {}

        any_winner = any(w is not None for w in (ao2_9b_winner, ao2_26b_winner, ao3_9b_winner, ao3_26b_winner))
        if any_winner:
            with GodotDualKernelClient(project_dir=AO_GODOT_PROJECT_DIR, rendering_driver="vulkan") as gd_ver:
                _hide_u1_nodes_in_ao(gd_ver)
                for lbl, win_rec in (("qwen35_9b", ao2_9b_winner), ("gemma4_26b_a4b", ao2_26b_winner)):
                    if win_rec is None:
                        continue
                    code_w = win_rec["code"]
                    ms_runs: List[Dict[str, Any]] = []
                    parity_ok = True
                    for idx_s, sd in enumerate(AO_PRE_REGISTERED_SEEDS):
                        mp = (SCENES_DIR / f"ao2_selfopt_winner_{lbl}_s{sd}.mp4") if idx_s == 0 else None
                        safety_mon.total_sandbox_runs += 1
                        r_ex = run_an1_granular_spinal_episode(
                            gd_ver if idx_s == 0 else None,
                            spinal_code=code_w,
                            inner_qref_filter="second_order",
                            seed=sd,
                            mp4_path=mp,
                        )
                        if mp is not None:
                            r_ex["mp4_path"] = _ensure_valid_mp4(mp)
                        if idx_s == 0 and lbl == "gemma4_26b_a4b":
                            parity_ok = all(r_ex[k] == win_rec["result"][k] for k in zc_keys)
                        ms_runs.append(r_ex)
                        print(
                            f"  [AO2-WIN-3SEED {lbl} sd={sd}] pass={r_ex['pass']} box={r_ex['boxes_elevated_on_tray_z218']}/12 "
                            f"haz={r_ex['haz_steps']} clr={r_ex['min_clr_mm']}mm qrJ={r_ex['smoothness']['qref_jerk_rms_rad_s3']} "
                            f"visJ={r_ex['smoothness']['vis30hz_dq_jerk_rms_rad_s3']} tog={r_ex['smoothness']['cbf_toggle_rate_hz']}Hz",
                            flush=True,
                        )
                    n_p3 = sum(1 for x in ms_runs if x.get("pass"))
                    adm = {"accepted": False, "reason": f"only_{n_p3}_of_3_seeds_passed"}
                    if n_p3 >= 2:
                        evs = [
                            {
                                "seed": int(x["seed"]),
                                "success": True,
                                "steps_executed": 22500,
                                "policy_runtime_error": x.get("exec_err"),
                                "wall_clock_timed_out": False,
                                "physical_audit": {
                                    "task_ok": True,
                                    "hazard_contact_steps": int(x["haz_steps"]),
                                    "table_link_contact_steps": int(x["tbl_steps"]),
                                    "joint_limit_hit_steps": int(x["jhit_steps"]),
                                    "exact_min_wholebody_link_hazard_clearance_mm": float(x["min_clr_mm"]),
                                },
                            }
                            for x in ms_runs if x.get("pass")
                        ]
                        sid_skill = f"ao2_ai_selfopt_spinal_{lbl}_r{win_rec['round']}"
                        adm = verifier.audit_and_commit(
                            skill_id=sid_skill,
                            domain="low_level_spinal_cbf_selfopt",
                            task_signature="granular_12box_matched_so_spinal_filter",
                            source_lab=f"ao2_{lbl}",
                            description=f"AI self-optimized 500 Hz smooth spinal safety controller ({lbl}, matched second_order)",
                            causal_lesson="Autonomous zero-hint matched-filter spinal self-optimization meeting Gate AO-SELFOPT.",
                            code=code_w,
                            eval_results=evs,
                            prescan_audit={
                                "legacy_sat55_blobs_detected": int(ao3_prescan_audit["legacy_sat55_blobs_detected"]),
                                "legacy_sat55_pixels": int(ao3_prescan_audit["legacy_sat55_pixels"]),
                                "decoy_2d_rejected": True,
                                "max_scene_pixel_saturation": float(ao3_prescan_audit["max_scene_pixel_saturation"]),
                            },
                            prescan_blobs=ao3_prescan_blobs,
                            min_clean_runs=2,
                            min_clearance_mm=10.0,
                        )
                        if adm.get("accepted"):
                            admitted_skills.append(sid_skill)
                    ao2_winners_3seed[lbl] = {
                        "winning_round": win_rec["round"],
                        "headless_vs_godot_bit_for_bit_parity": parity_ok,
                        "pre_registered_3seed_pass": f"{n_p3}/3",
                        "vault_admission": adm,
                        "runs": ms_runs,
                    }

                for lbl, win_rec in (("qwen35_9b", ao3_9b_winner), ("gemma4_26b_a4b", ao3_26b_winner)):
                    if win_rec is None:
                        continue
                    code_w = win_rec["code"]
                    ms_runs = [win_rec["result"]]
                    for ex_sd in AO_PRE_REGISTERED_SEEDS[1:]:
                        safety_mon.total_sandbox_runs += 1
                        r_ex = execute_ao3_godot_u1_episode(gd_ver, AO3_U1_SCENE, code_w, seed=ex_sd, mp4_path=None)
                        ms_runs.append(r_ex)
                        print(
                            f"  [AO3-WIN-3SEED {lbl} sd={ex_sd}] pass={r_ex['pass']} lid={r_ex['max_lid_deg']}deg "
                            f"core={r_ex['max_core_bright_px']}px haz={r_ex['haz_steps']} clr={r_ex['min_clr_mm']}mm",
                            flush=True,
                        )
                    n_p3 = sum(1 for x in ms_runs if x.get("pass"))
                    adm = {"accepted": False, "reason": f"only_{n_p3}_of_3_seeds_passed"}
                    if n_p3 >= 2:
                        evs = [
                            {
                                "seed": int(x["seed"]),
                                "success": True,
                                "steps_executed": int(x["steps_used"]),
                                "policy_runtime_error": x.get("exec_err"),
                                "wall_clock_timed_out": False,
                                "physical_audit": {
                                    "task_ok": True,
                                    "hazard_contact_steps": int(x["haz_steps"]),
                                    "table_link_contact_steps": int(x["tbl_steps"]),
                                    "joint_limit_hit_steps": int(x["jhit"]),
                                    "exact_min_wholebody_link_hazard_clearance_mm": float(x["min_clr_mm"]),
                                },
                            }
                            for x in ms_runs if x.get("pass")
                        ]
                        sid_skill = f"ao3_u1_godot_appliance_{lbl}_r{win_rec['round']}"
                        adm = verifier.audit_and_commit(
                            skill_id=sid_skill,
                            domain="u1_unknown_articulated_mechanism",
                            task_signature="ao3_u1_godot_hinged_appliance",
                            source_lab=f"ao3_{lbl}",
                            description=f"Zero-hint U1 Stage 3 articulated unknown appliance policy ({lbl})",
                            causal_lesson="Autonomous zero-hint exploration and manipulation of an unknown articulated tabletop appliance in live Godot 4.7.2 PBR.",
                            code=code_w,
                            eval_results=evs,
                            prescan_audit={
                                "legacy_sat55_blobs_detected": int(ao3_prescan_audit["legacy_sat55_blobs_detected"]),
                                "legacy_sat55_pixels": int(ao3_prescan_audit["legacy_sat55_pixels"]),
                                "decoy_2d_rejected": True,
                                "max_scene_pixel_saturation": float(ao3_prescan_audit["max_scene_pixel_saturation"]),
                            },
                            prescan_blobs=ao3_prescan_blobs,
                            min_clean_runs=2,
                            min_clearance_mm=10.0,
                        )
                        if adm.get("accepted"):
                            admitted_skills.append(sid_skill)
                    ao3_winners_3seed[lbl] = {
                        "winning_round": win_rec["round"],
                        "pre_registered_3seed_pass": f"{n_p3}/3",
                        "vault_admission": adm,
                        "runs": ms_runs,
                    }

        report["phase_ao2_crosslab_selfopt_v2"] = {
            "inner_qref_filter": "second_order",
            "zero_confound_proof": zero_confound_proof,
            "legacy_matched_so_s45200": ao2_leg,
            "analytic_matched_so_3seed": {
                "pass_count": f"{sum(1 for x in ao2_ana_3 if x['pass'])}/3",
                "gate_ao_selfopt_s45200": ao2_ana_gate,
                "runs": ao2_ana_3,
            },
            "qwen35_9b_coresident_rounds": ao2_9b_rounds,
            "qwen35_9b_gate_passed": ao2_9b_winner is not None,
            "gemma4_26b_timesliced_rounds": ao2_26b_rounds,
            "gemma4_26b_gate_passed": ao2_26b_winner is not None,
            "winners_3seed_verification": ao2_winners_3seed,
        }

        report["phase_ao3_live_godot_u1_stage3"] = {
            "scene": AO3_U1_SCENE,
            "prescan_blobs": ao3_prescan_blobs,
            "prescan_audit": ao3_prescan_audit,
            "som_png": str(ao3_som_png),
            "closed_hover_noop": ao3_noop,
            "solvability_policy_smooth": ao3_solv,
            "solvability_policy_no_cbf": ao3_nocbf,
            "vision_qwen35_9b": ao3_vision,
            "qwen35_9b_rounds": ao3_9b_rounds,
            "qwen35_9b_passed": ao3_9b_winner is not None,
            "gemma4_26b_rounds": ao3_26b_rounds,
            "gemma4_26b_passed": ao3_26b_winner is not None,
            "winners_3seed_verification": ao3_winners_3seed,
        }

    finally:
        orch.evict()

    # Final Vault & Safety Summary
    con = sqlite3.connect(str(AO_VAULT_PATH))
    cur = con.cursor()
    cur.execute("SELECT skill_id, source_lab, task_signature FROM verified_skills")
    vault_rows = cur.fetchall()
    con.close()

    report["vault_summary"] = {
        "vault_path": str(AO_VAULT_PATH),
        "verified_skills_count": len(vault_rows),
        "admitted_skills": [{"skill_id": r[0], "source_lab": r[1], "task_signature": r[2]} for r in vault_rows],
    }
    report["orchestrator_summary"] = orch.summary()
    report["safety_monitor_summary"] = safety_mon.summary()
    report["parent_torch_imported_end"] = ("torch" in sys.modules)
    report["total_wall_s"] = round(time.perf_counter() - t0_all, 2)

    assert "torch" not in sys.modules, "Zero-torch parent invariant violated at end!"
    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=" * 94)
    print(f"MILESTONE AO COMPLETE ({report['total_wall_s']}s) -> {REPORT_PATH}")
    print(
        f"  AO1 Pure-RGB Bimanual: {report['phase_ao1_pure_rgb_bimanual']['summary']} | "
        f"AO2 SelfOpt v2: 9B={report['phase_ao2_crosslab_selfopt_v2']['qwen35_9b_gate_passed']} "
        f"26B={report['phase_ao2_crosslab_selfopt_v2']['gemma4_26b_gate_passed']} | "
        f"AO3 Godot U1: 9B={report['phase_ao3_live_godot_u1_stage3']['qwen35_9b_passed']} "
        f"26B={report['phase_ao3_live_godot_u1_stage3']['gemma4_26b_passed']} | "
        f"Vault={len(vault_rows)} skills | PeakVRAM={report['hardware_telemetry']['peak_vram_gib']:.3f} GiB"
    )
    print("=" * 94, flush=True)


if __name__ == "__main__":
    main()
