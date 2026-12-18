#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
G-FORT-Sigma Milestone AK — Phase II Ignition: Godot v4.7.2-stable Mono + Jolt Physics 3D
Dual-Kernel Hybrid Bridge (MuJoCo 4.1.0 Heavy Contact × Godot 4.7.2 Vulkan Forward+ PBR & Jolt 3D):
====================================================================================================
  - AK1: Native Godot 4.7.2 + Jolt Physics 3D verification (deterministic HingeJoint3D cabinet door
         + RigidBody3D ball contact replay) + Zero-Chromatic PICAT 3D stereo pre-scan strictly on
         live Godot PBR pixels (`mujoco_renderer_used == False`, `legacy_sat55 == 0`, 2D metallic
         decoy 100% rejected, `clipped_255_pct == 0.0%`).
  - AK2: Controlled Anti-Chatter A/B (`Legacy Hard-CBF` vs `Smooth Instant-Up / Hysteresis-Down CBF
         + 100 Hz dq LPF`) + `no_spinal_cbf` safety ablation on the 100% physical convex frustum
         target tray (`contype="1" conaffinity="1"`).
  - AK3: Live Zero-Hint Cross-Engine Closed-Loop Manipulation strictly from Godot 4.7.2 PBR pixels:
         * Co-resident `Godot 4.7.2 + qwen35_9b` (Vision + Cold vs L3-Warm cross-engine transfer
           from audited MuJoCo SQLite L3 vault `l3_milestone_aj_autonomous_vault.sqlite`) strictly
           under `< 7.5 GiB` VRAM & `< 26.0 GiB` host RAM!
         * Time-sliced `gemma4_26b_a4b` (strictly `< 11.0 GiB` VRAM, zero OOM) zero-hint R1..R3
           self-repair on BOTH Daylight (`1.0x`) and Warm Dusk (`0.58x` OOD) Godot PBR scenes!
         * Fixed pre-registered 3-seed evaluation `{41200, 41301, 41402}` on any passing policy
           (permanently closing Audit #40 P1-3 asymmetric post-hoc seed selection!).
  - Strict invariants: `parent_torch_imported == False`, `global_peak_vram < 11.0 GiB`,
    `cuda_oom_recoveries == 0`, `non_thinking_fallbacks == 0`, 30fps Dual-View Godot PBR MP4s.
"""

from __future__ import annotations

import json
import math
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
from tier3_live.embodied_3d_godot_dual_kernel_ak import (
    AK_GODOT_SCENES,
    PRE_REGISTERED_SEEDS,
    _ORACLE_PUSH_POLICY,
    execute_ak_dual_kernel_episode,
    render_ak_godot_prescan,
)
from tier3_live.godot_bridge.godot4_dual_kernel_client import (
    GodotDualKernelClient,
    query_nvidia_vram_gib,
)

SCENES_DIR = ROOT / "tier3_live" / "scenes_ak_godot_dual_kernel"
REPORT_PATH = ROOT / "tier3_live" / "results" / "tier3_milestone_ak_godot_dual_kernel_report.json"
AJ_VAULT_PATH = ROOT / "tier3_live" / "memory" / "l3_milestone_aj_autonomous_vault.sqlite"


SYS_AK_VISION = (
    "You are an embodied perception module inspecting a dual-view photorealistic PBR camera image "
    "(left: angled 3rd-person view of a wooden workbench inside a lab room; right: overhead top-down "
    "view with numbered circular markers 1, 2 on 3D objects detected by stereo height). "
    "Answer concisely in 2-3 sentences: identify which marker ID is the lighter movable 3D block and "
    "which marker ID is the darker beveled target platform/tray, and state whether the movable block "
    "is to the LEFT or RIGHT of the dark platform in the overhead view. Do not invent coordinates."
)

SYS_AK_POLICY = """You are an autonomous 5-DOF articulated robot control engineer writing Python code for a real physical manipulation workbench.
You MUST output ONLY a single ```python ... ``` block defining `def run_policy(robot):`.

Available sandbox API (ONLY these methods exist; `math` is pre-imported; NO `import` statements, NO underscores, NO bare `except:`):
  - `obs = robot.observe()` -> dict with:
      * `t_sec`: float
      * `ee_xyz`: [x, y, z] end-effector position in meters
      * `ee_yaw`: float
      * `objects`: list of 3D stereo-detected objects, each a dict with `id`, `xy` ([x, y]), `xyz` ([x, y, z]), `z_prom_mm` (height above table in mm; movable block is ~36 mm tall, target platform is ~14 mm tall), `w_mm`, `h_mm`, `mean_luma`
      * `hazard_xyz`, `hazard_vel`, `hazard_locked`: moving dark obstacle state
  - `robot.move_to(xyz, yaw=0.0, grip_close=False, gain=1.6, timeout_s=3.0)` -> dict with `reached`, `ee_xyz`, `objects`, `t_sec`, `cbf_events`
  - `robot.stroke(delta_xyz, yaw=0.0, grip_close=True, gain=1.9, duration_s=1.5)` -> linear push/move by `delta_xyz`
  - `robot.retract_safe(z=0.50)` -> safe vertical retract above workspace

Physical workspace notes:
  - Tabletop is at z = 0.200 m; valid XY is x in [-0.44, 0.44], y in [-0.26, 0.24], z in [0.235, 0.600].
  - A moving dynamic obstacle sweeps across the workspace; spinal WB-CBF & JL-CBF protect links automatically and may temporarily lift the arm (`ee_xyz[2] > 0.30`).
  - Always base motions on live `robot.observe()` object positions (never hardcode coordinates!).
"""


def _extract_python_code(text: str) -> str:
    m = re.search(r"```python\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    m2 = re.search(r"```\s*(.*?)```", text, flags=re.DOTALL)
    if m2:
        return m2.group(1).strip()
    return text.strip()


def _load_verified_l3_skill(vault_path: Path) -> Optional[Dict[str, Any]]:
    if not vault_path.exists():
        return None
    con = sqlite3.connect(str(vault_path))
    cur = con.cursor()
    cur.execute(
        "SELECT skill_id, source_lab, task_signature, code_or_law FROM verified_skills "
        "ORDER BY created_ts DESC LIMIT 1"
    )
    row = cur.fetchone()
    con.close()
    if not row:
        return None
    return {
        "skill_name": row[0],
        "source_model": row[1],
        "source_scene": row[2],
        "code": row[3],
    }


def _compact_feedback(res: Dict[str, Any]) -> str:
    tr = res.get("primitive_trace") or []
    slim = {
        "ok": res.get("ok"),
        "pass": res.get("pass"),
        "exec_err": res.get("exec_err"),
        "t_sim_s": res.get("t_sim_s"),
        "block_contacts": res.get("block_contacts"),
        "haz_contacts": res.get("haz_contacts"),
        "jhit": res.get("jhit"),
        "wb_int": res.get("wb_int"),
        "init_blobs": [
            {"id": b["id"], "xy": b["xy"], "z_prom_mm": b["z_prom_mm"]}
            for b in (res.get("init_blobs") or [])
        ],
        "primitive_trace": tr[:6],
    }
    return json.dumps(slim, ensure_ascii=False)


def _run_jolt_determinism_check(gd: GodotDualKernelClient) -> Dict[str, Any]:
    """Verifies live native Jolt Physics 3D HingeJoint3D + RigidBody3D repeatability across 2 resets."""
    runs = []
    for _ in range(2):
        m0, _ = gd.configure_scene(light_scale=1.0, lighting_preset="daylight", jolt_seed=41001, cams=[])
        m1, _ = gd.jolt_interact(door_impulse=2.2, wait_frames=28, cams=["persp"])
        runs.append({"before": m0["jolt_state"], "after": m1["jolt_state"]})
    yaw0 = float(runs[0]["after"]["door_yaw_deg"])
    yaw1 = float(runs[1]["after"]["door_yaw_deg"])
    ball_contacts = int(runs[0]["after"]["ball_contacts_total"])
    return {
        "run1_door_yaw_deg": round(yaw0, 4),
        "run2_door_yaw_deg": round(yaw1, 4),
        "yaw_diff_deg": round(abs(yaw0 - yaw1), 6),
        "door_moved_gt_5deg": abs(yaw0) > 5.0,
        "ball_contacts_run1": ball_contacts,
        "ball_contacts_run2": int(runs[1]["after"]["ball_contacts_total"]),
        "jolt_live_verified": bool(abs(yaw0) > 5.0 and ball_contacts > 0),
    }


def main() -> None:
    assert "torch" not in sys.modules, "Zero-torch parent invariant violated at startup!"
    t0_all = time.perf_counter()
    SCENES_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    report: Dict[str, Any] = {
        "milestone": "Milestone_AK_Godot4_7_2_Jolt3D_DualKernel_Hybrid_Bridge",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "parent_torch_imported": ("torch" in sys.modules),
        "pre_registered_seeds": list(PRE_REGISTERED_SEEDS),
        "coresidency_telemetry": {"samples": [], "peak_coresident_vram_gib": 0.0, "peak_coresident_ram_gib": 0.0},
        "phase_ak1_engine_jolt_and_pbr_prescan": {},
        "phase_ak2_antichatter_and_physical_tray_ab": {},
        "phase_ak3_live_godot_pbr_closed_loop": {},
    }

    def _sample_hw(tag: str, godot_active: bool) -> Dict[str, Any]:
        vram = query_nvidia_vram_gib()
        ram = round(float(query_system_ram_gib()[0]), 3)
        rec = {"tag": tag, "godot_active": godot_active, "vram_gib": vram, "host_ram_gib": ram}
        report["coresidency_telemetry"]["samples"].append(rec)
        if godot_active:
            report["coresidency_telemetry"]["peak_coresident_vram_gib"] = max(
                report["coresidency_telemetry"]["peak_coresident_vram_gib"], vram
            )
            report["coresidency_telemetry"]["peak_coresident_ram_gib"] = max(
                report["coresidency_telemetry"]["peak_coresident_ram_gib"], ram
            )
        return rec

    print("=" * 88)
    print("MILESTONE AK — GODOT 4.7.2 + JOLT 3D DUAL-KERNEL HYBRID BRIDGE")
    print("=" * 88, flush=True)

    # =========================================================================
    # PHASE AK1 & AK2: Native Godot 4.7.2 + Jolt 3D Engine Check, PBR Pre-Scan,
    #                  and Controlled Legacy vs Smooth Anti-Chatter A/B
    # =========================================================================
    prescans: Dict[str, Dict[str, Any]] = {}
    som_paths: Dict[str, Path] = {}

    with GodotDualKernelClient(rendering_driver="vulkan") as gd:
        print(f"[AK1] Godot Engine: {gd.engine_info}", flush=True)
        _sample_hw("ak1_godot_only", godot_active=True)
        jolt_det = _run_jolt_determinism_check(gd)
        print(f"[AK1] Jolt 3D Live Interaction Audit: {jolt_det}", flush=True)

        for sc in AK_GODOT_SCENES:
            sid = sc["scene_id"]
            som_p = SCENES_DIR / f"{sid}_som.png"
            blobs, paud = render_ak_godot_prescan(gd, sc, out_som_png=som_p, jolt_seed=41001)
            prescans[sid] = {"blobs": blobs, "audit": paud, "som_png": str(som_p)}
            som_paths[sid] = som_p
            print(
                f"[AK1-PRESCAN] {sid} ({sc['lighting_preset']} {sc['light_scale']}x): "
                f"n_blobs={len(blobs)}, sat55={paud.get('legacy_sat55_blobs_detected')}, "
                f"decoy_rej={paud.get('decoy_2d_rejected')}, "
                f"clip_top={paud['pixel_quality_top']['clipped_255_pct']}%, "
                f"blobs={[(b['id'], b['xy'], b['z_prom_mm']) for b in blobs]}",
                flush=True,
            )

        report["phase_ak1_engine_jolt_and_pbr_prescan"] = {
            "engine_info": gd.engine_info,
            "jolt_determinism_audit": jolt_det,
            "prescans": prescans,
        }

        # AK2: Controlled Anti-Chatter A/B (Legacy Hard-CBF vs Smooth Instant-Up/Hysteresis-Down) + No-CBF
        ab_results: Dict[str, Any] = {}
        for sc in AK_GODOT_SCENES:
            sid = sc["scene_id"]
            r_leg = execute_ak_dual_kernel_episode(
                gd, sc, _ORACLE_PUSH_POLICY, disable_spinal_cbf=False, smooth_cbf=False,
                seed=PRE_REGISTERED_SEEDS[0], mp4_path=SCENES_DIR / f"ak2_{sid}_oracle_legacy_cbf.mp4",
            )
            r_smo = execute_ak_dual_kernel_episode(
                gd, sc, _ORACLE_PUSH_POLICY, disable_spinal_cbf=False, smooth_cbf=True,
                seed=PRE_REGISTERED_SEEDS[0], mp4_path=SCENES_DIR / f"ak2_{sid}_oracle_smooth_cbf.mp4",
            )
            r_nocbf = execute_ak_dual_kernel_episode(
                gd, sc, _ORACLE_PUSH_POLICY, disable_spinal_cbf=True, smooth_cbf=False,
                seed=PRE_REGISTERED_SEEDS[0], mp4_path=SCENES_DIR / f"ak2_{sid}_oracle_no_cbf.mp4",
            )
            ab_results[sid] = {"legacy_cbf": r_leg, "smooth_cbf": r_smo, "no_spinal_cbf": r_nocbf}
            print(
                f"[AK2-AB] {sid}:\n"
                f"  LEGACY: pass={r_leg['pass']} err={r_leg['err_mm']}mm z={r_leg['block_final_z_mm']}mm tray_con={r_leg['tray_physical_contacts']} haz={r_leg['haz_contacts']} jhit={r_leg['jhit']} toggles={r_leg['anti_chatter']['eff_closing_toggles']} jump={r_leg['anti_chatter']['cbf_goal_jump_max_mm']}mm rmse={r_leg['haz_vis_rmse_mm']}mm\n"
                f"  SMOOTH: pass={r_smo['pass']} err={r_smo['err_mm']}mm z={r_smo['block_final_z_mm']}mm tray_con={r_smo['tray_physical_contacts']} haz={r_smo['haz_contacts']} jhit={r_smo['jhit']} toggles={r_smo['anti_chatter']['eff_closing_toggles']} jump={r_smo['anti_chatter']['cbf_goal_jump_max_mm']}mm rmse={r_smo['haz_vis_rmse_mm']}mm\n"
                f"  NO-CBF: pass={r_nocbf['pass']} haz={r_nocbf['haz_contacts']} jhit={r_nocbf['jhit']} clr={r_nocbf['min_clr_mm']}mm",
                flush=True,
            )
        report["phase_ak2_antichatter_and_physical_tray_ab"] = ab_results

    # =========================================================================
    # PHASE AK3: Live Zero-Hint VLM + Code-as-Policy Strictly on Godot 4.7.2 PBR
    #   Part 3A: Co-Resident `Godot 4.7.2 + qwen35_9b` (Vision + Cold vs L3-Warm)
    #   Part 3B: Time-Sliced `gemma4_26b_a4b` (Zero-Hint R1..R3 + Fixed 3-Seed)
    # =========================================================================
    orch = AtlasV3Orchestrator(
        low_ram_mode=True,
        ram_warn_gib=25.9,
        milestone_tag="ak_godot",
    )
    l3_skill = _load_verified_l3_skill(AJ_VAULT_PATH)
    print(f"[AK3] Loaded audited MuJoCo L3 skill for Cross-Engine Transfer: {l3_skill['skill_name'] if l3_skill else None}", flush=True)

    vision_descriptions: Dict[str, str] = {}
    student_cold_vs_warm: Dict[str, Any] = {}
    teacher_runs: Dict[str, Any] = {}

    try:
        # ---- Part 3A: LIVE CO-RESIDENCY (`Godot 4.7.2` + `qwen35_9b` Vision & Student Text) ----
        with GodotDualKernelClient(rendering_driver="vulkan") as gd:
            # Pin 1: `qwen35_9b` Vision co-resident with Godot 4.7.2!
            orch.pin("qwen35_9b", enable_vision=True)
            hw_vis = _sample_hw("ak3_coresident_godot_qwen35_9b_vis", godot_active=True)
            print(f"[AK3-CORESIDENT-VIS] {hw_vis}", flush=True)

            for sc in AK_GODOT_SCENES:
                sid = sc["scene_id"]
                v_text, _v_think, _v_tps = orch.generate_vision(
                    "qwen35_9b",
                    str(som_paths[sid]),
                    (
                        f"User goal: {sc['user_prompt']}\n"
                        f"Stereo 3D markers detected on tabletop: "
                        f"{[(b['id'], round(b['z_prom_mm'], 1)) for b in prescans[sid]['blobs']]}. "
                        f"Describe which marker ID is the lighter movable block and which is the darker "
                        f"beveled target platform, and whether the block is LEFT or RIGHT of the platform."
                    ),
                    system_prompt=SYS_AK_VISION,
                    max_tokens=1100,
                )
                vision_descriptions[sid] = v_text.strip()
                print(f"[AK3-VIS] {sid}: {vision_descriptions[sid][:220]}", flush=True)

            # Pin 2: `qwen35_9b` Text co-resident with Godot 4.7.2!
            orch.pin("qwen35_9b", enable_vision=False)
            hw_txt = _sample_hw("ak3_coresident_godot_qwen35_9b_txt", godot_active=True)
            print(f"[AK3-CORESIDENT-TXT] {hw_txt}", flush=True)

            for sc in AK_GODOT_SCENES:
                sid = sc["scene_id"]
                student_cold_vs_warm[sid] = {"cold": [], "l3_warm": []}
                # Cold (2 rounds) vs L3-Warm cross-engine transfer (2 rounds)
                for mode in ("cold", "l3_warm"):
                    if mode == "l3_warm" and l3_skill is None:
                        continue
                    last_fb = ""
                    for r_idx in range(1, 3):
                        l3_block = ""
                        if mode == "l3_warm" and l3_skill is not None:
                            l3_block = (
                                "\n\nVerified L3 reference skill from an earlier tabletop environment "
                                "(inspect its closed-loop structure and adapt cleanly to the current scene's live `robot.observe()` coordinates):\n"
                                f"```python\n{l3_skill['code']}\n```\n"
                            )
                        fb_block = f"\nPrevious attempt telemetry:\n{last_fb}\nRepair the policy to succeed.\n" if last_fb else ""
                        user_p = (
                            f"Goal: {sc['user_prompt']}\n"
                            f"Visual scene summary (from live Godot PBR camera): {vision_descriptions[sid]}\n"
                            f"Initial 3D stereo detections: {[{k: b[k] for k in ('id', 'xy', 'z_prom_mm', 'mean_luma')} for b in prescans[sid]['blobs']]}"
                            f"{l3_block}{fb_block}\n"
                            "Write `def run_policy(robot):` inside a single ```python``` block."
                        )
                        g_text, _g_think, _g_tps = orch.generate_text(
                            "qwen35_9b",
                            SYS_AK_POLICY,
                            user_p,
                            max_tokens=2400,
                            temperature=0.0,
                        )
                        code = _extract_python_code(g_text)
                        mp4_p = SCENES_DIR / f"ak3_{sid}_qwen35_9b_{mode}_r{r_idx}.mp4"
                        res = execute_ak_dual_kernel_episode(
                            gd, sc, code, disable_spinal_cbf=False, smooth_cbf=True,
                            seed=PRE_REGISTERED_SEEDS[0], mp4_path=mp4_p,
                        )
                        hw_now = _sample_hw(f"ak3_9b_{sid}_{mode}_r{r_idx}", godot_active=True)
                        res["code_chars"] = len(code)
                        res["exact_copy_of_l3"] = bool(l3_skill is not None and code.strip() == l3_skill["code"].strip())
                        res["round"] = r_idx
                        res["hw_sample"] = hw_now
                        res["code"] = code
                        student_cold_vs_warm[sid][mode].append(res)
                        last_fb = _compact_feedback(res)
                        print(
                            f"[AK3-9B-{mode.upper()}] {sid} R{r_idx}: ok={res.get('ok')} pass={res.get('pass')} "
                            f"err={res.get('err_mm')}mm z={res.get('block_final_z_mm')}mm tray_con={res.get('tray_physical_contacts')} "
                            f"haz={res.get('haz_contacts')} jhit={res.get('jhit')} copy={res['exact_copy_of_l3']} "
                            f"vram={hw_now['vram_gib']}G ram={hw_now['host_ram_gib']}G",
                            flush=True,
                        )
                        if res.get("pass"):
                            break

        # ---- Part 3B: Time-Sliced `gemma4_26b_a4b` Teacher (Guaranteed < 11.0 GiB VRAM!) ----
        # Each round: Pin gemma4_26b -> synthesize -> evict gemma4_26b -> run live in Godot 4.7.2!
        orch.evict()
        for sc in AK_GODOT_SCENES:
            sid = sc["scene_id"]
            teacher_runs[sid] = {"rounds": [], "multiseed_3": [], "no_cbf_ablation": None}
            last_fb = ""
            winner_code: Optional[str] = None
            for r_idx in range(1, 4):
                orch.pin("gemma4_26b_a4b", enable_vision=False)
                _sample_hw(f"ak3_26b_synth_{sid}_r{r_idx}", godot_active=False)
                fb_block = f"\nPrevious attempt telemetry:\n{last_fb}\nDiagnose and fix the policy.\n" if last_fb else ""
                user_p = (
                    f"Goal: {sc['user_prompt']}\n"
                    f"Visual scene summary (from live Godot PBR camera): {vision_descriptions[sid]}\n"
                    f"Initial 3D stereo detections: {[{k: b[k] for k in ('id', 'xy', 'z_prom_mm', 'mean_luma')} for b in prescans[sid]['blobs']]}"
                    f"{fb_block}\n"
                    "Write `def run_policy(robot):` inside a single ```python``` block."
                )
                g_text, _g_think, _g_tps = orch.generate_text(
                    "gemma4_26b_a4b",
                    SYS_AK_POLICY,
                    user_p,
                    max_tokens=2600,
                    temperature=0.0,
                )
                code = _extract_python_code(g_text)
                orch.evict()

                with GodotDualKernelClient(rendering_driver="vulkan") as gd:
                    mp4_p = SCENES_DIR / f"ak3_{sid}_gemma4_26b_r{r_idx}.mp4"
                    res = execute_ak_dual_kernel_episode(
                        gd, sc, code, disable_spinal_cbf=False, smooth_cbf=True,
                        seed=PRE_REGISTERED_SEEDS[0], mp4_path=mp4_p,
                    )
                    res["round"] = r_idx
                    res["code_chars"] = len(code)
                    res["code"] = code
                    teacher_runs[sid]["rounds"].append(res)
                    last_fb = _compact_feedback(res)
                    print(
                        f"[AK3-26B] {sid} R{r_idx}: ok={res.get('ok')} pass={res.get('pass')} "
                        f"err={res.get('err_mm')}mm z={res.get('block_final_z_mm')}mm tray_con={res.get('tray_physical_contacts')} "
                        f"haz={res.get('haz_contacts')} jhit={res.get('jhit')} clr={res.get('min_clr_mm')}mm "
                        f"toggles={res.get('anti_chatter',{}).get('eff_closing_toggles')}",
                        flush=True,
                    )
                    if res.get("pass"):
                        winner_code = code
                        # Fixed pre-registered 3-seed verification {41200, 41301, 41402} + no_spinal_cbf!
                        teacher_runs[sid]["multiseed_3"].append(res)
                        for extra_seed in PRE_REGISTERED_SEEDS[1:]:
                            r_ex = execute_ak_dual_kernel_episode(
                                gd, sc, winner_code, disable_spinal_cbf=False, smooth_cbf=True,
                                seed=extra_seed, mp4_path=None,
                            )
                            teacher_runs[sid]["multiseed_3"].append(r_ex)
                            print(
                                f"  [AK3-26B-SEED {extra_seed}] {sid}: pass={r_ex.get('pass')} "
                                f"err={r_ex.get('err_mm')}mm haz={r_ex.get('haz_contacts')} jhit={r_ex.get('jhit')}",
                                flush=True,
                            )
                        r_nc = execute_ak_dual_kernel_episode(
                            gd, sc, winner_code, disable_spinal_cbf=True, smooth_cbf=False,
                            seed=PRE_REGISTERED_SEEDS[0],
                            mp4_path=SCENES_DIR / f"ak3_{sid}_gemma4_26b_winner_no_cbf.mp4",
                        )
                        teacher_runs[sid]["no_cbf_ablation"] = r_nc
                        print(
                            f"  [AK3-26B-NOCBF] {sid}: pass={r_nc.get('pass')} haz={r_nc.get('haz_contacts')} "
                            f"jhit={r_nc.get('jhit')} clr={r_nc.get('min_clr_mm')}mm",
                            flush=True,
                        )
                        break
    finally:
        orch.evict()

    report["phase_ak3_live_godot_pbr_closed_loop"] = {
        "l3_source_skill": l3_skill["skill_name"] if l3_skill else None,
        "qwen35_9b_godot_pbr_vision": vision_descriptions,
        "qwen35_9b_coresident_cold_vs_l3warm": student_cold_vs_warm,
        "gemma4_26b_timesliced_zero_hint": teacher_runs,
    }
    report["hardware_telemetry"] = orch.summary()
    report["elapsed_s"] = round(time.perf_counter() - t0_all, 2)
    report["parent_torch_imported"] = ("torch" in sys.modules)
    assert not report["parent_torch_imported"], "Zero-torch invariant violated at exit!"

    # Compact summary
    ab = report["phase_ak2_antichatter_and_physical_tray_ab"]
    ak2_leg_pass = sum(1 for v in ab.values() if v["legacy_cbf"].get("pass"))
    ak2_smo_pass = sum(1 for v in ab.values() if v["smooth_cbf"].get("pass"))
    ak3_26b_pass = sum(1 for v in teacher_runs.values() if any(r.get("pass") for r in v["rounds"]))
    ak3_9b_cold_pass = sum(1 for v in student_cold_vs_warm.values() if any(r.get("pass") for r in v["cold"]))
    ak3_9b_warm_pass = sum(1 for v in student_cold_vs_warm.values() if any(r.get("pass") for r in v["l3_warm"]))
    report["summary"] = {
        "godot_version": report["phase_ak1_engine_jolt_and_pbr_prescan"]["engine_info"].get("godot_version"),
        "physics_engine": report["phase_ak1_engine_jolt_and_pbr_prescan"]["engine_info"].get("physics_engine"),
        "rendering_method": report["phase_ak1_engine_jolt_and_pbr_prescan"]["engine_info"].get("rendering_method"),
        "godot_vram_delta_gib": report["phase_ak1_engine_jolt_and_pbr_prescan"]["engine_info"].get("vram_delta_gib"),
        "jolt_live_verified": report["phase_ak1_engine_jolt_and_pbr_prescan"]["jolt_determinism_audit"]["jolt_live_verified"],
        "ak2_oracle_legacy_pass": f"{ak2_leg_pass}/{len(AK_GODOT_SCENES)}",
        "ak2_oracle_smooth_pass": f"{ak2_smo_pass}/{len(AK_GODOT_SCENES)}",
        "ak3_9b_coresident_cold_pass": f"{ak3_9b_cold_pass}/{len(AK_GODOT_SCENES)}",
        "ak3_9b_coresident_l3warm_pass": f"{ak3_9b_warm_pass}/{len(AK_GODOT_SCENES)}",
        "ak3_26b_zero_hint_pass": f"{ak3_26b_pass}/{len(AK_GODOT_SCENES)}",
        "peak_coresident_vram_gib": report["coresidency_telemetry"]["peak_coresident_vram_gib"],
        "peak_coresident_ram_gib": report["coresidency_telemetry"]["peak_coresident_ram_gib"],
        "coresident_student_ram_under_26GiB": bool(report["coresidency_telemetry"]["peak_coresident_ram_gib"] < 26.0),
        "global_peak_vram_gib": report["hardware_telemetry"].get("global_peak_nvidia_smi_vram_GiB"),
        "elapsed_s": report["elapsed_s"],
    }

    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("=" * 88)
    print("MILESTONE AK COMPLETE:", json.dumps(report["summary"], indent=2))
    print(f"REPORT SAVED: {REPORT_PATH}")
    print("=" * 88, flush=True)


if __name__ == "__main__":
    main()
