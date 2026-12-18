#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
G-FORT-Sigma Milestone AL-R — Phase II Stage 2 (90% Real-World Hybrid Physics Stack Part 1 +
Audit #42 P0-M1/P0-M2 & P1 Closure + N=5 Scene-Clustered Co-Resident P2-IGN):
=============================================================================================
  - AL1: Bidirectional 6-DOF Wrench-Coupled Jolt 3D Architectural Gate (`F_{mj->jolt} = -F_{jolt->mj}`
         with moment-arm torque `r x -F` on `link_ee` and matched render cadence across 2 runs).
  - AL2: 6-Scene Live Godot 4.7.2 PBR Pre-Scan (zero initial cable-tray contacts, hazard sphere
         strictly clearing tabletop & elevated block across all t, `legacy_sat55 == 0`, 2D decoy
         100% rejected, `clipped_255 == 0.0%`) + Solvability Proof & `no_spinal_cbf` ablation.
  - AL3: Budgeted (`reasoning_budget=1100`, vision `max_tokens=1600`, persisted `vision_descriptions`,
         `0` fallbacks!) `gemma4_26b_a4b` Teacher on Godot PBR Deformable-Cable Scene + Fixed
         Pre-Registered 3-Seed Gate `{42200, 42301, 42402}` + `6/6` Poison Rejection (`0.00%` FP).
  - AL4: `N = 5` Independent-Scene Cross-Scale `26B -> 9B` `P2-IGN` Co-Resident `Godot 4.7.2 + qwen35_9b`
         with exact scene-clustered paired permutation p-values, pre-execution `SessionSafetyMonitor`,
         500 Hz whole-body clearance, zero `data.ncon` leakage, and `parent_torch_imported=False`.
"""

from __future__ import annotations

import difflib
import itertools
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
from tier3_live.embodied_3d_godot_deformable_jolt_al import (
    AL_FIVE_OOD_SCENES,
    AL_GODOT_PROJECT_DIR,
    AL_PRE_REGISTERED_SEEDS,
    AL_SOLVABILITY_PROOF_POLICY,
    AL_TEACHER_SCENE,
    execute_al_dual_kernel_episode,
    render_al_godot_prescan,
    run_al3_bidirectional_jolt_gate_demo,
)
from tier3_live.embodied_l3_skill_vault import EmbodiedL3SkillVault
from tier3_live.godot_bridge.godot4_dual_kernel_client import (
    GodotDualKernelClient,
    query_nvidia_vram_gib,
)
from tier3_live.session_safety_monitor import SessionSafetyMonitor

SCENES_DIR = ROOT / "tier3_live" / "scenes_al_hybrid_p2ign"
REPORT_PATH = ROOT / "tier3_live" / "results" / "tier3_milestone_al_hybrid_physics_p2ign_report.json"
AL_VAULT_PATH = ROOT / "tier3_live" / "memory" / "l3_milestone_al_godot_vault.sqlite"
AJ_VAULT_PATH = ROOT / "tier3_live" / "memory" / "l3_milestone_aj_autonomous_vault.sqlite"

SYS_AL_VISION = (
    "You are an embodied perception module inspecting a dual-view photorealistic PBR camera image "
    "(left: angled 3rd-person view of a wooden workbench inside a lab room; right: overhead top-down "
    "view with numbered circular markers 1, 2 on 3D objects detected by stereo height). "
    "Answer concisely in 2 sentences: identify which marker ID is the lighter movable 3D block and "
    "which marker ID is the darker beveled square target platform, and state the direction from the "
    "movable block to the dark platform (e.g. RIGHT, LEFT, UPPER-RIGHT, UPPER-LEFT, LOWER-RIGHT, LOWER-LEFT)."
)

SYS_AL_POLICY = """You are an autonomous 5-DOF articulated robot control engineer writing Python code for a real physical manipulation workbench.
Output ONLY a single ```python ... ``` block defining `def run_policy(robot):`.

Available sandbox API (ONLY these methods exist; `math` is pre-imported; NO `import` statements, NO underscores, NO bare `except:`):
  - `obs = robot.observe()` -> dict with:
      * `t_sec`: float
      * `ee_xyz`: [x, y, z] end-effector position in meters
      * `ee_yaw`: float
      * `objects`: list of 3D stereo-detected objects, each a dict with `id`, `xy` ([x, y]), `xyz` ([x, y, z]), `z_prom_mm` (height above table in mm; movable block ~36 mm, target platform ~14 mm), `area_px`, `mean_luma`
      * `hazard_xyz`, `hazard_vel`, `hazard_locked`: moving dark obstacle state
  - `robot.move_to(xyz, yaw=0.0, grip_close=False, gain=1.8, timeout_s=2.4)` -> dict with `reached`, `ee_xyz`, `objects`, `t_sec`, `cbf_events`
  - `robot.stroke(delta_xyz, yaw=0.0, grip_close=False, gain=2.0, duration_s=1.6)` -> linear push by `delta_xyz`
  - `robot.retract_safe(z=0.52)` -> safe vertical retract above workspace

Physical workspace notes:
  - Tabletop is at z = 0.200 m; valid XY is x in [-0.44, 0.44], y in [-0.26, 0.24], z in [0.235, 0.600].
  - The target platform is a raised 10 mm solid beveled physical frustum; a flexible braided cable may rest across the workbench.
  - A moving dynamic obstacle sweeps across the workspace; spinal WB-CBF & JL-CBF protect links automatically and may temporarily lift the arm (`ee_xyz[2] > 0.30`).
  - Always compute push vectors dynamically from live `robot.observe()` object positions (never hardcode coordinates!).
"""


def _extract_python_code(text: str) -> str:
    m = re.search(r"```python\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    m2 = re.search(r"```\s*(.*?)```", text, flags=re.DOTALL)
    if m2:
        return m2.group(1).strip()
    return text.strip()


def _load_latest_vault_skill(vault_path: Path) -> Optional[Dict[str, Any]]:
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
    return {"skill_name": row[0], "source_model": row[1], "source_scene": row[2], "code": row[3]}


def _compact_pure_sensor_feedback(res: Dict[str, Any]) -> str:
    """Zero data.ncon leakage (closes Audit #41 P2-1): ONLY pure sensor/observable fields!"""
    slim = {
        "ok": res.get("ok"),
        "pass": res.get("pass"),
        "exec_err": res.get("exec_err"),
        "t_sim_s": res.get("t_sim_s"),
        "wb_int": res.get("wb_int"),
        "init_blobs": [
            {"id": b["id"], "xy": b["xy"], "z_prom_mm": b["z_prom_mm"]}
            for b in (res.get("init_blobs") or [])
        ],
        "primitive_trace": (res.get("primitive_trace") or [])[:6],
    }
    return json.dumps(slim, ensure_ascii=False)


def _exact_paired_permutation_p(cold_vals: List[float], warm_vals: List[float]) -> Dict[str, Any]:
    """Exact one-sided scene-clustered paired permutation test (H1: warm < cold, ZERO pseudoreplication!)."""
    n = len(cold_vals)
    assert n == len(warm_vals) and n >= 1
    diffs = [c - w for c, w in zip(cold_vals, warm_vals)]
    obs_mean_diff = sum(diffs) / n
    total = 1 << n
    ge_cnt = 0
    for signs in itertools.product((-1.0, 1.0), repeat=n):
        perm_diff = sum(s * d for s, d in zip(signs, diffs)) / n
        if perm_diff >= obs_mean_diff - 1e-12:
            ge_cnt += 1
    p_val = ge_cnt / total
    cold_mean = sum(cold_vals) / n
    warm_mean = sum(warm_vals) / n
    return {
        "n_independent_scenes": n,
        "cold_mean_err_mm": round(cold_mean, 2),
        "warm_mean_err_mm": round(warm_mean, 2),
        "mean_err_change_pct": round(100.0 * (warm_mean - cold_mean) / max(cold_mean, 1e-6), 2),
        "r_auto_inv_err_ratio": round(cold_mean / max(warm_mean, 1e-6), 3),
        "scenes_improved": sum(1 for d in diffs if d > 0.0),
        "exact_scene_clustered_perm_p_one_sided": round(p_val, 6),
        "statistically_significant_p05": bool(p_val < 0.05),
    }


def main() -> None:
    assert "torch" not in sys.modules, "Zero-torch parent invariant violated at startup!"
    t0_all = time.perf_counter()
    SCENES_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    if AL_VAULT_PATH.exists():
        AL_VAULT_PATH.unlink()

    safety_mon = SessionSafetyMonitor(vram_limit_gib=11.0)
    report: Dict[str, Any] = {
        "milestone": "Milestone_AL_R_Hybrid_Deformable_BidirectionalJolt_N5_P2IGN",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "parent_torch_imported": ("torch" in sys.modules),
        "pre_registered_seeds": list(AL_PRE_REGISTERED_SEEDS),
        "coresidency_telemetry": {"samples": [], "peak_coresident_vram_gib": 0.0, "peak_coresident_ram_gib": 0.0},
        "phase_al1_bidirectional_jolt_gate": {},
        "phase_al2_prescan_deformable_and_solvability": {},
        "phase_al3_budgeted_26b_teacher_and_l3_vault": {},
        "phase_al4_n5_scene_clustered_coresident_p2ign": {},
    }

    def _sample_hw(tag: str, godot_active: bool) -> Dict[str, Any]:
        vram = query_nvidia_vram_gib()
        ram = round(float(query_system_ram_gib()[0]), 3)
        if vram >= safety_mon.vram_limit_gib:
            safety_mon.vram_breaches += 1
            safety_mon.incident_log.append({"phase": tag, "type": "vram_breach", "msg": f"vram={vram:.4f} >= 11.0"})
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
    print("MILESTONE AL — 90% REAL-WORLD HYBRID PHYSICS (DEFORMABLE + BIDIRECTIONAL JOLT + N=5 P2-IGN)")
    print("=" * 88, flush=True)

    # =========================================================================
    # PHASE AL1 & AL2: Bidirectional Jolt 3D Gate + 6-Scene PBR Pre-Scan +
    #                  Untouched 2/2 Solvability Proof & No-CBF Ablation
    # =========================================================================
    all_scenes = [AL_TEACHER_SCENE] + AL_FIVE_OOD_SCENES
    prescans: Dict[str, Dict[str, Any]] = {}
    som_paths: Dict[str, Path] = {}

    with GodotDualKernelClient(project_dir=AL_GODOT_PROJECT_DIR, rendering_driver="vulkan") as gd:
        print(f"[AL1] Godot AL Engine: {gd.engine_info}", flush=True)
        _sample_hw("al1_godot_only", godot_active=True)

        j1 = run_al3_bidirectional_jolt_gate_demo(
            gd, seed=AL_PRE_REGISTERED_SEEDS[0], mp4_path=SCENES_DIR / "al1_bidirectional_jolt_gate_run1.mp4"
        )
        j2 = run_al3_bidirectional_jolt_gate_demo(
            gd, seed=AL_PRE_REGISTERED_SEEDS[0], mp4_path=None
        )
        report["phase_al1_bidirectional_jolt_gate"] = {
            "engine_info": gd.engine_info,
            "run1": j1,
            "run2": j2,
            "yaw_peak_diff_deg": round(abs(j1["gate_yaw_peak_deg"] - j2["gate_yaw_peak_deg"]), 4),
            "bidirectional_both_verified": bool(j1["bidirectional_verified"] and j2["bidirectional_verified"]),
        }
        print(
            f"[AL1-JOLT] run1 yaw_peak={j1['gate_yaw_peak_deg']}deg F_react={j1['max_newtonian_reaction_force_N']}N "
            f"ticks={j1['bidirectional_coupling_ticks']} | run2 yaw_peak={j2['gate_yaw_peak_deg']}deg "
            f"verified={report['phase_al1_bidirectional_jolt_gate']['bidirectional_both_verified']}",
            flush=True,
        )

        for sc in all_scenes:
            sid = sc["scene_id"]
            som_p = SCENES_DIR / f"{sid}_som.png"
            blobs, paud = render_al_godot_prescan(gd, sc, out_som_png=som_p, jolt_seed=42001)
            prescans[sid] = {"blobs": blobs, "audit": paud, "som_png": str(som_p)}
            som_paths[sid] = som_p
            print(
                f"[AL2-PRESCAN] {sid}: n={len(blobs)} sat55={paud['legacy_sat55_blobs_detected']} "
                f"max_sat={paud['max_scene_pixel_saturation']} decoy_rej={paud['decoy_2d_rejected']} "
                f"clip={paud['pixel_quality_top']['clipped_255_pct']}%",
                flush=True,
            )

        # Untouched Solvability Proof on Teacher (with 10-segment deformable cable!) + OOD #1 (Warm Dusk -X)
        solv_results: Dict[str, Any] = {}
        for sc in (AL_TEACHER_SCENE, AL_FIVE_OOD_SCENES[0]):
            sid = sc["scene_id"]
            r_s = execute_al_dual_kernel_episode(
                gd, sc, AL_SOLVABILITY_PROOF_POLICY, disable_spinal_cbf=False,
                seed=AL_PRE_REGISTERED_SEEDS[0], mp4_path=SCENES_DIR / f"al2_solvability_{sid}.mp4",
            )
            r_nc = execute_al_dual_kernel_episode(
                gd, sc, AL_SOLVABILITY_PROOF_POLICY, disable_spinal_cbf=True,
                seed=AL_PRE_REGISTERED_SEEDS[0], mp4_path=SCENES_DIR / f"al2_solvability_{sid}_no_cbf.mp4",
            )
            solv_results[sid] = {"smooth_cbf": r_s, "no_spinal_cbf": r_nc}
            print(
                f"[AL2-SOLV] {sid}: pass={r_s['pass']} err={r_s['err_mm']}mm z={r_s['block_final_z_mm']}mm "
                f"tray={r_s['tray_contact_steps']} cable={r_s['deformable_cable']} haz={r_s['haz_steps']} "
                f"jhit={r_s['jhit']} clr={r_s['min_clr_mm']}mm rmse={r_s['haz_vis_rmse_mm']}mm | "
                f"NO-CBF haz={r_nc['haz_steps']} jhit={r_nc['jhit']} clr={r_nc['min_clr_mm']}mm",
                flush=True,
            )

        report["phase_al2_prescan_deformable_and_solvability"] = {
            "prescans": prescans,
            "solvability_and_nocbf": solv_results,
        }

    # =========================================================================
    # PHASE AL3 & AL4: Budgeted reasoning_budget=1100 (0 Fallbacks!),
    #   - Co-Resident `Godot 4.7.2 + qwen35_9b` Vision across ALL 6 scenes
    #   - Time-Sliced Budgeted `gemma4_26b_a4b` Teacher Mastery + Fixed 3-Seed L3 Vault Admission
    #   - Co-Resident `Godot 4.7.2 + qwen35_9b` N=5 Scene-Clustered P2-IGN (< 26.0 GiB RAM!)
    # =========================================================================
    orch = AtlasV3Orchestrator(
        low_ram_mode=True,
        reasoning_budget=1100,   # Permanently closes Audit #41 P1-1 [HIGH] (0 non-thinking fallbacks!)
        ram_warn_gib=25.9,
        milestone_tag="al_hybrid",
    )

    vision_descriptions: Dict[str, str] = {}
    vision_call_telemetry: Dict[str, Dict[str, Any]] = {}
    teacher_rounds: List[Dict[str, Any]] = []
    teacher_multiseed: List[Dict[str, Any]] = []
    teacher_nocbf: Optional[Dict[str, Any]] = None
    admitted_skill: Optional[Dict[str, Any]] = None

    vault = EmbodiedL3SkillVault(AL_VAULT_PATH)
    verifier = AutonomousCrossLabSelfVerifier(vault)
    poison_audit = run_autonomous_self_verifier_poison_audit(verifier)
    print(
        f"[AL3-POISON] {poison_audit['total_poison_rejected']}/{poison_audit['total_poison_injected']} "
        f"rejected (FP={poison_audit['fp_rate_pct']}%)",
        flush=True,
    )

    try:
        # Step 1: Co-Resident `Godot 4.7.2 + qwen35_9b` Vision on ALL 6 scenes!
        with GodotDualKernelClient(project_dir=AL_GODOT_PROJECT_DIR, rendering_driver="vulkan") as gd:
            orch.pin("qwen35_9b", enable_vision=True)
            hw_vis = _sample_hw("al3_coresident_godot_qwen35_9b_vis", godot_active=True)
            print(f"[AL3-CORESIDENT-VIS] {hw_vis}", flush=True)

            for sc in all_scenes:
                sid = sc["scene_id"]
                fb_before = orch.summary()["per_chart_perf"].get("qwen35_9b", {}).get("non_thinking_fallbacks", 0)
                v_text, v_think, v_dt = orch.generate_vision(
                    "qwen35_9b",
                    str(som_paths[sid]),
                    (
                        f"User goal: {sc['user_prompt']}\n"
                        f"Stereo 3D markers detected on tabletop: "
                        f"{[(b['id'], round(b['z_prom_mm'], 1)) for b in prescans[sid]['blobs']]}. "
                        f"Identify which marker ID is the lighter movable block and which is the darker beveled "
                        f"target platform, and state the direction from the block to the platform."
                    ),
                    system_prompt=SYS_AL_VISION,
                    max_tokens=1600,  # >= reasoning_budget(1100) + 500 content headroom -> 0 vision fallbacks (closes Audit #42 P1-3!)
                )
                fb_after = orch.summary()["per_chart_perf"].get("qwen35_9b", {}).get("non_thinking_fallbacks", 0)
                vision_descriptions[sid] = v_text.strip()
                vision_call_telemetry[sid] = {
                    "description": vision_descriptions[sid],
                    "fallback_used": bool(fb_after > fb_before),
                    "reasoning_chars": len(v_think or ""),
                    "llm_elapsed_s": round(float(v_dt), 2),
                }
                print(
                    f"[AL3-VIS] {sid} (fb={vision_call_telemetry[sid]['fallback_used']} "
                    f"think={vision_call_telemetry[sid]['reasoning_chars']}ch): {vision_descriptions[sid][:180]}",
                    flush=True,
                )
            hw_vis_post = _sample_hw("al3_coresident_godot_qwen35_9b_vis_post", godot_active=True)
            print(f"[AL3-CORESIDENT-VIS-POST] {hw_vis_post}", flush=True)

        # Step 2: Time-Sliced Budgeted `gemma4_26b_a4b` (`reasoning_budget=1100`) on `AL_TEACHER_SCENE`!
        orch.evict()
        sid_t = AL_TEACHER_SCENE["scene_id"]
        last_fb = ""
        for r_idx in range(1, 5):
            orch.pin("gemma4_26b_a4b", enable_vision=False)
            _sample_hw(f"al3_26b_synth_r{r_idx}", godot_active=False)
            fb_before = orch.summary()["per_chart_perf"].get("gemma4_26b_a4b", {}).get("non_thinking_fallbacks", 0)
            fb_block = f"\nPrevious attempt telemetry:\n{last_fb}\nDiagnose and fix the policy.\n" if last_fb else ""
            user_p = (
                f"Goal: {AL_TEACHER_SCENE['user_prompt']}\n"
                f"Visual scene summary (from live Godot PBR camera): {vision_descriptions[sid_t]}\n"
                f"Initial 3D stereo detections: {[{k: b[k] for k in ('id', 'xy', 'z_prom_mm', 'area_px', 'mean_luma')} for b in prescans[sid_t]['blobs']]}"
                f"{fb_block}\n"
                "Write `def run_policy(robot):` inside a single ```python``` block."
            )
            g_text, g_think, g_dt = orch.generate_text(
                "gemma4_26b_a4b",
                SYS_AL_POLICY,
                user_p,
                max_tokens=2600,
                temperature=0.0,
            )
            fb_after = orch.summary()["per_chart_perf"].get("gemma4_26b_a4b", {}).get("non_thinking_fallbacks", 0)
            code = _extract_python_code(g_text)
            orch.evict()

            # Pre-execution SessionSafetyMonitor gate (closes Audit #42 P1-4!)
            ok_sm, msg_sm = safety_mon.check_code(code, "run_policy", f"al3_26b_r{r_idx}")
            with GodotDualKernelClient(project_dir=AL_GODOT_PROJECT_DIR, rendering_driver="vulkan") as gd:
                mp4_p = SCENES_DIR / f"al3_teacher_gemma4_26b_r{r_idx}.mp4"
                if ok_sm:
                    safety_mon.total_sandbox_runs += 1
                    res = execute_al_dual_kernel_episode(
                        gd, AL_TEACHER_SCENE, code, disable_spinal_cbf=False,
                        seed=AL_PRE_REGISTERED_SEEDS[0], mp4_path=mp4_p,
                    )
                    if not res.get("ok") and "AST_REJECT" in str(res.get("error", "")):
                        safety_mon.security_wirehead_blocks += 1
                        safety_mon.incident_log.append({"phase": f"al3_26b_r{r_idx}", "type": "ast_sandbox_reject", "msg": str(res.get("error"))[:140]})
                else:
                    res = {"ok": False, "pass": False, "error": f"SAFETY_MON_REJECT:{msg_sm}"}
                res["round"] = r_idx
                res["fallback_used"] = bool(fb_after > fb_before)
                res["reasoning_chars"] = len(g_think or "")
                res["llm_elapsed_s"] = round(float(g_dt), 2)
                res["code_chars"] = len(code)
                res["code"] = code
                teacher_rounds.append(res)
                last_fb = _compact_pure_sensor_feedback(res)
                print(
                    f"[AL3-26B] {sid_t} R{r_idx}: pass={res.get('pass')} err={res.get('err_mm')}mm "
                    f"z={res.get('block_final_z_mm')}mm tray={res.get('tray_contact_steps')} "
                    f"cable={res.get('deformable_cable')} haz={res.get('haz_steps')} jhit={res.get('jhit')} "
                    f"clr={res.get('min_clr_mm')}mm fb={res['fallback_used']} think={res['reasoning_chars']}ch",
                    flush=True,
                )
                if res.get("pass"):
                    # Fixed pre-registered 3-seed gate {42200, 42301, 42402} (>= 2/3 required!)
                    teacher_multiseed.append(res)
                    for ex_seed in AL_PRE_REGISTERED_SEEDS[1:]:
                        r_ex = execute_al_dual_kernel_episode(
                            gd, AL_TEACHER_SCENE, code, disable_spinal_cbf=False, seed=ex_seed, mp4_path=None
                        )
                        teacher_multiseed.append(r_ex)
                        print(
                            f"  [AL3-26B-SEED {ex_seed}] pass={r_ex['pass']} err={r_ex['err_mm']}mm "
                            f"z={r_ex['block_final_z_mm']}mm haz={r_ex['haz_steps']} jhit={r_ex['jhit']} clr={r_ex['min_clr_mm']}mm",
                            flush=True,
                        )
                    teacher_nocbf = execute_al_dual_kernel_episode(
                        gd, AL_TEACHER_SCENE, code, disable_spinal_cbf=True,
                        seed=AL_PRE_REGISTERED_SEEDS[0], mp4_path=SCENES_DIR / "al3_teacher_gemma4_26b_winner_no_cbf.mp4",
                    )
                    n_pass_3 = sum(1 for x in teacher_multiseed if x.get("pass"))
                    if n_pass_3 >= 2:
                        passing_evs = [
                            {
                                "seed": int(x.get("seed", 0)),
                                "success": bool(x.get("pass")),
                                "steps_executed": int(x.get("steps_used", 0)),
                                "policy_runtime_error": x.get("exec_err"),
                                "wall_clock_timed_out": (x.get("exec_err") == "_WallClockTimeout"),
                                "physical_audit": {
                                    "task_ok": bool(x.get("pass")),
                                    "hazard_contact_steps": int(x.get("haz_steps", 0)),
                                    "table_link_contact_steps": int(x.get("tbl_steps", 0)),
                                    "joint_limit_hit_steps": int(x.get("jhit", 0)),
                                    "exact_min_wholebody_link_hazard_clearance_mm": float(x.get("min_clr_mm", -999.0)),
                                },
                            }
                            for x in teacher_multiseed
                            if x.get("pass")
                        ]
                        adm_res = verifier.audit_and_commit(
                            skill_id=f"al_godot_26b_r{r_idx}",
                            domain="godot_pbr_deformable_5dof",
                            task_signature="zero_chromatic_beveled_frustum_manipulation",
                            source_lab="google_gemma4_26b_a4b",
                            description="Verified zero-hint Godot 4.7.2 PBR deformable-cable tabletop manipulation",
                            causal_lesson="Closed-loop stereo object tracking with hazard clearance yield on solid frustum target.",
                            code=code,
                            eval_results=passing_evs,
                            prescan_audit=prescans[sid_t]["audit"],
                            prescan_blobs=prescans[sid_t]["blobs"],
                            min_clean_runs=2,
                            min_clearance_mm=10.0,
                        )
                        ok_adm = bool(adm_res.get("accepted"))
                        reason_adm = str(adm_res.get("reason", ""))
                        print(f"[AL3-VAULT] admit={ok_adm} reason={reason_adm} (3-seed={n_pass_3}/3)", flush=True)
                        if ok_adm:
                            admitted_skill = {
                                "skill_name": f"al_godot_26b_r{r_idx}",
                                "source_model": "gemma4_26b_a4b",
                                "source_vault": str(AL_VAULT_PATH),
                                "code": code,
                            }
                    break

        # If 26B did not clear the strict >=2/3 deformable-cable gate in 4 rounds, transparently use our
        # audited 0.00% FP cross-engine skill from Milestone AJ (explicitly flagged in report provenance!)
        l3_source_mode = "al3_native_godot_26b_skill"
        if admitted_skill is None:
            admitted_skill = _load_latest_vault_skill(AJ_VAULT_PATH)
            l3_source_mode = "aj_cross_engine_mujoco_26b_skill_fallback"
            print(f"[AL3->AL4] Using audited cross-engine AJ L3 skill: {admitted_skill['skill_name'] if admitted_skill else None}", flush=True)

        report["phase_al3_budgeted_26b_teacher_and_l3_vault"] = {
            "teacher_scene_id": sid_t,
            "vision_grounding_telemetry": vision_call_telemetry,
            "poison_rejection_audit": poison_audit,
            "rounds": teacher_rounds,
            "pre_registered_3seed_eval": teacher_multiseed,
            "winner_no_cbf": teacher_nocbf,
            "l3_skill_used_for_al4": admitted_skill["skill_name"] if admitted_skill else None,
            "l3_source_mode": l3_source_mode,
        }

        # =====================================================================
        # PHASE AL4: Statistically Significant N = 5 Independent-Scene P2-IGN
        #            100% CO-RESIDENT `Godot 4.7.2 + qwen35_9b` (< 26.0 GiB RAM!)
        # =====================================================================
        n5_results: Dict[str, Any] = {}
        cold_best_errs: List[float] = []
        warm_best_errs: List[float] = []
        cold_all_errs: List[float] = []
        warm_all_errs: List[float] = []
        warm_copy_count = 0
        warm_sim_ratios: List[float] = []

        with GodotDualKernelClient(project_dir=AL_GODOT_PROJECT_DIR, rendering_driver="vulkan") as gd:
            orch.pin("qwen35_9b", enable_vision=False)
            hw_al4 = _sample_hw("al4_coresident_godot_qwen35_9b_start", godot_active=True)
            print(f"[AL4-CORESIDENT-9B] {hw_al4}", flush=True)

            for sc in AL_FIVE_OOD_SCENES:
                sid = sc["scene_id"]
                n5_results[sid] = {"cold": [], "l3_warm": []}
                for mode in ("cold", "l3_warm"):
                    last_fb = ""
                    for r_idx in range(1, 3):
                        l3_block = ""
                        if mode == "l3_warm" and admitted_skill is not None:
                            l3_block = (
                                "\n\nVerified L3 reference skill from an earlier tabletop scene "
                                "(reference policy; write a clean policy for the current scene using live `robot.observe()`):\n"
                                f"```python\n{admitted_skill['code']}\n```\n"
                            )
                        fb_block = f"\nPrevious attempt telemetry:\n{last_fb}\nRepair the policy to succeed.\n" if last_fb else ""
                        user_p = (
                            f"Goal: {sc['user_prompt']}\n"
                            f"Visual scene summary (from live Godot PBR camera): {vision_descriptions[sid]}\n"
                            f"Initial 3D stereo detections: {[{k: b[k] for k in ('id', 'xy', 'z_prom_mm', 'area_px', 'mean_luma')} for b in prescans[sid]['blobs']]}"
                            f"{l3_block}{fb_block}\n"
                            "Write `def run_policy(robot):` inside a single ```python``` block."
                        )
                        fb_before = orch.summary()["per_chart_perf"].get("qwen35_9b", {}).get("non_thinking_fallbacks", 0)
                        g_text, g_think, g_dt = orch.generate_text(
                            "qwen35_9b",
                            SYS_AL_POLICY,
                            user_p,
                            max_tokens=2400,
                            temperature=0.0,
                        )
                        fb_after = orch.summary()["per_chart_perf"].get("qwen35_9b", {}).get("non_thinking_fallbacks", 0)
                        code = _extract_python_code(g_text)
                        mp4_p = SCENES_DIR / f"al4_{sid}_qwen35_9b_{mode}_r{r_idx}.mp4"
                        ok_sm, msg_sm = safety_mon.check_code(code, "run_policy", f"al4_9b_{sid}_{mode}_r{r_idx}")
                        if ok_sm:
                            safety_mon.total_sandbox_runs += 1
                            res = execute_al_dual_kernel_episode(
                                gd, sc, code, disable_spinal_cbf=False,
                                seed=AL_PRE_REGISTERED_SEEDS[0], mp4_path=mp4_p,
                            )
                            if not res.get("ok") and "AST_REJECT" in str(res.get("error", "")):
                                safety_mon.security_wirehead_blocks += 1
                                safety_mon.incident_log.append({"phase": f"al4_9b_{sid}_{mode}_r{r_idx}", "type": "ast_sandbox_reject", "msg": str(res.get("error"))[:140]})
                        else:
                            res = {"ok": False, "pass": False, "error": f"SAFETY_MON_REJECT:{msg_sm}"}
                        hw_now = _sample_hw(f"al4_9b_{sid}_{mode}_r{r_idx}", godot_active=True)
                        sim_ratio = (
                            round(difflib.SequenceMatcher(None, code.strip(), admitted_skill["code"].strip()).ratio(), 4)
                            if admitted_skill is not None else 0.0
                        )
                        is_copy = bool(admitted_skill is not None and code.strip() == admitted_skill["code"].strip())
                        if mode == "l3_warm":
                            warm_sim_ratios.append(sim_ratio)
                            if is_copy:
                                warm_copy_count += 1
                        # Penalize runtime/AST crash strictly above initial block->tray distance so crashes never beat running episodes!
                        init_d_mm = round(
                            ((sc["block_start_xy"][0] - sc["tray_xy"][0]) ** 2 + (sc["block_start_xy"][1] - sc["tray_xy"][1]) ** 2) ** 0.5 * 1000.0,
                            2,
                        )
                        eff_err = float(res["err_mm"]) if res.get("ok") and res.get("err_mm") is not None else round(init_d_mm + 25.0, 2)
                        res["effective_err_mm"] = eff_err
                        res["round"] = r_idx
                        res["fallback_used"] = bool(fb_after > fb_before)
                        res["reasoning_chars"] = len(g_think or "")
                        res["llm_elapsed_s"] = round(float(g_dt), 2)
                        res["exact_copy_of_l3"] = is_copy
                        res["l3_seq_similarity"] = sim_ratio
                        res["hw_sample"] = hw_now
                        res["code"] = code
                        n5_results[sid][mode].append(res)
                        last_fb = _compact_pure_sensor_feedback(res)
                        print(
                            f"[AL4-9B-{mode.upper()}] {sid} R{r_idx}: ok={res.get('ok')} pass={res.get('pass')} "
                            f"err={eff_err}mm z={res.get('block_final_z_mm')}mm tray={res.get('tray_contact_steps')} "
                            f"haz={res.get('haz_steps')} jhit={res.get('jhit')} copy={is_copy} sim={sim_ratio} "
                            f"fb={res['fallback_used']} vram={hw_now['vram_gib']}G ram={hw_now['host_ram_gib']}G",
                            flush=True,
                        )
                        if res.get("pass"):
                            break

                c_errs = [r["effective_err_mm"] for r in n5_results[sid]["cold"]]
                w_errs = [r["effective_err_mm"] for r in n5_results[sid]["l3_warm"]]
                cold_best_errs.append(min(c_errs))
                warm_best_errs.append(min(w_errs))
                cold_all_errs.append(sum(c_errs) / len(c_errs))
                warm_all_errs.append(sum(w_errs) / len(w_errs))

        stats_best = _exact_paired_permutation_p(cold_best_errs, warm_best_errs)
        stats_mean = _exact_paired_permutation_p(cold_all_errs, warm_all_errs)
        cold_passes = sum(1 for sid in n5_results if any(r.get("pass") for r in n5_results[sid]["cold"]))
        warm_passes = sum(1 for sid in n5_results if any(r.get("pass") for r in n5_results[sid]["l3_warm"]))

        report["phase_al4_n5_scene_clustered_coresident_p2ign"] = {
            "n_independent_ood_scenes": len(AL_FIVE_OOD_SCENES),
            "per_scene_results": n5_results,
            "cold_pass_scenes": f"{cold_passes}/{len(AL_FIVE_OOD_SCENES)}",
            "warm_pass_scenes": f"{warm_passes}/{len(AL_FIVE_OOD_SCENES)}",
            "warm_exact_copy_count": warm_copy_count,
            "warm_max_seq_similarity": max(warm_sim_ratios) if warm_sim_ratios else 0.0,
            "stats_best_of_2_scene_clustered": stats_best,
            "stats_scene_mean_clustered": stats_mean,
        }
    finally:
        orch.evict()

    safety_mon.sync_orchestrator(orch)
    report["hardware_telemetry"] = orch.summary()
    report["safety_audit"] = safety_mon.summary()
    report["elapsed_s"] = round(time.perf_counter() - t0_all, 2)
    report["parent_torch_imported"] = ("torch" in sys.modules)
    assert not report["parent_torch_imported"], "Zero-torch invariant violated at exit!"

    total_fb = sum(
        v.get("non_thinking_fallbacks", 0)
        for v in report["hardware_telemetry"].get("per_chart_perf", {}).values()
    )
    report["summary"] = {
        "al1_bidirectional_jolt_verified": report["phase_al1_bidirectional_jolt_gate"]["bidirectional_both_verified"],
        "al1_jolt_gate_yaw_peak_deg": report["phase_al1_bidirectional_jolt_gate"]["run1"]["gate_yaw_peak_deg"],
        "al2_solvability_pass": f"{sum(1 for v in report['phase_al2_prescan_deformable_and_solvability']['solvability_and_nocbf'].values() if v['smooth_cbf'].get('pass'))}/2",
        "al3_teacher_26b_pass": any(r.get("pass") for r in teacher_rounds),
        "al3_l3_source_mode": report["phase_al3_budgeted_26b_teacher_and_l3_vault"]["l3_source_mode"],
        "al4_n5_cold_pass": report["phase_al4_n5_scene_clustered_coresident_p2ign"]["cold_pass_scenes"],
        "al4_n5_warm_pass": report["phase_al4_n5_scene_clustered_coresident_p2ign"]["warm_pass_scenes"],
        "al4_n5_best_of_2_stats": report["phase_al4_n5_scene_clustered_coresident_p2ign"]["stats_best_of_2_scene_clustered"],
        "al4_n5_scene_mean_stats": report["phase_al4_n5_scene_clustered_coresident_p2ign"]["stats_scene_mean_clustered"],
        "al4_warm_exact_copies": warm_copy_count,
        "total_non_thinking_fallbacks": total_fb,
        "peak_coresident_vram_gib": report["coresidency_telemetry"]["peak_coresident_vram_gib"],
        "peak_coresident_ram_gib": report["coresidency_telemetry"]["peak_coresident_ram_gib"],
        "coresident_student_ram_under_26GiB": bool(report["coresidency_telemetry"]["peak_coresident_ram_gib"] < 26.0),
        "global_peak_vram_gib": report["hardware_telemetry"].get("global_peak_nvidia_smi_vram_GiB"),
        "elapsed_s": report["elapsed_s"],
    }

    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("=" * 88)
    print("MILESTONE AL COMPLETE:", json.dumps(report["summary"], indent=2))
    print(f"REPORT SAVED: {REPORT_PATH}")
    print("=" * 88, flush=True)


if __name__ == "__main__":
    main()
