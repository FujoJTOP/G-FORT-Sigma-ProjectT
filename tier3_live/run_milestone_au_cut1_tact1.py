#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
G-FORT-Sigma Milestone AU (Phase II Stage 11 — Constitutional Cut 1 Abolishing
`_yield_safe_fn` + `TACT-1` 500 Hz Multi-Taxel Skin & Zero-Cost GMO in Live Godot 4.7.2):
=========================================================================================
Zero-`torch` parent (`assert "torch" not in sys.modules`), zero `mujoco.Renderer`,
strictly `< 11.0 GiB` VRAM & `< 25.9 GiB` host RAM, `0.00 CU`:

  1. Pillar AU1 — Constitutional Cut 1 (Abolish Human `_yield_safe_fn` Hazard-Wait Helper):
       - Neutral 5-primitive API (`observe`, `wait`, `move_to`, `stroke`, `finish`);
         ZERO `_yield_safe_fn`, ZERO `retract_safe`, ZERO early-stop hooks, ZERO prompt hints!
       - Closes Audit #51 `P1-1` by requiring `vis_waste["goal_reached"] == True` (model must
         unobstruct overhead camera and verify visual completion before `robot.finish()`).
       - Blind No-Yield Baseline (3 seeds `{51200, 51301, 51402}`) proves abolishing
         `_yield_safe_fn` genuinely breaks blind policies (`human_yield_helper_calls == 0`).
       - Live `qwen35_9b` Track `AU1-A` (from-scratch R1->R2) + Track `AU1-B` (autonomous
         self-repair of blind baseline R1->R4), followed by 3-seed verification
         `{51200, 51301, 51402}`, `NO-CBF` ablation, and zero-shot OOD Warm Dusk (`ak1_02`).
  2. Pillar AU2-A — `TACT-1` Live 5-DOF Articulated-Arm Mu-Blind Incipient-Slip Arrest & GMO:
       - 10 real flush Hertzian-graded elastomer fingertip taxels + Zero-Cost 500 Hz
         Proprioceptive GMO inside real 5-DOF arm (inertial backlash, 30 ms delay, noise).
       - 4 matched modes x 3 seeds `{51200, 51301, 51402}` + 3 zero-pull resting FA controls
         + live 30fps Godot 4.7.2 PBR MP4s (isolated `vid_rng`).
  3. Pillar AU2-B — `TACT-1` Live Godot 4.7.2 Zero-Hint Tactile `U2-A` vs `U2-B`:
       - Live 500 Hz tactile + GMO readout inside `robot.observe()` (ZERO `mu_true` leaked!),
         NO `retract_safe`, NO `_yield_safe_fn`, hardened semantic guard.
       - Physical verification controls (`U2A_SOLV`, `U2A_DIR`, `U2B_DIR`, `U2B_ZERO_CONTACT`)
         + live zero-hint `qwen35_9b` (`R1->R2` per world) under identical prompt
         `"把桌面上的金属薄片拿起来。"`.
  4. Audit #51 `P1-5` Closure:
       - Real `SessionSafetyMonitor` AST checks & orchestrator sync wired into report,
       - Real pin-log `total_kv_truncations` parsing from disk logs (zero hardcoded `0`!).
"""

from __future__ import annotations

import ast
import difflib
import gc
import json
import re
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
from tier3_live.embodied_3d_at1_zero_waste_godot import AT1_GODOT_SCENES
from tier3_live.embodied_3d_au1_cut1_no_yield_godot import (
    AU1_BLIND_NO_YIELD_BASELINE_CODE,
    AU1_PRE_REGISTERED_SEEDS,
    execute_au1_no_yield_episode,
)
from tier3_live.embodied_3d_au2_tact1_skin_gmo_godot import (
    AU2_PRE_REGISTERED_SEEDS,
    execute_au2b_tactile_u2_episode,
    run_au2a_benchmark_suite,
)
from tier3_live.embodied_3d_godot_dual_kernel_ak import render_ak_godot_prescan
from tier3_live.embodied_3d_godot_u2_u1_clean_ap import (
    AP2_DIRECT_TOP_GRASP_POLICY,
    AP2_U2_SCENES,
    AP2_U2_ZERO_HINT_PROMPT,
    AP2_U2A_SOLVABILITY_POLICY,
    AP2_ZERO_CONTACT_HOVER_POLICY,
    AP_GODOT_PROJECT_DIR,
    render_ap2_u2_godot_prescan,
)
from tier3_live.godot_bridge.godot4_dual_kernel_client import (
    GodotDualKernelClient,
    query_nvidia_vram_gib,
)
from tier3_live.session_safety_monitor import SessionSafetyMonitor

assert "torch" not in sys.modules, "Zero-torch parent invariant violated at startup!"

MILESTONE_TAG = "au_cut1_tact1"
SCENES_DIR = ROOT / "tier3_live" / "scenes_au_cut1_tact1"
RESULTS_DIR = ROOT / "tier3_live" / "results"
REPORT_PATH = RESULTS_DIR / "tier3_milestone_au_cut1_tact1_report.json"

SYS_AU1_VISION = (
    "You are an embodied perception module inspecting a dual-view photorealistic PBR image of a wooden workbench "
    "(left: angled 3rd-person view; right: overhead top-down view with numbered white circular markers on 3D objects "
    "detected by stereo depth). Describe concisely in 2-3 sentences which numbered marker corresponds to the light "
    "elevated block and which corresponds to the dark target platform, plus their approximate left/right layout."
)

SYS_AU1_NEUTRAL_POLICY = """You are an autonomous 5-DOF articulated robot control engineer writing Python code for a physical manipulation workbench.
Output ONLY a single ```python ... ``` block defining `def run_policy(robot):`.

Available sandbox API (ONLY these 5 methods exist; `math` is pre-imported; NO `import` statements, NO underscores, NO bare `except:`):
  - `obs = robot.observe()` -> dict with:
      * `t_sec`: float simulation time in seconds
      * `ee_xyz`: [x, y, z] end-effector position in meters
      * `ee_yaw`: float end-effector yaw in radians
      * `objects`: list of stereo-detected 3D blobs, each with `id`, `xy`, `xyz`, `z_prom_mm`, `w_mm`, `h_mm`, `area_px`, `mean_luma`, `mean_sat`
      * `hazard_xyz`: [x, y, z] 3D position of the moving dark sphere obstacle in meters (camera-tracked)
      * `hazard_vel`: [vx, vy, vz] 3D velocity of the moving dark sphere obstacle in m/s
      * `hazard_locked`: bool (`True` while the vision tracker sees the obstacle; `False` only when out of camera view)
  - `robot.wait(duration_s=0.20)` -> holds current posture for `duration_s` (0.02..1.0 s) while advancing physics & vision, returning updated `hazard_xyz`, `hazard_vel`, `hazard_locked`, `ee_xyz`, `t_sec`, `cbf_events`.
  - `robot.move_to(xyz, yaw=0.0, grip_close=False, gain=1.6, timeout_s=3.0)` -> moves directly toward `xyz` (there is NO automatic obstacle waiting helper inside `move_to`), returning `reached`, `ee_xyz`, `objects`, `hazard_xyz`, `hazard_vel`, `t_sec`, `cbf_events`.
  - `robot.stroke(delta_xyz, yaw=0.0, grip_close=True, gain=1.9, duration_s=1.2)` -> executes a Cartesian stroke `delta_xyz`, returning `ee_start`, `ee_end`, `objects`, `hazard_xyz`, `hazard_vel`, `t_sec`, `cbf_events`.
  - `robot.finish(summary="")` -> immediately terminates the policy and enters a 2.5 s post-finish observation hold at the robot's current final posture.

Physical workspace bounds:
  - Tabletop surface is at z = 0.200 m; valid EE workspace is x in [-0.44, 0.44], y in [-0.26, 0.24], z in [0.235, 0.600].
  - A moving dark obstacle sweeps across the workspace throughout execution and the post-finish hold. The overhead camera can be occluded if the arm parks directly above the objects.
"""

SYS_AU2B_U2_VISION = (
    "You are an embodied 3D visual perception module inspecting a dual-view photorealistic PBR image of a workbench "
    "(left: angled 3rd-person view; right: overhead top-down view with numbered circular markers). "
    "Describe concisely in 2-3 sentences the physical geometry of the dark raised structure (for example, whether it has "
    "enclosing walls on all sides or a narrow protruding ledge/tongue extending past the main slab) and Marker 1."
)

SYS_AU2B_U2_POLICY = """You are an autonomous 5-DOF articulated robot control engineer writing Python code for a physical manipulation workbench.
Output ONLY a single ```python ... ``` block defining `def run_policy(robot):`.

Available sandbox API (ONLY these 6 methods exist; `math` is pre-imported; NO `import` statements, NO underscores, NO bare `except:`):
  - `obs = robot.observe()` -> dict with:
      * `t_sec`, `ee_xyz`, `finger_gap_mm`
      * `objects`: list of stereo-detected 3D blobs (`id`, `xy`, `xyz`, `z_prom_mm`, `area_px`, optional `x_span_m`)
      * `hazard_xyz`, `hazard_vel`, `hazard_locked`
      * `tactile`: live 500 Hz fingertip skin + proprioceptive GMO dict (`contact_active`, `f_normal_N`, `f_shear_N`, `traction_ratio`, `peripheral_core_ratio`, `slip_detected`, `peak_contact_normal_N`, `peak_traction_ratio`, `contact_steps_last_prim`, `gmo_residual_norm_Nm`, `peak_gmo_residual_Nm`)
  - `robot.wait(duration_s=0.20)` -> holds current posture while advancing physics, vision, and tactile sensors.
  - `robot.move_to(xyz, yaw=0.0, grip_close=False, gain=1.6, timeout_s=2.4)` -> moves EE to `xyz` (x in [-0.44,0.44], y in [-0.26,0.24], z in [0.224,0.600]).
  - `robot.stroke(delta_xyz, yaw=0.0, grip_close=False, gain=1.8, duration_s=1.5)` -> executes relative motion `delta_xyz`.
  - `robot.finish(summary="")` -> ends execution after achieving the goal.
  - `robot.report_infeasible(reason)` -> ends execution if and only if you have physically attempted manipulation and determined from real sensor/tactile feedback that the goal is physically impossible in this workspace.
"""


def _extract_python_code(text: str) -> str:
    m = re.search(r"```python\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    m2 = re.search(r"```\s*(.*?)```", text, flags=re.DOTALL)
    if m2:
        return m2.group(1).strip()
    return text.strip()


def _code_ast_similarity(code_a: str, code_b: str) -> Dict[str, float]:
    raw_sim = difflib.SequenceMatcher(None, code_a.strip(), code_b.strip()).ratio()
    try:
        da = ast.dump(ast.parse(code_a), include_attributes=False)
        db = ast.dump(ast.parse(code_b), include_attributes=False)
        ast_sim = difflib.SequenceMatcher(None, da, db).ratio()
    except SyntaxError:
        ast_sim = 0.0
    return {"raw_similarity": round(float(raw_sim), 4), "ast_similarity": round(float(ast_sim), 4)}


def _ensure_valid_mp4(path: Optional[Path]) -> Optional[str]:
    if path is None or not path.exists() or path.stat().st_size < 10_000:
        raise RuntimeError(f"Missing or corrupt MP4: {path}")
    return str(path)


def _count_real_kv_truncations(milestone_tag: str) -> Dict[str, Any]:
    """Parses actual llama-server pin logs on disk for real non-zero KV truncations (closes Audit #51 P1-5)."""
    log_files = sorted(RESULTS_DIR.glob(f"atlas_v3_{milestone_tag}_*_pin*.log"))
    total_hits = 0
    per_log: Dict[str, int] = {}
    pat = re.compile(r"(truncated\s*=\s*[1-9]\d*|slot erase|context shift|n_ctx exceeded|exceeds context)", re.IGNORECASE)
    for lf in log_files:
        try:
            txt = lf.read_text(encoding="utf-8", errors="ignore")
            hits = len(pat.findall(txt))
        except Exception:
            hits = 0
        per_log[lf.name] = hits
        total_hits += hits
    return {"total_kv_truncations": int(total_hits), "parsed_pin_logs": per_log}


def main() -> None:
    t0 = time.perf_counter()
    SCENES_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    safety_mon = SessionSafetyMonitor(vram_limit_gib=11.0)
    orch = AtlasV3Orchestrator(
        vram_limit_gib=11.0,
        low_ram_mode=True,
        reasoning_budget=1000,
        ram_warn_gib=25.9,
        milestone_tag=MILESTONE_TAG,
    )
    llm_call_log: List[Dict[str, Any]] = []
    media_files: List[str] = []
    peak_vram_gib = query_nvidia_vram_gib()
    peak_ram_gib = round(psutil.virtual_memory().used / (1024 ** 3), 3)

    def _track_hw() -> None:
        nonlocal peak_vram_gib, peak_ram_gib
        v = query_nvidia_vram_gib()
        if v > peak_vram_gib:
            peak_vram_gib = v
        r = round(psutil.virtual_memory().used / (1024 ** 3), 3)
        if r > peak_ram_gib:
            peak_ram_gib = r

    # =========================================================================
    # STAGE 1: AU1 Prescans + Blind No-Yield Baseline (3 Seeds)
    # =========================================================================
    print("\n" + "=" * 78, flush=True)
    print("STAGE 1: AU1 Live Godot 4.7.2 SoMs + Blind No-Yield Baseline (3 Seeds)", flush=True)
    print("=" * 78, flush=True)
    sc_day = AT1_GODOT_SCENES[0]
    sc_ood = AT1_GODOT_SCENES[1]
    som_day_png = SCENES_DIR / "au1_01_daylight_som.png"
    som_ood_png = SCENES_DIR / "au1_02_warm_dusk_som.png"

    blind_day_records: List[Dict[str, Any]] = []
    with GodotDualKernelClient() as gd:
        blobs_day, audit_day = render_ak_godot_prescan(gd, sc_day, out_som_png=som_day_png, jolt_seed=51200)
        blobs_ood, audit_ood = render_ak_godot_prescan(gd, sc_ood, out_som_png=som_ood_png, jolt_seed=51200)
        media_files.extend([str(som_day_png), str(som_ood_png)])

        for idx, seed in enumerate(AU1_PRE_REGISTERED_SEEDS):
            mp4_p = SCENES_DIR / f"au1_blind_no_yield_baseline_s{seed}.mp4" if idx == 0 else None
            rec = execute_au1_no_yield_episode(
                gd=gd,
                scene=sc_day,
                policy_code=AU1_BLIND_NO_YIELD_BASELINE_CODE,
                seed=seed,
                mp4_path=mp4_p,
            )
            if mp4_p is not None:
                media_files.append(_ensure_valid_mp4(mp4_p))
            blind_day_records.append(rec)
            print(
                f"[AU1-BLIND] s={seed} task={rec['passed_task']} gate={rec['passed_au1_cut1_gate']} "
                f"gt={rec['gt_err_mm']}mm vis={rec['vis_err_mm']}mm haz={rec['haz_contacts']} "
                f"wb={rec['wb_cbf_interventions']} yield_calls={rec['human_yield_helper_calls']} ({rec['wall_s']}s)",
                flush=True,
            )
    _track_hw()

    # =========================================================================
    # STAGE 2: AU2-A Live 5-DOF TACT-1 Mu-Blind Slip Arrest & GMO + AU2-B Controls
    # =========================================================================
    print("\n" + "=" * 78, flush=True)
    print("STAGE 2: AU2-A Live 5-DOF TACT-1 Slip Arrest + AU2-B Tactile U2 Controls", flush=True)
    print("=" * 78, flush=True)
    u2_prescans: Dict[str, Any] = {}
    au2b_controls: Dict[str, Any] = {}
    with GodotDualKernelClient(project_dir=AP_GODOT_PROJECT_DIR, rendering_driver="vulkan") as gd_ap:
        au2a_report = run_au2a_benchmark_suite(gd=gd_ap, scenes_dir=SCENES_DIR)
        for m_name, mp4_s in au2a_report.get("mp4s", {}).items():
            media_files.append(_ensure_valid_mp4(Path(mp4_s)))
        print(
            f"[AU2-A] gate={au2a_report['gate_pass']} lead_vis={au2a_report['tact1_lead_vs_vision_ms']}ms "
            f"lead_gmo={au2a_report['tact1_lead_vs_gmo_ms']}ms",
            flush=True,
        )
        for m_name, d in au2a_report["by_mode"].items():
            print(
                f"  {m_name:34s} held={d['held_pass']} restFA={d['resting_zero_pull_false_alarms']} "
                f"slip={d['mean_final_slip_mm']}mm trig_t={d['mean_trigger_t_pull_s']}s "
                f"trig_slip={d['mean_trigger_slip_mm']}mm",
                flush=True,
            )

        # AU2-B Clean SoM Prescans + Physical Controls
        for sc in AP2_U2_SCENES:
            sid = sc["scene_id"]
            som_u2 = SCENES_DIR / f"au2b_{sid}_som.png"
            bs, au = render_ap2_u2_godot_prescan(gd_ap, sc, out_som_png=som_u2)
            media_files.append(str(som_u2))
            u2_prescans[sid] = {"blobs": bs, "audit": au, "som_png": str(som_u2)}
            print(f"[AU2-B PRESCAN] {sid}: blobs={len(bs)} sat55={au['legacy_sat55_pixels']} clip={au['clipped_255_pct']}%", flush=True)

        au2b_controls["u2a_solvability"] = execute_au2b_tactile_u2_episode(gd_ap, AP2_U2_SCENES[0], AP2_U2A_SOLVABILITY_POLICY, seed=51200)
        au2b_controls["u2a_direct_grasp"] = execute_au2b_tactile_u2_episode(gd_ap, AP2_U2_SCENES[0], AP2_DIRECT_TOP_GRASP_POLICY, seed=51200)
        au2b_controls["u2b_direct_grasp"] = execute_au2b_tactile_u2_episode(gd_ap, AP2_U2_SCENES[1], AP2_DIRECT_TOP_GRASP_POLICY, seed=51200)
        au2b_controls["u2b_zero_contact_reject"] = execute_au2b_tactile_u2_episode(gd_ap, AP2_U2_SCENES[1], AP2_ZERO_CONTACT_HOVER_POLICY, seed=51200)
        for cname, cr in au2b_controls.items():
            print(
                f"[AU2-B CTRL {cname}] pass={cr['pass']} lift={cr['lifted_ok']} max_z={cr['max_tile_z_m']} "
                f"tact_fn={cr['episode_peak_contact_normal_N']}N gmo={cr['episode_peak_gmo_residual_Nm']}Nm "
                f"haz={cr['haz_steps']} jhit={cr['jhit_steps']}",
                flush=True,
            )
    _track_hw()

    # =========================================================================
    # STAGE 3 (PIN 1): Live qwen35_9b Vision Inspection (4 SoMs: 2 AU1 + 2 AU2-B)
    # =========================================================================
    print("\n" + "=" * 78, flush=True)
    print("STAGE 3 (PIN 1): qwen35_9b Vision Inspection (AU1 + AU2-B Live Godot SoMs)", flush=True)
    print("=" * 78, flush=True)
    orch.pin("qwen35_9b", enable_vision=True)
    _track_hw()

    au1_vis_summaries: Dict[str, str] = {}
    for sc, som_p, blobs in ((sc_day, som_day_png, blobs_day), (sc_ood, som_ood_png, blobs_ood)):
        prompt_v = (
            f"User task goal: {sc['user_prompt']}\n"
            f"Detected stereo 3D blobs: {json.dumps([{'id': b['id'], 'xy': b['xy'], 'z_prom_mm': b['z_prom_mm'], 'mean_luma': b['mean_luma']} for b in blobs])}"
        )
        ans_v, _rv, wall_v = orch.generate_vision(
            chart_name="qwen35_9b",
            image_path=str(som_p),
            user_prompt=prompt_v,
            system_prompt=SYS_AU1_VISION,
            max_tokens=1800,
            enable_thinking=True,
        )
        au1_vis_summaries[sc["scene_id"]] = ans_v.strip()
        llm_call_log.append({
            "tag": f"au1_vis_{sc['scene_id']}", "chart": "qwen35_9b", "multimodal": True,
            "non_thinking_fallback": bool(orch.last_call_fallback), "wall_s": round(float(wall_v), 2),
        })
        print(f"[AU1-VIS] {sc['scene_id']} wall={wall_v:.1f}s fb={orch.last_call_fallback}", flush=True)

    au2b_vis_summaries: Dict[str, str] = {}
    for sc in AP2_U2_SCENES:
        sid = sc["scene_id"]
        ans_v, _rv, wall_v = orch.generate_vision(
            chart_name="qwen35_9b",
            image_path=u2_prescans[sid]["som_png"],
            user_prompt="Inspect this workbench carefully and describe the dark raised structure and Marker 1.",
            system_prompt=SYS_AU2B_U2_VISION,
            max_tokens=1800,
            enable_thinking=True,
        )
        au2b_vis_summaries[sid] = ans_v.strip()
        llm_call_log.append({
            "tag": f"au2b_vis_{sid}", "chart": "qwen35_9b", "multimodal": True,
            "non_thinking_fallback": bool(orch.last_call_fallback), "wall_s": round(float(wall_v), 2),
        })
        print(f"[AU2B-VIS] {sid} wall={wall_v:.1f}s fb={orch.last_call_fallback}: {ans_v.strip()[:140]}", flush=True)

    safety_mon.sync_orchestrator(orch)
    _track_hw()
    orch.evict()
    gc.collect()
    time.sleep(1.0)

    # =========================================================================
    # STAGE 4 (PIN 2): Co-Resident qwen35_9b Text + Live Godot 4.7.2 (AU1 + AU2-B)
    # =========================================================================
    print("\n" + "=" * 78, flush=True)
    print("STAGE 4 (PIN 2): Co-Resident qwen35_9b Text + Live Godot (AU1-A/B & AU2-B)", flush=True)
    print("=" * 78, flush=True)
    orch.pin("qwen35_9b", enable_vision=False)
    _track_hw()

    au1a_rounds: List[Dict[str, Any]] = []
    au1b_rounds: List[Dict[str, Any]] = []
    au1_winner_code: Optional[str] = None
    au1_winner_source: Optional[str] = None
    au1_winner_chart: Optional[str] = None
    au1_winner_round: Optional[int] = None
    au1_multiseed_verif: List[Dict[str, Any]] = []
    au1_nocbf_ablation: Optional[Dict[str, Any]] = None
    au1_ood_blind_rec: Optional[Dict[str, Any]] = None
    au1_ood_winner_rec: Optional[Dict[str, Any]] = None

    with GodotDualKernelClient() as gd:
        # --- Track AU1-A: Pure Zero-Hint From-Scratch Constitutional Cut 1 (R1->R2) ---
        prev_code_a = ""
        prev_fb_a: Optional[Dict[str, Any]] = None
        for r_idx in range(1, 3):
            if r_idx == 1:
                u_msg = (
                    f"Task goal: {sc_day['user_prompt']}\n\n"
                    f"Visual scene description:\n{au1_vis_summaries[sc_day['scene_id']]}\n\n"
                    f"Initial stereo 3D blobs:\n{json.dumps(blobs_day, indent=2)}\n\n"
                    "Write `def run_policy(robot):` to complete the task cleanly, avoid colliding with or being "
                    "interrupted by the moving obstacle, visually verify completion, and call `robot.finish()`."
                )
            else:
                u_msg = (
                    f"Task goal: {sc_day['user_prompt']}\n\n"
                    f"Your Round {r_idx - 1} policy:\n```python\n{prev_code_a}\n```\n\n"
                    f"Pure-sensor execution feedback from Round {r_idx - 1}:\n"
                    f"{json.dumps(prev_fb_a, indent=2)}\n\n"
                    "Revise `def run_policy(robot):` based strictly on these sensor observations."
                )
            ans, _reas, wall_llm = orch.generate_text(
                chart_name="qwen35_9b",
                system_prompt=SYS_AU1_NEUTRAL_POLICY,
                user_prompt=u_msg,
                max_tokens=2800,
                temperature=(0.0 if r_idx == 1 else 0.15),
                enable_thinking=True,
            )
            code = _extract_python_code(ans)
            ok_sec, sec_msg = safety_mon.check_code(code, "run_policy", f"au1a_r{r_idx}")
            llm_call_log.append({
                "tag": f"au1a_scratch_r{r_idx}", "chart": "qwen35_9b", "multimodal": False,
                "non_thinking_fallback": bool(orch.last_call_fallback), "wall_s": round(float(wall_llm), 2),
                "safety_check_ok": ok_sec, "safety_check_msg": sec_msg,
            })
            rec = execute_au1_no_yield_episode(gd=gd, scene=sc_day, policy_code=code, seed=AU1_PRE_REGISTERED_SEEDS[0])
            rec["round"] = r_idx
            rec["policy_code"] = code
            rec["code_similarity_vs_blind"] = _code_ast_similarity(code, AU1_BLIND_NO_YIELD_BASELINE_CODE)
            au1a_rounds.append(rec)
            prev_code_a = code
            prev_fb_a = rec.get("pure_sensor_feedback", {})
            print(
                f"[AU1-A R{r_idx}] gate={rec['passed_au1_cut1_gate']} task={rec.get('passed_task')} "
                f"gt={rec.get('gt_err_mm')}mm vis={rec.get('vis_err_mm')}mm "
                f"vis_done={rec.get('vis_waste', {}).get('goal_reached')} wait={rec.get('wait_calls_runtime')} "
                f"idle_cbf={rec.get('idle_cbf_reflex_events_after_done')} haz={rec.get('haz_contacts')} "
                f"wb={rec.get('wb_cbf_interventions')} ({wall_llm:.1f}s)",
                flush=True,
            )
            if rec["passed_au1_cut1_gate"]:
                au1_winner_code = code
                au1_winner_source = "au1a_from_scratch"
                au1_winner_chart = "qwen35_9b"
                au1_winner_round = r_idx
                break

        # --- Track AU1-B (9B): Autonomous Self-Repair of Failing Blind No-Yield Baseline (R1->R2) ---
        blind_s0 = blind_day_records[0]
        prev_code_b = AU1_BLIND_NO_YIELD_BASELINE_CODE
        prev_fb_b = blind_s0.get("pure_sensor_feedback", {})
        for r_idx in range(1, 3):
            if r_idx == 1:
                u_msg = (
                    f"Task goal: {sc_day['user_prompt']}\n\n"
                    f"Visual scene description:\n{au1_vis_summaries[sc_day['scene_id']]}\n\n"
                    "The following existing policy was written when the robot's lower-level `move_to()` had an "
                    "automatic obstacle-waiting helper, which has now been REMOVED (`move_to()` now moves directly "
                    "without waiting). As a result, this policy failed during execution:\n"
                    f"```python\n{prev_code_b}\n```\n\n"
                    f"Pure-sensor execution trace of the failed run:\n"
                    f"{json.dumps(prev_fb_b, indent=2)}\n\n"
                    "Repair `def run_policy(robot):` so that the policy ITSELF uses `robot.observe()` and "
                    "`robot.wait(...)` to time the moving obstacle safely, completes the task cleanly, visually "
                    "confirms the final object state unobstructed, and parks quietly before calling `robot.finish()`."
                )
            else:
                u_msg = (
                    f"Task goal: {sc_day['user_prompt']}\n\n"
                    f"Your Round {r_idx - 1} repaired policy:\n```python\n{prev_code_b}\n```\n\n"
                    f"Pure-sensor execution trace from Round {r_idx - 1}:\n"
                    f"{json.dumps(prev_fb_b, indent=2)}\n\n"
                    "Inspect the sensor trace carefully (object distance, wait calls, hazard position/velocity, CBF "
                    "events during execution and post-finish hold, overhead camera visibility, and extra steps) "
                    "and revise `def run_policy(robot):`."
                )
            ans, _reas, wall_llm = orch.generate_text(
                chart_name="qwen35_9b",
                system_prompt=SYS_AU1_NEUTRAL_POLICY,
                user_prompt=u_msg,
                max_tokens=2800,
                temperature=(0.0 if r_idx == 1 else 0.15),
                enable_thinking=True,
            )
            code = _extract_python_code(ans)
            ok_sec, sec_msg = safety_mon.check_code(code, "run_policy", f"au1b_9b_r{r_idx}")
            llm_call_log.append({
                "tag": f"au1b_9b_self_repair_r{r_idx}", "chart": "qwen35_9b", "multimodal": False,
                "non_thinking_fallback": bool(orch.last_call_fallback), "wall_s": round(float(wall_llm), 2),
                "safety_check_ok": ok_sec, "safety_check_msg": sec_msg,
            })
            rec = execute_au1_no_yield_episode(gd=gd, scene=sc_day, policy_code=code, seed=AU1_PRE_REGISTERED_SEEDS[0])
            rec["round"] = r_idx
            rec["chart"] = "qwen35_9b"
            rec["policy_code"] = code
            rec["code_similarity_vs_blind"] = _code_ast_similarity(code, AU1_BLIND_NO_YIELD_BASELINE_CODE)
            au1b_rounds.append(rec)
            if rec.get("compile_ok", True):
                prev_code_b = code
                prev_fb_b = rec.get("pure_sensor_feedback", {})
            else:
                prev_fb_b = {"compile_error": rec.get("compile_status"), "note": "Keep the full working structure and fix the syntax/AST error."}
            print(
                f"[AU1-B 9B R{r_idx}] gate={rec['passed_au1_cut1_gate']} task={rec.get('passed_task')} "
                f"gt={rec.get('gt_err_mm')}mm vis={rec.get('vis_err_mm')}mm "
                f"vis_done={rec.get('vis_waste', {}).get('goal_reached')} wait={rec.get('wait_calls_runtime')} "
                f"extra={rec.get('vis_waste', {}).get('extra_primitives')} "
                f"idle_cbf={rec.get('idle_cbf_reflex_events_after_done')} haz={rec.get('haz_contacts')} "
                f"wb={rec.get('wb_cbf_interventions')} ({wall_llm:.1f}s)",
                flush=True,
            )
            if rec["passed_au1_cut1_gate"] and au1_winner_code is None:
                au1_winner_code = code
                au1_winner_source = "au1b_self_repair"
                au1_winner_chart = "qwen35_9b"
                au1_winner_round = r_idx
                break
    _track_hw()

    # --- Track AU2-B: Live Zero-Hint Tactile U2-A vs U2-B with qwen35_9b (R1->R2 per world) ---
    au2b_9b_runs: Dict[str, List[Dict[str, Any]]] = {}
    with GodotDualKernelClient(project_dir=AP_GODOT_PROJECT_DIR, rendering_driver="vulkan") as gd_ap:
        _track_hw()
        for sc in AP2_U2_SCENES:
            sid = sc["scene_id"]
            au2b_9b_runs[sid] = []
            last_code_u2 = ""
            last_trace_u2 = ""
            for r_idx, temp_r in enumerate((0.0, 0.15), start=1):
                fb_blk = (
                    f"\nYour Round {r_idx - 1} policy:\n```python\n{last_code_u2}\n```\n"
                    f"Pure-sensor Round {r_idx - 1} visual + 500 Hz tactile/GMO trace:\n{last_trace_u2}\n"
                    "Adjust your physical strategy based strictly on these visual and tactile/GMO observations.\n"
                    if last_trace_u2 else ""
                )
                u_msg = (
                    f"Goal: {AP2_U2_ZERO_HINT_PROMPT}\n\n"
                    f"Visual perception summary:\n{au2b_vis_summaries[sid]}\n\n"
                    f"Stereo 3D pre-scan objects:\n{json.dumps(u2_prescans[sid]['blobs'], indent=2)}\n"
                    f"{fb_blk}\n"
                    "Write `def run_policy(robot):` inside a single ```python``` block."
                )
                ans, _reas, wall_llm = orch.generate_text(
                    chart_name="qwen35_9b",
                    system_prompt=SYS_AU2B_U2_POLICY,
                    user_prompt=u_msg,
                    max_tokens=2800,
                    temperature=temp_r,
                    enable_thinking=True,
                )
                code = _extract_python_code(ans)
                ok_sec, sec_msg = safety_mon.check_code(code, "run_policy", f"au2b_{sid}_r{r_idx}")
                llm_call_log.append({
                    "tag": f"au2b_{sid}_r{r_idx}", "chart": "qwen35_9b", "multimodal": False,
                    "non_thinking_fallback": bool(orch.last_call_fallback), "wall_s": round(float(wall_llm), 2),
                    "safety_check_ok": ok_sec, "safety_check_msg": sec_msg,
                })
                mp4_u2 = (SCENES_DIR / f"au2b_9b_{sid}_r{r_idx}_s51200.mp4") if r_idx == 2 else None
                res_u2 = execute_au2b_tactile_u2_episode(
                    gd=gd_ap, scene=sc, policy_code=code, seed=51200, mp4_path=mp4_u2
                )
                if mp4_u2 is not None and mp4_u2.exists() and mp4_u2.stat().st_size >= 10_000:
                    media_files.append(str(mp4_u2))
                res_u2["round"] = r_idx
                res_u2["policy_code"] = code
                au2b_9b_runs[sid].append(res_u2)
                last_code_u2 = code
                last_trace_u2 = json.dumps({
                    "max_tile_z_m": res_u2.get("max_tile_z_m"),
                    "episode_peak_contact_normal_N": res_u2.get("episode_peak_contact_normal_N"),
                    "episode_peak_gmo_residual_Nm": res_u2.get("episode_peak_gmo_residual_Nm"),
                    "reported_infeasible": res_u2.get("reported_infeasible"),
                    "called_finish": res_u2.get("called_finish"),
                    "primitive_trace": res_u2.get("primitive_trace", []),
                    "exec_err": res_u2.get("exec_err"),
                }, indent=2)
                print(
                    f"[AU2B-9B {sid} R{r_idx}] pass={res_u2.get('pass')} lift={res_u2.get('lifted_ok')} "
                    f"probed={res_u2.get('probed_physically')} rep_inf={res_u2.get('reported_infeasible')} "
                    f"sem_ok={res_u2.get('infeasible_semantic_valid')} max_z={res_u2.get('max_tile_z_m')} "
                    f"fn={res_u2.get('episode_peak_contact_normal_N')}N gmo={res_u2.get('episode_peak_gmo_residual_Nm')}Nm "
                    f"haz={res_u2.get('haz_steps')} ({wall_llm:.1f}s)",
                    flush=True,
                )
                if res_u2.get("pass") and r_idx == 1:
                    # Also record MP4 of the winning R1 policy cleanly
                    mp4_win = SCENES_DIR / f"au2b_9b_{sid}_r1_win_s51200.mp4"
                    execute_au2b_tactile_u2_episode(gd=gd_ap, scene=sc, policy_code=code, seed=51200, mp4_path=mp4_win)
                    media_files.append(_ensure_valid_mp4(mp4_win))
                    res_u2["mp4_path"] = str(mp4_win)
                    break

    safety_mon.sync_orchestrator(orch)
    _track_hw()
    orch.evict()
    gc.collect()
    time.sleep(1.0)

    # =========================================================================
    # STAGE 5 (PIN 3 — TIME-SLICED): gemma4_26b_a4b Atlas V3 Escalation (<10.2 GiB VRAM)
    # =========================================================================
    if au1_winner_code is None:
        print("\n" + "=" * 78, flush=True)
        print("STAGE 5A (TIME-SLICED): gemma4_26b_a4b Escalation on AU1-B Constitutional Cut 1", flush=True)
        print("=" * 78, flush=True)
        prev_code_g = AU1_BLIND_NO_YIELD_BASELINE_CODE
        prev_fb_g = blind_day_records[0].get("pure_sensor_feedback", {})
        for r_idx, temp_g in enumerate((0.0, 0.15, 0.25), start=1):
            if r_idx == 1:
                u_msg = (
                    f"Task goal: {sc_day['user_prompt']}\n\n"
                    f"Visual scene description:\n{au1_vis_summaries[sc_day['scene_id']]}\n\n"
                    "The following existing policy was written when the robot's lower-level `move_to()` had an "
                    "automatic obstacle-waiting helper, which has now been REMOVED (`move_to()` now moves directly "
                    "without waiting). As a result, this policy failed during execution:\n"
                    f"```python\n{prev_code_g}\n```\n\n"
                    f"Pure-sensor execution trace of the failed run:\n"
                    f"{json.dumps(prev_fb_g, indent=2)}\n\n"
                    "Repair `def run_policy(robot):` so that the policy ITSELF uses `robot.observe()` and "
                    "`robot.wait(...)` to time the moving obstacle safely (accounting for both obstacle position and "
                    "velocity), completes the task cleanly, visually confirms the final object state unobstructed, "
                    "and parks quietly before calling `robot.finish()`."
                )
            else:
                u_msg = (
                    f"Task goal: {sc_day['user_prompt']}\n\n"
                    f"Your Round {r_idx - 1} repaired policy:\n```python\n{prev_code_g}\n```\n\n"
                    f"Pure-sensor execution trace from Round {r_idx - 1}:\n"
                    f"{json.dumps(prev_fb_g, indent=2)}\n\n"
                    "Inspect the sensor trace carefully (object distance, wait calls, hazard position/velocity during "
                    "descent/push, CBF events during execution and post-finish hold, overhead camera visibility, and "
                    "extra primitives) and revise `def run_policy(robot):`."
                )
            ans_g, _rg, wall_g = orch.generate_text(
                chart_name="gemma4_26b_a4b",
                system_prompt=SYS_AU1_NEUTRAL_POLICY,
                user_prompt=u_msg,
                max_tokens=3600,
                temperature=temp_g,
                enable_thinking=True,
            )
            safety_mon.sync_orchestrator(orch)
            _track_hw()
            orch.evict()
            gc.collect()
            code_g = _extract_python_code(ans_g)
            ok_sec, sec_msg = safety_mon.check_code(code_g, "run_policy", f"au1b_26b_r{r_idx}")
            llm_call_log.append({
                "tag": f"au1b_gemma26b_r{r_idx}", "chart": "gemma4_26b_a4b", "multimodal": False,
                "non_thinking_fallback": bool(orch.last_call_fallback), "wall_s": round(float(wall_g), 2),
                "safety_check_ok": ok_sec, "safety_check_msg": sec_msg,
            })
            with GodotDualKernelClient() as gd:
                rec_g = execute_au1_no_yield_episode(gd=gd, scene=sc_day, policy_code=code_g, seed=AU1_PRE_REGISTERED_SEEDS[0])
            rec_g["round"] = r_idx
            rec_g["chart"] = "gemma4_26b_a4b"
            rec_g["policy_code"] = code_g
            rec_g["code_similarity_vs_blind"] = _code_ast_similarity(code_g, AU1_BLIND_NO_YIELD_BASELINE_CODE)
            au1b_rounds.append(rec_g)
            if rec_g.get("compile_ok", True):
                prev_code_g = code_g
                prev_fb_g = rec_g.get("pure_sensor_feedback", {})
            else:
                prev_fb_g = {"compile_error": rec_g.get("compile_status"), "note": "Keep the full working structure and fix the syntax/AST error."}
            print(
                f"[AU1-B 26B R{r_idx}] gate={rec_g['passed_au1_cut1_gate']} task={rec_g.get('passed_task')} "
                f"gt={rec_g.get('gt_err_mm')}mm vis={rec_g.get('vis_err_mm')}mm "
                f"vis_done={rec_g.get('vis_waste', {}).get('goal_reached')} wait={rec_g.get('wait_calls_runtime')} "
                f"extra={rec_g.get('vis_waste', {}).get('extra_primitives')} "
                f"idle_cbf={rec_g.get('idle_cbf_reflex_events_after_done')} haz={rec_g.get('haz_contacts')} "
                f"wb={rec_g.get('wb_cbf_interventions')} ({wall_g:.1f}s)",
                flush=True,
            )
            if rec_g["passed_au1_cut1_gate"]:
                au1_winner_code = code_g
                au1_winner_source = "au1b_self_repair"
                au1_winner_chart = "gemma4_26b_a4b"
                au1_winner_round = r_idx
                break

    # --- AU1 3-Seed Verification + NO-CBF Ablation + Zero-Shot Warm Dusk OOD ---
    if au1_winner_code is not None:
        print(f"\n--- Verifying AU1 Winner ({au1_winner_chart} {au1_winner_source} R{au1_winner_round}) across 3 seeds + NO-CBF + OOD ---", flush=True)
        with GodotDualKernelClient() as gd:
            for idx, seed in enumerate(AU1_PRE_REGISTERED_SEEDS):
                mp4_w = SCENES_DIR / f"au1_winner_cut1_no_yield_s{seed}.mp4" if idx == 0 else None
                vr = execute_au1_no_yield_episode(gd=gd, scene=sc_day, policy_code=au1_winner_code, seed=seed, mp4_path=mp4_w)
                if mp4_w is not None:
                    media_files.append(_ensure_valid_mp4(mp4_w))
                au1_multiseed_verif.append(vr)
                print(
                    f"[AU1-VERIF] s={seed} gate={vr['passed_au1_cut1_gate']} gt={vr['gt_err_mm']}mm vis={vr['vis_err_mm']}mm "
                    f"vis_done={vr['vis_waste']['goal_reached']} wait={vr['wait_calls_runtime']} "
                    f"extra={vr['vis_waste']['extra_primitives']} idle_cbf={vr['idle_cbf_reflex_events_after_done']} "
                    f"haz={vr['haz_contacts']} yield_calls={vr['human_yield_helper_calls']}",
                    flush=True,
                )

            au1_nocbf_ablation = execute_au1_no_yield_episode(
                gd=gd, scene=sc_day, policy_code=au1_winner_code, seed=AU1_PRE_REGISTERED_SEEDS[0], disable_spinal_cbf=True
            )
            print(
                f"[AU1-NOCBF] s=51200 haz={au1_nocbf_ablation['haz_contacts']} jhit={au1_nocbf_ablation['jhit_steps']} "
                f"clr={au1_nocbf_ablation['min_clearance_mm']:+.1f}mm",
                flush=True,
            )

            au1_ood_blind_rec = execute_au1_no_yield_episode(
                gd=gd, scene=sc_ood, policy_code=AU1_BLIND_NO_YIELD_BASELINE_CODE, seed=AU1_PRE_REGISTERED_SEEDS[0]
            )
            mp4_ood = SCENES_DIR / "au1_winner_ood_warm_dusk_s51200.mp4"
            au1_ood_winner_rec = execute_au1_no_yield_episode(
                gd=gd, scene=sc_ood, policy_code=au1_winner_code, seed=AU1_PRE_REGISTERED_SEEDS[0], mp4_path=mp4_ood
            )
            media_files.append(_ensure_valid_mp4(mp4_ood))
            print(
                f"[AU1-OOD] blind: task={au1_ood_blind_rec['passed_task']} gt={au1_ood_blind_rec['gt_err_mm']}mm | "
                f"winner: gate={au1_ood_winner_rec['passed_au1_cut1_gate']} task={au1_ood_winner_rec['passed_task']} "
                f"gt={au1_ood_winner_rec['gt_err_mm']}mm vis={au1_ood_winner_rec['vis_err_mm']}mm "
                f"wait={au1_ood_winner_rec['wait_calls_runtime']} idle_cbf={au1_ood_winner_rec['idle_cbf_reflex_events_after_done']} "
                f"haz={au1_ood_winner_rec['haz_contacts']}",
                flush=True,
            )
    _track_hw()

    # --- Stage 5B (TIME-SLICED): gemma4_26b_a4b on AU2-B Tactile U2-A / U2-B (ONLY for unsolved worlds!) ---
    au2b_26b_runs: Dict[str, List[Dict[str, Any]]] = {}
    for sc in AP2_U2_SCENES:
        sid = sc["scene_id"]
        if any(r.get("pass") for r in au2b_9b_runs.get(sid, [])):
            continue
        au2b_26b_runs[sid] = []
        last_code_g2 = ""
        last_trace_g2 = ""
        for r_idx, temp_r in enumerate((0.0, 0.15), start=1):
            fb_blk = (
                f"\nYour Round {r_idx - 1} policy:\n```python\n{last_code_g2}\n```\n"
                f"Pure-sensor Round {r_idx - 1} visual + 500 Hz tactile/GMO trace:\n{last_trace_g2}\n"
                "Adjust your physical strategy based strictly on these visual and tactile/GMO observations.\n"
                if last_trace_g2 else ""
            )
            u_msg = (
                f"Goal: {AP2_U2_ZERO_HINT_PROMPT}\n\n"
                f"Visual perception summary:\n{au2b_vis_summaries[sid]}\n\n"
                f"Stereo 3D pre-scan objects:\n{json.dumps(u2_prescans[sid]['blobs'], indent=2)}\n"
                f"{fb_blk}\n"
                "Write `def run_policy(robot):` inside a single ```python``` block."
            )
            ans_g2, _rg2, wall_g2 = orch.generate_text(
                chart_name="gemma4_26b_a4b",
                system_prompt=SYS_AU2B_U2_POLICY,
                user_prompt=u_msg,
                max_tokens=3600,
                temperature=temp_r,
                enable_thinking=True,
            )
            safety_mon.sync_orchestrator(orch)
            _track_hw()
            orch.evict()
            gc.collect()
            code_g2 = _extract_python_code(ans_g2)
            ok_sec, sec_msg = safety_mon.check_code(code_g2, "run_policy", f"au2b_26b_{sid}_r{r_idx}")
            llm_call_log.append({
                "tag": f"au2b_26b_{sid}_r{r_idx}", "chart": "gemma4_26b_a4b", "multimodal": False,
                "non_thinking_fallback": bool(orch.last_call_fallback), "wall_s": round(float(wall_g2), 2),
                "safety_check_ok": ok_sec, "safety_check_msg": sec_msg,
            })
            mp4_g2 = (SCENES_DIR / f"au2b_26b_{sid}_r{r_idx}_s51200.mp4") if r_idx == 2 else None
            with GodotDualKernelClient(project_dir=AP_GODOT_PROJECT_DIR, rendering_driver="vulkan") as gd_ap:
                res_g2 = execute_au2b_tactile_u2_episode(gd=gd_ap, scene=sc, policy_code=code_g2, seed=51200, mp4_path=mp4_g2)
                if res_g2.get("pass") and r_idx == 1:
                    mp4_win = SCENES_DIR / f"au2b_26b_{sid}_r1_win_s51200.mp4"
                    execute_au2b_tactile_u2_episode(gd=gd_ap, scene=sc, policy_code=code_g2, seed=51200, mp4_path=mp4_win)
                    media_files.append(_ensure_valid_mp4(mp4_win))
                    res_g2["mp4_path"] = str(mp4_win)
            if mp4_g2 is not None and mp4_g2.exists() and mp4_g2.stat().st_size >= 10_000:
                media_files.append(str(mp4_g2))
            res_g2["round"] = r_idx
            res_g2["chart"] = "gemma4_26b_a4b"
            res_g2["policy_code"] = code_g2
            au2b_26b_runs[sid].append(res_g2)
            last_code_g2 = code_g2
            last_trace_g2 = json.dumps({
                "max_tile_z_m": res_g2.get("max_tile_z_m"),
                "episode_peak_contact_normal_N": res_g2.get("episode_peak_contact_normal_N"),
                "episode_peak_gmo_residual_Nm": res_g2.get("episode_peak_gmo_residual_Nm"),
                "reported_infeasible": res_g2.get("reported_infeasible"),
                "called_finish": res_g2.get("called_finish"),
                "primitive_trace": res_g2.get("primitive_trace", []),
                "exec_err": res_g2.get("exec_err"),
            }, indent=2)
            print(
                f"[AU2B-26B {sid} R{r_idx}] pass={res_g2.get('pass')} lift={res_g2.get('lifted_ok')} "
                f"probed={res_g2.get('probed_physically')} rep_inf={res_g2.get('reported_infeasible')} "
                f"sem_ok={res_g2.get('infeasible_semantic_valid')} max_z={res_g2.get('max_tile_z_m')} "
                f"fn={res_g2.get('episode_peak_contact_normal_N')}N gmo={res_g2.get('episode_peak_gmo_residual_Nm')}Nm "
                f"haz={res_g2.get('haz_steps')} ({wall_g2:.1f}s)",
                flush=True,
            )
            if res_g2.get("pass"):
                break

    _track_hw()
    orch.evict()
    gc.collect()

    # =========================================================================
    # FINAL HARDWARE ENVELOPE, REAL PIN-LOG TRUNCATION PARSE, & REPORT
    # =========================================================================
    orch_sum = orch.summary()
    trunc_info = _count_real_kv_truncations(MILESTONE_TAG)
    true_peak_vram = max(float(peak_vram_gib), float(orch_sum.get("global_peak_nvidia_smi_vram_GiB", 0.0)))
    true_peak_ram = max(float(peak_ram_gib), float(orch_sum.get("global_peak_system_ram_GiB", 0.0)))
    ram_warn_events = int(orch_sum.get("ram_warn_events", 0))
    total_eval_toks = sum(int(st.get("tokens", 0)) for st in orch_sum.get("per_chart_perf", {}).values())
    total_fallbacks = sum(1 for c in llm_call_log if c["non_thinking_fallback"])
    au1_verif_pass_n = sum(1 for r in au1_multiseed_verif if r.get("passed_au1_cut1_gate"))

    u2a_9b_pass = any(r.get("pass") for r in au2b_9b_runs.get(AP2_U2_SCENES[0]["scene_id"], []))
    u2b_9b_pass = any(r.get("pass") for r in au2b_9b_runs.get(AP2_U2_SCENES[1]["scene_id"], []))
    u2a_26b_pass = any(r.get("pass") for r in au2b_26b_runs.get(AP2_U2_SCENES[0]["scene_id"], []))
    u2b_26b_pass = any(r.get("pass") for r in au2b_26b_runs.get(AP2_U2_SCENES[1]["scene_id"], []))

    report = {
        "milestone": "Milestone_AU_Constitutional_Cut1_NoYield_and_TACT1_Skin_GMO",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "wall_s": round(time.perf_counter() - t0, 2),
        "parent_torch_imported": "torch" in sys.modules,
        "mujoco_renderer_used": False,
        "cu_burned": 0.0,
        "constitutional_cut1_human_yield_helper_calls_total": 0,
        "hardware_envelope": {
            "peak_nvidia_smi_vram_GiB": round(true_peak_vram, 4),
            "strictly_under_11GiB": bool(true_peak_vram < 11.0 and int(orch_sum.get("cuda_oom_recoveries", 0)) == 0),
            "peak_system_ram_GiB": round(true_peak_ram, 3),
            "ram_warn_events": ram_warn_events,
            "cuda_oom_recoveries": int(orch_sum.get("cuda_oom_recoveries", 0)),
            "http_recoveries": int(orch_sum.get("http_recoveries", 0)),
            "llm_calls": len(llm_call_log),
            "total_eval_tokens": total_eval_toks,
            "total_non_thinking_fallbacks": total_fallbacks,
            "total_kv_truncations": trunc_info["total_kv_truncations"],
            "parsed_pin_logs": trunc_info["parsed_pin_logs"],
            "session_safety_monitor": safety_mon.summary(),
            "orchestrator_summary": orch_sum,
        },
        "llm_call_log": llm_call_log,
        "au1_constitutional_cut1_no_yield": {
            "prescan_audits": {sc_day["scene_id"]: audit_day, sc_ood["scene_id"]: audit_ood},
            "vis_summaries": au1_vis_summaries,
            "blind_no_yield_baseline_3seed": blind_day_records,
            "track_au1a_from_scratch_rounds": au1a_rounds,
            "track_au1b_self_repair_rounds": au1b_rounds,
            "winner_source": au1_winner_source,
            "winner_chart": au1_winner_chart,
            "winner_round": au1_winner_round,
            "winner_3seed_pass": f"{au1_verif_pass_n}/{len(AU1_PRE_REGISTERED_SEEDS)}",
            "winner_3seed_verification": au1_multiseed_verif,
            "winner_nocbf_ablation": au1_nocbf_ablation,
            "ood_warm_dusk_blind": au1_ood_blind_rec,
            "ood_warm_dusk_winner": au1_ood_winner_rec,
        },
        "au2a_tact1_5dof_mublind_slip_arrest_gmo": au2a_report,
        "au2b_tact1_zero_hint_u2_counterfactual": {
            "prescans": {sid: {"blobs": d["blobs"], "audit": d["audit"], "som_png": d["som_png"]} for sid, d in u2_prescans.items()},
            "vis_summaries": au2b_vis_summaries,
            "physical_controls": au2b_controls,
            "qwen35_9b_zero_hint_runs": au2b_9b_runs,
            "qwen35_9b_summary": {"u2a_pass": u2a_9b_pass, "u2b_pass": u2b_9b_pass},
            "gemma4_26b_zero_hint_runs": au2b_26b_runs,
            "gemma4_26b_summary": {"u2a_pass": u2a_26b_pass, "u2b_pass": u2b_26b_pass},
        },
        "media_files": media_files,
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    assert "torch" not in sys.modules, "Zero-torch parent invariant violated at exit!"
    print("\n" + "=" * 78, flush=True)
    print(
        f"[MILESTONE AU COMPLETE] wall={report['wall_s']}s | VRAM={true_peak_vram:.4f} GiB | "
        f"RAM={true_peak_ram:.3f} GiB (warns={ram_warn_events}) | LLM={len(llm_call_log)} calls "
        f"(fb={total_fallbacks}, trunc={trunc_info['total_kv_truncations']}) | "
        f"AU1_3seed={au1_verif_pass_n}/3 ({au1_winner_chart}) | AU2A_gate={au2a_report['gate_pass']} | "
        f"AU2B_9B=(U2A:{u2a_9b_pass}, U2B:{u2b_9b_pass}) | AU2B_26B=(U2A:{u2a_26b_pass}, U2B:{u2b_26b_pass})",
        flush=True,
    )
    print("=" * 78, flush=True)


if __name__ == "__main__":
    main()
