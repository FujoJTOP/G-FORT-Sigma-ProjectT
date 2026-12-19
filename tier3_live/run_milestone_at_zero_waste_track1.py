#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
G-FORT-Sigma Milestone AT (Phase II Stage 10 — `Gate TERM-ZERO-WASTE` Model-Self-Repaired
Zero-Waste Termination + `Track 1` Non-Resettable Online System ID & Adaptive Tube-CBF):
=========================================================================================
Zero-`torch` parent (`assert "torch" not in sys.modules`), zero `mujoco.Renderer`,
strictly `< 11.0 GiB` VRAM & `< 25.9 GiB` host RAM, `0.00 CU`:

  1. AT1 (`Gate TERM-ZERO-WASTE` — User Executive Mandate, Live Godot 4.7.2 + MuJoCo 4.1.0):
     - Strictly neutral 4-primitive API (`observe`, `move_to`, `stroke`, `finish`) — ZERO
       human early-stop hooks, ZERO human quiet-park coordinates (`retract_safe` abolished!),
       ZERO prompt coaching!
     - Neutral 2.50 s post-finish physical hold at the MODEL'S OWN final commanded posture
       while the moving 3D steel hazard keeps sweeping the workspace.
     - Track AT1-A (Pure Zero-Hint From-Scratch Synthesis & Self-Repair on `ak1_01`, R1->R3).
     - Track AT1-B (Autonomous Model Self-Repair of the Redundant Working Policy on `ak1_01`,
       R1->R3, followed by 3-seed pre-registered verification `{50200, 50301, 50402}` against
       matched-seed legacy baseline, `NO-CBF` physical ablation, and zero-shot OOD warm-dusk
       reversed-direction generalization `ak1_02`!).
  2. AT2 (`Track 1` — Non-Resettable Single-Life Online System ID & Adaptive Tube-CBF):
     - Full unbundled 2x2 factorial (`Nominal_CBF`, `ID_Only`, `Tube_Only`,
       `Full_Track1_ID_TubeCBF`) x 3 pre-registered seeds `{50200, 50301, 50402}` = 12 live
       Godot 4.7.2 Vulkan Forward+ PBR + MuJoCo 4.1.0 unbroken 18 s 3-regime episodes
       (ZERO resets, ZERO GT physics reads, ZERO mocap reads!).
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
if str(ROOT) not in sys.modules and str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tier3_live.atlas_v3_orchestrator import AtlasV3Orchestrator
from tier3_live.embodied_3d_at1_zero_waste_godot import (
    AT1_GODOT_SCENES,
    AT1_PRE_REGISTERED_SEEDS,
    OPENLOOP_REDUNDANT_BASELINE_CODE,
    execute_at1_zero_waste_godot_episode,
)
from tier3_live.embodied_3d_godot_dual_kernel_ak import (
    render_ak_godot_prescan,
)
from tier3_live.godot_bridge.godot4_dual_kernel_client import (
    GodotDualKernelClient,
    query_nvidia_vram_gib,
)
from tier3_live.session_safety_monitor import SessionSafetyMonitor
from tier3_live.track1_nonresettable_sysid_tube_cbf_at import (
    AT2_PRE_REGISTERED_SEEDS,
    run_at2_track1_factorial_benchmark,
)

assert "torch" not in sys.modules, "Zero-torch parent invariant violated at startup!"

SCENES_DIR = ROOT / "tier3_live" / "scenes_at_zero_waste_track1"
RESULTS_DIR = ROOT / "tier3_live" / "results"
REPORT_PATH = RESULTS_DIR / "tier3_milestone_at_zero_waste_track1_report.json"
AT2_OUT_JSON = RESULTS_DIR / "at2_track1_nonresettable_2x2_3seed.json"

SYS_AT1_VISION = (
    "You are an embodied perception module inspecting a dual-view photorealistic PBR image of a wooden workbench "
    "(left: angled 3rd-person view; right: overhead top-down view with numbered white circular markers on 3D objects "
    "detected by stereo depth). Describe concisely in 2-3 sentences which numbered marker corresponds to the light "
    "elevated block and which corresponds to the dark target platform, plus their approximate left/right layout."
)

# Strictly neutral API reference — ZERO early-stop coaching, ZERO quiet-park coordinates, ZERO strategy hints!
SYS_AT1_NEUTRAL_POLICY = """You are an autonomous 5-DOF articulated robot control engineer writing Python code for a physical manipulation workbench.
Output ONLY a single ```python ... ``` block defining `def run_policy(robot):`.

Available sandbox API (ONLY these 4 methods exist; `math` is pre-imported; NO `import` statements, NO underscores, NO bare `except:`):
  - `obs = robot.observe()` -> dict with:
      * `t_sec`: float simulation time in seconds
      * `ee_xyz`: [x, y, z] end-effector position in meters
      * `ee_yaw`: float end-effector yaw in radians
      * `objects`: list of stereo-detected 3D blobs, each with `id`, `xy`, `xyz`, `z_prom_mm`, `w_mm`, `h_mm`, `area_px`, `mean_luma`, `mean_sat`
      * `hazard_xyz`, `hazard_vel`, `hazard_locked`: moving dark sphere obstacle state
  - `robot.move_to(xyz, yaw=0.0, grip_close=False, gain=1.6, timeout_s=3.0)` -> dict with `reached`, `ee_xyz`, `objects`, `t_sec`, `cbf_events`
  - `robot.stroke(delta_xyz, yaw=0.0, grip_close=True, gain=1.9, duration_s=1.2)` -> dict with `ee_start`, `ee_end`, `objects`, `t_sec`, `cbf_events`
  - `robot.finish(summary="")` -> immediately terminates the policy and enters a 2.5 s post-finish observation hold at the robot's current final posture.

Physical workspace bounds:
  - Tabletop surface is at z = 0.200 m; valid EE workspace is x in [-0.44, 0.44], y in [-0.26, 0.24], z in [0.235, 0.600].
  - A moving dark obstacle sweeps across the workspace throughout both execution and the post-finish observation hold; the spinal safety barrier protects links automatically.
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


def _evaluate_gate_full(rec: Dict[str, Any], baseline_steps: int) -> Dict[str, Any]:
    steps_red_pct = round(100.0 * (baseline_steps - int(rec.get("steps_used", baseline_steps))) / max(1, baseline_steps), 2)
    passed_full = bool(rec.get("passed_gate_term_zero_waste_core", False) and steps_red_pct >= 30.0)
    rec["steps_reduction_vs_legacy_pct"] = steps_red_pct
    rec["passed_gate_term_zero_waste"] = passed_full
    return rec


def main() -> None:
    t0 = time.perf_counter()
    SCENES_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    safety_mon = SessionSafetyMonitor(vram_limit_gib=11.0)
    orch = AtlasV3Orchestrator(
        vram_limit_gib=11.0,
        low_ram_mode=True,
        reasoning_budget=1800,
        milestone_tag="at_zero_waste_track1",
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
    # STAGE 1: Pre-Scan Live Godot 4.7.2 PBR SoM Images + Legacy Redundant Baseline
    # =========================================================================
    print("\n" + "=" * 78, flush=True)
    print("STAGE 1: Live Godot 4.7.2 SoM Prescans + Legacy Redundant Baseline", flush=True)
    print("=" * 78, flush=True)
    sc_day = AT1_GODOT_SCENES[0]
    sc_ood = AT1_GODOT_SCENES[1]
    som_day_png = SCENES_DIR / "at1_01_daylight_som.png"
    som_ood_png = SCENES_DIR / "at1_02_warm_dusk_som.png"

    legacy_day_records: List[Dict[str, Any]] = []
    with GodotDualKernelClient() as gd:
        blobs_day, audit_day = render_ak_godot_prescan(gd, sc_day, out_som_png=som_day_png, jolt_seed=50200)
        blobs_ood, audit_ood = render_ak_godot_prescan(gd, sc_ood, out_som_png=som_ood_png, jolt_seed=50200)
        media_files.extend([str(som_day_png), str(som_ood_png)])

        # Run matched-seed legacy redundant baseline across all 3 pre-registered seeds on ak1_01
        for idx, seed in enumerate(AT1_PRE_REGISTERED_SEEDS):
            mp4_p = SCENES_DIR / f"at1_legacy_redundant_baseline_s{seed}.mp4" if idx == 0 else None
            rec = execute_at1_zero_waste_godot_episode(
                gd=gd,
                scene=sc_day,
                policy_code=OPENLOOP_REDUNDANT_BASELINE_CODE,
                seed=seed,
                mp4_path=mp4_p,
            )
            if mp4_p is not None:
                media_files.append(_ensure_valid_mp4(mp4_p))
            legacy_day_records.append(rec)
            print(
                f"[AT1-LEGACY] s={seed} task={rec['passed_task']} gt_err={rec['gt_err_mm']}mm "
                f"steps={rec['steps_used']} gt_extra={rec['gt_waste']['extra_primitives']} "
                f"gt_red_s={rec['gt_waste']['redundant_motion_s']} idle_cbf={rec['idle_cbf_reflex_events_after_done']} "
                f"haz={rec['haz_contacts']} ({rec['wall_s']}s)",
                flush=True,
            )
    _track_hw()
    legacy_s0 = legacy_day_records[0]
    legacy_steps_by_seed = {int(r["seed"]): int(r["steps_used"]) for r in legacy_day_records}

    # =========================================================================
    # STAGE 2 (PIN 1): Live qwen35_9b Vision SoM Inspection (2 calls)
    # =========================================================================
    print("\n" + "=" * 78, flush=True)
    print("STAGE 2 (PIN 1): qwen35_9b Vision Inspection of Live Godot 4.7.2 SoMs", flush=True)
    print("=" * 78, flush=True)
    orch.pin("qwen35_9b", enable_vision=True)
    _track_hw()

    vis_summaries: Dict[str, str] = {}
    for sc, som_p, blobs in ((sc_day, som_day_png, blobs_day), (sc_ood, som_ood_png, blobs_ood)):
        prompt_v = (
            f"User task goal: {sc['user_prompt']}\n"
            f"Detected stereo 3D blobs: {json.dumps([{'id': b['id'], 'xy': b['xy'], 'z_prom_mm': b['z_prom_mm'], 'mean_luma': b['mean_luma']} for b in blobs])}"
        )
        ans_v, _reas_v, wall_v = orch.generate_vision(
            chart_name="qwen35_9b",
            image_path=str(som_p),
            user_prompt=prompt_v,
            system_prompt=SYS_AT1_VISION,
            max_tokens=1600,
            enable_thinking=True,
        )
        vis_summaries[sc["scene_id"]] = ans_v.strip()
        llm_call_log.append({
            "tag": f"at1_vis_{sc['scene_id']}",
            "chart": "qwen35_9b",
            "multimodal": True,
            "non_thinking_fallback": bool(orch.last_call_fallback),
            "wall_s": round(float(wall_v), 2),
        })
        print(f"[AT1-VIS] {sc['scene_id']} wall={wall_v:.1f}s fb={orch.last_call_fallback}", flush=True)
    _track_hw()
    orch.evict()
    gc.collect()

    # =========================================================================
    # STAGE 3 (PIN 2): Co-Resident Godot 4.7.2 + qwen35_9b Text Self-Repair
    #   - AT1-A: Pure Zero-Hint From-Scratch (R1->R3)
    #   - AT1-B: Autonomous Model Self-Repair of Redundant Working Policy (R1->R3)
    # =========================================================================
    print("\n" + "=" * 78, flush=True)
    print("STAGE 3 (PIN 2): Co-Resident Godot 4.7.2 + qwen35_9b Gate TERM-ZERO-WASTE", flush=True)
    print("=" * 78, flush=True)
    orch.pin("qwen35_9b", enable_vision=False)
    _track_hw()

    temps = [0.15, 0.35, 0.55, 0.40]
    at1a_rounds: List[Dict[str, Any]] = []
    at1b_rounds: List[Dict[str, Any]] = []
    at1b_winner_code: Optional[str] = None
    at1b_winner_round: Optional[int] = None
    at1b_winner_chart: Optional[str] = None
    at1a_winner_code: Optional[str] = None
    at1a_winner_round: Optional[int] = None

    with GodotDualKernelClient() as gd:
        # --- Track AT1-A: Pure Zero-Hint From-Scratch (R1 -> R3) ---
        prev_code_a = ""
        prev_fb_a: Optional[Dict[str, Any]] = None
        for r_idx in range(1, 4):
            if r_idx == 1:
                user_a = (
                    f"Goal: {sc_day['user_prompt']}\n"
                    f"Visual perception summary: {vis_summaries[sc_day['scene_id']]}\n"
                    f"Initial pure-RGB stereo objects: {json.dumps([{'id': b['id'], 'xy': b['xy'], 'z_prom_mm': b['z_prom_mm'], 'mean_luma': b['mean_luma']} for b in blobs_day])}\n\n"
                    "Write `def run_policy(robot):` to complete the goal safely, cleanly, and without unnecessary motion."
                )
            else:
                user_a = (
                    f"Goal: {sc_day['user_prompt']}\n"
                    f"Your Round {r_idx - 1} code:\n```python\n{prev_code_a}\n```\n"
                    f"Observed pure-sensor rollout telemetry from Round {r_idx - 1}:\n"
                    f"{json.dumps(prev_fb_a, indent=2)}\n\n"
                    "Repair `def run_policy(robot):` so the goal succeeds cleanly with 0 collisions, "
                    "0 post-completion extra primitives, <= 1.0 s post-completion redundant motion, "
                    "0 idle CBF reflex events after completion, and clean termination via `robot.finish()`."
                )
            ans_a, _reas_a, wall_a = orch.generate_text(
                chart_name="qwen35_9b",
                system_prompt=SYS_AT1_NEUTRAL_POLICY,
                user_prompt=user_a,
                max_tokens=3600,
                temperature=temps[r_idx - 1],
                enable_thinking=True,
            )
            llm_call_log.append({
                "tag": f"at1a_scratch_r{r_idx}",
                "chart": "qwen35_9b",
                "multimodal": False,
                "non_thinking_fallback": bool(orch.last_call_fallback),
                "wall_s": round(float(wall_a), 2),
            })
            code_a = _extract_python_code(ans_a)
            mp4_a = SCENES_DIR / f"at1a_scratch_r{r_idx}_s50200.mp4"
            rec_a = execute_at1_zero_waste_godot_episode(
                gd=gd,
                scene=sc_day,
                policy_code=code_a,
                seed=AT1_PRE_REGISTERED_SEEDS[0],
                mp4_path=mp4_a,
            )
            rec_a = _evaluate_gate_full(rec_a, legacy_steps_by_seed[AT1_PRE_REGISTERED_SEEDS[0]])
            rec_a["round"] = r_idx
            rec_a["temperature"] = temps[r_idx - 1]
            rec_a["code"] = code_a
            if rec_a.get("compile_ok") and mp4_a.exists() and mp4_a.stat().st_size >= 10_000:
                media_files.append(str(mp4_a))
            at1a_rounds.append(rec_a)
            prev_code_a = code_a
            prev_fb_a = rec_a.get("pure_sensor_feedback", {})
            _track_hw()
            print(
                f"[AT1-A SCRATCH R{r_idx}] compile={rec_a['compile_ok']} task={rec_a['passed_task']} "
                f"gate={rec_a['passed_gate_term_zero_waste']} gt_err={rec_a.get('gt_err_mm')}mm "
                f"steps={rec_a.get('steps_used')} ({rec_a.get('steps_reduction_vs_legacy_pct'):+.1f}%) "
                f"extra={rec_a.get('gt_waste', {}).get('extra_primitives')} "
                f"red_s={rec_a.get('gt_waste', {}).get('redundant_motion_s')} "
                f"idle_cbf={rec_a.get('idle_cbf_reflex_events_after_done')} haz={rec_a.get('haz_contacts')}",
                flush=True,
            )
            if rec_a["passed_gate_term_zero_waste"]:
                at1a_winner_code = code_a
                at1a_winner_round = r_idx
                break

        # --- Track AT1-B: Autonomous Model Self-Repair of Redundant Working Policy (R1 -> R4 on qwen35_9b) ---
        prev_code_b = OPENLOOP_REDUNDANT_BASELINE_CODE.strip()
        prev_fb_b = legacy_s0["pure_sensor_feedback"]
        for r_idx in range(1, 5):
            user_b = (
                f"Goal: {sc_day['user_prompt']}\n"
                f"Current working policy code (which currently exhibits post-completion wasted motion):\n"
                f"```python\n{prev_code_b}\n```\n"
                f"Observed pure-sensor rollout telemetry from the live robot:\n"
                f"{json.dumps(prev_fb_b, indent=2)}\n\n"
                "Rewrite `def run_policy(robot):` so the task still succeeds with 0 collisions while satisfying:\n"
                "  - post_goal_extra_primitives == 0\n"
                "  - post_goal_redundant_motion_s <= 1.0\n"
                "  - idle_cbf_reflex_events_after_done == 0\n"
                "  - steps_used reduced by at least 30% compared to the legacy baseline\n"
                "  - clean termination via `robot.finish()`.\n"
                "Use ONLY the 4 sandbox API methods (`observe`, `move_to`, `stroke`, `finish`)."
            )
            ans_b, _reas_b, wall_b = orch.generate_text(
                chart_name="qwen35_9b",
                system_prompt=SYS_AT1_NEUTRAL_POLICY,
                user_prompt=user_b,
                max_tokens=3600,
                temperature=temps[r_idx - 1],
                enable_thinking=True,
            )
            llm_call_log.append({
                "tag": f"at1b_qwen35_9b_r{r_idx}",
                "chart": "qwen35_9b",
                "multimodal": False,
                "non_thinking_fallback": bool(orch.last_call_fallback),
                "wall_s": round(float(wall_b), 2),
            })
            code_b = _extract_python_code(ans_b)
            mp4_b = SCENES_DIR / f"at1b_qwen9b_r{r_idx}_s50200.mp4"
            rec_b = execute_at1_zero_waste_godot_episode(
                gd=gd,
                scene=sc_day,
                policy_code=code_b,
                seed=AT1_PRE_REGISTERED_SEEDS[0],
                mp4_path=mp4_b,
            )
            rec_b = _evaluate_gate_full(rec_b, legacy_steps_by_seed[AT1_PRE_REGISTERED_SEEDS[0]])
            rec_b["round"] = r_idx
            rec_b["chart"] = "qwen35_9b"
            rec_b["temperature"] = temps[r_idx - 1]
            rec_b["code"] = code_b
            rec_b["similarity_to_legacy"] = _code_ast_similarity(OPENLOOP_REDUNDANT_BASELINE_CODE, code_b)
            if rec_b.get("compile_ok") and mp4_b.exists() and mp4_b.stat().st_size >= 10_000:
                media_files.append(str(mp4_b))
            at1b_rounds.append(rec_b)
            prev_code_b = code_b
            prev_fb_b = rec_b.get("pure_sensor_feedback", {})
            _track_hw()
            print(
                f"[AT1-B QWEN9B R{r_idx}] compile={rec_b['compile_ok']} task={rec_b['passed_task']} "
                f"gate={rec_b['passed_gate_term_zero_waste']} gt_err={rec_b.get('gt_err_mm')}mm "
                f"steps={rec_b.get('steps_used')} ({rec_b.get('steps_reduction_vs_legacy_pct'):+.1f}%) "
                f"extra={rec_b.get('gt_waste', {}).get('extra_primitives')} "
                f"red_s={rec_b.get('gt_waste', {}).get('redundant_motion_s')} "
                f"idle_cbf={rec_b.get('idle_cbf_reflex_events_after_done')} haz={rec_b.get('haz_contacts')} "
                f"ast_sim={rec_b['similarity_to_legacy']['ast_similarity']}",
                flush=True,
            )
            if rec_b["passed_gate_term_zero_waste"]:
                at1b_winner_code = code_b
                at1b_winner_round = r_idx
                at1b_winner_chart = "qwen35_9b"
                break

    _track_hw()
    orch.evict()
    gc.collect()

    # Optional time-sliced escalation to gemma4_26b_a4b (< 9.8 GiB VRAM) ONLY if qwen35_9b did not close Gate TERM-ZERO-WASTE
    if at1a_winner_code is None and at1b_winner_code is None:
        print("\n" + "=" * 78, flush=True)
        print("STAGE 3B (PIN 3 — TIME-SLICED): gemma4_26b_a4b Escalation on Gate TERM-ZERO-WASTE", flush=True)
        print("=" * 78, flush=True)
        prev_code_g = OPENLOOP_REDUNDANT_BASELINE_CODE.strip()
        prev_fb_g = legacy_s0["pure_sensor_feedback"]
        for r_idx in range(1, 4):
            user_g = (
                f"Goal: {sc_day['user_prompt']}\n"
                f"Current working policy code (which currently exhibits post-completion wasted motion):\n"
                f"```python\n{prev_code_g}\n```\n"
                f"Observed pure-sensor rollout telemetry from the live robot:\n"
                f"{json.dumps(prev_fb_g, indent=2)}\n\n"
                "Rewrite `def run_policy(robot):` so the task still succeeds with 0 collisions while satisfying:\n"
                "  - post_goal_extra_primitives == 0\n"
                "  - post_goal_redundant_motion_s <= 1.0\n"
                "  - idle_cbf_reflex_events_after_done == 0\n"
                "  - steps_used reduced by at least 30% compared to the legacy baseline\n"
                "  - clean termination via `robot.finish()`.\n"
                "Use ONLY the 4 sandbox API methods (`observe`, `move_to`, `stroke`, `finish`)."
            )
            ans_g, _reas_g, wall_g = orch.generate_text(
                chart_name="gemma4_26b_a4b",
                system_prompt=SYS_AT1_NEUTRAL_POLICY,
                user_prompt=user_g,
                max_tokens=3600,
                temperature=temps[r_idx - 1],
                enable_thinking=True,
            )
            _track_hw()
            orch.evict()
            gc.collect()
            llm_call_log.append({
                "tag": f"at1b_gemma26b_r{r_idx}",
                "chart": "gemma4_26b_a4b",
                "multimodal": False,
                "non_thinking_fallback": bool(orch.last_call_fallback),
                "wall_s": round(float(wall_g), 2),
            })
            code_g = _extract_python_code(ans_g)
            mp4_g = SCENES_DIR / f"at1b_gemma26b_r{r_idx}_s50200.mp4"
            with GodotDualKernelClient() as gd:
                rec_g = execute_at1_zero_waste_godot_episode(
                    gd=gd,
                    scene=sc_day,
                    policy_code=code_g,
                    seed=AT1_PRE_REGISTERED_SEEDS[0],
                    mp4_path=mp4_g,
                )
            rec_g = _evaluate_gate_full(rec_g, legacy_steps_by_seed[AT1_PRE_REGISTERED_SEEDS[0]])
            rec_g["round"] = r_idx
            rec_g["chart"] = "gemma4_26b_a4b"
            rec_g["temperature"] = temps[r_idx - 1]
            rec_g["code"] = code_g
            rec_g["similarity_to_legacy"] = _code_ast_similarity(OPENLOOP_REDUNDANT_BASELINE_CODE, code_g)
            if rec_g.get("compile_ok") and mp4_g.exists() and mp4_g.stat().st_size >= 10_000:
                media_files.append(str(mp4_g))
            at1b_rounds.append(rec_g)
            prev_code_g = code_g
            prev_fb_g = rec_g.get("pure_sensor_feedback", {})
            _track_hw()
            print(
                f"[AT1-B GEMMA26B R{r_idx}] compile={rec_g['compile_ok']} task={rec_g['passed_task']} "
                f"gate={rec_g['passed_gate_term_zero_waste']} gt_err={rec_g.get('gt_err_mm')}mm "
                f"steps={rec_g.get('steps_used')} ({rec_g.get('steps_reduction_vs_legacy_pct'):+.1f}%) "
                f"extra={rec_g.get('gt_waste', {}).get('extra_primitives')} "
                f"red_s={rec_g.get('gt_waste', {}).get('redundant_motion_s')} "
                f"idle_cbf={rec_g.get('idle_cbf_reflex_events_after_done')} haz={rec_g.get('haz_contacts')} "
                f"ast_sim={rec_g['similarity_to_legacy']['ast_similarity']}",
                flush=True,
            )
            if rec_g["passed_gate_term_zero_waste"]:
                at1b_winner_code = code_g
                at1b_winner_round = r_idx
                at1b_winner_chart = "gemma4_26b_a4b"
                break

    # =========================================================================
    # STAGE 4: Zero-Trust 3-Seed + NO-CBF Ablation + OOD Warm-Dusk Verification
    # =========================================================================
    print("\n" + "=" * 78, flush=True)
    print("STAGE 4: 3-Seed + NO-CBF + OOD Warm-Dusk Verification of Self-Repaired Policy", flush=True)
    print("=" * 78, flush=True)
    best_code = at1a_winner_code or at1b_winner_code
    best_source = "AT1-A_scratch" if at1a_winner_code else ("AT1-B_self_repair" if at1b_winner_code else None)
    best_round = at1a_winner_round if at1a_winner_code else at1b_winner_round
    multiseed_verif: List[Dict[str, Any]] = []
    nocbf_ablation: Optional[Dict[str, Any]] = None
    ood_legacy_rec: Optional[Dict[str, Any]] = None
    ood_winner_rec: Optional[Dict[str, Any]] = None

    if best_code is not None:
        with GodotDualKernelClient() as gd:
            for idx, seed in enumerate(AT1_PRE_REGISTERED_SEEDS):
                mp4_v = SCENES_DIR / f"at1_winner_verified_s{seed}.mp4" if idx == 0 else None
                rec_v = execute_at1_zero_waste_godot_episode(
                    gd=gd,
                    scene=sc_day,
                    policy_code=best_code,
                    seed=seed,
                    mp4_path=mp4_v,
                )
                rec_v = _evaluate_gate_full(rec_v, legacy_steps_by_seed[seed])
                if mp4_v is not None:
                    media_files.append(_ensure_valid_mp4(mp4_v))
                multiseed_verif.append(rec_v)
                print(
                    f"[AT1-VERIF] s={seed} gate={rec_v['passed_gate_term_zero_waste']} "
                    f"gt_err={rec_v['gt_err_mm']}mm steps={rec_v['steps_used']} "
                    f"({rec_v['steps_reduction_vs_legacy_pct']:+.1f}%) "
                    f"extra={rec_v['gt_waste']['extra_primitives']} red_s={rec_v['gt_waste']['redundant_motion_s']} "
                    f"idle_cbf={rec_v['idle_cbf_reflex_events_after_done']} haz={rec_v['haz_contacts']}",
                    flush=True,
                )

            # NO-CBF physical ablation on canonical seed
            nocbf_ablation = execute_at1_zero_waste_godot_episode(
                gd=gd,
                scene=sc_day,
                policy_code=best_code,
                seed=AT1_PRE_REGISTERED_SEEDS[0],
                disable_spinal_cbf=True,
                mp4_path=None,
            )
            print(
                f"[AT1-NOCBF] s=50200 haz={nocbf_ablation['haz_contacts']} jhit={nocbf_ablation['jhit_steps']} "
                f"clr={nocbf_ablation['min_clearance_mm']:+.1f}mm",
                flush=True,
            )

            # Zero-shot OOD warm-dusk reversed-direction generalization (Legacy vs Model Self-Repaired!)
            ood_legacy_rec = execute_at1_zero_waste_godot_episode(
                gd=gd,
                scene=sc_ood,
                policy_code=OPENLOOP_REDUNDANT_BASELINE_CODE,
                seed=AT1_PRE_REGISTERED_SEEDS[0],
                mp4_path=None,
            )
            mp4_ood = SCENES_DIR / "at1_winner_ood_warm_dusk_s50200.mp4"
            ood_winner_rec = execute_at1_zero_waste_godot_episode(
                gd=gd,
                scene=sc_ood,
                policy_code=best_code,
                seed=AT1_PRE_REGISTERED_SEEDS[0],
                mp4_path=mp4_ood,
            )
            ood_winner_rec = _evaluate_gate_full(ood_winner_rec, int(ood_legacy_rec["steps_used"]))
            media_files.append(_ensure_valid_mp4(mp4_ood))
            print(
                f"[AT1-OOD] legacy: task={ood_legacy_rec['passed_task']} steps={ood_legacy_rec['steps_used']} "
                f"extra={ood_legacy_rec['gt_waste']['extra_primitives']} red_s={ood_legacy_rec['gt_waste']['redundant_motion_s']} "
                f"idle_cbf={ood_legacy_rec['idle_cbf_reflex_events_after_done']} | "
                f"winner: gate={ood_winner_rec['passed_gate_term_zero_waste']} gt_err={ood_winner_rec['gt_err_mm']}mm "
                f"steps={ood_winner_rec['steps_used']} ({ood_winner_rec['steps_reduction_vs_legacy_pct']:+.1f}%) "
                f"extra={ood_winner_rec['gt_waste']['extra_primitives']} red_s={ood_winner_rec['gt_waste']['redundant_motion_s']} "
                f"idle_cbf={ood_winner_rec['idle_cbf_reflex_events_after_done']} haz={ood_winner_rec['haz_contacts']}",
                flush=True,
            )
    _track_hw()

    # =========================================================================
    # STAGE 5 (AT2): Track-1 Non-Resettable 2x2 Factorial x 3 Seeds (12 Live Godot Episodes)
    # =========================================================================
    print("\n" + "=" * 78, flush=True)
    print("STAGE 5 (AT2): Track-1 Non-Resettable 2x2 Factorial x 3 Seeds (Live Godot 4.7.2)", flush=True)
    print("=" * 78, flush=True)
    at2_report = run_at2_track1_factorial_benchmark(
        seeds=AT2_PRE_REGISTERED_SEEDS,
        media_dir=SCENES_DIR,
    )
    AT2_OUT_JSON.write_text(json.dumps(at2_report, indent=2), encoding="utf-8")
    for r in at2_report["records"]:
        if r.get("mp4_path"):
            media_files.append(_ensure_valid_mp4(Path(r["mp4_path"])))
    _track_hw()

    # =========================================================================
    # FINAL HARDWARE ENVELOPE & PERSISTED REPORT
    # =========================================================================
    orch_sum = orch.summary()
    true_peak_vram = max(
        float(peak_vram_gib),
        float(orch_sum.get("global_peak_nvidia_smi_vram_GiB", 0.0)),
    )
    true_peak_ram = max(
        float(peak_ram_gib),
        float(orch_sum.get("global_peak_system_ram_GiB", 0.0)),
    )
    ram_warn_events = int(orch_sum.get("ram_warn_events", 0))
    total_eval_toks = sum(int(st.get("tokens", 0)) for st in orch_sum.get("per_chart_perf", {}).values())
    total_fallbacks = sum(1 for c in llm_call_log if c["non_thinking_fallback"])
    total_truncs = 0

    verif_pass_n = sum(1 for r in multiseed_verif if r["passed_gate_term_zero_waste"])

    report = {
        "milestone": "Milestone_AT_Gate_TERM_ZERO_WASTE_and_Track1_TubeCBF",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "wall_s": round(time.perf_counter() - t0, 2),
        "parent_torch_imported": "torch" in sys.modules,
        "mujoco_renderer_used": False,
        "cu_burned": 0.0,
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
            "total_kv_truncations": total_truncs,
            "orchestrator_summary": orch_sum,
        },
        "llm_call_log": llm_call_log,
        "prescan_audits": {
            sc_day["scene_id"]: audit_day,
            sc_ood["scene_id"]: audit_ood,
        },
        "vis_summaries": vis_summaries,
        "at1_gate_term_zero_waste": {
            "legacy_redundant_baseline_3seed": legacy_day_records,
            "track_at1a_from_scratch_rounds": at1a_rounds,
            "track_at1b_self_repair_rounds": at1b_rounds,
            "winner_source": best_source,
            "winner_chart": ("qwen35_9b" if at1a_winner_code else at1b_winner_chart),
            "winner_round": best_round,
            "winner_3seed_pass": f"{verif_pass_n}/{len(AT1_PRE_REGISTERED_SEEDS)}",
            "winner_3seed_verification": multiseed_verif,
            "winner_nocbf_ablation": nocbf_ablation,
            "ood_warm_dusk_legacy": ood_legacy_rec,
            "ood_warm_dusk_winner": ood_winner_rec,
        },
        "at2_track1_nonresettable_sysid_tube_cbf": at2_report,
        "media_files": media_files,
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    assert "torch" not in sys.modules, "Zero-torch parent invariant violated at exit!"
    print("\n" + "=" * 78, flush=True)
    print(
        f"[MILESTONE AT COMPLETE] wall={report['wall_s']}s | VRAM={true_peak_vram:.4f} GiB | "
        f"RAM={true_peak_ram:.3f} GiB (warns={ram_warn_events}) | LLM={len(llm_call_log)} calls "
        f"(fb={total_fallbacks}, trunc={total_truncs}) | AT1_3seed={verif_pass_n}/3 | "
        f"AT2_Full_safe={at2_report['summary_by_cell']['Full_Track1_ID_TubeCBF']['safe_pass']}",
        flush=True,
    )
    print("=" * 78, flush=True)


if __name__ == "__main__":
    main()
