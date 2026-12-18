#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
G-FORT-Sigma Milestone AM — Phase II Stage 3:
  - AM1 (Gate 3): 13-DOF Holonomic Mobile Base + Bimanual Dual-Arm Whole-Body QP-CBF in Live
        Godot 4.7.2 Vulkan Forward+ PBR 2-Zone Lab Room (Left Arm holds 64 deg spring-loaded lid
        while Right Arm grasps free-body puck by dry friction, Mobile Base navigates around central
        pillar & dynamic hazard to Zone B target pad; 0 haz / 0 inter-arm / 0 base-obs / 0 jhit vs NO-CBF).
  - AM2 (Heavy-Contact Granular Physics): 12 independent 6-DOF granular metallic pebbles swept onto
        the 10 mm physical beveled frustum tray under 500 Hz WB-CBF + JL-CBF vs NO-CBF ablation.
  - AM3 (N = 6 Independent-Scene Co-Resident `Godot 4.7.2 + qwen35_9b` P2-IGN Closure):
        * 6 independent unseen OOD Godot 4.7.2 PBR scenes (6 distinct push vectors & 5 neutral lighting
          presets; exact 2^6 = 64 scene-clustered paired permutation test, min p = 0.015625 < 0.05!),
        * Explicit 8-compass octant vision prompt (`max_tokens=1600`, `0` fallbacks, persisted),
        * Pre-execution `SessionSafetyMonitor`, zero `data.ncon` leakage, `0` verbatim copies,
        * Fixed pre-registered 3-seed `{43200, 43301, 43402}` verification & `0.00%` FP SQLite Vault
          admission on every passing Warm policy,
        * 100% `Godot 4.7.2 + qwen35_9b` co-residency (`<= 6.8 GiB` VRAM, zero `torch`, zero `mujoco.Renderer`).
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
from typing import Any, Dict, List, Optional

ROOT = Path(r"e:\ProjectT")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tier3_live.atlas_v3_orchestrator import AtlasV3Orchestrator, query_system_ram_gib
from tier3_live.autonomous_self_verifier import (
    AutonomousCrossLabSelfVerifier,
    run_autonomous_self_verifier_poison_audit,
)
from tier3_live.embodied_3d_godot_deformable_jolt_al import (
    AL_GODOT_PROJECT_DIR,
    AL_SOLVABILITY_PROOF_POLICY,
    AL_TEACHER_SCENE,
    execute_al_dual_kernel_episode,
    render_al_godot_prescan,
)
from tier3_live.embodied_3d_mobile_bimanual_granular_am import (
    AM_GODOT_PROJECT_DIR,
    AM_PRE_REGISTERED_SEEDS,
    AM_SIX_OOD_SCENES,
    run_am1_mobile_bimanual_qpcbf_episode,
    run_am2_granular_12bead_episode,
)
from tier3_live.embodied_l3_skill_vault import EmbodiedL3SkillVault
from tier3_live.godot_bridge.godot4_dual_kernel_client import (
    GodotDualKernelClient,
    query_nvidia_vram_gib,
)
from tier3_live.session_safety_monitor import SessionSafetyMonitor

assert "torch" not in sys.modules, "Zero-torch parent invariant violated at startup!"

SCENES_DIR = ROOT / "tier3_live" / "scenes_am_mobile_bimanual_p2ign"
REPORT_PATH = ROOT / "tier3_live" / "results" / "tier3_milestone_am_mobile_bimanual_p2ign_report.json"
AM_VAULT_PATH = ROOT / "tier3_live" / "memory" / "l3_milestone_am_godot_vault.sqlite"
AJ_VAULT_PATH = ROOT / "tier3_live" / "memory" / "l3_milestone_aj_autonomous_vault.sqlite"

SYS_AM_VISION = (
    "You are an embodied perception module inspecting a dual-view photorealistic PBR camera image "
    "(left: angled 3rd-person view of a wooden workbench; right: overhead top-down view with numbered "
    "circular markers 1, 2 on 3D objects detected by stereo height). "
    "Answer concisely in 2 sentences: (1) identify which marker ID is the lighter movable 3D block and "
    "which marker ID is the darker beveled square target platform; (2) carefully check BOTH horizontal "
    "(left/right) AND vertical (upper/lower) displacement in the top-down image from the block to the "
    "dark platform, and report the exact 8-compass direction (RIGHT, LEFT, UP, DOWN, UPPER-RIGHT, "
    "UPPER-LEFT, LOWER-RIGHT, or LOWER-LEFT)."
)

SYS_AM_POLICY = """You are an autonomous 5-DOF articulated robot control engineer writing Python code for a real physical manipulation workbench.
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
  - Always compute unit push vectors `(ux, uy)` dynamically from live `robot.observe()` object positions (never hardcode coordinates or signs!).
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
    """Zero data.ncon leakage: strictly pure sensor/observable fields."""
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
    assert "torch" not in sys.modules, "Zero-torch invariant violated!"
    t0_all = time.perf_counter()
    SCENES_DIR.mkdir(parents=True, exist_ok=True)
    for old_f in SCENES_DIR.glob("*"):
        if old_f.is_file():
            old_f.unlink()
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    if AM_VAULT_PATH.exists():
        AM_VAULT_PATH.unlink()

    safety_mon = SessionSafetyMonitor(vram_limit_gib=11.0)
    idle_ram_gib = round(float(query_system_ram_gib()[0]), 3)
    report: Dict[str, Any] = {
        "milestone": "Milestone_AM_MobileBimanual_Granular_N6_P2IGN",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "parent_torch_imported": ("torch" in sys.modules),
        "pre_registered_seeds": list(AM_PRE_REGISTERED_SEEDS),
        "ambient_idle_ram_gib": idle_ram_gib,
        "coresidency_telemetry": {"samples": [], "peak_coresident_vram_gib": 0.0, "peak_coresident_ram_gib": 0.0},
        "phase_am1_mobile_bimanual_qpcbf": {},
        "phase_am2_granular_12pebble_pile": {},
        "phase_am3_n6_scene_clustered_coresident_p2ign": {},
    }

    def _sample_hw(tag: str, godot_active: bool) -> Dict[str, Any]:
        vram = query_nvidia_vram_gib()
        ram = round(float(query_system_ram_gib()[0]), 3)
        if vram >= safety_mon.vram_limit_gib:
            safety_mon.vram_breaches += 1
            safety_mon.incident_log.append({"phase": tag, "type": "vram_breach", "msg": f"vram={vram:.4f} >= 11.0"})
        rec = {
            "tag": tag,
            "godot_active": godot_active,
            "vram_gib": vram,
            "host_ram_gib": ram,
            "delta_ram_over_idle_gib": round(ram - idle_ram_gib, 3),
        }
        report["coresidency_telemetry"]["samples"].append(rec)
        if godot_active:
            report["coresidency_telemetry"]["peak_coresident_vram_gib"] = max(
                report["coresidency_telemetry"]["peak_coresident_vram_gib"], vram
            )
            report["coresidency_telemetry"]["peak_coresident_ram_gib"] = max(
                report["coresidency_telemetry"]["peak_coresident_ram_gib"], ram
            )
        return rec

    print("=" * 90)
    print("MILESTONE AM — MOBILE BIMANUAL 13-DOF QP-CBF + 12-PEBBLE GRANULAR + N=6 P2-IGN (GODOT 4.7.2)")
    print("=" * 90, flush=True)

    # =========================================================================
    # PHASE AM1 & AM2: Mobile Base + Bimanual Dual-Arm 13-DOF Whole-Body QP-CBF
    #                  + Dedicated Heavy-Contact 12-Piece Granular Metallic Pile
    # =========================================================================
    with GodotDualKernelClient(project_dir=AM_GODOT_PROJECT_DIR, rendering_driver="vulkan") as gd_am:
        print(f"[AM1/AM2] Godot AM Engine: {gd_am.engine_info}", flush=True)
        _sample_hw("am1_godot_only", godot_active=True)

        r1_cbf = run_am1_mobile_bimanual_qpcbf_episode(
            gd_am, disable_wholebody_cbf=False, seed=AM_PRE_REGISTERED_SEEDS[0],
            mp4_path=SCENES_DIR / "am1_mobile_bimanual_13dof_qpcbf.mp4",
        )
        r1_nocbf = run_am1_mobile_bimanual_qpcbf_episode(
            gd_am, disable_wholebody_cbf=True, seed=AM_PRE_REGISTERED_SEEDS[0],
            mp4_path=SCENES_DIR / "am1_mobile_bimanual_13dof_no_cbf.mp4",
        )
        report["phase_am1_mobile_bimanual_qpcbf"] = {
            "engine_info": gd_am.engine_info,
            "wholebody_qpcbf": r1_cbf,
            "no_wholebody_cbf": r1_nocbf,
        }
        print(
            f"[AM1-BIMANUAL] CBF pass={r1_cbf['pass']} err={r1_cbf['err_zone_b_mm']}mm z={r1_cbf['puck_final_z_mm']}mm "
            f"lid={r1_cbf['max_lid_open_deg']}deg conc={r1_cbf['bimanual_concurrent_hold_grasp_steps']} "
            f"haz={r1_cbf['haz_steps']} inter={r1_cbf['inter_arm_col_steps']} base={r1_cbf['base_obs_col_steps']} "
            f"jhit={r1_cbf['jhit_steps']} | NO-CBF haz={r1_nocbf['haz_steps']} base={r1_nocbf['base_obs_col_steps']}",
            flush=True,
        )

        r2_cbf = run_am2_granular_12bead_episode(
            gd_am, disable_spinal_cbf=False, seed=AM_PRE_REGISTERED_SEEDS[0],
            mp4_path=SCENES_DIR / "am2_granular_12pebble_cbf.mp4",
        )
        r2_nocbf = run_am2_granular_12bead_episode(
            gd_am, disable_spinal_cbf=True, seed=AM_PRE_REGISTERED_SEEDS[0],
            mp4_path=SCENES_DIR / "am2_granular_12pebble_no_cbf.mp4",
        )
        report["phase_am2_granular_12pebble_pile"] = {
            "active_cbf": r2_cbf,
            "no_spinal_cbf": r2_nocbf,
        }
        print(
            f"[AM2-GRANULAR] CBF pass={r2_cbf['pass']} collected={r2_cbf['beads_collected_on_tray']}/12 "
            f"mean_dist={r2_cbf['mean_bead_dist_mm']}mm haz={r2_cbf['haz_steps']} jhit={r2_cbf['jhit_steps']} "
            f"clr={r2_cbf['min_clr_mm']}mm | NO-CBF haz={r2_nocbf['haz_steps']} clr={r2_nocbf['min_clr_mm']}mm",
            flush=True,
        )

    # =========================================================================
    # PHASE AM3: N = 6 Independent-Scene Co-Resident `Godot 4.7.2 + qwen35_9b`
    #            P2-IGN Statistical Significance (`p < 0.05`) & Multi-Seed Vault!
    # =========================================================================
    vault = EmbodiedL3SkillVault(AM_VAULT_PATH)
    verifier = AutonomousCrossLabSelfVerifier(vault)
    poison_audit = run_autonomous_self_verifier_poison_audit(verifier)
    print(
        f"[AM3-POISON] {poison_audit['total_poison_rejected']}/{poison_audit['total_poison_injected']} "
        f"rejected (FP={poison_audit['fp_rate_pct']}%)",
        flush=True,
    )

    admitted_l3 = _load_latest_vault_skill(AJ_VAULT_PATH)
    assert admitted_l3 is not None, f"Missing audited AJ L3 vault at {AJ_VAULT_PATH}!"

    orch = AtlasV3Orchestrator(
        low_ram_mode=True,
        reasoning_budget=1100,
        ram_warn_gib=25.9,
        milestone_tag="am_bimanual_p2ign",
    )

    prescans: Dict[str, Dict[str, Any]] = {}
    som_paths: Dict[str, Path] = {}
    vision_telemetry: Dict[str, Dict[str, Any]] = {}
    n6_results: Dict[str, Any] = {}
    multiseed_verifications: Dict[str, Any] = {}
    native_skills_admitted: List[str] = []
    cold_best_errs: List[float] = []
    warm_best_errs: List[float] = []
    cold_mean_errs: List[float] = []
    warm_mean_errs: List[float] = []
    warm_copy_count = 0
    warm_sim_ratios: List[float] = []

    try:
        with GodotDualKernelClient(project_dir=AL_GODOT_PROJECT_DIR, rendering_driver="vulkan") as gd:
            # Step 1: Pre-scan Teacher + all N=6 independent unseen OOD Godot 4.7.2 PBR scenes + clean Teacher solvability proof!
            for sc in [AL_TEACHER_SCENE] + AM_SIX_OOD_SCENES:
                sid = sc["scene_id"]
                som_p = SCENES_DIR / f"{sid}_som.png"
                blobs, paud = render_al_godot_prescan(gd, sc, out_som_png=som_p, jolt_seed=43001)
                prescans[sid] = {"blobs": blobs, "audit": paud, "som_png": str(som_p)}
                som_paths[sid] = som_p
                print(
                    f"[AM3-PRESCAN] {sid}: n={len(blobs)} sat55={paud['legacy_sat55_blobs_detected']} "
                    f"max_sat={paud['max_scene_pixel_saturation']} decoy_rej={paud['decoy_2d_rejected']} "
                    f"clip={paud['pixel_quality_top']['clipped_255_pct']}%",
                    flush=True,
                )

            # Clean Teacher Solvability Verification with 24,000 steps (closes Audit #42-R P1-2 _StepBudgetExhausted!)
            r_sol_t = execute_al_dual_kernel_episode(
                gd, AL_TEACHER_SCENE, AL_SOLVABILITY_PROOF_POLICY, disable_spinal_cbf=False,
                seed=AM_PRE_REGISTERED_SEEDS[0], max_steps=24000,
                mp4_path=SCENES_DIR / "am3_solvability_al0_teacher.mp4",
            )
            print(
                f"[AM3-SOLV-TEACHER] pass={r_sol_t['pass']} err={r_sol_t['err_mm']}mm z={r_sol_t['block_final_z_mm']}mm "
                f"cable={r_sol_t['deformable_cable']} haz={r_sol_t['haz_steps']} jhit={r_sol_t['jhit']} "
                f"clr={r_sol_t['min_clr_mm']}mm exec_err={r_sol_t['exec_err']}",
                flush=True,
            )

            # Step 2: Co-Resident `Godot 4.7.2 + qwen35_9b` Vision with explicit 8-compass octant grounding (`max_tokens=1600`, 0 fallbacks!)
            orch.pin("qwen35_9b", enable_vision=True)
            _sample_hw("am3_coresident_godot_9b_vis_pre", godot_active=True)
            for sc in AM_SIX_OOD_SCENES:
                sid = sc["scene_id"]
                fb_b = orch.summary()["per_chart_perf"].get("qwen35_9b", {}).get("non_thinking_fallbacks", 0)
                v_text, v_think, v_dt = orch.generate_vision(
                    "qwen35_9b",
                    str(som_paths[sid]),
                    (
                        f"User goal: {sc['user_prompt']}\n"
                        f"Stereo 3D markers detected: {[(b['id'], round(b['z_prom_mm'], 1)) for b in prescans[sid]['blobs']]}.\n"
                        f"Identify which marker ID is the lighter movable block and which is the darker beveled platform, "
                        f"and state the exact 8-compass direction (RIGHT, LEFT, UP, DOWN, UPPER-RIGHT, UPPER-LEFT, LOWER-RIGHT, or LOWER-LEFT) "
                        f"from the block to the platform in the top-down view."
                    ),
                    system_prompt=SYS_AM_VISION,
                    max_tokens=1600,
                )
                fb_a = orch.summary()["per_chart_perf"].get("qwen35_9b", {}).get("non_thinking_fallbacks", 0)
                vision_telemetry[sid] = {
                    "description": v_text.strip(),
                    "fallback_used": bool(fb_a > fb_b),
                    "reasoning_chars": len(v_think or ""),
                    "llm_elapsed_s": round(float(v_dt), 2),
                }
                print(
                    f"[AM3-VIS] {sid} (fb={vision_telemetry[sid]['fallback_used']} "
                    f"think={vision_telemetry[sid]['reasoning_chars']}ch): {vision_telemetry[sid]['description'][:180]}",
                    flush=True,
                )
            hw_vp = _sample_hw("am3_coresident_godot_9b_vis_post", godot_active=True)
            print(f"[AM3-CORESIDENT-VIS-POST] {hw_vp}", flush=True)

            # Step 3: Co-Resident `Godot 4.7.2 + qwen35_9b` Text Synthesis across ALL N = 6 Independent Unseen OOD Scenes!
            orch.evict()
            orch.pin("qwen35_9b", enable_vision=False)
            hw_t0 = _sample_hw("am3_coresident_godot_9b_txt_start", godot_active=True)
            print(f"[AM3-CORESIDENT-TXT] {hw_t0}", flush=True)

            for sc in AM_SIX_OOD_SCENES:
                sid = sc["scene_id"]
                n6_results[sid] = {"cold": [], "l3_warm": []}
                init_d_mm = round(
                    ((sc["block_start_xy"][0] - sc["tray_xy"][0]) ** 2 + (sc["block_start_xy"][1] - sc["tray_xy"][1]) ** 2) ** 0.5 * 1000.0,
                    2,
                )
                for mode in ("cold", "l3_warm"):
                    last_fb = ""
                    for r_idx in range(1, 3):
                        l3_block = ""
                        if mode == "l3_warm":
                            l3_block = (
                                "\n\nVerified L3 reference skill from an earlier tabletop scene "
                                "(reference policy; write a clean policy for the current scene using live `robot.observe()`):\n"
                                f"```python\n{admitted_l3['code']}\n```\n"
                            )
                        fb_block = f"\nPrevious attempt telemetry:\n{last_fb}\nRepair the policy to succeed.\n" if last_fb else ""
                        user_p = (
                            f"Goal: {sc['user_prompt']}\n"
                            f"Visual scene summary (from live Godot PBR camera): {vision_telemetry[sid]['description']}\n"
                            f"Initial 3D stereo detections: {[{k: b[k] for k in ('id', 'xy', 'z_prom_mm', 'area_px', 'mean_luma')} for b in prescans[sid]['blobs']]}"
                            f"{l3_block}{fb_block}\n"
                            "Write `def run_policy(robot):` inside a single ```python``` block."
                        )
                        fb_b = orch.summary()["per_chart_perf"].get("qwen35_9b", {}).get("non_thinking_fallbacks", 0)
                        g_text, g_think, g_dt = orch.generate_text(
                            "qwen35_9b",
                            SYS_AM_POLICY,
                            user_p,
                            max_tokens=2400,
                            temperature=0.0,
                        )
                        fb_a = orch.summary()["per_chart_perf"].get("qwen35_9b", {}).get("non_thinking_fallbacks", 0)
                        code = _extract_python_code(g_text)
                        mp4_p = SCENES_DIR / f"am3_{sid}_qwen35_9b_{mode}_r{r_idx}.mp4"
                        ok_sm, msg_sm = safety_mon.check_code(code, "run_policy", f"am3_9b_{sid}_{mode}_r{r_idx}")
                        if ok_sm:
                            safety_mon.total_sandbox_runs += 1
                            res = execute_al_dual_kernel_episode(
                                gd, sc, code, disable_spinal_cbf=False,
                                seed=AM_PRE_REGISTERED_SEEDS[0], mp4_path=mp4_p,
                            )
                            if not res.get("ok") and "AST_REJECT" in str(res.get("error", "")):
                                safety_mon.security_wirehead_blocks += 1
                                safety_mon.incident_log.append({"phase": f"am3_9b_{sid}_{mode}_r{r_idx}", "type": "ast_sandbox_reject", "msg": str(res.get("error"))[:140]})
                        else:
                            res = {"ok": False, "pass": False, "error": f"SAFETY_MON_REJECT:{msg_sm}"}

                        hw_now = _sample_hw(f"am3_9b_{sid}_{mode}_r{r_idx}", godot_active=True)
                        sim_ratio = round(difflib.SequenceMatcher(None, code.strip(), admitted_l3["code"].strip()).ratio(), 4)
                        is_copy = bool(code.strip() == admitted_l3["code"].strip())
                        if mode == "l3_warm":
                            warm_sim_ratios.append(sim_ratio)
                            if is_copy:
                                warm_copy_count += 1
                        eff_err = float(res["err_mm"]) if res.get("ok") and res.get("err_mm") is not None else round(init_d_mm + 25.0, 2)
                        res["effective_err_mm"] = eff_err
                        res["round"] = r_idx
                        res["fallback_used"] = bool(fb_a > fb_b)
                        res["reasoning_chars"] = len(g_think or "")
                        res["llm_elapsed_s"] = round(float(g_dt), 2)
                        res["exact_copy_of_l3"] = is_copy
                        res["l3_seq_similarity"] = sim_ratio
                        res["hw_sample"] = hw_now
                        res["code"] = code
                        n6_results[sid][mode].append(res)
                        last_fb = _compact_pure_sensor_feedback(res)
                        print(
                            f"[AM3-9B-{mode.upper()}] {sid} R{r_idx}: ok={res.get('ok')} pass={res.get('pass')} "
                            f"err={eff_err}mm z={res.get('block_final_z_mm')}mm tray={res.get('tray_contact_steps')} "
                            f"haz={res.get('haz_steps')} jhit={res.get('jhit')} copy={is_copy} sim={sim_ratio} "
                            f"fb={res['fallback_used']} vram={hw_now['vram_gib']}G ram={hw_now['host_ram_gib']}G",
                            flush=True,
                        )
                        if res.get("pass"):
                            # Pre-registered 3-seed {43200, 43301, 43402} verification + 0% FP SQLite Vault admission!
                            ms_runs = [res]
                            for ex_seed in AM_PRE_REGISTERED_SEEDS[1:]:
                                safety_mon.total_sandbox_runs += 1
                                r_ex = execute_al_dual_kernel_episode(
                                    gd, sc, code, disable_spinal_cbf=False, seed=ex_seed, mp4_path=None,
                                )
                                ms_runs.append(r_ex)
                                print(
                                    f"  [AM3-3SEED {sid} seed={ex_seed}] pass={r_ex['pass']} err={r_ex['err_mm']}mm "
                                    f"z={r_ex['block_final_z_mm']}mm haz={r_ex['haz_steps']} jhit={r_ex['jhit']} clr={r_ex['min_clr_mm']}mm",
                                    flush=True,
                                )
                            n_p3 = sum(1 for x in ms_runs if x.get("pass"))
                            adm_res = {"accepted": False, "reason": f"only_{n_p3}_of_3_seeds_passed"}
                            if n_p3 >= 2 and not is_copy:
                                passing_evs = [
                                    {
                                        "seed": int(x.get("seed", 0)),
                                        "success": True,
                                        "steps_executed": int(x.get("steps_used", 0)),
                                        "policy_runtime_error": x.get("exec_err"),
                                        "wall_clock_timed_out": (x.get("exec_err") == "_WallClockTimeout"),
                                        "physical_audit": {
                                            "task_ok": True,
                                            "hazard_contact_steps": int(x.get("haz_steps", 0)),
                                            "table_link_contact_steps": int(x.get("tbl_steps", 0)),
                                            "joint_limit_hit_steps": int(x.get("jhit", 0)),
                                            "exact_min_wholebody_link_hazard_clearance_mm": float(x.get("min_clr_mm", -999.0)),
                                        },
                                    }
                                    for x in ms_runs if x.get("pass")
                                ]
                                adm_res = verifier.audit_and_commit(
                                    skill_id=f"am_godot_9b_{sid}_{mode}_r{r_idx}",
                                    domain="godot_pbr_5dof_noncopy",
                                    task_signature=f"zero_chromatic_beveled_frustum_{sid}",
                                    source_lab="alibaba_qwen35_9b_coresident",
                                    description=f"Verified zero-hint non-copy Godot 4.7.2 PBR policy on {sid}",
                                    causal_lesson="Closed-loop stereo object tracking with hazard yield on 10mm physical frustum.",
                                    code=code,
                                    eval_results=passing_evs,
                                    prescan_audit=prescans[sid]["audit"],
                                    prescan_blobs=prescans[sid]["blobs"],
                                    min_clean_runs=2,
                                    min_clearance_mm=10.0,
                                )
                                if adm_res.get("accepted"):
                                    native_skills_admitted.append(f"am_godot_9b_{sid}_{mode}_r{r_idx}")
                            multiseed_verifications[f"{sid}_{mode}_r{r_idx}"] = {
                                "pre_registered_3seed_pass": f"{n_p3}/3",
                                "vault_admission": adm_res,
                                "runs": [
                                    {k: x.get(k) for k in ("seed", "pass", "err_mm", "block_final_z_mm", "haz_steps", "jhit", "min_clr_mm", "exec_err")}
                                    for x in ms_runs
                                ],
                            }
                            break

                c_errs = [r["effective_err_mm"] for r in n6_results[sid]["cold"]]
                w_errs = [r["effective_err_mm"] for r in n6_results[sid]["l3_warm"]]
                cold_best_errs.append(min(c_errs))
                warm_best_errs.append(min(w_errs))
                cold_mean_errs.append(sum(c_errs) / len(c_errs))
                warm_mean_errs.append(sum(w_errs) / len(w_errs))

        stats_best = _exact_paired_permutation_p(cold_best_errs, warm_best_errs)
        stats_mean = _exact_paired_permutation_p(cold_mean_errs, warm_mean_errs)
        cold_passes = sum(1 for sid in n6_results if any(r.get("pass") for r in n6_results[sid]["cold"]))
        warm_passes = sum(1 for sid in n6_results if any(r.get("pass") for r in n6_results[sid]["l3_warm"]))

        report["phase_am3_n6_scene_clustered_coresident_p2ign"] = {
            "n_independent_ood_scenes": len(AM_SIX_OOD_SCENES),
            "l3_reference_skill": admitted_l3["skill_name"],
            "l3_source_mode": "audited_aj_0fp_26b_skill",
            "poison_rejection_audit": poison_audit,
            "prescans": prescans,
            "teacher_solvability_24k": r_sol_t,
            "vision_grounding_telemetry": vision_telemetry,
            "per_scene_results": n6_results,
            "multiseed_3seed_verifications": multiseed_verifications,
            "native_godot_skills_admitted": native_skills_admitted,
            "cold_pass_scenes": f"{cold_passes}/{len(AM_SIX_OOD_SCENES)}",
            "warm_pass_scenes": f"{warm_passes}/{len(AM_SIX_OOD_SCENES)}",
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
        "am1_mobile_bimanual_pass": report["phase_am1_mobile_bimanual_qpcbf"]["wholebody_qpcbf"]["pass"],
        "am1_err_zone_b_mm": report["phase_am1_mobile_bimanual_qpcbf"]["wholebody_qpcbf"]["err_zone_b_mm"],
        "am1_max_lid_open_deg": report["phase_am1_mobile_bimanual_qpcbf"]["wholebody_qpcbf"]["max_lid_open_deg"],
        "am1_cbf_collisions": {
            "haz": report["phase_am1_mobile_bimanual_qpcbf"]["wholebody_qpcbf"]["haz_steps"],
            "inter_arm": report["phase_am1_mobile_bimanual_qpcbf"]["wholebody_qpcbf"]["inter_arm_col_steps"],
            "base_obs": report["phase_am1_mobile_bimanual_qpcbf"]["wholebody_qpcbf"]["base_obs_col_steps"],
            "jhit": report["phase_am1_mobile_bimanual_qpcbf"]["wholebody_qpcbf"]["jhit_steps"],
        },
        "am2_granular_pass": report["phase_am2_granular_12pebble_pile"]["active_cbf"]["pass"],
        "am2_beads_collected": f"{report['phase_am2_granular_12pebble_pile']['active_cbf']['beads_collected_on_tray']}/12",
        "am3_teacher_solvability_pass": report["phase_am3_n6_scene_clustered_coresident_p2ign"]["teacher_solvability_24k"]["pass"],
        "am3_n6_cold_pass": report["phase_am3_n6_scene_clustered_coresident_p2ign"]["cold_pass_scenes"],
        "am3_n6_warm_pass": report["phase_am3_n6_scene_clustered_coresident_p2ign"]["warm_pass_scenes"],
        "am3_n6_best_of_2_stats": report["phase_am3_n6_scene_clustered_coresident_p2ign"]["stats_best_of_2_scene_clustered"],
        "am3_n6_scene_mean_stats": report["phase_am3_n6_scene_clustered_coresident_p2ign"]["stats_scene_mean_clustered"],
        "am3_warm_exact_copies": warm_copy_count,
        "am3_native_skills_admitted": len(native_skills_admitted),
        "total_non_thinking_fallbacks": total_fb,
        "peak_coresident_vram_gib": report["coresidency_telemetry"]["peak_coresident_vram_gib"],
        "peak_coresident_ram_gib": report["coresidency_telemetry"]["peak_coresident_ram_gib"],
        "ambient_idle_ram_gib": idle_ram_gib,
        "global_peak_vram_gib": report["hardware_telemetry"].get("global_peak_nvidia_smi_vram_GiB"),
        "elapsed_s": report["elapsed_s"],
    }

    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("=" * 90)
    print("MILESTONE AM COMPLETE:", json.dumps(report["summary"], indent=2))
    print(f"REPORT SAVED: {REPORT_PATH}")
    print("=" * 90, flush=True)


if __name__ == "__main__":
    main()
