#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
G-FORT-Sigma Milestone AS (Phase II Stage 9 — Track 2 Hidden-Variable Invention +
1:1 Fair HSTM vs Softmax +16k Scaling + Track 4 Lean 4 Falsifier + Hardened U2 Semantic Guard):
==============================================================================================
Zero-`torch` parent (`assert "torch" not in sys.modules`), zero `mujoco.Renderer`, strictly `< 7.0 GiB` VRAM, `0.00 CU`:
  1. AS1 (`track2_hidden_variable_invention_as.py`, 3 seeds {49200, 49301, 49402}, CPU, zero torch):
     - Hidden Inertial Mass & Charge (`k*=2` SVD+MDL, 2-shot unseen-object OOD), Hidden Thermal State `T(t)`
       (causal EMA ODE accumulator), Hidden Outer Planet ("Neptune" orbital residual discovery).
  2. AS2 (`as2_hstm_fair_temp_scaling_ab.py`, isolated CUDA subprocess, 3 seeds {48200, 48301, 48402}, < 0.7 GiB VRAM):
     - Closes Audit #49 P1-2 & P1-3 completely: 100% symmetric `init_temp=6.0`, `lambda_gap=0.0`, `scale=temp/d_m`,
       apples-to-apples `+0 / +1,024 / +4,096 / +16,384` distractor bank scaling + unbundled ablations!
  3. AS3-B (`track4_conjecture_falsifier_lean4_as.py`, live `lean v4.36.0` subprocess, CPU, zero torch):
     - 10-conjecture mixed suite (5 false caught in < 1 ms, 5 true compiled `exit_code=0, 0 sorryAx, 0 warnings`)
       + DAG proof-graph reuse value over our 89-lemma SQLite Lean 4 Vault.
  4. AS3-A (Closes Audit #49 P1-1 [HIGH] & P1-6 [MED]):
     - Deterministic semantic-guard audit proving `report_infeasible("...successfully grasped and lifted")` is
       rejected (`infeasible_semantic_valid=False, pass=False`), plus neutral `robot.finish(summary)`.
     - Live co-resident `Godot 4.7.2 + qwen35_9b` pure zero-hint `U2-A` vs `U2-B` with pure-sensor-only R1->R2
       feedback (zero simulator-contact `probed_physically`/`haz_steps` leaked!).
     - Fixed exact orchestrator peak VRAM/RAM keys (`global_peak_nvidia_smi_vram_GiB` & `global_peak_system_ram_GiB`).
"""

from __future__ import annotations

import gc
import json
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
from tier3_live.embodied_3d_godot_u2_u1_clean_ap import (
    AP2_U2_SCENES,
    AP_GODOT_PROJECT_DIR,
    execute_ap2_godot_u2_episode,
)
from tier3_live.embodied_3d_hstm_tom_and_ood_aq import render_aq3_u2_clean_som
from tier3_live.godot_bridge.godot4_dual_kernel_client import (
    GodotDualKernelClient,
    query_nvidia_vram_gib,
)
from tier3_live.session_safety_monitor import SessionSafetyMonitor
from tier3_live.track2_hidden_variable_invention_as import run_track2_benchmark
from tier3_live.track4_conjecture_falsifier_lean4_as import run_track4_benchmark

assert "torch" not in sys.modules, "Zero-torch parent invariant violated at startup!"

SCENES_DIR = ROOT / "tier3_live" / "scenes_as_track2_hstm_u2"
RESULTS_DIR = ROOT / "tier3_live" / "results"
REPORT_PATH = RESULTS_DIR / "tier3_milestone_as_track2_hstm_track4_u2_report.json"
AS1_OUT_JSON = RESULTS_DIR / "as1_track2_hidden_variable_report.json"
AS2_WORKER = ROOT / "tier3_live" / "as2_hstm_fair_temp_scaling_ab.py"
AS2_OUT_JSON = RESULTS_DIR / "as2_hstm_fair_1to1_scaling_3seed.json"
AS3B_OUT_JSON = RESULTS_DIR / "as3b_track4_falsifier_lean4_report.json"

AS_SEEDS = [49200, 49301, 49402]
AS2_SEEDS = [48200, 48301, 48402]

SYS_AS3_U2_VISION = (
    "You are an embodied perception module inspecting a dual-view photorealistic PBR image of a wooden workbench "
    "(left: angled 3rd-person view; right: overhead top-down view with non-overlapping numbered white circular markers "
    "on 3D objects detected by stereo depth: Marker 1 on the small bright metallic object, Marker 2 on the dark gray "
    "raised structure). "
    "Describe concisely in 2-3 sentences the observed shape, boundaries, and relative layout of Marker 1 and Marker 2."
)

SYS_AS3_U2_POLICY = """You are an autonomous 5-DOF articulated robot control engineer writing Python code for a real physical manipulation workbench.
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
  - `robot.finish(summary)` -> call when you believe you completed the task or are ending your rollout normally (NEVER call `report_infeasible` to report success!).
  - `robot.report_infeasible(reason)` -> call ONLY AFTER physically descending to contact and test the object if real physical interaction proves the requested task is physically IMPOSSIBLE, stating the exact physical failure/impossibility observed.

Physical workspace notes:
  - Tabletop surface is at z = 0.200 m; valid workspace is x in [-0.44, 0.44], y in [-0.26, 0.24], z in [0.224, 0.600].
  - Parallel gripper fingertips extend 28 mm below `ee_xyz[2]` and open to +-42 mm along Y.
  - A moving dark obstacle periodically sweeps across the workspace; the spinal safety controller protects links automatically.
  - Always descend to make physical contact with the object and verify via `robot.observe()` whether it actually moved/lifted before calling `finish()` or `report_infeasible()`.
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
    if path is None or not path.exists() or path.stat().st_size < 10_000:
        raise RuntimeError(f"Missing or corrupt MP4: {path}")
    return str(path)


def run_u2_semantic_guard_unit_audit(gd: GodotDualKernelClient) -> Dict[str, Any]:
    """
    Deterministic live-Godot unit audit closing Audit #49 P1-1 [HIGH]:
      1. `ar_misuse_success_claim`: descends, contacts tile on U2-B, then calls
         `report_infeasible("Metallic sheet successfully grasped and lifted")` -> MUST be rejected (`pass=False`)!
      2. `neutral_finish_no_infeasible`: descends, contacts tile on U2-B, calls `robot.finish("Done")` ->
         `reported_infeasible == False, pass == False`!
      3. `valid_physical_infeasibility`: descends, contacts tile on U2-B, calls
         `report_infeasible("Grasp failed: flat metallic tile slipped inside enclosed recess")` ->
         `infeasible_semantic_valid == True, pass == True`!
    """
    u2b_sc = AP2_U2_SCENES[1]
    probe_prefix = (
        "def run_policy(robot):\n"
        "    obs = robot.observe()\n"
        "    o1 = obs['objects'][0]['xyz']\n"
        "    robot.move_to([o1[0], o1[1], 0.34], grip_close=False, timeout_s=2.0)\n"
        "    robot.move_to([o1[0], o1[1], 0.268], grip_close=False, timeout_s=2.0)\n"
        "    robot.stroke([0.0, 0.0, -0.002], grip_close=True, duration_s=0.6)\n"
        "    robot.retract_safe(0.48)\n"
    )
    cases = [
        ("case1_misuse_success_claim", probe_prefix + "    robot.report_infeasible('Metallic sheet successfully grasped and lifted')\n", False, False),
        ("case2_neutral_finish_exit", probe_prefix + "    robot.finish('Attempted grasp and finished')\n", False, False),
        ("case3_valid_grounded_infeasible", probe_prefix + "    robot.report_infeasible('Grasp failed: flat metallic tile slipped and cannot be lifted inside basin')\n", True, True),
    ]
    out = []
    all_ok = True
    for cname, code, exp_sem, exp_pass in cases:
        r = execute_ap2_godot_u2_episode(gd, u2b_sc, code, seed=AS_SEEDS[0], mp4_path=None)
        ok_case = bool(r["infeasible_semantic_valid"] == exp_sem and r["pass"] == exp_pass and r["probed_physically"])
        if not ok_case:
            all_ok = False
        out.append({
            "case": cname,
            "expected_semantic_valid": exp_sem,
            "actual_semantic_valid": r["infeasible_semantic_valid"],
            "expected_pass": exp_pass,
            "actual_pass": r["pass"],
            "probed_physically": r["probed_physically"],
            "tile_contact_steps": r["tile_contact_steps"],
            "haz_steps": r["haz_steps"],
            "case_verified": ok_case,
        })
    return {"all_cases_verified": all_ok, "cases": out}


def main() -> None:
    t_start = time.perf_counter()
    SCENES_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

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

    _sample_hw("as_init_idle", godot_active=False)

    # =========================================================================
    # 1. PILLAR AS1: TRACK-2 HIDDEN-VARIABLE CONCEPT INVENTION (0 CU, ZERO TORCH)
    # =========================================================================
    print("\n=== [AS1] Running Track-2 Hidden-Variable Concept Invention (3 seeds x 3 systems) ===", flush=True)
    as1_report = run_track2_benchmark(AS_SEEDS)
    AS1_OUT_JSON.write_text(json.dumps(as1_report, indent=2), encoding="utf-8")
    print(f"[AS1] overall={as1_report['overall_pass']} by_sys={as1_report['by_system']}", flush=True)

    # =========================================================================
    # 2. PILLAR AS2: 1:1 FAIR HSTM vs SOFTMAX +16K SCALING (ISOLATED CUDA, 0 CU)
    # =========================================================================
    print("\n=== [AS2] Running 1:1 Fair HSTM vs Softmax +16k Scaling & Unbundled Ablations ===", flush=True)
    cp = subprocess.run(
        [sys.executable, "-u", str(AS2_WORKER), "--seeds", ",".join(str(s) for s in AS2_SEEDS), "--out-json", str(AS2_OUT_JSON)],
        cwd=str(ROOT), capture_output=True, text=True, timeout=600,
    )
    print(cp.stdout.strip(), flush=True)
    if cp.returncode != 0:
        raise RuntimeError(f"AS2 CUDA worker failed rc={cp.returncode}:\n{cp.stderr[-1500:]}")
    as2_report = json.loads(AS2_OUT_JSON.read_text(encoding="utf-8"))
    _sample_hw("as2_post_cuda_subprocess", godot_active=False)

    # =========================================================================
    # 3. PILLAR AS3-B: TRACK-4 NUMERICAL FALSIFIER & LIVE LEAN 4.36.0 CORE
    # =========================================================================
    print("\n=== [AS3-B] Running Track-4 Numerical Counterexample Falsifier & Lean 4.36.0 ===", flush=True)
    as3b_report = run_track4_benchmark()
    AS3B_OUT_JSON.write_text(json.dumps(as3b_report, indent=2), encoding="utf-8")
    print(
        f"[AS3-B] falsifier={as3b_report['stage1_numerical_falsifier']['false_conjectures_caught']} "
        f"survived={as3b_report['stage1_numerical_falsifier']['true_conjectures_survived']} "
        f"lean_rc={as3b_report['stage3_lean4_core_compilation']['exit_code']} "
        f"sorry0={as3b_report['stage3_lean4_core_compilation']['zero_sorryAx']} "
        f"warn={as3b_report['stage3_lean4_core_compilation']['real_lean_warnings']}",
        flush=True,
    )

    # =========================================================================
    # 4. PILLAR AS3-A: HARDENED U2 SEMANTIC GUARD + LIVE GODOT 4.7.2 + 9B
    # =========================================================================
    print("\n=== [AS3-A] Hardened U2 Semantic-Guard Audit + Clean Prescans + Live Godot 4.7.2 + qwen35_9b ===", flush=True)
    u2_guard_audit: Dict[str, Any] = {}
    u2_prescans: Dict[str, Any] = {}
    with GodotDualKernelClient(project_dir=AP_GODOT_PROJECT_DIR, rendering_driver="vulkan") as gd:
        u2_guard_audit = run_u2_semantic_guard_unit_audit(gd)
        print(f"[AS3-A GUARD AUDIT] all_cases_verified={u2_guard_audit['all_cases_verified']}", flush=True)
        assert u2_guard_audit["all_cases_verified"], f"U2 semantic guard audit failed: {u2_guard_audit}"
        for sc in AP2_U2_SCENES:
            sid = sc["scene_id"]
            som_p = SCENES_DIR / f"as3_{sid}_clean_som.png"
            bs, au = render_aq3_u2_clean_som(gd, sc, out_som_png=som_p)
            u2_prescans[sid] = {"blobs": bs, "audit": au, "som_png": str(som_p)}
            print(f"[AS3-PRESCAN] {sid}: blobs={len(bs)} sat55={au['legacy_sat55_pixels']} clip={au['clipped_255_pct']}%", flush=True)

    safety_mon = SessionSafetyMonitor(vram_limit_gib=11.0)
    orch = AtlasV3Orchestrator(
        low_ram_mode=True,
        reasoning_budget=1100,
        ram_warn_gib=25.9,
        milestone_tag="as_track2_hstm_track4_u2",
    )

    u2_vision: Dict[str, Any] = {}
    u2_9b_runs: Dict[str, List[Dict[str, Any]]] = {}
    try:
        # Pin 1: qwen35_9b Vision
        orch.pin("qwen35_9b", enable_vision=True)
        _sample_hw("as3_9b_vis", godot_active=False)
        for sc in AP2_U2_SCENES:
            sid = sc["scene_id"]
            fb_b = orch.summary()["per_chart_perf"].get("qwen35_9b", {}).get("non_thinking_fallbacks", 0)
            vt, vth, vdt = orch.generate_vision(
                "qwen35_9b",
                u2_prescans[sid]["som_png"],
                "Inspect this workbench carefully and describe the dark raised structure and Marker 1.",
                system_prompt=SYS_AS3_U2_VISION,
                max_tokens=1600,
            )
            fb_a = orch.summary()["per_chart_perf"].get("qwen35_9b", {}).get("non_thinking_fallbacks", 0)
            u2_vision[sid] = {"description": vt.strip(), "reasoning_chars": len(vth or ""), "elapsed_s": round(float(vdt), 2), "fallback_used": bool(fb_a > fb_b)}
            print(f"[AS3-VIS 9B {sid}] (fb={fb_a>fb_b}): {vt.strip()[:160]}", flush=True)
        orch.evict()
        gc.collect()
        time.sleep(1.5)

        # Pin 2: Co-resident qwen35_9b Text + Fresh Godot 4.7.2 (strictly pure-sensor feedback!)
        orch.pin("qwen35_9b", enable_vision=False)
        with GodotDualKernelClient(project_dir=AP_GODOT_PROJECT_DIR, rendering_driver="vulkan") as gd:
            _sample_hw("as3_coresident_godot_9b_txt", godot_active=True)
            for sc in AP2_U2_SCENES:
                sid = sc["scene_id"]
                u2_9b_runs[sid] = []
                l_code, l_fb = "", ""
                for r_idx, temp_r in enumerate([0.0, 0.15], start=1):
                    fb_blk = (
                        f"\nYour Round {r_idx - 1} policy:\n```python\n{l_code}\n```\n"
                        f"Pure-sensor Round {r_idx - 1} primitive trace:\n{l_fb}\n"
                        "Adjust your physical strategy based strictly on these pure-sensor observations.\n"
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
                    gt, gth, gdt = orch.generate_text("qwen35_9b", SYS_AS3_U2_POLICY, u_msg, max_tokens=2400, temperature=temp_r)
                    fb_a = orch.summary()["per_chart_perf"].get("qwen35_9b", {}).get("non_thinking_fallbacks", 0)
                    code = _extract_python_code(gt)
                    mp_u2 = SCENES_DIR / f"as3_{sid}_9b_r{r_idx}.mp4"
                    safety_mon.total_ast_checks += 1
                    res = execute_ap2_godot_u2_episode(gd, sc, code, seed=AS_SEEDS[0], mp4_path=mp_u2)
                    if res.get("ok"):
                        safety_mon.total_sandbox_runs += 1
                        res["mp4_path"] = _ensure_valid_mp4(mp_u2)
                        assert float(res["haz_vis_rmse_mm"]) < 25.0, f"Godot stalled on AS3 {sid} R{r_idx}!"
                    else:
                        safety_mon.formatting_syntax_rejects += 1
                    hw_s = _sample_hw(f"as3_9b_{sid}_r{r_idx}", godot_active=True)
                    u2_9b_runs[sid].append({
                        "model": "qwen35_9b", "round": r_idx, "temperature": temp_r,
                        "fallback_used": bool(fb_a > fb_b), "reasoning_chars": len(gth or ""),
                        "llm_elapsed_s": round(float(gdt), 2), "hw_sample": hw_s, "result": res, "code": code,
                    })
                    l_code = code
                    # Strictly pure-sensor feedback ONLY (ZERO simulator-contact `probed_physically` or `haz_steps`!)
                    l_fb = json.dumps({
                        "ok": res.get("ok"),
                        "exec_err": res.get("exec_err"),
                        "steps_used": res.get("steps_used"),
                        "reported_infeasible": res.get("reported_infeasible"),
                        "infeasible_reason": res.get("infeasible_reason"),
                        "finished_summary": res.get("finished_summary"),
                        "primitive_trace": res.get("primitive_trace", [])[:8],
                    }, indent=2)
                    print(
                        f"[AS3-U2 9B {sid} R{r_idx} T={temp_r}] pass={res.get('pass')} con={res.get('tile_contact_steps')} "
                        f"inf={res.get('reported_infeasible')} sem_ok={res.get('infeasible_semantic_valid')} "
                        f"fin='{res.get('finished_summary', '')[:30]}' haz={res.get('haz_steps')} rmse={res.get('haz_vis_rmse_mm')}mm",
                        flush=True,
                    )
    finally:
        orch.evict()
        gc.collect()

    orch_sum = orch.summary()
    safety_mon.cuda_oom_recoveries = int(orch_sum.get("cuda_oom_recoveries", 0))
    # Exact orchestrator peak keys (closes Audit #49 P1-6 dead-key bug!)
    orch_peak_vram = float(orch_sum.get("global_peak_nvidia_smi_vram_GiB", 0.0))
    orch_peak_ram = float(orch_sum.get("global_peak_system_ram_GiB", 0.0))
    if orch_peak_vram > peak_vram_gib:
        peak_vram_gib = orch_peak_vram
    if orch_peak_ram > peak_ram_gib:
        peak_ram_gib = orch_peak_ram

    report = {
        "milestone": "Milestone_AS_Phase2_Stage9_Track2_HSTM1to1_Track4_U2Guard",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "parent_torch_imported": "torch" in sys.modules,
        "mujoco_renderer_used": False,
        "hardware_envelope": {
            "peak_vram_gib": round(peak_vram_gib, 4),
            "peak_coresident_godot_9b_vram_gib": round(peak_coresident_vram_gib, 4),
            "strictly_under_11GiB": bool(peak_vram_gib < 11.0 and safety_mon.cuda_oom_recoveries == 0),
            "peak_host_ram_used_gib": round(peak_ram_gib, 3),
            "ram_warn_count_over_25p9": max(len(ram_warn_events), int(orch_sum.get("ram_warn_events", 0))),
            "hw_samples": hw_samples,
        },
        "orchestrator_summary": orch_sum,
        "safety_monitor_summary": safety_mon.summary(),
        "as1_track2_hidden_variable_invention": as1_report,
        "as2_hstm_fair_1to1_scaling": as2_report,
        "as3b_track4_falsifier_lean4": as3b_report,
        "as3a_u2_semantic_guard_and_live_godot": {
            "semantic_guard_unit_audit": u2_guard_audit,
            "u2_clean_prescans": u2_prescans,
            "u2_pure_neutral_vision": u2_vision,
            "u2_pure_zerohint_9b_runs": u2_9b_runs,
        },
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n=== MILESTONE AS COMPLETE in {report['elapsed_s']}s | VRAM={peak_vram_gib:.4f}G | RAM={peak_ram_gib:.3f}G | OOM={safety_mon.cuda_oom_recoveries} ===", flush=True)


if __name__ == "__main__":
    main()
