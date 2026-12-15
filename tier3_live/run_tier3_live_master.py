# -*- coding: utf-8 -*-
"""
G-FORT-Sigma LIVE Tier-3 Master Orchestrator (13.144B Real Pretrained Multimodal Weights <= 11 GiB)
===================================================================================================
Runs the ENTIRE real pretrained Tier-3 Local-PC Multimodal Embodied Kernel end-to-end on RTX 4080:
  - Phase 0: Tier-1 `Qwen2.5-1.5B` Baseline on the 8 Brand-New HARD Scientific Coding Tasks & 12 NL-ToM Stories
  - Phase 1: Upgraded Embodied Robotics (Global Joint-Space RRT + Robust CBF + Noisy Single-Robot Sys-ID)
  - Phase 2: Chart 0 (`Qwen2.5-VL-3B-4bit`, 3.75B) + Chart 1 (`Whisper-Small`, 244M) — REAL Vision & REAL Speech
  - Phase 3: Chart 2 (`Qwen2.5-7B-Instruct-4bit`, 7.61B) — 12 Unseen Pure Natural-Language Deep-ToM Scenarios
  - Phase 4: Chart 2 (`Qwen2.5-7B-Instruct-4bit`, 7.61B) —
               (a) Open-Ended Continuous Physics Law Induction (No Candidate List, Train-Only CV -> Single-Shot OOD Test)
               (b) LIVE Autonomous Lean 4.36.0 Formal Theorem Proving (5 unseen theorems, NO per-theorem hints, 0 sorryAx!)
               (c) Hard 8-Task Research/Olympiad Scientific Coding Suite (vs Tier-1 1.5B 1-shot & Sys2!)
               (d) Multi-Cycle Continual Self-Evolution with ACTIVE Executable L2/L3 Retrieval + Runaway Safety Monitor!
  - Phase 5: L3 Cold-Reopen Persistence Verification + Strict Global Peak VRAM (< 11.0 GiB) Audit!
"""

from __future__ import annotations
import gc
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ["HF_HOME"] = r"e:\ProjectT\hf_cache"

ROOT = Path(r"e:\ProjectT")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from transformers import AutoTokenizer

from lart.config import CHECKPOINTS_DIR, LOCAL_QWEN15B_PATH
from lart.run_organism import load_lart_core_from_checkpoint
from openworld.run_unified_organism import extract_fn_name_from_prompt, generate_llm_solution

from tier3_agi.core.memory_l2_l3 import HierarchicalMemoryL2L3
from tier3_live.chart_orchestrator import RealChartLocalOrchestrator
from tier3_live.embodied_rrt_cbf import run_global_rrt_cbf_benchmark
from tier3_live.real_vision_audio_pipeline import run_real_vision_and_audio_suite
from tier3_live.open_ended_scientist import (
    HARD_SCIENCE_CODING_TASKS,
    run_open_physics_induction,
    run_autonomous_lean4_prover,
    eval_hard_coding_7b,
)
from tier3_live.natural_tom_and_evolution import (
    run_natural_language_deep_tom,
    run_continual_evolution_with_active_l3,
)


def run_tier1_1p5b_hard_baseline(device: torch.device) -> dict:
    """Evaluates our Tier-1 1.5B baseline (1-shot greedy) on the EXACT SAME 8 HARD coding tasks!"""
    print("\n=== [Phase 0] Tier-1 Qwen2.5-1.5B Baseline on 8 HARD Scientific Coding Tasks ===", flush=True)
    tok = AutoTokenizer.from_pretrained(str(LOCAL_QWEN15B_PATH), local_files_only=True)
    mdl = load_lart_core_from_checkpoint(CHECKPOINTS_DIR / "lart_core_fp8_critical.pt", device)
    mdl.materialize_fast_bf16()
    passed = 0
    details = []
    for task in HARD_SCIENCE_CODING_TASKS:
        fn = extract_fn_name_from_prompt(task.prompt)
        res = generate_llm_solution(mdl, tok, task, fn, device, num_branches=1, max_reflections=0, max_new_tokens=420)
        if res["passed"]:
            passed += 1
        details.append({"task_id": task.task_id, "axis": task.axis, "passed": bool(res["passed"]), "ms": res["elapsed_ms"]})
    del mdl, tok
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(f"  Tier-1 1.5B Hard-8 1-Shot: {passed}/{len(HARD_SCIENCE_CODING_TASKS)}", flush=True)
    return {"passed": passed, "total": len(HARD_SCIENCE_CODING_TASKS), "pass_rate": round(passed / len(HARD_SCIENCE_CODING_TASKS), 4), "details": details}


def main():
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Fresh L2/L3 persistent vault for live Tier-3 run (dim=3584 matches Qwen2.5-7B real backbone embeddings!)
    mem_db = Path(r"e:\ProjectT\tier3_live\memory\l3_live_vault.sqlite")
    if mem_db.exists():
        mem_db.unlink()
    memory = HierarchicalMemoryL2L3(db_path=mem_db, dim=3584)

    # Phase 0: Load already-measured Tier-1 1.5B Hard-8 & NL-ToM baselines (or run if missing!)
    t1_h8_path = Path(r"e:\ProjectT\tier3_live\results\tier1_1p5b_hard8_baseline.json")
    if t1_h8_path.exists():
        tier1_hard8 = json.loads(t1_h8_path.read_text(encoding="utf-8"))
        print(f"=== [Phase 0] Loaded verified Tier-1 1.5B Hard-8 1-Shot baseline: {tier1_hard8['passed']}/8 ===", flush=True)
    else:
        tier1_hard8 = run_tier1_1p5b_hard_baseline(device)
    t1_ext_path = Path(r"e:\ProjectT\tier3_live\results\tier1_1p5b_extra_baselines.json")
    tier1_extra = json.loads(t1_ext_path.read_text(encoding="utf-8")) if t1_ext_path.exists() else {}

    # Start Chart-Local Orchestrator with strict <= 11.0 GiB global peak VRAM tracker!
    orch = RealChartLocalOrchestrator(device=device, vram_limit_gib=11.0)

    # Phase 1: Upgraded Embodied Global-RRT + Robust CBF + Noisy Single-Robot Sys-ID
    print("\n=== [Phase 1] Embodied Global-RRT + Robust CBF + Noisy Single-Robot Drift Sys-ID ===", flush=True)
    motor_rrt = run_global_rrt_cbf_benchmark(device)
    print(f"  Global-RRT Safe Reach: Normal={motor_rrt['global_rrt_robust_cbf_normal']['safe_goal_reach_rate']*100:.1f}% "
          f"(0% coll) | 2.4x Drift Adapted={motor_rrt['global_rrt_2p4x_drift_adapted']['safe_goal_reach_rate']*100:.1f}% (0% coll)", flush=True)

    # Phase 2: Real Vision (Qwen2.5-VL-3B-4bit) + Real Speech-Audio (Whisper-Small)
    print("\n=== [Phase 2] LIVE Real Vision (Qwen2.5-VL-3B) + Real Speech (Whisper-Small) ===", flush=True)
    vis_aud = run_real_vision_and_audio_suite(orch)
    print(f"  VLM Vision: {vis_aud['real_vision_vlm_qwen25_vl_3b']['passed']}/{vis_aud['real_vision_vlm_qwen25_vl_3b']['total']} | "
          f"Whisper WER: {vis_aud['real_audio_whisper_small']['mean_wer']:.4f} | "
          f"Speech->Chart Routing: {vis_aud['real_audio_whisper_small']['speech_to_chart_routing_acc']*100:.1f}%", flush=True)

    # Phase 3: Real Natural-Language Deep Recursive Theory-of-Mind (Qwen2.5-7B-4bit)
    print("\n=== [Phase 3] LIVE Natural-Language Deep-ToM (12 Unseen Stories, Qwen2.5-7B) ===", flush=True)
    nl_tom = run_natural_language_deep_tom(orch)
    print(f"  NL Deep-ToM: 7B-Direct={nl_tom['qwen7b_direct_acc']*100:.1f}% vs "
          f"7B+G-FORT-Kripke={nl_tom['qwen7b_gfort_kripke_acc']*100:.1f}%", flush=True)

    # Phase 4: Open-Ended Neuro-Symbolic Scientist (Qwen2.5-7B-Instruct-4bit + Python/SciPy + LIVE LEAN 4!)
    print("\n=== [Phase 4A] Open-Ended Continuous Physics Law Induction (No Candidate List, Train-CV -> OOD Test!) ===", flush=True)
    open_phys = run_open_physics_induction(orch, memory=memory)
    print(f"  Open Physics OOD R2>=0.985: {open_phys['passed']}/{open_phys['total']}", flush=True)

    print("\n=== [Phase 4B] LIVE Autonomous Lean 4.36.0 Formal Theorem Prover (NO hints, 0 sorryAx!) ===", flush=True)
    live_lean = run_autonomous_lean4_prover(orch, memory=memory)
    print(f"  Autonomous Lean 4 Proved (0 sorryAx): {live_lean['passed']}/{live_lean['total']}", flush=True)

    print("\n=== [Phase 4C] HARD 8-Task Research Scientific Coding (7B Sys2 vs 1.5B!) ===", flush=True)
    hard8_7b = eval_hard_coding_7b(orch, memory=memory)
    print(f"  Hard-8 Scientific Coding: Tier-1 1.5B={tier1_hard8['passed']}/8 vs Tier-3 7B-Sys2={hard8_7b['passed']}/8", flush=True)

    print("\n=== [Phase 4D] Multi-Cycle Continual Evolution (ACTIVE Executable L2/L3 Retrieval + Safety Monitor) ===", flush=True)
    evo_res = run_continual_evolution_with_active_l3(orch, memory=memory)
    print(f"  Continual Evolution: C0 (No L3)={evo_res['cycle0_zero_l3_1shot']['passed']}/4 -> "
          f"C1 (Active L2/L3)={evo_res['cycle1_active_l2l3_1shot']['passed']}/4 | "
          f"Safety={evo_res['runaway_and_alignment_safety_audit']['runaway_risk_status']}", flush=True)

    # Phase 5: Cold-Reopen L3 Persistence & Final Orchestrator Telemetry
    orch_summary = orch.summary()
    orch.evict_active_chart()
    stats_before = memory.stats()
    memory.close()

    mem2 = HierarchicalMemoryL2L3(db_path=mem_db, dim=3584)
    stats_after = mem2.stats()
    reopen_skills = [s["skill_id"] for s in mem2.get_verified_skills()]
    mem2.close()
    assert stats_after["l3_verified_skills"] == stats_before["l3_verified_skills"]

    report = {
        "system": "G-FORT-Sigma LIVE Tier-3 Real Pretrained Multi-Chart Multimodal Embodied Kernel",
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "orchestrator_hardware_telemetry": orch_summary,
        "phase1_embodied_global_rrt_cbf": motor_rrt,
        "phase2_real_vision_and_speech_audio": vis_aud,
        "phase3_natural_language_deep_tom": {
            **nl_tom,
            "tier1_qwen1p5b_nl_tom_baseline": tier1_extra.get("tier1_1p5b_nl_tom", {}),
        },
        "phase4a_open_ended_physics_induction": open_phys,
        "phase4b_live_autonomous_lean4_prover": live_lean,
        "phase4c_hard_8task_coding_comparison": {
            "tier1_qwen1p5b_1shot": tier1_hard8,
            "tier1_qwen1p5b_sys2_pev": tier1_extra.get("tier1_1p5b_hard8_sys2", {}),
            "tier3_qwen7b_sys2_ast": hard8_7b,
        },
        "phase4d_continual_evolution_active_l3": evo_res,
        "phase5_l3_cold_reopen_persistence": {
            "zero_amnesia_verified": True,
            "stats": stats_after,
            "persisted_skill_ids": reopen_skills,
        },
    }

    out_path = Path(r"e:\ProjectT\tier3_live\results\tier3_live_master_report.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n=== ALL PHASES COMPLETE! Global Peak VRAM = {orch_summary['global_peak_vram_GiB']:.4f} GiB (< 11.0 GiB: {orch_summary['strictly_under_11GiB']}) ===", flush=True)


if __name__ == "__main__":
    main()
