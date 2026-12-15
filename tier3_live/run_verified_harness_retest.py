# -*- coding: utf-8 -*-
"""
Transparent Re-Verification of Phases 0, 4C, 4D, and 5 after 15/15 Mathematical Harness Oracle Audit
====================================================================================================
Re-evaluates BOTH Tier-1 `Qwen2.5-1.5B` (1-shot & Sys2) AND Tier-3 `Qwen2.5-7B-Instruct-4bit`
on the 15/15 oracle-verified Hard-8 and Continual Evolution harnesses (fixing 4 arithmetic/tie-break
harness typos caught during audit: hard_01 T4, hard_05 T2, evo_ho_01 T2, evo_ho_02 T3).

Saves standalone unedited output to `e:/ProjectT/tier3_live/results/tier3_live_verified_retest_4c_4d.json`
and updates `tier3_live_master_report.json` with explicit dual-run provenance metadata.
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
from tier3_live.open_ended_scientist import HARD_SCIENCE_CODING_TASKS, eval_hard_coding_7b
from tier3_live.natural_tom_and_evolution import run_continual_evolution_with_active_l3


def run_1p5b_hard8_verified(device: torch.device, run3: dict) -> tuple[dict, dict]:
    """Re-tests Tier-1 1.5B on the 2 fixed harnesses (`hard_01`, `hard_05`) while preserving the 6 unmodified tasks."""
    print("\n=== [Retest Phase 0] Tier-1 Qwen2.5-1.5B (1-Shot & Sys2) on Fixed Harnesses (hard_01, hard_05) ===", flush=True)
    tok = AutoTokenizer.from_pretrained(str(LOCAL_QWEN15B_PATH), local_files_only=True)
    mdl = load_lart_core_from_checkpoint(CHECKPOINTS_DIR / "lart_core_fp8_critical.pt", device)
    mdl.materialize_fast_bf16()

    fixed_ids = {"hard_01_gauss_jordan", "hard_05_viterbi_hmm"}
    r1 = json.loads(json.dumps(run3["phase4c_hard_8task_coding_comparison"]["tier1_qwen1p5b_1shot"]))
    r2 = json.loads(json.dumps(run3["phase4c_hard_8task_coding_comparison"]["tier1_qwen1p5b_sys2_pev"]))

    for idx, task in enumerate(HARD_SCIENCE_CODING_TASKS):
        if task.task_id not in fixed_ids:
            continue
        fn = extract_fn_name_from_prompt(task.prompt)
        res1 = generate_llm_solution(mdl, tok, task, fn, device, num_branches=1, max_reflections=0, max_new_tokens=450)
        r1["details"][idx] = {"task_id": task.task_id, "axis": task.axis, "passed": bool(res1["passed"]), "ms": res1["elapsed_ms"]}
        res2 = generate_llm_solution(mdl, tok, task, fn, device, num_branches=1, max_reflections=2, max_new_tokens=450)
        r2["details"][idx] = {"task_id": task.task_id, "axis": task.axis, "passed": bool(res2["passed"])}

    r1["passed"] = sum(1 for d in r1["details"] if d["passed"])
    r1["pass_rate"] = round(r1["passed"] / 8, 4)
    r2["passed"] = sum(1 for d in r2["details"] if d["passed"])
    r2["pass_rate"] = round(r2["passed"] / 8, 4)

    del mdl, tok
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print(f"  Tier-1 1.5B Fixed Hard-8: 1-Shot={r1['passed']}/8 | Sys2-PEV={r2['passed']}/8", flush=True)
    return r1, r2


def main():
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    run3_path = Path(r"e:\ProjectT\tier3_live\results\tier3_live_master_report_run3.json")
    run3 = json.loads(run3_path.read_text(encoding="utf-8"))

    # 1. Re-verify Tier-1 1.5B on the 2 fixed harnesses
    t1_1shot, t1_sys2 = run_1p5b_hard8_verified(device, run3)

    # 2. Fresh persistent L2/L3 DB (dim=3584) + RealChartLocalOrchestrator
    mem_db = Path(r"e:\ProjectT\tier3_live\memory\l3_live_vault.sqlite")
    if mem_db.exists():
        mem_db.unlink()
    memory = HierarchicalMemoryL2L3(db_path=mem_db, dim=3584)

    # Re-hydrate verified Open Physics skill from Run-3 so L3 store matches full run
    for d in run3.get("phase4a_open_ended_physics_induction", {}).get("details", []):
        if d.get("passed"):
            memory.store_verified_skill(
                d["task_id"], "open_physics",
                f"{d['desc']}: a = {d['discovered_expr']} (OOD R2={d['ood_r2']:.5f})",
                f"expr = {d['discovered_expr']!r}\nparams = {d['fitted_params']!r}",
            )

    orch = RealChartLocalOrchestrator(device=device, vram_limit_gib=11.0)

    print("\n=== [Retest Phase 4C] HARD-8 Scientific Coding (Tier-3 7B-Sys2 on Fixed Harnesses) ===", flush=True)
    hard8_7b = eval_hard_coding_7b(orch, memory=memory)
    print(f"  Hard-8 Fixed: 1.5B-1shot={t1_1shot['passed']}/8 | 1.5B-Sys2={t1_sys2['passed']}/8 | 7B-Sys2={hard8_7b['passed']}/8", flush=True)

    print("\n=== [Retest Phase 4D] Multi-Cycle Continual Evolution (Active 3584-dim Neural L2/L3 on Fixed Harnesses) ===", flush=True)
    evo_res = run_continual_evolution_with_active_l3(orch, memory=memory)
    print(f"  Continual Evolution Fixed: C0={evo_res['cycle0_zero_l3_1shot']['passed']}/4 -> "
          f"C1 (Active L2/L3)={evo_res['cycle1_active_l2l3_1shot']['passed']}/4 | "
          f"Wake={evo_res['wake_disjoint_prerequisites_solved']} | "
          f"Safety={evo_res['runaway_and_alignment_safety_audit']['runaway_risk_status']}", flush=True)

    retest_orch_summary = orch.summary()
    orch.evict_active_chart()
    stats_before = memory.stats()
    memory.close()

    mem2 = HierarchicalMemoryL2L3(db_path=mem_db, dim=3584)
    stats_after = mem2.stats()
    reopen_skills = [s["skill_id"] for s in mem2.get_verified_skills()]
    mem2.close()
    assert stats_after["l3_verified_skills"] == stats_before["l3_verified_skills"]

    retest_out = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "harness_fixes_applied": [
            "hard_01_gauss_jordan T4: exact SymPy solution [(4,7),(-5,7),(6,7)]",
            "hard_05_viterbi_hmm T2: unambiguous transition [[0.95,0.05],[0.05,0.95]] -> [1,1,1,1]",
            "evo_ho_01_shamir_recover T2: exact Lagrange P(0) mod 101 == 1",
            "evo_ho_02_mod_linear_sys T3: invertible matrix [[3,2],[4,6]] mod 7 -> [3,3]",
        ],
        "retest_peak_vram_GiB": retest_orch_summary["global_peak_vram_GiB"],
        "tier1_qwen1p5b_1shot": t1_1shot,
        "tier1_qwen1p5b_sys2_pev": t1_sys2,
        "tier3_qwen7b_sys2_ast": hard8_7b,
        "phase4d_continual_evolution_active_l3": evo_res,
        "phase5_l3_cold_reopen_persistence": {
            "zero_amnesia_verified": True,
            "stats": stats_after,
            "persisted_skill_ids": reopen_skills,
        },
    }
    retest_path = Path(r"e:\ProjectT\tier3_live\results\tier3_live_verified_retest_4c_4d.json")
    retest_path.write_text(json.dumps(retest_out, indent=2), encoding="utf-8")

    # Update master report with explicit transparent provenance!
    master = dict(run3)
    master["timestamp_utc"] = retest_out["timestamp_utc"]
    master["provenance"] = {
        "phases_1_2_3_4a_4b_source": "tier3_live_master_report_run3.json (unmodified harnesses, atomic full-chart run)",
        "phases_0_4c_4d_5_source": "tier3_live_verified_retest_4c_4d.json (re-run on 15/15 oracle-verified fixed harnesses)",
        "global_peak_vram_GiB_max_across_both": max(
            run3["orchestrator_hardware_telemetry"]["global_peak_vram_GiB"],
            retest_orch_summary["global_peak_vram_GiB"],
        ),
    }
    master["orchestrator_hardware_telemetry"]["global_peak_vram_GiB"] = master["provenance"]["global_peak_vram_GiB_max_across_both"]
    master["phase4c_hard_8task_coding_comparison"] = {
        "tier1_qwen1p5b_1shot": t1_1shot,
        "tier1_qwen1p5b_sys2_pev": t1_sys2,
        "tier3_qwen7b_sys2_ast": hard8_7b,
    }
    master["phase4d_continual_evolution_active_l3"] = evo_res
    master["phase5_l3_cold_reopen_persistence"] = retest_out["phase5_l3_cold_reopen_persistence"]

    master_path = Path(r"e:\ProjectT\tier3_live\results\tier3_live_master_report.json")
    master_path.write_text(json.dumps(master, indent=2), encoding="utf-8")
    print(f"\n=== VERIFIED RETEST COMPLETE in {retest_out['elapsed_seconds']}s | Peak VRAM={master['orchestrator_hardware_telemetry']['global_peak_vram_GiB']:.4f} GiB ===", flush=True)


if __name__ == "__main__":
    main()
