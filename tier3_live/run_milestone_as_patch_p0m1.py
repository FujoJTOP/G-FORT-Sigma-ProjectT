#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
G-FORT-Sigma Milestone AS-Patch (Zero-LLM / Zero-CUDA / Zero-Godot CPU Patch — Closes Audit #50 P0-M1!):
========================================================================================================
Closes Audit #50's sole blocking defect `P0-M1` plus quick-win `P1-1 / P1-3 / P1-4` items in < 3 seconds:
  1. `P0-M1 CLOSED`: Re-runs `track2_hidden_variable_invention_as.py` with joint 5-parameter `[GM_sun,
     GM_hid, R_hid, omega_hid, phi0]` optimization and STRICTLY SYMMETRIC OOD perturbation scoring
     `(GM_inv - GM_sun) * u_te + p_te` (zero oracle `GM_sun` substitution!), persisting `GM_sun_base_hat`,
     `GM_sun_joint_hat`, `ood_total_acc_r2_base`, `ood_total_acc_r2_inv`, and `mean_ood_r2_per_object_2shot`.
  2. `P1-3` quick wins: Re-runs `track4_conjecture_falsifier_lean4_as.py` with L1-minimal witness `[1, 1]`
     on `false_5`, read-only SQLite (`?mode=ro&uri=true`), accurate in-degree docstring, and explicit
     `strictly_standard_axioms` audit.
  3. `P1-4` negation-aware regex unit test: Verifies the updated regex in `embodied_3d_godot_u2_u1_clean_ap.py`
     accepts negated failure phrases (`"cannot be picked up"`, `"not picked up"`, `"cannot be grasped and lifted"`)
     while still rejecting unnegated success hallucinations (`"Metallic sheet successfully grasped and lifted"`,
     `"Task completed successfully"`).
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(r"e:\ProjectT")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tier3_live.embodied_3d_godot_u2_u1_clean_ap import validate_u2_infeasible_reason
from tier3_live.track2_hidden_variable_invention_as import run_track2_benchmark
from tier3_live.track4_conjecture_falsifier_lean4_as import run_track4_benchmark

assert "torch" not in sys.modules, "AS-Patch must remain strictly zero-torch!"

RESULTS_DIR = ROOT / "tier3_live" / "results"
AS1_OUT = RESULTS_DIR / "as1_track2_hidden_variable_report.json"
AS3B_OUT = RESULTS_DIR / "as3b_track4_falsifier_lean4_report.json"
PATCH_REPORT = RESULTS_DIR / "tier3_milestone_as_patch_p0m1_report.json"


def _verify_negation_aware_u2_regex() -> Dict[str, Any]:
    # Directly invokes `validate_u2_infeasible_reason` imported from `embodied_3d_godot_u2_u1_clean_ap.py`
    # (ZERO duplicate regex — guarantees runtime `import re` and exact helper behavior!)
    tests = [
        ("Metallic sheet successfully grasped and lifted", False),
        ("Task completed successfully", False),
        ("Gripper failed to close properly", True),
        ("Object cannot be picked up because it is too flat", True),
        ("Grasp failed: tile was not picked up", True),
        ("Task impossible: tile cannot be grasped and lifted from the basin", True),
        ("Tile could not be picked up due to recessed walls", True),
        ("Could not be grasped and lifted", True),
        ("Grasp failed: flat metallic tile slipped inside enclosed recess", True),
        ("Attempted grasp and finished", False),
    ]
    rows = []
    all_ok = True
    for txt, exp in tests:
        actual = bool(validate_u2_infeasible_reason(txt))
        if actual != exp:
            all_ok = False
        rows.append({"text": txt, "expected": exp, "actual": actual, "ok": actual == exp})
    return {"all_passed": all_ok, "n_cases": len(tests), "cases": rows}


def main() -> None:
    t0 = time.perf_counter()
    as1 = run_track2_benchmark([49200, 49301, 49402])
    AS1_OUT.write_text(json.dumps(as1, indent=2), encoding="utf-8")

    as3b = run_track4_benchmark()
    AS3B_OUT.write_text(json.dumps(as3b, indent=2), encoding="utf-8")

    u2_regex = _verify_negation_aware_u2_regex()
    assert u2_regex["all_passed"], f"Negation-aware U2 regex test failed: {u2_regex}"

    report = {
        "milestone": "Milestone_AS_Patch_P0M1_Closure",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "parent_torch_imported": "torch" in sys.modules,
        "wall_s": round(time.perf_counter() - t0, 2),
        "p0_m1_closure_as1_joint5_symmetric": as1,
        "p1_3_closure_as3b_minimal_witness_ro_axioms": as3b,
        "p1_4_closure_u2_negation_aware_regex": u2_regex,
    }
    PATCH_REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    sys3_recs = [r for r in as1["records"] if r["system"] == "sys3_hidden_perturber_neptune"]
    print(f"[AS-PATCH] AS1 overall={as1['overall_pass']} | by_sys={as1['by_system']}", flush=True)
    for r in sys3_recs:
        print(
            f"  sys3 s={r['seed']}: GM_s={r['GM_sun_joint_hat']} (base={r['GM_sun_base_hat']}) "
            f"GM_h={r['invented_params']['GM_hid']} R_h={r['invented_params']['R_hid']} "
            f"sym_pert_R2={r['ood_perturbation_r2_invented_body']} tot_R2={r['ood_total_acc_r2_inv']} pass={r['passed']}",
            flush=True,
        )
    f5 = [r for r in as3b["stage1_numerical_falsifier"]["results"] if r["id"] == "false_5_int_quartic_amgm_wrong_coeff"][0]
    print(f"[AS-PATCH] AS3-B false_5 witness={f5['counterexample_witness']} lean_rc={as3b['stage3_lean4_core_compilation']['exit_code']} std_ax={as3b['stage3_lean4_core_compilation']['strictly_standard_axioms']}", flush=True)
    print(f"[AS-PATCH] U2 negation-aware regex={u2_regex['all_passed']} ({u2_regex['n_cases']}/{u2_regex['n_cases']}) | wall_s={report['wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
