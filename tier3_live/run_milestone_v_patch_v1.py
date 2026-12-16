#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
G-FORT-Sigma Milestone V1-Patch:
Fixes `wave == 15` (`PARK_FOR_RESCAN`) Inter-Arm CBF Blindspot Caught by Video Inspection
=========================================================================================
Uses the EXACT persisted VLM consensus plan from `tier3_milestone_v_pure_rgb_interarm_inssort_3dnonsep_report.json`
(`v1_01_crossing_4cubes_pure_rgb_interarm`: Gemma-4-26B == Qwen4-35B, `fb=False`) and re-runs
the 3-way MuJoCo 4.1.0 ablation with `cbf_active_during_park=True` so the 100% decentralized
pure-RGB inter-arm CBF stays active while both grippers physically fly off-camera for live mid-rescan!
"""

from __future__ import annotations
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(r"e:\ProjectT")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tier3_live.embodied_3d_pure_rgb_interarm_cbf import (
    V1_PURE_RGB_INTERARM_SCENES,
    execute_v1_pure_rgb_interarm_tidy,
    render_v1_pre_scan,
)


def main():
    main_rep = json.loads((ROOT / "tier3_live" / "results" / "tier3_milestone_v_pure_rgb_interarm_inssort_3dnonsep_report.json").read_text(encoding="utf-8"))
    sc = V1_PURE_RGB_INTERARM_SCENES[0]
    sid = sc["scene_id"]
    sc_rep = main_rep["phase_v1_decentralized_pure_rgb_interarm"]["scenes"][0]
    assert sc_rep["scene_id"] == sid and sc_rep["cross_lab_semantic_consensus"] is True

    # Exact persisted cross-lab consensus plan (Gemma-4 == Qwen4)
    plan = sc_rep["vlm_votes"]["gemma4_26b"]["plan"]
    l_pairs = [tuple(x) for x in plan["left_gripper"]]
    r_pairs = [tuple(x) for x in plan["right_gripper"]]

    out_dir = ROOT / "tier3_live" / "scenes_v1_pure_rgb_interarm"
    cands = render_v1_pre_scan(sc, out_dir / f"{sid}_som.png")

    ablation = {}
    for mname, rescan, use_cbf in [
        ("open_loop_no_cbf", False, False),
        ("rescan_no_cbf", True, False),
        ("full_pure_rgb_interarm_cbf", True, True),
    ]:
        res = execute_v1_pure_rgb_interarm_tidy(
            sc, cands, l_pairs, r_pairs,
            closed_loop_rescan=rescan,
            use_pure_rgb_interarm_cbf=use_cbf,
            cbf_active_during_park=use_cbf,
            seed=10200,
            mp4_path=out_dir / f"{sid}_{mname}_vlm_patched.mp4",
        )
        ablation[mname] = res
        print(
            f"[V1-Patch | {mname:26s}] ok={res['mission_success']} cubes={res['cubes_placed_correctly']} "
            f"arm_con={res['arm_conflict_steps']} unass={res['unassigned_cube_contact_steps']} "
            f"clr={res['exact_min_arm_clearance_mm']}mm vis_rmse=({res['vis_arm1_rmse_mm']},{res['vis_arm2_rmse_mm']})mm "
            f"cbf=({res['cbf_interventions_arm1']},{res['cbf_interventions_arm2']}) rescan={res['mid_rescan_loc_errs_mm']} steps={res['steps_executed']}",
            flush=True,
        )

    patch_rep = {
        "patch": "Milestone_V1_ParkCBF_Patch",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "scene_id": sid,
        "exact_persisted_vlm_consensus_plan": plan,
        "cbf_active_during_park": True,
        "zero_cross_arm_encoder_sharing": True,
        "zero_state_teleport_mid_rescan": True,
        "ablation": ablation,
    }
    out_p = ROOT / "tier3_live" / "results" / "tier3_milestone_v1_patched_pure_rgb_interarm.json"
    out_p.write_text(json.dumps(patch_rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved: {out_p}", flush=True)


if __name__ == "__main__":
    main()
