#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
G-FORT-Sigma Milestone Q-Patch (`P0-M1` Closure):
Re-executes Phase Q2 using the exact audited Milestone Q Cross-Lab VLM consensus plans
(`{4, 2}` and `{4, 1}`) with ZERO `table_z_m` reads anywhere in the controller (`jz_trans`
derived strictly from pure-RGB `vis_pick["z_top_vis"]` / `vis_base["z_top_vis"]`).
"""
from __future__ import annotations
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(r"e:\ProjectT")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tier3_live.embodied_3d_visheight_textured_cbf import (
    VISHEIGHT_Q2_TASKS,
    execute_visheight_textured_cbf,
    render_q2_pre_scan,
)


def main():
    q_rep = json.loads((ROOT / "tier3_live" / "results" / "tier3_milestone_q_sublemma_visheight_physics_report.json").read_text(encoding="utf-8"))
    q2_orig = {d["task_id"]: d for d in q_rep["phase_q2_visheight_textured_cbf_3d"]["details"]}

    q2_dir = ROOT / "tier3_live" / "scenes_q2_visheight_textured"
    # Clean Audit #17 P2-1 stale PNGs
    for stale in ("q2_01_tall_78mm_cubes_stack_red_on_yellow_textured_cbf_som.png", "q2_02_small_50mm_cubes_stack_green_on_blue_textured_cbf_som.png"):
        (q2_dir / stale).unlink(missing_ok=True)

    results = []
    hard_ok = nocbf_ok = full_ok = 0
    for idx, qt in enumerate(VISHEIGHT_Q2_TASKS):
        tid = qt["task_id"]
        som_png = q2_dir / f"{tid}_som.png"
        cands, rtop, rside = render_q2_pre_scan(qt, som_png)
        votes = q2_orig[tid]["vlm_votes"]
        plan = votes["qwen4_35b"]["plan"]
        assert plan == votes["gemma4_26b"]["plan"]

        ablations = {}
        for mname, vh, cbf in [
            ("hardcoded_z_with_cbf", False, True),
            ("visheight_nocbf", True, False),
            ("visheight_textured_cbf", True, True),
        ]:
            mp4_p = q2_dir / f"{tid}_{mname}_vlm.mp4"
            res = execute_visheight_textured_cbf(
                qt, plan["pick_id"], plan["base_id"],
                cands, rtop, rside,
                use_visual_height=vh, use_textured_rgb_cbf=cbf,
                mass_scale=2.5, grav_scale=2.0, seed=8200 + idx,
                mp4_path=mp4_p,
            )
            ablations[mname] = res
            print(
                f"  [Q2-Patch] {tid[:34]} | {mname:22s} | ok={res['full_mission_success']} "
                f"| stk={res['stack_ok']}(xy={res['stack_xy_err_mm']} dz={res['stack_dz_mm']}/{res['expected_dz_mm']}) "
                f"| vh_err={res['vis_height_err_mm']}mm | haz={res['hazard_contact_steps']} "
                f"| geom_clr={res['exact_min_geom_clearance_mm']}mm | cbf={res['cbf_interventions']} | rmse={res['vis_haz_track_rmse_mm']}mm",
                flush=True,
            )

        hard_ok += int(ablations["hardcoded_z_with_cbf"]["full_mission_success"])
        nocbf_ok += int(ablations["visheight_nocbf"]["full_mission_success"])
        full_ok += int(ablations["visheight_textured_cbf"]["full_mission_success"])
        results.append({
            "task_id": tid, "cube_size_mm": round(2000.0 * qt["cube_half_m"], 1),
            "table_z_m": qt["table_z_m"], "som_png": str(som_png),
            "vlm_votes": votes, "cross_lab_vlm_consensus": True, "ablations": ablations,
        })

    out = {
        "system": "G-FORT-Sigma Milestone Q2-Patch (Audit #17 P0-M1 Closed: 100% Pure-RGB jz_trans, ZERO table_z_m in Controller)",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "zero_table_z_in_controller": True,
        "ablation_hardcoded_z_with_cbf_success": f"{hard_ok}/2",
        "ablation_visheight_nocbf_success": f"{nocbf_ok}/2",
        "full_visheight_textured_cbf_success": f"{full_ok}/2",
        "details": results,
    }
    out_p = ROOT / "tier3_live" / "results" / "tier3_milestone_q2_patched_ablation.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n=== Q2-PATCH COMPLETE -> {out_p} | HardcodedZ={hard_ok}/2 -> VisHeightNoCBF={nocbf_ok}/2 -> Full={full_ok}/2 ===", flush=True)


if __name__ == "__main__":
    main()
