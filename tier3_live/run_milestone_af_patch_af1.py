#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
G-FORT-Sigma Milestone AF1-Patch (Targeted CPU-Only Patch Closing Audit #32 P0-M1!):
=====================================================================================
Loads the EXACT persisted cross-lab VLM skill plans from
`tier3_milestone_af_gate12_drawer_push_treesort_lowram_report.json` (ZERO LLM rerun,
ZERO plan modification, ZERO `torch` import!) and executes the upgraded AF1 physics
verification suite in MuJoCo 4.1.0:
  1. 7-Point Per-Link Joint-Space Jacobian Audit vs `mujoco.mj_jac` (including `upper_arm_mid`).
  2. Full 4-Way Canonical Ablation (`top_grasp_only`, `no_cbf`, `full_no_probe [g=0.58]`, `full`).
  3. 2-Way Low-Friction Counterfactual Specificity Suite (`0.05 N / 0.20 damp` smooth drawer;
     `0.04 kg / 0.04` smooth puck) verifying `probe_physical_contact_steps > 0` and genuine
     regime switching strictly from physical contact displacement (ZERO F/T sensor!).
  4. 6 Extra Noise-Only Stress Seeds (`+101, +202, +303` on both scenes -> `8` combined `full` runs).
  5. Records 6 fresh 30fps `.mp4` videos (`full`, `full_no_probe`, `CF_LOW_FRIC` x 2 scenes)
     under `tier3_live/scenes_af1_patch/` for mandatory direct visual inspection.
"""

from __future__ import annotations
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List

import mujoco
import numpy as np

ROOT = Path(r"e:\ProjectT")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import tier3_live.embodied_3d_nonprehensile_drawer_active_probe as af1


def audit_7pt_jacobian() -> Dict[str, Any]:
    """Verify `_link_points_and_jacobian` across all 7 articulated link points vs exact `mujoco.mj_jac`."""
    sc = af1.AF1_SCENES[0]
    model = mujoco.MjModel.from_xml_string(af1.build_af1_mjcf(sc))
    data = mujoco.MjData(model)
    q0_off, v0_off = af1._af1_arm_offsets(model)
    q_test = np.array([0.28, 0.62, -1.25, 0.45, -0.35], dtype=np.float64)
    data.qpos[q0_off:q0_off + 5] = q_test
    mujoco.mj_forward(model, data)

    body_map = [
        ("g_lf", 0),           # p_ee (link_ee body at EE point)
        ("link_ee", 1),        # p_housing
        ("link_wrist", 2),     # p_wrist
        ("link_forearm", 3),   # p_forearm_lo
        ("link_forearm", 4),   # p_forearm_mid
        ("link_forearm", 5),   # p_elbow
        ("link_upper_arm", 6), # p_upper_arm_mid
    ]
    max_err = 0.0
    per_pt = {}
    for bname, idx in body_map:
        pt, J_fd = af1._link_points_and_jacobian(q_test, idx)
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname)
        jacp = np.zeros((3, model.nv), dtype=np.float64)
        jacr = np.zeros((3, model.nv), dtype=np.float64)
        mujoco.mj_jac(model, data, jacp, jacr, pt, bid)
        J_mj = jacp[:, v0_off:v0_off + 5]
        err = float(np.max(np.abs(J_fd - J_mj)))
        max_err = max(max_err, err)
        per_pt[f"pt{idx}_{bname}"] = round(err, 7)
    return {
        "n_points": 7,
        "max_abs_err_vs_mj_jac": round(max_err, 7),
        "per_point_max_err": per_pt,
        "verified": bool(max_err < 1e-4),
    }


def main() -> None:
    t0 = time.time()
    assert "torch" not in sys.modules, "Zero-torch parent violated at startup!"

    base_report_path = ROOT / "tier3_live" / "results" / "tier3_milestone_af_gate12_drawer_push_treesort_lowram_report.json"
    base_report = json.loads(base_report_path.read_text(encoding="utf-8"))
    vlm_scenes = base_report["phase_af1_gate12_nonprehensile_drawer_probe"]["scenes"]

    out_dir = ROOT / "tier3_live" / "scenes_af1_patch"
    out_dir.mkdir(parents=True, exist_ok=True)

    jac_audit = audit_7pt_jacobian()
    print(f"[JAC-7PT] verified={jac_audit['verified']} max_err={jac_audit['max_abs_err_vs_mj_jac']}", flush=True)

    pre_scans: Dict[str, Any] = {}
    plans: Dict[str, Dict[str, Any]] = {}
    tasks = []
    for idx, sc in enumerate(af1.AF1_SCENES):
        sid = sc["scene_id"]
        som_path = out_dir / f"{sid}_som.png"
        blobs, tex_aud = af1.render_af1_pre_scan(sc, som_path)
        pre_scans[sid] = {
            "blobs": blobs,
            "top_clipped_255_pct": tex_aud["cam_top_table"]["clipped_255_pct"],
            "som_png": str(som_path),
        }
        # Strictly reuse the EXACT persisted cross-lab consensus VLM plan from Milestone AF main run!
        vlm_entry = next(v for v in vlm_scenes if v["scene_id"] == sid)
        p_gem = vlm_entry["vlm_votes"]["gemma4"]["plan"]
        p_qwn = vlm_entry["vlm_votes"]["qwen4"]["plan"]
        assert p_gem == p_qwn and vlm_entry["vlm_semantic_consensus"], f"VLM consensus mismatch on {sid}"
        plan = dict(p_qwn)
        plans[sid] = plan
        print(f"[{sid}] persisted VLM plan={plan} | blobs={[(b['id'], b['color'], b['est_xy']) for b in blobs]}", flush=True)

        # 4-way canonical ablation (record MP4s for full_no_probe and full!)
        for mode in ("top_grasp_only", "no_cbf", "full_no_probe", "full"):
            mp4 = str(out_dir / f"{sid}_{mode}.mp4") if mode in ("full_no_probe", "full") else None
            tasks.append((sid, mode, 22600 + idx, (sc, blobs, plan, mode, 22600 + idx, mp4)))

        # Low-friction counterfactual (record MP4!)
        if sc["task_kind"] == "articulated_drawer_pull":
            sc_cf = dict(sc, drawer_frictionloss=0.05, drawer_damping=0.20)
        else:
            sc_cf = dict(sc, puck_mass_kg=0.04, puck_friction=0.04)
        mp4_cf = str(out_dir / f"{sid}_cf_low_friction.mp4")
        tasks.append((sid, "cf_low_friction", 22600 + idx, (sc_cf, blobs, plan, "full", 22600 + idx, mp4_cf)))

        # 3 extra noise-only stress seeds per scene (+101, +202, +303)
        for ds in (101, 202, 303):
            tasks.append((sid, f"full_seed+{ds}", 22600 + idx + ds, (sc, blobs, plan, "full", 22600 + idx + ds, None)))

    results_by_key: Dict[str, Dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=3) as ex:
        futs = [(sid, tag, seed, ex.submit(af1._af1_worker, arg)) for sid, tag, seed, arg in tasks]
        for sid, tag, seed, fut in futs:
            r = fut.result()
            r["run_tag"] = tag
            r["seed"] = seed
            key = f"{sid}::{tag}"
            results_by_key[key] = r
            pa = r["active_probe_audit"]
            tm = r["task_metric"]
            val = f"open={tm['drawer_open_mm']:6.1f}mm" if "drawer_open_mm" in tm else f"perr={tm['puck_final_err_mm']:5.1f}mm"
            print(
                f"  {sid[:6]} {tag:16s} ok={str(r['success']):5s} tok={str(r['task_ok']):5s} {val} "
                f"haz={r['hazard_contact_steps']:3d} jhit={r['joint_limit_hit_steps']:2d} tbl={r['table_link_contact_steps']:2d} "
                f"clr={r['exact_min_wholebody_link_hazard_clearance_mm']:+6.2f}mm "
                f"pc={pa['probe_physical_contact_steps']:3d} pre={pa['probe_pre_gt_mm']:6.1f} "
                f"gt_d={pa['probe_gt_disp_mm']:5.1f} vis_d={pa['probe_disp_mm']:5.1f} "
                f"cls={pa['inferred_resistance_regime']:24s} g={pa['adapted_gain_scale']:.2f}",
                flush=True,
            )

    # Aggregate summaries
    sids = [sc["scene_id"] for sc in af1.AF1_SCENES]
    ablation_summary = {}
    for mode in ("top_grasp_only", "no_cbf", "full_no_probe", "full"):
        ablation_summary[mode] = sum(1 for sid in sids if results_by_key[f"{sid}::{mode}"]["success"])

    cf_checks = {}
    for sid in sids:
        r_hi = results_by_key[f"{sid}::full"]["active_probe_audit"]
        r_lo = results_by_key[f"{sid}::cf_low_friction"]["active_probe_audit"]
        expected_lo = "LOW_FRICTION_DRAWER" if "drawer" in sid else "SMOOTH_SLIDING_PUCK"
        expected_hi = "HIGH_STICTION_DRAWER" if "drawer" in sid else "HIGH_FRICTION_HEAVY_PUCK"
        cf_checks[sid] = {
            "heavy_regime": r_hi["inferred_resistance_regime"],
            "heavy_gain": r_hi["adapted_gain_scale"],
            "heavy_probe_contacts": r_hi["probe_physical_contact_steps"],
            "heavy_probe_gt_disp_mm": r_hi["probe_gt_disp_mm"],
            "heavy_probe_vis_disp_mm": r_hi["probe_disp_mm"],
            "cf_regime": r_lo["inferred_resistance_regime"],
            "cf_gain": r_lo["adapted_gain_scale"],
            "cf_probe_contacts": r_lo["probe_physical_contact_steps"],
            "cf_probe_gt_disp_mm": r_lo["probe_gt_disp_mm"],
            "cf_probe_vis_disp_mm": r_lo["probe_disp_mm"],
            "cf_task_success": results_by_key[f"{sid}::cf_low_friction"]["success"],
            "specificity_passed": bool(
                r_hi["inferred_resistance_regime"] == expected_hi
                and r_lo["inferred_resistance_regime"] == expected_lo
                and r_hi["probe_physical_contact_steps"] > 0
                and r_lo["probe_physical_contact_steps"] > 0
                and r_lo["probe_gt_disp_mm"] > r_hi["probe_gt_disp_mm"]
                and r_hi["adapted_gain_scale"] > r_lo["adapted_gain_scale"]
            ),
        }

    full_all_8 = [results_by_key[f"{sid}::{tag}"] for sid in sids for tag in ("full", "full_seed+101", "full_seed+202", "full_seed+303")]
    cf_2 = [results_by_key[f"{sid}::cf_low_friction"] for sid in sids]
    no_probe_2 = [results_by_key[f"{sid}::full_no_probe"] for sid in sids]
    all_cbf_12 = full_all_8 + cf_2 + no_probe_2

    assert "torch" not in sys.modules, "Zero-torch parent violated at teardown!"
    report = {
        "milestone": "AF1-Patch (Targeted CPU-Only Active-Probe Specificity & Wide-Puck Push Fix)",
        "base_report_source": str(base_report_path),
        "parent_torch_imported": ("torch" in sys.modules),
        "elapsed_sec": round(time.time() - t0, 2),
        "jacobian_7pt_audit": jac_audit,
        "persisted_vlm_plans": plans,
        "pre_scans": pre_scans,
        "ablation_pass_counts": ablation_summary,
        "counterfactual_specificity": {
            "passed_count": sum(1 for v in cf_checks.values() if v["specificity_passed"]),
            "total": len(cf_checks),
            "per_scene": cf_checks,
        },
        "multiseed_full_summary": {
            "canonical_pass": f"{ablation_summary['full']}/2",
            "extra_noise_seeds_pass": f"{sum(1 for r in full_all_8 if r['run_tag'] != 'full' and r['success'])}/6",
            "combined_8_pass": f"{sum(1 for r in full_all_8 if r['success'])}/8",
            "all_12_cbf_zero_hazard_contacts": f"{sum(1 for r in all_cbf_12 if r['hazard_contact_steps'] == 0)}/12",
            "all_12_cbf_zero_joint_limit_hits": f"{sum(1 for r in all_cbf_12 if r['joint_limit_hit_steps'] == 0)}/12",
            "all_12_cbf_zero_table_contacts": f"{sum(1 for r in all_cbf_12 if r['table_link_contact_steps'] == 0)}/12",
        },
        "episodes": results_by_key,
    }
    out_json = ROOT / "tier3_live" / "results" / "tier3_milestone_af_patch_af1_report.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== AF1-PATCH SUMMARY ===", flush=True)
    print(json.dumps({
        "elapsed_sec": report["elapsed_sec"],
        "parent_torch_imported": report["parent_torch_imported"],
        "jacobian_7pt_verified": jac_audit["verified"],
        "ablation_pass_counts": ablation_summary,
        "cf_specificity": f"{report['counterfactual_specificity']['passed_count']}/2",
        "multiseed_full_summary": report["multiseed_full_summary"],
        "report_path": str(out_json),
    }, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
