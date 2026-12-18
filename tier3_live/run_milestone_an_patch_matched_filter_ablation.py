# -*- coding: utf-8 -*-
"""
Milestone AN-Patch (AN-R): Matched-Filter Zero-Confound Ablation Closing Audit #44 P0-M1, P1-1, P1-3, P1-6!
===========================================================================================================
Directly resolves Audit #44's sole blocking defect (`P0-M1`: asymmetric string-equality inner filter
branch in `run_an1_granular_spinal_episode`) plus `P1-1` (fair rate-limited AN1B legacy baseline),
`P1-3` (exact 1*dt alpha-beta prediction step), `P1-6` (exact pillar y=0.22 / true-mocap / inter-arm
500 Hz clearance gates & arm-table collision audit), and `P2-4/P2-5` (post-step dq_hist & honest POCS naming).

Runs:
  1. `P0-M1` Zero-Confound Proof: `LEGACY` vs `LEGACY + " "` under BOTH `first_order` and `second_order`
     inner filters — asserts 100% bit-for-bit identical telemetry (`diffs == []`).
  2. `AN1A` Full 2x2 Matched-Filter 3-Seed Ablation across `{44200, 44301, 44402}`:
     - Matched `first_order` (`LEGACY` vs `ANALYTIC`),
     - Matched `second_order` (`LEGACY` vs `ANALYTIC`),
     - Full-stack (`LEGACY[first_order]` vs `ANALYTIC[second_order]`),
     - Plus `NO-CBF` ablation (`seed=44200`),
     - Evaluating smoothness & task parity transparently on ALL 3 pre-registered seeds.
  3. `AN1B` Enclosed Spring-Lid Mobile Bimanual Full Ablation across `{44200, 44301, 44402}`:
     - `legacy_am_twitch` (exact un-rate-limited AM1 baseline),
     - `legacy_am_twitch_ratelimited` (fair 0.45 m/s rate-limited legacy baseline),
     - `no_cbf`,
     - `smooth_c1_qpcbf` (all 3 pre-registered seeds, 500 Hz all-link & arm-table audits).

Supports `--headless` for fast physics verification and default live Godot 4.7.2 Vulkan Forward+ PBR mode.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tier3_live.atlas_v3_orchestrator import query_system_ram_gib
from tier3_live.embodied_3d_mobile_bimanual_granular_am import AM_GODOT_PROJECT_DIR
from tier3_live.embodied_3d_smooth_qpcbf_selfopt_an import (
    ANALYTIC_SMOOTH_QPCBF_SPINAL_CODE,
    AN_PRE_REGISTERED_SEEDS,
    LEGACY_AM2_TWITCHY_SPINAL_CODE,
    run_an1_bimanual_smooth_qpcbf_episode,
    run_an1_granular_spinal_episode,
)
from tier3_live.godot_bridge.godot4_dual_kernel_client import GodotDualKernelClient, query_nvidia_vram_gib

assert "torch" not in sys.modules, "Zero-torch parent invariant violated!"

SCENES_DIR = ROOT / "tier3_live" / "scenes_an_patch_matched_ablation"
REPORT_PATH = ROOT / "tier3_live" / "results" / "tier3_milestone_an_patch_matched_ablation_report.json"


def _pct_drop(base_val: Optional[float], new_val: Optional[float]) -> Optional[float]:
    if base_val is None or new_val is None or base_val <= 1e-9:
        return None
    return round(100.0 * (base_val - new_val) / base_val, 2)


def _eval_smooth_comparison(base_res: Dict[str, Any], cand_res: Dict[str, Any]) -> Dict[str, Any]:
    bs = base_res["smoothness"]
    cs = cand_res["smoothness"]
    raw_drop = _pct_drop(bs.get("dq_jerk_rms_rad_s3"), cs.get("dq_jerk_rms_rad_s3"))
    vis_drop = _pct_drop(bs.get("vis30hz_dq_jerk_rms_rad_s3"), cs.get("vis30hz_dq_jerk_rms_rad_s3"))
    qref_drop = _pct_drop(bs.get("qref_jerk_rms_rad_s3"), cs.get("qref_jerk_rms_rad_s3"))
    tog = float(cs.get("cbf_toggle_rate_hz", 99.0))
    jmp = int(cs.get("ref_step_jumps_ge20mm", 99))
    toggle_ok = tog <= 0.50
    jumps_ok = jmp == 0
    qref_80_ok = (qref_drop is not None and qref_drop >= 80.0)
    vis_positive_ok = (vis_drop is not None and vis_drop > 0.0)
    task_ok = bool(cand_res.get("ok") and cand_res.get("pass"))
    return {
        "task_and_safety_pass": task_ok,
        "gate_an_smooth_qref80_pass": bool(task_ok and toggle_ok and jumps_ok and qref_80_ok),
        "raw_500hz_jerk_drop_pct": raw_drop,
        "vis30hz_jerk_drop_pct": vis_drop,
        "qref_jerk_drop_pct": qref_drop,
        "vis30hz_improved": vis_positive_ok,
        "cbf_toggle_rate_hz": round(tog, 4),
        "toggle_le_05hz": toggle_ok,
        "ref_step_jumps_ge20mm": jmp,
        "jumps_eq_0": jumps_ok,
        "qref_ge_80pct_drop": qref_80_ok,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--headless", action="store_true", help="Physics-only verification without Godot rendering.")
    args = parser.parse_args()

    assert "torch" not in sys.modules
    t0 = time.perf_counter()

    if not args.headless:
        SCENES_DIR.mkdir(parents=True, exist_ok=True)
        for old_f in SCENES_DIR.glob("*"):
            if old_f.is_file():
                old_f.unlink()
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    vram_start = query_nvidia_vram_gib()
    ram_start = round(float(query_system_ram_gib()[0]), 3)

    print("=" * 94)
    print(f"MILESTONE AN-PATCH (AN-R) — MATCHED-FILTER ZERO-CONFOUND ABLATION (headless={args.headless})")
    print("=" * 94, flush=True)

    # 1. Zero-Confound Proof (P0-M1 closure): LEGACY vs LEGACY + " " must be 100% bit-for-bit identical!
    zero_confound_proof: Dict[str, Any] = {}
    for flt in ("first_order", "second_order"):
        r_a = run_an1_granular_spinal_episode(
            None, spinal_code=LEGACY_AM2_TWITCHY_SPINAL_CODE, inner_qref_filter=flt, seed=AN_PRE_REGISTERED_SEEDS[0]
        )
        r_b = run_an1_granular_spinal_episode(
            None, spinal_code=LEGACY_AM2_TWITCHY_SPINAL_CODE + " ", inner_qref_filter=flt, seed=AN_PRE_REGISTERED_SEEDS[0]
        )
        chk_keys = ("pass", "boxes_elevated_on_tray_z218", "haz_steps", "tbl_steps", "jhit_steps", "min_clr_mm", "smoothness")
        diffs = [k for k in chk_keys if r_a[k] != r_b[k]]
        assert not diffs, f"P0-M1 confound STILL present under {flt}: diffs={diffs}"
        zero_confound_proof[flt] = {
            "bit_for_bit_identical": (len(diffs) == 0),
            "diffs": diffs,
            "legacy_qref_jerk": r_a["smoothness"]["qref_jerk_rms_rad_s3"],
            "legacy_space_qref_jerk": r_b["smoothness"]["qref_jerk_rms_rad_s3"],
            "legacy_vis30hz_jerk": r_a["smoothness"]["vis30hz_dq_jerk_rms_rad_s3"],
            "legacy_raw500hz_jerk": r_a["smoothness"]["dq_jerk_rms_rad_s3"],
            "legacy_toggle_hz": r_a["smoothness"]["cbf_toggle_rate_hz"],
            "boxes_elevated": r_a["boxes_elevated_on_tray_z218"],
        }
        print(
            f"[P0-M1-PROOF flt={flt:12s}] bit_for_bit_identical=True diffs=[] "
            f"box={r_a['boxes_elevated_on_tray_z218']}/12 qrJ={r_a['smoothness']['qref_jerk_rms_rad_s3']} "
            f"visJ={r_a['smoothness']['vis30hz_dq_jerk_rms_rad_s3']} tog={r_a['smoothness']['cbf_toggle_rate_hz']}Hz",
            flush=True,
        )

    def _run_suite(gd: Optional[GodotDualKernelClient]) -> Dict[str, Any]:
        # 2. AN1A 2x2 Matched-Filter 3-Seed Ablation
        an1a_leg: Dict[str, List[Dict[str, Any]]] = {"first_order": [], "second_order": []}
        an1a_ana: Dict[str, List[Dict[str, Any]]] = {"first_order": [], "second_order": []}

        for flt in ("first_order", "second_order"):
            for idx_s, sd in enumerate(AN_PRE_REGISTERED_SEEDS):
                mp4_l = (SCENES_DIR / f"an1a_legacy_{flt}_s{sd}.mp4") if (gd is not None and idx_s == 0) else None
                mp4_a = (SCENES_DIR / f"an1a_analytic_{flt}_s{sd}.mp4") if (gd is not None and idx_s == 0) else None
                rl = run_an1_granular_spinal_episode(
                    gd, spinal_code=LEGACY_AM2_TWITCHY_SPINAL_CODE, inner_qref_filter=flt, seed=sd, mp4_path=mp4_l
                )
                ra = run_an1_granular_spinal_episode(
                    gd, spinal_code=ANALYTIC_SMOOTH_QPCBF_SPINAL_CODE, inner_qref_filter=flt, seed=sd, mp4_path=mp4_a
                )
                an1a_leg[flt].append(rl)
                an1a_ana[flt].append(ra)
                cmp_m = _eval_smooth_comparison(rl, ra)
                print(
                    f"[AN1A matched={flt:12s} sd={sd}] "
                    f"LEG(pass={rl['pass']},box={rl['boxes_elevated_on_tray_z218']}/12,qrJ={rl['smoothness']['qref_jerk_rms_rad_s3']},visJ={rl['smoothness']['vis30hz_dq_jerk_rms_rad_s3']},rawJ={rl['smoothness']['dq_jerk_rms_rad_s3']},tog={rl['smoothness']['cbf_toggle_rate_hz']}) -> "
                    f"ANA(pass={ra['pass']},box={ra['boxes_elevated_on_tray_z218']}/12,haz={ra['haz_steps']},clr={ra['min_clr_mm']}mm,"
                    f"qrJ={ra['smoothness']['qref_jerk_rms_rad_s3']}[{cmp_m['qref_jerk_drop_pct']}%],"
                    f"visJ={ra['smoothness']['vis30hz_dq_jerk_rms_rad_s3']}[{cmp_m['vis30hz_jerk_drop_pct']}%],"
                    f"rawJ={ra['smoothness']['dq_jerk_rms_rad_s3']}[{cmp_m['raw_500hz_jerk_drop_pct']}%],"
                    f"tog={ra['smoothness']['cbf_toggle_rate_hz']}Hz,gate={cmp_m['gate_an_smooth_qref80_pass']})",
                    flush=True,
                )

        an1a_nocbf = run_an1_granular_spinal_episode(
            gd, disable_spinal_cbf=True, inner_qref_filter="first_order", seed=AN_PRE_REGISTERED_SEEDS[0],
            mp4_path=(SCENES_DIR / "an1a_no_cbf_s44200.mp4") if gd is not None else None,
        )
        print(
            f"[AN1A NO-CBF sd=44200] pass={an1a_nocbf['pass']} box={an1a_nocbf['boxes_elevated_on_tray_z218']}/12 "
            f"haz={an1a_nocbf['haz_steps']} clr={an1a_nocbf['min_clr_mm']}mm",
            flush=True,
        )

        # Compute matched-filter & full-stack 3-seed gate tables
        matched_fo_gates = [_eval_smooth_comparison(an1a_leg["first_order"][i], an1a_ana["first_order"][i]) for i in range(3)]
        matched_so_gates = [_eval_smooth_comparison(an1a_leg["second_order"][i], an1a_ana["second_order"][i]) for i in range(3)]
        fullstack_gates = [_eval_smooth_comparison(an1a_leg["first_order"][i], an1a_ana["second_order"][i]) for i in range(3)]

        # 3. AN1B Enclosed Bimanual Full Fair-Baseline 3-Seed Ablation
        b_leg_raw = run_an1_bimanual_smooth_qpcbf_episode(
            gd, mode="legacy_am_twitch", seed=AN_PRE_REGISTERED_SEEDS[0],
            mp4_path=(SCENES_DIR / "an1b_legacy_raw_s44200.mp4") if gd is not None else None,
        )
        b_leg_rl = run_an1_bimanual_smooth_qpcbf_episode(
            gd, mode="legacy_am_twitch_ratelimited", seed=AN_PRE_REGISTERED_SEEDS[0],
            mp4_path=(SCENES_DIR / "an1b_legacy_ratelimited_s44200.mp4") if gd is not None else None,
        )
        b_nocbf = run_an1_bimanual_smooth_qpcbf_episode(
            gd, mode="no_cbf", seed=AN_PRE_REGISTERED_SEEDS[0],
            mp4_path=(SCENES_DIR / "an1b_no_cbf_s44200.mp4") if gd is not None else None,
        )
        b_smo_3: List[Dict[str, Any]] = []
        for idx_s, sd in enumerate(AN_PRE_REGISTERED_SEEDS):
            rb = run_an1_bimanual_smooth_qpcbf_episode(
                gd, mode="smooth_c1_qpcbf", seed=sd,
                mp4_path=(SCENES_DIR / f"an1b_smooth_pocs_s{sd}.mp4") if (gd is not None and idx_s in (0, 2)) else None,
            )
            b_smo_3.append(rb)
            cmp_raw = _eval_smooth_comparison(b_leg_raw, rb)
            cmp_rl = _eval_smooth_comparison(b_leg_rl, rb)
            print(
                f"[AN1B SMOOTH sd={sd}] pass={rb['pass']} err={rb['err_zone_b_mm']}mm lid={rb['max_lid_open_deg']}deg "
                f"conc={rb['bimanual_concurrent_hold_grasp_steps']} haz={rb['haz_steps']} inter={rb['inter_arm_col_steps']} "
                f"pil={rb['base_pillar_col_steps']} btbl={rb['base_table_col_steps']} apil={rb['arm_pillar_col_steps']} "
                f"atbl={rb['arm_table_col_steps']} jhit={rb['jhit_steps']} "
                f"hclr={rb['min_haz_clr_mm']}mm pclr={rb['min_base_pillar_clr_mm']}mm iclr={rb['min_inter_clr_mm']}mm "
                f"jmp={rb['smoothness']['ref_step_jumps_ge20mm']} tog={rb['smoothness']['cbf_toggle_rate_hz']}Hz "
                f"qrJ={rb['smoothness']['qref_jerk_rms_rad_s3']}(vsRaw:{cmp_raw['qref_jerk_drop_pct']}%,vsRL:{cmp_rl['qref_jerk_drop_pct']}%) "
                f"visJ={rb['smoothness']['vis30hz_dq_jerk_rms_rad_s3']}(vsRaw:{cmp_raw['vis30hz_jerk_drop_pct']}%,vsRL:{cmp_rl['vis30hz_jerk_drop_pct']}%)",
                flush=True,
            )

        print(
            f"[AN1B BASELINES s44200] RAW_LEG(pass={b_leg_raw['pass']},err={b_leg_raw['err_zone_b_mm']},apil={b_leg_raw['arm_pillar_col_steps']},jmp={b_leg_raw['smoothness']['ref_step_jumps_ge20mm']},qrJ={b_leg_raw['smoothness']['qref_jerk_rms_rad_s3']},visJ={b_leg_raw['smoothness']['vis30hz_dq_jerk_rms_rad_s3']},tog={b_leg_raw['smoothness']['cbf_toggle_rate_hz']}) | "
            f"RL_LEG(pass={b_leg_rl['pass']},err={b_leg_rl['err_zone_b_mm']},apil={b_leg_rl['arm_pillar_col_steps']},jmp={b_leg_rl['smoothness']['ref_step_jumps_ge20mm']},qrJ={b_leg_rl['smoothness']['qref_jerk_rms_rad_s3']},visJ={b_leg_rl['smoothness']['vis30hz_dq_jerk_rms_rad_s3']},tog={b_leg_rl['smoothness']['cbf_toggle_rate_hz']}) | "
            f"NOCBF(haz={b_nocbf['haz_steps']},pil={b_nocbf['base_pillar_col_steps']},apil={b_nocbf['arm_pillar_col_steps']})",
            flush=True,
        )

        return {
            "engine_info": (gd.engine_info if gd is not None else "headless_mujoco_only"),
            "an1a_matched_filter_ablation": {
                "legacy_first_order_3seed": an1a_leg["first_order"],
                "analytic_first_order_3seed": an1a_ana["first_order"],
                "legacy_second_order_3seed": an1a_leg["second_order"],
                "analytic_second_order_3seed": an1a_ana["second_order"],
                "no_cbf_seed0": an1a_nocbf,
                "gates_matched_first_order_3seed": matched_fo_gates,
                "gates_matched_second_order_3seed": matched_so_gates,
                "gates_fullstack_fo_to_so_3seed": fullstack_gates,
                "summary": {
                    "matched_first_order_task_pass": f"{sum(1 for x in an1a_ana['first_order'] if x['pass'])}/3",
                    "matched_first_order_gate_pass": f"{sum(1 for g in matched_fo_gates if g['gate_an_smooth_qref80_pass'])}/3",
                    "matched_second_order_task_pass": f"{sum(1 for x in an1a_ana['second_order'] if x['pass'])}/3",
                    "matched_second_order_gate_pass": f"{sum(1 for g in matched_so_gates if g['gate_an_smooth_qref80_pass'])}/3",
                    "fullstack_gate_pass": f"{sum(1 for g in fullstack_gates if g['gate_an_smooth_qref80_pass'])}/3",
                },
            },
            "an1b_enclosed_bimanual_ablation": {
                "legacy_raw_am1_seed0": b_leg_raw,
                "legacy_ratelimited_seed0": b_leg_rl,
                "no_cbf_seed0": b_nocbf,
                "smooth_pocs_3seed": b_smo_3,
                "gates_vs_legacy_raw_3seed": [_eval_smooth_comparison(b_leg_raw, x) for x in b_smo_3],
                "gates_vs_legacy_ratelimited_3seed": [_eval_smooth_comparison(b_leg_rl, x) for x in b_smo_3],
                "summary": {
                    "smooth_3seed_task_and_safety_pass": f"{sum(1 for x in b_smo_3 if x['pass'])}/3",
                    "gate_vs_raw_pass": f"{sum(1 for x in b_smo_3 if _eval_smooth_comparison(b_leg_raw, x)['gate_an_smooth_qref80_pass'])}/3",
                    "gate_vs_ratelimited_pass": f"{sum(1 for x in b_smo_3 if _eval_smooth_comparison(b_leg_rl, x)['gate_an_smooth_qref80_pass'])}/3",
                },
            },
        }

    if args.headless:
        suite_res = _run_suite(None)
    else:
        with GodotDualKernelClient(project_dir=AM_GODOT_PROJECT_DIR, rendering_driver="vulkan") as gd_am:
            print(f"[AN-PATCH] Godot AM Engine: {gd_am.engine_info}", flush=True)
            suite_res = _run_suite(gd_am)

    vram_end = query_nvidia_vram_gib()
    ram_end = round(float(query_system_ram_gib()[0]), 3)
    elapsed_s = round(time.perf_counter() - t0, 2)

    report = {
        "milestone": "Milestone_AN_Patch_MatchedFilter_ZeroConfound_Ablation",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "headless": bool(args.headless),
        "parent_torch_imported": ("torch" in sys.modules),
        "mujoco_renderer_used": False,
        "pre_registered_seeds": list(AN_PRE_REGISTERED_SEEDS),
        "hardware": {
            "vram_start_gib": vram_start,
            "vram_end_gib": vram_end,
            "ram_start_gib": ram_start,
            "ram_end_gib": ram_end,
        },
        "p0_m1_zero_confound_proof": zero_confound_proof,
        **suite_res,
        "elapsed_s": elapsed_s,
    }
    if not args.headless:
        REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nREPORT SAVED: {REPORT_PATH} (elapsed={elapsed_s}s)", flush=True)
    else:
        print(f"\nHEADLESS CHECK COMPLETE (elapsed={elapsed_s}s)", flush=True)
    print("SUMMARY AN1A:", json.dumps(suite_res["an1a_matched_filter_ablation"]["summary"]), flush=True)
    print("SUMMARY AN1B:", json.dumps(suite_res["an1b_enclosed_bimanual_ablation"]["summary"]), flush=True)


if __name__ == "__main__":
    main()
