#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
G-FORT-Sigma Milestone AT-Patch (Audit #51 P0-M1 Closure — AT2 Fingertip-Frame Tracking Fix):
=============================================================================================
Re-runs ONLY Pillar AT2 (`Track 1` Non-Resettable 2x2 Factorial x 3 pre-registered seeds
`{50200, 50301, 50402}` = 12 live Godot 4.7.2 Vulkan Forward+ PBR + MuJoCo 4.1.0 unbroken 18 s
episodes) after fixing `P0-M1` (`trk_err_true` & free-space hazard gate now evaluated in the
exact fingertip frame `p_ee_true = articulated_fk_points(q_raw[:5])[3] == midpoint(g_lf, g_rf)`
verified `< 1.0 mm`, eliminating the `+115.0 mm` `link_ee` wrist-origin offset!).

Dual-report provenance invariant:
  - Leaves untouched main report `tier3_milestone_at_zero_waste_track1_report.json`
    (SHA-256 prefix `25b626ea37c1cdf4`) 100% unmodified on disk.
  - Persists corrected `at2_track1_nonresettable_2x2_3seed.json` and explicit patch report
    `tier3_milestone_at_patch_p0m1_report.json` + refreshed `at2_nominal_cbf_s50200.mp4` and
    `at2_full_track1_id_tubecbf_s50200.mp4`.
  - Zero `torch`, zero `mujoco.Renderer`, zero LLM calls, `0.00 CU`.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(r"e:\ProjectT")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tier3_live.track1_nonresettable_sysid_tube_cbf_at import (
    AT2_PRE_REGISTERED_SEEDS,
    run_at2_track1_factorial_benchmark,
)

assert "torch" not in sys.modules, "AT-Patch must remain strictly zero-torch!"

RESULTS_DIR = ROOT / "tier3_live" / "results"
SCENES_DIR = ROOT / "tier3_live" / "scenes_at_zero_waste_track1"
MAIN_REPORT_PATH = RESULTS_DIR / "tier3_milestone_at_zero_waste_track1_report.json"
AT2_OUT_JSON = RESULTS_DIR / "at2_track1_nonresettable_2x2_3seed.json"
PATCH_REPORT_PATH = RESULTS_DIR / "tier3_milestone_at_patch_p0m1_report.json"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    t0 = time.perf_counter()
    assert MAIN_REPORT_PATH.exists(), f"Missing untouched main report: {MAIN_REPORT_PATH}"
    main_sha = _sha256_file(MAIN_REPORT_PATH)
    print(f"[AT-PATCH P0-M1] Untouched main report SHA-256: {main_sha[:16]}", flush=True)

    at2_report = run_at2_track1_factorial_benchmark(
        seeds=AT2_PRE_REGISTERED_SEEDS,
        media_dir=SCENES_DIR,
    )
    AT2_OUT_JSON.write_text(json.dumps(at2_report, indent=2), encoding="utf-8")

    # Verify untouched main report SHA unchanged
    assert _sha256_file(MAIN_REPORT_PATH) == main_sha, "Main report SHA changed unexpectedly!"
    assert "torch" not in sys.modules, "Zero-torch invariant violated at exit!"

    max_tip_diff = max(float(r.get("fingertip_frame_max_diff_mm", 999.0)) for r in at2_report["records"])
    patch_report = {
        "milestone": "Milestone_AT_Patch_P0M1_AT2_Fingertip_Frame_Fix",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "wall_s": round(time.perf_counter() - t0, 2),
        "parent_torch_imported": "torch" in sys.modules,
        "mujoco_renderer_used": False,
        "cu_burned": 0.0,
        "untouched_main_report": {
            "path": str(MAIN_REPORT_PATH),
            "sha256": main_sha,
            "sha256_prefix16": main_sha[:16],
        },
        "p0_m1_fix_verification": {
            "bug_closed": "Audit #51 P0-M1: AT2 trk_err_true & >0.30m free-space gate previously used data.xpos[link_ee] (+115.0 mm wrist origin) instead of fingertip frame.",
            "tracking_eval_frame": "mujoco_link_ee_plus_xmat_L_EE_DROP_exact_3d_fingertip",
            "max_fingertip_fk_vs_mujoco_mid_diff_mm": round(max_tip_diff, 4),
            "strictly_under_1mm": bool(max_tip_diff < 1.0),
        },
        "at2_track1_nonresettable_sysid_tube_cbf": at2_report,
    }
    PATCH_REPORT_PATH.write_text(json.dumps(patch_report, indent=2), encoding="utf-8")

    s = at2_report["summary_by_cell"]
    print("\n" + "=" * 78, flush=True)
    print(f"[AT-PATCH P0-M1 COMPLETE] wall={patch_report['wall_s']}s | max_tip_diff={max_tip_diff:.4f}mm", flush=True)
    for cname in ("Nominal_CBF", "ID_Only", "Tube_Only", "Full_Track1_ID_TubeCBF"):
        c = s[cname]
        print(
            f"  {cname:22s}: safe={c['safe_pass']} jhit={c['total_jhit_steps']:5d} haz={c['total_haz_contacts']} "
            f"clr={c['min_clearance_mm']:+6.2f}mm all_trk={c['mean_overall_tracking_rmse_mm']:6.2f}mm "
            f"free_BC={c['mean_perturbed_bc_free_space_tracking_rmse_mm']:6.2f}mm rB={c['mean_shift_b_max_r_tube_mm']:.1f}mm",
            flush=True,
        )
    print(f"  Full vs Nominal free_BC error reduction: {at2_report['full_vs_nominal_bc_free_space_error_reduction_pct']:+.2f}%", flush=True)
    print("=" * 78, flush=True)


if __name__ == "__main__":
    main()
