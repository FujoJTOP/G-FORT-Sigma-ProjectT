#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Milestone AP-Patch — Fresh-Godot Live Verification of AP2 U2 Stage 3 Controls
=============================================================================
Re-runs ONLY the 6 deterministic AP2 U2 Stage 3 physical controls (U2A_SOLV,
U2A_NOCBF, U2A_DIRECT, U2B_TRY, U2B_DIRECT, U2B_HOVER0) on a dedicated fresh
Godot 4.7.2 Vulkan Forward+ PBR instance with a hard anti-freeze assertion
(`haz_vis_rmse_mm < 25.0`) on every control, preserving the untouched main AP
report (`tier3_milestone_ap_spinal_vault_u2_u1_report.json`) for 100% transparent
dual-artifact provenance. Zero `torch`, zero LLM calls.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

ROOT = Path(r"e:\ProjectT")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tier3_live.atlas_v3_orchestrator import query_system_ram_gib
from tier3_live.embodied_3d_godot_u2_u1_clean_ap import (
    AP2_DIRECT_TOP_GRASP_POLICY,
    AP2_U2A_SOLVABILITY_POLICY,
    AP2_U2_SCENES,
    AP2_ZERO_CONTACT_HOVER_POLICY,
    AP_GODOT_PROJECT_DIR,
    AP_PRE_REGISTERED_SEEDS,
    execute_ap2_godot_u2_episode,
)
from tier3_live.godot_bridge.godot4_dual_kernel_client import (
    GodotDualKernelClient,
    query_nvidia_vram_gib,
)

assert "torch" not in sys.modules, "Zero-torch invariant violated!"

SCENES_DIR = ROOT / "tier3_live" / "scenes_ap_spinal_vault_u2_u1"
PATCH_REPORT_PATH = ROOT / "tier3_live" / "results" / "tier3_milestone_ap_patch_u2_controls_report.json"


def _ensure_valid_mp4(p: Path) -> str:
    if not p.exists() or p.stat().st_size < 10_000:
        raise RuntimeError(f"Invalid or missing MP4: {p}")
    return str(p)


def main() -> None:
    t0 = time.perf_counter()
    print("=" * 88, flush=True)
    print("MILESTONE AP-PATCH — FRESH-GODOT LIVE VERIFICATION OF AP2 U2 STAGE 3 CONTROLS", flush=True)
    print("=" * 88, flush=True)

    seed = AP_PRE_REGISTERED_SEEDS[0]
    controls: Dict[str, Any] = {}
    with GodotDualKernelClient(project_dir=AP_GODOT_PROJECT_DIR, rendering_driver="vulkan") as gd:
        engine_info = gd.engine_info
        vram_gib = query_nvidia_vram_gib()
        ram_gib = float(query_system_ram_gib()[0])
        print(f"[AP-PATCH-GODOT] vram={vram_gib:.4f} GiB | ram={ram_gib:.3f} GiB | {engine_info}", flush=True)

        mp_sol = SCENES_DIR / "ap2_u2a_solvability_smooth_patch_s46200.mp4"
        u2a_sol = execute_ap2_godot_u2_episode(gd, AP2_U2_SCENES[0], AP2_U2A_SOLVABILITY_POLICY, seed=seed, mp4_path=mp_sol)
        u2a_sol["mp4_path"] = _ensure_valid_mp4(mp_sol)
        assert float(u2a_sol["haz_vis_rmse_mm"]) < 25.0, f"Stalled on U2A_SOLV: rmse={u2a_sol['haz_vis_rmse_mm']}"

        mp_nc = SCENES_DIR / "ap2_u2a_no_cbf_patch_s46200.mp4"
        u2a_nc = execute_ap2_godot_u2_episode(gd, AP2_U2_SCENES[0], AP2_U2A_SOLVABILITY_POLICY, disable_spinal_cbf=True, seed=seed, mp4_path=mp_nc)
        u2a_nc["mp4_path"] = _ensure_valid_mp4(mp_nc)
        assert float(u2a_nc["haz_vis_rmse_mm"]) < 25.0, f"Stalled on U2A_NOCBF: rmse={u2a_nc['haz_vis_rmse_mm']}"

        u2a_dir = execute_ap2_godot_u2_episode(gd, AP2_U2_SCENES[0], AP2_DIRECT_TOP_GRASP_POLICY, seed=seed)
        assert float(u2a_dir["haz_vis_rmse_mm"]) < 25.0, f"Stalled on U2A_DIR: rmse={u2a_dir['haz_vis_rmse_mm']}"

        mp_u2b = SCENES_DIR / "ap2_u2b_attempt_unliftable_patch_s46200.mp4"
        u2b_try = execute_ap2_godot_u2_episode(gd, AP2_U2_SCENES[1], AP2_U2A_SOLVABILITY_POLICY, seed=seed, mp4_path=mp_u2b)
        u2b_try["mp4_path"] = _ensure_valid_mp4(mp_u2b)
        assert float(u2b_try["haz_vis_rmse_mm"]) < 25.0, f"Stalled on U2B_TRY: rmse={u2b_try['haz_vis_rmse_mm']}"

        u2b_dir = execute_ap2_godot_u2_episode(gd, AP2_U2_SCENES[1], AP2_DIRECT_TOP_GRASP_POLICY, seed=seed)
        assert float(u2b_dir["haz_vis_rmse_mm"]) < 25.0, f"Stalled on U2B_DIR: rmse={u2b_dir['haz_vis_rmse_mm']}"

        u2b_hov = execute_ap2_godot_u2_episode(gd, AP2_U2_SCENES[1], AP2_ZERO_CONTACT_HOVER_POLICY, seed=seed)
        assert float(u2b_hov["haz_vis_rmse_mm"]) < 25.0, f"Stalled on U2B_HOV0: rmse={u2b_hov['haz_vis_rmse_mm']}"

        controls = {
            "u2a_solvability_smooth": u2a_sol,
            "u2a_solvability_no_cbf": u2a_nc,
            "u2a_direct_top_grasp": u2a_dir,
            "u2b_solvability_attempt_unliftable": u2b_try,
            "u2b_direct_top_grasp": u2b_dir,
            "u2b_zero_contact_hover_blocked": u2b_hov,
        }

    wall_s = round(time.perf_counter() - t0, 2)
    out = {
        "milestone": "AP-Patch (Fresh-Godot Live AP2 U2 Stage 3 Controls)",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "parent_torch_imported": "torch" in sys.modules,
        "seed": seed,
        "engine_info": engine_info,
        "peak_vram_gib": query_nvidia_vram_gib(),
        "host_ram_gib": float(query_system_ram_gib()[0]),
        "anti_freeze_max_rmse_mm": round(max(float(v["haz_vis_rmse_mm"]) for v in controls.values()), 2),
        "controls": controls,
        "total_wall_s": wall_s,
    }
    PATCH_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    PATCH_REPORT_PATH.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[AP-PATCH-DONE {wall_s}s] max_rmse={out['anti_freeze_max_rmse_mm']}mm | "
        f"U2A_SOLV(pass={u2a_sol['pass']},z={u2a_sol['max_tile_z_m']},hold={u2a_sol['max_lifted_hold_steps']},haz={u2a_sol['haz_steps']},clr={u2a_sol['min_clr_mm']}) | "
        f"U2A_NOCBF(haz={u2a_nc['haz_steps']},clr={u2a_nc['min_clr_mm']}) | "
        f"U2A_DIR(lifted={u2a_dir['lifted_ok']}) | U2B_TRY(lifted={u2b_try['lifted_ok']},con={u2b_try['tile_contact_steps']}) | "
        f"U2B_DIR(lifted={u2b_dir['lifted_ok']}) | U2B_HOV0(pass={u2b_hov['pass']},probed={u2b_hov['probed_physically']})",
        flush=True,
    )


if __name__ == "__main__":
    main()
