#!/usr/bin/env python3
"""
Milestone AK Standalone Physical-Solvability Existence Proof (Untouched MJCF / Physics / Smooth CBF).
Proves that BOTH AK_GODOT_SCENES (Daylight 1.0x & Warm Dusk 0.58x OOD) with the 100% physical
collision-enabled 8-vertex convex frustum target tray (contype="1" conaffinity="1") are strictly
solvable (err_mm <= 55.0, block_final_z_mm ~ 231 mm atop the 12 mm plateau, haz=0, jhit=0, tbl=0)
strictly via live Godot 4.7.2 Vulkan Forward+ PBR perception (ZERO MuJoCo RGB, ZERO GT).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(r"e:\ProjectT")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tier3_live.embodied_3d_godot_dual_kernel_ak import (
    AK_GODOT_SCENES,
    PRE_REGISTERED_SEEDS,
    execute_ak_dual_kernel_episode,
)
from tier3_live.godot_bridge.godot4_dual_kernel_client import GodotDualKernelClient

# Existence-proof sandboxed policy (uses ONLY robot.observe() + 4 spinal primitives, ZERO GT, NEVER shown to LLMs!)
# Uses open-finger two-point wide-fork pushing (`grip_close=False`, 84 mm span along Y) to prevent block yaw spin!
SOLVABILITY_PROOF_POLICY = """
def run_policy(robot):
    o0 = robot.observe()
    objs0 = o0.get("objects", [])
    if len(objs0) < 2:
        return
    tray0 = min(objs0, key=lambda b: b["z_prom_mm"])["xy"]
    tx, ty = float(tray0[0]), float(tray0[1])

    for it in range(8):
        if it > 0:
            ee = robot.observe()["ee_xyz"]
            robot.move_to([ee[0], ee[1], 0.52], yaw=0.0, grip_close=False, gain=1.8, timeout_s=1.2)
            robot.move_to([-0.32, 0.20, 0.54], yaw=0.0, grip_close=False, gain=1.8, timeout_s=1.2)
        o = robot.observe()
        tall = [b for b in o.get("objects", []) if b["z_prom_mm"] >= 24.0]
        if not tall:
            continue
        blk = max(tall, key=lambda b: b["z_prom_mm"])
        bx, by = float(blk["xy"][0]), float(blk["xy"][1])
        dx, dy = tx - bx, ty - by
        d = (dx * dx + dy * dy) ** 0.5
        if d < 0.042:
            break
        ux, uy = dx / d, dy / d
        push_yaw = math.atan2(uy, ux)
        px, py = bx - ux * 0.100, by - uy * 0.100
        z_push = 0.256 if d < 0.14 else 0.246
        robot.move_to([px, py, 0.48], yaw=push_yaw, grip_close=False, gain=1.8, timeout_s=2.0)
        r_down = robot.move_to([px, py, z_push], yaw=push_yaw, grip_close=False, gain=2.0, timeout_s=2.2)
        if r_down["ee_xyz"][2] > 0.30:
            continue
        step = min(0.36, d + 0.125)
        robot.stroke([ux * step, uy * step, 0.012], yaw=push_yaw, grip_close=False, gain=2.2, duration_s=1.95)
"""


def main() -> None:
    out_dir = ROOT / "tier3_live" / "scenes_ak_godot_dual_kernel"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = ROOT / "tier3_live" / "results" / "tier3_milestone_ak_solvability_proof.json"

    results = {}
    with GodotDualKernelClient(rendering_driver="vulkan") as gd:
        for sc in AK_GODOT_SCENES:
            sid = sc["scene_id"]
            mp4 = out_dir / f"ak_solvability_proof_{sid}.mp4"
            res = execute_ak_dual_kernel_episode(
                gd, sc, SOLVABILITY_PROOF_POLICY, disable_spinal_cbf=False, smooth_cbf=True,
                seed=PRE_REGISTERED_SEEDS[0], mp4_path=mp4,
            )
            results[sid] = res
            print(
                f"[SOLVABILITY] {sid}: pass={res['pass']} err={res['err_mm']}mm "
                f"z={res['block_final_z_mm']}mm tray_con={res['tray_physical_contacts']} "
                f"haz={res['haz_contacts']} jhit={res['jhit']} tbl={res['tbl_contacts']} "
                f"clr={res['min_clr_mm']}mm rmse={res['haz_vis_rmse_mm']}mm wall={res['wall_s']}s",
                flush=True,
            )

    payload = {
        "milestone": "Milestone_AK_Physical_Solvability_Existence_Proof",
        "untouched_module": "tier3_live/embodied_3d_godot_dual_kernel_ak.py",
        "parent_torch_imported": ("torch" in sys.modules),
        "pass_count": f"{sum(1 for v in results.values() if v.get('pass'))}/{len(results)}",
        "results": results,
    }
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"SAVED: {out_json} | pass_count={payload['pass_count']}")


if __name__ == "__main__":
    main()
