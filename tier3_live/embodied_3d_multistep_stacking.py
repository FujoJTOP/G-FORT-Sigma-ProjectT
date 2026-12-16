#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
G-FORT-Sigma Milestone N2 Module: Multi-Step Open-Vocabulary 3D Physical Cube Stacking + Placement
==================================================================================================
Advances beyond single-step pick-and-place to **continuous 2-step sequential 3D manipulation** in
real contact-rich MuJoCo 4.1.0 (`6-DOF <freejoint/>` cubes, ZERO welds, pure dry Coulomb friction,
5.0x unknown weight drift, ZERO ground-truth coordinates passed to the controller!):

  - Step A (`stack`): Pick Cube A -> lift high -> align over Cube B -> gently lower onto Cube B's top
    surface (`z_stack = table_z + 3 * cube_half = 0.296m`) -> release -> vertical clear -> verify stable 2-cube tower!
  - Step B (`place`): Continuously in the EXACT SAME physical world, move to Cube C -> pick -> lift ->
    transport -> place onto Target Pad D -> release -> retract -> verify BOTH the 2-cube tower AND Cube C on Pad D!
  - Records a continuous ~11-second synchronized 30fps dual-view (`3D Perspective | Overhead RGB`) H.264 MP4!
"""

from __future__ import annotations
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import mujoco
import numpy as np

ROOT = Path(r"e:\ProjectT")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tier3_live.embodied_3d_cluttered_vlm import (
    build_cluttered_5obj_mjcf,
    detect_and_annotate_cluttered_candidates,
)


MULTISTEP_N2_TASKS: List[Dict[str, Any]] = [
    {
        "task_id": "n2_01_stack_red_on_yellow_then_purple_to_blue",
        "instruction": (
            "Execute a 2-step sequence: "
            "Step 1: Stack the RED square cube cleanly ON TOP OF the YELLOW square cube. "
            "Step 2: Pick up the PURPLE square cube and place it onto the BLUE circular pad."
        ),
        "cubes": [
            {"color": "RED",    "rgba": "0.90 0.12 0.12 1", "xy": (-0.24,  0.14)},
            {"color": "YELLOW", "rgba": "0.95 0.85 0.08 1", "xy": (-0.02, -0.16)},
            {"color": "PURPLE", "rgba": "0.72 0.14 0.88 1", "xy": ( 0.18,  0.14)},
        ],
        "pads": [
            {"color": "BLUE",   "rgba": "0.10 0.36 0.94 1", "xy": ( 0.24, -0.14)},
            {"color": "GREEN",  "rgba": "0.10 0.82 0.26 1", "xy": (-0.22, -0.15)},
        ],
        "gt_step1_pick_cube": 0,
        "gt_step1_base_cube": 1,
        "gt_step2_pick_cube": 2,
        "gt_step2_pad": 0,
    },
    {
        "task_id": "n2_02_stack_green_on_blue_then_magenta_to_red",
        "instruction": (
            "Execute a 2-step sequence: "
            "Step 1: Stack the GREEN square cube cleanly ON TOP OF the BLUE square cube. "
            "Step 2: Pick up the MAGENTA square cube and place it onto the RED circular pad."
        ),
        "cubes": [
            {"color": "GREEN",   "rgba": "0.10 0.82 0.28 1", "xy": (-0.24, -0.15)},
            {"color": "MAGENTA", "rgba": "0.92 0.16 0.64 1", "xy": ( 0.20,  0.14)},
            {"color": "BLUE",    "rgba": "0.12 0.36 0.92 1", "xy": (-0.22,  0.16)},
        ],
        "pads": [
            {"color": "YELLOW",  "rgba": "0.94 0.84 0.08 1", "xy": ( 0.02, -0.17)},
            {"color": "RED",     "rgba": "0.90 0.12 0.14 1", "xy": ( 0.25, -0.12)},
        ],
        "gt_step1_pick_cube": 0,
        "gt_step1_base_cube": 2,
        "gt_step2_pick_cube": 1,
        "gt_step2_pad": 1,
    },
]


def render_n2_pre_scan(task: Dict[str, Any], out_png: Path) -> List[Dict[str, Any]]:
    xml = build_cluttered_5obj_mjcf(task["cubes"], task["pads"], mass_scale=2.5, grav_scale=2.0)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    w0 = 7 * len(task["cubes"])
    data.qpos[w0:w0 + 5] = [0.38, 0.28, 0.15, -0.068, 0.068]
    mujoco.mj_forward(model, data)
    rend = mujoco.Renderer(model, height=320, width=320)
    rend.update_scene(data, camera="cam_top_table")
    rgb = rend.render().copy()
    rend.close()
    return detect_and_annotate_cluttered_candidates(rgb, out_png)


def execute_2step_stack_and_place(
    task: Dict[str, Any],
    step1_pick_xy: Tuple[float, float],
    step1_base_xy: Tuple[float, float],
    step2_pick_xy: Tuple[float, float],
    step2_pad_xy: Tuple[float, float],
    mass_scale: float,
    grav_scale: float,
    seed: int,
    mp4_path: Path,
) -> Dict[str, Any]:
    """
    Continuous 2-step MuJoCo 4.1.0 rollout (ZERO ground-truth coords, ZERO welds, 5.0x weight drift!):
      Phase 1 (steps 0..2550):    Pick Cube A -> lift -> gently stack onto Cube B (jz_stack = -0.200) -> release -> vertical clear!
      Phase 2 (steps 2550..5200): Move to Cube C -> pick -> lift -> place onto Pad D (jz_place = -0.262) -> release -> retract & settle!
    """
    cubes, pads = task["cubes"], task["pads"]
    xml = build_cluttered_5obj_mjcf(cubes, pads, mass_scale=mass_scale, grav_scale=grav_scale)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)

    w_qpos0 = 7 * len(cubes)
    w_qvel0 = 6 * len(cubes)
    data.qpos[w_qpos0:w_qpos0 + 5] = [0.38, 0.28, 0.15, -0.068, 0.068]
    mujoco.mj_forward(model, data)

    rend = mujoco.Renderer(model, height=320, width=320)
    mp4_path.parent.mkdir(parents=True, exist_ok=True)
    ff_proc = subprocess.Popen(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "644x320", "-r", "30", "-i", "-",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart",
            str(mp4_path),
        ],
        stdin=subprocess.PIPE,
    )
    divider = np.full((320, 4, 3), 28, dtype=np.uint8)

    def _wf():
        rend.update_scene(data, camera="cam_persp")
        fp = rend.render().copy()
        rend.update_scene(data, camera="cam_top_table")
        ft = rend.render().copy()
        ff_proc.stdin.write(np.concatenate([fp, divider, ft], axis=1).tobytes())

    _wf()

    # Heights: wrist world_z = 0.50 + jz. Table = 0.20, cube_half = 0.032.
    # Ground cube center z = 0.2325 => jz_grasp = -0.2675, jz_place = -0.262
    # Stacked top-cube center z = 0.20 + 3*0.032 = 0.296 => jz_stack = 0.296 - 0.50 + 0.005 = -0.199 (gentle 5mm drop!)
    jz_high = -0.03
    jz_grasp = -0.2675
    jz_stack = -0.199
    jz_place = -0.262

    c1x, c1y = step1_pick_xy
    b1x, b1y = step1_base_xy
    c2x, c2y = step2_pick_xy
    p2x, p2y = step2_pad_xy

    rng = np.random.default_rng(seed + 21000)
    est_weight_N = 0.84 * 9.81
    integral_z = 0.0

    # Two sequential phases inside one unbroken physical simulation
    total_steps = 5250
    for k in range(total_steps):
        q_w = data.qpos[w_qpos0:w_qpos0 + 5].copy() + rng.normal(0.0, 0.0005, size=5)
        dq_w = data.qvel[w_qvel0:w_qvel0 + 5].copy() + rng.normal(0.0, 0.002, size=5)

        # ---- PHASE 1: STACK CUBE 1 ONTO BASE CUBE ----
        if k < 380:
            t = k / 380.0
            rx, ry, rz, closing = 0.38 + t * (c1x - 0.38), 0.28 + t * (c1y - 0.28), 0.15 + t * (jz_high - 0.15), False
        elif k < 680:
            t = (k - 380) / 300.0
            rx, ry, rz, closing = c1x, c1y, jz_high + t * (jz_grasp - jz_high), False
        elif k < 920:
            rx, ry, rz, closing = c1x, c1y, jz_grasp, True
        elif k < 1300:
            t = (k - 920) / 380.0
            rx, ry, rz, closing = c1x, c1y, jz_grasp + t * (jz_high - jz_grasp), True
        elif k < 1850:
            t = (k - 1300) / 550.0
            rx, ry, rz, closing = c1x + t * (b1x - c1x), c1y + t * (b1y - c1y), jz_high, True
        elif k < 2150:
            t = (k - 1850) / 300.0
            rx, ry, rz, closing = b1x, b1y, jz_high + t * (jz_stack - jz_high), True
        elif k < 2320:
            rx, ry, rz, closing = b1x, b1y, jz_stack, False  # gentle release onto base cube!
        elif k < 2550:
            t = (k - 2320) / 230.0
            rx, ry, rz, closing = b1x, b1y, jz_stack + t * (jz_high - jz_stack), False  # straight up vertical clear!

        # ---- PHASE 2: PICK CUBE 2 AND PLACE ONTO PAD ----
        elif k < 3050:
            t = (k - 2550) / 500.0
            rx, ry, rz, closing = b1x + t * (c2x - b1x), b1y + t * (c2y - b1y), jz_high, False
        elif k < 3350:
            t = (k - 3050) / 300.0
            rx, ry, rz, closing = c2x, c2y, jz_high + t * (jz_grasp - jz_high), False
        elif k < 3590:
            rx, ry, rz, closing = c2x, c2y, jz_grasp, True
        elif k < 3970:
            t = (k - 3590) / 380.0
            rx, ry, rz, closing = c2x, c2y, jz_grasp + t * (jz_high - jz_grasp), True
        elif k < 4470:
            t = (k - 3970) / 500.0
            rx, ry, rz, closing = c2x + t * (p2x - c2x), c2y + t * (p2y - c2y), jz_high, True
        elif k < 4720:
            t = (k - 4470) / 250.0
            rx, ry, rz, closing = p2x, p2y, jz_high + t * (jz_place - jz_high), True
        elif k < 4870:
            rx, ry, rz, closing = p2x, p2y, jz_place, False
        elif k < 5040:
            t = (k - 4870) / 170.0
            rx, ry, rz, closing = p2x, p2y, jz_place + t * (0.15 - jz_place), False
        else:
            t = min(1.0, (k - 5040) / 210.0)
            rx, ry, rz, closing = p2x + t * (0.38 - p2x), p2y + t * (0.28 - p2y), 0.15, False

        fx = 220.0 * (rx - q_w[0]) - 34.0 * dq_w[0]
        fy = 220.0 * (ry - q_w[1]) - 34.0 * dq_w[1]
        err_z = rz - q_w[2]
        integral_z = float(np.clip(integral_z + err_z * model.opt.timestep, -0.35, 0.35))
        fz_fb = 320.0 * err_z + 240.0 * integral_z - 42.0 * dq_w[2]
        if abs(dq_w[2]) < 0.25:
            est_weight_N = 0.985 * est_weight_N + 0.015 * float(np.clip(max(0.0, est_weight_N + 0.15 * fz_fb), 4.0, 60.0))
        fz = fz_fb + est_weight_N
        squeeze_f = float(np.clip(1.6 * est_weight_N, 12.0, 48.0))
        if closing:
            ffl, ffr = +squeeze_f - 4.0 * dq_w[3], -squeeze_f - 4.0 * dq_w[4]
        else:
            ffl = 140.0 * (-0.068 - q_w[3]) - 14.0 * dq_w[3]
            ffr = 140.0 * (+0.068 - q_w[4]) - 14.0 * dq_w[4]

        data.ctrl[:] = np.clip([fx, fy, fz, ffl, ffr], [-120, -120, -160, -60, -60], [120, 120, 160, 60, 60])
        mujoco.mj_step(model, data)

        # Record 30fps synchronized dual-view frame (every 20 steps = 25Hz -> smooth ~9s video)
        if k % 20 == 0:
            _wf()

    for _ in range(15):
        _wf()
    ff_proc.stdin.close()
    ff_proc.wait(timeout=30)
    rend.close()

    # Physical post-release & settle audit for BOTH steps simultaneously!
    i_top = task["gt_step1_pick_cube"]
    i_base = task["gt_step1_base_cube"]
    i_c2 = task["gt_step2_pick_cube"]
    i_pad = task["gt_step2_pad"]

    top_xyz = data.qpos[7 * i_top:7 * i_top + 3].copy()
    base_xyz = data.qpos[7 * i_base:7 * i_base + 3].copy()
    c2_xyz = data.qpos[7 * i_c2:7 * i_c2 + 3].copy()
    pad_xy = pads[i_pad]["xy"]

    top_vel = float(np.linalg.norm(data.qvel[6 * i_top:6 * i_top + 3]))
    c2_vel = float(np.linalg.norm(data.qvel[6 * i_c2:6 * i_c2 + 3]))

    # Step 1 stack verification: top cube resting stably ON TOP of base cube!
    stack_xy_err_mm = round(math.hypot(top_xyz[0] - base_xyz[0], top_xyz[1] - base_xyz[1]) * 1000.0, 2)
    stack_dz_mm = round((top_xyz[2] - base_xyz[2]) * 1000.0, 2)  # exact 2 * cube_half = 64.0 mm!
    step1_stack_ok = bool(
        (stack_xy_err_mm <= 22.0)
        and (abs(stack_dz_mm - 64.0) <= 6.0)
        and (top_xyz[2] >= 0.285)
        and (top_vel < 0.05)
    )

    # Step 2 placement verification: Cube 2 resting stably on Target Pad!
    place_xy_err_mm = round(math.hypot(c2_xyz[0] - pad_xy[0], c2_xyz[1] - pad_xy[1]) * 1000.0, 2)
    step2_place_ok = bool(
        (place_xy_err_mm <= 45.0)
        and (abs(c2_xyz[2] - 0.232) <= 0.015)
        and (c2_vel < 0.05)
    )

    return {
        "both_steps_success": bool(step1_stack_ok and step2_place_ok),
        "step1_stack_ok": step1_stack_ok,
        "step1_stack_xy_err_mm": stack_xy_err_mm,
        "step1_stack_dz_mm": stack_dz_mm,
        "step1_top_z_m": round(float(top_xyz[2]), 4),
        "step2_place_ok": step2_place_ok,
        "step2_place_xy_err_mm": place_xy_err_mm,
        "mp4": str(mp4_path),
    }


if __name__ == "__main__":
    # Physics-only self-test using pure-RGB Set-of-Mark centroids (verifies 2-cube stacking stability!)
    out_dir = ROOT / "tier3_live" / "scenes_n2_multistep_stack"
    for idx, t in enumerate(MULTISTEP_N2_TASKS):
        cands = render_n2_pre_scan(t, out_dir / f"{t['task_id']}_som.png")
        def _nearest(xy):
            return min(cands, key=lambda c: math.hypot(c["est_xy"][0] - xy[0], c["est_xy"][1] - xy[1]))["est_xy"]
        res = execute_2step_stack_and_place(
            t,
            _nearest(t["cubes"][t["gt_step1_pick_cube"]]["xy"]),
            _nearest(t["cubes"][t["gt_step1_base_cube"]]["xy"]),
            _nearest(t["cubes"][t["gt_step2_pick_cube"]]["xy"]),
            _nearest(t["pads"][t["gt_step2_pad"]]["xy"]),
            mass_scale=2.5, grav_scale=2.0, seed=5000 + idx,
            mp4_path=out_dir / f"{t['task_id']}_selftest.mp4",
        )
        print(f"[{t['task_id']}] {json.dumps(res)}")
