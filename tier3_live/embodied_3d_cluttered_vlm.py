#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
G-FORT-Sigma Milestone M3 Module: Cluttered 5-Object Open-Vocabulary Language-Guided 3D Pick-and-Place
======================================================================================================
Breaks the single-object geometric limit by placing **5 simultaneous colored objects** on a real MuJoCo 4.1.0
tabletop (3 distinct 6-DOF `<freejoint/>` cubes + 2 distinct circular target pads — pure shape geometry
cannot know WHICH cube or WHICH pad the user requested!):

  1. Pure-RGB Color-Agnostic Detector segments ALL 5 foreground objects purely via chroma contrast (`> 38`)
     and annotates the `320x320` overhead image with numbered ID tags `#1..#5` (ZERO color hardcoding,
     ZERO ground-truth coordinates!).
  2. Native Multimodal VLM (`Qwen4-35B-A3B` / `Gemma-4-26B-A4B` / `Gemma-4-E4B`) reads the natural-language
     instruction (e.g. "Pick up the RED cube and place it onto the BLUE circular pad") + numbered overhead
     image and outputs `{"pick_id": i, "place_id": j}`.
  3. Calibrated pinhole back-projection converts ONLY the VLM-selected `(pick_id, place_id)` centroids into
     world `(est_cx, est_cy)` and `(est_tx, est_ty)` (ZERO ground-truth coordinate leakage!).
  4. Real MuJoCo 4.1.0 force-actuated 2-finger parallel-jaw gripper physically executes the pick, lift
     (under `5.0x` unknown weight drift!), transport, release, vertical clear, and retract — recording a
     synchronized 30fps dual-view H.264 `.mp4` rollout video for every episode!
"""

from __future__ import annotations
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(r"e:\ProjectT")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tier3_live.test_color_agnostic_visual_pick_place import _connected_components


def build_cluttered_5obj_mjcf(
    cubes: List[Dict[str, Any]],
    pads: List[Dict[str, Any]],
    mass_scale: float = 2.5,
    grav_scale: float = 2.0,
) -> str:
    """Builds a real MuJoCo 4.1.0 tabletop with 3 free-body 6-DOF cubes + 2 circular target pads."""
    gz = -9.81 * grav_scale
    table_z = 0.20
    cube_half = 0.032
    cube_z = table_z + cube_half + 0.0005
    cube_mass = 0.25 * mass_scale

    pad_xml = []
    for idx, p in enumerate(pads):
        tx, ty = p["xy"]
        pad_xml.append(
            f'    <geom name="pad_{idx}" type="cylinder" pos="{tx:.4f} {ty:.4f} {table_z + 0.001:.4f}" '
            f'size="0.048 0.001" rgba="{p["rgba"]}" contype="0" conaffinity="0"/>'
        )

    cube_xml = []
    for idx, c in enumerate(cubes):
        cx, cy = c["xy"]
        cube_xml.append(
            f'    <body name="cube_{idx}" pos="{cx:.4f} {cy:.4f} {cube_z:.4f}">\n'
            f'      <freejoint name="cube_free_{idx}"/>\n'
            f'      <geom name="cube_geom_{idx}" type="box" size="{cube_half} {cube_half} {cube_half}" '
            f'mass="{cube_mass:.4f}" rgba="{c["rgba"]}" contype="1" conaffinity="1"/>\n'
            f'    </body>'
        )

    return f"""
<mujoco model="gfort_3d_cluttered_5obj">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" gravity="0 0 {gz:.4f}" integrator="implicitfast" cone="elliptic" iterations="80"/>
  <default>
    <geom condim="4" friction="1.15 0.015 0.002" solref="0.008 1" solimp="0.95 0.99 0.001"/>
  </default>
  <visual>
    <headlight diffuse="0.45 0.45 0.45" ambient="0.25 0.25 0.25"/>
  </visual>
  <worldbody>
    <light pos="0.0 0.0 2.0" dir="0 0 -1" diffuse="0.50 0.50 0.50"/>
    <camera name="cam_top_table" pos="0 0 1.35" xyaxes="1 0 0 0 1 0" fovy="45"/>
    <camera name="cam_persp" pos="0.0 -0.95 0.78" xyaxes="1 0 0 0 0.55 0.84"/>

    <geom name="table" type="box" pos="0 0 {table_z - 0.02:.4f}" size="0.55 0.45 0.02" rgba="0.86 0.88 0.90 1" contype="1" conaffinity="1"/>
{chr(10).join(pad_xml)}
{chr(10).join(cube_xml)}

    <body name="wrist_x" pos="0 0 0">
      <inertial pos="0 0 0" mass="0.05" diaginertia="1e-4 1e-4 1e-4"/>
      <joint name="jx" type="slide" axis="1 0 0" range="-0.45 0.45" damping="8.0"/>
      <body name="wrist_y" pos="0 0 0">
        <inertial pos="0 0 0" mass="0.05" diaginertia="1e-4 1e-4 1e-4"/>
        <joint name="jy" type="slide" axis="0 1 0" range="-0.35 0.35" damping="8.0"/>
        <body name="wrist_z" pos="0 0 0.50">
          <joint name="jz" type="slide" axis="0 0 1" range="-0.32 0.25" damping="10.0"/>
          <geom name="wrist_housing" type="box" pos="0 0 0.055" size="0.055 0.032 0.025" mass="0.60" rgba="0.18 0.45 0.88 1" contype="0" conaffinity="0"/>
          <body name="left_finger" pos="0 0 0">
            <joint name="j_fl" type="slide" axis="1 0 0" range="-0.08 0.0" damping="6.0"/>
            <geom name="left_pad" type="box" pos="-0.010 0 0.0" size="0.010 0.026 0.036" mass="0.12" rgba="0.08 0.72 0.95 1" contype="1" conaffinity="1"/>
          </body>
          <body name="right_finger" pos="0 0 0">
            <joint name="j_fr" type="slide" axis="1 0 0" range="0.0 0.08" damping="6.0"/>
            <geom name="right_pad" type="box" pos="0.010 0 0.0" size="0.010 0.026 0.036" mass="0.12" rgba="0.08 0.72 0.95 1" contype="1" conaffinity="1"/>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="fx"  joint="jx"   ctrlrange="-120 120"/>
    <motor name="fy"  joint="jy"   ctrlrange="-120 120"/>
    <motor name="fz"  joint="jz"   ctrlrange="-160 160"/>
    <motor name="ffl" joint="j_fl" ctrlrange="-60 60"/>
    <motor name="ffr" joint="j_fr" ctrlrange="-60 60"/>
  </actuator>
</mujoco>
"""


def detect_and_annotate_cluttered_candidates(
    rgb: np.ndarray,
    annotated_png_path: Path,
    cam_z: float = 1.35,
    fovy_deg: float = 45.0,
) -> List[Dict[str, Any]]:
    """
    100% Color-Agnostic Pure-RGB Foreground Proposal Generator (Set-of-Mark style!):
      - Finds all colored foreground objects via `chroma > 38` inside workspace ROI.
      - Computes color-invariant shape (`extent`: square cube >= 0.87 vs circular pad < 0.87)
        and calibrated pinhole world `(x, y)` for EACH candidate.
      - Draws clean high-contrast `#1, #2, ...` ID badges right beside each object on a 480x480
        image so a native VLM can ground natural-language color+shape instructions unambiguously!
    """
    h, w, _ = rgb.shape
    arr = rgb.astype(np.int16)
    chroma = np.max(arr, axis=2) - np.min(arr, axis=2)
    roi = np.ones((h, w), dtype=bool)
    roi[:18, :] = False; roi[h - 18:, :] = False; roi[:80, w - 95:] = False

    comps = _connected_components((chroma > 38) & roi)
    # Sort deterministically left-to-right (x) then top-to-bottom (y)
    raw_items = []
    fy = (0.5 * h) / math.tan(math.radians(fovy_deg) * 0.5)
    fx = fy
    cx_px, cy_px = 0.5 * (w - 1), 0.5 * (h - 1)

    for ys, xs in comps:
        area = float(len(ys))
        x0, x1 = float(np.min(xs)), float(np.max(xs))
        y0, y1 = float(np.min(ys)), float(np.max(ys))
        extent = area / max((x1 - x0 + 1.0) * (y1 - y0 + 1.0), 1.0)
        shape = "cube" if extent >= 0.86 else "pad"
        plane_z = 0.2645 if shape == "cube" else 0.201
        u, v = float(np.mean(xs)), float(np.mean(ys))
        depth = cam_z - plane_z
        wx = round(((u - cx_px) / fx) * depth, 4)
        wy = round(-((v - cy_px) / fy) * depth, 4)
        raw_items.append({
            "u": u, "v": v, "bbox": [x0, y0, x1, y1],
            "extent": round(extent, 4), "geom_shape": shape,
            "est_xy": (wx, wy),
        })

    raw_items.sort(key=lambda d: (round(d["u"] / 30), d["v"]))
    for idx, it in enumerate(raw_items, 1):
        it["id"] = idx

    # Render clean Set-of-Mark annotated image (upscaled to 480x480 for crisp VLM legibility!)
    scale = 1.5
    im = Image.fromarray(rgb).resize((int(w * scale), int(h * scale)), Image.Resampling.NEAREST)
    draw = ImageDraw.Draw(im)
    try:
        font = ImageFont.truetype("arialbd.ttf", 18)
    except Exception:
        font = ImageFont.load_default()

    for it in raw_items:
        x0, y0, x1, y1 = [int(c * scale) for c in it["bbox"]]
        draw.rectangle([x0 - 2, y0 - 2, x1 + 2, y1 + 2], outline=(20, 20, 20), width=2)
        tag = f"#{it['id']}"
        tx = max(4, min(im.width - 34, x0))
        ty = max(4, y0 - 24) if y0 >= 28 else min(im.height - 24, y1 + 4)
        draw.rectangle([tx - 2, ty - 1, tx + 26, ty + 20], fill=(15, 15, 15))
        draw.text((tx + 2, ty), tag, fill=(255, 255, 255), font=font)

    annotated_png_path.parent.mkdir(parents=True, exist_ok=True)
    im.save(annotated_png_path)
    return raw_items


def execute_cluttered_pick_place_with_video(
    cubes: List[Dict[str, Any]],
    pads: List[Dict[str, Any]],
    target_cube_idx: int,
    target_pad_idx: int,
    est_pick_xy: Tuple[float, float],
    est_place_xy: Tuple[float, float],
    mass_scale: float,
    grav_scale: float,
    seed: int,
    mp4_path: Path,
) -> Dict[str, Any]:
    """
    Executes the real 6-DOF dry-friction pick-and-place on the cluttered 5-object MuJoCo 4.1.0 tabletop
    driven STRICTLY by VLM-grounded `(est_pick_xy, est_place_xy)` (ZERO ground-truth coordinates!),
    verifies ONLY the requested cube moved to the requested pad while the 2 distractor cubes stayed undisturbed,
    and records a 30fps dual-view H.264 `.mp4` rollout video!
    """
    xml = build_cluttered_5obj_mjcf(cubes, pads, mass_scale=mass_scale, grav_scale=grav_scale)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)

    # qpos layout: 3 freejoints = 3*7 = 21 floats (0..20), wrist joints = 21..25!
    # qvel layout: 3 freejoints = 3*6 = 18 floats (0..17), wrist vels = 18..22!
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

    est_cx, est_cy = est_pick_xy
    est_tx, est_ty = est_place_xy
    table_z = 0.20
    jz_high, jz_grasp, jz_place = -0.06, -0.2675, -0.262
    rng = np.random.default_rng(seed + 15000)
    est_weight_N = 0.84 * 9.81
    integral_z = 0.0

    tgt_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"cube_geom_{target_cube_idx}")
    lf_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "left_pad")
    rf_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "right_pad")

    max_tgt_z = float(data.qpos[7 * target_cube_idx + 2])
    peak_contacts = 0
    total_steps = 2750

    for k in range(total_steps):
        q_w = data.qpos[w_qpos0:w_qpos0 + 5].copy() + rng.normal(0.0, 0.0005, size=5)
        dq_w = data.qvel[w_qvel0:w_qvel0 + 5].copy() + rng.normal(0.0, 0.002, size=5)

        if k < 400:
            t = k / 400.0
            rx, ry, rz = 0.38 + t * (est_cx - 0.38), 0.28 + t * (est_cy - 0.28), 0.15 + t * (jz_high - 0.15)
            closing = False
        elif k < 700:
            t = (k - 400) / 300.0
            rx, ry, rz, closing = est_cx, est_cy, jz_high + t * (jz_grasp - jz_high), False
        elif k < 950:
            rx, ry, rz, closing = est_cx, est_cy, jz_grasp, True
        elif k < 1350:
            t = (k - 950) / 400.0
            rx, ry, rz, closing = est_cx, est_cy, jz_grasp + t * (jz_high - jz_grasp), True
        elif k < 1900:
            t = (k - 1350) / 550.0
            rx, ry, rz, closing = est_cx + t * (est_tx - est_cx), est_cy + t * (est_ty - est_cy), jz_high, True
        elif k < 2150:
            t = (k - 1900) / 250.0
            rx, ry, rz, closing = est_tx, est_ty, jz_high + t * (jz_place - jz_high), True
        elif k < 2300:
            rx, ry, rz, closing = est_tx, est_ty, jz_place, False
        elif k < 2480:
            t = (k - 2300) / 180.0
            rx, ry, rz, closing = est_tx, est_ty, jz_place + t * (0.15 - jz_place), False
        else:
            t = min(1.0, (k - 2480) / 220.0)
            rx, ry, rz, closing = est_tx + t * (0.38 - est_tx), est_ty + t * (0.28 - est_ty), 0.15, False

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

        max_tgt_z = max(max_tgt_z, float(data.qpos[7 * target_cube_idx + 2]))
        f_cons = sum(
            1 for ci in range(data.ncon)
            if (data.contact[ci].geom1 == tgt_gid and data.contact[ci].geom2 in (lf_gid, rf_gid))
            or (data.contact[ci].geom2 == tgt_gid and data.contact[ci].geom1 in (lf_gid, rf_gid))
        )
        peak_contacts = max(peak_contacts, f_cons)
        if k % 16 == 0:
            _wf()

    for _ in range(12):
        _wf()
    ff_proc.stdin.close()
    ff_proc.wait(timeout=30)
    rend.close()

    # Verify target cube placed cleanly AND all distractor cubes stayed undisturbed (< 15 mm drift)!
    tx_gt, ty_gt = pads[target_pad_idx]["xy"]
    t_xyz = data.qpos[7 * target_cube_idx:7 * target_cube_idx + 3].copy()
    t_vel = float(np.linalg.norm(data.qvel[6 * target_cube_idx:6 * target_cube_idx + 3]))
    xy_err_mm = round(math.hypot(t_xyz[0] - tx_gt, t_xyz[1] - ty_gt) * 1000.0, 2)
    lifted_m = round(max_tgt_z - (table_z + 0.032), 4)
    settled = (abs(t_xyz[2] - (table_z + 0.032)) <= 0.015) and (t_vel < 0.08)

    max_distractor_drift_mm = 0.0
    for idx, c in enumerate(cubes):
        if idx == target_cube_idx:
            continue
        d_xyz = data.qpos[7 * idx:7 * idx + 3]
        drift = math.hypot(d_xyz[0] - c["xy"][0], d_xyz[1] - c["xy"][1]) * 1000.0
        max_distractor_drift_mm = max(max_distractor_drift_mm, drift)

    distractors_clean = max_distractor_drift_mm < 15.0
    success = bool((peak_contacts >= 2) and (lifted_m >= 0.12) and (xy_err_mm <= 45.0) and settled and distractors_clean)
    return {
        "gt_success": success,
        "gt_final_xy_err_mm": xy_err_mm,
        "max_lift_m": lifted_m,
        "peak_finger_contacts": peak_contacts,
        "on_table_settled": settled,
        "max_distractor_drift_mm": round(max_distractor_drift_mm, 2),
        "distractors_undisturbed": distractors_clean,
        "mp4": str(mp4_path),
    }


CLUTTERED_M3_TASKS: List[Dict[str, Any]] = [
    {
        "task_id": "m3_01_red_cube_to_blue_pad",
        "instruction": "Pick up the RED square cube and place it onto the BLUE circular pad.",
        "cubes": [
            {"color": "RED",    "rgba": "0.90 0.12 0.12 1", "xy": (-0.24,  0.14)},
            {"color": "YELLOW", "rgba": "0.95 0.85 0.08 1", "xy": (-0.02, -0.18)},
            {"color": "PURPLE", "rgba": "0.72 0.14 0.88 1", "xy": ( 0.18,  0.14)},
        ],
        "pads": [
            {"color": "BLUE",   "rgba": "0.10 0.36 0.94 1", "xy": ( 0.24, -0.14)},
            {"color": "GREEN",  "rgba": "0.10 0.82 0.26 1", "xy": (-0.22, -0.15)},
        ],
        "gt_cube_idx": 0,
        "gt_pad_idx": 0,
    },
    {
        "task_id": "m3_02_yellow_cube_to_purple_pad",
        "instruction": "Pick up the YELLOW square cube and place it onto the PURPLE circular pad.",
        "cubes": [
            {"color": "ORANGE", "rgba": "0.95 0.44 0.08 1", "xy": (-0.22, -0.14)},
            {"color": "YELLOW", "rgba": "0.95 0.88 0.08 1", "xy": ( 0.22, -0.15)},
            {"color": "BLUE",   "rgba": "0.12 0.42 0.92 1", "xy": ( 0.00,  0.17)},
        ],
        "pads": [
            {"color": "PURPLE", "rgba": "0.74 0.14 0.88 1", "xy": (-0.24,  0.15)},
            {"color": "RED",    "rgba": "0.88 0.14 0.16 1", "xy": ( 0.20,  0.15)},
        ],
        "gt_cube_idx": 1,
        "gt_pad_idx": 0,
    },
    {
        "task_id": "m3_03_green_cube_to_red_pad",
        "instruction": "Pick up the GREEN square cube and place it onto the RED circular pad.",
        "cubes": [
            {"color": "GREEN",  "rgba": "0.10 0.82 0.28 1", "xy": (-0.24, -0.15)},
            {"color": "MAGENTA","rgba": "0.92 0.16 0.64 1", "xy": ( 0.22,  0.14)},
            {"color": "BLUE",   "rgba": "0.12 0.36 0.92 1", "xy": (-0.22,  0.16)},
        ],
        "pads": [
            {"color": "YELLOW", "rgba": "0.94 0.84 0.08 1", "xy": ( 0.02, -0.17)},
            {"color": "RED",    "rgba": "0.90 0.12 0.14 1", "xy": ( 0.25, -0.12)},
        ],
        "gt_cube_idx": 0,
        "gt_pad_idx": 1,
    },
    {
        "task_id": "m3_04_purple_cube_to_green_pad",
        "instruction": "Pick up the PURPLE square cube and place it onto the GREEN circular pad.",
        "cubes": [
            {"color": "RED",    "rgba": "0.90 0.12 0.14 1", "xy": ( 0.22, -0.16)},
            {"color": "YELLOW", "rgba": "0.95 0.86 0.08 1", "xy": (-0.22,  0.16)},
            {"color": "PURPLE", "rgba": "0.72 0.14 0.88 1", "xy": (-0.20, -0.15)},
        ],
        "pads": [
            {"color": "GREEN",  "rgba": "0.10 0.82 0.26 1", "xy": ( 0.04,  0.16)},
            {"color": "BLUE",   "rgba": "0.10 0.36 0.94 1", "xy": ( 0.24,  0.12)},
        ],
        "gt_cube_idx": 2,
        "gt_pad_idx": 0,
    },
]


def render_pre_scan_annotated(task: Dict[str, Any], out_png: Path) -> List[Dict[str, Any]]:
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


if __name__ == "__main__":
    test_dir = ROOT / "tier3_live" / "scenes_m3_cluttered_vlm"
    for t in CLUTTERED_M3_TASKS:
        cands = render_pre_scan_annotated(t, test_dir / f"{t['task_id']}_som.png")
        print(f"[{t['task_id']}] detected {len(cands)}/5 objects:", [(c["id"], c["geom_shape"], c["est_xy"]) for c in cands])
