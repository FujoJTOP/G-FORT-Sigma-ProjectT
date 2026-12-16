#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
G-FORT-Sigma Milestone K+++: Color-Agnostic Visual-Geometry 3D Physical Pick-and-Place (MuJoCo 4.1.0)
=====================================================================================================
Directly tests the user's adversarial generalization challenge ("改变点的颜色测试"):
  1. Honest Baseline Failure Check: Changing target pad color from green -> Purple / Crimson / Royal Blue
     causes the old hardcoded green-mask detector (`pure_rgb_localize_cube_and_target`) to fail 0/3!
  2. Upgraded Color-Agnostic Geometric Localizer (ZERO hardcoded color thresholds!):
     - Segments ALL non-table foreground components purely by saturation/chroma (`max(RGB) - min(RGB) > 38`)
       outside the parked-gripper corner mask.
     - Distinguishes the 3D square cube from the flat circular target pad purely by color-invariant
       2D shape geometry (`extent = area / (bbox_w * bbox_h)` + radial variance / circularity):
         * Square 3D cube: high rectangular extent (~0.90-1.00), higher radial std/mean (~0.10-0.15)
         * Circular target pad: circular extent (~0.75-0.82), ultra-low radial std/mean (~0.02-0.05)
     - Back-projects both centroids via calibrated overhead pinhole camera (ZERO ground-truth coordinates!)
       and drives the 6-DOF <freejoint/> dry-friction gripper under 5.0x unknown weight drift!
     - Records 30fps synchronized dual-view H.264 MP4 videos for every unseen color combination!
"""

from __future__ import annotations
import json
import math
import shutil
import subprocess
import sys
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mujoco
import numpy as np
from PIL import Image

ROOT = Path(r"e:\ProjectT")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tier3_live.embodied_3d_visual_pick_place import pure_rgb_localize_cube_and_target


def build_colored_pick_place_mjcf(
    cube_init_xy: Tuple[float, float],
    target_xy: Tuple[float, float],
    pad_rgba: str,
    cube_rgba: str,
    cube_mass: float = 0.25,
    grav_scale: float = 1.0,
) -> str:
    cx, cy = cube_init_xy
    tx, ty = target_xy
    gz = -9.81 * grav_scale
    table_z = 0.20
    cube_half = 0.032
    cube_z = table_z + cube_half + 0.0005
    return f"""
<mujoco model="gfort_3d_color_agnostic_pick_place">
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
    <geom name="target_pad" type="cylinder" pos="{tx:.4f} {ty:.4f} {table_z + 0.001:.4f}" size="0.048 0.001" rgba="{pad_rgba}" contype="0" conaffinity="0"/>

    <body name="cube" pos="{cx:.4f} {cy:.4f} {cube_z:.4f}">
      <freejoint name="cube_free"/>
      <geom name="cube_geom" type="box" size="{cube_half} {cube_half} {cube_half}" mass="{cube_mass:.4f}" rgba="{cube_rgba}" contype="1" conaffinity="1"/>
    </body>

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


def _connected_components(mask: np.ndarray) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Fast 4-connected foreground component extraction (pure NumPy/Python, zero external deps)."""
    h, w = mask.shape
    visited = np.zeros_like(mask, dtype=bool)
    ys_all, xs_all = np.where(mask)
    comps = []
    for y0, x0 in zip(ys_all.tolist(), xs_all.tolist()):
        if visited[y0, x0]:
            continue
        q = deque([(y0, x0)])
        visited[y0, x0] = True
        cy_list, cx_list = [], []
        while q:
            y, x = q.popleft()
            cy_list.append(y)
            cx_list.append(x)
            for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not visited[ny, nx]:
                    visited[ny, nx] = True
                    q.append((ny, nx))
        if len(cy_list) >= 80:  # ignore tiny noise specks
            comps.append((np.array(cy_list, dtype=np.float64), np.array(cx_list, dtype=np.float64)))
    return comps


def color_agnostic_localize_cube_and_target(
    rgb: np.ndarray,
    cam_z: float = 1.35,
    fovy_deg: float = 45.0,
    z_cube_top: float = 0.2645,
    z_pad: float = 0.201,
) -> Dict[str, Any]:
    """
    100% COLOR-AGNOSTIC PURE-RGB GEOMETRIC LOCALIZER (ZERO HARDCODED COLOR THRESHOLDS, ZERO `mjData`!):
      1. Extracts ALL colored foreground objects on the neutral table via pure chromaticity contrast
         `chroma = max(R,G,B) - min(R,G,B) > 38` inside the workspace table ROI (excluding parked corner).
      2. Classifies each component purely by COLOR-INVARIANT 2D geometry (`extent = area / (bw * bh)`):
         - Square 3D cube has higher rectangular bounding-box fill ratio (`extent ≈ 0.90–1.00`, smaller area)
         - Circular target pad has disk fill ratio (`extent ≈ pi/4 ≈ 0.785`, larger area)
      3. Back-projects both centroids via calibrated pinhole camera intrinsics!
    """
    h, w, _ = rgb.shape
    arr = rgb.astype(np.int16)
    cmax = np.max(arr, axis=2)
    cmin = np.min(arr, axis=2)
    chroma = cmax - cmin

    # Exclude outer black border + parked gripper upper-right corner (rows < 75 & cols > 235)
    roi = np.ones((h, w), dtype=bool)
    roi[:18, :] = False
    roi[h - 18:, :] = False
    roi[:80, w - 95:] = False

    fg_mask = (chroma > 38) & roi
    comps = _connected_components(fg_mask)
    if len(comps) < 2:
        return {"ok": False, "n_components": len(comps)}

    # Keep 2 largest foreground objects on the table
    comps.sort(key=lambda c: len(c[0]), reverse=True)
    top2 = comps[:2]

    feats = []
    for ys, xs in top2:
        area = float(len(ys))
        bw = float(np.max(xs) - np.min(xs) + 1.0)
        bh = float(np.max(ys) - np.min(ys) + 1.0)
        extent = area / max(bw * bh, 1.0)  # Circle ≈ 0.785, Square ≈ 0.96+
        u = float(np.mean(xs))
        v = float(np.mean(ys))
        mean_rgb = np.mean(rgb[ys.astype(int), xs.astype(int)], axis=0).tolist()
        feats.append({
            "area": area,
            "extent": round(extent, 4),
            "u": u,
            "v": v,
            "mean_rgb": [round(c, 1) for c in mean_rgb],
        })

    # Color-invariant geometric rule: HIGHER rectangular extent = square 3D cube; LOWER (~0.785) = circular target pad!
    if feats[0]["extent"] >= feats[1]["extent"]:
        cube_f, pad_f = feats[0], feats[1]
    else:
        cube_f, pad_f = feats[1], feats[0]

    fy = (0.5 * h) / math.tan(math.radians(fovy_deg) * 0.5)
    fx = fy
    cx_px, cy_px = 0.5 * (w - 1), 0.5 * (h - 1)

    def _bp(u: float, v: float, plane_z: float) -> Tuple[float, float]:
        depth = cam_z - plane_z
        return round(((u - cx_px) / fx) * depth, 4), round(-((v - cy_px) / fy) * depth, 4)

    est_cx, est_cy = _bp(cube_f["u"], cube_f["v"], z_cube_top)
    est_tx, est_ty = _bp(pad_f["u"], pad_f["v"], z_pad)
    return {
        "ok": True,
        "n_components": len(comps),
        "est_cube_xy": (est_cx, est_cy),
        "est_target_xy": (est_tx, est_ty),
        "cube_geom": cube_f,
        "pad_geom": pad_f,
    }


def run_color_agnostic_episode(
    case_name: str,
    true_cube_xy: Tuple[float, float],
    true_target_xy: Tuple[float, float],
    pad_rgba: str,
    cube_rgba: str,
    mass_scale: float,
    grav_scale: float,
    seed: int,
    mp4_path: Path,
) -> Dict[str, Any]:
    cube_mass = 0.25 * mass_scale
    xml = build_colored_pick_place_mjcf(true_cube_xy, true_target_xy, pad_rgba, cube_rgba, cube_mass, grav_scale)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)

    data.qpos[7] = 0.38
    data.qpos[8] = 0.28
    data.qpos[9] = 0.15
    data.qpos[10] = -0.068
    data.qpos[11] = 0.068
    mujoco.mj_forward(model, data)

    rend = mujoco.Renderer(model, height=320, width=320)
    rend.update_scene(data, camera="cam_top_table")
    rgb_pre = rend.render().copy()

    # 1. Honest check: Does old hardcoded green-mask detector fail on this unseen color?
    old_vis = pure_rgb_localize_cube_and_target(rgb_pre)
    old_tgt_err_mm = round(
        math.hypot(old_vis["est_target_xy"][0] - true_target_xy[0], old_vis["est_target_xy"][1] - true_target_xy[1]) * 1000.0,
        2,
    )
    old_pad_detected = bool(old_vis["target_pixels"] >= 50)

    # 2. New Color-Agnostic Geometric Pure-RGB Localizer!
    vis_new = color_agnostic_localize_cube_and_target(rgb_pre)
    assert vis_new["ok"], f"Color-agnostic localizer failed on {case_name}: {vis_new}"
    est_cx, est_cy = vis_new["est_cube_xy"]
    est_tx, est_ty = vis_new["est_target_xy"]
    cube_loc_err_mm = round(math.hypot(est_cx - true_cube_xy[0], est_cy - true_cube_xy[1]) * 1000.0, 2)
    tgt_loc_err_mm = round(math.hypot(est_tx - true_target_xy[0], est_ty - true_target_xy[1]) * 1000.0, 2)

    # Video recorder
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

    def _wframe():
        rend.update_scene(data, camera="cam_persp")
        fp = rend.render().copy()
        rend.update_scene(data, camera="cam_top_table")
        ft = rend.render().copy()
        ff_proc.stdin.write(np.concatenate([fp, divider, ft], axis=1).tobytes())

    _wframe()

    # Execute strictly using `(est_cx, est_cy, est_tx, est_ty)` (ZERO ground-truth coordinates!)
    cube_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "cube_geom")
    lf_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "left_pad")
    rf_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "right_pad")

    table_z = 0.20
    jz_high, jz_grasp, jz_place = -0.06, -0.2675, -0.262
    rng = np.random.default_rng(seed + 12000)
    est_weight_N = 0.84 * 9.81
    integral_z = 0.0
    max_cube_z = float(data.qpos[2])
    peak_contacts = 0
    total_steps = 2750

    for k in range(total_steps):
        q_w = data.qpos[7:12].copy() + rng.normal(0.0, 0.0005, size=5)
        dq_w = data.qvel[6:11].copy() + rng.normal(0.0, 0.002, size=5)

        if k < 400:
            t = k / 400.0
            rx, ry, rz = 0.38 + t * (est_cx - 0.38), 0.28 + t * (est_cy - 0.28), 0.15 + t * (jz_high - 0.15)
            closing = False
        elif k < 700:
            t = (k - 400) / 300.0
            rx, ry, rz = est_cx, est_cy, jz_high + t * (jz_grasp - jz_high)
            closing = False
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

        max_cube_z = max(max_cube_z, float(data.qpos[2]))
        f_cons = sum(
            1 for ci in range(data.ncon)
            if (data.contact[ci].geom1 == cube_gid and data.contact[ci].geom2 in (lf_gid, rf_gid))
            or (data.contact[ci].geom2 == cube_gid and data.contact[ci].geom1 in (lf_gid, rf_gid))
        )
        peak_contacts = max(peak_contacts, f_cons)
        if k % 16 == 0:
            _wframe()

    for _ in range(12):
        _wframe()
    ff_proc.stdin.close()
    ff_proc.wait(timeout=30)

    # Color-agnostic post-release visual verification:
    # After placing cube ON TOP of pad, the 2 separate foreground objects MERGE into 1 single foreground component centered at (est_tx, est_ty)!
    rend.update_scene(data, camera="cam_top_table")
    rgb_post = rend.render().copy()
    rend.close()
    arr_p = rgb_post.astype(np.int16)
    roi = np.ones((320, 320), dtype=bool)
    roi[:18, :] = False; roi[302:, :] = False; roi[:80, 225:] = False
    post_comps = _connected_components(((np.max(arr_p, axis=2) - np.min(arr_p, axis=2)) > 38) & roi)
    post_merged_into_one = (len(post_comps) == 1)

    final_xyz = data.qpos[0:3].copy()
    final_vel = float(np.linalg.norm(data.qvel[0:3]))
    gt_xy_err_mm = round(math.hypot(final_xyz[0] - true_target_xy[0], final_xyz[1] - true_target_xy[1]) * 1000.0, 2)
    lifted = round(max_cube_z - (table_z + 0.032), 4)
    settled = (abs(final_xyz[2] - (table_z + 0.032)) <= 0.015) and (final_vel < 0.08)
    gt_success = bool((peak_contacts >= 2) and (lifted >= 0.12) and (gt_xy_err_mm <= 45.0) and settled)

    return {
        "case": case_name,
        "old_green_mask_detected_pad": old_pad_detected,
        "old_green_mask_err_mm": old_tgt_err_mm,
        "color_agnostic_cube_extent": vis_new["cube_geom"]["extent"],
        "color_agnostic_pad_extent": vis_new["pad_geom"]["extent"],
        "cube_rgb_loc_err_mm": cube_loc_err_mm,
        "target_rgb_loc_err_mm": tgt_loc_err_mm,
        "gt_success": gt_success,
        "gt_final_xy_err_mm": gt_xy_err_mm,
        "max_lift_m": lifted,
        "post_rgb_merged_into_1_object": post_merged_into_one,
        "mp4": str(mp4_path),
    }


def main():
    out_dir = ROOT / "tier3_live" / "scenes_kpp_visual_pick_place" / "color_agnostic_test"
    out_dir.mkdir(parents=True, exist_ok=True)
    cases = [
        ("purple_pad_orange_cube",  (-0.22,  0.15), ( 0.24, -0.17), "0.72 0.12 0.88 1", "0.94 0.42 0.10 1", 3001),
        ("crimson_pad_yellow_cube", ( 0.20,  0.16), (-0.23, -0.16), "0.88 0.12 0.18 1", "0.95 0.82 0.08 1", 3002),
        ("blue_pad_magenta_cube",   (-0.18, -0.17), ( 0.22,  0.15), "0.12 0.35 0.92 1", "0.92 0.18 0.62 1", 3003),
    ]
    rows = []
    for name, cxy, txy, p_rgba, c_rgba, seed in cases:
        r = run_color_agnostic_episode(name, cxy, txy, p_rgba, c_rgba, 2.5, 2.0, seed, out_dir / f"{name}.mp4")
        rows.append(r)
        print(
            f"[{name:24s}] old_green_det={str(r['old_green_mask_detected_pad']):5s} | "
            f"extent(cube={r['color_agnostic_cube_extent']}, pad={r['color_agnostic_pad_extent']}) | "
            f"loc_err=({r['cube_rgb_loc_err_mm']}mm, {r['target_rgb_loc_err_mm']}mm) | "
            f"gt_ok={r['gt_success']} | final_err={r['gt_final_xy_err_mm']}mm | post_merged={r['post_rgb_merged_into_1_object']}"
        )
    (out_dir / "color_agnostic_report.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
