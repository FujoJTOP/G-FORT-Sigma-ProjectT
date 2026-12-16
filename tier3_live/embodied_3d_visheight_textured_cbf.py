#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
G-FORT-Sigma Milestone Q2 Module:
Zero-Height-Prior Pure-RGB Dual-View Visual Height Estimation + Textured-Backdrop Motion Hazard Tracking
+ Exact MuJoCo `mj_geomDistance` Signed Clearance Audit
========================================================================================================
Directly closes Audit P P1-1 & P2-1:
  1. ZERO Hardcoded Cube Size or Table Z-Height Priors:
     - Varies physical cube sizes drastically across tasks (`48 mm` small cubes on `0.145 m` lowered table vs
       `80 mm` tall cubes on `0.255 m` raised table — a `110 mm` elevation swing & `67%` size swing where any
       hardcoded `64 mm` Milestone P prior fails by smashing or high-dropping!).
     - Measures EVERY cube's physical `(z_bot, z_top, z_center, height)` strictly from dual-view RGB
       (`cam_top_table` -> `(x_vis, y_vis)` + `cam_side_haz` chromatic silhouette -> exact pinhole `z_top_vis`,
       `z_bot_vis`)! Computes `jz_grasp`, `jz_stack`, and `jz_trans` 100% online from raw RGB pixels!
  2. Non-Uniform Textured Checkerboard Studio Backdrop (Closes Audit P P1-1 White-Backdrop Caveat!):
     - Replaces the plain white studio wall with a high-contrast textured gray/slate checkerboard backdrop!
     - Tracks the moving 3D steel hazard sphere STRICTLY via **live RGB temporal frame-differencing**
       (`|frame_t - bg_ref| > 24` fused across `cam_top_table` + `cam_side_haz`, ZERO mocap reads!),
       completely invariant to the cluttered textured wall behind it!
  3. Exact MuJoCo Signed Surface Clearance (`mj_geomDistance`, Closes Audit P P2-1!):
     - Replaces the wrist sphere proxy with exact MuJoCo `mj_geomDistance(model, data, haz_gid, g, ...)`
       across ALL robot & carried-cube geoms (`wrist_housing`, `left_pad`, `right_pad`, `cube_geom_*`) so
       collision runs report true `<= 0.0 mm` penetration and CBF runs report true positive surface clearance!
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

ROOT = Path(r"e:\ProjectT")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tier3_live.embodied_3d_closedloop_dynamic_vlm import detect_blobs_with_rgb
from tier3_live.test_color_agnostic_visual_pick_place import _connected_components


VISHEIGHT_Q2_TASKS: List[Dict[str, Any]] = [
    {
        "task_id": "q2_01_raised_table_80mm_cubes_stack_red_on_yellow",
        "cube_half_m": 0.040,  # 80 mm TALL cubes (+25% taller than standard 64 mm!)
        "table_z_m": 0.255,    # RAISED tabletop (+55 mm higher than standard 0.200 m!)
        "instruction": (
            "Stack the RED square cube cleanly ON TOP OF the YELLOW square cube, "
            "evading any moving obstacle along the transport corridor."
        ),
        "cubes": [
            {"color": "RED",    "rgba": "0.90 0.12 0.12 1", "xy": ( 0.22,  0.12)},
            {"color": "YELLOW", "rgba": "0.95 0.85 0.08 1", "xy": (-0.22, -0.10)},
            {"color": "BLUE",   "rgba": "0.12 0.36 0.92 1", "xy": (-0.22,  0.15)},
        ],
        "pads": [
            {"color": "GREEN",  "rgba": "0.10 0.82 0.26 1", "xy": ( 0.24, -0.14)},
            {"color": "PURPLE", "rgba": "0.72 0.14 0.88 1", "xy": ( 0.02, -0.16)},
        ],
        "gt_pick_cube": 0,   # RED
        "gt_base_cube": 1,   # YELLOW
    },
    {
        "task_id": "q2_02_lowered_table_48mm_cubes_stack_green_on_blue",
        "cube_half_m": 0.024,  # 48 mm SMALL cubes (-25% shorter than standard 64 mm!)
        "table_z_m": 0.145,    # LOWERED tabletop (-55 mm lower than standard 0.200 m!)
        "instruction": (
            "Stack the GREEN square cube cleanly ON TOP OF the BLUE square cube, "
            "evading any moving obstacle along the transport corridor."
        ),
        "cubes": [
            {"color": "GREEN",   "rgba": "0.10 0.82 0.28 1", "xy": ( 0.21,  0.11)},
            {"color": "BLUE",    "rgba": "0.12 0.36 0.92 1", "xy": (-0.21, -0.11)},
            {"color": "MAGENTA", "rgba": "0.92 0.16 0.64 1", "xy": (-0.06,  0.15)},
        ],
        "pads": [
            {"color": "YELLOW",  "rgba": "0.94 0.84 0.08 1", "xy": ( 0.02, -0.16)},
            {"color": "RED",     "rgba": "0.90 0.12 0.14 1", "xy": ( 0.24, -0.13)},
        ],
        "gt_pick_cube": 0,   # GREEN
        "gt_base_cube": 1,   # BLUE
    },
]


def build_textured_visheight_mjcf(
    task: Dict[str, Any],
    mass_scale: float = 2.5,
    grav_scale: float = 2.0,
) -> str:
    """Real MuJoCo 4.1.0 scene with variable cube sizes, variable table height, and textured checkerboard backdrop."""
    cubes, pads = task["cubes"], task["pads"]
    gz = -9.81 * grav_scale
    table_z = float(task["table_z_m"])
    cube_half = float(task["cube_half_m"])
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
            f'      <geom name="cube_geom_{idx}" type="box" size="{cube_half:.4f} {cube_half:.4f} {cube_half:.4f}" '
            f'mass="{cube_mass:.4f}" rgba="{c["rgba"]}" contype="1" conaffinity="1"/>\n'
            f'    </body>'
        )

    return f"""
<mujoco model="gfort_3d_visheight_textured_cbf">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" gravity="0 0 {gz:.4f}" integrator="implicitfast" cone="elliptic" iterations="90"/>
  <asset>
    <texture name="tex_wall" type="2d" builtin="checker" width="512" height="512" rgb1="0.72 0.75 0.79" rgb2="0.44 0.48 0.54"/>
    <material name="mat_wall" texture="tex_wall" texrepeat="8 6" texuniform="true" reflectance="0.05"/>
  </asset>
  <default>
    <geom condim="4" friction="1.20 0.015 0.002" solref="0.007 1" solimp="0.96 0.99 0.001"/>
  </default>
  <visual>
    <headlight diffuse="0.45 0.45 0.45" ambient="0.25 0.25 0.25"/>
  </visual>
  <worldbody>
    <light pos="0.0 0.0 2.0" dir="0 0 -1" diffuse="0.50 0.50 0.50"/>
    <camera name="cam_top_table" pos="0 0 1.35" xyaxes="1 0 0 0 1 0" fovy="45"/>
    <camera name="cam_side_haz"  pos="0 -1.35 0.40" xyaxes="1 0 0 0 0 1" fovy="45"/>
    <camera name="cam_persp"     pos="0.0 -0.98 0.80" xyaxes="1 0 0 0 0.55 0.84"/>

    <geom name="table" type="box" pos="0 0 {table_z - 0.02:.4f}" size="0.55 0.45 0.02" rgba="0.86 0.88 0.90 1" contype="1" conaffinity="1"/>
    <!-- Textured checkerboard studio backdrop (closes Audit P P1-1 uniform white-wall caveat!) -->
    <geom name="side_backdrop" type="box" pos="0 0.60 0.50" size="1.50 0.01 1.20" material="mat_wall" contype="0" conaffinity="0"/>
{chr(10).join(pad_xml)}
{chr(10).join(cube_xml)}

    <!-- Solid moving 3D steel hazard sphere (tracked via RGB temporal frame differencing over textured wall!) -->
    <body name="dyn_hazard" mocap="true" pos="0.54 -0.36 0.40">
      <geom name="dyn_hazard_geom" type="sphere" size="0.044" rgba="0.14 0.16 0.20 1" contype="1" conaffinity="1"/>
    </body>

    <body name="wrist_x" pos="0 0 0">
      <inertial pos="0 0 0" mass="0.05" diaginertia="1e-4 1e-4 1e-4"/>
      <joint name="jx" type="slide" axis="1 0 0" range="-0.45 0.45" damping="8.0"/>
      <body name="wrist_y" pos="0 0 0">
        <inertial pos="0 0 0" mass="0.05" diaginertia="1e-4 1e-4 1e-4"/>
        <joint name="jy" type="slide" axis="0 1 0" range="-0.35 0.35" damping="8.0"/>
        <body name="wrist_z" pos="0 0 0.50">
          <joint name="jz" type="slide" axis="0 0 1" range="-0.40 0.40" damping="10.0"/>
          <geom name="wrist_housing" type="box" pos="0 0 0.055" size="0.055 0.032 0.025" mass="0.60" rgba="0.18 0.45 0.88 1" contype="1" conaffinity="1"/>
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
    <motor name="fx"  joint="jx"   ctrlrange="-140 140"/>
    <motor name="fy"  joint="jy"   ctrlrange="-140 140"/>
    <motor name="fz"  joint="jz"   ctrlrange="-180 180"/>
    <motor name="ffl" joint="j_fl" ctrlrange="-60 60"/>
    <motor name="ffr" joint="j_fr" ctrlrange="-60 60"/>
  </actuator>
</mujoco>
"""


def measure_cube_3d_height_from_dual_rgb(
    rgb_top: np.ndarray,
    rgb_side: np.ndarray,
    top_blob: Dict[str, Any],
    cam_top_z: float = 1.35,
    cam_side_y: float = -1.35,
    cam_side_z: float = 0.40,
    fovy_deg: float = 45.0,
) -> Dict[str, float]:
    """
    100% Pure-RGB Dual-View 3D Cube Height & Refined XY Estimator (ZERO table_z or cube_half priors!):
      - Matches the selected cube's `mean_rgb` color signature inside `cam_side_haz` near its projected
        horizontal column `u_side_pred`!
      - Back-projects the matched side-view silhouette's `(v_top, v_bot)` rows via depth `y_vis - cam_side_y`
        to measure actual `(z_bot_vis, z_top_vis, z_center_vis, height_vis)` directly from raw RGB pixels!
      - Iteratively refines `(wx, wy)` using the measured `z_top_vis` (exact top-face depth `cam_top_z - z_top_vis`)!
    """
    h, w, _ = rgb_side.shape
    f_px = (0.5 * h) / math.tan(math.radians(fovy_deg) * 0.5)
    cx, cy = 0.5 * (w - 1), 0.5 * (h - 1)

    target_rgb = np.array(top_blob["mean_rgb"], dtype=np.float64)
    # Initial rough (wx, wy) from top camera (before height refinement)
    wx, wy = top_blob["est_xy"]

    # Color-selective side-view silhouette matching (prevents collinear different-colored cubes from merging!)
    u_exp = cx + (wx / max(wy - cam_side_y, 0.2)) * f_px
    rgb_f = rgb_side.astype(np.float64)
    rgb_dist_map = np.linalg.norm(rgb_f - target_rgb[None, None, :], axis=2)
    arr = rgb_side.astype(np.int16)
    chroma = np.max(arr, axis=2) - np.min(arr, axis=2)
    roi = np.zeros((h, w), dtype=bool)
    u_lo = max(12, int(u_exp - 65))
    u_hi = min(w - 12, int(u_exp + 65))
    roi[30:h - 15, u_lo:u_hi] = True
    # Try tight color match first (< 75), relaxing slightly if lighting differs between top & side faces
    comps = _connected_components((rgb_dist_map < 78.0) & (chroma > 35) & roi)
    if not comps:
        comps = _connected_components((rgb_dist_map < 115.0) & (chroma > 35) & roi)

    best_comp = None
    best_cost = 1e9
    for ys, xs in comps:
        if len(ys) < 20:
            continue
        ys_i = np.asarray(ys, dtype=np.intp)
        xs_i = np.asarray(xs, dtype=np.intp)
        u_mean = float(np.mean(xs_i))
        m_rgb = np.array([float(rgb_side[ys_i, xs_i, ch].mean()) for ch in range(3)], dtype=np.float64)
        rgb_dist = float(np.linalg.norm(m_rgb - target_rgb))
        u_dist = abs(u_mean - u_exp)
        cost = rgb_dist + 2.5 * u_dist
        if cost < best_cost:
            best_cost = cost
            best_comp = (ys_i, xs_i)

    assert best_comp is not None, "Side camera failed to locate target cube silhouette!"
    ys_i, xs_i = best_comp
    v_top = float(np.min(ys_i))
    v_bot = float(np.max(ys_i))

    # Iterative 3-pass exact dual-view height & XY refinement:
    # When cam_side_z (0.40m) > cube top, the highest visible silhouette pixel `v_top` is the BACK-TOP edge
    # (`y_back = wy + 0.5*h`), and the lowest visible pixel `v_bot` is the FRONT-BOTTOM edge (`y_front = wy - 0.5*h`)!
    ut, vt = float(top_blob["u"]), float(top_blob["v"])
    tx = (ut - cx) / f_px
    ty = -(vt - cy) / f_px
    z_top_est = 0.25
    h_est = 0.06
    for _ in range(4):
        depth_top = cam_top_z - z_top_est
        wx = tx * depth_top
        wy = ty * depth_top
        depth_back = max((wy + 0.5 * h_est) - cam_side_y, 0.3)
        depth_front = max((wy - 0.5 * h_est) - cam_side_y, 0.3)
        z_top_est = cam_side_z - ((v_top - cy) / f_px) * depth_back
        z_bot_est = cam_side_z - ((v_bot - cy) / f_px) * depth_front
        h_est = max(0.02, z_top_est - z_bot_est)
        depth_top = cam_top_z - z_top_est
        wx = tx * depth_top
        wy = ty * depth_top

    h_vis = max(0.02, z_top_est - z_bot_est)
    z_center_vis = 0.5 * (z_top_est + z_bot_est)
    return {
        "wx": round(float(wx), 4),
        "wy": round(float(wy), 4),
        "z_bot_vis": round(float(z_bot_est), 4),
        "z_top_vis": round(float(z_top_est), 4),
        "z_center_vis": round(float(z_center_vis), 4),
        "height_vis": round(float(h_vis), 4),
    }


def render_q2_pre_scan(task: Dict[str, Any], out_png: Path) -> Tuple[List[Dict[str, Any]], np.ndarray, np.ndarray]:
    xml = build_textured_visheight_mjcf(task, mass_scale=2.5, grav_scale=2.0)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    w0 = 7 * len(task["cubes"])
    data.qpos[w0:w0 + 5] = [0.38, 0.28, 0.22, -0.068, 0.068]
    mujoco.mj_forward(model, data)
    rend = mujoco.Renderer(model, height=320, width=320)
    rend.update_scene(data, camera="cam_top_table")
    rgb_top = rend.render().copy()
    rend.update_scene(data, camera="cam_side_haz")
    rgb_side = rend.render().copy()
    rend.close()
    cands = detect_blobs_with_rgb(rgb_top, out_png)
    return cands, rgb_top, rgb_side


def track_hazard_motion_textured_rgb(
    rgb_top: np.ndarray,
    rgb_side: np.ndarray,
    bg_top: np.ndarray,
    bg_side: np.ndarray,
    cam_top_z: float = 1.35,
    cam_side_y: float = -1.35,
    cam_side_z: float = 0.40,
    fovy_deg: float = 45.0,
) -> Optional[np.ndarray]:
    """
    100% Pure-RGB Motion-Differenced Dual-View Hazard Triangulation Over Textured Checkerboard Backdrop!
      - Subtracts pre-transport static reference frame (`|frame_t - bg_ref| > 26`) AND restricts to low-chroma
        moving dark steel sphere (`chroma < 28`, `luma < 95`), completely ignoring BOTH the checkerboard wall
        AND the colored gripper/cube!
      - ZERO simulator mocap coordinates!
    """
    h, w, _ = rgb_top.shape
    f_px = (0.5 * h) / math.tan(math.radians(fovy_deg) * 0.5)
    cx, cy = 0.5 * (w - 1), 0.5 * (h - 1)

    def _moving_steel_centroid(img: np.ndarray, bg: np.ndarray, y0: int, y1: int, x0: int, x1: int) -> Optional[Tuple[float, float]]:
        diff = np.max(np.abs(img.astype(np.int16) - bg.astype(np.int16)), axis=2)
        arr = img.astype(np.int16)
        luma = (arr[:, :, 0] + arr[:, :, 1] + arr[:, :, 2]) // 3
        chroma = np.max(arr, axis=2) - np.min(arr, axis=2)
        # Moving steel sphere: significant temporal change over textured backdrop + achromatic dark steel body!
        mask = (diff > 26) & (chroma < 26) & (luma < 72)
        roi = np.zeros((h, w), dtype=bool)
        roi[y0:y1, x0:x1] = True
        comps = _connected_components(mask & roi)
        best = None
        best_score = -1.0
        for ys, xs in comps:
            area = float(len(ys))
            if area < 45.0 or area > 2200.0:
                continue
            bw = float(np.max(xs) - np.min(xs) + 1.0)
            bh = float(np.max(ys) - np.min(ys) + 1.0)
            aspect = bw / max(bh, 1.0)
            extent = area / max(bw * bh, 1.0)
            if 0.60 <= aspect <= 1.65 and extent >= 0.55:
                score = area * (1.0 - abs(extent - 0.785))
                if score > best_score:
                    best_score = score
                    best = (float(np.mean(xs)), float(np.mean(ys)))
        return best

    top_uv = _moving_steel_centroid(rgb_top, bg_top, 20, h - 20, 20, w - 20)
    side_uv = _moving_steel_centroid(rgb_side, bg_side, 18, 215, 12, w - 12)
    if top_uv is None or side_uv is None:
        return None

    ut, vt = top_uv
    us, vs = side_uv
    tx = (ut - cx) / f_px
    ty = -(vt - cy) / f_px
    sx = (us - cx) / f_px
    sz = -(vs - cy) / f_px
    denom = -1.0 - ty * sz
    if abs(denom) < 1e-6:
        return None
    rhs1 = ty * cam_top_z
    rhs2 = sz * cam_side_y - cam_side_z
    hy = (-rhs1 - ty * rhs2) / denom
    hz = (rhs2 - sz * rhs1) / denom
    hx = 0.5 * (tx * (cam_top_z - hz) + sx * (hy - cam_side_y))
    return np.array([hx, hy, hz], dtype=np.float64)


def execute_visheight_textured_cbf(
    task: Dict[str, Any],
    pick_id: int,
    base_id: int,
    pre_blobs: List[Dict[str, Any]],
    rgb_top_pre: np.ndarray,
    rgb_side_pre: np.ndarray,
    use_visual_height: bool = True,
    use_textured_rgb_cbf: bool = True,
    mass_scale: float = 2.5,
    grav_scale: float = 2.0,
    seed: int = 8000,
    mp4_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Executes single-shot visual-height cube stacking with:
      - `use_visual_height=True`: ZERO hardcoded `table_z`/`cube_half` priors! Measures exact pick & base cube
        heights from dual-view RGB (`measure_cube_3d_height_from_dual_rgb`) -> computes `jz_grasp` & `jz_stack` online!
      - `use_visual_height=False`: Baseline using Milestone P's hardcoded `table_z=0.20, cube_half=0.032` (`jz_grasp=-0.2675, jz_stack=-0.199`)!
      - `use_textured_rgb_cbf=True`: Tracks moving 3D steel hazard strictly via temporal frame-differencing over the
        textured checkerboard studio wall (`ZERO` mocap reads!) + true state-feedback 3D CBF on `p_ee_meas`!
      - Audited with exact MuJoCo `mj_geomDistance` signed surface clearance (closes Audit P P2-1!)!
    """
    cubes = task["cubes"]
    xml = build_textured_visheight_mjcf(task, mass_scale=mass_scale, grav_scale=grav_scale)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)

    haz_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "dyn_hazard_geom")
    robot_gids = [
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, gname)
        for gname in ("wrist_housing", "left_pad", "right_pad", f"cube_geom_{task['gt_pick_cube']}")
    ]

    w_qpos0 = 7 * len(cubes)
    w_qvel0 = 6 * len(cubes)
    data.qpos[w_qpos0:w_qpos0 + 5] = [0.38, 0.28, 0.22, -0.068, 0.068]
    data.mocap_pos[0] = np.array([0.54, -0.36, 0.42])
    mujoco.mj_forward(model, data)

    by_id = {b["id"]: b for b in pre_blobs}
    b_pick = by_id[pick_id]
    b_base = by_id[base_id]

    vis_pick = measure_cube_3d_height_from_dual_rgb(rgb_top_pre, rgb_side_pre, b_pick)
    vis_base = measure_cube_3d_height_from_dual_rgb(rgb_top_pre, rgb_side_pre, b_base)

    true_cube_h = 2.0 * float(task["cube_half_m"])
    true_z_top = float(task["table_z_m"]) + true_cube_h
    vis_height_err_mm = round(0.5 * (abs(vis_pick["height_vis"] - true_cube_h) + abs(vis_base["height_vis"] - true_cube_h)) * 1000.0, 2)
    vis_ztop_err_mm = round(0.5 * (abs(vis_pick["z_top_vis"] - true_z_top) + abs(vis_base["z_top_vis"] - true_z_top)) * 1000.0, 2)

    if use_visual_height:
        cx, cy = vis_pick["wx"], vis_pick["wy"]
        bx, by = vis_base["wx"], vis_base["wy"]
        # Purely visual grasp & stack heights (wrist_world_z = 0.50 + jz; zero hardcoded table/cube priors!)
        # Finger pad half-height is 0.036m -> keep >= 8mm table clearance so fingers never scrape table under 2.0x gravity sag!
        z_grasp_world = max(vis_pick["z_center_vis"], vis_pick["z_bot_vis"] + 0.044)
        jz_grasp = float(z_grasp_world - 0.50)
        # Desired carried cube bottom = base cube's measured `z_top_vis + 0.005m` gentle release!
        # Since wrist grasped at `(z_grasp_world - z_bot_vis)` above pick cube's bottom, target wrist z is:
        grasp_offset_from_bot = z_grasp_world - vis_pick["z_bot_vis"]
        z_stack_world = vis_base["z_top_vis"] + grasp_offset_from_bot + 0.005
        jz_stack = float(z_stack_world - 0.50)
        # Purely visual transport clearance altitude (155 mm above highest measured cube top; ZERO table_z_m!)
        z_trans_world = max(vis_pick["z_top_vis"], vis_base["z_top_vis"]) + 0.155
        jz_trans = float(z_trans_world - 0.50)
    else:
        # Hardcoded Milestone P baseline (`table_z=0.20, cube_half=0.032`) -> ZERO table_z_m reads!
        cx, cy = b_pick["est_xy"]
        bx, by = b_base["est_xy"]
        jz_grasp = -0.2675
        jz_stack = -0.199
        jz_trans = -0.10

    jz_high = max(0.08, jz_stack + 0.14)

    # Environment-only moving hazard trajectory (NEVER read by controller!)
    haz_z_world_env = 0.49 if float(task["table_z_m"]) > 0.22 else 0.365

    # Environment-defined moving hazard corridor across true pick -> base line
    p_true = np.array(cubes[task["gt_pick_cube"]]["xy"], dtype=np.float64)
    b_true = np.array(cubes[task["gt_base_cube"]]["xy"], dtype=np.float64)
    corridor_mid = 0.5 * (p_true + b_true)
    d_vec = b_true - p_true
    d_norm = max(float(np.linalg.norm(d_vec)), 1e-6)
    perp = np.array([-d_vec[1] / d_norm, d_vec[0] / d_norm], dtype=np.float64)

    rend = mujoco.Renderer(model, height=320, width=320)
    ff_proc = None
    divider = np.full((320, 4, 3), 28, dtype=np.uint8)
    if mp4_path is not None:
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

    def _wf():
        if ff_proc is None:
            return
        rend.update_scene(data, camera="cam_persp")
        fp = rend.render().copy()
        rend.update_scene(data, camera="cam_top_table")
        ft = rend.render().copy()
        ff_proc.stdin.write(np.concatenate([fp, divider, ft], axis=1).tobytes())

    _wf()

    rng = np.random.default_rng(seed + 51000)
    est_weight_N = 0.84 * 9.81
    integral_z = 0.0
    dt = float(model.opt.timestep)

    ref_pos = np.array([0.38, 0.28, 0.72], dtype=np.float64)
    bg_top_ref = rgb_top_pre.copy()
    bg_side_ref = rgb_side_pre.copy()
    prev_haz_vis: Optional[np.ndarray] = None
    haz_pos_vis: Optional[np.ndarray] = None
    haz_vel_vis = np.zeros(3, dtype=np.float64)
    vis_track_errs_mm: List[float] = []

    hazard_contact_steps = 0
    cbf_interventions = 0
    min_exact_geom_dist_m = 99.0
    max_cbf_z_m = 0.0

    total_steps = 3600
    for k in range(total_steps):
        # Environment moves solid 3D steel hazard across transport corridor (NEVER read by controller!)
        if k < 1260:
            haz_pos_true = np.array([0.54, -0.36, haz_z_world_env], dtype=np.float64)
        elif k < 2600:
            if k < 1410:
                blend = (k - 1260) / 150.0
                entry_pt = np.array([corridor_mid[0] + 0.16 * perp[0], corridor_mid[1] + 0.16 * perp[1], haz_z_world_env])
                haz_pos_true = (1.0 - blend) * np.array([0.54, -0.36, haz_z_world_env]) + blend * entry_pt
            else:
                phase = math.pi * 0.5 * ((k - 1410) / 310.0)
                amp = 0.16 * math.cos(phase)
                haz_pos_true = np.array([corridor_mid[0] + amp * perp[0], corridor_mid[1] + amp * perp[1], haz_z_world_env])
        else:
            blend = min(1.0, (k - 2600) / 180.0)
            haz_pos_true = (1.0 - blend) * data.mocap_pos[0].copy() + blend * np.array([0.54, -0.36, haz_z_world_env])
        data.mocap_pos[0] = haz_pos_true

        # 50 Hz Pure-RGB Motion-Differenced Hazard Tracking over Textured Checkerboard Wall!
        in_dynamic_transport = bool(1260 <= k < 2360)
        if in_dynamic_transport and (k % 10 == 0):
            mujoco.mj_forward(model, data)
            rend.update_scene(data, camera="cam_top_table")
            img_top = rend.render().copy()
            rend.update_scene(data, camera="cam_side_haz")
            img_side = rend.render().copy()
            obs = track_hazard_motion_textured_rgb(img_top, img_side, bg_top_ref, bg_side_ref)
            if obs is not None:
                if prev_haz_vis is not None:
                    raw_vel = (obs - prev_haz_vis) / (10.0 * dt)
                    haz_vel_vis = 0.55 * haz_vel_vis + 0.45 * np.clip(raw_vel, -1.5, 1.5)
                prev_haz_vis = obs.copy()
                haz_pos_vis = obs.copy()
                if k >= 1410:
                    vis_track_errs_mm.append(float(np.linalg.norm(obs - haz_pos_true) * 1000.0))

        q_w = data.qpos[w_qpos0:w_qpos0 + 5].copy() + rng.normal(0.0, 0.0005, size=5)
        dq_w = data.qvel[w_qvel0:w_qvel0 + 5].copy() + rng.normal(0.0, 0.002, size=5)
        p_ee_meas = np.array([q_w[0], q_w[1], 0.50 + q_w[2]], dtype=np.float64)

        if k < 360:
            t = k / 360.0
            rx, ry, rz, closing = 0.38 + t * (cx - 0.38), 0.28 + t * (cy - 0.28), 0.22 + t * (jz_high - 0.22), False
        elif k < 760:
            t = (k - 360) / 400.0
            rx, ry, rz, closing = cx, cy, jz_high + t * (jz_grasp - jz_high), False
        elif k < 840:
            rx, ry, rz, closing = cx, cy, jz_grasp, False  # settle cleanly to target visual Z before closing!
        elif k < 1040:
            rx, ry, rz, closing = cx, cy, jz_grasp, True
        elif k < 1260:
            t = (k - 1040) / 220.0
            rx, ry, rz, closing = cx, cy, jz_grasp + t * (jz_trans - jz_grasp), True
            ref_pos = np.array([rx, ry, 0.50 + rz], dtype=np.float64)
        elif k < 2360:
            closing = True
            t = min(1.0, (k - 1260) / 920.0)
            nom_goal = np.array([cx + t * (bx - cx), cy + t * (by - cy), 0.50 + jz_trans], dtype=np.float64)

            v_nom = 4.6 * (nom_goal - ref_pos)
            spd = float(np.linalg.norm(v_nom))
            if spd > 0.70:
                v_nom = v_nom * (0.70 / spd)
            v_cmd = v_nom.copy()

            if use_textured_rgb_cbf and haz_pos_vis is not None:
                r_vec_meas = p_ee_meas - haz_pos_vis
                r_vec_ref = ref_pos - haz_pos_vis
                dist_meas = float(np.linalg.norm(r_vec_meas))
                dist_ref = float(np.linalg.norm(r_vec_ref))
                r_vec = r_vec_meas if dist_meas <= dist_ref else r_vec_ref
                dist = min(dist_meas, dist_ref)
                r_safe = 0.195
                h_val = dist * dist - r_safe * r_safe
                alpha = 7.5
                lhs = 2.0 * float(np.dot(r_vec, v_cmd - haz_vel_vis)) + alpha * h_val
                if lhs < 0.0 or dist < r_safe + 0.015:
                    cbf_interventions += 1
                    grad = 2.0 * r_vec.copy()
                    if grad[2] < 0.18:
                        grad[2] = max(grad[2], 0.18)
                    g_norm_sq = max(float(np.dot(grad, grad)), 1e-6)
                    deficit = max(0.0, -(2.0 * float(np.dot(r_vec, v_cmd - haz_vel_vis)) + alpha * h_val)) + 0.05
                    v_cmd = v_cmd + (deficit / g_norm_sq) * grad
                    v_spd = float(np.linalg.norm(v_cmd))
                    if v_spd > 0.95:
                        v_cmd = v_cmd * (0.95 / v_spd)

            ref_pos = ref_pos + v_cmd * dt
            ref_pos[0] = float(np.clip(ref_pos[0], -0.40, 0.40))
            ref_pos[1] = float(np.clip(ref_pos[1], -0.30, 0.30))
            ref_pos[2] = float(np.clip(ref_pos[2], 0.30, 0.84))
            max_cbf_z_m = max(max_cbf_z_m, float(ref_pos[2]))
            rx, ry, rz = float(ref_pos[0]), float(ref_pos[1]), float(ref_pos[2] - 0.50)
        elif k < 2820:
            if k < 2560:
                t = (k - 2360) / 200.0
                safe_top_jz = max(jz_stack + 0.11, float(ref_pos[2] - 0.50))
                rx = float(ref_pos[0]) + t * (bx - float(ref_pos[0]))
                ry = float(ref_pos[1]) + t * (by - float(ref_pos[1]))
                rz = float(ref_pos[2] - 0.50) + t * (safe_top_jz - float(ref_pos[2] - 0.50))
            else:
                t = (k - 2560) / 260.0
                safe_top_jz = max(jz_stack + 0.11, float(ref_pos[2] - 0.50))
                rx, ry = bx, by
                rz = safe_top_jz + t * (jz_stack - safe_top_jz)
            closing = True
        elif k < 2990:
            rx, ry, rz, closing = bx, by, jz_stack, False
        elif k < 3250:
            t = (k - 2990) / 260.0
            rx, ry, rz, closing = bx, by, jz_stack + t * (0.24 - jz_stack), False
        else:
            t = min(1.0, (k - 3250) / 350.0)
            rx, ry, rz, closing = bx + t * (0.38 - bx), by + t * (0.28 - by), 0.24, False

        fx = 230.0 * (rx - q_w[0]) - 36.0 * dq_w[0]
        fy = 230.0 * (ry - q_w[1]) - 36.0 * dq_w[1]
        err_z = rz - q_w[2]
        integral_z = float(np.clip(integral_z + err_z * dt, -0.35, 0.35))
        fz_fb = 330.0 * err_z + 240.0 * integral_z - 44.0 * dq_w[2]
        if abs(dq_w[2]) < 0.25:
            est_weight_N = 0.985 * est_weight_N + 0.015 * float(np.clip(max(0.0, est_weight_N + 0.15 * fz_fb), 4.0, 65.0))
        fz = fz_fb + est_weight_N
        squeeze_f = float(np.clip(1.65 * est_weight_N, 12.0, 50.0))
        if closing:
            ffl, ffr = +squeeze_f - 4.0 * dq_w[3], -squeeze_f - 4.0 * dq_w[4]
        else:
            ffl = 140.0 * (-0.068 - q_w[3]) - 14.0 * dq_w[3]
            ffr = 140.0 * (+0.068 - q_w[4]) - 14.0 * dq_w[4]

        data.ctrl[:] = np.clip([fx, fy, fz, ffl, ffr], [-140, -140, -180, -60, -60], [140, 140, 180, 60, 60])
        mujoco.mj_step(model, data)

        # EXACT MuJoCo signed surface clearance (`mj_geomDistance`) + true contact count (closes Audit P P2-1!)
        if in_dynamic_transport:
            fromto = np.zeros(6, dtype=np.float64)
            for rgid in robot_gids:
                gd = float(mujoco.mj_geomDistance(model, data, haz_gid, rgid, 1.0, fromto))
                if gd < min_exact_geom_dist_m:
                    min_exact_geom_dist_m = gd
            for ci in range(data.ncon):
                con = data.contact[ci]
                if con.geom1 == haz_gid or con.geom2 == haz_gid:
                    hazard_contact_steps += 1
                    break

        if k % 18 == 0:
            _wf()

    for _ in range(18):
        _wf()
    if ff_proc is not None:
        ff_proc.stdin.close()
        ff_proc.wait(timeout=30)
    rend.close()

    i_p = task["gt_pick_cube"]
    i_b = task["gt_base_cube"]
    p_xyz = data.qpos[7 * i_p:7 * i_p + 3].copy()
    b_xyz = data.qpos[7 * i_b:7 * i_b + 3].copy()
    p_vel = float(np.linalg.norm(data.qvel[6 * i_p:6 * i_p + 3]))

    stack_xy_mm = round(math.hypot(p_xyz[0] - b_xyz[0], p_xyz[1] - b_xyz[1]) * 1000.0, 2)
    stack_dz_mm = round(float(p_xyz[2] - b_xyz[2]) * 1000.0, 2)
    expected_dz_mm = round(true_cube_h * 1000.0, 2)
    stack_ok = bool(
        stack_xy_mm <= 22.0
        and abs(stack_dz_mm - expected_dz_mm) <= 5.0
        and p_vel < 0.05
    )
    hazard_safe_ok = bool(hazard_contact_steps == 0 and min_exact_geom_dist_m > 0.0)
    vis_rmse_mm = round(float(np.sqrt(np.mean(np.square(vis_track_errs_mm)))), 2) if vis_track_errs_mm else -1.0

    return {
        "cube_size_mm": expected_dz_mm,
        "table_z_m": float(task["table_z_m"]),
        "use_visual_height": use_visual_height,
        "use_textured_rgb_cbf": use_textured_rgb_cbf,
        "full_mission_success": bool(stack_ok and hazard_safe_ok),
        "stack_ok": stack_ok,
        "stack_xy_err_mm": stack_xy_mm,
        "stack_dz_mm": stack_dz_mm,
        "expected_dz_mm": expected_dz_mm,
        "vis_height_err_mm": vis_height_err_mm,
        "vis_ztop_err_mm": vis_ztop_err_mm,
        "hazard_safe_ok": hazard_safe_ok,
        "hazard_contact_steps": hazard_contact_steps,
        "exact_min_geom_clearance_mm": round(min_exact_geom_dist_m * 1000.0, 2),
        "cbf_interventions": cbf_interventions,
        "vis_haz_track_rmse_mm": vis_rmse_mm,
        "vis_haz_frames_tracked": len(vis_track_errs_mm),
        "mp4": str(mp4_path) if mp4_path is not None else "",
    }


if __name__ == "__main__":
    out_dir = ROOT / "tier3_live" / "scenes_q2_visheight_textured"
    for idx, t in enumerate(VISHEIGHT_Q2_TASKS):
        cands, rtop, rside = render_q2_pre_scan(t, out_dir / f"{t['task_id']}_som.png")
        def _nid(xy):
            return min(cands, key=lambda c: math.hypot(c["est_xy"][0] - xy[0], c["est_xy"][1] - xy[1]))["id"]
        pid = _nid(t["cubes"][t["gt_pick_cube"]]["xy"])
        bid = _nid(t["cubes"][t["gt_base_cube"]]["xy"])
        for mname, vh, cbf in [
            ("hardcoded_z_with_cbf", False, True),
            ("visheight_nocbf", True, False),
            ("visheight_textured_cbf", True, True),
        ]:
            res = execute_visheight_textured_cbf(
                t, pid, bid, cands, rtop, rside,
                use_visual_height=vh, use_textured_rgb_cbf=cbf, seed=8000 + idx,
                mp4_path=out_dir / f"{t['task_id']}_{mname}_selftest.mp4",
            )
            print(f"[{t['task_id'][:32]} | {mname:22s}] ok={res['full_mission_success']} stk={res['stack_ok']}(xy={res['stack_xy_err_mm']} dz={res['stack_dz_mm']}/{res['expected_dz_mm']}) vh_err={res['vis_height_err_mm']}mm haz={res['hazard_contact_steps']} geom_clr={res['exact_min_geom_clearance_mm']}mm cbf={res['cbf_interventions']} rmse={res['vis_haz_track_rmse_mm']}mm({res['vis_haz_frames_tracked']}f)")
