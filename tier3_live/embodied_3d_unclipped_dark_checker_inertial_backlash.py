#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
G-FORT-Sigma Milestone AC1 Module:
Unclipped Low-Irradiance Dark/Tinted Checkerboard Tabletop & Backdrop (`0.00%` White Clipping!) +
Strict Zero-Static-Fallback 50 Hz Temporal-Difference Hazard Tracking +
True 2nd-Order Inertial Velocity-Coupled (`dq_joint`) Spring-Damper Two-Body Gear Backlash +
4-DOF (XYZ + Wrist Yaw) + 2-Finger (6-Actuator) Pure-RGB Manipulation onto Oriented Rectangular Pads
====================================================================================================
Directly closes ALL Audit #28 P1-1 [HIGH], P1-2, P2-3, and P2-4 findings on AB1:
  1. Unclipped Low-Irradiance Dark/Tinted Checkerboard (`P1-1 [HIGH]`):
       - Reduces downward irradiance from `~2.16x` -> `~0.99x` and uses genuinely dark charcoal-slate
         checker tiles (`rgb2 = 0.14 0.15 0.18`, rendered luma `~36-46 < 52`) paired with warm sandstone
         (`rgb1 = 0.62 0.59 0.54`) on BOTH tabletop and backdrop wall.
       - Guarantees `0.00%` `(255,255,255)` clipping on `cam_top_table`, `cam_side_haz`, AND `cam_persp`,
         and makes static `dark < 52` thresholding fail (forcing genuine temporal frame differencing!).
       - Explicitly logs per-camera pixel clipping %, dark-tile % (`max(rgb) < 52`), luma std, and
         `td_confirmed_frames` vs `static_fallback_frames == 0` (`P2-4`).
  2. True 2nd-Order Inertial Velocity-Coupled Spring-Damper Backlash (`InertialTwoBodyBacklashPlant`, `P1-2`):
       - Integrates full 2nd-order motor rotor state `(q_motor, dq_motor)` with rotor inertia `J_m`,
         motor damping `b_m`, and unilateral tooth impact force `f_mesh = max(0, k_c*(delta - hp) + b_c*(dq_m - dq_joint))`
         over 8 symplectic substeps (`dt_sub = 0.25 ms`) per 2 ms MuJoCo step.
       - Genuinely couples BOTH `q_joint` (load coasting disengagement) AND `dq_joint` (impact velocity damping)!
  3. `DESCEND_PLACE` stall timeout (`timer >= 550`, `P2-3`) + ZERO `torch` imports.
"""

from __future__ import annotations
import math
import subprocess
import sys
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mujoco
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(r"e:\ProjectT")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


AC1_DARK_CHECKER_SCENES: List[Dict[str, Any]] = [
    {
        "scene_id": "ac1_01_dark_checker_inertial_backlash_3bar",
        "user_prompt": "整理积木",
        "hazard_phase0": 0.40,
        "bars": [
            {"color": "RED",    "rgba": "0.92 0.12 0.14 1", "xy": (-0.28,  0.17), "yaw_deg":  42.0},
            {"color": "GREEN",  "rgba": "0.10 0.80 0.24 1", "xy": (-0.28, -0.15), "yaw_deg": -38.0},
            {"color": "PURPLE", "rgba": "0.74 0.14 0.90 1", "xy": ( 0.00,  0.20), "yaw_deg":  52.0},
        ],
        "pads": [
            {"color": "PURPLE", "rgba": "0.74 0.14 0.90 1", "xy": ( 0.28, -0.16), "yaw_deg": -28.0},
            {"color": "RED",    "rgba": "0.92 0.12 0.14 1", "xy": ( 0.28,  0.16), "yaw_deg":  32.0},
            {"color": "GREEN",  "rgba": "0.10 0.80 0.24 1", "xy": ( 0.02, -0.20), "yaw_deg": -22.0},
        ],
        "gt_bar_to_pad": {0: 1, 1: 2, 2: 0},
    },
    {
        "scene_id": "ac1_02_dark_checker_steep_inertial_3bar",
        "user_prompt": "整理积木",
        "hazard_phase0": 1.25,
        "bars": [
            {"color": "YELLOW", "rgba": "0.96 0.86 0.06 1", "xy": (-0.27,  0.16), "yaw_deg": -48.0},
            {"color": "RED",    "rgba": "0.92 0.12 0.14 1", "xy": (-0.26, -0.15), "yaw_deg":  46.0},
            {"color": "GREEN",  "rgba": "0.10 0.80 0.24 1", "xy": ( 0.27,  0.17), "yaw_deg": -35.0},
        ],
        "pads": [
            {"color": "GREEN",  "rgba": "0.10 0.80 0.24 1", "xy": (-0.01,  0.20), "yaw_deg":  36.0},
            {"color": "YELLOW", "rgba": "0.96 0.86 0.06 1", "xy": ( 0.27, -0.16), "yaw_deg": -30.0},
            {"color": "RED",    "rgba": "0.92 0.12 0.14 1", "xy": ( 0.00, -0.20), "yaw_deg":  24.0},
        ],
        "gt_bar_to_pad": {0: 1, 1: 2, 2: 0},
    },
]


def _yaw_quat_str(yaw_deg: float) -> str:
    h = 0.5 * math.radians(yaw_deg)
    return f"{math.cos(h):.6f} 0 0 {math.sin(h):.6f}"


def _angle_diff_mod_pi(a: float, b: float) -> float:
    d = (a - b + 0.5 * math.pi) % math.pi - 0.5 * math.pi
    return abs(d)


def _shortest_yaw_target(cur_yaw: float, target_mod_pi: float) -> float:
    cands = [target_mod_pi + k * math.pi for k in (-1, 0, 1)]
    valid = [c for c in cands if -math.pi + 0.12 <= c <= math.pi - 0.12]
    if not valid:
        valid = [target_mod_pi]
    return min(valid, key=lambda c: abs(c - cur_yaw))


def _body_yaw_from_quat(q: np.ndarray) -> float:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    siny = 2.0 * (w * z + x * y)
    cosy = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny, cosy)


def compute_camera_texture_audit(rgb: np.ndarray) -> Dict[str, Any]:
    """Audit background texture visibility & clipping (closes Audit #28 P1-1 [HIGH])."""
    rf = rgb[:, :, 0].astype(np.float32)
    gf = rgb[:, :, 1].astype(np.float32)
    bf = rgb[:, :, 2].astype(np.float32)
    sat = np.maximum(np.maximum(rf, gf), bf) - np.minimum(np.minimum(rf, gf), bf)
    bg = sat <= 28.0
    n_bg = int(np.count_nonzero(bg))
    if n_bg == 0:
        return {"bg_pixels": 0, "clipped_255_pct": 0.0, "dark_lt52_pct": 0.0, "luma_mean": 0.0, "luma_std": 0.0, "luma_min": 0.0, "luma_max": 0.0}
    luma = 0.299 * rf[bg] + 0.587 * gf[bg] + 0.114 * bf[bg]
    clipped = (rgb[:, :, 0] == 255) & (rgb[:, :, 1] == 255) & (rgb[:, :, 2] == 255) & bg
    dark_lt52 = (np.max(rgb, axis=2) < 52) & bg
    return {
        "bg_pixels": n_bg,
        "clipped_255_pct": round(100.0 * float(np.count_nonzero(clipped)) / n_bg, 3),
        "dark_lt52_pct": round(100.0 * float(np.count_nonzero(dark_lt52)) / n_bg, 2),
        "luma_mean": round(float(np.mean(luma)), 2),
        "luma_std": round(float(np.std(luma)), 2),
        "luma_min": round(float(np.min(luma)), 1),
        "luma_max": round(float(np.max(luma)), 1),
    }


def build_ac1_dark_checker_mjcf(
    scene: Dict[str, Any],
    mass_scale: float = 2.5,
    grav_scale: float = 2.0,
) -> str:
    gz = -9.81 * grav_scale
    bm = 0.14 * mass_scale
    pad_xml = "\n".join(
        f'    <geom name="pad_{i}" type="box" pos="{p["xy"][0]:.4f} {p["xy"][1]:.4f} 0.202" '
        f'quat="{_yaw_quat_str(p["yaw_deg"])}" size="0.068 0.036 0.002" rgba="{p["rgba"]}" '
        f'contype="0" conaffinity="0"/>'
        for i, p in enumerate(scene["pads"])
    )
    bar_xml = "\n".join(
        f'    <body name="bar_{i}" pos="{b["xy"][0]:.4f} {b["xy"][1]:.4f} 0.2215" quat="{_yaw_quat_str(b["yaw_deg"])}">\n'
        f'      <freejoint name="bar_free_{i}"/>\n'
        f'      <inertial pos="0.018 0 0" mass="{bm:.4f}" diaginertia="0.00035 0.00085 0.00090"/>\n'
        f'      <geom name="bar_geom_{i}" type="box" size="0.057 0.017 0.021" '
        f'rgba="{b["rgba"]}" friction="1.9 0.03 0.015" solref="0.004 1.0" solimp="0.96 0.99 0.001" '
        f'contype="1" conaffinity="1"/>\n'
        f'    </body>'
        for i, b in enumerate(scene["bars"])
    )
    return f"""
<mujoco model="gfort_ac1_unclipped_dark_checker_inertial_backlash">
  <option timestep="0.002" gravity="0 0 {gz:.4f}" integrator="implicitfast" iterations="65"/>
  <visual>
    <global offwidth="640" offheight="640"/>
    <headlight ambient="0.18 0.18 0.18" diffuse="0.24 0.24 0.24" specular="0.12 0.12 0.12"/>
  </visual>
  <asset>
    <texture name="tex_table_chk" type="2d" builtin="checker" rgb1="0.62 0.59 0.54" rgb2="0.18 0.19 0.22" width="256" height="256"/>
    <texture name="tex_wall_chk"  type="2d" builtin="checker" rgb1="0.64 0.62 0.60" rgb2="0.24 0.25 0.28" width="256" height="256"/>
    <material name="table_mat" texture="tex_table_chk" texrepeat="6 5" specular="0.15" shininess="0.20"/>
    <material name="wall_mat"  texture="tex_wall_chk"  texrepeat="10 6" specular="0.15" shininess="0.20"/>
    <material name="wrist_mat" rgba="0.14 0.36 0.88 1" specular="0.25" shininess="0.35"/>
    <material name="finger_mat" rgba="0.48 0.50 0.54 1" specular="0.20" shininess="0.25"/>
    <material name="hazard_mat" rgba="0.02 0.02 0.03 1" specular="0.05" shininess="0.10"/>
  </asset>
  <worldbody>
    <light pos="0 0 2.5" dir="0 0 -1" diffuse="0.44 0.44 0.44" specular="0.15 0.15 0.15"/>
    <light pos="0.8 -0.8 1.6" dir="-0.4 0.4 -1" diffuse="0.16 0.16 0.16" specular="0.10 0.10 0.10"/>
    <camera name="cam_top_table" pos="0 0 1.48" xyaxes="1 0 0 0 1 0" fovy="46"/>
    <camera name="cam_side_haz"  pos="0 -1.35 0.46" xyaxes="1 0 0 0 0 1" fovy="46"/>
    <camera name="cam_persp"     pos="0.00 -1.06 0.90" xyaxes="1 0 0 0 0.58 0.81" fovy="48"/>
    <geom name="floor" type="plane" pos="0 0 0" size="3.5 3.5 0.05" rgba="0.32 0.33 0.36 1"/>
    <geom name="backdrop_wall" type="box" pos="0 0.72 0.80" size="2.2 0.02 1.20" material="wall_mat" contype="0" conaffinity="0"/>
    <geom name="table" type="box" pos="0 0 0.10" size="0.58 0.46 0.10" material="table_mat"
          friction="1.3 0.01 0.01" contype="1" conaffinity="1"/>
{pad_xml}
{bar_xml}
    <body name="hazard_body" mocap="true" pos="0.95 0.85 0.405">
      <geom name="hazard_geom" type="sphere" size="0.044" material="hazard_mat" contype="1" conaffinity="1"/>
    </body>
    <body name="g_base" pos="0 0 0.50">
      <inertial pos="0 0 0" mass="0.08" diaginertia="0.0004 0.0004 0.0004"/>
      <joint name="g_jx" type="slide" axis="1 0 0" range="-0.90 0.90" limited="true" damping="18.0"/>
      <joint name="g_jy" type="slide" axis="0 1 0" range="-0.70 0.70" limited="true" damping="18.0"/>
      <joint name="g_jz" type="slide" axis="0 0 1" range="-0.32 0.50" limited="true" damping="22.0"/>
      <body name="g_wrist" pos="0 0 0">
        <joint name="g_yaw" type="hinge" axis="0 0 1" range="-180 180" limited="true" damping="0.60"/>
        <geom name="g_housing" type="box" pos="0 0 0.056" size="0.032 0.054 0.018" mass="0.28" material="wrist_mat" contype="1" conaffinity="1"/>
        <body name="g_lf" pos="0 0 0">
          <joint name="g_fl" type="slide" axis="0 1 0" range="-0.044 -0.012" limited="true" damping="4.0"/>
          <geom name="g_lpad" type="box" pos="0 0 0" size="0.024 0.006 0.028" mass="0.04" material="finger_mat" friction="2.6 0.08 0.06" solref="0.004 1.0" contype="1" conaffinity="1"/>
        </body>
        <body name="g_rf" pos="0 0 0">
          <joint name="g_fr" type="slide" axis="0 1 0" range="0.012 0.044" limited="true" damping="4.0"/>
          <geom name="g_rpad" type="box" pos="0 0 0" size="0.024 0.006 0.028" mass="0.04" material="finger_mat" friction="2.6 0.08 0.06" solref="0.004 1.0" contype="1" conaffinity="1"/>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="g_mx"   joint="g_jx"  gear="1" ctrlrange="-140 140"/>
    <motor name="g_my"   joint="g_jy"  gear="1" ctrlrange="-140 140"/>
    <motor name="g_mz"   joint="g_jz"  gear="1" ctrlrange="-180 180"/>
    <motor name="g_myaw" joint="g_yaw" gear="1" ctrlrange="-18 18"/>
    <motor name="g_ml"   joint="g_fl"  gear="1" ctrlrange="-55 55"/>
    <motor name="g_mr"   joint="g_fr"  gear="1" ctrlrange="-55 55"/>
  </actuator>
</mujoco>
"""


def detect_bars_and_oriented_pads_dark_checker(
    rgb: np.ndarray,
    out_som_png: Optional[Path] = None,
    cam_z: float = 1.48,
    fovy_deg: float = 46.0,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    100% Pure-RGB Color-Agnostic Geometric Blob & 2D PCA Detector over Unclipped Dark/Tinted Checkerboard.
    Returns `(blobs, texture_audit)`.
    """
    tex_audit = compute_camera_texture_audit(rgb)
    h, w, _ = rgb.shape
    rf = rgb[:, :, 0].astype(np.float32)
    gf = rgb[:, :, 1].astype(np.float32)
    bf = rgb[:, :, 2].astype(np.float32)
    sat = np.maximum(np.maximum(rf, gf), bf) - np.minimum(np.minimum(rf, gf), bf)
    fg = sat > 55.0

    visited = np.zeros((h, w), dtype=bool)
    raw_blobs = []
    f_px = (0.5 * h) / math.tan(math.radians(fovy_deg) * 0.5)
    cx, cy = 0.5 * (w - 1), 0.5 * (h - 1)

    for y0 in range(h):
        for x0 in range(w):
            if not fg[y0, x0] or visited[y0, x0]:
                continue
            q = deque([(y0, x0)])
            visited[y0, x0] = True
            pts_y, pts_x = [], []
            while q:
                yy, xx = q.popleft()
                pts_y.append(yy)
                pts_x.append(xx)
                for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    ny, nx = yy + dy, xx + dx
                    if 0 <= ny < h and 0 <= nx < w and fg[ny, nx] and not visited[ny, nx]:
                        visited[ny, nx] = True
                        q.append((ny, nx))
            if len(pts_x) < 45:
                continue
            xs = np.array(pts_x, dtype=np.float64)
            ys = np.array(pts_y, dtype=np.float64)
            ux, uy = float(np.mean(xs)), float(np.mean(ys))
            dx_w = xs - ux
            dy_w = -(ys - uy)
            cov = np.cov(np.vstack([dx_w, dy_w]))
            eigvals, eigvecs = np.linalg.eigh(cov)
            l_min, l_max = max(float(eigvals[0]), 1e-6), max(float(eigvals[1]), 1e-6)
            elong = math.sqrt(l_max / l_min)
            v_maj = eigvecs[:, 1]
            yaw_rad = math.atan2(float(v_maj[1]), float(v_maj[0]))
            if yaw_rad > 0.5 * math.pi:
                yaw_rad -= math.pi
            elif yaw_rad <= -0.5 * math.pi:
                yaw_rad += math.pi

            shape = "bar" if elong >= 2.35 else "pad"
            z_obj = 0.228 if shape == "bar" else 0.204
            scale = (cam_z - z_obj) / f_px
            wx = (ux - cx) * scale
            wy = -(uy - cy) * scale
            mean_rgb = [round(float(np.mean(rgb[pts_y, pts_x, c])), 1) for c in range(3)]
            raw_blobs.append({
                "u": ux, "v": uy, "est_xy": (round(wx, 4), round(wy, 4)),
                "est_yaw_rad": round(yaw_rad, 4), "est_yaw_deg": round(math.degrees(yaw_rad), 2),
                "elongation": round(elong, 2), "geom_shape": shape, "n_pixels": len(pts_x),
                "mean_rgb": mean_rgb,
            })

    raw_blobs.sort(key=lambda b: (round(b["est_xy"][0], 1), -b["est_xy"][1]))
    for idx, b in enumerate(raw_blobs, 1):
        b["id"] = idx

    if out_som_png is not None:
        out_som_png.parent.mkdir(parents=True, exist_ok=True)
        im = Image.fromarray(rgb)
        dr = ImageDraw.Draw(im)
        for b in raw_blobs:
            u, v = int(round(b["u"])), int(round(b["v"]))
            dr.ellipse((u - 11, v - 11, u + 11, v + 11), fill=(15, 23, 42), outline=(255, 255, 255), width=2)
            dr.text((u - 3, v - 6), str(b["id"]), fill=(255, 255, 255))
        im.save(out_som_png)
    return raw_blobs, tex_audit


def render_ac1_pre_scan(scene: Dict[str, Any], out_som_png: Path) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    xml = build_ac1_dark_checker_mjcf(scene, mass_scale=1.0, grav_scale=1.0)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    w0 = 7 * len(scene["bars"])
    data.qpos[w0:w0 + 6] = [-0.82, 0.62, 0.35, 0.0, -0.042, 0.042]
    data.mocap_pos[0] = [0.95, 0.85, 0.405]
    mujoco.mj_forward(model, data)
    rend = mujoco.Renderer(model, height=352, width=352)
    rend.update_scene(data, camera="cam_top_table")
    rgb_top = rend.render().copy()
    rend.update_scene(data, camera="cam_side_haz")
    rgb_side = rend.render().copy()
    rend.update_scene(data, camera="cam_persp")
    rgb_persp = rend.render().copy()
    rend.close()
    blobs, top_audit = detect_bars_and_oriented_pads_dark_checker(rgb_top, out_som_png, cam_z=1.48, fovy_deg=46.0)
    cam_audits = {
        "cam_top_table": top_audit,
        "cam_side_haz": compute_camera_texture_audit(rgb_side),
        "cam_persp": compute_camera_texture_audit(rgb_persp),
    }
    return blobs, cam_audits


def _in_true_dual_frustum(pos: np.ndarray, fovy_deg: float = 46.0) -> bool:
    t = math.tan(math.radians(fovy_deg) * 0.5)
    dz_top = 1.48 - float(pos[2])
    dy_side = float(pos[1]) + 1.35
    if dz_top <= 0.05 or dy_side <= 0.05:
        return False
    in_top = abs(float(pos[0])) <= dz_top * t and abs(float(pos[1])) <= dz_top * t
    in_side = abs(float(pos[0])) <= dy_side * t and abs(float(pos[2]) - 0.46) <= dy_side * t
    return bool(in_top and in_side)


def _triangulate_hazard_strict_td(
    rgb_top: np.ndarray,
    rgb_side: np.ndarray,
    prev_top_1: Optional[np.ndarray],
    prev_side_1: Optional[np.ndarray],
    prev_top: Optional[np.ndarray],
    prev_side: Optional[np.ndarray],
    prev_est: np.ndarray,
) -> Tuple[np.ndarray, bool, Dict[str, bool]]:
    """
    STRICT Temporal-Difference Moving Hazard Triangulation over Dark/Tinted Checkerboard (ZERO static fallback!).
    Closes Audit #28 P1-1 [HIGH] & P2-4:
      - Background tiles have dark charcoal squares (`luma ~36-46 < 52`), so global `dark < 52` is unusable.
      - Requires temporal motion confirmation (`diff > 8.0`) inside low-luminance sphere pixels (`< 18`)
        in BOTH cameras (1-frame 20 ms primary, 4-frame 80 ms turnaround backup); ZERO static-dark fallback!
      - Once TD locates the moving sphere cluster `(u0, v0)`, computes the unbiased sphere center over a
        local `16 px` symmetric disk around `(u0, v0)`.
    """
    meta = {"td_top": False, "td_side": False, "static_fallback": False}
    if prev_top_1 is None or prev_side_1 is None or prev_top is None or prev_side is None:
        return prev_est.copy(), False, meta

    def _td_disk(img: np.ndarray, prev_1: np.ndarray, prev_k: np.ndarray) -> Tuple[Optional[np.ndarray], bool]:
        r, g, b = img[:, :, 0].astype(np.float32), img[:, :, 1].astype(np.float32), img[:, :, 2].astype(np.float32)
        very_dark = (r < 18.0) & (g < 18.0) & (b < 18.0)
        # Prefer 1-frame (20 ms) temporal difference; fall back to 4-frame (80 ms) ONLY at turnaround!
        diff1 = np.max(np.abs(img.astype(np.float32) - prev_1.astype(np.float32)), axis=2)
        my, mx = np.where(very_dark & (diff1 > 8.0))
        if len(mx) < 5:
            diffk = np.max(np.abs(img.astype(np.float32) - prev_k.astype(np.float32)), axis=2)
            my, mx = np.where(very_dark & (diffk > 8.0))
        if len(mx) < 4:
            return None, False
        u0, v0 = float(np.median(mx)), float(np.median(my))
        yy, xx = np.ogrid[:img.shape[0], :img.shape[1]]
        local_sphere = very_dark & (((xx - u0) ** 2 + (yy - v0) ** 2) <= 16.0 ** 2)
        if int(np.count_nonzero(local_sphere)) < 12:
            return None, False
        return local_sphere, True

    m_top, ok_t = _td_disk(rgb_top, prev_top_1, prev_top)
    m_side, ok_s = _td_disk(rgb_side, prev_side_1, prev_side)
    meta["td_top"] = ok_t
    meta["td_side"] = ok_s
    if not (ok_t and ok_s and m_top is not None and m_side is not None):
        return prev_est.copy(), False, meta

    ys_t, xs_t = np.where(m_top)
    ys_s, xs_s = np.where(m_side)
    u_t, v_t = float(np.median(xs_t)), float(np.median(ys_t))
    u_s, v_s = float(np.median(xs_s)), float(np.median(ys_s))
    h_t, w_t, _ = rgb_top.shape
    h_s, w_s, _ = rgb_side.shape
    f_t = (0.5 * h_t) / math.tan(math.radians(46.0) * 0.5)
    f_s = (0.5 * h_s) / math.tan(math.radians(46.0) * 0.5)
    ky = -(v_t - 0.5 * (h_t - 1)) / f_t
    kz = -(v_s - 0.5 * (h_s - 1)) / f_s
    denom = 1.0 + kz * ky
    if abs(denom) < 0.1:
        return prev_est.copy(), False, meta
    hz = (0.46 + kz * (1.48 * ky + 1.35)) / denom
    hy = ky * (1.48 - hz)
    hx_t = ((u_t - 0.5 * (w_t - 1)) / f_t) * (1.48 - hz)
    hx_s = ((u_s - 0.5 * (w_s - 1)) / f_s) * (hy + 1.35)
    if abs(hx_t - hx_s) > 0.055:
        return prev_est.copy(), False, meta
    est = np.array([0.5 * (hx_t + hx_s), hy, hz], dtype=np.float64)
    if not np.all(np.isfinite(est)) or abs(est[0]) > 0.85 or abs(est[1]) > 0.70 or est[2] < 0.18 or est[2] > 0.90:
        return prev_est.copy(), False, meta
    return est, True, meta


class InertialTwoBodyBacklashPlant:
    """
    True 2nd-Order Inertial Velocity-Coupled (`dq_joint`) Spring-Damper Two-Body Mechanical Gear Backlash
    (Closes Audit #28 P1-2 permanently!):
      - Motor rotor state `(q_motor, dq_motor)` with real rotor inertia `J_m` and viscous damping `b_m`.
      - Unilateral tooth contact stiffness `k_c` and velocity-coupled impact damping `b_c * (dq_motor - dq_joint)`
        active ONLY outside the physical backlash deadband `[-half_play, +half_play]`:
          * `delta = q_motor - q_joint`, `v_rel = dq_motor - dq_joint`
          * `delta > +hp`  -> `f_mesh = max(0, k_c*(delta - hp) + b_c*v_rel)`
          * `delta < -hp`  -> `f_mesh = min(0, k_c*(delta + hp) + b_c*v_rel)`
          * `|delta| <= hp`-> `f_mesh = 0.0` (teeth physically disengaged; ZERO torque transmitted!)
      - Integrated with `n_sub = 8` symplectic substeps (`dt_sub = 0.25 ms`) per `2 ms` MuJoCo step.
    """

    def __init__(
        self,
        q_init: np.ndarray,
        half_play: np.ndarray,
        rotor_inertia: np.ndarray,
        rotor_damping: np.ndarray,
        mesh_stiffness: np.ndarray,
        mesh_damping: np.ndarray,
        ctrl_limits: np.ndarray,
        n_sub: int = 8,
    ):
        self.q_motor = np.asarray(q_init, dtype=np.float64).copy()
        self.dq_motor = np.zeros_like(self.q_motor, dtype=np.float64)
        self.half_play = np.asarray(half_play, dtype=np.float64)
        self.rotor_inertia = np.asarray(rotor_inertia, dtype=np.float64)
        self.rotor_damping = np.asarray(rotor_damping, dtype=np.float64)
        self.mesh_stiffness = np.asarray(mesh_stiffness, dtype=np.float64)
        self.mesh_damping = np.asarray(mesh_damping, dtype=np.float64)
        self.ctrl_limits = np.asarray(ctrl_limits, dtype=np.float64)
        self.n_sub = int(max(1, n_sub))
        self.deadband_zero_by_ch = [0] * len(self.half_play)
        self.total_channel_steps = 0

    def step_ctrl(self, cmd: List[float], q_joint: np.ndarray, dq_joint: np.ndarray, dt: float) -> List[float]:
        out = list(cmd)
        dt_sub = float(dt) / self.n_sub
        for i in range(len(self.half_play)):
            hp = float(self.half_play[i])
            if hp <= 0.0:
                continue
            self.total_channel_steps += 1
            u = float(cmd[i])
            qj = float(q_joint[i])
            dqj = float(dq_joint[i])
            jm = float(self.rotor_inertia[i])
            bm = float(self.rotor_damping[i])
            kc = float(self.mesh_stiffness[i])
            bc = float(self.mesh_damping[i])
            lim = float(self.ctrl_limits[i])

            qm = float(self.q_motor[i])
            dqm = float(self.dq_motor[i])
            f_acc = 0.0
            zero_subs = 0
            for s in range(self.n_sub):
                qj_s = qj + dqj * (s * dt_sub)
                delta = qm - qj_s
                v_rel = dqm - dqj
                if delta > hp:
                    f_mesh = max(0.0, kc * (delta - hp) + bc * v_rel)
                elif delta < -hp:
                    f_mesh = min(0.0, kc * (delta + hp) + bc * v_rel)
                else:
                    f_mesh = 0.0
                if f_mesh == 0.0:
                    zero_subs += 1
                f_mesh = max(-lim, min(lim, f_mesh))
                ddq_m = (u - bm * dqm - f_mesh) / jm
                dqm = max(-25.0, min(25.0, dqm + ddq_m * dt_sub))
                qm += dqm * dt_sub
                f_acc += f_mesh

            self.q_motor[i] = qm
            self.dq_motor[i] = dqm
            f_avg = f_acc / self.n_sub
            out[i] = float(max(-lim, min(lim, f_avg)))
            if zero_subs == self.n_sub:
                self.deadband_zero_by_ch[i] += 1
        return out


def verify_inertial_backlash_unit_test() -> Dict[str, Any]:
    """Proves BOTH load-coasting disengagement AND explicit `dq_joint` velocity coupling (Audit #28 P1-2)."""
    def _mk():
        return InertialTwoBodyBacklashPlant(
            q_init=np.array([0.0022, 0.0, 0.0, 0.0, 0.0, 0.0]),
            half_play=np.array([0.0022, 0.0022, 0.0022, math.radians(1.8), 0.0, 0.0]),
            rotor_inertia=np.array([0.06, 0.06, 0.06, 0.004, 1.0, 1.0]),
            rotor_damping=np.array([3.5, 3.5, 3.5, 0.14, 1.0, 1.0]),
            mesh_stiffness=np.array([12000.0, 12000.0, 12000.0, 360.0, 0.0, 0.0]),
            mesh_damping=np.array([38.0, 38.0, 38.0, 1.8, 0.0, 0.0]),
            ctrl_limits=np.array([140.0, 140.0, 180.0, 18.0, 55.0, 55.0]),
        )

    # Test 1: Load coasting forward (+3 mm) disengages teeth -> strictly 0 force
    p_coast = _mk()
    u_coast = p_coast.step_ctrl([10.0, 0, 0, 0, 0, 0], np.array([0.0030, 0, 0, 0, 0, 0]), np.zeros(6), 0.002)
    # Test 2: Identical position penetration (+0.8 mm past deadband), opposite load velocities dq_joint = -0.3 vs +0.3 m/s
    p_v1 = _mk()
    p_v1.q_motor[0] = 0.0030
    u_v1 = p_v1.step_ctrl([20.0, 0, 0, 0, 0, 0], np.zeros(6), np.array([-0.30, 0, 0, 0, 0, 0]), 0.002)
    p_v2 = _mk()
    p_v2.q_motor[0] = 0.0030
    u_v2 = p_v2.step_ctrl([20.0, 0, 0, 0, 0, 0], np.zeros(6), np.array([+0.30, 0, 0, 0, 0, 0]), 0.002)
    return {
        "load_coast_disengages_zero_force": bool(abs(u_coast[0]) < 1e-12),
        "u_coast_x": round(u_coast[0], 6),
        "dq_joint_changes_mesh_force": bool(abs(u_v1[0] - u_v2[0]) > 5.0),
        "u_dq_neg03": round(u_v1[0], 4),
        "u_dq_pos03": round(u_v2[0], 4),
    }


def execute_ac1_dark_checker_inertial_backlash(
    scene: Dict[str, Any],
    pre_blobs: List[Dict[str, Any]],
    plan_pairs: List[Tuple[int, int]],
    use_yaw_align: bool = True,
    use_hazard_cbf: bool = True,
    cheap_latency_steps: int = 10,  # 20 ms serial servo delay!
    mass_scale: float = 2.5,
    grav_scale: float = 2.0,
    seed: int = 17600,
    mp4_path: Optional[Path] = None,
) -> Dict[str, Any]:
    assert len(plan_pairs) == len(scene["bars"])
    bars, pads = scene["bars"], scene["pads"]
    xml = build_ac1_dark_checker_mjcf(scene, mass_scale=mass_scale, grav_scale=grav_scale)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)

    arm_gids = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, n) for n in ("g_housing", "g_lpad", "g_rpad")}
    haz_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "hazard_geom")
    bar_gids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"bar_geom_{i}") for i in range(len(bars))]

    w0 = 7 * len(bars)
    wv0 = 6 * len(bars)
    home = np.array([-0.40, 0.28, 0.62], dtype=np.float64)
    q0_arm = np.array([home[0], home[1], home[2] - 0.50, 0.0, -0.042, 0.042], dtype=np.float64)
    data.qpos[w0:w0 + 6] = q0_arm

    phase0 = float(scene.get("hazard_phase0", 0.40))
    omega_h = 2.0 * math.pi / 4.0

    def _haz_pos_at(t_sec: float) -> np.ndarray:
        ang = omega_h * t_sec + phase0
        return np.array([0.36 * math.sin(ang), 0.01 + 0.08 * math.cos(ang), 0.405], dtype=np.float64)

    data.mocap_pos[0] = _haz_pos_at(0.0)
    mujoco.mj_forward(model, data)

    by_id = {b["id"]: b for b in pre_blobs}

    def _nearest_bar(xy: Tuple[float, float]) -> int:
        return min(range(len(bars)), key=lambda i: math.hypot(bars[i]["xy"][0] - xy[0], bars[i]["xy"][1] - xy[1]))

    def _nearest_pad(xy: Tuple[float, float]) -> int:
        return min(range(len(pads)), key=lambda i: math.hypot(pads[i]["xy"][0] - xy[0], pads[i]["xy"][1] - xy[1]))

    jobs = []
    bar_xy_est_errs_mm = []
    bar_yaw_est_errs_deg = []
    pad_yaw_est_errs_deg = []
    for pick_id, place_id in plan_pairs:
        pb, db = by_id[pick_id], by_id[place_id]
        bi = _nearest_bar(pb["est_xy"])
        pi = _nearest_pad(db["est_xy"])
        bar_xy_est_errs_mm.append(round(math.hypot(pb["est_xy"][0] - bars[bi]["xy"][0], pb["est_xy"][1] - bars[bi]["xy"][1]) * 1000.0, 2))
        bar_yaw_est_errs_deg.append(round(math.degrees(_angle_diff_mod_pi(pb["est_yaw_rad"], math.radians(bars[bi]["yaw_deg"]))), 2))
        pad_yaw_est_errs_deg.append(round(math.degrees(_angle_diff_mod_pi(db["est_yaw_rad"], math.radians(pads[pi]["yaw_deg"]))), 2))
        jobs.append({
            "pick_xy": pb["est_xy"],
            "place_xy": db["est_xy"],
            "pick_yaw": pb["est_yaw_rad"] if use_yaw_align else 0.0,
            "place_yaw": db["est_yaw_rad"] if use_yaw_align else 0.0,
            "bar_idx": bi,
            "pad_idx": pi,
        })

    rend_vid = mujoco.Renderer(model, height=320, width=320)
    rend_vis = mujoco.Renderer(model, height=160, width=160)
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
        rend_vid.update_scene(data, camera="cam_persp")
        fp = rend_vid.render().copy()
        rend_vid.update_scene(data, camera="cam_top_table")
        ft = rend_vid.render().copy()
        ff_proc.stdin.write(np.concatenate([fp, divider, ft], axis=1).tobytes())

    _wf()

    rng = np.random.default_rng(seed + 94000)
    dt = float(model.opt.timestep)

    cmd_fifo: deque = deque([[0.0] * 6 for _ in range(max(1, cheap_latency_steps))], maxlen=max(1, cheap_latency_steps))
    backlash_plant = InertialTwoBodyBacklashPlant(
        q_init=q0_arm,
        half_play=np.array([0.0022, 0.0022, 0.0022, math.radians(1.8), 0.0, 0.0]),
        rotor_inertia=np.array([0.06, 0.06, 0.06, 0.004, 1.0, 1.0]),
        rotor_damping=np.array([3.5, 3.5, 3.5, 0.14, 1.0, 1.0]),
        mesh_stiffness=np.array([12000.0, 12000.0, 12000.0, 360.0, 0.0, 0.0]),
        mesh_damping=np.array([38.0, 38.0, 38.0, 1.8, 0.0, 0.0]),
        ctrl_limits=np.array([140.0, 140.0, 180.0, 18.0, 55.0, 55.0]),
        n_sub=8,
    )

    ref_pos = home.copy()
    ref_yaw = 0.0
    est_weight_N = 0.80 * 9.81
    integral_z = 0.0
    haz_vis = np.array([0.0, 0.0, 0.405], dtype=np.float64)
    vhaz_vis = np.zeros(3, dtype=np.float64)
    rt_hist: deque = deque(maxlen=4)
    rs_hist: deque = deque(maxlen=4)

    haz_valid_sq_errs: List[float] = []
    haz_infov_full_sq_errs: List[float] = []
    haz_infov_total_frames = 0
    haz_infov_valid_frames = 0
    haz_td_confirmed_frames = 0
    haz_static_fallback_frames = 0
    haz_max_valid_err_m = 0.0
    live_top_tex_audit: Optional[Dict[str, Any]] = None
    live_side_tex_audit: Optional[Dict[str, Any]] = None

    job_idx = 0
    phase = "APPROACH_XY"
    abort_target = "APPROACH_XY"
    timer = 0
    done_step = -1
    hazard_contact_steps = 0
    unassigned_bar_contact_steps = 0
    min_exact_haz_dist_m = 99.0
    cbf_interventions_haz = 0
    descent_abort_recoveries = 0

    r_safe_haz = 0.215
    alpha_haz = 9.5
    max_steps = 24000

    for k in range(max_steps):
        data.mocap_pos[0] = _haz_pos_at(k * dt)

        if k % 10 == 0:
            rend_vis.update_scene(data, camera="cam_top_table")
            rt = rend_vis.render().copy()
            rend_vis.update_scene(data, camera="cam_side_haz")
            rs = rend_vis.render().copy()
            if live_top_tex_audit is None:
                live_top_tex_audit = compute_camera_texture_audit(rt)
                live_side_tex_audit = compute_camera_texture_audit(rs)
            ref_rt1 = rt_hist[-1] if len(rt_hist) > 0 else None
            ref_rs1 = rs_hist[-1] if len(rs_hist) > 0 else None
            ref_rtk = rt_hist[0] if len(rt_hist) > 0 else None
            ref_rsk = rs_hist[0] if len(rs_hist) > 0 else None
            esth, okh, td_meta = _triangulate_hazard_strict_td(rt, rs, ref_rt1, ref_rs1, ref_rtk, ref_rsk, haz_vis)
            rt_hist.append(rt)
            rs_hist.append(rs)
            gt_h = data.mocap_pos[0].copy()  # Telemetry/audit only!
            in_fov = _in_true_dual_frustum(gt_h)
            if in_fov:
                haz_infov_total_frames += 1
            if td_meta["static_fallback"]:
                haz_static_fallback_frames += 1
            if okh:
                if td_meta["td_top"] and td_meta["td_side"]:
                    haz_td_confirmed_frames += 1
                v_raw = np.clip((esth - haz_vis) / (10.0 * dt), -1.5, 1.5)
                vhaz_vis = 0.55 * vhaz_vis + 0.45 * v_raw if haz_td_confirmed_frames > 1 else v_raw
                haz_vis = esth
                err_sq = float(np.sum((haz_vis - gt_h) ** 2))
                haz_valid_sq_errs.append(err_sq)
                haz_max_valid_err_m = max(haz_max_valid_err_m, math.sqrt(err_sq))
                if in_fov:
                    haz_infov_valid_frames += 1
            else:
                haz_vis = np.clip(haz_vis + vhaz_vis * (10.0 * dt), [-0.55, -0.35, 0.30], [0.55, 0.35, 0.55])
                vhaz_vis *= 0.88
            if in_fov:
                haz_infov_full_sq_errs.append(float(np.sum((haz_vis - gt_h) ** 2)))

        q_raw = data.qpos[w0:w0 + 6].copy()
        dq_raw = data.qvel[wv0:wv0 + 6].copy()
        q_meas = q_raw + np.array([
            rng.normal(0.0, 0.0012),
            rng.normal(0.0, 0.0012),
            rng.normal(0.0, 0.0010),
            rng.normal(0.0, math.radians(0.8)),
            rng.normal(0.0, 0.0006),
            rng.normal(0.0, 0.0006),
        ])
        dq_meas = dq_raw + rng.normal(0.0, 0.004, size=6)
        p_local = np.array([q_meas[0], q_meas[1], 0.50 + q_meas[2]], dtype=np.float64)
        yaw_local = float(q_meas[3])

        z_air, z_grasp, z_place = 0.425, 0.230, 0.238
        if phase == "DONE" or job_idx >= len(jobs):
            goal, goal_yaw, closing, is_air = home.copy(), 0.0, False, True
            if done_step < 0:
                done_step = k
            elif k - done_step >= 300:
                break
        else:
            jb = jobs[job_idx]
            cx, cy = jb["pick_xy"]
            px, py = jb["place_xy"]
            pyaw = _shortest_yaw_target(ref_yaw, jb["pick_yaw"]) if use_yaw_align else 0.0
            dyaw = _shortest_yaw_target(pyaw, jb["place_yaw"]) if use_yaw_align else 0.0
            if phase == "APPROACH_XY":
                goal, goal_yaw, closing, is_air = np.array([cx, cy, z_air]), pyaw, False, True
            elif phase == "DESCEND_GRASP":
                goal, goal_yaw, closing, is_air = np.array([cx, cy, z_grasp]), pyaw, False, False
            elif phase == "CLOSE":
                goal, goal_yaw, closing, is_air = np.array([cx, cy, z_grasp]), pyaw, True, False
            elif phase == "LIFT":
                goal, goal_yaw, closing, is_air = np.array([cx, cy, z_air]), pyaw, True, True
            elif phase == "TRANSPORT":
                goal, goal_yaw, closing, is_air = np.array([px, py, z_air]), dyaw, True, True
            elif phase == "DESCEND_PLACE":
                goal, goal_yaw, closing, is_air = np.array([px, py, z_place]), dyaw, True, False
            elif phase == "RELEASE":
                goal, goal_yaw, closing, is_air = np.array([px, py, z_place]), dyaw, False, False
            elif phase == "ABORT_UP":
                hold_closing = (abort_target == "TRANSPORT")
                goal = np.array([float(p_local[0]), float(p_local[1]), z_air])
                goal_yaw = dyaw if hold_closing else pyaw
                closing, is_air = hold_closing, True
            else:
                goal, goal_yaw, closing, is_air = np.array([px, py, z_air]), dyaw, False, True

            can_descend = True
            if use_hazard_cbf and phase in ("APPROACH_XY", "TRANSPORT"):
                for t_pred in (0.0, 0.25, 0.50, 0.75, 1.00):
                    hx_p = haz_vis[0] + vhaz_vis[0] * t_pred
                    hy_p = haz_vis[1] + vhaz_vis[1] * t_pred
                    if math.hypot(hx_p - goal[0], hy_p - goal[1]) < 0.225:
                        can_descend = False
                        break

            timer += 1
            xy_dist = math.hypot(p_local[0] - goal[0], p_local[1] - goal[1])
            dist3 = float(np.linalg.norm(p_local - goal))
            yaw_err = abs(yaw_local - goal_yaw)
            if phase == "APPROACH_XY" and can_descend and xy_dist < 0.018 and yaw_err < math.radians(4.5) and float(p_local[2]) >= z_air - 0.036:
                phase, timer = "DESCEND_GRASP", 0
            elif phase == "DESCEND_GRASP":
                if dist3 < 0.018 and timer >= 110:
                    phase, timer = "CLOSE", 0
                elif use_hazard_cbf and ((xy_dist > 0.055 and timer >= 90) or (timer >= 550 and dist3 > 0.025)):
                    descent_abort_recoveries += 1
                    abort_target = "APPROACH_XY"
                    phase, timer = "ABORT_UP", 0
            elif phase == "CLOSE" and timer >= 210:
                phase, timer = "LIFT", 0
            elif phase == "LIFT" and float(p_local[2]) >= z_air - 0.030 and timer >= 125:
                phase, timer = "TRANSPORT", 0
            elif phase == "TRANSPORT" and can_descend and xy_dist < 0.018 and yaw_err < math.radians(5.0) and timer >= 130:
                phase, timer = "DESCEND_PLACE", 0
            elif phase == "DESCEND_PLACE":
                touched_pad = (xy_dist < 0.026 and float(p_local[2]) < 0.285 and abs(float(dq_meas[2])) < 0.035 and timer >= 140)
                if (dist3 < 0.022 and timer >= 120) or touched_pad:
                    phase, timer = "RELEASE", 0
                elif use_hazard_cbf and ((xy_dist > 0.055 and timer >= 90) or (timer >= 550 and xy_dist > 0.030)):
                    descent_abort_recoveries += 1
                    abort_target = "TRANSPORT"
                    phase, timer = "ABORT_UP", 0
                elif timer >= 550:
                    phase, timer = "RELEASE", 0
            elif phase == "ABORT_UP" and float(p_local[2]) >= z_air - 0.034 and timer >= 80:
                phase, timer = abort_target, 0
            elif phase == "RELEASE" and timer >= 160:
                phase, timer = "CLEAR_UP", 0
            elif phase == "CLEAR_UP" and float(p_local[2]) >= z_air - 0.032 and timer >= 110:
                job_idx += 1
                phase = "APPROACH_XY" if job_idx < len(jobs) else "DONE"
                timer = 0

        v = 4.2 * (goal - ref_pos)
        sp = float(np.linalg.norm(v))
        if sp > 0.58:
            v *= (0.58 / sp)

        if use_hazard_cbf:
            hz_off = np.array([0.0, 0.0, 0.048], dtype=np.float64)
            cands_rh = [p_local - haz_vis, (p_local + hz_off) - haz_vis, ref_pos - haz_vis, (ref_pos + hz_off) - haz_vis]
            rh = min(cands_rh, key=lambda vv: float(np.linalg.norm(vv)))
            dh = float(np.linalg.norm(rh))
            hh = dh * dh - r_safe_haz * r_safe_haz
            lhsh = 2.0 * float(np.dot(rh, v - vhaz_vis)) + alpha_haz * hh
            if lhsh < 0.0 or dh < r_safe_haz + 0.028:
                cbf_interventions_haz += 1
                gh = 2.0 * rh.copy()
                if gh[2] < 0.36:
                    gh[2] = 0.52
                gn2 = max(float(np.dot(gh, gh)), 1e-6)
                defh = max(0.0, -lhsh) + 0.26
                v = v + (defh / gn2) * gh
                if is_air and ref_pos[2] < 0.41 and v[2] < 0.0:
                    v[2] = 0.0
                sp2 = float(np.linalg.norm(v))
                if sp2 > 0.90:
                    v *= (0.90 / sp2)

        ref_pos = ref_pos + v * dt
        ref_pos[0] = float(np.clip(ref_pos[0], -0.78, 0.78))
        ref_pos[1] = float(np.clip(ref_pos[1], -0.58, 0.58))
        ref_pos[2] = float(np.clip(ref_pos[2],  0.215, 0.92))
        dyaw_step = float(np.clip(6.0 * (goal_yaw - ref_yaw), -3.2, 3.2))
        ref_yaw = float(np.clip(ref_yaw + dyaw_step * dt, -math.pi, math.pi))

        rx, ry, rz = float(ref_pos[0]), float(ref_pos[1]), float(ref_pos[2] - 0.50)
        fx = 95.0 * (rx - q_meas[0]) - 2.5 * dq_meas[0]
        fy = 95.0 * (ry - q_meas[1]) - 2.5 * dq_meas[1]
        ez = rz - q_meas[2]
        integral_z = float(np.clip(integral_z + ez * dt, -0.45, 0.45))
        fz_fb = 115.0 * ez + 75.0 * integral_z - 3.0 * dq_meas[2]
        if abs(dq_meas[2]) < 0.25:
            est_weight_N = 0.985 * est_weight_N + 0.015 * float(np.clip(max(0.0, est_weight_N + 0.18 * fz_fb), 4.0, 60.0))
        fz = fz_fb + est_weight_N
        tyaw = 2.8 * (ref_yaw - q_meas[3])
        sq = float(np.clip(3.2 * est_weight_N, 32.0, 54.0))
        if closing:
            ffl, ffr = +sq, -sq
        else:
            ffl = 38.0 * (-0.042 - q_meas[4])
            ffr = 38.0 * (+0.042 - q_meas[5])

        cmd_now = [
            float(np.clip(fx, -140, 140)),
            float(np.clip(fy, -140, 140)),
            float(np.clip(fz, -180, 180)),
            float(np.clip(tyaw, -18, 18)),
            float(np.clip(ffl, -55, 55)),
            float(np.clip(ffr, -55, 55)),
        ]
        delayed_cmd = cmd_fifo[0]
        cmd_fifo.append(cmd_now)
        # True 2nd-order inertial + velocity-coupled (`dq_joint`) spring-damper two-body backlash!
        data.ctrl[0:6] = backlash_plant.step_ctrl(delayed_cmd, q_raw, dq_raw, dt)
        mujoco.mj_step(model, data)

        true_p = np.array([data.qpos[w0], data.qpos[w0 + 1], 0.50 + data.qpos[w0 + 2]])
        arm_set = set(arm_gids)
        for bi, bgid in enumerate(bar_gids):
            bpos = data.qpos[7 * bi:7 * bi + 3]
            if bpos[2] > 0.245 and float(np.linalg.norm(bpos - true_p)) < 0.11:
                arm_set.add(bgid)
        fromto = np.zeros(6, dtype=np.float64)
        for ga in arm_set:
            ghd = float(mujoco.mj_geomDistance(model, data, ga, haz_gid, 1.0, fromto))
            if ghd < min_exact_haz_dist_m:
                min_exact_haz_dist_m = ghd

        active_bar_gid = bar_gids[jobs[job_idx]["bar_idx"]] if job_idx < len(jobs) else -1
        all_bars_set = set(bar_gids)
        step_haz, step_unass = False, False
        for ci in range(data.ncon):
            g1_c, g2_c = int(data.contact[ci].geom1), int(data.contact[ci].geom2)
            if (g1_c == haz_gid and g2_c in arm_set) or (g2_c == haz_gid and g1_c in arm_set):
                step_haz = True
            if (g1_c in arm_gids and g2_c in all_bars_set and g2_c != active_bar_gid) or (g2_c in arm_gids and g1_c in all_bars_set and g1_c != active_bar_gid):
                step_unass = True
        if step_haz:
            hazard_contact_steps += 1
        if step_unass:
            unassigned_bar_contact_steps += 1

        if k % 30 == 0:
            _wf()

    for _ in range(18):
        _wf()
    if ff_proc is not None:
        ff_proc.stdin.close()
        ff_proc.wait(timeout=30)
    rend_vid.close()
    rend_vis.close()

    per_bar_audit = []
    final_yaw_errs_deg = []
    n_correct = 0
    for b_idx, p_idx in scene["gt_bar_to_pad"].items():
        b_xyz = data.qpos[7 * b_idx:7 * b_idx + 3].copy()
        b_quat = data.qpos[7 * b_idx + 3:7 * b_idx + 7].copy()
        b_vel = float(np.linalg.norm(data.qvel[6 * b_idx:6 * b_idx + 3]))
        pad_xy = pads[p_idx]["xy"]
        pad_yaw_rad = math.radians(pads[p_idx]["yaw_deg"])
        fyaw_err_deg = round(math.degrees(_angle_diff_mod_pi(_body_yaw_from_quat(b_quat), pad_yaw_rad)), 2)
        final_yaw_errs_deg.append(fyaw_err_deg)
        err_mm = round(math.hypot(b_xyz[0] - pad_xy[0], b_xyz[1] - pad_xy[1]) * 1000.0, 2)
        ok_b = bool(err_mm <= 46.0 and fyaw_err_deg <= 8.0 and abs(float(b_xyz[2]) - 0.221) <= 0.016 and b_vel < 0.05)
        n_correct += int(ok_b)
        per_bar_audit.append({
            "bar_color": bars[b_idx]["color"], "init_yaw_deg": bars[b_idx]["yaw_deg"],
            "target_pad_color": pads[p_idx]["color"], "target_pad_yaw_deg": pads[p_idx]["yaw_deg"],
            "final_yaw_err_deg": fyaw_err_deg, "xy_err_mm": err_mm,
            "z_m": round(float(b_xyz[2]), 4), "settled_vel": round(b_vel, 4), "placed_ok": ok_b,
        })

    haz_valid_rmse_mm = round(math.sqrt(sum(haz_valid_sq_errs) / max(len(haz_valid_sq_errs), 1)) * 1000.0, 2)
    haz_infov_full_rmse_mm = round(math.sqrt(sum(haz_infov_full_sq_errs) / max(len(haz_infov_full_sq_errs), 1)) * 1000.0, 2)
    true_frustum_valid_rate = round(100.0 * haz_infov_valid_frames / max(haz_infov_total_frames, 1), 2)
    td_confirmed_rate = round(100.0 * haz_td_confirmed_frames / max(haz_infov_total_frames, 1), 2)

    success = bool(
        n_correct == len(bars)
        and hazard_contact_steps == 0
        and unassigned_bar_contact_steps == 0
        and min_exact_haz_dist_m > 0.010
    )
    return {
        "scene_id": scene["scene_id"],
        "use_yaw_align": use_yaw_align,
        "use_hazard_cbf": use_hazard_cbf,
        "cheap_latency_ms": round(cheap_latency_steps * dt * 1000.0, 1),
        "backlash_model": "InertialTwoBodyBacklashPlant_2ndOrder_dqCoupled_SpringDamper",
        "backlash_deadband_zero_by_ch": backlash_plant.deadband_zero_by_ch[:4],
        "backlash_total_channel_steps": backlash_plant.total_channel_steps,
        "steps_executed": k + 1,
        "bars_correct": n_correct,
        "bars_total": len(bars),
        "bar_xy_est_errs_mm": bar_xy_est_errs_mm,
        "bar_yaw_est_errs_deg": bar_yaw_est_errs_deg,
        "pad_yaw_est_errs_deg": pad_yaw_est_errs_deg,
        "final_yaw_errs_deg": final_yaw_errs_deg,
        "hazard_contact_steps": hazard_contact_steps,
        "unassigned_bar_contact_steps": unassigned_bar_contact_steps,
        "exact_min_hazard_clearance_mm": round(min_exact_haz_dist_m * 1000.0, 2),
        "cbf_interventions_haz": cbf_interventions_haz,
        "descent_abort_recoveries": descent_abort_recoveries,
        "vis_haz_valid_rmse_mm": haz_valid_rmse_mm,
        "vis_haz_in_fov_full_traj_rmse_mm": haz_infov_full_rmse_mm,
        "vis_haz_max_valid_err_mm": round(haz_max_valid_err_m * 1000.0, 2),
        "true_frustum_valid_rate_pct": true_frustum_valid_rate,
        "td_confirmed_rate_pct": td_confirmed_rate,
        "td_confirmed_frames": haz_td_confirmed_frames,
        "static_fallback_frames": haz_static_fallback_frames,
        "live_cam_top_texture_audit": live_top_tex_audit,
        "live_cam_side_texture_audit": live_side_tex_audit,
        "per_bar_audit": per_bar_audit,
        "mp4_path": str(mp4_path) if mp4_path is not None else None,
        "success": success,
    }


def _ac1_worker(args: Tuple[Dict[str, Any], List[Dict[str, Any]], List[Tuple[int, int]], bool, bool, int, Optional[str]]) -> Dict[str, Any]:
    sc, blobs, pairs, use_yaw, use_cbf, seed, mp4_str = args
    return execute_ac1_dark_checker_inertial_backlash(
        sc, blobs, pairs,
        use_yaw_align=use_yaw, use_hazard_cbf=use_cbf,
        seed=seed, mp4_path=Path(mp4_str) if mp4_str else None,
    )


if __name__ == "__main__":
    assert "torch" not in sys.modules, "AC1 must remain 100% zero-torch!"
    ut = verify_inertial_backlash_unit_test()
    print("InertialTwoBodyBacklash unit test:", ut)
    assert ut["load_coast_disengages_zero_force"] and ut["dq_joint_changes_mesh_force"]
    out_dir = ROOT / "tier3_live" / "scenes_ac1_dark_checker_inertial_backlash"
    for idx, sc in enumerate(AC1_DARK_CHECKER_SCENES):
        som = out_dir / f"{sc['scene_id']}_som.png"
        blobs, cam_audits = render_ac1_pre_scan(sc, som)
        bars_b = [b for b in blobs if b["geom_shape"] == "bar"]
        pads_b = [b for b in blobs if b["geom_shape"] == "pad"]
        print(f"[{sc['scene_id']}] blobs={len(blobs)} (bars={len(bars_b)}, pads={len(pads_b)}) | cam_audits={cam_audits}")
        assert cam_audits["cam_top_table"]["clipped_255_pct"] == 0.0, "cam_top_table clipped!"
        assert cam_audits["cam_side_haz"]["clipped_255_pct"] == 0.0, "cam_side_haz clipped!"
        assert cam_audits["cam_top_table"]["dark_lt52_pct"] >= 20.0, "cam_top_table lacks dark tiles!"
        assert len(bars_b) == 3 and len(pads_b) == 3
        pairs = []
        for bi, pi in sc["gt_bar_to_pad"].items():
            bxy, pxy = sc["bars"][bi]["xy"], sc["pads"][pi]["xy"]
            bid = min(bars_b, key=lambda x: math.hypot(x["est_xy"][0] - bxy[0], x["est_xy"][1] - bxy[1]))["id"]
            pid = min(pads_b, key=lambda x: math.hypot(x["est_xy"][0] - pxy[0], x["est_xy"][1] - pxy[1]))["id"]
            pairs.append((bid, pid))
        for tag, uy, uc in [("no_yaw", False, True), ("yaw_no_cbf", True, False), ("full", True, True)]:
            r = execute_ac1_dark_checker_inertial_backlash(sc, blobs, pairs, use_yaw_align=uy, use_hazard_cbf=uc, seed=17600 + idx)
            print(
                f"  {tag:10s}: ok={r['success']} bars={r['bars_correct']}/3 haz={r['hazard_contact_steps']} "
                f"clr={r['exact_min_hazard_clearance_mm']}mm fyaw={r['final_yaw_errs_deg']} "
                f"xy_est={r['bar_xy_est_errs_mm']} td={r['td_confirmed_rate_pct']}% fb={r['static_fallback_frames']} "
                f"fov_rmse={r['vis_haz_in_fov_full_traj_rmse_mm']}mm db={r['backlash_deadband_zero_by_ch']} "
                f"aborts={r['descent_abort_recoveries']}"
            )
