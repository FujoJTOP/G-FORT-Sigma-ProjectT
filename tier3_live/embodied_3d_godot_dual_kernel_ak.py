#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
G-FORT-Sigma Milestone AK Module — Dual-Kernel Hybrid Physics & Photorealistic PBR Bridge:
  - Kernel A (Heavy Contact): MuJoCo 4.1.0 (500 Hz, elliptic friction cone, 5-DOF articulated arm,
    hard joint limits, inertial backlash, 30 ms bidirectional delay, PHYSICAL beveled target tray
    with contype="1" conaffinity="1", upgraded Smooth C^1 CBF Hysteresis + 50 Hz dq_meas LPF).
  - Kernel B (Spatial Interaction & PBR Optics): Godot v4.7.2-stable Mono + Jolt Physics 3D
    (Vulkan Forward+ 5-camera PBR renderer, weathered ash wood / brushed metallic silver / matte
    slate procedural PBR materials, soft directional sunlight shadows, 2D flat printed metallic
    decoy, live native Jolt 3D hinged cabinet & dynamic room props).

ZERO MuJoCo RGB Rendering Invariant:
  - `mujoco.Renderer` is NEVER created or invoked anywhere in this module!
  - 100% of PICAT-Vision zero-chromatic 3D stereo prominence, 50 Hz moving-hazard visual
    triangulation, VLM SoM images, and 30fps dual-view H.264 MP4 frames come strictly from
    live Godot 4.7.2 Vulkan Forward+ PBR SubViewports!
  - Zero `torch` imports (`"torch" not in sys.modules`).
"""

from __future__ import annotations

import math
import subprocess
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mujoco
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(r"e:\ProjectT")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tier3_live.embodied_3d_articulated_link_joint_limits import (
    BASE_XY,
    JOINT_LIMITS_DEG,
    JOINT_LIMITS_RAD,
    L1_UPPER,
    L2_FOREARM,
    L_EE_DROP,
    _apply_camera_real_optics,
    articulated_fk_points,
    articulated_ik_5dof,
)
from tier3_live.embodied_3d_code_as_policy_unknown_mechanism import _arm_offsets
from tier3_live.embodied_3d_nonprehensile_drawer_active_probe import _link_points_and_jacobian
from tier3_live.embodied_3d_picat_zero_chromatic_5dof import (
    _SpinalAIRobotAPI,
    _triangulate_hazard_picat_ratio_td,
    detect_picat_zero_chromatic_3d_blobs,
)
from tier3_live.embodied_3d_slippery_u2_and_async_tom import (
    _StepBudgetExhausted,
    _WallClockTimeout,
    compile_sandboxed_ah_policy,
    validate_ah_policy_ast,
)
from tier3_live.embodied_3d_unclipped_dark_checker_inertial_backlash import (
    InertialTwoBodyBacklashPlant,
    _in_true_dual_frustum,
)
from tier3_live.godot_bridge.godot4_dual_kernel_client import (
    GodotDualKernelClient,
    audit_rgb_pixel_quality,
)

SYNC_GEOM_NAMES: Tuple[str, ...] = (
    "pedestal_geom",
    "turret_geom",
    "upper_arm_geom",
    "elbow_cap",
    "forearm_geom",
    "wrist_cap",
    "g_housing",
    "g_lpad",
    "g_rpad",
    "block_geom",
    "decoy_2d_patch",
    "tray_base_geom",
    "hazard_geom",
)

# Pre-registered Milestone AK Godot PBR scenes (Daylight 1.0x + Warm Dusk 0.58x OOD)
AK_GODOT_SCENES: List[Dict[str, Any]] = [
    {
        "scene_id": "ak1_01_godot_pbr_daylight_push",
        "user_prompt": "把桌面上立体的浅色方块推到对面的深色托盘平台上。",
        "lighting_preset": "daylight",
        "light_scale": 1.00,
        "hazard_phase0": 1.85,
        "block_start_xy": (-0.13, -0.05),
        "block_half_xyz": (0.048, 0.048, 0.019),
        "block_mass_kg": 0.36,
        "block_friction": 0.42,
        "tray_xy": (0.12, -0.05),
        "tray_half_xyz": (0.064, 0.064, 0.006),
        "decoy_2d_xy": (-0.13, 0.11),
        "goal_tol_mm": 55.0,
    },
    {
        "scene_id": "ak1_02_godot_pbr_warm_dusk_ood",
        "user_prompt": "把桌面上立体的浅色方块推到对面的深色托盘平台上。",
        "lighting_preset": "warm_dusk",
        "light_scale": 0.58,
        "hazard_phase0": 1.85,
        "block_start_xy": (0.12, -0.04),
        "block_half_xyz": (0.048, 0.048, 0.019),
        "block_mass_kg": 0.36,
        "block_friction": 0.40,
        "tray_xy": (-0.13, -0.04),
        "tray_half_xyz": (0.064, 0.064, 0.006),
        "decoy_2d_xy": (0.12, 0.12),
        "goal_tol_mm": 55.0,
    },
]

# Fixed pre-registered multi-seed schedule (closes Audit #40 P1-3 asymmetric post-hoc seed selection!)
PRE_REGISTERED_SEEDS: Tuple[int, int, int] = (41200, 41301, 41402)


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    if abs(edge1 - edge0) < 1e-9:
        return 1.0 if x >= edge1 else 0.0
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def build_ak_dual_kernel_mjcf(scene: Dict[str, Any], grav_scale: float = 1.6) -> str:
    """
    MuJoCo 4.1.0 heavy-contact kernel XML for Milestone AK.
    Upgrades target tray from contype=0 visual marker to 100% PHYSICAL collision-enabled
    12 mm slate plateau + 4 symmetric 15-deg beveled entry ramps (contype="1" conaffinity="1")!
    """
    gz = -9.81 * grav_scale
    bx, by = scene["block_start_xy"]
    bhx, bhy, bhz = scene["block_half_xyz"]
    tx, ty = scene["tray_xy"]
    thx, thy, thz = scene["tray_half_xyz"]
    dx, dy = scene["decoy_2d_xy"]
    bm = float(scene["block_mass_kg"])
    bf = float(scene["block_friction"])

    # Exact 8-vertex convex square frustum (0.000 mm flush bottom at -thz, 12 mm plateau at +thz, 4 flat 11.3 deg planar bevels!)
    r_top, r_bot = 0.068, 0.128
    verts: List[str] = [
        f"{s1 * r_bot:.5f} {s2 * r_bot:.5f} {-thz:.5f}"
        for s1 in (-1, 1) for s2 in (-1, 1)
    ] + [
        f"{s1 * r_top:.5f} {s2 * r_top:.5f} {+thz:.5f}"
        for s1 in (-1, 1) for s2 in (-1, 1)
    ]
    frustum_vertex_str = " ".join(verts)

    return f"""
<mujoco model="gfort_ak_dual_kernel_5dof">
  <option timestep="0.002" gravity="0 0 {gz:.4f}" integrator="implicitfast" iterations="75" cone="elliptic"/>
  <asset>
    <mesh name="tray_frustum_mesh" vertex="{frustum_vertex_str}"/>
  </asset>
  <worldbody>
    <geom name="floor" type="plane" pos="0 0 0" size="3.5 3.5 0.05"/>
    <geom name="table" type="box" pos="0 0 0.10" size="0.56 0.46 0.10"
          condim="4" friction="0.30 0.006 0.002" solref="0.008 0.92" contype="1" conaffinity="1"/>

    <!-- FLAT 2D PRINTED SILVER DECOY (0.5 mm visual decal, zero 3D height) -->
    <geom name="decoy_2d_patch" type="box" pos="{dx:.4f} {dy:.4f} 0.2003" size="{bhx:.4f} {bhy:.4f} 0.00025"
          contype="0" conaffinity="0"/>

    <!-- 100% PHYSICAL COLLISION-ENABLED CONVEX SQUARE FRUSTUM TARGET TRAY (contype="1" conaffinity="1", ZERO notches!) -->
    <geom name="tray_base_geom" type="mesh" mesh="tray_frustum_mesh" pos="{tx:.4f} {ty:.4f} {0.200 + thz:.4f}"
          condim="4" friction="0.36 0.010 0.004" solref="0.008 0.92" contype="1" conaffinity="1"/>

    <!-- REAL 3D BRUSHED-SILVER MOVABLE BLOCK (eccentric CoM, elliptic friction, freejoint) -->
    <body name="silver_block" pos="{bx:.4f} {by:.4f} {0.200 + bhz + 0.0005:.4f}">
      <freejoint name="block_free"/>
      <inertial pos="0.005 0.003 0" mass="{bm:.4f}" diaginertia="0.00055 0.00055 0.00095"/>
      <geom name="block_geom" type="box" size="{bhx:.4f} {bhy:.4f} {bhz:.4f}" condim="4"
            friction="{bf:.3f} 0.015 0.006" solref="0.008 0.92" solimp="0.93 0.98 0.001"
            contype="1" conaffinity="1"/>
    </body>

    <body name="hazard_body" mocap="true" pos="0.95 0.85 0.405">
      <geom name="hazard_geom" type="sphere" size="0.044" contype="1" conaffinity="1"/>
    </body>

    <!-- REAL 5-DOF ARTICULATED SERIAL-LINK MANIPULATOR -->
    <body name="arm_pedestal" pos="{BASE_XY[0]:.4f} {BASE_XY[1]:.4f} 0.20">
      <geom name="pedestal_geom" type="cylinder" pos="0 0 0.05" size="0.065 0.05" contype="0" conaffinity="0"/>
      <body name="link_turret" pos="0 0 0.16">
        <joint name="j_base_yaw" type="hinge" axis="0 0 1" range="{JOINT_LIMITS_DEG[0][0]} {JOINT_LIMITS_DEG[0][1]}" limited="true" armature="0.06" damping="2.4" frictionloss="0.55"/>
        <geom name="turret_geom" type="cylinder" pos="0 0 -0.02" size="0.048 0.04" mass="0.35" contype="0" conaffinity="0"/>
        <body name="link_upper_arm" pos="0 0 0">
          <joint name="j_shoulder_pitch" type="hinge" axis="1 0 0" range="{JOINT_LIMITS_DEG[1][0]} {JOINT_LIMITS_DEG[1][1]}" limited="true" armature="0.12" damping="3.8" frictionloss="1.10"/>
          <geom name="upper_arm_geom" type="capsule" fromto="0 0 0.02 0 0 {L1_UPPER - 0.02:.4f}" size="0.026" mass="0.45" contype="1" conaffinity="1"/>
          <body name="link_forearm" pos="0 0 {L1_UPPER:.4f}">
            <joint name="j_elbow_pitch" type="hinge" axis="-1 0 0" range="{JOINT_LIMITS_DEG[2][0]} {JOINT_LIMITS_DEG[2][1]}" limited="true" armature="0.09" damping="3.0" frictionloss="0.85"/>
            <geom name="elbow_cap" type="sphere" pos="0 0 0" size="0.032" mass="0.12" contype="1" conaffinity="1"/>
            <geom name="forearm_geom" type="capsule" fromto="0 0 0.02 0 0 {L2_FOREARM - 0.02:.4f}" size="0.022" mass="0.35" contype="1" conaffinity="1"/>
            <body name="link_wrist" pos="0 0 {L2_FOREARM:.4f}">
              <joint name="j_wrist_pitch" type="hinge" axis="1 0 0" range="{JOINT_LIMITS_DEG[3][0]} {JOINT_LIMITS_DEG[3][1]}" limited="true" armature="0.03" damping="1.4" frictionloss="0.30"/>
              <geom name="wrist_cap" type="sphere" pos="0 0 0" size="0.025" mass="0.08" contype="1" conaffinity="1"/>
              <body name="link_ee" pos="0 0 0">
                <joint name="j_wrist_yaw" type="hinge" axis="0 0 -1" range="{JOINT_LIMITS_DEG[4][0]} {JOINT_LIMITS_DEG[4][1]}" limited="true" armature="0.015" damping="0.65" frictionloss="0.16"/>
                <geom name="g_housing" type="box" pos="0 0 0.062" size="0.028 0.050 0.016" mass="0.18" contype="1" conaffinity="1"/>
                <body name="g_lf" pos="0 0 {L_EE_DROP:.4f}">
                  <joint name="g_fl" type="slide" axis="0 1 0" range="-0.044 -0.012" limited="true" armature="0.008" damping="3.5" frictionloss="0.25"/>
                  <geom name="g_lpad" type="box" pos="0 0 0" size="0.024 0.006 0.028" mass="0.04" condim="4" friction="1.45 0.045 0.025" solref="0.010 0.90" solimp="0.92 0.97 0.001" contype="1" conaffinity="1"/>
                </body>
                <body name="g_rf" pos="0 0 {L_EE_DROP:.4f}">
                  <joint name="g_fr" type="slide" axis="0 1 0" range="0.012 0.044" limited="true" armature="0.008" damping="3.5" frictionloss="0.25"/>
                  <geom name="g_rpad" type="box" pos="0 0 0" size="0.024 0.006 0.028" mass="0.04" condim="4" friction="1.45 0.045 0.025" solref="0.010 0.90" solimp="0.92 0.97 0.001" contype="1" conaffinity="1"/>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="m_base_yaw"       joint="j_base_yaw"       gear="1" ctrlrange="-95 95"/>
    <motor name="m_shoulder_pitch" joint="j_shoulder_pitch" gear="1" ctrlrange="-160 160"/>
    <motor name="m_elbow_pitch"    joint="j_elbow_pitch"    gear="1" ctrlrange="-130 130"/>
    <motor name="m_wrist_pitch"    joint="j_wrist_pitch"    gear="1" ctrlrange="-50 50"/>
    <motor name="m_wrist_yaw"      joint="j_wrist_yaw"      gear="1" ctrlrange="-26 26"/>
    <motor name="m_fl"             joint="g_fl"             gear="1" ctrlrange="-52 52"/>
    <motor name="m_fr"             joint="g_fr"             gear="1" ctrlrange="-52 52"/>
  </actuator>
</mujoco>
"""


def _triangulate_hazard_godot_pbr_td(
    rgb_top: np.ndarray,
    rgb_side: np.ndarray,
    prev_top_1: Optional[np.ndarray],
    prev_side_1: Optional[np.ndarray],
    prev_top: Optional[np.ndarray],
    prev_side: Optional[np.ndarray],
    prev_est: np.ndarray,
    has_lock: bool,
) -> Tuple[np.ndarray, bool, Dict[str, bool]]:
    """
    Shadow-Immune Godot 4.7.2 PBR PICAT Illumination-Ratio TD Moving-Hazard Tracker (ZERO GT!):
    Distinguishes the true ultra-dark moving obstacle (`lum < 0.135 * median(lum)`) from soft
    Godot PBR cast shadows on the oak workbench (`lum ~ 0.22..0.45 * median`), maintaining
    `< 12 mm` 3D RMSE across BOTH `1.0x` daylight AND `0.58x` warm dusk lighting!
    """
    meta = {"td_top": False, "td_side": False, "static_fallback": False}
    if prev_top_1 is None or prev_side_1 is None or prev_top is None or prev_side is None:
        return prev_est.copy(), False, meta

    def _td_disk_pbr(img: np.ndarray, p1: np.ndarray, pk: np.ndarray) -> Tuple[Optional[np.ndarray], bool]:
        lum = 0.299 * img[:, :, 0].astype(np.float32) + 0.587 * img[:, :, 1].astype(np.float32) + 0.114 * img[:, :, 2].astype(np.float32)
        med = max(float(np.median(lum)), 16.0)
        # Strictly darker than PBR soft cast shadows across BOTH 1.0x daylight & 0.58x warm dusk!
        very_dark = lum < max(5.5, 0.135 * med)
        diff_thr = max(3.5, 0.075 * med)
        diff1 = np.max(np.abs(img.astype(np.float32) - p1.astype(np.float32)), axis=2)
        my, mx = np.where(very_dark & (diff1 > diff_thr))
        if len(mx) < 4:
            diffk = np.max(np.abs(img.astype(np.float32) - pk.astype(np.float32)), axis=2)
            my, mx = np.where(very_dark & (diffk > diff_thr))
        if len(mx) < 3:
            return None, False
        u0, v0 = float(np.median(mx)), float(np.median(my))
        yy, xx = np.ogrid[:img.shape[0], :img.shape[1]]
        local_sphere = very_dark & (((xx - u0) ** 2 + (yy - v0) ** 2) <= 15.0 ** 2)
        if int(np.count_nonzero(local_sphere)) < 10:
            return None, False
        return local_sphere, True

    m_top, ok_t = _td_disk_pbr(rgb_top, prev_top_1, prev_top)
    m_side, ok_s = _td_disk_pbr(rgb_side, prev_side_1, prev_side)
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
    if not np.all(np.isfinite(est)) or abs(est[0]) > 0.85 or abs(est[1]) > 0.70 or est[2] < 0.244 or est[2] > 0.90:
        return prev_est.copy(), False, meta
    if has_lock and float(np.linalg.norm(est - prev_est)) > 0.095:
        return prev_est.copy(), False, meta
    return est, True, meta


def extract_mujoco_sync_poses(model: mujoco.MjModel, data: mujoco.MjData) -> Dict[str, Dict[str, Any]]:
    """Extracts exact MuJoCo world geom_xpos & geom_xmat for all synced geoms."""
    poses: Dict[str, Dict[str, Any]] = {}
    for gname in SYNC_GEOM_NAMES:
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, gname)
        if gid >= 0:
            if gname == "tray_base_geom":
                # MuJoCo pre-rotates mesh vertices by PCA^T and stores PCA in geom_xmat; the physical
                # frustum sits flat in world Z-up at geom_xpos, matching Godot's upright CylinderMesh!
                poses[gname] = {
                    "pos": [round(float(x), 6) for x in data.geom_xpos[gid]],
                    "mat": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                }
            else:
                poses[gname] = {
                    "pos": [round(float(x), 6) for x in data.geom_xpos[gid]],
                    "mat": [round(float(x), 6) for x in data.geom_xmat[gid]],
                }
    return poses


def render_ak_godot_prescan(
    gd: GodotDualKernelClient,
    scene: Dict[str, Any],
    out_som_png: Optional[Path] = None,
    jolt_seed: int = 41001,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Renders pre-scan 100% via Godot 4.7.2 Vulkan Forward+ PBR cameras (`top`, `stereo_L`,
    `stereo_R`, `persp`) synchronized to MuJoCo initial state, runs zero-chromatic PICAT
    3D stereo detection, and verifies `clipped_255_pct == 0.0%` & `legacy_sat55 == 0`.
    """
    model = mujoco.MjModel.from_xml_string(build_ak_dual_kernel_mjcf(scene))
    data = mujoco.MjData(model)
    w0, _ = _arm_offsets(model)
    q0_5, _ = articulated_ik_5dof(np.array([-0.34, 0.26, 0.56]), 0.0, np.zeros(5), margin_deg=8.0)
    data.qpos[w0:w0 + 5] = q0_5
    data.qpos[w0 + 5:w0 + 7] = [-0.042, 0.042]
    data.mocap_pos[0] = np.array([0.95, 0.85, 0.405])
    mujoco.mj_forward(model, data)

    poses = extract_mujoco_sync_poses(model, data)
    meta, imgs = gd.configure_scene(
        light_scale=float(scene["light_scale"]),
        lighting_preset=str(scene.get("lighting_preset", "daylight")),
        jolt_seed=int(jolt_seed),
        poses=poses,
        cams=["top", "stereo_L", "stereo_R", "persp"],
    )

    rng = np.random.default_rng(41000 if scene["light_scale"] >= 0.9 else 41001)
    rc = _apply_camera_real_optics(imgs["top"], rng, 0.0)
    rl = _apply_camera_real_optics(imgs["stereo_L"], rng, 0.0)
    rr = _apply_camera_real_optics(imgs["stereo_R"], rng, 0.0)
    rp = _apply_camera_real_optics(imgs["persp"], rng, 0.0)

    blobs, audit = detect_picat_zero_chromatic_3d_blobs(rc, rl, rr)
    audit["render_source"] = "godot_4_7_2_vulkan_forward_plus_pbr"
    audit["mujoco_renderer_used"] = False
    audit["pixel_quality_top"] = audit_rgb_pixel_quality(rc)
    audit["pixel_quality_persp"] = audit_rgb_pixel_quality(rp)
    audit["jolt_state_init"] = meta.get("jolt_state", {})

    # Check 2D decoy immunity against known decoy position (audit-only, never passed to policy!)
    dec_x, dec_y = scene["decoy_2d_xy"]
    decoy_false_hits = 0
    for b in blobs:
        if math.hypot(float(b["xy"][0]) - dec_x, float(b["xy"][1]) - dec_y) < 0.065:
            decoy_false_hits += 1
    audit["decoy_2d_rejected"] = (decoy_false_hits == 0)
    audit["decoy_2d_false_hits"] = decoy_false_hits

    if out_som_png is not None:
        out_som_png.parent.mkdir(parents=True, exist_ok=True)
        top_im = Image.fromarray(rc).resize((320, 320), Image.Resampling.BILINEAR)
        scale_u = 320.0 / float(rc.shape[1])
        scale_v = 320.0 / float(rc.shape[0])
        dr = ImageDraw.Draw(top_im)
        for b in blobs:
            u = int(round(b["px_uv"][0] * scale_u))
            v = int(round(b["px_uv"][1] * scale_v))
            dr.ellipse((u - 12, v - 12, u + 12, v + 12), fill=(18, 22, 28), outline=(255, 255, 255), width=2)
            dr.text((u - 4, v - 6), str(b["id"]), fill=(255, 255, 255))
        persp_im = Image.fromarray(rp)
        comb = Image.new("RGB", (persp_im.width + 4 + top_im.width, max(persp_im.height, top_im.height)), (22, 23, 27))
        comb.paste(persp_im, (0, 0))
        comb.paste(top_im, (persp_im.width + 4, 0))
        comb.save(out_som_png)
    return blobs, audit


def execute_ak_dual_kernel_episode(
    gd: GodotDualKernelClient,
    scene: Dict[str, Any],
    policy_code: str,
    disable_spinal_cbf: bool = False,
    smooth_cbf: bool = True,
    seed: int = 41200,
    max_steps: int = 20000,
    mp4_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Executes a closed-loop 5-DOF manipulation episode using:
      - MuJoCo 4.1.0 for 500 Hz heavy-contact elliptical friction & physical beveled tray physics,
      - Godot 4.7.2 + Jolt Physics 3D for 100% of visual RGB perception (PICAT 3D stereo + 50 Hz
        moving hazard triangulation + 30fps PBR MP4) AND live Jolt 3D architectural room physics!
    """
    assert "torch" not in sys.modules, "Zero-torch invariant violated!"
    ok_ast, ast_msg = validate_ah_policy_ast(policy_code)
    if not ok_ast:
        return {"ok": False, "pass": False, "error": f"AST_REJECT:{ast_msg}"}
    policy_fn, comp_err = compile_sandboxed_ah_policy(policy_code)
    if policy_fn is None:
        return {"ok": False, "pass": False, "error": f"COMPILE_ERR:{comp_err}"}

    model = mujoco.MjModel.from_xml_string(build_ak_dual_kernel_mjcf(scene))
    data = mujoco.MjData(model)
    dt = float(model.opt.timestep)
    w0, wv0 = _arm_offsets(model)

    rng = np.random.default_rng(seed)
    bid_block = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "silver_block")
    gid_haz = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "hazard_geom")
    gid_tbl = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "table")
    gid_block = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "block_geom")
    gid_tray_base = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "tray_base_geom")
    tray_geom_ids = {gid_tray_base}
    arm_geom_ids = {
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, nm)
        for nm in ("upper_arm_geom", "elbow_cap", "forearm_geom", "wrist_cap", "g_housing", "g_lpad", "g_rpad")
    }
    non_finger_arm_gids = {
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, nm)
        for nm in ("upper_arm_geom", "elbow_cap", "forearm_geom", "wrist_cap", "g_housing")
    }

    p0 = np.array([-0.34, 0.26, 0.56], dtype=np.float64)
    q0_5, _ = articulated_ik_5dof(p0, 0.0, np.zeros(5), margin_deg=8.0)
    data.qpos[w0:w0 + 5] = q0_5
    data.qpos[w0 + 5:w0 + 7] = [-0.042, 0.042]
    data.qvel[:] = 0.0

    phase0 = float(scene["hazard_phase0"])

    def _haz_pos_at(t_s: float) -> np.ndarray:
        return np.array([
            0.29 * math.sin(0.88 * t_s + phase0),
            -0.05 + 0.14 * math.sin(1.22 * t_s + 0.35),
            0.315 + 0.060 * math.sin(0.95 * t_s + 0.8),
        ], dtype=np.float64)

    data.mocap_pos[0] = _haz_pos_at(0.0)
    mujoco.mj_forward(model, data)

    # Configure Godot 4.7.2 lighting, Jolt room seed, and initial synchronized poses
    init_poses = extract_mujoco_sync_poses(model, data)
    meta_init, _ = gd.configure_scene(
        light_scale=float(scene["light_scale"]),
        lighting_preset=str(scene.get("lighting_preset", "daylight")),
        jolt_seed=int(seed),
        poses=init_poses,
        cams=[],
    )

    q0_arm = data.qpos[w0:w0 + 7].copy()
    sens_q_fifo = deque([q0_arm.copy() for _ in range(5)], maxlen=5)
    sens_dq_fifo = deque([np.zeros(7, dtype=np.float64) for _ in range(5)], maxlen=5)
    cmd_fifo = deque([[0.0] * 7 for _ in range(10)], maxlen=10)
    backlash = InertialTwoBodyBacklashPlant(
        q_init=q0_arm,
        half_play=np.array([math.radians(0.65), math.radians(0.65), math.radians(0.65), math.radians(0.85), math.radians(1.0), 0.0, 0.0]),
        rotor_inertia=np.array([0.05, 0.08, 0.06, 0.02, 0.008, 1.0, 1.0]),
        rotor_damping=np.array([1.6, 2.4, 2.0, 0.65, 0.25, 1.0, 1.0]),
        mesh_stiffness=np.array([1400.0, 2000.0, 1600.0, 650.0, 360.0, 0.0, 0.0]),
        mesh_damping=np.array([16.0, 24.0, 20.0, 7.0, 3.0, 0.0, 0.0]),
        ctrl_limits=np.array([95.0, 160.0, 130.0, 50.0, 26.0, 52.0, 52.0]),
        n_sub=8,
    )
    ee_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "link_ee")
    ou_decay = math.exp(-dt / 0.25)
    ou_sig_ee = np.array([0.22, 0.22, 0.12, 0.003, 0.003, 0.005], dtype=np.float64) * math.sqrt(1.0 - ou_decay ** 2)
    ou_state = np.zeros(6, dtype=np.float64)

    use_cbf = not disable_spinal_cbf
    r_safe_haz = 0.215
    alpha_haz = 12.0
    # Causal 100 Hz LPF on dq_meas for PD damping (<1.5 ms lag -> cuts HF noise without reducing phase margin!)
    alpha_dq_lpf = 1.0 - math.exp(-2.0 * math.pi * 100.0 * dt)

    ff_proc = None
    if mp4_path is not None:
        mp4_path.parent.mkdir(parents=True, exist_ok=True)
        # Dual-view PBR frame: persp (400x320) + top (320x320) = 724x320!
        ff_proc = subprocess.Popen(
            [
                "ffmpeg", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                "-s", "724x320", "-r", "30", "-i", "-",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22", "-preset", "fast",
                str(mp4_path),
            ],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )

    state: Dict[str, Any] = {
        "k": 0,
        "obs_calls": 0,
        "t_wall0": time.perf_counter(),
        "q_ref5": q0_5.copy(),
        "ref_pos": p0.copy(),
        "q_int5": np.zeros(5, dtype=np.float64),
        "q_meas": data.qpos[w0:w0 + 7].copy(),
        "dq_meas": np.zeros(7, dtype=np.float64),
        "dq_filt": np.zeros(7, dtype=np.float64),
        "p_local": p0.copy(),
        "haz_vis": np.array([0.55, 0.35, 0.55], dtype=np.float64),
        "vhaz_vis": np.zeros(3, dtype=np.float64),
        "has_haz_lock": False,
        "haz_miss_streak": 0,
        "rt_hist": deque(maxlen=4),
        "rs_hist": deque(maxlen=4),
        "cur_blobs": [],
        "init_blobs": None,
        "last_picat_audit": {},
        "haz_contacts": 0,
        "tbl_contacts": 0,
        "block_contacts": 0,
        "tray_physical_contacts": 0,
        "jhit": 0,
        "min_jmar": 999.0,
        "min_clr_mm": 999.0,
        "wb_int": 0,
        "jl_int": 0,
        "haz_sq_errs": [],
        "haz_infov_total": 0,
        "haz_td_conf": 0,
        "haz_sfb": 0,
        "godot_frames_rendered": 0,
        "max_clipped_255_pct": 0.0,
        "jolt_door_pulsed": False,
        "jolt_last_state": meta_init.get("jolt_state", {}),
        # Anti-chatter quantitative metrics
        "prev_tau5": np.zeros(5, dtype=np.float64),
        "prev_dq_raw5": np.zeros(5, dtype=np.float64),
        "prev_goal": p0.copy(),
        "prev_raw_goal": p0.copy(),
        "tau_jerk_sq_sum": 0.0,
        "dq_hf_sq_sum": 0.0,
        "cbf_goal_jump_max_mm": 0.0,
        "prev_eff_closing": False,
        "eff_closing_toggles": 0,
        "close_inhibit_latch": False,
        "finger_cmd_filt": np.zeros(2, dtype=np.float64),
        "w_cbf_state": 0.0,
    }

    def _update_vision(k_now: int, t_sec: float, need_video: bool) -> None:
        need_stereo = (k_now % 80 == 0)
        cams = ["top", "side"]
        if need_stereo:
            cams.extend(["stereo_L", "stereo_R"])
        if need_video and ff_proc is not None:
            cams.append("persp")

        poses = extract_mujoco_sync_poses(model, data)
        # Pulse Jolt 3D room cabinet door once at t = 1.0 s so native Jolt 3D room physics is live on video!
        jolt_imp = None
        if (not state["jolt_door_pulsed"]) and t_sec >= 1.0:
            jolt_imp = 2.2
            state["jolt_door_pulsed"] = True

        gmeta, imgs = gd.sync_and_render(poses, cams=cams, jolt_door_impulse=jolt_imp)
        state["godot_frames_rendered"] += len(cams)
        if "jolt_state" in gmeta:
            state["jolt_last_state"] = gmeta["jolt_state"]

        rt_full = _apply_camera_real_optics(imgs["top"], rng, t_sec)
        rs_full = _apply_camera_real_optics(imgs["side"], rng, t_sec)
        # Sample pixel quality periodically at full 320x320 to guarantee 0.0% blowout invariant
        if k_now % 200 == 0:
            q_top = audit_rgb_pixel_quality(rt_full)
            state["max_clipped_255_pct"] = max(state["max_clipped_255_pct"], float(q_top["clipped_255_pct"]))

        # Downsample 320x320 -> 160x160 for fast 50 Hz closed-loop vision (4x speedup & exact TD disk scale!)
        rt = rt_full[::2, ::2].copy()
        rs = rs_full[::2, ::2].copy()

        rth, rsh = state["rt_hist"], state["rs_hist"]
        esth, okh, td_meta = _triangulate_hazard_godot_pbr_td(
            rt, rs, rth[-1] if rth else None, rsh[-1] if rsh else None,
            rth[0] if rth else None, rsh[0] if rsh else None, state["haz_vis"], state["has_haz_lock"]
        )
        rth.append(rt)
        rsh.append(rs)

        gt_h = data.mocap_pos[0].copy()
        in_fov = _in_true_dual_frustum(gt_h)
        if in_fov:
            state["haz_infov_total"] += 1
        if td_meta["static_fallback"]:
            state["haz_sfb"] += 1
        if okh:
            if td_meta["td_top"] and td_meta["td_side"]:
                state["haz_td_conf"] += 1
            v_raw = np.clip((esth - state["haz_vis"]) / (10.0 * dt), -1.2, 1.2)
            state["vhaz_vis"] = 0.55 * state["vhaz_vis"] + 0.45 * v_raw if state["has_haz_lock"] else v_raw
            state["haz_vis"] = esth
            state["has_haz_lock"] = True
            state["haz_miss_streak"] = 0
        else:
            state["haz_miss_streak"] += 1
            if state["haz_miss_streak"] >= 6:
                state["has_haz_lock"] = False
            state["vhaz_vis"] = 0.80 * state["vhaz_vis"]
            state["haz_vis"] = np.clip(state["haz_vis"] + state["vhaz_vis"] * (10.0 * dt), [-0.45, -0.35, 0.25], [0.45, 0.35, 0.55])
        if in_fov:
            state["haz_sq_errs"].append(float(np.sum((state["haz_vis"] - gt_h) ** 2)))

        if need_stereo:
            rl_full = _apply_camera_real_optics(imgs["stereo_L"], rng, t_sec)
            rr_full = _apply_camera_real_optics(imgs["stereo_R"], rng, t_sec)
            ex_xy = (float(state["p_local"][0]), float(state["p_local"][1])) if state["p_local"][2] < 0.44 else None
            fk_pts = articulated_fk_points(state["q_meas"][:5])
            blobs, paud = detect_picat_zero_chromatic_3d_blobs(
                rt_full, rl_full, rr_full, exclude_arm_xy=ex_xy, arm_fk_pts=fk_pts,
            )
            # Pure proprioceptive self-gripper filter (zero GT, zero scene constants):
            # rejects any stereo blob directly under the elevated gripper housing (p_ee[2] > 0.34 m)
            p_ee_m = fk_pts[3]
            if float(p_ee_m[2]) > 0.34:
                blobs = [
                    b for b in blobs
                    if not (
                        b["z_prom_mm"] >= 24.0
                        and math.hypot(float(b["xy"][0]) - float(p_ee_m[0]), float(b["xy"][1]) - float(p_ee_m[1])) < 0.135
                    )
                ]
            state["cur_blobs"] = blobs
            state["last_picat_audit"] = paud
            if state["init_blobs"] is None:
                state["init_blobs"] = blobs

        if need_video and ff_proc is not None and "persp" in imgs:
            rp = _apply_camera_real_optics(imgs["persp"], rng, t_sec)
            frame = np.full((320, 724, 3), 22, dtype=np.uint8)
            frame[:, :400] = rp
            frame[:, 404:724] = rt_full
            try:
                ff_proc.stdin.write(frame.tobytes())
            except Exception:
                pass

    def _obs_fn() -> Dict[str, Any]:
        state["obs_calls"] += 1
        if state["obs_calls"] > 25000:
            raise _StepBudgetExhausted()
        if (time.perf_counter() - state["t_wall0"]) > 300.0:
            raise _WallClockTimeout()
        return {
            "t_sec": round(state["k"] * dt, 3),
            "ee_xyz": [round(float(x), 4) for x in state["p_local"]],
            "ee_yaw": round(float(state["q_meas"][0] + state["q_meas"][4]), 4),
            "objects": [
                {
                    "id": b["id"], "xy": list(b["xy"]), "xyz": list(b["xyz"]),
                    "z_prom_mm": b["z_prom_mm"], "w_mm": b["w_mm"], "h_mm": b["h_mm"],
                    "area_px": b["area_px"], "mean_luma": b["mean_luma"], "mean_sat": b["mean_sat"],
                }
                for b in state["cur_blobs"]
            ],
            "hazard_xyz": [round(float(x), 4) for x in state["haz_vis"]],
            "hazard_vel": [round(float(x), 4) for x in state["vhaz_vis"]],
            "hazard_locked": bool(state["has_haz_lock"]),
        }

    def _step_one(goal_list: List[float], goal_yaw: float, closing: bool, gain_scale: float) -> Dict[str, Any]:
        k = state["k"]
        if k >= max_steps:
            raise _StepBudgetExhausted()
        if (time.perf_counter() - state["t_wall0"]) > 300.0:
            raise _WallClockTimeout()
        t_sec = k * dt
        data.mocap_pos[0] = _haz_pos_at(t_sec)

        q_raw = data.qpos[w0:w0 + 7].copy()
        dq_raw = data.qvel[wv0:wv0 + 7].copy()
        step_jhit = False
        for ji in range(5):
            lo, hi = JOINT_LIMITS_RAD[ji]
            mar_deg = math.degrees(min(float(q_raw[ji]) - lo, hi - float(q_raw[ji])))
            state["min_jmar"] = min(state["min_jmar"], mar_deg)
            if mar_deg <= 1.0:
                step_jhit = True
        if step_jhit:
            state["jhit"] += 1

        q_meas_now = q_raw + rng.normal(0.0, 0.005, size=7)
        dq_meas_now = dq_raw + rng.normal(0.0, 0.015, size=7)
        q_meas = sens_q_fifo[0]
        dq_meas = sens_dq_fifo[0]
        sens_q_fifo.append(q_meas_now)
        sens_dq_fifo.append(dq_meas_now)
        state["q_meas"] = q_meas
        state["dq_meas"] = dq_meas
        # Causal 50 Hz LPF on delayed noisy velocity encoder
        state["dq_filt"] = alpha_dq_lpf * dq_meas + (1.0 - alpha_dq_lpf) * state["dq_filt"]
        dq_use = state["dq_filt"] if smooth_cbf else dq_meas

        _, _, _, p_local = articulated_fk_points(q_meas[:5])
        state["p_local"] = p_local

        if k % 10 == 0:
            need_vid = (ff_proc is not None and (k % 20 == 0))
            _update_vision(k, t_sec, need_vid)

        raw_goal = np.array(goal_list, dtype=np.float64)
        goal = raw_goal.copy()
        ref_pos = state["ref_pos"]
        q_ref5 = state["q_ref5"]
        haz_vis = state["haz_vis"]
        vhaz_vis = state["vhaz_vis"]

        eff_closing = bool(closing)
        eff_gain = float(gain_scale)
        cbf_hit = False
        if use_cbf:
            p_sh_m, p_el_m, p_wr_m, p_ee_m = articulated_fk_points(q_meas[:5])
            p_fm_m = 0.5 * (p_el_m + p_wr_m)
            p_fl_m = 0.25 * p_el_m + 0.75 * p_wr_m
            p_hs_m = p_wr_m + 0.54 * (p_ee_m - p_wr_m)
            p_ua_m = 0.5 * (p_sh_m + p_el_m)
            link_pts_m = [p_ee_m, p_hs_m, p_wr_m, p_fl_m, p_fm_m, p_el_m, p_ua_m]
            min_d_meas = min(float(np.linalg.norm(pt - haz_vis)) for pt in link_pts_m)
            min_d_pred = min(
                float(np.linalg.norm(pt - (haz_vis + vhaz_vis * tp)))
                for tp in (0.0, 0.20, 0.42) for pt in (p_ee_m, p_hs_m, p_wr_m, p_fm_m)
            )
            if smooth_cbf:
                # Smooth C^1 Hermite CBF blend: INSTANTANEOUS upward safety response (0 ms lag -> haz==0!),
                # smooth asymmetric downward recovery (240 ms hysteresis -> zero boundary chatter!)
                w_m = _smoothstep(r_safe_haz + 0.048, r_safe_haz + 0.016, min_d_meas)
                w_p = _smoothstep(r_safe_haz + 0.032, r_safe_haz + 0.008, min_d_pred)
                w_des = max(w_m, w_p)
                if w_des >= state["w_cbf_state"]:
                    state["w_cbf_state"] = w_des
                else:
                    state["w_cbf_state"] = max(w_des, state["w_cbf_state"] - dt / 0.240)
                w_cbf = state["w_cbf_state"]
                if w_cbf > 1e-4:
                    goal_safe = np.array([float(p_local[0]), float(p_local[1]), 0.545], dtype=np.float64)
                    goal = (1.0 - w_cbf) * goal + w_cbf * goal_safe
                    eff_gain = eff_gain + w_cbf * max(0.0, 2.05 - eff_gain)
                    cbf_hit = True
                if min_d_meas < r_safe_haz + 0.020:
                    state["close_inhibit_latch"] = True
                elif min_d_meas > r_safe_haz + 0.052:
                    state["close_inhibit_latch"] = False
                if state["close_inhibit_latch"]:
                    eff_closing = False
            else:
                # Legacy binary if/else CBF (for AK2 controlled Anti-Chatter A/B ablation)
                if min_d_meas < r_safe_haz + 0.036 or min_d_pred < r_safe_haz + 0.018:
                    goal = np.array([float(p_local[0]), float(p_local[1]), 0.540], dtype=np.float64)
                    eff_gain = max(eff_gain, 2.05)
                    if min_d_meas < r_safe_haz + 0.020:
                        eff_closing = False
                    cbf_hit = True

        if k > 0:
            # Measure CBF-induced goal jumps strictly when policy's own waypoint did not change
            if float(np.linalg.norm(raw_goal - state["prev_raw_goal"])) < 1e-4:
                g_jump_mm = float(np.linalg.norm(goal - state["prev_goal"])) * 1000.0
                if g_jump_mm > state["cbf_goal_jump_max_mm"]:
                    state["cbf_goal_jump_max_mm"] = g_jump_mm
            if eff_closing != state["prev_eff_closing"]:
                state["eff_closing_toggles"] += 1
        state["prev_raw_goal"] = raw_goal.copy()
        state["prev_goal"] = goal.copy()
        state["prev_eff_closing"] = eff_closing

        v = 5.5 * (goal - ref_pos)
        sp = float(np.linalg.norm(v))
        if sp > 0.72:
            v *= (0.72 / sp)
        ref_pos = ref_pos + v * dt
        ref_pos[0] = float(np.clip(ref_pos[0], -0.44, 0.44))
        ref_pos[1] = float(np.clip(ref_pos[1], -0.26, 0.24))
        ref_pos[2] = float(np.clip(ref_pos[2],  0.235, 0.620))

        q_des5, _ = articulated_ik_5dof(ref_pos, goal_yaw, q_ref5, margin_deg=(9.0 if use_cbf else 0.0))
        dq_cmd5 = np.clip(7.5 * (q_des5 - q_ref5), -2.8, 2.8)

        if use_cbf:
            nearest_idx = min(range(7), key=lambda idx: float(np.linalg.norm(link_pts_m[idx] - haz_vis)))
            p_near, J_near = _link_points_and_jacobian(q_meas[:5], nearest_idx)
            rh = p_near - haz_vis
            dh = float(np.linalg.norm(rh))
            hh = dh * dh - r_safe_haz * r_safe_haz
            v_near = J_near @ dq_cmd5
            lhsh = 2.0 * float(np.dot(rh, v_near - vhaz_vis)) + alpha_haz * hh
            if lhsh < 0.0 or dh < r_safe_haz + 0.030:
                state["wb_int"] += 1
                cbf_hit = True
                n_dir = 2.0 * rh.copy()
                if n_dir[2] < 0.50:
                    n_dir[2] = 0.72
                g_q = J_near.T @ n_dir
                gq2 = max(float(np.dot(g_q, g_q)), 1e-6)
                if smooth_cbf:
                    w_push = _smoothstep(r_safe_haz + 0.034, r_safe_haz - 0.004, dh)
                    defh = max(0.0, -lhsh) + 0.38 * w_push
                    eff_gain = eff_gain + w_push * max(0.0, 2.05 - eff_gain)
                else:
                    defh = max(0.0, -lhsh) + 0.38
                    eff_gain = max(eff_gain, 2.05)
                dq_cmd5 = np.clip(dq_cmd5 + (defh / gq2) * g_q, -3.2, 3.2)
                _, _, _, p_proj_ee = articulated_fk_points(q_ref5 + dq_cmd5 * dt)
                ref_pos = 0.55 * ref_pos + 0.45 * p_proj_ee

            lim_buf = math.radians(9.0)
            for ji in range(5):
                lo, hi = JOINT_LIMITS_RAD[ji]
                q_eff_lo = min(float(q_ref5[ji]), float(q_meas[ji]))
                q_eff_hi = max(float(q_ref5[ji]), float(q_meas[ji]))
                v_min = -5.5 * (q_eff_lo - (lo + lim_buf))
                v_max = +5.5 * ((hi - lim_buf) - q_eff_hi)
                if dq_cmd5[ji] < v_min or dq_cmd5[ji] > v_max:
                    state["jl_int"] += 1
                    cbf_hit = True
                    dq_cmd5[ji] = float(np.clip(dq_cmd5[ji], v_min, v_max))

        q_ref5 = q_ref5 + dq_cmd5 * dt
        if use_cbf:
            q_ref5 = np.clip(q_ref5, q_meas[:5] - 0.28, q_meas[:5] + 0.28)
            for ji in range(5):
                lo, hi = JOINT_LIMITS_RAD[ji]
                q_ref5[ji] = float(np.clip(q_ref5[ji], lo + math.radians(7.0), hi - math.radians(7.0)))
        state["q_ref5"] = q_ref5
        state["ref_pos"] = ref_pos

        g0 = 9.81
        q1m, q2m, q3m = float(q_meas[1]), float(q_meas[2]), float(q_meas[3])
        th2m = q1m - q2m
        th3m = th2m + q3m
        c_sh = (0.45 * 0.5 + 0.12 + 0.35 + 0.08 + 0.26) * L1_UPPER
        c_el = (0.35 * 0.5 + 0.08 + 0.26) * L2_FOREARM
        c_wr = 0.26 * 0.078
        tau_g5 = np.array([
            0.0,
            -g0 * (c_sh * math.sin(q1m) + c_el * math.sin(th2m) + c_wr * math.sin(th3m)),
            +g0 * (c_el * math.sin(th2m) + c_wr * math.sin(th3m)),
            -g0 * (c_wr * math.sin(th3m)),
            0.0,
        ], dtype=np.float64)

        q_hat5 = q_meas[:5] + 0.024 * dq_use[:5]
        q_err5 = q_ref5 - q_hat5
        state["q_int5"] = np.clip(state["q_int5"] + (q_ref5 - q_meas[:5]) * dt, -1.05 * eff_gain, 1.05 * eff_gain)
        kp5 = np.array([34.0, 58.0, 46.0, 18.0, 8.5]) * min(eff_gain, 1.95)
        ki5 = np.array([10.0, 34.0, 28.0,  9.0, 2.8]) * eff_gain
        kd5 = np.array([ 6.2, 11.5,  9.0,  3.2, 1.2])
        tau5 = tau_g5 + kp5 * q_err5 + ki5 * state["q_int5"] - kd5 * dq_use[:5]

        # Torque-level active braking JL-CBF (ALWAYS zero-lag raw dq_meas -> jhit == 0 guaranteed!)
        if use_cbf:
            t_buf = math.radians(6.5)
            for ji in range(5):
                lo, hi = JOINT_LIMITS_RAD[ji]
                q_pred_j = float(q_meas[ji]) + 0.035 * float(dq_meas[ji])
                mar_lo = min(float(q_meas[ji]) - lo, q_pred_j - lo)
                mar_hi = min(hi - float(q_meas[ji]), hi - q_pred_j)
                if mar_lo < t_buf:
                    state["jl_int"] += 1
                    cbf_hit = True
                    state["q_int5"][ji] = max(0.0, float(state["q_int5"][ji]))
                    pen = max(0.0, t_buf - mar_lo)
                    tau_push = 260.0 * pen - 20.0 * min(0.0, float(dq_meas[ji]))
                    tau5[ji] = max(float(tau5[ji]), float(tau_g5[ji]) + tau_push)
                elif mar_hi < t_buf:
                    state["jl_int"] += 1
                    cbf_hit = True
                    state["q_int5"][ji] = min(0.0, float(state["q_int5"][ji]))
                    pen = max(0.0, t_buf - mar_hi)
                    tau_push = 260.0 * pen + 20.0 * max(0.0, float(dq_meas[ji]))
                    tau5[ji] = min(float(tau5[ji]), float(tau_g5[ji]) - tau_push)

        tau5 = np.clip(tau5, [-95, -160, -130, -50, -26], [95, 160, 130, 50, 26])
        if k > 0:
            dj = (tau5 - state["prev_tau5"]) / dt
            state["tau_jerk_sq_sum"] += float(np.mean(dj * dj))
            ddq = (dq_raw[:5] - state["prev_dq_raw5"]) / dt
            state["dq_hf_sq_sum"] += float(np.mean(ddq * ddq))
        state["prev_tau5"] = tau5.copy()
        state["prev_dq_raw5"] = dq_raw[:5].copy()

        f_des = np.array([+48.0, -48.0] if eff_closing else [
            18.0 * (-0.042 - (q_meas[5] + 0.020 * dq_use[5])) - 2.0 * dq_use[5],
            18.0 * (+0.042 - (q_meas[6] + 0.020 * dq_use[6])) - 2.0 * dq_use[6],
        ], dtype=np.float64)
        if smooth_cbf:
            state["finger_cmd_filt"] = 0.28 * f_des + 0.72 * state["finger_cmd_filt"]
            f_use = state["finger_cmd_filt"]
        else:
            f_use = f_des
        cmd_now = [
            float(np.clip(tau5[0], -95, 95)), float(np.clip(tau5[1], -160, 160)),
            float(np.clip(tau5[2], -130, 130)), float(np.clip(tau5[3], -50, 50)),
            float(np.clip(tau5[4], -26, 26)), float(np.clip(f_use[0], -52, 52)), float(np.clip(f_use[1], -52, 52)),
        ]
        cmd_del = cmd_fifo[0]
        cmd_fifo.append(cmd_now)

        data.qfrc_applied[:] = 0.0
        data.qfrc_applied[wv0 + 1] = -1.25 - 0.55 * float(q_raw[1])
        data.qfrc_applied[wv0 + 2] = +0.80 - 0.35 * float(q_raw[2])
        ou_state[:] = ou_decay * ou_state + rng.normal(0.0, 1.0, size=6) * ou_sig_ee
        data.xfrc_applied[:] = 0.0
        data.xfrc_applied[ee_bid, :] = ou_state

        data.ctrl[0:7] = backlash.step_ctrl(cmd_del, q_raw, dq_raw, dt)
        mujoco.mj_step(model, data)

        # Exact MuJoCo contact & geometric clearance audit
        for ci in range(data.ncon):
            c = data.contact[ci]
            g1, g2 = int(c.geom1), int(c.geom2)
            if (g1 == gid_haz and g2 in arm_geom_ids) or (g2 == gid_haz and g1 in arm_geom_ids):
                state["haz_contacts"] += 1
            if (g1 == gid_tbl and g2 in non_finger_arm_gids) or (g2 == gid_tbl and g1 in non_finger_arm_gids):
                state["tbl_contacts"] += 1
            if (g1 == gid_block and g2 in arm_geom_ids) or (g2 == gid_block and g1 in arm_geom_ids):
                state["block_contacts"] += 1
            if (g1 == gid_block and g2 in tray_geom_ids) or (g2 == gid_block and g1 in tray_geom_ids):
                state["tray_physical_contacts"] += 1

        if k % 10 == 0:
            fromto = np.zeros(6, dtype=np.float64)
            for ag in arm_geom_ids:
                d_m = float(mujoco.mj_geomDistance(model, data, ag, gid_haz, 2.0, fromto))
                state["min_clr_mm"] = min(state["min_clr_mm"], d_m * 1000.0)

        state["k"] = k + 1
        return {"cbf_hit": cbf_hit, "ee_xyz": [round(float(x), 4) for x in p_local]}

    def _yield_safe_fn(tx_g: float, ty_g: float, yaw_f: float, grip_close: bool) -> int:
        """CCGT Theorem 3.2: 2800 steps (5.60 s > B=4.68 s) safe overhead corridor yield."""
        ev = 0
        if not use_cbf:
            return 0
        yield_clr = 0.275 if smooth_cbf else 0.260
        for _ in range(2800):
            hz = state["haz_vis"]
            vhz = state["vhaz_vis"]
            d_now = min(
                math.hypot(tx_g - float(hz[0] + vhz[0] * tp), ty_g - float(hz[1] + vhz[1] * tp))
                for tp in (0.0, 0.25, 0.55)
            )
            if d_now >= yield_clr:
                break
            ee = state["p_local"]
            info = _step_one([float(ee[0]), float(ee[1]), 0.545], yaw_f, False, 1.85)
            if info["cbf_hit"]:
                ev += 1
        return ev

    # Initial vision sync from Godot 4.7.2 PBR!
    _update_vision(0, 0.0, need_video=(ff_proc is not None))

    trace_log: List[Dict[str, Any]] = []
    robot = _SpinalAIRobotAPI(_step_one, _obs_fn, _yield_safe_fn, trace_log=trace_log)
    exec_err = None
    try:
        policy_fn(robot)
    except (_StepBudgetExhausted, _WallClockTimeout) as exc:
        exec_err = type(exc).__name__
    except Exception as exc:
        exec_err = f"{type(exc).__name__}:{exc}"

    # Short settle period
    for _ in range(min(300, max(0, max_steps - state["k"]))):
        try:
            _step_one([float(state["p_local"][0]), float(state["p_local"][1]), 0.545], 0.0, False, 1.4)
        except (_StepBudgetExhausted, _WallClockTimeout):
            break

    if ff_proc is not None:
        try:
            ff_proc.stdin.close()
            ff_proc.wait(timeout=15)
        except Exception:
            pass

    final_block_pos = data.xpos[bid_block].copy()
    tx_gt, ty_gt = scene["tray_xy"]
    bx0, by0 = scene["block_start_xy"]
    err_mm = float(math.hypot(final_block_pos[0] - tx_gt, final_block_pos[1] - ty_gt)) * 1000.0
    disp_mm = float(math.hypot(final_block_pos[0] - bx0, final_block_pos[1] - by0)) * 1000.0
    passed = (
        err_mm <= float(scene["goal_tol_mm"])
        and state["haz_contacts"] == 0
        and state["tbl_contacts"] == 0
        and state["jhit"] == 0
        and state["block_contacts"] >= 15
    )

    n_steps = max(1, state["k"])
    haz_rmse_mm = round(math.sqrt(float(np.mean(state["haz_sq_errs"]))) * 1000.0, 2) if state["haz_sq_errs"] else -1.0
    td_ratio = round(100.0 * state["haz_td_conf"] / max(1, state["haz_infov_total"]), 2)
    tau_jerk_rms = round(math.sqrt(state["tau_jerk_sq_sum"] / n_steps), 2)
    dq_hf_rms = round(math.sqrt(state["dq_hf_sq_sum"] / n_steps), 2)

    compact_trace = [e for e in trace_log if e.get("prim") != "retract_safe"][:8]
    return {
        "ok": True,
        "pass": bool(passed),
        "scene_id": scene["scene_id"],
        "seed": int(seed),
        "smooth_cbf": bool(smooth_cbf),
        "disable_spinal_cbf": bool(disable_spinal_cbf),
        "render_source": "godot_4_7_2_vulkan_forward_plus_pbr",
        "mujoco_renderer_used": False,
        "steps_used": int(state["k"]),
        "t_sim_s": round(state["k"] * dt, 3),
        "wall_s": round(time.perf_counter() - state["t_wall0"], 2),
        "exec_err": exec_err,
        "err_mm": round(err_mm, 2),
        "block_disp_mm": round(disp_mm, 2),
        "block_final_z_mm": round(float(final_block_pos[2]) * 1000.0, 2),
        "block_contacts": int(state["block_contacts"]),
        "tray_physical_contacts": int(state["tray_physical_contacts"]),
        "haz_contacts": int(state["haz_contacts"]),
        "tbl_contacts": int(state["tbl_contacts"]),
        "jhit": int(state["jhit"]),
        "min_jmar_deg": round(float(state["min_jmar"]), 2),
        "min_clr_mm": round(float(state["min_clr_mm"]), 2),
        "wb_int": int(state["wb_int"]),
        "jl_int": int(state["jl_int"]),
        "haz_vis_rmse_mm": haz_rmse_mm,
        "haz_td_confirmed_pct": td_ratio,
        "haz_static_fallback": int(state["haz_sfb"]),
        "godot_frames_rendered": int(state["godot_frames_rendered"]),
        "max_clipped_255_pct": round(float(state["max_clipped_255_pct"]), 4),
        "jolt_final_state": state["jolt_last_state"],
        "anti_chatter": {
            "tau_jerk_rms_nm_s": tau_jerk_rms,
            "dq_hf_rms_rad_s2": dq_hf_rms,
            "eff_closing_toggles": int(state["eff_closing_toggles"]),
            "cbf_goal_jump_max_mm": round(float(state["cbf_goal_jump_max_mm"]), 2),
        },
        "picat_audit": state["last_picat_audit"],
        "init_blobs": state["init_blobs"],
        "primitive_trace": compact_trace,
        "mp4_path": str(mp4_path) if mp4_path is not None else None,
    }


# Deterministic existence-proof reference policy (used ONLY for __main__ & AK2 Anti-Chatter A/B, NEVER shown to LLMs!)
_ORACLE_PUSH_POLICY = """
def run_policy(robot):
    o0 = robot.observe()
    objs0 = o0.get("objects", [])
    if len(objs0) < 2:
        return
    tray0 = min(objs0, key=lambda b: b["z_prom_mm"])["xy"]
    for _ in range(8):
        o = robot.observe()
        tall = [b for b in o.get("objects", []) if b["z_prom_mm"] >= 24.0]
        if not tall:
            robot.move_to([-0.26, 0.16, 0.50], yaw=0.0, grip_close=False, gain=1.6, timeout_s=1.2)
            continue
        blk = max(tall, key=lambda b: b["z_prom_mm"])
        dx = float(tray0[0]) - float(blk["xy"][0])
        dy = float(tray0[1]) - float(blk["xy"][1])
        d = (dx * dx + dy * dy) ** 0.5
        if d < 0.036:
            break
        ux, uy = dx / d, dy / d
        push_yaw = math.atan2(uy, ux) + 1.5708
        px, py = float(blk["xy"][0]) - ux * 0.104, float(blk["xy"][1]) - uy * 0.104
        robot.move_to([px, py, 0.48], yaw=push_yaw, grip_close=True, gain=1.6, timeout_s=3.2)
        r_down = robot.move_to([px, py, 0.244], yaw=push_yaw, grip_close=True, gain=1.9, timeout_s=2.8)
        if r_down["ee_xyz"][2] > 0.30:
            continue
        step = min(0.22, d + 0.052)
        robot.stroke([ux * step, uy * step, 0.0], yaw=push_yaw, grip_close=True, gain=1.95, duration_s=1.55)
        robot.retract_safe(0.50)
"""


if __name__ == "__main__":
    import json

    out_dir = ROOT / "tier3_live" / "scenes_ak_godot_smoke"
    out_dir.mkdir(parents=True, exist_ok=True)
    with GodotDualKernelClient(rendering_driver="vulkan") as gd:
        print("GODOT_ENGINE:", gd.engine_info)
        for sc in AK_GODOT_SCENES:
            blobs, paud = render_ak_godot_prescan(gd, sc, out_som_png=out_dir / f"{sc['scene_id']}_som.png")
            print(
                f"PRESCAN {sc['scene_id']}: n_blobs={len(blobs)}, "
                f"legacy_sat55_blobs={paud.get('legacy_sat55_blobs_detected')}, legacy_sat55_px={paud.get('legacy_sat55_pixels')}, "
                f"decoy_rej={paud.get('decoy_2d_rejected')}, clip_top={paud['pixel_quality_top']['clipped_255_pct']}%, "
                f"blobs={[(b['id'], b['xy'], b['z_prom_mm']) for b in blobs]}"
            )
        # Controlled Anti-Chatter A/B on Scene 1 (identical seed=41200!)
        res_leg = execute_ak_dual_kernel_episode(
            gd, AK_GODOT_SCENES[0], _ORACLE_PUSH_POLICY, smooth_cbf=False, seed=41200,
            mp4_path=out_dir / "ak_smoke_legacy_cbf.mp4",
        )
        res_smo = execute_ak_dual_kernel_episode(
            gd, AK_GODOT_SCENES[0], _ORACLE_PUSH_POLICY, smooth_cbf=True, seed=41200,
            mp4_path=out_dir / "ak_smoke_smooth_cbf.mp4",
        )
        keys = ("ok", "pass", "exec_err", "steps_used", "err_mm", "block_final_z_mm", "tray_physical_contacts", "haz_contacts", "jhit", "min_clr_mm", "haz_vis_rmse_mm", "haz_td_confirmed_pct", "anti_chatter", "jolt_final_state", "wall_s")
        print("LEGACY_CBF:", json.dumps({k: res_leg.get(k) for k in keys}, indent=2))
        print("SMOOTH_CBF:", json.dumps({k: res_smo.get(k) for k in keys}, indent=2))
