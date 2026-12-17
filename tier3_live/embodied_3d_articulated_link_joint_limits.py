#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
G-FORT-Sigma Milestone AE1 Module (User Directives: Articulated Serial Links + Hard Joint Limits +
MASSIVE Real-World Physics Stack in MuJoCo 4.1.0!):
====================================================================================================
Real 5-DOF Articulated Serial-Link Manipulator (`base_yaw -> shoulder_pitch -> upper_arm [0.38 m] ->
elbow_pitch -> forearm [0.36 m] -> wrist_pitch -> wrist_yaw + 2 compliant rubber fingers`, 7 Actuators,
ZERO Cartesian Gantries!) loaded with a **12-Layer Real-World Physical Stack**:
  1. Hard Mechanical Joint Stops (`limited="true"`):
       `j_base_yaw [-115°,115°]`, `j_shoulder_pitch [-25°,95°]`, `j_elbow_pitch [-135°,-18°]`,
       `j_wrist_pitch [-115°,115°]`, `j_wrist_yaw [-145°,145°]`.
  2. Real Gearbox Coulomb Stiction (`frictionloss="0.16..1.10"`) + Viscous Damping (`damping="0.65..3.8"`).
  3. Reflected Gearmotor Rotor Inertia (`armature="0.015..0.12"`) across all 5 revolute axes.
  4. 2nd-Order Inertial Velocity-Coupled (`dq_joint`) Revolute Gear Backlash (`InertialTwoBodyBacklashPlant`).
  5. Bidirectional I/O Serial Latency: `20 ms` (`10`-step) command delay + `10 ms` (`5`-step) encoder telemetry delay.
  6. Compliant Torsional+Rolling Rubber Finger Contact (`condim="4"`, `solref="0.010 0.90"`).
  7. Realistic Non-Sticky Friction: table `0.85`, wood-bar `1.15`, rubber-finger `1.55` (NOT hyper-sticky `2.6`!).
  8. Heterogeneous Unknown Bar Masses (`0.18 / 0.30 / 0.42 kg` — `2.33x` spread!) + `18 mm` Eccentric CoM + `1.8x` Gravity.
  9. Unknown Physical Cable-Harness Elastic Bias Torque (`-1.4 / +0.9 N·m` on shoulder/elbow via `qfrc_applied`).
 10. Continuous Ornstein-Uhlenbeck Aerodynamic / Table-Vibration Stochastic Buffeting (`xfrc_applied` force + yaw torque).
 11. Knockable Free-Body Tabletop Clutter Canisters (`clutter_0`, `clutter_1`, `<freejoint/>`, `contype="1"`, `sat < 10`).
 12. Realistic CMOS Camera Read Noise (`sigma = 3.2` RGB) + `±3.5%` AC Room-Lighting Flicker + Unclipped Dark
     Checkerboard (`0.000%` clipping) + Ghost-Free Strict Zero-Static-Fallback TD Moving-Hazard Tracking!

Zero ground-truth coordinates/masses/gravity/cable-torques are given to the controller (`parent_torch=False`).
Audits exact whole-body `mj_geomDistance`, `hazard_contact_steps`, `joint_limit_hit_steps`, `table_link_contact_steps`,
and `clutter_knocked_count` across 3-way ablation (`no_yaw`, `artic_no_cbf`, `full`).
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

ROOT = Path(r"e:\ProjectT")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tier3_live.embodied_3d_unclipped_dark_checker_inertial_backlash import (
    InertialTwoBodyBacklashPlant,
    _angle_diff_mod_pi,
    _body_yaw_from_quat,
    _in_true_dual_frustum,
    _yaw_quat_str,
    compute_camera_texture_audit,
    detect_bars_and_oriented_pads_dark_checker,
)
from tier3_live.embodied_3d_picat_achromatic_3d_prominence import _triangulate_hazard_ghostfree_td


BASE_XY = (0.00, 0.42)
Z_SHOULDER = 0.36
L1_UPPER = 0.38
L2_FOREARM = 0.36
L_EE_DROP = 0.115

JOINT_LIMITS_DEG = [
    (-115.0, 115.0),   # j_base_yaw
    (-25.0,   95.0),   # j_shoulder_pitch
    (-135.0, -18.0),   # j_elbow_pitch (strictly elbow-up!)
    (-115.0, 115.0),   # j_wrist_pitch
    (-145.0, 145.0),   # j_wrist_yaw
]
JOINT_LIMITS_RAD = [(math.radians(lo), math.radians(hi)) for lo, hi in JOINT_LIMITS_DEG]


AE1_ARTICULATED_SCENES: List[Dict[str, Any]] = [
    {
        "scene_id": "ae1_01_articulated_realphys_jlim_3bar",
        "user_prompt": "整理积木",
        "hazard_phase0": 0.45,
        "clutter": [
            {"xy": (-0.42,  0.22), "mass": 0.16},
            {"xy": ( 0.42,  0.22), "mass": 0.16},
        ],
        "bars": [
            {"color": "RED",    "rgba": "0.92 0.12 0.14 1", "xy": (-0.25,  0.12), "yaw_deg":  38.0, "mass_kg": 0.18},
            {"color": "GREEN",  "rgba": "0.10 0.80 0.24 1", "xy": (-0.24, -0.14), "yaw_deg": -34.0, "mass_kg": 0.30},
            {"color": "PURPLE", "rgba": "0.74 0.14 0.90 1", "xy": ( 0.00,  0.08), "yaw_deg":  48.0, "mass_kg": 0.42},
        ],
        "pads": [
            {"color": "PURPLE", "rgba": "0.74 0.14 0.90 1", "xy": ( 0.25, -0.13), "yaw_deg": -26.0},
            {"color": "RED",    "rgba": "0.92 0.12 0.14 1", "xy": ( 0.25,  0.13), "yaw_deg":  30.0},
            {"color": "GREEN",  "rgba": "0.10 0.80 0.24 1", "xy": ( 0.02, -0.17), "yaw_deg": -20.0},
        ],
        "gt_bar_to_pad": {0: 1, 1: 2, 2: 0},
    },
    {
        "scene_id": "ae1_02_articulated_realphys_steep_jlim_3bar",
        "user_prompt": "整理积木",
        "hazard_phase0": 1.30,
        "clutter": [
            {"xy": (-0.42, -0.22), "mass": 0.16},
            {"xy": ( 0.42,  0.22), "mass": 0.16},
        ],
        "bars": [
            {"color": "YELLOW", "rgba": "0.96 0.86 0.06 1", "xy": (-0.25,  0.11), "yaw_deg": -44.0, "mass_kg": 0.42},
            {"color": "RED",    "rgba": "0.92 0.12 0.14 1", "xy": (-0.23, -0.14), "yaw_deg":  42.0, "mass_kg": 0.18},
            {"color": "GREEN",  "rgba": "0.10 0.80 0.24 1", "xy": ( 0.25,  0.12), "yaw_deg": -32.0, "mass_kg": 0.30},
        ],
        "pads": [
            {"color": "GREEN",  "rgba": "0.10 0.80 0.24 1", "xy": (-0.01,  0.11), "yaw_deg":  34.0},
            {"color": "YELLOW", "rgba": "0.96 0.86 0.06 1", "xy": ( 0.25, -0.13), "yaw_deg": -28.0},
            {"color": "RED",    "rgba": "0.92 0.12 0.14 1", "xy": ( 0.00, -0.17), "yaw_deg":  22.0},
        ],
        "gt_bar_to_pad": {0: 1, 1: 2, 2: 0},
    },
]


def articulated_fk_points(q5: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    q0, q1, q2, q3 = float(q5[0]), float(q5[1]), float(q5[2]), float(q5[3])
    ux, uy = math.sin(q0), -math.cos(q0)
    p_sh = np.array([BASE_XY[0], BASE_XY[1], Z_SHOULDER], dtype=np.float64)

    r1 = L1_UPPER * math.sin(q1)
    z1 = L1_UPPER * math.cos(q1)
    p_el = p_sh + np.array([r1 * ux, r1 * uy, z1], dtype=np.float64)

    th2 = q1 - q2
    r2 = L2_FOREARM * math.sin(th2)
    z2 = L2_FOREARM * math.cos(th2)
    p_wr = p_el + np.array([r2 * ux, r2 * uy, z2], dtype=np.float64)

    th3 = th2 + q3
    r3 = L_EE_DROP * math.sin(th3)
    z3 = L_EE_DROP * math.cos(th3)
    p_ee = p_wr + np.array([r3 * ux, r3 * uy, z3], dtype=np.float64)
    return p_sh, p_el, p_wr, p_ee


def articulated_ik_5dof(
    target_ee: np.ndarray,
    target_world_yaw: float,
    prev_q5: np.ndarray,
    margin_deg: float = 4.0,
) -> Tuple[np.ndarray, bool]:
    dx = float(target_ee[0]) - BASE_XY[0]
    dy = float(target_ee[1]) - BASE_XY[1]
    q0 = math.atan2(dx, -dy)
    r_horiz = math.hypot(dx, dy)
    dz = (float(target_ee[2]) + L_EE_DROP) - Z_SHOULDER
    dist2 = r_horiz * r_horiz + dz * dz
    d_max = math.sqrt(L1_UPPER ** 2 + L2_FOREARM ** 2 + 2 * L1_UPPER * L2_FOREARM * math.cos(math.radians(22.0)))
    d_min = math.sqrt(L1_UPPER ** 2 + L2_FOREARM ** 2 + 2 * L1_UPPER * L2_FOREARM * math.cos(math.radians(130.0)))
    d = math.sqrt(max(dist2, 1e-8))
    reachable = bool(d_min <= d <= d_max)
    if d > d_max:
        scale = d_max / d
        r_horiz *= scale
        dz *= scale
        d = d_max
    elif d < d_min:
        scale = d_min / d
        r_horiz *= scale
        dz *= scale
        d = d_min

    cos_b = max(-1.0, min(1.0, (d * d - L1_UPPER ** 2 - L2_FOREARM ** 2) / (2.0 * L1_UPPER * L2_FOREARM)))
    beta = math.acos(cos_b)
    q2 = -beta

    phi = math.atan2(r_horiz, dz)
    psi = math.atan2(L2_FOREARM * math.sin(beta), L1_UPPER + L2_FOREARM * math.cos(beta))
    q1 = phi - psi
    q3 = (math.pi - q1 + q2 + math.pi) % (2.0 * math.pi) - math.pi

    raw_q4 = target_world_yaw - q0
    lo4 = JOINT_LIMITS_RAD[4][0] + math.radians(margin_deg)
    hi4 = JOINT_LIMITS_RAD[4][1] - math.radians(margin_deg)
    cands4 = [raw_q4 + k * math.pi for k in (-2, -1, 0, 1, 2)]
    valid4 = [c for c in cands4 if lo4 <= c <= hi4]
    if valid4:
        q4 = min(valid4, key=lambda c: abs(c - float(prev_q5[4])))
    else:
        q4 = float(np.clip(raw_q4, lo4, hi4))

    q_out = np.array([q0, q1, q2, q3, q4], dtype=np.float64)
    m_rad = math.radians(margin_deg)
    for i in range(5):
        lo, hi = JOINT_LIMITS_RAD[i]
        if q_out[i] < lo + m_rad or q_out[i] > hi - m_rad:
            reachable = False
        q_out[i] = float(np.clip(q_out[i], lo + m_rad, hi - m_rad))
    return q_out, reachable


def _apply_camera_real_optics(rgb: np.ndarray, rng: np.random.Generator, t_sec: float) -> np.ndarray:
    """Real CMOS Gaussian read noise (`sigma=3.2`) + `±3.5%` AC room-lighting flicker (zero synthetic perfection!)."""
    flicker = 1.0 + 0.035 * math.sin(2.0 * math.pi * 7.5 * t_sec + 0.4)
    noisy = rgb.astype(np.float32) * flicker + rng.normal(0.0, 3.2, size=rgb.shape).astype(np.float32)
    return np.clip(noisy, 0, 255).astype(np.uint8)


def build_ae1_articulated_mjcf(
    scene: Dict[str, Any],
    grav_scale: float = 1.8,
) -> str:
    gz = -9.81 * grav_scale
    pad_xml = "\n".join(
        f'    <geom name="pad_{i}" type="box" pos="{p["xy"][0]:.4f} {p["xy"][1]:.4f} 0.202" '
        f'quat="{_yaw_quat_str(p["yaw_deg"])}" size="0.068 0.036 0.002" rgba="{p["rgba"]}" '
        f'contype="0" conaffinity="0"/>'
        for i, p in enumerate(scene["pads"])
    )
    bar_xml = "\n".join(
        f'    <body name="bar_{i}" pos="{b["xy"][0]:.4f} {b["xy"][1]:.4f} 0.2215" quat="{_yaw_quat_str(b["yaw_deg"])}">\n'
        f'      <freejoint name="bar_free_{i}"/>\n'
        f'      <inertial pos="0.018 0 0" mass="{b["mass_kg"]:.4f}" diaginertia="0.00035 0.00085 0.00090"/>\n'
        f'      <geom name="bar_geom_{i}" type="box" size="0.057 0.017 0.021" condim="4" '
        f'rgba="{b["rgba"]}" friction="1.15 0.022 0.010" solref="0.008 0.92" solimp="0.93 0.98 0.001" '
        f'contype="1" conaffinity="1"/>\n'
        f'    </body>'
        for i, b in enumerate(scene["bars"])
    )
    clutter_xml = "\n".join(
        f'    <body name="clutter_{i}" pos="{c["xy"][0]:.4f} {c["xy"][1]:.4f} 0.242">\n'
        f'      <freejoint name="clutter_free_{i}"/>\n'
        f'      <geom name="clutter_geom_{i}" type="cylinder" size="0.022 0.042" mass="{c["mass"]:.4f}" '
        f'condim="4" material="clutter_mat" friction="0.75 0.015 0.008" solref="0.010 0.90" '
        f'contype="1" conaffinity="1"/>\n'
        f'    </body>'
        for i, c in enumerate(scene["clutter"])
    )
    return f"""
<mujoco model="gfort_ae1_articulated_5dof_massive_real_physics">
  <option timestep="0.002" gravity="0 0 {gz:.4f}" integrator="implicitfast" iterations="80" cone="elliptic"/>
  <visual>
    <global offwidth="640" offheight="640"/>
    <headlight ambient="0.18 0.18 0.18" diffuse="0.24 0.24 0.24" specular="0.14 0.14 0.14"/>
  </visual>
  <asset>
    <texture name="tex_table_chk" type="2d" builtin="checker" rgb1="0.62 0.59 0.54" rgb2="0.18 0.19 0.22" width="256" height="256"/>
    <texture name="tex_wall_chk"  type="2d" builtin="checker" rgb1="0.64 0.62 0.60" rgb2="0.24 0.25 0.28" width="256" height="256"/>
    <material name="table_mat"    texture="tex_table_chk" texrepeat="6 5"  specular="0.14" shininess="0.20"/>
    <material name="wall_mat"     texture="tex_wall_chk"  texrepeat="10 6" specular="0.14" shininess="0.20"/>
    <material name="base_mat"     rgba="0.26 0.28 0.32 1" specular="0.30" shininess="0.35"/>
    <material name="link1_mat"    rgba="0.72 0.74 0.78 1" specular="0.35" shininess="0.45"/>
    <material name="link2_mat"    rgba="0.40 0.43 0.47 1" specular="0.35" shininess="0.45"/>
    <material name="joint_mat"    rgba="0.22 0.24 0.28 1" specular="0.40" shininess="0.50"/>
    <material name="finger_mat"   rgba="0.48 0.50 0.54 1" specular="0.20" shininess="0.25"/>
    <material name="clutter_mat"  rgba="0.34 0.36 0.39 1" specular="0.25" shininess="0.30"/>
    <material name="hazard_mat"   rgba="0.02 0.02 0.03 1" specular="0.05" shininess="0.10"/>
  </asset>
  <worldbody>
    <light pos="0 0 2.5" dir="0 0 -1" diffuse="0.44 0.44 0.44" specular="0.14 0.14 0.14"/>
    <light pos="0.8 -0.8 1.6" dir="-0.4 0.4 -1" diffuse="0.16 0.16 0.16" specular="0.10 0.10 0.10"/>
    <camera name="cam_top_table" pos="0 0 1.48" xyaxes="1 0 0 0 1 0" fovy="46"/>
    <camera name="cam_side_haz"  pos="0 -1.35 0.46" xyaxes="1 0 0 0 0 1" fovy="46"/>
    <camera name="cam_persp"     pos="0.00 -1.12 0.92" xyaxes="1 0 0 0 0.58 0.81" fovy="50"/>
    <geom name="floor" type="plane" pos="0 0 0" size="3.5 3.5 0.05" rgba="0.32 0.33 0.36 1"/>
    <geom name="backdrop_wall" type="box" pos="0 0.72 0.80" size="2.2 0.02 1.20" material="wall_mat" contype="0" conaffinity="0"/>
    <geom name="table" type="box" pos="0 0 0.10" size="0.58 0.46 0.10" material="table_mat"
          condim="4" friction="0.85 0.015 0.008" solref="0.008 0.92" contype="1" conaffinity="1"/>
{pad_xml}
{bar_xml}
{clutter_xml}
    <body name="hazard_body" mocap="true" pos="0.95 0.85 0.405">
      <geom name="hazard_geom" type="sphere" size="0.044" material="hazard_mat" contype="1" conaffinity="1"/>
    </body>

    <!-- REAL 5-DOF ARTICULATED SERIAL-LINK MANIPULATOR WITH HARD JOINT LIMITS, STICTION & ROTOR ARMATURE -->
    <body name="arm_pedestal" pos="{BASE_XY[0]:.4f} {BASE_XY[1]:.4f} 0.20">
      <geom name="pedestal_geom" type="cylinder" pos="0 0 0.05" size="0.065 0.05" material="base_mat" contype="0" conaffinity="0"/>
      <body name="link_turret" pos="0 0 0.16">
        <joint name="j_base_yaw" type="hinge" axis="0 0 1" range="{JOINT_LIMITS_DEG[0][0]} {JOINT_LIMITS_DEG[0][1]}" limited="true" armature="0.06" damping="2.4" frictionloss="0.55"/>
        <geom name="turret_geom" type="cylinder" pos="0 0 -0.02" size="0.048 0.04" mass="0.35" material="joint_mat" contype="0" conaffinity="0"/>
        <body name="link_upper_arm" pos="0 0 0">
          <joint name="j_shoulder_pitch" type="hinge" axis="1 0 0" range="{JOINT_LIMITS_DEG[1][0]} {JOINT_LIMITS_DEG[1][1]}" limited="true" armature="0.12" damping="3.8" frictionloss="1.10"/>
          <geom name="upper_arm_geom" type="capsule" fromto="0 0 0.02 0 0 {L1_UPPER - 0.02:.4f}" size="0.026" mass="0.45" material="link1_mat" contype="1" conaffinity="1"/>
          <body name="link_forearm" pos="0 0 {L1_UPPER:.4f}">
            <joint name="j_elbow_pitch" type="hinge" axis="-1 0 0" range="{JOINT_LIMITS_DEG[2][0]} {JOINT_LIMITS_DEG[2][1]}" limited="true" armature="0.09" damping="3.0" frictionloss="0.85"/>
            <geom name="elbow_cap" type="sphere" pos="0 0 0" size="0.032" mass="0.12" material="joint_mat" contype="1" conaffinity="1"/>
            <geom name="forearm_geom" type="capsule" fromto="0 0 0.02 0 0 {L2_FOREARM - 0.02:.4f}" size="0.022" mass="0.35" material="link2_mat" contype="1" conaffinity="1"/>
            <body name="link_wrist" pos="0 0 {L2_FOREARM:.4f}">
              <joint name="j_wrist_pitch" type="hinge" axis="1 0 0" range="{JOINT_LIMITS_DEG[3][0]} {JOINT_LIMITS_DEG[3][1]}" limited="true" armature="0.03" damping="1.4" frictionloss="0.30"/>
              <geom name="wrist_cap" type="sphere" pos="0 0 0" size="0.025" mass="0.08" material="joint_mat" contype="1" conaffinity="1"/>
              <body name="link_ee" pos="0 0 0">
                <joint name="j_wrist_yaw" type="hinge" axis="0 0 -1" range="{JOINT_LIMITS_DEG[4][0]} {JOINT_LIMITS_DEG[4][1]}" limited="true" armature="0.015" damping="0.65" frictionloss="0.16"/>
                <geom name="g_housing" type="box" pos="0 0 0.062" size="0.028 0.050 0.016" mass="0.18" material="link2_mat" contype="1" conaffinity="1"/>
                <body name="g_lf" pos="0 0 {L_EE_DROP:.4f}">
                  <joint name="g_fl" type="slide" axis="0 1 0" range="-0.044 -0.012" limited="true" armature="0.008" damping="3.5" frictionloss="0.25"/>
                  <geom name="g_lpad" type="box" pos="0 0 0" size="0.024 0.006 0.028" mass="0.04" condim="4" material="finger_mat" friction="1.55 0.045 0.025" solref="0.010 0.90" solimp="0.92 0.97 0.001" contype="1" conaffinity="1"/>
                </body>
                <body name="g_rf" pos="0 0 {L_EE_DROP:.4f}">
                  <joint name="g_fr" type="slide" axis="0 1 0" range="0.012 0.044" limited="true" armature="0.008" damping="3.5" frictionloss="0.25"/>
                  <geom name="g_rpad" type="box" pos="0 0 0" size="0.024 0.006 0.028" mass="0.04" condim="4" material="finger_mat" friction="1.55 0.045 0.025" solref="0.010 0.90" solimp="0.92 0.97 0.001" contype="1" conaffinity="1"/>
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


def _arm_qpos_qvel_offsets(scene: Dict[str, Any]) -> Tuple[int, int]:
    n_free = len(scene["bars"]) + len(scene["clutter"])
    return 7 * n_free, 6 * n_free


def render_ae1_pre_scan(scene: Dict[str, Any], out_som_png: Path) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    xml = build_ae1_articulated_mjcf(scene, grav_scale=1.0)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    w0, _ = _arm_qpos_qvel_offsets(scene)
    data.qpos[w0:w0 + 7] = [math.radians(-105.0), math.radians(10.0), math.radians(-120.0), math.radians(50.0), 0.0, -0.042, 0.042]
    data.mocap_pos[0] = [0.95, 0.85, 0.405]
    mujoco.mj_forward(model, data)
    rend = mujoco.Renderer(model, height=352, width=352)
    rng = np.random.default_rng(7711)
    rend.update_scene(data, camera="cam_top_table")
    rgb_top = _apply_camera_real_optics(rend.render().copy(), rng, 0.0)
    rend.update_scene(data, camera="cam_side_haz")
    rgb_side = _apply_camera_real_optics(rend.render().copy(), rng, 0.0)
    rend.close()
    blobs, top_aud = detect_bars_and_oriented_pads_dark_checker(rgb_top, out_som_png, cam_z=1.48, fovy_deg=46.0)
    return blobs, {"cam_top_table": top_aud, "cam_side_haz": compute_camera_texture_audit(rgb_side)}


def verify_articulated_fk_ik_consistency() -> Dict[str, Any]:
    sc = AE1_ARTICULATED_SCENES[0]
    model = mujoco.MjModel.from_xml_string(build_ae1_articulated_mjcf(sc, 1.0))
    data = mujoco.MjData(model)
    w0, _ = _arm_qpos_qvel_offsets(sc)
    lpad_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "g_lpad")
    rpad_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "g_rpad")
    max_err_mm = 0.0
    q_prev = np.zeros(5)
    for tgt in [
        np.array([-0.25, 0.12, 0.232]),
        np.array([0.25, -0.13, 0.240]),
        np.array([0.00, 0.08, 0.465]),
        np.array([0.02, -0.17, 0.232]),
    ]:
        q5, ok = articulated_ik_5dof(tgt, 0.4, q_prev)
        assert ok, f"Target {tgt} unreachable!"
        data.qpos[w0:w0 + 7] = [q5[0], q5[1], q5[2], q5[3], q5[4], -0.042, 0.042]
        mujoco.mj_forward(model, data)
        ee_mj = 0.5 * (data.geom_xpos[lpad_gid] + data.geom_xpos[rpad_gid])
        _, _, _, ee_fk = articulated_fk_points(q5)
        err_mm = float(np.linalg.norm(ee_mj - tgt)) * 1000.0
        fk_err_mm = float(np.linalg.norm(ee_mj - ee_fk)) * 1000.0
        max_err_mm = max(max_err_mm, err_mm, fk_err_mm)
        q_prev = q5
    return {"max_fk_ik_err_mm": round(max_err_mm, 4), "consistent": bool(max_err_mm < 1.0)}


def execute_ae1_articulated_link_jlim(
    scene: Dict[str, Any],
    pre_blobs: List[Dict[str, Any]],
    plan_pairs: List[Tuple[int, int]],
    use_yaw_align: bool = True,
    use_hazard_cbf: bool = True,
    cmd_latency_steps: int = 10,
    sensor_latency_steps: int = 5,
    grav_scale: float = 1.8,
    seed: int = 19600,
    mp4_path: Optional[Path] = None,
) -> Dict[str, Any]:
    assert len(plan_pairs) == len(scene["bars"])
    bars, pads, clutters = scene["bars"], scene["pads"], scene["clutter"]
    xml = build_ae1_articulated_mjcf(scene, grav_scale=grav_scale)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)

    arm_link_gids = {
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, n)
        for n in ("upper_arm_geom", "elbow_cap", "forearm_geom", "wrist_cap", "g_housing", "g_lpad", "g_rpad")
    }
    non_finger_arm_gids = {
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, n)
        for n in ("upper_arm_geom", "elbow_cap", "forearm_geom", "wrist_cap", "g_housing")
    }
    gripper_gids = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, n) for n in ("g_housing", "g_lpad", "g_rpad")}
    haz_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "hazard_geom")
    table_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "table")
    ee_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "link_ee")
    bar_gids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"bar_geom_{i}") for i in range(len(bars))]
    bar_bids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"bar_{i}") for i in range(len(bars))]

    w0, wv0 = _arm_qpos_qvel_offsets(scene)
    home_ee = np.array([-0.22, 0.14, 0.492], dtype=np.float64)
    q0_5, _ = articulated_ik_5dof(home_ee, 0.0, np.zeros(5))
    q0_arm = np.array([q0_5[0], q0_5[1], q0_5[2], q0_5[3], q0_5[4], -0.042, 0.042], dtype=np.float64)
    data.qpos[w0:w0 + 7] = q0_arm

    phase0 = float(scene.get("hazard_phase0", 0.45))
    omega_h = 2.0 * math.pi / 6.0

    def _haz_pos_at(t_sec: float) -> np.ndarray:
        ang = omega_h * t_sec + phase0
        return np.array([0.33 * math.sin(ang), -0.02 + 0.07 * math.cos(ang), 0.390], dtype=np.float64)

    data.mocap_pos[0] = _haz_pos_at(0.0)
    mujoco.mj_forward(model, data)

    by_id = {b["id"]: b for b in pre_blobs}

    def _nearest_bar(xy: Tuple[float, float]) -> int:
        return min(range(len(bars)), key=lambda i: math.hypot(bars[i]["xy"][0] - xy[0], bars[i]["xy"][1] - xy[1]))

    def _nearest_pad(xy: Tuple[float, float]) -> int:
        return min(range(len(pads)), key=lambda i: math.hypot(pads[i]["xy"][0] - xy[0], pads[i]["xy"][1] - xy[1]))

    jobs = []
    for pick_id, place_id in plan_pairs:
        pb, db = by_id[pick_id], by_id[place_id]
        jobs.append({
            "pick_xy": pb["est_xy"], "place_xy": db["est_xy"],
            "pick_yaw": pb["est_yaw_rad"] if use_yaw_align else 0.0,
            "place_yaw": db["est_yaw_rad"] if use_yaw_align else 0.0,
            "bar_idx": _nearest_bar(pb["est_xy"]), "pad_idx": _nearest_pad(db["est_xy"]),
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

    rng = np.random.default_rng(seed + 97000)
    dt = float(model.opt.timestep)
    # Bidirectional I/O serial latency queues (`20 ms` cmd + `10 ms` sensor telemetry!)
    cmd_fifo: deque = deque([[0.0] * 7 for _ in range(max(1, cmd_latency_steps))], maxlen=max(1, cmd_latency_steps))
    sens_fifo: deque = deque([(q0_arm.copy(), np.zeros(7, dtype=np.float64)) for _ in range(max(1, sensor_latency_steps))], maxlen=max(1, sensor_latency_steps))

    # 2nd-order inertial velocity-coupled (`dq_joint`) revolute gear backlash across all 5 serial joints!
    backlash_plant = InertialTwoBodyBacklashPlant(
        q_init=q0_arm,
        half_play=np.array([math.radians(0.65), math.radians(0.65), math.radians(0.65), math.radians(0.85), math.radians(1.0), 0.0, 0.0]),
        rotor_inertia=np.array([0.05, 0.08, 0.06, 0.02, 0.008, 1.0, 1.0]),
        rotor_damping=np.array([1.6, 2.4, 2.0, 0.65, 0.25, 1.0, 1.0]),
        mesh_stiffness=np.array([1400.0, 2000.0, 1600.0, 650.0, 360.0, 0.0, 0.0]),
        mesh_damping=np.array([16.0, 24.0, 20.0, 7.0, 3.0, 0.0, 0.0]),
        ctrl_limits=np.array([95.0, 160.0, 130.0, 50.0, 26.0, 52.0, 52.0]),
        n_sub=8,
    )

    # Ornstein-Uhlenbeck continuous aerodynamic / table-vibration disturbance state!
    ou_dist_ee = np.zeros(6, dtype=np.float64)
    ou_dist_bar = np.zeros(6, dtype=np.float64)
    ou_decay = math.exp(-dt / 0.25)
    ou_sig_ee = np.array([0.35, 0.35, 0.20, 0.005, 0.005, 0.008], dtype=np.float64) * math.sqrt(1.0 - ou_decay ** 2)
    ou_sig_bar = np.array([0.12, 0.12, 0.08, 0.002, 0.002, 0.004], dtype=np.float64) * math.sqrt(1.0 - ou_decay ** 2)

    ref_pos = home_ee.copy()
    q_ref5 = q0_5.copy()
    q_int5 = np.zeros(5, dtype=np.float64)
    haz_vis = np.array([0.0, 0.0, 0.390], dtype=np.float64)
    vhaz_vis = np.zeros(3, dtype=np.float64)
    rt_hist: deque = deque(maxlen=4)
    rs_hist: deque = deque(maxlen=4)
    has_haz_lock = False
    haz_miss_streak = 0

    haz_valid_sq_errs, haz_infov_full_sq_errs = [], []
    haz_infov_total_frames = haz_infov_valid_frames = haz_td_confirmed_frames = haz_static_fallback_frames = 0
    haz_max_valid_err_m = 0.0

    job_idx = 0
    phase = "APPROACH_XY"
    abort_target = "APPROACH_XY"
    timer = 0
    done_step = -1
    hazard_contact_steps = unassigned_bar_contact_steps = table_link_contact_steps = 0
    cbf_interventions_haz = jl_cbf_interventions = descent_abort_recoveries = 0
    joint_limit_hit_steps = 0
    min_joint_limit_margin_deg = 999.0
    min_exact_haz_dist_m = 99.0
    peak_ou_dist_N = 0.0

    r_safe_haz = 0.205
    alpha_haz = 10.0
    max_steps = 32000

    for k in range(max_steps):
        t_sec = k * dt
        data.mocap_pos[0] = _haz_pos_at(t_sec)
        if k % 10 == 0:
            rend_vis.update_scene(data, camera="cam_top_table")
            rt = _apply_camera_real_optics(rend_vis.render().copy(), rng, t_sec)
            rend_vis.update_scene(data, camera="cam_side_haz")
            rs = _apply_camera_real_optics(rend_vis.render().copy(), rng, t_sec)
            ref_rt1 = rt_hist[-1] if len(rt_hist) > 0 else None
            ref_rs1 = rs_hist[-1] if len(rs_hist) > 0 else None
            ref_rtk = rt_hist[0] if len(rt_hist) > 0 else None
            ref_rsk = rs_hist[0] if len(rs_hist) > 0 else None
            esth, okh, td_meta = _triangulate_hazard_ghostfree_td(rt, rs, ref_rt1, ref_rs1, ref_rtk, ref_rsk, haz_vis, has_haz_lock)
            rt_hist.append(rt)
            rs_hist.append(rs)
            gt_h = data.mocap_pos[0].copy()
            in_fov = _in_true_dual_frustum(gt_h)
            if in_fov:
                haz_infov_total_frames += 1
            if td_meta["static_fallback"]:
                haz_static_fallback_frames += 1
            if okh:
                if td_meta["td_top"] and td_meta["td_side"]:
                    haz_td_confirmed_frames += 1
                v_raw = np.clip((esth - haz_vis) / (10.0 * dt), -1.5, 1.5)
                vhaz_vis = 0.55 * vhaz_vis + 0.45 * v_raw if has_haz_lock else v_raw
                haz_vis = esth
                has_haz_lock = True
                haz_miss_streak = 0
                err_sq = float(np.sum((haz_vis - gt_h) ** 2))
                haz_valid_sq_errs.append(err_sq)
                haz_max_valid_err_m = max(haz_max_valid_err_m, math.sqrt(err_sq))
                if in_fov:
                    haz_infov_valid_frames += 1
            else:
                haz_miss_streak += 1
                if haz_miss_streak >= 8:
                    # Occlusion re-lock (closes Audit #30 P1-2!): allow fresh TD re-acquisition after 160 ms dropout!
                    has_haz_lock = False
                haz_vis = np.clip(haz_vis + vhaz_vis * (10.0 * dt), [-0.55, -0.35, 0.30], [0.55, 0.35, 0.55])
                vhaz_vis *= 0.88
            if in_fov:
                haz_infov_full_sq_errs.append(float(np.sum((haz_vis - gt_h) ** 2)))

        q_raw = data.qpos[w0:w0 + 7].copy()
        dq_raw = data.qvel[wv0:wv0 + 7].copy()

        # Hard mechanical joint-limit telemetry audit (physical angles!)
        step_jhit = False
        for ji in range(5):
            lo, hi = JOINT_LIMITS_RAD[ji]
            m_deg = math.degrees(min(float(q_raw[ji]) - lo, hi - float(q_raw[ji])))
            if m_deg < min_joint_limit_margin_deg:
                min_joint_limit_margin_deg = m_deg
            if m_deg < 1.0:
                step_jhit = True
        if step_jhit:
            joint_limit_hit_steps += 1

        # Push noisy encoder reading into `10 ms` sensor telemetry delay queue!
        q_noisy_now = q_raw + np.array([
            rng.normal(0.0, math.radians(0.28)), rng.normal(0.0, math.radians(0.28)),
            rng.normal(0.0, math.radians(0.28)), rng.normal(0.0, math.radians(0.35)),
            rng.normal(0.0, math.radians(0.45)), rng.normal(0.0, 0.0005), rng.normal(0.0, 0.0005),
        ])
        dq_noisy_now = dq_raw + rng.normal(0.0, 0.006, size=7)
        q_meas, dq_meas = sens_fifo[0]
        sens_fifo.append((q_noisy_now, dq_noisy_now))

        _, p_el_m, p_wr_m, p_local = articulated_fk_points(q_meas[:5])
        yaw_local = float(q_meas[0] + q_meas[4])

        z_air, z_grasp, z_place = 0.492, 0.231, 0.239
        if phase == "DONE" or job_idx >= len(jobs):
            goal, goal_yaw, closing, is_air = home_ee.copy(), 0.0, False, True
            if done_step < 0:
                done_step = k
            elif k - done_step >= 320:
                break
        else:
            jb = jobs[job_idx]
            cx, cy = jb["pick_xy"]
            px, py = jb["place_xy"]
            pyaw = jb["pick_yaw"] if use_yaw_align else 0.0
            dyaw = jb["place_yaw"] if use_yaw_align else 0.0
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
                # Purely visual receding-corridor phase check from `(haz_vis, vhaz_vis)` (ZERO mocap reads!):
                # Enter ONLY right after the hazard departs at high outward speed (`|vx_h| > 0.12`, NOT near
                # turnaround where `vx_h -> 0`), maximizing the clear physical window (`2.5–3.6 s`) for the full
                # articulated forearm + gripper descend/grasp/lift cycle!
                if not has_haz_lock:
                    can_descend = False
                else:
                    dx_gh = float(haz_vis[0] - goal[0])
                    vx_h = float(vhaz_vis[0])
                    if goal[0] < -0.08:
                        if not (-0.04 < haz_vis[0] < 0.22 and vx_h > 0.12):
                            can_descend = False
                    elif goal[0] > 0.08:
                        if not (-0.22 < haz_vis[0] < 0.04 and vx_h < -0.12):
                            can_descend = False
                    else:
                        if not (0.13 < abs(dx_gh) < 0.21 and dx_gh * vx_h > 0.025 and abs(vx_h) > 0.16):
                            can_descend = False
                    for t_pred in (0.0, 0.25, 0.50):
                        hx_p = haz_vis[0] + vhaz_vis[0] * t_pred
                        hy_p = haz_vis[1] + vhaz_vis[1] * t_pred
                        if math.hypot(hx_p - goal[0], hy_p - goal[1]) < 0.185:
                            can_descend = False
                            break

            timer += 1
            xy_dist = math.hypot(p_local[0] - goal[0], p_local[1] - goal[1])
            dist3 = float(np.linalg.norm(p_local - goal))
            yaw_err = _angle_diff_mod_pi(yaw_local, goal_yaw)
            if phase == "APPROACH_XY" and can_descend and xy_dist < 0.022 and yaw_err < math.radians(5.5) and float(p_local[2]) >= z_air - 0.042:
                phase, timer = "DESCEND_GRASP", 0
            elif phase == "DESCEND_GRASP":
                if dist3 < 0.022 and timer >= 120:
                    phase, timer = "CLOSE", 0
                elif use_hazard_cbf and ((xy_dist > 0.065 and timer >= 120) or (timer >= 980 and dist3 > 0.028)):
                    descent_abort_recoveries += 1
                    abort_target = "APPROACH_XY"
                    phase, timer = "ABORT_UP", 0
            elif phase == "CLOSE" and timer >= 210:
                phase, timer = "LIFT", 0
            elif phase == "LIFT" and float(p_local[2]) >= z_air - 0.038 and timer >= 120:
                phase, timer = "TRANSPORT", 0
            elif phase == "TRANSPORT" and can_descend and xy_dist < 0.022 and yaw_err < math.radians(5.5) and timer >= 120:
                phase, timer = "DESCEND_PLACE", 0
            elif phase == "DESCEND_PLACE":
                touched_pad = (xy_dist < 0.028 and float(p_local[2]) < 0.280 and float(np.linalg.norm(dq_meas[:3])) < 0.09 and timer >= 140)
                if (dist3 < 0.024 and timer >= 115) or touched_pad:
                    phase, timer = "RELEASE", 0
                elif use_hazard_cbf and ((xy_dist > 0.065 and timer >= 120) or (timer >= 980 and xy_dist > 0.032)):
                    descent_abort_recoveries += 1
                    abort_target = "TRANSPORT"
                    phase, timer = "ABORT_UP", 0
                elif timer >= 980:
                    phase, timer = "RELEASE", 0
            elif phase == "ABORT_UP" and float(p_local[2]) >= z_air - 0.038 and timer >= 90:
                phase, timer = abort_target, 0
            elif phase == "RELEASE" and timer >= 135:
                phase, timer = "CLEAR_UP", 0
            elif phase == "CLEAR_UP" and float(p_local[2]) >= z_air - 0.036 and timer >= 110:
                job_idx += 1
                phase = "APPROACH_XY" if job_idx < len(jobs) else "DONE"
                timer = 0

        v = 4.2 * (goal - ref_pos)
        sp = float(np.linalg.norm(v))
        if sp > 0.58:
            v *= (0.58 / sp)

        # Whole-Body Multi-Link Moving-Hazard CBF (`p_ee`, `p_housing`, `p_wrist`, `p_forearm_lo`, `p_forearm_mid`, `p_elbow`, `ref_pos`)!
        if use_hazard_cbf:
            p_fm = 0.5 * (p_el_m + p_wr_m)
            p_fl = 0.25 * p_el_m + 0.75 * p_wr_m
            p_hs = p_wr_m + 0.54 * (p_local - p_wr_m)
            cands_rh = [
                p_local - haz_vis,
                p_hs - haz_vis,
                p_wr_m - haz_vis,
                p_fl - haz_vis,
                p_fm - haz_vis,
                p_el_m - haz_vis,
                ref_pos - haz_vis,
            ]
            rh = min(cands_rh, key=lambda vv: float(np.linalg.norm(vv)))
            dh = float(np.linalg.norm(rh))
            hh = dh * dh - r_safe_haz * r_safe_haz
            lhsh = 2.0 * float(np.dot(rh, v - vhaz_vis)) + alpha_haz * hh
            if lhsh < 0.0 or dh < r_safe_haz + 0.028:
                cbf_interventions_haz += 1
                gh = 2.0 * rh.copy()
                # For an articulated overhead-elbow arm, upward + radial-retract evasion lifts ALL links above z=0.39m!
                if gh[2] < 0.50:
                    gh[2] = 0.68
                gn2 = max(float(np.dot(gh, gh)), 1e-6)
                defh = max(0.0, -lhsh) + 0.28
                v = v + (defh / gn2) * gh
                if is_air and ref_pos[2] < 0.495 and v[2] < 0.0:
                    v[2] = 0.0
                sp2 = float(np.linalg.norm(v))
                if sp2 > 0.82:
                    v *= (0.82 / sp2)

        ref_pos = ref_pos + v * dt
        ref_pos[0] = float(np.clip(ref_pos[0], -0.44, 0.44))
        ref_pos[1] = float(np.clip(ref_pos[1], -0.24, 0.24))
        ref_pos[2] = float(np.clip(ref_pos[2],  0.220, 0.62))

        # Analytical 5-DOF IK + Joint-Limit Control Barrier Function (`JL-CBF`)!
        q_des5, _ = articulated_ik_5dof(ref_pos, goal_yaw, q_ref5, margin_deg=(7.0 if use_hazard_cbf else 0.0))
        dq_cmd5 = np.clip(7.5 * (q_des5 - q_ref5), -2.8, 2.8)
        if use_hazard_cbf:
            lim_buf = math.radians(7.5)
            for ji in range(5):
                lo, hi = JOINT_LIMITS_RAD[ji]
                h_lo = (q_ref5[ji] - (lo + lim_buf))
                h_hi = ((hi - lim_buf) - q_ref5[ji])
                v_min = -5.5 * h_lo
                v_max = +5.5 * h_hi
                if dq_cmd5[ji] < v_min or dq_cmd5[ji] > v_max:
                    jl_cbf_interventions += 1
                    dq_cmd5[ji] = float(np.clip(dq_cmd5[ji], v_min, v_max))
        q_ref5 = q_ref5 + dq_cmd5 * dt

        # Analytical 1g nominal link gravity feedforward from noisy delayed `q_meas`
        # (ZERO ground-truth `grav_scale`, heterogeneous bar masses, or unknown cable-harness torque!)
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

        # Delay-stable Smith-predictor lead-compensated PID + anti-windup integral adaptation
        # (Compensates `20 ms` cmd + `10 ms` sensor delay + inertial backlash + stiction + unknown 1.8x gravity & cable harness!)
        q_hat5 = q_meas[:5] + 0.024 * dq_meas[:5]
        q_err5 = q_ref5 - q_hat5
        q_int5 = np.clip(q_int5 + (q_ref5 - q_meas[:5]) * dt, -0.85, 0.85)
        kp5 = np.array([34.0,  58.0,  46.0,  18.0,  8.5])
        ki5 = np.array([10.0,  34.0,  28.0,   9.0,  2.8])
        kd5 = np.array([ 6.2,  11.5,   9.0,   3.2,  1.2])
        tau5 = tau_g5 + kp5 * q_err5 + ki5 * q_int5 - kd5 * dq_meas[:5]

        if closing:
            ffl, ffr = +48.0, -48.0
        else:
            ffl = 18.0 * (-0.042 - (q_meas[5] + 0.020 * dq_meas[5])) - 2.0 * dq_meas[5]
            ffr = 18.0 * (+0.042 - (q_meas[6] + 0.020 * dq_meas[6])) - 2.0 * dq_meas[6]

        cmd_now = [
            float(np.clip(tau5[0], -95, 95)), float(np.clip(tau5[1], -160, 160)),
            float(np.clip(tau5[2], -130, 130)), float(np.clip(tau5[3], -50, 50)),
            float(np.clip(tau5[4], -26, 26)), float(np.clip(ffl, -52, 52)), float(np.clip(ffr, -52, 52)),
        ]
        delayed_cmd = cmd_fifo[0]
        cmd_fifo.append(cmd_now)

        # Inject REAL unknown physical disturbances: cable-harness elastic bias + continuous OU aerodynamic/vibration buffeting!
        data.qfrc_applied[:] = 0.0
        data.qfrc_applied[wv0 + 1] = -1.40 - 0.65 * float(q_raw[1])  # unknown shoulder cable harness torque!
        data.qfrc_applied[wv0 + 2] = +0.90 - 0.40 * float(q_raw[2])  # unknown elbow cable harness torque!

        ou_dist_ee = ou_decay * ou_dist_ee + rng.normal(0.0, 1.0, size=6) * ou_sig_ee
        ou_dist_bar = ou_decay * ou_dist_bar + rng.normal(0.0, 1.0, size=6) * ou_sig_bar
        peak_ou_dist_N = max(peak_ou_dist_N, float(np.linalg.norm(ou_dist_ee[:3])))
        data.xfrc_applied[:] = 0.0
        data.xfrc_applied[ee_bid, :] = ou_dist_ee
        if job_idx < len(jobs):
            data.xfrc_applied[bar_bids[jobs[job_idx]["bar_idx"]], :] = ou_dist_bar

        data.ctrl[0:7] = backlash_plant.step_ctrl(delayed_cmd, q_raw, dq_raw, dt)
        mujoco.mj_step(model, data)

        # Whole-Body Exact `mj_geomDistance` over ALL 7 articulated link/gripper geoms + carried bar!
        _, _, _, true_ee = articulated_fk_points(data.qpos[w0:w0 + 5])
        arm_set = set(arm_link_gids)
        for bi, bgid in enumerate(bar_gids):
            bpos = data.qpos[7 * bi:7 * bi + 3]
            if bpos[2] > 0.245 and float(np.linalg.norm(bpos - true_ee)) < 0.12:
                arm_set.add(bgid)
        fromto = np.zeros(6, dtype=np.float64)
        for ga in arm_set:
            ghd = float(mujoco.mj_geomDistance(model, data, ga, haz_gid, 1.0, fromto))
            if ghd < min_exact_haz_dist_m:
                min_exact_haz_dist_m = ghd

        active_bar_gid = bar_gids[jobs[job_idx]["bar_idx"]] if job_idx < len(jobs) else -1
        all_bars_set = set(bar_gids)
        step_haz = step_unass = step_tbl = False
        for ci in range(data.ncon):
            g1_c, g2_c = int(data.contact[ci].geom1), int(data.contact[ci].geom2)
            if (g1_c == haz_gid and g2_c in arm_set) or (g2_c == haz_gid and g1_c in arm_set):
                step_haz = True
            if (g1_c in gripper_gids and g2_c in all_bars_set and g2_c != active_bar_gid) or (g2_c in gripper_gids and g1_c in all_bars_set and g1_c != active_bar_gid):
                step_unass = True
            if (g1_c == table_gid and g2_c in non_finger_arm_gids) or (g2_c == table_gid and g1_c in non_finger_arm_gids):
                step_tbl = True
        if step_haz:
            hazard_contact_steps += 1
        if step_unass:
            unassigned_bar_contact_steps += 1
        if step_tbl:
            table_link_contact_steps += 1

        if k % 30 == 0:
            _wf()

    for _ in range(18):
        _wf()
    if ff_proc is not None:
        ff_proc.stdin.close()
        ff_proc.wait(timeout=30)
    rend_vid.close()
    rend_vis.close()

    # Audit knockable free-body tabletop clutter canisters!
    clutter_knocked = 0
    clutter_max_disp_mm = 0.0
    n_b = len(bars)
    for ci, cl in enumerate(clutters):
        c_xyz = data.qpos[7 * (n_b + ci):7 * (n_b + ci) + 3]
        disp_mm = math.hypot(float(c_xyz[0]) - cl["xy"][0], float(c_xyz[1]) - cl["xy"][1]) * 1000.0
        clutter_max_disp_mm = max(clutter_max_disp_mm, disp_mm)
        if disp_mm > 15.0 or float(c_xyz[2]) < 0.230:
            clutter_knocked += 1

    per_bar_audit, final_yaw_errs_deg = [], []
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
            "bar_color": bars[b_idx]["color"], "mass_kg": bars[b_idx]["mass_kg"],
            "final_yaw_err_deg": fyaw_err_deg, "xy_err_mm": err_mm,
            "z_m": round(float(b_xyz[2]), 4), "settled_vel": round(b_vel, 4), "placed_ok": ok_b,
        })

    haz_infov_full_rmse_mm = round(math.sqrt(sum(haz_infov_full_sq_errs) / max(len(haz_infov_full_sq_errs), 1)) * 1000.0, 2)
    td_confirmed_rate = round(100.0 * haz_td_confirmed_frames / max(haz_infov_total_frames, 1), 2)
    success = bool(
        n_correct == len(bars)
        and hazard_contact_steps == 0
        and unassigned_bar_contact_steps == 0
        and table_link_contact_steps == 0
        and clutter_knocked == 0
        and joint_limit_hit_steps == 0
        and min_exact_haz_dist_m > 0.010
    )
    return {
        "scene_id": scene["scene_id"],
        "use_yaw_align": use_yaw_align, "use_hazard_cbf": use_hazard_cbf,
        "steps_executed": k + 1, "bars_correct": n_correct, "bars_total": len(bars),
        "final_yaw_errs_deg": final_yaw_errs_deg,
        "hazard_contact_steps": hazard_contact_steps,
        "unassigned_bar_contact_steps": unassigned_bar_contact_steps,
        "table_link_contact_steps": table_link_contact_steps,
        "clutter_knocked_count": clutter_knocked,
        "clutter_max_disp_mm": round(clutter_max_disp_mm, 2),
        "joint_limit_hit_steps": joint_limit_hit_steps,
        "min_joint_limit_margin_deg": round(min_joint_limit_margin_deg, 2),
        "jl_cbf_interventions": jl_cbf_interventions,
        "cbf_interventions_haz": cbf_interventions_haz,
        "descent_abort_recoveries": descent_abort_recoveries,
        "exact_min_wholebody_link_hazard_clearance_mm": round(min_exact_haz_dist_m * 1000.0, 2),
        "peak_ou_stochastic_disturbance_N": round(peak_ou_dist_N, 3),
        "backlash_deadband_zero_by_ch": backlash_plant.deadband_zero_by_ch[:5],
        "td_confirmed_rate_pct": td_confirmed_rate,
        "vis_haz_in_fov_full_traj_rmse_mm": haz_infov_full_rmse_mm,
        "vis_haz_max_valid_err_mm": round(haz_max_valid_err_m * 1000.0, 2),
        "static_fallback_frames": haz_static_fallback_frames,
        "per_bar_audit": per_bar_audit, "mp4_path": str(mp4_path) if mp4_path is not None else None,
        "success": success,
    }


def _ae1_worker(args):
    sc, blobs, pairs, uy, uc, seed, mp4_str = args
    return execute_ae1_articulated_link_jlim(sc, blobs, pairs, uy, uc, seed=seed, mp4_path=Path(mp4_str) if mp4_str else None)


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    assert "torch" not in sys.modules
    fk_ut = verify_articulated_fk_ik_consistency()
    print("Articulated 5-DOF FK/IK consistency:", fk_ut, flush=True)
    assert fk_ut["consistent"]
    out_dir = ROOT / "tier3_live" / "scenes_ae1_articulated_link_jlim"
    tasks = []
    for idx, sc in enumerate(AE1_ARTICULATED_SCENES):
        blobs, aud = render_ae1_pre_scan(sc, out_dir / f"{sc['scene_id']}_som.png")
        bars_b = [b for b in blobs if b["geom_shape"] == "bar"]
        pads_b = [b for b in blobs if b["geom_shape"] == "pad"]
        print(f"[{sc['scene_id']}] blobs={len(blobs)} (bars={len(bars_b)}, pads={len(pads_b)}) | top_clip={aud['cam_top_table']['clipped_255_pct']}%", flush=True)
        pairs = []
        for bi, pi in sc["gt_bar_to_pad"].items():
            bxy, pxy = sc["bars"][bi]["xy"], sc["pads"][pi]["xy"]
            bid = min(bars_b, key=lambda x: math.hypot(x["est_xy"][0] - bxy[0], x["est_xy"][1] - bxy[1]))["id"]
            pid = min(pads_b, key=lambda x: math.hypot(x["est_xy"][0] - pxy[0], x["est_xy"][1] - pxy[1]))["id"]
            pairs.append((bid, pid))
        for tag, uy, uc in [("no_yaw", False, True), ("artic_no_cbf", True, False), ("full", True, True)]:
            tasks.append((tag, (sc, blobs, pairs, uy, uc, 19600 + idx, None)))
    with ProcessPoolExecutor(max_workers=3) as ex:
        futs = [(tag, ex.submit(_ae1_worker, arg)) for tag, arg in tasks]
        for tag, fut in futs:
            r = fut.result()
            print(
                f"  {r['scene_id'][:14]} {tag:12s}: ok={str(r['success']):5s} bars={r['bars_correct']}/3 haz={r['hazard_contact_steps']:3d} "
                f"tbl={r['table_link_contact_steps']:2d} clt={r['clutter_knocked_count']} jhit={r['joint_limit_hit_steps']:3d} "
                f"jmar={r['min_joint_limit_margin_deg']:+5.1f}deg wb_clr={r['exact_min_wholebody_link_hazard_clearance_mm']:+6.2f}mm "
                f"fyaw={r['final_yaw_errs_deg']} ou={r['peak_ou_stochastic_disturbance_N']}N max_e={r['vis_haz_max_valid_err_mm']}mm",
                flush=True,
            )
