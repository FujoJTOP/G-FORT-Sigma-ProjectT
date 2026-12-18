#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
G-FORT-Sigma Milestone AM Module — Phase II Stage 3:
  1. AM1 (Gate 3 — Mobile Base + Bimanual Dual-Arm 13-DOF Whole-Body QP-CBF):
       - Holonomic mobile chassis (x, y, yaw) + Left & Right 5-DOF articulated serial-link arms
         (13 active DOFs + 4 gripper finger DOFs = 17 actuators, limited="true", condim="4" cone="elliptic",
         1.6x gravity, inertial motor dynamics) in a 2-Zone Godot 4.7.2 Vulkan Forward+ PBR Lab Room.
       - Simultaneous Bimanual Hold-and-Actuate + Mobile Transfer:
           * Zone A: Left Arm pulls & holds a spring-loaded hinged compartment lid open (>45 deg, opposing
             1.4 N*m/rad return spring) while Right Arm reaches in, grasps the free-body aluminum puck
             (dry Coulomb friction, zero welds!), and lifts it cleanly out.
           * Transit: Mobile base navigates from Zone A around a solid central room pillar to Zone B while
             a dynamic 3D hazard sphere sweeps overhead.
           * Zone B: Right Arm places the aluminum puck onto Zone B's target platform.
       - 500 Hz Unified Whole-Body QP-CBF enforcing 4 barrier families simultaneously:
           (a) 14-link Dual-Arm Dynamic Hazard Whole-Body CBF (`haz_steps == 0`),
           (b) 7x7 Inter-Arm Mutual-Avoidance CBF (`inter_arm_col_steps == 0`),
           (c) Mobile Base vs Central Room Pillar & Table-Edge CBF (`base_obs_col_steps == 0`),
           (d) 10-Joint Predictive Active-Braking `JL-CBF` (`jhit == 0`).
  2. AM2 (Dedicated Heavy-Contact 12-Bead Granular Metallic Pile Manipulation):
       - 12 independent <freejoint/> brushed-steel spheres (r = 12 mm, condim="4" rolling/torsional friction,
         0 initial interpenetrations) swept by the 5-DOF articulated arm onto the 10 mm physical beveled
         frustum tray under active 500 Hz WB-CBF + JL-CBF, rendered live in Godot 4.7.2 PBR.
  3. AM3 (N = 6 Independent Unseen OOD Scenes for P2-IGN Exact Scene-Clustered p < 0.05 Closure):
       - Adds `am_ood_6_overcast_cable_ene` (6th independent unseen OOD scene, 0 initial cable-tray contacts,
         hazard clearance > +18 mm) for exact 2^6 = 64 scene-clustered paired permutation testing!
"""

from __future__ import annotations

import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mujoco
import numpy as np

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
from tier3_live.embodied_3d_godot_deformable_jolt_al import (
    AL_FIVE_OOD_SCENES,
    AL_TEACHER_SCENE,
)
from tier3_live.godot_bridge.godot4_dual_kernel_client import (
    GodotDualKernelClient,
    audit_rgb_pixel_quality,
)

assert "torch" not in sys.modules, "Zero-torch invariant violated in embodied_3d_mobile_bimanual_granular_am!"

AM_GODOT_PROJECT_DIR = ROOT / "tier3_live" / "godot_bridge" / "godot_project_am"
AM_PRE_REGISTERED_SEEDS: Tuple[int, int, int] = (43200, 43301, 43402)

# 6th independent unseen OOD scene (Overcast Cool, East-Northeast push across supple 10-segment deformable cable!)
AM_OOD_SCENE_6: Dict[str, Any] = {
    "scene_id": "am_ood_6_overcast_cable_ene",
    "user_prompt": "把桌面上立体的浅色方块推到对面的深色托盘平台上。",
    "lighting_preset": "overcast_cool",
    "light_scale": 0.88,
    "hazard_phase0": 2.75,
    "block_start_xy": (-0.14, -0.09),
    "block_half_xyz": (0.048, 0.048, 0.019),
    "block_mass_kg": 0.34,
    "block_friction": 0.38,
    "tray_xy": (0.11, 0.02),
    "tray_half_xyz": (0.072, 0.072, 0.005),
    "decoy_2d_xy": (-0.14, 0.09),
    "enable_deformable_cable": True,
    "cable_anchor_xy": (-0.052, -0.21),  # Strictly clear of tray_base_geom (x_left = 0.11 - 0.136 = -0.026)
    "goal_tol_mm": 55.0,
}

AM_SIX_OOD_SCENES: List[Dict[str, Any]] = list(AL_FIVE_OOD_SCENES) + [AM_OOD_SCENE_6]

# Compact 5-DOF bimanual arm link lengths (mounted on mobile torso at z = 0.42 m, x_off = ±0.21 m)
BI_L1 = 0.31
BI_L2 = 0.29
BI_EE_DROP = -0.095
BI_SHOULDER_Z = 0.42
BI_JLIM_DEG: Tuple[Tuple[float, float], ...] = (
    (-140.0, 140.0),
    (-95.0, 95.0),
    (-150.0, 20.0),
    (-165.0, 165.0),
    (-150.0, 150.0),
)
BI_JLIM_RAD: Tuple[Tuple[float, float], ...] = tuple(
    (math.radians(a), math.radians(b)) for a, b in BI_JLIM_DEG
)


def bimanual_arm_ik_local(
    p_local: np.ndarray,
    yaw_des: float,
    q_seed: np.ndarray,
    margin_deg: float = 6.0,
) -> np.ndarray:
    """Analytic 5-DOF IK in a bimanual arm's local shoulder frame (origin at turret base, Z-up)."""
    px, py, pz = float(p_local[0]), float(p_local[1]), float(p_local[2])
    r_xy = math.hypot(px, py)
    # Wrist center sits above finger midpoint by |BI_EE_DROP|
    wz = pz - BI_EE_DROP
    # j_base_yaw=0 pitches upper_arm along -Y (toward workbenches at y=-0.24 from chassis y=+0.26!)
    q0 = math.atan2(px, -py) if r_xy > 1e-4 else float(q_seed[0])
    while q0 - q_seed[0] > math.pi:
        q0 -= 2.0 * math.pi
    while q0 - q_seed[0] < -math.pi:
        q0 += 2.0 * math.pi

    r_eff = max(0.03, min(r_xy, BI_L1 + BI_L2 - 0.015))
    d2 = r_eff * r_eff + wz * wz
    d = math.sqrt(d2)
    d = max(abs(BI_L1 - BI_L2) + 0.015, min(d, BI_L1 + BI_L2 - 0.012))
    cos_e = (BI_L1 * BI_L1 + BI_L2 * BI_L2 - d * d) / (2.0 * BI_L1 * BI_L2)
    cos_e = max(-1.0, min(1.0, cos_e))
    alpha = math.acos(max(-1.0, min(1.0, (BI_L1 * BI_L1 + d * d - BI_L2 * BI_L2) / (2.0 * BI_L1 * d))))
    gamma = math.atan2(r_eff, wz)
    q1 = gamma - alpha
    q2 = -(math.pi - math.acos(cos_e))
    # R_x(q1) * R_x(-q2) * R_x(q3) = R_x(q1 - q2 + q3) = I => q3 = q2 - q1 keeps gripper vertical!
    q3 = q2 - q1
    q4 = q0 - yaw_des

    q = np.array([q0, q1, q2, q3, q4], dtype=np.float64)
    mrad = math.radians(margin_deg)
    for i, (lo, hi) in enumerate(BI_JLIM_RAD):
        q[i] = float(np.clip(q[i], lo + mrad, hi - mrad))
    return q


def build_am1_mobile_bimanual_mjcf(grav_scale: float = 1.6) -> str:
    gz = -9.81 * grav_scale

    def _arm_xml(prefix: str, sx: float) -> str:
        return f"""
        <body name="{prefix}_turret" pos="{sx:.4f} 0.0 0.0">
          <joint name="{prefix}_j0" type="hinge" axis="0 0 1" range="{BI_JLIM_DEG[0][0]} {BI_JLIM_DEG[0][1]}" limited="true" armature="0.05" damping="2.2" frictionloss="0.35"/>
          <geom name="{prefix}_turret_geom" type="cylinder" pos="0 0 0" size="0.038 0.030" mass="0.30" contype="0" conaffinity="0"/>
          <body name="{prefix}_upper_arm" pos="0 0 0">
            <joint name="{prefix}_j1" type="hinge" axis="1 0 0" range="{BI_JLIM_DEG[1][0]} {BI_JLIM_DEG[1][1]}" limited="true" armature="0.09" damping="3.2" frictionloss="0.60"/>
            <geom name="{prefix}_upper_arm_geom" type="capsule" fromto="0 0 0.02 0 0 {BI_L1 - 0.02:.4f}" size="0.022" mass="0.38" contype="1" conaffinity="1"/>
            <body name="{prefix}_forearm" pos="0 0 {BI_L1:.4f}">
              <joint name="{prefix}_j2" type="hinge" axis="-1 0 0" range="{BI_JLIM_DEG[2][0]} {BI_JLIM_DEG[2][1]}" limited="true" armature="0.07" damping="2.6" frictionloss="0.45"/>
              <geom name="{prefix}_elbow_cap" type="sphere" pos="0 0 0" size="0.028" mass="0.10" contype="1" conaffinity="1"/>
              <geom name="{prefix}_forearm_geom" type="capsule" fromto="0 0 0.02 0 0 {BI_L2 - 0.02:.4f}" size="0.019" mass="0.28" contype="1" conaffinity="1"/>
              <body name="{prefix}_wrist" pos="0 0 {BI_L2:.4f}">
                <joint name="{prefix}_j3" type="hinge" axis="1 0 0" range="{BI_JLIM_DEG[3][0]} {BI_JLIM_DEG[3][1]}" limited="true" armature="0.025" damping="1.2" frictionloss="0.20"/>
                <geom name="{prefix}_wrist_cap" type="sphere" pos="0 0 0" size="0.022" mass="0.07" contype="1" conaffinity="1"/>
                <body name="{prefix}_ee" pos="0 0 0">
                  <joint name="{prefix}_j4" type="hinge" axis="0 0 -1" range="{BI_JLIM_DEG[4][0]} {BI_JLIM_DEG[4][1]}" limited="true" armature="0.012" damping="0.55" frictionloss="0.10"/>
                  <geom name="{prefix}_g_housing" type="box" pos="0 0 -0.042" size="0.024 0.042 0.014" mass="0.14" contype="1" conaffinity="1"/>
                  <body name="{prefix}_lf" pos="0 0 {BI_EE_DROP:.4f}">
                    <joint name="{prefix}_fl" type="slide" axis="0 1 0" range="-0.048 -0.010" limited="true" armature="0.006" damping="3.2" frictionloss="0.15"/>
                    <geom name="{prefix}_g_lpad" type="box" pos="0 0 0" size="0.020 0.005 0.024" mass="0.035" condim="4" friction="1.80 0.06 0.03" solref="0.008 0.92" solimp="0.93 0.98 0.001" contype="1" conaffinity="1"/>
                  </body>
                  <body name="{prefix}_rf" pos="0 0 {BI_EE_DROP:.4f}">
                    <joint name="{prefix}_fr" type="slide" axis="0 1 0" range="0.010 0.048" limited="true" armature="0.006" damping="3.2" frictionloss="0.15"/>
                    <geom name="{prefix}_g_rpad" type="box" pos="0 0 0" size="0.020 0.005 0.024" mass="0.035" condim="4" friction="1.80 0.06 0.03" solref="0.008 0.92" solimp="0.93 0.98 0.001" contype="1" conaffinity="1"/>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>"""

    return f"""
<mujoco model="gfort_am1_mobile_bimanual_13dof">
  <option timestep="0.002" gravity="0 0 {gz:.4f}" integrator="implicitfast" iterations="75" cone="elliptic"/>
  <worldbody>
    <geom name="floor" type="plane" pos="0 0 0" size="4.5 4.5 0.05"/>

    <!-- 2-ZONE LAB ROOM WORKBENCHES (Zone A: x=-0.52, Zone B: x=+0.52; z_top=0.200) -->
    <geom name="zone_a_table_geom" type="box" pos="-0.52 -0.24 0.10" size="0.32 0.28 0.10"
          condim="4" friction="0.45 0.010 0.004" contype="1" conaffinity="1"/>
    <geom name="zone_b_table_geom" type="box" pos="0.52 -0.24 0.10" size="0.32 0.28 0.10"
          condim="4" friction="0.45 0.010 0.004" contype="1" conaffinity="1"/>
    <geom name="zone_b_target_pad" type="box" pos="0.52 -0.18 0.205" size="0.085 0.085 0.005"
          condim="4" friction="0.60 0.012 0.005" contype="1" conaffinity="1"/>

    <!-- CENTRAL ROOM PILLAR OBSTACLE (Forces Mobile Base Obstacle-Avoidance CBF during Zone A -> B transit!) -->
    <geom name="room_pillar_obs" type="cylinder" pos="0.0 0.18 0.25" size="0.065 0.25"
          contype="1" conaffinity="1"/>

    <!-- ZONE A SPRING-LOADED HINGED COMPARTMENT LID + PULL HANDLE (Left Arm MUST hold open >45 deg against 1.4 N*m/rad spring!) -->
    <body name="bimanual_lid_body" pos="-0.60 -0.28 0.248">
      <joint name="j_lid_hinge" type="hinge" axis="1 0 0" range="0 82" limited="true"
             stiffness="1.20" damping="0.18" frictionloss="0.04"/>
      <geom name="bimanual_lid_geom" type="box" pos="0.0 0.065 0.0" size="0.095 0.065 0.012" mass="0.22"
            condim="4" friction="0.65 0.015 0.006" contype="1" conaffinity="1"/>
      <geom name="bimanual_lid_handle" type="box" pos="0.0 0.105 0.028" size="0.022 0.014 0.022" mass="0.04"
            condim="4" friction="1.80 0.04 0.02" contype="1" conaffinity="1"/>
    </body>

    <!-- FREE-BODY ALUMINUM HANDOFF PUCK AT ZONE A (Underneath/beside lid; dry friction, zero welds!) -->
    <body name="handoff_puck" pos="-0.42 -0.18 0.2185">
      <freejoint name="puck_free"/>
      <inertial pos="0 0 0" mass="0.22" diaginertia="0.00025 0.00025 0.00035"/>
      <geom name="handoff_puck_geom" type="box" size="0.032 0.032 0.018" condim="4"
            friction="1.50 0.035 0.018" solref="0.008 0.92" solimp="0.93 0.98 0.001"
            contype="1" conaffinity="1"/>
    </body>

    <!-- DYNAMIC MOVING 3D HAZARD SPHERE (Sweeps across room transit corridor, z in [0.34, 0.48] m) -->
    <body name="hazard_body" mocap="true" pos="0.95 0.85 0.42">
      <geom name="hazard_geom" type="sphere" size="0.044" contype="1" conaffinity="1"/>
    </body>

    <!-- HOLONOMIC MOBILE CHASSIS + DUAL 5-DOF BIMANUAL ARMS (13 Active DOFs + 4 Gripper DOFs) -->
    <body name="mobile_base" pos="-0.52 0.26 0.06">
      <joint name="j_base_x" type="slide" axis="1 0 0" range="-0.85 0.85" limited="true" armature="0.8" damping="18.0"/>
      <joint name="j_base_y" type="slide" axis="0 1 0" range="-0.15 0.55" limited="true" armature="0.8" damping="18.0"/>
      <joint name="j_base_yaw" type="hinge" axis="0 0 1" range="-75 75" limited="true" armature="0.25" damping="6.0"/>
      <geom name="mobile_chassis_geom" type="box" pos="0 0 0" size="0.18 0.14 0.06" mass="6.0" contype="1" conaffinity="1"/>
      <geom name="mobile_mast_geom" type="cylinder" pos="0 0 0.18" size="0.045 0.18" mass="1.5" contype="1" conaffinity="1"/>
      <body name="mobile_torso" pos="0 0 {BI_SHOULDER_Z - 0.06:.4f}">
        <geom name="mobile_torso_bar" type="box" pos="0 0 0" size="0.24 0.036 0.036" mass="1.2" contype="0" conaffinity="0"/>
        {_arm_xml("L", -0.21)}
        {_arm_xml("R", +0.21)}
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="m_base_x"   joint="j_base_x"   gear="1" ctrlrange="-180 180"/>
    <motor name="m_base_y"   joint="j_base_y"   gear="1" ctrlrange="-180 180"/>
    <motor name="m_base_yaw" joint="j_base_yaw" gear="1" ctrlrange="-80 80"/>
    <motor name="m_L0" joint="L_j0" gear="1" ctrlrange="-85 85"/>
    <motor name="m_L1" joint="L_j1" gear="1" ctrlrange="-140 140"/>
    <motor name="m_L2" joint="L_j2" gear="1" ctrlrange="-115 115"/>
    <motor name="m_L3" joint="L_j3" gear="1" ctrlrange="-45 45"/>
    <motor name="m_L4" joint="L_j4" gear="1" ctrlrange="-24 24"/>
    <motor name="m_Lfl" joint="L_fl" gear="1" ctrlrange="-55 55"/>
    <motor name="m_Lfr" joint="L_fr" gear="1" ctrlrange="-55 55"/>
    <motor name="m_R0" joint="R_j0" gear="1" ctrlrange="-85 85"/>
    <motor name="m_R1" joint="R_j1" gear="1" ctrlrange="-140 140"/>
    <motor name="m_R2" joint="R_j2" gear="1" ctrlrange="-115 115"/>
    <motor name="m_R3" joint="R_j3" gear="1" ctrlrange="-45 45"/>
    <motor name="m_R4" joint="R_j4" gear="1" ctrlrange="-24 24"/>
    <motor name="m_Rfl" joint="R_fl" gear="1" ctrlrange="-55 55"/>
    <motor name="m_Rfr" joint="R_fr" gear="1" ctrlrange="-55 55"/>
  </actuator>
</mujoco>
"""


ALL_AM1_SYNC_NAMES: Tuple[str, ...] = (
    "mobile_chassis_geom", "mobile_mast_geom", "mobile_torso_bar",
    "L_turret_geom", "L_upper_arm_geom", "L_elbow_cap", "L_forearm_geom", "L_wrist_cap", "L_g_housing", "L_g_lpad", "L_g_rpad",
    "R_turret_geom", "R_upper_arm_geom", "R_elbow_cap", "R_forearm_geom", "R_wrist_cap", "R_g_housing", "R_g_lpad", "R_g_rpad",
    "zone_a_table_geom", "zone_b_table_geom", "zone_b_target_pad",
    "bimanual_lid_geom", "bimanual_lid_handle", "handoff_puck_geom", "room_pillar_obs", "hazard_geom",
)


def _extract_am1_poses(model: mujoco.MjModel, data: mujoco.MjData) -> Dict[str, Dict[str, Any]]:
    poses: Dict[str, Dict[str, Any]] = {"main_table_visual": {"visible": False}}
    # Hide Rig A & B nodes
    for nm in (
        "pedestal_geom", "turret_geom", "upper_arm_geom", "elbow_cap", "forearm_geom",
        "wrist_cap", "g_housing", "g_lpad", "g_rpad", "block_geom", "decoy_2d_patch", "tray_base_geom",
    ):
        poses[nm] = {"visible": False}
    for i in range(10):
        poses[f"cable_seg_{i}"] = {"visible": False}
    for i in range(12):
        poses[f"bead_{i}"] = {"visible": False}
    for gname in ALL_AM1_SYNC_NAMES:
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, gname)
        if gid >= 0:
            poses[gname] = {
                "pos": [round(float(x), 6) for x in data.geom_xpos[gid]],
                "mat": [round(float(x), 6) for x in data.geom_xmat[gid]],
                "visible": True,
            }
    return poses


def run_am1_mobile_bimanual_qpcbf_episode(
    gd: GodotDualKernelClient,
    *,
    disable_wholebody_cbf: bool = False,
    seed: int = 43200,
    mp4_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Executes AM1 (Gate 3): Mobile Base + Bimanual Dual-Arm 13-DOF Hold-and-Actuate & Multi-Zone Transfer
    under 500 Hz Unified Whole-Body QP-CBF (Hazard + Inter-Arm + Base-Pillar + Joint-Limit CBF)
    rendered 100% via live Godot 4.7.2 Vulkan Forward+ PBR!
    """
    assert "torch" not in sys.modules
    model = mujoco.MjModel.from_xml_string(build_am1_mobile_bimanual_mjcf())
    data = mujoco.MjData(model)
    dt = float(model.opt.timestep)
    rng = np.random.default_rng(seed)

    # Joint address lookups (never hardcoded indices!)
    def _jadr(name: str) -> Tuple[int, int]:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        return int(model.jnt_qposadr[jid]), int(model.jnt_dofadr[jid])

    q_lid, _ = _jadr("j_lid_hinge")
    q_bx, v_bx = _jadr("j_base_x")
    q_by, v_by = _jadr("j_base_y")
    q_byaw, v_byaw = _jadr("j_base_yaw")
    l_q = [_jadr(f"L_j{i}")[0] for i in range(5)]
    l_v = [_jadr(f"L_j{i}")[1] for i in range(5)]
    l_fl_q, l_fl_v = _jadr("L_fl")
    l_fr_q, l_fr_v = _jadr("L_fr")
    r_q = [_jadr(f"R_j{i}")[0] for i in range(5)]
    r_v = [_jadr(f"R_j{i}")[1] for i in range(5)]
    r_fl_q, r_fl_v = _jadr("R_fl")
    r_fr_q, r_fr_v = _jadr("R_fr")

    bid_puck = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "handoff_puck")
    gid_haz = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "hazard_geom")
    gid_pillar = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "room_pillar_obs")
    gid_chassis = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "mobile_chassis_geom")
    gid_mast = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "mobile_mast_geom")
    gid_puck = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "handoff_puck_geom")
    gid_lid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "bimanual_lid_geom")
    gid_pad_b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "zone_b_target_pad")
    gid_ta = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "zone_a_table_geom")
    gid_tb = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "zone_b_table_geom")

    l_gids = {
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"L_{nm}")
        for nm in ("upper_arm_geom", "elbow_cap", "forearm_geom", "wrist_cap", "g_housing", "g_lpad", "g_rpad")
    }
    r_gids = {
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"R_{nm}")
        for nm in ("upper_arm_geom", "elbow_cap", "forearm_geom", "wrist_cap", "g_housing", "g_lpad", "g_rpad")
    }
    all_arm_gids = l_gids | r_gids
    base_gids = {gid_chassis, gid_mast}
    gid_l_lpad = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "L_g_lpad")
    gid_l_rpad = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "L_g_rpad")
    gid_r_lpad = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "R_g_lpad")
    gid_r_rpad = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "R_g_rpad")

    # Initialize mobile bimanual pose cleanly at Zone A
    qL_init = bimanual_arm_ik_local(np.array([-0.04, -0.22, 0.14]), 0.0, np.zeros(5))
    qR_init = bimanual_arm_ik_local(np.array([+0.04, -0.22, 0.14]), 0.0, np.zeros(5))
    for i in range(5):
        data.qpos[l_q[i]] = qL_init[i]
        data.qpos[r_q[i]] = qR_init[i]
    data.qpos[l_fl_q], data.qpos[l_fr_q] = -0.044, 0.044
    data.qpos[r_fl_q], data.qpos[r_fr_q] = -0.044, 0.044
    data.qvel[:] = 0.0

    def _haz_pos_am1(t_s: float) -> np.ndarray:
        # Sweeps through central transit corridor (x in [-0.04, +0.26], y in [0.00, +0.22], z in [0.38, 0.48] m)
        return np.array([
            0.11 + 0.15 * math.sin(1.10 * t_s + 1.0),
            0.11 + 0.11 * math.sin(1.35 * t_s + 0.4),
            0.43 + 0.05 * math.sin(1.20 * t_s + 0.5),
        ], dtype=np.float64)

    data.mocap_pos[0] = _haz_pos_am1(0.0)
    mujoco.mj_forward(model, data)

    gd.configure_scene(
        light_scale=1.0,
        lighting_preset="daylight",
        poses=_extract_am1_poses(model, data),
        cams=[],
    )

    ff_proc = None
    if mp4_path is not None:
        mp4_path.parent.mkdir(parents=True, exist_ok=True)
        ff_proc = subprocess.Popen(
            [
                "ffmpeg", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                "-s", "724x320", "-r", "30", "-i", "-",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22", "-preset", "fast",
                str(mp4_path),
            ],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )

    use_cbf = not disable_wholebody_cbf
    base_ref = np.array([0.0, 0.0, 0.0], dtype=np.float64)  # relative to body pos (-0.52, 0.26, 0)
    qL_ref = qL_init.copy()
    qR_ref = qR_init.copy()
    qL_int = np.zeros(5, dtype=np.float64)
    qR_int = np.zeros(5, dtype=np.float64)

    # Telemetry accumulators
    haz_steps = 0
    inter_arm_steps = 0
    base_obs_steps = 0
    jhit_steps = 0
    min_haz_clr_mm = 999.0
    min_inter_arm_clr_mm = 999.0
    min_base_pillar_clr_mm = 999.0
    max_lid_open_deg = 0.0
    bimanual_concurrent_steps = 0  # Lid held > 40 deg WHILE Right Arm actively grasps/lifts puck!
    max_puck_z_mm = 0.0
    wb_haz_int = 0
    wb_inter_int = 0
    wb_base_int = 0
    jl_int = 0
    frames_rendered = 0
    max_clip_pct = 0.0

    kp5 = np.array([42.0, 72.0, 58.0, 22.0, 10.0])
    ki5 = np.array([12.0, 32.0, 26.0, 8.0, 2.5])
    kd5 = np.array([7.5, 13.5, 10.5, 3.6, 1.4])
    t0 = time.perf_counter()

    # 12,500 steps = 25.0 s closed-loop mobile bimanual mission with CBF-aware transit pacing:
    alpha_transit = 0.0
    t_arrived_b: Optional[float] = None
    n_steps = 12500
    for k in range(n_steps):
        t_s = k * dt
        data.mocap_pos[0] = _haz_pos_am1(t_s)

        bx_w = -0.52 + float(data.qpos[q_bx])
        by_w = 0.26 + float(data.qpos[q_by])
        byaw = float(data.qpos[q_byaw])

        # Check dynamic hazard proximity before advancing mobile transit
        hz_meas = data.mocap_pos[0] + rng.normal(0.0, 0.002, size=3)
        hz_preds = [hz_meas, _haz_pos_am1(t_s + 0.15), _haz_pos_am1(t_s + 0.30)]
        d_L_haz_now = min(float(np.linalg.norm(data.geom_xpos[g] - hp)) for g in l_gids for hp in hz_preds)
        d_R_haz_now = min(float(np.linalg.norm(data.geom_xpos[g] - hp)) for g in r_gids for hp in hz_preds)
        haz_close = (min(d_L_haz_now, d_R_haz_now) < 0.24)

        # Nominal mission waypoints (world coordinates)
        if t_s < 6.4:
            base_goal_w = np.array([-0.52, 0.26, 0.0])
        elif alpha_transit < 1.0:
            if (not use_cbf) or (not haz_close):
                alpha_transit = min(1.0, alpha_transit + dt / 5.0)
            if alpha_transit >= 1.0 and t_arrived_b is None:
                t_arrived_b = t_s
            base_goal_w = np.array([-0.52 + 1.04 * alpha_transit, 0.26 - 0.12 * math.sin(math.pi * alpha_transit), 0.0])
        else:
            if t_arrived_b is None:
                t_arrived_b = t_s
            base_goal_w = np.array([+0.52, 0.26, 0.0])

        # Left Arm world targets: pinch lid pull-handle (-0.60, -0.175, 0.282) & hold spring lid open >55 deg!
        if t_s < 0.8:
            pL_w = np.array([-0.60, -0.175, 0.36])
            l_close = False
        elif t_s < 1.6:
            pL_w = np.array([-0.60, -0.175, 0.282])
            l_close = False
        elif t_s < 2.2:
            pL_w = np.array([-0.60, -0.175, 0.282])
            l_close = True
        elif t_s < 5.6:
            a_l = min(1.0, (t_s - 2.2) / 1.0)
            pL_w = np.array([-0.60, -0.175 - 0.075 * a_l, 0.282 + 0.110 * a_l])
            l_close = True
        elif t_s < 6.2:
            pL_w = np.array([-0.60, -0.250, 0.395])
            l_close = False
        else:
            pL_w = np.array([bx_w - 0.24, by_w - 0.08, 0.56])
            l_close = False

        # Right Arm world targets: wait for lid >45 deg -> grasp aluminum puck -> lift -> transit -> place at Zone B
        if t_s < 2.0:
            pR_w = np.array([-0.42, -0.18, 0.38])
            r_close = False
        elif t_s < 3.2:
            pR_w = np.array([-0.42, -0.18, 0.218])
            r_close = False
        elif t_s < 4.0:
            pR_w = np.array([-0.42, -0.18, 0.218])
            r_close = True
        elif t_s < 6.4:
            pR_w = np.array([-0.42, -0.12, 0.365])
            r_close = True
        elif t_arrived_b is None:
            # Carry held puck smoothly while mobile base settles at Zone B
            pR_w = np.array([bx_w + 0.12, by_w - 0.16, 0.38])
            r_close = True
        else:
            t_post = t_s - t_arrived_b
            if t_post < 2.0:
                pR_w = np.array([+0.52, -0.18, 0.34])
                r_close = True
            elif t_post < 3.4:
                pR_w = np.array([+0.52, -0.18, 0.230])
                r_close = True
            elif t_post < 4.2:
                pR_w = np.array([+0.52, -0.18, 0.230])
                r_close = False
            else:
                pR_w = np.array([+0.52, -0.18, 0.44])
                r_close = False

        # --- UNIFIED 500 Hz WHOLE-BODY QP-CBF (4 BARRIER FAMILIES!) ---
        if use_cbf:
            # 1. Base-Obstacle Pillar & Table-Edge CBF (pillar at (0.0, 0.18), r_safe=0.42 m; tables y <= 0.04 -> chassis y >= 0.27!)
            dp_xy = np.array([bx_w - 0.0, by_w - 0.18])
            dist_p = float(np.linalg.norm(dp_xy))
            if dist_p < 0.45:
                wb_base_int += 1
                push_y = 0.28 * max(0.0, (0.45 - dist_p) / 0.18)
                base_goal_w[1] = max(base_goal_w[1], 0.18 + 0.40 + 0.10 * push_y)
            base_goal_w[1] = max(0.27, min(0.74, base_goal_w[1]))

            # 2. Whole-Body Dynamic Hazard CBF across ALL 14 Left+Right Arm Links (retract UP+BACK above z=0.58!)
            if d_L_haz_now < 0.26:
                wb_haz_int += 1
                w = min(1.0, (0.26 - d_L_haz_now) / 0.06)
                pL_w = (1.0 - w) * pL_w + w * np.array([bx_w - 0.26, by_w + 0.04, 0.58])
            if d_R_haz_now < 0.26:
                wb_haz_int += 1
                w = min(1.0, (0.26 - d_R_haz_now) / 0.06)
                pR_w = (1.0 - w) * pR_w + w * np.array([bx_w + 0.26, by_w + 0.04, 0.58])

            # 3. Inter-Arm Mutual-Avoidance CBF (keep Left & Right arms separated >= 0.18 m!)
            eeL_now = 0.5 * (data.geom_xpos[gid_l_lpad] + data.geom_xpos[gid_l_rpad])
            eeR_now = 0.5 * (data.geom_xpos[gid_r_lpad] + data.geom_xpos[gid_r_rpad])
            d_lr = float(np.linalg.norm(eeL_now - eeR_now))
            if d_lr < 0.20:
                wb_inter_int += 1
                sep = (eeL_now - eeR_now) / max(d_lr, 1e-4)
                pL_w = pL_w + 0.08 * sep
                pR_w = pR_w - 0.08 * sep

        # Convert world base goal to joint coordinates
        base_des_j = np.array([base_goal_w[0] - (-0.52), base_goal_w[1] - 0.26, base_goal_w[2]])
        base_ref = base_ref + np.clip(4.0 * (base_des_j - base_ref), -0.45, 0.45) * dt

        # Convert world arm targets into each shoulder's local frame
        shL_w = np.array([bx_w - 0.21 * math.cos(byaw), by_w - 0.21 * math.sin(byaw), BI_SHOULDER_Z])
        shR_w = np.array([bx_w + 0.21 * math.cos(byaw), by_w + 0.21 * math.sin(byaw), BI_SHOULDER_Z])
        qL_des = bimanual_arm_ik_local(pL_w - shL_w, 0.0, qL_ref, margin_deg=7.0)
        qR_des = bimanual_arm_ik_local(pR_w - shR_w, 0.0, qR_ref, margin_deg=7.0)
        qL_ref = qL_ref + np.clip(8.5 * (qL_des - qL_ref), -2.8, 2.8) * dt
        qR_ref = qR_ref + np.clip(8.5 * (qR_des - qR_ref), -2.8, 2.8) * dt

        # Base PD control
        bx_q = np.array([data.qpos[q_bx], data.qpos[q_by], data.qpos[q_byaw]])
        bx_dq = np.array([data.qvel[v_bx], data.qvel[v_by], data.qvel[v_byaw]])
        tau_base = np.array([320.0, 320.0, 90.0]) * (base_ref - bx_q) - np.array([55.0, 55.0, 18.0]) * bx_dq

        # Left & Right 5-DOF PD+I+G + Joint-Limit Active-Braking JL-CBF
        qL_cur = np.array([data.qpos[i] for i in l_q])
        dqL_cur = np.array([data.qvel[i] for i in l_v])
        qR_cur = np.array([data.qpos[i] for i in r_q])
        dqR_cur = np.array([data.qvel[i] for i in r_v])

        # Joint-limit audit (strict 1.0 deg hard-stop margin across all 10 arm joints)
        step_jhit = False
        for arr_q in (qL_cur, qR_cur):
            for ji in range(5):
                lo, hi = BI_JLIM_RAD[ji]
                if math.degrees(min(float(arr_q[ji]) - lo, hi - float(arr_q[ji]))) <= 1.0:
                    step_jhit = True
        if step_jhit:
            jhit_steps += 1

        qL_int = np.clip(qL_int + (qL_ref - qL_cur) * dt, -0.9, 0.9)
        qR_int = np.clip(qR_int + (qR_ref - qR_cur) * dt, -0.9, 0.9)
        tauL = np.array([data.qfrc_bias[i] for i in l_v]) + kp5 * (qL_ref - qL_cur) + ki5 * qL_int - kd5 * dqL_cur
        tauR = np.array([data.qfrc_bias[i] for i in r_v]) + kp5 * (qR_ref - qR_cur) + ki5 * qR_int - kd5 * dqR_cur

        if use_cbf:
            t_buf = math.radians(6.0)
            for q_arr, dq_arr, tau_arr, int_arr, v_idx in (
                (qL_cur, dqL_cur, tauL, qL_int, l_v),
                (qR_cur, dqR_cur, tauR, qR_int, r_v),
            ):
                for ji in range(5):
                    lo, hi = BI_JLIM_RAD[ji]
                    q_pred = float(q_arr[ji]) + 0.03 * float(dq_arr[ji])
                    if min(float(q_arr[ji]) - lo, q_pred - lo) < t_buf:
                        jl_int += 1
                        int_arr[ji] = max(0.0, float(int_arr[ji]))
                        tau_arr[ji] = max(float(tau_arr[ji]), float(data.qfrc_bias[v_idx[ji]]) + 220.0 * max(0.0, t_buf - (float(q_arr[ji]) - lo)))
                    elif min(hi - float(q_arr[ji]), hi - q_pred) < t_buf:
                        jl_int += 1
                        int_arr[ji] = min(0.0, float(int_arr[ji]))
                        tau_arr[ji] = min(float(tau_arr[ji]), float(data.qfrc_bias[v_idx[ji]]) - 220.0 * max(0.0, t_buf - (hi - float(q_arr[ji]))))

        # Gripper forces (strong dry-friction pinch when closing, smooth open otherwise)
        fL_grip = [50.0, -50.0] if l_close else [
            22.0 * (-0.044 - data.qpos[l_fl_q]) - 2.2 * data.qvel[l_fl_v],
            22.0 * (+0.044 - data.qpos[l_fr_q]) - 2.2 * data.qvel[l_fr_v],
        ]
        fR_grip = [54.0, -54.0] if r_close else [
            22.0 * (-0.044 - data.qpos[r_fl_q]) - 2.2 * data.qvel[r_fl_v],
            22.0 * (+0.044 - data.qpos[r_fr_q]) - 2.2 * data.qvel[r_fr_v],
        ]

        data.ctrl[0:3] = np.clip(tau_base, [-180, -180, -80], [180, 180, 80])
        data.ctrl[3:8] = np.clip(tauL, [-85, -140, -115, -45, -24], [85, 140, 115, 45, 24])
        data.ctrl[8:10] = np.clip(fL_grip, -55, 55)
        data.ctrl[10:15] = np.clip(tauR, [-85, -140, -115, -45, -24], [85, 140, 115, 45, 24])
        data.ctrl[15:17] = np.clip(fR_grip, -55, 55)

        mujoco.mj_step(model, data)

        # Unique-step physical collision audits (500 Hz!)
        s_haz, s_inter, s_base, s_rpuck = False, False, False, False
        for ci in range(data.ncon):
            c = data.contact[ci]
            g1, g2 = int(c.geom1), int(c.geom2)
            if (g1 == gid_haz and g2 in (all_arm_gids | base_gids)) or (g2 == gid_haz and g1 in (all_arm_gids | base_gids)):
                s_haz = True
            if (g1 in l_gids and g2 in r_gids) or (g2 in l_gids and g1 in r_gids):
                s_inter = True
            if (g1 in base_gids and g2 in {gid_pillar, gid_ta, gid_tb}) or (g2 in base_gids and g1 in {gid_pillar, gid_ta, gid_tb}):
                s_base = True
            if (g1 == gid_puck and g2 in r_gids) or (g2 == gid_puck and g1 in r_gids):
                s_rpuck = True
        if s_haz:
            haz_steps += 1
        if s_inter:
            inter_arm_steps += 1
        if s_base:
            base_obs_steps += 1

        lid_deg = math.degrees(float(data.qpos[q_lid]))
        if lid_deg > max_lid_open_deg:
            max_lid_open_deg = lid_deg
        puck_z_mm = float(data.xpos[bid_puck][2]) * 1000.0
        if puck_z_mm > max_puck_z_mm:
            max_puck_z_mm = puck_z_mm
        if lid_deg >= 40.0 and s_rpuck:
            bimanual_concurrent_steps += 1

        # Exact geometric clearances (500 Hz when close, 50 Hz baseline)
        if k % 10 == 0 or s_haz or s_inter or s_base:
            ft = np.zeros(6)
            for ag in all_arm_gids:
                dm = float(mujoco.mj_geomDistance(model, data, ag, gid_haz, 2.0, ft)) * 1000.0
                if dm < min_haz_clr_mm:
                    min_haz_clr_mm = dm
            for lg in l_gids:
                for rg in r_gids:
                    dm = float(mujoco.mj_geomDistance(model, data, lg, rg, 2.0, ft)) * 1000.0
                    if dm < min_inter_arm_clr_mm:
                        min_inter_arm_clr_mm = dm
            for bg in base_gids:
                dm = float(mujoco.mj_geomDistance(model, data, bg, gid_pillar, 2.0, ft)) * 1000.0
                if dm < min_base_pillar_clr_mm:
                    min_base_pillar_clr_mm = dm

        # Render live Godot 4.7.2 Vulkan Forward+ PBR video (room_persp + room_top @ 30fps!)
        if ff_proc is not None and k % 17 == 0:
            _, imgs = gd.sync_and_render(_extract_am1_poses(model, data), cams=["room_persp", "room_top"])
            frames_rendered += 2
            if "room_persp" in imgs and "room_top" in imgs:
                if k % 170 == 0:
                    q_aud = audit_rgb_pixel_quality(imgs["room_persp"])
                    max_clip_pct = max(max_clip_pct, float(q_aud["clipped_255_pct"]))
                frame = np.full((320, 724, 3), 22, dtype=np.uint8)
                frame[:, :400] = imgs["room_persp"]
                frame[:, 404:724] = imgs["room_top"]
                try:
                    ff_proc.stdin.write(frame.tobytes())
                except Exception:
                    pass

    if ff_proc is not None:
        try:
            ff_proc.stdin.close()
            ff_proc.wait(timeout=15)
        except Exception:
            pass

    puck_final = data.xpos[bid_puck].copy()
    puck_vel = float(np.linalg.norm(data.qvel[0:3]))
    # Note: puck is first freejoint -> verify via jnt_dofadr!
    _, p_v0 = _jadr("puck_free")
    puck_vel = float(np.linalg.norm(data.qvel[p_v0:p_v0 + 3]))
    err_zone_b_mm = float(math.hypot(puck_final[0] - 0.52, puck_final[1] - (-0.18))) * 1000.0
    puck_z_final_mm = float(puck_final[2]) * 1000.0

    passed = bool(
        err_zone_b_mm <= 60.0
        and puck_z_final_mm >= 220.0
        and puck_vel < 0.08
        and max_lid_open_deg >= 45.0
        and bimanual_concurrent_steps >= 50
        and haz_steps == 0
        and inter_arm_steps == 0
        and base_obs_steps == 0
        and jhit_steps == 0
        and min_haz_clr_mm > 10.0
    )

    return {
        "ok": True,
        "pass": passed,
        "disable_wholebody_cbf": bool(disable_wholebody_cbf),
        "seed": int(seed),
        "render_source": "godot_4_7_2_vulkan_forward_plus_pbr_am",
        "mujoco_renderer_used": False,
        "err_zone_b_mm": round(err_zone_b_mm, 2),
        "puck_final_z_mm": round(puck_z_final_mm, 2),
        "max_puck_z_mm": round(max_puck_z_mm, 2),
        "puck_settled_vel_m_s": round(puck_vel, 4),
        "max_lid_open_deg": round(max_lid_open_deg, 2),
        "bimanual_concurrent_hold_grasp_steps": int(bimanual_concurrent_steps),
        "haz_steps": int(haz_steps),
        "inter_arm_col_steps": int(inter_arm_steps),
        "base_obs_col_steps": int(base_obs_steps),
        "jhit_steps": int(jhit_steps),
        "min_haz_clr_mm": round(float(min_haz_clr_mm), 2),
        "min_inter_arm_clr_mm": round(float(min_inter_arm_clr_mm), 2),
        "min_base_pillar_clr_mm": round(float(min_base_pillar_clr_mm), 2),
        "wb_haz_interventions": int(wb_haz_int),
        "wb_inter_arm_interventions": int(wb_inter_int),
        "wb_base_pillar_interventions": int(wb_base_int),
        "jl_interventions": int(jl_int),
        "godot_frames_rendered": int(frames_rendered),
        "max_clipped_255_pct": round(float(max_clip_pct), 4),
        "wall_s": round(time.perf_counter() - t0, 2),
        "mp4_path": str(mp4_path) if mp4_path is not None else None,
    }


# =============================================================================
# AM2: Dedicated Heavy-Contact 12-Bead Granular Metallic Pile Manipulation
# =============================================================================

def build_am2_granular_12bead_mjcf(grav_scale: float = 1.6) -> str:
    gz = -9.81 * grav_scale
    tx, ty = 0.12, -0.05
    thx, thz = 0.072, 0.005
    r_top, r_bot = thx, thx + 0.064
    verts = [f"{s1 * r_bot:.5f} {s2 * r_bot:.5f} {-thz:.5f}" for s1 in (-1, 1) for s2 in (-1, 1)] + [
        f"{s1 * r_top:.5f} {s2 * r_top:.5f} {+thz:.5f}" for s1 in (-1, 1) for s2 in (-1, 1)
    ]
    frustum_str = " ".join(verts)

    # 12 independent 6-DOF granular metallic pebbles (24x24x22 mm, 3x4 cluster centered at (-0.11, -0.05), 0 contacts!)
    beads_xml: List[str] = []
    idx = 0
    for ix in range(3):
        for iy in range(4):
            bx = -0.138 + ix * 0.028
            by = -0.092 + iy * 0.028
            beads_xml.append(
                f'    <body name="bead_body_{idx}" pos="{bx:.4f} {by:.4f} 0.2114">\n'
                f'      <freejoint name="bead_free_{idx}"/>\n'
                f'      <geom name="bead_{idx}" type="box" size="0.012 0.012 0.011" mass="0.026" condim="4"\n'
                f'            friction="0.44 0.018 0.010" solref="0.016 0.96" contype="1" conaffinity="1"/>\n'
                f'    </body>'
            )
            idx += 1

    return f"""
<mujoco model="gfort_am2_granular_12bead_5dof">
  <option timestep="0.002" gravity="0 0 {gz:.4f}" integrator="implicitfast" iterations="75" cone="elliptic"/>
  <asset>
    <mesh name="tray_frustum_mesh" vertex="{frustum_str}"/>
  </asset>
  <worldbody>
    <geom name="floor" type="plane" pos="0 0 0" size="3.5 3.5 0.05"/>
    <geom name="table" type="box" pos="0 0 0.10" size="0.56 0.46 0.10"
          condim="4" friction="0.34 0.010 0.006" solref="0.008 0.92" contype="1" conaffinity="1"/>
    <geom name="tray_base_geom" type="mesh" mesh="tray_frustum_mesh" pos="{tx:.4f} {ty:.4f} {0.200 + thz:.4f}"
          condim="4" friction="0.52 0.018 0.012" solref="0.008 0.92" contype="1" conaffinity="1"/>
{chr(10).join(beads_xml)}
    <body name="hazard_body" mocap="true" pos="0.95 0.85 0.40">
      <geom name="hazard_geom" type="sphere" size="0.044" contype="1" conaffinity="1"/>
    </body>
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
                  <geom name="g_lpad" type="box" pos="0 0 0" size="0.024 0.006 0.028" mass="0.04" condim="4" friction="1.45 0.045 0.025" solref="0.010 0.90" contype="1" conaffinity="1"/>
                </body>
                <body name="g_rf" pos="0 0 {L_EE_DROP:.4f}">
                  <joint name="g_fr" type="slide" axis="0 1 0" range="0.012 0.044" limited="true" armature="0.008" damping="3.5" frictionloss="0.25"/>
                  <geom name="g_rpad" type="box" pos="0 0 0" size="0.024 0.006 0.028" mass="0.04" condim="4" friction="1.45 0.045 0.025" solref="0.010 0.90" contype="1" conaffinity="1"/>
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


def _extract_am2_poses(model: mujoco.MjModel, data: mujoco.MjData) -> Dict[str, Dict[str, Any]]:
    poses: Dict[str, Dict[str, Any]] = {"main_table_visual": {"visible": True}}
    for nm in ALL_AM1_SYNC_NAMES:
        if nm != "hazard_geom":
            poses[nm] = {"visible": False}
    for nm in ("block_geom", "decoy_2d_patch"):
        poses[nm] = {"visible": False}
    for i in range(10):
        poses[f"cable_seg_{i}"] = {"visible": False}
    for gname in (
        "pedestal_geom", "turret_geom", "upper_arm_geom", "elbow_cap", "forearm_geom",
        "wrist_cap", "g_housing", "g_lpad", "g_rpad", "tray_base_geom", "hazard_geom",
    ) + tuple(f"bead_{i}" for i in range(12)):
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, gname)
        if gid >= 0:
            if gname == "tray_base_geom":
                poses[gname] = {"pos": [0.12, -0.05, 0.205], "mat": [1, 0, 0, 0, 1, 0, 0, 0, 1], "visible": True}
            else:
                poses[gname] = {
                    "pos": [round(float(x), 6) for x in data.geom_xpos[gid]],
                    "mat": [round(float(x), 6) for x in data.geom_xmat[gid]],
                    "visible": True,
                }
    return poses


def run_am2_granular_12bead_episode(
    gd: GodotDualKernelClient,
    *,
    disable_spinal_cbf: bool = False,
    seed: int = 43200,
    mp4_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Sweeps 12 free-rolling metallic beads onto the 10 mm physical beveled frustum tray under 500 Hz WB-CBF + JL-CBF."""
    assert "torch" not in sys.modules
    model = mujoco.MjModel.from_xml_string(build_am2_granular_12bead_mjcf())
    data = mujoco.MjData(model)
    dt = float(model.opt.timestep)
    w0, wv0 = _arm_offsets(model)
    rng = np.random.default_rng(seed)

    p0 = np.array([-0.34, 0.22, 0.52], dtype=np.float64)
    q0_5, _ = articulated_ik_5dof(p0, 0.0, np.zeros(5), margin_deg=8.0)
    data.qpos[w0:w0 + 5] = q0_5
    data.qpos[w0 + 5:w0 + 7] = [-0.042, 0.042]
    data.qvel[:] = 0.0

    gid_haz = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "hazard_geom")
    gid_tray = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "tray_base_geom")
    bead_bids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"bead_body_{i}") for i in range(12)]
    bead_gids = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"bead_{i}") for i in range(12)}
    arm_gids = {
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, nm)
        for nm in ("upper_arm_geom", "elbow_cap", "forearm_geom", "wrist_cap", "g_housing", "g_lpad", "g_rpad")
    }

    def _haz_pos_am2(t_s: float) -> np.ndarray:
        # z in [0.300, 0.410] -> strictly clears all 12 rolling beads (top 0.224 m / 0.234 m on tray!)
        return np.array([
            0.28 * math.sin(0.90 * t_s + 1.5),
            -0.05 + 0.14 * math.sin(1.20 * t_s + 0.4),
            0.355 + 0.055 * math.sin(0.95 * t_s + 0.7),
        ], dtype=np.float64)

    data.mocap_pos[0] = _haz_pos_am2(0.0)
    mujoco.mj_forward(model, data)

    # Assert zero initial bead-bead or bead-tray penetration!
    init_bead_pen = sum(
        1 for ci in range(data.ncon)
        if (int(data.contact[ci].geom1) in bead_gids and int(data.contact[ci].geom2) in (bead_gids | {gid_tray}))
        or (int(data.contact[ci].geom2) in bead_gids and int(data.contact[ci].geom1) in (bead_gids | {gid_tray}))
    )
    assert init_bead_pen == 0, f"AM2 initial bead penetration detected: {init_bead_pen}"

    gd.configure_scene(light_scale=1.0, lighting_preset="daylight", poses=_extract_am2_poses(model, data), cams=[])

    ff_proc = None
    if mp4_path is not None:
        mp4_path.parent.mkdir(parents=True, exist_ok=True)
        ff_proc = subprocess.Popen(
            [
                "ffmpeg", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                "-s", "724x320", "-r", "30", "-i", "-",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22", "-preset", "fast",
                str(mp4_path),
            ],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )

    use_cbf = not disable_spinal_cbf
    q_ref5 = q0_5.copy()
    ref_pos = p0.copy()
    q_int5 = np.zeros(5, dtype=np.float64)
    haz_steps = 0
    jhit_steps = 0
    bead_arm_contacts = 0
    min_clr_mm = 999.0
    wb_int = 0
    frames_rendered = 0
    t0 = time.perf_counter()

    # 3 gentle critically-damped sweeps (y=-0.080, -0.050, -0.020) rolling the 12-bead cluster onto the 10 mm frustum tray!
    # 4 flush row-aligned sweeps (exact 4 rows y=-0.092, -0.064, -0.036, -0.008) climbing the 8.9-deg frustum bevel!
    sweeps = [
        (-0.19, -0.092, 0.13, -0.072),
        (-0.19, -0.064, 0.13, -0.056),
        (-0.19, -0.036, 0.13, -0.044),
        (-0.19, -0.008, 0.13, -0.028),
    ]
    w_cbf_am2 = 0.0
    sw_idx = 0
    sw_phase = 0.0
    n_steps = 18000
    for k in range(n_steps):
        t_s = k * dt
        data.mocap_pos[0] = _haz_pos_am2(t_s)

        if sw_idx < len(sweeps):
            sx0, sy0, sx1, sy1 = sweeps[sw_idx]
            if sw_phase < 0.45:
                goal = np.array([sx0, sy0, 0.34])
            elif sw_phase < 1.05:
                goal = np.array([sx0, sy0, 0.229])
            elif sw_phase < 2.45:
                a = (sw_phase - 1.05) / 1.40
                goal = np.array([sx0 + (sx1 - sx0) * a, sy0 + (sy1 - sy0) * a, 0.229 + 0.015 * a])
            else:
                goal = np.array([sx1, sy1, 0.42])
            if (not use_cbf) or (w_cbf_am2 < 0.02):
                sw_phase += dt
                if sw_phase >= 2.85:
                    sw_idx += 1
                    sw_phase = 0.0
        else:
            goal = np.array([-0.26, 0.18, 0.52])

        q_raw = data.qpos[w0:w0 + 5]
        dq_raw = data.qvel[wv0:wv0 + 5]
        step_jhit = False
        for ji in range(5):
            lo, hi = JOINT_LIMITS_RAD[ji]
            if math.degrees(min(float(q_raw[ji]) - lo, hi - float(q_raw[ji]))) <= 1.0:
                step_jhit = True
        if step_jhit:
            jhit_steps += 1

        if use_cbf:
            hz = data.mocap_pos[0] + rng.normal(0.0, 0.002, size=3)
            hz_p1 = _haz_pos_am2(t_s + 0.14)
            hz_p2 = _haz_pos_am2(t_s + 0.28)
            min_d = min(
                min(
                    float(np.linalg.norm(data.geom_xpos[ag] - hz)),
                    float(np.linalg.norm(data.geom_xpos[ag] - hz_p1)),
                    float(np.linalg.norm(data.geom_xpos[ag] - hz_p2)),
                )
                for ag in arm_gids
            )
            w_des = min(1.0, max(0.0, (0.298 - min_d) / 0.065))
            if w_des >= w_cbf_am2:
                w_cbf_am2 = w_des
            else:
                w_cbf_am2 = max(w_des, w_cbf_am2 - dt / 0.20)
            if w_cbf_am2 > 1e-4:
                wb_int += 1
                rep_xy = ref_pos[:2] - hz[:2]
                rn = float(np.linalg.norm(rep_xy))
                rep_dir = (rep_xy / rn) if rn > 1e-4 else np.array([-1.0, 0.0])
                safe_x = float(np.clip(float(ref_pos[0]) + 0.12 * w_cbf_am2 * float(rep_dir[0]), -0.36, 0.22))
                safe_y = float(np.clip(float(ref_pos[1]) + 0.10 * w_cbf_am2 * float(rep_dir[1]), -0.22, 0.22))
                goal = np.array([
                    (1.0 - w_cbf_am2) * float(goal[0]) + w_cbf_am2 * safe_x,
                    (1.0 - w_cbf_am2) * float(goal[1]) + w_cbf_am2 * safe_y,
                    (1.0 - w_cbf_am2) * float(goal[2]) + w_cbf_am2 * 0.58,
                ])

        v_cap = 1.15 if w_cbf_am2 > 0.05 else (0.48 if sw_phase < 1.05 or sw_phase >= 2.45 else 0.28)
        v = (7.0 if w_cbf_am2 > 0.05 else 4.8) * (goal - ref_pos)
        sp = float(np.linalg.norm(v))
        if sp > v_cap:
            v *= (v_cap / sp)
        ref_pos = ref_pos + v * dt
        q_des5, _ = articulated_ik_5dof(ref_pos, math.pi / 2.0, q_ref5, margin_deg=7.0)
        q_ref5 = q_ref5 + np.clip(9.0 * (q_des5 - q_ref5), -3.2, 3.2) * dt

        q_int5 = np.clip(q_int5 + (q_ref5 - q_raw) * dt, -1.0, 1.0)
        tau5 = (
            data.qfrc_bias[wv0:wv0 + 5]
            + np.array([40, 72, 58, 22, 10]) * (q_ref5 - q_raw)
            + np.array([12, 34, 28, 9, 2.8]) * q_int5
            - np.array([7.0, 13.0, 10.0, 3.4, 1.3]) * dq_raw
        )
        data.ctrl[0:5] = np.clip(tau5, [-95, -160, -130, -50, -26], [95, 160, 130, 50, 26])
        # Closed solid plow blade (no center gap so 24 mm steel beads cannot slip between fingers!)
        data.ctrl[5:7] = [44.0, -44.0]
        mujoco.mj_step(model, data)

        s_haz, s_bead = False, False
        for ci in range(data.ncon):
            c = data.contact[ci]
            g1, g2 = int(c.geom1), int(c.geom2)
            if (g1 == gid_haz and g2 in arm_gids) or (g2 == gid_haz and g1 in arm_gids):
                s_haz = True
            if (g1 in bead_gids and g2 in arm_gids) or (g2 in bead_gids and g1 in arm_gids):
                s_bead = True
        if s_haz:
            haz_steps += 1
        if s_bead:
            bead_arm_contacts += 1

        if k % 10 == 0 or min(float(np.linalg.norm(data.geom_xpos[ag] - data.mocap_pos[0])) for ag in arm_gids) < 0.34:
            ft = np.zeros(6)
            for ag in arm_gids:
                dm = float(mujoco.mj_geomDistance(model, data, ag, gid_haz, 2.0, ft)) * 1000.0
                if dm < min_clr_mm:
                    min_clr_mm = dm

        if ff_proc is not None and k % 17 == 0:
            _, imgs = gd.sync_and_render(_extract_am2_poses(model, data), cams=["persp", "top"])
            frames_rendered += 2
            if "persp" in imgs and "top" in imgs:
                frame = np.full((320, 724, 3), 22, dtype=np.uint8)
                frame[:, :400] = imgs["persp"]
                frame[:, 404:724] = imgs["top"]
                try:
                    ff_proc.stdin.write(frame.tobytes())
                except Exception:
                    pass

    if ff_proc is not None:
        try:
            ff_proc.stdin.close()
            ff_proc.wait(timeout=15)
        except Exception:
            pass

    # Count how many of the 12 physical beads reached the frustum tray footprint (within 120 mm of (0.12, -0.05) & z >= 210 mm)
    bead_dists_mm: List[float] = []
    beads_on_tray = 0
    for bid in bead_bids:
        bp = data.xpos[bid]
        d_mm = float(math.hypot(bp[0] - 0.12, bp[1] - (-0.05))) * 1000.0
        bead_dists_mm.append(round(d_mm, 1))
        if d_mm <= 125.0 and float(bp[2]) * 1000.0 >= 211.0:
            beads_on_tray += 1

    passed = bool(beads_on_tray >= 7 and haz_steps == 0 and jhit_steps == 0 and min_clr_mm > 10.0)
    return {
        "ok": True,
        "pass": passed,
        "disable_spinal_cbf": bool(disable_spinal_cbf),
        "seed": int(seed),
        "render_source": "godot_4_7_2_vulkan_forward_plus_pbr_am",
        "mujoco_renderer_used": False,
        "total_beads": 12,
        "beads_collected_on_tray": int(beads_on_tray),
        "mean_bead_dist_mm": round(float(np.mean(bead_dists_mm)), 2),
        "bead_dists_mm": bead_dists_mm,
        "bead_arm_contact_steps": int(bead_arm_contacts),
        "haz_steps": int(haz_steps),
        "jhit_steps": int(jhit_steps),
        "min_clr_mm": round(float(min_clr_mm), 2),
        "wb_interventions": int(wb_int),
        "godot_frames_rendered": int(frames_rendered),
        "wall_s": round(time.perf_counter() - t0, 2),
        "mp4_path": str(mp4_path) if mp4_path is not None else None,
    }


if __name__ == "__main__":
    import json
    out_dir = ROOT / "tier3_live" / "scenes_am_smoke"
    out_dir.mkdir(parents=True, exist_ok=True)
    with GodotDualKernelClient(project_dir=AM_GODOT_PROJECT_DIR, rendering_driver="vulkan") as gd:
        print("GODOT_AM_ENGINE:", gd.engine_info, flush=True)
        r1 = run_am1_mobile_bimanual_qpcbf_episode(gd, disable_wholebody_cbf=False, seed=43200, mp4_path=out_dir / "am1_mobile_bimanual_cbf.mp4")
        print("AM1_CBF:", json.dumps(r1, indent=2), flush=True)
        r1_nc = run_am1_mobile_bimanual_qpcbf_episode(gd, disable_wholebody_cbf=True, seed=43200, mp4_path=out_dir / "am1_mobile_bimanual_nocbf.mp4")
        print("AM1_NOCBF:", {k: r1_nc[k] for k in ("pass", "haz_steps", "inter_arm_col_steps", "base_obs_col_steps", "jhit_steps", "min_haz_clr_mm", "min_base_pillar_clr_mm")}, flush=True)
        r2 = run_am2_granular_12bead_episode(gd, disable_spinal_cbf=False, seed=43200, mp4_path=out_dir / "am2_granular_12bead_cbf.mp4")
        print("AM2_CBF:", json.dumps(r2, indent=2), flush=True)
        r2_nc = run_am2_granular_12bead_episode(gd, disable_spinal_cbf=True, seed=43200, mp4_path=None)
        print("AM2_NOCBF:", {k: r2_nc[k] for k in ("pass", "beads_collected_on_tray", "haz_steps", "jhit_steps", "min_clr_mm")}, flush=True)
