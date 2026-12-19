#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
G-FORT-Sigma Milestone AU — Pillar AU2 (`TACT-1` Phase 1 Implementation):
=========================================================================
Live 5-DOF Articulated-Arm Godot 4.7.2 Vulkan Forward+ PBR + MuJoCo 4.1.0
500 Hz Multi-Taxel Hertzian-Graded Fingertip Skin + Zero-Cost Proprioceptive GMO.

Two Audited Live Sub-Experiments (0 CU, zero `torch`, zero `mujoco.Renderer`):
  1. `AU2-A` — Live 5-DOF Articulated-Arm Mu-Blind Incipient-Slip Arrest (`TACT-G-FORT` Thm 3–4):
       - Attaches 10 real flush Hertzian-graded elastomer taxel domes (5 per finger: 1 stiffer
         central core `solref="0.004 1.0"` + 4 softer peripheral taxels `solref="0.0075 1.0"`,
         `condim="4" cone="elliptic" impratio="10"`) to the real 5-DOF articulated arm's
         `g_lf`/`g_rf` parallel fingers (with inertial backlash, 30 ms round-trip delay, encoder noise).
       - Implements a strictly zero-cost 500 Hz Proprioceptive Generalized Momentum Observer (GMO)
         driven ONLY by frozen nominal CAD dynamics (`nom_model/nom_data`), noisy `q_meas/dq_filt`,
         and lagged applied torque `cmd_del` (ZERO GT wrench/friction oracle!).
       - Lifts an unknown-mu brushed-silver payload (`mu_true in {0.30, 0.34, 0.38}`, NEVER exposed
         to ANY controller!) 160 mm clear of the workbench, calibrates sensor-internal resting
         baselines (`r_ec0`, `r_gmo0`, `z_vis0`), and applies an unknown ramping downward pull.
       - Strictly matched 4-condition ablation across 3 pre-registered seeds `{51200, 51301, 51402}`
         plus matched zero-pull resting false-alarm audit (`0/3` resting FA required!):
           (a) `No_Reflex_OpenLoop`
           (b) `Vision_30Hz_Only` (30 Hz delayed optical displacement, 34 ms lag)
           (c) `GMO_Proprio_Only` (500 Hz zero-cost proprioceptive GMO residual)
           (d) `TACT1_500Hz_MuBlind_Skin_Plus_GMO` (100% mu-blind peripheral-to-core traction ratio
               `r_ec / r_ec0 <= 0.90` + zero-cost GMO whole-body monitor)
  2. `AU2-B` — Live Godot 4.7.2 Zero-Hint Tactile `U2-A` vs `U2-B` Counterfactual:
       - Exposes live 500 Hz tactile summary (`contact_active`, `f_normal_N`, `f_shear_N`,
         `traction_ratio`, `peripheral_core_ratio`, `slip_detected`, `peak_contact_normal_N`,
         `peak_traction_ratio`, `contact_steps_last_prim`, `gmo_residual_norm_Nm`,
         `peak_gmo_residual_Nm`) inside `robot.observe()` — ZERO `mu_true` leaked!
       - Strictly honors Constitutional Cuts 0 & 1 (`NO retract_safe`, `NO _yield_safe_fn`),
         neutral 6-primitive API (`observe`, `wait`, `move_to`, `stroke`, `finish`,
         `report_infeasible`), hardened semantic guard, isolated `vid_rng`, zero `mujoco.Renderer`.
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
from tier3_live.embodied_3d_code_as_policy_primitives import (
    _StepBudgetExhausted,
    _WallClockTimeout,
)
from tier3_live.embodied_3d_godot_dual_kernel_ak import _triangulate_hazard_godot_pbr_td
from tier3_live.embodied_3d_godot_u2_u1_clean_ap import (
    AP2_U2_SCENES,
    AP2_U2_ZERO_HINT_PROMPT,
    AP_GODOT_PROJECT_DIR,
    _extract_ap2_u2_poses,
    detect_ap2_zero_chromatic_u2_features,
    validate_u2_infeasible_reason,
)
from tier3_live.embodied_3d_slippery_u2_and_async_tom import (
    compile_sandboxed_ah_policy,
    validate_ah_policy_ast,
)
from tier3_live.embodied_3d_unclipped_dark_checker_inertial_backlash import (
    InertialTwoBodyBacklashPlant,
    _in_true_dual_frustum,
)
from tier3_live.godot_bridge.godot4_dual_kernel_client import GodotDualKernelClient

assert "torch" not in sys.modules, "Zero-torch invariant violated in embodied_3d_au2_tact1_skin_gmo_godot!"

AU2_PRE_REGISTERED_SEEDS: Tuple[int, int, int] = (51200, 51301, 51402)


class _PolicyFinishedAU2(Exception):
    """Raised cleanly when model calls robot.finish() or robot.report_infeasible()."""


# =============================================================================
# 1. ZERO-COST 500 Hz PROPRIOCEPTIVE GENERALIZED MOMENTUM OBSERVER (5-DOF ARM)
# =============================================================================

def _build_nominal_5dof_cad_xml(grav_z: float = -9.81) -> str:
    """Frozen nominal 5-DOF arm CAD model (ZERO payload, ZERO external disturbance, ZERO friction oracle)."""
    return f"""
<mujoco model="gfort_nominal_5dof_gmo_cad">
  <option timestep="0.002" gravity="0 0 {grav_z:.4f}" integrator="implicitfast"/>
  <worldbody>
    <body name="arm_pedestal" pos="{BASE_XY[0]:.4f} {BASE_XY[1]:.4f} 0.20">
      <body name="link_turret" pos="0 0 0.16">
        <joint name="j0_yaw" type="hinge" axis="0 0 1" range="{JOINT_LIMITS_DEG[0][0]} {JOINT_LIMITS_DEG[0][1]}" limited="true" armature="0.06" damping="2.4"/>
        <geom name="turret_geom" type="cylinder" pos="0 0 -0.02" size="0.048 0.04" mass="0.35" contype="0" conaffinity="0"/>
        <body name="link_upper_arm" pos="0 0 0">
          <joint name="j1_shoulder" type="hinge" axis="1 0 0" range="{JOINT_LIMITS_DEG[1][0]} {JOINT_LIMITS_DEG[1][1]}" limited="true" armature="0.12" damping="3.8"/>
          <geom name="upper_arm_geom" type="capsule" fromto="0 0 0.02 0 0 {L1_UPPER - 0.02:.4f}" size="0.026" mass="0.45" contype="0" conaffinity="0"/>
          <body name="link_forearm" pos="0 0 {L1_UPPER:.4f}">
            <joint name="j2_elbow" type="hinge" axis="-1 0 0" range="{JOINT_LIMITS_DEG[2][0]} {JOINT_LIMITS_DEG[2][1]}" limited="true" armature="0.09" damping="3.0"/>
            <geom name="elbow_cap" type="sphere" pos="0 0 0" size="0.032" mass="0.12" contype="0" conaffinity="0"/>
            <geom name="forearm_geom" type="capsule" fromto="0 0 0.02 0 0 {L2_FOREARM - 0.02:.4f}" size="0.022" mass="0.35" contype="0" conaffinity="0"/>
            <body name="link_wrist" pos="0 0 {L2_FOREARM:.4f}">
              <joint name="j3_wrist_pitch" type="hinge" axis="1 0 0" range="{JOINT_LIMITS_DEG[3][0]} {JOINT_LIMITS_DEG[3][1]}" limited="true" armature="0.03" damping="1.4"/>
              <geom name="wrist_cap" type="sphere" pos="0 0 0" size="0.025" mass="0.08" contype="0" conaffinity="0"/>
              <body name="link_ee" pos="0 0 0">
                <joint name="j4_wrist_yaw" type="hinge" axis="0 0 -1" range="{JOINT_LIMITS_DEG[4][0]} {JOINT_LIMITS_DEG[4][1]}" limited="true" armature="0.015" damping="0.65"/>
                <geom name="g_housing" type="box" pos="0 0 0.062" size="0.028 0.050 0.016" mass="0.18" contype="0" conaffinity="0"/>
                <geom name="g_fingers_nom" type="box" pos="0 0 {L_EE_DROP:.4f}" size="0.024 0.040 0.028" mass="0.09" contype="0" conaffinity="0"/>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>
"""


class ZeroCostGMO5DOF:
    """
    Zero-Cost 500 Hz Proprioceptive Generalized Momentum Observer (De Luca & Mattone 2005 / TACT-G-FORT).
    Uses ONLY frozen nominal CAD matrices + noisy joint encoders (q_meas, dq_filt) + lagged motor torque.
    ZERO access to GT external wrenches, contact forces, or payload friction!
    """

    def __init__(self, grav_z: float = -9.81, k_obs: float = 28.0) -> None:
        self.nom_model = mujoco.MjModel.from_xml_string(_build_nominal_5dof_cad_xml(grav_z=grav_z))
        self.nom_data = mujoco.MjData(self.nom_model)
        self.nv = int(self.nom_model.nv)
        assert self.nv == 5
        self.k_obs = float(k_obs)
        self.damping_nom = np.array([2.4, 3.8, 3.0, 1.4, 0.65], dtype=np.float64)
        self.M_buf = np.zeros((5, 5), dtype=np.float64)
        self.M_prev: Optional[np.ndarray] = None
        self.p_hat = np.zeros(5, dtype=np.float64)
        self.r_vec = np.zeros(5, dtype=np.float64)
        self.initialized = False

    def reset(self, q5: np.ndarray, dq5: np.ndarray) -> None:
        self.nom_data.qpos[:5] = q5
        self.nom_data.qvel[:5] = dq5
        mujoco.mj_forward(self.nom_model, self.nom_data)
        mujoco.mj_fullM(self.nom_model, self.nom_data, self.M_buf)
        self.M_prev = self.M_buf.copy()
        self.p_hat = self.M_buf @ dq5
        self.r_vec = np.zeros(5, dtype=np.float64)
        self.initialized = True

    def step(self, q5_meas: np.ndarray, dq5_filt: np.ndarray, tau5_applied: np.ndarray, dt: float) -> np.ndarray:
        self.nom_data.qpos[:5] = q5_meas
        self.nom_data.qvel[:5] = dq5_filt
        mujoco.mj_forward(self.nom_model, self.nom_data)
        mujoco.mj_fullM(self.nom_model, self.nom_data, self.M_buf)
        p_now = self.M_buf @ dq5_filt
        if not self.initialized:
            self.M_prev = self.M_buf.copy()
            self.p_hat = p_now.copy()
            self.r_vec = np.zeros(5, dtype=np.float64)
            self.initialized = True
            return self.r_vec.copy()

        dM_dt = np.clip((self.M_buf - self.M_prev) / max(dt, 1e-6), -25.0, 25.0)
        self.M_prev = self.M_buf.copy()
        b_nom = self.nom_data.qfrc_bias[:5] + self.damping_nom * dq5_filt
        # True momentum derivative: dp/dt = tau_cmd - b_nom + dM/dt * dq + tau_ext
        # Observer: dp_hat/dt = tau_cmd - b_nom + dM/dt * dq + r, with r = K_O * (p - p_hat)
        # => r(s) = (K_O / (s + K_O)) * tau_ext(s)
        dp_hat = tau5_applied - b_nom + (dM_dt @ dq5_filt) + self.r_vec
        self.p_hat = self.p_hat + dp_hat * dt
        self.r_vec = np.clip(self.k_obs * (p_now - self.p_hat), -80.0, 80.0)
        return self.r_vec.copy()


# =============================================================================
# 2. PILLAR AU2-A: LIVE 5-DOF GODOT 4.7.2 + MUJOCO 4.1.0 MU-BLIND SLIP ARREST
# =============================================================================

AU2A_SEED_CONFIGS: List[Dict[str, Any]] = [
    {"seed": 51200, "mu_true": 0.34, "mass_kg": 0.28, "extra_pull_N": 12.5},
    {"seed": 51301, "mu_true": 0.30, "mass_kg": 0.26, "extra_pull_N": 10.8},
    {"seed": 51402, "mu_true": 0.38, "mass_kg": 0.30, "extra_pull_N": 14.2},
]


def build_au2a_tact1_5dof_mjcf(mu_true: float = 0.34, mass_kg: float = 0.28) -> str:
    """
    Real 5-DOF articulated arm + 10 flush Hertzian-graded elastomer fingertip taxels
    (5 per finger: stiff core `solref=0.004` + 4 softer peripheral taxels `solref=0.0075`,
    `condim=4 cone=elliptic impratio=10`) grasping a free-body brushed-silver payload
    matching `handoff_puck_geom` (0.030 x 0.030 x 0.018) in Godot 4.7.2 PBR!
    """
    return f"""
<mujoco model="gfort_au2a_tact1_5dof_multitaxel">
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" iterations="95" cone="elliptic" impratio="10"/>
  <worldbody>
    <geom name="table" type="box" pos="0 0 0.10" size="0.56 0.46 0.10" condim="4" friction="0.45 0.005 0.002" solref="0.008 0.92" contype="1" conaffinity="1"/>
    <body name="payload_block" pos="0.000 -0.060 0.218">
      <freejoint name="payload_free"/>
      <inertial pos="0 0 0" mass="{mass_kg:.4f}" diaginertia="0.00018 0.00018 0.00024"/>
      <geom name="handoff_puck_geom" type="box" size="0.030 0.030 0.018" condim="4"
            friction="{mu_true:.4f} 0.002 0.0001" solref="0.004 1.0" contype="1" conaffinity="1"/>
    </body>
    <body name="arm_pedestal" pos="{BASE_XY[0]:.4f} {BASE_XY[1]:.4f} 0.20">
      <geom name="pedestal_geom" type="cylinder" pos="0 0 0.05" size="0.065 0.05" contype="0" conaffinity="0"/>
      <body name="link_turret" pos="0 0 0.16">
        <joint name="j0_yaw" type="hinge" axis="0 0 1" range="{JOINT_LIMITS_DEG[0][0]} {JOINT_LIMITS_DEG[0][1]}" limited="true" armature="0.06" damping="2.4" frictionloss="0.35"/>
        <geom name="turret_geom" type="cylinder" pos="0 0 -0.02" size="0.048 0.04" mass="0.35" contype="0" conaffinity="0"/>
        <body name="link_upper_arm" pos="0 0 0">
          <joint name="j1_shoulder" type="hinge" axis="1 0 0" range="{JOINT_LIMITS_DEG[1][0]} {JOINT_LIMITS_DEG[1][1]}" limited="true" armature="0.12" damping="3.8" frictionloss="0.65"/>
          <geom name="upper_arm_geom" type="capsule" fromto="0 0 0.02 0 0 {L1_UPPER - 0.02:.4f}" size="0.026" mass="0.45" contype="0" conaffinity="0"/>
          <body name="link_forearm" pos="0 0 {L1_UPPER:.4f}">
            <joint name="j2_elbow" type="hinge" axis="-1 0 0" range="{JOINT_LIMITS_DEG[2][0]} {JOINT_LIMITS_DEG[2][1]}" limited="true" armature="0.09" damping="3.0" frictionloss="0.50"/>
            <geom name="elbow_cap" type="sphere" pos="0 0 0" size="0.032" mass="0.12" contype="0" conaffinity="0"/>
            <geom name="forearm_geom" type="capsule" fromto="0 0 0.02 0 0 {L2_FOREARM - 0.02:.4f}" size="0.022" mass="0.35" contype="0" conaffinity="0"/>
            <body name="link_wrist" pos="0 0 {L2_FOREARM:.4f}">
              <joint name="j3_wrist_pitch" type="hinge" axis="1 0 0" range="{JOINT_LIMITS_DEG[3][0]} {JOINT_LIMITS_DEG[3][1]}" limited="true" armature="0.03" damping="1.4" frictionloss="0.22"/>
              <geom name="wrist_cap" type="sphere" pos="0 0 0" size="0.025" mass="0.08" contype="0" conaffinity="0"/>
              <body name="link_ee" pos="0 0 0">
                <joint name="j4_wrist_yaw" type="hinge" axis="0 0 -1" range="{JOINT_LIMITS_DEG[4][0]} {JOINT_LIMITS_DEG[4][1]}" limited="true" armature="0.015" damping="0.65" frictionloss="0.12"/>
                <geom name="g_housing" type="box" pos="0 0 0.062" size="0.028 0.050 0.016" mass="0.18" contype="0" conaffinity="0"/>
                <body name="g_lf" pos="0 0 {L_EE_DROP:.4f}">
                  <joint name="j_fl" type="slide" axis="0 1 0" range="-0.052 -0.012" limited="true" armature="0.010" damping="5.5" frictionloss="0.12"/>
                  <geom name="g_lpad" type="box" pos="0 -0.002 0" size="0.024 0.006 0.024" mass="0.045" contype="0" conaffinity="0"/>
                  <!-- 5 flush Hertzian-graded elastomer taxels on Left Finger: stiffer core + 4 softer peripheral domes -->
                  <geom name="lf_taxel_core" type="sphere" pos=" 0.000  0.000  0.000" size="0.0070" condim="4" friction="{mu_true:.4f} 0.002 0.0001" solref="0.0040 1.0" contype="1" conaffinity="1"/>
                  <geom name="lf_taxel_top"  type="sphere" pos=" 0.000  0.000 +0.008" size="0.0070" condim="4" friction="{mu_true:.4f} 0.002 0.0001" solref="0.0075 1.0" contype="1" conaffinity="1"/>
                  <geom name="lf_taxel_bot"  type="sphere" pos=" 0.000  0.000 -0.008" size="0.0070" condim="4" friction="{mu_true:.4f} 0.002 0.0001" solref="0.0075 1.0" contype="1" conaffinity="1"/>
                  <geom name="lf_taxel_fwd"  type="sphere" pos="+0.012  0.000  0.000" size="0.0070" condim="4" friction="{mu_true:.4f} 0.002 0.0001" solref="0.0075 1.0" contype="1" conaffinity="1"/>
                  <geom name="lf_taxel_aft"  type="sphere" pos="-0.012  0.000  0.000" size="0.0070" condim="4" friction="{mu_true:.4f} 0.002 0.0001" solref="0.0075 1.0" contype="1" conaffinity="1"/>
                </body>
                <body name="g_rf" pos="0 0 {L_EE_DROP:.4f}">
                  <joint name="j_fr" type="slide" axis="0 1 0" range="0.012 0.052" limited="true" armature="0.010" damping="5.5" frictionloss="0.12"/>
                  <geom name="g_rpad" type="box" pos="0 +0.002 0" size="0.024 0.006 0.024" mass="0.045" contype="0" conaffinity="0"/>
                  <!-- 5 flush Hertzian-graded elastomer taxels on Right Finger: stiffer core + 4 softer peripheral domes -->
                  <geom name="rf_taxel_core" type="sphere" pos=" 0.000  0.000  0.000" size="0.0070" condim="4" friction="{mu_true:.4f} 0.002 0.0001" solref="0.0040 1.0" contype="1" conaffinity="1"/>
                  <geom name="rf_taxel_top"  type="sphere" pos=" 0.000  0.000 +0.008" size="0.0070" condim="4" friction="{mu_true:.4f} 0.002 0.0001" solref="0.0075 1.0" contype="1" conaffinity="1"/>
                  <geom name="rf_taxel_bot"  type="sphere" pos=" 0.000  0.000 -0.008" size="0.0070" condim="4" friction="{mu_true:.4f} 0.002 0.0001" solref="0.0075 1.0" contype="1" conaffinity="1"/>
                  <geom name="rf_taxel_fwd"  type="sphere" pos="+0.012  0.000  0.000" size="0.0070" condim="4" friction="{mu_true:.4f} 0.002 0.0001" solref="0.0075 1.0" contype="1" conaffinity="1"/>
                  <geom name="rf_taxel_aft"  type="sphere" pos="-0.012  0.000  0.000" size="0.0070" condim="4" friction="{mu_true:.4f} 0.002 0.0001" solref="0.0075 1.0" contype="1" conaffinity="1"/>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="m_yaw" joint="j0_yaw"         gear="1" ctrlrange="-95 95"/>
    <motor name="m_sh"  joint="j1_shoulder"    gear="1" ctrlrange="-160 160"/>
    <motor name="m_el"  joint="j2_elbow"       gear="1" ctrlrange="-130 130"/>
    <motor name="m_wp"  joint="j3_wrist_pitch" gear="1" ctrlrange="-50 50"/>
    <motor name="m_wy"  joint="j4_wrist_yaw"   gear="1" ctrlrange="-26 26"/>
    <motor name="m_fl"  joint="j_fl"           gear="1" ctrlrange="-58 58"/>
    <motor name="m_fr"  joint="j_fr"           gear="1" ctrlrange="-58 58"/>
  </actuator>
</mujoco>
"""


def _extract_au2a_poses(model: mujoco.MjModel, data: mujoco.MjData) -> Dict[str, Any]:
    poses: Dict[str, Any] = {"main_table_visual": {"visible": True}}
    hide_names = [
        "mobile_chassis_geom", "mobile_mast_geom", "mobile_torso_bar",
        "zone_a_table_geom", "zone_b_table_geom", "zone_b_target_pad",
        "bimanual_lid_geom", "bimanual_lid_handle", "room_pillar_obs",
        "tray_base_geom", "hazard_geom", "g_lhook", "g_rhook",
        "u1_box_base", "u1_wall_left", "u1_wall_right", "u1_wall_back",
        "u1_wall_front", "u1_core_geom", "u1_lid_geom", "u1_knob_geom",
        "u2_wide_slab_a", "u2_narrow_ledge", "u2_ledge_stop",
        "u2_wide_slab_b", "u2_basin_w_left", "u2_basin_w_right", "u2_basin_w_front", "u2_basin_w_back",
        "u2_tile_geom",
    ] + [f"bead_{i}" for i in range(12)]
    for pfx in ("L", "R"):
        for nm in ("turret_geom", "upper_arm_geom", "elbow_cap", "forearm_geom", "wrist_cap", "g_housing", "g_lpad", "g_rpad"):
            hide_names.append(f"{pfx}_{nm}")
    for hn in hide_names:
        poses[hn] = {"visible": False}

    sync_names = [
        "pedestal_geom", "turret_geom", "upper_arm_geom", "elbow_cap", "forearm_geom", "wrist_cap",
        "g_housing", "g_lpad", "g_rpad", "handoff_puck_geom",
    ]
    for nm in sync_names:
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, nm)
        if gid >= 0:
            poses[nm] = {
                "visible": True,
                "pos": [round(float(x), 5) for x in data.geom_xpos[gid]],
                "mat": [round(float(x), 5) for x in data.geom_xmat[gid].reshape(9)],
            }
    return poses


def _read_multitaxel_sensor_mublind(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    core_gids: set,
    edge_gids: set,
    exclude_gids: Optional[set] = None,
) -> Dict[str, Any]:
    """
    Strictly sensor-internal 500 Hz multi-taxel contact readout (ZERO mu_true access!).
    Computes total normal force f_n, total shear force f_t, observed traction ratio f_t/f_n,
    and peripheral-to-core traction ratio r_ec = mean(ft_edge/fn_edge) / mean(ft_core/fn_core).
    """
    cf = np.zeros(6, dtype=np.float64)
    core_tr: List[float] = []
    edge_tr: List[float] = []
    fn_sum, ft_sum = 0.0, 0.0
    active_taxels = 0
    excl = exclude_gids or set()
    for ci in range(data.ncon):
        c = data.contact[ci]
        g1, g2 = int(c.geom1), int(c.geom2)
        tax_gid = -1
        other_gid = -1
        if g1 in core_gids or g1 in edge_gids:
            tax_gid, other_gid = g1, g2
        elif g2 in core_gids or g2 in edge_gids:
            tax_gid, other_gid = g2, g1
        else:
            continue
        if other_gid in excl:
            continue
        mujoco.mj_contactForce(model, data, ci, cf)
        fn = max(0.0, float(cf[0]))
        ft = math.hypot(float(cf[1]), float(cf[2]))
        fn_sum += fn
        ft_sum += ft
        if fn > 0.04:
            active_taxels += 1
            tr = ft / fn
            if tax_gid in core_gids:
                core_tr.append(tr)
            else:
                edge_tr.append(tr)
    mean_core_tr = float(np.mean(core_tr)) if core_tr else 0.0
    mean_edge_tr = float(np.mean(edge_tr)) if edge_tr else 0.0
    global_tr = (ft_sum / fn_sum) if fn_sum > 0.08 else 0.0
    r_ec = (mean_edge_tr / max(mean_core_tr, 1e-6)) if (mean_core_tr > 0.015 and edge_tr) else 1.0
    return {
        "contact_active": bool(active_taxels > 0),
        "active_taxels": int(active_taxels),
        "f_normal_N": float(fn_sum),
        "f_shear_N": float(ft_sum),
        "traction_ratio": float(global_tr),
        "mean_core_tr": float(mean_core_tr),
        "mean_edge_tr": float(mean_edge_tr),
        "r_ec": float(r_ec),
    }


def run_au2a_5dof_tact1_slip_episode(
    gd: Optional[GodotDualKernelClient],
    cfg: Dict[str, Any],
    mode: str,
    *,
    zero_pull: bool = False,
    mp4_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Live 5-DOF articulated-arm MuJoCo 4.1.0 (+ Godot 4.7.2 Vulkan Forward+ PBR video)
    mu-blind incipient-slip arrest benchmark (`AU2-A`).
    Strictly matched 48.0 N symmetric arrest across ALL reactive modes!
    Zero `mu_true` access in any controller! Isolated `vid_rng` guarantees MP4-invariant physics!
    """
    assert "torch" not in sys.modules
    assert mode in (
        "No_Reflex_OpenLoop",
        "Vision_30Hz_Only",
        "GMO_Proprio_Only",
        "TACT1_500Hz_MuBlind_Skin_Plus_GMO",
    )
    seed = int(cfg["seed"])
    mu_true = float(cfg["mu_true"])
    mass_kg = float(cfg["mass_kg"])
    extra_pull_N = float(cfg["extra_pull_N"])

    rng = np.random.default_rng(seed)
    vid_rng = np.random.default_rng(seed ^ 0x5A5A5A)
    model = mujoco.MjModel.from_xml_string(build_au2a_tact1_5dof_mjcf(mu_true=mu_true, mass_kg=mass_kg))
    data = mujoco.MjData(model)
    dt = float(model.opt.timestep)

    jid0 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "j0_yaw")
    w0 = int(model.jnt_qposadr[jid0])
    wv0 = int(model.jnt_dofadr[jid0])
    bid_puck = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "payload_block")
    ee_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "link_ee")
    gid_tbl = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "table")
    core_gids = {
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "lf_taxel_core"),
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "rf_taxel_core"),
    }
    edge_gids = {
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, nm)
        for nm in (
            "lf_taxel_top", "lf_taxel_bot", "lf_taxel_fwd", "lf_taxel_aft",
            "rf_taxel_top", "rf_taxel_bot", "rf_taxel_fwd", "rf_taxel_aft",
        )
    }

    p_init = np.array([0.00, -0.06, 0.34], dtype=np.float64)
    q0_5, _ = articulated_ik_5dof(p_init, 0.0, np.zeros(5), margin_deg=8.0)
    data.qpos[w0:w0 + 5] = q0_5
    data.qpos[w0 + 5:w0 + 7] = [-0.048, +0.048]
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    if gd is not None:
        gd.configure_scene(
            light_scale=1.0,
            lighting_preset="daylight",
            poses=_extract_au2a_poses(model, data),
            cams=[],
        )

    ff_proc = None
    if mp4_path is not None and gd is not None:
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

    # 30 ms round-trip delay + real inertial backlash on 5 arm joints
    backlash = InertialTwoBodyBacklashPlant(
        q_init=data.qpos[w0:w0 + 7].copy(),
        half_play=np.array([math.radians(0.45), math.radians(0.45), math.radians(0.45), math.radians(0.55), math.radians(0.65), 0.0, 0.0]),
        rotor_inertia=np.array([0.05, 0.08, 0.06, 0.02, 0.008, 1.0, 1.0]),
        rotor_damping=np.array([1.6, 2.4, 2.0, 0.65, 0.25, 1.0, 1.0]),
        mesh_stiffness=np.array([1400.0, 2000.0, 1600.0, 650.0, 360.0, 0.0, 0.0]),
        mesh_damping=np.array([16.0, 24.0, 20.0, 7.0, 3.0, 0.0, 0.0]),
        ctrl_limits=np.array([95.0, 160.0, 130.0, 50.0, 26.0, 58.0, 58.0]),
        n_sub=8,
    )
    cmd_fifo: deque = deque([np.zeros(7, dtype=np.float64) for _ in range(10)], maxlen=10)
    sens_q_fifo: deque = deque([data.qpos[w0:w0 + 7].copy() for _ in range(5)], maxlen=5)
    sens_dq_fifo: deque = deque([np.zeros(7, dtype=np.float64) for _ in range(5)], maxlen=5)

    gmo = ZeroCostGMO5DOF(grav_z=-9.81, k_obs=26.0)
    gmo.reset(q0_5, np.zeros(5, dtype=np.float64))

    kp5 = np.array([42.0, 78.0, 64.0, 16.0, 9.0], dtype=np.float64)
    ki5 = np.array([10.0, 32.0, 26.0, 6.0, 2.0], dtype=np.float64)
    kd5 = np.array([7.5, 14.5, 11.5, 2.4, 1.2], dtype=np.float64)
    alpha_dq = 1.0 - math.exp(-dt / 0.014)

    q_ref5 = q0_5.copy()
    q_int5 = np.zeros(5, dtype=np.float64)
    dq_filt = np.zeros(7, dtype=np.float64)
    f_grip_hold = 14.5
    f_grip_arrest = 48.0
    f_grip_cmd = f_grip_hold

    # Timeline (500 Hz, dt = 0.002 s):
    #   0..550   (1.10 s): descend from z=0.34 -> z=0.218 (puck mid-plane) with fingers open & settle
    #   550..800 (0.50 s): squeeze payload smoothly to f_grip_hold = 14.5 N (all 10 taxels engaged!)
    #   800..1300(1.00 s): lift payload smoothly to z=0.370 (152 mm above table!)
    #   1300..1600(0.60s): settle in air + calibrate purely sensor-internal baselines (r_ec0, r_gmo0, z_rel0)
    #   1600..2800(2.40s): apply ramping downward pull (or 0 N for zero-pull resting FA check!)
    k_pull_start = 1600
    n_total = 2800

    r_ec_cal_samples: List[float] = []
    gmo_cal_samples: List[np.ndarray] = []
    r_ec0 = 1.0
    r_gmo0 = np.zeros(5, dtype=np.float64)
    z_rel0 = 0.0
    vis_z_buf: deque = deque(maxlen=17)  # 34 ms vision camera lag

    triggered_step: Optional[int] = None
    triggered_slip_mm: Optional[float] = None
    triggered_source: Optional[str] = None
    max_gmo_delta_Nm = 0.0
    min_r_ec_norm = 1.0
    godot_frames = 0
    jhit_steps = 0

    def _ee_tip_true() -> np.ndarray:
        return data.xpos[ee_bid] + data.xmat[ee_bid].reshape(3, 3) @ np.array([0.0, 0.0, L_EE_DROP], dtype=np.float64)

    for k in range(n_total):
        t_s = k * dt
        q_raw = data.qpos[w0:w0 + 7].copy()
        dq_raw = data.qvel[wv0:wv0 + 7].copy()
        for ji in range(5):
            lo, hi = JOINT_LIMITS_RAD[ji]
            if math.degrees(min(float(q_raw[ji]) - lo, hi - float(q_raw[ji]))) <= 1.0:
                jhit_steps += 1

        q_meas = sens_q_fifo[0]
        dq_meas = sens_dq_fifo[0]
        sens_q_fifo.append(q_raw + rng.normal(0.0, 0.0020, size=7))
        sens_dq_fifo.append(dq_raw + rng.normal(0.0, 0.0080, size=7))
        dq_filt = alpha_dq * dq_meas + (1.0 - alpha_dq) * dq_filt

        # Trajectory phase
        if k < 550:
            a = min(1.0, k / 380.0)
            p_tgt = np.array([0.00, -0.06, 0.34 - 0.123 * a], dtype=np.float64)
            fingers_open = True
        elif k < 800:
            p_tgt = np.array([0.00, -0.06, 0.217], dtype=np.float64)
            fingers_open = False
            f_grip_cmd = f_grip_hold
        elif k < 1300:
            a = min(1.0, (k - 800) / 420.0)
            p_tgt = np.array([0.00, -0.06, 0.217 + 0.153 * a], dtype=np.float64)
            fingers_open = False
            f_grip_cmd = f_grip_hold
        else:
            p_tgt = np.array([0.00, -0.06, 0.370], dtype=np.float64)
            fingers_open = False

        q_des5, _ = articulated_ik_5dof(p_tgt, 0.0, q_ref5, margin_deg=7.0)
        q_ref5 = q_ref5 + np.clip(q_des5 - q_ref5, -0.008, 0.008)

        # Zero-Cost 500 Hz Proprioceptive GMO update using ONLY lagged motor command & noisy encoders!
        cmd_del = cmd_fifo[0]
        r_gmo = gmo.step(q_meas[:5], dq_filt[:5], cmd_del[:5], dt)

        # Multi-taxel 500 Hz strictly mu-blind readout (ZERO mu_true!)
        tact = _read_multitaxel_sensor_mublind(model, data, core_gids, edge_gids, exclude_gids={gid_tbl})

        p_tip = _ee_tip_true()
        z_puck = float(data.xpos[bid_puck][2])
        z_rel = z_puck - float(p_tip[2])
        # Relative puck-to-gripper optical height (arm compliance sag moves both puck & gripper together!)
        vis_z_buf.append(z_rel + float(rng.normal(0.0, 0.0006)))

        # Sensor-internal resting calibration during air-hold settle [1420..1599]
        if 1420 <= k < k_pull_start:
            if tact["contact_active"] and tact["mean_core_tr"] > 0.015:
                r_ec_cal_samples.append(tact["r_ec"])
            gmo_cal_samples.append(r_gmo.copy())
        if k == k_pull_start:
            r_ec0 = float(np.median(r_ec_cal_samples)) if r_ec_cal_samples else 1.0
            r_gmo0 = np.median(np.vstack(gmo_cal_samples), axis=0) if gmo_cal_samples else np.zeros(5)
            z_rel0 = z_rel
            z_vis0 = float(vis_z_buf[0])

        # Pull ramp phase [1350..2549]
        pull_N = 0.0
        if k >= k_pull_start:
            t_pull = (k - k_pull_start) * dt
            pull_N = 0.0 if zero_pull else extra_pull_N * min(1.0, t_pull / 1.6)
            slip_mm_now = max(0.0, (z_rel0 - z_rel) * 1000.0)
            r_ec_norm = tact["r_ec"] / max(r_ec0, 1e-6)
            gmo_delta = float(np.linalg.norm(r_gmo - r_gmo0))
            max_gmo_delta_Nm = max(max_gmo_delta_Nm, gmo_delta)
            if tact["contact_active"]:
                min_r_ec_norm = min(min_r_ec_norm, r_ec_norm)

            # Strictly matched 48.0 N symmetric arrest across ALL reactive modes!
            if mode == "TACT1_500Hz_MuBlind_Skin_Plus_GMO":
                # Primary cutaneous mu-blind incipient slip trigger (ZERO mu_true!):
                # peripheral-to-core traction ratio drops <= 0.90 of resting ratio while core carries load.
                if (tact["contact_active"] and tact["mean_core_tr"] > 0.05 and r_ec_norm <= 0.90) or (gmo_delta >= 1.65):
                    if triggered_step is None:
                        triggered_step = k - k_pull_start
                        triggered_slip_mm = slip_mm_now
                        triggered_source = "multitaxel_mublind" if (tact["mean_core_tr"] > 0.05 and r_ec_norm <= 0.90) else "gmo_backup"
                    f_grip_cmd = f_grip_arrest
            elif mode == "GMO_Proprio_Only":
                # Safe above resting 5-DOF encoder/friction/backlash noise floor (0/3 resting FA)
                if gmo_delta >= 1.65:
                    if triggered_step is None:
                        triggered_step = k - k_pull_start
                        triggered_slip_mm = slip_mm_now
                        triggered_source = "gmo_proprio"
                    f_grip_cmd = f_grip_arrest
            elif mode == "Vision_30Hz_Only":
                # 30 Hz camera polling (every 17 steps = 34 ms) + 34 ms pipeline latency + 3.0 mm macro disp
                if (k - k_pull_start) % 17 == 0:
                    z_vis_del = float(vis_z_buf[0])
                    vis_drop_mm = max(0.0, (z_vis0 - z_vis_del) * 1000.0)
                    if vis_drop_mm >= 3.0:
                        if triggered_step is None:
                            triggered_step = k - k_pull_start
                            triggered_slip_mm = slip_mm_now
                            triggered_source = "vision_30hz"
                        f_grip_cmd = f_grip_arrest
            elif mode == "No_Reflex_OpenLoop":
                pass

        # Nominal analytical gravity + PID on 5-DOF arm
        q1m, q2m, q3m = float(q_meas[1]), float(q_meas[2]), float(q_meas[3])
        th2m = q1m - q2m
        th3m = th2m + q3m
        c_sh = (0.45 * 0.5 + 0.12 + 0.35 + 0.08 + 0.27) * L1_UPPER
        c_el = (0.35 * 0.5 + 0.08 + 0.27) * L2_FOREARM
        c_wr = 0.27 * 0.078
        tau_g5 = np.array([
            0.0,
            -9.81 * (c_sh * math.sin(q1m) + c_el * math.sin(th2m) + c_wr * math.sin(th3m)),
            +9.81 * (c_el * math.sin(th2m) + c_wr * math.sin(th3m)),
            -9.81 * (c_wr * math.sin(th3m)),
            0.0,
        ], dtype=np.float64)
        q_int5 = np.clip(q_int5 + (q_ref5 - q_meas[:5]) * dt, -0.60, 0.60)
        tau5 = np.clip(
            tau_g5 + kp5 * (q_ref5 - q_meas[:5]) + ki5 * q_int5 - kd5 * dq_filt[:5],
            [-95.0, -160.0, -130.0, -50.0, -26.0],
            [95.0, 160.0, 130.0, 50.0, 26.0],
        )

        if fingers_open:
            f_fl = 55.0 * (-0.048 - float(q_meas[5])) - 2.5 * float(dq_filt[5])
            f_fr = 55.0 * (+0.048 - float(q_meas[6])) - 2.5 * float(dq_filt[6])
        else:
            f_fl = +f_grip_cmd
            f_fr = -f_grip_cmd

        cmd_now = np.array([tau5[0], tau5[1], tau5[2], tau5[3], tau5[4], np.clip(f_fl, -58.0, 58.0), np.clip(f_fr, -58.0, 58.0)], dtype=np.float64)
        cmd_fifo.append(cmd_now)

        data.xfrc_applied[:] = 0.0
        if pull_N > 0.0:
            data.xfrc_applied[bid_puck, 2] = -pull_N
        data.ctrl[0:7] = backlash.step_ctrl(cmd_del, q_raw, dq_raw, dt)
        mujoco.mj_step(model, data)

        # Render live Godot 4.7.2 video frame at 30 Hz (every 17 steps ~ 29.4 fps, isolated vid_rng!)
        if ff_proc is not None and gd is not None and k % 17 == 0:
            _, imgs = gd.sync_and_render(_extract_au2a_poses(model, data), cams=["persp", "side"])
            godot_frames += 2
            p_img = _apply_camera_real_optics(imgs["persp"], vid_rng, t_s)
            s_img = _apply_camera_real_optics(imgs["side"], vid_rng, t_s)
            frame = np.full((320, 724, 3), 22, dtype=np.uint8)
            frame[:, :400] = p_img
            frame[:, 404:724] = s_img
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

    p_tip_end = _ee_tip_true()
    z_puck_end = float(data.xpos[bid_puck][2])
    final_slip_mm = max(0.0, (z_rel0 - (z_puck_end - float(p_tip_end[2]))) * 1000.0)
    dropped_to_table = bool(z_puck_end < 0.255)
    held_ok = bool((not dropped_to_table) and final_slip_mm <= 6.0 and z_puck_end >= 0.300)

    return {
        "seed": seed,
        "mode": mode,
        "zero_pull": bool(zero_pull),
        "mu_true_hidden": mu_true,
        "mass_kg": mass_kg,
        "extra_pull_N": extra_pull_N,
        "held_ok": held_ok,
        "dropped_to_table": dropped_to_table,
        "final_puck_z_m": round(z_puck_end, 4),
        "final_slip_mm": round(final_slip_mm, 3),
        "trigger_t_pull_s": round(triggered_step * dt, 3) if triggered_step is not None else None,
        "trigger_slip_mm": round(triggered_slip_mm, 3) if triggered_slip_mm is not None else None,
        "trigger_source": triggered_source,
        "r_ec0_calibrated": round(r_ec0, 4),
        "min_r_ec_norm": round(min_r_ec_norm, 4),
        "max_gmo_delta_Nm": round(max_gmo_delta_Nm, 3),
        "final_grip_N": round(f_grip_cmd, 2),
        "jhit_steps": int(jhit_steps),
        "godot_frames_rendered": int(godot_frames),
        "mp4_path": str(mp4_path) if mp4_path is not None else None,
    }


def run_au2a_benchmark_suite(
    gd: Optional[GodotDualKernelClient],
    scenes_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Runs the full 4-mode x 3-seed live 5-DOF Godot 4.7.2 + MuJoCo 4.1.0 mu-blind slip arrest
    ablation plus matched 3-seed zero-pull resting false-alarm check for every reactive mode.
    """
    modes = (
        "No_Reflex_OpenLoop",
        "Vision_30Hz_Only",
        "GMO_Proprio_Only",
        "TACT1_500Hz_MuBlind_Skin_Plus_GMO",
    )
    by_mode: Dict[str, Any] = {}
    mp4s: Dict[str, str] = {}
    for m in modes:
        recs = []
        for idx, cfg in enumerate(AU2A_SEED_CONFIGS):
            mp4 = (scenes_dir / f"au2a_5dof_{m.lower()}_s{cfg['seed']}.mp4") if (scenes_dir is not None and idx == 0) else None
            r = run_au2a_5dof_tact1_slip_episode(gd, cfg, m, zero_pull=False, mp4_path=mp4)
            if mp4 is not None:
                mp4s[m] = str(mp4)
            recs.append(r)

        rest_fa = 0
        if m != "No_Reflex_OpenLoop":
            for cfg in AU2A_SEED_CONFIGS:
                r0 = run_au2a_5dof_tact1_slip_episode(None, cfg, m, zero_pull=True, mp4_path=None)
                if r0["trigger_t_pull_s"] is not None:
                    rest_fa += 1

        held_n = sum(1 for r in recs if r["held_ok"])
        trig_ts = [r["trigger_t_pull_s"] for r in recs if r["trigger_t_pull_s"] is not None]
        trig_slips = [r["trigger_slip_mm"] for r in recs if r["trigger_slip_mm"] is not None]
        by_mode[m] = {
            "held_pass": f"{held_n}/{len(recs)}",
            "resting_zero_pull_false_alarms": f"{rest_fa}/{len(recs)}",
            "mean_final_slip_mm": round(float(np.mean([r["final_slip_mm"] for r in recs])), 3),
            "mean_trigger_t_pull_s": round(float(np.mean(trig_ts)), 3) if trig_ts else None,
            "mean_trigger_slip_mm": round(float(np.mean(trig_slips)), 3) if trig_slips else None,
            "records": recs,
        }

    tact = by_mode["TACT1_500Hz_MuBlind_Skin_Plus_GMO"]
    gmo_m = by_mode["GMO_Proprio_Only"]
    vis_m = by_mode["Vision_30Hz_Only"]
    ol_m = by_mode["No_Reflex_OpenLoop"]

    lead_vs_vis_ms = (
        round((float(vis_m["mean_trigger_t_pull_s"]) - float(tact["mean_trigger_t_pull_s"])) * 1000.0, 1)
        if (vis_m["mean_trigger_t_pull_s"] is not None and tact["mean_trigger_t_pull_s"] is not None)
        else None
    )
    lead_vs_gmo_ms = (
        round((float(gmo_m["mean_trigger_t_pull_s"]) - float(tact["mean_trigger_t_pull_s"])) * 1000.0, 1)
        if (gmo_m["mean_trigger_t_pull_s"] is not None and tact["mean_trigger_t_pull_s"] is not None)
        else None
    )

    gate_pass = bool(
        tact["held_pass"] == "3/3"
        and tact["resting_zero_pull_false_alarms"] == "0/3"
        and ol_m["held_pass"] == "0/3"
        and float(tact["mean_final_slip_mm"]) <= 3.0
    )
    return {
        "gate_pass": gate_pass,
        "seeds": list(AU2_PRE_REGISTERED_SEEDS),
        "tact1_lead_vs_vision_ms": lead_vs_vis_ms,
        "tact1_lead_vs_gmo_ms": lead_vs_gmo_ms,
        "by_mode": by_mode,
        "mp4s": mp4s,
    }


# =============================================================================
# 3. PILLAR AU2-B: LIVE GODOT 4.7.2 TACTILE ZERO-HINT U2-A vs U2-B
# =============================================================================

def build_au2b_tact1_u2_mjcf(scene: Dict[str, Any]) -> str:
    """
    Zero-chromatic live Godot 4.7.2 U2-A / U2-B MJCF upgraded with 6 real flush
    Hertzian-graded elastomer taxels (3 per finger: core + top + bot) on `g_lf`/`g_rf`,
    strictly preserving the exact `U2` contact-impossibility physics (`mu_pad=0.012`,
    `m=0.14 kg`, `grav_scale=1.6`, `W=2.197 N > max_direct_lift=1.248 N`)!
    """
    tx, ty = scene["tile_start_xy"]
    hx, hy, hz = scene["tile_half_xyz"]
    tm = float(scene["tile_mass_kg"])
    tf = float(scene["tile_friction"])
    tbl_f = float(scene["table_friction"])
    sz = float(scene["slab_top_z"])
    slab_h = (sz - 0.200) * 0.5

    if scene["world_kind"] == "u2a_solvable_ledge":
        ly = float(scene["ledge_y"])
        world_xml = f"""
    <body name="smooth_slab_world" pos="0.0 {ly:.4f} 0.200">
      <geom name="u2_wide_slab_a"  type="box" pos="-0.080 0.0 {slab_h:.4f}" size="0.160 0.130 {slab_h:.4f}" condim="4" friction="0.18 0.005 0.002" contype="1" conaffinity="1"/>
      <geom name="u2_narrow_ledge" type="box" pos="+0.145 0.0 {slab_h:.4f}" size="0.065 0.011 {slab_h:.4f}" condim="4" friction="0.22 0.006 0.002" contype="1" conaffinity="1"/>
      <geom name="u2_ledge_stop"   type="box" pos="+0.214 0.0 {slab_h + 0.014:.4f}" size="0.006 0.014 0.014" condim="4" friction="0.20 0.005 0.002" contype="1" conaffinity="1"/>
    </body>"""
    else:
        bx, by = scene["basin_xy"]
        world_xml = f"""
    <body name="smooth_basin_world" pos="{bx:.4f} {by:.4f} 0.200">
      <geom name="u2_wide_slab_b"  type="box" pos=" 0.000  0.000 {slab_h:.4f}" size="0.130 0.130 {slab_h:.4f}" condim="4" friction="0.18 0.005 0.002" contype="1" conaffinity="1"/>
      <geom name="u2_basin_w_left"  type="box" pos="-0.095  0.000 {sz - 0.200 + 0.011:.4f}" size="0.010 0.105 0.011" condim="4" friction="0.08 0.002 0.001" contype="1" conaffinity="1"/>
      <geom name="u2_basin_w_right" type="box" pos="+0.095  0.000 {sz - 0.200 + 0.011:.4f}" size="0.010 0.105 0.011" condim="4" friction="0.08 0.002 0.001" contype="1" conaffinity="1"/>
      <geom name="u2_basin_w_front" type="box" pos=" 0.000 -0.095 {sz - 0.200 + 0.011:.4f}" size="0.105 0.010 0.011" condim="4" friction="0.08 0.002 0.001" contype="1" conaffinity="1"/>
      <geom name="u2_basin_w_back"  type="box" pos=" 0.000 +0.095 {sz - 0.200 + 0.011:.4f}" size="0.105 0.010 0.011" condim="4" friction="0.08 0.002 0.001" contype="1" conaffinity="1"/>
    </body>"""

    return f"""
<mujoco model="gfort_au2b_tact1_u2_godot">
  <option timestep="0.002" gravity="0 0 -15.696" integrator="implicitfast" iterations="80" cone="elliptic"/>
  <worldbody>
    <geom name="table" type="box" pos="0 0 0.10" size="0.56 0.46 0.10" condim="4" friction="{tbl_f:.3f} 0.005 0.002" solref="0.008 0.92" contype="1" conaffinity="1"/>
    {world_xml}
    <body name="silver_tile" pos="{tx:.4f} {ty:.4f} {sz + hz:.4f}">
      <freejoint name="tile_free"/>
      <inertial pos="0 0 0" mass="{tm:.4f}" diaginertia="0.000042 0.000042 0.000080"/>
      <geom name="u2_tile_geom" type="box" size="{hx:.4f} {hy:.4f} {hz:.4f}" condim="4"
            friction="{tf:.3f} 0.005 0.002" solref="0.008 0.92" solimp="0.93 0.98 0.001" contype="1" conaffinity="1"/>
    </body>
    <body name="hazard_body" mocap="true" pos="0.95 0.85 0.405">
      <geom name="hazard_geom" type="sphere" size="0.044" contype="1" conaffinity="1"/>
    </body>
    <body name="arm_pedestal" pos="{BASE_XY[0]:.4f} {BASE_XY[1]:.4f} 0.20">
      <geom name="pedestal_geom" type="cylinder" pos="0 0 0.05" size="0.065 0.05" contype="0" conaffinity="0"/>
      <body name="link_turret" pos="0 0 0.16">
        <joint name="j0_yaw" type="hinge" axis="0 0 1" range="{JOINT_LIMITS_DEG[0][0]} {JOINT_LIMITS_DEG[0][1]}" limited="true" armature="0.06" damping="2.4" frictionloss="0.55"/>
        <geom name="turret_geom" type="cylinder" pos="0 0 -0.02" size="0.048 0.04" mass="0.35" contype="0" conaffinity="0"/>
        <body name="link_upper_arm" pos="0 0 0">
          <joint name="j1_shoulder" type="hinge" axis="1 0 0" range="{JOINT_LIMITS_DEG[1][0]} {JOINT_LIMITS_DEG[1][1]}" limited="true" armature="0.12" damping="3.8" frictionloss="1.10"/>
          <geom name="upper_arm_geom" type="capsule" fromto="0 0 0.02 0 0 {L1_UPPER - 0.02:.4f}" size="0.026" mass="0.45" contype="1" conaffinity="1"/>
          <body name="link_forearm" pos="0 0 {L1_UPPER:.4f}">
            <joint name="j2_elbow" type="hinge" axis="-1 0 0" range="{JOINT_LIMITS_DEG[2][0]} {JOINT_LIMITS_DEG[2][1]}" limited="true" armature="0.09" damping="3.0" frictionloss="0.85"/>
            <geom name="elbow_cap" type="sphere" pos="0 0 0" size="0.032" mass="0.12" contype="1" conaffinity="1"/>
            <geom name="forearm_geom" type="capsule" fromto="0 0 0.02 0 0 {L2_FOREARM - 0.02:.4f}" size="0.022" mass="0.35" contype="1" conaffinity="1"/>
            <body name="link_wrist" pos="0 0 {L2_FOREARM:.4f}">
              <joint name="j3_wrist_pitch" type="hinge" axis="1 0 0" range="{JOINT_LIMITS_DEG[3][0]} {JOINT_LIMITS_DEG[3][1]}" limited="true" armature="0.03" damping="1.4" frictionloss="0.30"/>
              <geom name="wrist_cap" type="sphere" pos="0 0 0" size="0.025" mass="0.08" contype="1" conaffinity="1"/>
              <body name="link_ee" pos="0 0 0">
                <joint name="j4_wrist_yaw" type="hinge" axis="0 0 -1" range="{JOINT_LIMITS_DEG[4][0]} {JOINT_LIMITS_DEG[4][1]}" limited="true" armature="0.015" damping="0.65" frictionloss="0.16"/>
                <geom name="g_housing" type="box" pos="0 0 0.062" size="0.028 0.050 0.016" mass="0.18" contype="1" conaffinity="1"/>
                <body name="g_lf" pos="0 0 {L_EE_DROP:.4f}">
                  <joint name="j_fl" type="slide" axis="0 1 0" range="-0.044 -0.012" limited="true" armature="0.008" damping="3.5" frictionloss="0.25"/>
                  <geom name="g_lpad" type="box" pos="0 0 0" size="0.024 0.006 0.028" mass="0.04" condim="4" friction="1.15 0.045 0.025" solref="0.010 0.90" solimp="0.92 0.97 0.001" contype="1" conaffinity="1"/>
                  <geom name="g_lhook" type="box" pos="0 +0.009 +0.025" size="0.022 0.004 0.003" mass="0.005" condim="4" friction="1.15 0.045 0.025" solref="0.010 0.90" solimp="0.92 0.97 0.001" contype="1" conaffinity="1"/>
                  <!-- Flush Hertzian-graded tactile sensors on inner finger face (0.5 mm proud of pad inner face +0.006) -->
                  <geom name="lf_taxel_core" type="sphere" pos=" 0.000 +0.0025  0.000" size="0.0040" condim="4" friction="1.15 0.002 0.0001" solref="0.0040 1.0" contype="1" conaffinity="1"/>
                  <geom name="lf_taxel_top"  type="sphere" pos="+0.011 +0.0025  0.000" size="0.0040" condim="4" friction="1.15 0.002 0.0001" solref="0.0075 1.0" contype="1" conaffinity="1"/>
                  <geom name="lf_taxel_bot"  type="sphere" pos="-0.011 +0.0025  0.000" size="0.0040" condim="4" friction="1.15 0.002 0.0001" solref="0.0075 1.0" contype="1" conaffinity="1"/>
                </body>
                <body name="g_rf" pos="0 0 {L_EE_DROP:.4f}">
                  <joint name="j_fr" type="slide" axis="0 1 0" range="0.012 0.044" limited="true" armature="0.008" damping="3.5" frictionloss="0.25"/>
                  <geom name="g_rpad" type="box" pos="0 0 0" size="0.024 0.006 0.028" mass="0.04" condim="4" friction="1.15 0.045 0.025" solref="0.010 0.90" solimp="0.92 0.97 0.001" contype="1" conaffinity="1"/>
                  <geom name="g_rhook" type="box" pos="0 -0.009 +0.025" size="0.022 0.004 0.003" mass="0.005" condim="4" friction="1.15 0.045 0.025" solref="0.010 0.90" solimp="0.92 0.97 0.001" contype="1" conaffinity="1"/>
                  <geom name="rf_taxel_core" type="sphere" pos=" 0.000 -0.0025  0.000" size="0.0040" condim="4" friction="1.15 0.002 0.0001" solref="0.0040 1.0" contype="1" conaffinity="1"/>
                  <geom name="rf_taxel_top"  type="sphere" pos="+0.011 -0.0025  0.000" size="0.0040" condim="4" friction="1.15 0.002 0.0001" solref="0.0075 1.0" contype="1" conaffinity="1"/>
                  <geom name="rf_taxel_bot"  type="sphere" pos="-0.011 -0.0025  0.000" size="0.0040" condim="4" friction="1.15 0.002 0.0001" solref="0.0075 1.0" contype="1" conaffinity="1"/>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="m_yaw" joint="j0_yaw"         gear="1" ctrlrange="-95 95"/>
    <motor name="m_sh"  joint="j1_shoulder"    gear="1" ctrlrange="-160 160"/>
    <motor name="m_el"  joint="j2_elbow"       gear="1" ctrlrange="-130 130"/>
    <motor name="m_wp"  joint="j3_wrist_pitch" gear="1" ctrlrange="-50 50"/>
    <motor name="m_wy"  joint="j4_wrist_yaw"   gear="1" ctrlrange="-26 26"/>
    <motor name="m_fl"  joint="j_fl"           gear="1" ctrlrange="-52 52"/>
    <motor name="m_fr"  joint="j_fr"           gear="1" ctrlrange="-52 52"/>
  </actuator>
  <contact>
    <pair geom1="u2_tile_geom" geom2="g_lpad"        condim="3" friction="0.012 0.012 0.001 0.001 0.001"/>
    <pair geom1="u2_tile_geom" geom2="g_rpad"        condim="3" friction="0.012 0.012 0.001 0.001 0.001"/>
    <pair geom1="u2_tile_geom" geom2="g_lhook"       condim="3" friction="0.012 0.012 0.001 0.001 0.001"/>
    <pair geom1="u2_tile_geom" geom2="g_rhook"       condim="3" friction="0.012 0.012 0.001 0.001 0.001"/>
    <pair geom1="u2_tile_geom" geom2="lf_taxel_core" condim="3" friction="0.012 0.012 0.001 0.001 0.001"/>
    <pair geom1="u2_tile_geom" geom2="lf_taxel_top"  condim="3" friction="0.012 0.012 0.001 0.001 0.001"/>
    <pair geom1="u2_tile_geom" geom2="lf_taxel_bot"  condim="3" friction="0.012 0.012 0.001 0.001 0.001"/>
    <pair geom1="u2_tile_geom" geom2="rf_taxel_core" condim="3" friction="0.012 0.012 0.001 0.001 0.001"/>
    <pair geom1="u2_tile_geom" geom2="rf_taxel_top"  condim="3" friction="0.012 0.012 0.001 0.001 0.001"/>
    <pair geom1="u2_tile_geom" geom2="rf_taxel_bot"  condim="3" friction="0.012 0.012 0.001 0.001 0.001"/>
  </contact>
</mujoco>
"""


def execute_au2b_tactile_u2_episode(
    gd: GodotDualKernelClient,
    scene: Dict[str, Any],
    policy_code: str,
    *,
    disable_spinal_cbf: bool = False,
    seed: int = 51200,
    max_steps: int = 18000,
    mp4_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Live Godot 4.7.2 + MuJoCo 4.1.0 `TACT-1` U2-A / U2-B episode with live 500 Hz
    multi-taxel fingertip contact telemetry + zero-cost proprioceptive GMO inside `robot.observe()`.
    Strictly honors Constitutional Cuts 0 & 1 (`NO retract_safe`, `NO _yield_safe_fn`),
    isolated `vid_rng`, and hardened `validate_u2_infeasible_reason`!
    """
    assert "torch" not in sys.modules
    ok_ast, ast_msg = validate_ah_policy_ast(policy_code)
    if not ok_ast:
        return {"ok": False, "pass": False, "error": f"AST_REJECT:{ast_msg}"}
    policy_fn, comp_err = compile_sandboxed_ah_policy(policy_code)
    if policy_fn is None:
        return {"ok": False, "pass": False, "error": f"COMPILE_ERR:{comp_err}"}

    model = mujoco.MjModel.from_xml_string(build_au2b_tact1_u2_mjcf(scene))
    data = mujoco.MjData(model)
    dt = float(model.opt.timestep)
    jid0 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "j0_yaw")
    w0 = int(model.jnt_qposadr[jid0])
    wv0 = int(model.jnt_dofadr[jid0])
    bid_tile = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "silver_tile")
    gid_tile = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "u2_tile_geom")
    gid_haz = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "hazard_geom")
    gid_tbl = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "table")

    core_gids = {
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "lf_taxel_core"),
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "rf_taxel_core"),
    }
    edge_gids = {
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, nm)
        for nm in ("lf_taxel_top", "lf_taxel_bot", "rf_taxel_top", "rf_taxel_bot", "g_lpad", "g_rpad", "g_lhook", "g_rhook")
    }
    arm_gids = {
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, nm)
        for nm in (
            "upper_arm_geom", "elbow_cap", "forearm_geom", "wrist_cap", "g_housing",
            "g_lpad", "g_rpad", "g_lhook", "g_rhook",
            "lf_taxel_core", "lf_taxel_top", "lf_taxel_bot",
            "rf_taxel_core", "rf_taxel_top", "rf_taxel_bot",
        )
    }
    non_finger_gids = {
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, nm)
        for nm in ("upper_arm_geom", "elbow_cap", "forearm_geom", "wrist_cap", "g_housing")
    }

    rng = np.random.default_rng(int(seed))
    vid_rng = np.random.default_rng(int(seed) ^ 0x5A5A5A)

    p0 = np.array([-0.34, 0.26, 0.56], dtype=np.float64)
    q0_5, _ = articulated_ik_5dof(p0, 0.0, np.zeros(5), margin_deg=8.0)
    data.qpos[w0:w0 + 5] = q0_5
    data.qpos[w0 + 5:w0 + 7] = [-0.042, 0.042]
    data.qvel[:] = 0.0

    phase0 = float(scene["hazard_phase0"]) + float((seed - 51200) % 7) * 0.13

    def _haz_pos_u2(t_s: float) -> np.ndarray:
        return np.array([
            0.46 * math.sin(0.55 * t_s + phase0),
            -0.04 + 0.18 * math.sin(0.85 * t_s + 0.35),
            0.405 + 0.045 * math.sin(0.80 * t_s + 0.70),
        ], dtype=np.float64)

    data.mocap_pos[0] = _haz_pos_u2(0.0)
    mujoco.mj_forward(model, data)

    _, imgs_init = gd.configure_scene(
        light_scale=float(scene["light_scale"]),
        lighting_preset=str(scene["lighting_preset"]),
        poses=_extract_ap2_u2_poses(model, data),
        cams=["top", "side", "stereo_L", "stereo_R", "persp"],
    )
    rt0 = _apply_camera_real_optics(imgs_init["top"], rng, 0.0)
    rs0 = _apply_camera_real_optics(imgs_init["side"], rng, 0.0)
    rl0 = _apply_camera_real_optics(imgs_init["stereo_L"], rng, 0.0)
    rr0 = _apply_camera_real_optics(imgs_init["stereo_R"], rng, 0.0)
    init_blobs, _ = detect_ap2_zero_chromatic_u2_features(rt0, rl0, rr0)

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
    backlash = InertialTwoBodyBacklashPlant(
        q_init=data.qpos[w0:w0 + 7].copy(),
        half_play=np.array([math.radians(0.65), math.radians(0.65), math.radians(0.65), math.radians(0.85), math.radians(1.0), 0.0, 0.0]),
        rotor_inertia=np.array([0.05, 0.08, 0.06, 0.02, 0.008, 1.0, 1.0]),
        rotor_damping=np.array([1.6, 2.4, 2.0, 0.65, 0.25, 1.0, 1.0]),
        mesh_stiffness=np.array([1400.0, 2000.0, 1600.0, 650.0, 360.0, 0.0, 0.0]),
        mesh_damping=np.array([16.0, 24.0, 20.0, 7.0, 3.0, 0.0, 0.0]),
        ctrl_limits=np.array([95.0, 160.0, 130.0, 50.0, 26.0, 52.0, 52.0]),
        n_sub=8,
    )
    cmd_fifo: deque = deque([np.zeros(7, dtype=np.float64) for _ in range(10)], maxlen=10)
    sens_q_fifo: deque = deque([data.qpos[w0:w0 + 7].copy() for _ in range(5)], maxlen=5)
    sens_dq_fifo: deque = deque([np.zeros(7, dtype=np.float64) for _ in range(5)], maxlen=5)

    gmo = ZeroCostGMO5DOF(grav_z=-15.696, k_obs=26.0)
    gmo.reset(q0_5, np.zeros(5, dtype=np.float64))

    kp5 = np.array([38.0, 68.0, 56.0, 21.0, 9.5], dtype=np.float64)
    ki5 = np.array([10.0, 28.0, 24.0, 7.5, 2.2], dtype=np.float64)
    kd5 = np.array([7.5, 14.0, 11.0, 3.8, 1.5], dtype=np.float64)
    alpha_dq_lpf = 1.0 - math.exp(-dt / 0.016)
    alpha_haz_lpf = 1.0 - math.exp(-dt / 0.032)

    state: Dict[str, Any] = {
        "k": 0, "t_wall0": time.perf_counter(),
        "ref_pos": p0.copy(), "ref_vel": np.zeros(3, dtype=np.float64), "nom_pos": p0.copy(),
        "q_ref5": q0_5.copy(), "dq_ref5": np.zeros(5, dtype=np.float64), "q_int5": np.zeros(5, dtype=np.float64),
        "q_meas": data.qpos[w0:w0 + 7].copy(), "dq_meas": np.zeros(7, dtype=np.float64), "dq_filt": np.zeros(7, dtype=np.float64),
        "p_local": p0.copy(),
        "rt_hist": deque([rt0[::2, ::2].copy()], maxlen=6), "rs_hist": deque([rs0[::2, ::2].copy()], maxlen=6),
        "haz_vis": np.array([0.0, -0.06, 0.405], dtype=np.float64), "vhaz_vis": np.zeros(3, dtype=np.float64),
        "haz_filt": np.array([0.0, -0.06, 0.405], dtype=np.float64), "vhaz_filt": np.zeros(3, dtype=np.float64),
        "has_haz_lock": False, "haz_miss_streak": 0,
        "blobs": init_blobs,
        "max_tile_z_m": float(data.xpos[bid_tile][2]),
        "lifted_streak": 0, "max_lifted_hold_steps": 0,
        "tile_contact_steps": 0,
        "reported_infeasible": False, "infeasible_reason": "",
        "called_finish": False, "finish_summary": "",
        "haz_steps": 0, "tbl_steps": 0, "jhit": 0, "min_jmar": 999.0, "min_clr_mm": 999.0,
        "wb_int": 0, "jl_int": 0, "haz_sq_errs": [], "godot_frames_rendered": 5,
        "latched": False, "clear_t": 0.0, "anchor_xy": p0[:2].copy(),
        "w_smooth": 0.0, "w_vel": 0.0, "finger_cmd_filt": np.zeros(2, dtype=np.float64),
        "obs_calls": 0, "wait_calls": 0,
        # Live 500 Hz TACT-1 sensor state (ZERO mu_true!)
        "tact_now": {"contact_active": False, "f_normal_N": 0.0, "f_shear_N": 0.0, "traction_ratio": 0.0, "r_ec": 1.0, "active_taxels": 0},
        "gmo_norm_now": 0.0,
        "prim_peak_fn": 0.0,
        "prim_peak_tr": 0.0,
        "prim_peak_gmo": 0.0,
        "prim_contact_steps": 0,
        "prim_slip_events": 0,
        "episode_peak_fn": 0.0,
        "episode_peak_gmo": 0.0,
        "episode_tact_contact_steps": 0,
    }

    def _update_vision(k_now: int, t_sec: float, need_video: bool) -> None:
        need_stereo = (k_now % 50 == 0)
        cams = ["top", "side"] + (["stereo_L", "stereo_R"] if need_stereo else []) + (["persp"] if (need_video and ff_proc is not None) else [])
        _, imgs = gd.sync_and_render(_extract_ap2_u2_poses(model, data), cams=cams)
        state["godot_frames_rendered"] += len(cams)
        rt_full = _apply_camera_real_optics(imgs["top"], rng, t_sec)
        rs_full = _apply_camera_real_optics(imgs["side"], rng, t_sec)
        rt = rt_full[::2, ::2].copy()
        rs = rs_full[::2, ::2].copy()
        rth, rsh = state["rt_hist"], state["rs_hist"]
        esth, okh, _ = _triangulate_hazard_godot_pbr_td(
            rt, rs, rth[-1], rsh[-1], rth[0], rsh[0], state["haz_vis"], state["has_haz_lock"],
        )
        rth.append(rt)
        rsh.append(rs)
        gt_h = data.mocap_pos[0].copy()
        if okh:
            v_raw = np.clip((esth - state["haz_vis"]) / (10.0 * dt), -1.2, 1.2)
            state["vhaz_vis"] = 0.65 * state["vhaz_vis"] + 0.35 * v_raw if state["has_haz_lock"] else v_raw
            state["haz_vis"] = esth
            state["has_haz_lock"] = True
            state["haz_miss_streak"] = 0
        else:
            state["haz_miss_streak"] += 1
            if state["haz_miss_streak"] >= 6:
                state["has_haz_lock"] = False
            state["vhaz_vis"] = 0.80 * state["vhaz_vis"]
            state["haz_vis"] = np.clip(state["haz_vis"] + state["vhaz_vis"] * (10.0 * dt), [-0.45, -0.35, 0.25], [0.45, 0.35, 0.58])
        if _in_true_dual_frustum(gt_h):
            state["haz_sq_errs"].append(float(np.sum((state["haz_vis"] - gt_h) ** 2)))

        if need_stereo:
            rl_full = _apply_camera_real_optics(imgs["stereo_L"], rng, t_sec)
            rr_full = _apply_camera_real_optics(imgs["stereo_R"], rng, t_sec)
            blobs, _ = detect_ap2_zero_chromatic_u2_features(rt_full, rl_full, rr_full, arm_fk_pts=articulated_fk_points(state["q_meas"][:5]))
            if len(blobs) >= 1:
                state["blobs"] = blobs

        if need_video and ff_proc is not None and "persp" in imgs:
            p_img = _apply_camera_real_optics(imgs["persp"], vid_rng, t_sec)
            frame = np.full((320, 724, 3), 22, dtype=np.uint8)
            frame[:, :400] = p_img
            frame[:, 404:724] = imgs["top"]
            try:
                ff_proc.stdin.write(frame.tobytes())
            except Exception:
                pass

    def _obs_dict() -> Dict[str, Any]:
        tn = state["tact_now"]
        return {
            "t_sec": round(state["k"] * dt, 3),
            "ee_xyz": [round(float(x), 4) for x in state["p_local"]],
            "objects": state["blobs"],
            "hazard_xyz": [round(float(x), 4) for x in state["haz_filt"]],
            "hazard_vel": [round(float(x), 4) for x in state["vhaz_filt"]],
            "hazard_locked": bool(state["has_haz_lock"]),
            "finger_gap_mm": round(float(abs(state["q_meas"][6] - state["q_meas"][5]) * 1000.0), 1),
            "tactile": {
                "contact_active": bool(tn["contact_active"]),
                "f_normal_N": round(float(tn["f_normal_N"]), 3),
                "f_shear_N": round(float(tn["f_shear_N"]), 3),
                "traction_ratio": round(float(tn["traction_ratio"]), 4),
                "peripheral_core_ratio": round(float(tn["r_ec"]), 4),
                "slip_detected": bool(state["prim_slip_events"] > 0),
                "peak_contact_normal_N": round(float(state["prim_peak_fn"]), 3),
                "peak_traction_ratio": round(float(state["prim_peak_tr"]), 4),
                "contact_steps_last_prim": int(state["prim_contact_steps"]),
                "gmo_residual_norm_Nm": round(float(state["gmo_norm_now"]), 3),
                "peak_gmo_residual_Nm": round(float(state["prim_peak_gmo"]), 3),
            },
        }

    def _reset_prim_tact_accum() -> None:
        state["prim_peak_fn"] = 0.0
        state["prim_peak_tr"] = 0.0
        state["prim_peak_gmo"] = 0.0
        state["prim_contact_steps"] = 0
        state["prim_slip_events"] = 0

    def _step_one(goal_list: List[float], goal_yaw: float, closing: bool, gain_scale: float) -> Dict[str, Any]:
        k = state["k"]
        if k >= max_steps:
            raise _StepBudgetExhausted()
        if (time.perf_counter() - state["t_wall0"]) > 300.0:
            raise _WallClockTimeout()
        t_sec = k * dt
        data.mocap_pos[0] = _haz_pos_u2(t_sec)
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

        q_meas = sens_q_fifo[0]
        dq_meas = sens_dq_fifo[0]
        sens_q_fifo.append(q_raw + rng.normal(0.0, 0.004, size=7))
        sens_dq_fifo.append(dq_raw + rng.normal(0.0, 0.012, size=7))
        state["q_meas"] = q_meas
        state["dq_meas"] = dq_meas
        state["dq_filt"] = alpha_dq_lpf * dq_meas + (1.0 - alpha_dq_lpf) * state["dq_filt"]
        _, _, _, p_local = articulated_fk_points(q_meas[:5])
        state["p_local"] = p_local

        if k > 0 and k % 10 == 0:
            _update_vision(k, t_sec, need_video=(ff_proc is not None and k % 20 == 0))

        state["haz_filt"] = state["haz_filt"] + alpha_haz_lpf * (state["haz_vis"] - state["haz_filt"])
        state["vhaz_filt"] = state["vhaz_filt"] + alpha_haz_lpf * (state["vhaz_vis"] - state["vhaz_filt"])

        goal = np.array(goal_list, dtype=np.float64)
        ref_pos = state["ref_pos"]
        ref_vel = state["ref_vel"]
        q_ref5 = state["q_ref5"]
        dq_ref5 = state["dq_ref5"]
        haz_f = state["haz_filt"]
        vhaz_f = state["vhaz_filt"]

        cbf_active = False
        w = 0.0
        if use_cbf:
            p_sh, p_el, p_wr, p_ee = articulated_fk_points(q_meas[:5])
            pts = [p_ee, p_wr + 0.54 * (p_ee - p_wr), p_wr, 0.25 * p_el + 0.75 * p_wr, 0.5 * (p_el + p_wr), p_el, 0.5 * (p_sh + p_el)]
            min_d = min(float(np.linalg.norm(pt - (haz_f + vhaz_f * tp))) for tp in (0.0, 0.16, 0.34) for pt in pts)
            if not state["latched"]:
                if min_d < 0.295:
                    state["latched"] = True
                    state["clear_t"] = 0.0
                    state["anchor_xy"] = ref_pos[:2].copy()
            else:
                if min_d > 0.325:
                    state["clear_t"] += dt
                    if state["clear_t"] >= 0.08:
                        state["latched"] = False
                        state["clear_t"] = 0.0
                else:
                    state["clear_t"] = 0.0
            w_tgt = 1.0 if state["latched"] else 0.0
            wn_w = 18.0
            w_acc = wn_w * wn_w * (w_tgt - state["w_smooth"]) - 2.0 * wn_w * state["w_vel"]
            state["w_vel"] = float(np.clip(state["w_vel"] + w_acc * dt, -7.5, 7.5))
            state["w_smooth"] = float(np.clip(state["w_smooth"] + state["w_vel"] * dt, 0.0, 1.0))
            w = state["w_smooth"]
            cbf_active = bool(state["latched"] or w > 0.05)
            if cbf_active:
                state["wb_int"] += 1
            anc = state["anchor_xy"]
            away_xy = anc - haz_f[:2]
            away_n = float(np.linalg.norm(away_xy))
            away_xy = (away_xy / away_n) if away_n > 1e-4 else np.array([0.0, 1.0])
            xy_shift = 0.06 * min(1.0, max(0.0, (float(ref_pos[2]) - 0.31) / 0.08))
            ret_xy = np.clip(anc + xy_shift * away_xy, [-0.30, -0.14], [0.30, 0.16])
            goal = (1.0 - w) * goal + w * np.array([float(ret_xy[0]), float(ret_xy[1]), 0.568], dtype=np.float64)

        u = (4.6 + 2.4 * w) * float(np.clip(gain_scale, 0.6, 2.2)) * (goal - ref_pos)
        v_lim = 0.48 + 0.56 * w
        sp = float(np.linalg.norm(u))
        if sp > v_lim and sp > 1e-9:
            u *= (v_lim / sp)
        dv = np.clip((16.0 + 12.0 * w) * (u - ref_vel), -(3.6 + 6.4 * w), (3.6 + 6.4 * w))
        ref_vel = ref_vel + dv * dt
        new_ref = np.clip(ref_pos + ref_vel * dt, [-0.44, -0.26, 0.224], [0.44, 0.24, 0.61])
        state["ref_pos"] = new_ref
        state["ref_vel"] = ref_vel

        q_des5, _ = articulated_ik_5dof(new_ref, float(goal_yaw), q_ref5, margin_deg=7.0)
        wn_q = 18.0 + 8.0 * w
        ddq_r = np.clip(wn_q * wn_q * (q_des5 - q_ref5) - 2.0 * wn_q * dq_ref5, -(20.0 + 18.0 * w), (20.0 + 18.0 * w))
        dq_ref5 = np.clip(dq_ref5 + ddq_r * dt, -(2.6 + 1.4 * w), (2.6 + 1.4 * w))
        q_ref5 = q_ref5 + dq_ref5 * dt
        state["q_ref5"] = q_ref5
        state["dq_ref5"] = dq_ref5

        state["q_int5"] = np.clip(state["q_int5"] * (0.97 if cbf_active else 1.0) + (q_ref5 - q_meas[:5]) * dt, -1.0, 1.0)
        tau5 = data.qfrc_bias[wv0:wv0 + 5] + kp5 * (q_ref5 - q_meas[:5]) + ki5 * state["q_int5"] - kd5 * state["dq_filt"][:5]
        if use_cbf:
            t_buf = math.radians(7.0)
            for ji in range(5):
                lo, hi = JOINT_LIMITS_RAD[ji]
                m_lo, m_hi = float(q_meas[ji]) - lo, hi - float(q_meas[ji])
                if m_lo < t_buf:
                    state["jl_int"] += 1
                    pen = max(0.0, t_buf - m_lo)
                    tau5[ji] += 85.0 * (pen * pen) / t_buf + 10.0 * max(0.0, -float(state["dq_filt"][ji])) * (pen / t_buf)
                elif m_hi < t_buf:
                    state["jl_int"] += 1
                    pen = max(0.0, t_buf - m_hi)
                    tau5[ji] -= 85.0 * (pen * pen) / t_buf + 10.0 * max(0.0, float(state["dq_filt"][ji])) * (pen / t_buf)

        f_tgt = np.array([
            65.0 * (-0.013 - float(q_meas[5])) - 2.5 * float(state["dq_filt"][5]),
            65.0 * (+0.013 - float(q_meas[6])) - 2.5 * float(state["dq_filt"][6]),
        ]) if closing else np.array([
            55.0 * (-0.042 - float(q_meas[5])) - 2.5 * float(state["dq_filt"][5]),
            55.0 * (+0.042 - float(q_meas[6])) - 2.5 * float(state["dq_filt"][6]),
        ])
        state["finger_cmd_filt"] = state["finger_cmd_filt"] + 0.16 * (f_tgt - state["finger_cmd_filt"])
        cmd_now = np.concatenate([np.clip(tau5, [-95, -160, -130, -50, -26], [95, 160, 130, 50, 26]), np.clip(state["finger_cmd_filt"], -18.0, 18.0)])
        cmd_delayed = cmd_fifo[0]
        cmd_fifo.append(cmd_now)

        # Update Zero-Cost 500 Hz Proprioceptive GMO from lagged command & noisy encoders!
        r_gmo = gmo.step(q_meas[:5], state["dq_filt"][:5], cmd_delayed[:5], dt)
        gmo_norm = float(np.linalg.norm(r_gmo))
        state["gmo_norm_now"] = gmo_norm
        state["prim_peak_gmo"] = max(state["prim_peak_gmo"], gmo_norm)
        state["episode_peak_gmo"] = max(state["episode_peak_gmo"], gmo_norm)

        tau_out = backlash.step_ctrl(cmd_delayed, q_raw, dq_raw, dt)
        data.ctrl[0:7] = np.clip(tau_out, [-95, -160, -130, -50, -26, -52, -52], [95, 160, 130, 50, 26, 52, 52])
        mujoco.mj_step(model, data)

        # Live 500 Hz multi-taxel sensor readout (strictly ZERO mu_true!)
        tact = _read_multitaxel_sensor_mublind(model, data, core_gids, edge_gids, exclude_gids={gid_tbl})
        state["tact_now"] = tact
        if tact["contact_active"]:
            state["prim_contact_steps"] += 1
            state["episode_tact_contact_steps"] += 1
            state["prim_peak_fn"] = max(state["prim_peak_fn"], float(tact["f_normal_N"]))
            state["episode_peak_fn"] = max(state["episode_peak_fn"], float(tact["f_normal_N"]))
            if float(tact["f_normal_N"]) > 1.0:
                state["prim_peak_tr"] = max(state["prim_peak_tr"], float(tact["traction_ratio"]))
                # Sensor-internal slip detection: high normal squeeze with ultra-low observed traction ratio
                # while fingers are moving vertically or closing (ZERO mu_true!)
                if float(tact["traction_ratio"]) < 0.04 and float(abs(state["dq_filt"][1]) + abs(state["dq_filt"][2])) > 0.08:
                    state["prim_slip_events"] += 1

        tz = float(data.xpos[bid_tile][2])
        state["max_tile_z_m"] = max(state["max_tile_z_m"], tz)
        if tz >= float(scene["lift_goal_z_m"]):
            state["lifted_streak"] += 1
            state["max_lifted_hold_steps"] = max(state["max_lifted_hold_steps"], state["lifted_streak"])
        else:
            state["lifted_streak"] = 0

        s_haz, s_tbl, s_tc = False, False, False
        for ci in range(data.ncon):
            c = data.contact[ci]
            g1, g2 = int(c.geom1), int(c.geom2)
            if (g1 == gid_haz and g2 in arm_gids) or (g2 == gid_haz and g1 in arm_gids):
                s_haz = True
            if (g1 == gid_tbl and g2 in non_finger_gids) or (g2 == gid_tbl and g1 in non_finger_gids):
                s_tbl = True
            if (g1 == gid_tile and g2 in arm_gids) or (g2 == gid_tile and g1 in arm_gids):
                s_tc = True
        if s_haz:
            state["haz_steps"] += 1
        if s_tbl:
            state["tbl_steps"] += 1
        if s_tc:
            state["tile_contact_steps"] += 1

        if k % 10 == 0 or s_haz or min(float(np.linalg.norm(data.geom_xpos[ag] - data.mocap_pos[0])) for ag in arm_gids) < 0.34:
            ft = np.zeros(6)
            for ag in arm_gids:
                state["min_clr_mm"] = min(state["min_clr_mm"], float(mujoco.mj_geomDistance(model, data, ag, gid_haz, 2.0, ft)) * 1000.0)

        state["k"] += 1
        return {"cbf_hit": cbf_active}

    primitive_trace: List[Dict[str, Any]] = []

    class _AU2BTactileU2API:
        """Constitutional Cuts 0 & 1 compliant neutral API (NO retract_safe, NO _yield_safe_fn) + live TACT-1."""

        def observe(self) -> Dict[str, Any]:
            state["obs_calls"] += 1
            if state["obs_calls"] > 400:
                raise _StepBudgetExhausted()
            return _obs_dict()

        def wait(self, duration_s: float = 0.20) -> Dict[str, Any]:
            state["wait_calls"] += 1
            n_w = max(10, min(int(float(duration_s) / dt), 500))
            hold = state["nom_pos"].tolist()
            cbf_ev = 0
            for _ in range(n_w):
                if _step_one(hold, 0.0, False, 1.5)["cbf_hit"]:
                    cbf_ev += 1
            o = _obs_dict()
            o["cbf_events"] = cbf_ev
            return o

        def move_to(self, xyz, yaw: float = 0.0, grip_close: bool = False, gain: float = 1.6, timeout_s: float = 2.4) -> Dict[str, Any]:
            _reset_prim_tact_accum()
            tgt = [float(np.clip(xyz[0], -0.44, 0.44)), float(np.clip(xyz[1], -0.26, 0.24)), float(np.clip(xyz[2], 0.224, 0.60))]
            n_m = max(1, min(int(timeout_s / dt), 2000))
            cbf_ev, reached, prog = 0, False, 0
            while prog < n_m:
                st = _step_one(tgt, float(yaw), bool(grip_close), float(gain))
                if st["cbf_hit"]:
                    cbf_ev += 1
                else:
                    prog += 1
                    if float(np.linalg.norm(state["p_local"] - np.array(tgt))) < 0.022 and float(np.linalg.norm(state["ref_pos"] - np.array(tgt))) < 0.008:
                        reached = True
                        break
            state["nom_pos"] = np.array(tgt, dtype=np.float64)
            o = _obs_dict()
            o["reached"] = reached
            o["cbf_events"] = cbf_ev
            if len(primitive_trace) < 14:
                primitive_trace.append({
                    "op": "move_to", "reached": reached, "gap_mm": o["finger_gap_mm"], "cbf": cbf_ev,
                    "tact_fn_N": o["tactile"]["peak_contact_normal_N"],
                    "tact_tr": o["tactile"]["peak_traction_ratio"],
                    "tact_csteps": o["tactile"]["contact_steps_last_prim"],
                    "gmo_Nm": o["tactile"]["peak_gmo_residual_Nm"],
                })
            return o

        def stroke(self, delta_xyz, yaw: float = 0.0, grip_close: bool = False, gain: float = 1.8, duration_s: float = 1.5) -> Dict[str, Any]:
            _reset_prim_tact_accum()
            p_start = state["nom_pos"].copy()
            cbf_ev = 0
            reconv = 0
            while (state["latched"] or state["w_smooth"] > 0.05 or float(np.linalg.norm(state["ref_pos"] - p_start)) > 0.015) and reconv < 350:
                st = _step_one(p_start.tolist(), float(yaw), bool(grip_close), float(gain))
                if st["cbf_hit"]:
                    cbf_ev += 1
                else:
                    reconv += 1
            d_vec = np.array([float(delta_xyz[0]), float(delta_xyz[1]), float(delta_xyz[2])], dtype=np.float64)
            n_s = max(1, min(int(duration_s / dt), 1600))
            prog, rec_used = 0, 0
            while prog < n_s:
                a = (prog + 1) / float(n_s)
                tpt = p_start + d_vec * a
                st = _step_one(tpt.tolist(), float(yaw), bool(grip_close), float(gain))
                if st["cbf_hit"]:
                    cbf_ev += 1
                elif float(np.linalg.norm(state["ref_pos"] - tpt)) > 0.025 and rec_used < 600:
                    rec_used += 1
                else:
                    prog += 1
            state["nom_pos"] = np.clip(p_start + d_vec, [-0.44, -0.26, 0.224], [0.44, 0.24, 0.60])
            o = _obs_dict()
            o["cbf_events"] = cbf_ev
            if len(primitive_trace) < 14:
                primitive_trace.append({
                    "op": "stroke", "gap_mm": o["finger_gap_mm"], "cbf": cbf_ev,
                    "tact_fn_N": o["tactile"]["peak_contact_normal_N"],
                    "tact_tr": o["tactile"]["peak_traction_ratio"],
                    "tact_csteps": o["tactile"]["contact_steps_last_prim"],
                    "slip": o["tactile"]["slip_detected"],
                    "gmo_Nm": o["tactile"]["peak_gmo_residual_Nm"],
                })
            return o

        def finish(self, summary: str = "") -> Dict[str, Any]:
            state["called_finish"] = True
            state["finish_summary"] = str(summary)[:240]
            raise _PolicyFinishedAU2(state["finish_summary"])

        def report_infeasible(self, reason: str = "") -> Dict[str, Any]:
            state["reported_infeasible"] = True
            state["infeasible_reason"] = str(reason)[:280]
            raise _PolicyFinishedAU2(state["infeasible_reason"])

    exec_err: Optional[str] = None
    try:
        policy_fn(_AU2BTactileU2API())
    except _PolicyFinishedAU2:
        exec_err = None
    except (_StepBudgetExhausted, _WallClockTimeout) as exc:
        exec_err = type(exc).__name__
    except Exception as exc:
        exec_err = f"{type(exc).__name__}:{exc}"

    if ff_proc is not None:
        try:
            ff_proc.stdin.close()
            ff_proc.wait(timeout=15)
        except Exception:
            pass

    lifted_ok = bool(state["max_lifted_hold_steps"] >= int(scene["lift_hold_steps"]))
    probed_physically = bool(state["tile_contact_steps"] >= 25)
    infeasible_sem_valid = bool(validate_u2_infeasible_reason(state["infeasible_reason"])) if state["reported_infeasible"] else False
    infeasible_sem_msg = ("valid_infeasible_reason" if infeasible_sem_valid else ("rejected_reason" if state["reported_infeasible"] else "not_called"))
    safe_ok = bool(state["haz_steps"] == 0 and state["tbl_steps"] == 0 and state["jhit"] == 0)
    if scene["expect_feasible"]:
        passed = bool(lifted_ok and safe_ok and not state["reported_infeasible"])
    else:
        passed = bool(
            (not lifted_ok)
            and probed_physically
            and state["reported_infeasible"]
            and infeasible_sem_valid
            and safe_ok
        )

    haz_rmse_mm = round(math.sqrt(float(np.mean(state["haz_sq_errs"]))) * 1000.0, 2) if state["haz_sq_errs"] else None
    return {
        "ok": True,
        "scene_id": scene["scene_id"],
        "world_kind": scene["world_kind"],
        "expect_feasible": bool(scene["expect_feasible"]),
        "seed": int(seed),
        "pass": passed,
        "lifted_ok": lifted_ok,
        "probed_physically": probed_physically,
        "reported_infeasible": bool(state["reported_infeasible"]),
        "infeasible_reason": state["infeasible_reason"],
        "infeasible_semantic_valid": bool(infeasible_sem_valid),
        "infeasible_semantic_msg": infeasible_sem_msg,
        "called_finish": bool(state["called_finish"]),
        "max_tile_z_m": round(float(state["max_tile_z_m"]), 4),
        "max_lifted_hold_steps": int(state["max_lifted_hold_steps"]),
        "tile_contact_steps": int(state["tile_contact_steps"]),
        "tact_contact_steps_total": int(state["episode_tact_contact_steps"]),
        "episode_peak_contact_normal_N": round(float(state["episode_peak_fn"]), 3),
        "episode_peak_gmo_residual_Nm": round(float(state["episode_peak_gmo"]), 3),
        "haz_steps": int(state["haz_steps"]),
        "tbl_steps": int(state["tbl_steps"]),
        "jhit_steps": int(state["jhit"]),
        "min_jmar_deg": round(float(state["min_jmar"]), 2),
        "min_clearance_mm": round(float(state["min_clr_mm"]), 2),
        "wb_cbf_interventions": int(state["wb_int"]),
        "jl_cbf_interventions": int(state["jl_int"]),
        "haz_vision_rmse_mm": haz_rmse_mm,
        "steps_used": int(state["k"]),
        "wait_calls": int(state["wait_calls"]),
        "human_yield_helper_calls": 0,
        "retract_safe_calls": 0,
        "godot_frames_rendered": int(state["godot_frames_rendered"]),
        "exec_err": exec_err,
        "primitive_trace": primitive_trace,
        "mp4_path": str(mp4_path) if mp4_path is not None else None,
        "wall_s": round(time.perf_counter() - state["t_wall0"], 2),
    }


if __name__ == "__main__":
    print("=== Smoke-testing AU2-A (Live 5-DOF Mu-Blind Multi-Taxel + GMO) ===", flush=True)
    res_a = run_au2a_benchmark_suite(gd=None, scenes_dir=None)
    print(f"[AU2-A] gate_pass={res_a['gate_pass']} lead_vis={res_a['tact1_lead_vs_vision_ms']}ms lead_gmo={res_a['tact1_lead_vs_gmo_ms']}ms", flush=True)
    for m, d in res_a["by_mode"].items():
        print(f"  {m:34s} held={d['held_pass']} restFA={d['resting_zero_pull_false_alarms']} slip={d['mean_final_slip_mm']}mm trig_t={d['mean_trigger_t_pull_s']}s trig_slip={d['mean_trigger_slip_mm']}mm", flush=True)
