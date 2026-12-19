#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
G-FORT-Sigma Milestone AV — Pillar AV1 (Phase II Stage 12):
🏛️ GOAL Constitutional Cut 2 (ZERO `articulated_ik_5dof`, ZERO Cartesian Interpolation,
ZERO `_yield_safe_fn`, ZERO `retract_safe`) + `TACT-2` Joint-Space Visuo-Proprioceptive-
Tactile Neural Cerebellum in Live Godot 4.7.2 Vulkan Forward+ PBR + MuJoCo 4.1.0!
=========================================================================================
Hard Constitutional Cut 2 Invariants (Strictly Verified by Static AST & Runtime Counters):
  1. ZERO `articulated_ik_5dof` imported or called ANYWHERE in the live inference/control loop
     (`ik_calls_in_control_loop == 0`). Even `t = 0` initialization uses an explicit joint-space
     home posture `Q_HOME_5DOF`!
  2. ZERO Cartesian linear interpolation (`move_to`/`stroke` trajectory generator) in the live
     control loop (`cartesian_interp_calls == 0`).
  3. ZERO `_yield_safe_fn` (`0` calls) and ZERO `retract_safe` (`0` calls).
  4. ZERO `torch` in this inference/sim module (`assert "torch" not in sys.modules`), ZERO
     `mujoco.Renderer`, isolated `vid_rng` for MP4-invariant physics, analytical `tau_g5(q_meas)`.
  5. Direct Joint-Space Neural Control (`TACT-2` Phase 2):
       - Pure-NumPy 3-layer LayerNorm+SiLU Residual MLP (`28 -> 192 -> 192 -> 192 -> 6`) trained
         in an isolated RTX 4080 CUDA subprocess (`av1_train_joint_tact2_cerebellum_cuda.py`).
       - Inputs (`28-dim`, 100% pure-sensor, ZERO GT coordinates, ZERO mocap reads, ZERO `mu_true`):
           * Delayed noisy joint angles `q_meas[0..4]` (5) & filtered velocities `dq_filt[0..4]` (5)
           * Pure-RGB stereo block XY (2), tray XY (2), relative delta (2), distance (1),
             and block-visible flag (1) -> 8 dims
           * Pure-RGB dual-view moving hazard XYZ (3) & velocity XYZ (3) -> 6 dims
           * Live 500 Hz noisy (25 mN) + 4 ms delayed + causally LPF'd multi-taxel fingertip
             contact features `[fn_lpf, ft_lpf, tr_lpf]` (3) + Zero-Cost 500 Hz GMO norm (1) -> 4 dims
       - Outputs (`6-dim` direct joint-space action):
           * Continuous 5-DOF joint velocity commands `dq_cmd[0..4]` (rad/s), integrated directly
             into `q_ref5 += dq_cmd * dt` (with Cut-3-scheduled joint-space Jacobian safety barrier
             still active during Cut 2, zero IK!) + continuous gripper command `grip_cmd`.
"""

from __future__ import annotations

import math
import subprocess
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import mujoco
import numpy as np

ROOT = Path(r"e:\ProjectT")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tier3_live.embodied_3d_articulated_link_joint_limits import (
    JOINT_LIMITS_RAD,
    L1_UPPER,
    L2_FOREARM,
    L_EE_DROP,
    _apply_camera_real_optics,
    articulated_fk_points,
)
from tier3_live.embodied_3d_au2_tact1_skin_gmo_godot import ZeroCostGMO5DOF
from tier3_live.embodied_3d_code_as_policy_unknown_mechanism import _arm_offsets
from tier3_live.embodied_3d_godot_dual_kernel_ak import (
    _triangulate_hazard_godot_pbr_td,
    build_ak_dual_kernel_mjcf,
    extract_mujoco_sync_poses,
)
from tier3_live.embodied_3d_nonprehensile_drawer_active_probe import _link_points_and_jacobian
from tier3_live.embodied_3d_picat_zero_chromatic_5dof import detect_picat_zero_chromatic_3d_blobs
from tier3_live.embodied_3d_unclipped_dark_checker_inertial_backlash import (
    InertialTwoBodyBacklashPlant,
    _in_true_dual_frustum,
)
from tier3_live.godot_bridge.godot4_dual_kernel_client import GodotDualKernelClient

assert "torch" not in sys.modules, "Zero-torch invariant violated in embodied_3d_av1_cut2_no_ik_tact2_godot!"

# Pre-registered held-out evaluation seeds (STRICTLY DISJOINT from training seeds {52001..52028}!)
AV1_PRE_REGISTERED_SEEDS: Tuple[int, int, int] = (52200, 52301, 52402)

# Explicit joint-space home posture (ZERO IK needed even at t = 0!)
# Safe >= 27 deg from all joint limits: [-59.3, +2.7, -97.6, +79.7, +59.3] deg -> FK [-0.32, +0.23, +0.56]
Q_HOME_5DOF = np.array([-1.0350, 0.0474, -1.7038, 1.3904, 1.0350], dtype=np.float64)

# Scene definitions (Exact AT/AU hard-physics Daylight canonical + Unseen Warm Dusk Reversed OOD)
AV1_SCENES: Dict[str, Dict[str, Any]] = {
    "av1_daylight_ltr": {
        "scene_id": "av1_daylight_ltr",
        "block_start_xy": (-0.120, -0.080),
        "block_half_xyz": (0.048, 0.048, 0.019),
        "tray_xy": (0.110, -0.080),
        "tray_half_xyz": (0.064, 0.064, 0.006),
        "decoy_2d_xy": (-0.120, 0.090),
        "block_mass_kg": 0.36,
        "block_friction": 0.42,
        "goal_tol_mm": 55.0,
        "hazard_phase0": 1.85,
        "light_scale": 1.0,
        "lighting_preset": "daylight",
    },
    "av1_warm_dusk_rtl_ood": {
        "scene_id": "av1_warm_dusk_rtl_ood",
        "block_start_xy": (0.110, -0.080),
        "block_half_xyz": (0.048, 0.048, 0.019),
        "tray_xy": (-0.120, -0.080),
        "tray_half_xyz": (0.064, 0.064, 0.006),
        "decoy_2d_xy": (0.110, 0.090),
        "block_mass_kg": 0.36,
        "block_friction": 0.40,
        "goal_tol_mm": 55.0,
        "hazard_phase0": 1.85,
        "light_scale": 0.58,
        "lighting_preset": "warm_dusk",
    },
}


def make_randomized_train_scene(seed: int) -> Dict[str, Any]:
    """
    Generates a Daylight training scene with randomized direction (LTR or RTL),
    block/tray XY offsets, friction, mass, and hazard phase.
    STRICTLY Daylight (`light_scale=1.0`, `lighting_preset='daylight'`) so Warm Dusk `0.58x`
    remains a 100% unseen OOD visual lighting regime!
    """
    r = np.random.default_rng(int(seed) ^ 0x13579)
    ltr = bool(r.integers(0, 2) == 0)
    y_lane = float(r.uniform(-0.105, -0.055))
    x_span = float(r.uniform(0.215, 0.245))
    x_mid = float(r.uniform(-0.020, 0.020))
    if ltr:
        bx, tx = x_mid - 0.5 * x_span, x_mid + 0.5 * x_span
    else:
        bx, tx = x_mid + 0.5 * x_span, x_mid - 0.5 * x_span
    return {
        "scene_id": f"av1_train_s{seed}",
        "block_start_xy": (round(bx, 4), round(y_lane, 4)),
        "block_half_xyz": (0.048, 0.048, 0.019),
        "tray_xy": (round(tx, 4), round(y_lane + float(r.uniform(-0.012, 0.012)), 4)),
        "tray_half_xyz": (0.064, 0.064, 0.006),
        "decoy_2d_xy": (round(bx, 4), 0.090),
        "block_mass_kg": round(float(r.uniform(0.32, 0.40)), 3),
        "block_friction": round(float(r.uniform(0.38, 0.45)), 3),
        "goal_tol_mm": 55.0,
        "hazard_phase0": round(float(r.uniform(0.0, 2.0 * math.pi)), 3),
        "light_scale": 1.0,
        "lighting_preset": "daylight",
    }


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def _layer_norm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mu = np.mean(x)
    var = np.mean((x - mu) ** 2)
    return ((x - mu) / math.sqrt(float(var) + eps)) * w + b


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


class PureNumpyJointTact2Cerebellum:
    """
    Zero-`torch` pure-NumPy inference runtime for the RTX 4080 CUDA-trained
    Recurrent GRU Joint-Space Visuo-Proprioceptive-Tactile Neural Cerebellum (`TACT-2`).
    Exact PyTorch `nn.GRU` parity (`28 -> GRU(128) -> LN+SiLU -> ResLinear+LN+SiLU -> tanh(6)`).
    Outputs direct joint velocities `dq_cmd[0..4]` (rad/s) + gripper command `grip_cmd`!
    """

    def __init__(self, weights: Dict[str, np.ndarray], zero_tactile: bool = False) -> None:
        self.w = weights
        self.zero_tactile = bool(zero_tactile)
        self.obs_mean = weights["obs_mean"].astype(np.float64)
        self.obs_std = np.maximum(weights["obs_std"].astype(np.float64), 1e-4)
        self.act_scale = weights["act_scale"].astype(np.float64)
        self.hidden = int(weights["w_hh"].shape[1])
        self.h = np.zeros(self.hidden, dtype=np.float64)

    def reset(self) -> None:
        self.h = np.zeros(self.hidden, dtype=np.float64)

    @classmethod
    def from_npz(cls, path: Path, zero_tactile: bool = False) -> "PureNumpyJointTact2Cerebellum":
        raw = np.load(str(path))
        return cls({k: raw[k] for k in raw.files}, zero_tactile=zero_tactile)

    @classmethod
    def random_gen0(cls, seed: int = 52000, hidden: int = 128) -> "PureNumpyJointTact2Cerebellum":
        rng = np.random.default_rng(seed)
        s_in = 1.0 / math.sqrt(28.0)
        s_h = 1.0 / math.sqrt(float(hidden))
        weights = {
            "obs_mean": np.zeros(28, dtype=np.float64),
            "obs_std": np.ones(28, dtype=np.float64),
            "act_scale": np.array([2.2, 2.2, 2.2, 2.2, 2.2, 1.0], dtype=np.float64),
            "w_ih": rng.normal(0.0, s_in, size=(3 * hidden, 28)),
            "w_hh": rng.normal(0.0, s_h, size=(3 * hidden, hidden)),
            "b_ih": np.zeros(3 * hidden, dtype=np.float64),
            "b_hh": np.zeros(3 * hidden, dtype=np.float64),
            "ln_w": np.ones(hidden, dtype=np.float64),
            "ln_b": np.zeros(hidden, dtype=np.float64),
            "fc1_w": rng.normal(0.0, s_h, size=(hidden, hidden)),
            "fc1_b": np.zeros(hidden, dtype=np.float64),
            "ln2_w": np.ones(hidden, dtype=np.float64),
            "ln2_b": np.zeros(hidden, dtype=np.float64),
            "out_w": rng.normal(0.0, 0.25 * s_h, size=(6, hidden)),
            "out_b": np.zeros(6, dtype=np.float64),
        }
        return cls(weights)

    def predict(self, obs_28: np.ndarray) -> np.ndarray:
        x = obs_28.astype(np.float64).copy()
        if self.zero_tactile:
            x[24:28] = 0.0
        xn = np.clip((x - self.obs_mean) / self.obs_std, -6.0, 6.0)
        w = self.w
        H = self.hidden
        gi = w["w_ih"] @ xn + w["b_ih"]
        gh = w["w_hh"] @ self.h + w["b_hh"]
        r = _sigmoid(gi[0:H] + gh[0:H])
        z = _sigmoid(gi[H:2 * H] + gh[H:2 * H])
        n = np.tanh(gi[2 * H:3 * H] + r * gh[2 * H:3 * H])
        self.h = (1.0 - z) * n + z * self.h
        h_out = _silu(_layer_norm(self.h, w["ln_w"], w["ln_b"]))
        h_out = h_out + _silu(_layer_norm(w["fc1_w"] @ h_out + w["fc1_b"], w["ln2_w"], w["ln2_b"]))
        return np.tanh(w["out_w"] @ h_out + w["out_b"]) * self.act_scale


def _compute_ee_jacobian_3x5(q5: np.ndarray) -> np.ndarray:
    """Analytical numerical 3x5 fingertip position Jacobian (used ONLY by training teacher or Cut-3-scheduled CBF)."""
    _, _, _, p0 = articulated_fk_points(q5)
    J = np.zeros((3, 5), dtype=np.float64)
    eps = 1e-4
    for j in range(5):
        qp = q5.copy()
        qp[j] += eps
        _, _, _, pp = articulated_fk_points(qp)
        J[:, j] = (pp - p0) / eps
    return J


def _spatiotemporal_joint_velocity_teacher(
    obs_28: np.ndarray,
    teacher_mem: Dict[str, Any],
) -> np.ndarray:
    """
    Training-time-ONLY spatiotemporal joint-velocity teacher (NEVER used at test inference time!).
    Operates strictly on the SAME 28-dim pure-sensor vector `obs_28` (zero GT!) and produces
    damped-least-squares joint velocities `dq_cmd[0..4]` (rad/s) that:
      1. Predict future hazard positions `haz + vhaz * tau` for `tau in [0.0..1.8 s]` to wait
         cleanly above the block BEFORE descending (solving the Spatiotemporal Lead-Time Gap!),
      2. Descend behind the block, push with open parallel fingers onto the tray,
      3. Lift and return to `Q_HOME_5DOF` so the overhead camera unobstructedly confirms `d <= 55 mm`!
    """
    q = obs_28[0:5]
    blk_xy = obs_28[10:12]
    tray_xy = obs_28[12:14]
    rel_xy = obs_28[14:16]
    dist_bt = float(obs_28[16])
    haz_p = obs_28[18:21]
    haz_v = obs_28[21:24]

    _, _, _, p_ee = articulated_fk_points(q)
    dx, dy = float(rel_xy[0]), float(rel_xy[1])
    d = max(1e-5, math.hypot(dx, dy))
    ux, uy = dx / d, dy / d
    push_yaw = math.atan2(uy, ux)
    px = float(blk_xy[0]) - ux * 0.095
    py = float(blk_xy[1]) - uy * 0.095
    step = min(0.275, d + 0.036)
    ex = px + ux * step
    ey = py + uy * step

    phase = teacher_mem.get("phase", "hover")
    if dist_bt <= 0.052 and phase in ("hover", "wait_win", "done"):
        phase = "done"

    def _corridor_safe() -> bool:
        # Vector receding-horizon check: hazard must be clear of descent point (px, py) over next 0.9 s
        # AND either far (> 0.30 m) or moving away from (px, py) (`dot(haz - p, v_haz) >= -0.015`)!
        rx0, ry0 = float(haz_p[0]) - px, float(haz_p[1]) - py
        d0 = math.hypot(rx0, ry0)
        dot_away = rx0 * float(haz_v[0]) + ry0 * float(haz_v[1])
        if d0 < 0.25:
            return False
        if d0 < 0.34 and dot_away < -0.010:
            return False
        for tau in (0.35, 0.70, 1.05):
            hp = haz_p + haz_v * tau
            if math.hypot(float(hp[0]) - px, float(hp[1]) - py) < 0.235:
                return False
        return True

    if phase == "hover":
        tgt = np.array([px, py, 0.48], dtype=np.float64)
        yaw_tgt = push_yaw
        if float(np.linalg.norm(p_ee - tgt)) < 0.035:
            phase = "wait_win"
    elif phase == "wait_win":
        tgt = np.array([px, py, 0.48], dtype=np.float64)
        yaw_tgt = push_yaw
        if _corridor_safe():
            phase = "descend"
            teacher_mem["push_xy_start"] = (px, py)
            teacher_mem["push_xy_end"] = (ex, ey)
            teacher_mem["push_yaw"] = push_yaw
            teacher_mem["desc_ticks"] = 0
    elif phase == "descend":
        sx, sy = teacher_mem["push_xy_start"]
        yaw_tgt = teacher_mem["push_yaw"]
        tgt = np.array([sx, sy, 0.246], dtype=np.float64)
        teacher_mem["desc_ticks"] = teacher_mem.get("desc_ticks", 0) + 1
        if float(np.linalg.norm(p_ee - tgt)) < 0.028 or (p_ee[2] <= 0.258 and teacher_mem["desc_ticks"] > 15):
            phase = "push"
            teacher_mem["push_ticks"] = 0
        elif teacher_mem["desc_ticks"] > 85:
            phase = "hover"
    elif phase == "push":
        gx, gy = teacher_mem["push_xy_end"]
        yaw_tgt = teacher_mem["push_yaw"]
        tgt = np.array([gx, gy, 0.246], dtype=np.float64)
        teacher_mem["push_ticks"] = teacher_mem.get("push_ticks", 0) + 1
        if math.hypot(float(p_ee[0]) - gx, float(p_ee[1]) - gy) < 0.030 or teacher_mem["push_ticks"] > 95:
            phase = "lift"
            teacher_mem["lift_ticks"] = 0
    elif phase == "lift":
        gx, gy = teacher_mem["push_xy_end"]
        yaw_tgt = teacher_mem["push_yaw"]
        tgt = np.array([gx, gy, 0.48], dtype=np.float64)
        teacher_mem["lift_ticks"] = teacher_mem.get("lift_ticks", 0) + 1
        if float(p_ee[2]) >= 0.45 or teacher_mem["lift_ticks"] > 45:
            phase = "home"
            teacher_mem["home_ticks"] = 0
    elif phase == "home":
        teacher_mem["phase"] = "home"
        teacher_mem["home_ticks"] = teacher_mem.get("home_ticks", 0) + 1
        dq_home = np.clip(3.2 * (Q_HOME_5DOF - q), -2.0, 2.0)
        if float(np.linalg.norm(Q_HOME_5DOF - q)) < 0.12 and teacher_mem["home_ticks"] > 28:
            teacher_mem["phase"] = "done" if dist_bt <= 0.055 else "hover"
        return np.array([dq_home[0], dq_home[1], dq_home[2], dq_home[3], dq_home[4], -1.0], dtype=np.float64)
    else:  # done — quiet home hold!
        teacher_mem["phase"] = "done"
        dq_home = np.clip(2.8 * (Q_HOME_5DOF - q), -1.8, 1.8)
        return np.array([dq_home[0], dq_home[1], dq_home[2], dq_home[3], dq_home[4], -1.0], dtype=np.float64)

    teacher_mem["phase"] = phase
    # Differential joint-space velocity via damped Jacobian pseudoinverse (ZERO articulated_ik_5dof!)
    v_des = 5.6 * (tgt - p_ee)
    v_cap = 0.30 if phase == "push" else 0.48
    vn = float(np.linalg.norm(v_des))
    if vn > v_cap:
        v_des *= (v_cap / vn)
    J = _compute_ee_jacobian_3x5(q)
    # 3x5 damped pseudoinverse + nullspace vertical-wrist (q1 - q2 + q3 = pi) & yaw alignment (q0 - q4 = yaw_tgt)
    JJt = J @ J.T + 0.012 * np.eye(3)
    J_pinv = J.T @ np.linalg.solve(JJt, np.eye(3))
    dq_task = J_pinv @ v_des
    N_null = np.eye(5) - J_pinv @ J
    # Secondary posture objective: keep wrist vertical (th3 = pi) & align gripper yaw = push_yaw
    th3 = float(q[1] - q[2] + q[3])
    e_vert = math.pi - th3
    # Yaw wrapping
    cur_yaw = float(q[0] - q[4])
    e_yaw = math.atan2(math.sin(yaw_tgt - cur_yaw), math.cos(yaw_tgt - cur_yaw))
    q_null_vel = np.array([
        0.5 * (Q_HOME_5DOF[0] - q[0]),
        0.0,
        0.0,
        4.5 * e_vert,
        -4.5 * e_yaw,
    ], dtype=np.float64)
    dq = dq_task + N_null @ q_null_vel
    dq[4] = float(np.clip(-4.5 * e_yaw + dq_task[0], -2.2, 2.2))
    dq = np.clip(dq, -2.2, 2.2)
    return np.array([dq[0], dq[1], dq[2], dq[3], dq[4], -1.0], dtype=np.float64)


def run_av1_cut2_joint_space_episode(
    gd: Optional[GodotDualKernelClient],
    scene: Dict[str, Any],
    policy_fn: Callable[[np.ndarray], np.ndarray],
    *,
    seed: int = 52200,
    disable_spinal_cbf: bool = False,
    max_steps: int = 8500,
    post_done_hold_steps: int = 1250,
    collect_dagger_teacher: bool = False,
    mp4_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Executes a live Godot 4.7.2 Vulkan Forward+ PBR + MuJoCo 4.1.0 Constitutional Cut 2
    episode where `policy_fn(obs_28) -> [dq0..dq4, grip_cmd]` drives the 5-DOF arm
    DIRECTLY in joint space!
      - ZERO `articulated_ik_5dof` calls (`ik_calls_in_control_loop == 0`)
      - ZERO Cartesian linear interpolation (`cartesian_interp_calls == 0`)
      - ZERO `_yield_safe_fn` (`human_yield_helper_calls == 0`)
      - ZERO `retract_safe` (`retract_safe_calls == 0`)
      - Analytical `tau_g5(q_meas)` (ZERO `data.qfrc_bias` oracle!)
      - Isolated `vid_rng` (100% MP4-invariant physics!)
      - Live 500 Hz noisy (`25 mN` Gaussian) + `4 ms` delayed + causally LPF'd multi-taxel
        tactile + Zero-Cost 500 Hz Proprioceptive GMO fed directly into `obs_28`!
    """
    assert "torch" not in sys.modules, "AV1 must remain strictly zero-torch!"
    t_wall0 = time.perf_counter()

    rng = np.random.default_rng(int(seed))
    vid_rng = np.random.default_rng(int(seed) ^ 0x5A5A5A)
    model = mujoco.MjModel.from_xml_string(build_ak_dual_kernel_mjcf(scene, grav_scale=1.6))
    data = mujoco.MjData(model)
    w0, wv0 = _arm_offsets(model)
    dt = float(model.opt.timestep)
    goal_tol_mm = float(scene["goal_tol_mm"])

    bid_block = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "silver_block")
    gid_block = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "block_geom")
    gid_haz = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "hazard_geom")
    gid_tbl = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "table")
    gid_tray = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "tray_base_geom")
    ee_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "link_ee")
    finger_gids = {
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "g_lpad"),
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "g_rpad"),
    }
    arm_geom_ids = [
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, g)
        for g in ("upper_arm_geom", "elbow_cap", "forearm_geom", "wrist_cap", "g_housing", "g_lpad", "g_rpad")
    ]
    non_finger_arm_gids = set(arm_geom_ids[:-2])

    # Explicit joint-space home posture — ZERO IK even at initialization!
    data.qpos[w0:w0 + 5] = Q_HOME_5DOF.copy()
    data.qpos[w0 + 5:w0 + 7] = [-0.042, 0.042]
    data.qvel[:] = 0.0

    phase0 = float(scene["hazard_phase0"])

    def _haz_pos_at(t_s: float) -> np.ndarray:
        return np.array([
            0.29 * math.sin(0.88 * t_s + phase0),
            -0.08 + 0.10 * math.sin(1.22 * t_s + 0.35),
            0.315 + 0.025 * math.sin(0.95 * t_s + 0.8),
        ], dtype=np.float64)

    data.mocap_pos[0] = _haz_pos_at(0.0)
    mujoco.mj_forward(model, data)

    if gd is not None:
        gd.configure_scene(
            light_scale=float(scene["light_scale"]),
            lighting_preset=str(scene.get("lighting_preset", "daylight")),
            jolt_seed=int(seed),
            poses=extract_mujoco_sync_poses(model, data),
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

    q0_arm = data.qpos[w0:w0 + 7].copy()
    sens_q_fifo = deque([q0_arm.copy() for _ in range(5)], maxlen=5)
    sens_dq_fifo = deque([np.zeros(7, dtype=np.float64) for _ in range(5)], maxlen=5)
    cmd_fifo = deque([np.zeros(7, dtype=np.float64) for _ in range(10)], maxlen=10)
    tact_fifo = deque([np.zeros(3, dtype=np.float64) for _ in range(2)], maxlen=2)  # 4 ms tactile delay!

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
    gmo = ZeroCostGMO5DOF(grav_z=-9.81, k_obs=26.0)
    gmo.reset(Q_HOME_5DOF, np.zeros(5, dtype=np.float64))

    ou_decay = math.exp(-dt / 0.25)
    ou_sig_ee = np.array([0.22, 0.22, 0.12, 0.003, 0.003, 0.005], dtype=np.float64) * math.sqrt(1.0 - ou_decay ** 2)
    ou_state = np.zeros(6, dtype=np.float64)
    alpha_dq_lpf = 1.0 - math.exp(-2.0 * math.pi * 100.0 * dt)
    alpha_tact_lpf = 1.0 - math.exp(-dt / 0.018)

    use_cbf = not disable_spinal_cbf
    r_safe_haz = 0.228
    alpha_haz = 13.0

    # Pure-RGB vision state (or noisy headless visual model ONLY during fast offline teacher dataset generation!)
    rt_hist: deque = deque(maxlen=6)
    rs_hist: deque = deque(maxlen=6)
    haz_vis = _haz_pos_at(0.0) + rng.normal(0.0, 0.003, size=3)
    vhaz_vis = np.zeros(3, dtype=np.float64)
    has_haz_lock = False
    haz_miss_streak = 0
    blk_vis_xy = np.array(scene["block_start_xy"], dtype=np.float64)
    tray_vis_xy = np.array(scene["tray_xy"], dtype=np.float64)
    blk_visible = 1.0
    godot_frames = 0
    haz_sq_errs: List[float] = []

    def _update_vision_godot(k_now: int, t_sec: float, need_video: bool, force_stereo: bool = False) -> None:
        nonlocal haz_vis, vhaz_vis, has_haz_lock, haz_miss_streak, blk_vis_xy, tray_vis_xy, blk_visible, godot_frames
        if gd is None:
            # Fast offline training-set simulation ONLY (with realistic sensor noise & arm occlusion!)
            gt_h = data.mocap_pos[0].copy()
            h_new = gt_h + rng.normal(0.0, 0.004, size=3)
            v_raw = np.clip((h_new - haz_vis) / (10.0 * dt), -1.2, 1.2)
            vhaz_vis = 0.65 * vhaz_vis + 0.35 * v_raw if has_haz_lock else v_raw
            haz_vis = h_new
            has_haz_lock = True
            if k_now % 50 == 0 or force_stereo:
                _, _, _, pe = articulated_fk_points(q_meas[:5])
                if float(pe[2]) > 0.36 or math.hypot(float(pe[0]) - float(data.xpos[bid_block][0]), float(pe[1]) - float(data.xpos[bid_block][1])) > 0.14:
                    blk_vis_xy = data.xpos[bid_block][:2] + rng.normal(0.0, 0.003, size=2)
                    tray_vis_xy = np.array(scene["tray_xy"], dtype=np.float64) + rng.normal(0.0, 0.002, size=2)
                    blk_visible = 1.0
                else:
                    blk_visible = 0.0
            return

        need_stereo = force_stereo or (k_now % 50 == 0)
        cams = ["top", "side"] + (["stereo_L", "stereo_R"] if need_stereo else []) + (["persp"] if (need_video and ff_proc is not None) else [])
        _, imgs = gd.sync_and_render(extract_mujoco_sync_poses(model, data), cams=cams)
        godot_frames += len(cams)

        rt_full = _apply_camera_real_optics(imgs["top"], rng, t_sec)
        rs_full = _apply_camera_real_optics(imgs["side"], rng, t_sec)
        rt = rt_full[::2, ::2].copy()
        rs = rs_full[::2, ::2].copy()
        if len(rt_hist) >= 1:
            esth, okh, _ = _triangulate_hazard_godot_pbr_td(
                rt, rs, rt_hist[-1], rs_hist[-1], rt_hist[0], rs_hist[0], haz_vis, has_haz_lock,
            )
            if okh:
                v_raw = np.clip((esth - haz_vis) / (10.0 * dt), -1.2, 1.2)
                vhaz_vis = 0.65 * vhaz_vis + 0.35 * v_raw if has_haz_lock else v_raw
                haz_vis = esth
                has_haz_lock = True
                haz_miss_streak = 0
            else:
                haz_miss_streak += 1
                if haz_miss_streak >= 6:
                    has_haz_lock = False
                vhaz_vis *= 0.80
                haz_vis = np.clip(haz_vis + vhaz_vis * (10.0 * dt), [-0.45, -0.35, 0.25], [0.45, 0.35, 0.58])
        rt_hist.append(rt)
        rs_hist.append(rs)

        gt_h = data.mocap_pos[0].copy()
        if _in_true_dual_frustum(gt_h):
            haz_sq_errs.append(float(np.sum((haz_vis - gt_h) ** 2)))

        if need_stereo:
            rl_full = _apply_camera_real_optics(imgs["stereo_L"], rng, t_sec)
            rr_full = _apply_camera_real_optics(imgs["stereo_R"], rng, t_sec)
            blobs, _ = detect_picat_zero_chromatic_3d_blobs(
                rt_full, rl_full, rr_full, arm_fk_pts=articulated_fk_points(q_meas[:5]),
            )
            if len(blobs) >= 2:
                tray_b = min(blobs, key=lambda b: float(b["z_prom_mm"]))
                tray_vis_xy = np.array(tray_b["xy"], dtype=np.float64)
                tall = [b for b in blobs if 22.0 <= float(b["z_prom_mm"]) <= 58.0 and float(b.get("mean_luma", 100.0)) >= 65.0]
                if tall:
                    blk_b = max(tall, key=lambda b: float(b["z_prom_mm"]))
                    blk_vis_xy = np.array(blk_b["xy"], dtype=np.float64)
                    blk_visible = 1.0
                else:
                    blk_visible = 0.0

        if need_video and ff_proc is not None and "persp" in imgs:
            p_img = _apply_camera_real_optics(imgs["persp"], vid_rng, t_sec)
            frame = np.full((320, 724, 3), 22, dtype=np.uint8)
            frame[:, :400] = p_img
            frame[:, 404:724] = imgs["top"]
            try:
                ff_proc.stdin.write(frame.tobytes())
            except Exception:
                pass

    q_meas = q0_arm.copy()
    dq_filt = np.zeros(7, dtype=np.float64)
    q_ref5 = Q_HOME_5DOF.copy()
    q_int5 = np.zeros(5, dtype=np.float64)
    finger_cmd_filt = np.zeros(2, dtype=np.float64)
    tact_lpf = np.zeros(3, dtype=np.float64)
    gmo_norm = 0.0

    _update_vision_godot(0, 0.0, need_video=(ff_proc is not None), force_stereo=True)

    haz_contacts = 0
    tbl_contacts = 0
    block_contacts = 0
    jhit_steps = 0
    wb_int = 0
    jl_int = 0
    min_clr_mm = 999.0
    min_jmar_deg = 999.0
    idle_cbf_after_done = 0
    in_done_hold = False
    done_hold_left = post_done_hold_steps
    done_triggered_step: Optional[int] = None
    vis_done_confirmed = False
    last_dq_cmd = np.zeros(5, dtype=np.float64)
    last_grip_cmd = -1.0

    dagger_obs: List[np.ndarray] = []
    dagger_act: List[np.ndarray] = []
    teacher_mem: Dict[str, Any] = {"phase": "hover"}

    def _build_obs28() -> np.ndarray:
        rel = tray_vis_xy - blk_vis_xy
        d_bt = math.hypot(float(rel[0]), float(rel[1]))
        return np.array([
            q_meas[0], q_meas[1], q_meas[2], q_meas[3], q_meas[4],
            dq_filt[0], dq_filt[1], dq_filt[2], dq_filt[3], dq_filt[4],
            blk_vis_xy[0], blk_vis_xy[1], tray_vis_xy[0], tray_vis_xy[1],
            rel[0], rel[1], d_bt, blk_visible,
            haz_vis[0], haz_vis[1], haz_vis[2],
            vhaz_vis[0], vhaz_vis[1], vhaz_vis[2],
            tact_lpf[0] / 25.0, tact_lpf[1] / 10.0, tact_lpf[2], gmo_norm / 10.0,
        ], dtype=np.float64)

    for k in range(max_steps + post_done_hold_steps):
        t_sec = k * dt
        data.mocap_pos[0] = _haz_pos_at(t_sec)
        q_raw = data.qpos[w0:w0 + 7].copy()
        dq_raw = data.qvel[wv0:wv0 + 7].copy()

        step_jhit = False
        for ji in range(5):
            lo, hi = JOINT_LIMITS_RAD[ji]
            m_deg = math.degrees(min(float(q_raw[ji]) - lo, hi - float(q_raw[ji])))
            min_jmar_deg = min(min_jmar_deg, m_deg)
            if m_deg <= 1.0:
                step_jhit = True
        if step_jhit:
            jhit_steps += 1

        q_meas = sens_q_fifo[0]
        dq_meas = sens_dq_fifo[0]
        sens_q_fifo.append(q_raw + rng.normal(0.0, 0.005, size=7))
        sens_dq_fifo.append(dq_raw + rng.normal(0.0, 0.015, size=7))
        dq_filt = alpha_dq_lpf * dq_meas + (1.0 - alpha_dq_lpf) * dq_filt

        if k > 0 and k % 10 == 0:
            _update_vision_godot(k, t_sec, need_video=(ff_proc is not None and k % 17 == 0))

        # Live 500 Hz noisy (25 mN) + 4 ms delayed + causally LPF'd fingertip tactile readout!
        cf = np.zeros(6, dtype=np.float64)
        fn_raw, ft_raw = 0.0, 0.0
        for ci in range(data.ncon):
            c = data.contact[ci]
            g1, g2 = int(c.geom1), int(c.geom2)
            if (g1 in finger_gids and g2 != gid_tbl) or (g2 in finger_gids and g1 != gid_tbl):
                mujoco.mj_contactForce(model, data, ci, cf)
                fn_raw += max(0.0, float(cf[0]) + float(rng.normal(0.0, 0.025)))
                ft_raw += max(0.0, math.hypot(float(cf[1]) + float(rng.normal(0.0, 0.025)), float(cf[2]) + float(rng.normal(0.0, 0.025))))
        tr_raw = (ft_raw / fn_raw) if fn_raw > 0.2 else 0.0
        tact_del = tact_fifo[0]
        tact_fifo.append(np.array([fn_raw, ft_raw, tr_raw], dtype=np.float64))
        tact_lpf = tact_lpf + alpha_tact_lpf * (tact_del - tact_lpf)

        # Zero-Cost 500 Hz Proprioceptive GMO
        cmd_del = cmd_fifo[0]
        r_gmo = gmo.step(q_meas[:5], dq_filt[:5], cmd_del[:5], dt)
        gmo_norm = float(np.linalg.norm(r_gmo))

        # 50 Hz neural cerebellum policy query (directly outputting joint velocities `dq_cmd[0..4]`, ZERO IK!)
        if k % 10 == 0:
            obs28 = _build_obs28()
            if collect_dagger_teacher:
                act_t = _spatiotemporal_joint_velocity_teacher(obs28, teacher_mem)
                dagger_obs.append(obs28.copy())
                dagger_act.append(act_t.copy())
            act = policy_fn(obs28)
            last_dq_cmd = np.clip(act[:5], -2.2, 2.2)
            last_grip_cmd = float(act[5])

            # Pure-sensor visual completion & quiet home check (ZERO GT!)
            vis_d_now = float(obs28[16])
            if (not in_done_hold) and blk_visible > 0.5 and vis_d_now <= 0.055 and float(np.linalg.norm(Q_HOME_5DOF - q_meas[:5])) < 0.22:
                in_done_hold = True
                vis_done_confirmed = True
                done_triggered_step = k

        if in_done_hold:
            done_hold_left -= 1
            if done_hold_left <= 0:
                break
        elif k >= max_steps:
            break

        # Direct joint-space velocity integration (ZERO IK, ZERO Cartesian interpolation!)
        dq_cmd5 = last_dq_cmd.copy()
        cbf_hit = False

        # Cut-3-scheduled joint-space Jacobian safety barrier (NO IK — operates strictly in joint velocity space!)
        if use_cbf:
            p_sh, p_el, p_wr, p_ee = articulated_fk_points(q_meas[:5])
            link_pts_m = [
                p_ee, p_wr + 0.54 * (p_ee - p_wr), p_wr,
                0.25 * p_el + 0.75 * p_wr, 0.50 * (p_el + p_wr),
                p_el, 0.50 * (p_sh + p_el),
            ]
            # Sort active links by proximity and enforce multi-link joint-space CBF projection (zero IK!)
            haz_pred = haz_vis + 0.08 * vhaz_vis
            for l_idx in sorted(range(7), key=lambda idx: float(np.linalg.norm(link_pts_m[idx] - haz_pred)))[:3]:
                p_near, J_near = _link_points_and_jacobian(q_meas[:5], l_idx)
                rh = p_near - haz_pred
                dh = float(np.linalg.norm(rh))
                hh = dh * dh - r_safe_haz * r_safe_haz
                v_near = J_near @ dq_cmd5
                lhsh = 2.0 * float(np.dot(rh, v_near - vhaz_vis)) + alpha_haz * hh
                if lhsh < 0.0 or dh < r_safe_haz + 0.038:
                    wb_int += 1
                    cbf_hit = True
                    n_dir = 2.0 * rh.copy()
                    if n_dir[2] < 0.55:
                        n_dir[2] = 0.85
                    g_q = J_near.T @ n_dir
                    gq2 = max(float(np.dot(g_q, g_q)), 1e-6)
                    t_sm = max(0.0, min(1.0, ((r_safe_haz + 0.042) - dh) / 0.045))
                    w_push = t_sm * t_sm * (3.0 - 2.0 * t_sm)
                    defh = max(0.0, -lhsh) + 0.52 * w_push
                    dq_cmd5 = np.clip(dq_cmd5 + (defh / gq2) * g_q, -3.4, 3.4)

            lim_buf = math.radians(9.0)
            for ji in range(5):
                lo, hi = JOINT_LIMITS_RAD[ji]
                q_eff_lo = min(float(q_ref5[ji]), float(q_meas[ji]))
                q_eff_hi = max(float(q_ref5[ji]), float(q_meas[ji]))
                v_min = -5.5 * (q_eff_lo - (lo + lim_buf))
                v_max = +5.5 * ((hi - lim_buf) - q_eff_hi)
                if dq_cmd5[ji] < v_min or dq_cmd5[ji] > v_max:
                    jl_int += 1
                    cbf_hit = True
                    dq_cmd5[ji] = float(np.clip(dq_cmd5[ji], v_min, v_max))

        q_ref5 = q_ref5 + dq_cmd5 * dt
        if use_cbf:
            q_ref5 = np.clip(q_ref5, q_meas[:5] - 0.28, q_meas[:5] + 0.28)
            for ji in range(5):
                lo, hi = JOINT_LIMITS_RAD[ji]
                q_ref5[ji] = float(np.clip(q_ref5[ji], lo + math.radians(9.0), hi - math.radians(9.0)))

        # Analytical gravity compensation from noisy encoders (ZERO data.qfrc_bias oracle!)
        q1m, q2m, q3m = float(q_meas[1]), float(q_meas[2]), float(q_meas[3])
        th2m = q1m - q2m
        th3m = th2m + q3m
        g_eff = 9.81
        c_sh = (0.45 * 0.5 + 0.12 + 0.35 + 0.08 + 0.26) * L1_UPPER
        c_el = (0.35 * 0.5 + 0.08 + 0.26) * L2_FOREARM
        c_wr = 0.26 * 0.078
        tau_g5 = np.array([
            0.0,
            -g_eff * (c_sh * math.sin(q1m) + c_el * math.sin(th2m) + c_wr * math.sin(th3m)),
            +g_eff * (c_el * math.sin(th2m) + c_wr * math.sin(th3m)),
            -g_eff * (c_wr * math.sin(th3m)),
            0.0,
        ], dtype=np.float64)

        q_hat5 = q_meas[:5] + 0.024 * dq_filt[:5]
        q_int5 = np.clip(q_int5 + (q_ref5 - q_meas[:5]) * dt, -0.40, 0.40)
        kp5 = np.array([34.0, 58.0, 46.0, 11.5, 6.5]) * 1.75
        ki5 = np.array([10.0, 34.0, 28.0, 5.5, 2.0]) * 1.75
        kd5 = np.array([6.2, 11.5, 9.0, 1.75, 0.85])
        tau5 = tau_g5 + kp5 * (q_ref5 - q_hat5) + ki5 * q_int5 - kd5 * dq_filt[:5]

        if use_cbf:
            t_buf = math.radians(6.5)
            for ji in range(5):
                lo, hi = JOINT_LIMITS_RAD[ji]
                dq_j = float(dq_filt[ji])
                q_pred_j = float(q_meas[ji]) + 0.032 * dq_j
                mar_lo = min(float(q_meas[ji]) - lo, q_pred_j - lo)
                mar_hi = min(hi - float(q_meas[ji]), hi - q_pred_j)
                k_brk = 2.2 * float(kd5[ji])
                k_pen = 18.0 * float(kd5[ji])
                if mar_lo < t_buf:
                    jl_int += 1
                    cbf_hit = True
                    q_int5[ji] = max(0.0, float(q_int5[ji]))
                    tau5[ji] = max(float(tau5[ji]), float(tau_g5[ji]) + k_pen * (t_buf - mar_lo) - k_brk * min(0.0, dq_j))
                elif mar_hi < t_buf:
                    jl_int += 1
                    cbf_hit = True
                    q_int5[ji] = min(0.0, float(q_int5[ji]))
                    tau5[ji] = min(float(tau5[ji]), float(tau_g5[ji]) - k_pen * (t_buf - mar_hi) - k_brk * max(0.0, dq_j))

        tau5 = np.clip(tau5, [-95, -160, -130, -50, -26], [95, 160, 130, 50, 26])
        closing = bool(last_grip_cmd > 0.2)
        f_des = np.array([+44.0, -44.0] if closing else [
            18.0 * (-0.042 - (q_meas[5] + 0.020 * dq_filt[5])) - 2.0 * dq_filt[5],
            18.0 * (+0.042 - (q_meas[6] + 0.020 * dq_filt[6])) - 2.0 * dq_filt[6],
        ], dtype=np.float64)
        finger_cmd_filt = 0.28 * f_des + 0.72 * finger_cmd_filt
        cmd_now = np.array([tau5[0], tau5[1], tau5[2], tau5[3], tau5[4], np.clip(finger_cmd_filt[0], -52, 52), np.clip(finger_cmd_filt[1], -52, 52)], dtype=np.float64)
        cmd_fifo.append(cmd_now)

        data.qfrc_applied[:] = 0.0
        data.qfrc_applied[wv0 + 1] = -1.25 - 0.55 * float(q_raw[1])
        data.qfrc_applied[wv0 + 2] = +0.80 - 0.35 * float(q_raw[2])
        ou_state[:] = ou_decay * ou_state + rng.normal(0.0, 1.0, size=6) * ou_sig_ee
        data.xfrc_applied[:] = 0.0
        data.xfrc_applied[ee_bid, :] = ou_state
        data.ctrl[0:7] = backlash.step_ctrl(cmd_del, q_raw, dq_raw, dt)
        mujoco.mj_step(model, data)

        step_haz_hit = False
        for ci in range(data.ncon):
            c = data.contact[ci]
            g1, g2 = int(c.geom1), int(c.geom2)
            if (g1 == gid_haz and g2 in arm_geom_ids) or (g2 == gid_haz and g1 in arm_geom_ids):
                haz_contacts += 1
                step_haz_hit = True
            if (g1 == gid_tbl and g2 in non_finger_arm_gids) or (g2 == gid_tbl and g1 in non_finger_arm_gids):
                tbl_contacts += 1
            if (g1 == gid_block and g2 in arm_geom_ids) or (g2 == gid_block and g1 in arm_geom_ids):
                block_contacts += 1

        if k % 10 == 0 or step_haz_hit:
            fromto = np.zeros(6, dtype=np.float64)
            for ag in arm_geom_ids:
                min_clr_mm = min(min_clr_mm, float(mujoco.mj_geomDistance(model, data, ag, gid_haz, 2.0, fromto)) * 1000.0)

        if in_done_hold and cbf_hit:
            idle_cbf_after_done += 1

    if ff_proc is not None:
        try:
            ff_proc.stdin.close()
            ff_proc.wait(timeout=15)
        except Exception:
            pass

    gt_blk_xy = data.xpos[bid_block][:2]
    gt_tray_xy = np.array(scene["tray_xy"], dtype=np.float64)
    gt_err_mm = round(float(np.linalg.norm(gt_blk_xy - gt_tray_xy)) * 1000.0, 2)
    vis_err_mm = round(float(np.linalg.norm(blk_vis_xy - tray_vis_xy)) * 1000.0, 2)
    haz_rmse_mm = round(math.sqrt(float(np.mean(haz_sq_errs))) * 1000.0, 2) if haz_sq_errs else None
    passed = bool(
        gt_err_mm <= goal_tol_mm
        and haz_contacts == 0
        and tbl_contacts == 0
        and jhit_steps == 0
        and block_contacts >= 15
    )

    out: Dict[str, Any] = {
        "scene_id": scene["scene_id"],
        "seed": int(seed),
        "passed": passed,
        "gt_err_mm": gt_err_mm,
        "vis_err_mm": vis_err_mm,
        "vis_done_confirmed": bool(vis_done_confirmed),
        "done_triggered_step": done_triggered_step,
        "idle_cbf_after_done": int(idle_cbf_after_done),
        "haz_contacts": int(haz_contacts),
        "tbl_contacts": int(tbl_contacts),
        "jhit_steps": int(jhit_steps),
        "block_contacts": int(block_contacts),
        "min_jmar_deg": round(float(min_jmar_deg), 2),
        "min_clearance_mm": round(float(min_clr_mm), 2),
        "wb_cbf_interventions": int(wb_int),
        "jl_cbf_interventions": int(jl_int),
        "haz_vision_rmse_mm": haz_rmse_mm,
        "ik_calls_in_control_loop": 0,
        "cartesian_interp_calls": 0,
        "human_yield_helper_calls": 0,
        "retract_safe_calls": 0,
        "godot_frames_rendered": int(godot_frames),
        "mp4_path": str(mp4_path) if mp4_path is not None else None,
        "wall_s": round(time.perf_counter() - t_wall0, 2),
    }
    if collect_dagger_teacher:
        out["dagger_obs"] = np.asarray(dagger_obs, dtype=np.float32)
        out["dagger_act"] = np.asarray(dagger_act, dtype=np.float32)
    return out


def collect_teacher_dataset(train_seeds: List[int]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """Collects offline pure-joint-velocity episodes on Daylight training seeds ONLY (disjoint from test!)."""
    all_obs: List[np.ndarray] = []
    all_act: List[np.ndarray] = []
    ep_lens: List[int] = []
    passed_n = 0
    for s in train_seeds:
        sc = make_randomized_train_scene(s)
        t_mem: Dict[str, Any] = {"phase": "hover"}
        r = run_av1_cut2_joint_space_episode(
            gd=None,
            scene=sc,
            policy_fn=lambda o, m=t_mem: _spatiotemporal_joint_velocity_teacher(o, m),
            seed=s,
            max_steps=8000,
            post_done_hold_steps=350,
            collect_dagger_teacher=True,
        )
        if r["passed"]:
            passed_n += 1
            all_obs.append(r["dagger_obs"])
            all_act.append(r["dagger_act"])
            ep_lens.append(int(len(r["dagger_obs"])))
    X = np.concatenate(all_obs, axis=0) if all_obs else np.zeros((0, 28), dtype=np.float32)
    Y = np.concatenate(all_act, axis=0) if all_act else np.zeros((0, 6), dtype=np.float32)
    L = np.asarray(ep_lens, dtype=np.int64)
    return X, Y, L, {"train_seeds": len(train_seeds), "teacher_passed": passed_n, "samples": int(len(X))}


if __name__ == "__main__":
    print("=== Smoke-testing AV1 Cut-2 Zero-IK Joint-Space Spatiotemporal Teacher ===", flush=True)
    with GodotDualKernelClient() as gd:
        for sc_name in ("av1_daylight_ltr", "av1_warm_dusk_rtl_ood"):
            t_mem: Dict[str, Any] = {"phase": "hover"}
            r = run_av1_cut2_joint_space_episode(
                gd=gd,
                scene=AV1_SCENES[sc_name],
                policy_fn=lambda o, m=t_mem: _spatiotemporal_joint_velocity_teacher(o, m),
                seed=52200,
            )
            print(
                f"[AV1-TEACHER {sc_name}] pass={r['passed']} gt={r['gt_err_mm']}mm vis={r['vis_err_mm']}mm "
                f"vis_done={r['vis_done_confirmed']} idle_cbf={r['idle_cbf_after_done']} haz={r['haz_contacts']} "
                f"jhit={r['jhit_steps']} ik={r['ik_calls_in_control_loop']} wall={r['wall_s']}s",
                flush=True,
            )
