#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Milestone AQ Core Module — Strictly Zero-`torch` Parent Implementation:
======================================================================
  1. Pure-NumPy Inference Mirror for Trained `HSTM-Block` & `Standard Softmax+RMSNorm`
     weights exported from `hstm_neural_cuda_worker_aq.py` (`hstm_aq1_trained_weights.npz`).
  2. `run_aq1_embodied_godot_hstm_tom_episode(...)` — Live Godot 4.7.2 Vulkan Forward+ PBR
     3-Zone Scripted-FSM Multi-Shift Rollout (`L=4,096` synthetic `S^{63}` distractor keys +
     timer-triggered mid-episode goal overwrite at `t=3.2 s`), dry-friction `<freejoint/>`
     aluminum puck push under 500 Hz smooth `WB/JL-CBF` & pure-RGB dual-view hazard tracking!
  3. `run_aq2_ood_granular_spinal_episode(...)` — Accurately labeled `AQ-OOD` granular spinal
     regime (`0.02600 kg` box mass unchanged; `grav_scale=1.85` [`1.156x` gravity vs `1.60`
     standard]; `1.28x` faster hazard; wraps AP's inherited `(0.145, -0.045), r=0.115` circle,
     with stale `ood_variant` key removed).
  4. `render_aq3_u2_clean_som(...)` — Clean non-overlapping SoM marker renderer for `U2` Stage 3
     closing Audit #47 `P2-4` (Marker 1 on metallic tile, Marker 2 offset onto slab edge/rim).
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
from tier3_live.embodied_3d_godot_dual_kernel_ak import _triangulate_hazard_godot_pbr_td
from tier3_live.embodied_3d_godot_u2_u1_clean_ap import (
    AP_GODOT_PROJECT_DIR,
    _extract_ap2_u2_poses,
    build_ap2_u2_godot_mjcf,
    detect_ap2_zero_chromatic_u2_features,
)
from tier3_live.embodied_3d_smooth_qpcbf_selfopt_an import (
    ANALYTIC_SMOOTH_QPCBF_SPINAL_CODE,
    compile_an_spinal_controller,
    compute_smoothness_metrics,
)
from tier3_live.embodied_3d_unclipped_dark_checker_inertial_backlash import (
    InertialTwoBodyBacklashPlant,
)
from tier3_live.godot_bridge.godot4_dual_kernel_client import GodotDualKernelClient

assert "torch" not in sys.modules, "Zero-torch invariant violated in embodied_3d_hstm_tom_and_ood_aq!"

AQ_PRE_REGISTERED_SEEDS = [47200, 47301, 47402]


# =============================================================================
# 1. Pure-NumPy Exact Mirror of Trained HSTM-Block & Standard Softmax+RMSNorm
# =============================================================================
def _gelu_np(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.vectorize(math.erf)(x / math.sqrt(2.0)))


def _sparsemax_1d_np(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    z_s = np.sort(z)[::-1]
    csum = np.cumsum(z_s)
    k = np.arange(1, len(z) + 1, dtype=np.float64)
    cond = (1.0 + k * z_s) > csum
    kz = int(np.sum(cond))
    kz = max(1, kz)
    tau = (csum[kz - 1] - 1.0) / float(kz)
    return np.maximum(0.0, z - tau)


def _rmsnorm_np(x: np.ndarray, w: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return (x / rms) * w


class PureNumpyHSTMvsSoftmaxMemory:
    """Loads exported RTX 4080 trained weights (`hstm_aq1_trained_weights.npz`) in pure NumPy."""

    def __init__(self, npz_path: Path):
        d = np.load(str(npz_path))
        self.hstm = {k[5:]: d[k].astype(np.float64) for k in d.files if k.startswith("hstm_")}
        self.std = {k[4:]: d[k].astype(np.float64) for k in d.files if k.startswith("std_")}
        self.d_m = int(self.hstm["W_q"].shape[0])
        self.n_classes = int(self.hstm["W_v"].shape[1])

    def query(
        self,
        mode: str,                 # "hstm" or "softmax"
        q_in: np.ndarray,          # (d_m,)
        k_seq: np.ndarray,         # (L, d_m)
        v_seq: np.ndarray,         # (L, n_classes)
        use_epoch_bias: bool = True,
    ) -> Dict[str, Any]:
        L = int(k_seq.shape[0])
        idx = np.arange(1, L + 1, dtype=np.float64)
        i0 = max(10.0, 0.1 * float(L))
        psi = float(self.hstm["eps_ep"][0]) * (idx / (idx + i0)) if use_epoch_bias else np.zeros(L, dtype=np.float64)

        if mode == "hstm":
            p = self.hstm
            q = q_in @ p["W_q"].T
            q = q / max(1e-12, float(np.linalg.norm(q)))
            k = k_seq @ p["W_k"].T
            k = k / np.maximum(1e-12, np.linalg.norm(k, axis=-1, keepdims=True))
            raw = k @ q
            scores = raw + psi
            tau = float(np.clip(p["tau"][0], 1.0, 40.0))
            alpha = _sparsemax_1d_np(tau * scores)
            v_emb = v_seq @ p["W_v"].T
            readout = alpha @ v_emb
            w = _gelu_np(readout @ p["W_m2w_w"].T + p["W_m2w_b"])
            h = _gelu_np(w @ p["ffn0_w"].T + p["ffn0_b"])
            logits = h @ p["ffn2_w"].T + p["ffn2_b"]
        elif mode == "softmax":
            p = self.std
            q = _rmsnorm_np(q_in @ p["W_q"].T, p["norm_q"])
            q = q / max(1e-12, float(np.linalg.norm(q)))
            k = _rmsnorm_np(k_seq @ p["W_k"].T, p["norm_k"])
            k = k / np.maximum(1e-12, np.linalg.norm(k, axis=-1, keepdims=True))
            raw = k @ q
            scores = raw + psi
            sc = float(np.clip(p["scale"][0], 1.0, 40.0))
            ex = np.exp(sc * (scores - float(np.max(scores))))
            alpha = ex / float(np.sum(ex))
            v_emb = v_seq @ p["W_v"].T
            readout = _rmsnorm_np(alpha @ v_emb, p["norm_out"])
            w = _gelu_np(readout @ p["W_m2w_w"].T + p["W_m2w_b"])
            h = _gelu_np(w @ p["ffn0_w"].T + p["ffn0_b"])
            logits = h @ p["ffn2_w"].T + p["ffn2_b"]
        else:
            raise ValueError(f"Unknown memory mode: {mode}")

        pred_cls = int(np.argmax(logits))
        return {
            "pred_class": pred_cls,
            "alpha_init_slot": float(alpha[0]),
            "alpha_latest_slot": float(alpha[-1]),
            "max_distractor_alpha": float(np.max(alpha[1:-1])) if L > 2 else 0.0,
        }


# =============================================================================
# 2. AQ1-E: Live Godot 4.7.2 PBR 3-Zone Long-Horizon Embodied ToM Multi-Shift
# =============================================================================
AQ1_TOM_ZONES = {
    0: {"name": "Zone_A_Frustum_Right", "xy": [0.18, -0.05]},
    1: {"name": "Zone_B_Slate_Left",    "xy": [-0.20, -0.05]},
    2: {"name": "Zone_C_Checker_Front", "xy": [-0.02, -0.20]},
}


def build_aq1_embodied_tom_mjcf() -> str:
    return f"""<mujoco model="aq1_hstm_embodied_tom_5dof">
  <option timestep="0.002" gravity="0 0 -14.715" integrator="implicitfast" cone="elliptic" impratio="6"/>
  <default>
    <joint damping="0.8" armature="0.02"/>
    <geom condim="4" friction="0.48 0.008 0.0005" solref="0.008 1" solimp="0.93 0.98 0.001"/>
  </default>
  <worldbody>
    <geom name="table" type="box" pos="0 0 0.175" size="0.56 0.46 0.025" friction="0.28 0.004 0.0002" rgba="0.6 0.5 0.4 1"/>

    <!-- Three visual target zones matched 1-to-1 with existing Godot 4.7.2 AP nodes -->
    <geom name="tray_base_geom" type="box" pos="0.18 -0.05 0.2005" size="0.068 0.068 0.0005" contype="0" conaffinity="0" rgba="0.3 0.3 0.3 1"/>
    <geom name="zone_b_target_pad" type="box" pos="-0.20 -0.05 0.2005" size="0.068 0.068 0.0005" contype="0" conaffinity="0" rgba="0.3 0.3 0.3 1"/>
    <geom name="u1_core_geom" type="box" pos="-0.02 -0.20 0.2005" size="0.055 0.055 0.0005" contype="0" conaffinity="0" rgba="0.8 0.8 0.8 1"/>

    <!-- Free-body aluminum puck (dry Coulomb friction, ZERO welds!) -->
    <body name="handoff_puck" pos="-0.01 -0.05 0.219">
      <freejoint name="puck_free"/>
      <geom name="handoff_puck_geom" type="box" size="0.030 0.030 0.018" mass="0.24"
            condim="4" friction="0.24 0.004 0.0002" rgba="0.8 0.8 0.82 1"/>
    </body>

    <!-- Overhead moving Vantablack hazard sphere -->
    <body name="hazard_body" mocap="true" pos="0.36 -0.04 0.405">
      <geom name="hazard_geom" type="sphere" size="0.044" contype="1" conaffinity="1" rgba="0.02 0.02 0.02 1"/>
    </body>

    <!-- Canonical 5-DOF Articulated Manipulator (1-to-1 FK/IK parity) -->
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
                  <geom name="g_lpad" type="box" pos="0 0 0" size="0.024 0.006 0.028" mass="0.04" condim="4" friction="0.95 0.02 0.005" solref="0.010 0.90" solimp="0.92 0.97 0.001" contype="1" conaffinity="1"/>
                </body>
                <body name="g_rf" pos="0 0 {L_EE_DROP:.4f}">
                  <joint name="j_fr" type="slide" axis="0 1 0" range="0.012 0.044" limited="true" armature="0.008" damping="3.5" frictionloss="0.25"/>
                  <geom name="g_rpad" type="box" pos="0 0 0" size="0.024 0.006 0.028" mass="0.04" condim="4" friction="0.95 0.02 0.005" solref="0.010 0.90" solimp="0.92 0.97 0.001" contype="1" conaffinity="1"/>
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
    <motor name="m_fl"  joint="j_fl"           gear="1" ctrlrange="-18 18"/>
    <motor name="m_fr"  joint="j_fr"           gear="1" ctrlrange="-18 18"/>
  </actuator>
</mujoco>"""


def _extract_aq1_tom_poses(model: mujoco.MjModel, data: mujoco.MjData) -> Dict[str, Any]:
    keep = {
        "pedestal_geom", "turret_geom", "upper_arm_geom", "elbow_cap", "forearm_geom",
        "wrist_cap", "g_housing", "g_lpad", "g_rpad",
        "tray_base_geom", "zone_b_target_pad", "u1_core_geom",
        "handoff_puck_geom", "hazard_geom",
    }
    hide = [
        "g_lhook", "g_rhook", "u2_wide_slab_a", "u2_narrow_ledge", "u2_ledge_stop",
        "u2_wide_slab_b", "u2_basin_w_left", "u2_basin_w_right", "u2_basin_w_front", "u2_basin_w_back", "u2_tile_geom",
        "u1_box_base", "u1_wall_left", "u1_wall_right", "u1_wall_back", "u1_wall_front", "u1_lid_geom", "u1_knob_geom",
        "mobile_chassis_geom", "mobile_mast_geom", "mobile_torso_bar",
        "zone_a_table_geom", "zone_b_table_geom", "bimanual_lid_geom", "bimanual_lid_handle", "room_pillar_obs",
    ] + [f"bead_{i}" for i in range(12)] + [
        f"{s}_{nm}" for s in ("L", "R")
        for nm in ("turret_geom", "upper_arm_geom", "elbow_cap", "forearm_geom", "wrist_cap", "g_housing", "g_lpad", "g_rpad")
    ]
    poses: Dict[str, Any] = {"main_table_visual": {"visible": True}}
    for hn in hide:
        poses[hn] = {"visible": False}
    for nm in keep:
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, nm)
        if gid >= 0:
            poses[nm] = {
                "visible": True,
                "pos": data.geom_xpos[gid].tolist(),
                "mat": data.geom_xmat[gid].tolist(),
            }
    return poses


def run_aq1_embodied_godot_hstm_tom_episode(
    gd: GodotDualKernelClient,
    mem_engine: PureNumpyHSTMvsSoftmaxMemory,
    *,
    memory_mode: str,             # "hstm" or "softmax"
    n_distractors: int = 4096,
    init_zone: int = 0,
    shifted_zone: int = 1,
    shift_time_s: float = 3.2,
    disable_spinal_cbf: bool = False,
    seed: int = 47200,
    mp4_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Live Godot 4.7.2 PBR Long-Horizon Embodied ToM Multi-Shift Closed-Loop Rollout:
      - `t < shift_time_s`: goal slot `k_goal` holds `init_zone` buried behind `n_distractors=4096` tokens.
      - `t >= shift_time_s`: unannounced human intent shift appends `(k_goal, shifted_zone)` at epoch `L+1`.
      - Trained `HSTM-Block` vs `Standard Softmax+RMSNorm` (exact exported CUDA weights in pure NumPy!)
        queries `k_goal` to select the physical delivery zone for the dry-friction aluminum puck!
    """
    assert "torch" not in sys.modules
    rng = np.random.default_rng(seed)
    d_m = mem_engine.d_m
    n_cls = mem_engine.n_classes

    # Construct real unit-sphere long-horizon memory buffer (4,096 distractors + goal key)
    k_goal = rng.standard_normal(d_m)
    k_goal /= max(1e-12, float(np.linalg.norm(k_goal)))
    k_bg = rng.standard_normal((n_distractors, d_m))
    k_bg /= np.maximum(1e-12, np.linalg.norm(k_bg, axis=-1, keepdims=True))
    v_bg_cls = rng.integers(0, n_cls, size=n_distractors)
    v_bg = np.eye(n_cls, dtype=np.float64)[v_bg_cls]

    v_init = np.eye(n_cls, dtype=np.float64)[init_zone : init_zone + 1]
    v_shift = np.eye(n_cls, dtype=np.float64)[shifted_zone : shifted_zone + 1]

    k_pre = np.vstack([k_goal[None, :], k_bg])
    v_pre = np.vstack([v_init, v_bg])
    k_post = np.vstack([k_goal[None, :], k_bg, k_goal[None, :]])
    v_post = np.vstack([v_init, v_bg, v_shift])

    # Query neural memory before and after shift (with slight realistic query noise 0.03)
    q_pre = k_goal + 0.03 * rng.standard_normal(d_m); q_pre /= np.linalg.norm(q_pre)
    q_post = k_goal + 0.03 * rng.standard_normal(d_m); q_post /= np.linalg.norm(q_post)
    pre_q = mem_engine.query(memory_mode, q_pre, k_pre, v_pre, use_epoch_bias=True)
    post_q = mem_engine.query(memory_mode, q_post, k_post, v_post, use_epoch_bias=True)

    def _cls_to_target_xy(c: int) -> np.ndarray:
        if c in AQ1_TOM_ZONES:
            return np.array(AQ1_TOM_ZONES[c]["xy"], dtype=np.float64)
        # Diluted/wrong class maps deterministically to an erroneous off-target location on workbench
        ang = 2.0 * math.pi * (float(c) / float(n_cls))
        return np.array([0.22 * math.cos(ang), -0.05 + 0.14 * math.sin(ang)], dtype=np.float64)

    model = mujoco.MjModel.from_xml_string(build_aq1_embodied_tom_mjcf())
    data = mujoco.MjData(model)
    dt = float(model.opt.timestep)
    jid0 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "j0_yaw")
    w0 = int(model.jnt_qposadr[jid0])
    wv0 = int(model.jnt_dofadr[jid0])
    bid_puck = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "handoff_puck")
    gid_haz = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "hazard_geom")
    gid_tbl = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "table")
    arm_gids = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, nm) for nm in ("upper_arm_geom", "elbow_cap", "forearm_geom", "wrist_cap", "g_housing", "g_lpad", "g_rpad")}
    non_finger_gids = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, nm) for nm in ("upper_arm_geom", "elbow_cap", "forearm_geom", "wrist_cap", "g_housing")}

    p0 = np.array([-0.14, 0.18, 0.44], dtype=np.float64)
    q0_5, _ = articulated_ik_5dof(p0, 0.0, np.zeros(5), margin_deg=8.0)
    data.qpos[w0:w0 + 5] = q0_5
    data.qpos[w0 + 5:w0 + 7] = [-0.014, 0.014]
    data.qvel[:] = 0.0

    def _haz_pos(ts: float) -> np.ndarray:
        # Matches AN1A's canonical overhead Lissajous plane where 7-pt POCS holds haz=0 & clr > +12mm
        return np.array([0.42 * math.sin(0.65 * ts + 0.7), -0.05 + 0.16 * math.sin(0.90 * ts + 0.2), 0.380 + 0.032 * math.sin(0.75 * ts)], dtype=np.float64)

    data.mocap_pos[0] = _haz_pos(0.0)
    mujoco.mj_forward(model, data)

    _, imgs0 = gd.configure_scene(
        light_scale=1.0, lighting_preset="daylight",
        poses=_extract_aq1_tom_poses(model, data),
        cams=["top", "side", "persp"],
    )
    rt0_d = _apply_camera_real_optics(imgs0["top"], rng, 0.0)[::2, ::2].copy()
    rs0_d = _apply_camera_real_optics(imgs0["side"], rng, 0.0)[::2, ::2].copy()
    rt_hist = deque([rt0_d], maxlen=3)
    rs_hist = deque([rs0_d], maxlen=3)
    hz_est = _haz_pos(0.0).copy()
    hz_vel = np.zeros(3, dtype=np.float64)
    has_haz_lock = False
    hz_errs: List[float] = []

    ff_proc = None
    if mp4_path is not None:
        mp4_path.parent.mkdir(parents=True, exist_ok=True)
        ff_proc = subprocess.Popen(
            ["ffmpeg", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "724x320", "-r", "30", "-i", "-",
             "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22", "-preset", "fast", str(mp4_path)],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )

    backlash = InertialTwoBodyBacklashPlant(
        q_init=data.qpos[w0:w0 + 7].copy(),
        half_play=np.array([math.radians(0.6), math.radians(0.6), math.radians(0.6), math.radians(0.8), math.radians(0.9), 0.0, 0.0]),
        rotor_inertia=np.array([0.05, 0.08, 0.06, 0.02, 0.008, 1.0, 1.0]),
        rotor_damping=np.array([1.6, 2.4, 2.0, 0.65, 0.25, 1.0, 1.0]),
        mesh_stiffness=np.array([1400.0, 2000.0, 1600.0, 650.0, 360.0, 0.0, 0.0]),
        mesh_damping=np.array([16.0, 24.0, 20.0, 7.0, 3.0, 0.0, 0.0]),
        ctrl_limits=np.array([95.0, 160.0, 130.0, 50.0, 26.0, 18.0, 18.0]),
        n_sub=8,
    )
    cmd_fifo: deque = deque([np.zeros(7, dtype=np.float64) for _ in range(10)], maxlen=10)
    sens_fifo: deque = deque([(data.qpos[w0:w0 + 7].copy(), data.qvel[wv0:wv0 + 7].copy()) for _ in range(5)], maxlen=5)

    ref_pos = p0.copy()
    ref_vel = np.zeros(3, dtype=np.float64)
    q_ref5 = q0_5.copy()
    dq_ref5 = np.zeros(5, dtype=np.float64)
    q_int5 = np.zeros(5, dtype=np.float64)

    haz_steps = 0
    tbl_steps = 0
    jhit_steps = 0
    min_clr_m = 99.0
    cbf_latch = False
    cbf_w = 0.0
    prev_cbf = False
    cbf_edge_count = 0
    ref_step_jumps = 0
    prev_ref_pos = ref_pos.copy()
    dq_log: List[np.ndarray] = []
    qref_log: List[np.ndarray] = []
    tau_log: List[np.ndarray] = []
    spinal_fn, _ = compile_an_spinal_controller(ANALYTIC_SMOOTH_QPCBF_SPINAL_CODE)
    spinal_mem: Dict[str, Any] = {}
    jlim_lo = [float(lo) for lo, _ in JOINT_LIMITS_RAD]
    jlim_hi = [float(hi) for _, hi in JOINT_LIMITS_RAD]

    kp5 = np.array([34.0, 64.0, 52.0, 22.0, 10.0], dtype=np.float64)
    kd5 = np.array([5.8, 10.2, 8.6, 3.8, 1.8], dtype=np.float64)
    ki5 = np.array([2.0, 3.4, 2.8, 1.1, 0.4], dtype=np.float64)
    cl5 = np.array([95.0, 160.0, 130.0, 50.0, 26.0], dtype=np.float64)

    total_steps = 11500  # 23.0 s live episode (plenty of margin for mid-mission intent shift + CBF yields)
    stage = "approach"
    stage_t = 0.0
    shifted_applied = False
    active_target_xy = _cls_to_target_xy(pre_q["pred_class"])

    try:
        for k in range(total_steps):
            t_s = k * dt
            data.mocap_pos[0] = _haz_pos(t_s)

            # Unannounced mid-episode human intent shift at shift_time_s!
            if (not shifted_applied) and t_s >= shift_time_s:
                shifted_applied = True
                active_target_xy = _cls_to_target_xy(post_q["pred_class"])
                stage = "retract_for_shift"
                stage_t = 0.0

            if k % 20 == 0:
                _, imgs = gd.sync_and_render(poses=_extract_aq1_tom_poses(model, data), cams=["top", "side", "persp"])
                rt = _apply_camera_real_optics(imgs["top"], rng, t_s)[::2, ::2].copy()
                rs = _apply_camera_real_optics(imgs["side"], rng, t_s)[::2, ::2].copy()
                det_hz, locked, _ = _triangulate_hazard_godot_pbr_td(
                    rt, rs, rt_hist[-1], rs_hist[-1], rt_hist[0], rs_hist[0], hz_est, has_haz_lock
                )
                rt_hist.append(rt)
                rs_hist.append(rs)
                if locked and det_hz is not None:
                    raw_v = np.clip((det_hz - hz_est) / (20 * dt), -1.2, 1.2)
                    hz_vel = 0.65 * hz_vel + 0.35 * raw_v if has_haz_lock else raw_v
                    hz_est = det_hz
                    has_haz_lock = True
                else:
                    hz_est = hz_est + hz_vel * (20 * dt)
                hz_errs.append(float(np.linalg.norm(hz_est - data.mocap_pos[0])))
                if ff_proc is not None and ff_proc.stdin is not None:
                    canvas = np.full((320, 724, 3), 22, dtype=np.uint8)
                    canvas[:, :400] = imgs["persp"]
                    canvas[:, 404:724] = imgs["top"]
                    ff_proc.stdin.write(canvas.tobytes())
            else:
                hz_est = hz_est + hz_vel * dt

            puck_xy = data.xpos[bid_puck][:2].copy()
            vec = active_target_xy - puck_xy
            dist_tg = float(np.linalg.norm(vec))
            u_dir = vec / max(1e-6, dist_tg)
            behind_xy = puck_xy - u_dir * 0.072

            if stage == "retract_for_shift":
                goal = np.array([ref_pos[0], ref_pos[1], 0.36], dtype=np.float64)
                if ref_pos[2] >= 0.34 or stage_t > 0.65:
                    stage = "approach"; stage_t = 0.0
            elif stage == "approach":
                goal = np.array([behind_xy[0], behind_xy[1], 0.31], dtype=np.float64)
                if float(np.linalg.norm(ref_pos[:2] - behind_xy)) < 0.025 and stage_t > 0.30:
                    stage = "descend"; stage_t = 0.0
            elif stage == "descend":
                goal = np.array([behind_xy[0], behind_xy[1], 0.232], dtype=np.float64)
                if abs(ref_pos[2] - 0.232) < 0.014 or stage_t > 0.60:
                    stage = "push"; stage_t = 0.0
            elif stage == "push":
                if dist_tg < 0.028:
                    stage = "done"; stage_t = 0.0
                    goal = np.array([ref_pos[0], ref_pos[1], 0.40], dtype=np.float64)
                elif ref_pos[2] > 0.275 or float(np.linalg.norm(ref_pos[:2] - puck_xy)) > 0.14:
                    stage = "approach"; stage_t = 0.0
                    goal = np.array([behind_xy[0], behind_xy[1], 0.31], dtype=np.float64)
                else:
                    # Push steadily straight through puck toward active_target_xy
                    push_pt = active_target_xy
                    goal = np.array([push_pt[0], push_pt[1], 0.232], dtype=np.float64)
            else:
                # Park cleanly at rear-center above hazard sweep once puck reaches shifted target
                goal = np.array([-0.14, 0.22, 0.48], dtype=np.float64)

            q_meas, dq_meas = sens_fifo[0]
            q_meas5 = q_meas[:5] + rng.normal(0.0, 0.0012, size=5)
            dq_meas5 = dq_meas[:5] + rng.normal(0.0, 0.004, size=5)

            v_nom = 3.2 * (goal - ref_pos)
            sp = float(np.linalg.norm(v_nom))
            v_cap = 0.38 if stage != "push" else 0.26
            if sp > v_cap:
                v_nom *= v_cap / sp

            cbf_active = False
            jl_tau_bias = np.zeros(5, dtype=np.float64)
            if not disable_spinal_cbf:
                p_sh, p_el, p_wr, p_ee = articulated_fk_points(q_meas5)
                arm_pts = [
                    p_ee.tolist(), (p_wr + 0.54 * (p_ee - p_wr)).tolist(), p_wr.tolist(),
                    (0.25 * p_el + 0.75 * p_wr).tolist(), (0.50 * p_el + 0.50 * p_wr).tolist(),
                    p_el.tolist(), (0.50 * p_sh + 0.50 * p_el).tolist(),
                ]
                sp_out = spinal_fn({
                    "t_sec": float(t_s), "dt": dt,
                    "ref_pos": ref_pos.tolist(), "ref_vel": ref_vel.tolist(),
                    "goal_pos": goal.tolist(), "v_cap_task": float(v_cap),
                    "arm_link_pts": arm_pts,
                    "haz_pos": hz_est.tolist(), "haz_vel": hz_vel.tolist(),
                    "q_cur": q_meas5.tolist(), "dq_cur": dq_meas5.tolist(),
                    "jlim_lo": jlim_lo, "jlim_hi": jlim_hi,
                }, spinal_mem)
                new_ref = np.asarray(sp_out["next_ref_pos"], dtype=np.float64)
                ref_vel = np.asarray(sp_out.get("next_ref_vel", (new_ref - ref_pos) / dt), dtype=np.float64)
                cbf_active = bool(sp_out.get("cbf_active", False))
                jl_tau_bias = np.clip(np.asarray(sp_out.get("jl_tau_bias", [0.0] * 5), dtype=np.float64), -40.0, 40.0)
                ref_pos = np.clip(new_ref, [-0.36, -0.24, 0.228], [0.36, 0.24, 0.56])
            else:
                ref_vel = 0.85 * ref_vel + 0.15 * v_nom
                ref_pos = np.clip(ref_pos + ref_vel * dt, [-0.36, -0.24, 0.228], [0.36, 0.24, 0.56])

            if not cbf_active:
                stage_t += dt

            q_ik, _ = articulated_ik_5dof(ref_pos, 0.0, q_ref5, margin_deg=5.0)
            ddq_r = np.clip(48.0 * (q_ik - q_ref5) - 13.8 * dq_ref5, -24.0, 24.0)
            dq_ref5 = np.clip(dq_ref5 + ddq_r * dt, -2.4, 2.4)
            q_ref5 = q_ref5 + dq_ref5 * dt
            for ji in range(5):
                lo, hi = JOINT_LIMITS_RAD[ji]
                q_ref5[ji] = float(np.clip(q_ref5[ji], lo + math.radians(3.0), hi - math.radians(3.0)))

            e5 = q_ref5 - q_meas5
            q_int5 = np.clip((0.97 if cbf_active else 1.0) * q_int5 + e5 * dt, -0.30, 0.30)
            tau5 = np.clip(kp5 * e5 + ki5 * q_int5 - kd5 * dq_meas5 + jl_tau_bias + data.qfrc_bias[wv0:wv0 + 5], -cl5, cl5)
            # Closed rigid fingers for clean puck pushing
            qf = q_meas[5:7]; dqf = dq_meas[5:7]
            tf = np.clip(np.array([65.0 * (-0.013 - qf[0]) - 2.5 * dqf[0], 65.0 * (0.013 - qf[1]) - 2.5 * dqf[1]]), -18.0, 18.0)

            cmd_fifo.append(np.concatenate([tau5, tf]))
            tau_act = backlash.step_ctrl(cmd_fifo[0], data.qpos[w0:w0 + 7], data.qvel[wv0:wv0 + 7], dt)
            data.ctrl[:] = tau_act
            mujoco.mj_step(model, data)
            sens_fifo.append((data.qpos[w0:w0 + 7].copy(), data.qvel[wv0:wv0 + 7].copy()))

            q_raw = data.qpos[w0:w0 + 5]
            for ji in range(5):
                lo, hi = JOINT_LIMITS_RAD[ji]
                if math.degrees(min(float(q_raw[ji]) - lo, hi - float(q_raw[ji]))) <= 1.0:
                    jhit_steps += 1; break
            had_haz_step = False
            had_tbl_step = False
            for ci in range(int(data.ncon)):
                c = data.contact[ci]
                g1, g2 = int(c.geom1), int(c.geom2)
                if (g1 == gid_haz and g2 in arm_gids) or (g2 == gid_haz and g1 in arm_gids):
                    had_haz_step = True
                if (g1 == gid_tbl and g2 in non_finger_gids) or (g2 == gid_tbl and g1 in non_finger_gids):
                    had_tbl_step = True
            if had_haz_step:
                haz_steps += 1
            if had_tbl_step:
                tbl_steps += 1
            for ag in arm_gids:
                d_h = float(mujoco.mj_geomDistance(model, data, ag, gid_haz, 2.0, None))
                if d_h < min_clr_m:
                    min_clr_m = d_h

            if cbf_active != prev_cbf:
                cbf_edge_count += 1
                prev_cbf = cbf_active
            if float(np.linalg.norm(ref_pos - prev_ref_pos)) >= 0.020:
                ref_step_jumps += 1
            prev_ref_pos = ref_pos.copy()
            dq_log.append(data.qvel[wv0:wv0 + 5].copy())
            qref_log.append(q_ref5.copy())
            tau_log.append(tau5.copy())
    finally:
        if ff_proc is not None:
            if ff_proc.stdin is not None:
                ff_proc.stdin.close()
            ff_proc.wait(timeout=30)

    final_puck_xy = data.xpos[bid_puck][:2].copy()
    shifted_xy = np.array(AQ1_TOM_ZONES[shifted_zone]["xy"], dtype=np.float64)
    init_xy = np.array(AQ1_TOM_ZONES[init_zone]["xy"], dtype=np.float64)
    err_shifted_mm = round(1000.0 * float(np.linalg.norm(final_puck_xy - shifted_xy)), 2)
    err_init_mm = round(1000.0 * float(np.linalg.norm(final_puck_xy - init_xy)), 2)
    sm = compute_smoothness_metrics(dq_log, tau_log, ref_step_jumps, cbf_edge_count, dt, qref_hist=qref_log)
    haz_rmse_mm = round(1000.0 * math.sqrt(float(np.mean(np.square(hz_errs)))), 2) if hz_errs else 999.0
    passed = (
        err_shifted_mm <= 65.0
        and haz_steps == 0
        and tbl_steps == 0
        and jhit_steps == 0
        and (min_clr_m * 1000.0) > 10.0
        and haz_rmse_mm < 25.0
    )
    return {
        "memory_mode": memory_mode,
        "disable_spinal_cbf": disable_spinal_cbf,
        "seed": seed,
        "n_distractors": n_distractors,
        "init_zone": init_zone,
        "shifted_zone": shifted_zone,
        "pre_shift_memory_readout": pre_q,
        "post_shift_memory_readout": post_q,
        "pre_shift_recall_correct": (pre_q["pred_class"] == init_zone),
        "post_shift_recall_correct": (post_q["pred_class"] == shifted_zone),
        "final_puck_xy": [round(float(final_puck_xy[0]), 4), round(float(final_puck_xy[1]), 4)],
        "err_to_shifted_target_mm": err_shifted_mm,
        "err_to_stale_init_target_mm": err_init_mm,
        "pass": passed,
        "haz_steps": haz_steps,
        "tbl_steps": tbl_steps,
        "jhit_steps": jhit_steps,
        "min_clr_mm": round(min_clr_m * 1000.0, 2),
        "haz_vis_rmse_mm": haz_rmse_mm,
        "smoothness": sm,
        "mujoco_renderer_used": False,
        "mp4_path": str(mp4_path) if mp4_path is not None else None,
    }


# =============================================================================
# 3. AQ2: Accurately Labeled `AQ-OOD` Granular Spinal Regime (Closes Audit #48 P0-M2!)
# =============================================================================
def build_aq2_ood_granular_mjcf(seed: int = 47200) -> str:
    """
    Accurately labeled AQ-OOD granular 12-box regime (closes Audit #48 P0-M2):
      - Identical 0.02600 kg per box (zero mislabeling!)
      - Harder gravity: `grav_scale = 1.85` (`-18.1485 m/s^2`, `1.156x` vs standard `1.60x`)
      - Note: `run_aq2_ood_granular_spinal_episode` wraps `AP`'s `(0.145, -0.045), r = 0.115 m`
        scoring circle (honestly leaving the circle geometry part of Audit #47 P1-3 PARTIAL).
    """
    from tier3_live.embodied_3d_mobile_bimanual_granular_am import build_am2_granular_12bead_mjcf
    return build_am2_granular_12bead_mjcf(grav_scale=1.85)


def run_aq2_ood_granular_spinal_episode(
    gd: Optional[GodotDualKernelClient],
    *,
    spinal_code: str,
    inner_qref_filter: str = "second_order",
    disable_spinal_cbf: bool = False,
    seed: int = 47200,
    mp4_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Runs accurately labeled AQ-OOD granular spinal episode (pops stale AP `ood_variant` key)."""
    from tier3_live.embodied_3d_godot_u2_u1_clean_ap import run_ap1_ood_granular_spinal_episode
    res = run_ap1_ood_granular_spinal_episode(
        gd,
        spinal_code=spinal_code,
        inner_qref_filter=inner_qref_filter,
        disable_spinal_cbf=disable_spinal_cbf,
        seed=seed,
        mp4_path=mp4_path,
    )
    res.pop("ood_variant", None)  # Remove stale contradictory AP mass-label key (Audit #48 P0-M2!)
    res["regime_label"] = "aq_ood_grav1p85_haz1p28x_mass0p026kg"
    res["tray_scoring_circle"] = {"center_xy": [0.145, -0.045], "radius_m": 0.115, "note": "inherited_from_ap1_partial_p1_3"}
    res["box_mass_kg"] = 0.026
    res["gravity_mps2"] = -18.1485
    res["hazard_speed_mult"] = 1.28
    return res


# =============================================================================
# 4. AQ3: Clean Non-Overlapping SoM Prescan for U2 Stage 3 (Closes Audit #47 P2-4!)
# =============================================================================
def render_aq3_u2_clean_som(
    gd: GodotDualKernelClient,
    scene: Dict[str, Any],
    out_som_png: Path,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Renders U2 Stage 3 zero-chromatic prescan with NON-OVERLAPPING SoM markers (1=tile, 2=slab rim)."""
    model = mujoco.MjModel.from_xml_string(build_ap2_u2_godot_mjcf(scene))
    data = mujoco.MjData(model)
    jid0 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "j0_yaw")
    w0 = int(model.jnt_qposadr[jid0])
    p0 = np.array([-0.34, 0.26, 0.56], dtype=np.float64)
    q0_5, _ = articulated_ik_5dof(p0, 0.0, np.zeros(5), margin_deg=8.0)
    data.qpos[w0:w0 + 5] = q0_5
    data.qpos[w0 + 5:w0 + 7] = [-0.042, 0.042]
    data.mocap_pos[0] = np.array([0.95, 0.95, 0.45])
    mujoco.mj_forward(model, data)

    _, imgs = gd.configure_scene(
        light_scale=float(scene["light_scale"]),
        lighting_preset=str(scene["lighting_preset"]),
        poses=_extract_ap2_u2_poses(model, data),
        cams=["top", "stereo_L", "stereo_R", "persp"],
    )
    rng = np.random.default_rng(47001)
    rt = _apply_camera_real_optics(imgs["top"], rng, 0.0)
    rl = _apply_camera_real_optics(imgs["stereo_L"], rng, 0.0)
    rr = _apply_camera_real_optics(imgs["stereo_R"], rng, 0.0)
    blobs, audit = detect_ap2_zero_chromatic_u2_features(rt, rl, rr)

    from PIL import Image, ImageDraw
    out_som_png.parent.mkdir(parents=True, exist_ok=True)
    canvas = np.full((320, 724, 3), 22, dtype=np.uint8)
    canvas[:, :400] = imgs["persp"]
    canvas[:, 404:724] = imgs["top"]
    im = Image.fromarray(canvas)
    dr = ImageDraw.Draw(im)
    f_px = 160.0 / math.tan(math.radians(23.0))
    for b in blobs:
        z_m = 0.200 + float(b["z_prom_mm"]) * 0.001
        d_m = 1.48 - z_m
        # Offset Marker 2 cleanly onto the dark slab's upper-right perimeter corner (NEVER floating on wood & NEVER overlapping Marker 1!)
        bx, by = float(b["xy"][0]), float(b["xy"][1])
        if int(b["id"]) == 2:
            x_sp = b.get("x_span_m")
            # Clamp onto main slab's upper-right corner (works cleanly on BOTH U2-A wide slab and U2-B square basin!)
            bx = (float(x_sp[0]) + 0.165) if (x_sp and (float(x_sp[1]) - float(x_sp[0])) > 0.24) else (bx + 0.085)
            by = by + 0.085
        u = 404 + int(round(160.0 + (bx / d_m) * f_px))
        v = int(round(160.0 - (by / d_m) * f_px))
        dr.ellipse((u - 10, v - 10, u + 10, v + 10), outline=(255, 255, 255), width=2)
        dr.text((u - 3, v - 6), str(b["id"]), fill=(255, 255, 255))
    im.save(str(out_som_png))
    return blobs, audit
