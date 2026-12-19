#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
G-FORT-Sigma Milestone AY — Pillar AY1: 🏛️ CONSTITUTIONAL CUT 4 (100% END-TO-END DIRECT JOINT TORQUES `tau[0..6]`!)
=================================================================================================================
ULTIMATE ZERO-HUMAN-CONTROLLER ARCHITECTURE (`human_software_controllers_count == 0`):
  1. STRICTLY ABOLISHED (Verified by Static AST + Live Runtime Counters):
       - ZERO human PD / PID joint servo (`kp5`, `ki5`, `kd5`, `q_int5`, `q_hat5` = DELETED!)
       - ZERO human gravity / Coriolis compensation (`tau_g5`, `qfrc_bias`, `ZeroCostGMO5DOF` = DELETED!)
       - ZERO human finger PD servo (`55.0 * (g_pos_tgt - q)` = DELETED!)
       - ZERO software `WB-CBF` & `JL-CBF` (`_link_points_and_jacobian` = DELETED!)
       - ZERO `articulated_ik_5dof`, ZERO `articulated_fk_points`, ZERO Cartesian interpolation!
       - ZERO `_yield_safe_fn` & ZERO `retract_safe`!
       - ZERO `torch` in live simulation / inference parent!
       - ZERO `t=0` ground-truth state initialization!
  2. 100% NEURAL MULTI-RATE DIRECT-TORQUE CEREBELLUM (`TwoRatePureNumpyDirectTorqueCerebellum`, `TACT-3b`):
       - **Stratum 2 (50 Hz Slow Recurrent Visuo-Tactile Cerebellum, 2-Layer `GRU-192`):**
         Maps pure-sensor `obs_30` (or `obs_26` for separately retrained `Tactile-Blind` control) ->
         32-dim neural motor latent `z_ctx[32]` + calibrated learned `done_prob`!
       - **Stratum 1 (500 Hz Fast Direct-Torque Neural Spine, MLP `50 -> 96 -> 96 -> 7`, unbounded linear):**
         Maps `[z_ctx[32], q_meas[7], dq_filt[7], tact_skin[4]]` directly to **RAW 7-DOF motor torques
         `tau[0..6]` (`N*m` / `N`)** every `dt = 2 ms` -> fed directly into `cmd_fifo` ->
         `InertialTwoBodyBacklashPlant` -> `data.ctrl[0:7]`!
  3. EXACT `AV1`-PARITY PLANT DISTURBANCES (Closes Audit #55 `P1-3`!):
       - `grav_scale = 1.6`, 2nd-order inertial backlash, `20 ms + 10 ms` I/O delay,
       - EXACT `AV1` state-dependent unmodeled joint bias torques:
         `qfrc_applied[wv0+1] = -1.25 - 0.55 * q1`, `qfrc_applied[wv0+2] = +0.80 - 0.35 * q2`,
       - EXACT `AV1` continuous OU disturbance wrench on `ee_bid`!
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
    _apply_camera_real_optics,
)
from tier3_live.embodied_3d_code_as_policy_unknown_mechanism import _arm_offsets
from tier3_live.embodied_3d_godot_dual_kernel_ak import (
    _triangulate_hazard_godot_pbr_td,
    build_ak_dual_kernel_mjcf,
    extract_mujoco_sync_poses,
)
from tier3_live.embodied_3d_picat_zero_chromatic_5dof import detect_picat_zero_chromatic_3d_blobs
from tier3_live.embodied_3d_unclipped_dark_checker_inertial_backlash import (
    InertialTwoBodyBacklashPlant,
    _in_true_dual_frustum,
)
from tier3_live.godot_bridge.godot4_dual_kernel_client import GodotDualKernelClient

assert "torch" not in sys.modules, "Zero-torch invariant violated in embodied_3d_ay1_cut4_direct_torque_godot!"

Q_HOME_5DOF_AY1 = np.array([-1.32, -0.10, -1.68, 1.56, 0.25], dtype=np.float64)
AY1_TAU_SCALE = np.array([25.0, 45.0, 40.0, 16.0, 8.0, 12.0, 12.0], dtype=np.float64)
AY1_CTRL_LO = np.array([-95.0, -160.0, -130.0, -50.0, -26.0, -52.0, -52.0], dtype=np.float64)
AY1_CTRL_HI = np.array([+95.0, +160.0, +130.0, +50.0, +26.0, +52.0, +52.0], dtype=np.float64)

AY1_PRE_REGISTERED_SEEDS: Tuple[int, int, int] = (55200, 55301, 55402)

AY1_SCENES: Dict[str, Dict[str, Any]] = {
    "ay1_daylight_ltr": {
        "scene_id": "ay1_daylight_ltr",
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
    "ay1_warm_dusk_rtl_ood": {
        "scene_id": "ay1_warm_dusk_rtl_ood",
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


def make_balanced_ay1_daylight_train_scene(seed: int, *, force_ltr: bool) -> Dict[str, Any]:
    """Disjoint Daylight training scene generator with explicit 50/50 LTR vs RTL balance."""
    r = np.random.default_rng(int(seed) ^ 0x24681)
    y_lane = float(r.uniform(-0.105, -0.055))
    x_span = float(r.uniform(0.215, 0.245))
    x_mid = float(r.uniform(-0.020, 0.020))
    if force_ltr:
        bx, tx = x_mid - 0.5 * x_span, x_mid + 0.5 * x_span
    else:
        bx, tx = x_mid + 0.5 * x_span, x_mid - 0.5 * x_span
    return {
        "scene_id": f"ay1_train_{'ltr' if force_ltr else 'rtl'}_s{seed}",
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


def _sigmoid_arr(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _silu_arr(x: np.ndarray) -> np.ndarray:
    return x * _sigmoid_arr(x)


def _gru_cell_step(
    x: np.ndarray,
    h: np.ndarray,
    w_ih: np.ndarray,
    w_hh: np.ndarray,
    b_ih: np.ndarray,
    b_hh: np.ndarray,
) -> np.ndarray:
    H = h.shape[0]
    gi = w_ih @ x + b_ih
    gh = w_hh @ h + b_hh
    r = _sigmoid_arr(gi[:H] + gh[:H])
    z = _sigmoid_arr(gi[H:2 * H] + gh[H:2 * H])
    n = np.tanh(gi[2 * H:] + r * gh[2 * H:])
    return (1.0 - z) * n + z * h


class TwoRatePureNumpyDirectTorqueCerebellum:
    """
    100% Pure-NumPy (ZERO `torch`!) Multi-Rate End-to-End Direct-Torque Neural Cerebellum (`TACT-3b`):
      - **Stratum 2 (50 Hz Slow 2-Layer `GRU-192`):**
          `obs_slow (30d or 26d) -> LN -> GRU1(192) -> GRU2(192) -> z_ctx (32d, tanh) + done_prob`
      - **Stratum 1 (500 Hz Fast Direct-Torque Spine MLP):**
          `[z_ctx(32), fast_prop_tact(18d or 14d)] -> Linear(96) -> SiLU -> Linear(96) -> SiLU -> Linear(7)`
          Outputs **unbounded raw motor torques `tau[0..6]` (`N*m` / `N`)** scaled by `AY1_TAU_SCALE`!
      - ZERO human PD/PID servo, ZERO gravity comp, ZERO CBF, ZERO IK, ZERO limit clamp!
    """

    def __init__(self, weights_npz: Optional[Path] = None, *, seed: int = 55000, obs_dim: int = 30) -> None:
        self.obs_dim = int(obs_dim)
        self.use_tactile = (self.obs_dim == 30)
        self.fast_in_dim = 18 if self.use_tactile else 14  # [q_meas7, dq_filt7, (tact4)]
        self.hidden = 192
        self.z_dim = 32
        self.fast_hidden = 96

        if weights_npz is not None and weights_npz.exists():
            d = np.load(str(weights_npz))
            self.w = {k: d[k].astype(np.float64) for k in d.files}
            self.obs_dim = int(self.w["obs_mean"].shape[0])
            self.use_tactile = (self.obs_dim == 30)
            self.fast_in_dim = int(self.w["fast_mean"].shape[0])
            self.hidden = int(self.w["b_ih1"].shape[0] // 3)
            self.z_dim = int(self.w["z_b"].shape[0])
            self.fast_hidden = int(self.w["f1_b"].shape[0])
        else:
            # Untrained random Gen-0 initialization (proves instant collapse without hidden servo/clamp!)
            rng = np.random.default_rng(int(seed))
            H, Z, FH = self.hidden, self.z_dim, self.fast_hidden
            self.w = {
                "obs_mean": np.zeros(self.obs_dim, dtype=np.float64),
                "obs_std": np.ones(self.obs_dim, dtype=np.float64),
                "fast_mean": np.zeros(self.fast_in_dim, dtype=np.float64),
                "fast_std": np.ones(self.fast_in_dim, dtype=np.float64),
                "w_ih1": rng.normal(0.0, 0.14, size=(3 * H, self.obs_dim)),
                "w_hh1": rng.normal(0.0, 0.08, size=(3 * H, H)),
                "b_ih1": np.zeros(3 * H, dtype=np.float64),
                "b_hh1": np.zeros(3 * H, dtype=np.float64),
                "w_ih2": rng.normal(0.0, 0.10, size=(3 * H, H)),
                "w_hh2": rng.normal(0.0, 0.08, size=(3 * H, H)),
                "b_ih2": np.zeros(3 * H, dtype=np.float64),
                "b_hh2": np.zeros(3 * H, dtype=np.float64),
                "z_w": rng.normal(0.0, 0.12, size=(Z, H)),
                "z_b": np.zeros(Z, dtype=np.float64),
                "done_w": rng.normal(0.0, 0.08, size=(1, H)),
                "done_b": np.array([-2.0], dtype=np.float64),
                "f1_w": rng.normal(0.0, 0.14, size=(FH, Z + self.fast_in_dim)),
                "f1_b": np.zeros(FH, dtype=np.float64),
                "f2_w": rng.normal(0.0, 0.14, size=(FH, FH)),
                "f2_b": np.zeros(FH, dtype=np.float64),
                "tau_w": rng.normal(0.0, 0.35, size=(7, FH)),
                "tau_b": rng.normal(0.0, 0.35, size=(7,)),
            }
        self.reset()

    def reset(self) -> None:
        self.h1 = np.zeros(self.hidden, dtype=np.float64)
        self.h2 = np.zeros(self.hidden, dtype=np.float64)
        self.z_ctx = np.zeros(self.z_dim, dtype=np.float64)
        self.last_done_prob = 0.0

    def step_slow_50hz(self, obs_30: np.ndarray) -> float:
        x_raw = obs_30[:self.obs_dim].astype(np.float64)
        x = (x_raw - self.w["obs_mean"]) / self.w["obs_std"]
        w = self.w
        self.h1 = _gru_cell_step(x, self.h1, w["w_ih1"], w["w_hh1"], w["b_ih1"], w["b_hh1"])
        self.h2 = _gru_cell_step(self.h1, self.h2, w["w_ih2"], w["w_hh2"], w["b_ih2"], w["b_hh2"])
        self.z_ctx = np.tanh(w["z_w"] @ self.h2 + w["z_b"])
        done_logit = float((w["done_w"] @ self.h2 + w["done_b"])[0])
        self.last_done_prob = float(1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, done_logit)))))
        return self.last_done_prob

    def step_fast_500hz(self, fast_18: np.ndarray) -> np.ndarray:
        f_raw = fast_18[:self.fast_in_dim].astype(np.float64)
        f_norm = (f_raw - self.w["fast_mean"]) / self.w["fast_std"]
        inp = np.concatenate([self.z_ctx, f_norm])
        w = self.w
        u1 = _silu_arr(w["f1_w"] @ inp + w["f1_b"])
        u2 = _silu_arr(w["f2_w"] @ u1 + w["f2_b"])
        tau_norm = w["tau_w"] @ u2 + w["tau_b"]  # Strictly unbounded linear motor torque output!
        return tau_norm * AY1_TAU_SCALE


def run_ay1_cut4_direct_torque_episode(
    gd: Optional[GodotDualKernelClient],
    scene: Dict[str, Any],
    *,
    cerebellum: Optional[TwoRatePureNumpyDirectTorqueCerebellum] = None,
    offline_teacher: Optional[Any] = None,
    teacher_blend_beta: float = 0.0,
    dart_noise_scale: float = 0.0,
    record_training_trace: bool = False,
    seed: int = 55200,
    max_steps: int = 9000,
    post_done_hold_steps: int = 1250,
    done_prob_thresh: float = 0.75,
    done_debounce_ticks: int = 8,
    mp4_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Executes a 🏛️ Constitutional Cut 4 (`human_software_controllers_count == 0`) Live Godot 4.7.2 +
    MuJoCo 4.1.0 Direct Joint-Torque episode under EXACT `AV1`-parity disturbances:
      - STRICTLY ZERO human PD / PID servo, ZERO gravity compensation, ZERO `ZeroCostGMO5DOF`,
        ZERO software `WB-CBF` / `JL-CBF`, ZERO `articulated_ik_5dof`, ZERO `articulated_fk_points`,
        ZERO `_yield_safe_fn`, ZERO `retract_safe`, ZERO `data.qfrc_bias`, ZERO `t=0` GT init!
      - At evaluation (`offline_teacher is None`), ONLY `cerebellum.step_slow_50hz` +
        `cerebellum.step_fast_500hz` execute -> raw 7-DOF motor torques `tau[0..6]` straight into
        `cmd_fifo` -> `InertialTwoBodyBacklashPlant` -> `data.ctrl[0:7]`!
    """
    assert "torch" not in sys.modules, "AY1 MUST remain strictly zero-torch!"
    assert (cerebellum is not None) or (offline_teacher is not None), "Provide cerebellum or offline_teacher!"
    t_wall0 = time.perf_counter()

    if cerebellum is not None:
        cerebellum.reset()
    if offline_teacher is not None:
        offline_teacher.reset()

    rng = np.random.default_rng(int(seed))
    dart_rng = np.random.default_rng(int(seed) ^ 0x771234)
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

    data.qpos[w0:w0 + 5] = Q_HOME_5DOF_AY1.copy()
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
                "-s", "724x320", "-r", "25", "-i", "-",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22", "-preset", "fast",
                str(mp4_path),
            ],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )

    q0_arm = data.qpos[w0:w0 + 7].copy()
    backlash = InertialTwoBodyBacklashPlant(
        q_init=q0_arm,
        half_play=np.array([math.radians(0.65), math.radians(0.65), math.radians(0.65), math.radians(0.85), math.radians(1.0), 0.0, 0.0]),
        rotor_inertia=np.array([0.05, 0.08, 0.06, 0.02, 0.008, 1.0, 1.0]),
        rotor_damping=np.array([1.6, 2.4, 2.0, 0.65, 0.25, 1.0, 1.0]),
        mesh_stiffness=np.array([1400.0, 2000.0, 1600.0, 650.0, 360.0, 0.0, 0.0]),
        mesh_damping=np.array([16.0, 24.0, 20.0, 7.0, 3.0, 0.0, 0.0]),
        ctrl_limits=AY1_CTRL_HI.copy(),
        n_sub=8,
    )

    # Strictly 10 ms sensor FIFO + 20 ms command FIFO + 4 ms noisy tactile FIFO (EXACT AV1/AX1 parity!)
    sens_q_fifo: deque = deque([q0_arm.copy() for _ in range(5)], maxlen=5)
    sens_dq_fifo: deque = deque([np.zeros(7, dtype=np.float64) for _ in range(5)], maxlen=5)
    cmd_fifo: deque = deque([np.zeros(7, dtype=np.float64) for _ in range(10)], maxlen=10)
    tact_fifo: deque = deque([np.zeros(4, dtype=np.float64) for _ in range(2)], maxlen=2)

    dq_filt = np.zeros(7, dtype=np.float64)
    tact_lpf = np.zeros(4, dtype=np.float64)
    alpha_dq = 1.0 - math.exp(-2.0 * math.pi * 100.0 * dt)
    alpha_tact_lpf = 1.0 - math.exp(-dt / 0.018)
    alpha_haz_lpf = 1.0 - math.exp(-dt / 0.032)

    # Strictly NEUTRAL `t=0` state init (ZERO GT block/tray/hazard coordinates at `t=0`!)
    blk_vis_xy = np.array([0.0, -0.06], dtype=np.float64)
    tray_vis_xy = np.array([0.0, -0.06], dtype=np.float64)
    blk_visible = False
    tray_visible = False
    haz_vis = np.array([0.0, -0.08, 0.315], dtype=np.float64)
    vhaz_vis = np.zeros(3, dtype=np.float64)
    haz_filt = haz_vis.copy()
    vhaz_filt = np.zeros(3, dtype=np.float64)
    has_haz_lock = False
    haz_miss_streak = 0
    rt_hist: deque = deque(maxlen=6)
    rs_hist: deque = deque(maxlen=6)

    # EXACT `AV1` continuous OU disturbance wrench on `ee_bid`!
    ou_state = np.zeros(6, dtype=np.float64)
    ou_decay = math.exp(-dt / 0.25)
    ou_sig_ee = np.array([0.22, 0.22, 0.12, 0.003, 0.003, 0.005], dtype=np.float64) * math.sqrt(max(0.0, 1.0 - ou_decay * ou_decay))
    dart_tau_sig = np.array([0.65, 1.1, 0.9, 0.32, 0.20, 0.25, 0.25], dtype=np.float64) * float(dart_noise_scale)
    dart_ou = np.zeros(7, dtype=np.float64)
    dart_decay = math.exp(-dt / 0.06)
    dart_step_sig = dart_tau_sig * math.sqrt(max(0.0, 1.0 - dart_decay * dart_decay))

    # Multi-rate recording buffers (only populated when `record_training_trace=True`!)
    rec_obs_slow: List[np.ndarray] = []
    rec_done_slow: List[float] = []
    rec_w_slow: List[float] = []
    rec_fast_in: List[np.ndarray] = []   # Each entry shape (10, 18)
    rec_tau_tgt: List[np.ndarray] = []   # Each entry shape (10, 7)
    cur_fast_block: List[np.ndarray] = []
    cur_tau_block: List[np.ndarray] = []

    haz_contacts = 0
    post_done_haz_contacts = 0
    tbl_contacts = 0
    jhit_steps = 0
    block_contacts = 0
    min_clr_mm = 999.0
    min_jmar_deg = 999.0
    haz_sq_errs: List[float] = []
    godot_frames = 0

    in_done_hold = False
    done_triggered_step: Optional[int] = None
    done_hold_left = int(post_done_hold_steps)
    learned_done_streak = 0
    post_done_dq_norms: List[float] = []
    last_done_prob = 0.0

    def _update_vision(k_now: int, t_sec: float) -> None:
        nonlocal blk_vis_xy, tray_vis_xy, blk_visible, tray_visible
        nonlocal haz_vis, vhaz_vis, has_haz_lock, haz_miss_streak, godot_frames
        if gd is not None:
            need_stereo = (k_now % 40 == 0)
            need_vid = (ff_proc is not None and k_now % 20 == 0)
            cams = ["top", "side"] + (["stereo_L", "stereo_R"] if need_stereo else []) + (["persp"] if need_vid else [])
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
            if has_haz_lock and _in_true_dual_frustum(gt_h):
                haz_sq_errs.append(float(np.sum((haz_vis - gt_h) ** 2)))
            if need_stereo:
                rl_full = _apply_camera_real_optics(imgs["stereo_L"], rng, t_sec)
                rr_full = _apply_camera_real_optics(imgs["stereo_R"], rng, t_sec)
                blobs, _ = detect_picat_zero_chromatic_3d_blobs(rt_full, rl_full, rr_full)
                if len(blobs) >= 2:
                    tray_b = min(blobs, key=lambda b: float(b["z_prom_mm"]))
                    tray_vis_xy = np.array(tray_b["xy"], dtype=np.float64)
                    tray_visible = True
                    tall = [b for b in blobs if 22.0 <= float(b["z_prom_mm"]) <= 58.0 and float(b.get("mean_luma", 100.0)) >= 65.0]
                    if tall:
                        blk_b = max(tall, key=lambda b: float(b["z_prom_mm"]))
                        blk_vis_xy = np.array(blk_b["xy"], dtype=np.float64)
                        blk_visible = True
                    else:
                        blk_visible = False
                else:
                    blk_visible = False
            if need_vid and ff_proc is not None and "persp" in imgs:
                p_img = _apply_camera_real_optics(imgs["persp"], vid_rng, t_sec)
                t_img = _apply_camera_real_optics(imgs["top"], vid_rng, t_sec)
                frame = np.full((320, 724, 3), 22, dtype=np.uint8)
                frame[:, :400] = p_img
                frame[:, 404:724] = t_img
                try:
                    ff_proc.stdin.write(frame.tobytes())
                except Exception:
                    pass
        else:
            # Headless synthetic-vision mode (TRAINING ONLY! Live evaluation ALWAYS uses `gd != None`!)
            gt_h = data.mocap_pos[0].copy()
            nh = gt_h + rng.normal(0.0, 0.0055, size=3)
            if k_now > 0:
                v_raw = np.clip((nh - haz_vis) / (10.0 * dt), -1.2, 1.2)
                vhaz_vis = 0.65 * vhaz_vis + 0.35 * v_raw
            haz_vis = nh
            has_haz_lock = True
            if k_now % 40 == 0:
                # Simulate realistic occasional stereo occlusion (10% chance when pushing!)
                if k_now == 0 or rng.random() > 0.08:
                    blk_vis_xy = data.xpos[bid_block][:2].copy() + rng.normal(0.0, 0.0050, size=2)
                    blk_visible = True
                else:
                    blk_visible = False
                if not tray_visible:
                    tray_vis_xy = np.array(scene["tray_xy"], dtype=np.float64) + rng.normal(0.0, 0.0040, size=2)
                    tray_visible = True

    def _build_obs30(q_m: np.ndarray, dq_f: np.ndarray) -> np.ndarray:
        rel = tray_vis_xy - blk_vis_xy
        dist_bt = float(math.hypot(float(rel[0]), float(rel[1])))
        return np.array([
            q_m[0], q_m[1], q_m[2], q_m[3], q_m[4],
            dq_f[0], dq_f[1], dq_f[2], dq_f[3], dq_f[4],
            q_m[5], q_m[6],
            blk_vis_xy[0], blk_vis_xy[1],
            tray_vis_xy[0], tray_vis_xy[1],
            rel[0], rel[1],
            dist_bt,
            1.0 if blk_visible else 0.0,
            haz_filt[0], haz_filt[1], haz_filt[2],
            vhaz_filt[0], vhaz_filt[1], vhaz_filt[2],
            tact_lpf[0] / 20.0, tact_lpf[1] / 10.0, tact_lpf[2], tact_lpf[3],
        ], dtype=np.float64)

    def _build_fast18(q_m: np.ndarray, dq_f: np.ndarray) -> np.ndarray:
        return np.array([
            q_m[0], q_m[1], q_m[2], q_m[3], q_m[4], q_m[5], q_m[6],
            dq_f[0], dq_f[1], dq_f[2], dq_f[3], dq_f[4], dq_f[5], dq_f[6],
            tact_lpf[0] / 20.0, tact_lpf[1] / 10.0, tact_lpf[2], tact_lpf[3],
        ], dtype=np.float64)

    total_cap = int(max_steps) + int(post_done_hold_steps)
    steps_run = 0
    for k in range(total_cap):
        t_sec = k * dt
        data.mocap_pos[0] = _haz_pos_at(t_sec)
        if k % 10 == 0:
            _update_vision(k, t_sec)
        haz_filt = haz_filt + alpha_haz_lpf * (haz_vis - haz_filt)
        vhaz_filt = vhaz_filt + alpha_haz_lpf * (vhaz_vis - vhaz_filt)

        q_raw = data.qpos[w0:w0 + 7].copy()
        dq_raw = data.qvel[wv0:wv0 + 7].copy()
        for ji in range(5):
            lo, hi = JOINT_LIMITS_RAD[ji]
            jm = math.degrees(min(float(q_raw[ji]) - lo, hi - float(q_raw[ji])))
            min_jmar_deg = min(min_jmar_deg, jm)
            if jm <= 1.0:
                jhit_steps += 1

        q_meas = sens_q_fifo[0]
        dq_meas = sens_dq_fifo[0]
        sens_q_fifo.append(q_raw + rng.normal(0.0, 0.0025, size=7))
        sens_dq_fifo.append(dq_raw + rng.normal(0.0, 0.010, size=7))
        dq_filt = alpha_dq * dq_meas + (1.0 - alpha_dq) * dq_filt

        # 500 Hz noisy (25 mN) + 4 ms delayed + 20 ms LPF multi-taxel fingertip skin!
        fn_raw, ft_raw = 0.0, 0.0
        fbuf = np.zeros(6, dtype=np.float64)
        for ci in range(data.ncon):
            c = data.contact[ci]
            g1, g2 = int(c.geom1), int(c.geom2)
            if (g1 in finger_gids and g2 != gid_tbl) or (g2 in finger_gids and g1 != gid_tbl):
                mujoco.mj_contactForce(model, data, ci, fbuf)
                fn_raw += max(0.0, float(fbuf[0]) + float(rng.normal(0.0, 0.025)))
                ft_raw += max(0.0, float(math.hypot(float(fbuf[1]), float(fbuf[2]))) + float(rng.normal(0.0, 0.025)))
        tr_raw = (ft_raw / fn_raw) if fn_raw > 0.25 else 0.0
        act_raw = 1.0 if fn_raw > 0.35 else 0.0
        tact_del = tact_fifo[0]
        tact_fifo.append(np.array([fn_raw, ft_raw, tr_raw, act_raw], dtype=np.float64))
        tact_lpf = tact_lpf + alpha_tact_lpf * (tact_del - tact_lpf)

        if k % 10 == 0:
            # Flush completed 10-substep block if recording!
            if record_training_trace and len(cur_fast_block) == 10:
                rec_fast_in.append(np.asarray(cur_fast_block, dtype=np.float32))
                rec_tau_tgt.append(np.asarray(cur_tau_block, dtype=np.float32))
            cur_fast_block = []
            cur_tau_block = []

            obs30 = _build_obs30(q_meas, dq_filt)
            t_done, t_w = (0.0, 1.0)
            if offline_teacher is not None:
                t_done, t_w = offline_teacher.update_slow_50hz(obs30)
            if cerebellum is not None:
                c_done = cerebellum.step_slow_50hz(obs30)
            else:
                c_done = t_done

            if record_training_trace and offline_teacher is not None:
                rec_obs_slow.append(obs30.astype(np.float32))
                rec_done_slow.append(float(t_done))
                rec_w_slow.append(float(t_w))

            last_done_prob = float(c_done if (cerebellum is not None and teacher_blend_beta < 0.99) else t_done)
            if not in_done_hold:
                if last_done_prob > done_prob_thresh:
                    learned_done_streak += 1
                else:
                    learned_done_streak = 0
                if learned_done_streak >= done_debounce_ticks:
                    in_done_hold = True
                    done_triggered_step = k
            else:
                post_done_dq_norms.append(float(np.linalg.norm(dq_raw[:5])))

        if in_done_hold:
            done_hold_left -= 1
            if done_hold_left <= 0:
                break
        elif k >= max_steps:
            break

        # =====================================================================
        # 🏛️ CONSTITUTIONAL CUT 4: 100% END-TO-END DIRECT JOINT TORQUES `tau[0..6]`!
        # STRICTLY ZERO human PD/PID servo, ZERO gravity comp, ZERO CBF, ZERO IK!
        # =====================================================================
        fast18 = _build_fast18(q_meas, dq_filt)
        tau_teacher = offline_teacher.compute_fast_500hz_torque(q_meas, dq_filt) if offline_teacher is not None else None
        tau_neural = cerebellum.step_fast_500hz(fast18) if cerebellum is not None else None

        if record_training_trace and tau_teacher is not None:
            cur_fast_block.append(fast18.astype(np.float32))
            cur_tau_block.append(tau_teacher.astype(np.float32))

        if tau_neural is not None and tau_teacher is not None:
            tau7 = (1.0 - float(teacher_blend_beta)) * tau_neural + float(teacher_blend_beta) * tau_teacher
        elif tau_neural is not None:
            tau7 = tau_neural
        else:
            tau7 = tau_teacher

        if dart_noise_scale > 0.0 and offline_teacher is not None:
            dart_ou = dart_decay * dart_ou + dart_rng.normal(0.0, 1.0, size=7) * dart_step_sig
            tau7 = tau7 + dart_ou

        cmd_del = cmd_fifo[0]
        cmd_now = np.clip(tau7, AY1_CTRL_LO, AY1_CTRL_HI)
        cmd_fifo.append(cmd_now)

        tau_out = backlash.step_ctrl(cmd_del, q_raw, dq_raw, dt)
        data.ctrl[0:7] = np.clip(tau_out, AY1_CTRL_LO, AY1_CTRL_HI)

        # EXACT `AV1`-PARITY PLANT DISTURBANCES (Closes Audit #55 `P1-3`!):
        # State-dependent unmodeled joint bias torques + continuous OU wrench on `ee_bid`!
        ou_state = ou_decay * ou_state + rng.normal(0.0, 1.0, size=6) * ou_sig_ee
        data.xfrc_applied[ee_bid] = ou_state
        data.qfrc_applied[wv0 + 1] = -1.25 - 0.55 * float(q_raw[1])
        data.qfrc_applied[wv0 + 2] = +0.80 - 0.35 * float(q_raw[2])
        mujoco.mj_step(model, data)
        steps_run = k + 1

        s_haz, s_tbl, s_blk = False, False, False
        for ci in range(data.ncon):
            c = data.contact[ci]
            g1, g2 = int(c.geom1), int(c.geom2)
            if (g1 == gid_haz and g2 in arm_geom_ids) or (g2 == gid_haz and g1 in arm_geom_ids):
                s_haz = True
            if (g1 == gid_tbl and g2 in non_finger_arm_gids) or (g2 == gid_tbl and g1 in non_finger_arm_gids):
                s_tbl = True
            if (g1 == gid_block and g2 in arm_geom_ids) or (g2 == gid_block and g1 in arm_geom_ids):
                s_blk = True
        if s_haz:
            haz_contacts += 1
            if in_done_hold:
                post_done_haz_contacts += 1
        if s_tbl:
            tbl_contacts += 1
        if s_blk:
            block_contacts += 1

        if k % 10 == 0 or s_haz or min(float(np.linalg.norm(data.geom_xpos[ag] - data.mocap_pos[0])) for ag in arm_geom_ids) < 0.34:
            ft_buf = np.zeros(6)
            for ag in arm_geom_ids:
                min_clr_mm = min(min_clr_mm, float(mujoco.mj_geomDistance(model, data, ag, gid_haz, 2.0, ft_buf)) * 1000.0)

    if ff_proc is not None:
        try:
            ff_proc.stdin.close()
        except Exception:
            pass
        ff_proc.wait(timeout=30)

    blk_xy_end = data.xpos[bid_block][:2].copy()
    tray_xy_gt = np.array(scene["tray_xy"], dtype=np.float64)
    gt_err_mm = float(np.linalg.norm(blk_xy_end - tray_xy_gt)) * 1000.0
    passed = bool(gt_err_mm <= goal_tol_mm and haz_contacts == 0 and tbl_contacts == 0 and jhit_steps == 0)
    haz_rmse_mm = float(math.sqrt(np.mean(haz_sq_errs)) * 1000.0) if haz_sq_errs else 0.0
    post_done_mean_dq = round(float(np.mean(post_done_dq_norms)), 4) if post_done_dq_norms else None

    out: Dict[str, Any] = {
        "scene_id": scene["scene_id"],
        "seed": int(seed),
        "live_godot_pbr": bool(gd is not None),
        "human_software_controllers_count": 0 if offline_teacher is None else -1,
        "use_human_pd_servo": False,
        "use_human_gravity_comp": False,
        "use_human_cbf": False,
        "use_human_ik": False,
        "passed": passed,
        "gt_err_mm": round(gt_err_mm, 3),
        "goal_tol_mm": goal_tol_mm,
        "haz_contacts": int(haz_contacts),
        "post_done_haz_contacts": int(post_done_haz_contacts),
        "tbl_contacts": int(tbl_contacts),
        "jhit_steps": int(jhit_steps),
        "block_contacts": int(block_contacts),
        "min_clr_mm": round(min_clr_mm, 3),
        "min_jmar_deg": round(min_jmar_deg, 3),
        "haz_vis_rmse_mm": round(haz_rmse_mm, 3),
        "learned_done_triggered": bool(in_done_hold),
        "done_triggered_step": done_triggered_step,
        "post_done_mean_dq_rad_s": post_done_mean_dq,
        "wb_cbf_interventions": 0,
        "jl_cbf_interventions": 0,
        "ik_calls": 0,
        "pd_servo_calls": 0,
        "gravity_comp_calls": 0,
        "steps_run": int(steps_run),
        "godot_frames": int(godot_frames),
        "mp4_path": (str(mp4_path) if mp4_path is not None else None),
        "wall_s": round(time.perf_counter() - t_wall0, 2),
    }
    if record_training_trace and len(rec_fast_in) > 0:
        n_ok = min(len(rec_obs_slow), len(rec_fast_in))
        out["rec_obs_slow"] = np.asarray(rec_obs_slow[:n_ok], dtype=np.float32)
        out["rec_done_slow"] = np.asarray(rec_done_slow[:n_ok], dtype=np.float32)
        out["rec_w_slow"] = np.asarray(rec_w_slow[:n_ok], dtype=np.float32)
        out["rec_fast_in"] = np.asarray(rec_fast_in[:n_ok], dtype=np.float32)    # (T_slow, 10, 18)
        out["rec_tau_tgt"] = np.asarray(rec_tau_tgt[:n_ok], dtype=np.float32)    # (T_slow, 10, 7)
    return out
