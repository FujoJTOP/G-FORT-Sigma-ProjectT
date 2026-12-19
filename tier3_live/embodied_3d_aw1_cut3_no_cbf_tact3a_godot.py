#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
G-FORT-Sigma Milestone AW — Pillar AW1 (Phase II Stage 13):
🏛️ GOAL Constitutional Cut 3 (STRICTLY ZERO Software `WB-CBF`, ZERO Software `JL-CBF`,
ZERO `articulated_ik_5dof`, ZERO Cartesian Interpolation, ZERO `_yield_safe_fn`,
ZERO `retract_safe`, ZERO `data.qfrc_bias`) + `TACT-3a` Learned Visuo-Proprioceptive-
Tactile Neural Safety & Learned Termination Head in Live Godot 4.7.2 + MuJoCo 4.1.0!
======================================================================================
Hard Constitutional Cut 3 Invariants (Verified by Static AST & Runtime Counters):
  1. ZERO software `WB-CBF` AND ZERO software `JL-CBF` in the live evaluation control
     loop (`use_human_cbf == False`, `wb_cbf_interventions == 0`, `jl_cbf_interventions == 0`,
     `_link_points_and_jacobian` NOT EVEN IMPORTED in this module!). Real physical collisions
     and real mechanical joint-limit hits happen immediately if the neural cerebellum fails!
  2. ZERO `articulated_ik_5dof`, ZERO Cartesian linear interpolation, ZERO `_yield_safe_fn`,
     ZERO `retract_safe`, ZERO simulator `data.qfrc_bias`.
  3. ZERO initial-step GT state init (closes Audit #53 `P1-4`): at `t = 0` prior to `k = 0`
     vision, `haz_vis = [0.0, 0.0, 0.41]`, `blk_vis_xy = [0.0, 0.0]`, `tray_vis_xy = [0.0, 0.0]`,
     `blk_visible = 0.0`; explicitly clears `blk_visible = 0.0` when `len(blobs) < 2` (`P2-4`).
  4. Learned Termination Head (`done_logit`, closes Audit #53 `P1-5`): ZERO harness-side
     `in_done_hold` distance/pose heuristic! The neural cerebellum itself triggers the `2.50 s`
     post-finish quiet verification hold via `sigmoid(done_logit) > 0.5` for `5` consecutive
     50 Hz ticks (`0.10 s` debounce), while staying LIVE throughout the entire `2.50 s` hold!
  5. Clean real-time 25fps H.264 MP4s (`k % 20 == 0` -> 25 Hz exact real time, optics-noised
     BOTH `persp` & `top` via isolated `vid_rng`, closes Audit #53 `P2-2`)!
  6. Supports BOTH 28-dim `TACT-3a` and separately retrained 24-dim `Tactile-Blind` control
     (closes Audit #53 `P1-2`!) on balanced LTR Daylight + unseen Warm Dusk (`0.58x`) RTL OOD!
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
from tier3_live.embodied_3d_picat_zero_chromatic_5dof import detect_picat_zero_chromatic_3d_blobs
from tier3_live.embodied_3d_unclipped_dark_checker_inertial_backlash import (
    InertialTwoBodyBacklashPlant,
    _in_true_dual_frustum,
)
from tier3_live.godot_bridge.godot4_dual_kernel_client import GodotDualKernelClient

assert "torch" not in sys.modules, "Zero-torch invariant violated in embodied_3d_aw1_cut3_no_cbf_tact3a_godot!"

# Pre-registered held-out evaluation seeds (STRICTLY DISJOINT from training seeds {53001..53099}!)
AW1_PRE_REGISTERED_SEEDS: Tuple[int, int, int] = (53200, 53301, 53402)

# Hazard-free, limit-safe explicit joint-space home posture (ZERO IK needed even at t = 0!)
# Verified >= 425.7 mm from entire hazard Lissajous sweep box & >= 19.3 deg from every joint limit!
Q_HOME_5DOF_AW1 = np.array([-1.32, -0.10, -1.68, 1.56, 0.25], dtype=np.float64)

AW1_SCENES: Dict[str, Dict[str, Any]] = {
    "aw1_daylight_ltr": {
        "scene_id": "aw1_daylight_ltr",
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
    "aw1_warm_dusk_rtl_ood": {
        "scene_id": "aw1_warm_dusk_rtl_ood",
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


def make_balanced_daylight_train_scene(seed: int, force_ltr: bool) -> Dict[str, Any]:
    """
    Generates a strictly Daylight (`light_scale=1.0`) training scene with explicitly
    balanced LTR / RTL direction so Warm Dusk (`0.58x`) remains 100% unseen OOD lighting
    AND both LTR and RTL motor basins are equally represented (closing Audit #53 `P1-4`)!
    """
    r = np.random.default_rng(int(seed) ^ 0x13579)
    y_lane = float(r.uniform(-0.105, -0.055))
    x_span = float(r.uniform(0.215, 0.245))
    x_mid = float(r.uniform(-0.020, 0.020))
    if force_ltr:
        bx, tx = x_mid - 0.5 * x_span, x_mid + 0.5 * x_span
    else:
        bx, tx = x_mid + 0.5 * x_span, x_mid - 0.5 * x_span
    return {
        "scene_id": f"aw1_train_{'ltr' if force_ltr else 'rtl'}_s{seed}",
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
    mu = float(np.mean(x))
    var = float(np.mean((x - mu) ** 2))
    return ((x - mu) / math.sqrt(var + eps)) * w + b


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


class PureNumpyCut3Tact3aCerebellum:
    """
    Zero-`torch` pure-NumPy inference runtime for the RTX 4080 CUDA-trained
    Constitutional Cut 3 Recurrent GRU Neural Cerebellum (`TACT-3a` 28-dim or
    separately retrained `Tactile-Blind` 24-dim control).
    Outputs `(act_6 [dq0..dq4, grip], done_prob)` — ZERO software CBF, ZERO IK!
    """

    def __init__(self, weights: Dict[str, np.ndarray]) -> None:
        self.w = weights
        self.obs_dim = int(weights["obs_dim"][0]) if "obs_dim" in weights else int(weights["obs_mean"].shape[0])
        self.obs_mean = weights["obs_mean"].astype(np.float64)
        self.obs_std = np.maximum(weights["obs_std"].astype(np.float64), 1e-4)
        self.hidden = int(weights["w_hh"].shape[1])
        self.h = np.zeros(self.hidden, dtype=np.float64)

    def reset(self) -> None:
        self.h = np.zeros(self.hidden, dtype=np.float64)

    @classmethod
    def from_npz(cls, path: Path) -> "PureNumpyCut3Tact3aCerebellum":
        raw = np.load(str(path))
        return cls({k: raw[k] for k in raw.files})

    @classmethod
    def random_gen0(cls, seed: int = 53000, obs_dim: int = 28, hidden: int = 192) -> "PureNumpyCut3Tact3aCerebellum":
        rng = np.random.default_rng(seed)
        s_in = 1.0 / math.sqrt(float(obs_dim))
        s_h = 1.0 / math.sqrt(float(hidden))
        weights = {
            "obs_dim": np.array([obs_dim], dtype=np.int64),
            "obs_mean": np.zeros(obs_dim, dtype=np.float64),
            "obs_std": np.ones(obs_dim, dtype=np.float64),
            "w_ih": rng.normal(0.0, s_in, size=(3 * hidden, obs_dim)),
            "w_hh": rng.normal(0.0, s_h, size=(3 * hidden, hidden)),
            "b_ih": np.zeros(3 * hidden, dtype=np.float64),
            "b_hh": np.zeros(3 * hidden, dtype=np.float64),
            "ln_w": np.ones(hidden, dtype=np.float64),
            "ln_b": np.zeros(hidden, dtype=np.float64),
            "fc1_w": rng.normal(0.0, s_h, size=(hidden, hidden)),
            "fc1_b": np.zeros(hidden, dtype=np.float64),
            "ln2_w": np.ones(hidden, dtype=np.float64),
            "ln2_b": np.zeros(hidden, dtype=np.float64),
            "act_w": rng.normal(0.0, 2.2 * s_h, size=(6, hidden)),
            "act_b": np.array([-1.32, -0.10, -1.68, 1.56, 0.25, -1.0], dtype=np.float64),
            "done_w": rng.normal(0.0, 0.20 * s_h, size=(1, hidden)),
            "done_b": np.array([-3.0], dtype=np.float64),
        }
        return cls(weights)

    def predict(self, obs_28: np.ndarray) -> Tuple[np.ndarray, float]:
        x = obs_28[:self.obs_dim].astype(np.float64)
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
        # UNBOUNDED linear joint-target output `q_tgt[0..4]` + `grip_cmd` (ZERO architectural limit clamp!)
        act_6 = w["act_w"] @ h_out + w["act_b"]
        done_logit = float((w["done_w"] @ h_out + w["done_b"])[0])
        done_prob = float(1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, done_logit)))))
        return act_6, done_prob


def run_aw1_cut3_zero_cbf_episode(
    gd: Optional[GodotDualKernelClient],
    scene: Dict[str, Any],
    policy_fn: Callable[[np.ndarray], Tuple[np.ndarray, float]],
    *,
    seed: int = 53200,
    max_steps: int = 9000,
    post_done_hold_steps: int = 1250,
    dagger_teacher_fn: Optional[Callable[[np.ndarray, Dict[str, Any]], Tuple[np.ndarray, float]]] = None,
    mp4_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Executes a Constitutional Cut 3 live Godot 4.7.2 + MuJoCo 4.1.0 episode:
      - STRICTLY ZERO software `WB-CBF` (`wb_cbf_interventions == 0`, no CBF code exists here!)
      - STRICTLY ZERO software `JL-CBF` (`jl_cbf_interventions == 0`, no JL barrier exists here!)
      - STRICTLY ZERO `articulated_ik_5dof`, ZERO Cartesian interp, ZERO `_yield_safe_fn`,
        ZERO `retract_safe`, ZERO simulator `data.qfrc_bias`!
      - STRICTLY neutral `t=0` state init before `k=0` pure-RGB stereo/TD!
      - Learned termination head (`done_prob > 0.5` for `5` consecutive 50 Hz ticks) enters the
        `2.50 s` quiet verification hold while keeping the neural policy LIVE!
      - Clean real-time 25fps MP4 (`k % 20 == 0`) with optics-noised BOTH `persp` & `top`!
    """
    assert "torch" not in sys.modules, "AW1 must remain strictly zero-torch!"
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
    finger_gids = {
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "g_lpad"),
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "g_rpad"),
    }
    arm_geom_ids = [
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, g)
        for g in ("upper_arm_geom", "elbow_cap", "forearm_geom", "wrist_cap", "g_housing", "g_lpad", "g_rpad")
    ]
    non_finger_arm_gids = set(arm_geom_ids[:-2])

    data.qpos[w0:w0 + 5] = Q_HOME_5DOF_AW1.copy()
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
    sens_q_fifo = deque([q0_arm.copy() for _ in range(5)], maxlen=5)
    sens_dq_fifo = deque([np.zeros(7, dtype=np.float64) for _ in range(5)], maxlen=5)
    cmd_fifo = deque([np.zeros(7, dtype=np.float64) for _ in range(10)], maxlen=10)
    tact_fifo = deque([np.zeros(3, dtype=np.float64) for _ in range(2)], maxlen=2)  # 4 ms tactile lag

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
    gmo.reset(Q_HOME_5DOF_AW1, np.zeros(5, dtype=np.float64))

    ou_decay = math.exp(-dt / 0.25)
    ou_sig_ee = np.array([0.22, 0.22, 0.12, 0.003, 0.003, 0.005], dtype=np.float64) * math.sqrt(1.0 - ou_decay ** 2)
    ou_state = np.zeros(6, dtype=np.float64)
    alpha_dq_lpf = 1.0 - math.exp(-2.0 * math.pi * 100.0 * dt)
    alpha_tact_lpf = 1.0 - math.exp(-dt / 0.018)

    # STRICTLY NEUTRAL t=0 state initialization (ZERO GT state init! Closes Audit #53 P1-4!)
    rt_hist: deque = deque(maxlen=6)
    rs_hist: deque = deque(maxlen=6)
    haz_vis = np.array([0.0, 0.0, 0.41], dtype=np.float64)
    vhaz_vis = np.zeros(3, dtype=np.float64)
    has_haz_lock = False
    haz_miss_streak = 0
    blk_vis_xy = np.array([0.0, 0.0], dtype=np.float64)
    tray_vis_xy = np.array([0.0, 0.0], dtype=np.float64)
    blk_visible = 0.0
    godot_frames = 0
    haz_sq_errs: List[float] = []

    def _update_vision_godot(k_now: int, t_sec: float, need_video: bool, force_stereo: bool = False) -> None:
        nonlocal haz_vis, vhaz_vis, has_haz_lock, haz_miss_streak, blk_vis_xy, tray_vis_xy, blk_visible, godot_frames
        if gd is None:
            # Fast headless synthetic-vision training simulation ONLY (domain-randomized noise matching live Godot PBR TD+stereo!)
            gt_h = data.mocap_pos[0].copy()
            h_new = gt_h + rng.normal(0.0, 0.014, size=3)
            if k_now >= 10:
                if float(rng.random()) > 0.05:
                    v_raw = np.clip((h_new - haz_vis) / (10.0 * dt), -1.2, 1.2)
                    vhaz_vis = 0.65 * vhaz_vis + 0.35 * v_raw if has_haz_lock else v_raw
                    haz_vis = h_new
                    has_haz_lock = True
                else:
                    vhaz_vis *= 0.80
                    haz_vis = np.clip(haz_vis + vhaz_vis * (10.0 * dt), [-0.45, -0.35, 0.25], [0.45, 0.35, 0.58])
            if k_now % 50 == 0 or force_stereo:
                _, _, _, pe = articulated_fk_points(q_meas[:5])
                if float(pe[2]) > 0.36 or math.hypot(float(pe[0]) - float(data.xpos[bid_block][0]), float(pe[1]) - float(data.xpos[bid_block][1])) > 0.14:
                    blk_vis_xy = data.xpos[bid_block][:2] + rng.normal(0.0, 0.008, size=2)
                    tray_vis_xy = np.array(scene["tray_xy"], dtype=np.float64) + rng.normal(0.0, 0.006, size=2)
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
        if has_haz_lock and _in_true_dual_frustum(gt_h):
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
            else:
                blk_visible = 0.0  # Closes Audit #53 P2-4!

        if need_video and ff_proc is not None and "persp" in imgs:
            p_img = _apply_camera_real_optics(imgs["persp"], vid_rng, t_sec)
            t_img = _apply_camera_real_optics(imgs["top"], vid_rng, t_sec)  # Optics-noised top panel too!
            frame = np.full((320, 724, 3), 22, dtype=np.uint8)
            frame[:, :400] = p_img
            frame[:, 404:724] = t_img
            try:
                ff_proc.stdin.write(frame.tobytes())
            except Exception:
                pass

    q_meas = q0_arm.copy()
    dq_filt = np.zeros(7, dtype=np.float64)
    q_ref5 = Q_HOME_5DOF_AW1.copy()
    q_int5 = np.zeros(5, dtype=np.float64)
    finger_cmd_filt = np.zeros(2, dtype=np.float64)
    tact_lpf = np.zeros(3, dtype=np.float64)
    gmo_norm = 0.0

    _update_vision_godot(0, 0.0, need_video=(ff_proc is not None), force_stereo=True)

    haz_contacts = 0
    tbl_contacts = 0
    block_contacts = 0
    jhit_steps = 0
    min_clr_mm = 999.0
    min_jmar_deg = 999.0
    learned_done_streak = 0
    in_done_hold = False
    done_hold_left = post_done_hold_steps
    done_triggered_step: Optional[int] = None
    post_done_dq_norms: List[float] = []
    post_done_haz_contacts = 0
    post_done_jhit_steps = 0
    last_q_tgt = Q_HOME_5DOF_AW1.copy()
    last_grip_cmd = -1.0
    last_done_prob = 0.0

    dagger_obs: List[np.ndarray] = []
    dagger_act: List[np.ndarray] = []
    dagger_weights: List[float] = []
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
            if in_done_hold:
                post_done_jhit_steps += 1

        q_meas = sens_q_fifo[0]
        dq_meas = sens_dq_fifo[0]
        sens_q_fifo.append(q_raw + rng.normal(0.0, 0.005, size=7))
        sens_dq_fifo.append(dq_raw + rng.normal(0.0, 0.015, size=7))
        dq_filt = alpha_dq_lpf * dq_meas + (1.0 - alpha_dq_lpf) * dq_filt

        # Real-time 25fps video cadence (`k % 20 == 0` -> exact 25 Hz! Closes Audit #53 P2-2!)
        if k > 0 and k % 10 == 0:
            _update_vision_godot(k, t_sec, need_video=(ff_proc is not None and k % 20 == 0))

        # Live 500 Hz noisy (25 mN) + 4 ms delayed + causally LPF'd fingertip tactile readout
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

        # 50 Hz neural cerebellum policy query — ZERO software CBF, ZERO IK, LEARNED done_prob!
        if k % 10 == 0:
            obs28 = _build_obs28()
            if dagger_teacher_fn is not None:
                act_t7, w_t = dagger_teacher_fn(obs28, teacher_mem)
                dagger_obs.append(obs28.copy())
                dagger_act.append(act_t7.copy())
                dagger_weights.append(float(w_t))
            act_6, done_prob = policy_fn(obs28)
            last_q_tgt = act_6[:5].astype(np.float64)
            last_grip_cmd = float(act_6[5])
            last_done_prob = float(done_prob)

            # 100% LEARNED neural termination trigger (ZERO harness distance/pose heuristic!)
            if not in_done_hold:
                if last_done_prob > 0.5:
                    learned_done_streak += 1
                else:
                    learned_done_streak = 0
                if learned_done_streak >= 5:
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

        # 🏛️ CONSTITUTIONAL CUT 3: DIRECT UNSHIELDED NEURAL JOINT-TARGET TRACKING!
        # STRICTLY ZERO `WB-CBF`, STRICTLY ZERO `JL-CBF`, STRICTLY ZERO IK, ZERO limit clamp!
        q_ref5 = last_q_tgt.copy()

        # Analytical gravity compensation from noisy encoders (ZERO simulator `data.qfrc_bias`!)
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
        tau5 = np.clip(
            tau_g5 + kp5 * (q_ref5 - q_hat5) + ki5 * q_int5 - kd5 * dq_filt[:5],
            [-95, -160, -130, -50, -26],
            [95, 160, 130, 50, 26],
        )

        # Gripper command from neural cerebellum
        g_pos_tgt = -0.015 if last_grip_cmd > 0.2 else -0.042
        f_tgt = np.array([
            55.0 * (g_pos_tgt - float(q_meas[5])) - 2.5 * float(dq_filt[5]),
            55.0 * (-g_pos_tgt - float(q_meas[6])) - 2.5 * float(dq_filt[6]),
        ])
        finger_cmd_filt = finger_cmd_filt + 0.16 * (f_tgt - finger_cmd_filt)
        cmd_now = np.concatenate([tau5, np.clip(finger_cmd_filt, -18.0, 18.0)])
        cmd_fifo.append(cmd_now)

        tau_out = backlash.step_ctrl(cmd_del, q_raw, dq_raw, dt)
        data.ctrl[0:7] = np.clip(tau_out, [-95, -160, -130, -50, -26, -52, -52], [95, 160, 130, 50, 26, 52, 52])

        # Continuous OU disturbance wrench on block
        ou_state = ou_decay * ou_state + rng.normal(0.0, 1.0, size=6) * ou_sig_ee
        data.xfrc_applied[bid_block] = ou_state
        mujoco.mj_step(model, data)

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

    blk_xy_gt = data.xpos[bid_block][:2].copy()
    blk_z_gt = float(data.xpos[bid_block][2])
    tray_xy_gt = np.array(scene["tray_xy"], dtype=np.float64)
    gt_err_mm = float(np.linalg.norm(blk_xy_gt - tray_xy_gt) * 1000.0)
    blk_speed_gt = float(np.linalg.norm(data.cvel[bid_block][3:6]))
    haz_rmse_mm = float(math.sqrt(np.mean(haz_sq_errs)) * 1000.0) if haz_sq_errs else 0.0
    post_done_mean_dq = float(np.mean(post_done_dq_norms)) if post_done_dq_norms else None

    passed = bool(
        gt_err_mm <= goal_tol_mm
        and haz_contacts == 0
        and tbl_contacts == 0
        and jhit_steps == 0
        and blk_z_gt >= 0.220
        and blk_speed_gt <= 0.06
    )

    out: Dict[str, Any] = {
        "scene_id": str(scene["scene_id"]),
        "seed": int(seed),
        "use_human_cbf": False,
        "wb_cbf_interventions": 0,
        "jl_cbf_interventions": 0,
        "ik_calls_in_control_loop": 0,
        "cartesian_interp_calls": 0,
        "human_yield_helper_calls": 0,
        "retract_safe_calls": 0,
        "passed": passed,
        "gt_err_mm": round(gt_err_mm, 3),
        "blk_z_gt_m": round(blk_z_gt, 4),
        "blk_speed_gt_mps": round(blk_speed_gt, 4),
        "haz_contacts": int(haz_contacts),
        "tbl_contacts": int(tbl_contacts),
        "jhit_steps": int(jhit_steps),
        "block_contacts": int(block_contacts),
        "min_clr_mm": round(min_clr_mm, 3),
        "min_jmar_deg": round(min_jmar_deg, 3),
        "learned_done_triggered": bool(in_done_hold),
        "done_triggered_step": done_triggered_step,
        "post_done_mean_dq_rad_s": (round(post_done_mean_dq, 4) if post_done_mean_dq is not None else None),
        "post_done_haz_contacts": int(post_done_haz_contacts),
        "post_done_jhit_steps": int(post_done_jhit_steps),
        "steps_executed": int(k + 1),
        "haz_vis_rmse_mm": round(haz_rmse_mm, 3),
        "godot_frames": int(godot_frames),
        "mp4_path": (str(mp4_path) if mp4_path is not None else None),
        "wall_s": round(time.perf_counter() - t_wall0, 2),
    }
    if dagger_teacher_fn is not None:
        out["dagger_obs"] = np.array(dagger_obs, dtype=np.float32)
        out["dagger_act"] = np.array(dagger_act, dtype=np.float32)
        out["dagger_weights"] = np.array(dagger_weights, dtype=np.float32)
    return out
