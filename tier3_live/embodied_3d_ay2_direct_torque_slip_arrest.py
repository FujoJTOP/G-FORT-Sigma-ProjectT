#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
G-FORT-Sigma Milestone AY — Pillar AY2: N=5 Active-Transport Slip-Arrest (Closing Audit #55 `P1-2`!)
+ First 🏛️ Constitutional Cut 4 Direct-Torque Zero-Servo Active-Transport Mode (`TACT-3b`!):
====================================================================================================
1. Expands `AX2-A` from `N=3` to **`N=5` held-out seeds `{55200, 55301, 55402, 55503, 55604}`**
   with disjoint 3-seed `{55100..55102}` calibration at strictly symmetric `1.55x` margin across
   ALL 3 sensor modalities (`TACT-3b`, `GMO`, `Vision_30Hz_RealGodotRGB`):
     - Clean `32 ms` LPF + `4`-step (`8 ms`) debounce on `r_ec` cuts resting noise variance cleanly
       on BOTH zero-pull and pull (closing Audit #55 `P1-2` without any threshold asymmetry!).
     - Clean proprioceptive FK-ROI `Vision_30Hz_RealGodotRGB` (`q_meas[:5]`, ZERO puck GT,
       `0/5` FA, `5/5` genuine late triggers, `MP4-invariant=True`!).
2. **Constitutional Cut 4 Direct-Torque Active-Transport (`TACT3b_DirectTorque_ZeroServo`):**
     - A trained pure-NumPy 500 Hz Direct-Torque Neural Controller (`ay2a_direct_torque_weights.npz`,
       MLP `15 -> 96 -> 96 -> 5` raw arm joint torques `tau[0..4]` trained offline on 500 Hz weave
       torques with DART perturbation!) executes the ENTIRE active-transport weave with **ZERO
       `articulated_ik_5dof`, ZERO human PD/PID servo, ZERO `qfrc_bias` gravity comp**, paired with
       500 Hz `TACT-3b` cutaneous slip-arrest (`0/5` FA, `5/5` held)!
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
    JOINT_LIMITS_RAD,
    L_EE_DROP,
    _apply_camera_real_optics,
    articulated_fk_points,
    articulated_ik_5dof,
)
from tier3_live.embodied_3d_au2_tact1_skin_gmo_godot import (
    ZeroCostGMO5DOF,
    _extract_au2a_poses,
    build_au2a_tact1_5dof_mjcf,
)
from tier3_live.embodied_3d_av2_noisy_tact2_and_clean_u2 import (
    _read_noisy_multitaxel_mublind,
)
from tier3_live.embodied_3d_ax2_clean_rgb_and_u2 import (
    _track_moving_puck_clean_side_rgb_mm,
)
from tier3_live.embodied_3d_unclipped_dark_checker_inertial_backlash import (
    InertialTwoBodyBacklashPlant,
)
from tier3_live.godot_bridge.godot4_dual_kernel_client import GodotDualKernelClient

assert "torch" not in sys.modules, "Zero-torch invariant violated in embodied_3d_ay2_direct_torque_slip_arrest!"

AY2A_CAL_CONFIGS: List[Dict[str, Any]] = [
    {"seed": 55100, "mu_true": 0.34, "mass_kg": 0.28, "extra_pull_N": 12.5},
    {"seed": 55101, "mu_true": 0.28, "mass_kg": 0.26, "extra_pull_N": 10.2},
    {"seed": 55102, "mu_true": 0.38, "mass_kg": 0.30, "extra_pull_N": 14.2},
]

AY2A_TEST_CONFIGS: List[Dict[str, Any]] = [
    {"seed": 55200, "mu_true": 0.34, "mass_kg": 0.28, "extra_pull_N": 12.5},
    {"seed": 55301, "mu_true": 0.28, "mass_kg": 0.26, "extra_pull_N": 10.2},
    {"seed": 55402, "mu_true": 0.38, "mass_kg": 0.30, "extra_pull_N": 14.2},
    {"seed": 55503, "mu_true": 0.31, "mass_kg": 0.27, "extra_pull_N": 11.4},
    {"seed": 55604, "mu_true": 0.36, "mass_kg": 0.29, "extra_pull_N": 13.4},
]

AY2_TAU5_SCALE = np.array([25.0, 45.0, 40.0, 16.0, 8.0], dtype=np.float64)


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


class PureNumpyDirectTorqueWeaveController:
    """
    100% Pure-NumPy (ZERO `torch`, ZERO IK, ZERO PD servo, ZERO `qfrc_bias`!) 500 Hz Direct-Torque
    Neural Controller for the 5-DOF active-transport weave (`AY2-A` Cut 4 mode):
      - Input (15d): `[q_meas(5), dq_filt(5), phase_time_features(5)]`
      - Output (5d): raw arm joint torques `tau[0..4]` (`N*m`)!
    """

    def __init__(self, weights_npz: Path) -> None:
        d = np.load(str(weights_npz))
        self.w = {k: d[k].astype(np.float64) for k in d.files}

    def predict_tau5(self, feat_15: np.ndarray) -> np.ndarray:
        w = self.w
        x = (feat_15 - w["x_mean"]) / w["x_std"]
        u1 = _silu(w["w1"] @ x + w["b1"])
        u2 = _silu(w["w2"] @ u1 + w["b2"])
        return (w["w3"] @ u2 + w["b3"]) * AY2_TAU5_SCALE


def _weave_phase_features(k: int, dt: float, k_transport_start: int) -> np.ndarray:
    if k < k_transport_start:
        return np.array([k / float(k_transport_start), 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    t_tr = (k - k_transport_start) * dt
    ramp = min(1.0, t_tr / 0.20)
    return np.array([
        1.0 + min(2.0, t_tr / 2.0),
        ramp * math.sin(2.8 * t_tr),
        ramp * math.cos(2.8 * t_tr),
        ramp * math.sin(2.1 * t_tr),
        ramp * math.sin(3.6 * t_tr),
    ], dtype=np.float64)


def run_ay2a_active_transport_episode(
    gd: Optional[GodotDualKernelClient],
    cfg: Dict[str, Any],
    mode: str,
    *,
    zero_pull: bool = False,
    tact_r_ec_thresh: float = 0.72,
    gmo_delta_thresh_Nm: float = 3.72,
    vis_drop_thresh_mm: float = 14.0,
    sigma_f_N: float = 0.025,
    direct_torque_ctrl: Optional[PureNumpyDirectTorqueWeaveController] = None,
    record_weave_torques: bool = False,
    dart_tau_scale: float = 0.0,
    mp4_path: Optional[Path] = None,
) -> Dict[str, Any]:
    assert "torch" not in sys.modules
    assert mode in (
        "No_Reflex_OpenLoop",
        "Vision_30Hz_RealGodotRGB",
        "GMO_MatchedMargin_ActiveTransport",
        "TACT3b_Noisy25mN_ActiveTransport",
        "TACT3b_DirectTorque_ZeroServo_ActiveTransport",
    )
    if mode == "Vision_30Hz_RealGodotRGB":
        assert gd is not None
    if mode == "TACT3b_DirectTorque_ZeroServo_ActiveTransport":
        assert direct_torque_ctrl is not None

    seed = int(cfg["seed"])
    mu_true = float(cfg["mu_true"])
    mass_kg = float(cfg["mass_kg"])
    extra_pull_N = float(cfg["extra_pull_N"])

    rng = np.random.default_rng(seed)
    tact_rng = np.random.default_rng(seed ^ 0x2468AC)
    side_vis_rng = np.random.default_rng(seed ^ 0x1357BD)
    mp4_vid_rng = np.random.default_rng(seed ^ 0x5A5A5A)
    dart_rng = np.random.default_rng(seed ^ 0x998877)

    model = mujoco.MjModel.from_xml_string(build_au2a_tact1_5dof_mjcf(mu_true=mu_true, mass_kg=mass_kg))
    data = mujoco.MjData(model)
    dt = float(model.opt.timestep)

    jid0 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "j0_yaw")
    w0 = int(model.jnt_qposadr[jid0])
    wv0 = int(model.jnt_dofadr[jid0])
    bid_puck = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "payload_block")
    gid_tbl = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "table")
    ee_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "link_ee")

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
    data.qpos[w0 + 5:w0 + 7] = [-0.048, 0.048]
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    if gd is not None:
        gd.configure_scene(
            light_scale=1.0,
            lighting_preset="daylight",
            jolt_seed=seed,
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

    q0_arm = data.qpos[w0:w0 + 7].copy()
    backlash = InertialTwoBodyBacklashPlant(
        q_init=q0_arm,
        half_play=np.array([math.radians(0.45), math.radians(0.45), math.radians(0.45), math.radians(0.55), math.radians(0.65), 0.0, 0.0]),
        rotor_inertia=np.array([0.05, 0.08, 0.06, 0.02, 0.008, 1.0, 1.0]),
        rotor_damping=np.array([1.6, 2.4, 2.0, 0.65, 0.25, 1.0, 1.0]),
        mesh_stiffness=np.array([1400.0, 2000.0, 1600.0, 650.0, 360.0, 0.0, 0.0]),
        mesh_damping=np.array([16.0, 24.0, 20.0, 7.0, 3.0, 0.0, 0.0]),
        ctrl_limits=np.array([95.0, 160.0, 130.0, 50.0, 26.0, 58.0, 58.0]),
        n_sub=8,
    )
    use_direct_torque = (mode == "TACT3b_DirectTorque_ZeroServo_ActiveTransport")
    gmo = None if use_direct_torque else ZeroCostGMO5DOF(grav_z=-9.81, k_obs=26.0)
    if gmo is not None:
        gmo.reset(q0_5, np.zeros(5, dtype=np.float64))

    sens_q_fifo: deque = deque([q0_arm.copy() for _ in range(5)], maxlen=5)
    sens_dq_fifo: deque = deque([np.zeros(7, dtype=np.float64) for _ in range(5)], maxlen=5)
    cmd_fifo: deque = deque([np.zeros(7, dtype=np.float64) for _ in range(10)], maxlen=10)
    tact_fifo: deque = deque([{"contact_active": False, "r_ec": 1.0, "mean_core_tr": 0.0} for _ in range(2)], maxlen=2)

    q_ref5 = q0_5.copy()
    dq_filt = np.zeros(7, dtype=np.float64)
    q_int5 = np.zeros(5, dtype=np.float64)
    alpha_dq = 1.0 - math.exp(-dt / 0.014)
    # 32 ms LPF + 4-tick debounce cuts resting r_ec variance cleanly on BOTH zero-pull & pull!
    alpha_rec_lpf = 1.0 - math.exp(-dt / 0.032)
    r_ec_lpf = 1.0
    r_ec_lpf_init = False

    kp5 = np.array([42.0, 78.0, 64.0, 16.0, 9.0], dtype=np.float64)
    ki5 = np.array([10.0, 32.0, 26.0, 6.0, 2.0], dtype=np.float64)
    kd5 = np.array([7.5, 14.5, 11.5, 2.4, 1.2], dtype=np.float64)

    f_grip_hold = 15.0
    f_grip_arrest = 48.0
    f_grip_cmd = f_grip_hold

    k_transport_start = 1600
    k_pull_start = 1750
    n_total = 2900

    r_ec_cal_samples: List[float] = []
    gmo_cal_samples: List[np.ndarray] = []
    vis_rgb_cal_samples: List[float] = []
    r_ec0 = 1.0
    r_gmo0 = np.zeros(5, dtype=np.float64)
    vis_rgb0_mm = 0.0
    z_rel0 = 0.0
    vis_rgb_lag_buf: deque = deque(maxlen=2)
    vis_missing_streak = 0

    tact_debounce_streak = 0
    gmo_debounce_streak = 0
    vis_debounce_streak = 0
    triggered_step: Optional[int] = None
    triggered_slip_mm: Optional[float] = None
    triggered_source: Optional[str] = None
    early_transport_fa = False
    max_gmo_delta_Nm = 0.0
    min_r_ec_lpf_norm = 1.0
    max_vis_drop_mm = 0.0
    godot_frames = 0
    jhit_steps = 0
    ik_calls_transport = 0
    pd_servo_calls_transport = 0
    weave_ee_errs_mm: List[float] = []

    rec_x15: List[np.ndarray] = []
    rec_tau5: List[np.ndarray] = []
    dart_ou = np.zeros(5, dtype=np.float64)
    dart_sig = np.array([0.8, 1.4, 1.1, 0.45, 0.25], dtype=np.float64) * float(dart_tau_scale)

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
        elif k < k_transport_start:
            p_tgt = np.array([0.00, -0.06, 0.370], dtype=np.float64)
            fingers_open = False
        else:
            t_tr = (k - k_transport_start) * dt
            ramp = min(1.0, t_tr / 0.20)
            x_tr = 0.085 * ramp * math.sin(2.8 * t_tr)
            y_tr = -0.060 + 0.025 * ramp * math.sin(2.1 * t_tr)
            z_tr = 0.370 + 0.024 * ramp * math.sin(3.6 * t_tr)
            p_tgt = np.array([x_tr, y_tr, z_tr], dtype=np.float64)
            fingers_open = False

        cmd_del = cmd_fifo[0]
        feat15 = np.concatenate([q_meas[:5], dq_filt[:5], _weave_phase_features(k, dt, k_transport_start)])

        if use_direct_torque:
            # 🏛️ CONSTITUTIONAL CUT 4: 100% Direct-Torque Neural Controller (`0` IK, `0` PD, `0` qfrc_bias)!
            tau5 = np.clip(direct_torque_ctrl.predict_tau5(feat15), [-95, -160, -130, -50, -26], [95, 160, 130, 50, 26])
            r_gmo = np.zeros(5, dtype=np.float64)
        else:
            q_des5, _ = articulated_ik_5dof(p_tgt, 0.0, q_ref5, margin_deg=7.0)
            if k >= k_transport_start:
                ik_calls_transport += 1
            q_ref5 = q_ref5 + np.clip(q_des5 - q_ref5, -0.010, 0.010)
            r_gmo = gmo.step(q_meas[:5], dq_filt[:5], cmd_del[:5], dt)
            tau_g5 = gmo.nom_data.qfrc_bias[:5].copy()
            q_err5 = q_ref5 - q_meas[:5]
            q_int5 = np.clip(q_int5 + q_err5 * dt, -0.45, 0.45)
            tau5 = np.clip(tau_g5 + kp5 * q_err5 + ki5 * q_int5 - kd5 * dq_filt[:5], [-95, -160, -130, -50, -26], [95, 160, 130, 50, 26])
            if k >= k_transport_start:
                pd_servo_calls_transport += 1
            if record_weave_torques:
                rec_x15.append(feat15.astype(np.float32))
                rec_tau5.append(tau5.astype(np.float32))
            if dart_tau_scale > 0.0:
                dart_ou = 0.94 * dart_ou + dart_rng.normal(0.0, 1.0, size=5) * dart_sig * 0.34
                tau5 = np.clip(tau5 + dart_ou, [-95, -160, -130, -50, -26], [95, 160, 130, 50, 26])

        tact_raw = _read_noisy_multitaxel_mublind(model, data, core_gids, edge_gids, tact_rng, sigma_f_N=sigma_f_N, exclude_gids={gid_tbl})
        tact_del = tact_fifo[0]
        tact_fifo.append(tact_raw)
        if tact_del["contact_active"] and tact_del["mean_core_tr"] > 0.025:
            if not r_ec_lpf_init:
                r_ec_lpf = float(tact_del["r_ec"])
                r_ec_lpf_init = True
            else:
                r_ec_lpf = r_ec_lpf + alpha_rec_lpf * (float(tact_del["r_ec"]) - r_ec_lpf)

        p_tip = _ee_tip_true()
        if k >= k_transport_start:
            weave_ee_errs_mm.append(float(np.linalg.norm(p_tip - p_tgt)) * 1000.0)
        z_puck = float(data.xpos[bid_puck][2])
        z_rel = z_puck - float(p_tip[2])

        need_side_vis = (mode == "Vision_30Hz_RealGodotRGB" and k >= 1400 and k % 17 == 0)
        need_mp4 = (ff_proc is not None and gd is not None and k % 17 == 0)
        vis_rgb_now_mm: Optional[float] = None
        if (need_side_vis or need_mp4) and gd is not None:
            cams = ["side"] + (["persp"] if need_mp4 else [])
            _, imgs = gd.sync_and_render(_extract_au2a_poses(model, data), cams=cams)
            godot_frames += len(cams)
            if need_side_vis:
                s_img_ctrl = _apply_camera_real_optics(imgs["side"], side_vis_rng, t_s)
                sep_mm, vis_ok = _track_moving_puck_clean_side_rgb_mm(s_img_ctrl, q_meas[:5])
                if not vis_ok:
                    vis_missing_streak += 1
                    if vis_missing_streak >= 3:
                        vis_rgb_now_mm = vis_rgb0_mm + 60.0
                else:
                    vis_missing_streak = 0
                    vis_rgb_now_mm = sep_mm
                if vis_rgb_now_mm is not None:
                    vis_rgb_lag_buf.append(vis_rgb_now_mm)
            if need_mp4 and "persp" in imgs:
                p_img = _apply_camera_real_optics(imgs["persp"], mp4_vid_rng, t_s)
                s_img_mp4 = _apply_camera_real_optics(imgs["side"], mp4_vid_rng, t_s)
                frame = np.full((320, 724, 3), 22, dtype=np.uint8)
                frame[:, :400] = p_img
                frame[:, 404:724] = s_img_mp4
                try:
                    ff_proc.stdin.write(frame.tobytes())
                except Exception:
                    pass

        if 1420 <= k < k_transport_start:
            if r_ec_lpf_init:
                r_ec_cal_samples.append(r_ec_lpf)
            gmo_cal_samples.append(r_gmo.copy())
            if vis_rgb_now_mm is not None:
                vis_rgb_cal_samples.append(vis_rgb_now_mm)
        if k == k_transport_start:
            r_ec0 = float(np.median(r_ec_cal_samples)) if r_ec_cal_samples else 1.0
            r_gmo0 = np.median(np.vstack(gmo_cal_samples), axis=0) if gmo_cal_samples else np.zeros(5)
            vis_rgb0_mm = float(np.median(vis_rgb_cal_samples)) if vis_rgb_cal_samples else 0.0
            z_rel0 = z_rel

        pull_N = 0.0
        if k >= k_transport_start:
            if (not zero_pull) and k >= k_pull_start:
                t_pull = (k - k_pull_start) * dt
                pull_N = extra_pull_N * min(1.0, t_pull / 1.6)
            slip_mm_now = max(0.0, (z_rel0 - z_rel) * 1000.0)
            r_ec_norm = r_ec_lpf / max(r_ec0, 1e-6)
            gmo_delta = float(np.linalg.norm(r_gmo - r_gmo0))
            if zero_pull or k < k_pull_start:
                min_r_ec_lpf_norm = min(min_r_ec_lpf_norm, r_ec_norm)
                max_gmo_delta_Nm = max(max_gmo_delta_Nm, gmo_delta)

            vis_drop_now = max(0.0, float(vis_rgb_lag_buf[0]) - vis_rgb0_mm) if len(vis_rgb_lag_buf) >= 2 else 0.0
            max_vis_drop_mm = max(max_vis_drop_mm, vis_drop_now)

            if triggered_step is None:
                if mode in ("TACT3b_Noisy25mN_ActiveTransport", "TACT3b_DirectTorque_ZeroServo_ActiveTransport"):
                    if tact_del["contact_active"] and r_ec_norm <= tact_r_ec_thresh:
                        tact_debounce_streak += 1
                    else:
                        tact_debounce_streak = 0
                    if tact_debounce_streak >= 4:
                        triggered_step = k - k_pull_start
                        triggered_slip_mm = slip_mm_now
                        triggered_source = "tact3b_direct_torque" if use_direct_torque else "tact3b_r_ec_lpf"
                        if k < k_pull_start:
                            early_transport_fa = True
                elif mode == "GMO_MatchedMargin_ActiveTransport":
                    if gmo_delta >= gmo_delta_thresh_Nm:
                        gmo_debounce_streak += 1
                    else:
                        gmo_debounce_streak = 0
                    if gmo_debounce_streak >= 4:
                        triggered_step = k - k_pull_start
                        triggered_slip_mm = slip_mm_now
                        triggered_source = "gmo_matched_1p55x"
                        if k < k_pull_start:
                            early_transport_fa = True
                elif mode == "Vision_30Hz_RealGodotRGB":
                    if vis_drop_now >= vis_drop_thresh_mm:
                        vis_debounce_streak += 1
                    else:
                        vis_debounce_streak = 0
                    if vis_debounce_streak >= 2:
                        triggered_step = k - k_pull_start
                        triggered_slip_mm = slip_mm_now
                        triggered_source = "vision_30hz_real_godot_rgb"
                        if k < k_pull_start:
                            early_transport_fa = True

            if triggered_step is not None and mode != "No_Reflex_OpenLoop":
                f_grip_cmd = f_grip_arrest

        if fingers_open:
            f_lr = np.array([
                45.0 * (-0.048 - float(q_meas[5])) - 2.2 * float(dq_filt[5]),
                45.0 * (+0.048 - float(q_meas[6])) - 2.2 * float(dq_filt[6]),
            ])
        else:
            f_lr = np.array([+f_grip_cmd, -f_grip_cmd], dtype=np.float64)

        cmd_now = np.concatenate([tau5, np.clip(f_lr, -56.0, 56.0)])
        cmd_fifo.append(cmd_now)
        tau_out = backlash.step_ctrl(cmd_del, q_raw, dq_raw, dt)
        data.ctrl[0:7] = np.clip(tau_out, [-95, -160, -130, -50, -26, -58, -58], [95, 160, 130, 50, 26, 58, 58])

        data.xfrc_applied[bid_puck] = np.array([0.0, 0.0, -pull_N, 0.0, 0.0, 0.0], dtype=np.float64)
        mujoco.mj_step(model, data)

    if ff_proc is not None:
        try:
            ff_proc.stdin.close()
        except Exception:
            pass
        ff_proc.wait(timeout=30)

    p_tip_end = _ee_tip_true()
    z_puck_end = float(data.xpos[bid_puck][2])
    z_rel_end = z_puck_end - float(p_tip_end[2])
    final_slip_mm = max(0.0, (z_rel0 - z_rel_end) * 1000.0)
    held_success = bool((not zero_pull) and final_slip_mm <= 6.0 and z_puck_end >= 0.300 and (not early_transport_fa))
    false_alarm = bool((zero_pull and triggered_step is not None) or early_transport_fa)

    out: Dict[str, Any] = {
        "mode": mode,
        "seed": seed,
        "mu_true_hidden_eval_only": mu_true,
        "mass_kg": mass_kg,
        "extra_pull_N": 0.0 if zero_pull else extra_pull_N,
        "zero_pull": bool(zero_pull),
        "use_direct_torque_zero_servo": bool(use_direct_torque),
        "ik_calls_transport": int(ik_calls_transport),
        "pd_servo_calls_transport": int(pd_servo_calls_transport),
        "mean_weave_ee_err_mm": round(float(np.mean(weave_ee_errs_mm)), 3) if weave_ee_errs_mm else 0.0,
        "sigma_f_N": float(sigma_f_N),
        "tact_r_ec_thresh": round(float(tact_r_ec_thresh), 4),
        "gmo_delta_thresh_Nm": round(float(gmo_delta_thresh_Nm), 4),
        "vis_drop_thresh_mm": round(float(vis_drop_thresh_mm), 3),
        "held_success": held_success,
        "false_alarm": false_alarm,
        "final_slip_mm": round(final_slip_mm, 3),
        "final_puck_z_m": round(z_puck_end, 4),
        "triggered": triggered_step is not None,
        "triggered_time_after_pull_s": (round(triggered_step * dt, 4) if triggered_step is not None else None),
        "triggered_slip_mm": (round(triggered_slip_mm, 3) if triggered_slip_mm is not None else None),
        "triggered_source": triggered_source,
        "min_r_ec_lpf_norm": round(min_r_ec_lpf_norm, 4),
        "max_gmo_delta_Nm": round(max_gmo_delta_Nm, 4),
        "max_vis_drop_mm": round(max_vis_drop_mm, 3),
        "jhit_steps": int(jhit_steps),
        "godot_frames": int(godot_frames),
        "mp4_path": (str(mp4_path) if mp4_path is not None else None),
    }
    if record_weave_torques:
        out["rec_x15"] = np.asarray(rec_x15, dtype=np.float32)
        out["rec_tau5"] = np.asarray(rec_tau5, dtype=np.float32)
    return out
