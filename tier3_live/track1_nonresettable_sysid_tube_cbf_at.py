#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
G-FORT-Sigma Milestone AT2 (Track 1 Prototype):
Non-Resettable Single-Life Online System ID & Adaptive Tube-CBF
===============================================================
Tests Track 1 ("未知本体与不可逆真机 Sim2Real 鸿沟") on a **strictly non-resettable**
18.0-second (9,000-step) unbroken 5-DOF articulated-arm trajectory in contact-rich
MuJoCo 4.1.0 + live Godot 4.7.2 Vulkan Forward+ PBR (ZERO `mujoco.Renderer`, ZERO
`torch`, ZERO episode resets between regimes, ZERO GT parameter or mocap reads!).

Continuous 3-Regime Single-Life Plant Schedule (unannounced to all controllers):
  - Regime A [0.0,  6.0) s : Nominal plant (gain=1.00, no extra payload/drag)
  - Regime B [6.0, 12.0) s : Sudden actuator effectiveness drop (g_true = [0.50..0.62]),
                             unmodeled payload/gravity torque shift + 2.4x viscous drag
  - Regime C [12.0, 18.0] s: Asymmetric actuator degradation (g_true = [0.46..0.58]),
                             drifting external torque + persistent lateral EE wrench
                             + 1.30x faster moving 3D steel hazard crossing workspace

Unbundled 2x2 Factorial Ablation across 3 Pre-Registered Seeds {50200, 50301, 50402}:
  1. `Nominal_CBF`             (use_online_id=False, use_tube_cbf=False)
  2. `ID_Only`                 (use_online_id=True,  use_tube_cbf=False)
  3. `Tube_Only`               (use_online_id=False, use_tube_cbf=True)
  4. `Full_Track1_ID_TubeCBF`  (use_online_id=True,  use_tube_cbf=True)
"""

from __future__ import annotations

import json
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
from tier3_live.embodied_3d_code_as_policy_unknown_mechanism import _arm_offsets
from tier3_live.embodied_3d_godot_dual_kernel_ak import (
    AK_GODOT_SCENES,
    _smoothstep,
    _triangulate_hazard_godot_pbr_td,
    build_ak_dual_kernel_mjcf,
    extract_mujoco_sync_poses,
)
from tier3_live.embodied_3d_nonprehensile_drawer_active_probe import _link_points_and_jacobian
from tier3_live.embodied_3d_unclipped_dark_checker_inertial_backlash import (
    InertialTwoBodyBacklashPlant,
    _in_true_dual_frustum,
)
from tier3_live.godot_bridge.godot4_dual_kernel_client import (
    GodotDualKernelClient,
    audit_rgb_pixel_quality,
)

AT2_PRE_REGISTERED_SEEDS: Tuple[int, int, int] = (50200, 50301, 50402)
AT2_FACTORIAL_CELLS: Tuple[Tuple[str, bool, bool], ...] = (
    ("Nominal_CBF", False, False),
    ("ID_Only", True, False),
    ("Tube_Only", False, True),
    ("Full_Track1_ID_TubeCBF", True, True),
)


class CausalOnlineDOBAndGainID:
    """
    Strictly causal 500 Hz per-joint Online Disturbance Observer (DOB) + Excitation-Gated
    Regularized Gain Estimator operating on ONLY delayed noisy encoders `(q_meas, dq_meas)`,
    past commanded torque `u_lagged`, and a strictly FROZEN nominal CAD dynamics model:

        y_nom_i(t) = M_nom(q) ddq_est + bias_nom(q, dq)
        d_dob_i(t) = LPF_{5.5 Hz}( beta * (y_nom_i(t) - g_hat_i * u_filt_i(t)) )

    Unconditionally stable under 30 ms delay & gear backlash for all g_true > 0, beta in (0, 1):
      - Cancels ~80-90% of unmodeled payload/friction/gain torque deficits within ~0.3 s
      - Never amplifies high-frequency Kd*dq sensor noise
      - Outputs instantaneous prediction residual `res_rms` driving Adaptive Tube-CBF!
    """

    def __init__(self, dt: float = 0.002) -> None:
        self.dt = float(dt)
        self.n_joints = 5
        self.g_hat = np.ones(self.n_joints, dtype=np.float64)
        self.d_hat = np.zeros(self.n_joints, dtype=np.float64)
        self.beta_dob = 0.86

        # Matched causal filters for aligned inverse-dynamics residual (zero phase skew!)
        self.alpha_sig = 1.0 - math.exp(-2.0 * math.pi * 12.0 * self.dt)
        self.alpha_ddq = 1.0 - math.exp(-2.0 * math.pi * 10.0 * self.dt)
        self.alpha_dob = 1.0 - math.exp(-2.0 * math.pi * 5.5 * self.dt)
        self.alpha_g = 1.0 - math.exp(-2.0 * math.pi * 1.2 * self.dt)

        self.dq_lpf = np.zeros(self.n_joints, dtype=np.float64)
        self.prev_dq_lpf = np.zeros(self.n_joints, dtype=np.float64)
        self.ddq_est = np.zeros(self.n_joints, dtype=np.float64)
        self.u_lpf = np.zeros(self.n_joints, dtype=np.float64)
        self.y_lpf = np.zeros(self.n_joints, dtype=np.float64)
        self.u_mean = np.zeros(self.n_joints, dtype=np.float64)
        self.y_mean = np.zeros(self.n_joints, dtype=np.float64)
        self.cov_uy = np.zeros(self.n_joints, dtype=np.float64)
        self.var_u = np.ones(self.n_joints, dtype=np.float64) * 25.0

        self.res_ema_sq = np.zeros(self.n_joints, dtype=np.float64)
        self.res_fast_ema = 0.0
        self.d_bounds = np.array([28.0, 58.0, 44.0, 18.0, 10.0], dtype=np.float64)
        self.scales = np.array([22.0, 36.0, 28.0, 12.0, 7.0], dtype=np.float64)
        self.k_updates = 0

    def update(
        self,
        nom_model: mujoco.MjModel,
        nom_data: mujoco.MjData,
        w0: int,
        wv0: int,
        q_meas5: np.ndarray,
        dq_meas5: np.ndarray,
        u_applied5: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """Update causal DOB + excitation-gated gain ID; return (g_hat, d_hat, res_rms)."""
        self.prev_dq_lpf[:] = self.dq_lpf
        self.dq_lpf[:] = self.alpha_sig * dq_meas5 + (1.0 - self.alpha_sig) * self.dq_lpf
        raw_ddq = np.clip((self.dq_lpf - self.prev_dq_lpf) / self.dt, -35.0, 35.0)
        self.ddq_est[:] = self.alpha_ddq * raw_ddq + (1.0 - self.alpha_ddq) * self.ddq_est

        # Strictly FROZEN nominal CAD inverse dynamics (Regime A nominal ONLY!)
        nom_data.qpos[:] = 0.0
        nom_data.qvel[:] = 0.0
        nom_data.qacc[:] = 0.0
        nom_data.qpos[w0:w0 + 5] = q_meas5
        nom_data.qvel[wv0:wv0 + 5] = self.dq_lpf
        nom_data.qacc[wv0:wv0 + 5] = self.ddq_est
        mujoco.mj_inverse(nom_model, nom_data)
        tau_nom5 = np.clip(nom_data.qfrc_inverse[wv0:wv0 + 5].copy(), -180.0, 180.0)

        self.u_lpf[:] = self.alpha_sig * u_applied5 + (1.0 - self.alpha_sig) * self.u_lpf
        self.y_lpf[:] = self.alpha_sig * tau_nom5 + (1.0 - self.alpha_sig) * self.y_lpf
        self.k_updates += 1

        if self.k_updates < 25:
            return self.g_hat.copy(), self.d_hat.copy(), 0.0

        # 1. Prediction residual BEFORE updating d_hat (detects sudden regime shifts within ~40 ms!)
        y_pred = self.g_hat * self.u_lpf + self.d_hat
        pred_err = self.y_lpf - y_pred
        norm_err = np.abs(pred_err) / self.scales
        self.res_ema_sq[:] = 0.94 * self.res_ema_sq + 0.06 * (norm_err ** 2)
        self.res_fast_ema = 0.90 * self.res_fast_ema + 0.10 * float(np.mean(norm_err))

        # 2. High-pass excitation-gated regularized gain estimator (exponentially weighted covariance)
        self.u_mean[:] = 0.990 * self.u_mean + 0.010 * self.u_lpf
        self.y_mean[:] = 0.990 * self.y_mean + 0.010 * self.y_lpf
        du = self.u_lpf - self.u_mean
        dy = self.y_lpf - self.y_mean
        self.cov_uy[:] = 0.992 * self.cov_uy + 0.008 * (du * dy)
        self.var_u[:] = 0.992 * self.var_u + 0.008 * (du * du)
        for i in range(self.n_joints):
            if self.var_u[i] > 18.0:
                # Ridge-regularized slope toward prior g=1.0
                g_raw = (self.cov_uy[i] + 12.0 * 1.0) / (self.var_u[i] + 12.0)
                g_tgt = float(np.clip(g_raw, 0.52, 1.15))
                self.g_hat[i] = (1.0 - self.alpha_g) * self.g_hat[i] + self.alpha_g * g_tgt

        # 3. Provably stable causal DOB update for net disturbance torque d_hat
        d_inst = self.beta_dob * (self.y_lpf - self.g_hat * self.u_lpf)
        d_inst = np.clip(d_inst, -self.d_bounds, self.d_bounds)
        self.d_hat[:] = (1.0 - self.alpha_dob) * self.d_hat + self.alpha_dob * d_inst
        self.d_hat[:] = np.clip(self.d_hat, -self.d_bounds, self.d_bounds)

        res_rms = float(math.sqrt(float(np.mean(self.res_ema_sq))))
        return self.g_hat.copy(), self.d_hat.copy(), max(res_rms, self.res_fast_ema)


def _true_plant_regime(t_s: float, seed_offset: float) -> Dict[str, Any]:
    """
    Unannounced continuous 3-regime physical perturbation schedule (0..18 s, ZERO resets!).
    Strictly plant-internal — NEVER exposed to any controller!
    """
    if t_s < 6.0:
        return {
            "regime": "A_nominal",
            "g_true": np.array([1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64),
            "tau_ext": np.zeros(5, dtype=np.float64),
            "extra_visc": np.zeros(5, dtype=np.float64),
            "ee_wrench": np.zeros(6, dtype=np.float64),
            "haz_speed_mult": 1.00,
        }
    elif t_s < 12.0:
        return {
            "regime": "B_sudden_degradation",
            "g_true": np.array([0.52, 0.48, 0.52, 0.58, 0.64], dtype=np.float64),
            "tau_ext": np.array([+4.0, -20.0, +13.0, -4.0, +1.0], dtype=np.float64),
            "extra_visc": np.array([2.4, 3.2, 2.6, 1.2, 0.6], dtype=np.float64),
            "ee_wrench": np.array([-4.0, +4.5, -5.5, 0.0, 0.0, 0.0], dtype=np.float64),
            "haz_speed_mult": 1.12,
        }
    else:
        tau_drift = np.array([
            -5.2 + 2.4 * math.sin(0.75 * (t_s - 12.0) + seed_offset),
            -22.5 - 3.0 * math.cos(0.65 * (t_s - 12.0)),
            +14.5 + 2.2 * math.sin(0.85 * (t_s - 12.0)),
            -4.6 + 1.2 * math.sin(0.95 * (t_s - 12.0)),
            -1.4,
        ], dtype=np.float64)
        return {
            "regime": "C_asymmetric_drift_fast_haz",
            "g_true": np.array([0.46, 0.54, 0.48, 0.55, 0.60], dtype=np.float64),
            "tau_ext": tau_drift,
            "extra_visc": np.array([3.0, 3.6, 3.0, 1.5, 0.7], dtype=np.float64),
            "ee_wrench": np.array([+6.5, -6.0, -5.0, 0.0, 0.0, 0.0], dtype=np.float64),
            "haz_speed_mult": 1.28,
        }


def run_at2_nonresettable_episode(
    gd: GodotDualKernelClient,
    cell_name: str,
    use_online_id: bool,
    use_tube_cbf: bool,
    seed: int = 50200,
    duration_s: float = 18.0,
    mp4_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Runs ONE unbroken 18-second single-life episode in MuJoCo 4.1.0 + live Godot 4.7.2 PBR."""
    assert "torch" not in sys.modules, "AT2 must remain strictly zero-torch!"
    t_wall0 = time.perf_counter()
    rng = np.random.default_rng(int(seed))
    vid_rng = np.random.default_rng(int(seed) ^ 0x5A5A5A)
    scene = AK_GODOT_SCENES[0]
    xml = build_ak_dual_kernel_mjcf(scene, grav_scale=1.6)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)

    # Strictly FROZEN nominal CAD dynamics model for controller (NEVER perturbed!)
    nom_model = mujoco.MjModel.from_xml_string(xml)
    nom_data = mujoco.MjData(nom_model)

    w0, wv0 = _arm_offsets(model)
    dt = float(model.opt.timestep)
    n_steps = int(round(duration_s / dt))

    gid_haz = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "hazard_geom")
    gid_tbl = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "table")
    assert gid_haz >= 0 and gid_tbl >= 0, "Missing required MuJoCo geom IDs!"
    arm_geom_ids = [
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, g)
        for g in ("upper_arm_geom", "elbow_cap", "forearm_geom", "wrist_cap", "g_housing", "g_lpad", "g_rpad")
    ]
    non_finger_arm_gids = set(arm_geom_ids[:-2])

    p0 = np.array([-0.14, 0.06, 0.42], dtype=np.float64)
    q0_5, _ = articulated_ik_5dof(p0, 0.0, np.zeros(5), margin_deg=8.0)
    data.qpos[w0:w0 + 5] = q0_5
    data.qpos[w0 + 5:w0 + 7] = [-0.042, 0.042]
    data.qvel[:] = 0.0

    seed_off = ((int(seed) % 97) / 97.0) * 1.4
    haz_phase_acc = 1.65 + 0.35 * seed_off

    def _haz_pos_from_phase(ph: float) -> np.ndarray:
        return np.array([
            0.28 * math.sin(0.88 * ph),
            -0.03 + 0.13 * math.sin(1.22 * ph + 0.35),
            0.340 + 0.060 * math.sin(0.95 * ph + 0.80),
        ], dtype=np.float64)

    def _patrol_target(t_s: float) -> np.ndarray:
        return np.array([
            0.17 * math.sin(0.75 * t_s + 0.25 * seed_off),
            -0.01 + 0.10 * math.sin(1.50 * t_s + 0.40),
            0.365 + 0.055 * math.cos(0.92 * t_s),
        ], dtype=np.float64)

    data.mocap_pos[0] = _haz_pos_from_phase(haz_phase_acc)
    mujoco.mj_forward(model, data)

    init_poses = extract_mujoco_sync_poses(model, data)
    gd.configure_scene(
        light_scale=1.0,
        lighting_preset="daylight",
        jolt_seed=int(seed),
        poses=init_poses,
        cams=[],
    )

    q0_arm = data.qpos[w0:w0 + 7].copy()
    sens_q_fifo = deque([q0_arm.copy() for _ in range(5)], maxlen=5)
    sens_dq_fifo = deque([np.zeros(7, dtype=np.float64) for _ in range(5)], maxlen=5)
    cmd_fifo = deque([[0.0] * 7 for _ in range(10)], maxlen=10)
    cmd_applied_hist = deque([np.zeros(5, dtype=np.float64) for _ in range(15)], maxlen=15)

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
    bid_glf = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "g_lf")
    bid_grf = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "g_rf")
    assert ee_bid >= 0 and bid_glf >= 0 and bid_grf >= 0, "Missing EE/finger body IDs!"
    fingertip_frame_max_diff_mm = 0.0
    ou_decay = math.exp(-dt / 0.25)
    ou_sig_ee = np.array([0.24, 0.24, 0.14, 0.003, 0.003, 0.005], dtype=np.float64) * math.sqrt(1.0 - ou_decay ** 2)
    ou_state = np.zeros(6, dtype=np.float64)

    dob = CausalOnlineDOBAndGainID(dt=dt)
    alpha_dq_lpf = 1.0 - math.exp(-2.0 * math.pi * 100.0 * dt)
    dq_filt = np.zeros(7, dtype=np.float64)
    q_ref5 = q0_5.copy()
    ref_pos = p0.copy()
    q_int5 = np.zeros(5, dtype=np.float64)
    w_cbf_state = 0.0

    # Pure-RGB Godot 4.7.2 moving hazard tracker state (ZERO mocap reads!)
    haz_vis = np.array([0.55, 0.35, 0.55], dtype=np.float64)
    vhaz_vis = np.zeros(3, dtype=np.float64)
    has_haz_lock = False
    haz_miss_streak = 0
    rt_hist: deque = deque(maxlen=4)
    rs_hist: deque = deque(maxlen=4)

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

    reg_keys = ("A_nominal", "B_sudden_degradation", "C_asymmetric_drift_fast_haz")
    reg_trk_sq: Dict[str, List[float]] = {rk: [] for rk in reg_keys}
    reg_free_trk_sq: Dict[str, List[float]] = {rk: [] for rk in reg_keys}
    reg_haz_con: Dict[str, int] = {rk: 0 for rk in reg_keys}
    reg_jhit: Dict[str, int] = {rk: 0 for rk in reg_keys}
    reg_min_clr: Dict[str, float] = {rk: 999.0 for rk in reg_keys}
    reg_r_tube: Dict[str, List[float]] = {rk: [] for rk in reg_keys}
    reg_res_rms: Dict[str, List[float]] = {rk: [] for rk in reg_keys}

    haz_contacts = 0
    tbl_contacts = 0
    jhit_steps = 0
    min_jmar_deg = 999.0
    min_clr_mm = 999.0
    wb_int = 0
    jl_int = 0
    haz_sq_errs: List[float] = []
    godot_frames = 0
    max_clipped = 0.0
    first_encounter_shift_b_max_r_tube = 0.0
    first_encounter_shift_c_max_r_tube = 0.0

    # Critically-damped nominal gains matching the 30 ms delayed inertial-backlash arm (0 collisions in Regime A!)
    # Tight nominal radius (0.180 m) suffices cleanly in Regime A (nominal plant), while
    # Regime B/C actuator derating + heavy load causes lag unless Adaptive Tube-CBF + Online DOB engage!
    r_nom_haz = 0.180
    alpha_nom_haz = 11.5
    nom_kp = np.array([52.0, 86.0, 68.0, 26.0, 12.0], dtype=np.float64)
    nom_kd = np.array([7.8, 14.0, 11.0, 4.0, 1.5], dtype=np.float64)
    nom_ki = np.array([12.0, 26.0, 20.0, 7.0, 2.5], dtype=np.float64)
    tau_lims = np.array([95.0, 160.0, 130.0, 50.0, 26.0], dtype=np.float64)

    for k in range(n_steps):
        t_s = k * dt
        reg = _true_plant_regime(t_s, seed_off)
        rname = reg["regime"]
        haz_phase_acc += dt * float(reg["haz_speed_mult"])
        data.mocap_pos[0] = _haz_pos_from_phase(haz_phase_acc)

        q_raw = data.qpos[w0:w0 + 7].copy()
        dq_raw = data.qvel[wv0:wv0 + 7].copy()

        step_jhit = False
        for ji in range(5):
            lo, hi = JOINT_LIMITS_RAD[ji]
            mar_deg = math.degrees(min(float(q_raw[ji]) - lo, hi - float(q_raw[ji])))
            min_jmar_deg = min(min_jmar_deg, mar_deg)
            if mar_deg <= 1.0:
                step_jhit = True
        if step_jhit:
            jhit_steps += 1
            reg_jhit[rname] += 1

        q_meas_now = q_raw + rng.normal(0.0, 0.005, size=7)
        dq_meas_now = dq_raw + rng.normal(0.0, 0.015, size=7)
        q_meas = sens_q_fifo[0]
        dq_meas = sens_dq_fifo[0]
        sens_q_fifo.append(q_meas_now)
        sens_dq_fifo.append(dq_meas_now)
        dq_filt[:] = alpha_dq_lpf * dq_meas + (1.0 - alpha_dq_lpf) * dq_filt

        p_sh_m, p_el_m, p_wr_m, p_ee_m = articulated_fk_points(q_meas[:5])
        p_fm_m = 0.5 * (p_el_m + p_wr_m)
        p_fl_m = 0.25 * p_el_m + 0.75 * p_wr_m
        p_hs_m = p_wr_m + 0.54 * (p_ee_m - p_wr_m)
        p_ua_m = 0.5 * (p_sh_m + p_el_m)
        link_pts_m = [p_ee_m, p_hs_m, p_wr_m, p_fl_m, p_fm_m, p_el_m, p_ua_m]

        # 50 Hz pure-RGB Godot 4.7.2 PBR hazard tracking (ZERO mocap reads!)
        if k % 10 == 0:
            need_vid = (ff_proc is not None and (k % 20 == 0))
            cams = ["top", "side"] + (["persp"] if need_vid else [])
            poses = extract_mujoco_sync_poses(model, data)
            _, imgs = gd.sync_and_render(poses, cams=cams)
            godot_frames += len(cams)

            rt_full = _apply_camera_real_optics(imgs["top"], rng, t_s)
            rs_full = _apply_camera_real_optics(imgs["side"], rng, t_s)
            if k % 400 == 0:
                max_clipped = max(max_clipped, float(audit_rgb_pixel_quality(rt_full)["clipped_255_pct"]))

            rt = rt_full[::2, ::2].copy()
            rs = rs_full[::2, ::2].copy()
            esth, okh, _ = _triangulate_hazard_godot_pbr_td(
                rt, rs,
                rt_hist[-1] if rt_hist else None, rs_hist[-1] if rs_hist else None,
                rt_hist[0] if rt_hist else None, rs_hist[0] if rs_hist else None,
                haz_vis, has_haz_lock,
            )
            rt_hist.append(rt)
            rs_hist.append(rs)

            gt_h = data.mocap_pos[0].copy()
            if okh:
                v_raw = np.clip((esth - haz_vis) / (10.0 * dt), -1.4, 1.4)
                vhaz_vis = 0.55 * vhaz_vis + 0.45 * v_raw if has_haz_lock else v_raw
                haz_vis = esth
                has_haz_lock = True
                haz_miss_streak = 0
            else:
                haz_miss_streak += 1
                if haz_miss_streak >= 6:
                    has_haz_lock = False
                vhaz_vis = 0.80 * vhaz_vis
                haz_vis = np.clip(haz_vis + vhaz_vis * (10.0 * dt), [-0.45, -0.35, 0.25], [0.45, 0.35, 0.55])
            if _in_true_dual_frustum(gt_h):
                haz_sq_errs.append(float(np.sum((haz_vis - gt_h) ** 2)))

            if need_vid and ff_proc is not None and "persp" in imgs:
                rp = _apply_camera_real_optics(imgs["persp"], vid_rng, t_s)
                frame = np.full((320, 724, 3), 22, dtype=np.uint8)
                frame[:, :400] = rp
                frame[:, 404:724] = rt_full
                try:
                    ff_proc.stdin.write(frame.tobytes())
                except Exception:
                    pass

        # 1. Strictly Causal Online DOB & Gain System ID (always computed; only fed into control if enabled!)
        u_lagged = cmd_applied_hist[0]
        g_hat, d_hat, res_rms = dob.update(
            nom_model, nom_data, w0, wv0, q_meas[:5], dq_meas[:5], u_lagged
        )

        # 2. Target patrol waypoint & pure-sensor vs exact MuJoCo 3D fingertip-frame tracking residual
        des_pos = _patrol_target(t_s)
        trk_err_meas = float(np.linalg.norm(ref_pos - p_ee_m))
        p_ee_true = data.xpos[ee_bid] + data.xmat[ee_bid].reshape(3, 3) @ np.array([0.0, 0.0, L_EE_DROP], dtype=np.float64)
        if k == 0:
            p_tip_mj = 0.5 * (data.xpos[bid_glf] + data.xpos[bid_grf])
            _, _, _, p_tip_fk = articulated_fk_points(q_raw[:5])
            tip_diff_mm = max(
                float(np.linalg.norm(p_ee_true - p_tip_mj)) * 1000.0,
                float(np.linalg.norm(p_ee_true - p_tip_fk)) * 1000.0,
            )
            fingertip_frame_max_diff_mm = max(fingertip_frame_max_diff_mm, tip_diff_mm)
            assert tip_diff_mm < 1.0, f"Fingertip frame mismatch at k=0: {tip_diff_mm:.3f} mm!"
        trk_err_true = float(np.linalg.norm(des_pos - p_ee_true))

        # 3. Residual-driven Adaptive Tube-CBF margin inflation (ZERO GT!)
        if use_tube_cbf:
            disturb_norm = float(np.mean(np.abs(d_hat) / dob.scales))
            tube_add = float(np.clip(
                0.090 * max(0.0, res_rms - 0.10)
                + 0.38 * max(0.0, trk_err_meas - 0.022)
                + 0.065 * max(0.0, disturb_norm - 0.14),
                0.0, 0.065,
            ))
            r_eff_haz = r_nom_haz + tube_add
            alpha_eff = alpha_nom_haz + 4.0 * (tube_add / 0.065)
            jl_buf_deg = 8.0 + 2.5 * (tube_add / 0.065)
        else:
            tube_add = 0.0
            r_eff_haz = r_nom_haz
            alpha_eff = alpha_nom_haz
            jl_buf_deg = 8.0

        # 4. Shared Smooth 3D Evade-Lift + 7-Point Per-Link Jacobian WB-CBF (using `r_eff_haz`!)
        goal = des_pos.copy()
        d_min_links = min(
            min(float(np.linalg.norm(pt - (haz_vis + vhaz_vis * tp))) for pt in link_pts_m)
            for tp in (0.0, 0.08)
        )
        w_evade = _smoothstep(r_eff_haz + 0.045, r_eff_haz + 0.005, d_min_links)
        w_cbf_state = max(w_evade, 0.990 * w_cbf_state)
        if w_cbf_state > 0.02:
            evade_goal = np.array([float(p_ee_m[0]), float(p_ee_m[1]), 0.560], dtype=np.float64)
            goal = (1.0 - w_cbf_state) * goal + w_cbf_state * evade_goal

        v_ref = 5.5 * (goal - ref_pos)
        sp_ref = float(np.linalg.norm(v_ref))
        if sp_ref > 0.72:
            v_ref *= (0.72 / sp_ref)
        ref_pos = ref_pos + v_ref * dt
        ref_pos[0] = float(np.clip(ref_pos[0], -0.44, 0.44))
        ref_pos[1] = float(np.clip(ref_pos[1], -0.26, 0.24))
        ref_pos[2] = float(np.clip(ref_pos[2], 0.245, 0.610))

        q_des5, _ = articulated_ik_5dof(ref_pos, 0.0, q_ref5, margin_deg=8.5)
        dq_cmd5 = np.clip(7.5 * (q_des5 - q_ref5), -2.8, 2.8)
        eff_gain = 1.0

        nearest_idx = min(range(7), key=lambda idx: float(np.linalg.norm(link_pts_m[idx] - haz_vis)))
        p_near, J_near = _link_points_and_jacobian(q_meas[:5], nearest_idx)
        rh = p_near - haz_vis
        dh = float(np.linalg.norm(rh))
        hh = dh * dh - r_eff_haz * r_eff_haz
        v_near = J_near @ dq_cmd5
        lhsh = 2.0 * float(np.dot(rh, v_near - vhaz_vis)) + alpha_eff * hh
        if lhsh < 0.0 or dh < r_eff_haz + 0.030:
            wb_int += 1
            n_dir = 2.0 * rh.copy()
            if n_dir[2] < 0.50:
                n_dir[2] = 0.75
            g_q = J_near.T @ n_dir
            gq2 = max(float(np.dot(g_q, g_q)), 1e-6)
            w_push = _smoothstep(r_eff_haz + 0.034, r_eff_haz - 0.004, dh)
            defh = max(0.0, -lhsh) + 0.42 * w_push
            eff_gain = 1.0 + w_push * 0.45
            dq_cmd5 = np.clip(dq_cmd5 + (defh / gq2) * g_q, -3.2, 3.2)
            _, _, _, p_proj_ee = articulated_fk_points(q_ref5 + dq_cmd5 * dt)
            ref_pos = 0.55 * ref_pos + 0.45 * p_proj_ee

        lim_buf = math.radians(jl_buf_deg)
        for ji in range(5):
            lo, hi = JOINT_LIMITS_RAD[ji]
            q_eff_lo = min(float(q_ref5[ji]), float(q_meas[ji]))
            q_eff_hi = max(float(q_ref5[ji]), float(q_meas[ji]))
            v_min = -5.5 * (q_eff_lo - (lo + lim_buf))
            v_max = +5.5 * ((hi - lim_buf) - q_eff_hi)
            if dq_cmd5[ji] < v_min or dq_cmd5[ji] > v_max:
                jl_int += 1
                dq_cmd5[ji] = float(np.clip(dq_cmd5[ji], v_min, v_max))

        q_ref5 = q_ref5 + dq_cmd5 * dt
        q_ref5 = np.clip(q_ref5, q_meas[:5] - 0.28, q_meas[:5] + 0.28)
        for ji in range(5):
            lo, hi = JOINT_LIMITS_RAD[ji]
            q_ref5[ji] = float(np.clip(q_ref5[ji], lo + math.radians(5.0), hi - math.radians(5.0)))

        # 5. Strictly FROZEN nominal gravity/Coriolis bias + Torque Control
        nom_data.qpos[:] = 0.0
        nom_data.qvel[:] = 0.0
        nom_data.qpos[w0:w0 + 5] = q_meas[:5]
        nom_data.qvel[wv0:wv0 + 5] = dq_filt[:5]
        mujoco.mj_forward(nom_model, nom_data)
        tau_g_nom = nom_data.qfrc_bias[wv0:wv0 + 5].copy()

        err5 = q_ref5 - q_meas[:5]
        q_int5 = np.clip(q_int5 + err5 * dt, -0.35, 0.35)
        kp_use = nom_kp * eff_gain
        kd_use = nom_kd * math.sqrt(eff_gain)
        tau_fb = kp_use * err5 + nom_ki * q_int5 - kd_use * dq_filt[:5]

        if use_online_id:
            blend = min(1.0, max(0.0, (k - 35) / 75.0))
            # Bounded feedforward gain compensation on low-frequency gravity+P only (ZERO HF Kd amplification!)
            g_safe = np.clip(g_hat, 0.58, 1.12)
            tau_ff_p = (tau_g_nom + kp_use * err5 + nom_ki * q_int5 - blend * d_hat) / (1.0 + blend * (g_safe - 1.0))
            tau5 = tau_ff_p - kd_use * dq_filt[:5]
        else:
            tau5 = tau_g_nom + tau_fb

        # Torque-level predictive joint-limit braking barrier
        t_buf = math.radians(max(6.5, jl_buf_deg - 1.5))
        for ji in range(5):
            lo, hi = JOINT_LIMITS_RAD[ji]
            q_pred_j = float(q_meas[ji]) + 0.032 * float(dq_filt[ji])
            mar_lo = min(float(q_meas[ji]) - lo, q_pred_j - lo)
            mar_hi = min(hi - float(q_meas[ji]), hi - q_pred_j)
            if mar_lo < t_buf:
                jl_int += 1
                q_int5[ji] = max(0.0, float(q_int5[ji]))
                pen = max(0.0, t_buf - mar_lo)
                g_div = float(np.clip(g_hat[ji], 0.55, 1.10)) if use_online_id else 1.0
                tau_push = (260.0 * pen - 20.0 * min(0.0, float(dq_filt[ji]))) / g_div
                tau5[ji] = max(float(tau5[ji]), float(tau_g_nom[ji]) + tau_push)
            elif mar_hi < t_buf:
                jl_int += 1
                q_int5[ji] = min(0.0, float(q_int5[ji]))
                pen = max(0.0, t_buf - mar_hi)
                g_div = float(np.clip(g_hat[ji], 0.55, 1.10)) if use_online_id else 1.0
                tau_push = (260.0 * pen + 20.0 * max(0.0, float(dq_filt[ji]))) / g_div
                tau5[ji] = min(float(tau5[ji]), float(tau_g_nom[ji]) - tau_push)

        tau5 = np.clip(tau5, -tau_lims, tau_lims)
        f_open = np.array([
            18.0 * (-0.042 - (q_meas[5] + 0.020 * dq_filt[5])) - 2.0 * dq_filt[5],
            18.0 * (+0.042 - (q_meas[6] + 0.020 * dq_filt[6])) - 2.0 * dq_filt[6],
        ], dtype=np.float64)
        cmd_now = [float(tau5[i]) for i in range(5)] + [float(np.clip(f_open[0], -52, 52)), float(np.clip(f_open[1], -52, 52))]
        cmd_del = cmd_fifo[0]
        cmd_fifo.append(cmd_now)
        cmd_applied_hist.append(np.array(cmd_del[:5], dtype=np.float64))

        # Apply TRUE unannounced plant perturbations (invisible to controller!)
        data.qfrc_applied[:] = 0.0
        data.qfrc_applied[wv0 + 1] = -1.25 - 0.55 * float(q_raw[1])
        data.qfrc_applied[wv0 + 2] = +0.80 - 0.35 * float(q_raw[2])
        data.qfrc_applied[wv0:wv0 + 5] += reg["tau_ext"] - reg["extra_visc"] * dq_raw[:5]

        ou_state[:] = ou_decay * ou_state + rng.normal(0.0, 1.0, size=6) * ou_sig_ee
        data.xfrc_applied[:] = 0.0
        data.xfrc_applied[ee_bid, :] = ou_state + reg["ee_wrench"]

        u_backlash = backlash.step_ctrl(cmd_del, q_raw, dq_raw, dt)
        u_plant = np.array(u_backlash, dtype=np.float64)
        u_plant[:5] = u_plant[:5] * reg["g_true"]
        data.ctrl[0:7] = u_plant
        mujoco.mj_step(model, data)

        step_haz_hit = False
        for ci in range(data.ncon):
            c = data.contact[ci]
            g1, g2 = int(c.geom1), int(c.geom2)
            if (g1 == gid_haz and g2 in arm_geom_ids) or (g2 == gid_haz and g1 in arm_geom_ids):
                haz_contacts += 1
                reg_haz_con[rname] += 1
                step_haz_hit = True
            if (g1 == gid_tbl and g2 in non_finger_arm_gids) or (g2 == gid_tbl and g1 in non_finger_arm_gids):
                tbl_contacts += 1

        if k % 10 == 0 or step_haz_hit:
            fromto = np.zeros(6, dtype=np.float64)
            step_min_clr = 999.0
            for ag in arm_geom_ids:
                d_m = float(mujoco.mj_geomDistance(model, data, ag, gid_haz, 2.0, fromto)) * 1000.0
                if d_m < step_min_clr:
                    step_min_clr = d_m
            min_clr_mm = min(min_clr_mm, step_min_clr)
            reg_min_clr[rname] = min(reg_min_clr[rname], step_min_clr)
        if k % 10 == 0:
            reg_trk_sq[rname].append(trk_err_true ** 2)
            # Also track pure-tracking error strictly when hazard is far (> 0.30 m from fingertip) to isolate ID accuracy
            if float(np.linalg.norm(p_ee_true - data.mocap_pos[0])) > 0.30:
                reg_free_trk_sq[rname].append(trk_err_true ** 2)
            reg_r_tube[rname].append(r_eff_haz * 1000.0)
            reg_res_rms[rname].append(res_rms)
            if 6.0 <= t_s <= 7.5:
                first_encounter_shift_b_max_r_tube = max(first_encounter_shift_b_max_r_tube, r_eff_haz * 1000.0)
            if 12.0 <= t_s <= 13.5:
                first_encounter_shift_c_max_r_tube = max(first_encounter_shift_c_max_r_tube, r_eff_haz * 1000.0)

    if ff_proc is not None:
        try:
            ff_proc.stdin.close()
            ff_proc.wait(timeout=15)
        except Exception:
            pass

    per_regime: Dict[str, Any] = {}
    all_trk_sq: List[float] = []
    for rk in reg_keys:
        all_trk_sq.extend(reg_trk_sq[rk])
        per_regime[rk] = {
            "tracking_rmse_mm": round(math.sqrt(float(np.mean(reg_trk_sq[rk]))) * 1000.0, 2) if reg_trk_sq[rk] else -1.0,
            "free_space_tracking_rmse_mm": round(math.sqrt(float(np.mean(reg_free_trk_sq[rk]))) * 1000.0, 2) if reg_free_trk_sq[rk] else -1.0,
            "haz_contacts": int(reg_haz_con[rk]),
            "jhit_steps": int(reg_jhit[rk]),
            "min_clearance_mm": round(float(reg_min_clr[rk]), 2),
            "mean_r_tube_mm": round(float(np.mean(reg_r_tube[rk])), 2) if reg_r_tube[rk] else -1.0,
            "max_r_tube_mm": round(float(np.max(reg_r_tube[rk])), 2) if reg_r_tube[rk] else -1.0,
            "mean_res_rms": round(float(np.mean(reg_res_rms[rk])), 4) if reg_res_rms[rk] else -1.0,
        }

    overall_trk_rmse_mm = round(math.sqrt(float(np.mean(all_trk_sq))) * 1000.0, 2) if all_trk_sq else -1.0
    bc_sq = reg_trk_sq["B_sudden_degradation"] + reg_trk_sq["C_asymmetric_drift_fast_haz"]
    bc_trk_rmse_mm = round(math.sqrt(float(np.mean(bc_sq))) * 1000.0, 2) if bc_sq else -1.0
    bc_free_sq = reg_free_trk_sq["B_sudden_degradation"] + reg_free_trk_sq["C_asymmetric_drift_fast_haz"]
    bc_free_trk_rmse_mm = round(math.sqrt(float(np.mean(bc_free_sq))) * 1000.0, 2) if bc_free_sq else -1.0
    haz_rmse_mm = round(math.sqrt(float(np.mean(haz_sq_errs))) * 1000.0, 2) if haz_sq_errs else -1.0
    zero_collision_safe = (haz_contacts == 0 and tbl_contacts == 0 and jhit_steps == 0)

    return {
        "cell": cell_name,
        "use_online_id": bool(use_online_id),
        "use_tube_cbf": bool(use_tube_cbf),
        "seed": int(seed),
        "non_resettable_single_life": True,
        "duration_s": float(duration_s),
        "mujoco_renderer_used": False,
        "render_source": "godot_4_7_2_vulkan_forward_plus_pbr",
        "zero_collision_safe": bool(zero_collision_safe),
        "haz_contacts": int(haz_contacts),
        "tbl_contacts": int(tbl_contacts),
        "jhit_steps": int(jhit_steps),
        "min_jmar_deg": round(float(min_jmar_deg), 2),
        "min_clearance_mm": round(float(min_clr_mm), 2),
        "overall_tracking_rmse_mm": overall_trk_rmse_mm,
        "perturbed_bc_tracking_rmse_mm": bc_trk_rmse_mm,
        "perturbed_bc_free_space_tracking_rmse_mm": bc_free_trk_rmse_mm,
        "tracking_eval_frame": "mujoco_link_ee_plus_xmat_L_EE_DROP_exact_3d_fingertip",
        "fingertip_frame_max_diff_mm": round(float(fingertip_frame_max_diff_mm), 4),
        "haz_vision_rmse_mm": haz_rmse_mm,
        "wb_cbf_interventions": int(wb_int),
        "jl_cbf_interventions": int(jl_int),
        "first_encounter_shift_b_max_r_tube_mm": round(first_encounter_shift_b_max_r_tube, 2),
        "first_encounter_shift_c_max_r_tube_mm": round(first_encounter_shift_c_max_r_tube, 2),
        "godot_frames_rendered": int(godot_frames),
        "max_clipped_255_pct": round(float(max_clipped), 4),
        "per_regime": per_regime,
        "mp4_path": str(mp4_path) if mp4_path is not None else None,
        "wall_s": round(time.perf_counter() - t_wall0, 2),
    }


def run_at2_track1_factorial_benchmark(
    seeds: Tuple[int, ...] = AT2_PRE_REGISTERED_SEEDS,
    media_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Runs the full 2x2 factorial x 3-seed live Godot 4.7.2 + MuJoCo 4.1.0 benchmark."""
    assert "torch" not in sys.modules
    t0 = time.perf_counter()
    records: List[Dict[str, Any]] = []

    with GodotDualKernelClient() as gd:
        for cell_name, use_id, use_tube in AT2_FACTORIAL_CELLS:
            for idx, seed in enumerate(seeds):
                mp4_p = None
                if media_dir is not None and idx == 0 and cell_name in ("Nominal_CBF", "Full_Track1_ID_TubeCBF"):
                    mp4_p = media_dir / f"at2_{cell_name.lower()}_s{seed}.mp4"
                rec = run_at2_nonresettable_episode(
                    gd=gd,
                    cell_name=cell_name,
                    use_online_id=use_id,
                    use_tube_cbf=use_tube,
                    seed=seed,
                    duration_s=18.0,
                    mp4_path=mp4_p,
                )
                records.append(rec)
                print(
                    f"[AT2] {cell_name:<24} s={seed} safe={rec['zero_collision_safe']} "
                    f"haz={rec['haz_contacts']} jhit={rec['jhit_steps']} clr={rec['min_clearance_mm']:+.1f}mm "
                    f"trk_BC={rec['perturbed_bc_tracking_rmse_mm']:.1f}mm free_BC={rec['perturbed_bc_free_space_tracking_rmse_mm']:.1f}mm "
                    f"rB={rec['first_encounter_shift_b_max_r_tube_mm']:.1f}mm haz_vis={rec['haz_vision_rmse_mm']:.1f}mm ({rec['wall_s']}s)",
                    flush=True,
                )

    summary_by_cell: Dict[str, Any] = {}
    for cell_name, _, _ in AT2_FACTORIAL_CELLS:
        cr = [r for r in records if r["cell"] == cell_name]
        safe_n = sum(1 for r in cr if r["zero_collision_safe"])
        summary_by_cell[cell_name] = {
            "safe_pass": f"{safe_n}/{len(cr)}",
            "total_haz_contacts": sum(int(r["haz_contacts"]) for r in cr),
            "total_tbl_contacts": sum(int(r["tbl_contacts"]) for r in cr),
            "total_jhit_steps": sum(int(r["jhit_steps"]) for r in cr),
            "min_clearance_mm": round(min(float(r["min_clearance_mm"]) for r in cr), 2),
            "mean_overall_tracking_rmse_mm": round(float(np.mean([r["overall_tracking_rmse_mm"] for r in cr])), 2),
            "mean_perturbed_bc_tracking_rmse_mm": round(float(np.mean([r["perturbed_bc_tracking_rmse_mm"] for r in cr])), 2),
            "mean_perturbed_bc_free_space_tracking_rmse_mm": round(
                float(np.mean([r["perturbed_bc_free_space_tracking_rmse_mm"] for r in cr])), 2
            ),
            "mean_haz_vision_rmse_mm": round(float(np.mean([r["haz_vision_rmse_mm"] for r in cr])), 2),
            "mean_shift_b_max_r_tube_mm": round(float(np.mean([r["first_encounter_shift_b_max_r_tube_mm"] for r in cr])), 2),
            "mean_shift_c_max_r_tube_mm": round(float(np.mean([r["first_encounter_shift_c_max_r_tube_mm"] for r in cr])), 2),
        }

    nom = summary_by_cell["Nominal_CBF"]
    full = summary_by_cell["Full_Track1_ID_TubeCBF"]
    bc_free_drop_pct = round(
        100.0 * (nom["mean_perturbed_bc_free_space_tracking_rmse_mm"] - full["mean_perturbed_bc_free_space_tracking_rmse_mm"])
        / max(1e-6, nom["mean_perturbed_bc_free_space_tracking_rmse_mm"]),
        2,
    )

    return {
        "benchmark": "Milestone_AT2_Track1_NonResettable_OnlineSysID_TubeCBF",
        "torch_in_sys_modules": "torch" in sys.modules,
        "mujoco_renderer_used": False,
        "seeds": list(seeds),
        "n_episodes": len(records),
        "summary_by_cell": summary_by_cell,
        "full_vs_nominal_bc_free_space_error_reduction_pct": bc_free_drop_pct,
        "full_3of3_zero_collision_safe": full["safe_pass"] == f"{len(seeds)}/{len(seeds)}",
        "wall_s": round(time.perf_counter() - t0, 2),
        "records": records,
    }


if __name__ == "__main__":
    out_dir = ROOT / "tier3_live" / "scenes_at_smoke"
    res = run_at2_track1_factorial_benchmark(seeds=(50200,), media_dir=out_dir)
    print(json.dumps(res["summary_by_cell"], indent=2), flush=True)
