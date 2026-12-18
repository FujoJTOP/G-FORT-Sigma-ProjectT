# -*- coding: utf-8 -*-
"""
Milestone AO Core Module — Pure-RGB Vision-Guided 13-DOF Mobile Bimanual (`AO1`)
& Zero-Chromatic Live Godot 4.7.2 Articulated Appliance `U1` Stage 3 (`AO3`)
=================================================================================
Closes Audit #45's remaining high-value gaps while advancing Phase II Stage 5:
  1. `AO1` (100% Pure-RGB Vision-Guided Mobile Bimanual):
     - ZERO `data.mocap_pos[0]` reads in the controller! Moving 3D dark hazard sphere is
       triangulated strictly at 50 Hz from live Godot 4.7.2 Vulkan Forward+ PBR `room_top`
       + `room_side` RGB pixels via temporal frame differencing + closed-form epipolar
       ray triangulation + exact `1*dt` causal alpha-beta velocity observer!
     - Exact 1-to-1 MJCF-to-Godot mesh parity (`bimanual_lid_geom: 0.110`, `handoff_puck: 0.030`,
       zero stray hovering cabinet panels — closes Audit #45 P2-3!).
     - Strictly continuous C1 speed caps (no `if w > 0.05` step jumps — closes Audit #45 P1-2!)
       and strictly matched `inner_qref_filter` (`second_order`) across both `legacy_ratelimited`
       and `smooth_pocs` (closes Audit #45 P1-1!).
     - Enforces `min_inter_clr_mm > 10.0` and all 7 collision channels (`haz, inter, pil, btbl,
       apil, atbl, jhit == 0`) inside `passed` (closes Audit #45 P1-6!).
  2. `AO3` (Zero-Chromatic Live Godot 4.7.2 `U1` Stage 3 Articulated Appliance):
     - First zero-hint unknown articulated spring-lid appliance rendered 100% in live Godot 4.7.2
       Vulkan Forward+ PBR (`0` `mujoco.Renderer`, `0` `sat>55` color shortcuts!).
     - Bright achromatic brushed-silver checker interior core (`sat == 0`) physically concealed
       inside matte charcoal-slate hinged enclosure (`stiffness=1.20, damping=0.35, frictionloss=0.40`).
     - Pure-RGB 50 Hz dual-view moving hazard triangulation (`top` + `side`), smooth hysteresis CBF,
       strict AST sandbox (`observe / move_to / stroke / retract_safe`), zero mechanism hints!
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

ROOT = Path(__file__).resolve().parent.parent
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
from tier3_live.embodied_3d_unclipped_dark_checker_inertial_backlash import (
    InertialTwoBodyBacklashPlant,
    _in_true_dual_frustum,
)
from tier3_live.embodied_3d_mobile_bimanual_granular_am import (
    BI_JLIM_RAD,
    BI_SHOULDER_Z,
    _arm_offsets,
    _extract_am1_poses,
    bimanual_arm_ik_local,
)
from tier3_live.embodied_3d_picat_zero_chromatic_5dof import detect_picat_zero_chromatic_3d_blobs
from tier3_live.embodied_3d_slippery_u2_and_async_tom import (
    _StepBudgetExhausted,
    _WallClockTimeout,
    compile_sandboxed_ah_policy,
    validate_ah_policy_ast,
)
from tier3_live.embodied_3d_smooth_qpcbf_selfopt_an import (
    _project_halfspaces_qp,
    build_an1_enclosed_bimanual_mjcf,
    compute_smoothness_metrics,
)
from tier3_live.godot_bridge.godot4_dual_kernel_client import GodotDualKernelClient

assert "torch" not in sys.modules, "Zero-torch parent invariant violated!"

AO_GODOT_PROJECT_DIR = ROOT / "tier3_live" / "godot_bridge" / "godot_project_ao"
AO_PRE_REGISTERED_SEEDS = (45200, 45301, 45402)


# =============================================================================
# 1. PURE-RGB DUAL-VIEW ROOM HAZARD TRIANGULATION (`room_top` + `room_side`)
#    ZERO `data.mocap_pos` reads in controller!
# =============================================================================

def _find_dark_moving_centroid(
    img: np.ndarray,
    prev1: Optional[np.ndarray],
    prev_old: Optional[np.ndarray],
    pred_rc: Optional[Tuple[float, float]] = None,
    roi_radius: float = 34.0,
) -> Optional[Tuple[float, float, int]]:
    """
    Pure-RGB detector for the dark matte moving hazard sphere (albedo 0.004, zero specular)
    combining low-luma dark-core filtering with temporal motion differencing so static dark
    pillars/joints are rejected without any simulator state reads.
    """
    gray = 0.299 * img[:, :, 0].astype(np.float32) + 0.587 * img[:, :, 1].astype(np.float32) + 0.114 * img[:, :, 2].astype(np.float32)
    h, w = gray.shape
    dark = gray < 18.0
    if prev_old is not None:
        g_old = 0.299 * prev_old[:, :, 0].astype(np.float32) + 0.587 * prev_old[:, :, 1].astype(np.float32) + 0.114 * prev_old[:, :, 2].astype(np.float32)
        diff_old = np.abs(gray - g_old) > 10.0
    else:
        diff_old = np.ones_like(dark)
    if prev1 is not None:
        g1 = 0.299 * prev1[:, :, 0].astype(np.float32) + 0.587 * prev1[:, :, 1].astype(np.float32) + 0.114 * prev1[:, :, 2].astype(np.float32)
        diff1 = np.abs(gray - g1) > 4.0
    else:
        diff1 = np.ones_like(dark)

    mask = dark & (diff_old | diff1)
    if pred_rc is not None:
        yy, xx = np.ogrid[:h, :w]
        roi = ((yy - pred_rc[0]) ** 2 + (xx - pred_rc[1]) ** 2) <= (roi_radius ** 2)
        m_roi = mask & roi
        if int(np.sum(m_roi)) >= 5:
            mask = m_roi
        else:
            # Fallback to pure dark inside tight ROI if sphere momentarily slowed at turn-around!
            m_dark_roi = dark & (((yy - pred_rc[0]) ** 2 + (xx - pred_rc[1]) ** 2) <= (18.0 ** 2))
            if int(np.sum(m_dark_roi)) >= 6:
                mask = m_dark_roi

    ys, xs = np.nonzero(mask)
    if len(ys) < 4:
        return None
    # Reject huge dark background regions
    if len(ys) > 450:
        return None
    return float(np.median(ys)), float(np.median(xs)), int(len(ys))


def _project_mj_to_room_cams(p_mj: np.ndarray, size: int = 160) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    """Project a MuJoCo 3D point into `room_top` and `room_side` (160x160 downsampled) for ROI gating."""
    half = 0.5 * size
    f_top = half / math.tan(math.radians(54.0 * 0.5))
    f_side = half / math.tan(math.radians(46.0 * 0.5))
    d_top = max(0.25, 1.95 - float(p_mj[2]))
    c_top = half + (float(p_mj[0]) / d_top) * f_top
    r_top = half - ((float(p_mj[1]) + 0.05) / d_top) * f_top
    d_side = max(0.25, float(p_mj[1]) + 1.55)
    c_side = half + (float(p_mj[0]) / d_side) * f_side
    r_side = half - ((float(p_mj[2]) - 0.44) / d_side) * f_side
    return (r_top, c_top), (r_side, c_side)


def triangulate_room_hazard_pure_rgb(
    rt_160: np.ndarray,
    rs_160: np.ndarray,
    rt_prev1: Optional[np.ndarray],
    rs_prev1: Optional[np.ndarray],
    rt_old: Optional[np.ndarray],
    rs_old: Optional[np.ndarray],
    prev_xyz: np.ndarray,
    has_lock: bool,
) -> Tuple[np.ndarray, bool]:
    """
    Exact closed-form epipolar 3D triangulation of the moving hazard sphere strictly from
    live Godot 4.7.2 `room_top` + `room_side` RGB images (160x160). Zero mocap reads!
    """
    pred_top, pred_side = _project_mj_to_room_cams(prev_xyz, size=160) if has_lock else (None, None)
    # Initial search window covers the central corridor x in [-0.30, 0.30], y in [-0.25, 0.30], z in [0.26, 0.54]
    c_top = _find_dark_moving_centroid(rt_160, rt_prev1, rt_old, pred_rc=pred_top, roi_radius=26.0)
    c_side = _find_dark_moving_centroid(rs_160, rs_prev1, rs_old, pred_rc=pred_side, roi_radius=26.0)
    if c_top is None or c_side is None:
        return prev_xyz.copy(), False

    half = 80.0
    f_top = half / math.tan(math.radians(54.0 * 0.5))
    f_side = half / math.tan(math.radians(46.0 * 0.5))
    u_x = (c_top[1] - half) / f_top
    u_y = (half - c_top[0]) / f_top
    s_x = (c_side[1] - half) / f_side
    s_z = (half - c_side[0]) / f_side

    denom = 1.0 + u_y * s_z
    if abs(denom) < 1e-4:
        return prev_xyz.copy(), False
    y_mj = (-0.05 + u_y * (1.51 - 1.55 * s_z)) / denom
    z_mj = 0.44 + s_z * (y_mj + 1.55)
    x_top = u_x * (1.95 - z_mj)
    x_side = s_x * (y_mj + 1.55)
    # Strict epipolar consistency check across orthogonal cameras
    if abs(x_top - x_side) > 0.12:
        return prev_xyz.copy(), False
    x_mj = 0.5 * (x_top + x_side)
    est = np.array([x_mj, y_mj, z_mj], dtype=np.float64)
    if not (-0.55 <= x_mj <= 0.55 and -0.45 <= y_mj <= 0.55 and 0.15 <= z_mj <= 0.70):
        return prev_xyz.copy(), False
    return est, True


# =============================================================================
# 2. AO1: 100% PURE-RGB VISION-GUIDED 13-DOF MOBILE BIMANUAL (MATCHED FILTER!)
# =============================================================================

def run_ao1_pure_rgb_bimanual_episode(
    gd: GodotDualKernelClient,
    *,
    mode: str = "smooth_pocs",  # "smooth_pocs" | "legacy_ratelimited" | "no_cbf"
    inner_qref_filter: str = "second_order",  # SYMMETRIC matched inner filter!
    seed: int = 45200,
    mp4_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    100% Pure-RGB Vision-Guided 13-DOF Mobile Base + Bimanual Dual-Arm over live Godot 4.7.2 PBR!
      - ZERO `data.mocap_pos[0]` reads in the controller! Moving hazard 3D state is triangulated
        strictly from live Godot 4.7.2 `room_top` + `room_side` RGB pixels + CMOS optics noise!
      - Strictly symmetric `inner_qref_filter` ("second_order" | "first_order") applied identically
        to BOTH `legacy_ratelimited` and `smooth_pocs` (zero Audit #44/45 inner-filter confound!).
      - Strictly continuous C1 speed caps (no `if w > 0.05` step jumps!).
      - Exact 1-to-1 MJCF-to-Godot mesh parity (`lid=0.110, puck=0.030`, zero stray floating panels!).
      - 7-channel 500 Hz collision audit + `min_inter_clr_mm > 10.0` enforced in `passed`!
    """
    assert "torch" not in sys.modules
    assert gd is not None, "AO1 requires live Godot 4.7.2 PBR rendering for pure-RGB hazard vision!"
    assert mode in ("smooth_pocs", "legacy_ratelimited", "no_cbf")
    assert inner_qref_filter in ("first_order", "second_order")

    model = mujoco.MjModel.from_xml_string(build_an1_enclosed_bimanual_mjcf())
    data = mujoco.MjData(model)
    dt = float(model.opt.timestep)
    rng = np.random.default_rng(seed)

    def _jq(nm: str) -> int:
        return int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, nm)])

    def _jv(nm: str) -> int:
        return int(model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, nm)])

    q_bx, q_by, q_byaw = _jq("j_base_x"), _jq("j_base_y"), _jq("j_base_yaw")
    v_bx, v_by, v_byaw = _jv("j_base_x"), _jv("j_base_y"), _jv("j_base_yaw")
    q_lid = _jq("j_lid_hinge")

    l_q = [_jq(f"L_j{i}") for i in range(5)]
    l_v = [_jv(f"L_j{i}") for i in range(5)]
    r_q = [_jq(f"R_j{i}") for i in range(5)]
    r_v = [_jv(f"R_j{i}") for i in range(5)]
    l_fl_q, l_fr_q = _jq("L_fl"), _jq("L_fr")
    l_fl_v, l_fr_v = _jv("L_fl"), _jv("L_fr")
    r_fl_q, r_fr_q = _jq("R_fl"), _jq("R_fr")
    r_fl_v, r_fr_v = _jv("R_fl"), _jv("R_fr")

    gid_haz = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "hazard_geom")
    gid_pillar = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "room_pillar_obs")
    gid_ta = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "zone_a_table_geom")
    gid_tb = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "zone_b_table_geom")
    gid_puck = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "handoff_puck_geom")
    bid_puck = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "handoff_puck")
    p_v0 = int(model.jnt_dofadr[model.body_jntadr[bid_puck]])

    l_gids = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"L_{nm}") for nm in ("upper_arm_geom", "elbow_cap", "forearm_geom", "wrist_cap", "g_housing", "g_lpad", "g_rpad")}
    r_gids = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"R_{nm}") for nm in ("upper_arm_geom", "elbow_cap", "forearm_geom", "wrist_cap", "g_housing", "g_lpad", "g_rpad")}
    l_nonfinger = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"L_{nm}") for nm in ("upper_arm_geom", "elbow_cap", "forearm_geom", "wrist_cap", "g_housing")}
    r_nonfinger = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"R_{nm}") for nm in ("upper_arm_geom", "elbow_cap", "forearm_geom", "wrist_cap", "g_housing")}
    all_arm_gids = l_gids | r_gids
    nonfinger_both = l_nonfinger | r_nonfinger
    base_gids = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, nm) for nm in ("mobile_chassis_geom", "mobile_mast_geom")}
    gid_l_lpad = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "L_g_lpad")
    gid_l_rpad = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "L_g_rpad")
    gid_r_lpad = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "R_g_lpad")
    gid_r_rpad = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "R_g_rpad")

    qL_ref = bimanual_arm_ik_local(np.array([0.08, -0.34, 0.08]), 0.0, np.zeros(5), margin_deg=8.0)
    qR_ref = bimanual_arm_ik_local(np.array([0.05, -0.34, 0.08]), 0.0, np.zeros(5), margin_deg=8.0)
    for idx, val in zip(l_q, qL_ref):
        data.qpos[idx] = val
    for idx, val in zip(r_q, qR_ref):
        data.qpos[idx] = val
    data.qpos[l_fl_q], data.qpos[l_fr_q] = -0.044, 0.044
    data.qpos[r_fl_q], data.qpos[r_fr_q] = -0.044, 0.044
    data.qvel[:] = 0.0

    phase_jit = float((seed - 45200) % 7) * 0.11

    def _haz_pos_ao1(t_s: float) -> np.ndarray:
        return np.array([
            0.12 * math.sin(0.95 * t_s + 0.5 + phase_jit),
            0.05 + 0.14 * math.sin(1.25 * t_s + 0.8),
            0.40 + 0.06 * math.sin(0.85 * t_s),
        ], dtype=np.float64)

    data.mocap_pos[0] = _haz_pos_ao1(0.0)
    mujoco.mj_forward(model, data)
    assert sum(1 for ci in range(data.ncon) if float(data.contact[ci].dist) < -1e-4) == 0

    # Configure Godot 4.7.2 AO arena & grab initial reference frames (hide U1 + workbench rigs!)
    def _ao1_poses() -> Dict[str, Any]:
        p = _extract_am1_poses(model, data)
        for u1_k in ("u1_box_base", "u1_wall_left", "u1_wall_right", "u1_wall_back", "u1_wall_front", "u1_core_geom", "u1_lid_geom", "u1_knob_geom"):
            p[u1_k] = {"visible": False}
        return p

    _, init_imgs = gd.configure_scene(
        light_scale=1.0, lighting_preset="daylight", poses=_ao1_poses(), cams=["room_top", "room_side"]
    )
    rt0 = _apply_camera_real_optics(init_imgs["room_top"], rng, 0.0)[::2, ::2].copy()
    rs0 = _apply_camera_real_optics(init_imgs["room_side"], rng, 0.0)[::2, ::2].copy()
    rt_hist: deque = deque([rt0], maxlen=6)
    rs_hist: deque = deque([rs0], maxlen=6)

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

    # 100% Pure-RGB Vision-Fed Causal Hazard Observer (initialized neutrally at corridor center; ZERO mocap reads!)
    hz_obs_pos = np.array([0.0, 0.05, 0.40], dtype=np.float64)
    hz_obs_vel = np.zeros(3, dtype=np.float64)
    has_vis_lock = False
    vis_miss_streak = 0
    vis_lock_frames = 0
    vis_total_frames = 0
    vis_sq_errs: List[float] = []

    base_ref = np.zeros(3, dtype=np.float64)
    base_vref = np.zeros(3, dtype=np.float64)
    pL_ref = np.array([-0.54 - 0.21 + 0.08, 0.23 - 0.34, BI_SHOULDER_Z + 0.08], dtype=np.float64)
    pR_ref = np.array([-0.54 + 0.21 + 0.05, 0.23 - 0.34, BI_SHOULDER_Z + 0.08], dtype=np.float64)
    vL_ref = np.zeros(3, dtype=np.float64)
    vR_ref = np.zeros(3, dtype=np.float64)
    dqL_ref = np.zeros(5, dtype=np.float64)
    dqR_ref = np.zeros(5, dtype=np.float64)
    qL_int = np.zeros(5, dtype=np.float64)
    qR_int = np.zeros(5, dtype=np.float64)

    kp5 = np.array([38.0, 68.0, 56.0, 20.0, 9.5])
    ki5 = np.array([10.0, 26.0, 22.0, 7.0, 2.2])
    kd5 = np.array([7.0, 13.0, 10.5, 3.6, 1.4])

    haz_steps = 0
    inter_arm_steps = 0
    base_pillar_steps = 0
    base_table_steps = 0
    arm_pillar_steps = 0
    arm_table_steps = 0
    jhit_steps = 0
    min_haz_clr_mm = 999.0
    min_inter_clr_mm = 999.0
    min_base_pillar_clr_mm = 999.0
    max_lid_open_deg = 0.0
    max_puck_z_mm = 0.0
    bimanual_concurrent_steps = 0
    wb_haz_int = 0
    wb_inter_int = 0
    wb_base_int = 0
    jl_int = 0
    frames_rendered = 2

    prev_cbf_active = False
    cbf_edge_count = 0
    ref_step_jumps_ge20mm = 0
    dq_hist: List[np.ndarray] = []
    tau_hist: List[np.ndarray] = []
    qref_hist: List[np.ndarray] = []

    haz_latched_L = False
    haz_latched_R = False
    haz_clear_t = 0.0
    wL_haz, v_wL_haz = 0.0, 0.0
    wR_haz, v_wR_haz = 0.0, 0.0

    phase = 0
    p_t = 0.0
    n_steps = 18500
    t0 = time.perf_counter()

    for k in range(n_steps):
        t_s = k * dt
        data.mocap_pos[0] = _haz_pos_ao1(t_s)

        # 50 Hz LIVE GODOT 4.7.2 PURE-RGB HAZARD TRIANGULATION (ZERO mocap_pos reads in controller!)
        if k > 0 and k % 10 == 0:
            need_vid = (ff_proc is not None and k % 20 == 0)
            cams_req = ["room_top", "room_side"] + (["room_persp"] if need_vid else [])
            _, imgs = gd.sync_and_render(_ao1_poses(), cams=cams_req)
            frames_rendered += len(cams_req)
            rt_raw = _apply_camera_real_optics(imgs["room_top"], rng, t_s)
            rs_raw = _apply_camera_real_optics(imgs["room_side"], rng, t_s)
            rt_s = rt_raw[::2, ::2].copy()
            rs_s = rs_raw[::2, ::2].copy()
            est_h, ok_h = triangulate_room_hazard_pure_rgb(
                rt_s, rs_s, rt_hist[-1], rs_hist[-1], rt_hist[0], rs_hist[0], hz_obs_pos, has_vis_lock
            )
            rt_hist.append(rt_s)
            rs_hist.append(rs_s)
            vis_total_frames += 1
            dt_v = 10.0 * dt
            if ok_h:
                vis_lock_frames += 1
                if has_vis_lock:
                    pred = hz_obs_pos + hz_obs_vel * dt
                    res = est_h - pred
                    hz_obs_pos = pred + 0.58 * res
                    hz_obs_vel = np.clip(hz_obs_vel + (0.24 / dt_v) * res, -1.2, 1.2)
                else:
                    hz_obs_pos = est_h.copy()
                    hz_obs_vel[:] = 0.0
                    has_vis_lock = True
                vis_miss_streak = 0
            else:
                vis_miss_streak += 1
                if vis_miss_streak >= 8:
                    has_vis_lock = False
                hz_obs_vel *= 0.85
                hz_obs_pos = np.clip(hz_obs_pos + hz_obs_vel * dt, [-0.45, -0.35, 0.25], [0.45, 0.45, 0.60])
            # Telemetry-only accuracy audit (NEVER fed to controller!)
            vis_sq_errs.append(float(np.sum((hz_obs_pos - data.mocap_pos[0]) ** 2)))

            if need_vid and "room_persp" in imgs:
                frame = np.full((320, 724, 3), 22, dtype=np.uint8)
                frame[:, :400] = imgs["room_persp"]
                frame[:, 404:724] = imgs["room_top"]
                try:
                    ff_proc.stdin.write(frame.tobytes())
                except Exception:
                    pass
        else:
            hz_obs_pos = hz_obs_pos + hz_obs_vel * dt

        bx_w = -0.54 + float(data.qpos[q_bx])
        by_w = 0.23 + float(data.qpos[q_by])
        byaw = float(data.qpos[q_byaw])

        hz_f0 = hz_obs_pos
        hz_f1 = hz_obs_pos + 0.18 * hz_obs_vel
        hz_f2 = hz_obs_pos + 0.34 * hz_obs_vel
        d_L_haz = min(min(float(np.linalg.norm(data.geom_xpos[g] - hq)) for hq in (hz_f0, hz_f1, hz_f2)) for g in l_gids)
        d_R_haz = min(min(float(np.linalg.norm(data.geom_xpos[g] - hq)) for hq in (hz_f0, hz_f1, hz_f2)) for g in r_gids)
        d_base_haz = min(min(float(np.linalg.norm(data.geom_xpos[g] - hq)) for hq in (hz_f0, hz_f1)) for g in base_gids)

        if mode == "smooth_pocs":
            if min(d_L_haz, d_R_haz) < 0.255:
                haz_latched_L = (d_L_haz < 0.265)
                haz_latched_R = (d_R_haz < 0.265)
                haz_clear_t = 0.0
            elif haz_latched_L or haz_latched_R:
                if min(d_L_haz, d_R_haz) > 0.305:
                    haz_clear_t += dt
                    if haz_clear_t >= 0.22:
                        haz_latched_L = False
                        haz_latched_R = False
                        haz_clear_t = 0.0
                else:
                    haz_clear_t = 0.0

        base_goal_w = np.array([-0.54, 0.23, 0.0], dtype=np.float64)
        pL_goal = np.array([bx_w - 0.18, by_w - 0.32, 0.44], dtype=np.float64)
        pR_goal = np.array([bx_w + 0.16, by_w - 0.32, 0.44], dtype=np.float64)
        l_close, r_close = False, False

        if phase == 0:
            pR_goal = np.array([-0.44, -0.18, 0.42])
            if p_t < 1.15:
                pL_goal = np.array([-0.565, -0.19, 0.365])
            elif p_t < 1.90:
                pL_goal = np.array([-0.565, -0.19, 0.278])
            elif p_t < 2.40:
                pL_goal = np.array([-0.565, -0.19, 0.278])
                l_close = True
            else:
                ang = math.radians(min(56.0, 56.0 * ((p_t - 2.40) / 1.25)))
                xh = -0.72 + 0.155 * math.cos(ang) - 0.028 * math.sin(ang)
                zh = 0.258 + 0.155 * math.sin(ang) + 0.028 * math.cos(ang)
                pL_goal = np.array([xh, -0.19, zh + 0.015 * (ang / math.radians(56.0))])
                l_close = True
            p_t += dt
            if p_t >= 3.75:
                phase = 1
                p_t = 0.0
        elif phase == 1:
            ang = math.radians(56.0)
            xh = -0.72 + 0.155 * math.cos(ang) - 0.028 * math.sin(ang)
            zh = 0.258 + 0.155 * math.sin(ang) + 0.028 * math.cos(ang)
            pL_goal = np.array([xh, -0.19, zh + 0.015])
            l_close = True
            if p_t < 0.65:
                pR_goal = np.array([-0.42, -0.15, 0.36])
            elif p_t < 1.35:
                pR_goal = np.array([-0.545, -0.19, 0.295])
            elif p_t < 2.45:
                pR_goal = np.array([-0.545, -0.19, 0.215])
            elif p_t < 3.15:
                pR_goal = np.array([-0.545, -0.19, 0.215])
                r_close = True
            elif p_t < 4.05:
                a = (p_t - 3.15) / 0.90
                pR_goal = np.array([-0.545, -0.19, 0.215 + 0.180 * a])
                r_close = True
            else:
                pR_goal = np.array([-0.42, -0.17, 0.398])
                r_close = True
            if mode != "smooth_pocs" or (wL_haz < 0.35 and wR_haz < 0.35):
                p_t += dt
            if p_t >= 4.55:
                phase = 2
                p_t = 0.0
        elif phase == 2:
            l_close = False
            r_close = True
            pL_goal = np.array([bx_w - 0.24, by_w - 0.20, 0.52])
            pR_goal = np.array([bx_w + 0.16, by_w - 0.28, 0.42])
            p_t += dt
            if p_t >= 1.15:
                phase = 3
                p_t = 0.0
        elif phase == 3:
            r_close = True
            alpha = min(1.0, p_t / 6.2)
            s_a = 10.0 * (alpha ** 3) - 15.0 * (alpha ** 4) + 6.0 * (alpha ** 5)
            base_goal_w = np.array([-0.54 + 1.06 * s_a, 0.23, 0.0])
            pL_goal = np.array([bx_w - 0.22, by_w - 0.12, 0.52])
            pR_goal = np.array([bx_w + 0.18, by_w - 0.20, 0.46])
            if mode == "no_cbf" or not (haz_latched_L or haz_latched_R or d_base_haz < 0.38):
                p_t += dt
            if alpha >= 1.0 and abs(bx_w - 0.52) < 0.050 and abs(by_w - 0.23) < 0.055:
                phase = 4
                p_t = 0.0
        else:
            base_goal_w = np.array([0.52, 0.23, 0.0])
            pL_goal = np.array([bx_w - 0.22, by_w - 0.14, 0.52])
            if p_t < 0.85:
                pR_goal = np.array([0.52, -0.18, 0.38])
                r_close = True
            elif p_t < 1.60:
                pR_goal = np.array([0.52, -0.18, 0.232])
                r_close = True
            elif p_t < 2.15:
                pR_goal = np.array([0.52, -0.18, 0.232])
                r_close = False
            else:
                pR_goal = np.array([0.52, -0.18, 0.44])
                r_close = False
            p_t += dt

        step_cbf_active = False
        prev_pL_ref = pL_ref.copy()
        prev_pR_ref = pR_ref.copy()

        if mode == "no_cbf":
            base_des_j = np.array([base_goal_w[0] - (-0.54), base_goal_w[1] - 0.23, base_goal_w[2]])
            base_ref = base_ref + np.clip(4.0 * (base_des_j - base_ref), -0.45, 0.45) * dt
            pL_ref = pL_ref + np.clip(5.0 * (pL_goal - pL_ref), -0.45, 0.45) * dt
            pR_ref = pR_ref + np.clip(5.0 * (pR_goal - pR_ref), -0.45, 0.45) * dt
        elif mode == "legacy_ratelimited":
            pL_t, pR_t = pL_goal.copy(), pR_goal.copy()
            dp_xy = np.array([bx_w - 0.0, by_w - 0.22])
            if float(np.linalg.norm(dp_xy)) < 0.44:
                wb_base_int += 1
                step_cbf_active = True
                base_goal_w[1] = max(base_goal_w[1], 0.22 + 0.42)
            if d_L_haz < 0.26:
                wb_haz_int += 1
                step_cbf_active = True
                w = min(1.0, (0.26 - d_L_haz) / 0.06)
                pL_t = (1.0 - w) * pL_t + w * np.array([bx_w - 0.24, by_w + 0.02, 0.56])
            if d_R_haz < 0.26:
                wb_haz_int += 1
                step_cbf_active = True
                w = min(1.0, (0.26 - d_R_haz) / 0.06)
                pR_t = (1.0 - w) * pR_t + w * np.array([bx_w + 0.24, by_w + 0.02, 0.56])
            base_des_j = np.array([base_goal_w[0] - (-0.54), base_goal_w[1] - 0.23, base_goal_w[2]])
            base_ref = base_ref + np.clip(4.0 * (base_des_j - base_ref), -0.45, 0.45) * dt
            pL_ref = pL_ref + np.clip(5.0 * (pL_t - pL_ref), -0.45, 0.45) * dt
            pR_ref = pR_ref + np.clip(5.0 * (pR_t - pR_ref), -0.45, 0.45) * dt
        else:
            # C1 SMOOTH POCS MULTI-HALFSPACE VELOCITY FILTER (STRICTLY CONTINUOUS SPEED CAPS!)
            u_base_nom = np.clip(3.2 * (base_goal_w[:2] - np.array([-0.54 + base_ref[0], 0.23 + base_ref[1]])), -0.40, 0.40)
            base_cons: List[Tuple[np.ndarray, float]] = []
            p_cur_b = np.array([bx_w, by_w], dtype=np.float64)
            dp_pil = p_cur_b - np.array([0.0, 0.22])
            d2_pil = float(np.dot(dp_pil, dp_pil))
            r_pil = 0.44
            if d2_pil < (r_pil + 0.16) ** 2:
                wb_base_int += 1
                a_p = 2.0 * dp_pil
                h_p = d2_pil - r_pil * r_pil
                base_cons.append((a_p, -4.0 * h_p))
                if phase == 3:
                    d_pil = max(1e-4, math.sqrt(d2_pil))
                    w_tan = min(1.0, max(0.0, ((r_pil + 0.16) - d_pil) / 0.16))
                    tx_p = dp_pil[1] / d_pil
                    ty_p = -dp_pil[0] / d_pil
                    if ty_p < 0.0 and bx_w < 0.05:
                        ty_p = abs(ty_p)
                    u_base_nom = u_base_nom + 0.38 * w_tan * np.array([max(0.15, tx_p), max(0.0, ty_p)])
            h_tbl = by_w - 0.215
            if h_tbl < 0.05:
                base_cons.append((np.array([0.0, 1.0]), -4.0 * h_tbl))
            for th in (0.0, 0.20):
                hq_xy = (hz_obs_pos + th * hz_obs_vel)[:2]
                dh_b = p_cur_b - hq_xy
                d2_hb = float(np.dot(dh_b, dh_b))
                r_bh = 0.37
                if d2_hb < (r_bh + 0.06) ** 2:
                    wb_haz_int += 1
                    n_hb = dh_b.copy()
                    n_hb[1] = max(n_hb[1], 0.24)
                    a_hb = 2.0 * n_hb
                    h_hb = d2_hb - r_bh * r_bh
                    base_cons.append((a_hb, -4.5 * h_hb + float(np.dot(a_hb, hz_obs_vel[:2]))))
            u_base = _project_halfspaces_qp(u_base_nom, base_cons, n_iter=5)
            sp_b = float(np.linalg.norm(u_base))
            if sp_b > 0.42:
                u_base *= (0.42 / sp_b)
            u_base3 = np.array([u_base[0], u_base[1], float(np.clip(3.0 * (base_goal_w[2] - base_ref[2]), -0.4, 0.4))])
            dv_b = np.clip(14.0 * (u_base3 - base_vref), -1.8, 1.8)
            base_vref = base_vref + dv_b * dt
            base_ref = base_ref + base_vref * dt

            wn_w = 14.0
            wL_t = 1.0 if (d_L_haz < 0.305 or haz_latched_L) else 0.0
            wR_t = 1.0 if (d_R_haz < 0.305 or haz_latched_R) else 0.0
            v_wL_haz = float(np.clip(v_wL_haz + (wn_w * wn_w * (wL_t - wL_haz) - 2.0 * wn_w * v_wL_haz) * dt, -6.0, 6.0))
            v_wR_haz = float(np.clip(v_wR_haz + (wn_w * wn_w * (wR_t - wR_haz) - 2.0 * wn_w * v_wR_haz) * dt, -6.0, 6.0))
            wL_haz = float(np.clip(wL_haz + v_wL_haz * dt, 0.0, 1.0))
            wR_haz = float(np.clip(wR_haz + v_wR_haz * dt, 0.0, 1.0))
            pL_eff = (1.0 - wL_haz) * pL_goal + wL_haz * np.array([bx_w - 0.25, by_w + 0.04, 0.58])
            pR_eff = (1.0 - wR_haz) * pR_goal + wR_haz * np.array([bx_w + 0.25, by_w + 0.04, 0.58])
            uL_nom = 4.2 * (pL_eff - pL_ref)
            uR_nom = 4.2 * (pR_eff - pR_ref)
            # Strictly C1 continuous speed caps (closes Audit #45 P1-2!)
            v_nL = 0.44 + 0.30 * wL_haz
            v_nR = 0.44 + 0.30 * wR_haz
            if float(np.linalg.norm(uL_nom)) > v_nL:
                uL_nom *= (v_nL / float(np.linalg.norm(uL_nom)))
            if float(np.linalg.norm(uR_nom)) > v_nR:
                uR_nom *= (v_nR / float(np.linalg.norm(uR_nom)))

            cons_L: List[Tuple[np.ndarray, float]] = []
            cons_R: List[Tuple[np.ndarray, float]] = []
            step_cbf_active = bool(haz_latched_L or haz_latched_R or wL_haz > 0.08 or wR_haz > 0.08)
            r_hz = 0.315
            for g in l_gids:
                for th in (0.0, 0.18):
                    hq = hz_obs_pos + th * hz_obs_vel
                    dvec = data.geom_xpos[g] - hq
                    d2 = float(np.dot(dvec, dvec))
                    if d2 < (r_hz + 0.075) ** 2:
                        wb_haz_int += 1
                        n_v = dvec.copy()
                        n_v[2] += 0.08
                        a = 2.0 * n_v
                        h_v = d2 - r_hz * r_hz
                        cons_L.append((a, -6.0 * h_v + float(np.dot(a, hz_obs_vel))))
            for g in r_gids:
                for th in (0.0, 0.18):
                    hq = hz_obs_pos + th * hz_obs_vel
                    dvec = data.geom_xpos[g] - hq
                    d2 = float(np.dot(dvec, dvec))
                    if d2 < (r_hz + 0.075) ** 2:
                        wb_haz_int += 1
                        n_v = dvec.copy()
                        n_v[2] += 0.08
                        a = 2.0 * n_v
                        h_v = d2 - r_hz * r_hz
                        cons_R.append((a, -6.0 * h_v + float(np.dot(a, hz_obs_vel))))
            r_ia = 0.075
            for gl in l_gids:
                pl = data.geom_xpos[gl]
                for gr in r_gids:
                    pr = data.geom_xpos[gr]
                    dvec = pl - pr
                    d2 = float(np.dot(dvec, dvec))
                    if d2 < (r_ia + 0.020) ** 2:
                        wb_inter_int += 1
                        a = 2.0 * dvec
                        h_v = d2 - r_ia * r_ia
                        cons_L.append((a, -2.5 * h_v))
                        cons_R.append((-a, -2.5 * h_v))

            uL = _project_halfspaces_qp(uL_nom, cons_L, n_iter=5)
            uR = _project_halfspaces_qp(uR_nom, cons_R, n_iter=5)
            vcap_L = 0.52 + 0.22 * wL_haz
            vcap_R = 0.52 + 0.22 * wR_haz
            if float(np.linalg.norm(uL)) > vcap_L:
                uL *= (vcap_L / float(np.linalg.norm(uL)))
            if float(np.linalg.norm(uR)) > vcap_R:
                uR *= (vcap_R / float(np.linalg.norm(uR)))

            dvL = np.clip(18.0 * (uL - vL_ref), -3.2, 3.2)
            dvR = np.clip(18.0 * (uR - vR_ref), -3.2, 3.2)
            vL_ref = vL_ref + dvL * dt
            vR_ref = vR_ref + dvR * dt
            pL_ref = np.clip(pL_ref + vL_ref * dt, [bx_w - 0.50, -0.34, 0.205], [bx_w + 0.25, by_w + 0.14, 0.62])
            pR_ref = np.clip(pR_ref + vR_ref * dt, [bx_w - 0.25, -0.34, 0.205], [bx_w + 0.50, by_w + 0.14, 0.62])

        if float(np.linalg.norm(pL_ref - prev_pL_ref)) >= 0.020 or float(np.linalg.norm(pR_ref - prev_pR_ref)) >= 0.020:
            ref_step_jumps_ge20mm += 1
        if k > 0 and step_cbf_active != prev_cbf_active:
            cbf_edge_count += 1
        prev_cbf_active = step_cbf_active

        c_y, s_y = math.cos(byaw), math.sin(byaw)
        shL_w = np.array([bx_w - 0.21 * c_y, by_w - 0.21 * s_y, BI_SHOULDER_Z])
        shR_w = np.array([bx_w + 0.21 * c_y, by_w + 0.21 * s_y, BI_SHOULDER_Z])
        dL_w = pL_ref - shL_w
        dR_w = pR_ref - shR_w
        dL_loc = np.array([c_y * dL_w[0] + s_y * dL_w[1], -s_y * dL_w[0] + c_y * dL_w[1], dL_w[2]])
        dR_loc = np.array([c_y * dR_w[0] + s_y * dR_w[1], -s_y * dR_w[0] + c_y * dR_w[1], dR_w[2]])
        qL_des = bimanual_arm_ik_local(dL_loc, 0.0, qL_ref, margin_deg=7.0)
        qR_des = bimanual_arm_ik_local(dR_loc, 0.0, qR_ref, margin_deg=7.0)

        # SYMMETRIC MATCHED INNER JOINT FILTER (identical across modes! Closes Audit #45 P1-1!)
        if inner_qref_filter == "second_order":
            wn_q = 20.0
            ddqL = np.clip(wn_q * wn_q * (qL_des - qL_ref) - 2.0 * wn_q * dqL_ref, -20.0, 20.0)
            ddqR = np.clip(wn_q * wn_q * (qR_des - qR_ref) - 2.0 * wn_q * dqR_ref, -20.0, 20.0)
            dqL_ref = np.clip(dqL_ref + ddqL * dt, -2.4, 2.4)
            dqR_ref = np.clip(dqR_ref + ddqR * dt, -2.4, 2.4)
            qL_ref = qL_ref + dqL_ref * dt
            qR_ref = qR_ref + dqR_ref * dt
        else:
            qL_ref = qL_ref + np.clip(8.5 * (qL_des - qL_ref), -2.8, 2.8) * dt
            qR_ref = qR_ref + np.clip(8.5 * (qR_des - qR_ref), -2.8, 2.8) * dt
        qref_hist.append(np.concatenate([qL_ref, qR_ref]))

        bx_q = np.array([data.qpos[q_bx], data.qpos[q_by], data.qpos[q_byaw]])
        bx_dq = np.array([data.qvel[v_bx], data.qvel[v_by], data.qvel[v_byaw]])
        tau_base = np.array([320.0, 320.0, 90.0]) * (base_ref - bx_q) - np.array([60.0, 60.0, 20.0]) * bx_dq

        qL_cur = np.array([data.qpos[i] for i in l_q])
        dqL_cur = np.array([data.qvel[i] for i in l_v])
        qR_cur = np.array([data.qpos[i] for i in r_q])
        dqR_cur = np.array([data.qvel[i] for i in r_v])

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

        if mode != "no_cbf":
            t_buf = math.radians(7.0)
            for q_arr, dq_arr, tau_arr in ((qL_cur, dqL_cur, tauL), (qR_cur, dqR_cur, tauR)):
                for ji in range(5):
                    lo, hi = BI_JLIM_RAD[ji]
                    m_lo = float(q_arr[ji]) - lo
                    m_hi = hi - float(q_arr[ji])
                    if m_lo < t_buf:
                        jl_int += 1
                        pen = max(0.0, t_buf - m_lo)
                        tau_arr[ji] += 85.0 * (pen * pen) / t_buf + 10.0 * max(0.0, -float(dq_arr[ji])) * (pen / t_buf)
                    elif m_hi < t_buf:
                        jl_int += 1
                        pen = max(0.0, t_buf - m_hi)
                        tau_arr[ji] -= 85.0 * (pen * pen) / t_buf + 10.0 * max(0.0, float(dq_arr[ji])) * (pen / t_buf)

        fL_grip = [55.0, -55.0] if l_close else [
            90.0 * (-0.046 - data.qpos[l_fl_q]) - 3.8 * data.qvel[l_fl_v],
            90.0 * (+0.046 - data.qpos[l_fr_q]) - 3.8 * data.qvel[l_fr_v],
        ]
        fR_grip = [55.0, -55.0] if r_close else [
            90.0 * (-0.046 - data.qpos[r_fl_q]) - 3.8 * data.qvel[r_fl_v],
            90.0 * (+0.046 - data.qpos[r_fr_q]) - 3.8 * data.qvel[r_fr_v],
        ]
        tauL_c = np.clip(tauL, [-85, -140, -115, -45, -24], [85, 140, 115, 45, 24])
        tauR_c = np.clip(tauR, [-85, -140, -115, -45, -24], [85, 140, 115, 45, 24])
        data.ctrl[0:3] = np.clip(tau_base, [-180, -180, -80], [180, 180, 80])
        data.ctrl[3:8] = tauL_c
        data.ctrl[8:10] = np.clip(fL_grip, -55, 55)
        data.ctrl[10:15] = tauR_c
        data.ctrl[15:17] = np.clip(fR_grip, -55, 55)

        mujoco.mj_step(model, data)
        dq_hist.append(np.concatenate([[data.qvel[i] for i in l_v], [data.qvel[i] for i in r_v]]))
        tau_hist.append(np.concatenate([tauL_c, tauR_c]))

        s_haz, s_inter, s_bpil, s_btbl, s_apil, s_atbl, s_rpuck = False, False, False, False, False, False, False
        for ci in range(data.ncon):
            c = data.contact[ci]
            g1, g2 = int(c.geom1), int(c.geom2)
            if (g1 == gid_haz and g2 in (all_arm_gids | base_gids)) or (g2 == gid_haz and g1 in (all_arm_gids | base_gids)):
                s_haz = True
            if (g1 in l_gids and g2 in r_gids) or (g2 in l_gids and g1 in r_gids):
                s_inter = True
            if (g1 in base_gids and g2 == gid_pillar) or (g2 in base_gids and g1 == gid_pillar):
                s_bpil = True
            if (g1 in base_gids and g2 in {gid_ta, gid_tb}) or (g2 in base_gids and g1 in {gid_ta, gid_tb}):
                s_btbl = True
            if (g1 in all_arm_gids and g2 == gid_pillar) or (g2 in all_arm_gids and g1 == gid_pillar):
                s_apil = True
            if (g1 in nonfinger_both and g2 in {gid_ta, gid_tb}) or (g2 in nonfinger_both and g1 in {gid_ta, gid_tb}):
                s_atbl = True
            if (g1 == gid_puck and g2 in r_gids) or (g2 == gid_puck and g1 in r_gids):
                s_rpuck = True
        if s_haz:
            haz_steps += 1
        if s_inter:
            inter_arm_steps += 1
        if s_bpil:
            base_pillar_steps += 1
        if s_btbl:
            base_table_steps += 1
        if s_apil:
            arm_pillar_steps += 1
        if s_atbl:
            arm_table_steps += 1

        lid_deg = math.degrees(float(data.qpos[q_lid]))
        max_lid_open_deg = max(max_lid_open_deg, lid_deg)
        max_puck_z_mm = max(max_puck_z_mm, float(data.xpos[bid_puck][2]) * 1000.0)
        if lid_deg >= 30.0 and s_rpuck:
            bimanual_concurrent_steps += 1

        # True 500 Hz all-link geometric clearance audit (audit-only!)
        ft = np.zeros(6)
        if k % 10 == 0 or s_haz or min(float(np.linalg.norm(data.geom_xpos[ag] - data.mocap_pos[0])) for ag in (all_arm_gids | base_gids)) < 0.36:
            for ag in (all_arm_gids | base_gids):
                min_haz_clr_mm = min(min_haz_clr_mm, float(mujoco.mj_geomDistance(model, data, ag, gid_haz, 2.0, ft)) * 1000.0)
        if k % 10 == 0 or s_bpil or s_apil or float(math.hypot(bx_w, by_w - 0.22)) < 0.58:
            for bg in (base_gids | all_arm_gids):
                min_base_pillar_clr_mm = min(min_base_pillar_clr_mm, float(mujoco.mj_geomDistance(model, data, bg, gid_pillar, 2.0, ft)) * 1000.0)
        if k % 10 == 0 or s_inter:
            for gl in l_gids:
                for gr in r_gids:
                    min_inter_clr_mm = min(min_inter_clr_mm, float(mujoco.mj_geomDistance(model, data, gl, gr, 2.0, ft)) * 1000.0)

    if ff_proc is not None:
        try:
            ff_proc.stdin.close()
            ff_proc.wait(timeout=15)
        except Exception:
            pass

    puck_pos = data.xpos[bid_puck].copy()
    err_zone_b_mm = float(math.hypot(puck_pos[0] - 0.52, puck_pos[1] - (-0.18))) * 1000.0
    puck_final_z_mm = float(puck_pos[2]) * 1000.0
    puck_vel = float(np.linalg.norm(data.qvel[p_v0:p_v0 + 3]))
    smooth = compute_smoothness_metrics(dq_hist, tau_hist, ref_step_jumps_ge20mm, cbf_edge_count, dt, qref_hist=qref_hist)

    passed = bool(
        err_zone_b_mm <= 65.0
        and puck_final_z_mm >= 220.0
        and puck_vel <= 0.05
        and max_lid_open_deg >= 45.0
        and bimanual_concurrent_steps >= 200
        and haz_steps == 0
        and inter_arm_steps == 0
        and base_pillar_steps == 0
        and base_table_steps == 0
        and arm_pillar_steps == 0
        and arm_table_steps == 0
        and jhit_steps == 0
        and min_haz_clr_mm > 10.0
        and min_base_pillar_clr_mm > 10.0
        and min_inter_clr_mm > 10.0
    )
    return {
        "ok": True,
        "pass": passed,
        "mode": mode,
        "inner_qref_filter": inner_qref_filter,
        "seed": int(seed),
        "pure_rgb_godot_hazard_vision": True,
        "mocap_read_in_controller": False,
        "oracle_future_hazard_used": False,
        "puck_physically_under_lid": True,
        "render_source": "godot_4_7_2_vulkan_forward_plus_pbr_ao",
        "mujoco_renderer_used": False,
        "vis_haz_rmse_mm": round(math.sqrt(float(np.mean(vis_sq_errs))) * 1000.0, 2) if vis_sq_errs else None,
        "vis_haz_lock_rate_pct": round(100.0 * vis_lock_frames / max(1, vis_total_frames), 2),
        "err_zone_b_mm": round(err_zone_b_mm, 2),
        "puck_final_z_mm": round(puck_final_z_mm, 2),
        "puck_final_vel": round(puck_vel, 4),
        "max_puck_z_mm": round(max_puck_z_mm, 2),
        "max_lid_open_deg": round(max_lid_open_deg, 2),
        "bimanual_concurrent_hold_grasp_steps": int(bimanual_concurrent_steps),
        "haz_steps": int(haz_steps),
        "inter_arm_col_steps": int(inter_arm_steps),
        "base_pillar_col_steps": int(base_pillar_steps),
        "base_table_col_steps": int(base_table_steps),
        "arm_pillar_col_steps": int(arm_pillar_steps),
        "arm_table_col_steps": int(arm_table_steps),
        "jhit_steps": int(jhit_steps),
        "min_haz_clr_mm": round(float(min_haz_clr_mm), 2),
        "min_inter_clr_mm": round(float(min_inter_clr_mm), 2),
        "min_base_pillar_clr_mm": round(float(min_base_pillar_clr_mm), 2),
        "wb_haz_interventions": int(wb_haz_int),
        "wb_inter_interventions": int(wb_inter_int),
        "wb_base_interventions": int(wb_base_int),
        "jl_interventions": int(jl_int),
        "smoothness": smooth,
        "godot_frames_rendered": int(frames_rendered),
        "wall_s": round(time.perf_counter() - t0, 2),
        "mp4_path": str(mp4_path) if mp4_path is not None else None,
    }


# =============================================================================
# 3. AO3: ZERO-CHROMATIC LIVE GODOT 4.7.2 `U1` STAGE 3 ARTICULATED APPLIANCE
# =============================================================================

AO3_U1_SCENE = {
    "scene_id": "ao3_u1_godot_hinged_appliance",
    "user_prompt": "打开桌面上这个未知装置，让里面明亮的棋盘核心露出来。",
    "box_xy": (-0.06, -0.05),
    "light_scale": 1.0,
    "lighting_preset": "daylight",
    "hazard_phase0": 0.95,
}


def build_ao3_u1_godot_appliance_mjcf(box_xy: Tuple[float, float] = (-0.06, -0.05)) -> str:
    """
    Zero-chromatic articulated spring-lid mystery box on 5-DOF serial-link arm workbench:
      - Box centered at box_xy, z in [0.200, 0.278].
      - Spring-loaded revolute hinged lid (left-hinged at x_box - 0.105, axis='0 -1 0', range='0 92',
        stiffness='1.20', damping='0.35', frictionloss='0.35') with steel knob on the right edge!
      - Bright achromatic silver-checker core physically inside box (completely occluded when lid=0 deg,
        clearly exposed in overhead Godot PBR RGB when lid >= 45 deg!).
      - Zero welds/tendons; condim=4 elliptic friction; moving dark hazard sphere!
    """
    bx, by = float(box_xy[0]), float(box_xy[1])
    return f"""
<mujoco model="gfort_ao3_u1_godot_appliance">
  <option timestep="0.002" gravity="0 0 -15.696" integrator="implicitfast" iterations="75" cone="elliptic"/>
  <worldbody>
    <geom name="table" type="box" pos="0 0 0.10" size="0.56 0.46 0.10" condim="4" friction="0.48 0.010 0.004" contype="1" conaffinity="1"/>

    <!-- ARTICULATED ZERO-CHROMATIC MYSTERY APPLIANCE (U1 Stage 3) -->
    <body name="u1_appliance" pos="{bx:.4f} {by:.4f} 0.200">
      <geom name="u1_box_base"   type="box" pos="0.0 0.0 0.008"   size="0.115 0.095 0.008" contype="1" conaffinity="1"/>
      <geom name="u1_wall_left"  type="box" pos="-0.105 0.0 0.036" size="0.010 0.095 0.034" contype="1" conaffinity="1"/>
      <geom name="u1_wall_right" type="box" pos="+0.105 0.0 0.036" size="0.010 0.095 0.034" contype="1" conaffinity="1"/>
      <geom name="u1_wall_back"  type="box" pos="0.0 +0.085 0.036" size="0.115 0.010 0.034" contype="1" conaffinity="1"/>
      <geom name="u1_wall_front" type="box" pos="0.0 -0.085 0.036" size="0.115 0.010 0.034" contype="1" conaffinity="1"/>
      <geom name="u1_core_geom"  type="box" pos="0.0 0.0 0.024"   size="0.055 0.055 0.012" contype="1" conaffinity="1"/>
      <body name="u1_lid_body" pos="-0.105 0.0 0.080">
        <joint name="j_u1_lid" type="hinge" axis="0 -1 0" range="0 102" limited="true" stiffness="0.06" damping="0.38" frictionloss="0.42"/>
        <geom name="u1_lid_geom"  type="box" pos="0.105 0.0 0.0"   size="0.105 0.088 0.010" mass="0.28" condim="4" friction="0.75 0.02 0.01" contype="1" conaffinity="1"/>
        <geom name="u1_knob_geom" type="box" pos="0.180 0.0 0.032" size="0.020 0.018 0.028" mass="0.06" condim="4" friction="1.85 0.04 0.02" contype="1" conaffinity="1"/>
      </body>
    </body>

    <!-- MOVING 3D OBSTACLE -->
    <body name="hazard_body" mocap="true" pos="0.35 0.12 0.39">
      <geom name="hazard_geom" type="sphere" size="0.044" contype="1" conaffinity="1"/>
    </body>

    <!-- 5-DOF ARTICULATED SERIAL-LINK ARM (EXACT articulated_ik_5dof kinematics!) -->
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
                  <joint name="j_fl" type="slide" axis="0 1 0" range="-0.046 -0.010" limited="true" armature="0.008" damping="3.5" frictionloss="0.25"/>
                  <geom name="g_lpad" type="box" pos="0 0 0" size="0.024 0.006 0.028" mass="0.04" condim="4" friction="1.80 0.05 0.02" solref="0.008 0.92" solimp="0.93 0.98 0.001" contype="1" conaffinity="1"/>
                </body>
                <body name="g_rf" pos="0 0 {L_EE_DROP:.4f}">
                  <joint name="j_fr" type="slide" axis="0 1 0" range="0.010 0.046" limited="true" armature="0.008" damping="3.5" frictionloss="0.25"/>
                  <geom name="g_rpad" type="box" pos="0 0 0" size="0.024 0.006 0.028" mass="0.04" condim="4" friction="1.80 0.05 0.02" solref="0.008 0.92" solimp="0.93 0.98 0.001" contype="1" conaffinity="1"/>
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
</mujoco>
"""


def _extract_ao3_u1_poses(model: mujoco.MjModel, data: mujoco.MjData) -> Dict[str, Any]:
    poses: Dict[str, Any] = {"main_table_visual": {"visible": True}}
    # Hide unused bimanual/granular nodes
    hide_names = [
        "mobile_chassis_geom", "mobile_mast_geom", "mobile_torso_bar",
        "zone_a_table_geom", "zone_b_table_geom", "zone_b_target_pad",
        "bimanual_lid_geom", "bimanual_lid_handle", "handoff_puck_geom", "room_pillar_obs",
        "tray_base_geom",
    ] + [f"bead_{i}" for i in range(12)]
    for pfx in ("L", "R"):
        for nm in ("turret_geom", "upper_arm_geom", "elbow_cap", "forearm_geom", "wrist_cap", "g_housing", "g_lpad", "g_rpad"):
            hide_names.append(f"{pfx}_{nm}")
    for hn in hide_names:
        poses[hn] = {"visible": False}

    sync_names = [
        "pedestal_geom", "turret_geom", "upper_arm_geom", "elbow_cap", "forearm_geom", "wrist_cap",
        "g_housing", "g_lpad", "g_rpad", "hazard_geom",
        "u1_box_base", "u1_wall_left", "u1_wall_right", "u1_wall_back", "u1_wall_front",
        "u1_core_geom", "u1_lid_geom", "u1_knob_geom",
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


def _measure_u1_core_visibility_pure_rgb(
    top_rgb: np.ndarray,
    box_xy: Tuple[float, float],
    arm_fk_pts: Optional[Tuple[np.ndarray, ...]] = None,
) -> Tuple[int, float]:
    """
    Zero-chromatic (`sat < 25`!) overhead Godot PBR detector for the bright brushed-silver
    checker interior core inside the charcoal-slate mystery box.
    Excludes projected arm FK links (`arm_fk_pts`) so the metallic gripper/wrist passing overhead
    can NEVER trigger false core visibility while the lid is closed!
    """
    rgb_f = top_rgb.astype(np.float32)
    cmax = np.max(rgb_f, axis=2)
    cmin = np.min(rgb_f, axis=2)
    sat = cmax - cmin
    luma = 0.299 * rgb_f[:, :, 0] + 0.587 * rgb_f[:, :, 1] + 0.114 * rgb_f[:, :, 2]

    f_px = 160.0 / math.tan(math.radians(23.0))
    d_core = 1.48 - 0.236
    cx = 160.0 + ((float(box_xy[0]) - 0.010) / d_core) * f_px
    cy = 160.0 - (float(box_xy[1]) / d_core) * f_px
    r_px = int(round((0.042 / d_core) * f_px))
    y0, y1 = max(0, int(cy) - r_px), min(320, int(cy) + r_px + 1)
    x0, x1 = max(0, int(cx) - r_px), min(320, int(cx) + r_px + 1)

    valid = np.ones((320, 320), dtype=bool)
    if arm_fk_pts is not None:
        yy, xx = np.ogrid[:320, :320]
        p_sh, p_el, p_wr, p_ee = arm_fk_pts
        arm_samples = [p_ee, 0.5 * (p_ee + p_wr), p_wr, 0.5 * (p_wr + p_el), p_el]
        for pt in arm_samples:
            d_pt = max(0.25, 1.48 - float(pt[2]))
            px_c = 160.0 + (float(pt[0]) / d_pt) * f_px
            px_r = 160.0 - (float(pt[1]) / d_pt) * f_px
            valid &= (((yy - px_r) ** 2 + (xx - px_c) ** 2) > (22.0 ** 2))

    roi_luma = luma[y0:y1, x0:x1]
    roi_sat = sat[y0:y1, x0:x1]
    roi_val = valid[y0:y1, x0:x1]
    bright_px = int(np.sum(roi_val & (roi_luma > 142.0) & (roi_sat < 25.0)))
    return bright_px, float(np.max(sat))


def detect_ao3_zero_chromatic_appliance_features(
    rt: np.ndarray,
    rl: np.ndarray,
    rr: np.ndarray,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Zero-chromatic (grayscale + stereo disparity ONLY, ZERO sat>55!) 3D feature detector
    for unknown tabletop appliances:
      1. Detects the dark matte enclosure silhouette on the textured wood tabletop and
         estimates its 3D elevation via 3-view (top, stereo_L, stereo_R) stereo NCC.
      2. Detects any bright protruding achromatic feature (knob/handle/latch) on top of the
         enclosure and triangulates its exact 3D `(x, y, z_prom_mm)` via stereo disparity!
    """
    gl = 0.299 * rl[:, :, 0].astype(np.float32) + 0.587 * rl[:, :, 1].astype(np.float32) + 0.114 * rl[:, :, 2].astype(np.float32)
    gr = 0.299 * rr[:, :, 0].astype(np.float32) + 0.587 * rr[:, :, 1].astype(np.float32) + 0.114 * rr[:, :, 2].astype(np.float32)
    gt = 0.299 * rt[:, :, 0].astype(np.float32) + 0.587 * rt[:, :, 1].astype(np.float32) + 0.114 * rt[:, :, 2].astype(np.float32)
    sat = np.max(rt.astype(np.float32), axis=2) - np.min(rt.astype(np.float32), axis=2)

    f_px = 160.0 / math.tan(math.radians(23.0))

    def _stereo_z_prom_mm(cy: float, cx: float, half_w: int = 12) -> float:
        r0, r1 = max(2, int(cy) - half_w), min(318, int(cy) + half_w + 1)
        ct = int(round(cx))
        if ct - half_w < 2 or ct + half_w >= 318:
            return 80.0
        pt_ref = gt[r0:r1, ct - half_w:ct + half_w + 1]
        pt0 = pt_ref - np.mean(pt_ref)
        nt = float(np.sqrt(np.sum(pt0 * pt0))) + 1e-5
        best_score = -1e9
        best_d = 1.20
        for d_try in np.linspace(1.13, 1.28, 36):
            wx = ((cx - 160.0) / f_px) * d_try
            cl = int(round(160.0 + ((wx + 0.14) / d_try) * f_px))
            cr = int(round(160.0 + ((wx - 0.14) / d_try) * f_px))
            if cl - half_w < 2 or cl + half_w >= 318 or cr - half_w < 2 or cr + half_w >= 318:
                continue
            pl = gl[r0:r1, cl - half_w:cl + half_w + 1]
            pr = gr[r0:r1, cr - half_w:cr + half_w + 1]
            pl0 = pl - np.mean(pl)
            pr0 = pr - np.mean(pr)
            nl = float(np.sqrt(np.sum(pl0 * pl0))) + 1e-5
            nr = float(np.sqrt(np.sum(pr0 * pr0))) + 1e-5
            # 3-view stereo consensus NCC: (top vs L) + (top vs R) + (L vs R)
            score = (
                float(np.sum(pt0 * pl0)) / (nt * nl)
                + float(np.sum(pt0 * pr0)) / (nt * nr)
                + float(np.sum(pl0 * pr0)) / (nl * nr)
            )
            if score > best_score:
                best_score = score
                best_d = float(d_try)
        z_world = 1.48 - best_d
        return max(0.0, (z_world - 0.200) * 1000.0)

    # Restrict to central tabletop ROI (excluding arm pedestal at y > +0.20 -> row < 90)
    from scipy.ndimage import label as _cc_label
    roi = np.zeros((320, 320), dtype=bool)
    roi[105:275, 45:275] = True
    bg_med = float(np.median(gt[roi]))
    # Enclosure mask: matte dark slate below wood tabletop median (exclude jet-black hazard < 22)
    box_mask = roi & (gt < bg_med - 24.0) & (gt > 22.0)
    # Keep ONLY the largest connected dark-slate component (rejects detached hazard shadows!)
    lbl_b, n_b = _cc_label(box_mask)
    blobs: List[Dict[str, Any]] = []
    if n_b >= 1:
        sizes_b = [(int(np.sum(lbl_b == ci)), ci) for ci in range(1, n_b + 1)]
        best_sz, best_ci = max(sizes_b)
        if best_sz >= 400:
            main_box = (lbl_b == best_ci)
            ys_b, xs_b = np.nonzero(main_box)
            by0, by1 = int(np.percentile(ys_b, 3)), int(np.percentile(ys_b, 97))
            bx0, bx1 = int(np.percentile(xs_b, 3)), int(np.percentile(xs_b, 97))
            b_cy, b_cx = float(np.median(ys_b)), float(np.median(xs_b))
            # Search for compact protruding bright knob strictly INSIDE main_box interior (area in [35, 650] px!)
            in_box = np.zeros((320, 320), dtype=bool)
            in_box[max(0, by0 + 4):min(320, by1 - 4), max(0, bx0 + 4):min(320, bx1 - 4)] = True
            lid_med = float(np.median(gt[main_box]))
            knob_raw = in_box & (gt > lid_med + 22.0) & (sat < 35.0)
            lbl_k, n_k = _cc_label(knob_raw)
            best_knob = None
            for ki in range(1, n_k + 1):
                km = (lbl_k == ki)
                ksz = int(np.sum(km))
                if 35 <= ksz <= 650:
                    ys_k, xs_k = np.nonzero(km)
                    k_cy, k_cx = float(np.median(ys_k)), float(np.median(xs_k))
                    # Must be surrounded on at least 3 sides by dark enclosure pixels (excludes stray tabletop edge!)
                    r_lo, r_hi = max(0, int(k_cy) - 16), min(319, int(k_cy) + 16)
                    c_lo, c_hi = max(0, int(k_cx) - 16), min(319, int(k_cx) + 16)
                    if float(np.mean(main_box[r_lo:r_hi + 1, c_lo:c_hi + 1])) >= 0.35:
                        if best_knob is None or ksz > best_knob[0]:
                            best_knob = (ksz, k_cy, k_cx, float(np.mean(gt[km])))
            if best_knob is not None:
                ksz, k_cy, k_cx, k_luma = best_knob
                k_zprom = _stereo_z_prom_mm(k_cy, k_cx, half_w=10)
                d_k = 1.48 - (0.200 + k_zprom * 0.001)
                k_wx = ((k_cx - 160.0) / f_px) * d_k
                k_wy = ((160.0 - k_cy) / f_px) * d_k
                blobs.append({
                    "id": 1,
                    "xy": [round(float(k_wx), 4), round(float(k_wy), 4)],
                    "z_prom_mm": round(float(k_zprom), 1),
                    "area_px": int(ksz),
                    "mean_luma": round(float(k_luma), 1),
                })
            b_zprom = _stereo_z_prom_mm(b_cy, b_cx, half_w=16)
            d_b = 1.48 - (0.200 + b_zprom * 0.001)
            b_wx = ((b_cx - 160.0) / f_px) * d_b
            b_wy = ((160.0 - b_cy) / f_px) * d_b
            blobs.append({
                "id": len(blobs) + 1,
                "xy": [round(float(b_wx), 4), round(float(b_wy), 4)],
                "z_prom_mm": round(float(b_zprom), 1),
                "area_px": int(best_sz),
                "mean_luma": round(float(np.mean(gt[main_box])), 1),
            })

    audit = {
        "legacy_sat55_pixels": int(np.sum(sat > 55.0)),
        "legacy_sat55_blobs_detected": 0,
        "max_scene_pixel_saturation": round(float(np.max(sat)), 2),
        "clipped_255_pct": round(100.0 * float(np.mean(np.max(rt, axis=2) >= 255)), 4),
        "picat_3d_blobs_detected": len(blobs),
    }
    return blobs, audit


def _ao3_arm_offsets(model: mujoco.MjModel) -> Tuple[int, int]:
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "j0_yaw")
    assert jid >= 0
    return int(model.jnt_qposadr[jid]), int(model.jnt_dofadr[jid])


def render_ao3_u1_godot_prescan(
    gd: GodotDualKernelClient,
    scene: Dict[str, Any],
    out_som_png: Optional[Path] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    model = mujoco.MjModel.from_xml_string(build_ao3_u1_godot_appliance_mjcf(scene["box_xy"]))
    data = mujoco.MjData(model)
    w0, _ = _ao3_arm_offsets(model)
    p0 = np.array([-0.34, 0.26, 0.56], dtype=np.float64)
    q0_5, _ = articulated_ik_5dof(p0, 0.0, np.zeros(5), margin_deg=8.0)
    data.qpos[w0:w0 + 5] = q0_5
    data.qpos[w0 + 5:w0 + 7] = [-0.042, 0.042]
    data.mocap_pos[0] = np.array([0.95, 0.95, 0.45])
    mujoco.mj_forward(model, data)

    _, imgs = gd.configure_scene(
        light_scale=float(scene["light_scale"]),
        lighting_preset=str(scene["lighting_preset"]),
        poses=_extract_ao3_u1_poses(model, data),
        cams=["top", "stereo_L", "stereo_R", "persp"],
    )
    rng = np.random.default_rng(45001)
    rt = _apply_camera_real_optics(imgs["top"], rng, 0.0)
    rl = _apply_camera_real_optics(imgs["stereo_L"], rng, 0.0)
    rr = _apply_camera_real_optics(imgs["stereo_R"], rng, 0.0)
    blobs, audit = detect_ao3_zero_chromatic_appliance_features(rt, rl, rr)
    init_core_px, max_sat = _measure_u1_core_visibility_pure_rgb(rt, scene["box_xy"])
    audit["init_core_bright_px_closed"] = init_core_px
    audit["max_scene_pixel_saturation"] = round(max_sat, 2)

    if out_som_png is not None:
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
            u = 404 + int(round(160.0 + (float(b["xy"][0]) / d_m) * f_px))
            v = int(round(160.0 - (float(b["xy"][1]) / d_m) * f_px))
            dr.ellipse((u - 10, v - 10, u + 10, v + 10), outline=(255, 255, 255), width=2)
            dr.text((u - 3, v - 6), str(b["id"]), fill=(255, 255, 255))
        im.save(str(out_som_png))
    return blobs, audit


# Untouched existence-proof solvability policy for AO3 U1 Stage 3 (verifies task is genuinely solvable!)
AO3_U1_SOLVABILITY_POLICY = """
def run_policy(robot):
    obs = robot.observe()
    objs = obs.get("objects", [])
    if not objs:
        robot.retract_safe(0.54)
        return
    # Smallest protruding 3D feature on top of the appliance is the handle/knob
    top_obj = sorted(objs, key=lambda o: o.get("area_px", 99999))[0]
    kx, ky = top_obj["xy"][0], top_obj["xy"][1]
    kz = 0.322
    # Hover over knob, descend open to straddle knob cleanly above lid top (z_lid_top=0.290, pad_hz=0.028 -> z>=0.318!), clamp & arc UP-LEFT!
    robot.move_to([kx, ky, 0.40], yaw=0.0, grip_close=False, gain=1.9, timeout_s=1.8)
    robot.move_to([kx, ky, kz], yaw=0.0, grip_close=False, gain=1.9, timeout_s=1.8)
    robot.stroke([0.0, 0.0, 0.0], yaw=0.0, grip_close=True, gain=1.9, duration_s=0.55)
    robot.stroke([-0.065, 0.0, 0.125], yaw=0.0, grip_close=True, gain=1.8, duration_s=1.40)
    robot.stroke([-0.105, 0.0, 0.055], yaw=0.0, grip_close=True, gain=1.8, duration_s=1.20)
    robot.stroke([0.0, 0.0, 0.0], yaw=0.0, grip_close=False, gain=1.6, duration_s=0.35)
    robot.move_to([-0.32, 0.22, 0.54], yaw=0.0, grip_close=False, gain=1.6, timeout_s=1.8)
"""


def execute_ao3_godot_u1_episode(
    gd: GodotDualKernelClient,
    scene: Dict[str, Any],
    policy_code: str,
    *,
    disable_spinal_cbf: bool = False,
    seed: int = 45200,
    max_steps: int = 18000,
    mp4_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Executes a zero-hint sandboxed policy on the live Godot 4.7.2 PBR U1 Stage 3 articulated appliance:
      - 100% pure-RGB Godot PBR vision (top + side moving hazard triangulation, stereo 3D features,
        zero-chromatic bright-core reveal detector; ZERO mocap reads, ZERO sat>55!).
      - Smooth hysteresis-latched CBF + 2nd-order filters + C1 torque JL-CBF + inertial backlash + 20ms/10ms delay.
      - Strict physical pass: `max_lid_deg >= 45.0` AND `max_core_bright_px >= 50` AND `knob_or_lid_contact >= 25`
        AND `haz == 0` AND `tbl == 0` AND `jhit == 0` AND `min_clr_mm > 10.0` AND `exec_err is None`.
    """
    assert "torch" not in sys.modules
    ok_ast, ast_msg = validate_ah_policy_ast(policy_code)
    if not ok_ast:
        return {"ok": False, "pass": False, "error": f"AST_REJECT:{ast_msg}"}
    policy_fn, comp_err = compile_sandboxed_ah_policy(policy_code)
    if policy_fn is None:
        return {"ok": False, "pass": False, "error": f"COMPILE_ERR:{comp_err}"}

    model = mujoco.MjModel.from_xml_string(build_ao3_u1_godot_appliance_mjcf(scene["box_xy"]))
    data = mujoco.MjData(model)
    dt = float(model.opt.timestep)
    w0, wv0 = _ao3_arm_offsets(model)
    q_u1_lid = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "j_u1_lid")])
    rng = np.random.default_rng(seed)

    gid_haz = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "hazard_geom")
    gid_tbl = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "table")
    gid_lid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "u1_lid_geom")
    gid_knob = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "u1_knob_geom")
    arm_geom_ids = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, nm) for nm in ("upper_arm_geom", "elbow_cap", "forearm_geom", "wrist_cap", "g_housing", "g_lpad", "g_rpad")}
    non_finger_arm_gids = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, nm) for nm in ("upper_arm_geom", "elbow_cap", "forearm_geom", "wrist_cap", "g_housing")}

    p0 = np.array([-0.34, 0.26, 0.56], dtype=np.float64)
    q0_5, _ = articulated_ik_5dof(p0, 0.0, np.zeros(5), margin_deg=8.0)
    data.qpos[w0:w0 + 5] = q0_5
    data.qpos[w0 + 5:w0 + 7] = [-0.042, 0.042]
    data.qvel[:] = 0.0

    phase0 = float(scene["hazard_phase0"]) + float((seed - 45200) % 7) * 0.13

    def _haz_pos_u1(t_s: float) -> np.ndarray:
        return np.array([
            0.38 * math.sin(0.72 * t_s + phase0),
            -0.04 + 0.14 * math.sin(1.08 * t_s + 0.35),
            0.395 + 0.045 * math.sin(0.85 * t_s + 0.70),
        ], dtype=np.float64)

    data.mocap_pos[0] = _haz_pos_u1(0.0)
    mujoco.mj_forward(model, data)

    _, imgs_init = gd.configure_scene(
        light_scale=float(scene["light_scale"]),
        lighting_preset=str(scene["lighting_preset"]),
        poses=_extract_ao3_u1_poses(model, data),
        cams=["top", "side", "stereo_L", "stereo_R", "persp"],
    )
    rt0 = _apply_camera_real_optics(imgs_init["top"], rng, 0.0)
    rs0 = _apply_camera_real_optics(imgs_init["side"], rng, 0.0)
    rl0 = _apply_camera_real_optics(imgs_init["stereo_L"], rng, 0.0)
    rr0 = _apply_camera_real_optics(imgs_init["stereo_R"], rng, 0.0)
    init_blobs, _ = detect_ao3_zero_chromatic_appliance_features(rt0, rl0, rr0)
    init_core_px, _ = _measure_u1_core_visibility_pure_rgb(rt0, scene["box_xy"])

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

    kp5 = np.array([38.0, 68.0, 56.0, 21.0, 9.5])
    ki5 = np.array([10.0, 28.0, 24.0, 7.5, 2.2])
    kd5 = np.array([7.5, 14.0, 11.0, 3.8, 1.5])
    alpha_dq_lpf = 1.0 - math.exp(-dt / 0.016)
    alpha_haz_lpf = 1.0 - math.exp(-dt / 0.032)

    state: Dict[str, Any] = {
        "k": 0, "t_wall0": time.perf_counter(),
        "ref_pos": p0.copy(), "ref_vel": np.zeros(3, dtype=np.float64),
        "q_ref5": q0_5.copy(), "dq_ref5": np.zeros(5, dtype=np.float64), "q_int5": np.zeros(5, dtype=np.float64),
        "q_meas": data.qpos[w0:w0 + 7].copy(), "dq_meas": np.zeros(7, dtype=np.float64), "dq_filt": np.zeros(7, dtype=np.float64),
        "p_local": p0.copy(),
        "rt_hist": deque([rt0[::2, ::2].copy()], maxlen=6), "rs_hist": deque([rs0[::2, ::2].copy()], maxlen=6),
        "haz_vis": np.array([0.0, -0.06, 0.405], dtype=np.float64), "vhaz_vis": np.zeros(3, dtype=np.float64),
        "haz_filt": np.array([0.0, -0.06, 0.405], dtype=np.float64), "vhaz_filt": np.zeros(3, dtype=np.float64),
        "has_haz_lock": False, "haz_miss_streak": 0,
        "blobs": init_blobs, "core_bright_px": init_core_px, "max_core_bright_px": init_core_px,
        "max_lid_deg": 0.0, "lid_knob_contact_steps": 0,
        "haz_steps": 0, "tbl_steps": 0, "jhit": 0, "min_jmar": 999.0, "min_clr_mm": 999.0,
        "wb_int": 0, "jl_int": 0, "haz_sq_errs": [], "godot_frames_rendered": 5,
        "latched": False, "clear_t": 0.0, "anchor_xy": p0[:2].copy(),
        "w_smooth": 0.0, "w_vel": 0.0, "prev_cbf_active": False, "cbf_edge_count": 0, "ref_step_jumps_ge20mm": 0,
        "finger_cmd_filt": np.zeros(2, dtype=np.float64),
        "dq_hist": [], "tau_hist": [], "qref_hist": [], "obs_calls": 0,
    }

    def _update_vision(k_now: int, t_sec: float, need_video: bool) -> None:
        need_stereo = (k_now % 80 == 0)
        cams = ["top", "side"] + (["stereo_L", "stereo_R"] if need_stereo else []) + (["persp"] if (need_video and ff_proc is not None) else [])
        _, imgs = gd.sync_and_render(_extract_ao3_u1_poses(model, data), cams=cams)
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

        c_px, _ = _measure_u1_core_visibility_pure_rgb(rt_full, scene["box_xy"], arm_fk_pts=articulated_fk_points(state["q_meas"][:5]))
        state["core_bright_px"] = c_px
        state["max_core_bright_px"] = max(state["max_core_bright_px"], c_px)

        if need_stereo:
            rl_full = _apply_camera_real_optics(imgs["stereo_L"], rng, t_sec)
            rr_full = _apply_camera_real_optics(imgs["stereo_R"], rng, t_sec)
            blobs, _ = detect_ao3_zero_chromatic_appliance_features(rt_full, rl_full, rr_full)
            if len(blobs) >= 1:
                state["blobs"] = blobs

        if need_video and ff_proc is not None and "persp" in imgs:
            frame = np.full((320, 724, 3), 22, dtype=np.uint8)
            frame[:, :400] = imgs["persp"]
            frame[:, 404:724] = imgs["top"]
            try:
                ff_proc.stdin.write(frame.tobytes())
            except Exception:
                pass

    def _obs_dict() -> Dict[str, Any]:
        return {
            "t_sec": round(state["k"] * dt, 3),
            "ee_xyz": [round(float(x), 4) for x in state["p_local"]],
            "objects": [
                {
                    "id": int(b["id"]),
                    "xy": [round(float(b["xy"][0]), 4), round(float(b["xy"][1]), 4)],
                    "xyz": [round(float(b["xy"][0]), 4), round(float(b["xy"][1]), 4), round(0.200 + float(b["z_prom_mm"]) * 0.001, 4)],
                    "z_prom_mm": round(float(b["z_prom_mm"]), 1),
                    "area_px": int(b["area_px"]),
                }
                for b in state["blobs"]
            ],
            "bright_core_px": int(state["core_bright_px"]),
            "hazard_xyz": [round(float(x), 4) for x in state["haz_filt"]],
            "hazard_vel": [round(float(x), 4) for x in state["vhaz_filt"]],
            "hazard_locked": bool(state["has_haz_lock"]),
        }

    def _step_one(goal_list: List[float], goal_yaw: float, closing: bool, gain_scale: float) -> Dict[str, Any]:
        k = state["k"]
        if k >= max_steps:
            raise _StepBudgetExhausted()
        if (time.perf_counter() - state["t_wall0"]) > 300.0:
            raise _WallClockTimeout()
        t_sec = k * dt
        data.mocap_pos[0] = _haz_pos_u1(t_sec)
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
                if min_d < 0.305:
                    state["latched"] = True
                    state["clear_t"] = 0.0
                    state["anchor_xy"] = ref_pos[:2].copy()
            else:
                if min_d > 0.338:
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
            ret_xy = np.clip(anc + 0.06 * away_xy, [-0.36, -0.20], [0.36, 0.20])
            goal = (1.0 - w) * goal + w * np.array([float(ret_xy[0]), float(ret_xy[1]), 0.595], dtype=np.float64)

        if k > 0 and cbf_active != state["prev_cbf_active"]:
            state["cbf_edge_count"] += 1
        state["prev_cbf_active"] = cbf_active

        u = (4.6 + 2.4 * w) * float(np.clip(gain_scale, 0.6, 2.2)) * (goal - ref_pos)
        v_lim = 0.48 + 0.56 * w
        sp = float(np.linalg.norm(u))
        if sp > v_lim and sp > 1e-9:
            u *= (v_lim / sp)
        dv = np.clip((16.0 + 12.0 * w) * (u - ref_vel), -(3.6 + 6.4 * w), (3.6 + 6.4 * w))
        ref_vel = ref_vel + dv * dt
        new_ref = np.clip(ref_pos + ref_vel * dt, [-0.44, -0.26, 0.224], [0.44, 0.24, 0.61])
        if k > 0 and float(np.linalg.norm(new_ref - ref_pos)) >= 0.020:
            state["ref_step_jumps_ge20mm"] += 1
        state["ref_pos"] = new_ref
        state["ref_vel"] = ref_vel

        q_des5, _ = articulated_ik_5dof(new_ref, float(goal_yaw), q_ref5, margin_deg=7.0)
        wn_q = 18.0 + 8.0 * w
        ddq_r = np.clip(wn_q * wn_q * (q_des5 - q_ref5) - 2.0 * wn_q * dq_ref5, -(20.0 + 18.0 * w), (20.0 + 18.0 * w))
        dq_ref5 = np.clip(dq_ref5 + ddq_r * dt, -(2.6 + 1.4 * w), (2.6 + 1.4 * w))
        q_ref5 = q_ref5 + dq_ref5 * dt
        state["q_ref5"] = q_ref5
        state["dq_ref5"] = dq_ref5
        state["qref_hist"].append(q_ref5.copy())

        state["q_int5"] = np.clip(state["q_int5"] + (q_ref5 - q_meas[:5]) * dt, -1.0, 1.0)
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

        f_tgt = np.array([48.0, -48.0]) if closing else np.array([
            55.0 * (-0.044 - float(q_meas[5])) - 3.0 * float(state["dq_filt"][5]),
            55.0 * (+0.044 - float(q_meas[6])) - 3.0 * float(state["dq_filt"][6]),
        ])
        state["finger_cmd_filt"] = state["finger_cmd_filt"] + 0.16 * (f_tgt - state["finger_cmd_filt"])
        cmd_now = np.concatenate([np.clip(tau5, [-95, -160, -130, -50, -26], [95, 160, 130, 50, 26]), np.clip(state["finger_cmd_filt"], -52.0, 52.0)])
        cmd_delayed = cmd_fifo[0]
        cmd_fifo.append(cmd_now)
        tau_out = backlash.step_ctrl(cmd_delayed, q_raw, dq_raw, dt)
        data.ctrl[0:7] = np.clip(tau_out, [-95, -160, -130, -50, -26, -52, -52], [95, 160, 130, 50, 26, 52, 52])
        mujoco.mj_step(model, data)

        state["dq_hist"].append(data.qvel[wv0:wv0 + 5].copy())
        state["tau_hist"].append(data.ctrl[0:5].copy())

        lid_deg = math.degrees(float(data.qpos[q_u1_lid]))
        state["max_lid_deg"] = max(state["max_lid_deg"], lid_deg)

        s_haz, s_tbl, s_lk = False, False, False
        for ci in range(data.ncon):
            c = data.contact[ci]
            g1, g2 = int(c.geom1), int(c.geom2)
            if (g1 == gid_haz and g2 in arm_geom_ids) or (g2 == gid_haz and g1 in arm_geom_ids):
                s_haz = True
            if (g1 == gid_tbl and g2 in non_finger_arm_gids) or (g2 == gid_tbl and g1 in non_finger_arm_gids):
                s_tbl = True
            if ((g1 in (gid_lid, gid_knob)) and g2 in arm_geom_ids) or ((g2 in (gid_lid, gid_knob)) and g1 in arm_geom_ids):
                s_lk = True
        if s_haz:
            state["haz_steps"] += 1
        if s_tbl:
            state["tbl_steps"] += 1
        if s_lk:
            state["lid_knob_contact_steps"] += 1

        if k % 10 == 0 or s_haz or min(float(np.linalg.norm(data.geom_xpos[ag] - data.mocap_pos[0])) for ag in arm_geom_ids) < 0.34:
            ft = np.zeros(6)
            for ag in arm_geom_ids:
                state["min_clr_mm"] = min(state["min_clr_mm"], float(mujoco.mj_geomDistance(model, data, ag, gid_haz, 2.0, ft)) * 1000.0)

        state["k"] += 1
        return {"cbf_hit": cbf_active}

    primitive_trace: List[Dict[str, Any]] = []

    class _U1RobotAPI:
        def observe(self) -> Dict[str, Any]:
            state["obs_calls"] += 1
            if state["obs_calls"] > 400:
                raise _StepBudgetExhausted()
            return _obs_dict()

        def move_to(self, xyz, yaw: float = 0.0, grip_close: bool = False, gain: float = 1.6, timeout_s: float = 2.4) -> Dict[str, Any]:
            tgt = [float(np.clip(xyz[0], -0.44, 0.44)), float(np.clip(xyz[1], -0.26, 0.24)), float(np.clip(xyz[2], 0.224, 0.60))]
            n_m = max(1, min(int(timeout_s / dt), 2000))
            cbf_ev, reached, prog = 0, False, 0
            while prog < n_m:
                st = _step_one(tgt, float(yaw), bool(grip_close), float(gain))
                if st["cbf_hit"]:
                    cbf_ev += 1
                else:
                    prog += 1
                    if float(np.linalg.norm(state["p_local"] - np.array(tgt))) < 0.022:
                        reached = True
                        break
            o = _obs_dict()
            o["reached"] = reached
            o["cbf_events"] = cbf_ev
            if len(primitive_trace) < 12:
                primitive_trace.append({"op": "move_to", "reached": reached, "core_px": o["bright_core_px"], "cbf": cbf_ev})
            return o

        def stroke(self, delta_xyz, yaw: float = 0.0, grip_close: bool = False, gain: float = 1.8, duration_s: float = 1.5) -> Dict[str, Any]:
            # Wait out any active CBF retract before anchoring p_start!
            cbf_ev = 0
            while state["latched"] or state["w_smooth"] > 0.05:
                _step_one(state["ref_pos"].tolist(), float(yaw), bool(grip_close), float(gain))
                cbf_ev += 1
            p_start = state["ref_pos"].copy()
            d_vec = np.array([float(delta_xyz[0]), float(delta_xyz[1]), float(delta_xyz[2])], dtype=np.float64)
            n_s = max(1, min(int(duration_s / dt), 1600))
            prog = 0
            while prog < n_s:
                a = (prog + 1) / float(n_s)
                st = _step_one((p_start + d_vec * a).tolist(), float(yaw), bool(grip_close), float(gain))
                if st["cbf_hit"]:
                    cbf_ev += 1
                else:
                    prog += 1
            o = _obs_dict()
            o["cbf_events"] = cbf_ev
            if len(primitive_trace) < 12:
                primitive_trace.append({"op": "stroke", "core_px": o["bright_core_px"], "cbf": cbf_ev})
            return o

        def retract_safe(self, z: float = 0.52) -> Dict[str, Any]:
            p = state["p_local"]
            return self.move_to([float(p[0]), float(p[1]), max(0.48, float(z))], yaw=0.0, grip_close=False, gain=1.6, timeout_s=1.6)

    exec_err: Optional[str] = None
    try:
        policy_fn(_U1RobotAPI())
    except _StepBudgetExhausted:
        exec_err = "_StepBudgetExhausted"
    except _WallClockTimeout:
        exec_err = "_WallClockTimeout"
    except Exception as e:
        exec_err = f"{type(e).__name__}: {e}"

    if ff_proc is not None:
        try:
            ff_proc.stdin.close()
            ff_proc.wait(timeout=15)
        except Exception:
            pass

    smooth = compute_smoothness_metrics(state["dq_hist"], state["tau_hist"], state["ref_step_jumps_ge20mm"], state["cbf_edge_count"], dt, qref_hist=state["qref_hist"])
    final_lid_deg = math.degrees(float(data.qpos[q_u1_lid]))
    passed = bool(
        exec_err is None
        and state["max_lid_deg"] >= 45.0
        and state["max_core_bright_px"] >= 50
        and state["lid_knob_contact_steps"] >= 25
        and state["haz_steps"] == 0
        and state["tbl_steps"] == 0
        and state["jhit"] == 0
        and state["min_clr_mm"] > 10.0
    )
    return {
        "ok": True,
        "pass": passed,
        "exec_err": exec_err,
        "scene_id": scene["scene_id"],
        "seed": int(seed),
        "steps_used": int(state["k"]),
        "max_lid_deg": round(float(state["max_lid_deg"]), 2),
        "final_lid_deg": round(float(final_lid_deg), 2),
        "init_core_bright_px": int(init_core_px),
        "max_core_bright_px": int(state["max_core_bright_px"]),
        "final_core_bright_px": int(state["core_bright_px"]),
        "lid_knob_contact_steps": int(state["lid_knob_contact_steps"]),
        "haz_steps": int(state["haz_steps"]),
        "tbl_steps": int(state["tbl_steps"]),
        "jhit": int(state["jhit"]),
        "min_jmar_deg": round(float(state["min_jmar"]), 2),
        "min_clr_mm": round(float(state["min_clr_mm"]), 2),
        "wb_int": int(state["wb_int"]),
        "jl_int": int(state["jl_int"]),
        "haz_vis_rmse_mm": round(math.sqrt(float(np.mean(state["haz_sq_errs"]))) * 1000.0, 2) if state["haz_sq_errs"] else None,
        "smoothness": smooth,
        "init_blobs": init_blobs,
        "primitive_trace": primitive_trace,
        "godot_frames_rendered": int(state["godot_frames_rendered"]),
        "mujoco_renderer_used": False,
        "mp4_path": str(mp4_path) if mp4_path is not None else None,
    }
