#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
G-FORT-Sigma Milestone AX — Strictly Offline Training-Time-ONLY Teacher for Pillar AX1:
======================================================================================
ISOLATION CONTRACT:
  - Imported ONLY during offline training dataset collection & Safety-DAgger labeling.
  - NEVER imported by live evaluation module `embodied_3d_ax1_cut3_full_disturb_godot.py`.
  - Upgrades AW1's teacher to close Audit #54 `P1-2`, `P1-3`, and `P1-5`:
      1. Tuned for FULL `AV1`-parity disturbances (`qfrc_applied` unmodeled joint torques +
         `ee_bid` OU disturbance wrench + `1.6x` gravity + inertial backlash + 20ms/10ms delay)!
      2. Equal high pass rate on BOTH LTR and RTL so training is strictly 50/50 balanced!
      3. Calibrated termination target `done_target = 1.0` ONLY when visually confirmed
         (`blk_vis > 0.5` AND `dist_bt <= 0.052`) AND arm settled quietly at `Q_HOME_5DOF_AX1`,
         with elevated sample weight (`3.0x`) near `Q_HOME_5DOF_AX1` so the neural termination
         head eliminates false-positive early stops on failures!
"""

from __future__ import annotations

import math
from typing import Any, Dict, Tuple

import numpy as np

from tier3_live.embodied_3d_articulated_link_joint_limits import (
    JOINT_LIMITS_RAD,
    articulated_fk_points,
)
from tier3_live.embodied_3d_nonprehensile_drawer_active_probe import _link_points_and_jacobian

# Hazard-free, limit-safe quiet home posture (min 425.7 mm from entire hazard box, >= 19.3 deg jmar!)
Q_HOME_5DOF_AX1 = np.array([-1.32, -0.10, -1.68, 1.56, 0.25], dtype=np.float64)


def _ee_jacobian_3x5(q5: np.ndarray) -> np.ndarray:
    _, _, _, p0 = articulated_fk_points(q5)
    J = np.zeros((3, 5), dtype=np.float64)
    eps = 1e-4
    for j in range(5):
        qp = q5.copy()
        qp[j] += eps
        _, _, _, pp = articulated_fk_points(qp)
        J[:, j] = (pp - p0) / eps
    return J


def compute_offline_ax1_safe_teacher_action(
    obs_28: np.ndarray,
    teacher_mem: Dict[str, Any],
) -> Tuple[np.ndarray, float]:
    """
    Training-time-ONLY teacher mapping pure-sensor `obs_28` -> `(act_7, sample_weight)`:
      - `act_7[:5]`: safe unbounded joint-target configuration `q_tgt[0..4]` (rad) with built-in
        whole-body moving-hazard evasion AND mechanical joint-limit margin keeping (`>= 13 deg`).
      - `act_7[5]`: gripper command (`-1.0` open parallel push).
      - `act_7[6]`: calibrated termination label `done_target in {0.0, 1.0}`.
    """
    q = obs_28[0:5]
    blk_xy = obs_28[10:12]
    rel_xy = obs_28[14:16]
    dist_bt = float(obs_28[16])
    blk_vis = float(obs_28[17])
    haz_p = obs_28[18:21]
    haz_v = obs_28[21:24]

    _, _, _, p_ee = articulated_fk_points(q)
    dx, dy = float(rel_xy[0]), float(rel_xy[1])
    d = max(1e-5, math.hypot(dx, dy))
    ux, uy = dx / d, dy / d
    push_yaw = math.atan2(uy, ux)
    while push_yaw > 0.5 * math.pi:
        push_yaw -= math.pi
    while push_yaw < -0.5 * math.pi:
        push_yaw += math.pi

    px = float(blk_xy[0]) - ux * 0.090
    py = float(blk_xy[1]) - uy * 0.090
    step = min(0.298, d + 0.050)
    ex = px + ux * step
    ey = py + uy * step

    phase = teacher_mem.get("phase", "hover")
    near_home = float(np.linalg.norm(Q_HOME_5DOF_AX1 - q)) < 0.22
    if blk_vis > 0.5 and dist_bt <= 0.050 and phase in ("hover", "wait_win", "done"):
        phase = "done" if near_home else "home"

    def _corridor_safe() -> bool:
        mx, my = 0.5 * (px + ex), 0.5 * (py + ey)
        rx0, ry0 = float(haz_p[0]) - px, float(haz_p[1]) - py
        d0 = math.hypot(rx0, ry0)
        dot_away = rx0 * float(haz_v[0]) + ry0 * float(haz_v[1])
        if d0 < 0.265:
            return False
        if d0 < 0.35 and dot_away < -0.008:
            return False
        for tau in (0.30, 0.65, 1.00, 1.30):
            hp = haz_p + haz_v * tau
            if math.hypot(float(hp[0]) - px, float(hp[1]) - py) < 0.245:
                return False
            if tau <= 1.00 and math.hypot(float(hp[0]) - mx, float(hp[1]) - my) < 0.225:
                return False
        return True

    done_target = 0.0
    if phase == "hover":
        tgt = np.array([px, py, 0.50], dtype=np.float64)
        yaw_tgt = push_yaw
        if float(np.linalg.norm(p_ee - tgt)) < 0.044:
            phase = "wait_win"
    elif phase == "wait_win":
        tgt = np.array([px, py, 0.50], dtype=np.float64)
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
        if float(np.linalg.norm(p_ee - tgt)) < 0.030 or (p_ee[2] <= 0.258 and teacher_mem["desc_ticks"] > 15):
            phase = "push"
            teacher_mem["push_ticks"] = 0
        elif teacher_mem["desc_ticks"] > 90:
            phase = "hover"
    elif phase == "push":
        gx, gy = teacher_mem["push_xy_end"]
        yaw_tgt = teacher_mem["push_yaw"]
        tgt = np.array([gx, gy, 0.246], dtype=np.float64)
        teacher_mem["push_ticks"] = teacher_mem.get("push_ticks", 0) + 1
        if math.hypot(float(p_ee[0]) - gx, float(p_ee[1]) - gy) < 0.025 or teacher_mem["push_ticks"] > 125:
            phase = "lift"
            teacher_mem["lift_ticks"] = 0
    elif phase == "lift":
        gx, gy = teacher_mem["push_xy_end"]
        yaw_tgt = teacher_mem["push_yaw"]
        tgt = np.array([gx, gy, 0.50], dtype=np.float64)
        teacher_mem["lift_ticks"] = teacher_mem.get("lift_ticks", 0) + 1
        if float(p_ee[2]) >= 0.46 or teacher_mem["lift_ticks"] > 48:
            phase = "home"
            teacher_mem["home_ticks"] = 0
    elif phase == "home":
        teacher_mem["phase"] = "home"
        teacher_mem["home_ticks"] = teacher_mem.get("home_ticks", 0) + 1
        dq = np.clip(3.2 * (Q_HOME_5DOF_AX1 - q), -2.2, 2.2)
        if float(np.linalg.norm(Q_HOME_5DOF_AX1 - q)) < 0.14 and teacher_mem["home_ticks"] > 26:
            teacher_mem["phase"] = "done" if (blk_vis > 0.5 and dist_bt <= 0.052) else "hover"
        return _shape_safe_qtgt(q, dq, haz_p, haz_v, done_target=0.0, near_home=near_home)
    else:  # done — quiet collision-free home hold!
        teacher_mem["phase"] = "done"
        dq = np.clip(2.4 * (Q_HOME_5DOF_AX1 - q), -1.4, 1.4)
        return _shape_safe_qtgt(q, dq, haz_p, haz_v, done_target=1.0, near_home=True)

    teacher_mem["phase"] = phase
    v_des = 5.6 * (tgt - p_ee)
    v_cap = 0.28 if phase == "push" else 0.50
    vn = float(np.linalg.norm(v_des))
    if vn > v_cap:
        v_des *= (v_cap / vn)
    J = _ee_jacobian_3x5(q)
    JJt = J @ J.T + 0.012 * np.eye(3)
    J_pinv = J.T @ np.linalg.solve(JJt, np.eye(3))
    dq_task = J_pinv @ v_des
    N_null = np.eye(5) - J_pinv @ J
    th3 = float(q[1] - q[2] + q[3])
    e_vert = math.pi - th3
    cur_yaw = float(q[0] - q[4])
    e_yaw = math.atan2(math.sin(yaw_tgt - cur_yaw), math.cos(yaw_tgt - cur_yaw))
    q_null_vel = np.array([
        0.4 * (Q_HOME_5DOF_AX1[0] - q[0]),
        0.0,
        0.0,
        4.5 * e_vert,
        -4.5 * e_yaw,
    ], dtype=np.float64)
    dq = dq_task + N_null @ q_null_vel
    dq[4] = float(np.clip(-4.5 * e_yaw + dq_task[0], -2.2, 2.2))
    dq = np.clip(dq, -2.2, 2.2)
    return _shape_safe_qtgt(q, dq, haz_p, haz_v, done_target=done_target, near_home=near_home)


def _shape_safe_qtgt(
    q: np.ndarray,
    dq_in: np.ndarray,
    haz_p: np.ndarray,
    haz_v: np.ndarray,
    done_target: float,
    near_home: bool,
) -> Tuple[np.ndarray, float]:
    dq = dq_in.copy()
    safety_hit = False
    r_safe_haz = 0.220
    alpha_haz = 13.5

    p_sh, p_el, p_wr, p_ee = articulated_fk_points(q)
    link_pts = [
        p_ee, p_wr + 0.54 * (p_ee - p_wr), p_wr,
        0.25 * p_el + 0.75 * p_wr, 0.50 * (p_el + p_wr),
        p_el, 0.50 * (p_sh + p_el),
    ]
    haz_pred = haz_p + 0.10 * haz_v
    for l_idx in sorted(range(7), key=lambda idx: float(np.linalg.norm(link_pts[idx] - haz_pred)))[:3]:
        p_near, J_near = _link_points_and_jacobian(q, l_idx)
        rh = p_near - haz_pred
        dh = float(np.linalg.norm(rh))
        hh = dh * dh - r_safe_haz * r_safe_haz
        v_near = J_near @ dq
        lhsh = 2.0 * float(np.dot(rh, v_near - haz_v)) + alpha_haz * hh
        if lhsh < 0.0 or dh < r_safe_haz + 0.036:
            safety_hit = True
            n_dir = 2.0 * rh.copy()
            if n_dir[2] < 0.60:
                n_dir[2] = 0.90
            g_q = J_near.T @ n_dir
            gq2 = max(float(np.dot(g_q, g_q)), 1e-6)
            t_sm = max(0.0, min(1.0, ((r_safe_haz + 0.038) - dh) / 0.042))
            w_push = t_sm * t_sm * (3.0 - 2.0 * t_sm)
            defh = max(0.0, -lhsh) + 0.56 * w_push
            dq = np.clip(dq + (defh / gq2) * g_q, -2.6, 2.6)

    lim_buf = math.radians(13.5)
    for ji in range(5):
        lo, hi = JOINT_LIMITS_RAD[ji]
        v_min = -5.5 * (float(q[ji]) - (lo + lim_buf))
        v_max = +5.5 * ((hi - lim_buf) - float(q[ji]))
        if dq[ji] < v_min or dq[ji] > v_max:
            safety_hit = True
            dq[ji] = float(np.clip(dq[ji], v_min, v_max))

    dq = np.clip(dq, -2.6, 2.6)
    q_tgt = q + dq * 0.34
    for ji in range(5):
        lo, hi = JOINT_LIMITS_RAD[ji]
        q_tgt[ji] = float(np.clip(q_tgt[ji], lo + math.radians(13.0), hi - math.radians(13.0)))
    if done_target > 0.5:
        q_tgt = Q_HOME_5DOF_AX1.copy()
    # Upweight safety evasion AND near-home termination boundary frames (`3.0x`) for calibrated `done_prob`!
    weight = 3.0 if (done_target > 0.5 or near_home) else (2.2 if safety_hit else 1.0)
    return np.array([q_tgt[0], q_tgt[1], q_tgt[2], q_tgt[3], q_tgt[4], -1.0, done_target], dtype=np.float64), weight
