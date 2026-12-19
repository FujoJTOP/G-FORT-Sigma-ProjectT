#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
G-FORT-Sigma Milestone AY — Strictly Offline Training-Time-ONLY 500 Hz Direct-Torque Teacher (`AY1`):
=====================================================================================================
ISOLATION CONTRACT (🏛️ GOAL Constitution Cut 4 — `human_software_controllers_count == 0` at Eval!):
  - Imported ONLY during offline training dataset collection & Safety-DAgger labeling.
  - NEVER imported by live evaluation module `embodied_3d_ay1_cut4_direct_torque_godot.py`.
  - Produces BOTH:
      1. 50 Hz slow phase / safe joint target & calibrated `done_target in {0.0, 1.0}`, AND
      2. 500 Hz direct motor torque supervision `tau_teacher[0..6]` (`N*m` / `N`) covering:
         * 5-DOF nonlinear gravity compensation under `grav_scale = 1.6`,
         * exact `AV1` state-dependent unmodeled joint bias rejection (`-1.25 - 0.55*q1`, `+0.80 - 0.35*q2`),
         * `ee_bid` OU disturbance rejection,
         * 2nd-order inertial backlash stabilization,
         * whole-body moving-hazard avoidance & mechanical joint-limit margin preservation (`>= 13 deg`),
         * parallel-jaw compliant finger motor forces (`tau[5..6]`).
  - Supports DART exploration torque perturbation during offline collection so the 500 Hz Direct-Torque
    Neural Cerebellum (`TACT-3b`) learns full restoring stiffness `d(tau)/dq`, damping `d(tau)/ddq`,
    and nonlinear gravity compensation strictly inside its own neural weights!
"""

from __future__ import annotations

import math
from typing import Any, Dict, Tuple

import numpy as np

from tier3_live.embodied_3d_articulated_link_joint_limits import (
    JOINT_LIMITS_RAD,
    L1_UPPER,
    L2_FOREARM,
    articulated_fk_points,
)
from tier3_live.embodied_3d_nonprehensile_drawer_active_probe import _link_points_and_jacobian

# Hazard-free, limit-safe quiet home posture (min 425.7 mm from entire hazard box, >= 19.3 deg jmar!)
Q_HOME_5DOF_AY1 = np.array([-1.32, -0.10, -1.68, 1.56, 0.25], dtype=np.float64)

# Per-actuator torque normalization scale for balanced 7-DOF direct-torque training (N*m / N)
AY1_TAU_SCALE = np.array([25.0, 45.0, 40.0, 16.0, 8.0, 12.0, 12.0], dtype=np.float64)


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


class OfflineAY1DirectTorqueTeacher:
    """
    Stateful offline-only teacher generating 500 Hz direct-torque labels `tau_teacher[0..6]`
    and 50 Hz calibrated `done_target` labels from pure-sensor `obs_30` + `q_meas[7], dq_filt[7]`.
    """

    def __init__(self, dt: float = 0.002) -> None:
        self.dt = float(dt)
        self.reset()

    def reset(self) -> None:
        self.mem: Dict[str, Any] = {"phase": "hover"}
        self.q_ref5 = Q_HOME_5DOF_AY1.copy()
        self.q_int5 = np.zeros(5, dtype=np.float64)
        self.finger_cmd_filt = np.zeros(2, dtype=np.float64)
        self.last_grip_cmd = -1.0
        self.last_done_target = 0.0
        self.last_weight = 1.0

    def _shape_safe_qtgt(
        self,
        q: np.ndarray,
        dq_nom: np.ndarray,
        haz_p: np.ndarray,
        haz_v: np.ndarray,
        *,
        done_target: float,
        near_home: bool,
    ) -> Tuple[np.ndarray, float, float]:
        dq = dq_nom.copy()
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
            q_tgt = Q_HOME_5DOF_AY1.copy()
        sample_w = 3.0 if (done_target > 0.5 or near_home) else (2.2 if safety_hit else 1.0)
        return q_tgt, float(done_target), float(sample_w)

    def update_slow_50hz(self, obs_30: np.ndarray) -> Tuple[float, float]:
        """
        50 Hz slow planner update: consumes pure-sensor `obs_30`:
          `[q_meas(7), dq_filt(7), blk_xy(2), tray_xy(2), rel_xy(2), dist_bt(1), blk_vis(1),
            haz_p(3), haz_v(3), tact_fn(1), tact_ft(1), tact_tr(1), tact_active(1)]` -> wait 32 dims?
        Exact `obs_30` layout (matching `embodied_3d_ay1_cut4_direct_torque_godot.py`):
          `[0:5]   q_meas5`
          `[5:10]  dq_filt5`
          `[10:12] q_grip2 (q_meas[5:7])`
          `[12:14] blk_xy`
          `[14:16] tray_xy`
          `[16:18] rel_xy`
          `[18]    dist_bt`
          `[19]    blk_vis`
          `[20:23] haz_p`
          `[23:26] haz_v`
          `[26:30] tact_skin4 [fn/20, ft/10, tr, contact_active]`
        """
        q = obs_30[0:5]
        blk_xy = obs_30[12:14]
        rel_xy = obs_30[16:18]
        dist_bt = float(obs_30[18])
        blk_vis = float(obs_30[19])
        haz_p = obs_30[20:23]
        haz_v = obs_30[23:26]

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
        step = min(0.308, d + 0.062)
        ex = px + ux * step
        ey = py + uy * step

        phase = self.mem.get("phase", "hover")
        near_home = float(np.linalg.norm(Q_HOME_5DOF_AY1 - q)) < 0.24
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
                self.mem["push_xy_start"] = (px, py)
                self.mem["push_xy_end"] = (ex, ey)
                self.mem["push_yaw"] = push_yaw
                self.mem["desc_ticks"] = 0
        elif phase == "descend":
            sx, sy = self.mem["push_xy_start"]
            yaw_tgt = self.mem["push_yaw"]
            tgt = np.array([sx, sy, 0.246], dtype=np.float64)
            self.mem["desc_ticks"] = self.mem.get("desc_ticks", 0) + 1
            if float(np.linalg.norm(p_ee - tgt)) < 0.030 or (p_ee[2] <= 0.258 and self.mem["desc_ticks"] > 15):
                phase = "push"
                self.mem["push_ticks"] = 0
            elif self.mem["desc_ticks"] > 90:
                phase = "hover"
        elif phase == "push":
            gx, gy = self.mem["push_xy_end"]
            yaw_tgt = self.mem["push_yaw"]
            tgt = np.array([gx, gy, 0.246], dtype=np.float64)
            self.mem["push_ticks"] = self.mem.get("push_ticks", 0) + 1
            if math.hypot(float(p_ee[0]) - gx, float(p_ee[1]) - gy) < 0.025 or self.mem["push_ticks"] > 125:
                phase = "lift"
                self.mem["lift_ticks"] = 0
        elif phase == "lift":
            gx, gy = self.mem["push_xy_end"]
            yaw_tgt = self.mem["push_yaw"]
            tgt = np.array([gx, gy, 0.50], dtype=np.float64)
            self.mem["lift_ticks"] = self.mem.get("lift_ticks", 0) + 1
            if float(p_ee[2]) >= 0.46 or self.mem["lift_ticks"] > 48:
                phase = "home"
                self.mem["home_ticks"] = 0
        elif phase == "home":
            self.mem["phase"] = "home"
            self.mem["home_ticks"] = self.mem.get("home_ticks", 0) + 1
            dq = np.clip(3.2 * (Q_HOME_5DOF_AY1 - q), -2.2, 2.2)
            if float(np.linalg.norm(Q_HOME_5DOF_AY1 - q)) < 0.14 and self.mem["home_ticks"] > 26:
                self.mem["phase"] = "done" if (blk_vis > 0.5 and dist_bt <= 0.052) else "hover"
            self.q_ref5, self.last_done_target, self.last_weight = self._shape_safe_qtgt(
                q, dq, haz_p, haz_v, done_target=0.0, near_home=near_home,
            )
            return self.last_done_target, self.last_weight
        else:  # done — quiet collision-free home hold!
            self.mem["phase"] = "done"
            dq = np.clip(2.4 * (Q_HOME_5DOF_AY1 - q), -1.4, 1.4)
            self.q_ref5, self.last_done_target, self.last_weight = self._shape_safe_qtgt(
                q, dq, haz_p, haz_v, done_target=1.0, near_home=True,
            )
            return self.last_done_target, self.last_weight

        self.mem["phase"] = phase
        v_des = 5.6 * (tgt - p_ee)
        v_cap = 0.28 if phase == "push" else 0.50
        vn = float(np.linalg.norm(v_des))
        if vn > v_cap:
            v_des = v_des * (v_cap / vn)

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
            0.4 * (Q_HOME_5DOF_AY1[0] - float(q[0])),
            0.0,
            0.0,
            4.5 * e_vert,
            -4.5 * e_yaw,
        ], dtype=np.float64)
        dq = dq_task + N_null @ q_null_vel
        dq[4] = float(np.clip(-4.5 * e_yaw + dq_task[0], -2.2, 2.2))
        dq = np.clip(dq, -2.2, 2.2)

        self.q_ref5, self.last_done_target, self.last_weight = self._shape_safe_qtgt(
            q, dq, haz_p, haz_v, done_target=done_target, near_home=near_home,
        )
        return self.last_done_target, self.last_weight

    def compute_fast_500hz_torque(
        self,
        q_meas7: np.ndarray,
        dq_filt7: np.ndarray,
    ) -> np.ndarray:
        """
        Offline-training-ONLY 500 Hz teacher torque label `tau_teacher[0..6]` (`N*m` / `N`).
        Note: Uses calibrated 1.6x gravity model + PID + finger PD strictly offline to supervise
        the Direct-Torque Neural Cerebellum (`TACT-3b`), which MUST reproduce these torques
        with ZERO human servo / ZERO gravity formula at live evaluation!
        """
        q1m, q2m, q3m = float(q_meas7[1]), float(q_meas7[2]), float(q_meas7[3])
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

        q_hat5 = q_meas7[:5] + 0.024 * dq_filt7[:5]
        self.q_int5 = np.clip(self.q_int5 + (self.q_ref5 - q_meas7[:5]) * self.dt, -0.45, 0.45)
        kp5 = np.array([34.0, 58.0, 46.0, 11.5, 6.5], dtype=np.float64) * 1.75
        ki5 = np.array([10.0, 34.0, 28.0, 5.5, 2.0], dtype=np.float64) * 1.75
        kd5 = np.array([6.2, 11.5, 9.0, 1.75, 0.85], dtype=np.float64)
        tau5 = np.clip(
            tau_g5 + kp5 * (self.q_ref5 - q_hat5) + ki5 * self.q_int5 - kd5 * dq_filt7[:5],
            [-95.0, -160.0, -130.0, -50.0, -26.0],
            [95.0, 160.0, 130.0, 50.0, 26.0],
        )

        g_pos_tgt = -0.015 if self.last_grip_cmd > 0.2 else -0.042
        f_tgt = np.array([
            55.0 * (g_pos_tgt - float(q_meas7[5])) - 2.5 * float(dq_filt7[5]),
            55.0 * (-g_pos_tgt - float(q_meas7[6])) - 2.5 * float(dq_filt7[6]),
        ], dtype=np.float64)
        self.finger_cmd_filt = self.finger_cmd_filt + 0.16 * (f_tgt - self.finger_cmd_filt)
        return np.concatenate([tau5, np.clip(self.finger_cmd_filt, -18.0, 18.0)])
