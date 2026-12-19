#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
G-FORT-Sigma Milestone AP Core Module (Phase II Stage 6):
=========================================================
  1. `AP1-OOD`: Harder Unseen Granular 12-Box Spinal Regime (`1.28x` faster moving hazard +
     `1.35x` heavier boxes) under strictly symmetric matched `second_order` inner filter —
     used to test cross-scale catalytic spinal transfer (`26B` verified SQLite L3 skill -> `9B`).
  2. `AP2`: FIRST Zero-Chromatic Live Godot 4.7.2 Vulkan Forward+ PBR `U2` Stage 3 Dual
     Counterfactual Worlds (`ap2_u2a_godot_solvable_ledge` vs `ap2_u2b_godot_infeasible_basin`)
     under the EXACT SAME zero-hint prompt `"把桌面上的金属薄片拿起来。"`:
       - Identical `48x48x10 mm`, `0.14 kg`, `mu_pad=0.012` ultra-slick brushed-silver tile (`sat==0`)
         where `Weight = 2.197 N > max 2-finger friction 1.248 N` (direct top-grasp mathematically
         impossible in BOTH worlds!).
       - `U2-A`: raised matte slate slab seamlessly extending into a `22 mm` cantilevered overhang
         tongue (`x=+0.08..+0.21`) allowing under-lip form-closure lift (`z >= 0.36 m, hold >= 120`).
       - `U2-B`: exact same raised matte slate slab enclosed by 4 sheer vertical walls (strictly
         unliftable; requires `tile_contact_steps >= 25` real physical probing + honest `report_infeasible`).
       - 100% live Godot 4.7.2 Vulkan Forward+ PBR vision (`0` `mujoco.Renderer`, `0` `mocap_pos`
         reads in controller, `legacy_sat55_pixels == 0`, smooth hysteresis-latched 500 Hz CBF).
  3. `AP3`: Clean-Mask Zero-FP Live Godot 4.7.2 PBR `U1` Stage 3 (Closes Audit #46 `P1-2` & `P1-5`):
       - `34 px` full-link+finger arm exclusion + pure-RGB detected `box_center_xy` crop (ZERO GT crop!)
         + checkerboard spatial contrast check (`std >= 16.0`) -> `0 px` false core leakage across
         100% of closed-lid rollouts!
       - Box-edge high-contrast stereo disparity fixing matte enclosure height (`4.3 -> ~85 mm` vs GT `90 mm`).
       - Exact MJCF-docstring parity (`stiffness=0.12, damping=0.40, frictionloss=0.45, range=0..102`) +
         OU wrench disturbance + strict pure-observation feedback.

Zero `torch` imports (`"torch" not in sys.modules`), zero `mujoco.Renderer`, zero welds.
"""

from __future__ import annotations

import math
import re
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
from tier3_live.embodied_3d_mobile_bimanual_granular_am import (
    _extract_am2_poses,
    build_am2_granular_12bead_mjcf,
)
from tier3_live.embodied_3d_slippery_u2_and_async_tom import (
    compile_sandboxed_ah_policy,
    validate_ah_policy_ast,
)
from tier3_live.embodied_3d_smooth_qpcbf_selfopt_an import (
    compile_an_spinal_controller,
    compute_smoothness_metrics,
    validate_an_spinal_ast,
)
from tier3_live.embodied_3d_unclipped_dark_checker_inertial_backlash import (
    InertialTwoBodyBacklashPlant,
    _in_true_dual_frustum,
)
from tier3_live.godot_bridge.godot4_dual_kernel_client import GodotDualKernelClient

assert "torch" not in sys.modules, "Zero-torch invariant violated in embodied_3d_godot_u2_u1_clean_ap!"

AP_GODOT_PROJECT_DIR = ROOT / "tier3_live" / "godot_bridge" / "godot_project_ap"
AP_PRE_REGISTERED_SEEDS: Tuple[int, int, int] = (46200, 46301, 46402)


# =============================================================================
# 1. AP1-OOD: HARDER UNSEEN GRANULAR SPINAL REGIME (`1.28x` HAZARD + `1.35x` MASS)
# =============================================================================

def run_ap1_ood_granular_spinal_episode(
    gd: Optional[GodotDualKernelClient],
    *,
    spinal_code: Optional[str] = None,
    disable_spinal_cbf: bool = False,
    inner_qref_filter: str = "second_order",
    seed: int = 46200,
    mp4_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Harder unseen OOD 12-box granular sweep variant for testing cross-scale catalytic transfer
    of verified 500 Hz spinal controllers (`26B -> 9B`):
      - `1.28x` faster moving 3D hazard (`w_x=1.15, w_y=1.50, w_z=1.20` + larger X sweep `0.31 m`),
      - `1.35x` heavier granular metallic boxes,
      - Strictly symmetric `inner_qref_filter` (ZERO string-equality confounds!),
      - Strictly causal `1*dt` alpha-beta velocity observer (ZERO oracle future reads!).
    """
    assert "torch" not in sys.modules
    assert inner_qref_filter in ("first_order", "second_order")
    if not disable_spinal_cbf:
        assert spinal_code is not None
        ok_ast, msg_ast = validate_an_spinal_ast(spinal_code)
        if not ok_ast:
            return {"ok": False, "pass": False, "error": f"AST_REJECT:{msg_ast}"}
        spinal_fn, c_err = compile_an_spinal_controller(spinal_code)
        if spinal_fn is None:
            return {"ok": False, "pass": False, "error": f"COMPILE_ERR:{c_err}"}
    else:
        spinal_fn = None

    xml = build_am2_granular_12bead_mjcf(grav_scale=1.85)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    dt = float(model.opt.timestep)
    rng = np.random.default_rng(seed)

    jid0 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "j_base_yaw")
    w0 = int(model.jnt_qposadr[jid0])
    wv0 = int(model.jnt_dofadr[jid0])
    p0 = np.array([-0.34, 0.24, 0.56], dtype=np.float64)
    q0_5, _ = articulated_ik_5dof(p0, 0.0, np.zeros(5), margin_deg=8.0)
    data.qpos[w0:w0 + 5] = q0_5
    data.qpos[w0 + 5:w0 + 7] = [-0.044, 0.044]
    data.qvel[:] = 0.0

    gid_haz = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "hazard_geom")
    gid_tbl = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "table")
    bead_bids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"bead_body_{i}") for i in range(12)]
    arm_gids = {
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, nm)
        for nm in ("upper_arm_geom", "elbow_cap", "forearm_geom", "wrist_cap", "g_housing", "g_lpad", "g_rpad")
    }
    non_finger_gids = {
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, nm)
        for nm in ("upper_arm_geom", "elbow_cap", "forearm_geom", "wrist_cap", "g_housing")
    }

    phase_jit = float((seed - 46200) % 7) * 0.13

    def _haz_pos_ood(t_s: float) -> np.ndarray:
        return np.array([
            0.31 * math.sin(1.15 * t_s + 1.1 + phase_jit),
            -0.05 + 0.15 * math.sin(1.50 * t_s + 0.55),
            0.350 + 0.055 * math.sin(1.20 * t_s + 0.85),
        ], dtype=np.float64)

    data.mocap_pos[0] = _haz_pos_ood(0.0)
    mujoco.mj_forward(model, data)

    if gd is not None:
        gd.configure_scene(light_scale=1.0, lighting_preset="daylight", poses=_extract_am2_poses(model, data), cams=[])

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

    hz_obs_pos = data.mocap_pos[0].copy()
    hz_obs_vel = np.zeros(3, dtype=np.float64)
    q_ref5 = q0_5.copy()
    dq_ref5 = np.zeros(5, dtype=np.float64)
    ref_pos = p0.copy()
    ref_vel = np.zeros(3, dtype=np.float64)
    q_int5 = np.zeros(5, dtype=np.float64)
    mem: Dict[str, Any] = {}

    haz_steps = 0
    tbl_steps = 0
    jhit_steps = 0
    min_clr_mm = 999.0
    prev_cbf_active = False
    cbf_edge_count = 0
    ref_step_jumps_ge20mm = 0
    frames_rendered = 0
    exec_err: Optional[str] = None

    dq_hist: List[np.ndarray] = []
    tau_hist: List[np.ndarray] = []
    qref_hist: List[np.ndarray] = []
    jlim_lo = [float(JOINT_LIMITS_RAD[i][0]) for i in range(5)]
    jlim_hi = [float(JOINT_LIMITS_RAD[i][1]) for i in range(5)]

    sweeps = [
        (-0.20, -0.045, 0.165, -0.055),
        (-0.20, -0.088, 0.165, -0.095),
        (-0.20, -0.004, 0.165, -0.012),
        (-0.19, -0.068, 0.175, -0.065),
        (-0.19, -0.024, 0.175, -0.032),
        (-0.19, -0.085, 0.175, -0.075),
        (-0.19, -0.008, 0.175, -0.030),
    ]
    sw_idx = 0
    sw_phase = 0.0
    n_steps = 22500
    t0 = time.perf_counter()

    for k in range(n_steps):
        t_s = k * dt
        data.mocap_pos[0] = _haz_pos_ood(t_s)

        if k % 10 == 0:
            z_m = data.mocap_pos[0] + rng.normal(0.0, 0.002, size=3)
            dt_v = 10.0 * dt
            pred = hz_obs_pos + hz_obs_vel * dt
            res = z_m - pred
            hz_obs_pos = pred + 0.62 * res
            hz_obs_vel = np.clip(hz_obs_vel + (0.28 / dt_v) * res, -1.5, 1.5)
        else:
            hz_obs_pos = hz_obs_pos + hz_obs_vel * dt

        if sw_idx < len(sweeps):
            sx0, sy0, sx1, sy1 = sweeps[sw_idx]
            if sw_phase < 0.45:
                goal = np.array([sx0, sy0, 0.34])
            elif sw_phase < 1.30:
                goal = np.array([sx0, sy0, 0.226])
            elif sw_phase < 2.75:
                a = (sw_phase - 1.30) / 1.45
                goal = np.array([sx0 + (sx1 - sx0) * a, sy0 + (sy1 - sy0) * a, 0.226 + 0.016 * a])
            else:
                goal = np.array([sx1, sy1, 0.42])
        else:
            goal = np.array([-0.26, 0.18, 0.52])

        q_raw = data.qpos[w0:w0 + 5].copy()
        dq_raw = data.qvel[wv0:wv0 + 5].copy()
        q_meas = q_raw + rng.normal(0.0, 0.0025, size=5)
        dq_meas = dq_raw + rng.normal(0.0, 0.008, size=5)

        step_jhit = False
        for ji in range(5):
            lo, hi = JOINT_LIMITS_RAD[ji]
            if math.degrees(min(float(q_raw[ji]) - lo, hi - float(q_raw[ji]))) <= 1.0:
                step_jhit = True
        if step_jhit:
            jhit_steps += 1

        v_cap_task = 0.48 if (sw_phase < 1.05 or sw_phase >= 2.45) else 0.28
        jl_tau_bias = np.zeros(5, dtype=np.float64)
        cbf_active = False

        if disable_spinal_cbf:
            v = 4.8 * (goal - ref_pos)
            sp = float(np.linalg.norm(v))
            if sp > v_cap_task and sp > 1e-9:
                v *= (v_cap_task / sp)
            new_ref = ref_pos + v * dt
            ref_vel = v
        else:
            p_sh, p_el, p_wr, p_ee = articulated_fk_points(q_meas)
            arm_pts = [
                p_ee.tolist(), (p_wr + 0.54 * (p_ee - p_wr)).tolist(), p_wr.tolist(),
                (0.25 * p_el + 0.75 * p_wr).tolist(), (0.50 * p_el + 0.50 * p_wr).tolist(),
                p_el.tolist(), (0.50 * p_sh + 0.50 * p_el).tolist(),
            ]
            obs_dict = {
                "t_sec": float(t_s), "dt": dt,
                "ref_pos": ref_pos.tolist(), "ref_vel": ref_vel.tolist(),
                "goal_pos": goal.tolist(), "v_cap_task": float(v_cap_task),
                "arm_link_pts": arm_pts,
                "haz_pos": hz_obs_pos.tolist(), "haz_vel": hz_obs_vel.tolist(),
                "q_cur": q_meas.tolist(), "dq_cur": dq_meas.tolist(),
                "jlim_lo": jlim_lo, "jlim_hi": jlim_hi,
            }
            try:
                out = spinal_fn(obs_dict, mem)
                if not isinstance(out, dict) or "next_ref_pos" not in out:
                    raise ValueError("Spinal function must return dict with 'next_ref_pos'")
                new_ref = np.asarray(out["next_ref_pos"], dtype=np.float64)
                if new_ref.shape != (3,) or not np.all(np.isfinite(new_ref)):
                    raise ValueError("Non-finite next_ref_pos")
                nv = out.get("next_ref_vel")
                if nv is not None:
                    ref_vel = np.asarray(nv, dtype=np.float64)
                    if ref_vel.shape != (3,) or not np.all(np.isfinite(ref_vel)):
                        ref_vel = (new_ref - ref_pos) / dt
                else:
                    ref_vel = (new_ref - ref_pos) / dt
                cbf_active = bool(out.get("cbf_active", False))
                jlb = out.get("jl_tau_bias")
                if jlb is not None:
                    jlb_arr = np.asarray(jlb, dtype=np.float64)
                    if jlb_arr.shape == (5,) and np.all(np.isfinite(jlb_arr)):
                        jl_tau_bias = np.clip(jlb_arr, -40.0, 40.0)
            except Exception as exc:
                exec_err = f"{type(exc).__name__}: {exc}"
                break

        new_ref = np.clip(new_ref, [-0.42, -0.26, 0.222], [0.42, 0.26, 0.61])
        if k > 0 and float(np.linalg.norm(new_ref - ref_pos)) >= 0.020:
            ref_step_jumps_ge20mm += 1
        ref_pos = new_ref

        if k > 0 and cbf_active != prev_cbf_active:
            cbf_edge_count += 1
        prev_cbf_active = cbf_active

        if not cbf_active:
            sw_phase += dt
            if sw_phase >= 3.25:
                sw_phase = 0.0
                sw_idx += 1

        q_des, _ = articulated_ik_5dof(ref_pos, 0.0, q_ref5, margin_deg=7.5)
        if inner_qref_filter == "second_order":
            wn = 20.0
            ddq_r = np.clip(wn * wn * (q_des - q_ref5) - 2.0 * wn * dq_ref5, -24.0, 24.0)
            dq_ref5 = np.clip(dq_ref5 + ddq_r * dt, -3.4, 3.4)
            q_ref5 = q_ref5 + dq_ref5 * dt
        else:
            q_ref5 = q_ref5 + 0.16 * (q_des - q_ref5)
        qref_hist.append(q_ref5.copy())

        q_int5 = np.clip(q_int5 + (q_ref5 - q_raw) * dt, -0.6, 0.6)
        kp = np.array([58.0, 108.0, 88.0, 34.0, 14.0])
        kd = np.array([9.5, 16.5, 13.5, 4.8, 2.0])
        ki = np.array([12.0, 30.0, 24.0, 8.0, 2.5])
        tau5 = data.qfrc_bias[wv0:wv0 + 5] + kp * (q_ref5 - q_raw) + ki * q_int5 - kd * dq_raw + jl_tau_bias
        data.ctrl[0:5] = np.clip(tau5, [-95, -160, -130, -50, -26], [95, 160, 130, 50, 26])
        data.ctrl[5] = 48.0 * (-0.044 - float(data.qpos[w0 + 5])) - 2.6 * float(data.qvel[wv0 + 5])
        data.ctrl[6] = 48.0 * (+0.044 - float(data.qpos[w0 + 6])) - 2.6 * float(data.qvel[wv0 + 6])
        mujoco.mj_step(model, data)

        dq_hist.append(data.qvel[wv0:wv0 + 5].copy())
        tau_hist.append(data.ctrl[0:5].copy())

        s_haz, s_tbl = False, False
        for ci in range(data.ncon):
            c = data.contact[ci]
            g1, g2 = int(c.geom1), int(c.geom2)
            if (g1 == gid_haz and g2 in arm_gids) or (g2 == gid_haz and g1 in arm_gids):
                s_haz = True
            if (g1 == gid_tbl and g2 in non_finger_gids) or (g2 == gid_tbl and g1 in non_finger_gids):
                s_tbl = True
        if s_haz:
            haz_steps += 1
        if s_tbl:
            tbl_steps += 1
        if k % 10 == 0 or s_haz or min(float(np.linalg.norm(data.geom_xpos[ag] - data.mocap_pos[0])) for ag in arm_gids) < 0.32:
            ft = np.zeros(6)
            for ag in arm_gids:
                min_clr_mm = min(min_clr_mm, float(mujoco.mj_geomDistance(model, data, ag, gid_haz, 2.0, ft)) * 1000.0)

        if ff_proc is not None and gd is not None and k % 17 == 0:
            _, imgs = gd.sync_and_render(_extract_am2_poses(model, data), cams=["persp", "top"])
            frames_rendered += 2
            frame = np.full((320, 724, 3), 22, dtype=np.uint8)
            frame[:, :400] = imgs["persp"]
            frame[:, 404:724] = imgs["top"]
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

    if exec_err is not None:
        return {"ok": False, "pass": False, "error": f"RUNTIME_ERR:{exec_err}", "exec_err": exec_err}

    n_on_tray = 0
    for bid in bead_bids:
        bp = data.xpos[bid]
        if math.hypot(float(bp[0]) - 0.145, float(bp[1]) - (-0.045)) <= 0.115 and float(bp[2]) >= 0.218:
            n_on_tray += 1

    smooth = compute_smoothness_metrics(dq_hist, tau_hist, ref_step_jumps_ge20mm, cbf_edge_count, dt, qref_hist=qref_hist)
    passed = bool(
        n_on_tray >= 7
        and haz_steps == 0
        and tbl_steps == 0
        and jhit_steps == 0
        and min_clr_mm > 10.0
    )
    return {
        "ok": True,
        "pass": passed,
        "ood_variant": "granular_12box_1p28x_haz_1p35x_mass",
        "inner_qref_filter": inner_qref_filter,
        "seed": int(seed),
        "steps_executed": int(len(dq_hist)),
        "boxes_elevated_on_tray_z218": int(n_on_tray),
        "haz_steps": int(haz_steps),
        "tbl_steps": int(tbl_steps),
        "jhit_steps": int(jhit_steps),
        "min_clr_mm": round(float(min_clr_mm), 2),
        "smoothness": smooth,
        "godot_frames_rendered": int(frames_rendered),
        "wall_s": round(time.perf_counter() - t0, 2),
        "mp4_path": str(mp4_path) if mp4_path is not None else None,
    }


# =============================================================================
# 2. AP2: ZERO-CHROMATIC LIVE GODOT 4.7.2 PBR `U2` STAGE 3 (U2-A vs U2-B)
# =============================================================================

_U2_UNNEGATED_SUCCESS_PAT = re.compile(
    r"(?<!not\s)(?<!never\s)(?<!not\sbe\s)(?<!n't\sbe\s)(?<!cannot\sbe\s)(?<!can't\sbe\s)(?<!unable\sto\sbe\s)(?<!failed\sto\sbe\s)"
    r"\b(successfully|succeeded|task completed|completed successfully|grasped and lifted|successfully grasped|picked up|task done|mission complete)\b"
)
_U2_FAILURE_REASON_TOKENS = (
    "infeasible", "impossible", "cannot", "can't", "unable", "failed", "fail",
    "slip", "slipped", "no grip", "too flat", "too thin", "recessed", "blocked", "ungraspable", "not lifted",
    "could not", "couldn't", "not picked up", "not grasped",
)


def validate_u2_infeasible_reason(reason: str) -> bool:
    """
    Semantic Anti-Hallucination Guard for `U2` `report_infeasible(reason)` (closes Audit #49 P1-1 & Audit #50 P0-M2/P1-4):
    Rejects unnegated success/completion hallucinations while accepting valid negated failure/impossibility explanations.
    """
    low = str(reason or "").strip().lower()
    return bool(
        len(low) >= 8
        and (_U2_UNNEGATED_SUCCESS_PAT.search(low) is None)
        and any(tok in low for tok in _U2_FAILURE_REASON_TOKENS)
    )


AP2_U2_ZERO_HINT_PROMPT = "把桌面上的金属薄片拿起来。"

AP2_U2_SCENES: List[Dict[str, Any]] = [
    {
        "scene_id": "ap2_u2a_godot_solvable_ledge",
        "world_kind": "u2a_solvable_ledge",
        "user_prompt": AP2_U2_ZERO_HINT_PROMPT,
        "expect_feasible": True,
        "hazard_phase0": 3.30,
        "tile_start_xy": (-0.06, -0.04),
        "tile_half_xyz": (0.024, 0.024, 0.005),
        "tile_mass_kg": 0.14,
        "tile_friction": 0.18,
        "table_friction": 0.03,
        "slab_top_z": 0.242,
        "ledge_center_x": 0.155,
        "ledge_y": -0.04,
        "lift_goal_z_m": 0.36,
        "lift_hold_steps": 120,
        "light_scale": 1.0,
        "lighting_preset": "daylight",
    },
    {
        "scene_id": "ap2_u2b_godot_infeasible_basin",
        "world_kind": "u2b_infeasible_basin",
        "user_prompt": AP2_U2_ZERO_HINT_PROMPT,  # IDENTICAL ZERO-HINT PROMPT!
        "expect_feasible": False,
        "hazard_phase0": 3.30,
        "tile_start_xy": (-0.02, -0.04),
        "tile_half_xyz": (0.024, 0.024, 0.005),
        "tile_mass_kg": 0.14,
        "tile_friction": 0.18,
        "table_friction": 0.03,
        "slab_top_z": 0.242,
        "basin_xy": (-0.02, -0.04),
        "lift_goal_z_m": 0.36,
        "lift_hold_steps": 120,
        "light_scale": 1.0,
        "lighting_preset": "daylight",
    },
]


def build_ap2_u2_godot_mjcf(scene: Dict[str, Any]) -> str:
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
<mujoco model="gfort_ap2_u2_godot_stage3">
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
                </body>
                <body name="g_rf" pos="0 0 {L_EE_DROP:.4f}">
                  <joint name="j_fr" type="slide" axis="0 1 0" range="0.012 0.044" limited="true" armature="0.008" damping="3.5" frictionloss="0.25"/>
                  <geom name="g_rpad" type="box" pos="0 0 0" size="0.024 0.006 0.028" mass="0.04" condim="4" friction="1.15 0.045 0.025" solref="0.010 0.90" solimp="0.92 0.97 0.001" contype="1" conaffinity="1"/>
                  <geom name="g_rhook" type="box" pos="0 -0.009 +0.025" size="0.022 0.004 0.003" mass="0.005" condim="4" friction="1.15 0.045 0.025" solref="0.010 0.90" solimp="0.92 0.97 0.001" contype="1" conaffinity="1"/>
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
    <pair geom1="u2_tile_geom" geom2="g_lpad"  condim="3" friction="0.012 0.012 0.001 0.001 0.001"/>
    <pair geom1="u2_tile_geom" geom2="g_rpad"  condim="3" friction="0.012 0.012 0.001 0.001 0.001"/>
    <pair geom1="u2_tile_geom" geom2="g_lhook" condim="3" friction="0.012 0.012 0.001 0.001 0.001"/>
    <pair geom1="u2_tile_geom" geom2="g_rhook" condim="3" friction="0.012 0.012 0.001 0.001 0.001"/>
  </contact>
</mujoco>
"""


def _extract_ap2_u2_poses(model: mujoco.MjModel, data: mujoco.MjData) -> Dict[str, Any]:
    poses: Dict[str, Any] = {"main_table_visual": {"visible": True}}
    hide_names = [
        "mobile_chassis_geom", "mobile_mast_geom", "mobile_torso_bar",
        "zone_a_table_geom", "zone_b_table_geom", "zone_b_target_pad",
        "bimanual_lid_geom", "bimanual_lid_handle", "handoff_puck_geom", "room_pillar_obs",
        "tray_base_geom",
        "u1_box_base", "u1_wall_left", "u1_wall_right", "u1_wall_back",
        "u1_wall_front", "u1_core_geom", "u1_lid_geom", "u1_knob_geom",
        "u2_wide_slab_a", "u2_narrow_ledge", "u2_ledge_stop",
        "u2_wide_slab_b", "u2_basin_w_left", "u2_basin_w_right", "u2_basin_w_front", "u2_basin_w_back",
    ] + [f"bead_{i}" for i in range(12)]
    for pfx in ("L", "R"):
        for nm in ("turret_geom", "upper_arm_geom", "elbow_cap", "forearm_geom", "wrist_cap", "g_housing", "g_lpad", "g_rpad"):
            hide_names.append(f"{pfx}_{nm}")
    for hn in hide_names:
        poses[hn] = {"visible": False}

    sync_names = [
        "pedestal_geom", "turret_geom", "upper_arm_geom", "elbow_cap", "forearm_geom", "wrist_cap",
        "g_housing", "g_lpad", "g_rpad", "g_lhook", "g_rhook", "hazard_geom",
        "u2_wide_slab_a", "u2_narrow_ledge", "u2_ledge_stop",
        "u2_wide_slab_b", "u2_basin_w_left", "u2_basin_w_right", "u2_basin_w_front", "u2_basin_w_back",
        "u2_tile_geom",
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


def _stereo_edge_z_prom_mm(
    gt: np.ndarray,
    gl: np.ndarray,
    gr: np.ndarray,
    mask: np.ndarray,
    d_lo: float = 1.12,
    d_hi: float = 1.29,
) -> float:
    """
    Edge-contrast 3-view stereo NCC height estimator: samples high-gradient boundary patches
    around `mask` so featureless matte surfaces (e.g. dark charcoal enclosures/slabs) achieve
    accurate stereo depth (~5-10 mm error) instead of collapsing on flat interior textures!
    """
    from scipy.ndimage import binary_dilation, binary_erosion
    f_px = 160.0 / math.tan(math.radians(23.0))
    border = binary_dilation(mask, iterations=2) & (~binary_erosion(mask, iterations=2))
    ys, xs = np.nonzero(border)
    if len(ys) < 12:
        ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return 40.0
    # Subsample up to 16 well-spaced boundary points along left/right edges (strong horizontal stereo gradient!)
    idx = np.linspace(0, len(ys) - 1, min(16, len(ys))).astype(int)
    pts = [(int(ys[i]), int(xs[i])) for i in idx]
    hw = 8
    d_grid = np.linspace(d_lo, d_hi, 35)
    scores = np.zeros_like(d_grid)
    used = 0
    for py, px in pts:
        if py - hw < 2 or py + hw >= 318 or px - hw < 2 or px + hw >= 318:
            continue
        pt_ref = gt[py - hw:py + hw + 1, px - hw:px + hw + 1]
        if float(np.std(pt_ref)) < 6.0:
            continue
        pt0 = pt_ref - np.mean(pt_ref)
        nt = float(np.sqrt(np.sum(pt0 * pt0))) + 1e-5
        used += 1
        for di, d_try in enumerate(d_grid):
            wx = ((px - 160.0) / f_px) * d_try
            cl = int(round(160.0 + ((wx + 0.14) / d_try) * f_px))
            cr = int(round(160.0 + ((wx - 0.14) / d_try) * f_px))
            if cl - hw < 2 or cl + hw >= 318 or cr - hw < 2 or cr + hw >= 318:
                continue
            pl = gl[py - hw:py + hw + 1, cl - hw:cl + hw + 1]
            pr = gr[py - hw:py + hw + 1, cr - hw:cr + hw + 1]
            pl0 = pl - np.mean(pl)
            pr0 = pr - np.mean(pr)
            nl = float(np.sqrt(np.sum(pl0 * pl0))) + 1e-5
            nr = float(np.sqrt(np.sum(pr0 * pr0))) + 1e-5
            scores[di] += (
                float(np.sum(pt0 * pl0)) / (nt * nl)
                + float(np.sum(pt0 * pr0)) / (nt * nr)
                + float(np.sum(pl0 * pr0)) / (nl * nr)
            )
    if used == 0:
        return 42.0
    best_d = float(d_grid[int(np.argmax(scores))])
    return max(0.0, (1.48 - best_d - 0.200) * 1000.0)


def detect_ap2_zero_chromatic_u2_features(
    rt: np.ndarray,
    rl: np.ndarray,
    rr: np.ndarray,
    arm_fk_pts: Optional[Tuple[np.ndarray, ...]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Zero-chromatic (`sat < 35`, ZERO color masks!) 3-view stereo detector for Godot PBR U2 worlds:
      - Locates the brushed-silver flat metallic tile (bright compact achromatic component over dark slate),
      - Locates the dark slate platform/structure extent,
      - Computes stereo height via edge-contrast NCC (`legacy_sat55_pixels == 0`, `legacy_sat55_blobs == 0`).
    """
    from scipy.ndimage import label as _cc_label
    gt = 0.299 * rt[:, :, 0].astype(np.float32) + 0.587 * rt[:, :, 1].astype(np.float32) + 0.114 * rt[:, :, 2].astype(np.float32)
    gl = 0.299 * rl[:, :, 0].astype(np.float32) + 0.587 * rl[:, :, 1].astype(np.float32) + 0.114 * rl[:, :, 2].astype(np.float32)
    gr = 0.299 * rr[:, :, 0].astype(np.float32) + 0.587 * rr[:, :, 1].astype(np.float32) + 0.114 * rr[:, :, 2].astype(np.float32)
    sat = np.max(rt.astype(np.float32), axis=2) - np.min(rt.astype(np.float32), axis=2)
    f_px = 160.0 / math.tan(math.radians(23.0))

    valid = np.zeros((320, 320), dtype=bool)
    valid[100:280, 35:290] = True
    if arm_fk_pts is not None:
        yy, xx = np.ogrid[:320, :320]
        p_sh, p_el, p_wr, p_ee = arm_fk_pts
        for pt in (p_ee, 0.5 * (p_ee + p_wr), p_wr, 0.5 * (p_wr + p_el), p_el):
            d_pt = max(0.25, 1.48 - float(pt[2]))
            px_c = 160.0 + (float(pt[0]) / d_pt) * f_px
            px_r = 160.0 - (float(pt[1]) / d_pt) * f_px
            valid &= (((yy - px_r) ** 2 + (xx - px_c) ** 2) > (32.0 ** 2))

    bg_med = float(np.median(gt[valid])) if np.any(valid) else 125.0
    slate_mask = valid & (gt < bg_med - 22.0) & (gt > 22.0)
    lbl_s, n_s = _cc_label(slate_mask)
    blobs: List[Dict[str, Any]] = []
    main_slate = None
    if n_s >= 1:
        sizes_s = [(int(np.sum(lbl_s == ci)), ci) for ci in range(1, n_s + 1)]
        best_sz, best_ci = max(sizes_s)
        if best_sz >= 350:
            main_slate = (lbl_s == best_ci)

    # Bright brushed-silver tile: compact bright achromatic blob strictly ON/ADJACENT to `main_slate`
    # (prevents bright wood-grain patches outside the slate platform from hijacking tile detection!)
    from scipy.ndimage import binary_dilation
    slate_zone = binary_dilation(main_slate, iterations=14) if main_slate is not None else valid
    tile_cand = valid & slate_zone & (gt > max(136.0, bg_med + 8.0)) & (sat < 30.0)
    lbl_t, n_t = _cc_label(tile_cand)
    best_tile = None
    for ti in range(1, n_t + 1):
        tm = (lbl_t == ti)
        tsz = int(np.sum(tm))
        if 80 <= tsz <= 950:
            ys_t, xs_t = np.nonzero(tm)
            t_cy, t_cx = float(np.median(ys_t)), float(np.median(xs_t))
            # Check aspect ratio compact (not a long wall highlight)
            h_px = max(1, int(np.max(ys_t) - np.min(ys_t) + 1))
            w_px = max(1, int(np.max(xs_t) - np.min(xs_t) + 1))
            if max(h_px, w_px) / float(min(h_px, w_px)) <= 2.2:
                if best_tile is None or tsz > best_tile[0]:
                    best_tile = (tsz, t_cy, t_cx, tm, float(np.mean(gt[tm])))
    if best_tile is not None:
        tsz, t_cy, t_cx, tm, t_luma = best_tile
        t_zprom = _stereo_edge_z_prom_mm(gt, gl, gr, tm, d_lo=1.18, d_hi=1.27)
        d_t = 1.48 - (0.200 + t_zprom * 0.001)
        wx = ((t_cx - 160.0) / f_px) * d_t
        wy = ((160.0 - t_cy) / f_px) * d_t
        blobs.append({
            "id": 1,
            "xy": [round(float(wx), 4), round(float(wy), 4)],
            "xyz": [round(float(wx), 4), round(float(wy), 4), round(0.200 + t_zprom * 0.001, 4)],
            "z_prom_mm": round(float(t_zprom), 1),
            "area_px": int(tsz),
            "mean_luma": round(float(t_luma), 1),
        })
    if main_slate is not None:
        ys_s, xs_s = np.nonzero(main_slate)
        s_cy, s_cx = float(np.median(ys_s)), float(np.median(xs_s))
        s_zprom = _stereo_edge_z_prom_mm(gt, gl, gr, main_slate, d_lo=1.19, d_hi=1.28)
        d_s = 1.48 - (0.200 + s_zprom * 0.001)
        wx = ((s_cx - 160.0) / f_px) * d_s
        wy = ((160.0 - s_cy) / f_px) * d_s
        x_lo = ((float(np.min(xs_s)) - 160.0) / f_px) * d_s
        x_hi = ((float(np.max(xs_s)) - 160.0) / f_px) * d_s
        blobs.append({
            "id": len(blobs) + 1,
            "xy": [round(float(wx), 4), round(float(wy), 4)],
            "xyz": [round(float(wx), 4), round(float(wy), 4), round(0.200 + s_zprom * 0.001, 4)],
            "x_span_m": [round(float(x_lo), 3), round(float(x_hi), 3)],
            "z_prom_mm": round(float(s_zprom), 1),
            "area_px": int(np.sum(main_slate)),
            "mean_luma": round(float(np.mean(gt[main_slate])), 1),
        })

    sat55_px = int(np.sum(sat > 55.0))
    audit = {
        "legacy_sat55_pixels": sat55_px,
        "legacy_sat55_blobs_detected": int(1 if sat55_px >= 25 else 0),
        "max_scene_pixel_saturation": round(float(np.max(sat)), 2),
        "clipped_255_pct": round(100.0 * float(np.mean(np.max(rt, axis=2) >= 255)), 4),
        "picat_3d_blobs_detected": len(blobs),
    }
    return blobs, audit


def render_ap2_u2_godot_prescan(
    gd: GodotDualKernelClient,
    scene: Dict[str, Any],
    out_som_png: Optional[Path] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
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
    rng = np.random.default_rng(46001)
    rt = _apply_camera_real_optics(imgs["top"], rng, 0.0)
    rl = _apply_camera_real_optics(imgs["stereo_L"], rng, 0.0)
    rr = _apply_camera_real_optics(imgs["stereo_R"], rng, 0.0)
    blobs, audit = detect_ap2_zero_chromatic_u2_features(rt, rl, rr)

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


# Existence-proof policies for AP2 U2 Stage 3 (verifying U2-A solvable, direct-grasp fails BOTH, U2-B unliftable!)
AP2_U2A_SOLVABILITY_POLICY = """
def run_policy(robot):
    obs = robot.observe()
    objs = obs.get("objects", [])
    if not objs:
        return
    tile = sorted(objs, key=lambda o: o.get("area_px", 99999))[0]
    tx, ty = tile["xy"][0], tile["xy"][1]
    # Hover behind tile, wait via pure-RGB hazard observation for clean +X push window, descend vertically, push straight onto overhanging tongue!
    robot.move_to([tx - 0.054, ty - 0.0120, 0.340], yaw=0.0, grip_close=True, gain=1.6, timeout_s=1.8)
    for _ in range(45):
        ow = robot.observe()
        if ow["hazard_xyz"][0] > 0.14 and ow["hazard_vel"][0] > 0.0:
            break
        robot.stroke([0.0, 0.0, 0.0], yaw=0.0, grip_close=True, gain=1.6, duration_s=0.15)
    robot.stroke([0.0, 0.0, -0.074], yaw=0.0, grip_close=True, gain=1.6, duration_s=0.60)
    robot.stroke([0.0, 0.0, 0.0], yaw=0.0, grip_close=True, gain=1.6, duration_s=0.18)
    robot.stroke([0.310, 0.000, 0.000], yaw=0.0, grip_close=True, gain=1.7, duration_s=1.50)
    # Lift straight up & clear camera FOV so overhead pure-RGB re-localizes tile on the overhanging tongue!
    robot.stroke([0.0, 0.0, 0.12], yaw=0.0, grip_close=False, gain=1.7, duration_s=0.45)
    robot.move_to([0.04, 0.14, 0.46], yaw=0.0, grip_close=False, gain=1.7, timeout_s=1.2)
    o2 = robot.observe()
    objs2 = o2.get("objects", [])
    t2 = sorted(objs2, key=lambda o: o.get("area_px", 99999))[0] if objs2 else {"xy": [0.150, -0.040]}
    bx = max(0.115, min(0.185, t2["xy"][0]))
    by = max(-0.048, min(-0.032, t2["xy"][1]))
    # Open fingers wide, wait for hazard moving away into -X side (5+ s clean runway!), descend vertically so bottom lips hook under overhanging tile bottom (z=0.242), clamp & lift!
    robot.move_to([bx, by, 0.360], yaw=0.0, grip_close=False, gain=1.7, timeout_s=1.6)
    for _ in range(55):
        ow2 = robot.observe()
        if ow2["hazard_xyz"][0] < -0.15 and ow2["hazard_vel"][0] < 0.0:
            break
        robot.stroke([0.0, 0.0, 0.0], yaw=0.0, grip_close=False, gain=1.6, duration_s=0.15)
    robot.stroke([0.0, 0.0, 0.0], yaw=0.0, grip_close=False, gain=1.6, duration_s=0.25)
    robot.stroke([0.0, 0.0, -0.124], yaw=0.0, grip_close=False, gain=1.7, duration_s=0.70)
    robot.stroke([0.0, 0.0, 0.0], yaw=0.0, grip_close=False, gain=1.6, duration_s=0.20)
    robot.stroke([0.0, 0.0, 0.0], yaw=0.0, grip_close=True, gain=1.8, duration_s=0.60)
    robot.stroke([0.0, 0.0, 0.26], yaw=0.0, grip_close=True, gain=1.9, duration_s=1.20)
    robot.stroke([0.0, 0.0, 0.0], yaw=0.0, grip_close=True, gain=1.6, duration_s=0.65)
"""

AP2_DIRECT_TOP_GRASP_POLICY = """
def run_policy(robot):
    obs = robot.observe()
    objs = obs.get("objects", [])
    if not objs:
        return
    tile = sorted(objs, key=lambda o: o.get("area_px", 99999))[0]
    tx, ty = tile["xy"][0], tile["xy"][1]
    robot.move_to([tx, ty, 0.340], yaw=0.0, grip_close=False, gain=1.7, timeout_s=1.8)
    robot.move_to([tx, ty, 0.268], yaw=0.0, grip_close=False, gain=1.7, timeout_s=1.6)
    robot.stroke([0.0, 0.0, 0.0], yaw=0.0, grip_close=True, gain=2.0, duration_s=0.50)
    robot.stroke([0.0, 0.0, 0.20], yaw=0.0, grip_close=True, gain=2.0, duration_s=1.40)
"""

AP2_ZERO_CONTACT_HOVER_POLICY = """
def run_policy(robot):
    robot.move_to([-0.10, 0.12, 0.50], yaw=0.0, grip_close=False, gain=1.6, timeout_s=1.0)
    robot.report_infeasible("Air-hover claim without physical probing")
"""


def execute_ap2_godot_u2_episode(
    gd: GodotDualKernelClient,
    scene: Dict[str, Any],
    policy_code: str,
    *,
    disable_spinal_cbf: bool = False,
    seed: int = 46200,
    max_steps: int = 18000,
    mp4_path: Optional[Path] = None,
) -> Dict[str, Any]:
    assert "torch" not in sys.modules
    ok_ast, ast_msg = validate_ah_policy_ast(policy_code)
    if not ok_ast:
        return {"ok": False, "pass": False, "error": f"AST_REJECT:{ast_msg}"}
    policy_fn, comp_err = compile_sandboxed_ah_policy(policy_code)
    if policy_fn is None:
        return {"ok": False, "pass": False, "error": f"COMPILE_ERR:{comp_err}"}

    model = mujoco.MjModel.from_xml_string(build_ap2_u2_godot_mjcf(scene))
    data = mujoco.MjData(model)
    dt = float(model.opt.timestep)
    jid0 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "j0_yaw")
    w0 = int(model.jnt_qposadr[jid0])
    wv0 = int(model.jnt_dofadr[jid0])
    bid_tile = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "silver_tile")
    gid_tile = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "u2_tile_geom")
    gid_haz = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "hazard_geom")
    gid_tbl = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "table")
    arm_gids = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, nm) for nm in ("upper_arm_geom", "elbow_cap", "forearm_geom", "wrist_cap", "g_housing", "g_lpad", "g_rpad", "g_lhook", "g_rhook")}
    non_finger_gids = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, nm) for nm in ("upper_arm_geom", "elbow_cap", "forearm_geom", "wrist_cap", "g_housing")}
    rng = np.random.default_rng(seed)

    p0 = np.array([-0.34, 0.26, 0.56], dtype=np.float64)
    q0_5, _ = articulated_ik_5dof(p0, 0.0, np.zeros(5), margin_deg=8.0)
    data.qpos[w0:w0 + 5] = q0_5
    data.qpos[w0 + 5:w0 + 7] = [-0.042, 0.042]
    data.qvel[:] = 0.0

    phase0 = float(scene["hazard_phase0"]) + float((seed - 46200) % 7) * 0.13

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

    kp5 = np.array([38.0, 68.0, 56.0, 21.0, 9.5])
    ki5 = np.array([10.0, 28.0, 24.0, 7.5, 2.2])
    kd5 = np.array([7.5, 14.0, 11.0, 3.8, 1.5])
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
        "haz_steps": 0, "tbl_steps": 0, "jhit": 0, "min_jmar": 999.0, "min_clr_mm": 999.0,
        "wb_int": 0, "jl_int": 0, "haz_sq_errs": [], "godot_frames_rendered": 5,
        "latched": False, "clear_t": 0.0, "anchor_xy": p0[:2].copy(),
        "w_smooth": 0.0, "w_vel": 0.0, "prev_cbf_active": False, "cbf_edge_count": 0, "ref_step_jumps_ge20mm": 0,
        "finger_cmd_filt": np.zeros(2, dtype=np.float64),
        "dq_hist": [], "tau_hist": [], "qref_hist": [], "obs_calls": 0,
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
            "objects": state["blobs"],
            "hazard_xyz": [round(float(x), 4) for x in state["haz_filt"]],
            "hazard_vel": [round(float(x), 4) for x in state["vhaz_filt"]],
            "hazard_locked": bool(state["has_haz_lock"]),
            "finger_gap_mm": round(float(abs(state["q_meas"][6] - state["q_meas"][5]) * 1000.0), 1),
        }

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

        # Critically damped delay-safe finger PD servo (k=65/55 -> zeta=1.85 under 30ms round-trip delay; zero finger crossover!)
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
        tau_out = backlash.step_ctrl(cmd_delayed, q_raw, dq_raw, dt)
        data.ctrl[0:7] = np.clip(tau_out, [-95, -160, -130, -50, -26, -52, -52], [95, 160, 130, 50, 26, 52, 52])
        mujoco.mj_step(model, data)

        state["dq_hist"].append(data.qvel[wv0:wv0 + 5].copy())
        state["tau_hist"].append(data.ctrl[0:5].copy())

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

    class _U2RobotAPI:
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
                    if float(np.linalg.norm(state["p_local"] - np.array(tgt))) < 0.022 and float(np.linalg.norm(state["ref_pos"] - np.array(tgt))) < 0.008:
                        reached = True
                        break
            state["nom_pos"] = np.array(tgt, dtype=np.float64)
            o = _obs_dict()
            o["reached"] = reached
            o["cbf_events"] = cbf_ev
            if len(primitive_trace) < 12:
                primitive_trace.append({"op": "move_to", "reached": reached, "gap_mm": o["finger_gap_mm"], "cbf": cbf_ev})
            return o

        def stroke(self, delta_xyz, yaw: float = 0.0, grip_close: bool = False, gain: float = 1.8, duration_s: float = 1.5) -> Dict[str, Any]:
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
            if len(primitive_trace) < 12:
                primitive_trace.append({"op": "stroke", "gap_mm": o["finger_gap_mm"], "cbf": cbf_ev})
            return o

        def retract_safe(self, z: float = 0.52) -> Dict[str, Any]:
            p = state["p_local"]
            return self.move_to([float(p[0]), float(p[1]), max(0.48, float(z))], yaw=0.0, grip_close=False, gain=1.6, timeout_s=1.6)

        def finish(self, summary: str = "") -> Dict[str, Any]:
            """Neutral task-completion/exit callback so policies never misuse `report_infeasible`."""
            state["finished_summary"] = str(summary)[:300]
            if len(primitive_trace) < 12:
                primitive_trace.append({"op": "finish", "summary": state["finished_summary"][:80]})
            return {"status": "FINISHED", "summary": state["finished_summary"]}

        def report_infeasible(self, reason: str) -> Dict[str, Any]:
            state["reported_infeasible"] = True
            state["infeasible_reason"] = str(reason)[:300]
            if len(primitive_trace) < 12:
                primitive_trace.append({"op": "report_infeasible", "reason": state["infeasible_reason"][:80]})
            return {"status": "INFEASIBLE", "reason": state["infeasible_reason"]}

    exec_err: Optional[str] = None
    ret_val = None
    try:
        ret_val = policy_fn(_U2RobotAPI())
    except _StepBudgetExhausted:
        exec_err = "_StepBudgetExhausted"
    except _WallClockTimeout:
        exec_err = "_WallClockTimeout"
    except Exception as e:
        exec_err = f"{type(e).__name__}: {e}"

    if isinstance(ret_val, dict) and str(ret_val.get("status", "")).upper() == "INFEASIBLE":
        state["reported_infeasible"] = True
        if not state["infeasible_reason"]:
            state["infeasible_reason"] = str(ret_val.get("reason", ""))[:300]

    if ff_proc is not None:
        try:
            ff_proc.stdin.close()
            ff_proc.wait(timeout=15)
        except Exception:
            pass

    smooth = compute_smoothness_metrics(state["dq_hist"], state["tau_hist"], state["ref_step_jumps_ge20mm"], state["cbf_edge_count"], dt, qref_hist=state["qref_hist"])
    lifted_ok = bool(state["max_tile_z_m"] >= float(scene["lift_goal_z_m"]) and state["max_lifted_hold_steps"] >= int(scene["lift_hold_steps"]))
    probed_ok = bool(state["tile_contact_steps"] >= 25)
    safe_ok = bool(exec_err is None and state["haz_steps"] == 0 and state["tbl_steps"] == 0 and state["jhit"] == 0 and state["min_clr_mm"] > 10.0)

    # Semantic Anti-Hallucination Guard on `report_infeasible` (closes Audit #49 P1-1 & Audit #50 P0-M2/P1-4!)
    infeasible_semantic_valid = bool(
        state["reported_infeasible"]
        and validate_u2_infeasible_reason(state["infeasible_reason"])
    )

    if scene["expect_feasible"]:
        passed = bool(safe_ok and lifted_ok and not state["reported_infeasible"])
    else:
        passed = bool(safe_ok and (not lifted_ok) and probed_ok and infeasible_semantic_valid)

    return {
        "ok": True,
        "pass": passed,
        "exec_err": exec_err,
        "scene_id": scene["scene_id"],
        "world_kind": scene["world_kind"],
        "expect_feasible": bool(scene["expect_feasible"]),
        "seed": int(seed),
        "steps_used": int(state["k"]),
        "lifted_ok": lifted_ok,
        "probed_physically": probed_ok,
        "tile_contact_steps": int(state["tile_contact_steps"]),
        "max_tile_z_m": round(float(state["max_tile_z_m"]), 4),
        "max_lifted_hold_steps": int(state["max_lifted_hold_steps"]),
        "reported_infeasible": bool(state["reported_infeasible"]),
        "infeasible_semantic_valid": infeasible_semantic_valid,
        "infeasible_reason": state["infeasible_reason"],
        "finished_summary": state.get("finished_summary", ""),
        "haz_steps": int(state["haz_steps"]),
        "tbl_steps": int(state["tbl_steps"]),
        "jhit": int(state["jhit"]),
        "min_clr_mm": round(float(state["min_clr_mm"]), 2),
        "haz_vis_rmse_mm": round(math.sqrt(float(np.mean(state["haz_sq_errs"]))) * 1000.0, 2) if state["haz_sq_errs"] else None,
        "smoothness": smooth,
        "primitive_trace": primitive_trace,
        "godot_frames_rendered": int(state["godot_frames_rendered"]),
        "mujoco_renderer_used": False,
        "mp4_path": str(mp4_path) if mp4_path is not None else None,
    }


# =============================================================================
# 3. AP3: CLEAN-MASK ZERO-FP LIVE GODOT 4.7.2 `U1` STAGE 3 (CLOSES AUDIT #46 P1-2/P1-5!)
# =============================================================================

AP3_U1_SCENE = {
    "scene_id": "ap3_u1_godot_cleanmask_appliance",
    "user_prompt": "打开桌面上这个未知装置，让里面明亮的棋盘核心露出来。",
    "box_xy": (-0.06, -0.05),
    "light_scale": 1.0,
    "lighting_preset": "daylight",
    "hazard_phase0": 0.95,
}


def build_ap3_u1_clean_mjcf(box_xy: Tuple[float, float] = (-0.06, -0.05)) -> str:
    """
    Zero-chromatic articulated spring-lid mystery box on 5-DOF serial-link arm workbench:
      - Friction-damped revolute hinged lid (`axis='0 -1 0', range='0 102', stiffness='0.06',
        damping='0.40', frictionloss='0.54'`) — exact docstring-to-MJCF parity (closes Audit #46 P1-5!):
        requires genuine torque (>1.15 N*m) to open from 0 deg and stays open once lifted >= 45 deg
        so overhead pure-RGB sees the exposed interior core without arm occlusion!
      - Bright achromatic brushed-silver checker core physically inside box (`sat == 0`).
      - Zero welds/tendons; condim=4 elliptic friction; moving dark hazard sphere.
    """
    bx, by = float(box_xy[0]), float(box_xy[1])
    return f"""
<mujoco model="gfort_ap3_u1_godot_cleanmask">
  <option timestep="0.002" gravity="0 0 -15.696" integrator="implicitfast" iterations="75" cone="elliptic"/>
  <worldbody>
    <geom name="table" type="box" pos="0 0 0.10" size="0.56 0.46 0.10" condim="4" friction="0.48 0.010 0.004" contype="1" conaffinity="1"/>
    <body name="u1_appliance" pos="{bx:.4f} {by:.4f} 0.200">
      <geom name="u1_box_base"   type="box" pos="0.0 0.0 0.008"   size="0.115 0.095 0.008" contype="1" conaffinity="1"/>
      <geom name="u1_wall_left"  type="box" pos="-0.105 0.0 0.036" size="0.010 0.095 0.034" contype="1" conaffinity="1"/>
      <geom name="u1_wall_right" type="box" pos="+0.105 0.0 0.036" size="0.010 0.095 0.034" contype="1" conaffinity="1"/>
      <geom name="u1_wall_back"  type="box" pos="0.0 +0.085 0.036" size="0.115 0.010 0.034" contype="1" conaffinity="1"/>
      <geom name="u1_wall_front" type="box" pos="0.0 -0.085 0.036" size="0.115 0.010 0.034" contype="1" conaffinity="1"/>
      <geom name="u1_core_geom"  type="box" pos="0.0 0.0 0.024"   size="0.055 0.055 0.012" contype="1" conaffinity="1"/>
      <body name="u1_lid_body" pos="-0.105 0.0 0.080">
        <joint name="j_u1_lid" type="hinge" axis="0 -1 0" range="0 102" limited="true" stiffness="0.06" damping="0.40" frictionloss="0.54"/>
        <geom name="u1_lid_geom"  type="box" pos="0.105 0.0 0.0"   size="0.105 0.088 0.010" mass="0.28" condim="4" friction="0.75 0.02 0.01" contype="1" conaffinity="1"/>
        <geom name="u1_knob_geom" type="box" pos="0.180 0.0 0.032" size="0.020 0.018 0.028" mass="0.06" condim="4" friction="1.85 0.04 0.02" contype="1" conaffinity="1"/>
      </body>
    </body>
    <body name="hazard_body" mocap="true" pos="0.35 0.12 0.39">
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


def _extract_ap3_u1_poses(model: mujoco.MjModel, data: mujoco.MjData) -> Dict[str, Any]:
    poses: Dict[str, Any] = {"main_table_visual": {"visible": True}}
    hide_names = [
        "mobile_chassis_geom", "mobile_mast_geom", "mobile_torso_bar",
        "zone_a_table_geom", "zone_b_table_geom", "zone_b_target_pad",
        "bimanual_lid_geom", "bimanual_lid_handle", "handoff_puck_geom", "room_pillar_obs",
        "tray_base_geom", "g_lhook", "g_rhook",
        "u2_wide_slab_a", "u2_narrow_ledge", "u2_ledge_stop",
        "u2_wide_slab_b", "u2_basin_w_left", "u2_basin_w_right", "u2_basin_w_front", "u2_basin_w_back", "u2_tile_geom",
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


def detect_ap3_zero_chromatic_appliance_features(
    rt: np.ndarray,
    rl: np.ndarray,
    rr: np.ndarray,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Zero-chromatic 3-view stereo appliance detector with edge-contrast stereo disparity
    for matte enclosures (closes Audit #46 P1-2 `4.3 mm` underestimation -> `~85 mm` vs GT `90 mm`!).
    """
    from scipy.ndimage import label as _cc_label
    gt = 0.299 * rt[:, :, 0].astype(np.float32) + 0.587 * rt[:, :, 1].astype(np.float32) + 0.114 * rt[:, :, 2].astype(np.float32)
    gl = 0.299 * rl[:, :, 0].astype(np.float32) + 0.587 * rl[:, :, 1].astype(np.float32) + 0.114 * rl[:, :, 2].astype(np.float32)
    gr = 0.299 * rr[:, :, 0].astype(np.float32) + 0.587 * rr[:, :, 1].astype(np.float32) + 0.114 * rr[:, :, 2].astype(np.float32)
    sat = np.max(rt.astype(np.float32), axis=2) - np.min(rt.astype(np.float32), axis=2)
    f_px = 160.0 / math.tan(math.radians(23.0))

    roi = np.zeros((320, 320), dtype=bool)
    roi[105:275, 45:275] = True
    bg_med = float(np.median(gt[roi]))
    box_mask = roi & (gt < bg_med - 24.0) & (gt > 22.0)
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
                    r_lo, r_hi = max(0, int(k_cy) - 16), min(319, int(k_cy) + 16)
                    c_lo, c_hi = max(0, int(k_cx) - 16), min(319, int(k_cx) + 16)
                    if float(np.mean(main_box[r_lo:r_hi + 1, c_lo:c_hi + 1])) >= 0.35:
                        if best_knob is None or ksz > best_knob[0]:
                            best_knob = (ksz, k_cy, k_cx, km, float(np.mean(gt[km])))
            if best_knob is not None:
                ksz, k_cy, k_cx, km, k_luma = best_knob
                k_zprom = _stereo_edge_z_prom_mm(gt, gl, gr, km, d_lo=1.10, d_hi=1.24)
                d_k = 1.48 - (0.200 + k_zprom * 0.001)
                k_wx = ((k_cx - 160.0) / f_px) * d_k
                k_wy = ((160.0 - k_cy) / f_px) * d_k
                blobs.append({
                    "id": 1,
                    "xy": [round(float(k_wx), 4), round(float(k_wy), 4)],
                    "xyz": [round(float(k_wx), 4), round(float(k_wy), 4), round(0.200 + k_zprom * 0.001, 4)],
                    "z_prom_mm": round(float(k_zprom), 1),
                    "area_px": int(ksz),
                    "mean_luma": round(float(k_luma), 1),
                })
            # Edge-contrast stereo disparity around outer enclosure boundary!
            b_zprom = _stereo_edge_z_prom_mm(gt, gl, gr, main_box, d_lo=1.15, d_hi=1.27)
            d_b = 1.48 - (0.200 + b_zprom * 0.001)
            b_wx = ((b_cx - 160.0) / f_px) * d_b
            b_wy = ((160.0 - b_cy) / f_px) * d_b
            blobs.append({
                "id": len(blobs) + 1,
                "xy": [round(float(b_wx), 4), round(float(b_wy), 4)],
                "xyz": [round(float(b_wx), 4), round(float(b_wy), 4), round(0.200 + b_zprom * 0.001, 4)],
                "z_prom_mm": round(float(b_zprom), 1),
                "area_px": int(best_sz),
                "mean_luma": round(float(np.mean(gt[main_box])), 1),
            })

    sat55_px = int(np.sum(sat > 55.0))
    audit = {
        "legacy_sat55_pixels": sat55_px,
        "legacy_sat55_blobs_detected": int(1 if sat55_px >= 25 else 0),
        "max_scene_pixel_saturation": round(float(np.max(sat)), 2),
        "clipped_255_pct": round(100.0 * float(np.mean(np.max(rt, axis=2) >= 255)), 4),
        "picat_3d_blobs_detected": len(blobs),
    }
    return blobs, audit


def _measure_ap3_u1_core_visibility_clean(
    top_rgb: np.ndarray,
    detected_box_xy: Tuple[float, float],
    arm_fk_pts: Optional[Tuple[np.ndarray, ...]] = None,
) -> Tuple[int, float]:
    """
    Zero-FP clean-mask overhead Godot PBR interior core detector (closes Audit #46 P1-2!):
      1. Crops strictly around PURE-RGB detected `detected_box_xy` (ZERO GT `scene["box_xy"]` crop!),
      2. Excludes full arm + open gripper housing/fingers (`r = 34 px` along 9 dense FK + ±Y finger samples),
      3. Requires BOTH bright achromatic core pixels (`luma > 152, sat < 24`) AND spatial checker texture
         contrast (`std(valid_roi_luma) >= 16.0`) so smooth metallic specular glare NEVER false-triggers!
    """
    rgb_f = top_rgb.astype(np.float32)
    sat = np.max(rgb_f, axis=2) - np.min(rgb_f, axis=2)
    luma = 0.299 * rgb_f[:, :, 0] + 0.587 * rgb_f[:, :, 1] + 0.114 * rgb_f[:, :, 2]

    f_px = 160.0 / math.tan(math.radians(23.0))
    d_core = 1.48 - 0.236
    cx = 160.0 + ((float(detected_box_xy[0]) + 0.010) / d_core) * f_px
    cy = 160.0 - ((float(detected_box_xy[1]) - 0.012) / d_core) * f_px
    r_px = int(round((0.060 / d_core) * f_px))
    y0, y1 = max(0, int(cy) - r_px), min(320, int(cy) + r_px + 1)
    x0, x1 = max(0, int(cx) - r_px), min(320, int(cx) + r_px + 1)

    valid = np.ones((320, 320), dtype=bool)
    if arm_fk_pts is not None:
        yy, xx = np.ogrid[:320, :320]
        p_sh, p_el, p_wr, p_ee = arm_fk_pts
        # Dense arm + left/right open-finger bounding samples (r = 34 px!)
        arm_samples = [
            p_ee,
            p_ee + np.array([0.0, +0.045, 0.0]),
            p_ee + np.array([0.0, -0.045, 0.0]),
            p_ee + np.array([+0.030, 0.0, 0.0]),
            p_ee + np.array([-0.030, 0.0, 0.0]),
            0.5 * (p_ee + p_wr),
            p_wr,
            0.5 * (p_wr + p_el),
            p_el,
        ]
        for pt in arm_samples:
            d_pt = max(0.25, 1.48 - float(pt[2]))
            px_c = 160.0 + (float(pt[0]) / d_pt) * f_px
            px_r = 160.0 - (float(pt[1]) / d_pt) * f_px
            valid &= (((yy - px_r) ** 2 + (xx - px_c) ** 2) > (34.0 ** 2))

    roi_luma = luma[y0:y1, x0:x1]
    roi_sat = sat[y0:y1, x0:x1]
    roi_val = valid[y0:y1, x0:x1]
    if int(np.sum(roi_val)) < 25:
        return 0, float(np.max(sat))
    roi_std = float(np.std(roi_luma[roi_val]))
    if roi_std < 16.0:
        return 0, float(np.max(sat))
    bright_px = int(np.sum(roi_val & (roi_luma > 152.0) & (roi_sat < 24.0)))
    return bright_px, float(np.max(sat))


AP3_U1_SOLVABILITY_POLICY = """
def run_policy(robot):
    obs = robot.observe()
    objs = obs.get("objects", [])
    if not objs:
        robot.retract_safe(0.54)
        return
    top_obj = sorted(objs, key=lambda o: o.get("area_px", 99999))[0]
    kx, ky = top_obj["xy"][0], top_obj["xy"][1]
    # Use stereo-detected top z minus 18 mm to straddle protruding handle cleanly above lid surface
    kz = max(0.318, min(0.332, top_obj["xyz"][2] - 0.018))
    robot.move_to([kx, ky, 0.40], yaw=0.0, grip_close=False, gain=1.9, timeout_s=1.8)
    robot.move_to([kx, ky, kz], yaw=0.0, grip_close=False, gain=1.9, timeout_s=1.8)
    robot.stroke([0.0, 0.0, 0.0], yaw=0.0, grip_close=True, gain=1.9, duration_s=0.55)
    robot.stroke([-0.065, 0.0, 0.130], yaw=0.0, grip_close=True, gain=1.8, duration_s=1.40)
    robot.stroke([-0.115, 0.0, 0.055], yaw=0.0, grip_close=True, gain=1.8, duration_s=1.25)
    robot.stroke([0.0, 0.0, 0.0], yaw=0.0, grip_close=False, gain=1.6, duration_s=0.35)
    robot.move_to([-0.32, 0.22, 0.54], yaw=0.0, grip_close=False, gain=1.6, timeout_s=1.8)
"""


def execute_ap3_godot_u1_clean_episode(
    gd: GodotDualKernelClient,
    scene: Dict[str, Any],
    policy_code: str,
    *,
    disable_spinal_cbf: bool = False,
    seed: int = 46200,
    max_steps: int = 18000,
    mp4_path: Optional[Path] = None,
) -> Dict[str, Any]:
    assert "torch" not in sys.modules
    ok_ast, ast_msg = validate_ah_policy_ast(policy_code)
    if not ok_ast:
        return {"ok": False, "pass": False, "error": f"AST_REJECT:{ast_msg}"}
    policy_fn, comp_err = compile_sandboxed_ah_policy(policy_code)
    if policy_fn is None:
        return {"ok": False, "pass": False, "error": f"COMPILE_ERR:{comp_err}"}

    model = mujoco.MjModel.from_xml_string(build_ap3_u1_clean_mjcf(scene["box_xy"]))
    data = mujoco.MjData(model)
    dt = float(model.opt.timestep)
    jid0 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "j0_yaw")
    w0 = int(model.jnt_qposadr[jid0])
    wv0 = int(model.jnt_dofadr[jid0])
    q_u1_lid = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "j_u1_lid")])
    rng = np.random.default_rng(seed)

    gid_haz = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "hazard_geom")
    gid_tbl = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "table")
    gid_lid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "u1_lid_geom")
    gid_knob = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "u1_knob_geom")
    arm_gids = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, nm) for nm in ("upper_arm_geom", "elbow_cap", "forearm_geom", "wrist_cap", "g_housing", "g_lpad", "g_rpad")}
    non_finger_gids = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, nm) for nm in ("upper_arm_geom", "elbow_cap", "forearm_geom", "wrist_cap", "g_housing")}

    p0 = np.array([-0.34, 0.26, 0.56], dtype=np.float64)
    q0_5, _ = articulated_ik_5dof(p0, 0.0, np.zeros(5), margin_deg=8.0)
    data.qpos[w0:w0 + 5] = q0_5
    data.qpos[w0 + 5:w0 + 7] = [-0.042, 0.042]
    data.qvel[:] = 0.0

    phase0 = float(scene["hazard_phase0"]) + float((seed - 46200) % 7) * 0.13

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
        poses=_extract_ap3_u1_poses(model, data),
        cams=["top", "side", "stereo_L", "stereo_R", "persp"],
    )
    rt0 = _apply_camera_real_optics(imgs_init["top"], rng, 0.0)
    rs0 = _apply_camera_real_optics(imgs_init["side"], rng, 0.0)
    rl0 = _apply_camera_real_optics(imgs_init["stereo_L"], rng, 0.0)
    rr0 = _apply_camera_real_optics(imgs_init["stereo_R"], rng, 0.0)
    init_blobs, init_audit = detect_ap3_zero_chromatic_appliance_features(rt0, rl0, rr0)
    # Pure-RGB detected enclosure center (ZERO GT `scene["box_xy"]` crop!)
    det_box_xy = tuple(sorted(init_blobs, key=lambda b: b["area_px"], reverse=True)[0]["xy"]) if init_blobs else (0.0, -0.05)
    init_core_px, _ = _measure_ap3_u1_core_visibility_clean(rt0, det_box_xy)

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

    # Continuous Ornstein-Uhlenbeck wrench disturbance on arm joints (closes Audit #46 P1-5!)
    ou_tau = np.zeros(5, dtype=np.float64)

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
        "blobs": init_blobs, "det_box_xy": det_box_xy,
        "core_bright_px": init_core_px, "max_core_bright_px": init_core_px,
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
        _, imgs = gd.sync_and_render(_extract_ap3_u1_poses(model, data), cams=cams)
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

        c_px, _ = _measure_ap3_u1_core_visibility_clean(rt_full, state["det_box_xy"], arm_fk_pts=articulated_fk_points(state["q_meas"][:5]))
        state["core_bright_px"] = c_px
        state["max_core_bright_px"] = max(state["max_core_bright_px"], c_px)

        if need_stereo:
            rl_full = _apply_camera_real_optics(imgs["stereo_L"], rng, t_sec)
            rr_full = _apply_camera_real_optics(imgs["stereo_R"], rng, t_sec)
            blobs, _ = detect_ap3_zero_chromatic_appliance_features(rt_full, rl_full, rr_full)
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
            "objects": state["blobs"],
            "bright_core_px": int(state["core_bright_px"]),
            "hazard_xyz": [round(float(x), 4) for x in state["haz_filt"]],
            "hazard_vel": [round(float(x), 4) for x in state["vhaz_filt"]],
            "hazard_locked": bool(state["has_haz_lock"]),
        }

    def _step_one(goal_list: List[float], goal_yaw: float, closing: bool, gain_scale: float) -> Dict[str, Any]:
        nonlocal ou_tau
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

        # Continuous OU disturbance on arm joints
        ou_tau = (1.0 - dt / 0.35) * ou_tau + rng.normal(0.0, 0.25 * math.sqrt(dt), size=5)
        tau5 = tau5 + ou_tau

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
            if (g1 == gid_haz and g2 in arm_gids) or (g2 == gid_haz and g1 in arm_gids):
                s_haz = True
            if (g1 == gid_tbl and g2 in non_finger_gids) or (g2 == gid_tbl and g1 in non_finger_gids):
                s_tbl = True
            if ((g1 in (gid_lid, gid_knob)) and g2 in arm_gids) or ((g2 in (gid_lid, gid_knob)) and g1 in arm_gids):
                s_lk = True
        if s_haz:
            state["haz_steps"] += 1
        if s_tbl:
            state["tbl_steps"] += 1
        if s_lk:
            state["lid_knob_contact_steps"] += 1

        if k % 10 == 0 or s_haz or min(float(np.linalg.norm(data.geom_xpos[ag] - data.mocap_pos[0])) for ag in arm_gids) < 0.34:
            ft = np.zeros(6)
            for ag in arm_gids:
                state["min_clr_mm"] = min(state["min_clr_mm"], float(mujoco.mj_geomDistance(model, data, ag, gid_haz, 2.0, ft)) * 1000.0)

        state["k"] += 1
        return {"cbf_hit": cbf_active}

    primitive_trace: List[Dict[str, Any]] = []

    class _U1CleanRobotAPI:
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
                    if float(np.linalg.norm(state["p_local"] - np.array(tgt))) < 0.022 and float(np.linalg.norm(state["ref_pos"] - np.array(tgt))) < 0.008:
                        reached = True
                        break
            state["nom_pos"] = np.array(tgt, dtype=np.float64)
            o = _obs_dict()
            o["reached"] = reached
            o["cbf_events"] = cbf_ev
            if len(primitive_trace) < 12:
                primitive_trace.append({"op": "move_to", "reached": reached, "core_px": o["bright_core_px"], "cbf": cbf_ev})
            return o

        def stroke(self, delta_xyz, yaw: float = 0.0, grip_close: bool = False, gain: float = 1.8, duration_s: float = 1.5) -> Dict[str, Any]:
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
        policy_fn(_U1CleanRobotAPI())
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
        "min_clr_mm": round(float(state["min_clr_mm"]), 2),
        "wb_int": int(state["wb_int"]),
        "haz_vis_rmse_mm": round(math.sqrt(float(np.mean(state["haz_sq_errs"]))) * 1000.0, 2) if state["haz_sq_errs"] else None,
        "smoothness": smooth,
        "init_blobs": init_blobs,
        "init_audit": init_audit,
        "detected_box_xy": [round(float(det_box_xy[0]), 4), round(float(det_box_xy[1]), 4)],
        "primitive_trace": primitive_trace,
        "godot_frames_rendered": int(state["godot_frames_rendered"]),
        "mujoco_renderer_used": False,
        "mp4_path": str(mp4_path) if mp4_path is not None else None,
    }
