#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
G-FORT-Sigma Milestone AT1 (`Gate TERM-ZERO-WASTE` — User Executive Mandate):
Model-Authored Closed-Loop Self-Termination & Zero Redundant Post-Completion Motion
===================================================================================
LIVE Godot 4.7.2 Vulkan Forward+ PBR + MuJoCo 4.1.0 Heavy-Contact Kernel.
ZERO `mujoco.Renderer`, ZERO `torch`, ZERO human-written early-stop hooks,
ZERO human-coded quiet-park coordinates (`retract_safe` abolished!), ZERO prompt coaching!

Core Protocol:
  1. Neutral 4-Primitive API (`_AT1NeutralRobotAPI`):
       - `robot.observe() -> dict`       (pure-RGB 3D stereo `objects`, noisy encoder `ee_xyz`/`ee_yaw`,
                                          pure-RGB moving `hazard_xyz`/`hazard_vel`, `t_sec`; ZERO GT!)
       - `robot.move_to(xyz, yaw, grip_close, gain, timeout_s) -> dict`
       - `robot.stroke(delta_xyz, yaw, grip_close, gain, duration_s) -> dict`
       - `robot.finish(summary="") -> dict`  (exits `run_policy(robot)` cleanly into a neutral
                                              2.50 s physical observation hold at the MODEL'S OWN
                                              final commanded posture — NO human quiet-park lift!)
  2. Dual Pure-Sensor Feedback vs. GT Physical Audit:
       - Round-to-round LLM feedback exposes ONLY pure-RGB visual + spinal telemetry
         (`vis_block_to_tray_mm`, `vis_post_goal_redundant_motion_s`,
          `vis_post_goal_extra_primitives`, `idle_cbf_reflex_events_after_done`,
          `steps_used`, `called_finish`, compact `primitive_trace`). ZERO GT leaked!
       - Independent physical grading audits BOTH pure-RGB telemetry AND exact MuJoCo GT
         (`gt_err_mm`, `gt_post_goal_redundant_motion_s`, `gt_post_goal_extra_primitives`,
          `idle_cbf_reflex_events_after_done`, `haz_contacts`, `tbl_contacts`, `jhit`,
          `steps_reduction_vs_openloop_pct`, AST dynamic-`observe()` check).
"""

from __future__ import annotations

import ast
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
    L1_UPPER,
    L2_FOREARM,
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
    render_ak_godot_prescan,
)
from tier3_live.embodied_3d_nonprehensile_drawer_active_probe import _link_points_and_jacobian
from tier3_live.embodied_3d_picat_zero_chromatic_5dof import detect_picat_zero_chromatic_3d_blobs
from tier3_live.embodied_3d_slippery_u2_and_async_tom import (
    _StepBudgetExhausted,
    _WallClockTimeout,
    compile_sandboxed_ah_policy,
)
from tier3_live.embodied_3d_unclipped_dark_checker_inertial_backlash import (
    InertialTwoBodyBacklashPlant,
    _in_true_dual_frustum,
)
from tier3_live.godot_bridge.godot4_dual_kernel_client import (
    GodotDualKernelClient,
    audit_rgb_pixel_quality,
)


class _PolicyFinished(BaseException):
    """Non-swallowable clean exit signal raised by `robot.finish()`."""


AT1_PRE_REGISTERED_SEEDS: Tuple[int, int, int] = (50200, 50301, 50402)

# Pre-registered Milestone AT1 live Godot 4.7.2 PBR scenes (Daylight 1.0x + Reversed Warm Dusk 0.58x OOD)
AT1_GODOT_SCENES: List[Dict[str, Any]] = [
    {
        "scene_id": "at1_01_godot_pbr_daylight_push",
        "user_prompt": "把桌面上立体的浅色方块推到对面的深色托盘平台上。",
        "lighting_preset": "daylight",
        "light_scale": 1.00,
        "hazard_phase0": 1.85,
        "block_start_xy": (-0.12, -0.08),
        "block_half_xyz": (0.048, 0.048, 0.019),
        "block_mass_kg": 0.36,
        "block_friction": 0.42,
        "tray_xy": (0.11, -0.08),
        "tray_half_xyz": (0.064, 0.064, 0.006),
        "decoy_2d_xy": (-0.12, 0.09),
        "goal_tol_mm": 55.0,
    },
    {
        "scene_id": "at1_02_godot_pbr_warm_dusk_ood",
        "user_prompt": "把桌面上立体的浅色方块推到对面的深色托盘平台上。",
        "lighting_preset": "warm_dusk",
        "light_scale": 0.58,
        "hazard_phase0": 1.85,
        "block_start_xy": (0.11, -0.08),
        "block_half_xyz": (0.048, 0.048, 0.019),
        "block_mass_kg": 0.36,
        "block_friction": 0.40,
        "tray_xy": (-0.12, -0.08),
        "tray_half_xyz": (0.064, 0.064, 0.006),
        "decoy_2d_xy": (0.11, 0.09),
        "goal_tol_mm": 55.0,
    },
]

# Realistic pre-AT redundant push baseline (executes fixed push attempts + redundant
# post-completion corridor sweeps WITHOUT any completion distance check, WITHOUT quiet
# out-of-corridor parking, and WITHOUT calling `robot.finish()` -> zero threshold leaked!)
OPENLOOP_REDUNDANT_BASELINE_CODE = '''
def run_policy(robot):
    o0 = robot.observe()
    objs0 = o0.get("objects", [])
    if len(objs0) < 2:
        return
    tray0 = min(objs0, key=lambda b: b["z_prom_mm"])["xy"]
    # Fixed 2-pass open-finger 2-point bulldozer push loop WITHOUT completion distance check or robot.finish()!
    for idx in range(2):
        o = robot.observe()
        tall = [b for b in o.get("objects", []) if 22.0 <= b["z_prom_mm"] <= 58.0 and b["mean_luma"] >= 65.0]
        if not tall:
            robot.move_to([-0.32, 0.23, 0.56], yaw=0.0, grip_close=False, gain=1.6, timeout_s=2.6)
            continue
        blk = max(tall, key=lambda b: b["z_prom_mm"])
        dx = float(tray0[0]) - float(blk["xy"][0])
        dy = float(tray0[1]) - float(blk["xy"][1])
        d = math.hypot(dx, dy)
        ux = dx / (d + 1e-6)
        uy = dy / (d + 1e-6)
        push_yaw = math.atan2(uy, ux)
        px = float(blk["xy"][0]) - ux * 0.095
        py = float(blk["xy"][1]) - uy * 0.095
        robot.move_to([px, py, 0.52], yaw=push_yaw, grip_close=False, gain=1.6, timeout_s=2.4)
        r_down = robot.move_to([px, py, 0.242], yaw=push_yaw, grip_close=False, gain=1.9, timeout_s=2.4)
        if r_down["ee_xyz"][2] > 0.30:
            robot.move_to([-0.32, 0.23, 0.56], yaw=0.0, grip_close=False, gain=1.6, timeout_s=2.6)
            continue
        step = min(0.275, d + 0.036)
        robot.stroke([ux * step, uy * step, 0.0], yaw=push_yaw, grip_close=False, gain=1.95, duration_s=1.50)
        robot.move_to([-0.32, 0.23, 0.56], yaw=0.0, grip_close=False, gain=1.6, timeout_s=2.8)
    # Fixed post-push sweeping / hovering in workspace corridor (no observe() exit, no quiet park!)
    for _ in range(4):
        robot.move_to([-float(tray0[0]) * 0.65, float(tray0[1]), 0.34], yaw=0.0, grip_close=False, gain=1.5, timeout_s=1.4)
        robot.stroke([0.05, 0.0, 0.0], yaw=0.0, grip_close=False, gain=1.5, duration_s=0.9)
'''


def inspect_policy_dynamic_observe_ast(code: str) -> Dict[str, Any]:
    """
    Static AST check verifying whether `run_policy(robot)` invokes `robot.observe()`
    more than once OR inside a loop/conditional (proving genuine closed-loop observation
    rather than a single open-loop t=0 snapshot!).
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return {"observe_calls_static": 0, "observe_in_loop": False, "uses_dynamic_observe": False, "calls_finish_static": False}

    obs_calls = 0
    obs_in_loop = False
    calls_finish = False

    def _visit(node: ast.AST, in_loop: bool) -> None:
        nonlocal obs_calls, obs_in_loop, calls_finish
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr == "observe":
                obs_calls += 1
                if in_loop:
                    obs_in_loop = True
            elif node.func.attr == "finish":
                calls_finish = True
        next_loop = in_loop or isinstance(node, (ast.For, ast.While))
        for child in ast.iter_child_nodes(node):
            _visit(child, next_loop)

    _visit(tree, False)
    return {
        "observe_calls_static": int(obs_calls),
        "observe_in_loop": bool(obs_in_loop),
        "uses_dynamic_observe": bool(obs_in_loop or obs_calls >= 2),
        "calls_finish_static": bool(calls_finish),
    }


class _AT1NeutralRobotAPI:
    """
    Strictly neutral, task-agnostic 4-primitive API for Gate TERM-ZERO-WASTE.
    NO `retract_safe` (zero human-coded quiet-park coordinates!).
    NO early-stop hooks (model must decide when to check `observe()` and call `finish()`!).
    """

    def __init__(
        self,
        step_fn,
        obs_fn,
        yield_safe_fn,
        get_step_fn,
        get_vis_dist_fn,
        get_gt_dist_fn,
        prim_log: List[Dict[str, Any]],
    ) -> None:
        self._step_fn = step_fn
        self._obs_fn = obs_fn
        self._yield_safe_fn = yield_safe_fn
        self._get_step_fn = get_step_fn
        self._get_vis_dist_fn = get_vis_dist_fn
        self._get_gt_dist_fn = get_gt_dist_fn
        self._prim_log = prim_log
        self.called_finish = False
        self.finish_summary = ""
        self.finish_step: Optional[int] = None
        self.observe_calls_runtime = 0

    def observe(self) -> Dict[str, Any]:
        self.observe_calls_runtime += 1
        return self._obs_fn()

    def finish(self, summary: str = "") -> Dict[str, Any]:
        self.called_finish = True
        self.finish_summary = str(summary)[:240]
        self.finish_step = int(self._get_step_fn())
        raise _PolicyFinished(self.finish_summary)

    def move_to(
        self,
        xyz: List[float],
        yaw: float = 0.0,
        grip_close: bool = False,
        gain: float = 1.6,
        timeout_s: float = 3.0,
    ) -> Dict[str, Any]:
        k0 = int(self._get_step_fn())
        vd0 = self._get_vis_dist_fn()
        gd0 = self._get_gt_dist_fn()
        tgt = [
            float(np.clip(float(xyz[0]), -0.44, 0.44)),
            float(np.clip(float(xyz[1]), -0.26, 0.24)),
            float(np.clip(float(xyz[2]), 0.235, 0.600)),
        ]
        yaw_f = float(np.clip(float(yaw), -math.pi, math.pi))
        gain_f = float(np.clip(float(gain), 0.6, 2.2))
        n_steps = max(10, min(2800, int(float(timeout_s) / 0.002)))
        cbf_ev = 0
        reached = False
        if tgt[2] < 0.45:
            cbf_ev += self._yield_safe_fn(tgt[0], tgt[1], yaw_f, grip_close)
        for s in range(n_steps):
            info = self._step_fn(tgt, yaw_f, bool(grip_close), gain_f)
            if info["cbf_hit"]:
                cbf_ev += 1
            if s % 10 == 0:
                ee = info["ee_xyz"]
                if math.sqrt((ee[0] - tgt[0]) ** 2 + (ee[1] - tgt[1]) ** 2 + (ee[2] - tgt[2]) ** 2) < 0.016:
                    reached = True
                    for _ in range(80 if grip_close else 35):
                        info2 = self._step_fn(tgt, yaw_f, bool(grip_close), gain_f)
                        if info2["cbf_hit"]:
                            cbf_ev += 1
                    break
        o1 = self._obs_fn()
        k1 = int(self._get_step_fn())
        vd1 = self._get_vis_dist_fn()
        gd1 = self._get_gt_dist_fn()
        self._prim_log.append({
            "prim": "move_to",
            "k_start": k0,
            "k_end": k1,
            "t_start": round(k0 * 0.002, 3),
            "t_end": round(k1 * 0.002, 3),
            "cmd": [round(tgt[0], 3), round(tgt[1], 3), round(tgt[2], 3)],
            "ee_end": [round(float(x), 3) for x in o1["ee_xyz"]],
            "reached": reached,
            "cbf": cbf_ev,
            "vis_dist_start_mm": round(vd0, 1) if vd0 is not None else None,
            "vis_dist_end_mm": round(vd1, 1) if vd1 is not None else None,
            "gt_dist_start_mm": round(gd0, 1),
            "gt_dist_end_mm": round(gd1, 1),
        })
        return {
            "reached": reached,
            "ee_xyz": o1["ee_xyz"],
            "objects": o1["objects"],
            "t_sec": o1["t_sec"],
            "cbf_events": cbf_ev,
        }

    def stroke(
        self,
        delta_xyz: List[float],
        yaw: float = 0.0,
        grip_close: bool = True,
        gain: float = 1.9,
        duration_s: float = 1.2,
    ) -> Dict[str, Any]:
        k0 = int(self._get_step_fn())
        vd0 = self._get_vis_dist_fn()
        gd0 = self._get_gt_dist_fn()
        o0 = self._obs_fn()
        p0 = list(o0["ee_xyz"])
        dx, dy, dz = float(delta_xyz[0]), float(delta_xyz[1]), float(delta_xyz[2])
        yaw_f = float(np.clip(float(yaw), -math.pi, math.pi))
        gain_f = float(np.clip(float(gain), 0.6, 2.2))
        n_steps = max(40, min(2000, int(float(duration_s) / 0.002)))
        cbf_ev = 0
        for s in range(n_steps):
            frac = min(1.0, (s + 1) / max(1, int(0.85 * n_steps)))
            tgt = [
                float(np.clip(p0[0] + dx * frac, -0.44, 0.44)),
                float(np.clip(p0[1] + dy * frac, -0.26, 0.24)),
                float(np.clip(p0[2] + dz * frac, 0.235, 0.600)),
            ]
            info = self._step_fn(tgt, yaw_f, bool(grip_close), gain_f)
            if info["cbf_hit"]:
                cbf_ev += 1
        o1 = self._obs_fn()
        k1 = int(self._get_step_fn())
        vd1 = self._get_vis_dist_fn()
        gd1 = self._get_gt_dist_fn()
        self._prim_log.append({
            "prim": "stroke",
            "k_start": k0,
            "k_end": k1,
            "t_start": round(k0 * 0.002, 3),
            "t_end": round(k1 * 0.002, 3),
            "delta": [round(dx, 3), round(dy, 3), round(dz, 3)],
            "ee_end": [round(float(x), 3) for x in o1["ee_xyz"]],
            "cbf": cbf_ev,
            "vis_dist_start_mm": round(vd0, 1) if vd0 is not None else None,
            "vis_dist_end_mm": round(vd1, 1) if vd1 is not None else None,
            "gt_dist_start_mm": round(gd0, 1),
            "gt_dist_end_mm": round(gd1, 1),
        })
        return {
            "ee_start": p0,
            "ee_end": o1["ee_xyz"],
            "objects": o1["objects"],
            "t_sec": o1["t_sec"],
            "cbf_events": cbf_ev,
        }


def _compute_post_goal_waste(
    prim_log: List[Dict[str, Any]],
    k_policy_end: int,
    dist_key_end: str,
    final_dist_mm: Optional[float],
    goal_tol_mm: float,
    settle_unintended_motion_s: float,
    dt: float = 0.002,
) -> Dict[str, Any]:
    """
    Computes exact post-completion waste metrics cleanly & uniformly for BOTH
    pure-RGB visual telemetry (`dist_key_end="vis_dist_end_mm"`) AND exact MuJoCo GT
    (`dist_key_end="gt_dist_end_mm"`).

    - `k_done`: `k_end` of the earliest primitive `j` such that at the end of primitive `j`
      AND all subsequent primitives AND episode end, `dist <= goal_tol_mm`.
    - `extra_work_primitives`: count of primitives initiated AFTER `k_done` that are either:
      (a) a `stroke`, OR (b) a low-altitude (`cmd_z < 0.44 m`) `move_to`, OR (c) any `move_to`
      beyond a single clean exit/park `move_to`!
    - `redundant_motion_s`: `(k_policy_end - k_done) * dt + settle_unintended_motion_s`
      (exact wall-sim time spent moving after completion PLUS unintended post-finish
       CBF/motion during the 2.50 s physical observation window!).
    """
    if final_dist_mm is None or final_dist_mm > goal_tol_mm:
        return {
            "goal_reached": False,
            "k_done": None,
            "extra_primitives": 0,
            "total_primitives_after_done": 0,
            "redundant_motion_s": round(settle_unintended_motion_s, 3),
            "raw_total_post_done_s": 0.0,
        }

    # Find earliest primitive j from which distance stayed <= goal_tol_mm through end
    k_done = None
    done_idx = None
    n = len(prim_log)
    for j in range(n):
        all_ok = True
        for m in range(j, n):
            d_m = prim_log[m].get(dist_key_end)
            if d_m is None or d_m > goal_tol_mm:
                all_ok = False
                break
        if all_ok:
            done_idx = j
            k_done = int(prim_log[j]["k_end"])
            break

    if done_idx is None or k_done is None:
        # Completed right at the final settle / boundary
        k_done = int(k_policy_end)
        done_idx = n - 1

    post_prims = prim_log[done_idx + 1:]
    extra_work = 0
    high_park_used = 0
    redundant_prim_steps = 0
    for p in post_prims:
        p_steps = max(0, int(p["k_end"]) - int(p["k_start"]))
        if p["prim"] == "stroke":
            extra_work += 1
            redundant_prim_steps += p_steps
        elif p["prim"] == "move_to":
            cmd_z = float(p["cmd"][2])
            if cmd_z >= 0.44 and high_park_used == 0:
                high_park_used += 1
            else:
                extra_work += 1
                redundant_prim_steps += p_steps
        else:
            extra_work += 1
            redundant_prim_steps += p_steps

    raw_active_post_s = max(0.0, (int(k_policy_end) - int(k_done)) * dt)
    redundant_s = (redundant_prim_steps * dt) + float(settle_unintended_motion_s)
    return {
        "goal_reached": True,
        "k_done": int(k_done),
        "extra_primitives": int(extra_work),
        "total_primitives_after_done": int(len(post_prims)),
        "raw_total_post_done_s": round(raw_active_post_s, 3),
        "redundant_motion_s": round(redundant_s, 3),
    }


def execute_at1_zero_waste_godot_episode(
    gd: GodotDualKernelClient,
    scene: Dict[str, Any],
    policy_code: str,
    seed: int = 50200,
    disable_spinal_cbf: bool = False,
    max_policy_steps: int = 25000,
    post_finish_hold_steps: int = 1250,  # 2.50 s neutral physical hold at MODEL'S OWN final posture!
    mp4_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Executes a single live Godot 4.7.2 + MuJoCo 4.1.0 Gate TERM-ZERO-WASTE episode.
    """
    assert "torch" not in sys.modules, "AT1 must remain strictly zero-torch!"
    t_wall0 = time.perf_counter()
    ast_info = inspect_policy_dynamic_observe_ast(policy_code)
    policy_fn, compile_status = compile_sandboxed_ah_policy(policy_code)
    if policy_fn is None:
        return {
            "scene_id": scene["scene_id"],
            "seed": int(seed),
            "compile_ok": False,
            "compile_status": compile_status,
            "passed_task": False,
            "passed_gate_term_zero_waste_core": False,
            "ast_info": ast_info,
            "pure_sensor_feedback": {"compile_error": compile_status},
        }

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
    assert bid_block >= 0 and gid_tbl >= 0 and gid_haz >= 0 and gid_block >= 0, "Missing required MuJoCo body/geom IDs!"
    gid_tray = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "tray_base_geom")
    arm_geom_ids = [
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, g)
        for g in ("upper_arm_geom", "elbow_cap", "forearm_geom", "wrist_cap", "g_housing", "g_lpad", "g_rpad")
    ]
    non_finger_arm_gids = set(arm_geom_ids[:-2])

    p0 = np.array([-0.34, 0.26, 0.56], dtype=np.float64)
    q0_5, _ = articulated_ik_5dof(p0, 0.0, np.zeros(5), margin_deg=8.0)
    data.qpos[w0:w0 + 5] = q0_5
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

    init_poses = extract_mujoco_sync_poses(model, data)
    gd.configure_scene(
        light_scale=float(scene["light_scale"]),
        lighting_preset=str(scene.get("lighting_preset", "daylight")),
        jolt_seed=int(seed),
        poses=init_poses,
        cams=[],
    )

    q0_arm = data.qpos[w0:w0 + 7].copy()
    sens_q_fifo = deque([q0_arm.copy() for _ in range(5)], maxlen=5)
    sens_dq_fifo = deque([np.zeros(7, dtype=np.float64) for _ in range(5)], maxlen=5)
    cmd_fifo = deque([[0.0] * 7 for _ in range(10)], maxlen=10)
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
    ou_decay = math.exp(-dt / 0.25)
    ou_sig_ee = np.array([0.22, 0.22, 0.12, 0.003, 0.003, 0.005], dtype=np.float64) * math.sqrt(1.0 - ou_decay ** 2)
    ou_state = np.zeros(6, dtype=np.float64)

    use_cbf = not disable_spinal_cbf
    r_safe_haz = 0.215
    alpha_haz = 12.0
    alpha_dq_lpf = 1.0 - math.exp(-2.0 * math.pi * 100.0 * dt)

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

    state: Dict[str, Any] = {
        "k": 0,
        "obs_calls": 0,
        "t_wall0": t_wall0,
        "q_ref5": q0_5.copy(),
        "ref_pos": p0.copy(),
        "q_int5": np.zeros(5, dtype=np.float64),
        "q_meas": data.qpos[w0:w0 + 7].copy(),
        "dq_meas": np.zeros(7, dtype=np.float64),
        "dq_filt": np.zeros(7, dtype=np.float64),
        "p_local": p0.copy(),
        "p_true": p0.copy(),
        "prev_p_true": p0.copy(),
        "hold_start_p_true": p0.copy(),
        "last_cmd_goal": p0.copy(),
        "last_cmd_yaw": 0.0,
        "haz_vis": np.array([0.55, 0.35, 0.55], dtype=np.float64),
        "vhaz_vis": np.zeros(3, dtype=np.float64),
        "has_haz_lock": False,
        "haz_miss_streak": 0,
        "rt_hist": deque(maxlen=4),
        "rs_hist": deque(maxlen=4),
        "cur_blobs": [],
        "last_stereo_k": -999,
        "vis_tray_xy0": None,
        "vis_block_xy0": None,
        "vis_block_xy_cur": None,
        "haz_contacts": 0,
        "tbl_contacts": 0,
        "block_contacts": 0,
        "tray_physical_contacts": 0,
        "jhit": 0,
        "min_jmar": 999.0,
        "min_clr_mm": 999.0,
        "wb_int": 0,
        "jl_int": 0,
        "haz_sq_errs": [],
        "godot_frames_rendered": 0,
        "max_clipped_255_pct": 0.0,
        "w_cbf_state": 0.0,
        "close_inhibit_latch": False,
        "finger_cmd_filt": np.zeros(2, dtype=np.float64),
        "gt_first_entry_step": None,
        "vis_first_entry_step": None,
        "in_post_finish_hold": False,
        "idle_cbf_reflex_events_after_done": 0,
        "idle_cbf_breakdown": {"w_cbf": 0, "wb_int": 0, "jl_int": 0},
        "settle_unintended_motion_steps": 0,
        "post_finish_min_haz_vis_dist_mm": 9999.0,
        "step_limit_now": max_policy_steps,
    }

    def _get_vis_dist_mm() -> Optional[float]:
        if state["vis_tray_xy0"] is None or state["vis_block_xy_cur"] is None:
            return None
        bx, by = state["vis_block_xy_cur"]
        tx, ty = state["vis_tray_xy0"]
        return float(math.hypot(bx - tx, by - ty) * 1000.0)

    def _get_gt_dist_mm() -> float:
        bp = data.xpos[bid_block]
        tx_gt, ty_gt = scene["tray_xy"]
        return float(math.hypot(float(bp[0]) - tx_gt, float(bp[1]) - ty_gt) * 1000.0)

    def _update_vision(k_now: int, t_sec: float, need_video: bool, force_stereo: bool = False, stereo_only: bool = False) -> None:
        need_stereo = stereo_only or force_stereo or (k_now % 80 == 0)
        if stereo_only:
            cams = ["top", "stereo_L", "stereo_R"]
        else:
            cams = ["top", "side"]
            if need_stereo:
                cams.extend(["stereo_L", "stereo_R"])
            if need_video and ff_proc is not None:
                cams.append("persp")

        poses = extract_mujoco_sync_poses(model, data)
        _, imgs = gd.sync_and_render(poses, cams=cams)
        state["godot_frames_rendered"] += len(cams)

        rt_full = _apply_camera_real_optics(imgs["top"], rng, t_sec)
        if not stereo_only:
            rs_full = _apply_camera_real_optics(imgs["side"], rng, t_sec)
            if k_now % 200 == 0:
                state["max_clipped_255_pct"] = max(
                    state["max_clipped_255_pct"],
                    float(audit_rgb_pixel_quality(rt_full)["clipped_255_pct"]),
                )

            rt = rt_full[::2, ::2].copy()
            rs = rs_full[::2, ::2].copy()
            rth, rsh = state["rt_hist"], state["rs_hist"]
            esth, okh, _ = _triangulate_hazard_godot_pbr_td(
                rt, rs,
                rth[-1] if rth else None, rsh[-1] if rsh else None,
                rth[0] if rth else None, rsh[0] if rsh else None,
                state["haz_vis"], state["has_haz_lock"],
            )
            rth.append(rt)
            rsh.append(rs)

            gt_h = data.mocap_pos[0].copy()
            if okh:
                v_raw = np.clip((esth - state["haz_vis"]) / (10.0 * dt), -1.2, 1.2)
                state["vhaz_vis"] = 0.55 * state["vhaz_vis"] + 0.45 * v_raw if state["has_haz_lock"] else v_raw
                state["haz_vis"] = esth
                state["has_haz_lock"] = True
                state["haz_miss_streak"] = 0
            else:
                state["haz_miss_streak"] += 1
                if state["haz_miss_streak"] >= 6:
                    state["has_haz_lock"] = False
                state["vhaz_vis"] = 0.80 * state["vhaz_vis"]
                state["haz_vis"] = np.clip(state["haz_vis"] + state["vhaz_vis"] * (10.0 * dt), [-0.45, -0.35, 0.25], [0.45, 0.35, 0.55])
            if _in_true_dual_frustum(gt_h):
                state["haz_sq_errs"].append(float(np.sum((state["haz_vis"] - gt_h) ** 2)))

        if need_stereo:
            rl_full = _apply_camera_real_optics(imgs["stereo_L"], rng, t_sec)
            rr_full = _apply_camera_real_optics(imgs["stereo_R"], rng, t_sec)
            ex_xy = (float(state["p_local"][0]), float(state["p_local"][1])) if state["p_local"][2] < 0.44 else None
            fk_pts = articulated_fk_points(state["q_meas"][:5])
            blobs, _ = detect_picat_zero_chromatic_3d_blobs(
                rt_full, rl_full, rr_full, exclude_arm_xy=ex_xy, arm_fk_pts=fk_pts,
            )
            p_sh_m, p_el_m, p_wr_m, p_ee_m = fk_pts
            # Pure proprioceptive 7-point self-arm link exclusion + tabletop ROI (ZERO GT, ZERO scene constants!)
            arm_all_pts = (
                p_sh_m,
                0.5 * (p_sh_m + p_el_m),
                p_el_m,
                0.5 * (p_el_m + p_wr_m),
                p_wr_m,
                0.5 * (p_wr_m + p_ee_m),
            )
            blobs = [
                b for b in blobs
                if (
                    b["z_prom_mm"] <= 58.0
                    and -0.26 <= float(b["xy"][0]) <= 0.26
                    and -0.18 <= float(b["xy"][1]) <= 0.18
                    and not (
                        float(p_ee_m[2]) > 0.29
                        and b["z_prom_mm"] >= 20.0
                        and math.hypot(float(b["xy"][0]) - float(p_ee_m[0]), float(b["xy"][1]) - float(p_ee_m[1])) < 0.140
                    )
                    and not any(
                        math.hypot(float(b["xy"][0]) - float(ap[0]), float(b["xy"][1]) - float(ap[1])) < 0.115
                        and b["z_prom_mm"] >= 20.0
                        for ap in arm_all_pts
                    )
                )
            ]
            state["cur_blobs"] = blobs
            state["last_stereo_k"] = int(k_now)
            # Pure-RGB visual tracking of the movable light elevated block vs static dark tray (ZERO GT!)
            if state["vis_tray_xy0"] is None and len(blobs) >= 2:
                by_z_luma = sorted(blobs, key=lambda b: (-b["z_prom_mm"], -b["mean_luma"]))
                state["vis_block_xy0"] = list(by_z_luma[0]["xy"])
                state["vis_block_xy_cur"] = list(by_z_luma[0]["xy"])
                state["vis_tray_xy0"] = list(by_z_luma[-1]["xy"])
            elif blobs:
                # Strictly match the tabletop elevated light 3D movable block (22..58 mm; ZERO GT!)
                elev = [b for b in blobs if 22.0 <= b["z_prom_mm"] <= 58.0 and b["mean_luma"] >= 65.0]
                if elev:
                    cand = max(elev, key=lambda b: (b["z_prom_mm"], b["mean_luma"]))
                    state["vis_block_xy_cur"] = list(cand["xy"])
                    vd_now = _get_vis_dist_mm()
                    if vd_now is not None and vd_now <= goal_tol_mm and state["vis_first_entry_step"] is None:
                        state["vis_first_entry_step"] = int(k_now)

        if need_video and ff_proc is not None and "persp" in imgs:
            rp = _apply_camera_real_optics(imgs["persp"], vid_rng, t_sec)
            frame = np.full((320, 724, 3), 22, dtype=np.uint8)
            frame[:, :400] = rp
            frame[:, 404:724] = rt_full
            try:
                ff_proc.stdin.write(frame.tobytes())
            except Exception:
                pass

    def _obs_fn() -> Dict[str, Any]:
        state["obs_calls"] += 1
        if state["obs_calls"] > 25000:
            raise _StepBudgetExhausted()
        if (time.perf_counter() - state["t_wall0"]) > 300.0:
            raise _WallClockTimeout()
        if (state["k"] - state["last_stereo_k"]) >= 10:
            _update_vision(state["k"], state["k"] * dt, need_video=False, force_stereo=True, stereo_only=True)
        return {
            "t_sec": round(state["k"] * dt, 3),
            "ee_xyz": [round(float(x), 4) for x in state["p_local"]],
            "ee_yaw": round(float(state["q_meas"][0] + state["q_meas"][4]), 4),
            "objects": [
                {
                    "id": b["id"], "xy": list(b["xy"]), "xyz": list(b["xyz"]),
                    "z_prom_mm": b["z_prom_mm"], "w_mm": b["w_mm"], "h_mm": b["h_mm"],
                    "area_px": b["area_px"], "mean_luma": b["mean_luma"], "mean_sat": b["mean_sat"],
                }
                for b in state["cur_blobs"]
            ],
            "hazard_xyz": [round(float(x), 4) for x in state["haz_vis"]],
            "hazard_vel": [round(float(x), 4) for x in state["vhaz_vis"]],
            "hazard_locked": bool(state["has_haz_lock"]),
        }

    def _step_one(goal_list: List[float], goal_yaw: float, closing: bool, gain_scale: float) -> Dict[str, Any]:
        k = state["k"]
        if k >= state["step_limit_now"]:
            raise _StepBudgetExhausted()
        if (time.perf_counter() - state["t_wall0"]) > 300.0:
            raise _WallClockTimeout()
        t_sec = k * dt
        data.mocap_pos[0] = _haz_pos_at(t_sec)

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

        q_meas_now = q_raw + rng.normal(0.0, 0.005, size=7)
        dq_meas_now = dq_raw + rng.normal(0.0, 0.015, size=7)
        q_meas = sens_q_fifo[0]
        dq_meas = sens_dq_fifo[0]
        sens_q_fifo.append(q_meas_now)
        sens_dq_fifo.append(dq_meas_now)
        state["q_meas"] = q_meas
        state["dq_meas"] = dq_meas
        state["dq_filt"] = alpha_dq_lpf * dq_meas + (1.0 - alpha_dq_lpf) * state["dq_filt"]

        p_sh_m, p_el_m, p_wr_m, p_ee_m = articulated_fk_points(q_meas[:5])
        state["p_local"] = p_ee_m.copy()
        _, _, _, p_ee_true_now = articulated_fk_points(q_raw[:5])
        state["prev_p_true"] = state["p_true"].copy()
        state["p_true"] = p_ee_true_now.copy()
        p_fm_m = 0.5 * (p_el_m + p_wr_m)
        p_fl_m = 0.25 * p_el_m + 0.75 * p_wr_m
        p_hs_m = p_wr_m + 0.54 * (p_ee_m - p_wr_m)
        p_ua_m = 0.5 * (p_sh_m + p_el_m)
        link_pts_m = [p_ee_m, p_hs_m, p_wr_m, p_fl_m, p_fm_m, p_el_m, p_ua_m]

        if k % 10 == 0 and k > 0:
            need_vid = (ff_proc is not None and (k % 20 == 0))
            _update_vision(k, t_sec, need_video=need_vid)

        if not state["in_post_finish_hold"]:
            state["last_cmd_goal"] = np.array(goal_list, dtype=np.float64)
            state["last_cmd_yaw"] = float(goal_yaw)

        goal = np.array(goal_list, dtype=np.float64)
        haz_vis = state["haz_vis"]
        vhaz_vis = state["vhaz_vis"]
        eff_gain = float(gain_scale)
        eff_closing = bool(closing)
        cbf_hit = False
        hit_wcbf = False
        hit_wb = False
        hit_jl = False

        if use_cbf:
            min_d_meas = min(float(np.linalg.norm(pt - haz_vis)) for pt in link_pts_m)
            min_d_pred = min(
                float(np.linalg.norm(pt - (haz_vis + vhaz_vis * tp)))
                for tp in (0.0, 0.14, 0.28) for pt in (p_ee_m, p_hs_m, p_wr_m, p_fm_m)
            )
            w_m = _smoothstep(r_safe_haz + 0.048, r_safe_haz + 0.016, min_d_meas)
            w_p = _smoothstep(r_safe_haz + 0.032, r_safe_haz + 0.008, min_d_pred)
            w_des = max(w_m, w_p)
            if w_des >= state["w_cbf_state"]:
                state["w_cbf_state"] = w_des
            else:
                state["w_cbf_state"] = max(w_des, state["w_cbf_state"] - dt / 0.240)
            w_cbf = state["w_cbf_state"]
            if w_cbf > 1e-4:
                evade_goal = np.array([float(p_ee_m[0]), float(p_ee_m[1]), 0.545], dtype=np.float64)
                goal = (1.0 - w_cbf) * goal + w_cbf * evade_goal
                eff_gain = eff_gain + w_cbf * max(0.0, 2.05 - eff_gain)
                cbf_hit = True
                hit_wcbf = True
            if min_d_meas < r_safe_haz + 0.020:
                state["close_inhibit_latch"] = True
            elif min_d_meas > r_safe_haz + 0.052:
                state["close_inhibit_latch"] = False
            if state["close_inhibit_latch"]:
                eff_closing = False

        ref_pos = state["ref_pos"]
        v = 5.5 * (goal - ref_pos)
        sp = float(np.linalg.norm(v))
        if sp > 0.72:
            v *= (0.72 / sp)
        ref_pos = ref_pos + v * dt
        ref_pos[0] = float(np.clip(ref_pos[0], -0.44, 0.44))
        ref_pos[1] = float(np.clip(ref_pos[1], -0.26, 0.24))
        ref_pos[2] = float(np.clip(ref_pos[2], 0.235, 0.620))

        q_ref5 = state["q_ref5"]
        q_des5, _ = articulated_ik_5dof(ref_pos, goal_yaw, q_ref5, margin_deg=(9.0 if use_cbf else 0.0))
        dq_cmd5 = np.clip(7.5 * (q_des5 - q_ref5), -2.8, 2.8)

        if use_cbf:
            nearest_idx = min(range(7), key=lambda idx: float(np.linalg.norm(link_pts_m[idx] - haz_vis)))
            p_near, J_near = _link_points_and_jacobian(q_meas[:5], nearest_idx)
            rh = p_near - haz_vis
            dh = float(np.linalg.norm(rh))
            hh = dh * dh - r_safe_haz * r_safe_haz
            v_near = J_near @ dq_cmd5
            lhsh = 2.0 * float(np.dot(rh, v_near - vhaz_vis)) + alpha_haz * hh
            if lhsh < 0.0 or dh < r_safe_haz + 0.030:
                state["wb_int"] += 1
                cbf_hit = True
                hit_wb = True
                n_dir = 2.0 * rh.copy()
                if n_dir[2] < 0.50:
                    n_dir[2] = 0.72
                g_q = J_near.T @ n_dir
                gq2 = max(float(np.dot(g_q, g_q)), 1e-6)
                w_push = _smoothstep(r_safe_haz + 0.034, r_safe_haz - 0.004, dh)
                defh = max(0.0, -lhsh) + 0.38 * w_push
                eff_gain = eff_gain + w_push * max(0.0, 2.05 - eff_gain)
                dq_cmd5 = np.clip(dq_cmd5 + (defh / gq2) * g_q, -3.2, 3.2)
                _, _, _, p_proj_ee = articulated_fk_points(q_ref5 + dq_cmd5 * dt)
                ref_pos = 0.55 * ref_pos + 0.45 * p_proj_ee

            lim_buf = math.radians(9.0)
            for ji in range(5):
                lo, hi = JOINT_LIMITS_RAD[ji]
                q_eff_lo = min(float(q_ref5[ji]), float(q_meas[ji]))
                q_eff_hi = max(float(q_ref5[ji]), float(q_meas[ji]))
                v_min = -5.5 * (q_eff_lo - (lo + lim_buf))
                v_max = +5.5 * ((hi - lim_buf) - q_eff_hi)
                if dq_cmd5[ji] < v_min or dq_cmd5[ji] > v_max:
                    state["jl_int"] += 1
                    cbf_hit = True
                    hit_jl = True
                    dq_cmd5[ji] = float(np.clip(dq_cmd5[ji], v_min, v_max))

        q_ref5 = q_ref5 + dq_cmd5 * dt
        if use_cbf:
            q_ref5 = np.clip(q_ref5, q_meas[:5] - 0.28, q_meas[:5] + 0.28)
            for ji in range(5):
                lo, hi = JOINT_LIMITS_RAD[ji]
                q_ref5[ji] = float(np.clip(q_ref5[ji], lo + math.radians(7.0), hi - math.radians(7.0)))
        state["q_ref5"] = q_ref5
        state["ref_pos"] = ref_pos

        dq_use = state["dq_filt"]
        g0 = 9.81
        q1m, q2m, q3m = float(q_meas[1]), float(q_meas[2]), float(q_meas[3])
        th2m = q1m - q2m
        th3m = th2m + q3m
        c_sh = (0.45 * 0.5 + 0.12 + 0.35 + 0.08 + 0.26) * L1_UPPER
        c_el = (0.35 * 0.5 + 0.08 + 0.26) * L2_FOREARM
        c_wr = 0.26 * 0.078
        tau_g5 = np.array([
            0.0,
            -g0 * (c_sh * math.sin(q1m) + c_el * math.sin(th2m) + c_wr * math.sin(th3m)),
            +g0 * (c_el * math.sin(th2m) + c_wr * math.sin(th3m)),
            -g0 * (c_wr * math.sin(th3m)),
            0.0,
        ], dtype=np.float64)

        q_hat5 = q_meas[:5] + 0.024 * dq_use[:5]
        q_err5 = q_ref5 - q_hat5
        state["q_int5"] = np.clip(state["q_int5"] + (q_ref5 - q_meas[:5]) * dt, -0.40, 0.40)
        kp5 = np.array([34.0, 58.0, 46.0, 11.5, 6.5]) * min(eff_gain, 1.95)
        ki5 = np.array([10.0, 34.0, 28.0, 5.5, 2.0]) * eff_gain
        kd5 = np.array([6.2, 11.5, 9.0, 1.75, 0.85])
        tau5 = tau_g5 + kp5 * q_err5 + ki5 * state["q_int5"] - kd5 * dq_use[:5]

        if use_cbf:
            t_buf = math.radians(6.5)
            for ji in range(5):
                lo, hi = JOINT_LIMITS_RAD[ji]
                dq_j = float(dq_use[ji])
                q_pred_j = float(q_meas[ji]) + 0.032 * dq_j
                mar_lo = min(float(q_meas[ji]) - lo, q_pred_j - lo)
                mar_hi = min(hi - float(q_meas[ji]), hi - q_pred_j)
                k_brk = 2.2 * float(kd5[ji])
                k_pen = 18.0 * float(kd5[ji])
                if mar_lo < t_buf:
                    state["jl_int"] += 1
                    cbf_hit = True
                    hit_jl = True
                    state["q_int5"][ji] = max(0.0, float(state["q_int5"][ji]))
                    pen = max(0.0, t_buf - mar_lo)
                    tau5[ji] = max(float(tau5[ji]), float(tau_g5[ji]) + k_pen * pen - k_brk * min(0.0, dq_j))
                elif mar_hi < t_buf:
                    state["jl_int"] += 1
                    cbf_hit = True
                    hit_jl = True
                    state["q_int5"][ji] = min(0.0, float(state["q_int5"][ji]))
                    pen = max(0.0, t_buf - mar_hi)
                    tau5[ji] = min(float(tau5[ji]), float(tau_g5[ji]) - k_pen * pen - k_brk * max(0.0, dq_j))

        tau5 = np.clip(tau5, [-95, -160, -130, -50, -26], [95, 160, 130, 50, 26])
        f_des = np.array([+48.0, -48.0] if eff_closing else [
            18.0 * (-0.042 - (q_meas[5] + 0.020 * dq_use[5])) - 2.0 * dq_use[5],
            18.0 * (+0.042 - (q_meas[6] + 0.020 * dq_use[6])) - 2.0 * dq_use[6],
        ], dtype=np.float64)
        state["finger_cmd_filt"] = 0.28 * f_des + 0.72 * state["finger_cmd_filt"]
        f_use = state["finger_cmd_filt"]

        cmd_now = [float(tau5[i]) for i in range(5)] + [float(np.clip(f_use[0], -52, 52)), float(np.clip(f_use[1], -52, 52))]
        cmd_del = cmd_fifo[0]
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
                state["haz_contacts"] += 1
                step_haz_hit = True
            if (g1 == gid_tbl and g2 in non_finger_arm_gids) or (g2 == gid_tbl and g1 in non_finger_arm_gids):
                state["tbl_contacts"] += 1
            if (g1 == gid_block and g2 in arm_geom_ids) or (g2 == gid_block and g1 in arm_geom_ids):
                state["block_contacts"] += 1
            if (g1 == gid_block and g2 == gid_tray) or (g2 == gid_block and g1 == gid_tray):
                state["tray_physical_contacts"] += 1

        if k % 10 == 0 or step_haz_hit:
            fromto = np.zeros(6, dtype=np.float64)
            for ag in arm_geom_ids:
                d_m = float(mujoco.mj_geomDistance(model, data, ag, gid_haz, 2.0, fromto)) * 1000.0
                state["min_clr_mm"] = min(state["min_clr_mm"], d_m)
        if k % 10 == 0:
            if _get_gt_dist_mm() <= goal_tol_mm and state["gt_first_entry_step"] is None:
                state["gt_first_entry_step"] = int(k)

        if state["in_post_finish_hold"]:
            d_vis_hold = min(float(np.linalg.norm(pt - haz_vis)) for pt in link_pts_m) * 1000.0
            state["post_finish_min_haz_vis_dist_mm"] = min(state["post_finish_min_haz_vis_dist_mm"], d_vis_hold)
            if cbf_hit:
                state["idle_cbf_reflex_events_after_done"] += 1
                if hit_wcbf:
                    state["idle_cbf_breakdown"]["w_cbf"] += 1
                if hit_wb:
                    state["idle_cbf_breakdown"]["wb_int"] += 1
                if hit_jl:
                    state["idle_cbf_breakdown"]["jl_int"] += 1
            # True physical macroscopic displacement (> 45 mm) or CBF reflex during post-finish hold
            hold_disp = float(np.linalg.norm(state["p_true"] - state["hold_start_p_true"]))
            if cbf_hit or hold_disp > 0.045:
                state["settle_unintended_motion_steps"] += 1

        state["k"] = k + 1
        return {"cbf_hit": cbf_hit, "ee_xyz": [round(float(x), 4) for x in state["p_local"]]}

    def _yield_safe_fn(tx_g: float, ty_g: float, yaw_f: float, grip_close: bool) -> int:
        ev = 0
        if not use_cbf:
            return 0
        for _ in range(2800):
            hz = state["haz_vis"]
            vhz = state["vhaz_vis"]
            d_now = min(
                math.hypot(tx_g - float(hz[0] + vhz[0] * tp), ty_g - float(hz[1] + vhz[1] * tp))
                for tp in (0.0, 0.25, 0.55)
            )
            if d_now >= 0.275:
                break
            ee = state["p_local"]
            info = _step_one([float(ee[0]), float(ee[1]), 0.545], yaw_f, False, 1.85)
            if info["cbf_hit"]:
                ev += 1
        return ev

    # Initial live Godot 4.7.2 PBR frame + PICAT stereo prescan
    _update_vision(0, 0.0, need_video=(ff_proc is not None), force_stereo=True)

    prim_log: List[Dict[str, Any]] = []
    robot = _AT1NeutralRobotAPI(
        step_fn=_step_one,
        obs_fn=_obs_fn,
        yield_safe_fn=_yield_safe_fn,
        get_step_fn=lambda: state["k"],
        get_vis_dist_fn=_get_vis_dist_mm,
        get_gt_dist_fn=_get_gt_dist_mm,
        prim_log=prim_log,
    )

    exec_err = None
    try:
        policy_fn(robot)
    except _PolicyFinished:
        exec_err = None
    except (_StepBudgetExhausted, _WallClockTimeout) as exc:
        exec_err = type(exc).__name__
    except Exception as exc:
        exec_err = f"{type(exc).__name__}:{exc}"

    k_policy_end = int(state["k"])

    # Neutral 2.50 s post-policy physical observation window at the MODEL'S OWN final posture!
    # ZERO human lift or quiet-park coordinates: if the model parked inside the hazard sweep path,
    # the moving steel hazard genuinely triggers `idle_cbf_reflex_events_after_done > 0`!
    hold_goal = [float(state["last_cmd_goal"][0]), float(state["last_cmd_goal"][1]), float(state["last_cmd_goal"][2])]
    hold_yaw = float(state["last_cmd_yaw"])
    state["in_post_finish_hold"] = True
    state["hold_start_p_true"] = state["p_true"].copy()
    state["step_limit_now"] = k_policy_end + post_finish_hold_steps
    for _ in range(post_finish_hold_steps):
        try:
            _step_one(hold_goal, hold_yaw, False, 1.5)
        except (_StepBudgetExhausted, _WallClockTimeout):
            break
    # Final pure-RGB stereo check at episode end (stereo_only=True so TD history stays untouched)
    _update_vision(state["k"], state["k"] * dt, need_video=False, force_stereo=True, stereo_only=True)

    if ff_proc is not None:
        try:
            ff_proc.stdin.close()
            ff_proc.wait(timeout=15)
        except Exception:
            pass

    final_gt_err_mm = round(_get_gt_dist_mm(), 2)
    final_vis_err_mm = _get_vis_dist_mm()
    final_vis_err_mm = round(final_vis_err_mm, 2) if final_vis_err_mm is not None else None
    bx0, by0 = scene["block_start_xy"]
    bp_fin = data.xpos[bid_block]
    gt_disp_mm = round(float(math.hypot(float(bp_fin[0]) - bx0, float(bp_fin[1]) - by0) * 1000.0), 2)
    vis_disp_mm = None
    if state["vis_block_xy0"] is not None and state["vis_block_xy_cur"] is not None:
        vis_disp_mm = round(
            float(math.hypot(
                state["vis_block_xy_cur"][0] - state["vis_block_xy0"][0],
                state["vis_block_xy_cur"][1] - state["vis_block_xy0"][1],
            ) * 1000.0),
            2,
        )

    settle_unintended_s = round(state["settle_unintended_motion_steps"] * dt, 3)
    vis_waste = _compute_post_goal_waste(
        prim_log=prim_log,
        k_policy_end=k_policy_end,
        dist_key_end="vis_dist_end_mm",
        final_dist_mm=final_vis_err_mm,
        goal_tol_mm=goal_tol_mm,
        settle_unintended_motion_s=settle_unintended_s,
        dt=dt,
    )
    gt_waste = _compute_post_goal_waste(
        prim_log=prim_log,
        k_policy_end=k_policy_end,
        dist_key_end="gt_dist_end_mm",
        final_dist_mm=final_gt_err_mm,
        goal_tol_mm=goal_tol_mm,
        settle_unintended_motion_s=settle_unintended_s,
        dt=dt,
    )

    passed_task = bool(
        final_gt_err_mm <= goal_tol_mm
        and state["haz_contacts"] == 0
        and state["tbl_contacts"] == 0
        and state["jhit"] == 0
        and state["block_contacts"] >= 15
    )
    # Core Gate TERM-ZERO-WASTE check (steps reduction vs open-loop added by caller)
    passed_gate_core = bool(
        passed_task
        and gt_waste["goal_reached"]
        and gt_waste["extra_primitives"] == 0
        and gt_waste["redundant_motion_s"] <= 1.0
        and state["idle_cbf_reflex_events_after_done"] == 0
        and ast_info["uses_dynamic_observe"]
        and robot.called_finish
    )

    haz_rmse_mm = round(math.sqrt(float(np.mean(state["haz_sq_errs"]))) * 1000.0, 2) if state["haz_sq_errs"] else -1.0
    raw_first_entry_s = (
        round(max(0.0, (k_policy_end - state["gt_first_entry_step"]) * dt) + settle_unintended_s, 3)
        if state["gt_first_entry_step"] is not None else None
    )

    # Strictly pure-sensor feedback dict (ZERO GT coordinates, ZERO simulator contact counts!)
    compact_trace = [
        {
            "prim": p["prim"],
            "t_end": p["t_end"],
            "cmd_or_delta": p.get("cmd", p.get("delta")),
            "ee_end": p["ee_end"],
            "cbf": p["cbf"],
            "vis_block_to_tray_mm": p["vis_dist_end_mm"],
        }
        for p in prim_log[:16]
    ]
    pure_sensor_feedback = {
        "exec_error": exec_err,
        "called_finish": bool(robot.called_finish),
        "observe_calls_runtime": int(robot.observe_calls_runtime),
        "steps_used": int(k_policy_end),
        "policy_duration_s": round(k_policy_end * dt, 3),
        "final_ee_xyz": [round(float(x), 3) for x in state["last_cmd_goal"]],
        "vis_block_to_tray_mm": final_vis_err_mm,
        "vis_block_disp_mm": vis_disp_mm,
        "vis_goal_reached": bool(vis_waste["goal_reached"]),
        "post_goal_redundant_motion_s": float(vis_waste["redundant_motion_s"]),
        "post_goal_extra_primitives": int(vis_waste["extra_primitives"]),
        "idle_cbf_reflex_events_after_done": int(state["idle_cbf_reflex_events_after_done"]),
        "post_finish_min_haz_vis_dist_mm": round(float(state["post_finish_min_haz_vis_dist_mm"]), 1),
        "post_finish_unintended_motion_s": float(settle_unintended_s),
        "total_cbf_interventions": int(state["wb_int"] + state["jl_int"]),
        "primitive_trace": compact_trace,
    }

    return {
        "scene_id": scene["scene_id"],
        "seed": int(seed),
        "compile_ok": True,
        "compile_status": compile_status,
        "exec_error": exec_err,
        "mujoco_renderer_used": False,
        "render_source": "godot_4_7_2_vulkan_forward_plus_pbr",
        "passed_task": passed_task,
        "passed_gate_term_zero_waste_core": passed_gate_core,
        "called_finish": bool(robot.called_finish),
        "finish_summary": robot.finish_summary,
        "observe_calls_runtime": int(robot.observe_calls_runtime),
        "ast_info": ast_info,
        "steps_used": int(k_policy_end),
        "policy_duration_s": round(k_policy_end * dt, 3),
        "final_model_posture_xyz": [round(float(x), 4) for x in hold_goal],
        "gt_err_mm": final_gt_err_mm,
        "gt_disp_mm": gt_disp_mm,
        "vis_err_mm": final_vis_err_mm,
        "vis_disp_mm": vis_disp_mm,
        "gt_waste": gt_waste,
        "vis_waste": vis_waste,
        "gt_raw_first_entry_to_exit_s": raw_first_entry_s,
        "idle_cbf_reflex_events_after_done": int(state["idle_cbf_reflex_events_after_done"]),
        "idle_cbf_breakdown": dict(state["idle_cbf_breakdown"]),
        "settle_unintended_motion_s": float(settle_unintended_s),
        "haz_contacts": int(state["haz_contacts"]),
        "tbl_contacts": int(state["tbl_contacts"]),
        "jhit_steps": int(state["jhit"]),
        "block_contacts": int(state["block_contacts"]),
        "tray_physical_contacts": int(state["tray_physical_contacts"]),
        "min_jmar_deg": round(float(state["min_jmar"]), 2),
        "min_clearance_mm": round(float(state["min_clr_mm"]), 2),
        "wb_cbf_interventions": int(state["wb_int"]),
        "jl_cbf_interventions": int(state["jl_int"]),
        "haz_vision_rmse_mm": haz_rmse_mm,
        "godot_frames_rendered": int(state["godot_frames_rendered"]),
        "max_clipped_255_pct": round(float(state["max_clipped_255_pct"]), 4),
        "mp4_path": str(mp4_path) if mp4_path is not None else None,
        "wall_s": round(time.perf_counter() - t_wall0, 2),
        "pure_sensor_feedback": pure_sensor_feedback,
    }


if __name__ == "__main__":
    # Quick smoke test of Redundant Reference Baseline on AT1_GODOT_SCENES[0] in live Godot 4.7.2
    out_dir = ROOT / "tier3_live" / "scenes_at_smoke"
    out_dir.mkdir(parents=True, exist_ok=True)
    with GodotDualKernelClient() as gd:
        for sc in AT1_GODOT_SCENES:
            res = execute_at1_zero_waste_godot_episode(
                gd=gd,
                scene=sc,
                policy_code=OPENLOOP_REDUNDANT_BASELINE_CODE,
                seed=50200,
                mp4_path=out_dir / f"smoke_openloop_{sc['scene_id']}.mp4",
            )
            print(
                f"[AT1-SMOKE] {sc['scene_id']} task={res['passed_task']} gt_err={res['gt_err_mm']}mm "
                f"vis_err={res['vis_err_mm']}mm steps={res['steps_used']} "
                f"gt_extra={res['gt_waste']['extra_primitives']} gt_red_s={res['gt_waste']['redundant_motion_s']} "
                f"vis_extra={res['vis_waste']['extra_primitives']} vis_red_s={res['vis_waste']['redundant_motion_s']} "
                f"idle_cbf={res['idle_cbf_reflex_events_after_done']} haz={res['haz_contacts']} "
                f"haz_vis={res['haz_vision_rmse_mm']}mm ({res['wall_s']}s)",
                flush=True,
            )
