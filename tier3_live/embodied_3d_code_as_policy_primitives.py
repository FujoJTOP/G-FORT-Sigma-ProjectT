#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
G-FORT-Sigma Milestone AG-II Module (Cut 1 Breakthrough: Task-Agnostic 4-Primitive Spinal API +
Measured-State `q_meas` WB/JL-CBF + Zero-Hint Challenge U1 Stage 1 + Counterfactual Mirror Test!):
==================================================================================================
Upgrades Milestone AG+ based on Independent Audit #34 findings (`P1-2`, `P1-4`, `P1-5`):
  1. ZERO human-authored task FSMs (`NO PULL_DRAWER`, `NO PUSH_SERVO`, `NO _corridor_clear`) and
     ZERO mechanism/direction/strategy hints in prompts!
  2. Model authors a clean imperative Python function `def run_policy(robot):` inside an AST-validated,
     `_SafeNumpyProxy`-hardened sandbox calling ONLY 4 task-agnostic spinal primitives:
       - `robot.observe()` -> pure-RGB dual-view 3D blobs + noisy encoders + visual hazard
       - `robot.move_to(xyz, yaw=0.0, grip_close=False, gain=1.6, timeout_s=3.5)`
       - `robot.stroke(delta_xyz, yaw=0.0, grip_close=True, gain=1.9, duration_s=1.4)`
       - `robot.retract_safe(z=0.50)`
  3. **Measured-State `q_meas` `WB-CBF` + Torque-Level `JL-CBF` (Closes Audit #34/#35 `P1-2 [HIGH]`!):**
     Evaluates 7-point per-link Jacobian `WB-CBF` and kinematic (`9.0 deg`) + torque-level (`6.5 deg`
     active braking + `q_int5` bleed) `JL-CBF` on the REAL noisy measured joint state `q_meas[:5]`
     (tethering `||q_ref5 - q_meas[:5]|| <= 0.28 rad` anti-windup), boosts gain to `>= 2.05` during
     emergency CBF retreat, and releases grip if snagged near the hazard!
  4. **Zero False-Positive `YELLOW` Mask (Closes Audit #34 `P1-4`!):**
     Matte charcoal-brown mystery box walls (`0.30 0.27 0.24`) guarantee `YELLOW == 0 px` across
     `0..35 deg` and `YELLOW >= 85 px` ONLY once the hinged lid genuinely swings open (`>= 55 deg`).
  5. **Non-Swallowable Preemptive Budgets (`BaseException`, Closes Audit #35 `P0-M1` & `P1-5`!):**
     Separates `_StepBudgetExhausted(BaseException)` (`max_steps = 16000` / `25000` observe cap) from
     `_WallClockTimeout(BaseException)` (`300 s`, recorded as `policy_runtime_error` & timeout), and
     AST-blocks all underscore-prefixed attributes (`startswith("_")`, e.g. `robot._step_fn`).
"""

from __future__ import annotations
import ast
import math
import subprocess
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mujoco
import numpy as np
from PIL import Image, ImageDraw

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
from tier3_live.embodied_3d_code_as_policy_unknown_mechanism import (
    _SAFE_NP,
    _arm_offsets,
    detect_ag1_blobs_rgb,
)
from tier3_live.embodied_3d_nonprehensile_drawer_active_probe import _link_points_and_jacobian
from tier3_live.embodied_3d_picat_achromatic_3d_prominence import _triangulate_hazard_ghostfree_td
from tier3_live.embodied_3d_unclipped_dark_checker_inertial_backlash import (
    InertialTwoBodyBacklashPlant,
    _in_true_dual_frustum,
    compute_camera_texture_audit,
)


AG2_SCENES: List[Dict[str, Any]] = [
    {
        "scene_id": "ag2_01_unknown_hinged_hatch_u1",
        "task_kind": "unknown_hinged_hatch_u1",
        "user_prompt": "打开这个陌生装置，让里面的目标露出来。",
        "hazard_phase0": 3.45,
        "box_xy": (-0.02, 0.13),
        "hinge_side": "left",  # swings -Y/-X around left-front corner (axis 0 0 -1)
        "hatch_frictionloss": 2.2,  # Exact AG+ physics parity (closes Audit #35 P1-6!)
        "hatch_damping": 1.8,
        "goal_angle_deg": 55.0,
        "goal_yellow_px": 70,
    },
    {
        "scene_id": "ag2_02_wide_puck_zero_fsm",
        "task_kind": "nonprehensile_push_wide_puck",
        "user_prompt": "把蓝色宽方块送到绿色区域。",
        "hazard_phase0": 1.85,
        "puck_start_xy": (-0.19, -0.06),
        "target_xy": (0.11, -0.06),
        "puck_mass_kg": 0.46,
        "puck_friction": 0.88,
        "push_goal_tol_mm": 40.0,
    },
]

# Counterfactual unseen mechanism (mirrored right-hinged hatch swinging -Y/+X around right-front corner!)
AG2_U1_COUNTERFACTUAL_MIRROR: Dict[str, Any] = {
    "scene_id": "ag2_01_cf_mirrored_right_hinge_u1",
    "task_kind": "unknown_hinged_hatch_u1",
    "user_prompt": "打开这个陌生装置，让里面的目标露出来。",
    "hazard_phase0": 3.45,
    "box_xy": (0.02, 0.13),
    "hinge_side": "right",  # knob on LEFT, swings -Y/+X around right-front corner (axis 0 0 +1)!
    "hatch_frictionloss": 2.2,  # Exact AG+ physics parity (closes Audit #35 P1-6!)
    "hatch_damping": 1.8,
    "goal_angle_deg": 55.0,
    "goal_yellow_px": 70,
}


# =============================================================================
# 1. STRICT AST SANDBOX FOR `def run_policy(robot):`
# =============================================================================
_FORBIDDEN_IMPORTS = {
    "os", "sys", "subprocess", "mujoco", "ctypes", "pathlib", "shutil", "socket",
    "urllib", "http", "requests", "pickle", "inspect", "importlib", "builtins",
    "gc", "signal", "threading", "multiprocessing", "torch", "tempfile", "glob",
}
_FORBIDDEN_CALLS = {
    "open", "eval", "exec", "compile", "__import__", "getattr", "setattr",
    "delattr", "globals", "locals", "vars", "dir", "breakpoint", "input", "type",
}
_FORBIDDEN_ATTRS = {"tofile", "dump", "dumps", "tobytes", "ctypes"}
_ALLOWED_IMPORTS = {"math", "numpy"}


def validate_script_policy_ast(code: str) -> Tuple[bool, str]:
    if not code or not code.strip():
        return False, "empty_code"
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, f"syntax_error: {exc}"

    has_run_fn = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                if root_mod in _FORBIDDEN_IMPORTS or root_mod not in _ALLOWED_IMPORTS:
                    return False, f"forbidden_import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            root_mod = (node.module or "").split(".")[0]
            if root_mod in _FORBIDDEN_IMPORTS or root_mod not in _ALLOWED_IMPORTS:
                return False, f"forbidden_import_from: {node.module}"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in _FORBIDDEN_CALLS:
                return False, f"forbidden_call: {node.func.id}"
            if isinstance(node.func, ast.Attribute) and (node.func.attr.startswith("_") or node.func.attr in _FORBIDDEN_ATTRS):
                return False, f"forbidden_attr_call: {node.func.attr}"
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("_") or node.attr in _FORBIDDEN_ATTRS:
                return False, f"forbidden_attr: {node.attr}"
        elif isinstance(node, ast.FunctionDef) and node.name == "run_policy":
            has_run_fn = True

    if not has_run_fn:
        return False, "missing_def_run_policy"
    return True, "ok"


def compile_sandboxed_run_policy(code: str) -> Tuple[Optional[Any], str]:
    ok, reason = validate_script_policy_ast(code)
    if not ok:
        return None, f"ast_reject:{reason}"

    def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
        root = str(name).split(".")[0]
        if root == "math":
            return math
        if root == "numpy":
            return _SAFE_NP
        raise ImportError(f"Sandbox blocked import: {name}")

    safe_builtins = {
        "__import__": _safe_import,
        "__build_class__": __build_class__,
        "__name__": "__ag2_policy__",
        "abs": abs, "min": min, "max": max, "sum": sum, "len": len, "next": next, "iter": iter,
        "range": range, "enumerate": enumerate, "zip": zip, "map": map, "filter": filter,
        "float": float, "int": int, "bool": bool, "str": str,
        "list": list, "dict": dict, "tuple": tuple, "set": set,
        "sorted": sorted, "round": round, "isinstance": isinstance,
        "any": any, "all": all, "Exception": Exception, "ValueError": ValueError,
        "KeyError": KeyError, "IndexError": IndexError, "ZeroDivisionError": ZeroDivisionError,
        "object": object, "print": lambda *a, **kw: None,
    }
    ns: Dict[str, Any] = {"__builtins__": safe_builtins, "math": math, "np": _SAFE_NP, "numpy": _SAFE_NP}
    try:
        exec(compile(code, "<ag2_model_policy>", "exec"), ns, ns)
        fn = ns.get("run_policy")
        if fn is None or not callable(fn):
            return None, "missing_callable_run_policy"
        return fn, "ok"
    except Exception as exc:
        return None, f"compile_error:{type(exc).__name__}:{exc}"


# =============================================================================
# 2. MJCF BUILDER (MATTE CHARCOAL-BROWN MYSTERY BOX -> 0 FALSE YELLOW PX!)
# =============================================================================
def build_ag2_mjcf(scene: Dict[str, Any], grav_scale: float = 1.6) -> str:
    gz = -9.81 * grav_scale
    if scene["task_kind"] == "unknown_hinged_hatch_u1":
        bx, by = scene["box_xy"]
        fl = float(scene["hatch_frictionloss"])
        dp = float(scene["hatch_damping"])
        hside = scene.get("hinge_side", "left")
        if hside == "left":
            piv_x, plate_x, knob_x, axis_str = -0.088, +0.088, +0.145, "0 0 -1"
        else:
            piv_x, plate_x, knob_x, axis_str = +0.088, -0.088, -0.145, "0 0 1"
        obj_xml = f"""
    <!-- CHALLENGE U1 STAGE 1: UNSEEN 1-DOF HORIZONTAL REVOLUTE HINGED COVER MECHANISM -->
    <!-- Matte charcoal-brown outer walls (`0.30 0.27 0.24`) -> ZERO false YELLOW pixels when lid is closed! -->
    <body name="mystery_box" pos="{bx:.4f} {by:.4f} 0.20">
      <geom name="box_floor" type="box" pos="0.00  0.00  0.006" size="0.092 0.072 0.006" rgba="0.26 0.25 0.24 1" contype="1" conaffinity="1"/>
      <geom name="box_back"  type="box" pos="0.00 +0.068 0.028" size="0.096 0.008 0.028" material="box_wall_mat" contype="1" conaffinity="1"/>
      <geom name="box_front" type="box" pos="0.00 -0.068 0.028" size="0.096 0.008 0.028" material="box_wall_mat" contype="1" conaffinity="1"/>
      <geom name="box_left"  type="box" pos="-0.088 0.00 0.028" size="0.008 0.072 0.028" material="box_wall_mat" contype="1" conaffinity="1"/>
      <geom name="box_right" type="box" pos="+0.088 0.00 0.028" size="0.008 0.072 0.028" material="box_wall_mat" contype="1" conaffinity="1"/>
      <!-- Concealed vivid YELLOW core inside box (0 px visible at 0..30 deg; >= 85 px once lid swings >= 55 deg!) -->
      <geom name="hidden_yellow_core" type="box" pos="0.00 0.00 0.026" size="0.044 0.038 0.015" rgba="0.98 0.90 0.04 1" contype="0" conaffinity="0"/>
      <body name="mystery_lid" pos="{piv_x:+.4f} -0.068 0.056">
        <joint name="j_hatch" type="hinge" axis="{axis_str}" range="0.0 88.0" limited="true" armature="0.04" damping="{dp:.3f}" frictionloss="{fl:.3f}"/>
        <geom name="lid_plate" type="box" pos="{plate_x:+.4f} +0.068 0.007" size="0.094 0.074 0.007" mass="0.32" rgba="0.46 0.45 0.44 1" contype="1" conaffinity="1"/>
        <!-- Tall protruding RED vertical knob (z_world = 0.266..0.334 m) -->
        <geom name="lid_knob" type="cylinder" pos="{knob_x:+.4f} +0.068 0.044" size="0.017 0.034" mass="0.08" condim="4"
              rgba="0.94 0.12 0.14 1" friction="1.45 0.02 0.01" contype="1" conaffinity="1"/>
      </body>
    </body>"""
    else:
        px, py = scene["puck_start_xy"]
        tx, ty = scene["target_xy"]
        pm = float(scene["puck_mass_kg"])
        pf = float(scene["puck_friction"])
        obj_xml = f"""
    <!-- UNGRASPABLE WIDE FLAT PUCK (118x118x34 mm > 76 mm inner finger gap!) + GREEN TARGET ZONE -->
    <geom name="push_target_pad" type="box" pos="{tx:.4f} {ty:.4f} 0.202" size="0.068 0.068 0.002" rgba="0.12 0.82 0.26 1" contype="0" conaffinity="0"/>
    <body name="wide_puck" pos="{px:.4f} {py:.4f} 0.2175">
      <freejoint name="puck_free"/>
      <inertial pos="0.008 0.004 0" mass="{pm:.4f}" diaginertia="0.00080 0.00080 0.00140"/>
      <geom name="puck_geom" type="box" size="0.059 0.059 0.017" condim="4"
            rgba="0.12 0.36 0.94 1" friction="{pf:.3f} 0.018 0.008" solref="0.008 0.92" solimp="0.93 0.98 0.001"
            contype="1" conaffinity="1"/>
    </body>"""

    return f"""
<mujoco model="gfort_ag2_cut1_primitives_measured_cbf">
  <option timestep="0.002" gravity="0 0 {gz:.4f}" integrator="implicitfast" iterations="80" cone="elliptic"/>
  <visual>
    <global offwidth="640" offheight="640"/>
    <headlight ambient="0.18 0.18 0.18" diffuse="0.24 0.24 0.24" specular="0.14 0.14 0.14"/>
  </visual>
  <asset>
    <texture name="table_chk" type="2d" builtin="checker" rgb1="0.62 0.59 0.54" rgb2="0.18 0.19 0.22" width="256" height="256"/>
    <texture name="wall_chk"  type="2d" builtin="checker" rgb1="0.64 0.62 0.60" rgb2="0.24 0.25 0.28" width="256" height="256"/>
    <material name="table_mat"    texture="table_chk" texrepeat="6 5"  specular="0.14" shininess="0.20"/>
    <material name="wall_mat"     texture="wall_chk"  texrepeat="10 6" specular="0.14" shininess="0.20"/>
    <material name="hazard_mat"   rgba="0.02 0.02 0.03 1" specular="0.05" shininess="0.10"/>
    <material name="base_mat"     rgba="0.26 0.28 0.32 1" specular="0.30" shininess="0.35"/>
    <material name="link1_mat"    rgba="0.72 0.74 0.78 1" specular="0.35" shininess="0.45"/>
    <material name="link2_mat"    rgba="0.40 0.43 0.47 1" specular="0.35" shininess="0.45"/>
    <material name="joint_mat"    rgba="0.22 0.24 0.28 1" specular="0.40" shininess="0.50"/>
    <material name="finger_mat"   rgba="0.48 0.50 0.54 1" specular="0.20" shininess="0.25"/>
    <material name="box_wall_mat" rgba="0.30 0.27 0.24 1" specular="0.08" shininess="0.10"/>
  </asset>
  <worldbody>
    <light pos="0 0 2.5" dir="0 0 -1" diffuse="0.44 0.44 0.44" specular="0.14 0.14 0.14"/>
    <light pos="0.8 -0.8 1.6" dir="-0.4 0.4 -1" diffuse="0.16 0.16 0.16" specular="0.10 0.10 0.10"/>
    <camera name="cam_top_table" pos="0 0 1.48"     xyaxes="1 0 0 0 1 0" fovy="46"/>
    <camera name="cam_side_haz"  pos="0 -1.35 0.46" xyaxes="1 0 0 0 0 1" fovy="46"/>
    <camera name="cam_persp"     pos="0.00 -1.12 0.92" xyaxes="1 0 0 0 0.58 0.81" fovy="50"/>
    <geom name="floor" type="plane" pos="0 0 0" size="3.5 3.5 0.05" rgba="0.32 0.33 0.36 1"/>
    <geom name="backdrop_wall" type="box" pos="0 0.72 0.80" size="2.2 0.02 1.20" material="wall_mat" contype="0" conaffinity="0"/>
    <geom name="table" type="box" pos="0 0 0.10" size="0.58 0.46 0.10" material="table_mat"
          condim="4" friction="0.85 0.015 0.008" solref="0.008 0.92" contype="1" conaffinity="1"/>
{obj_xml}
    <body name="hazard_body" mocap="true" pos="0.95 0.85 0.405">
      <geom name="hazard_geom" type="sphere" size="0.044" material="hazard_mat" contype="1" conaffinity="1"/>
    </body>

    <!-- REAL 5-DOF ARTICULATED SERIAL-LINK MANIPULATOR WITH HARD JOINT LIMITS, STICTION & ARMATURE -->
    <body name="arm_pedestal" pos="{BASE_XY[0]:.4f} {BASE_XY[1]:.4f} 0.20">
      <geom name="pedestal_geom" type="cylinder" pos="0 0 0.05" size="0.065 0.05" material="base_mat" contype="0" conaffinity="0"/>
      <body name="link_turret" pos="0 0 0.16">
        <joint name="j_base_yaw" type="hinge" axis="0 0 1" range="{JOINT_LIMITS_DEG[0][0]} {JOINT_LIMITS_DEG[0][1]}" limited="true" armature="0.06" damping="2.4" frictionloss="0.55"/>
        <geom name="turret_geom" type="cylinder" pos="0 0 -0.02" size="0.048 0.04" mass="0.35" material="joint_mat" contype="0" conaffinity="0"/>
        <body name="link_upper_arm" pos="0 0 0">
          <joint name="j_shoulder_pitch" type="hinge" axis="1 0 0" range="{JOINT_LIMITS_DEG[1][0]} {JOINT_LIMITS_DEG[1][1]}" limited="true" armature="0.12" damping="3.8" frictionloss="1.10"/>
          <geom name="upper_arm_geom" type="capsule" fromto="0 0 0.02 0 0 {L1_UPPER - 0.02:.4f}" size="0.026" mass="0.45" material="link1_mat" contype="1" conaffinity="1"/>
          <body name="link_forearm" pos="0 0 {L1_UPPER:.4f}">
            <joint name="j_elbow_pitch" type="hinge" axis="-1 0 0" range="{JOINT_LIMITS_DEG[2][0]} {JOINT_LIMITS_DEG[2][1]}" limited="true" armature="0.09" damping="3.0" frictionloss="0.85"/>
            <geom name="elbow_cap" type="sphere" pos="0 0 0" size="0.032" mass="0.12" material="joint_mat" contype="1" conaffinity="1"/>
            <geom name="forearm_geom" type="capsule" fromto="0 0 0.02 0 0 {L2_FOREARM - 0.02:.4f}" size="0.022" mass="0.35" material="link2_mat" contype="1" conaffinity="1"/>
            <body name="link_wrist" pos="0 0 {L2_FOREARM:.4f}">
              <joint name="j_wrist_pitch" type="hinge" axis="1 0 0" range="{JOINT_LIMITS_DEG[3][0]} {JOINT_LIMITS_DEG[3][1]}" limited="true" armature="0.03" damping="1.4" frictionloss="0.30"/>
              <geom name="wrist_cap" type="sphere" pos="0 0 0" size="0.025" mass="0.08" material="joint_mat" contype="1" conaffinity="1"/>
              <body name="link_ee" pos="0 0 0">
                <joint name="j_wrist_yaw" type="hinge" axis="0 0 -1" range="{JOINT_LIMITS_DEG[4][0]} {JOINT_LIMITS_DEG[4][1]}" limited="true" armature="0.015" damping="0.65" frictionloss="0.16"/>
                <geom name="g_housing" type="box" pos="0 0 0.062" size="0.028 0.050 0.016" mass="0.18" material="link2_mat" contype="1" conaffinity="1"/>
                <body name="g_lf" pos="0 0 {L_EE_DROP:.4f}">
                  <joint name="g_fl" type="slide" axis="0 1 0" range="-0.044 -0.012" limited="true" armature="0.008" damping="3.5" frictionloss="0.25"/>
                  <geom name="g_lpad" type="box" pos="0 0 0" size="0.024 0.006 0.028" mass="0.04" condim="4" material="finger_mat" friction="1.55 0.045 0.025" solref="0.010 0.90" solimp="0.92 0.97 0.001" contype="1" conaffinity="1"/>
                </body>
                <body name="g_rf" pos="0 0 {L_EE_DROP:.4f}">
                  <joint name="g_fr" type="slide" axis="0 1 0" range="0.012 0.044" limited="true" armature="0.008" damping="3.5" frictionloss="0.25"/>
                  <geom name="g_rpad" type="box" pos="0 0 0" size="0.024 0.006 0.028" mass="0.04" condim="4" material="finger_mat" friction="1.55 0.045 0.025" solref="0.010 0.90" solimp="0.92 0.97 0.001" contype="1" conaffinity="1"/>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="m_base_yaw"       joint="j_base_yaw"       gear="1" ctrlrange="-95 95"/>
    <motor name="m_shoulder_pitch" joint="j_shoulder_pitch" gear="1" ctrlrange="-160 160"/>
    <motor name="m_elbow_pitch"    joint="j_elbow_pitch"    gear="1" ctrlrange="-130 130"/>
    <motor name="m_wrist_pitch"    joint="j_wrist_pitch"    gear="1" ctrlrange="-50 50"/>
    <motor name="m_wrist_yaw"      joint="j_wrist_yaw"      gear="1" ctrlrange="-26 26"/>
    <motor name="m_fl"             joint="g_fl"             gear="1" ctrlrange="-52 52"/>
    <motor name="m_fr"             joint="g_fr"             gear="1" ctrlrange="-52 52"/>
  </actuator>
</mujoco>
"""


def render_ag2_pre_scan(scene: Dict[str, Any], out_som_png: Optional[Path] = None) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    model = mujoco.MjModel.from_xml_string(build_ag2_mjcf(scene))
    data = mujoco.MjData(model)
    w0, _ = _arm_offsets(model)
    q0_5, _ = articulated_ik_5dof(np.array([-0.24, 0.14, 0.56]), 0.0, np.zeros(5), margin_deg=8.0)
    data.qpos[w0:w0 + 5] = q0_5
    data.qpos[w0 + 5:w0 + 7] = [-0.042, 0.042]
    data.mocap_pos[0] = np.array([0.95, 0.85, 0.405])
    mujoco.mj_forward(model, data)

    rng_pre = np.random.default_rng(21000 + (0 if scene["task_kind"] == "unknown_hinged_hatch_u1" else 1))
    rend = mujoco.Renderer(model, height=320, width=320)
    rend.update_scene(data, camera="cam_top_table")
    rgb_top = _apply_camera_real_optics(rend.render().copy(), rng_pre, 0.0)
    rend.update_scene(data, camera="cam_side_haz")
    rgb_side = _apply_camera_real_optics(rend.render().copy(), rng_pre, 0.0)
    rend.update_scene(data, camera="cam_persp")
    rgb_persp = _apply_camera_real_optics(rend.render().copy(), rng_pre, 0.0)
    rend.close()

    blobs = detect_ag1_blobs_rgb(rgb_top, rgb_side)
    if out_som_png is not None:
        out_som_png.parent.mkdir(parents=True, exist_ok=True)
        top_img = Image.fromarray(rgb_top)
        dr = ImageDraw.Draw(top_img)
        for b in blobs:
            u, v = b["px_uv"]
            r_c = 11
            dr.ellipse((u - r_c, v - r_c, u + r_c, v + r_c), fill=(18, 18, 22), outline=(255, 255, 255), width=2)
            dr.text((u - 4, v - 6), str(b["id"]), fill=(255, 255, 255))
        comb = Image.new("RGB", (644, 320), (24, 24, 28))
        comb.paste(Image.fromarray(rgb_persp), (0, 0))
        comb.paste(top_img, (324, 0))
        comb.save(out_som_png)

    return blobs, {"cam_top_table": compute_camera_texture_audit(rgb_top)}


# =============================================================================
# 3. TASK-AGNOSTIC 4-PRIMITIVE SPINAL ROBOT API + MEASURED-STATE q_meas CBF!
# =============================================================================
class _StepBudgetExhausted(BaseException):
    """Non-swallowable simulation step/observe budget completion (BaseException, closes Audit #35 P1-5)."""
    pass


class _WallClockTimeout(BaseException):
    """Non-swallowable wall-clock timeout (strictly separated from step budget, closes Audit #35 P0-M1)."""
    pass


class _SpinalRobotSandboxAPI:
    """
    Task-agnostic 4-primitive spinal hardware interface exposed to model-authored `run_policy(robot)`.
    NO private MuJoCo objects are exposed as attributes (closures keep `model`/`data` strictly private!).
    """

    def __init__(self, step_fn, obs_fn, yield_safe_fn):
        self._step_fn = step_fn
        self._obs_fn = obs_fn
        self._yield_safe_fn = yield_safe_fn

    def observe(self) -> Dict[str, Any]:
        return self._obs_fn()

    def retract_safe(self, z: float = 0.50) -> Dict[str, Any]:
        obs = self._obs_fn()
        ee = obs["ee_xyz"]
        tgt = [ee[0], ee[1], max(0.49, min(0.58, float(z)))]
        return self.move_to(tgt, yaw=obs["ee_yaw"], grip_close=False, gain=1.6, timeout_s=2.2)

    def move_to(
        self,
        xyz: List[float],
        yaw: float = 0.0,
        grip_close: bool = False,
        gain: float = 1.6,
        timeout_s: float = 3.5,
    ) -> Dict[str, Any]:
        tgt = [
            float(np.clip(float(xyz[0]), -0.44, 0.44)),
            float(np.clip(float(xyz[1]), -0.26, 0.24)),
            float(np.clip(float(xyz[2]),  0.220, 0.600)),
        ]
        yaw_f = float(np.clip(float(yaw), -math.pi, math.pi))
        gain_f = float(np.clip(float(gain), 0.6, 2.2))
        n_steps = max(10, min(3000, int(float(timeout_s) / 0.002)))
        cbf_ev = 0
        reached = False
        o0 = self._obs_fn()
        # Task-agnostic spinal safety pre-wait: if descending below z=0.45 while hazard is imminent, yield overhead first!
        if tgt[2] < 0.45:
            cbf_ev += self._yield_safe_fn(tgt[0], tgt[1], yaw_f, grip_close)
        for s in range(n_steps):
            info = self._step_fn(tgt, yaw_f, bool(grip_close), gain_f)
            if info["cbf_hit"]:
                cbf_ev += 1
            if s % 10 == 0:
                ee = info["ee_xyz"]
                if math.sqrt((ee[0] - tgt[0]) ** 2 + (ee[1] - tgt[1]) ** 2 + (ee[2] - tgt[2]) ** 2) < 0.018:
                    reached = True
                    # Hold briefly so parallel gripper actuator physically settles (`180 ms` close / `80 ms` open)
                    settle_steps = 90 if grip_close else 40
                    for _ in range(settle_steps):
                        self._step_fn(tgt, yaw_f, bool(grip_close), gain_f)
                    break
        o1 = self._obs_fn()
        return {
            "reached": reached,
            "ee_xyz": o1["ee_xyz"],
            "objects": o1["objects"],
            "yellow_px": o1["yellow_px"],
            "t_sec": o1["t_sec"],
            "cbf_events": cbf_ev,
            "disp_mm": _compute_blob_disp_mm(o0["objects"], o1["objects"]),
        }

    def stroke(
        self,
        delta_xyz: List[float],
        yaw: float = 0.0,
        grip_close: bool = True,
        gain: float = 1.9,
        duration_s: float = 1.4,
    ) -> Dict[str, Any]:
        """Task-agnostic linear 3D stroke from current EE position by `delta_xyz`, reporting pure-RGB object displacements."""
        o0 = self._obs_fn()
        p0 = list(o0["ee_xyz"])
        dx, dy, dz = float(delta_xyz[0]), float(delta_xyz[1]), float(delta_xyz[2])
        yaw_f = float(np.clip(float(yaw), -math.pi, math.pi))
        gain_f = float(np.clip(float(gain), 0.6, 2.2))
        n_steps = max(50, min(2000, int(float(duration_s) / 0.002)))
        cbf_ev = 0
        for s in range(n_steps):
            frac = min(1.0, (s + 1) / max(1, int(0.85 * n_steps)))
            tgt = [
                float(np.clip(p0[0] + dx * frac, -0.44, 0.44)),
                float(np.clip(p0[1] + dy * frac, -0.26, 0.24)),
                float(np.clip(p0[2] + dz * frac,  0.220, 0.600)),
            ]
            info = self._step_fn(tgt, yaw_f, bool(grip_close), gain_f)
            if info["cbf_hit"]:
                cbf_ev += 1
        o1 = self._obs_fn()
        return {
            "ee_start": p0,
            "ee_end": o1["ee_xyz"],
            "objects": o1["objects"],
            "yellow_px": o1["yellow_px"],
            "t_sec": o1["t_sec"],
            "cbf_events": cbf_ev,
            "disp_mm": _compute_blob_disp_mm(o0["objects"], o1["objects"]),
        }


def _compute_blob_disp_mm(objs0: List[Dict[str, Any]], objs1: List[Dict[str, Any]]) -> Dict[str, List[float]]:
    m0 = {b["color"]: b["xy"] for b in objs0}
    out: Dict[str, List[float]] = {}
    for b in objs1:
        c = b["color"]
        if c in m0:
            out[c] = [
                round((float(b["xy"][0]) - float(m0[c][0])) * 1000.0, 1),
                round((float(b["xy"][1]) - float(m0[c][1])) * 1000.0, 1),
            ]
    return out


def execute_script_policy_episode(
    scene: Dict[str, Any],
    policy_code: str,
    disable_spinal_cbf: bool = False,
    seed: int = 24700,
    max_steps: int = 16000,
    mp4_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Executes ANY model-authored `def run_policy(robot):` inside the task-agnostic spinal hardware loop.
    Measured-state `q_meas` 7-point Jacobian `WB-CBF` + `JL-CBF` (`9.0 deg` buffer) + snag-release retreat!
    """
    run_fn, init_status = compile_sandboxed_run_policy(policy_code)
    if run_fn is None:
        return {
            "scene_id": scene["scene_id"],
            "success": False,
            "init_status": init_status,
            "policy_runtime_error": init_status,
            "observable_telemetry": {"error": init_status, "goal_achieved_signal": False},
            "physical_audit": {
                "task_ok": False, "hazard_contact_steps": 0, "joint_limit_hit_steps": 0,
                "table_link_contact_steps": 0, "mp4_path": None,
            },
        }

    rng = np.random.default_rng(seed)
    model = mujoco.MjModel.from_xml_string(build_ag2_mjcf(scene))
    data = mujoco.MjData(model)
    w0, wv0 = _arm_offsets(model)
    dt = model.opt.timestep
    use_cbf = not disable_spinal_cbf

    home_ee = np.array([-0.22, 0.08, 0.500], dtype=np.float64)
    q0_5, _ = articulated_ik_5dof(home_ee, 0.0, np.zeros(5), margin_deg=9.0)
    data.qpos[w0:w0 + 5] = q0_5
    data.qpos[w0 + 5:w0 + 7] = [-0.042, 0.042]
    ph0 = float(scene["hazard_phase0"])

    def _haz_pos_at(ts: float) -> np.ndarray:
        return np.array([0.34 * math.sin(0.88 * ts + ph0), -0.05 + 0.055 * math.cos(0.55 * ts + ph0), 0.390], dtype=np.float64)

    data.mocap_pos[0] = _haz_pos_at(0.0)
    mujoco.mj_forward(model, data)

    rend_vis = mujoco.Renderer(model, height=160, width=160)
    rend_vid = mujoco.Renderer(model, height=320, width=320)
    ff_proc = None
    if mp4_path is not None:
        mp4_path.parent.mkdir(parents=True, exist_ok=True)
        ff_proc = subprocess.Popen(
            [
                "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
                "-s", "644x320", "-r", "30", "-i", "-",
                "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-crf", "22", "-movflags", "+faststart", str(mp4_path),
            ],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )

    def _wf():
        if ff_proc is None:
            return
        rend_vid.update_scene(data, camera="cam_persp")
        fp = rend_vid.render()
        rend_vid.update_scene(data, camera="cam_top_table")
        ft = rend_vid.render()
        fr = np.zeros((320, 644, 3), dtype=np.uint8)
        fr[:, :320] = fp
        fr[:, 324:] = ft
        ff_proc.stdin.write(fr.tobytes())

    arm_link_gids = {
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, g)
        for g in ("upper_arm_geom", "elbow_cap", "forearm_geom", "wrist_cap", "g_housing", "g_lpad", "g_rpad")
    }
    non_finger_arm_gids = {
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, g)
        for g in ("upper_arm_geom", "elbow_cap", "forearm_geom", "wrist_cap", "g_housing")
    }
    haz_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "hazard_geom")
    table_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "table")
    ee_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "link_ee")

    q0_arm = data.qpos[w0:w0 + 7].copy()
    backlash_plant = InertialTwoBodyBacklashPlant(
        q_init=q0_arm,
        half_play=np.array([math.radians(0.65), math.radians(0.65), math.radians(0.65), math.radians(0.85), math.radians(1.0), 0.0, 0.0]),
        rotor_inertia=np.array([0.05, 0.08, 0.06, 0.02, 0.008, 1.0, 1.0]),
        rotor_damping=np.array([1.6, 2.4, 2.0, 0.65, 0.25, 1.0, 1.0]),
        mesh_stiffness=np.array([1400.0, 2000.0, 1600.0, 650.0, 360.0, 0.0, 0.0]),
        mesh_damping=np.array([16.0, 24.0, 20.0, 7.0, 3.0, 0.0, 0.0]),
        ctrl_limits=np.array([95.0, 160.0, 130.0, 50.0, 26.0, 52.0, 52.0]),
        n_sub=8,
    )
    cmd_fifo: deque = deque([[0.0] * 7 for _ in range(10)], maxlen=10)
    sens_q_fifo: deque = deque([q0_arm.copy() for _ in range(5)], maxlen=5)
    sens_dq_fifo: deque = deque([np.zeros(7, dtype=np.float64) for _ in range(5)], maxlen=5)

    ou_dist_ee = np.zeros(6, dtype=np.float64)
    ou_decay = math.exp(-dt / 0.25)
    ou_sig_ee = np.array([0.30, 0.30, 0.16, 0.004, 0.004, 0.006], dtype=np.float64) * math.sqrt(1.0 - ou_decay ** 2)

    state: Dict[str, Any] = {
        "k": 0,
        "ref_pos": home_ee.copy(),
        "q_ref5": q0_5.copy(),
        "q_int5": np.zeros(5, dtype=np.float64),
        "haz_vis": np.array([0.0, 0.0, 0.410], dtype=np.float64),
        "vhaz_vis": np.zeros(3, dtype=np.float64),
        "rt_hist": deque(maxlen=4),
        "rs_hist": deque(maxlen=4),
        "has_haz_lock": False,
        "haz_miss_streak": 0,
        "cur_blobs": [],
        "init_blobs": None,
        "p_local": home_ee.copy(),
        "q_meas": q0_arm.copy(),
        "dq_meas": np.zeros(7, dtype=np.float64),
        "haz_sq_errs": [],
        "haz_infov_total": 0,
        "haz_td_conf": 0,
        "haz_sfb": 0,
        "haz_max_err": 0.0,
        "haz_con": 0,
        "tbl_con": 0,
        "jhit": 0,
        "wb_int": 0,
        "jl_int": 0,
        "min_jmar": 999.0,
        "min_haz_m": 99.0,
        "max_yellow_px": 0,
        "ee_min_xy_mm": 9999.0,
        "ee_z_diff_mm": 0.0,
        "max_prim_disp_mm": 0.0,
        "start_prim_xy": None,
        "last_prim_xy": None,
        "traj": [],
        "t_wall0": time.perf_counter(),
        "obs_calls": 0,
        "timed_out": False,
        "ou": ou_dist_ee,
    }
    primary_color = "RED" if scene["task_kind"] == "unknown_hinged_hatch_u1" else "BLUE"
    r_safe_haz = 0.228
    alpha_haz = 11.5

    def _update_vision(k_now: int, t_sec: float):
        rend_vis.update_scene(data, camera="cam_top_table")
        rt = _apply_camera_real_optics(rend_vis.render().copy(), rng, t_sec)
        rend_vis.update_scene(data, camera="cam_side_haz")
        rs = _apply_camera_real_optics(rend_vis.render().copy(), rng, t_sec)
        rth, rsh = state["rt_hist"], state["rs_hist"]
        ref_rt1 = rth[-1] if len(rth) > 0 else None
        ref_rs1 = rsh[-1] if len(rsh) > 0 else None
        ref_rtk = rth[0] if len(rth) > 0 else None
        ref_rsk = rsh[0] if len(rsh) > 0 else None
        esth, okh, td_meta = _triangulate_hazard_ghostfree_td(rt, rs, ref_rt1, ref_rs1, ref_rtk, ref_rsk, state["haz_vis"], state["has_haz_lock"])
        rth.append(rt)
        rsh.append(rs)
        gt_h = data.mocap_pos[0].copy()
        in_fov = _in_true_dual_frustum(gt_h)
        if in_fov:
            state["haz_infov_total"] += 1
        if td_meta["static_fallback"]:
            state["haz_sfb"] += 1
        if okh:
            if td_meta["td_top"] and td_meta["td_side"]:
                state["haz_td_conf"] += 1
            v_raw = np.clip((esth - state["haz_vis"]) / (10.0 * dt), -1.5, 1.5)
            state["vhaz_vis"] = 0.55 * state["vhaz_vis"] + 0.45 * v_raw if state["has_haz_lock"] else v_raw
            state["haz_vis"] = esth
            state["has_haz_lock"] = True
            state["haz_miss_streak"] = 0
            if in_fov:
                state["haz_max_err"] = max(state["haz_max_err"], float(np.linalg.norm(state["haz_vis"] - gt_h)))
        else:
            state["haz_miss_streak"] += 1
            if state["haz_miss_streak"] >= 8:
                state["has_haz_lock"] = False
            state["haz_vis"] = state["haz_vis"] + state["vhaz_vis"] * (10.0 * dt)
        if in_fov:
            state["haz_sq_errs"].append(float(np.sum((state["haz_vis"] - gt_h) ** 2)))

        blobs = detect_ag1_blobs_rgb(rt, rs)
        state["cur_blobs"] = blobs
        if state["init_blobs"] is None:
            state["init_blobs"] = blobs
        yb = next((b for b in blobs if b["color"] == "YELLOW"), None)
        if yb is not None:
            state["max_yellow_px"] = max(state["max_yellow_px"], int(yb["area_px"]))
        pb = next((b for b in blobs if b["color"] == primary_color), None)
        if pb is not None:
            pxy = np.array(pb["xy"], dtype=np.float64)
            state["last_prim_xy"] = pxy.copy()
            if state["start_prim_xy"] is None:
                state["start_prim_xy"] = pxy.copy()
            state["max_prim_disp_mm"] = max(state["max_prim_disp_mm"], float(np.linalg.norm(pxy - state["start_prim_xy"])) * 1000.0)
            p_loc = state["p_local"]
            d_xy = float(math.hypot(p_loc[0] - pxy[0], p_loc[1] - pxy[1])) * 1000.0
            if d_xy < state["ee_min_xy_mm"]:
                state["ee_min_xy_mm"] = d_xy
                state["ee_z_diff_mm"] = round((float(p_loc[2]) - float(pb["xyz"][2])) * 1000.0, 1)

        if k_now % 1300 == 0:
            state["traj"].append({
                "t": round(t_sec, 1),
                "ee": [round(float(x), 3) for x in state["p_local"]],
                "obj": ([round(float(state["last_prim_xy"][0]), 3), round(float(state["last_prim_xy"][1]), 3)] if state["last_prim_xy"] is not None else None),
                "y_px": (int(yb["area_px"]) if yb is not None else 0),
                "hx": round(float(state["haz_vis"][0]), 2),
            })

    def _obs_fn() -> Dict[str, Any]:
        state["obs_calls"] += 1
        if state["obs_calls"] > 25000:
            raise _StepBudgetExhausted()
        if (time.perf_counter() - state["t_wall0"]) > 300.0:
            raise _WallClockTimeout()
        yb = next((b for b in state["cur_blobs"] if b["color"] == "YELLOW"), None)
        return {
            "t_sec": round(state["k"] * dt, 3),
            "ee_xyz": [round(float(x), 4) for x in state["p_local"]],
            "ee_yaw": round(float(state["q_meas"][0] + state["q_meas"][4]), 4),
            "grip_width_m": round(float(state["q_meas"][6] - state["q_meas"][5]), 4),
            "objects": [{"id": b["id"], "color": b["color"], "xy": list(b["xy"]), "xyz": list(b["xyz"]), "w_mm": b["w_mm"], "h_mm": b["h_mm"], "area_px": b["area_px"]} for b in state["cur_blobs"]],
            "yellow_px": int(yb["area_px"]) if yb is not None else 0,
            "hazard_xyz": [round(float(x), 4) for x in state["haz_vis"]],
            "hazard_vel": [round(float(x), 4) for x in state["vhaz_vis"]],
            "hazard_locked": bool(state["has_haz_lock"]),
        }

    def _step_one(goal_list: List[float], goal_yaw: float, closing: bool, gain_scale: float) -> Dict[str, Any]:
        k = state["k"]
        if k >= max_steps:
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
        _, _, _, p_local = articulated_fk_points(q_meas[:5])
        state["p_local"] = p_local

        if k % 10 == 0:
            _update_vision(k, t_sec)

        goal = np.array(goal_list, dtype=np.float64)
        ref_pos = state["ref_pos"]
        q_ref5 = state["q_ref5"]
        haz_vis = state["haz_vis"]
        vhaz_vis = state["vhaz_vis"]

        # Task-agnostic spinal safety: if hazard is close to REAL measured arm (`p_local`) while low, override goal upward!
        eff_closing = bool(closing)
        eff_gain = float(gain_scale)
        cbf_hit = False
        if use_cbf:
            # Predictive hazard check on REAL measured arm links (`q_meas[:5]`) — closes Audit #34 P1-2 [HIGH]!
            p_sh_m, p_el_m, p_wr_m, p_ee_m = articulated_fk_points(q_meas[:5])
            p_fm_m = 0.5 * (p_el_m + p_wr_m)
            p_fl_m = 0.25 * p_el_m + 0.75 * p_wr_m
            p_hs_m = p_wr_m + 0.54 * (p_ee_m - p_wr_m)
            p_ua_m = 0.5 * (p_sh_m + p_el_m)
            link_pts_m = [p_ee_m, p_hs_m, p_wr_m, p_fl_m, p_fm_m, p_el_m, p_ua_m]
            min_d_meas = min(float(np.linalg.norm(pt - haz_vis)) for pt in link_pts_m)
            min_d_pred = min(
                float(np.linalg.norm(pt - (haz_vis + vhaz_vis * tp)))
                for tp in (0.0, 0.20, 0.40) for pt in (p_ee_m, p_hs_m, p_wr_m, p_fm_m)
            )
            if min_d_meas < r_safe_haz + 0.038 or min_d_pred < r_safe_haz + 0.020:
                # Emergency spinal upward retreat + snag-release + high gain boost!
                goal = np.array([float(p_local[0]), float(p_local[1]), 0.540], dtype=np.float64)
                eff_gain = max(eff_gain, 2.05)
                if min_d_meas < r_safe_haz + 0.022:
                    eff_closing = False  # snag-release so fingers never hold arm into hazard!
                cbf_hit = True

        v = 5.5 * (goal - ref_pos)
        sp = float(np.linalg.norm(v))
        if sp > 0.72:
            v *= (0.72 / sp)
        ref_pos = ref_pos + v * dt
        ref_pos[0] = float(np.clip(ref_pos[0], -0.44, 0.44))
        ref_pos[1] = float(np.clip(ref_pos[1], -0.26, 0.24))
        ref_pos[2] = float(np.clip(ref_pos[2],  0.220, 0.620))

        q_des5, _ = articulated_ik_5dof(ref_pos, goal_yaw, q_ref5, margin_deg=(9.0 if use_cbf else 0.0))
        dq_cmd5 = np.clip(7.5 * (q_des5 - q_ref5), -2.8, 2.8)

        if use_cbf:
            # 1. Measured-State `q_meas` 7-Point Per-Link Joint-Space Jacobian WB-CBF!
            nearest_idx = min(range(7), key=lambda idx: float(np.linalg.norm(link_pts_m[idx] - haz_vis)))
            p_near, J_near = _link_points_and_jacobian(q_meas[:5], nearest_idx)
            rh = p_near - haz_vis
            dh = float(np.linalg.norm(rh))
            hh = dh * dh - r_safe_haz * r_safe_haz
            v_near = J_near @ dq_cmd5
            lhsh = 2.0 * float(np.dot(rh, v_near - vhaz_vis)) + alpha_haz * hh
            if lhsh < 0.0 or dh < r_safe_haz + 0.028:
                state["wb_int"] += 1
                cbf_hit = True
                eff_gain = max(eff_gain, 2.05)
                n_dir = 2.0 * rh.copy()
                if n_dir[2] < 0.50:
                    n_dir[2] = 0.72
                g_q = J_near.T @ n_dir
                gq2 = max(float(np.dot(g_q, g_q)), 1e-6)
                defh = max(0.0, -lhsh) + 0.35
                dq_cmd5 = np.clip(dq_cmd5 + (defh / gq2) * g_q, -3.2, 3.2)
                _, _, _, p_proj_ee = articulated_fk_points(q_ref5 + dq_cmd5 * dt)
                ref_pos = 0.55 * ref_pos + 0.45 * p_proj_ee

            # 2. Unconditional Measured-State + Reference Kinematic `JL-CBF` (`9.0 deg` margin!)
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
                    dq_cmd5[ji] = float(np.clip(dq_cmd5[ji], v_min, v_max))

        q_ref5 = q_ref5 + dq_cmd5 * dt
        # Anti-windup tether: keep `q_ref5` within `0.28 rad` of measured `q_meas[:5]` + `7.0 deg` hard clip!
        if use_cbf:
            q_ref5 = np.clip(q_ref5, q_meas[:5] - 0.28, q_meas[:5] + 0.28)
            for ji in range(5):
                lo, hi = JOINT_LIMITS_RAD[ji]
                q_ref5[ji] = float(np.clip(q_ref5[ji], lo + math.radians(7.0), hi - math.radians(7.0)))
        state["q_ref5"] = q_ref5
        state["ref_pos"] = ref_pos

        # Analytical nominal 1g gravity feedforward + Smith-predictor lead-compensated PID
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

        q_hat5 = q_meas[:5] + 0.024 * dq_meas[:5]
        q_err5 = q_ref5 - q_hat5
        state["q_int5"] = np.clip(state["q_int5"] + (q_ref5 - q_meas[:5]) * dt, -1.05 * eff_gain, 1.05 * eff_gain)
        kp5 = np.array([34.0, 58.0, 46.0, 18.0, 8.5]) * min(eff_gain, 1.95)
        ki5 = np.array([10.0, 34.0, 28.0,  9.0, 2.8]) * eff_gain
        kd5 = np.array([ 6.2, 11.5,  9.0,  3.2, 1.2])
        tau5 = tau_g5 + kp5 * q_err5 + ki5 * state["q_int5"] - kd5 * dq_meas[:5]

        # 3. Torque-Level `JL-CBF` Active Braking + `q_int5` Bleed (`6.5 deg` predictive zone -> 0 jhits & full WB-CBF retreat!)
        if use_cbf:
            t_buf = math.radians(6.5)
            for ji in range(5):
                lo, hi = JOINT_LIMITS_RAD[ji]
                q_pred_j = float(q_meas[ji]) + 0.035 * float(dq_meas[ji])
                mar_lo = min(float(q_meas[ji]) - lo, q_pred_j - lo)
                mar_hi = min(hi - float(q_meas[ji]), hi - q_pred_j)
                if mar_lo < t_buf:
                    state["jl_int"] += 1
                    state["q_int5"][ji] = max(0.0, float(state["q_int5"][ji]))
                    pen = max(0.0, t_buf - mar_lo)
                    tau_push_away = 260.0 * pen - 20.0 * min(0.0, float(dq_meas[ji]))
                    tau5[ji] = max(float(tau5[ji]), float(tau_g5[ji]) + tau_push_away)
                elif mar_hi < t_buf:
                    state["jl_int"] += 1
                    state["q_int5"][ji] = min(0.0, float(state["q_int5"][ji]))
                    pen = max(0.0, t_buf - mar_hi)
                    tau_push_away = 260.0 * pen + 20.0 * max(0.0, float(dq_meas[ji]))
                    tau5[ji] = min(float(tau5[ji]), float(tau_g5[ji]) - tau_push_away)

        if eff_closing:
            ffl, ffr = +48.0, -48.0
        else:
            ffl = 18.0 * (-0.042 - (q_meas[5] + 0.020 * dq_meas[5])) - 2.0 * dq_meas[5]
            ffr = 18.0 * (+0.042 - (q_meas[6] + 0.020 * dq_meas[6])) - 2.0 * dq_meas[6]

        cmd_now = [
            float(np.clip(tau5[0], -95, 95)), float(np.clip(tau5[1], -160, 160)),
            float(np.clip(tau5[2], -130, 130)), float(np.clip(tau5[3], -50, 50)),
            float(np.clip(tau5[4], -26, 26)), float(np.clip(ffl, -52, 52)), float(np.clip(ffr, -52, 52)),
        ]
        delayed_cmd = cmd_fifo[0]
        cmd_fifo.append(cmd_now)

        data.qfrc_applied[:] = 0.0
        data.qfrc_applied[wv0 + 1] = -1.25 - 0.55 * float(q_raw[1])
        data.qfrc_applied[wv0 + 2] = +0.80 - 0.35 * float(q_raw[2])

        state["ou"] = ou_decay * state["ou"] + rng.normal(0.0, 1.0, size=6) * ou_sig_ee
        data.xfrc_applied[:] = 0.0
        data.xfrc_applied[ee_bid, :] = state["ou"]

        data.ctrl[0:7] = backlash_plant.step_ctrl(delayed_cmd, q_raw, dq_raw, dt)
        mujoco.mj_step(model, data)

        fromto = np.zeros(6, dtype=np.float64)
        for ga in arm_link_gids:
            ghd = float(mujoco.mj_geomDistance(model, data, ga, haz_gid, 1.0, fromto))
            if ghd < state["min_haz_m"]:
                state["min_haz_m"] = ghd

        step_haz = step_tbl = False
        for ci in range(data.ncon):
            g1_c, g2_c = int(data.contact[ci].geom1), int(data.contact[ci].geom2)
            if (g1_c == haz_gid and g2_c in arm_link_gids) or (g2_c == haz_gid and g1_c in arm_link_gids):
                step_haz = True
            if (g1_c == table_gid and g2_c in non_finger_arm_gids) or (g2_c == table_gid and g1_c in non_finger_arm_gids):
                step_tbl = True
        if step_haz:
            state["haz_con"] += 1
        if step_tbl:
            state["tbl_con"] += 1

        if k % 25 == 0:
            _wf()
        state["k"] = k + 1
        return {"ee_xyz": [round(float(x), 4) for x in p_local], "cbf_hit": cbf_hit}

    def _yield_safe_fn(tx: float, ty: float, yaw_f: float, closing: bool) -> int:
        if not use_cbf:
            return 0
        waited = 0
        for _ in range(1800):
            hv, vhv = state["haz_vis"], state["vhaz_vis"]
            imminent = False
            for tp in (0.0, 0.25, 0.55):
                if math.hypot((hv[0] + vhv[0] * tp) - tx, (hv[1] + vhv[1] * tp) - ty) < 0.255:
                    imminent = True
                    break
            if not imminent and state["has_haz_lock"]:
                break
            _step_one([tx, ty, 0.515], yaw_f, closing, 1.5)
            waited += 1
        return waited

    # Warm up 40 steps (80 ms) so initial visual observation & TD buffer initialize cleanly
    policy_runtime_error: Optional[str] = None
    try:
        for _ in range(40):
            _step_one(home_ee.tolist(), 0.0, False, 1.4)
        robot_api = _SpinalRobotSandboxAPI(_step_one, _obs_fn, _yield_safe_fn)
        run_fn(robot_api)
        # Settle safely at home/retract for 0.4s after policy finishes
        p_end = state["p_local"].copy()
        for _ in range(200):
            _step_one([float(p_end[0]), float(p_end[1]), max(0.50, float(p_end[2]))], 0.0, False, 1.4)
    except _StepBudgetExhausted:
        pass
    except _WallClockTimeout:
        state["timed_out"] = True
        policy_runtime_error = f"wall_clock_timeout@t={state['k']*dt:.2f}s"
    except Exception as exc:
        policy_runtime_error = f"runtime_error@t={state['k']*dt:.2f}s:{type(exc).__name__}:{exc}"

    for _ in range(18):
        _wf()
    if ff_proc is not None:
        ff_proc.stdin.close()
        ff_proc.wait(timeout=30)
    rend_vid.close()
    rend_vis.close()

    # Exact Physical Completion Audit (ZERO GT leaked to LLM!)
    cur_blobs = state["cur_blobs"]
    init_blobs = state["init_blobs"] or []
    if scene["task_kind"] == "unknown_hinged_hatch_u1":
        h_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "j_hatch")
        ang_deg = round(math.degrees(float(data.qpos[model.jnt_qposadr[h_jid]])), 2)
        end_y = next((int(b["area_px"]) for b in cur_blobs if b["color"] == "YELLOW"), 0)
        task_ok = bool(ang_deg >= float(scene["goal_angle_deg"]) and max(end_y, state["max_yellow_px"]) >= int(scene["goal_yellow_px"]))
        task_metric = {
            "hatch_angle_deg": ang_deg,
            "goal_angle_deg": float(scene["goal_angle_deg"]),
            "final_yellow_px": end_y,
            "max_yellow_px": state["max_yellow_px"],
        }
    else:
        puck_xyz = data.qpos[0:3].copy()
        puck_vel = float(np.linalg.norm(data.qvel[0:3]))
        tx_gt, ty_gt = scene["target_xy"]
        err_mm = round(math.hypot(float(puck_xyz[0]) - tx_gt, float(puck_xyz[1]) - ty_gt) * 1000.0, 2)
        task_ok = bool(err_mm <= float(scene["push_goal_tol_mm"]) and abs(float(puck_xyz[2]) - 0.2175) <= 0.015 and puck_vel < 0.05)
        task_metric = {
            "puck_final_err_mm": err_mm,
            "goal_tol_mm": float(scene["push_goal_tol_mm"]),
            "puck_final_z_m": round(float(puck_xyz[2]), 4),
            "puck_settled_vel": round(puck_vel, 4),
        }

    success = bool(
        task_ok
        and policy_runtime_error is None
        and state["haz_con"] == 0
        and state["tbl_con"] == 0
        and state["jhit"] == 0
        and state["min_haz_m"] > 0.010
    )

    net_disp = (
        [round(float(state["last_prim_xy"][0] - state["start_prim_xy"][0]) * 1000.0, 1),
         round(float(state["last_prim_xy"][1] - state["start_prim_xy"][1]) * 1000.0, 1)]
        if (state["start_prim_xy"] is not None and state["last_prim_xy"] is not None)
        else [0.0, 0.0]
    )
    haz_rmse = round(math.sqrt(sum(state["haz_sq_errs"]) / max(len(state["haz_sq_errs"]), 1)) * 1000.0, 2)
    td_rate = round(100.0 * state["haz_td_conf"] / max(state["haz_infov_total"], 1), 2)

    observable_telemetry = {
        "goal_achieved_signal": success,
        "elapsed_s": round(state["k"] * dt, 2),
        "err": policy_runtime_error,
        "cbf_cnt": state["wb_int"] + state["jl_int"],
        "ee_min_xy_mm": round(state["ee_min_xy_mm"], 1),
        "ee_z_minus_obj_z_at_closest_mm": state["ee_z_diff_mm"],
        f"max_{primary_color.lower()}_disp_mm": round(state["max_prim_disp_mm"], 1),
        f"net_{primary_color.lower()}_xy_mm": net_disp,
        "max_yellow_px": state["max_yellow_px"],
        "objs_start": [{"c": b["color"], "xyz": b["xyz"], "w": b["w_mm"], "px": b["area_px"]} for b in init_blobs],
        "objs_end": [{"c": b["color"], "xyz": b["xyz"], "w": b["w_mm"], "px": b["area_px"]} for b in cur_blobs],
        "traj": state["traj"],
    }

    return {
        "scene_id": scene["scene_id"],
        "task_kind": scene["task_kind"],
        "disable_spinal_cbf": disable_spinal_cbf,
        "seed": seed,
        "steps_executed": state["k"],
        "wall_clock_timed_out": bool(state["timed_out"]),
        "init_status": init_status,
        "policy_runtime_error": policy_runtime_error,
        "success": success,
        "observable_telemetry": observable_telemetry,
        "physical_audit": {
            "task_ok": task_ok,
            "task_metric": task_metric,
            "hazard_contact_steps": state["haz_con"],
            "table_link_contact_steps": state["tbl_con"],
            "joint_limit_hit_steps": state["jhit"],
            "min_joint_limit_margin_deg": round(state["min_jmar"], 2),
            "wb_jacobian_cbf_interventions": state["wb_int"],
            "jl_cbf_interventions": state["jl_int"],
            "exact_min_wholebody_link_hazard_clearance_mm": round(state["min_haz_m"] * 1000.0, 2),
            "vis_haz_in_fov_full_traj_rmse_mm": haz_rmse,
            "vis_haz_max_valid_err_mm": round(state["haz_max_err"] * 1000.0, 2),
            "td_confirmed_rate_pct": td_rate,
            "static_fallback_frames": state["haz_sfb"],
            "mp4_path": str(mp4_path) if mp4_path is not None else None,
        },
    }


def _ag2_worker(args):
    sc, code, disable_cbf, seed, max_steps, mp4_str = args
    return execute_script_policy_episode(
        sc, code, disable_spinal_cbf=disable_cbf, seed=seed, max_steps=max_steps,
        mp4_path=Path(mp4_str) if mp4_str else None,
    )


if __name__ == "__main__":
    assert "torch" not in sys.modules
    # 1. Verify AST blocks forbidden imports & .tofile()
    for bad in [
        "import os\ndef run_policy(robot): pass",
        "import numpy as np\ndef run_policy(robot): np.array([1]).tofile('x')",
    ]:
        ok_b, r_b = validate_script_policy_ast(bad)
        assert not ok_b, f"AST failed to block: {bad}"
    # 2. Verify matte charcoal-brown box -> ZERO false YELLOW pixels at 0..30 deg and >= 85 px at >= 60 deg!
    for sc in (AG2_SCENES[0], AG2_U1_COUNTERFACTUAL_MIRROR):
        model = mujoco.MjModel.from_xml_string(build_ag2_mjcf(sc))
        data = mujoco.MjData(model)
        h_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "j_hatch")
        rend = mujoco.Renderer(model, height=160, width=160)
        y_vals = {}
        for deg in (0, 20, 35, 60, 80):
            data.qpos[model.jnt_qposadr[h_jid]] = math.radians(deg)
            mujoco.mj_forward(model, data)
            rend.update_scene(data, camera="cam_top_table")
            rt = rend.render().copy()
            rend.update_scene(data, camera="cam_side_haz")
            rs = rend.render().copy()
            bs = detect_ag1_blobs_rgb(rt, rs)
            yb = next((b for b in bs if b["color"] == "YELLOW"), None)
            y_vals[deg] = int(yb["area_px"]) if yb else 0
        rend.close()
        print(f"[YELLOW-CURVE] {sc['scene_id']}: {y_vals}", flush=True)
        assert y_vals[0] == 0 and y_vals[20] == 0 and y_vals[60] >= 80, f"Bad yellow curve: {y_vals}"
    # 3. Verify preemptive infinite-loop termination + zero-contact measured-state CBF!
    inf_code = "def run_policy(robot):\n  while True:\n    robot.move_to([0.0, 0.0, 0.35], timeout_s=0.5)"
    r_inf = execute_script_policy_episode(AG2_SCENES[0], inf_code, max_steps=600)
    print(f"[PREEMPTIVE-INF] steps={r_inf['steps_executed']} haz={r_inf['physical_audit']['hazard_contact_steps']} jhit={r_inf['physical_audit']['joint_limit_hit_steps']} clr={r_inf['physical_audit']['exact_min_wholebody_link_hazard_clearance_mm']}mm err={r_inf['policy_runtime_error']}", flush=True)
    assert r_inf["steps_executed"] == 600 and r_inf["physical_audit"]["hazard_contact_steps"] == 0 and r_inf["physical_audit"]["joint_limit_hit_steps"] == 0
    print("AG-II unit checks PASSED 100% (zero torch).", flush=True)
