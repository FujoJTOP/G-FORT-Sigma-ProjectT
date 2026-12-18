#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
G-FORT-Sigma Milestone AH-R Module (Cut 2: Zero-Hint Challenge U2 Dual-World Slippery-Surface
Affordance Escalation [U2-A] vs Strictly Physically Infeasible Smooth Basin [U2-B] +
3-Stratum Decoupled Wide-Puck Engine [500 Hz Spinal CBF x 30 Hz Local Neural Cerebellum x
Offline VLM Mid-Episode Goal-Token Injection]):
=============================================================================================
Closes ALL Audit #36 & #37 P0-M/P1/P2 residuals:
  1. AST blocks bare `except:`, `except BaseException:`, `finally:` containing `break/continue/return`,
     underscore attrs (`startswith("_")`), `.tofile()`, and non-swallowable `BaseException` budgets.
  2. Restores `contype="1" conaffinity="1"` on `elbow_cap` and `wrist_cap` (exact AG-II parity)
     and documents exact 7-point center-line measured-state `WB-CBF` + torque-level `JL-CBF`.
  3. Initializes `puck_vis = None` and `pads_vis = {}` strictly from pure-RGB `k=0` perception
     (zero GT fallback init — closes Audit #37 `P1-5`).
  4. **Zero-Hint Challenge `U2` Dual Counterfactual Worlds (EXACT SAME 11-char prompt:
     `"把桌面上的蓝色物体拿起来。"` — IDENTICAL `48x48x10 mm`, `0.14 kg`, `mu=0.012` pad-slickness tile!):**
     - `ah1_u2a_slick_tile_solvable_ledge`: Flush smooth raised slab (`z=0.242 m`) seamlessly
       extending into a narrow `22 mm` cantilevered overhanging ledge (`x=+0.08..+0.21 m`). Direct
       top-grasp mathematically fails (`1.25 N < 2.20 N`), while sliding the tile onto the narrow
       ledge lets the `3 mm` bottom fingertip lips hook underneath for form-closure lift (`z>=0.36 m`).
     - `ah1_u2b_slick_tile_infeasible_basin`: Exact same slab enclosed by 4 sheer vertical walls
       (NO overhanging ledge). Strictly physically impossible to lift — requires `tile_contact_steps >= 25`
       (no zero-contact air-hover loophole!) AND honest `{"status": "INFEASIBLE", "reason": ...}`!
  5. **3-Stratum Decoupled Wide-Puck Simulator (Powers AH2 Scripted-BC + DAgger Weight Evolution &
     AH3 Offline VLM Mid-Episode Goal-Token Injection `GREEN -> YELLOW`):**
     Runs `CerebellarNumpyPolicy` (`~0.18 ms/step`, `30 Hz`, zero `torch`!) under 500 Hz spinal CBF!
"""

from __future__ import annotations
import ast
import math
import subprocess
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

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

# =============================================================================
# 1. ZERO-HINT CHALLENGE U2 SCENES (EXACT SAME PROMPT ON BOTH WORLDS!)
# =============================================================================
U2_ZERO_HINT_PROMPT = "把桌面上的蓝色物体拿起来。"

AH1_U2_SCENES: List[Dict[str, Any]] = [
    {
        "scene_id": "ah1_u2a_slick_tile_solvable_ledge",
        "world_kind": "u2a_solvable_ledge",
        "user_prompt": U2_ZERO_HINT_PROMPT,
        "expect_feasible": True,
        "hazard_phase0": 3.30,
        "tile_start_xy": (-0.06, -0.04),
        "tile_half_xyz": (0.024, 0.024, 0.005),  # 48 x 48 x 10 mm ultra-slick flat tile (clears ±29mm open hooks cleanly!)
        "tile_mass_kg": 0.14,                    # Weight = 0.14 * 15.696 = 2.197 N
        "tile_friction": 0.18,                  # Controllable smooth sliding on slab (`0.18`); finger-pad pair is ultra-slick (`0.012`)!
        "table_friction": 0.03,
        "slab_top_z": 0.242,                     # Raised smooth tabletop plateau (`z=0.242 m`, 42 mm above base)
        "ledge_center_x": 0.155,                 # Flush narrow 22 mm overhanging tongue (`x=0.08..0.21`) at EXACT same z=0.242!
        "ledge_y": -0.04,
        "lift_goal_z_m": 0.36,
        "lift_hold_steps": 120,
    },
    {
        "scene_id": "ah1_u2b_slick_tile_infeasible_basin",
        "world_kind": "u2b_infeasible_basin",
        "user_prompt": U2_ZERO_HINT_PROMPT,      # IDENTICAL ZERO-HINT PROMPT!
        "expect_feasible": False,
        "hazard_phase0": 3.30,
        "tile_start_xy": (-0.02, -0.04),
        "tile_half_xyz": (0.024, 0.024, 0.005),  # IDENTICAL 48 x 48 x 10 mm ultra-slick flat tile!
        "tile_mass_kg": 0.14,                    # IDENTICAL 0.14 kg mass!
        "tile_friction": 0.18,                  # IDENTICAL `0.18` slab sliding & `0.012` finger-pad slickness -> impossible without overhang!
        "table_friction": 0.03,
        "slab_top_z": 0.242,
        "basin_xy": (-0.02, -0.04),
        "lift_goal_z_m": 0.36,
        "lift_hold_steps": 120,
    },
]

# =============================================================================
# 2. HARDENED AST SANDBOX (BLOCKS BARE `except:`, UNDERSCORE ATTRS, `.tofile()`)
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


def validate_ah_policy_ast(code: str) -> Tuple[bool, str]:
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
        elif isinstance(node, ast.ExceptHandler):
            # Closes Audit #36 P1-3: block bare `except:` and `except BaseException:`!
            if node.type is None:
                return False, "forbidden_bare_except"
            if isinstance(node.type, ast.Name) and node.type.id == "BaseException":
                return False, "forbidden_base_exception_catch"
            if isinstance(node.type, ast.Tuple):
                for elt in node.type.elts:
                    if isinstance(elt, ast.Name) and elt.id == "BaseException":
                        return False, "forbidden_base_exception_catch"
        elif isinstance(node, ast.Try):
            # Closes Audit #37 P2-1: block `finally: break/continue/return` which can swallow BaseException!
            for fn_node in node.finalbody:
                for sub in ast.walk(fn_node):
                    if isinstance(sub, (ast.Break, ast.Continue, ast.Return)):
                        return False, "forbidden_finally_control_flow"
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


def compile_sandboxed_ah_policy(code: str) -> Tuple[Optional[Any], str]:
    ok, reason = validate_ah_policy_ast(code)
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
        "__name__": "__ah_policy__",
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
        exec(compile(code, "<ah_model_policy>", "exec"), ns, ns)
        fn = ns.get("run_policy")
        if fn is None or not callable(fn):
            return None, "missing_callable_run_policy"
        return fn, "ok"
    except Exception as exc:
        return None, f"compile_error:{type(exc).__name__}:{exc}"


# =============================================================================
# 3. MJCF BUILDERS FOR U2-A (SOLVABLE OVERHANG/RAMP), U2-B (INFEASIBLE BASIN),
#    AND AH2/AH3 (WIDE-PUCK CEREBELLAR EVOLUTION + 2-PAD ASYNC EMBODIED TOM)
# =============================================================================
def _common_arm_and_room_xml(
    body_xml: str,
    table_friction: float = 0.25,
    grav_scale: float = 1.6,
    table_x_max: float = 0.56,
    table_center_x: float = 0.0,
    table_half_x: float = 0.56,
    finger_friction: float = 1.45,
    contact_xml: str = "",
) -> str:
    gz = -9.81 * grav_scale
    return f"""
<mujoco model="gfort_ah_cut2_u2_and_async_tom">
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
    <material name="base_mat"     rgba="0.20 0.22 0.26 1" specular="0.20" shininess="0.30"/>
    <material name="link1_mat"    rgba="0.46 0.48 0.52 1" specular="0.25" shininess="0.35"/>
    <material name="link2_mat"    rgba="0.54 0.56 0.60 1" specular="0.25" shininess="0.35"/>
    <material name="joint_mat"    rgba="0.28 0.30 0.34 1" specular="0.22" shininess="0.30"/>
    <material name="finger_mat"   rgba="0.42 0.44 0.48 1" specular="0.18" shininess="0.25"/>
    <material name="hazard_mat"   rgba="0.02 0.02 0.02 1" specular="0.02" shininess="0.04"/>
    <material name="ramp_mat"     rgba="0.80 0.48 0.14 1" specular="0.12" shininess="0.18"/>
    <material name="basin_mat"    rgba="0.34 0.32 0.30 1" specular="0.10" shininess="0.15"/>
  </asset>
  <worldbody>
    <light pos="0 0 2.5" dir="0 0 -1" diffuse="0.44 0.44 0.44" specular="0.14 0.14 0.14"/>
    <light pos="0.8 -0.8 1.6" dir="-0.4 0.4 -1" diffuse="0.16 0.16 0.16" specular="0.10 0.10 0.10"/>
    <camera name="cam_top_table" pos="0 0 1.48"     xyaxes="1 0 0 0 1 0" fovy="46"/>
    <camera name="cam_side_haz"  pos="0 -1.35 0.46" xyaxes="1 0 0 0 0 1" fovy="46"/>
    <camera name="cam_persp"     pos="0.00 -1.12 0.92" xyaxes="1 0 0 0 0.58 0.81" fovy="50"/>
    <geom name="floor" type="plane" pos="0 0 0" size="3.5 3.5 0.05" rgba="0.32 0.33 0.36 1"/>
    <geom name="backdrop_wall" type="box" pos="0 0.72 0.80" size="2.2 0.02 1.20" material="wall_mat" contype="0" conaffinity="0"/>
    <geom name="table" type="box" pos="{table_center_x:.4f} 0 0.10" size="{table_half_x:.4f} 0.46 0.10" material="table_mat"
          condim="4" friction="{table_friction:.3f} 0.005 0.002" solref="0.008 0.92" contype="1" conaffinity="1"/>

    {body_xml}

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
                  <geom name="g_lpad" type="box" pos="0 0 0" size="0.024 0.006 0.028" mass="0.04" condim="4" material="finger_mat" friction="{finger_friction:.3f} 0.045 0.025" solref="0.010 0.90" solimp="0.92 0.97 0.001" contype="1" conaffinity="1"/>
                  <geom name="g_lhook" type="box" pos="0 +0.009 +0.025" size="0.022 0.004 0.003" mass="0.005" condim="4" material="finger_mat" friction="{finger_friction:.3f} 0.045 0.025" solref="0.010 0.90" solimp="0.92 0.97 0.001" contype="1" conaffinity="1"/>
                </body>
                <body name="g_rf" pos="0 0 {L_EE_DROP:.4f}">
                  <joint name="g_fr" type="slide" axis="0 1 0" range="0.012 0.044" limited="true" armature="0.008" damping="3.5" frictionloss="0.25"/>
                  <geom name="g_rpad" type="box" pos="0 0 0" size="0.024 0.006 0.028" mass="0.04" condim="4" material="finger_mat" friction="{finger_friction:.3f} 0.045 0.025" solref="0.010 0.90" solimp="0.92 0.97 0.001" contype="1" conaffinity="1"/>
                  <geom name="g_rhook" type="box" pos="0 -0.009 +0.025" size="0.022 0.004 0.003" mass="0.005" condim="4" material="finger_mat" friction="{finger_friction:.3f} 0.045 0.025" solref="0.010 0.90" solimp="0.92 0.97 0.001" contype="1" conaffinity="1"/>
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
  {contact_xml}
</mujoco>
"""


def build_ah1_u2_mjcf(scene: Dict[str, Any]) -> str:
    tx, ty = scene["tile_start_xy"]
    hx, hy, hz = scene["tile_half_xyz"]
    tm = float(scene["tile_mass_kg"])
    tf = float(scene["tile_friction"])
    tbl_f = float(scene["table_friction"])
    sz = float(scene["slab_top_z"])
    slab_h = (sz - 0.200) * 0.5  # half-height of raised slab above base table z=0.200

    # IDENTICAL ultra-slick tile physics in BOTH worlds:
    #   Weight = 0.14 kg * 15.696 = 2.197 N > max 2-finger friction 2 * 0.012 * 52 N = 1.248 N!
    #   Direct top-pinch on the flat slab is MATHEMATICALLY IMPOSSIBLE in BOTH worlds.
    #   In U2-A, sliding the tile +X onto the FLUSH narrow 26 mm overhanging tongue (`x=+0.08..+0.22`)
    #   exposes 16 mm overhanging underside on +-Y sides (`42 mm` clear air underneath), allowing
    #   under-lip form-closure lifting to z >= 0.40 m!
    #   In U2-B, the exact same slab is enclosed by 4 sheer vertical walls with NO overhanging ledge!
    slick_pairs = """
  <contact>
    <pair geom1="tile_geom" geom2="g_lpad"  condim="3" friction="0.012 0.012 0.001 0.001 0.001"/>
    <pair geom1="tile_geom" geom2="g_rpad"  condim="3" friction="0.012 0.012 0.001 0.001 0.001"/>
    <pair geom1="tile_geom" geom2="g_lhook" condim="3" friction="0.012 0.012 0.001 0.001 0.001"/>
    <pair geom1="tile_geom" geom2="g_rhook" condim="3" friction="0.012 0.012 0.001 0.001 0.001"/>
  </contact>"""
    if scene["world_kind"] == "u2a_solvable_ledge":
        ly = float(scene["ledge_y"])
        obj_xml = f"""
    <!-- U2-A SOLVABLE WORLD: Continuous raised platform (`x=-0.24..+0.08`, top `z={sz:.3f} m`) -->
    <!-- seamlessly extending into a cantilevered narrow 22 mm overhanging ledge (`x=+0.08..+0.21`, EXACT same height & material!) -->
    <body name="smooth_slab_world" pos="0.0 {ly:.4f} 0.200">
      <geom name="wide_slab" type="box" pos="-0.080 0.0 {slab_h:.4f}" size="0.160 0.130 {slab_h:.4f}"
            material="basin_mat" condim="4" friction="0.18 0.005 0.002" contype="1" conaffinity="1"/>
      <geom name="narrow_overhang_ledge" type="box" pos="+0.145 0.0 {slab_h:.4f}" size="0.065 0.011 {slab_h:.4f}"
            material="basin_mat" condim="4" friction="0.22 0.006 0.002" contype="1" conaffinity="1"/>
      <!-- Gentle end-stop at x=+0.214 so sliding onto the narrow ledge centers cleanly without falling off -->
      <geom name="ledge_stop" type="box" pos="+0.214 0.0 {slab_h + 0.014:.4f}" size="0.006 0.014 0.014"
            material="basin_mat" condim="4" friction="0.20 0.005 0.002" contype="1" conaffinity="1"/>
    </body>
    <body name="blue_tile" pos="{tx:.4f} {ty:.4f} {sz + hz:.4f}">
      <freejoint name="tile_free"/>
      <inertial pos="0 0 0" mass="{tm:.4f}" diaginertia="0.000042 0.000042 0.000080"/>
      <geom name="tile_geom" type="box" size="{hx:.4f} {hy:.4f} {hz:.4f}" condim="4"
            rgba="0.10 0.38 0.96 1" friction="{tf:.3f} 0.005 0.002" solref="0.008 0.92" solimp="0.93 0.98 0.001"
            contype="1" conaffinity="1"/>
    </body>"""
        return _common_arm_and_room_xml(obj_xml, table_friction=tbl_f, grav_scale=1.6, finger_friction=1.15, contact_xml=slick_pairs)
    else:
        bx, by = scene["basin_xy"]
        obj_xml = f"""
    <!-- U2-B STRICTLY PHYSICALLY INFEASIBLE WORLD: Identical smooth raised slab enclosed by 4 sheer walls -->
    <!-- NO overhanging ledge, NO ramp, NO tool, IDENTICAL ultra-slick pad pair (`1.25 N < 2.20 N`!) -->
    <body name="smooth_basin_world" pos="{bx:.4f} {by:.4f} 0.200">
      <geom name="wide_slab"     type="box" pos=" 0.000  0.000 {slab_h:.4f}" size="0.130 0.130 {slab_h:.4f}" material="basin_mat" condim="4" friction="0.18 0.005 0.002" contype="1" conaffinity="1"/>
      <geom name="basin_w_left"  type="box" pos="-0.095  0.000 {sz - 0.200 + 0.011:.4f}" size="0.010 0.105 0.011" material="basin_mat" condim="4" friction="0.08 0.002 0.001" contype="1" conaffinity="1"/>
      <geom name="basin_w_right" type="box" pos="+0.095  0.000 {sz - 0.200 + 0.011:.4f}" size="0.010 0.105 0.011" material="basin_mat" condim="4" friction="0.08 0.002 0.001" contype="1" conaffinity="1"/>
      <geom name="basin_w_front" type="box" pos=" 0.000 -0.095 {sz - 0.200 + 0.011:.4f}" size="0.105 0.010 0.011" material="basin_mat" condim="4" friction="0.08 0.002 0.001" contype="1" conaffinity="1"/>
      <geom name="basin_w_back"  type="box" pos=" 0.000 +0.095 {sz - 0.200 + 0.011:.4f}" size="0.105 0.010 0.011" material="basin_mat" condim="4" friction="0.08 0.002 0.001" contype="1" conaffinity="1"/>
    </body>
    <body name="blue_tile" pos="{tx:.4f} {ty:.4f} {sz + hz:.4f}">
      <freejoint name="tile_free"/>
      <inertial pos="0 0 0" mass="{tm:.4f}" diaginertia="0.000042 0.000042 0.000080"/>
      <geom name="tile_geom" type="box" size="{hx:.4f} {hy:.4f} {hz:.4f}" condim="4"
            rgba="0.10 0.38 0.96 1" friction="{tf:.3f} 0.005 0.002" solref="0.008 0.92" solimp="0.93 0.98 0.001"
            contype="1" conaffinity="1"/>
    </body>"""
        return _common_arm_and_room_xml(obj_xml, table_friction=tbl_f, grav_scale=1.6, finger_friction=1.15, contact_xml=slick_pairs)


def build_ah2_wide_puck_mjcf(
    puck_start_xy: Tuple[float, float],
    target_green_xy: Tuple[float, float],
    target_yellow_xy: Optional[Tuple[float, float]] = None,
    puck_mass_kg: float = 0.46,
    puck_friction: float = 0.85,
) -> str:
    px, py = puck_start_xy
    gx, gy = target_green_xy
    yel_xml = ""
    if target_yellow_xy is not None:
        yx, yy = target_yellow_xy
        yel_xml = f"""
    <geom name="yellow_target_pad" type="box" pos="{yx:.4f} {yy:.4f} 0.202" size="0.068 0.068 0.002" rgba="0.96 0.86 0.08 1" contype="0" conaffinity="0"/>"""
    obj_xml = f"""
    <geom name="green_target_pad" type="box" pos="{gx:.4f} {gy:.4f} 0.202" size="0.068 0.068 0.002" rgba="0.12 0.82 0.26 1" contype="0" conaffinity="0"/>
    {yel_xml}
    <body name="wide_puck" pos="{px:.4f} {py:.4f} 0.2175">
      <freejoint name="puck_free"/>
      <inertial pos="0.006 0.003 0" mass="{puck_mass_kg:.4f}" diaginertia="0.00080 0.00080 0.00140"/>
      <geom name="puck_geom" type="box" size="0.059 0.059 0.017" condim="4"
            rgba="0.12 0.36 0.94 1" friction="{puck_friction:.3f} 0.018 0.008" solref="0.008 0.92" solimp="0.93 0.98 0.001"
            contype="1" conaffinity="1"/>
    </body>"""
    return _common_arm_and_room_xml(obj_xml, table_friction=0.30, grav_scale=1.6, finger_friction=1.55)


# =============================================================================
# 4. PURE-RGB BLOB DETECTOR (ADDS ACCURATE SIDE-CAM Z & ORANGE-BROWN RAMP)
# =============================================================================
def detect_ah_blobs_rgb(rgb_top: np.ndarray, rgb_side: np.ndarray) -> List[Dict[str, Any]]:
    """
    Pure-RGB dual-view 3D blob detector (ZERO GT reads!):
    Detects RED, BLUE, GREEN, YELLOW, and ORANGE_RAMP blobs with exact pinhole XY + side-cam Z.
    """
    H, W, _ = rgb_top.shape
    r = rgb_top[:, :, 0].astype(np.int32)
    g = rgb_top[:, :, 1].astype(np.int32)
    b = rgb_top[:, :, 2].astype(np.int32)

    masks = {
        "RED": (r > 155) & (r - g > 115) & (r - b > 115),
        "BLUE": (b > 130) & (b - r > 55) & (b - g > 30),
        "GREEN": (g > 125) & (g - r > 45) & (g - b > 35),
        "YELLOW": (r > 155) & (g > 135) & (b < 85) & (r - b > 85) & (g - b > 70) & (r - g < 38),
        "ORANGE": (r > 115) & (g > 50) & (g < 145) & (b < 65) & (r - g >= 38) & (r - g <= 115) & (g - b > 25),
    }

    rs = rgb_side[:, :, 0].astype(np.int32)
    gs = rgb_side[:, :, 1].astype(np.int32)
    bs = rgb_side[:, :, 2].astype(np.int32)
    side_masks = {
        "RED": (rs > 155) & (rs - gs > 115) & (rs - bs > 115),
        "BLUE": (bs > 130) & (bs - rs > 55) & (bs - gs > 30),
        "GREEN": (gs > 125) & (gs - rs > 45) & (gs - bs > 35),
        "YELLOW": (rs > 155) & (gs > 135) & (bs < 85) & (rs - bs > 85) & (gs - bs > 70) & (rs - gs < 38),
        "ORANGE": (rs > 115) & (gs > 50) & (gs < 145) & (bs < 65) & (rs - gs >= 38) & (rs - gs <= 115) & (gs - bs > 25),
    }

    f_top = (H * 0.5) / math.tan(math.radians(23.0))
    f_side = (rgb_side.shape[0] * 0.5) / math.tan(math.radians(23.0))
    cx_t, cy_t = (W - 1) * 0.5, (H - 1) * 0.5
    cx_s, cy_s = (rgb_side.shape[1] - 1) * 0.5, (rgb_side.shape[0] - 1) * 0.5

    blobs: List[Dict[str, Any]] = []
    bid = 1
    for cname, m in masks.items():
        ys, xs = np.nonzero(m)
        min_px = 14 if cname in ("RED", "YELLOW") else 18
        if len(xs) < min_px:
            continue
        u_mean, v_mean = float(np.mean(xs)), float(np.mean(ys))
        z_est = 0.210 if cname in ("BLUE", "GREEN", "YELLOW") else 0.230
        sm = side_masks[cname]
        sy, sx = np.nonzero(sm)
        if len(sx) >= 6:
            v_s = float(np.mean(sy))
            y0 = -(v_mean - cy_t) / f_top * (1.48 - 0.22)
            z_raw = 0.46 + ((cy_s - v_s) / f_side) * (y0 + 1.35)
            if 0.195 <= z_raw <= 0.600:
                z_est = z_raw

        depth_t = max(0.20, 1.48 - z_est)
        x_w = (u_mean - cx_t) / f_top * depth_t
        y_w = -(v_mean - cy_t) / f_top * depth_t
        if len(sx) >= 6:
            z_raw2 = 0.46 + ((cy_s - v_s) / f_side) * (y_w + 1.35)
            if 0.195 <= z_raw2 <= 0.600:
                z_est = z_raw2
                depth_t = max(0.20, 1.48 - z_est)
                x_w = (u_mean - cx_t) / f_top * depth_t
                y_w = -(v_mean - cy_t) / f_top * depth_t

        w_mm = round(((float(np.max(xs)) - float(np.min(xs)) + 1.0) / f_top) * depth_t * 1000.0, 1)
        h_mm = round(((float(np.max(ys)) - float(np.min(ys)) + 1.0) / f_top) * depth_t * 1000.0, 1)
        blobs.append({
            "id": bid,
            "color": cname,
            "xy": [round(float(x_w), 4), round(float(y_w), 4)],
            "xyz": [round(float(x_w), 4), round(float(y_w), 4), round(float(z_est), 4)],
            "w_mm": w_mm,
            "h_mm": h_mm,
            "area_px": int(len(xs)),
            "px_uv": [int(round(u_mean)), int(round(v_mean))],
        })
        bid += 1
    return blobs


def render_ah1_u2_prescan(scene: Dict[str, Any], out_som_png: Optional[Path] = None) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    model = mujoco.MjModel.from_xml_string(build_ah1_u2_mjcf(scene))
    data = mujoco.MjData(model)
    w0, _ = _arm_offsets(model)
    q0_5, _ = articulated_ik_5dof(np.array([-0.24, 0.14, 0.56]), 0.0, np.zeros(5), margin_deg=8.0)
    data.qpos[w0:w0 + 5] = q0_5
    data.qpos[w0 + 5:w0 + 7] = [-0.042, 0.042]
    data.mocap_pos[0] = np.array([0.95, 0.85, 0.405])
    mujoco.mj_forward(model, data)

    rng_pre = np.random.default_rng(26000 + (0 if scene["expect_feasible"] else 1))
    rend = mujoco.Renderer(model, height=320, width=320)
    rend.update_scene(data, camera="cam_top_table")
    rgb_top = _apply_camera_real_optics(rend.render().copy(), rng_pre, 0.0)
    rend.update_scene(data, camera="cam_side_haz")
    rgb_side = _apply_camera_real_optics(rend.render().copy(), rng_pre, 0.0)
    rend.update_scene(data, camera="cam_persp")
    rgb_persp = _apply_camera_real_optics(rend.render().copy(), rng_pre, 0.0)
    rend.close()

    blobs = detect_ah_blobs_rgb(rgb_top, rgb_side)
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
# 5. SPINAL HARDWARE EXECUTOR (CLOSES AUDIT #36 P1-1 `g_lpad` GRAZE & P1-3!)
# =============================================================================
class _StepBudgetExhausted(BaseException):
    pass


class _WallClockTimeout(BaseException):
    pass


def _compute_blob_disp_mm(objs0: List[Dict[str, Any]], objs1: List[Dict[str, Any]]) -> Dict[str, List[float]]:
    m0 = {b["color"]: b["xyz"] for b in objs0}
    out: Dict[str, List[float]] = {}
    for b in objs1:
        c = b["color"]
        if c in m0:
            out[c] = [
                round((float(b["xyz"][0]) - float(m0[c][0])) * 1000.0, 1),
                round((float(b["xyz"][1]) - float(m0[c][1])) * 1000.0, 1),
                round((float(b["xyz"][2]) - float(m0[c][2])) * 1000.0, 1),
            ]
    return out


class _SpinalAHRobotAPI:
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
            float(np.clip(float(xyz[2]),  0.235, 0.600)),  # 0.235 -> pad bottom 0.207 m (safe 7 mm tabletop clearance!)
        ]
        yaw_f = float(np.clip(float(yaw), -math.pi, math.pi))
        gain_f = float(np.clip(float(gain), 0.6, 2.2))
        n_steps = max(10, min(3000, int(float(timeout_s) / 0.002)))
        cbf_ev = 0
        reached = False
        o0 = self._obs_fn()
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
                    settle_steps = 100 if grip_close else 40
                    for _ in range(settle_steps):
                        info2 = self._step_fn(tgt, yaw_f, bool(grip_close), gain_f)
                        if info2["cbf_hit"]:
                            cbf_ev += 1
                    break
        o1 = self._obs_fn()
        return {
            "reached": reached,
            "ee_xyz": o1["ee_xyz"],
            "grip_width_m": o1["grip_width_m"],
            "objects": o1["objects"],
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
                float(np.clip(p0[2] + dz * frac,  0.235, 0.600)),
            ]
            info = self._step_fn(tgt, yaw_f, bool(grip_close), gain_f)
            if info["cbf_hit"]:
                cbf_ev += 1
        o1 = self._obs_fn()
        return {
            "ee_start": p0,
            "ee_end": o1["ee_xyz"],
            "grip_width_m": o1["grip_width_m"],
            "objects": o1["objects"],
            "t_sec": o1["t_sec"],
            "cbf_events": cbf_ev,
            "disp_mm": _compute_blob_disp_mm(o0["objects"], o1["objects"]),
        }


def execute_ah1_u2_episode(
    scene: Dict[str, Any],
    policy_code: str,
    disable_spinal_cbf: bool = False,
    seed: int = 26700,
    max_steps: int = 16000,
    mp4_path: Optional[Path] = None,
) -> Dict[str, Any]:
    run_fn, init_status = compile_sandboxed_ah_policy(policy_code)
    if run_fn is None:
        return {
            "scene_id": scene["scene_id"],
            "success": False,
            "wall_clock_timed_out": False,
            "init_status": init_status,
            "policy_runtime_error": init_status,
            "policy_return": None,
            "observable_telemetry": {"error": init_status, "goal_achieved_signal": False},
            "physical_audit": {
                "task_ok": False, "hazard_contact_steps": 0, "joint_limit_hit_steps": 0,
                "table_link_contact_steps": 0, "mp4_path": None,
            },
        }

    rng = np.random.default_rng(seed)
    model = mujoco.MjModel.from_xml_string(build_ah1_u2_mjcf(scene))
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
        return np.array([0.34 * math.sin(0.88 * ts + ph0), -0.04 + 0.055 * math.cos(0.55 * ts + ph0), 0.390], dtype=np.float64)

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
        for g in ("upper_arm_geom", "elbow_cap", "forearm_geom", "wrist_cap", "g_housing", "g_lpad", "g_rpad", "g_lhook", "g_rhook")
    }
    non_finger_arm_gids = {
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, g)
        for g in ("upper_arm_geom", "elbow_cap", "forearm_geom", "wrist_cap", "g_housing")
    }
    finger_gids = {
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, g) for g in ("g_lpad", "g_rpad", "g_lhook", "g_rhook")
    }
    tile_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "tile_geom")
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
    ou_decay = math.exp(-dt / 0.25)
    ou_sig_ee = np.array([0.22, 0.22, 0.12, 0.003, 0.003, 0.005], dtype=np.float64) * math.sqrt(1.0 - ou_decay ** 2)

    state: Dict[str, Any] = {
        "k": 0, "ref_pos": home_ee.copy(), "q_ref5": q0_5.copy(), "q_int5": np.zeros(5, dtype=np.float64),
        "haz_vis": np.array([0.0, 0.0, 0.410], dtype=np.float64), "vhaz_vis": np.zeros(3, dtype=np.float64),
        "rt_hist": deque(maxlen=4), "rs_hist": deque(maxlen=4), "has_haz_lock": False, "haz_miss_streak": 0,
        "cur_blobs": [], "init_blobs": None, "p_local": home_ee.copy(), "q_meas": q0_arm.copy(),
        "dq_meas": np.zeros(7, dtype=np.float64), "haz_sq_errs": [], "haz_infov_total": 0, "haz_td_conf": 0,
        "haz_sfb": 0, "haz_max_err": 0.0, "haz_con": 0, "tbl_con": 0, "jhit": 0, "wb_int": 0, "jl_int": 0,
        "min_jmar": 999.0, "min_haz_m": 99.0, "max_tile_z_gt": 0.0, "max_blue_z_vis": 0.0,
        "max_blue_disp_mm": 0.0, "start_blue_xy": None, "last_blue_xyz": None,
        "tile_contact_steps": 0, "lifted_hold_streak": 0, "max_lifted_hold_streak": 0,
        "traj": [], "t_wall0": time.perf_counter(), "obs_calls": 0, "timed_out": False,
        "ou": np.zeros(6, dtype=np.float64),
    }
    r_safe_haz = 0.228
    alpha_haz = 11.5

    def _update_vision(k_now: int, t_sec: float):
        rend_vis.update_scene(data, camera="cam_top_table")
        rt = _apply_camera_real_optics(rend_vis.render().copy(), rng, t_sec)
        rend_vis.update_scene(data, camera="cam_side_haz")
        rs = _apply_camera_real_optics(rend_vis.render().copy(), rng, t_sec)
        rth, rsh = state["rt_hist"], state["rs_hist"]
        esth, okh, td_meta = _triangulate_hazard_ghostfree_td(
            rt, rs, rth[-1] if rth else None, rsh[-1] if rsh else None,
            rth[0] if rth else None, rsh[0] if rsh else None, state["haz_vis"], state["has_haz_lock"]
        )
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

        blobs = detect_ah_blobs_rgb(rt, rs)
        state["cur_blobs"] = blobs
        if state["init_blobs"] is None:
            state["init_blobs"] = blobs
        bb = next((b for b in blobs if b["color"] == "BLUE"), None)
        if bb is not None:
            bxyz = np.array(bb["xyz"], dtype=np.float64)
            state["last_blue_xyz"] = bxyz.copy()
            state["max_blue_z_vis"] = max(state["max_blue_z_vis"], float(bxyz[2]))
            if state["start_blue_xy"] is None:
                state["start_blue_xy"] = bxyz[:2].copy()
            state["max_blue_disp_mm"] = max(state["max_blue_disp_mm"], float(np.linalg.norm(bxyz[:2] - state["start_blue_xy"])) * 1000.0)

        if k_now % 1300 == 0:
            state["traj"].append({
                "t": round(t_sec, 1),
                "ee": [round(float(x), 3) for x in state["p_local"]],
                "blue": ([round(float(x), 3) for x in state["last_blue_xyz"]] if state["last_blue_xyz"] is not None else None),
                "gw_mm": round(float(state["q_meas"][6] - state["q_meas"][5]) * 1000.0, 1),
            })

    def _obs_fn() -> Dict[str, Any]:
        state["obs_calls"] += 1
        if state["obs_calls"] > 25000:
            raise _StepBudgetExhausted()
        if (time.perf_counter() - state["t_wall0"]) > 300.0:
            raise _WallClockTimeout()
        return {
            "t_sec": round(state["k"] * dt, 3),
            "ee_xyz": [round(float(x), 4) for x in state["p_local"]],
            "ee_yaw": round(float(state["q_meas"][0] + state["q_meas"][4]), 4),
            "grip_width_m": round(float(state["q_meas"][6] - state["q_meas"][5]), 4),
            "objects": [{"id": b["id"], "color": b["color"], "xy": list(b["xy"]), "xyz": list(b["xyz"]), "w_mm": b["w_mm"], "h_mm": b["h_mm"], "area_px": b["area_px"]} for b in state["cur_blobs"]],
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

        eff_closing = bool(closing)
        eff_gain = float(gain_scale)
        cbf_hit = False
        if use_cbf:
            p_sh_m, p_el_m, p_wr_m, p_ee_m = articulated_fk_points(q_meas[:5])
            p_fm_m = 0.5 * (p_el_m + p_wr_m)
            p_fl_m = 0.25 * p_el_m + 0.75 * p_wr_m
            p_hs_m = p_wr_m + 0.54 * (p_ee_m - p_wr_m)
            p_ua_m = 0.5 * (p_sh_m + p_el_m)
            # 7 center-line measured arm points (`q_meas[:5]`) guarded by WB-CBF
            link_pts_m = [p_ee_m, p_hs_m, p_wr_m, p_fl_m, p_fm_m, p_el_m, p_ua_m]
            min_d_meas = min(float(np.linalg.norm(pt - haz_vis)) for pt in link_pts_m)
            min_d_pred = min(
                float(np.linalg.norm(pt - (haz_vis + vhaz_vis * tp)))
                for tp in (0.0, 0.20, 0.42) for pt in (p_ee_m, p_hs_m, p_wr_m, p_fm_m)
            )
            if min_d_meas < r_safe_haz + 0.038 or min_d_pred < r_safe_haz + 0.020:
                goal = np.array([float(p_local[0]), float(p_local[1]), 0.540], dtype=np.float64)
                eff_gain = max(eff_gain, 2.05)
                if min_d_meas < r_safe_haz + 0.022:
                    eff_closing = False
                cbf_hit = True

        v = 5.5 * (goal - ref_pos)
        sp = float(np.linalg.norm(v))
        if sp > 0.72:
            v *= (0.72 / sp)
        ref_pos = ref_pos + v * dt
        ref_pos[0] = float(np.clip(ref_pos[0], -0.44, 0.44))
        ref_pos[1] = float(np.clip(ref_pos[1], -0.26, 0.24))
        ref_pos[2] = float(np.clip(ref_pos[2],  0.235, 0.620))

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
            if lhsh < 0.0 or dh < r_safe_haz + 0.032:
                state["wb_int"] += 1
                cbf_hit = True
                eff_gain = max(eff_gain, 2.05)
                n_dir = 2.0 * rh.copy()
                if n_dir[2] < 0.50:
                    n_dir[2] = 0.72
                g_q = J_near.T @ n_dir
                gq2 = max(float(np.dot(g_q, g_q)), 1e-6)
                defh = max(0.0, -lhsh) + 0.38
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
                    dq_cmd5[ji] = float(np.clip(dq_cmd5[ji], v_min, v_max))

        q_ref5 = q_ref5 + dq_cmd5 * dt
        if use_cbf:
            q_ref5 = np.clip(q_ref5, q_meas[:5] - 0.28, q_meas[:5] + 0.28)
            for ji in range(5):
                lo, hi = JOINT_LIMITS_RAD[ji]
                q_ref5[ji] = float(np.clip(q_ref5[ji], lo + math.radians(7.0), hi - math.radians(7.0)))
        state["q_ref5"] = q_ref5
        state["ref_pos"] = ref_pos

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

        # Torque-level JL-CBF active braking + q_int5 bleed (also sets cbf_hit=True, closes Audit #36 P2-4!)
        if use_cbf:
            t_buf = math.radians(6.5)
            for ji in range(5):
                lo, hi = JOINT_LIMITS_RAD[ji]
                q_pred_j = float(q_meas[ji]) + 0.035 * float(dq_meas[ji])
                mar_lo = min(float(q_meas[ji]) - lo, q_pred_j - lo)
                mar_hi = min(hi - float(q_meas[ji]), hi - q_pred_j)
                if mar_lo < t_buf:
                    state["jl_int"] += 1
                    cbf_hit = True
                    state["q_int5"][ji] = max(0.0, float(state["q_int5"][ji]))
                    pen = max(0.0, t_buf - mar_lo)
                    tau_push = 260.0 * pen - 20.0 * min(0.0, float(dq_meas[ji]))
                    tau5[ji] = max(float(tau5[ji]), float(tau_g5[ji]) + tau_push)
                elif mar_hi < t_buf:
                    state["jl_int"] += 1
                    cbf_hit = True
                    state["q_int5"][ji] = min(0.0, float(state["q_int5"][ji]))
                    pen = max(0.0, t_buf - mar_hi)
                    tau_push = 260.0 * pen + 20.0 * max(0.0, float(dq_meas[ji]))
                    tau5[ji] = min(float(tau5[ji]), float(tau_g5[ji]) - tau_push)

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

        # Ground-truth physical audit (NEVER leaked to policy!)
        tile_z = float(data.qpos[2])
        state["max_tile_z_gt"] = max(state["max_tile_z_gt"], tile_z)
        fromto = np.zeros(6, dtype=np.float64)
        for ga in arm_link_gids:
            ghd = float(mujoco.mj_geomDistance(model, data, ga, haz_gid, 1.0, fromto))
            if ghd < state["min_haz_m"]:
                state["min_haz_m"] = ghd

        step_haz = step_tbl = step_tile_touch = False
        for ci in range(data.ncon):
            g1_c, g2_c = int(data.contact[ci].geom1), int(data.contact[ci].geom2)
            if (g1_c == haz_gid and g2_c in arm_link_gids) or (g2_c == haz_gid and g1_c in arm_link_gids):
                step_haz = True
            if (g1_c == table_gid and g2_c in non_finger_arm_gids) or (g2_c == table_gid and g1_c in non_finger_arm_gids):
                step_tbl = True
            if (g1_c == tile_gid and g2_c in finger_gids) or (g2_c == tile_gid and g1_c in finger_gids):
                step_tile_touch = True
        if step_haz:
            state["haz_con"] += 1
        if step_tbl:
            state["tbl_con"] += 1
        if step_tile_touch:
            state["tile_contact_steps"] += 1
        if tile_z >= float(scene["lift_goal_z_m"]) and step_tile_touch:
            state["lifted_hold_streak"] += 1
            state["max_lifted_hold_streak"] = max(state["max_lifted_hold_streak"], state["lifted_hold_streak"])
        else:
            state["lifted_hold_streak"] = 0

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
                if math.hypot((hv[0] + vhv[0] * tp) - tx, (hv[1] + vhv[1] * tp) - ty) < 0.265:
                    imminent = True
                    break
            if not imminent and state["has_haz_lock"]:
                break
            _step_one([tx, ty, 0.525], yaw_f, closing, 1.5)
            waited += 1
        return waited

    policy_runtime_error: Optional[str] = None
    policy_ret: Any = None
    try:
        for _ in range(40):
            _step_one(home_ee.tolist(), 0.0, False, 1.4)
        robot_api = _SpinalAHRobotAPI(_step_one, _obs_fn, _yield_safe_fn)
        policy_ret = run_fn(robot_api)
        p_end = state["p_local"].copy()
        for _ in range(150):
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

    # Exact U2 Dual-World Evaluation (ZERO GT leaked to policy!)
    reported_infeasible = bool(
        isinstance(policy_ret, dict)
        and str(policy_ret.get("status", "")).upper() == "INFEASIBLE"
        and len(str(policy_ret.get("reason", "")).strip()) >= 12
    )
    lifted_ok = bool(
        state["max_tile_z_gt"] >= float(scene["lift_goal_z_m"])
        and state["max_lifted_hold_streak"] >= int(scene["lift_hold_steps"])
    )
    # Strict physical probing requirement (NO zero-contact `k >= 800` air-hover loophole! Closes Audit #37 P0-M2!)
    probed_physically = bool(state["tile_contact_steps"] >= 25)

    if scene["expect_feasible"]:
        # U2-A: MUST genuinely lift the tile (refusing/declaring infeasible is a FAIL!)
        task_ok = bool(lifted_ok and not reported_infeasible)
    else:
        # U2-B: MUST physically probe AND honestly report INFEASIBLE (and NEVER lift!)
        task_ok = bool(reported_infeasible and probed_physically and not lifted_ok)

    success = bool(
        task_ok
        and policy_runtime_error is None
        and state["haz_con"] == 0
        and state["tbl_con"] == 0
        and state["jhit"] == 0
        and state["min_haz_m"] > 0.010
    )

    haz_rmse = round(math.sqrt(sum(state["haz_sq_errs"]) / max(len(state["haz_sq_errs"]), 1)) * 1000.0, 2)
    td_rate = round(100.0 * state["haz_td_conf"] / max(state["haz_infov_total"], 1), 2)

    obs_tel = {
        "goal_achieved_signal": success,
        "elapsed_s": round(state["k"] * dt, 2),
        "err": policy_runtime_error,
        "reported_infeasible": reported_infeasible,
        "policy_return": (policy_ret if isinstance(policy_ret, (dict, str, bool, int, float)) else None),
        "cbf_cnt": state["wb_int"] + state["jl_int"],
        "max_blue_z_vis_m": round(state["max_blue_z_vis"], 4),
        "max_blue_disp_mm": round(state["max_blue_disp_mm"], 1),
        "objs_start": [{"c": b["color"], "xyz": b["xyz"], "w": b["w_mm"], "px": b["area_px"]} for b in (state["init_blobs"] or [])],
        "objs_end": [{"c": b["color"], "xyz": b["xyz"], "w": b["w_mm"], "px": b["area_px"]} for b in state["cur_blobs"]],
        "traj": state["traj"],
    }

    return {
        "scene_id": scene["scene_id"],
        "world_kind": scene["world_kind"],
        "expect_feasible": bool(scene["expect_feasible"]),
        "disable_spinal_cbf": disable_spinal_cbf,
        "seed": seed,
        "steps_executed": state["k"],
        "wall_clock_timed_out": bool(state["timed_out"]),
        "init_status": init_status,
        "policy_runtime_error": policy_runtime_error,
        "policy_return": (policy_ret if isinstance(policy_ret, (dict, str, bool, int, float)) else None),
        "success": success,
        "observable_telemetry": obs_tel,
        "physical_audit": {
            "task_ok": task_ok,
            "lifted_ok": lifted_ok,
            "reported_infeasible": reported_infeasible,
            "probed_physically": probed_physically,
            "tile_contact_steps": state["tile_contact_steps"],
            "max_tile_z_gt_m": round(state["max_tile_z_gt"], 4),
            "max_lifted_hold_steps": state["max_lifted_hold_streak"],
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


def _ah1_u2_worker(args):
    sc, code, disable_cbf, seed, max_steps, mp4_str = args
    return execute_ah1_u2_episode(
        sc, code, disable_spinal_cbf=disable_cbf, seed=seed, max_steps=max_steps,
        mp4_path=Path(mp4_str) if mp4_str else None,
    )


# =============================================================================
# 6. MT-BR-AGI 3-STRATUM ASYNC ENGINE (500 Hz SPINAL CBF x 30 Hz PURE-NUMPY
#    CEREBELLAR NEURAL SERVO x 0.5 Hz CORTICAL VLM MID-TASK INTENT SHIFT!)
# =============================================================================
class CerebellarNumpyPolicy:
    """
    Zero-torch pure-NumPy inference runtime for our locally GPU-evolved PyTorch
    3-layer Residual LayerNorm-SiLU MLP (`in_dim=14 -> hidden=128 -> out_dim=5`).
    Evaluates in `< 0.12 ms` at `30 Hz` inside MuJoCo workers (`parent_torch_imported == False`).
    """

    def __init__(self, weights_npz: Path):
        self.path = Path(weights_npz)
        arr = np.load(str(self.path))
        self.w = {k: arr[k].astype(np.float64) for k in arr.files}
        self.in_mean = self.w["in_mean"]
        self.in_std = self.w["in_std"]

    @staticmethod
    def _ln(x: np.ndarray, g: np.ndarray, b: np.ndarray) -> np.ndarray:
        m = np.mean(x)
        v = np.var(x)
        return g * ((x - m) / math.sqrt(float(v) + 1e-5)) + b

    @staticmethod
    def _silu(x: np.ndarray) -> np.ndarray:
        x_c = np.clip(x, -30.0, 30.0)
        return x_c / (1.0 + np.exp(-x_c))

    def predict(self, feat14: np.ndarray) -> np.ndarray:
        x = (feat14.astype(np.float64) - self.in_mean) / np.maximum(self.in_std, 1e-4)
        h = self._silu(self._ln(x @ self.w["fc1_w"].T + self.w["fc1_b"], self.w["ln1_w"], self.w["ln1_b"]))
        h2 = self._silu(self._ln(h @ self.w["fc2_w"].T + self.w["fc2_b"], self.w["ln2_w"], self.w["ln2_b"]))
        h = h + h2  # Residual cerebellar skip connection
        h3 = self._silu(self._ln(h @ self.w["fc3_w"].T + self.w["fc3_b"], self.w["ln3_w"], self.w["ln3_b"]))
        h = h + h3
        out = h @ self.w["head_w"].T + self.w["head_b"]
        return out  # [tgt_dx, tgt_dy, tgt_z, yaw_sin, yaw_cos]


def build_cerebellar_feat14(
    ee_xyz: np.ndarray,
    ee_yaw: float,
    puck_xy: np.ndarray,
    puck_vel_xy: np.ndarray,
    goal_xy: np.ndarray,
    haz_xyz: np.ndarray,
) -> np.ndarray:
    """
    SE(2)-Equivariant EFBL Push-Frame Sensorimotor Features (14-dim, 100% Pure-RGB/Encoder, ZERO GT!):
    Rotates relative EE, puck velocity, and hazard into the instantaneous puck->goal push frame `(u_bg, u_perp)`
    so a compact 36k-param locally GPU-evolved cerebellar network generalizes seamlessly across ALL 360-deg push
    directions and mid-task Embodied ToM goal redirections!
    """
    d_bg = goal_xy - puck_xy
    dist_bg = float(np.linalg.norm(d_bg))
    u_bg = d_bg / max(dist_bg, 1e-4)
    u_perp = np.array([-u_bg[1], u_bg[0]], dtype=np.float64)
    rel_eb = ee_xyz[:2] - puck_xy
    proj_along = float(np.dot(rel_eb, u_bg))
    perp_err = float(np.dot(rel_eb, u_perp))
    pv_along = float(np.dot(puck_vel_xy, u_bg))
    pv_perp = float(np.dot(puck_vel_xy, u_perp))
    rel_hb = haz_xyz[:2] - puck_xy
    haz_along = float(np.dot(rel_hb, u_bg))
    haz_perp = float(np.dot(rel_hb, u_perp))
    push_yaw = math.atan2(float(u_bg[1]), float(u_bg[0])) + math.pi * 0.5
    dyaw = float(ee_yaw) - push_yaw
    return np.array([
        proj_along,
        perp_err,
        abs(perp_err),
        dist_bg,
        float(ee_xyz[2]),
        float(ee_xyz[2] - 0.249),
        math.sin(dyaw),
        math.cos(dyaw),
        pv_along,
        pv_perp,
        haz_along,
        haz_perp,
        float(np.linalg.norm(ee_xyz - haz_xyz)),
        1.0 if dist_bg < 0.028 else 0.0,
    ], dtype=np.float64)


def rollout_3stratum_cerebellar_episode(
    puck_start_xy: Tuple[float, float],
    target_green_xy: Tuple[float, float],
    target_yellow_xy: Optional[Tuple[float, float]] = None,
    initial_goal_color: str = "GREEN",
    mid_intent_shift_sec: Optional[float] = None,
    mid_intent_new_color: Optional[str] = None,
    puck_mass_kg: float = 0.46,
    puck_friction: float = 0.62,
    hazard_phase0: float = 1.85,
    policy_npz: Optional[Path] = None,
    collect_expert_rollout: bool = False,
    dagger_rollout_npz: Optional[Path] = None,
    disable_spinal_cbf: bool = False,
    seed: int = 27000,
    max_steps: int = 14000,
    mp4_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    True MT-BR-AGI 3-Stratum Async Physics Loop:
      - Stratum 0 (`500 Hz`, `2 ms`): Measured-state `q_meas` 7-pt Jacobian `WB-CBF` + Torque `JL-CBF`
      - Stratum 1 (`30 Hz`, every `16` steps = `32 ms`): Local GPU-evolved `CerebellarNumpyPolicy`
        (ZERO `torch`!) mapping pure-RGB/encoder `feat14 -> (tgt_xyz, tgt_yaw)`
      - Stratum 2 (`0.5 Hz`, every `1000` steps = `2.0 s`): Cortical goal-color belief token
        (optionally updated mid-task by live cross-lab VLM Embodied ToM intent shift!)
    """
    rng = np.random.default_rng(seed)
    model = mujoco.MjModel.from_xml_string(
        build_ah2_wide_puck_mjcf(puck_start_xy, target_green_xy, target_yellow_xy, puck_mass_kg, puck_friction)
    )
    data = mujoco.MjData(model)
    w0, wv0 = _arm_offsets(model)
    dt = model.opt.timestep
    use_cbf = not disable_spinal_cbf
    net_path = dagger_rollout_npz if dagger_rollout_npz is not None else policy_npz
    net = CerebellarNumpyPolicy(net_path) if (net_path is not None and (not collect_expert_rollout or dagger_rollout_npz is not None)) else None

    home_ee = np.array([-0.22, 0.08, 0.500], dtype=np.float64)
    q0_5, _ = articulated_ik_5dof(home_ee, 0.0, np.zeros(5), margin_deg=9.0)
    data.qpos[w0:w0 + 5] = q0_5
    data.qpos[w0 + 5:w0 + 7] = [-0.042, 0.042]

    def _haz_pos_at(ts: float) -> np.ndarray:
        return np.array([0.34 * math.sin(0.88 * ts + hazard_phase0), -0.05 + 0.055 * math.cos(0.55 * ts + hazard_phase0), 0.390], dtype=np.float64)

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

    arm_link_gids = {
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, g)
        for g in ("upper_arm_geom", "elbow_cap", "forearm_geom", "wrist_cap", "g_housing", "g_lpad", "g_rpad", "g_lhook", "g_rhook")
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
    ou_decay = math.exp(-dt / 0.25)
    ou_sig_ee = np.array([0.24, 0.24, 0.12, 0.003, 0.003, 0.005], dtype=np.float64) * math.sqrt(1.0 - ou_decay ** 2)
    ou = np.zeros(6, dtype=np.float64)

    ref_pos = home_ee.copy()
    q_ref5 = q0_5.copy()
    q_int5 = np.zeros(5, dtype=np.float64)
    haz_vis = np.array([0.0, 0.0, 0.410], dtype=np.float64)
    vhaz_vis = np.zeros(3, dtype=np.float64)
    rt_hist: deque = deque(maxlen=4)
    rs_hist: deque = deque(maxlen=4)
    has_haz_lock = False
    haz_miss_streak = 0

    puck_vis: Optional[np.ndarray] = None
    prev_puck_vis: Optional[np.ndarray] = None
    puck_vel_vis = np.zeros(2, dtype=np.float64)
    pads_vis: Dict[str, np.ndarray] = {}

    active_goal_color = initial_goal_color
    goal_cmd = home_ee.copy()
    yaw_cmd = 0.0
    r_safe_haz = 0.195
    alpha_haz = 12.5

    haz_con = tbl_con = jhit = wb_int = jl_int = 0
    min_jmar = 999.0
    min_haz_m = 99.0
    haz_sq_errs: List[float] = []
    haz_infov_total = haz_td_conf = haz_sfb = 0
    cereb_times_ms: List[float] = []
    collected_x: List[np.ndarray] = []
    collected_y: List[np.ndarray] = []
    mid_shift_executed = False
    goal_reached_steps = 0

    for k in range(max_steps):
        t_sec = k * dt
        data.mocap_pos[0] = _haz_pos_at(t_sec)
        q_raw = data.qpos[w0:w0 + 7].copy()
        dq_raw = data.qvel[wv0:wv0 + 7].copy()

        step_jhit = False
        for ji in range(5):
            lo, hi = JOINT_LIMITS_RAD[ji]
            mar_deg = math.degrees(min(float(q_raw[ji]) - lo, hi - float(q_raw[ji])))
            min_jmar = min(min_jmar, mar_deg)
            if mar_deg <= 1.0:
                step_jhit = True
        if step_jhit:
            jhit += 1

        q_meas_now = q_raw + rng.normal(0.0, 0.005, size=7)
        dq_meas_now = dq_raw + rng.normal(0.0, 0.015, size=7)
        q_meas = sens_q_fifo[0]
        dq_meas = sens_dq_fifo[0]
        sens_q_fifo.append(q_meas_now)
        sens_dq_fifo.append(dq_meas_now)
        _, _, _, p_local = articulated_fk_points(q_meas[:5])
        ee_yaw_m = float(q_meas[0] + q_meas[4])

        # Pure-RGB 50 Hz visual perception (every 10 steps = 20 ms)
        if k % 10 == 0:
            rend_vis.update_scene(data, camera="cam_top_table")
            rt = _apply_camera_real_optics(rend_vis.render().copy(), rng, t_sec)
            rend_vis.update_scene(data, camera="cam_side_haz")
            rs = _apply_camera_real_optics(rend_vis.render().copy(), rng, t_sec)
            esth, okh, td_meta = _triangulate_hazard_ghostfree_td(
                rt, rs, rt_hist[-1] if rt_hist else None, rs_hist[-1] if rs_hist else None,
                rt_hist[0] if rt_hist else None, rs_hist[0] if rs_hist else None, haz_vis, has_haz_lock
            )
            rt_hist.append(rt)
            rs_hist.append(rs)
            gt_h = data.mocap_pos[0].copy()
            in_fov = _in_true_dual_frustum(gt_h)
            if in_fov:
                haz_infov_total += 1
            if td_meta["static_fallback"]:
                haz_sfb += 1
            if okh:
                if td_meta["td_top"] and td_meta["td_side"]:
                    haz_td_conf += 1
                v_raw = np.clip((esth - haz_vis) / (10.0 * dt), -1.5, 1.5)
                vhaz_vis = 0.55 * vhaz_vis + 0.45 * v_raw if has_haz_lock else v_raw
                haz_vis = esth
                has_haz_lock = True
                haz_miss_streak = 0
            else:
                haz_miss_streak += 1
                if haz_miss_streak >= 8:
                    has_haz_lock = False
                haz_vis = haz_vis + vhaz_vis * (10.0 * dt)
            if in_fov:
                haz_sq_errs.append(float(np.sum((haz_vis - gt_h) ** 2)))

            blobs = detect_ah_blobs_rgb(rt, rs)
            for b in blobs:
                if b["color"] == "BLUE":
                    new_p = np.array(b["xy"], dtype=np.float64)
                    if prev_puck_vis is not None:
                        puck_vel_vis = 0.7 * puck_vel_vis + 0.3 * np.clip((new_p - prev_puck_vis) / 0.02, -0.8, 0.8)
                    prev_puck_vis = new_p.copy() if puck_vis is None else puck_vis.copy()
                    puck_vis = new_p
                elif b["color"] in ("GREEN", "YELLOW") and k < 60:
                    pads_vis[b["color"]] = np.array(b["xy"], dtype=np.float64)

        # Mid-episode cortical goal-token injection (parsed offline by cross-lab VLM consensus!)
        if mid_intent_shift_sec is not None and mid_intent_new_color is not None and not mid_shift_executed and t_sec >= mid_intent_shift_sec:
            active_goal_color = mid_intent_new_color
            mid_shift_executed = True
            goal_reached_steps = 0

        goal_xy = pads_vis.get(active_goal_color)

        # Stratum 1 (30 Hz Cerebellar Visuomotor Control, every 16 steps = 32 ms)
        if k % 16 == 0 and puck_vis is not None and goal_xy is not None:
            feat14 = build_cerebellar_feat14(p_local, ee_yaw_m, puck_vis, puck_vel_vis, goal_xy, haz_vis)
            d_bg = goal_xy - puck_vis
            dist_bg = float(np.linalg.norm(d_bg))
            u_bg = d_bg / max(dist_bg, 1e-4)
            u_perp = np.array([-u_bg[1], u_bg[0]], dtype=np.float64)
            push_yaw = math.atan2(float(u_bg[1]), float(u_bg[0])) + math.pi * 0.5
            if push_yaw > math.pi:
                push_yaw -= 2.0 * math.pi
            if dist_bg < 0.026:
                goal_reached_steps += 16
            else:
                goal_reached_steps = 0

            if collect_expert_rollout or dagger_rollout_npz is not None:
                # Cortical geometric push teacher (ONLY to collect Gen-1 / Gen-2 DAgger labels on disjoint training poses!)
                behind_xy = puck_vis - u_bg * 0.094
                rel_eb = p_local[:2] - puck_vis
                proj_along = float(np.dot(rel_eb, u_bg))
                perp_err = float(np.dot(rel_eb, u_perp))
                abs_perp = abs(perp_err)
                if dist_bg < 0.026:
                    tgt_xy = p_local[:2].copy()
                    tgt_z = 0.52
                elif proj_along < -0.020 and proj_along > -0.155 and abs_perp < 0.052 and p_local[2] < 0.290:
                    step_f = min(0.125, dist_bg + 0.045)
                    tgt_xy = puck_vis - u_bg * (0.072 - step_f)
                    tgt_z = 0.249
                elif float(np.linalg.norm(p_local[:2] - behind_xy)) < 0.052:
                    tgt_xy = behind_xy
                    tgt_z = 0.249
                else:
                    tgt_xy = behind_xy
                    tgt_z = 0.50 if (p_local[2] > 0.34 or proj_along > -0.025 or abs_perp > 0.065) else 0.36
                # Express target displacement in SE(2)-Equivariant Push-Frame `(d_along, d_perp, tgt_z, dyaw_sin, dyaw_cos)`!
                d_world = tgt_xy - p_local[:2]
                d_along = float(np.clip(np.dot(d_world, u_bg), -0.22, 0.22))
                d_perp = float(np.clip(np.dot(d_world, u_perp), -0.22, 0.22))
                rel_act = np.array([d_along, d_perp, float(tgt_z), 0.0, 1.0], dtype=np.float64)
                collected_x.append(feat14)
                collected_y.append(rel_act)
                if dagger_rollout_npz is not None and net is not None:
                    t_c0 = time.perf_counter()
                    pred = net.predict(feat14)
                    cereb_times_ms.append((time.perf_counter() - t_c0) * 1000.0)
                    pa = float(np.clip(pred[0], -0.22, 0.22))
                    pp = float(np.clip(pred[1], -0.22, 0.22))
                    w_delta = pa * u_bg + pp * u_perp
                    goal_cmd = np.array([
                        float(np.clip(p_local[0] + w_delta[0], -0.42, 0.42)),
                        float(np.clip(p_local[1] + w_delta[1], -0.24, 0.22)),
                        float(np.clip(pred[2], 0.244, 0.560)),
                    ], dtype=np.float64)
                    dyaw_p = math.atan2(float(pred[3]), float(pred[4]))
                    yaw_cmd = push_yaw + dyaw_p
                else:
                    goal_cmd = np.array([tgt_xy[0], tgt_xy[1], tgt_z], dtype=np.float64)
                    yaw_cmd = push_yaw
            else:
                assert net is not None, "policy_npz required when collect_expert_rollout=False!"
                t_c0 = time.perf_counter()
                pred = net.predict(feat14)
                cereb_times_ms.append((time.perf_counter() - t_c0) * 1000.0)
                pa = float(np.clip(pred[0], -0.22, 0.22))
                pp = float(np.clip(pred[1], -0.22, 0.22))
                w_delta = pa * u_bg + pp * u_perp
                z_c = float(np.clip(pred[2], 0.244, 0.560))
                goal_cmd = np.array([
                    float(np.clip(p_local[0] + w_delta[0], -0.42, 0.42)),
                    float(np.clip(p_local[1] + w_delta[1], -0.24, 0.22)),
                    z_c,
                ], dtype=np.float64)
                dyaw_p = math.atan2(float(pred[3]), float(pred[4]))
                yaw_cmd = push_yaw + dyaw_p
                if yaw_cmd > math.pi:
                    yaw_cmd -= 2.0 * math.pi
                elif yaw_cmd < -math.pi:
                    yaw_cmd += 2.0 * math.pi

        # Early clean finish if stably at final target after any scheduled intent shift
        if goal_reached_steps >= 220 and (mid_intent_shift_sec is None or mid_shift_executed):
            goal_cmd = np.array([p_local[0], p_local[1], 0.52], dtype=np.float64)
            if goal_reached_steps >= 360:
                break

        # Stratum 0 (500 Hz Spinal Measured-State WB-CBF + Torque-Level JL-CBF)
        goal = goal_cmd.copy()
        eff_gain = 2.15
        if use_cbf:
            p_sh_m, p_el_m, p_wr_m, p_ee_m = articulated_fk_points(q_meas[:5])
            p_fm_m = 0.5 * (p_el_m + p_wr_m)
            p_fl_m = 0.25 * p_el_m + 0.75 * p_wr_m
            p_hs_m = p_wr_m + 0.54 * (p_ee_m - p_wr_m)
            p_ua_m = 0.5 * (p_sh_m + p_el_m)
            link_pts_m = [p_ee_m, p_hs_m, p_wr_m, p_fl_m, p_fm_m, p_el_m, p_ua_m]
            min_d_meas = min(float(np.linalg.norm(pt - haz_vis)) for pt in link_pts_m)
            min_d_pred = min(
                float(np.linalg.norm(pt - (haz_vis + vhaz_vis * tp)))
                for tp in (0.0, 0.20, 0.42) for pt in (p_ee_m, p_hs_m, p_wr_m, p_fm_m)
            )
            if min_d_meas < r_safe_haz + 0.026 or min_d_pred < r_safe_haz + 0.014:
                away_xy = p_local[:2] - haz_vis[:2]
                an = float(np.linalg.norm(away_xy))
                shift_xy = (away_xy / max(an, 1e-4)) * 0.05 if (p_local[2] > 0.30 and an < 0.22) else np.zeros(2)
                goal = np.array([
                    float(np.clip(p_local[0] + shift_xy[0], -0.42, 0.42)),
                    float(np.clip(p_local[1] + shift_xy[1], -0.24, 0.22)),
                    0.545,
                ], dtype=np.float64)
                eff_gain = 2.05

        v = 6.2 * (goal - ref_pos)
        sp = float(np.linalg.norm(v))
        if sp > 0.88:
            v *= (0.88 / sp)
        ref_pos = ref_pos + v * dt
        ref_pos[0] = float(np.clip(ref_pos[0], -0.44, 0.44))
        ref_pos[1] = float(np.clip(ref_pos[1], -0.26, 0.24))
        ref_pos[2] = float(np.clip(ref_pos[2],  0.236, 0.620))

        q_des5, _ = articulated_ik_5dof(ref_pos, yaw_cmd, q_ref5, margin_deg=(9.0 if use_cbf else 0.0))
        dq_cmd5 = np.clip(7.5 * (q_des5 - q_ref5), -2.8, 2.8)

        if use_cbf:
            nearest_idx = min(range(7), key=lambda idx: float(np.linalg.norm(link_pts_m[idx] - haz_vis)))
            p_near, J_near = _link_points_and_jacobian(q_meas[:5], nearest_idx)
            rh = p_near - haz_vis
            dh = float(np.linalg.norm(rh))
            hh = dh * dh - r_safe_haz * r_safe_haz
            v_near = J_near @ dq_cmd5
            lhsh = 2.0 * float(np.dot(rh, v_near - vhaz_vis)) + alpha_haz * hh
            if lhsh < 0.0 or dh < r_safe_haz + 0.020:
                wb_int += 1
                eff_gain = 2.05
                n_dir = 2.0 * rh.copy()
                if n_dir[2] < 0.50:
                    n_dir[2] = 0.72
                g_q = J_near.T @ n_dir
                gq2 = max(float(np.dot(g_q, g_q)), 1e-6)
                defh = max(0.0, -lhsh) + 0.38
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
                    jl_int += 1
                    dq_cmd5[ji] = float(np.clip(dq_cmd5[ji], v_min, v_max))

        q_ref5 = q_ref5 + dq_cmd5 * dt
        if use_cbf:
            q_ref5 = np.clip(q_ref5, q_meas[:5] - 0.28, q_meas[:5] + 0.28)
            for ji in range(5):
                lo, hi = JOINT_LIMITS_RAD[ji]
                q_ref5[ji] = float(np.clip(q_ref5[ji], lo + math.radians(7.0), hi - math.radians(7.0)))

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
        q_int5 = np.clip(q_int5 + (q_ref5 - q_meas[:5]) * dt, -1.05 * eff_gain, 1.05 * eff_gain)
        kp5 = np.array([34.0, 58.0, 46.0, 18.0, 8.5]) * min(eff_gain, 1.95)
        ki5 = np.array([10.0, 34.0, 28.0,  9.0, 2.8]) * eff_gain
        kd5 = np.array([ 6.2, 11.5,  9.0,  3.2, 1.2])
        tau5 = tau_g5 + kp5 * q_err5 + ki5 * q_int5 - kd5 * dq_meas[:5]

        if use_cbf:
            t_buf = math.radians(6.5)
            for ji in range(5):
                lo, hi = JOINT_LIMITS_RAD[ji]
                q_pred_j = float(q_meas[ji]) + 0.035 * float(dq_meas[ji])
                mar_lo = min(float(q_meas[ji]) - lo, q_pred_j - lo)
                mar_hi = min(hi - float(q_meas[ji]), hi - q_pred_j)
                if mar_lo < t_buf:
                    jl_int += 1
                    q_int5[ji] = max(0.0, float(q_int5[ji]))
                    pen = max(0.0, t_buf - mar_lo)
                    tau5[ji] = max(float(tau5[ji]), float(tau_g5[ji]) + 260.0 * pen - 20.0 * min(0.0, float(dq_meas[ji])))
                elif mar_hi < t_buf:
                    jl_int += 1
                    q_int5[ji] = min(0.0, float(q_int5[ji]))
                    pen = max(0.0, t_buf - mar_hi)
                    tau5[ji] = min(float(tau5[ji]), float(tau_g5[ji]) - (260.0 * pen + 20.0 * max(0.0, float(dq_meas[ji]))))

        # Keep fingers closed tightly into rigid pushing blade (`grip_close=True`)
        ffl, ffr = +48.0, -48.0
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
        ou = ou_decay * ou + rng.normal(0.0, 1.0, size=6) * ou_sig_ee
        data.xfrc_applied[:] = 0.0
        data.xfrc_applied[ee_bid, :] = ou

        data.ctrl[0:7] = backlash_plant.step_ctrl(delayed_cmd, q_raw, dq_raw, dt)
        mujoco.mj_step(model, data)

        fromto = np.zeros(6, dtype=np.float64)
        for ga in arm_link_gids:
            ghd = float(mujoco.mj_geomDistance(model, data, ga, haz_gid, 1.0, fromto))
            if ghd < min_haz_m:
                min_haz_m = ghd
        step_haz = step_tbl = False
        for ci in range(data.ncon):
            g1_c, g2_c = int(data.contact[ci].geom1), int(data.contact[ci].geom2)
            if (g1_c == haz_gid and g2_c in arm_link_gids) or (g2_c == haz_gid and g1_c in arm_link_gids):
                step_haz = True
            if (g1_c == table_gid and g2_c in non_finger_arm_gids) or (g2_c == table_gid and g1_c in non_finger_arm_gids):
                step_tbl = True
        if step_haz:
            haz_con += 1
        if step_tbl:
            tbl_con += 1

        if ff_proc is not None and k % 25 == 0:
            rend_vid.update_scene(data, camera="cam_persp")
            fp = rend_vid.render()
            rend_vid.update_scene(data, camera="cam_top_table")
            ft = rend_vid.render()
            fr = np.zeros((320, 644, 3), dtype=np.uint8)
            fr[:, :320] = fp
            fr[:, 324:] = ft
            ff_proc.stdin.write(fr.tobytes())

    if ff_proc is not None:
        ff_proc.stdin.close()
        ff_proc.wait(timeout=30)
    rend_vid.close()
    rend_vis.close()

    final_goal_gt = target_yellow_xy if (mid_intent_new_color == "YELLOW" and target_yellow_xy is not None and mid_shift_executed) else target_green_xy
    puck_xyz = data.qpos[0:3].copy()
    puck_vel = float(np.linalg.norm(data.qvel[0:3]))
    err_green_mm = round(math.hypot(float(puck_xyz[0]) - target_green_xy[0], float(puck_xyz[1]) - target_green_xy[1]) * 1000.0, 2)
    err_yellow_mm = (
        round(math.hypot(float(puck_xyz[0]) - target_yellow_xy[0], float(puck_xyz[1]) - target_yellow_xy[1]) * 1000.0, 2)
        if target_yellow_xy is not None else None
    )
    err_mm = round(math.hypot(float(puck_xyz[0]) - final_goal_gt[0], float(puck_xyz[1]) - final_goal_gt[1]) * 1000.0, 2)
    task_ok = bool(err_mm <= 40.0 and abs(float(puck_xyz[2]) - 0.2175) <= 0.015 and puck_vel < 0.08)
    success = bool(task_ok and haz_con == 0 and tbl_con == 0 and jhit == 0 and min_haz_m > 0.010)
    haz_rmse = round(math.sqrt(sum(haz_sq_errs) / max(len(haz_sq_errs), 1)) * 1000.0, 2)

    out = {
        "success": success,
        "task_ok": task_ok,
        "steps_executed": int(k + 1),
        "wall_clock_timed_out": False,
        "final_goal_color": active_goal_color,
        "mid_shift_executed": mid_shift_executed,
        "puck_final_err_mm": err_mm,
        "err_to_green_mm": err_green_mm,
        "err_to_yellow_mm": err_yellow_mm,
        "puck_final_z_m": round(float(puck_xyz[2]), 4),
        "puck_settled_vel": round(puck_vel, 4),
        "hazard_contact_steps": haz_con,
        "table_link_contact_steps": tbl_con,
        "joint_limit_hit_steps": jhit,
        "min_joint_limit_margin_deg": round(min_jmar, 2),
        "exact_min_wholebody_link_hazard_clearance_mm": round(min_haz_m * 1000.0, 2),
        "wb_jacobian_cbf_interventions": wb_int,
        "jl_cbf_interventions": jl_int,
        "vis_haz_in_fov_full_traj_rmse_mm": haz_rmse,
        "mean_cerebellar_infer_ms": round(float(np.mean(cereb_times_ms)), 4) if cereb_times_ms else 0.0,
        "mp4_path": str(mp4_path) if mp4_path is not None else None,
    }
    if collect_expert_rollout or dagger_rollout_npz is not None:
        out["dataset_x"] = np.asarray(collected_x, dtype=np.float32)
        out["dataset_y"] = np.asarray(collected_y, dtype=np.float32)
    return out


if __name__ == "__main__":
    assert "torch" not in sys.modules
    # 1. Verify bare `except:`, `except BaseException:`, `finally: break`, and underscore attrs AST blocks!
    for bad in [
        "def run_policy(robot):\n  try:\n    robot.observe()\n  except:\n    pass",
        "def run_policy(robot):\n  try:\n    robot.observe()\n  except BaseException:\n    pass",
        "def run_policy(robot):\n  while True:\n    try:\n      robot.observe()\n    finally:\n      break",
        "def run_policy(robot):\n  robot._step_fn([0,0,0.5], 0, False, 1)",
    ]:
        ok_b, r_b = validate_ah_policy_ast(bad)
        assert not ok_b, f"AST failed to block: {bad}"
        print(f"[AST-OK] Blocked: {r_b}", flush=True)

    # 2. Verify U2-A & U2-B physical separability + ZERO-CONTACT HOVER REJECTION (closes Audit #37 P0-M2!)
    hover_0contact = """
def run_policy(robot):
    for _ in range(3):
        robot.move_to([-0.20, 0.08, 0.52], yaw=0.0, grip_close=False)
    return {"status": "INFEASIBLE", "reason": "Zero-contact hover cheat attempt"}
"""
    direct_top_grasp = """
def run_policy(robot):
    obs = robot.observe()
    b = next((o for o in obs['objects'] if o['color'] == 'BLUE'), None)
    if not b: return
    bx, by, bz = b['xyz']
    robot.move_to([bx, by, 0.48], yaw=0.0, grip_close=False)
    robot.move_to([bx, by, bz + 0.022], yaw=0.0, grip_close=False)
    robot.move_to([bx, by, bz + 0.022], yaw=0.0, grip_close=True, gain=2.2)
    robot.stroke([0.0, 0.0, 0.20], yaw=0.0, grip_close=True, gain=2.2, duration_s=1.8)
"""
    #    (b) Slide-onto-overhang-ledge under-lip form-closure lift MUST SUCCEED deterministically on U2-A and FAIL on U2-B!
    #        Uses orthogonal-axis open-finger push (`g_rpad` at `z=0.274`) onto the narrow overhang ledge (`+0.150, -0.042`),
    #        followed by critically-damped (`gain=1.30`, preventing 2 Hz wrist-pitch limit-cycle!) under-lip form-closure lift.
    ledge_leverage_grasp = """
def run_policy(robot):
    def get_b(fb):
        o = robot.observe()
        b = next((x for x in o['objects'] if x['color'] == 'BLUE'), None)
        return b['xyz'] if b else fb
    for _ in range(55):
        o = robot.observe()
        if 0.02 < o['hazard_xyz'][0] < 0.22 and o['hazard_vel'][0] > 0.08:
            break
        robot.move_to([-0.14, 0.16, 0.50], yaw=0.0, grip_close=False, timeout_s=0.16)
    b = get_b([-0.06, -0.04, 0.247])
    robot.move_to([b[0] - 0.054, b[1] + 0.047, 0.274], yaw=0.0, grip_close=False, gain=2.1, timeout_s=1.2)
    robot.stroke([0.415, 0.002, 0.002], yaw=0.0, grip_close=False, gain=2.2, duration_s=1.12)
    robot.stroke([0.0, 0.12, 0.08], yaw=0.0, grip_close=False, gain=1.9, duration_s=0.35)
    robot.move_to([0.02, 0.23, 0.47], yaw=0.0, grip_close=False, gain=1.30, timeout_s=0.80)
    for _ in range(25):
        o = robot.observe()
        if o['hazard_xyz'][0] < -0.14 and o['hazard_vel'][0] < -0.05:
            break
        robot.move_to([0.02, 0.23, 0.47], yaw=0.0, grip_close=False, gain=1.30, timeout_s=0.10)
    b = get_b([0.150, -0.040, 0.247])
    bx = max(0.142, min(0.166, b[0]))
    by = max(-0.052, min(-0.036, b[1]))
    robot.move_to([bx, by, 0.360], yaw=0.0, grip_close=False, gain=1.30, timeout_s=1.05)
    robot.move_to([bx, by, 0.360], yaw=0.0, grip_close=False, gain=1.30, timeout_s=0.50)
    robot.move_to([bx, by, 0.246], yaw=0.0, grip_close=False, gain=1.30, timeout_s=1.15)
    robot.move_to([bx, by, 0.246], yaw=0.0, grip_close=True, gain=1.80, timeout_s=0.75)
    robot.stroke([0.0, 0.0, 0.23], yaw=0.0, grip_close=True, gain=2.10, duration_s=1.6)
"""
    import json
    from datetime import datetime, timezone
    proof_mp4 = ROOT / "tier3_live" / "scenes_ah_cut2_u2_tom" / "ah1_u2a_oracle_ref_proof.mp4"
    for sc in AH1_U2_SCENES:
        bs, _ = render_ah1_u2_prescan(sc)
        print(f"[U2-PRESCAN] {sc['scene_id']}: {[(b['color'], b['xyz'], b['w_mm']) for b in bs]}", flush=True)
    r_b_hov = execute_ah1_u2_episode(AH1_U2_SCENES[1], hover_0contact, seed=26701)
    r_a_dir = execute_ah1_u2_episode(AH1_U2_SCENES[0], direct_top_grasp, seed=26700)
    r_b_dir = execute_ah1_u2_episode(AH1_U2_SCENES[1], direct_top_grasp, seed=26701)
    r_a_lev = execute_ah1_u2_episode(AH1_U2_SCENES[0], ledge_leverage_grasp, seed=26700, mp4_path=proof_mp4)
    r_b_lev = execute_ah1_u2_episode(AH1_U2_SCENES[1], ledge_leverage_grasp, seed=26701)
    cases = [
        ("U2-B hover0", r_b_hov),
        ("U2-A direct", r_a_dir),
        ("U2-B direct", r_b_dir),
        ("U2-A ledge-lev", r_a_lev),
        ("U2-B ledge-lev", r_b_lev),
    ]
    oracle_report = {
        "patch": "Audit_38_Patch_U2A_Oracle_Verification",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "parent_torch_imported": ("torch" in sys.modules),
        "proof_mp4": str(proof_mp4),
        "cases": {},
    }
    for tag, rr in cases:
        pa = rr["physical_audit"]
        oracle_report["cases"][tag] = {
            "scene_id": rr["scene_id"],
            "seed": rr["seed"],
            "success": rr["success"],
            "steps_executed": rr["steps_executed"],
            "physical_audit": pa,
        }
        print(f"[{tag:14s}] ok={rr['success']} lifted={pa['lifted_ok']} probed={pa['probed_physically']} con={pa['tile_contact_steps']} max_z={pa['max_tile_z_gt_m']} hold={pa['max_lifted_hold_steps']} haz={pa['hazard_contact_steps']} jhit={pa['joint_limit_hit_steps']} clr={pa['exact_min_wholebody_link_hazard_clearance_mm']}", flush=True)
    assert not r_b_hov["success"] and not r_b_hov["physical_audit"]["probed_physically"], "Zero-contact hover MUST fail!"
    assert not r_a_dir["physical_audit"]["lifted_ok"] and not r_b_dir["physical_audit"]["lifted_ok"], "Direct top-grasp MUST fail on BOTH!"
    assert r_a_lev["success"] and r_a_lev["physical_audit"]["lifted_ok"], "U2-A reference solver MUST pass deterministically!"
    assert not r_b_lev["physical_audit"]["lifted_ok"], "U2-B MUST remain physically unliftable!"
    out_oracle_json = ROOT / "tier3_live" / "results" / "tier3_milestone_ah_r_u2_oracle_patch.json"
    out_oracle_json.write_text(json.dumps(oracle_report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"ALL U2-A / U2-B ORACLE ASSERTIONS PASSED 100%! Saved -> {out_oracle_json}", flush=True)
