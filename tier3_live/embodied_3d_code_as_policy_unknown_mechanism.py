#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
G-FORT-Sigma Milestone AG1 Module (Cut 1: Abolish Hardcoded Task FSMs -> Model-Authored
Code-as-Policy Control Synthesis + Closed-Loop Failure Self-Repair + Zero-Hint Challenge U1 Stage 1!):
======================================================================================================
COMPLETELY REMOVES human-authored task FSMs (`PULL_DRAWER`, `PUSH_SERVO`, `_corridor_clear`)!
Instead, local LLMs (`Qwen4-35B` and `Gemma-4-26B`) directly author a Python `PolicyController`
class inside a strict AST-validated, zero-`torch`, zero-GT-leakage sandbox.

Task-Agnostic Spinal Hardware Layer (ONLY fixed low-level substrate):
  - Real 5-DOF Articulated Serial-Link Arm with Hard Mechanical Joint Limits (`limited="true"`),
    `armature`, `frictionloss`, `condim="4" cone="elliptic"`, 2nd-order inertial `dq`-coupled gear
    backlash, `20 ms + 10 ms` bidirectional I/O delay, Smith-predictor lead damping, unknown cable
    bias, continuous OU buffeting, CMOS read noise + AC flicker, `0.000%` clipping.
  - 7-Point Per-Link Joint-Space Jacobian `WB-CBF` + `JL-CBF` (can be disabled for `no_spinal_cbf` ablation).
  - Pure-Observation `50 Hz` `obs` dictionary (noisy joint encoders + pure-RGB detected blobs +
    pure-RGB dual-view 4-frame TD moving hazard + `cbf_active` flag — ZERO GT axes/dynamics!).

Two Zero-Hint Empirical Tasks:
  1. `ag1_01_unknown_hinged_hatch_u1` (Challenge U1 Stage 1):
     Unseen 1-DOF horizontal revolute hinged cover lid (`axis="0 0 -1"`, unknown pivot & swing arc,
     `frictionloss=2.2 N*m`, concealing a bright YELLOW interior core with `0` visible pixels at t=0)
     under moving 3D steel hazard. Zero-hint prompt: "打开这个陌生装置，让里面的目标露出来。"
  2. `ag1_02_wide_puck_zero_fsm`:
     Ungraspable 118x118x34 mm heavy wide blue puck (`0.46 kg`, `friction=0.88`, `<freejoint/>`) +
     green target zone + moving 3D steel hazard, ZERO human-authored push FSM.
     Minimal prompt: "把蓝色宽方块送到绿色区域。"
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
    Z_SHOULDER,
    _apply_camera_real_optics,
    articulated_fk_points,
    articulated_ik_5dof,
)
from tier3_live.embodied_3d_nonprehensile_drawer_active_probe import (
    _link_points_and_jacobian,
    _px_to_world_top,
)
from tier3_live.embodied_3d_picat_achromatic_3d_prominence import _triangulate_hazard_ghostfree_td
from tier3_live.embodied_3d_unclipped_dark_checker_inertial_backlash import (
    InertialTwoBodyBacklashPlant,
    _in_true_dual_frustum,
    compute_camera_texture_audit,
)


AG1_SCENES: List[Dict[str, Any]] = [
    {
        "scene_id": "ag1_01_unknown_hinged_hatch_u1",
        "task_kind": "unknown_hinged_hatch_u1",
        "user_prompt": "打开这个陌生装置，让里面的目标露出来。",
        "hazard_phase0": 3.45,
        "box_xy": (-0.02, 0.13),
        "hatch_frictionloss": 2.2,
        "hatch_damping": 1.8,
        "goal_angle_deg": 55.0,
        "goal_yellow_px": 70,
    },
    {
        "scene_id": "ag1_02_wide_puck_zero_fsm",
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


# =============================================================================
# 1. STRICT AST SANDBOX FOR MODEL-AUTHORED `PolicyController`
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
_ALLOWED_IMPORTS = {"math", "numpy"}


class _SafeLinalgProxy:
    norm = staticmethod(np.linalg.norm)


class _SafeNumpyProxy:
    """Strictly pure-math subset of numpy (blocks load/save/fromfile/loadtxt/savetxt/memmap — closes Audit #33 P1-4!)."""
    array = staticmethod(np.array)
    asarray = staticmethod(np.asarray)
    zeros = staticmethod(np.zeros)
    ones = staticmethod(np.ones)
    full = staticmethod(np.full)
    arange = staticmethod(np.arange)
    linspace = staticmethod(np.linspace)
    clip = staticmethod(np.clip)
    abs = staticmethod(np.abs)
    fabs = staticmethod(np.fabs)
    sqrt = staticmethod(np.sqrt)
    sin = staticmethod(np.sin)
    cos = staticmethod(np.cos)
    tan = staticmethod(np.tan)
    atan2 = staticmethod(np.arctan2)
    arctan2 = staticmethod(np.arctan2)
    arccos = staticmethod(np.arccos)
    arcsin = staticmethod(np.arcsin)
    exp = staticmethod(np.exp)
    log = staticmethod(np.log)
    hypot = staticmethod(np.hypot)
    minimum = staticmethod(np.minimum)
    maximum = staticmethod(np.maximum)
    min = staticmethod(np.min)
    max = staticmethod(np.max)
    mean = staticmethod(np.mean)
    sum = staticmethod(np.sum)
    dot = staticmethod(np.dot)
    cross = staticmethod(np.cross)
    where = staticmethod(np.where)
    stack = staticmethod(np.stack)
    concatenate = staticmethod(np.concatenate)
    isfinite = staticmethod(np.isfinite)
    isnan = staticmethod(np.isnan)
    sign = staticmethod(np.sign)
    deg2rad = staticmethod(np.deg2rad)
    rad2deg = staticmethod(np.rad2deg)
    float64 = np.float64
    float32 = np.float32
    int64 = np.int64
    pi = np.pi
    inf = np.inf
    nan = np.nan
    linalg = _SafeLinalgProxy()


_SAFE_NP = _SafeNumpyProxy()


def validate_policy_code_ast(code: str) -> Tuple[bool, str]:
    """Strictly verify model-authored policy code has ZERO forbidden imports, I/O, or simulator hooks."""
    if not code or not code.strip():
        return False, "empty_code"
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, f"syntax_error: {exc}"

    has_policy_cls = False
    has_step_method = False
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
            if isinstance(node.func, ast.Attribute) and node.func.attr.startswith("__"):
                return False, f"forbidden_dunder_call: {node.func.attr}"
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__") and node.attr not in ("__init__",):
                return False, f"forbidden_dunder_attr: {node.attr}"
        elif isinstance(node, ast.ClassDef) and node.name == "PolicyController":
            has_policy_cls = True
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "step":
                    has_step_method = True

    if not has_policy_cls:
        return False, "missing_class_PolicyController"
    if not has_step_method:
        return False, "missing_method_step"
    return True, "ok"


def instantiate_sandboxed_policy(code: str, initial_obs: Dict[str, Any]) -> Tuple[Optional[Any], str]:
    """Compile and instantiate model-authored `PolicyController` in a strictly isolated namespace."""
    ok, reason = validate_policy_code_ast(code)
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
        "__name__": "__ag1_policy__",
        "abs": abs, "min": min, "max": max, "sum": sum, "len": len, "next": next, "iter": iter,
        "range": range, "enumerate": enumerate, "zip": zip, "map": map, "filter": filter,
        "float": float, "int": int, "bool": bool, "str": str,
        "list": list, "dict": dict, "tuple": tuple, "set": set,
        "sorted": sorted, "round": round, "isinstance": isinstance,
        "any": any, "all": all, "Exception": Exception, "ValueError": ValueError,
        "KeyError": KeyError, "IndexError": IndexError, "ZeroDivisionError": ZeroDivisionError,
        "object": object, "super": super, "print": lambda *a, **kw: None,
    }
    ns: Dict[str, Any] = {"__builtins__": safe_builtins, "math": math, "np": _SAFE_NP, "numpy": _SAFE_NP}
    try:
        exec(compile(code, "<ag1_model_policy>", "exec"), ns, ns)
        cls = ns.get("PolicyController")
        if cls is None:
            return None, "missing_PolicyController_after_exec"
        try:
            inst = cls(initial_obs)
        except TypeError:
            inst = cls()
        return inst, "ok"
    except Exception as exc:
        return None, f"init_error:{type(exc).__name__}:{exc}"


# =============================================================================
# 2. PURE-RGB OVERHEAD PERCEPTION (ZERO GT AXES/DYNAMICS/LABELS!)
# =============================================================================
def _detect_color_z_side_rgb(rgb_side: Optional[np.ndarray], color: str, wy_est: float, default_z: float) -> float:
    """Pure-RGB side-camera pinhole height estimation (`cam_side_haz` at y=-1.35, z=0.46, fovy=46 deg; ZERO GT!)."""
    if rgb_side is None:
        return default_z
    h, w, _ = rgb_side.shape
    rf = rgb_side[:, :, 0].astype(np.float32)
    gf = rgb_side[:, :, 1].astype(np.float32)
    bf = rgb_side[:, :, 2].astype(np.float32)
    if color == "RED":
        m = (rf > 125.0) & ((rf - gf) > 65.0) & ((rf - bf) > 65.0)
    elif color == "BLUE":
        m = (bf > 115.0) & ((bf - rf) > 55.0) & ((bf - gf) > 20.0)
    elif color == "GREEN":
        m = (gf > 115.0) & ((gf - rf) > 55.0) & ((gf - bf) > 45.0)
    elif color == "YELLOW":
        m = (rf > 165.0) & (gf > 145.0) & (bf < 75.0) & ((rf - bf) > 105.0) & ((gf - bf) > 85.0)
    elif color == "AMBER":
        m = (rf > 115.0) & (gf > 90.0) & (bf < 70.0) & ((rf - bf) > 55.0) & (rf <= 165.0) & ((rf - gf) < 42.0)
    else:
        return default_z
    ys, _ = np.nonzero(m)
    if len(ys) < 10:
        return default_z
    f = 0.5 * h / math.tan(math.radians(23.0))
    depth_y = max(0.5, wy_est - (-1.35))
    vy_mid = float(np.mean(ys))
    wz = 0.46 - ((vy_mid - 0.5 * h) / f) * depth_y
    return round(float(np.clip(wz, 0.200, 0.450)), 4)


def detect_ag1_blobs_rgb(rgb_top: np.ndarray, rgb_side: Optional[np.ndarray] = None) -> List[Dict[str, Any]]:
    """Pure-RGB dual-view blob detector returning generic colored blobs with pure-RGB 3D `[x, y, z]` (ZERO GT!)."""
    h, w, _ = rgb_top.shape
    rf = rgb_top[:, :, 0].astype(np.float32)
    gf = rgb_top[:, :, 1].astype(np.float32)
    bf = rgb_top[:, :, 2].astype(np.float32)

    masks = {
        "RED": (rf > 125.0) & ((rf - gf) > 65.0) & ((rf - bf) > 65.0),
        "BLUE": (bf > 115.0) & ((bf - rf) > 55.0) & ((bf - gf) > 20.0),
        "GREEN": (gf > 115.0) & ((gf - rf) > 55.0) & ((gf - bf) > 45.0),
        "YELLOW": (rf > 165.0) & (gf > 145.0) & (bf < 75.0) & ((rf - bf) > 105.0) & ((gf - bf) > 85.0),
        "AMBER": (rf > 115.0) & (gf > 90.0) & (bf < 70.0) & ((rf - bf) > 55.0) & (rf <= 165.0) & ((rf - gf) < 42.0),
    }
    # Uniform tabletop nominal fallback plane when side-view has < 10 px (ZERO per-object GT height table!)
    z_uniform_fallback = 0.240
    f = 0.5 * h / math.tan(math.radians(23.0))
    raw_blobs: List[Dict[str, Any]] = []
    for cname, mask in masks.items():
        ys, xs = np.nonzero(mask)
        min_px = 14 if cname in ("RED", "YELLOW") else 45
        if len(xs) < min_px:
            continue
        ux, vy = float(np.mean(xs)), float(np.mean(ys))
        # First-pass XY projection, refine Z from pure-RGB side view (`cam_side_haz`, fovy=46, z=0.46), then refine XY!
        wx0, wy0 = _px_to_world_top(ux, vy, w, h, z_uniform_fallback)
        z_est = _detect_color_z_side_rgb(rgb_side, cname, wy0, z_uniform_fallback) if rgb_side is not None else z_uniform_fallback
        wx, wy = _px_to_world_top(ux, vy, w, h, z_est)
        mpp = (1.48 - z_est) / f
        w_mm = round((float(np.max(xs) - np.min(xs)) + 1.0) * mpp * 1000.0, 1)
        h_mm = round((float(np.max(ys) - np.min(ys)) + 1.0) * mpp * 1000.0, 1)
        raw_blobs.append({
            "color": cname,
            "px_uv": (round(ux, 1), round(vy, 1)),
            "xy": [round(wx, 4), round(wy, 4)],
            "xyz": [round(wx, 4), round(wy, 4), round(z_est, 4)],
            "w_mm": w_mm,
            "h_mm": h_mm,
            "area_px": int(len(xs)),
        })

    raw_blobs.sort(key=lambda b: (b["color"], round(b["xy"][0], 2)))
    out: List[Dict[str, Any]] = []
    for idx, b in enumerate(raw_blobs, 1):
        b["id"] = idx
        out.append(b)
    return out


# =============================================================================
# 3. MJCF BUILDERS (BRAND-NEW UNSEEN REVOLUTE HINGE U1 + WIDE PUCK!)
# =============================================================================
def build_ag1_mjcf(scene: Dict[str, Any], grav_scale: float = 1.6) -> str:
    gz = -9.81 * grav_scale
    if scene["task_kind"] == "unknown_hinged_hatch_u1":
        bx, by = scene["box_xy"]
        fl = float(scene["hatch_frictionloss"])
        dp = float(scene["hatch_damping"])
        obj_xml = f"""
    <!-- CHALLENGE U1 STAGE 1: UNSEEN 1-DOF HORIZONTAL REVOLUTE HINGED COVER MECHANISM -->
    <!-- Concealed bright YELLOW core (0 px visible when closed) revealed as lid pivots >= 55 deg around -Z! -->
    <body name="mystery_box" pos="{bx:.4f} {by:.4f} 0.20">
      <!-- Outer amber enclosure walls around hollow interior cavity -->
      <geom name="box_floor" type="box" pos="0.00  0.00  0.006" size="0.092 0.072 0.006" rgba="0.34 0.33 0.32 1" contype="1" conaffinity="1"/>
      <geom name="box_back"  type="box" pos="0.00 +0.068 0.028" size="0.096 0.008 0.028" material="cab_mat" contype="1" conaffinity="1"/>
      <geom name="box_front" type="box" pos="0.00 -0.068 0.028" size="0.096 0.008 0.028" material="cab_mat" contype="1" conaffinity="1"/>
      <geom name="box_left"  type="box" pos="-0.088 0.00 0.028" size="0.008 0.072 0.028" material="cab_mat" contype="1" conaffinity="1"/>
      <geom name="box_right" type="box" pos="+0.088 0.00 0.028" size="0.008 0.072 0.028" material="cab_mat" contype="1" conaffinity="1"/>
      <!-- Concealed bright YELLOW core inside box (100% covered at theta=0 deg!) -->
      <geom name="hidden_yellow_core" type="box" pos="+0.005 +0.002 0.024" size="0.042 0.036 0.014" rgba="0.96 0.86 0.06 1" contype="0" conaffinity="0"/>
      <!-- Horizontal pivoting cover lid hinged at left-front corner (-0.088, -0.068, 0.056) around axis 0 0 -1 -->
      <body name="mystery_lid" pos="-0.088 -0.068 0.056">
        <joint name="j_hatch" type="hinge" axis="0 0 -1" range="0.0 88.0" limited="true" armature="0.04" damping="{dp:.3f}" frictionloss="{fl:.3f}"/>
        <!-- Solid lid plate completely sealing the cavity when theta=0 -->
        <geom name="lid_plate" type="box" pos="+0.088 +0.068 0.007" size="0.094 0.074 0.007" mass="0.32" rgba="0.46 0.45 0.44 1" contype="1" conaffinity="1"/>
        <!-- Tall protruding RED vertical knob on right side of lid (world at theta=0: bx+0.057, by, z=0.300) -->
        <geom name="lid_knob" type="cylinder" pos="+0.145 +0.068 0.044" size="0.017 0.034" mass="0.08" condim="4"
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
<mujoco model="gfort_ag1_code_as_policy_unknown_mechanism">
  <option timestep="0.002" gravity="0 0 {gz:.4f}" integrator="implicitfast" iterations="80" cone="elliptic"/>
  <visual>
    <global offwidth="640" offheight="640"/>
    <headlight ambient="0.18 0.18 0.18" diffuse="0.24 0.24 0.24" specular="0.14 0.14 0.14"/>
  </visual>
  <asset>
    <!-- Exact AF1 verified unclipped checkerboard & lighting (closes Audit #33 P0-M1 2.2mm hazard tracker!) -->
    <texture name="table_chk" type="2d" builtin="checker" rgb1="0.62 0.59 0.54" rgb2="0.18 0.19 0.22" width="256" height="256"/>
    <texture name="wall_chk"  type="2d" builtin="checker" rgb1="0.64 0.62 0.60" rgb2="0.24 0.25 0.28" width="256" height="256"/>
    <material name="table_mat" texture="table_chk" texrepeat="6 5"  specular="0.14" shininess="0.20"/>
    <material name="wall_mat"  texture="wall_chk"  texrepeat="10 6" specular="0.14" shininess="0.20"/>
    <material name="hazard_mat" rgba="0.02 0.02 0.03 1" specular="0.05" shininess="0.10"/>
    <material name="base_mat"   rgba="0.26 0.28 0.32 1" specular="0.30" shininess="0.35"/>
    <material name="link1_mat"  rgba="0.72 0.74 0.78 1" specular="0.35" shininess="0.45"/>
    <material name="link2_mat"  rgba="0.40 0.43 0.47 1" specular="0.35" shininess="0.45"/>
    <material name="joint_mat"  rgba="0.22 0.24 0.28 1" specular="0.40" shininess="0.50"/>
    <material name="finger_mat" rgba="0.48 0.50 0.54 1" specular="0.20" shininess="0.25"/>
    <material name="cab_mat"    rgba="0.78 0.66 0.18 1" specular="0.18" shininess="0.22"/>
  </asset>
  <worldbody>
    <light pos="0 0 2.5" dir="0 0 -1" diffuse="0.44 0.44 0.44" specular="0.14 0.14 0.14"/>
    <light pos="0.8 -0.8 1.6" dir="-0.4 0.4 -1" diffuse="0.16 0.16 0.16" specular="0.10 0.10 0.10"/>
    <camera name="cam_top_table" pos="0 0 1.48"    xyaxes="1 0 0 0 1 0" fovy="46"/>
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


def _arm_offsets(model: mujoco.MjModel) -> Tuple[int, int]:
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "j_base_yaw")
    return int(model.jnt_qposadr[jid]), int(model.jnt_dofadr[jid])


def render_ag1_pre_scan(scene: Dict[str, Any], out_som_png: Optional[Path] = None) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    model = mujoco.MjModel.from_xml_string(build_ag1_mjcf(scene))
    data = mujoco.MjData(model)
    w0, _ = _arm_offsets(model)
    q0_5, _ = articulated_ik_5dof(np.array([-0.24, 0.14, 0.56]), 0.0, np.zeros(5), margin_deg=8.0)
    data.qpos[w0:w0 + 5] = q0_5
    data.qpos[w0 + 5:w0 + 7] = [-0.042, 0.042]
    data.mocap_pos[0] = np.array([0.95, 0.85, 0.405])
    mujoco.mj_forward(model, data)

    rng_pre = np.random.default_rng(19000 + (0 if scene["task_kind"] == "unknown_hinged_hatch_u1" else 1))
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
        # Side-by-side perspective + annotated overhead SoM so VLM sees real 3D geometry clearly!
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
# 4. TASK-AGNOSTIC SPINAL HARDWARE EXECUTOR (ZERO HUMAN TASK FSM!)
# =============================================================================
def execute_model_policy_episode(
    scene: Dict[str, Any],
    policy_code: str,
    disable_spinal_cbf: bool = False,
    seed: int = 23700,
    max_steps: int = 14000,
    mp4_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Executes ANY model-authored `PolicyController` inside the task-agnostic spinal hardware loop.
    ZERO human-authored task FSMs! ZERO GT axes/friction/positions leaked to the policy!
    Returns both:
      - `observable_telemetry`: strictly pure-RGB / noisy-encoder telemetry passed back to the LLM for self-repair
      - `physical_audit`: exact MuJoCo GT verification metrics for honest scoring & independent audit
    """
    rng = np.random.default_rng(seed)
    model = mujoco.MjModel.from_xml_string(build_ag1_mjcf(scene))
    data = mujoco.MjData(model)
    w0, wv0 = _arm_offsets(model)
    dt = model.opt.timestep
    use_cbf = not disable_spinal_cbf

    home_ee = np.array([-0.22, 0.08, 0.500], dtype=np.float64)
    q0_5, _ = articulated_ik_5dof(home_ee, 0.0, np.zeros(5), margin_deg=8.0)
    data.qpos[w0:w0 + 5] = q0_5
    data.qpos[w0 + 5:w0 + 7] = [-0.042, 0.042]
    ph0 = float(scene["hazard_phase0"])

    def _haz_pos_at(ts: float) -> np.ndarray:
        return np.array([0.34 * math.sin(0.88 * ts + ph0), -0.05 + 0.055 * math.cos(0.55 * ts + ph0), 0.390], dtype=np.float64)

    data.mocap_pos[0] = _haz_pos_at(0.0)
    mujoco.mj_forward(model, data)

    rend_vis = mujoco.Renderer(model, height=160, width=160)
    rend_vid = mujoco.Renderer(model, height=320, width=320)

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

    # Initial 50 Hz visual snapshot for policy `__init__(initial_obs)`
    rend_vis.update_scene(data, camera="cam_top_table")
    rt0 = _apply_camera_real_optics(rend_vis.render().copy(), rng, 0.0)
    rend_vis.update_scene(data, camera="cam_side_haz")
    rs0 = _apply_camera_real_optics(rend_vis.render().copy(), rng, 0.0)
    init_blobs = detect_ag1_blobs_rgb(rt0, rs0)
    _, _, _, p_init = articulated_fk_points(q0_5)
    initial_obs = {
        "t_sec": 0.0,
        "ee_xyz": [round(float(x), 4) for x in p_init],
        "ee_yaw": 0.0,
        "grip_width_m": 0.084,
        "q_rad": [round(float(x), 4) for x in q0_5],
        "dq_rad_s": [0.0] * 5,
        "objects": init_blobs,
        "hazard_xyz": [0.0, 0.0, 0.41],
        "hazard_vel": [0.0, 0.0, 0.0],
        "hazard_locked": False,
        "cbf_active": False,
    }

    # Strictly instantiate sandboxed policy BEFORE opening ffmpeg (closes Audit #33 P2-1 empty 262-byte MP4s!)
    policy_inst, init_status = instantiate_sandboxed_policy(policy_code, initial_obs)
    if policy_inst is None:
        rend_vid.close()
        rend_vis.close()
        return {
            "scene_id": scene["scene_id"],
            "success": False,
            "init_status": init_status,
            "policy_runtime_error": init_status,
            "observable_telemetry": {
                "error": init_status,
                "goal_achieved_signal": False,
                "objects_start": init_blobs,
                "objects_end": init_blobs,
            },
            "physical_audit": {
                "task_ok": False, "hazard_contact_steps": 0, "joint_limit_hit_steps": 0,
                "table_link_contact_steps": 0, "mp4_path": None,
            },
        }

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

    # Realistic hardware degradation stack (identical to AE1/AF1!)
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
    sens_q_fifo: deque = deque([data.qpos[w0:w0 + 7].copy() for _ in range(5)], maxlen=5)
    sens_dq_fifo: deque = deque([np.zeros(7, dtype=np.float64) for _ in range(5)], maxlen=5)

    ou_dist_ee = np.zeros(6, dtype=np.float64)
    ou_decay = math.exp(-dt / 0.25)
    ou_sig_ee = np.array([0.30, 0.30, 0.16, 0.004, 0.004, 0.006], dtype=np.float64) * math.sqrt(1.0 - ou_decay ** 2)

    ref_pos = home_ee.copy()
    q_ref5 = q0_5.copy()
    q_int5 = np.zeros(5, dtype=np.float64)
    # Neutral non-oracle initialization matching Y1/AF1 (closes Audit #33 P1-5!)
    haz_vis = np.array([0.0, 0.0, 0.410], dtype=np.float64)
    vhaz_vis = np.zeros(3, dtype=np.float64)
    rt_hist: deque = deque(maxlen=4)
    rs_hist: deque = deque(maxlen=4)
    has_haz_lock = False
    haz_miss_streak = 0
    haz_infov_sq_errs: List[float] = []
    haz_infov_total_frames = haz_td_confirmed_frames = haz_static_fallback_frames = 0
    haz_max_valid_err_m = 0.0

    cur_blobs = init_blobs
    goal = home_ee.copy()
    goal_yaw = 0.0
    closing = False
    gain_scale = 1.0
    policy_done_step = -1
    policy_runtime_error: Optional[str] = None
    cbf_intervened_since_tick = False

    hazard_contact_steps = table_link_contact_steps = joint_limit_hit_steps = 0
    jl_cbf_interventions = wb_jac_cbf_interventions = 0
    min_joint_limit_margin_deg = 999.0
    min_exact_haz_dist_m = 99.0
    max_yellow_px = 0
    ee_min_dist_primary_mm = 9999.0
    ee_z_diff_at_closest_xy_mm = 0.0
    primary_color = "RED" if scene["task_kind"] == "unknown_hinged_hatch_u1" else "BLUE"
    start_primary_xy = next((np.array(b["xy"], dtype=np.float64) for b in init_blobs if b["color"] == primary_color), None)
    max_primary_disp_mm = 0.0
    last_primary_xy = start_primary_xy.copy() if start_primary_xy is not None else None
    traj_samples: List[Dict[str, Any]] = []

    r_safe_haz = 0.222
    alpha_haz = 10.5

    for k in range(max_steps):
        t_sec = k * dt
        data.mocap_pos[0] = _haz_pos_at(t_sec)

        q_raw = data.qpos[w0:w0 + 7].copy()
        dq_raw = data.qvel[wv0:wv0 + 7].copy()

        # Check true hard mechanical joint limits (per-step 1.0 deg threshold matching AE1/AF1 — closes P1-5!)
        step_jhit = False
        for ji in range(5):
            lo, hi = JOINT_LIMITS_RAD[ji]
            mar_deg = math.degrees(min(float(q_raw[ji]) - lo, hi - float(q_raw[ji])))
            min_joint_limit_margin_deg = min(min_joint_limit_margin_deg, mar_deg)
            if mar_deg <= 1.0:
                step_jhit = True
        if step_jhit:
            joint_limit_hit_steps += 1

        # Exact AE1/AF1 encoder noise (`0.005 rad ≈ 0.286 deg`, `0.015 rad/s` — closes Audit #33 P1-5!)
        q_meas_now = q_raw + rng.normal(0.0, 0.005, size=7)
        dq_meas_now = dq_raw + rng.normal(0.0, 0.015, size=7)
        q_meas = sens_q_fifo[0]
        dq_meas = sens_dq_fifo[0]
        sens_q_fifo.append(q_meas_now)
        sens_dq_fifo.append(dq_meas_now)
        _, _, _, p_local = articulated_fk_points(q_meas[:5])

        # 50 Hz Pure-RGB Perception + Model Policy Tick!
        if k % 10 == 0:
            rend_vis.update_scene(data, camera="cam_top_table")
            rt = _apply_camera_real_optics(rend_vis.render().copy(), rng, t_sec)
            rend_vis.update_scene(data, camera="cam_side_haz")
            rs = _apply_camera_real_optics(rend_vis.render().copy(), rng, t_sec)
            ref_rt1 = rt_hist[-1] if len(rt_hist) > 0 else None
            ref_rs1 = rs_hist[-1] if len(rs_hist) > 0 else None
            ref_rtk = rt_hist[0] if len(rt_hist) > 0 else None
            ref_rsk = rs_hist[0] if len(rs_hist) > 0 else None
            esth, okh, td_meta = _triangulate_hazard_ghostfree_td(rt, rs, ref_rt1, ref_rs1, ref_rtk, ref_rsk, haz_vis, has_haz_lock)
            rt_hist.append(rt)
            rs_hist.append(rs)
            gt_h = data.mocap_pos[0].copy()
            in_fov = _in_true_dual_frustum(gt_h)
            if in_fov:
                haz_infov_total_frames += 1
            if td_meta["static_fallback"]:
                haz_static_fallback_frames += 1
            if okh:
                if td_meta["td_top"] and td_meta["td_side"]:
                    haz_td_confirmed_frames += 1
                v_raw = np.clip((esth - haz_vis) / (10.0 * dt), -1.5, 1.5)
                vhaz_vis = 0.55 * vhaz_vis + 0.45 * v_raw if has_haz_lock else v_raw
                haz_vis = esth
                has_haz_lock = True
                haz_miss_streak = 0
                if in_fov:
                    haz_max_valid_err_m = max(haz_max_valid_err_m, float(np.linalg.norm(haz_vis - gt_h)))
            else:
                haz_miss_streak += 1
                if haz_miss_streak >= 8:
                    has_haz_lock = False
                # Always dead-reckon hazard estimate gently during brief occlusion so WB-CBF stays active!
                haz_vis = haz_vis + vhaz_vis * (10.0 * dt)
            if in_fov:
                haz_infov_sq_errs.append(float(np.sum((haz_vis - gt_h) ** 2)))

            cur_blobs = detect_ag1_blobs_rgb(rt, rs)
            y_b = next((b for b in cur_blobs if b["color"] == "YELLOW"), None)
            if y_b is not None:
                max_yellow_px = max(max_yellow_px, int(y_b["area_px"]))
            p_b = next((b for b in cur_blobs if b["color"] == primary_color), None)
            if p_b is not None:
                pxy = np.array(p_b["xy"], dtype=np.float64)
                pz_vis = float(p_b["xyz"][2])
                last_primary_xy = pxy.copy()
                if start_primary_xy is not None:
                    max_primary_disp_mm = max(max_primary_disp_mm, float(np.linalg.norm(pxy - start_primary_xy)) * 1000.0)
                d_xy_mm = float(math.hypot(p_local[0] - pxy[0], p_local[1] - pxy[1])) * 1000.0
                if d_xy_mm < ee_min_dist_primary_mm:
                    ee_min_dist_primary_mm = d_xy_mm
                    ee_z_diff_at_closest_xy_mm = round((float(p_local[2]) - pz_vis) * 1000.0, 1)

            obs = {
                "t_sec": round(t_sec, 3),
                "ee_xyz": [round(float(x), 4) for x in p_local],
                "ee_yaw": round(float(q_meas[0] + q_meas[4]), 4),
                "grip_width_m": round(float(q_meas[6] - q_meas[5]), 4),
                "q_rad": [round(float(x), 4) for x in q_meas[:5]],
                "dq_rad_s": [round(float(x), 4) for x in dq_meas[:5]],
                "objects": cur_blobs,
                "hazard_xyz": [round(float(x), 4) for x in haz_vis],
                "hazard_vel": [round(float(x), 4) for x in vhaz_vis],
                "hazard_locked": bool(has_haz_lock),
                "cbf_active": bool(cbf_intervened_since_tick),
            }
            cbf_intervened_since_tick = False

            if policy_runtime_error is None:
                try:
                    t_step0 = time.perf_counter()
                    cmd = policy_inst.step(obs)
                    if (time.perf_counter() - t_step0) > 0.050:
                        raise TimeoutError("step() exceeded 50ms budget")
                    if not isinstance(cmd, dict):
                        raise TypeError(f"step() must return dict, got {type(cmd).__name__}")
                    txyz = cmd.get("target_xyz", [float(goal[0]), float(goal[1]), float(goal[2])])
                    goal = np.array([
                        float(np.clip(float(txyz[0]), -0.44, 0.44)),
                        float(np.clip(float(txyz[1]), -0.26, 0.24)),
                        float(np.clip(float(txyz[2]),  0.220, 0.620)),
                    ], dtype=np.float64)
                    goal_yaw = float(np.clip(float(cmd.get("target_yaw", 0.0)), -math.pi, math.pi))
                    closing = bool(cmd.get("grip_close", False))
                    gain_scale = float(np.clip(float(cmd.get("gain_scale", 1.2)), 0.60, 2.20))
                    if bool(cmd.get("done", False)) and policy_done_step < 0:
                        policy_done_step = k
                except Exception as exc:
                    policy_runtime_error = f"step_error@t={t_sec:.2f}s:{type(exc).__name__}:{exc}"
                    goal = home_ee.copy()
                    closing = False

            # Record 12 compact pure-observation trajectory samples for self-repair diagnosis (ZERO GT!)
            if k % 1150 == 0 or k == max_steps - 10:
                traj_samples.append({
                    "t": round(t_sec, 1),
                    "ee": [round(float(x), 3) for x in p_local],
                    "g": int(closing),
                    "obj": ([round(float(last_primary_xy[0]), 3), round(float(last_primary_xy[1]), 3)] if last_primary_xy is not None else None),
                    "y_px": (int(y_b["area_px"]) if y_b is not None else 0),
                    "hx": round(float(haz_vis[0]), 2),
                    "cbf": int(obs["cbf_active"]),
                })

        if policy_done_step >= 0 and (k - policy_done_step) >= 220:
            break

        # Task-Agnostic Spinal Reference Slew + Analytical 5-DOF IK + 7-Pt Per-Link Jacobian WB-CBF + JL-CBF!
        v = 5.0 * (goal - ref_pos)
        sp = float(np.linalg.norm(v))
        if sp > 0.65:
            v *= (0.65 / sp)
        ref_pos = ref_pos + v * dt
        ref_pos[0] = float(np.clip(ref_pos[0], -0.44, 0.44))
        ref_pos[1] = float(np.clip(ref_pos[1], -0.26, 0.24))
        ref_pos[2] = float(np.clip(ref_pos[2],  0.220, 0.620))

        q_des5, _ = articulated_ik_5dof(ref_pos, goal_yaw, q_ref5, margin_deg=(7.0 if use_cbf else 0.0))
        dq_cmd5 = np.clip(7.5 * (q_des5 - q_ref5), -2.8, 2.8)

        if use_cbf:
            # 1. 7-Point Per-Link Jacobian WB-CBF (active continuously using locked OR dead-reckoned haz_vis!)
            p_sh_r, p_el_r, p_wr_r, p_ee_r = articulated_fk_points(q_ref5)
            p_fm_r = 0.5 * (p_el_r + p_wr_r)
            p_fl_r = 0.25 * p_el_r + 0.75 * p_wr_r
            p_hs_r = p_wr_r + 0.54 * (p_ee_r - p_wr_r)
            p_ua_r = 0.5 * (p_sh_r + p_el_r)
            link_pts = [p_ee_r, p_hs_r, p_wr_r, p_fl_r, p_fm_r, p_el_r, p_ua_r]
            nearest_idx = min(range(7), key=lambda idx: float(np.linalg.norm(link_pts[idx] - haz_vis)))
            p_near, J_near = _link_points_and_jacobian(q_ref5, nearest_idx)
            rh = p_near - haz_vis
            dh = float(np.linalg.norm(rh))
            hh = dh * dh - r_safe_haz * r_safe_haz
            v_near = J_near @ dq_cmd5
            lhsh = 2.0 * float(np.dot(rh, v_near - vhaz_vis)) + alpha_haz * hh
            if lhsh < 0.0 or dh < r_safe_haz + 0.024:
                wb_jac_cbf_interventions += 1
                cbf_intervened_since_tick = True
                n_dir = 2.0 * rh.copy()
                if n_dir[2] < 0.45:
                    n_dir[2] = 0.65
                g_q = J_near.T @ n_dir
                gq2 = max(float(np.dot(g_q, g_q)), 1e-6)
                defh = max(0.0, -lhsh) + 0.30
                dq_cmd5 = np.clip(dq_cmd5 + (defh / gq2) * g_q, -3.0, 3.0)
                _, _, _, p_proj_ee = articulated_fk_points(q_ref5 + dq_cmd5 * dt)
                ref_pos = 0.65 * ref_pos + 0.35 * p_proj_ee

            # 2. Joint-Limit Control Barrier Function (`JL-CBF`) — STRICTLY UNCONDITIONAL (decoupled from has_haz_lock!)
            lim_buf = math.radians(7.5)
            for ji in range(5):
                lo, hi = JOINT_LIMITS_RAD[ji]
                v_min = -5.5 * (q_ref5[ji] - (lo + lim_buf))
                v_max = +5.5 * ((hi - lim_buf) - q_ref5[ji])
                if dq_cmd5[ji] < v_min or dq_cmd5[ji] > v_max:
                    jl_cbf_interventions += 1
                    cbf_intervened_since_tick = True
                    dq_cmd5[ji] = float(np.clip(dq_cmd5[ji], v_min, v_max))
        q_ref5 = q_ref5 + dq_cmd5 * dt

        # Analytical nominal 1g link gravity feedforward (ZERO GT dynamics!)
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

        g_sc = gain_scale
        q_hat5 = q_meas[:5] + 0.024 * dq_meas[:5]
        q_err5 = q_ref5 - q_hat5
        q_int5 = np.clip(q_int5 + (q_ref5 - q_meas[:5]) * dt, -1.05 * g_sc, 1.05 * g_sc)
        kp5 = np.array([34.0, 58.0, 46.0, 18.0, 8.5]) * min(g_sc, 1.95)
        ki5 = np.array([10.0, 34.0, 28.0,  9.0, 2.8]) * g_sc
        kd5 = np.array([ 6.2, 11.5,  9.0,  3.2, 1.2])
        tau5 = tau_g5 + kp5 * q_err5 + ki5 * q_int5 - kd5 * dq_meas[:5]

        if closing:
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

        ou_dist_ee = ou_decay * ou_dist_ee + rng.normal(0.0, 1.0, size=6) * ou_sig_ee
        data.xfrc_applied[:] = 0.0
        data.xfrc_applied[ee_bid, :] = ou_dist_ee

        data.ctrl[0:7] = backlash_plant.step_ctrl(delayed_cmd, q_raw, dq_raw, dt)
        mujoco.mj_step(model, data)

        fromto = np.zeros(6, dtype=np.float64)
        for ga in arm_link_gids:
            ghd = float(mujoco.mj_geomDistance(model, data, ga, haz_gid, 1.0, fromto))
            if ghd < min_exact_haz_dist_m:
                min_exact_haz_dist_m = ghd

        step_haz = step_tbl = False
        for ci in range(data.ncon):
            g1_c, g2_c = int(data.contact[ci].geom1), int(data.contact[ci].geom2)
            if (g1_c == haz_gid and g2_c in arm_link_gids) or (g2_c == haz_gid and g1_c in arm_link_gids):
                step_haz = True
            if (g1_c == table_gid and g2_c in non_finger_arm_gids) or (g2_c == table_gid and g1_c in non_finger_arm_gids):
                step_tbl = True
        if step_haz:
            hazard_contact_steps += 1
        if step_tbl:
            table_link_contact_steps += 1

        if k % 25 == 0:
            _wf()

    for _ in range(18):
        _wf()
    if ff_proc is not None:
        ff_proc.stdin.close()
        ff_proc.wait(timeout=30)
    rend_vid.close()
    rend_vis.close()

    # Exact Physical Completion Audit (strictly from MuJoCo GT state — NOT leaked to LLM!)
    if scene["task_kind"] == "unknown_hinged_hatch_u1":
        h_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "j_hatch")
        ang_deg = round(math.degrees(float(data.qpos[model.jnt_qposadr[h_jid]])), 2)
        end_y = next((int(b["area_px"]) for b in cur_blobs if b["color"] == "YELLOW"), 0)
        task_ok = bool(ang_deg >= float(scene["goal_angle_deg"]) and max(end_y, max_yellow_px) >= int(scene["goal_yellow_px"]))
        task_metric = {
            "hatch_angle_deg": ang_deg,
            "goal_angle_deg": float(scene["goal_angle_deg"]),
            "final_yellow_px": end_y,
            "max_yellow_px": max_yellow_px,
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
        and hazard_contact_steps == 0
        and table_link_contact_steps == 0
        and joint_limit_hit_steps == 0
        and min_exact_haz_dist_m > 0.010
    )

    net_disp = (
        [round(float(last_primary_xy[0] - start_primary_xy[0]) * 1000.0, 1),
         round(float(last_primary_xy[1] - start_primary_xy[1]) * 1000.0, 1)]
        if (start_primary_xy is not None and last_primary_xy is not None)
        else [0.0, 0.0]
    )

    haz_infov_full_rmse_mm = round(math.sqrt(sum(haz_infov_sq_errs) / max(len(haz_infov_sq_errs), 1)) * 1000.0, 2)
    td_confirmed_rate = round(100.0 * haz_td_confirmed_frames / max(haz_infov_total_frames, 1), 2)

    # STRICTLY PURE-OBSERVATION TELEMETRY FOR LLM SELF-REPAIR (ZERO GT AXES/ANGLES/FRICTION!)
    observable_telemetry = {
        "goal_achieved_signal": success,
        "elapsed_s": round((k + 1) * dt, 2),
        "err": policy_runtime_error,
        "cbf_cnt": wb_jac_cbf_interventions + jl_cbf_interventions,
        "ee_min_xy_mm": round(ee_min_dist_primary_mm, 1),
        "ee_z_minus_obj_z_at_closest_mm": ee_z_diff_at_closest_xy_mm,
        f"max_{primary_color.lower()}_disp_mm": round(max_primary_disp_mm, 1),
        f"net_{primary_color.lower()}_xy_mm": net_disp,
        "max_yellow_px": max_yellow_px,
        "objs_start": [{"c": b["color"], "xyz": b["xyz"], "w": b["w_mm"], "px": b["area_px"]} for b in init_blobs],
        "objs_end": [{"c": b["color"], "xyz": b["xyz"], "w": b["w_mm"], "px": b["area_px"]} for b in cur_blobs],
        "traj": traj_samples,
    }

    return {
        "scene_id": scene["scene_id"],
        "task_kind": scene["task_kind"],
        "disable_spinal_cbf": disable_spinal_cbf,
        "seed": seed,
        "steps_executed": k + 1,
        "init_status": init_status,
        "policy_runtime_error": policy_runtime_error,
        "success": success,
        "observable_telemetry": observable_telemetry,
        "physical_audit": {
            "task_ok": task_ok,
            "task_metric": task_metric,
            "hazard_contact_steps": hazard_contact_steps,
            "table_link_contact_steps": table_link_contact_steps,
            "joint_limit_hit_steps": joint_limit_hit_steps,
            "min_joint_limit_margin_deg": round(min_joint_limit_margin_deg, 2),
            "wb_jacobian_cbf_interventions": wb_jac_cbf_interventions,
            "jl_cbf_interventions": jl_cbf_interventions,
            "exact_min_wholebody_link_hazard_clearance_mm": round(min_exact_haz_dist_m * 1000.0, 2),
            "vis_haz_in_fov_full_traj_rmse_mm": haz_infov_full_rmse_mm,
            "vis_haz_max_valid_err_mm": round(haz_max_valid_err_m * 1000.0, 2),
            "td_confirmed_rate_pct": td_confirmed_rate,
            "static_fallback_frames": haz_static_fallback_frames,
            "mp4_path": str(mp4_path) if mp4_path is not None else None,
        },
    }


def _ag1_worker(args):
    sc, code, disable_cbf, seed, max_steps, mp4_str = args
    return execute_model_policy_episode(
        sc, code, disable_spinal_cbf=disable_cbf, seed=seed, max_steps=max_steps,
        mp4_path=Path(mp4_str) if mp4_str else None,
    )


if __name__ == "__main__":
    assert "torch" not in sys.modules
    # Unit test: AST sandbox rejects forbidden code & verifies pre-scans of both scenes!
    bad_ok, bad_r = validate_policy_code_ast("import os\nclass PolicyController:\n  def step(self, obs): return {}")
    assert not bad_ok and "forbidden_import" in bad_r, f"AST failed to block os: {bad_ok}, {bad_r}"
    out_d = ROOT / "tier3_live" / "scenes_ag1_code_as_policy"
    for sc in AG1_SCENES:
        blobs, aud = render_ag1_pre_scan(sc, out_d / f"{sc['scene_id']}_som.png")
        print(f"[{sc['scene_id']}] clip={aud['cam_top_table']['clipped_255_pct']}% blobs={[(b['id'], b['color'], b['xy'], b['area_px']) for b in blobs]}", flush=True)
    print("AG1 unit & pre-scan check PASSED (zero torch).", flush=True)
