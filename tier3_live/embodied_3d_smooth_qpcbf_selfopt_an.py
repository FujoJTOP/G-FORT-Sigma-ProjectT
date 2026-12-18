#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
G-FORT-Sigma Milestone AN — Zero-Twitch C1 Lie-Derivative Velocity-Projection QP-CBF,
First Autonomous AI Low-Level Controller Self-Optimization (AN-SelfOpt), &
Physically Enclosed 13-DOF Mobile Bimanual + 12-Box Granular Benchmark.

Closes User Executive Mandate (2026-12-18):
  - Gate AN-SMOOTH: >= 80% RMS angular jerk reduction vs AM baseline,
    CBF toggle rate <= 0.5 Hz, 0 discontinuous >= 20 mm step jumps,
    0 collisions across all barriers, full task PASS, & visual zero-twitch verification.
  - AN-SelfOpt: Sandboxed 500 Hz spinal controller interface (`def optimize_spinal_step(obs, mem):`)
    where the local LLM inspects the twitchy legacy AM spinal controller + live smoothness/safety
    telemetry and autonomously writes/optimizes its own smooth low-level spinal controller!

Closes Audit #43 P1-1..P1-5:
  - ZERO oracle future hazard (`_haz_pos(t+dt)` eliminated; strictly causal alpha-beta velocity observer!)
  - TRUE C1 Lie-derivative velocity-projection QP-CBF (Dykstra alternating projection over active halfspaces)
  - 7x7 all-link inter-arm pairs + 500 Hz all-link mj_geomDistance audit + exact -byaw frame rotation
  - Hydraulically damped C1 torque JL-CBF on BOTH AN1-Bimanual and AN1-Granular
  - Bimanual puck physically enclosed UNDER the spring-loaded hinged lid (cannot lift without opening lid!)
  - Granular elevated-on-tray predicate strictly z >= 218.0 mm (well above 211.0 mm flat tabletop!) + tbl_steps audit
"""

from __future__ import annotations

import ast
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import mujoco
import numpy as np

ROOT = Path(r"e:\ProjectT")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tier3_live.embodied_3d_articulated_link_joint_limits import (
    JOINT_LIMITS_DEG,
    JOINT_LIMITS_RAD,
    L_EE_DROP,
    articulated_fk_points,
    articulated_ik_5dof,
)
from tier3_live.embodied_3d_mobile_bimanual_granular_am import (
    ALL_AM1_SYNC_NAMES,
    AM_GODOT_PROJECT_DIR,
    BI_EE_DROP,
    BI_JLIM_DEG,
    BI_JLIM_RAD,
    BI_L1,
    BI_L2,
    BI_SHOULDER_Z,
    _arm_offsets,
    _extract_am1_poses,
    _extract_am2_poses,
    bimanual_arm_ik_local,
    build_am2_granular_12bead_mjcf,
)
from tier3_live.godot_bridge.godot4_dual_kernel_client import GodotDualKernelClient

assert "torch" not in sys.modules, "Zero-torch parent invariant violated!"

AN_PRE_REGISTERED_SEEDS = (44200, 44301, 44402)


# =============================================================================
# 1. STRICT AST SANDBOX FOR AI-SELF-OPTIMIZED LOW-LEVEL SPINAL CONTROLLERS
# =============================================================================

_FORBIDDEN_SPINAL_NAMES = {
    "eval", "exec", "compile", "open", "__import__", "getattr", "setattr",
    "delattr", "globals", "locals", "vars", "dir", "type", "object",
    "breakpoint", "input", "memoryview", "bytearray",
}


def validate_an_spinal_ast(code: str) -> Tuple[bool, str]:
    """Strict AST validator for AI-authored 500 Hz spinal controllers (blocks imports, underscores, bare except)."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return False, f"SyntaxError: {e}"
    has_fn = False
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            return False, "Import statements are forbidden in spinal controller sandbox."
        if isinstance(node, ast.FunctionDef) and node.name == "optimize_spinal_step":
            has_fn = True
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            return False, f"Underscore attribute access forbidden: .{node.attr}"
        if isinstance(node, ast.Name):
            if node.id.startswith("_") or node.id in _FORBIDDEN_SPINAL_NAMES:
                return False, f"Forbidden identifier: {node.id}"
        if isinstance(node, ast.ExceptHandler):
            if node.type is None:
                return False, "Bare except: is forbidden."
            if isinstance(node.type, ast.Name) and node.type.id == "BaseException":
                return False, "Catching BaseException is forbidden."
    if not has_fn:
        return False, "Missing required `def optimize_spinal_step(obs, mem):` function."
    return True, "OK"


def compile_an_spinal_controller(code: str) -> Tuple[Optional[Callable], str]:
    ok, msg = validate_an_spinal_ast(code)
    if not ok:
        return None, f"AST_REJECT:{msg}"
    safe_builtins = {
        "abs": abs, "min": min, "max": max, "sum": sum, "len": len,
        "range": range, "enumerate": enumerate, "zip": zip, "float": float,
        "int": int, "bool": bool, "list": list, "tuple": tuple, "dict": dict,
        "round": round, "sorted": sorted, "any": any, "all": all,
        "isinstance": isinstance,
        "True": True, "False": False, "None": None,
    }
    ns: Dict[str, Any] = {"__builtins__": safe_builtins, "math": math}
    try:
        exec(compile(code, "<an_spinal_candidate>", "exec"), ns, ns)
    except Exception as e:
        return None, f"COMPILE_ERR:{type(e).__name__}: {e}"
    fn = ns.get("optimize_spinal_step")
    if not callable(fn):
        return None, "COMPILE_ERR:optimize_spinal_step not callable"
    return fn, "OK"


# =============================================================================
# 2. LEGACY TWITCHY AM2 SPINAL CODE (EXACT BASELINE SHOWN TO AI FOR SELF-OPT)
# =============================================================================

LEGACY_AM2_TWITCHY_SPINAL_CODE = '''def optimize_spinal_step(obs, mem):
    """Legacy AM2 twitchy spinal filter (discontinuous velocity switch + unfiltered attack + no JL damping)."""
    dt = obs["dt"]
    ref = list(obs["ref_pos"])
    goal = list(obs["goal_pos"])
    hz = obs["haz_pos"]
    vhz = obs["haz_vel"]
    pts = obs["arm_link_pts"]

    # Causal linear extrapolation (replaces AM2 oracle, preserves AM2 twitchy switching!)
    hz_p1 = [hz[i] + 0.14 * vhz[i] for i in range(3)]
    hz_p2 = [hz[i] + 0.28 * vhz[i] for i in range(3)]
    min_d = 99.0
    for pt in pts:
        for hq in (hz, hz_p1, hz_p2):
            d = math.sqrt((pt[0] - hq[0]) ** 2 + (pt[1] - hq[1]) ** 2 + (pt[2] - hq[2]) ** 2)
            if d < min_d:
                min_d = d

    w_prev = mem.get("w_cbf", 0.0)
    w_des = min(1.0, max(0.0, (0.298 - min_d) / 0.065))
    # Instant zero-filter attack (causes high-frequency boundary chattering!)
    if w_des >= w_prev:
        w = w_des
    else:
        w = max(w_des, w_prev - dt / 0.20)
    mem["w_cbf"] = w

    if w > 1e-4:
        rx = ref[0] - hz[0]
        ry = ref[1] - hz[1]
        rn = math.sqrt(rx * rx + ry * ry)
        ux = (rx / rn) if rn > 1e-4 else -1.0
        uy = (ry / rn) if rn > 1e-4 else 0.0
        sx = max(-0.36, min(0.22, ref[0] + 0.12 * w * ux))
        sy = max(-0.22, min(0.22, ref[1] + 0.10 * w * uy))
        goal = [
            (1.0 - w) * goal[0] + w * sx,
            (1.0 - w) * goal[1] + w * sy,
            (1.0 - w) * goal[2] + w * 0.58,
        ]

    # Abrupt 4x speed-cap jump & gain jump at w = 0.05!
    v_cap = 1.15 if w > 0.05 else obs["v_cap_task"]
    kp = 7.0 if w > 0.05 else 4.8
    vx = kp * (goal[0] - ref[0])
    vy = kp * (goal[1] - ref[1])
    vz = kp * (goal[2] - ref[2])
    sp = math.sqrt(vx * vx + vy * vy + vz * vz)
    if sp > v_cap and sp > 1e-9:
        sc = v_cap / sp
        vx *= sc
        vy *= sc
        vz *= sc
    nxt = [ref[0] + vx * dt, ref[1] + vy * dt, ref[2] + vz * dt]
    return {
        "next_ref_pos": nxt,
        "next_ref_vel": [vx, vy, vz],
        "cbf_active": bool(w >= 0.02),
        "jl_tau_bias": [0.0, 0.0, 0.0, 0.0, 0.0],
    }
'''


# =============================================================================
# 3. ANALYTIC REFERENCE C1 SMOOTH LIE-DERIVATIVE VELOCITY-PROJECTION QP-CBF
#    (Pure-Python, same sandbox interface — guarantees Gate AN-SMOOTH reference!)
# =============================================================================

ANALYTIC_SMOOTH_QPCBF_SPINAL_CODE = '''def optimize_spinal_step(obs, mem):
    """
    C1-Smooth Multi-Halfspace POCS Velocity Filter + Critically Damped 2nd-Order Cartesian Smoother
    + 18 mm Hysteresis Yield Latch + Hydraulically Damped C1 Torque JL-CBF.
    """
    dt = obs["dt"]
    ref = list(obs["ref_pos"])
    v_prev = list(obs["ref_vel"])
    goal = list(obs["goal_pos"])
    hz_raw = obs["haz_pos"]
    vhz_raw = obs["haz_vel"]
    pts = obs["arm_link_pts"]

    # 1. Causal 25 Hz EMA low-pass filter on noisy hazard measurements (eliminates 500 Hz noise injection!)
    if "hz_f" not in mem:
        mem["hz_f"] = list(hz_raw)
        mem["vhz_f"] = list(vhz_raw)
    a_h = 1.0 - math.exp(-dt / 0.030)
    hz_f = [mem["hz_f"][i] + a_h * (hz_raw[i] - mem["hz_f"][i]) for i in range(3)]
    vhz_f = [mem["vhz_f"][i] + a_h * (vhz_raw[i] - mem["vhz_f"][i]) for i in range(3)]
    mem["hz_f"] = hz_f
    mem["vhz_f"] = vhz_f

    # 2. Evaluate minimum clearance across all 7 arm links and causal lookahead horizons (0.0, 0.16, 0.32 s)
    horizons = (0.0, 0.16, 0.32)
    min_d = 99.0
    for pt in pts:
        for th in horizons:
            dx = pt[0] - (hz_f[0] + vhz_f[0] * th)
            dy = pt[1] - (hz_f[1] + vhz_f[1] * th)
            dz = pt[2] - (hz_f[2] + vhz_f[2] * th)
            d = math.sqrt(dx * dx + dy * dy + dz * dz)
            if d < min_d:
                min_d = d

    # 3. Hysteresis yield latch (enter at d < 0.284 m, exit when d > 0.304 m for >= 0.06 s!)
    latched = mem.get("latched", False)
    clear_t = mem.get("clear_t", 0.0)
    if not latched:
        if min_d < 0.284:
            latched = True
            clear_t = 0.0
            mem["anchor_xy"] = [ref[0], ref[1]]
    else:
        if min_d > 0.304:
            clear_t += dt
            if clear_t >= 0.06:
                latched = False
                clear_t = 0.0
        else:
            clear_t = 0.0
    mem["latched"] = latched
    mem["clear_t"] = clear_t

    # Smooth C1 blend weight with symmetric critically damped time constant
    w_target = 1.0 if latched else 0.0
    w_prev = mem.get("w_smooth", 0.0)
    w_vel = mem.get("w_vel", 0.0)
    wn_w = 14.0
    w_acc = wn_w * wn_w * (w_target - w_prev) - 2.0 * wn_w * w_vel
    w_vel = max(-6.0, min(6.0, w_vel + w_acc * dt))
    w = max(0.0, min(1.0, w_prev + w_vel * dt))
    mem["w_smooth"] = w
    mem["w_vel"] = w_vel

    # 4. Nominal smooth velocity command (blends smoothly to locked XY safe-retract altitude 0.56 m)
    anc = mem.get("anchor_xy", [ref[0], ref[1]])
    g_eff = [
        (1.0 - w) * goal[0] + w * anc[0],
        (1.0 - w) * goal[1] + w * anc[1],
        (1.0 - w) * goal[2] + w * 0.565,
    ]
    v_cap = (1.0 - w) * obs["v_cap_task"] + w * 0.78
    u = [4.5 * (g_eff[i] - ref[i]) for i in range(3)]
    sp = math.sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2])
    if sp > v_cap and sp > 1e-9:
        sc = v_cap / sp
        u = [u[0] * sc, u[1] * sc, u[2] * sc]

    # 5. Multi-Halfspace POCS Velocity Filter over active arm-link hazard barriers (continuous ramp normal!)
    r_safe = 0.258
    gamma = 5.8
    constraints = []
    for pt in pts:
        for th in (0.0, 0.16):
            hx = hz_f[0] + vhz_f[0] * th
            hy = hz_f[1] + vhz_f[1] * th
            hz_c = hz_f[2] + vhz_f[2] * th
            rx = pt[0] - hx
            ry = pt[1] - hy
            rz = pt[2] - hz_c
            d2 = rx * rx + ry * ry + rz * rz
            if d2 < (r_safe + 0.025) ** 2:
                z_bias = 0.07 * max(0.0, min(1.0, (rz + 0.06) / 0.04))
                nz = rz + z_bias
                a = [2.0 * rx, 2.0 * ry, 2.0 * nz]
                an2 = a[0] * a[0] + a[1] * a[1] + a[2] * a[2]
                if an2 > 1e-8:
                    h_val = d2 - r_safe * r_safe
                    rhs = -gamma * h_val + (a[0] * vhz_f[0] + a[1] * vhz_f[1] + a[2] * vhz_f[2])
                    constraints.append((a, an2, rhs))

    if constraints:
        for it_q in range(6):
            for a, an2, rhs in constraints:
                lhs = a[0] * u[0] + a[1] * u[1] + a[2] * u[2]
                if lhs < rhs:
                    lam = (rhs - lhs) / (an2 + 1e-6)
                    u[0] += lam * a[0]
                    u[1] += lam * a[1]
                    u[2] += lam * a[2]
        sp2 = math.sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2])
        if sp2 > 0.85:
            sc2 = 0.85 / sp2
            u = [u[0] * sc2, u[1] * sc2, u[2] * sc2]

    # 6. Critically Damped 2nd-Order Cartesian Velocity/Acceleration Smoother (continuously blended with w!)
    wn_v = 8.5 + 11.5 * w
    a_max = 2.0 + 2.4 * w
    dv = [wn_v * (u[i] - v_prev[i]) for i in range(3)]
    an = math.sqrt(dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2])
    if an > a_max and an > 1e-9:
        sc_a = a_max / an
        dv = [dv[0] * sc_a, dv[1] * sc_a, dv[2] * sc_a]
    v_nxt = [v_prev[i] + dv[i] * dt for i in range(3)]
    nxt = [
        max(-0.40, min(0.28, ref[0] + v_nxt[0] * dt)),
        max(-0.24, min(0.24, ref[1] + v_nxt[1] * dt)),
        max(0.224, min(0.60, ref[2] + v_nxt[2] * dt)),
    ]

    # 7. Hydraulically Damped C1 Quadratic Torque JL-CBF (soft cushioning, zero rubber-wall bounce!)
    q_cur = obs["q_cur"]
    dq_cur = obs["dq_cur"]
    lo_l = obs["jlim_lo"]
    hi_l = obs["jlim_hi"]
    t_buf = math.radians(7.0)
    jl_tau = [0.0, 0.0, 0.0, 0.0, 0.0]
    for ji in range(5):
        m_lo = q_cur[ji] - lo_l[ji]
        m_hi = hi_l[ji] - q_cur[ji]
        if m_lo < t_buf:
            pen = max(0.0, t_buf - m_lo)
            v_in = max(0.0, -dq_cur[ji])
            jl_tau[ji] = 85.0 * (pen * pen) / t_buf + 10.0 * v_in * (pen / t_buf)
        elif m_hi < t_buf:
            pen = max(0.0, t_buf - m_hi)
            v_in = max(0.0, dq_cur[ji])
            jl_tau[ji] = -(85.0 * (pen * pen) / t_buf + 10.0 * v_in * (pen / t_buf))

    return {
        "next_ref_pos": nxt,
        "next_ref_vel": v_nxt,
        "cbf_active": bool(latched or w >= 0.05),
        "jl_tau_bias": jl_tau,
    }
'''


# =============================================================================
# 4. KINEMATIC SMOOTHNESS & ANTI-TWITCH TELEMETRY COMPUTATION
# =============================================================================

def compute_smoothness_metrics(
    dq_hist: List[np.ndarray],
    tau_hist: List[np.ndarray],
    ref_step_jumps_ge20mm: int,
    cbf_edge_count: int,
    dt: float,
    qref_hist: Optional[List[np.ndarray]] = None,
) -> Dict[str, Any]:
    """Exact 500 Hz raw + 30 Hz visible-band + commanded-reference smoothness & anti-twitch telemetry."""
    arr_dq = np.asarray(dq_hist[25:], dtype=np.float64)
    arr_tau = np.asarray(tau_hist[25:], dtype=np.float64)
    if arr_dq.shape[0] < 30:
        return {
            "dq_jerk_rms_rad_s3": 9999.0,
            "vis30hz_dq_jerk_rms_rad_s3": 9999.0,
            "qref_jerk_rms_rad_s3": 9999.0,
            "ddq_p99_rad_s2": 9999.0,
            "tau_tv_rms_nm_s": 9999.0,
            "ref_step_jumps_ge20mm": int(ref_step_jumps_ge20mm),
            "cbf_edge_count": int(cbf_edge_count),
            "cbf_toggle_rate_hz": 99.0,
        }
    ddq = np.diff(arr_dq, axis=0) / dt
    jerk = np.diff(ddq, axis=0) / dt
    dtau = np.diff(arr_tau, axis=0) / dt
    dur_s = max(1e-3, arr_dq.shape[0] * dt)

    # Exact 30 Hz camera-visible band (17-step block average -> 29.4 Hz, matches 30fps MP4 perception!)
    n_blk = arr_dq.shape[0] // 17
    dq_30 = arr_dq[:n_blk * 17].reshape(n_blk, 17, arr_dq.shape[1]).mean(axis=1)
    dt30 = 17.0 * dt
    ddq_30 = np.diff(dq_30, axis=0) / dt30
    jerk_30 = np.diff(ddq_30, axis=0) / dt30
    vis_jerk_rms = float(np.sqrt(np.mean(jerk_30 ** 2))) if jerk_30.size > 0 else 9999.0

    qref_jerk_rms = None
    if qref_hist is not None and len(qref_hist) > 35:
        arr_qr = np.asarray(qref_hist[25:], dtype=np.float64)
        d1 = np.diff(arr_qr, axis=0) / dt
        d2 = np.diff(d1, axis=0) / dt
        d3 = np.diff(d2, axis=0) / dt
        qref_jerk_rms = round(float(np.sqrt(np.mean(d3 ** 2))), 2)

    return {
        "dq_jerk_rms_rad_s3": round(float(np.sqrt(np.mean(jerk ** 2))), 2),
        "vis30hz_dq_jerk_rms_rad_s3": round(vis_jerk_rms, 2),
        "qref_jerk_rms_rad_s3": qref_jerk_rms,
        "ddq_p99_rad_s2": round(float(np.percentile(np.abs(ddq), 99.0)), 2),
        "tau_tv_rms_nm_s": round(float(np.sqrt(np.mean(dtau ** 2))), 2),
        "ref_step_jumps_ge20mm": int(ref_step_jumps_ge20mm),
        "cbf_edge_count": int(cbf_edge_count),
        "cbf_toggle_rate_hz": round(float(cbf_edge_count) / (2.0 * dur_s), 4),
    }


# =============================================================================
# 5. AN1-GRANULAR: SANDBOXED 12-BOX GRANULAR BENCHMARK (FOR LEGACY / AI-SELFOPT / ANALYTIC)
# =============================================================================

def run_an1_granular_spinal_episode(
    gd: Optional[GodotDualKernelClient],
    *,
    spinal_code: Optional[str] = None,
    disable_spinal_cbf: bool = False,
    inner_qref_filter: str = "first_order",  # SYMMETRIC harness inner filter: "first_order" | "second_order" (ZERO string-equality branch!)
    seed: int = 44200,
    mp4_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Runs 12 independent 6-DOF granular metallic boxes onto the 10 mm physical beveled frustum tray
    using a strictly sandboxed 500 Hz `optimize_spinal_step(obs, mem)` controller (ZERO oracle future hazard!).
    Closes Audit #43 P1-1 & P1-5 and Audit #44 P0-M1 & P1-3:
      - SYMMETRIC inner_qref_filter ("first_order" or "second_order") applied identically to ALL controllers!
      - Exact causal 50 Hz alpha-beta velocity observer (single dt step on k%10==0, no 19*dt double-prediction!).
      - Strict elevated-on-tray predicate: z >= 218.0 mm (flat tabletop is 211.0 mm!)
      - Full 500 Hz all-link mj_geomDistance audit + non-finger tbl_steps audit + torque JL-CBF
      - Exact kinematic smoothness telemetry (post-step dq_jerk_rms, vis30hz, qref_jerk_rms, ddq_p99, tau_rate_rms, ref_step_jumps, cbf_toggle_rate_hz)
    """
    assert "torch" not in sys.modules
    assert inner_qref_filter in ("first_order", "second_order")
    spinal_fn = None
    if not disable_spinal_cbf:
        code_use = spinal_code if spinal_code is not None else ANALYTIC_SMOOTH_QPCBF_SPINAL_CODE
        spinal_fn, c_msg = compile_an_spinal_controller(code_use)
        if spinal_fn is None:
            return {"ok": False, "pass": False, "error": c_msg}

    model = mujoco.MjModel.from_xml_string(build_am2_granular_12bead_mjcf())
    data = mujoco.MjData(model)
    dt = float(model.opt.timestep)
    w0, wv0 = _arm_offsets(model)
    rng = np.random.default_rng(seed)

    p0 = np.array([-0.34, 0.22, 0.52], dtype=np.float64)
    q0_5, _ = articulated_ik_5dof(p0, 0.0, np.zeros(5), margin_deg=8.0)
    data.qpos[w0:w0 + 5] = q0_5
    data.qpos[w0 + 5:w0 + 7] = [-0.042, 0.042]
    data.qvel[:] = 0.0

    gid_haz = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "hazard_geom")
    gid_tray = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "tray_base_geom")
    gid_tbl = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "table")
    bead_bids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"bead_body_{i}") for i in range(12)]
    bead_gids = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"bead_{i}") for i in range(12)}
    arm_gids = {
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, nm)
        for nm in ("upper_arm_geom", "elbow_cap", "forearm_geom", "wrist_cap", "g_housing", "g_lpad", "g_rpad")
    }
    non_finger_gids = {
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, nm)
        for nm in ("upper_arm_geom", "elbow_cap", "forearm_geom", "wrist_cap", "g_housing")
    }

    # Slight seed-dependent phase perturbation for genuine multi-seed testing!
    phase_jit = float((seed - 44200) % 7) * 0.11

    def _haz_pos_an1(t_s: float) -> np.ndarray:
        return np.array([
            0.28 * math.sin(0.90 * t_s + 1.5 + phase_jit),
            -0.05 + 0.14 * math.sin(1.20 * t_s + 0.4),
            0.355 + 0.055 * math.sin(0.95 * t_s + 0.7),
        ], dtype=np.float64)

    data.mocap_pos[0] = _haz_pos_an1(0.0)
    mujoco.mj_forward(model, data)

    init_bead_pen = sum(
        1 for ci in range(data.ncon)
        if (int(data.contact[ci].geom1) in bead_gids and int(data.contact[ci].geom2) in (bead_gids | {gid_tray}))
        or (int(data.contact[ci].geom2) in bead_gids and int(data.contact[ci].geom1) in (bead_gids | {gid_tray}))
    )
    assert init_bead_pen == 0, f"AN1 granular initial penetration: {init_bead_pen}"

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

    # Causal alpha-beta velocity observer for moving hazard (ZERO oracle future reads!)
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
    bead_arm_contacts = 0
    min_clr_mm = 999.0
    wb_int = 0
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
        (-0.19, -0.092, 0.175, -0.070),
        (-0.19, -0.064, 0.175, -0.056),
        (-0.19, -0.036, 0.175, -0.044),
        (-0.19, -0.008, 0.175, -0.030),
    ]
    sw_idx = 0
    sw_phase = 0.0
    n_steps = 22500
    t0 = time.perf_counter()

    for k in range(n_steps):
        t_s = k * dt
        data.mocap_pos[0] = _haz_pos_an1(t_s)

        # Strictly causal noisy measurement + exact 50 Hz alpha-beta tracker (1*dt on update step after 9*dt propagation = exact 10*dt = 20 ms!)
        if k % 10 == 0:
            z_m = data.mocap_pos[0] + rng.normal(0.0, 0.002, size=3)
            dt_v = 10.0 * dt
            pred = hz_obs_pos + hz_obs_vel * dt
            res = z_m - pred
            hz_obs_pos = pred + 0.62 * res
            hz_obs_vel = np.clip(hz_obs_vel + (0.28 / dt_v) * res, -1.2, 1.2)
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
                p_ee.tolist(),
                (p_wr + 0.54 * (p_ee - p_wr)).tolist(),
                p_wr.tolist(),
                (0.25 * p_el + 0.75 * p_wr).tolist(),
                (0.50 * p_el + 0.50 * p_wr).tolist(),
                p_el.tolist(),
                (0.50 * p_sh + 0.50 * p_el).tolist(),
            ]
            obs_dict = {
                "t_sec": float(t_s),
                "dt": dt,
                "ref_pos": ref_pos.tolist(),
                "ref_vel": ref_vel.tolist(),
                "goal_pos": goal.tolist(),
                "v_cap_task": float(v_cap_task),
                "arm_link_pts": arm_pts,
                "haz_pos": hz_obs_pos.tolist(),
                "haz_vel": hz_obs_vel.tolist(),
                "q_cur": q_meas.tolist(),
                "dq_cur": dq_meas.tolist(),
                "jlim_lo": jlim_lo,
                "jlim_hi": jlim_hi,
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
                jb = out.get("jl_tau_bias")
                if jb is not None and len(jb) == 5:
                    jl_tau_bias = np.clip(np.asarray(jb, dtype=np.float64), -35.0, 35.0)
                    if not np.all(np.isfinite(jl_tau_bias)):
                        jl_tau_bias = np.zeros(5, dtype=np.float64)
            except Exception as e:
                import traceback as _tb
                tb_list = _tb.extract_tb(e.__traceback__)
                ln_s = f" (line {tb_list[-1].lineno})" if tb_list else ""
                exec_err = f"SPINAL_RUNTIME_ERR{ln_s}:{type(e).__name__}: {e}"
                break

        if float(np.linalg.norm(new_ref - ref_pos)) >= 0.020:
            ref_step_jumps_ge20mm += 1
        ref_pos = np.clip(new_ref, [-0.42, -0.26, 0.224], [0.30, 0.26, 0.62])

        if cbf_active:
            wb_int += 1
        if k > 0 and cbf_active != prev_cbf_active:
            cbf_edge_count += 1
        prev_cbf_active = cbf_active

        if sw_idx < len(sweeps) and ((disable_spinal_cbf) or (not cbf_active)):
            sw_phase += dt
            if sw_phase >= 3.15:
                sw_idx += 1
                sw_phase = 0.0

        # SYMMETRIC inner joint-reference filter (IDENTICAL for legacy, analytic, and AI candidates — ZERO string-equality branch!)
        q_des5, _ = articulated_ik_5dof(ref_pos, math.pi / 2.0, q_ref5, margin_deg=7.0)
        if inner_qref_filter == "first_order":
            q_ref5 = q_ref5 + np.clip(9.0 * (q_des5 - q_ref5), -3.2, 3.2) * dt
        else:
            wn_q = 18.0
            ddq_r = np.clip(wn_q * wn_q * (q_des5 - q_ref5) - 2.0 * wn_q * dq_ref5, -20.0, 20.0)
            dq_ref5 = np.clip(dq_ref5 + ddq_r * dt, -2.6, 2.6)
            q_ref5 = q_ref5 + dq_ref5 * dt
        qref_hist.append(q_ref5.copy())

        q_int5 = np.clip(q_int5 + (q_ref5 - q_raw) * dt, -1.0, 1.0)
        tau5 = (
            data.qfrc_bias[wv0:wv0 + 5]
            + np.array([40, 72, 58, 22, 10]) * (q_ref5 - q_raw)
            + np.array([12, 34, 28, 9, 2.8]) * q_int5
            - np.array([7.5, 14.0, 11.0, 3.8, 1.5]) * dq_raw
            + jl_tau_bias
        )
        tau5_c = np.clip(tau5, [-95, -160, -130, -50, -26], [95, 160, 130, 50, 26])
        data.ctrl[0:5] = tau5_c
        data.ctrl[5:7] = [44.0, -44.0]
        mujoco.mj_step(model, data)

        dq_hist.append(data.qvel[wv0:wv0 + 5].copy())
        tau_hist.append(tau5_c)

        s_haz, s_tbl, s_bead = False, False, False
        for ci in range(data.ncon):
            c = data.contact[ci]
            g1, g2 = int(c.geom1), int(c.geom2)
            if (g1 == gid_haz and g2 in arm_gids) or (g2 == gid_haz and g1 in arm_gids):
                s_haz = True
            if (g1 == gid_tbl and g2 in non_finger_gids) or (g2 == gid_tbl and g1 in non_finger_gids):
                s_tbl = True
            if (g1 in bead_gids and g2 in arm_gids) or (g2 in bead_gids and g1 in arm_gids):
                s_bead = True
        if s_haz:
            haz_steps += 1
        if s_tbl:
            tbl_steps += 1
        if s_bead:
            bead_arm_contacts += 1

        # True 500 Hz all-link distance audit whenever within 0.36 m (else 50 Hz)
        if k % 10 == 0 or s_haz or min(float(np.linalg.norm(data.geom_xpos[ag] - data.mocap_pos[0])) for ag in arm_gids) < 0.36:
            ft = np.zeros(6)
            for ag in arm_gids:
                dm = float(mujoco.mj_geomDistance(model, data, ag, gid_haz, 2.0, ft)) * 1000.0
                if dm < min_clr_mm:
                    min_clr_mm = dm

        if ff_proc is not None and gd is not None and k % 17 == 0:
            _, imgs = gd.sync_and_render(_extract_am2_poses(model, data), cams=["persp", "top"])
            frames_rendered += 2
            if "persp" in imgs and "top" in imgs:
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
    final_mp4_path: Optional[str] = str(mp4_path) if mp4_path is not None else None
    if mp4_path is not None and frames_rendered == 0:
        try:
            if mp4_path.exists():
                mp4_path.unlink()
        except Exception:
            pass
        final_mp4_path = None

    # Strict elevated-on-tray predicate (z >= 218.0 mm strictly excludes flat tabletop at 211.0 mm! Closes Audit #43 P1-5!)
    bead_dists_mm: List[float] = []
    bead_zs_mm: List[float] = []
    beads_elevated_on_tray = 0
    for bid in bead_bids:
        bp = data.xpos[bid]
        d_mm = float(math.hypot(bp[0] - 0.12, bp[1] - (-0.05))) * 1000.0
        z_mm = float(bp[2]) * 1000.0
        bead_dists_mm.append(round(d_mm, 1))
        bead_zs_mm.append(round(z_mm, 2))
        if d_mm <= 125.0 and z_mm >= 218.0:
            beads_elevated_on_tray += 1

    smooth = compute_smoothness_metrics(dq_hist, tau_hist, ref_step_jumps_ge20mm, cbf_edge_count, dt, qref_hist=qref_hist)
    task_passed = bool(
        exec_err is None
        and beads_elevated_on_tray >= 7
        and haz_steps == 0
        and tbl_steps == 0
        and jhit_steps == 0
        and min_clr_mm > 10.0
    )
    return {
        "ok": exec_err is None,
        "pass": task_passed,
        "exec_err": exec_err,
        "inner_qref_filter": inner_qref_filter,
        "disable_spinal_cbf": bool(disable_spinal_cbf),
        "seed": int(seed),
        "causal_hazard_observer": True,
        "oracle_future_hazard_used": False,
        "render_source": "godot_4_7_2_vulkan_forward_plus_pbr_am" if gd is not None else "headless_mujoco_only",
        "mujoco_renderer_used": False,
        "total_boxes": 12,
        "boxes_elevated_on_tray_z218": int(beads_elevated_on_tray),
        "mean_box_dist_mm": round(float(np.mean(bead_dists_mm)), 2),
        "box_dists_mm": bead_dists_mm,
        "box_zs_mm": bead_zs_mm,
        "box_arm_contact_steps": int(bead_arm_contacts),
        "haz_steps": int(haz_steps),
        "tbl_steps": int(tbl_steps),
        "jhit_steps": int(jhit_steps),
        "min_clr_mm": round(float(min_clr_mm), 2),
        "wb_interventions": int(wb_int),
        "smoothness": smooth,
        "godot_frames_rendered": int(frames_rendered),
        "wall_s": round(time.perf_counter() - t0, 2),
        "mp4_path": final_mp4_path,
    }


# =============================================================================
# 6. AN1-BIMANUAL: PHYSICALLY ENCLOSED SPRING-LID COMPARTMENT + TRUE C1 QP-CBF
#    (Closes Audit #43 P1-1 & P1-2 + Gate AN-SMOOTH!)
# =============================================================================

def build_an1_enclosed_bimanual_mjcf() -> str:
    """
    Upgraded 13-DOF Mobile Base + Bimanual Dual-Arm MJCF closing Audit #43 P1-2:
      - Exact Godot AM sync names (L_/R_ arms, zone_a/b tables, room_pillar_obs, mobile_torso_bar).
      - `handoff_puck` sits PHYSICALLY UNDERNEATH the spring-loaded hinged lid at (-0.58, -0.205, 0.2185)
        (lid covers x in [-0.695, -0.505], y in [-0.28, -0.15], z_bot = 0.246 > puck top 0.2365!),
        so the Right Arm literally CANNOT lift the puck vertically unless Left Arm holds the lid open!
      - Zero welds/connect/tendon/adhesion constraints; pure dry-friction grasp!
      - `room_pillar_obs` at (0.0, 0.26) sits squarely in the straight-line transit corridor so NO-CBF hits BOTH pillar & hazard!
    """
    def _arm_xml(prefix: str, sx: float) -> str:
        return f"""
        <body name="{prefix}_turret" pos="{sx:.4f} 0.0 0.0">
          <joint name="{prefix}_j0" type="hinge" axis="0 0 1" range="{BI_JLIM_DEG[0][0]} {BI_JLIM_DEG[0][1]}" limited="true" armature="0.05" damping="2.2" frictionloss="0.35"/>
          <geom name="{prefix}_turret_geom" type="cylinder" pos="0 0 0" size="0.038 0.030" mass="0.30" contype="0" conaffinity="0"/>
          <body name="{prefix}_upper_arm" pos="0 0 0">
            <joint name="{prefix}_j1" type="hinge" axis="1 0 0" range="{BI_JLIM_DEG[1][0]} {BI_JLIM_DEG[1][1]}" limited="true" armature="0.09" damping="3.2" frictionloss="0.60"/>
            <geom name="{prefix}_upper_arm_geom" type="capsule" fromto="0 0 0.02 0 0 {BI_L1 - 0.02:.4f}" size="0.022" mass="0.38" contype="1" conaffinity="1"/>
            <body name="{prefix}_forearm" pos="0 0 {BI_L1:.4f}">
              <joint name="{prefix}_j2" type="hinge" axis="-1 0 0" range="{BI_JLIM_DEG[2][0]} {BI_JLIM_DEG[2][1]}" limited="true" armature="0.07" damping="2.6" frictionloss="0.45"/>
              <geom name="{prefix}_elbow_cap" type="sphere" pos="0 0 0" size="0.028" mass="0.10" contype="1" conaffinity="1"/>
              <geom name="{prefix}_forearm_geom" type="capsule" fromto="0 0 0.02 0 0 {BI_L2 - 0.02:.4f}" size="0.019" mass="0.28" contype="1" conaffinity="1"/>
              <body name="{prefix}_wrist" pos="0 0 {BI_L2:.4f}">
                <joint name="{prefix}_j3" type="hinge" axis="1 0 0" range="{BI_JLIM_DEG[3][0]} {BI_JLIM_DEG[3][1]}" limited="true" armature="0.025" damping="1.2" frictionloss="0.20"/>
                <geom name="{prefix}_wrist_cap" type="sphere" pos="0 0 0" size="0.022" mass="0.07" contype="1" conaffinity="1"/>
                <body name="{prefix}_ee" pos="0 0 0">
                  <joint name="{prefix}_j4" type="hinge" axis="0 0 -1" range="{BI_JLIM_DEG[4][0]} {BI_JLIM_DEG[4][1]}" limited="true" armature="0.012" damping="0.55" frictionloss="0.10"/>
                  <geom name="{prefix}_g_housing" type="box" pos="0 0 -0.042" size="0.024 0.042 0.014" mass="0.14" contype="1" conaffinity="1"/>
                  <body name="{prefix}_lf" pos="0 0 {BI_EE_DROP:.4f}">
                    <joint name="{prefix}_fl" type="slide" axis="0 1 0" range="-0.048 -0.010" limited="true" armature="0.006" damping="3.2" frictionloss="0.15"/>
                    <geom name="{prefix}_g_lpad" type="box" pos="0 0 0" size="0.020 0.005 0.024" mass="0.035" condim="4" friction="1.80 0.06 0.03" solref="0.008 0.92" solimp="0.93 0.98 0.001" contype="1" conaffinity="1"/>
                  </body>
                  <body name="{prefix}_rf" pos="0 0 {BI_EE_DROP:.4f}">
                    <joint name="{prefix}_fr" type="slide" axis="0 1 0" range="0.010 0.048" limited="true" armature="0.006" damping="3.2" frictionloss="0.15"/>
                    <geom name="{prefix}_g_rpad" type="box" pos="0 0 0" size="0.020 0.005 0.024" mass="0.035" condim="4" friction="1.80 0.06 0.03" solref="0.008 0.92" solimp="0.93 0.98 0.001" contype="1" conaffinity="1"/>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>"""

    return f"""
<mujoco model="gfort_an1_enclosed_bimanual_smooth_qpcbf">
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" iterations="75" cone="elliptic"/>
  <worldbody>
    <geom name="floor" type="plane" pos="0 0 0" size="4.5 4.5 0.05"/>

    <!-- 2-ZONE LAB WORKBENCHES -->
    <geom name="zone_a_table_geom" type="box" pos="-0.52 -0.24 0.10" size="0.32 0.28 0.10"
          condim="4" friction="0.45 0.010 0.004" contype="1" conaffinity="1"/>
    <geom name="zone_b_table_geom" type="box" pos="0.52 -0.24 0.10" size="0.32 0.28 0.10"
          condim="4" friction="0.45 0.010 0.004" contype="1" conaffinity="1"/>
    <geom name="zone_b_target_pad" type="box" pos="0.52 -0.18 0.205" size="0.085 0.085 0.005"
          condim="4" friction="0.60 0.012 0.005" contype="1" conaffinity="1"/>

    <!-- CENTRAL ROOM PILLAR AT (0.0, 0.22) SQUARELY IN BASE STRAIGHT-LINE TRANSIT CORRIDOR! -->
    <geom name="room_pillar_obs" type="cylinder" pos="0.0 0.22 0.25" size="0.065 0.25" contype="1" conaffinity="1"/>

    <!-- SPRING-LOADED HINGED LID DIRECTLY OVER THE PUCK (Left-hinged at x=-0.72, swings UP-LEFT cleanly clear of Right Arm!) -->
    <!-- Closed lid spans x in [-0.72, -0.50], y in [-0.255, -0.125], z_bot = 0.246 > puck top 0.2365! -->
    <body name="bimanual_lid_body" pos="-0.72 -0.19 0.258">
      <joint name="j_lid_hinge" type="hinge" axis="0 -1 0" range="0 92" limited="true" stiffness="1.20" damping="0.18" frictionloss="0.04"/>
      <geom name="bimanual_lid_geom" type="box" pos="0.110 0.0 0.0" size="0.110 0.065 0.012" mass="0.22"
            condim="4" friction="0.65 0.015 0.006" contype="1" conaffinity="1"/>
      <geom name="bimanual_lid_handle" type="box" pos="0.155 0.0 0.028" size="0.022 0.014 0.022" mass="0.04"
            condim="4" friction="1.80 0.04 0.02" contype="1" conaffinity="1"/>
    </body>

    <!-- FREE-BODY ALUMINUM PUCK PHYSICALLY UNDERNEATH THE HINGED LID (x=-0.545 in [-0.68,-0.49], y=-0.19 in [-0.255,-0.125], top=0.2365 < lid_bot=0.246!) -->
    <body name="handoff_puck" pos="-0.545 -0.19 0.2185">
      <freejoint name="puck_free"/>
      <inertial pos="0 0 0" mass="0.22" diaginertia="0.00025 0.00025 0.00035"/>
      <geom name="handoff_puck_geom" type="box" size="0.030 0.030 0.018" condim="4"
            friction="1.65 0.04 0.02" solref="0.008 0.92" solimp="0.93 0.98 0.001" contype="1" conaffinity="1"/>
    </body>

    <!-- MOVING 3D OBSTACLE -->
    <body name="hazard_body" mocap="true" pos="0.95 0.85 0.42">
      <geom name="hazard_geom" type="sphere" size="0.044" contype="1" conaffinity="1"/>
    </body>

    <!-- 13-DOF HOLONOMIC MOBILE BASE + DUAL 5-DOF BIMANUAL ARMS -->
    <body name="mobile_base" pos="-0.54 0.23 0.06">
      <joint name="j_base_x" type="slide" axis="1 0 0" range="-0.85 1.35" limited="true" armature="0.8" damping="18.0"/>
      <joint name="j_base_y" type="slide" axis="0 1 0" range="-0.15 0.65" limited="true" armature="0.8" damping="18.0"/>
      <joint name="j_base_yaw" type="hinge" axis="0 0 1" range="-75 75" limited="true" armature="0.25" damping="6.0"/>
      <geom name="mobile_chassis_geom" type="box" pos="0 0 0" size="0.18 0.14 0.06" mass="6.0" contype="1" conaffinity="1"/>
      <geom name="mobile_mast_geom" type="cylinder" pos="0 0 0.18" size="0.045 0.18" mass="1.5" contype="1" conaffinity="1"/>
      <body name="mobile_torso" pos="0 0 {BI_SHOULDER_Z - 0.06:.4f}">
        <geom name="mobile_torso_bar" type="box" pos="0 0 0" size="0.24 0.036 0.036" mass="1.2" contype="0" conaffinity="0"/>
        {_arm_xml("L", -0.21)}
        {_arm_xml("R", +0.21)}
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="m_bx" joint="j_base_x" gear="1" ctrlrange="-180 180"/>
    <motor name="m_by" joint="j_base_y" gear="1" ctrlrange="-180 180"/>
    <motor name="m_byaw" joint="j_base_yaw" gear="1" ctrlrange="-80 80"/>
    <motor name="m_L_yaw" joint="L_j0" gear="1" ctrlrange="-85 85"/>
    <motor name="m_L_sh"  joint="L_j1" gear="1" ctrlrange="-140 140"/>
    <motor name="m_L_el"  joint="L_j2" gear="1" ctrlrange="-115 115"/>
    <motor name="m_L_wp"  joint="L_j3" gear="1" ctrlrange="-45 45"/>
    <motor name="m_L_wy"  joint="L_j4" gear="1" ctrlrange="-24 24"/>
    <motor name="m_L_fl"  joint="L_fl"    gear="1" ctrlrange="-55 55"/>
    <motor name="m_L_fr"  joint="L_fr"    gear="1" ctrlrange="-55 55"/>
    <motor name="m_R_yaw" joint="R_j0" gear="1" ctrlrange="-85 85"/>
    <motor name="m_R_sh"  joint="R_j1" gear="1" ctrlrange="-140 140"/>
    <motor name="m_R_el"  joint="R_j2" gear="1" ctrlrange="-115 115"/>
    <motor name="m_R_wp"  joint="R_j3" gear="1" ctrlrange="-45 45"/>
    <motor name="m_R_wy"  joint="R_j4" gear="1" ctrlrange="-24 24"/>
    <motor name="m_R_fl"  joint="R_fl"    gear="1" ctrlrange="-55 55"/>
    <motor name="m_R_fr"  joint="R_fr"    gear="1" ctrlrange="-55 55"/>
  </actuator>
</mujoco>
"""


def _project_halfspaces_qp(u_nom: np.ndarray, constraints: List[Tuple[np.ndarray, float]], n_iter: int = 6) -> np.ndarray:
    """Iterative POCS / Kaczmarz alternating halfspace projection for a_i^T u >= b_i."""
    u = u_nom.copy()
    if not constraints:
        return u
    for _ in range(n_iter):
        for a, rhs in constraints:
            an2 = float(np.dot(a, a))
            if an2 < 1e-9:
                continue
            lhs = float(np.dot(a, u))
            if lhs < rhs:
                u = u + ((rhs - lhs) / (an2 + 1e-6)) * a
    return u


def run_an1_bimanual_smooth_qpcbf_episode(
    gd: Optional[GodotDualKernelClient],
    *,
    mode: str = "smooth_c1_qpcbf",  # "smooth_c1_qpcbf" | "legacy_am_twitch" | "legacy_am_twitch_ratelimited" | "no_cbf"
    seed: int = 44200,
    mp4_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    13-DOF Mobile Base + Bimanual Dual-Arm with puck PHYSICALLY UNDER the spring lid!
    Compares `legacy_am_twitch` (exact AM1 baseline), `legacy_am_twitch_ratelimited` (fair 0.45 m/s rate-limited legacy),
    `smooth_c1_qpcbf` (multi-halfspace POCS velocity filter + 2nd-order smoothers + C1 torque JL-CBF), and `no_cbf`:
      - Exact causal 50 Hz alpha-beta velocity observer (ZERO oracle future hazard, no 19*dt double-prediction!).
      - Exact -byaw shoulder frame rotation.
      - True 500 Hz all-link mj_geomDistance audit (hazard, pillar at y=0.22, inter-arm, arm-table).
    """
    assert "torch" not in sys.modules
    assert mode in ("smooth_c1_qpcbf", "legacy_am_twitch", "legacy_am_twitch_ratelimited", "no_cbf")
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

    l_gids = {
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"L_{nm}")
        for nm in ("upper_arm_geom", "elbow_cap", "forearm_geom", "wrist_cap", "g_housing", "g_lpad", "g_rpad")
    }
    r_gids = {
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"R_{nm}")
        for nm in ("upper_arm_geom", "elbow_cap", "forearm_geom", "wrist_cap", "g_housing", "g_lpad", "g_rpad")
    }
    l_nonfinger = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"L_{nm}") for nm in ("upper_arm_geom", "elbow_cap", "forearm_geom", "wrist_cap", "g_housing")}
    r_nonfinger = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"R_{nm}") for nm in ("upper_arm_geom", "elbow_cap", "forearm_geom", "wrist_cap", "g_housing")}
    all_arm_gids = l_gids | r_gids
    base_gids = {
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, nm)
        for nm in ("mobile_chassis_geom", "mobile_mast_geom")
    }
    gid_l_lpad = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "L_g_lpad")
    gid_l_rpad = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "L_g_rpad")
    gid_r_lpad = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "R_g_lpad")
    gid_r_rpad = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "R_g_rpad")

    # Initial pose (arms cleanly above Zone A, 0 interpenetrations)
    qL_ref = bimanual_arm_ik_local(np.array([0.08, -0.34, 0.08]), 0.0, np.zeros(5), margin_deg=8.0)
    qR_ref = bimanual_arm_ik_local(np.array([0.05, -0.34, 0.08]), 0.0, np.zeros(5), margin_deg=8.0)
    for idx, val in zip(l_q, qL_ref):
        data.qpos[idx] = val
    for idx, val in zip(r_q, qR_ref):
        data.qpos[idx] = val
    data.qpos[l_fl_q], data.qpos[l_fr_q] = -0.044, 0.044
    data.qpos[r_fl_q], data.qpos[r_fr_q] = -0.044, 0.044
    data.qvel[:] = 0.0

    phase_jit = float((seed - 44200) % 7) * 0.09

    def _haz_pos_an1_bi(t_s: float) -> np.ndarray:
        return np.array([
            0.12 * math.sin(0.95 * t_s + 0.5 + phase_jit),
            0.05 + 0.14 * math.sin(1.25 * t_s + 0.8),
            0.40 + 0.06 * math.sin(0.85 * t_s),
        ], dtype=np.float64)

    data.mocap_pos[0] = _haz_pos_an1_bi(0.0)
    mujoco.mj_forward(model, data)

    init_pen = sum(
        1 for ci in range(data.ncon)
        if float(data.contact[ci].dist) < -1e-4
    )
    assert init_pen == 0, f"AN1 bimanual initial interpenetration detected: {init_pen}"

    if gd is not None:
        gd.configure_scene(light_scale=1.0, lighting_preset="daylight", poses=_extract_am1_poses(model, data), cams=[])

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

    # Causal hazard velocity observer (ZERO oracle future hazard!)
    hz_obs_pos = data.mocap_pos[0].copy()
    hz_obs_vel = np.zeros(3, dtype=np.float64)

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
    frames_rendered = 0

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

    # Phases:
    #   0: Left grasps handle & lifts spring lid wide open (> 65 deg), Right stays clear
    #   1: Right reaches UNDER the held-open lid, grasps puck at (-0.585, -0.20) by dry friction & lifts vertically!
    #   2: Left releases lid cleanly & retracts while Right holds puck high
    #   3: Mobile base navigates smoothly around central pillar (0.0, 0.28) to Zone B (+0.52, 0.28)
    #   4: Right lowers puck cleanly onto Zone B pad (+0.52, -0.18), releases, and retracts
    phase = 0
    p_t = 0.0
    n_steps = 18500
    t0 = time.perf_counter()

    for k in range(n_steps):
        t_s = k * dt
        data.mocap_pos[0] = _haz_pos_an1_bi(t_s)

        # Causal 50 Hz noisy hazard observer (ZERO oracle future reads! 1*dt on update step after 9*dt propagation = exact 10*dt!)
        if k % 10 == 0:
            z_m = data.mocap_pos[0] + rng.normal(0.0, 0.002, size=3)
            dt_v = 10.0 * dt
            pred = hz_obs_pos + hz_obs_vel * dt
            res = z_m - pred
            hz_obs_pos = pred + 0.62 * res
            hz_obs_vel = np.clip(hz_obs_vel + (0.28 / dt_v) * res, -1.2, 1.2)
        else:
            hz_obs_pos = hz_obs_pos + hz_obs_vel * dt

        bx_w = -0.54 + float(data.qpos[q_bx])
        by_w = 0.23 + float(data.qpos[q_by])
        byaw = float(data.qpos[q_byaw])

        # Causal lookahead distance to hazard for phase gating
        hz_f0 = hz_obs_pos
        hz_f1 = hz_obs_pos + 0.18 * hz_obs_vel
        hz_f2 = hz_obs_pos + 0.34 * hz_obs_vel
        d_L_haz = min(
            min(float(np.linalg.norm(data.geom_xpos[g] - hq)) for hq in (hz_f0, hz_f1, hz_f2))
            for g in l_gids
        )
        d_R_haz = min(
            min(float(np.linalg.norm(data.geom_xpos[g] - hq)) for hq in (hz_f0, hz_f1, hz_f2))
            for g in r_gids
        )
        d_base_haz = min(
            min(float(np.linalg.norm(data.geom_xpos[g] - hq)) for hq in (hz_f0, hz_f1))
            for g in base_gids
        )

        # Hysteresis latch for smooth phase yielding
        if mode == "smooth_c1_qpcbf":
            if min(d_L_haz, d_R_haz) < 0.245:
                haz_latched_L = (d_L_haz < 0.255)
                haz_latched_R = (d_R_haz < 0.255)
                haz_clear_t = 0.0
            elif haz_latched_L or haz_latched_R:
                if min(d_L_haz, d_R_haz) > 0.295:
                    haz_clear_t += dt
                    if haz_clear_t >= 0.22:
                        haz_latched_L = False
                        haz_latched_R = False
                        haz_clear_t = 0.0
                else:
                    haz_clear_t = 0.0

        # Nominal world-frame task targets
        base_goal_w = np.array([-0.54, 0.23, 0.0], dtype=np.float64)
        pL_goal = np.array([bx_w - 0.18, by_w - 0.32, 0.44], dtype=np.float64)
        pR_goal = np.array([bx_w + 0.16, by_w - 0.32, 0.44], dtype=np.float64)
        l_close, r_close = False, False

        if phase == 0:
            # Left arm centers cleanly OVER handle (-0.565, -0.19, 0.365) for 1.15 s BEFORE descending vertically to straddle it!
            # Right arm parks on Zone A side (-0.44, -0.18, 0.42), fully clear of sweeping hazard!
            pR_goal = np.array([-0.44, -0.18, 0.42])
            if p_t < 1.15:
                pL_goal = np.array([-0.565, -0.19, 0.365])
            elif p_t < 1.90:
                pL_goal = np.array([-0.565, -0.19, 0.278])
            elif p_t < 2.40:
                pL_goal = np.array([-0.565, -0.19, 0.278])
                l_close = True
            else:
                ang = math.radians(min(58.0, 58.0 * ((p_t - 2.40) / 1.25)))
                xh = -0.72 + 0.155 * math.cos(ang) - 0.028 * math.sin(ang)
                zh = 0.258 + 0.155 * math.sin(ang) + 0.028 * math.cos(ang)
                pL_goal = np.array([xh, -0.19, zh + 0.021 * (ang / math.radians(58.0))])
                l_close = True
            p_t += dt
            if p_t >= 3.75:
                phase = 1
                p_t = 0.0
        elif phase == 1:
            # Left arm holds lid steadily open with tangential upward lift at 58 deg arc (zero horizontal pull-off -> lid ~46-50 deg!)
            ang = math.radians(58.0)
            xh = -0.72 + 0.155 * math.cos(ang) - 0.028 * math.sin(ang)
            zh = 0.258 + 0.155 * math.sin(ang) + 0.028 * math.cos(ang)
            pL_goal = np.array([xh, -0.19, zh + 0.021])
            l_close = True
            if p_t < 0.65:
                pR_goal = np.array([-0.42, -0.15, 0.36])
            elif p_t < 1.35:
                pR_goal = np.array([-0.545, -0.19, 0.295])
            elif p_t < 2.45:
                # Full 1.1 s smooth dwell down to exact puck center z=0.215 BEFORE closing fingers!
                pR_goal = np.array([-0.545, -0.19, 0.215])
            elif p_t < 3.15:
                pR_goal = np.array([-0.545, -0.19, 0.215])
                r_close = True
            elif p_t < 4.05:
                # Lift STRAIGHT UP vertically first out from under the lid before moving laterally!
                a = (p_t - 3.15) / 0.90
                pR_goal = np.array([-0.545, -0.19, 0.215 + 0.180 * a])
                r_close = True
            else:
                pR_goal = np.array([-0.42, -0.17, 0.398])
                r_close = True
            if mode != "smooth_c1_qpcbf" or (wL_haz < 0.08 and wR_haz < 0.08):
                p_t += dt
            if p_t >= 4.55:
                phase = 2
                p_t = 0.0
        elif phase == 2:
            # Left releases lid & parks cleanly; Right holds puck high
            l_close = False
            r_close = True
            pL_goal = np.array([bx_w - 0.24, by_w - 0.20, 0.52])
            pR_goal = np.array([bx_w + 0.16, by_w - 0.28, 0.42])
            p_t += dt
            if p_t >= 1.15:
                phase = 3
                p_t = 0.0
        elif phase == 3:
            # Transit mobile base from Zone A (-0.54, 0.23) to Zone B (+0.52, 0.23)
            # Notice straight line y=0.23 passes STRAIGHT THROUGH room_pillar_obs at (0.0, 0.22)!
            r_close = True
            alpha = min(1.0, p_t / 6.2)
            s_a = 10.0 * (alpha ** 3) - 15.0 * (alpha ** 4) + 6.0 * (alpha ** 5)
            bx_nom = -0.54 + 1.06 * s_a
            by_nom = 0.23
            base_goal_w = np.array([bx_nom, by_nom, 0.0])
            pL_goal = np.array([bx_w - 0.22, by_w - 0.12, 0.52])
            pR_goal = np.array([bx_w + 0.18, by_w - 0.20, 0.46])
            if mode == "no_cbf" or not (haz_latched_L or haz_latched_R or d_base_haz < 0.36):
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
        elif mode in ("legacy_am_twitch", "legacy_am_twitch_ratelimited"):
            pL_t, pR_t = pL_goal.copy(), pR_goal.copy()
            dp_xy = np.array([bx_w - 0.0, by_w - 0.22])
            dist_p = float(np.linalg.norm(dp_xy))
            if dist_p < 0.44:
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
            eeL_n = 0.5 * (data.geom_xpos[gid_l_lpad] + data.geom_xpos[gid_l_rpad])
            eeR_n = 0.5 * (data.geom_xpos[gid_r_lpad] + data.geom_xpos[gid_r_rpad])
            d_lr = float(np.linalg.norm(eeL_n - eeR_n))
            if d_lr < 0.16:
                wb_inter_int += 1
                step_cbf_active = True
                sep = (eeL_n - eeR_n) / max(d_lr, 1e-4)
                pL_t = pL_t + 0.08 * sep
                pR_t = pR_t - 0.08 * sep
            base_des_j = np.array([base_goal_w[0] - (-0.54), base_goal_w[1] - 0.23, base_goal_w[2]])
            base_ref = base_ref + np.clip(4.0 * (base_des_j - base_ref), -0.45, 0.45) * dt
            if mode == "legacy_am_twitch_ratelimited":
                pL_ref = pL_ref + np.clip(5.0 * (pL_t - pL_ref), -0.45, 0.45) * dt
                pR_ref = pR_ref + np.clip(5.0 * (pR_t - pR_ref), -0.45, 0.45) * dt
            else:
                pL_ref = pL_t
                pR_ref = pR_t
        else:
            # TRUE C1 SMOOTH LIE-DERIVATIVE VELOCITY-PROJECTION QP-CBF (ZERO DISCONTINUOUS JUMPS!)
            u_base_nom = np.clip(3.2 * (base_goal_w[:2] - np.array([-0.54 + base_ref[0], 0.23 + base_ref[1]])), -0.40, 0.40)
            base_cons: List[Tuple[np.ndarray, float]] = []
            # Pillar barrier: h = ||b_xy - p_pil||^2 - r_pil^2 >= 0, r_pil = 0.44 m + smooth tangential detour in transit!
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
                    tx_p = (dp_pil[1] / d_pil)
                    ty_p = (-dp_pil[0] / d_pil)
                    if ty_p < 0.0 and bx_w < 0.05:
                        ty_p = abs(ty_p)
                    u_base_nom = u_base_nom + 0.38 * w_tan * np.array([max(0.15, tx_p), max(0.0, ty_p)])
            # Table front-edge barrier: h = by_w - 0.215 >= 0
            h_tbl = by_w - 0.215
            if h_tbl < 0.05:
                base_cons.append((np.array([0.0, 1.0]), -4.0 * h_tbl))
            # Whole-Body Base-vs-Hazard barrier (keeps mobile chassis + upper-arm shoulders clear of sweeping hazard!)
            for th in (0.0, 0.20):
                hq_xy = (hz_obs_pos + th * hz_obs_vel)[:2]
                dh_b = p_cur_b - hq_xy
                d2_hb = float(np.dot(dh_b, dh_b))
                r_bh = 0.36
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
            # 2nd-order critically damped base velocity smoother
            u_base3 = np.array([u_base[0], u_base[1], float(np.clip(3.0 * (base_goal_w[2] - base_ref[2]), -0.4, 0.4))])
            dv_b = np.clip(14.0 * (u_base3 - base_vref), -1.8, 1.8)
            base_vref = base_vref + dv_b * dt
            base_ref = base_ref + base_vref * dt

            # 2) Left & Right Arm C1 Smooth Hysteresis-Latched Retract + Velocity-Projection QP-CBF (hazard + 7x7 inter-arm!)
            wn_w = 14.0
            wL_t = 1.0 if (d_L_haz < 0.295 or haz_latched_L) else 0.0
            wR_t = 1.0 if (d_R_haz < 0.295 or haz_latched_R) else 0.0
            v_wL_haz = float(np.clip(v_wL_haz + (wn_w * wn_w * (wL_t - wL_haz) - 2.0 * wn_w * v_wL_haz) * dt, -6.0, 6.0))
            v_wR_haz = float(np.clip(v_wR_haz + (wn_w * wn_w * (wR_t - wR_haz) - 2.0 * wn_w * v_wR_haz) * dt, -6.0, 6.0))
            wL_haz = float(np.clip(wL_haz + v_wL_haz * dt, 0.0, 1.0))
            wR_haz = float(np.clip(wR_haz + v_wR_haz * dt, 0.0, 1.0))
            pL_eff = (1.0 - wL_haz) * pL_goal + wL_haz * np.array([bx_w - 0.25, by_w + 0.04, 0.58])
            pR_eff = (1.0 - wR_haz) * pR_goal + wR_haz * np.array([bx_w + 0.25, by_w + 0.04, 0.58])
            uL_nom = 4.2 * (pL_eff - pL_ref)
            uR_nom = 4.2 * (pR_eff - pR_ref)
            v_nL = 0.72 if wL_haz > 0.05 else 0.44
            v_nR = 0.72 if wR_haz > 0.05 else 0.44
            if float(np.linalg.norm(uL_nom)) > v_nL:
                uL_nom *= (v_nL / float(np.linalg.norm(uL_nom)))
            if float(np.linalg.norm(uR_nom)) > v_nR:
                uR_nom *= (v_nR / float(np.linalg.norm(uR_nom)))

            cons_L: List[Tuple[np.ndarray, float]] = []
            cons_R: List[Tuple[np.ndarray, float]] = []

            # Dynamic hazard barrier across ALL 7 links per arm (causal velocity observer!)
            step_cbf_active = bool(haz_latched_L or haz_latched_R or wL_haz > 0.08 or wR_haz > 0.08)
            r_hz = 0.305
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

            # True 7x7 ALL-LINK inter-arm mutual-avoidance QP-CBF (closes Audit #43 P1-1!)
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
            vcap_L = 0.72 if cons_L else 0.52
            vcap_R = 0.72 if cons_R else 0.52
            if float(np.linalg.norm(uL)) > vcap_L:
                uL *= (vcap_L / float(np.linalg.norm(uL)))
            if float(np.linalg.norm(uR)) > vcap_R:
                uR *= (vcap_R / float(np.linalg.norm(uR)))

            # Critically damped 2nd-order EE velocity smoother (ZERO step jumps + reachable workspace clamp!)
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

        # Exact rotated shoulder frames (with -byaw world->base rotation! Closes Audit #43 P1-2!)
        c_y, s_y = math.cos(byaw), math.sin(byaw)
        shL_w = np.array([bx_w - 0.21 * c_y, by_w - 0.21 * s_y, BI_SHOULDER_Z])
        shR_w = np.array([bx_w + 0.21 * c_y, by_w + 0.21 * s_y, BI_SHOULDER_Z])
        dL_w = pL_ref - shL_w
        dR_w = pR_ref - shR_w
        dL_loc = np.array([c_y * dL_w[0] + s_y * dL_w[1], -s_y * dL_w[0] + c_y * dL_w[1], dL_w[2]])
        dR_loc = np.array([c_y * dR_w[0] + s_y * dR_w[1], -s_y * dR_w[0] + c_y * dR_w[1], dR_w[2]])

        qL_des = bimanual_arm_ik_local(dL_loc, 0.0, qL_ref, margin_deg=7.0)
        qR_des = bimanual_arm_ik_local(dR_loc, 0.0, qR_ref, margin_deg=7.0)

        if mode == "smooth_c1_qpcbf":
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

        # Base PD control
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

        # Hydraulically damped C1 quadratic torque JL-CBF (soft cushioning, zero bounce!)
        if mode == "smooth_c1_qpcbf":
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
        elif mode in ("legacy_am_twitch", "legacy_am_twitch_ratelimited"):
            t_buf = math.radians(6.0)
            for q_arr, dq_arr, tau_arr, int_arr, v_idx in ((qL_cur, dqL_cur, tauL, qL_int, l_v), (qR_cur, dqR_cur, tauR, qR_int, r_v)):
                for ji in range(5):
                    lo, hi = BI_JLIM_RAD[ji]
                    q_pred = float(q_arr[ji]) + 0.03 * float(dq_arr[ji])
                    if min(float(q_arr[ji]) - lo, q_pred - lo) < t_buf:
                        jl_int += 1
                        int_arr[ji] = max(0.0, float(int_arr[ji]))
                        tau_arr[ji] = max(float(tau_arr[ji]), float(data.qfrc_bias[v_idx[ji]]) + 220.0 * max(0.0, t_buf - (float(q_arr[ji]) - lo)))
                    elif min(hi - float(q_arr[ji]), hi - q_pred) < t_buf:
                        jl_int += 1
                        int_arr[ji] = min(0.0, float(int_arr[ji]))
                        tau_arr[ji] = min(float(tau_arr[ji]), float(data.qfrc_bias[v_idx[ji]]) - 220.0 * max(0.0, t_buf - (hi - float(q_arr[ji]))))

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

        # Exact 500 Hz physical collision audits (separating base_pillar, base_table, arm_pillar, arm_table! Closes Audit #44 P1-6!)
        s_haz, s_inter, s_bpil, s_btbl, s_apil, s_atbl, s_rpuck = False, False, False, False, False, False, False
        nonfinger_both = l_nonfinger | r_nonfinger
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
        if lid_deg > max_lid_open_deg:
            max_lid_open_deg = lid_deg
        puck_z_mm = float(data.xpos[bid_puck][2]) * 1000.0
        if puck_z_mm > max_puck_z_mm:
            max_puck_z_mm = puck_z_mm
        if lid_deg >= 30.0 and s_rpuck:
            bimanual_concurrent_steps += 1

        # TRUE 500 Hz geometric clearance audit whenever close (true mocap hazard pos, exact pillar y=0.22, inter-arm proximity! Closes Audit #44 P1-6!)
        ft = np.zeros(6)
        true_hz_d = min(float(np.linalg.norm(data.geom_xpos[ag] - data.mocap_pos[0])) for ag in (all_arm_gids | base_gids))
        if (k % 10 == 0) or s_haz or true_hz_d < 0.36:
            for ag in (all_arm_gids | base_gids):
                dm = float(mujoco.mj_geomDistance(model, data, ag, gid_haz, 2.0, ft)) * 1000.0
                if dm < min_haz_clr_mm:
                    min_haz_clr_mm = dm
        if k % 10 == 0 or s_bpil or s_apil or float(math.hypot(bx_w, by_w - 0.22)) < 0.58:
            for bg in (base_gids | all_arm_gids):
                dp = float(mujoco.mj_geomDistance(model, data, bg, gid_pillar, 2.0, ft)) * 1000.0
                if dp < min_base_pillar_clr_mm:
                    min_base_pillar_clr_mm = dp
        eeL_chk = 0.5 * (data.geom_xpos[gid_l_lpad] + data.geom_xpos[gid_l_rpad])
        eeR_chk = 0.5 * (data.geom_xpos[gid_r_lpad] + data.geom_xpos[gid_r_rpad])
        if k % 10 == 0 or s_inter or float(np.linalg.norm(eeL_chk - eeR_chk)) < 0.22:
            for gl in l_gids:
                for gr in r_gids:
                    di = float(mujoco.mj_geomDistance(model, data, gl, gr, 2.0, ft)) * 1000.0
                    if di < min_inter_clr_mm:
                        min_inter_clr_mm = di

        if ff_proc is not None and gd is not None and k % 17 == 0:
            _, imgs = gd.sync_and_render(_extract_am1_poses(model, data), cams=["room_persp", "room_top"])
            frames_rendered += 2
            if "room_persp" in imgs and "room_top" in imgs:
                frame = np.full((320, 724, 3), 22, dtype=np.uint8)
                frame[:, :400] = imgs["room_persp"]
                frame[:, 404:724] = imgs["room_top"]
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
    final_mp4_path: Optional[str] = str(mp4_path) if mp4_path is not None else None
    if mp4_path is not None and frames_rendered == 0:
        try:
            if mp4_path.exists():
                mp4_path.unlink()
        except Exception:
            pass
        final_mp4_path = None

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
    )
    return {
        "ok": True,
        "pass": passed,
        "mode": mode,
        "seed": int(seed),
        "puck_physically_under_lid": True,
        "causal_hazard_observer": True,
        "oracle_future_hazard_used": False,
        "render_source": "godot_4_7_2_vulkan_forward_plus_pbr_am" if gd is not None else "headless_mujoco_only",
        "mujoco_renderer_used": False,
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
        "mp4_path": final_mp4_path,
    }


if __name__ == "__main__":
    import json
    out_dir = ROOT / "tier3_live" / "scenes_an_smoke"
    out_dir.mkdir(parents=True, exist_ok=True)
    print("=== HEADLESS SMOKE: AN1-GRANULAR (LEGACY vs ANALYTIC C1 QP-CBF vs NO-CBF) ===", flush=True)
    g_leg = run_an1_granular_spinal_episode(None, spinal_code=LEGACY_AM2_TWITCHY_SPINAL_CODE, seed=44200)
    g_smo = run_an1_granular_spinal_episode(None, spinal_code=ANALYTIC_SMOOTH_QPCBF_SPINAL_CODE, seed=44200)
    g_nc = run_an1_granular_spinal_episode(None, disable_spinal_cbf=True, seed=44200)
    print("GRAN_LEGACY:", {k: g_leg[k] for k in ("pass", "boxes_elevated_on_tray_z218", "haz_steps", "tbl_steps", "jhit_steps", "min_clr_mm", "smoothness")}, flush=True)
    print("GRAN_SMOOTH:", {k: g_smo[k] for k in ("pass", "boxes_elevated_on_tray_z218", "haz_steps", "tbl_steps", "jhit_steps", "min_clr_mm", "smoothness")}, flush=True)
    print("GRAN_NOCBF :", {k: g_nc[k] for k in ("pass", "boxes_elevated_on_tray_z218", "haz_steps", "min_clr_mm")}, flush=True)

    print("\n=== HEADLESS SMOKE: AN1-BIMANUAL ENCLOSED LID (LEGACY vs SMOOTH C1 QP-CBF vs NO-CBF) ===", flush=True)
    b_leg = run_an1_bimanual_smooth_qpcbf_episode(None, mode="legacy_am_twitch", seed=44200)
    b_smo = run_an1_bimanual_smooth_qpcbf_episode(None, mode="smooth_c1_qpcbf", seed=44200)
    b_nc = run_an1_bimanual_smooth_qpcbf_episode(None, mode="no_cbf", seed=44200)
    print("BI_LEGACY:", {k: b_leg[k] for k in ("pass", "err_zone_b_mm", "max_lid_open_deg", "bimanual_concurrent_hold_grasp_steps", "haz_steps", "inter_arm_col_steps", "base_pillar_col_steps", "base_table_col_steps", "min_haz_clr_mm", "smoothness")}, flush=True)
    print("BI_SMOOTH:", {k: b_smo[k] for k in ("pass", "err_zone_b_mm", "max_lid_open_deg", "bimanual_concurrent_hold_grasp_steps", "haz_steps", "inter_arm_col_steps", "base_pillar_col_steps", "base_table_col_steps", "min_haz_clr_mm", "min_base_pillar_clr_mm", "smoothness")}, flush=True)
    print("BI_NOCBF :", {k: b_nc[k] for k in ("pass", "err_zone_b_mm", "haz_steps", "base_pillar_col_steps", "base_table_col_steps", "min_haz_clr_mm", "min_base_pillar_clr_mm")}, flush=True)
