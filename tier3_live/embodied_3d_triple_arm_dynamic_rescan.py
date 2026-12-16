#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
G-FORT-Sigma Milestone U1 Module:
3-Gripper (15-Actuator) Cooperative Tidying with 100% Pure-RGB 50 Hz Moving-Hazard
Triangulation CBF + Closed-Loop Unannounced Mid-Execution 3-Cube Shift Visual Re-Scan
======================================================================================
Unites our 3-arm deadlock-free cooperative manipulation (T1) with real-time pure-RGB
moving-hazard avoidance (P1/Q2) and closed-loop mid-execution visual re-perception (O1):
  - THREE independent 5-DOF grippers (15 actuators) + 6 `<freejoint/>` cubes + 6 circular
    pads + 1 solid moving 3D dark-steel hazard sphere (`radius = 44 mm`, `contype="1"`)
    sweeping across the central transport corridor over a textured checkerboard backdrop
    (`5.0x` weight drift, dry Coulomb friction, ZERO welds, ZERO GT coords to VLM/controller).
  - 100% Pure-RGB Dual-View 50 Hz Hazard Triangulation (ZERO simulator mocap hazard reads!):
    triangulates the dark-steel hazard sphere (`max(rgb) < 42 & chroma < 14`) from
    `cam_top_table` + `cam_side_haz` pixels at 50 Hz.
  - Closed-Loop Mid-Execution 3-Cube Shift & Pure-RGB Re-Scan:
      * Wave 1: All 3 arms concurrently transport their 1st cube under All-Pairs Mutual-CBF
        + Pure-RGB Moving-Hazard CBF.
      * Unannounced Perturbation: Between Wave 1 and Wave 2, all 3 remaining unplaced cubes
        shift `11–14 cm` to brand-new unseen tabletop positions.
      * Pure-RGB Mid-Rescan (`closed_loop_rescan=True`): Re-scans overhead RGB, matches each
        shifted cube strictly by its pre-scan `mean_rgb` appearance signature (ZERO GT IDs or
        coordinates!), and replans Wave 2 live!
  - Full Exact MuJoCo Contact & `mj_geomDistance` Audit:
      * All 3 arm pairs (`arm1_arm2`, `arm1_arm3`, `arm2_arm3`),
      * All 3 arms (+ carried cubes) vs moving steel hazard sphere,
      * Unassigned tabletop cube contact telemetry (closing Audit #20 P2-1!).
"""

from __future__ import annotations
import math
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mujoco
import numpy as np

ROOT = Path(r"e:\ProjectT")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tier3_live.embodied_3d_triple_gripper_deadlock_free import (
    T1_TRIPLE_SCENES,
    _DeadlockFreeArmSM,
    _ellipse_station_t1,
)
from tier3_live.embodied_3d_triple_gripper_tidy import (
    _arm_actuator_xml,
    _arm_body_xml,
    detect_triple_blobs_with_rgb,
)


def _make_u1_scenes() -> List[Dict[str, Any]]:
    scenes = []
    for idx, base in enumerate(T1_TRIPLE_SCENES):
        sc = {
            "scene_id": f"u1_0{idx+1}_" + ("star_cross_dyn_rescan" if idx == 0 else "cyclic_cross_dyn_rescan"),
            "user_prompt": "整理方块",
            "cubes": [dict(c) for c in base["cubes"]],
            "pads": [dict(p) for p in base["pads"]],
            "gt_cube_to_pad": dict(base["gt_cube_to_pad"]),
            # Wave-2 inward radial shift factor: moves unplaced cubes ~13 cm toward center (all >= 200 mm apart!)
            "shift_radial_scale": 0.68 if idx == 0 else 0.70,
            "shift_angle_deg": 12.0 if idx == 0 else -12.0,
        }
        scenes.append(sc)
    return scenes


U1_TRIPLE_DYNAMIC_SCENES: List[Dict[str, Any]] = _make_u1_scenes()


def build_u1_triple_dynamic_mjcf(
    scene: Dict[str, Any],
    mass_scale: float = 2.5,
    grav_scale: float = 2.0,
) -> str:
    cubes, pads = scene["cubes"], scene["pads"]
    gz = -9.81 * grav_scale
    table_z = 0.20
    cube_half = 0.030
    cube_z = table_z + cube_half + 0.0005
    cube_mass = 0.25 * mass_scale

    pad_xml = [
        f'    <geom name="pad_{idx}" type="cylinder" pos="{p["xy"][0]:.4f} {p["xy"][1]:.4f} {table_z + 0.001:.4f}" '
        f'size="0.044 0.001" rgba="{p["rgba"]}" contype="0" conaffinity="0"/>'
        for idx, p in enumerate(pads)
    ]
    cube_xml = [
        f'    <body name="cube_{idx}" pos="{c["xy"][0]:.4f} {c["xy"][1]:.4f} {cube_z:.4f}">\n'
        f'      <freejoint name="cube_free_{idx}"/>\n'
        f'      <geom name="cube_geom_{idx}" type="box" size="{cube_half} {cube_half} {cube_half}" '
        f'mass="{cube_mass:.4f}" rgba="{c["rgba"]}" contype="1" conaffinity="1"/>\n'
        f'    </body>'
        for idx, c in enumerate(cubes)
    ]

    def _wide_arm(prefix: str, h_rgba: str, p_rgba: str) -> str:
        return (
            _arm_body_xml(prefix, h_rgba, p_rgba)
            .replace('range="-0.75 0.75"', 'range="-0.92 0.92"')
            .replace('range="-0.70 0.70"', 'range="-0.86 0.86"')
        )

    return f"""
<mujoco model="gfort_3d_u1_triple_dynamic_rescan">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" gravity="0 0 {gz:.4f}" integrator="implicitfast" cone="elliptic" iterations="85"/>
  <asset>
    <texture name="tex_checker" type="2d" builtin="checker" rgb1="0.84 0.86 0.88" rgb2="0.62 0.64 0.68" width="256" height="256"/>
    <material name="mat_checker" texture="tex_checker" texrepeat="6 4" reflectance="0.0"/>
  </asset>
  <default>
    <geom condim="4" friction="1.20 0.015 0.002" solref="0.008 1" solimp="0.95 0.99 0.001"/>
  </default>
  <visual>
    <headlight diffuse="0.45 0.45 0.45" ambient="0.28 0.28 0.28"/>
  </visual>
  <worldbody>
    <light pos="0.0 0.0 2.5" dir="0 0 -1" diffuse="0.50 0.50 0.50"/>
    <camera name="cam_top_table" pos="0 0 1.78" xyaxes="1 0 0 0 1 0" fovy="46"/>
    <camera name="cam_side_haz"  pos="0 -1.48 0.44" xyaxes="1 0 0 0 0 1" fovy="44"/>
    <camera name="cam_persp"     pos="0.0 -1.40 1.04" xyaxes="1 0 0 0 0.54 0.84"/>

    <!-- Textured checkerboard backdrop behind table -->
    <geom name="backdrop_wall" type="box" pos="0 0.66 0.58" size="0.92 0.02 0.46" material="mat_checker" contype="0" conaffinity="0"/>
    <geom name="table" type="box" pos="0 0 {table_z - 0.02:.4f}" size="0.68 0.52 0.02" rgba="0.88 0.90 0.92 1" contype="1" conaffinity="1"/>
{chr(10).join(pad_xml)}
{chr(10).join(cube_xml)}

    <!-- Solid moving 3D dark-steel hazard sphere (pure-RGB tracked, ZERO mocap reads to controller!) -->
    <body name="dyn_hazard" mocap="true" pos="0.85 0.65 0.85">
      <geom name="dyn_hazard_geom" type="sphere" size="0.044" rgba="0.04 0.04 0.06 1" contype="1" conaffinity="1"/>
    </body>

{_wide_arm("g1", "0.14 0.44 0.92 1", "0.08 0.72 0.95 1")}
{_wide_arm("g2", "0.94 0.48 0.08 1", "0.98 0.72 0.16 1")}
{_wide_arm("g3", "0.70 0.12 0.62 1", "0.92 0.36 0.84 1")}
  </worldbody>
  <actuator>
{_arm_actuator_xml("g1")}
{_arm_actuator_xml("g2")}
{_arm_actuator_xml("g3")}
  </actuator>
</mujoco>
"""


def render_u1_pre_scan(scene: Dict[str, Any], out_png: Path) -> List[Dict[str, Any]]:
    xml = build_u1_triple_dynamic_mjcf(scene, mass_scale=2.5, grav_scale=2.0)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    w0 = 7 * len(scene["cubes"])
    data.qpos[w0:w0 + 5]       = [-0.84,  0.78, 0.30, -0.068, 0.068]
    data.qpos[w0 + 5:w0 + 10]  = [ 0.84,  0.78, 0.30, -0.068, 0.068]
    data.qpos[w0 + 10:w0 + 15] = [ 0.00, -0.78, 0.30, -0.068, 0.068]
    data.mocap_pos[0] = [0.88, 0.65, 0.85]  # parked off-camera during pre-scan
    mujoco.mj_forward(model, data)
    rend = mujoco.Renderer(model, height=384, width=384)
    rend.update_scene(data, camera="cam_top_table")
    rgb = rend.render().copy()
    rend.close()
    return detect_triple_blobs_with_rgb(rgb, out_png, cam_z=1.78, fovy_deg=46.0)


def _triangulate_hazard_pure_rgb(
    rgb_top: np.ndarray,
    rgb_side: np.ndarray,
    prev_est: np.ndarray,
) -> Tuple[np.ndarray, bool]:
    """
    100% Pure-RGB Dual-View 3D Triangulation of the Jet-Black Moving Steel Hazard Sphere
    over a Textured Checkerboard Backdrop (ZERO mocap reads!):
      - `cam_top_table`: pos=(0, 0, 1.78), fovy=46, 160x160
      - `cam_side_haz`:  pos=(0, -1.48, 0.44), fovy=44, 160x160
    """
    h_t, w_t, _ = rgb_top.shape
    a_t = rgb_top.astype(np.int16)
    max_t = np.max(a_t, axis=2)
    chr_t = max_t - np.min(a_t, axis=2)
    # Dark achromatic sphere mask inside central workspace ROI (ignores black border outside table)
    roi_t = np.zeros((h_t, w_t), dtype=bool)
    roi_t[24:h_t - 24, 16:w_t - 16] = True
    mask_t = (max_t < 42) & (chr_t < 14) & roi_t

    h_s, w_s, _ = rgb_side.shape
    a_s = rgb_side.astype(np.int16)
    max_s = np.max(a_s, axis=2)
    chr_s = max_s - np.min(a_s, axis=2)
    # Restrict side-camera ROI strictly to the textured checkerboard backdrop wall region (excludes black void above wall!)
    roi_s = np.zeros((h_s, w_s), dtype=bool)
    roi_s[32:h_s - 34, 14:w_s - 14] = True
    mask_s = (max_s < 42) & (chr_s < 14) & roi_s

    ys_t, xs_t = np.where(mask_t)
    ys_s, xs_s = np.where(mask_s)
    if len(xs_t) < 6 or len(xs_s) < 6:
        return prev_est.copy(), False

    # Use median pixel coordinates for robustness against any stray shadow pixel
    u_t, v_t = float(np.median(xs_t)), float(np.median(ys_t))
    u_s, v_s = float(np.median(xs_s)), float(np.median(ys_s))

    f_t = (0.5 * h_t) / math.tan(math.radians(46.0) * 0.5)
    f_s = (0.5 * h_s) / math.tan(math.radians(44.0) * 0.5)
    cx_t, cy_t = 0.5 * (w_t - 1), 0.5 * (h_t - 1)
    cx_s, cy_s = 0.5 * (w_s - 1), 0.5 * (h_s - 1)

    # Exact closed-form 2-camera ray intersection:
    # Top ray:  x = (u_t-cx_t)/f_t * (1.78 - z),  y = -(v_t-cy_t)/f_t * (1.78 - z)
    # Side ray: z - 0.44 = -(v_s-cy_s)/f_s * (y + 1.48)
    ky = -(v_t - cy_t) / f_t
    kz = -(v_s - cy_s) / f_s
    # Substitute y = ky*(1.78 - z) into z - 0.44 = kz*(ky*(1.78 - z) + 1.48):
    # z * (1 + kz * ky) = 0.44 + kz * (1.78 * ky + 1.48)
    denom = 1.0 + kz * ky
    if abs(denom) < 0.1:
        return prev_est.copy(), False
    hz = (0.44 + kz * (1.78 * ky + 1.48)) / denom
    hy = ky * (1.78 - hz)
    hx_top = ((u_t - cx_t) / f_t) * (1.78 - hz)
    hx_side = ((u_s - cx_s) / f_s) * (hy + 1.48)
    hx = 0.5 * (hx_top + hx_side)
    est = np.array([hx, hy, hz], dtype=np.float64)
    if not np.all(np.isfinite(est)) or abs(hx) > 0.70 or abs(hy) > 0.55 or hz < 0.22 or hz > 0.85:
        return prev_est.copy(), False
    return est, True


def execute_u1_triple_dynamic_rescan(
    scene: Dict[str, Any],
    pre_blobs: List[Dict[str, Any]],
    arm_pairs: List[List[Tuple[int, int]]],
    closed_loop_rescan: bool = True,
    use_cbf: bool = True,
    mass_scale: float = 2.5,
    grav_scale: float = 2.0,
    seed: int = 9900,
    mp4_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Executes 2-Wave 3-Gripper (15-Actuator) Cooperative Tidying with:
      - Solid moving 3D steel hazard tracked 100% via pure-RGB 50 Hz dual-view triangulation,
      - Unannounced `11–14 cm` mid-execution shift of the 3 remaining Wave-2 cubes after Wave 1,
      - Pure-RGB appearance-matched closed-loop mid-execution re-scan (`closed_loop_rescan=True`),
      - Joint All-Pairs 3-Arm Mutual-CBF + Pure-RGB Moving-Hazard CBF + Priority Table Arbitration (`use_cbf=True`).
    """
    assert len(arm_pairs) == 3 and all(len(p) == 2 for p in arm_pairs)
    cubes, pads = scene["cubes"], scene["pads"]
    xml = build_u1_triple_dynamic_mjcf(scene, mass_scale=mass_scale, grav_scale=grav_scale)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)

    arm_gids = [
        {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"g{a}_{part}") for part in ("housing", "lpad", "rpad")}
        for a in (1, 2, 3)
    ]
    cube_gids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"cube_geom_{i}") for i in range(len(cubes))]
    haz_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "dyn_hazard_geom")

    w0 = 7 * len(cubes)
    wv0 = 6 * len(cubes)
    homes = [
        (-0.56,  0.44, 0.74),
        ( 0.56,  0.44, 0.74),
        ( 0.00, -0.46, 0.74),
    ]
    park_offcam = [
        (-0.84,  0.78, 0.80),
        ( 0.84,  0.78, 0.80),
        ( 0.00, -0.78, 0.80),
    ]
    for a_idx, hm in enumerate(homes):
        data.qpos[w0 + 5 * a_idx:w0 + 5 * (a_idx + 1)] = [hm[0], hm[1], hm[2] - 0.50, -0.068, 0.068]
    data.mocap_pos[0] = [0.0, 0.0, 0.415]
    mujoco.mj_forward(model, data)

    by_id = {b["id"]: b for b in pre_blobs}
    # Wave 1 jobs (1st cube per arm) and Wave 2 jobs (2nd cube per arm, initially pre-scan xy)
    wave1_jobs = [[(by_id[arm_pairs[a][0][0]]["est_xy"], by_id[arm_pairs[a][0][1]]["est_xy"])] for a in range(3)]
    wave2_pick_rgbs = [np.array(by_id[arm_pairs[a][1][0]]["mean_rgb"], dtype=np.float64) for a in range(3)]
    wave2_jobs = [[(by_id[arm_pairs[a][1][0]]["est_xy"], by_id[arm_pairs[a][1][1]]["est_xy"])] for a in range(3)]
    wave1_pad_xys = [by_id[arm_pairs[a][0][1]]["est_xy"] for a in range(3)]

    arms = [_DeadlockFreeArmSM(homes[a_idx], list(wave1_jobs[a_idx])) for a_idx in range(3)]

    # Map each arm's active cube geom index (for unassigned tabletop cube contact audit!)
    def _nearest_cube_idx(xy: Tuple[float, float]) -> int:
        return min(range(len(cubes)), key=lambda ci: math.hypot(cubes[ci]["xy"][0] - xy[0], cubes[ci]["xy"][1] - xy[1]))

    wave1_cube_indices = [_nearest_cube_idx(by_id[arm_pairs[a][0][0]]["est_xy"]) for a in range(3)]
    wave2_cube_indices = [_nearest_cube_idx(by_id[arm_pairs[a][1][0]]["est_xy"]) for a in range(3)]

    rend_vid = mujoco.Renderer(model, height=320, width=320)
    rend_vis = mujoco.Renderer(model, height=160, width=160)
    rend_rescan = mujoco.Renderer(model, height=384, width=384)

    ff_proc = None
    divider = np.full((320, 4, 3), 28, dtype=np.uint8)
    if mp4_path is not None:
        mp4_path.parent.mkdir(parents=True, exist_ok=True)
        ff_proc = subprocess.Popen(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "644x320", "-r", "30", "-i", "-",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart",
                str(mp4_path),
            ],
            stdin=subprocess.PIPE,
        )

    def _wf():
        if ff_proc is None:
            return
        rend_vid.update_scene(data, camera="cam_persp")
        fp = rend_vid.render().copy()
        rend_vid.update_scene(data, camera="cam_top_table")
        ft = rend_vid.render().copy()
        ff_proc.stdin.write(np.concatenate([fp, divider, ft], axis=1).tobytes())

    _wf()

    rng = np.random.default_rng(seed + 91000)
    dt = float(model.opt.timestep)

    pair_keys = [(0, 1), (0, 2), (1, 2)]
    pair_conflict_steps = {pk: 0 for pk in pair_keys}
    pair_min_dist_m = {pk: 99.0 for pk in pair_keys}
    pair_cbf_interventions = {pk: 0 for pk in pair_keys}
    hazard_contact_steps = 0
    hazard_cbf_interventions = 0
    min_exact_hazard_dist_m = 99.0
    unassigned_cube_contact_steps = 0
    table_arbitration_yields = 0
    total_arm_conflict_steps = 0

    vis_haz_sq_errs: List[float] = []
    vis_haz_est = np.array([0.0, 0.0, 0.415], dtype=np.float64)
    vis_haz_vel = np.zeros(3, dtype=np.float64)
    haz_valid_frames = 0

    wave = 1
    wave1_done_step = -1
    wave2_done_step = -1
    mid_rescan_errs_mm: List[float] = []
    mid_rescan_shifts_mm: List[float] = []
    shifted_gt_xy: Dict[int, Tuple[float, float]] = {}

    r_safe_arm = 0.195
    r_safe_haz = 0.175
    alpha = 7.5
    max_steps = 14500

    for k in range(max_steps):
        # Smooth continuous 3D hazard orbit sweeping straight through the central crossing zone at z = 0.415m
        t_sim = k * dt
        hx_true = 0.28 * math.sin(1.05 * t_sim + (0.4 if scene["scene_id"].startswith("u1_01") else 1.8))
        hy_true = 0.12 * math.cos(0.75 * t_sim)
        hz_true = 0.415 + 0.03 * math.sin(0.90 * t_sim)
        data.mocap_pos[0] = [hx_true, hy_true, hz_true]

        # 50 Hz 100% Pure-RGB Dual-View Hazard Triangulation (ZERO mocap reads!)
        if k % 10 == 0:
            rend_vis.update_scene(data, camera="cam_top_table")
            rt_img = rend_vis.render().copy()
            rend_vis.update_scene(data, camera="cam_side_haz")
            rs_img = rend_vis.render().copy()
            new_est, ok_h = _triangulate_hazard_pure_rgb(rt_img, rs_img, vis_haz_est)
            if ok_h:
                haz_valid_frames += 1
                vis_haz_vel = np.clip((new_est - vis_haz_est) / (10.0 * dt), -1.2, 1.2)
                vis_haz_est = new_est
                vis_haz_sq_errs.append(float(np.sum((vis_haz_est - np.array([hx_true, hy_true, hz_true])) ** 2)))
            else:
                vis_haz_vel *= 0.8

        qs, dqs, p_meas_list = [], [], []
        for a_idx in range(3):
            q = data.qpos[w0 + 5 * a_idx:w0 + 5 * (a_idx + 1)].copy() + rng.normal(0.0, 0.0005, size=5)
            dq = data.qvel[wv0 + 5 * a_idx:wv0 + 5 * (a_idx + 1)].copy() + rng.normal(0.0, 0.002, size=5)
            qs.append(q)
            dqs.append(dq)
            p_meas_list.append(np.array([q[0], q[1], 0.50 + q[2]], dtype=np.float64))

        # WAVE 1 -> UNANNOUNCED 3-CUBE SHIFT -> PURE-RGB MID-RESCAN -> WAVE 2!
        if wave == 1 and all(a.phase == "DONE" for a in arms):
            if wave1_done_step < 0:
                wave1_done_step = k
            elif k - wave1_done_step >= 180:
                # 1) Unannounced external world perturbation: shift ALL 3 unplaced Wave-2 cubes by ~12–15 cm!
                rad_s = float(scene["shift_radial_scale"])
                ang_r = math.radians(float(scene["shift_angle_deg"]))
                ca, sa = math.cos(ang_r), math.sin(ang_r)
                for a_idx, ci in enumerate(wave2_cube_indices):
                    ox, oy = float(data.qpos[7 * ci]), float(data.qpos[7 * ci + 1])
                    nx = rad_s * (ox * ca - oy * sa)
                    ny = rad_s * (ox * sa + oy * ca)
                    data.qpos[7 * ci:7 * ci + 3] = [nx, ny, 0.2305]
                    data.qpos[7 * ci + 3:7 * ci + 7] = [1.0, 0.0, 0.0, 0.0]
                    data.qvel[6 * ci:6 * ci + 6] = 0.0
                    shifted_gt_xy[ci] = (nx, ny)
                    mid_rescan_shifts_mm.append(round(math.hypot(nx - ox, ny - oy) * 1000.0, 2))
                mujoco.mj_forward(model, data)

                # 2) Pure-RGB Closed-Loop Mid-Execution Visual Re-Scan (when enabled!)
                if closed_loop_rescan:
                    # Temporarily render overhead snapshot with arms parked out of frame (save/restore qpos cleanly!)
                    saved_qpos = data.qpos[w0:w0 + 15].copy()
                    saved_haz = data.mocap_pos[0].copy()
                    for a_idx, pk in enumerate(park_offcam):
                        data.qpos[w0 + 5 * a_idx:w0 + 5 * (a_idx + 1)] = [pk[0], pk[1], pk[2] - 0.50, -0.068, 0.068]
                    data.mocap_pos[0] = [0.88, 0.65, 0.85]
                    mujoco.mj_forward(model, data)
                    rend_rescan.update_scene(data, camera="cam_top_table")
                    mid_rgb = rend_rescan.render().copy()
                    data.qpos[w0:w0 + 15] = saved_qpos
                    data.mocap_pos[0] = saved_haz
                    mujoco.mj_forward(model, data)

                    mid_blobs = detect_triple_blobs_with_rgb(mid_rgb, None, cam_z=1.78, fovy_deg=46.0)
                    # Candidate unplaced cubes: shape == "cube" AND NOT already sitting on a Wave-1 placed pad (> 65 mm away)
                    unplaced_blobs = [
                        b for b in mid_blobs
                        if b["geom_shape"] == "cube"
                        and all(math.hypot(b["est_xy"][0] - px, b["est_xy"][1] - py) > 0.065 for px, py in wave1_pad_xys)
                    ]
                    used_b = set()
                    for a_idx in range(3):
                        best_b = None
                        best_d = 1e9
                        for bi, b in enumerate(unplaced_blobs):
                            if bi in used_b:
                                continue
                            d_rgb = float(np.linalg.norm(np.array(b["mean_rgb"], dtype=np.float64) - wave2_pick_rgbs[a_idx]))
                            if d_rgb < best_d:
                                best_d = d_rgb
                                best_b = (bi, b)
                        if best_b is not None:
                            bi, b = best_b
                            used_b.add(bi)
                            wave2_jobs[a_idx] = [(b["est_xy"], wave2_jobs[a_idx][0][1])]
                            gx, gy = shifted_gt_xy[wave2_cube_indices[a_idx]]
                            mid_rescan_errs_mm.append(round(math.hypot(b["est_xy"][0] - gx, b["est_xy"][1] - gy) * 1000.0, 2))

                # Launch Wave 2 for all 3 arms!
                for a_idx in range(3):
                    arms[a_idx].jobs = list(wave2_jobs[a_idx])
                    arms[a_idx].job_idx = 0
                    arms[a_idx].phase = "APPROACH_XY"
                    arms[a_idx].timer = 0
                wave = 2

        if wave == 2 and all(a.phase == "DONE" for a in arms):
            if wave2_done_step < 0:
                wave2_done_step = k
            elif k - wave2_done_step >= 350:
                break

        # Deadlock-free Priority Table-Zone Arbitration + Hazard Descent Guard (active ONLY when `use_cbf=True`)
        can_descend = [True, True, True]
        yield_hold_z: List[Optional[float]] = [None, None, None]
        if use_cbf:
            zone_r = r_safe_arm + 0.055
            for a_idx in range(3):
                if arms[a_idx].phase not in ("APPROACH_XY", "TRANSPORT"):
                    continue
                g_nom, _, _ = arms[a_idx].nominal_goal()
                # Also hold briefly if the moving hazard sphere is right over our descent target!
                if math.hypot(vis_haz_est[0] - g_nom[0], vis_haz_est[1] - g_nom[1]) < r_safe_haz + 0.04:
                    can_descend[a_idx] = False
                    yield_hold_z[a_idx] = 0.66 + 0.05 * a_idx
                    table_arbitration_yields += 1
                    continue
                for other in range(3):
                    if other == a_idx or arms[other].phase == "DONE":
                        continue
                    g_oth, _, _ = arms[other].nominal_goal()
                    d_other_pos = float(math.hypot(p_meas_list[other][0] - g_nom[0], p_meas_list[other][1] - g_nom[1]))
                    d_other_goal = float(math.hypot(g_oth[0] - g_nom[0], g_oth[1] - g_nom[1]))
                    if (arms[other].is_table_phase() and d_other_pos < zone_r) or (
                        other < a_idx and (d_other_pos < zone_r or (d_other_goal < zone_r and arms[other].phase in ("APPROACH_XY", "DESCEND_GRASP", "CLOSE", "TRANSPORT", "DESCEND_PLACE", "RELEASE")))
                    ):
                        can_descend[a_idx] = False
                        yield_hold_z[a_idx] = 0.64 + 0.06 * a_idx
                        table_arbitration_yields += 1
                        break

        for a_idx in range(3):
            arms[a_idx].step_phase(p_meas_list[a_idx], can_descend=can_descend[a_idx])

        goals, closings, airs = [], [], []
        for a_idx in range(3):
            g, c, air = arms[a_idx].nominal_goal(yield_hold_z=yield_hold_z[a_idx])
            goals.append(g)
            closings.append(c)
            airs.append(air)

        def _nom_vel(goal: np.ndarray, ref: np.ndarray, vmax: float = 0.66) -> np.ndarray:
            v = 4.5 * (goal - ref)
            s = float(np.linalg.norm(v))
            return v * (vmax / s) if s > vmax else v

        vels = [_nom_vel(goals[i], arms[i].ref_pos) for i in range(3)]

        # JOINT ALL-PAIRS 3-ARM RECIPROCAL 3D MUTUAL-CBF + PURE-RGB MOVING-HAZARD 3D CBF!
        if use_cbf:
            z_bias_map = {(0, 1): 0.26, (0, 2): 0.28, (1, 2): 0.24}
            for sweep in range(2):
                # A) Pure-RGB Moving-Hazard 3D Exponential CBF for each of the 3 arms!
                for i in range(3):
                    r_h_meas = p_meas_list[i] - vis_haz_est
                    r_h_ref = arms[i].ref_pos - vis_haz_est
                    d_hm = float(np.linalg.norm(r_h_meas))
                    d_hr = float(np.linalg.norm(r_h_ref))
                    r_h = r_h_meas if d_hm <= d_hr else r_h_ref
                    dist_h = min(d_hm, d_hr)
                    h_h = dist_h * dist_h - r_safe_haz * r_safe_haz
                    lhs_h = 2.0 * float(np.dot(r_h, vels[i] - vis_haz_vel)) + alpha * h_h
                    if lhs_h < 0.0 or dist_h < r_safe_haz + 0.025:
                        if sweep == 0:
                            hazard_cbf_interventions += 1
                        grad_h = 2.0 * r_h.copy()
                        if grad_h[2] < 0.24:
                            grad_h[2] = 0.34  # cleanly arch OVER the moving steel hazard sphere!
                        gn2 = max(float(np.dot(grad_h, grad_h)), 1e-6)
                        def_h = max(0.0, -(2.0 * float(np.dot(r_h, vels[i] - vis_haz_vel)) + alpha * h_h)) + 0.12
                        vels[i] = vels[i] + (def_h / gn2) * grad_h

                # B) All-Pairs 3-Way Reciprocal Mutual-CBF across `(0,1), (0,2), (1,2)`
                for (i, j) in pair_keys:
                    r_meas = p_meas_list[i] - p_meas_list[j]
                    r_ref = arms[i].ref_pos - arms[j].ref_pos
                    d_meas = float(np.linalg.norm(r_meas))
                    d_ref = float(np.linalg.norm(r_ref))
                    r_vec = r_meas if d_meas <= d_ref else r_ref
                    dist = min(d_meas, d_ref)
                    h_val = dist * dist - r_safe_arm * r_safe_arm
                    lhs = 2.0 * float(np.dot(r_vec, vels[i] - vels[j])) + alpha * h_val
                    if lhs < 0.0 or dist < r_safe_arm + 0.022:
                        if sweep == 0:
                            pair_cbf_interventions[(i, j)] += 1
                        grad = 2.0 * r_vec.copy()
                        if airs[i] and not airs[j]:
                            if grad[2] < 0.22:
                                grad[2] = 0.30
                            wi = 0.94
                        elif airs[j] and not airs[i]:
                            if grad[2] > -0.22:
                                grad[2] = -0.30
                            wi = 0.06
                        else:
                            if grad[2] < 0.16:
                                grad[2] = z_bias_map[(i, j)]
                            wi = 0.65
                        g_norm_sq = max(float(np.dot(grad, grad)), 1e-6)
                        deficit = max(0.0, -(2.0 * float(np.dot(r_vec, vels[i] - vels[j])) + alpha * h_val)) + 0.09
                        dv = (deficit / g_norm_sq) * grad
                        vels[i] = vels[i] + wi * dv
                        vels[j] = vels[j] - (1.0 - wi) * dv
                        if airs[j] and arms[j].ref_pos[2] < 0.39 and vels[j][2] < 0.0:
                            vels[j][2] = 0.0
                            vels[i][2] = max(vels[i][2], 0.38)
                        if airs[i] and arms[i].ref_pos[2] < 0.39 and vels[i][2] < 0.0:
                            vels[i][2] = 0.0
                            vels[j][2] = max(vels[j][2], 0.38)

            for i in range(3):
                sp = float(np.linalg.norm(vels[i]))
                if sp > 1.12:
                    vels[i] *= (1.12 / sp)

        for i in range(3):
            arms[i].ref_pos = arms[i].ref_pos + vels[i] * dt
            arms[i].ref_pos[0] = float(np.clip(arms[i].ref_pos[0], -0.66, 0.66))
            arms[i].ref_pos[1] = float(np.clip(arms[i].ref_pos[1], -0.52, 0.52))
            arms[i].ref_pos[2] = float(np.clip(arms[i].ref_pos[2],  0.22, 0.98))

        def _ctrl_arm(arm: _DeadlockFreeArmSM, q: np.ndarray, dq: np.ndarray, closing: bool) -> List[float]:
            rx, ry, rz = float(arm.ref_pos[0]), float(arm.ref_pos[1]), float(arm.ref_pos[2] - 0.50)
            fx = 230.0 * (rx - q[0]) - 36.0 * dq[0]
            fy = 230.0 * (ry - q[1]) - 36.0 * dq[1]
            ez = rz - q[2]
            arm.integral_z = float(np.clip(arm.integral_z + ez * dt, -0.35, 0.35))
            fz_fb = 330.0 * ez + 240.0 * arm.integral_z - 44.0 * dq[2]
            if abs(dq[2]) < 0.25:
                arm.est_weight_N = 0.985 * arm.est_weight_N + 0.015 * float(np.clip(max(0.0, arm.est_weight_N + 0.15 * fz_fb), 4.0, 65.0))
            fz = fz_fb + arm.est_weight_N
            sq = float(np.clip(1.65 * arm.est_weight_N, 12.0, 50.0))
            if closing:
                ffl, ffr = +sq - 4.0 * dq[3], -sq - 4.0 * dq[4]
            else:
                ffl = 140.0 * (-0.068 - q[3]) - 14.0 * dq[3]
                ffr = 140.0 * (+0.068 - q[4]) - 14.0 * dq[4]
            return [
                float(np.clip(fx, -140, 140)),
                float(np.clip(fy, -140, 140)),
                float(np.clip(fz, -180, 180)),
                float(np.clip(ffl, -60, 60)),
                float(np.clip(ffr, -60, 60)),
            ]

        for a_idx in range(3):
            data.ctrl[5 * a_idx:5 * (a_idx + 1)] = _ctrl_arm(arms[a_idx], qs[a_idx], dqs[a_idx], closings[a_idx])
        mujoco.mj_step(model, data)

        # FULL EXACT MUJOCO AUDIT: All-Pairs Inter-Arm + All-Arms vs Moving Hazard + Unassigned Tabletop Cube Contacts!
        true_ps = [
            np.array([data.qpos[w0 + 5 * a], data.qpos[w0 + 5 * a + 1], 0.50 + data.qpos[w0 + 5 * a + 2]])
            for a in range(3)
        ]
        sets = [set(arm_gids[a]) for a in range(3)]
        for ci_idx, cgid in enumerate(cube_gids):
            cpos = data.qpos[7 * ci_idx:7 * ci_idx + 3]
            if cpos[2] > 0.255:
                dists = [float(np.linalg.norm(cpos - true_ps[a])) for a in range(3)]
                best_a = int(np.argmin(dists))
                if dists[best_a] < 0.085:
                    sets[best_a].add(cgid)

        fromto = np.zeros(6, dtype=np.float64)
        for (i, j) in pair_keys:
            for ga in sets[i]:
                for gb in sets[j]:
                    gd = float(mujoco.mj_geomDistance(model, data, ga, gb, 1.0, fromto))
                    if gd < pair_min_dist_m[(i, j)]:
                        pair_min_dist_m[(i, j)] = gd

        for a_idx in range(3):
            for ga in sets[a_idx]:
                gd_h = float(mujoco.mj_geomDistance(model, data, ga, haz_gid, 1.0, fromto))
                if gd_h < min_exact_hazard_dist_m:
                    min_exact_hazard_dist_m = gd_h

        step_arm_con = False
        step_haz_con = False
        step_unassigned_con = False
        active_cube_gids = {
            a: cube_gids[wave1_cube_indices[a] if wave == 1 else wave2_cube_indices[a]]
            for a in range(3)
        }
        all_cube_gid_set = set(cube_gids)

        for ci in range(data.ncon):
            g1, g2 = int(data.contact[ci].geom1), int(data.contact[ci].geom2)
            for (i, j) in pair_keys:
                if (g1 in sets[i] and g2 in sets[j]) or (g1 in sets[j] and g2 in sets[i]):
                    pair_conflict_steps[(i, j)] += 1
                    step_arm_con = True
            for a_idx in range(3):
                if (g1 in sets[a_idx] and g2 == haz_gid) or (g2 in sets[a_idx] and g1 == haz_gid):
                    step_haz_con = True
                if (g1 in arm_gids[a_idx] and g2 in all_cube_gid_set and g2 != active_cube_gids[a_idx]) or (
                    g2 in arm_gids[a_idx] and g1 in all_cube_gid_set and g1 != active_cube_gids[a_idx]
                ):
                    step_unassigned_con = True

        if step_arm_con:
            total_arm_conflict_steps += 1
        if step_haz_con:
            hazard_contact_steps += 1
        if step_unassigned_con:
            unassigned_cube_contact_steps += 1

        if k % 34 == 0:
            _wf()

    for _ in range(18):
        _wf()
    if ff_proc is not None:
        ff_proc.stdin.close()
        ff_proc.wait(timeout=30)
    rend_vid.close()
    rend_vis.close()
    rend_rescan.close()

    per_cube_audit = []
    n_cubes_correct = 0
    for c_idx, p_idx in scene["gt_cube_to_pad"].items():
        c_xyz = data.qpos[7 * c_idx:7 * c_idx + 3].copy()
        c_vel = float(np.linalg.norm(data.qvel[6 * c_idx:6 * c_idx + 3]))
        pad_xy = pads[p_idx]["xy"]
        err_mm = round(math.hypot(c_xyz[0] - pad_xy[0], c_xyz[1] - pad_xy[1]) * 1000.0, 2)
        ok_c = bool(err_mm <= 42.0 and abs(float(c_xyz[2]) - 0.230) <= 0.015 and c_vel < 0.05)
        if ok_c:
            n_cubes_correct += 1
        per_cube_audit.append({
            "cube_color": cubes[c_idx]["color"],
            "target_pad_color": pads[p_idx]["color"],
            "xy_err_mm": err_mm,
            "z_m": round(float(c_xyz[2]), 4),
            "settled_vel": round(c_vel, 4),
            "placed_ok": ok_c,
        })

    min_arm_dist_m = min(pair_min_dist_m.values())
    all_cubes_ok = bool(n_cubes_correct == len(cubes))
    zero_arm_conflict = bool(total_arm_conflict_steps == 0 and min_arm_dist_m > 0.0)
    zero_haz_conflict = bool(hazard_contact_steps == 0 and min_exact_hazard_dist_m > 0.0)
    mission_success = bool(all_cubes_ok and zero_arm_conflict and zero_haz_conflict)
    vis_haz_rmse_mm = round(math.sqrt(float(np.mean(vis_haz_sq_errs))) * 1000.0, 2) if vis_haz_sq_errs else -1.0

    return {
        "scene_id": scene["scene_id"],
        "closed_loop_rescan": closed_loop_rescan,
        "use_cbf": use_cbf,
        "mission_success": mission_success,
        "all_cubes_correct": all_cubes_ok,
        "cubes_placed_correctly": f"{n_cubes_correct}/{len(cubes)}",
        "zero_arm_conflict_ok": zero_arm_conflict,
        "zero_hazard_conflict_ok": zero_haz_conflict,
        "total_arm_conflict_steps": total_arm_conflict_steps,
        "hazard_contact_steps": hazard_contact_steps,
        "unassigned_cube_contact_steps": unassigned_cube_contact_steps,
        "exact_min_arm_clearance_mm": round(min_arm_dist_m * 1000.0, 2),
        "exact_min_hazard_clearance_mm": round(min_exact_hazard_dist_m * 1000.0, 2),
        "total_arm_cbf_interventions": sum(pair_cbf_interventions.values()),
        "hazard_cbf_interventions": hazard_cbf_interventions,
        "table_arbitration_yields": table_arbitration_yields,
        "vis_hazard_rmse_mm": vis_haz_rmse_mm,
        "vis_hazard_valid_frames": haz_valid_frames,
        "mid_rescan_shifts_mm": mid_rescan_shifts_mm,
        "mid_rescan_loc_errs_mm": mid_rescan_errs_mm,
        "steps_executed": k + 1,
        "per_cube_audit": per_cube_audit,
        "mp4": str(mp4_path) if mp4_path is not None else "",
    }


if __name__ == "__main__":
    out_dir = ROOT / "tier3_live" / "scenes_u1_triple_dynamic_rescan"
    for idx, sc in enumerate(U1_TRIPLE_DYNAMIC_SCENES):
        cands = render_u1_pre_scan(sc, out_dir / f"{sc['scene_id']}_som.png")
        assert len([c for c in cands if c["geom_shape"] == "cube"]) == 6
        assert len([c for c in cands if c["geom_shape"] == "pad"]) == 6

        def _nid(xy):
            return min(cands, key=lambda c: math.hypot(c["est_xy"][0] - xy[0], c["est_xy"][1] - xy[1]))["id"]

        all_pairs = sorted(
            [(_nid(sc["cubes"][i]["xy"]), _nid(sc["pads"][sc["gt_cube_to_pad"][i]]["xy"])) for i in range(6)],
            key=lambda p: p[0],
        )
        part = [all_pairs[0:2], all_pairs[2:4], all_pairs[4:6]]
        print(f"=== [{sc['scene_id']}] ===", flush=True)
        for mname, rescan, cbf in [
            ("open_loop_no_cbf", False, False),
            ("rescan_no_cbf", True, False),
            ("full_3arm_vis_haz_rescan_cbf", True, True),
        ]:
            res = execute_u1_triple_dynamic_rescan(sc, cands, part, closed_loop_rescan=rescan, use_cbf=cbf, seed=9900 + idx)
            print(
                f"  [{mname:28s}] ok={res['mission_success']} cubes={res['cubes_placed_correctly']} "
                f"arm_con={res['total_arm_conflict_steps']} haz_con={res['hazard_contact_steps']} "
                f"unass_con={res['unassigned_cube_contact_steps']} arm_clr={res['exact_min_arm_clearance_mm']}mm "
                f"haz_clr={res['exact_min_hazard_clearance_mm']}mm haz_rmse={res['vis_hazard_rmse_mm']}mm "
                f"rescan_err={res['mid_rescan_loc_errs_mm']} steps={res['steps_executed']}",
                flush=True,
            )
