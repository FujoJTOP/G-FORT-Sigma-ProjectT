#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
G-FORT-Sigma Milestone K++: Closed-Loop Pure-RGB Vision-Guided 3D Physical Pick-and-Place (MuJoCo 4.1.0)
========================================================================================================
Breaks the "known pick/target coordinates" limitation we honestly disclosed in Milestone K+:
  - The manipulation controller receives ZERO ground-truth cube `(cx, cy)` or target `(tx, ty)` coordinates!
  - Step 1 (Pre-Grasp Pure-RGB Perception): Renders an overhead calibrated MuJoCo 4.1.0 RGB image (`320x320`)
    from `cam_top_table`, segments the orange 6-DOF cube & green target pad purely from RGB pixels, and
    back-projects pixel centroids through the calibrated pinhole camera model to estimate `(est_cx, est_cy)`
    and `(est_tx, est_ty)`!
  - Step 2 (Contact-Rich 6-DOF Dry-Friction Execution under 5.0x Weight Drift): Runs the real MuJoCo 4.1.0
    force-actuated parallel-jaw gripper (ZERO weld hacks, noisy joint encoders `sigma_q=5e-4, sigma_dq=2e-3`)
    driven STRICTLY by the vision-estimated `(est_cx, est_cy, est_tx, est_ty)`!
  - Step 3 (Post-Release Pure-RGB Visual Verification): Renders a post-retract overhead RGB image and
    verifies placement completion strictly from RGB pixels (orange cube centroid aligns with green pad)!
"""

from __future__ import annotations
import json
import math
import random
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mujoco
import numpy as np
from PIL import Image

ROOT = Path(r"e:\ProjectT")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tier3_live.embodied_3d_manipulation_mujoco import simulate_3d_pick_place_episode


def build_vision_pick_place_mjcf(
    cube_init_xy: Tuple[float, float],
    target_xy: Tuple[float, float],
    cube_mass: float = 0.25,
    grav_scale: float = 1.0,
) -> str:
    """Identical physical world as Milestone K+ Track M2, plus a calibrated overhead RGB camera `cam_top_table`."""
    cx, cy = cube_init_xy
    tx, ty = target_xy
    gz = -9.81 * grav_scale
    table_z = 0.20
    cube_half = 0.032
    cube_z = table_z + cube_half + 0.0005
    return f"""
<mujoco model="gfort_3d_visual_pick_place">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" gravity="0 0 {gz:.4f}" integrator="implicitfast" cone="elliptic" iterations="80"/>
  <default>
    <geom condim="4" friction="1.15 0.015 0.002" solref="0.008 1" solimp="0.95 0.99 0.001"/>
  </default>
  <visual>
    <headlight diffuse="0.45 0.45 0.45" ambient="0.25 0.25 0.25"/>
  </visual>
  <worldbody>
    <light pos="0.0 0.0 2.0" dir="0 0 -1" diffuse="0.50 0.50 0.50"/>
    <!-- Calibrated overhead pinhole camera at (0, 0, 1.35) looking straight down (-Z), fovy=45 deg -->
    <camera name="cam_top_table" pos="0 0 1.35" xyaxes="1 0 0 0 1 0" fovy="45"/>
    <camera name="cam_persp" pos="0.0 -0.95 0.78" xyaxes="1 0 0 0 0.55 0.84"/>

    <geom name="table" type="box" pos="0 0 {table_z - 0.02:.4f}" size="0.55 0.45 0.02" rgba="0.86 0.88 0.90 1" contype="1" conaffinity="1"/>
    <geom name="target_pad" type="cylinder" pos="{tx:.4f} {ty:.4f} {table_z + 0.001:.4f}" size="0.048 0.001" rgba="0.10 0.84 0.28 1" contype="0" conaffinity="0"/>

    <body name="cube" pos="{cx:.4f} {cy:.4f} {cube_z:.4f}">
      <freejoint name="cube_free"/>
      <geom name="cube_geom" type="box" size="{cube_half} {cube_half} {cube_half}" mass="{cube_mass:.4f}" rgba="0.94 0.42 0.10 1" contype="1" conaffinity="1"/>
    </body>

    <body name="wrist_x" pos="0 0 0">
      <inertial pos="0 0 0" mass="0.05" diaginertia="1e-4 1e-4 1e-4"/>
      <joint name="jx" type="slide" axis="1 0 0" range="-0.45 0.45" damping="8.0"/>
      <body name="wrist_y" pos="0 0 0">
        <inertial pos="0 0 0" mass="0.05" diaginertia="1e-4 1e-4 1e-4"/>
        <joint name="jy" type="slide" axis="0 1 0" range="-0.35 0.35" damping="8.0"/>
        <body name="wrist_z" pos="0 0 0.50">
          <joint name="jz" type="slide" axis="0 0 1" range="-0.32 0.25" damping="10.0"/>
          <geom name="wrist_housing" type="box" pos="0 0 0.055" size="0.055 0.032 0.025" mass="0.60" rgba="0.18 0.45 0.88 1" contype="0" conaffinity="0"/>
          <body name="left_finger" pos="0 0 0">
            <joint name="j_fl" type="slide" axis="1 0 0" range="-0.08 0.0" damping="6.0"/>
            <geom name="left_pad" type="box" pos="-0.010 0 0.0" size="0.010 0.026 0.036" mass="0.12" rgba="0.08 0.72 0.95 1" contype="1" conaffinity="1"/>
          </body>
          <body name="right_finger" pos="0 0 0">
            <joint name="j_fr" type="slide" axis="1 0 0" range="0.0 0.08" damping="6.0"/>
            <geom name="right_pad" type="box" pos="0.010 0 0.0" size="0.010 0.026 0.036" mass="0.12" rgba="0.08 0.72 0.95 1" contype="1" conaffinity="1"/>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="fx"  joint="jx"   ctrlrange="-120 120"/>
    <motor name="fy"  joint="jy"   ctrlrange="-120 120"/>
    <motor name="fz"  joint="jz"   ctrlrange="-160 160"/>
    <motor name="ffl" joint="j_fl" ctrlrange="-60 60"/>
    <motor name="ffr" joint="j_fr" ctrlrange="-60 60"/>
  </actuator>
</mujoco>
"""


def pure_rgb_localize_cube_and_target(
    rgb: np.ndarray,
    cam_z: float = 1.35,
    fovy_deg: float = 45.0,
    z_cube_top: float = 0.2645,
    z_pad: float = 0.201,
) -> Dict[str, Any]:
    """
    100% PURE PIXEL-ONLY 3D PINHOLE LOCALIZER (ZERO `mjData` ACCESS!).
    Back-projects segmented orange cube & green target pad pixel centroids to world (X, Y) meters!
    Camera at (0, 0, cam_z) looking along -Z with +X right and +Y up (image row 0 = +Y, col 0 = -X).
    """
    h, w, _ = rgb.shape
    arr = rgb.astype(np.int16)
    R, G, B = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]

    # Orange cube mask & green target pad mask (pure RGB chromaticity, robust to PBR shading!)
    orange_mask = (R > 150) & ((R - B) > 85) & ((R - G) > 35)
    green_mask = (G > 120) & ((G - R) > 65) & ((G - B) > 45)

    fy = (0.5 * h) / math.tan(math.radians(fovy_deg) * 0.5)
    fx = fy  # square pixels
    cx_px, cy_px = 0.5 * (w - 1), 0.5 * (h - 1)

    def _backproject(mask: np.ndarray, plane_z: float) -> Tuple[float, float, int]:
        ys, xs = np.where(mask)
        if len(xs) == 0:
            return 0.0, 0.0, 0
        u = float(np.mean(xs))
        v = float(np.mean(ys))
        depth = cam_z - plane_z
        wx = ((u - cx_px) / fx) * depth
        wy = -((v - cy_px) / fy) * depth  # image row increases downward (-Y)
        return wx, wy, int(len(xs))

    # Cube top face is at z_cube_top (~0.2645m), target pad at z_pad (~0.201m)
    est_cx, est_cy, n_cube_px = _backproject(orange_mask, z_cube_top)
    est_tx, est_ty, n_pad_px = _backproject(green_mask, z_pad)
    return {
        "est_cube_xy": (round(est_cx, 4), round(est_cy, 4)),
        "est_target_xy": (round(est_tx, 4), round(est_ty, 4)),
        "cube_pixels": n_cube_px,
        "target_pixels": n_pad_px,
    }


def run_visual_closed_loop_episode(
    true_cube_xy: Tuple[float, float],
    true_target_xy: Tuple[float, float],
    mass_scale: float,
    grav_scale: float,
    seed: int,
    save_dir: Path | None = None,
    record_mp4_path: Path | None = None,
) -> Dict[str, Any]:
    """
    Full closed-loop Pure-RGB Vision -> Contact-Rich 6-DOF Pick-and-Place -> Pure-RGB Post-Verify!
    Controller NEVER sees `true_cube_xy` or `true_target_xy`!
    """
    nom_cube_mass = 0.25
    cube_mass = nom_cube_mass * mass_scale
    xml = build_vision_pick_place_mjcf(true_cube_xy, true_target_xy, cube_mass=cube_mass, grav_scale=grav_scale)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)

    # Park wrist off to the corner (+0.38, +0.28) during pre-grasp overhead visual scan so it doesn't occlude table!
    data.qpos[7] = 0.38
    data.qpos[8] = 0.28
    data.qpos[9] = 0.15
    data.qpos[10] = -0.068
    data.qpos[11] = 0.068
    mujoco.mj_forward(model, data)

    # STEP 1: Pre-grasp Pure-RGB Overhead Camera Perception!
    rend = mujoco.Renderer(model, height=320, width=320)
    rend.update_scene(data, camera="cam_top_table")
    rgb_pre = rend.render().copy()
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        Image.fromarray(rgb_pre).save(save_dir / f"ep_{seed}_pre_top_rgb.png")

    # Optional synchronized dual-view [3D Perspective | Overhead RGB] 30fps H.264 MP4 recorder
    ff_proc: Optional[subprocess.Popen] = None
    if record_mp4_path is not None and shutil.which("ffmpeg"):
        record_mp4_path.parent.mkdir(parents=True, exist_ok=True)
        ff_proc = subprocess.Popen(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "644x320", "-r", "30", "-i", "-",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart",
                str(record_mp4_path),
            ],
            stdin=subprocess.PIPE,
        )
        divider = np.full((320, 4, 3), 28, dtype=np.uint8)
    else:
        divider = None

    def _write_video_frame():
        if ff_proc is None or ff_proc.stdin is None:
            return
        rend.update_scene(data, camera="cam_persp")
        f_persp = rend.render().copy()
        rend.update_scene(data, camera="cam_top_table")
        f_top = rend.render().copy()
        frame = np.concatenate([f_persp, divider, f_top], axis=1)
        ff_proc.stdin.write(frame.tobytes())

    _write_video_frame()

    vis_pre = pure_rgb_localize_cube_and_target(rgb_pre)
    est_cx, est_cy = vis_pre["est_cube_xy"]
    est_tx, est_ty = vis_pre["est_target_xy"]
    cube_loc_err_m = float(math.hypot(est_cx - true_cube_xy[0], est_cy - true_cube_xy[1]))
    target_loc_err_m = float(math.hypot(est_tx - true_target_xy[0], est_ty - true_target_xy[1]))

    # STEP 2: Execute Contact-Rich 6-DOF Grasp, Lift, Transport & Place using STRICTLY `(est_cx, est_cy, est_tx, est_ty)`!
    cube_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "cube_geom")
    lf_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "left_pad")
    rf_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "right_pad")

    table_z = 0.20
    jz_high = -0.06
    jz_grasp = -0.2675
    jz_place = -0.262
    rng = np.random.default_rng(seed + 9000)
    nom_wrist_mass = 0.84
    est_weight_N = nom_wrist_mass * 9.81
    integral_z = 0.0
    max_cube_z = float(data.qpos[2])
    peak_finger_contacts = 0
    total_steps = 2750

    for k in range(total_steps):
        q_w = data.qpos[7:12].copy() + rng.normal(0.0, 0.0005, size=5)
        dq_w = data.qvel[6:11].copy() + rng.normal(0.0, 0.002, size=5)

        if k < 400:
            t = k / 400.0
            rx = 0.38 + t * (est_cx - 0.38)
            ry = 0.28 + t * (est_cy - 0.28)
            rz = 0.15 + t * (jz_high - 0.15)
            closing = False
        elif k < 700:
            t = (k - 400) / 300.0
            rx, ry, rz = est_cx, est_cy, jz_high + t * (jz_grasp - jz_high)
            closing = False
        elif k < 950:
            rx, ry, rz = est_cx, est_cy, jz_grasp
            closing = True
        elif k < 1350:
            t = (k - 950) / 400.0
            rx, ry, rz = est_cx, est_cy, jz_grasp + t * (jz_high - jz_grasp)
            closing = True
        elif k < 1900:
            t = (k - 1350) / 550.0
            rx, ry, rz = est_cx + t * (est_tx - est_cx), est_cy + t * (est_ty - est_cy), jz_high
            closing = True
        elif k < 2150:
            t = (k - 1900) / 250.0
            rx, ry, rz = est_tx, est_ty, jz_high + t * (jz_place - jz_high)
            closing = True
        elif k < 2300:
            rx, ry, rz = est_tx, est_ty, jz_place
            closing = False
        elif k < 2480:
            # Lift straight UP in +Z first so fingers clear the released cube vertically!
            t = (k - 2300) / 180.0
            rx, ry, rz = est_tx, est_ty, jz_place + t * (0.15 - jz_place)
            closing = False
        else:
            # Now safely clear above cube -> retract laterally to parking corner for unobstructed post-verify scan!
            t = min(1.0, (k - 2480) / 220.0)
            rx = est_tx + t * (0.38 - est_tx)
            ry = est_ty + t * (0.28 - est_ty)
            rz = 0.15
            closing = False

        fx = 220.0 * (rx - q_w[0]) - 34.0 * dq_w[0]
        fy = 220.0 * (ry - q_w[1]) - 34.0 * dq_w[1]

        err_z = rz - q_w[2]
        integral_z = float(np.clip(integral_z + err_z * model.opt.timestep, -0.35, 0.35))
        fz_fb = 320.0 * err_z + 240.0 * integral_z - 42.0 * dq_w[2]
        if abs(dq_w[2]) < 0.25:
            obs_load = max(0.0, est_weight_N + 0.15 * fz_fb)
            est_weight_N = 0.985 * est_weight_N + 0.015 * float(np.clip(obs_load, 4.0, 60.0))
        fz = fz_fb + est_weight_N
        squeeze_f = float(np.clip(1.6 * est_weight_N, 12.0, 48.0))

        if closing:
            ffl = +squeeze_f - 4.0 * dq_w[3]
            ffr = -squeeze_f - 4.0 * dq_w[4]
        else:
            ffl = 140.0 * (-0.068 - q_w[3]) - 14.0 * dq_w[3]
            ffr = 140.0 * (+0.068 - q_w[4]) - 14.0 * dq_w[4]

        data.ctrl[:] = np.clip([fx, fy, fz, ffl, ffr], [-120, -120, -160, -60, -60], [120, 120, 160, 60, 60])
        mujoco.mj_step(model, data)

        cz_now = float(data.qpos[2])
        if cz_now > max_cube_z:
            max_cube_z = cz_now
        f_cons = 0
        for ci in range(data.ncon):
            con = data.contact[ci]
            g1, g2 = con.geom1, con.geom2
            if (g1 == cube_gid and g2 in (lf_gid, rf_gid)) or (g2 == cube_gid and g1 in (lf_gid, rf_gid)):
                f_cons += 1
        if f_cons > peak_finger_contacts:
            peak_finger_contacts = f_cons

        # Record 30fps synchronized dual-view frame (dt=0.002s => every 16 steps ≈ 31.25 Hz real-time!)
        if ff_proc is not None and (k % 16 == 0):
            _write_video_frame()

    # Hold 10 final settled frames so viewer can clearly inspect post-release stability!
    if ff_proc is not None:
        for _ in range(12):
            _write_video_frame()
        if ff_proc.stdin is not None:
            ff_proc.stdin.close()
        ff_proc.wait(timeout=30)

    # STEP 3: Post-Release Pure-RGB Overhead Visual Verification (ZERO ground-truth reads!)
    rend.update_scene(data, camera="cam_top_table")
    rgb_post = rend.render().copy()
    rend.close()
    if save_dir is not None:
        Image.fromarray(rgb_post).save(save_dir / f"ep_{seed}_post_top_rgb.png")

    vis_post = pure_rgb_localize_cube_and_target(rgb_post)
    post_cx, post_cy = vis_post["est_cube_xy"]
    # Compare post-release visual cube position against pre-grasp visual target pad position!
    vis_verify_err_m = float(math.hypot(post_cx - est_tx, post_cy - est_ty))
    vis_verified_success = bool(vis_verify_err_m <= 0.035)

    # Ground-truth audit metrics ONLY for evaluation
    final_xyz = data.qpos[0:3].copy()
    final_vel = float(np.linalg.norm(data.qvel[0:3]))
    gt_xy_err = float(math.hypot(final_xyz[0] - true_target_xy[0], final_xyz[1] - true_target_xy[1]))
    lifted_clearance = max_cube_z - (table_z + 0.032)
    on_table_settled = (abs(final_xyz[2] - (table_z + 0.032)) <= 0.015) and (final_vel < 0.08)
    gt_success = bool((peak_finger_contacts >= 2) and (lifted_clearance >= 0.12) and (gt_xy_err <= 0.045) and on_table_settled)

    return {
        "gt_success": gt_success,
        "vis_verified_success": vis_verified_success,
        "vision_agrees_with_gt": bool(vis_verified_success == gt_success),
        "pre_cube_rgb_loc_err_mm": round(cube_loc_err_m * 1000.0, 2),
        "pre_target_rgb_loc_err_mm": round(target_loc_err_m * 1000.0, 2),
        "post_vis_verify_err_mm": round(vis_verify_err_m * 1000.0, 2),
        "gt_final_xy_err_mm": round(gt_xy_err * 1000.0, 2),
        "max_lift_clearance_m": round(lifted_clearance, 4),
        "peak_finger_contacts": peak_finger_contacts,
        "on_table_settled": on_table_settled,
    }


def main():
    rng = random.Random(2028)
    snap_dir = ROOT / "tier3_live" / "scenes_kpp_visual_pick_place"
    rows: List[Dict[str, Any]] = []
    for i in range(12):
        is_drift = i >= 6
        cx = rng.uniform(-0.24, -0.06) if i % 2 == 0 else rng.uniform(0.06, 0.24)
        cy = rng.uniform(-0.15, 0.15)
        tx = -cx + rng.uniform(-0.04, 0.04)
        ty = -cy + rng.uniform(-0.04, 0.04)
        ms = 2.5 if is_drift else 1.0
        gs = 2.0 if is_drift else 1.0
        r = run_visual_closed_loop_episode(
            (cx, cy), (tx, ty), ms, gs, seed=1000 + i,
            save_dir=(snap_dir if i == 6 else None),
            record_mp4_path=(snap_dir / "vpp_drift_5x_rollout.mp4" if i == 6 else None),
        )
        rows.append({"episode": f"vpp_{i+1:02d}", "is_drift_5x": is_drift, **r})

    nom = [r for r in rows if not r["is_drift_5x"]]
    drf = [r for r in rows if r["is_drift_5x"]]
    summary = {
        "mujoco_version": mujoco.__version__,
        "zero_ground_truth_coords_to_controller": True,
        "pure_rgb_pinhole_localization": True,
        "pure_rgb_post_release_verification": True,
        "total_success": f"{sum(r['gt_success'] for r in rows)}/{len(rows)}",
        "nominal_success": f"{sum(r['gt_success'] for r in nom)}/{len(nom)}",
        "drift_5x_success": f"{sum(r['gt_success'] for r in drf)}/{len(drf)}",
        "post_rgb_verification_agreement": f"{sum(r['vision_agrees_with_gt'] for r in rows)}/{len(rows)}",
        "mean_cube_rgb_loc_err_mm": round(float(np.mean([r["pre_cube_rgb_loc_err_mm"] for r in rows])), 2),
        "mean_target_rgb_loc_err_mm": round(float(np.mean([r["pre_target_rgb_loc_err_mm"] for r in rows])), 2),
        "mean_gt_final_xy_err_mm": round(float(np.mean([r["gt_final_xy_err_mm"] for r in rows])), 2),
        "episodes": rows,
    }
    out = ROOT / "tier3_live" / "results" / "tier3_milestone_kpp_visual_pick_place_report.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("=== MILESTONE K++: CLOSED-LOOP PURE-RGB VISION-GUIDED 3D PICK-AND-PLACE ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "episodes"}, indent=2))


if __name__ == "__main__":
    main()
