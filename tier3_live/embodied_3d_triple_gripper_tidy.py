#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
G-FORT-Sigma Milestone S1 Module:
3-Gripper (15-Actuator Triple-Arm) Minimal-Prompt ("整理方块") Cooperative Tidying
with All-Pairs Reciprocal 3D Exponential Mutual-CBF & Exact `mj_geomDistance` Audit
====================================================================================
Scales Milestone R4's dual-arm tidying (2 arms, 10 actuators, 4 cubes) to a full
3-way multi-agent embodied manipulation crucible in real contact-rich MuJoCo 4.1.0:
  - THREE independent 5-DOF parallel-jaw grippers (15 force actuators total):
      * Arm 1 (`g1`, Royal Blue)    — upper-left home
      * Arm 2 (`g2`, Amber Orange)  — upper-right home
      * Arm 3 (`g3`, Deep Magenta)  — front-center home
  - ALL 3 grippers' links, finger pads, AND 6 free-body `<freejoint/>` cubes
    (`RED`, `GREEN`, `BLUE`, `YELLOW`, `PURPLE`, `CYAN`) have `contype="1" conaffinity="1"`,
    pure dry Coulomb friction, ZERO welds, and `5.0x` unknown weight drift (`2.5x` mass × `2.0x` gravity)!
  - Adversarial 3-Way Star-Crossing & Cyclic-Crossing Layouts:
      * 12 perimeter stations on an ellipse (`>= 165 mm` pairwise spacing so open jaws never clip neighbors),
      * EVERY cube's matching circular pad sits `150°–210°` across the tabletop center `(0, 0)`,
        forcing ALL THREE arms' nominal straight-line paths to intersect simultaneously in mid-air!
  - Minimal Open-Ended Prompt: Strictly `"整理方块"` + pure-RGB geometric `cube_ids`/`pad_ids`
    (ZERO color/matching rules, ZERO GT coordinates to VLM or controller!).
  - Strict Anti-Conflict & Strict Consensus Gate:
      * Exact MuJoCo `mj_geomDistance` + `data.contact` audited across ALL 3 pairs
        `(Arm1+cube) × (Arm2+cube)`, `(Arm1+cube) × (Arm3+cube)`, `(Arm2+cube) × (Arm3+cube)`!
      * ANY conflict across ANY pair (`total_conflict_steps > 0` or `min_exact_clearance_mm <= 0`) -> FAIL!
      * ALL 6/6 cubes must settle cleanly onto their exact color-matched circular pads!
"""

from __future__ import annotations
import math
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(r"e:\ProjectT")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tier3_live.test_color_agnostic_visual_pick_place import _connected_components


def _ellipse_station(k: int, rx: float = 0.42, ry: float = 0.31) -> Tuple[float, float]:
    th = math.radians(k * 30.0)
    return (round(rx * math.cos(th), 4), round(ry * math.sin(th), 4))


PALETTE_6: List[Tuple[str, str]] = [
    ("RED",    "0.90 0.12 0.12 1"),
    ("GREEN",  "0.10 0.80 0.24 1"),
    ("BLUE",   "0.10 0.36 0.94 1"),
    ("YELLOW", "0.95 0.85 0.08 1"),
    ("PURPLE", "0.72 0.14 0.88 1"),
    ("CYAN",   "0.06 0.82 0.88 1"),
]


def _make_triple_scenes() -> List[Dict[str, Any]]:
    # Scene 1: Cubes on EVEN stations k = 0,2,4,6,8,10; matching pads 150° across at (k + 5) % 12!
    # Every transport chord cuts directly through the central collision hub!
    s1_cubes, s1_pads = [], []
    s1_pad_stations = [1, 3, 5, 7, 9, 11]
    s1_gt_map: Dict[int, int] = {}
    pad_color_by_st: Dict[int, Tuple[str, str]] = {}
    for c_idx, k in enumerate([4, 6, 2, 0, 8, 10]):
        col, rgba = PALETTE_6[c_idx]
        s1_cubes.append({"color": col, "rgba": rgba, "xy": _ellipse_station(k)})
        target_st = (k + 5) % 12
        pad_color_by_st[target_st] = (col, rgba)
        s1_gt_map[c_idx] = s1_pad_stations.index(target_st)
    for st in s1_pad_stations:
        col, rgba = pad_color_by_st[st]
        s1_pads.append({"color": col, "rgba": rgba, "xy": _ellipse_station(st)})

    # Scene 2: Rotated 30°! Cubes on ODD stations k = 1,3,5,7,9,11; matching pads 210° across at (k + 7) % 12
    # with a permuted color palette!
    perm = [4, 0, 5, 1, 3, 2]  # PURPLE, RED, CYAN, GREEN, YELLOW, BLUE
    s2_cubes, s2_pads = [], []
    s2_pad_stations = [0, 2, 4, 6, 8, 10]
    s2_gt_map: Dict[int, int] = {}
    pad2_color_by_st: Dict[int, Tuple[str, str]] = {}
    for c_idx, k in enumerate([5, 7, 1, 3, 9, 11]):
        col, rgba = PALETTE_6[perm[c_idx]]
        s2_cubes.append({"color": col, "rgba": rgba, "xy": _ellipse_station(k)})
        target_st = (k + 7) % 12
        pad2_color_by_st[target_st] = (col, rgba)
        s2_gt_map[c_idx] = s2_pad_stations.index(target_st)
    for st in s2_pad_stations:
        col, rgba = pad2_color_by_st[st]
        s2_pads.append({"color": col, "rgba": rgba, "xy": _ellipse_station(st)})

    return [
        {
            "scene_id": "triple_tidy_01_star_cross_6cubes",
            "user_prompt": "整理方块",
            "cubes": s1_cubes,
            "pads": s1_pads,
            "gt_cube_to_pad": s1_gt_map,
        },
        {
            "scene_id": "triple_tidy_02_cyclic_cross_6cubes",
            "user_prompt": "整理方块",
            "cubes": s2_cubes,
            "pads": s2_pads,
            "gt_cube_to_pad": s2_gt_map,
        },
    ]


TRIPLE_GRIPPER_TIDY_SCENES: List[Dict[str, Any]] = _make_triple_scenes()


def _arm_body_xml(prefix: str, housing_rgba: str, pad_rgba: str) -> str:
    return f"""    <body name="{prefix}_x" pos="0 0 0">
      <inertial pos="0 0 0" mass="0.05" diaginertia="1e-4 1e-4 1e-4"/>
      <joint name="{prefix}_jx" type="slide" axis="1 0 0" range="-0.75 0.75" damping="8.0"/>
      <body name="{prefix}_y" pos="0 0 0">
        <inertial pos="0 0 0" mass="0.05" diaginertia="1e-4 1e-4 1e-4"/>
        <joint name="{prefix}_jy" type="slide" axis="0 1 0" range="-0.70 0.70" damping="8.0"/>
        <body name="{prefix}_z" pos="0 0 0.50">
          <joint name="{prefix}_jz" type="slide" axis="0 0 1" range="-0.32 0.50" damping="10.0"/>
          <geom name="{prefix}_housing" type="box" pos="0 0 0.052" size="0.048 0.028 0.024" mass="0.60" rgba="{housing_rgba}" contype="1" conaffinity="1"/>
          <body name="{prefix}_fl" pos="0 0 0">
            <joint name="{prefix}_jfl" type="slide" axis="1 0 0" range="-0.08 0.0" damping="6.0"/>
            <geom name="{prefix}_lpad" type="box" pos="-0.009 0 0.0" size="0.009 0.023 0.034" mass="0.12" rgba="{pad_rgba}" contype="1" conaffinity="1"/>
          </body>
          <body name="{prefix}_fr" pos="0 0 0">
            <joint name="{prefix}_jfr" type="slide" axis="1 0 0" range="0.0 0.08" damping="6.0"/>
            <geom name="{prefix}_rpad" type="box" pos="0.009 0 0.0" size="0.009 0.023 0.034" mass="0.12" rgba="{pad_rgba}" contype="1" conaffinity="1"/>
          </body>
        </body>
      </body>
    </body>"""


def _arm_actuator_xml(prefix: str) -> str:
    return (
        f'    <motor name="{prefix}_fx"  joint="{prefix}_jx"  ctrlrange="-140 140"/>\n'
        f'    <motor name="{prefix}_fy"  joint="{prefix}_jy"  ctrlrange="-140 140"/>\n'
        f'    <motor name="{prefix}_fz"  joint="{prefix}_jz"  ctrlrange="-180 180"/>\n'
        f'    <motor name="{prefix}_ffl" joint="{prefix}_jfl" ctrlrange="-60 60"/>\n'
        f'    <motor name="{prefix}_ffr" joint="{prefix}_jfr" ctrlrange="-60 60"/>'
    )


def build_triple_gripper_mjcf(
    scene: Dict[str, Any],
    mass_scale: float = 2.5,
    grav_scale: float = 2.0,
) -> str:
    """Builds a real MuJoCo 4.1.0 tabletop with 6 `<freejoint/>` cubes, 6 pads, and 3 independent 5-DOF grippers (15 actuators)."""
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

    return f"""
<mujoco model="gfort_3d_triple_gripper_tidy">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" gravity="0 0 {gz:.4f}" integrator="implicitfast" cone="elliptic" iterations="85"/>
  <default>
    <geom condim="4" friction="1.20 0.015 0.002" solref="0.008 1" solimp="0.95 0.99 0.001"/>
  </default>
  <visual>
    <headlight diffuse="0.45 0.45 0.45" ambient="0.25 0.25 0.25"/>
  </visual>
  <worldbody>
    <light pos="0.0 0.0 2.2" dir="0 0 -1" diffuse="0.50 0.50 0.50"/>
    <camera name="cam_top_table" pos="0 0 1.62" xyaxes="1 0 0 0 1 0" fovy="46"/>
    <camera name="cam_persp"     pos="0.0 -1.26 0.96" xyaxes="1 0 0 0 0.54 0.84"/>

    <geom name="table" type="box" pos="0 0 {table_z - 0.02:.4f}" size="0.64 0.50 0.02" rgba="0.86 0.88 0.90 1" contype="1" conaffinity="1"/>
{chr(10).join(pad_xml)}
{chr(10).join(cube_xml)}

    <!-- GRIPPER 1 (ROYAL BLUE — UPPER-LEFT ARM) -->
{_arm_body_xml("g1", "0.14 0.44 0.92 1", "0.08 0.72 0.95 1")}

    <!-- GRIPPER 2 (AMBER ORANGE — UPPER-RIGHT ARM) -->
{_arm_body_xml("g2", "0.94 0.48 0.08 1", "0.98 0.72 0.16 1")}

    <!-- GRIPPER 3 (DEEP MAGENTA — FRONT-CENTER ARM) -->
{_arm_body_xml("g3", "0.70 0.12 0.62 1", "0.92 0.36 0.84 1")}
  </worldbody>
  <actuator>
{_arm_actuator_xml("g1")}
{_arm_actuator_xml("g2")}
{_arm_actuator_xml("g3")}
  </actuator>
</mujoco>
"""


def detect_triple_blobs_with_rgb(
    rgb: np.ndarray,
    annotated_png_path: Optional[Path] = None,
    cam_z: float = 1.62,
    fovy_deg: float = 46.0,
) -> List[Dict[str, Any]]:
    """
    100% Pure-RGB Color-Agnostic Detector for 12-Object Triple-Arm Tabletops:
      - Zero GT coordinates or color names!
      - Clean full-table ROI (all 3 grippers are parked completely off-camera during pre-scan).
      - Wide badge rendering (`#1..#12`) at 576x576 for unambiguous VLM reading.
    """
    h, w, _ = rgb.shape
    arr = rgb.astype(np.int16)
    chroma = np.max(arr, axis=2) - np.min(arr, axis=2)
    roi = np.zeros((h, w), dtype=bool)
    roi[10:h - 10, 10:w - 10] = True

    comps = _connected_components((chroma > 38) & roi)
    fy = (0.5 * h) / math.tan(math.radians(fovy_deg) * 0.5)
    fx = fy
    cx_px, cy_px = 0.5 * (w - 1), 0.5 * (h - 1)

    raw_items: List[Dict[str, Any]] = []
    for ys, xs in comps:
        area = float(len(ys))
        if area < 35.0:
            continue
        x0, x1 = float(np.min(xs)), float(np.max(xs))
        y0, y1 = float(np.min(ys)), float(np.max(ys))
        extent = area / max((x1 - x0 + 1.0) * (y1 - y0 + 1.0), 1.0)
        shape = "cube" if extent >= 0.86 else "pad"
        plane_z = 0.2605 if shape == "cube" else 0.201
        u, v = float(np.mean(xs)), float(np.mean(ys))
        depth = cam_z - plane_z
        wx = round(((u - cx_px) / fx) * depth, 4)
        wy = round(-((v - cy_px) / fy) * depth, 4)
        ys_i = np.asarray(ys, dtype=np.intp)
        xs_i = np.asarray(xs, dtype=np.intp)
        mean_rgb = [round(float(rgb[ys_i, xs_i, ch].mean()), 2) for ch in range(3)]
        raw_items.append({
            "u": u, "v": v, "bbox": [x0, y0, x1, y1],
            "extent": round(extent, 4), "geom_shape": shape,
            "est_xy": (wx, wy), "mean_rgb": mean_rgb,
        })

    raw_items.sort(key=lambda d: (round(d["u"] / 36), d["v"]))
    for idx, it in enumerate(raw_items, 1):
        it["id"] = idx

    if annotated_png_path is not None:
        scale = 1.5
        im = Image.fromarray(rgb).resize((int(w * scale), int(h * scale)), Image.Resampling.NEAREST)
        draw = ImageDraw.Draw(im)
        try:
            font = ImageFont.truetype("arialbd.ttf", 19)
        except Exception:
            font = ImageFont.load_default()
        for it in raw_items:
            x0, y0, x1, y1 = [c * scale for c in it["bbox"]]
            draw.rectangle([x0 - 2, y0 - 2, x1 + 2, y1 + 2], outline=(18, 18, 18), width=2)
            label = f"#{it['id']}"
            bw = 40 if it["id"] >= 10 else 30
            bx = int(max(4, min(im.width - bw - 6, x0 - 2)))
            by = int(max(4, y0 - 26))
            draw.rectangle([bx - 2, by - 2, bx + bw, by + 20], fill=(15, 15, 15))
            draw.text((bx + 2, by - 1), label, fill=(255, 255, 255), font=font)
        annotated_png_path.parent.mkdir(parents=True, exist_ok=True)
        im.save(annotated_png_path)

    return raw_items


def render_triple_pre_scan(scene: Dict[str, Any], out_png: Path) -> List[Dict[str, Any]]:
    """Renders unobstructed overhead 384x384 RGB pre-scan (all 3 grippers parked off-camera) with `#1..#12` SoM badges."""
    xml = build_triple_gripper_mjcf(scene, mass_scale=2.5, grav_scale=2.0)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    w0 = 7 * len(scene["cubes"])
    # Park all 3 grippers cleanly outside the 1.62m camera FOV (|x|>0.64 or |y|>0.62)
    data.qpos[w0:w0 + 5]       = [-0.70,  0.66, 0.30, -0.068, 0.068]
    data.qpos[w0 + 5:w0 + 10]  = [ 0.70,  0.66, 0.30, -0.068, 0.068]
    data.qpos[w0 + 10:w0 + 15] = [ 0.00, -0.66, 0.30, -0.068, 0.068]
    mujoco.mj_forward(model, data)
    rend = mujoco.Renderer(model, height=384, width=384)
    rend.update_scene(data, camera="cam_top_table")
    rgb = rend.render().copy()
    rend.close()
    return detect_triple_blobs_with_rgb(rgb, out_png, cam_z=1.62, fovy_deg=46.0)


class _TripleGripperSM:
    """Independent per-arm pick-and-place waypoint generator over assigned `(pick_xy, pad_xy)` jobs."""
    def __init__(self, home_xyz: Tuple[float, float, float], jobs: List[Tuple[Tuple[float, float], Tuple[float, float]]]):
        self.home = np.array(home_xyz, dtype=np.float64)
        self.jobs = jobs
        self.job_idx = 0
        self.phase = "APPROACH_XY" if jobs else "DONE"
        self.timer = 0
        self.ref_pos = self.home.copy()
        self.est_weight_N = 0.84 * 9.81
        self.integral_z = 0.0

    def nominal_goal(self) -> Tuple[np.ndarray, bool, bool]:
        """Returns `(goal_world_xyz, closing, is_airborne)`."""
        z_air = 0.415       # intentionally identical cruise altitude for all 3 arms so paths collide without CBF!
        z_grasp = 0.2335
        z_place = 0.239

        if self.phase == "DONE" or self.job_idx >= len(self.jobs):
            return self.home.copy(), False, True

        (cx, cy), (px, py) = self.jobs[self.job_idx]
        if self.phase == "APPROACH_XY":
            return np.array([cx, cy, z_air]), False, True
        elif self.phase == "DESCEND_GRASP":
            return np.array([cx, cy, z_grasp]), False, False
        elif self.phase == "CLOSE":
            return np.array([cx, cy, z_grasp]), True, False
        elif self.phase == "LIFT":
            return np.array([cx, cy, z_air]), True, True
        elif self.phase == "TRANSPORT":
            return np.array([px, py, z_air]), True, True
        elif self.phase == "DESCEND_PLACE":
            return np.array([px, py, z_place]), True, False
        elif self.phase == "RELEASE":
            return np.array([px, py, z_place]), False, False
        elif self.phase == "CLEAR_UP":
            return np.array([px, py, z_air]), False, True
        return self.home.copy(), False, True

    def step_phase(self, p_meas: np.ndarray):
        if self.phase == "DONE" or self.job_idx >= len(self.jobs):
            return
        goal, _, _ = self.nominal_goal()
        dist = float(np.linalg.norm(p_meas - goal))
        xy_dist = float(math.hypot(p_meas[0] - goal[0], p_meas[1] - goal[1]))
        self.timer += 1

        if self.phase == "APPROACH_XY" and xy_dist < 0.016 and abs(p_meas[2] - goal[2]) < 0.038:
            self.phase, self.timer = "DESCEND_GRASP", 0
        elif self.phase == "DESCEND_GRASP" and dist < 0.013 and self.timer >= 85:
            self.phase, self.timer = "CLOSE", 0
        elif self.phase == "CLOSE" and self.timer >= 180:
            self.phase, self.timer = "LIFT", 0
        elif self.phase == "LIFT" and abs(p_meas[2] - goal[2]) < 0.028 and self.timer >= 110:
            self.phase, self.timer = "TRANSPORT", 0
        elif self.phase == "TRANSPORT" and xy_dist < 0.017 and self.timer >= 120:
            self.phase, self.timer = "DESCEND_PLACE", 0
        elif self.phase == "DESCEND_PLACE" and dist < 0.015 and self.timer >= 115:
            self.phase, self.timer = "RELEASE", 0
        elif self.phase == "RELEASE" and self.timer >= 140:
            self.phase, self.timer = "CLEAR_UP", 0
        elif self.phase == "CLEAR_UP" and abs(p_meas[2] - goal[2]) < 0.032 and self.timer >= 110:
            self.job_idx += 1
            self.phase = "APPROACH_XY" if self.job_idx < len(self.jobs) else "DONE"
            self.timer = 0


def execute_triple_gripper_tidy(
    scene: Dict[str, Any],
    pre_blobs: List[Dict[str, Any]],
    arm_pairs: List[List[Tuple[int, int]]],
    use_mutual_cbf: bool = True,
    mass_scale: float = 2.5,
    grav_scale: float = 2.0,
    seed: int = 9600,
    mp4_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Executes simultaneous 3-gripper (15-actuator) cooperative tidying in contact-rich MuJoCo 4.1.0:
      - ZERO GT cube/pad coordinates to any gripper (uses strictly `pre_blobs[id]["est_xy"]`)!
      - All-Pairs Reciprocal 3D Exponential Mutual-CBF (`use_mutual_cbf=True`) enforces 3-tier
        vertical altitude separation across ALL 3 arm pairs `(1,2)`, `(1,3)`, `(2,3)`!
      - Exact MuJoCo `data.contact` + `mj_geomDistance` audit across ALL 3 arm pairs (including carried cubes)!
    """
    assert len(arm_pairs) == 3, "Expected exactly 3 arm job lists"
    cubes, pads = scene["cubes"], scene["pads"]
    xml = build_triple_gripper_mjcf(scene, mass_scale=mass_scale, grav_scale=grav_scale)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)

    arm_gids = [
        {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"g{a}_{part}") for part in ("housing", "lpad", "rpad")}
        for a in (1, 2, 3)
    ]
    cube_gids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"cube_geom_{i}") for i in range(len(cubes))]

    w0 = 7 * len(cubes)
    wv0 = 6 * len(cubes)
    homes = [
        (-0.52,  0.40, 0.72),   # Arm 1 (Blue, upper-left)
        ( 0.52,  0.40, 0.72),   # Arm 2 (Orange, upper-right)
        ( 0.00, -0.44, 0.72),   # Arm 3 (Magenta, front-center)
    ]
    for a_idx, hm in enumerate(homes):
        data.qpos[w0 + 5 * a_idx:w0 + 5 * (a_idx + 1)] = [hm[0], hm[1], hm[2] - 0.50, -0.068, 0.068]
    mujoco.mj_forward(model, data)

    by_id = {b["id"]: b for b in pre_blobs}
    arms = [
        _TripleGripperSM(homes[a_idx], [(by_id[p]["est_xy"], by_id[d]["est_xy"]) for p, d in arm_pairs[a_idx] if p in by_id and d in by_id])
        for a_idx in range(3)
    ]

    rend = mujoco.Renderer(model, height=320, width=320)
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
        rend.update_scene(data, camera="cam_persp")
        fp = rend.render().copy()
        rend.update_scene(data, camera="cam_top_table")
        ft = rend.render().copy()
        ff_proc.stdin.write(np.concatenate([fp, divider, ft], axis=1).tobytes())

    _wf()

    rng = np.random.default_rng(seed + 83000)
    dt = float(model.opt.timestep)

    pair_keys = [(0, 1), (0, 2), (1, 2)]
    pair_conflict_steps = {pk: 0 for pk in pair_keys}
    pair_min_dist_m = {pk: 99.0 for pk in pair_keys}
    pair_cbf_interventions = {pk: 0 for pk in pair_keys}
    total_conflict_steps = 0
    max_arm_z_m = [0.0, 0.0, 0.0]
    all_done_step = -1

    max_steps = 11500
    for k in range(max_steps):
        qs, dqs, p_meas_list = [], [], []
        for a_idx in range(3):
            q = data.qpos[w0 + 5 * a_idx:w0 + 5 * (a_idx + 1)].copy() + rng.normal(0.0, 0.0005, size=5)
            dq = data.qvel[wv0 + 5 * a_idx:wv0 + 5 * (a_idx + 1)].copy() + rng.normal(0.0, 0.002, size=5)
            qs.append(q)
            dqs.append(dq)
            p_meas_list.append(np.array([q[0], q[1], 0.50 + q[2]], dtype=np.float64))
            arms[a_idx].step_phase(p_meas_list[a_idx])

        if all(a.phase == "DONE" for a in arms):
            if all_done_step < 0:
                all_done_step = k
            elif k - all_done_step >= 350:
                break

        goals, closings, airs = [], [], []
        for a_idx in range(3):
            g, c, air = arms[a_idx].nominal_goal()
            goals.append(g)
            closings.append(c)
            airs.append(air)

        def _nom_vel(goal: np.ndarray, ref: np.ndarray, vmax: float = 0.64) -> np.ndarray:
            v = 4.5 * (goal - ref)
            s = float(np.linalg.norm(v))
            return v * (vmax / s) if s > vmax else v

        vels = [_nom_vel(goals[i], arms[i].ref_pos) for i in range(3)]

        # ALL-PAIRS 3-WAY RECIPROCAL 3D EXPONENTIAL MUTUAL-CBF (2 Gauss-Seidel sweeps over all 3 pairs!)
        if use_mutual_cbf:
            r_safe = 0.215
            alpha = 7.5
            # Fixed hierarchical vertical overpass bias for `(i, j)` (`i < j` -> arm `i` arches OVER arm `j`)
            z_bias_map = {(0, 1): 0.26, (0, 2): 0.28, (1, 2): 0.24}
            for sweep in range(2):
                for (i, j) in pair_keys:
                    r_meas = p_meas_list[i] - p_meas_list[j]
                    r_ref = arms[i].ref_pos - arms[j].ref_pos
                    d_meas = float(np.linalg.norm(r_meas))
                    d_ref = float(np.linalg.norm(r_ref))
                    r_vec = r_meas if d_meas <= d_ref else r_ref
                    dist = min(d_meas, d_ref)

                    h_val = dist * dist - r_safe * r_safe
                    lhs = 2.0 * float(np.dot(r_vec, vels[i] - vels[j])) + alpha * h_val
                    if lhs < 0.0 or dist < r_safe + 0.022:
                        if sweep == 0:
                            pair_cbf_interventions[(i, j)] += 1
                        grad = 2.0 * r_vec.copy()
                        # Enforce clean 3-tier vertical altitude separation when arms approach at similar Z
                        if grad[2] < 0.16:
                            grad[2] = z_bias_map[(i, j)]
                        g_norm_sq = max(float(np.dot(grad, grad)), 1e-6)
                        deficit = max(0.0, -(2.0 * float(np.dot(r_vec, vels[i] - vels[j])) + alpha * h_val)) + 0.09
                        dv = (deficit / g_norm_sq) * grad

                        if airs[i] and not airs[j]:
                            wi = 0.88
                        elif airs[j] and not airs[i]:
                            wi = 0.12
                        else:
                            wi = 0.65
                        wj = 1.0 - wi
                        vels[i] = vels[i] + wi * dv
                        vels[j] = vels[j] - wj * dv

                        # Prevent lower-tier airborne arm from being pushed down into tabletop cubes!
                        if airs[j] and arms[j].ref_pos[2] < 0.39 and vels[j][2] < 0.0:
                            vels[j][2] = 0.0
                            vels[i][2] = max(vels[i][2], 0.38)
                        if airs[i] and arms[i].ref_pos[2] < 0.39 and vels[i][2] < 0.0:
                            vels[i][2] = 0.0
                            vels[j][2] = max(vels[j][2], 0.38)

            for i in range(3):
                sp = float(np.linalg.norm(vels[i]))
                if sp > 1.05:
                    vels[i] *= (1.05 / sp)

        for i in range(3):
            arms[i].ref_pos = arms[i].ref_pos + vels[i] * dt
            arms[i].ref_pos[0] = float(np.clip(arms[i].ref_pos[0], -0.60, 0.60))
            arms[i].ref_pos[1] = float(np.clip(arms[i].ref_pos[1], -0.48, 0.48))
            arms[i].ref_pos[2] = float(np.clip(arms[i].ref_pos[2],  0.22, 0.96))
            max_arm_z_m[i] = max(max_arm_z_m[i], float(arms[i].ref_pos[2]))

        def _ctrl_arm(arm: _TripleGripperSM, q: np.ndarray, dq: np.ndarray, closing: bool) -> List[float]:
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

        # STRICT ALL-PAIRS INTER-GRIPPER CONFLICT AUDIT (`data.contact` + exact `mj_geomDistance`)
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

        step_had_conflict = False
        for (i, j) in pair_keys:
            for ci in range(data.ncon):
                con = data.contact[ci]
                if (con.geom1 in sets[i] and con.geom2 in sets[j]) or (con.geom1 in sets[j] and con.geom2 in sets[i]):
                    pair_conflict_steps[(i, j)] += 1
                    step_had_conflict = True
                    break
        if step_had_conflict:
            total_conflict_steps += 1

        if k % 30 == 0:
            _wf()

    for _ in range(18):
        _wf()
    if ff_proc is not None:
        ff_proc.stdin.close()
        ff_proc.wait(timeout=30)
    rend.close()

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

    min_global_dist_m = min(pair_min_dist_m.values())
    all_cubes_ok = bool(n_cubes_correct == len(cubes))
    zero_conflict_ok = bool(total_conflict_steps == 0 and min_global_dist_m > 0.0)
    mission_success = bool(all_cubes_ok and zero_conflict_ok)

    return {
        "scene_id": scene["scene_id"],
        "use_mutual_cbf": use_mutual_cbf,
        "mission_success": mission_success,
        "all_cubes_correct": all_cubes_ok,
        "cubes_placed_correctly": f"{n_cubes_correct}/{len(cubes)}",
        "zero_conflict_ok": zero_conflict_ok,
        "total_conflict_steps": total_conflict_steps,
        "pair_conflict_steps": {f"arm{i+1}_arm{j+1}": v for (i, j), v in pair_conflict_steps.items()},
        "exact_min_inter_gripper_clearance_mm": round(min_global_dist_m * 1000.0, 2),
        "pair_exact_min_clearance_mm": {f"arm{i+1}_arm{j+1}": round(v * 1000.0, 2) for (i, j), v in pair_min_dist_m.items()},
        "total_mutual_cbf_interventions": sum(pair_cbf_interventions.values()),
        "pair_cbf_interventions": {f"arm{i+1}_arm{j+1}": v for (i, j), v in pair_cbf_interventions.items()},
        "max_arm_z_m": [round(z, 4) for z in max_arm_z_m],
        "steps_executed": k + 1,
        "per_cube_audit": per_cube_audit,
        "mp4": str(mp4_path) if mp4_path is not None else "",
    }


if __name__ == "__main__":
    out_dir = ROOT / "tier3_live" / "scenes_s1_triple_gripper_tidy"
    for idx, sc in enumerate(TRIPLE_GRIPPER_TIDY_SCENES):
        cands = render_triple_pre_scan(sc, out_dir / f"{sc['scene_id']}_som.png")
        cubes_det = [c for c in cands if c["geom_shape"] == "cube"]
        pads_det = [c for c in cands if c["geom_shape"] == "pad"]
        print(f"[{sc['scene_id']}] Pre-scan detected {len(cands)} blobs ({len(cubes_det)} cubes, {len(pads_det)} pads)", flush=True)
        assert len(cubes_det) == 6 and len(pads_det) == 6, f"Bad pre-scan detection: {cands}"

        def _nid(xy):
            return min(cands, key=lambda c: math.hypot(c["est_xy"][0] - xy[0], c["est_xy"][1] - xy[1]))["id"]

        arm_pairs = [
            [(_nid(sc["cubes"][i]["xy"]), _nid(sc["pads"][sc["gt_cube_to_pad"][i]]["xy"])) for i in (0, 1)],
            [(_nid(sc["cubes"][i]["xy"]), _nid(sc["pads"][sc["gt_cube_to_pad"][i]]["xy"])) for i in (2, 3)],
            [(_nid(sc["cubes"][i]["xy"]), _nid(sc["pads"][sc["gt_cube_to_pad"][i]]["xy"])) for i in (4, 5)],
        ]
        for mname, cbf in [("no_mutual_cbf", False), ("allpairs_reciprocal_3d_cbf", True)]:
            res = execute_triple_gripper_tidy(
                sc, cands, arm_pairs,
                use_mutual_cbf=cbf, seed=9600 + idx,
                mp4_path=out_dir / f"{sc['scene_id']}_{mname}_selftest.mp4",
            )
            print(
                f"  [{mname:26s}] ok={res['mission_success']} cubes={res['cubes_placed_correctly']} "
                f"conflicts={res['total_conflict_steps']} ({res['pair_conflict_steps']}) "
                f"min_clr={res['exact_min_inter_gripper_clearance_mm']}mm ({res['pair_exact_min_clearance_mm']}) "
                f"cbf={res['total_mutual_cbf_interventions']} max_z={res['max_arm_z_m']} steps={res['steps_executed']}",
                flush=True,
            )
