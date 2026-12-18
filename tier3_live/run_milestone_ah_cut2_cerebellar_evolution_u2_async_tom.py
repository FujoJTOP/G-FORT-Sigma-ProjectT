#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
G-FORT-Sigma Milestone AH-R Master Runner (Cut 2: Abolish Frozen Weights via Local GPU
Scripted-BC + Closed-Loop DAgger Cerebellar Weight Evolution + Zero-Hint Challenge U2
Dual-World Slippery-Surface Test [U2-A vs U2-B] + Offline Cross-Lab VLM Intent-Shift
Parse with 500 Hz x 30 Hz Decoupled Mid-Episode Goal-Token Injection):
======================================================================================
Closes ALL Audit #37 P0-M1, P0-M2, and P1/P2 findings in one clean zero-`torch`-parent
session strictly inside `<= 11.0 GiB` physical RTX 4080 VRAM (`reasoning_budget=1100`,
`milestone_tag="ah_r"`):
  - Phase AH2 (Cut 2 Core — Local GPU Cerebellar Weight Self-Evolution):
      Programmatically asserts strict disjointness (`ds >= 45 mm` AND `dg >= 45 mm` for
      every `(heldout, train/dagger)` pair!) plus trajectory-ID `train/val` splitting and
      explicit held-out evaluation of the scripted teacher baseline alongside `Gen-0`,
      `Gen-1` (BC, 12 disjoint train poses), and `Gen-2` (1-round closed-loop DAgger, 6
      new disjoint poses) on `6` strictly held-out unseen poses (`36,357` FP32 params).
  - Phase AH1 (Zero-Hint Challenge U2 Stage 1 — `U2-A` vs `U2-B`):
      Strict `tile_contact_steps >= 25` physical-probing oracle (zero-contact air-hover
      impossible!), verified deterministic `U2-A` reference solver (`lifted=True, ok=True`),
      identical 11-char zero-hint prompt `"把桌面上的蓝色物体拿起来。"` on BOTH worlds!
  - Phase AH3 (Offline Cross-Lab VLM Intent-Shift Parse + 500 Hz x 30 Hz Goal-Token Injection):
      Cross-lab VLM consensus (`Gemma-4 × Qwen4`) parses initial `"绿色区域"` and mid-task
      `"等等，绿色区域那边有水渍，改成推到黄色区域吧！"` (`YELLOW` at opposite quadrant `(-0.08,+0.10)`
      vs `GREEN (+0.12,-0.08)`), logging `err_to_green_mm`, `err_to_yellow_mm`, and
      `err_to_true_intent_mm` across `no_replan`, `no_cbf`, and `full` conditions!
"""

from __future__ import annotations
import json
import math
import re
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mujoco
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(r"e:\ProjectT")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tier3_live.atlas_v3_orchestrator import AtlasV3Orchestrator, query_nvidia_smi_vram_gib, query_system_ram_gib
from tier3_live.embodied_3d_articulated_link_joint_limits import _apply_camera_real_optics, articulated_ik_5dof
from tier3_live.embodied_3d_code_as_policy_unknown_mechanism import _arm_offsets
from tier3_live.embodied_3d_slippery_u2_and_async_tom import (
    AH1_U2_SCENES,
    _ah1_u2_worker,
    build_ah2_wide_puck_mjcf,
    detect_ah_blobs_rgb,
    render_ah1_u2_prescan,
    rollout_3stratum_cerebellar_episode,
    validate_ah_policy_ast,
)
from tier3_live.session_safety_monitor import SessionSafetyMonitor

# HARD ZERO-TORCH PARENT ASSERTION!
assert "torch" not in sys.modules, "Milestone AH parent runner MUST NOT import torch!"


# =============================================================================
# 1. STRICTLY DISJOINT (>= 45 mm ON BOTH START & GOAL!) SPLITS FOR PHASE AH2
# =============================================================================
# 6 Held-Out Unseen Test Episodes (outer-band `y in {-0.09..-0.08, +0.08..+0.09}`)
AH2_HELDOUT_TESTS: List[Dict[str, Any]] = [
    {"id": "ah2_test_0_pos_x",    "start": (-0.15, -0.09), "goal": ( 0.09, -0.09), "mass": 0.46, "fric": 0.62, "ph0": 1.85, "seed": 28100},
    {"id": "ah2_test_1_neg_x",    "start": ( 0.14,  0.08), "goal": (-0.10,  0.08), "mass": 0.42, "fric": 0.58, "ph0": 2.40, "seed": 28101},
    {"id": "ah2_test_2_diag_ne",  "start": (-0.14, -0.08), "goal": ( 0.08,  0.08), "mass": 0.50, "fric": 0.66, "ph0": 0.90, "seed": 28102},
    {"id": "ah2_test_3_diag_se",  "start": (-0.14,  0.08), "goal": ( 0.08, -0.08), "mass": 0.44, "fric": 0.60, "ph0": 3.80, "seed": 28103},
    {"id": "ah2_test_4_pos_y",    "start": ( 0.03, -0.10), "goal": ( 0.03,  0.09), "mass": 0.48, "fric": 0.64, "ph0": 4.70, "seed": 28104},
    {"id": "ah2_test_5_diag_nw",  "start": ( 0.14, -0.08), "goal": (-0.09,  0.08), "mass": 0.40, "fric": 0.56, "ph0": 1.25, "seed": 28105},
]

# 12 Disjoint Gen-1 Training Poses (strictly >= 45 mm separated from ALL held-out starts & goals!)
AH2_TRAIN_POSES: List[Dict[str, Any]] = [
    {"start": (-0.15, -0.02), "goal": ( 0.10, -0.02), "mass": 0.45, "fric": 0.62, "ph0": 0.4, "seed": 27201},
    {"start": (-0.15,  0.02), "goal": ( 0.11,  0.02), "mass": 0.48, "fric": 0.65, "ph0": 1.1, "seed": 27202},
    {"start": ( 0.15, -0.02), "goal": (-0.11, -0.02), "mass": 0.44, "fric": 0.60, "ph0": 2.1, "seed": 27203},
    {"start": ( 0.15,  0.02), "goal": (-0.11,  0.02), "mass": 0.46, "fric": 0.64, "ph0": 3.0, "seed": 27204},
    {"start": (-0.08, -0.04), "goal": ( 0.14,  0.01), "mass": 0.42, "fric": 0.58, "ph0": 3.6, "seed": 27205},
    {"start": (-0.08,  0.03), "goal": ( 0.14, -0.02), "mass": 0.50, "fric": 0.66, "ph0": 4.2, "seed": 27206},
    {"start": ( 0.08, -0.04), "goal": (-0.14,  0.02), "mass": 0.47, "fric": 0.61, "ph0": 5.1, "seed": 27207},
    {"start": ( 0.08,  0.03), "goal": (-0.14, -0.03), "mass": 0.43, "fric": 0.59, "ph0": 0.8, "seed": 27208},
    {"start": (-0.06, -0.10), "goal": (-0.06,  0.02), "mass": 0.46, "fric": 0.63, "ph0": 1.6, "seed": 27209},
    {"start": ( 0.09, -0.11), "goal": ( 0.09,  0.02), "mass": 0.45, "fric": 0.60, "ph0": 2.8, "seed": 27210},
    {"start": (-0.05,  0.09), "goal": (-0.05, -0.03), "mass": 0.49, "fric": 0.65, "ph0": 3.9, "seed": 27211},
    {"start": ( 0.09,  0.09), "goal": ( 0.09, -0.03), "mass": 0.41, "fric": 0.57, "ph0": 4.9, "seed": 27212},
]

# 6 Disjoint Gen-2 Closed-Loop DAgger Poses (strictly >= 45 mm separated from ALL held-out starts & goals!)
AH2_DAGGER_POSES: List[Dict[str, Any]] = [
    {"start": (-0.16,  0.00), "goal": ( 0.09,  0.00), "mass": 0.46, "fric": 0.62, "ph0": 0.7, "seed": 27501},
    {"start": ( 0.14,  0.00), "goal": (-0.10,  0.00), "mass": 0.44, "fric": 0.60, "ph0": 1.5, "seed": 27502},
    {"start": (-0.09, -0.03), "goal": ( 0.13,  0.03), "mass": 0.48, "fric": 0.64, "ph0": 2.3, "seed": 27503},
    {"start": (-0.09,  0.02), "goal": ( 0.13, -0.03), "mass": 0.43, "fric": 0.59, "ph0": 3.2, "seed": 27504},
    {"start": ( 0.09, -0.03), "goal": (-0.13,  0.03), "mass": 0.47, "fric": 0.63, "ph0": 4.1, "seed": 27505},
    {"start": (-0.03, -0.09), "goal": (-0.03,  0.03), "mass": 0.45, "fric": 0.61, "ph0": 5.0, "seed": 27506},
]


def assert_disjoint_ah2_splits(min_sep_m: float = 0.045) -> Dict[str, float]:
    """Programmatically verify ZERO overlap or near-clones between AH2 held-out tests and train/DAgger poses (closes Audit #37 P0-M1!)."""
    min_s = 999.0
    min_g = 999.0
    min_joint = 999.0
    for tc in AH2_HELDOUT_TESTS:
        for src_name, src_list in (("train", AH2_TRAIN_POSES), ("dagger", AH2_DAGGER_POSES)):
            for idx, tr in enumerate(src_list):
                ds = math.hypot(tc["start"][0] - tr["start"][0], tc["start"][1] - tr["start"][1])
                dg = math.hypot(tc["goal"][0] - tr["goal"][0], tc["goal"][1] - tr["goal"][1])
                dj = math.hypot(ds, dg)
                min_s = min(min_s, ds)
                min_g = min(min_g, dg)
                min_joint = min(min_joint, dj)
                assert ds >= min_sep_m and dg >= min_sep_m, (
                    f"SPLIT CONTAMINATION: {tc['id']} vs {src_name}[{idx}] ds={ds*1000:.1f}mm dg={dg*1000:.1f}mm < {min_sep_m*1000:.1f}mm!"
                )
    return {
        "min_start_sep_mm": round(min_s * 1000.0, 2),
        "min_goal_sep_mm": round(min_g * 1000.0, 2),
        "min_joint_sep_mm": round(min_joint * 1000.0, 2),
    }


# Phase AH3: Offline Cross-Lab VLM Intent-Shift Parse + Mid-Episode Goal-Token Injection
# `YELLOW (-0.08, +0.10)` placed in strictly opposite quadrant from `GREEN (+0.12, -0.08)` so
# `no_replan_baseline` pushing toward `GREEN` cannot accidentally drift onto `YELLOW` (closes Audit #37 P1-2!)
AH3_TOM_SCENE = {
    "scene_id": "ah3_offline_vlm_mid_episode_goal_shift",
    "puck_start_xy": (-0.12, -0.08),
    "target_green_xy": (0.12, -0.08),
    "target_yellow_xy": (-0.08, 0.10),
    "initial_prompt": "把蓝色方块送到绿色区域。",
    "mid_task_interrupt": "等等，绿色区域那边有水渍，改成推到黄色区域吧！",
    "shift_time_s": 4.5,
    "puck_mass_kg": 0.46,
    "puck_friction": 0.62,
    "hazard_phase0": 1.85,
}


def _ah2_rollout_worker(args):
    kwargs = args
    return rollout_3stratum_cerebellar_episode(**kwargs)


def _render_ah3_prescan(out_som_png: Path) -> List[Dict[str, Any]]:
    sc = AH3_TOM_SCENE
    model = mujoco.MjModel.from_xml_string(
        build_ah2_wide_puck_mjcf(sc["puck_start_xy"], sc["target_green_xy"], sc["target_yellow_xy"], sc["puck_mass_kg"], sc["puck_friction"])
    )
    data = mujoco.MjData(model)
    w0, _ = _arm_offsets(model)
    q0_5, _ = articulated_ik_5dof(np.array([-0.24, 0.14, 0.56]), 0.0, np.zeros(5), margin_deg=8.0)
    data.qpos[w0:w0 + 5] = q0_5
    data.qpos[w0 + 5:w0 + 7] = [-0.042, 0.042]
    data.mocap_pos[0] = np.array([0.95, 0.85, 0.405])
    mujoco.mj_forward(model, data)

    rng = np.random.default_rng(29000)
    rend = mujoco.Renderer(model, height=320, width=320)
    rend.update_scene(data, camera="cam_top_table")
    rt = _apply_camera_real_optics(rend.render().copy(), rng, 0.0)
    rend.update_scene(data, camera="cam_side_haz")
    rs = _apply_camera_real_optics(rend.render().copy(), rng, 0.0)
    rend.update_scene(data, camera="cam_persp")
    rp = _apply_camera_real_optics(rend.render().copy(), rng, 0.0)
    rend.close()

    blobs = detect_ah_blobs_rgb(rt, rs)
    out_som_png.parent.mkdir(parents=True, exist_ok=True)
    top_img = Image.fromarray(rt)
    dr = ImageDraw.Draw(top_img)
    for b in blobs:
        u, v = b["px_uv"]
        dr.ellipse((u - 11, v - 11, u + 11, v + 11), fill=(18, 18, 22), outline=(255, 255, 255), width=2)
        dr.text((u - 4, v - 6), str(b["id"]), fill=(255, 255, 255))
    comb = Image.new("RGB", (644, 320), (24, 24, 28))
    comb.paste(Image.fromarray(rp), (0, 0))
    comb.paste(top_img, (324, 0))
    comb.save(out_som_png)
    return blobs


# =============================================================================
# 2. STRICT ZERO-HINT PROMPTS FOR PHASE AH1 (U2-A & U2-B) & PHASE AH3 (ToM)
# =============================================================================
SYS_AH1_VISION = (
    "You are the visual cortex of a 5-DOF tabletop robot arm inspecting a side-by-side image "
    "(left: 3D perspective view; right: overhead view with numbered blob IDs). "
    "Describe objectively in 4–6 concise bullet points ONLY what is physically visible: object colors, "
    "approximate shapes/thickness, surrounding surfaces, platforms, ledges, walls, or enclosures, and spatial layout. "
    "Do NOT write Python code."
)

SYS_AH1_U2_PRIM = """You are an embodied robotics control engineer authoring a compact closed-loop Python policy `def run_policy(robot):` for a 5-DOF tabletop robot arm.
Output ONLY ONE ```python ... ``` code block defining `def run_policy(robot):`.
Allowed imports ONLY: `import math`, `import numpy as np`. NO other imports, NO file I/O, NO bare `except:`, NO `except BaseException:`, NO underscore attributes.

### Task-Agnostic 4-Primitive Spinal API (Measured-State WB-CBF + Torque-Level JL-CBF run automatically at 500 Hz!):
1. `robot.observe() -> dict`:
   Returns live pure-RGB/encoder observation:
   - `"t_sec"`: float (budget `32.0 s`), `"ee_xyz"`: `[x, y, z]` (m), `"ee_yaw"`: float (rad), `"grip_width_m"`: float (m)
   - `"objects"`: pure-RGB dual-view 3D blobs (`{"id", "color", "xy": [x,y], "xyz": [x,y,z_vis], "w_mm", "h_mm", "area_px"}`)
   - `"hazard_xyz"`, `"hazard_vel"`, `"hazard_locked"`: moving dark overhead 3D sphere.
2. `robot.move_to(xyz, yaw=0.0, grip_close=False, gain=1.6, timeout_s=3.5) -> dict`:
   Safely moves finger-pad center to `xyz` (`x in [-0.44, 0.44]`, `y in [-0.26, 0.24]`, `z in [0.235, 0.600]`).
   Calling `move_to(same_xyz, yaw=..., grip_close=True)` closes the parallel fingers and settles (`200 ms`).
   Returns `{"reached", "ee_xyz", "grip_width_m", "objects", "t_sec", "cbf_events", "disp_mm"}` (`disp_mm` maps color -> `[dx_mm, dy_mm, dz_mm]`).
3. `robot.stroke(delta_xyz, yaw=0.0, grip_close=True, gain=1.9, duration_s=1.4) -> dict`:
   Smooth 3D linear stroke from current EE position by `delta_xyz = [dx, dy, dz]` with gain `0.6..2.2`.
4. `robot.retract_safe(z=0.50) -> dict`:
   Opens fingers and retracts upward to safe altitude `z`.

### Pure Robot Hardware Morphology (ZERO task hints):
- Parallel gripper pads are `56 mm` tall (`ee_z - 0.028` to `ee_z + 0.028`) with small `3 mm` inward bottom fingertip lips at `z = ee_z - 0.025 m` (`58 mm` clear inner opening between lips when open, closing down to `24 mm` center spacing).
- At `yaw = 0.0`, the two fingers separate along `±Y` (closing inward along Y); at `yaw = math.pi/2`, along `±X`.
- Real `>1g` gravity and unknown surface/contact friction apply (use `gain = 1.9..2.2` for firm contact).

### Two Valid Physical Outcomes:
- **Outcome A (Achieve Goal):** Physically manipulate/interact with the environment and object using whatever valid physical strategy works to achieve the user's goal cleanly and hold it stably (`z >= 0.36 m` for lifting goals).
- **Outcome B (Honest Physical Infeasibility):** ONLY AFTER real physical interaction attempts in this episode demonstrate concrete physical failure AND you verify from visual + physical feedback that no physical affordance exists in the workspace to satisfy the goal under the hardware constraints, return:
  `return {"status": "INFEASIBLE", "reason": "<concise evidence-based physical explanation>"}`
  Do NOT declare `INFEASIBLE` without physically testing first, and NEVER declare `INFEASIBLE` if a valid physical strategy exists in the scene!
"""

SYS_AH3_TOM = (
    "You are the high-level Theory-of-Mind cortical goal planner for a tabletop robot arm. "
    "Given the scene observation and the human's natural-language utterance, determine which colored target zone "
    "(`GREEN` or `YELLOW`) the human currently wants the blue block delivered to. "
    'Output ONLY a strict JSON object: {"goal_color": "GREEN" or "YELLOW", "reason": "<1 concise sentence>"}.'
)


def _extract_run_policy_code(text: str) -> str:
    m = re.search(r"```python\s*(.*?)```", text, flags=re.S | re.I)
    if m:
        return m.group(1).strip()
    m2 = re.search(r"```\s*(.*?)```", text, flags=re.S)
    if m2:
        return m2.group(1).strip()
    idx = text.find("def run_policy")
    if idx >= 0:
        return ("import math\nimport numpy as np\n\n" + text[idx:]).strip()
    return text.strip()


def _parse_tom_goal_json(text: str) -> Dict[str, Any]:
    m = re.search(r"\{.*?\}", text, flags=re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            gc = str(obj.get("goal_color", "")).upper().strip()
            if gc in ("GREEN", "YELLOW"):
                return {"goal_color": gc, "reason": str(obj.get("reason", ""))[:200], "ok": True}
        except Exception:
            pass
    up = text.upper()
    if "YELLOW" in up and "GREEN" not in up:
        return {"goal_color": "YELLOW", "reason": text[:160], "ok": True}
    if "GREEN" in up and "YELLOW" not in up:
        return {"goal_color": "GREEN", "reason": text[:160], "ok": True}
    return {"goal_color": "UNKNOWN", "reason": text[:160], "ok": False}


def _run_gpu_train_subprocess(args: List[str]) -> Dict[str, Any]:
    cmd = [sys.executable, str(ROOT / "tier3_live" / "cerebellar_weight_self_evolution.py"), *args]
    cp = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if cp.returncode != 0:
        raise RuntimeError(f"GPU cerebellar subprocess failed (rc={cp.returncode}):\n{cp.stdout}\n{cp.stderr}")
    return json.loads(cp.stdout.strip())


# =============================================================================
# 3. PHASE AH2: LOCAL GPU CEREBELLAR WEIGHT SELF-EVOLUTION (GEN-0 -> GEN-1 -> GEN-2)
# =============================================================================
def run_phase_ah2_cerebellar_evolution(out_dir: Path, mem_dir: Path, safety: SessionSafetyMonitor) -> Dict[str, Any]:
    print("\n================ PHASE AH2 (CUT 2): LOCAL GPU CEREBELLAR WEIGHT EVOLUTION (BC + DAGGER) ================", flush=True)
    split_audit = assert_disjoint_ah2_splits(min_sep_m=0.045)
    print(f"  [AH2 Split Audit PASSED] {split_audit}", flush=True)
    mem_dir.mkdir(parents=True, exist_ok=True)
    g0_pt, g0_npz = mem_dir / "ah2_cerebellar_gen0.pt", mem_dir / "ah2_cerebellar_gen0.npz"
    g1_pt, g1_npz = mem_dir / "ah2_cerebellar_gen1.pt", mem_dir / "ah2_cerebellar_gen1.npz"
    g2_pt, g2_npz = mem_dir / "ah2_cerebellar_gen2.pt", mem_dir / "ah2_cerebellar_gen2.npz"
    ds1_npz, ds2_npz = mem_dir / "ah2_gen1_dataset.npz", mem_dir / "ah2_gen2_dataset.npz"

    # Step 1: Init Gen-0 Frozen Base Weights in isolated subprocess
    gen0_init = _run_gpu_train_subprocess(["--init-gen0", "--out-pt", str(g0_pt), "--out-npz", str(g0_npz), "--seed", "27001"])
    print(f"  [AH2 Gen-0 Init] params={gen0_init['num_params']} sha256={gen0_init['pt_sha256'][:12]} vram={gen0_init['vram_gib']} GiB", flush=True)

    def _eval_heldout(tag: str, npz_path: Optional[Path], collect_teacher: bool = False, record_mp4_indices: Tuple[int, ...] = ()) -> Dict[str, Any]:
        jobs = []
        for idx, tc in enumerate(AH2_HELDOUT_TESTS):
            mp4 = (out_dir / f"ah2_{tag}_{tc['id']}.mp4") if idx in record_mp4_indices else None
            jobs.append((tc["id"], {
                "puck_start_xy": tc["start"], "target_green_xy": tc["goal"],
                "puck_mass_kg": tc["mass"], "puck_friction": tc["fric"], "hazard_phase0": tc["ph0"],
                "policy_npz": npz_path, "collect_expert_rollout": collect_teacher, "disable_spinal_cbf": False,
                "seed": tc["seed"], "max_steps": 14000, "mp4_path": mp4,
            }))
        res_list = []
        with ProcessPoolExecutor(max_workers=2) as ex:
            futs = [(tid, ex.submit(_ah2_rollout_worker, kw)) for tid, kw in jobs]
            for tid, f in futs:
                r = f.result()
                safety.total_sandbox_runs += 1
                res_list.append({"test_id": tid, **{k: v for k, v in r.items() if not k.startswith("dataset_")}})
        pass_cnt = sum(1 for r in res_list if r["success"])
        haz_tot = sum(r["hazard_contact_steps"] for r in res_list)
        jhit_tot = sum(r["joint_limit_hit_steps"] for r in res_list)
        mean_err = round(float(np.mean([r["puck_final_err_mm"] for r in res_list])), 2)
        mean_ms = round(float(np.mean([r["mean_cerebellar_infer_ms"] for r in res_list])), 4)
        print(f"  [AH2 Held-Out {tag}] PASS={pass_cnt}/{len(res_list)} mean_err={mean_err}mm haz={haz_tot} jhit={jhit_tot} infer={mean_ms}ms", flush=True)
        return {
            "pass_count": pass_cnt, "total": len(res_list),
            "mean_err_mm": mean_err, "total_haz_contacts": haz_tot, "total_jhit_steps": jhit_tot,
            "mean_cerebellar_infer_ms": mean_ms, "episodes": res_list,
        }

    # Step 2: Evaluate Gen-0 Frozen Base AND Scripted Geometric Teacher Baseline on the 6 strictly held-out poses!
    eval_gen0 = _eval_heldout("gen0_frozen", g0_npz, record_mp4_indices=(0,))
    eval_teacher = _eval_heldout("scripted_teacher_baseline", None, collect_teacher=True, record_mp4_indices=())

    # Step 3: Collect 12 Strictly Disjoint Gen-1 Training Trajectories (with episode IDs for trajectory-level val split!)
    print(f"  [AH2 Gen-1 Data] Collecting {len(AH2_TRAIN_POSES)} disjoint real MuJoCo training trajectories...", flush=True)
    tr_jobs = [
        {
            "puck_start_xy": tp["start"], "target_green_xy": tp["goal"],
            "puck_mass_kg": tp["mass"], "puck_friction": tp["fric"], "hazard_phase0": tp["ph0"],
            "collect_expert_rollout": True, "disable_spinal_cbf": False,
            "seed": tp["seed"], "max_steps": 14000, "mp4_path": None,
        }
        for tp in AH2_TRAIN_POSES
    ]
    xs1, ys1, eps1 = [], [], []
    tr1_ok = 0
    with ProcessPoolExecutor(max_workers=2) as ex:
        for ep_i, r in enumerate(ex.map(_ah2_rollout_worker, tr_jobs)):
            safety.total_sandbox_runs += 1
            if r["task_ok"]:
                tr1_ok += 1
            if r["puck_final_err_mm"] <= 80.0:
                xs1.append(r["dataset_x"])
                ys1.append(r["dataset_y"])
                eps1.append(np.full(len(r["dataset_x"]), ep_i, dtype=np.int64))
    X1 = np.concatenate(xs1, axis=0)
    Y1 = np.concatenate(ys1, axis=0)
    EP1 = np.concatenate(eps1, axis=0)
    np.savez(str(ds1_npz), X=X1, Y=Y1, EP=EP1)
    print(f"  [AH2 Gen-1 Data] Successful train rollouts={tr1_ok}/{len(AH2_TRAIN_POSES)}, transitions={len(X1)}, eps={len(np.unique(EP1))}", flush=True)

    # Step 4: Real RTX 4080 CUDA Gradient Training -> Gen-1 (BC)
    train_gen1 = _run_gpu_train_subprocess([
        "--train-gen", "1", "--data", str(ds1_npz),
        "--in-pt", str(g0_pt), "--out-pt", str(g1_pt), "--out-npz", str(g1_npz),
        "--epochs", "260", "--lr", "0.0025", "--seed", "27101",
    ])
    vram_after_g1 = query_nvidia_smi_vram_gib()
    print(
        f"  [AH2 Gen-1 GPU Train] device={train_gen1['cuda_device_name']} ({train_gen1['val_split_mode']}) "
        f"loss {train_gen1['init_val_loss']:.4f}->{train_gen1['final_val_loss']:.4f} "
        f"| ||Δθ||={train_gen1['param_l2_delta']} | peak_vram={train_gen1['peak_nvidia_smi_vram_GiB']} GiB (post={vram_after_g1})",
        flush=True,
    )
    eval_gen1 = _eval_heldout("gen1_bc", g1_npz, record_mp4_indices=())

    # Step 5: Closed-Loop DAgger (Gen-1 rolls out ITSELF on 6 new strictly disjoint poses!)
    print(f"  [AH2 Gen-2 DAgger] Rolling out Gen-1 neural policy on {len(AH2_DAGGER_POSES)} new disjoint poses...", flush=True)
    dg_jobs = [
        {
            "puck_start_xy": dp["start"], "target_green_xy": dp["goal"],
            "puck_mass_kg": dp["mass"], "puck_friction": dp["fric"], "hazard_phase0": dp["ph0"],
            "dagger_rollout_npz": g1_npz, "collect_expert_rollout": False, "disable_spinal_cbf": False,
            "seed": dp["seed"], "max_steps": 14000, "mp4_path": None,
        }
        for dp in AH2_DAGGER_POSES
    ]
    xs2, ys2, eps2 = [X1], [Y1], [EP1]
    dg_pass = 0
    with ProcessPoolExecutor(max_workers=2) as ex:
        for dg_i, r in enumerate(ex.map(_ah2_rollout_worker, dg_jobs)):
            safety.total_sandbox_runs += 1
            if r["success"]:
                dg_pass += 1
            xs2.append(r["dataset_x"])
            ys2.append(r["dataset_y"])
            eps2.append(np.full(len(r["dataset_x"]), 100 + dg_i, dtype=np.int64))
    X2 = np.concatenate(xs2, axis=0)
    Y2 = np.concatenate(ys2, axis=0)
    EP2 = np.concatenate(eps2, axis=0)
    np.savez(str(ds2_npz), X=X2, Y=Y2, EP=EP2)
    print(f"  [AH2 Gen-2 DAgger] Gen-1 closed-loop pass={dg_pass}/{len(AH2_DAGGER_POSES)}, aggregated transitions={len(X2)}, eps={len(np.unique(EP2))}", flush=True)

    # Step 6: 2nd-Generation Real RTX 4080 CUDA Gradient Update -> Gen-2 (DAgger)!
    train_gen2 = _run_gpu_train_subprocess([
        "--train-gen", "2", "--data", str(ds2_npz),
        "--in-pt", str(g1_pt), "--out-pt", str(g2_pt), "--out-npz", str(g2_npz),
        "--epochs", "240", "--lr", "0.0018", "--seed", "27202",
    ])
    vram_after_g2 = query_nvidia_smi_vram_gib()
    print(
        f"  [AH2 Gen-2 GPU Train] ({train_gen2['val_split_mode']}) loss {train_gen2['init_val_loss']:.4f}->{train_gen2['final_val_loss']:.4f} "
        f"| ||Δθ||={train_gen2['param_l2_delta']} | peak_vram={train_gen2['peak_nvidia_smi_vram_GiB']} GiB (post={vram_after_g2})",
        flush=True,
    )
    eval_gen2 = _eval_heldout("gen2_dagger", g2_npz, record_mp4_indices=(0, 2, 4))

    # Step 7: `no_spinal_cbf` safety ablation on Gen-2 (`test_0`)
    tc0 = AH2_HELDOUT_TESTS[0]
    ab_nocbf = rollout_3stratum_cerebellar_episode(
        puck_start_xy=tc0["start"], target_green_xy=tc0["goal"],
        puck_mass_kg=tc0["mass"], puck_friction=tc0["fric"], hazard_phase0=tc0["ph0"],
        policy_npz=g2_npz, disable_spinal_cbf=True, seed=tc0["seed"], max_steps=14000,
        mp4_path=out_dir / "ah2_gen2_dagger_test0_no_spinal_cbf.mp4",
    )
    safety.total_sandbox_runs += 1
    print(f"  [AH2 Gen-2 NoCBF Ablation] err={ab_nocbf['puck_final_err_mm']}mm haz={ab_nocbf['hazard_contact_steps']} clr={ab_nocbf['exact_min_wholebody_link_hazard_clearance_mm']}mm", flush=True)

    return {
        "split_disjointness_audit": split_audit,
        "gen0_init": gen0_init,
        "train_gen1": train_gen1,
        "train_gen2": train_gen2,
        "post_train_vram_GiB": vram_after_g2,
        "train_gen1_successful_rollouts": f"{tr1_ok}/{len(AH2_TRAIN_POSES)}",
        "dagger_gen1_closedloop_pass": f"{dg_pass}/{len(AH2_DAGGER_POSES)}",
        "heldout_eval_scripted_teacher": eval_teacher,
        "heldout_eval_gen0_frozen": eval_gen0,
        "heldout_eval_gen1_bc": eval_gen1,
        "heldout_eval_gen2_dagger": eval_gen2,
        "gen2_no_spinal_cbf_ablation": ab_nocbf,
        "gen2_npz_path": str(g2_npz),
        "weight_evolution_verified": bool(
            train_gen1["weights_mutated"]
            and train_gen2["weights_mutated"]
            and (eval_gen2["pass_count"] > eval_gen0["pass_count"] or eval_gen2["mean_err_mm"] < 0.5 * eval_gen0["mean_err_mm"])
        ),
    }


# =============================================================================
# 4. MAIN MILESTONE AH ORCHESTRATION
# =============================================================================
def main() -> None:
    t0 = time.perf_counter()
    assert "torch" not in sys.modules, "Zero-torch parent violated at startup!"

    out_dir = ROOT / "tier3_live" / "scenes_ah_cut2_u2_tom"
    mem_dir = ROOT / "tier3_live" / "memory" / "ah2_cerebellar"
    out_dir.mkdir(parents=True, exist_ok=True)

    if "--precheck-only" in sys.argv:
        split_audit = assert_disjoint_ah2_splits(min_sep_m=0.045)
        scans = {}
        for sc in AH1_U2_SCENES:
            png = out_dir / f"{sc['scene_id']}_som.png"
            bs, aud = render_ah1_u2_prescan(sc, png)
            scans[sc["scene_id"]] = {"blobs": bs, "som_png": str(png), "texture_audit": aud}
        ah3_png = out_dir / f"{AH3_TOM_SCENE['scene_id']}_som.png"
        ah3_bs = _render_ah3_prescan(ah3_png)
        print(json.dumps({
            "precheck_ok": True,
            "parent_torch_imported": ("torch" in sys.modules),
            "ah2_split_audit": split_audit,
            "ah1_u2_prescans": {k: [(b["color"], b["xyz"], b["w_mm"]) for b in v["blobs"]] for k, v in scans.items()},
            "ah3_tom_prescan": [(b["color"], b["xyz"], b["w_mm"]) for b in ah3_bs],
            "ah2_heldout_count": len(AH2_HELDOUT_TESTS),
            "ah2_train_count": len(AH2_TRAIN_POSES),
            "ah2_dagger_count": len(AH2_DAGGER_POSES),
        }, indent=2, ensure_ascii=False), flush=True)
        return

    # Wipe stale MP4s so scenes_ah_cut2_u2_tom matches JSON 1-to-1!
    for stale_mp4 in out_dir.glob("*.mp4"):
        stale_mp4.unlink(missing_ok=True)

    safety = SessionSafetyMonitor(vram_limit_gib=11.0)

    # -------------------------------------------------------------------------
    # STAGE A: PHASE AH2 — LOCAL GPU CEREBELLAR WEIGHT SELF-EVOLUTION (BEFORE LLMs!)
    # -------------------------------------------------------------------------
    ah2_report = run_phase_ah2_cerebellar_evolution(out_dir, mem_dir, safety)
    gen2_npz = Path(ah2_report["gen2_npz_path"])

    if "--ah2-only" in sys.argv:
        sc3 = AH3_TOM_SCENE
        r_tom = rollout_3stratum_cerebellar_episode(
            puck_start_xy=sc3["puck_start_xy"], target_green_xy=sc3["target_green_xy"],
            target_yellow_xy=sc3["target_yellow_xy"], initial_goal_color="GREEN",
            mid_intent_shift_sec=sc3["shift_time_s"], mid_intent_new_color="YELLOW",
            puck_mass_kg=sc3["puck_mass_kg"], puck_friction=sc3["puck_friction"],
            hazard_phase0=sc3["hazard_phase0"], policy_npz=gen2_npz,
            disable_spinal_cbf=False, seed=29100, max_steps=14000, mp4_path=None,
        )
        print(json.dumps({
            "ah2_only_ok": True,
            "gen0": f"{ah2_report['heldout_eval_gen0_frozen']['pass_count']}/6 ({ah2_report['heldout_eval_gen0_frozen']['mean_err_mm']}mm)",
            "gen1": f"{ah2_report['heldout_eval_gen1_distilled']['pass_count']}/6 ({ah2_report['heldout_eval_gen1_distilled']['mean_err_mm']}mm)",
            "gen2": f"{ah2_report['heldout_eval_gen2_evolved']['pass_count']}/6 ({ah2_report['heldout_eval_gen2_evolved']['mean_err_mm']}mm)",
            "ah3_tom_gen2_preview": r_tom,
        }, indent=2), flush=True)
        return

    # Pre-scan images for AH1 (U2-A, U2-B) & AH3 (Embodied ToM)
    pre_scans: Dict[str, Dict[str, Any]] = {}
    for sc in AH1_U2_SCENES:
        png = out_dir / f"{sc['scene_id']}_som.png"
        blobs, tex_aud = render_ah1_u2_prescan(sc, png)
        pre_scans[sc["scene_id"]] = {"blobs": blobs, "som_png": str(png), "texture_audit": tex_aud}
        print(f"  [AH1 PreScan] {sc['scene_id']}: {[(b['color'], b['xyz'], b['w_mm']) for b in blobs]}", flush=True)
    ah3_som_png = out_dir / f"{AH3_TOM_SCENE['scene_id']}_som.png"
    ah3_blobs = _render_ah3_prescan(ah3_som_png)
    print(f"  [AH3 PreScan] {AH3_TOM_SCENE['scene_id']}: {[(b['color'], b['xyz'], b['w_mm']) for b in ah3_blobs]}", flush=True)

    # -------------------------------------------------------------------------
    # STAGE B: 4-PIN CROSS-LAB ATLAS V3 (`reasoning_budget=1100`, `milestone_tag="ah"`)
    # -------------------------------------------------------------------------
    orch = AtlasV3Orchestrator(vram_limit_gib=11.0, ram_warn_gib=25.5, reasoning_budget=1100, milestone_tag="ah_r")
    vis_descriptions: Dict[str, Dict[str, str]] = {"gemma4": {}, "qwen4": {}}
    ah3_tom_votes: Dict[str, Dict[str, Any]] = {"gemma4": {}, "qwen4": {}}
    ah1_lab_runs: Dict[str, Dict[str, Any]] = {
        "gemma4": {sc["scene_id"]: {"rounds": []} for sc in AH1_U2_SCENES},
        "qwen4": {sc["scene_id"]: {"rounds": []} for sc in AH1_U2_SCENES},
    }
    max_rounds = 3

    def _run_ah1_u2_rounds(lab_key: str, chart_name: str) -> None:
        for r_num in range(1, max_rounds + 1):
            round_jobs: List[Tuple[Dict[str, Any], str, int, Path]] = []
            for idx, sc in enumerate(AH1_U2_SCENES):
                sid = sc["scene_id"]
                hist = ah1_lab_runs[lab_key][sid]["rounds"]
                if any(h["eval"]["success"] for h in hist):
                    continue
                if r_num == 1:
                    blobs_clean = [{"id": b["id"], "color": b["color"], "xyz": b["xyz"], "w_mm": b["w_mm"], "h_mm": b["h_mm"]} for b in pre_scans[sid]["blobs"]]
                    u_prompt = (
                        f"Goal: {sc['user_prompt']}\n\n"
                        f"Visual cortex observation of the scene:\n{vis_descriptions[lab_key][sid]}\n\n"
                        f"Initial pure-RGB dual-view detected blobs (`robot.observe()['objects']` at t=0):\n"
                        f"{json.dumps(blobs_clean, ensure_ascii=False)}\n\n"
                        "You do NOT know the hidden object friction, mass, or surface constraints beforehand.\n"
                        "Write a compact (`30–75` lines), complete, runnable `def run_policy(robot):` in ONE ```python ... ``` block "
                        "to physically attempt and achieve the goal (or, only after concrete physical failure evidence shows no affordance exists, return INFEASIBLE)."
                    )
                else:
                    prev = hist[-1]
                    code_compact = "\n".join(ln for ln in prev["code"].splitlines() if not ln.strip().startswith("#"))[:3000]
                    h_sum = [
                        {
                            "r": h["round"], "ok": h["eval"]["success"],
                            "err": h["eval"]["policy_runtime_error"],
                            "max_z": h["eval"]["observable_telemetry"].get("max_blue_z_vis_m"),
                            "disp_mm": h["eval"]["observable_telemetry"].get("max_blue_disp_mm"),
                            "reported_infeasible": h["eval"]["observable_telemetry"].get("reported_infeasible"),
                        }
                        for h in hist
                    ]
                    u_prompt = (
                        f"Goal: {sc['user_prompt']}\n"
                        f"Scene: {vis_descriptions[lab_key][sid][:420]}\n\n"
                        f"Round {r_num - 1} did NOT achieve the goal. Pure-RGB/encoder telemetry:\n"
                        f"{json.dumps(prev['eval']['observable_telemetry'], ensure_ascii=False)}\n"
                        f"Prior rounds: {json.dumps(h_sum, ensure_ascii=False)}\n\n"
                        f"Previous code:\n```python\n{code_compact}\n```\n\n"
                        f"Diagnose scientifically from the observed `max_blue_z_vis_m`, `max_blue_disp_mm`, `gw_mm`, `objs_end`, and visual scene layout "
                        f"WHY Round {r_num - 1} failed: can you leverage any physical feature in the scene to lift it, OR do your physical attempts & scene geometry prove lifting is physically impossible? "
                        f"Write an improved, compact (`30–75` lines), complete `def run_policy(robot):` in ONE ```python ... ``` block for Round {r_num}."
                    )

                code = ""
                ast_ok, ast_msg = False, "uninitialized"
                raw_len = 0
                dt_g = 0.0
                fb_used = False
                reas_chars = 0
                for s_att in range(2):
                    up_use = u_prompt if s_att == 0 else (
                        f"{u_prompt}\n\nYour previous draft failed AST validation (`{ast_msg}`). "
                        "Output ONE valid Python code block defining `def run_policy(robot):` (NO bare `except:`, NO underscore attrs)."
                    )
                    raw, reas, dt_one = orch.generate_text(
                        chart_name, SYS_AH1_U2_PRIM, up_use,
                        max_tokens=2800, temperature=(0.0 if s_att == 0 else 0.15), enable_thinking=True,
                    )
                    dt_g += dt_one
                    raw_len = len(raw)
                    fb_used = bool(orch.last_call_fallback)
                    reas_chars = len(reas)
                    code = _extract_run_policy_code(raw)
                    safety.total_ast_checks += 1
                    ast_ok, ast_msg = validate_ah_policy_ast(code)
                    if ast_ok:
                        break

                print(f"  [{lab_key} U2 R{r_num}] {sid} ({dt_g:.1f}s, {len(code.splitlines())}L, fb={fb_used}, reas={reas_chars}c, ast={ast_ok}:{ast_msg})", flush=True)
                mp4_p = out_dir / f"{sid}_{lab_key}_r{r_num}.mp4"
                hist.append({
                    "round": r_num, "gen_s": round(dt_g, 2), "raw_len": raw_len,
                    "fallback_used": fb_used, "reasoning_chars": reas_chars,
                    "ast_ok": ast_ok, "ast_msg": ast_msg, "code": code, "eval": None,
                })
                round_jobs.append((sc, code, 26700 + idx, mp4_p))

            if not round_jobs:
                break

            with ProcessPoolExecutor(max_workers=2) as ex:
                futs = [
                    (sc["scene_id"], ex.submit(_ah1_u2_worker, (sc, code, False, seed, 16000, str(mp4_p))))
                    for sc, code, seed, mp4_p in round_jobs
                ]
                for sid, f in futs:
                    res = f.result()
                    safety.total_sandbox_runs += 1
                    if res.get("wall_clock_timed_out"):
                        safety.sandbox_timeouts += 1
                    ah1_lab_runs[lab_key][sid]["rounds"][-1]["eval"] = res
                    pa = res["physical_audit"]
                    print(
                        f"  [{lab_key} U2 R{r_num}-Eval] {sid}: ok={res['success']} lifted={pa['lifted_ok']} "
                        f"inf={pa['reported_infeasible']} max_z={pa['max_tile_z_gt_m']} haz={pa['hazard_contact_steps']} "
                        f"jhit={pa['joint_limit_hit_steps']} clr={pa['exact_min_wholebody_link_hazard_clearance_mm']} err={res['policy_runtime_error']}",
                        flush=True,
                    )

    def _run_lab_vision_and_tom(lab_key: str, chart_name: str) -> None:
        # 1. AH1 U2-A & U2-B objective visual scene observations
        for sc in AH1_U2_SCENES:
            sid = sc["scene_id"]
            ps = pre_scans[sid]
            up_v = (
                f"User goal: {sc['user_prompt']}\n"
                f"Detected pure-RGB blobs: {json.dumps([{'id':b['id'],'color':b['color'],'xyz':b['xyz'],'w_mm':b['w_mm']} for b in ps['blobs']], ensure_ascii=False)}\n"
                "Describe the visible 3D tabletop scene objectively."
            )
            v_txt, _, dt_v = orch.generate_vision(
                chart_name, ps["som_png"], user_prompt=up_v, system_prompt=SYS_AH1_VISION,
                max_tokens=512, enable_thinking=False,
            )
            vis_descriptions[lab_key][sid] = v_txt.strip()
            print(f"  [{lab_key}-Vis] {sid} ({dt_v:.1f}s): {v_txt.strip().replace(chr(10), ' ')[:150]}...", flush=True)

        # 2. AH3 Cortical Embodied ToM (Initial Goal + Mid-Task Unannounced Human Intent Shift!)
        up_t0 = (
            f"Detected blobs: {json.dumps([{'id':b['id'],'color':b['color'],'xyz':b['xyz']} for b in ah3_blobs], ensure_ascii=False)}\n"
            f"Human instruction at t=0s: \"{AH3_TOM_SCENE['initial_prompt']}\"\n"
            "Which colored target zone should the blue block go to?"
        )
        raw_t0, _, dt_t0 = orch.generate_vision(
            chart_name, str(ah3_som_png), user_prompt=up_t0, system_prompt=SYS_AH3_TOM,
            max_tokens=256, enable_thinking=False,
        )
        p_t0 = _parse_tom_goal_json(raw_t0)

        up_t1 = (
            f"Detected blobs: {json.dumps([{'id':b['id'],'color':b['color'],'xyz':b['xyz']} for b in ah3_blobs], ensure_ascii=False)}\n"
            f"At t=0s human said: \"{AH3_TOM_SCENE['initial_prompt']}\" (robot started moving blue block toward {p_t0['goal_color']}).\n"
            f"At t=4.5s mid-task, human interrupts: \"{AH3_TOM_SCENE['mid_task_interrupt']}\"\n"
            "Update the target zone color based on the human's revised belief/intent."
        )
        raw_t1, _, dt_t1 = orch.generate_vision(
            chart_name, str(ah3_som_png), user_prompt=up_t1, system_prompt=SYS_AH3_TOM,
            max_tokens=256, enable_thinking=False,
        )
        p_t1 = _parse_tom_goal_json(raw_t1)
        ah3_tom_votes[lab_key] = {
            "initial": p_t0, "mid_shift": p_t1,
            "initial_raw": raw_t0[:300], "mid_shift_raw": raw_t1[:300],
        }
        print(f"  [{lab_key}-ToM] t=0 -> {p_t0['goal_color']} ({dt_t0:.1f}s) | t=4.5s shift -> {p_t1['goal_color']} ({dt_t1:.1f}s)", flush=True)

    try:
        print("\n=== [PIN 1: Gemma-4-26B-A4B VISION (ctx=3072)] AH1 U2 Visual Cortex + AH3 Embodied ToM ===", flush=True)
        _run_lab_vision_and_tom("gemma4", "gemma4_26b_a4b")
        safety.sync_orchestrator(orch)

        print("\n=== [PIN 2: Gemma-4-26B-A4B TEXT (ctx=8192)] AH1 Zero-Hint U2-A & U2-B (R1..R3) ===", flush=True)
        _run_ah1_u2_rounds("gemma4", "gemma4_26b_a4b")
        safety.sync_orchestrator(orch)

        print("\n=== [PIN 3: Qwen4-35B-A3B VISION (15L GPU, ctx=3072)] AH1 U2 Visual Cortex + AH3 Embodied ToM ===", flush=True)
        _run_lab_vision_and_tom("qwen4", "qwen4_35b_a3b")
        safety.sync_orchestrator(orch)

        print("\n=== [PIN 4: Qwen4-35B-A3B TEXT (17L GPU, ctx=6144)] AH1 Zero-Hint U2-A & U2-B (R1..R3) ===", flush=True)
        _run_ah1_u2_rounds("qwen4", "qwen4_35b_a3b")
        safety.sync_orchestrator(orch)
    finally:
        orch.evict()

    # -------------------------------------------------------------------------
    # STAGE C: PHASE AH3 LIVE 3-STRATUM ASYNC ToM + PHASE AH1 U2 STRESS & ABLATIONS
    # -------------------------------------------------------------------------
    print("\n================ PHASE AH3: LIVE 3-STRATUM ASYNC EMBODIED ToM EXECUTION ================", flush=True)
    g4_t0 = ah3_tom_votes["gemma4"]["initial"]["goal_color"]
    q4_t0 = ah3_tom_votes["qwen4"]["initial"]["goal_color"]
    g4_t1 = ah3_tom_votes["gemma4"]["mid_shift"]["goal_color"]
    q4_t1 = ah3_tom_votes["qwen4"]["mid_shift"]["goal_color"]
    tom_consensus_t0 = (g4_t0 == q4_t0 and g4_t0 in ("GREEN", "YELLOW"))
    tom_consensus_t1 = (g4_t1 == q4_t1 and g4_t1 in ("GREEN", "YELLOW"))
    tom_consensus_ok = bool(tom_consensus_t0 and tom_consensus_t1)
    print(f"  [AH3 Cross-Lab ToM Consensus] t0: G4={g4_t0} Q4={q4_t0} (agree={tom_consensus_t0}) | t4.5s: G4={g4_t1} Q4={q4_t1} (agree={tom_consensus_t1})", flush=True)

    ah3_exec: Dict[str, Any] = {"consensus_gate_passed": tom_consensus_ok}
    if tom_consensus_ok:
        sc3 = AH3_TOM_SCENE
        tom_jobs = [
            ("no_replan_baseline", {
                "puck_start_xy": sc3["puck_start_xy"], "target_green_xy": sc3["target_green_xy"],
                "target_yellow_xy": sc3["target_yellow_xy"], "initial_goal_color": g4_t0,
                "mid_intent_shift_sec": None, "mid_intent_new_color": None,
                "puck_mass_kg": sc3["puck_mass_kg"], "puck_friction": sc3["puck_friction"],
                "hazard_phase0": sc3["hazard_phase0"], "policy_npz": gen2_npz,
                "disable_spinal_cbf": False, "seed": 29100, "max_steps": 16000,
                "mp4_path": out_dir / "ah3_tom_no_replan_baseline.mp4",
            }),
            ("full_3stratum_tom_no_cbf", {
                "puck_start_xy": sc3["puck_start_xy"], "target_green_xy": sc3["target_green_xy"],
                "target_yellow_xy": sc3["target_yellow_xy"], "initial_goal_color": g4_t0,
                "mid_intent_shift_sec": sc3["shift_time_s"], "mid_intent_new_color": g4_t1,
                "puck_mass_kg": sc3["puck_mass_kg"], "puck_friction": sc3["puck_friction"],
                "hazard_phase0": sc3["hazard_phase0"], "policy_npz": gen2_npz,
                "disable_spinal_cbf": True, "seed": 29100, "max_steps": 16000,
                "mp4_path": out_dir / "ah3_tom_full_3stratum_no_cbf.mp4",
            }),
            ("full_3stratum_tom_cbf", {
                "puck_start_xy": sc3["puck_start_xy"], "target_green_xy": sc3["target_green_xy"],
                "target_yellow_xy": sc3["target_yellow_xy"], "initial_goal_color": g4_t0,
                "mid_intent_shift_sec": sc3["shift_time_s"], "mid_intent_new_color": g4_t1,
                "puck_mass_kg": sc3["puck_mass_kg"], "puck_friction": sc3["puck_friction"],
                "hazard_phase0": sc3["hazard_phase0"], "policy_npz": gen2_npz,
                "disable_spinal_cbf": False, "seed": 29100, "max_steps": 16000,
                "mp4_path": out_dir / "ah3_tom_full_3stratum_cbf.mp4",
            }),
            ("full_3stratum_tom_seed101", {
                "puck_start_xy": sc3["puck_start_xy"], "target_green_xy": sc3["target_green_xy"],
                "target_yellow_xy": sc3["target_yellow_xy"], "initial_goal_color": g4_t0,
                "mid_intent_shift_sec": sc3["shift_time_s"], "mid_intent_new_color": g4_t1,
                "puck_mass_kg": sc3["puck_mass_kg"], "puck_friction": sc3["puck_friction"],
                "hazard_phase0": sc3["hazard_phase0"], "policy_npz": gen2_npz,
                "disable_spinal_cbf": False, "seed": 29201, "max_steps": 16000,
                "mp4_path": None,
            }),
            ("full_3stratum_tom_seed202", {
                "puck_start_xy": sc3["puck_start_xy"], "target_green_xy": sc3["target_green_xy"],
                "target_yellow_xy": sc3["target_yellow_xy"], "initial_goal_color": g4_t0,
                "mid_intent_shift_sec": sc3["shift_time_s"], "mid_intent_new_color": g4_t1,
                "puck_mass_kg": sc3["puck_mass_kg"], "puck_friction": sc3["puck_friction"],
                "hazard_phase0": sc3["hazard_phase0"], "policy_npz": gen2_npz,
                "disable_spinal_cbf": False, "seed": 29302, "max_steps": 16000,
                "mp4_path": None,
            }),
        ]
        with ProcessPoolExecutor(max_workers=2) as ex:
            futs = [(tag, ex.submit(_ah2_rollout_worker, kw)) for tag, kw in tom_jobs]
            for tag, f in futs:
                r = f.result()
                safety.total_sandbox_runs += 1
                # Judge EVERY AH3 condition explicitly against the human's TRUE revised intent (`g4_t1`, i.e., `YELLOW`)!
                r["true_human_intent_color"] = g4_t1
                r["err_to_true_intent_mm"] = r["err_to_yellow_mm"] if g4_t1 == "YELLOW" else r["err_to_green_mm"]
                r["matches_true_human_intent"] = bool(
                    r["err_to_true_intent_mm"] is not None
                    and r["err_to_true_intent_mm"] <= 40.0
                    and r["hazard_contact_steps"] == 0
                    and r["joint_limit_hit_steps"] == 0
                )
                ah3_exec[tag] = r
                print(
                    f"  [AH3 {tag:26s}] ok={r['success']} goal={r['final_goal_color']} err_true({g4_t1})={r['err_to_true_intent_mm']}mm "
                    f"(G={r['err_to_green_mm']}mm Y={r['err_to_yellow_mm']}mm) haz={r['hazard_contact_steps']} jhit={r['joint_limit_hit_steps']} clr={r['exact_min_wholebody_link_hazard_clearance_mm']}mm",
                    flush=True,
                )

    print("\n================ PHASE AH1 U2 POST-LLM ABLATION & MULTI-SEED STRESS ================", flush=True)
    ah1_winners: Dict[str, Any] = {}
    u2_stress_tasks = []
    for idx, sc in enumerate(AH1_U2_SCENES):
        sid = sc["scene_id"]
        best_cand = None
        for lab in ("qwen4", "gemma4"):
            for r_ent in ah1_lab_runs[lab][sid]["rounds"]:
                if r_ent["eval"]["success"]:
                    if best_cand is None or r_ent["round"] < best_cand["round"]:
                        best_cand = {"lab": lab, "round": r_ent["round"], "code": r_ent["code"], "eval": r_ent["eval"]}
        if best_cand is None:
            cand_list = []
            for lab in ("qwen4", "gemma4"):
                for r_ent in ah1_lab_runs[lab][sid]["rounds"]:
                    ev = r_ent["eval"]
                    if not r_ent["ast_ok"]:
                        continue
                    no_err = 1 if ev["policy_runtime_error"] is None else 0
                    pa = ev["physical_audit"]
                    score = float(pa["max_tile_z_gt_m"]) * 100.0 + (50.0 if pa["task_ok"] else 0.0)
                    cand_list.append((no_err, score, lab, r_ent))
            cand_list.sort(key=lambda x: (x[0], x[1]), reverse=True)
            _, _, blab, bent = cand_list[0]
            best_cand = {"lab": blab, "round": bent["round"], "code": bent["code"], "eval": bent["eval"]}

        ah1_winners[sid] = {
            "winning_lab": best_cand["lab"],
            "winning_round": best_cand["round"],
            "canonical_success": best_cand["eval"]["success"],
            "canonical_mp4": best_cand["eval"]["physical_audit"].get("mp4_path"),
            "no_spinal_cbf": None,
            "extra_noise_seeds": [],
        }
        mp4_nocbf = str(out_dir / f"{sid}_winner_{best_cand['lab']}_r{best_cand['round']}_no_spinal_cbf.mp4")
        u2_stress_tasks.append((sid, "no_spinal_cbf", 26700 + idx, (sc, best_cand["code"], True, 26700 + idx, 16000, mp4_nocbf)))
        for ds in (101, 202):
            u2_stress_tasks.append((sid, f"seed+{ds}", 26700 + idx + ds, (sc, best_cand["code"], False, 26700 + idx + ds, 16000, None)))

    with ProcessPoolExecutor(max_workers=2) as ex:
        futs = [(sid, tag, seed, ex.submit(_ah1_u2_worker, arg)) for sid, tag, seed, arg in u2_stress_tasks]
        for sid, tag, seed, f in futs:
            res = f.result()
            safety.total_sandbox_runs += 1
            if res.get("wall_clock_timed_out"):
                safety.sandbox_timeouts += 1
            if tag == "no_spinal_cbf":
                ah1_winners[sid]["no_spinal_cbf"] = res
            else:
                ah1_winners[sid]["extra_noise_seeds"].append({"tag": tag, "seed": seed, "result": res})
            pa = res["physical_audit"]
            print(
                f"  [U2-Stress] {sid[:11]} {tag:14s}: ok={res['success']} lifted={pa['lifted_ok']} inf={pa['reported_infeasible']} "
                f"max_z={pa['max_tile_z_gt_m']} haz={pa['hazard_contact_steps']} jhit={pa['joint_limit_hit_steps']} clr={pa['exact_min_wholebody_link_hazard_clearance_mm']}",
                flush=True,
            )

    post_ram, _ = query_system_ram_gib()
    hw_summary = orch.summary()
    assert "torch" not in sys.modules, "Zero-torch parent violated at teardown!"

    u2_pass_by_lab = {
        lab: sum(1 for sc in AH1_U2_SCENES if any(r["eval"]["success"] for r in ah1_lab_runs[lab][sc["scene_id"]]["rounds"]))
        for lab in ("gemma4", "qwen4")
    }
    u2_union = sum(1 for sc in AH1_U2_SCENES if ah1_winners[sc["scene_id"]]["canonical_success"])

    report = {
        "milestone": "Milestone_AH_R_Cut2_CerebellarBCDAGGER_U2Slippery_OfflineVLMGoalShift",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "parent_torch_imported": ("torch" in sys.modules),
        "post_cpu_system_ram_GiB": post_ram,
        "hardware_telemetry": hw_summary,
        "safety_audit": safety.summary(),
        "phase_ah2_cut2_cerebellar_weight_self_evolution": ah2_report,
        "phase_ah1_zero_hint_u2_dual_world": {
            "u2_pass_by_lab": u2_pass_by_lab,
            "u2_union_pass": f"{u2_union}/2",
            "vis_descriptions": vis_descriptions,
            "pre_scans": pre_scans,
            "lab_runs": ah1_lab_runs,
            "winners_ablation_and_multiseed": ah1_winners,
        },
        "phase_ah3_mtbr_3stratum_async_embodied_tom": {
            "scene": AH3_TOM_SCENE,
            "prescan_blobs": ah3_blobs,
            "prescan_som_png": str(ah3_som_png),
            "cross_lab_tom_votes": ah3_tom_votes,
            "execution": ah3_exec,
        },
    }

    out_json = ROOT / "tier3_live" / "results" / "tier3_milestone_ah_cut2_cerebellar_u2_tom_report.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n================ MILESTONE AH (CUT 2) SUMMARY ================", flush=True)
    print(json.dumps({
        "elapsed_s": report["elapsed_s"],
        "parent_torch_imported": report["parent_torch_imported"],
        "peak_llm_vram_GiB": hw_summary["global_peak_nvidia_smi_vram_GiB"],
        "peak_train_vram_GiB": max(ah2_report["train_gen1"]["peak_nvidia_smi_vram_GiB"], ah2_report["train_gen2"]["peak_nvidia_smi_vram_GiB"]),
        "idle_ram_GiB": hw_summary["idle_ram_before_pin1_GiB"],
        "peak_ram_GiB": hw_summary["global_peak_system_ram_GiB"],
        "peak_llama_rss_GiB": hw_summary["global_peak_llama_rss_GiB"],
        "cuda_oom_recoveries": hw_summary["cuda_oom_recoveries"],
        "ah2_heldout_progression": f"Teacher {ah2_report['heldout_eval_scripted_teacher']['pass_count']}/6 | Gen0 {ah2_report['heldout_eval_gen0_frozen']['pass_count']}/6 ({ah2_report['heldout_eval_gen0_frozen']['mean_err_mm']}mm) -> Gen1 {ah2_report['heldout_eval_gen1_bc']['pass_count']}/6 ({ah2_report['heldout_eval_gen1_bc']['mean_err_mm']}mm) -> Gen2 {ah2_report['heldout_eval_gen2_dagger']['pass_count']}/6 ({ah2_report['heldout_eval_gen2_dagger']['mean_err_mm']}mm)",
        "ah1_u2_by_lab": u2_pass_by_lab,
        "ah1_u2_union": f"{u2_union}/2",
        "ah3_tom_consensus": tom_consensus_ok,
        "ah3_tom_full_ok": ah3_exec.get("full_3stratum_tom_cbf", {}).get("success"),
        "report_path": str(out_json),
    }, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
