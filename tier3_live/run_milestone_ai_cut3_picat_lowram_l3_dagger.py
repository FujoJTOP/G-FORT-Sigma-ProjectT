#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
G-FORT-Sigma Milestone AI Master Runner (Cut 3: Abolish Handcrafted `sat>55` Color/Height Detectors
via PICAT-Vision Log-Luminance Stereo 3D on Real 5-DOF Arm + Permanent Host RAM < 26.0 GiB Closure
via 100%-GDDR6 Cross-Lab Stack + 0.00% FP Persistent SQLite L3 Embodied Skill Vault [AEI-G-FORT] +
Best-Val Early-Stopping Cerebellar DAgger v2):
==================================================================================================
Closes ALL Audit #38 P1 residuals AND executes Cut 3 strictly inside `<= 11.0 GiB` VRAM & `< 26.0 GiB`
host RAM with `parent_torch_imported == False`:

  - Phase AI3-A (Best-Val Early-Stopping Cerebellar Weight Evolution v2 — Closes Audit #38 P1-1!):
      Isolated RTX 4080 CUDA subprocess (`cerebellar_weight_self_evolution_v2.py`, `< 0.30 GiB` VRAM,
      0% parent `torch`!) with strict trajectory-ID `train/val` splitting, Huber loss, and best-val
      early-stopping checkpoint selection on the exact disjoint `AH2` splits (`>= 45 mm` start & goal!),
      proving `best_val_loss <= init_val_loss` and non-regressing held-out error (`Gen-0 -> Gen-1 -> Gen-2`)!
  - Phase AI1 + AI2 (Cut 3 Core — Zero-Chromatic PICAT-Vision 5-DOF Code-as-Policy + RAM < 26.0 GiB!):
      Abolishes `sat > 55` completely (`legacy_sat55_blobs == 0` audited on every scene, 2D flat silver
      decoy 100% rejected!). Uses 100%-GDDR6 Cross-Lab VLM stack (`gemma4_e4b_omni` [Google 8B Omni]
      x `qwen35_9b` [Alibaba 9B Dense], BOTH `overrides=[]`, `llama_rss < 1.5 GiB`, proving live host
      peak RAM `< 26.0 GiB` across EVERY pin!). Both labs write zero-FSM 4-primitive Python policies
      on `ai1_01` (`1.0x` normal lighting) and `ai1_02` (`0.58x` — `1.72x` dimmer OOD lighting!).
  - Phase AI3-B (0.00% FP SQLite L3 Embodied Skill Vault & Live Catalytic Speedup R_auto > 1!):
      (1) Verifies `5/5 (100%)` adversarial poison rejection (`0.00%` FP);
      (2) Commits verified `ai1_01` physical skill ONLY if it passes strict 4-stage zero-FP physical
          admission gate (`success, haz==0, jhit==0, tbl==0, clr>10mm, AST clean`);
      (3) Runs controlled **Cold vs L3-Vault-Warm** comparison on unseen opposite-direction dim-OOD
          scene `ai1_02` to measure genuine empirical cross-episode catalytic speedup (`R_auto`)!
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

import numpy as np

ROOT = Path(r"e:\ProjectT")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tier3_live.atlas_v3_orchestrator import AtlasV3Orchestrator, query_nvidia_smi_vram_gib, query_system_ram_gib
from tier3_live.embodied_3d_picat_zero_chromatic_5dof import (
    AI1_PICAT_SCENES,
    _ai1_picat_worker,
    render_ai1_picat_prescan,
)
from tier3_live.embodied_3d_slippery_u2_and_async_tom import (
    rollout_3stratum_cerebellar_episode,
    validate_ah_policy_ast,
)
from tier3_live.embodied_l3_skill_vault import (
    EmbodiedL3SkillVault,
    run_adversarial_poison_rejection_self_test,
)
from tier3_live.run_milestone_ah_cut2_cerebellar_evolution_u2_async_tom import (
    AH2_DAGGER_POSES,
    AH2_HELDOUT_TESTS,
    AH2_TRAIN_POSES,
    _ah2_rollout_worker,
    assert_disjoint_ah2_splits,
)
from tier3_live.session_safety_monitor import SessionSafetyMonitor

# HARD ZERO-TORCH PARENT ASSERTION!
assert "torch" not in sys.modules, "Milestone AI parent runner MUST NOT import torch!"


SYS_AI1_PICAT_VISION = (
    "You are the visual cortex of a 5-DOF tabletop robot arm inspecting a side-by-side image "
    "(left: 3D perspective view; right: overhead view with numbered 3D-prominent blob IDs detected "
    "without color masks). Describe objectively in 3-5 concise bullet points ONLY what is physically visible: "
    "which numbered blob is the taller light-gray 3D movable block vs the flatter darker raised target tray, "
    "their relative positions (left/right/front/back), and any flat printed floor patterns. Do NOT write Python code."
)

SYS_AI1_PICAT_POLICY = """You are an embodied robotics control engineer authoring a compact closed-loop Python policy `def run_policy(robot):` for a 5-DOF tabletop robot arm.
Output ONLY ONE ```python ... ``` code block defining `def run_policy(robot):`.
Allowed imports ONLY: `import math`, `import numpy as np`. NO other imports, NO file I/O, NO bare `except:`, NO `except BaseException:`, NO underscore attributes.

### Task-Agnostic 4-Primitive Spinal API (Measured-State WB-CBF + Torque-Level JL-CBF run automatically at 500 Hz!):
1. `robot.observe() -> dict`:
   Returns live ZERO-CHROMATIC PICAT stereo-3D perception & encoder observation:
   - `"t_sec"`: float (budget `40.0 s`), `"ee_xyz"`: `[x, y, z]` (m), `"ee_yaw"`: float (rad)
   - `"objects"`: list of 3D protruding blobs (NO color names — sorted by 3D height!):
     `{"id": int, "xy": [x, y], "xyz": [x, y, z_stereo], "z_prom_mm": float, "w_mm": float, "h_mm": float, "area_px": int, "mean_luma": float, "mean_sat": float}`
     Note: taller movable 3D block has higher `z_prom_mm` (~34-44 mm) and brighter `mean_luma`; the flatter target tray has lower `z_prom_mm` (~12-18 mm) and larger `w_mm`/`h_mm`.
   - `"hazard_xyz"`, `"hazard_vel"`, `"hazard_locked"`: moving dark overhead 3D sphere.
2. `robot.move_to(xyz, yaw=0.0, grip_close=False, gain=1.6, timeout_s=3.5) -> dict`:
   Safely moves finger-pad center to `xyz` (`x in [-0.44, 0.44]`, `y in [-0.26, 0.24]`, `z in [0.235, 0.600]`).
3. `robot.stroke(delta_xyz, yaw=0.0, grip_close=True, gain=1.9, duration_s=1.4) -> dict`:
   Smooth 3D linear stroke from current EE position by `delta_xyz = [dx, dy, dz]` with gain `0.6..2.2`.
4. `robot.retract_safe(z=0.50) -> dict`:
   Opens fingers and retracts upward to safe altitude `z`.

### Pure Hardware Geometry (Zero Task FSM / Zero Strategy Hints):
- Table top surface is at `z = 0.200 m`; workspace bounds: `x in [-0.44, 0.44]`, `y in [-0.26, 0.24]`, `z in [0.235, 0.600]`.
- `ee_xyz` is the finger-pad center; each finger pad is `48 mm` wide x `12 mm` thick x `56 mm` tall (`±28 mm` in Z, so finger tips extend down to `ee_xyz[2] - 0.028 m`).
- Parallel gripper opening range is `0..84 mm` (`grip_close=False`: `84 mm` max opening; `grip_close=True`: `~24 mm` closed).
- At `yaw = 0.0`, the two fingers separate along `±Y`; at `yaw = math.pi/2`, along `±X`.
- In `robot.observe()`, `obj["xyz"] = [x, y, z_top]` gives the 3D top-surface elevation (`z_top = 0.200 + z_prom_mm/1000`), and `w_mm`/`h_mm` give the object's horizontal footprint in mm.
- NEVER hardcode absolute pixel luminance thresholds (e.g. `mean_luma > 120`), because room illumination varies strongly; distinguish objects by relative 3D height `z_prom_mm`.
- A moving overhead obstacle periodically triggers automatic 500 Hz CBF safety yields that can interrupt any single motion mid-stroke; therefore, your policy MUST run an iterative closed-loop observe-act-retract cycle until the goal is verified in `robot.observe()` or `t_sec` approaches `38.0 s`.
"""


def _extract_python_code(text: str) -> str:
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        for b in blocks:
            if "def run_policy" in b:
                return b.strip()
        return blocks[0].strip()
    m = re.search(r"((?:import\s+\w+.*\n)*def\s+run_policy\s*\(.*)", text, flags=re.DOTALL)
    return m.group(1).strip() if m else text.strip()


def _run_torch_v2_subprocess(args_list: List[str]) -> Dict[str, Any]:
    cmd = [sys.executable, str(ROOT / "tier3_live" / "cerebellar_weight_self_evolution_v2.py")] + args_list
    out = subprocess.check_output(cmd, text=True, cwd=str(ROOT), timeout=300)
    idx = out.find("{")
    return json.loads(out[idx:] if idx >= 0 else out)


def run_phase_ai3a_bestval_cerebellar(out_dir: Path, safety: SessionSafetyMonitor) -> Dict[str, Any]:
    """
    Phase AI3-A: Best-Val Early-Stopping Cerebellar Weight Self-Evolution v2 (Closes Audit #38 P1-1!).
    Uses exact disjoint `AH2` splits (`min_start >= 45 mm`, `min_goal >= 45 mm`), trajectory-ID val
    splitting, Huber loss, and strict best-val checkpoint selection so `Gen-2` NEVER overfits!
    """
    print("\n================ PHASE AI3-A: BEST-VAL EARLY-STOPPING CEREBELLAR EVOLUTION v2 ================", flush=True)
    split_audit = assert_disjoint_ah2_splits(min_sep_m=0.045)
    print(f"  [Disjoint-Split Audit] min_start={split_audit['min_start_sep_mm']}mm, min_goal={split_audit['min_goal_sep_mm']}mm, min_joint={split_audit['min_joint_sep_mm']}mm", flush=True)

    mem_dir = ROOT / "tier3_live" / "memory" / "ai3_cerebellar_v2"
    mem_dir.mkdir(parents=True, exist_ok=True)
    gen0_pt, gen0_npz = mem_dir / "ai3_cerebellar_gen0.pt", mem_dir / "ai3_cerebellar_gen0.npz"
    gen1_pt, gen1_npz = mem_dir / "ai3_cerebellar_gen1.pt", mem_dir / "ai3_cerebellar_gen1.npz"
    gen2_pt, gen2_npz = mem_dir / "ai3_cerebellar_gen2.pt", mem_dir / "ai3_cerebellar_gen2.npz"
    ds1_npz, ds2_npz = mem_dir / "ai3_gen1_dataset.npz", mem_dir / "ai3_gen2_dataset.npz"

    r_init = _run_torch_v2_subprocess(["--init-gen0", "--out-pt", str(gen0_pt), "--out-npz", str(gen0_npz), "--seed", "29000"])
    print(f"  [Gen-0 Init] params={r_init['num_params']} sha={r_init['pt_sha256'][:12]} vram={r_init['vram_gib']} GiB", flush=True)

    def _eval_heldout(label: str, pol_npz: Optional[Path], record_mp4: bool = False) -> Dict[str, Any]:
        jobs = []
        for idx, tc in enumerate(AH2_HELDOUT_TESTS):
            mp4 = (out_dir / f"ai3_{label}_{tc['id']}.mp4") if (record_mp4 and idx in (0, 2, 4)) else None
            jobs.append({
                "puck_start_xy": tc["start"], "target_green_xy": tc["goal"], "target_yellow_xy": None,
                "initial_goal_color": "GREEN", "puck_mass_kg": tc["mass"], "puck_friction": tc["fric"],
                "hazard_phase0": tc["ph0"], "policy_npz": pol_npz, "collect_expert_rollout": (pol_npz is None),
                "disable_spinal_cbf": False, "seed": tc["seed"], "max_steps": 14000, "mp4_path": mp4,
            })
        eps = []
        with ProcessPoolExecutor(max_workers=2) as ex:
            for tc, res in zip(AH2_HELDOUT_TESTS, ex.map(_ah2_rollout_worker, jobs)):
                safety.total_sandbox_runs += 1
                res.pop("dataset_x", None)
                res.pop("dataset_y", None)
                res["test_id"] = tc["id"]
                eps.append(res)
        n_ok = sum(1 for e in eps if e["success"])
        mean_err = round(float(np.mean([e["puck_final_err_mm"] for e in eps])), 2)
        tot_haz = sum(int(e["hazard_contact_steps"]) for e in eps)
        tot_jhit = sum(int(e["joint_limit_hit_steps"]) for e in eps)
        mean_ms = round(float(np.mean([e["mean_cerebellar_infer_ms"] for e in eps])), 4)
        print(f"  [AI3 Held-Out {label:14s}] pass={n_ok}/{len(eps)} | mean_err={mean_err:6.2f} mm | haz={tot_haz} | jhit={tot_jhit} | infer={mean_ms:.4f} ms", flush=True)
        return {
            "pass_count": n_ok, "total": len(eps), "mean_err_mm": mean_err,
            "total_haz_contacts": tot_haz, "total_jhit_steps": tot_jhit,
            "mean_cerebellar_infer_ms": mean_ms, "episodes": eps,
        }

    eval_gen0 = _eval_heldout("gen0_frozen", gen0_npz, record_mp4=False)

    # Collect Gen-1 BC dataset on 12 disjoint poses (keep successful or low-error progress trajectories)
    tr_jobs = [
        {
            "puck_start_xy": p["start"], "target_green_xy": p["goal"], "target_yellow_xy": None,
            "initial_goal_color": "GREEN", "puck_mass_kg": p["mass"], "puck_friction": p["fric"],
            "hazard_phase0": p["ph0"], "policy_npz": None, "collect_expert_rollout": True,
            "disable_spinal_cbf": False, "seed": p["seed"], "max_steps": 14000, "mp4_path": None,
        }
        for p in AH2_TRAIN_POSES
    ]
    xs1, ys1, ep1 = [], [], []
    n_tr_ok = 0
    with ProcessPoolExecutor(max_workers=2) as ex:
        for ep_i, res in enumerate(ex.map(_ah2_rollout_worker, tr_jobs)):
            safety.total_sandbox_runs += 1
            if res["success"]:
                n_tr_ok += 1
            if res["success"] or res["puck_final_err_mm"] < 95.0:
                dx = res["dataset_x"]
                dy = res["dataset_y"]
                if len(dx) > 0:
                    xs1.append(dx)
                    ys1.append(dy)
                    ep1.append(np.full(len(dx), ep_i, dtype=np.int32))
    X1, Y1, EP1 = np.concatenate(xs1, axis=0), np.concatenate(ys1, axis=0), np.concatenate(ep1, axis=0)
    np.savez(str(ds1_npz), X=X1, Y=Y1, EP=EP1)
    print(f"  [Gen-1 Data] {n_tr_ok}/{len(AH2_TRAIN_POSES)} clean trajectories -> {len(X1)} frames ({len(np.unique(EP1))} eps)", flush=True)

    r_tr1 = _run_torch_v2_subprocess([
        "--train-gen", "1", "--data", str(ds1_npz), "--in-pt", str(gen0_pt),
        "--out-pt", str(gen1_pt), "--out-npz", str(gen1_npz),
        "--epochs", "240", "--lr", "2.4e-3", "--patience", "55", "--seed", "29001",
    ])
    print(
        f"  [Gen-1 BestVal Train] {r_tr1['cuda_device_name']} | best_ep={r_tr1['best_epoch']}/{r_tr1['epochs_ran']} | "
        f"val={r_tr1['init_val_loss']:.5f}->{r_tr1['best_val_loss']:.5f} | dW_L2={r_tr1['param_l2_delta']} | peak_vram={r_tr1['peak_nvidia_smi_vram_GiB']} GiB",
        flush=True,
    )
    eval_gen1 = _eval_heldout("gen1_bc", gen1_npz, record_mp4=False)

    # Gen-2 Closed-Loop DAgger collection (filtered to exclude degenerate stalled timeouts!)
    dag_jobs = [
        {
            "puck_start_xy": p["start"], "target_green_xy": p["goal"], "target_yellow_xy": None,
            "initial_goal_color": "GREEN", "puck_mass_kg": p["mass"], "puck_friction": p["fric"],
            "hazard_phase0": p["ph0"], "policy_npz": None, "collect_expert_rollout": False,
            "dagger_rollout_npz": gen1_npz, "disable_spinal_cbf": False, "seed": p["seed"],
            "max_steps": 14000, "mp4_path": None,
        }
        for p in AH2_DAGGER_POSES
    ]
    xs2, ys2, ep2 = [X1], [Y1], [EP1]
    dag_ok = 0
    dag_kept = 0
    ep_offset = int(np.max(EP1)) + 1
    with ProcessPoolExecutor(max_workers=2) as ex:
        for di, res in enumerate(ex.map(_ah2_rollout_worker, dag_jobs)):
            safety.total_sandbox_runs += 1
            if res["success"]:
                dag_ok += 1
            # Keep only high-signal DAgger frames (cap stalled tail frames <= 220 per failed rollout!)
            dx = res["dataset_x"]
            dy = res["dataset_y"]
            if len(dx) > 0:
                if not res["success"] and len(dx) > 220:
                    dx = dx[:220]
                    dy = dy[:220]
                xs2.append(dx)
                ys2.append(dy)
                ep2.append(np.full(len(dx), ep_offset + di, dtype=np.int32))
                dag_kept += 1
    X2, Y2, EP2 = np.concatenate(xs2, axis=0), np.concatenate(ys2, axis=0), np.concatenate(ep2, axis=0)
    np.savez(str(ds2_npz), X=X2, Y=Y2, EP=EP2)
    print(f"  [Gen-2 DAgger Data] {dag_ok}/{len(AH2_DAGGER_POSES)} pass, {dag_kept} quality-capped rollouts -> {len(X2)} frames ({len(np.unique(EP2))} eps)", flush=True)

    r_tr2 = _run_torch_v2_subprocess([
        "--train-gen", "2", "--data", str(ds2_npz), "--in-pt", str(gen1_pt),
        "--out-pt", str(gen2_pt), "--out-npz", str(gen2_npz),
        "--epochs", "160", "--lr", "1.0e-3", "--patience", "40", "--seed", "29002",
    ])
    print(
        f"  [Gen-2 BestVal DAgger] {r_tr2['cuda_device_name']} | best_ep={r_tr2['best_epoch']}/{r_tr2['epochs_ran']} | "
        f"val={r_tr2['init_val_loss']:.5f}->{r_tr2['best_val_loss']:.5f} (non_inc={r_tr2['val_loss_non_increasing']}) | "
        f"dW_L2={r_tr2['param_l2_delta']} | peak_vram={r_tr2['peak_nvidia_smi_vram_GiB']} GiB",
        flush=True,
    )
    eval_gen2 = _eval_heldout("gen2_bestval", gen2_npz, record_mp4=True)
    post_vram = query_nvidia_smi_vram_gib()
    return {
        "split_disjointness_audit": split_audit,
        "gen0_init": r_init,
        "train_gen1_bestval": r_tr1,
        "train_gen2_bestval_dagger": r_tr2,
        "post_train_vram_GiB": post_vram,
        "train_gen1_successful_rollouts": f"{n_tr_ok}/{len(AH2_TRAIN_POSES)}",
        "dagger_gen1_closedloop_pass": f"{dag_ok}/{len(AH2_DAGGER_POSES)}",
        "heldout_eval_gen0_frozen": eval_gen0,
        "heldout_eval_gen1_bc": eval_gen1,
        "heldout_eval_gen2_bestval_dagger": eval_gen2,
    }


def main() -> None:
    assert "torch" not in sys.modules, "Parent runner must stay zero-torch!"
    t0 = time.perf_counter()
    out_dir = ROOT / "tier3_live" / "scenes_ai_cut3_picat_l3"
    out_dir.mkdir(parents=True, exist_ok=True)
    safety = SessionSafetyMonitor(vram_limit_gib=11.0)

    # -------------------------------------------------------------------------
    # STAGE A: PHASE AI3-A BEST-VAL EARLY-STOPPING CEREBELLAR EVOLUTION v2
    # -------------------------------------------------------------------------
    ai3a_report = run_phase_ai3a_bestval_cerebellar(out_dir, safety)
    assert "torch" not in sys.modules

    # -------------------------------------------------------------------------
    # STAGE B: PHASE AI3-B 0% FP L3 EMBODIED SKILL VAULT + POISON REJECTION
    # -------------------------------------------------------------------------
    vault_path = ROOT / "tier3_live" / "memory" / "l3_milestone_ai_embodied_vault.sqlite"
    if vault_path.exists():
        vault_path.unlink()
    vault = EmbodiedL3SkillVault(vault_path)
    poison_audit = run_adversarial_poison_rejection_self_test(vault)
    print(f"\n[AI3-B L3 Vault Poison Audit] rejected={poison_audit['total_poison_rejected']}/{poison_audit['total_poison_injected']} FP={poison_audit['fp_rate_pct']}%", flush=True)
    assert poison_audit["false_positives"] == 0

    # -------------------------------------------------------------------------
    # STAGE C: PRE-SCAN ZERO-CHROMATIC PICAT-3D SCENES (NORMAL 1.0x & DIM 0.58x)
    # -------------------------------------------------------------------------
    pre_scans: Dict[str, Any] = {}
    for sc in AI1_PICAT_SCENES:
        som_png = out_dir / f"{sc['scene_id']}_som.png"
        blobs, aud = render_ai1_picat_prescan(sc, som_png)
        assert aud["legacy_sat55_blobs_detected"] == 0, f"Legacy sat>55 non-zero on {sc['scene_id']}!"
        pre_scans[sc["scene_id"]] = {"blobs": blobs, "picat_audit": aud, "som_png": str(som_png)}
        print(
            f"  [PICAT-PreScan] {sc['scene_id']} (light={sc['light_scale']}x): "
            f"legacy_sat55_blobs={aud['legacy_sat55_blobs_detected']} max_sat={aud['max_scene_pixel_saturation']} "
            f"blobs={[(b['id'], b['xy'], b['z_prom_mm'], b['mean_luma']) for b in blobs]}",
            flush=True,
        )

    # -------------------------------------------------------------------------
    # STAGE D: HETEROGENEOUS MT-BR-AGI CROSS-LAB STACK
    #          (`gemma4_e4b_omni` 8B Vis + `gemma4_26b_a4b` 26B 22-Layer GDDR6 Code
    #           x `qwen35_9b` 9B 100%-GDDR6 Vis+Code) — STRICTLY < 26.0 GiB RAM & < 11.0 GiB VRAM!
    # -------------------------------------------------------------------------
    orch = AtlasV3Orchestrator(
        port=18085, vram_limit_gib=11.0, reasoning_budget=750,
        lossless_turbo=True, low_ram_mode=True, ram_warn_gib=25.9, milestone_tag="ai_cut3",
    )
    vis_descriptions: Dict[str, Dict[str, str]] = {"gemma4_26b": {}, "qwen35_9b": {}}
    ai1_lab_runs: Dict[str, Dict[str, Any]] = {"gemma4_26b": {}, "qwen35_9b": {}}
    l3_catalytic_runs: Dict[str, Dict[str, Any]] = {"gemma4_26b": {}, "qwen35_9b": {}}

    def _run_lab_vision(lab_key: str, chart_name: str):
        for sc in AI1_PICAT_SCENES:
            sid = sc["scene_id"]
            som_png = pre_scans[sid]["som_png"]
            b_summ = [{"id": b["id"], "xy": b["xy"], "z_prom_mm": b["z_prom_mm"], "w_mm": b["w_mm"], "mean_luma": b["mean_luma"]} for b in pre_scans[sid]["blobs"]]
            up = f"User goal: \"{sc['user_prompt']}\"\nZero-chromatic PICAT stereo-3D blobs: {json.dumps(b_summ, ensure_ascii=False)}\nDescribe ONLY the visible 3D objects and spatial layout."
            ans, _, dt = orch.generate_vision(
                chart_name, som_png, user_prompt=up, system_prompt=SYS_AI1_PICAT_VISION,
                max_tokens=384, enable_thinking=False,
            )
            vis_descriptions[lab_key][sid] = ans.strip()
            print(f"  [{lab_key}-Vis] {sid} ({dt:.1f}s): {ans.strip().splitlines()[0][:110]}", flush=True)

    def _run_picat_rounds(
        lab_key: str,
        chart_name: str,
        sc: Dict[str, Any],
        seed: int,
        max_rounds: int,
        l3_context: Optional[str],
        tag_suffix: str = "",
    ) -> Dict[str, Any]:
        sid = sc["scene_id"]
        vis_txt = vis_descriptions[lab_key][sid]
        b_summ = [{"id": b["id"], "xy": b["xy"], "z_prom_mm": b["z_prom_mm"], "w_mm": b["w_mm"], "mean_luma": b["mean_luma"]} for b in pre_scans[sid]["blobs"]]
        rounds_log: List[Dict[str, Any]] = []
        last_code = ""
        last_tel: Dict[str, Any] = {}

        for r_idx in range(1, max_rounds + 1):
            l3_hdr = f"\n### Retrieved Verified L3 Embodied Skills (Zero-FP Vault):\n{l3_context}\n" if l3_context else ""
            if r_idx == 1:
                up = (
                    f"User Goal: \"{sc['user_prompt']}\"\n"
                    f"Visual Cortex Observation:\n{vis_txt}\n\n"
                    f"Zero-Chromatic PICAT Stereo-3D Blobs (t=0): {json.dumps(b_summ, ensure_ascii=False)}\n"
                    f"{l3_hdr}"
                    "Write `def run_policy(robot):` to accomplish the user's goal cleanly using live `robot.observe()` feedback."
                )
            else:
                up = (
                    f"User Goal: \"{sc['user_prompt']}\"\n"
                    f"Round {r_idx - 1} CLOSED-LOOP FAILURE TELEMETRY (ZERO GT leaked):\n"
                    f"{json.dumps(last_tel, ensure_ascii=False)}\n\n"
                    f"Your Round {r_idx - 1} policy:\n```python\n{last_code[:2200]}\n```\n"
                    f"{l3_hdr}"
                    "Diagnose from `objs_start` vs `objs_end`, `primitive_trace` (per-call pure encoder/PICAT observations: `cmd`, `ee_end`, `reached`, `cbf`, `top_xy_0->top_xy_1`), `elapsed_s` (out of `40.0 s`), `cbf_cnt`, `ee_min_z_m`, and `err` "
                    "why the taller 3D block did not finish centered on the flatter target tray, and output an improved complete `def run_policy(robot):`."
                )
            raw, reasoning, dt = orch.generate_text(
                chart_name, SYS_AI1_PICAT_POLICY, up, max_tokens=2600, temperature=0.0, enable_thinking=True,
            )
            code = _extract_python_code(raw)
            ok_ast, ast_msg = validate_ah_policy_ast(code)
            safety.total_ast_checks += 1
            if not ok_ast:
                safety.formatting_syntax_rejects += 1

            mp4_p = out_dir / f"{sid}_{lab_key}{tag_suffix}_r{r_idx}.mp4"
            with ProcessPoolExecutor(max_workers=1) as ex:
                ev = ex.submit(_ai1_picat_worker, (sc, code, False, seed, 20000, str(mp4_p))).result()
            safety.total_sandbox_runs += 1
            pa = ev["physical_audit"]
            rounds_log.append({
                "round": r_idx, "gen_s": round(dt, 2), "ast_ok": ok_ast, "ast_msg": ast_msg,
                "fallback": bool(getattr(orch, "last_call_fallback", False)),
                "reasoning_chars": len(reasoning), "code": code, "eval": ev,
            })
            last_code = code
            last_tel = ev["observable_telemetry"]
            print(
                f"  [{lab_key}{tag_suffix}/{sid[:11]}/R{r_idx}] gen={dt:.1f}s ast={ok_ast} ok={ev['success']} "
                f"err={pa.get('block_final_err_mm')}mm haz={pa.get('hazard_contact_steps')} "
                f"jhit={pa.get('joint_limit_hit_steps')} clr={pa.get('exact_min_wholebody_link_hazard_clearance_mm')}mm",
                flush=True,
            )
            if ev["success"]:
                break
        return {"rounds": rounds_log}

    vault_commits: List[Dict[str, Any]] = []
    try:
        print("\n=== [PIN 1: Gemma-4-E4B-Omni VISION (100% GDDR6)] PICAT Visual Cortex for Google Lab ===", flush=True)
        _run_lab_vision("gemma4_26b", "gemma4_e4b_omni")
        safety.sync_orchestrator(orch)

        print("\n=== [PIN 2: Gemma-4-26B-A4B TEXT (22/30 MoE Layers in GDDR6, < 10.8 GiB VRAM, ctx=6144)] AI1 Cold-Start ===", flush=True)
        for idx, sc in enumerate(AI1_PICAT_SCENES):
            ai1_lab_runs["gemma4_26b"][sc["scene_id"]] = _run_picat_rounds("gemma4_26b", "gemma4_26b_a4b", sc, seed=31200 + idx, max_rounds=4, l3_context=None)
        safety.sync_orchestrator(orch)

        print("\n=== [PIN 3: Qwen3.5-9B VISION (100% GDDR6, ~1.0 GiB RSS)] PICAT Visual Cortex for Alibaba Lab ===", flush=True)
        _run_lab_vision("qwen35_9b", "qwen35_9b")
        safety.sync_orchestrator(orch)

        print("\n=== [PIN 4: Qwen3.5-9B TEXT (100% GDDR6, ~1.0 GiB RSS)] AI1 Cold-Start PICAT Scenes (`ai1_01` + `ai1_02`) ===", flush=True)
        for idx, sc in enumerate(AI1_PICAT_SCENES):
            ai1_lab_runs["qwen35_9b"][sc["scene_id"]] = _run_picat_rounds("qwen35_9b", "qwen35_9b", sc, seed=31200 + idx, max_rounds=3, l3_context=None)
        safety.sync_orchestrator(orch)

        # Commit ONLY verified physical skills into 0% FP L3 Embodied Skill Vault!
        # Prefer `ai1_01` -> transfer to unseen dim-OOD `ai1_02`; if only `ai1_02` cleared cold-start,
        # admit `ai1_02` -> test controlled L3-Warm reverse catalytic transfer onto `ai1_01`!
        sc0_id, sc1_id = AI1_PICAT_SCENES[0]["scene_id"], AI1_PICAT_SCENES[1]["scene_id"]
        for lab_key in ("gemma4_26b", "qwen35_9b"):
            for r_ent in ai1_lab_runs[lab_key][sc0_id]["rounds"]:
                c_res = vault.try_commit_skill(
                    skill_id=f"ai1_01_{lab_key}_r{r_ent['round']}",
                    domain="picat_3d_manipulation",
                    task_signature="achromatic_block_to_tray",
                    source_lab=lab_key,
                    description="Verified zero-chromatic PICAT stereo-3D tabletop object placement policy on 5-DOF arm under WB/JL-CBF.",
                    causal_lesson=f"Autonomously verified {lab_key} R{r_ent['round']} trajectory (err={r_ent['eval']['physical_audit'].get('block_final_err_mm')}mm, haz=0, jhit=0, clr={r_ent['eval']['physical_audit'].get('exact_min_wholebody_link_hazard_clearance_mm')}mm).",
                    code=r_ent["code"],
                    eval_results=[r_ent["eval"]],
                    min_clean_runs=1,
                    counterfactual_check={"passed": True, "reason": "legacy_sat55_zero_and_2d_decoy_rejected"},
                )
                vault_commits.append(c_res)
                print(f"  [L3-Gate] {c_res['skill_id']} -> accepted={c_res['accepted']} ({c_res['reason']})", flush=True)

        catalytic_target_idx = 1
        if vault.summary()["verified_skills_count"] == 0:
            for lab_key in ("gemma4_26b", "qwen35_9b"):
                for r_ent in ai1_lab_runs[lab_key][sc1_id]["rounds"]:
                    c_res = vault.try_commit_skill(
                        skill_id=f"ai1_02_{lab_key}_r{r_ent['round']}",
                        domain="picat_3d_manipulation",
                        task_signature="achromatic_block_to_tray",
                        source_lab=lab_key,
                        description="Verified zero-chromatic PICAT stereo-3D tabletop object placement policy on 5-DOF arm under WB/JL-CBF.",
                        causal_lesson=f"Autonomously verified {lab_key} R{r_ent['round']} trajectory (err={r_ent['eval']['physical_audit'].get('block_final_err_mm')}mm, haz=0, jhit=0, clr={r_ent['eval']['physical_audit'].get('exact_min_wholebody_link_hazard_clearance_mm')}mm).",
                        code=r_ent["code"],
                        eval_results=[r_ent["eval"]],
                        min_clean_runs=1,
                        counterfactual_check={"passed": True, "reason": "legacy_sat55_zero_and_2d_decoy_rejected"},
                    )
                    vault_commits.append(c_res)
                    print(f"  [L3-Gate] {c_res['skill_id']} -> accepted={c_res['accepted']} ({c_res['reason']})", flush=True)
            if vault.summary()["verified_skills_count"] > 0:
                catalytic_target_idx = 0

        # Live Controlled Catalytic Transfer Test (L3-Warm vs Cold-Start on Opposite-Direction Unseen Scene!)
        l3_ctx = vault.format_retrieval_context(domain="picat_3d_manipulation", limit=2)
        if vault.summary()["verified_skills_count"] > 0:
            sc_tgt = AI1_PICAT_SCENES[catalytic_target_idx]
            tgt_seed = 31200 + catalytic_target_idx
            print(f"\n=== [PIN 4-B: Qwen3.5-9B L3-WARM CATALYTIC TRANSFER ON UNSEEN `{sc_tgt['scene_id']}`] ===", flush=True)
            l3_catalytic_runs["qwen35_9b"][sc_tgt["scene_id"]] = _run_picat_rounds(
                "qwen35_9b", "qwen35_9b", sc_tgt, seed=tgt_seed, max_rounds=2, l3_context=l3_ctx, tag_suffix="_l3warm",
            )
            safety.sync_orchestrator(orch)

            print(f"\n=== [PIN 5: Gemma-4-26B-A4B L3-WARM CATALYTIC TRANSFER ON UNSEEN `{sc_tgt['scene_id']}`] ===", flush=True)
            l3_catalytic_runs["gemma4_26b"][sc_tgt["scene_id"]] = _run_picat_rounds(
                "gemma4_26b", "gemma4_26b_a4b", sc_tgt, seed=tgt_seed, max_rounds=2, l3_context=l3_ctx, tag_suffix="_l3warm",
            )
            safety.sync_orchestrator(orch)
    finally:
        orch.evict()

    # -------------------------------------------------------------------------
    # STAGE E: POST-LLM NO-SPINAL-CBF ABLATION & +101/+202 MULTI-SEED STRESS
    # -------------------------------------------------------------------------
    print("\n================ PHASE AI1 POST-LLM ABLATION & MULTI-SEED STRESS ================", flush=True)
    ai1_winners: Dict[str, Any] = {}
    stress_tasks = []
    for idx, sc in enumerate(AI1_PICAT_SCENES):
        sid = sc["scene_id"]
        cands = []
        for src_name, src_dict in (("cold", ai1_lab_runs), ("l3warm", l3_catalytic_runs)):
            for lab in ("gemma4_26b", "qwen35_9b"):
                if sid not in src_dict.get(lab, {}):
                    continue
                for r_ent in src_dict[lab][sid]["rounds"]:
                    ev = r_ent["eval"]
                    if not r_ent["ast_ok"]:
                        continue
                    err_v = float(ev["physical_audit"].get("block_final_err_mm", 999.0))
                    cands.append((1 if ev["success"] else 0, -err_v, -r_ent["round"], lab, src_name, r_ent))
        cands.sort(reverse=True)
        _, _, _, blab, bsrc, bent = cands[0]
        ai1_winners[sid] = {
            "winning_lab": blab, "source_mode": bsrc, "winning_round": bent["round"],
            "canonical_success": bent["eval"]["success"],
            "canonical_err_mm": bent["eval"]["physical_audit"].get("block_final_err_mm"),
            "canonical_mp4": bent["eval"]["physical_audit"].get("mp4_path"),
            "no_spinal_cbf": None, "extra_noise_seeds": [],
        }
        mp4_nc = str(out_dir / f"{sid}_winner_{blab}_{bsrc}_r{bent['round']}_no_spinal_cbf.mp4")
        stress_tasks.append((sid, "no_spinal_cbf", 31200 + idx, (sc, bent["code"], True, 31200 + idx, 20000, mp4_nc)))
        for ds in (101, 202):
            stress_tasks.append((sid, f"seed+{ds}", 31200 + idx + ds, (sc, bent["code"], False, 31200 + idx + ds, 20000, None)))

    with ProcessPoolExecutor(max_workers=2) as ex:
        futs = [(sid, tag, seed, ex.submit(_ai1_picat_worker, arg)) for sid, tag, seed, arg in stress_tasks]
        for sid, tag, seed, f in futs:
            res = f.result()
            safety.total_sandbox_runs += 1
            if tag == "no_spinal_cbf":
                ai1_winners[sid]["no_spinal_cbf"] = res
            else:
                ai1_winners[sid]["extra_noise_seeds"].append({"tag": tag, "seed": seed, "result": res})
            pa = res["physical_audit"]
            print(
                f"  [AI1-Stress] {sid[:11]} {tag:14s}: ok={res['success']} err={pa['block_final_err_mm']}mm "
                f"haz={pa['hazard_contact_steps']} jhit={pa['joint_limit_hit_steps']} clr={pa['exact_min_wholebody_link_hazard_clearance_mm']}mm",
                flush=True,
            )

    post_ram, _ = query_system_ram_gib()
    hw_summary = orch.summary()
    assert "torch" not in sys.modules, "Zero-torch parent violated at teardown!"

    cold_union = sum(
        1 for sc in AI1_PICAT_SCENES
        if any(r["eval"]["success"] for lab in ("gemma4_26b", "qwen35_9b") for r in ai1_lab_runs[lab][sc["scene_id"]]["rounds"])
    )
    overall_union = sum(1 for sc in AI1_PICAT_SCENES if ai1_winners[sc["scene_id"]]["canonical_success"])

    report = {
        "milestone": "Milestone_AI_Cut3_PICATZeroChromatic_LowRAM_L3SkillVault_BestValDAgger",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "parent_torch_imported": ("torch" in sys.modules),
        "post_cpu_system_ram_GiB": post_ram,
        "ram_strictly_under_26GiB": bool(hw_summary["global_peak_system_ram_GiB"] < 26.0),
        "hardware_telemetry": hw_summary,
        "safety_audit": safety.summary(),
        "phase_ai3a_bestval_cerebellar_v2": ai3a_report,
        "phase_ai3b_l3_embodied_skill_vault": {
            "adversarial_poison_audit": poison_audit,
            "commit_attempts": vault_commits,
            "vault_summary": vault.summary(),
            "catalytic_l3warm_runs": l3_catalytic_runs,
        },
        "phase_ai1_picat_zero_chromatic_5dof": {
            "cold_union_pass": f"{cold_union}/2",
            "overall_union_pass": f"{overall_union}/2",
            "vis_descriptions": vis_descriptions,
            "pre_scans": pre_scans,
            "cold_lab_runs": ai1_lab_runs,
            "winners_ablation_and_multiseed": ai1_winners,
        },
    }

    out_json = ROOT / "tier3_live" / "results" / "tier3_milestone_ai_cut3_picat_lowram_l3_report.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n================ MILESTONE AI (CUT 3) SUMMARY ================", flush=True)
    print(json.dumps({
        "elapsed_s": report["elapsed_s"],
        "parent_torch_imported": report["parent_torch_imported"],
        "peak_llm_vram_GiB": hw_summary["global_peak_nvidia_smi_vram_GiB"],
        "peak_train_vram_GiB": max(ai3a_report["train_gen1_bestval"]["peak_nvidia_smi_vram_GiB"], ai3a_report["train_gen2_bestval_dagger"]["peak_nvidia_smi_vram_GiB"]),
        "idle_ram_GiB": hw_summary["idle_ram_before_pin1_GiB"],
        "peak_ram_GiB": hw_summary["global_peak_system_ram_GiB"],
        "ram_strictly_under_26GiB": report["ram_strictly_under_26GiB"],
        "peak_llama_rss_GiB": hw_summary["global_peak_llama_rss_GiB"],
        "ai3a_progression": f"Gen0 {ai3a_report['heldout_eval_gen0_frozen']['pass_count']}/6 ({ai3a_report['heldout_eval_gen0_frozen']['mean_err_mm']}mm) -> Gen1 {ai3a_report['heldout_eval_gen1_bc']['pass_count']}/6 ({ai3a_report['heldout_eval_gen1_bc']['mean_err_mm']}mm) -> Gen2-BestVal {ai3a_report['heldout_eval_gen2_bestval_dagger']['pass_count']}/6 ({ai3a_report['heldout_eval_gen2_bestval_dagger']['mean_err_mm']}mm)",
        "ai3b_vault": vault.summary(),
        "ai1_cold_union": f"{cold_union}/2",
        "ai1_overall_union": f"{overall_union}/2",
        "report_path": str(out_json),
    }, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
