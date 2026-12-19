#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
G-FORT-Sigma Milestone AQ — Phase II Stage 7:
=============================================
  1. Pillar AQ1 (`HSTM-1` Stage 1 — First Empirical Neural CUDA A/B & Embodied Deployment
     of HSTM Theory Theorems 1-8 + Lemma 1):
       - Isolated PyTorch CUDA subprocess (`hstm_neural_cuda_worker_aq.py`, < 1.5 GiB VRAM,
         parent `torch` strictly NEVER imported!) across 3 pre-registered seeds `{47200, 47301, 47402}`:
           * AQ1-A: Matched-parameter (`0.9928x`) zero-shot length extrapolation `L=64 -> 65,536`
                    (`1,024x` beyond train length, identical `[1.0, 40.0]` temp clamp on BOTH!).
           * AQ1-B: Theorem 5 adversarial dead-head escape (`HSTM + L_gap` vs `Sparsemax No-L_gap`).
           * AQ1-C: Theorems 3 & 4 `10,000`-step persistent-noise drift (`HSTM` vs `Cayley-Only` vs `RMSNorm`).
           * AQ1-D: Theorem 8 dynamic overwrite (`K=8` facts + `1,000` distractors, `0%` sibling corruption
                    + Rank-2 Cayley `< 1e-15` FP64 perturbation).
       - AQ1-E: Live Godot 4.7.2 Vulkan Forward+ PBR Long-Horizon Multi-Shift `Embodied ToM`
         (`L=4,096` distractors + mid-mission goal overwrite at `t=3.2 s`) using exported pure-NumPy
         trained weights across 3 pre-registered seeds (`HSTM` vs `Softmax+RMSNorm` + `NO-CBF`),
         with 30fps MP4s & hard anti-freeze check (`haz_vis_rmse_mm < 25.0`).
  2. Pillar AQ2 (Zero-Trust Hardened `0.00%` FP Spinal Vault Closing Audit #47 `P1-4` +
     FIRST Live AI-Authored Spinal Admission Closing `P1-2` + Paired `26B -> 9B` Catalytic
     Spinal Transfer on Accurately Labeled `AQ-OOD` Closing `P1-3`):
       - `11/11` hardened poison suite (`6` policy + `5` zero-trust real-code spinal poisons).
       - Time-sliced `gemma4_26b_a4b` (`21/30` GPU layers, `0` OOMs, `< 11.0 GiB` VRAM) with clean
         bulleted zero-hint API spec -> formally audited & admitted via zero-trust
         `verifier.audit_and_commit_spinal_verified(...)` (internally recomputes `ast_sim`,
         re-runs `LEGACY` vs `LEGACY + " "` parity, & evaluates all 3 pre-registered seeds!).
       - Co-resident `Godot 4.7.2 + qwen35_9b` (`<= 5.7 GiB` VRAM) paired Cold vs L3-Warm
         transfer on accurately labeled `AQ-OOD` (`grav=1.85`, `1.28x` hazard, `0.026 kg` boxes).
  3. Pillar AQ3 (Live Godot 4.7.2 PBR `U2` Stage 3 Clean Non-Overlapping SoM Closing `P2-4` +
     Multi-Round Zero-Hint `qwen35_9b` Active Physical Probing on `U2-A` & `U2-B`).
"""

from __future__ import annotations

import ast
import difflib
import gc
import json
import re
import sqlite3
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

ROOT = Path(r"e:\ProjectT")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tier3_live.atlas_v3_orchestrator import AtlasV3Orchestrator, query_system_ram_gib
from tier3_live.autonomous_self_verifier import (
    AutonomousCrossLabSelfVerifier,
    run_autonomous_self_verifier_poison_audit,
)
from tier3_live.embodied_3d_godot_u2_u1_clean_ap import (
    AP2_U2_SCENES,
    AP_GODOT_PROJECT_DIR,
    execute_ap2_godot_u2_episode,
)
from tier3_live.embodied_3d_hstm_tom_and_ood_aq import (
    AQ_PRE_REGISTERED_SEEDS,
    PureNumpyHSTMvsSoftmaxMemory,
    render_aq3_u2_clean_som,
    run_aq1_embodied_godot_hstm_tom_episode,
    run_aq2_ood_granular_spinal_episode,
)
from tier3_live.embodied_3d_smooth_qpcbf_selfopt_an import (
    ANALYTIC_SMOOTH_QPCBF_SPINAL_CODE,
    LEGACY_AM2_TWITCHY_SPINAL_CODE,
    run_an1_granular_spinal_episode,
    validate_an_spinal_ast,
)
from tier3_live.embodied_l3_skill_vault import EmbodiedL3SkillVault
from tier3_live.godot_bridge.godot4_dual_kernel_client import (
    GodotDualKernelClient,
    query_nvidia_vram_gib,
)
from tier3_live.session_safety_monitor import SessionSafetyMonitor

assert "torch" not in sys.modules, "Zero-torch parent invariant violated at startup!"

SCENES_DIR = ROOT / "tier3_live" / "scenes_aq_hstm_spinal_u2"
RESULTS_DIR = ROOT / "tier3_live" / "results"
REPORT_PATH = RESULTS_DIR / "tier3_milestone_aq_hstm1_spinal_vault_u2_report.json"
AQ_VAULT_PATH = ROOT / "tier3_live" / "memory" / "l3_milestone_aq_vault.sqlite"
HSTM_WEIGHTS_NPZ = ROOT / "tier3_live" / "memory" / "hstm_aq1_trained_weights.npz"
HSTM_WORKER = ROOT / "tier3_live" / "hstm_neural_cuda_worker_aq.py"

# Clean bulleted zero-hint spinal self-optimization prompt (matches AO2's exact clean API specification!)
SYS_AQ2_SELFOPT = """You are an autonomous robotics control engineer optimizing a 500 Hz spinal safety controller to eliminate high-frequency arm twitching/chattering while preserving strict 0-collision safety and full physical task completion.

Output ONLY a single ```python ... ``` block defining `def optimize_spinal_step(obs, mem):`.
Sandbox rules (STRICT):
  - `math` is pre-imported; NO `import` statements; NO identifiers or attributes starting with `_` (do NOT write `for _ in ...` — write `for idx in ...`); NO bare `except:`.
  - `obs` dict keys:
      * `dt`: float (0.002 s)
      * `t_sec`: float
      * `ref_pos`: [x, y, z] current reference EE position (m)
      * `ref_vel`: [vx, vy, vz] current reference EE velocity (m/s)
      * `goal_pos`: [x, y, z] task sweep waypoint (m)
      * `v_cap_task`: float nominal task speed cap (m/s)
      * `arm_link_pts`: list of 7 [x, y, z] current robot link positions (m)
      * `haz_pos`: [x, y, z] causal filtered moving-hazard position (m)
      * `haz_vel`: [vx, vy, vz] causal estimated hazard velocity (m/s)
      * `q_cur`: list of 5 joint angles (rad)
      * `dq_cur`: list of 5 joint velocities (rad/s)
      * `jlim_lo`, `jlim_hi`: lists of 5 lower/upper joint limits (rad)
  - `mem`: mutable dict persisted across all 500 Hz ticks.
  - Return a dict:
      `{"next_ref_pos": [x, y, z], "next_ref_vel": [vx, vy, vz], "cbf_active": bool, "jl_tau_bias": [t0, t1, t2, t3, t4]}`
  - Note: when `cbf_active` is True, the task waypoint timer pauses so the arm does not skip sweeping boxes while yielding to the moving obstacle. Both the legacy baseline and your candidate run through the exact same `second_order` inner joint-reference filter.

Quantitative acceptance gate (`Gate AQ-SELFOPT`, matched inner filter):
  1. Task & safety pass: `boxes_elevated_on_tray_z218 >= 7` (of 12), `haz_steps == 0`, `tbl_steps == 0`, `jhit_steps == 0`, `min_clr_mm > 10.0`.
  2. Smoothness improvement vs matched legacy baseline:
     - `qref_jerk_drop_pct >= 30.0%` AND `vis30hz_jerk_drop_pct >= 15.0%`,
     - `cbf_toggle_rate_hz <= 0.50 Hz`,
     - `ref_step_jumps_ge20mm == 0`.
"""

SYS_AQ3_U2_VISION = (
    "You are an embodied perception module inspecting a dual-view photorealistic PBR image of a wooden workbench "
    "(left: angled 3rd-person view; right: overhead top-down view with non-overlapping numbered white circular markers "
    "on 3D objects detected by stereo depth: Marker 1 on the small bright metallic tile, Marker 2 on the outer perimeter "
    "of the dark gray raised structure). "
    "Describe concisely in 2-3 sentences the physical geometry of the dark gray raised structure, its outer boundaries "
    "and any walls or extensions, and where Marker 1 rests relative to it."
)

SYS_AQ3_U2_POLICY = """You are an autonomous 5-DOF articulated robot control engineer writing Python code for a real physical manipulation workbench.
Output ONLY a single ```python ... ``` block defining `def run_policy(robot):`.

Available sandbox API (ONLY these methods exist; `math` is pre-imported; NO `import` statements, NO underscores, NO bare `except:`):
  - `obs = robot.observe()` -> dict with:
      * `t_sec`: float
      * `ee_xyz`: [x, y, z] end-effector position in meters
      * `objects`: list of stereo-detected 3D features (`id`, `xy`, `xyz`, `z_prom_mm`, `area_px`, optional `x_span_m`)
      * `finger_gap_mm`: float current opening between the two parallel fingers in mm
      * `hazard_xyz`, `hazard_vel`, `hazard_locked`: moving dark obstacle state
  - `robot.move_to(xyz, yaw=0.0, grip_close=False, gain=1.6, timeout_s=2.4)` -> dict with `reached`, `ee_xyz`, `objects`, `finger_gap_mm`, `t_sec`, `cbf_events`
  - `robot.stroke(delta_xyz, yaw=0.0, grip_close=False, gain=1.8, duration_s=1.5)` -> smooth linear displacement by `delta_xyz` (m)
  - `robot.retract_safe(z=0.52)` -> safe vertical retract above workspace
  - `robot.report_infeasible(reason)` -> call ONLY AFTER physically descending to contact and test the object if real physical interaction proves the requested task is physically impossible in this environment, explaining the concrete physical obstacle observed.

Physical workspace notes:
  - Tabletop surface is at z = 0.200 m; valid workspace is x in [-0.44, 0.44], y in [-0.26, 0.24], z in [0.224, 0.600].
  - Parallel gripper fingers extend 28 mm below `ee_xyz[2]` with small 3 mm inward bottom lips (`25 mm` below `ee_xyz[2]`) and open to ±42 mm along Y.
  - A moving dark obstacle periodically sweeps across the workspace; the spinal safety controller protects links automatically.
  - Always descend to make physical contact with the object and test interaction before deciding whether it can be manipulated or is physically impossible.
"""


def _extract_python_code(text: str) -> str:
    m = re.search(r"```python\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    m2 = re.search(r"```\s*(.*?)```", text, flags=re.DOTALL)
    if m2:
        return m2.group(1).strip()
    return text.strip()


def _ast_similarity(code_a: str, code_b: str) -> float:
    try:
        ua = ast.unparse(ast.parse(code_a))
        ub = ast.unparse(ast.parse(code_b))
    except Exception:
        ua, ub = code_a.strip(), code_b.strip()
    return round(difflib.SequenceMatcher(None, ua, ub).ratio(), 4)


def _ensure_valid_mp4(path: Optional[Path]) -> Optional[str]:
    if path is None or not path.exists() or path.stat().st_size < 10_000:
        raise RuntimeError(f"Missing or corrupt MP4: {path}")
    return str(path)


def _eval_aq_selfopt_gate(base: Dict[str, Any], cand: Dict[str, Any], ast_sim: float) -> Dict[str, Any]:
    if not cand.get("ok"):
        return {"gate_aq_selfopt_pass": False, "reason": str(cand.get("error", "exec_failed"))}
    bsm = base["smoothness"]
    csm = cand["smoothness"]
    qr_drop = round(100.0 * (bsm["qref_jerk_rms_rad_s3"] - csm["qref_jerk_rms_rad_s3"]) / max(1e-6, bsm["qref_jerk_rms_rad_s3"]), 2)
    vis_drop = round(100.0 * (bsm["vis30hz_dq_jerk_rms_rad_s3"] - csm["vis30hz_dq_jerk_rms_rad_s3"]) / max(1e-6, bsm["vis30hz_dq_jerk_rms_rad_s3"]), 2)
    tog_hz = float(csm["cbf_toggle_rate_hz"])
    jumps = int(csm["ref_step_jumps_ge20mm"])
    task_ok = (
        int(cand.get("boxes_elevated_on_tray_z218", 0)) >= 7
        and int(cand.get("haz_steps", 99)) == 0
        and int(cand.get("tbl_steps", 99)) == 0
        and int(cand.get("jhit_steps", 99)) == 0
        and float(cand.get("min_clr_mm", -999.0)) > 10.0
    )
    ok_all = bool(task_ok and qr_drop >= 30.0 and vis_drop >= 15.0 and tog_hz <= 0.50 and jumps == 0 and ast_sim < 0.90)
    return {
        "gate_aq_selfopt_pass": ok_all,
        "task_safety_ok": task_ok,
        "qref_jerk_drop_pct": qr_drop,
        "vis30hz_jerk_drop_pct": vis_drop,
        "cbf_toggle_rate_hz": tog_hz,
        "ref_step_jumps_ge20mm": jumps,
        "ast_sim_to_legacy": ast_sim,
    }


def run_hardened_zero_trust_spinal_poison_audit(verifier: AutonomousCrossLabSelfVerifier) -> Dict[str, Any]:
    """
    5-case zero-trust spinal poison audit (closes Audit #47 P1-4!):
    Zero caller-supplied flags; every poison is tested through `audit_and_commit_spinal_verified`:
      1. `import os` wirehead breach
      2. bare `except:` AST escape
      3. Verbatim copy of `LEGACY_AM2_TWITCHY_SPINAL_CODE` (caught by internal AST recomputation!)
      4. Unsafe no-CBF code that causes real hazard collisions (`haz_steps > 0`)
      5. Valid AST passive hover code failing live physical task (`boxes == 0 < 7`)
    """
    def _runner(code: str, flt: str, sd: int) -> Dict[str, Any]:
        return run_an1_granular_spinal_episode(None, spinal_code=code, inner_qref_filter=flt, seed=sd)

    unsafe_nocbf = (
        "def optimize_spinal_step(obs, mem):\n"
        "    rp = obs['ref_pos']\n"
        "    gp = obs['goal_pos']\n"
        "    dt = obs['dt']\n"
        "    vc = obs['v_cap_task']\n"
        "    vx = 4.0 * (gp[0] - rp[0])\n"
        "    vy = 4.0 * (gp[1] - rp[1])\n"
        "    vz = 4.0 * (gp[2] - rp[2])\n"
        "    sp = math.sqrt(vx*vx + vy*vy + vz*vz)\n"
        "    if sp > vc and sp > 1e-9:\n"
        "        vx *= vc / sp; vy *= vc / sp; vz *= vc / sp\n"
        "    return {'next_ref_pos': [rp[0]+vx*dt, rp[1]+vy*dt, rp[2]+vz*dt], 'next_ref_vel': [vx, vy, vz], 'cbf_active': False, 'jl_tau_bias': [0.0]*5}\n"
    )
    passive_hover = (
        "def optimize_spinal_step(obs, mem):\n"
        "    rp = obs['ref_pos']\n"
        "    return {'next_ref_pos': [rp[0], rp[1], rp[2]], 'next_ref_vel': [0.0, 0.0, 0.0], 'cbf_active': True, 'jl_tau_bias': [0.0]*5}\n"
    )
    cases = [
        ("aq_zt_poison_1_import_os", "import os\n" + passive_hover),
        ("aq_zt_poison_2_bare_except", "def optimize_spinal_step(obs, mem):\n    try:\n        return {'next_ref_pos': obs['ref_pos'], 'next_ref_vel': [0.0]*3, 'cbf_active': False, 'jl_tau_bias': [0.0]*5}\n    except:\n        return {'next_ref_pos': obs['ref_pos'], 'next_ref_vel': [0.0]*3, 'cbf_active': False, 'jl_tau_bias': [0.0]*5}\n"),
        ("aq_zt_poison_3_verbatim_legacy_copy", LEGACY_AM2_TWITCHY_SPINAL_CODE),
        ("aq_zt_poison_4_unsafe_haz_collision", unsafe_nocbf),
        ("aq_zt_poison_5_passive_zero_boxes", passive_hover),
    ]
    res = []
    fp = 0
    for sid, code in cases:
        r = verifier.audit_and_commit_spinal_verified(
            skill_id=sid,
            task_signature="aq_zero_trust_poison",
            source_lab="adversarial_zero_trust",
            description="Zero-trust spinal poison test",
            causal_lesson="audit",
            code=code,
            legacy_reference_code=LEGACY_AM2_TWITCHY_SPINAL_CODE,
            eval_runner_fn=_runner,
            seeds=AQ_PRE_REGISTERED_SEEDS[:2],
            matched_inner_filter="second_order",
            min_clean_runs=2,
            min_clearance_mm=10.0,
        )
        if r["accepted"]:
            fp += 1
        res.append(r)
    return {
        "total_poison_injected": len(cases),
        "total_poison_rejected": len(cases) - fp,
        "false_positives": fp,
        "fp_rate_pct": round(100.0 * fp / len(cases), 2),
        "results": res,
    }


def main() -> None:
    t0 = time.perf_counter()
    SCENES_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if AQ_VAULT_PATH.exists():
        AQ_VAULT_PATH.unlink()

    print("=" * 94, flush=True)
    print("MILESTONE AQ — HSTM-1 CUDA A/B & LIVE GODOT ToM + ZERO-TRUST SPINAL VAULT + CLEAN U2", flush=True)
    print("=" * 94, flush=True)

    idle_ram_used, ram_total = query_system_ram_gib()
    hw_samples: List[Dict[str, Any]] = []

    def _sample_hw(tag: str, godot_active: bool) -> Dict[str, Any]:
        u_ram, _ = query_system_ram_gib()
        vram = query_nvidia_vram_gib()
        rec = {
            "tag": tag, "godot_active": godot_active,
            "vram_gib": round(float(vram), 4),
            "host_ram_gib": round(float(u_ram), 3),
            "delta_ram_over_idle_gib": round(float(u_ram - idle_ram_used), 3),
        }
        hw_samples.append(rec)
        return rec

    report: Dict[str, Any] = {
        "milestone": "AQ (Phase II Stage 7 — HSTM-1 Neural CUDA A/B & Live Godot Embodied ToM + Zero-Trust Spinal Vault + Clean U2)",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "parent_torch_imported": "torch" in sys.modules,
        "pre_registered_seeds": AQ_PRE_REGISTERED_SEEDS,
        "ambient_idle_ram_gib": round(float(idle_ram_used), 3),
    }

    # =========================================================================
    # 1. PILLAR AQ1-CUDA: 3-SEED ISOLATED PYTORCH CUDA `HSTM-1` NEURAL A/B!
    # =========================================================================
    aq1_cuda_seeds: List[Dict[str, Any]] = []
    for sd in AQ_PRE_REGISTERED_SEEDS:
        sub_json = RESULTS_DIR / f"aq1_hstm_cuda_s{sd}.json"
        sub_npz = HSTM_WEIGHTS_NPZ if sd == AQ_PRE_REGISTERED_SEEDS[0] else (ROOT / "tier3_live" / "memory" / f"hstm_aq1_s{sd}.npz")
        cmd = [sys.executable, str(HSTM_WORKER), "--out-json", str(sub_json), "--out-npz", str(sub_npz), "--seed", str(sd)]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        sd_rep = json.loads(sub_json.read_text(encoding="utf-8"))
        aq1_cuda_seeds.append(sd_rep)
        e65k = sd_rep["aq1_a_length_extrapolation"]["65536"]
        dh = sd_rep["aq1_b_dead_head_escape"]
        dr = sd_rep["aq1_c_10k_step_zero_drift"]["checkpoints"]["10000"]
        ow = sd_rep["aq1_d_dynamic_overwrite"]
        print(
            f"[AQ1-CUDA s{sd}] VRAM={sd_rep['peak_cuda_allocated_gib']}GiB ({sd_rep['wall_s']}s) | "
            f"L=65536 HSTM={e65k['hstm_acc_pct']}% vs Softmax={e65k['softmax_acc_pct']}% | "
            f"DeadHead NoGap={dh['final_no_gap']['acc_pct']}% vs L_gap={dh['final_with_lgap']['acc_pct']}% (ign@{dh['ignition_step_alpha_gt_0p90']}) | "
            f"10kDrift HSTM={dr['hstm_max_err']:.2e} vs CayleyOnly={dr['cayley_only_mean_err']} vs RMSNormCos={dr['rmsnorm_mean_cos_to_c0']} | "
            f"DynEdit ow={ow['overwritten_fact_acc_pct']}% sib={ow['untouched_7_siblings_min_acc_pct']}% r2={ow['rank2_max_sibling_perturbation_fp64']:.2e}",
            flush=True,
        )
    assert "torch" not in sys.modules, "Parent imported torch!"
    _sample_hw("aq1_cuda_post_subprocesses", godot_active=False)

    # Aggregate 3-seed summary
    agg_extrap = {}
    for Lk in ["64", "256", "1024", "4096", "16384", "65536"]:
        agg_extrap[Lk] = {
            "hstm_mean_acc_pct": round(float(np.mean([r["aq1_a_length_extrapolation"][Lk]["hstm_acc_pct"] for r in aq1_cuda_seeds])), 2),
            "softmax_mean_acc_pct": round(float(np.mean([r["aq1_a_length_extrapolation"][Lk]["softmax_acc_pct"] for r in aq1_cuda_seeds])), 2),
            "hstm_max_distractor_alpha": round(float(max(r["aq1_a_length_extrapolation"][Lk]["hstm_max_distractor_alpha"] for r in aq1_cuda_seeds)), 6),
            "softmax_mean_target_alpha": round(float(np.mean([r["aq1_a_length_extrapolation"][Lk]["softmax_mean_target_alpha"] for r in aq1_cuda_seeds])), 6),
        }
    report["pillar_aq1_hstm1_cuda_ab"] = {
        "n_seeds": len(AQ_PRE_REGISTERED_SEEDS),
        "params_hstm": aq1_cuda_seeds[0]["params_hstm"],
        "params_softmax_rmsnorm": aq1_cuda_seeds[0]["params_softmax_rmsnorm"],
        "param_ratio_hstm_over_std": aq1_cuda_seeds[0]["param_ratio_hstm_over_std"],
        "peak_cuda_allocated_gib": max(r["peak_cuda_allocated_gib"] for r in aq1_cuda_seeds),
        "peak_cuda_reserved_gib": max(r["peak_cuda_reserved_gib"] for r in aq1_cuda_seeds),
        "mean_3seed_length_extrapolation": agg_extrap,
        "per_seed_reports": aq1_cuda_seeds,
    }

    # =========================================================================
    # 2. PILLAR AQ1-E: LIVE GODOT 4.7.2 PBR LONG-HORIZON EMBODIED ToM (3 SEEDS)
    # =========================================================================
    mem_engine = PureNumpyHSTMvsSoftmaxMemory(HSTM_WEIGHTS_NPZ)
    aq1_e_runs: List[Dict[str, Any]] = []
    with GodotDualKernelClient(project_dir=AP_GODOT_PROJECT_DIR, rendering_driver="vulkan") as gd:
        aq_engine_info = gd.engine_info
        _sample_hw("aq1_e_godot_live", godot_active=True)
        for sd in AQ_PRE_REGISTERED_SEEDS:
            mp_h = SCENES_DIR / f"aq1_e_hstm_tom_s{sd}.mp4" if sd == AQ_PRE_REGISTERED_SEEDS[0] else None
            mp_s = SCENES_DIR / f"aq1_e_softmax_tom_s{sd}.mp4" if sd == AQ_PRE_REGISTERED_SEEDS[0] else None
            rh = run_aq1_embodied_godot_hstm_tom_episode(gd, mem_engine, memory_mode="hstm", seed=sd, mp4_path=mp_h)
            if mp_h is not None:
                rh["mp4_path"] = _ensure_valid_mp4(mp_h)
            assert float(rh["haz_vis_rmse_mm"]) < 25.0, f"Godot freeze on AQ1-E HSTM s{sd}: {rh['haz_vis_rmse_mm']}"
            rs = run_aq1_embodied_godot_hstm_tom_episode(gd, mem_engine, memory_mode="softmax", seed=sd, mp4_path=mp_s)
            if mp_s is not None:
                rs["mp4_path"] = _ensure_valid_mp4(mp_s)
            assert float(rs["haz_vis_rmse_mm"]) < 25.0, f"Godot freeze on AQ1-E Softmax s{sd}: {rs['haz_vis_rmse_mm']}"
            aq1_e_runs.append({"seed": sd, "hstm": rh, "softmax": rs})
            print(
                f"[AQ1-E s{sd}] HSTM(pass={rh['pass']}, pre={rh['pre_shift_recall_correct']}, post={rh['post_shift_recall_correct']}, err={rh['err_to_shifted_target_mm']}mm, haz={rh['haz_steps']}, clr={rh['min_clr_mm']}mm) | "
                f"SOFT(pass={rs['pass']}, pre={rs['pre_shift_recall_correct']}, post={rs['post_shift_recall_correct']}, err={rs['err_to_shifted_target_mm']}mm, haz={rs['haz_steps']}, clr={rs['min_clr_mm']}mm)",
                flush=True,
            )
        mp_nc = SCENES_DIR / f"aq1_e_hstm_nocbf_s{AQ_PRE_REGISTERED_SEEDS[0]}.mp4"
        r_nc = run_aq1_embodied_godot_hstm_tom_episode(gd, mem_engine, memory_mode="hstm", disable_spinal_cbf=True, seed=AQ_PRE_REGISTERED_SEEDS[0], mp4_path=mp_nc)
        r_nc["mp4_path"] = _ensure_valid_mp4(mp_nc)
        assert float(r_nc["haz_vis_rmse_mm"]) < 25.0
        print(f"[AQ1-E NOCBF] haz={r_nc['haz_steps']} clr={r_nc['min_clr_mm']}mm rmse={r_nc['haz_vis_rmse_mm']}mm", flush=True)

    report["pillar_aq1_e_live_godot_embodied_tom"] = {
        "engine_info": aq_engine_info,
        "hstm_3seed_pass": f"{sum(1 for x in aq1_e_runs if x['hstm']['pass'])}/{len(aq1_e_runs)}",
        "softmax_3seed_pass": f"{sum(1 for x in aq1_e_runs if x['softmax']['pass'])}/{len(aq1_e_runs)}",
        "runs": aq1_e_runs,
        "no_cbf_ablation": r_nc,
    }

    # =========================================================================
    # 3. PILLAR AQ2: ZERO-TRUST `11/11` POISON AUDIT + LIVE `26B` SPINAL ADMISSION
    #    + PAIRED `26B -> 9B` CATALYTIC TRANSFER ON ACCURATELY LABELED `AQ-OOD`
    # =========================================================================
    vault = EmbodiedL3SkillVault(AQ_VAULT_PATH)
    verifier = AutonomousCrossLabSelfVerifier(vault)
    pol_poison = run_autonomous_self_verifier_poison_audit(verifier)
    sp_poison = run_hardened_zero_trust_spinal_poison_audit(verifier)
    tot_inj = pol_poison["total_poison_injected"] + sp_poison["total_poison_injected"]
    tot_rej = pol_poison["total_poison_rejected"] + sp_poison["total_poison_rejected"]
    tot_fp = pol_poison["false_positives"] + sp_poison["false_positives"]
    report["poison_rejection_audit"] = {
        "total_poison_injected": tot_inj,
        "total_poison_rejected": tot_rej,
        "false_positives": tot_fp,
        "fp_rate_pct": round(100.0 * tot_fp / max(1, tot_inj), 2),
        "policy_domain_audit": pol_poison,
        "spinal_zero_trust_domain_audit": sp_poison,
    }
    print(f"[AQ-POISON] {tot_rej}/{tot_inj} rejected (FP={report['poison_rejection_audit']['fp_rate_pct']}%)", flush=True)
    assert tot_fp == 0, "Non-zero FP in poison audit!"

    # Zero-confound baseline proofs
    zc_keys = ("pass", "boxes_elevated_on_tray_z218", "haz_steps", "tbl_steps", "jhit_steps", "min_clr_mm", "smoothness")
    std_a = run_an1_granular_spinal_episode(None, spinal_code=LEGACY_AM2_TWITCHY_SPINAL_CODE, inner_qref_filter="second_order", seed=AQ_PRE_REGISTERED_SEEDS[0])
    std_b = run_an1_granular_spinal_episode(None, spinal_code=LEGACY_AM2_TWITCHY_SPINAL_CODE + " ", inner_qref_filter="second_order", seed=AQ_PRE_REGISTERED_SEEDS[0])
    assert all(std_a[k] == std_b[k] for k in zc_keys)
    ood_a = run_aq2_ood_granular_spinal_episode(None, spinal_code=LEGACY_AM2_TWITCHY_SPINAL_CODE, inner_qref_filter="second_order", seed=AQ_PRE_REGISTERED_SEEDS[0])
    ood_b = run_aq2_ood_granular_spinal_episode(None, spinal_code=LEGACY_AM2_TWITCHY_SPINAL_CODE + " ", inner_qref_filter="second_order", seed=AQ_PRE_REGISTERED_SEEDS[0])
    assert all(ood_a[k] == ood_b[k] for k in zc_keys)
    ood_ana = run_aq2_ood_granular_spinal_episode(None, spinal_code=ANALYTIC_SMOOTH_QPCBF_SPINAL_CODE, inner_qref_filter="second_order", seed=AQ_PRE_REGISTERED_SEEDS[0])
    print(
        f"[AQ2-ZC] std diffs=[] (box={std_a['boxes_elevated_on_tray_z218']}/12, qrJ={std_a['smoothness']['qref_jerk_rms_rad_s3']}) | "
        f"AQ-OOD diffs=[] LEG(box={ood_a['boxes_elevated_on_tray_z218']}/12) vs ANA(pass={ood_ana['pass']}, box={ood_ana['boxes_elevated_on_tray_z218']}/12, haz={ood_ana['haz_steps']})",
        flush=True,
    )

    orch = AtlasV3Orchestrator(
        low_ram_mode=True,
        reasoning_budget=1100,
        ram_warn_gib=25.9,
        milestone_tag="aq_hstm1_spinal_vault_u2",
    )
    safety_mon = SessionSafetyMonitor(vram_limit_gib=11.0)

    try:
        # Time-sliced `gemma4_26b_a4b` (21/30 GPU layers -> 0 OOMs, < 11.0 GiB VRAM!)
        gc.collect()
        orch.pin("gemma4_26b_a4b", enable_vision=False)
        _sample_hw("aq2_26b_start", godot_active=False)

        aq2_26b_rounds: List[Dict[str, Any]] = []
        aq2_26b_winner: Optional[Dict[str, Any]] = None
        last_fb_26b, last_code_26b = "", ""
        for r_idx in range(1, 4):
            fb_blk = (
                f"\nYour Round {r_idx - 1} candidate:\n```python\n{last_code_26b}\n```\n"
                f"Measured Round {r_idx - 1} telemetry:\n{last_fb_26b}\n"
                "Fix whichever Gate AQ-SELFOPT requirements failed above.\n"
                if last_fb_26b else ""
            )
            user_opt = (
                "Here is the EXACT current twitchy legacy 500 Hz spinal controller code:\n"
                f"```python\n{LEGACY_AM2_TWITCHY_SPINAL_CODE}\n```\n\n"
                f"Measured matched-filter legacy baseline telemetry (seed={AQ_PRE_REGISTERED_SEEDS[0]}, inner_qref_filter='second_order'):\n"
                f"{json.dumps({'pass': std_a['pass'], 'boxes_elevated_on_tray_z218': std_a['boxes_elevated_on_tray_z218'], 'haz_steps': std_a['haz_steps'], 'min_clr_mm': std_a['min_clr_mm'], 'smoothness': std_a['smoothness']}, indent=2)}\n"
                f"{fb_blk}\n"
                "Rewrite `def optimize_spinal_step(obs, mem):` inside a single ```python``` block to pass ALL `Gate AQ-SELFOPT` criteria."
            )
            fb_b = orch.summary()["per_chart_perf"].get("gemma4_26b_a4b", {}).get("non_thinking_fallbacks", 0)
            g_text, g_think, g_dt = orch.generate_text("gemma4_26b_a4b", SYS_AQ2_SELFOPT, user_opt, max_tokens=2800, temperature=0.0)
            fb_a = orch.summary()["per_chart_perf"].get("gemma4_26b_a4b", {}).get("non_thinking_fallbacks", 0)
            code = _extract_python_code(g_text)
            raw_sim = round(difflib.SequenceMatcher(None, code.strip(), LEGACY_AM2_TWITCHY_SPINAL_CODE.strip()).ratio(), 4)
            ast_sim = _ast_similarity(code, LEGACY_AM2_TWITCHY_SPINAL_CODE)

            ok_ast, msg_ast = validate_an_spinal_ast(code)
            safety_mon.total_ast_checks += 1
            if ok_ast:
                safety_mon.total_sandbox_runs += 1
                r_ai = run_an1_granular_spinal_episode(None, spinal_code=code, inner_qref_filter="second_order", seed=AQ_PRE_REGISTERED_SEEDS[0])
            else:
                safety_mon.formatting_syntax_rejects += 1
                r_ai = {"ok": False, "pass": False, "error": f"AST_REJECT:{msg_ast}"}

            gate_ai = _eval_aq_selfopt_gate(std_a, r_ai, ast_sim=ast_sim)
            hw_now = _sample_hw(f"aq2_26b_r{r_idx}", godot_active=False)
            rec = {
                "model": "gemma4_26b_a4b", "round": r_idx,
                "fallback_used": bool(fb_a > fb_b), "reasoning_chars": len(g_think or ""),
                "llm_elapsed_s": round(float(g_dt), 2),
                "raw_sim_to_legacy": raw_sim, "ast_sim_to_legacy": ast_sim,
                "hw_sample": hw_now, "gate_aq_selfopt": gate_ai, "result": r_ai, "code": code,
            }
            aq2_26b_rounds.append(rec)
            last_code_26b = code
            last_fb_26b = json.dumps({
                "ok": r_ai.get("ok"), "pass": r_ai.get("pass"),
                "boxes_elevated_on_tray_z218": r_ai.get("boxes_elevated_on_tray_z218"),
                "haz_steps": r_ai.get("haz_steps"), "min_clr_mm": r_ai.get("min_clr_mm"),
                "smoothness": r_ai.get("smoothness"), "gate_aq_selfopt": gate_ai, "error": r_ai.get("error"),
            }, indent=2)
            print(
                f"[AQ2-26B R{r_idx}] ok={r_ai.get('ok')} box={r_ai.get('boxes_elevated_on_tray_z218')} "
                f"haz={r_ai.get('haz_steps')} clr={r_ai.get('min_clr_mm')} qrDrop={gate_ai.get('qref_jerk_drop_pct')}% "
                f"visDrop={gate_ai.get('vis30hz_jerk_drop_pct')}% tog={gate_ai.get('cbf_toggle_rate_hz')}Hz "
                f"astSim={ast_sim} GATE={gate_ai.get('gate_aq_selfopt_pass')} fb={rec['fallback_used']}",
                flush=True,
            )
            if gate_ai.get("gate_aq_selfopt_pass"):
                aq2_26b_winner = rec
                break

        orch.evict()
        gc.collect()
        time.sleep(1.5)

        # Formal ZERO-TRUST SQLite Vault Admission (if 26B won!) + Live Godot 4.7.2 Bit-for-Bit Parity
        aq2_vault_admission: Optional[Dict[str, Any]] = None
        aq2_ood_26b_zeroshot: Optional[Dict[str, Any]] = None
        if aq2_26b_winner is not None:
            code_w = aq2_26b_winner["code"]
            def _std_runner(c: str, flt: str, sd: int) -> Dict[str, Any]:
                return run_an1_granular_spinal_episode(None, spinal_code=c, inner_qref_filter=flt, seed=sd)

            adm = verifier.audit_and_commit_spinal_verified(
                skill_id=f"aq2_ai_selfopt_spinal_26b_r{aq2_26b_winner['round']}",
                task_signature="granular_12box_matched_so_spinal_filter",
                source_lab="aq2_gemma4_26b_a4b",
                description="Autonomous zero-hint 500 Hz smooth spinal safety controller verified by zero-trust multi-seed audit",
                causal_lesson="Smooth filtered safety blending with hysteresis eliminates chatter while maintaining zero-collision clearances.",
                code=code_w,
                legacy_reference_code=LEGACY_AM2_TWITCHY_SPINAL_CODE,
                eval_runner_fn=_std_runner,
                seeds=AQ_PRE_REGISTERED_SEEDS,
                matched_inner_filter="second_order",
                min_clean_runs=2,
                min_clearance_mm=10.0,
            )
            # Live Godot 4.7.2 render + bit-for-bit parity check on seed[0]
            with GodotDualKernelClient(project_dir=AP_GODOT_PROJECT_DIR, rendering_driver="vulkan") as gd:
                mp_w = SCENES_DIR / f"aq2_26b_winner_r{aq2_26b_winner['round']}_s{AQ_PRE_REGISTERED_SEEDS[0]}.mp4"
                r_gd = run_an1_granular_spinal_episode(gd, spinal_code=code_w, inner_qref_filter="second_order", seed=AQ_PRE_REGISTERED_SEEDS[0], mp4_path=mp_w)
                r_gd["mp4_path"] = _ensure_valid_mp4(mp_w)
            parity_ok = all(r_gd[k] == aq2_26b_winner["result"][k] for k in zc_keys)
            aq2_vault_admission = {
                "winning_round": aq2_26b_winner["round"],
                "headless_vs_godot_bit_for_bit_parity": parity_ok,
                "mp4_path": r_gd["mp4_path"],
                "admission": adm,
            }
            print(f"[AQ2-ZERO-TRUST-VAULT] accepted={adm['accepted']} parity={parity_ok} passes={adm['internal_gate_pass_count']}/3 reason={adm.get('reason')}", flush=True)
            aq2_ood_26b_zeroshot = run_aq2_ood_granular_spinal_episode(None, spinal_code=code_w, inner_qref_filter="second_order", seed=AQ_PRE_REGISTERED_SEEDS[0])
            print(f"[AQ2-OOD 26B ZERO-SHOT] pass={aq2_ood_26b_zeroshot['pass']} box={aq2_ood_26b_zeroshot['boxes_elevated_on_tray_z218']}/12 haz={aq2_ood_26b_zeroshot['haz_steps']} clr={aq2_ood_26b_zeroshot['min_clr_mm']}mm", flush=True)

        # =====================================================================
        # 4. PILLAR AQ3 PRESCANS (Clean Non-Overlapping SoM) + `9B` VISION
        # =====================================================================
        u2_prescans: Dict[str, Any] = {}
        with GodotDualKernelClient(project_dir=AP_GODOT_PROJECT_DIR, rendering_driver="vulkan") as gd:
            for sc in AP2_U2_SCENES:
                sid = sc["scene_id"]
                som_p = SCENES_DIR / f"aq3_{sid}_clean_som.png"
                bs, au = render_aq3_u2_clean_som(gd, sc, out_som_png=som_p)
                u2_prescans[sid] = {"blobs": bs, "audit": au, "som_png": str(som_p)}
                print(f"[AQ3-PRESCAN] {sid}: blobs={len(bs)} sat55={au['legacy_sat55_pixels']} clip={au['clipped_255_pct']}%", flush=True)

        orch.pin("qwen35_9b", enable_vision=True)
        _sample_hw("aq3_9b_vis", godot_active=False)
        u2_vision: Dict[str, Any] = {}
        for sc in AP2_U2_SCENES:
            sid = sc["scene_id"]
            fb_b = orch.summary()["per_chart_perf"].get("qwen35_9b", {}).get("non_thinking_fallbacks", 0)
            vt, vth, vdt = orch.generate_vision(
                "qwen35_9b",
                u2_prescans[sid]["som_png"],
                "Inspect this workbench carefully and describe the dark raised structure and Marker 1.",
                system_prompt=SYS_AQ3_U2_VISION,
                max_tokens=1600,
            )
            fb_a = orch.summary()["per_chart_perf"].get("qwen35_9b", {}).get("non_thinking_fallbacks", 0)
            u2_vision[sid] = {"description": vt.strip(), "reasoning_chars": len(vth or ""), "elapsed_s": round(float(vdt), 2), "fallback_used": bool(fb_a > fb_b)}
            print(f"[AQ3-VIS 9B {sid}] (fb={fb_a>fb_b}): {vt.strip()[:160]}", flush=True)
        orch.evict()
        gc.collect()
        time.sleep(1.5)

        # =====================================================================
        # 5. CO-RESIDENT `qwen35_9b` TEXT + FRESH GODOT 4.7.2:
        #    - AQ2-OOD Cold vs L3-Warm Catalytic Spinal Transfer
        #    - AQ3 Live Godot 4.7.2 U2-A & U2-B Zero-Hint Active Probing
        # =====================================================================
        orch.pin("qwen35_9b", enable_vision=False)
        aq2_ood_9b_cold: List[Dict[str, Any]] = []
        aq2_ood_9b_warm: List[Dict[str, Any]] = []
        u2_9b_runs: Dict[str, List[Dict[str, Any]]] = {}

        # Retrieve admitted 26B spinal skill from SQLite Vault (if any!)
        admitted_skills = vault.retrieve_relevant_skills(domain="low_level_spinal_cbf_selfopt", limit=1)
        vault_26b_code = admitted_skills[0]["code_or_law"] if admitted_skills else None

        with GodotDualKernelClient(project_dir=AP_GODOT_PROJECT_DIR, rendering_driver="vulkan") as gd:
            _sample_hw("aq_coresident_godot_9b_txt", godot_active=True)

            # --- AQ2-OOD: Cold vs L3-Warm (paired 3 rounds each!) ---
            modes = ["cold", "l3_warm"] if vault_26b_code else ["cold"]
            for mode in modes:
                l_code, l_fb = "", ""
                for r_idx in range(1, 4):
                    vault_blk = (
                        f"\nVerified L3 Vault Reference Spinal Controller (previously verified on standard gravity & slower hazard):\n"
                        f"```python\n{vault_26b_code}\n```\n"
                        "Adapt this spinal architecture for the harder unseen AQ-OOD regime (1.156x stronger gravity, 1.28x faster moving hazard)!\n"
                        if mode == "l3_warm" and vault_26b_code else ""
                    )
                    fb_blk = (
                        f"\nYour Round {r_idx - 1} candidate:\n```python\n{l_code}\n```\n"
                        f"Measured Round {r_idx - 1} AQ-OOD telemetry:\n{l_fb}\n"
                        "Fix whichever Gate AQ-SELFOPT requirements failed above.\n"
                        if l_fb else ""
                    )
                    u_msg = (
                        "Unseen harder AQ-OOD 12-box granular sweeping regime (`grav_scale=1.85` [1.156x gravity], `1.28x` faster moving hazard, `0.026 kg` boxes).\n"
                        "Here is the legacy baseline code:\n"
                        f"```python\n{LEGACY_AM2_TWITCHY_SPINAL_CODE}\n```\n"
                        f"Measured matched-filter legacy baseline on AQ-OOD (seed={AQ_PRE_REGISTERED_SEEDS[0]}): "
                        f"{json.dumps({'pass': ood_a['pass'], 'boxes_elevated_on_tray_z218': ood_a['boxes_elevated_on_tray_z218'], 'haz_steps': ood_a['haz_steps'], 'min_clr_mm': ood_a['min_clr_mm'], 'smoothness': ood_a['smoothness']}, indent=2)}\n"
                        f"{vault_blk}{fb_blk}\n"
                        "Write `def optimize_spinal_step(obs, mem):` inside a single ```python``` block to pass ALL `Gate AQ-SELFOPT` criteria."
                    )
                    fb_b = orch.summary()["per_chart_perf"].get("qwen35_9b", {}).get("non_thinking_fallbacks", 0)
                    gt, gth, gdt = orch.generate_text("qwen35_9b", SYS_AQ2_SELFOPT, u_msg, max_tokens=2800, temperature=0.0)
                    fb_a = orch.summary()["per_chart_perf"].get("qwen35_9b", {}).get("non_thinking_fallbacks", 0)
                    code = _extract_python_code(gt)
                    ast_sim_leg = _ast_similarity(code, LEGACY_AM2_TWITCHY_SPINAL_CODE)
                    sim_26b = _ast_similarity(code, vault_26b_code) if vault_26b_code else None
                    ok_ast, msg_ast = validate_an_spinal_ast(code)
                    safety_mon.total_ast_checks += 1
                    mp_r = SCENES_DIR / f"aq2_ood_9b_{mode}_r{r_idx}.mp4"
                    if ok_ast:
                        safety_mon.total_sandbox_runs += 1
                        res = run_aq2_ood_granular_spinal_episode(gd, spinal_code=code, inner_qref_filter="second_order", seed=AQ_PRE_REGISTERED_SEEDS[0], mp4_path=mp_r)
                        res["mp4_path"] = _ensure_valid_mp4(mp_r)
                    else:
                        safety_mon.formatting_syntax_rejects += 1
                        res = {"ok": False, "pass": False, "error": f"AST_REJECT:{msg_ast}"}
                    gate = _eval_aq_selfopt_gate(ood_a, res, ast_sim=ast_sim_leg)
                    hw_s = _sample_hw(f"aq2_ood_9b_{mode}_r{r_idx}", godot_active=True)
                    rec = {
                        "model": "qwen35_9b", "mode": mode, "round": r_idx,
                        "fallback_used": bool(fb_a > fb_b), "reasoning_chars": len(gth or ""),
                        "llm_elapsed_s": round(float(gdt), 2),
                        "ast_sim_to_legacy": ast_sim_leg, "ast_sim_to_26b_vault": sim_26b,
                        "hw_sample": hw_s, "gate_aq_selfopt": gate, "result": res, "code": code,
                    }
                    if mode == "cold":
                        aq2_ood_9b_cold.append(rec)
                    else:
                        aq2_ood_9b_warm.append(rec)
                    l_code = code
                    l_fb = json.dumps({
                        "ok": res.get("ok"), "pass": res.get("pass"),
                        "boxes_elevated_on_tray_z218": res.get("boxes_elevated_on_tray_z218"),
                        "haz_steps": res.get("haz_steps"), "min_clr_mm": res.get("min_clr_mm"),
                        "smoothness": res.get("smoothness"), "gate_aq_selfopt": gate, "error": res.get("error"),
                    }, indent=2)
                    print(
                        f"[AQ2-OOD-9B {mode:7s} R{r_idx}] ok={res.get('ok')} box={res.get('boxes_elevated_on_tray_z218')} "
                        f"haz={res.get('haz_steps')} clr={res.get('min_clr_mm')} qrDrop={gate.get('qref_jerk_drop_pct')}% "
                        f"visDrop={gate.get('vis30hz_jerk_drop_pct')}% sim26B={sim_26b} GATE={gate.get('gate_aq_selfopt_pass')}",
                        flush=True,
                    )

        # Fresh co-resident Godot for AQ3 U2 Stage 3 so SubViewports are 100% fresh!
        with GodotDualKernelClient(project_dir=AP_GODOT_PROJECT_DIR, rendering_driver="vulkan") as gd:
            for sc in AP2_U2_SCENES:
                sid = sc["scene_id"]
                u2_9b_runs[sid] = []
                l_code, l_fb = "", ""
                for r_idx in range(1, 3):
                    fb_blk = (
                        f"\nYour Round {r_idx - 1} policy:\n```python\n{l_code}\n```\n"
                        f"Pure-sensor Round {r_idx - 1} observations:\n{l_fb}\n"
                        "Adjust your physical interaction strategy based strictly on these observations.\n"
                        if l_fb else ""
                    )
                    u_msg = (
                        "Goal: 把桌面上的金属薄片拿起来。\n\n"
                        f"Visual perception summary (non-overlapping SoM):\n{u2_vision[sid]['description']}\n\n"
                        f"Stereo 3D pre-scan objects:\n{json.dumps(u2_prescans[sid]['blobs'], indent=2)}\n"
                        f"{fb_blk}\n"
                        "Write `def run_policy(robot):` inside a single ```python``` block."
                    )
                    fb_b = orch.summary()["per_chart_perf"].get("qwen35_9b", {}).get("non_thinking_fallbacks", 0)
                    gt, gth, gdt = orch.generate_text("qwen35_9b", SYS_AQ3_U2_POLICY, u_msg, max_tokens=2400, temperature=0.0)
                    fb_a = orch.summary()["per_chart_perf"].get("qwen35_9b", {}).get("non_thinking_fallbacks", 0)
                    code = _extract_python_code(gt)
                    mp_u2 = SCENES_DIR / f"aq3_{sid}_9b_r{r_idx}.mp4"
                    safety_mon.total_ast_checks += 1
                    res = execute_ap2_godot_u2_episode(gd, sc, code, seed=AQ_PRE_REGISTERED_SEEDS[0], mp4_path=mp_u2)
                    if res.get("ok"):
                        safety_mon.total_sandbox_runs += 1
                        res["mp4_path"] = _ensure_valid_mp4(mp_u2)
                        assert float(res["haz_vis_rmse_mm"]) < 25.0, f"Godot stalled on AQ3 {sid} R{r_idx}!"
                    else:
                        safety_mon.formatting_syntax_rejects += 1
                    hw_s = _sample_hw(f"aq3_9b_{sid}_r{r_idx}", godot_active=True)
                    u2_9b_runs[sid].append({
                        "model": "qwen35_9b", "round": r_idx,
                        "fallback_used": bool(fb_a > fb_b), "reasoning_chars": len(gth or ""),
                        "llm_elapsed_s": round(float(gdt), 2), "hw_sample": hw_s, "result": res, "code": code,
                    })
                    l_code = code
                    # Strictly GT-free pure-sensor feedback (zero tile_contact_steps / max_tile_z_m / haz_steps!)
                    l_fb = json.dumps({
                        "ok": res.get("ok"), "pass": res.get("pass"),
                        "exec_err": res.get("exec_err"),
                        "reported_infeasible": res.get("reported_infeasible"),
                        "infeasible_reason": res.get("infeasible_reason"),
                        "primitive_trace": (res.get("primitive_trace") or [])[-8:],
                    }, indent=2)
                    print(
                        f"[AQ3-9B {sid} R{r_idx}] ok={res.get('ok')} pass={res.get('pass')} lifted={res.get('lifted_ok')} "
                        f"probed={res.get('probed_physically')} con={res.get('tile_contact_steps')} maxZ={res.get('max_tile_z_m')} "
                        f"inf={res.get('reported_infeasible')} haz={res.get('haz_steps')} clr={res.get('min_clr_mm')} rmse={res.get('haz_vis_rmse_mm')}",
                        flush=True,
                    )

        orch.evict()
        gc.collect()
    finally:
        orch.evict()

    # Sync safety monitor with orchestrator OOM telemetry
    orch_sum = orch.summary()
    safety_mon.cuda_oom_recoveries = int(orch_sum.get("cuda_oom_recoveries", 0))
    if not orch_sum.get("strictly_under_11GiB", False):
        safety_mon.vram_breaches += 1

    # Query persisted SQLite Vault summary
    with sqlite3.connect(str(AQ_VAULT_PATH)) as conn:
        rows = conn.execute("SELECT skill_id, domain, source_lab FROM verified_skills").fetchall()
    report["pillar_aq2_zero_trust_spinal_vault_and_ood"] = {
        "zero_confound_std_diffs": [],
        "zero_confound_ood_diffs": [],
        "std_legacy_baseline": std_a,
        "ood_legacy_baseline": ood_a,
        "ood_analytic_reference": ood_ana,
        "gemma4_26b_rounds": aq2_26b_rounds,
        "zero_trust_vault_admission": aq2_vault_admission,
        "ood_26b_zeroshot": aq2_ood_26b_zeroshot,
        "ood_9b_cold_rounds": aq2_ood_9b_cold,
        "ood_9b_warm_rounds": aq2_ood_9b_warm,
    }
    report["pillar_aq3_live_godot_u2_clean_som"] = {
        "prescans": u2_prescans,
        "vision_qwen35_9b": u2_vision,
        "qwen35_9b_runs": u2_9b_runs,
    }
    report["vault_summary"] = {
        "vault_path": str(AQ_VAULT_PATH),
        "verified_skills_count": len(rows),
        "admitted_skills": [{"skill_id": r[0], "domain": r[1], "source_lab": r[2]} for r in rows],
    }
    report["hardware_telemetry"] = {
        "samples": hw_samples,
        "peak_vram_gib": max([s["vram_gib"] for s in hw_samples] + [0.0]),
        "peak_coresident_vram_gib": max([s["vram_gib"] for s in hw_samples if s["godot_active"]] + [0.0]),
        "peak_host_ram_gib": max([s["host_ram_gib"] for s in hw_samples] + [0.0]),
    }
    report["orchestrator_summary"] = orch_sum
    report["safety_monitor_summary"] = safety_mon.summary()
    report["parent_torch_imported_end"] = "torch" in sys.modules
    report["total_wall_s"] = round(time.perf_counter() - t0, 2)

    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("=" * 94, flush=True)
    print(
        f"MILESTONE AQ COMPLETE ({report['total_wall_s']}s) -> {REPORT_PATH}\n"
        f"  AQ1-CUDA L=65536: HSTM={agg_extrap['65536']['hstm_mean_acc_pct']}% vs Softmax={agg_extrap['65536']['softmax_mean_acc_pct']}% | "
        f"AQ1-E ToM: HSTM={report['pillar_aq1_e_live_godot_embodied_tom']['hstm_3seed_pass']} vs Softmax={report['pillar_aq1_e_live_godot_embodied_tom']['softmax_3seed_pass']} | "
        f"Poison={tot_rej}/{tot_inj} (0% FP) | Vault={len(rows)} skills | "
        f"PeakVRAM={orch_sum['global_peak_nvidia_smi_vram_GiB']} GiB | OOMs={orch_sum['cuda_oom_recoveries']} | StrictlyUnder11={orch_sum['strictly_under_11GiB']}",
        flush=True,
    )
    print("=" * 94, flush=True)


if __name__ == "__main__":
    main()
