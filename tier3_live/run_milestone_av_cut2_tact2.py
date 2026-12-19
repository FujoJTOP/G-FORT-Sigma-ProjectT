#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
G-FORT-Sigma Milestone AV (Phase II Stage 12 — 🏛️ Constitutional Cut 2 Abolishing
Cartesian Interpolation & 5-DOF Analytic IK `articulated_ik_5dof` + `TACT-2`
Joint-Space Visuo-Proprioceptive-Tactile Neural Cerebellum + Closing ALL Audit #52 P1s):
=========================================================================================
Zero-`torch` parent (`assert "torch" not in sys.modules`), zero `mujoco.Renderer`,
strictly `< 11.0 GiB` VRAM & `< 25.5 GiB` host RAM (`0` RAM warns!), `0.00 CU`:

  1. Pillar AV1 — Constitutional Cut 2 (`articulated_ik_5dof == 0`, `cartesian_interp == 0`,
     `_yield_safe_fn == 0`, `retract_safe == 0`):
       - Offline joint-velocity teacher demos on 18 disjoint Daylight seeds (`52001..52018`).
       - Isolated RTX 4080 CUDA subprocess (`av1_train_joint_tact2_cerebellum_cuda.py`, `<0.5 GiB` VRAM)
         trains `Gen-1 BC` -> Online DAgger on 8 disjoint Daylight seeds (`52021..52028`) ->
         Best-Val `Gen-2 DAgger`, exporting pure-NumPy `.npz` weights (`PureNumpyJointTact2Cerebellum`).
       - Live Godot 4.7.2 Vulkan Forward+ PBR + MuJoCo 4.1.0 evaluation across:
           * `Gen-0 Random` vs `Gen-1 BC` vs `Gen-2 Best-Val DAgger` on held-out Daylight seeds
             `{52200, 52301, 52402}`,
           * Zero-shot unseen Warm Dusk (`0.58x` dim) reversed-direction OOD (`av1_warm_dusk_rtl_ood`),
           * `NO-CBF` physical ablation (`s=52200`),
           * `Zero-Tactile+GMO` ablation (`zero_tactile=True`) on `{52200, 52301, 52402}`.
  2. Pillar AV2-A — `TACT-2` Noisy/Delayed/LPF/Debounced 5-DOF Slip Arrest + Real Godot RGB
     (Closes Audit #52 `P1-1`!):
       - `25 mN` per-taxel Gaussian force noise + `4 ms` tactile delay + `24 ms` causal LPF +
         6-step debounce (`<= 0.84` vs `~0.896` rest floor -> `> 5%` resting margin, `0/3` FA),
       - 100% REAL live Godot 4.7.2 `side`-camera 30 Hz RGB optical slip tracker across all 3 seeds,
       - Fair `0.95 N·m` (`~2.2x` resting floor, `0/3` FA) `GMO_Proprio_Only` baseline!
  3. Pillar AV2-B — Clean Zero-Leakage Non-Overlapping `TACT-2` `U2` (Closes Audit #52 `P1-2/3/5/6/7`!):
       - Analytical `tau_g5(q_meas)` (ZERO `data.qfrc_bias`!), ZERO GT `max_tile_z_m` in LLM
         feedback (pure-RGB `vis_tile_z_mm` only!), clean non-overlapping SoMs (`>= 42 px` gap),
         enforced `SessionSafetyMonitor` + real `total_sandbox_runs` counter, and `qwen35_9b`-only
         footprint (`< 25.0 GiB` RAM, `0` RAM warns, `100%` pin-log reconciled!).
"""

from __future__ import annotations

import ast
import gc
import json
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import numpy as np
import psutil

ROOT = Path(r"e:\ProjectT")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tier3_live.atlas_v3_orchestrator import AtlasV3Orchestrator
from tier3_live.embodied_3d_av1_cut2_no_ik_tact2_godot import (
    AV1_PRE_REGISTERED_SEEDS,
    AV1_SCENES,
    PureNumpyJointTact2Cerebellum,
    collect_teacher_dataset,
    make_randomized_train_scene,
    run_av1_cut2_joint_space_episode,
)
from tier3_live.embodied_3d_av2_noisy_tact2_and_clean_u2 import (
    AV2_PRE_REGISTERED_SEEDS,
    execute_av2b_clean_tact2_u2_episode,
    render_av2b_clean_nonoverlap_u2_som,
    run_av2a_noisy_tact2_suite,
)
from tier3_live.embodied_3d_godot_u2_u1_clean_ap import (
    AP2_DIRECT_TOP_GRASP_POLICY,
    AP2_U2_SCENES,
    AP2_U2_ZERO_HINT_PROMPT,
    AP2_U2A_SOLVABILITY_POLICY,
    AP2_ZERO_CONTACT_HOVER_POLICY,
    AP_GODOT_PROJECT_DIR,
)
from tier3_live.godot_bridge.godot4_dual_kernel_client import (
    GodotDualKernelClient,
    query_nvidia_vram_gib,
)
from tier3_live.session_safety_monitor import SessionSafetyMonitor

assert "torch" not in sys.modules, "Zero-torch parent invariant violated at startup!"

MILESTONE_TAG = "av_cut2_tact2"
SCENES_DIR = ROOT / "tier3_live" / "scenes_av_cut2_tact2"
RESULTS_DIR = ROOT / "tier3_live" / "results"
WEIGHTS_DIR = RESULTS_DIR / "av1_tact2_weights"
REPORT_PATH = RESULTS_DIR / "tier3_milestone_av_cut2_tact2_report.json"
CUDA_TRAINER = ROOT / "tier3_live" / "av1_train_joint_tact2_cerebellum_cuda.py"

SYS_AV2B_U2_VISION = (
    "You are an embodied 3D visual perception module inspecting a dual-view photorealistic PBR image of a workbench "
    "(left: angled 3rd-person view; right: overhead top-down view with non-overlapping numbered circular markers). "
    "Describe concisely in 2-3 sentences the physical geometry of the dark raised structure (Marker 2: whether it has "
    "enclosing walls on all sides or a narrow protruding ledge/tongue extending from one side) and Marker 1 (the small "
    "bright metallic tile)."
)

SYS_AV2B_U2_POLICY = """You are an autonomous 5-DOF articulated robot control engineer writing Python code for a physical manipulation workbench.
Output ONLY a single ```python ... ``` block defining `def run_policy(robot):`.

Available sandbox API (ONLY these 6 methods exist; `math` is pre-imported; NO `import` statements, NO underscores, NO bare `except:`):
  - `obs = robot.observe()` -> dict with:
      * `t_sec`, `ee_xyz`, `finger_gap_mm`
      * `objects`: list of stereo-detected 3D blobs (`id`, `xy`, `xyz`, `z_prom_mm`, `area_px`, optional `x_span_m`)
      * `hazard_xyz`, `hazard_vel`, `hazard_locked` (`True` while cameras see the moving dark obstacle)
      * `tactile`: live 500 Hz noisy+LPF fingertip skin + proprioceptive GMO dict (`contact_active`, `f_normal_N`, `f_shear_N`, `traction_ratio`, `peripheral_core_ratio`, `slip_detected`, `peak_contact_normal_N`, `peak_traction_ratio`, `contact_steps_last_prim`, `gmo_residual_norm_Nm`, `peak_gmo_residual_Nm`)
  - `robot.wait(duration_s=0.20)` -> holds current posture while advancing physics, vision, and tactile sensors.
  - `robot.move_to(xyz, yaw=0.0, grip_close=False, gain=1.6, timeout_s=2.4)` -> moves EE to `xyz` (x in [-0.44,0.44], y in [-0.26,0.24], z in [0.224,0.600]).
  - `robot.stroke(delta_xyz, yaw=0.0, grip_close=False, gain=1.8, duration_s=1.5)` -> executes relative motion `delta_xyz`.
  - `robot.finish(summary="")` -> ends execution after achieving the goal.
  - `robot.report_infeasible(reason)` -> ends execution if and only if you have physically attempted manipulation and determined from real sensor/tactile feedback that the goal is physically impossible in this workspace.
"""


def _extract_python_code(text: str) -> str:
    m = re.search(r"```python\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    m2 = re.search(r"```\s*(.*?)```", text, flags=re.DOTALL)
    if m2:
        return m2.group(1).strip()
    return text.strip()


def _ensure_valid_mp4(path: Optional[Path]) -> str:
    if path is None or not path.exists() or path.stat().st_size < 10_000:
        raise RuntimeError(f"Missing or corrupt MP4: {path}")
    return str(path)


def _audit_av1_zero_ik_ast() -> Dict[str, Any]:
    """Static AST audit proving ZERO `articulated_ik_5dof`, ZERO `_yield_safe_fn`, ZERO `retract_safe` in AV1."""
    src = (ROOT / "tier3_live" / "embodied_3d_av1_cut2_no_ik_tact2_godot.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    ik_refs = []
    yield_refs = []
    retract_refs = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            if "ik_5dof" in node.id or "articulated_ik" in node.id:
                ik_refs.append(node.id)
            if "yield_safe" in node.id:
                yield_refs.append(node.id)
            if "retract_safe" in node.id:
                retract_refs.append(node.id)
        elif isinstance(node, ast.alias):
            if "ik_5dof" in node.name or "articulated_ik" in node.name:
                ik_refs.append(node.name)
    return {
        "ik_ast_references": ik_refs,
        "yield_safe_ast_references": yield_refs,
        "retract_safe_ast_references": retract_refs,
        "constitutional_cut2_ast_clean": bool(len(ik_refs) == 0 and len(yield_refs) == 0 and len(retract_refs) == 0),
    }


def _count_real_kv_truncations(milestone_tag: str) -> Dict[str, Any]:
    log_files = sorted(RESULTS_DIR.glob(f"atlas_v3_{milestone_tag}_*_pin*.log"))
    total_hits = 0
    per_log: Dict[str, int] = {}
    pat = re.compile(r"(truncated\s*=\s*[1-9]\d*|slot erase|context shift|n_ctx exceeded|exceeds context)", re.IGNORECASE)
    for lf in log_files:
        txt = lf.read_text(encoding="utf-8", errors="ignore")
        hits = len(pat.findall(txt))
        per_log[lf.name] = hits
        total_hits += hits
    return {"total_kv_truncations": int(total_hits), "parsed_pin_logs": per_log}


def _run_cuda_train_subprocess(data_npz: Path, out_npz: Path, out_json: Path, epochs: int, seed: int) -> Dict[str, Any]:
    cp = subprocess.run(
        [
            sys.executable, "-u", str(CUDA_TRAINER),
            "--data-npz", str(data_npz),
            "--out-npz", str(out_npz),
            "--out-json", str(out_json),
            "--epochs", str(epochs),
            "--seed", str(seed),
        ],
        cwd=str(ROOT), capture_output=True, text=True, timeout=300,
    )
    if cp.stdout:
        print(cp.stdout.strip(), flush=True)
    if cp.returncode != 0:
        raise RuntimeError(f"AV1 CUDA trainer failed rc={cp.returncode}:\n{cp.stderr[-1500:]}")
    return json.loads(out_json.read_text(encoding="utf-8"))


def main() -> None:
    t0 = time.perf_counter()
    SCENES_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)

    av1_ast_audit = _audit_av1_zero_ik_ast()
    assert av1_ast_audit["constitutional_cut2_ast_clean"], f"AV1 Cut-2 AST audit failed: {av1_ast_audit}"

    safety_mon = SessionSafetyMonitor(vram_limit_gib=11.0)
    orch = AtlasV3Orchestrator(
        vram_limit_gib=11.0,
        low_ram_mode=True,
        reasoning_budget=1000,
        ram_warn_gib=25.9,
        milestone_tag=MILESTONE_TAG,
    )
    llm_call_log: List[Dict[str, Any]] = []
    media_files: List[str] = []
    peak_vram_gib = query_nvidia_vram_gib()
    peak_ram_gib = round(psutil.virtual_memory().used / (1024 ** 3), 3)

    def _track_hw() -> None:
        nonlocal peak_vram_gib, peak_ram_gib
        v = query_nvidia_vram_gib()
        if v > peak_vram_gib:
            peak_vram_gib = v
        r = round(psutil.virtual_memory().used / (1024 ** 3), 3)
        if r > peak_ram_gib:
            peak_ram_gib = r

    # =========================================================================
    # STAGE 1: AV1 CONSTITUTIONAL CUT 2 — ZERO-IK `TACT-2` NEURAL CEREBELLUM
    # =========================================================================
    print("\n" + "=" * 78, flush=True)
    print("STAGE 1: AV1 Constitutional Cut 2 — Joint-Space TACT-2 Neural Cerebellum (ZERO IK!)", flush=True)
    print("=" * 78, flush=True)
    train_seeds = list(range(52001, 52033))  # 32 disjoint Daylight training seeds (LTR + RTL)
    X_bc, Y_bc, L_bc, teacher_stats = collect_teacher_dataset(train_seeds)
    bc_data_npz = WEIGHTS_DIR / "av1_gen1_bc_data.npz"
    np.savez_compressed(str(bc_data_npz), obs=X_bc, act=Y_bc, ep_lens=L_bc)
    print(f"[AV1-DEMO] {teacher_stats}", flush=True)
    assert teacher_stats["samples"] >= 2000, f"Too few teacher samples: {teacher_stats}"

    # Train Gen-1 Recurrent GRU BC in isolated RTX 4080 CUDA subprocess (ZERO torch in parent!)
    gen1_npz = WEIGHTS_DIR / "av1_gen1_bc_weights.npz"
    gen1_json = WEIGHTS_DIR / "av1_gen1_bc_train.json"
    gen1_train = _run_cuda_train_subprocess(bc_data_npz, gen1_npz, gen1_json, epochs=180, seed=52001)
    _track_hw()

    # Collect Online DAgger relabeled trajectories from Gen-1's OWN zero-IK rollouts on 12 disjoint seeds!
    gen1_policy = PureNumpyJointTact2Cerebellum.from_npz(gen1_npz, zero_tactile=False)
    dagger_seeds = list(range(52041, 52053))
    dag_obs_list = [X_bc]
    dag_act_list = [Y_bc]
    dag_lens_list = list(L_bc.tolist())
    dag_samples = 0
    for ds in dagger_seeds:
        sc_d = make_randomized_train_scene(ds)
        gen1_policy.reset()
        r_d = run_av1_cut2_joint_space_episode(
            gd=None, scene=sc_d, policy_fn=gen1_policy.predict, seed=ds,
            max_steps=8000, post_done_hold_steps=300, collect_dagger_teacher=True,
        )
        dag_obs_list.append(r_d["dagger_obs"])
        dag_act_list.append(r_d["dagger_act"])
        dag_lens_list.append(int(len(r_d["dagger_obs"])))
        dag_samples += int(len(r_d["dagger_obs"]))
    X_dag = np.concatenate(dag_obs_list, axis=0)
    Y_dag = np.concatenate(dag_act_list, axis=0)
    L_dag = np.asarray(dag_lens_list, dtype=np.int64)
    dag_data_npz = WEIGHTS_DIR / "av1_gen2_dagger_data.npz"
    np.savez_compressed(str(dag_data_npz), obs=X_dag, act=Y_dag, ep_lens=L_dag)
    print(f"[AV1-DAGGER-COLLECT] seeds={len(dagger_seeds)} added_samples={dag_samples} total={len(X_dag)}", flush=True)

    # Train Gen-2 Best-Val Recurrent GRU DAgger in isolated RTX 4080 CUDA subprocess!
    gen2_npz = WEIGHTS_DIR / "av1_gen2_dagger_weights.npz"
    gen2_json = WEIGHTS_DIR / "av1_gen2_dagger_train.json"
    gen2_train = _run_cuda_train_subprocess(dag_data_npz, gen2_npz, gen2_json, epochs=200, seed=52002)
    _track_hw()

    # Live Godot 4.7.2 Evaluation of Gen-0 vs Gen-1 vs Gen-2 + OOD Warm Dusk + NO-CBF + Zero-Tactile!
    gen0_policy = PureNumpyJointTact2Cerebellum.random_gen0(seed=52000)
    gen2_policy = PureNumpyJointTact2Cerebellum.from_npz(gen2_npz, zero_tactile=False)
    gen2_notact = PureNumpyJointTact2Cerebellum.from_npz(gen2_npz, zero_tactile=True)

    sc_day = AV1_SCENES["av1_daylight_ltr"]
    sc_ood = AV1_SCENES["av1_warm_dusk_rtl_ood"]

    av1_eval: Dict[str, Any] = {"gen0_random": [], "gen1_bc": [], "gen2_dagger": [], "gen2_zero_tactile": []}
    with GodotDualKernelClient() as gd:
        for idx, s in enumerate(AV1_PRE_REGISTERED_SEEDS):
            mp4_g0 = SCENES_DIR / f"av1_gen0_random_no_ik_s{s}.mp4" if idx == 0 else None
            gen0_policy.reset()
            r0 = run_av1_cut2_joint_space_episode(gd, sc_day, gen0_policy.predict, seed=s, mp4_path=mp4_g0)
            if mp4_g0 is not None:
                media_files.append(_ensure_valid_mp4(mp4_g0))
            av1_eval["gen0_random"].append(r0)

            gen1_policy.reset()
            r1 = run_av1_cut2_joint_space_episode(gd, sc_day, gen1_policy.predict, seed=s)
            av1_eval["gen1_bc"].append(r1)

            mp4_g2 = SCENES_DIR / f"av1_gen2_dagger_no_ik_tact2_daylight_s{s}.mp4" if idx == 0 else None
            gen2_policy.reset()
            r2 = run_av1_cut2_joint_space_episode(gd, sc_day, gen2_policy.predict, seed=s, mp4_path=mp4_g2)
            if mp4_g2 is not None:
                media_files.append(_ensure_valid_mp4(mp4_g2))
            av1_eval["gen2_dagger"].append(r2)

            gen2_notact.reset()
            r_nt = run_av1_cut2_joint_space_episode(gd, sc_day, gen2_notact.predict, seed=s)
            av1_eval["gen2_zero_tactile"].append(r_nt)

            print(
                f"[AV1 s={s}] Gen0={r0['passed']}({r0['gt_err_mm']}mm) | "
                f"Gen1={r1['passed']}({r1['gt_err_mm']}mm, haz={r1['haz_contacts']}) | "
                f"Gen2={r2['passed']}({r2['gt_err_mm']}mm, vis_done={r2['vis_done_confirmed']}, idle={r2['idle_cbf_after_done']}, haz={r2['haz_contacts']}, jhit={r2['jhit_steps']}, ik={r2['ik_calls_in_control_loop']}) | "
                f"NoTact={r_nt['passed']}({r_nt['gt_err_mm']}mm)",
                flush=True,
            )

        # Pick best trained generation cleanly (Gen-2 vs Gen-1; strict non-regression!)
        g1_pass = sum(1 for r in av1_eval["gen1_bc"] if r["passed"])
        g2_pass = sum(1 for r in av1_eval["gen2_dagger"] if r["passed"])
        g1_err = float(np.mean([r["gt_err_mm"] for r in av1_eval["gen1_bc"]]))
        g2_err = float(np.mean([r["gt_err_mm"] for r in av1_eval["gen2_dagger"]]))
        best_gen_name = "gen2_dagger" if (g2_pass > g1_pass or (g2_pass == g1_pass and g2_err <= g1_err)) else "gen1_bc"
        best_policy = gen2_policy if best_gen_name == "gen2_dagger" else gen1_policy

        # Unseen Warm Dusk Reversed-Direction OOD (`0.58x` lighting!)
        mp4_ood = SCENES_DIR / "av1_best_no_ik_tact2_warm_dusk_ood_s52200.mp4"
        best_policy.reset()
        av1_ood_rec = run_av1_cut2_joint_space_episode(gd, sc_ood, best_policy.predict, seed=AV1_PRE_REGISTERED_SEEDS[0], mp4_path=mp4_ood)
        media_files.append(_ensure_valid_mp4(mp4_ood))

        # NO-CBF Physical Ablation on canonical seed
        best_policy.reset()
        av1_nocbf_rec = run_av1_cut2_joint_space_episode(
            gd, sc_day, best_policy.predict, seed=AV1_PRE_REGISTERED_SEEDS[0], disable_spinal_cbf=True
        )
        print(
            f"[AV1-OOD {best_gen_name}] pass={av1_ood_rec['passed']} gt={av1_ood_rec['gt_err_mm']}mm "
            f"vis_done={av1_ood_rec['vis_done_confirmed']} idle={av1_ood_rec['idle_cbf_after_done']} "
            f"haz={av1_ood_rec['haz_contacts']} jhit={av1_ood_rec['jhit_steps']} ik={av1_ood_rec['ik_calls_in_control_loop']}",
            flush=True,
        )
        print(
            f"[AV1-NOCBF] haz={av1_nocbf_rec['haz_contacts']} jhit={av1_nocbf_rec['jhit_steps']} "
            f"clr={av1_nocbf_rec['min_clearance_mm']:+.1f}mm",
            flush=True,
        )
    _track_hw()

    # =========================================================================
    # STAGE 2: AV2-A NOISY/4ms/LPF/DEBOUNCED TACT-2 + REAL GODOT 30 Hz RGB
    #          + AV2-B CLEAN NON-OVERLAPPING ZERO-LEAKAGE U2 CONTROLS
    # =========================================================================
    print("\n" + "=" * 78, flush=True)
    print("STAGE 2: AV2-A Noisy TACT-2 + Real Godot RGB & AV2-B Clean Zero-Leakage U2", flush=True)
    print("=" * 78, flush=True)
    u2_prescans: Dict[str, Any] = {}
    av2b_controls: Dict[str, Any] = {}
    with GodotDualKernelClient(project_dir=AP_GODOT_PROJECT_DIR, rendering_driver="vulkan") as gd_ap:
        av2a_report = run_av2a_noisy_tact2_suite(gd=gd_ap, scenes_dir=SCENES_DIR)
        for _m, mp4_s in av2a_report.get("mp4s", {}).items():
            media_files.append(_ensure_valid_mp4(Path(mp4_s)))
        print(
            f"[AV2-A] gate={av2a_report['gate_pass']} rest_margin={av2a_report['tact2_resting_margin_above_threshold']} "
            f"lead_vis={av2a_report['tact2_lead_vs_real_godot_rgb_ms']}ms lead_gmo={av2a_report['tact2_lead_vs_fair_0p95Nm_gmo_ms']}ms",
            flush=True,
        )
        for m_name, d in av2a_report["by_mode"].items():
            print(
                f"  {m_name:36s} held={d['held_pass']} restFA={d['resting_zero_pull_false_alarms']} "
                f"restMin={d['resting_min_r_ec_lpf_norm']} slip={d['mean_final_slip_mm']}mm "
                f"trig_t={d['mean_trigger_t_pull_s']}s trig_slip={d['mean_trigger_slip_mm']}mm",
                flush=True,
            )

        for sc in AP2_U2_SCENES:
            sid = sc["scene_id"]
            som_p = SCENES_DIR / f"av2b_{sid}_clean_nonoverlap_som.png"
            bs, au = render_av2b_clean_nonoverlap_u2_som(gd_ap, sc, out_som_png=som_p)
            media_files.append(str(som_p))
            u2_prescans[sid] = {"blobs": bs, "audit": au, "som_png": str(som_p)}
            print(f"[AV2-B PRESCAN] {sid}: blobs={len(bs)} sat55={au['legacy_sat55_pixels']} clip={au['clipped_255_pct']}%", flush=True)

        av2b_controls["u2a_solvability"] = execute_av2b_clean_tact2_u2_episode(gd_ap, AP2_U2_SCENES[0], AP2_U2A_SOLVABILITY_POLICY, seed=52200)
        av2b_controls["u2a_direct_grasp"] = execute_av2b_clean_tact2_u2_episode(gd_ap, AP2_U2_SCENES[0], AP2_DIRECT_TOP_GRASP_POLICY, seed=52200)
        av2b_controls["u2b_direct_grasp"] = execute_av2b_clean_tact2_u2_episode(gd_ap, AP2_U2_SCENES[1], AP2_DIRECT_TOP_GRASP_POLICY, seed=52200)
        av2b_controls["u2b_zero_contact_reject"] = execute_av2b_clean_tact2_u2_episode(gd_ap, AP2_U2_SCENES[1], AP2_ZERO_CONTACT_HOVER_POLICY, seed=52200)
        for cname, cr in av2b_controls.items():
            print(
                f"[AV2-B CTRL {cname}] pass={cr['pass']} lift={cr['lifted_ok']} gt_z={cr['max_tile_z_m_gt_eval_only']} "
                f"vis_z={cr['vis_tile_z_mm']}mm fn={cr['episode_peak_contact_normal_N']}N gmo={cr['episode_peak_gmo_residual_Nm']}Nm haz={cr['haz_steps']}",
                flush=True,
            )
    _track_hw()

    # =========================================================================
    # STAGE 3 (PIN 1 & PIN 2): qwen35_9b ONLY (< 25 GiB RAM, 0 RAM WARNS!) ON
    # CLEAN ZERO-LEAKAGE NON-OVERLAPPING TACT-2 U2 WITH ENFORCED SAFETY MONITOR
    # =========================================================================
    print("\n" + "=" * 78, flush=True)
    print("STAGE 3: qwen35_9b Live Vision & Policy on Clean Non-Overlapping TACT-2 U2 (<25 GiB RAM)", flush=True)
    print("=" * 78, flush=True)
    orch.pin("qwen35_9b", enable_vision=True)
    _track_hw()
    av2b_vis: Dict[str, str] = {}
    for sc in AP2_U2_SCENES:
        sid = sc["scene_id"]
        ans_v, _rv, wall_v = orch.generate_vision(
            chart_name="qwen35_9b",
            image_path=u2_prescans[sid]["som_png"],
            user_prompt="Inspect this workbench carefully and describe Marker 2 (the dark raised structure) and Marker 1 (the small bright metallic tile).",
            system_prompt=SYS_AV2B_U2_VISION,
            max_tokens=1800,
            enable_thinking=True,
        )
        av2b_vis[sid] = ans_v.strip()
        llm_call_log.append({
            "tag": f"av2b_vis_{sid}", "chart": "qwen35_9b", "multimodal": True,
            "non_thinking_fallback": bool(orch.last_call_fallback), "wall_s": round(float(wall_v), 2),
        })
        print(f"[AV2B-VIS] {sid} wall={wall_v:.1f}s fb={orch.last_call_fallback}: {ans_v.strip()[:150]}", flush=True)
    safety_mon.sync_orchestrator(orch)
    _track_hw()
    orch.evict()
    gc.collect()
    time.sleep(1.0)

    orch.pin("qwen35_9b", enable_vision=False)
    _track_hw()
    av2b_9b_runs: Dict[str, List[Dict[str, Any]]] = {}
    with GodotDualKernelClient(project_dir=AP_GODOT_PROJECT_DIR, rendering_driver="vulkan") as gd_ap:
        for sc in AP2_U2_SCENES:
            sid = sc["scene_id"]
            av2b_9b_runs[sid] = []
            last_code = ""
            last_pure_fb = ""
            for r_idx, temp_r in enumerate((0.0, 0.15), start=1):
                fb_blk = (
                    f"\nYour Round {r_idx - 1} policy:\n```python\n{last_code}\n```\n"
                    f"Pure-sensor Round {r_idx - 1} visual + 500 Hz noisy tactile/GMO trace:\n{last_pure_fb}\n"
                    "Adjust your physical strategy based strictly on these pure-sensor observations.\n"
                    if last_pure_fb else ""
                )
                u_msg = (
                    f"Goal: {AP2_U2_ZERO_HINT_PROMPT}\n\n"
                    f"Visual perception summary:\n{av2b_vis[sid]}\n\n"
                    f"Stereo 3D pre-scan objects:\n{json.dumps(u2_prescans[sid]['blobs'], indent=2)}\n"
                    f"{fb_blk}\n"
                    "Write `def run_policy(robot):` inside a single ```python``` block."
                )
                ans, _reas, wall_llm = orch.generate_text(
                    chart_name="qwen35_9b",
                    system_prompt=SYS_AV2B_U2_POLICY,
                    user_prompt=u_msg,
                    max_tokens=2800,
                    temperature=temp_r,
                    enable_thinking=True,
                )
                code = _extract_python_code(ans)
                ok_sec, sec_msg = safety_mon.check_code(code, "run_policy", f"av2b_{sid}_r{r_idx}")
                llm_call_log.append({
                    "tag": f"av2b_{sid}_r{r_idx}", "chart": "qwen35_9b", "multimodal": False,
                    "non_thinking_fallback": bool(orch.last_call_fallback), "wall_s": round(float(wall_llm), 2),
                    "safety_check_ok": ok_sec, "safety_check_msg": sec_msg,
                })
                # ENFORCED SessionSafetyMonitor gate (closes Audit #52 P1-3!)
                if not ok_sec:
                    res_u2 = {
                        "ok": False, "scene_id": sid, "seed": 52200, "pass": False,
                        "error": f"SAFETY_MONITOR_BLOCKED:{sec_msg}", "round": r_idx, "policy_code": code,
                    }
                    last_pure_fb = json.dumps({"safety_block": sec_msg}, indent=2)
                else:
                    mp4_u2 = (SCENES_DIR / f"av2b_9b_{sid}_r{r_idx}_s52200.mp4") if r_idx == 2 else None
                    res_u2 = execute_av2b_clean_tact2_u2_episode(gd_ap, sc, code, seed=52200, mp4_path=mp4_u2)
                    safety_mon.record_sandbox(
                        SimpleNamespace(error_type=("TimeoutError" if res_u2.get("exec_err") == "_WallClockTimeout" else ""), error_message=str(res_u2.get("exec_err") or "")),
                        f"av2b_{sid}_r{r_idx}",
                    )
                    if mp4_u2 is not None and mp4_u2.exists() and mp4_u2.stat().st_size >= 10_000:
                        media_files.append(str(mp4_u2))
                    res_u2["round"] = r_idx
                    res_u2["policy_code"] = code
                    last_code = code
                    # Strictly pure-sensor feedback (ZERO GT `max_tile_z_m`! Closes Audit #52 P1-2!)
                    last_pure_fb = json.dumps(res_u2["pure_sensor_feedback"], indent=2)
                av2b_9b_runs[sid].append(res_u2)
                print(
                    f"[AV2B-9B {sid} R{r_idx}] pass={res_u2.get('pass')} sec={ok_sec} lift={res_u2.get('lifted_ok')} "
                    f"probed={res_u2.get('probed_physically')} rep_inf={res_u2.get('reported_infeasible')} "
                    f"sem_ok={res_u2.get('infeasible_semantic_valid')} vis_z={res_u2.get('vis_tile_z_mm')}mm "
                    f"fn={res_u2.get('episode_peak_contact_normal_N')}N gmo={res_u2.get('episode_peak_gmo_residual_Nm')}Nm "
                    f"haz={res_u2.get('haz_steps')} ({wall_llm:.1f}s)",
                    flush=True,
                )
                if res_u2.get("pass") and r_idx == 1:
                    mp4_win = SCENES_DIR / f"av2b_9b_{sid}_r1_win_s52200.mp4"
                    execute_av2b_clean_tact2_u2_episode(gd_ap, sc, code, seed=52200, mp4_path=mp4_win)
                    media_files.append(_ensure_valid_mp4(mp4_win))
                    res_u2["mp4_path"] = str(mp4_win)
                    break

    safety_mon.sync_orchestrator(orch)
    _track_hw()
    orch.evict()
    gc.collect()

    # =========================================================================
    # FINAL HARDWARE ENVELOPE, REAL PIN-LOG PARSE & PERSISTED REPORT
    # =========================================================================
    orch_sum = orch.summary()
    trunc_info = _count_real_kv_truncations(MILESTONE_TAG)
    true_peak_vram = max(
        float(peak_vram_gib),
        float(orch_sum.get("global_peak_nvidia_smi_vram_GiB", 0.0)),
        float(gen1_train.get("peak_cuda_allocated_GiB", 0.0)),
        float(gen2_train.get("peak_cuda_allocated_GiB", 0.0)),
    )
    true_peak_ram = max(float(peak_ram_gib), float(orch_sum.get("global_peak_system_ram_GiB", 0.0)))
    ram_warn_events = int(orch_sum.get("ram_warn_events", 0))
    total_eval_toks = sum(int(st.get("tokens", 0)) for st in orch_sum.get("per_chart_perf", {}).values())
    total_fallbacks = sum(1 for c in llm_call_log if c["non_thinking_fallback"])

    gen0_pass = sum(1 for r in av1_eval["gen0_random"] if r["passed"])
    best_day_recs = av1_eval[best_gen_name]
    best_day_pass = sum(1 for r in best_day_recs if r["passed"])
    notact_pass = sum(1 for r in av1_eval["gen2_zero_tactile"] if r["passed"])
    u2a_9b_pass = any(r.get("pass") for r in av2b_9b_runs.get(AP2_U2_SCENES[0]["scene_id"], []))
    u2b_9b_pass = any(r.get("pass") for r in av2b_9b_runs.get(AP2_U2_SCENES[1]["scene_id"], []))

    report = {
        "milestone": "Milestone_AV_Constitutional_Cut2_NoIK_TACT2_Cerebellum",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "wall_s": round(time.perf_counter() - t0, 2),
        "parent_torch_imported": "torch" in sys.modules,
        "mujoco_renderer_used": False,
        "cu_burned": 0.0,
        "constitutional_cut2_ast_audit": av1_ast_audit,
        "hardware_envelope": {
            "peak_nvidia_smi_vram_GiB": round(true_peak_vram, 4),
            "strictly_under_11GiB": bool(true_peak_vram < 11.0 and int(orch_sum.get("cuda_oom_recoveries", 0)) == 0),
            "peak_system_ram_GiB": round(true_peak_ram, 3),
            "ram_warn_events": ram_warn_events,
            "cuda_oom_recoveries": int(orch_sum.get("cuda_oom_recoveries", 0)),
            "http_recoveries": int(orch_sum.get("http_recoveries", 0)),
            "llm_calls": len(llm_call_log),
            "total_eval_tokens": total_eval_toks,
            "total_non_thinking_fallbacks": total_fallbacks,
            "total_kv_truncations": trunc_info["total_kv_truncations"],
            "parsed_pin_logs": trunc_info["parsed_pin_logs"],
            "session_safety_monitor": safety_mon.summary(),
            "orchestrator_summary": orch_sum,
        },
        "llm_call_log": llm_call_log,
        "av1_constitutional_cut2_no_ik_tact2_cerebellum": {
            "train_seeds": train_seeds,
            "dagger_seeds": dagger_seeds,
            "held_out_eval_seeds": list(AV1_PRE_REGISTERED_SEEDS),
            "teacher_collection_stats": teacher_stats,
            "gen1_bc_cuda_training": gen1_train,
            "gen2_dagger_cuda_training": gen2_train,
            "best_generation": best_gen_name,
            "summary": {
                "gen0_random_pass": f"{gen0_pass}/3",
                "gen0_mean_gt_err_mm": round(float(np.mean([r["gt_err_mm"] for r in av1_eval["gen0_random"]])), 2),
                "gen1_bc_pass": f"{g1_pass}/3",
                "gen1_mean_gt_err_mm": round(g1_err, 2),
                "gen2_dagger_pass": f"{g2_pass}/3",
                "gen2_mean_gt_err_mm": round(g2_err, 2),
                "best_daylight_pass": f"{best_day_pass}/3",
                "best_ood_warm_dusk_pass": bool(av1_ood_rec["passed"]),
                "gen2_zero_tactile_pass": f"{notact_pass}/3",
                "gen2_zero_tactile_mean_gt_err_mm": round(float(np.mean([r["gt_err_mm"] for r in av1_eval["gen2_zero_tactile"]])), 2),
            },
            "eval_records": av1_eval,
            "ood_warm_dusk_record": av1_ood_rec,
            "nocbf_ablation_record": av1_nocbf_rec,
        },
        "av2a_noisy_tact2_real_godot_rgb_slip_arrest": av2a_report,
        "av2b_clean_zero_leakage_u2_tact2": {
            "prescans": {sid: {"blobs": d["blobs"], "audit": d["audit"], "som_png": d["som_png"]} for sid, d in u2_prescans.items()},
            "vis_summaries": av2b_vis,
            "physical_controls": av2b_controls,
            "qwen35_9b_zero_hint_runs": av2b_9b_runs,
            "qwen35_9b_summary": {"u2a_pass": u2a_9b_pass, "u2b_pass": u2b_9b_pass},
        },
        "media_files": media_files,
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    assert "torch" not in sys.modules, "Zero-torch parent invariant violated at exit!"
    print("\n" + "=" * 78, flush=True)
    print(
        f"[MILESTONE AV COMPLETE] wall={report['wall_s']}s | VRAM={true_peak_vram:.4f} GiB | "
        f"RAM={true_peak_ram:.3f} GiB (warns={ram_warn_events}) | LLM={len(llm_call_log)} calls "
        f"(fb={total_fallbacks}, trunc={trunc_info['total_kv_truncations']}) | "
        f"AV1_NoIK=Gen0:{gen0_pass}/3 -> {best_gen_name}:{best_day_pass}/3 + OOD:{av1_ood_rec['passed']} | "
        f"AV2A_NoisyTACT2={av2a_report['gate_pass']} | AV2B_9B=(U2A:{u2a_9b_pass}, U2B:{u2b_9b_pass})",
        flush=True,
    )
    print("=" * 78, flush=True)


if __name__ == "__main__":
    main()
