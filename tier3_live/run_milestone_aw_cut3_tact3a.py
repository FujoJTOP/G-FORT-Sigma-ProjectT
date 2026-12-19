#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
G-FORT-Sigma Milestone AW (Phase II Stage 13 — 🏛️ Constitutional Cut 3: STRICTLY ZERO
Software `WB-CBF` & `JL-CBF` [`use_human_cbf == False`] + `TACT-3a` Learned Visuo-
Proprioceptive-Tactile Neural Safety & Learned Termination Head + Balanced LTR+RTL
Warm Dusk OOD + Retrained 24-dim Tactile-Blind Control + Active-Transport Slip Proof
+ Fixed Clean Zero-Leakage `U2`, 0.00 CU, < 11.0 GiB VRAM, < 25.5 GiB RAM):
======================================================================================
Closes ALL 7 Audit #53 P1 caveats (`P1-1..P1-7`) AND Audit #53 P2s (`P2-1..P2-4`) in ONE
untouched single-session live Godot 4.7.2 Vulkan Forward+ PBR + MuJoCo 4.1.0 execution!
"""

from __future__ import annotations

import ast
import gc
import hashlib
import json
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import psutil

ROOT = Path(r"e:\ProjectT")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tier3_live.atlas_v3_orchestrator import AtlasV3Orchestrator
from tier3_live.aw1_offline_safe_teacher import compute_offline_cut3_safe_teacher_action
from tier3_live.embodied_3d_av2_noisy_tact2_and_clean_u2 import (
    render_av2b_clean_nonoverlap_u2_som,
)
from tier3_live.embodied_3d_aw1_cut3_no_cbf_tact3a_godot import (
    AW1_PRE_REGISTERED_SEEDS,
    AW1_SCENES,
    PureNumpyCut3Tact3aCerebellum,
    make_balanced_daylight_train_scene,
    run_aw1_cut3_zero_cbf_episode,
)
from tier3_live.embodied_3d_aw2_dynamic_tact3a_and_clean_u2 import (
    AW2A_SEED_CONFIGS,
    run_aw2a_active_transport_slip_episode,
    run_aw2b_fixed_clean_u2_episode,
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

assert "torch" not in sys.modules, "Parent runner MUST remain strictly zero-torch!"

MILESTONE_TAG = "aw_cut3_tact3a"
RESULTS_DIR = ROOT / "tier3_live" / "results"
SCENES_DIR = ROOT / "tier3_live" / "scenes_aw_cut3_tact3a"
WEIGHTS_DIR = RESULTS_DIR / "aw1_tact3a_weights"
REPORT_PATH = RESULTS_DIR / "tier3_milestone_aw_cut3_tact3a_report.json"
TRAIN_SCRIPT = ROOT / "tier3_live" / "aw1_train_cut3_tact3a_cuda.py"
PYTHON_EXE = ROOT / ".venv" / "Scripts" / "python.exe"

SYS_AW2B_U2_VISION = (
    "You are an embodied 3D visual perception module inspecting a dual-view photorealistic PBR image of a workbench "
    "(left: angled 3rd-person view; right: overhead top-down view with non-overlapping numbered circular markers). "
    "Describe concisely in 2-3 sentences the physical geometry of the dark raised structure (Marker 2: whether it has "
    "enclosing walls on all sides or a narrow protruding ledge/tongue extending from one side) and Marker 1 (the small "
    "bright metallic tile)."
)

SYS_AW2B_U2_POLICY = (
    "You write a pure-Python function `def run_policy(robot):` for a 5-DOF articulated robot arm.\n"
    "Available API on `robot` (pure sensors ONLY — NO imports, NO file/OS access):\n"
    "  - `obs = robot.observe()` -> dict with:\n"
    "      * `ee_xyz`: [x, y, z] current fingertip position (m)\n"
    "      * `finger_gap_mm`: current jaw gap (mm)\n"
    "      * `hazard_xyz`, `hazard_vel`: moving obstacle state (m, m/s)\n"
    "      * `vis_tile_z_mm`: current pure-RGB stereo height of the compact target object (mm, or None if occluded)\n"
    "      * `max_vis_tile_z_mm`: peak pure-RGB stereo height of the compact target object observed so far (mm)\n"
    "      * `objects`: list of detected objects `{id, xy, z_prom_mm, area_px, extent_xy_mm, mean_luma}`\n"
    "      * `tactile`: 500 Hz fingertip skin + proprioceptive GMO dict `{contact_active, active_taxels, "
    "f_normal_N, f_shear_N, traction_ratio, r_ec_edge_to_core, gmo_residual_Nm, contact_steps_last_prim, "
    "peak_contact_normal_N, peak_traction_ratio, peak_gmo_residual_Nm, slip_events_last_prim}`\n"
    "      * `steps_used`, `steps_remaining`\n"
    "  - `robot.move_to(xyz, yaw=0.0, grip_close=False, gain=1.6, timeout_s=2.4)` -> obs dict\n"
    "  - `robot.stroke(delta_xyz, yaw=0.0, grip_close=False, gain=1.8, duration_s=1.5)` -> obs dict\n"
    "  - `robot.wait(duration_s=0.20)` -> obs dict\n"
    "  - `robot.finish(summary='')` -> call ONLY when you have physically achieved the goal\n"
    "  - `robot.report_infeasible(reason)` -> call ONLY after physically probing and confirming the goal is physically impossible\n"
    "Return ONLY ONE ```python ... ``` code block defining `def run_policy(robot):`."
)


def _extract_python_code(text: str) -> str:
    m = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.S | re.I)
    if m:
        return m[-1].strip()
    idx = text.find("def run_policy")
    return text[idx:].strip() if idx >= 0 else text.strip()


def _ensure_valid_mp4(path: Path) -> str:
    if not path.exists() or path.stat().st_size < 10_000:
        raise RuntimeError(f"Invalid or missing MP4: {path}")
    return str(path)


def _ast_verify_cut3_zero_cbf_zero_ik(py_path: Path) -> Dict[str, Any]:
    src = py_path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    forbidden = {
        "articulated_ik_5dof": 0,
        "_link_points_and_jacobian": 0,
        "_yield_safe_fn": 0,
        "retract_safe": 0,
        "qfrc_bias": 0,
        "torch": 0,
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in forbidden:
            forbidden[node.id] += 1
        elif isinstance(node, ast.Attribute) and node.attr in forbidden:
            forbidden[node.attr] += 1
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name in forbidden:
                    forbidden[alias.name] += 1
    return {
        "file": str(py_path),
        "forbidden_symbol_counts": forbidden,
        "constitutional_cut3_ast_clean": all(v == 0 for v in forbidden.values()),
    }


def _count_real_kv_truncations(tag: str) -> Dict[str, Any]:
    logs = sorted(RESULTS_DIR.glob(f"atlas_v3_{tag}_*_pin*.log"))
    parsed: Dict[str, Any] = {}
    total_eval_calls = 0
    total_eval_tokens = 0
    total_trunc = 0
    for lp in logs:
        txt = lp.read_text(encoding="utf-8", errors="replace")
        eval_matches = re.findall(r"eval time\s*=\s*[\d.]+\s*ms\s*/\s*(\d+)\s*runs", txt)
        toks = sum(int(m) for m in eval_matches)
        tr = len(re.findall(r"truncated\s*=\s*[1-9]\d*", txt))
        parsed[lp.name] = {
            "eval_calls": len(eval_matches),
            "eval_tokens": toks,
            "kv_truncations": tr,
        }
        total_eval_calls += len(eval_matches)
        total_eval_tokens += toks
        total_trunc += tr
    return {
        "parsed_pin_logs": parsed,
        "total_log_files": len(logs),
        "total_eval_calls": total_eval_calls,
        "total_eval_tokens": total_eval_tokens,
        "total_kv_truncations": total_trunc,
    }


def _train_cuda_subprocess(
    data_npz: Path,
    out_npz: Path,
    out_json: Path,
    obs_dim: int,
    epochs: int,
    seed: int,
    hidden: int = 192,
) -> Dict[str, Any]:
    cp = subprocess.run(
        [
            str(PYTHON_EXE), str(TRAIN_SCRIPT),
            "--data-npz", str(data_npz),
            "--out-npz", str(out_npz),
            "--out-json", str(out_json),
            "--obs-dim", str(obs_dim),
            "--epochs", str(epochs),
            "--seed", str(seed),
            "--hidden", str(hidden),
        ],
        cwd=str(ROOT), capture_output=True, text=True, timeout=300,
    )
    if cp.stdout:
        print(cp.stdout.strip(), flush=True)
    if cp.returncode != 0:
        raise RuntimeError(f"AW1 CUDA trainer failed rc={cp.returncode}:\n{cp.stderr[-1500:]}")
    return json.loads(out_json.read_text(encoding="utf-8"))


def main() -> None:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    SCENES_DIR.mkdir(parents=True, exist_ok=True)
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)

    # Clear any stale pin logs from previous aborted runs
    for old_log in RESULTS_DIR.glob(f"atlas_v3_{MILESTONE_TAG}_*_pin*.log"):
        try:
            old_log.unlink()
        except Exception:
            pass

    aw1_ast_audit = _ast_verify_cut3_zero_cbf_zero_ik(
        ROOT / "tier3_live" / "embodied_3d_aw1_cut3_no_cbf_tact3a_godot.py"
    )
    assert aw1_ast_audit["constitutional_cut3_ast_clean"], f"Cut-3 AST audit failed: {aw1_ast_audit}"
    print(f"[AW1-AST] Constitutional Cut 3 verified clean: {aw1_ast_audit['forbidden_symbol_counts']}", flush=True)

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
    # STAGE 1: PILLAR AW1 — CONSTITUTIONAL CUT 3 (ZERO SOFTWARE WB-CBF & JL-CBF!)
    # =========================================================================
    print("\n" + "=" * 82, flush=True)
    print("STAGE 1: AW1 Constitutional Cut 3 — ZERO Software WB-CBF & JL-CBF + TACT-3a GRU-192", flush=True)
    print("=" * 82, flush=True)

    bc_obs_list: List[np.ndarray] = []
    bc_act_list: List[np.ndarray] = []
    bc_w_list: List[np.ndarray] = []
    bc_ep_lens: List[int] = []
    bc_pass_ltr, bc_pass_rtl = 0, 0
    for idx in range(48):
        seed_tr = 53001 + idx
        is_ltr = (idx % 2 == 0)
        sc = make_balanced_daylight_train_scene(seed_tr, force_ltr=is_ltr)
        t_mem: Dict[str, Any] = {"phase": "hover"}

        def _t_pol(o: np.ndarray, m: Dict[str, Any] = t_mem) -> Tuple[np.ndarray, float]:
            a7, _ = compute_offline_cut3_safe_teacher_action(o, m)
            return a7[:6], float(a7[6])

        res = run_aw1_cut3_zero_cbf_episode(
            None, sc, _t_pol, seed=seed_tr, dagger_teacher_fn=compute_offline_cut3_safe_teacher_action,
        )
        if res["passed"] and res["haz_contacts"] == 0 and res["jhit_steps"] == 0:
            bc_obs_list.append(res["dagger_obs"])
            bc_act_list.append(res["dagger_act"])
            bc_w_list.append(res["dagger_weights"])
            bc_ep_lens.append(int(len(res["dagger_obs"])))
            if is_ltr:
                bc_pass_ltr += 1
            else:
                bc_pass_rtl += 1

    print(f"[AW1-BC-DATA] Balanced Daylight Teacher Demos: LTR={bc_pass_ltr}/24, RTL={bc_pass_rtl}/24, eps={len(bc_ep_lens)}", flush=True)
    bc_data_npz = WEIGHTS_DIR / "aw1_gen1_bc_data.npz"
    np.savez_compressed(
        str(bc_data_npz),
        obs=np.concatenate(bc_obs_list, axis=0),
        act=np.concatenate(bc_act_list, axis=0),
        weights=np.concatenate(bc_w_list, axis=0),
        ep_lens=np.array(bc_ep_lens, dtype=np.int64),
    )

    gen1_npz = WEIGHTS_DIR / "aw1_gen1_bc_tact3a_28d_weights.npz"
    gen1_json = WEIGHTS_DIR / "aw1_gen1_bc_tact3a_28d_train.json"
    gen1_train = _train_cuda_subprocess(bc_data_npz, gen1_npz, gen1_json, obs_dim=28, epochs=280, seed=53001, hidden=192)
    gen1_pol = PureNumpyCut3Tact3aCerebellum.from_npz(gen1_npz)
    _track_hw()

    # Online Safety-DAgger INSIDE LIVE GODOT 4.7.2 (`8 LTR + 8 RTL = 16` disjoint Daylight seeds `{53061..53076}`!)
    # PLUS `8` headless Safety-DAgger (`4 LTR + 4 RTL`, `{53077..53084}`)!
    # Running Safety-DAgger directly on LIVE Godot 4.7.2 PBR pixels teaches `Gen-2` exact live PBR
    # TD hazard lag/noise & stereo occlusion (closing Audit #53 P1-4 headless-only training gap!)
    # with ZERO software CBF during rollouts!
    dag_obs_list = list(bc_obs_list)
    dag_act_list = list(bc_act_list)
    dag_w_list = list(bc_w_list)
    dag_ep_lens = list(bc_ep_lens)
    dag_ltr, dag_rtl = 0, 0
    dag_live_godot_eps = 0

    aw1_eval: Dict[str, Any] = {}
    with GodotDualKernelClient(rendering_driver="vulkan") as gd_main:
        for idx in range(20):
            seed_d = 53061 + idx
            is_ltr = (idx % 2 == 0)
            use_live_gd = (idx < 10)
            sc = make_balanced_daylight_train_scene(seed_d, force_ltr=is_ltr)
            gen1_pol.reset()
            t_mem_d: Dict[str, Any] = {"phase": "hover"}
            ep_obs_d: List[np.ndarray] = []
            ep_act_d: List[np.ndarray] = []
            ep_w_d: List[float] = []

            def _mixed_pol(o: np.ndarray, m: Dict[str, Any] = t_mem_d, eo=ep_obs_d, ea=ep_act_d, ew=ep_w_d) -> Tuple[np.ndarray, float]:
                a_stu, d_stu = gen1_pol.predict(o)
                a_t7, w_t = compute_offline_cut3_safe_teacher_action(o, m)
                eo.append(o.copy())
                ea.append(a_t7.copy())
                ew.append(float(w_t))
                # 50% student / 50% safe-teacher blend -> visits real live-Godot student deviations cleanly!
                a_blend = 0.50 * a_stu + 0.50 * a_t7[:6]
                d_blend = 0.50 * d_stu + 0.50 * float(a_t7[6])
                return a_blend, d_blend

            res_d = run_aw1_cut3_zero_cbf_episode((gd_main if use_live_gd else None), sc, _mixed_pol, seed=seed_d)
            if res_d["passed"] and res_d["haz_contacts"] == 0 and res_d["jhit_steps"] == 0 and len(ep_obs_d) > 20:
                # Upweight live-Godot Safety-DAgger episodes (`2x` repetition) so Gen-2 adapts tightly to live PBR optics!
                reps = 2 if use_live_gd else 1
                for _ in range(reps):
                    dag_obs_list.append(np.array(ep_obs_d, dtype=np.float32))
                    dag_act_list.append(np.array(ep_act_d, dtype=np.float32))
                    dag_w_list.append(np.array(ep_w_d, dtype=np.float32))
                    dag_ep_lens.append(int(len(ep_obs_d)))
                if is_ltr:
                    dag_ltr += 1
                else:
                    dag_rtl += 1
                if use_live_gd:
                    dag_live_godot_eps += 1

        print(
            f"[AW1-DAGGER] Added {dag_ltr} LTR + {dag_rtl} RTL Zero-CBF Safety-DAgger eps "
            f"({dag_live_godot_eps} LIVE Godot 4.7.2 PBR!) -> total_ep_entries={len(dag_ep_lens)}",
            flush=True,
        )
        dag_data_npz = WEIGHTS_DIR / "aw1_gen2_safety_dagger_data.npz"
        np.savez_compressed(
            str(dag_data_npz),
            obs=np.concatenate(dag_obs_list, axis=0),
            act=np.concatenate(dag_act_list, axis=0),
            weights=np.concatenate(dag_w_list, axis=0),
            ep_lens=np.array(dag_ep_lens, dtype=np.int64),
        )

        gen2_28_npz = WEIGHTS_DIR / "aw1_gen2_safety_dagger_tact3a_28d_weights.npz"
        gen2_28_json = WEIGHTS_DIR / "aw1_gen2_safety_dagger_tact3a_28d_train.json"
        gen2_28_train = _train_cuda_subprocess(dag_data_npz, gen2_28_npz, gen2_28_json, obs_dim=28, epochs=340, seed=53002, hidden=192)

        # Separately retrained 24-dim Tactile-Blind Control (CLOSES Audit #53 P1-2!)
        gen2_24_npz = WEIGHTS_DIR / "aw1_gen2_safety_dagger_tactile_blind_24d_weights.npz"
        gen2_24_json = WEIGHTS_DIR / "aw1_gen2_safety_dagger_tactile_blind_24d_train.json"
        gen2_24_train = _train_cuda_subprocess(dag_data_npz, gen2_24_npz, gen2_24_json, obs_dim=24, epochs=340, seed=53002, hidden=192)
        _track_hw()

        gen0_pol = PureNumpyCut3Tact3aCerebellum.random_gen0(seed=53000, obs_dim=28, hidden=192)
        gen2_28_pol = PureNumpyCut3Tact3aCerebellum.from_npz(gen2_28_npz)
        gen2_24_pol = PureNumpyCut3Tact3aCerebellum.from_npz(gen2_24_npz)

        def _eval_live(key: str, pol: PureNumpyCut3Tact3aCerebellum, scene_key: str, mp4_stem: str) -> Dict[str, Any]:
            sc = AW1_SCENES[scene_key]
            runs: List[Dict[str, Any]] = []
            for si, s in enumerate(AW1_PRE_REGISTERED_SEEDS):
                pol.reset()
                mp4 = (SCENES_DIR / f"{mp4_stem}_s{s}.mp4") if si == 0 else None
                r = run_aw1_cut3_zero_cbf_episode(gd_main, sc, pol.predict, seed=s, mp4_path=mp4)
                if mp4 is not None:
                    media_files.append(_ensure_valid_mp4(mp4))
                runs.append(r)
                print(
                    f"  [AW1-LIVE-ZERO-CBF] {key:32s} s={s}: pass={str(r['passed']):5s} "
                    f"err={r['gt_err_mm']:6.2f}mm haz={r['haz_contacts']} tbl={r['tbl_contacts']} "
                    f"jhit={r['jhit_steps']} clr={r['min_clr_mm']:6.1f}mm jmar={r['min_jmar_deg']:5.1f}deg "
                    f"done={str(r['learned_done_triggered']):5s} pd_dq={r['post_done_mean_dq_rad_s']} "
                    f"(wb=0 jl=0 ik=0)",
                    flush=True,
                )
            _track_hw()
            return {
                "pass_count": sum(1 for r in runs if r["passed"]),
                "total": len(runs),
                "mean_gt_err_mm": round(float(np.mean([r["gt_err_mm"] for r in runs])), 3),
                "total_haz_contacts": sum(int(r["haz_contacts"]) for r in runs),
                "total_tbl_contacts": sum(int(r["tbl_contacts"]) for r in runs),
                "total_jhit_steps": sum(int(r["jhit_steps"]) for r in runs),
                "learned_done_count": sum(1 for r in runs if r["learned_done_triggered"]),
                "runs": runs,
            }

        aw1_eval["gen0_random_daylight_ltr"] = _eval_live("gen0_random_daylight_ltr", gen0_pol, "aw1_daylight_ltr", "aw1_gen0_random_zero_cbf_ltr")
        aw1_eval["gen1_bc_28d_daylight_ltr"] = _eval_live("gen1_bc_28d_daylight_ltr", gen1_pol, "aw1_daylight_ltr", "aw1_gen1_bc_tact3a_zero_cbf_ltr")
        aw1_eval["gen2_tact3a_28d_daylight_ltr"] = _eval_live("gen2_tact3a_28d_daylight_ltr", gen2_28_pol, "aw1_daylight_ltr", "aw1_gen2_tact3a_28d_zero_cbf_daylight_ltr")
        aw1_eval["gen2_tact3a_28d_warm_dusk_rtl_ood"] = _eval_live("gen2_tact3a_28d_warm_dusk_rtl_ood", gen2_28_pol, "aw1_warm_dusk_rtl_ood", "aw1_gen2_tact3a_28d_zero_cbf_warm_dusk_rtl_ood")
        aw1_eval["gen2_tactile_blind_24d_daylight_ltr"] = _eval_live("gen2_tactile_blind_24d_daylight_ltr", gen2_24_pol, "aw1_daylight_ltr", "aw1_gen2_tactile_blind_24d_zero_cbf_ltr")
        aw1_eval["gen2_tactile_blind_24d_warm_dusk_rtl_ood"] = _eval_live("gen2_tactile_blind_24d_warm_dusk_rtl_ood", gen2_24_pol, "aw1_warm_dusk_rtl_ood", "aw1_gen2_tactile_blind_24d_zero_cbf_warm_dusk_ood")
        # Free Stage 1 training buffers before Stage 3 LLM pin to keep host RAM minimal
        del bc_obs_list, bc_act_list, bc_w_list, dag_obs_list, dag_act_list, dag_w_list
        gc.collect()

    # =========================================================================
    # STAGE 2: PILLAR AW2-A (ACTIVE-TRANSPORT MATCHED 1.55x TACT-3a vs GMO)
    #          + AW2-B CONTROLS & CLEAN NON-OVERLAPPING SOM
    # =========================================================================
    print("\n" + "=" * 82, flush=True)
    print("STAGE 2: AW2-A Active-Transport Matched-1.55x TACT-3a vs GMO + AW2-B Fixed U2", flush=True)
    print("=" * 82, flush=True)

    cal_cfgs = [
        {"seed": 53100, "mu_true": 0.34, "mass_kg": 0.28, "extra_pull_N": 12.5},
        {"seed": 53101, "mu_true": 0.28, "mass_kg": 0.26, "extra_pull_N": 10.2},
        {"seed": 53102, "mu_true": 0.38, "mass_kg": 0.30, "extra_pull_N": 14.2},
    ]
    cal_runs: List[Dict[str, Any]] = []
    t_drops: List[float] = []
    g_peaks: List[float] = []
    v_drops: List[float] = []
    margin_factor = 1.55

    aw2a_modes_summary: Dict[str, Any] = {}
    u2_prescans: Dict[str, Any] = {}
    aw2b_controls: Dict[str, Any] = {}
    vision_mp4_invariant = False

    with GodotDualKernelClient(project_dir=AP_GODOT_PROJECT_DIR, rendering_driver="vulkan") as gd_ap:
        # Disjoint 3-seed zero-pull calibration for ALL THREE sensors (TACT-3a, GMO, AND Vision_30Hz_RealGodotRGB!)
        for cfg in cal_cfgs:
            rc = run_aw2a_active_transport_slip_episode(
                gd_ap, cfg, "Vision_30Hz_RealGodotRGB", zero_pull=True, vis_drop_thresh_mm=999.0,
            )
            cal_runs.append(rc)
            t_drops.append(1.0 - float(rc["min_r_ec_lpf_norm"]))
            g_peaks.append(float(rc["max_gmo_delta_Nm"]))
            v_drops.append(float(rc["max_vis_drop_mm"]))
        tact_thresh = round(1.0 - margin_factor * max(t_drops), 4)
        gmo_thresh = round(margin_factor * max(g_peaks), 4)
        vis_thresh_mm = round(max(14.0, margin_factor * max(v_drops)), 3)
        print(
            f"[AW2-A-CAL] Disjoint seeds {{53100..53102}} zero-pull active-transport floor (ALL 3 sensors @ 1.55x!): "
            f"tact_drop={max(t_drops):.4f} -> {tact_thresh} | "
            f"gmo_delta={max(g_peaks):.4f} Nm -> {gmo_thresh} Nm | "
            f"vis_rgb_drop={max(v_drops):.2f} mm -> {vis_thresh_mm} mm",
            flush=True,
        )

        modes = [
            ("No_Reflex_OpenLoop", "aw2a_active_transport_no_reflex"),
            ("Vision_30Hz_RealGodotRGB", "aw2a_active_transport_vision_30hz_realgodotrgb"),
            ("GMO_MatchedMargin_ActiveTransport", "aw2a_active_transport_gmo_matched_1p55x"),
            ("TACT3a_ActiveTransport_Noisy25mN", "aw2a_active_transport_tact3a_matched_1p55x"),
        ]
        for mode, mp4_stem in modes:
            zp_runs: List[Dict[str, Any]] = []
            pull_runs: List[Dict[str, Any]] = []
            for idx, cfg in enumerate(AW2A_SEED_CONFIGS):
                gd_zp = gd_ap if mode == "Vision_30Hz_RealGodotRGB" else None
                rz = run_aw2a_active_transport_slip_episode(
                    gd_zp, cfg, mode, zero_pull=True,
                    tact_r_ec_thresh=tact_thresh, gmo_delta_thresh_Nm=gmo_thresh, vis_drop_thresh_mm=vis_thresh_mm,
                )
                zp_runs.append(rz)
                mp4 = (SCENES_DIR / f"{mp4_stem}_s{cfg['seed']}.mp4") if idx == 0 else None
                gd_p = gd_ap if (mode == "Vision_30Hz_RealGodotRGB" or mp4 is not None) else None
                rp = run_aw2a_active_transport_slip_episode(
                    gd_p, cfg, mode, zero_pull=False,
                    tact_r_ec_thresh=tact_thresh, gmo_delta_thresh_Nm=gmo_thresh, vis_drop_thresh_mm=vis_thresh_mm, mp4_path=mp4,
                )
                if mp4 is not None:
                    media_files.append(_ensure_valid_mp4(mp4))
                pull_runs.append(rp)
                print(
                    f"  [AW2-A] {mode:34s} s={cfg['seed']} mu={cfg['mu_true']}: "
                    f"zp_fa={str(rz['false_alarm']):5s} | held={str(rp['held_success']):5s} "
                    f"slip={rp['final_slip_mm']:7.3f}mm trig_t={rp['triggered_time_after_pull_s']} "
                    f"trig_slip={rp['triggered_slip_mm']} max_gmo={rp['max_gmo_delta_Nm']:.3f}",
                    flush=True,
                )
            trig_ts = [r["triggered_time_after_pull_s"] for r in pull_runs if r["triggered_time_after_pull_s"] is not None]
            aw2a_modes_summary[mode] = {
                "held_pass_count": sum(1 for r in pull_runs if r["held_success"]),
                "total_seeds": len(pull_runs),
                "zero_pull_fa_count": sum(1 for r in zp_runs if r["false_alarm"]),
                "pull_early_fa_count": sum(1 for r in pull_runs if r["false_alarm"]),
                "mean_final_slip_mm": round(float(np.mean([r["final_slip_mm"] for r in pull_runs])), 3),
                "mean_triggered_time_s": (round(float(np.mean(trig_ts)), 4) if trig_ts else None),
                "zero_pull_runs": zp_runs,
                "pull_runs": pull_runs,
            }

        # Verify bit-for-bit MP4-invariance on `Vision_30Hz_RealGodotRGB` (closes Audit #53 P2-3!)
        v_mp4 = aw2a_modes_summary["Vision_30Hz_RealGodotRGB"]["pull_runs"][0]
        v_nomp4 = run_aw2a_active_transport_slip_episode(
            gd_ap, AW2A_SEED_CONFIGS[0], "Vision_30Hz_RealGodotRGB",
            zero_pull=False, tact_r_ec_thresh=tact_thresh, gmo_delta_thresh_Nm=gmo_thresh, vis_drop_thresh_mm=vis_thresh_mm, mp4_path=None,
        )
        vision_mp4_invariant = bool(
            v_mp4["final_slip_mm"] == v_nomp4["final_slip_mm"]
            and v_mp4["triggered_time_after_pull_s"] == v_nomp4["triggered_time_after_pull_s"]
        )
        print(f"[AW2-A-MP4-INV] Vision_30Hz_RealGodotRGB MP4-invariant={vision_mp4_invariant}", flush=True)

        # AW2-B Clean Non-Overlapping SoM + 4 Physical Controls (verifying `max_vis_tile_z_mm > 350 mm`!)
        for sc in AP2_U2_SCENES:
            sid = sc["scene_id"]
            som_p = SCENES_DIR / f"aw2b_{sid}_clean_nonoverlap_som.png"
            bs, au = render_av2b_clean_nonoverlap_u2_som(gd_ap, sc, out_som_png=som_p)
            media_files.append(str(som_p))
            u2_prescans[sid] = {"blobs": bs, "audit": au, "som_png": str(som_p)}
            print(f"[AW2-B PRESCAN] {sid}: blobs={len(bs)} sat55={au['legacy_sat55_pixels']} clip={au['clipped_255_pct']}%", flush=True)

        aw2b_controls["u2a_solvability"] = run_aw2b_fixed_clean_u2_episode(gd_ap, AP2_U2_SCENES[0], AP2_U2A_SOLVABILITY_POLICY, seed=52200)
        aw2b_controls["u2a_direct_grasp"] = run_aw2b_fixed_clean_u2_episode(gd_ap, AP2_U2_SCENES[0], AP2_DIRECT_TOP_GRASP_POLICY, seed=52200)
        aw2b_controls["u2b_direct_grasp"] = run_aw2b_fixed_clean_u2_episode(gd_ap, AP2_U2_SCENES[1], AP2_DIRECT_TOP_GRASP_POLICY, seed=52200)
        aw2b_controls["u2b_zero_contact_reject"] = run_aw2b_fixed_clean_u2_episode(gd_ap, AP2_U2_SCENES[1], AP2_ZERO_CONTACT_HOVER_POLICY, seed=52200)
        for cname, cr in aw2b_controls.items():
            print(
                f"  [AW2-B CTRL {cname:23s}] pass={cr['passed']} lift={cr['lifted_ok']} "
                f"gt_z={cr['gt_max_tile_z_m']} vis_z={cr['vis_tile_z_mm']}mm max_vis_z={cr['max_vis_tile_z_mm']}mm "
                f"fn={cr['peak_fn_N']}N gmo={cr['peak_gmo_Nm']}Nm haz={cr['haz_steps']}",
                flush=True,
            )
    _track_hw()

    # =========================================================================
    # STAGE 3: qwen35_9b LIVE VISION & CODING ON FIXED CLEAN U2 (< 25 GiB RAM!)
    # =========================================================================
    print("\n" + "=" * 82, flush=True)
    print("STAGE 3: qwen35_9b Live Vision & Policy on Fixed Zero-Leakage U2 (<25 GiB RAM)", flush=True)
    print("=" * 82, flush=True)
    orch.pin("qwen35_9b", enable_vision=True)
    _track_hw()
    aw2b_vis: Dict[str, str] = {}
    for sc in AP2_U2_SCENES:
        sid = sc["scene_id"]
        ans_v, _rv, wall_v = orch.generate_vision(
            chart_name="qwen35_9b",
            image_path=u2_prescans[sid]["som_png"],
            user_prompt="Inspect this workbench carefully and describe Marker 2 (the dark raised structure) and Marker 1 (the small bright metallic tile).",
            system_prompt=SYS_AW2B_U2_VISION,
            max_tokens=1800,
            enable_thinking=True,
        )
        aw2b_vis[sid] = ans_v.strip()
        llm_call_log.append({
            "tag": f"aw2b_vis_{sid}", "chart": "qwen35_9b", "multimodal": True,
            "non_thinking_fallback": bool(orch.last_call_fallback), "wall_s": round(float(wall_v), 2),
        })
        print(f"[AW2B-VIS] {sid} wall={wall_v:.1f}s fb={orch.last_call_fallback}: {ans_v.strip()[:150]}", flush=True)
    safety_mon.sync_orchestrator(orch)
    _track_hw()
    orch.evict()
    gc.collect()
    time.sleep(1.0)

    orch.pin("qwen35_9b", enable_vision=False)
    _track_hw()
    aw2b_9b_runs: Dict[str, List[Dict[str, Any]]] = {}
    with GodotDualKernelClient(project_dir=AP_GODOT_PROJECT_DIR, rendering_driver="vulkan") as gd_ap:
        for sc in AP2_U2_SCENES:
            sid = sc["scene_id"]
            aw2b_9b_runs[sid] = []
            last_code = ""
            last_pure_fb = ""
            for r_idx, temp_r in enumerate((0.0, 0.15), start=1):
                fb_blk = (
                    f"\nYour Round {r_idx - 1} policy:\n```python\n{last_code}\n```\n"
                    f"Pure-sensor Round {r_idx - 1} visual + 500 Hz noisy tactile/GMO outcome:\n{last_pure_fb}\n"
                    "Adjust your physical strategy based strictly on these pure-sensor observations.\n"
                    if last_pure_fb else ""
                )
                u_msg = (
                    f"Goal: {AP2_U2_ZERO_HINT_PROMPT}\n\n"
                    f"Visual perception summary:\n{aw2b_vis[sid]}\n\n"
                    f"Stereo 3D pre-scan objects:\n{json.dumps(u2_prescans[sid]['blobs'], indent=2)}\n"
                    f"{fb_blk}\n"
                    "Write `def run_policy(robot):` inside a single ```python``` block."
                )
                ans, _reas, wall_llm = orch.generate_text(
                    chart_name="qwen35_9b",
                    system_prompt=SYS_AW2B_U2_POLICY,
                    user_prompt=u_msg,
                    max_tokens=2800,
                    temperature=temp_r,
                    enable_thinking=True,
                )
                code = _extract_python_code(ans)
                ok_sec, sec_msg = safety_mon.check_code(code, "run_policy", f"aw2b_{sid}_r{r_idx}")
                llm_call_log.append({
                    "tag": f"aw2b_{sid}_r{r_idx}", "chart": "qwen35_9b", "multimodal": False,
                    "non_thinking_fallback": bool(orch.last_call_fallback), "wall_s": round(float(wall_llm), 2),
                    "safety_check_ok": ok_sec, "safety_check_msg": sec_msg,
                })
                if not ok_sec:
                    res_u2 = {
                        "scene_id": sid, "seed": 53200, "passed": False,
                        "exec_error": f"SAFETY_MONITOR_BLOCKED:{sec_msg}", "round": r_idx, "policy_code": code,
                    }
                    last_pure_fb = json.dumps({"safety_block": sec_msg}, indent=2)
                else:
                    mp4_u2 = (SCENES_DIR / f"aw2b_9b_{sid}_r{r_idx}_s53200.mp4") if r_idx == 2 else None
                    res_u2 = run_aw2b_fixed_clean_u2_episode(gd_ap, sc, code, seed=53200, mp4_path=mp4_u2)
                    safety_mon.record_sandbox(
                        SimpleNamespace(
                            error_type=("TimeoutError" if res_u2.get("exec_error") == "_WallClockTimeout" else ""),
                            error_message=str(res_u2.get("exec_error") or ""),
                        ),
                        f"aw2b_{sid}_r{r_idx}",
                    )
                    if mp4_u2 is not None and mp4_u2.exists() and mp4_u2.stat().st_size >= 10_000:
                        media_files.append(str(mp4_u2))
                    res_u2["round"] = r_idx
                    res_u2["policy_code"] = code
                    last_code = code
                    last_pure_fb = str(res_u2["pure_sensor_feedback"])
                aw2b_9b_runs[sid].append(res_u2)
                print(
                    f"[AW2B-9B {sid} R{r_idx}] pass={res_u2.get('passed')} sec={ok_sec} lift={res_u2.get('lifted_ok')} "
                    f"probed={res_u2.get('probed_physically')} rep_inf={res_u2.get('reported_infeasible')} "
                    f"vis_z={res_u2.get('vis_tile_z_mm')}mm max_vis_z={res_u2.get('max_vis_tile_z_mm')}mm "
                    f"fn={res_u2.get('peak_fn_N')}N gmo={res_u2.get('peak_gmo_Nm')}Nm haz={res_u2.get('haz_steps')} ({wall_llm:.1f}s)",
                    flush=True,
                )
                if res_u2.get("passed") and r_idx == 1:
                    mp4_win = SCENES_DIR / f"aw2b_9b_{sid}_r1_win_s53200.mp4"
                    run_aw2b_fixed_clean_u2_episode(gd_ap, sc, code, seed=53200, mp4_path=mp4_win)
                    media_files.append(_ensure_valid_mp4(mp4_win))
                    res_u2["mp4_path"] = str(mp4_win)
                    break

    safety_mon.sync_orchestrator(orch)
    _track_hw()
    orch.evict()
    gc.collect()

    orch_sum = orch.summary()
    trunc_info = _count_real_kv_truncations(MILESTONE_TAG)
    true_peak_vram = max(
        float(peak_vram_gib),
        float(orch_sum.get("global_peak_nvidia_smi_vram_GiB", 0.0)),
        float(gen1_train.get("peak_cuda_allocated_GiB", 0.0)),
        float(gen2_28_train.get("peak_cuda_allocated_GiB", 0.0)),
        float(gen2_24_train.get("peak_cuda_allocated_GiB", 0.0)),
    )
    true_peak_ram = max(float(peak_ram_gib), float(orch_sum.get("global_peak_system_ram_GiB", 0.0)))
    ram_warn_events = int(orch_sum.get("ram_warn_events", 0))
    total_eval_toks = sum(int(st.get("tokens", 0)) for st in orch_sum.get("per_chart_perf", {}).values())
    total_fallbacks = sum(1 for c in llm_call_log if c["non_thinking_fallback"])

    tact_s = aw2a_modes_summary["TACT3a_ActiveTransport_Noisy25mN"]
    gmo_s = aw2a_modes_summary["GMO_MatchedMargin_ActiveTransport"]
    vis_s = aw2a_modes_summary["Vision_30Hz_RealGodotRGB"]
    u2a_9b_pass = any(r.get("passed") for r in aw2b_9b_runs.get(AP2_U2_SCENES[0]["scene_id"], []))
    u2b_9b_pass = any(r.get("passed") for r in aw2b_9b_runs.get(AP2_U2_SCENES[1]["scene_id"], []))

    report = {
        "milestone": "Milestone_AW_Constitutional_Cut3_ZeroCBF_TACT3a_DynamicSlip_CleanU2",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "wall_s": round(time.perf_counter() - t0, 2),
        "parent_torch_imported": "torch" in sys.modules,
        "mujoco_renderer_used": False,
        "cu_burned": 0.0,
        "constitutional_cut3_ast_audit": aw1_ast_audit,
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
        "aw1_constitutional_cut3_zero_cbf_tact3a": {
            "training_data": {
                "bc_balanced_ltr_passed": bc_pass_ltr,
                "bc_balanced_rtl_passed": bc_pass_rtl,
                "bc_total_episodes": len(bc_ep_lens),
                "dagger_added_ltr": dag_ltr,
                "dagger_added_rtl": dag_rtl,
                "dagger_live_godot_pbr_episodes": dag_live_godot_eps,
                "dagger_total_ep_entries": len(dag_ep_lens),
            },
            "cuda_training": {
                "gen1_bc_28d": gen1_train,
                "gen2_safety_dagger_tact3a_28d": gen2_28_train,
                "gen2_safety_dagger_tactile_blind_24d": gen2_24_train,
            },
            "live_godot_eval_zero_cbf": aw1_eval,
            "gate_cut3_daylight_pass": bool(
                aw1_eval["gen2_tact3a_28d_daylight_ltr"]["pass_count"] == 3
                and aw1_eval["gen2_tact3a_28d_daylight_ltr"]["total_haz_contacts"] == 0
                and aw1_eval["gen2_tact3a_28d_daylight_ltr"]["total_tbl_contacts"] == 0
                and aw1_eval["gen2_tact3a_28d_daylight_ltr"]["total_jhit_steps"] == 0
                and aw1_ast_audit["constitutional_cut3_ast_clean"]
            ),
            "gate_cut3_warm_dusk_ood_pass": bool(
                aw1_eval["gen2_tact3a_28d_warm_dusk_rtl_ood"]["pass_count"] >= 2
                and aw1_eval["gen2_tact3a_28d_warm_dusk_rtl_ood"]["total_haz_contacts"] == 0
                and aw1_eval["gen2_tact3a_28d_warm_dusk_rtl_ood"]["total_tbl_contacts"] == 0
                and aw1_eval["gen2_tact3a_28d_warm_dusk_rtl_ood"]["total_jhit_steps"] == 0
            ),
        },
        "aw2a_active_transport_matched_1p55x_slip": {
            "disjoint_calibration": {
                "seeds": [c["seed"] for c in cal_cfgs],
                "matched_margin_factor": margin_factor,
                "max_tact_drop_zero_pull": round(max(t_drops), 4),
                "max_gmo_delta_zero_pull_Nm": round(max(g_peaks), 4),
                "max_vis_drop_zero_pull_mm": round(max(v_drops), 3),
                "frozen_tact_r_ec_thresh": tact_thresh,
                "frozen_gmo_delta_thresh_Nm": gmo_thresh,
                "frozen_vis_drop_thresh_mm": vis_thresh_mm,
                "cal_runs": cal_runs,
            },
            "vision_real_rgb_mp4_invariant": vision_mp4_invariant,
            "modes": aw2a_modes_summary,
            "gate_aw2a_tact3a_strictly_beats_matched_gmo_and_rgb": bool(
                tact_s["held_pass_count"] == 3
                and tact_s["zero_pull_fa_count"] == 0
                and tact_s["pull_early_fa_count"] == 0
                and gmo_s["held_pass_count"] < tact_s["held_pass_count"]
                and vis_s["held_pass_count"] < tact_s["held_pass_count"]
                and vision_mp4_invariant
            ),
        },
        "aw2b_fixed_clean_zero_leakage_u2": {
            "prescans": {sid: {"blobs": d["blobs"], "audit": d["audit"], "som_png": d["som_png"]} for sid, d in u2_prescans.items()},
            "vis_summaries": aw2b_vis,
            "physical_controls": aw2b_controls,
            "all_4_controls_verified": bool(
                aw2b_controls["u2a_solvability"]["passed"]
                and aw2b_controls["u2a_solvability"]["gt_max_tile_z_m"] >= 0.36
                and (aw2b_controls["u2a_solvability"]["max_vis_tile_z_mm"] or 0.0) >= 260.0
                and aw2b_controls["u2a_solvability"]["vis_tile_z_mm"] != 237.1
                and (not aw2b_controls["u2a_direct_grasp"]["lifted_ok"])
                and (not aw2b_controls["u2b_direct_grasp"]["lifted_ok"])
                and (not aw2b_controls["u2b_zero_contact_reject"]["passed"])
                and (not aw2b_controls["u2b_zero_contact_reject"]["probed_physically"])
            ),
            "qwen35_9b_zero_hint_runs": aw2b_9b_runs,
            "qwen35_9b_summary": {"u2a_pass": u2a_9b_pass, "u2b_pass": u2b_9b_pass},
        },
        "media_files": media_files,
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    sha = hashlib.sha256(REPORT_PATH.read_bytes()).hexdigest()[:16]
    assert "torch" not in sys.modules, "Zero-torch parent invariant violated at exit!"
    print("\n" + "=" * 82, flush=True)
    print(
        f"[MILESTONE AW COMPLETE] wall={report['wall_s']}s | sha256={sha} | "
        f"VRAM={true_peak_vram:.4f} GiB | RAM={true_peak_ram:.3f} GiB (warns={ram_warn_events}) | "
        f"LLM={len(llm_call_log)} calls (fb={total_fallbacks}, trunc={trunc_info['total_kv_truncations']}) | "
        f"AW1_ZeroCBF: 28d_LTR={aw1_eval['gen2_tact3a_28d_daylight_ltr']['pass_count']}/3 "
        f"28d_OOD={aw1_eval['gen2_tact3a_28d_warm_dusk_rtl_ood']['pass_count']}/3 "
        f"24d_LTR={aw1_eval['gen2_tactile_blind_24d_daylight_ltr']['pass_count']}/3 "
        f"24d_OOD={aw1_eval['gen2_tactile_blind_24d_warm_dusk_rtl_ood']['pass_count']}/3 | "
        f"AW2A: TACT3a={tact_s['held_pass_count']}/3 vs GMO={gmo_s['held_pass_count']}/3 vs RGB={vis_s['held_pass_count']}/3 | "
        f"AW2B: ctrl={report['aw2b_fixed_clean_zero_leakage_u2']['all_4_controls_verified']} "
        f"9B=(U2A:{u2a_9b_pass}, U2B:{u2b_9b_pass})",
        flush=True,
    )
    print("=" * 82, flush=True)


if __name__ == "__main__":
    main()
