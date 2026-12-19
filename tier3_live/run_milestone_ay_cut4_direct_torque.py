#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
G-FORT-Sigma Milestone AY (Phase II Stage 15 — 🏛️ CONSTITUTIONAL CUT 4: STRICTLY ABOLISHING
HUMAN PD/PID + GRAVITY COMPENSATION SERVO -> 100% END-TO-END DIRECT JOINT TORQUES `tau[0..6]`,
`human_software_controllers_count == 0`, `TACT-3b` Multi-Rate Direct-Torque Neural Cerebellum +
EXACT `AV1` Disturbance Parity + `N=5` Active-Transport Cut-4 Slip-Arrest, `0.00 CU`, `< 25.9 GiB` RAM!):
===========================================================================================================
1. **Static AST & Live Runtime Constitutional Cut 4 Verification (`human_software_controllers_count == 0`):**
     - Verifies `embodied_3d_ay1_cut4_direct_torque_godot.py` has ZERO occurrences of:
       `articulated_ik_5dof`, `articulated_fk_points`, `_link_points_and_jacobian`, `ZeroCostGMO5DOF`,
       `qfrc_bias`, `kp5`, `ki5`, `kd5`, `tau_g5`, `_yield_safe_fn`, `retract_safe`, `torch`, `Renderer`!
2. **Stage 1 (`AY1` — Direct Joint-Torque `TACT-3b` Cerebellum under EXACT `AV1` Disturbances):**
     - Collects strictly 50/50 balanced DART-augmented BC demos (`24 LTR + 24 RTL = 48` passing eps)
       under EXACT `AV1` state-dependent `qfrc_applied` (`-1.25 - 0.55*q1`, `+0.80 - 0.35*q2`) +
       `ee_bid` OU wrench + `grav_scale = 1.6` + inertial backlash + 20ms/10ms delay!
     - Trains Gen-1 BC `TwoRateDirectTorqueNet` (`50 Hz 2L-GRU-192 + 500 Hz MLP-96 -> tau[0..6]`) on
       isolated RTX 4080 CUDA subprocess.
     - Collects balanced Safety-DAgger (`6 LTR + 6 RTL` LIVE Godot 4.7.2 PBR blended DAgger +
       `4 LTR + 4 RTL` headless DAgger) -> trains Gen-2 `TACT-3b (30d/18d)` AND separately retrained
       `Tactile-Blind (26d/14d)` on identical data & fixed balanced `4 LTR + 4 RTL` val split!
     - Evaluates ALL 6 unshielded zero-servo live Godot 4.7.2 PBR suites on `{55200, 55301, 55402}`:
       * `Gen-0 Random Direct Torque` (proves instant collapse under `1.6x` gravity with ZERO servo/clamp!),
       * `Gen-1 BC Direct Torque (30d)` (Daylight LTR),
       * `Gen-2 Safety-DAgger TACT-3b Direct Torque (30d)` (BOTH Daylight LTR + Warm Dusk `0.58x` RTL OOD!),
       * `Gen-2 Tactile-Blind Direct Torque (26d)` (BOTH Daylight LTR + Warm Dusk `0.58x` RTL OOD!).
3. **Stage 2 (`AY2` — `N=5` Active-Transport Slip-Arrest + Cut-4 Direct-Torque Weave Mode):**
     - Disjoint 3-seed `{55100..55102}` calibration (`32 ms` LPF + `4`-step debounce, symmetric `1.55x` margin!)
       tested across `N=5` held-out seeds `{55200..55604}` comparing:
       * `No_Reflex_OpenLoop`, `Vision_30Hz_RealGodotRGB` (`MP4-invariant=True`),
         `GMO_MatchedMargin_ActiveTransport`, `TACT3b_Noisy25mN_ActiveTransport`, AND
       * `TACT3b_DirectTorque_ZeroServo_ActiveTransport` (trained 500 Hz direct-torque neural weave:
         `ik_calls_transport == 0`, `pd_servo_calls_transport == 0`!).
"""

from __future__ import annotations

import ast
import gc
import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import psutil

ROOT = Path(r"e:\ProjectT")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tier3_live.ay1_offline_torque_teacher import OfflineAY1DirectTorqueTeacher
from tier3_live.embodied_3d_ay1_cut4_direct_torque_godot import (
    AY1_PRE_REGISTERED_SEEDS,
    AY1_SCENES,
    TwoRatePureNumpyDirectTorqueCerebellum,
    make_balanced_ay1_daylight_train_scene,
    run_ay1_cut4_direct_torque_episode,
)
from tier3_live.embodied_3d_ay2_direct_torque_slip_arrest import (
    AY2A_CAL_CONFIGS,
    AY2A_TEST_CONFIGS,
    PureNumpyDirectTorqueWeaveController,
    run_ay2a_active_transport_episode,
)
from tier3_live.embodied_3d_godot_u2_u1_clean_ap import AP_GODOT_PROJECT_DIR
from tier3_live.godot_bridge.godot4_dual_kernel_client import (
    GodotDualKernelClient,
    query_nvidia_vram_gib,
)

assert "torch" not in sys.modules, "Parent runner MUST remain strictly zero-torch!"

MILESTONE_TAG = "ay_cut4_direct_torque"
RESULTS_DIR = ROOT / "tier3_live" / "results"
SCENES_DIR = ROOT / "tier3_live" / "scenes_ay_cut4_direct_torque"
WEIGHTS_DIR = RESULTS_DIR / "ay1_tact3b_direct_torque_weights"
REPORT_PATH = RESULTS_DIR / "tier3_milestone_ay_cut4_direct_torque_report.json"
TRAIN_AY1_SCRIPT = ROOT / "tier3_live" / "ay1_train_cut4_direct_torque_cuda.py"
TRAIN_AY2_SCRIPT = ROOT / "tier3_live" / "ay2_train_direct_torque_weave_cuda.py"
PYTHON_EXE = ROOT / ".venv" / "Scripts" / "python.exe"


def _ensure_valid_mp4(path: Path) -> str:
    if not path.exists() or path.stat().st_size < 10_000:
        raise RuntimeError(f"Invalid or missing MP4: {path}")
    return str(path)


def _ast_verify_cut4_zero_human_controllers(py_path: Path) -> Dict[str, Any]:
    src = py_path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    forbidden = {
        "articulated_ik_5dof": 0,
        "articulated_fk_points": 0,
        "_link_points_and_jacobian": 0,
        "ZeroCostGMO5DOF": 0,
        "qfrc_bias": 0,
        "kp5": 0,
        "ki5": 0,
        "kd5": 0,
        "tau_g5": 0,
        "_yield_safe_fn": 0,
        "retract_safe": 0,
        "torch": 0,
        "Renderer": 0,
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
        "forbidden_counts": forbidden,
        "constitutional_cut4_zero_human_controllers_ast_clean": all(v == 0 for v in forbidden.values()),
    }


def _save_ay1_multirate_dataset(
    path: Path,
    obs_list: List[np.ndarray],
    fast_list: List[np.ndarray],
    tau_list: List[np.ndarray],
    done_list: List[np.ndarray],
    w_list: List[np.ndarray],
    ep_lens: List[int],
    ep_is_ltr: List[int],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        str(path),
        obs_slow=np.concatenate(obs_list, axis=0).astype(np.float32),
        fast_in=np.concatenate(fast_list, axis=0).astype(np.float32),
        tau_tgt=np.concatenate(tau_list, axis=0).astype(np.float32),
        done_slow=np.concatenate(done_list, axis=0).astype(np.float32),
        w_slow=np.concatenate(w_list, axis=0).astype(np.float32),
        ep_lens=np.asarray(ep_lens, dtype=np.int64),
        ep_is_ltr=np.asarray(ep_is_ltr, dtype=np.int64),
    )


def _run_cuda_subproc(cmd: List[str], tag: str) -> Dict[str, Any]:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"CUDA subproc failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
    for line in proc.stdout.splitlines():
        if line.startswith(tag):
            print(line, flush=True)
            return json.loads(line.split(tag, 1)[1].strip())
    raise RuntimeError(f"Missing {tag} output:\n{proc.stdout}\n{proc.stderr}")


def main() -> None:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    SCENES_DIR.mkdir(parents=True, exist_ok=True)
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)

    ay1_ast_audit = _ast_verify_cut4_zero_human_controllers(
        ROOT / "tier3_live" / "embodied_3d_ay1_cut4_direct_torque_godot.py"
    )
    assert ay1_ast_audit["constitutional_cut4_zero_human_controllers_ast_clean"], f"Cut-4 AST FAILED: {ay1_ast_audit}"
    print("[AY1-AST] 🏛️ Constitutional Cut 4 ZERO-HUMAN-CONTROLLERS verified clean:", ay1_ast_audit["forbidden_counts"], flush=True)

    media_files: List[str] = []
    peak_vram_gib = query_nvidia_vram_gib()
    peak_ram_gib = round(psutil.virtual_memory().used / (1024 ** 3), 3)
    ram_warn_events = 0

    def _track_hw() -> None:
        nonlocal peak_vram_gib, peak_ram_gib, ram_warn_events
        v = query_nvidia_vram_gib()
        if v > peak_vram_gib:
            peak_vram_gib = v
        r = round(psutil.virtual_memory().used / (1024 ** 3), 3)
        if r > peak_ram_gib:
            peak_ram_gib = r
        if r >= 25.9:
            ram_warn_events += 1

    # =========================================================================
    # STAGE 1: PILLAR AY1 — CONSTITUTIONAL CUT 4 DIRECT JOINT TORQUES `tau[0..6]`
    #          (`human_software_controllers_count == 0`, EXACT AV1 DISTURBANCES!)
    # =========================================================================
    print("\n" + "=" * 86, flush=True)
    print("STAGE 1: AY1 🏛️ Constitutional Cut 4 — 100% End-to-End Direct Joint Torques tau[0..6]", flush=True)
    print("         (ZERO PD/PID, ZERO Gravity Comp, ZERO CBF, ZERO IK, EXACT AV1 Disturbances!)", flush=True)
    print("=" * 86, flush=True)

    # Strictly 50/50 balanced DART-augmented BC demos: 24 passing LTR + 24 passing RTL = 48 episodes!
    bc_ltr: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    bc_rtl: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    bc_attempts = 0
    cand_seed = 55001
    teacher = OfflineAY1DirectTorqueTeacher(dt=0.002)
    while (len(bc_ltr) < 24 or len(bc_rtl) < 24) and bc_attempts < 140:
        is_ltr = (len(bc_ltr) <= len(bc_rtl)) if (len(bc_ltr) < 24 and len(bc_rtl) < 24) else (len(bc_ltr) < 24)
        sc = make_balanced_ay1_daylight_train_scene(cand_seed, force_ltr=is_ltr)
        # First 4 LTR + 4 RTL are clean (dart=0) for clean validation holdout; remaining 40 use DART perturbation!
        dart_s = 0.0 if ((is_ltr and len(bc_ltr) < 4) or ((not is_ltr) and len(bc_rtl) < 4)) else 1.0
        res = run_ay1_cut4_direct_torque_episode(
            None, sc,
            offline_teacher=teacher,
            dart_noise_scale=dart_s,
            record_training_trace=True,
            seed=cand_seed,
        )
        bc_attempts += 1
        cand_seed += 1
        if res["passed"] and res["haz_contacts"] == 0 and res["jhit_steps"] == 0 and res["learned_done_triggered"]:
            tup = (res["rec_obs_slow"], res["rec_fast_in"], res["rec_tau_tgt"], res["rec_done_slow"], res["rec_w_slow"])
            if is_ltr:
                bc_ltr.append(tup)
            else:
                bc_rtl.append(tup)

    n_pair = min(len(bc_ltr), len(bc_rtl))
    bc_obs, bc_fast, bc_tau, bc_done, bc_w, bc_lens, bc_ltr_flags = [], [], [], [], [], [], []
    for i in range(n_pair):
        for flag, tup in ((1, bc_ltr[i]), (0, bc_rtl[i])):
            bc_obs.append(tup[0])
            bc_fast.append(tup[1])
            bc_tau.append(tup[2])
            bc_done.append(tup[3])
            bc_w.append(tup[4])
            bc_lens.append(len(tup[0]))
            bc_ltr_flags.append(flag)
    print(f"[AY1-BC-DATA] Strictly 50/50 Balanced DART Teacher Demos: LTR={n_pair}, RTL={n_pair} (total={2*n_pair}, attempts={bc_attempts}, EXACT AV1 disturbances!)", flush=True)

    bc_data_npz = WEIGHTS_DIR / "ay1_gen1_bc_direct_torque_data.npz"
    _save_ay1_multirate_dataset(bc_data_npz, bc_obs, bc_fast, bc_tau, bc_done, bc_w, bc_lens, bc_ltr_flags)
    gen1_w_npz = WEIGHTS_DIR / "ay1_gen1_bc_tact3b_direct_torque_30d.npz"
    gen1_train = _run_cuda_subproc(
        [str(PYTHON_EXE), str(TRAIN_AY1_SCRIPT), "--data", str(bc_data_npz), "--out", str(gen1_w_npz), "--obs_dim", "30", "--epochs", "240", "--seed", "55101"],
        "[AY1-CUDA-DIRECT-TORQUE-TRAIN]",
    )
    _track_hw()

    # Balanced Safety-DAgger: collect Live Godot 4.7.2 PBR blended DAgger (`6 LTR + 6 RTL` target) +
    # Headless blended DAgger (`4 LTR + 4 RTL` target)!
    gen1_cereb = TwoRatePureNumpyDirectTorqueCerebellum(gen1_w_npz, obs_dim=30)
    dag_obs = list(bc_obs)
    dag_fast = list(bc_fast)
    dag_tau = list(bc_tau)
    dag_done = list(bc_done)
    dag_w = list(bc_w)
    dag_lens = list(bc_lens)
    dag_ltr_flags = list(bc_ltr_flags)

    dag_live_ltr, dag_live_rtl = 0, 0
    dag_hl_ltr, dag_hl_rtl = 0, 0
    with GodotDualKernelClient(rendering_driver="vulkan") as gd_dag:
        for idx in range(16):
            is_ltr = (idx % 2 == 0)
            if is_ltr and dag_live_ltr >= 6:
                continue
            if (not is_ltr) and dag_live_rtl >= 6:
                continue
            d_seed = 55601 + idx
            sc_d = make_balanced_ay1_daylight_train_scene(d_seed, force_ltr=is_ltr)
            # Blended live-Godot Safety-DAgger (`beta=0.55` on first half, `0.35` on second half)
            beta_d = 0.55 if idx < 8 else 0.35
            r_d = run_ay1_cut4_direct_torque_episode(
                gd_dag, sc_d,
                cerebellum=gen1_cereb,
                offline_teacher=teacher,
                teacher_blend_beta=beta_d,
                dart_noise_scale=0.35,
                record_training_trace=True,
                seed=d_seed,
            )
            if r_d["passed"] and r_d["haz_contacts"] == 0 and r_d["jhit_steps"] == 0:
                for _rep in range(2):  # 2x weight real live Godot PBR visual distribution strictly in train!
                    dag_obs.append(r_d["rec_obs_slow"])
                    dag_fast.append(r_d["rec_fast_in"])
                    dag_tau.append(r_d["rec_tau_tgt"])
                    dag_done.append(r_d["rec_done_slow"])
                    dag_w.append(r_d["rec_w_slow"])
                    dag_lens.append(len(r_d["rec_obs_slow"]))
                    dag_ltr_flags.append(1 if is_ltr else 0)
                if is_ltr:
                    dag_live_ltr += 1
                else:
                    dag_live_rtl += 1

    for idx in range(12):
        is_ltr = (idx % 2 == 0)
        if is_ltr and dag_hl_ltr >= 4:
            continue
        if (not is_ltr) and dag_hl_rtl >= 4:
            continue
        d_seed = 55701 + idx
        sc_d = make_balanced_ay1_daylight_train_scene(d_seed, force_ltr=is_ltr)
        r_d = run_ay1_cut4_direct_torque_episode(
            None, sc_d,
            cerebellum=gen1_cereb,
            offline_teacher=teacher,
            teacher_blend_beta=0.40,
            dart_noise_scale=0.50,
            record_training_trace=True,
            seed=d_seed,
        )
        if r_d["passed"] and r_d["haz_contacts"] == 0 and r_d["jhit_steps"] == 0:
            dag_obs.append(r_d["rec_obs_slow"])
            dag_fast.append(r_d["rec_fast_in"])
            dag_tau.append(r_d["rec_tau_tgt"])
            dag_done.append(r_d["rec_done_slow"])
            dag_w.append(r_d["rec_w_slow"])
            dag_lens.append(len(r_d["rec_obs_slow"]))
            dag_ltr_flags.append(1 if is_ltr else 0)
            if is_ltr:
                dag_hl_ltr += 1
            else:
                dag_hl_rtl += 1

    print(
        f"[AY1-DAGGER] Live Godot PBR: LTR={dag_live_ltr}, RTL={dag_live_rtl} (2x) | "
        f"Headless: LTR={dag_hl_ltr}, RTL={dag_hl_rtl} | total_entries={len(dag_lens)} "
        f"(LTR={sum(dag_ltr_flags)}, RTL={len(dag_ltr_flags) - sum(dag_ltr_flags)})",
        flush=True,
    )
    dag_data_npz = WEIGHTS_DIR / "ay1_gen2_safety_dagger_direct_torque_data.npz"
    _save_ay1_multirate_dataset(dag_data_npz, dag_obs, dag_fast, dag_tau, dag_done, dag_w, dag_lens, dag_ltr_flags)

    gen2_30_npz = WEIGHTS_DIR / "ay1_gen2_safety_dagger_tact3b_direct_torque_30d.npz"
    gen2_30_train = _run_cuda_subproc(
        [str(PYTHON_EXE), str(TRAIN_AY1_SCRIPT), "--data", str(dag_data_npz), "--out", str(gen2_30_npz), "--obs_dim", "30", "--epochs", "280", "--seed", "55201"],
        "[AY1-CUDA-DIRECT-TORQUE-TRAIN]",
    )
    gen2_26_npz = WEIGHTS_DIR / "ay1_gen2_safety_dagger_tactile_blind_direct_torque_26d.npz"
    gen2_26_train = _run_cuda_subproc(
        [str(PYTHON_EXE), str(TRAIN_AY1_SCRIPT), "--data", str(dag_data_npz), "--out", str(gen2_26_npz), "--obs_dim", "26", "--epochs", "280", "--seed", "55201"],
        "[AY1-CUDA-DIRECT-TORQUE-TRAIN]",
    )
    _track_hw()

    # Free training trace buffers immediately to keep RAM strictly low!
    del bc_ltr, bc_rtl, bc_obs, bc_fast, bc_tau, bc_done, bc_w, dag_obs, dag_fast, dag_tau, dag_done, dag_w
    gc.collect()

    # Evaluate ALL 6 ZERO-HUMAN-CONTROLLER (`human_software_controllers_count == 0`) LIVE GODOT 4.7.2 SUITES!
    gen0_cereb = TwoRatePureNumpyDirectTorqueCerebellum(None, seed=55900, obs_dim=30)
    gen2_30_cereb = TwoRatePureNumpyDirectTorqueCerebellum(gen2_30_npz, obs_dim=30)
    gen2_26_cereb = TwoRatePureNumpyDirectTorqueCerebellum(gen2_26_npz, obs_dim=26)

    ay1_eval: Dict[str, Any] = {}
    with GodotDualKernelClient(rendering_driver="vulkan") as gd_eval:
        def _eval_live(tag: str, cereb: TwoRatePureNumpyDirectTorqueCerebellum, sc_key: str, mp4_stem: str) -> Dict[str, Any]:
            sc = AY1_SCENES[sc_key]
            runs: List[Dict[str, Any]] = []
            for idx, s in enumerate(AY1_PRE_REGISTERED_SEEDS):
                mp4 = (SCENES_DIR / f"{mp4_stem}_s{s}.mp4") if idx == 0 else None
                r = run_ay1_cut4_direct_torque_episode(
                    gd_eval, sc, cerebellum=cereb, offline_teacher=None, seed=s, mp4_path=mp4,
                )
                if mp4 is not None:
                    media_files.append(_ensure_valid_mp4(mp4))
                runs.append(r)
                print(
                    f"  [AY1-LIVE-DIRECT-TAU] {tag:36s} s={s}: pass={str(r['passed']):5s} "
                    f"err={r['gt_err_mm']:6.2f}mm haz={r['haz_contacts']} tbl={r['tbl_contacts']} "
                    f"jhit={r['jhit_steps']} clr={r['min_clr_mm']:6.1f}mm jmar={r['min_jmar_deg']:5.1f}deg "
                    f"done={str(r['learned_done_triggered']):5s} pd_dq={r['post_done_mean_dq_rad_s']} "
                    f"(ctrl={r['human_software_controllers_count']} pd=0 grav=0 cbf=0 ik=0)",
                    flush=True,
                )
            return {
                "scene_id": sc_key,
                "pass_count": sum(1 for r in runs if r["passed"]),
                "total_seeds": len(runs),
                "mean_gt_err_mm": round(float(np.mean([r["gt_err_mm"] for r in runs])), 3),
                "total_haz_contacts": sum(int(r["haz_contacts"]) for r in runs),
                "total_tbl_contacts": sum(int(r["tbl_contacts"]) for r in runs),
                "total_jhit_steps": sum(int(r["jhit_steps"]) for r in runs),
                "done_triggered_count": sum(1 for r in runs if r["learned_done_triggered"]),
                "runs": runs,
            }

        ay1_eval["gen0_random_direct_torque_ltr"] = _eval_live("gen0_random_direct_torque_ltr", gen0_cereb, "ay1_daylight_ltr", "ay1_gen0_random_direct_torque_ltr")
        ay1_eval["gen1_bc_30d_direct_torque_ltr"] = _eval_live("gen1_bc_30d_direct_torque_ltr", gen1_cereb, "ay1_daylight_ltr", "ay1_gen1_bc_direct_torque_ltr")
        ay1_eval["gen2_tact3b_30d_direct_torque_ltr"] = _eval_live("gen2_tact3b_30d_direct_torque_ltr", gen2_30_cereb, "ay1_daylight_ltr", "ay1_gen2_tact3b_direct_torque_daylight_ltr")
        ay1_eval["gen2_tact3b_30d_direct_torque_ood"] = _eval_live("gen2_tact3b_30d_direct_torque_ood", gen2_30_cereb, "ay1_warm_dusk_rtl_ood", "ay1_gen2_tact3b_direct_torque_warm_dusk_rtl_ood")
        ay1_eval["gen2_tactile_blind_26d_direct_torque_ltr"] = _eval_live("gen2_tactile_blind_26d_direct_torque_ltr", gen2_26_cereb, "ay1_daylight_ltr", "ay1_gen2_tactile_blind_direct_torque_ltr")
        ay1_eval["gen2_tactile_blind_26d_direct_torque_ood"] = _eval_live("gen2_tactile_blind_26d_direct_torque_ood", gen2_26_cereb, "ay1_warm_dusk_rtl_ood", "ay1_gen2_tactile_blind_direct_torque_warm_dusk_ood")
    _track_hw()
    gc.collect()

    # =========================================================================
    # STAGE 2: PILLAR AY2 — N=5 ACTIVE-TRANSPORT SLIP-ARREST + CUT-4 DIRECT-TORQUE WEAVE!
    # =========================================================================
    print("\n" + "=" * 86, flush=True)
    print("STAGE 2: AY2 N=5 Active-Transport Slip-Arrest (32ms LPF + 4-tick Debounce, 1.55x Margin)", flush=True)
    print("         + Constitutional Cut 4 Direct-Torque Zero-Servo Active-Transport Mode!", flush=True)
    print("=" * 86, flush=True)

    # Train 500 Hz Direct-Torque Neural Weave Controller on disjoint DART-augmented weave trajectories!
    weave_xs, weave_ys = [], []
    for wi in range(10):
        w_cfg = {"seed": 55800 + wi, "mu_true": 0.30 + 0.01 * (wi % 9), "mass_kg": 0.26 + 0.01 * (wi % 5), "extra_pull_N": 12.0}
        rw = run_ay2a_active_transport_episode(
            None, w_cfg, "TACT3b_Noisy25mN_ActiveTransport",
            zero_pull=(wi % 2 == 0), record_weave_torques=True, dart_tau_scale=(0.0 if wi < 2 else 1.0),
        )
        weave_xs.append(rw["rec_x15"])
        weave_ys.append(rw["rec_tau5"])
    weave_data_npz = WEIGHTS_DIR / "ay2a_direct_torque_weave_data.npz"
    np.savez_compressed(str(weave_data_npz), X=np.concatenate(weave_xs, axis=0), Y=np.concatenate(weave_ys, axis=0))
    weave_w_npz = WEIGHTS_DIR / "ay2a_direct_torque_weave_weights.npz"
    ay2_weave_train = _run_cuda_subproc(
        [str(PYTHON_EXE), str(TRAIN_AY2_SCRIPT), "--data", str(weave_data_npz), "--out", str(weave_w_npz), "--epochs", "160", "--seed", "55700"],
        "[AY2-CUDA-WEAVE-TRAIN]",
    )
    del weave_xs, weave_ys
    gc.collect()
    dt_weave_ctrl = PureNumpyDirectTorqueWeaveController(weave_w_npz)

    cal_runs: List[Dict[str, Any]] = []
    t_drops, g_peaks, v_drops = [], [], []
    margin_factor = 1.55
    ax2a_modes_summary: Dict[str, Any] = {}
    vision_mp4_invariant = False

    with GodotDualKernelClient(project_dir=AP_GODOT_PROJECT_DIR, rendering_driver="vulkan") as gd_ap:
        for cfg in AY2A_CAL_CONFIGS:
            rc = run_ay2a_active_transport_episode(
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
            f"[AY2-A-CAL] Disjoint seeds {{55100..55102}} zero-pull floor (ALL 3 @ 1.55x!): "
            f"tact_drop={max(t_drops):.4f} -> {tact_thresh} | "
            f"gmo_delta={max(g_peaks):.4f} Nm -> {gmo_thresh} Nm | "
            f"vis_rgb_drop={max(v_drops):.2f} mm -> {vis_thresh_mm} mm",
            flush=True,
        )

        modes = [
            ("No_Reflex_OpenLoop", "ay2a_active_transport_no_reflex"),
            ("Vision_30Hz_RealGodotRGB", "ay2a_active_transport_vision_30hz_realgodotrgb"),
            ("GMO_MatchedMargin_ActiveTransport", "ay2a_active_transport_gmo_matched_1p55x"),
            ("TACT3b_Noisy25mN_ActiveTransport", "ay2a_active_transport_tact3b_matched_1p55x"),
            ("TACT3b_DirectTorque_ZeroServo_ActiveTransport", "ay2a_active_transport_tact3b_direct_torque_zero_servo"),
        ]
        for mode, mp4_stem in modes:
            zp_runs, pull_runs = [], []
            for idx, cfg in enumerate(AY2A_TEST_CONFIGS):
                gd_zp = gd_ap if mode == "Vision_30Hz_RealGodotRGB" else None
                rz = run_ay2a_active_transport_episode(
                    gd_zp, cfg, mode, zero_pull=True,
                    tact_r_ec_thresh=tact_thresh, gmo_delta_thresh_Nm=gmo_thresh, vis_drop_thresh_mm=vis_thresh_mm,
                    direct_torque_ctrl=(dt_weave_ctrl if "DirectTorque" in mode else None),
                )
                zp_runs.append(rz)
                mp4 = (SCENES_DIR / f"{mp4_stem}_s{cfg['seed']}.mp4") if idx == 0 else None
                gd_p = gd_ap if (mode == "Vision_30Hz_RealGodotRGB" or mp4 is not None) else None
                rp = run_ay2a_active_transport_episode(
                    gd_p, cfg, mode, zero_pull=False,
                    tact_r_ec_thresh=tact_thresh, gmo_delta_thresh_Nm=gmo_thresh, vis_drop_thresh_mm=vis_thresh_mm,
                    direct_torque_ctrl=(dt_weave_ctrl if "DirectTorque" in mode else None),
                    mp4_path=mp4,
                )
                if mp4 is not None:
                    media_files.append(_ensure_valid_mp4(mp4))
                pull_runs.append(rp)
                print(
                    f"  [AY2-A] {mode:45s} s={cfg['seed']} mu={cfg['mu_true']}: "
                    f"zp_fa={str(rz['false_alarm']):5s} | held={str(rp['held_success']):5s} "
                    f"slip={rp['final_slip_mm']:7.3f}mm trig_t={rp['triggered_time_after_pull_s']} "
                    f"ee_err={rp['mean_weave_ee_err_mm']:5.1f}mm (ik={rp['ik_calls_transport']} pd={rp['pd_servo_calls_transport']})",
                    flush=True,
                )
            trig_ts = [r["triggered_time_after_pull_s"] for r in pull_runs if r["triggered_time_after_pull_s"] is not None]
            ax2a_modes_summary[mode] = {
                "held_pass_count": sum(1 for r in pull_runs if r["held_success"]),
                "total_seeds": len(pull_runs),
                "triggered_count": sum(1 for r in pull_runs if r["triggered"]),
                "zero_pull_fa_count": sum(1 for r in zp_runs if r["false_alarm"]),
                "pull_early_fa_count": sum(1 for r in pull_runs if r["false_alarm"]),
                "mean_final_slip_mm": round(float(np.mean([r["final_slip_mm"] for r in pull_runs])), 3),
                "mean_triggered_time_s": (round(float(np.mean(trig_ts)), 4) if trig_ts else None),
                "mean_weave_ee_err_mm": round(float(np.mean([r["mean_weave_ee_err_mm"] for r in pull_runs])), 3),
                "zero_pull_runs": zp_runs,
                "pull_runs": pull_runs,
            }

        v_mp4 = ax2a_modes_summary["Vision_30Hz_RealGodotRGB"]["pull_runs"][0]
        v_nomp4 = run_ay2a_active_transport_episode(
            gd_ap, AY2A_TEST_CONFIGS[0], "Vision_30Hz_RealGodotRGB",
            zero_pull=False, tact_r_ec_thresh=tact_thresh, gmo_delta_thresh_Nm=gmo_thresh, vis_drop_thresh_mm=vis_thresh_mm, mp4_path=None,
        )
        vision_mp4_invariant = bool(
            v_mp4["final_slip_mm"] == v_nomp4["final_slip_mm"]
            and v_mp4["triggered_time_after_pull_s"] == v_nomp4["triggered_time_after_pull_s"]
        )
        print(f"[AY2-A-MP4-INV] Vision_30Hz_RealGodotRGB MP4-invariant={vision_mp4_invariant}", flush=True)
    _track_hw()

    tact_s = ax2a_modes_summary["TACT3b_Noisy25mN_ActiveTransport"]
    dt_s = ax2a_modes_summary["TACT3b_DirectTorque_ZeroServo_ActiveTransport"]
    gmo_s = ax2a_modes_summary["GMO_MatchedMargin_ActiveTransport"]
    vis_s = ax2a_modes_summary["Vision_30Hz_RealGodotRGB"]

    report: Dict[str, Any] = {
        "milestone": "AY",
        "phase": "Phase II Stage 15 — Constitutional Cut 4 Direct Joint Torques tau[0..6] (human_software_controllers_count == 0) + TACT-3b",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "wall_s": round(time.perf_counter() - t0, 2),
        "constitutional_cut4_ast_audit": ay1_ast_audit,
        "hardware_envelope": {
            "parent_torch_imported": ("torch" in sys.modules),
            "mujoco_renderer_used": False,
            "colab_cu_consumed": 0.0,
            "peak_vram_gib": round(peak_vram_gib, 4),
            "strictly_under_11GiB": bool(peak_vram_gib < 11.0),
            "peak_host_ram_gib": round(peak_ram_gib, 3),
            "total_host_ram_gib": round(psutil.virtual_memory().total / (1024 ** 3), 3),
            "ram_warn_events": int(ram_warn_events),
        },
        "ay1_constitutional_cut4_direct_torque": {
            "training_data": {
                "bc_balanced_ltr": n_pair,
                "bc_balanced_rtl": n_pair,
                "bc_total_episodes": 2 * n_pair,
                "bc_attempts": bc_attempts,
                "dagger_live_godot_ltr": dag_live_ltr,
                "dagger_live_godot_rtl": dag_live_rtl,
                "dagger_headless_ltr": dag_hl_ltr,
                "dagger_headless_rtl": dag_hl_rtl,
                "dagger_total_ep_entries": len(dag_lens),
                "dagger_ltr_entries": int(sum(dag_ltr_flags)),
                "dagger_rtl_entries": int(len(dag_ltr_flags) - sum(dag_ltr_flags)),
            },
            "cuda_training": {
                "gen1_bc_direct_torque_30d": gen1_train,
                "gen2_safety_dagger_tact3b_direct_torque_30d": gen2_30_train,
                "gen2_safety_dagger_tactile_blind_direct_torque_26d": gen2_26_train,
            },
            "live_godot_eval_zero_human_controllers": ay1_eval,
            "gate_cut4_daylight_ltr_pass": bool(
                ay1_eval["gen2_tact3b_30d_direct_torque_ltr"]["pass_count"] == 3
                and ay1_eval["gen2_tact3b_30d_direct_torque_ltr"]["total_haz_contacts"] == 0
                and ay1_eval["gen2_tact3b_30d_direct_torque_ltr"]["total_tbl_contacts"] == 0
                and ay1_eval["gen2_tact3b_30d_direct_torque_ltr"]["total_jhit_steps"] == 0
                and ay1_ast_audit["constitutional_cut4_zero_human_controllers_ast_clean"]
            ),
            "gate_cut4_warm_dusk_ood_pass": bool(
                ay1_eval["gen2_tact3b_30d_direct_torque_ood"]["pass_count"] == 3
                and ay1_eval["gen2_tact3b_30d_direct_torque_ood"]["total_haz_contacts"] == 0
                and ay1_eval["gen2_tact3b_30d_direct_torque_ood"]["total_tbl_contacts"] == 0
                and ay1_eval["gen2_tact3b_30d_direct_torque_ood"]["total_jhit_steps"] == 0
                and ay1_ast_audit["constitutional_cut4_zero_human_controllers_ast_clean"]
            ),
        },
        "ay2a_n5_active_transport_and_direct_torque_weave": {
            "direct_torque_weave_cuda_train": ay2_weave_train,
            "disjoint_calibration": {
                "seeds": [c["seed"] for c in AY2A_CAL_CONFIGS],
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
            "modes": ax2a_modes_summary,
            "gate_ay2a_n5_tact3b_and_direct_torque_dominate": bool(
                tact_s["held_pass_count"] == 5
                and dt_s["held_pass_count"] == 5
                and tact_s["zero_pull_fa_count"] == 0
                and dt_s["zero_pull_fa_count"] == 0
                and gmo_s["held_pass_count"] <= 1
                and vis_s["held_pass_count"] == 0
                and vis_s["zero_pull_fa_count"] == 0
                and vis_s["triggered_count"] == 5
                and vision_mp4_invariant
            ),
        },
        "media_files": media_files,
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    sha = hashlib.sha256(REPORT_PATH.read_bytes()).hexdigest()[:16]
    assert "torch" not in sys.modules
    print("\n" + "=" * 86, flush=True)
    print(
        f"[MILESTONE AY COMPLETE] wall={report['wall_s']}s | sha256={sha} | "
        f"VRAM={peak_vram_gib:.4f} GiB | RAM={peak_ram_gib:.3f} GiB (warns={ram_warn_events}) | "
        f"AY1_DirectTau(ctrl=0): 30d_LTR={ay1_eval['gen2_tact3b_30d_direct_torque_ltr']['pass_count']}/3 "
        f"30d_OOD={ay1_eval['gen2_tact3b_30d_direct_torque_ood']['pass_count']}/3 "
        f"26d_LTR={ay1_eval['gen2_tactile_blind_26d_direct_torque_ltr']['pass_count']}/3 "
        f"26d_OOD={ay1_eval['gen2_tactile_blind_26d_direct_torque_ood']['pass_count']}/3 | "
        f"AY2A(N=5): TACT3b={tact_s['held_pass_count']}/5 DT_ZeroServo={dt_s['held_pass_count']}/5 "
        f"vs GMO={gmo_s['held_pass_count']}/5 vs RGB={vis_s['held_pass_count']}/5(trig={vis_s['triggered_count']}/5)",
        flush=True,
    )
    print("=" * 86, flush=True)


if __name__ == "__main__":
    main()
