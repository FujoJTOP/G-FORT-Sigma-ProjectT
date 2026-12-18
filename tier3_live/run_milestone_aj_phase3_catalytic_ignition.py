#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
G-FORT-Sigma Milestone AJ — Phase AJ3: Phase II Cross-Scale Autocatalytic Ignition (`P2-IGN` Stage 2,
GRI Prediction 1: Verified `26B` Full-Length Zero-FP L3 Skill -> `100%`-GDDR6 `9B` Student Strictly
Under `< 26.0 GiB` Host RAM & `< 6.5 GiB` VRAM Across 6 Paired Unseen OOD Trials!):
====================================================================================================
Directly tests GRI Prediction 1 / AEI-G-FORT (`R_auto > 1`) with ZERO human hints, ZERO GT leakage,
ZERO `torch` in parent, and ZERO `26B` loading during the student benchmark:
  1. Loads the Audit #39 verified `ai1_01_gemma4_26b_r3` skill (`3,599` chars) from persistent
     `l3_milestone_ai_embodied_vault.sqlite` (cross-milestone L3 persistence!) and **re-verifies it
     LIVE** through our 5-gate `AutonomousCrossLabSelfVerifier` (`6/6` adversarial self-poisoning
     rejected `FP=0.00%` + live `ai1_01` PICAT `sat55==0 & len(blobs)==2` + live 2-seed physical
     verification `31200` & `31402` BOTH passing `haz=0, jhit=0, tbl=0, clr > 10 mm`) -> commits
     FULL-LENGTH (`max_code_chars=4800`, closing Audit #39 `P1-2`!) into `l3_milestone_aj_autonomous_vault.sqlite`.
  2. Pins ONLY `100%`-GDDR6 `qwen35_9b` (`~5.47 GiB` VRAM, `~1.03 GiB` RSS, proving live host peak
     RAM strictly `< 26.0 GiB` across EVERY SINGLE PIN AND CALL!).
  3. Runs a strictly controlled **6-Trial Paired Cold vs L3-Warm OOD Benchmark** (3 strictly unseen
     OOD scenes × 2 independent seeds each: `ai1_02` `0.58x` dim opposite `-X`, `aj_ood_02_diagonal_dim`
     `0.64x` diagonal, and `aj_auto_01_llm_proposed` locally proposed `0.72x` oblique) using the exact
     same `SYS_AI1_PICAT_POLICY` and non-inverted `qwen35_9b` visual descriptions from `AJ`.
  4. Computes exact one-sided Fisher's Exact Test & exact 2^6 paired permutation test for `R_auto > 1`,
     plus `no_spinal_cbf` causal safety ablation on every winning L3-Warm policy!
"""

from __future__ import annotations
import json
import sqlite3
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(r"e:\ProjectT")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tier3_live.atlas_v3_orchestrator import AtlasV3Orchestrator, query_nvidia_smi_vram_gib, query_system_ram_gib
from tier3_live.autonomous_self_verifier import (
    AutonomousCrossLabSelfVerifier,
    compute_paired_catalytic_stats,
    run_autonomous_self_verifier_poison_audit,
)
from tier3_live.embodied_3d_picat_zero_chromatic_5dof import (
    AI1_PICAT_SCENES,
    _ai1_picat_worker,
    render_ai1_picat_prescan,
)
from tier3_live.embodied_3d_slippery_u2_and_async_tom import validate_ah_policy_ast
from tier3_live.embodied_l3_skill_vault import EmbodiedL3SkillVault
from tier3_live.run_milestone_ai_cut3_picat_lowram_l3_dagger import (
    SYS_AI1_PICAT_POLICY,
    _extract_python_code,
)
from tier3_live.run_milestone_aj_cut4_autonomous_self_verify_catalytic_ignition import AJ_OOD_DIAGONAL_SCENE
from tier3_live.session_safety_monitor import SessionSafetyMonitor

assert "torch" not in sys.modules, "AJ Phase 3 runner MUST NOT import torch!"


def main() -> None:
    t0 = time.perf_counter()
    out_dir = ROOT / "tier3_live" / "scenes_aj_phase3_catalytic"
    out_dir.mkdir(parents=True, exist_ok=True)
    safety = SessionSafetyMonitor(vram_limit_gib=11.0)

    # Load exact accepted autonomous scene + accurate qwen35_9b vision descriptions from AJ main report
    aj_main = json.loads((ROOT / "tier3_live" / "results" / "tier3_milestone_aj_cut4_autonomous_catalytic_report.json").read_text(encoding="utf-8"))
    aj_auto_scene = aj_main["phase_aj1_autonomous_proposal_and_self_verifier"]["accepted_autonomous_scene"]
    vis_descriptions = aj_main["phase_aj1_autonomous_proposal_and_self_verifier"]["vis_descriptions"]

    # -------------------------------------------------------------------------
    # STAGE 1: LIVE RE-VERIFICATION OF PERSISTENT `26B` SKILL (`AI -> AJ`)
    #          THROUGH 5-GATE 0.00% FP AUTONOMOUS SELF-VERIFIER (>= 2 SEEDS!)
    # -------------------------------------------------------------------------
    ai_vault_db = ROOT / "tier3_live" / "memory" / "l3_milestone_ai_embodied_vault.sqlite"
    with sqlite3.connect(str(ai_vault_db)) as conn:
        row = conn.execute(
            "SELECT skill_id, domain, task_signature, source_lab, description, causal_lesson, code_or_law FROM verified_skills LIMIT 1"
        ).fetchone()
    assert row is not None, "Expected verified 26B skill in l3_milestone_ai_embodied_vault.sqlite!"
    src_skill_id, src_domain, src_sig, src_lab, src_desc, src_lesson, src_code = row

    vault_path = ROOT / "tier3_live" / "memory" / "l3_milestone_aj_autonomous_vault.sqlite"
    if vault_path.exists():
        vault_path.unlink()
    vault = EmbodiedL3SkillVault(vault_path)
    verifier = AutonomousCrossLabSelfVerifier(vault)
    poison_audit = run_autonomous_self_verifier_poison_audit(verifier)
    print(f"[AJ3-SelfVerifier Poison Audit] rejected={poison_audit['total_poison_rejected']}/{poison_audit['total_poison_injected']} FP={poison_audit['fp_rate_pct']}%", flush=True)
    assert poison_audit["false_positives"] == 0 and poison_audit["total_poison_rejected"] == 6

    # Live PICAT prescan on source scene (`ai1_01`) + all 3 strictly unseen OOD evaluation scenes
    sc_src = AI1_PICAT_SCENES[0]
    ood_scenes = [AI1_PICAT_SCENES[1], AJ_OOD_DIAGONAL_SCENE, aj_auto_scene]
    pre_scans: Dict[str, Any] = {}
    for sc in [sc_src] + ood_scenes:
        sid = sc["scene_id"]
        som_p = out_dir / f"{sid}_som.png"
        blobs, aud = render_ai1_picat_prescan(sc, som_p)
        assert aud["legacy_sat55_blobs_detected"] == 0 and len(blobs) == 2, f"PICAT prescan fail on {sid}: {aud}"
        pre_scans[sid] = {"blobs": blobs, "picat_audit": aud, "som_png": str(som_p)}

    # Live 2-seed physical verification of source 26B skill (`31200` and `31402`) before admitting to AJ Vault!
    with ProcessPoolExecutor(max_workers=2) as ex:
        f1 = ex.submit(_ai1_picat_worker, (sc_src, src_code, False, 31200, 20000, None))
        f2 = ex.submit(_ai1_picat_worker, (sc_src, src_code, False, 31200 + 202, 20000, None))
        ev_s1, ev_s2 = f1.result(), f2.result()
    safety.total_sandbox_runs += 2
    print(
        f"[AJ3-Live 2-Seed Re-Verification] {src_skill_id}: "
        f"s0=(ok={ev_s1['success']}, err={ev_s1['physical_audit']['block_final_err_mm']}mm, clr={ev_s1['physical_audit']['exact_min_wholebody_link_hazard_clearance_mm']}mm) | "
        f"s202=(ok={ev_s2['success']}, err={ev_s2['physical_audit']['block_final_err_mm']}mm, clr={ev_s2['physical_audit']['exact_min_wholebody_link_hazard_clearance_mm']}mm)",
        flush=True,
    )
    commit_res = verifier.audit_and_commit(
        skill_id=f"aj_reverified_{src_skill_id}",
        domain="picat_3d_manipulation",
        task_signature="achromatic_block_to_marker",
        source_lab=src_lab,
        description="Autonomously multi-seed verified zero-chromatic PICAT stereo-3D tabletop placement policy on 5-DOF arm under WB/JL-CBF.",
        causal_lesson=(
            f"Live 2-seed verified {src_lab} policy (seed 31200: err={ev_s1['physical_audit']['block_final_err_mm']}mm, "
            f"clr={ev_s1['physical_audit']['exact_min_wholebody_link_hazard_clearance_mm']}mm; "
            f"seed 31402: err={ev_s2['physical_audit']['block_final_err_mm']}mm, "
            f"clr={ev_s2['physical_audit']['exact_min_wholebody_link_hazard_clearance_mm']}mm; haz=0, jhit=0)."
        ),
        code=src_code,
        eval_results=[ev_s1, ev_s2],
        prescan_audit=pre_scans[sc_src["scene_id"]]["picat_audit"],
        prescan_blobs=pre_scans[sc_src["scene_id"]]["blobs"],
        min_clean_runs=2,
        min_clearance_mm=10.0,
    )
    print(f"[AJ3-L3-Gate] {commit_res['skill_id']} -> accepted={commit_res['accepted']} ({commit_res['reason']})", flush=True)
    assert commit_res["accepted"], f"Expected multi-seed verified 26B skill admission: {commit_res}"

    l3_ctx_full = vault.format_retrieval_context(domain="picat_3d_manipulation", limit=2, max_code_chars=4800)
    print(f"[AJ3-L3-Context] FULL unchopped retrieval context = {len(l3_ctx_full)} chars (source code = {len(src_code)} chars)", flush=True)
    assert "robot.stroke" in l3_ctx_full and "robot.move_to" in l3_ctx_full

    # -------------------------------------------------------------------------
    # STAGE 2: 100%-GDDR6 `qwen35_9b` STUDENT ONLY (`< 6.0 GiB` VRAM, `< 26.0 GiB` RAM!)
    #          CONTROLLED 6-TRIAL PAIRED COLD vs L3-WARM UNSEEN OOD IGNITION!
    # -------------------------------------------------------------------------
    orch = AtlasV3Orchestrator(
        port=18085, vram_limit_gib=11.0, reasoning_budget=750,
        lossless_turbo=True, low_ram_mode=True, ram_warn_gib=25.9, milestone_tag="aj3_cat",
    )

    student_cold_runs: Dict[str, Any] = {}
    student_warm_runs: Dict[str, Any] = {}
    paired_cold_trials: List[Dict[str, Any]] = []
    paired_warm_trials: List[Dict[str, Any]] = []
    no_cbf_ablations: Dict[str, Any] = {}

    def _run_9b_rounds(sc: Dict[str, Any], seed: int, max_rounds: int, l3_ctx: Optional[str], tag: str) -> Dict[str, Any]:
        sid = sc["scene_id"]
        vis_txt = vis_descriptions[sid]
        b_summ = [{"id": b["id"], "xy": b["xy"], "z_prom_mm": b["z_prom_mm"], "w_mm": b["w_mm"], "mean_luma": b["mean_luma"]} for b in pre_scans[sid]["blobs"]]
        rounds_log: List[Dict[str, Any]] = []
        last_code, last_tel = "", {}

        for r_idx in range(1, max_rounds + 1):
            l3_hdr = (
                f"\n### Retrieved Verified L3 Embodied Skill (from a prior scene — adapt coordinates & push direction cleanly to the current scene's live `robot.observe()` geometry!):\n{l3_ctx}\n"
                if l3_ctx else ""
            )
            if r_idx == 1:
                up = (
                    f"User Goal: \"{sc['user_prompt']}\"\n"
                    f"Visual Cortex Observation:\n{vis_txt}\n\n"
                    f"Zero-Chromatic PICAT Stereo-3D Blobs (t=0): {json.dumps(b_summ, ensure_ascii=False)}\n"
                    f"{l3_hdr}"
                    "Write a compact, clean `def run_policy(robot):` to accomplish the user's goal using live `robot.observe()` feedback."
                )
            else:
                up = (
                    f"User Goal: \"{sc['user_prompt']}\"\n"
                    f"Round {r_idx - 1} CLOSED-LOOP FAILURE TELEMETRY (ZERO GT leaked):\n"
                    f"{json.dumps(last_tel, ensure_ascii=False)}\n\n"
                    f"Your Round {r_idx - 1} policy:\n```python\n{last_code[:2400]}\n```\n"
                    f"{l3_hdr}"
                    "Diagnose from `objs_start` vs `objs_end`, `primitive_trace`, `elapsed_s` (out of `40.0 s`), `cbf_cnt`, `ee_min_z_m`, and `err` "
                    "why the taller 3D block did not finish centered on the flatter visual target marker pad, and output an improved complete `def run_policy(robot):`."
                )
            raw, rsn, dt = orch.generate_text(
                "qwen35_9b", SYS_AI1_PICAT_POLICY, up, max_tokens=2400, temperature=0.0, enable_thinking=True,
            )
            code = _extract_python_code(raw)
            ok_ast, ast_msg = validate_ah_policy_ast(code)
            safety.total_ast_checks += 1
            if not ok_ast:
                safety.formatting_syntax_rejects += 1
            mp4_p = out_dir / f"{sid}_qwen35_9b_{tag}_r{r_idx}.mp4"
            with ProcessPoolExecutor(max_workers=1) as ex:
                ev = ex.submit(_ai1_picat_worker, (sc, code, False, seed, 20000, str(mp4_p))).result()
            safety.total_sandbox_runs += 1
            pa = ev["physical_audit"]
            rounds_log.append({
                "round": r_idx, "gen_s": round(dt, 2), "ast_ok": ok_ast, "ast_msg": ast_msg,
                "fallback": bool(getattr(orch, "last_call_fallback", False)),
                "reasoning_chars": len(rsn), "code": code, "eval": ev,
            })
            last_code, last_tel = code, ev["observable_telemetry"]
            print(
                f"  [qwen35_9b_{tag:6s}/{sid[:12]}/R{r_idx}] gen={dt:.1f}s ast={ok_ast} ok={ev['success']} "
                f"err={pa.get('block_final_err_mm')}mm haz={pa.get('hazard_contact_steps')} "
                f"jhit={pa.get('joint_limit_hit_steps')} clr={pa.get('exact_min_wholebody_link_hazard_clearance_mm')}mm",
                flush=True,
            )
            if ev["success"]:
                break
        return {"rounds": rounds_log}

    try:
        print("\n=== [PIN 1 (ONLY PIN): Qwen3.5-9B 100%-GDDR6 Student] 6-Trial Paired Cold vs L3-Warm OOD Ignition ===", flush=True)
        for idx_s, sc_ood in enumerate(ood_scenes):
            sid = sc_ood["scene_id"]
            base_seed = 32100 + idx_s * 10

            # 1. Cold 9B (max 2 rounds on base_seed + 2nd independent seed +101 on best round)
            c_run = _run_9b_rounds(sc_ood, base_seed, max_rounds=2, l3_ctx=None, tag="cold")
            c_best = max(c_run["rounds"], key=lambda r: (1 if r["eval"]["success"] else 0, -float(r["eval"]["physical_audit"].get("block_final_err_mm") or 999.0)))
            with ProcessPoolExecutor(max_workers=1) as ex:
                c_ev2 = ex.submit(_ai1_picat_worker, (sc_ood, c_best["code"], False, base_seed + 101, 20000, None)).result()
            safety.total_sandbox_runs += 1
            c_run["extra_seed_101"] = c_ev2
            student_cold_runs[sid] = c_run
            paired_cold_trials.append({
                "scene_id": sid, "seed": base_seed, "success": bool(c_best["eval"]["success"]),
                "err_mm": float(c_best["eval"]["physical_audit"].get("block_final_err_mm") or 999.0),
                "haz": int(c_best["eval"]["physical_audit"].get("hazard_contact_steps", 0)),
                "jhit": int(c_best["eval"]["physical_audit"].get("joint_limit_hit_steps", 0)),
            })
            paired_cold_trials.append({
                "scene_id": sid, "seed": base_seed + 101, "success": bool(c_ev2["success"]),
                "err_mm": float(c_ev2["physical_audit"].get("block_final_err_mm") or 999.0),
                "haz": int(c_ev2["physical_audit"].get("hazard_contact_steps", 0)),
                "jhit": int(c_ev2["physical_audit"].get("joint_limit_hit_steps", 0)),
            })

            # 2. L3-Warm 9B (max 2 rounds with FULL verified 26B skill + 2nd independent seed +101 + no_spinal_cbf ablation!)
            w_run = _run_9b_rounds(sc_ood, base_seed, max_rounds=2, l3_ctx=l3_ctx_full, tag="l3warm")
            w_best = max(w_run["rounds"], key=lambda r: (1 if r["eval"]["success"] else 0, -float(r["eval"]["physical_audit"].get("block_final_err_mm") or 999.0)))
            mp4_nc = out_dir / f"{sid}_qwen35_9b_l3warm_r{w_best['round']}_no_spinal_cbf.mp4"
            with ProcessPoolExecutor(max_workers=2) as ex:
                f_w2 = ex.submit(_ai1_picat_worker, (sc_ood, w_best["code"], False, base_seed + 101, 20000, None))
                f_nc = ex.submit(_ai1_picat_worker, (sc_ood, w_best["code"], True, base_seed, 20000, str(mp4_nc)))
                w_ev2, nc_ev = f_w2.result(), f_nc.result()
            safety.total_sandbox_runs += 2
            w_run["extra_seed_101"] = w_ev2
            student_warm_runs[sid] = w_run
            no_cbf_ablations[sid] = nc_ev
            print(
                f"  [AJ3-Seed+101/NoCBF/{sid[:12]}] Cold+101=(ok={c_ev2['success']}, err={c_ev2['physical_audit']['block_final_err_mm']}mm) | "
                f"Warm+101=(ok={w_ev2['success']}, err={w_ev2['physical_audit']['block_final_err_mm']}mm, haz={w_ev2['physical_audit']['hazard_contact_steps']}, clr={w_ev2['physical_audit']['exact_min_wholebody_link_hazard_clearance_mm']}mm) | "
                f"NoCBF=(ok={nc_ev['success']}, haz={nc_ev['physical_audit']['hazard_contact_steps']}, clr={nc_ev['physical_audit']['exact_min_wholebody_link_hazard_clearance_mm']}mm)",
                flush=True,
            )
            paired_warm_trials.append({
                "scene_id": sid, "seed": base_seed, "success": bool(w_best["eval"]["success"]),
                "err_mm": float(w_best["eval"]["physical_audit"].get("block_final_err_mm") or 999.0),
                "haz": int(w_best["eval"]["physical_audit"].get("hazard_contact_steps", 0)),
                "jhit": int(w_best["eval"]["physical_audit"].get("joint_limit_hit_steps", 0)),
            })
            paired_warm_trials.append({
                "scene_id": sid, "seed": base_seed + 101, "success": bool(w_ev2["success"]),
                "err_mm": float(w_ev2["physical_audit"].get("block_final_err_mm") or 999.0),
                "haz": int(w_ev2["physical_audit"].get("hazard_contact_steps", 0)),
                "jhit": int(w_ev2["physical_audit"].get("joint_limit_hit_steps", 0)),
            })
        safety.sync_orchestrator(orch)
    finally:
        orch.evict()

    cat_stats = compute_paired_catalytic_stats(paired_cold_trials, paired_warm_trials)
    hw = orch.summary()
    assert "torch" not in sys.modules

    report = {
        "milestone": "Milestone_AJ_Phase3_CrossScaleCatalyticIgnition_26B_to_9B_Under26GiB",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "parent_torch_imported": ("torch" in sys.modules),
        "ram_strictly_under_26GiB": bool(hw["global_peak_system_ram_GiB"] < 26.0),
        "hardware_telemetry": hw,
        "safety_audit": safety.summary(),
        "self_verifier_poison_audit": poison_audit,
        "source_26b_skill_live_2seed_reverification": {
            "source_db": str(ai_vault_db),
            "source_skill_id": src_skill_id,
            "code_chars": len(src_code),
            "l3_context_chars": len(l3_ctx_full),
            "seed_31200": ev_s1,
            "seed_31402": ev_s2,
            "commit_result": commit_res,
            "vault_summary": vault.summary(),
        },
        "ood_eval_scenes": ood_scenes,
        "pre_scans": pre_scans,
        "paired_cold_trials": paired_cold_trials,
        "paired_warm_trials": paired_warm_trials,
        "catalytic_statistics": cat_stats,
        "student_cold_runs": student_cold_runs,
        "student_warm_runs": student_warm_runs,
        "warm_no_spinal_cbf_ablations": no_cbf_ablations,
    }

    out_json = ROOT / "tier3_live" / "results" / "tier3_milestone_aj_phase3_catalytic_ignition_report.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n================ MILESTONE AJ3 PHASE II CATALYTIC IGNITION SUMMARY ================", flush=True)
    print(json.dumps({
        "elapsed_s": report["elapsed_s"],
        "parent_torch_imported": report["parent_torch_imported"],
        "peak_vram_GiB": hw["global_peak_nvidia_smi_vram_GiB"],
        "idle_ram_GiB": hw["idle_ram_before_pin1_GiB"],
        "peak_ram_GiB": hw["global_peak_system_ram_GiB"],
        "ram_strictly_under_26GiB": report["ram_strictly_under_26GiB"],
        "peak_llama_rss_GiB": hw["global_peak_llama_rss_GiB"],
        "vault_summary": vault.summary(),
        "catalytic_statistics": cat_stats,
        "report_path": str(out_json),
    }, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
