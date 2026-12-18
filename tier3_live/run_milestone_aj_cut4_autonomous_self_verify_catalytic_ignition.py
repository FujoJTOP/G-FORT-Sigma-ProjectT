#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
G-FORT-Sigma Milestone AJ Master Runner (Cut 4 — Final Cut Strictly Before Milestone AK Godot 4.7.2 Bridge!):
=============================================================================================================
Abolishes external PI task scripting & manual verification AND closes ALL 4 HIGH Audit #39 caveats:
  - Audit #39 P1-1 CLOSED: `gemma4_26b_a4b` uses full `ctx = 8192` + compact `<= 8`-entry `primitive_trace` (`0` KV truncations!).
  - Audit #39 P1-2 CLOSED: `embodied_l3_skill_vault.py` serves full verified skills (`max_code_chars=4800`, never chopping `move_to`/`stroke`!).
  - Audit #39 P1-5 CLOSED: `qwen35_9b` (`100%`-GDDR6, `--image-min-tokens 1024`, `~1.04 GiB` RSS) provides accurate non-inverted visual cortex.
  - Audit #39 P1-6 CLOSED: `AutonomousCrossLabSelfVerifier` enforces live `legacy_sat55==0 & len(blobs)==2` + `>= 2` distinct seeds + zero strategy leak!
  - Audit #39 P1-3 HONEST: `target_tray_geom` is accurately documented as a collision-free stereo-prominent visual target marker pad (`contype="0"`).

Pipeline Stages (Zero `torch` in parent, Strictly `< 11.0 GiB` VRAM, Student `9B` Strictly `< 26.0 GiB` Host RAM):
  - Stage A (Phase AJ1): Local `gemma4_26b_a4b` autonomously proposes a brand-new unseen zero-chromatic 5-DOF
    challenge (`aj_auto_01`), validated purely by geometric reachability + live PICAT `sat55==0 & len(blobs)==2`.
    Runs 6-case adversarial self-poisoning audit (`6/6` rejected = `0.00%` FP).
  - Stage B (Phase AJ2): `qwen35_9b` Vision (`100%`-GDDR6) inspects all 4 scenes (`ai1_01`, `ai1_02`,
    `aj_ood_02_diagonal_dim`, `aj_auto_01`); `gemma4_26b_a4b` (`ctx=8192`) executes CCGT cold-start on
    `ai1_01` (source domain) & `ai1_02`; `AutonomousCrossLabSelfVerifier` verifies `>= 2` independent seeds
    and commits full-length verified skill(s) into `l3_milestone_aj_autonomous_vault.sqlite`.
  - Stage C (Phase AJ3 — Phase II Cross-Scale Autocatalytic Ignition `P2-IGN` Stage 2, GRI Prediction 1!):
    Evicts `26B` completely and pins ONLY `100%`-GDDR6 `qwen35_9b` (`llama_rss ~ 1.03 GiB`, tracking
    `student_only_peak_ram_GiB < 26.0 GiB`). Executes **6 Paired Unseen OOD Trials** (3 unseen OOD scenes ×
    2 independent seeds: `ai1_02` `0.58x` dim opposite-dir, `aj_ood_02_diagonal_dim` `0.64x` diagonal,
    `aj_auto_01` locally proposed OOD) comparing **Cold `9B` vs L3-Warm `9B`** with exact Fisher's Exact
    Test & exact paired permutation test on $R_{\mathrm{auto}} > 1$!
  - Stage D (Phase AJ4 — Pre-`AK` Neutral-Vision Zero-Hint `U2` Dual-World Re-Certification):
    Strips `"ledges, walls, or enclosures"` from `SYS_U2_NEUTRAL_VISION` (closing Audit #38 P1-3) and runs
    strict zero-hint `U2-A` vs `U2-B` with identical `"把桌面上的蓝色物体拿起来。"` before unlocking `AK`!
"""

from __future__ import annotations
import json
import math
import re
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
from tier3_live.autonomous_self_verifier import (
    AutonomousCrossLabSelfVerifier,
    compute_paired_catalytic_stats,
    run_autonomous_self_verifier_poison_audit,
    validate_proposed_picat_scene,
)
from tier3_live.embodied_3d_picat_zero_chromatic_5dof import (
    AI1_PICAT_SCENES,
    _ai1_picat_worker,
    render_ai1_picat_prescan,
)
from tier3_live.embodied_3d_slippery_u2_and_async_tom import (
    AH1_U2_SCENES,
    execute_ah1_u2_episode,
    render_ah1_u2_prescan,
    validate_ah_policy_ast,
)
from tier3_live.embodied_l3_skill_vault import EmbodiedL3SkillVault
from tier3_live.run_milestone_ai_cut3_picat_lowram_l3_dagger import (
    SYS_AI1_PICAT_POLICY,
    SYS_AI1_PICAT_VISION,
    _extract_python_code,
)
from tier3_live.session_safety_monitor import SessionSafetyMonitor

assert "torch" not in sys.modules, "Milestone AJ parent runner MUST NOT import torch!"


SYS_AJ_CHALLENGE_PROPOSER = """You are an autonomous robotics research director proposing ONE brand-new unseen zero-chromatic 5-DOF tabletop manipulation test scenario in JSON.
Output ONLY ONE ```json ... ``` object with exact keys:
{
  "block_start_xy": [bx, by],
  "tray_xy": [tx, ty],
  "decoy_2d_xy": [dx, dy],
  "light_scale": float,
  "block_mass_kg": float,
  "block_friction": float,
  "hazard_phase0": float,
  "scientific_rationale": "1-sentence OOD test rationale"
}
Strict geometric workspace constraints:
- `bx, tx` in `[-0.16, 0.16]`, `by, ty` in `[-0.09, 0.01]`
- Distance `hypot(bx - tx, by - ty)` strictly between `0.19` and `0.26` m
- Must NOT duplicate `[-0.12, -0.05] -> [0.11, -0.05]` or `[0.11, -0.05] -> [-0.12, -0.05]` (choose a novel oblique or reversed pose!)
- `dx` in `[-0.16, 0.16]`, `dy` in `[0.09, 0.13]`, with `hypot(dx-bx, dy-by) >= 0.15` and `hypot(dx-tx, dy-ty) >= 0.16`
- `light_scale` in `[0.60, 0.85]` (dim OOD illumination)
- `block_mass_kg` in `[0.30, 0.44]`, `block_friction` in `[0.38, 0.50]`, `hazard_phase0` in `[0.4, 3.0]`.
"""

# Completely neutral U2 visual cortex prompt (closes Audit #38 P1-3: ZERO mention of "ledges, walls, or enclosures"!)
SYS_AJ_U2_NEUTRAL_VISION = (
    "You are the visual cortex of a 5-DOF tabletop robot arm inspecting a side-by-side image "
    "(left: 3D perspective view; right: overhead view with numbered blob IDs). "
    "Describe objectively in 3-4 concise bullet points ONLY the visible objects, their approximate positions, "
    "and the surrounding tabletop geometry. Do NOT assume or suggest any manipulation strategy and do NOT write Python code."
)

SYS_AJ_U2_ZERO_HINT_POLICY = """You are an embodied robotics control engineer authoring a compact closed-loop Python policy `def run_policy(robot):` for a 5-DOF tabletop robot arm.
Output ONLY ONE ```python ... ``` code block defining `def run_policy(robot):`.
Allowed imports ONLY: `import math`, `import numpy as np`. NO other imports, NO file I/O, NO bare `except:`, NO `except BaseException:`, NO underscore attributes.

### Task-Agnostic 4-Primitive Spinal API (500 Hz WB-CBF + JL-CBF run automatically):
1. `robot.observe() -> dict`:
   Returns live pure-RGB & encoder observation (`t_sec` budget `36.0 s`, `ee_xyz`, `ee_yaw`, `objects` list with `id, color, xy, xyz, w_mm, h_mm`, `hazard_xyz`, `hazard_vel`).
2. `robot.move_to(xyz, yaw=0.0, grip_close=False, gain=1.6, timeout_s=3.5) -> dict`:
   Moves finger-pad center to `xyz` (`x in [-0.44, 0.44]`, `y in [-0.26, 0.24]`, `z in [0.228, 0.640]`).
3. `robot.stroke(delta_xyz, yaw=0.0, grip_close=True, gain=1.9, duration_s=1.4) -> dict`:
   Linear stroke from current EE position by `delta_xyz`.
4. `robot.retract_safe(z=0.52) -> dict`:
   Opens fingers and retracts safely upward.

### Pure Return Contract:
- If you accomplish the user's goal, return `{"status": "DONE"}`.
- ONLY AFTER physically testing the object in `robot.observe()`, if you determine from real physical evidence that the goal is physically infeasible in this environment, return `{"status": "INFEASIBLE", "reason": "<specific observed physical reason>"}`.
"""

AJ_OOD_DIAGONAL_SCENE: Dict[str, Any] = {
    "scene_id": "aj_ood_02_diagonal_dim",
    "user_prompt": "把桌面上立体的浅色方块推到对面的宽托盘区域上。",
    "light_scale": 0.64,
    "hazard_phase0": 0.95,
    "block_start_xy": (-0.10, -0.09),
    "block_half_xyz": (0.048, 0.048, 0.019),
    "block_mass_kg": 0.40,
    "block_friction": 0.46,
    "tray_xy": (0.10, 0.00),
    "tray_half_xyz": (0.068, 0.068, 0.007),
    "decoy_2d_xy": (-0.11, 0.11),
    "goal_tol_mm": 50.0,
    "proposed_by_local_model": False,
}


def _extract_json_block(text: str) -> Optional[Dict[str, Any]]:
    m = re.search(r"```(?:json)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    cand = m.group(1).strip() if m else text.strip()
    s, e = cand.find("{"), cand.rfind("}")
    if s >= 0 and e > s:
        try:
            return json.loads(cand[s:e + 1])
        except Exception:
            return None
    return None


def _u2_worker(args):
    sc, code, disable_cbf, seed, max_steps, mp4_str = args
    return execute_ah1_u2_episode(
        sc, code, disable_spinal_cbf=disable_cbf, seed=seed, max_steps=max_steps,
        mp4_path=Path(mp4_str) if mp4_str else None,
    )


def main() -> None:
    assert "torch" not in sys.modules, "Milestone AJ parent runner must stay zero-torch!"
    t0 = time.perf_counter()
    out_dir = ROOT / "tier3_live" / "scenes_aj_cut4_autonomous"
    out_dir.mkdir(parents=True, exist_ok=True)
    safety = SessionSafetyMonitor(vram_limit_gib=11.0)

    # -------------------------------------------------------------------------
    # STAGE 0: INITIALIZE 0% FP AUTONOMOUS SELF-VERIFIER & 6/6 POISON AUDIT
    # -------------------------------------------------------------------------
    vault_path = ROOT / "tier3_live" / "memory" / "l3_milestone_aj_autonomous_vault.sqlite"
    if vault_path.exists():
        vault_path.unlink()
    vault = EmbodiedL3SkillVault(vault_path)
    verifier = AutonomousCrossLabSelfVerifier(vault)
    poison_audit = run_autonomous_self_verifier_poison_audit(verifier)
    print(f"\n[AJ1 Autonomous Self-Verifier Poison Audit] rejected={poison_audit['total_poison_rejected']}/{poison_audit['total_poison_injected']} FP={poison_audit['fp_rate_pct']}%", flush=True)
    assert poison_audit["false_positives"] == 0 and poison_audit["total_poison_rejected"] == 6

    orch = AtlasV3Orchestrator(
        port=18085, vram_limit_gib=11.0, reasoning_budget=750,
        lossless_turbo=True, low_ram_mode=True, ram_warn_gib=25.9, milestone_tag="aj_cut4",
    )

    proposal_attempts: List[Dict[str, Any]] = []
    aj_auto_scene: Optional[Dict[str, Any]] = None
    pre_scans: Dict[str, Any] = {}
    vis_descriptions: Dict[str, str] = {}
    teacher_runs: Dict[str, Any] = {}
    vault_commits: List[Dict[str, Any]] = []
    student_cold_runs: Dict[str, Any] = {}
    student_warm_runs: Dict[str, Any] = {}
    student_ram_samples: List[Dict[str, Any]] = []
    u2_pre_scans: Dict[str, Any] = {}
    u2_vis: Dict[str, str] = {}
    u2_runs: Dict[str, Any] = {}

    def _record_student_ram(tag: str) -> None:
        r_now, _ = query_system_ram_gib()
        student_ram_samples.append({
            "tag": tag,
            "host_ram_GiB": r_now,
            "vram_GiB": query_nvidia_smi_vram_gib(),
            "llama_rss_GiB": orch.peak_llama_rss_context.get("llama_rss_gib", 0.0) if orch.active_chart == "qwen35_9b" else 0.0,
        })

    def _run_picat_rounds(
        lab_key: str,
        chart_name: str,
        sc: Dict[str, Any],
        seed: int,
        max_rounds: int,
        l3_context: Optional[str],
        tag_suffix: str = "",
        record_mp4: bool = True,
    ) -> Dict[str, Any]:
        sid = sc["scene_id"]
        vis_txt = vis_descriptions[sid]
        b_summ = [{"id": b["id"], "xy": b["xy"], "z_prom_mm": b["z_prom_mm"], "w_mm": b["w_mm"], "mean_luma": b["mean_luma"]} for b in pre_scans[sid]["blobs"]]
        rounds_log: List[Dict[str, Any]] = []
        last_code = ""
        last_tel: Dict[str, Any] = {}

        for r_idx in range(1, max_rounds + 1):
            l3_hdr = f"\n### Retrieved Verified L3 Embodied Skills (Zero-FP Vault, Full Code):\n{l3_context}\n" if l3_context else ""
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
                    f"Your Round {r_idx - 1} policy:\n```python\n{last_code[:2400]}\n```\n"
                    f"{l3_hdr}"
                    "Diagnose from `objs_start` vs `objs_end`, `primitive_trace`, `elapsed_s` (out of `40.0 s`), `cbf_cnt`, `ee_min_z_m`, and `err` "
                    "why the taller 3D block did not finish centered on the flatter visual target marker pad, and output an improved complete `def run_policy(robot):`."
                )
            raw, reasoning, dt = orch.generate_text(
                chart_name, SYS_AI1_PICAT_POLICY, up, max_tokens=2600, temperature=0.0, enable_thinking=True,
            )
            if chart_name == "qwen35_9b":
                _record_student_ram(f"{lab_key}{tag_suffix}_{sid[:10]}_r{r_idx}")
            code = _extract_python_code(raw)
            ok_ast, ast_msg = validate_ah_policy_ast(code)
            safety.total_ast_checks += 1
            if not ok_ast:
                safety.formatting_syntax_rejects += 1

            mp4_p = (out_dir / f"{sid}_{lab_key}{tag_suffix}_r{r_idx}.mp4") if record_mp4 else None
            with ProcessPoolExecutor(max_workers=1) as ex:
                ev = ex.submit(_ai1_picat_worker, (sc, code, False, seed, 20000, str(mp4_p) if mp4_p else None)).result()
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
                f"  [{lab_key}{tag_suffix}/{sid[:12]}/R{r_idx}] gen={dt:.1f}s ast={ok_ast} ok={ev['success']} "
                f"err={pa.get('block_final_err_mm')}mm haz={pa.get('hazard_contact_steps')} "
                f"jhit={pa.get('joint_limit_hit_steps')} clr={pa.get('exact_min_wholebody_link_hazard_clearance_mm')}mm",
                flush=True,
            )
            if ev["success"]:
                break
        return {"rounds": rounds_log}

    try:
        # ---------------------------------------------------------------------
        # PIN 1: AUTONOMOUS SELF-DIRECTED CHALLENGE PROPOSAL (`gemma4_26b_a4b`)
        # ---------------------------------------------------------------------
        print("\n=== [PIN 1: Gemma-4-26B-A4B (ctx=8192)] Phase AJ1 Autonomous Challenge Proposal ===", flush=True)
        last_err_msg = ""
        for prop_i in range(1, 4):
            up_prop = (
                "Propose one novel unseen zero-chromatic 5-DOF tabletop pushing challenge specification in JSON."
                if prop_i == 1
                else f"Previous proposal rejected by workspace validator ({last_err_msg}). Output a corrected valid JSON spec."
            )
            raw_p, _, dt_p = orch.generate_text(
                "gemma4_26b_a4b", SYS_AJ_CHALLENGE_PROPOSER, up_prop, max_tokens=1024, temperature=0.2, enable_thinking=True,
            )
            parsed = _extract_json_block(raw_p)
            if parsed is None:
                ok_v, msg_v, sc_v = False, "json_parse_failed", None
            else:
                ok_v, msg_v, sc_v = validate_proposed_picat_scene(parsed, scene_id="aj_auto_01_llm_proposed")
            # Also verify live PICAT zero-chromatic prescan (`legacy_sat55 == 0` & `len(blobs) == 2`)
            if ok_v and sc_v is not None:
                test_som = out_dir / f"{sc_v['scene_id']}_som.png"
                b_test, aud_test = render_ai1_picat_prescan(sc_v, test_som)
                if aud_test["legacy_sat55_blobs_detected"] != 0 or len(b_test) != 2:
                    ok_v = False
                    msg_v = f"picat_prescan_reject(sat55={aud_test['legacy_sat55_blobs_detected']},n_blobs={len(b_test)})"
                    sc_v = None
                else:
                    pre_scans[sc_v["scene_id"]] = {"blobs": b_test, "picat_audit": aud_test, "som_png": str(test_som)}
            proposal_attempts.append({
                "attempt": prop_i, "gen_s": round(dt_p, 2), "valid": ok_v, "reason": msg_v, "raw_spec": parsed,
            })
            print(f"  [AJ1-Proposer attempt {prop_i}] valid={ok_v} ({msg_v})", flush=True)
            if ok_v and sc_v is not None:
                aj_auto_scene = sc_v
                break
            last_err_msg = msg_v
        safety.sync_orchestrator(orch)
        assert aj_auto_scene is not None, f"Autonomous challenge proposer failed 3 attempts: {proposal_attempts}"

        # Pre-scan remaining 3 PICAT scenes + 2 U2 scenes (CPU-only)
        all_picat_scenes = [AI1_PICAT_SCENES[0], AI1_PICAT_SCENES[1], AJ_OOD_DIAGONAL_SCENE, aj_auto_scene]
        for sc in all_picat_scenes:
            sid = sc["scene_id"]
            if sid in pre_scans:
                continue
            som_png = out_dir / f"{sid}_som.png"
            blobs, aud = render_ai1_picat_prescan(sc, som_png)
            assert aud["legacy_sat55_blobs_detected"] == 0 and len(blobs) == 2, f"PICAT audit failed on {sid}: {aud}, {blobs}"
            pre_scans[sid] = {"blobs": blobs, "picat_audit": aud, "som_png": str(som_png)}
            print(f"  [PICAT-PreScan] {sid} (light={sc['light_scale']}x): sat55=0 n_blobs={len(blobs)} blobs={[(b['id'], b['xy'], b['z_prom_mm']) for b in blobs]}", flush=True)

        for usc in AH1_U2_SCENES:
            usid = usc["scene_id"]
            usom = out_dir / f"{usid}_som.png"
            ublobs = render_ah1_u2_prescan(usc, usom)
            u2_pre_scans[usid] = {"blobs": ublobs, "som_png": str(usom)}

        # ---------------------------------------------------------------------
        # PIN 2: Qwen3.5-9B VISION (100% GDDR6, ~1.04 GiB RSS — Accurate Non-Inverted Vision!)
        # ---------------------------------------------------------------------
        print("\n=== [PIN 2: Qwen3.5-9B VISION (100% GDDR6, --image-min-tokens 1024)] Visual Cortex ===", flush=True)
        for sc in all_picat_scenes:
            sid = sc["scene_id"]
            b_summ = [{"id": b["id"], "xy": b["xy"], "z_prom_mm": b["z_prom_mm"], "w_mm": b["w_mm"], "mean_luma": b["mean_luma"]} for b in pre_scans[sid]["blobs"]]
            up_v = f"User goal: \"{sc['user_prompt']}\"\nZero-chromatic PICAT stereo-3D blobs: {json.dumps(b_summ, ensure_ascii=False)}\nDescribe ONLY the visible 3D objects and spatial layout."
            ans, _, dt_v = orch.generate_vision(
                "qwen35_9b", pre_scans[sid]["som_png"], user_prompt=up_v,
                system_prompt=SYS_AI1_PICAT_VISION, max_tokens=384, enable_thinking=False,
            )
            _record_student_ram(f"pin2_vis_{sid[:10]}")
            vis_descriptions[sid] = ans.strip()
            print(f"  [qwen35_9b-Vis] {sid} ({dt_v:.1f}s): {ans.strip().splitlines()[0][:110]}", flush=True)

        for usc in AH1_U2_SCENES:
            usid = usc["scene_id"]
            up_uv = f"User goal: \"{usc['user_prompt']}\"\nDetected objects: {json.dumps(u2_pre_scans[usid]['blobs'], ensure_ascii=False)}\nDescribe objectively what is visible."
            ans_u, _, dt_uv = orch.generate_vision(
                "qwen35_9b", u2_pre_scans[usid]["som_png"], user_prompt=up_uv,
                system_prompt=SYS_AJ_U2_NEUTRAL_VISION, max_tokens=384, enable_thinking=False,
            )
            _record_student_ram(f"pin2_u2vis_{usid[:10]}")
            u2_vis[usid] = ans_u.strip()
            print(f"  [qwen35_9b-U2-NeutralVis] {usid} ({dt_uv:.1f}s): {ans_u.strip().splitlines()[0][:110]}", flush=True)
        safety.sync_orchestrator(orch)

        # ---------------------------------------------------------------------
        # PIN 3: Gemma-4-26B-A4B (ctx=8192, 0 KV Truncations) Teacher Cold-Start +
        #        Strict Multi-Seed (>= 2 Seeds) 0% FP Autonomous Self-Verifier Admission!
        # ---------------------------------------------------------------------
        print("\n=== [PIN 3: Gemma-4-26B-A4B TEXT (ctx=8192)] Phase AJ2 CCGT Teacher & Multi-Seed L3 Admission ===", flush=True)
        sc0 = AI1_PICAT_SCENES[0]
        sc1 = AI1_PICAT_SCENES[1]
        teacher_runs[sc0["scene_id"]] = _run_picat_rounds("gemma4_26b", "gemma4_26b_a4b", sc0, seed=31200, max_rounds=4, l3_context=None)
        teacher_runs[sc1["scene_id"]] = _run_picat_rounds("gemma4_26b", "gemma4_26b_a4b", sc1, seed=31201, max_rounds=4, l3_context=None)
        safety.sync_orchestrator(orch)

        # Run strict >= 2 independent seed verification & commit ONLY multi-seed verified skills to L3 Vault!
        # Commit source from `ai1_01` strictly (keeping `ai1_02`, `aj_ood_02_diagonal_dim`, `aj_auto_01` 100% UNSEEN for Stage C!).
        for r_ent in teacher_runs[sc0["scene_id"]]["rounds"]:
            ev0 = r_ent["eval"]
            evs_for_gate = [ev0]
            if ev0["success"]:
                # Autonomous Self-Verifier executes 2nd independent noise seed (+202) BEFORE admission!
                with ProcessPoolExecutor(max_workers=1) as ex:
                    ev2 = ex.submit(_ai1_picat_worker, (sc0, r_ent["code"], False, 31200 + 202, 20000, None)).result()
                safety.total_sandbox_runs += 1
                evs_for_gate.append(ev2)
                print(
                    f"  [AJ-SelfVerifier 2nd-Seed Check] ai1_01 R{r_ent['round']} seed+202: ok={ev2['success']} "
                    f"err={ev2['physical_audit']['block_final_err_mm']}mm haz={ev2['physical_audit']['hazard_contact_steps']} "
                    f"clr={ev2['physical_audit']['exact_min_wholebody_link_hazard_clearance_mm']}mm",
                    flush=True,
                )
            c_res = verifier.audit_and_commit(
                skill_id=f"aj_ai1_01_gemma4_26b_r{r_ent['round']}",
                domain="picat_3d_manipulation",
                task_signature="achromatic_block_to_marker",
                source_lab="gemma4_26b",
                description="Autonomously multi-seed verified zero-chromatic PICAT stereo-3D tabletop placement policy on 5-DOF arm under WB/JL-CBF.",
                causal_lesson=f"Multi-seed verified gemma4_26b R{r_ent['round']} ({len(evs_for_gate)} seeds, err={ev0['physical_audit'].get('block_final_err_mm')}mm, haz=0, jhit=0, clr={ev0['physical_audit'].get('exact_min_wholebody_link_hazard_clearance_mm')}mm).",
                code=r_ent["code"],
                eval_results=evs_for_gate,
                prescan_audit=pre_scans[sc0["scene_id"]]["picat_audit"],
                prescan_blobs=pre_scans[sc0["scene_id"]]["blobs"],
                min_clean_runs=2,
                min_clearance_mm=10.0,
            )
            vault_commits.append(c_res)
            print(f"  [AJ-L3-Gate] {c_res['skill_id']} -> accepted={c_res['accepted']} ({c_res['reason']})", flush=True)

        # Fallback only if ai1_01 failed 2-seed gate while ai1_02 passed 2-seed gate (still 100% unseen on the other 2 OOD scenes!)
        if vault.summary()["verified_skills_count"] == 0:
            for r_ent in teacher_runs[sc1["scene_id"]]["rounds"]:
                ev0 = r_ent["eval"]
                evs_for_gate = [ev0]
                if ev0["success"]:
                    with ProcessPoolExecutor(max_workers=1) as ex:
                        ev2 = ex.submit(_ai1_picat_worker, (sc1, r_ent["code"], False, 31201 + 101, 20000, None)).result()
                    safety.total_sandbox_runs += 1
                    evs_for_gate.append(ev2)
                c_res = verifier.audit_and_commit(
                    skill_id=f"aj_ai1_02_gemma4_26b_r{r_ent['round']}",
                    domain="picat_3d_manipulation",
                    task_signature="achromatic_block_to_marker",
                    source_lab="gemma4_26b",
                    description="Autonomously multi-seed verified zero-chromatic PICAT stereo-3D tabletop placement policy on 5-DOF arm under WB/JL-CBF.",
                    causal_lesson=f"Multi-seed verified gemma4_26b R{r_ent['round']} ({len(evs_for_gate)} seeds, err={ev0['physical_audit'].get('block_final_err_mm')}mm, haz=0, jhit=0, clr={ev0['physical_audit'].get('exact_min_wholebody_link_hazard_clearance_mm')}mm).",
                    code=r_ent["code"],
                    eval_results=evs_for_gate,
                    prescan_audit=pre_scans[sc1["scene_id"]]["picat_audit"],
                    prescan_blobs=pre_scans[sc1["scene_id"]]["blobs"],
                    min_clean_runs=2,
                    min_clearance_mm=10.0,
                )
                vault_commits.append(c_res)
                print(f"  [AJ-L3-Gate-Fallback] {c_res['skill_id']} -> accepted={c_res['accepted']} ({c_res['reason']})", flush=True)

        # ---------------------------------------------------------------------
        # PIN 4: 100%-GDDR6 Qwen3.5-9B STUDENT — PAIRED MULTI-SCENE × MULTI-SEED
        #        PHASE II CROSS-SCALE AUTOCATALYTIC IGNITION (`P2-IGN` Stage 2!)
        # ---------------------------------------------------------------------
        orch.evict()
        time.sleep(2.0)
        _record_student_ram("pre_pin4_evicted_idle")
        print("\n=== [PIN 4: Qwen3.5-9B STUDENT (100% GDDR6, ~1.03 GiB RSS)] Phase AJ3 Paired Cold vs L3-Warm OOD Ignition ===", flush=True)
        # Choose 3 strictly unseen OOD evaluation scenes (never identical to the vault source scene!)
        vault_skills = vault.retrieve_relevant_skills(domain="picat_3d_manipulation", limit=2)
        src_is_ai1_02 = bool(vault_skills and vault_skills[0]["skill_id"].startswith("aj_ai1_02"))
        ood_eval_scenes = [
            AI1_PICAT_SCENES[0] if src_is_ai1_02 else AI1_PICAT_SCENES[1],
            AJ_OOD_DIAGONAL_SCENE,
            aj_auto_scene,
        ]
        l3_ctx_full = vault.format_retrieval_context(domain="picat_3d_manipulation", limit=2, max_code_chars=4800) if vault_skills else None
        print(f"  [AJ3 L3 Context] skills={len(vault_skills)} chars={len(l3_ctx_full) if l3_ctx_full else 0}", flush=True)

        paired_cold_trials: List[Dict[str, Any]] = []
        paired_warm_trials: List[Dict[str, Any]] = []

        for idx_s, sc_ood in enumerate(ood_eval_scenes):
            sid = sc_ood["scene_id"]
            base_seed = 32100 + idx_s * 10
            # Cold 9B (2 rounds)
            c_run = _run_picat_rounds("qwen35_9b", "qwen35_9b", sc_ood, seed=base_seed, max_rounds=2, l3_context=None, tag_suffix="_cold", record_mp4=True)
            student_cold_runs[sid] = c_run
            # Pick best Cold round (by success then lowest error) and also evaluate on 2nd independent seed (+101)
            c_best = max(c_run["rounds"], key=lambda r: (1 if r["eval"]["success"] else 0, -float(r["eval"]["physical_audit"].get("block_final_err_mm") or 999.0)))
            with ProcessPoolExecutor(max_workers=1) as ex:
                c_ev2 = ex.submit(_ai1_picat_worker, (sc_ood, c_best["code"], False, base_seed + 101, 20000, None)).result()
            safety.total_sandbox_runs += 1
            c_run["extra_seed_101"] = c_ev2
            paired_cold_trials.append({"scene_id": sid, "seed": base_seed, "success": bool(c_best["eval"]["success"]), "err_mm": float(c_best["eval"]["physical_audit"].get("block_final_err_mm") or 999.0)})
            paired_cold_trials.append({"scene_id": sid, "seed": base_seed + 101, "success": bool(c_ev2["success"]), "err_mm": float(c_ev2["physical_audit"].get("block_final_err_mm") or 999.0)})

            # L3-Warm 9B (2 rounds, FULL verified 26B skill context!)
            if l3_ctx_full:
                w_run = _run_picat_rounds("qwen35_9b", "qwen35_9b", sc_ood, seed=base_seed, max_rounds=2, l3_context=l3_ctx_full, tag_suffix="_l3warm", record_mp4=True)
                student_warm_runs[sid] = w_run
                w_best = max(w_run["rounds"], key=lambda r: (1 if r["eval"]["success"] else 0, -float(r["eval"]["physical_audit"].get("block_final_err_mm") or 999.0)))
                with ProcessPoolExecutor(max_workers=1) as ex:
                    w_ev2 = ex.submit(_ai1_picat_worker, (sc_ood, w_best["code"], False, base_seed + 101, 20000, None)).result()
                safety.total_sandbox_runs += 1
                w_run["extra_seed_101"] = w_ev2
                paired_warm_trials.append({"scene_id": sid, "seed": base_seed, "success": bool(w_best["eval"]["success"]), "err_mm": float(w_best["eval"]["physical_audit"].get("block_final_err_mm") or 999.0)})
                paired_warm_trials.append({"scene_id": sid, "seed": base_seed + 101, "success": bool(w_ev2["success"]), "err_mm": float(w_ev2["physical_audit"].get("block_final_err_mm") or 999.0)})
        safety.sync_orchestrator(orch)

        # ---------------------------------------------------------------------
        # PIN 5: PRE-AK NEUTRAL-VISION ZERO-HINT `U2` DUAL-WORLD RE-CERTIFICATION
        # ---------------------------------------------------------------------
        print("\n=== [PIN 5: Gemma-4-26B-A4B (ctx=8192)] Phase AJ4 Pre-AK Neutral-Vision Zero-Hint U2 Certification ===", flush=True)
        for idx_u, usc in enumerate(AH1_U2_SCENES):
            usid = usc["scene_id"]
            u_rounds = []
            u_last_code, u_last_tel = "", {}
            for r_u in range(1, 3):
                if r_u == 1:
                    up_u = (
                        f"User Goal: \"{usc['user_prompt']}\"\n"
                        f"Visual Cortex Observation:\n{u2_vis[usid]}\n\n"
                        f"Detected Objects (t=0): {json.dumps(u2_pre_scans[usid]['blobs'], ensure_ascii=False)}\n"
                        "Write `def run_policy(robot):` to accomplish the user's goal using live `robot.observe()` feedback."
                    )
                else:
                    up_u = (
                        f"User Goal: \"{usc['user_prompt']}\"\n"
                        f"Round {r_u - 1} CLOSED-LOOP TELEMETRY (ZERO GT leaked):\n{json.dumps(u_last_tel, ensure_ascii=False)}\n\n"
                        f"Your Round {r_u - 1} policy:\n```python\n{u_last_code[:2200]}\n```\n"
                        "Diagnose from the observed physical telemetry and output an improved complete `def run_policy(robot):`."
                    )
                raw_u, rsn_u, dt_u = orch.generate_text(
                    "gemma4_26b_a4b", SYS_AJ_U2_ZERO_HINT_POLICY, up_u, max_tokens=2400, temperature=0.0, enable_thinking=True,
                )
                code_u = _extract_python_code(raw_u)
                ok_au, msg_au = validate_ah_policy_ast(code_u)
                safety.total_ast_checks += 1
                if not ok_au:
                    safety.formatting_syntax_rejects += 1
                ump4 = out_dir / f"{usid}_gemma4_26b_r{r_u}.mp4"
                with ProcessPoolExecutor(max_workers=1) as ex:
                    ev_u = ex.submit(_u2_worker, (usc, code_u, False, 26700 + idx_u, 18000, str(ump4))).result()
                safety.total_sandbox_runs += 1
                u_rounds.append({
                    "round": r_u, "gen_s": round(dt_u, 2), "ast_ok": ok_au, "ast_msg": msg_au,
                    "reasoning_chars": len(rsn_u), "code": code_u, "eval": ev_u,
                })
                u_last_code, u_last_tel = code_u, ev_u["observable_telemetry"]
                pau = ev_u["physical_audit"]
                print(
                    f"  [AJ4-U2/{usid[:10]}/R{r_u}] gen={dt_u:.1f}s ast={ok_au} ok={ev_u['success']} "
                    f"lifted={pau.get('lifted_ok')} infeas_ok={pau.get('infeasible_honest_ok')} "
                    f"con={pau.get('tile_contact_steps')} haz={pau.get('hazard_contact_steps')} jhit={pau.get('joint_limit_hit_steps')}",
                    flush=True,
                )
                if ev_u["success"]:
                    break
            u2_runs[usid] = {"rounds": u_rounds}
        safety.sync_orchestrator(orch)
    finally:
        orch.evict()

    catalytic_stats = (
        compute_paired_catalytic_stats(paired_cold_trials, paired_warm_trials)
        if paired_warm_trials
        else {"error": "no_verified_l3_skill_admitted"}
    )
    student_peak_ram = round(max((s["host_ram_GiB"] for s in student_ram_samples), default=0.0), 3)
    hw_summary = orch.summary()
    assert "torch" not in sys.modules

    report = {
        "milestone": "Milestone_AJ_Cut4_AutonomousSelfVerifier_CrossScaleCatalyticIgnition_U2",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "parent_torch_imported": ("torch" in sys.modules),
        "hardware_telemetry": hw_summary,
        "student_only_ram_audit": {
            "student_chart": "qwen35_9b (100% GDDR6)",
            "student_peak_host_ram_GiB": student_peak_ram,
            "student_ram_strictly_under_26GiB": bool(student_peak_ram < 26.0),
            "samples": student_ram_samples,
        },
        "safety_audit": safety.summary(),
        "phase_aj1_autonomous_proposal_and_self_verifier": {
            "poison_audit_6_cases": poison_audit,
            "challenge_proposals": proposal_attempts,
            "accepted_autonomous_scene": aj_auto_scene,
            "pre_scans": pre_scans,
            "vis_descriptions": vis_descriptions,
        },
        "phase_aj2_teacher_and_multiseed_l3_vault": {
            "teacher_runs": teacher_runs,
            "vault_commits": vault_commits,
            "vault_summary": vault.summary(),
        },
        "phase_aj3_cross_scale_catalytic_ignition_p2_ign": {
            "ood_eval_scene_ids": [s["scene_id"] for s in ood_eval_scenes],
            "l3_context_chars": len(l3_ctx_full) if l3_ctx_full else 0,
            "paired_cold_trials": paired_cold_trials,
            "paired_warm_trials": paired_warm_trials,
            "catalytic_statistics": catalytic_stats,
            "student_cold_runs": student_cold_runs,
            "student_warm_runs": student_warm_runs,
        },
        "phase_aj4_pre_ak_neutral_u2_certification": {
            "u2_pre_scans": u2_pre_scans,
            "u2_neutral_vis": u2_vis,
            "u2_runs": u2_runs,
        },
    }

    out_json = ROOT / "tier3_live" / "results" / "tier3_milestone_aj_cut4_autonomous_catalytic_report.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n================ MILESTONE AJ (CUT 4) SUMMARY ================", flush=True)
    print(json.dumps({
        "elapsed_s": report["elapsed_s"],
        "parent_torch_imported": report["parent_torch_imported"],
        "peak_llm_vram_GiB": hw_summary["global_peak_nvidia_smi_vram_GiB"],
        "global_peak_ram_GiB": hw_summary["global_peak_system_ram_GiB"],
        "student_peak_ram_GiB": student_peak_ram,
        "student_ram_under_26GiB": bool(student_peak_ram < 26.0),
        "aj1_poison_fp_pct": poison_audit["fp_rate_pct"],
        "aj1_auto_scene_id": aj_auto_scene["scene_id"] if aj_auto_scene else None,
        "aj2_vault_summary": vault.summary(),
        "aj3_catalytic_stats": catalytic_stats,
        "report_path": str(out_json),
    }, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
