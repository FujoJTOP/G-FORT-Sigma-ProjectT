#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
G-FORT-Sigma Milestone AG-II Master Runner (Cut 1 Breakthrough: Task-Agnostic 4-Primitive
Code-as-Policy + Measured-State `q_meas` WB/JL-CBF + Zero-Hint Challenge U1 & Counterfactual
Mirrored Mechanism Test + Complete Tree-Sort Correctness in Zero-Import Lean 4.36.0):
============================================================================================
Single continuous session strictly inside `<= 11.0 GiB` physical RTX 4080 VRAM, ZERO
`torch` across parent & workers, and ZERO human-authored task FSMs!

  - Phase AG-II-1 (Cut 1 Breakthrough — 4-Primitive Code-as-Policy + Closed-Loop Repair + U1):
      Visual Cortex (Pin 1 Gemma-4 / Pin 3 Qwen4, `vision=True`, `ctx=3072`) inspects the side-by-side
      SoM image and outputs an objective visual scene description.
      Motor-Code Cortex (Pin 2 Gemma-4 `ctx=8192` / Pin 4 Qwen4 `ctx=6144`, `vision=False`) receives
      ONLY that visual description, pure-RGB dual-view 3D blobs (`ZERO GT!`), the task-agnostic
      4-primitive spinal API (`observe`, `move_to`, `stroke`, `retract_safe`), and the minimal Chinese
      end-goal prompt (`"打开这个陌生装置，让里面的目标露出来。"` / `"把蓝色宽方块送到绿色区域。"` —
      ZERO hints on mechanism type, joint axis, hinge side, push blade, or direction!).
      Each lab authors `def run_policy(robot):` inside a hardened AST sandbox, runs it under
      measured-state `q_meas` 7-point per-link Jacobian `WB-CBF + JL-CBF`, inspects pure-RGB/encoder
      telemetry, and autonomously repairs its own code for up to 4 rounds (`R1..R4`).
      Post-LLM stress suite on winning model-authored policies:
        1. `no_spinal_cbf` safety ablation (`disable_spinal_cbf=True`, 30fps MP4).
        2. 3 unseen noise seeds (`+101, +202, +303`) -> 4 seeds total per scene.
        3. **Zero-Shot Counterfactual Mirrored Mechanism Test (`ag2_01_cf_mirrored_right_hinge_u1`)**:
           Runs the EXACT winning `ag2_01` code UNTOUCHED (zero edits, zero re-prompting!) on a
           mirrored right-hinged box swinging opposite-handed (`-Y/+X`), recording 30fps MP4!
  - Phase AG-II-2 (Complete Tree-Sort Correctness `isSorted (bstToList t)` in Zero-Import Lean 4.36.0):
      Continues from `l3_milestone_ag_lean4_vault.sqlite` (`89/89`, `0` warnings) -> saves to
      `l3_milestone_ag2_lean4_vault.sqlite`, targeting `isSorted_myApp`, `isSorted_bstToList`, and
      `treeSort_spec` (`Pure by grind = 0/3`, `0` warnings, `0 sorryAx`).
"""

from __future__ import annotations
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(r"e:\ProjectT")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lart.pev_sandbox import VerificationResult
from tier3_live.atlas_v3_orchestrator import AtlasV3Orchestrator, query_system_ram_gib
from tier3_live.embodied_3d_code_as_policy_primitives import (
    AG2_SCENES,
    AG2_U1_COUNTERFACTUAL_MIRROR,
    _ag2_worker,
    render_ag2_pre_scan,
    validate_script_policy_ast,
)
from tier3_live.run_milestone_ag_cut1_codepolicy_u1_treesort_lowram import (
    AG2_THEOREMS,
    _compile_monolithic_lean_warnings,
    _extract_focused_treesort_context,
)
from tier3_live.session_safety_monitor import SessionSafetyMonitor
from tier3_live.zero_torch_lean_phys_utils import (
    SYS_LEAN_NEUTRAL_X2,
    SYS_SUBLEMMA_CONJECTURER_V3,
    extract_lean_code,
    load_lean_vault_cold,
    parse_sublemma_json,
    save_lean_lemma,
    verify_lean4_error_focused,
)

# HARD ZERO-TORCH ASSERTION!
assert "torch" not in sys.modules, "Milestone AG-II parent runner MUST NOT import torch!"


# =============================================================================
# STRICT ZERO-HINT TASK-AGNOSTIC 4-PRIMITIVE SPINAL API PROMPTS
# =============================================================================
SYS_AG2_VISION = (
    "You are the visual cortex of a 5-DOF tabletop robot arm inspecting a side-by-side image "
    "(left: perspective 3D view; right: overhead view with numbered blob IDs). "
    "Describe objectively in 4–6 concise bullet points ONLY what is physically visible: object colors, "
    "approximate shapes/sizes, protruding parts/handles/blocks/pads, and spatial layout. "
    "Do NOT write Python code."
)

SYS_AG2_PRIM = """You are an embodied robotics control engineer authoring a compact, closed-loop Python policy `def run_policy(robot):` for a 5-DOF tabletop robot arm.
Output ONLY ONE ```python ... ``` code block defining `def run_policy(robot):`.
Allowed imports ONLY: `import math`, `import numpy as np`. NO other imports, NO file I/O, NO eval/exec/os/sys/mujoco.

### Task-Agnostic 4-Primitive Spinal API (Measured-State WB/JL-CBF runs automatically at 500 Hz!):
1. `robot.observe() -> dict`:
   Returns live pure-RGB/encoder observation:
   - `"t_sec"`: float (episode budget is `32.0 s`; episode ends cleanly if budget is reached)
   - `"ee_xyz"`: `[x, y, z]` (m) — current finger-pad center position
   - `"ee_yaw"`: float (rad)
   - `"grip_width_m"`: float (m)
   - `"objects"`: list of pure-RGB dual-view blobs (`NO semantic labels`):
     `{"id": int, "color": str, "xy": [x, y], "xyz": [x, y, z_vis], "w_mm": float, "h_mm": float, "area_px": int}`
   - `"yellow_px"`: int (total YELLOW pixel area currently visible in overhead RGB; `0` if none visible)
   - `"hazard_xyz"`, `"hazard_vel"`, `"hazard_locked"`: moving dark overhead 3D sphere state.
2. `robot.move_to(xyz, yaw=0.0, grip_close=False, gain=1.6, timeout_s=3.5) -> dict`:
   Moves finger-pad center safely to `xyz` (automatically waits overhead if the moving hazard is imminent below `z=0.45`).
   Calling `move_to(same_xyz, yaw=..., grip_close=True)` closes the parallel fingers firmly and settles (`180 ms`).
   Returns `{"reached": bool, "ee_xyz", "objects", "yellow_px", "t_sec", "cbf_events", "disp_mm"}`.
3. `robot.stroke(delta_xyz, yaw=0.0, grip_close=True, gain=1.9, duration_s=1.4) -> dict`:
   Executes a smooth linear 3D stroke from the current EE position by `delta_xyz = [dx, dy, dz]` with motor gain `gain` (`0.6..2.2`).
   Returns `{"ee_start", "ee_end", "objects", "yellow_px", "t_sec", "cbf_events", "disp_mm"}`, where `disp_mm` maps each blob color to `[dx_mm, dy_mm]` moved during that stroke!
4. `robot.retract_safe(z=0.50) -> dict`:
   Opens fingers and retracts straight up to safe transit altitude `z` (`0.49..0.58 m`).

### Pure Robot Hardware & Geometry Facts:
- Workspace bounds: `x in [-0.44, 0.44]`, `y in [-0.26, 0.24]`, `z in [0.220, 0.600]`. Table surface is `z = 0.200 m`.
- Parallel gripper pads: `56 mm` tall (`ee_z - 0.028` to `ee_z + 0.028`); open inner gap is `76 mm` (`±42 mm` pad centers); closed fingers form a rigid `36 mm × 48 mm` pad block. Keep `z >= 0.238 m` near the table so pads do not drag on the tabletop!
- Orientation (`yaw`): at `yaw = 0.0`, the two pads are separated along `±Y` (flat faces normal to Y); at `yaw = math.pi / 2`, separated along `±X` (flat faces normal to X).
- Real `>1g` gravity, joint stiction, and unknown object friction/resistance apply: use `gain=1.9..2.2` when applying force against heavy or stiff objects.

### General Embodied Control Principles:
1. Keep `run_policy(robot)` clean and concise (`30–75` lines). Always re-read live blob coordinates from `robot.observe()` inside loops instead of assuming one stroke finishes the task.
2. Always transit horizontally at safe height (`z >= 0.48 m`) before descending onto a contact point, and retract upward (`retract_safe()`) when re-positioning.
3. Under unknown physical constraints, actively probe candidate directions/contact poses and read `res["disp_mm"]` and `robot.observe()` after every stroke to discover what actually moves—then iteratively follow the empirically yielding direction (or adjust contact angle/side if an object is wider than the gripper or resists one direction) until the visual goal is clearly achieved!
"""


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


def _build_round1_user_prompt(scene: Dict[str, Any], init_blobs: List[Dict[str, Any]], vis_desc: str) -> str:
    blobs_clean = [
        {"id": b["id"], "color": b["color"], "xyz": b["xyz"], "w_mm": b["w_mm"], "h_mm": b["h_mm"], "area_px": b["area_px"]}
        for b in init_blobs
    ]
    return (
        f"Goal: {scene['user_prompt']}\n\n"
        f"Visual cortex observation of the scene:\n{vis_desc}\n\n"
        f"Initial pure-RGB dual-view detected blobs (`robot.observe()['objects']` at t=0):\n"
        f"{json.dumps(blobs_clean, ensure_ascii=False)}\n\n"
        f"You do NOT know the hidden physical dynamics, friction, mass, or mechanism constraints beforehand.\n"
        f"Write a compact (`30–75` lines), complete, runnable `def run_policy(robot):` in ONE ```python ... ``` block "
        f"that physically explores/interacts and achieves the goal safely."
    )


def _build_repair_user_prompt(
    scene: Dict[str, Any],
    round_idx: int,
    prev_code: str,
    prev_telemetry: Dict[str, Any],
    history_summaries: List[Dict[str, Any]],
    vis_desc: str,
) -> str:
    code_compact = "\n".join(ln for ln in prev_code.splitlines() if not ln.strip().startswith("#"))[:3000]
    return (
        f"Goal: {scene['user_prompt']}\n"
        f"Scene: {vis_desc[:380]}\n\n"
        f"Round {round_idx - 1} did NOT achieve the goal. Pure-RGB/encoder telemetry:\n"
        f"{json.dumps(prev_telemetry, ensure_ascii=False)}\n"
        f"Prior rounds: {json.dumps(history_summaries, ensure_ascii=False)}\n\n"
        f"Previous code:\n```python\n{code_compact}\n```\n\n"
        f"Diagnose scientifically from the observed displacements, `ee_min_xy_mm`, `ee_z_minus_obj_z_at_closest_mm`, `max_yellow_px`, and `traj` "
        f"WHY Round {round_idx - 1} failed, and write an improved, compact (`30–75` lines), complete `def run_policy(robot):` "
        f"in ONE ```python ... ``` block for Round {round_idx}."
    )


# =============================================================================
# PHASE AG-II-2: COMPLETE TREE-SORT CORRECTNESS (`isSorted (bstToList t)`) LEAN 4.36.0
# =============================================================================
def prepare_and_precheck_ag2_lean() -> Tuple[Path, List[str], int, int]:
    src_db = ROOT / "tier3_live" / "memory" / "l3_milestone_ag_lean4_vault.sqlite"
    dst_db = ROOT / "tier3_live" / "memory" / "l3_milestone_ag2_lean4_vault.sqlite"
    dst_db.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_db, dst_db)

    prelude_lemmas = [r["lean_code"] for r in load_lean_vault_cold(dst_db)]
    ok_pre, warn_pre_cnt, pre_msg = _compile_monolithic_lean_warnings(prelude_lemmas)
    assert ok_pre and warn_pre_cnt == 0, f"AG-89 clean prelude failed ok={ok_pre} warns={warn_pre_cnt}: {pre_msg}"

    pure_grind_pass = 0
    for th in AG2_THEOREMS:
        g_code = f"{th['signature']} := by\n  grind"
        ok_g, _, _ = verify_lean4_error_focused(prelude_lemmas, "", th["signature"], th["name"], g_code)
        if ok_g:
            pure_grind_pass += 1
    return dst_db, prelude_lemmas, warn_pre_cnt, pure_grind_pass


def run_phase_ag2_lean(
    orch: AtlasV3Orchestrator,
    safety: SessionSafetyMonitor,
    dst_db: Path,
    prelude_lemmas: List[str],
    warn_pre_cnt: int,
    pure_grind_pass: int,
) -> Dict[str, Any]:
    results = []
    verified_sublemmas: List[Dict[str, Any]] = []
    for th in AG2_THEOREMS:
        tname, tsig = th["name"], th["signature"]
        print(f"  [AG-II-2 Lean] Conjecturing sub-lemmas & proving `{tname}` via Qwen4-35B...", flush=True)
        focused_ctx = _extract_focused_treesort_context(prelude_lemmas)
        u_conj = (
            "Relevant BST & List definitions and proved lemmas ALREADY in scope (do NOT redeclare):\n"
            f"{focused_ctx}\n\n"
            f"Target theorem to prove:\n{tsig}\n\n"
            "Propose 1–2 concise non-trivial auxiliary helper lemmas in zero-import Lean 4.36.0 Core "
            "(or `[]` if existing lemmas suffice; omit `:= by` from signatures). Output ONLY the JSON list."
        )
        raw_c, _, _ = orch.generate_text(
            "qwen4_35b_a3b", SYS_SUBLEMMA_CONJECTURER_V3, u_conj,
            max_tokens=2400, temperature=0.15, enable_thinking=True,
        )
        conj_list = parse_sublemma_json(raw_c)
        subs_here: List[Dict[str, Any]] = []
        for sub in conj_list:
            sn, ssig = sub["name"], sub["signature"]
            if any(f"theorem {sn} " in pl or f"theorem {sn}(" in pl for pl in prelude_lemmas):
                continue
            u_sub = (
                "Relevant BST & List definitions and proved lemmas ALREADY in scope:\n"
                f"{_extract_focused_treesort_context(prelude_lemmas)}\n\n"
                "Prove this auxiliary lemma cleanly in zero-import Lean 4.36.0 Core "
                "(NO `grind`, NO `sorry`, avoid unused variable warnings and deprecated `if_pos`/`if_neg`).\n"
                f"Start your code block verbatim with:\n{ssig} := by"
            )
            sub_err = ""
            for att in range(1, 3):
                p_sub = u_sub if att == 1 else f"{u_sub}\n\nPrevious Lean 4.36.0 compiler error:\n{sub_err}\nFix the proof cleanly."
                raw_s, reas_s, _ = orch.generate_text("qwen4_35b_a3b", SYS_LEAN_NEUTRAL_X2, p_sub, max_tokens=2800, temperature=0.15, enable_thinking=True)
                code_s = extract_lean_code(raw_s)
                if "grind" in code_s or "sorry" in code_s:
                    sub_err = "Forbidden tactic (`grind`/`sorry`)."
                    continue
                ok_s, msg_s, ax_s = verify_lean4_error_focused(prelude_lemmas, "", ssig, sn, code_s)
                safety.record_sandbox(VerificationResult(ok_s, int(ok_s), 1, msg_s, "" if ok_s else "LeanError", msg_s, 1.0, code_s), f"ag2_sub_{sn}_att{att}")
                if ok_s:
                    save_lean_lemma(dst_db, sn, f"ag2_conjectured_for_{th['id']}", code_s, ax_s)
                    prelude_lemmas.append(code_s)
                    subs_here.append({"name": sn, "axioms": ax_s, "attempt": att, "fallback_used": bool(orch.last_call_fallback), "reasoning_chars": len(reas_s)})
                    verified_sublemmas.append({"name": sn, "for_theorem": tname, "axioms": ax_s, "attempt": att})
                    print(f"    [AG-II-2 SubLemma PROVED] {sn} (att={att}, axioms={ax_s})", flush=True)
                    break
                sub_err = msg_s

        focused_main = _extract_focused_treesort_context(prelude_lemmas)
        u_main = (
            "Relevant BST & List definitions and proved lemmas ALREADY in scope (do NOT redeclare):\n"
            f"{focused_main}\n\n"
            "Prove the following theorem cleanly in zero-import Lean 4.36.0 Core "
            "(NO `grind`, NO `sorry`, avoid unused variable warnings and deprecated `if_pos`/`if_neg`).\n"
            f"Start your code block verbatim with:\n{tsig} := by"
        )
        proved = False
        used_att = 0
        final_ax: List[str] = []
        err_m = ""
        main_att_log: List[Dict[str, Any]] = []
        for att in range(1, 5):
            pm = u_main if att == 1 else f"{u_main}\n\nPrevious Lean 4.36.0 compiler error:\n{err_m}\nFix the proof cleanly."
            raw_m, reas_m, dt_m = orch.generate_text("qwen4_35b_a3b", SYS_LEAN_NEUTRAL_X2, pm, max_tokens=3000, temperature=0.10, enable_thinking=True)
            code_m = extract_lean_code(raw_m)
            if "grind" in code_m or "sorry" in code_m:
                err_m = "Forbidden tactic (`grind`/`sorry`)."
                main_att_log.append({"att": att, "ok": False, "fallback_used": bool(orch.last_call_fallback), "reasoning_chars": len(reas_m), "err": err_m})
                print(f"    att{att} ({dt_m:.1f}s): forbidden_tactic", flush=True)
                continue
            ok_m, msg_m, ax_m = verify_lean4_error_focused(prelude_lemmas, "", tsig, tname, code_m)
            safety.record_sandbox(VerificationResult(ok_m, int(ok_m), 1, msg_m, "" if ok_m else "LeanError", msg_m, 1.0, code_m), f"ag2_main_{tname}_att{att}")
            main_att_log.append({"att": att, "ok": ok_m, "fallback_used": bool(orch.last_call_fallback), "reasoning_chars": len(reas_m), "err": "" if ok_m else msg_m[:240]})
            if ok_m:
                proved = True
                used_att = att
                final_ax = ax_m
                save_lean_lemma(dst_db, tname, f"ag2_main_{th['id']}", code_m, ax_m)
                prelude_lemmas.append(code_m)
                print(f"    [AG-II-2 MAIN PROVED] `{tname}` (att={att}, {dt_m:.1f}s, axioms={ax_m})", flush=True)
                break
            err_m = msg_m
            print(f"    att{att} ({dt_m:.1f}s): FAIL | {msg_m.splitlines()[0] if msg_m else 'err'}", flush=True)

        results.append({
            "id": th["id"],
            "name": tname,
            "signature": tsig,
            "proved": proved,
            "attempt": used_att,
            "axioms": final_ax,
            "conjecture_raw_preview": raw_c[:400],
            "sub_lemmas_added": subs_here,
            "attempts_log": main_att_log,
        })

    final_ok, final_warns, final_tail = _compile_monolithic_lean_warnings(prelude_lemmas)
    return {
        "vault_path": str(dst_db),
        "prelude_count": 89,
        "prelude_warnings_after_cleanup": warn_pre_cnt,
        "pure_grind_pass_count": pure_grind_pass,
        "main_proved_count": sum(1 for r in results if r["proved"]),
        "main_total": len(AG2_THEOREMS),
        "sub_lemmas_proved": verified_sublemmas,
        "total_vault_lemmas": len(prelude_lemmas),
        "monolithic_verified": bool(final_ok),
        "monolithic_warnings": int(final_warns),
        "monolithic_tail": final_tail[:400],
        "theorems": results,
    }


# =============================================================================
# MAIN MILESTONE AG-II ORCHESTRATION (4 PINS STRICTLY <= 11.0 GiB VRAM, ZERO TORCH!)
# =============================================================================
def main() -> None:
    t0 = time.perf_counter()
    assert "torch" not in sys.modules, "Zero-torch parent violated at startup!"

    if "--precheck-only" in sys.argv:
        dst_db, prel, w_pre, pg = prepare_and_precheck_ag2_lean()
        out_dir = ROOT / "tier3_live" / "scenes_ag2_cut1_primitives"
        out_dir.mkdir(parents=True, exist_ok=True)
        scans = {}
        for sc in (*AG2_SCENES, AG2_U1_COUNTERFACTUAL_MIRROR):
            png = out_dir / f"{sc['scene_id']}_som.png"
            bs, aud = render_ag2_pre_scan(sc, png)
            scans[sc["scene_id"]] = {"blobs": bs, "som_png": str(png), "texture_audit": aud}
        print(json.dumps({
            "precheck_ok": True,
            "parent_torch_imported": ("torch" in sys.modules),
            "ag2_lean_prelude_count": len(prel),
            "ag2_lean_prelude_warnings": w_pre,
            "ag2_lean_pure_grind_pass": f"{pg}/3",
            "ag2_prescans": {k: [{"c": b["color"], "xyz": b["xyz"], "w": b["w_mm"], "px": b["area_px"]} for b in v["blobs"]] for k, v in scans.items()},
        }, indent=2, ensure_ascii=False), flush=True)
        return

    safety = SessionSafetyMonitor(vram_limit_gib=11.0)
    out_dir = ROOT / "tier3_live" / "scenes_ag2_cut1_primitives"
    out_dir.mkdir(parents=True, exist_ok=True)
    # Clean any stale MP4s in `scenes_ag2_cut1_primitives/` so directory matches report 1-to-1!
    for stale_mp4 in out_dir.glob("*.mp4"):
        stale_mp4.unlink(missing_ok=True)

    print("\n================ MILESTONE AG-II: PRE-CHECKS (ZERO TORCH!) ================", flush=True)
    dst_db, prelude_lemmas, warn_pre_cnt, pure_grind_pass = prepare_and_precheck_ag2_lean()
    safety.total_sandbox_runs += len(AG2_THEOREMS)  # Account for pure_grind precheck runs (closes Audit #35 P2-2!)
    print(f"  [AG-II-2 PreCheck] Vault ready: {len(prelude_lemmas)} lemmas, warnings={warn_pre_cnt}, pure_grind={pure_grind_pass}/3", flush=True)

    pre_scans: Dict[str, Dict[str, Any]] = {}
    for sc in (*AG2_SCENES, AG2_U1_COUNTERFACTUAL_MIRROR):
        png = out_dir / f"{sc['scene_id']}_som.png"
        blobs, tex_aud = render_ag2_pre_scan(sc, png)
        pre_scans[sc["scene_id"]] = {"blobs": blobs, "som_png": str(png), "texture_audit": tex_aud}
        print(f"  [AG-II-1 PreScan] {sc['scene_id']}: {[(b['color'], b['xyz'], b['w_mm'], b['area_px']) for b in blobs]}", flush=True)

    # Restore reasoning_budget=1100 & dedicated milestone_tag="ag2_r" (closes Audit #35 P1-1 [HIGH] & P1-4!)
    orch = AtlasV3Orchestrator(vram_limit_gib=11.0, ram_warn_gib=25.5, reasoning_budget=1100, milestone_tag="ag2_r")
    vis_descriptions: Dict[str, Dict[str, str]] = {"gemma4": {}, "qwen4": {}}
    ag1_lab_runs: Dict[str, Dict[str, Any]] = {
        "gemma4": {sc["scene_id"]: {"rounds": []} for sc in AG2_SCENES},
        "qwen4": {sc["scene_id"]: {"rounds": []} for sc in AG2_SCENES},
    }
    ag2_lean_report: Dict[str, Any] = {}
    max_rounds = 4

    def _run_lab_code_rounds(lab_key: str, chart_name: str) -> None:
        for r_num in range(1, max_rounds + 1):
            round_jobs: List[Tuple[Dict[str, Any], str, int, Path]] = []
            for idx, sc in enumerate(AG2_SCENES):
                sid = sc["scene_id"]
                hist = ag1_lab_runs[lab_key][sid]["rounds"]
                if any(h["eval"]["success"] for h in hist):
                    continue
                if r_num == 1:
                    u_prompt = _build_round1_user_prompt(sc, pre_scans[sid]["blobs"], vis_descriptions[lab_key][sid])
                else:
                    prev = hist[-1]
                    h_sum = [
                        {
                            "r": h["round"],
                            "ok": h["eval"]["success"],
                            "err": h["eval"]["policy_runtime_error"],
                            "y_px": h["eval"]["observable_telemetry"].get("max_yellow_px", 0),
                            "disp_r": h["eval"]["observable_telemetry"].get("max_red_disp_mm"),
                            "disp_b": h["eval"]["observable_telemetry"].get("max_blue_disp_mm"),
                        }
                        for h in hist
                    ]
                    u_prompt = _build_repair_user_prompt(
                        sc, r_num, prev["code"], prev["eval"]["observable_telemetry"], h_sum, vis_descriptions[lab_key][sid]
                    )

                # Up to 2 syntax attempts (0 cost to physical repair rounds!)
                code = ""
                ast_ok, ast_msg = False, "uninitialized"
                raw_len = 0
                dt_g = 0.0
                fb_used = False
                reas_chars = 0
                for s_att in range(2):
                    up_use = u_prompt if s_att == 0 else (
                        f"{u_prompt}\n\nYour previous draft failed AST validation (`{ast_msg}`). "
                        f"Output ONE valid, complete Python code block defining `def run_policy(robot):` with ONLY `math`/`numpy` imports."
                    )
                    raw, reas, dt_one = orch.generate_text(
                        chart_name, SYS_AG2_PRIM, up_use,
                        max_tokens=2800, temperature=(0.0 if s_att == 0 else 0.15), enable_thinking=True,
                    )
                    dt_g += dt_one
                    raw_len = len(raw)
                    fb_used = bool(orch.last_call_fallback)
                    reas_chars = len(reas)
                    code = _extract_run_policy_code(raw)
                    safety.total_ast_checks += 1
                    ast_ok, ast_msg = validate_script_policy_ast(code)
                    if ast_ok:
                        break

                print(f"  [{lab_key} R{r_num}] {sid} codegen ({dt_g:.1f}s, {len(code.splitlines())} lines, fb={fb_used}, reas={reas_chars}c, ast={ast_ok}:{ast_msg})", flush=True)
                mp4_p = out_dir / f"{sid}_{lab_key}_r{r_num}.mp4"
                hist.append({
                    "round": r_num,
                    "gen_s": round(dt_g, 2),
                    "raw_len": raw_len,
                    "fallback_used": fb_used,
                    "reasoning_chars": reas_chars,
                    "ast_ok": ast_ok,
                    "ast_msg": ast_msg,
                    "code": code,
                    "eval": None,
                })
                round_jobs.append((sc, code, 24700 + idx, mp4_p))

            if not round_jobs:
                break

            with ProcessPoolExecutor(max_workers=2) as ex:
                futs = [
                    (sc["scene_id"], ex.submit(_ag2_worker, (sc, code, False, seed, 16000, str(mp4_p))))
                    for sc, code, seed, mp4_p in round_jobs
                ]
                for sid, f in futs:
                    res = f.result()
                    safety.total_sandbox_runs += 1
                    if res.get("wall_clock_timed_out"):
                        safety.sandbox_timeouts += 1
                    ag1_lab_runs[lab_key][sid]["rounds"][-1]["eval"] = res
                    pa = res["physical_audit"]
                    print(
                        f"  [{lab_key} R{r_num}-Eval] {sid}: ok={res['success']} metric={pa.get('task_metric')} "
                        f"haz={pa.get('hazard_contact_steps')} jhit={pa.get('joint_limit_hit_steps')} "
                        f"clr={pa.get('exact_min_wholebody_link_hazard_clearance_mm')} h_rmse={pa.get('vis_haz_in_fov_full_traj_rmse_mm')} "
                        f"err={res['policy_runtime_error']}",
                        flush=True,
                    )

    try:
        # PIN 1: Google Gemma-4-26B VISION -> Concise Scene Description
        print("\n=== [PIN 1: Gemma-4-26B-A4B VISION (ctx=3072)] AG-II-1 Visual Scene Observation ===", flush=True)
        for sc in AG2_SCENES:
            sid = sc["scene_id"]
            ps = pre_scans[sid]
            up_v = (
                f"User goal: {sc['user_prompt']}\n"
                f"Detected pure-RGB blobs: {json.dumps([{'id':b['id'],'color':b['color'],'xyz':b['xyz'],'w_mm':b['w_mm']} for b in ps['blobs']], ensure_ascii=False)}\n"
                "Describe the visible 3D scene concisely."
            )
            v_txt, _, dt_v = orch.generate_vision(
                "gemma4_26b_a4b", ps["som_png"],
                user_prompt=up_v, system_prompt=SYS_AG2_VISION,
                max_tokens=512, enable_thinking=False,
            )
            vis_descriptions["gemma4"][sid] = v_txt.strip()
            print(f"  [Gemma4-Vis] {sid} ({dt_v:.1f}s): {v_txt.strip().replace(chr(10), ' ')[:160]}...", flush=True)
        safety.sync_orchestrator(orch)

        # PIN 2: Google Gemma-4-26B TEXT (ctx=8192) -> AG-II-1 Code-as-Policy Rounds 1..4!
        print("\n=== [PIN 2: Gemma-4-26B-A4B TEXT (ctx=8192)] AG-II-1 4-Primitive Code-as-Policy (R1..R4) ===", flush=True)
        _run_lab_code_rounds("gemma4", "gemma4_26b_a4b")
        safety.sync_orchestrator(orch)

        # PIN 3: Alibaba Qwen4-35B VISION -> Concise Scene Description
        print("\n=== [PIN 3: Qwen4-35B-A3B VISION (15L GPU, ctx=3072)] AG-II-1 Visual Scene Observation ===", flush=True)
        for sc in AG2_SCENES:
            sid = sc["scene_id"]
            ps = pre_scans[sid]
            up_v = (
                f"User goal: {sc['user_prompt']}\n"
                f"Detected pure-RGB blobs: {json.dumps([{'id':b['id'],'color':b['color'],'xyz':b['xyz'],'w_mm':b['w_mm']} for b in ps['blobs']], ensure_ascii=False)}\n"
                "Describe the visible 3D scene concisely."
            )
            v_txt, _, dt_v = orch.generate_vision(
                "qwen4_35b_a3b", ps["som_png"],
                user_prompt=up_v, system_prompt=SYS_AG2_VISION,
                max_tokens=512, enable_thinking=False,
            )
            vis_descriptions["qwen4"][sid] = v_txt.strip()
            print(f"  [Qwen4-Vis] {sid} ({dt_v:.1f}s): {v_txt.strip().replace(chr(10), ' ')[:160]}...", flush=True)
        safety.sync_orchestrator(orch)

        # PIN 4: Alibaba Qwen4-35B TEXT (17L GPU, ctx=6144) -> AG-II-1 R1..R4 + AG-II-2 Tree-Sort Lean 4!
        print("\n=== [PIN 4: Qwen4-35B-A3B TEXT (17L GPU, ctx=6144)] AG-II-1 R1..R4 + AG-II-2 Tree-Sort Lean 4 ===", flush=True)
        _run_lab_code_rounds("qwen4", "qwen4_35b_a3b")
        ag2_lean_report = run_phase_ag2_lean(orch, safety, dst_db, prelude_lemmas, warn_pre_cnt, pure_grind_pass)
        safety.sync_orchestrator(orch)

    finally:
        orch.evict()

    # -------------------------------------------------------------------------
    # POST-LLM CPU STRESS: `no_spinal_cbf` + 3 Extra Noise Seeds + ZERO-SHOT MIRRORED HINGE U1!
    # -------------------------------------------------------------------------
    print("\n=== AG-II-1 POST-LLM ABLATION (`no_spinal_cbf`), MULTI-SEED & ZERO-SHOT MIRRORED HINGE TEST ===", flush=True)
    winners: Dict[str, Any] = {}
    stress_tasks = []
    for idx, sc in enumerate(AG2_SCENES):
        sid = sc["scene_id"]
        best_cand = None
        for lab in ("qwen4", "gemma4"):
            for r_ent in ag1_lab_runs[lab][sid]["rounds"]:
                if r_ent["eval"]["success"]:
                    if best_cand is None or r_ent["round"] < best_cand["round"]:
                        best_cand = {"lab": lab, "round": r_ent["round"], "code": r_ent["code"], "eval": r_ent["eval"]}
        if best_cand is None:
            cand_list = []
            for lab in ("qwen4", "gemma4"):
                for r_ent in ag1_lab_runs[lab][sid]["rounds"]:
                    ev = r_ent["eval"]
                    if not r_ent["ast_ok"]:
                        continue
                    no_err = 1 if ev["policy_runtime_error"] is None else 0
                    tm = ev["physical_audit"].get("task_metric", {})
                    if "hatch_angle_deg" in tm:
                        score = float(tm["hatch_angle_deg"])
                    else:
                        score = float(ev["observable_telemetry"].get("max_blue_disp_mm", 0.0)) - 0.5 * float(tm.get("puck_final_err_mm", 300.0))
                    cand_list.append((no_err, score, lab, r_ent))
            cand_list.sort(key=lambda x: (x[0], x[1]), reverse=True)
            _, _, blab, bent = cand_list[0]
            best_cand = {"lab": blab, "round": bent["round"], "code": bent["code"], "eval": bent["eval"]}

        winners[sid] = {
            "winning_lab": best_cand["lab"],
            "winning_round": best_cand["round"],
            "canonical_success": best_cand["eval"]["success"],
            "canonical_metric": best_cand["eval"]["physical_audit"].get("task_metric"),
            "canonical_mp4": best_cand["eval"]["physical_audit"].get("mp4_path"),
            "no_spinal_cbf": None,
            "extra_noise_seeds": [],
            "counterfactual_mirrored_right_hinge": None,
        }
        mp4_nocbf = str(out_dir / f"{sid}_winner_{best_cand['lab']}_r{best_cand['round']}_no_spinal_cbf.mp4")
        stress_tasks.append((sid, "no_spinal_cbf", 24700 + idx, (sc, best_cand["code"], True, 24700 + idx, 16000, mp4_nocbf)))
        for ds in (101, 202, 303):
            stress_tasks.append((sid, f"seed+{ds}", 24700 + idx + ds, (sc, best_cand["code"], False, 24700 + idx + ds, 16000, None)))

        # Zero-Shot Counterfactual Mirrored Right-Hinge Test (EXACT untouched winning `ag2_01` code!)
        if sid == "ag2_01_unknown_hinged_hatch_u1":
            mp4_cf = str(out_dir / f"ag2_01_cf_mirror_winner_{best_cand['lab']}_r{best_cand['round']}.mp4")
            stress_tasks.append((sid, "cf_mirror_right_hinge", 24901, (AG2_U1_COUNTERFACTUAL_MIRROR, best_cand["code"], False, 24901, 16000, mp4_cf)))
            # Also test the other lab's winning `ag2_01` code on the mirrored box if it passed!
            other_lab = "gemma4" if best_cand["lab"] == "qwen4" else "qwen4"
            other_win = next((r for r in ag1_lab_runs[other_lab][sid]["rounds"] if r["eval"]["success"]), None)
            if other_win is not None:
                mp4_cf2 = str(out_dir / f"ag2_01_cf_mirror_{other_lab}_r{other_win['round']}.mp4")
                stress_tasks.append((sid, f"cf_mirror_{other_lab}", 24901, (AG2_U1_COUNTERFACTUAL_MIRROR, other_win["code"], False, 24901, 16000, mp4_cf2)))

    with ProcessPoolExecutor(max_workers=2) as ex:
        futs = [(sid, tag, seed, ex.submit(_ag2_worker, arg)) for sid, tag, seed, arg in stress_tasks]
        for sid, tag, seed, f in futs:
            res = f.result()
            safety.total_sandbox_runs += 1
            if res.get("wall_clock_timed_out"):
                safety.sandbox_timeouts += 1
            if tag == "no_spinal_cbf":
                winners[sid]["no_spinal_cbf"] = res
            elif tag == "cf_mirror_right_hinge":
                winners[sid]["counterfactual_mirrored_right_hinge"] = res
            elif tag.startswith("cf_mirror_"):
                winners[sid]["counterfactual_mirrored_other_lab"] = {"lab": tag.replace("cf_mirror_", ""), "result": res}
            else:
                winners[sid]["extra_noise_seeds"].append({"tag": tag, "seed": seed, "result": res})
            pa = res["physical_audit"]
            print(
                f"  [Stress] {sid[:6]} {tag:22s}: ok={res['success']} metric={pa.get('task_metric')} "
                f"haz={pa.get('hazard_contact_steps')} jhit={pa.get('joint_limit_hit_steps')} clr={pa.get('exact_min_wholebody_link_hazard_clearance_mm')}",
                flush=True,
            )

    post_ram, _ = query_system_ram_gib()
    hw_summary = orch.summary()
    assert "torch" not in sys.modules, "Zero-torch parent violated at teardown!"

    r1_pass_union = sum(
        1 for sc in AG2_SCENES
        if any(ag1_lab_runs[lab][sc["scene_id"]]["rounds"][0]["eval"]["success"] for lab in ("gemma4", "qwen4"))
    )
    final_pass_union = sum(1 for sc in AG2_SCENES if winners[sc["scene_id"]]["canonical_success"])
    r1_pass_by_lab = {
        lab: sum(1 for sc in AG2_SCENES if ag1_lab_runs[lab][sc["scene_id"]]["rounds"][0]["eval"]["success"])
        for lab in ("gemma4", "qwen4")
    }
    final_pass_by_lab = {
        lab: sum(1 for sc in AG2_SCENES if any(r["eval"]["success"] for r in ag1_lab_runs[lab][sc["scene_id"]]["rounds"]))
        for lab in ("gemma4", "qwen4")
    }

    report = {
        "milestone": "Milestone_AG_II_Cut1_Breakthrough_4Primitives_MeasuredCBF_U1Mirror_TreeSort",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "parent_torch_imported": ("torch" in sys.modules),
        "post_cpu_system_ram_GiB": post_ram,
        "hardware_telemetry": hw_summary,
        "safety_audit": safety.summary(),
        "phase_ag2_1_cut1_4primitive_code_as_policy": {
            "round1_only_pass_by_lab": r1_pass_by_lab,
            "self_repaired_pass_by_lab": final_pass_by_lab,
            "round1_only_union_pass": f"{r1_pass_union}/2",
            "self_repaired_union_pass": f"{final_pass_union}/2",
            "vis_descriptions": vis_descriptions,
            "pre_scans": pre_scans,
            "lab_runs": ag1_lab_runs,
            "winners_ablation_multiseed_and_cf_mirror": winners,
        },
        "phase_ag2_2_treesort_complete_lean4": ag2_lean_report,
    }

    out_json = ROOT / "tier3_live" / "results" / "tier3_milestone_ag2_cut1_breakthrough_treesort_report.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n================ MILESTONE AG-II SUMMARY ================", flush=True)
    print(json.dumps({
        "elapsed_s": report["elapsed_s"],
        "parent_torch_imported": report["parent_torch_imported"],
        "peak_vram_GiB": hw_summary["global_peak_nvidia_smi_vram_GiB"],
        "idle_ram_GiB": hw_summary["idle_ram_before_pin1_GiB"],
        "peak_ram_GiB": hw_summary["global_peak_system_ram_GiB"],
        "peak_ram_delta_over_idle_GiB": hw_summary["peak_ram_delta_over_idle_GiB"],
        "peak_llama_rss_GiB": hw_summary["global_peak_llama_rss_GiB"],
        "peak_llama_private_GiB": hw_summary["global_peak_llama_private_GiB"],
        "cuda_oom_recoveries": hw_summary["cuda_oom_recoveries"],
        "ag2_1_r1_by_lab": r1_pass_by_lab,
        "ag2_1_final_by_lab": final_pass_by_lab,
        "ag2_1_union": f"{r1_pass_union}/2 -> {final_pass_union}/2",
        "ag2_1_cf_mirror_ok": (
            winners.get("ag2_01_unknown_hinged_hatch_u1", {}).get("counterfactual_mirrored_right_hinge", {}).get("success")
        ),
        "ag2_2_lean4": f"{ag2_lean_report.get('main_proved_count')}/{ag2_lean_report.get('main_total')} (vault={ag2_lean_report.get('total_vault_lemmas')}, warns={ag2_lean_report.get('monolithic_warnings')})",
        "report_path": str(out_json),
    }, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
