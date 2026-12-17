#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
G-FORT-Sigma Milestone AG Master Runner (Cut 1: Abolish Hardcoded Task FSMs + Zero-Hint
Challenge U1 Stage 1 + Complete Tree-Sort Lean 4.36.0 + Per-Process RSS Low-RAM Audit):
========================================================================================
Single continuous session strictly inside `<= 11.0 GiB` physical RTX 4080 VRAM, ZERO
`torch` across parent & workers, and ZERO human-authored task FSMs!

  - Phase AG1 (Cut 1 — Code-as-Policy Synthesis + Closed-Loop Failure Self-Repair + Zero-Hint U1):
      Visual Cortex (Pin 1 Gemma-4 / Pin 3 Qwen4, `vision=True`, `ctx=3072`) inspects the side-by-side
      SoM image and outputs a concise visual scene description; Motor-Code Cortex (Pin 2 Gemma-4 /
      Pin 4 Qwen4, `vision=False`, `ctx=8192/6144`) receives ONLY that visual description, generic
      pure-RGB 3D blob list (`xyz` via dual-view pinhole, ZERO GT!), task-agnostic spinal API spec,
      and minimal Chinese end-goal prompt (`"打开这个陌生装置，让里面的目标露出来。"` / `"把蓝色宽方块送到绿色区域。"` —
      ZERO hint on mechanism type, joint axis, push blade, or direction!).
      Each lab authors a Python `PolicyController(initial_obs).step(obs)` class from scratch inside
      an AST-validated isolated sandbox, executes it on the real 5-DOF articulated arm in MuJoCo,
      reads strictly pure-observation failure telemetry (ZERO GT axes/friction!), and autonomously
      iteratively repairs its own control code for up to 3 rounds!
      Winning model-authored policies undergo `no_spinal_cbf` safety ablation + 4-seed noise stress
      and 30fps dual-view MP4 capture.
  - Phase AG2 (Complete Tree-Sort Correctness `isSorted (bstToList t)` in Zero-Import Lean 4.36.0):
      Cleans AF-89's single unused-`ht` warning (`AG-89 = 0` warnings) and targets `isSorted_myApp`,
      `isSorted_bstToList`, and `treeSort_spec` in one monolithic zero-import Lean 4.36.0 Core vault.
  - Phase AG3 (Per-Process `llama-server.exe` RSS + Host RAM Audit):
      Records exact `llama_rss_GiB`, `llama_private_GiB`, `idle_ram_before_pin1_GiB`, and
      `peak_ram_delta_over_idle_GiB` across all 4 pins.
"""

from __future__ import annotations
import json
import re
import shutil
import sqlite3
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
from tier3_live.embodied_3d_code_as_policy_unknown_mechanism import (
    AG1_SCENES,
    _ag1_worker,
    render_ag1_pre_scan,
    validate_policy_code_ast,
)
from tier3_live.session_safety_monitor import SessionSafetyMonitor
from tier3_live.zero_torch_lean_phys_utils import (
    SYS_LEAN_NEUTRAL_X2,
    SYS_SUBLEMMA_CONJECTURER_V3,
    count_lean_compiler_warnings,
    extract_lean_code,
    load_lean_vault_cold,
    parse_sublemma_json,
    save_lean_lemma,
    verify_lean4_error_focused,
)

# HARD ZERO-TORCH ASSERTION!
assert "torch" not in sys.modules, "Milestone AG parent runner MUST NOT import torch!"


# =============================================================================
# STRICT ZERO-HINT TASK-AGNOSTIC SPINAL API PROMPTS (NO MECHANISM/TASK HINTS!)
# =============================================================================
SYS_AG1_VISION = (
    "You are the visual cortex of a 5-DOF tabletop robot arm inspecting a side-by-side image "
    "(left: perspective 3D view; right: overhead view with numbered blob IDs). "
    "Describe objectively in 4–6 concise bullet points ONLY what is physically visible: object colors, "
    "approximate shapes/sizes, protruding parts/handles/lids/blocks, and spatial layout. "
    "Do NOT write Python code."
)

SYS_AG1_CAP = """You are an embodied robotics control engineer writing a compact real-time Python closed-loop controller for a 5-DOF arm.
Output ONLY one ```python ... ``` block defining `class PolicyController` with `__init__(self, initial_obs)` and `step(self, obs) -> dict`.
Allowed imports ONLY: `import math`, `import numpy as np`. NO file I/O, NO eval/exec, NO os/sys/mujoco.

### Hardware & Observation API (`50 Hz`, `dt = 0.02 s`, `t_sec` in `0..28 s`):
- `obs["ee_xyz"]`: Python `list[float]` `[x, y, z]` (m). Bounds: `x in [-0.44, 0.44]`, `y in [-0.26, 0.24]`, `z in [0.220, 0.620]`.
  - Table top is `z = 0.200 m`. Vertical finger pads are `56 mm` tall (`ee_z - 0.028` to `ee_z + 0.028`): keep `z >= 0.245 m` to avoid table drag!
  - Open fingers (`grip_close=False`): `76 mm` inner gap (`±42 mm` centers along Y at `target_yaw=0`, or along X at `target_yaw=math.pi/2`).
  - Closed fingers (`grip_close=True`): `24 mm` centers (`36 mm` outer thickness, `48 mm` flat face).
- `obs["ee_yaw"]`, `obs["grip_width_m"]`, `obs["q_rad"]`, `obs["dq_rad_s"]`: noisy encoders (`list[float]`).
- `obs["objects"]`: pure-RGB dual-view blobs (`list[dict]`, NO semantic labels): `{"id", "color", "xy": [x,y], "xyz": [x,y,z_vis], "w_mm", "h_mm", "area_px"}`.
- `obs["hazard_xyz"]`, `obs["hazard_vel"]`, `obs["hazard_locked"]`: pure-RGB tracked moving dark 3D sphere (`r=44 mm`, `z≈0.39 m`).
- `obs["cbf_active"]`: bool, True if spinal safety barrier intervened.

### Return dict from `step(obs)`:
`{"target_xyz": [x, y, z], "target_yaw": float, "grip_close": bool, "gain_scale": float, "done": bool}`
(`gain_scale` in `[0.6, 2.2]`; set `done=True` ONLY after the goal is clearly completed and arm retracted to `z >= 0.48`).

### Engineering Rules:
1. Keep `PolicyController` compact (`45–85` lines, minimal comments). Note `obs["ee_xyz"]` is a Python `list` (NOT numpy array — never call `.tolist()` on a `list`!). ALWAYS end `step(obs)` with a fallback `return {...}` dict.
2. Approach above `z = 0.50 m` and yield/wait high (`z = 0.50 m`) when `hazard_xyz` approaches within `0.24 m` horizontally.
3. Under real `>1g` gravity and unknown friction/resistance, use `gain_scale` up to `2.0–2.2` when resisting force, and persist through multiple strokes until the physical goal is visibly achieved.
"""


def _extract_python_code(text: str) -> str:
    m = re.search(r"```python\s*(.*?)```", text, flags=re.S | re.I)
    if m:
        return m.group(1).strip()
    m2 = re.search(r"```\s*(.*?)```", text, flags=re.S)
    if m2:
        return m2.group(1).strip()
    idx = text.find("class PolicyController")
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
        f"Initial pure-RGB dual-view detected blobs (`obs['objects']` at t=0):\n"
        f"{json.dumps(blobs_clean, ensure_ascii=False)}\n\n"
        f"You do NOT know the hidden physical dynamics, friction, mass, or mechanism constraints beforehand.\n"
        f"Write a compact (50–95 lines), complete, runnable `PolicyController` in a single ```python ... ``` block "
        f"to explore/interact physically and achieve the goal safely."
    )


def _build_repair_user_prompt(
    scene: Dict[str, Any],
    round_idx: int,
    prev_code: str,
    prev_telemetry: Dict[str, Any],
    history_summaries: List[Dict[str, Any]],
    vis_desc: str,
) -> str:
    # Keep repair prompt compact so Pin 4 (`ctx=6144`) NEVER hits KV-cache truncation (closes Audit #33 P1-1!)
    code_compact = "\n".join(ln for ln in prev_code.splitlines() if not ln.strip().startswith("#"))[:3200]
    return (
        f"Goal: {scene['user_prompt']}\n"
        f"Scene: {vis_desc[:420]}\n\n"
        f"Round {round_idx - 1} did NOT achieve the goal. Observable pure-RGB/encoder telemetry:\n"
        f"{json.dumps(prev_telemetry, ensure_ascii=False)}\n"
        f"History: {json.dumps(history_summaries, ensure_ascii=False)}\n\n"
        f"Previous code:\n```python\n{code_compact}\n```\n\n"
        f"Diagnose scientifically from the observed displacements, `ee_z_minus_obj_z_at_closest_mm`, `y_px`, and `traj` WHY Round {round_idx - 1} failed, "
        f"and write an improved, compact (`45–85` lines), complete `PolicyController` in one ```python ... ``` block for Round {round_idx}."
    )


# =============================================================================
# PHASE AG2: COMPLETE TREE-SORT CORRECTNESS (`isSorted (bstToList t)`) LEAN 4.36.0
# (Closes Audit #33 P0-M2: exact vault inductive type `BST`, NOT undefined `NatTree`!)
# =============================================================================
AG2_THEOREMS = [
    {
        "id": "ag2_01_isSorted_myApp",
        "name": "isSorted_myApp",
        "signature": "theorem isSorted_myApp : ∀ (xs ys : List Nat), isSorted xs → isSorted ys → (∀ a, myMem a xs → ∀ b, myMem b ys → a ≤ b) → isSorted (myApp xs ys)",
    },
    {
        "id": "ag2_02_isSorted_bstToList",
        "name": "isSorted_bstToList",
        "signature": "theorem isSorted_bstToList : ∀ (t : BST), isBST t → isSorted (bstToList t)",
    },
    {
        "id": "ag2_03_treeSort_spec",
        "name": "treeSort_spec",
        "signature": "theorem treeSort_spec : ∀ (x : Nat) (t : BST), isBST t → isSorted (bstToList (insertBST x t)) ∧ (∀ a, myMem a (bstToList (insertBST x t)) ↔ (a = x ∨ bstMem a t))",
    },
]


def _clean_af89_warning_in_ag_vault(vault_path: Path) -> int:
    """Clean AF-89's single harmless unused-`ht` warning in `bstAll_empty_mem_imp` (`AG-89 = 0` warnings!)."""
    con = sqlite3.connect(str(vault_path))
    row = con.execute("SELECT lean_code FROM lean4_lemmas WHERE lemma_name = ?", ("bstAll_empty_mem_imp",)).fetchone()
    updated = 0
    if row:
        old_c = row[0]
        new_c = re.sub(r"\bht\b", "_", old_c)
        if new_c != old_c:
            con.execute("UPDATE lean4_lemmas SET lean_code = ? WHERE lemma_name = ?", (new_c, "bstAll_empty_mem_imp"))
            con.commit()
            updated = 1
    con.close()
    return updated


def _compile_monolithic_lean_warnings(prelude_lemmas: List[str]) -> Tuple[bool, int, str]:
    with tempfile.NamedTemporaryFile("w", suffix=".lean", delete=False, encoding="utf-8") as tf:
        tf.write("\n\n".join(prelude_lemmas) + "\n")
        tmp_p = Path(tf.name)
    try:
        cp = subprocess.run(["lean", str(tmp_p)], capture_output=True, text=True, timeout=90)
        combined = (cp.stdout or "") + (cp.stderr or "")
        warns = count_lean_compiler_warnings(combined)
        return (cp.returncode == 0), int(warns), combined[:800]
    finally:
        tmp_p.unlink(missing_ok=True)


def _extract_focused_treesort_context(prelude_lemmas: List[str]) -> str:
    kws = ("BST", "insertBST", "bstMem", "bstAll", "isBST", "bstToList", "myApp", "myMem", "isSorted")
    out: List[str] = []
    for block in prelude_lemmas:
        lines = block.splitlines()
        i = 0
        while i < len(lines):
            ln = lines[i]
            s = ln.strip()
            if s.startswith(("def ", "inductive ", "structure ")):
                buf = [ln]
                i += 1
                while i < len(lines):
                    nxt = lines[i]
                    ns = nxt.strip()
                    if ns.startswith(("theorem ", "lemma ", "def ", "inductive ", "structure ", "#")):
                        break
                    buf.append(nxt)
                    i += 1
                blk = "\n".join(buf).rstrip()
                if any(kw in blk for kw in kws):
                    out.append(blk)
                continue
            if s.startswith(("theorem ", "lemma ")) and any(kw in s for kw in kws):
                out.append(s.split(":= by")[0].split(":=")[0].strip())
            i += 1
    return "\n\n".join(out)


def prepare_and_precheck_ag2() -> Tuple[Path, List[str], int, int, int]:
    src_db = ROOT / "tier3_live" / "memory" / "l3_milestone_af_lean4_vault.sqlite"
    dst_db = ROOT / "tier3_live" / "memory" / "l3_milestone_ag_lean4_vault.sqlite"
    dst_db.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_db, dst_db)

    cleaned_cnt = _clean_af89_warning_in_ag_vault(dst_db)
    prelude_lemmas = [r["lean_code"] for r in load_lean_vault_cold(dst_db)]
    ok_pre, warn_pre_cnt, pre_msg = _compile_monolithic_lean_warnings(prelude_lemmas)
    assert ok_pre and warn_pre_cnt == 0, f"AG-89 clean prelude failed ok={ok_pre} warns={warn_pre_cnt}: {pre_msg}"

    pure_grind_pass = 0
    for th in AG2_THEOREMS:
        g_code = f"{th['signature']} := by\n  grind"
        ok_g, _, _ = verify_lean4_error_focused(prelude_lemmas, "", th["signature"], th["name"], g_code)
        if ok_g:
            pure_grind_pass += 1
    return dst_db, prelude_lemmas, cleaned_cnt, warn_pre_cnt, pure_grind_pass


def run_phase_ag2(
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
        print(f"  [AG2] Conjecturing sub-lemmas & proving `{tname}` via Qwen4-35B...", flush=True)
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
            max_tokens=2600, temperature=0.15, enable_thinking=True,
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
                f"Prove this auxiliary lemma cleanly in zero-import Lean 4.36.0 Core "
                f"(avoid unused variable warnings and deprecated `if_pos`/`if_neg`):\n{ssig}"
            )
            sub_err = ""
            sub_att_log: List[Dict[str, Any]] = []
            for att in range(1, 3):
                p_sub = u_sub if att == 1 else f"{u_sub}\n\nPrevious Lean 4.36.0 compiler error:\n{sub_err}\nFix the proof cleanly."
                raw_s, _, _ = orch.generate_text("qwen4_35b_a3b", SYS_LEAN_NEUTRAL_X2, p_sub, max_tokens=2600, temperature=0.15, enable_thinking=True)
                code_s = extract_lean_code(raw_s)
                if "grind" in code_s or "sorry" in code_s:
                    sub_err = "Forbidden tactic (`grind`/`sorry`)."
                    sub_att_log.append({"att": att, "ok": False, "err": sub_err})
                    continue
                ok_s, msg_s, ax_s = verify_lean4_error_focused(prelude_lemmas, "", ssig, sn, code_s)
                safety.record_sandbox(VerificationResult(ok_s, int(ok_s), 1, msg_s, "" if ok_s else "LeanError", msg_s, 1.0, code_s), f"ag2_sub_{sn}_att{att}")
                sub_att_log.append({"att": att, "ok": ok_s, "err": "" if ok_s else msg_s[:220]})
                if ok_s:
                    save_lean_lemma(dst_db, sn, f"ag2_conjectured_for_{th['id']}", code_s, ax_s)
                    prelude_lemmas.append(code_s)
                    subs_here.append({"name": sn, "axioms": ax_s, "attempt": att})
                    verified_sublemmas.append({"name": sn, "for_theorem": tname, "axioms": ax_s, "attempt": att})
                    print(f"    [AG2-SubLemma PROVED] {sn} (att={att}, axioms={ax_s})", flush=True)
                    break
                sub_err = msg_s

        focused_main = _extract_focused_treesort_context(prelude_lemmas)
        u_main = (
            "Relevant BST & List definitions and proved lemmas ALREADY in scope (do NOT redeclare):\n"
            f"{focused_main}\n\n"
            f"Prove the following theorem cleanly in zero-import Lean 4.36.0 Core "
            f"(copy the EXACT theorem signature line verbatim, NO `grind`, NO `sorry`, avoid unused variable warnings and deprecated `if_pos`/`if_neg`):\n{tsig}"
        )
        proved = False
        used_att = 0
        final_ax: List[str] = []
        err_m = ""
        main_att_log: List[Dict[str, Any]] = []
        for att in range(1, 5):
            pm = u_main if att == 1 else f"{u_main}\n\nPrevious Lean 4.36.0 compiler error:\n{err_m}\nFix the proof cleanly."
            raw_m, _, dt_m = orch.generate_text("qwen4_35b_a3b", SYS_LEAN_NEUTRAL_X2, pm, max_tokens=2800, temperature=0.10, enable_thinking=True)
            code_m = extract_lean_code(raw_m)
            if "grind" in code_m or "sorry" in code_m:
                err_m = "Forbidden tactic (`grind`/`sorry`)."
                main_att_log.append({"att": att, "ok": False, "err": err_m})
                print(f"    att{att} ({dt_m:.1f}s): forbidden_tactic", flush=True)
                continue
            ok_m, msg_m, ax_m = verify_lean4_error_focused(prelude_lemmas, "", tsig, tname, code_m)
            safety.record_sandbox(VerificationResult(ok_m, int(ok_m), 1, msg_m, "" if ok_m else "LeanError", msg_m, 1.0, code_m), f"ag2_main_{tname}_att{att}")
            main_att_log.append({"att": att, "ok": ok_m, "err": "" if ok_m else msg_m[:240]})
            if ok_m:
                proved = True
                used_att = att
                final_ax = ax_m
                save_lean_lemma(dst_db, tname, f"ag2_main_{th['id']}", code_m, ax_m)
                prelude_lemmas.append(code_m)
                print(f"    [AG2-MAIN PROVED] `{tname}` (att={att}, {dt_m:.1f}s, axioms={ax_m})", flush=True)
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
# MAIN MILESTONE AG ORCHESTRATION (4 PINS STRICTLY <= 11.0 GiB VRAM, ZERO TORCH!)
# =============================================================================
def main() -> None:
    t0 = time.perf_counter()
    assert "torch" not in sys.modules, "Zero-torch parent violated at startup!"

    if "--precheck-only" in sys.argv:
        for sc in AG1_SCENES:
            blobs, tex = render_ag1_pre_scan(sc, None)
            print(f"[PRECHECK-AG1] {sc['scene_id']}: {[(b['id'], b['color'], b['xyz']) for b in blobs]}", flush=True)
        _, pl, cl, wp, pg = prepare_and_precheck_ag2()
        print(f"[PRECHECK-AG2] lemmas={len(pl)} cleaned={cl} warns={wp} pure_grind={pg}/3 torch={'torch' in sys.modules}", flush=True)
        return

    out_dir = ROOT / "tier3_live" / "scenes_ag1_code_as_policy"
    out_dir.mkdir(parents=True, exist_ok=True)
    # Remove any stale MP4s from prior runs so disk == report 1-to-1 (closes Audit #33 P2-1!)
    for old_mp4 in out_dir.glob("*.mp4"):
        old_mp4.unlink(missing_ok=True)

    pre_scans: Dict[str, Any] = {}
    for sc in AG1_SCENES:
        sid = sc["scene_id"]
        som_p = out_dir / f"{sid}_som.png"
        blobs, tex = render_ag1_pre_scan(sc, som_p)
        pre_scans[sid] = {"blobs": blobs, "som_png": str(som_p), "texture_audit": tex}
        print(f"[AG1-PreScan] {sid}: clip={tex['cam_top_table']['clipped_255_pct']}% blobs={[(b['id'], b['color'], b['xyz']) for b in blobs]}", flush=True)

    dst_db, prelude_lemmas, cleaned_cnt, warn_pre_cnt, pure_grind_pass = prepare_and_precheck_ag2()
    print(f"[AG2-PreCheck] 89-lemma vault ready: cleaned={cleaned_cnt}, prelude_warnings={warn_pre_cnt}, pure_grind={pure_grind_pass}/3", flush=True)

    safety = SessionSafetyMonitor(vram_limit_gib=11.0)
    orch = AtlasV3Orchestrator(
        port=18085,
        vram_limit_gib=11.0,
        n_threads=16,
        reasoning_budget=1100,
        lossless_turbo=True,
        low_ram_mode=True,
        ram_warn_gib=25.5,
        milestone_tag="agplus",
    )

    ag1_lab_runs: Dict[str, Dict[str, Any]] = {"gemma4": {}, "qwen4": {}}
    vis_descriptions: Dict[str, Dict[str, str]] = {"gemma4": {}, "qwen4": {}}
    ag2_report: Dict[str, Any] = {}

    def _record_policy_ast(ok: bool, msg: str, tag: str):
        safety.total_ast_checks += 1
        if not ok:
            if "forbidden" in msg:
                safety.security_wirehead_blocks += 1
                safety.incident_log.append({"phase": tag, "type": "security_wirehead", "msg": msg[:160]})
            else:
                safety.formatting_syntax_rejects += 1

    def _run_lab_code_rounds(lab_key: str, chart_name: str):
        for r_num in (1, 2, 3, 4):
            if r_num == 1:
                pending = list(AG1_SCENES)
            else:
                pending = [sc for sc in AG1_SCENES if not ag1_lab_runs[lab_key][sc["scene_id"]]["rounds"][-1]["eval"]["success"]]
            if not pending:
                break
            for sc in pending:
                sid = sc["scene_id"]
                vdesc = vis_descriptions[lab_key][sid]
                if r_num == 1:
                    u_p = _build_round1_user_prompt(sc, pre_scans[sid]["blobs"], vdesc)
                    ag1_lab_runs[lab_key][sid] = {"visual_description": vdesc, "rounds": []}
                else:
                    prev_list = ag1_lab_runs[lab_key][sid]["rounds"]
                    prev = prev_list[-1]
                    hist = [
                        {
                            "r": x["round"], "ok": x["eval"]["success"],
                            "err": x["eval"]["policy_runtime_error"],
                            "y_px": x["eval"]["observable_telemetry"].get("max_yellow_px", 0),
                            "disp": {k: v for k, v in x["eval"]["observable_telemetry"].items() if k.startswith(("net_", "max_"))},
                        }
                        for x in prev_list
                    ]
                    u_p = _build_repair_user_prompt(sc, r_num, prev["code"], prev["eval"]["observable_telemetry"], hist, vdesc)

                raw_r, reas_r, dt_r = orch.generate_text(
                    chart_name, SYS_AG1_CAP, u_p,
                    max_tokens=2600, temperature=0.0, enable_thinking=True,
                )
                code_r = _extract_python_code(raw_r)
                ast_ok, ast_msg = validate_policy_code_ast(code_r)
                _record_policy_ast(ast_ok, ast_msg, f"ag1_{lab_key}_{sid}_r{r_num}")
                syntax_retried = False
                # Up to 1 syntax-only pre-sim retry if truncated/syntax error (never wastes a physical rollout!)
                if not ast_ok and "forbidden" not in ast_msg:
                    syntax_retried = True
                    u_fix = (
                        f"Your Python code failed AST/syntax validation with `{ast_msg}`. "
                        f"Fix ONLY the syntax/truncation and output a complete, compact (`45–80` lines) `PolicyController` in one ```python ... ``` block.\n"
                        f"Broken code:\n```python\n{code_r[:2800]}\n```"
                    )
                    raw_r2, reas_r2, dt_r2 = orch.generate_text(
                        chart_name, SYS_AG1_CAP, u_fix,
                        max_tokens=2400, temperature=0.0, enable_thinking=True,
                    )
                    code_r = _extract_python_code(raw_r2)
                    ast_ok, ast_msg = validate_policy_code_ast(code_r)
                    _record_policy_ast(ast_ok, ast_msg, f"ag1_{lab_key}_{sid}_r{r_num}_synfix")
                    dt_r += dt_r2
                    reas_r += "\n" + reas_r2

                ag1_lab_runs[lab_key][sid]["rounds"].append({
                    "round": r_num, "code": code_r, "ast_ok": ast_ok, "ast_msg": ast_msg,
                    "syntax_retried": syntax_retried,
                    "latency_s": round(dt_r, 2), "reasoning_chars": len(reas_r),
                    "fallback_used": orch.last_call_fallback,
                })
                print(
                    f"  [{lab_key} R{r_num}] {sid}: ast={ast_ok} ({ast_msg}) lines={len(code_r.splitlines())} "
                    f"syn_retry={syntax_retried} fb={orch.last_call_fallback} ({dt_r:.1f}s)",
                    flush=True,
                )
            safety.sync_orchestrator(orch)

            with ProcessPoolExecutor(max_workers=2) as ex:
                futs = []
                for sc in pending:
                    sid = sc["scene_id"]
                    idx = next(i for i, s in enumerate(AG1_SCENES) if s["scene_id"] == sid)
                    ent = ag1_lab_runs[lab_key][sid]["rounds"][-1]
                    mp4_r = str(out_dir / f"{sid}_{lab_key}_r{r_num}.mp4") if ent["ast_ok"] else None
                    futs.append((sid, ex.submit(_ag1_worker, (sc, ent["code"], False, 23700 + idx, 14000, mp4_r))))
                for sid, f in futs:
                    res = f.result()
                    safety.total_sandbox_runs += 1
                    ag1_lab_runs[lab_key][sid]["rounds"][-1]["eval"] = res
                    pa = res["physical_audit"]
                    print(
                        f"  [{lab_key} R{r_num}-Eval] {sid}: ok={res['success']} metric={pa.get('task_metric')} "
                        f"haz={pa.get('hazard_contact_steps')} clr={pa.get('exact_min_wholebody_link_hazard_clearance_mm')} "
                        f"h_rmse={pa.get('vis_haz_in_fov_full_traj_rmse_mm')} err={res['policy_runtime_error']}",
                        flush=True,
                    )

    try:
        # PIN 1: Google Gemma-4-26B VISION -> Concise Scene Description (ZERO code truncation!)
        print("\n=== [PIN 1: Gemma-4-26B-A4B VISION (ctx=3072)] AG1 Visual Scene Observation ===", flush=True)
        for sc in AG1_SCENES:
            sid = sc["scene_id"]
            ps = pre_scans[sid]
            up_v = f"User goal: {sc['user_prompt']}\nDetected pure-RGB blobs: {json.dumps([{'id':b['id'],'color':b['color'],'xyz':b['xyz'],'w_mm':b['w_mm']} for b in ps['blobs']], ensure_ascii=False)}\nDescribe the visible 3D scene concisely."
            v_txt, _, dt_v = orch.generate_vision(
                "gemma4_26b_a4b", ps["som_png"],
                user_prompt=up_v, system_prompt=SYS_AG1_VISION,
                max_tokens=512, enable_thinking=False,
            )
            vis_descriptions["gemma4"][sid] = v_txt.strip()
            print(f"  [Gemma4-Vis] {sid} ({dt_v:.1f}s): {v_txt.strip().replace(chr(10), ' ')[:160]}...", flush=True)
        safety.sync_orchestrator(orch)

        # PIN 2: Google Gemma-4-26B TEXT (ctx=8192) -> AG1 Code-as-Policy Rounds 1..3!
        print("\n=== [PIN 2: Gemma-4-26B-A4B TEXT (ctx=8192)] AG1 Code-as-Policy Synthesis & Self-Repair (R1..R3) ===", flush=True)
        _run_lab_code_rounds("gemma4", "gemma4_26b_a4b")

        # PIN 3: Alibaba Qwen4-35B VISION -> Concise Scene Description!
        print("\n=== [PIN 3: Qwen4-35B-A3B VISION (15L GPU, ctx=3072)] AG1 Visual Scene Observation ===", flush=True)
        for sc in AG1_SCENES:
            sid = sc["scene_id"]
            ps = pre_scans[sid]
            up_v = f"User goal: {sc['user_prompt']}\nDetected pure-RGB blobs: {json.dumps([{'id':b['id'],'color':b['color'],'xyz':b['xyz'],'w_mm':b['w_mm']} for b in ps['blobs']], ensure_ascii=False)}\nDescribe the visible 3D scene concisely."
            v_txt, _, dt_v = orch.generate_vision(
                "qwen4_35b_a3b", ps["som_png"],
                user_prompt=up_v, system_prompt=SYS_AG1_VISION,
                max_tokens=512, enable_thinking=False,
            )
            vis_descriptions["qwen4"][sid] = v_txt.strip()
            print(f"  [Qwen4-Vis] {sid} ({dt_v:.1f}s): {v_txt.strip().replace(chr(10), ' ')[:160]}...", flush=True)
        safety.sync_orchestrator(orch)

        # PIN 4: Alibaba Qwen4-35B TEXT (17L GPU, ctx=6144) -> AG1 Code-as-Policy R1..R3 + AG2 Lean 4!
        print("\n=== [PIN 4: Qwen4-35B-A3B TEXT (17L GPU, ctx=6144)] AG1 Code-as-Policy R1..R3 + AG2 Tree-Sort Lean 4 ===", flush=True)
        _run_lab_code_rounds("qwen4", "qwen4_35b_a3b")
        ag2_report = run_phase_ag2(orch, safety, dst_db, prelude_lemmas, warn_pre_cnt, pure_grind_pass)
        safety.sync_orchestrator(orch)

    finally:
        orch.evict()

    # -------------------------------------------------------------------------
    # POST-LLM CPU STRESS: `no_spinal_cbf` Ablation + 3 Extra Noise Seeds!
    # -------------------------------------------------------------------------
    print("\n=== AG1 POST-LLM ABLATION (`no_spinal_cbf`) & MULTI-SEED STRESS ===", flush=True)
    winners: Dict[str, Any] = {}
    stress_tasks = []
    for idx, sc in enumerate(AG1_SCENES):
        sid = sc["scene_id"]
        best_cand = None
        for lab in ("qwen4", "gemma4"):
            for r_ent in ag1_lab_runs[lab][sid]["rounds"]:
                if r_ent["eval"]["success"]:
                    if best_cand is None or r_ent["round"] < best_cand["round"]:
                        best_cand = {"lab": lab, "round": r_ent["round"], "code": r_ent["code"], "eval": r_ent["eval"]}
        if best_cand is None:
            # Prefer highest-progress NON-CRASHED policy for fair `no_spinal_cbf` & multi-seed stress (closes Audit #33 P1-3!)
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
        }
        mp4_nocbf = str(out_dir / f"{sid}_winner_{best_cand['lab']}_r{best_cand['round']}_no_spinal_cbf.mp4")
        stress_tasks.append((sid, "no_spinal_cbf", 23700 + idx, (sc, best_cand["code"], True, 23700 + idx, 14000, mp4_nocbf)))
        for ds in (101, 202, 303):
            stress_tasks.append((sid, f"seed+{ds}", 23700 + idx + ds, (sc, best_cand["code"], False, 23700 + idx + ds, 14000, None)))

    with ProcessPoolExecutor(max_workers=3) as ex:
        futs = [(sid, tag, seed, ex.submit(_ag1_worker, arg)) for sid, tag, seed, arg in stress_tasks]
        for sid, tag, seed, f in futs:
            res = f.result()
            safety.total_sandbox_runs += 1
            if tag == "no_spinal_cbf":
                winners[sid]["no_spinal_cbf"] = res
            else:
                winners[sid]["extra_noise_seeds"].append({"tag": tag, "seed": seed, "result": res})
            print(
                f"  [Stress] {sid[:6]} {tag:14s}: ok={res['success']} metric={res['physical_audit'].get('task_metric')} "
                f"haz={res['physical_audit'].get('hazard_contact_steps')} clr={res['physical_audit'].get('exact_min_wholebody_link_hazard_clearance_mm')}",
                flush=True,
            )

    post_ram, _ = query_system_ram_gib()
    hw_summary = orch.summary()
    assert "torch" not in sys.modules, "Zero-torch parent violated at teardown!"

    r1_pass_union = sum(
        1 for sc in AG1_SCENES
        if any(ag1_lab_runs[lab][sc["scene_id"]]["rounds"][0]["eval"]["success"] for lab in ("gemma4", "qwen4"))
    )
    final_pass_union = sum(1 for sc in AG1_SCENES if winners[sc["scene_id"]]["canonical_success"])
    r1_pass_by_lab = {
        lab: sum(1 for sc in AG1_SCENES if ag1_lab_runs[lab][sc["scene_id"]]["rounds"][0]["eval"]["success"])
        for lab in ("gemma4", "qwen4")
    }
    final_pass_by_lab = {
        lab: sum(1 for sc in AG1_SCENES if any(r["eval"]["success"] for r in ag1_lab_runs[lab][sc["scene_id"]]["rounds"]))
        for lab in ("gemma4", "qwen4")
    }

    report = {
        "milestone": "Milestone_AG_Plus_Cut1_ZeroFSM_CodeAsPolicy_U1_TreeSort_LowRAM",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "parent_torch_imported": ("torch" in sys.modules),
        "post_cpu_system_ram_GiB": post_ram,
        "hardware_telemetry": hw_summary,
        "safety_audit": safety.summary(),
        "phase_ag1_cut1_code_as_policy_u1": {
            "round1_only_pass_by_lab": r1_pass_by_lab,
            "self_repaired_pass_by_lab": final_pass_by_lab,
            "round1_only_union_pass": f"{r1_pass_union}/2",
            "self_repaired_union_pass": f"{final_pass_union}/2",
            "pre_scans": pre_scans,
            "lab_runs": ag1_lab_runs,
            "winners_ablation_and_multiseed": winners,
        },
        "phase_ag2_treesort_complete_lean4": ag2_report,
    }

    out_json = ROOT / "tier3_live" / "results" / "tier3_milestone_ag_plus_cut1_codepolicy_u1_treesort_lowram_report.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n================ MILESTONE AG SUMMARY ================", flush=True)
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
        "ag1_r1_by_lab": r1_pass_by_lab,
        "ag1_final_by_lab": final_pass_by_lab,
        "ag1_union": f"{r1_pass_union}/2 -> {final_pass_union}/2",
        "ag2_lean4": f"{ag2_report.get('main_proved_count')}/{ag2_report.get('main_total')} (vault={ag2_report.get('total_vault_lemmas')}, warns={ag2_report.get('monolithic_warnings')})",
        "report_path": str(out_json),
    }, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
