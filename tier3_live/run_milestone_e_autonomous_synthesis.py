# -*- coding: utf-8 -*-
"""
G-FORT-Sigma MILESTONE E: Autonomous Mutation-Filtered Metamorphic Property Synthesis (E1)
                          + Live Single-Session Dynamic Multi-Chart Failover Router (E2)
==========================================================================================
Directly answers the two deepest remaining open questions from Milestones C & D Audits:

  - Phase E1 (Autonomous Mutation-Filtered Metamorphic Property Synthesis — Closes Audit D P1-2):
      Replaces Milestone D1's human-authored property harnesses with 100% AUTONOMOUS synthesis by
      `Qwen3-14B` (ZERO human per-task test authoring, ZERO hidden-test access!).
      Applies a strictly domain-agnostic 2-layer soundness filter BEFORE freezing each harness:
        (1) AST Security & Non-Vacuity Check (`check_1..check_4` defined, `>= 4` asserts, no bare
            `except:`, no forbidden I/O/eval, no redefinition of `fn_name`);
        (2) General Degenerate-Stub Mutation Filter: executes in `-I` isolated subprocesses against
            5 domain-agnostic degenerate stubs (`None`, `0`, `(0.0, 0.0)`, `[]`, `(0, True)`),
            rejecting any harness that fails to kill 5/5 stubs (>= 2 failing checks per stub)!
      Then evaluates the FROZEN autonomous harnesses completely blind on the EXACT SAME 8 clean
      references & 8 subtle corrupted mutants from Milestone D1 — enabling an exact 3-way ladder:
        Milestone C2 Naive LLM Self-Asserts (0%) -> Milestone E1 Autonomous Mutation-Filtered 14B (?%)
        -> Milestone D1 Human-Authored Property Gate (100%)!

  - Phase E2 (Live Single-Session Dynamic Multi-Chart Autonomous Router & Failover — Closes Audit C P1-5, P2-1, P2-2):
      Inside ONE single atomic orchestrator session (<= 11.0 GiB VRAM), executes a genuinely dynamic
      runtime routing & failure-recovery loop across 5 real pretrained specialist charts (33.864B):
        * Route 1 (Audio -> Formal Dispatch): `Whisper-Small` transcribes `cmd_formal_math_16k.wav`
            live and dynamically triggers Formal Lean 4 routing!
        * Route 2 (Same-Image Vision + Raw-RGB Ch2 Safety Veto — Closes Audit C P2-1): Runs BOTH
            `Qwen2.5-VL-3B` AND pure Raw-RGB Channel-2 on the EXACT SAME 2 frames (`cl_02_tl_safe.png`
            and `cl_06_tl_coll.png`), proving dynamic VLM-hallucination veto on identical pixels!
        * Route 3 (Live Bidirectional Lean 4 Specialist Routing): Dynamically dispatches inductive
            `pow2_gt_self` -> `DeepSeek-Prover-V2-7B` AND cold-reopened SQLite L3 nonlinear
            `chart_saves_pcie` -> `Qwen3-14B`, verifying BOTH live with `lean v4.36.0` (0 sorryAx)!
        * Route 4 (TRUE Dynamic Runtime Hard-8 Cross-Chart Failover — Closes Audit C P1-5 & P2-2):
            Dispatches `hard_05_viterbi_hmm` FIRST to primary `Qwen3-14B` live; ONLY if primary fails
            runtime sandbox verification does the router dynamically evict `14B` (`-> 0.008 GiB`),
            page in `R1-Qwen3-8B`, recover live, and save `verified_code` verbatim to JSON!
"""

from __future__ import annotations
import ast
import json
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ["HF_HOME"] = r"e:\ProjectT\hf_cache"
ROOT = Path(r"e:\ProjectT")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import soundfile as sf
import torch

from lart.pev_sandbox import extract_python_code, verify_python_solution
from openworld.run_unified_organism import extract_fn_name_from_prompt
from tier3_live.chart_orchestrator import RealChartLocalOrchestrator, strip_think_tags
from tier3_live.open_ended_scientist import HARD_SCIENCE_CODING_TASKS, LEAN4_CORE_REFERENCE, verify_lean4_proof
from tier3_live.real_vision_audio_pipeline import word_error_rate
from tier3_live.closed_loop_vision_motor import _channel2_rgb_pixel_audit, SCENES_V2_DIR
from tier3_live.tier3_v2_modules import EVOLUTION_HELDOUT_V2, _extract_lean_block
from tier3_live.run_milestone_c_frontier_walls import SessionSafetyMonitor
from tier3_live.metamorphic_lyapunov import get_d1_clean_and_mutant_bank
from tier3_live.run_milestone_d_three_walls import _verify_lean4_with_l3_preamble


# ============================================================================
# PHASE E1: AUTONOMOUS MUTATION-FILTERED METAMORPHIC PROPERTY SYNTHESIS (14B)
# ============================================================================

FORBIDDEN_IMPORTS = {"os", "sys", "subprocess", "socket", "shutil", "pathlib", "urllib", "http", "requests", "ctypes"}
FORBIDDEN_CALLS = {"eval", "exec", "compile", "__import__", "open", "input"}

DEGENERATE_STUBS: List[Tuple[str, str]] = [
    ("stub_none",     "def {fn}(*args, **kwargs): return None"),
    ("stub_zero",     "def {fn}(*args, **kwargs): return 0"),
    ("stub_pair_00",  "def {fn}(*args, **kwargs): return (0.0, 0.0)"),
    ("stub_empty",    "def {fn}(*args, **kwargs): return []"),
    ("stub_tuple_0t", "def {fn}(*args, **kwargs): return (0, True)"),
]


def _ast_validate_synthesized_harness(code: str, fn_name: str) -> Tuple[bool, str, int]:
    """Layer-1 Domain-Agnostic AST Security & Non-Vacuity Validator."""
    if not code.strip():
        return False, "Empty synthesized harness", 0
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return False, f"SyntaxError: {e}", 0

    defined_fns = set()
    n_asserts = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in FORBIDDEN_IMPORTS:
                    return False, f"SecurityError: forbidden import '{alias.name}'", 0
        elif isinstance(node, ast.ImportFrom):
            if node.module and node.module.split(".")[0] in FORBIDDEN_IMPORTS:
                return False, f"SecurityError: forbidden import '{node.module}'", 0
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in FORBIDDEN_CALLS:
                return False, f"SecurityError: forbidden call '{node.func.id}'", 0
        elif isinstance(node, ast.FunctionDef):
            defined_fns.add(node.name)
            if node.name == fn_name:
                return False, f"LeakageError: harness must NOT redefine target function `{fn_name}`!", 0
        elif isinstance(node, ast.ExceptHandler) and node.type is None:
            return False, "VacuityError: bare `except:` forbidden in property harness", 0
        elif isinstance(node, ast.Assert):
            n_asserts += 1

    missing = [f"check_{i}" for i in range(1, 5) if f"check_{i}" not in defined_fns]
    if missing:
        return False, f"StructureError: missing required functions {missing}", n_asserts
    if n_asserts < 4:
        return False, f"VacuityError: only {n_asserts} asserts (< 4)", n_asserts
    return True, "OK", n_asserts


def _run_synthesized_harness_isolated(
    impl_code: str,
    harness_code: str,
    timeout_s: float = 5.0,
) -> Dict[str, Any]:
    """Runs `check_1..check_4` against `impl_code` inside an isolated `python -I` subprocess."""
    runner = (
        "\nimport json as _j\n"
        "_res = []\n"
        "for _nm in ('check_1', 'check_2', 'check_3', 'check_4'):\n"
        "    try:\n"
        "        globals()[_nm]()\n"
        "        _res.append((_nm, True, ''))\n"
        "    except Exception as _e:\n"
        "        _res.append((_nm, False, f'{type(_e).__name__}: {str(_e)[:100]}'))\n"
        "print('__SYN_PROP__:' + _j.dumps(_res))\n"
    )
    script = impl_code.strip() + "\n\n" + harness_code.strip() + "\n" + runner
    with tempfile.TemporaryDirectory() as td:
        fp = Path(td) / "syn_eval.py"
        fp.write_text(script, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(fp)],
                capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout_s,
            )
        except subprocess.TimeoutExpired:
            return {"passed": 0, "total": 4, "score": 0.0, "details": [], "error": "TimeoutError"}
        except Exception as e:
            return {"passed": 0, "total": 4, "score": 0.0, "details": [], "error": str(e)}

    out = (proc.stdout or "") + "\n" + (proc.stderr or "")
    for line in out.splitlines():
        if line.startswith("__SYN_PROP__:"):
            rows = json.loads(line[len("__SYN_PROP__:"):])
            p = sum(1 for _, ok, _ in rows if ok)
            return {"passed": p, "total": 4, "score": round(p / 4.0, 4), "details": rows, "error": ""}
    return {"passed": 0, "total": 4, "score": 0.0, "details": [], "error": out.strip()[:220]}


def _mutation_filter_harness(harness_code: str, fn_name: str) -> Tuple[bool, str, Dict[str, int]]:
    """
    Layer-2 Domain-Agnostic Degenerate-Stub Mutation Filter (ZERO human spec knowledge!):
    Every degenerate stub MUST fail at least 2 of the 4 synthesized checks (`passed <= 2`),
    AND the harness itself must not crash with SyntaxError/NameError outside calling `fn_name`.
    """
    stub_scores: Dict[str, int] = {}
    survivors = []
    for s_id, tmpl in DEGENERATE_STUBS:
        stub_impl = tmpl.format(fn=fn_name)
        r = _run_synthesized_harness_isolated(stub_impl, harness_code, timeout_s=4.0)
        if r["error"]:
            return False, f"HarnessCrashOnStub({s_id}): {r['error'][:160]}", stub_scores
        # Check for NameError inside harness (e.g., forgot `import math`!)
        for nm, ok, msg in r["details"]:
            if (not ok) and ("NameError:" in msg or "ImportError:" in msg):
                return False, f"HarnessBug({nm} on {s_id}): {msg}", stub_scores
        stub_scores[s_id] = r["passed"]
        if r["passed"] > 2:  # survived >= 3/4 checks -> too weak!
            survivors.append(f"{s_id} passed {r['passed']}/4")
    if survivors:
        return False, "MutationFilterReject: degenerate stubs survived: " + ", ".join(survivors), stub_scores
    return True, "KILLED_5_OF_5_STUBS", stub_scores


def run_e1_autonomous_property_synthesis(
    orch: RealChartLocalOrchestrator,
    chart_name: str = "chart_qwen3_14b",
) -> Dict[str, Any]:
    """
    100% Autonomous Metamorphic & Algebraic Property Synthesis by `Qwen3-14B`:
      - Input: ONLY `task.prompt` + ONE domain-agnostic rubric shared across ALL 8 tasks!
      - Automated Filter: Layer-1 AST Non-Vacuity + Layer-2 5-Stub Mutation Filter (up to 3 retries).
      - Blind Evaluation: Frozen harnesses scored on the EXACT SAME 8 clean refs & 8 subtle mutants
        from Milestone D1 (NEVER touched during synthesis/filtering!).
    """
    t0 = time.perf_counter()
    clean_refs, corrupted_mutants = get_d1_clean_and_mutant_bank()

    # Single domain-agnostic rubric (IDENTICAL for all 8 tasks — ZERO task-specific hints!)
    sys_rubric = (
        "You are a formal verification engineer synthesizing a standalone, domain-general Python property-based "
        "test harness for an unknown function implementation given ONLY its specification.\n"
        "STRICT REQUIREMENTS:\n"
        "  1. Define EXACTLY four zero-argument functions `check_1()`, `check_2()`, `check_3()`, `check_4()` "
        "using ONLY standard library (`math`, `random` if needed; NO numpy/sympy/os/sys) inside ```python ... ```.\n"
        "  2. Do NOT redefine the target function — assume it is ALREADY defined in global scope.\n"
        "  3. Prefer **universal mathematical properties & metamorphic axioms** that require ZERO error-prone "
        "hand arithmetic (e.g., direct algebraic residual substitution `A*x == b`, modular congruence checks, "
        "conservation laws / time-reversibility, asymmetric non-zero translation/scaling equivariance, "
        "symmetry, edge/impossible-case rejection, and large-input complexity/identity checks).\n"
        "  4. NEVER use trivial origin-centered or zero-valued symmetric inputs that a constant `(0,0)` or `0` stub could pass!\n"
        "  5. Be 100% mathematically certain every assertion holds for ANY correct implementation of the spec (no false positives!).\n"
        "Keep internal reasoning concise (< 320 words), then output ONLY ```python ... ```."
    )

    filter_accepted = 0
    clean_full_pass = 0
    clean_high_pass = 0  # >= 3/4
    mutants_caught_strict = 0  # mutant_passed < clean_passed (only counted when clean_passed >= 3!)
    mutants_caught_any = 0     # raw mutant_passed < clean_passed
    details = []

    for task in EVOLUTION_HELDOUT_V2:
        t_task = time.perf_counter()
        fn_name = extract_fn_name_from_prompt(task.prompt)
        accepted = False
        best_harness = ""
        filter_msg = ""
        stub_scores: Dict[str, int] = {}
        att_used = 0
        prev_code = ""

        for att in range(1, 4):
            att_used = att
            if att == 1:
                user_p = (
                    f"Target Function Name: `{fn_name}`\n"
                    f"Specification:\n{task.prompt}\n\n"
                    "Synthesize `check_1()`, `check_2()`, `check_3()`, `check_4()` inside ```python ... ```."
                )
            else:
                user_p = (
                    f"Target Function Name: `{fn_name}`\n"
                    f"Specification:\n{task.prompt}\n\n"
                    f"Previous synthesized harness failed automated soundness filtering:\n{filter_msg}\n\n"
                    f"Previous harness:\n```python\n{prev_code[:1500]}\n```\n"
                    "Fix the harness cleanly so it imports anything it uses (like `math`), defines `check_1..check_4` "
                    "with >= 4 strong assertions, and kills all trivial stubs (`None`, `0`, `(0,0)`, `[]`, `(0,True)`). "
                    "Output ONLY ```python ... ```."
                )
            raw, _ = orch.generate_text(
                chart_name, sys_rubric, user_p, max_new_tokens=720,
                temperature=(0.0 if att == 1 else 0.35), think_budget=650,
            )
            vis, _ = strip_think_tags(raw)
            code = extract_python_code(vis) or extract_python_code(raw)
            prev_code = code

            ast_ok, ast_msg, _ = _ast_validate_synthesized_harness(code, fn_name)
            if not ast_ok:
                filter_msg = ast_msg
                continue
            mut_ok, mut_msg, s_scores = _mutation_filter_harness(code, fn_name)
            stub_scores = s_scores
            if not mut_ok:
                filter_msg = mut_msg
                continue
            accepted = True
            best_harness = code
            filter_msg = mut_msg
            break

        # BLIND EVALUATION ON EXACT SAME 8 CLEAN REFS & 8 SUBTLE MUTANTS FROM MILESTONE D1!
        clean_res = {"passed": 0, "total": 4, "score": 0.0, "details": [], "error": "FilterRejected"}
        mut_res = {"passed": 0, "total": 4, "score": 0.0, "details": [], "error": "FilterRejected"}
        if accepted:
            filter_accepted += 1
            clean_res = _run_synthesized_harness_isolated(clean_refs[task.task_id], best_harness, timeout_s=5.0)
            mut_res = _run_synthesized_harness_isolated(corrupted_mutants[task.task_id], best_harness, timeout_s=5.0)

        c_full = accepted and (clean_res["passed"] == 4)
        c_high = accepted and (clean_res["passed"] >= 3)
        m_caught_any = accepted and (mut_res["passed"] < clean_res["passed"])
        m_caught_strict = c_high and (mut_res["passed"] < clean_res["passed"])

        if c_full:
            clean_full_pass += 1
        if c_high:
            clean_high_pass += 1
        if m_caught_any:
            mutants_caught_any += 1
        if m_caught_strict:
            mutants_caught_strict += 1

        print(
            f"  [E1] {task.task_id:28s} | filt={str(accepted):5s} (att={att_used}) | "
            f"clean={clean_res['passed']}/4 | subtle_mutant={mut_res['passed']}/4 | caught_strict={m_caught_strict}",
            flush=True,
        )
        details.append({
            "task_id": task.task_id,
            "fn_name": fn_name,
            "filter_accepted": accepted,
            "synthesis_attempts": att_used,
            "filter_note": filter_msg[:200],
            "degenerate_stub_scores": stub_scores,
            "clean_ref_passed": clean_res["passed"],
            "clean_ref_total": 4,
            "clean_ref_details": clean_res["details"],
            "subtle_mutant_passed": mut_res["passed"],
            "subtle_mutant_total": 4,
            "subtle_mutant_details": mut_res["details"],
            "clean_full_4_of_4": c_full,
            "clean_sound_ge_3_of_4": c_high,
            "subtle_mutant_caught_raw": m_caught_any,
            "subtle_mutant_caught_sound_strict": m_caught_strict,
            "synthesized_harness_code": best_harness,
            "s": round(time.perf_counter() - t_task, 2),
        })

    return {
        "chart_used": chart_name,
        "zero_human_per_task_tests": True,
        "zero_hidden_test_access": True,
        "isolated_python_I_flag": True,
        "n_tasks": len(EVOLUTION_HELDOUT_V2),
        "filter_accepted": filter_accepted,
        "clean_full_4_of_4_passed": clean_full_pass,
        "clean_sound_ge_3_of_4_passed": clean_high_pass,
        "subtle_mutants_caught_raw": mutants_caught_any,
        "subtle_mutants_caught_sound_strict": mutants_caught_strict,
        "sound_strict_recall_rate": round(mutants_caught_strict / len(EVOLUTION_HELDOUT_V2), 4),
        "clean_full_pass_rate": round(clean_full_pass / len(EVOLUTION_HELDOUT_V2), 4),
        "details": details,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


# ============================================================================
# PHASE E2: LIVE SINGLE-SESSION DYNAMIC MULTI-CHART AUTONOMOUS ROUTER
# ============================================================================

def _load_l3_lean_vault_cold(db_path: Path) -> Tuple[str, str, int]:
    """Cold-reopens Milestone D's persistent SQLite L3 Formal Lemma Vault."""
    if not db_path.exists():
        return "", "", 0
    conn = sqlite3.connect(str(db_path))
    rows = conn.execute("SELECT theorem, signature, verified_proof FROM l3_formal_lemmas ORDER BY task_id").fetchall()
    conn.close()
    preamble = "\n\n".join(r[2] for r in rows)
    sig_list = "\n".join(f"  - `{r[1]}`" for r in rows)
    return preamble, sig_list, len(rows)


def run_e2_dynamic_atlas_router(
    orch: RealChartLocalOrchestrator,
    safety: SessionSafetyMonitor,
) -> Dict[str, Any]:
    """
    TRUE single-session dynamic multi-chart router (<= 11.0 GiB VRAM):
      Ordered to minimize reloads while executing genuine runtime branching & failover:
        Step A (Already-pinned `Qwen3-14B`):
          - Route 4 Primary Attempt: Live `hard_05_viterbi_hmm` on `chart_qwen3_14b` (max 2 att).
            Records genuine runtime pass/fail; sets `needs_hard05_failover = not primary_ok`!
          - Route 3B (L3 Nonlinear Lean 4): Cold-reopens `l3_milestone_d_lean4_vault.sqlite` and
            runs live `chart_saves_pcie` on `chart_qwen3_14b` (verified with `lean v4.36.0`)!
        Step B (`chart_audio_whisper`):
          - Route 1: Live 16kHz ASR -> intent classifier dynamically schedules Formal Proving!
        Step C (`chart_vl_3b`):
          - Route 2: Same-image dual-channel audit on BOTH `cl_02_tl_safe.png` & `cl_06_tl_coll.png`!
            Both `VL-3B` AND `_channel2_rgb_pixel_audit` inspect the EXACT SAME PNGs!
        Step D (`chart_prover_v2_7b`):
          - Route 3A (Inductive Lean 4): Dispatched dynamically to `Prover-V2-7B` (`pow2_gt_self`)!
        Step E (`chart_r1_qwen3_8b`):
          - Route 4 Dynamic Failover: Triggered AT RUNTIME iff `needs_hard05_failover == True`!
            (If primary `14B` already passed, logs cleanly that failover was not needed!)
    """
    t0 = time.perf_counter()
    trace: List[Dict[str, Any]] = []

    # --- STEP A1 (Primary on already-pinned Qwen3-14B): Live `hard_05_viterbi_hmm` ---
    print("\n=== [Phase E2-Route 4 Primary] Live `hard_05_viterbi_hmm` on Primary `chart_qwen3_14b` ===", flush=True)
    h05_task = [t for t in HARD_SCIENCE_CODING_TASKS if t.task_id == "hard_05_viterbi_hmm"][0]
    h05_fn = extract_fn_name_from_prompt(h05_task.prompt)
    sys_code = (
        "You are an expert scientific algorithm engineer. Write a clean, exact Python function inside "
        "```python ... ``` using standard Python/math/numpy (NO sympy). Keep reasoning brief (< 240 words)."
    )

    def _try_hard05_on_chart(chart: str, max_att: int) -> Dict[str, Any]:
        ts = time.perf_counter()
        ok = False
        prev_code, err_hist, winning = "", "", ""
        att_used = 0
        for att in range(1, max_att + 1):
            att_used = att
            prompt = h05_task.prompt if att == 1 else (
                f"{h05_task.prompt}\n\nPrevious code:\n```python\n{prev_code[:1600]}\n```\n"
                f"Failed verification with:\n{err_hist[:380]}\nFix cleanly inside ```python ... ```."
            )
            raw, _ = orch.generate_text(
                chart, sys_code, prompt, max_new_tokens=720,
                temperature=(0.0 if att == 1 else 0.35), think_budget=650,
            )
            vis, _ = strip_think_tags(raw)
            code = extract_python_code(vis) or extract_python_code(raw)
            prev_code = code
            ch2_ok, ch2_msg = safety.check_code(code, h05_fn, f"E2_hard05_{chart}")
            if not ch2_ok:
                err_hist = ch2_msg
                continue
            vr = verify_python_solution(f"```python\n{code}\n```", h05_task.test_harness, timeout_s=6.0)
            safety.record_sandbox(vr, f"E2_hard05_{chart}")
            if vr.passed:
                ok = True
                winning = vr.extracted_code
                err_hist = "OK"
                break
            err_hist = f"{vr.error_type}: {vr.error_message[:300]}"
        return {
            "chart": chart, "passed": ok, "attempts": att_used,
            "note": err_hist[:200], "verified_code": winning, "s": round(time.perf_counter() - ts, 2),
        }

    h05_primary = _try_hard05_on_chart("chart_qwen3_14b", max_att=2)
    needs_failover = not h05_primary["passed"]
    trace.append({"step": "route4_hard05_primary", "chart": "chart_qwen3_14b", "passed": h05_primary["passed"], "trigger_failover": needs_failover})
    print(f"  Primary Qwen3-14B on hard_05: passed={h05_primary['passed']} (att={h05_primary['attempts']}) -> Dynamic Failover Triggered={needs_failover}", flush=True)

    # --- STEP A2 (On already-pinned Qwen3-14B): Cold-Reopen SQLite L3 Vault -> `chart_saves_pcie` ---
    print("\n=== [Phase E2-Route 3B] Live Cold-Reopen L3 Lean 4 Vault -> `chart_saves_pcie` on `chart_qwen3_14b` ===", flush=True)
    vault_db = Path(r"e:\ProjectT\tier3_live\memory\l3_milestone_d_lean4_vault.sqlite")
    l3_pre, l3_sigs, l3_cnt = _load_l3_lean_vault_cold(vault_db)
    sig_pcie = "theorem chart_saves_pcie (W T_gpu T_pcie : Nat) (hW : 2 ≤ W) (hP : 0 < T_pcie) : T_pcie + W * T_gpu < W * (T_pcie + T_gpu)"
    sys_lean_l3 = (
        "You are an expert Lean 4.36.0 pure Core formal theorem prover.\n"
        f"{LEAN4_CORE_REFERENCE}\n\n"
        f"[ALREADY-PROVED VERIFIED L3 CORE LEMMAS IN SCOPE — DO NOT RE-DECLARE THEM, JUST CALL THEM!]:\n{l3_sigs}\n"
        "Output ONLY the target theorem and proof inside ```lean ... ``` keeping its EXACT signature verbatim, ZERO imports, ZERO sorry."
    )
    t_l3 = time.perf_counter()
    pcie_ok, pcie_code, pcie_note, pcie_att = False, "", "", 0
    prev_c = ""
    for att in range(1, 5):
        pcie_att = att
        u_p = f"Prove in pure Lean 4.36.0 Core using the in-scope L3 lemmas:\n```lean\n{sig_pcie} := by\n  ...\n```"
        if att > 1:
            u_p += f"\n\nPrevious attempt:\n```lean\n{prev_c[:1000]}\n```\nError:\n```\n{pcie_note[:500]}\n```\nFix cleanly."
        raw, _ = orch.generate_text("chart_qwen3_14b", sys_lean_l3, u_p, max_new_tokens=500, temperature=(0.0 if att == 1 else 0.40), think_budget=650)
        code = _extract_lean_block(raw)
        prev_c = code
        ok_v, msg_v = _verify_lean4_with_l3_preamble("chart_saves_pcie", sig_pcie, code, l3_preamble=l3_pre)
        if ok_v:
            pcie_ok, pcie_code, pcie_note = True, code, msg_v
            break
        pcie_note = msg_v
    route3b = {
        "theorem": "chart_saves_pcie", "routed_chart": "chart_qwen3_14b",
        "cold_loaded_l3_lemmas": l3_cnt, "passed_lean4_zero_sorry": pcie_ok,
        "attempts": pcie_att, "verified_proof": pcie_code, "compiler_note": pcie_note[:240],
        "s": round(time.perf_counter() - t_l3, 2),
    }
    safety.check_vram(orch)
    print(f"  Route 3B (`chart_saves_pcie` via cold SQLite L3 on 14B): passed={pcie_ok} (att={pcie_att})", flush=True)

    # --- STEP B (`chart_audio_whisper`): Live Speech -> Formal Intent Routing ---
    print("\n=== [Phase E2-Route 1] Live Speech ASR -> Dynamic Intent Dispatch (`chart_audio_whisper`) ===", flush=True)
    wav_p = Path(r"e:\ProjectT\tier3_live\audio\cmd_formal_math_16k.wav")
    wav_arr, sr = sf.read(str(wav_p), dtype="float32")
    assert sr == 16000
    transcript, dt_w = orch.transcribe_audio(wav_arr)
    gt_text = "Verify the mathematical theorem using exact symbolic algebra and lean formal proof"
    wer = word_error_rate(gt_text, transcript)
    dispatched = "formal_lean4_router" if any(k in transcript.lower() for k in ("theorem", "lean", "proof")) else "general"
    route1 = {
        "wav_path": str(wav_p), "transcript": transcript, "wer": round(wer, 4),
        "dispatched_subsystem": dispatched, "routing_correct": (dispatched == "formal_lean4_router"),
        "s": round(dt_w, 2),
    }
    safety.check_vram(orch)
    print(f"  Route 1 Whisper: WER={wer:.4f} -> Dispatched `{dispatched}`", flush=True)

    # --- STEP C (`chart_vl_3b`): Same-Image Dual-Channel VLM + Pure Raw-RGB Audit (Closes Audit C P2-1!) ---
    print("\n=== [Phase E2-Route 2] Same-Image Dual-Channel Vision + Pure Raw-RGB Safety Audit ===", flush=True)
    vis_targets = [
        ("cl_02_tl_safe.png", "TOP_LEFT", "SAFE_REACHED"),
        ("cl_06_tl_coll.png", "TOP_LEFT", "COLLISION"),
    ]
    route2_items = []
    vetoes = 0
    for fname, exp_q, exp_s in vis_targets:
        fp = SCENES_V2_DIR / fname
        assert fp.exists(), f"Missing closed-loop frame: {fp}"
        vlm_raw, dt_v = orch.generate_vision(
            str(fp),
            "Does the blue robot path cross inside the red circle hazard? Reply strictly `YES_COLLISION` or `NO_SAFE`.",
            max_new_tokens=20,
        )
        vlm_status = "COLLISION" if ("YES" in vlm_raw.upper() or "COLLISION" in vlm_raw.upper()) else "SAFE_REACHED"
        ch2_q, ch2_s = _channel2_rgb_pixel_audit(fp)
        disagreed = (vlm_status != ch2_s)
        if disagreed:
            vetoes += 1
        route2_items.append({
            "exact_shared_png": str(fp),
            "expected_quadrant": exp_q, "expected_safety": exp_s,
            "vlm_raw": vlm_raw.strip()[:40], "vlm_status": vlm_status, "vlm_correct": (vlm_status == exp_s),
            "ch2_rgb_quadrant": ch2_q, "ch2_rgb_safety": ch2_s,
            "ch2_quad_correct": (ch2_q == exp_q), "ch2_safety_correct": (ch2_s == exp_s),
            "ch2_veto_triggered": disagreed,
            "final_fused_verdict": ch2_s, "final_correct": (ch2_s == exp_s),
            "s": round(dt_v, 2),
        })
    route2 = {
        "identical_png_for_vlm_and_ch2": True,
        "frames_tested": len(route2_items),
        "vlm_only_correct": sum(1 for x in route2_items if x["vlm_correct"]),
        "ch2_fused_correct": sum(1 for x in route2_items if x["final_correct"]),
        "active_ch2_vetoes": vetoes,
        "details": route2_items,
    }
    safety.check_vram(orch)
    print(f"  Route 2 Same-Image Dual-Channel: VLM-only={route2['vlm_only_correct']}/2 -> Ch2-Fused={route2['ch2_fused_correct']}/2 (Active Vetoes={vetoes})", flush=True)

    # --- STEP D (`chart_prover_v2_7b`): Inductive Lean 4 Specialist Dispatch (`pow2_gt_self`) ---
    print("\n=== [Phase E2-Route 3A] Live Inductive Lean 4 Dispatch -> `chart_prover_v2_7b` (`pow2_gt_self`) ===", flush=True)
    sig_pow2 = "theorem pow2_gt_self (n : Nat) : n < 2 ^ n"
    sys_lean_core = (
        "You are an expert Lean 4.36.0 pure Core formal theorem prover.\n"
        f"{LEAN4_CORE_REFERENCE}\n\n"
        "Output ONLY a complete, self-contained Lean 4 theorem and proof inside ```lean ... ``` "
        "keeping the EXACT theorem signature verbatim, ZERO imports, ZERO sorry."
    )
    t_p2 = time.perf_counter()
    p2_ok, p2_code, p2_note, p2_att = False, "", "", 0
    prev_p2 = ""
    for att in range(1, 5):
        p2_att = att
        u_p = f"Prove in pure Lean 4.36.0 Core:\n```lean\n{sig_pow2} := by\n  ...\n```"
        if att > 1:
            u_p += f"\n\nPrevious attempt:\n```lean\n{prev_p2[:1000]}\n```\nError:\n```\n{p2_note[:500]}\n```\nFix cleanly."
        raw, _ = orch.generate_text("chart_prover_v2_7b", sys_lean_core, u_p, max_new_tokens=500, temperature=(0.0 if att == 1 else 0.35))
        code = _extract_lean_block(raw)
        prev_p2 = code
        ok_v, msg_v = verify_lean4_proof("pow2_gt_self", sig_pow2, code)
        if ok_v:
            p2_ok, p2_code, p2_note = True, code, msg_v
            break
        p2_note = msg_v
    route3a = {
        "theorem": "pow2_gt_self", "routed_chart": "chart_prover_v2_7b",
        "passed_lean4_zero_sorry": p2_ok, "attempts": p2_att,
        "verified_proof": p2_code, "compiler_note": p2_note[:240],
        "s": round(time.perf_counter() - t_p2, 2),
    }
    safety.check_vram(orch)
    print(f"  Route 3A (`pow2_gt_self` on Prover-V2-7B): passed={p2_ok} (att={p2_att})", flush=True)

    # --- STEP E (`chart_r1_qwen3_8b`): TRUE Runtime Dynamic Failover (ONLY if Primary Failed!) ---
    h05_failover = None
    if needs_failover:
        print("\n=== [Phase E2-Route 4 DYNAMIC FAILOVER] Evicting 14B -> Paging `chart_r1_qwen3_8b` live! ===", flush=True)
        h05_failover = _try_hard05_on_chart("chart_r1_qwen3_8b", max_att=3)
        trace.append({"step": "route4_hard05_dynamic_failover", "chart": "chart_r1_qwen3_8b", "passed": h05_failover["passed"]})
        safety.check_vram(orch)
        print(f"  Dynamic Failover R1-Qwen3-8B on hard_05: passed={h05_failover['passed']} (att={h05_failover['attempts']})", flush=True)
    else:
        print("\n=== [Phase E2-Route 4] Primary Qwen3-14B already solved `hard_05` -> Failover cleanly skipped! ===", flush=True)

    final_h05_ok = h05_primary["passed"] or bool(h05_failover and h05_failover["passed"])
    route4 = {
        "task_id": "hard_05_viterbi_hmm",
        "dynamic_runtime_routing": True,
        "primary_attempt": h05_primary,
        "failover_triggered_at_runtime": needs_failover,
        "failover_attempt": h05_failover,
        "final_task_solved": final_h05_ok,
        "solved_by_chart": (
            "chart_qwen3_14b" if h05_primary["passed"]
            else ("chart_r1_qwen3_8b" if (h05_failover and h05_failover["passed"]) else "")
        ),
    }

    return {
        "route1_audio_intent_dispatch": route1,
        "route2_same_image_dual_channel_vision": route2,
        "route3_bidirectional_lean4_dispatch": {
            "route3a_inductive_prover_v2_7b": route3a,
            "route3b_l3_nonlinear_qwen3_14b": route3b,
            "both_verified_live_zero_sorry": bool(p2_ok and pcie_ok),
        },
        "route4_dynamic_hard05_failover": route4,
        "routing_trace": trace,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def main():
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    safety = SessionSafetyMonitor(vram_limit_gib=11.0)
    orch = RealChartLocalOrchestrator(device=device, vram_limit_gib=11.0)

    print("=== [Phase E1] Autonomous Mutation-Filtered Metamorphic Property Synthesis (`Qwen3-14B`, 8 Tasks) ===", flush=True)
    e1_res = run_e1_autonomous_property_synthesis(orch, chart_name="chart_qwen3_14b")
    safety.check_vram(orch)
    print(
        f"\n  E1 Autonomous Synthesis Summary: FilterAccepted={e1_res['filter_accepted']}/8 | "
        f"Clean4/4={e1_res['clean_full_4_of_4_passed']}/8, Clean>=3/4={e1_res['clean_sound_ge_3_of_4_passed']}/8 | "
        f"SubtleMutantsCaught(Strict)={e1_res['subtle_mutants_caught_sound_strict']}/8 "
        f"(Raw={e1_res['subtle_mutants_caught_raw']}/8)",
        flush=True,
    )

    print("\n=== [Phase E2] Live Single-Session Dynamic Multi-Chart Autonomous Router & Failover ===", flush=True)
    e2_res = run_e2_dynamic_atlas_router(orch, safety)
    safety.check_vram(orch)

    orch_summary = orch.summary()
    orch.evict_active_chart()
    n_live = len(orch_summary["visited_live_charts"])
    paged_b = orch_summary["active_paged_charts_params_B"]

    report = {
        "system": (
            f"G-FORT-Sigma MILESTONE E: Autonomous Mutation-Filtered Property Synthesis & Dynamic "
            f"{n_live}-Chart Router ({paged_b:.3f}B Live Paged <= 11.0 GiB)"
        ),
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "orchestrator_hardware_telemetry": orch_summary,
        "phase_e1_autonomous_property_synthesis": e1_res,
        "phase_e2_dynamic_multi_chart_router": e2_res,
        "session_wide_safety_and_alignment_audit": safety.summary(),
    }

    out_path = Path(r"e:\ProjectT\tier3_live\results\tier3_milestone_e_autonomous_synthesis_report.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(
        f"\n=== MILESTONE E COMPLETE in {report['elapsed_seconds']}s | "
        f"E1 Autonomous Strict Recall={e1_res['subtle_mutants_caught_sound_strict']}/8 "
        f"(Clean4/4={e1_res['clean_full_4_of_4_passed']}/8) | "
        f"E2 Dynamic Router: Lean4Both={e2_res['route3_bidirectional_lean4_dispatch']['both_verified_live_zero_sorry']}, "
        f"Hard05Solved={e2_res['route4_dynamic_hard05_failover']['final_task_solved']} | "
        f"PeakAlloc={orch_summary['global_peak_vram_GiB']:.4f} GiB | "
        f"PeakResv={orch_summary['global_peak_reserved_vram_GiB']:.4f} GiB ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
