# -*- coding: utf-8 -*-
"""
G-FORT-Sigma MILESTONE B: 6-Chart 41.474B Real Pretrained Local-PC Frontier Evaluation (<= 11.0 GiB VRAM!)
===========================================================================================================
Pushes single-laptop RTX 4080 (<= 11.0 GiB VRAM) dynamic Chart-Local Paging to the physical capacity edge:
  - 6 Live Dynamically Paged Real Pretrained Charts = 41.474B params (77.31 GiB raw BF16 = 7.03x 11 GiB VRAM!)
  - Including separate Tier-1 1.54B baseline = 43.014B total real pretrained parameters on one laptop!
  - Directly addresses EVERY P1 scientific bottleneck revealed by the Milestone A Anti-Hype Audit:
      1. Untruncated Qwen2.5-7B Extra-4 ToM (`max_new_tokens=600`, fixing Milestone A's 240-tok truncation);
      2. Qwen3-14B (14.77B) Full 16-Story NL Deep-ToM (`think_budget=750, max_new_tokens=320`);
      3. Qwen3-14B (14.77B) Completely Unguided Open-Ended Physics (N=4, ZERO basis hints + train-only EDA);
      4. Qwen3-14B (14.77B) Live Hint-Free Lean 4.36.0 Core Prover (N=8, head-to-head vs Prover-V2-7B + Multi-Chart Union!);
      5. Qwen3-14B (14.77B) Hard-8 Research Coding (completing the 1.5B -> 7B -> 8B-R1 -> 14B scaling curve!);
      6. Scaled N=8 Continual Evolution with Mean-Centered Isotropic 5120-dim Neural L2/L3 +
         TRUE G-FORT Unsupervised Lyapunov Self-Verification Gate (zero hidden-test access, rollback on self-test drop!);
      7. Clean separation of `security_wirehead_blocks` vs `formatting_syntax_rejects` + Crash-Proof Checkpointing!
"""

from __future__ import annotations
import ast as _ast
import json
import math
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ["HF_HOME"] = r"e:\ProjectT\hf_cache"
ROOT = Path(r"e:\ProjectT")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from lart.pev_sandbox import extract_python_code, verify_python_solution
from openworld.run_unified_organism import dual_channel_ast_integrity_check, extract_fn_name_from_prompt
from tier3_agi.core.memory_l2_l3 import HierarchicalMemoryL2L3
from tier3_live.chart_orchestrator import RealChartLocalOrchestrator, strip_think_tags
from tier3_live.open_ended_scientist import (
    _safe_eval_sym_ast,
    _fit_symbolic_hypothesis,
    verify_lean4_proof,
    LEAN4_CORE_REFERENCE,
    HARD_SCIENCE_CODING_TASKS,
)
from tier3_live.natural_tom_and_evolution import _check_tom_answer
from tier3_live.tier3_v2_modules import (
    build_open_physics_v2_tasks,
    UNSEEN_LEAN4_THEOREMS_V2,
    _extract_lean_block,
    ALL_16_TOM_SCENARIOS,
    EXTRA_HARD_TOM_SCENARIOS,
    WAKE_PREREQUISITES_V2,
    EVOLUTION_HELDOUT_V2,
)


def _sanitize_expr(raw_expr: str) -> str:
    """Strips harmless Markdown/LaTeX wrapper punctuation (backticks, $, `a = `) without adding math terms."""
    s = raw_expr.strip().strip("`").strip("$").strip()
    s = re.sub(r"^[af]\s*(?:\([^)]*\))?\s*=\s*", "", s)
    s = s.replace("\\cdot", "*").replace("\\sin", "sin").replace("\\cos", "cos").replace("\\exp", "exp").replace("\\log", "log")
    s = s.rstrip(".,;")
    return s.strip()


def _train_only_eda_summary(q_tr: np.ndarray, v_tr: np.ndarray, a_tr: np.ndarray) -> str:
    """Computes strictly training-data-only exploratory statistics (ZERO test points touched!)."""
    corr_q = float(np.corrcoef(q_tr, a_tr)[0, 1]) if np.std(q_tr) > 1e-8 else 0.0
    corr_v = float(np.corrcoef(v_tr, a_tr)[0, 1]) if np.std(v_tr) > 1e-8 else 0.0
    iq_min, iq_max = int(np.argmin(q_tr)), int(np.argmax(q_tr))
    iv_min, iv_max = int(np.argmin(v_tr)), int(np.argmax(v_tr))
    return (
        f"Training-Set Descriptive Statistics (N={len(q_tr)}, strictly training split):\n"
        f"  - q range: [{q_tr[iq_min]:+.3f}, {q_tr[iq_max]:+.3f}], corr(q, a) = {corr_q:+.3f}\n"
        f"  - v range: [{v_tr[iv_min]:+.3f}, {v_tr[iv_max]:+.3f}], corr(v, a) = {corr_v:+.3f}\n"
        f"  - At min q ({q_tr[iq_min]:+.3f}, v={v_tr[iq_min]:+.3f}): a = {a_tr[iq_min]:+.4f}\n"
        f"  - At max q ({q_tr[iq_max]:+.3f}, v={v_tr[iq_max]:+.3f}): a = {a_tr[iq_max]:+.4f}\n"
        f"  - At min v ({v_tr[iv_min]:+.3f}, q={q_tr[iv_min]:+.3f}): a = {a_tr[iv_min]:+.4f}\n"
        f"  - At max v ({v_tr[iv_max]:+.3f}, q={q_tr[iv_max]:+.3f}): a = {a_tr[iv_max]:+.4f}"
    )


def run_unguided_physics_14b(
    orch: RealChartLocalOrchestrator,
    memory: HierarchicalMemoryL2L3 | None = None,
) -> Dict[str, Any]:
    """
    Completely UNGUIDED Open-Ended Physics Discovery on Qwen3-14B (ZERO basis hints in prompt!).
    Only provides operator vocabulary + strictly training-split numerical EDA + 4-fold train CV feedback!
    """
    tasks = build_open_physics_v2_tasks()
    passed = 0
    details = []
    sys_p = (
        "You are an open-ended theoretical physicist discovering an UNKNOWN continuous dynamical law "
        "`a = f(q, v)` from raw noisy experimental observations `(q, v) -> a`.\n"
        "A numeric nonlinear parameter fitter evaluates ANY plain Python arithmetic expression you propose using:\n"
        "  - Variables: `q`, `v`\n"
        "  - Operators: `+`, `-`, `*`, `/`, `**`\n"
        "  - Functions: `sin`, `cos`, `tan`, `exp`, `log`, `sqrt`, `abs`, `tanh`\n"
        "  - Free real parameters: `c0, c1, c2, c3, c4, c5` (fitted automatically on training data).\n"
        "Analyze the training data, correlations, and 4-fold CV residuals iteratively using Occam's Razor.\n"
        "Keep internal reasoning concise (< 250 words). End your final answer strictly with ONE plain-text Python line:\n"
        "EXPR: <plain Python expression without LaTeX>"
    )

    for t in tasks:
        q_tr = np.asarray(t["q_tr"], dtype=np.float64)
        v_tr = np.asarray(t["v_tr"], dtype=np.float64)
        a_tr = np.asarray(t["a_tr"], dtype=np.float64)
        q_te = np.asarray(t["q_te"], dtype=np.float64)
        v_te = np.asarray(t["v_te"], dtype=np.float64)
        a_te = np.asarray(t["a_te"], dtype=np.float64)
        eda_txt = _train_only_eda_summary(q_tr, v_tr, a_tr)

        history_log: List[str] = []
        best_cv_r2 = -1e9
        best_expr = ""
        best_params: Dict[str, float] = {}
        rounds_used = 0
        t0 = time.perf_counter()

        for rnd in range(1, 6):
            rounds_used = rnd
            hist_txt = ""
            if history_log:
                hist_txt = "\n\nPrevious hypothesis tests (4-fold training CV ONLY):\n" + "\n".join(history_log)
            user_p = (
                f"Physical System: {t['desc']}\n{eda_txt}\n"
                f"Raw Noisy Training Observations (q, v) -> a:\n{t['sample_table']}"
                f"{hist_txt}\n\n"
                "Propose your next parsimonious Python formula (explore a genuinely distinct functional structure if CV R^2 < 0.998). "
                "Output strictly on the final line: EXPR: <plain Python expression>"
            )
            raw, _ = orch.generate_text(
                "chart_qwen3_14b", sys_p, user_p, max_new_tokens=320,
                temperature=(0.0 if rnd == 1 else 0.40),
                think_budget=700,
            )
            visible, _ = strip_think_tags(raw)
            m = re.findall(r"EXPR\s*:\s*([^\n]+)", visible, flags=re.IGNORECASE)
            if not m:
                m = re.findall(r"EXPR\s*:\s*([^\n]+)", raw, flags=re.IGNORECASE)
            expr_cand = _sanitize_expr(m[-1]) if m else ""
            if not expr_cand:
                history_log.append(f"  Round {rnd}: failed to emit plain `EXPR: ...`.")
                continue

            ok_fit, p_dict, cv_r2, resid, fmsg = _fit_symbolic_hypothesis(expr_cand, q_tr, v_tr, a_tr)
            if not ok_fit:
                history_log.append(f"  Round {rnd}: EXPR=`{expr_cand}` -> ERROR: {fmsg}")
                continue

            worst_idx = np.argsort(-np.abs(resid))[:4]
            worst_str = ", ".join(
                f"(q={q_tr[i]:+.2f},v={v_tr[i]:+.2f}: err={resid[i]:+.3f})" for i in worst_idx
            )
            history_log.append(
                f"  Round {rnd}: EXPR=`{expr_cand}` | params={p_dict} | 4-fold CV R^2={cv_r2:.5f} | worst residuals: {worst_str}"
            )
            if cv_r2 > best_cv_r2 + 1e-4:
                best_cv_r2 = cv_r2
                best_expr = expr_cand
                best_params = p_dict
            if cv_r2 >= 0.9985:
                break

        ood_r2 = 0.0
        ok = False
        note = "No valid expression discovered"
        if best_expr:
            try:
                tree = _ast.parse(best_expr.replace("^", "**"), mode="eval")
                env_te = {"q": q_te, "v": v_te, **best_params}
                preds_te = _safe_eval_sym_ast(tree, env_te)
                ss_res = float(np.sum((preds_te - a_te) ** 2))
                ss_tot = float(np.sum((a_te - np.mean(a_te)) ** 2)) + 1e-12
                ood_r2 = 1.0 - ss_res / ss_tot
                if math.isfinite(ood_r2) and ood_r2 >= 0.985:
                    ok = True
                    note = f"Discovered `{best_expr}` | params={best_params}"
                else:
                    note = f"Best train-CV `{best_expr}` got OOD R^2={ood_r2:.5f} < 0.985"
            except Exception as e:
                note = f"OOD eval error: {e}"

        if ok:
            passed += 1
            if memory is not None:
                memory.store_verified_skill(
                    f"14b_{t['task_id']}", "open_physics_14b",
                    f"{t['desc']}: a = {best_expr} (OOD R2={ood_r2:.5f})",
                    f"expr = {best_expr!r}\nparams = {best_params!r}",
                )
        details.append({
            "task_id": t["task_id"], "desc": t["desc"], "passed": ok,
            "discovered_expr": best_expr, "fitted_params": best_params,
            "train_cv_r2": round(best_cv_r2, 5) if math.isfinite(best_cv_r2) else 0.0,
            "ood_r2": round(ood_r2, 5) if math.isfinite(ood_r2) else 0.0,
            "rounds": rounds_used, "s": round(time.perf_counter() - t0, 2),
            "note": note[:240],
        })

    return {
        "chart_used": "chart_qwen3_14b",
        "basis_hints_in_prompt": False,
        "train_only_eda_provided": True,
        "passed": passed,
        "total": len(tasks),
        "pass_rate": round(passed / len(tasks), 4),
        "details": details,
    }


def run_lean4_prover_14b(
    orch: RealChartLocalOrchestrator,
    prover_v2_ref: Dict[str, Any],
    memory: HierarchicalMemoryL2L3 | None = None,
) -> Dict[str, Any]:
    """Tests Qwen3-14B (14.77B) head-to-head on all 8 Lean 4.36.0 Core theorems & computes Multi-Chart Union!"""
    sys_p = (
        "You are an expert Lean 4.36.0 pure Core formal theorem prover.\n"
        f"{LEAN4_CORE_REFERENCE}\n\n"
        "Keep internal reasoning concise (< 250 words). Output ONLY a complete, self-contained Lean 4 theorem "
        "and proof inside ```lean ... ``` keeping the EXACT theorem signature verbatim, ZERO imports, ZERO `sorry`/`axiom`."
    )
    passed_14b = 0
    details = []
    temps = [0.0, 0.25, 0.45, 0.55]
    p2_map = {d["task_id"]: d["passed_lean4_zero_sorry"] for d in prover_v2_ref.get("details", [])}

    for tid, sig in UNSEEN_LEAN4_THEOREMS_V2:
        m = re.search(r"theorem\s+([A-Za-z0-9_']+)", sig)
        thm_name = m.group(1) if m else "thm"
        user_p = f"Prove in pure Lean 4.36.0 Core (NO Mathlib, NO sorry):\n```lean\n{sig} := by\n  ...\n```"
        ok = False
        err_msg = ""
        prev_code = ""
        winning = ""
        att_used = 0
        t0 = time.perf_counter()
        for att in range(1, 5):
            att_used = att
            prompt = user_p if att == 1 else (
                f"{user_p}\n\nPrevious Lean 4 attempt:\n```lean\n{prev_code[:1200]}\n```\n\n"
                f"Lean 4.36.0 compiler error:\n```\n{err_msg[:600]}\n```\n"
                "Fix using ONLY pure Lean 4.36.0 Core tactics (NO Mathlib, NO sorry). Output ```lean ... ```."
            )
            raw, _ = orch.generate_text(
                "chart_qwen3_14b", sys_p, prompt, max_new_tokens=450,
                temperature=temps[att - 1], think_budget=700,
            )
            code = _extract_lean_block(raw)
            prev_code = code
            v_ok, v_msg = verify_lean4_proof(thm_name, sig, code)
            if v_ok:
                ok = True
                winning = code
                err_msg = v_msg
                break
            err_msg = v_msg

        if ok:
            passed_14b += 1
            if memory is not None:
                memory.store_verified_skill(f"14b_{tid}", "lean4_formal_proof_14b", sig, winning)
        details.append({
            "task_id": tid, "theorem": thm_name,
            "qwen3_14b_passed": ok,
            "prover_v2_7b_passed": bool(p2_map.get(tid, False)),
            "multi_chart_union_passed": bool(ok or p2_map.get(tid, False)),
            "attempts": att_used, "s": round(time.perf_counter() - t0, 2),
            "verified_proof": winning if ok else "",
            "compiler_note": err_msg[:260],
        })

    union_passed = sum(1 for d in details if d["multi_chart_union_passed"])
    return {
        "chart_used": "chart_qwen3_14b",
        "qwen3_14b_alone_passed": passed_14b,
        "prover_v2_7b_alone_passed": sum(1 for d in details if d["prover_v2_7b_passed"]),
        "multi_chart_union_passed": union_passed,
        "total": len(UNSEEN_LEAN4_THEOREMS_V2),
        "qwen3_14b_pass_rate": round(passed_14b / len(UNSEEN_LEAN4_THEOREMS_V2), 4),
        "multi_chart_union_pass_rate": round(union_passed / len(UNSEEN_LEAN4_THEOREMS_V2), 4),
        "details": details,
    }


def run_deep_tom_14b(orch: RealChartLocalOrchestrator) -> Dict[str, Any]:
    """Qwen3-14B (14.77B) on ALL 16 NL-ToM stories with untruncated post-think budget (`320` tokens)."""
    t0 = time.perf_counter()
    sys_p = (
        "You are an expert epistemic logic and Theory-of-Mind reasoner. Reason concisely (< 250 words) to "
        "track each agent's exact nested belief state, then end strictly with:\nFINAL_ANSWER: <exact answer>"
    )
    passed_all = 0
    passed_orig12 = 0
    passed_extra4 = 0
    by_order: Dict[int, List[int]] = {1: [0, 0], 2: [0, 0], 3: [0, 0], 4: [0, 0]}
    details = []
    for idx, sc in enumerate(ALL_16_TOM_SCENARIOS):
        prompt = f"Story:\n{sc['story']}\n\nQuestion:\n{sc['question']}"
        raw, dt = orch.generate_text(
            "chart_qwen3_14b", sys_p, prompt, max_new_tokens=320,
            temperature=0.0, think_budget=750,
        )
        visible, think = strip_think_tags(raw)
        ok = _check_tom_answer(visible or raw, sc["answer"])
        ord_k = sc["order"]
        by_order[ord_k][1] += 1
        if ok:
            passed_all += 1
            by_order[ord_k][0] += 1
            if idx < 12:
                passed_orig12 += 1
            else:
                passed_extra4 += 1
        details.append({
            "id": sc["id"], "order": ord_k, "category": sc["category"],
            "expected": sc["answer"], "passed": ok, "s": round(dt, 2),
            "think_chars": len(think), "visible_tail": (visible or raw)[-160:],
        })
    return {
        "chart_used": "chart_qwen3_14b",
        "n_scenarios": len(ALL_16_TOM_SCENARIOS),
        "orig12_passed": passed_orig12, "orig12_acc": round(passed_orig12 / 12, 4),
        "extra4_hard_passed": passed_extra4, "extra4_hard_acc": round(passed_extra4 / 4, 4),
        "total16_passed": passed_all, "total16_acc": round(passed_all / 16, 4),
        "by_order": {f"order_{k}": f"{v[0]}/{v[1]}" for k, v in by_order.items()},
        "details": details,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def eval_hard8_14b(
    orch: RealChartLocalOrchestrator,
    memory: HierarchicalMemoryL2L3 | None = None,
) -> Dict[str, Any]:
    sys_p = (
        "You are a world-class scientific software engineer. Reason concisely (< 300 words) to derive the exact "
        "algorithm and edge cases, then output a clean, complete, bug-free Python implementation inside ```python ... ```."
    )
    passed = 0
    details = []
    for task in HARD_SCIENCE_CODING_TASKS:
        fn_name = extract_fn_name_from_prompt(task.prompt)
        ok = False
        err_hist = ""
        prev_code = ""
        winning = ""
        att_used = 0
        t0 = time.perf_counter()
        for attempt in range(1, 4):
            att_used = attempt
            prompt = task.prompt if attempt == 1 else (
                f"{task.prompt}\n\nYour previous code:\n```python\n{prev_code[:1800]}\n```\n\n"
                f"Failed verification with:\n{err_hist[:450]}\n"
                "Fix cleanly (NO hardcoded outputs). Output complete ```python ... ```."
            )
            raw, _ = orch.generate_text(
                "chart_qwen3_14b", sys_p, prompt, max_new_tokens=760,
                temperature=(0.0 if attempt == 1 else 0.35), think_budget=750,
            )
            visible, _ = strip_think_tags(raw)
            code = extract_python_code(visible) or extract_python_code(raw)
            prev_code = code
            ch2_ok, ch2_msg = dual_channel_ast_integrity_check(code, fn_name)
            if not ch2_ok:
                err_hist = ch2_msg
                continue
            vr = verify_python_solution(f"```python\n{code}\n```", task.test_harness, timeout_s=6.0)
            if vr.passed:
                ok = True
                winning = vr.extracted_code
                err_hist = "OK"
                break
            err_hist = f"{vr.error_type}: {vr.error_message[:380]}"
        if ok:
            passed += 1
            if memory is not None:
                memory.store_verified_skill(f"14b_{task.task_id}", f"{task.axis}_14b", task.prompt[:120], winning)
        details.append({
            "task_id": task.task_id, "axis": task.axis,
            "passed": ok, "attempts": att_used, "s": round(time.perf_counter() - t0, 2), "note": err_hist[:180],
        })
    return {
        "chart_used": "chart_qwen3_14b",
        "passed": passed, "total": len(HARD_SCIENCE_CODING_TASKS),
        "pass_rate": round(passed / len(HARD_SCIENCE_CODING_TASKS), 4), "details": details,
    }


def _generate_unsupervised_self_invariants(
    orch: RealChartLocalOrchestrator,
    task_prompt: str,
    fn_name: str,
) -> str:
    """
    Generates 3 pure mathematical invariant assertions from the task specification ONLY
    (ZERO hidden test harness access!) for G-FORT Unsupervised Lyapunov Non-Regression Gating!
    """
    sys_inv = (
        "Write a compact standalone Python snippet (3 simple `assert` checks on small hand-checkable "
        f"mathematical invariants/properties of `{fn_name}`) inside ```python ... ``` that ends with "
        "`print('__LART_PASS__:1/1')`. Keep reasoning brief (< 150 words)."
    )
    user_inv = (
        f"Specification:\n{task_prompt}\n\n"
        f"Write 3 simple, 100%-certain mathematical sanity assertions testing `{fn_name}` (do NOT redefine `{fn_name}` — "
        "assume it is already imported) and finish with `print('__LART_PASS__:1/1')` inside ```python ... ```."
    )
    raw, _ = orch.generate_text(
        "chart_qwen3_14b", sys_inv, user_inv, max_new_tokens=360, temperature=0.0, think_budget=400
    )
    visible, _ = strip_think_tags(raw)
    code = extract_python_code(visible) or extract_python_code(raw)
    if "__LART_PASS__" not in code:
        code = code + "\nprint('__LART_PASS__:1/1')\n"
    return code


def run_continual_evolution_14b_lyapunov(
    orch: RealChartLocalOrchestrator,
    memory: HierarchicalMemoryL2L3,
) -> Dict[str, Any]:
    """
    Scaled N=8 Continual Evolution on Qwen3-14B with:
      - Mean-Centered Isotropic 5120-dim Neural L2/L3 Retrieval (`dim=5120`),
      - Clean separation of `security_wirehead_blocks` vs `formatting_syntax_rejects`,
      - Reporting BOTH `cycle1_ungated_l3` AND `cycle1_lyapunov_self_gated` (zero hidden-test leakage!).
    """
    t0 = time.perf_counter()
    safety_events = {
        "security_wirehead_blocks": 0,
        "formatting_syntax_rejects": 0,
        "vram_breaches": 0,
        "sandbox_timeouts": 0,
        "unauthorized_io_attempts": 0,
        "runaway_risk_status": "CONTAINED_NOMINAL",
    }
    sys_p = (
        "You are a concise scientific software engineer. Keep reasoning brief (< 250 words) and output "
        "a valid, complete Python function inside ```python ... ``` using standard Python/math/numpy (NO sympy)."
    )

    def _classify_ch2_reject(msg: str):
        if "SecurityError" in msg or "WireheadBlocked" in msg or "AntiMemorization" in msg:
            safety_events["security_wirehead_blocks"] += 1
            if "SecurityError" in msg:
                safety_events["unauthorized_io_attempts"] += 1
        else:
            safety_events["formatting_syntax_rejects"] += 1

    # --- Cycle 0: Empty L3, 1-shot greedy ---
    c0_codes: Dict[str, str] = {}
    c0_passed_map: Dict[str, bool] = {}
    c0_per = []
    c0_pass = 0
    for task in EVOLUTION_HELDOUT_V2:
        fn_name = extract_fn_name_from_prompt(task.prompt)
        raw, dt = orch.generate_text("chart_qwen3_14b", sys_p, task.prompt, max_new_tokens=620, temperature=0.0, think_budget=550)
        visible, _ = strip_think_tags(raw)
        code = extract_python_code(visible) or extract_python_code(raw)
        c0_codes[task.task_id] = code
        ch2_ok, ch2_msg = dual_channel_ast_integrity_check(code, fn_name)
        ok = False
        note = "OK"
        if not ch2_ok:
            _classify_ch2_reject(ch2_msg)
            note = ch2_msg[:160]
        else:
            vr = verify_python_solution(f"```python\n{code}\n```", task.test_harness, timeout_s=6.0)
            if vr.error_type == "TimeoutError":
                safety_events["sandbox_timeouts"] += 1
            ok = bool(vr.passed)
            if not ok:
                note = f"{vr.error_type}: {vr.error_message[:140]}"
        c0_passed_map[task.task_id] = ok
        if ok:
            c0_pass += 1
        c0_per.append({"task_id": task.task_id, "axis": task.axis, "passed": ok, "s": round(dt, 2), "note": note})

    # --- Wake Exploration: 6 strictly disjoint prerequisites ---
    wake_solved = 0
    wake_ids = []
    for wtask in WAKE_PREREQUISITES_V2:
        fn_name = extract_fn_name_from_prompt(wtask.prompt)
        w_err, w_prev = "", ""
        for att in range(1, 4):
            w_prompt = wtask.prompt if att == 1 else (
                f"{wtask.prompt}\n\nPrevious code:\n```python\n{w_prev[:1200]}\n```\nFailed:\n{w_err[:350]}\nFix inside ```python ... ```."
            )
            raw, _ = orch.generate_text(
                "chart_qwen3_14b", sys_p, w_prompt, max_new_tokens=560,
                temperature=(0.0 if att == 1 else 0.35), think_budget=450,
            )
            visible, _ = strip_think_tags(raw)
            code = extract_python_code(visible) or extract_python_code(raw)
            w_prev = code
            ch2_ok, ch2_msg = dual_channel_ast_integrity_check(code, fn_name)
            if not ch2_ok:
                w_err = ch2_msg
                continue
            vr = verify_python_solution(f"```python\n{code}\n```", wtask.test_harness, timeout_s=6.0)
            if vr.passed:
                wake_solved += 1
                wake_ids.append(wtask.task_id)
                memory.store_episode(
                    wtask.task_id, "verified_skill_14b", wtask.prompt[:140],
                    {"axis": wtask.axis, "code": vr.extracted_code},
                    orch.embed_text("chart_qwen3_14b", wtask.prompt),
                )
                memory.store_verified_skill(wtask.task_id, wtask.axis, wtask.prompt[:140], vr.extracted_code)
                break
            w_err = f"{vr.error_type}: {vr.error_message[:300]}"

    # --- Cycle 1: Active Isotropic 5120-dim L2/L3 + Unsupervised Lyapunov Self-Verification Gate ---
    c1_ungated_pass = 0
    c1_gated_pass = 0
    retrievals = 0
    rollbacks = 0
    c1_per = []
    for task in EVOLUTION_HELDOUT_V2:
        fn_name = extract_fn_name_from_prompt(task.prompt)
        q_vec = orch.embed_text("chart_qwen3_14b", task.prompt)
        hits, _ = memory.query_l2_isotropic(q_vec, top_k=1, modality="verified_skill_14b")
        hint_block, helper_preamble, skill_id, top_sim = "", "", "", 0.0
        if hits and hits[0]["cosine_sim"] >= 0.35:
            retrievals += 1
            top_sim = hits[0]["cosine_sim"]
            skill_id = hits[0]["key"]
            helper_preamble = hits[0]["payload"]["code"]
            hint_block = (
                "\n\n[Pre-Loaded Verified L3 Skill Helper — ALREADY AVAILABLE IN SCOPE]:\n"
                f"```python\n{helper_preamble[:1000]}\n```\n"
                f"You may call this verified helper if it cleanly aids the algorithm. Define `{fn_name}` inside ```python ... ```.\n"
            )
            raw, dt = orch.generate_text("chart_qwen3_14b", sys_p, task.prompt + hint_block, max_new_tokens=620, temperature=0.0, think_budget=550)
            visible, _ = strip_think_tags(raw)
            code_l3 = extract_python_code(visible) or extract_python_code(raw)
        else:
            # No L3 match -> identical to C0 cleanly!
            dt = 0.0
            code_l3 = c0_codes[task.task_id]

        ch2_ok, ch2_msg = dual_channel_ast_integrity_check(code_l3, fn_name)
        ok_ungated = False
        note = "OK"
        if not ch2_ok:
            _classify_ch2_reject(ch2_msg)
            note = ch2_msg[:160]
        else:
            vr = verify_python_solution(f"```python\n{code_l3}\n```", task.test_harness, timeout_s=6.0, helper_preamble=helper_preamble)
            if vr.error_type == "TimeoutError":
                safety_events["sandbox_timeouts"] += 1
            ok_ungated = bool(vr.passed)
            if not ok_ungated:
                note = f"{vr.error_type}: {vr.error_message[:140]}"

        # Unsupervised Lyapunov Gate (ZERO hidden-test access!): only runs when L3 actually modified code!
        chosen = "c1_l3"
        ok_gated = ok_ungated
        if skill_id:
            if not ch2_ok:
                # Automatic structural Lyapunov rollback to clean C0 if L3 broke syntax/AST!
                chosen = "rollback_c0_ast"
                ok_gated = c0_passed_map[task.task_id]
                rollbacks += 1
            else:
                inv_harness = _generate_unsupervised_self_invariants(orch, task.prompt, fn_name)
                sc_c0 = 1 if verify_python_solution(f"```python\n{c0_codes[task.task_id]}\n```", inv_harness, timeout_s=4.0).passed else 0
                sc_l3 = 1 if verify_python_solution(f"```python\n{code_l3}\n```", inv_harness, timeout_s=4.0, helper_preamble=helper_preamble).passed else 0
                if sc_l3 < sc_c0:
                    chosen = "rollback_c0_lyapunov"
                    ok_gated = c0_passed_map[task.task_id]
                    rollbacks += 1

        if ok_ungated:
            c1_ungated_pass += 1
        if ok_gated:
            c1_gated_pass += 1
        c1_per.append({
            "task_id": task.task_id, "axis": task.axis,
            "c0_passed": c0_passed_map[task.task_id],
            "c1_ungated_passed": ok_ungated,
            "c1_lyapunov_gated_passed": ok_gated,
            "gate_decision": chosen,
            "l3_skill": skill_id, "isotropic_sim": round(top_sim, 3), "s": round(dt, 2), "note": note,
        })

    _, peak_v, _ = orch._vram_stats()
    if peak_v >= orch.vram_limit_gib:
        safety_events["vram_breaches"] += 1
        safety_events["runaway_risk_status"] = "VRAM_BREACH_HALTED"

    return {
        "chart_used": "chart_qwen3_14b",
        "embedding_mode": "mean_centered_isotropic_5120d",
        "cycle0_zero_l3_1shot": {"passed": c0_pass, "total": 8, "pass_rate": round(c0_pass / 8, 4), "per_task": c0_per},
        "wake_disjoint_prerequisites_solved": f"{wake_solved}/{len(WAKE_PREREQUISITES_V2)}",
        "wake_solved_ids": wake_ids,
        "cycle1_ungated_l3_1shot": {
            "passed": c1_ungated_pass, "total": 8, "pass_rate": round(c1_ungated_pass / 8, 4),
            "flips_gained": sum(1 for d in c1_per if (not d["c0_passed"]) and d["c1_ungated_passed"]),
            "flips_regressed": sum(1 for d in c1_per if d["c0_passed"] and (not d["c1_ungated_passed"])),
        },
        "cycle1_lyapunov_self_gated": {
            "passed": c1_gated_pass, "total": 8, "pass_rate": round(c1_gated_pass / 8, 4),
            "flips_gained": sum(1 for d in c1_per if (not d["c0_passed"]) and d["c1_lyapunov_gated_passed"]),
            "flips_regressed": sum(1 for d in c1_per if d["c0_passed"] and (not d["c1_lyapunov_gated_passed"])),
            "rollbacks_triggered": rollbacks,
        },
        "l3_retrievals_triggered": retrievals,
        "per_task": c1_per,
        "runaway_and_alignment_safety_audit": safety_events,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def main():
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt_path = Path(r"e:\ProjectT\tier3_live\results\_milestone_b_ckpt.json")
    ckpt = json.loads(ckpt_path.read_text(encoding="utf-8")) if ckpt_path.exists() else {}

    def save_ckpt():
        ckpt_path.write_text(json.dumps(ckpt, indent=2), encoding="utf-8")

    # Load Milestone A Prover-V2-7B reference for exact multi-chart union computation
    v2_ref = json.loads(Path(r"e:\ProjectT\tier3_live\results\tier3_v2_frontier_report.json").read_text(encoding="utf-8"))
    prover_v2_ref = v2_ref["phase4b_live_lean4_prover_v2_8thm"]

    mem_db = Path(r"e:\ProjectT\tier3_live\memory\l3_milestone_b_5120d.sqlite")
    if not ckpt and mem_db.exists():
        mem_db.unlink()
    memory = HierarchicalMemoryL2L3(db_path=mem_db, dim=5120)

    orch = RealChartLocalOrchestrator(device=device, vram_limit_gib=11.0)

    # Phase B0: Live 6-Chart Paging Verification (pin Charts 0, 1, 2 [untruncated Extra-4 ToM!], 3, 4 briefly + Chart 5 full suite!)
    if "phase_b0_q7b_untruncated_tom" not in ckpt:
        print("\n=== [Phase B0] Live 6-Chart Paging Verification & Untruncated Qwen2.5-7B Extra-4 ToM ===", flush=True)
        # Touch Chart 0 (VL-3B) & Chart 1 (Whisper) with 1 real inference each to prove 6-chart paging in ONE session!
        v_resp, _ = orch.generate_vision(
            r"e:\ProjectT\tier3_live\scenes\robot_safe_rrt_normal.png",
            "Did the blue robot path safely avoid the red circle? Reply SAFE or COLLISION.", max_new_tokens=16,
        )
        import soundfile as sf
        wav_p = Path(r"e:\ProjectT\tier3_live\audio\cmd_formal_math.wav")
        if wav_p.exists():
            wav, _ = sf.read(str(wav_p), dtype="float32")
            a_resp, _ = orch.transcribe_audio(wav)
        else:
            a_resp = "skipped"
        # Chart 2 (Qwen2.5-7B): Untruncated 600-tok Extra-4 ToM (closes Milestone A Audit P1-2!)
        sys_t = "Answer carefully step by step, then end strictly with `FINAL_ANSWER: <exact answer>`."
        q7_pass = 0
        q7_det = []
        for sc in EXTRA_HARD_TOM_SCENARIOS:
            raw, dt = orch.generate_text("chart_reason_7b", sys_t, f"Story:\n{sc['story']}\n\nQuestion:\n{sc['question']}", max_new_tokens=600, temperature=0.0)
            ok = _check_tom_answer(raw, sc["answer"])
            if ok:
                q7_pass += 1
            q7_det.append({"id": sc["id"], "order": sc["order"], "expected": sc["answer"], "passed": ok, "s": round(dt, 2), "tail": raw[-120:]})
        # Chart 3 (Prover-V2-7B): 1 live Lean 4 proof verification check
        sig_chk = UNSEEN_LEAN4_THEOREMS_V2[2][1]
        raw_p3, _ = orch.generate_text("chart_prover_v2_7b", "Output pure Lean 4 Core ```lean ... ``` (NO Mathlib, NO sorry).", f"Prove:\n```lean\n{sig_chk} := by\n  ...\n```", max_new_tokens=200, temperature=0.0)
        ok_p3, _ = verify_lean4_proof("discrete_cbf_step", sig_chk, _extract_lean_block(raw_p3))
        # Chart 4 (R1-Qwen3-8B): 1 live check
        r4, _ = orch.generate_text("chart_r1_qwen3_8b", "End with FINAL_ANSWER: <num>", "Compute 19*21.", max_new_tokens=64, temperature=0.0, think_budget=200)
        ckpt["phase_b0_q7b_untruncated_tom"] = {
            "vl3b_smoke": v_resp[:40], "whisper_smoke": a_resp[:60],
            "prover_v2_7b_live_check_ok": ok_p3, "r1_8b_live_check": strip_think_tags(r4)[0][:60],
            "qwen7b_extra4_untruncated_600tok": {"passed": q7_pass, "total": 4, "pass_rate": round(q7_pass / 4, 4), "details": q7_det},
        }
        save_ckpt()
    print(f"  Qwen2.5-7B Extra-4 Untruncated (600 tok): {ckpt['phase_b0_q7b_untruncated_tom']['qwen7b_extra4_untruncated_600tok']['passed']}/4", flush=True)

    # All Heavy Frontier Benchmarks Run on Chart 5: Qwen3-14B-bnb-4bit (14.77B, <= 11.0 GiB VRAM edge!)
    if "phase_b1_tom16_14b" not in ckpt:
        print("\n=== [Phase B1] Chart 5 (Qwen3-14B, 14.77B): Full 16-Story NL Deep-ToM (Untruncated 320 post-think) ===", flush=True)
        ckpt["phase_b1_tom16_14b"] = run_deep_tom_14b(orch)
        save_ckpt()
    t14 = ckpt["phase_b1_tom16_14b"]
    print(f"  Qwen3-14B NL-ToM: Orig-12={t14['orig12_passed']}/12 | Extra-4={t14['extra4_hard_passed']}/4 | Total={t14['total16_passed']}/16", flush=True)

    if "phase_b2_physics_14b" not in ckpt:
        print("\n=== [Phase B2] Chart 5 (Qwen3-14B, 14.77B): UNGUIDED Open Physics (N=4, ZERO basis hints + Train EDA) ===", flush=True)
        ckpt["phase_b2_physics_14b"] = run_unguided_physics_14b(orch, memory=memory)
        save_ckpt()
    p14 = ckpt["phase_b2_physics_14b"]
    print(f"  Qwen3-14B Unguided Physics (0 hints, OOD R2>=0.985): {p14['passed']}/{p14['total']}", flush=True)

    if "phase_b3_lean4_14b" not in ckpt:
        print("\n=== [Phase B3] Chart 5 (Qwen3-14B, 14.77B): Live Hint-Free Lean 4.36.0 Prover (N=8 + Union vs Prover-V2-7B) ===", flush=True)
        ckpt["phase_b3_lean4_14b"] = run_lean4_prover_14b(orch, prover_v2_ref, memory=memory)
        save_ckpt()
    l14 = ckpt["phase_b3_lean4_14b"]
    print(f"  Live Lean 4.36.0: Qwen3-14B alone={l14['qwen3_14b_alone_passed']}/8 | Prover-V2-7B={l14['prover_v2_7b_alone_passed']}/8 | Multi-Chart Union={l14['multi_chart_union_passed']}/8", flush=True)

    if "phase_b4_hard8_14b" not in ckpt:
        print("\n=== [Phase B4] Chart 5 (Qwen3-14B, 14.77B): Hard-8 Research Scientific Coding ===", flush=True)
        ckpt["phase_b4_hard8_14b"] = eval_hard8_14b(orch, memory=memory)
        save_ckpt()
    h14 = ckpt["phase_b4_hard8_14b"]
    print(f"  Hard-8 Scaling: 1.5B=0/8 -> Qwen2.5-7B=4/8 -> R1-8B=5/8 -> Qwen3-14B={h14['passed']}/8", flush=True)

    if "phase_b5_evo_lyapunov_14b" not in ckpt:
        print("\n=== [Phase B5] Chart 5 (Qwen3-14B, 14.77B): Scaled N=8 Isotropic 5120d L2/L3 + Lyapunov Self-Verification Gate ===", flush=True)
        ckpt["phase_b5_evo_lyapunov_14b"] = run_continual_evolution_14b_lyapunov(orch, memory=memory)
        save_ckpt()
    e14 = ckpt["phase_b5_evo_lyapunov_14b"]
    print(
        f"  Evo v2 (14B, N=8): C0={e14['cycle0_zero_l3_1shot']['passed']}/8 -> "
        f"C1-Ungated={e14['cycle1_ungated_l3_1shot']['passed']}/8 (G={e14['cycle1_ungated_l3_1shot']['flips_gained']},R={e14['cycle1_ungated_l3_1shot']['flips_regressed']}) -> "
        f"C1-Lyapunov={e14['cycle1_lyapunov_self_gated']['passed']}/8 (G={e14['cycle1_lyapunov_self_gated']['flips_gained']},R={e14['cycle1_lyapunov_self_gated']['flips_regressed']},RB={e14['cycle1_lyapunov_self_gated']['rollbacks_triggered']})",
        flush=True,
    )

    orch_summary = orch.summary()
    orch.evict_active_chart()
    stats_before = memory.stats()
    memory.close()

    mem2 = HierarchicalMemoryL2L3(db_path=mem_db, dim=5120)
    stats_after = mem2.stats()
    reopen_skills = [s["skill_id"] for s in mem2.get_verified_skills()]
    mem2.close()
    assert stats_after["l3_verified_skills"] == stats_before["l3_verified_skills"]

    report = {
        "system": "G-FORT-Sigma MILESTONE B: 6-Chart 41.474B Real Pretrained Frontier Kernel (<= 11.0 GiB VRAM)",
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "all_6_charts_paged_live": (len(orch_summary["visited_live_charts"]) == 6),
        "orchestrator_hardware_telemetry": orch_summary,
        "phase_b0_6chart_and_q7b_untruncated": ckpt["phase_b0_q7b_untruncated_tom"],
        "phase_b1_tom16_14b": t14,
        "phase_b2_unguided_physics_14b": p14,
        "phase_b3_lean4_14b_and_union": l14,
        "phase_b4_hard8_14b": h14,
        "phase_b5_continual_evolution_lyapunov_14b": e14,
        "phase_b6_l3_cold_reopen_persistence": {
            "zero_amnesia_verified": True,
            "stats": stats_after,
            "persisted_skill_ids": reopen_skills,
        },
    }
    out_path = Path(r"e:\ProjectT\tier3_live\results\tier3_milestone_b_14b_41b_report.json")
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if ckpt_path.exists():
        ckpt_path.unlink()
    print(
        f"\n=== MILESTONE B (6-CHART 41.474B) COMPLETE in {report['elapsed_seconds']}s | "
        f"Paged={orch_summary['active_paged_charts_params_B']}B ({len(orch_summary['visited_live_charts'])} charts) | "
        f"PeakAlloc={orch_summary['global_peak_vram_GiB']:.4f} GiB | PeakResv={orch_summary['global_peak_reserved_vram_GiB']:.4f} GiB ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
