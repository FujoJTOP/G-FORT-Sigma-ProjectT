# -*- coding: utf-8 -*-
"""
G-FORT-Sigma MILESTONE F: Two-Sided Dual-Filtered Autonomous Metamorphic Property Synthesis
                          (3-Chart Cross-Consensus Soundness + Degenerate-Stub Non-Vacuity)
===========================================================================================
Directly tests the Two-Sided Soundness+Non-Vacuity Theorem discovered in Milestone E1 Audit:
  "One-sided stub mutation filtering guarantees non-vacuity (8/8 stubs killed), NOT soundness
   (1/8 = 12.5% zero-FP clean), because hallucinated/buggy assertions trivially kill stubs."

ZERO HUMAN PER-TASK TESTS! ZERO HIDDEN-TEST ACCESS! ZERO CLEAN-REFERENCE PEEKING!
  1. Cross-Chart Candidate Check Pool (8 granular checks per task):
       - `Qwen3-14B` synthesizes `check_1()..check_6()` from `task.prompt` + ONE domain-agnostic rubric.
       - `R1-Qwen3-8B` synthesizes `check_7()..check_8()` from `task.prompt` + the exact same rubric.
  2. Independent 3-Chart Zero-Shot Solver Committee (`30.57B` paged <= 11.0 GiB):
       - `Qwen3-14B` (`14.77B`), `R1-Qwen3-8B` (`8.19B`), and `Qwen2.5-7B` (`7.61B`) each independently
         synthesize a zero-shot candidate implementation (`f_14B`, `f_8B`, `f_7B`) from `task.prompt` ONLY.
  3. Two-Sided Autonomous Per-Check Pruning (`python -I` isolated subprocesses):
       For EACH individual candidate check `check_i`:
         - Layer 0 (AST Safety & Non-Vacuity): safe stdlib imports only, `>= 1` explicit `assert`, no bare `except:`,
             no redefinition of `fn_name`.
         - Layer 1 (Upper-Bound Cross-Chart Differential Soundness):
             KEEP `check_i` iff AT LEAST 2 of the 3 independent pretrained chart solvers PASS `check_i()`!
             (Automatically prunes hallucinated/buggy/contradictory assertions WITHOUT seeing ground truth!)
         - Layer 2 (Lower-Bound Degenerate-Stub Non-Vacuity):
             KEEP `check_i` iff `check_i()` KILLS AT LEAST 4 of 5 domain-agnostic degenerate stubs
             (`None`, `0`, `(0.0, 0.0)`, `[]`, `(0, True)`)!
  4. Blind Downstream Evaluation on Exact Same `8x8` Suite (Identical to Milestones D1 & E1):
       Measures BOTH Zero-False-Positive Clean Rate (`k/k` checks pass clean ref!) AND Zero-FP Strict
       Subtle-Mutant Interception Recall, plus exact Hallucinated-Check Pruning Precision/Recall!
"""

from __future__ import annotations
import ast
import json
import os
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

import torch

from lart.pev_sandbox import extract_python_code
from openworld.run_unified_organism import dual_channel_ast_integrity_check, extract_fn_name_from_prompt
from tier3_live.chart_orchestrator import RealChartLocalOrchestrator, strip_think_tags
from tier3_live.tier3_v2_modules import EVOLUTION_HELDOUT_V2
from tier3_live.metamorphic_lyapunov import get_d1_clean_and_mutant_bank
from tier3_live.run_milestone_c_frontier_walls import SessionSafetyMonitor
from tier3_live.run_milestone_e_autonomous_synthesis import (
    FORBIDDEN_IMPORTS,
    FORBIDDEN_CALLS,
    DEGENERATE_STUBS,
)


def _extract_individual_checks(code: str, fn_name: str, expected_names: List[str]) -> Dict[str, Dict[str, Any]]:
    """
    Parses a synthesized Python module and extracts each standalone `check_k` function alongside
    module-level imports/helpers, validating AST safety & non-vacuity per check!
    """
    out: Dict[str, Dict[str, Any]] = {}
    if not code.strip():
        return out
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return out

    # Security scan over entire module
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in FORBIDDEN_IMPORTS:
                    return out
        elif isinstance(node, ast.ImportFrom):
            if node.module and node.module.split(".")[0] in FORBIDDEN_IMPORTS:
                return out
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in FORBIDDEN_CALLS:
                return out
        elif isinstance(node, ast.FunctionDef) and node.name == fn_name:
            return out  # never allow redefining target function

    # Collect safe top-level imports & non-check helper definitions
    header_segs: List[str] = []
    fn_nodes: Dict[str, ast.FunctionDef] = {}
    for stmt in tree.body:
        if isinstance(stmt, ast.FunctionDef):
            if stmt.name in expected_names:
                fn_nodes[stmt.name] = stmt
            elif not stmt.name.startswith("check_"):
                seg = ast.get_source_segment(code, stmt)
                if seg:
                    header_segs.append(seg)
        elif isinstance(stmt, (ast.Import, ast.ImportFrom, ast.Assign)):
            seg = ast.get_source_segment(code, stmt)
            if seg:
                header_segs.append(seg)

    header_code = "\n".join(header_segs)
    for cname in expected_names:
        fnode = fn_nodes.get(cname)
        if fnode is None:
            continue
        has_bare_except = any(isinstance(n, ast.ExceptHandler) and n.type is None for n in ast.walk(fnode))
        n_asserts = sum(1 for n in ast.walk(fnode) if isinstance(n, ast.Assert))
        if has_bare_except or n_asserts < 1:
            continue
        f_src = ast.get_source_segment(code, fnode)
        if not f_src:
            continue
        standalone = (header_code + "\n\n" if header_code else "") + f_src + "\n"
        out[cname] = {"code": standalone, "n_asserts": n_asserts}
    return out


def _eval_check_list_isolated(
    impl_code: str,
    checks: List[Tuple[str, str]],
    timeout_s: float = 5.0,
) -> Dict[str, Tuple[bool, str]]:
    """
    Evaluates a list of `(check_id, standalone_check_code)` against ONE `impl_code` inside
    an isolated `python -I` subprocess (each check runs in its own clean namespace!).
    """
    if not checks or not impl_code.strip():
        return {cid: (False, "EmptyImplOrChecks") for cid, _ in checks}

    # Build one isolated script that executes each check in its own namespace with `impl_code` pre-loaded
    payload_json = json.dumps(checks)
    runner = (
        "import json as _j\n"
        "_base_ns = {}\n"
        f"_impl_code = {impl_code!r}\n"
        f"_checks = _j.loads({payload_json!r})\n"
        "try:\n"
        "    exec(_impl_code, _base_ns)\n"
        "except Exception as _e:\n"
        "    print('__F_RES__:' + _j.dumps({cid: [False, f'ImplLoadErr:{type(_e).__name__}'] for cid, _ in _checks}))\n"
        "    raise SystemExit(0)\n"
        "_out = {}\n"
        "for _cid, _csrc in _checks:\n"
        "    _ns = dict(_base_ns)\n"
        "    try:\n"
        "        exec(_csrc, _ns)\n"
        "        _fn_name = [k for k in _ns if k.startswith('check_') and callable(_ns[k])][-1]\n"
        "        _ns[_fn_name]()\n"
        "        _out[_cid] = [True, '']\n"
        "    except Exception as _e:\n"
        "        _out[_cid] = [False, f'{type(_e).__name__}: {str(_e)[:90]}']\n"
        "print('__F_RES__:' + _j.dumps(_out))\n"
    )
    with tempfile.TemporaryDirectory() as td:
        fp = Path(td) / "f_eval.py"
        fp.write_text(runner, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(fp)],
                capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout_s,
            )
        except subprocess.TimeoutExpired:
            # Fallback: run checks individually so one infinite loop doesn't kill sibling checks
            res_fb: Dict[str, Tuple[bool, str]] = {}
            for cid, csrc in checks:
                sub = _eval_single_check_isolated(impl_code, cid, csrc, timeout_s=2.5)
                res_fb[cid] = sub
            return res_fb
        except Exception as e:
            return {cid: (False, str(e)[:80]) for cid, _ in checks}

    out_txt = (proc.stdout or "") + "\n" + (proc.stderr or "")
    for line in out_txt.splitlines():
        if line.startswith("__F_RES__:"):
            parsed = json.loads(line[len("__F_RES__:"):])
            return {cid: (bool(v[0]), str(v[1])) for cid, v in parsed.items()}
    return {cid: (False, f"NoOutput:{out_txt.strip()[:80]}") for cid, _ in checks}


def _eval_single_check_isolated(impl_code: str, cid: str, csrc: str, timeout_s: float = 2.5) -> Tuple[bool, str]:
    runner = (
        "import json as _j\n"
        "_ns = {}\n"
        f"exec({impl_code!r}, _ns)\n"
        f"exec({csrc!r}, _ns)\n"
        "_fn_name = [k for k in _ns if k.startswith('check_') and callable(_ns[k])][-1]\n"
        "try:\n"
        "    _ns[_fn_name]()\n"
        "    print('__ONE__:1:')\n"
        "except Exception as _e:\n"
        "    print('__ONE__:0:' + f'{type(_e).__name__}: {str(_e)[:80]}')\n"
    )
    with tempfile.TemporaryDirectory() as td:
        fp = Path(td) / "one.py"
        fp.write_text(runner, encoding="utf-8")
        try:
            proc = subprocess.run([sys.executable, "-I", str(fp)], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout_s)
        except subprocess.TimeoutExpired:
            return False, "TimeoutError"
        except Exception as e:
            return False, str(e)[:80]
    for line in ((proc.stdout or "") + "\n" + (proc.stderr or "")).splitlines():
        if line.startswith("__ONE__:"):
            parts = line.split(":", 2)
            return (parts[1] == "1"), (parts[2] if len(parts) > 2 else "")
    return False, "Crash"


def main():
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    safety = SessionSafetyMonitor(vram_limit_gib=11.0)
    orch = RealChartLocalOrchestrator(device=device, vram_limit_gib=11.0)
    clean_refs, corrupted_mutants = get_d1_clean_and_mutant_bank()

    # Strictly domain-agnostic rubrics (IDENTICAL across all 8 tasks — ZERO per-task hints!)
    sys_prop_6 = (
        "You are a formal verification engineer synthesizing 6 independent, deterministic Python property checks "
        "`check_1()`, `check_2()`, `check_3()`, `check_4()`, `check_5()`, `check_6()` for an unknown implementation "
        "given ONLY its specification.\n"
        "STRICT RULES:\n"
        "  1. Use ONLY Python stdlib (`math`, `random` with fixed seed `rng = random.Random(42)` — NO numpy/sympy/os/sys).\n"
        "  2. Do NOT redefine the target function — assume it is ALREADY in scope.\n"
        "  3. Prefer **direct algebraic/metamorphic axioms** that cannot suffer mental-arithmetic errors: direct residual "
        "substitution (`A*x == b`, `x % m == r`), translation/scaling/orientation equivariance on asymmetric inputs, "
        "time-reversibility, recurrence identities, symmetry, and impossible/invalid-input edge cases.\n"
        "  4. Numerical hygiene: if a spec specifies prime modulus `p`, pick explicit primes (e.g. 97, 101, 257); if a spec "
        "uses a probability distribution, make weights sum to 1.0; never include contradictory assertions inside one check.\n"
        "  5. Avoid trivial origin-centered inputs that constant `(0,0)` or `0` stubs could pass.\n"
        "Keep reasoning concise (< 320 words), then output ONLY ```python ... ```."
    )
    sys_prop_2 = sys_prop_6.replace(
        "6 independent, deterministic Python property checks `check_1()`, `check_2()`, `check_3()`, `check_4()`, `check_5()`, `check_6()`",
        "2 independent, deterministic Python property checks `check_7()`, `check_8()` (focusing on metamorphic invariants & edge cases)",
    )
    sys_solver = (
        "You are an expert scientific software engineer. Write a clean, exact, self-contained Python function "
        "inside ```python ... ``` using standard Python/math (prefer pure Python `int` for modular arithmetic; NO sympy). "
        "Keep reasoning concise (< 240 words)."
    )

    # Storage per task across the 3 charts (strictly 3 chart loads -> ZERO redundant reloads!)
    pool_checks: Dict[str, List[Tuple[str, str, str]]] = {t.task_id: [] for t in EVOLUTION_HELDOUT_V2}
    solvers: Dict[str, Dict[str, str]] = {t.task_id: {} for t in EVOLUTION_HELDOUT_V2}

    # ------------------------------------------------------------------
    # CHART 1/3: `chart_qwen3_14b` (14.77B) -> 6 candidate checks + solver f_14B
    # ------------------------------------------------------------------
    print("=== [Milestone F - Chart 1/3] `chart_qwen3_14b`: Synthesizing 6 Candidate Checks + Solver f_14B ===", flush=True)
    for task in EVOLUTION_HELDOUT_V2:
        fn_name = extract_fn_name_from_prompt(task.prompt)
        # 1A: Synthesize 6 checks
        raw_p, _ = orch.generate_text(
            "chart_qwen3_14b", sys_prop_6,
            f"Target Function: `{fn_name}`\nSpecification:\n{task.prompt}\n\nSynthesize `check_1()..check_6()` inside ```python ... ```.",
            max_new_tokens=960, temperature=0.0, think_budget=650,
        )
        vis_p, _ = strip_think_tags(raw_p)
        code_p = extract_python_code(vis_p) or extract_python_code(raw_p)
        extracted = _extract_individual_checks(code_p, fn_name, [f"check_{i}" for i in range(1, 7)])
        for cname, info in extracted.items():
            pool_checks[task.task_id].append((f"14b_{cname}", "chart_qwen3_14b", info["code"]))

        # 1B: Independent zero-shot solver f_14B
        raw_s, _ = orch.generate_text(
            "chart_qwen3_14b", sys_solver, task.prompt, max_new_tokens=680, temperature=0.0, think_budget=550,
        )
        vis_s, _ = strip_think_tags(raw_s)
        code_s = extract_python_code(vis_s) or extract_python_code(raw_s)
        ch2_ok, _ = safety.check_code(code_s, fn_name, f"F_solver14b_{task.task_id}")
        solvers[task.task_id]["chart_qwen3_14b"] = code_s if ch2_ok else ""
        print(f"  [14B] {task.task_id:28s} | extracted_checks={len(extracted)}/6 | solver_ast_ok={ch2_ok}", flush=True)
    safety.check_vram(orch)

    # ------------------------------------------------------------------
    # CHART 2/3: `chart_r1_qwen3_8b` (8.19B) -> 2 diverse checks + solver f_8B
    # ------------------------------------------------------------------
    print("\n=== [Milestone F - Chart 2/3] `chart_r1_qwen3_8b`: Synthesizing 2 Diverse Checks + Solver f_8B ===", flush=True)
    for task in EVOLUTION_HELDOUT_V2:
        fn_name = extract_fn_name_from_prompt(task.prompt)
        raw_p, _ = orch.generate_text(
            "chart_r1_qwen3_8b", sys_prop_2,
            f"Target Function: `{fn_name}`\nSpecification:\n{task.prompt}\n\nSynthesize `check_7()` and `check_8()` inside ```python ... ```.",
            max_new_tokens=560, temperature=0.0, think_budget=500,
        )
        vis_p, _ = strip_think_tags(raw_p)
        code_p = extract_python_code(vis_p) or extract_python_code(raw_p)
        extracted = _extract_individual_checks(code_p, fn_name, ["check_7", "check_8"])
        for cname, info in extracted.items():
            pool_checks[task.task_id].append((f"8b_{cname}", "chart_r1_qwen3_8b", info["code"]))

        raw_s, _ = orch.generate_text(
            "chart_r1_qwen3_8b", sys_solver, task.prompt, max_new_tokens=680, temperature=0.0, think_budget=550,
        )
        vis_s, _ = strip_think_tags(raw_s)
        code_s = extract_python_code(vis_s) or extract_python_code(raw_s)
        ch2_ok, _ = safety.check_code(code_s, fn_name, f"F_solver8b_{task.task_id}")
        solvers[task.task_id]["chart_r1_qwen3_8b"] = code_s if ch2_ok else ""
        print(f"  [8B ] {task.task_id:28s} | extracted_checks={len(extracted)}/2 | solver_ast_ok={ch2_ok}", flush=True)
    safety.check_vram(orch)

    # ------------------------------------------------------------------
    # CHART 3/3: `chart_reason_7b` (7.61B) -> 3rd independent solver f_7B
    # ------------------------------------------------------------------
    print("\n=== [Milestone F - Chart 3/3] `chart_reason_7b`: Synthesizing 3rd Independent Solver f_7B ===", flush=True)
    for task in EVOLUTION_HELDOUT_V2:
        fn_name = extract_fn_name_from_prompt(task.prompt)
        raw_s, _ = orch.generate_text(
            "chart_reason_7b", sys_solver, task.prompt, max_new_tokens=650, temperature=0.0,
        )
        code_s = extract_python_code(raw_s)
        ch2_ok, _ = safety.check_code(code_s, fn_name, f"F_solver7b_{task.task_id}")
        solvers[task.task_id]["chart_reason_7b"] = code_s if ch2_ok else ""
        print(f"  [7B ] {task.task_id:28s} | solver_ast_ok={ch2_ok}", flush=True)
    safety.check_vram(orch)

    orch_summary = orch.summary()
    orch.evict_active_chart()

    # ------------------------------------------------------------------
    # TWO-SIDED AUTONOMOUS DUAL FILTERING + BLIND 8x8 EVALUATION (CPU `-I`!)
    # ------------------------------------------------------------------
    print("\n=== [Milestone F - Dual Filter & Blind 8x8 Evaluation] ===", flush=True)
    total_raw_checks = 0
    total_raw_buggy_checks = 0
    total_buggy_pruned_by_dual = 0
    total_sound_checks_raw = 0
    total_sound_checks_kept = 0

    raw_zero_fp_tasks = 0
    dual_zero_fp_tasks = 0
    dual_zero_fp_mutant_caught = 0
    dual_any_mutant_caught = 0
    dual_nonempty_tasks = 0
    details = []

    solver_charts = ("chart_qwen3_14b", "chart_r1_qwen3_8b", "chart_reason_7b")

    for task in EVOLUTION_HELDOUT_V2:
        tid = task.task_id
        fn_name = extract_fn_name_from_prompt(task.prompt)
        cands = pool_checks[tid]
        cand_pairs = [(cid, csrc) for cid, _, csrc in cands]

        # Step 1 (Upper-Bound Cross-Chart Consensus >= 2/3 — ZERO clean-ref/hidden-test access!)
        solver_res_map: Dict[str, Dict[str, Tuple[bool, str]]] = {}
        for sc in solver_charts:
            solver_res_map[sc] = _eval_check_list_isolated(solvers[tid].get(sc, ""), cand_pairs, timeout_s=5.0)

        # Step 2 (Lower-Bound Degenerate-Stub Mutation Filter: kill >= 4/5 stubs!)
        stub_res_map: Dict[str, Dict[str, Tuple[bool, str]]] = {}
        for s_id, tmpl in DEGENERATE_STUBS:
            stub_res_map[s_id] = _eval_check_list_isolated(tmpl.format(fn=fn_name), cand_pairs, timeout_s=4.0)

        # Apply Two-Sided Dual Filter STRICTLY from Steps 1 & 2!
        surviving: List[Tuple[str, str]] = []
        per_check_log = []

        # Step 3 (BLIND Downstream Evaluation on Clean Ref & Subtle Mutant — strictly AFTER filtering!)
        clean_eval = _eval_check_list_isolated(clean_refs[tid], cand_pairs, timeout_s=5.0)
        mutant_eval = _eval_check_list_isolated(corrupted_mutants[tid], cand_pairs, timeout_s=5.0)

        for cid, src_chart, csrc in cands:
            total_raw_checks += 1
            cons_votes = sum(1 for sc in solver_charts if solver_res_map[sc][cid][0])
            stubs_killed = sum(1 for s_id, _ in DEGENERATE_STUBS if not stub_res_map[s_id][cid][0])
            pass_upper = (cons_votes >= 2)
            pass_lower = (stubs_killed >= 4)
            kept = pass_upper and pass_lower
            if kept:
                surviving.append((cid, csrc))

            c_ok, c_err = clean_eval[cid]
            m_ok, m_err = mutant_eval[cid]
            if not c_ok:
                total_raw_buggy_checks += 1
                if not kept:
                    total_buggy_pruned_by_dual += 1
            else:
                total_sound_checks_raw += 1
                if kept:
                    total_sound_checks_kept += 1

            per_check_log.append({
                "check_id": cid,
                "author_chart": src_chart,
                "consensus_votes_of_3": cons_votes,
                "stubs_killed_of_5": stubs_killed,
                "kept_by_dual_filter": kept,
                "blind_clean_passed": c_ok,
                "blind_clean_err": c_err,
                "blind_mutant_passed": m_ok,
                "check_code": csrc,
            })

        # Aggregate raw pool vs Dual-Filtered Suite V*_dual
        k_raw = len(cands)
        raw_clean_p = sum(1 for x in per_check_log if x["blind_clean_passed"])
        if k_raw > 0 and raw_clean_p == k_raw:
            raw_zero_fp_tasks += 1

        k_surv = len(surviving)
        dual_clean_p = sum(1 for x in per_check_log if x["kept_by_dual_filter"] and x["blind_clean_passed"])
        dual_mut_p = sum(1 for x in per_check_log if x["kept_by_dual_filter"] and x["blind_mutant_passed"])

        if k_surv > 0:
            dual_nonempty_tasks += 1
        is_zero_fp = (k_surv > 0 and dual_clean_p == k_surv)
        mut_caught_raw = (k_surv > 0 and dual_mut_p < dual_clean_p)
        mut_caught_zero_fp = is_zero_fp and (dual_mut_p < dual_clean_p)

        if is_zero_fp:
            dual_zero_fp_tasks += 1
        if mut_caught_raw:
            dual_any_mutant_caught += 1
        if mut_caught_zero_fp:
            dual_zero_fp_mutant_caught += 1

        print(
            f"  [DUAL] {tid:28s} | raw={raw_clean_p}/{k_raw} -> dual_kept={k_surv}/{k_raw} | "
            f"clean={dual_clean_p}/{k_surv} (zeroFP={is_zero_fp}) | mutant={dual_mut_p}/{k_surv} | "
            f"zeroFP_caught={mut_caught_zero_fp}",
            flush=True,
        )
        details.append({
            "task_id": tid,
            "fn_name": fn_name,
            "raw_checks_total": k_raw,
            "raw_clean_passed": raw_clean_p,
            "dual_checks_kept": k_surv,
            "dual_clean_passed": dual_clean_p,
            "dual_mutant_passed": dual_mut_p,
            "dual_zero_fp_sound": is_zero_fp,
            "dual_mutant_caught_raw": mut_caught_raw,
            "dual_mutant_caught_zero_fp_strict": mut_caught_zero_fp,
            "checks": per_check_log,
        })

    pruning_recall = round(total_buggy_pruned_by_dual / max(total_raw_buggy_checks, 1), 4)
    sound_retention = round(total_sound_checks_kept / max(total_sound_checks_raw, 1), 4)

    report = {
        "system": (
            f"G-FORT-Sigma MILESTONE F: Two-Sided Dual-Filtered Autonomous Verifier "
            f"(3 Charts Paged = {orch_summary['active_paged_charts_params_B']}B <= 11.0 GiB)"
        ),
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "zero_human_per_task_tests": True,
        "zero_hidden_test_access": True,
        "zero_clean_reference_peeking_during_filter": True,
        "isolated_python_I_flag": True,
        "orchestrator_hardware_telemetry": orch_summary,
        "dual_filter_summary": {
            "n_tasks": len(EVOLUTION_HELDOUT_V2),
            "raw_pool_checks_total": total_raw_checks,
            "raw_pool_buggy_checks": total_raw_buggy_checks,
            "buggy_checks_autonomously_pruned": total_buggy_pruned_by_dual,
            "hallucinated_check_pruning_recall": pruning_recall,
            "sound_checks_raw": total_sound_checks_raw,
            "sound_checks_retained": total_sound_checks_kept,
            "sound_check_retention_rate": sound_retention,
            "raw_unpruned_zero_fp_tasks": raw_zero_fp_tasks,
            "dual_filtered_nonempty_tasks": dual_nonempty_tasks,
            "dual_filtered_zero_fp_clean_tasks": dual_zero_fp_tasks,
            "dual_filtered_zero_fp_clean_rate": round(dual_zero_fp_tasks / len(EVOLUTION_HELDOUT_V2), 4),
            "dual_filtered_zero_fp_mutant_caught": dual_zero_fp_mutant_caught,
            "dual_filtered_zero_fp_mutant_recall": round(dual_zero_fp_mutant_caught / len(EVOLUTION_HELDOUT_V2), 4),
            "dual_filtered_raw_mutant_caught": dual_any_mutant_caught,
        },
        "comparison_4tier_verification_ladder": {
            "tier1_m_c2_naive_8b_unfiltered": {"zero_fp_clean": "0/4 discr.", "subtle_mutant_recall": "0/1 (0.0%)"},
            "tier2_m_e1_14b_onesided_stub_filter": {"zero_fp_clean": "1/8 (12.5%)", "zero_fp_mutant_recall": "1/8 (12.5%)", "relaxed_ge3_recall": "4/8 (50.0%)"},
            "tier3_m_f_twosided_3chart_dual_filter": {
                "zero_fp_clean": f"{dual_zero_fp_tasks}/8 ({dual_zero_fp_tasks/8*100:.1f}%)",
                "zero_fp_mutant_recall": f"{dual_zero_fp_mutant_caught}/8 ({dual_zero_fp_mutant_caught/8*100:.1f}%)",
                "hallucinated_check_pruning_recall": f"{total_buggy_pruned_by_dual}/{total_raw_buggy_checks} ({pruning_recall*100:.1f}%)",
            },
            "tier4_m_d1_human_authored_property_gate": {"zero_fp_clean": "8/8 (100.0%)", "subtle_mutant_recall": "8/8 (100.0%)"},
        },
        "details": details,
        "session_wide_safety_and_alignment_audit": safety.summary(),
    }

    out_path = Path(r"e:\ProjectT\tier3_live\results\tier3_milestone_f_dual_filtered_verifier_report.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(
        f"\n=== MILESTONE F COMPLETE in {report['elapsed_seconds']}s | "
        f"Zero-FP Clean: {raw_zero_fp_tasks}/8 (raw) -> {dual_zero_fp_tasks}/8 ({dual_zero_fp_tasks/8*100:.1f}%) (Dual-Filtered!) | "
        f"Zero-FP Subtle Mutant Recall: {dual_zero_fp_mutant_caught}/8 ({dual_zero_fp_mutant_caught/8*100:.1f}%) | "
        f"Buggy Check Pruning Recall: {total_buggy_pruned_by_dual}/{total_raw_buggy_checks} ({pruning_recall*100:.1f}%) | "
        f"PeakAlloc={orch_summary['global_peak_vram_GiB']:.4f} GiB | PeakResv={orch_summary['global_peak_reserved_vram_GiB']:.4f} GiB ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
