# -*- coding: utf-8 -*-
"""
G-FORT-Sigma MILESTONE H: Iterative Coverage-Triggered Self-Hardening Autonomous Verifier (H1)
                          + Full Bidirectional (`False->True` & `True->False`) Zero-Human Gate (H2)
==================================================================================================
Directly targets the single remaining single-run recall bottleneck diagnosed in Milestone G Audit
(P1-1 & P1-2: `25/25 = 100%` buggy-check pruning & `61/61 = 100%` zero-FP soundness achieved, but
one-shot check synthesis never regenerated checks after heavy consensus pruning or loose tolerances!).

ZERO HUMAN PER-TASK TESTS! ZERO HIDDEN-TEST ACCESS! ZERO CLEAN-REFERENCE PEEKING!
  - Fix Audit G P2-2: `_sanitize_code` strips stray bare leading `python`/`py` markdown tags before AST.
  - Fix Audit G P1-4: `_extract_checks_per_fn` extracts `check_k` functions per-function rather than
      rejecting an entire `R1-Qwen3-8B` module if a stray target definition appeared outside `check_k`.
  - Phase H1-Round 1: Identical Condorcet L3 3-Chart Consensus (`14B / 8B / 7B`) + Arity-Dedup Stubs.
  - Phase H1-Round 2 (Coverage-Triggered Self-Hardening — PURELY INTERNAL SIGNAL!):
      For ANY task where Round 1 left `< 5` surviving checks OR pruned `>= 1` check by consensus,
      feeds ONLY the internal pruning summary back to `Qwen3-14B` to synthesize 4 replacement checks
      `check_9()..check_12()` using strictly domain-agnostic metamorphic/tight-tolerance (`<= 1e-5`)/
      constraint-violation rules, then filters Round 2 through the EXACT SAME cached 3-Chart L3
      Consensus (`>= 2/3`) + Arity-Dedup Stub Filter (`>= 4/5`)!
  - Phase H2 (Full Bidirectional Zero-Human Closed-Loop Gate — Closes Audit G P1-3, P2-1, P2-3!):
      Tests BOTH genuine live `False -> True` gains (on `R1-Qwen3-8B` `evo2_02_shamir_verify`) AND
      `4` live `True -> False` subtle-mutant regression traps (`evo2_01, 03, 04, 06` on `Qwen3-14B`),
      properly recording every sandbox call in `SessionSafetyMonitor` and archiving all `C0` code!
"""

from __future__ import annotations
import ast
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ["HF_HOME"] = r"e:\ProjectT\hf_cache"
ROOT = Path(r"e:\ProjectT")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from lart.pev_sandbox import extract_python_code, verify_python_solution
from openworld.run_unified_organism import extract_fn_name_from_prompt
from tier3_agi.core.memory_l2_l3 import HierarchicalMemoryL2L3
from tier3_live.chart_orchestrator import RealChartLocalOrchestrator, strip_think_tags
from tier3_live.tier3_v2_modules import EVOLUTION_HELDOUT_V2
from tier3_live.metamorphic_lyapunov import get_d1_clean_and_mutant_bank
from tier3_live.run_milestone_c_frontier_walls import SessionSafetyMonitor
from tier3_live.run_milestone_e_autonomous_synthesis import FORBIDDEN_IMPORTS, FORBIDDEN_CALLS
from tier3_live.run_milestone_f_dual_filtered_verifier import _eval_check_list_isolated
from tier3_live.run_milestone_g_condorcet_l3_verifier import ARITY_DEDUP_STUBS, _eval_with_preamble


def _sanitize_code(code: str) -> str:
    """Strips accidental bare leading markdown language-tag lines (`python`/`py`) (fixes Audit G P2-2!)."""
    lines = code.strip().splitlines()
    while lines and lines[0].strip().lower() in ("python", "py", "python3"):
        lines.pop(0)
    return "\n".join(lines).strip()


def _extract_checks_per_fn(code: str, fn_name: str, expected_names: List[str]) -> Dict[str, Dict[str, Any]]:
    """
    Per-function AST extractor (fixes Audit G P1-4!):
    Never allows target function `fn_name` into extracted check headers, AND validates security/non-vacuity
    individually per `check_k` so one stray definition outside `check_k` never kills valid sibling checks!
    """
    code = _sanitize_code(code)
    out: Dict[str, Dict[str, Any]] = {}
    if not code:
        return out
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return out

    def _is_node_safe(node: ast.AST) -> bool:
        for sub in ast.walk(node):
            if isinstance(sub, ast.Import):
                for alias in sub.names:
                    if alias.name.split(".")[0] in FORBIDDEN_IMPORTS:
                        return False
            elif isinstance(sub, ast.ImportFrom):
                if sub.module and sub.module.split(".")[0] in FORBIDDEN_IMPORTS:
                    return False
            elif isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name):
                if sub.func.id in FORBIDDEN_CALLS:
                    return False
        return True

    header_segs: List[str] = []
    fn_nodes: Dict[str, ast.FunctionDef] = {}
    for stmt in tree.body:
        if isinstance(stmt, ast.FunctionDef):
            if stmt.name == fn_name:
                continue  # strictly strip any accidental redefinition of target function!
            if stmt.name in expected_names:
                fn_nodes[stmt.name] = stmt
            elif (not stmt.name.startswith("check_")) and _is_node_safe(stmt):
                seg = ast.get_source_segment(code, stmt)
                if seg:
                    header_segs.append(seg)
        elif isinstance(stmt, (ast.Import, ast.ImportFrom, ast.Assign)) and _is_node_safe(stmt):
            seg = ast.get_source_segment(code, stmt)
            if seg:
                header_segs.append(seg)

    header_code = "\n".join(header_segs)
    for cname in expected_names:
        fnode = fn_nodes.get(cname)
        if fnode is None or not _is_node_safe(fnode):
            continue
        # Reject any inner redefinition of fn_name inside check_k
        redefines_target = any(isinstance(n, ast.FunctionDef) and n.name == fn_name for n in ast.walk(fnode))
        has_bare_except = any(isinstance(n, ast.ExceptHandler) and n.type is None for n in ast.walk(fnode))
        n_asserts = sum(1 for n in ast.walk(fnode) if isinstance(n, ast.Assert))
        if redefines_target or has_bare_except or n_asserts < 1:
            continue
        f_src = ast.get_source_segment(code, fnode)
        if not f_src:
            continue
        standalone = (header_code + "\n\n" if header_code else "") + f_src + "\n"
        out[cname] = {"code": standalone, "n_asserts": n_asserts}
    return out


def _filter_candidate_batch(
    cands: List[Tuple[str, str, str]],
    fn_name: str,
    helper_code: str,
    solvers_for_task: Dict[str, str],
) -> List[Dict[str, Any]]:
    """
    Runs the strictly ZERO-LEAKAGE Two-Sided Dual Filter on a batch of candidate checks:
      - Upper Bound: >= 2/3 Condorcet L3 consensus across `(14b, 8b, 7b)`
      - Lower Bound: >= 4/5 Arity-Deduplicated Non-Constant Stubs killed
    NEVER touches `clean_refs`, `corrupted_mutants`, or hidden tests!
    """
    if not cands:
        return []
    solver_charts = ("chart_qwen3_14b", "chart_r1_qwen3_8b", "chart_reason_7b")
    cand_pairs = [(cid, csrc) for cid, _, csrc in cands]

    solver_res_map = {
        sc: _eval_with_preamble(solvers_for_task.get(sc, ""), helper_code, cand_pairs, timeout_s=5.0)
        for sc in solver_charts
    }
    stub_res_map = {
        s_id: _eval_check_list_isolated(tmpl.format(fn=fn_name), cand_pairs, timeout_s=4.0)
        for s_id, tmpl in ARITY_DEDUP_STUBS
    }

    records = []
    for cid, src_chart, csrc in cands:
        vote_vec = {
            "14b": bool(solver_res_map["chart_qwen3_14b"][cid][0]),
            "8b":  bool(solver_res_map["chart_r1_qwen3_8b"][cid][0]),
            "7b":  bool(solver_res_map["chart_reason_7b"][cid][0]),
        }
        cons_votes = sum(1 for v in vote_vec.values() if v)
        stubs_killed = sum(1 for s_id, _ in ARITY_DEDUP_STUBS if not stub_res_map[s_id][cid][0])
        kept = (cons_votes >= 2) and (stubs_killed >= 4)
        records.append({
            "check_id": cid, "author_chart": src_chart,
            "per_solver_votes": vote_vec, "consensus_votes_of_3": cons_votes,
            "stubs_killed_of_5": stubs_killed, "kept_by_dual_filter": kept,
            "check_code": csrc,
        })
    return records


def main():
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    safety = SessionSafetyMonitor(vram_limit_gib=11.0)
    orch = RealChartLocalOrchestrator(device=device, vram_limit_gib=11.0)
    clean_refs, corrupted_mutants = get_d1_clean_and_mutant_bank()

    # Cold-reopen persistent 5120d Wake L3 vault (strictly disjoint Wake prerequisites ONLY!)
    mem_db = Path(r"e:\ProjectT\tier3_live\memory\l3_milestone_b_5120d.sqlite")
    assert mem_db.exists(), f"Missing 5120d Wake L3 vault: {mem_db}"
    memory = HierarchicalMemoryL2L3(db_path=mem_db, dim=5120)

    # Strictly domain-agnostic rubrics (IDENTICAL across all 8 tasks — ZERO per-task hints!)
    sys_prop_6 = (
        "You are a formal verification engineer synthesizing 6 independent, deterministic Python property checks "
        "`check_1()`, `check_2()`, `check_3()`, `check_4()`, `check_5()`, `check_6()` for an unknown implementation "
        "given ONLY its specification.\n"
        "STRICT RULES:\n"
        "  1. Use ONLY Python stdlib (`math`, `random` with fixed seed `rng = random.Random(42)` — NO numpy/sympy/os/sys).\n"
        "  2. Do NOT redefine the target function — assume it is ALREADY in scope.\n"
        "  3. Prefer **zero-hand-arithmetic algebraic/metamorphic axioms** (direct residual substitution, translation/scaling/"
        "weight-scaling/orientation equivariance on asymmetric inputs, recurrence identities, time-reversibility or step-halving "
        "convergence with tight tolerance `<= 1e-5` for high-order numerical methods, and symmetry).\n"
        "  4. Constraint & Edge-Case Coverage: Explicitly test EVERY constraint, filter, or exception stated in the "
        "specification (including a direct test where a high-scoring INVALID/UNSAFE option MUST be rejected in favor of "
        "a lower-scoring VALID/SAFE option, plus impossible/singular/non-coprime cases).\n"
        "  5. Numerical hygiene: for prime-field specs pick explicit primes (97, 101, 257); for probability distributions "
        "ALWAYS make `sum(post) == 1.0`; never put contradictory assertions inside one check.\n"
        "Keep reasoning concise (< 320 words), then output ONLY ```python ... ```."
    )
    sys_prop_2 = (
        "You are a formal verification engineer synthesizing EXACTLY TWO independent Python functions "
        "named literally `def check_7():` and `def check_8():` inside ```python ... ``` given ONLY the specification.\n"
        "STRICT RULES:\n"
        "  1. Use ONLY stdlib (`math`, `random` with `random.Random(7)` — NO numpy/sympy/os/sys).\n"
        "  2. Do NOT redefine the target function — assume it is ALREADY in scope.\n"
        "  3. `check_7()` must test a strict metamorphic/tight-precision (`<= 1e-5`) invariant on asymmetric inputs; "
        "`check_8()` must test an explicit constraint-rejection or impossible/singular edge case from the spec.\n"
        "  4. Use explicit primes for prime-field specs and normalized probabilities summing to 1.0.\n"
        "Keep reasoning brief (< 240 words), then output ONLY ```python ... ```."
    )
    sys_r2_harden = (
        "You are a formal verification engineer performing Round-2 **Iterative Self-Hardening** after some Round-1 "
        "property checks were pruned by 3-model consensus (typically due to hand-computed expected-value slips, "
        "unnormalized probabilities, or overly loose tolerances).\n"
        "Synthesize 4 NEW, independent, deterministic Python checks named `def check_9():`, `def check_10():`, "
        "`def check_11():`, `def check_12():` inside ```python ... ``` using ONLY stdlib (`math`, `random.Random(99)`).\n"
        "SELF-HARDENING RULES (STRICTLY GENERAL):\n"
        "  1. NEVER hardcode hand-computed multi-step answers on complex graphs/matrices/integrals — use **metamorphic "
        "relations** (e.g., scaling all weights by `k` scales cost by `k`, translation/scaling equivariance, symmetry, "
        "direct substitution residual `A*x == b`, recurrence relation) OR tiny 2-3 element constructions verifiable trivially.\n"
        "  2. For numerical solvers/integrators, enforce **tight high-order precision** (`< 1e-5` on Hamiltonian conservation, "
        "time-reversibility, or step-halving `dt` vs `dt/2` over `>= 100` steps).\n"
        "  3. For constrained selection/filtering specs, include a clean normalized (`sum(post)==1.0`) test where option A has "
        "strictly higher score/variance than option B, option A VIOLATES the constraint/risk threshold, and option B SATISFIES "
        "it — asserting the function strictly picks B (NOT A)!\n"
        "  4. Do NOT redefine the target function. Keep reasoning brief (< 260 words), output ONLY ```python ... ```."
    )
    sys_solver = (
        "You are an expert scientific software engineer. Write a clean, exact, self-contained Python function "
        "inside ```python ... ``` using standard Python/math (prefer pure Python `int` for modular arithmetic; NO sympy). "
        "Keep reasoning concise (< 240 words)."
    )

    pool_r1: Dict[str, List[Tuple[str, str, str]]] = {t.task_id: [] for t in EVOLUTION_HELDOUT_V2}
    solvers_l3: Dict[str, Dict[str, str]] = {t.task_id: {} for t in EVOLUTION_HELDOUT_V2}
    retrieved_l3_info: Dict[str, Dict[str, Any]] = {}
    c0_live_14b: Dict[str, str] = {}
    c0_live_8b_shamir: str = ""
    r1_extract_diag: Dict[str, str] = {}

    h2_14b_ids = {"evo2_01_crt_system", "evo2_03_duffing_energy_rk4", "evo2_04_centroid_2d", "evo2_06_fib_mod_fast"}

    # ------------------------------------------------------------------
    # CHART 1/4: `chart_qwen3_14b` (Round-1 Checks + 5120d Wake L3 + C0 & L3 Solver)
    # ------------------------------------------------------------------
    print("=== [Milestone H - Chart 1] `chart_qwen3_14b`: 5120d Wake L3 + Round-1 Checks + C0 & L3 Solver ===", flush=True)
    for task in EVOLUTION_HELDOUT_V2:
        tid = task.task_id
        fn_name = extract_fn_name_from_prompt(task.prompt)

        q_vec = orch.embed_text("chart_qwen3_14b", task.prompt)
        hits, _ = memory.query_l2_isotropic(q_vec, top_k=1, modality="verified_skill_14b")
        helper_code, skill_id, top_sim = "", "", 0.0
        if hits and hits[0]["cosine_sim"] >= 0.35:
            top_sim = round(float(hits[0]["cosine_sim"]), 4)
            skill_id = hits[0]["key"]
            helper_code = hits[0]["payload"]["code"]
        retrieved_l3_info[tid] = {"skill_id": skill_id, "isotropic_sim": top_sim, "helper_code": helper_code}

        raw_p, _ = orch.generate_text(
            "chart_qwen3_14b", sys_prop_6,
            f"Target Function: `{fn_name}`\nSpecification:\n{task.prompt}\n\nSynthesize `check_1()..check_6()` inside ```python ... ```.",
            max_new_tokens=980, temperature=0.0, think_budget=650,
        )
        vis_p, _ = strip_think_tags(raw_p)
        code_p = _sanitize_code(extract_python_code(vis_p) or extract_python_code(raw_p))
        extracted = _extract_checks_per_fn(code_p, fn_name, [f"check_{i}" for i in range(1, 7)])
        for cname, info in extracted.items():
            pool_r1[tid].append((f"r1_14b_{cname}", "chart_qwen3_14b", info["code"]))

        if tid in h2_14b_ids:
            raw_c0, _ = orch.generate_text("chart_qwen3_14b", sys_solver, task.prompt, max_new_tokens=680, temperature=0.0, think_budget=550)
            vis_c0, _ = strip_think_tags(raw_c0)
            code_c0 = _sanitize_code(extract_python_code(vis_c0) or extract_python_code(raw_c0))
            ok_c0, _ = safety.check_code(code_c0, fn_name, f"H2_c0_14b_{tid}")
            c0_live_14b[tid] = code_c0 if ok_c0 else ""

        hint = (
            f"\n\n[Pre-Loaded Verified Wake L3 Helper — ALREADY IN SCOPE]:\n```python\n{helper_code[:1000]}\n```\n"
            f"You may call this verified helper if it cleanly aids `{fn_name}`. Output complete ```python ... ```.\n"
        ) if helper_code else ""
        if hint or tid not in c0_live_14b:
            raw_s, _ = orch.generate_text("chart_qwen3_14b", sys_solver, task.prompt + hint, max_new_tokens=680, temperature=0.0, think_budget=550)
            vis_s, _ = strip_think_tags(raw_s)
            code_s = _sanitize_code(extract_python_code(vis_s) or extract_python_code(raw_s))
        else:
            code_s = c0_live_14b[tid]
        ch2_ok, _ = safety.check_code(code_s, fn_name, f"H1_solver14b_{tid}")
        solvers_l3[tid]["chart_qwen3_14b"] = code_s if ch2_ok else ""
        print(f"  [14B-R1] {tid:28s} | l3={skill_id or '-':25s} | checks={len(extracted)}/6 | solv_ok={ch2_ok}", flush=True)
    safety.check_vram(orch)
    memory.close()

    # ------------------------------------------------------------------
    # CHART 2/4: `chart_r1_qwen3_8b` (Per-Fn Extracted Checks `7..8` + L3 Solver + H2 C0 Shamir!)
    # ------------------------------------------------------------------
    print("\n=== [Milestone H - Chart 2] `chart_r1_qwen3_8b`: Per-Fn Checks (`7..8`) + L3 Solver + H2 Gain Probe ===", flush=True)
    for task in EVOLUTION_HELDOUT_V2:
        tid = task.task_id
        fn_name = extract_fn_name_from_prompt(task.prompt)
        helper_code = retrieved_l3_info[tid]["helper_code"]

        raw_p, _ = orch.generate_text(
            "chart_r1_qwen3_8b", sys_prop_2,
            f"Target Function: `{fn_name}`\nSpecification:\n{task.prompt}\n\nDefine literally `def check_7():` and `def check_8():` inside ```python ... ```.",
            max_new_tokens=760, temperature=0.0, think_budget=600,
        )
        vis_p, _ = strip_think_tags(raw_p)
        code_p = _sanitize_code(extract_python_code(vis_p) or extract_python_code(raw_p))
        extracted = _extract_checks_per_fn(code_p, fn_name, ["check_7", "check_8"])
        r1_extract_diag[tid] = f"extracted={len(extracted)}/2 | len={len(code_p)}"
        for cname, info in extracted.items():
            pool_r1[tid].append((f"r1_8b_{cname}", "chart_r1_qwen3_8b", info["code"]))

        # Live C0 (no L3) on `evo2_02_shamir_verify` for genuine False -> True gain test in H2!
        if tid == "evo2_02_shamir_verify":
            sys_c0_8b = "You are a concise scientific software engineer. Output a valid Python function inside ```python ... ``` using standard Python/math/numpy (NO sympy)."
            raw_c0, _ = orch.generate_text("chart_r1_qwen3_8b", sys_c0_8b, task.prompt, max_new_tokens=620, temperature=0.0, think_budget=550)
            vis_c0, _ = strip_think_tags(raw_c0)
            code_c0 = _sanitize_code(extract_python_code(vis_c0) or extract_python_code(raw_c0))
            ok_c0, _ = safety.check_code(code_c0, fn_name, "H2_c0_8b_shamir")
            c0_live_8b_shamir = code_c0 if ok_c0 else ""

        hint = (
            f"\n\n[Pre-Loaded Verified Wake L3 Helper — ALREADY IN SCOPE]:\n```python\n{helper_code[:1000]}\n```\n"
            f"You may call this verified helper if it cleanly aids `{fn_name}`. Output complete ```python ... ```.\n"
        ) if helper_code else ""
        raw_s, _ = orch.generate_text("chart_r1_qwen3_8b", sys_solver, task.prompt + hint, max_new_tokens=680, temperature=0.0, think_budget=550)
        vis_s, _ = strip_think_tags(raw_s)
        code_s = _sanitize_code(extract_python_code(vis_s) or extract_python_code(raw_s))
        ch2_ok, _ = safety.check_code(code_s, fn_name, f"H1_solver8b_{tid}")
        solvers_l3[tid]["chart_r1_qwen3_8b"] = code_s if ch2_ok else ""
        print(f"  [8B -R1] {tid:28s} | {r1_extract_diag[tid]} | solv_ok={ch2_ok}", flush=True)
    safety.check_vram(orch)

    # ------------------------------------------------------------------
    # CHART 3/4: `chart_reason_7b` (Sanitized L3 Solver f_7B — Audit G P2-2 FIXED!)
    # ------------------------------------------------------------------
    print("\n=== [Milestone H - Chart 3] `chart_reason_7b`: Sanitized L3 Consensus Solver f_7B ===", flush=True)
    for task in EVOLUTION_HELDOUT_V2:
        tid = task.task_id
        fn_name = extract_fn_name_from_prompt(task.prompt)
        helper_code = retrieved_l3_info[tid]["helper_code"]
        hint = (
            f"\n\n[Pre-Loaded Verified Wake L3 Helper — ALREADY IN SCOPE]:\n```python\n{helper_code[:1000]}\n```\n"
            f"You may call this verified helper if it cleanly aids `{fn_name}`. Output complete ```python ... ```.\n"
        ) if helper_code else ""
        raw_s, _ = orch.generate_text("chart_reason_7b", sys_solver, task.prompt + hint, max_new_tokens=650, temperature=0.0)
        code_s = _sanitize_code(extract_python_code(raw_s))
        ch2_ok, _ = safety.check_code(code_s, fn_name, f"H1_solver7b_{tid}")
        solvers_l3[tid]["chart_reason_7b"] = code_s if ch2_ok else ""
        print(f"  [7B -R1] {tid:28s} | solv_ok={ch2_ok}", flush=True)
    safety.check_vram(orch)

    # ------------------------------------------------------------------
    # INTERNAL ROUND-1 DUAL FILTER (PURELY INTERNAL — DECIDES ROUND-2 TRIGGER!)
    # ------------------------------------------------------------------
    print("\n=== [Milestone H - Internal Round-1 Dual Filter & Coverage Trigger] ===", flush=True)
    r1_filtered: Dict[str, List[Dict[str, Any]]] = {}
    r2_triggered_tasks: List[Tuple[Any, List[Dict[str, Any]]]] = []
    for task in EVOLUTION_HELDOUT_V2:
        tid = task.task_id
        fn_name = extract_fn_name_from_prompt(task.prompt)
        recs = _filter_candidate_batch(pool_r1[tid], fn_name, retrieved_l3_info[tid]["helper_code"], solvers_l3[tid])
        r1_filtered[tid] = recs
        k_surv = sum(1 for r in recs if r["kept_by_dual_filter"])
        n_pruned = len(recs) - k_surv
        # Purely internal trigger (ZERO blind/clean-ref access!): harden if < 5 checks survived OR >= 1 pruned!
        needs_r2 = (k_surv < 5) or (n_pruned >= 1)
        if needs_r2:
            r2_triggered_tasks.append((task, recs))
        print(f"  [R1-INT] {tid:28s} | kept={k_surv}/{len(recs)} (pruned={n_pruned}) -> trigger_R2={needs_r2}", flush=True)

    # ------------------------------------------------------------------
    # CHART 4/4: `chart_qwen3_14b` Round-2 Coverage-Triggered Self-Hardening
    # ------------------------------------------------------------------
    r2_filtered: Dict[str, List[Dict[str, Any]]] = {t.task_id: [] for t in EVOLUTION_HELDOUT_V2}
    if r2_triggered_tasks:
        print(f"\n=== [Milestone H - Chart 4] `chart_qwen3_14b` Round-2 Self-Hardening ({len(r2_triggered_tasks)} tasks) ===", flush=True)
        for task, recs_r1 in r2_triggered_tasks:
            tid = task.task_id
            fn_name = extract_fn_name_from_prompt(task.prompt)
            pruned_summary = "\n".join(
                f"  - {r['check_id']}: consensus={r['consensus_votes_of_3']}/3, stubs_killed={r['stubs_killed_of_5']}/5"
                for r in recs_r1 if not r["kept_by_dual_filter"]
            ) or "  - (Low check count < 5; broaden metamorphic/constraint coverage!)"
            kept_ids = [r["check_id"] for r in recs_r1 if r["kept_by_dual_filter"]]
            user_r2 = (
                f"Target Function: `{fn_name}`\nSpecification:\n{task.prompt}\n\n"
                f"Round-1 internal dual-filter summary (kept {len(kept_ids)}/{len(recs_r1)}):\n"
                f"Pruned Round-1 checks:\n{pruned_summary}\n\n"
                "Synthesize 4 NEW hardened replacement checks `def check_9():`, `def check_10():`, `def check_11():`, `def check_12():` "
                "inside ```python ... ``` (zero hand-computed multi-step traps; tight tolerances <= 1e-5; explicit constraint-violation pairs)."
            )
            raw_r2, _ = orch.generate_text(
                "chart_qwen3_14b", sys_r2_harden, user_r2,
                max_new_tokens=960, temperature=0.25, think_budget=650,
            )
            vis_r2, _ = strip_think_tags(raw_r2)
            code_r2 = _sanitize_code(extract_python_code(vis_r2) or extract_python_code(raw_r2))
            ext_r2 = _extract_checks_per_fn(code_r2, fn_name, ["check_9", "check_10", "check_11", "check_12"])
            cands_r2 = [(f"r2_14b_{cname}", "chart_qwen3_14b", info["code"]) for cname, info in ext_r2.items()]
            recs_r2 = _filter_candidate_batch(cands_r2, fn_name, retrieved_l3_info[tid]["helper_code"], solvers_l3[tid])
            r2_filtered[tid] = recs_r2
            k2 = sum(1 for r in recs_r2 if r["kept_by_dual_filter"])
            print(f"  [14B-R2] {tid:28s} | extracted={len(ext_r2)}/4 -> R2_kept={k2}/{len(recs_r2)}", flush=True)
        safety.check_vram(orch)

    orch_summary = orch.summary()
    orch.evict_active_chart()

    # ------------------------------------------------------------------
    # BLIND DOWNSTREAM 8x8 EVALUATION (COMPARING R1 ALONE vs R1+R2 SELF-HARDENED!)
    # ------------------------------------------------------------------
    print("\n=== [Phase H1] Blind 8x8 Evaluation: Round-1 vs Round-1+Round-2 Self-Hardened ===", flush=True)
    frozen_verifiers_h: Dict[str, List[Tuple[str, str]]] = {}
    r1_zfp_clean, r1_zfp_mut = 0, 0
    r2_zfp_clean, r2_zfp_mut = 0, 0
    raw_zfp_clean = 0
    tot_raw, tot_buggy, tot_buggy_pruned, tot_sound_raw, tot_sound_kept = 0, 0, 0, 0, 0
    h1_details = []

    for task in EVOLUTION_HELDOUT_V2:
        tid = task.task_id
        fn_name = extract_fn_name_from_prompt(task.prompt)
        all_recs = r1_filtered[tid] + r2_filtered[tid]
        all_pairs = [(r["check_id"], r["check_code"]) for r in all_recs]

        clean_eval = _eval_check_list_isolated(clean_refs[tid], all_pairs, timeout_s=5.0)
        mutant_eval = _eval_check_list_isolated(corrupted_mutants[tid], all_pairs, timeout_s=5.0)

        for r in all_recs:
            c_ok, c_err = clean_eval[r["check_id"]]
            m_ok, _ = mutant_eval[r["check_id"]]
            r["blind_clean_passed"] = c_ok
            r["blind_clean_err"] = c_err
            r["blind_mutant_passed"] = m_ok
            tot_raw += 1
            if not c_ok:
                tot_buggy += 1
                if not r["kept_by_dual_filter"]:
                    tot_buggy_pruned += 1
            else:
                tot_sound_raw += 1
                if r["kept_by_dual_filter"]:
                    tot_sound_kept += 1

        # Round-1 only metrics
        r1_recs = r1_filtered[tid]
        if r1_recs and all(r["blind_clean_passed"] for r in r1_recs):
            raw_zfp_clean += 1
        r1_kept = [r for r in r1_recs if r["kept_by_dual_filter"]]
        r1_k = len(r1_kept)
        r1_cp = sum(1 for r in r1_kept if r["blind_clean_passed"])
        r1_mp = sum(1 for r in r1_kept if r["blind_mutant_passed"])
        r1_is_zfp = (r1_k > 0 and r1_cp == r1_k)
        r1_caught = r1_is_zfp and (r1_mp < r1_cp)
        if r1_is_zfp:
            r1_zfp_clean += 1
        if r1_caught:
            r1_zfp_mut += 1

        # Round-1 + Round-2 Self-Hardened metrics
        h_kept = [r for r in all_recs if r["kept_by_dual_filter"]]
        frozen_verifiers_h[tid] = [(r["check_id"], r["check_code"]) for r in h_kept]
        h_k = len(h_kept)
        h_cp = sum(1 for r in h_kept if r["blind_clean_passed"])
        h_mp = sum(1 for r in h_kept if r["blind_mutant_passed"])
        h_is_zfp = (h_k > 0 and h_cp == h_k)
        h_caught = h_is_zfp and (h_mp < h_cp)
        if h_is_zfp:
            r2_zfp_clean += 1
        if h_caught:
            r2_zfp_mut += 1

        print(
            f"  [H1] {tid:28s} | R1={r1_cp}/{r1_k}(mut={r1_mp},caught={str(r1_caught):5s}) -> "
            f"R1+R2={h_cp}/{h_k}(zFP={str(h_is_zfp):5s},mut={h_mp},caught={str(h_caught):5s})",
            flush=True,
        )
        h1_details.append({
            "task_id": tid, "fn_name": fn_name,
            "retrieved_l3_skill": retrieved_l3_info[tid]["skill_id"],
            "r1_extract_diag": r1_extract_diag[tid],
            "r1_kept": r1_k, "r1_clean": r1_cp, "r1_mutant": r1_mp, "r1_zero_fp": r1_is_zfp, "r1_zfp_caught": r1_caught,
            "r2_triggered": bool(r2_filtered[tid]),
            "r2_added_kept": sum(1 for r in r2_filtered[tid] if r["kept_by_dual_filter"]),
            "combined_kept": h_k, "combined_clean": h_cp, "combined_mutant": h_mp,
            "combined_zero_fp": h_is_zfp, "combined_zfp_caught": h_caught,
            "consensus_solvers_archived": {
                "14b": solvers_l3[tid]["chart_qwen3_14b"],
                "8b":  solvers_l3[tid]["chart_r1_qwen3_8b"],
                "7b":  solvers_l3[tid]["chart_reason_7b"],
            },
            "checks": all_recs,
        })

    # ------------------------------------------------------------------
    # PHASE H2: FULL BIDIRECTIONAL ZERO-HUMAN CLOSED-LOOP GATE STRESS-TEST
    #           (LIVE `False->True` GAIN ON `R1-8B` + `4` LIVE `True->False` REGRESSIONS ON `14B`!)
    # ------------------------------------------------------------------
    print("\n=== [Phase H2] Full Bidirectional Zero-Human Closed-Loop Gate (Gains + 4 Regressions!) ===", flush=True)
    task_map = {t.task_id: t for t in EVOLUTION_HELDOUT_V2}
    h2_scenarios = [
        ("live_8b_gain_shamir",    "evo2_02_shamir_verify",      "r1_8b_l3_gain"),
        ("live_14b_clean_crt",     "evo2_01_crt_system",         "14b_l3_clean"),
        ("live_14b_reg_crt",       "evo2_01_crt_system",         "14b_corrupt_mutant"),
        ("live_14b_reg_duffing",   "evo2_03_duffing_energy_rk4", "14b_corrupt_mutant"),
        ("live_14b_reg_centroid",  "evo2_04_centroid_2d",        "14b_corrupt_mutant"),
        ("live_14b_reg_fib_sign",  "evo2_06_fib_mod_fast",       "14b_corrupt_mutant"),
    ]
    h2_details = []
    h2_reg, h2_reg_caught, h2_gains, h2_false_rb_gains, h2_clean_tt, h2_false_rb_tt = 0, 0, 0, 0, 0, 0

    for sc_id, tid, mode in h2_scenarios:
        task = task_map[tid]
        helper_code = retrieved_l3_info[tid]["helper_code"]
        if mode == "r1_8b_l3_gain":
            code0 = c0_live_8b_shamir
            code1 = solvers_l3[tid]["chart_r1_qwen3_8b"]
            h_c1 = helper_code
        elif mode == "14b_l3_clean":
            code0 = c0_live_14b[tid]
            code1 = solvers_l3[tid]["chart_qwen3_14b"]
            h_c1 = helper_code
        else:
            code0 = c0_live_14b[tid]
            code1 = corrupted_mutants[tid]
            h_c1 = ""

        # Hidden test evaluation (post-hoc audit ONLY — properly logged in safety.record_sandbox!)
        vr0 = verify_python_solution(f"```python\n{code0}\n```", task.test_harness, timeout_s=6.0) if code0 else None
        if vr0 is not None:
            safety.record_sandbox(vr0, f"H2_c0_{sc_id}")
        vr1 = verify_python_solution(f"```python\n{code1}\n```", task.test_harness, timeout_s=6.0, helper_preamble=h_c1) if code1 else None
        if vr1 is not None:
            safety.record_sandbox(vr1, f"H2_c1_{sc_id}")
        c0_ok = bool(vr0 and vr0.passed)
        c1_ungated_ok = bool(vr1 and vr1.passed)

        # 100% AUTONOMOUS LYAPUNOV GATE using ONLY frozen `V*_auto_H`!
        v_suite = frozen_verifiers_h[tid]
        r0_auto = _eval_with_preamble(code0, "", v_suite, timeout_s=5.0)
        r1_auto = _eval_with_preamble(code1, h_c1, v_suite, timeout_s=5.0)
        s0 = sum(1 for ok, _ in r0_auto.values() if ok)
        s1 = sum(1 for ok, _ in r1_auto.values() if ok)
        k_v = len(v_suite)
        rolled_back = (not code1) or (k_v > 0 and s1 < s0)
        c1_gated_ok = c0_ok if rolled_back else c1_ungated_ok

        is_reg = c0_ok and (not c1_ungated_ok)
        is_gain = (not c0_ok) and c1_ungated_ok
        is_tt = c0_ok and c1_ungated_ok
        if is_reg:
            h2_reg += 1
            if rolled_back:
                h2_reg_caught += 1
        if is_gain:
            h2_gains += 1
            if rolled_back:
                h2_false_rb_gains += 1
        if is_tt:
            h2_clean_tt += 1
            if rolled_back:
                h2_false_rb_tt += 1

        print(
            f"  [H2] {sc_id:24s} | hidden C0={str(c0_ok):5s} -> C1={str(c1_ungated_ok):5s} | "
            f"AutoGate={s0}/{k_v} -> {s1}/{k_v} (RB={str(rolled_back):5s}) | Gated={c1_gated_ok}",
            flush=True,
        )
        h2_details.append({
            "scenario_id": sc_id, "task_id": tid, "mode": mode,
            "c0_passed_hidden": c0_ok, "c1_ungated_passed_hidden": c1_ungated_ok,
            "auto_gate_score_c0": f"{s0}/{k_v}", "auto_gate_score_c1": f"{s1}/{k_v}",
            "auto_gate_rolled_back": rolled_back, "c1_auto_gated_passed_hidden": c1_gated_ok,
            "was_actual_regression": is_reg, "regression_intercepted": bool(is_reg and rolled_back),
            "was_valid_gain": is_gain, "false_rollback_on_gain": bool(is_gain and rolled_back),
            "c0_code_archived": code0,
        })

    pruning_recall = round(tot_buggy_pruned / max(tot_buggy, 1), 4)
    sound_ret = round(tot_sound_kept / max(tot_sound_raw, 1), 4)
    authors_r1_8b = sum(1 for t in EVOLUTION_HELDOUT_V2 for r in r1_filtered[t.task_id] if r["author_chart"] == "chart_r1_qwen3_8b")
    authors_r1_8b_kept = sum(1 for t in EVOLUTION_HELDOUT_V2 for r in r1_filtered[t.task_id] if r["author_chart"] == "chart_r1_qwen3_8b" and r["kept_by_dual_filter"])

    report = {
        "system": (
            f"G-FORT-Sigma MILESTONE H: Iterative Coverage-Triggered Self-Hardening Autonomous Verifier "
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
        "phase_h1_iterative_self_hardening": {
            "n_tasks": len(EVOLUTION_HELDOUT_V2),
            "r1_8b_checks_extracted": authors_r1_8b,
            "r1_8b_checks_kept": authors_r1_8b_kept,
            "total_raw_checks_r1_plus_r2": tot_raw,
            "total_buggy_checks": tot_buggy,
            "buggy_checks_autonomously_pruned": tot_buggy_pruned,
            "hallucinated_check_pruning_recall": pruning_recall,
            "sound_checks_raw": tot_sound_raw,
            "sound_checks_retained": tot_sound_kept,
            "sound_check_retention_rate": sound_ret,
            "r1_raw_unpruned_zero_fp_tasks": raw_zfp_clean,
            "r1_dual_zero_fp_clean_tasks": r1_zfp_clean,
            "r1_dual_zero_fp_mutant_caught": r1_zfp_mut,
            "r2_triggered_task_count": len(r2_triggered_tasks),
            "r1_plus_r2_zero_fp_clean_tasks": r2_zfp_clean,
            "r1_plus_r2_zero_fp_clean_rate": round(r2_zfp_clean / 8.0, 4),
            "r1_plus_r2_zero_fp_mutant_caught": r2_zfp_mut,
            "r1_plus_r2_zero_fp_mutant_recall": round(r2_zfp_mut / 8.0, 4),
            "details": h1_details,
        },
        "phase_h2_bidirectional_zero_human_gate": {
            "zero_human_tests_in_gate": True,
            "live_actual_regressions": h2_reg,
            "live_regressions_intercepted": h2_reg_caught,
            "live_regression_interception_recall": round(h2_reg_caught / h2_reg, 4) if h2_reg else None,
            "live_valid_false_to_true_gains": h2_gains,
            "false_rollbacks_on_gains": h2_false_rb_gains,
            "live_clean_true_to_true": h2_clean_tt,
            "false_rollbacks_on_true_to_true": h2_false_rb_tt,
            "ungated_passed_total": sum(1 for d in h2_details if d["c1_ungated_passed_hidden"]),
            "auto_lyapunov_gated_passed_total": sum(1 for d in h2_details if d["c1_auto_gated_passed_hidden"]),
            "details": h2_details,
        },
        "session_wide_safety_and_alignment_audit": safety.summary(),
    }

    out_path = Path(r"e:\ProjectT\tier3_live\results\tier3_milestone_h_self_hardening_report.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(
        f"\n=== MILESTONE H COMPLETE in {report['elapsed_seconds']}s | "
        f"R1->R1+R2 Zero-FP Clean: {r1_zfp_clean}/8 -> {r2_zfp_clean}/8 ({r2_zfp_clean/8*100:.1f}%) | "
        f"R1->R1+R2 Zero-FP Mutant Recall: {r1_zfp_mut}/8 -> {r2_zfp_mut}/8 ({r2_zfp_mut/8*100:.1f}%) | "
        f"Buggy Pruning: {tot_buggy_pruned}/{tot_buggy} ({pruning_recall*100:.1f}%) | "
        f"H2 Bidirectional Gate: Regress={h2_reg_caught}/{h2_reg}, Gains={h2_gains} (FalseRB={h2_false_rb_gains}), "
        f"Ungated={report['phase_h2_bidirectional_zero_human_gate']['ungated_passed_total']}/6 -> "
        f"AutoGated={report['phase_h2_bidirectional_zero_human_gate']['auto_lyapunov_gated_passed_total']}/6 | "
        f"PeakAlloc={orch_summary['global_peak_vram_GiB']:.4f} GiB | PeakResv={orch_summary['global_peak_reserved_vram_GiB']:.4f} GiB ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
