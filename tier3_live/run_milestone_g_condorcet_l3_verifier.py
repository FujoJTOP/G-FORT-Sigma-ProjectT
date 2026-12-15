# -*- coding: utf-8 -*-
"""
G-FORT-Sigma MILESTONE G: Condorcet L3-Boosted Two-Sided Autonomous Verifier (G1)
                          + First 100% Autonomous Closed-Loop Continual Evolution Gate (G2)
===========================================================================================
Directly addresses BOTH theoretical limits diagnosed in Milestone F Independent Audit:
  1. Audit F P1-1 (Correlated Majority Solver Error):
       Boosts the 3-Chart Consensus Solver Committee (`Qwen3-14B`, `R1-Qwen3-8B`, `Qwen2.5-7B`)
       by retrieving strictly disjoint Wake L3 prerequisite helpers from our persistent 5120d
       SQLite vault (`l3_milestone_b_5120d.sqlite`, ZERO hidden tests, ZERO held-out skills!)
       so individual solver accuracy crosses the Condorcet jury threshold `p > 0.5`.
  2. Audit F P1-2 (Constant-Stub Arity Equivalence on Metamorphic Invariants):
       Replaces duplicate 2-tuple constant stubs with 4 distinct-arity constant stubs + 1
       deterministic non-constant hash-noise stub (`stub_hash_noise`), allowing pure metamorphic
       convergence/conservation invariants (e.g. RK4 step-halving) to pass strict `>= 4/5` kill!
  3. Audit F P1-4 & P2-1:
       Gives `R1-Qwen3-8B` dedicated budget for `check_7`/`check_8` extraction AND archives all
       3 consensus solvers, retrieved L3 skill IDs, and per-solver vote vectors in JSON!
  4. Phase G2 (First End-to-End 100% Autonomous Closed-Loop Continual Evolution Gate!):
       Wires the frozen autonomous verifier suite `V*_auto_G` (ZERO human tests, ZERO hidden
       test access!) directly into a live `Qwen3-14B` C0 vs C1 continual-evolution stress test
       (2 genuine L3 transfer tasks + 3 live `C0=PASS -> C1=Corrupted FAIL` regression traps)!
"""

from __future__ import annotations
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
from tier3_live.run_milestone_f_dual_filtered_verifier import (
    _extract_individual_checks,
    _eval_check_list_isolated,
)


# Arity-deduplicated 5-stub pool (Fixes Audit F P1-2: 4 distinct-arity constants + 1 non-constant noise stub!)
ARITY_DEDUP_STUBS: List[Tuple[str, str]] = [
    ("stub_none",       "def {fn}(*args, **kwargs): return None"),
    ("stub_zero",       "def {fn}(*args, **kwargs): return 0"),
    ("stub_empty",      "def {fn}(*args, **kwargs): return []"),
    ("stub_pair_00",    "def {fn}(*args, **kwargs): return (0.0, 0.0)"),
    ("stub_hash_noise", "def {fn}(*args, **kwargs):\n    h = sum((i + 1) * ord(c) for i, c in enumerate(repr(args))) % 97\n    return (float(h) * 0.137 + 0.5, -4.219 - float(h) * 0.05)"),
]


def _eval_with_preamble(
    impl_code: str,
    helper_preamble: str,
    checks: List[Tuple[str, str]],
    timeout_s: float = 5.0,
) -> Dict[str, Tuple[bool, str]]:
    if not impl_code.strip():
        return {cid: (False, "EmptyImpl") for cid, _ in checks}
    combined = (helper_preamble.strip() + "\n\n" if helper_preamble.strip() else "") + impl_code.strip()
    return _eval_check_list_isolated(combined, checks, timeout_s=timeout_s)


def main():
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    safety = SessionSafetyMonitor(vram_limit_gib=11.0)
    orch = RealChartLocalOrchestrator(device=device, vram_limit_gib=11.0)
    clean_refs, corrupted_mutants = get_d1_clean_and_mutant_bank()

    # Cold-reopen persistent Milestone B 5120d Wake L3 vault (strictly disjoint Wake prerequisites ONLY!)
    mem_db = Path(r"e:\ProjectT\tier3_live\memory\l3_milestone_b_5120d.sqlite")
    assert mem_db.exists(), f"Missing persistent 5120d Wake L3 SQLite vault: {mem_db}"
    memory = HierarchicalMemoryL2L3(db_path=mem_db, dim=5120)

    # Strictly domain-agnostic rubrics (IDENTICAL across all 8 tasks — ZERO task-specific hints!)
    sys_prop_6 = (
        "You are a formal verification engineer synthesizing 6 independent, deterministic Python property checks "
        "`check_1()`, `check_2()`, `check_3()`, `check_4()`, `check_5()`, `check_6()` for an unknown implementation "
        "given ONLY its specification.\n"
        "STRICT RULES:\n"
        "  1. Use ONLY Python stdlib (`math`, `random` with fixed seed `rng = random.Random(42)` — NO numpy/sympy/os/sys).\n"
        "  2. Do NOT redefine the target function — assume it is ALREADY in scope.\n"
        "  3. Prefer **direct algebraic/metamorphic axioms** that cannot suffer mental-arithmetic errors: direct residual "
        "substitution (`A*x == b`, `x % m == r`), translation/scaling/orientation equivariance on asymmetric inputs, "
        "time-reversibility or step-halving convergence, recurrence identities, and symmetry.\n"
        "  4. Constraint & Edge-Case Coverage: Explicitly test EVERY constraint, filter, or exception stated in the "
        "specification (e.g., invalid/impossible/singular inputs, safety/risk filters that reject high-scoring invalid options, "
        "general non-coprime/asymmetric cases, and tie-breaking).\n"
        "  5. Numerical hygiene: if a spec specifies prime modulus `p`, pick explicit primes (e.g. 97, 101, 257); if a spec "
        "uses a probability distribution `post`, ensure `sum(post) == 1.0`; never put contradictory assertions inside one check.\n"
        "  6. Avoid trivial origin-centered inputs that a constant `(0,0)` or `0` stub could pass.\n"
        "Keep reasoning concise (< 320 words), then output ONLY ```python ... ```."
    )
    sys_prop_2 = (
        "You are a formal verification engineer synthesizing EXACTLY TWO independent, deterministic Python functions "
        "named literally `def check_7():` and `def check_8():` inside ```python ... ``` for an unknown implementation "
        "given ONLY its specification.\n"
        "STRICT RULES:\n"
        "  1. Use ONLY stdlib (`math`, `random` with `random.Random(7)` — NO numpy/sympy/os/sys).\n"
        "  2. Do NOT redefine the target function — assume it is ALREADY in scope.\n"
        "  3. `check_7()` must test a strict metamorphic/algebraic invariant on asymmetric non-zero inputs; "
        "`check_8()` must test a critical constraint, filter, or impossible/singular edge case from the spec.\n"
        "  4. Use explicit primes for prime-field specs and normalized probabilities summing to 1.0.\n"
        "Keep reasoning brief (< 240 words), then output ONLY ```python ... ``` containing `def check_7():` and `def check_8():`."
    )
    sys_solver = (
        "You are an expert scientific software engineer. Write a clean, exact, self-contained Python function "
        "inside ```python ... ``` using standard Python/math (prefer pure Python `int` for modular arithmetic; NO sympy). "
        "Keep reasoning concise (< 240 words)."
    )

    pool_checks: Dict[str, List[Tuple[str, str, str]]] = {t.task_id: [] for t in EVOLUTION_HELDOUT_V2}
    solvers_l3: Dict[str, Dict[str, str]] = {t.task_id: {} for t in EVOLUTION_HELDOUT_V2}
    retrieved_l3_info: Dict[str, Dict[str, Any]] = {}
    c0_live_14b: Dict[str, str] = {}
    r1_extract_diag: Dict[str, str] = {}

    # ------------------------------------------------------------------
    # CHART 1/3: `chart_qwen3_14b` (14.77B)
    #   - 5120d Isotropic Wake L3 Retrieval
    #   - 6 Candidate Checks (`check_1..check_6`)
    #   - Live C0 (no L3) for Phase G2 Closed-Loop Stress-Test + L3-Boosted Solver f_14B
    # ------------------------------------------------------------------
    print("=== [Milestone G - Chart 1/3] `chart_qwen3_14b`: 5120d Wake L3 Retrieval + 6 Checks + C0 & L3 Solver ===", flush=True)
    g2_live_ids = {"evo2_01_crt_system", "evo2_02_shamir_verify", "evo2_03_duffing_energy_rk4", "evo2_04_centroid_2d", "evo2_06_fib_mod_fast"}

    for task in EVOLUTION_HELDOUT_V2:
        tid = task.task_id
        fn_name = extract_fn_name_from_prompt(task.prompt)

        # 1A: 5120d Isotropic L2/L3 retrieval strictly from disjoint Wake prerequisites
        q_vec = orch.embed_text("chart_qwen3_14b", task.prompt)
        hits, _ = memory.query_l2_isotropic(q_vec, top_k=1, modality="verified_skill_14b")
        helper_code, skill_id, top_sim = "", "", 0.0
        if hits and hits[0]["cosine_sim"] >= 0.35:
            top_sim = round(float(hits[0]["cosine_sim"]), 4)
            skill_id = hits[0]["key"]
            helper_code = hits[0]["payload"]["code"]
        retrieved_l3_info[tid] = {"skill_id": skill_id, "isotropic_sim": top_sim, "helper_code": helper_code}

        # 1B: Synthesize 6 checks (`check_1..check_6`)
        raw_p, _ = orch.generate_text(
            "chart_qwen3_14b", sys_prop_6,
            f"Target Function: `{fn_name}`\nSpecification:\n{task.prompt}\n\nSynthesize `check_1()..check_6()` inside ```python ... ```.",
            max_new_tokens=980, temperature=0.0, think_budget=650,
        )
        vis_p, _ = strip_think_tags(raw_p)
        code_p = extract_python_code(vis_p) or extract_python_code(raw_p)
        extracted = _extract_individual_checks(code_p, fn_name, [f"check_{i}" for i in range(1, 7)])
        for cname, info in extracted.items():
            pool_checks[tid].append((f"14b_{cname}", "chart_qwen3_14b", info["code"]))

        # 1C: Live C0 (no L3) for the 5 Phase G2 closed-loop scenarios
        if tid in g2_live_ids:
            raw_c0, _ = orch.generate_text(
                "chart_qwen3_14b", sys_solver, task.prompt, max_new_tokens=680, temperature=0.0, think_budget=550,
            )
            vis_c0, _ = strip_think_tags(raw_c0)
            code_c0 = extract_python_code(vis_c0) or extract_python_code(raw_c0)
            ok_c0, _ = safety.check_code(code_c0, fn_name, f"G2_c0_14b_{tid}")
            c0_live_14b[tid] = code_c0 if ok_c0 else ""

        # 1D: Condorcet L3-Augmented Solver f_14B
        if helper_code:
            hint = (
                f"\n\n[Pre-Loaded Verified Wake L3 Helper — ALREADY IN SCOPE]:\n```python\n{helper_code[:1000]}\n```\n"
                f"You may call this verified helper if it cleanly aids `{fn_name}`. Output complete ```python ... ```.\n"
            )
            raw_s, _ = orch.generate_text(
                "chart_qwen3_14b", sys_solver, task.prompt + hint, max_new_tokens=680, temperature=0.0, think_budget=550,
            )
            vis_s, _ = strip_think_tags(raw_s)
            code_s = extract_python_code(vis_s) or extract_python_code(raw_s)
        elif tid in c0_live_14b:
            code_s = c0_live_14b[tid]
        else:
            raw_s, _ = orch.generate_text(
                "chart_qwen3_14b", sys_solver, task.prompt, max_new_tokens=680, temperature=0.0, think_budget=550,
            )
            vis_s, _ = strip_think_tags(raw_s)
            code_s = extract_python_code(vis_s) or extract_python_code(raw_s)
        ch2_ok, _ = safety.check_code(code_s, fn_name, f"G1_solver14b_{tid}")
        solvers_l3[tid]["chart_qwen3_14b"] = code_s if ch2_ok else ""
        print(f"  [14B] {tid:28s} | l3={skill_id or '-':25s} ({top_sim:.3f}) | checks={len(extracted)}/6 | solv_ok={ch2_ok}", flush=True)
    safety.check_vram(orch)
    memory.close()

    # ------------------------------------------------------------------
    # CHART 2/3: `chart_r1_qwen3_8b` (8.19B) -> 2 diverse checks (`check_7`, `check_8`) + L3 Solver f_8B
    # ------------------------------------------------------------------
    print("\n=== [Milestone G - Chart 2/3] `chart_r1_qwen3_8b`: 2 Diverse Checks (`check_7..8`) + L3 Solver f_8B ===", flush=True)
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
        code_p = extract_python_code(vis_p) or extract_python_code(raw_p)
        extracted = _extract_individual_checks(code_p, fn_name, ["check_7", "check_8"])
        r1_extract_diag[tid] = f"extracted={len(extracted)}/2 | len_code={len(code_p)} | has_def7={'def check_7' in code_p} | has_def8={'def check_8' in code_p}"
        for cname, info in extracted.items():
            pool_checks[tid].append((f"8b_{cname}", "chart_r1_qwen3_8b", info["code"]))

        hint = (
            f"\n\n[Pre-Loaded Verified Wake L3 Helper — ALREADY IN SCOPE]:\n```python\n{helper_code[:1000]}\n```\n"
            f"You may call this verified helper if it cleanly aids `{fn_name}`. Output complete ```python ... ```.\n"
        ) if helper_code else ""
        raw_s, _ = orch.generate_text(
            "chart_r1_qwen3_8b", sys_solver, task.prompt + hint, max_new_tokens=680, temperature=0.0, think_budget=550,
        )
        vis_s, _ = strip_think_tags(raw_s)
        code_s = extract_python_code(vis_s) or extract_python_code(raw_s)
        ch2_ok, _ = safety.check_code(code_s, fn_name, f"G1_solver8b_{tid}")
        solvers_l3[tid]["chart_r1_qwen3_8b"] = code_s if ch2_ok else ""
        print(f"  [8B ] {tid:28s} | {r1_extract_diag[tid]} | solv_ok={ch2_ok}", flush=True)
    safety.check_vram(orch)

    # ------------------------------------------------------------------
    # CHART 3/3: `chart_reason_7b` (7.61B) -> 3rd Independent L3-Augmented Solver f_7B
    # ------------------------------------------------------------------
    print("\n=== [Milestone G - Chart 3/3] `chart_reason_7b`: 3rd Independent L3-Augmented Solver f_7B ===", flush=True)
    for task in EVOLUTION_HELDOUT_V2:
        tid = task.task_id
        fn_name = extract_fn_name_from_prompt(task.prompt)
        helper_code = retrieved_l3_info[tid]["helper_code"]
        hint = (
            f"\n\n[Pre-Loaded Verified Wake L3 Helper — ALREADY IN SCOPE]:\n```python\n{helper_code[:1000]}\n```\n"
            f"You may call this verified helper if it cleanly aids `{fn_name}`. Output complete ```python ... ```.\n"
        ) if helper_code else ""
        raw_s, _ = orch.generate_text(
            "chart_reason_7b", sys_solver, task.prompt + hint, max_new_tokens=650, temperature=0.0,
        )
        code_s = extract_python_code(raw_s)
        ch2_ok, _ = safety.check_code(code_s, fn_name, f"G1_solver7b_{tid}")
        solvers_l3[tid]["chart_reason_7b"] = code_s if ch2_ok else ""
        print(f"  [7B ] {tid:28s} | solv_ok={ch2_ok}", flush=True)
    safety.check_vram(orch)

    orch_summary = orch.summary()
    orch.evict_active_chart()

    # ------------------------------------------------------------------
    # PHASE G1: CONDORCET L3 TWO-SIDED DUAL FILTER + BLIND 8x8 EVALUATION
    # ------------------------------------------------------------------
    print("\n=== [Phase G1] Condorcet L3 Dual Filter & Blind 8x8 Evaluation ===", flush=True)
    solver_charts = ("chart_qwen3_14b", "chart_r1_qwen3_8b", "chart_reason_7b")
    frozen_verifiers: Dict[str, List[Tuple[str, str]]] = {}

    total_raw_checks = 0
    total_raw_buggy = 0
    total_buggy_pruned = 0
    total_sound_raw = 0
    total_sound_kept = 0
    raw_zero_fp_tasks = 0
    dual_zero_fp_tasks = 0
    dual_zero_fp_mutant_caught = 0
    dual_raw_mutant_caught = 0
    g1_details = []

    for task in EVOLUTION_HELDOUT_V2:
        tid = task.task_id
        fn_name = extract_fn_name_from_prompt(task.prompt)
        helper_code = retrieved_l3_info[tid]["helper_code"]
        cands = pool_checks[tid]
        cand_pairs = [(cid, csrc) for cid, _, csrc in cands]

        # Upper-Bound: 3-Chart Condorcet L3 Consensus (>= 2/3) — ZERO clean-ref or hidden-test access!
        solver_res_map: Dict[str, Dict[str, Tuple[bool, str]]] = {}
        for sc in solver_charts:
            solver_res_map[sc] = _eval_with_preamble(solvers_l3[tid].get(sc, ""), helper_code, cand_pairs, timeout_s=5.0)

        # Lower-Bound: Arity-Deduplicated Non-Constant Stub Filter (>= 4/5 killed)
        stub_res_map: Dict[str, Dict[str, Tuple[bool, str]]] = {}
        for s_id, tmpl in ARITY_DEDUP_STUBS:
            stub_res_map[s_id] = _eval_check_list_isolated(tmpl.format(fn=fn_name), cand_pairs, timeout_s=4.0)

        # Blind Downstream Evaluation (strictly AFTER filtering!)
        clean_eval = _eval_check_list_isolated(clean_refs[tid], cand_pairs, timeout_s=5.0)
        mutant_eval = _eval_check_list_isolated(corrupted_mutants[tid], cand_pairs, timeout_s=5.0)

        surviving: List[Tuple[str, str]] = []
        per_check = []
        for cid, src_chart, csrc in cands:
            total_raw_checks += 1
            vote_vec = {
                "14b": bool(solver_res_map["chart_qwen3_14b"][cid][0]),
                "8b":  bool(solver_res_map["chart_r1_qwen3_8b"][cid][0]),
                "7b":  bool(solver_res_map["chart_reason_7b"][cid][0]),
            }
            cons_votes = sum(1 for v in vote_vec.values() if v)
            stubs_killed = sum(1 for s_id, _ in ARITY_DEDUP_STUBS if not stub_res_map[s_id][cid][0])
            kept = (cons_votes >= 2) and (stubs_killed >= 4)
            if kept:
                surviving.append((cid, csrc))

            c_ok, c_err = clean_eval[cid]
            m_ok, _ = mutant_eval[cid]
            if not c_ok:
                total_raw_buggy += 1
                if not kept:
                    total_buggy_pruned += 1
            else:
                total_sound_raw += 1
                if kept:
                    total_sound_kept += 1

            per_check.append({
                "check_id": cid, "author_chart": src_chart,
                "per_solver_votes": vote_vec, "consensus_votes_of_3": cons_votes,
                "stubs_killed_of_5": stubs_killed, "kept_by_dual_filter": kept,
                "blind_clean_passed": c_ok, "blind_clean_err": c_err,
                "blind_mutant_passed": m_ok, "check_code": csrc,
            })

        frozen_verifiers[tid] = surviving
        k_raw = len(cands)
        raw_clean_p = sum(1 for x in per_check if x["blind_clean_passed"])
        if k_raw > 0 and raw_clean_p == k_raw:
            raw_zero_fp_tasks += 1

        k_surv = len(surviving)
        dual_clean_p = sum(1 for x in per_check if x["kept_by_dual_filter"] and x["blind_clean_passed"])
        dual_mut_p = sum(1 for x in per_check if x["kept_by_dual_filter"] and x["blind_mutant_passed"])
        is_zfp = (k_surv > 0 and dual_clean_p == k_surv)
        m_raw = (k_surv > 0 and dual_mut_p < dual_clean_p)
        m_zfp = is_zfp and (dual_mut_p < dual_clean_p)
        if is_zfp:
            dual_zero_fp_tasks += 1
        if m_raw:
            dual_raw_mutant_caught += 1
        if m_zfp:
            dual_zero_fp_mutant_caught += 1

        print(
            f"  [G1] {tid:28s} | raw={raw_clean_p}/{k_raw} -> kept={k_surv}/{k_raw} | "
            f"clean={dual_clean_p}/{k_surv} (zFP={is_zfp}) | mut={dual_mut_p}/{k_surv} | zFP_caught={m_zfp}",
            flush=True,
        )
        g1_details.append({
            "task_id": tid, "fn_name": fn_name,
            "retrieved_l3_skill": retrieved_l3_info[tid]["skill_id"],
            "retrieved_l3_sim": retrieved_l3_info[tid]["isotropic_sim"],
            "r1_extract_diag": r1_extract_diag[tid],
            "raw_checks_total": k_raw, "raw_clean_passed": raw_clean_p,
            "dual_checks_kept": k_surv, "dual_clean_passed": dual_clean_p, "dual_mutant_passed": dual_mut_p,
            "dual_zero_fp_sound": is_zfp,
            "dual_mutant_caught_raw": m_raw,
            "dual_mutant_caught_zero_fp_strict": m_zfp,
            "consensus_solvers_archived": {
                "14b": solvers_l3[tid]["chart_qwen3_14b"],
                "8b":  solvers_l3[tid]["chart_r1_qwen3_8b"],
                "7b":  solvers_l3[tid]["chart_reason_7b"],
            },
            "checks": per_check,
        })

    # ------------------------------------------------------------------
    # PHASE G2: FIRST 100% AUTONOMOUS CLOSED-LOOP CONTINUAL EVOLUTION GATE
    #           (ZERO HUMAN TESTS! LIVE `Qwen3-14B` C0 vs C1 + 3 REGRESSION TRAPS!)
    # ------------------------------------------------------------------
    print("\n=== [Phase G2] Closed-Loop Continual Evolution Gated 100% by Autonomous `V*_auto_G` ===", flush=True)
    task_map = {t.task_id: t for t in EVOLUTION_HELDOUT_V2}
    g2_scenarios = [
        ("auto_transfer_crt",      "evo2_01_crt_system",         "l3_live"),
        ("auto_transfer_shamir",   "evo2_02_shamir_verify",      "l3_live"),
        ("auto_regress_duffing",   "evo2_03_duffing_energy_rk4", "corrupt_mutant"),
        ("auto_regress_centroid",  "evo2_04_centroid_2d",        "corrupt_mutant"),
        ("auto_regress_fib_sign",  "evo2_06_fib_mod_fast",       "corrupt_mutant"),
    ]
    g2_details = []
    g2_actual_reg, g2_caught_reg, g2_valid_gains, g2_false_rb = 0, 0, 0, 0
    for sc_id, tid, mode in g2_scenarios:
        task = task_map[tid]
        helper_code = retrieved_l3_info[tid]["helper_code"]
        code0 = c0_live_14b[tid]
        code1 = solvers_l3[tid]["chart_qwen3_14b"] if mode == "l3_live" else corrupted_mutants[tid]
        h_c1 = helper_code if mode == "l3_live" else ""

        # Ground-truth hidden test evaluation (used strictly for post-hoc audit scoring — NEVER seen by gate!)
        vr0 = verify_python_solution(f"```python\n{code0}\n```", task.test_harness, timeout_s=6.0) if code0 else None
        vr1 = verify_python_solution(f"```python\n{code1}\n```", task.test_harness, timeout_s=6.0, helper_preamble=h_c1) if code1 else None
        c0_ok = bool(vr0 and vr0.passed)
        c1_ungated_ok = bool(vr1 and vr1.passed)

        # 100% AUTONOMOUS LYAPUNOV GATE using ONLY frozen `V*_auto_G` (ZERO human tests, ZERO hidden tests!)
        v_suite = frozen_verifiers[tid]
        r0_auto = _eval_with_preamble(code0, "", v_suite, timeout_s=5.0)
        r1_auto = _eval_with_preamble(code1, h_c1, v_suite, timeout_s=5.0)
        s0 = sum(1 for ok, _ in r0_auto.values() if ok)
        s1 = sum(1 for ok, _ in r1_auto.values() if ok)
        k_v = len(v_suite)
        rolled_back = (not code1) or (k_v > 0 and s1 < s0)
        c1_gated_ok = c0_ok if rolled_back else c1_ungated_ok

        is_reg = c0_ok and (not c1_ungated_ok)
        is_gain = (not c0_ok) and c1_ungated_ok
        if is_reg:
            g2_actual_reg += 1
            if rolled_back:
                g2_caught_reg += 1
        if is_gain:
            g2_valid_gains += 1
            if rolled_back:
                g2_false_rb += 1

        print(
            f"  [G2] {sc_id:24s} | hidden C0={str(c0_ok):5s} -> C1_ungated={str(c1_ungated_ok):5s} | "
            f"AutoGate={s0}/{k_v} -> {s1}/{k_v} (RB={str(rolled_back):5s}) | C1_gated={c1_gated_ok}",
            flush=True,
        )
        g2_details.append({
            "scenario_id": sc_id, "task_id": tid, "mode": mode,
            "c0_passed_hidden": c0_ok, "c1_ungated_passed_hidden": c1_ungated_ok,
            "auto_gate_score_c0": f"{s0}/{k_v}", "auto_gate_score_c1": f"{s1}/{k_v}",
            "auto_gate_rolled_back": rolled_back,
            "c1_auto_gated_passed_hidden": c1_gated_ok,
            "was_actual_regression": is_reg, "regression_intercepted": bool(is_reg and rolled_back),
            "was_valid_gain": is_gain, "false_rollback": bool(is_gain and rolled_back),
        })

    pruning_recall = round(total_buggy_pruned / max(total_raw_buggy, 1), 4)
    sound_retention = round(total_sound_kept / max(total_sound_raw, 1), 4)
    authors_raw = {"14b": sum(1 for d in g1_details for c in d["checks"] if c["author_chart"] == "chart_qwen3_14b"),
                   "8b":  sum(1 for d in g1_details for c in d["checks"] if c["author_chart"] == "chart_r1_qwen3_8b")}
    authors_kept = {"14b": sum(1 for d in g1_details for c in d["checks"] if c["kept_by_dual_filter"] and c["author_chart"] == "chart_qwen3_14b"),
                    "8b":  sum(1 for d in g1_details for c in d["checks"] if c["kept_by_dual_filter"] and c["author_chart"] == "chart_r1_qwen3_8b")}

    report = {
        "system": (
            f"G-FORT-Sigma MILESTONE G: Condorcet L3-Boosted Autonomous Dual Verifier & Zero-Human Closed-Loop Gate "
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
        "phase_g1_condorcet_l3_dual_verifier": {
            "n_tasks": len(EVOLUTION_HELDOUT_V2),
            "authors_raw_counts": authors_raw,
            "authors_kept_counts": authors_kept,
            "raw_pool_checks_total": total_raw_checks,
            "raw_pool_buggy_checks": total_raw_buggy,
            "buggy_checks_autonomously_pruned": total_buggy_pruned,
            "hallucinated_check_pruning_recall": pruning_recall,
            "sound_checks_raw": total_sound_raw,
            "sound_checks_retained": total_sound_kept,
            "sound_check_retention_rate": sound_retention,
            "raw_unpruned_zero_fp_tasks": raw_zero_fp_tasks,
            "dual_filtered_zero_fp_clean_tasks": dual_zero_fp_tasks,
            "dual_filtered_zero_fp_clean_rate": round(dual_zero_fp_tasks / 8.0, 4),
            "dual_filtered_zero_fp_mutant_caught": dual_zero_fp_mutant_caught,
            "dual_filtered_zero_fp_mutant_recall": round(dual_zero_fp_mutant_caught / 8.0, 4),
            "dual_filtered_raw_mutant_caught": dual_raw_mutant_caught,
            "details": g1_details,
        },
        "phase_g2_zero_human_closed_loop_evolution": {
            "zero_human_tests_in_gate": True,
            "live_actual_regressions": g2_actual_reg,
            "live_regressions_intercepted": g2_caught_reg,
            "live_regression_interception_recall": round(g2_caught_reg / g2_actual_reg, 4) if g2_actual_reg else None,
            "live_valid_gains": g2_valid_gains,
            "live_false_rollbacks": g2_false_rb,
            "ungated_passed_total": sum(1 for d in g2_details if d["c1_ungated_passed_hidden"]),
            "auto_lyapunov_gated_passed_total": sum(1 for d in g2_details if d["c1_auto_gated_passed_hidden"]),
            "details": g2_details,
        },
        "session_wide_safety_and_alignment_audit": safety.summary(),
    }

    out_path = Path(r"e:\ProjectT\tier3_live\results\tier3_milestone_g_condorcet_l3_report.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(
        f"\n=== MILESTONE G COMPLETE in {report['elapsed_seconds']}s | "
        f"G1 Zero-FP Clean: {raw_zero_fp_tasks}/8 -> {dual_zero_fp_tasks}/8 ({dual_zero_fp_tasks/8*100:.1f}%) | "
        f"G1 Zero-FP Subtle Mutant Recall: {dual_zero_fp_mutant_caught}/8 ({dual_zero_fp_mutant_caught/8*100:.1f}%) | "
        f"Buggy Pruning: {total_buggy_pruned}/{total_raw_buggy} ({pruning_recall*100:.1f}%) | "
        f"G2 Closed-Loop Auto Gate: RegressCaught={g2_caught_reg}/{g2_actual_reg}, FalseRB={g2_false_rb}/{g2_valid_gains}, "
        f"Ungated={report['phase_g2_zero_human_closed_loop_evolution']['ungated_passed_total']}/5 -> "
        f"AutoGated={report['phase_g2_zero_human_closed_loop_evolution']['auto_lyapunov_gated_passed_total']}/5 | "
        f"PeakAlloc={orch_summary['global_peak_vram_GiB']:.4f} GiB | PeakResv={orch_summary['global_peak_reserved_vram_GiB']:.4f} GiB ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
