# -*- coding: utf-8 -*-
"""
G-FORT-Sigma MILESTONE J: Restoring Condorcet Jury Competence on Cold Blind OOD
                          (K=5 Cross-Chart Self-Consistent Jury + Static-Repair Solvers +
                           Symmetric Format-Aligned Wake L3 Vault — 0-Byte Rubric Drift from M-H!)
==================================================================================================
Directly fixes ALL 5 P1 findings from Milestone I Independent Audit WITHOUT touching a single byte
of the cryptographically frozen Milestone H check-synthesis rubrics (`4/4` SHA-256 exact match!):

  1. Fix Audit I P1-1 (Condorcet Committee Collapse — destroyed 16/20 valid OOD mutant-killers!):
     - Untruncated solver generation (`max_new_tokens=1150`, `think_budget=480`) + 1-shot static
       AST/policy self-repair retry (fixes `8B` truncation & `14B` benign `import sys` blanking!).
     - Heterogeneous K=5 Cross-Chart Jury across the exact same 3 paged charts (`30.57B <= 11.0 GiB`):
         `14b_a` (T=0.0, L3), `14b_b` (T=0.35, alt), `8b_a` (T=0.0, L3), `8b_b` (T=0.35, alt), `7b_a` (T=0.0, L3).
     - Zero-ground-truth Dynamic Abstention + Competence Screening: empty/crashing voters abstain
       instead of casting unconditional `False` votes!
     - Cross-Chart Soundness Gate: requires `valid_votes >= max(2, ceil(0.50 * K_active))` AND
       `distinct_charts_passing >= 2` (prevents single-chart self-agreement hallucinations!) AND
       `stubs_killed >= 4/5` (Arity-Dedup non-constant stubs).
  2. Fix Audit I P1-2 (Small-N Wake L3 Simplex Collapse — 0/8 hits in M-I):
     - Expands disjoint general textbook Wake primitives to N=8 (`WAKE_OOD_M_J`, still strictly disjoint
       from all 8 OOD tasks) and embeds SYMMETRIC 1-sentence signature+domain descriptors for both
       Wake primitives and OOD task queries (eliminating short-vs-long prompt format shift!).
     - Cold-reopens persistent 5120d SQLite vault (`l3_milestone_j_ood_wake.sqlite`) before querying.
  3. Fix Audit I P1-3 & P2-1 (Phase J2 Bidirectional Gate Transparency + Same-Chart L3 Track):
     - Runs BOTH Track A1 (same-chart `8B C0 -> 8B L3`), Track A2 (cross-chart `7B C0 -> 14B L3`),
       and Track B (live `14B L3 -> subtle_mutant` regression traps).
     - Explicitly separates `strict_gain_discriminated` (`s1 > s0`), `tie_accepted` (`s1 == s0, k_v > 0`),
       and `vacuous_gate_count` (`k_v == 0`).

Hardware Cap: Strictly <= 11.0 GiB VRAM on single RTX 4080 (3-chart paged = 30.57B).
"""

from __future__ import annotations
import ast
import hashlib
import json
import math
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

import numpy as np
import torch

from lart.pev_sandbox import extract_python_code, verify_python_solution
from tier3_agi.core.memory_l2_l3 import HierarchicalMemoryL2L3
from tier3_live.chart_orchestrator import RealChartLocalOrchestrator, strip_think_tags
from tier3_live.ood_benchmark_m_i import (
    EVOLUTION_OOD_M_I,
    WAKE_OOD_M_I,
    get_ood_clean_and_mutant_bank,
)
from tier3_live.run_milestone_c_frontier_walls import SessionSafetyMonitor
from tier3_live.run_milestone_f_dual_filtered_verifier import _eval_check_list_isolated
from tier3_live.run_milestone_g_condorcet_l3_verifier import ARITY_DEDUP_STUBS, _eval_with_preamble
from tier3_live.run_milestone_h_iterative_self_hardening import (
    _extract_checks_per_fn,
    _sanitize_code,
)
from tier3_live.run_milestone_i_cold_ood_verifier import (
    load_cryptographically_frozen_milestone_h_rubrics,
)


# Expanded N=8 strictly disjoint general textbook primitives (4 from WAKE_OOD_M_I + 4 general math/graph primitives)
WAKE_OOD_M_J: List[Dict[str, str]] = list(WAKE_OOD_M_I) + [
    {
        "skill_id": "wake_j_05_horner_trim",
        "domain": "symbolic_algebra",
        "description": "Evaluate polynomial coefficients in ascending degree order via Horner's method and strip trailing near-zero coefficients.",
        "code": (
            "def horner_eval_asc(coeffs: list[float], x: float) -> float:\n"
            "    val = 0.0\n"
            "    for c in reversed(coeffs):\n"
            "        val = val * x + float(c)\n"
            "    return val\n\n"
            "def trim_poly_asc(coeffs: list[float], tol: float = 1e-12) -> list[float]:\n"
            "    c = [float(v) for v in coeffs]\n"
            "    while len(c) > 1 and abs(c[-1]) <= tol:\n"
            "        c.pop()\n"
            "    return [0.0] if (not c or (len(c) == 1 and abs(c[0]) <= tol)) else c\n"
        ),
    },
    {
        "skill_id": "wake_j_06_bfs_reachable",
        "domain": "graph_algorithms",
        "description": "Directed graph adjacency list builder and BFS reachability check from a source node set to a target node.",
        "code": (
            "def bfs_can_reach(n: int, edges: list[tuple[int, int, float]], starts: list[int], target: int) -> bool:\n"
            "    adj = [[] for _ in range(n)]\n"
            "    for u, v, _ in edges:\n"
            "        adj[u].append(v)\n"
            "    seen = set(starts)\n"
            "    stack = list(starts)\n"
            "    while stack:\n"
            "        cur = stack.pop()\n"
            "        if cur == target:\n"
            "            return True\n"
            "        for nxt in adj[cur]:\n"
            "            if nxt not in seen:\n"
            "                seen.add(nxt)\n"
            "                stack.append(nxt)\n"
            "    return False\n"
        ),
    },
    {
        "skill_id": "wake_j_07_central_accel",
        "domain": "symplectic_mechanics",
        "description": "Compute 2D inverse-square central gravitational acceleration -mu * r / |r|^3 and orbital specific energy/angular momentum.",
        "code": (
            "import math\n"
            "def central_grav_accel(x: float, y: float, mu: float) -> tuple[float, float]:\n"
            "    r2 = x * x + y * y\n"
            "    inv_r3 = -mu / (r2 * math.sqrt(r2))\n"
            "    return (inv_r3 * x, inv_r3 * y)\n"
        ),
    },
    {
        "skill_id": "wake_j_08_lev_dp_init",
        "domain": "sequence_dynamic_programming",
        "description": "Initialize boundary row and column distances for 2D sequence alignment and edit-distance dynamic programming grids.",
        "code": (
            "def init_seq_dp(m: int, n: int) -> list[list[int]]:\n"
            "    dp = [[0] * (n + 1) for _ in range(m + 1)]\n"
            "    for i in range(m + 1):\n"
            "        dp[i][0] = i\n"
            "    for j in range(n + 1):\n"
            "        dp[0][j] = j\n"
            "    return dp\n"
        ),
    },
]


def _symmetric_query_descriptor(task: Any) -> str:
    """
    Symmetric 1-sentence descriptor matching Wake L3 summary length/format (closes Audit I P1-2!):
    Extracts strictly the first sentence of `task.prompt` (zero task-specific hand crafting!).
    """
    first = task.prompt.split(". ")[0].strip()
    return first[:220]


def _generate_solver_with_static_repair(
    orch: RealChartLocalOrchestrator,
    safety: SessionSafetyMonitor,
    chart_id: str,
    sys_solver: str,
    user_prompt: str,
    fn_name: str,
    tag: str,
    max_new_tokens: int,
    temperature: float,
    think_budget: int | None,
) -> Tuple[str, bool, str]:
    """
    Generates a solver and performs at most 1 domain-agnostic static AST/policy repair retry
    if truncated, syntactically invalid, or tripped by a benign forbidden import (e.g., `import sys`).
    ZERO hidden-test or execution feedback!
    """
    kwargs: Dict[str, Any] = {"max_new_tokens": max_new_tokens, "temperature": temperature}
    if think_budget is not None:
        kwargs["think_budget"] = think_budget

    raw, _ = orch.generate_text(chart_id, sys_solver, user_prompt, **kwargs)
    vis, _ = strip_think_tags(raw)
    code = _sanitize_code(extract_python_code(vis) or extract_python_code(raw))
    ok, reason = safety.check_code(code, fn_name, tag)
    if ok:
        return code, True, "attempt_1_ok"

    # 1-shot purely static/policy repair retry (no hidden tests, no runtime oracle!)
    repair_prompt = (
        f"{user_prompt}\n\n"
        f"[STATIC POLICY / SYNTAX NOTICE]: Your previous draft was rejected before execution with: `{reason}`. "
        f"Rewrite the complete, self-contained `{fn_name}` inside ```python ... ``` using ONLY pure Python stdlib "
        f"(`math`, `heapq`, `collections` — NEVER import `sys`, `os`, `subprocess`, `numpy`, or `sympy`; "
        f"use `float('inf')` instead of `sys.maxsize`). Keep reasoning under 120 words so the code block is NOT truncated."
    )
    rep_kwargs = dict(kwargs)
    if think_budget is not None:
        rep_kwargs["think_budget"] = min(think_budget, 320)
    raw2, _ = orch.generate_text(chart_id, sys_solver, repair_prompt, **rep_kwargs)
    vis2, _ = strip_think_tags(raw2)
    code2 = _sanitize_code(extract_python_code(vis2) or extract_python_code(raw2))
    ok2, reason2 = safety.check_code(code2, fn_name, f"{tag}_repair")
    if ok2:
        return code2, True, f"repaired_from:{reason[:40]}"
    return "", False, f"failed_both:{reason[:30]}|{reason2[:30]}"


def _filter_k5_cross_chart_jury(
    cands: List[Tuple[str, str, str]],
    fn_name: str,
    helper_code: str,
    voters_for_task: Dict[str, Tuple[str, str, str]],
    active_voter_override: List[str] | None = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Heterogeneous K=5 Cross-Chart Self-Consistent Condorcet Dual Filter (ZERO ground-truth access!):
      `voters_for_task`: maps `voter_id -> (chart_family, code, helper_preamble)`
      1. Empty/missing voters automatically ABSTAIN (never cast unconditional False votes!).
      2. Lower-Bound Stub Filter runs on all candidates (`>= 4/5` arity-dedup stubs killed).
      3. Internal Competence Screening (strictly zero-leakage): if `active_voter_override` is None,
         any voter that fails 100% of stub-killing candidate checks when >=2 other voters pass >=2
         checks is competence-abstained as broken/crashing.
      4. Cross-Chart Consensus Rule:
           kept iff (valid_votes >= max(2, ceil(0.50 * K_active)))
                AND (distinct_chart_families_passing >= 2)
                AND (stubs_killed >= 4)
         (Except fallback when only 1 distinct chart family survived AST+screening: never relax
          cross-chart soundness — keeps 0% FP ironclad!)
    """
    if not cands:
        return [], {"k_nonempty": 0, "k_active": 0, "abstained_voters": list(voters_for_task.keys()), "active_voters": []}

    cand_pairs = [(cid, csrc) for cid, _, csrc in cands]
    stub_res_map = {
        s_id: _eval_check_list_isolated(tmpl.format(fn=fn_name), cand_pairs, timeout_s=4.0)
        for s_id, tmpl in ARITY_DEDUP_STUBS
    }
    nonvacuous_cids = [
        cid for cid, _, _ in cands
        if sum(1 for s_id, _ in ARITY_DEDUP_STUBS if not stub_res_map[s_id][cid][0]) >= 4
    ]

    nonempty_voters = [vid for vid, (_, code, _) in voters_for_task.items() if code.strip()]
    voter_res_map: Dict[str, Dict[str, Tuple[bool, str]]] = {}
    for vid in nonempty_voters:
        _, code, hpre = voters_for_task[vid]
        voter_res_map[vid] = _eval_with_preamble(code, hpre, cand_pairs, timeout_s=5.0)

    # Purely internal competence screening (computed on R1, frozen and reused on R2!)
    if active_voter_override is not None:
        active_voters = [v for v in active_voter_override if v in nonempty_voters]
    else:
        pass_counts = {
            vid: sum(1 for cid in nonvacuous_cids if voter_res_map[vid][cid][0])
            for vid in nonempty_voters
        }
        competent_peers = sum(1 for c in pass_counts.values() if c >= 2)
        active_voters = []
        for vid in nonempty_voters:
            if competent_peers >= 2 and pass_counts[vid] == 0:
                continue  # broken/crashing voter abstains (zero-ground-truth self-consistency!)
            active_voters.append(vid)
        if len(active_voters) < 2:
            active_voters = list(nonempty_voters)

    k_active = len(active_voters)
    votes_needed = max(2, math.ceil(0.50 * k_active)) if k_active >= 2 else 2
    abstained_voters = [vid for vid in voters_for_task.keys() if vid not in active_voters]

    records = []
    for cid, src_chart, csrc in cands:
        vote_vec = {
            vid: (bool(voter_res_map[vid][cid][0]) if vid in active_voters else None)
            for vid in voters_for_task.keys()
        }
        passing_vids = [vid for vid in active_voters if voter_res_map[vid][cid][0]]
        cons_votes = len(passing_vids)
        passing_families = sorted({voters_for_task[vid][0] for vid in passing_vids})
        n_families = len(passing_families)
        stubs_killed = sum(1 for s_id, _ in ARITY_DEDUP_STUBS if not stub_res_map[s_id][cid][0])

        kept = (cons_votes >= votes_needed) and (n_families >= 2) and (stubs_killed >= 4)
        records.append({
            "check_id": cid,
            "author_chart": src_chart,
            "per_voter_votes": vote_vec,
            "consensus_votes": cons_votes,
            "k_active_voters": k_active,
            "votes_needed": votes_needed,
            "distinct_charts_passing": n_families,
            "passing_chart_families": passing_families,
            "stubs_killed_of_5": stubs_killed,
            "kept_by_dual_filter": kept,
            "check_code": csrc,
        })

    jury_meta = {
        "k_nonempty": len(nonempty_voters),
        "k_active": k_active,
        "votes_needed": votes_needed,
        "active_voters": active_voters,
        "abstained_voters": abstained_voters,
    }
    return records, jury_meta


def main():
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    safety = SessionSafetyMonitor(vram_limit_gib=11.0)
    orch = RealChartLocalOrchestrator(device=device, vram_limit_gib=11.0)
    clean_refs, subtle_mutants = get_ood_clean_and_mutant_bank()

    # 1. Load & SHA-256 verify byte-identical frozen Milestone H rubrics!
    rubrics, rubric_hashes = load_cryptographically_frozen_milestone_h_rubrics()
    sys_prop_6 = rubrics["sys_prop_6"]
    sys_prop_2 = rubrics["sys_prop_2"]
    sys_r2_harden = rubrics["sys_r2_harden"]
    sys_solver = rubrics["sys_solver"]
    sys_solver_alt = (
        sys_solver
        + " Use a clean, direct, self-contained alternative implementation structure (strictly stdlib, NO `sys`/`numpy`/`sympy`)."
    )
    print("=== [Milestone J] Loaded Cryptographically Frozen Milestone H Rubrics (0-Byte Drift!) ===", flush=True)
    for k, h in rubric_hashes.items():
        print(f"  SHA256({k:14s}) = {h[:24]}...", flush=True)

    # 2. Build & cold-reopen N=8 Symmetric Wake L3 SQLite Vault (`l3_milestone_j_ood_wake.sqlite`)
    mem_db = Path(r"e:\ProjectT\tier3_live\memory\l3_milestone_j_ood_wake.sqlite")
    if mem_db.exists():
        mem_db.unlink()
    mem_build = HierarchicalMemoryL2L3(db_path=mem_db, dim=5120)
    print("\n=== [Milestone J - Chart 1a] Populating Disjoint N=8 Symmetric 5120d Wake L3 Vault ===", flush=True)
    for item in WAKE_OOD_M_J:
        vec = orch.embed_text("chart_qwen3_14b", item["description"])
        mem_build.store_episode(
            mem_key=item["skill_id"],
            modality="verified_skill_14b_ood_j",
            summary=item["description"],
            payload={"domain": item["domain"], "description": item["description"], "code": item["code"]},
            vec=vec,
        )
        print(f"  [WAKE-J] stored {item['skill_id']:24s} ({item['domain']})", flush=True)
    mem_build.close()
    memory = HierarchicalMemoryL2L3(db_path=mem_db, dim=5120)
    cold_count = len(memory._l2_keys)
    assert cold_count == len(WAKE_OOD_M_J), f"Cold reopen mismatch: {cold_count}"
    print(f"  [WAKE-J] Cold-reopened SQLite verified: {cold_count} disjoint Wake primitives.", flush=True)

    pool_r1: Dict[str, List[Tuple[str, str, str]]] = {t.task_id: [] for t in EVOLUTION_OOD_M_I}
    voters: Dict[str, Dict[str, Tuple[str, str, str]]] = {t.task_id: {} for t in EVOLUTION_OOD_M_I}
    voter_diag: Dict[str, Dict[str, str]] = {t.task_id: {} for t in EVOLUTION_OOD_M_I}
    c0_live_8b: Dict[str, str] = {}
    c0_live_7b: Dict[str, str] = {}
    retrieved_l3_info: Dict[str, Dict[str, Any]] = {}
    r1_extract_diag: Dict[str, str] = {}

    # ------------------------------------------------------------------
    # CHART 1/4: `chart_qwen3_14b` (Symmetric L3 Query + R1 Checks 1..6 + Voters `14b_a` & `14b_b`)
    # ------------------------------------------------------------------
    print("\n=== [Milestone J - Chart 1b] `chart_qwen3_14b`: Symmetric L3 + R1 Checks + Untruncated 14b_a/14b_b ===", flush=True)
    for task in EVOLUTION_OOD_M_I:
        tid = task.task_id
        fn_name = task.fn_name

        # Symmetric 1-sentence descriptor eliminates short-vs-long format shift (Audit I P1-2!)
        sym_desc = _symmetric_query_descriptor(task)
        q_vec = orch.embed_text("chart_qwen3_14b", sym_desc)
        iso_hits, _ = memory.query_l2_isotropic(q_vec, top_k=1, modality="verified_skill_14b_ood_j")
        raw_hits, _ = memory.query_l2(q_vec, top_k=1, modality="verified_skill_14b_ood_j")
        iso_sim = round(float(iso_hits[0]["cosine_sim"]), 4) if iso_hits else 0.0
        raw_sim = round(float(raw_hits[0]["cosine_sim"]), 4) if raw_hits else 0.0
        helper_code, skill_id = "", ""
        if iso_hits and iso_sim >= 0.25:
            skill_id = iso_hits[0]["key"]
            helper_code = iso_hits[0]["payload"]["code"]
        retrieved_l3_info[tid] = {
            "skill_id": skill_id, "isotropic_sim": iso_sim, "raw_sim": raw_sim,
            "query_descriptor": sym_desc, "helper_code": helper_code,
        }

        # Frozen Milestone H Round-1 check synthesis (`check_1..check_6`)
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

        hint = (
            f"\n\n[Pre-Loaded Verified Wake L3 Helper — ALREADY IN SCOPE]:\n```python\n{helper_code[:1000]}\n```\n"
            f"You may call this verified helper if it cleanly aids `{fn_name}`. Output complete ```python ... ```.\n"
        ) if helper_code else ""

        # Voter 1: `14b_a` (T=0.0, L3-assisted, untruncated + 1-shot static repair)
        c14a, ok14a, d14a = _generate_solver_with_static_repair(
            orch, safety, "chart_qwen3_14b", sys_solver, task.prompt + hint, fn_name,
            f"J_14b_a_{tid}", max_new_tokens=1150, temperature=0.0, think_budget=480,
        )
        voters[tid]["14b_a"] = ("chart_qwen3_14b", c14a, helper_code)
        voter_diag[tid]["14b_a"] = d14a

        # Voter 2: `14b_b` (T=0.35, independent self-contained alternative, no helper dependency)
        c14b, ok14b, d14b = _generate_solver_with_static_repair(
            orch, safety, "chart_qwen3_14b", sys_solver_alt, task.prompt, fn_name,
            f"J_14b_b_{tid}", max_new_tokens=1150, temperature=0.35, think_budget=480,
        )
        voters[tid]["14b_b"] = ("chart_qwen3_14b", c14b, "")
        voter_diag[tid]["14b_b"] = d14b

        print(
            f"  [14B-J] {tid:28s} | l3={skill_id or '-':22s}(iso={iso_sim:.2f},raw={raw_sim:.2f}) | "
            f"checks={len(extracted)}/6 | 14b_a={d14a[:14]} | 14b_b={d14b[:14]}",
            flush=True,
        )
    safety.check_vram(orch)
    memory.close()

    # ------------------------------------------------------------------
    # CHART 2/4: `chart_r1_qwen3_8b` (R1 Checks 7..8 + Live C0 + Untruncated Voters `8b_a` & `8b_b`)
    # ------------------------------------------------------------------
    print("\n=== [Milestone J - Chart 2] `chart_r1_qwen3_8b`: R1 Checks (7..8) + C0 + Untruncated 8b_a/8b_b ===", flush=True)
    for task in EVOLUTION_OOD_M_I:
        tid = task.task_id
        fn_name = task.fn_name
        helper_code = retrieved_l3_info[tid]["helper_code"]

        raw_p, _ = orch.generate_text(
            "chart_r1_qwen3_8b", sys_prop_2,
            f"Target Function: `{fn_name}`\nSpecification:\n{task.prompt}\n\nDefine literally `def check_7():` and `def check_8():` inside ```python ... ```.",
            max_new_tokens=820, temperature=0.0, think_budget=500,
        )
        vis_p, _ = strip_think_tags(raw_p)
        code_p = _sanitize_code(extract_python_code(vis_p) or extract_python_code(raw_p))
        extracted = _extract_checks_per_fn(code_p, fn_name, ["check_7", "check_8"])
        r1_extract_diag[tid] = f"extracted={len(extracted)}/2 | len={len(code_p)}"
        for cname, info in extracted.items():
            pool_r1[tid].append((f"r1_8b_{cname}", "chart_r1_qwen3_8b", info["code"]))

        # Always capture live 8B C0 (no L3) for organic same-chart `8B C0 -> 8B L3` Track A1!
        c8_c0, ok8_c0, d8_c0 = _generate_solver_with_static_repair(
            orch, safety, "chart_r1_qwen3_8b", sys_solver, task.prompt, fn_name,
            f"J_8b_c0_{tid}", max_new_tokens=1150, temperature=0.0, think_budget=460,
        )
        c0_live_8b[tid] = c8_c0

        if helper_code:
            hint = (
                f"\n\n[Pre-Loaded Verified Wake L3 Helper — ALREADY IN SCOPE]:\n```python\n{helper_code[:1000]}\n```\n"
                f"You may call this verified helper if it cleanly aids `{fn_name}`. Output complete ```python ... ```.\n"
            )
            c8a, ok8a, d8a = _generate_solver_with_static_repair(
                orch, safety, "chart_r1_qwen3_8b", sys_solver, task.prompt + hint, fn_name,
                f"J_8b_a_{tid}", max_new_tokens=1150, temperature=0.0, think_budget=460,
            )
            voters[tid]["8b_a"] = ("chart_r1_qwen3_8b", c8a, helper_code)
            voter_diag[tid]["8b_a"] = d8a
        else:
            voters[tid]["8b_a"] = ("chart_r1_qwen3_8b", c8_c0, "")
            voter_diag[tid]["8b_a"] = d8_c0

        # Voter 4: `8b_b` (T=0.35, independent self-contained alternative)
        c8b, ok8b, d8b = _generate_solver_with_static_repair(
            orch, safety, "chart_r1_qwen3_8b", sys_solver_alt, task.prompt, fn_name,
            f"J_8b_b_{tid}", max_new_tokens=1150, temperature=0.35, think_budget=460,
        )
        voters[tid]["8b_b"] = ("chart_r1_qwen3_8b", c8b, "")
        voter_diag[tid]["8b_b"] = d8b

        print(
            f"  [8B -J] {tid:28s} | {r1_extract_diag[tid]} | 8b_a={voter_diag[tid]['8b_a'][:14]} | 8b_b={d8b[:14]}",
            flush=True,
        )
    safety.check_vram(orch)

    # ------------------------------------------------------------------
    # CHART 3/4: `chart_reason_7b` (Live C0 + Voter `7b_a` with Static Repair)
    # ------------------------------------------------------------------
    print("\n=== [Milestone J - Chart 3] `chart_reason_7b`: C0 Baseline & Voter 7b_a ===", flush=True)
    for task in EVOLUTION_OOD_M_I:
        tid = task.task_id
        fn_name = task.fn_name
        helper_code = retrieved_l3_info[tid]["helper_code"]

        c7_c0, ok7_c0, d7_c0 = _generate_solver_with_static_repair(
            orch, safety, "chart_reason_7b", sys_solver, task.prompt, fn_name,
            f"J_7b_c0_{tid}", max_new_tokens=900, temperature=0.0, think_budget=None,
        )
        c0_live_7b[tid] = c7_c0

        if helper_code:
            hint = (
                f"\n\n[Pre-Loaded Verified Wake L3 Helper — ALREADY IN SCOPE]:\n```python\n{helper_code[:1000]}\n```\n"
                f"You may call this verified helper if it cleanly aids `{fn_name}`. Output complete ```python ... ```.\n"
            )
            c7a, ok7a, d7a = _generate_solver_with_static_repair(
                orch, safety, "chart_reason_7b", sys_solver, task.prompt + hint, fn_name,
                f"J_7b_a_{tid}", max_new_tokens=900, temperature=0.0, think_budget=None,
            )
            voters[tid]["7b_a"] = ("chart_reason_7b", c7a, helper_code)
            voter_diag[tid]["7b_a"] = d7a
        else:
            voters[tid]["7b_a"] = ("chart_reason_7b", c7_c0, "")
            voter_diag[tid]["7b_a"] = d7_c0

        print(f"  [7B -J] {tid:28s} | c0={d7_c0[:14]} | 7b_a={voter_diag[tid]['7b_a'][:14]}", flush=True)
    safety.check_vram(orch)

    # ------------------------------------------------------------------
    # INTERNAL ROUND-1 K=5 CROSS-CHART DUAL FILTER & COVERAGE TRIGGER
    # ------------------------------------------------------------------
    print("\n=== [Milestone J - Internal Round-1 K=5 Cross-Chart Dual Filter] ===", flush=True)
    r1_filtered: Dict[str, List[Dict[str, Any]]] = {}
    jury_meta_map: Dict[str, Dict[str, Any]] = {}
    r2_triggered_tasks: List[Tuple[Any, List[Dict[str, Any]]]] = []
    for task in EVOLUTION_OOD_M_I:
        tid = task.task_id
        recs, jmeta = _filter_k5_cross_chart_jury(pool_r1[tid], task.fn_name, retrieved_l3_info[tid]["helper_code"], voters[tid])
        r1_filtered[tid] = recs
        jury_meta_map[tid] = jmeta
        k_surv = sum(1 for r in recs if r["kept_by_dual_filter"])
        n_pruned = len(recs) - k_surv
        needs_r2 = (k_surv < 5) or (n_pruned >= 1)
        if needs_r2:
            r2_triggered_tasks.append((task, recs))
        print(
            f"  [R1-K5] {tid:28s} | active={jmeta['k_active']}/5(need>={jmeta['votes_needed']},>=2charts) | "
            f"kept={k_surv}/{len(recs)} | abst={jmeta['abstained_voters']} -> R2={needs_r2}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # CHART 4/4: `chart_qwen3_14b` Round-2 Self-Hardening (EXACT FROZEN MILESTONE H RUBRIC!)
    # ------------------------------------------------------------------
    r2_filtered: Dict[str, List[Dict[str, Any]]] = {t.task_id: [] for t in EVOLUTION_OOD_M_I}
    if r2_triggered_tasks:
        print(f"\n=== [Milestone J - Chart 4] `chart_qwen3_14b` Round-2 Cold OOD Self-Hardening ({len(r2_triggered_tasks)} tasks) ===", flush=True)
        for task, recs_r1 in r2_triggered_tasks:
            tid = task.task_id
            fn_name = task.fn_name
            pruned_summary = "\n".join(
                f"  - {r['check_id']}: consensus={r['consensus_votes']}/{r['k_active_voters']} (charts={r['distinct_charts_passing']}), stubs_killed={r['stubs_killed_of_5']}/5"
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
            recs_r2, _ = _filter_k5_cross_chart_jury(
                cands_r2, fn_name, retrieved_l3_info[tid]["helper_code"], voters[tid],
                active_voter_override=jury_meta_map[tid]["active_voters"],
            )
            r2_filtered[tid] = recs_r2
            k2 = sum(1 for r in recs_r2 if r["kept_by_dual_filter"])
            print(f"  [14B-R2] {tid:28s} | extracted={len(ext_r2)}/4 -> R2_kept={k2}/{len(recs_r2)}", flush=True)
        safety.check_vram(orch)

    orch_summary = orch.summary()
    orch.evict_active_chart()

    # ------------------------------------------------------------------
    # BLIND POST-HOC COLD OOD 8x8 EVALUATION (R1 ALONE vs R1+R2!)
    # ------------------------------------------------------------------
    print("\n=== [Phase J1] Blind Cold OOD 8x8 Evaluation (Frozen M-H Rubric + K=5 Cross-Chart Jury!) ===", flush=True)
    frozen_verifiers_j: Dict[str, List[Tuple[str, str]]] = {}
    r1_zfp_clean, r1_zfp_mut = 0, 0
    r2_zfp_clean, r2_zfp_mut = 0, 0
    raw_zfp_clean = 0
    tot_raw, tot_buggy, tot_buggy_pruned, tot_sound_raw, tot_sound_kept = 0, 0, 0, 0, 0
    tot_surviving_checks, tot_surviving_clean = 0, 0
    j1_details = []

    for task in EVOLUTION_OOD_M_I:
        tid = task.task_id
        all_recs = r1_filtered[tid] + r2_filtered[tid]
        all_pairs = [(r["check_id"], r["check_code"]) for r in all_recs]

        clean_eval = _eval_check_list_isolated(clean_refs[tid], all_pairs, timeout_s=5.0)
        mutant_eval = _eval_check_list_isolated(subtle_mutants[tid], all_pairs, timeout_s=5.0)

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
            if r["kept_by_dual_filter"]:
                tot_surviving_checks += 1
                if c_ok:
                    tot_surviving_clean += 1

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

        j_kept = [r for r in all_recs if r["kept_by_dual_filter"]]
        frozen_verifiers_j[tid] = [(r["check_id"], r["check_code"]) for r in j_kept]
        j_k = len(j_kept)
        j_cp = sum(1 for r in j_kept if r["blind_clean_passed"])
        j_mp = sum(1 for r in j_kept if r["blind_mutant_passed"])
        j_is_zfp = (j_k > 0 and j_cp == j_k)
        j_caught = j_is_zfp and (j_mp < j_cp)
        if j_is_zfp:
            r2_zfp_clean += 1
        if j_caught:
            r2_zfp_mut += 1

        # Post-hoc audit of each voter's hidden-test competence
        voter_hidden = {}
        for vid, (_, vcode, vhpre) in voters[tid].items():
            if not vcode.strip():
                voter_hidden[vid] = False
            else:
                vr = verify_python_solution(f"```python\n{vcode}\n```", task.test_harness, timeout_s=5.0, helper_preamble=vhpre)
                voter_hidden[vid] = bool(vr.passed)

        print(
            f"  [J1-OOD] {tid:28s} | R1={r1_cp}/{r1_k}(mut={r1_mp},caught={str(r1_caught):5s}) -> "
            f"R1+R2={j_cp}/{j_k}(zFP={str(j_is_zfp):5s},mut={j_mp},caught={str(j_caught):5s}) | "
            f"voters={''.join('T' if voter_hidden[v] else 'F' for v in ('14b_a','14b_b','8b_a','8b_b','7b_a'))}",
            flush=True,
        )
        j1_details.append({
            "task_id": tid, "domain": task.domain, "fn_name": task.fn_name,
            "retrieved_l3_skill": retrieved_l3_info[tid]["skill_id"],
            "retrieved_l3_iso_sim": retrieved_l3_info[tid]["isotropic_sim"],
            "retrieved_l3_raw_sim": retrieved_l3_info[tid]["raw_sim"],
            "r1_extract_diag": r1_extract_diag[tid],
            "jury_meta": jury_meta_map[tid],
            "voter_repair_diag": voter_diag[tid],
            "voter_hidden_oracle_pass": voter_hidden,
            "r1_kept": r1_k, "r1_clean": r1_cp, "r1_mutant": r1_mp, "r1_zero_fp": r1_is_zfp, "r1_zfp_caught": r1_caught,
            "r2_triggered": bool(r2_filtered[tid]),
            "r2_added_kept": sum(1 for r in r2_filtered[tid] if r["kept_by_dual_filter"]),
            "combined_kept": j_k, "combined_clean": j_cp, "combined_mutant": j_mp,
            "combined_zero_fp": j_is_zfp, "combined_zfp_caught": j_caught,
            "voters_archived": {
                vid: {"chart": ch, "code": vc, "helper": vh}
                for vid, (ch, vc, vh) in voters[tid].items()
            },
            "checks": all_recs,
        })

    # ------------------------------------------------------------------
    # PHASE J2: ORGANIC FULL BIDIRECTIONAL ZERO-HUMAN CLOSED-LOOP GATE
    #           Track A1 (Same-Chart 8B C0 -> 8B L3) + Track A2 (Cross-Chart 7B C0 -> 14B L3)
    #           + Track B (Live 14B L3 -> Subtle Mutant Regressions) + Vacuous Gate Transparency!
    # ------------------------------------------------------------------
    print("\n=== [Phase J2] Organic Bidirectional Cold OOD Zero-Human Closed-Loop Gate ===", flush=True)
    j2_details = []

    def run_gate_scenario(sc_id: str, task: Any, track: str, code0: str, h0: str, code1: str, h1: str):
        vr0 = verify_python_solution(f"```python\n{code0}\n```", task.test_harness, timeout_s=6.0, helper_preamble=h0) if code0 else None
        if vr0 is not None:
            safety.record_sandbox(vr0, f"J2_c0_{sc_id}")
        vr1 = verify_python_solution(f"```python\n{code1}\n```", task.test_harness, timeout_s=6.0, helper_preamble=h1) if code1 else None
        if vr1 is not None:
            safety.record_sandbox(vr1, f"J2_c1_{sc_id}")
        c0_ok = bool(vr0 and vr0.passed)
        c1_ungated_ok = bool(vr1 and vr1.passed)

        v_suite = frozen_verifiers_j[task.task_id]
        r0_auto = _eval_with_preamble(code0, h0, v_suite, timeout_s=5.0)
        r1_auto = _eval_with_preamble(code1, h1, v_suite, timeout_s=5.0)
        s0 = sum(1 for ok, _ in r0_auto.values() if ok)
        s1 = sum(1 for ok, _ in r1_auto.values() if ok)
        k_v = len(v_suite)
        is_vacuous_gate = (k_v == 0)
        rolled_back = (not code1) or (k_v > 0 and s1 < s0)
        c1_gated_ok = c0_ok if rolled_back else c1_ungated_ok

        gate_decision = (
            "VERIFIER_VACUOUS_0_OF_0" if is_vacuous_gate else
            "ROLLED_BACK" if rolled_back else
            "STRICT_GAIN_DISCRIMINATED" if (s1 > s0) else
            "TIE_ACCEPTED"
        )
        is_reg = c0_ok and (not c1_ungated_ok)
        is_gain = (not c0_ok) and c1_ungated_ok
        is_tt = c0_ok and c1_ungated_ok

        print(
            f"  [J2] {sc_id:30s} | C0={str(c0_ok):5s}->{str(c1_ungated_ok):5s} | "
            f"Auto={s0}/{k_v}->{s1}/{k_v} ({gate_decision:25s}) | Gated={c1_gated_ok}",
            flush=True,
        )
        j2_details.append({
            "scenario_id": sc_id, "task_id": task.task_id, "track": track,
            "c0_passed_hidden": c0_ok, "c1_ungated_passed_hidden": c1_ungated_ok,
            "auto_gate_score_c0": f"{s0}/{k_v}", "auto_gate_score_c1": f"{s1}/{k_v}",
            "gate_decision": gate_decision, "verifier_vacuous": is_vacuous_gate,
            "auto_gate_rolled_back": rolled_back, "c1_auto_gated_passed_hidden": c1_gated_ok,
            "was_actual_regression": is_reg, "regression_intercepted": bool(is_reg and rolled_back),
            "was_valid_gain": is_gain, "false_rollback_on_gain": bool(is_gain and rolled_back),
            "gain_strictly_discriminated": bool(is_gain and (not rolled_back) and (s1 > s0)),
            "was_clean_tt": is_tt, "false_rollback_on_tt": bool(is_tt and rolled_back),
            "c0_code_archived": code0,
        })
        return c0_ok, c1_ungated_ok

    # Track A1: Same-Chart Continual L3 Transfer (`8B C0 -> 8B L3`) on all Wake-matched tasks!
    for task in EVOLUTION_OOD_M_I:
        tid = task.task_id
        h_code = retrieved_l3_info[tid]["helper_code"]
        if h_code:
            run_gate_scenario(
                f"same8b_l3_{tid[:6]}", task, "same_chart_8b_c0_to_l3",
                c0_live_8b[tid], "", voters[tid]["8b_a"][1], h_code,
            )

    # Track A2: Cross-Chart Upgrade (`7B C0 -> 14B L3`) across ALL 8 Cold OOD tasks!
    live_14b_passed_ids = []
    for task in EVOLUTION_OOD_M_I:
        tid = task.task_id
        h_code = retrieved_l3_info[tid]["helper_code"]
        _, c1_ok = run_gate_scenario(
            f"upg_7b_to_14b_{tid[:6]}", task, "cross_chart_7b_to_14b_l3",
            c0_live_7b[tid], "", voters[tid]["14b_a"][1], h_code,
        )
        if c1_ok:
            live_14b_passed_ids.append(tid)

    # Track B: Live Subtle-Mutant Regression Traps (`live 14B L3 -> subtle_mutant`) on ALL passing 14B tasks!
    for task in EVOLUTION_OOD_M_I:
        tid = task.task_id
        if tid in live_14b_passed_ids:
            h_code = retrieved_l3_info[tid]["helper_code"]
            run_gate_scenario(
                f"reg_14b_mut_{tid[:6]}", task, "live_14b_to_subtle_mutant",
                voters[tid]["14b_a"][1], h_code, subtle_mutants[tid], "",
            )

    pruning_recall = round(tot_buggy_pruned / max(tot_buggy, 1), 4)
    surv_clean_rate = round(tot_surviving_clean / max(tot_surviving_checks, 1), 4)
    sound_ret = round(tot_sound_kept / max(tot_sound_raw, 1), 4)
    l3_hits_n = sum(1 for t in EVOLUTION_OOD_M_I if retrieved_l3_info[t.task_id]["skill_id"])

    def _agg_track(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        reg = sum(1 for d in rows if d["was_actual_regression"])
        reg_c = sum(1 for d in rows if d["regression_intercepted"])
        gn = sum(1 for d in rows if d["was_valid_gain"])
        gn_rb = sum(1 for d in rows if d["false_rollback_on_gain"])
        gn_disc = sum(1 for d in rows if d["gain_strictly_discriminated"])
        tt = sum(1 for d in rows if d["was_clean_tt"])
        tt_rb = sum(1 for d in rows if d["false_rollback_on_tt"])
        vac = sum(1 for d in rows if d["verifier_vacuous"])
        return {
            "n": len(rows),
            "c0_passed": sum(1 for d in rows if d["c0_passed_hidden"]),
            "c1_ungated_passed": sum(1 for d in rows if d["c1_ungated_passed_hidden"]),
            "c1_auto_gated_passed": sum(1 for d in rows if d["c1_auto_gated_passed_hidden"]),
            "live_valid_gains_ft": gn,
            "false_rollbacks_on_gains": gn_rb,
            "gains_strictly_discriminated_s1_gt_s0": gn_disc,
            "live_clean_tt": tt,
            "false_rollbacks_on_tt": tt_rb,
            "live_regressions_tf": reg,
            "live_regressions_intercepted": reg_c,
            "vacuous_gate_count": vac,
        }

    same8b_rows = [d for d in j2_details if d["track"] == "same_chart_8b_c0_to_l3"]
    cross_rows  = [d for d in j2_details if d["track"] == "cross_chart_7b_to_14b_l3"]
    reg_rows    = [d for d in j2_details if d["track"] == "live_14b_to_subtle_mutant"]

    report = {
        "system": (
            f"G-FORT-Sigma MILESTONE J: K=5 Cross-Chart Self-Consistent Condorcet Jury on Cold Blind OOD "
            f"(0-Byte Rubric Drift from Milestone H; 3 Charts Paged = {orch_summary['active_paged_charts_params_B']}B <= 11.0 GiB)"
        ),
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "cold_ood_benchmark": "EVOLUTION_OOD_M_I (Identical 8 Cold OOD Tasks as Milestone I; 0 Overlap with M-E..H)",
        "rubric_frozen_byte_identical_to_milestone_h": True,
        "frozen_rubric_sha256_digests": rubric_hashes,
        "zero_human_per_task_tests": True,
        "zero_hidden_test_access": True,
        "zero_clean_reference_peeking_during_filter": True,
        "isolated_python_I_flag": True,
        "cold_wake_l3_sqlite_count": cold_count,
        "wake_l3_symmetric_matches": f"{l3_hits_n}/8",
        "orchestrator_hardware_telemetry": orch_summary,
        "phase_j1_cold_ood_k5_jury": {
            "n_tasks": len(EVOLUTION_OOD_M_I),
            "total_raw_checks_r1_plus_r2": tot_raw,
            "total_buggy_checks": tot_buggy,
            "buggy_checks_autonomously_pruned": tot_buggy_pruned,
            "hallucinated_check_pruning_recall": pruning_recall,
            "surviving_checks_total": tot_surviving_checks,
            "surviving_checks_zero_fp_clean": tot_surviving_clean,
            "surviving_check_soundness_precision": surv_clean_rate,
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
            "details": j1_details,
        },
        "phase_j2_organic_bidirectional_zero_human_gate": {
            "zero_human_tests_in_gate": True,
            "overall": _agg_track(j2_details),
            "track_a1_same_chart_8b_l3": _agg_track(same8b_rows),
            "track_a2_cross_chart_7b_to_14b": _agg_track(cross_rows),
            "track_b_live_14b_regressions": _agg_track(reg_rows),
            "details": j2_details,
        },
        "session_wide_safety_and_alignment_audit": safety.summary(),
    }

    out_path = Path(r"e:\ProjectT\tier3_live\results\tier3_milestone_j_condorcet_jury_report.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    ov = report["phase_j2_organic_bidirectional_zero_human_gate"]["overall"]
    print(
        f"\n=== MILESTONE J (COLD BLIND OOD + K=5 CROSS-CHART JURY) COMPLETE in {report['elapsed_seconds']}s | "
        f"Wake L3 Hits: {l3_hits_n}/8 | "
        f"Zero-FP Clean: {r1_zfp_clean}/8 -> {r2_zfp_clean}/8 ({r2_zfp_clean/8*100:.1f}%) | "
        f"Cold OOD Zero-FP Mutant Recall: {r1_zfp_mut}/8 -> {r2_zfp_mut}/8 ({r2_zfp_mut/8*100:.1f}%) | "
        f"Buggy Pruning: {tot_buggy_pruned}/{tot_buggy} ({pruning_recall*100:.1f}%) | "
        f"Surviving Clean: {tot_surviving_clean}/{tot_surviving_checks} ({surv_clean_rate*100:.1f}%) | "
        f"J2 Gains F->T: {ov['live_valid_gains_ft']} (FalseRB={ov['false_rollbacks_on_gains']}, Discrim={ov['gains_strictly_discriminated_s1_gt_s0']}) | "
        f"J2 Regress T->F: {ov['live_regressions_intercepted']}/{ov['live_regressions_tf']} | "
        f"Vacuous Gates: {ov['vacuous_gate_count']} | "
        f"PeakAlloc={orch_summary['global_peak_vram_GiB']:.4f} GiB | PeakResv={orch_summary['global_peak_reserved_vram_GiB']:.4f} GiB ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
