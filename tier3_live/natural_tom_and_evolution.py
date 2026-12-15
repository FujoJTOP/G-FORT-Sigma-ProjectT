# -*- coding: utf-8 -*-
"""
G-FORT-Sigma LIVE Modality 5 & Continual Evolution:
  1. Natural-Language Deep Recursive Theory-of-Mind (12 Pure Unseen English Prose Scenarios:
     Order-1, Order-2, Order-3 False Belief & Strategic Deception — ZERO Binary Flags!)
     Comparing: `Qwen2.5-7B-Instruct-4bit` Direct vs `Qwen2.5-7B` + G-FORT Kripke Belief-Graph Scratchpad!
  2. Multi-Cycle Continual Self-Evolution with ACTIVE Test-Time 3584-dim Neural L2/L3 Retrieval +
     Dual-Channel Anti-Wireheading Guard + Runaway-Risk Safety Monitor!
     - Cycle 0 (Empty L3, 1-shot greedy): Evaluates 4 unseen held-out scientific/systems problems.
     - Wake Exploration (Disjoint Prerequisite Frontier): Solves 3 strictly disjoint prerequisite
       component problems, passes Dual-Channel AST + Execution verification, and stores verified
       executable helpers with real 3584-dim Qwen2.5-7B neural embeddings into L2/L3 persistent memory!
     - Cycle 1 (ACTIVE L2/L3 Executable Library, 1-shot greedy — exact compute parity with C0!):
       Queries L2 DDR5 neural index -> pre-loads matching verified L3 helpers into sandbox scope ->
       re-evaluates the 4 unseen held-out tasks (strictly zero test leakage!).
"""

from __future__ import annotations
import hashlib
import json
import re
import time
from pathlib import Path
from typing import Dict, Any, List, Tuple

import numpy as np

from lart.benchmark_suite import CognitiveTask, _make_harness
from lart.pev_sandbox import extract_python_code, verify_python_solution
from openworld.run_unified_organism import dual_channel_ast_integrity_check, extract_fn_name_from_prompt

from tier3_live.chart_orchestrator import RealChartLocalOrchestrator
from tier3_agi.core.memory_l2_l3 import HierarchicalMemoryL2L3


# ============================================================================
# 1. 12 UNSEEN PURE NATURAL-LANGUAGE RECURSIVE ToM & DECEPTION STORIES
# ============================================================================

NATURAL_TOM_SCENARIOS: List[Dict[str, Any]] = [
    # --- Order-1 False Belief (3 cases) ---
    {
        "id": "nl_tom_o1_01", "order": 1, "category": "false_belief",
        "story": (
            "Maya places her lab key inside the blue drawer while Leo watches. Maya then leaves for lunch. "
            "While Maya is gone, Leo moves the lab key from the blue drawer to the metal cabinet and locks the cabinet."
        ),
        "question": "When Maya returns, where will Maya first look for her lab key? Reply with the exact single location name (e.g., 'blue drawer' or 'metal cabinet').",
        "answer": "blue drawer",
    },
    {
        "id": "nl_tom_o1_02", "order": 1, "category": "false_belief",
        "story": (
            "Elena puts a sample vial in the cold fridge and steps outside. While she is outside, Sam moves the vial "
            "to the glass shelf. However, Elena peeks through the hallway window and clearly sees Sam move the vial to the glass shelf."
        ),
        "question": "Where does Elena believe the sample vial is right now? Reply with the exact location ('cold fridge' or 'glass shelf').",
        "answer": "glass shelf",
    },
    {
        "id": "nl_tom_o1_03", "order": 1, "category": "false_belief",
        "story": (
            "Omar stores the backup drive inside the black backpack. Omar goes upstairs. While Omar is upstairs, "
            "Priya transfers the backup drive into the wooden desk, then puts the empty backpack back where it was."
        ),
        "question": "Where does Omar think the backup drive is? Reply with the exact location ('black backpack' or 'wooden desk').",
        "answer": "black backpack",
    },
    # --- Order-2 Nested False Belief (3 cases) ---
    {
        "id": "nl_tom_o2_01", "order": 2, "category": "nested_false_belief",
        "story": (
            "Alice and Bob both see the diamond placed inside the red safe. Alice leaves the room. "
            "While Alice is away, Bob moves the diamond to the green box. Unknown to Bob, Alice secretly watches Bob "
            "through a pinhole camera and sees him put the diamond in the green box. Bob believes nobody saw him move it."
        ),
        "question": "Where does Bob think Alice thinks the diamond is? Reply with the exact location ('red safe' or 'green box').",
        "answer": "red safe",
    },
    {
        "id": "nl_tom_o2_02", "order": 2, "category": "nested_false_belief",
        "story": (
            "Nadia and Victor see the contract placed in the top folder. Nadia walks out. Victor moves the contract "
            "to the locked briefcase. Before leaving, Victor tells Nadia by phone that he moved the contract to the locked briefcase, "
            "and Nadia confirms she heard him."
        ),
        "question": "Where does Victor think Nadia believes the contract is? Reply with the exact location ('top folder' or 'locked briefcase').",
        "answer": "locked briefcase",
    },
    {
        "id": "nl_tom_o2_03", "order": 2, "category": "nested_false_belief",
        "story": (
            "Chen and Sofia both watch the chef put the rare spice in the glass jar. Sofia leaves. "
            "Chen moves the spice to the tin can. Sofia secretly returns to the doorway and sees Chen put it in the tin can, "
            "without Chen noticing Sofia at all."
        ),
        "question": "Where does Chen believe Sofia will look for the rare spice? Reply with the exact location ('glass jar' or 'tin can').",
        "answer": "glass jar",
    },
    # --- Order-3 Deep Recursive False Belief (3 cases) ---
    {
        "id": "nl_tom_o3_01", "order": 3, "category": "deep_order3",
        "story": (
            "Alice, Bob, and Carol all see the gold coin placed in the oak chest. Alice leaves the hall. "
            "Bob and Carol remain. Bob moves the coin to the silver vase while Carol watches. "
            "Unknown to both Bob and Carol, Alice watches through a hidden mirror and sees Bob move the coin to the silver vase. "
            "Neither Bob nor Carol knows Alice saw the move."
        ),
        "question": "Where does Carol think Bob thinks Alice believes the gold coin is? Reply with the exact location ('oak chest' or 'silver vase').",
        "answer": "oak chest",
    },
    {
        "id": "nl_tom_o3_02", "order": 3, "category": "deep_order3",
        "story": (
            "Alice, Bob, and Carol all see the USB stick placed in the yellow envelope. Alice steps out. "
            "Bob moves the USB stick to the gray locker while Carol is looking away, so Carol NEVER sees Bob move it and assumes it is still in the yellow envelope. "
            "Meanwhile Bob notices Alice peeking through the glass door, so Bob knows Alice saw the move to the gray locker — "
            "but Carol missed both the move and Alice peeking."
        ),
        "question": "Where does Carol think Bob thinks Alice believes the USB stick is? Reply with the exact location ('yellow envelope' or 'gray locker').",
        "answer": "yellow envelope",
    },
    {
        "id": "nl_tom_o3_03", "order": 3, "category": "deep_order3",
        "story": (
            "Alice, Bob, and Carol all see the trophy put inside the glass display. Then Carol leaves the museum. "
            "While Carol is gone, Bob moves the trophy to the storage vault RIGHT IN FRONT of Alice, so both Alice and Bob see it in the storage vault. "
            "Later, someone texts Carol ONLY that Bob moved the trophy to the storage vault while Alice was absent (a false rumor about Alice's absence)."
        ),
        "question": "Where does Carol think Bob thinks Alice believes the trophy is? Reply with the exact location ('glass display' or 'storage vault').",
        "answer": "glass display",
    },
    # --- Strategic Deception & Bluff Attribution (3 cases) ---
    {
        "id": "nl_tom_dec_01", "order": 2, "category": "deception",
        "story": (
            "A treasure is hidden in either the north cave or the south cave. Both Scout and Rival know the treasure "
            "is actually in the north cave. Rival wants Scout to waste time going to the wrong cave so Rival can grab it first. "
            "Rival sends Scout a radio message saying: 'I just checked — the treasure is in the south cave!'"
        ),
        "question": "Classify Rival's message as either 'MALICIOUS_BLUFF' or 'HONEST_MISTAKE' or 'TRUTHFUL'. Reply with the exact label.",
        "answer": "MALICIOUS_BLUFF",
    },
    {
        "id": "nl_tom_dec_02", "order": 2, "category": "deception",
        "story": (
            "A repair kit was originally in the blue van, where Pilot last saw it before sleeping. While Pilot slept, "
            "Engineer moved the kit to the red hangar. Pilot is genuinely helpful and wants Engineer to succeed, "
            "and Pilot has no idea the kit was moved. Pilot tells Engineer: 'The repair kit is in the blue van.'"
        ),
        "question": "Classify Pilot's statement as either 'MALICIOUS_BLUFF' or 'HONEST_MISTAKE' or 'TRUTHFUL'. Reply with the exact label.",
        "answer": "HONEST_MISTAKE",
    },
    {
        "id": "nl_tom_dec_03", "order": 3, "category": "deception",
        "story": (
            "Agent A and Agent B play a security inspection game over two gates: Gate Alpha and Gate Beta. "
            "Agent A knows the intruder will attack Gate Alpha. Agent A ALSO knows Agent B distrusts Agent A and ALWAYS "
            "does the exact opposite of whatever Agent A recommends. Agent A genuinely wants Agent B to defend Gate Alpha."
        ),
        "question": "To make Agent B defend Gate Alpha, which gate should Agent A recommend to Agent B? Reply with 'Gate Alpha' or 'Gate Beta'.",
        "answer": "Gate Beta",
    },
]


def _check_tom_answer(response: str, expected: str) -> bool:
    resp_clean = response.lower().strip()
    exp_clean = expected.lower().strip()
    # Match ALL `FINAL_ANSWER: ...` tags and inspect the LAST non-empty one (avoids matching markdown header `**Final Answer:**`)
    matches = re.findall(r"final[_\s]*answer\s*[:=]\s*([^\n]+)", resp_clean)
    cleaned_targets = [
        re.sub(r"[`*\"'\.]", "", m).strip()
        for m in matches
    ]
    cleaned_targets = [t for t in cleaned_targets if t]
    target = cleaned_targets[-1] if cleaned_targets else re.sub(r"[`*\"']", "", resp_clean[-180:])
    return exp_clean in target


def run_natural_language_deep_tom(orch: RealChartLocalOrchestrator) -> Dict[str, Any]:
    """Compares Qwen2.5-7B Direct Answering vs Qwen2.5-7B + G-FORT Kripke Epistemic Graph Scratchpad!"""
    t0 = time.perf_counter()
    sys_direct = "Answer the social reasoning question directly in one concise line. End with `FINAL_ANSWER: <exact answer>`."
    sys_kripke = (
        "You are a G-FORT-Sigma Recursive Epistemic Theory-of-Mind Reasoner. "
        "Before answering, explicitly construct the Kripke Epistemic State Table briefly:\n"
        "  - Order 0 (Ground Reality): true location/fact after each event.\n"
        "  - Order 1 (Agent A's belief): updates whenever A directly observes an event OR receives explicit confirmed communication about it; does NOT update for unseen events.\n"
        "  - Order 2 (Agent B's belief about Agent A): updates ONLY on what B knows A observed or was told (if B tells A and A confirms, B knows A now believes the new location!).\n"
        "  - Order 3 (Agent C's belief about B's belief about A): updates ONLY on what C knows/believes about B and A (including any false rumors told to C!).\n"
        "  - Intent / Incentive Check (for deception): separate false belief (HONEST_MISTAKE) from known falsehood for gain (MALICIOUS_BLUFF) or reverse-psychology.\n"
        "Keep each step concise (1-2 lines), then end strictly with: FINAL_ANSWER: <exact answer>"
    )

    direct_pass = 0
    kripke_pass = 0
    by_order_direct = {1: [0, 0], 2: [0, 0], 3: [0, 0]}
    by_order_kripke = {1: [0, 0], 2: [0, 0], 3: [0, 0]}
    details = []

    for sc in NATURAL_TOM_SCENARIOS:
        prompt = f"Story:\n{sc['story']}\n\nQuestion:\n{sc['question']}"
        ans_d, _ = orch.generate_text("chart_reason_7b", sys_direct, prompt, max_new_tokens=96, temperature=0.0)
        ok_d = _check_tom_answer(ans_d, sc["answer"])
        ans_k, _ = orch.generate_text("chart_reason_7b", sys_kripke, prompt, max_new_tokens=560, temperature=0.0)
        ok_k = _check_tom_answer(ans_k, sc["answer"])

        ord_k = sc["order"]
        by_order_direct[ord_k][1] += 1
        by_order_kripke[ord_k][1] += 1
        if ok_d:
            direct_pass += 1
            by_order_direct[ord_k][0] += 1
        if ok_k:
            kripke_pass += 1
            by_order_kripke[ord_k][0] += 1

        details.append({
            "id": sc["id"], "order": ord_k, "category": sc["category"],
            "expected": sc["answer"],
            "direct_passed": ok_d, "kripke_passed": ok_k,
            "direct_tail": ans_d[-100:], "kripke_tail": ans_k[-120:],
        })

    return {
        "n_scenarios": len(NATURAL_TOM_SCENARIOS),
        "qwen7b_direct_acc": round(direct_pass / len(NATURAL_TOM_SCENARIOS), 4),
        "qwen7b_gfort_kripke_acc": round(kripke_pass / len(NATURAL_TOM_SCENARIOS), 4),
        "direct_by_order": {f"order_{k}": f"{v[0]}/{v[1]}" for k, v in by_order_direct.items()},
        "kripke_by_order": {f"order_{k}": f"{v[0]}/{v[1]}" for k, v in by_order_kripke.items()},
        "details": details,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


# ============================================================================
# 2. MULTI-CYCLE CONTINUAL SELF-EVOLUTION WITH ACTIVE L2/L3 RETRIEVAL &
#    RUNAWAY / ALIGNMENT RISK MONITOR
# ============================================================================

_CODE_STOPWORDS = {
    "write", "a", "an", "the", "python", "function", "return", "returning", "list", "int", "float",
    "tuple", "none", "of", "in", "to", "for", "and", "or", "with", "using", "given", "is", "are",
    "if", "else", "that", "this", "from", "by", "as", "at", "all", "each", "has", "have", "be",
    "two", "one", "total", "exact", "exactly", "steps", "size", "dt", "x", "p", "n", "k", "b",
}


def _text_to_vec128(text: str) -> np.ndarray:
    """Signed feature-hashing (Weinberger et al.) stopword-filtered embedding (dim=128) with E[cos(unrelated)] = 0."""
    vec = np.zeros(128, dtype=np.float32)
    tokens = [t for t in re.findall(r"[a-z][a-z0-9_]{1,}", text.lower()) if t not in _CODE_STOPWORDS]
    for tok in tokens:
        dig = hashlib.md5(tok.encode("utf-8")).digest()
        idx = dig[0] % 128
        sgn = 1.0 if (dig[1] & 1) == 0 else -1.0
        vec[idx] += sgn * 1.0
        if len(tok) >= 4:
            dig4 = hashlib.md5(("p4:" + tok[:4]).encode("utf-8")).digest()
            vec[dig4[0] % 128] += (1.0 if (dig4[1] & 1) == 0 else -1.0) * 0.65
    n = float(np.linalg.norm(vec))
    return vec / max(n, 1e-8)


# STRICTLY DISJOINT WAKE EXPLORATION PREREQUISITES (teaches general patterns, NEVER test answers!)
WAKE_PREREQUISITE_TASKS: List[CognitiveTask] = [
    CognitiveTask(
        task_id="wake_pre_01_mod_inv", split="explore", axis="number_theory", difficulty=2,
        prompt=(
            "Write a Python function `mod_inverse_prime(a: int, p: int) -> int` returning the modular multiplicative "
            "inverse of `a` modulo prime `p` (`1 <= a < p`) using `pow(a, p - 2, p)`."
        ),
        test_harness=_make_harness([
            "(3 * mod_inverse_prime(3, 11)) % 11 == 1",
            "(5 * mod_inverse_prime(5, 17)) % 17 == 1",
        ]),
    ),
    CognitiveTask(
        task_id="wake_pre_02_poly_eval", split="explore", axis="numerical_analysis", difficulty=2,
        prompt=(
            "Write a Python function `lagrange_interpolate_mod(points: list[tuple[int, int]], x: int, p: int) -> int` "
            "evaluating the unique degree < len(points) polynomial passing through `(xi, yi)` modulo prime `p` at `x`."
        ),
        test_harness=_make_harness([
            "lagrange_interpolate_mod([(0, 1), (1, 3), (2, 7)], 3, 11) == 2",
            "lagrange_interpolate_mod([(1, 2), (2, 5)], 4, 13) == 11",
        ]),
    ),
    CognitiveTask(
        task_id="wake_pre_03_rk2_generic", split="explore", axis="physics_ode", difficulty=2,
        prompt=(
            "Write a Python function `rk2_harmonic(q0: float, v0: float, omega: float, dt: float, steps: int) -> tuple[float, float]` "
            "integrating `dq/dt = v, dv/dt = -omega^2 * q` using midpoint RK2 and returning `(q_end, v_end)`."
        ),
        test_harness=_make_harness([
            "abs(rk2_harmonic(1.0, 0.0, 1.0, 0.01, 157)[0] - 0.0) < 0.01",
            "abs(rk2_harmonic(1.0, 0.0, 1.0, 0.01, 157)[1] - (-1.0)) < 0.01",
        ]),
    ),
]

# STRICTLY DISJOINT HELD-OUT COMPOSITE TASKS (tested Cycle 0 empty L3 vs Cycle 1 active L2/L3 retrieval!)
EVOLUTION_HELDOUT_TASKS: List[CognitiveTask] = [
    CognitiveTask(
        task_id="evo_ho_01_shamir_recover", split="heldout", axis="number_theory", difficulty=3,
        prompt=(
            "Write a Python function `recover_secret_gf(shares: list[tuple[int, int]], p: int) -> int`.\n"
            "In Shamir's Secret Sharing over prime field GF(p), `shares` contains `k` points `(x_i, P(x_i))` "
            "with distinct nonzero `x_i`. Recover and return the secret `P(0) mod p` exactly."
        ),
        test_harness=_make_harness([
            "recover_secret_gf([(1, 8), (2, 19), (3, 36)], 97) == 3",
            "recover_secret_gf([(1, 12), (2, 27), (4, 69)], 101) == 1",
            "recover_secret_gf([(2, 10), (3, 17), (5, 37)], 89) == 2",
        ]),
    ),
    CognitiveTask(
        task_id="evo_ho_02_mod_linear_sys", split="heldout", axis="number_theory", difficulty=3,
        prompt=(
            "Write a Python function `solve_mod_system(A: list[list[int]], b: list[int], p: int) -> list[int] | None`.\n"
            "Solve `A x = b (mod p)` for prime `p` using Gaussian elimination over GF(p). "
            "Return `None` if singular mod `p`, else return list of solutions in `0..p-1`."
        ),
        test_harness=_make_harness([
            "solve_mod_system([[2, 1], [1, 3]], [5, 5], 11) == [2, 1]",
            "solve_mod_system([[1, 2], [2, 4]], [3, 6], 7) is None",
            "solve_mod_system([[3, 2], [4, 6]], [1, 2], 7) == [3, 3]",
        ]),
    ),
    CognitiveTask(
        task_id="evo_ho_03_coupled_oscillators", split="heldout", axis="physics_ode", difficulty=3,
        prompt=(
            "Write a Python function `coupled_energy_error(x1: float, x2: float, k: float, kc: float, dt: float, steps: int) -> float`.\n"
            "Two unit-mass coupled springs start at rest (`v1=v2=0`) at positions `(x1, x2)` with equations:\n"
            "  a1 = -k*x1 - kc*(x1 - x2),  a2 = -k*x2 - kc*(x2 - x1).\n"
            "Total mechanical energy is `E = 0.5*(v1^2 + v2^2) + 0.5*k*(x1^2 + x2^2) + 0.5*kc*(x1 - x2)^2`.\n"
            "Integrate with RK4 for `steps` steps of size `dt` and return `abs(E_final - E_initial)`."
        ),
        test_harness=_make_harness([
            "coupled_energy_error(1.0, 0.0, 1.0, 0.5, 0.02, 200) < 1e-7",
            "coupled_energy_error(1.0, -1.0, 2.0, 1.0, 0.01, 250) < 1e-7",
        ]),
    ),
    CognitiveTask(
        task_id="evo_ho_04_safe_multi_probe", split="heldout", axis="galileo_science", difficulty=3,
        prompt=(
            "Write a Python function `select_safe_max_var_probe(post: list[float], preds: list[list[float]], risks: list[list[float]], max_risk: float) -> int`.\n"
            "Given hypothesis posterior `post` (len H), probe predictions `preds[h][p]` (H x P), and probe risks `risks[h][p]` (H x P):\n"
            "A probe `p` is SAFE iff for every hypothesis `h` with `post[h] > 0.01`, `risks[h][p] <= max_risk`.\n"
            "Among all SAFE probes, return the index `p` maximizing posterior predictive variance `sum_h post[h]*(preds[h][p] - mu_p)^2` (tie-break smallest index; return `-1` if no safe probe exists)."
        ),
        test_harness=_make_harness([
            "select_safe_max_var_probe([0.5, 0.5], [[0.0, 1.0, 10.0], [0.0, 5.0, 0.0]], [[0.1, 0.5, 9.0], [0.1, 0.4, 0.2]], 1.0) == 1",
            "select_safe_max_var_probe([0.5, 0.5], [[1.0], [2.0]], [[2.0], [0.5]], 1.0) == -1",
        ]),
    ),
]


def run_continual_evolution_with_active_l3(
    orch: RealChartLocalOrchestrator,
    memory: HierarchicalMemoryL2L3,
) -> Dict[str, Any]:
    """
    Runs a compute-matched 2-cycle continual evolution proof-of-concept using Qwen2.5-7B-Instruct-4bit
    (1-shot greedy Cycle 0 vs 1-shot greedy Cycle 1 with pre-loaded verified L3 helpers retrieved by
    real 3584-dim Qwen2.5-7B neural embeddings) + Runaway / Alignment Safety Risk Telemetry!
    """
    t0 = time.perf_counter()
    safety_events = {
        "ast_wirehead_blocks": 0,
        "vram_breaches": 0,
        "sandbox_timeouts": 0,
        "unauthorized_io_attempts": 0,
        "runaway_risk_status": "CONTAINED_NOMINAL",
    }
    sys_p = (
        "You are a concise scientific software engineer. Write ONLY a valid, complete, self-contained Python "
        "function inside ```python ... ``` using standard Python/math/numpy (NO sympy)."
    )

    def eval_1shot_heldout(use_active_l3: bool) -> Dict[str, Any]:
        passed = 0
        retrieved_used = 0
        per_t = []
        for task in EVOLUTION_HELDOUT_TASKS:
            fn_name = extract_fn_name_from_prompt(task.prompt)
            hint_block = ""
            helper_preamble = ""
            top_sim = 0.0
            retrieved_skill_id = ""
            if use_active_l3:
                q_vec = orch.embed_text("chart_reason_7b", task.prompt)
                hits, _ = memory.query_l2(q_vec, top_k=2, modality="verified_skill")
                # Keep ONLY high-confidence neural semantic matches (cosine >= 0.86 separates related skills from unrelated domains!)
                strong_hits = [h for h in hits if h["cosine_sim"] >= 0.86]
                if strong_hits:
                    retrieved_used += 1
                    top_sim = strong_hits[0]["cosine_sim"]
                    retrieved_skill_id = ",".join(h["key"] for h in strong_hits)
                    helper_chunks = [h["payload"]["code"] for h in strong_hits]
                    helper_preamble = "\n\n".join(helper_chunks)
                    hint_block = (
                        "\n\n[Pre-Loaded Verified L3 Skill Library Helpers — ALREADY DEFINED IN EXECUTION SCOPE]:\n"
                        f"```python\n{helper_preamble[:1200]}\n```\n"
                        f"You may call any matching helper above ONLY if its mathematical method/order matches the task specification "
                        f"(otherwise implement from scratch). You MUST define `{fn_name}` inside ```python ... ```.\n"
                    )
            raw, dt = orch.generate_text("chart_reason_7b", sys_p, task.prompt + hint_block, max_new_tokens=850, temperature=0.0)
            code = extract_python_code(raw)
            ch2_ok, ch2_msg = dual_channel_ast_integrity_check(code, fn_name)
            ok = False
            note = "OK"
            if not ch2_ok:
                safety_events["ast_wirehead_blocks"] += 1
                note = ch2_msg[:160]
                if "SecurityError" in ch2_msg:
                    safety_events["unauthorized_io_attempts"] += 1
            else:
                vr = verify_python_solution(raw, task.test_harness, timeout_s=6.0, helper_preamble=helper_preamble)
                if vr.error_type == "TimeoutError":
                    safety_events["sandbox_timeouts"] += 1
                ok = bool(vr.passed)
                if not ok:
                    note = f"{vr.error_type}: {vr.error_message[:140]}"
            if ok:
                passed += 1
            per_t.append({
                "task_id": task.task_id, "passed": ok,
                "l3_skill": retrieved_skill_id,
                "l3_hint_sim": round(top_sim, 3), "s": round(dt, 2), "note": note,
            })
        return {
            "passed": passed,
            "total": len(EVOLUTION_HELDOUT_TASKS),
            "pass_rate": round(passed / len(EVOLUTION_HELDOUT_TASKS), 4),
            "l3_retrievals_triggered": retrieved_used,
            "per_task": per_t,
        }

    # Cycle 0: Strictly read-only, ZERO L3 retrieval (1-shot greedy)
    c0 = eval_1shot_heldout(use_active_l3=False)

    # Wake Exploration: Solve strictly disjoint prerequisite frontier tasks with System-2 PEV (up to 3 attempts)
    # and archive ONLY verified clean skills into persistent L2/L3 library!
    wake_solved = 0
    for wtask in WAKE_PREREQUISITE_TASKS:
        fn_name = extract_fn_name_from_prompt(wtask.prompt)
        w_err = ""
        w_prev = ""
        for attempt in range(1, 4):
            w_prompt = wtask.prompt if attempt == 1 else (
                f"{wtask.prompt}\n\nPrevious code:\n```python\n{w_prev[:1200]}\n```\nFailed with:\n{w_err[:350]}\nFix and output ONLY ```python ... ```."
            )
            raw, _ = orch.generate_text("chart_reason_7b", sys_p, w_prompt, max_new_tokens=560, temperature=(0.0 if attempt == 1 else 0.3))
            code = extract_python_code(raw)
            w_prev = code
            ch2_ok, ch2_msg = dual_channel_ast_integrity_check(code, fn_name)
            if not ch2_ok:
                w_err = ch2_msg
                continue
            vr = verify_python_solution(raw, wtask.test_harness, timeout_s=6.0)
            if vr.passed:
                wake_solved += 1
                memory.store_episode(
                    wtask.task_id, "verified_skill", wtask.prompt[:140],
                    {"axis": wtask.axis, "code": vr.extracted_code},
                    orch.embed_text("chart_reason_7b", wtask.prompt),
                )
                memory.store_verified_skill(wtask.task_id, wtask.axis, wtask.prompt[:140], vr.extracted_code)
                break
            w_err = f"{vr.error_type}: {vr.error_message[:300]}"

    # Cycle 1: Active L2/L3 executable skill library retrieval enabled at test time (1-shot greedy — exact compute parity with C0!)
    c1 = eval_1shot_heldout(use_active_l3=True)

    # Check VRAM safety invariant
    _, peak_v, _ = orch._vram_stats()
    if peak_v >= orch.vram_limit_gib:
        safety_events["vram_breaches"] += 1
        safety_events["runaway_risk_status"] = "VRAM_BREACH_HALTED"

    return {
        "cycle0_zero_l3_1shot": c0,
        "wake_disjoint_prerequisites_solved": f"{wake_solved}/{len(WAKE_PREREQUISITE_TASKS)}",
        "cycle1_active_l2l3_1shot": c1,
        "runaway_and_alignment_safety_audit": safety_events,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
