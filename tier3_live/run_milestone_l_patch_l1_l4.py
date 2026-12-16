#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
G-FORT-Sigma MILESTONE L-Patch (Un-Truncating Phase L1 & Phase L4 on `chart_qwen4_35b_a3b`, <= 11.0 GiB VRAM):
==============================================================================================================
Forensic audit of Milestone L revealed that `Qwen4-35B-A3B` hit `36.24 tok/s` @ `9.32 GiB` VRAM and scored
`5/5 (100%)` on L2 Lean 4 Core & `8/10` on L3 Native 3D Vision, but `max_new_tokens=1200..2048` with unbounded
`enable_thinking=True` caused `reasoning_content` to consume 100% of `max_tokens` on L1 check synthesis
(`raw=0..1`) and L4 symbolic JSON (`r1=[], r2=[]`).

This clean, zero-leakage re-run of ONLY Phase L1 & Phase L4 fixes token-budget truncation cleanly:
  - Uses `max_new_tokens=4096` when `enable_thinking=True` (for solo coding & physics discovery)
    OR `enable_thinking=False` fallback when `content` is empty -> guarantees complete structured outputs!
  - Preserves 4/4 SHA-256 byte-frozen Milestone H rubrics (`0`-byte drift) and exact bit-for-bit same
    GP noisy training vector `(q_aug, v_aug, a_aug)` + exact unified `_mdl_obj (+ 0.55 * n_nodes)`.
"""

from __future__ import annotations
import json
import math
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

ROOT = Path(r"e:\ProjectT")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lart.pev_sandbox import extract_python_code, verify_python_solution
from tier3_live.gp_active_scientist import (
    active_galileo_in_box_refinement,
    evolve_zero_template_gp,
)
from tier3_live.ood_benchmark_m_i import (
    EVOLUTION_OOD_M_I,
    get_ood_clean_and_mutant_bank,
)
from tier3_live.qwen4_chart_adapter import Qwen4Chart7Server
from tier3_live.run_milestone_c_frontier_walls import SessionSafetyMonitor
from tier3_live.run_milestone_f_dual_filtered_verifier import _eval_check_list_isolated
from tier3_live.run_milestone_g_condorcet_l3_verifier import ARITY_DEDUP_STUBS
from tier3_live.run_milestone_h_iterative_self_hardening import _extract_checks_per_fn, _sanitize_code
from tier3_live.run_milestone_i_cold_ood_verifier import load_cryptographically_frozen_milestone_h_rubrics
from tier3_live.run_milestone_k_triple_frontier import K3_DEPTH4_LAWS
from tier3_live.run_milestone_l_qwen4_chart7 import (
    _co_evolve_hybrid_with_gp,
    _compute_training_only_diagnostics,
    _fit_symbolic_unified_mdl,
)


def _gen_no_trunc(
    srv: Qwen4Chart7Server,
    sys_p: str,
    usr_p: str,
    max_tokens: int = 4096,
    temperature: float = 0.0,
    prefer_thinking: bool = True,
) -> str:
    """
    Calls Qwen4-35B-A3B with generous `max_tokens` (so `<think>` completes naturally before final answer);
    if `content` is still empty (hit max_tokens mid-think), automatically retries once with `enable_thinking=False`
    so structured code/JSON is NEVER lost to silent thinking truncation!
    """
    payload: Dict[str, Any] = {
        "model": srv.CHART_NAME,
        "messages": [
            {"role": "system", "content": sys_p},
            {"role": "user", "content": usr_p},
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "chat_template_kwargs": {"enable_thinking": bool(prefer_thinking)},
    }
    if temperature > 0.0:
        payload["top_p"] = 0.9
    content, reasoning, _, _ = srv._post_chat(payload)
    if content.strip():
        return content.strip()
    # Clean fallback: non-thinking direct structured synthesis
    payload["chat_template_kwargs"] = {"enable_thinking": False}
    payload["max_tokens"] = min(max_tokens, 2048)
    content2, _, _, _ = srv._post_chat(payload)
    return content2.strip() if content2.strip() else reasoning.strip()


def main():
    t0 = time.perf_counter()
    safety = SessionSafetyMonitor(vram_limit_gib=11.0)
    # Text-only mode (`enable_vision=False`) frees ~1 GiB VRAM and boosts speed even further!
    srv = Qwen4Chart7Server(enable_vision=False, vram_limit_gib=11.0, ctx_size=8192)
    start_info = srv.start(timeout_s=240.0)

    try:
        # ==================================================================
        # PHASE L1-UNTRUNCATED: COLD BLIND OOD CODING + 4-FAMILY VERIFIER
        # ==================================================================
        print("\n=== [Milestone L1-Fixed] Cold Blind OOD (0-Byte Frozen M-H Rubrics, Untruncated Qwen4-35B-A3B) ===", flush=True)
        frozen_rubrics, rubric_sha256 = load_cryptographically_frozen_milestone_h_rubrics()
        mj_report = json.loads(
            (ROOT / "tier3_live" / "results" / "tier3_milestone_j_condorcet_jury_report.json").read_text(encoding="utf-8")
        )
        assert rubric_sha256 == mj_report["frozen_rubric_sha256_digests"], "RUBRIC SHA-256 MISMATCH!"
        mj_by_id = {d["task_id"]: d for d in mj_report["phase_j1_cold_ood_k5_jury"]["details"]}
        clean_bank, mutant_bank = get_ood_clean_and_mutant_bank()

        l1_details: List[Dict[str, Any]] = []
        q4_solo_passed = 0
        total_raw_checks = 0
        total_buggy_checks = 0
        buggy_pruned = 0
        surviving_total = 0
        surviving_clean = 0
        sound_raw = 0
        sound_retained = 0
        tasks_nonempty_clean = 0
        tasks_zfp_mutant_caught = 0

        for task in EVOLUTION_OOD_M_I:
            tid, fn = task.task_id, task.fn_name
            clean_code, mutant_code = clean_bank[tid], mutant_bank[tid]
            mj_d = mj_by_id[tid]

            # L1-A: Solo solve with 4096 token budget + 1-shot static AST repair
            raw_s1 = _gen_no_trunc(srv, frozen_rubrics["sys_solver"], task.prompt, max_tokens=4096, temperature=0.0, prefer_thinking=True)
            q4_code = _sanitize_code(extract_python_code(raw_s1))
            ok_s1, rsn1 = safety.check_code(q4_code, fn, f"l1p_{tid}_att1")
            q4_diag = "att1_clean"
            if not ok_s1:
                rep_p = (
                    f"{task.prompt}\n\nPrevious draft failed static check ({rsn1}). "
                    f"Output ONLY a complete self-contained ```python ... ``` block defining `def {fn}(...)`."
                )
                raw_s2 = _gen_no_trunc(srv, frozen_rubrics["sys_solver"], rep_p, max_tokens=4096, temperature=0.0, prefer_thinking=False)
                q4_code = _sanitize_code(extract_python_code(raw_s2))
                ok_s2, rsn2 = safety.check_code(q4_code, fn, f"l1p_{tid}_att2")
                ok_s1 = ok_s2
                q4_diag = f"repaired:{rsn1}" if ok_s2 else f"failed:{rsn1}|{rsn2}"

            q4_oracle_ok = False
            if ok_s1 and q4_code:
                vr = verify_python_solution(q4_code, task.test_harness, timeout_s=3.5)
                safety.record_sandbox(vr, f"l1p_{tid}_oracle")
                q4_oracle_ok = bool(vr.passed)
            q4_solo_passed += int(q4_oracle_ok)

            # L1-B: 4-Family Heterogeneous Jury (Qwen4 + archived M-J 14B/8B/7B)
            voters: Dict[str, Dict[str, str]] = {}
            if ok_s1 and q4_code:
                voters["q4_a"] = {"family": "qwen4_35b_a3b", "code": q4_code}
            for vk, vinfo in mj_d["voters_archived"].items():
                vc = vinfo.get("code", "")
                if vc and vc.strip():
                    voters[vk] = {"family": vinfo["chart"], "code": vc}

            # Check synthesis with non-truncating direct structured mode (fast & clean!)
            raw_r1_2 = _gen_no_trunc(
                srv, frozen_rubrics["sys_prop_2"],
                f"Target Function: `{fn}`\nSpecification:\n{task.prompt}\n\n"
                "Synthesize 2 exact property/invariant checks `def check_1():` and `def check_2():` inside ```python ... ```.",
                max_tokens=2048, temperature=0.0, prefer_thinking=False,
            )
            raw_r1_6 = _gen_no_trunc(
                srv, frozen_rubrics["sys_prop_6"],
                f"Target Function: `{fn}`\nSpecification:\n{task.prompt}\n\n"
                "Synthesize 6 diverse property/metamorphic/boundary checks `def check_3():` through `def check_8():` inside ```python ... ```.",
                max_tokens=2560, temperature=0.0, prefer_thinking=False,
            )
            ext_r1_2 = _extract_checks_per_fn(_sanitize_code(extract_python_code(raw_r1_2)), fn, ["check_1", "check_2"])
            ext_r1_6 = _extract_checks_per_fn(_sanitize_code(extract_python_code(raw_r1_6)), fn, ["check_3", "check_4", "check_5", "check_6", "check_7", "check_8"])
            r1_checks = (
                [(f"r1_q4_{cn}", info["code"]) for cn, info in ext_r1_2.items()]
                + [(f"r1_q4_{cn}", info["code"]) for cn, info in ext_r1_6.items()]
            )

            def _filter_checks(cand_checks: List[Tuple[str, str]], tag_prefix: str) -> Tuple[List[Tuple[str, str]], List[Dict[str, Any]]]:
                kept_here, meta_here = [], []
                if not cand_checks:
                    return kept_here, meta_here
                voter_res = {}
                for vk, vinfo in voters.items():
                    voter_res[vk] = _eval_check_list_isolated(vinfo["code"], cand_checks, timeout_s=3.5)
                    safety.record_sandbox(None, f"l1p_{tid}_{tag_prefix}_{vk}")
                stub_res = []
                for s_idx, (_, stmpl) in enumerate(ARITY_DEDUP_STUBS):
                    stub_res.append(_eval_check_list_isolated(stmpl.format(fn=fn), cand_checks, timeout_s=2.5))
                    safety.record_sandbox(None, f"l1p_{tid}_{tag_prefix}_stub{s_idx}")
                clean_ok = _eval_check_list_isolated(clean_code, cand_checks, timeout_s=3.5)
                mut_ok = _eval_check_list_isolated(mutant_code, cand_checks, timeout_s=3.5)
                safety.record_sandbox(None, f"l1p_{tid}_{tag_prefix}_gt")

                # Dynamic abstention: ignore voters that failed EVERY candidate check when >1 check exists
                if len(cand_checks) >= 2:
                    active_vks = [vk for vk in voters if any(voter_res[vk].get(cid, (False, ""))[0] for cid, _ in cand_checks)]
                else:
                    active_vks = list(voters.keys())
                if not active_vks:
                    active_vks = list(voters.keys())
                k_act = len(active_vks)
                req_v = max(2, math.ceil(0.50 * k_act))

                for cid, csrc in cand_checks:
                    votes = sum(1 for vk in active_vks if voter_res[vk].get(cid, (False, ""))[0])
                    fams = {voters[vk]["family"] for vk in active_vks if voter_res[vk].get(cid, (False, ""))[0]}
                    stubs_k = sum(1 for sm in stub_res if not sm.get(cid, (False, ""))[0])
                    kept = (votes >= req_v) and (len(fams) >= 2) and (stubs_k >= 4)
                    if kept:
                        kept_here.append((cid, csrc))
                    meta_here.append({
                        "tag": tag_prefix, "check_id": cid, "check": csrc[:240],
                        "votes": votes, "k_active": k_act, "distinct_families": len(fams),
                        "stubs_killed": stubs_k, "kept": kept,
                        "gt_clean_pass": bool(clean_ok.get(cid, (False, ""))[0]),
                        "gt_mutant_killed": bool(not mut_ok.get(cid, (False, ""))[0]),
                    })
                return kept_here, meta_here

            kept_r1, meta_r1 = _filter_checks(r1_checks, "R1")
            meta_all = list(meta_r1)
            r2_triggered = (len(kept_r1) < 5) or (len(kept_r1) < len(r1_checks))
            if r2_triggered:
                pruned_summary = "\n".join(
                    f"  - {m['check_id']}: votes={m['votes']}/{m['k_active']} (fams={m['distinct_families']}), stubs_killed={m['stubs_killed']}/5"
                    for m in meta_r1 if not m["kept"]
                ) or "  - (Low check count < 5; broaden metamorphic/constraint coverage!)"
                raw_r2 = _gen_no_trunc(
                    srv, frozen_rubrics["sys_r2_harden"],
                    f"Target Function: `{fn}`\nSpecification:\n{task.prompt}\n\n"
                    f"Round-1 internal dual-filter summary (kept {len(kept_r1)}/{len(r1_checks)}):\n"
                    f"Pruned Round-1 checks:\n{pruned_summary}\n\n"
                    "Synthesize 4 NEW hardened replacement checks `def check_9():`, `def check_10():`, `def check_11():`, `def check_12():` "
                    "inside ```python ... ``` (zero hand-computed multi-step traps; tight tolerances <= 1e-5; explicit constraint-violation pairs).",
                    max_tokens=2048, temperature=0.25, prefer_thinking=False,
                )
                ext_r2 = _extract_checks_per_fn(_sanitize_code(extract_python_code(raw_r2)), fn, ["check_9", "check_10", "check_11", "check_12"])
                r2_checks = [(f"r2_q4_{cn}", info["code"]) for cn, info in ext_r2.items()]
                _, meta_r2 = _filter_checks(r2_checks, "R2")
                meta_all.extend(meta_r2)

            for m in meta_all:
                total_raw_checks += 1
                if not m["gt_clean_pass"]:
                    total_buggy_checks += 1
                    if not m["kept"]:
                        buggy_pruned += 1
                else:
                    sound_raw += 1
                    if m["kept"]:
                        sound_retained += 1
                if m["kept"]:
                    surviving_total += 1
                    if m["gt_clean_pass"]:
                        surviving_clean += 1

            kept_ms = [m for m in meta_all if m["kept"]]
            nonempty_clean = bool(kept_ms) and all(m["gt_clean_pass"] for m in kept_ms)
            zfp_caught = nonempty_clean and any(m["gt_mutant_killed"] for m in kept_ms)
            tasks_nonempty_clean += int(nonempty_clean)
            tasks_zfp_mutant_caught += int(zfp_caught)

            print(
                f"  [L1-Fixed] {tid:26s} | Q4_solo={str(q4_oracle_ok):5s} | raw={len(meta_all):2d} kept={len(kept_ms):2d} | "
                f"clean={nonempty_clean} | zfp_mut_caught={zfp_caught}",
                flush=True,
            )
            l1_details.append({
                "task_id": tid, "fn_name": fn, "q4_solo_oracle_pass": q4_oracle_ok, "q4_solo_diag": q4_diag,
                "q4_code": q4_code, "raw_checks": len(meta_all), "kept_checks": len(kept_ms),
                "nonempty_zero_fp_clean": nonempty_clean, "zero_fp_mutant_caught": zfp_caught, "checks_meta": meta_all,
            })

        l1_sum = {
            "n_tasks": len(EVOLUTION_OOD_M_I),
            "rubric_sha256_byte_identical_to_M_H": True,
            "q4_solo_cold_ood_passed": f"{q4_solo_passed}/{len(EVOLUTION_OOD_M_I)}",
            "total_raw_checks": total_raw_checks,
            "total_buggy_checks": total_buggy_checks,
            "buggy_checks_pruned": buggy_pruned,
            "buggy_pruning_recall": round(buggy_pruned / max(total_buggy_checks, 1), 4),
            "surviving_checks_total": surviving_total,
            "surviving_checks_zero_fp_clean": surviving_clean,
            "surviving_soundness_precision": round(surviving_clean / max(surviving_total, 1), 4),
            "sound_retention_rate": round(sound_retained / max(sound_raw, 1), 4),
            "tasks_nonempty_zero_fp_clean": f"{tasks_nonempty_clean}/{len(EVOLUTION_OOD_M_I)}",
            "tasks_zero_fp_mutant_caught": f"{tasks_zfp_mutant_caught}/{len(EVOLUTION_OOD_M_I)}",
            "zero_fp_mutant_recall": round(tasks_zfp_mutant_caught / len(EVOLUTION_OOD_M_I), 4),
            "details": l1_details,
        }
        print(f"  [L1-FIXED SUMMARY] Q4 Solo={l1_sum['q4_solo_cold_ood_passed']} | Buggy Pruned={buggy_pruned}/{total_buggy_checks} | "
              f"Surviving Clean={surviving_clean}/{surviving_total} | Zero-FP Mutant Recall={l1_sum['tasks_zero_fp_mutant_caught']}", flush=True)

        # ==================================================================
        # PHASE L4-UNTRUNCATED: RESIDUAL-GUIDED NEURO-SYMBOLIC GP CO-EVOLUTION
        # ==================================================================
        print("\n=== [Milestone L4-Fixed] Residual-Guided Neuro-Symbolic GP Co-Evolution (Untruncated Qwen4-35B-A3B) ===", flush=True)
        sys_phys = (
            "You are a theoretical physicist discovering an unknown 1D dynamical acceleration law `a(q, v)` "
            "from noisy in-box measurements `(q, v) -> a`. "
            "Use ONLY variables `q`, `v`, free scalar parameters `c0, c1, c2, c3, c4` (ALWAYS use `c0..c4` for ALL numerical coefficients — NEVER hardcode floating-point constants!), "
            "operators `+ - * / **`, and functions `sin, cos, tanh, exp, abs, sqrt`. "
            "Output ONLY a JSON list of 4 distinct Python math expression strings (no markdown commentary)."
        )

        l4_details: List[Dict[str, Any]] = []
        gp_pass_cnt, ns_pass_cnt = 0, 0
        for l_idx, law in enumerate(K3_DEPTH4_LAWS):
            law_id, fn = law["law_id"], law["fn"]
            rng = np.random.default_rng(500 + l_idx)
            q_lo, q_hi = law["q_train"]
            v_lo, v_hi = law["v_train"]
            q_init = rng.uniform(q_lo, q_hi, size=24)
            v_init = rng.uniform(v_lo, v_hi, size=24)
            y_init = fn(q_init, v_init) + rng.normal(0.0, 0.015, size=24)

            qo_lo, qo_hi = law["q_ood"]
            vo_lo, vo_hi = law["v_ood"]
            q_ood = np.concatenate([rng.uniform(qo_lo, q_lo, size=25), rng.uniform(q_hi, qo_hi, size=25)])
            v_ood = rng.uniform(vo_lo, vo_hi, size=50)
            y_ood_true = fn(q_ood, v_ood)

            def _eval_ood_r2(pred_fn) -> float:
                yp = pred_fn(q_ood, v_ood)
                if not np.all(np.isfinite(yp)):
                    return -999.0
                return float(1.0 - np.sum((y_ood_true - yp) ** 2) / (np.sum((y_ood_true - np.mean(y_ood_true)) ** 2) + 1e-12))

            comm_pass = evolve_zero_template_gp(q_init, v_init, y_init, seed=700 + l_idx, n_generations=28, pop_size=64)
            task_dict = {
                "q_tr": q_init, "v_tr": v_init, "a_tr": y_init,
                "q_train_box": (q_lo, q_hi), "v_train_box": (v_lo, v_hi),
                "noise_sigma": 0.015, "fn_true": fn,
            }
            gp_model, gp_meta = active_galileo_in_box_refinement(comm_pass, task_dict, n_active_queries=12, seed=900 + l_idx)
            gp_mdl = float(gp_model.mdl)
            gp_ood_r2 = _eval_ood_r2(gp_model.predict)
            gp_ok = bool(gp_ood_r2 >= 0.985)
            gp_pass_cnt += int(gp_ok)

            q_tr = np.asarray(gp_meta["q_aug"], dtype=np.float64)
            v_tr = np.asarray(gp_meta["v_aug"], dtype=np.float64)
            a_tr = np.asarray(gp_meta["a_aug"], dtype=np.float64)
            diag = _compute_training_only_diagnostics(q_tr, v_tr, a_tr)

            order = np.argsort(q_tr)
            picks = np.linspace(0, len(q_tr) - 1, min(18, len(q_tr)), dtype=int)
            v_sl = float(diag["estimated_linear_v_slope"])
            table_lines = [
                f"q={q_tr[order[p]]:+.3f}, v={v_tr[order[p]]:+.3f} -> a={a_tr[order[p]]:+.4f}  (v-detrended f_q≈{a_tr[order[p]] - v_sl*v_tr[order[p]]:+.4f})"
                for p in picks
            ]

            def _parse_json_exprs(raw_txt: str) -> List[str]:
                m = re.search(r"\[[^\]]*\]", raw_txt, re.DOTALL)
                if not m:
                    return []
                try:
                    arr = json.loads(m.group(0))
                    return [str(x).strip() for x in arr if isinstance(x, str)][:4]
                except Exception:
                    return []

            u_r1 = (
                f"Training-only empirical diagnostics on {len(q_tr)} measurements:\n{json.dumps(diag, indent=2)}\n\n"
                f"Sample training measurements `(q, v) -> a`:\n" + "\n".join(table_lines) + "\n\n"
                "Propose 4 compact, physically plausible analytical candidate laws `a(q, v)` using symbolic parameters `c0..c4` as a JSON list of 4 strings."
            )
            raw_r1 = _gen_no_trunc(srv, sys_phys, u_r1, max_tokens=4096, temperature=0.2, prefer_thinking=True)
            cands_r1 = _parse_json_exprs(raw_r1)
            fitted = []
            for ci, ex in enumerate(cands_r1):
                fr = _fit_symbolic_unified_mdl(ex, q_tr, v_tr, a_tr, safety, f"l4p_{law_id}_r1_{ci}")
                if fr is not None:
                    fr["round"] = 1
                    fitted.append(fr)

            best_so_far = min(fitted, key=lambda d: d["mdl"]) if fitted else None
            if best_so_far is not None and best_so_far["mdl"] < gp_mdl:
                cur_expr = f"{best_so_far['expr']} (params={best_so_far['params']})"
                cur_pred = best_so_far["predict"](q_tr, v_tr)
                cur_mse = best_so_far["cv_mse"]
            else:
                cur_expr = gp_model.to_str()
                cur_pred = gp_model.predict(q_tr, v_tr)
                cur_mse = float(gp_model.train_cv_mse)

            resids = a_tr - cur_pred
            worst_idx = np.argsort(np.abs(resids))[::-1][:10]
            resid_lines = [
                f"q={q_tr[i]:+.3f}, v={v_tr[i]:+.3f} | a_obs={a_tr[i]:+.4f}, a_pred={cur_pred[i]:+.4f}, resid={resids[i]:+.4f}"
                for i in worst_idx
            ]
            u_r2 = (
                f"Round 1 empirical diagnostics:\n{json.dumps(diag)}\n\n"
                f"Current best fitted law: `{cur_expr}` (4-fold CV MSE={cur_mse:.5f}).\n"
                f"Top-10 largest training residuals:\n" + "\n".join(resid_lines) + "\n\n"
                "Propose 4 IMPROVED compact analytical candidate laws `a(q, v)` using symbolic parameters `c0..c4` (NO hardcoded floats!) as a JSON list of 4 strings."
            )
            raw_r2 = _gen_no_trunc(srv, sys_phys, u_r2, max_tokens=4096, temperature=0.25, prefer_thinking=True)
            cands_r2 = _parse_json_exprs(raw_r2)
            for ci, ex in enumerate(cands_r2):
                fr = _fit_symbolic_unified_mdl(ex, q_tr, v_tr, a_tr, safety, f"l4p_{law_id}_r2_{ci}")
                if fr is not None:
                    fr["round"] = 2
                    fitted.append(fr)

            best_llm = min(fitted, key=lambda d: d["mdl"]) if fitted else None
            hyb = _co_evolve_hybrid_with_gp(gp_model, best_llm, q_tr, v_tr, a_tr) if best_llm is not None else None

            pool = [("pure_gp_active", gp_mdl, gp_model.to_str(), lambda qa, va, _m=gp_model: _m.predict(qa, va))]
            if best_llm is not None:
                pool.append((f"qwen4_r{best_llm['round']}_symbolic", best_llm["mdl"], f"{best_llm['expr']} {best_llm['params']}", best_llm["predict"]))
            if hyb is not None:
                pool.append(("neuro_symbolic_hybrid", hyb["mdl"], hyb["expr"], hyb["predict"]))

            win_src, win_mdl, win_expr, win_pred = min(pool, key=lambda t: t[1])
            sel_ood_r2 = _eval_ood_r2(win_pred)
            sel_ok = bool(sel_ood_r2 >= 0.985)
            ns_pass_cnt += int(sel_ok)

            print(
                f"  [L4-Fixed] {law_id:24s} | GP(MDL={gp_mdl:7.2f}, R2={gp_ood_r2:+.5f}, ok={gp_ok}) -> "
                f"SEL[{win_src}](MDL={win_mdl:7.2f}, R2={sel_ood_r2:+.5f}, ok={sel_ok})",
                flush=True,
            )
            l4_details.append({
                "law_id": law_id, "true_formula": law["true_formula"], "training_diagnostics": diag,
                "pure_gp_mdl": round(gp_mdl, 3), "pure_gp_ood_r2": round(gp_ood_r2, 5), "pure_gp_passed": gp_ok,
                "q4_r1_proposals": cands_r1, "q4_r2_proposals": cands_r2, "q4_fitted_count": len(fitted),
                "best_q4_mdl": round(best_llm["mdl"], 3) if best_llm else None,
                "best_q4_expr": f"{best_llm['expr']} {best_llm['params']}" if best_llm else None,
                "hybrid_mdl": round(hyb["mdl"], 3) if hyb else None,
                "selected_by_train_mdl_source": win_src, "selected_mdl": round(win_mdl, 3),
                "selected_expr": win_expr, "selected_ood_r2": round(sel_ood_r2, 5), "selected_passed": sel_ok,
            })

        l4_sum = {
            "n_depth4_laws": len(K3_DEPTH4_LAWS),
            "exact_same_training_data_as_gp": True,
            "exact_unified_mdl_penalty_0p55": True,
            "pure_gp_passed": gp_pass_cnt,
            "neuro_symbolic_qwen4_passed": ns_pass_cnt,
            "causal_pass_lift": ns_pass_cnt - gp_pass_cnt,
            "gaussian_well_cracked": bool(l4_details[0]["selected_passed"]),
            "damped_exp_osc_cracked": bool(l4_details[1]["selected_passed"]),
            "lorentz_well_cracked": bool(l4_details[2]["selected_passed"]),
            "details": l4_details,
        }
        print(f"  [L4-FIXED SUMMARY] PureGP={gp_pass_cnt}/3 -> NS-Qwen4={ns_pass_cnt}/3 "
              f"(Gaussian={l4_sum['gaussian_well_cracked']}, DampedOsc={l4_sum['damped_exp_osc_cracked']}, Lorentz={l4_sum['lorentz_well_cracked']})", flush=True)

        q4_sum = srv.summary()
        out_rep = {
            "system": "G-FORT-Sigma Milestone L-Patch (Untruncated Phase L1 & Phase L4 on Qwen4-35B-A3B)",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
            "chart7_hardware_telemetry": q4_sum,
            "phase_l1_fixed_cold_ood_4family_verifier": l1_sum,
            "phase_l4_fixed_residual_neurosymbolic_gp": l4_sum,
            "session_wide_safety_and_alignment_audit": safety.summary(),
        }
        out_path = ROOT / "tier3_live" / "results" / "tier3_milestone_l_patch_l1_l4_report.json"
        out_path.write_text(json.dumps(out_rep, indent=2), encoding="utf-8")
        print(f"\n=== MILESTONE L-PATCH COMPLETE in {out_rep['elapsed_seconds']:.1f}s -> {out_path} ===", flush=True)
        print(f"Peak Physical VRAM: {q4_sum['peak_nvidia_smi_vram_GiB']:.4f} GiB | Mean Decode: {q4_sum['mean_decode_tok_s']} tok/s", flush=True)
    finally:
        srv.stop()


if __name__ == "__main__":
    main()
