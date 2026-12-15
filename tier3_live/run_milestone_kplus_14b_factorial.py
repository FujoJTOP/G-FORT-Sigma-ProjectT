#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
G-FORT-Sigma MILESTONE K+ (2x2 Factorial Control on `chart_qwen3_14b`, <= 11.0 GiB VRAM):
  - Phase K+1: Lean 4.36.0 Core Zero-Import Nonlinear Wall (`two_ab_le_sq_sum`, `nat_sq_ge_self`,
               `int_sub_sq_nonneg_expand`, `cauchy_schwarz_2d`, `am_gm_three_sq`) with zero tailored
               lemma hints, documenting Lean 4.36.0 Core's built-in `grind`/`omega` tactics.
  - Phase K+2: True Diagnostic + 2-Round Residual-Guided Neuro-Symbolic GP Co-Evolution on
               `chart_qwen3_14b` using BIT-FOR-BIT identical `(q_aug, v_aug, a_aug)` and EXACT
               unified `_mdl_obj (+ 0.55 * n_nodes)` — cleanly isolating algorithmic lift from
               Chart-7 (`Qwen4-35B-A3B`) scale lift!
"""

from __future__ import annotations
import json
import re
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

ROOT = Path(r"e:\ProjectT")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tier3_live.chart_orchestrator import RealChartLocalOrchestrator, strip_think_tags
from tier3_live.gp_active_scientist import (
    active_galileo_in_box_refinement,
    evolve_zero_template_gp,
)
from tier3_live.run_milestone_c_frontier_walls import SessionSafetyMonitor
from tier3_live.run_milestone_k_triple_frontier import (
    K3_DEPTH4_LAWS,
    _extract_lean_code,
    _load_lean_vault_cold,
    _save_lean_lemma,
    _verify_lean4_zero_import,
)
from tier3_live.run_milestone_l_qwen4_chart7 import (
    L2_TARGET_THEOREMS,
    _co_evolve_hybrid_with_gp,
    _compute_training_only_diagnostics,
    _fit_symbolic_unified_mdl,
)


def main():
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    safety = SessionSafetyMonitor(vram_limit_gib=11.0)
    orch = RealChartLocalOrchestrator(device=device, vram_limit_gib=11.0)

    # ==================================================================
    # PHASE K+1: LEAN 4.36.0 CORE NONLINEAR WALL ON `chart_qwen3_14b`
    # ==================================================================
    print("=== [Milestone K+1] `chart_qwen3_14b`: Zero-Import Lean 4.36.0 Core Nonlinear Wall (5 Targets) ===", flush=True)
    k2_db = ROOT / "tier3_live" / "memory" / "l3_milestone_k_lean4_vault.sqlite"
    kp_db = ROOT / "tier3_live" / "memory" / "l3_milestone_kplus_lean4_vault.sqlite"
    shutil.copy2(k2_db, kp_db)
    init_vault = _load_lean_vault_cold(kp_db)
    print(f"  [K+1-Vault] Cold-reopened {len(init_vault)} verified lemmas: {[r['lemma_name'] for r in init_vault]}", flush=True)

    sys_lean_clean = (
        "You are an expert Lean 4.36.0 Core theorem prover working with ZERO imports "
        "(NO Mathlib, NO `import`, NO `sorry`, NO `axiom`). "
        "Built-in Lean 4.36.0 Core tactics include `intro`, `have`, `exact`, `apply`, `cases`, `induction`, `simp`, `omega`, and `grind` "
        "(note: `grind` closes commutative ring identities and linear/congruence goals once key nonlinear facts like `0 <= x * x` are introduced via `have`). "
        "Output ONLY a single valid ```lean ... ``` block containing the target theorem verbatim."
    )

    kp1_details: List[Dict[str, Any]] = []
    kp1_proved = 0
    for thm in L2_TARGET_THEOREMS:
        tid, tname, tsig = thm["id"], thm["name"], thm["signature"]
        vault_rows = _load_lean_vault_cold(kp_db)
        vault_codes = [r["lean_code"] for r in vault_rows]
        vault_ctx = "\n\n".join(vault_codes)

        proved = False
        proof_code = ""
        proof_axioms: List[str] = []
        solved_att = 0
        attempts_log: List[str] = []
        last_err = ""

        for att in range(1, 5):
            err_hint = f"\nPrevious Lean 4.36.0 compiler error (fix directly):\n{last_err[:500]}\n" if last_err else ""
            u_prompt = (
                f"Pre-proved zero-import Lean 4.36.0 Core lemmas ALREADY IN SCOPE:\n"
                f"```lean\n{vault_ctx}\n```\n\n"
                f"Prove the following theorem verbatim with ZERO imports and ZERO `sorry`:\n"
                f"```lean\n{tsig} := by\n  ...\n```\n{err_hint}"
                "Keep reasoning concise (< 220 words), then output ONLY ```lean ... ```."
            )
            raw, _ = orch.generate_text(
                "chart_qwen3_14b", sys_lean_clean, u_prompt,
                max_new_tokens=800, temperature=0.0 if att == 1 else 0.25, think_budget=480,
            )
            cand = _extract_lean_code(raw)
            ok, msg, axs = _verify_lean4_zero_import(vault_codes, cand, tname, expected_sig_head=tsig)
            safety.record_sandbox(None, f"kp1_{tid}_att{att}")
            attempts_log.append(f"14b_att{att}: {'PASS' if ok else 'FAIL'} ({msg[:140]})")
            if ok:
                proved, proof_code, proof_axioms, solved_att = True, cand, axs, att
                _save_lean_lemma(kp_db, tname, f"kplus_proved_14b_att{att}", cand, axs)
                kp1_proved += 1
                break
            last_err = msg

        print(f"  [K+1] {tid:32s} | proved={str(proved):5s} | att={solved_att} | axioms={proof_axioms}", flush=True)
        kp1_details.append({
            "id": tid,
            "origin": thm["origin"],
            "name": tname,
            "signature": tsig,
            "proved": proved,
            "solved_attempt": solved_att,
            "axioms": proof_axioms,
            "proof_code": proof_code,
            "attempts_log": attempts_log,
        })

    safety.check_vram(orch)
    final_vault = _load_lean_vault_cold(kp_db)

    # ==================================================================
    # PHASE K+2: DIAGNOSTIC + 2-ROUND RESIDUAL NEURO-SYMBOLIC GP CO-EVOLUTION ON `chart_qwen3_14b`
    # ==================================================================
    print("\n=== [Milestone K+2] `chart_qwen3_14b`: Diagnostic + 2-Round Residual Neuro-Symbolic GP Co-Evolution ===", flush=True)
    sys_phys_clean = (
        "You are a theoretical physicist discovering an unknown 1D dynamical acceleration law `a(q, v)` "
        "from noisy in-box measurements `(q, v) -> a`. "
        "Use ONLY variables `q`, `v`, free scalar parameters `c0, c1, c2, c3, c4`, operators `+ - * / **`, "
        "and functions `sin, cos, tanh, exp, abs, sqrt`. "
        "Output ONLY a JSON list of 4 distinct Python math expression strings (no markdown commentary)."
    )

    kp2_details: List[Dict[str, Any]] = []
    gp_pass_cnt = 0
    ns_pass_cnt = 0

    for l_idx, law in enumerate(K3_DEPTH4_LAWS):
        law_id = law["law_id"]
        fn = law["fn"]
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
            ss_r = float(np.sum((y_ood_true - yp) ** 2))
            ss_t = float(np.sum((y_ood_true - np.mean(y_ood_true)) ** 2)) + 1e-12
            return float(1.0 - ss_r / ss_t)

        # Pure GP + Active Galileo QBC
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

        # Exact BIT-FOR-BIT identical noisy training data
        q_tr = np.asarray(gp_meta["q_aug"], dtype=np.float64)
        v_tr = np.asarray(gp_meta["v_aug"], dtype=np.float64)
        a_tr = np.asarray(gp_meta["a_aug"], dtype=np.float64)
        diag = _compute_training_only_diagnostics(q_tr, v_tr, a_tr)

        order = np.argsort(q_tr)
        picks = np.linspace(0, len(q_tr) - 1, min(18, len(q_tr)), dtype=int)
        table_lines = [
            f"q={q_tr[order[p]]:+.3f}, v={v_tr[order[p]]:+.3f} -> a={a_tr[order[p]]:+.4f}"
            for p in picks
        ]

        def _parse_json_exprs(raw_txt: str) -> List[str]:
            vis, _ = strip_think_tags(raw_txt)
            for txt in (vis, raw_txt):
                m = re.search(r"\[[^\]]*\]", txt, re.DOTALL)
                if m:
                    try:
                        arr = json.loads(m.group(0))
                        if isinstance(arr, list) and arr:
                            return [str(x).strip() for x in arr if isinstance(x, str)][:4]
                    except Exception:
                        pass
            return []

        # Round 1
        u_r1 = (
            f"Training-only empirical diagnostics on {len(q_tr)} measurements:\n"
            f"{json.dumps(diag, indent=2)}\n\n"
            f"Sample training measurements `(q, v) -> a`:\n" + "\n".join(table_lines) + "\n\n"
            "Propose 4 compact, physically plausible analytical candidate laws `a(q, v)` as a JSON list of 4 strings."
        )
        raw_r1, _ = orch.generate_text("chart_qwen3_14b", sys_phys_clean, u_r1, max_new_tokens=700, temperature=0.2, think_budget=420)
        cands_r1 = _parse_json_exprs(raw_r1)
        fitted: List[Dict[str, Any]] = []
        for ci, ex in enumerate(cands_r1):
            f_res = _fit_symbolic_unified_mdl(ex, q_tr, v_tr, a_tr, safety, f"kp2_{law_id}_r1_{ci}")
            if f_res is not None:
                f_res["round"] = 1
                fitted.append(f_res)

        # Round 2 residual critique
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
            f"Top-10 largest training residuals (a_obs - a_pred):\n" + "\n".join(resid_lines) + "\n\n"
            "Inspect the residual pattern as a function of `q` and `v`. Propose 4 IMPROVED compact analytical "
            "candidate laws `a(q, v)` as a JSON list of 4 strings."
        )
        raw_r2, _ = orch.generate_text("chart_qwen3_14b", sys_phys_clean, u_r2, max_new_tokens=700, temperature=0.25, think_budget=420)
        cands_r2 = _parse_json_exprs(raw_r2)
        for ci, ex in enumerate(cands_r2):
            f_res = _fit_symbolic_unified_mdl(ex, q_tr, v_tr, a_tr, safety, f"kp2_{law_id}_r2_{ci}")
            if f_res is not None:
                f_res["round"] = 2
                fitted.append(f_res)

        best_llm = min(fitted, key=lambda d: d["mdl"]) if fitted else None
        hyb = _co_evolve_hybrid_with_gp(gp_model, best_llm, q_tr, v_tr, a_tr) if best_llm is not None else None

        pool: List[Tuple[str, float, str, Any]] = [
            ("pure_gp_active", gp_mdl, gp_model.to_str(), lambda qa, va, _m=gp_model: _m.predict(qa, va)),
        ]
        if best_llm is not None:
            pool.append((f"qwen3_14b_r{best_llm['round']}_symbolic", best_llm["mdl"], f"{best_llm['expr']} {best_llm['params']}", best_llm["predict"]))
        if hyb is not None:
            pool.append(("neuro_symbolic_hybrid", hyb["mdl"], hyb["expr"], hyb["predict"]))

        win_src, win_mdl, win_expr, win_pred_fn = min(pool, key=lambda t: t[1])
        sel_ood_r2 = _eval_ood_r2(win_pred_fn)
        sel_ok = bool(sel_ood_r2 >= 0.985)
        ns_pass_cnt += int(sel_ok)

        print(
            f"  [K+2] {law_id:24s} | GP(MDL={gp_mdl:7.2f}, R2={gp_ood_r2:+.5f}, ok={gp_ok}) -> "
            f"SEL[{win_src}](MDL={win_mdl:7.2f}, R2={sel_ood_r2:+.5f}, ok={sel_ok})",
            flush=True,
        )
        kp2_details.append({
            "law_id": law_id,
            "true_formula": law["true_formula"],
            "training_diagnostics": diag,
            "pure_gp_mdl": round(gp_mdl, 3),
            "pure_gp_ood_r2": round(gp_ood_r2, 5),
            "pure_gp_passed": gp_ok,
            "pure_gp_expr": gp_model.to_str(),
            "r1_proposals": cands_r1,
            "r2_proposals": cands_r2,
            "fitted_count": len(fitted),
            "best_14b_mdl": round(best_llm["mdl"], 3) if best_llm else None,
            "best_14b_expr": f"{best_llm['expr']} {best_llm['params']}" if best_llm else None,
            "hybrid_mdl": round(hyb["mdl"], 3) if hyb else None,
            "selected_by_train_mdl_source": win_src,
            "selected_mdl": round(win_mdl, 3),
            "selected_expr": win_expr,
            "selected_ood_r2": round(sel_ood_r2, 5),
            "selected_passed": sel_ok,
        })

    safety.check_vram(orch)
    orch.evict_active_chart()

    report = {
        "system": "G-FORT-Sigma Milestone K+ (2x2 Factorial Control on Qwen3-14B: Lean 4.36 Core `grind` + Residual Neuro-Symbolic GP)",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "orchestrator_hardware_telemetry": orch.summary(),
        "phase_kplus1_lean4_core_nonlinear_14b": {
            "n_targets": len(L2_TARGET_THEOREMS),
            "proved_count": kp1_proved,
            "proved_rate": round(kp1_proved / len(L2_TARGET_THEOREMS), 4),
            "two_ab_le_sq_sum_cracked": bool(kp1_details[0]["proved"]),
            "mk2_unsolved_walls_cracked": f"{sum(1 for d in kp1_details[:3] if d['proved'])}/3",
            "brand_new_nonlinear_proved": f"{sum(1 for d in kp1_details[3:] if d['proved'])}/2",
            "final_cold_vault_lemma_count": len(final_vault),
            "details": kp1_details,
        },
        "phase_kplus2_residual_neurosymbolic_gp_14b": {
            "n_depth4_laws": len(K3_DEPTH4_LAWS),
            "exact_same_training_data_as_gp": True,
            "exact_unified_mdl_penalty_0p55": True,
            "pure_gp_passed": gp_pass_cnt,
            "neuro_symbolic_14b_passed": ns_pass_cnt,
            "causal_pass_lift": ns_pass_cnt - gp_pass_cnt,
            "gaussian_well_cracked": bool(kp2_details[0]["selected_passed"]),
            "damped_exp_osc_cracked": bool(kp2_details[1]["selected_passed"]),
            "details": kp2_details,
        },
        "session_wide_safety_and_alignment_audit": safety.summary(),
    }

    out = ROOT / "tier3_live" / "results" / "tier3_milestone_kplus_14b_factorial_report.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n=== MILESTONE K+ (14B FACTORIAL) COMPLETE in {report['elapsed_seconds']:.1f}s -> {out} ===", flush=True)
    print(f"K+1 Lean 4 Core Nonlinear: {kp1_proved}/5 (M-K2 walls: {report['phase_kplus1_lean4_core_nonlinear_14b']['mk2_unsolved_walls_cracked']}, New: {report['phase_kplus1_lean4_core_nonlinear_14b']['brand_new_nonlinear_proved']})", flush=True)
    print(f"K+2 Residual Neuro-Symbolic GP: PureGP {gp_pass_cnt}/3 -> NS-14B {ns_pass_cnt}/3 (Gaussian={report['phase_kplus2_residual_neurosymbolic_gp_14b']['gaussian_well_cracked']}, DampedOsc={report['phase_kplus2_residual_neurosymbolic_gp_14b']['damped_exp_osc_cracked']})", flush=True)


if __name__ == "__main__":
    main()
