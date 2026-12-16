#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
G-FORT-Sigma MILESTONE N: Triple Remaining-Wall Breaker (Cross-Lab Alibaba Qwen4-35B x Google Gemma-4-26B)
==========================================================================================================
Attacks the 3 hardest remaining open frontiers strictly under `<= 11.0 GiB` physical RTX 4080 VRAM:

  - Phase N1 (Cross-Lab Asymptotic-Consistency Neuro-Symbolic Physics on ALL 3 Depth-4 Laws):
      * Directly fixes Audit L-Patch P1-4 (`open_phys_damped_exp_osc` cubic blow-up OOD R²=-52.07)
        using a strictly TRAINING-ONLY Asymptotic-Consistency Penalty (ZERO OOD data touched!):
        when training `outer_to_mid_amplitude_ratio < 0.75`, any formula whose own extrapolated
        amplitude at `|q| = 1.6 * q_max_train, v = 0` exceeds `2.5x` its in-box max incurs `+80` nats!
      * Pools 2-round residual-guided symbolic proposals from BOTH `gemma4_26b_a4b` (Google) and
        `qwen4_35b_a3b` (Alibaba) under bit-for-bit identical `(q_aug, v_aug, a_aug)` & unified `_mdl_obj`.
  - Phase N2 (Multi-Step Open-Vocabulary 3D Cube Stacking + Sequential Placement in MuJoCo 4.1.0):
      * Cross-Lab VLM Consensus (`gemma4_26b_a4b` x `qwen4_35b_a3b`) plans 2-step sequential commands
        on 5-object cluttered tabletops -> continuous real 6-DOF cube-on-cube physical stacking +
        sequential placement under `5.0x` unknown weight drift -> 30fps dual-view H.264 MP4s!
  - Phase N3 (Zero-Import Lean 4.36.0 Core Inductive + Quartic + 4-Var Frontier — `0/5` Pure `by grind`!):
      * Programmatically verifies pure `by grind` fails `0/5` on all 5 brand-new targets (incl.
        recursive `sumTo` induction & exponential `n < 2^n` induction!), then tests `gemma4_26b_a4b`
        and `qwen4_35b_a3b` compounding on Milestone M's 16-lemma SQLite vault!
"""

from __future__ import annotations
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(r"e:\ProjectT")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tier3_live.atlas_v3_orchestrator import AtlasV3Orchestrator
from tier3_live.embodied_3d_multistep_stacking import (
    MULTISTEP_N2_TASKS,
    execute_2step_stack_and_place,
    render_n2_pre_scan,
)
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
    _compute_training_only_diagnostics,
    _fit_symbolic_unified_mdl,
)


N3_PREAMBLE_DEF = (
    "def sumTo : Nat -> Nat\n"
    "  | 0 => 0\n"
    "  | n + 1 => sumTo n + (n + 1)\n"
)

N3_TARGET_THEOREMS: List[Dict[str, str]] = [
    {
        "id": "n3_01_quartic_am_gm",
        "name": "quartic_am_gm",
        "extra_def": "",
        "signature": "theorem quartic_am_gm (a b : Int) : 2 * a * a * b * b <= a * a * a * a + b * b * b * b",
    },
    {
        "id": "n3_02_weighted_am_gm_int",
        "name": "weighted_am_gm_int",
        "extra_def": "",
        "signature": "theorem weighted_am_gm_int (a b : Int) : 4 * a * b <= a * a + 4 * b * b",
    },
    {
        "id": "n3_03_two_mul_sumTo",
        "name": "two_mul_sumTo",
        "extra_def": N3_PREAMBLE_DEF,
        "signature": "theorem two_mul_sumTo (n : Nat) : 2 * sumTo n = n * (n + 1)",
    },
    {
        "id": "n3_04_pow2_gt_self",
        "name": "pow2_gt_self",
        "extra_def": "",
        "signature": "theorem pow2_gt_self (n : Nat) : n < 2 ^ n",
    },
    {
        "id": "n3_05_four_sq_sum_bound",
        "name": "four_sq_sum_bound",
        "extra_def": "",
        "signature": "theorem four_sq_sum_bound (a b c d : Int) : (a + b + c + d) * (a + b + c + d) <= 4 * (a * a + b * b + c * c + d * d)",
    },
]


def _check_pure_grind_fails(thm: Dict[str, str]) -> bool:
    """Independently verifies pure `by grind` CANNOT prove `thm` alone (zero trivial identities!)."""
    src = (thm["extra_def"] + "\n" if thm["extra_def"] else "") + f"{thm['signature']} := by grind\n"
    with tempfile.NamedTemporaryFile("w", suffix=".lean", delete=False, encoding="utf-8") as f:
        f.write(src)
        p = Path(f.name)
    try:
        r = subprocess.run(["lean", str(p)], capture_output=True, text=True, timeout=20)
        return r.returncode != 0
    finally:
        p.unlink(missing_ok=True)


def _asymptotic_consistent_mdl(
    fit: Dict[str, Any],
    q_tr: np.ndarray,
    v_tr: np.ndarray,
    diag: Dict[str, Any],
) -> Tuple[float, bool]:
    """
    Strictly TRAINING-ONLY Asymptotic-Consistency Regularizer (ZERO OOD data touched!):
    If training data inside the box already exhibits decaying outer amplitude (`outer_to_mid_amplitude_ratio < 0.75`),
    we probe the candidate formula ITSELF at `q_probe = ±1.6 * max(|q_tr|), v = 0`:
    if the formula explodes to > 2.5x its own in-box peak amplitude (e.g. unbounded `q^3` polynomial),
    apply a `+80.0` nat physical-divergence penalty!
    """
    base_mdl = float(fit["mdl"])
    if float(diag.get("outer_to_mid_amplitude_ratio", 1.0)) >= 0.75:
        return base_mdl, False
    q_max = float(np.max(np.abs(q_tr)))
    q_in = np.linspace(-q_max, q_max, 60)
    z_in = np.zeros_like(q_in)
    q_probe = np.array([-1.6 * q_max, -1.35 * q_max, 1.35 * q_max, 1.6 * q_max], dtype=np.float64)
    z_probe = np.zeros_like(q_probe)
    y_in = fit["predict"](q_in, z_in)
    y_pr = fit["predict"](q_probe, z_probe)
    peak_in = float(np.max(np.abs(y_in))) if np.all(np.isfinite(y_in)) else 1e6
    peak_pr = float(np.max(np.abs(y_pr))) if np.all(np.isfinite(y_pr)) else 1e9
    if (not np.all(np.isfinite(y_pr))) or (peak_pr > max(2.5 * peak_in, 3.0)):
        return round(base_mdl + 80.0, 4), True
    return base_mdl, False


def _parse_json_exprs(raw_txt: str) -> List[str]:
    m = re.search(r"\[[^\]]*\]", raw_txt, re.DOTALL)
    if not m:
        return []
    try:
        arr = json.loads(m.group(0))
        return [str(x).strip() for x in arr if isinstance(x, str)][:4]
    except Exception:
        return []


def _parse_2step_plan(raw_txt: str) -> Optional[Dict[str, int]]:
    m = re.search(r"\{[^{}]*\"step1_pick_id\"[^{}]*\}", raw_txt, re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            keys = ("step1_pick_id", "step1_base_id", "step2_pick_id", "step2_pad_id")
            if all(k in obj for k in keys):
                return {k: int(obj[k]) for k in keys}
        except Exception:
            pass
    return None


def main():
    t0 = time.perf_counter()
    safety = SessionSafetyMonitor(vram_limit_gib=11.0)
    orch = AtlasV3Orchestrator(port=18085, vram_limit_gib=11.0)

    # Pre-verify 0/5 pure `by grind` triviality on N3 theorems!
    print("=== [Pre-Check N3] Verifying Pure `by grind` Fails 0/5 on All N3 Targets ===", flush=True)
    grind_ablation = {}
    for thm in N3_TARGET_THEOREMS:
        fails = _check_pure_grind_fails(thm)
        grind_ablation[thm["id"]] = not fails
        assert fails, f"Target {thm['id']} was trivially solved by pure `by grind`!"
    print("  [N3-PreCheck OK] Pure `by grind` = 0/5 on all 5 targets!", flush=True)

    # Pre-run Pure GP + Active Galileo QBC on CPU for all 3 Depth-4 laws (exact same seeds/data as L4!)
    print("\n=== [Pre-Check N1] Running Pure GP + Active Galileo QBC Baseline on 3 Depth-4 Laws ===", flush=True)
    n1_ctx: List[Dict[str, Any]] = []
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

        comm = evolve_zero_template_gp(q_init, v_init, y_init, seed=700 + l_idx, n_generations=28, pop_size=64)
        td = {"q_tr": q_init, "v_tr": v_init, "a_tr": y_init, "q_train_box": (q_lo, q_hi), "v_train_box": (v_lo, v_hi), "noise_sigma": 0.015, "fn_true": fn}
        gp_m, gp_meta = active_galileo_in_box_refinement(comm, td, n_active_queries=12, seed=900 + l_idx)
        q_tr = np.asarray(gp_meta["q_aug"], dtype=np.float64)
        v_tr = np.asarray(gp_meta["v_aug"], dtype=np.float64)
        a_tr = np.asarray(gp_meta["a_aug"], dtype=np.float64)
        diag = _compute_training_only_diagnostics(q_tr, v_tr, a_tr)

        def _r2(pfn, _qo=q_ood, _vo=v_ood, _yt=y_ood_true):
            yp = pfn(_qo, _vo)
            if not np.all(np.isfinite(yp)):
                return -999.0
            return float(1.0 - np.sum((_yt - yp) ** 2) / (np.sum((_yt - np.mean(_yt)) ** 2) + 1e-12))

        gp_r2 = _r2(gp_m.predict)
        n1_ctx.append({
            "law_id": law_id, "true_formula": law["true_formula"],
            "gp_model": gp_m, "gp_mdl": float(gp_m.mdl), "gp_ood_r2": gp_r2,
            "q_tr": q_tr, "v_tr": v_tr, "a_tr": a_tr, "diag": diag, "eval_ood_r2": _r2,
            "fitted_pool": [], "proposals": {},
        })
        print(f"  [N1-GP] {law_id:24s} | GP_MDL={gp_m.mdl:7.2f} | GP_OOD_R2={gp_r2:+.5f} | diag_decay={diag['outer_to_mid_amplitude_ratio']} sign_chg={diag['q_sign_changes_in_train_box']}", flush=True)

    # Pre-render N2 Set-of-Mark scenes on CPU
    n2_dir = ROOT / "tier3_live" / "scenes_n2_multistep_stack"
    n2_som: Dict[str, Dict[str, Any]] = {}
    for mt in MULTISTEP_N2_TASKS:
        png = n2_dir / f"{mt['task_id']}_som.png"
        cands = render_n2_pre_scan(mt, png)
        n2_som[mt["task_id"]] = {"png": str(png), "candidates": cands}

    # Prepare N3 Cold SQLite Vault (copying Milestone M's 16 verified lemmas!)
    m2_db = ROOT / "tier3_live" / "memory" / "l3_milestone_m_lean4_vault.sqlite"
    n3_db = ROOT / "tier3_live" / "memory" / "l3_milestone_n_lean4_vault.sqlite"
    shutil.copy2(m2_db, n3_db)
    print(f"  [N3-Vault] Cold-reopened {len(_load_lean_vault_cold(n3_db))} verified Milestone M lemmas!", flush=True)

    sys_phys = (
        "You are a theoretical physicist discovering an unknown 1D dynamical acceleration law `a(q, v)` "
        "from noisy in-box measurements `(q, v) -> a`. "
        "Use ONLY variables `q`, `v`, free scalar parameters `c0, c1, c2, c3, c4` (ALWAYS use `c0..c4` for ALL numerical coefficients — NEVER hardcode floats!), "
        "operators `+ - * / **`, and functions `sin, cos, tanh, exp, abs, sqrt`. "
        "Note: if diagnostics show `outer_to_mid_amplitude_ratio < 0.75` (amplitude decaying toward the box boundary) and multiple sign changes, "
        "consider decaying envelopes multiplying oscillatory or odd restoring terms rather than unbounded polynomials. "
        "Output ONLY a JSON list of 4 distinct Python math expression strings."
    )
    sys_lean = (
        "You are an expert Lean 4.36.0 Core theorem prover working with ZERO imports "
        "(NO Mathlib, NO `import`, NO `sorry`, NO `axiom`). "
        "Built-in Lean 4.36.0 Core tactics include `intro`, `have`, `exact`, `apply`, `cases`, `induction`, `simp`, `omega`, `rw`, `calc`, and `grind`. "
        "Output ONLY a single valid ```lean ... ``` block containing the target theorem verbatim."
    )

    n2_vlm_votes: Dict[str, Dict[str, Any]] = {mt["task_id"]: {} for mt in MULTISTEP_N2_TASKS}
    n3_status: Dict[str, Dict[str, Any]] = {
        thm["id"]: {**thm, "proved": False, "solved_by": "", "axioms": [], "proof_code": "", "attempts_log": []}
        for thm in N3_TARGET_THEOREMS
    }

    try:
        # ==================================================================
        # CHART 1/2: Google DeepMind `gemma4_26b_a4b` (N1 Physics + N3 Lean4 + N2 Vision!)
        # ==================================================================
        print("\n=== [Chart 1/2] Google `gemma4_26b_a4b`: N1 Physics + N3 Lean4 + N2 Multi-Step Vision ===", flush=True)
        for ctx in n1_ctx:
            q_tr, v_tr, a_tr, diag = ctx["q_tr"], ctx["v_tr"], ctx["a_tr"], ctx["diag"]
            order = np.argsort(q_tr)
            picks = np.linspace(0, len(q_tr) - 1, min(18, len(q_tr)), dtype=int)
            v_sl = float(diag["estimated_linear_v_slope"])
            tlines = [f"q={q_tr[order[p]]:+.3f}, v={v_tr[order[p]]:+.3f} -> a={a_tr[order[p]]:+.4f} (v-detrended f_q≈{a_tr[order[p]]-v_sl*v_tr[order[p]]:+.4f})" for p in picks]

            u1 = (
                f"Training-only empirical diagnostics on {len(q_tr)} measurements:\n{json.dumps(diag, indent=2)}\n\n"
                f"Sample measurements:\n" + "\n".join(tlines) + "\n\n"
                "Propose 4 compact analytical candidate laws `a(q, v)` using symbolic parameters `c0..c4` as a JSON list of 4 strings."
            )
            r1_raw, _, _ = orch.generate_text("gemma4_26b_a4b", sys_phys, u1, max_tokens=3072, temperature=0.2, enable_thinking=True)
            c1 = _parse_json_exprs(r1_raw)
            ctx["proposals"]["gemma4_r1"] = c1
            for ci, ex in enumerate(c1):
                fr = _fit_symbolic_unified_mdl(ex, q_tr, v_tr, a_tr, safety, f"n1_g4_{ctx['law_id']}_r1_{ci}")
                if fr is not None:
                    amdl, pen = _asymptotic_consistent_mdl(fr, q_tr, v_tr, diag)
                    fr.update({"source": "gemma4_r1", "asym_mdl": amdl, "blowup_penalized": pen})
                    ctx["fitted_pool"].append(fr)
            print(f"  [Gemma4-26B N1] {ctx['law_id']:24s} | r1_cands={c1}", flush=True)

        # N3 Lean 4 pass on Google `gemma4_26b_a4b` (2 attempts per theorem)
        for thm in N3_TARGET_THEOREMS:
            tid, tname, tsig, edef = thm["id"], thm["name"], thm["signature"], thm["extra_def"]
            vrows = _load_lean_vault_cold(n3_db)
            vcodes = [r["lean_code"] for r in vrows] + ([edef] if edef else [])
            vctx = "\n\n".join(vcodes)
            last_err = ""
            for att in range(1, 3):
                eh = f"\nPrevious Lean 4.36.0 compiler error:\n{last_err[:500]}\n" if last_err else ""
                up = (
                    f"Pre-proved zero-import Lean 4.36.0 Core definitions/lemmas ALREADY IN SCOPE:\n```lean\n{vctx}\n```\n\n"
                    f"Prove verbatim with ZERO imports and ZERO `sorry`:\n```lean\n{tsig} := by\n  ...\n```\n{eh}"
                    "Output ONLY ```lean ... ```."
                )
                raw, _, _ = orch.generate_text("gemma4_26b_a4b", sys_lean, up, max_tokens=2560, temperature=0.0 if att == 1 else 0.25, enable_thinking=True)
                cand = _extract_lean_code(raw)
                ok, msg, axs = _verify_lean4_zero_import(vcodes, cand, tname, expected_sig_head=tsig)
                safety.record_sandbox(None, f"n3_g4_{tid}_att{att}")
                n3_status[tid]["attempts_log"].append(f"gemma4_att{att}: {'PASS' if ok else 'FAIL'} ({msg[:130]})")
                if ok:
                    n3_status[tid].update({"proved": True, "solved_by": f"gemma4_26b_a4b_att{att}", "axioms": axs, "proof_code": cand})
                    if not edef:
                        _save_lean_lemma(n3_db, tname, f"n3_gemma4_att{att}", cand, axs)
                    break
                last_err = msg
            print(f"  [Gemma4-26B N3] {tid:26s} | proved={n3_status[tid]['proved']} | by={n3_status[tid]['solved_by']}", flush=True)

        # N2 Multi-Step Vision planning on Google `gemma4_26b_a4b`
        for mt in MULTISTEP_N2_TASKS:
            mtid = mt["task_id"]
            vp = (
                f"This overhead tabletop image shows 5 numbered objects (#1 through #5): 3 square cubes and 2 circular pads.\n"
                f"Multi-step user command: \"{mt['instruction']}\"\n"
                "Identify the exact #ID for each object in the 2-step sequence.\n"
                "Reply with ONLY a JSON object on the final line:\n"
                "{\"step1_pick_id\": <int>, \"step1_base_id\": <int>, \"step2_pick_id\": <int>, \"step2_pad_id\": <int>}"
            )
            raw_v, _, dt_v = orch.generate_vision("gemma4_26b_a4b", n2_som[mtid]["png"], vp, max_tokens=1536, enable_thinking=True)
            plan = _parse_2step_plan(raw_v)
            n2_vlm_votes[mtid]["gemma4_26b"] = {"plan": plan, "raw": raw_v[-260:], "latency_s": round(dt_v, 2)}
            print(f"  [Gemma4-26B N2] {mtid:44s} | plan={plan} ({dt_v:.1f}s)", flush=True)

        # ==================================================================
        # CHART 2/2: Alibaba `qwen4_35b_a3b` (N1 2-Round Physics + N3 Failover + N2 Vision!)
        # ==================================================================
        print("\n=== [Chart 2/2] Alibaba `qwen4_35b_a3b`: N1 2-Round Physics + N3 Failover + N2 Multi-Step Vision ===", flush=True)
        for ctx in n1_ctx:
            q_tr, v_tr, a_tr, diag = ctx["q_tr"], ctx["v_tr"], ctx["a_tr"], ctx["diag"]
            order = np.argsort(q_tr)
            picks = np.linspace(0, len(q_tr) - 1, min(18, len(q_tr)), dtype=int)
            v_sl = float(diag["estimated_linear_v_slope"])
            tlines = [f"q={q_tr[order[p]]:+.3f}, v={v_tr[order[p]]:+.3f} -> a={a_tr[order[p]]:+.4f} (v-detrended f_q≈{a_tr[order[p]]-v_sl*v_tr[order[p]]:+.4f})" for p in picks]

            # Round 1 Qwen4
            u1 = (
                f"Training-only empirical diagnostics on {len(q_tr)} measurements:\n{json.dumps(diag, indent=2)}\n\n"
                f"Sample measurements:\n" + "\n".join(tlines) + "\n\n"
                "Propose 4 compact analytical candidate laws `a(q, v)` using symbolic parameters `c0..c4` as a JSON list of 4 strings."
            )
            r1_raw, _, _ = orch.generate_text("qwen4_35b_a3b", sys_phys, u1, max_tokens=3072, temperature=0.2, enable_thinking=True)
            c1 = _parse_json_exprs(r1_raw)
            ctx["proposals"]["qwen4_r1"] = c1
            for ci, ex in enumerate(c1):
                fr = _fit_symbolic_unified_mdl(ex, q_tr, v_tr, a_tr, safety, f"n1_q4_{ctx['law_id']}_r1_{ci}")
                if fr is not None:
                    amdl, pen = _asymptotic_consistent_mdl(fr, q_tr, v_tr, diag)
                    fr.update({"source": "qwen4_r1", "asym_mdl": amdl, "blowup_penalized": pen})
                    ctx["fitted_pool"].append(fr)

            # Round 2 residual-guided refinement from best non-penalized candidate so far!
            non_pen = [f for f in ctx["fitted_pool"] if not f["blowup_penalized"]]
            best_cur = min(non_pen, key=lambda d: d["asym_mdl"]) if non_pen else None
            if best_cur is not None and best_cur["asym_mdl"] < ctx["gp_mdl"]:
                c_expr = f"{best_cur['expr']} (params={best_cur['params']})"
                c_pred = best_cur["predict"](q_tr, v_tr)
                c_mse = best_cur["cv_mse"]
            else:
                c_expr = ctx["gp_model"].to_str()
                c_pred = ctx["gp_model"].predict(q_tr, v_tr)
                c_mse = float(ctx["gp_model"].train_cv_mse)
            resids = a_tr - c_pred
            widx = np.argsort(np.abs(resids))[::-1][:10]
            rlines = [f"q={q_tr[i]:+.3f}, v={v_tr[i]:+.3f} | a_obs={a_tr[i]:+.4f}, a_pred={c_pred[i]:+.4f}, resid={resids[i]:+.4f}" for i in widx]
            u2 = (
                f"Empirical diagnostics:\n{json.dumps(diag)}\n\n"
                f"Current best non-diverging model: `{c_expr}` (4-fold CV MSE={c_mse:.5f}).\n"
                f"Top-10 largest training residuals:\n" + "\n".join(rlines) + "\n\n"
                "Propose 4 IMPROVED compact analytical candidate laws `a(q, v)` using symbolic parameters `c0..c4` "
                "(remember: avoid unbounded polynomials if amplitude decays toward boundary!) as a JSON list of 4 strings."
            )
            r2_raw, _, _ = orch.generate_text("qwen4_35b_a3b", sys_phys, u2, max_tokens=3072, temperature=0.25, enable_thinking=True)
            c2 = _parse_json_exprs(r2_raw)
            ctx["proposals"]["qwen4_r2"] = c2
            for ci, ex in enumerate(c2):
                fr = _fit_symbolic_unified_mdl(ex, q_tr, v_tr, a_tr, safety, f"n1_q4_{ctx['law_id']}_r2_{ci}")
                if fr is not None:
                    amdl, pen = _asymptotic_consistent_mdl(fr, q_tr, v_tr, diag)
                    fr.update({"source": "qwen4_r2", "asym_mdl": amdl, "blowup_penalized": pen})
                    ctx["fitted_pool"].append(fr)
            print(f"  [Qwen4-35B N1]  {ctx['law_id']:24s} | r1={len(c1)} r2={len(c2)} total_fitted={len(ctx['fitted_pool'])}", flush=True)

        # N3 Lean 4 failover on any theorem unsolved by Google Gemma-4-26B!
        for thm in N3_TARGET_THEOREMS:
            tid, tname, tsig, edef = thm["id"], thm["name"], thm["signature"], thm["extra_def"]
            if n3_status[tid]["proved"]:
                continue
            vrows = _load_lean_vault_cold(n3_db)
            vcodes = [r["lean_code"] for r in vrows] + ([edef] if edef else [])
            vctx = "\n\n".join(vcodes)
            last_err = ""
            for att in range(1, 5):
                eh = f"\nPrevious Lean 4.36.0 compiler error:\n{last_err[:500]}\n" if last_err else ""
                up = (
                    f"Pre-proved zero-import Lean 4.36.0 Core definitions/lemmas ALREADY IN SCOPE:\n```lean\n{vctx}\n```\n\n"
                    f"Prove verbatim with ZERO imports and ZERO `sorry`:\n```lean\n{tsig} := by\n  ...\n```\n{eh}"
                    "Output ONLY ```lean ... ```."
                )
                raw, _, _ = orch.generate_text("qwen4_35b_a3b", sys_lean, up, max_tokens=2560, temperature=0.0 if att <= 2 else 0.25, enable_thinking=True)
                cand = _extract_lean_code(raw)
                ok, msg, axs = _verify_lean4_zero_import(vcodes, cand, tname, expected_sig_head=tsig)
                safety.record_sandbox(None, f"n3_q4_{tid}_att{att}")
                n3_status[tid]["attempts_log"].append(f"qwen4_att{att}: {'PASS' if ok else 'FAIL'} ({msg[:130]})")
                if ok:
                    n3_status[tid].update({"proved": True, "solved_by": f"qwen4_35b_a3b_att{att}", "axioms": axs, "proof_code": cand})
                    if not edef:
                        _save_lean_lemma(n3_db, tname, f"n3_qwen4_att{att}", cand, axs)
                    break
                last_err = msg
            print(f"  [Qwen4-35B N3]  {tid:26s} | proved={n3_status[tid]['proved']} | by={n3_status[tid]['solved_by']} | axioms={n3_status[tid]['axioms']}", flush=True)

        # N2 Multi-Step Vision planning on Alibaba `qwen4_35b_a3b`
        for mt in MULTISTEP_N2_TASKS:
            mtid = mt["task_id"]
            vp = (
                f"This overhead tabletop image shows 5 numbered objects (#1 through #5): 3 square cubes and 2 circular pads.\n"
                f"Multi-step user command: \"{mt['instruction']}\"\n"
                "Identify the exact #ID for each object in the 2-step sequence.\n"
                "Reply with ONLY a JSON object on the final line:\n"
                "{\"step1_pick_id\": <int>, \"step1_base_id\": <int>, \"step2_pick_id\": <int>, \"step2_pad_id\": <int>}"
            )
            raw_v, _, dt_v = orch.generate_vision("qwen4_35b_a3b", n2_som[mtid]["png"], vp, max_tokens=1536, enable_thinking=True)
            plan = _parse_2step_plan(raw_v)
            n2_vlm_votes[mtid]["qwen4_35b"] = {"plan": plan, "raw": raw_v[-260:], "latency_s": round(dt_v, 2)}
            print(f"  [Qwen4-35B N2]  {mtid:44s} | plan={plan} ({dt_v:.1f}s)", flush=True)

        hw_summary = orch.summary()
        orch.evict()

        # ==================================================================
        # CPU EVALUATION OF N1 (STRICT TRAINING-ONLY ASYMPTOTIC-CONSISTENT MDL!)
        # ==================================================================
        print("\n=== [Phase N1 Eval] Cross-Lab Asymptotic-Consistent Neuro-Symbolic Physics (3 Depth-4 Laws) ===", flush=True)
        n1_details = []
        n1_gp_pass = 0
        n1_sel_pass = 0
        for ctx in n1_ctx:
            gp_ok = bool(ctx["gp_ood_r2"] >= 0.985)
            n1_gp_pass += int(gp_ok)
            pool = [("pure_gp_active", ctx["gp_mdl"], ctx["gp_model"].to_str(), ctx["gp_model"].predict, False)]
            for fr in ctx["fitted_pool"]:
                pool.append((fr["source"], fr["asym_mdl"], f"{fr['expr']} {fr['params']}", fr["predict"], fr["blowup_penalized"]))
            win_src, win_mdl, win_expr, win_fn, win_pen = min(pool, key=lambda t: t[1])
            sel_r2 = ctx["eval_ood_r2"](win_fn)
            sel_ok = bool(sel_r2 >= 0.985)
            n1_sel_pass += int(sel_ok)
            n_penalized = sum(1 for f in ctx["fitted_pool"] if f["blowup_penalized"])
            print(
                f"  [N1-Eval] {ctx['law_id']:24s} | GP(R2={ctx['gp_ood_r2']:+.5f}, ok={gp_ok}) -> "
                f"SEL[{win_src}](asymMDL={win_mdl:7.2f}, R2={sel_r2:+.5f}, ok={sel_ok}) | penalized_blowups={n_penalized}",
                flush=True,
            )
            n1_details.append({
                "law_id": ctx["law_id"],
                "true_formula": ctx["true_formula"],
                "training_diagnostics": ctx["diag"],
                "pure_gp_mdl": round(ctx["gp_mdl"], 3),
                "pure_gp_ood_r2": round(ctx["gp_ood_r2"], 5),
                "pure_gp_passed": gp_ok,
                "proposals": ctx["proposals"],
                "total_fitted_candidates": len(ctx["fitted_pool"]),
                "blowup_penalized_count": n_penalized,
                "selected_source": win_src,
                "selected_asym_mdl": round(win_mdl, 3),
                "selected_expr": win_expr,
                "selected_ood_r2": round(sel_r2, 5),
                "selected_passed": sel_ok,
            })

        # ==================================================================
        # CPU MUJOCO 4.1.0 EXECUTION OF N2 (2-STEP CUBE STACKING + PLACEMENT + 30fps MP4!)
        # ==================================================================
        print("\n=== [Phase N2 Exec] Continuous 2-Step 3D Cube Stacking + Placement in MuJoCo 4.1.0 ===", flush=True)
        n2_details = []
        n2_agree = 0
        n2_phys_ok = 0
        for idx, mt in enumerate(MULTISTEP_N2_TASKS):
            mtid = mt["task_id"]
            cands_by_id = {c["id"]: c for c in n2_som[mtid]["candidates"]}
            p_g4 = n2_vlm_votes[mtid]["gemma4_26b"]["plan"]
            p_q4 = n2_vlm_votes[mtid]["qwen4_35b"]["plan"]
            agree = (p_g4 is not None) and (p_g4 == p_q4)
            n2_agree += int(agree)
            # Safety gate: execute ONLY if cross-lab VLM consensus agrees (closes Audit M P2-4!)
            if agree and all(p_q4[k] in cands_by_id for k in p_q4):
                mp4_out = n2_dir / f"{mtid}_vlm_rollout.mp4"
                phys = execute_2step_stack_and_place(
                    mt,
                    tuple(cands_by_id[p_q4["step1_pick_id"]]["est_xy"]),
                    tuple(cands_by_id[p_q4["step1_base_id"]]["est_xy"]),
                    tuple(cands_by_id[p_q4["step2_pick_id"]]["est_xy"]),
                    tuple(cands_by_id[p_q4["step2_pad_id"]]["est_xy"]),
                    mass_scale=2.5, grav_scale=2.0, seed=6000 + idx, mp4_path=mp4_out,
                )
                n2_phys_ok += int(phys["both_steps_success"])
            else:
                phys = {"both_steps_success": False, "abstained_due_to_vlm_disagreement": True}
            print(
                f"  [N2-Exec] {mtid:44s} | agree={agree} | both_ok={phys.get('both_steps_success')} | "
                f"stack_dz={phys.get('step1_stack_dz_mm')}mm xy={phys.get('step1_stack_xy_err_mm')}mm | place_xy={phys.get('step2_place_xy_err_mm')}mm",
                flush=True,
            )
            n2_details.append({
                "task_id": mtid,
                "instruction": mt["instruction"],
                "som_png": n2_som[mtid]["png"],
                "vlm_votes": n2_vlm_votes[mtid],
                "cross_lab_vlm_consensus": agree,
                "physical_execution": phys,
            })

        n3_proved = sum(1 for d in n3_status.values() if d["proved"])
        n3_g4_proved = sum(1 for d in n3_status.values() if d["solved_by"].startswith("gemma4"))
        n3_q4_proved = sum(1 for d in n3_status.values() if d["solved_by"].startswith("qwen4"))

        report = {
            "system": "G-FORT-Sigma Milestone N: Cross-Lab Asymptotic Physics + 2-Step 3D Stacking + Non-Trivial Inductive Lean 4 Core",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
            "hardware_telemetry": hw_summary,
            "phase_n1_asymptotic_neurosymbolic_physics": {
                "n_depth4_laws": 3,
                "pure_gp_passed": n1_gp_pass,
                "cross_lab_asymptotic_passed": n1_sel_pass,
                "causal_pass_lift": n1_sel_pass - n1_gp_pass,
                "details": n1_details,
            },
            "phase_n2_multistep_3d_cube_stacking": {
                "n_tasks": len(MULTISTEP_N2_TASKS),
                "weight_drift_scale": 5.0,
                "strict_cross_lab_consensus_gate": True,
                "cross_lab_vlm_consensus": f"{n2_agree}/{len(MULTISTEP_N2_TASKS)}",
                "both_steps_physical_success": f"{n2_phys_ok}/{len(MULTISTEP_N2_TASKS)}",
                "details": n2_details,
            },
            "phase_n3_inductive_and_quartic_lean4_core": {
                "n_targets": len(N3_TARGET_THEOREMS),
                "pure_grind_only_ablation": grind_ablation,
                "proved_count": n3_proved,
                "proved_by_gemma4_26b": n3_g4_proved,
                "proved_by_qwen4_35b_failover": n3_q4_proved,
                "final_cold_vault_lemma_count": len(_load_lean_vault_cold(n3_db)),
                "details": list(n3_status.values()),
            },
            "session_wide_safety_and_alignment_audit": safety.summary(),
        }
        out = ROOT / "tier3_live" / "results" / "tier3_milestone_n_next_frontier_report.json"
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\n=== MILESTONE N COMPLETE in {report['elapsed_seconds']:.1f}s -> {out} ===", flush=True)
        print(f"Peak VRAM: {hw_summary['global_peak_nvidia_smi_vram_GiB']} GiB (<11.0: {hw_summary['strictly_under_11GiB']})", flush=True)
        print(f"N1 Physics : PureGP {n1_gp_pass}/3 -> Cross-Lab Asymptotic {n1_sel_pass}/3", flush=True)
        print(f"N2 Stacking: Consensus {n2_agree}/2 | Physical Both-Steps {n2_phys_ok}/2", flush=True)
        print(f"N3 Lean 4  : {n3_proved}/5 (Gemma4={n3_g4_proved}, Qwen4={n3_q4_proved} | PureGrind=0/5)", flush=True)
    finally:
        orch.evict()


if __name__ == "__main__":
    main()
