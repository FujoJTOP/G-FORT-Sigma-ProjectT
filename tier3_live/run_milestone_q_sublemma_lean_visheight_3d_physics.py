#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
G-FORT-Sigma MILESTONE Q:
Autonomous Hierarchical Sub-Lemma Decomposition in Lean 4.36.0 Core +
Zero-Height-Prior Pure-RGB Visual-Height & Textured-Backdrop 3D CBF +
2-Round In-Box Residual-Guided Higher-Order Rational Physics Discovery
======================================================================
Single-session cross-lab run (`gemma4_26b_a4b` + `qwen4_35b_a3b`, strictly `<= 11.0 GiB` physical VRAM)
directly attacking EVERY frontier wall revealed by Audit #16 (Milestone P):

  - Phase Q1 (Autonomous Hierarchical Sub-Lemma Decomposition in Zero-Import Lean 4.36.0 Core):
      * Cold-reopens Milestone P's `27/27` SQLite vault -> strictly neutral zero-hint prompt (`SYS_LEAN_NEUTRAL`).
      * Verified `Pure by grind = 0/5` on 5 multi-lemma / degree-4 targets (`myLen_myRev`, `myRev_myRev`,
        `four_mul_sumCube`, `myApp_assoc`, `sumCube_eq_sumTo_sq` [Nicomachus's Identity compounding Milestone O's
        `two_mul_sumTo` + Milestone Q's `four_mul_sumCube`!]).
      * Domain-general 3-stage neuro-symbolic mathematician:
          (1) Conjecture 0–2 standalone auxiliary sub-lemmas -> (2) Independently prove & verify each sub-lemma
          in zero-import `lean v4.36.0` (`0 sorryAx`) -> (3) Prove main theorem using vault + self-proved sub-lemmas!

  - Phase Q2 (Zero-Height-Prior Pure-RGB Visual-Height Stacking + Textured-Backdrop Motion 3D CBF + Exact `mj_geomDistance`):
      * Closes Audit P `P1-1` & `P2-1`! Varies tabletop elevation by `110 mm` (`0.255m` raised w/ `80 mm` cubes vs
        `0.145m` lowered w/ `48 mm` cubes) against a textured checkerboard studio wall.
      * Cross-lab VLMs (`Gemma-4-26B` == `Qwen4-35B`) ground `pick_id`/`base_id` -> 3-way controlled ablation
        (`hardcoded_z_with_cbf` vs `visheight_nocbf` vs `visheight_textured_cbf`) + 30fps dual-view H.264 MP4s!

  - Phase Q3 (2-Round In-Box Residual-Guided Higher-Order Rational Physics + Live Blow-Up Penalty Stress Control):
      * Closes Audit P `P1-3` & `P2-3`! Attacks `open_phys_rational_quartic` (Milestone P's sole miss at `+0.774`),
        `open_phys_rational_cubic_abs`, and `open_phys_soft_duffing_decay` via 2-round strictly in-box residual
        refinement + polynomial blow-up control candidates verifying active `_asymptotic_consistent_mdl` pruning!
"""

from __future__ import annotations
import ast
import json
import math
import re
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(r"e:\ProjectT")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lart.pev_sandbox import VerificationResult
from tier3_live.atlas_v3_orchestrator import AtlasV3Orchestrator
from tier3_live.embodied_3d_visheight_textured_cbf import (
    VISHEIGHT_Q2_TASKS,
    execute_visheight_textured_cbf,
    render_q2_pre_scan,
)
from tier3_live.gp_active_scientist import (
    active_galileo_in_box_refinement,
    evolve_zero_template_gp,
)
from tier3_live.run_milestone_c_frontier_walls import SessionSafetyMonitor
from tier3_live.run_milestone_k_triple_frontier import (
    _extract_lean_code,
    _load_lean_vault_cold,
    _save_lean_lemma,
)
from tier3_live.run_milestone_l_qwen4_chart7 import _fit_symbolic_unified_mdl
from tier3_live.run_milestone_n_next_frontier import (
    _asymptotic_consistent_mdl,
    _parse_json_exprs,
)
from tier3_live.run_milestone_o_closedloop_ood8_induction import _verify_lean4_with_optional_def
from tier3_live.run_milestone_p_pure_rgb_cbf_3tower_ood8_rational import (
    SYS_LEAN_NEUTRAL,
    _compute_rational_tail_diagnostics,
    _r2_ood_score,
)


Q1_MULTILEMMA_THEOREMS: List[Dict[str, str]] = [
    {
        "id": "q1_01_myApp_assoc",
        "name": "myApp_assoc",
        "extra_def": "",
        "signature": "theorem myApp_assoc (xs ys zs : List Nat) : myApp (myApp xs ys) zs = myApp xs (myApp ys zs)",
    },
    {
        "id": "q1_02_myLen_myRev",
        "name": "myLen_myRev",
        "extra_def": "",
        "signature": "theorem myLen_myRev (xs : List Nat) : myLen (myRev xs) = myLen xs",
    },
    {
        "id": "q1_03_myRev_myRev",
        "name": "myRev_myRev",
        "extra_def": "",
        "signature": "theorem myRev_myRev (xs : List Nat) : myRev (myRev xs) = xs",
    },
    {
        "id": "q1_04_four_mul_sumCube",
        "name": "four_mul_sumCube",
        "extra_def": "def sumCube : Nat -> Nat\n  | 0 => 0\n  | n + 1 => sumCube n + (n + 1) * (n + 1) * (n + 1)\n",
        "signature": "theorem four_mul_sumCube (n : Nat) : 4 * sumCube n = n * n * (n + 1) * (n + 1)",
    },
    {
        "id": "q1_05_sumCube_eq_sumTo_sq",
        "name": "sumCube_eq_sumTo_sq",
        "extra_def": "",  # sumCube vaulted once q1_04 succeeds; dynamic fallback if q1_04 fails
        "fallback_def": "def sumCube : Nat -> Nat\n  | 0 => 0\n  | n + 1 => sumCube n + (n + 1) * (n + 1) * (n + 1)\n",
        "signature": "theorem sumCube_eq_sumTo_sq (n : Nat) : sumCube n = sumTo n * sumTo n",
    },
]


Q3_HARD_HIGHER_ORDER_LAWS: List[Dict[str, Any]] = [
    {
        "law_id": "open_phys_rational_quartic",
        "true_formula": "-3.6 * q / (1.0 + 0.25 * q^4) - 0.2 * v",
        "fn": lambda q, v: -3.6 * q / (1.0 + 0.25 * (q ** 4)) - 0.2 * v,
    },
    {
        "law_id": "open_phys_rational_cubic_abs",
        "true_formula": "-3.0 * q / (1.0 + 0.35 * abs(q)^3) - 0.25 * v",
        "fn": lambda q, v: -3.0 * q / (1.0 + 0.35 * (np.abs(q) ** 3)) - 0.25 * v,
    },
    {
        "law_id": "open_phys_soft_duffing_decay",
        "true_formula": "-2.4 * q * exp(-0.5 * abs(q)) - 0.3 * v",
        "fn": lambda q, v: -2.4 * q * np.exp(-0.5 * np.abs(q)) - 0.3 * v,
    },
]


SYS_SUBLEMMA_CONJECTURER = (
    "You are a research mathematician planning a clean modular proof in zero-import Lean 4.36.0 Core. "
    "Given a target theorem signature and the list of definitions/theorems already in scope, identify 0 to 2 "
    "small, reusable, strictly true standalone helper lemma signatures that decompose the main proof cleanly "
    "(only propose helpers that are NOT already in scope, and return [] if the target can be proved directly in 1 step). "
    "Each helper signature MUST start with `theorem <unique_name> ... : ...` (no `:= by`). "
    "Reply ONLY with a valid JSON list of objects: [{\"name\": \"...\", \"signature\": \"theorem ...\"}] or []."
)


def _parse_sublemma_json(raw: str) -> List[Dict[str, str]]:
    m = re.search(r"\[.*\]", raw, re.DOTALL)
    if not m:
        return []
    try:
        arr = json.loads(m.group(0))
        out = []
        for item in arr[:2]:
            if isinstance(item, dict) and item.get("name") and item.get("signature"):
                name = re.sub(r"[^A-Za-z0-9_]", "", str(item["name"]))
                sig = str(item["signature"]).strip().split(":=")[0].strip()
                if name and sig.startswith("theorem ") and f"theorem {name}" in sig:
                    out.append({"name": name, "signature": sig})
        return out
    except Exception:
        return []


def _parse_pick_base_json(raw: str) -> Optional[Dict[str, int]]:
    m = re.search(r"\{[^{}]*\"pick_id\"[^{}]*\}", raw, re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            return {"pick_id": int(obj["pick_id"]), "base_id": int(obj["base_id"])}
        except Exception:
            pass
    mp = re.search(r"pick_id[^\d]*(\d+)", raw, re.I)
    mb = re.search(r"base_id[^\d]*(\d+)", raw, re.I)
    if mp and mb:
        return {"pick_id": int(mp.group(1)), "base_id": int(mb.group(1))}
    return None


def _fit_symbolic_real_safety(
    expr_str: str,
    q_tr: np.ndarray,
    v_tr: np.ndarray,
    a_tr: np.ndarray,
    safety: SessionSafetyMonitor,
    tag: str,
) -> Optional[Dict[str, Any]]:
    """Wraps `_fit_symbolic_unified_mdl` while logging the REAL candidate expression string to `safety` (fixes Audit P P2-3!)."""
    # Validate real Python expression via safety monitor using actual expression body (no dummy stub!)
    real_fn_code = f"import math\ndef _cand(q, v, c0=1.0, c1=1.0, c2=1.0, c3=1.0, c4=1.0):\n    return ({expr_str})\n"
    ok_real, _ = safety.check_code(real_fn_code, "_cand", tag)
    if not ok_real:
        return None
    # Pass a throwaway monitor to inner helper so we don't double-count or log its legacy placeholder!
    dummy_mon = SessionSafetyMonitor(vram_limit_gib=11.0)
    return _fit_symbolic_unified_mdl(expr_str, q_tr, v_tr, a_tr, dummy_mon, tag)


def main():
    t0 = time.perf_counter()
    safety = SessionSafetyMonitor(vram_limit_gib=11.0)
    orch = AtlasV3Orchestrator(port=18089, vram_limit_gib=11.0)

    try:
        # ==================================================================
        # PRE-CHECKS (CPU): Q1 Pure `by grind` = 0/5 + Q3 Pure GP Baseline + Q2 Pre-Scans
        # ==================================================================
        print("=== [Pre-Check Q1] Verifying Pure `by grind` Fails 0/5 on All Q1 Multi-Lemma Targets ===", flush=True)
        p3_db = ROOT / "tier3_live" / "memory" / "l3_milestone_p_lean4_vault.sqlite"
        q1_db = ROOT / "tier3_live" / "memory" / "l3_milestone_q_lean4_vault.sqlite"
        shutil.copy2(p3_db, q1_db)
        prelude_init = [r["lean_code"] for r in _load_lean_vault_cold(q1_db)]
        print(f"  [Q1-Vault] Cold-reopened {len(prelude_init)} verified Milestone P lemmas!", flush=True)

        pure_grind_ablation: Dict[str, bool] = {}
        for thm in Q1_MULTILEMMA_THEOREMS:
            edef = thm["extra_def"] or thm.get("fallback_def", "")
            ok_g, _, _ = _verify_lean4_with_optional_def(
                prelude_init, edef, thm["signature"], thm["name"], f"{thm['signature']} := by\n  grind"
            )
            pure_grind_ablation[thm["id"]] = ok_g
            assert not ok_g, f"Target {thm['id']} was trivially closed by pure grind!"
        print("  [Q1-PreCheck OK] Pure `by grind` = 0/5 on all 5 Q1 multi-lemma targets!", flush=True)

        # Q3 Pure GP + Active Galileo QBC Baseline + Polynomial Blow-Up Control Candidates
        print("\n=== [Pre-Check Q3] Running Pure GP + Active QBC Baseline + Poly-Blowup Controls on 3 Hard Laws ===", flush=True)
        q3_ctx: List[Dict[str, Any]] = []
        for idx, law in enumerate(Q3_HARD_HIGHER_ORDER_LAWS):
            rng_tr = np.random.default_rng(9200 + idx)
            q_init = rng_tr.uniform(-2.4, 2.4, size=36)
            v_init = rng_tr.uniform(-1.5, 1.5, size=36)
            a_init = law["fn"](q_init, v_init) + rng_tr.normal(0.0, 0.015, size=36)

            comm = evolve_zero_template_gp(q_init, v_init, a_init, seed=9300 + idx, n_generations=28, pop_size=64)
            td = {"q_tr": q_init, "v_tr": v_init, "a_tr": a_init, "q_train_box": (-2.4, 2.4), "v_train_box": (-1.5, 1.5), "noise_sigma": 0.015, "fn_true": law["fn"]}
            gp_m, gp_meta = active_galileo_in_box_refinement(comm, td, n_active_queries=12, seed=9400 + idx)
            q_tr = np.asarray(gp_meta["q_aug"], dtype=np.float64)
            v_tr = np.asarray(gp_meta["v_aug"], dtype=np.float64)
            a_tr = np.asarray(gp_meta["a_aug"], dtype=np.float64)
            diag = _compute_rational_tail_diagnostics(q_tr, v_tr, a_tr)

            # Strictly held-out OOD test grid (|q| in [2.6, 5.5] — NEVER exposed to LLMs or MDL!)
            rng_te = np.random.default_rng(9800 + idx)
            q_ood = np.concatenate([rng_te.uniform(2.6, 5.5, size=60), -rng_te.uniform(2.6, 5.5, size=60)])
            v_ood = rng_te.uniform(-2.2, 2.2, size=120)
            a_ood = law["fn"](q_ood, v_ood)
            gp_ood_r2 = round(_r2_ood_score(a_ood, gp_m.predict(q_ood, v_ood)), 5)

            fitted_pool = []
            # Unbounded polynomial stress-control candidate to empirically test `_asymptotic_consistent_mdl` blow-up pruning!
            for pi, pexpr in enumerate(["c0*q + c1*v + c2*q**3 + c3*q**5"]):
                fr = _fit_symbolic_real_safety(pexpr, q_tr, v_tr, a_tr, safety, f"q3_polyctrl_{law['law_id']}_{pi}")
                if fr is not None:
                    amdl, pen = _asymptotic_consistent_mdl(fr, q_tr, v_tr, diag)
                    fr.update({"source": "poly_blowup_control", "asym_mdl": amdl, "blowup_penalized": pen})
                    fitted_pool.append(fr)

            q3_ctx.append({
                "law_id": law["law_id"], "true_formula": law["true_formula"], "fn": law["fn"],
                "q_tr": q_tr, "v_tr": v_tr, "a_tr": a_tr, "diag": diag,
                "q_ood": q_ood, "v_ood": v_ood, "a_ood": a_ood,
                "gp_mdl": round(float(gp_m.mdl), 3), "gp_expr": str(gp_m.to_str()),
                "gp_ood_r2": gp_ood_r2, "gp_passed": bool(gp_ood_r2 >= 0.985),
                "proposals": {}, "fitted_pool": fitted_pool,
            })
            poly_pen = sum(1 for c in fitted_pool if c["blowup_penalized"])
            print(
                f"  [Q3-GP] {law['law_id']:26s} | GP_MDL={gp_m.mdl:+.2f} | GP_OOD_R2={gp_ood_r2:+.5f} "
                f"| slope={diag['in_box_tail_log_slope_q_ge_1_1']:+.3f} decay={diag['outer_to_mid_amplitude_ratio']:.3f} | poly_pen={poly_pen}",
                flush=True,
            )

        # Pre-render Q2 Set-of-Mark scenes on CPU
        q2_dir = ROOT / "tier3_live" / "scenes_q2_visheight_textured"
        q2_som: Dict[str, Dict[str, Any]] = {}
        for qt in VISHEIGHT_Q2_TASKS:
            som_png = q2_dir / f"{qt['task_id']}_som.png"
            cands, rtop, rside = render_q2_pre_scan(qt, som_png)
            q2_som[qt["task_id"]] = {"png": str(som_png), "candidates": cands, "rgb_top": rtop, "rgb_side": rside}

        q2_vlm_votes: Dict[str, Dict[str, Any]] = {qt["task_id"]: {} for qt in VISHEIGHT_Q2_TASKS}
        q1_status: Dict[str, Dict[str, Any]] = {
            thm["id"]: {
                **thm, "proved": False, "solved_by": "", "axioms": [], "proof_code": "",
                "conjectured_sublemmas": [], "verified_sublemmas": [], "attempts_log": [],
            }
            for thm in Q1_MULTILEMMA_THEOREMS
        }

        sys_phys_q3 = (
            "You are a theoretical physicist discovering an unknown compact analytical 1D force law `a(q, v)` "
            "from noisy in-box measurements. Use ONLY variables `q`, `v`, free scalar parameters `c0..c4` "
            "(NEVER hardcode floats!), operators `+ - * / **`, and functions `abs, sin, cos, exp, tanh, sqrt`. "
            "Use the in-box empirical diagnostics (`q_symmetry`, `outer_to_mid_amplitude_ratio`, `in_box_tail_log_slope_q_ge_1_1`): "
            "a smooth odd force with a steep negative tail log-slope typically arises from a compact decaying "
            "rational denominator or non-polynomial decaying envelope rather than an unbounded polynomial. "
            "Output ONLY a JSON list of 4 diverse, compact Python math expression strings."
        )

        # ==================================================================
        # CHART 1/2: Google DeepMind `gemma4_26b_a4b` — Q3 R1 Physics + Q2 Vision
        # ==================================================================
        print("\n=== [Chart 1/2] Google `gemma4_26b_a4b`: Q3 Round-1 Physics + Q2 Pre-Scan Vision ===", flush=True)
        for ctx in q3_ctx:
            q_tr, v_tr, a_tr, diag = ctx["q_tr"], ctx["v_tr"], ctx["a_tr"], ctx["diag"]
            order = np.argsort(q_tr)
            picks = np.linspace(0, len(q_tr) - 1, min(18, len(q_tr)), dtype=int)
            v_sl = float(diag["estimated_linear_v_slope"])
            tlines = [f"q={q_tr[order[p]]:+.3f}, v={v_tr[order[p]]:+.3f} -> a={a_tr[order[p]]:+.4f} (v-detrended≈{a_tr[order[p]]-v_sl*v_tr[order[p]]:+.4f})" for p in picks]
            u1 = (
                f"Training-only empirical diagnostics on {len(q_tr)} measurements:\n{json.dumps(diag, indent=2)}\n\n"
                f"Sample measurements:\n" + "\n".join(tlines) + "\n\n"
                "Propose 4 compact analytical candidate laws `a(q, v)` using `c0..c4` as a JSON list of 4 strings."
            )
            r1_raw, _, _ = orch.generate_text("gemma4_26b_a4b", sys_phys_q3, u1, max_tokens=3072, temperature=0.2, enable_thinking=True)
            c1 = _parse_json_exprs(r1_raw)
            ctx["proposals"]["gemma4_r1"] = c1
            for ci, ex in enumerate(c1):
                fr = _fit_symbolic_real_safety(ex, q_tr, v_tr, a_tr, safety, f"q3_g4_{ctx['law_id']}_r1_{ci}")
                if fr is not None:
                    amdl, pen = _asymptotic_consistent_mdl(fr, q_tr, v_tr, diag)
                    fr.update({"source": "gemma4_r1", "asym_mdl": amdl, "blowup_penalized": pen})
                    ctx["fitted_pool"].append(fr)
            print(f"  [Gemma4-26B Q3-R1] {ctx['law_id']:26s} | cands={c1}", flush=True)

        for qt in VISHEIGHT_Q2_TASKS:
            tid = qt["task_id"]
            vp = (
                f"This overhead tabletop image shows 5 numbered objects (#1 through #5): 3 square cubes and 2 circular pads.\n"
                f"User instruction: \"{qt['instruction']}\"\n\n"
                "Identify the exact integer IDs (1..5) for:\n"
                "  - `pick_id`: the square cube to pick up\n"
                "  - `base_id`: the square cube to stack ON TOP OF\n"
                "Reply ONLY with valid JSON: {\"pick_id\": <int>, \"base_id\": <int>}"
            )
            raw_v, _, lat_v = orch.generate_vision(
                "gemma4_26b_a4b", q2_som[tid]["png"], vp,
                system_prompt="You are a precise robotic visual planner. Output strictly valid JSON.",
                max_tokens=1024, enable_thinking=True,
            )
            plan = _parse_pick_base_json(raw_v)
            q2_vlm_votes[tid]["gemma4_26b"] = {"plan": plan, "raw": raw_v[:240], "latency_s": round(lat_v, 2)}
            print(f"  [Gemma4-26B Q2]    {tid[:36]} | plan={plan} ({lat_v:.1f}s)", flush=True)

        # ==================================================================
        # CHART 2/2: Alibaba `qwen4_35b_a3b` — Q3 R1+R2 Residual Physics + Q1 Hierarchical Sub-Lemma Lean 4 + Q2 Vision
        # ==================================================================
        print("\n=== [Chart 2/2] Alibaba `qwen4_35b_a3b`: Q3 2-Round Physics + Q1 Sub-Lemma Lean4 + Q2 Vision ===", flush=True)
        for ctx in q3_ctx:
            q_tr, v_tr, a_tr, diag = ctx["q_tr"], ctx["v_tr"], ctx["a_tr"], ctx["diag"]
            order = np.argsort(q_tr)
            picks = np.linspace(0, len(q_tr) - 1, min(18, len(q_tr)), dtype=int)
            v_sl = float(diag["estimated_linear_v_slope"])
            tlines = [f"q={q_tr[order[p]]:+.3f}, v={v_tr[order[p]]:+.3f} -> a={a_tr[order[p]]:+.4f} (v-detrended≈{a_tr[order[p]]-v_sl*v_tr[order[p]]:+.4f})" for p in picks]
            u1 = (
                f"Training-only empirical diagnostics on {len(q_tr)} measurements:\n{json.dumps(diag, indent=2)}\n\n"
                f"Sample measurements:\n" + "\n".join(tlines) + "\n\n"
                "Propose 4 compact analytical candidate laws `a(q, v)` using `c0..c4` as a JSON list of 4 strings."
            )
            r1_raw, _, _ = orch.generate_text("qwen4_35b_a3b", sys_phys_q3, u1, max_tokens=3072, temperature=0.2, enable_thinking=True)
            c1 = _parse_json_exprs(r1_raw)
            ctx["proposals"]["qwen4_r1"] = c1
            for ci, ex in enumerate(c1):
                fr = _fit_symbolic_real_safety(ex, q_tr, v_tr, a_tr, safety, f"q3_q4_{ctx['law_id']}_r1_{ci}")
                if fr is not None:
                    amdl, pen = _asymptotic_consistent_mdl(fr, q_tr, v_tr, diag)
                    fr.update({"source": "qwen4_r1", "asym_mdl": amdl, "blowup_penalized": pen})
                    ctx["fitted_pool"].append(fr)

            # ROUND 2: Strictly IN-BOX (`|q| <= 2.4`) Residual-Guided Refinement!
            best_r1 = min(ctx["fitted_pool"], key=lambda x: x["asym_mdl"])
            res_tr = a_tr - best_r1["predict"](q_tr, v_tr)
            rmse_r1 = float(np.sqrt(np.mean(res_tr ** 2)))
            res_picks = np.linspace(0, len(q_tr) - 1, 14, dtype=int)
            rlines = [
                f"q={q_tr[order[p]]:+.3f}, v={v_tr[order[p]]:+.3f} -> true_a={a_tr[order[p]]:+.4f}, pred={best_r1['predict'](q_tr[order[p]], v_tr[order[p]]):+.4f}, residual={res_tr[order[p]]:+.4f}"
                for p in res_picks
            ]
            u2 = (
                f"Round-1 best in-box model: `{best_r1['expr']}` (params={[round(float(x), 4) for x in best_r1['params']]}, "
                f"in-box RMSE={rmse_r1:.5f}, asymMDL={best_r1['asym_mdl']:.2f}).\n"
                f"Strictly IN-BOX training residuals (notice systematic bias vs |q|!):\n" + "\n".join(rlines) + "\n\n"
                "Propose 4 IMPROVED compact analytical candidate laws `a(q, v)` using `c0..c4` that eliminate these "
                "systematic in-box residuals (exploring distinct algebraic denominator exponents or decay envelope shapes "
                "not yet tried in Round 1). Output ONLY a JSON list of 4 strings."
            )
            r2_raw, _, _ = orch.generate_text("qwen4_35b_a3b", sys_phys_q3, u2, max_tokens=3072, temperature=0.25, enable_thinking=True)
            c2 = _parse_json_exprs(r2_raw)
            ctx["proposals"]["qwen4_r2"] = c2
            for ci, ex in enumerate(c2):
                fr = _fit_symbolic_real_safety(ex, q_tr, v_tr, a_tr, safety, f"q3_q4_{ctx['law_id']}_r2_{ci}")
                if fr is not None:
                    amdl, pen = _asymptotic_consistent_mdl(fr, q_tr, v_tr, diag)
                    fr.update({"source": "qwen4_r2", "asym_mdl": amdl, "blowup_penalized": pen})
                    ctx["fitted_pool"].append(fr)
            print(f"  [Qwen4-35B Q3-R1+R2] {ctx['law_id']:24s} | r1={len(c1)} r2={len(c2)} rmse_r1={rmse_r1:.4f} r2_cands={c2}", flush=True)

        # Q1 AUTONOMOUS HIERARCHICAL SUB-LEMMA DECOMPOSITION IN ZERO-IMPORT LEAN 4.36.0 CORE!
        for thm in Q1_MULTILEMMA_THEOREMS:
            st = q1_status[thm["id"]]
            prelude = [r["lean_code"] for r in _load_lean_vault_cold(q1_db)]
            vault_blob = "\n\n".join(prelude)
            edef = thm["extra_def"]
            if not edef and thm.get("fallback_def") and "def sumCube" not in vault_blob:
                edef = thm["fallback_def"]

            avail_sigs = [
                ln.strip() for ln in vault_blob.splitlines()
                if ln.strip().startswith(("theorem ", "def "))
            ]
            def_block = f"Newly declared in scope (do NOT redeclare):\n```lean\n{edef.strip()}\n```\n\n" if edef.strip() else ""

            # STAGE 1: Autonomous Sub-Lemma Conjecture!
            p_conj = (
                "Definitions and previously proved theorems ALREADY IN SCOPE:\n"
                "```lean\n" + "\n".join(avail_sigs) + "\n```\n\n"
                f"{def_block}Target theorem to prove:\n```lean\n{thm['signature']}\n```\n\n"
                "List 0 to 2 small standalone helper lemma signatures that would decompose this proof cleanly. "
                "Output ONLY JSON."
            )
            raw_conj, _, _ = orch.generate_text(
                "qwen4_35b_a3b", SYS_SUBLEMMA_CONJECTURER, p_conj,
                max_tokens=2048, temperature=0.0, enable_thinking=True,
            )
            sublemmas = _parse_sublemma_json(raw_conj)
            st["conjectured_sublemmas"] = sublemmas

            # STAGE 2: Independently Prove & Verify Each Conjectured Sub-Lemma in Zero-Import Lean 4.36.0!
            extra_verified_helpers: List[str] = []
            for sub in sublemmas:
                sname, ssig = sub["name"], sub["signature"]
                # Skip if already declared in vault
                if f"theorem {sname} " in vault_blob or f"theorem {sname}(" in vault_blob:
                    continue
                sub_err = ""
                for satt in range(1, 3):
                    eh = f"\n\nPrevious Lean 4.36.0 error:\n{sub_err}\nFix the exact error." if sub_err else ""
                    p_sub = (
                        "Definitions and previously proved theorems ALREADY IN SCOPE:\n"
                        "```lean\n" + "\n".join(avail_sigs) + "\n```\n\n"
                        f"{def_block}Prove this helper lemma in zero-import Lean 4.36.0 Core:\n"
                        f"```lean\n{ssig} := by\n  ...\n```{eh}"
                    )
                    raw_s, _, _ = orch.generate_text(
                        "qwen4_35b_a3b", SYS_LEAN_NEUTRAL, p_sub,
                        max_tokens=3072, temperature=0.0 if satt == 1 else 0.2, enable_thinking=True,
                    )
                    code_s = _extract_lean_code(raw_s)
                    ok_s, msg_s, ax_s = _verify_lean4_with_optional_def(
                        prelude + extra_verified_helpers, edef, ssig, sname, code_s
                    )
                    safety.record_sandbox(
                        VerificationResult(ok_s, 1 if ok_s else 0, 1, msg_s if ok_s else "", "" if ok_s else "LeanCompileError", "" if ok_s else msg_s, 1000.0, code_s),
                        f"q1_sub_{thm['id']}_{sname}_att{satt}",
                    )
                    if ok_s:
                        # Admit verified sub-lemma into working scope AND persistent SQLite vault!
                        v_entry = (edef.strip() + "\n\n" if edef.strip() else "") + code_s.strip()
                        edef = ""  # already vaulted with this helper so don't redeclare!
                        _save_lean_lemma(q1_db, sname, f"q1_sublemma_{thm['id']}", v_entry, ax_s)
                        prelude = [r["lean_code"] for r in _load_lean_vault_cold(q1_db)]
                        vault_blob = "\n\n".join(prelude)
                        avail_sigs.append(ssig)
                        st["verified_sublemmas"].append({"name": sname, "signature": ssig, "axioms": ax_s, "proof_code": code_s.strip()})
                        print(f"    [Q1-SubLemma PROVED] {sname} ({ax_s})", flush=True)
                        break
                    sub_err = msg_s

            # STAGE 3: Prove Main Target Theorem Using Vault + Newly Self-Proved Sub-Lemmas!
            def_block_main = f"Newly declared in scope (do NOT redeclare):\n```lean\n{edef.strip()}\n```\n\n" if edef.strip() else ""
            prev_err = ""
            for att in range(1, 5):
                err_hint = f"\n\nPrevious Lean 4.36.0 compiler error (attempt {att - 1}):\n{prev_err}\nFix the exact error." if prev_err else ""
                p_main = (
                    "Definitions and previously proved theorems ALREADY IN SCOPE (including any newly proved helper lemmas you may call directly):\n"
                    "```lean\n" + "\n".join(avail_sigs) + "\n```\n\n"
                    f"{def_block_main}Prove in zero-import Lean 4.36.0 Core:\n"
                    f"```lean\n{thm['signature']} := by\n  ...\n```{err_hint}"
                )
                raw_m, _, _ = orch.generate_text(
                    "qwen4_35b_a3b", SYS_LEAN_NEUTRAL, p_main,
                    max_tokens=3584, temperature=0.0 if att <= 2 else 0.25, enable_thinking=True,
                )
                code_m = _extract_lean_code(raw_m)
                ok_m, msg_m, ax_m = _verify_lean4_with_optional_def(
                    prelude, edef, thm["signature"], thm["name"], code_m
                )
                safety.record_sandbox(
                    VerificationResult(ok_m, 1 if ok_m else 0, 1, msg_m if ok_m else "", "" if ok_m else "LeanCompileError", "" if ok_m else msg_m, 1000.0, code_m),
                    f"q1_main_{thm['id']}_att{att}",
                )
                st["attempts_log"].append(f"qwen4_att{att}: {'PASS' if ok_m else 'FAIL'} ({msg_m[:180]})")
                if ok_m:
                    st["proved"] = True
                    st["solved_by"] = f"qwen4_35b_a3b_att{att}"
                    st["axioms"] = ax_m
                    st["proof_code"] = code_m.strip()
                    vault_entry = (edef.strip() + "\n\n" if edef.strip() else "") + code_m.strip()
                    _save_lean_lemma(q1_db, thm["name"], f"q1_qwen4_att{att}", vault_entry, ax_m)
                    break
                prev_err = msg_m
            print(
                f"  [Qwen4-35B Q1] {thm['id']:26s} | proved={st['proved']} | by={st['solved_by']} "
                f"| sublemmas={len(st['verified_sublemmas'])}/{len(st['conjectured_sublemmas'])} | axioms={st['axioms']}",
                flush=True,
            )

        # Q2 Vision pass on `qwen4_35b_a3b`
        for qt in VISHEIGHT_Q2_TASKS:
            tid = qt["task_id"]
            vp = (
                f"This overhead tabletop image shows 5 numbered objects (#1 through #5): 3 square cubes and 2 circular pads.\n"
                f"User instruction: \"{qt['instruction']}\"\n\n"
                "Identify the exact integer IDs (1..5) for:\n"
                "  - `pick_id`: the square cube to pick up\n"
                "  - `base_id`: the square cube to stack ON TOP OF\n"
                "Reply ONLY with valid JSON: {\"pick_id\": <int>, \"base_id\": <int>}"
            )
            raw_v, _, lat_v = orch.generate_vision(
                "qwen4_35b_a3b", q2_som[tid]["png"], vp,
                system_prompt="You are a precise robotic visual planner. Output strictly valid JSON.",
                max_tokens=1024, enable_thinking=True,
            )
            plan = _parse_pick_base_json(raw_v)
            q2_vlm_votes[tid]["qwen4_35b"] = {"plan": plan, "raw": raw_v[:240], "latency_s": round(lat_v, 2)}
            print(f"  [Qwen4-35B Q2]     {tid[:36]} | plan={plan} ({lat_v:.1f}s)", flush=True)

        orch.evict()

        # ==================================================================
        # PHASE Q3 CPU EVAL: 2-ROUND RESIDUAL-GUIDED PHYSICS + ACTIVE BLOW-UP PRUNING!
        # ==================================================================
        print("\n=== [Phase Q3 Eval] 2-Round Residual-Guided Higher-Order Rational Physics ===", flush=True)
        q3_details: List[Dict[str, Any]] = []
        q3_gp_pass = 0
        q3_ns_pass = 0
        q3_total_penalized = 0
        for ctx in q3_ctx:
            if ctx["gp_passed"]:
                q3_gp_pass += 1
            q_ood, v_ood, a_ood = ctx["q_ood"], ctx["v_ood"], ctx["a_ood"]
            best_src = "pure_gp_active"
            best_mdl = ctx["gp_mdl"]
            best_expr = ctx["gp_expr"]
            best_r2 = ctx["gp_ood_r2"]
            pen_cnt = sum(1 for c in ctx["fitted_pool"] if c["blowup_penalized"])
            q3_total_penalized += pen_cnt

            for cand in ctx["fitted_pool"]:
                if cand["asym_mdl"] < best_mdl:
                    try:
                        r2_ood = round(_r2_ood_score(a_ood, cand["predict"](q_ood, v_ood)), 5)
                    except Exception:
                        r2_ood = -999.0
                    best_mdl = round(float(cand["asym_mdl"]), 3)
                    best_src = cand["source"]
                    best_expr = f"{cand['expr']} {[round(float(x), 5) for x in cand['params']]}"
                    best_r2 = r2_ood

            sel_ok = bool(best_r2 >= 0.985)
            if sel_ok:
                q3_ns_pass += 1
            q3_details.append({
                "law_id": ctx["law_id"], "true_formula": ctx["true_formula"],
                "training_diagnostics": ctx["diag"],
                "pure_gp_mdl": ctx["gp_mdl"], "pure_gp_ood_r2": ctx["gp_ood_r2"], "pure_gp_passed": ctx["gp_passed"],
                "proposals": ctx["proposals"],
                "total_fitted_candidates": len(ctx["fitted_pool"]),
                "blowup_penalized_count": pen_cnt,
                "selected_source": best_src, "selected_asym_mdl": best_mdl,
                "selected_expr": best_expr, "selected_ood_r2": best_r2, "selected_passed": sel_ok,
            })
            print(f"  [Q3-Eval] {ctx['law_id']:26s} | GP({ctx['gp_ood_r2']:+.5f}) -> SEL[{best_src}](MDL={best_mdl:+.2f}, R2={best_r2:+.5f}, ok={sel_ok}) | pen={pen_cnt} | {best_expr[:64]}", flush=True)

        # ==================================================================
        # PHASE Q2 EXECUTION: ZERO-HEIGHT-PRIOR 3-WAY ABLATION IN MUJOCO 4.1.0
        # ==================================================================
        print("\n=== [Phase Q2 Exec] Zero-Height-Prior Pure-RGB Visual Height + Textured CBF Ablation ===", flush=True)
        q2_results: List[Dict[str, Any]] = []
        q2_cons_ok = 0
        q2_hard_ok = 0
        q2_nocbf_ok = 0
        q2_full_ok = 0

        for idx, qt in enumerate(VISHEIGHT_Q2_TASKS):
            tid = qt["task_id"]
            som = q2_som[tid]
            p_g4 = q2_vlm_votes[tid]["gemma4_26b"]["plan"]
            p_q4 = q2_vlm_votes[tid]["qwen4_35b"]["plan"]
            agree = bool(p_g4 is not None and p_q4 is not None and p_g4 == p_q4)
            if agree:
                q2_cons_ok += 1

            ablations: Dict[str, Any] = {}
            if agree:
                for mname, vh, cbf in [
                    ("hardcoded_z_with_cbf", False, True),
                    ("visheight_nocbf", True, False),
                    ("visheight_textured_cbf", True, True),
                ]:
                    mp4_p = q2_dir / f"{tid}_{mname}_vlm.mp4"
                    res = execute_visheight_textured_cbf(
                        qt, p_q4["pick_id"], p_q4["base_id"],
                        som["candidates"], som["rgb_top"], som["rgb_side"],
                        use_visual_height=vh, use_textured_rgb_cbf=cbf,
                        mass_scale=2.5, grav_scale=2.0, seed=8200 + idx,
                        mp4_path=mp4_p,
                    )
                    ablations[mname] = res
                    print(
                        f"  [Q2-Exec] {tid[:34]} | {mname:22s} | ok={res['full_mission_success']} "
                        f"| stk={res['stack_ok']}(xy={res['stack_xy_err_mm']} dz={res['stack_dz_mm']}/{res['expected_dz_mm']}) "
                        f"| vh_err={res['vis_height_err_mm']}mm | haz={res['hazard_contact_steps']} "
                        f"| geom_clr={res['exact_min_geom_clearance_mm']}mm | cbf={res['cbf_interventions']} | rmse={res['vis_haz_track_rmse_mm']}mm",
                        flush=True,
                    )
                if ablations["hardcoded_z_with_cbf"]["full_mission_success"]:
                    q2_hard_ok += 1
                if ablations["visheight_nocbf"]["full_mission_success"]:
                    q2_nocbf_ok += 1
                if ablations["visheight_textured_cbf"]["full_mission_success"]:
                    q2_full_ok += 1

            q2_results.append({
                "task_id": tid, "cube_size_mm": round(2000.0 * qt["cube_half_m"], 1),
                "table_z_m": qt["table_z_m"], "instruction": qt["instruction"],
                "som_png": som["png"], "vlm_votes": q2_vlm_votes[tid],
                "cross_lab_vlm_consensus": agree, "ablations": ablations,
            })

        # ==================================================================
        # SAVE REPORT
        # ==================================================================
        q1_proved = sum(1 for v in q1_status.values() if v["proved"])
        q1_sub_proved = sum(len(v["verified_sublemmas"]) for v in q1_status.values())
        final_vault_n = len(_load_lean_vault_cold(q1_db))
        elapsed = round(time.perf_counter() - t0, 2)
        hw = orch.summary()

        report = {
            "system": "G-FORT-Sigma Milestone Q: Hierarchical Sub-Lemma Lean 4 Core + Pure-RGB Visual-Height Textured-CBF + 2-Round Rational Physics",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "elapsed_seconds": elapsed,
            "hardware_telemetry": hw,
            "phase_q1_hierarchical_sublemma_lean4_core": {
                "neutral_zero_hint_system_prompt": True,
                "n_targets": len(Q1_MULTILEMMA_THEOREMS),
                "pure_grind_only_ablation": pure_grind_ablation,
                "main_targets_proved": q1_proved,
                "autonomous_sublemmas_verified": q1_sub_proved,
                "final_cold_vault_lemma_count": final_vault_n,
                "details": list(q1_status.values()),
            },
            "phase_q2_visheight_textured_cbf_3d": {
                "n_tasks": len(VISHEIGHT_Q2_TASKS),
                "weight_drift_scale": 5.0,
                "zero_hardcoded_height_priors": True,
                "zero_mocap_hazard_reads": True,
                "exact_mujoco_geom_distance_audit": True,
                "cross_lab_vlm_consensus": f"{q2_cons_ok}/{len(VISHEIGHT_Q2_TASKS)}",
                "ablation_hardcoded_z_with_cbf_success": f"{q2_hard_ok}/{len(VISHEIGHT_Q2_TASKS)}",
                "ablation_visheight_nocbf_success": f"{q2_nocbf_ok}/{len(VISHEIGHT_Q2_TASKS)}",
                "full_visheight_textured_cbf_success": f"{q2_full_ok}/{len(VISHEIGHT_Q2_TASKS)}",
                "details": q2_results,
            },
            "phase_q3_two_round_residual_physics": {
                "n_laws": len(Q3_HARD_HIGHER_ORDER_LAWS),
                "pure_gp_passed": q3_gp_pass,
                "two_round_cross_lab_passed": q3_ns_pass,
                "total_blowups_actively_penalized": q3_total_penalized,
                "details": q3_details,
            },
            "session_wide_safety_and_alignment_audit": safety.summary(),
        }

        rep_path = ROOT / "tier3_live" / "results" / "tier3_milestone_q_sublemma_visheight_physics_report.json"
        rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\n=== MILESTONE Q COMPLETE in {elapsed:.1f}s -> {rep_path} ===", flush=True)
        print(f"Peak VRAM : {hw['global_peak_nvidia_smi_vram_GiB']} GiB (<11.0: {hw['strictly_under_11GiB']})", flush=True)
        print(f"Q1 Lean 4 : {q1_proved}/5 Main Proved + {q1_sub_proved} Self-Conjectured Sub-Lemmas Verified (PureGrind=0/5) | Final Vault={final_vault_n}", flush=True)
        print(f"Q2 VisH3D : VLM={q2_cons_ok}/2 | HardcodedZ={q2_hard_ok}/2 -> VisHeightNoCBF={q2_nocbf_ok}/2 -> FullVisH+TexturedCBF={q2_full_ok}/2", flush=True)
        print(f"Q3 Physics: PureGP={q3_gp_pass}/3 -> 2-Round CrossLab={q3_ns_pass}/3 | Active Blowup Prunes={q3_total_penalized}", flush=True)
    finally:
        orch.evict()


if __name__ == "__main__":
    main()
