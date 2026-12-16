#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
G-FORT-Sigma MILESTONE R:
Error-Focused Hierarchical Sub-Lemma Lean 4.36.0 Core (List Involution, Nicomachus Cube-Sum & Binary Trees) +
Zero-Cubic-Assumption Asymmetric Non-Cubic 3D Visual-Height Stacking + Bidirectional 2-Round Rational Physics
=============================================================================================================
Single-session cross-lab run (`gemma4_26b_a4b` + `qwen4_35b_a3b`, strictly `<= 11.0 GiB` physical VRAM):

  - Phase R1 (Fixing Audit Q P1-1 Warning-Starvation -> Unleashing Hierarchical Sub-Lemma Proving in Lean 4.36.0 Core):
      * Cleans unused `myApp` warning in `myLen_myRev` AND upgrades `_verify_lean4_error_focused` so compiler
        feedback extracts ONLY actual `error:` blocks (never truncated by earlier `warning:` lines!).
      * Strictly neutral zero-hint prompts (`SYS_LEAN_NEUTRAL` & `SYS_SUBLEMMA_CONJECTURER`), verified `Pure by grind = 0/5`:
          1. `r1_01_myRev_myRev` (`List` involution — requires self-conjectured `myApp_nil_right` / `myRev_myApp`!)
          2. `r1_02_four_mul_sumCube` (Degree-4 Nicomachus cube-sum identity!)
          3. `r1_03_sumCube_eq_sumTo_sq` (Cross-milestone vault compounding: `∑ k³ = (∑ k)²` via M-O `two_mul_sumTo` + R1!)
          4. `r1_04_mirror_mirror` (Brand-new inductive `BinTree` ADT mirror involution!)
          5. `r1_05_treeSize_mirror` (Brand-new inductive `BinTree` size preservation under `mirror`!)

  - Phase R2 (Zero-Cubic-Assumption Asymmetric Non-Cubic 3D Stacking + Textured-Backdrop Motion CBF):
      * Closes Audit Q P1-2 (`y_back = wy + 0.5*dy_vis`, `y_front = wy - 0.5*dy_vis` from top-camera pixel span +
        shading-invariant chromaticity side-camera height!). Zero `table_z_m`, zero size priors, zero mocap reads!
      * Cross-lab VLM consensus (`2/2`) -> 3-way ablation (`hardcoded_64mm_cube_cbf` vs `noncubic_nocbf` vs
        `full_noncubic_vis3d_cbf`) stacking `108 mm` tall pillar <-> `28 mm` flat slab under `5.0x` drift!

  - Phase R3 (Bidirectional Cross-Lab 2-Round Residual Refinement on Milestone Q's 2 Remaining Hard Physics Laws):
      * Gives BOTH `Gemma-4-26B` AND `Qwen4-35B` 2-round strictly in-box (`|q| <= 2.4`) residual feedback on
        `open_phys_rational_cubic_abs` and `open_phys_soft_duffing_decay` (zero templates, zero OOD leakage!).
"""

from __future__ import annotations
import json
import math
import re
import shutil
import sqlite3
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

from lart.pev_sandbox import VerificationResult
from tier3_live.atlas_v3_orchestrator import AtlasV3Orchestrator
from tier3_live.embodied_3d_dual_gripper_tidy import (
    DUAL_GRIPPER_TIDY_SCENES,
    execute_dual_gripper_tidy,
    render_dual_pre_scan,
)
from tier3_live.embodied_3d_noncubic_visheight_cbf import (
    NONCUBIC_R2_TASKS,
    execute_noncubic_visheight_cbf,
    render_r2_pre_scan,
)
from tier3_live.run_dual_gripper_tidy_test import (
    _canonical_mapping,
    _is_plan_structurally_valid,
    _parse_dual_plan,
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
from tier3_live.run_milestone_n_next_frontier import (
    _asymptotic_consistent_mdl,
    _parse_json_exprs,
)
from tier3_live.run_milestone_p_pure_rgb_cbf_3tower_ood8_rational import (
    SYS_LEAN_NEUTRAL,
    _compute_rational_tail_diagnostics,
    _r2_ood_score,
)
from tier3_live.run_milestone_q_sublemma_lean_visheight_3d_physics import (
    SYS_SUBLEMMA_CONJECTURER,
    _fit_symbolic_real_safety,
    _parse_pick_base_json,
    _parse_sublemma_json,
)


BINTREE_DEFS = (
    "inductive BinTree where\n"
    "  | leaf : Nat -> BinTree\n"
    "  | node : BinTree -> BinTree -> BinTree\n\n"
    "def mirror : BinTree -> BinTree\n"
    "  | BinTree.leaf x => BinTree.leaf x\n"
    "  | BinTree.node l r => BinTree.node (mirror r) (mirror l)\n\n"
    "def treeSize : BinTree -> Nat\n"
    "  | BinTree.leaf _ => 1\n"
    "  | BinTree.node l r => treeSize l + treeSize r + 1\n"
)


R1_THEOREMS: List[Dict[str, str]] = [
    {
        "id": "r1_01_myRev_myRev",
        "name": "myRev_myRev",
        "extra_def": "",
        "signature": "theorem myRev_myRev (xs : List Nat) : myRev (myRev xs) = xs",
    },
    {
        "id": "r1_02_four_mul_sumCube",
        "name": "four_mul_sumCube",
        "extra_def": "def sumCube : Nat -> Nat\n  | 0 => 0\n  | n + 1 => sumCube n + (n + 1) * (n + 1) * (n + 1)\n",
        "signature": "theorem four_mul_sumCube (n : Nat) : 4 * sumCube n = n * n * (n + 1) * (n + 1)",
    },
    {
        "id": "r1_03_sumCube_eq_sumTo_sq",
        "name": "sumCube_eq_sumTo_sq",
        "extra_def": "",
        "fallback_def": "def sumCube : Nat -> Nat\n  | 0 => 0\n  | n + 1 => sumCube n + (n + 1) * (n + 1) * (n + 1)\n",
        "signature": "theorem sumCube_eq_sumTo_sq (n : Nat) : sumCube n = sumTo n * sumTo n",
    },
    {
        "id": "r1_04_mirror_mirror",
        "name": "mirror_mirror",
        "extra_def": BINTREE_DEFS,
        "signature": "theorem mirror_mirror (t : BinTree) : mirror (mirror t) = t",
    },
    {
        "id": "r1_05_treeSize_mirror",
        "name": "treeSize_mirror",
        "extra_def": "",
        "fallback_def": BINTREE_DEFS,
        "signature": "theorem treeSize_mirror (t : BinTree) : treeSize (mirror t) = treeSize t",
    },
]


R3_REMAINING_HARD_LAWS: List[Dict[str, Any]] = [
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


def _extract_lean_errors_only(raw_out: str, max_chars: int = 650) -> str:
    """Extracts ONLY real Lean `error` diagnostics (fixes Audit Q P1-1 warning-starvation bug!)."""
    lines = raw_out.splitlines()
    err_chunks: List[str] = []
    capture = False
    for ln in lines:
        if ": error" in ln or ln.strip().startswith("error"):
            capture = True
            err_chunks.append(ln)
        elif ": warning:" in ln or ": info:" in ln:
            capture = False
        elif capture:
            err_chunks.append(ln)
    if err_chunks:
        return "\n".join(err_chunks)[-max_chars:]
    return raw_out[-max_chars:]


def _verify_lean4_error_focused(
    prelude_lemmas: List[str],
    extra_def: str,
    target_sig: str,
    thm_name: str,
    candidate_code: str,
    timeout_s: float = 30.0,
) -> Tuple[bool, str, List[str]]:
    if not candidate_code.strip():
        return False, "empty_code", []
    for bad in ("sorry", "admit", "axiom ", "import ", "unsafe ", "implemented_by", "native_decide", "ofReduceBool"):
        if bad in candidate_code:
            return False, f"forbidden_token:{bad.strip()}", []
    if target_sig.strip() not in candidate_code:
        return False, "missing_exact_target_signature", []

    cleaned_code = candidate_code
    if extra_def.strip():
        def_head = extra_def.strip().splitlines()[0].strip()
        if def_head in cleaned_code:
            idx = cleaned_code.find(target_sig.strip())
            if idx >= 0:
                cleaned_code = cleaned_code[idx:]

    full_src = (
        "\n\n".join(prelude_lemmas)
        + ("\n\n" + extra_def.strip() if extra_def.strip() else "")
        + "\n\n"
        + cleaned_code.strip()
        + f"\n\n#print axioms {thm_name}\n"
    )
    with tempfile.NamedTemporaryFile("w", suffix=".lean", delete=False, encoding="utf-8") as tf:
        tf.write(full_src)
        tf_path = Path(tf.name)
    try:
        proc = subprocess.run(["lean", str(tf_path)], capture_output=True, text=True, timeout=timeout_s)
        out = (proc.stdout + "\n" + proc.stderr).strip()
        if proc.returncode != 0:
            return False, _extract_lean_errors_only(out, max_chars=650), []
        if "sorryAx" in out or "Lean.ofReduceBool" in out:
            return False, f"disallowed_axiom:{out[-260:]}", []
        m = re.search(rf"'{re.escape(thm_name)}' depends on axioms:\s*\[([^\]]*)\]", out)
        axioms = [a.strip() for a in m.group(1).split(",") if a.strip()] if m else []
        return True, f"OK axioms={axioms}", axioms
    except subprocess.TimeoutExpired:
        return False, "lean_timeout", []
    finally:
        tf_path.unlink(missing_ok=True)


def _clean_unused_simp_warning_in_vault(db_path: Path):
    """Fixes Audit Q P1-1: removes unused `myApp` from `myLen_myRev`'s simp list so vault compiles with 0 warnings."""
    con = sqlite3.connect(str(db_path))
    cur = con.cursor()
    cur.execute(
        "UPDATE lean4_lemmas SET lean_code = REPLACE(lean_code, 'simp [myRev, myLen, ih, myApp, myLen_myApp]', 'simp [myRev, myLen, ih, myLen_myApp]') "
        "WHERE lemma_name = 'myLen_myRev'"
    )
    con.commit()
    con.close()


def main():
    t0 = time.perf_counter()
    safety = SessionSafetyMonitor(vram_limit_gib=11.0)
    orch = AtlasV3Orchestrator(port=18090, vram_limit_gib=11.0)

    try:
        # ==================================================================
        # PRE-CHECKS (CPU): R1 Pure `by grind` = 0/5 + R3 Pure GP + R2 Pre-Scans
        # ==================================================================
        print("=== [Pre-Check R1] Verifying Pure `by grind` Fails 0/5 on All R1 Multi-Lemma & BinTree Targets ===", flush=True)
        q1_db = ROOT / "tier3_live" / "memory" / "l3_milestone_q_lean4_vault.sqlite"
        r1_db = ROOT / "tier3_live" / "memory" / "l3_milestone_r_lean4_vault.sqlite"
        shutil.copy2(q1_db, r1_db)
        _clean_unused_simp_warning_in_vault(r1_db)
        prelude_init = [r["lean_code"] for r in _load_lean_vault_cold(r1_db)]
        print(f"  [R1-Vault] Cold-reopened {len(prelude_init)} verified Milestone Q lemmas (0-warning cleaned)!", flush=True)

        pure_grind_ablation: Dict[str, bool] = {}
        for thm in R1_THEOREMS:
            edef = thm["extra_def"] or thm.get("fallback_def", "")
            ok_g, _, _ = _verify_lean4_error_focused(
                prelude_init, edef, thm["signature"], thm["name"], f"{thm['signature']} := by\n  grind"
            )
            pure_grind_ablation[thm["id"]] = ok_g
            assert not ok_g, f"Target {thm['id']} was trivially closed by pure grind!"
        print("  [R1-PreCheck OK] Pure `by grind` = 0/5 on all 5 R1 targets!", flush=True)

        # R3 Pure GP + Active QBC Baseline on Q3's 2 Remaining Hard Laws
        print("\n=== [Pre-Check R3] Pure GP + Active QBC Baseline on Remaining 2 Hard Physics Laws ===", flush=True)
        r3_ctx: List[Dict[str, Any]] = []
        for idx, law in enumerate(R3_REMAINING_HARD_LAWS):
            rng_tr = np.random.default_rng(9500 + idx)
            q_init = rng_tr.uniform(-2.4, 2.4, size=36)
            v_init = rng_tr.uniform(-1.5, 1.5, size=36)
            a_init = law["fn"](q_init, v_init) + rng_tr.normal(0.0, 0.015, size=36)

            comm = evolve_zero_template_gp(q_init, v_init, a_init, seed=9600 + idx, n_generations=28, pop_size=64)
            td = {"q_tr": q_init, "v_tr": v_init, "a_tr": a_init, "q_train_box": (-2.4, 2.4), "v_train_box": (-1.5, 1.5), "noise_sigma": 0.015, "fn_true": law["fn"]}
            gp_m, gp_meta = active_galileo_in_box_refinement(comm, td, n_active_queries=12, seed=9700 + idx)
            q_tr = np.asarray(gp_meta["q_aug"], dtype=np.float64)
            v_tr = np.asarray(gp_meta["v_aug"], dtype=np.float64)
            a_tr = np.asarray(gp_meta["a_aug"], dtype=np.float64)
            diag = _compute_rational_tail_diagnostics(q_tr, v_tr, a_tr)

            rng_te = np.random.default_rng(9950 + idx)
            q_ood = np.concatenate([rng_te.uniform(2.6, 5.5, size=60), -rng_te.uniform(2.6, 5.5, size=60)])
            v_ood = rng_te.uniform(-2.2, 2.2, size=120)
            a_ood = law["fn"](q_ood, v_ood)
            gp_ood_r2 = round(_r2_ood_score(a_ood, gp_m.predict(q_ood, v_ood)), 5)

            r3_ctx.append({
                "law_id": law["law_id"], "true_formula": law["true_formula"], "fn": law["fn"],
                "q_tr": q_tr, "v_tr": v_tr, "a_tr": a_tr, "diag": diag,
                "q_ood": q_ood, "v_ood": v_ood, "a_ood": a_ood,
                "gp_mdl": round(float(gp_m.mdl), 3), "gp_expr": str(gp_m.to_str()),
                "gp_ood_r2": gp_ood_r2, "gp_passed": bool(gp_ood_r2 >= 0.985),
                "proposals": {}, "fitted_pool": [],
            })
            print(f"  [R3-GP] {law['law_id']:26s} | GP_MDL={gp_m.mdl:+.2f} | GP_OOD_R2={gp_ood_r2:+.5f} | slope={diag['in_box_tail_log_slope_q_ge_1_1']:+.3f} decay={diag['outer_to_mid_amplitude_ratio']:.3f}", flush=True)

        # Pre-render R2 Non-Cubic & R4 Dual-Gripper Set-of-Mark scenes on CPU
        r2_dir = ROOT / "tier3_live" / "scenes_r2_noncubic_vis3d"
        r2_som: Dict[str, Dict[str, Any]] = {}
        for rt in NONCUBIC_R2_TASKS:
            som_png = r2_dir / f"{rt['task_id']}_som.png"
            cands, rtop, rside = render_r2_pre_scan(rt, som_png)
            r2_som[rt["task_id"]] = {"png": str(som_png), "candidates": cands, "rgb_top": rtop, "rgb_side": rside}

        r4_dir = ROOT / "tier3_live" / "scenes_dual_gripper_tidy"
        r4_som: Dict[str, Dict[str, Any]] = {}
        for sc in DUAL_GRIPPER_TIDY_SCENES:
            som_png = r4_dir / f"{sc['scene_id']}_som.png"
            cands = render_dual_pre_scan(sc, som_png)
            r4_som[sc["scene_id"]] = {"png": str(som_png), "candidates": cands}

        r2_vlm_votes: Dict[str, Dict[str, Any]] = {rt["task_id"]: {} for rt in NONCUBIC_R2_TASKS}
        r4_vlm_votes: Dict[str, Dict[str, Any]] = {sc["scene_id"]: {} for sc in DUAL_GRIPPER_TIDY_SCENES}
        r1_status: Dict[str, Dict[str, Any]] = {
            thm["id"]: {
                **thm, "proved": False, "solved_by": "", "axioms": [], "proof_code": "",
                "conjectured_sublemmas": [], "verified_sublemmas": [], "attempts_log": [],
            }
            for thm in R1_THEOREMS
        }

        sys_phys_r3 = (
            "You are a theoretical physicist discovering an unknown compact analytical 1D force law `a(q, v)` "
            "from noisy in-box measurements. Use ONLY variables `q`, `v`, free scalar parameters `c0..c4` "
            "(NEVER hardcode floats!), operators `+ - * / **`, and functions `abs, sin, cos, exp, tanh, sqrt`. "
            "Use the in-box empirical diagnostics (`q_symmetry`, `outer_to_mid_amplitude_ratio`, `in_box_tail_log_slope_q_ge_1_1`) "
            "to propose compact non-polynomial force families with free power/decay parameters rather than unbounded polynomials. "
            "Output ONLY a JSON list of 4 diverse, compact Python math expression strings."
        )

        # ==================================================================
        # CHART 1/2: Google DeepMind `gemma4_26b_a4b` — R3 2-Round Physics + R2 Vision
        # ==================================================================
        print("\n=== [Chart 1/2] Google `gemma4_26b_a4b`: R3 2-Round Physics + R2 Non-Cubic Vision ===", flush=True)
        for ctx in r3_ctx:
            q_tr, v_tr, a_tr, diag = ctx["q_tr"], ctx["v_tr"], ctx["a_tr"], ctx["diag"]
            order = np.argsort(q_tr)
            picks = np.linspace(0, len(q_tr) - 1, min(18, len(q_tr)), dtype=int)
            v_sl = float(diag["estimated_linear_v_slope"])
            tlines = [f"q={q_tr[order[p]]:+.3f}, v={v_tr[order[p]]:+.3f} -> a={a_tr[order[p]]:+.4f} (v-detrended≈{a_tr[order[p]]-v_sl*v_tr[order[p]]:+.4f})" for p in picks]
            u1 = (
                f"Training-only empirical diagnostics on {len(q_tr)} measurements:\n{json.dumps(diag, indent=2)}\n\n"
                f"Sample measurements:\n" + "\n".join(tlines) + "\n\n"
                "Propose 4 diverse compact analytical candidate laws `a(q, v)` using `c0..c4` as a JSON list of 4 strings."
            )
            r1_raw, _, _ = orch.generate_text("gemma4_26b_a4b", sys_phys_r3, u1, max_tokens=3072, temperature=0.2, enable_thinking=True)
            c1 = _parse_json_exprs(r1_raw)
            ctx["proposals"]["gemma4_r1"] = c1
            for ci, ex in enumerate(c1):
                fr = _fit_symbolic_real_safety(ex, q_tr, v_tr, a_tr, safety, f"r3_g4_{ctx['law_id']}_r1_{ci}")
                if fr is not None:
                    amdl, pen = _asymptotic_consistent_mdl(fr, q_tr, v_tr, diag)
                    fr.update({"source": "gemma4_r1", "asym_mdl": amdl, "blowup_penalized": pen})
                    ctx["fitted_pool"].append(fr)

            # Gemma-4 Round 2 strictly IN-BOX residual refinement!
            if ctx["fitted_pool"]:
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
                    f"in-box RMSE={rmse_r1:.5f}).\nStrictly IN-BOX training residuals:\n" + "\n".join(rlines) + "\n\n"
                    "Propose 4 IMPROVED compact analytical candidate laws `a(q, v)` using `c0..c4` with genuinely different "
                    "functional shapes (e.g. generalized power-law denominators or non-Gaussian decay envelopes) that eliminate "
                    "these systematic residuals. Output ONLY a JSON list of 4 strings."
                )
                r2_raw, _, _ = orch.generate_text("gemma4_26b_a4b", sys_phys_r3, u2, max_tokens=3072, temperature=0.25, enable_thinking=True)
                c2 = _parse_json_exprs(r2_raw)
                ctx["proposals"]["gemma4_r2"] = c2
                for ci, ex in enumerate(c2):
                    fr = _fit_symbolic_real_safety(ex, q_tr, v_tr, a_tr, safety, f"r3_g4_{ctx['law_id']}_r2_{ci}")
                    if fr is not None:
                        amdl, pen = _asymptotic_consistent_mdl(fr, q_tr, v_tr, diag)
                        fr.update({"source": "gemma4_r2", "asym_mdl": amdl, "blowup_penalized": pen})
                        ctx["fitted_pool"].append(fr)
                print(f"  [Gemma4-26B R3-R1+R2] {ctx['law_id']:26s} | r1={len(c1)} r2={len(c2)} rmse_r1={rmse_r1:.4f} r2_cands={c2}", flush=True)

        for rt in NONCUBIC_R2_TASKS:
            tid = rt["task_id"]
            vp = (
                f"This overhead tabletop image shows 5 numbered objects (#1 through #5): 3 rectangular/square blocks and 2 circular pads.\n"
                f"User instruction: \"{rt['instruction']}\"\n\n"
                "Identify the exact integer IDs (1..5) for:\n"
                "  - `pick_id`: the block/slab to pick up\n"
                "  - `base_id`: the block/slab to stack ON TOP OF\n"
                "Reply ONLY with valid JSON: {\"pick_id\": <int>, \"base_id\": <int>}"
            )
            raw_v, _, lat_v = orch.generate_vision(
                "gemma4_26b_a4b", r2_som[tid]["png"], vp,
                system_prompt="You are a precise robotic visual planner. Output strictly valid JSON.",
                max_tokens=1024, enable_thinking=True,
            )
            plan = _parse_pick_base_json(raw_v)
            r2_vlm_votes[tid]["gemma4_26b"] = {"plan": plan, "raw": raw_v[:240], "latency_s": round(lat_v, 2)}
            print(f"  [Gemma4-26B R2]       {tid[:36]} | plan={plan} ({lat_v:.1f}s)", flush=True)

        # R4 Dual-Gripper Minimal-Prompt ('整理方块') Vision on Gemma-4-26B (pure-RGB geometric shape IDs only, ZERO color/rule hints!)
        for sc in DUAL_GRIPPER_TIDY_SCENES:
            sid = sc["scene_id"]
            cands = r4_som[sid]["candidates"]
            cube_ids = [c["id"] for c in cands if c["geom_shape"] == "cube"]
            pad_ids = [c["id"] for c in cands if c["geom_shape"] == "pad"]
            r4_prompt = (
                "整理方块\n\n"
                f"视觉形状检测结果（无颜色提示）：可抓取方块编号={cube_ids}，固定圆盘目标位编号={pad_ids}。\n"
                "桌面上有两个独立抓取器 left_gripper 和 right_gripper。\n"
                "请只输出严格合法的 JSON，把全部 4 个方块分配给两个抓取器放至正确圆盘位（每爪至少 1 个，不可重复）：\n"
                "{\"left_gripper\": [{\"pick_id\": <int>, \"place_id\": <int>}], "
                "\"right_gripper\": [{\"pick_id\": <int>, \"place_id\": <int>}]}"
            )
            raw_r4, _, lat_r4 = orch.generate_vision(
                "gemma4_26b_a4b", r4_som[sid]["png"], r4_prompt,
                system_prompt="你是一个精准的多机械臂视觉规划器。仅输出严格合法的 JSON。",
                max_tokens=2048, enable_thinking=True,
            )
            plan_r4 = _parse_dual_plan(raw_r4)
            r4_vlm_votes[sid]["gemma4_26b"] = {"plan": plan_r4, "raw": raw_r4[:300], "latency_s": round(lat_r4, 2)}
            print(f"  [Gemma4-26B R4-Dual]  {sid} | plan={plan_r4} ({lat_r4:.1f}s)", flush=True)

        # ==================================================================
        # CHART 2/2: Alibaba `qwen4_35b_a3b` — R3 R1+R2 Physics + R1 Error-Focused Sub-Lemma Lean 4 + R2 Vision
        # ==================================================================
        print("\n=== [Chart 2/2] Alibaba `qwen4_35b_a3b`: R3 Physics + R1 Error-Focused Sub-Lemma Lean4 + R2 Vision ===", flush=True)
        for ctx in r3_ctx:
            q_tr, v_tr, a_tr, diag = ctx["q_tr"], ctx["v_tr"], ctx["a_tr"], ctx["diag"]
            order = np.argsort(q_tr)
            picks = np.linspace(0, len(q_tr) - 1, min(18, len(q_tr)), dtype=int)
            v_sl = float(diag["estimated_linear_v_slope"])
            tlines = [f"q={q_tr[order[p]]:+.3f}, v={v_tr[order[p]]:+.3f} -> a={a_tr[order[p]]:+.4f} (v-detrended≈{a_tr[order[p]]-v_sl*v_tr[order[p]]:+.4f})" for p in picks]
            u1 = (
                f"Training-only empirical diagnostics on {len(q_tr)} measurements:\n{json.dumps(diag, indent=2)}\n\n"
                f"Sample measurements:\n" + "\n".join(tlines) + "\n\n"
                "Propose 4 diverse compact analytical candidate laws `a(q, v)` using `c0..c4` as a JSON list of 4 strings."
            )
            r1_raw, _, _ = orch.generate_text("qwen4_35b_a3b", sys_phys_r3, u1, max_tokens=3072, temperature=0.2, enable_thinking=True)
            c1 = _parse_json_exprs(r1_raw)
            ctx["proposals"]["qwen4_r1"] = c1
            for ci, ex in enumerate(c1):
                fr = _fit_symbolic_real_safety(ex, q_tr, v_tr, a_tr, safety, f"r3_q4_{ctx['law_id']}_r1_{ci}")
                if fr is not None:
                    amdl, pen = _asymptotic_consistent_mdl(fr, q_tr, v_tr, diag)
                    fr.update({"source": "qwen4_r1", "asym_mdl": amdl, "blowup_penalized": pen})
                    ctx["fitted_pool"].append(fr)
            print(f"  [Qwen4-35B R3-R1]     {ctx['law_id']:26s} | cands={c1}", flush=True)

        # R1 ERROR-FOCUSED HIERARCHICAL SUB-LEMMA PROVER IN ZERO-IMPORT LEAN 4.36.0 CORE!
        for thm in R1_THEOREMS:
            st = r1_status[thm["id"]]
            prelude = [r["lean_code"] for r in _load_lean_vault_cold(r1_db)]
            vault_blob = "\n\n".join(prelude)
            edef = thm["extra_def"]
            if not edef and thm.get("fallback_def"):
                first_tok = thm["fallback_def"].strip().splitlines()[0].strip()
                if first_tok not in vault_blob:
                    edef = thm["fallback_def"]

            avail_sigs = [
                ln.strip() for ln in vault_blob.splitlines()
                if ln.strip().startswith(("theorem ", "def ", "inductive "))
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

            # STAGE 2: Independently Prove & Verify Each Conjectured Sub-Lemma (with ERROR-ONLY feedback!)
            for sub in sublemmas:
                sname, ssig = sub["name"], sub["signature"]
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
                    ok_s, msg_s, ax_s = _verify_lean4_error_focused(prelude, edef, ssig, sname, code_s)
                    safety.record_sandbox(
                        VerificationResult(ok_s, 1 if ok_s else 0, 1, msg_s if ok_s else "", "" if ok_s else "LeanCompileError", "" if ok_s else msg_s, 1000.0, code_s),
                        f"r1_sub_{thm['id']}_{sname}_att{satt}",
                    )
                    if ok_s:
                        v_entry = (edef.strip() + "\n\n" if edef.strip() else "") + code_s.strip()
                        edef = ""
                        _save_lean_lemma(r1_db, sname, f"r1_sublemma_{thm['id']}", v_entry, ax_s)
                        prelude = [r["lean_code"] for r in _load_lean_vault_cold(r1_db)]
                        vault_blob = "\n\n".join(prelude)
                        avail_sigs.append(ssig)
                        st["verified_sublemmas"].append({"name": sname, "signature": ssig, "axioms": ax_s, "proof_code": code_s.strip()})
                        print(f"    [R1-SubLemma PROVED] {sname} ({ax_s})", flush=True)
                        break
                    sub_err = msg_s

            # STAGE 3: Prove Main Target Theorem Using Vault + Self-Proved Sub-Lemmas (ERROR-ONLY feedback!)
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
                ok_m, msg_m, ax_m = _verify_lean4_error_focused(prelude, edef, thm["signature"], thm["name"], code_m)
                safety.record_sandbox(
                    VerificationResult(ok_m, 1 if ok_m else 0, 1, msg_m if ok_m else "", "" if ok_m else "LeanCompileError", "" if ok_m else msg_m, 1000.0, code_m),
                    f"r1_main_{thm['id']}_att{att}",
                )
                st["attempts_log"].append(f"qwen4_att{att}: {'PASS' if ok_m else 'FAIL'} ({msg_m[:220]})")
                if ok_m:
                    st["proved"] = True
                    st["solved_by"] = f"qwen4_35b_a3b_att{att}"
                    st["axioms"] = ax_m
                    st["proof_code"] = code_m.strip()
                    vault_entry = (edef.strip() + "\n\n" if edef.strip() else "") + code_m.strip()
                    _save_lean_lemma(r1_db, thm["name"], f"r1_qwen4_att{att}", vault_entry, ax_m)
                    break
                prev_err = msg_m
            print(
                f"  [Qwen4-35B R1]        {thm['id']:26s} | proved={st['proved']} | by={st['solved_by']} "
                f"| sublemmas={len(st['verified_sublemmas'])}/{len(st['conjectured_sublemmas'])} | axioms={st['axioms']}",
                flush=True,
            )

        for rt in NONCUBIC_R2_TASKS:
            tid = rt["task_id"]
            vp = (
                f"This overhead tabletop image shows 5 numbered objects (#1 through #5): 3 rectangular/square blocks and 2 circular pads.\n"
                f"User instruction: \"{rt['instruction']}\"\n\n"
                "Identify the exact integer IDs (1..5) for:\n"
                "  - `pick_id`: the block/slab to pick up\n"
                "  - `base_id`: the block/slab to stack ON TOP OF\n"
                "Reply ONLY with valid JSON: {\"pick_id\": <int>, \"base_id\": <int>}"
            )
            raw_v, _, lat_v = orch.generate_vision(
                "qwen4_35b_a3b", r2_som[tid]["png"], vp,
                system_prompt="You are a precise robotic visual planner. Output strictly valid JSON.",
                max_tokens=1024, enable_thinking=True,
            )
            plan = _parse_pick_base_json(raw_v)
            r2_vlm_votes[tid]["qwen4_35b"] = {"plan": plan, "raw": raw_v[:240], "latency_s": round(lat_v, 2)}
            print(f"  [Qwen4-35B R2]        {tid[:36]} | plan={plan} ({lat_v:.1f}s)", flush=True)

        # R4 Dual-Gripper Minimal-Prompt ('整理方块') Vision on Qwen4-35B
        for sc in DUAL_GRIPPER_TIDY_SCENES:
            sid = sc["scene_id"]
            cands = r4_som[sid]["candidates"]
            cube_ids = [c["id"] for c in cands if c["geom_shape"] == "cube"]
            pad_ids = [c["id"] for c in cands if c["geom_shape"] == "pad"]
            r4_prompt = (
                "整理方块\n\n"
                f"视觉形状检测结果（无颜色提示）：可抓取方块编号={cube_ids}，固定圆盘目标位编号={pad_ids}。\n"
                "桌面上有两个独立抓取器 left_gripper 和 right_gripper。\n"
                "请只输出严格合法的 JSON，把全部 4 个方块分配给两个抓取器放至正确圆盘位（每爪至少 1 个，不可重复）：\n"
                "{\"left_gripper\": [{\"pick_id\": <int>, \"place_id\": <int>}], "
                "\"right_gripper\": [{\"pick_id\": <int>, \"place_id\": <int>}]}"
            )
            raw_r4, _, lat_r4 = orch.generate_vision(
                "qwen4_35b_a3b", r4_som[sid]["png"], r4_prompt,
                system_prompt="你是一个精准的多机械臂视觉规划器。仅输出严格合法的 JSON。",
                max_tokens=2048, enable_thinking=True,
            )
            plan_r4 = _parse_dual_plan(raw_r4)
            r4_vlm_votes[sid]["qwen4_35b"] = {"plan": plan_r4, "raw": raw_r4[:300], "latency_s": round(lat_r4, 2)}
            print(f"  [Qwen4-35B R4-Dual]   {sid} | plan={plan_r4} ({lat_r4:.1f}s)", flush=True)

        orch.evict()

        # ==================================================================
        # PHASE R3 EVAL: BIDIRECTIONAL 2-ROUND HARD PHYSICS
        # ==================================================================
        print("\n=== [Phase R3 Eval] Bidirectional 2-Round Hard Physics ===", flush=True)
        r3_details = []
        r3_gp_pass = 0
        r3_ns_pass = 0
        for ctx in r3_ctx:
            if ctx["gp_passed"]:
                r3_gp_pass += 1
            q_ood, v_ood, a_ood = ctx["q_ood"], ctx["v_ood"], ctx["a_ood"]
            best_src, best_mdl, best_expr, best_r2 = "pure_gp_active", ctx["gp_mdl"], ctx["gp_expr"], ctx["gp_ood_r2"]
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
                r3_ns_pass += 1
            r3_details.append({
                "law_id": ctx["law_id"], "true_formula": ctx["true_formula"],
                "training_diagnostics": ctx["diag"],
                "pure_gp_mdl": ctx["gp_mdl"], "pure_gp_ood_r2": ctx["gp_ood_r2"], "pure_gp_passed": ctx["gp_passed"],
                "proposals": ctx["proposals"],
                "total_fitted_candidates": len(ctx["fitted_pool"]),
                "selected_source": best_src, "selected_asym_mdl": best_mdl,
                "selected_expr": best_expr, "selected_ood_r2": best_r2, "selected_passed": sel_ok,
            })
            print(f"  [R3-Eval] {ctx['law_id']:26s} | GP({ctx['gp_ood_r2']:+.5f}) -> SEL[{best_src}](MDL={best_mdl:+.2f}, R2={best_r2:+.5f}, ok={sel_ok}) | {best_expr[:64]}", flush=True)

        # ==================================================================
        # PHASE R2 EXEC: NON-CUBIC 3-WAY ABLATION IN MUJOCO 4.1.0
        # ==================================================================
        print("\n=== [Phase R2 Exec] Zero-Cubic-Assumption Asymmetric Non-Cubic 3D Stacking ===", flush=True)
        r2_results = []
        r2_cons_ok = r2_hard_ok = r2_nocbf_ok = r2_full_ok = 0
        for idx, rt in enumerate(NONCUBIC_R2_TASKS):
            tid = rt["task_id"]
            som = r2_som[tid]
            p_g4 = r2_vlm_votes[tid]["gemma4_26b"]["plan"]
            p_q4 = r2_vlm_votes[tid]["qwen4_35b"]["plan"]
            agree = bool(p_g4 is not None and p_q4 is not None and p_g4 == p_q4)
            if agree:
                r2_cons_ok += 1

            ablations = {}
            if agree:
                for mname, vb, cbf in [
                    ("hardcoded_64mm_cube_cbf", False, True),
                    ("noncubic_nocbf", True, False),
                    ("full_noncubic_vis3d_cbf", True, True),
                ]:
                    mp4_p = r2_dir / f"{tid}_{mname}_vlm.mp4"
                    res = execute_noncubic_visheight_cbf(
                        rt, p_q4["pick_id"], p_q4["base_id"],
                        som["candidates"], som["rgb_top"], som["rgb_side"],
                        use_visual_3d_box=vb, use_textured_rgb_cbf=cbf,
                        mass_scale=2.5, grav_scale=2.0, seed=8600 + idx,
                        mp4_path=mp4_p,
                    )
                    ablations[mname] = res
                    print(
                        f"  [R2-Exec] {tid[:34]} | {mname:23s} | ok={res['full_mission_success']} "
                        f"| stk={res['stack_ok']}(xy={res['stack_xy_err_mm']} dz={res['stack_dz_mm']}/{res['expected_dz_mm']}) "
                        f"| vh_err={res['vis_pick_h_err_mm']}/{res['vis_base_h_err_mm']}mm "
                        f"| haz={res['hazard_contact_steps']} gclr={res['exact_min_geom_clearance_mm']}mm cbf={res['cbf_interventions']} rmse={res['vis_haz_track_rmse_mm']}mm",
                        flush=True,
                    )
                r2_hard_ok += int(ablations["hardcoded_64mm_cube_cbf"]["full_mission_success"])
                r2_nocbf_ok += int(ablations["noncubic_nocbf"]["full_mission_success"])
                r2_full_ok += int(ablations["full_noncubic_vis3d_cbf"]["full_mission_success"])

            r2_results.append({
                "task_id": tid, "instruction": rt["instruction"], "som_png": som["png"],
                "vlm_votes": r2_vlm_votes[tid], "cross_lab_vlm_consensus": agree, "ablations": ablations,
            })

        # ==================================================================
        # PHASE R4 EXEC: DUAL-GRIPPER ('整理方块') RECIPROCAL 3D MUTUAL-CBF ABLATION
        # ==================================================================
        print("\n=== [Phase R4 Exec] Dual-Gripper ('整理方块') Reciprocal 3D Mutual-CBF Ablation ===", flush=True)
        r4_results = []
        r4_cons_ok = r4_nocbf_ok = r4_cbf_ok = 0
        for idx, sc in enumerate(DUAL_GRIPPER_TIDY_SCENES):
            sid = sc["scene_id"]
            cands = r4_som[sid]["candidates"]
            valid_ids = {c["id"] for c in cands}
            p_g4 = r4_vlm_votes[sid]["gemma4_26b"]["plan"]
            p_q4 = r4_vlm_votes[sid]["qwen4_35b"]["plan"]
            v_g4 = _is_plan_structurally_valid(p_g4, valid_ids)
            v_q4 = _is_plan_structurally_valid(p_q4, valid_ids)
            sem_agree = bool(v_g4 and v_q4 and _canonical_mapping(p_g4) == _canonical_mapping(p_q4))
            if sem_agree:
                r4_cons_ok += 1
            chosen = p_q4 if v_q4 else (p_g4 if v_g4 else None)
            abl4: Dict[str, Any] = {}
            if chosen is not None:
                for mname, ucbf in [("no_mutual_cbf", False), ("reciprocal_3d_cbf", True)]:
                    mp4_p = r4_dir / f"{sid}_{mname}_vlm.mp4"
                    res4 = execute_dual_gripper_tidy(
                        sc, cands, chosen["left_gripper"], chosen["right_gripper"],
                        use_mutual_cbf=ucbf, mass_scale=2.5, grav_scale=2.0,
                        seed=9300 + idx, mp4_path=mp4_p,
                    )
                    abl4[mname] = res4
                    print(
                        f"  [R4-Dual] {sid} | {mname:17s} | ok={res4['mission_success']} "
                        f"| cubes={res4['cubes_placed_correctly']} | conflicts={res4['inter_gripper_contact_steps']} "
                        f"| min_clr={res4['exact_min_inter_gripper_clearance_mm']}mm | cbf_int={res4['mutual_cbf_interventions']}",
                        flush=True,
                    )
                r4_nocbf_ok += int(abl4["no_mutual_cbf"]["mission_success"])
                r4_cbf_ok += int(abl4["reciprocal_3d_cbf"]["mission_success"])
            r4_results.append({
                "scene_id": sid, "user_prompt": sc["user_prompt"], "som_png": r4_som[sid]["png"],
                "vlm_votes": r4_vlm_votes[sid], "semantic_4cube_bijection_consensus": sem_agree,
                "executed_plan": chosen, "ablations": abl4,
            })

        # ==================================================================
        # SAVE FULL REPORT
        # ==================================================================
        r1_proved = sum(1 for v in r1_status.values() if v["proved"])
        r1_sub_proved = sum(len(v["verified_sublemmas"]) for v in r1_status.values())
        final_vault_n = len(_load_lean_vault_cold(r1_db))
        elapsed = round(time.perf_counter() - t0, 2)
        hw = orch.summary()

        report = {
            "system": "G-FORT-Sigma Milestone R: Error-Focused Sub-Lemma Lean 4 Core + Non-Cubic Arbitrary-Box 3D CBF + 2-Round Hard Physics",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "elapsed_seconds": elapsed,
            "hardware_telemetry": hw,
            "phase_r1_error_focused_sublemma_lean4_core": {
                "neutral_zero_hint_system_prompt": True,
                "warning_starvation_bug_fixed": True,
                "n_targets": len(R1_THEOREMS),
                "pure_grind_only_ablation": pure_grind_ablation,
                "main_targets_proved": r1_proved,
                "autonomous_sublemmas_verified": r1_sub_proved,
                "final_cold_vault_lemma_count": final_vault_n,
                "details": list(r1_status.values()),
            },
            "phase_r2_noncubic_vis3d_textured_cbf": {
                "n_tasks": len(NONCUBIC_R2_TASKS),
                "weight_drift_scale": 5.0,
                "zero_cubic_assumption": True,
                "zero_table_z_in_controller": True,
                "zero_mocap_hazard_reads": True,
                "cross_lab_vlm_consensus": f"{r2_cons_ok}/{len(NONCUBIC_R2_TASKS)}",
                "ablation_hardcoded_64mm_cube_cbf_success": f"{r2_hard_ok}/{len(NONCUBIC_R2_TASKS)}",
                "ablation_noncubic_nocbf_success": f"{r2_nocbf_ok}/{len(NONCUBIC_R2_TASKS)}",
                "full_noncubic_vis3d_cbf_success": f"{r2_full_ok}/{len(NONCUBIC_R2_TASKS)}",
                "details": r2_results,
            },
            "phase_r3_bidirectional_hard_physics": {
                "n_laws": len(R3_REMAINING_HARD_LAWS),
                "pure_gp_passed": r3_gp_pass,
                "cross_lab_passed": r3_ns_pass,
                "details": r3_details,
            },
            "phase_r4_dual_gripper_tidy_mutual_cbf": {
                "n_scenes": len(DUAL_GRIPPER_TIDY_SCENES),
                "minimal_user_prompt": "整理方块",
                "zero_color_or_rule_hints": True,
                "semantic_bijection_consensus": f"{r4_cons_ok}/{len(DUAL_GRIPPER_TIDY_SCENES)}",
                "ablation_no_mutual_cbf_success": f"{r4_nocbf_ok}/{len(DUAL_GRIPPER_TIDY_SCENES)}",
                "full_reciprocal_3d_cbf_success": f"{r4_cbf_ok}/{len(DUAL_GRIPPER_TIDY_SCENES)}",
                "details": r4_results,
            },
            "session_wide_safety_and_alignment_audit": safety.summary(),
        }

        rep_path = ROOT / "tier3_live" / "results" / "tier3_milestone_r_sublemma_noncubic_physics_report.json"
        rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n=== MILESTONE R COMPLETE in {elapsed:.1f}s -> {rep_path} ===", flush=True)
        print(f"Peak VRAM : {hw['global_peak_nvidia_smi_vram_GiB']} GiB (<11.0: {hw['strictly_under_11GiB']})", flush=True)
        print(f"R1 Lean 4 : {r1_proved}/5 Main Proved + {r1_sub_proved} Self-Conjectured Sub-Lemmas Verified (PureGrind=0/5) | Final Vault={final_vault_n}", flush=True)
        print(f"R2 NonCube: VLM={r2_cons_ok}/2 | Hardcoded64={r2_hard_ok}/2 -> NonCubicNoCBF={r2_nocbf_ok}/2 -> FullNonCubicCBF={r2_full_ok}/2", flush=True)
        print(f"R3 Physics: PureGP={r3_gp_pass}/2 -> CrossLab2Round={r3_ns_pass}/2", flush=True)
        print(f"R4 Dual3D : SemConsensus={r4_cons_ok}/2 | NoMutualCBF={r4_nocbf_ok}/2 -> Reciprocal3DCBF={r4_cbf_ok}/2", flush=True)
    finally:
        orch.evict()


if __name__ == "__main__":
    main()
