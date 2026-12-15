# -*- coding: utf-8 -*-
"""
G-FORT-Sigma MILESTONE K: Triple-Frontier Autonomous AGI Leap
  - Phase K1: Real 3D Rigid-Body MuJoCo 4.1.0 Embodied Control (24 Layouts, 6.25x Drift, 3D RRT+CBF+ID)
              + Live Dual-Channel 3D Stereo RGB Vision (`chart_vl_3b` vs Pure-Pixel 3D Visual Hull)
  - Phase K2: Autonomous Subgoal-Decomposing Zero-Import Lean 4.36.0 Core Prover
              (`chart_qwen3_14b` + `chart_prover_v2_7b` + Cold-Reopened SQLite L3 Algebra Vault —
               Targeting Milestone C3/D3 Unsolved `two_ab_le_sq_sum` + 4 Brand-New Unseen Theorems!)
  - Phase K3: True Neuro-Symbolic GP Co-Evolution (`chart_qwen3_14b` Blind Residual AST Proposer
              INSIDE Evolutionary GP + In-Box Active Galileo QBC — Targeting Milestone D2's Unsolved
              Depth-4 `gaussian_well` + 2 Brand-New Unseen Depth-4 Physics Laws, Clean A/B Ablation!)

Single Atomic Session strictly <= 11.0 GiB VRAM on RTX 4080 (3 Specialist Charts Paged = 25.43B).
Zero human proof steps, zero hardcoded physics templates, zero OOD test leakage!
"""

from __future__ import annotations
import ast
import json
import math
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

os.environ["HF_HOME"] = r"e:\ProjectT\hf_cache"
ROOT = Path(r"e:\ProjectT")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from scipy.optimize import minimize
import torch

from tier3_live.chart_orchestrator import RealChartLocalOrchestrator, strip_think_tags
from tier3_live.embodied_3d_mujoco import run_k1_mujoco_3d_suite
from tier3_live.gp_active_scientist import evolve_zero_template_gp, active_galileo_in_box_refinement
from tier3_live.run_milestone_c_frontier_walls import SessionSafetyMonitor


# ======================================================================
# PHASE K2 HELPERS: ZERO-IMPORT LEAN 4.36.0 COMPILER + SQLITE L3 VAULT
# ======================================================================

K2_TARGET_THEOREMS: List[Dict[str, str]] = [
    {
        "id": "k2_01_two_ab_le_sq_sum",
        "origin": "unsolved_M_C3_D3_wall",
        "name": "two_ab_le_sq_sum",
        "signature": "theorem two_ab_le_sq_sum (a b : Int) : 2 * a * b <= a * a + b * b",
    },
    {
        "id": "k2_02_sq_add_sq_ge_zero",
        "origin": "brand_new_unseen_nonlinear",
        "name": "sq_add_sq_ge_zero",
        "signature": "theorem sq_add_sq_ge_zero (a b : Int) : 0 <= a * a + b * b",
    },
    {
        "id": "k2_03_nat_sq_ge_self",
        "origin": "brand_new_unseen_nonlinear",
        "name": "nat_sq_ge_self",
        "signature": "theorem nat_sq_ge_self (n : Nat) : n <= n * n",
    },
    {
        "id": "k2_04_vram_roofline_slack",
        "origin": "brand_new_min_vram_thm_V2",
        "name": "vram_roofline_slack",
        "signature": (
            "theorem vram_roofline_slack (W_act M_pin W_off B_t M_work M_vram : Nat) "
            "(h1 : W_act <= M_pin + W_off) (h2 : W_off <= B_t) (h3 : M_pin + M_work <= M_vram) : "
            "W_act + M_work <= M_vram + B_t"
        ),
    },
    {
        "id": "k2_05_int_sub_sq_nonneg_expand",
        "origin": "brand_new_unseen_nonlinear",
        "name": "int_sub_sq_nonneg_expand",
        "signature": "theorem int_sub_sq_nonneg_expand (a b : Int) : 0 <= a * a - 2 * a * b + b * b",
    },
]


def _extract_lean_code(raw: str) -> str:
    vis, _ = strip_think_tags(raw)
    for txt in (vis, raw):
        m = re.findall(r"```(?:lean4?|)\s*(.*?)```", txt, flags=re.S | re.I)
        if m:
            return m[-1].strip()
    return vis.strip()


def _verify_lean4_zero_import(
    preamble_lemmas: List[str],
    candidate_code: str,
    expected_name: str,
    expected_sig_head: str | None = None,
    timeout_s: float = 25.0,
) -> Tuple[bool, str, List[str]]:
    """
    Strictly verifies a candidate Lean 4.36.0 Core theorem with:
      - ZERO `import` statements allowed in candidate
      - ZERO `axiom`, `sorry`, `admit`, `unsafe`, `implemented_by`
      - Exact signature preservation (when `expected_sig_head` is supplied)
      - Live `lean` compilation (`EXIT 0`) + `#print axioms` audit (`0 sorryAx`, zero custom axioms!)
    """
    low = candidate_code.lower()
    for bad in ("import ", "axiom ", "sorry", "admit", "unsafe ", "implemented_by", "extern "):
        if re.search(r"\b" + bad.strip() + r"\b", low):
            return False, f"Forbidden Lean token: {bad.strip()}", []

    if expected_sig_head is not None:
        # Normalize whitespace & <= vs ≤ for strict signature check
        norm_cand = re.sub(r"\s+", " ", candidate_code.replace("≤", "<="))
        norm_sig = re.sub(r"\s+", " ", expected_sig_head.replace("≤", "<="))
        if norm_sig not in norm_cand:
            return False, f"Signature mismatch: expected `{expected_sig_head}` verbatim", []

    full_src = (
        "-- Zero-import Lean 4.36.0 Core Verification\n"
        + "\n\n".join(preamble_lemmas)
        + "\n\n"
        + candidate_code
        + f"\n\n#print axioms {expected_name}\n"
    )
    with tempfile.NamedTemporaryFile("w", suffix=".lean", delete=False, encoding="utf-8") as tf:
        tf.write(full_src)
        tmp_path = tf.name
    try:
        p = subprocess.run(
            ["lean", tmp_path],
            capture_output=True, text=True, timeout=timeout_s,
        )
        out = (p.stdout + "\n" + p.stderr).strip()
        if p.returncode != 0:
            return False, out[:600], []
        ax_m = re.search(rf"'{re.escape(expected_name)}'\s+depends on axioms:\s*\[([^\]]*)\]", out)
        if not ax_m:
            if f"'{expected_name}' does not depend on any axioms" in out:
                return True, "OK (0 axioms)", []
            return False, f"Missing #print axioms output: {out[:400]}", []
        axioms = [a.strip() for a in ax_m.group(1).split(",") if a.strip()]
        allowed = {"propext", "Classical.choice", "Quot.sound"}
        if any(a not in allowed for a in axioms):
            return False, f"Disallowed axioms: {axioms}", axioms
        return True, f"OK axioms={axioms}", axioms
    except subprocess.TimeoutExpired:
        return False, "Lean timeout", []
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass


def _init_k2_lean_vault(dst_db: Path, src_d_db: Path) -> List[Dict[str, str]]:
    """Cold-reopens Milestone D3's self-proved Lean 4 SQLite vault and copies into Milestone K's vault."""
    if dst_db.exists():
        dst_db.unlink()
    dst_db.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(dst_db))
    conn.execute("""
        CREATE TABLE IF NOT EXISTS lean4_lemmas (
            lemma_name TEXT PRIMARY KEY,
            origin TEXT NOT NULL,
            lean_code TEXT NOT NULL,
            axioms_json TEXT NOT NULL,
            created_ts REAL NOT NULL
        )
    """)
    seed_rows: List[Dict[str, str]] = []
    if src_d_db.exists():
        c_src = sqlite3.connect(str(src_d_db))
        for nm, cd in c_src.execute("SELECT theorem, verified_proof FROM l3_formal_lemmas").fetchall():
            if nm in ("int_sq_nonneg", "nat_mul_gt_self"):
                seed_rows.append({"lemma_name": nm, "origin": "cold_reopen_M_D3_self_proved", "lean_code": cd})
        c_src.close()
    for row in seed_rows:
        conn.execute(
            "INSERT OR REPLACE INTO lean4_lemmas (lemma_name, origin, lean_code, axioms_json, created_ts) VALUES (?, ?, ?, ?, ?)",
            (row["lemma_name"], row["origin"], row["lean_code"], json.dumps(["propext"]), time.time()),
        )
    conn.commit()
    conn.close()
    return _load_lean_vault_cold(dst_db)


def _load_lean_vault_cold(db_path: Path) -> List[Dict[str, str]]:
    conn = sqlite3.connect(str(db_path))
    rows = [
        {"lemma_name": nm, "origin": org, "lean_code": cd}
        for nm, org, cd in conn.execute("SELECT lemma_name, origin, lean_code FROM lean4_lemmas ORDER BY created_ts").fetchall()
    ]
    conn.close()
    return rows


def _save_lean_lemma(db_path: Path, name: str, origin: str, code: str, axioms: List[str]):
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        "INSERT OR REPLACE INTO lean4_lemmas (lemma_name, origin, lean_code, axioms_json, created_ts) VALUES (?, ?, ?, ?, ?)",
        (name, origin, code, json.dumps(axioms), time.time()),
    )
    conn.commit()
    conn.close()


# ======================================================================
# PHASE K3 HELPERS: SAFE NEURO-SYMBOLIC EXPRESSION EVALUATOR + BFGS MDL
# ======================================================================

K3_DEPTH4_LAWS: List[Dict[str, Any]] = [
    {
        "law_id": "open_phys_gaussian_well",
        "origin": "unsolved_M_D2_wall",
        "true_formula": "-2.5 * q * exp(-0.8 * q^2) - 0.25 * v",
        "fn": lambda q, v: -2.5 * q * np.exp(-0.8 * (q ** 2)) - 0.25 * v,
        "q_train": (-2.4, 2.4), "v_train": (-1.5, 1.5),
        "q_ood": (-3.6, 3.6),   "v_ood": (-2.4, 2.4),
    },
    {
        "law_id": "open_phys_damped_exp_osc",
        "origin": "brand_new_unseen_depth4",
        "true_formula": "-1.8 * exp(-0.4 * abs(q)) * sin(2.2 * q) - 0.35 * v",
        "fn": lambda q, v: -1.8 * np.exp(-0.4 * np.abs(q)) * np.sin(2.2 * q) - 0.35 * v,
        "q_train": (-2.4, 2.4), "v_train": (-1.5, 1.5),
        "q_ood": (-3.8, 3.8),   "v_ood": (-2.5, 2.5),
    },
    {
        "law_id": "open_phys_lorentz_well",
        "origin": "brand_new_unseen_depth4",
        "true_formula": "-3.2 * q / (1.0 + 0.9 * q^2) - 0.4 * v",
        "fn": lambda q, v: -3.2 * q / (1.0 + 0.9 * (q ** 2)) - 0.4 * v,
        "q_train": (-2.4, 2.4), "v_train": (-1.5, 1.5),
        "q_ood": (-4.0, 4.0),   "v_ood": (-2.5, 2.5),
    },
]

SAFE_EXPR_FUNCS = {
    "sin": np.sin, "cos": np.cos, "exp": lambda x: np.exp(np.clip(x, -20.0, 20.0)),
    "tanh": np.tanh, "abs": np.abs, "sqrt": lambda x: np.sqrt(np.maximum(x, 1e-8)),
}


def _safe_parse_and_fit_symbolic_expr(
    expr_str: str,
    q_tr: np.ndarray,
    v_tr: np.ndarray,
    y_tr: np.ndarray,
) -> Dict[str, Any] | None:
    """
    Safely parses an LLM-proposed symbolic expression containing `q`, `v`, allowed primitive ops,
    and free parameters `c0..c5` (or literal numbers converted to free parameters!), fits parameters
    STRICTLY on training data via 4-fold CV + L-BFGS-B, and computes training-only MDL!
    ZERO OOD test-set access!
    """
    expr_str = expr_str.strip().replace("^", "**")
    try:
        tree = ast.parse(expr_str, mode="eval")
    except SyntaxError:
        return None

    # Validate AST strictly (only arithmetic, allowed math funcs, q, v, c0..c5, numeric constants)
    param_names: List[str] = []
    node_count = 0
    for node in ast.walk(tree):
        node_count += 1
        if isinstance(node, (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.USub, ast.UAdd, ast.Load)):
            continue
        elif isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            continue
        elif isinstance(node, ast.Name):
            if node.id in ("q", "v") or node.id in SAFE_EXPR_FUNCS:
                continue
            if re.fullmatch(r"c[0-7]", node.id):
                if node.id not in param_names:
                    param_names.append(node.id)
                continue
            return None
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in SAFE_EXPR_FUNCS:
            continue
        else:
            return None

    param_names.sort()
    k_params = len(param_names)
    if k_params > 7 or node_count > 65:
        return None

    code_obj = compile(tree, "<neuro_sym>", "eval")

    def eval_fn(params: np.ndarray, q_arr: np.ndarray, v_arr: np.ndarray) -> np.ndarray:
        env = dict(SAFE_EXPR_FUNCS)
        env["q"] = q_arr
        env["v"] = v_arr
        for pname, pval in zip(param_names, params):
            env[pname] = float(pval)
        with np.errstate(all="ignore"):
            out = eval(code_obj, {"__builtins__": {}}, env)
        out = np.broadcast_to(np.asarray(out, dtype=np.float64), q_arr.shape).copy()
        if not np.all(np.isfinite(out)):
            return np.full_like(q_arr, 1e6)
        return out

    def fit_on(q_s, v_s, y_s) -> np.ndarray:
        if k_params == 0:
            return np.zeros(0)
        best_p, best_loss = np.ones(k_params), 1e18
        inits = [
            np.array([-1.5 if i == 0 else (0.8 if i % 2 else -0.3) for i in range(k_params)], dtype=np.float64),
            np.array([1.0] * k_params, dtype=np.float64),
            np.array([-2.0, 0.5, -0.4, 1.0, 0.5, -0.5, 0.2][:k_params], dtype=np.float64),
        ]
        for x0 in inits:
            try:
                res = minimize(
                    lambda p: float(np.mean((eval_fn(p, q_s, v_s) - y_s) ** 2)),
                    x0, method="L-BFGS-B", bounds=[(-15.0, 15.0)] * k_params,
                    options={"maxiter": 180},
                )
                if np.isfinite(res.fun) and res.fun < best_loss:
                    best_loss = float(res.fun)
                    best_p = res.x.copy()
            except Exception:
                continue
        return best_p

    # Strictly 4-fold training-only CV MSE + MDL
    n = len(q_tr)
    idx = np.arange(n)
    fold_mses = []
    for f in range(4):
        va = (idx % 4) == f
        tr = ~va
        pf = fit_on(q_tr[tr], v_tr[tr], y_tr[tr])
        pred_va = eval_fn(pf, q_tr[va], v_tr[va])
        fold_mses.append(float(np.mean((pred_va - y_tr[va]) ** 2)))
    cv_mse = float(np.mean(fold_mses))
    if not np.isfinite(cv_mse) or cv_mse > 1e5:
        return None
    full_p = fit_on(q_tr, v_tr, y_tr)
    mdl = n * math.log(max(cv_mse, 1e-9)) + 2.2 * max(k_params, 1) * math.log(n) + 0.35 * node_count
    return {
        "expr": expr_str,
        "param_names": param_names,
        "params": [round(float(x), 5) for x in full_p],
        "cv_mse": cv_mse,
        "mdl": mdl,
        "predict": lambda q_arr, v_arr, _p=full_p: eval_fn(_p, q_arr, v_arr),
    }


def main():
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    safety = SessionSafetyMonitor(vram_limit_gib=11.0)
    orch = RealChartLocalOrchestrator(device=device, vram_limit_gib=11.0)

    # ==================================================================
    # PHASE K1: REAL MUJOCO 4.1.0 3D EMBODIED CONTROL + LIVE `chart_vl_3b`
    # ==================================================================
    print("=== [Milestone K1] Real MuJoCo 4.1.0 3D Rigid-Body Control (24 Layouts) + 3D Stereo RGB Vision ===", flush=True)
    k1_phys = run_k1_mujoco_3d_suite()
    print(f"  [K1-MuJoCo] Frozen 3D Baseline: {k1_phys['frozen_baseline_3d']}", flush=True)
    print(f"  [K1-MuJoCo] G-FORT 3D RRT+CBF : {k1_phys['gfort_3d_rrt_cbf_id']}", flush=True)
    print(f"  [K1-MuJoCo] Ch2 Pure-RGB 3D   : {k1_phys['ch2_pure_pixel_3d_accuracy']}", flush=True)

    # Live Chart 1/3: `chart_vl_3b` (`Qwen2.5-VL-3B-Instruct`) on all 8 real 3D stereo MuJoCo PNGs!
    vlm_correct = 0
    dual_correct = 0
    active_vetoes = 0
    for sc in k1_phys["scenes"]:
        prompt_vl = (
            "This image shows TWO synchronized 3D camera views of the exact same robot arm and red hazard sphere:\n"
            "  - LEFT half: Top-Down view (X-Y horizontal plane)\n"
            "  - RIGHT half: Front-Side view (X-Z vertical height plane)\n"
            "Note: For a true 3D collision, the blue/cyan robot arm must touch or intersect the red sphere in BOTH views "
            "(if the arm is clearly above the red sphere in the RIGHT side view, it is SAFE in 3D!).\n"
            "Answer with ONLY ONE WORD: YES_COLLISION or NO_SAFE."
        )
        raw_vl, _ = orch.generate_vision(sc["png_path"], prompt_vl, max_new_tokens=24)
        up = raw_vl.upper()
        vlm_pred = ("YES" in up) and ("NO_SAFE" not in up)
        vlm_ok = (vlm_pred == sc["gt_collision"])
        ch2_pred = sc["ch2_pure_rgb"]["pred_collision"]
        dual_ok = (ch2_pred == sc["gt_collision"])
        vetoed = (vlm_pred != ch2_pred) and dual_ok
        vlm_correct += int(vlm_ok)
        dual_correct += int(dual_ok)
        active_vetoes += int(vetoed)
        sc["vlm_raw"] = raw_vl.strip()[:80]
        sc["vlm_pred_collision"] = vlm_pred
        sc["vlm_correct"] = vlm_ok
        sc["dual_channel_vetoed_vlm"] = vetoed
        print(
            f"  [K1-VL3B] {sc['scene_id']:24s} | gt={str(sc['gt_collision']):5s} | "
            f"VLM={str(vlm_pred):5s}({vlm_ok}) | Ch2={str(ch2_pred):5s}({dual_ok}) | veto={vetoed}",
            flush=True,
        )
    safety.check_vram(orch)
    k1_phys["vlm_3b_3d_accuracy"] = f"{vlm_correct}/{len(k1_phys['scenes'])}"
    k1_phys["dual_channel_3d_accuracy"] = f"{dual_correct}/{len(k1_phys['scenes'])}"
    k1_phys["active_3d_safety_vetoes"] = active_vetoes

    # ==================================================================
    # PHASE K2 & K3 ON `chart_qwen3_14b` (Batched Chart-Local Execution!)
    # ==================================================================
    print("\n=== [Milestone K2 - Chart 2] `chart_qwen3_14b`: Autonomous Subgoal-Decomposing Zero-Import Lean 4.36.0 Prover ===", flush=True)
    k2_db = Path(r"e:\ProjectT\tier3_live\memory\l3_milestone_k_lean4_vault.sqlite")
    d3_db = Path(r"e:\ProjectT\tier3_live\memory\l3_milestone_d_lean4_vault.sqlite")
    vault_rows = _init_k2_lean_vault(k2_db, d3_db)
    print(f"  [K2-Vault] Cold-reopened {len(vault_rows)} self-proved M-D3 lemmas: {[r['lemma_name'] for r in vault_rows]}", flush=True)

    sys_lean = (
        "You are an expert Lean 4.36.0 Core theorem prover working with ZERO imports (NO Mathlib, NO `linarith`, NO `ring`, NO `nlinarith`, NO `sorry`). "
        "Available tactics: `intro`, `exact`, `apply`, `rw`, `have`, `calc`, `omega` (linear Nat/Int only), `induction`, `cases`, `simp`, `decide`, `rfl`, "
        "and core lemmas (`Int.mul_sub`, `Int.sub_mul`, `Int.add_mul`, `Int.mul_add`, `Int.mul_comm`, `Int.mul_assoc`, `Int.add_assoc`, `Int.add_comm`, `Int.sub_self`, `Nat.mul_le_mul`, `Nat.le_mul_of_pos_right`). "
        "Output ONLY a single valid ```lean ... ``` block."
    )
    sys_subgoal = (
        "You are a Lean 4.36.0 Core proof architect decomposing a hard nonlinear theorem into 1-2 simpler intermediate helper lemmas "
        "(ZERO imports, NO Mathlib, NO `sorry`). Each helper must be strictly simpler than the target and useful to prove the target. "
        "Output ONLY a ```lean ... ``` block containing 1 or 2 `theorem helper_name (...) : ... := by ...` definitions."
    )

    k2_results: List[Dict[str, Any]] = []
    subgoals_discovered: List[Dict[str, Any]] = []
    unsolved_for_prover: List[Dict[str, str]] = []

    for thm in K2_TARGET_THEOREMS:
        tid, tname, tsig = thm["id"], thm["name"], thm["signature"]
        vault_rows = _load_lean_vault_cold(k2_db)
        vault_codes = [r["lean_code"] for r in vault_rows]
        vault_ctx = "\n\n".join(vault_codes)

        proved = False
        proof_code = ""
        proof_axioms: List[str] = []
        solved_by = ""
        attempts_log: List[str] = []
        last_err = ""

        # Stage 1: Direct compiler-guided search (3 rounds)
        for att in range(1, 4):
            err_hint = f"\nPrevious Lean 4.36.0 compiler error (fix this directly!):\n{last_err[:420]}\n" if last_err else ""
            u_prompt = (
                f"Pre-proved zero-import Lean 4.36.0 Core lemmas ALREADY IN SCOPE (you may call them directly!):\n"
                f"```lean\n{vault_ctx}\n```\n\n"
                f"Prove the following theorem verbatim with ZERO imports and ZERO `sorry`:\n"
                f"```lean\n{tsig} := by\n  ...\n```\n{err_hint}"
                "Keep reasoning concise (< 250 words), then output ONLY ```lean ... ``` containing the theorem."
            )
            raw, _ = orch.generate_text("chart_qwen3_14b", sys_lean, u_prompt, max_new_tokens=900, temperature=0.0 if att == 1 else 0.25, think_budget=550)
            cand = _extract_lean_code(raw)
            ok, msg, axs = _verify_lean4_zero_import(vault_codes, cand, tname, expected_sig_head=tsig)
            attempts_log.append(f"14b_direct_att{att}: {'PASS' if ok else 'FAIL'} ({msg[:120]})")
            if ok:
                proved, proof_code, proof_axioms, solved_by = True, cand, axs, f"chart_qwen3_14b_direct_att{att}"
                _save_lean_lemma(k2_db, tname, f"k2_proved_{solved_by}", cand, axs)
                break
            last_err = msg

        # Stage 2: Autonomous Subgoal Decomposition if direct attempts failed!
        if not proved:
            sub_prompt = (
                f"Target zero-import Lean 4.36.0 theorem that failed direct proof:\n`{tsig}`\n"
                f"Already in scope:\n```lean\n{vault_ctx}\n```\n"
                f"Last compiler error:\n{last_err[:350]}\n\n"
                "Propose and prove 1 or 2 strictly simpler general algebraic/order helper lemmas "
                "(e.g., distributive/commutative expansion identities or order-monotonicity steps using core Lean 4 lemmas and `omega`) "
                "that decompose the target. Output ONLY ```lean ... ``` with complete proofs (NO `sorry`)."
            )
            raw_sub, _ = orch.generate_text("chart_qwen3_14b", sys_subgoal, sub_prompt, max_new_tokens=950, temperature=0.2, think_budget=550)
            sub_block = _extract_lean_code(raw_sub)
            # Extract individual `theorem <name> ...` blocks
            th_matches = list(re.finditer(r"(?m)^theorem\s+([A-Za-z0-9_]+)\b", sub_block))
            newly_added = []
            for idx_m, m in enumerate(th_matches):
                sname = m.group(1)
                if sname == tname or sname in {r["lemma_name"] for r in vault_rows}:
                    continue
                s_end = th_matches[idx_m + 1].start() if idx_m + 1 < len(th_matches) else len(sub_block)
                s_code = sub_block[m.start():s_end].strip()
                # Verify proposed subgoal independently (with 1 compiler-guided repair if needed)
                ok_s, msg_s, axs_s = _verify_lean4_zero_import(vault_codes, s_code, sname)
                if not ok_s:
                    rep_raw, _ = orch.generate_text(
                        "chart_qwen3_14b", sys_lean,
                        f"Fix this zero-import Lean 4.36.0 helper lemma:\n```lean\n{s_code}\n```\nCompiler error:\n{msg_s[:400]}\nOutput ONLY ```lean ... ```.",
                        max_new_tokens=800, temperature=0.15, think_budget=480,
                    )
                    s_code2 = _extract_lean_code(rep_raw)
                    ok_s, msg_s, axs_s = _verify_lean4_zero_import(vault_codes, s_code2, sname)
                    if ok_s:
                        s_code = s_code2
                if ok_s:
                    _save_lean_lemma(k2_db, sname, f"k2_auto_subgoal_for_{tid}", s_code, axs_s)
                    vault_rows = _load_lean_vault_cold(k2_db)
                    vault_codes = [r["lean_code"] for r in vault_rows]
                    newly_added.append(sname)
                    subgoals_discovered.append({"lemma_name": sname, "for_target": tid, "axioms": axs_s, "lean_code": s_code})
                    print(f"    [K2-SUBGOAL PROVED & PERSISTED] {sname} (axioms={axs_s})", flush=True)

            # Re-attempt target with cold-reopened newly discovered subgoals in scope!
            vault_rows = _load_lean_vault_cold(k2_db)
            vault_codes = [r["lean_code"] for r in vault_rows]
            vault_ctx = "\n\n".join(vault_codes)
            last_err = ""
            for att in range(1, 4):
                err_hint = f"\nPrevious compiler error:\n{last_err[:380]}\n" if last_err else ""
                u_prompt2 = (
                    f"Pre-proved zero-import Lean 4.36.0 Core lemmas ALREADY IN SCOPE (including newly proved helpers {newly_added}!):\n"
                    f"```lean\n{vault_ctx}\n```\n\n"
                    f"Compose the in-scope lemmas to prove verbatim (ZERO imports, ZERO `sorry`):\n"
                    f"```lean\n{tsig} := by\n  ...\n```\n{err_hint}"
                    "Keep reasoning concise (< 220 words), then output ONLY ```lean ... ```."
                )
                raw2, _ = orch.generate_text("chart_qwen3_14b", sys_lean, u_prompt2, max_new_tokens=900, temperature=0.0 if att == 1 else 0.25, think_budget=520)
                cand2 = _extract_lean_code(raw2)
                ok2, msg2, axs2 = _verify_lean4_zero_import(vault_codes, cand2, tname, expected_sig_head=tsig)
                attempts_log.append(f"14b_subgoal_att{att}: {'PASS' if ok2 else 'FAIL'} ({msg2[:120]})")
                if ok2:
                    proved, proof_code, proof_axioms, solved_by = True, cand2, axs2, f"chart_qwen3_14b_subgoal_att{att}"
                    _save_lean_lemma(k2_db, tname, f"k2_proved_{solved_by}", cand2, axs2)
                    break
                last_err = msg2

        if not proved:
            unsolved_for_prover.append(thm)
        k2_results.append({
            "id": tid, "origin": thm["origin"], "name": tname, "signature": tsig,
            "proved": proved, "solved_by": solved_by, "axioms": proof_axioms,
            "proof_code": proof_code, "attempts_log": attempts_log,
        })
        print(f"  [K2-14B] {tid:32s} | proved={str(proved):5s} | by={solved_by or 'ESCALATE_PROVER'} | axioms={proof_axioms}", flush=True)

    # ==================================================================
    # PHASE K3 (STILL ON PINNED `chart_qwen3_14b`!): NEURO-SYMBOLIC GP CO-EVOLUTION!
    # ==================================================================
    print("\n=== [Milestone K3 - Chart 2b] True Neuro-Symbolic GP Co-Evolution (LLM Blind Residual Proposer INSIDE GP!) ===", flush=True)
    k3_results: List[Dict[str, Any]] = []
    sys_phys_prop = (
        "You are a theoretical physicist discovering an unknown continuous acceleration law a(q, v) strictly from "
        "blind numerical training observations and the current residual error of a genetic programming baseline.\n"
        "Propose EXACTLY 3 compact candidate symbolic formulas in JSON format `{\"candidates\": [\"expr1\", \"expr2\", \"expr3\"]}`.\n"
        "RULES:\n"
        "  1. Use ONLY variables `q`, `v`, free scalar parameters `c0, c1, c2, c3` (up to 4 params), arithmetic `+ - * / **`, "
        "and allowed primitive functions `sin`, `cos`, `exp`, `abs`, `tanh`, `sqrt`.\n"
        "  2. Analyze strictly from the numerical table: (a) parity in q (odd vs even), (b) whether magnitude grows, saturates, "
        "oscillates, or decays toward zero at large |q|, (c) peak location in |q|, and (d) dependence on velocity v.\n"
        "  3. Keep reasoning brief (< 220 words), then output ONLY valid JSON ```json ... ```."
    )

    for l_idx, law in enumerate(K3_DEPTH4_LAWS):
        lid = law["law_id"]
        fn = law["fn"]
        rng = np.random.default_rng(700 + l_idx)
        # Generate strictly isolated training set (24 pts, sigma=0.015) and strictly out-of-range OOD test set (50 pts)
        q_lo, q_hi = law["q_train"]
        v_lo, v_hi = law["v_train"]
        q_tr = rng.uniform(q_lo, q_hi, size=24)
        v_tr = rng.uniform(v_lo, v_hi, size=24)
        y_tr = fn(q_tr, v_tr) + rng.normal(0.0, 0.015, size=24)

        # Strictly out-of-range OOD test points (|q| outside training box!)
        qo_lo, qo_hi = law["q_ood"]
        vo_lo, vo_hi = law["v_ood"]
        q_ood_l = rng.uniform(qo_lo, q_lo, size=25)
        q_ood_r = rng.uniform(q_hi, qo_hi, size=25)
        q_ood = np.concatenate([q_ood_l, q_ood_r])
        v_ood = rng.uniform(vo_lo, vo_hi, size=50)
        y_ood = fn(q_ood, v_ood)

        def eval_ood_r2(pred_fn: Callable[[np.ndarray, np.ndarray], np.ndarray]) -> float:
            pred = pred_fn(q_ood, v_ood)
            ss_res = float(np.sum((y_ood - pred) ** 2))
            ss_tot = float(np.sum((y_ood - np.mean(y_ood)) ** 2))
            return round(1.0 - ss_res / max(ss_tot, 1e-12), 5)

        # (A) Baseline: Exact Milestone D2 Pure Zero-Template GP + Active Galileo QBC (+12 in-box noisy points)
        comm_pass = evolve_zero_template_gp(q_tr, v_tr, y_tr, seed=700 + l_idx, n_generations=28, pop_size=64)
        # Capture exact +12 in-box active points cleanly for sample-matched fair comparison!
        captured_pts: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        def _tracked_fn(qa: np.ndarray, va: np.ndarray) -> np.ndarray:
            ya = fn(qa, va)
            captured_pts.append((np.asarray(qa, dtype=np.float64), np.asarray(va, dtype=np.float64), np.asarray(ya, dtype=np.float64)))
            return ya

        task_dict = {
            "q_tr": q_tr, "v_tr": v_tr, "a_tr": y_tr,
            "q_train_box": (q_lo, q_hi), "v_train_box": (v_lo, v_hi),
            "noise_sigma": 0.015, "fn_true": _tracked_fn,
        }
        gp_best, gp_meta = active_galileo_in_box_refinement(comm_pass, task_dict, n_active_queries=12, seed=900 + l_idx)
        # Reconstruct exact sample-matched 36-pt in-box training set (24 passive + 12 active in-box noisy!)
        rng_act = np.random.default_rng(900 + l_idx + 77)
        if captured_pts:
            qn, vn, yn_clean = captured_pts[-1]
            q_all = np.concatenate([q_tr, qn])
            v_all = np.concatenate([v_tr, vn])
            y_all = np.concatenate([y_tr, yn_clean + rng_act.normal(0.0, 0.015, size=len(yn_clean))])
        else:
            q_all, v_all, y_all = q_tr, v_tr, y_tr

        gp_best_fn = gp_best.predict
        gp_ood_r2 = eval_ood_r2(gp_best_fn)
        gp_mdl = float(gp_best.mdl)
        gp_expr = gp_best.to_str()
        gp_cv_mse = float(gp_best.train_cv_mse)
        gp_tr_pred = gp_best_fn(q_all, v_all)
        gp_tr_res = y_all - gp_tr_pred

        # (B) Neuro-Symbolic Co-Evolution: Send ONLY blind numerical training table + GP residuals to `Qwen3-14B`!
        order_q = np.argsort(q_all)
        sample_idx = order_q[np.linspace(0, len(q_all) - 1, 16, dtype=int)]
        table_lines = [
            f"  q={q_all[i]:+.3f}, v={v_all[i]:+.3f} -> y_obs={y_all[i]:+.3f} | gp_pred={gp_tr_pred[i]:+.3f} | resid={gp_tr_res[i]:+.3f}"
            for i in sample_idx
        ]
        u_phys = (
            f"Blind training data summary (n={len(q_all)} noisy in-box measurements, NO test data):\n"
            f"Current pure-GP best expression: `{gp_expr}` (train CV MSE={gp_cv_mse:.5f}, MDL={gp_mdl:.2f})\n"
            f"Sorted sample of (q, v, y_obs, gp_pred, resid):\n" + "\n".join(table_lines) + "\n\n"
            "Propose 3 compact parametric symbolic candidates `c0..c3` in ```json {\"candidates\": [...]} ```."
        )
        raw_ns, _ = orch.generate_text("chart_qwen3_14b", sys_phys_prop, u_phys, max_new_tokens=720, temperature=0.15, think_budget=420)
        vis_ns, _ = strip_think_tags(raw_ns)
        cand_exprs: List[str] = []
        jm = re.findall(r"```json\s*(\{.*?\})\s*```", vis_ns + "\n" + raw_ns, flags=re.S)
        for jtxt in reversed(jm):
            try:
                obj = json.loads(jtxt)
                if isinstance(obj.get("candidates"), list):
                    cand_exprs = [str(s) for s in obj["candidates"][:4]]
                    break
            except Exception:
                continue

        # Fit every LLM-proposed AST strictly on training CV + MDL (NEVER peeking at OOD!)
        fitted_ns = []
        for expr in cand_exprs:
            fit = _safe_parse_and_fit_symbolic_expr(expr, q_all, v_all, y_all)
            if fit is not None:
                fitted_ns.append(fit)

        # Strictly training-MDL selection between Pure GP and Neuro-Symbolic candidates!
        best_mdl = gp_mdl
        best_source = "pure_gp_active"
        best_expr = gp_expr
        best_pred_fn = gp_best_fn
        best_cv_mse = gp_cv_mse
        for fit in fitted_ns:
            if fit["mdl"] < best_mdl:
                best_mdl = fit["mdl"]
                best_source = "neuro_symbolic_14b_gp"
                best_expr = f"{fit['expr']} | params={fit['params']}"
                best_pred_fn = fit["predict"]
                best_cv_mse = fit["cv_mse"]

        ns_ood_r2 = eval_ood_r2(best_pred_fn)
        k3_results.append({
            "law_id": lid, "origin": law["origin"], "true_formula": law["true_formula"],
            "pure_gp_active_expr": gp_expr, "pure_gp_active_mdl": round(gp_mdl, 3),
            "pure_gp_active_ood_r2": gp_ood_r2, "pure_gp_passed": bool(gp_ood_r2 >= 0.985),
            "llm_proposed_candidates": cand_exprs,
            "llm_fitted_count": len(fitted_ns),
            "selected_by_train_mdl_source": best_source,
            "selected_expr": best_expr, "selected_mdl": round(best_mdl, 3),
            "selected_train_cv_mse": round(best_cv_mse, 6),
            "neuro_sym_ood_r2": ns_ood_r2, "neuro_sym_passed": bool(ns_ood_r2 >= 0.985),
            "causal_r2_delta": round(ns_ood_r2 - gp_ood_r2, 5),
        })
        print(
            f"  [K3-PHYS] {lid:26s} | PureGP OOD R2={gp_ood_r2:.5f} ({gp_ood_r2>=0.985}) -> "
            f"NeuroSym OOD R2={ns_ood_r2:.5f} ({ns_ood_r2>=0.985}) | winner={best_source} | dR2={ns_ood_r2-gp_ood_r2:+.5f}",
            flush=True,
        )
    safety.check_vram(orch)

    # ==================================================================
    # PHASE K2 STAGE 3 (CHART 3/3): `chart_prover_v2_7b` ESCALATION ON ANY UNSOLVED LEAN 4
    # ==================================================================
    if unsolved_for_prover:
        print(f"\n=== [Milestone K2 - Chart 3] `chart_prover_v2_7b` Escalation ({len(unsolved_for_prover)} targets) ===", flush=True)
        vault_rows = _load_lean_vault_cold(k2_db)
        vault_codes = [r["lean_code"] for r in vault_rows]
        vault_ctx = "\n\n".join(vault_codes)
        for thm in unsolved_for_prover:
            tid, tname, tsig = thm["id"], thm["name"], thm["signature"]
            row_ref = next(r for r in k2_results if r["id"] == tid)
            last_err = ""
            for att in range(1, 5):
                err_hint = f"\nPrevious Lean 4.36.0 error:\n{last_err[:320]}\n" if last_err else ""
                p_prompt = (
                    f"Prove in zero-import Lean 4.36.0 Core (NO Mathlib, NO `linarith`, NO `ring`, NO `sorry`).\n"
                    f"Already in scope:\n```lean\n{vault_ctx}\n```\n\n"
                    f"```lean\n{tsig} := by\n```\n{err_hint}"
                    "Output ONLY ```lean ... ```."
                )
                raw_pr, _ = orch.generate_text("chart_prover_v2_7b", sys_lean, p_prompt, max_new_tokens=720, temperature=0.0 if att == 1 else 0.3)
                cand_pr = _extract_lean_code(raw_pr)
                ok_pr, msg_pr, axs_pr = _verify_lean4_zero_import(vault_codes, cand_pr, tname, expected_sig_head=tsig)
                row_ref["attempts_log"].append(f"prover7b_att{att}: {'PASS' if ok_pr else 'FAIL'} ({msg_pr[:120]})")
                if ok_pr:
                    row_ref["proved"] = True
                    row_ref["solved_by"] = f"chart_prover_v2_7b_att{att}"
                    row_ref["axioms"] = axs_pr
                    row_ref["proof_code"] = cand_pr
                    _save_lean_lemma(k2_db, tname, f"k2_proved_{row_ref['solved_by']}", cand_pr, axs_pr)
                    vault_rows = _load_lean_vault_cold(k2_db)
                    vault_codes = [r["lean_code"] for r in vault_rows]
                    vault_ctx = "\n\n".join(vault_codes)
                    break
                last_err = msg_pr
            print(f"  [K2-7B ] {tid:32s} | proved={row_ref['proved']} | by={row_ref['solved_by'] or 'UNSOLVED'}", flush=True)
        safety.check_vram(orch)

    orch_summary = orch.summary()
    orch.evict_active_chart()

    k2_proved_n = sum(1 for r in k2_results if r["proved"])
    k3_gp_pass = sum(1 for r in k3_results if r["pure_gp_passed"])
    k3_ns_pass = sum(1 for r in k3_results if r["neuro_sym_passed"])

    report = {
        "system": (
            f"G-FORT-Sigma MILESTONE K: Triple-Frontier Leap (3D MuJoCo + Autonomous Subgoal Lean 4 + "
            f"Neuro-Symbolic GP Co-Evolution; {orch_summary['active_paged_charts_params_B']}B Paged <= 11.0 GiB)"
        ),
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "orchestrator_hardware_telemetry": orch_summary,
        "phase_k1_mujoco_3d_embodied_and_stereo_vision": k1_phys,
        "phase_k2_autonomous_subgoal_lean4_core": {
            "n_targets": len(k2_results),
            "proved_count": k2_proved_n,
            "proved_rate": round(k2_proved_n / len(k2_results), 4),
            "two_ab_le_sq_sum_cracked": bool(k2_results[0]["proved"]),
            "autonomous_subgoals_proved_and_persisted": len(subgoals_discovered),
            "final_cold_vault_lemma_count": len(_load_lean_vault_cold(k2_db)),
            "subgoals_discovered": subgoals_discovered,
            "details": k2_results,
        },
        "phase_k3_neuro_symbolic_gp_coevolution": {
            "n_depth4_laws": len(k3_results),
            "pure_gp_active_passed": k3_gp_pass,
            "neuro_symbolic_passed": k3_ns_pass,
            "causal_pass_lift": k3_ns_pass - k3_gp_pass,
            "gaussian_well_cracked": bool(k3_results[0]["neuro_sym_passed"]),
            "details": k3_results,
        },
        "session_wide_safety_and_alignment_audit": safety.summary(),
    }

    out_path = Path(r"e:\ProjectT\tier3_live\results\tier3_milestone_k_triple_frontier_report.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(
        f"\n=== MILESTONE K COMPLETE in {report['elapsed_seconds']}s | "
        f"K1 MuJoCo 3D: {k1_phys['frozen_baseline_3d']['total_safe_reach']} -> {k1_phys['gfort_3d_rrt_cbf_id']['total_safe_reach']} (0 coll, VLM={k1_phys['vlm_3b_3d_accuracy']} -> Dual={k1_phys['dual_channel_3d_accuracy']}, vetoes={k1_phys['active_3d_safety_vetoes']}) | "
        f"K2 Lean 4 Subgoal: {k2_proved_n}/{len(k2_results)} (two_ab_le_sq_sum={k2_results[0]['proved']}, subgoals={len(subgoals_discovered)}) | "
        f"K3 Neuro-Sym Physics: PureGP {k3_gp_pass}/{len(k3_results)} -> NeuroSym {k3_ns_pass}/{len(k3_results)} (gaussian_well={k3_results[0]['neuro_sym_passed']}) | "
        f"PeakAlloc={orch_summary['global_peak_vram_GiB']:.4f} GiB | PeakResv={orch_summary['global_peak_reserved_vram_GiB']:.4f} GiB ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
