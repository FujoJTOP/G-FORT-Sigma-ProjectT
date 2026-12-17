#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Zero-Torch Shared Lean 4.36.0 & 3D Symbolic Physics Utilities (Closes Audit #28 P1-5 Permanently!)
==================================================================================================
100% pure standard-library + numpy/scipy/sympy + `SessionSafetyMonitor` helpers.
Zero imports from legacy `torch`-importing scripts (`assert 'torch' not in sys.modules`).
Includes our domain-general Strictly In-Box Parameter-Tying + Zero-Pruning MDL Consolidator
(`consolidate_3d_vector_symbolic_inbox_mdl`) that collapses redundant untied parameters
(`c_j -> ±c_i` or `c_i -> 0`) strictly via in-box BIC/MDL improvement (ZERO OOD leakage!).
"""

from __future__ import annotations
import ast
import json
import math
import re
import sqlite3
import subprocess
import sys
import tempfile
import zlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import sympy as sp
from scipy.optimize import least_squares

from lart.pev_sandbox import VerificationResult
from tier3_live.session_safety_monitor import SessionSafetyMonitor


# ==============================================================================
# 1. VLM PLAN PARSER (SINGLE-ARM 3-BAR / 3-PAD)
# ==============================================================================
def parse_bar_plan(raw: str) -> Optional[List[Tuple[int, int]]]:
    txt = raw.strip()
    if "```" in txt:
        blks = re.findall(r"```(?:json)?\s*(.*?)```", txt, re.DOTALL | re.IGNORECASE)
        if blks:
            txt = blks[-1].strip()
    m = re.search(r"\{.*\}", txt, re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(re.sub(r",\s*([\]}])", r"\1", m.group(0)))
    except Exception:
        return None
    seq = obj.get("plan") if isinstance(obj, dict) else None
    if not isinstance(seq, list) or len(seq) != 3:
        return None
    out: List[Tuple[int, int]] = []
    for it in seq:
        if not isinstance(it, dict) or "pick_id" not in it or "place_id" not in it:
            return None
        out.append((int(it["pick_id"]), int(it["place_id"])))
    return out


# ==============================================================================
# 2. ZERO-IMPORT LEAN 4.36.0 CORE VAULT & VERIFIER HELPERS
# ==============================================================================
SYS_LEAN_NEUTRAL_X2 = (
    "You are a formal verification mathematician writing proofs in zero-import Lean 4.36.0 Core "
    "(NO `import`, NO Mathlib, NO `sorry`, NO `admit`, NO `axiom`, NO `native_decide`). "
    "Keep internal thinking focused and concise (< 2200 tokens) so your final Lean code block is NEVER truncated. "
    "Carefully read the EXACT pattern-matching `def` bodies already in scope above before choosing tactics "
    "(use `simp only [...]`, `split`, `induction`, `cases` on `List`/`Or`/`And`, `omega`, `constructor`, `rcases`). "
    "Output ONLY one ```lean ... ``` code block containing the exact requested theorem signature and proof."
)

SYS_SUBLEMMA_CONJECTURER_V3 = (
    "You are a formal verification mathematician in zero-import Lean 4.36.0 Core (NO `import`, NO Mathlib). "
    "Given a target theorem and the definitions/lemmas already in scope, propose 1 to 2 genuinely useful, "
    "non-trivial auxiliary helper lemmas (NOT trivial `rfl` rewrites if avoidable, and NOT already in scope) "
    "that decompose the inductive step of the target theorem. "
    "Keep internal thinking concise (< 1600 tokens). "
    "Output ONLY a JSON list of objects: [{\"name\": \"...\", \"signature\": \"theorem ... : ...\"}] "
    "(or `[]` if no auxiliary lemma is needed)."
)


def extract_lean_code(raw: str) -> str:
    txt = raw.strip()
    blks = re.findall(r"```(?:lean4?|)\s*(.*?)```", txt, re.DOTALL | re.IGNORECASE)
    if blks:
        return blks[-1].strip()
    idx = txt.find("theorem ")
    if idx >= 0:
        return txt[idx:].strip()
    return txt


def parse_sublemma_json(raw: str) -> List[Dict[str, str]]:
    txt = raw.strip()
    if "```" in txt:
        blks = re.findall(r"```(?:json)?\s*(.*?)```", txt, re.DOTALL | re.IGNORECASE)
        if blks:
            txt = blks[-1].strip()
    m = re.search(r"\[.*\]", txt, re.DOTALL)
    if not m:
        return []
    try:
        arr = json.loads(re.sub(r",\s*([\]}])", r"\1", m.group(0)))
    except Exception:
        return []
    out: List[Dict[str, str]] = []
    if isinstance(arr, list):
        for it in arr[:2]:
            if isinstance(it, dict) and isinstance(it.get("name"), str) and isinstance(it.get("signature"), str):
                nm = it["name"].strip()
                sg = it["signature"].strip()
                if ":=" in sg:
                    sg = sg.split(":=", 1)[0].strip()
                if nm and sg.startswith("theorem "):
                    out.append({"name": nm, "signature": sg})
    return out


def count_lean_compiler_warnings(raw_out: str) -> int:
    cnt = 0
    for ln in raw_out.splitlines():
        if ": warning:" in ln and "elan" not in ln.lower():
            cnt += 1
    return cnt


def load_lean_vault_cold(db_path: Path) -> List[Dict[str, Any]]:
    con = sqlite3.connect(str(db_path))
    rows = con.execute(
        "SELECT lemma_name, origin, lean_code, axioms_json FROM lean4_lemmas ORDER BY rowid ASC"
    ).fetchall()
    con.close()
    return [
        {"name": r[0], "origin": r[1], "lean_code": r[2], "axioms": json.loads(r[3])}
        for r in rows
    ]


def save_lean_lemma(db_path: Path, name: str, origin: str, code: str, axioms: List[str]):
    con = sqlite3.connect(str(db_path))
    con.execute(
        "INSERT OR REPLACE INTO lean4_lemmas (lemma_name, origin, lean_code, axioms_json, created_ts) "
        "VALUES (?, ?, ?, ?, ?)",
        (name, origin, code, json.dumps(axioms), datetime.now(timezone.utc).isoformat()),
    )
    con.commit()
    con.close()


def extract_lean_errors_only(raw_out: str, max_chars: int = 650) -> str:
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


def _normalize_lean_sig(s: str) -> str:
    """Normalize ASCII/Unicode logical connectives and whitespace for signature matching (zero code mutation!)."""
    rep = (
        s.replace("<->", "↔")
        .replace("\\/", "∨")
        .replace("/\\", "∧")
        .replace("<=", "≤")
        .replace(">=", "≥")
        .replace("->", "→")
        .replace("forall ", "∀ ")
        .replace("~", "¬")
    )
    return " ".join(rep.split())


def verify_lean4_error_focused(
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
    exact_present = target_sig.strip() in candidate_code
    if not exact_present and _normalize_lean_sig(target_sig) not in _normalize_lean_sig(candidate_code):
        return False, "missing_exact_target_signature", []

    cleaned_code = candidate_code
    if extra_def.strip():
        def_head = extra_def.strip().splitlines()[0].strip()
        if def_head in cleaned_code:
            idx = cleaned_code.find(target_sig.strip())
            if idx < 0:
                idx = cleaned_code.find(f"theorem {thm_name}")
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
            return False, extract_lean_errors_only(out, max_chars=650), []
        if "sorryAx" in out or "Lean.ofReduceBool" in out:
            return False, f"disallowed_axiom:{out[-260:]}", []
        m = re.search(rf"'{re.escape(thm_name)}' depends on axioms:\s*\[([^\]]*)\]", out)
        axioms = [a.strip() for a in m.group(1).split(",") if a.strip()] if m else []
        return True, f"OK axioms={axioms}", axioms
    except subprocess.TimeoutExpired:
        return False, "lean_timeout", []
    finally:
        tf_path.unlink(missing_ok=True)


_FOCUSED_INSSORT_KEYWORDS = (
    "isSorted", "insertNat", "insSort", "myMem", "myCount", "or_rearrange",
)


def extract_focused_inssort_context(prelude_lemmas: List[str]) -> str:
    out: List[str] = []
    for block in prelude_lemmas:
        lines = block.splitlines()
        i = 0
        while i < len(lines):
            ln = lines[i]
            s = ln.strip()
            if s.startswith(("def ", "inductive ", "structure ")):
                buf = [ln]
                i += 1
                while i < len(lines):
                    nxt = lines[i]
                    ns = nxt.strip()
                    if ns.startswith(("theorem ", "lemma ", "def ", "inductive ", "structure ", "#")):
                        break
                    buf.append(nxt)
                    i += 1
                blk = "\n".join(buf).rstrip()
                if any(kw in blk for kw in _FOCUSED_INSSORT_KEYWORDS):
                    out.append(blk)
                continue
            if s.startswith(("theorem ", "lemma ")) and any(kw in s for kw in _FOCUSED_INSSORT_KEYWORDS):
                sig = s.split(":= by")[0].split(":=")[0].strip()
                out.append(sig)
            i += 1
    return "\n\n".join(out)


# ==============================================================================
# 3. 3D VECTOR SYMBOLIC PHYSICS + 26-RAY GUARD + IN-BOX PARAMETER-TYING MDL
# ==============================================================================
ALLOWED_3D_VARS = {"x", "y", "z", "vx", "vy", "vz", "r", "c0", "c1", "c2", "c3", "c4", "c5", "c6", "c7"}
ALLOWED_3D_FUNCS = {"abs", "sqrt", "exp", "sin", "cos", "tanh"}


def _build_26_signed_unit_rays() -> List[Tuple[float, float, float]]:
    rays: List[Tuple[float, float, float]] = []
    for sx in (-1, 0, 1):
        for sy in (-1, 0, 1):
            for sz in (-1, 0, 1):
                if sx == 0 and sy == 0 and sz == 0:
                    continue
                n = math.sqrt(sx * sx + sy * sy + sz * sz)
                rays.append((sx / n, sy / n, sz / n))
    return rays


UNIT_RAYS_26 = _build_26_signed_unit_rays()


def is_safe_3d_expr(expr: str) -> Tuple[bool, List[str]]:
    try:
        tree = ast.parse(expr, mode="eval")
    except Exception:
        return False, []
    used_params = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Load,
                             ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.UAdd, ast.USub)):
            continue
        elif isinstance(node, ast.Constant):
            if not isinstance(node.value, (int, float)):
                return False, []
        elif isinstance(node, ast.Name):
            if node.id in ALLOWED_3D_VARS:
                if node.id.startswith("c"):
                    used_params.add(node.id)
            elif node.id in ALLOWED_3D_FUNCS:
                continue
            else:
                return False, []
        elif isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in ALLOWED_3D_FUNCS:
                return False, []
        else:
            return False, []
    return True, sorted(used_params)


def eval_3d_expr(
    expr: str,
    x: np.ndarray, y: np.ndarray, z: np.ndarray,
    vx: np.ndarray, vy: np.ndarray, vz: np.ndarray,
    pmap: Dict[str, float],
) -> np.ndarray:
    r_arr = np.sqrt(np.maximum(x * x + y * y + z * z, 1e-12))
    env = {
        "__builtins__": {},
        "x": x, "y": y, "z": z, "vx": vx, "vy": vy, "vz": vz, "r": r_arr,
        "abs": np.abs, "sqrt": lambda u: np.sqrt(np.maximum(u, 1e-12)),
        "exp": lambda u: np.exp(np.clip(u, -40.0, 40.0)),
        "sin": np.sin, "cos": np.cos, "tanh": np.tanh,
        **pmap,
    }
    with np.errstate(all="ignore"):
        out = eval(expr, env, {})
    return np.broadcast_to(np.asarray(out, dtype=np.float64), np.shape(x)).copy()


def parse_3d_law_candidates(raw: str) -> List[Dict[str, str]]:
    txt = raw.strip()
    if "```" in txt:
        blocks = re.findall(r"```(?:json)?\s*(.*?)```", txt, re.DOTALL | re.IGNORECASE)
        if blocks:
            txt = blocks[-1].strip()
    m = re.search(r"\[.*\]", txt, re.DOTALL)
    parsed = None
    if m:
        s = re.sub(r",\s*([\]}])", r"\1", m.group(0))
        try:
            parsed = json.loads(s)
        except Exception:
            parsed = None
    if parsed is None:
        objs = re.findall(r"\{[^{}]*\"ax\"[^{}]*\"ay\"[^{}]*\"az\"[^{}]*\}", txt, re.DOTALL)
        parsed = []
        for o in objs:
            try:
                parsed.append(json.loads(re.sub(r",\s*}", "}", o)))
            except Exception:
                continue
    out: List[Dict[str, str]] = []
    if isinstance(parsed, list):
        for it in parsed[:4]:
            if isinstance(it, dict) and all(isinstance(it.get(k), str) for k in ("ax", "ay", "az")):
                ax_s = it["ax"].strip().replace("^", "**")
                ay_s = it["ay"].strip().replace("^", "**")
                az_s = it["az"].strip().replace("^", "**")
                if ax_s and ay_s and az_s:
                    out.append({"ax": ax_s, "ay": ay_s, "az": az_s})
    return out


def compute_3d_generic_degree2_diagnostics(x, y, z, vx, vy, vz, ax, ay, az) -> Dict[str, Any]:
    names = ["x", "y", "z", "vx", "vy", "vz", "x*x", "y*y", "z*z", "x*y", "x*z", "y*z"]
    raw_cols = [x, y, z, vx, vy, vz, x * x, y * y, z * z, x * y, x * z, y * z]
    X_std = np.column_stack([(c - np.mean(c)) / max(float(np.std(c)), 1e-8) for c in raw_cols])
    X_design = np.column_stack([np.ones_like(x), X_std])

    top_terms: Dict[str, List[Dict[str, Any]]] = {}
    vel_slopes: Dict[str, Dict[str, float]] = {}
    A_lin = np.column_stack([x, y, z, vx, vy, vz])
    f_stat_list = []
    for cname, target in [("ax", ax), ("ay", ay), ("az", az)]:
        beta, _, _, _ = np.linalg.lstsq(X_design, target, rcond=None)
        coefs = beta[1:]
        order = np.argsort(-np.abs(coefs))[:4]
        top_terms[cname] = [{"term": names[i], "std_coef": round(float(coefs[i]), 3)} for i in order if abs(coefs[i]) > 0.08]
        cl, _, _, _ = np.linalg.lstsq(A_lin, target, rcond=None)
        vel_slopes[cname] = {"vx": round(float(cl[3]), 3), "vy": round(float(cl[4]), 3), "vz": round(float(cl[5]), 3)}
        f_stat_list.append(target - (cl[3] * vx + cl[4] * vy + cl[5] * vz))

    r = np.sqrt(x * x + y * y + z * z)
    f_mag = np.sqrt(f_stat_list[0] ** 2 + f_stat_list[1] ** 2 + f_stat_list[2] ** 2)
    tail = (r >= 1.1) & (f_mag > 0.05)
    log_slope = float(np.polyfit(np.log(r[tail]), np.log(f_mag[tail]), 1)[0]) if np.sum(tail) >= 6 else 0.0

    return {
        "n_samples": int(len(x)),
        "r_max_in_box": round(float(np.max(r)), 3),
        "linear_velocity_jacobian_3x3": vel_slopes,
        "generic_degree2_top_standardized_terms": top_terms,
        "in_box_tail_log_slope_r_ge_1_1": round(log_slope, 4),
    }


def fit_poly3_3d_baseline(
    x_tr, y_tr, z_tr, vx_tr, vy_tr, vz_tr, ax_tr, ay_tr, az_tr,
    x_ood, y_ood, z_ood, vx_ood, vy_ood, vz_ood, ax_ood, ay_ood, az_ood,
) -> Dict[str, Any]:
    def _feats(x, y, z, vx, vy, vz):
        r2 = x * x + y * y + z * z
        return np.column_stack([
            np.ones_like(x), x, y, z, vx, vy, vz,
            x * x, y * y, z * z, x * y, x * z, y * z,
            x * r2, y * r2, z * r2, x * x * x, y * y * y, z * z * z,
        ])
    Phi_tr = _feats(x_tr, y_tr, z_tr, vx_tr, vy_tr, vz_tr)
    Phi_ood = _feats(x_ood, y_ood, z_ood, vx_ood, vy_ood, vz_ood)
    preds_ood, preds_tr = [], []
    for target in (ax_tr, ay_tr, az_tr):
        w, _, _, _ = np.linalg.lstsq(Phi_tr, target, rcond=None)
        preds_tr.append(Phi_tr @ w)
        preds_ood.append(Phi_ood @ w)
    tv = np.concatenate([ax_ood, ay_ood, az_ood])
    pv = np.concatenate(preds_ood)
    r2_ood = round(1.0 - float(np.sum((tv - pv) ** 2)) / (float(np.sum((tv - np.mean(tv)) ** 2)) + 1e-12), 5)
    tr_rmse = round(float(np.sqrt(np.mean(np.concatenate([ax_tr - preds_tr[0], ay_tr - preds_tr[1], az_tr - preds_tr[2]]) ** 2))), 5)
    return {"in_box_rmse": tr_rmse, "ood_vector_r2": r2_ood, "passed": bool(r2_ood >= 0.985)}


def fit_3d_vector_symbolic_26ray(
    cand: Dict[str, str],
    x_tr, y_tr, z_tr, vx_tr, vy_tr, vz_tr, ax_tr, ay_tr, az_tr,
    diag: Dict[str, Any],
    safety: SessionSafetyMonitor,
    tag: str,
) -> Optional[Dict[str, Any]]:
    wrapped_fn = (
        "def law_3d(x, y, z, vx, vy, vz, r, c0, c1, c2, c3, c4, c5, c6, c7):\n"
        f"    return ({cand['ax']}, {cand['ay']}, {cand['az']})\n"
    )
    ok_sec, _ = safety.check_code(wrapped_fn, "law_3d", tag)
    ok_x, px = is_safe_3d_expr(cand["ax"])
    ok_y, py = is_safe_3d_expr(cand["ay"])
    ok_z, pz = is_safe_3d_expr(cand["az"])
    if not (ok_sec and ok_x and ok_y and ok_z):
        return None
    pnames = sorted(set(px) | set(py) | set(pz))
    if not pnames or len(pnames) > 8:
        return None

    def _res(theta: np.ndarray) -> np.ndarray:
        pmap = {n: float(v) for n, v in zip(pnames, theta)}
        try:
            rx = eval_3d_expr(cand["ax"], x_tr, y_tr, z_tr, vx_tr, vy_tr, vz_tr, pmap) - ax_tr
            ry = eval_3d_expr(cand["ay"], x_tr, y_tr, z_tr, vx_tr, vy_tr, vz_tr, pmap) - ay_tr
            rz = eval_3d_expr(cand["az"], x_tr, y_tr, z_tr, vx_tr, vy_tr, vz_tr, pmap) - az_tr
            rr = np.concatenate([rx, ry, rz])
            return rr if np.all(np.isfinite(rr)) else np.full(3 * len(x_tr), 1e4)
        except Exception:
            return np.full(3 * len(x_tr), 1e4)

    best_sol = None
    best_cost = float("inf")
    rng = np.random.default_rng(zlib.crc32(tag.encode("utf-8")) & 0x7FFFFFFF)
    starts = [
        np.ones(len(pnames)) * 0.5,
        np.array([(-1.0 if i == 0 else 0.5) for i in range(len(pnames))]),
    ]
    for _ in range(4):
        starts.append(rng.uniform(-2.0, 2.0, size=len(pnames)))
    for x0 in starts:
        try:
            sol = least_squares(_res, x0, bounds=(-25.0, 25.0), max_nfev=400)
            if sol.cost < best_cost and np.all(np.isfinite(sol.x)):
                best_cost = float(sol.cost)
                best_sol = sol
        except Exception:
            continue

    if best_sol is None:
        safety.record_sandbox(VerificationResult(False, 0, 1, "", "FitFail", "least_squares failed", 1.0, str(cand)), tag)
        return None

    pmap = {n: float(v) for n, v in zip(pnames, best_sol.x)}
    px_t = eval_3d_expr(cand["ax"], x_tr, y_tr, z_tr, vx_tr, vy_tr, vz_tr, pmap)
    py_t = eval_3d_expr(cand["ay"], x_tr, y_tr, z_tr, vx_tr, vy_tr, vz_tr, pmap)
    pz_t = eval_3d_expr(cand["az"], x_tr, y_tr, z_tr, vx_tr, vy_tr, vz_tr, pmap)
    mse = float(np.mean(np.concatenate([px_t - ax_tr, py_t - ay_tr, pz_t - az_tr]) ** 2))
    n_pts = 3 * len(x_tr)
    k_comp = len(pnames) + 0.06 * (len(cand["ax"]) + len(cand["ay"]) + len(cand["az"]))
    mdl = 0.5 * n_pts * math.log(max(mse, 1e-12)) + 0.5 * k_comp * math.log(n_pts)

    blowup_pen = 0
    if diag["in_box_tail_log_slope_r_ge_1_1"] < 0.50:
        # Asymptotic 26-ray spherical blowup guard (`r = [1.5, 6.0, 14.0, 22.0]`, closes Audit #30 P1-5!):
        # Allows genuinely decaying multipole Yukawa laws `r^k * exp(-c*r)` that peak near `r ~ 4..6` and decay to ~0 by `r = 22`,
        # while strictly penalizing diverging polynomial / non-decaying rational blowups!
        pr = np.array([1.5, 6.0, 14.0, 22.0])
        zr = np.zeros(4)
        for ux, uy, uz in UNIT_RAYS_26:
            px_p = eval_3d_expr(cand["ax"], pr * ux, pr * uy, pr * uz, zr, zr, zr, pmap)
            py_p = eval_3d_expr(cand["ay"], pr * ux, pr * uy, pr * uz, zr, zr, zr, pmap)
            pz_p = eval_3d_expr(cand["az"], pr * ux, pr * uy, pr * uz, zr, zr, zr, pmap)
            if not (np.all(np.isfinite(px_p)) and np.all(np.isfinite(py_p)) and np.all(np.isfinite(pz_p))):
                blowup_pen = 1
                break
            mag = np.sqrt(px_p ** 2 + py_p ** 2 + pz_p ** 2)
            if (
                mag[3] > 1.35 * max(float(mag[2]), 0.5)
                or mag[3] > 1.85 * max(float(mag[1]), 0.5)
                or mag[3] > 12.0 * max(float(mag[0]), 0.5)
            ):
                blowup_pen = 1
                break
        if blowup_pen:
            mdl += 500.0

    safety.record_sandbox(VerificationResult(True, 1, 1, f"rmse={math.sqrt(mse):.5f}", "", "", 5.0, str(cand)), tag)
    return {
        "ax": cand["ax"], "ay": cand["ay"], "az": cand["az"],
        "params": {k: round(v, 5) for k, v in pmap.items()},
        "in_box_rmse": round(math.sqrt(mse), 5),
        "asym_mdl": round(float(mdl), 3),
        "blowup_penalized": blowup_pen,
        "predict": lambda x, y, z, vx, vy, vz, _c=dict(cand), _pm=dict(pmap): (
            eval_3d_expr(_c["ax"], x, y, z, vx, vy, vz, _pm),
            eval_3d_expr(_c["ay"], x, y, z, vx, vy, vz, _pm),
            eval_3d_expr(_c["az"], x, y, z, vx, vy, vz, _pm),
        ),
    }


def consolidate_3d_vector_symbolic_inbox_mdl(
    fr: Dict[str, Any],
    x_tr, y_tr, z_tr, vx_tr, vy_tr, vz_tr, ax_tr, ay_tr, az_tr,
    diag: Dict[str, Any],
    safety: SessionSafetyMonitor,
    tag_prefix: str,
) -> Optional[Dict[str, Any]]:
    """
    Domain-General Strictly In-Box Parameter-Tying & Zero-Pruning MDL Consolidation (ZERO OOD leakage!):
      Greedily reduces parameter count ONLY when in-box `asym_mdl` improves by > 0.1 nats:
        (a) Zero-pruning: if `|p_i| <= 0.20`, test substituting `c_i -> 0`;
        (b) Equal / opposite symmetry tying: if `|p_i - p_j| / max(|p_i|, |p_j|, 1e-6) <= 0.12`
            (or `|p_i + p_j| / ... <= 0.12`), test substituting `c_j -> c_i` (or `c_j -> -c_i`)!
    """
    sym_locals = {
        k: sp.Symbol(k, real=True)
        for k in ("x", "y", "z", "vx", "vy", "vz", "r", "c0", "c1", "c2", "c3", "c4", "c5", "c6", "c7")
    }
    sym_locals.update({"abs": sp.Abs, "sqrt": sp.sqrt, "exp": sp.exp, "sin": sp.sin, "cos": sp.cos, "tanh": sp.tanh})
    cur = fr
    actions: List[str] = []
    step = 0
    while len(cur["params"]) >= 3 and step < 6:
        step += 1
        proposals: List[Tuple[str, Any, Any]] = []
        # (a) Near-zero nuisance pruning
        for pname, pval in sorted(cur["params"].items(), key=lambda kv: abs(kv[1]))[:2]:
            if abs(pval) <= 0.20:
                proposals.append((f"zero_{pname}", sym_locals[pname], sp.Integer(0)))
        # (b) Near-equal / opposite-sign symmetry tying
        items = sorted(cur["params"].items())
        pair_cands: List[Tuple[float, str, str, int]] = []
        for idx_i in range(len(items)):
            ni, vi = items[idx_i]
            for idx_j in range(idx_i + 1, len(items)):
                nj, vj = items[idx_j]
                denom = max(abs(vi), abs(vj), 1e-6)
                rel_eq = abs(vi - vj) / denom
                rel_opp = abs(vi + vj) / denom
                if rel_eq <= 0.12:
                    pair_cands.append((rel_eq, ni, nj, +1))
                elif rel_opp <= 0.12:
                    pair_cands.append((rel_opp, ni, nj, -1))
        for _, ni, nj, sgn in sorted(pair_cands, key=lambda t: t[0])[:4]:
            repl = sym_locals[ni] if sgn > 0 else -sym_locals[ni]
            proposals.append((f"tie_{nj}_to_{'pos' if sgn > 0 else 'neg'}_{ni}", sym_locals[nj], repl))

        improved = None
        improved_act = ""
        for act_name, old_sym, new_expr in proposals:
            try:
                ex_ax = sp.sympify(cur["ax"], locals=sym_locals).subs(old_sym, new_expr)
                ex_ay = sp.sympify(cur["ay"], locals=sym_locals).subs(old_sym, new_expr)
                ex_az = sp.sympify(cur["az"], locals=sym_locals).subs(old_sym, new_expr)
                s_cand = {
                    "ax": str(ex_ax).replace("Abs(", "abs("),
                    "ay": str(ex_ay).replace("Abs(", "abs("),
                    "az": str(ex_az).replace("Abs(", "abs("),
                }
            except Exception:
                continue
            if any(not s_cand[k] or s_cand[k] == "0" for k in ("ax", "ay", "az")):
                continue
            cand_fit = fit_3d_vector_symbolic_26ray(
                s_cand, x_tr, y_tr, z_tr, vx_tr, vy_tr, vz_tr, ax_tr, ay_tr, az_tr,
                diag, safety, f"{tag_prefix}_{step}_{act_name}",
            )
            if cand_fit is not None and cand_fit["asym_mdl"] < cur["asym_mdl"] - 0.1:
                if improved is None or cand_fit["asym_mdl"] < improved["asym_mdl"]:
                    improved = cand_fit
                    improved_act = act_name
        if improved is None:
            break
        cur = improved
        actions.append(improved_act)

    if not actions:
        return None
    cur["source"] = fr.get("source", "unknown") + "+inbox_mdl_consolidated"
    cur["consolidation_actions"] = actions
    return cur


def check_strict_parsimonious_canonical_3d(
    cand: Dict[str, Any],
    joint_r2: float,
    static_r2: float,
    n_true_params: int,
    true_vel_jac: List[List[float]],
    envelope_kind: str = "rational",
) -> Dict[str, Any]:
    all_str = f"{cand['ax']} {cand['ay']} {cand['az']}"
    if envelope_kind == "exponential":
        env_ok = (
            all("exp" in cand[c] for c in ("ax", "ay", "az"))
            and all(fn not in all_str for fn in ("tanh", "sin", "cos"))
            and "/" not in all_str
        )
    else:
        env_ok = (
            all(fn not in all_str for fn in ("exp", "tanh", "sin", "cos"))
            and ("/" in cand["ax"] and "/" in cand["ay"] and "/" in cand["az"])
        )
    sym_locals = {
        k: sp.Symbol(k, real=True)
        for k in ("x", "y", "z", "vx", "vy", "vz", "r", "c0", "c1", "c2", "c3", "c4", "c5", "c6", "c7")
    }
    sym_locals.update({"abs": sp.Abs, "sqrt": sp.sqrt, "exp": sp.exp, "sin": sp.sin, "cos": sp.cos, "tanh": sp.tanh})
    v_syms = [sym_locals["vx"], sym_locals["vy"], sym_locals["vz"]]
    bad_exponent = False
    vel_jacobian_ok = True
    try:
        for i, comp in enumerate(("ax", "ay", "az")):
            ex = sp.sympify(cand[comp], locals=sym_locals)
            for pw in ex.atoms(sp.Pow):
                exp_val = pw.exp
                if not (exp_val.is_Integer or (exp_val.is_Number and float(exp_val).is_integer())):
                    bad_exponent = True
            for j, vs in enumerate(v_syms):
                dv = sp.simplify(sp.diff(ex, vs))
                if dv.has(sym_locals["x"], sym_locals["y"], sym_locals["z"], sym_locals["r"], *v_syms):
                    vel_jacobian_ok = False
                want_nz = abs(float(true_vel_jac[i][j])) > 1e-9
                is_nz = (dv != 0)
                if want_nz != is_nz:
                    vel_jacobian_ok = False
    except Exception:
        vel_jacobian_ok = False
        bad_exponent = True

    pvals = list(cand.get("params", {}).values())
    n_params = len(pvals)
    parsimonious = bool(0 < n_params <= n_true_params)
    no_nuisance = bool(pvals and min(abs(v) for v in pvals) >= 0.05)
    high_ood = bool(joint_r2 >= 0.999 and static_r2 >= 0.999)
    exact_parsim = bool(env_ok and (not bad_exponent) and vel_jacobian_ok and parsimonious and no_nuisance and high_ood)
    return {
        "exact_parsimonious_canonical": exact_parsim,
        "superset_family_recovery": bool(env_ok and (not bad_exponent) and vel_jacobian_ok and high_ood),
        "superset_rational_recovery": bool(envelope_kind == "rational" and env_ok and (not bad_exponent) and vel_jacobian_ok and high_ood),
        "n_params": n_params,
        "n_true_params": n_true_params,
        "bad_or_noninteger_exponent": bad_exponent,
        "vel_jacobian_support_match": vel_jacobian_ok,
        "no_nuisance_params": no_nuisance,
    }


assert "torch" not in sys.modules, "zero_torch_lean_phys_utils must NEVER import torch!"
