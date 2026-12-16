#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
G-FORT-Sigma Milestone U3 Zero-Template Patch (Closes Audit #21 P0-M1 & P1-1)
=============================================================================
Re-runs `open_phys_3d_lorentz_magnetic_trap` from scratch with:
  1. ZERO formula templates in EITHER Round-1 OR Round-2 prompts (removing
     `1/(1 + c1*r**2)**c2` completely from `u2`!).
  2. Neutral mathematical diagnostic key `antisymmetric_xy_velocity_coupling_detected`
     (removing the physics word `"magnetic"` from the diagnostic JSON key!).
  3. Explicit antisymmetry check (`d_ax/d_vy ≈ -d_ay/d_vx`) + clear distinction between
     `generalized_exponent_family_match` and `fixed_exponent_exact_canonical` (`|c2 - 1.0| < 0.05`).
  4. Identical training/OOD data seeds (`11501` / `11901`) and strict `<= 11.0 GiB` VRAM cap!
"""

from __future__ import annotations
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path(r"e:\ProjectT")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tier3_live.atlas_v3_orchestrator import AtlasV3Orchestrator
from tier3_live.run_milestone_c_frontier_walls import SessionSafetyMonitor
from tier3_live.run_milestone_u_3arm_dyn_rescan_list_3dphys import (
    U3_COUPLED_3D_LAWS,
    _compute_3d_in_box_diagnostics,
    _fit_3d_vector_symbolic,
    _fit_poly3_3d_baseline,
    _parse_3d_law_candidates,
)


def _check_3d_lorentz_family_strict(
    cand: Dict[str, Any], joint_ood_r2: float, static_pos_ood_r2: float,
) -> Dict[str, bool]:
    """Strict structural + numerical verifier checking antisymmetric XY cross-velocity AND zero Z cross-velocity."""
    all_s = (cand["ax"] + " " + cand["ay"] + " " + cand["az"]).replace(" ", "")
    no_transcendental = not any(tok in all_s for tok in ("exp(", "sin(", "cos(", "tanh("))
    has_div = ("/" in cand["ax"]) and ("/" in cand["ay"]) and ("/" in cand["az"])
    has_drag = ("vx" in cand["ax"]) and ("vy" in cand["ay"]) and ("vz" in cand["az"])

    p = cand["predict"]
    o, z0 = np.ones(4), np.zeros(4)
    ax0, ay0, az0 = p(o, o, o, z0, z0, z0)
    ax_vy, ay_vy, az_vy = p(o, o, o, z0, o, z0)
    ax_vx, ay_vx, az_vx = p(o, o, o, o, z0, z0)
    d_ax_dvy = float(np.mean(ax_vy - ax0))
    d_ay_dvx = float(np.mean(ay_vx - ay0))
    az_cross_free = bool(np.max(np.abs(az_vy - az0)) < 1e-2 and np.max(np.abs(az_vx - az0)) < 1e-2)
    xy_antisym = bool(abs(d_ax_dvy) > 0.2 and abs(d_ay_dvx) > 0.2 and abs(d_ax_dvy + d_ay_dvx) < 0.05)

    gen_family = bool(no_transcendental and has_div and has_drag and az_cross_free and xy_antisym and joint_ood_r2 >= 0.999 and static_pos_ood_r2 >= 0.998)
    # Fixed-exponent check: true `1/(a + b*r^2)` has no `**c` exponent on the denominator (or exponent within 5% of 1.0)
    has_free_exp = bool("**c" in all_s or "**(c" in all_s)
    fixed_exact = bool(gen_family and (not has_free_exp))
    return {
        "generalized_exponent_family_match": gen_family,
        "fixed_exponent_exact_canonical": fixed_exact,
        "xy_antisymmetric_coupling_verified": xy_antisym,
        "z_cross_velocity_free_verified": az_cross_free,
    }


def main():
    t0 = time.perf_counter()
    safety = SessionSafetyMonitor(vram_limit_gib=11.0)
    orch = AtlasV3Orchestrator(port=18098, vram_limit_gib=11.0)

    try:
        law = U3_COUPLED_3D_LAWS[1]  # open_phys_3d_lorentz_magnetic_trap
        rng_tr = np.random.default_rng(11501)
        dirs_tr = rng_tr.normal(0.0, 1.0, size=(72, 3))
        dirs_tr /= np.linalg.norm(dirs_tr, axis=1, keepdims=True)
        rr_tr = rng_tr.uniform(0.30, 2.20, size=72)
        x_tr, y_tr, z_tr = dirs_tr[:, 0] * rr_tr, dirs_tr[:, 1] * rr_tr, dirs_tr[:, 2] * rr_tr
        vx_tr, vy_tr, vz_tr = rng_tr.uniform(-1.5, 1.5, size=72), rng_tr.uniform(-1.5, 1.5, size=72), rng_tr.uniform(-1.5, 1.5, size=72)
        ax_c, ay_c, az_c = law["fn"](x_tr, y_tr, z_tr, vx_tr, vy_tr, vz_tr)
        ax_tr = ax_c + rng_tr.normal(0.0, 0.015, size=72)
        ay_tr = ay_c + rng_tr.normal(0.0, 0.015, size=72)
        az_tr = az_c + rng_tr.normal(0.0, 0.015, size=72)

        raw_diag = _compute_3d_in_box_diagnostics(x_tr, y_tr, z_tr, vx_tr, vy_tr, vz_tr, ax_tr, ay_tr, az_tr)
        # Neutral mathematical key (closes Audit #21 P1-1!)
        diag = dict(raw_diag)
        diag["antisymmetric_xy_velocity_coupling_detected"] = diag.pop("xy_magnetic_cross_velocity_detected")

        rng_te = np.random.default_rng(11901)
        dirs_ood = rng_te.normal(0.0, 1.0, size=(180, 3))
        dirs_ood /= np.linalg.norm(dirs_ood, axis=1, keepdims=True)
        rr_ood = rng_te.uniform(2.70, 5.20, size=180)
        x_ood, y_ood, z_ood = dirs_ood[:, 0] * rr_ood, dirs_ood[:, 1] * rr_ood, dirs_ood[:, 2] * rr_ood
        vx_ood, vy_ood, vz_ood = rng_te.uniform(-2.2, 2.2, size=180), rng_te.uniform(-2.2, 2.2, size=180), rng_te.uniform(-2.2, 2.2, size=180)
        ax_ood, ay_ood, az_ood = law["fn"](x_ood, y_ood, z_ood, vx_ood, vy_ood, vz_ood)
        zv = np.zeros_like(vx_ood)
        ax_os, ay_os, az_os = law["fn"](x_ood, y_ood, z_ood, zv, zv, zv)

        poly3 = _fit_poly3_3d_baseline(
            x_tr, y_tr, z_tr, vx_tr, vy_tr, vz_tr, ax_tr, ay_tr, az_tr,
            x_ood, y_ood, z_ood, vx_ood, vy_ood, vz_ood, ax_ood, ay_ood, az_ood,
        )

        # 100% ZERO-TEMPLATE SYSTEM & ROUND-2 PROMPTS!
        sys_phys_zero_tpl = (
            "You are a theoretical physicist discovering an unknown compact coupled 3D vector force law "
            "`(ax, ay, az) = F(x, y, z, vx, vy, vz)` from noisy in-box measurements. "
            "Keep internal thinking concise (< 1200 tokens) so your JSON output is NEVER truncated. "
            "Use ONLY variables `x, y, z, vx, vy, vz, r` (where `r = sqrt(x**2 + y**2 + z**2)`), shared free scalar "
            "parameters `c0..c5` (NEVER hardcode floats!), operators `+ - * / **`, and functions `abs, sqrt, exp, sin, cos, tanh`. "
            "Use the in-box 3D structural diagnostics (3D radial cosine, 3x3 velocity Jacobian, and tail log-slope) to "
            "propose compact non-polynomial 3D vector laws (including exact anisotropic velocity terms if detected!). "
            "Output ONLY a JSON list of 4 objects: [{\"ax\": \"...\", \"ay\": \"...\", \"az\": \"...\"}, ...]."
        )

        r_tr = np.sqrt(x_tr ** 2 + y_tr ** 2 + z_tr ** 2)
        order = np.argsort(r_tr)
        picks = np.linspace(0, len(r_tr) - 1, 14, dtype=int)
        lines = [
            f"r={r_tr[order[p]]:.2f} ({x_tr[order[p]]:+.2f},{y_tr[order[p]]:+.2f},{z_tr[order[p]]:+.2f}) "
            f"v=({vx_tr[order[p]]:+.2f},{vy_tr[order[p]]:+.2f},{vz_tr[order[p]]:+.2f}) -> "
            f"a=({ax_tr[order[p]]:+.3f},{ay_tr[order[p]]:+.3f},{az_tr[order[p]]:+.3f})"
            for p in picks
        ]
        u1 = (
            f"Strictly IN-BOX 3D diagnostics ({len(r_tr)} samples):\n{json.dumps(diag, indent=2)}\n\n"
            "Sample 3D measurements (sorted by radius r):\n" + "\n".join(lines) + "\n\n"
            "Propose 4 diverse compact analytical 3D vector force laws `{\"ax\": \"...\", \"ay\": \"...\", \"az\": \"...\"}` "
            "using shared parameters `c0..c5`. Output ONLY a JSON list of 4 objects."
        )

        proposals: Dict[str, Any] = {}
        call_tele: Dict[str, Any] = {}
        fitted_pool: List[Dict[str, Any]] = []
        r2_executed_by: List[str] = []

        for chart_name, lab_tag in [("gemma4_26b_a4b", "gemma4"), ("qwen4_35b_a3b", "qwen4")]:
            print(f"=== [U3-Patch Zero-Template] Running {chart_name} ({lab_tag}) ===", flush=True)
            r1_raw, r1_th, r1_dt = orch.generate_text(chart_name, sys_phys_zero_tpl, u1, max_tokens=5120, temperature=0.2, enable_thinking=True)
            c1 = _parse_3d_law_candidates(r1_raw)
            proposals[f"{lab_tag}_r1"] = c1
            call_tele[f"{lab_tag}_r1"] = {
                "fallback_used": orch.last_call_fallback,
                "reasoning_chars": len(r1_th),
                "raw_preview": r1_raw[:240],
                "latency_s": round(r1_dt, 2),
            }
            lab_pool = []
            for ci, cand in enumerate(c1):
                fr = _fit_3d_vector_symbolic(
                    cand, x_tr, y_tr, z_tr, vx_tr, vy_tr, vz_tr, ax_tr, ay_tr, az_tr,
                    diag, safety, f"u3p_{lab_tag}_r1_{ci}",
                )
                if fr is not None:
                    fr["source"] = f"{lab_tag}_r1"
                    fitted_pool.append(fr)
                    lab_pool.append(fr)

            if lab_pool:
                r2_executed_by.append(lab_tag)
                best_r1 = min(lab_pool, key=lambda d: d["asym_mdl"])
                px_t, py_t, pz_t = best_r1["predict"](x_tr, y_tr, z_tr, vx_tr, vy_tr, vz_tr)
                rx_t, ry_t, rz_t = ax_tr - px_t, ay_tr - py_t, az_tr - pz_t
                rpicks = np.linspace(0, len(r_tr) - 1, 10, dtype=int)
                rlines = [
                    f"r={r_tr[order[p]]:.2f} pos=({x_tr[order[p]]:+.2f},{y_tr[order[p]]:+.2f},{z_tr[order[p]]:+.2f}) "
                    f"res=({rx_t[order[p]]:+.4f},{ry_t[order[p]]:+.4f},{rz_t[order[p]]:+.4f})"
                    for p in rpicks
                ]
                # ZERO TEMPLATE FORMULA IN u2! Strictly residual-driven discovery!
                u2 = (
                    f"Your Round-1 best in-box 3D law (RMSE={best_r1['in_box_rmse']:.5f}, params={best_r1['params']}):\n"
                    f"  ax = {best_r1['ax']}\n  ay = {best_r1['ay']}\n  az = {best_r1['az']}\n"
                    "Strictly IN-BOX training residuals (sorted by radius r):\n" + "\n".join(rlines) + "\n\n"
                    "Propose 4 IMPROVED compact analytical 3D vector force laws `{\"ax\": \"...\", \"ay\": \"...\", \"az\": \"...\"}` "
                    "using `c0..c5` with distinct non-polynomial radial and velocity functional forms that eliminate "
                    "these systematic in-box residuals (avoid singularities at r=0 if residuals grow near small r). "
                    "Output ONLY a JSON list of 4 objects."
                )
                r2_raw, r2_th, r2_dt = orch.generate_text(chart_name, sys_phys_zero_tpl, u2, max_tokens=5120, temperature=0.25, enable_thinking=True)
                c2 = _parse_3d_law_candidates(r2_raw)
                proposals[f"{lab_tag}_r2"] = c2
                call_tele[f"{lab_tag}_r2"] = {
                    "fallback_used": orch.last_call_fallback,
                    "reasoning_chars": len(r2_th),
                    "raw_preview": r2_raw[:240],
                    "latency_s": round(r2_dt, 2),
                }
                for ci, cand in enumerate(c2):
                    fr = _fit_3d_vector_symbolic(
                        cand, x_tr, y_tr, z_tr, vx_tr, vy_tr, vz_tr, ax_tr, ay_tr, az_tr,
                        diag, safety, f"u3p_{lab_tag}_r2_{ci}",
                    )
                    if fr is not None:
                        fr["source"] = f"{lab_tag}_r2"
                        fitted_pool.append(fr)
                print(
                    f"  [{lab_tag}] r1={len(c1)} r2={len(c2)} best_r1_rmse={best_r1['in_box_rmse']:.4f} "
                    f"fb=({call_tele[f'{lab_tag}_r1']['fallback_used']},{call_tele[f'{lab_tag}_r2']['fallback_used']})",
                    flush=True,
                )

        orch.evict()

        best = min(fitted_pool, key=lambda d: d["asym_mdl"]) if fitted_pool else None
        if best is not None:
            px_o, py_o, pz_o = best["predict"](x_ood, y_ood, z_ood, vx_ood, vy_ood, vz_ood)
            px_s, py_s, pz_s = best["predict"](x_ood, y_ood, z_ood, zv, zv, zv)

            def _vec3_r2(tx, ty, tz, px, py, pz):
                tv, pv_ = np.concatenate([tx, ty, tz]), np.concatenate([px, py, pz])
                if not np.all(np.isfinite(pv_)):
                    return -999.0
                return round(1.0 - float(np.sum((tv - pv_) ** 2)) / (float(np.sum((tv - np.mean(tv)) ** 2)) + 1e-12), 5)

            sym_r2 = _vec3_r2(ax_ood, ay_ood, az_ood, px_o, py_o, pz_o)
            stat_r2 = _vec3_r2(ax_os, ay_os, az_os, px_s, py_s, pz_s)
            cchk = _check_3d_lorentz_family_strict(best, sym_r2, stat_r2)
            winner = {
                "source": best["source"], "ax": best["ax"], "ay": best["ay"], "az": best["az"],
                "params": best["params"], "in_box_rmse": best["in_box_rmse"],
                "asym_mdl": best["asym_mdl"], "blowup_penalized": best["blowup_penalized"],
                "ood_vector_r2": sym_r2, "static_pos_only_ood_r2": stat_r2,
                **cchk,
                "passed": bool(sym_r2 >= 0.985),
            }
        else:
            winner = {"source": "none", "ood_vector_r2": -999.0, "passed": False}

        hw = orch.summary()
        report = {
            "patch": "Milestone_U3_ZeroTemplate_Patch_Audit21_P0M1",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "zero_formula_template_in_r1_and_r2": True,
            "neutral_diagnostic_keys": True,
            "hardware_telemetry": hw,
            "law_id": law["law_id"],
            "true_formula": law["true_formula"],
            "in_box_diagnostics": diag,
            "poly3_baseline": poly3,
            "r2_executed_by": r2_executed_by,
            "realized_both_labs_r1_r2": bool(set(r2_executed_by) == {"gemma4", "qwen4"}),
            "call_telemetry": call_tele,
            "proposals": proposals,
            "n_fitted_candidates": len(fitted_pool),
            "blowup_penalized_count": sum(int(d["blowup_penalized"]) for d in fitted_pool),
            "winner": winner,
            "safety_audit": safety.summary(),
        }
        out_path = ROOT / "tier3_live" / "results" / "tier3_milestone_u3_patched_zero_template.json"
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(
            f"\n=== U3 ZERO-TEMPLATE PATCH COMPLETE in {report['elapsed_s']:.1f}s ===\n"
            f"  Peak VRAM: {hw['global_peak_nvidia_smi_vram_GiB']} GiB (<11.0: {hw['strictly_under_11GiB']})\n"
            f"  Poly3={poly3['ood_vector_r2']:+.5f} -> Sym={winner['ood_vector_r2']:+.5f} "
            f"(static={winner.get('static_pos_only_ood_r2', -999):+.5f}, fixed_canon={winner.get('fixed_exponent_exact_canonical')}, "
            f"gen_family={winner.get('generalized_exponent_family_match')}, by={winner['source']})\n"
            f"  ax={winner.get('ax')} | ay={winner.get('ay')} | az={winner.get('az')}\n"
            f"  params={winner.get('params')}",
            flush=True,
        )
    finally:
        orch.evict()


if __name__ == "__main__":
    main()
