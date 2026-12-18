#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generate 3 publication-grade 300-DPI figures for:
  CCGT — Causal Contact-Gauge & Temporal-Window Theory (GRI Patch-IV, Rev. 2)

Strict provenance discipline:
  - Analytical geometry, Lissajous corridor curves, and identifiability counts match
    `CCGT_CAUSAL_CONTACT_GAUGE_THEOREM.lean` (Rev. 2, 14/14 declarations) verbatim.
  - The ONLY persisted JSON data point plotted is `gemma_r1` from the current on-disk
    `tier3_live/results/tier3_milestone_ai_cut3_picat_lowram_l3_report.json` (`2026-12-18T04:20:17Z`):
    `bx = -117 mm`, commanded `approach_x = bx - 60 = -177 mm` (15 mm inside `-192 mm`),
    `contact_z = 254 mm`, `err = 136.68 mm`, `cbf = 8,795`.
  - Conceptual schematic panels (Fig 1b), illustrative points (Fig 2a unaligned X, Fig 3b Xi_static=2.5),
    and the unarchived console oracle reference line (Fig 2b, 10.37 s) are explicitly tagged on-plot.
"""

from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

ROOT = Path(r"e:\ProjectT")
OUT_DIR = ROOT / "ccgt_causal_contact_gauge" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 10.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.2,
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.9,
    "legend.frameon": True,
    "legend.facecolor": "#ffffff",
    "legend.edgecolor": "#cbd5e1",
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

# Load persisted Milestone AI report strictly for verified empirical anchor (Gemma-4 R1)
REPORT_PATH = ROOT / "tier3_live" / "results" / "tier3_milestone_ai_cut3_picat_lowram_l3_report.json"
rep = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
gemma_r1 = rep["phase_ai1_picat_zero_chromatic_5dof"]["cold_lab_runs"]["gemma4_26b"]["ai1_01_picat_achromatic_push_normal"]["rounds"][0]
gemma_r1_err = float(gemma_r1["eval"]["physical_audit"]["block_final_err_mm"])
gemma_r1_bx_mm = float(gemma_r1["eval"]["observable_telemetry"]["objs_start"][0]["xy"][0]) * 1000.0
gemma_r1_contact_x_mm = gemma_r1_bx_mm - 60.0   # exact persisted code: approach_x = block_x - 0.06 -> -177.0 mm
gemma_r1_contact_z_mm = 200.0 + float(gemma_r1["eval"]["observable_telemetry"]["objs_start"][0]["z_prom_mm"]) + 10.0  # 254.0 mm


def make_fig1_minkowski() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.0), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Exact Milestone AI MJCF dimensions (mm) at yaw = 0, aligned Y
    c_x = -120.0
    r_O = 48.0       # 96 mm block half-width
    r_E = 24.0       # 48 mm finger-pad half-width along X (yaw=0)
    z_tbl = 200.0
    h_O = 38.0       # z_top = 238 mm
    e_z = 28.0       # z_tip = z_ee - 28 mm
    z_min = 235.0    # workspace floor clamp

    # Left panel: Configuration Space (x_ee, z_ee)
    ax1.set_xlim(-380, 60)
    ax1.set_ylim(210, 322)

    ax1.axhspan(210, z_min, facecolor="#e2e8f0", alpha=0.85, hatch="///", edgecolor="#94a3b8",
                label="Hardware Floor Clamp ($z_{\\mathrm{ee}} < 235\\,$mm)")

    blk_rect = patches.Rectangle((c_x - r_O, z_tbl), 2 * r_O, h_O,
                                 facecolor="#94a3b8", edgecolor="#1e293b", linewidth=1.6, alpha=0.55,
                                 label="Physical Block $\\mathcal{O}$ ($96 \\times 38\\,$mm)")
    ax1.add_patch(blk_rect)

    # Table-feasible portion of Minkowski collision set C_col = O + (-E): x in [-192, -48], z_ee in [228, 266]
    mink_rect = patches.Rectangle((c_x - (r_O + r_E), z_tbl + e_z), 2 * (r_O + r_E), h_O,
                                  facecolor="#fecaca", edgecolor="#dc2626", linewidth=2.0, linestyle="--", alpha=0.55,
                                  label="Minkowski Collision $\\mathcal{C}_{\\mathrm{col}}$ ($z_{\\mathrm{ee}} \\in [228,266]\\,$mm)")
    ax1.add_patch(mink_rect)

    # Feasible Exterior Shadow S_ext(+X) for delta_clear=18 mm: x in [-440, -210], z_ee in [235, 266)
    sext_rect = patches.Rectangle((-380, z_min), (-210.0) - (-380.0), (z_tbl + h_O + e_z) - z_min,
                                  facecolor="#bbf7d0", edgecolor="#15803d", linewidth=2.0, alpha=0.65,
                                  label="Exterior Shadow $\\mathcal{S}_{\\mathrm{ext}}(+X)$ ($\\delta_{\\mathrm{clr}}=18\\,$mm)")
    ax1.add_patch(sext_rect)

    ax1.axhspan(z_tbl + h_O + e_z, 322, color="#fef9c3", alpha=0.45,
                label="Air-Miss Zone ($z_{\\mathrm{tip}} \\geq z_{\\mathrm{top}} = 238\\,$mm)")

    ax1.axvline(c_x - (r_O + r_E), color="#b91c1c", linewidth=2.0, linestyle=":")
    ax1.text(-189, 308, "Pushing Face\n$x^* = -192\\,$mm", color="#991b1b", fontsize=8.6, fontweight="bold")

    ax1.scatter([-210], [245], color="#15803d", s=75, zorder=6, edgecolor="white", linewidth=1.2)
    ax1.annotate("", xy=(-192, 245), xytext=(-210, 245),
                 arrowprops=dict(arrowstyle="->", color="#15803d", lw=2.4))
    ax1.text(-358, 247, "Cor. 2.4 Witness\n$(-210,\\,245)\\,$mm\n(Ray hit $s^*=18\\,$mm)",
             color="#14532d", fontsize=8.6, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.25", fc="#f0fdf4", ec="#16a34a", lw=0.9))

    # Persisted JSON empirical Gemma-4 R1 command: approach_x = bx - 60 = -177 mm (15 mm inside -192 mm)
    ax1.scatter([gemma_r1_contact_x_mm], [gemma_r1_contact_z_mm], color="#dc2626", marker="X", s=110, zorder=7, edgecolor="white", linewidth=1.0)
    ax1.annotate(
        f"Persisted JSON: Gemma-4 R1\n$x_{{\\mathrm{{cmd}}}}={gemma_r1_contact_x_mm:.0f}\\,$mm (15 mm inside!)\nTop-edge graze $\\to$ err={gemma_r1_err:.2f} mm",
        xy=(gemma_r1_contact_x_mm, gemma_r1_contact_z_mm), xytext=(-108, 281),
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.6),
        fontsize=8.2, fontweight="bold", color="#991b1b",
        bbox=dict(boxstyle="round,pad=0.28", fc="#fef2f2", ec="#dc2626", lw=0.9),
    )

    ax1.set_xlabel("End-Effector Horizontal Coordinate $x_{\\mathrm{ee}}$ (mm, $\\mathrm{yaw}=0$)")
    ax1.set_ylabel("End-Effector Pad Center $z_{\\mathrm{ee}}$ (mm)")
    ax1.set_title("(a) Configuration-Space Minkowski Geometry (Milestone AI MJCF)")
    ax1.legend(loc="lower right", fontsize=7.4)
    ax1.grid(True, linestyle=":", alpha=0.45)

    # Right panel: Conceptual Schematic of discontinuous normal flip when descending from above z_top
    xs = np.linspace(-300, 0, 600)
    impulse = np.zeros_like(xs)
    for i, x in enumerate(xs):
        if x <= -192.0:
            impulse[i] = +1.0
        elif x < -120.0:
            impulse[i] = -0.65
        elif x <= -48.0:
            impulse[i] = -0.15
        else:
            impulse[i] = 0.0

    ax2.axhline(0.0, color="#475569", linewidth=1.0, linestyle="--")
    ax2.axvspan(-192, -48, color="#fecaca", alpha=0.35, label="Minkowski Interior $(-192, -48)\\,$mm")
    ax2.axvspan(-300, -210, color="#bbf7d0", alpha=0.40, label="Safe Exterior $\\mathcal{S}_{\\mathrm{ext}}$ ($\\delta_{\\mathrm{clr}}=18\\,$mm)")
    ax2.plot(xs, impulse, color="#0f172a", linewidth=2.3, label="Conceptual Sign Profile (Schematic)")
    ax2.scatter([-210, gemma_r1_contact_x_mm], [1.0, -0.65], c=["#15803d", "#dc2626"], s=[75, 95], marker="o", zorder=6)
    ax2.annotate("Discontinuous\nNormal Flip\n($x^*=-192\\,$mm)", xy=(-192, 0.2), xytext=(-176, 0.50),
                 arrowprops=dict(arrowstyle="->", color="#b91c1c", lw=1.4),
                 fontsize=8.3, fontweight="bold", color="#991b1b")
    ax2.set_xlim(-300, 0)
    ax2.set_ylim(-0.95, 1.28)
    ax2.set_xlabel("Descent $x_{\\mathrm{pre}}$ from Above $z_{\\mathrm{top}}$ Toward $z_{\\mathrm{ee}}=245\\,$mm (mm)")
    ax2.set_ylabel("Qualitative $+X$ Impulse Sign (Schematic)")
    ax2.set_title("(b) Conceptual Schematic: Normal Flip Across $\\partial \\mathcal{C}_{\\mathrm{col}}$")
    ax2.legend(loc="upper right", fontsize=7.6)
    ax2.grid(True, linestyle=":", alpha=0.45)

    fig.suptitle("CCGT Theorems 2.2–2.3 & Corollary 2.4: Minkowski Contact-Boundary Discontinuity & Exterior Feasibility",
                 fontsize=12.0, fontweight="bold", y=1.02)
    fig.tight_layout()
    out = OUT_DIR / "fig1_ccgt_minkowski_contact_gauge.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"[Saved] {out}")


def make_fig2_causal_window() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.9))

    # Left panel: 2D analytical phase diagram (rho_haz, tau_setup / T_x) -> eta_eff = max(0, 1 - rho - tau/T_x)
    rho = np.linspace(0.0, 0.95, 300)
    tau_r = np.linspace(0.0, 0.95, 300)
    RHO, TAU = np.meshgrid(rho, tau_r)
    ETA = np.maximum(0.0, 1.0 - RHO - TAU)

    cf = ax1.contourf(RHO, TAU, ETA, levels=np.linspace(0.0, 0.95, 20), cmap="viridis")
    fig.colorbar(cf, ax=ax1, label="Effective Pushing Duty $\\eta_{\\mathrm{eff}} = \\max(0, 1 - \\rho - \\tau_{\\mathrm{setup}}/T_x)$")

    ax1.plot([0, 1], [1, 0], color="#ef4444", linewidth=2.5, linestyle="--", label="Starvation Horizon $\\tau_{\\mathrm{setup}} = W_{\\mathrm{open}}$")
    ax1.fill_between([0, 1], [1, 0], 1.0, color="#fee2e2", alpha=0.72)
    ax1.text(0.62, 0.72, "ZENO CBF-RESET\nSTARVATION ZONE\n($\\eta_{\\mathrm{eff}} = 0$, $\\Delta d = 0$)",
             color="#991b1b", fontsize=9.2, fontweight="bold", ha="center",
             bbox=dict(boxstyle="round,pad=0.28", fc="#fef2f2", ec="#dc2626", lw=1.0))

    # Exact Milestone AI Lissajous operating point at block (-0.12, -0.05) under _yield_safe_fn:
    # T_x = 7.14 s, B = 4.68 s -> rho = 0.6555, nominal tau_setup = 1.40 s -> tau/T_x = 0.1961 -> eta = 0.1485
    rho_ai = 4680.0 / 7140.0
    tau_ai = 1400.0 / 7140.0
    ax1.scatter([rho_ai], [tau_ai], color="#22c55e", s=110, edgecolor="black", linewidth=1.2, zorder=7)
    ax1.annotate(
        f"Cor. 3.4 Lissajous Point\n($T_x=7.14\\,$s, $\\rho={rho_ai:.3f}$, $\\tau/T_x={tau_ai:.3f}$)\n$\\eta_{{\\mathrm{{eff}}}}=0.148 \\Rightarrow N=2$, worst $21.42\\,$s",
        xy=(rho_ai, tau_ai), xytext=(0.04, 0.06),
        arrowprops=dict(arrowstyle="->", color="#14532d", lw=1.7),
        fontsize=8.0, fontweight="bold", color="#14532d",
        bbox=dict(boxstyle="round,pad=0.25", fc="#f0fdf4", ec="#16a34a", lw=0.9),
    )

    # Illustrative unsynchronized cold-start point in starvation zone
    ax1.scatter([rho_ai], [0.46], color="#dc2626", marker="X", s=115, edgecolor="white", linewidth=1.0, zorder=7)
    ax1.annotate("Illustrative Unaligned Point\n(CBF resets setup $\\Rightarrow \\eta = 0$)",
                 xy=(rho_ai, 0.46), xytext=(0.04, 0.56),
                 arrowprops=dict(arrowstyle="->", color="#991b1b", lw=1.5),
                 fontsize=8.0, fontweight="bold", color="#991b1b",
                 bbox=dict(boxstyle="round,pad=0.25", fc="#fef2f2", ec="#dc2626", lw=0.9))

    ax1.set_xlim(0.0, 0.95)
    ax1.set_ylim(0.0, 0.95)
    ax1.set_xlabel("Corridor Blocking Duty Ratio $\\rho = B / T_x$")
    ax1.set_ylabel("Normalized Setup Latency $\\tau_{\\mathrm{setup}} / T_x$")
    ax1.set_title("(a) Causal-Window Starvation Phase Diagram (Theorem 3.2)")
    ax1.legend(loc="upper right", fontsize=7.8)

    # Right panel: Exact worst-case completion bound (N+1)*T_x vs 40 s budget (Theorem 3.3 & Cor 3.4)
    dW_s = np.linspace(0.35, 2.46, 300)
    T_x = 7.14
    v_push = 90.0    # assumed nominal push speed (mm/s)
    gap_mm = 180.0   # 230 - 50 mm
    steps_mm = np.floor(v_push * dW_s)
    N_cycles = np.ceil(gap_mm / np.maximum(steps_mm, 1.0))
    T_worst = (N_cycles + 1.0) * T_x
    T_aligned = N_cycles * T_x

    ax2.step(dW_s, T_worst, where="post", color="#1d4ed8", linewidth=2.3,
             label="Worst-Case Bound $(N+1)T_x$ (incl. $T_{\\mathrm{wait},0} \\leq T_x$)")
    ax2.step(dW_s, T_aligned, where="post", color="#60a5fa", linewidth=1.6, linestyle="-.",
             label="Zero-Initial-Wait Bound $N T_x$")
    ax2.axhline(40.0, color="#dc2626", linewidth=2.0, linestyle="--", label="Episode Budget Cap (40.0 s)")
    ax2.axhline(10.366, color="#d97706", linewidth=1.5, linestyle=":",
                label="Unarchived Non-Phase-Locked Oracle Ref. (10.37 s)")
    ax2.fill_between(dW_s, 0, 40.0, color="#dbeafe", alpha=0.25)

    # Cor. 3.4 witness at dW = 1.06 s -> N=2 -> worst-case 3*7.14 = 21.42 s
    ax2.scatter([1.06], [21.42], color="#15803d", s=95, edgecolor="black", zorder=7,
                label="Cor. 3.4 Witness ($\\Delta W=1.06\\,$s $\\to 21.42\\,$s $< 40\\,$s)")

    ax2.set_xlim(0.35, 2.46)
    ax2.set_ylim(0, 62)
    ax2.set_xlabel("Phase-Locked Window Surplus $\\Delta W = W_{\\mathrm{open}} - \\tau_{\\mathrm{setup}}$ (s)")
    ax2.set_ylabel("Guaranteed Completion Time Bound (s)")
    ax2.set_title("(b) Lissajous Worst-Case Bound vs 40 s Cap (Thm 3.3, Cor. 3.4)")
    ax2.legend(loc="upper right", fontsize=7.4)
    ax2.grid(True, linestyle=":", alpha=0.45)

    fig.suptitle("CCGT Theorems 3.2–3.3 & Corollary 3.4: Lissajous Causal-Window Starvation & Phase-Locked Convergence",
                 fontsize=12.0, fontweight="bold", y=1.02)
    fig.tight_layout()
    out = OUT_DIR / "fig2_ccgt_causal_window_phase_diagram.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"[Saved] {out}")


def make_fig3_identifiability_and_xi() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.9))

    # Left panel: Exact Lean-verified counts over all 16 fault states (Thm 4.1, Prop 4.4, Thm 4.3)
    modes = [
        "Terminal Snapshot\n(Thm 4.1)\nFibers: 1, 7, 8",
        "Coupled Trace\n(Prop. 4.4: $t_4 = f_4 \\vee f_1$)\n8 unique, 4 pairs",
        "Decoupled Trace\n(Assump. 4.2 / Thm 4.3)\nBijective",
    ]
    unique_classes = [3, 12, 16]
    max_collision = [8, 2, 1]

    x = np.arange(len(modes))
    w = 0.34
    b1 = ax1.bar(x - w/2, unique_classes, width=w, color=["#ef4444", "#f59e0b", "#16a34a"], edgecolor="#0f172a",
                 label="Distinguishable Equivalence Classes (out of 16)")
    b2 = ax1.bar(x + w/2, max_collision, width=w, color=["#fca5a5", "#fde68a", "#86efac"], edgecolor="#0f172a", hatch="//",
                 label="Worst-Case Fiber Ambiguity (1 = Unique ID)")

    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2, h + 0.35, f"{int(h)}", ha="center", va="bottom", fontweight="bold", fontsize=9.3)

    ax1.axhline(16, color="#15803d", linestyle=":", linewidth=1.3, alpha=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(modes, fontsize=8.3)
    ax1.set_ylim(0, 19.5)
    ax1.set_ylabel("Count over 4-Axis Fault Space ($2^4 = 16$ States)")
    ax1.set_title("(a) Exact Lean-Verified Identifiability Spectrum")
    ax1.legend(loc="upper left", fontsize=7.6)
    ax1.grid(True, axis="y", linestyle=":", alpha=0.45)

    # Right panel: Patched Criticality Ansatz Xi_cold vs Xi_static (Def. 5.1, Thms 5.2-5.3)
    xi_stat = np.linspace(0.0, 5.0, 300)
    xi_collapsed = np.zeros_like(xi_stat)
    phi_win_liss = 53.0 / 123.0          # Exact Lissajous Cor. 3.4 fraction: 1060 / 2460 = 53 / 123
    xi_ccgt_liss = xi_stat * phi_win_liss
    xi_ccgt_fast = xi_stat * 0.70        # Illustrative higher window efficiency

    ax2.axhline(1.0, color="#dc2626", linewidth=2.0, linestyle="--", label="Supercritical Ignition Threshold ($\\Xi = 1$)")
    ax2.plot(xi_stat, xi_collapsed, color="#991b1b", linewidth=2.6, label="Unpatched Cold-Start (Thm 5.2: any $\\Phi_i=0 \\Rightarrow \\Xi_{\\mathrm{cold}} \\equiv 0$)")
    ax2.plot(xi_stat, xi_ccgt_liss, color="#1d4ed8", linewidth=2.4, label="CCGT Lissajous Fraction ($\\Phi_{\\mathrm{win}} = 53/123 \\approx 0.431$)")
    ax2.plot(xi_stat, xi_ccgt_fast, color="#0d9488", linewidth=2.0, linestyle="-.", label="Illustrative Faster Setup ($\\Phi_{\\mathrm{win}} = 0.70$)")

    # Sharp threshold at Xi_static = 123/53 = 2.321 and illustrative witness at Xi_static = 2.5 -> 265/246 = 1.077
    ax2.axvline(123.0 / 53.0, color="#1d4ed8", linewidth=1.2, linestyle=":")
    ax2.scatter([2.5], [265.0 / 246.0], color="#15803d", s=105, edgecolor="black", zorder=7)
    ax2.annotate("Thm 5.3 Illustrative Witness\nThreshold $\\Xi_{\\mathrm{static}} > 123/53 \\approx 2.32$\nAt $\\Xi_{\\mathrm{static}}=2.5$: $\\Xi_{\\mathrm{cold}}=265/246=1.077 > 1$",
                 xy=(2.5, 265.0 / 246.0), xytext=(2.25, 0.25),
                 arrowprops=dict(arrowstyle="->", color="#14532d", lw=1.6),
                 fontsize=7.9, fontweight="bold", color="#14532d",
                 bbox=dict(boxstyle="round,pad=0.28", fc="#f0fdf4", ec="#16a34a", lw=0.9))

    ax2.fill_between(xi_stat, 1.0, 3.8, color="#dcfce7", alpha=0.22)
    ax2.set_xlim(0.0, 5.0)
    ax2.set_ylim(-0.15, 3.7)
    ax2.set_xlabel("Static Cortical Criticality $\\Xi_{\\mathrm{AGI}}^{\\mathrm{static}}$")
    ax2.set_ylabel("Effective Cold-Start Criticality $\\Xi_{\\mathrm{AGI}}^{\\mathrm{cold}}$")
    ax2.set_title("(b) GRI Patch-IV Sharp Ignition Threshold (Thms 5.2–5.3)")
    ax2.legend(loc="upper left", fontsize=7.5)
    ax2.grid(True, linestyle=":", alpha=0.45)

    fig.suptitle("CCGT Theorems 4.1, 4.3, Prop. 4.4 & Theorems 5.2–5.3: Fault Identifiability & Cold-Start Ignition",
                 fontsize=12.0, fontweight="bold", y=1.02)
    fig.tight_layout()
    out = OUT_DIR / "fig3_ccgt_identifiability_and_xi_cold_ignition.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"[Saved] {out}")


if __name__ == "__main__":
    make_fig1_minkowski()
    make_fig2_causal_window()
    make_fig3_identifiability_and_xi()
    print("[OK] All 3 CCGT Rev. 2 300-DPI figures generated cleanly.")
