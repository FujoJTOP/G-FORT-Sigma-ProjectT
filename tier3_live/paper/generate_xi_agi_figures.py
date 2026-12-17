#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generates 2 publication-grade 300-DPI figures for the G-FORT-Sigma Key Monograph:
  `XI_AGI_Universal_Criticality_Number_Paper.pdf`
    1. `fig_xi1_phase_diagram_and_fp_cliff.png`:
       - Left: 2D Phase Diagram of Xi_AGI = 1 Critical Ignition Boundary across (G4, R_comp)
       - Right: Exponential Hallucination Catastrophe S_epi = exp(-L_dag * eps_FP) & Critical FP Ceiling
    2. `fig_xi2_gfort_trajectory_and_hardware_coupling.png`:
       - Left: Audited Empirical Xi_AGI Ladder (Disembodied LLM -> Milestone A -> Z -> Human -> Regime IV)
       - Right: Hardware Bandwidth Coupling (RTX 4080 432 GB/s GDDR6 vs 70 GB/s DDR5 offload alpha -> eta_rt)
"""

from __future__ import annotations
import json
import math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

ROOT = Path(r"e:\ProjectT")
FIGS = ROOT / "tier3_live" / "paper" / "figs"
FIGS.mkdir(parents=True, exist_ok=True)
ART = Path(r"C:\Users\hooya\.gemini\antigravity\brain\efeae5b7-3a36-4bc3-84cf-9c099a16c475")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "figure.dpi": 300,
})


def make_fig1():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.35), constrained_layout=True)

    # --- Left Panel: 2D Phase Diagram in (G4, R_comp) assuming S_epi*eta_rt = 1.0 ---
    g4 = np.linspace(0.02, 1.0, 260)
    rcomp = np.logspace(-2.2, 1.35, 260)
    G, R = np.meshgrid(g4, rcomp)
    XI = G * R

    im = ax1.pcolormesh(
        G, R, np.clip(XI, 1e-3, 30.0),
        norm=LogNorm(vmin=1e-3, vmax=20.0),
        cmap="viridis", shading="auto", alpha=0.88,
    )
    cbar = fig.colorbar(im, ax=ax1, pad=0.02, fraction=0.048)
    cbar.set_label(r"Idealized $\Xi_{\mathrm{AGI}} = \mathcal{G}_4 \cdot \mathcal{R}_{\mathrm{comp}}$ ($\mathcal{S}_{\mathrm{epi}}\eta_{\mathrm{rt}}=1$)", fontsize=8.5)

    # Critical ignition contour Xi = 1 and Regime IV contour Xi = 10
    ax1.plot(g4, 1.0 / g4, color="#FF3B30", lw=2.3, ls="-", label=r"Ignition Boundary $\Xi_{\mathrm{AGI}} = 1.0$")
    g4_hi = g4[10.0 / g4 <= rcomp[-1]]
    ax1.plot(g4_hi, 10.0 / g4_hi, color="#FFD60A", lw=1.8, ls="--", label=r"Super-Critical $\Xi_{\mathrm{AGI}} = 10.0$")

    # Plot empirical & illustrative anchors (using effective R_eff = S_epi * eta_rt * R_comp so G4*R_eff = exact Xi!)
    pts = [
        ("Milestone A\n(0.00051)", 0.230, 0.00051 / 0.230, "#94A3B8", (10, 6)),
        ("G-FORT Z (World)\n(0.00958)", 0.319, 0.00958 / 0.319, "#38BDF8", (8, -14)),
        ("G-FORT Z (Lab)\n(0.05530)", 0.614, 0.05530 / 0.614, "#06B6D4", (-78, -22)),
        ("Human Baseline\n(1.086)", 0.889, 1.08569 / 0.889, "#22C55E", (-88, 8)),
        ("Regime IV\n(11.70)", 0.985, 11.70224 / 0.985, "#FACC15", (-68, -24)),
    ]
    for lbl, gx, ry, col, offs in pts:
        ry_c = max(ry, rcomp[0] * 1.15)
        ax1.scatter([gx], [ry_c], s=68, color=col, edgecolor="black", lw=1.1, zorder=6)
        ax1.annotate(
            lbl, xy=(gx, ry_c), xytext=offs, textcoords="offset points",
            fontsize=7.6, fontweight="bold", color="white",
            bbox=dict(boxstyle="round,pad=0.22", fc="#0F172A", ec=col, alpha=0.88, lw=0.9),
            arrowprops=dict(arrowstyle="->", color="white", lw=0.9),
            zorder=7,
        )

    ax1.set_yscale("log")
    ax1.set_xlim(0.02, 1.02)
    ax1.set_ylim(rcomp[0], rcomp[-1])
    ax1.set_xlabel(r"4-Pillar Geometric Closure $\mathcal{G}_4 = (\mu_{\mathrm{OOD}}\mu_{\mathrm{FORM}}\mu_{\mathrm{EMB}}\mu_{\mathrm{TOM}})^{1/4}$")
    ax1.set_ylabel(r"Effective Net Compression Ratio $\mathcal{R}_{\mathrm{eff}} = \mathcal{S}_{\mathrm{epi}}\eta_{\mathrm{rt}}(S_{\mathrm{ver}}/H_{\mathrm{env}})$")
    ax1.set_title("(a) Universal AGI Phase Diagram & Ignition Line")
    ax1.legend(loc="upper left", framealpha=0.90)
    ax1.grid(True, which="both", ls=":", alpha=0.35, color="white")

    # --- Right Panel: Exponential Hallucination Catastrophe S_epi = exp(-L_dag * eps_FP) ---
    eps = np.linspace(0.0, 0.30, 300)
    for L_dag, col, ls in [(2, "#38BDF8", "-."), (5, "#2563EB", "-"), (10, "#9333EA", "--"), (20, "#DC2626", ":")]:
        ax2.plot(eps * 100.0, np.exp(-L_dag * eps), color=col, lw=2.1, ls=ls, label=rf"DAG Depth $L_{{\mathrm{{dag}}}} = {L_dag}$")

    # Mark G-FORT 0.00% FP empirical streak (9 milestones, 429/429 surviving clean)
    ax2.scatter([0.0], [1.0], s=85, color="#16A34A", edgecolor="black", lw=1.2, zorder=6)
    ax2.annotate(
        "G-FORT-Σ Verified Streak\n(0.00% FP, 429/429 clean)\nS_epi = 1.000",
        xy=(0.0, 1.0), xytext=(4.2, 0.80),
        fontsize=7.8, fontweight="bold", color="#14532D",
        bbox=dict(boxstyle="round,pad=0.28", fc="#DCFCE7", ec="#16A34A", lw=1.0),
        arrowprops=dict(arrowstyle="->", color="#16A34A", lw=1.2),
    )

    # Mark unverified 8% hallucination rate at L=10 -> 0.449 collapse
    ax2.scatter([8.0], [math.exp(-10.0 * 0.08)], s=65, color="#DC2626", edgecolor="black", lw=1.0, zorder=6)
    ax2.annotate(
        "Unverified 8% FP @ L=10:\n55% survival loss\n(S_epi = 0.449)",
        xy=(8.0, math.exp(-0.8)), xytext=(11.5, 0.50),
        fontsize=7.6, color="#7F1D1D",
        bbox=dict(boxstyle="round,pad=0.25", fc="#FEE2E2", ec="#DC2626", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.0),
    )

    ax2.set_xlim(-0.8, 30.0)
    ax2.set_ylim(-0.02, 1.06)
    ax2.set_xlabel(r"Autonomous Self-Verification False-Positive Rate $\epsilon_{\mathrm{FP}}$ (%)")
    ax2.set_ylabel(r"Ontology Survival Factor $\mathcal{S}_{\mathrm{epi}} = \exp(-L_{\mathrm{dag}}\,\epsilon_{\mathrm{FP}})$")
    ax2.set_title(r"(b) Hallucination Catastrophe Across DAG Depth")
    ax2.legend(loc="upper right", framealpha=0.92)
    ax2.grid(True, ls=":", alpha=0.45)

    out1 = FIGS / "fig_xi1_phase_diagram_and_fp_cliff.png"
    fig.savefig(out1, dpi=300)
    fig.savefig(ART / out1.name, dpi=300)
    plt.close(fig)
    print(f"Saved {out1}")


def make_fig2():
    data = json.loads((ROOT / "tier3_agi" / "results_agi_criticality_xi.json").read_text(encoding="utf-8"))
    anc = data["empirical_anchors"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.35), constrained_layout=True)

    # --- Left Panel: Empirical Xi_AGI Ladder (Log Scale with Zero Callout) ---
    labels = [
        "Disembodied Cloud LLM\n(mu_EMB = 0)",
        "Fixed Industrial Robot\n(mu_OOD = mu_FORM = 0)",
        "G-FORT Milestone A\n(Early 7B Prototype)",
        "G-FORT Milestone Z\n(Unstructured World)",
        "G-FORT Milestone Z\n(Controlled Lab)",
        "Adult Human Baseline\n(Illustrative Anchor)",
        "Regime IV Scientific AGI\n(Millennium Scale)",
    ]
    keys = [
        "Static_Cloud_Frontier_LLM_Disembodied",
        "Industrial_Fixed_Script_Robot",
        "GFORT_Sigma_Milestone_A_Early_7B",
        "GFORT_Sigma_Milestone_Z_Unstructured_Human_World",
        "GFORT_Sigma_Milestone_Z_Controlled_Lab",
        "Adult_Human_OpenWorld_Baseline",
        "Regime_IV_Millennium_Scientific_AGI",
    ]
    vals = [anc[k]["Xi_AGI"] for k in keys]
    plot_vals = [max(v, 1.5e-4) for v in vals]
    colors = ["#64748B", "#64748B", "#93C5FD", "#38BDF8", "#0284C7", "#16A34A", "#D97706"]

    y_pos = np.arange(len(labels))
    bars = ax1.barh(y_pos, plot_vals, color=colors, edgecolor="#0F172A", lw=0.8, height=0.62)
    ax1.axvline(1.0, color="#DC2626", lw=2.0, ls="--", label=r"Ignition Threshold $\Xi_{\mathrm{AGI}} = 1.0$")
    ax1.set_xscale("log")
    ax1.set_xlim(1e-4, 45.0)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=8.0)
    ax1.invert_yaxis()
    ax1.set_xlabel(r"Dimensionless AGI Criticality Number $\Xi_{\mathrm{AGI}}$ (log scale)")
    ax1.set_title(r"(a) Exact $\Xi_{\mathrm{AGI}}$ Ladder Across Real & Reference Systems")

    for i, (v, pv) in enumerate(zip(vals, plot_vals)):
        txt = "0.00000 (Exact Zero)" if v == 0.0 else f"{v:.5f}" if v < 0.1 else f"{v:.3f}"
        ax1.text(pv * 1.18, i, txt, va="center", ha="left", fontsize=7.8, fontweight="bold", color="#0F172A")
    ax1.legend(loc="lower right", framealpha=0.92)
    ax1.grid(True, axis="x", which="both", ls=":", alpha=0.45)

    # --- Right Panel: Hardware Bandwidth Coupling on RTX 4080 (432 GB/s GDDR6 vs 70 GB/s DDR5) ---
    alpha = np.linspace(0.0, 1.0, 200)  # fraction of active weights resident in 11 GiB VRAM
    B_act_gb = 1.85  # ~3B active Q4_K_M weights (~1.85 GB/tok)
    W_gpu = 432.0 * 0.72  # effective GDDR6 bandwidth (~311 GB/s)
    W_cpu = 70.0 * 0.78   # effective dual-channel DDR5 bandwidth (~54.6 GB/s)
    t_tok_ms = 1000.0 * (alpha * B_act_gb / W_gpu + (1.0 - alpha) * B_act_gb / W_cpu)
    tps = 1000.0 / t_tok_ms

    # Compute eta_rt for a 600-token reasoning step under tau_phys = 8.0 s vs 15.0 s
    tau_loop_600 = 600.0 * (t_tok_ms / 1000.0)
    eta_8s = np.minimum(1.0, 8.0 / tau_loop_600)
    eta_15s = np.minimum(1.0, 15.0 / tau_loop_600)

    ax2.plot(alpha * 100.0, eta_8s, color="#2563EB", lw=2.2, label=r"$\eta_{\mathrm{rt}}$ ($\tau_{\mathrm{phys}} = 8\,$s, 600-tok cycle)")
    ax2.plot(alpha * 100.0, eta_15s, color="#16A34A", lw=2.0, ls="--", label=r"$\eta_{\mathrm{rt}}$ ($\tau_{\mathrm{phys}} = 15\,$s, 600-tok cycle)")
    ax2_r = ax2.twinx()
    ax2_r.plot(alpha * 100.0, tps, color="#DC2626", lw=1.7, ls=":", label="Roofline Decode Speed (tok/s)")
    ax2_r.set_ylabel("Effective Decode Throughput (tok/s)", color="#DC2626", fontsize=9.0)
    ax2_r.tick_params(axis="y", labelcolor="#DC2626")

    # Mark current 18/40 Qwen4 offload (45%) and full-VRAM surgical pruning target (100%)
    ax2.axvline(45.0, color="#64748B", lw=1.3, ls="-.")
    ax2.annotate(
        "Current RTX 4080\n18/40 GPU layers\n(alpha = 45%, ~35–45 tok/s)",
        xy=(45.0, float(eta_8s[90])), xytext=(6.0, 0.72),
        fontsize=7.6, bbox=dict(boxstyle="round,pad=0.25", fc="#F1F5F9", ec="#475569"),
        arrowprops=dict(arrowstyle="->", color="#475569"),
    )
    ax2.scatter([100.0], [1.0], s=70, color="#16A34A", edgecolor="black", zorder=6)
    ax2.annotate(
        "Full-VRAM Phase Transition\n(alpha = 100%, eta_rt = 1.00)",
        xy=(100.0, 1.0), xytext=(52.0, 0.22),
        fontsize=7.6, fontweight="bold", color="#14532D",
        bbox=dict(boxstyle="round,pad=0.25", fc="#DCFCE7", ec="#16A34A"),
        arrowprops=dict(arrowstyle="->", color="#16A34A"),
    )

    ax2.set_xlim(0.0, 103.0)
    ax2.set_ylim(0.0, 1.08)
    ax2.set_xlabel(r"Active Weight Fraction Resident in 11 GiB VRAM $\alpha$ (%)")
    ax2.set_ylabel(r"Real-Time Hardware Closure Factor $\eta_{\mathrm{rt}}$")
    ax2.set_title(r"(b) RTX 4080 Roofline Bandwidth $\to \eta_{\mathrm{rt}}$ Coupling")
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="lower left", framealpha=0.90, fontsize=7.4)
    ax2.grid(True, ls=":", alpha=0.45)

    out2 = FIGS / "fig_xi2_gfort_trajectory_and_hardware_coupling.png"
    fig.savefig(out2, dpi=300)
    fig.savefig(ART / out2.name, dpi=300)
    plt.close(fig)
    print(f"Saved {out2}")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
