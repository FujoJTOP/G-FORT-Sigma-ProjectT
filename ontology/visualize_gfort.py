"""
G-FORT Visualization Suite
==========================
Generates publication-grade figures for Experiment 1 (Geometric Paradigm Shift)
and Experiment 2 (Algebraic Transformer Paradigm Shift) from verified JSON results,
saving to e:/ProjectT/ontology/figures/ and copying into the conversation artifact directory.
"""

import json
import os
import shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


RESULTS_DIR = r"e:\ProjectT\ontology\results"
FIG_DIR = r"e:\ProjectT\ontology\figures"
ARTIFACT_DIR = r"C:\Users\hooya\.gemini\antigravity\brain\efeae5b7-3a36-4bc3-84cf-9c099a16c475"


def style_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", alpha=0.35, linewidth=0.8)


def plot_exp1_kepler():
    with open(os.path.join(RESULTS_DIR, "exp1_kepler_paradigm.json"), "r", encoding="utf-8") as f:
        d = json.load(f)

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0), dpi=200)
    fig.patch.set_facecolor("white")

    # ---- Panel A: 5x OOD Horizon Rollout MSE (t = 0..60, Log Scale) ----
    ax = axes[0]
    t = np.arange(61)
    id_res = d["test_id_horizon_T60"]
    c_o0 = "#D62728"
    c_o1 = "#FF7F0E"
    c_ae = "#9467BD"
    c_gf = "#0072B2"

    # Skip t=0 (initial condition = 0) for log scale
    ax.semilogy(t[1:], np.clip(id_res["O0_fixed_confounded"]["per_step_mse"][1:], 1e-8, None),
                color=c_o0, lw=2.2, label=f"O0 Confounded ({d['param_counts']['O0_fixed_confounded']:,}p)")
    ax.semilogy(t[2:], np.clip(id_res["O1_fixed_curved"]["per_step_mse"][2:], 1e-8, None),
                color=c_o1, lw=2.2, label=f"O1 Curved Raw ({d['param_counts']['O1_fixed_curved']:,}p)")
    ax.semilogy(t[1:], np.clip(id_res["AE_non_invertible"]["per_step_mse"][1:], 1e-8, None),
                color=c_ae, lw=2.0, ls="--", label=f"Non-Invertible AE ({d['param_counts']['AE_non_invertible']:,}p)")
    ax.semilogy(t[1:], np.clip(id_res["GFORT_full"]["per_step_mse"][1:], 1e-8, None),
                color=c_gf, lw=2.8, label=f"G-FORT RealNVP+SO(4) ({d['param_counts']['GFORT_full']:,}p)")

    ax.axvspan(1, 12, color="#E8F4F8", alpha=0.75, zorder=0)
    ax.axvline(12, color="#333333", ls=":", lw=1.4)
    ax.text(6.5, 0.9, "Train\n(T<=12)", ha="center", va="top", fontsize=8.5, color="#1F4E79", fontweight="bold")
    ax.text(36, 0.9, "5x OOD Extrapolation Horizon (T=13..60)", ha="center", va="top", fontsize=8.5, color="#444444", fontweight="bold")
    ax.set_xlabel("Rollout Horizon Step t", fontsize=10.5)
    ax.set_ylabel("Per-Step Rollout MSE (log scale)", fontsize=10.5)
    ax.set_title("(A) 5x OOD Horizon Stability (3.4x Fewer Params)", fontsize=11.5, fontweight="bold")
    ax.set_xlim(1, 60)
    ax.set_ylim(1e-5, 2.0)
    ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.56), fontsize=8.2, framealpha=0.95)
    style_axes(ax)

    # ---- Panel B: Phase Portrait — Curved Raw Epicycle vs Invented Canonical Orbit ----
    ax = axes[1]
    gt = np.array(d["sample_trajectory"]["ground_truth"])       # [61, 4]
    o1 = np.array(d["sample_trajectory"]["O1_pred"])            # [61, 4]
    gf = np.array(d["sample_trajectory"]["GFORT_pred"])         # [61, 4]
    z_gf = np.array(d["sample_trajectory"]["GFORT_canonical_z"])# [61, 4]

    ax.plot(gt[:, 0], gt[:, 1], color="#111111", lw=2.5, alpha=0.85, label="Ground Truth Epicycle (x1, x2)")
    ax.plot(o1[:, 0], o1[:, 1], color=c_o1, lw=1.6, ls="--", alpha=0.85, label="O1 Curved Baseline (t=0..60)")
    ax.plot(gf[:, 0], gf[:, 1], color=c_gf, lw=1.8, ls=":", alpha=0.95, label="G-FORT Rollout (t=0..60)")
    ax.scatter(gt[0, 0], gt[0, 1], color="#2CA02C", s=55, zorder=5, label="Start t=0")
    ax.set_xlabel("Observed Geocentric x1", fontsize=10.5)
    ax.set_ylabel("Observed Geocentric x2", fontsize=10.5)
    ax.set_title("(B) 60-Step Epicycle Rollout Trajectory", fontsize=11.5, fontweight="bold")
    ax.legend(loc="best", fontsize=8.2, framealpha=0.92)
    style_axes(ax)

    # ---- Panel C: Zero-Label Physical Discovery & Lyapunov Potential Descent ----
    ax = axes[2]
    disc = d["physical_discovery"]
    lyap = d["lyapunov_trace"]

    # Plot Lyapunov descent on left bar group + annotate exact discovered physical invariants
    stages = ["O0\nConfounded", "O1\nSplit Curved", "O2 (G-FORT)\nCanonical SO(4)"]
    L_vals = [
        lyap["O0_confounded"]["L_potential"],
        lyap["O1_split_curved"]["L_potential"],
        lyap["O2_GFORT_canonical"]["L_potential"],
    ]
    colors = [c_o0, c_o1, c_gf]
    bars = ax.bar(stages, L_vals, color=colors, width=0.55, edgecolor="#222222", linewidth=0.9)
    for bar, v in zip(bars, L_vals):
        ax.text(bar.get_x() + bar.get_width() / 2.0, v + 120, f"L = {v}", ha="center", va="bottom",
                fontsize=9.5, fontweight="bold")

    # Add inset discovery scorecard box
    f0 = disc["discovered_frequencies_branch0"]
    card_text = (
        "Zero-Label Discovery (G-FORT):\n"
        f"• Chirality Acc: {disc['unsupervised_chirality_acc']*100:.2f}%\n"
        f"• w1: {f0[0]:.5f} (true 0.27000)\n"
        f"• w2: {f0[1]:.5f} (true 0.43000)\n"
        f"• Invariant R²: {disc['invariant_r1_sq_linear_R2']:.4f} / {disc['invariant_r2_sq_linear_R2']:.4f}\n"
        f"• Ψ(Φ(x)) MSE: {disc['section_retraction_roundtrip_mse']:.2e}"
    )
    ax.text(
        0.97, 0.96, card_text, transform=ax.transAxes,
        ha="right", va="top", fontsize=8.3, family="monospace",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#F4F9FC", edgecolor="#0072B2", linewidth=1.1),
    )
    ax.set_ylabel("Quantized Lyapunov Potential L(Ω)", fontsize=10.5)
    ax.set_ylim(0, max(L_vals) * 1.25)
    ax.set_title("(C) Lyapunov Descent & Physical Discovery", fontsize=11.5, fontweight="bold")
    style_axes(ax)

    fig.suptitle("G-FORT Experiment 1 (RTX 4080): Geometric Paradigm Shift — Geocentric Epicycles to Canonical SO(4) Koopman",
                 fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    os.makedirs(FIG_DIR, exist_ok=True)
    out_fig = os.path.join(FIG_DIR, "fig_gfort_kepler.png")
    plt.savefig(out_fig, bbox_inches="tight", dpi=200)
    shutil.copy2(out_fig, os.path.join(ARTIFACT_DIR, "fig_gfort_kepler.png"))
    plt.close(fig)
    print(f"Saved & copied: {out_fig}")


def plot_exp2_quotient():
    with open(os.path.join(RESULTS_DIR, "exp2_quotient_genesis.json"), "r", encoding="utf-8") as f:
        d = json.load(f)

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0), dpi=200)
    fig.patch.set_facecolor("white")

    # ---- Panel A: Zero-Amnesia Retention (D) + Regime Mastery (~D) + Zero-Shot OOD Gauge Transfer ----
    ax = axes[0]
    methods = [
        "Stage 0\nBase O0",
        "Naive FT\n(No Orth)",
        "Post-S Only\n(No Q_op)",
        "G-FORT Full\n(Q_op o S_op)",
    ]
    acc_D = [
        d["stage0_base_D"]["D_train"]["exact_acc"] * 100,
        d["baseline_naive_finetune"]["D_train"]["exact_acc"] * 100,
        d["stage2_post_S_no_Q"]["D_train"]["exact_acc"] * 100,
        d["stage3_GFORT_Q_o_S"]["D_train"]["exact_acc"] * 100,
    ]
    acc_notD = [
        d["stage0_base_D"]["notD_train"]["exact_acc"] * 100,
        d["baseline_naive_finetune"]["notD_train"]["exact_acc"] * 100,
        d["stage2_post_S_no_Q"]["notD_train"]["exact_acc"] * 100,
        d["stage3_GFORT_Q_o_S"]["notD_train"]["exact_acc"] * 100,
    ]
    # For Stage 0 & Naive FT (only trained on 1 regime), OOD gauge on full D u ~D is bounded by ~50% max
    acc_ood = [
        d["stage0_base_D"]["D_ood_gauge"]["exact_acc"] * 50.0,  # ~D is 0%
        50.0,  # D is 0%, ~D is <=100%
        d["stage2_post_S_no_Q"]["all_ood_unseen_gauges"]["exact_acc"] * 100,
        d["stage3_GFORT_Q_o_S"]["all_ood_unseen_gauges"]["exact_acc"] * 100,
    ]

    x = np.arange(len(methods))
    w = 0.25
    b1 = ax.bar(x - w, acc_D, width=w, color="#0072B2", edgecolor="#222", label="Verified Domain D (Retention)")
    b2 = ax.bar(x,     acc_notD, width=w, color="#009E73", edgecolor="#222", label="New Regime ~D (Genesis)")
    b3 = ax.bar(x + w, [np.nan, np.nan, acc_ood[2], acc_ood[3]], width=w, color="#E69F00", edgecolor="#222",
                label="Unseen OOD Gauges g=6..11")

    for bars in [b1, b2, b3]:
        for bar in bars:
            h = bar.get_height()
            if not np.isnan(h):
                ax.text(bar.get_x() + bar.get_width() / 2.0, h + 1.8, f"{h:.0f}%", ha="center", va="bottom",
                        fontsize=7.5, fontweight="bold")

    ax.annotate("Catastrophic\nAmnesia (0%)", xy=(1 - w, 2.5), xytext=(0.48, 48),
                arrowprops=dict(arrowstyle="->", color="#D62728", lw=1.4),
                fontsize=8.0, color="#D62728", fontweight="bold", ha="center",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#D62728", alpha=0.9))
    ax.set_xticks(x)
    ax.set_xticklabels(methods, fontsize=8.8)
    ax.set_ylim(0, 134)
    ax.set_ylabel("Exact Next-State Accuracy (%)", fontsize=10.5)
    ax.set_title("(A) Zero-Amnesia & Zero-Shot OOD Transfer", fontsize=11.5, fontweight="bold")
    ax.legend(loc="upper center", ncol=2, fontsize=7.5, framealpha=0.95)
    style_axes(ax)

    # ---- Panel B: Oracle-Free Obstruction & Quotient Information Witnesses ----
    ax = axes[1]
    wit = d["witnesses"]
    labels_w = [
        "Fiber Var\n(D only)",
        "Fiber Var\n(D u ~D, O0)",
        "Fiber Var\n(Post-S)",
    ]
    vals_w = [wit["fiber_var_D_only"], wit["fiber_var_mixed_O0"], wit["fiber_var_post_S_probe"]]
    cols_w = ["#009E73", "#D62728", "#0072B2"]
    bars_w = ax.bar(labels_w, vals_w, color=cols_w, width=0.48, edgecolor="#222")
    for bar, v in zip(bars_w, vals_w):
        ax.text(bar.get_x() + bar.get_width() / 2.0, v + 1.1, f"{v:.2f}", ha="center", va="bottom",
                fontsize=9.5, fontweight="bold")

    ns = d["stage3_GFORT_Q_o_S"]["nullspace_audit"]
    info_box = (
        "Oracle-Free Witnesses & Null-Space Audit:\n"
        f"• CMI(Y'; probe | O0) = {wit['cmi_probe_bits']:.4f} bits (causal)\n"
        f"• CMI(Y'; gauge | S)  = {wit['cmi_nuisance_gauge_bits']:.4f} bits (nuisance)\n"
        f"• ||P⊥ H_D||_max      = {ns['P_perp_H_D_max_abs']:.2e}\n"
        f"• ||ΔW H_D||_max      = {ns['DeltaW_H_D_max_abs']:.2e}\n"
        f"• Gauge Diff (g=0,11) = {d['stage3_GFORT_Q_o_S']['gauge_orbit_max_logit_diff']:.1e}"
    )
    ax.text(
        0.50, 0.97, info_box, transform=ax.transAxes,
        ha="center", va="top", fontsize=7.9, family="monospace",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#FFFBF0", edgecolor="#D62728", linewidth=1.0),
    )
    ax.set_ylabel("Within-Fiber Variance E[Var(Y | π, u)]", fontsize=10.5)
    ax.set_ylim(0, 68)
    ax.set_title("(B) Internal Obstruction & Null-Space Witness", fontsize=11.5, fontweight="bold")
    style_axes(ax)

    # ---- Panel C: Lyapunov MDL Potential & Anti-Memorization Gate (Thm 5A-5D) ----
    ax = axes[2]
    g = d["lyapunov_gate_audit"]
    gate_labels = [
        "O0\nConfounded\n(432)",
        "O_mem\nMemorize\n(1728)",
        "O1 = S(O0)\nSplit\n(864)",
        "O2 = Q∘S\nQuotient\n(72, 12x!)",
    ]
    gate_L = [
        g["O0_confounded"]["L"],
        g["O_mem_proposal"]["L"],
        g["O1_after_S"]["L"],
        g["O2_after_Q_o_S"]["L"],
    ]
    gate_cols = ["#7F7F7F", "#D62728", "#E69F00", "#0072B2"]
    hatches = ["", "//", "", ""]
    bars_g = ax.bar(gate_labels, gate_L, color=gate_cols, width=0.55, edgecolor="#222")
    for bar, h in zip(bars_g, hatches):
        if h:
            bar.set_hatch(h)
    tags = ["START", "REJECTED\n(Thm 5D)", "ACCEPTED\n(ΔL=-2840)", "ACCEPTED\n(ΔL=-3960)"]
    for bar, v, tag in zip(bars_g, gate_L, tags):
        ax.text(bar.get_x() + bar.get_width() / 2.0, v + 180, f"L={v}\n{tag}",
                ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.set_ylabel("Quantized Lyapunov MDL Potential L(Ω)", fontsize=10.5)
    ax.set_ylim(0, max(gate_L) * 1.25)
    ax.set_title("(C) Lyapunov Gate & Anti-Memorization Barrier", fontsize=11.5, fontweight="bold")
    style_axes(ax)

    fig.suptitle("G-FORT Experiment 2 (RTX 4080 Transformer): Orthogonal Fiber-Split S + 12x Minimal Universal Quotient Q",
                 fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    out_fig = os.path.join(FIG_DIR, "fig_gfort_quotient.png")
    plt.savefig(out_fig, bbox_inches="tight", dpi=200)
    shutil.copy2(out_fig, os.path.join(ARTIFACT_DIR, "fig_gfort_quotient.png"))
    plt.close(fig)
    print(f"Saved & copied: {out_fig}")


if __name__ == "__main__":
    plot_exp1_kepler()
    plot_exp2_quotient()
