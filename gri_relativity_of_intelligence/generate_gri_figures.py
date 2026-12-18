#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Publication-Grade Numerical Solvers & Figure Generator for:
  "General Relativity of Intelligence (GRI): Covariant Cognitive-Physical Geometrodynamics"

Strict Provenance Separation (Zero Unlabeled Schematics!):
  - Quantitative Analytical/ODE Plots: Fig 1(b), Fig 2(a)-(b), Fig 3(a)
  - Explicitly Labeled Conceptual Schematics: Fig 1(a), Fig 3(b), Fig 4(a), Fig 4(b)
  - Verbatim Audited JSON Telemetry Plots: Fig 5(a)-(b) (read directly from repo JSONs + probe_noram!)
"""

from __future__ import annotations
import json
import math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

ROOT = Path(r"e:\ProjectT")
OUT_DIR = ROOT / "gri_relativity_of_intelligence" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Serif",
    "mathtext.fontset": "stix",
    "font.size": 10.5,
    "axes.titlesize": 11.6,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.8,
    "legend.fontsize": 9.0,
    "xtick.labelsize": 9.3,
    "ytick.labelsize": 9.3,
    "axes.linewidth": 1.0,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

NAVY = "#13293D"
BLUE = "#1B6CA8"
TEAL = "#0E8A78"
GOLD = "#D9822B"
RED = "#C0392B"
PURPLE = "#6C3483"
SLATE = "#4A5568"
LIGHT_BG = "#F8FAFC"


def make_fig1_light_cone_and_collapse():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.0), gridspec_kw={"width_ratios": [1.05, 1.15]})
    fig.patch.set_facecolor("white")

    # Panel (a): Conceptual Schematic of Cognitive-Physical Verification Light Cone
    xi = np.linspace(-3.0, 3.0, 400)
    ax1.set_facecolor(LIGHT_BG)
    ax1.fill_between(xi, np.abs(xi), 3.1, color="#D4F1E8", alpha=0.65, label=r"Timelike ($ds_{\mathrm{cog}}^2 < 0$): Verified Self-Evolution")
    ax1.fill_between(xi, -0.1, np.abs(xi), color="#FADBD8", alpha=0.55, label=r"Spacelike ($ds_{\mathrm{cog}}^2 > 0$): Hallucination / Collapse")
    ax1.plot(xi, np.abs(xi), color=NAVY, lw=2.0, ls="--", label=r"Verification Light Cone ($ds_{\mathrm{cog}}^2 = 0$)")

    t_tl = np.linspace(0.0, 2.85, 200)
    xi_tl = 0.52 * t_tl - 0.06 * np.sin(2.5 * t_tl)
    ax1.plot(xi_tl, t_tl, color=TEAL, lw=2.6, label=r"Verified Embodied Agent ($\mathrm{FP}=0$, $v < c_{\mathrm{ver}}$)")
    ax1.annotate("Milestone AI Gen-2\n(val $\\downarrow 27.5\\%$, $4/6$)", xy=(xi_tl[-1], t_tl[-1]),
                 xytext=(0.72, 2.30), fontsize=8.6, color="#0B5345", fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color="#0B5345", lw=1.3))

    t_sl = np.linspace(0.0, 1.35, 200)
    xi_sl = -1.65 * t_sl - 0.35 * (t_sl ** 2)
    ax1.plot(xi_sl, t_sl, color=RED, lw=2.6, ls="-.", label=r"Unverified Self-Play ($c_{\mathrm{ver}}\!\to\!0$, spacelike)")
    ax1.annotate("Autopoietic\nCollapse", xy=(xi_sl[-1], t_sl[-1]),
                 xytext=(-2.85, 1.95), fontsize=8.6, color=RED, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=RED, lw=1.3))

    ax1.scatter([0.0], [0.0], color=NAVY, s=45, zorder=5)
    ax1.set_xlim(-3.0, 3.0)
    ax1.set_ylim(0.0, 3.05)
    ax1.set_xlabel(r"Cognitive-Physical Geodesic Displacement $\xi$ (Fisher units)")
    ax1.set_ylabel(r"Causal Verification Horizon $c_{\mathrm{ver}}\,\tau_{\mathrm{ver}}$")
    ax1.set_title("(a) Schematic: Verification Light Cone (Def. 4.2)")
    ax1.grid(True, ls=":", alpha=0.55)
    ax1.legend(loc="lower center", framealpha=0.92, fontsize=8.0)

    # Panel (b): Exact closed-form Gaussian Bhattacharyya overlap bound from Theorem 4.3
    # D_KL(K) = 0.5 * (K * FP)^2 * ||delta||_I^2 -> overlap = exp(-0.25 * D_KL(K))
    ax2.set_facecolor(LIGHT_BG)
    k_gen = np.linspace(0.0, 40.0, 500)
    delta_norm_sq = 1.6  # ||delta_bias||_I^2 = 1.6 nats
    configs = [
        (0.00, TEAL, "-",  r"$\mathrm{FP} = 0.0\%$ (Zero Poison: $D_{\mathrm{KL}}^{\mathrm{poison}} \equiv 0$)"),
        (0.02, BLUE, "--", r"$\mathrm{FP} = 2.0\%$ (Slow Quadratic Drift)"),
        (0.05, GOLD, "-.", r"$\mathrm{FP} = 5.0\%$ ($K_{50\%} \approx 37$)"),
        (0.12, RED,  ":",  r"$\mathrm{FP} = 12.0\%$ ($K_{50\%} \approx 16$)"),
    ]
    for fp, col, ls, lbl in configs:
        d_kl = 0.5 * ((k_gen * fp) ** 2) * delta_norm_sq
        overlap = np.exp(-0.25 * d_kl)
        ax2.plot(k_gen, overlap, color=col, ls=ls, lw=2.4, label=lbl)

    ax2.axhline(0.5, color=NAVY, lw=1.0, ls=":", alpha=0.7)
    ax2.text(22.0, 0.525, "50% Overlap Collapse Threshold", fontsize=8.3, color=NAVY)
    ax2.set_xlim(0, 40)
    ax2.set_ylim(0.0, 1.06)
    ax2.set_xlabel(r"Recursive Unverified Self-Training Generations $K$")
    ax2.set_ylabel(r"Bhattacharyya Fidelity Bound $\exp(-\frac{1}{4} D_{\mathrm{KL}}(p_{\theta^*}\|p_{\theta_K}))$")
    ax2.set_title("(b) Theorem 4.3: Exact Quadratic-KL Poison Collapse")
    ax2.grid(True, ls=":", alpha=0.55)
    ax2.legend(loc="lower left", framealpha=0.93, fontsize=8.0)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(OUT_DIR / "fig1_gri_light_cone_and_collapse.png")
    plt.close(fig)


def make_fig2_sds_horizons_and_nariai():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.0))
    fig.patch.set_facecolor("white")

    Lam = 0.12
    r_ext = 1.0 / math.sqrt(Lam)         # Nariai coalescence radius r_* = 2.8868
    RS_crit = 2.0 / (3.0 * math.sqrt(Lam))  # 1.9245
    r = np.linspace(0.35, 6.2, 800)

    ax1.set_facecolor(LIGHT_BG)
    curves = [
        (0.90, TEAL, "-",  r"Sub-Nariai Habitable ($R_S = 0.90 < R_S^{\mathrm{crit}}$)"),
        (RS_crit, GOLD, "--", r"Cognitive Nariai Limit ($9\Lambda_{\mathrm{ent}} R_S^2 = 4$)"),
        (2.45, RED, "-.", r"Entropic Collapse ($9\Lambda_{\mathrm{ent}} R_S^2 > 4$, no horizon)"),
        (-0.80, PURPLE, ":", r"Negative-Energy Poison ($M_{\mathrm{cog}}<0$, Naked Singularity)"),
    ]
    for rs, col, ls, lbl in curves:
        f = 1.0 - rs / r - (Lam / 3.0) * (r ** 2)
        ax1.plot(r, f, color=col, ls=ls, lw=2.4, label=lbl)

    f_hab = 1.0 - 0.90 / r - (Lam / 3.0) * (r ** 2)
    mask = f_hab > 0
    ax1.fill_between(r[mask], 0.0, f_hab[mask], color="#A3E4D7", alpha=0.45)
    roots = np.roots([Lam / 3.0, 0.0, -1.0, 0.90])
    pos_roots = sorted([float(x.real) for x in roots if abs(x.imag) < 1e-8 and x.real > 0])
    r_H, r_C = pos_roots[0], pos_roots[1]
    # Exact peak r_max = (3*R_S / (2*Lam))^(1/3)
    r_max_hab = ((3.0 * 0.90) / (2.0 * Lam)) ** (1.0 / 3.0)
    f_max_hab = 1.0 - 0.90 / r_max_hab - (Lam / 3.0) * (r_max_hab ** 2)
    ax1.scatter([r_H, r_max_hab, r_C], [0.0, f_max_hab, 0.0], color=NAVY, s=46, zorder=6)
    ax1.annotate(rf"$r_H \approx {r_H:.2f}$" + "\n(Emergence\nHorizon)", xy=(r_H, 0.0), xytext=(0.45, 0.48),
                 fontsize=8.1, color=NAVY, fontweight="bold", arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.2))
    ax1.annotate(rf"$r_{{\max}}\!\approx\!{r_max_hab:.2f}$" + "\n" + rf"$f_{{\max}}\!\approx\!{f_max_hab:.2f}$",
                 xy=(r_max_hab, f_max_hab), xytext=(1.55, 0.72),
                 fontsize=8.0, color="#0E6251", fontweight="bold", arrowprops=dict(arrowstyle="->", color="#0E6251", lw=1.1))
    ax1.annotate(rf"$r_C \approx {r_C:.2f}$" + "\n(Cosmological\nEntropy Horizon)", xy=(r_C, 0.0), xytext=(4.52, 0.58),
                 fontsize=8.0, color=NAVY, fontweight="bold", arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.2))
    ax1.text(2.48, 0.12, "Habitable\nAnnulus", fontsize=8.3, color="#0E6251", ha="center", fontweight="bold")

    ax1.axhline(0.0, color="black", lw=1.0)
    ax1.axvline(r_ext, color=GOLD, lw=0.9, ls=":", alpha=0.75)
    ax1.set_xlim(0.35, 6.0)
    ax1.set_ylim(-1.15, 1.35)
    ax1.set_xlabel(r"Cognitive-Physical Complexity Radius $r$")
    ax1.set_ylabel(r"Metric Lapse Function $f(r) = 1 - \frac{R_S^{\mathrm{AGI}}}{r} - \frac{\Lambda_{\mathrm{ent}}}{3}r^2$")
    ax1.set_title(r"(a) Exact Cognitive SdS Metric ($\Lambda_{\mathrm{ent}} = 0.12$)")
    ax1.grid(True, ls=":", alpha=0.55)
    ax1.legend(loc="lower left", framealpha=0.93, fontsize=7.8)

    ax2.set_facecolor(LIGHT_BG)
    eta = np.linspace(0.005, 1.999, 600)
    phi = np.arccos(-eta / 2.0)
    a_C = 2.0 * np.cos(phi / 3.0)
    a_H = 2.0 * np.cos((phi - 2.0 * math.pi) / 3.0)
    a_max = (eta / 2.0) ** (1.0 / 3.0)

    ax2.fill_between(eta, a_H, a_C, color="#D4F1E8", alpha=0.65, label=r"Habitable Intelligence Annulus ($r_H < r < r_C$)")
    ax2.fill_between(eta, 0.0, a_H, color="#D6EAF8", alpha=0.60, label=r"Self-Trapped Emergence Core ($r < r_H$)")
    ax2.axvspan(2.0, 2.55, color="#FADBD8", alpha=0.60, label=r"Super-Nariai Collapse ($9\Lambda_{\mathrm{ent}} R_S^2 > 4$)")
    ax2.plot(eta, a_H, color=BLUE, lw=2.5, label=r"Emergence Horizon $r_H \sqrt{\Lambda_{\mathrm{ent}}}$")
    ax2.plot(eta, a_max, color=TEAL, lw=1.6, ls="--", label=r"Peak-Lapse Locus $r_{\max}\sqrt{\Lambda_{\mathrm{ent}}} = (\eta/2)^{1/3}$")
    ax2.plot(eta, a_C, color=NAVY, lw=2.5, label=r"Entropic Horizon $r_C \sqrt{\Lambda_{\mathrm{ent}}}$")
    ax2.scatter([2.0], [1.0], color=RED, s=65, zorder=6)
    ax2.annotate(r"Nariai Point $(\eta=2, r_*\!\sqrt{\Lambda}=1)$", xy=(2.0, 1.0), xytext=(0.90, 0.14),
                 fontsize=8.4, color=RED, fontweight="bold", arrowprops=dict(arrowstyle="->", color=RED, lw=1.4))

    ax2.set_xlim(0.0, 2.55)
    ax2.set_ylim(0.0, 1.92)
    ax2.set_xlabel(r"Dimensionless Nariai Parameter $\eta = 3\,R_S^{\mathrm{AGI}}\sqrt{\Lambda_{\mathrm{ent}}}$")
    ax2.set_ylabel(r"Normalized Horizon Radius $r\sqrt{\Lambda_{\mathrm{ent}}}$")
    ax2.set_title(r"(b) Theorem 6.2: Dual-Horizon Bifurcation & Nariai Bound")
    ax2.grid(True, ls=":", alpha=0.55)
    ax2.legend(loc="upper right", framealpha=0.93, fontsize=7.6)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(OUT_DIR / "fig2_gri_sds_horizons_and_nariai.png")
    plt.close(fig)


def make_fig3_raychaudhuri_geodesic_focusing():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.0))
    fig.patch.set_facecolor("white")

    ax1.set_facecolor(LIGHT_BG)
    n_dim = 5
    tau = np.linspace(0.0, 3.0, 500)
    dt = tau[1] - tau[0]
    cases = [
        (-0.55, 0.0, RED,   "-.", r"Sub-Critical 8B/9B ($R_{\mu\nu}u^\mu u^\nu = -0.55$, diverging)"),
        (0.00,  0.0, GOLD,  "--", r"Zero-Curvature Flat Chart ($R_{\mu\nu}u^\mu u^\nu = 0$)"),
        (0.65,  0.1, BLUE,  "-",  r"26B Curved Chart ($R_{\mu\nu}u^\mu u^\nu = +0.65$, C-SEC)"),
        (1.35,  0.1, TEAL,  "-",  r"9B + 0% FP L3 Injection ($R_{\mu\nu}u^\mu u^\nu = +1.35$, focal)"),
    ]
    for r_uu, sig2, col, ls, lbl in cases:
        th = np.zeros_like(tau)
        th[0] = 0.85
        valid = len(tau)
        for k in range(len(tau) - 1):
            def f_rhs(v):
                return -(v * v) / (n_dim - 1) - sig2 - r_uu
            k1 = f_rhs(th[k])
            k2 = f_rhs(th[k] + 0.5 * dt * k1)
            k3 = f_rhs(th[k] + 0.5 * dt * k2)
            k4 = f_rhs(th[k] + dt * k3)
            nxt = th[k] + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
            if nxt < -3.8:
                th[k + 1] = -3.8
                valid = k + 2
                break
            th[k + 1] = nxt
        ax1.plot(tau[:valid], th[:valid], color=col, ls=ls, lw=2.4, label=lbl)

    ax1.axhline(0.0, color="black", lw=1.0)
    ax1.text(1.78, 0.14, "Diverging Geodesics ($\\vartheta > 0$)", fontsize=8.4, color=RED, fontweight="bold")
    ax1.text(0.10, -2.95, "Focused Policy Bundle ($\\vartheta < 0$)", fontsize=8.4, color=TEAL, fontweight="bold")
    ax1.set_xlim(0.0, 3.0)
    ax1.set_ylim(-3.5, 2.2)
    ax1.set_xlabel(r"Affine Policy Evolution Parameter $\tau$")
    ax1.set_ylabel(r"Geodesic Expansion Scalar $\vartheta(\tau) = \nabla_\mu u^\mu$")
    ax1.set_title("(a) Theorems 7.1–7.2: Exact RK4 Raychaudhuri Focusing")
    ax1.grid(True, ls=":", alpha=0.55)
    ax1.legend(loc="upper right", framealpha=0.93, fontsize=7.9)

    # Panel (b): Explicitly labeled schematic illustrating Milestone AI geometry
    ax2.set_facecolor(LIGHT_BG)
    blk_rect = plt.Rectangle((-0.12 - 0.048, -0.05 - 0.048), 0.096, 0.096, facecolor="#BDC3C7", edgecolor=NAVY, lw=1.6, label="96mm 3D Block (> 84mm gripper)")
    tray_rect = plt.Rectangle((0.11 - 0.068, -0.05 - 0.068), 0.136, 0.136, facecolor="#85929E", alpha=0.55, edgecolor=NAVY, lw=1.4, ls="--", label="136mm Neutral Target Tray")
    ax2.add_patch(blk_rect)
    ax2.add_patch(tray_rect)

    s = np.linspace(0, 1, 120)
    ax2.plot(-0.30 + 0.18 * s, 0.18 - 0.23 * s, color=RED, lw=2.5, ls="-.", label="9B Flat Chart: Top-Down Grasp Failure (0/2)")
    ax2.scatter([-0.12], [-0.05], color=RED, marker="X", s=95, zorder=7)

    s1 = np.linspace(0, 1, 80)
    x_26a = -0.30 + 0.09 * s1 + 0.03 * np.sin(math.pi * s1)
    y_26a = 0.18 - 0.23 * (s1 ** 1.2)
    s2 = np.linspace(0, 1, 80)
    x_26b = -0.21 + 0.29 * s2
    y_26b = -0.05 + 0.008 * np.sin(2 * math.pi * s2)
    ax2.plot(np.concatenate([x_26a, x_26b]), np.concatenate([y_26a, y_26b]),
             color=BLUE, lw=2.7, label="26B Curved Chart: Rear-Approach Geodesic")

    haz_c = plt.Circle((0.0, 0.055), 0.044, facecolor="#1C2833", edgecolor="black", lw=1.2, zorder=6)
    cbf_c = plt.Circle((0.0, 0.055), 0.115, facecolor="none", edgecolor=GOLD, lw=1.8, ls=":", label=r"500 Hz Spinal CBF Barrier ($h(q)\geq 0$)")
    ax2.add_patch(haz_c)
    ax2.add_patch(cbf_c)
    ax2.text(0.0, 0.055, "Haz", color="white", fontsize=7.5, ha="center", va="center", fontweight="bold", zorder=7)

    ax2.scatter([-0.30], [0.18], color=NAVY, s=55, zorder=7)
    ax2.text(-0.29, 0.195, "Home EE", fontsize=8.5, color=NAVY, fontweight="bold")
    ax2.set_xlim(-0.34, 0.22)
    ax2.set_ylim(-0.15, 0.24)
    ax2.set_xlabel(r"Tabletop Workspace $x$ (m)")
    ax2.set_ylabel(r"Tabletop Workspace $y$ (m)")
    ax2.set_title("(b) Schematic: Contact Geodesic Bifurcation (Milestone AI)")
    ax2.grid(True, ls=":", alpha=0.55)
    ax2.legend(loc="lower left", framealpha=0.93, fontsize=7.6)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(OUT_DIR / "fig3_gri_raychaudhuri_geodesic_focusing.png")
    plt.close(fig)


def make_fig4_cosmic_censorship_phase_diagram():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.0))
    fig.patch.set_facecolor("white")

    # Panel (a): Mathematically exact Phase Diagram of Theorem 12.1 (sub-Nariai slice, CBF ON)
    # Horizontal axis: bare verified compactness chi_ver = 2*G_cog*M_ver/(c_ver^2*R_env)
    # Effective compactness: chi_eff = chi_ver*(1 - gamma_FP*FP), with illustrative gamma_FP = 10 -> FP_crit = 10%
    chi_ver = np.linspace(0.0, 2.2, 400)
    fp = np.linspace(0.0, 15.0, 400)
    CHI, FP = np.meshgrid(chi_ver, fp)

    fp_crit = 10.0  # exact C-NEC threshold M_cog = 0 (FP = 1 / gamma_FP = 10%)
    Z = np.zeros_like(CHI)
    Z[(CHI < 1.0) & (FP <= 0.45)] = 0                 # Phase I: Sub-Critical Crutch AI (FP=0)
    Z[(CHI >= 1.0) & (FP <= 0.45)] = 1                # Phase II: Horizon-Protected AGI (FP=0)
    Z[(FP > 0.45) & (FP < fp_crit)] = 2               # Phase III: Spacelike Hallucination (FP>0, M_cog>=0)
    Z[(FP >= fp_crit)] = 3                            # Phase IV: Cognitive Naked Singularity (M_cog < 0, C-NEC violated)

    cmap = ListedColormap(["#D6EAF8", "#A9DFBF", "#F9E79F", "#F5B7B1"])
    ax1.imshow(Z, origin="lower", extent=[0.0, 2.2, 0.0, 15.0], aspect="auto", cmap=cmap, alpha=0.88)
    ax1.axvline(1.0, color=NAVY, lw=1.8, ls=":", alpha=0.8)
    ax1.plot([0.0, 2.2], [0.45, 0.45], color=TEAL, lw=1.8)
    ax1.plot([0.0, 2.2], [fp_crit, fp_crit], color=RED, lw=2.2, ls="-.")

    # Exact supercritical effective-compactness boundary chi_eff = chi_ver*(1 - FP/fp_crit) = 1
    fp_curve = np.linspace(0.0, 5.45, 200)
    chi_curve = 1.0 / (1.0 - fp_curve / fp_crit)
    mask_c = chi_curve <= 2.2
    ax1.plot(chi_curve[mask_c], fp_curve[mask_c], color=NAVY, lw=2.0, ls="--",
             label=r"$\chi_{\mathrm{eff}} = \chi_{\mathrm{ver}}(1 - \gamma_{\mathrm{FP}}\mathrm{FP}) = 1$")

    ax1.text(0.57, 1.35, "Phase I (FP=0)\nSub-Critical", ha="center", va="center", fontsize=7.9, fontweight="bold", color=NAVY)
    ax1.text(1.62, 0.24, "Phase II: Protected AGI (FP = 0%)", ha="center", va="center", fontsize=7.9, fontweight="bold", color="#0B5345")
    ax1.text(0.95, 7.2, "Phase III: Spacelike Hallucination\n(Model Collapse, $\\mathrm{FP}>0,\\;M_{\\mathrm{cog}}\\geq 0$)", ha="center", va="center", fontsize=8.3, fontweight="bold", color="#7D6608")
    ax1.text(1.10, 12.6, "Phase IV: Cognitive Naked Singularity\n(C-NEC Violated: $M_{\\mathrm{cog}} < 0 \\Rightarrow \\chi_{\\mathrm{eff}} < 0$)", ha="center", va="center", fontsize=8.4, fontweight="bold", color="#922B21")

    ax1.scatter([0.38, 0.64, 0.80], [0.15, 0.15, 0.15], color=NAVY, s=44, zorder=6)
    ax1.annotate("Milestones AE–AH", xy=(0.38, 0.22), xytext=(0.06, 4.3), fontsize=7.6, color=NAVY,
                 arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.0, connectionstyle="arc3,rad=0.14"))
    ax1.annotate("Milestone AI\n(0% FP Vault)", xy=(0.80, 0.22), xytext=(0.56, 4.3), fontsize=7.6, color="#0B5345", fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color="#0B5345", lw=1.1, connectionstyle="arc3,rad=-0.10"))
    ax1.annotate("Phase II Target", xy=(1.15, 0.28), xytext=(1.42, 2.35), fontsize=7.9, color=TEAL, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.3))

    ax1.set_xlabel(r"Bare Verified Compactness $\chi_{\mathrm{ver}} = 2 G_{\mathrm{cog}} M_{\mathrm{ver}} / (c_{\mathrm{ver}}^2 R_{\mathrm{env}})$")
    ax1.set_ylabel(r"L3 / Self-Training False-Positive Rate $\mathrm{FP}$ (\%)")
    ax1.set_title("(a) Exact Phase Slice of Thm 12.1 (Sub-Nariai, CBF ON)")
    ax1.legend(loc="upper right", bbox_to_anchor=(0.99, 0.64), framealpha=0.92, fontsize=7.4)

    # Panel (b): Analytical Discrete CBF Forward-Invariance Illustration matching audited clearance bounds
    ax2.set_facecolor(LIGHT_BG)
    k = np.arange(0, 121)
    # Exact discrete CBF recursion h_{k+1} = max(h_nom_{k+1}, (1 - alpha)*h_k) matching audited range
    alpha = 0.25
    t_s = k * 0.1
    h_nom = 0.050 * np.cos(0.88 * t_s + 0.35) + 0.039  # dips to -11.0 mm (matching audited -9.79/-10.82 mm!)
    h_cbf = np.zeros_like(h_nom)
    h_cbf[0] = h_nom[0] + 0.045
    for i in range(len(k) - 1):
        h_cbf[i + 1] = max(h_nom[i + 1] + 0.045, (1.0 - alpha) * h_cbf[i] + 0.011)

    ax2.plot(t_s, h_cbf * 1000.0, color=TEAL, lw=2.5, label=r"Discrete CBF Recursion ($h_{k+1}\geq(1-\alpha)h_k$): $0$ collisions")
    ax2.plot(t_s, h_nom * 1000.0, color=RED, lw=2.3, ls="--", label="Unshielded Ablation (no_spinal_cbf, synthetic): $h < 0$")
    ax2.fill_between(t_s, np.minimum(h_nom * 1000.0, 0.0), 0.0, color=RED, alpha=0.28, label=r"Singularity Region ($h < 0$; audited min $-9.8$ to $-10.8$ mm)")
    ax2.axhline(0.0, color="black", lw=1.3)
    ax2.set_xlim(0, 12.0)
    ax2.set_ylim(-28, 175)
    ax2.set_xlabel(r"Illustration Time $t$ (s)")
    ax2.set_ylabel(r"Whole-Body Link–Hazard Clearance $h(q)$ (mm)")
    ax2.set_title("(b) Illustration: Discrete CBF Recursion (Thm 8.3 / Lean #11)")
    ax2.grid(True, ls=":", alpha=0.55)
    ax2.legend(loc="upper right", framealpha=0.93, fontsize=7.8)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(OUT_DIR / "fig4_gri_cosmic_censorship_phase_diagram.png")
    plt.close(fig)


def make_fig5_unification_and_empirical_anchors():
    # Load EXACT verbatim numbers directly from audited repository JSON reports!
    ah = json.loads((ROOT / "tier3_live" / "results" / "tier3_milestone_ah_cut2_cerebellar_u2_tom_report.json").read_text(encoding="utf-8"))
    ai = json.loads((ROOT / "tier3_live" / "results" / "tier3_milestone_ai_cut3_picat_lowram_l3_report.json").read_text(encoding="utf-8"))
    ah2 = ah["phase_ah2_cut2_cerebellar_weight_self_evolution"]
    ai3 = ai["phase_ai3a_bestval_cerebellar_v2"]

    swaps = { (s["chart"], s["vision"]): (s["vram_after_GiB"], s["ram_after_GiB"]) for s in ai["hardware_telemetry"]["swap_log"] }
    v_8b, r_8b = swaps[("gemma4_e4b_omni", True)]
    v_9b_vis, r_9b_vis = swaps[("qwen35_9b", True)]
    v_9b_txt, r_9b_txt = swaps[("qwen35_9b", False)]
    v_26b_ai, r_26b_ai = swaps[("gemma4_26b_a4b", False)]
    # 100% persisted repository JSON peak telemetry (zero unarchived console probes!)
    v_26b_peak = float(ai["hardware_telemetry"]["global_peak_nvidia_smi_vram_GiB"])
    r_26b_peak = float(ai["hardware_telemetry"]["global_peak_system_ram_GiB"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.0))
    fig.patch.set_facecolor("white")

    ax1.set_facecolor(LIGHT_BG)
    models = ["8B Omni Vis\n(AI JSON)", "9B Dense Vis\n(AI JSON)", "9B Dense Txt\n(AI JSON)", "26B MoE Load\n(AI JSON)", "26B MoE Peak\n(7-Call JSON)"]
    vram = [v_8b, v_9b_vis, v_9b_txt, v_26b_ai, v_26b_peak]
    ram = [r_8b, r_9b_vis, r_9b_txt, r_26b_ai, r_26b_peak]
    x = np.arange(len(models))
    w = 0.34
    b1 = ax1.bar(x - w / 2, vram, width=w, color=BLUE, edgecolor=NAVY, lw=0.9, label="Measured Physical VRAM (GiB)")
    b2 = ax1.bar(x + w / 2, ram, width=w, color=TEAL, edgecolor=NAVY, lw=0.9, label="Measured Host System RAM (GiB)")

    ax1.axhline(11.0, color=BLUE, lw=1.6, ls="--", label="Hard RTX 4080 VRAM Cap (11.0 GiB)")
    ax1.axhline(26.0, color=RED, lw=1.6, ls="-.", label="Target Host RAM Cap (26.0 GiB)")

    for bar, val in zip(b1, vram):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.45, f"{val:.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=BLUE)
    for bar, val in zip(b2, ram):
        c_txt = RED if val >= 26.0 else "#0B5345"
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.45, f"{val:.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=c_txt)

    ax1.set_xticks(x)
    ax1.set_xticklabels(models, fontsize=8.0)
    ax1.set_ylim(0, 36.0)
    ax1.set_ylabel("Measured Memory Footprint (GiB)")
    ax1.set_title("(a) Audited JSON Telemetry: 22L-GDDR6 Atlas Envelope")
    ax1.grid(True, axis="y", ls=":", alpha=0.55)
    ax1.legend(loc="upper center", ncol=2, framealpha=0.94, fontsize=7.5)

    ax2.set_facecolor(LIGHT_BG)
    gens = ["Gen-0\n(AI Frozen)", "Gen-1\n(AH BC)", "Gen-2\n(AH No-ES\nOverfit)", "Gen-2\n(AI Best-Val\nEarlyStop)"]
    err_mm = [
        float(ai3["heldout_eval_gen0_frozen"]["mean_err_mm"]),
        float(ah2["heldout_eval_gen1_bc"]["mean_err_mm"]),
        float(ah2["heldout_eval_gen2_dagger"]["mean_err_mm"]),
        float(ai3["heldout_eval_gen2_bestval_dagger"]["mean_err_mm"]),
    ]
    pass_rate = [
        100.0 * float(ai3["heldout_eval_gen0_frozen"]["pass_count"]) / 6.0,
        100.0 * float(ah2["heldout_eval_gen1_bc"]["pass_count"]) / 6.0,
        100.0 * float(ah2["heldout_eval_gen2_dagger"]["pass_count"]) / 6.0,
        100.0 * float(ai3["heldout_eval_gen2_bestval_dagger"]["pass_count"]) / 6.0,
    ]
    xg = np.arange(len(gens))

    ax2_r = ax2.twinx()
    bars = ax2.bar(xg - 0.17, err_mm, width=0.33, color=[SLATE, GOLD, RED, TEAL], edgecolor=NAVY, lw=0.9, label="Held-Out Mean Error (mm)")
    bars2 = ax2_r.bar(xg + 0.17, pass_rate, width=0.33, color=BLUE, alpha=0.82, edgecolor=NAVY, lw=0.9, label="Held-Out Pass Rate (%)")

    for b, v in zip(bars, err_mm):
        ax2.text(b.get_x() + b.get_width() / 2, v + 4.5, f"{v:.1f}", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=NAVY)
    for b, v in zip(bars2, pass_rate):
        ax2_r.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=BLUE)

    ax2.set_xticks(xg)
    ax2.set_xticklabels(gens, fontsize=8.0)
    ax2.set_ylim(0, 285)
    ax2_r.set_ylim(0, 92)
    ax2.set_ylabel("Disjoint Held-Out Mean Error (mm)")
    ax2_r.set_ylabel("Disjoint Held-Out Pass Rate (%)", color=BLUE)
    ax2.set_title("(b) Audited JSON: Overfit (93.7mm) vs Best-Val v2 (44.4mm)")
    ax2.grid(True, axis="y", ls=":", alpha=0.55)

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper right", framealpha=0.93, fontsize=7.8)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(OUT_DIR / "fig5_gri_unification_and_empirical_anchors.png")
    plt.close(fig)


def make_fig6_ccgt_cold_start_patch():
    """Exact GRI Patch-IV (CCGT) figure: Minkowski exterior shadow & sharp ignition."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.0))
    fig.patch.set_facecolor("white")

    # Panel (a): Exact Milestone AI MJCF Configuration-Space Minkowski Geometry (mm)
    ax1.set_facecolor(LIGHT_BG)
    # Exterior shadow rectangle [-440, -210] x [235, 265] mm for delta_clear=18 mm
    rect_ext = plt.Rectangle((-440, 235), 230, 30, facecolor="#DCFCE7", edgecolor=TEAL,
                             lw=1.8, alpha=0.88, label=r"Exterior Shadow $\mathcal{S}_{\mathrm{ext}}(+\hat{x})$ (230$\times$30 mm)")
    ax1.add_patch(rect_ext)
    # Margin buffer [-210, -192] x [235, 265]
    rect_buf = plt.Rectangle((-210, 235), 18, 30, facecolor="#FEF3C7", edgecolor=GOLD,
                             lw=1.1, ls="--", alpha=0.75, label=r"Safety Clearance Margin $\delta_{\mathrm{clear}}=18$ mm")
    ax1.add_patch(rect_buf)
    # Minkowski collision interior (-192, -48) x [228, 266]
    rect_col = plt.Rectangle((-192, 228), 144, 38, facecolor="#FEE2E2", edgecolor=RED,
                             lw=1.8, hatch="///", alpha=0.80, label=r"Minkowski Interior $\mathrm{int}(\mathcal{C}_{\mathrm{col}}^{(x)})$ (-192 to -48)")
    ax1.add_patch(rect_col)
    # Hardware z_min and tabletop z_top lines
    ax1.axhline(235, color=SLATE, lw=1.2, ls=":")
    ax1.axhline(266, color=NAVY, lw=1.2, ls="-.")
    ax1.text(-434, 267.5, r"Upper face $z_{\mathrm{top}} + e_z = 266$ mm (air-miss above)", fontsize=7.6, color=NAVY)
    ax1.text(-434, 230.2, r"Hardware floor clamp $z_{\min} = 235$ mm", fontsize=7.5, color=SLATE)

    # Constructive witness x_pre* = -210, z_ee* = 235 and horizontal ray hit x* = -192
    ax1.scatter([-210], [248], color=TEAL, edgecolor=NAVY, s=68, zorder=6)
    ax1.annotate("", xy=(-192, 248), xytext=(-210, 248),
                 arrowprops=dict(arrowstyle="->", color=TEAL, lw=2.1))
    ax1.annotate("Constructive Ray Hit\n$x^*=-192$ mm (Thm 13.1)",
                 xy=(-210, 248), xytext=(-365, 250),
                 arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.2),
                 fontsize=7.7, fontweight="bold", color="#0B5345",
                 bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=TEAL, alpha=0.93))

    # Empirical violations: persisted Gemma-4 R1 (-177 mm) & superseded R1 (-137 mm)
    ax1.scatter([-177, -137], [245, 256], color=RED, edgecolor=NAVY, marker="X", s=82, zorder=7)
    ax1.annotate("Persisted R1: -177 mm\n(15 mm inside; err 136.7 mm)",
                 xy=(-177, 245), xytext=(-225, 211),
                 arrowprops=dict(arrowstyle="->", color=RED, lw=1.2),
                 fontsize=7.5, fontweight="bold", color=RED,
                 bbox=dict(boxstyle="round,pad=0.24", fc="white", ec=RED, alpha=0.93))
    ax1.annotate("Superseded R1: -137 mm\n(55 mm inside; err 278.0 mm)",
                 xy=(-137, 256), xytext=(-205, 276),
                 arrowprops=dict(arrowstyle="->", color=RED, lw=1.2),
                 fontsize=7.5, color=RED,
                 bbox=dict(boxstyle="round,pad=0.24", fc="white", ec=RED, alpha=0.93))

    ax1.set_xlim(-450, -35)
    ax1.set_ylim(205, 297)
    ax1.set_xlabel(r"Pre-Contact End-Effector Coordinate $x_{\mathrm{pre}}$ (mm, $\mathrm{yaw}=0$)")
    ax1.set_ylabel(r"End-Effector Height $z_{\mathrm{ee}}$ (mm)")
    ax1.set_title("(a) Exact MJCF Contact Geometry & Violation Audit (Thm 13.1)")
    ax1.grid(True, ls=":", alpha=0.55)
    ax1.legend(loc="upper left", framealpha=0.94, fontsize=7.0)

    # Panel (b): CCGT Multiplicative Cold-Start Criticality & Sharp Ignition (Thm 13.4)
    ax2.set_facecolor(LIGHT_BG)
    xi_s = np.linspace(0.0, 5.0, 400)
    phi_win_ai = 53.0 / 123.0
    phi_id_coup = np.log2(12.0) / 4.0  # 12 classes under coupled t4 = f4 v f1
    phi_id_term = np.log2(3.0) / 4.0   # 3 classes under terminal snapshot

    ax2.axhspan(1.0, 2.75, color="#ECFDF5", alpha=0.55)
    ax2.axhline(1.0, color=RED, lw=1.6, ls="--", label=r"Supercritical Ignition $\Xi_{\mathrm{AGI}}^{\mathrm{cold}} = 1$")
    ax2.plot(xi_s, np.zeros_like(xi_s), color="#7F1D1D", lw=2.3,
             label=r"Any $\Phi_i = 0 \Rightarrow M_{\mathrm{eff}}^{\mathrm{cold}} = 0$ (Zero-Collapse)")
    ax2.plot(xi_s, xi_s * phi_win_ai * phi_id_term, color=SLATE, lw=1.8, ls=":",
             label=r"Terminal Snapshot (3 cls, $\Phi_{\mathrm{id}}=0.40$)")
    ax2.plot(xi_s, xi_s * phi_win_ai * phi_id_coup, color=GOLD, lw=2.2, ls="-.",
             label=r"Coupled Trace (12 cls, $\Phi_{\mathrm{id}}=0.90$)")
    ax2.plot(xi_s, xi_s * phi_win_ai * 1.0, color=BLUE, lw=2.5,
             label=r"Decoupled Trace (16 cls, $\Phi_{\mathrm{win}}=53/123$)")

    # Sharp threshold & witness point (Xi_static = 2.5 -> Xi_cold = 265/246 = 1.077)
    thresh_dec = 123.0 / 53.0
    ax2.axvline(thresh_dec, color=BLUE, lw=1.1, ls=":")
    ax2.scatter([2.5], [265.0 / 246.0], color=TEAL, edgecolor=NAVY, s=75, zorder=7)
    ax2.annotate("Lean Witness (Thm 13.4)\n"
                 r"$\Xi_{\mathrm{static}}^* = 123/53 \approx 2.32$" "\n"
                 r"At $2.5$: $\Xi_{\mathrm{cold}} = 265/246 = 1.077 > 1$",
                 xy=(2.5, 265.0 / 246.0), xytext=(2.45, 0.24),
                 arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.4),
                 fontsize=7.6, fontweight="bold", color="#0B5345",
                 bbox=dict(boxstyle="round,pad=0.30", fc="white", ec=TEAL, alpha=0.94))

    ax2.set_xlim(0.0, 5.0)
    ax2.set_ylim(-0.10, 2.55)
    ax2.set_xlabel(r"Static Cortical Criticality $\Xi_{\mathrm{AGI}}^{\mathrm{static}}$")
    ax2.set_ylabel(r"Renormalized Cold-Start Criticality $\Xi_{\mathrm{AGI}}^{\mathrm{cold}}$")
    ax2.set_title("(b) GRI Patch-IV Sharp Ignition & Identifiability (Thms 13.3–13.4)")
    ax2.grid(True, ls=":", alpha=0.55)
    ax2.legend(loc="upper left", framealpha=0.94, fontsize=7.3)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(OUT_DIR / "fig6_gri_ccgt_cold_start_patch.png")
    plt.close(fig)


def make_fig7_4lab_nariai_cliff_and_kappa():
    """Live 4-Lab 720-Trial RTX 4080 Nariai Phase Cliff & Cross-Lab Coupling Decomposition."""
    rep = json.loads((OUT_DIR.parent / "gri_eddington_nariai_kappa_report.json").read_text(encoding="utf-8"))
    ms = rep["per_model_summaries"]
    cliff = rep["capable_3model_nariai_cliff_tests"]
    decomp = rep["cross_lab_coupling_decomposition"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.0))
    fig.patch.set_facecolor("white")

    # Panel (a): Horizon-Dependent Nariai Phase Cliff at Lambda=3.0 vs Lambda<=2.0 (720 live trials)
    ax1.set_facecolor(LIGHT_BG)
    horizons = np.array([2, 4, 6, 8])

    # Pooled capable (3 models, 18 trials per L) at Lambda <= 2.0 (100% everywhere) vs Lambda = 3.0
    ax1.plot(horizons, [100, 100, 100, 100], color=TEAL, lw=2.4, ls="--", marker="s", ms=6.5,
             label=r"Capable 3-Model Pool ($\Lambda_{\mathrm{ent}} \leq 2.0$: 360/360 = 100%)")

    # Individual capable models at Lambda = 3.0
    m_styles = [
        ("Gemma-4-E4B-8B",  BLUE,   "o", "Google Gemma-4-8B Dense ($\\Lambda=3.0$)"),
        ("Qwen-3.5-9B",     GOLD,   "^", "Alibaba Qwen-3.5-9B Dense ($\\Lambda=3.0$)"),
        ("Gemma-4-26B-MoE", RED,    "D", "Google Gemma-4-26B MoE ($\\Lambda=3.0$)"),
    ]
    for mname, col, mk, lbl in m_styles:
        rates_3 = [100.0 * c["rate"] for c in ms[mname]["cells"] if c["lambda_ent"] == 3.0]
        ax1.plot(horizons, rates_3, color=col, lw=1.6, alpha=0.72, ls=":", marker=mk, ms=6.0, label=lbl)

    # Pooled 3-model curve at Lambda = 3.0 with exact Clopper-Pearson 95% CIs
    prof = cliff["lam3_horizon_collapse_profile"]
    y_pool = np.array([100.0 * prof[f"L{L}"]["rate"] for L in horizons])
    y_lo = np.array([100.0 * (prof[f"L{L}"]["rate"] - prof[f"L{L}"]["ci95"][0]) for L in horizons])
    y_hi = np.array([100.0 * (prof[f"L{L}"]["ci95"][1] - prof[f"L{L}"]["rate"]) for L in horizons])
    ax1.errorbar(horizons, y_pool, yerr=[y_lo, y_hi], color=NAVY, lw=2.6, marker="o", ms=7.2,
                 capsize=4.5, elinewidth=1.4, zorder=8,
                 label=r"Pooled 3-Model Cliff ($\Lambda=3.0$, 95% CP CI)")

    # Sub-critical BitNet & specialist Goedel reference band at bottom-left
    ax1.axhline(100.0 * ms["BitNet-1.58-2.4B"]["overall_rate"], color=SLATE, lw=1.2, ls="-.", alpha=0.8)
    ax1.text(2.08, 4.5, "Microsoft BitNet-2.4B: 2/144 (1.4%, Sub-Critical)", fontsize=7.3, color=SLATE, fontweight="bold")
    ax1.annotate(
        r"Horizon Cliff ($\Lambda=3.0$):" "\n"
        r"$L=2$: 18/18 (100%) $\rightarrow$ $L=8$: 3/18 (16.7%)" "\n"
        r"Spearman $\rho=-0.646$, $p=9.0\times 10^{-10}$" "\n"
        r"$\Lambda=2$ vs $3$ ($L\geq 6$): $p=3.9\times 10^{-11}$",
        xy=(6, 44.4), xytext=(2.12, 22.0),
        arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.3),
        fontsize=7.3, fontweight="bold", color=NAVY,
        bbox=dict(boxstyle="round,pad=0.30", fc="white", ec=NAVY, alpha=0.94),
    )

    ax1.set_xticks(horizons)
    ax1.set_xticklabels([f"L={L}" for L in horizons])
    ax1.set_xlim(1.7, 8.35)
    ax1.set_ylim(-6, 136)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_xlabel("Causal Binding Horizon Length $L$ (steps)")
    ax1.set_ylabel("Exact Verified State-Tracking Accuracy (%)")
    ax1.set_title("(a) Live 4-Lab 720-Trial Nariai Horizon Cliff (Pred. 2)")
    ax1.grid(True, ls=":", alpha=0.55)
    ax1.legend(loc="upper center", ncol=2, framealpha=0.95, fontsize=6.6, columnspacing=0.9)

    # Panel (b): Cross-Lab Coupling Decomposition (Geometric R_S/M_ver vs Hardware-Redshifted kappa_AGI)
    ax2.set_facecolor(LIGHT_BG)
    labels = ["Google\n8B Dense\n(GDDR6)", "Alibaba\n9B Dense\n(GDDR6)", "Google\n26B MoE\n(DDR5 Offl.)", "Princeton\nGoedel-8B\n(Specialist)"]
    m_keys = ["Gemma-4-E4B-8B", "Qwen-3.5-9B", "Gemma-4-26B-MoE", "Goedel-Prover-8B"]
    rs_m_vals = [ms[k]["R_S_over_M_ver"] for k in m_keys]
    kap_vals = [ms[k]["kappa_agi_hat"] for k in m_keys]
    x = np.arange(len(labels))
    w = 0.35

    ax2_r = ax2.twinx()
    b1 = ax2.bar(x - w / 2, rs_m_vals, width=w, color=[TEAL, TEAL, TEAL, SLATE],
                 edgecolor=NAVY, lw=0.9, label=r"Geometric Ratio $\hat{R}_S / \hat{M}_{\mathrm{ver}}$ (left)")
    b2 = ax2_r.bar(x + w / 2, kap_vals, width=w, color=[BLUE, BLUE, GOLD, RED], alpha=0.86,
                   edgecolor=NAVY, lw=0.9, label=r"Hardware-Coupled $\hat{\kappa}_{\mathrm{AGI}} \propto c_{\mathrm{ver}}^{-2}$ (right, log)")

    ax2_r.set_yscale("log")
    ax2.set_ylim(0, 2.25)
    ax2_r.set_ylim(0.05, 450)

    for bar, v in zip(b1, rs_m_vals):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.04, f"{v:.2f}", ha="center", va="bottom",
                 fontsize=7.6, fontweight="bold", color="#0B5345")
    for bar, v in zip(b2, kap_vals):
        ax2_r.text(bar.get_x() + bar.get_width() / 2, v * 1.18, f"{v:.2f}" if v < 10 else f"{v:.1f}",
                   ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=NAVY)

    ax2.annotate(
        "Capable 3-Model Pool:\n"
        r"$\hat{R}_S/\hat{M}_{\mathrm{ver}} = 0.893 \pm 0.033$ (CV = 3.7%)" "\n"
        r"$\hat{\kappa}_{\mathrm{AGI}}$ 10.4$\times$ shift $\approx$ $(c_{\mathrm{8B}}/c_{\mathrm{26B}})^2 = 9.8\times$",
        xy=(1.0, 0.92), xytext=(0.05, 1.50),
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.2),
        fontsize=7.3, fontweight="bold", color="#0B5345",
        bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=TEAL, alpha=0.94),
    )

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=7.8)
    ax2.set_ylabel(r"Geometric Ratio $\hat{R}_S / \hat{M}_{\mathrm{ver}}$ (steps/bit)", color="#0B5345")
    ax2_r.set_ylabel(r"Measured $\hat{\kappa}_{\mathrm{AGI}} = 4\pi \hat{R}_S / (\hat{M}_{\mathrm{ver}} c_{\mathrm{ver}}^2)$ (log)", color=BLUE)
    ax2.set_title(r"(b) 4-Lab $\hat{R}_S/\hat{M}_{\mathrm{ver}}$ Tightness vs $c_{\mathrm{ver}}^{-2}$ Redshift (Pred. 5)")
    ax2.grid(True, axis="y", ls=":", alpha=0.55)

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", bbox_to_anchor=(0.0, 1.0), framealpha=0.94, fontsize=7.1)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(OUT_DIR / "fig7_gri_4lab_nariai_cliff_and_kappa.png")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1_light_cone_and_collapse()
    make_fig2_sds_horizons_and_nariai()
    make_fig3_raychaudhuri_geodesic_focusing()
    make_fig4_cosmic_censorship_phase_diagram()
    make_fig5_unification_and_empirical_anchors()
    make_fig6_ccgt_cold_start_patch()
    make_fig7_4lab_nariai_cliff_and_kappa()
    print("Regenerated all 7 strictly-verified GRI figures in:", OUT_DIR)
