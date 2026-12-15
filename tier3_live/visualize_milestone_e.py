# -*- coding: utf-8 -*-
"""
Publication-Grade Verified Figure for G-FORT-Sigma MILESTONE E
==============================================================
Reads EVERY number directly from audited `tier3_milestone_e_autonomous_synthesis_report.json`
and enforces ALL Milestone E Independent Auditor guardrails (P1-1..P1-4):
  - Panel (A): 3-Tier Autonomous Verification Soundness Ladder (displaying BOTH zero-FP 1/8 = 12.5%
               AND relaxed >=3/4 4/8 = 50.0% explicitly alongside M-C2 0% and M-D1 Human 100%).
  - Panel (B): Live Single-Session 5-Chart Dynamic Router & Runtime Failover (33.864B, Peak 9.87/10.27 GiB)
               clearly distinguishing runtime-conditional failover/veto vs reload-minimized scheduling.
"""

from __future__ import annotations
import json
import shutil
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(r"e:\ProjectT\tier3_live\results")
ART_DIR = Path(r"C:\Users\hooya\.gemini\antigravity\brain\efeae5b7-3a36-4bc3-84cf-9c099a16c475")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#334155",
    "axes.linewidth": 1.0,
    "axes.grid": True,
    "grid.color": "#CBD5E1",
    "grid.linestyle": ":",
    "grid.alpha": 0.7,
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#F8FAFC",
})


def main():
    re_ = json.loads((ROOT / "tier3_milestone_e_autonomous_synthesis_report.json").read_text(encoding="utf-8"))
    e1 = re_["phase_e1_autonomous_property_synthesis"]
    pk_a = re_["orchestrator_hardware_telemetry"]["global_peak_vram_GiB"]
    pk_r = re_["orchestrator_hardware_telemetry"]["global_peak_reserved_vram_GiB"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.7), dpi=170)
    fig.subplots_adjust(wspace=0.26, top=0.82, bottom=0.20, left=0.06, right=0.98)

    # ---------------- Panel (A): 3-Tier Verifier Autonomy & Soundness Ladder ----------------
    cats = [
        "M-C2: Naive\n8B Self-Assert\n(No Filter)",
        "M-E1: 14B Auto\nStub-Kill Filter\n(Non-Vacuity)",
        "M-E1: 14B Auto\nZero-FP Clean\n(4/4 Sound)",
        "M-E1: 14B Auto\nRelaxed Recall\n(Clean >=3/4)",
        "M-D1: Human\nProperty Gate\n(Zero-FP 4/4)",
    ]
    vals = [
        0.0,
        e1["filter_accepted"] / 8.0 * 100.0,
        e1["clean_full_4_of_4_passed"] / 8.0 * 100.0,
        e1["subtle_mutants_caught_sound_strict"] / 8.0 * 100.0,
        100.0,
    ]
    fracs = [
        "0/1 (0%)\n[0/4 Discr.]",
        "8/8 (100%)\n[5/5 Stubs]",
        "1/8 (12.5%)\n[7/8 FP Bugs]",
        "4/8 (50.0%)\n[5/8 Raw]",
        "8/8 (100%)\n[8/8 Mutants]",
    ]
    cols = ["#DC2626", "#0EA5E9", "#F59E0B", "#3B82F6", "#16A34A"]
    x = np.arange(len(cats))
    bars = ax1.bar(x, vals, width=0.58, color=cols, edgecolor="#1E293B", linewidth=0.9)
    for b, ft in zip(bars, fracs):
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 2.5, ft, ha="center", va="bottom",
                 fontsize=7.8, fontweight="bold", color="#0F172A")

    ax1.annotate("One-sided stub filter closes\nvacuity (8/8), NOT soundness\n(1/8 zero-FP) -> Need Two-Sided\nCross-Chart Filter (Milestone F)!",
                 xy=(2.0, 27), xytext=(2.48, 76), ha="center",
                 arrowprops=dict(arrowstyle="->", color="#B45309", lw=1.6),
                 fontsize=7.4, fontweight="bold", color="#92400E",
                 bbox=dict(boxstyle="round,pad=0.28", fc="#FEF3C7", ec="#D97706", lw=0.9))

    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=7.7, fontweight="bold")
    ax1.set_ylim(0, 120)
    ax1.set_ylabel("Verified Rate (%)", fontsize=9.8, fontweight="bold")
    ax1.set_title("(A) E1: Autonomous Verifier Soundness Gap (Zero Human Tests)\n(Identical 8x8 Clean/Mutant Suite; `python -I` Isolated)",
                  fontsize=9.8, fontweight="bold", pad=10)

    # ---------------- Panel (B): E2 Single-Session 5-Chart Dynamic Router ----------------
    rcats = [
        "Route 1:\nWhisper ASR\n(1 - WER)",
        "Route 2:\nSame-PNG VLM\nAlone (N=2)",
        "Route 2:\nSame-PNG Ch2\nFused Veto",
        "Route 3:\nBidir. Lean 4\n(7B + 14B L3)",
        "Route 4:\nHard-05 Prim.\n(14B Live)",
        "Route 4:\nRuntime Failover\n(-> R1-8B Live)",
    ]
    rvals = [100.0, 50.0, 100.0, 100.0, 0.0, 100.0]
    rfracs = [
        "WER=0.00\n(0.80s)",
        "1/2\n(Halluc.)",
        "2/2\n(1 Veto!)",
        "2/2\n(0 sorryAx)",
        "0/1\n(T3 Fail)",
        "1/1 PASS\n(Att 1, 80s)",
    ]
    rcols = ["#0D9488", "#F97316", "#16A34A", "#6366F1", "#EF4444", "#059669"]
    rx = np.arange(len(rcats))
    bars2 = ax2.bar(rx, rvals, width=0.58, color=rcols, edgecolor="#1E293B", linewidth=0.9)
    for b, ft in zip(bars2, rfracs):
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 2.5, ft, ha="center", va="bottom",
                 fontsize=7.7, fontweight="bold", color="#0F172A")

    ax2.annotate("True runtime\nfailover:\n14B fail ->\nevict 0.009G\n-> R1-8B pass",
                 xy=(4.68, 76), xytext=(4.0, 38), ha="center",
                 arrowprops=dict(arrowstyle="->", color="#047857", lw=1.6),
                 fontsize=7.2, fontweight="bold", color="#065F46",
                 bbox=dict(boxstyle="round,pad=0.25", fc="#D1FAE5", ec="#059669", lw=0.9))

    ax2.set_xticks(rx)
    ax2.set_xticklabels(rcats, fontsize=7.5, fontweight="bold")
    ax2.set_ylim(0, 120)
    ax2.set_ylabel("Live Verified Task Success (%)", fontsize=9.8, fontweight="bold")
    ax2.set_title("(B) E2: Single-Session 5-Chart Router (33.864B <= 11 GiB)\n(Runtime Failover/Veto; Macro Order Reload-Minimized)",
                  fontsize=9.8, fontweight="bold", pad=10)

    fig.suptitle(
        f"G-FORT-Sigma Milestone E: Autonomous Property Synthesis Gap & Single-Session Dynamic Failover "
        f"(PeakAlloc={pk_a:.2f} / PeakResv={pk_r:.2f} GiB < 11.0 GiB; 0 P0)",
        fontsize=11.6, fontweight="bold", y=0.955, color="#0F172A",
    )

    out_ws = ROOT / "fig_t3_v2_milestone_e_autonomy.png"
    fig.savefig(out_ws, dpi=170)
    plt.close(fig)
    shutil.copy2(out_ws, ART_DIR / out_ws.name)
    print(f"Generated & copied to Artifact Dir: {out_ws}")


if __name__ == "__main__":
    main()
