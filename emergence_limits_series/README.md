# *The Limits of Emergence* — Complete Monograph, Five-Paper Series & Machine-Verified Formal Archive

**Author:** Yuxuan Jiang (ProjectT Autonomous Systems Laboratory)  
**Machine-Verified Formal Base:** 8 zero-import pure Lean 4.36.0 Core modules (6,365 LOC, 208 `theorem` declarations, 93 `#print axioms`-audited top-level theorems, `0 sorryAx`, `0` custom axioms) + 20 SymPy 1.14.0 analytical proof suites + 70+ entry BibTeX database + audited RTX 4080 empirical anchor (Milestones A–I including Milestone I Cold Blind OOD, 0 P0 defects).

---

## 1. Compiled Manuscripts (English LaTeX + PDF, Full BibTeX)

| Document | File | Scope |
|---|---|---|
| **Master Monograph** | `monograph/The_Limits_of_Emergence_Monograph.pdf` | Unified 7-chapter scholarly treatise + 2 formal/reproducibility appendices + full proofs + sensitivity & hostile referee rebuttals + BibTeX |
| **Paper I of V** | `papers/Paper1_Emergence_Regimes_and_AGI_Birth_Window.pdf` | Capacity floors, Compositional Horizon Percolation, public 0.5B–671B scaling fits (`Qwen2.5`, `Llama 3.1`, `DeepSeek-R1/V3`), & AGI Birth Window (`150B–500B` catalog / `20B–60B` active) |
| **Paper II of V** | `papers/Paper2_Why_Cloud_LLMs_Cannot_Reach_AGI.pdf` | Six structural mathematical obstructions (`O1–O6`), live HTTPS TCP/TLS RTT + 10,000-trial embodied CBF Monte Carlo, 570-vote correlation audit (`rho_buggy = -0.0157`) |
| **Paper III of V** | `papers/Paper3_AGI_Existence_Theorem.pdf` | Seven AGI axioms, Structural Necessity Dichotomy (`AE5`), Constructive Existence Theorem (`AE4`, zero `Classical.choice`), & CODATA physical feasibility |
| **Paper IV of V** | `papers/Paper4_ASI_Existence_and_Impossibility_Theorems.pdf` | Grand ASI Dichotomy: Type-I Bounded Physical ASI exists (`ASI-E1–E2`) vs. Type-II Omniscient / Singularity ASI impossible (`ASI-I1–I7` + quantitative Kolmogorov counting + Light-Cone $O(t^4)$ + Lyapunov) |
| **Paper V of V** | `papers/Paper5_GFORT_Sigma_Empirical_Anchoring.pdf` | Audited 41.474B 6-chart RTX 4080 local prototype ($\le 11.0$ GiB VRAM), Milestones A–H, exact Clopper–Pearson 95% CIs & Fisher tests, and falsification gates (Milestones I–K) |

---

## 2. One-Command Verification & Reproduction

### A. Verify All 8 Pure Lean 4.36.0 Core Modules (`0 sorryAx`)
```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File E:\ProjectT\emergence_limits_series\lean_project\verify_all_lean.ps1
```
Verifies all 8 zero-import modules (`GFORT.lean`, `OW_GFORT.lean`, `OW_CAPACITY_BOUND.lean`, `GRAND_AGI_THEOREM.lean`, `CLOUD_LLM_OBSTRUCTIONS.lean`, `AGI_EXISTENCE_THEOREM.lean`, `ASI_DICHOTOMY_THEOREM.lean`, `EMERGENCE_DEEP_THEOREMS.lean`) and writes the audited output to `logs/verify_all_8_modules.log`.

### B. Re-Run All SymPy Symbolic Proofs, Sensitivity Tables, Public Scaling Fits & Live Cloud CBF Monte Carlo (100% CPU)
```powershell
E:\ProjectT\.venv\Scripts\python.exe E:\ProjectT\emergence_limits_series\proofs_and_figs\verify_all_series_theorems.py
E:\ProjectT\.venv\Scripts\python.exe E:\ProjectT\emergence_limits_series\proofs_and_figs\generate_monograph_extras.py
E:\ProjectT\.venv\Scripts\python.exe E:\ProjectT\emergence_limits_series\proofs_and_figs\run_top_journal_empirical_upgrades.py
```

---

## 3. Directory Map

- `monograph/` — Unified monograph `.tex` & `.pdf`
- `papers/` — Five standalone two-column papers (`Paper1`–`Paper5`)
- `bibliography/emergence_limits.bib` — Complete BibTeX bibliography
- `lean_proofs/` — Four new series Lean 4.36.0 Core modules (`CLOUD_LLM_OBSTRUCTIONS.lean`, `AGI_EXISTENCE_THEOREM.lean`, `ASI_DICHOTOMY_THEOREM.lean`, `EMERGENCE_DEEP_THEOREMS.lean`)
- `lean_project/` — Reproducible Lake 4.36.0 manifest (`lakefile.toml`, `lean-toolchain`, `verify_all_lean.ps1`)
- `proofs_and_figs/` — SymPy/statistical/MC scripts, JSON certificates, and 300-DPI figures (`figs/`)
- `logs/` — Persisted Lean 4.36.0 verification logs
