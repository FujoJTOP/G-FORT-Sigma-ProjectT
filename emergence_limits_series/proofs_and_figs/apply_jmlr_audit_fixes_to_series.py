"""
Applies all JMLR-grade audit corrections cleanly across all 6 existing series manuscripts
(Papers I-V + Master Monograph) while preserving LaTeX macros, colors, and math operators.
"""
import os
import re

ROOT = r"E:\ProjectT\emergence_limits_series"
FILES = [
    os.path.join(ROOT, "papers", "Paper1_Emergence_Regimes_and_AGI_Birth_Window.tex"),
    os.path.join(ROOT, "papers", "Paper2_Why_Cloud_LLMs_Cannot_Reach_AGI.tex"),
    os.path.join(ROOT, "papers", "Paper3_AGI_Existence_Theorem.tex"),
    os.path.join(ROOT, "papers", "Paper4_ASI_Existence_and_Impossibility_Theorems.tex"),
    os.path.join(ROOT, "papers", "Paper5_GFORT_Sigma_Empirical_Anchoring.tex"),
    os.path.join(ROOT, "monograph", "The_Limits_of_Emergence_Monograph.tex"),
]

AI_AND_ARCHIVE_BLOCK = (
    "\n\\noindent\\textbf{Open-Source Archive \\& AI-Assisted Collaboration Disclosure.} "
    "All eight zero-import Lean~4.36.0 Core modules (6,520~LOC, 213 declarations, 95 audited theorems, "
    "\\texttt{0 sorryAx}), SymPy~1.14.0 proofs, small-sample $\\mathrm{AIC}_c$/LOOCV scaling scripts, "
    "live cloud RTT Monte Carlo code and Milestone~A--I logs are openly available on GitHub "
    "(\\url{https://github.com/FujoJTOP/G-FORT-Sigma-ProjectT}) and permanently archived on Zenodo "
    "(\\url{https://doi.org/10.5281/zenodo.25253463}). "
    "During the preparation of this work, the author collaborated with \\textbf{Gemini~4Neon (High/XHigh)} "
    "to assist with Lean~4.36.0 formalization drafting, Python/SymPy scripting, statistical analysis and "
    "English manuscript editing; the human author (Yuxuan Jiang) holds sole authorship and full scientific "
    "accountability, and all theorems and empirical logs were independently machine-verified.\n"
)

def strip_prose_exclamations(txt: str) -> str:
    # Replace prose exclamation marks (NOT \! math thinspace, NOT Color!num, NOT inside lstlisting code like != or !()
    out_lines = []
    in_lst = False
    for line in txt.splitlines(keepends=True):
        if "\\begin{lstlisting}" in line:
            in_lst = True
        elif "\\end{lstlisting}" in line:
            in_lst = False
        if not in_lst and not line.lstrip().startswith("%"):
            # Replace ! followed by whitespace, }, ), ], ", ', comma, or end-of-line, preceded by word/digit/math/brace (not \ and not color!digit)
            line = re.sub(r"(?<!\\)!(?=[\s\}\]\"\'\,\)\.\n]|$)", ".", line)
            line = line.replace("..", ".")
        out_lines.append(line)
    return "".join(out_lines)

for path in FILES:
    txt = open(path, encoding="utf-8").read()

    # 1. Strip prose exclamation marks
    txt = strip_prose_exclamations(txt)

    # 2. Update stale Milestones A--H -> Milestones A--I (and 8-module Lean totals 93/208/6,365 -> 95/213/6,520)
    txt = re.sub(r"Milestones?\s+A--H", "Milestones A--I", txt)
    txt = txt.replace("GRAND\\_AGI\\_THEOREM.lean} (21 audited theorems)", "GRAND\\_AGI\\_THEOREM.lean} (18 audited theorems)")
    txt = txt.replace("GRAND_AGI_THEOREM.lean` (21 audited theorems)", "GRAND_AGI_THEOREM.lean` (18 audited theorems)")
    txt = txt.replace("93 \\texttt{\\#print axioms}-audited", "95 \\texttt{\\#print axioms}-audited")
    txt = txt.replace("93 audited / 208", "95 audited / 213")
    txt = txt.replace("93 audited top-level", "95 audited top-level")
    txt = txt.replace("208 \\texttt{theorem} declarations, 6,365", "213 \\texttt{theorem} declarations, 6,520")
    txt = txt.replace("208 total \\texttt{theorem} declarations across 8 zero-import modules, 6,365", "213 total \\texttt{theorem} declarations across 8 zero-import modules, 6,520")
    txt = txt.replace("208 declarations, 6,365", "213 declarations, 6,520")
    txt = txt.replace("6,365~LOC", "6,520~LOC")
    txt = txt.replace("6,365 LOC", "6,520 LOC")
    txt = txt.replace("& 8 & 32 & 689 &", "& 10 & 37 & 844 &")
    txt = txt.replace("& \\textbf{93} & \\textbf{208} & \\textbf{6,365} &", "& \\textbf{95} & \\textbf{213} & \\textbf{6,520} &")

    # 3. Replace fragile extrapolated 81.25x R1 ratio with honest in-range ratio + saturation note
    txt = txt.replace(
        "\\textbf{$81.25\\times$} from MATH-500 $0.032$\\,B to LiveCodeBench $2.60$\\,B in DeepSeek-R1",
        "\\textbf{$2.65\\times$} (95\\% CI $[1.85, 3.92]$) in-range from GPQA-Diamond $0.98$\\,B to LiveCodeBench $2.60$\\,B in DeepSeek-R1 (with MATH-500 already saturated at $83.9\\%$ at $1.5$\\,B, leaving $\\hat{N}_c = 0.032$\\,B left-censored)"
    )
    txt = txt.replace("$81.25\\times$ $N_c$ vs.\\ MATH-500", "$2.65\\times$ $N_c$ vs.\\ GPQA (in-range)")

    # 4. Strip local Windows path in Monograph
    txt = txt.replace(
        "\\noindent\\textbf{Deterministic Archive Paths (\\texttt{e:/ProjectT/}):}",
        "\\noindent\\textbf{Public Open-Source Archive Paths (GitHub \\url{https://github.com/FujoJTOP/G-FORT-Sigma-ProjectT} \\& Zenodo \\url{https://doi.org/10.5281/zenodo.25253463}):}"
    )

    # 5. Add Gemini 4Neon (High/XHigh) + GitHub + Zenodo disclosure block if not present
    if "Gemini~4Neon" not in txt and "Gemini 4Neon" not in txt:
        anchor = "% ==================== REFERENCES ===================="
        anchor2 = "% ==================== UNIFIED BIBLIOGRAPHY ===================="
        if anchor in txt:
            txt = txt.replace(anchor, AI_AND_ARCHIVE_BLOCK + "\n" + anchor, 1)
        elif anchor2 in txt:
            txt = txt.replace(anchor2, AI_AND_ARCHIVE_BLOCK + "\n" + anchor2, 1)

    with open(path, "w", encoding="utf-8") as f:
        f.write(txt)
    print("UPDATED:", os.path.basename(path))
