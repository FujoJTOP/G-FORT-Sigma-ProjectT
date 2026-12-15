# -*- coding: utf-8 -*-
"""
G-FORT-Sigma MILESTONE I: Brand-New Cold Out-of-Distribution 8-Task Scientific Benchmark
(`EVOLUTION_OOD_M_I`) + Disjoint Wake L3 Primitives (`WAKE_OOD_M_I`)
=========================================================================================
Strictly zero overlap with Milestones A-H (`EVOLUTION_HELDOUT_V2`, `Hard-8`, `OPEN_PHYSICS`):
  - 8 brand-new algorithmic/scientific domains:
      1. ood_01_rref_mod_p          : Exact Reduced Row Echelon Form & rank over F_p
      2. ood_02_convex_hull_metrics : 2D Convex Hull (area, perimeter) via Monotone Chain
      3. ood_03_poly_mul_eval       : Exact polynomial multiplication & Horner evaluation
      4. ood_04_bellman_ford_neg    : Shortest path with negative-cycle detection
      5. ood_05_kepler_verlet       : Symplectic Velocity-Verlet 2D Kepler orbit integrator
      6. ood_06_edit_distance_ops   : Exact Levenshtein edit distance + (ins, del, sub) ops
      7. ood_07_qr_least_squares    : Householder/MGS QR full-column-rank least squares
      8. ood_08_knapsack_01         : Exact 0/1 Knapsack optimal value & selected indices
  - Hidden oracle tests, clean references, and subtle mutants are strictly isolated for
    blind post-hoc evaluation ONLY (NEVER exposed to the autonomous verifier during synthesis/filtering!).
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Tuple
import math
import sys
from pathlib import Path

ROOT = Path(r"e:\ProjectT")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lart.pev_sandbox import verify_python_solution


@dataclass
class OODTask:
    task_id: str
    domain: str
    fn_name: str
    prompt: str
    hidden_tests: List[str]

    @property
    def test_harness(self) -> str:
        return "\n".join(self.hidden_tests) + "\n"


WAKE_OOD_M_I: List[Dict[str, str]] = [
    {
        "skill_id": "wake_i_01_mod_inv",
        "domain": "finite_field_linear_algebra",
        "description": "Compute modular multiplicative inverse a^(-1) mod p for prime p using Fermat/Extended Euclid, plus modular row elimination helper over F_p.",
        "code": (
            "def mod_inv_prime(a: int, p: int) -> int:\n"
            "    a %= p\n"
            "    if a == 0:\n"
            "        raise ZeroDivisionError('Zero has no modular inverse')\n"
            "    return pow(a, p - 2, p)\n"
        ),
    },
    {
        "skill_id": "wake_i_02_cross2d",
        "domain": "computational_geometry",
        "description": "Compute 2D orientation cross product (a-o) x (b-o) and Euclidean distance between 2D points for convex hull monotone chain.",
        "code": (
            "import math\n"
            "def cross2d(o: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:\n"
            "    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])\n\n"
            "def dist2d(a: tuple[float, float], b: tuple[float, float]) -> float:\n"
            "    return math.hypot(a[0] - b[0], a[1] - b[1])\n"
        ),
    },
    {
        "skill_id": "wake_i_03_vec_ops",
        "domain": "numerical_linear_algebra",
        "description": "Compute Euclidean vector dot product, L2 norm, and upper-triangular back-substitution for QR least-squares linear solvers.",
        "code": (
            "import math\n"
            "def vec_dot(u: list[float], v: list[float]) -> float:\n"
            "    return sum(a * b for a, b in zip(u, v))\n\n"
            "def back_substitute(R: list[list[float]], y: list[float]) -> list[float]:\n"
            "    n = len(y)\n"
            "    x = [0.0] * n\n"
            "    for i in range(n - 1, -1, -1):\n"
            "        s = y[i] - sum(R[i][j] * x[j] for j in range(i + 1, n))\n"
            "        x[i] = s / R[i][i]\n"
            "    return x\n"
        ),
    },
    {
        "skill_id": "wake_i_04_dp_table_ops",
        "domain": "dynamic_programming",
        "description": "Compute exact bottom-up 2D dynamic programming table allocation and deterministic optimal path backtracking for sequence alignment or knapsack.",
        "code": (
            "def make_dp_grid(rows: int, cols: int, init: int = 0) -> list[list[int]]:\n"
            "    return [[init] * cols for _ in range(rows)]\n"
        ),
    },
]


EVOLUTION_OOD_M_I: List[OODTask] = [
    OODTask(
        task_id="ood_01_rref_mod_p",
        domain="finite_field_linear_algebra",
        fn_name="rref_mod_p",
        prompt=(
            "Write a Python function `rref_mod_p(matrix: list[list[int]], p: int) -> tuple[list[list[int]], int]` "
            "that computes the exact Reduced Row Echelon Form (RREF) of an m x n integer matrix over the prime field F_p "
            "(all entries normalized to `[0, p - 1]`) and returns `(rref_matrix, rank)`. "
            "Do NOT mutate the input matrix. Handle zero pivot entries via row swapping, singular/rank-deficient matrices, "
            "and rectangular matrices (m != n). Use pure Python integers (no numpy/sympy)."
        ),
        hidden_tests=[
            "M = [[0, 1, 2], [1, 2, 1], [2, 0, 1]]\nR, rk = rref_mod_p(M, 5)\nassert M == [[0, 1, 2], [1, 2, 1], [2, 0, 1]]\nassert rk == 3 and R == [[1, 0, 0], [0, 1, 0], [0, 0, 1]]",
            "M = [[1, 2, 3, 4], [2, 4, 6, 8], [0, 1, 2, 3]]\nR, rk = rref_mod_p(M, 7)\nassert rk == 2 and R == [[1, 0, 6, 5], [0, 1, 2, 3], [0, 0, 0, 0]]",
            "M = [[0, 0, 0], [0, 0, 0]]\nR, rk = rref_mod_p(M, 11)\nassert rk == 0 and R == [[0, 0, 0], [0, 0, 0]]",
            "M = [[0, 0, 3, 6], [0, 2, 4, 1]]\nR, rk = rref_mod_p(M, 7)\nassert rk == 2 and R == [[0, 1, 0, 0], [0, 0, 1, 2]]",
        ],
    ),
    OODTask(
        task_id="ood_02_convex_hull_metrics",
        domain="computational_geometry",
        fn_name="convex_hull_metrics",
        prompt=(
            "Write a Python function `convex_hull_metrics(points: list[tuple[float, float]]) -> tuple[float, float]` "
            "that computes the exact 2D convex hull of a list of `(x, y)` points (using Monotone Chain / Andrew's algorithm) "
            "and returns `(area, perimeter)` as floats. "
            "Handle duplicate points, interior points, collinear points (area = 0.0, perimeter = 2 * segment_length for >=2 distinct collinear points), "
            "and fewer than 2 distinct points `(0.0, 0.0)`. Use only Python stdlib (`math`)."
        ),
        hidden_tests=[
            "import math\na, per = convex_hull_metrics([(0, 0), (4, 0), (0, 3), (1, 1), (1, 0.5)])\nassert abs(a - 6.0) < 1e-7 and abs(per - 12.0) < 1e-7",
            "import math\na, per = convex_hull_metrics([(0, 1), (1, 0), (0, -1), (-1, 0), (0, 0), (0.2, 0.2)])\nassert abs(a - 2.0) < 1e-7 and abs(per - 4 * math.sqrt(2)) < 1e-7",
            "a, per = convex_hull_metrics([(1, 1), (3, 1), (5, 1), (3, 1)])\nassert abs(a - 0.0) < 1e-9 and abs(per - 8.0) < 1e-7",
            "a, per = convex_hull_metrics([(2.5, -1.0), (2.5, -1.0)])\nassert abs(a) < 1e-9 and abs(per) < 1e-9",
        ],
    ),
    OODTask(
        task_id="ood_03_poly_mul_eval",
        domain="symbolic_algebra",
        fn_name="poly_mul_eval",
        prompt=(
            "Write a Python function `poly_mul_eval(a: list[float], b: list[float], x: float) -> tuple[list[float], float]` "
            "where `a = [a_0, a_1, ...]` and `b = [b_0, b_1, ...]` represent polynomials in ascending degree order "
            "(P(x) = sum_i a_i x^i). Return `(c, val)` where `c` is the exact product polynomial `P(x) * Q(x)` in ascending order "
            "with trailing near-zero coefficients (`abs(coef) <= 1e-12`) stripped (keeping `[0.0]` for the zero polynomial), "
            "and `val` is `(P * Q)(x)` evaluated accurately. Use only Python stdlib (`math`)."
        ),
        hidden_tests=[
            "c, v = poly_mul_eval([1.0, 2.0, 1.0], [-1.0, 3.0], 2.5)\nassert len(c) == 4 and all(abs(x - y) < 1e-9 for x, y in zip(c, [-1.0, 1.0, 5.0, 3.0]))\nassert abs(v - ((1 + 5 + 6.25) * (-1 + 7.5))) < 1e-8",
            "c, v = poly_mul_eval([1.0, -1.0], [1.0, 1.0, 1.0], 3.0)\nassert len(c) == 4 and all(abs(x - y) < 1e-9 for x, y in zip(c, [1.0, 0.0, 0.0, -1.0])) and abs(v - (-26.0)) < 1e-8",
            "c, v = poly_mul_eval([0.0, 0.0], [5.0, -2.0, 1.0], 7.0)\nassert c == [0.0] and abs(v) < 1e-12",
            "c, v = poly_mul_eval([2.0, -3.0, 4.0], [1.5, 0.5, -2.0], -1.5)\nexp_v = (2.0 - 3.0*(-1.5) + 4.0*2.25) * (1.5 + 0.5*(-1.5) - 2.0*2.25)\nassert len(c) == 5 and abs(v - exp_v) < 1e-8",
        ],
    ),
    OODTask(
        task_id="ood_04_bellman_ford_neg",
        domain="graph_algorithms",
        fn_name="shortest_path_neg",
        prompt=(
            "Write a Python function `shortest_path_neg(n: int, edges: list[tuple[int, int, float]], src: int, dst: int) -> tuple[bool, float | None]` "
            "implementing exact Bellman-Ford shortest path on a directed graph with `n` nodes `0..n-1` and weighted edges `(u, v, w)` "
            "(weights may be negative). Return:\n"
            "  - `(True, None)` if there is a negative-weight cycle reachable from `src` that can also reach `dst`;\n"
            "  - `(False, None)` if `dst` is unreachable from `src`;\n"
            "  - `(False, dist)` otherwise, where `dist` is the exact minimum path cost from `src` to `dst`.\n"
            "Note: an isolated negative cycle that CANNOT reach `dst` (or is unreachable from `src`) must NOT report `(True, None)`! "
            "Use only Python stdlib."
        ),
        hidden_tests=[
            "neg, d = shortest_path_neg(4, [(0, 1, 5.0), (0, 2, 10.0), (2, 1, -8.0), (1, 3, 2.0)], 0, 3)\nassert neg is False and abs(d - 4.0) < 1e-9",
            "neg, d = shortest_path_neg(4, [(0, 1, 1.0), (1, 2, -3.0), (2, 1, 1.0), (2, 3, 2.0)], 0, 3)\nassert neg is True and d is None",
            "neg, d = shortest_path_neg(5, [(0, 1, 2.0), (1, 2, 3.0), (0, 3, 1.0), (3, 4, -5.0), (4, 3, 1.0)], 0, 2)\nassert neg is False and abs(d - 5.0) < 1e-9",
            "neg, d = shortest_path_neg(3, [(0, 1, -2.0)], 0, 2)\nassert neg is False and d is None",
        ],
    ),
    OODTask(
        task_id="ood_05_kepler_verlet",
        domain="symplectic_mechanics",
        fn_name="integrate_kepler",
        prompt=(
            "Write a Python function `integrate_kepler(r0: tuple[float, float], v0: tuple[float, float], dt: float, steps: int, mu: float = 1.0) -> tuple[float, float, float, float]` "
            "that integrates the 2D gravitational Kepler two-body problem `d2r/dt2 = -mu * r / |r|^3` for `steps` fixed steps of size `dt` "
            "using a symplectic 2nd-order Velocity-Verlet (or 4th-order RK4/Yoshida) integrator, returning final `(x, y, vx, vy)`. "
            "Must preserve orbital energy `E = 0.5*(vx^2+vy^2) - mu/sqrt(x^2+y^2)` and angular momentum `L = x*vy - y*vx` to high accuracy "
            "and be time-reversible (integrating forward `steps` with `+dt` then backward `steps` with `-dt` recovers `(r0, v0)`). "
            "Use only Python stdlib (`math`)."
        ),
        hidden_tests=[
            "import math\nx, y, vx, vy = integrate_kepler((1.0, 0.0), (0.0, 1.0), 0.01, 628, 1.0)\nE0 = 0.5 - 1.0\nE1 = 0.5*(vx*vx + vy*vy) - 1.0/math.hypot(x, y)\nL1 = x*vy - y*vx\nassert abs(E1 - E0) < 1e-5 and abs(L1 - 1.0) < 1e-5",
            "import math\nx, y, vx, vy = integrate_kepler((1.0, 0.0), (0.0, 0.75), 0.005, 400, 1.0)\nE0 = 0.5*0.75*0.75 - 1.0\nE1 = 0.5*(vx*vx + vy*vy) - 1.0/math.hypot(x, y)\nL1 = x*vy - y*vx\nassert abs(E1 - E0) < 1e-4 and abs(L1 - 0.75) < 1e-5",
            "x1, y1, vx1, vy1 = integrate_kepler((1.2, 0.3), (-0.2, 0.85), 0.01, 200, 1.0)\nx2, y2, vx2, vy2 = integrate_kepler((x1, y1), (vx1, vy1), -0.01, 200, 1.0)\nassert abs(x2 - 1.2) < 1e-5 and abs(y2 - 0.3) < 1e-5 and abs(vx2 + 0.2) < 1e-5 and abs(vy2 - 0.85) < 1e-5",
        ],
    ),
    OODTask(
        task_id="ood_06_edit_distance_ops",
        domain="sequence_dynamic_programming",
        fn_name="edit_distance_ops",
        prompt=(
            "Write a Python function `edit_distance_ops(s1: str, s2: str) -> tuple[int, int, int, int]` "
            "computing the exact minimum Levenshtein edit distance (unit cost 1 for each insertion, deletion, or substitution) "
            "to transform `s1` into `s2`, and returning `(dist, n_insertions, n_deletions, n_substitutions)` corresponding to an optimal edit script. "
            "Always satisfies `dist == n_insertions + n_deletions + n_substitutions` and `len(s1) + n_insertions - n_deletions == len(s2)`. "
            "Handle empty strings and identical strings cleanly. Use only Python stdlib."
        ),
        hidden_tests=[
            "d, ins, dl, sub = edit_distance_ops('kitten', 'sitting')\nassert d == 3 and d == ins + dl + sub and 6 + ins - dl == 7",
            "d, ins, dl, sub = edit_distance_ops('abcdef', 'bcdef')\nassert (d, ins, dl, sub) == (1, 0, 1, 0)",
            "d, ins, dl, sub = edit_distance_ops('', 'hello')\nassert (d, ins, dl, sub) == (5, 5, 0, 0)",
            "d, ins, dl, sub = edit_distance_ops('intention', 'execution')\nassert d == 5 and d == ins + dl + sub and 9 + ins - dl == 9",
        ],
    ),
    OODTask(
        task_id="ood_07_qr_least_squares",
        domain="numerical_linear_algebra",
        fn_name="qr_least_squares",
        prompt=(
            "Write a Python function `qr_least_squares(A: list[list[float]], b: list[float]) -> tuple[list[float], float]` "
            "that solves the full-column-rank linear least-squares problem `min_x ||A x - b||_2` for an m x n matrix `A` (`m >= n`) "
            "and target vector `b` of length `m` via Modified Gram-Schmidt or Householder QR factorization plus back-substitution. "
            "Return `(x, residual_norm)` where `x` has length `n` and `residual_norm = ||A x - b||_2`. "
            "Do NOT mutate `A` or `b`. Use only Python stdlib (`math`, NO numpy)."
        ),
        hidden_tests=[
            "A = [[1.0, 1.0], [1.0, 2.0], [1.0, 3.0]]\nb = [2.0, 3.0, 4.0]\nx, res = qr_least_squares(A, b)\nassert abs(x[0] - 1.0) < 1e-7 and abs(x[1] - 1.0) < 1e-7 and res < 1e-7",
            "import math\nA = [[1.0, 0.0], [1.0, 1.0], [1.0, 2.0], [1.0, 3.0]]\nb = [1.0, 2.0, 2.0, 4.0]\nx, res = qr_least_squares(A, b)\nassert abs(x[0] - 0.9) < 1e-6 and abs(x[1] - 0.9) < 1e-6 and abs(res - math.sqrt(0.7)) < 1e-6",
            "A = [[2.0, 1.0, -1.0], [-3.0, -1.0, 2.0], [-2.0, 1.0, 2.0]]\nb = [8.0, -11.0, -3.0]\nx, res = qr_least_squares(A, b)\nassert abs(x[0] - 2.0) < 1e-7 and abs(x[1] - 3.0) < 1e-7 and abs(x[2] + 1.0) < 1e-7 and res < 1e-7",
        ],
    ),
    OODTask(
        task_id="ood_08_knapsack_01",
        domain="combinatorial_optimization",
        fn_name="knapsack_01",
        prompt=(
            "Write a Python function `knapsack_01(weights: list[int], values: list[int], capacity: int) -> tuple[int, list[int]]` "
            "solving the exact 0/1 Knapsack problem via dynamic programming: each item `i` can be chosen at most once, "
            "sum of chosen weights must be `<= capacity`, maximizing total value. "
            "Return `(max_value, selected_indices)` where `selected_indices` is a strictly increasing sorted list of 0-based item indices "
            "whose weights sum to `<= capacity` and whose values sum to `max_value`. "
            "Handle `capacity == 0` or empty lists returning `(0, [])`. Use only Python stdlib."
        ),
        hidden_tests=[
            "val, idx = knapsack_01([6, 5, 5], [60, 50, 50], 10)\nassert val == 100 and idx == [1, 2]",
            "val, idx = knapsack_01([2, 3, 4, 5], [3, 4, 5, 6], 5)\nassert val == 7 and idx == [0, 1]",
            "val, idx = knapsack_01([10, 20, 30], [60, 100, 120], 50)\nassert val == 220 and idx == [1, 2]",
            "val, idx = knapsack_01([4, 5], [10, 20], 3)\nassert val == 0 and idx == []",
        ],
    ),
]


def get_ood_clean_and_mutant_bank() -> Tuple[Dict[str, str], Dict[str, str]]:
    """
    Blind post-hoc evaluation bank ONLY (NEVER passed into autonomous verifier synthesis/filtering!):
      - clean_refs: exact verified implementations passing 100% of hidden tests
      - subtle_mutants: syntactically valid, plausible defective implementations that FAIL hidden tests
    """
    clean_refs: Dict[str, str] = {
        "ood_01_rref_mod_p": (
            "def rref_mod_p(matrix: list[list[int]], p: int) -> tuple[list[list[int]], int]:\n"
            "    if not matrix:\n"
            "        return ([], 0)\n"
            "    m, n = len(matrix), len(matrix[0])\n"
            "    A = [[x % p for x in row] for row in matrix]\n"
            "    r = 0\n"
            "    for c in range(n):\n"
            "        if r >= m:\n"
            "            break\n"
            "        piv = -1\n"
            "        for i in range(r, m):\n"
            "            if A[i][c] % p != 0:\n"
            "                piv = i\n"
            "                break\n"
            "        if piv == -1:\n"
            "            continue\n"
            "        A[r], A[piv] = A[piv], A[r]\n"
            "        inv = pow(A[r][c], p - 2, p)\n"
            "        A[r] = [(val * inv) % p for val in A[r]]\n"
            "        for i in range(m):\n"
            "            if i != r and A[i][c] != 0:\n"
            "                factor = A[i][c]\n"
            "                A[i] = [(A[i][j] - factor * A[r][j]) % p for j in range(n)]\n"
            "        r += 1\n"
            "    return (A, r)\n"
        ),
        "ood_02_convex_hull_metrics": (
            "import math\n"
            "def convex_hull_metrics(points: list[tuple[float, float]]) -> tuple[float, float]:\n"
            "    pts = sorted(set((float(x), float(y)) for x, y in points))\n"
            "    if len(pts) < 2:\n"
            "        return (0.0, 0.0)\n"
            "    def cross(o, a, b):\n"
            "        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])\n"
            "    lower = []\n"
            "    for p in pts:\n"
            "        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0.0:\n"
            "            lower.pop()\n"
            "        lower.append(p)\n"
            "    upper = []\n"
            "    for p in reversed(pts):\n"
            "        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0.0:\n"
            "            upper.pop()\n"
            "        upper.append(p)\n"
            "    hull = lower[:-1] + upper[:-1]\n"
            "    k = len(hull)\n"
            "    if k < 2:\n"
            "        return (0.0, 0.0)\n"
            "    per = 0.0\n"
            "    area2 = 0.0\n"
            "    for i in range(k):\n"
            "        p1, p2 = hull[i], hull[(i + 1) % k]\n"
            "        per += math.hypot(p2[0] - p1[0], p2[1] - p1[1])\n"
            "        area2 += p1[0] * p2[1] - p2[0] * p1[1]\n"
            "    return (0.5 * abs(area2), per)\n"
        ),
        "ood_03_poly_mul_eval": (
            "def poly_mul_eval(a: list[float], b: list[float], x: float) -> tuple[list[float], float]:\n"
            "    if not a or not b:\n"
            "        return ([0.0], 0.0)\n"
            "    c = [0.0] * (len(a) + len(b) - 1)\n"
            "    for i, ai in enumerate(a):\n"
            "        for j, bj in enumerate(b):\n"
            "            c[i + j] += float(ai) * float(bj)\n"
            "    while len(c) > 1 and abs(c[-1]) <= 1e-12:\n"
            "        c.pop()\n"
            "    if len(c) == 1 and abs(c[0]) <= 1e-12:\n"
            "        c = [0.0]\n"
            "    val = 0.0\n"
            "    for coef in reversed(c):\n"
            "        val = val * x + coef\n"
            "    return (c, val)\n"
        ),
        "ood_04_bellman_ford_neg": (
            "def shortest_path_neg(n: int, edges: list[tuple[int, int, float]], src: int, dst: int) -> tuple[bool, float | None]:\n"
            "    INF = float('inf')\n"
            "    dist = [INF] * n\n"
            "    dist[src] = 0.0\n"
            "    for _ in range(n - 1):\n"
            "        updated = False\n"
            "        for u, v, w in edges:\n"
            "            if dist[u] < INF and dist[u] + w < dist[v]:\n"
            "                dist[v] = dist[u] + w\n"
            "                updated = True\n"
            "        if not updated:\n"
            "            break\n"
            "    adj = [[] for _ in range(n)]\n"
            "    for u, v, _ in edges:\n"
            "        adj[u].append(v)\n"
            "    neg_nodes = []\n"
            "    for u, v, w in edges:\n"
            "        if dist[u] < INF and dist[u] + w < dist[v] - 1e-12:\n"
            "            neg_nodes.append(v)\n"
            "    if neg_nodes:\n"
            "        seen = set(neg_nodes)\n"
            "        stack = list(neg_nodes)\n"
            "        while stack:\n"
            "            cur = stack.pop()\n"
            "            if cur == dst:\n"
            "                return (True, None)\n"
            "            for nxt in adj[cur]:\n"
            "                if nxt not in seen:\n"
            "                    seen.add(nxt)\n"
            "                    stack.append(nxt)\n"
            "    if dist[dst] == INF:\n"
            "        return (False, None)\n"
            "    return (False, dist[dst])\n"
        ),
        "ood_05_kepler_verlet": (
            "import math\n"
            "def integrate_kepler(r0: tuple[float, float], v0: tuple[float, float], dt: float, steps: int, mu: float = 1.0) -> tuple[float, float, float, float]:\n"
            "    x, y = float(r0[0]), float(r0[1])\n"
            "    vx, vy = float(v0[0]), float(v0[1])\n"
            "    def accel(px, py):\n"
            "        r2 = px * px + py * py\n"
            "        inv_r3 = -mu / (r2 * math.sqrt(r2))\n"
            "        return (inv_r3 * px, inv_r3 * py)\n"
            "    ax, ay = accel(x, y)\n"
            "    for _ in range(steps):\n"
            "        vx_half = vx + 0.5 * dt * ax\n"
            "        vy_half = vy + 0.5 * dt * ay\n"
            "        x += dt * vx_half\n"
            "        y += dt * vy_half\n"
            "        ax, ay = accel(x, y)\n"
            "        vx = vx_half + 0.5 * dt * ax\n"
            "        vy = vy_half + 0.5 * dt * ay\n"
            "    return (x, y, vx, vy)\n"
        ),
        "ood_06_edit_distance_ops": (
            "def edit_distance_ops(s1: str, s2: str) -> tuple[int, int, int, int]:\n"
            "    m, n = len(s1), len(s2)\n"
            "    dp = [[0] * (n + 1) for _ in range(m + 1)]\n"
            "    for i in range(m + 1):\n"
            "        dp[i][0] = i\n"
            "    for j in range(n + 1):\n"
            "        dp[0][j] = j\n"
            "    for i in range(1, m + 1):\n"
            "        for j in range(1, n + 1):\n"
            "            cost = 0 if s1[i - 1] == s2[j - 1] else 1\n"
            "            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)\n"
            "    i, j = m, n\n"
            "    ins = dl = sub = 0\n"
            "    while i > 0 or j > 0:\n"
            "        if i > 0 and j > 0 and s1[i - 1] == s2[j - 1] and dp[i][j] == dp[i - 1][j - 1]:\n"
            "            i -= 1; j -= 1\n"
            "        elif i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + 1:\n"
            "            sub += 1; i -= 1; j -= 1\n"
            "        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:\n"
            "            dl += 1; i -= 1\n"
            "        else:\n"
            "            ins += 1; j -= 1\n"
            "    return (dp[m][n], ins, dl, sub)\n"
        ),
        "ood_07_qr_least_squares": (
            "import math\n"
            "def qr_least_squares(A: list[list[float]], b: list[float]) -> tuple[list[float], float]:\n"
            "    m, n = len(A), len(A[0])\n"
            "    Q = [[float(A[i][j]) for i in range(m)] for j in range(n)]\n"
            "    R = [[0.0] * n for _ in range(n)]\n"
            "    for j in range(n):\n"
            "        v = Q[j][:]\n"
            "        for i in range(j):\n"
            "            rij = sum(Q[i][k] * v[k] for k in range(m))\n"
            "            R[i][j] = rij\n"
            "            for k in range(m):\n"
            "                v[k] -= rij * Q[i][k]\n"
            "        rjj = math.sqrt(sum(val * val for val in v))\n"
            "        R[j][j] = rjj\n"
            "        Q[j] = [val / rjj for val in v]\n"
            "    qty = [sum(Q[j][k] * float(b[k]) for k in range(m)) for j in range(n)]\n"
            "    x = [0.0] * n\n"
            "    for i in range(n - 1, -1, -1):\n"
            "        s = qty[i] - sum(R[i][j] * x[j] for j in range(i + 1, n))\n"
            "        x[i] = s / R[i][i]\n"
            "    res2 = 0.0\n"
            "    for i in range(m):\n"
            "        pred = sum(float(A[i][j]) * x[j] for j in range(n))\n"
            "        diff = pred - float(b[i])\n"
            "        res2 += diff * diff\n"
            "    return (x, math.sqrt(res2))\n"
        ),
        "ood_08_knapsack_01": (
            "def knapsack_01(weights: list[int], values: list[int], capacity: int) -> tuple[int, list[int]]:\n"
            "    n = len(weights)\n"
            "    if n == 0 or capacity <= 0:\n"
            "        return (0, [])\n"
            "    dp = [[0] * (capacity + 1) for _ in range(n + 1)]\n"
            "    for i in range(1, n + 1):\n"
            "        w, v = weights[i - 1], values[i - 1]\n"
            "        for c in range(capacity + 1):\n"
            "            dp[i][c] = dp[i - 1][c]\n"
            "            if w <= c and dp[i - 1][c - w] + v > dp[i][c]:\n"
            "                dp[i][c] = dp[i - 1][c - w] + v\n"
            "    res = []\n"
            "    c = capacity\n"
            "    for i in range(n, 0, -1):\n"
            "        if dp[i][c] != dp[i - 1][c]:\n"
            "            res.append(i - 1)\n"
            "            c -= weights[i - 1]\n"
            "    res.reverse()\n"
            "    return (dp[n][capacity], res)\n"
        ),
    }

    subtle_mutants: Dict[str, str] = {
        # Mutant 1: Skips row-swapping when pivot A[r][c] == 0 (fails zero-diagonal pivoting!)
        "ood_01_rref_mod_p": (
            "def rref_mod_p(matrix: list[list[int]], p: int) -> tuple[list[list[int]], int]:\n"
            "    if not matrix:\n"
            "        return ([], 0)\n"
            "    m, n = len(matrix), len(matrix[0])\n"
            "    A = [[x % p for x in row] for row in matrix]\n"
            "    r = 0\n"
            "    for c in range(n):\n"
            "        if r >= m:\n"
            "            break\n"
            "        if A[r][c] % p == 0:\n"
            "            continue  # BUG: skips pivoting when diagonal entry is 0!\n"
            "        inv = pow(A[r][c], p - 2, p)\n"
            "        A[r] = [(val * inv) % p for val in A[r]]\n"
            "        for i in range(m):\n"
            "            if i != r and A[i][c] != 0:\n"
            "                factor = A[i][c]\n"
            "                A[i] = [(A[i][j] - factor * A[r][j]) % p for j in range(n)]\n"
            "        r += 1\n"
            "    return (A, r)\n"
        ),
        # Mutant 2: Returns axis-aligned bounding box area/perimeter instead of true convex hull!
        "ood_02_convex_hull_metrics": (
            "def convex_hull_metrics(points: list[tuple[float, float]]) -> tuple[float, float]:\n"
            "    pts = list(set((float(x), float(y)) for x, y in points))\n"
            "    if len(pts) < 2:\n"
            "        return (0.0, 0.0)\n"
            "    xs = [p[0] for p in pts]\n"
            "    ys = [p[1] for p in pts]\n"
            "    w = max(xs) - min(xs)\n"
            "    h = max(ys) - min(ys)\n"
            "    return (w * h, 2.0 * (w + h))  # BUG: bounding box instead of convex hull!\n"
        ),
        # Mutant 3: Truncates product polynomial to max(len(a), len(b)) instead of len(a)+len(b)-1!
        "ood_03_poly_mul_eval": (
            "def poly_mul_eval(a: list[float], b: list[float], x: float) -> tuple[list[float], float]:\n"
            "    if not a or not b:\n"
            "        return ([0.0], 0.0)\n"
            "    cap = max(len(a), len(b))  # BUG: drops high-degree cross terms!\n"
            "    c = [0.0] * cap\n"
            "    for i, ai in enumerate(a):\n"
            "        for j, bj in enumerate(b):\n"
            "            if i + j < cap:\n"
            "                c[i + j] += float(ai) * float(bj)\n"
            "    while len(c) > 1 and abs(c[-1]) <= 1e-12:\n"
            "        c.pop()\n"
            "    if len(c) == 1 and abs(c[0]) <= 1e-12:\n"
            "        c = [0.0]\n"
            "    val = 0.0\n"
            "    for coef in reversed(c):\n"
            "        val = val * x + coef\n"
            "    return (c, val)\n"
        ),
        # Mutant 4: Uses Dijkstra (assumes non-negative weights, misses negative cycles & re-relaxations!)
        "ood_04_bellman_ford_neg": (
            "import heapq\n"
            "def shortest_path_neg(n: int, edges: list[tuple[int, int, float]], src: int, dst: int) -> tuple[bool, float | None]:\n"
            "    adj = [[] for _ in range(n)]\n"
            "    for u, v, w in edges:\n"
            "        adj[u].append((v, w))\n"
            "    INF = float('inf')\n"
            "    dist = [INF] * n\n"
            "    dist[src] = 0.0\n"
            "    visited = [False] * n\n"
            "    pq = [(0.0, src)]\n"
            "    while pq:\n"
            "        d, u = heapq.heappop(pq)\n"
            "        if visited[u]:\n"
            "            continue\n"
            "        visited[u] = True  # BUG: locks nodes like Dijkstra; ignores negative cycles & re-relaxation!\n"
            "        for v, w in adj[u]:\n"
            "            if not visited[v] and d + w < dist[v]:\n"
            "                dist[v] = d + w\n"
            "                heapq.heappush(pq, (dist[v], v))\n"
            "    return (False, None if dist[dst] == INF else dist[dst])\n"
        ),
        # Mutant 5: Explicit 1st-order Euler instead of Symplectic Velocity-Verlet (secular energy/L drift!)
        "ood_05_kepler_verlet": (
            "import math\n"
            "def integrate_kepler(r0: tuple[float, float], v0: tuple[float, float], dt: float, steps: int, mu: float = 1.0) -> tuple[float, float, float, float]:\n"
            "    x, y = float(r0[0]), float(r0[1])\n"
            "    vx, vy = float(v0[0]), float(v0[1])\n"
            "    for _ in range(steps):\n"
            "        r2 = x * x + y * y\n"
            "        inv_r3 = -mu / (r2 * math.sqrt(r2))\n"
            "        ax, ay = inv_r3 * x, inv_r3 * y\n"
            "        x += dt * vx  # BUG: 1st-order explicit Euler causes secular orbital drift!\n"
            "        y += dt * vy\n"
            "        vx += dt * ax\n"
            "        vy += dt * ay\n"
            "    return (x, y, vx, vy)\n"
        ),
        # Mutant 6: Naive Hamming + length-difference count (fails on shifted insertions/deletions!)
        "ood_06_edit_distance_ops": (
            "def edit_distance_ops(s1: str, s2: str) -> tuple[int, int, int, int]:\n"
            "    k = min(len(s1), len(s2))\n"
            "    sub = sum(1 for i in range(k) if s1[i] != s2[i])\n"
            "    ins = max(0, len(s2) - len(s1))\n"
            "    dl = max(0, len(s1) - len(s2))\n"
            "    return (sub + ins + dl, ins, dl, sub)  # BUG: position-wise Hamming fails on shifts!\n"
        ),
        # Mutant 7: Diagonal-only approximation (ignores off-diagonal coupling & overdetermined rows!)
        "ood_07_qr_least_squares": (
            "import math\n"
            "def qr_least_squares(A: list[list[float]], b: list[float]) -> tuple[list[float], float]:\n"
            "    m, n = len(A), len(A[0])\n"
            "    x = [float(b[j]) / (float(A[j][j]) if abs(A[j][j]) > 1e-12 else 1.0) for j in range(n)]\n"
            "    res2 = sum((sum(float(A[i][j]) * x[j] for j in range(n)) - float(b[i])) ** 2 for i in range(m))\n"
            "    return (x, math.sqrt(res2))  # BUG: diagonal approximation fails coupled/overdetermined!\n"
        ),
        # Mutant 8: Greedy value/weight ratio heuristic (fails classic 0/1 knapsack traps!)
        "ood_08_knapsack_01": (
            "def knapsack_01(weights: list[int], values: list[int], capacity: int) -> tuple[int, list[int]]:\n"
            "    order = sorted(range(len(weights)), key=lambda i: (values[i] / max(weights[i], 1e-9), values[i]), reverse=True)\n"
            "    rem = capacity\n"
            "    tot = 0\n"
            "    chosen = []\n"
            "    for i in order:\n"
            "        if weights[i] <= rem:\n"
            "            rem -= weights[i]\n"
            "            tot += values[i]\n"
            "            chosen.append(i)\n"
            "    chosen.sort()\n"
            "    return (tot, chosen)  # BUG: greedy value/weight ratio is suboptimal on 0/1 knapsack!\n"
        ),
    }
    return clean_refs, subtle_mutants


if __name__ == "__main__":
    clean_refs, subtle_mutants = get_ood_clean_and_mutant_bank()
    n_clean_ok = 0
    n_mut_fail = 0
    for t in EVOLUTION_OOD_M_I:
        vc = verify_python_solution(f"```python\n{clean_refs[t.task_id]}\n```", t.test_harness, timeout_s=5.0)
        vm = verify_python_solution(f"```python\n{subtle_mutants[t.task_id]}\n```", t.test_harness, timeout_s=5.0)
        n_clean_ok += int(vc.passed)
        n_mut_fail += int(not vm.passed)
        print(f"  {t.task_id:28s} | clean={vc.passed} | subtle_mutant_fails={not vm.passed}")
    print(f"SELF-TEST: clean={n_clean_ok}/{len(EVOLUTION_OOD_M_I)} | mutants_caught_by_oracle={n_mut_fail}/{len(EVOLUTION_OOD_M_I)}")
    assert n_clean_ok == len(EVOLUTION_OOD_M_I), "Clean reference failed hidden oracle!"
    assert n_mut_fail == len(EVOLUTION_OOD_M_I), "Subtle mutant accidentally passed hidden oracle!"
    print("PASS: All 8 Cold OOD tasks & subtle mutants verified cleanly!")
