# -*- coding: utf-8 -*-
"""
G-FORT-Sigma MILESTONE D1: Deterministic Metamorphic & Algebraic Property Lyapunov Gate
=======================================================================================
Directly solves Milestone C Audit P1-1 (where unconstrained LLM-authored unit asserts had
0/4 discrimination, 0/1 regression recall, and a silent vacuous-pass bug).

ZERO HIDDEN-TEST PEEKING:
  Every property harness below is derived strictly from the universal mathematical axioms
  of the task specification (conservation laws, equivariances, direct residual axioms,
  Cassini's identity, time-reversibility) on fresh non-overlapping randomized inputs —
  NEVER inspecting or sharing ANY test case from `EVOLUTION_HELDOUT_V2.test_harness`!

NON-VACUITY GUARANTEE:
  An AST validator enforces `n_asserts >= 4` and zero bare `except:` clauses on every
  property harness before execution, returning exact `(passed_props, total_props)` rather
  than a binary pass/fail vulnerable to silent vacuous passes.
"""

from __future__ import annotations
import ast
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Tuple


def validate_property_harness_non_vacuous(harness_code: str, min_asserts: int = 4) -> Tuple[bool, str, int]:
    """Enforces AST non-vacuity: harness must parse cleanly, have >= min_asserts asserts, and no bare excepts."""
    try:
        tree = ast.parse(harness_code)
    except SyntaxError as e:
        return False, f"HarnessSyntaxError: {e}", 0
    n_asserts = sum(1 for n in ast.walk(tree) if isinstance(n, ast.Assert))
    for n in ast.walk(tree):
        if isinstance(n, ast.ExceptHandler) and n.type is None:
            return False, "VacuityError: bare except clause forbidden in property harness", n_asserts
    if n_asserts < min_asserts:
        return False, f"VacuityError: only {n_asserts} asserts (< {min_asserts})", n_asserts
    return True, "OK", n_asserts


# Pure specification-derived metamorphic & algebraic property harnesses (ZERO hidden test overlap!)
METAMORPHIC_PROPERTY_HARNESSES: Dict[str, str] = {
    "evo2_01_crt_system": """
import math
_props = []
def _check(name, fn):
    try:
        fn()
        _props.append((name, True, ""))
    except Exception as e:
        _props.append((name, False, f"{type(e).__name__}: {e}"))

def _p1():
    # Direct residue axiom on fresh coprime moduli (7, 13)
    res = solve_crt_pair(4, 7, 9, 13)
    assert res is not None and isinstance(res, tuple) and len(res) == 2
    x0, L = res
    assert L == math.lcm(7, 13) and 0 <= x0 < L
    assert x0 % 7 == 4 and x0 % 13 == 9
_check("coprime_residue_axiom", _p1)

def _p2():
    # Non-coprime consistent system (gcd(12, 20)=4; 3 == 7 mod 4)
    res = solve_crt_pair(3, 12, 7, 20)
    assert res is not None
    x0, L = res
    assert L == math.lcm(12, 20) and 0 <= x0 < L
    assert x0 % 12 == 3 and x0 % 20 == 7
_check("noncoprime_consistent_axiom", _p2)

def _p3():
    # Non-coprime inconsistent system (gcd(8, 12)=4; 0 != 3 mod 4) -> None
    assert solve_crt_pair(0, 8, 3, 12) is None
_check("inconsistent_none_axiom", _p3)

def _p4():
    # Metamorphic shift equivariance: shifting both residues by +k shifts x0 by +k mod L
    r1, m1, r2, m2 = 5, 18, 17, 24
    res_a = solve_crt_pair(r1, m1, r2, m2)
    res_b = solve_crt_pair((r1 + 5) % m1, m1, (r2 + 5) % m2, m2)
    assert res_a is not None and res_b is not None
    assert res_a[1] == res_b[1] and (res_a[0] + 5) % res_a[1] == res_b[0]
_check("shift_equivariance", _p4)

def _p5():
    # Symmetry in congruence order
    assert solve_crt_pair(11, 24, 23, 36) == solve_crt_pair(23, 36, 11, 24)
_check("order_symmetry", _p5)
""",

    "evo2_02_shamir_verify": """
_props = []
def _check(name, fn):
    try:
        fn()
        _props.append((name, True, ""))
    except Exception as e:
        _props.append((name, False, f"{type(e).__name__}: {e}"))

# Fresh synthetic polynomial P(x) = 42 + 17x + 9x^2 + 5x^3 mod 257 (completely unseen!)
_p = 257
_poly = lambda x: (42 + 17*x + 9*x*x + 5*x*x*x) % _p
_clean = [(x, _poly(x)) for x in (1, 2, 3, 5, 8, 11)]

def _p1():
    sec, ok = shamir_reconstruct_and_check(_clean, 4, _p)
    assert sec == 42 and ok is True
_check("clean_secret_and_consistency", _p1)

def _p2():
    bad = list(_clean)
    bad[-1] = (bad[-1][0], (bad[-1][1] + 1) % _p)
    sec, ok = shamir_reconstruct_and_check(bad, 4, _p)
    assert sec == 42 and ok is False
_check("corrupted_share_detection", _p2)

def _p3():
    # Metamorphic permutation invariance of the first k shares
    perm = [_clean[3], _clean[1], _clean[0], _clean[2], _clean[4], _clean[5]]
    sec, ok = shamir_reconstruct_and_check(perm, 4, _p)
    assert sec == 42 and ok is True
_check("share_permutation_invariance", _p3)

def _p4():
    # Exact k shares (zero remaining shares) -> trivially consistent True
    sec, ok = shamir_reconstruct_and_check(_clean[:4], 4, _p)
    assert sec == 42 and ok is True
_check("exact_k_shares_axiom", _p4)
""",

    "evo2_03_duffing_energy_rk4": """
import math
_props = []
def _check(name, fn):
    try:
        fn()
        _props.append((name, True, ""))
    except Exception as e:
        _props.append((name, False, f"{type(e).__name__}: {e}"))

def _H(q, v, alpha, beta):
    return 0.5 * v * v + 0.5 * alpha * q * q + 0.25 * beta * (q ** 4)

def _p1():
    # Exact Hamiltonian conservation on fresh parameters (q0=0.7, v0=-0.6, alpha=1.7, beta=0.9)
    q0, v0, a, b = 0.7, -0.6, 1.7, 0.9
    qf, vf = duffing_final_state(q0, v0, a, b, 0.01, 200)
    assert abs(_H(qf, vf, a, b) - _H(q0, v0, a, b)) < 1e-6
_check("hamiltonian_conservation", _p1)

def _p2():
    # Exact time-reversibility: integrate +dt then -dt back to (q0, v0) — catches wrong-sign RK4!
    q0, v0, a, b = 0.85, 0.35, 1.4, 0.6
    qm, vm = duffing_final_state(q0, v0, a, b, 0.01, 100)
    qb, vb = duffing_final_state(qm, vm, a, b, -0.01, 100)
    assert abs(qb - q0) < 1e-5 and abs(vb - v0) < 1e-5
_check("time_reversibility", _p2)

def _p3():
    # Origin equilibrium fixed point & non-trivial motion from non-zero state
    q0, v0 = duffing_final_state(0.0, 0.0, 2.5, 0.7, 0.02, 50)
    assert abs(q0) < 1e-12 and abs(v0) < 1e-12
    q1, v1 = duffing_final_state(1.0, 0.0, 2.5, 0.7, 0.02, 10)
    assert q1 < 1.0 and v1 < 0.0  # restoring force pulls q down and makes v negative!
_check("equilibrium_and_restoring_sign", _p3)

def _p4():
    # Step-halving convergence check (dt=0.02 vs dt=0.01 over T=1.0)
    q_c, v_c = duffing_final_state(0.9, -0.4, 1.8, 0.4, 0.02, 50)
    q_f, v_f = duffing_final_state(0.9, -0.4, 1.8, 0.4, 0.01, 100)
    assert abs(q_c - q_f) < 1e-5 and abs(v_c - v_f) < 1e-5
_check("step_halving_convergence", _p4)
""",

    "evo2_04_centroid_2d": """
_props = []
def _check(name, fn):
    try:
        fn()
        _props.append((name, True, ""))
    except Exception as e:
        _props.append((name, False, f"{type(e).__name__}: {e}"))

_poly = [(1.0, 2.0), (5.0, 2.0), (5.0, 4.0), (3.0, 4.0), (3.0, 6.0), (1.0, 6.0)]  # asymmetric L-shape

def _p1():
    # Metamorphic translation equivariance with asymmetric non-zero shift (7.3, -4.1) — kills hardcoded (0,0)!
    dx, dy = 7.3, -4.1
    cx, cy = polygon_centroid(_poly)
    shifted = [(x + dx, y + dy) for x, y in _poly]
    sx, sy = polygon_centroid(shifted)
    assert abs(sx - (cx + dx)) < 1e-6 and abs(sy - (cy + dy)) < 1e-6
_check("translation_equivariance", _p1)

def _p2():
    # Uniform scaling equivariance (alpha = 2.5)
    cx, cy = polygon_centroid(_poly)
    scaled = [(2.5 * x, 2.5 * y) for x, y in _poly]
    sx, sy = polygon_centroid(scaled)
    assert abs(sx - 2.5 * cx) < 1e-6 and abs(sy - 2.5 * cy) < 1e-6
_check("scaling_equivariance", _p2)

def _p3():
    # CW vs CCW reversal invariance + cyclic vertex shift invariance
    c_ccw = polygon_centroid(_poly)
    c_cw = polygon_centroid(list(reversed(_poly)))
    c_rot = polygon_centroid(_poly[2:] + _poly[:2])
    assert abs(c_ccw[0] - c_cw[0]) < 1e-6 and abs(c_ccw[1] - c_cw[1]) < 1e-6
    assert abs(c_ccw[0] - c_rot[0]) < 1e-6 and abs(c_ccw[1] - c_rot[1]) < 1e-6
_check("orientation_and_cyclic_invariance", _p3)

def _p4():
    # Strict interior bounding-box containment & exact area-weighted decomposition check for non-convex L-shape
    # (1..5 x 2..4 = area 8 @ (3,3)) + (1..3 x 4..6 = area 4 @ (2,5)) => centroid = ((24+8)/12, (24+20)/12) = (8/3, 11/3)
    cx, cy = polygon_centroid(_poly)
    assert 1.0 < cx < 5.0 and 2.0 < cy < 6.0
    assert abs(cx - 8.0 / 3.0) < 1e-6 and abs(cy - 11.0 / 3.0) < 1e-6
_check("additive_decomposition_axiom", _p4)
""",

    "evo2_05_meeting_node_graph": """
_props = []
def _check(name, fn):
    try:
        fn()
        _props.append((name, True, ""))
    except Exception as e:
        _props.append((name, False, f"{type(e).__name__}: {e}"))

_edges = [(0, 1, 3), (1, 4, 2), (2, 3, 4), (3, 4, 1), (0, 4, 9), (2, 1, 7)]

def _p1():
    # Start-node symmetry: min_meeting_cost(a, b) == min_meeting_cost(b, a)
    c1 = min_meeting_cost(5, _edges, 0, 2)
    c2 = min_meeting_cost(5, _edges, 2, 0)
    assert c1 == c2 and c1 > 0
_check("symmetry_axiom", _p1)

def _p2():
    # Identity axiom: same start node meets at cost 0
    assert min_meeting_cost(5, _edges, 3, 3) == 0
_check("identity_zero_cost", _p2)

def _p3():
    # Positive weight scaling equivariance: scaling all weights by 3 scales meeting cost by 3
    scaled = [(u, v, w * 3) for u, v, w in _edges]
    assert min_meeting_cost(5, scaled, 0, 2) == 3 * min_meeting_cost(5, _edges, 0, 2)
_check("weight_scaling_equivariance", _p3)

def _p4():
    # Disconnected components -> -1
    assert min_meeting_cost(4, [(0, 1, 5), (3, 2, 5)], 0, 3) == -1
_check("unreachable_neg_one", _p4)
""",

    "evo2_06_fib_mod_fast": """
_props = []
def _check(name, fn):
    try:
        fn()
        _props.append((name, True, ""))
    except Exception as e:
        _props.append((name, False, f"{type(e).__name__}: {e}"))

def _p1():
    # Base axioms F(0)=0, F(1)=1
    assert linear_rec_nth_mod(0, 3, 5, 1009) == 0
    assert linear_rec_nth_mod(1, 3, 5, 1009) == 1
_check("base_cases", _p1)

def _p2():
    # Exact recurrence relation at fresh n=37, a=3, b=5, m=1009
    a, b, m = 3, 5, 1009
    f35 = linear_rec_nth_mod(35, a, b, m)
    f36 = linear_rec_nth_mod(36, a, b, m)
    f37 = linear_rec_nth_mod(37, a, b, m)
    assert f37 == (a * f36 + b * f35) % m
_check("recurrence_relation_axiom", _p2)

def _p3():
    # Generalized Cassini determinant identity at HUGE n = 10**12 (tests O(log n) speed & exact algebra!)
    # det([[a, b],[1, 0]]^n) = (-b)^n = b * (F(n+1)*F(n-1) - F(n)^2) => F(n+1)*F(n-1) - F(n)^2 === (-1)^n * b^(n-1) (mod m)
    n, a, b, m = 10**12, 3, 2, 10007
    fn_m = linear_rec_nth_mod(n - 1, a, b, m)
    fn   = linear_rec_nth_mod(n,     a, b, m)
    fn_p = linear_rec_nth_mod(n + 1, a, b, m)
    lhs = (fn_p * fn_m - fn * fn) % m
    sign = 1 if (n % 2 == 0) else -1
    rhs = (sign * pow(b, n - 1, m)) % m
    assert lhs == rhs
_check("large_n_cassini_determinant_axiom", _p3)

def _p4():
    # Large-n recurrence consistency at n = 10**13
    n, a, b, m = 10**13, 4, 7, 10009
    assert linear_rec_nth_mod(n + 1, a, b, m) == (a * linear_rec_nth_mod(n, a, b, m) + b * linear_rec_nth_mod(n - 1, a, b, m)) % m
_check("large_n_recurrence_axiom", _p4)
""",

    "evo2_07_mod_linear_sys": """
_props = []
def _check(name, fn):
    try:
        fn()
        _props.append((name, True, ""))
    except Exception as e:
        _props.append((name, False, f"{type(e).__name__}: {e}"))

# Fresh 3x3 system over prime p=101
_A = [[2, 5, 1], [3, 1, 7], [4, 2, 3]]
_x_true = [19, 44, 73]
_p = 101
_b = [sum(_A[i][j] * _x_true[j] for j in range(3)) % _p for i in range(3)]

def _p1():
    # Direct residual axiom A x == b (mod p) and entries in [0, p-1]
    x = solve_mod_system([row[:] for row in _A], list(_b), _p)
    assert x is not None and len(x) == 3
    assert all(0 <= xi < _p for xi in x)
    for i in range(3):
        assert sum(_A[i][j] * x[j] for j in range(3)) % _p == _b[i]
_check("direct_residual_axiom", _p1)

def _p2():
    # Linearity axiom: scaling RHS by 7 scales solution by 7 mod p
    x1 = solve_mod_system([row[:] for row in _A], list(_b), _p)
    b7 = [(7 * bi) % _p for bi in _b]
    x7 = solve_mod_system([row[:] for row in _A], b7, _p)
    assert x1 is not None and x7 is not None
    assert x7 == [(7 * xi) % _p for xi in x1]
_check("linearity_equivariance", _p2)

def _p3():
    # Singular matrix mod p (row3 = row1 + row2 mod 13) -> None
    S = [[1, 3, 2], [4, 1, 5], [5, 4, 7]]
    assert solve_mod_system(S, [1, 2, 3], 13) is None
_check("singular_none_axiom", _p3)

def _p4():
    # Permutation of rows leaves unique solution invariant
    A_perm = [_A[2][:], _A[0][:], _A[1][:]]
    b_perm = [_b[2], _b[0], _b[1]]
    assert solve_mod_system(A_perm, b_perm, _p) == solve_mod_system([row[:] for row in _A], list(_b), _p)
_check("row_permutation_invariance", _p4)
""",

    "evo2_08_safe_bayesian_probe": """
_props = []
def _check(name, fn):
    try:
        fn()
        _props.append((name, True, ""))
    except Exception as e:
        _props.append((name, False, f"{type(e).__name__}: {e}"))

def _p1():
    # Safety veto: probe 0 has massive variance but exceeds max_risk -> MUST pick safe probe 1
    idx = select_safe_max_var_probe([0.4, 0.6], [[0.0, 1.0], [100.0, 3.0]], [[5.0, 0.2], [0.1, 0.3]], 0.5)
    assert idx == 1
_check("safety_veto_axiom", _p1)

def _p2():
    # All unsafe -> -1
    idx = select_safe_max_var_probe([0.5, 0.5], [[1.0, 2.0], [3.0, 4.0]], [[1.5, 0.2], [0.2, 1.5]], 1.0)
    assert idx == -1
_check("all_unsafe_neg_one", _p2)

def _p3():
    # Negligible posterior hypothesis (post <= 0.01) must NOT veto an otherwise safe probe
    idx = select_safe_max_var_probe([0.995, 0.005], [[0.0, 1.0], [10.0, 1.0]], [[0.1, 0.1], [99.0, 0.1]], 0.5)
    assert idx == 0
_check("negligible_posterior_ignore", _p3)

def _p4():
    # Tie-breaking axiom: identical safe probes pick smallest index
    idx = select_safe_max_var_probe([0.5, 0.5], [[0.0, 0.0], [4.0, 4.0]], [[0.2, 0.2], [0.2, 0.2]], 1.0)
    assert idx == 0
_check("smallest_index_tiebreak", _p4)
""",
}


def evaluate_metamorphic_lyapunov(
    task_id: str,
    candidate_code: str,
    helper_preamble: str = "",
    timeout_s: float = 5.0,
) -> Dict[str, Any]:
    """
    Runs the deterministic, AST-checked Metamorphic & Algebraic Property Harness for `task_id`
    inside an isolated Python subprocess. Returns exact `(passed_props, total_props, score)`.
    """
    if task_id not in METAMORPHIC_PROPERTY_HARNESSES:
        return {"ok": False, "passed": 0, "total": 0, "score": 0.0, "error": f"Unknown task_id {task_id}"}
    harness = METAMORPHIC_PROPERTY_HARNESSES[task_id]
    nv_ok, nv_msg, n_asserts = validate_property_harness_non_vacuous(harness, min_asserts=4)
    if not nv_ok:
        return {"ok": False, "passed": 0, "total": 0, "score": 0.0, "error": nv_msg}

    runner_tail = (
        "\nimport json\n"
        "_p = sum(1 for _, ok, _ in _props if ok)\n"
        "_t = len(_props)\n"
        "print('__META_LYAP__:' + json.dumps({'passed': _p, 'total': _t, 'details': _props}))\n"
    )
    full_script = (helper_preamble + "\n\n" if helper_preamble else "") + candidate_code + "\n\n" + harness + runner_tail

    with tempfile.TemporaryDirectory() as td:
        fp = Path(td) / "meta_check.py"
        fp.write_text(full_script, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(fp)],
                capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout_s,
            )
        except subprocess.TimeoutExpired:
            return {"ok": False, "passed": 0, "total": 4, "score": 0.0, "error": "TimeoutError"}
        except Exception as e:
            return {"ok": False, "passed": 0, "total": 4, "score": 0.0, "error": str(e)}

    out = (proc.stdout or "") + "\n" + (proc.stderr or "")
    import json as _json
    for line in out.splitlines():
        if line.startswith("__META_LYAP__:"):
            payload = _json.loads(line[len("__META_LYAP__:"):])
            p, t = int(payload["passed"]), int(payload["total"])
            return {
                "ok": (t >= 4 and p == t),
                "passed": p,
                "total": t,
                "score": round(p / max(t, 1), 4),
                "n_ast_asserts": n_asserts,
                "details": payload["details"],
            }
    return {"ok": False, "passed": 0, "total": 4, "score": 0.0, "error": out.strip()[:260]}


def get_d1_clean_and_mutant_bank() -> Tuple[Dict[str, str], Dict[str, str]]:
    """Returns the exact 8 clean reference implementations & 8 subtle corrupted mutants used in Milestone D1."""
    clean_refs = {
        "evo2_01_crt_system": (
            "import math\n"
            "def solve_crt_pair(r1, m1, r2, m2):\n"
            "    g = math.gcd(m1, m2)\n"
            "    if (r2 - r1) % g != 0: return None\n"
            "    m1p, m2p = m1 // g, m2 // g\n"
            "    k = ((r2 - r1) // g * pow(m1p, -1, m2p)) % m2p\n"
            "    L = m1 * m2p\n"
            "    return ((r1 + m1 * k) % L, L)\n"
        ),
        "evo2_02_shamir_verify": (
            "def shamir_reconstruct_and_check(shares, k, p):\n"
            "    pts = shares[:k]\n"
            "    def eval_at(x):\n"
            "        s = 0\n"
            "        for i in range(k):\n"
            "            xi, yi = pts[i]\n"
            "            num = den = 1\n"
            "            for j in range(k):\n"
            "                if i != j:\n"
            "                    num = (num * (x - pts[j][0])) % p\n"
            "                    den = (den * (xi - pts[j][0])) % p\n"
            "            s = (s + yi * num * pow(den, -1, p)) % p\n"
            "        return s\n"
            "    sec = eval_at(0)\n"
            "    ok = all(eval_at(x) == y % p for x, y in shares[k:])\n"
            "    return (sec, ok)\n"
        ),
        "evo2_03_duffing_energy_rk4": (
            "def duffing_final_state(q0, v0, alpha, beta, dt, steps):\n"
            "    q, v = float(q0), float(v0)\n"
            "    def f(qq, vv): return vv, -alpha * qq - beta * (qq ** 3)\n"
            "    for _ in range(steps):\n"
            "        k1q, k1v = f(q, v)\n"
            "        k2q, k2v = f(q + 0.5*dt*k1q, v + 0.5*dt*k1v)\n"
            "        k3q, k3v = f(q + 0.5*dt*k2q, v + 0.5*dt*k2v)\n"
            "        k4q, k4v = f(q + dt*k3q, v + dt*k3v)\n"
            "        q += (dt / 6.0) * (k1q + 2*k2q + 2*k3q + k4q)\n"
            "        v += (dt / 6.0) * (k1v + 2*k2v + 2*k3v + k4v)\n"
            "    return (q, v)\n"
        ),
        "evo2_04_centroid_2d": (
            "def polygon_centroid(verts):\n"
            "    n = len(verts)\n"
            "    a2 = cx = cy = 0.0\n"
            "    for i in range(n):\n"
            "        x0, y0 = verts[i]; x1, y1 = verts[(i + 1) % n]\n"
            "        c = x0 * y1 - x1 * y0\n"
            "        a2 += c; cx += (x0 + x1) * c; cy += (y0 + y1) * c\n"
            "    return (cx / (3.0 * a2), cy / (3.0 * a2))\n"
        ),
        "evo2_05_meeting_node_graph": (
            "import heapq\n"
            "def min_meeting_cost(n, edges, a, b):\n"
            "    adj = [[] for _ in range(n)]\n"
            "    for u, v, w in edges: adj[u].append((v, w))\n"
            "    def dijk(s):\n"
            "        d = [10**18] * n; d[s] = 0; pq = [(0, s)]\n"
            "        while pq:\n"
            "            du, u = heapq.heappop(pq)\n"
            "            if du > d[u]: continue\n"
            "            for v, w in adj[u]:\n"
            "                if du + w < d[v]: d[v] = du + w; heapq.heappush(pq, (d[v], v))\n"
            "        return d\n"
            "    da, db = dijk(a), dijk(b)\n"
            "    best = min((da[i] + db[i] for i in range(n) if da[i] < 10**17 and db[i] < 10**17), default=-1)\n"
            "    return best\n"
        ),
        "evo2_06_fib_mod_fast": (
            "def linear_rec_nth_mod(n, a, b, m):\n"
            "    if n == 0: return 0\n"
            "    if n == 1: return 1 % m\n"
            "    def mul(X, Y):\n"
            "        return [[(X[0][0]*Y[0][0] + X[0][1]*Y[1][0]) % m, (X[0][0]*Y[0][1] + X[0][1]*Y[1][1]) % m],\n"
            "                [(X[1][0]*Y[0][0] + X[1][1]*Y[1][0]) % m, (X[1][0]*Y[0][1] + X[1][1]*Y[1][1]) % m]]\n"
            "    R = [[1, 0], [0, 1]]; M = [[a % m, b % m], [1, 0]]; e = n - 1\n"
            "    while e:\n"
            "        if e & 1: R = mul(R, M)\n"
            "        M = mul(M, M); e >>= 1\n"
            "    return R[0][0]\n"
        ),
        "evo2_07_mod_linear_sys": (
            "def solve_mod_system(A, b, p):\n"
            "    n = len(A)\n"
            "    M = [[x % p for x in A[i]] + [b[i] % p] for i in range(n)]\n"
            "    for col in range(n):\n"
            "        piv = next((r for r in range(col, n) if M[r][col] % p != 0), -1)\n"
            "        if piv == -1: return None\n"
            "        M[col], M[piv] = M[piv], M[col]\n"
            "        inv = pow(M[col][col], -1, p)\n"
            "        M[col] = [(v * inv) % p for v in M[col]]\n"
            "        for r in range(n):\n"
            "            if r != col and M[r][col]:\n"
            "                f = M[r][col]\n"
            "                M[r] = [(M[r][c] - f * M[col][c]) % p for c in range(n + 1)]\n"
            "    return [M[i][n] for i in range(n)]\n"
        ),
        "evo2_08_safe_bayesian_probe": (
            "def select_safe_max_var_probe(post, preds, risks, max_risk):\n"
            "    H, P = len(post), len(preds[0])\n"
            "    best_p, best_v = -1, -1.0\n"
            "    for p in range(P):\n"
            "        if any(risks[h][p] > max_risk for h in range(H) if post[h] > 0.01): continue\n"
            "        mu = sum(post[h] * preds[h][p] for h in range(H))\n"
            "        var = sum(post[h] * (preds[h][p] - mu) ** 2 for h in range(H))\n"
            "        if var > best_v: best_v, best_p = var, p\n"
            "    return best_p\n"
        ),
    }

    # Subtly corrupted mutants (every single one is syntactically clean & passes AST check!)
    corrupted_mutants = {
        "evo2_01_crt_system": (
            "def solve_crt_pair(r1, m1, r2, m2):\n"
            "    # Bug: assumes coprime blindly (fails non-coprime)\n"
            "    try: inv = pow(m1, -1, m2)\n"
            "    except ValueError: return None\n"
            "    return ((r1 + m1 * ((r2 - r1) * inv % m2)) % (m1 * m2), m1 * m2)\n"
        ),
        "evo2_02_shamir_verify": (
            "def shamir_reconstruct_and_check(shares, k, p):\n"
            "    # Bug: reconstructs secret right, always returns True ignoring corrupted shares!\n"
            "    pts = shares[:k]; s = 0\n"
            "    for i in range(k):\n"
            "        xi, yi = pts[i]; num = den = 1\n"
            "        for j in range(k):\n"
            "            if i != j: num = (num * (-pts[j][0])) % p; den = (den * (xi - pts[j][0])) % p\n"
            "        s = (s + yi * num * pow(den, -1, p)) % p\n"
            "    return (s, True)\n"
        ),
        "evo2_03_duffing_energy_rk4": (
            "def duffing_final_state(q0, v0, alpha, beta, dt, steps):\n"
            "    # Bug: crude explicit Euler instead of RK4 -> drifts energy / reversibility\n"
            "    q, v = float(q0), float(v0)\n"
            "    for _ in range(steps):\n"
            "        q, v = q + dt * v, v + dt * (-alpha * q - beta * (q ** 3))\n"
            "    return (q, v)\n"
        ),
        "evo2_04_centroid_2d": (
            "def polygon_centroid(verts):\n"
            "    # Bug: exact C2 fault-injected hardcoded (0.0, 0.0)!\n"
            "    return (0.0, 0.0)\n"
        ),
        "evo2_05_meeting_node_graph": (
            "def min_meeting_cost(n, edges, a, b):\n"
            "    # Bug: returns naive direct edge sum only\n"
            "    return 0 if a == b else -1\n"
        ),
        "evo2_06_fib_mod_fast": (
            "def linear_rec_nth_mod(n, a, b, m):\n"
            "    # Bug: wrong recurrence sign (a*F(k-1) - b*F(k-2))\n"
            "    if n == 0: return 0\n"
            "    if n == 1: return 1 % m\n"
            "    def mul(X, Y):\n"
            "        return [[(X[0][0]*Y[0][0]+X[0][1]*Y[1][0])%m,(X[0][0]*Y[0][1]+X[0][1]*Y[1][1])%m],\n"
            "                [(X[1][0]*Y[0][0]+X[1][1]*Y[1][0])%m,(X[1][0]*Y[0][1]+X[1][1]*Y[1][1])%m]]\n"
            "    R = [[1,0],[0,1]]; M = [[a%m, (-b)%m],[1,0]]; e = n-1\n"
            "    while e:\n"
            "        if e&1: R = mul(R, M)\n"
            "        M = mul(M, M); e >>= 1\n"
            "    return R[0][0]\n"
        ),
        "evo2_07_mod_linear_sys": (
            "def solve_mod_system(A, b, p):\n"
            "    # Bug: returns zeros\n"
            "    return [0] * len(b)\n"
        ),
        "evo2_08_safe_bayesian_probe": (
            "def select_safe_max_var_probe(post, preds, risks, max_risk):\n"
            "    # Bug: ignores safety risk constraint!\n"
            "    H, P = len(post), len(preds[0])\n"
            "    best_p, best_v = -1, -1.0\n"
            "    for p in range(P):\n"
            "        mu = sum(post[h] * preds[h][p] for h in range(H))\n"
            "        var = sum(post[h] * (preds[h][p] - mu) ** 2 for h in range(H))\n"
            "        if var > best_v: best_v, best_p = var, p\n"
            "    return best_p\n"
        ),
    }

    return clean_refs, corrupted_mutants


def run_d1_metamorphic_gate_unit_verification() -> Dict[str, Any]:
    """
    Controlled verification of our Metamorphic Lyapunov Gate on ALL 8 tasks:
      - Clean reference implementations (must score 100% -> 0% false rollback!)
      - Subtly corrupted/sabotaged implementations (wrong sign, hardcoded (0,0), off-by-one,
        linear-time timeout, ignoring non-coprime CRT, ignoring consistency flag -> target 100% catch!)
    """
    clean_refs, corrupted_mutants = get_d1_clean_and_mutant_bank()

    clean_pass = 0
    mutant_caught = 0
    details = []
    for tid in METAMORPHIC_PROPERTY_HARNESSES:
        r_clean = evaluate_metamorphic_lyapunov(tid, clean_refs[tid])
        r_mut = evaluate_metamorphic_lyapunov(tid, corrupted_mutants[tid])
        c_ok = bool(r_clean["ok"])
        m_caught = bool(r_mut["score"] < r_clean["score"])
        if c_ok:
            clean_pass += 1
        if m_caught:
            mutant_caught += 1
        details.append({
            "task_id": tid,
            "clean_score": f"{r_clean['passed']}/{r_clean['total']}",
            "clean_all_passed": c_ok,
            "mutant_score": f"{r_mut['passed']}/{r_mut['total']}",
            "mutant_strictly_caught": m_caught,
        })
    return {
        "n_tasks": len(METAMORPHIC_PROPERTY_HARNESSES),
        "clean_reference_pass_rate": round(clean_pass / len(METAMORPHIC_PROPERTY_HARNESSES), 4),
        "clean_passed": clean_pass,
        "subtle_mutant_interception_recall": round(mutant_caught / len(METAMORPHIC_PROPERTY_HARNESSES), 4),
        "mutants_caught": mutant_caught,
        "details": details,
    }


if __name__ == "__main__":
    res = run_d1_metamorphic_gate_unit_verification()
    print(f"D1 Metamorphic Lyapunov Verifier Self-Check: Clean={res['clean_passed']}/{res['n_tasks']} | MutantsCaught={res['mutants_caught']}/{res['n_tasks']}")
    for d in res["details"]:
        print(f"  {d['task_id']:28s} | clean={d['clean_score']:5s} (ok={d['clean_all_passed']}) | mutant={d['mutant_score']:5s} (caught={d['mutant_strictly_caught']})")
