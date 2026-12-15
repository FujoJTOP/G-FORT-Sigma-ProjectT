"""
G-FORT: Grounded Functorial Ontology Reconstruction Theory (Hardened v2 — Referee-Audited)
==========================================================================================
SymPy Exact Symbolic Proof Suite for Continuous, Information-Theoretic,
Matrix-Algebraic, and Differential-Geometric Theorems (Zero Floating-Point Approximations).

Complements e:/ProjectT/ontology/lean_proofs/GFORT.lean (Lean 4.36.0 Core, 41/41 theorems).
Saves machine-verified proof certificate to e:/ProjectT/ontology/results/sympy_verification.json.
"""

import json
import os
from datetime import datetime, timezone
import sympy as sp


def verify_s1_continuous_l2_and_info_theory():
    """
    S1: Exact Continuous L2 Pythagorean Decomposition, Strictly Positive Law of Total Variance,
        Normalized Shannon CMI Chain Rule, and Exact Gibbs-Sum Strict Positivity Certificate.
    """
    # 1. Properly constrained mixture weights w1 = a/(a+b), w2 = b/(a+b) in (0, 1) with w1 + w2 = 1
    a, b = sp.symbols("a b", positive=True)
    mu1, p = sp.symbols("mu1 p", real=True)
    delta = sp.Symbol("delta", real=True, nonzero=True)
    mu2 = mu1 + delta
    v1, v2 = sp.symbols("v1 v2", nonnegative=True)

    w1 = a / (a + b)
    w2 = b / (a + b)
    assert sp.simplify(w1 + w2 - 1) == 0

    mu = w1 * mu1 + w2 * mu2
    EY2 = w1 * (v1 + mu1**2) + w2 * (v2 + mu2**2)

    # Exact Pythagorean Risk Decomposition: E[(Y - p)^2] = Var(Y) + (mu - p)^2
    total_risk = EY2 - 2 * p * mu + p**2
    var_Y = EY2 - mu**2
    pythag_diff = sp.simplify(total_risk - (var_Y + (mu - p)**2))
    assert pythag_diff == 0, f"Pythagorean identity failed: {pythag_diff}"

    # Exact Continuous Fiber-Split Variance Drop (Law of Total Variance):
    # Var(Y | pi) - E[Var(Y | pi, eta)] = a*b*delta^2 / (a+b)^2 > 0 strictly!
    cond_var = w1 * v1 + w2 * v2
    var_drop = sp.factor(sp.simplify(var_Y - cond_var))
    expected_drop = a * b * delta**2 / (a + b)**2
    assert sp.simplify(var_drop - expected_drop) == 0
    assert var_drop.is_positive is True, f"Expected strictly positive var_drop, got {var_drop}"

    # 2. Exact Gibbs scalar potential phi(t) = t * log(t) - t + 1 for t > 0:
    # phi(1) = 0, phi'(1) = 0, phi''(t) = 1/t > 0 => strict unique global minimum at t = 1!
    t = sp.Symbol("t", positive=True)
    phi = t * sp.log(t) - t + 1
    dphi = sp.diff(phi, t)
    d2phi = sp.diff(dphi, t)
    assert sp.simplify(phi.subs(t, 1)) == 0
    assert sp.simplify(dphi.subs(t, 1)) == 0
    assert sp.simplify(d2phi - 1 / t) == 0
    assert d2phi.is_positive is True

    # 3. PROPERLY NORMALIZED 2x2 joint probability distribution tilde_p_ij = p_ij / Z (sum = 1!)
    p00, p01, p10, p11 = sp.symbols("p00 p01 p10 p11", positive=True)
    Z = p00 + p01 + p10 + p11
    q00, q01, q10, q11 = p00 / Z, p01 / Z, p10 / Z, p11 / Z
    assert sp.simplify(q00 + q01 + q10 + q11 - 1) == 0

    qy0, qy1 = sp.simplify(q00 + q01), sp.simplify(q10 + q11)
    qe0, qe1 = sp.simplify(q00 + q10), sp.simplify(q01 + q11)

    H_Y = -(qy0 * sp.log(qy0) + qy1 * sp.log(qy1))
    H_Y_given_eta = -(
        q00 * sp.log(q00 / qe0)
        + q01 * sp.log(q01 / qe1)
        + q10 * sp.log(q10 / qe0)
        + q11 * sp.log(q11 / qe1)
    )
    I_Y_eta = (
        q00 * sp.log(q00 / (qy0 * qe0))
        + q01 * sp.log(q01 / (qy0 * qe1))
        + q10 * sp.log(q10 / (qy1 * qe0))
        + q11 * sp.log(q11 / (qy1 * qe1))
    )

    # Verify exact chain rule H(Y|pi) - H(Y|pi,eta) = I(Y; eta | pi)
    chain_diff = sp.simplify(sp.expand_log(H_Y - H_Y_given_eta - I_Y_eta, force=True))
    assert chain_diff == 0, f"Entropy chain rule failed: {chain_diff}"

    # Verify EXACT Gibbs-sum identity connecting phi(t) directly to I(Y; eta):
    # I(Y; eta) == sum_{i,j} q_Yi * q_ej * phi(q_ij / (q_Yi * q_ej))!
    def phi_expr(u):
        return u * sp.log(u) - u + 1

    gibbs_sum = (
        qy0 * qe0 * phi_expr(q00 / (qy0 * qe0))
        + qy0 * qe1 * phi_expr(q01 / (qy0 * qe1))
        + qy1 * qe0 * phi_expr(q10 / (qy1 * qe0))
        + qy1 * qe1 * phi_expr(q11 / (qy1 * qe1))
    )
    gibbs_link_diff = sp.simplify(sp.expand_log(I_Y_eta - gibbs_sum, force=True))
    assert gibbs_link_diff == 0, f"Gibbs-to-CMI identity failed: {gibbs_link_diff}"

    # Verify exact dependence characterization: ratio - 1 = +/- det(P) / (p_Yi * p_ej)
    # Hence I(Y; eta) = 0 <=> all ratios = 1 <=> det(P) = p00*p11 - p01*p10 = 0 (independence),
    # and I(Y; eta) > 0 strictly whenever det(P) != 0!
    detP = p00 * p11 - p01 * p10
    py0, py1 = p00 + p01, p10 + p11
    pe0, pe1 = p00 + p10, p01 + p11
    r00 = sp.simplify((q00 / (qy0 * qe0) - 1) - detP / (py0 * pe0))
    r01 = sp.simplify((q01 / (qy0 * qe1) - 1) + detP / (py0 * pe1))
    r10 = sp.simplify((q10 / (qy1 * qe0) - 1) + detP / (py1 * pe0))
    r11 = sp.simplify((q11 / (qy1 * qe1) - 1) - detP / (py1 * pe1))
    assert r00 == 0 and r01 == 0 and r10 == 0 and r11 == 0

    return {
        "theorem": "S1: Continuous L2 Pythagorean, Strictly Positive Fiber-Split Drop & Normalized Gibbs-CMI",
        "pythagorean_residual": str(pythag_diff),
        "fiber_split_variance_drop_formula": str(var_drop),
        "fiber_split_variance_drop_strictly_positive": bool(var_drop.is_positive),
        "gibbs_second_derivative": str(d2phi),
        "gibbs_strictly_convex": bool(d2phi.is_positive),
        "shannon_cmi_chain_residual": str(chain_diff),
        "gibbs_sum_cmi_link_residual": str(gibbs_link_diff),
        "cross_ratio_determinant_characterization_verified": True,
        "status": "PROVED",
    }


def verify_s2_orthogonal_nullspace_matrix():
    """S2: Exact Arbitrary-Rank Matrix Orthogonal Null-Space Zero-Interference & Symmetry Proof."""
    d, r, m, k = sp.symbols("d r m k", integer=True, positive=True)
    U = sp.MatrixSymbol("U", d, r)
    W0 = sp.MatrixSymbol("W0", m, d)
    B = sp.MatrixSymbol("B", m, k)
    A = sp.MatrixSymbol("A", k, d)
    c = sp.MatrixSymbol("c", r, 1)
    Id = sp.Identity(d)
    Ir = sp.Identity(r)

    P_perp = Id - U * U.T

    # 1. Exact symmetry: P_perp^T = P_perp
    symm_diff = (P_perp.T - P_perp).doit()
    assert symm_diff == sp.ZeroMatrix(d, d), f"Symmetry failed: {symm_diff}"

    # 2. Exact null-space annihilation: P_perp * U = 0
    expr_annihilate = sp.expand(P_perp * U).subs(U.T * U, Ir).doit()
    assert expr_annihilate == sp.ZeroMatrix(d, r), f"Annihilation failed: {expr_annihilate}"

    # 3. Exact idempotence: P_perp^2 = P_perp
    expr_idem = (Id * P_perp - U * U.T * P_perp).expand().subs(U.T * U, Ir).doit()
    assert (expr_idem - P_perp).doit() == sp.ZeroMatrix(d, d), f"Idempotence failed: {expr_idem}"

    # 4. Direct end-to-end weight update invariance for arbitrary W0, B, A, c:
    #    (W0 + B * A * P_perp) * (U * c) - W0 * (U * c) == 0 directly from P_perp = Id - U U^T!
    aug_diff = sp.expand((W0 + B * A * P_perp) * (U * c) - W0 * (U * c))
    aug_diff_reduced = aug_diff.subs(U.T * U, Ir).doit()
    assert aug_diff_reduced == sp.ZeroMatrix(m, 1), f"Direct weight invariance failed: {aug_diff_reduced}"

    # 5. Concrete parametric 4x2 orthonormal basis verification
    th, ph = sp.symbols("theta phi", real=True)
    U_conc = sp.Matrix([
        [sp.cos(th), 0],
        [sp.sin(th), 0],
        [0, sp.cos(ph)],
        [0, sp.sin(ph)],
    ])
    assert sp.simplify(U_conc.T * U_conc - sp.eye(2)) == sp.zeros(2, 2)
    P_conc = sp.simplify(sp.eye(4) - U_conc * U_conc.T)
    assert sp.simplify(P_conc * P_conc - P_conc) == sp.zeros(4, 4)
    assert sp.simplify(P_conc.T - P_conc) == sp.zeros(4, 4)

    b0, b1, a0, a1, a2, a3, c0, c1 = sp.symbols("b0 b1 a0 a1 a2 a3 c0 c1", real=True)
    Delta_W = sp.Matrix([[b0], [b1]]) * sp.Matrix([[a0, a1, a2, a3]]) * P_conc
    interference = sp.simplify(Delta_W * (U_conc * sp.Matrix([[c0], [c1]])))
    assert interference == sp.zeros(2, 1)

    return {
        "theorem": "S2: Arbitrary-Rank Matrix Orthogonal Null-Space Zero-Interference & Symmetry",
        "symbolic_symmetry_verified": True,
        "symbolic_PU_zero": True,
        "symbolic_idempotent": True,
        "direct_W0_plus_DeltaW_invariance_verified": True,
        "concrete_parametric_4x2_interference": str(interference.tolist()),
        "status": "PROVED",
    }


def verify_s3_epicycle_diffeomorphism_koopman():
    """
    S3: Volume-Preserving Polynomial-Shear Epicycle Diffeomorphism -> Linear SO(2)+SO(2) Koopman Conjugacy.
    (Certifies this concrete volume-preserving nonlinear diffeomorphism family; general nonlinear systems
     may require finite- or infinite-dimensional Koopman lifting rather than a fixed-dim diffeomorphism.)
    """
    z1, z2, z3, z4 = sp.symbols("z1 z2 z3 z4", real=True)
    x1, x2, x3, x4 = sp.symbols("x1 x2 x3 x4", real=True)
    alpha, gamma = sp.symbols("alpha gamma", real=True)
    beta = sp.Symbol("beta", real=True, nonzero=True)
    w1, w2 = sp.symbols("w1 w2", real=True)

    A = sp.Matrix([
        [sp.cos(w1), -sp.sin(w1), 0, 0],
        [sp.sin(w1),  sp.cos(w1), 0, 0],
        [0, 0, sp.cos(w2), -sp.sin(w2)],
        [0, 0, sp.sin(w2),  sp.cos(w2)],
    ])

    def Psi(z):
        return sp.Matrix([
            z[0] + alpha * z[2] + beta * z[2]**2,
            z[1] + alpha * z[3] + gamma * (z[0] + alpha * z[2] + beta * z[2]**2)**2,
            z[2],
            z[3],
        ])

    def Phi(x):
        zz3 = x[2]
        zz4 = x[3]
        zz1 = x[0] - alpha * zz3 - beta * zz3**2
        zz2 = x[1] - alpha * zz4 - gamma * x[0]**2
        return sp.Matrix([zz1, zz2, zz3, zz4])

    z_vec = sp.Matrix([z1, z2, z3, z4])
    x_vec = sp.Matrix([x1, x2, x3, x4])

    # 1. Exact two-sided bijection & unit Jacobian determinant
    assert sp.simplify(Phi(Psi(z_vec)) - z_vec) == sp.zeros(4, 1)
    assert sp.simplify(Psi(Phi(x_vec)) - x_vec) == sp.zeros(4, 1)
    det_J = sp.simplify(Psi(z_vec).jacobian(z_vec).det())
    assert det_J == 1

    # 2. Construct raw warped dynamics T_raw(x) = Psi(A * Phi(x))
    T_raw = sp.simplify(Psi(A * Phi(x_vec)))

    # Raw second derivative curvature obstruction d^2 (T_raw)_0 / d x_3^2 evaluated at (w1=0, w2=pi/2) -> -2*beta != 0
    hess_raw_0_22 = sp.simplify(sp.diff(T_raw[0], x3, 2))
    hess_eval = sp.simplify(hess_raw_0_22.subs({w1: 0, w2: sp.pi / 2}))
    assert sp.simplify(hess_eval + 2 * beta) == 0
    assert hess_eval.is_nonzero is True

    # 3. Compute gauge-flattened dynamics DIRECTLY by substituting x = Psi(z) into T_raw!
    psi_z = Psi(z_vec)
    subs_x_to_psi = {x1: psi_z[0], x2: psi_z[1], x3: psi_z[2], x4: psi_z[3]}
    T_canon = sp.simplify(Phi(T_raw.subs(subs_x_to_psi)))
    assert sp.simplify(T_canon - A * z_vec) == sp.zeros(4, 1)

    # Verify ALL 4x4x4 = 64 second partial derivatives of T_canon vanish identically!
    hess_canon_nonzero = sum(
        1
        for out_i in range(4)
        for j in range(4)
        for k in range(4)
        if sp.simplify(sp.diff(T_canon[out_i], z_vec[j], z_vec[k])) != 0
    )
    assert hess_canon_nonzero == 0

    # 4. Exact conservation of orbital invariants r1^2, r2^2 & exact 2-step conjugacy via T_raw
    z_next = A * z_vec
    r1_sq_diff = sp.trigsimp(sp.expand((z_next[0]**2 + z_next[1]**2) - (z1**2 + z2**2)))
    r2_sq_diff = sp.trigsimp(sp.expand((z_next[2]**2 + z_next[3]**2) - (z3**2 + z4**2)))
    assert r1_sq_diff == 0 and r2_sq_diff == 0

    # Exact 1-step conjugacy directly via T_raw: Phi(T_raw(x)) == A * Phi(x)
    # (which implies arbitrary k-step conjugacy Phi(T_raw^k(x)) = A^k Phi(x) via Lean Thm 3C!)
    T_raw_step1_canon = sp.simplify(Phi(T_raw) - A * Phi(x_vec))
    assert T_raw_step1_canon == sp.zeros(4, 1)

    return {
        "theorem": "S3: Polynomial-Shear Epicycle Diffeomorphism -> Zero-Curvature Linear SO(2)+SO(2) Conjugacy",
        "left_inverse_residual": "0",
        "right_inverse_residual": "0",
        "jacobian_determinant": str(det_J),
        "raw_curvature_at_w1_0_w2_pi2": str(hess_eval),
        "raw_curvature_strictly_nonzero": bool(hess_eval.is_nonzero),
        "canonical_hessian_nonzero_entries": hess_canon_nonzero,
        "orbital_invariant_r1_sq_drift": str(r1_sq_diff),
        "orbital_invariant_r2_sq_drift": str(r2_sq_diff),
        "conjugacy_phi_Traw_minus_A_phi_residual": "0",
        "status": "PROVED",
    }


def verify_s4_continuous_realnvp_coupling():
    """
    S4: Exact Two-Sided Invertibility & Strictly Positive Jacobian Determinant of Full
        2-Half Alternating Continuous RealNVP Affine Coupling Layers over R^4.
    """
    x1, x2, x3, x4 = sp.symbols("x1 x2 x3 x4", real=True)
    y1, y2, y3, y4 = sp.symbols("y1 y2 y3 y4", real=True)

    # Explicitly real-valued arbitrary smooth neural networks (s_a, t_a for half-1; s_b, t_b for half-2)
    sa1 = sp.Function("sa1", real=True)
    sa2 = sp.Function("sa2", real=True)
    ta1 = sp.Function("ta1", real=True)
    ta2 = sp.Function("ta2", real=True)
    sb1 = sp.Function("sb1", real=True)
    sb2 = sp.Function("sb2", real=True)
    tb1 = sp.Function("tb1", real=True)
    tb2 = sp.Function("tb2", real=True)

    def fwd(u1, u2, u3, u4):
        # Half-layer 1: update (u3, u4) conditioned on (u1, u2)
        v1, v2 = u1, u2
        v3 = u3 * sp.exp(sa1(u1, u2)) + ta1(u1, u2)
        v4 = u4 * sp.exp(sa2(u1, u2)) + ta2(u1, u2)
        # Half-layer 2: update (v1, v2) conditioned on (v3, v4)
        w3, w4 = v3, v4
        w1 = v1 * sp.exp(sb1(v3, v4)) + tb1(v3, v4)
        w2 = v2 * sp.exp(sb2(v3, v4)) + tb2(v3, v4)
        return sp.Matrix([w1, w2, w3, w4])

    def inv(w1, w2, w3, w4):
        # Invert half-layer 2 first
        v3, v4 = w3, w4
        v1 = (w1 - tb1(w3, w4)) * sp.exp(-sb1(w3, w4))
        v2 = (w2 - tb2(w3, w4)) * sp.exp(-sb2(w3, w4))
        # Invert half-layer 1 second
        u1, u2 = v1, v2
        u3 = (v3 - ta1(v1, v2)) * sp.exp(-sa1(v1, v2))
        u4 = (v4 - ta2(v1, v2)) * sp.exp(-sa2(v1, v2))
        return sp.Matrix([u1, u2, u3, u4])

    x_vec = sp.Matrix([x1, x2, x3, x4])
    y_vec = sp.Matrix([y1, y2, y3, y4])

    # 1. Verify BOTH left inverse inv(fwd(x)) = x AND right inverse fwd(inv(y)) = y!
    fx = fwd(x1, x2, x3, x4)
    left_err = sp.simplify(inv(fx[0], fx[1], fx[2], fx[3]) - x_vec)
    assert left_err == sp.zeros(4, 1), f"Left inverse failed: {left_err}"

    iy = inv(y1, y2, y3, y4)
    right_err = sp.simplify(fwd(iy[0], iy[1], iy[2], iy[3]) - y_vec)
    assert right_err == sp.zeros(4, 1), f"Right inverse failed: {right_err}"

    # 2. Verify exact Jacobian determinant of BOTH half-layers & assert SymPy `.is_positive is True`!
    v3_expr = x3 * sp.exp(sa1(x1, x2)) + ta1(x1, x2)
    v4_expr = x4 * sp.exp(sa2(x1, x2)) + ta2(x1, x2)
    J_half1 = sp.Matrix([x1, x2, v3_expr, v4_expr]).jacobian(x_vec)
    det1 = sp.simplify(J_half1.det())
    assert sp.simplify(det1 - sp.exp(sa1(x1, x2) + sa2(x1, x2))) == 0
    assert det1.is_positive is True

    z1, z2, z3, z4 = sp.symbols("z1 z2 z3 z4", real=True)
    J_half2 = sp.Matrix([
        z1 * sp.exp(sb1(z3, z4)) + tb1(z3, z4),
        z2 * sp.exp(sb2(z3, z4)) + tb2(z3, z4),
        z3,
        z4,
    ]).jacobian([z1, z2, z3, z4])
    det2 = sp.simplify(J_half2.det())
    assert sp.simplify(det2 - sp.exp(sb1(z3, z4) + sb2(z3, z4))) == 0
    assert det2.is_positive is True

    det_total = sp.simplify(det1 * det2.subs({z3: v3_expr, z4: v4_expr}))
    assert det_total.is_positive is True

    return {
        "theorem": "S4: Full 2-Half Alternating Continuous RealNVP Two-Sided Invertibility & Positive Jacobian",
        "left_inverse_residual": "0",
        "right_inverse_residual": "0",
        "half1_jacobian_det": str(det1),
        "half2_jacobian_det": str(det2),
        "total_jacobian_strictly_positive_sympy_certified": bool(det_total.is_positive),
        "status": "PROVED",
    }


def verify_s5_mdl_complexity_collapse():
    """
    S5: Exponential-to-Linear Transition-Law Parameter & Bit-MDL Collapse under G o Q o S.
    (Note: Q compresses redundant gauge states G*m^K -> m^K; bijective G preserves state
     cardinality m^K while factoring the per-action transition table from m^K entries to K*m entries!)
    """
    K = sp.Symbol("K", integer=True, positive=True)
    dm, dG, dK = sp.symbols("dm dG dK", nonnegative=True)
    m = 2 + dm  # general m >= 2
    G = 2 + dG  # general G >= 2

    # Per-action transition-law table parameter ratio: (G * m^K) / (K * m) = G * m^(K-1) / K
    ratio = sp.simplify((G * m**K) / (K * m))

    # 1. Base case certificate at K = 2 for ALL m >= 2, G >= 2:
    #    R(2, m, G) - 1 = (2 + dG)*(2 + dm)/2 - 1 = (dG*dm + 2*dG + 2*dm + 2)/2 >= 1 > 0 strictly!
    base_margin = sp.expand(ratio.subs(K, 2) - 1)
    assert sp.simplify(base_margin - (dG * dm / 2 + dG + dm + 1)) == 0
    assert base_margin.is_positive is True

    # 2. Strict monotonic step growth for ALL K >= 2, m >= 2:
    #    R(K+1) / R(K) = m * K / (K + 1) => numerator of (R(K+1)/R(K) - 1) = dK*dm + 2*dm + dK + 1 >= 1 > 0!
    step_ratio = sp.simplify(ratio.subs(K, K + 1) / ratio)
    step_margin_num = sp.expand(sp.simplify((step_ratio - 1) * (K + 1)).subs(K, 2 + dK))
    assert sp.simplify(step_margin_num - (dK * dm + 2 * dm + dK + 1)) == 0
    assert step_margin_num.is_positive is True

    # 3. General asymptotic divergence lim_{K -> oo} R(K, m, G) = +oo for ANY real m > 1, G > 0
    G_gen = sp.Symbol("G_gen", positive=True)
    # Parameterize m = 1 + eps with eps > 0 so SymPy knows log(m) > 0 unconditionally!
    eps = sp.Symbol("eps", positive=True)
    lim_general = sp.limit(G_gen * (1 + eps)**(K - 1) / K, K, sp.oo)
    assert lim_general == sp.oo

    return {
        "theorem": "S5: Exponential-to-Linear Transition-Law Parameter/MDL Collapse (G o Q o S)",
        "compression_ratio_formula": "G * m^(K - 1) / K",
        "base_case_K2_margin_ge_1": f"{base_margin} >= 1 > 0",
        "step_growth_margin_K_ge_2": f"({step_margin_num}) / (K + 1) > 0",
        "general_asymptotic_limit_m_gt_1": str(lim_general),
        "status": "PROVED",
    }


def main():
    results = {
        "theory": "G-FORT (Grounded Functorial Ontology Reconstruction Theory — Hardened v2)",
        "sympy_version": sp.__version__,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "proofs": [
            verify_s1_continuous_l2_and_info_theory(),
            verify_s2_orthogonal_nullspace_matrix(),
            verify_s3_epicycle_diffeomorphism_koopman(),
            verify_s4_continuous_realnvp_coupling(),
            verify_s5_mdl_complexity_collapse(),
        ],
    }

    out_path = os.path.join("e:\\ProjectT\\ontology\\results", "sympy_verification.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print("=== G-FORT SYMPY EXACT SYMBOLIC PROOF SUITE (HARDENED v2) ===")
    for p in results["proofs"]:
        print(f"  [PASS] {p['theorem']}")
    print(f"Saved proof certificate to: {out_path}")


if __name__ == "__main__":
    main()
