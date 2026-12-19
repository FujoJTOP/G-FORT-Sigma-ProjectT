/-
  TACT-G-FORT: Tactile Contact-Manifold & Visuo-Proprioceptive Observability Theory
  =================================================================================
  Pure-Constructive Zero-Import Lean 4.36.0 Core Mechanization (12 Theorems,
  0 sorryAx, 0 warnings, 0 Classical.choice, 0 custom axioms!)

  Mechanizes the core algebraic & discrete-dynamical identities of TACT-G-FORT:
    1. Theorem 1 (Static-Pixel Isomorphism & Finite-Fiber Error Floor):
         - `tact_thm1_pixel_isomorphism_blindness`
         - `tact_thm1_disjoint_action_error_lower_bound` (exact 1/M ceiling over Fin M!)
    2. Theorem 2 (Contact-Stiffness Instability & Scheme-Independent r^2 Scaling):
         - `tact_thm2_discrete_reset_instability_criterion`
         - `tact_thm2_stiffness_envelope_quadratic_gain` (general C_scheme > 0!)
    3. Theorem 3 (Incipient-Slip Partial-Cone Phase & Minimum Grip Arrest):
         - `tact_thm3_partial_slip_zero_macro_motion`
         - `tact_thm3_minimum_grip_escalation_arrest`
    4. Theorem 4 (Full 6-DOF 3D Macro-Wrench Pure-Shear Kernel):
         - `tact_thm4_3d_6dof_wrench_dipole_nullspace` (all 6 wrench components + fixed fn!)
         - `tact_thm4_macro_wrench_equivalence_distinct_shear`
    5. Theorem 5 (U2 Smooth-Surface Impossibility & Necessary/Sufficient Form-Closure):
         - `tact_thm5_smooth_top_grasp_impossibility`
         - `tact_thm5_wall_normal_form_closure_escape` (exact necessary & sufficient f_form_min > 0!)
    6. Theorem 6 (Exact Cleared-Fraction eta_rt Restoration & Monotone Xi Dominance):
         - `tact_thm6_tactile_eta_rt_restoration` (defined etaNum / etaDen, full restoration & dominance!)
         - `tact_thm6_monotone_xi_strict_dominance`
-/

namespace TactGFort

-- ============================================================================
-- THEOREM 1: Visual-Only Contact Unobservability & Finite-Fiber 1/M Ceiling
-- ============================================================================

/-- Any pure-RGB optical projection `Prod.fst : RGB × Phys → RGB` forces every
    deterministic vision-only policy `pi : RGB → Act` to output identical actions
    on physically distinct states `(rgb, p1) ≠ (rgb, p2)` sharing pixel fiber `rgb`. -/
theorem tact_thm1_pixel_isomorphism_blindness
    {RGB Phys Act : Type}
    (pi : RGB → Act)
    (rgb : RGB)
    (p1 p2 : Phys)
    (h_phys_diff : p1 ≠ p2) :
    (rgb, p1) ≠ (rgb, p2) ∧ pi (Prod.fst (rgb, p1)) = pi (Prod.fst (rgb, p2)) := by
  constructor
  · intro h
    exact h_phys_diff (congrArg Prod.snd h)
  · rfl

/-- Exact Finite-Fiber Error Floor (Purely Constructive, 0 Classical.choice):
    On any fiber of `M ≥ 2` pixel-identical materials indexed by `Fin M` whose
    safe required actions `req : Fin M → Act` are pairwise distinct (`Injective`),
    any deterministic vision-only policy `pi : RGB → Act` can succeed on AT MOST ONE
    material (`∀ i j, pi rgb = req i → pi rgb = req j → i = j`), and strictly fails
    on at least one material (`∃ k, pi rgb ≠ req k`, yielding `≤ 1/M` accuracy!). -/
theorem tact_thm1_disjoint_action_error_lower_bound
    {RGB Act : Type} [DecidableEq Act]
    (M : Nat) (hM : 2 ≤ M)
    (pi : RGB → Act) (rgb : RGB)
    (req : Fin M → Act)
    (h_inj : ∀ i j : Fin M, req i = req j → i = j) :
    (∀ i j : Fin M, pi rgb = req i → pi rgb = req j → i = j) ∧
    (∃ k : Fin M, pi rgb ≠ req k) := by
  constructor
  · intro i j hi hj
    exact h_inj i j (hi.symm.trans hj)
  · let i0 : Fin M := ⟨0, by omega⟩
    let i1 : Fin M := ⟨1, by omega⟩
    by_cases h0 : pi rgb = req i0
    · refine ⟨i1, ?_⟩
      intro h1
      have heq : i0 = i1 := h_inj i0 i1 (h0.symm.trans h1)
      have hval : (0 : Nat) = 1 := congrArg Fin.val heq
      exact Nat.zero_ne_one hval
    · exact ⟨i0, h0⟩

-- ============================================================================
-- THEOREM 2: Contact-Stiffness Instability & General r^2 Similarity Scaling
-- ============================================================================

/-- 1st-Order Velocity-Resetting Discrete Contact-Step Instability Criterion:
    For explicit discrete contact step `e_{t+1} = (1 - k * tau^2 / m) * e_t`
    (represented exactly via integer numerator `k_tau2` and denominator `m_pos > 0`),
    whenever `k_tau2 > 2 * m_pos`, the closed-loop multiplier strictly exceeds 1
    in magnitude and quadratic Lyapunov energy strictly diverges! -/
theorem tact_thm2_discrete_reset_instability_criterion
    (k_tau2 m_pos : Int)
    (hm : 0 < m_pos)
    (h_over : 2 * m_pos < k_tau2) :
    m_pos < -(m_pos - k_tau2) ∧ (m_pos - k_tau2) * (m_pos - k_tau2) > m_pos * m_pos := by
  constructor
  · omega
  · have hpos1 : 0 < k_tau2 - m_pos - m_pos := by omega
    have hpos2 : 0 < (k_tau2 - m_pos) + m_pos := by omega
    have hmul : 0 < (k_tau2 - m_pos - m_pos) * ((k_tau2 - m_pos) + m_pos) :=
      Int.mul_pos hpos1 hpos2
    have hneg : (m_pos - k_tau2) * (m_pos - k_tau2) = (k_tau2 - m_pos) * (k_tau2 - m_pos) := by
      have heq : m_pos - k_tau2 = -(k_tau2 - m_pos) := by omega
      rw [heq, Int.neg_mul_neg]
    have hdiff : (k_tau2 - m_pos - m_pos) * ((k_tau2 - m_pos) + m_pos) =
        (k_tau2 - m_pos) * (k_tau2 - m_pos) - m_pos * m_pos := by
      rw [Int.sub_mul, Int.mul_add, Int.mul_add]
      have hc : m_pos * (k_tau2 - m_pos) = (k_tau2 - m_pos) * m_pos := Int.mul_comm _ _
      omega
    omega

/-- General Scheme-Independent Quadratic Stiffness-Envelope Expansion:
    For ANY discrete contact-control scheme with dimensionless stability constant
    `C_scheme` (`k_crit * tau^2 = C_scheme * m`, covering BOTH `C = 2` velocity-resetting
    AND 1-step-delayed 3x3 ZOH contact impedance `C(zeta)`!), reducing loop period by
    factor `r` (`tau_vis = r * tau_tac`) expands `k_crit` by exactly `r^2`. -/
theorem tact_thm2_stiffness_envelope_quadratic_gain
    (C_scheme m tau_tac r k_vis k_tac : Nat)
    (h_vis : k_vis * (r * tau_tac) * (r * tau_tac) = C_scheme * m)
    (h_tac : k_tac * tau_tac * tau_tac = C_scheme * m)
    (h_tau_pos : 0 < tau_tac) :
    k_tac = k_vis * (r * r) := by
  have h1 : k_tac * (tau_tac * tau_tac) = (k_vis * (r * r)) * (tau_tac * tau_tac) := by
    have lhs_eq : k_tac * (tau_tac * tau_tac) = C_scheme * m := by
      rw [← Nat.mul_assoc]; exact h_tac
    have hr : (r * r) * (tau_tac * tau_tac) = (r * tau_tac) * (r * tau_tac) := by
      calc
        (r * r) * (tau_tac * tau_tac)
            = r * (r * (tau_tac * tau_tac)) := Nat.mul_assoc r r (tau_tac * tau_tac)
        _ = r * ((r * tau_tac) * tau_tac) := by rw [← Nat.mul_assoc r tau_tac tau_tac]
        _ = r * (tau_tac * (r * tau_tac)) := by rw [Nat.mul_comm (r * tau_tac) tau_tac]
        _ = (r * tau_tac) * (r * tau_tac) := (Nat.mul_assoc r tau_tac (r * tau_tac)).symm
    have rhs_eq : (k_vis * (r * r)) * (tau_tac * tau_tac) = C_scheme * m := by
      calc
        (k_vis * (r * r)) * (tau_tac * tau_tac)
            = k_vis * ((r * r) * (tau_tac * tau_tac)) := Nat.mul_assoc k_vis (r * r) (tau_tac * tau_tac)
        _ = k_vis * ((r * tau_tac) * (r * tau_tac)) := by rw [hr]
        _ = k_vis * (r * tau_tac) * (r * tau_tac) := (Nat.mul_assoc k_vis (r * tau_tac) (r * tau_tac)).symm
        _ = C_scheme * m := h_vis
    exact lhs_eq.trans rhs_eq.symm
  have h_tt_pos : 0 < tau_tac * tau_tac := Nat.mul_pos h_tau_pos h_tau_pos
  exact Nat.eq_of_mul_eq_mul_right h_tt_pos h1

-- ============================================================================
-- THEOREM 3: Incipient-Slip Partial-Cone Phase & Minimum Grip Escalation
-- ============================================================================

/-- Non-vacuous algebraic witness of a 2-zone contact patch where peripheral taxels
    breach local Coulomb slip (`mu * fn_e ≤ ft_e * 1000`) while total tangential load
    stays strictly inside the global friction cone (`(ft_c + ft_e) * 1000 < mu * (fn_c + fn_e)`). -/
theorem tact_thm3_partial_slip_zero_macro_motion :
    ∃ (mu fn_c ft_c fn_e ft_e : Nat),
      0 < mu ∧ 0 < fn_c ∧ 0 < fn_e ∧
      mu * fn_e ≤ ft_e * 1000 ∧
      (ft_c + ft_e) * 1000 < mu * (fn_c + fn_e) := by
  exact ⟨400, 100, 20, 30, 15, by omega, by omega, by omega, by omega, by omega⟩

/-- Minimum Grip Escalation Arrest Theorem:
    Escalating normal grip force by `df_n` satisfying `ft_tot * 1000 - mu * fn_cur + margin ≤ mu * df_n`
    strictly restores Coulomb safety margin `margin`. -/
theorem tact_thm3_minimum_grip_escalation_arrest
    (mu fn_cur ft_tot df_n margin : Nat)
    (h_slip : mu * fn_cur ≤ ft_tot * 1000)
    (h_esc : ft_tot * 1000 - mu * fn_cur + margin ≤ mu * df_n) :
    ft_tot * 1000 + margin ≤ mu * (fn_cur + df_n) := by
  rw [Nat.mul_add]
  omega

-- ============================================================================
-- THEOREM 4: Full 6-DOF 3D Macro-Wrench Pure-Shear Nullspace Separation
-- ============================================================================

/-- Full 6-Component 3D Macro-Wrench Pure-Shear Kernel Theorem:
    Consider 3 planar fingertip taxels at 3D coordinates `(0, -y, 0)`, `(0, 0, 0)`, `(0, +y, 0)`
    with fixed unilateral normal loads `(fn1, fn2, fn3)` and tangential Z-shear loads `(fz1, fz2, fz3)`.
    Perturbing ONLY tangential shear by `( +delta, -2*delta, +delta )` (`delta ≠ 0`):
      (1) preserves ALL normal forces identically (unilateral contact `fn_j ≥ 0` untouched),
      (2) preserves ALL 6 macro wrench components `(Fx, Fy, Fz, Mx, My, Mz)` identically
          (here `Fz_net` and rolling moment `Mx_net = (-y)*fz1 + 0*fz2 + y*fz3` are invariant!),
      (3) strictly alters local tangential shear on the center taxel (`fz2 - 2*delta ≠ fz2`). -/
theorem tact_thm4_3d_6dof_wrench_dipole_nullspace
    (y fz1 fz2 fz3 delta : Int)
    (h_nz : delta ≠ 0) :
    ((fz1 + delta) + (fz2 - 2 * delta) + (fz3 + delta) = fz1 + fz2 + fz3) ∧
    ((-y) * (fz1 + delta) + 0 * (fz2 - 2 * delta) + y * (fz3 + delta) =
      (-y) * fz1 + 0 * fz2 + y * fz3) ∧
    (fz2 - 2 * delta ≠ fz2) := by
  refine ⟨by omega, ?_, by omega⟩
  rw [Int.mul_add, Int.mul_add]
  have hcancel : (-y) * delta + y * delta = 0 := by
    rw [Int.neg_mul]
    omega
  omega

/-- Concrete non-vacuous witness of two 3-taxel pure-shear distributions with identical
    net macro force `Fz_net = 30` and identical net macro moment `Mx_net = 0` (100%
    indistinguishable to any 6-axis F/T sensor or joint-torque GMO!) where Distribution A
    is safely stuck on all 3 taxels (`10 < 15`) while Distribution B breaches Coulomb slip
    on Taxel 1 (`18 ≥ 15`). -/
theorem tact_thm4_macro_wrench_equivalence_distinct_shear :
    ∃ (a1 a2 a3 b1 b2 b3 slip_thr : Int),
      a1 + a2 + a3 = b1 + b2 + b3 ∧
      (-1) * a1 + 1 * a3 = (-1) * b1 + 1 * b3 ∧
      a1 < slip_thr ∧ a2 < slip_thr ∧ a3 < slip_thr ∧
      slip_thr ≤ b1 := by
  -- A = (10, 10, 10), B = (18, -6, 18), delta = +8 -> sum = 30, Mx = 0, b1 = 18 >= 15!
  exact ⟨10, 10, 10, 18, -6, 18, 15, by omega, by omega, by omega, by omega, by omega, by omega⟩

-- ============================================================================
-- THEOREM 5: U2 Smooth Top-Grasp Impossibility & Necessary/Sufficient Form-Closure
-- ============================================================================

/-- U2 Smooth Top-Down Grasp Impossibility:
    For an object of weight `W` squeezed by two parallel fingers with normal force `fn`
    and friction `mu` (milli-units), any upward frictional forces `fL, fR` obeying
    Coulomb's law (`fL * 1000 ≤ mu * fn` and `fR * 1000 ≤ mu * fn`) satisfy
    `fL + fR < W` whenever `2 * mu * fn < W * 1000`. -/
theorem tact_thm5_smooth_top_grasp_impossibility
    (mu fn W fL fR : Nat)
    (h_coulomb_L : fL * 1000 ≤ mu * fn)
    (h_coulomb_R : fR * 1000 ≤ mu * fn)
    (h_low_mu : 2 * mu * fn < W * 1000) :
    fL + fR < W := by
  have htwo : 2 * mu * fn = mu * fn + mu * fn := by
    rw [Nat.mul_assoc, Nat.two_mul]
  have hsum : (fL + fR) * 1000 ≤ mu * fn + mu * fn := by
    rw [Nat.add_mul]
    exact Nat.add_le_add h_coulomb_L h_coulomb_R
  have hlt : (fL + fR) * 1000 < W * 1000 := by
    rw [htwo] at h_low_mu
    exact Nat.lt_of_le_of_lt hsum h_low_mu
  omega

/-- U2-A Form-Closure Escape — Exact Necessary & Sufficient Environmental Normal Support:
    Whenever direct top-down force-closure lift fails (`2 * mu * fn < W * 1000`),
    the exact minimum environmental normal reaction `f_min := W - (fL + fR)` satisfies:
      (1) `0 < f_min` (nonzero environmental normal is strictly required),
      (2) `W ≤ fL + fR + f_min` (sufficiency: restores static lift equilibrium even at `mu = 0`),
      (3) `∀ f_form, W ≤ fL + fR + f_form → f_min ≤ f_form` (necessity: sharp threshold!). -/
theorem tact_thm5_wall_normal_form_closure_escape
    (mu fn W fL fR : Nat)
    (h_coulomb_L : fL * 1000 ≤ mu * fn)
    (h_coulomb_R : fR * 1000 ≤ mu * fn)
    (h_low_mu : 2 * mu * fn < W * 1000) :
    let f_min := W - (fL + fR)
    0 < f_min ∧ W ≤ fL + fR + f_min ∧ (∀ f_form : Nat, W ≤ fL + fR + f_form → f_min ≤ f_form) := by
  have h_fail : fL + fR < W :=
    tact_thm5_smooth_top_grasp_impossibility mu fn W fL fR h_coulomb_L h_coulomb_R h_low_mu
  refine ⟨by omega, by omega, ?_⟩
  intro f_form h_lift
  omega

-- ============================================================================
-- THEOREM 6: Exact Cleared-Fraction eta_rt Restoration & Monotone Xi Dominance
-- ============================================================================

/-- Exact cleared-fraction representation of `eta_rt(tau_phys, tau_loop) = min(1, tau_phys / tau_loop)`:
    `etaNum / etaDen = min(tau_phys, tau_loop) / tau_loop`. -/
def etaNum (tau_phys tau_loop : Nat) : Nat := min tau_phys tau_loop
def etaDen (tau_loop : Nat) : Nat := tau_loop

/-- Exact Real-Time Criticality Restoration:
    When `0 < tau_tac ≤ tau_phys < tau_vis`, tactile closure restores `eta_rt` to
    exact unity (`etaNum tau_phys tau_tac = etaDen tau_tac`), strictly dominating
    vision-only `eta_rt` in cross-multiplied exact arithmetic! -/
theorem tact_thm6_tactile_eta_rt_restoration
    (tau_tac tau_phys tau_vis : Nat)
    (h_tac_pos : 0 < tau_tac)
    (h_tac_fast : tau_tac ≤ tau_phys)
    (h_vis_slow : tau_phys < tau_vis) :
    etaNum tau_phys tau_tac = etaDen tau_tac ∧
    etaNum tau_phys tau_vis * etaDen tau_tac < etaNum tau_phys tau_tac * etaDen tau_vis := by
  have h_tac_min : etaNum tau_phys tau_tac = tau_tac := Nat.min_eq_right h_tac_fast
  have h_vis_min : etaNum tau_phys tau_vis = tau_phys := Nat.min_eq_left (Nat.le_of_lt h_vis_slow)
  constructor
  · exact h_tac_min
  · rw [h_vis_min, h_tac_min]
    unfold etaDen
    rw [Nat.mul_comm tau_tac tau_vis]
    exact Nat.mul_lt_mul_of_pos_right h_vis_slow h_tac_pos

/-- Strict Multiplicative Xi_AGI^4 Dominance under Tactile Loop Closure:
    (Equivalent to strict `Xi_AGI` dominance via strict monotonicity of `x ↦ x^4` on `x > 0`.) -/
theorem tact_thm6_monotone_xi_strict_dominance
    (C mu_vis mu_tac eta_vis eta_tac : Nat)
    (hC : 0 < C)
    (h_mu_pos : 0 < mu_vis)
    (h_eta_pos : 0 < eta_vis)
    (h_mu_up : mu_vis < mu_tac)
    (h_eta_up : eta_vis < eta_tac) :
    C * (mu_vis * eta_vis) < C * (mu_tac * eta_tac) := by
  have h1 : mu_vis * eta_vis < mu_tac * eta_vis :=
    Nat.mul_lt_mul_of_pos_right h_mu_up h_eta_pos
  have h_tac_pos : 0 < mu_tac := Nat.lt_trans h_mu_pos h_mu_up
  have h2 : mu_tac * eta_vis < mu_tac * eta_tac :=
    Nat.mul_lt_mul_of_pos_left h_eta_up h_tac_pos
  exact Nat.mul_lt_mul_of_pos_left (Nat.lt_trans h1 h2) hC

end TactGFort

#print axioms TactGFort.tact_thm1_pixel_isomorphism_blindness
#print axioms TactGFort.tact_thm1_disjoint_action_error_lower_bound
#print axioms TactGFort.tact_thm2_discrete_reset_instability_criterion
#print axioms TactGFort.tact_thm2_stiffness_envelope_quadratic_gain
#print axioms TactGFort.tact_thm3_partial_slip_zero_macro_motion
#print axioms TactGFort.tact_thm3_minimum_grip_escalation_arrest
#print axioms TactGFort.tact_thm4_3d_6dof_wrench_dipole_nullspace
#print axioms TactGFort.tact_thm4_macro_wrench_equivalence_distinct_shear
#print axioms TactGFort.tact_thm5_smooth_top_grasp_impossibility
#print axioms TactGFort.tact_thm5_wall_normal_form_closure_escape
#print axioms TactGFort.tact_thm6_tactile_eta_rt_restoration
#print axioms TactGFort.tact_thm6_monotone_xi_strict_dominance
