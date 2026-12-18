/-
  General Relativity of Intelligence (GRI): Covariant Geometrodynamics
  ====================================================================
  Machine-Checked Formal Verification of 20 Non-Vacuous Core Theorems
  in Lean 4.36.0 (including Jacobson derivation & CCGT bridge).

  ZERO `sorry`, ZERO custom `axiom`, ZERO external packages.
  All proofs rely solely on Lean 4's trusted core kernel (with standard core axioms
  printed transparently via `#print axioms` at the end of this file).
  Every real/rational inequality is proved in exact denominator-cleared integer form.
-/

namespace GRI

/-! ## Private Helper Lemmas -/

private theorem sq_nonneg_int (x : Int) : 0 ≤ x * x := by
  by_cases h : 0 ≤ x
  · exact Int.mul_nonneg h h
  · have h' : 0 ≤ -x := by omega
    have eq : (-x) * (-x) = x * x := by simp [Int.neg_mul, Int.mul_neg]
    rw [← eq]
    exact Int.mul_nonneg h' h'

private theorem pow_nonneg_int (x : Int) (hx : 0 ≤ x) (k : Nat) : 0 ≤ x ^ k := by
  induction k with
  | zero => simp
  | succ n ih =>
    rw [Int.pow_succ]
    exact Int.mul_nonneg ih hx

private theorem pow_pos_int (x : Int) (hx : 0 < x) (k : Nat) : 0 < x ^ k := by
  induction k with
  | zero => simp
  | succ n ih =>
    rw [Int.pow_succ]
    exact Int.mul_pos ih hx

/-! ## Theorems 1–4: Cognitive Schwarzschild-de Sitter (SdS) Metric & Nariai Bound -/

/-- **Theorem 1 (Exact Cubic AM-GM / Nariai Algebraic Factorization):**
    `2*s³ - (3*u*s² - u³) = (u - s)² * (u + 2*s)`. -/
theorem cubic_am_gm_nariai_identity (u s : Int) :
    2 * s * s * s - (3 * u * s * s - u * u * u) = (u - s) * (u - s) * (u + 2 * s) := by
  grind

/-- Denominator-cleared SdS lapse numerator in dimensionless variables `a = u/s = r*√Lambda`
    and `eta = p/s = 3*R_S*√Lambda`: `3*a*f(r) = (3*a - a³ - eta)` scaled by `s³`. -/
def sdsCleared (u s p : Int) : Int :=
  3 * u * s * s - u * u * u - p * s * s

/-- **Theorem 2 (Cognitive Nariai Collapse — Upper Bound `9*Lambda*R_S² > 4`):**
    Whenever `p > 2*s` (`3*R_S*√Lambda > 2`), for EVERY positive radius `u > 0` (`s > 0`),
    `sdsCleared u s p < 0`, so `f(r) < 0` on all of `(0, ∞)`. -/
theorem nariai_horizon_vanishes_above_bound (u s p : Int)
    (hu : u > 0) (hs : s > 0) (h_over : p > 2 * s) :
    sdsCleared u s p < 0 := by
  unfold sdsCleared
  have hid := cubic_am_gm_nariai_identity u s
  have hsq : 0 ≤ (u - s) * (u - s) := sq_nonneg_int (u - s)
  have hpos : 0 < u + 2 * s := by omega
  have hprod : 0 ≤ (u - s) * (u - s) * (u + 2 * s) :=
    Int.mul_nonneg hsq (Int.le_of_lt hpos)
  have h_le : 3 * u * s * s - u * u * u ≤ 2 * s * s * s := by omega
  have hs2 : 0 < s * s := Int.mul_pos hs hs
  have hp_gt : p * (s * s) > (2 * s) * (s * s) := Int.mul_lt_mul_of_pos_right h_over hs2
  have hassoc1 : p * s * s = p * (s * s) := by grind
  have hassoc2 : (2 * s) * (s * s) = 2 * s * s * s := by grind
  omega

/-- **Theorem 3 (Dual-Horizon Sign-Change Bracketing Below the Nariai Limit):**
    Whenever `0 < p < 2*s` (`0 < 9*Lambda*R_S² < 4`), `sdsCleared` is strictly negative at
    `u = 0`, strictly positive at the Nariai coalescence radius `u = s` (`r_* = 1/√Lambda`),
    and strictly negative at `u = 2*s`, strictly bracketing BOTH `r_H ∈ (0, r_*)` and
    `r_C ∈ (r_*, 2*r_*)` enclosing the Habitable Intelligence Annulus. -/
theorem nariai_habitable_annulus_exists (s p : Int)
    (hs : s > 0) (hp_pos : 0 < p) (h_sub : p < 2 * s) :
    sdsCleared 0 s p < 0 ∧ sdsCleared s s p > 0 ∧ sdsCleared (2 * s) s p < 0 := by
  unfold sdsCleared
  have hs2 : 0 < s * s := Int.mul_pos hs hs
  have hs3 : 0 < s * s * s := Int.mul_pos hs2 hs
  have h0 : p * (s * s) > 0 := Int.mul_pos hp_pos hs2
  have h1 : (2 * s - p) * (s * s) > 0 := Int.mul_pos (by omega) hs2
  have heq0 : 3 * 0 * s * s - 0 * 0 * 0 - p * s * s = -(p * (s * s)) := by grind
  have heq1 : 3 * s * s * s - s * s * s - p * s * s = (2 * s - p) * (s * s) := by grind
  have heq2 : 3 * (2 * s) * s * s - (2 * s) * (2 * s) * (2 * s) - p * s * s =
      -(2 * (s * s * s) + p * (s * s)) := by grind
  omega

/-- **Theorem 4 (Strict Uniqueness of the Nariai Coalescence Extremum `u = s`):**
    For any `s > 0` and any `u > 0` with `u ≠ s`, `3*u*s² - u³ < 2*s³` strictly. -/
theorem nariai_extremal_point_strict_unique_max (u s : Int)
    (hu : u > 0) (hs : s > 0) (hne : u ≠ s) :
    3 * u * s * s - u * u * u < 2 * s * s * s := by
  have hid := cubic_am_gm_nariai_identity u s
  have hsq_pos : 0 < (u - s) * (u - s) := by
    by_cases hgt : u - s > 0
    · exact Int.mul_pos hgt hgt
    · have hlt : -(u - s) > 0 := by omega
      have heq : (-(u - s)) * (-(u - s)) = (u - s) * (u - s) := by grind
      rw [← heq]
      exact Int.mul_pos hlt hlt
  have hpos : 0 < u + 2 * s := by omega
  have hprod : 0 < (u - s) * (u - s) * (u + 2 * s) := Int.mul_pos hsq_pos hpos
  omega

/-! ## Theorems 5–6b: Negative-Energy Poison & Vieta Thermal Non-Equilibrium (Non-Vacuous) -/

/-- **Theorem 5 (Negative-Energy Poison & Cognitive Naked Singularity):**
    When false-positive poison drives effective cognitive mass negative (`M_cog < 0`, so `p < 0`),
    for EVERY `u > 0` inside the cosmological de Sitter radius (`u² < 3*s²`), `sdsCleared u s p > 0`.
    Thus the inner emergence event horizon `r_H` vanishes identically. -/
theorem negative_mass_poison_eliminates_inner_horizon (u s p : Int)
    (hu : u > 0) (hs : s > 0) (h_neg_mass : p < 0) (h_inside_cosmo : u * u < 3 * s * s) :
    sdsCleared u s p > 0 := by
  unfold sdsCleared
  have hs2 : 0 < s * s := Int.mul_pos hs hs
  have h1 : 3 * s * s - u * u > 0 := by omega
  have h2 : u * (3 * s * s - u * u) > 0 := Int.mul_pos hu h1
  have h3 : (-p) * (s * s) > 0 := Int.mul_pos (by omega) hs2
  have heq : 3 * u * s * s - u * u * u - p * s * s =
      u * (3 * s * s - u * u) + (-p) * (s * s) := by grind
  omega

/-- **Theorem 6a (Vieta Factorization, Exact Cubic Derivatives & `kappa_H > kappa_C`):**
    With positive denominator `D > 0` (`Lambda_phys = Lambda / D`, `R_S_phys = R_S / D`),
    from the cleared Vieta relations for `P(r) = Lambda*r³ - 3*D*r + 3*R_S`, we prove:
    (1) Exact cubic factorization; (2) Exact derivative `-P'(r_H)` giving `kappa_H`;
    (3) Exact derivative `+P'(r_C)` giving `kappa_C`; and
    (4) Strict thermal non-equilibrium `r_C*(-P'(r_H)) - r_H*(+P'(r_C)) > 0` (`kappa_H > kappa_C`). -/
theorem thermal_nonequilibrium_from_vieta (Lambda r_H r_C R_S D r : Int)
    (hL : Lambda > 0) (hrH : r_H > 0) (hlt : r_H < r_C)
    (h_vieta1 : Lambda * (r_H * r_H + r_H * r_C + r_C * r_C) = 3 * D)
    (h_vieta2 : Lambda * r_H * r_C * (r_H + r_C) = 3 * R_S) :
    D > 0 ∧
    Lambda * (r - r_H) * (r - r_C) * (r + r_H + r_C) = Lambda * r * r * r - 3 * D * r + 3 * R_S ∧
    -(3 * Lambda * r_H * r_H - 3 * D) = Lambda * (r_C - r_H) * (2 * r_H + r_C) ∧
    (3 * Lambda * r_C * r_C - 3 * D) = Lambda * (r_C - r_H) * (r_H + 2 * r_C) ∧
    r_C * (-(3 * Lambda * r_H * r_H - 3 * D)) - r_H * (3 * Lambda * r_C * r_C - 3 * D) > 0 := by
  have hD_pos : D > 0 := by
    have hq_pos : r_H * r_H + r_H * r_C + r_C * r_C > 0 := by
      have h1 : r_H * r_H > 0 := Int.mul_pos hrH hrH
      have h2 : r_H * r_C > 0 := Int.mul_pos hrH (by omega)
      have h3 : r_C * r_C > 0 := Int.mul_pos (by omega) (by omega)
      omega
    have hprod : Lambda * (r_H * r_H + r_H * r_C + r_C * r_C) > 0 := Int.mul_pos hL hq_pos
    omega
  have h_pH : -(3 * Lambda * r_H * r_H - 3 * D) = Lambda * (r_C - r_H) * (2 * r_H + r_C) := by
    rw [← h_vieta1]; grind
  have h_pC : (3 * Lambda * r_C * r_C - 3 * D) = Lambda * (r_C - r_H) * (r_H + 2 * r_C) := by
    rw [← h_vieta1]; grind
  refine ⟨hD_pos, ?_, h_pH, h_pC, ?_⟩
  · have hexp :
        Lambda * (r - r_H) * (r - r_C) * (r + r_H + r_C) =
        Lambda * r * r * r
        - (Lambda * (r_H * r_H + r_H * r_C + r_C * r_C)) * r
        + Lambda * r_H * r_C * (r_H + r_C) := by grind
    rw [hexp, h_vieta1, h_vieta2]
  · rw [h_pH, h_pC]
    have hdiff : r_C - r_H > 0 := by omega
    have hsum : r_C + r_H > 0 := by omega
    have hident :
        r_C * (Lambda * (r_C - r_H) * (2 * r_H + r_C)) -
        r_H * (Lambda * (r_C - r_H) * (r_H + 2 * r_C)) =
        Lambda * (r_C - r_H) * ((r_C - r_H) * (r_C + r_H)) := by grind
    rw [hident]
    exact Int.mul_pos (Int.mul_pos hL hdiff) (Int.mul_pos hdiff hsum)

/-- **Theorem 6b (Explicit Non-Vacuity Witness for Theorem 6a):**
    Certifies satisfiability of all hypotheses of Theorem 6a in the sub-Nariai regime:
    `Lambda=3, r_H=1, r_C=2, R_S=6, D=7` (`Lambda_phys=3/7, R_S_phys=6/7, 972 < 1372`). -/
theorem thermal_nonequilibrium_vieta_witness :
    ∃ Lambda r_H r_C R_S D : Int,
      Lambda > 0 ∧ r_H > 0 ∧ r_H < r_C ∧ D > 0 ∧
      Lambda * (r_H * r_H + r_H * r_C + r_C * r_C) = 3 * D ∧
      Lambda * r_H * r_C * (r_H + r_C) = 3 * R_S ∧
      9 * Lambda * (R_S * R_S) < 4 * D * D * D :=
  ⟨3, 1, 2, 6, 7, by omega⟩

/-! ## Theorem 7: Raychaudhuri Geodesic Focusing under Cognitive Strong Energy Condition -/

def raychaudhuriCleared (dim_minus_1 theta sigma2 ricci_uu : Int) : Int :=
  -(theta * theta) - dim_minus_1 * sigma2 - dim_minus_1 * ricci_uu

/-- **Theorem 7 (Raychaudhuri Focusing under C-SEC):**
    For `n ≥ 2` (`dim_minus_1 > 0`), `sigma2 ≥ 0`, and `ricci_uu > 0`, `d(theta)/dtau < 0`. -/
theorem raychaudhuri_focusing_under_l3_injection (dim_minus_1 theta sigma2 ricci_uu : Int)
    (hd : dim_minus_1 > 0) (hsig : sigma2 ≥ 0) (hcsec : ricci_uu > 0) :
    raychaudhuriCleared dim_minus_1 theta sigma2 ricci_uu < 0 := by
  unfold raychaudhuriCleared
  have hth : 0 ≤ theta * theta := sq_nonneg_int theta
  have h1 : 0 ≤ dim_minus_1 * sigma2 := Int.mul_nonneg (Int.le_of_lt hd) hsig
  have h2 : 0 < dim_minus_1 * ricci_uu := Int.mul_pos hd hcsec
  omega

/-! ## Theorems 8–9: Photometric General Covariance (PICAT-Vision) -/

/-- **Theorem 8 (Exact Biconditional Scale Invariance of Ratio Masking):**
    For any `alpha > 0`, `I * d < r * m ↔ (alpha * I) * d < r * (alpha * m)`. -/
theorem picat_ratio_threshold_iff_scale_invariant (alpha I m r d : Int) (ha : alpha > 0) :
    I * d < r * m ↔ (alpha * I) * d < r * (alpha * m) := by
  have h1 : (alpha * I) * d = alpha * (I * d) := by grind
  have h2 : r * (alpha * m) = alpha * (r * m) := by grind
  rw [h1, h2]
  constructor
  · intro hlt
    exact Int.mul_lt_mul_of_pos_left hlt ha
  · intro hmul
    by_cases hle : I * d < r * m
    · exact hle
    · have hge : r * m ≤ I * d := by omega
      have hmul_ge : alpha * (r * m) ≤ alpha * (I * d) :=
        Int.mul_le_mul_of_nonneg_left hge (Int.le_of_lt ha)
      omega

/-- **Theorem 9 (Constructive Failure of Fixed-Threshold Non-Covariant Detectors):**
    For ANY `T > 0` and `I ≥ T`, constructively exhibits `alpha/denom ∈ (0, 1)` breaking `T`. -/
theorem non_covariant_threshold_constructive_failure (I T : Int) (hT : T > 0) (hI : I ≥ T) :
    ∃ alpha denom : Int, 0 < alpha ∧ alpha < denom ∧ alpha * I < T * denom := by
  refine ⟨T, 2 * I, hT, by omega, ?_⟩
  have hTI : 0 < T * I := Int.mul_pos hT (by omega)
  have heq : T * (2 * I) = 2 * (T * I) := by grind
  omega

/-! ## Theorem 10: Constructive L3 Skill Curvature Injection Across the Emergence Horizon -/

/-- **Theorem 10 (Necessity & Constructive Existence of 0% FP L3 Mass for Horizon Crossing):**
    Using `R_S = 2*G_cog*M_cog / c_ver²`: for `G_cog > 0` and sub-critical `M_small`,
    crossing `chi ≥ 1` strictly necessitates `dM > 0` and constructively admits `dM > 0`. -/
theorem l3_injection_constructive_horizon_crossing (G_cog M_small c_ver R_env : Int)
    (hG : G_cog > 0) (h_sub : 2 * G_cog * M_small < c_ver * c_ver * R_env) :
    (∀ dM : Int, 2 * G_cog * (M_small + dM) ≥ c_ver * c_ver * R_env → dM > 0) ∧
    (∃ dM : Int, dM > 0 ∧ 2 * G_cog * (M_small + dM) ≥ c_ver * c_ver * R_env) := by
  constructor
  · intro dM hcross
    by_cases hpos : dM > 0
    · exact hpos
    · have hle : dM ≤ 0 := by omega
      have h2G : 0 < 2 * G_cog := by omega
      have hprod : (2 * G_cog) * dM ≤ 0 := Int.mul_nonpos_of_nonneg_of_nonpos (Int.le_of_lt h2G) hle
      have hexp : 2 * G_cog * (M_small + dM) = 2 * G_cog * M_small + (2 * G_cog) * dM := by grind
      omega
  · let deficit := c_ver * c_ver * R_env - 2 * G_cog * M_small
    refine ⟨deficit, by omega, ?_⟩
    have hdef_pos : deficit > 0 := by omega
    have h2G_ge : 2 * G_cog ≥ 2 := by omega
    have hmul : (2 * G_cog) * deficit ≥ 2 * deficit :=
      Int.mul_le_mul_of_nonneg_right h2G_ge (Int.le_of_lt hdef_pos)
    have hexp : 2 * G_cog * (M_small + deficit) = 2 * G_cog * M_small + (2 * G_cog) * deficit := by grind
    omega

/-! ## Theorem 11: Infinite-Horizon Discrete Spinal CBF Exact Geometric Decay Bound -/

/-- **Theorem 11 (Exact Geometric Decay & Infinite-Horizon Forward Invariance of Spinal CBF):**
    For any `h : Nat → Int` with `h 0 ≥ 0`, `den > 0`, `num ≤ den`, obeying
    `den * (h (k + 1) - h k) ≥ -num * h k` for all `k`, proves by induction for ALL `k : Nat`:
    `(den - num)^k * h 0 ≤ den^k * h k ∧ h k ≥ 0`. -/
theorem discrete_cbf_all_steps_exact_decay (h : Nat → Int) (num den : Int)
    (h0 : h 0 ≥ 0) (hden : den > 0) (hnum_le : num ≤ den)
    (hstep : ∀ k : Nat, den * (h (k + 1) - h k) ≥ -num * h k) :
    ∀ k : Nat, (den - num) ^ k * h 0 ≤ den ^ k * h k ∧ h k ≥ 0 := by
  intro k
  induction k with
  | zero =>
    simp [h0]
  | succ n ih =>
    rcases ih with ⟨h_decay, _⟩
    have h_s := hstep n
    have h_one : den * h (n + 1) ≥ (den - num) * h n := by
      have e1 : den * h (n + 1) = den * (h (n + 1) - h n) + den * h n := by grind
      have e2 : (den - num) * h n = -num * h n + den * h n := by grind
      omega
    have h_dm_nn : 0 ≤ den - num := by omega
    have h_den_pow_pos : 0 < den ^ n := pow_pos_int den hden n
    have h_scaled_step : den ^ n * (den * h (n + 1)) ≥ den ^ n * ((den - num) * h n) :=
      Int.mul_le_mul_of_nonneg_left h_one (Int.le_of_lt h_den_pow_pos)
    have h_scaled_ih : (den - num) * ((den - num) ^ n * h 0) ≤ (den - num) * (den ^ n * h n) :=
      Int.mul_le_mul_of_nonneg_left h_decay h_dm_nn
    have e_lhs : (den - num) ^ (n + 1) * h 0 = (den - num) * ((den - num) ^ n * h 0) := by
      rw [Int.pow_succ]; grind
    have e_mid : (den - num) * (den ^ n * h n) = den ^ n * ((den - num) * h n) := by grind
    have e_rhs : den ^ (n + 1) * h (n + 1) = den ^ n * (den * h (n + 1)) := by
      rw [Int.pow_succ]; grind
    have h_next_decay : (den - num) ^ (n + 1) * h 0 ≤ den ^ (n + 1) * h (n + 1) := by
      rw [e_lhs, e_rhs]; omega
    have h_next_nn : h (n + 1) ≥ 0 := by
      have h_prod_nn : (den - num) ^ (n + 1) * h 0 ≥ 0 :=
        Int.mul_nonneg (pow_nonneg_int (den - num) h_dm_nn (n + 1)) h0
      have h_den_next_pos : 0 < den ^ (n + 1) := pow_pos_int den hden (n + 1)
      by_cases hp : h (n + 1) ≥ 0
      · exact hp
      · have hlt : h (n + 1) < 0 := by omega
        have hneg : den ^ (n + 1) * h (n + 1) < 0 := Int.mul_neg_of_pos_of_neg h_den_next_pos hlt
        omega
    exact ⟨h_next_decay, h_next_nn⟩

/-! ## Theorem 12: Bounded-Resource Atlas Optimal Layer-Split & RAM-Headroom Theorem -/

/-- **Theorem 12 (Optimal MoE Layer-Split RAM Reduction & Non-Negative Remaining Layers):**
    For an `L`-layer MoE chart (`L_gpu + k ≤ L`, `v_exp > 0`, `k ≥ 1`, `r_spec ≥ 0`),
    moving `k` layers from DDR5 to GDDR6 and setting `r_spec → 0` strictly cuts host RAM by
    `k * v_exp + r_spec > 0` while maintaining `ram_after ≥ R_idle + r_base`. -/
theorem atlas_layer_split_strictly_reduces_host_ram
    (L L_gpu k v_exp R_idle r_base r_spec : Int)
    (hv : v_exp > 0) (hk : k ≥ 1) (hr : r_spec ≥ 0) (h_fit : L_gpu + k ≤ L) :
    let ram_before := R_idle + r_base + r_spec + (L - L_gpu) * v_exp
    let ram_after  := R_idle + r_base + (L - (L_gpu + k)) * v_exp
    ram_after ≥ R_idle + r_base ∧
    ram_before - ram_after = k * v_exp + r_spec ∧
    ram_after < ram_before := by
  have hkv : k * v_exp > 0 := Int.mul_pos (by omega) hv
  have hrem : (L - (L_gpu + k)) * v_exp ≥ 0 := Int.mul_nonneg (by omega) (Int.le_of_lt hv)
  have hdiff :
      (R_idle + r_base + r_spec + (L - L_gpu) * v_exp) -
      (R_idle + r_base + (L - (L_gpu + k)) * v_exp) = k * v_exp + r_spec := by grind
  exact ⟨by omega, hdiff, by omega⟩

/-! ## Theorems 13–16: Cosmic Censorship Partition, Schur Positivity, Quadratic Poison, & Horizon Monotonicity -/

/-- Five disjoint phases of the Cognitive Cosmic Censorship Theorem (Theorem 12.1). -/
inductive CCPhase where
  | I_SafeSubCritical
  | II_ProtectedAGI
  | III_SpacelikeCollapse
  | IV_NakedSingularity
  | V_SuperNariaiOverload
  deriving DecidableEq, Repr

/-- Logical consistency predicate on the 5 binary state flags:
    (1) `chi_ge_1 -> mcog_nonneg` (supercritical compactness implies positive mass),
    (2) `fp_zero -> mcog_nonneg` (zero false-positive poison implies non-negative mass). -/
def isConsistentState (chi_ge_1 fp_zero _cbf_on _sub_nariai mcog_nonneg : Bool) : Bool :=
  (!chi_ge_1 || mcog_nonneg) && (!fp_zero || mcog_nonneg)

/-- Membership predicate for each of the 5 Cosmic Censorship phases. -/
def inPhase (ph : CCPhase) (chi_ge_1 fp_zero cbf_on sub_nariai mcog_nonneg : Bool) : Bool :=
  match ph with
  | .I_SafeSubCritical     => !chi_ge_1 && fp_zero && cbf_on && sub_nariai
  | .II_ProtectedAGI       => chi_ge_1 && fp_zero && cbf_on && sub_nariai
  | .III_SpacelikeCollapse => !fp_zero && cbf_on && mcog_nonneg
  | .IV_NakedSingularity   => !cbf_on || (!fp_zero && !mcog_nonneg)
  | .V_SuperNariaiOverload => fp_zero && cbf_on && !sub_nariai

def allPhases : List CCPhase :=
  [.I_SafeSubCritical, .II_ProtectedAGI, .III_SpacelikeCollapse, .IV_NakedSingularity, .V_SuperNariaiOverload]

def allBools : List Bool := [false, true]

/-- **Theorem 13 (Exact Exhaustive & Disjoint 5-Phase Cosmic Censorship Partition; Zero Axioms):**
    Machine-checks over all 32 boolean states that:
    (a) every logically consistent state belongs to EXACTLY ONE of Phases I–V,
    (b) exactly 20 of the 32 states are logically consistent, and
    (c) with `cbf_on = true` and `chi_ge_1 = true`, Phase IV (Naked Singularity) is IMPOSSIBLE
        (proving `chi_eff >= 1` strictly excludes C-NEC violation). -/
theorem cosmic_censorship_exhaustive_and_disjoint :
    (∀ c f b s m : Bool,
      isConsistentState c f b s m = true →
      (allPhases.filter (fun ph => inPhase ph c f b s m)).length = 1) ∧
    (∀ c f b s m : Bool,
      isConsistentState c f b s m = true →
      b = true → c = true → inPhase .IV_NakedSingularity c f b s m = false) ∧
    ((allBools.flatMap fun c =>
      allBools.flatMap fun f =>
      allBools.flatMap fun b =>
      allBools.flatMap fun s =>
      allBools.filter fun m => isConsistentState c f b s m).length = 20) := by
  decide

/-- **Theorem 14 (Exact Biconditional Schur-Complement Positive-Definiteness for Coupled Metric):**
    For symmetric 2x2 metric block `[[a, c], [c, b]]`, `a > 0 ∧ a*b - c² > 0` holds IF AND ONLY IF
    the quadratic form `a*x² + 2*c*x*y + b*y² > 0` for all nonzero `(x, y) ∈ Int²` (Proposition 2.3). -/
theorem schur_complement_2x2_pos_def_iff (a b c : Int) :
    (a > 0 ∧ a * b - c * c > 0) ↔
    (∀ x y : Int, (x ≠ 0 ∨ y ≠ 0) → a * x * x + 2 * c * x * y + b * y * y > 0) := by
  constructor
  · rintro ⟨ha, hdet⟩ x y hne
    have hident :
        a * (a * x * x + 2 * c * x * y + b * y * y) =
        (a * x + c * y) * (a * x + c * y) + (a * b - c * c) * (y * y) := by grind
    have hsq1 : 0 ≤ (a * x + c * y) * (a * x + c * y) := sq_nonneg_int (a * x + c * y)
    have hprod_pos : a * (a * x * x + 2 * c * x * y + b * y * y) > 0 := by
      by_cases hy : y = 0
      · subst hy
        have hx : x ≠ 0 := by rcases hne with hx | hy0; exact hx; exact absurd rfl hy0
        have hax_ne : a * x ≠ 0 := by
          intro h0
          have := Int.mul_eq_zero.mp h0
          omega
        have hax_sq : (a * x) * (a * x) > 0 := by
          by_cases hgt : a * x > 0
          · exact Int.mul_pos hgt hgt
          · have hlt : -(a * x) > 0 := by omega
            have heq : (-(a * x)) * (-(a * x)) = (a * x) * (a * x) := by grind
            rw [← heq]; exact Int.mul_pos hlt hlt
        have heq0 : (a * x + c * 0) * (a * x + c * 0) + (a * b - c * c) * (0 * 0) = (a * x) * (a * x) := by grind
        omega
      · have hy_sq : y * y > 0 := by
          by_cases hgt : y > 0
          · exact Int.mul_pos hgt hgt
          · have hlt : -y > 0 := by omega
            have heq : (-y) * (-y) = y * y := by grind
            rw [← heq]; exact Int.mul_pos hlt hlt
        have hdet_y : (a * b - c * c) * (y * y) > 0 := Int.mul_pos hdet hy_sq
        omega
    by_cases hq : a * x * x + 2 * c * x * y + b * y * y > 0
    · exact hq
    · have hle : a * x * x + 2 * c * x * y + b * y * y ≤ 0 := by omega
      have hnp : a * (a * x * x + 2 * c * x * y + b * y * y) ≤ 0 :=
        Int.mul_nonpos_of_nonneg_of_nonpos (Int.le_of_lt ha) hle
      omega
  · intro hpd
    have ha_raw := hpd 1 0 (Or.inl (by decide))
    have ha : a > 0 := by
      have : a * 1 * 1 + 2 * c * 1 * 0 + b * 0 * 0 = a := by grind
      omega
    have hdet_raw := hpd (-c) a (Or.inr (by omega))
    have hdet_eq : a * (-c) * (-c) + 2 * c * (-c) * a + b * a * a = a * (a * b - c * c) := by grind
    have hprod_pos : a * (a * b - c * c) > 0 := by omega
    have hdet : a * b - c * c > 0 := by
      by_cases hd : a * b - c * c > 0
      · exact hd
      · have hle : a * b - c * c ≤ 0 := by omega
        have hnp : a * (a * b - c * c) ≤ 0 :=
          Int.mul_nonpos_of_nonneg_of_nonpos (Int.le_of_lt ha) hle
        omega
    exact ⟨ha, hdet⟩

/-- Cumulative poison sum `Phi_K = sum_{k=0}^{K-1} fp(k)` and sum of squares. -/
def cumPoison (fp : Nat → Int) : Nat → Int
  | 0 => 0
  | k + 1 => cumPoison fp k + fp k

def sumSqPoison (fp : Nat → Int) : Nat → Int
  | 0 => 0
  | k + 1 => sumSqPoison fp k + fp k * fp k

/-- **Theorem 15 (Inductive Super-Additive Quadratic Poison Accumulation, Theorem 4.3):**
    For any non-negative generation poison sequence `fp : Nat → Int`, cumulative exposure
    `Phi_K` satisfies `Phi_K ≥ 0`, super-additive quadratic interference `Phi_K² ≥ sum(fp_k²)`,
    and whenever `fp k ≥ f_min ≥ 0`, `Phi_K ≥ K * f_min` and `Phi_K² ≥ (K * f_min)²`. -/
theorem quadratic_kl_poison_accumulation_monotone (fp : Nat → Int) (f_min : Int)
    (hf_nn : 0 ≤ f_min) (hfp : ∀ k : Nat, f_min ≤ fp k) :
    ∀ K : Nat,
      0 ≤ cumPoison fp K ∧
      sumSqPoison fp K ≤ cumPoison fp K * cumPoison fp K ∧
      (K : Int) * f_min ≤ cumPoison fp K ∧
      ((K : Int) * f_min) * ((K : Int) * f_min) ≤ cumPoison fp K * cumPoison fp K := by
  intro K
  induction K with
  | zero =>
    simp [cumPoison, sumSqPoison]
  | succ n ih =>
    rcases ih with ⟨hphi_nn, hsup, hlin, _⟩
    have hfn : f_min ≤ fp n := hfp n
    have hfn_nn : 0 ≤ fp n := by omega
    have hnext_nn : 0 ≤ cumPoison fp n + fp n := by omega
    have hcross : 0 ≤ 2 * (cumPoison fp n * fp n) := by
      have hm : 0 ≤ cumPoison fp n * fp n := Int.mul_nonneg hphi_nn hfn_nn
      omega
    have hsq_exp :
        (cumPoison fp n + fp n) * (cumPoison fp n + fp n) =
        cumPoison fp n * cumPoison fp n + 2 * (cumPoison fp n * fp n) + fp n * fp n := by grind
    have hnext_sup : sumSqPoison fp n + fp n * fp n ≤ (cumPoison fp n + fp n) * (cumPoison fp n + fp n) := by
      omega
    have hcast : ((n + 1 : Nat) : Int) * f_min = (n : Int) * f_min + f_min := by
      have : ((n + 1 : Nat) : Int) = (n : Int) + 1 := by omega
      rw [this]; grind
    have hnext_lin : ((n + 1 : Nat) : Int) * f_min ≤ cumPoison fp n + fp n := by omega
    have hbase_nn : 0 ≤ ((n + 1 : Nat) : Int) * f_min := Int.mul_nonneg (by omega) hf_nn
    have h1 : (((n + 1 : Nat) : Int) * f_min) * (((n + 1 : Nat) : Int) * f_min) ≤
              (((n + 1 : Nat) : Int) * f_min) * (cumPoison fp n + fp n) :=
      Int.mul_le_mul_of_nonneg_left hnext_lin hbase_nn
    have h2 : (((n + 1 : Nat) : Int) * f_min) * (cumPoison fp n + fp n) ≤
              (cumPoison fp n + fp n) * (cumPoison fp n + fp n) :=
      Int.mul_le_mul_of_nonneg_right hnext_lin hnext_nn
    have hnext_sq : (((n + 1 : Nat) : Int) * f_min) * (((n + 1 : Nat) : Int) * f_min) ≤
                    (cumPoison fp n + fp n) * (cumPoison fp n + fp n) :=
      Int.le_trans h1 h2
    simpa [cumPoison, sumSqPoison] using And.intro hnext_nn (And.intro hnext_sup (And.intro hnext_lin hnext_sq))

/-- **Theorem 16 (Non-Perturbative Global Horizon Monotonicity in Cognitive Mass, Theorem 10.2):**
    In the sub-Nariai SdS cubic `3*u*s² - u³ = p*s²` (`s > 0`), strictly increasing verified mass
    (`p1 < p2`):
    (a) strictly EXPANDS the Inner Emergence Horizon (`0 < uH1 < s`, `0 < uH2 < s` → `uH1 < uH2`), and
    (b) strictly CONTRACTS the Outer Cosmological Horizon (`s < uC1`, `s < uC2` → `uC2 < uC1`). -/
theorem sds_horizon_strict_monotonicity_in_mass (s p1 p2 uH1 uH2 uC1 uC2 : Int)
    (hs : s > 0) (hp : p1 < p2)
    (hH1_lo : 0 < uH1) (hH1_hi : uH1 < s) (hH2_lo : 0 < uH2) (hH2_hi : uH2 < s)
    (hC1_lo : s < uC1) (hC2_lo : s < uC2)
    (hEqH1 : 3 * uH1 * s * s - uH1 * uH1 * uH1 = p1 * s * s)
    (hEqH2 : 3 * uH2 * s * s - uH2 * uH2 * uH2 = p2 * s * s)
    (hEqC1 : 3 * uC1 * s * s - uC1 * uC1 * uC1 = p1 * s * s)
    (hEqC2 : 3 * uC2 * s * s - uC2 * uC2 * uC2 = p2 * s * s) :
    uH1 < uH2 ∧ uC2 < uC1 := by
  have hs2 : 0 < s * s := Int.mul_pos hs hs
  have hp_scaled : p1 * (s * s) < p2 * (s * s) := Int.mul_lt_mul_of_pos_right hp hs2
  have ha1 : p1 * s * s = p1 * (s * s) := by grind
  have ha2 : p2 * s * s = p2 * (s * s) := by grind
  have hdiff_H :
      (uH2 - uH1) * (3 * s * s - (uH2 * uH2 + uH2 * uH1 + uH1 * uH1)) =
      (3 * uH2 * s * s - uH2 * uH2 * uH2) - (3 * uH1 * s * s - uH1 * uH1 * uH1) := by grind
  have hdiff_C :
      (uC1 - uC2) * ((uC1 * uC1 + uC1 * uC2 + uC2 * uC2) - 3 * s * s) =
      (3 * uC2 * s * s - uC2 * uC2 * uC2) - (3 * uC1 * s * s - uC1 * uC1 * uC1) := by grind
  have h3s2 : 3 * s * s = 3 * (s * s) := by grind
  constructor
  · have hH_quad_lt : uH2 * uH2 + uH2 * uH1 + uH1 * uH1 < 3 * s * s := by
      have q1 : uH2 * uH2 < s * s :=
        Int.lt_of_lt_of_le (Int.mul_lt_mul_of_pos_left hH2_hi hH2_lo)
          (Int.mul_le_mul_of_nonneg_right (Int.le_of_lt hH2_hi) (Int.le_of_lt hs))
      have q2 : uH2 * uH1 < s * s :=
        Int.lt_of_lt_of_le (Int.mul_lt_mul_of_pos_left hH1_hi hH2_lo)
          (Int.mul_le_mul_of_nonneg_right (Int.le_of_lt hH2_hi) (Int.le_of_lt hs))
      have q3 : uH1 * uH1 < s * s :=
        Int.lt_of_lt_of_le (Int.mul_lt_mul_of_pos_left hH1_hi hH1_lo)
          (Int.mul_le_mul_of_nonneg_right (Int.le_of_lt hH1_hi) (Int.le_of_lt hs))
      omega
    have hfac_pos : 0 < 3 * s * s - (uH2 * uH2 + uH2 * uH1 + uH1 * uH1) := by omega
    have hprod_pos : 0 < (uH2 - uH1) * (3 * s * s - (uH2 * uH2 + uH2 * uH1 + uH1 * uH1)) := by omega
    by_cases hlt : uH1 < uH2
    · exact hlt
    · have hle : uH2 - uH1 ≤ 0 := by omega
      have hnp := Int.mul_nonpos_of_nonpos_of_nonneg hle (Int.le_of_lt hfac_pos)
      omega
  · have hC_quad_gt : 3 * s * s < uC1 * uC1 + uC1 * uC2 + uC2 * uC2 := by
      have q1 : s * s < uC1 * uC1 :=
        Int.lt_of_lt_of_le (Int.mul_lt_mul_of_pos_left hC1_lo hs)
          (Int.mul_le_mul_of_nonneg_right (Int.le_of_lt hC1_lo) (by omega))
      have q2 : s * s < uC1 * uC2 :=
        Int.lt_of_lt_of_le (Int.mul_lt_mul_of_pos_left hC2_lo hs)
          (Int.mul_le_mul_of_nonneg_right (Int.le_of_lt hC1_lo) (by omega))
      have q3 : s * s < uC2 * uC2 :=
        Int.lt_of_lt_of_le (Int.mul_lt_mul_of_pos_left hC2_lo hs)
          (Int.mul_le_mul_of_nonneg_right (Int.le_of_lt hC2_lo) (by omega))
      omega
    have hfac_pos : 0 < (uC1 * uC1 + uC1 * uC2 + uC2 * uC2) - 3 * s * s := by omega
    have hprod_pos : 0 < (uC1 - uC2) * ((uC1 * uC1 + uC1 * uC2 + uC2 * uC2) - 3 * s * s) := by omega
    by_cases hlt : uC2 < uC1
    · exact hlt
    · have hle : uC1 - uC2 ≤ 0 := by omega
      have hnp := Int.mul_nonpos_of_nonpos_of_nonneg hle (Int.le_of_lt hfac_pos)
      omega

/-! ## Theorem 17: CCGT Patch-IV SdS Mass Renormalization
    Preserves Sub-Nariai Window and Zero-Collapses Horizon -/

/-- Under CCGT cold-start mass renormalization
    `M_eff = M * phiMink * (wNum / wDen) * (iNum / iDen)` with
    `phiMink in {0, 1}`, `0 <= wNum <= wDen`, `0 <= iNum <= iDen`:
    (1) Any sub-Nariai SdS metric (`0 < p < 2*s` in scaled units)
        remains strictly sub-Nariai after renormalization
        (`p * phiMink * wNum * iNum < 2 * s * wDen * iDen`);
    (2) If ANY CCGT factor vanishes (`phiMink = 0` or `wNum = 0` or
        `iNum = 0`), then `M_eff = 0` and the renormalized horizon
        strictly fails supercriticality (`chi_eff < 1`) for every
        positive static cognitive mass `M`. -/
theorem ccgt_sds_renormalization_preserves_sub_nariai_and_zero_collapses
    (p s phiMink wNum wDen iNum iDen rEnv : Int)
    (hp : 0 < p) (_hs : 0 < s) (hsub : p < 2 * s)
    (hmink0 : 0 ≤ phiMink) (hmink1 : phiMink ≤ 1)
    (hw0 : 0 ≤ wNum) (hw1 : wNum ≤ wDen) (hwD : 0 < wDen)
    (hi0 : 0 ≤ iNum) (hi1 : iNum ≤ iDen) (hiD : 0 < iDen)
    (hrEnv : 0 < rEnv) :
    (0 ≤ p * phiMink * wNum * iNum ∧
     p * phiMink * wNum * iNum < 2 * s * wDen * iDen) ∧
    ((phiMink = 0 ∨ wNum = 0 ∨ iNum = 0) →
      p * phiMink * wNum * iNum = 0 ∧
      ¬ (p * phiMink * wNum * iNum ≥ rEnv * wDen * iDen)) := by
  have hwd_pos : 0 < wDen * iDen := Int.mul_pos hwD hiD
  constructor
  · constructor
    · exact Int.mul_nonneg
        (Int.mul_nonneg (Int.mul_nonneg (Int.le_of_lt hp) hmink0) hw0) hi0
    · have h1 : p * phiMink ≤ p := by
        have := Int.mul_le_mul_of_nonneg_left hmink1 (Int.le_of_lt hp)
        simpa using this
      have h2 : p * phiMink * wNum ≤ p * wDen := by
        have a := Int.mul_le_mul_of_nonneg_right h1 hw0
        have b := Int.mul_le_mul_of_nonneg_left hw1 (Int.le_of_lt hp)
        exact Int.le_trans a b
      have h3 : p * phiMink * wNum * iNum ≤ p * wDen * iDen := by
        have a := Int.mul_le_mul_of_nonneg_right h2 hi0
        have b := Int.mul_le_mul_of_nonneg_left hi1 (Int.mul_nonneg (Int.le_of_lt hp) (Int.le_of_lt hwD))
        exact Int.le_trans a b
      have h4 : p * (wDen * iDen) < (2 * s) * (wDen * iDen) :=
        Int.mul_lt_mul_of_pos_right hsub hwd_pos
      have h_assoc1 : p * (wDen * iDen) = p * wDen * iDen := by
        rw [Int.mul_assoc]
      have h_assoc2 : (2 * s) * (wDen * iDen) = 2 * s * wDen * iDen := by
        rw [← Int.mul_assoc]
      omega
  · intro hz
    have hzero : p * phiMink * wNum * iNum = 0 := by
      rcases hz with h1 | h2 | h3
      · rw [h1]; simp
      · rw [h2]; simp
      · rw [h3]; simp
    have hden_pos : 0 < rEnv * wDen * iDen := by
      have := Int.mul_pos hrEnv hwd_pos
      rwa [← Int.mul_assoc] at this
    exact ⟨hzero, by omega⟩

/-! ## Theorem 18: Joint CCGT Contact-Window Ignition and
    Finite-Time Phase-Locked Convergence Bridge -/

/-- Jointly proves that under exterior Minkowski shadow clearance
    (`delta_clear > 0`), positive phase-locked causal surplus
    (`tau_setup < W_open`), and static criticality clearing the sharp
    CCGT threshold (`sNum * (wNum * iNum) > sDen * (wDen * iDen)`):
    (1) Pre-contact lies strictly outside the Minkowski collision zone
        and hits the exact pushing face at `s* = delta_clear`;
    (2) Phase-locked cycles close `gap >= 0` within `(N + 1) * T`;
    (3) Effective cold-start criticality strictly exceeds unity and
        forces static criticality `sNum > sDen`. -/
theorem ccgt_joint_contact_window_ignition_bridge
    (c_x r_O r_E delta_clear T T_wait0 W_open tau_setup v_push gap
      sNum sDen wNum wDen iNum iDen : Int)
    (h_clr : 0 < delta_clear)
    (h_T : 0 < T) (h_w0_lo : 0 ≤ T_wait0) (h_w0_hi : T_wait0 ≤ T)
    (h_surplus : tau_setup < W_open) (h_vel : 0 < v_push) (h_gap : 0 ≤ gap)
    (h_sDen : 0 < sDen)
    (h_wLo : 0 < wNum) (h_wHi : wNum ≤ wDen)
    (h_iLo : 0 < iNum) (h_iHi : iNum ≤ iDen)
    (h_ign : sNum * (wNum * iNum) > sDen * (wDen * iDen)) :
    let x_pre := c_x - (r_O + r_E) - delta_clear
    let dW := W_open - tau_setup
    let step := v_push * dW
    let N := (gap + step - 1) / step
    (x_pre < c_x - (r_O + r_E)) ∧
    (x_pre + delta_clear = c_x - (r_O + r_E)) ∧
    (0 < step ∧ gap ≤ N * step ∧ 0 ≤ T_wait0 + N * T ∧ T_wait0 + N * T ≤ (N + 1) * T) ∧
    (sNum * wNum * iNum > sDen * wDen * iDen ∧ sNum > sDen) := by
  have hdW_pos : 0 < W_open - tau_setup := by omega
  have hstep_pos : 0 < v_push * (W_open - tau_setup) := Int.mul_pos h_vel hdW_pos
  have hN_nn : 0 ≤ (gap + v_push * (W_open - tau_setup) - 1) /
      (v_push * (W_open - tau_setup)) :=
    Int.ediv_nonneg (by omega) (Int.le_of_lt hstep_pos)
  dsimp only
  refine ⟨by omega, by omega, ⟨hstep_pos, ?_, ?_, ?_⟩, ?_, ?_⟩
  · have hmod := Int.emod_lt_of_pos (gap + v_push * (W_open - tau_setup) - 1) hstep_pos
    have hdiv := Int.mul_ediv_add_emod (gap + v_push * (W_open - tau_setup) - 1)
      (v_push * (W_open - tau_setup))
    have hcomm := Int.mul_comm (v_push * (W_open - tau_setup))
      ((gap + v_push * (W_open - tau_setup) - 1) / (v_push * (W_open - tau_setup)))
    omega
  · have hNT : 0 ≤ ((gap + v_push * (W_open - tau_setup) - 1) /
        (v_push * (W_open - tau_setup))) * T :=
      Int.mul_nonneg hN_nn (Int.le_of_lt h_T)
    omega
  · have hmul : ((gap + v_push * (W_open - tau_setup) - 1) /
        (v_push * (W_open - tau_setup)) + 1) * T =
        ((gap + v_push * (W_open - tau_setup) - 1) /
          (v_push * (W_open - tau_setup))) * T + T := by
      rw [Int.add_mul, Int.one_mul]
    omega
  · have h1 : sNum * wNum * iNum = sNum * (wNum * iNum) := Int.mul_assoc _ _ _
    have h2 : sDen * wDen * iDen = sDen * (wDen * iDen) := Int.mul_assoc _ _ _
    omega
  · have hwi_pos : 0 < wNum * iNum := Int.mul_pos h_wLo h_iLo
    have hwi_le : wNum * iNum ≤ wDen * iDen := by
      have a : wNum * iNum ≤ wDen * iNum :=
        Int.mul_le_mul_of_nonneg_right h_wHi (Int.le_of_lt h_iLo)
      have b : wDen * iNum ≤ wDen * iDen :=
        Int.mul_le_mul_of_nonneg_left h_iHi (by omega)
      exact Int.le_trans a b
    by_cases hle : sNum ≤ sDen
    · have a := Int.mul_le_mul_of_nonneg_right hle (Int.le_of_lt hwi_pos)
      have b := Int.mul_le_mul_of_nonneg_left hwi_le (Int.le_of_lt h_sDen)
      have c := Int.le_trans a b
      omega
    · omega

/-! ## Theorem 19: Jacobson 4D Lorentzian Null-Cone Tensor Lemma
    (Exact Biconditional via Pythagorean Integer Null Vectors) -/

/-- A symmetric 4x4 matrix `M` over `Int` encoded by its 10 independent
    upper-triangular components `(m00, m11, m22, m33, m01, m02, m03, m12, m13, m23)`.
    Quadratic form `M(k, k)` evaluated on a 4-vector `k = (k0, k1, k2, k3)`. -/
def symQuad4 (m00 m11 m22 m33 m01 m02 m03 m12 m13 m23 k0 k1 k2 k3 : Int) : Int :=
  m00 * k0 * k0 + m11 * k1 * k1 + m22 * k2 * k2 + m33 * k3 * k3
  + 2 * m01 * k0 * k1 + 2 * m02 * k0 * k2 + 2 * m03 * k0 * k3
  + 2 * m12 * k1 * k2 + 2 * m13 * k1 * k3 + 2 * m23 * k2 * k3

/-- Exact 4D Lorentzian Null-Cone Proportionality Lemma (core algebraic
    engine of the Information-Thermodynamic Jacobson Derivation):
    A symmetric (0,2) tensor `M` vanishes on EVERY integer Lorentzian
    null vector (`-k0^2 + k1^2 + k2^2 + k3^2 = 0`) IF AND ONLY IF
    there exists a scalar `f` such that `M = f * eta` where
    `eta = diag(-1, +1, +1, +1)`.
    Proved purely in exact integer arithmetic using basis null vectors
    `(1, +-1, 0, 0)` and Pythagorean null vectors `(5, 3, +-4, 0)`. -/
theorem jacobson_lorentzian_null_cone_tensor_iff
    (m00 m11 m22 m33 m01 m02 m03 m12 m13 m23 : Int) :
    (∀ k0 k1 k2 k3 : Int,
      k1 * k1 + k2 * k2 + k3 * k3 = k0 * k0 →
      symQuad4 m00 m11 m22 m33 m01 m02 m03 m12 m13 m23 k0 k1 k2 k3 = 0) ↔
    (∃ f : Int,
      m00 = -f ∧ m11 = f ∧ m22 = f ∧ m33 = f ∧
      m01 = 0 ∧ m02 = 0 ∧ m03 = 0 ∧ m12 = 0 ∧ m13 = 0 ∧ m23 = 0) := by
  constructor
  · intro hnull
    have h01p := hnull 1 1 0 0 (by omega)
    have h01m := hnull 1 (-1) 0 0 (by omega)
    have h02p := hnull 1 0 1 0 (by omega)
    have h02m := hnull 1 0 (-1) 0 (by omega)
    have h03p := hnull 1 0 0 1 (by omega)
    have h03m := hnull 1 0 0 (-1) (by omega)
    have h12p := hnull 5 3 4 0 (by omega)
    have h12m := hnull 5 3 (-4) 0 (by omega)
    have h13p := hnull 5 3 0 4 (by omega)
    have h13m := hnull 5 3 0 (-4) (by omega)
    have h23p := hnull 5 0 3 4 (by omega)
    have h23m := hnull 5 0 3 (-4) (by omega)
    unfold symQuad4 at h01p h01m h02p h02m h03p h03m h12p h12m h13p h13m h23p h23m
    refine ⟨-m00, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> omega
  · rintro ⟨f, hm00, hm11, hm22, hm33, hm01, hm02, hm03, hm12, hm13, hm23⟩
    intro k0 k1 k2 k3 hcone
    unfold symQuad4
    rw [hm00, hm11, hm22, hm33, hm01, hm02, hm03, hm12, hm13, hm23]
    have hlin :
        -f * k0 * k0 + f * k1 * k1 + f * k2 * k2 + f * k3 * k3 =
        f * (k1 * k1 + k2 * k2 + k3 * k3 - k0 * k0) := by
      simp only [Int.mul_sub, Int.mul_add, Int.neg_mul, Int.mul_assoc]
      omega
    have hzero : k1 * k1 + k2 * k2 + k3 * k3 - k0 * k0 = 0 := by omega
    have hmain : -f * k0 * k0 + f * k1 * k1 + f * k2 * k2 + f * k3 * k3 = 0 := by
      rw [hlin, hzero, Int.mul_zero]
    omega

/-! ## Transparent Core-Axiom Verification Audit -/
#print axioms cubic_am_gm_nariai_identity
#print axioms nariai_horizon_vanishes_above_bound
#print axioms nariai_habitable_annulus_exists
#print axioms nariai_extremal_point_strict_unique_max
#print axioms negative_mass_poison_eliminates_inner_horizon
#print axioms thermal_nonequilibrium_from_vieta
#print axioms thermal_nonequilibrium_vieta_witness
#print axioms raychaudhuri_focusing_under_l3_injection
#print axioms picat_ratio_threshold_iff_scale_invariant
#print axioms non_covariant_threshold_constructive_failure
#print axioms l3_injection_constructive_horizon_crossing
#print axioms discrete_cbf_all_steps_exact_decay
#print axioms atlas_layer_split_strictly_reduces_host_ram
#print axioms cosmic_censorship_exhaustive_and_disjoint
#print axioms schur_complement_2x2_pos_def_iff
#print axioms quadratic_kl_poison_accumulation_monotone
#print axioms sds_horizon_strict_monotonicity_in_mass
#print axioms ccgt_sds_renormalization_preserves_sub_nariai_and_zero_collapses
#print axioms ccgt_joint_contact_window_ignition_bridge
#print axioms jacobson_lorentzian_null_cone_tensor_iff

end GRI
