/-
  CCGT — Causal Contact-Gauge & Temporal-Window Theory (GRI Patch-IV, Rev. 2)
  ===========================================================================
  Machine-checked formal verification in Lean 4.36.0 (pure Init, 0 sorry, 0 native_decide, 0 custom axioms).

  Complete non-vacuous theorem suite (14 declarations):
    Part I (Minkowski Contact Geometry):
      1. `minkowski_interior_collision_failure`
      2. `minkowski_exterior_shadow_nonempty_and_contact_hit`
      3. `minkowski_milestone_ai_physical_witness` (proves full X-band [-440,-210], Z-band [235,265],
         AND both observed bx=-117 -> contact_x=-137 [55 mm inside] & GT cx=-120 -> -140 [52 mm inside])
    Part II (Dynamic Safety-Barrier Causal Windows):
      4. `causal_window_zeno_starvation`
      5. `phase_locked_finite_time_convergence` (includes arbitrary initial phase wait T_wait0 <= T -> (N+1)*T)
      6. `phase_locked_milestone_ai_lissajous_witness` (exact Lissajous T_x=7140 ms, B=4680 ms, W_open=2460 ms,
         plus formal witness that `_yield_safe_fn`'s 3600 ms timeout is strictly shorter than B=4680 ms!)
    Part III (Fault Space Identifiability — Exact Cardinalities, Generic Bijection & Coupled Counterexample):
      7. `terminal_telemetry_fiber_cardinalities_and_non_identifiability`
         (exact fiber sizes over all 16 states: (T,F)=1, (F,F)=7, (F,T)=8, (T,T)=0; image size=3; no decoder)
      8. `decoupled_channel_bijection` (generic parameterized bijection over arbitrary Obs channel)
      9. `coupled_sensor_residual_ambiguity` (realistic cross-coupled `t4 = wrongSign || minkInterior`:
         proves 12 distinct equivalence classes, max ambiguity 2, explicit colliding pair when minkInterior=true)
    Part IV (GRI Patch-IV Cold-Start Criticality & Observational Non-Interference):
     10. `ccgt_cold_start_zero_collapse`
     11. `ccgt_sharp_ignition_threshold` (exact symbolic threshold with bounded fractions 0 < pNum <= pDen)
     12. `ccgt_lissajous_ignition_witness` (illustrative supercritical witness using real Lissajous 53/123)
     13. `ccgt_observational_noninterference_iff_factorization` (full biconditional via Classical.choose)
     14. `ccgt_gt_leaking_trace_violates_noninterference` (negative witness rejecting GT-leaking trace)
-/

namespace CCGT

-- ============================================================================
-- PART I: MINKOWSKI CONTACT-BOUNDARY DISCONTINUITY & EXTERIOR FEASIBILITY
-- ============================================================================

/-- 1D closed Minkowski collision interval `[c_x - (r_O + r_E), c_x + (r_O + r_E)]`. -/
def inMinkowskiX (c_x r_O r_E x : Int) : Prop :=
  c_x - (r_O + r_E) ≤ x ∧ x ≤ c_x + (r_O + r_E)

/-- Strict interior of the horizontal Minkowski collision zone. -/
def inMinkowskiInteriorX (c_x r_O r_E x : Int) : Prop :=
  c_x - (r_O + r_E) < x ∧ x < c_x + (r_O + r_E)

/-- Exterior Minkowski approach shadow for pushing in `+X` (at fixed yaw=0 and aligned Y)
    within workspace `[-X_max, X_max]`, finger-tip vertical band `[z_tbl + delta_z, z_tbl + h_O)`,
    and hardware floor clamp `z_ee ≥ z_min`. -/
def inExteriorShadowPlusX
    (c_x r_O r_E delta_clear X_max z_tbl h_O e_z delta_z z_min x_pre z_ee : Int) : Prop :=
  (-X_max ≤ x_pre) ∧
  (x_pre ≤ c_x - (r_O + r_E) - delta_clear) ∧
  (z_min ≤ z_ee) ∧
  (z_tbl + delta_z ≤ z_ee - e_z) ∧
  (z_ee - e_z < z_tbl + h_O)

/-- Declaration 1: Any approach point strictly inside `(c_x - (r_O + r_E), c_x + (r_O + r_E))`
    belongs to `C_col` and violates exterior shadow clearance for all `delta_clear ≥ 0`. -/
theorem minkowski_interior_collision_failure
    (c_x r_O r_E delta_clear x_pre : Int)
    (h_clr : 0 ≤ delta_clear)
    (h_int : inMinkowskiInteriorX c_x r_O r_E x_pre) :
    inMinkowskiX c_x r_O r_E x_pre ∧ ¬ (x_pre ≤ c_x - (r_O + r_E) - delta_clear) := by
  rcases h_int with ⟨h_lo, h_hi⟩
  constructor
  · exact ⟨Int.le_of_lt h_lo, Int.le_of_lt h_hi⟩
  · omega

/-- Declaration 2: Constructive non-emptiness of `S_ext(+X)` & exact pushing-face contact hit
    at unique positive ray distance `s* = delta_clear > 0`. -/
theorem minkowski_exterior_shadow_nonempty_and_contact_hit
    (c_x r_O r_E delta_clear X_max z_tbl h_O e_z delta_z z_min : Int)
    (h_rO : 0 < r_O) (h_rE : 0 < r_E) (h_clr : 0 < delta_clear)
    (h_ws : -X_max ≤ c_x - (r_O + r_E) - delta_clear)
    (h_dz : 0 < delta_z) (h_hO : delta_z < h_O)
    (h_zmin : z_min ≤ z_tbl + delta_z + e_z) :
    ∃ x_pre z_ee : Int,
      inExteriorShadowPlusX c_x r_O r_E delta_clear X_max z_tbl h_O e_z delta_z z_min x_pre z_ee ∧
      (x_pre < c_x - r_O) ∧ (x_pre + delta_clear < c_x) ∧ (z_tbl < z_ee - e_z) ∧
      (∀ s : Int, 0 ≤ s → s < delta_clear → x_pre + s < c_x - (r_O + r_E)) ∧
      (x_pre + delta_clear = c_x - (r_O + r_E)) := by
  refine ⟨c_x - (r_O + r_E) - delta_clear, z_tbl + delta_z + e_z, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · refine ⟨h_ws, Int.le_refl _, h_zmin, ?_, ?_⟩ <;> omega
  · omega
  · omega
  · omega
  · intro s _ hs
    omega
  · omega

/-- Declaration 3: Exact Milestone AI MJCF geometry witness (integer mm):
      MJCF constants: `c_x = -120, r_O = 48, r_E = 24 (yaw=0), X_max = 440,
                       z_tbl = 200, h_O = 38, e_z = 28, z_min = 235`.
      Chosen safety margins: `delta_clear = 18, delta_z = 7`.
      Proves:
        (a) ENTIRE horizontal-vertical rectangle `x_pre ∈ [-440, -210]` (230 mm width for `delta_clear=18`)
            × `z_ee ∈ [235, 265]` (30 mm continuous / 31 integer mm) lies inside `S_ext(+X)`;
        (b) Empirical Gemma-4 R1 observed command (`bx = -117 -> contact_x = -137 mm`, plus
            `approach_x = -177 mm`) AND GT-referenced command (`-140 mm`) ALL penetrate strictly
            inside `int(C_col) = (-192, -48)` by 55 mm, 15 mm, and 52 mm respectively! -/
theorem minkowski_milestone_ai_physical_witness :
    (∀ x_pre z_ee : Int, -440 ≤ x_pre → x_pre ≤ -210 → 235 ≤ z_ee → z_ee ≤ 265 →
      inExteriorShadowPlusX (-120) 48 24 18 440 200 38 28 7 235 x_pre z_ee) ∧
    inMinkowskiInteriorX (-120) 48 24 (-137) ∧
    ((-137 : Int) - (-120 - (48 + 24)) = 55) ∧
    inMinkowskiInteriorX (-120) 48 24 (-177) ∧
    ((-177 : Int) - (-120 - (48 + 24)) = 15) ∧
    inMinkowskiInteriorX (-120) 48 24 (-140) ∧
    ((-140 : Int) - (-120 - (48 + 24)) = 52) := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro x_pre z_ee hx1 hx2 hz1 hz2
    unfold inExteriorShadowPlusX; omega
  · unfold inMinkowskiInteriorX; omega
  · omega
  · unfold inMinkowskiInteriorX; omega
  · omega
  · unfold inMinkowskiInteriorX; omega
  · omega

-- ============================================================================
-- PART II: CAUSAL-WINDOW STARVATION & PHASE-LOCKED CONVERGENCE FEASIBILITY
-- ============================================================================

/-- Usable post-setup window duration per hazard cycle: `max(0, W_open - tau_setup)`. -/
def usableWindow (W_open tau_setup : Int) : Int :=
  if tau_setup ≤ W_open then W_open - tau_setup else 0

/-- Declaration 4: Hazard-induced Zeno CBF-reset starvation (holds for all integers `T, B, tau_setup, v_push`
    with `T - B ≤ tau_setup`). -/
theorem causal_window_zeno_starvation
    (T B tau_setup v_push : Int)
    (h_starve : T - B ≤ tau_setup) :
    usableWindow (T - B) tau_setup = 0 ∧
    v_push * usableWindow (T - B) tau_setup = 0 := by
  have hu : usableWindow (T - B) tau_setup = 0 := by
    unfold usableWindow
    split <;> omega
  exact ⟨hu, by rw [hu, Int.mul_zero]⟩

/-- Declaration 5: Constructive phase-locked finite-time convergence with explicit initial-phase wait.
    Starting from an arbitrary hazard phase requiring initial wait `0 ≤ T_wait0 ≤ T`, the discrete
    cycle count `N = (D_0 - eps_tol + step - 1) / step` closes the quantized integer gap
    `D_0 - eps_tol ≤ N * step` in total time `T_wait0 + N * T ≤ (N + 1) * T`. -/
theorem phase_locked_finite_time_convergence
    (T T_wait0 W_open tau_setup v_push D_0 eps_tol : Int)
    (h_T : 0 < T)
    (h_w0_lo : 0 ≤ T_wait0)
    (h_w0_hi : T_wait0 ≤ T)
    (h_surplus : tau_setup < W_open)
    (h_vel : 0 < v_push)
    (h_gap : 0 ≤ D_0 - eps_tol) :
    let dW := usableWindow W_open tau_setup
    let step := v_push * dW
    let N := (D_0 - eps_tol + step - 1) / step
    0 < dW ∧ 0 < step ∧ 0 ≤ N ∧
    D_0 - eps_tol ≤ N * step ∧
    0 ≤ T_wait0 + N * T ∧
    T_wait0 + N * T ≤ (N + 1) * T := by
  have hdW : usableWindow W_open tau_setup = W_open - tau_setup := by
    unfold usableWindow
    split <;> omega
  have hdW_pos : 0 < usableWindow W_open tau_setup := by omega
  have hstep_pos : 0 < v_push * usableWindow W_open tau_setup :=
    Int.mul_pos h_vel hdW_pos
  have hN_nonneg : 0 ≤ (D_0 - eps_tol + v_push * usableWindow W_open tau_setup - 1) /
      (v_push * usableWindow W_open tau_setup) :=
    Int.ediv_nonneg (by omega) (Int.le_of_lt hstep_pos)
  dsimp only
  refine ⟨hdW_pos, hstep_pos, hN_nonneg, ?_, ?_, ?_⟩
  · have hmod_lt : (D_0 - eps_tol + v_push * usableWindow W_open tau_setup - 1) %
        (v_push * usableWindow W_open tau_setup) < v_push * usableWindow W_open tau_setup :=
      Int.emod_lt_of_pos _ hstep_pos
    have hdiv_eq := Int.mul_ediv_add_emod
      (D_0 - eps_tol + v_push * usableWindow W_open tau_setup - 1)
      (v_push * usableWindow W_open tau_setup)
    have hcomm :
        (v_push * usableWindow W_open tau_setup) *
          ((D_0 - eps_tol + v_push * usableWindow W_open tau_setup - 1) /
            (v_push * usableWindow W_open tau_setup)) =
        ((D_0 - eps_tol + v_push * usableWindow W_open tau_setup - 1) /
          (v_push * usableWindow W_open tau_setup)) *
          (v_push * usableWindow W_open tau_setup) :=
      Int.mul_comm _ _
    omega
  · have hNT : 0 ≤ ((D_0 - eps_tol + v_push * usableWindow W_open tau_setup - 1) /
        (v_push * usableWindow W_open tau_setup)) * T :=
      Int.mul_nonneg hN_nonneg (Int.le_of_lt h_T)
    omega
  · have hmul : ((D_0 - eps_tol + v_push * usableWindow W_open tau_setup - 1) /
        (v_push * usableWindow W_open tau_setup) + 1) * T =
        ((D_0 - eps_tol + v_push * usableWindow W_open tau_setup - 1) /
          (v_push * usableWindow W_open tau_setup)) * T + T := by
      rw [Int.add_mul, Int.one_mul]
    omega

/-- Declaration 6: Exact Milestone AI Lissajous-corridor budget witness (`T_x = 2π/0.88 ≈ 7140 ms`,
    conservative `_yield_safe_fn` worst-case blocked interval at block start `(-0.12, -0.05)`:
    `B = 4680 ms`, `W_open = 2460 ms`, with assumed nominal kinematics `tau_setup = 1400 ms`
    and `v_push = 90 mm/s` -> `dW = 1060 ms`, `step = 95 mm/cycle`, `gap = 180 mm` -> `N = 2` cycles,
    worst-case `(N + 1) * T_x = 21,420 ms < 40,000 ms`!).
    Also proves `_yield_safe_fn`'s existing 1800-step (`3600 ms`) timeout is strictly shorter than
    `B = 4680 ms`, explaining why unsynchronized waits can exit into an active hazard! -/
theorem phase_locked_milestone_ai_lissajous_witness :
    let T_x : Int := 7140
    let B_ms : Int := 4680
    let W_open : Int := T_x - B_ms
    let dW_ms := usableWindow W_open 1400
    let step_mm := (90 * dW_ms) / 1000
    let gap_mm : Int := 230 - 50
    let N := (gap_mm + step_mm - 1) / step_mm
    W_open = 2460 ∧ dW_ms = 1060 ∧ step_mm = 95 ∧ N = 2 ∧
    gap_mm ≤ N * step_mm ∧ (N + 1) * T_x = 21420 ∧ (N + 1) * T_x < 40000 ∧
    (3600 : Int) < B_ms := by
  decide

-- ============================================================================
-- PART III: FAULT IDENTIFIABILITY — EXACT FIBERS, GENERIC BIJECTION & COUPLING
-- ============================================================================

/-- Discrete 4-axis cold-start physical fault signature (`2^4 = 16` combinations):
    - `minkInterior`: pre-contact penetrated exterior Minkowski shadow
    - `tooHighAirMiss`: finger tip remained above `z_top` (air miss)
    - `cbfStrokeAbort`: stroke was aborted by moving-hazard CBF
    - `wrongSign`: stroke pushed away from goal (`<delta_x, u> < 0`) -/
structure FaultSignature where
  minkInterior   : Bool
  tooHighAirMiss : Bool
  cbfStrokeAbort : Bool
  wrongSign      : Bool
  deriving DecidableEq, Repr

/-- Exhaustive enumeration of all `2^4 = 16` Boolean fault signatures. -/
def allFaultSignatures : List FaultSignature :=
  [false, true].flatMap fun b1 =>
    [false, true].flatMap fun b2 =>
      [false, true].flatMap fun b3 =>
        [false, true].map fun b4 =>
          ⟨b1, b2, b3, b4⟩

/-- Completeness helper: every `FaultSignature` appears in `allFaultSignatures`. -/
private theorem mem_allFaultSignatures (f : FaultSignature) : f ∈ allFaultSignatures := by
  rcases f with ⟨b1, b2, b3, b4⟩
  cases b1 <;> cases b2 <;> cases b3 <;> cases b4 <;> decide

/-- Terminal start/end snapshot telemetry: `(moved_positive, cbf_stroke_abort)`. -/
def terminalSnapshotObs (f : FaultSignature) : Bool × Bool :=
  let movedPos := (!f.minkInterior) && (!f.tooHighAirMiss) && (!f.cbfStrokeAbort) && (!f.wrongSign)
  (movedPos, f.cbfStrokeAbort)

/-- Count of fault states mapping to a specific observation `y`. -/
def fiberSize {α : Type} [DecidableEq α] (ch : FaultSignature → α) (y : α) : Nat :=
  (allFaultSignatures.filter (fun f => ch f == y)).length

/-- Number of distinct observation outputs reached across all 16 fault states. -/
def imageCount {α : Type} [DecidableEq α] (ch : FaultSignature → α) : Nat :=
  (allFaultSignatures.map ch).eraseDups.length

/-- Declaration 7 (Exact Fiber Cardinalities & Non-Identifiability of Terminal Snapshots):
    Proves over the complete 16-state fault space:
      - Total states = 16;
      - Exact fiber sizes: `(true, false) ↦ 1`, `(false, false) ↦ 7`, `(false, true) ↦ 8`, `(true, true) ↦ 0`;
      - Distinct image count = 3 (worst-case ambiguity class size = 8);
      - Distinct faults `⟨true, false, false, false⟩` and `⟨false, true, false, false⟩` collide at `(false, false)`,
        so NO deterministic decoder `Dec : (Bool × Bool) → FaultSignature` recovers all faults. -/
theorem terminal_telemetry_fiber_cardinalities_and_non_identifiability :
    allFaultSignatures.length = 16 ∧
    fiberSize terminalSnapshotObs (true, false) = 1 ∧
    fiberSize terminalSnapshotObs (false, false) = 7 ∧
    fiberSize terminalSnapshotObs (false, true) = 8 ∧
    fiberSize terminalSnapshotObs (true, true) = 0 ∧
    imageCount terminalSnapshotObs = 3 ∧
    ∀ Dec : (Bool × Bool) → FaultSignature,
      ∃ f : FaultSignature, Dec (terminalSnapshotObs f) ≠ f := by
  refine ⟨by decide, by decide, by decide, by decide, by decide, by decide, ?_⟩
  intro Dec
  let f1 : FaultSignature := ⟨true, false, false, false⟩
  let f2 : FaultSignature := ⟨false, true, false, false⟩
  by_cases h1 : Dec (terminalSnapshotObs f1) = f1
  · refine ⟨f2, ?_⟩
    have heq : terminalSnapshotObs f1 = terminalSnapshotObs f2 := by decide
    rw [← heq, h1]
    decide
  · exact ⟨f1, h1⟩

/-- Declaration 8 (Generic Parameterized Decoupled-Channel Bijection):
    For ANY abstract observation type `Obs`, channel `ch : FaultSignature → Obs`, and decoder
    `dec : Obs → FaultSignature` satisfying explicit decoupled fidelity (`h_left` and `h_right`),
    `ch` is strictly bijective (injective + surjective) and every realized fiber has exact size `1`. -/
theorem decoupled_channel_bijection
    {Obs : Type}
    (ch : FaultSignature → Obs)
    (dec : Obs → FaultSignature)
    (h_left : ∀ f : FaultSignature, dec (ch f) = f)
    (h_right : ∀ o : Obs, ch (dec o) = o) :
    (∀ f1 f2 : FaultSignature, ch f1 = ch f2 → f1 = f2) ∧
    (∀ o : Obs, ∃ f : FaultSignature, ch f = o) ∧
    (∀ f : FaultSignature, ∀ g : FaultSignature, ch g = ch f → g = f) := by
  refine ⟨?_, ?_, ?_⟩
  · intro f1 f2 h
    have := congrArg dec h
    rw [h_left f1, h_left f2] at this
    exact this
  · intro o
    exact ⟨dec o, h_right o⟩
  · intro f g h
    have := congrArg dec h
    rw [h_left g, h_left f] at this
    exact this

/-- Realistic physically cross-coupled per-primitive sensory channel:
    In real rigid-body contact (e.g. Gemma-4 R1), an interior Minkowski top-edge hit (`minkInterior=true`)
    kicks the block backward, firing `negProjBlobDelta = true` even when `wrongSign = false`!
    Thus `t4 = wrongSign || minkInterior`. -/
def coupledTraceMap (f : FaultSignature) : Bool × Bool × Bool × Bool :=
  (f.minkInterior, f.tooHighAirMiss, f.cbfStrokeAbort, f.wrongSign || f.minkInterior)

/-- Declaration 9 (Exact Analysis of Realistic Coupled Sensor Channel):
    Under the physically coupled channel `t4 = wrongSign || minkInterior`:
      (a) Distinct image classes rise from `3` (terminal snapshot) to **`12`** (out of 16);
      (b) Every `minkInterior = false` state (8 states) has exact fiber size **`1`** (unique ID!),
          while every `minkInterior = true` state has exact residual ambiguity **`2`** (not 8!),
          witnessed by `⟨true, false, false, false⟩ ≠ ⟨true, false, false, true⟩` colliding! -/
theorem coupled_sensor_residual_ambiguity :
    imageCount coupledTraceMap = 12 ∧
    (∀ f : FaultSignature, f.minkInterior = false → fiberSize coupledTraceMap (coupledTraceMap f) = 1) ∧
    (∀ f : FaultSignature, f.minkInterior = true → fiberSize coupledTraceMap (coupledTraceMap f) = 2) ∧
    ∃ f1 f2 : FaultSignature, f1 ≠ f2 ∧ coupledTraceMap f1 = coupledTraceMap f2 := by
  refine ⟨by decide, ?_, ?_, ?_⟩
  · intro f hf
    rcases f with ⟨b1, b2, b3, b4⟩
    cases b1
    · cases b2 <;> cases b3 <;> cases b4 <;> decide
    · contradiction
  · intro f hf
    rcases f with ⟨b1, b2, b3, b4⟩
    cases b1
    · contradiction
    · cases b2 <;> cases b3 <;> cases b4 <;> decide
  · exact ⟨⟨true, false, false, false⟩, ⟨true, false, false, true⟩, by decide, by decide⟩

-- ============================================================================
-- PART IV: PATCHED CRITICALITY Xi_AGI^cold & OBSERVATIONAL NON-INTERFERENCE
-- ============================================================================

/-- Cleared-denominator integer numerator of the patched cold-start criticality ansatz. -/
def xiColdNum (xiStaticNum phiMink phiWinNum phiIdNum : Int) : Int :=
  xiStaticNum * phiMink * phiWinNum * phiIdNum

/-- Declaration 10 (Multiplicative Zero-Collapse of Cold-Start Criticality):
    If ANY CCGT factor vanishes, `xiColdNum = 0` strictly fails supercriticality (`> denom`)
    for every positive denominator `denom > 0`, regardless of arbitrarily large `xiStaticNum`. -/
theorem ccgt_cold_start_zero_collapse
    (xiStaticNum phiMink phiWinNum phiIdNum denom : Int)
    (h_den : 0 < denom)
    (h_zero : phiMink = 0 ∨ phiWinNum = 0 ∨ phiIdNum = 0) :
    xiColdNum xiStaticNum phiMink phiWinNum phiIdNum = 0 ∧
    ¬ (xiColdNum xiStaticNum phiMink phiWinNum phiIdNum > denom) := by
  have hval : xiColdNum xiStaticNum phiMink phiWinNum phiIdNum = 0 := by
    unfold xiColdNum
    rcases h_zero with h1 | h2 | h3
    · rw [h1]; simp
    · rw [h2]; simp
    · rw [h3]; simp
  exact ⟨hval, by omega⟩

/-- Declaration 11 (Exact Symbolic Sharp Ignition Threshold with Bounded Fractions):
    Given static criticality `sNum / sDen` (`sDen > 0`), exterior feasibility `phiMink = 1`,
    bounded causal-window factor `0 < wNum ≤ wDen`, and bounded identifiability factor `0 < iNum ≤ iDen`,
    cold-start supercriticality `Xi_cold > 1` holds iff `sNum * (wNum * iNum) > sDen * (wDen * iDen)`.
    In particular, whenever `0 < wNum ≤ wDen` and `0 < iNum ≤ iDen`, supercritical cold-start
    ignition necessarily implies `sNum > sDen`. -/
theorem ccgt_sharp_ignition_threshold
    (sNum sDen wNum wDen iNum iDen : Int)
    (h_sDen : 0 < sDen)
    (h_wLo : 0 < wNum) (h_wHi : wNum ≤ wDen)
    (h_iLo : 0 < iNum) (h_iHi : iNum ≤ iDen) :
    (xiColdNum sNum 1 wNum iNum > sDen * wDen * iDen ↔
     sNum * (wNum * iNum) > sDen * (wDen * iDen)) ∧
    (xiColdNum sNum 1 wNum iNum > sDen * wDen * iDen → sNum > sDen) := by
  have hwi_pos : 0 < wNum * iNum := Int.mul_pos h_wLo h_iLo
  have hwi_le : wNum * iNum ≤ wDen * iDen := by
    have h1 : wNum * iNum ≤ wDen * iNum := Int.mul_le_mul_of_nonneg_right h_wHi (Int.le_of_lt h_iLo)
    have h2 : wDen * iNum ≤ wDen * iDen := Int.mul_le_mul_of_nonneg_left h_iHi (by omega)
    exact Int.le_trans h1 h2
  have h_eq1 : xiColdNum sNum 1 wNum iNum = sNum * (wNum * iNum) := by
    unfold xiColdNum
    rw [Int.mul_one, Int.mul_assoc]
  have h_eq2 : sDen * wDen * iDen = sDen * (wDen * iDen) := Int.mul_assoc sDen wDen iDen
  constructor
  · rw [h_eq1, h_eq2]
  · intro h_sup
    rw [h_eq1, h_eq2] at h_sup
    by_cases h_le : sNum ≤ sDen
    · have h_s1 : sNum * (wNum * iNum) ≤ sDen * (wNum * iNum) :=
        Int.mul_le_mul_of_nonneg_right h_le (Int.le_of_lt hwi_pos)
      have h_s2 : sDen * (wNum * iNum) ≤ sDen * (wDen * iDen) :=
        Int.mul_le_mul_of_nonneg_left hwi_le (Int.le_of_lt h_sDen)
      have h_all := Int.le_trans h_s1 h_s2
      omega
    · omega

/-- Declaration 12 (Illustrative Supercritical Witness Under Real Lissajous Window Fraction):
    Using Milestone AI's real `_yield_safe_fn` Lissajous window fraction at `(-0.12, -0.05)`:
    `Phi_win = 1060 / 2460 = 53 / 123` (`0 < 53 < 123`), `Phi_mink = 1`, `Phi_id = 1`,
    the exact threshold is `Xi_static > 123 / 53 ≈ 2.321`. At an illustrative hypothetical
    static criticality `Xi_static = 5/2 = 2.5`, `Xi_cold = 265 / 246 ≈ 1.077 > 1`. -/
theorem ccgt_lissajous_ignition_witness :
    let sNum : Int := 5; let sDen : Int := 2
    let wNum : Int := 53; let wDen : Int := 123
    let iNum : Int := 1; let iDen : Int := 1
    (0 < wNum ∧ wNum < wDen) ∧
    (xiColdNum sNum 1 wNum iNum = 265) ∧
    (sDen * wDen * iDen = 246) ∧
    (xiColdNum sNum 1 wNum iNum > sDen * wDen * iDen) := by
  unfold xiColdNum
  omega

/-- Declaration 13 (Biconditional Observational Non-Interference ↔ Factorization Through `obs`):
    A diagnostic trace `h : W → Trace` depends strictly on allowed pure observations `obs : W → Obs`
    (zero hidden-GT dependence: `∀ w1 w2, obs w1 = obs w2 → h w1 = h w2`) IF AND ONLY IF
    there exists a pure post-processing function `g : Obs → Trace` factoring `h = g ∘ obs`.
    (Information-theoretic Shannon implication `I(T; GT | Obs) = 0` is derived in prose from `H(T|Obs)=0`.) -/
theorem ccgt_observational_noninterference_iff_factorization
    {W Obs Trace : Type} [Nonempty Trace]
    (obs : W → Obs) (h : W → Trace) :
    (∀ w1 w2 : W, obs w1 = obs w2 → h w1 = h w2) ↔
    (∃ g : Obs → Trace, ∀ w : W, h w = g (obs w)) := by
  classical
  constructor
  · intro h_ni
    let d : Trace := Classical.choice ‹Nonempty Trace›
    let g : Obs → Trace := fun o =>
      if hex : ∃ w : W, obs w = o then h (Classical.choose hex) else d
    refine ⟨g, ?_⟩
    intro w
    have hex : ∃ w' : W, obs w' = obs w := ⟨w, rfl⟩
    change h w = (if hex' : ∃ w' : W, obs w' = obs w then h (Classical.choose hex') else d)
    simp only [hex, ↓reduceDIte]
    exact h_ni w (Classical.choose hex) (Classical.choose_spec hex).symm
  · rintro ⟨g, hg⟩ w1 w2 h_eq
    rw [hg w1, hg w2, h_eq]

/-- Declaration 14 (Negative Witness: A GT-Leaking Trace Strictly Violates Non-Interference):
    On world states `(mu_gt, obs_val) : Int × Int`, a cheating trace `h_bad (mu, o) = (o, mu)`
    fails observational non-interference on `w1 = (44, 180)` vs `w2 = (85, 180)` (`obs` identical,
    `h_bad` differs), hence admits NO pure factorization `g ∘ obs`. -/
theorem ccgt_gt_leaking_trace_violates_noninterference :
    let obs : Int × Int → Int := fun w => w.2
    let h_bad : Int × Int → Int × Int := fun w => (w.2, w.1)
    ¬ (∃ g : Int → Int × Int, ∀ w : Int × Int, h_bad w = g (obs w)) := by
  dsimp only
  rintro ⟨g, hg⟩
  have h1 : (180, 44) = g 180 := hg (44, 180)
  have h2 : (180, 85) = g 180 := hg (85, 180)
  have h12 : ((180 : Int), (44 : Int)) = ((180 : Int), (85 : Int)) := h1.trans h2.symm
  have hne : ((180 : Int), (44 : Int)) ≠ ((180 : Int), (85 : Int)) := by decide
  exact hne h12

end CCGT

-- Explicit kernel axiom audit (14/14 declarations: ONLY standard Lean 4 kernel axioms, 0 sorry, 0 native_decide)
#print axioms CCGT.minkowski_interior_collision_failure
#print axioms CCGT.minkowski_exterior_shadow_nonempty_and_contact_hit
#print axioms CCGT.minkowski_milestone_ai_physical_witness
#print axioms CCGT.causal_window_zeno_starvation
#print axioms CCGT.phase_locked_finite_time_convergence
#print axioms CCGT.phase_locked_milestone_ai_lissajous_witness
#print axioms CCGT.terminal_telemetry_fiber_cardinalities_and_non_identifiability
#print axioms CCGT.decoupled_channel_bijection
#print axioms CCGT.coupled_sensor_residual_ambiguity
#print axioms CCGT.ccgt_cold_start_zero_collapse
#print axioms CCGT.ccgt_sharp_ignition_threshold
#print axioms CCGT.ccgt_lissajous_ignition_witness
#print axioms CCGT.ccgt_observational_noninterference_iff_factorization
#print axioms CCGT.ccgt_gt_leaking_trace_violates_noninterference
