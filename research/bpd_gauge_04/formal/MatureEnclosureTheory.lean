/-
  BPD-GAUGE-04: Formal Lean 4 Analysis of Multi-Step Enclosure Limitations,
  Projected Visit-Trajectory Invariance, Cross-Loop Schur Nonnegativity,
  Non-Equivalence of Local Stability and Semantic Correctness, and
  Soundness of the Decidable GAUGE-WHIR-03 Projected Measurement Checker.

  Zero sorry. Standard Lean kernel axioms only. Compiles with -DwarningAsError=true.
-/

namespace BPDGauge04

/-! ## Section 1: Exact Multi-Step Scalar-Lipschitz Coupling & Exponential Blow-Up -/

/-- Step-by-step scalar-Lipschitz tube radius `s_k = L^k * rho`. -/
def scalarTube (L rho : Nat) : Nat → Nat
  | 0 => rho
  | k + 1 => L * scalarTube L rho k

/-- Step-by-step scalar-Lipschitz second-order remainder (scaled by 2 for exact `Nat`):
    `twoScalarRem(k+1) = L * twoScalarRem(k) + H * (s_k)^2`. -/
def twoScalarRem (L H rho : Nat) : Nat → Nat
  | 0 => 0
  | k + 1 => L * twoScalarRem L H rho k + H * (scalarTube L rho k) * (scalarTube L rho k)

/-- Geometric coupling sum `geomCouplingSum(L, k) = sum_{j=0}^{k-1} L^{k-1+j}`. -/
def geomCouplingSum (L : Nat) : Nat → Nat
  | 0 => 0
  | k + 1 => L * geomCouplingSum L k + (L ^ k) * (L ^ k)

/-- Theorem 1 (Exact Closed Form of Tube Radius): `scalarTube L rho k = L^k * rho`. -/
theorem scalarTube_closed_form (L rho : Nat) :
    ∀ k : Nat, scalarTube L rho k = (L ^ k) * rho
  | 0 => by simp [scalarTube]
  | k + 1 => by
      simp only [scalarTube, scalarTube_closed_form L rho k, Nat.pow_succ]
      grind

/-- Theorem 2 (Exact Closed Form of Multi-Step Scalar-Lipschitz Remainder):
    `twoScalarRem L H rho k = H * rho^2 * geomCouplingSum L k`. -/
theorem scalar_lipschitz_recurrence_closed_form (L H rho : Nat) :
    ∀ k : Nat, twoScalarRem L H rho k = H * rho * rho * geomCouplingSum L k
  | 0 => by simp [twoScalarRem, geomCouplingSum]
  | k + 1 => by
      simp only [twoScalarRem, geomCouplingSum, scalarTube_closed_form,
                 scalar_lipschitz_recurrence_closed_form L H rho k]
      grind

/-- Theorem 3 (Exponential Lower Bound `L^{2k}` for Step-by-Step Recursion):
    Even the final term alone satisfies `twoScalarRem L H rho (k+1) >= H * rho^2 * L^(2k)`,
    explaining why `L > 1` explodes exponentially over deep recurrent visits (e.g., 44 visits). -/
theorem scalar_lipschitz_exponential_lower_bound (L H rho k : Nat) :
    twoScalarRem L H rho (k + 1) ≥ H * rho * rho * (L ^ k) * (L ^ k) := by
  rw [scalar_lipschitz_recurrence_closed_form]
  simp only [geomCouplingSum]
  have heq :
      H * rho * rho * (L * geomCouplingSum L k + L ^ k * L ^ k)
      = H * rho * rho * (L * geomCouplingSum L k) + H * rho * rho * (L ^ k) * (L ^ k) := by
    grind
  omega

/-! ## Section 2: Non-Normal Transient Amplification & Composite Tightening -/

structure Mat2 where
  a : Int
  b : Int
  c : Int
  d : Int
deriving DecidableEq

def Mat2.mul (A B : Mat2) : Mat2 :=
  ⟨A.a * B.a + A.b * B.c, A.a * B.b + A.b * B.d,
   A.c * B.a + A.d * B.c, A.c * B.b + A.d * B.d⟩

def Mat2.zero : Mat2 := ⟨0, 0, 0, 0⟩

/-- Theorem 4 (Non-Normal Transient Amplification Pathology):
    For nilpotent `J = [[0, K], [0, 0]]`, single-step entry norm is `K` (so step-by-step
    Lipschitz predicts `K^2`), while the exact 2-step composite Jacobian `J * J = 0` identically! -/
theorem cx_nonnormal_transient_amplification_gap (K : Int) :
    let J : Mat2 := ⟨0, K, 0, 0⟩
    J.b = K ∧ Mat2.mul J J = Mat2.zero := by
  simp only [Mat2.mul, Mat2.zero]
  constructor
  · trivial
  · congr 1 <;> grind

/-- Theorem 5 (Composite-Sensitivity Bound Strictly Dominates Scalar Bound):
    When composite sensitivities `M_post <= L_post` and `M_pre <= L_pre`,
    every composite remainder term is bounded above by the scalar-Lipschitz term. -/
theorem composite_term_tightens_scalar
    (H rho M_post M_pre L_post L_pre : Nat)
    (h1 : M_post ≤ L_post)
    (h2 : M_pre ≤ L_pre) :
    H * rho * rho * M_post * M_pre * M_pre ≤ H * rho * rho * L_post * L_pre * L_pre := by
  have hsq : M_pre * M_pre ≤ L_pre * L_pre := Nat.mul_le_mul h2 h2
  have hmul : M_post * (M_pre * M_pre) ≤ L_post * (L_pre * L_pre) := Nat.mul_le_mul h1 hsq
  have hfull : (H * rho * rho) * (M_post * (M_pre * M_pre)) ≤ (H * rho * rho) * (L_post * (L_pre * L_pre)) :=
    Nat.mul_le_mul_left (H * rho * rho) hmul
  have hL : H * rho * rho * M_post * M_pre * M_pre = (H * rho * rho) * (M_post * (M_pre * M_pre)) := by grind
  have hR : H * rho * rho * L_post * L_pre * L_pre = (H * rho * rho) * (L_post * (L_pre * L_pre)) := by grind
  omega

/-- Theorem 6 (Sharp Certification Radius Ceiling Forces UNKNOWN):
    Even for an exact quadratic remainder `R(rho)/rho = (H_eff * rho) / 2`,
    whenever `H_eff * rho >= 2 * (g_lin - tau)`, the certified lower bound cannot exceed `tau`,
    so an honest observer MUST retain `UNKNOWN` above `rho* = 2(g_lin - tau)/H_eff`. -/
theorem enclosure_radius_ceiling_forces_unknown
    (g_lin tau H_eff rho : Int)
    (h_above_ceiling : H_eff * rho ≥ 2 * (g_lin - tau)) :
    2 * g_lin - H_eff * rho ≤ 2 * tau := by
  omega

/-! ## Section 3: Exact GL_d-Invariance of Projected Visit Trajectories & Cross-Loop Schur -/

structure LinIso (V : Type) where
  fwd : V → V
  inv : V → V
  left_inv : ∀ v, inv (fwd v) = v
  right_inv : ∀ v, fwd (inv v) = v

/-- Project a list of native-visit hidden states `[h_0, ..., h_{V-1}]` through readout `r : V -> Int`. -/
def projectVisitTrajectory {V : Type} (r : V → Int) (visits : List V) : List Int :=
  visits.map r

/-- Theorem 7 (Exact GL-Invariance of Full Multi-Visit Projected Trajectory `Z(x) ∈ R^44`):
    Under ANY invertible state gauge `G`, transporting visits `h' = G h` and readout `r' = r ∘ G^{-1}`
    leaves the entire 44-visit trajectory vector BIT-FOR-BIT IDENTICAL (even when `N_cal << d = 3072`). -/
theorem projected_visit_trajectory_exact_invariant {V : Type}
    (G : LinIso V) (r : V → Int) (visits : List V) :
    projectVisitTrajectory (fun v => r (G.inv v)) (visits.map G.fwd)
      = projectVisitTrajectory r visits := by
  induction visits with
  | nil => rfl
  | cons h rest ih =>
      simp only [projectVisitTrajectory, List.map, G.left_inv] at ih ⊢
      exact congrArg (List.cons (r h)) ih

/-- Exact sample sum-of-products on projected Loop-0 / Loop-1 calibration pairs. -/
def sumSq0 : List (Int × Int) → Int
  | [] => 0
  | (a, _) :: rest => a * a + sumSq0 rest

def sumSq1 : List (Int × Int) → Int
  | [] => 0
  | (_, b) :: rest => b * b + sumSq1 rest

def sumProd : List (Int × Int) → Int
  | [] => 0
  | (a, b) :: rest => a * b + sumProd rest

/-- Lagrange pairwise squared cross-term `sum_j (a * b_j - b * a_j)^2`. -/
def sumCrossSq (a b : Int) : List (Int × Int) → Int
  | [] => 0
  | (x, y) :: rest => (a * y - b * x) * (a * y - b * x) + sumCrossSq a b rest

private theorem sq_nonneg (z : Int) : z * z ≥ 0 := by
  rcases Int.le_total 0 z with h | h
  · exact Int.mul_nonneg h h
  · have hn : 0 ≤ -z := by omega
    have hmul : 0 ≤ (-z) * (-z) := Int.mul_nonneg hn hn
    have heq : (-z) * (-z) = z * z := by grind
    omega

private theorem sumCrossSq_nonneg (a b : Int) : ∀ ps : List (Int × Int), sumCrossSq a b ps ≥ 0
  | [] => by simp [sumCrossSq]
  | (x, y) :: rest => by
      simp only [sumCrossSq]
      have h1 := sq_nonneg (a * y - b * x)
      have h2 := sumCrossSq_nonneg a b rest
      omega

private theorem lagrange_cross_identity (a b : Int) :
    ∀ ps : List (Int × Int),
      a * a * sumSq1 ps + b * b * sumSq0 ps - 2 * a * b * sumProd ps = sumCrossSq a b ps
  | [] => by simp [sumSq0, sumSq1, sumProd, sumCrossSq]
  | (x, y) :: rest => by
      simp only [sumSq0, sumSq1, sumProd, sumCrossSq, ← lagrange_cross_identity a b rest]
      grind

/-- Theorem 8 (Exact Nonnegativity of Cross-Loop Schur Dark Variance `V_00 * V_11 - V_01^2 >= 0`):
    Proved for arbitrary calibration sample lists by Lagrange's identity, with zero division! -/
theorem schur_cross_loop_dark_nonneg :
    ∀ ps : List (Int × Int), sumSq0 ps * sumSq1 ps - sumProd ps * sumProd ps ≥ 0
  | [] => by simp [sumSq0, sumSq1, sumProd]
  | (a, b) :: rest => by
      have ih := schur_cross_loop_dark_nonneg rest
      have hcr := sumCrossSq_nonneg a b rest
      have hid := lagrange_cross_identity a b rest
      simp only [sumSq0, sumSq1, sumProd]
      have hexp :
          (a * a + sumSq0 rest) * (b * b + sumSq1 rest) - (a * b + sumProd rest) * (a * b + sumProd rest)
          = (sumSq0 rest * sumSq1 rest - sumProd rest * sumProd rest)
            + (a * a * sumSq1 rest + b * b * sumSq0 rest - 2 * a * b * sumProd rest) := by
        grind
      omega

/-! ## Section 4: Non-Equivalence of Local Geometric Stability & Semantic Correctness -/

/-- Abstract locally certified decision model on a state neighborhood `|h - h0| <= rho`:
    has exact readout `q(h)`, certified margin lower bound `gamma_lo > 0`, and ground truth `gold`. -/
structure LocalDecisionInstance where
  q : Int → Int
  h0 : Int
  rho : Int
  gamma_lo : Int
  gold : Bool

/-- Model prediction is locally sign-stable on `[h0 - rho, h0 + rho]` with positive margin `gamma_lo`. -/
def LocallyStablePositive (inst : LocalDecisionInstance) : Prop :=
  inst.rho > 0 ∧ inst.gamma_lo > 0 ∧
  ∀ h : Int, h - inst.h0 ≤ inst.rho → inst.h0 - h ≤ inst.rho → inst.q h ≥ inst.gamma_lo

/-- Semantic correctness at `h0`: sign of `q(h0)` matches `gold`. -/
def SemanticallyCorrect (inst : LocalDecisionInstance) : Prop :=
  (decide (inst.q inst.h0 ≥ 0)) = inst.gold

/-- Theorem 9 (Formal Separation of Local Stability and Semantic Correctness):
    For EVERY stability radius `rho > 0` and EVERY certified margin `gamma > 0`,
    there exists a strictly locally stable, coordinate-invariant decision instance
    whose prediction is semantically WRONG (`¬ SemanticallyCorrect inst`). -/
theorem local_stability_does_not_imply_semantic_correctness (rho gamma : Int)
    (hrho : rho > 0) (hgamma : gamma > 0) :
    ∃ inst : LocalDecisionInstance,
      inst.rho = rho ∧ inst.gamma_lo = gamma
      ∧ LocallyStablePositive inst
      ∧ ¬ SemanticallyCorrect inst := by
  refine ⟨⟨fun _ => gamma, 0, rho, gamma, false⟩, rfl, rfl, ?_, ?_⟩
  · refine ⟨hrho, hgamma, ?_⟩
    intro _ _ _
    exact Int.le_refl gamma
  · unfold SemanticallyCorrect
    simp only [decide_eq_false_iff_not]
    intro h
    have hge : gamma ≥ 0 := by omega
    have : decide (gamma ≥ 0) = true := decide_eq_true hge
    omega

/-! ## Section 5: Verified Decidable GAUGE-WHIR-03 Projected Measurement Contract Checker -/

structure GaugeWhir03Cert where
  cal_split_id : Nat
  eval_split_id : Nat
  readout_blind : Bool
  native_schedule_preserved : Bool
  no_weight_edits : Bool
  zero_knowledge : Bool
  v00 : Int
  v01 : Int
  v11 : Int
  schur_dark_tilde : Int
  g_lin_2x : Int
  cal_ci_2x : Int
  H_eff : Int
  rho : Int
  tau_2x : Int

def verifyGaugeWhir03Cert (c : GaugeWhir03Cert) : Bool :=
  decide (c.cal_split_id ≠ c.eval_split_id)
  && c.readout_blind
  && c.native_schedule_preserved
  && c.no_weight_edits
  && (!c.zero_knowledge)
  && decide (c.v00 > 0)
  && decide (c.schur_dark_tilde = c.v00 * c.v11 - c.v01 * c.v01)
  && decide (c.schur_dark_tilde ≥ 0)
  && decide (c.rho > 0)
  && decide (c.H_eff ≥ 0)
  && decide (c.g_lin_2x - c.cal_ci_2x - c.H_eff * c.rho > c.tau_2x)

/-- Theorem 10 (Soundness of Decidable GAUGE-WHIR-03 Contract Checker):
    Passing `verifyGaugeWhir03Cert` guarantees split custody, native schedule, no steering/edits,
    transparent (`zero_knowledge = false`) disclosure, exact Schur identity, AND strict radius-ceiling
    clearance (`2 * g_lin - cal_ci - H_eff * rho > 2 * tau`). -/
theorem verifyGaugeWhir03Cert_sound (c : GaugeWhir03Cert)
    (hok : verifyGaugeWhir03Cert c = true) :
    c.cal_split_id ≠ c.eval_split_id
    ∧ c.readout_blind = true
    ∧ c.native_schedule_preserved = true
    ∧ c.no_weight_edits = true
    ∧ c.zero_knowledge = false
    ∧ c.schur_dark_tilde = c.v00 * c.v11 - c.v01 * c.v01
    ∧ c.schur_dark_tilde ≥ 0
    ∧ c.g_lin_2x - c.cal_ci_2x - c.H_eff * c.rho > c.tau_2x := by
  unfold verifyGaugeWhir03Cert at hok
  simp only [Bool.and_eq_true, Bool.not_eq_true', decide_eq_true_eq] at hok
  rcases hok with ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨hsp, hrb⟩, hnat⟩, hnw⟩, hzk⟩, _hv0⟩, hsch⟩, hsnn⟩, _hrho⟩, _hH⟩, hclr⟩
  exact ⟨hsp, hrb, hnat, hnw, hzk, hsch, hsnn, hclr⟩

/-! ## Axiom Audit (zero sorryAx; standard Lean kernel axioms only) -/

#print axioms scalarTube_closed_form
#print axioms scalar_lipschitz_recurrence_closed_form
#print axioms scalar_lipschitz_exponential_lower_bound
#print axioms cx_nonnormal_transient_amplification_gap
#print axioms composite_term_tightens_scalar
#print axioms enclosure_radius_ceiling_forces_unknown
#print axioms projected_visit_trajectory_exact_invariant
#print axioms schur_cross_loop_dark_nonneg
#print axioms local_stability_does_not_imply_semantic_correctness
#print axioms verifyGaugeWhir03Cert_sound

end BPDGauge04
