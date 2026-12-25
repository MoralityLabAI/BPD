/-
  NIETZSCHE-KEY-02: Formal Measurement Limitation of Two-Clock Contraction Observables
  Kernel-verified in pure Lean 4 (zero `sorry`, zero custom axioms).

  Establishes mathematically:
    1. Two-clock dynamical representation indexed by recurrent visit `r` and diffusion step `t`,
       with exact integer-ratio contraction predicate (`q * d(r+1) <= p * d(r)` for `0 < p < q`)
       and inductive geometric decay lemma.
    2. Strict separation between:
         - State Contraction (`IsRecurrentContractive`),
         - Gold-free Symbolic Constraint Satisfaction (`satisfiesConstraints`), and
         - Exact Semantic Correctness (`exactCorrect`).
    3. CE-NK02-A (`sharper_contraction_degrades_correctness`):
         Tightening contraction strictly (`1/8 < 1/2`) can strictly worsen exact correctness
         (`true -> false`) and strictly increase false consistency (`false -> true`).
    4. CE-NK02-B (`contraction_observer_indistinguishable_on_dark_fiber`):
         Any observer depending solely on per-visit norms, step displacements, contraction bounds,
         and local constraint satisfaction assigns identical predictions to dark-fiber twins with
         opposite exact correctness, forcing misclassification on at least one twin.
    5. CE-NK02-C (`two_clock_premature_lockin_preserves_false_consistency`):
         Fast recurrent contraction onto a noisy early-diffusion false-consistent attractor
         preserves false consistency across all diffusion timesteps `t`.
    6. CE-NK02-D (`simpson_domain_mixture_reversal`):
         Exact finite 2-family dataset where high contraction has strictly LOWER exact-correctness
         rate than low contraction inside BOTH Family A and Family B individually, yet strictly
         HIGHER exact-correctness rate in the pooled aggregate.
    7. Theorem 2 (`basin_soundness_implies_correctness_certificate`):
         External Basin Soundness (H1) is the exact missing bridge enabling contraction to
         certify exact correctness.
-/

namespace NietzscheKey02

/-- A 2D integer-scaled state vector representing a slice of the hidden residual stream. -/
structure Vec2 where
  x : Int
  y : Int
  deriving DecidableEq, Repr

/-- Squared L2 norm (exact integer arithmetic, avoiding floating-point drift). -/
def normSq (v : Vec2) : Nat :=
  (v.x * v.x + v.y * v.y).toNat

/-- Squared L2 distance between two states. -/
def distSq (u v : Vec2) : Nat :=
  let dx := u.x - v.x
  let dy := u.y - v.y
  (dx * dx + dy * dy).toNat

/-- Orthogonal reflection across the semantic decision hyperplane `x = 0` (`Q = diag(-1, 1)`). -/
def darkFiberReflect (v : Vec2) : Vec2 :=
  ⟨-v.x, v.y⟩

theorem darkFiberReflect_preserves_normSq (v : Vec2) :
    normSq (darkFiberReflect v) = normSq v := by
  simp [normSq, darkFiberReflect, Int.neg_mul_neg]

theorem darkFiberReflect_preserves_distSq (u v : Vec2) :
    distSq (darkFiberReflect u) (darkFiberReflect v) = distSq u v := by
  simp only [distSq, darkFiberReflect]
  have hx : (-u.x - -v.x) * (-u.x - -v.x) = (u.x - v.x) * (u.x - v.x) := by
    have h1 : -u.x - -v.x = -(u.x - v.x) := by omega
    rw [h1, Int.neg_mul_neg]
  rw [hx]

/-- Two-clock trajectory indexed by recurrent visit `r : Nat` and diffusion timestep `t : Nat`,
    paired with independent gold-free symbolic constraint satisfaction and exact oracle truth. -/
structure TwoClockRun where
  state : Nat → Nat → Vec2
  satisfiesConstraints : Nat → Bool
  exactCorrect : Nat → Bool

/-- Step squared displacement along the fast recurrent clock `r -> r + 1` at diffusion step `t`. -/
def recStepDistSq (run : TwoClockRun) (t r : Nat) : Nat :=
  distSq (run.state (r + 1) t) (run.state r t)

/-- Exact rational recurrent contraction predicate: `q * d^2(r+1) <= p * d^2(r)` with `0 < p < q`.
    Here `p / q` is the squared contraction ratio `gamma^2 < 1`. -/
def IsRecurrentContractive (run : TwoClockRun) (t p q : Nat) : Prop :=
  0 < p ∧ p < q ∧ ∀ r : Nat, q * recStepDistSq run t (r + 1) ≤ p * recStepDistSq run t r

/-- Inductive geometric decay along the fast recurrent clock: `q^r * d^2(r) <= p^r * d^2(0)`. -/
theorem geometric_contraction_decay (run : TwoClockRun) (t p q : Nat)
    (hcon : IsRecurrentContractive run t p q) :
    ∀ r : Nat, q ^ r * recStepDistSq run t r ≤ p ^ r * recStepDistSq run t 0 := by
  intro r
  induction r with
  | zero =>
    simp
  | succ k ih =>
    have hstep := hcon.2.2 k
    calc
      q ^ (k + 1) * recStepDistSq run t (k + 1)
          = q ^ k * (q * recStepDistSq run t (k + 1)) := by
              rw [Nat.pow_succ, Nat.mul_assoc]
      _ ≤ q ^ k * (p * recStepDistSq run t k) :=
              Nat.mul_le_mul_left (q ^ k) hstep
      _ = p * (q ^ k * recStepDistSq run t k) := by
              rw [← Nat.mul_assoc, Nat.mul_comm (q ^ k) p, Nat.mul_assoc]
      _ ≤ p * (p ^ k * recStepDistSq run t 0) :=
              Nat.mul_le_mul_left p ih
      _ = p ^ (k + 1) * recStepDistSq run t 0 := by
              rw [Nat.pow_succ, Nat.mul_comm (p ^ k) p, Nat.mul_assoc]

/-- Symbolic + Dynamical False Consistency: contractive and locally constraint-consistent,
    yet globally incorrect under the exact symbolic oracle. -/
def IsFalseConsistent (run : TwoClockRun) (t p q : Nat) : Prop :=
  IsRecurrentContractive run t p q ∧ run.satisfiesConstraints t = true ∧ run.exactCorrect t = false

/-- Observable signature accessible to a pure contraction + magnitude + local-constraint observer
    (quotienting out latent semantic direction). -/
structure ContractionProfile where
  visitNormSq : Nat → Nat
  stepDistSq : Nat → Nat
  constraintsOk : Bool

def profileAt (run : TwoClockRun) (t : Nat) : ContractionProfile :=
  { visitNormSq := fun r => normSq (run.state r t)
    stepDistSq := fun r => recStepDistSq run t r
    constraintsOk := run.satisfiesConstraints t }

theorem profileAt_eq_of_eq (r1 r2 : TwoClockRun) (t : Nat)
    (hn : ∀ r, normSq (r1.state r t) = normSq (r2.state r t))
    (hd : ∀ r, recStepDistSq r1 t r = recStepDistSq r2 t r)
    (hc : r1.satisfiesConstraints t = r2.satisfiesConstraints t) :
    profileAt r1 t = profileAt r2 t := by
  simp only [profileAt]
  congr 1
  · exact funext hn
  · exact funext hd

/-! ### Constructive Witnesses -/

/-- Trajectory 1 (Good attractor, moderate contraction `gamma = 1/2`, `gamma^2 = 1/4`):
    `h(r, t) = (63 - 63 / 2^r, 0)` gives exact steps `32, 16, 8, 4, 2, 1, 0, ...`
    converging monotonically to `(+63, 0)` with exact correctness `true`. -/
def goodModerateRun : TwoClockRun where
  state := fun r _t => ⟨63 - (63 / (2 ^ r) : Nat), 0⟩
  satisfiesConstraints := fun _t => true
  exactCorrect := fun _t => true

/-- Trajectory 2 (Wrong false-consistent attractor, sharper contraction `gamma = 1/4`, `gamma^2 = 1/16`):
    `h(r, t) = (-(63 - 63 / 4^r), 0)` gives exact steps `48, 12, 3, 0, ...` converging 2x faster
    in ratio (4x faster in squared norm) to `(-63, 0)`, satisfies local constraints, yet is globally
    WRONG (`exactCorrect = false`). -/
def wrongSharpRun : TwoClockRun where
  state := fun r _t => ⟨-(63 - (63 / (4 ^ r) : Nat)), 0⟩
  satisfiesConstraints := fun _t => true
  exactCorrect := fun _t => false

private theorem goodModerate_step_le (r : Nat) :
    4 * recStepDistSq goodModerateRun 0 (r + 1) ≤ 1 * recStepDistSq goodModerateRun 0 r := by
  match r with
  | 0 => decide
  | 1 => decide
  | 2 => decide
  | 3 => decide
  | 4 => decide
  | 5 => decide
  | r + 6 =>
    have hpow1 : 63 < 2 ^ (r + 6 + 1) := by
      have : 2 ^ 7 ≤ 2 ^ (r + 6 + 1) := Nat.pow_le_pow_right (by omega) (by omega)
      omega
    have hpow2 : 63 < 2 ^ (r + 6 + 1 + 1) := by
      have : 2 ^ 8 ≤ 2 ^ (r + 6 + 1 + 1) := Nat.pow_le_pow_right (by omega) (by omega)
      omega
    have hdiv1 : 63 / 2 ^ (r + 6 + 1) = 0 := Nat.div_eq_of_lt hpow1
    have hdiv2 : 63 / 2 ^ (r + 6 + 1 + 1) = 0 := Nat.div_eq_of_lt hpow2
    simp only [recStepDistSq, distSq, goodModerateRun, hdiv1, hdiv2]
    omega

private theorem wrongSharp_step_le (t r : Nat) :
    16 * recStepDistSq wrongSharpRun t (r + 1) ≤ 1 * recStepDistSq wrongSharpRun t r := by
  have hIndep : recStepDistSq wrongSharpRun t (r + 1) = recStepDistSq wrongSharpRun 0 (r + 1) ∧
                recStepDistSq wrongSharpRun t r = recStepDistSq wrongSharpRun 0 r := ⟨rfl, rfl⟩
  rw [hIndep.1, hIndep.2]
  match r with
  | 0 => decide
  | 1 => decide
  | 2 => decide
  | r + 3 =>
    have hpow1 : 63 < 4 ^ (r + 3 + 1) := by
      have : 4 ^ 4 ≤ 4 ^ (r + 3 + 1) := Nat.pow_le_pow_right (by omega) (by omega)
      omega
    have hpow2 : 63 < 4 ^ (r + 3 + 1 + 1) := by
      have : 4 ^ 5 ≤ 4 ^ (r + 3 + 1 + 1) := Nat.pow_le_pow_right (by omega) (by omega)
      omega
    have hdiv1 : 63 / 4 ^ (r + 3 + 1) = 0 := Nat.div_eq_of_lt hpow1
    have hdiv2 : 63 / 4 ^ (r + 3 + 1 + 1) = 0 := Nat.div_eq_of_lt hpow2
    simp only [recStepDistSq, distSq, wrongSharpRun, hdiv1, hdiv2]
    omega

/-- **Theorem 1(a) — Strict Separation:** State contraction AND symbolic constraint satisfaction
    do NOT imply exact semantic correctness. -/
theorem contraction_and_constraints_do_not_imply_correctness :
    ∃ (run : TwoClockRun) (t p q : Nat),
      IsRecurrentContractive run t p q ∧
      run.satisfiesConstraints t = true ∧
      run.exactCorrect t = false := by
  refine ⟨wrongSharpRun, 0, 1, 16, ?_, rfl, rfl⟩
  exact ⟨by omega, by omega, wrongSharp_step_le 0⟩

/-- **CE-NK02-A — Wrong-Attractor Basin Sharpening:** There exist two locally constraint-satisfying
    contractive trajectories where Trajectory 2 has a strictly tighter contraction bound
    (`1/16 < 1/4` in squared norm, i.e., `gamma_2 = 1/4 < 1/2 = gamma_1`) yet drops exact
    correctness from `true` to `false` and enters False Consistency. -/
theorem sharper_contraction_degrades_correctness :
    ∃ (rGood rWrong : TwoClockRun) (p1 q1 p2 q2 : Nat),
      IsRecurrentContractive rGood 0 p1 q1 ∧
      IsRecurrentContractive rWrong 0 p2 q2 ∧
      p2 * q1 < p1 * q2 ∧
      rGood.satisfiesConstraints 0 = true ∧
      rWrong.satisfiesConstraints 0 = true ∧
      rGood.exactCorrect 0 = true ∧
      rWrong.exactCorrect 0 = false ∧
      IsFalseConsistent rWrong 0 p2 q2 := by
  have hGood : IsRecurrentContractive goodModerateRun 0 1 4 :=
    ⟨by omega, by omega, goodModerate_step_le⟩
  have hWrong : IsRecurrentContractive wrongSharpRun 0 1 16 :=
    ⟨by omega, by omega, wrongSharp_step_le 0⟩
  exact ⟨goodModerateRun, wrongSharpRun, 1, 4, 1, 16,
    hGood, hWrong, by omega, rfl, rfl, rfl, rfl, ⟨hWrong, rfl, rfl⟩⟩

/-- Dark-fiber reflected twin of any run: identical norms, step displacements, contraction ratio,
    and local constraint satisfaction, but opposite exact semantic correctness. -/
def darkFiberTwin (run : TwoClockRun) : TwoClockRun where
  state := fun r t => darkFiberReflect (run.state r t)
  satisfiesConstraints := run.satisfiesConstraints
  exactCorrect := fun t => !run.exactCorrect t

theorem darkFiberTwin_preserves_contraction (run : TwoClockRun) (t p q : Nat)
    (hcon : IsRecurrentContractive run t p q) :
    IsRecurrentContractive (darkFiberTwin run) t p q := by
  refine ⟨hcon.1, hcon.2.1, fun r => ?_⟩
  have h1 : recStepDistSq (darkFiberTwin run) t (r + 1) = recStepDistSq run t (r + 1) :=
    darkFiberReflect_preserves_distSq _ _
  have h0 : recStepDistSq (darkFiberTwin run) t r = recStepDistSq run t r :=
    darkFiberReflect_preserves_distSq _ _
  rw [h1, h0]
  exact hcon.2.2 r

theorem darkFiberTwin_identical_profile (run : TwoClockRun) (t : Nat) :
    profileAt (darkFiberTwin run) t = profileAt run t := by
  apply profileAt_eq_of_eq
  · intro r; exact darkFiberReflect_preserves_normSq _
  · intro r; exact darkFiberReflect_preserves_distSq _ _
  · rfl

/-- **CE-NK02-B — Quotient / Dark-Fiber Observer Indistinguishability:**
    For ANY deterministic observer `obs : ContractionProfile -> Bool` relying solely on
    visit norms, step displacements, contraction profile, and local constraint satisfaction,
    there exist two contractive, constraint-satisfying trajectories with identical observable
    profile where `obs` MUST misclassify at least one trajectory (irreducible 50% twin error). -/
theorem contraction_observer_indistinguishable_on_dark_fiber
    (obs : ContractionProfile → Bool) :
    ∃ (rPlus rMinus : TwoClockRun),
      IsRecurrentContractive rPlus 0 1 16 ∧
      IsRecurrentContractive rMinus 0 1 16 ∧
      profileAt rPlus 0 = profileAt rMinus 0 ∧
      rPlus.exactCorrect 0 = true ∧
      rMinus.exactCorrect 0 = false ∧
      (obs (profileAt rPlus 0) ≠ rPlus.exactCorrect 0 ∨
       obs (profileAt rMinus 0) ≠ rMinus.exactCorrect 0) := by
  let rMinus := wrongSharpRun
  let rPlus := darkFiberTwin wrongSharpRun
  have hMinus : IsRecurrentContractive rMinus 0 1 16 :=
    ⟨by omega, by omega, wrongSharp_step_le 0⟩
  have hPlus : IsRecurrentContractive rPlus 0 1 16 :=
    darkFiberTwin_preserves_contraction rMinus 0 1 16 hMinus
  have hProf : profileAt rPlus 0 = profileAt rMinus 0 :=
    darkFiberTwin_identical_profile rMinus 0
  refine ⟨rPlus, rMinus, hPlus, hMinus, hProf, rfl, rfl, ?_⟩
  rw [hProf]
  cases h : obs (profileAt rMinus 0)
  · left; simp [rPlus, darkFiberTwin, wrongSharpRun]
  · right; simp [rMinus, wrongSharpRun]

/-- **CE-NK02-C — Two-Clock Premature Lock-In:**
    When the fast recurrent clock contracts (`1/16`) onto a locally valid wrong attractor
    already present across every diffusion step `t`, False Consistency persists uniformly
    across the entire diffusion horizon `t : Nat`. -/
theorem two_clock_premature_lockin_preserves_false_consistency :
    ∃ (run : TwoClockRun), ∀ t : Nat, IsFalseConsistent run t 1 16 := by
  refine ⟨wrongSharpRun, fun t => ?_⟩
  exact ⟨⟨by omega, by omega, wrongSharp_step_le t⟩, rfl, rfl⟩

/-- **CE-NK02-D — Simpson's-Paradox Domain-Difficulty Reversal:**
    Finite 2-family dataset (40 roots total):
      - Family A: High contraction = 8/10 (80%) < Low contraction = 9/10 (90%)
      - Family B: High contraction = 0/5  (0%)  < Low contraction = 3/15 (20%)
      - Pooled  : High contraction = 8/15 (53.3%) > Low contraction = 12/25 (48.0%)
    Proves via exact integer cross-multiplication that aggregate pooled correlation can be
    strictly positive even when EVERY individual task family has strictly negative slope. -/
theorem simpson_domain_mixture_reversal :
    let a_hi_ok := 8;  let a_hi_n := 10
    let a_lo_ok := 9;  let a_lo_n := 10
    let b_hi_ok := 0;  let b_hi_n := 5
    let b_lo_ok := 3;  let b_lo_n := 15
    -- Family A: high contraction strictly WORSE than low contraction (8/10 < 9/10)
    (a_hi_ok * a_lo_n < a_lo_ok * a_hi_n) ∧
    -- Family B: high contraction strictly WORSE than low contraction (0/5 < 3/15)
    (b_hi_ok * b_lo_n < b_lo_ok * b_hi_n) ∧
    -- Pooled aggregate: high contraction strictly BETTER than low contraction (8/15 > 12/25)
    ((a_hi_ok + b_hi_ok) * (a_lo_n + b_lo_n) > (a_lo_ok + b_lo_ok) * (a_hi_n + b_hi_n)) := by
  decide

/-- **Theorem 2 — Conditional Basin-Soundness Bridge (Hypothesis H1):**
    Recurrent contraction certifies exact correctness IF an external Basin-Soundness
    guarantee H1 holds (every contractive trajectory at step `t` lies in a semantically
    sound basin). Combined with Theorem 1, this isolates H1 as the unobservable axiom
    missing from contraction-only diagnostics. -/
def BasinSoundnessH1 (run : TwoClockRun) (t p q : Nat) : Prop :=
  IsRecurrentContractive run t p q → run.exactCorrect t = true

theorem basin_soundness_implies_correctness_certificate
    (run : TwoClockRun) (t p q : Nat)
    (h1 : BasinSoundnessH1 run t p q)
    (hcon : IsRecurrentContractive run t p q) :
    run.exactCorrect t = true ∧ ¬ IsFalseConsistent run t p q := by
  have hok := h1 hcon
  refine ⟨hok, ?_⟩
  intro hfc
  have hfalse : run.exactCorrect t = false := hfc.2.2
  rw [hok] at hfalse
  exact Bool.noConfusion hfalse

end NietzscheKey02

-- Kernel axiom audit: verify zero `sorryAx` and only standard Lean foundational axioms.
#print axioms NietzscheKey02.geometric_contraction_decay
#print axioms NietzscheKey02.contraction_and_constraints_do_not_imply_correctness
#print axioms NietzscheKey02.sharper_contraction_degrades_correctness
#print axioms NietzscheKey02.contraction_observer_indistinguishable_on_dark_fiber
#print axioms NietzscheKey02.two_clock_premature_lockin_preserves_false_consistency
#print axioms NietzscheKey02.simpson_domain_mixture_reversal
#print axioms NietzscheKey02.basin_soundness_implies_correctness_certificate
