/-
  NK-GDL-01: Formal Transition Algebra, Gauge Conjugation, Calibrated Metric Invariance,
  Constructive Separation Counterexamples, and Non-Compensatory Three-Layer Verdict Soundness.

  Compiled in pure Lean 4.35.0 core (no Mathlib dependency), `-DwarningAsError=true`,
  ZERO `sorry`, standard Lean kernel axioms only (verified via `#print axioms` below).

  Theorems:
    1. `gauge_conjugation_iterates_from` & `gauge_conjugation_iterates`:
       Step-wise visit-indexed gauge conjugation transfers inductively to all k-step iterates.
    2. `conjugation_transfers_semantic_commutation` & `conjugation_transfers_k_step_semantic_commutation`:
       Conditional identity showing dynamical gauge conjugation + gauge-covariant semantic decoding
       transfers semantic commutation with oracle operator `T` from source to target model.
    3. `metric_conjugation_preserves_distance` & `raw_metric_not_gl_invariant`:
       Transported (calibrated/pullback) metric strictly preserves distances under any visit gauge
       bijection, whereas raw Euclidean distance AND step contraction ratio fail invariance under
       a positive diagonal factor-2 coordinate rescaling `(x, y) ↦ (2x, y)` (flipping a strictly
       contractive step `4 < 9` into a strictly expansive step `16 > 9`).
    4. `counterexample_static_alignment_not_dynamical_conjugation`:
       Explicit finite-state witness (`Fin 2`) with identical per-visit reachable state sets at
       every visit `r` (exact identity static alignment), yet failing dynamical conjugation under
       the static alignment and admitting no time-homogeneous conjugating map.
    5. `counterexample_geometric_alignment_not_semantic_alignment`:
       Explicit finite-state witness (`Fin 3`) with identical state manifolds and exact zero-error
       dynamical gauge conjugation `g_{r+1} ∘ Φ_r = Φ'_r ∘ g_r`, yet Model A achieves 100%
       semantic commutation with oracle `T` while Model B fails for every state and every visit.
    6. `counterexample_invariance_not_equivariance`:
       Explicit witness on `Vec2` where scalar observable `f` is strictly `G`-invariant both
       statically (`f (g v) = f v`) and across transitions (`f (Φ_r (g v)) = f (Φ_r v)`), while
       the underlying transition operator `Φ` strictly fails `G`-equivariance.
    7. `counterexample_contraction_without_semantic_resolution`:
       Exact witness linking NK-02 into NK-GDL-01 where recurrent step contraction strictly
       improves (`1/16 < 1/4` in squared norm) while constraint violation count strictly worsens.
    8. `non_compensatory_three_layer_gate_sound` & `layers_1_2_cannot_override_layer_3_failure`:
       Fail-closed soundness of the 3-layer NK-GDL-01 verdict contract (Layer 1 Coordinate
       Geometry, Layer 2 Shared Dynamical Structure, Layer 3 Behavioral Semantic Evidence &
       EvalMath Gate): passing Layers 1 and 2 can never override a Layer 3 failure.
-/

namespace NkGdl01

/-! ## Section 1: Transition Systems, Visit-Indexed Gauges, and Finite-Step Conjugation -/

/-- A visit-indexed discrete recurrent transition system `Φ_r : S → S`. -/
structure TransitionSystem (S : Type) where
  step : Nat → S → S

/-- Composed `k`-step transition starting at visit `r0`:
    `iterateFrom sys r0 0 x = x`,
    `iterateFrom sys r0 (k + 1) x = sys.step (r0 + k) (iterateFrom sys r0 k x)`. -/
def iterateFrom {S : Type} (sys : TransitionSystem S) (r0 : Nat) : Nat → S → S
  | 0, x => x
  | k + 1, x => sys.step (r0 + k) (iterateFrom sys r0 k x)

/-- Composed `k`-step transition from visit `0`: `Φ^{(k)} = Φ_{k-1} ∘ ... ∘ Φ_0`. -/
def iterate {S : Type} (sys : TransitionSystem S) (k : Nat) (x : S) : S :=
  iterateFrom sys 0 k x

/-- A visit-indexed gauge bijection `g_r : S ≃ S'` with explicit inverse `g_r⁻¹`. -/
structure VisitGauge (S S' : Type) where
  fwd : Nat → S → S'
  inv : Nat → S' → S
  left_inv : ∀ r x, inv r (fwd r x) = x
  right_inv : ∀ r y, fwd r (inv r y) = y

/-- Step-wise dynamical gauge conjugation: `g_{r+1} ∘ Φ_r = Φ'_r ∘ g_r` for every visit `r`. -/
def StepConjugated {S S' : Type}
    (sys : TransitionSystem S) (sys' : TransitionSystem S') (g : VisitGauge S S') : Prop :=
  ∀ r x, g.fwd (r + 1) (sys.step r x) = sys'.step r (g.fwd r x)

/-- **Theorem 1a (General Finite-Step Transition Algebra Homomorphism):**
    Step-wise gauge conjugation propagates inductively from any starting visit `r0`
    across `k` composed recurrent transitions. -/
theorem gauge_conjugation_iterates_from {S S' : Type}
    (sys : TransitionSystem S) (sys' : TransitionSystem S') (g : VisitGauge S S')
    (hconj : StepConjugated sys sys' g) :
    ∀ (r0 k : Nat) (x : S),
      g.fwd (r0 + k) (iterateFrom sys r0 k x) = iterateFrom sys' r0 k (g.fwd r0 x) := by
  intro r0 k x
  induction k with
  | zero =>
    simp [iterateFrom]
  | succ k ih =>
    have hidx : r0 + (k + 1) = (r0 + k) + 1 := by omega
    rw [hidx]
    simp only [iterateFrom]
    rw [hconj (r0 + k) (iterateFrom sys r0 k x), ih]

/-- **Theorem 1 (`gauge_conjugation_iterates`):**
    If visit-indexed gauge bijections `g_r` satisfy `g_{r+1} ∘ Φ_r = Φ'_r ∘ g_r` at every step,
    then the `k`-step composed dynamics commutes: `g_k ∘ Φ^{(k)} = Φ'^{(k)} ∘ g_0`. -/
theorem gauge_conjugation_iterates {S S' : Type}
    (sys : TransitionSystem S) (sys' : TransitionSystem S') (g : VisitGauge S S')
    (hconj : StepConjugated sys sys' g) (k : Nat) (x : S) :
    g.fwd k (iterate sys k x) = iterate sys' k (g.fwd 0 x) := by
  have h := gauge_conjugation_iterates_from sys sys' g hconj 0 k x
  simpa [iterate] using h

/-! ## Section 2: Conditional Semantic Commutation Transfer -/

/-- Exact `k`-fold iterate of an autonomous semantic oracle operator `T : M → M`. -/
def iterateOp {M : Type} (T : M → M) : Nat → M → M
  | 0, m => m
  | k + 1, m => T (iterateOp T k m)

/-- **Theorem 2 (`conjugation_transfers_semantic_commutation`):**
    If:
      (i)   dynamical gauge conjugation `g_{r+1} ∘ Φ_r = Φ'_r ∘ g_r` holds at step `r`,
      (ii)  semantic decoding is gauge-covariant (`π_r = π'_r ∘ g_r` and `π_{r+1} = π'_{r+1} ∘ g_{r+1}`), and
      (iii) the source model satisfies semantic commutation `π_{r+1} ∘ Φ_r = T ∘ π_r`,
    then the target model satisfies semantic commutation `π'_{r+1} ∘ Φ'_r = T ∘ π'_r`. -/
theorem conjugation_transfers_semantic_commutation {S S' M : Type}
    (sys : TransitionSystem S) (sys' : TransitionSystem S') (g : VisitGauge S S')
    (pi : Nat → S → M) (pi' : Nat → S' → M) (T : M → M) (r : Nat)
    (hconj : ∀ x, g.fwd (r + 1) (sys.step r x) = sys'.step r (g.fwd r x))
    (hcov0 : ∀ x, pi r x = pi' r (g.fwd r x))
    (hcov1 : ∀ x, pi (r + 1) x = pi' (r + 1) (g.fwd (r + 1) x))
    (hcomm : ∀ x, pi (r + 1) (sys.step r x) = T (pi r x)) :
    ∀ y : S', pi' (r + 1) (sys'.step r y) = T (pi' r y) := by
  intro y
  let x := g.inv r y
  calc
    pi' (r + 1) (sys'.step r y)
        = pi' (r + 1) (sys'.step r (g.fwd r x)) := by rw [g.right_inv r y]
    _   = pi' (r + 1) (g.fwd (r + 1) (sys.step r x)) := by rw [← hconj x]
    _   = pi (r + 1) (sys.step r x) := by rw [← hcov1 (sys.step r x)]
    _   = T (pi r x) := by rw [hcomm x]
    _   = T (pi' r (g.fwd r x)) := by rw [hcov0 x]
    _   = T (pi' r y) := by rw [g.right_inv r y]

/-- **Theorem 2b (Multi-Step Semantic Commutation Transfer):**
    Under full step conjugation, gauge-covariant decoding at all visits, and source semantic
    commutation at every step, target `k`-step dynamics commutes with `T^k`. -/
theorem conjugation_transfers_k_step_semantic_commutation {S S' M : Type}
    (sys : TransitionSystem S) (sys' : TransitionSystem S') (g : VisitGauge S S')
    (pi : Nat → S → M) (pi' : Nat → S' → M) (T : M → M)
    (hconj : StepConjugated sys sys' g)
    (hcov : ∀ r x, pi r x = pi' r (g.fwd r x))
    (hcomm : ∀ r x, pi (r + 1) (sys.step r x) = T (pi r x)) :
    ∀ (k : Nat) (y : S'), pi' k (iterate sys' k y) = iterateOp T k (pi' 0 y) := by
  intro k y
  induction k with
  | zero =>
    rfl
  | succ k ih =>
    have hstep :=
      conjugation_transfers_semantic_commutation
        sys sys' g pi pi' T k (hconj k) (hcov k) (hcov (k + 1)) (hcomm k)
    have h0k : 0 + k = k := Nat.zero_add k
    simp only [iterate, iterateFrom, iterateOp, h0k]
    rw [hstep (iterateFrom sys' 0 k y)]
    exact congrArg T ih

/-! ## Section 3: Calibrated Metric Invariance vs. Raw Euclidean GL Non-Invariance -/

/-- Pullback / transported metric under visit-indexed coordinate gauge `g_r`:
    `d'_r(x', y') := d(g_r⁻¹(x'), g_r⁻¹(y'))`. -/
def transportedMetric {S S' D : Type}
    (d : S → S → D) (g : VisitGauge S S') (r : Nat) (x' y' : S') : D :=
  d (g.inv r x') (g.inv r y')

/-- **Theorem 3a (`metric_conjugation_preserves_distance`):**
    Under any visit-indexed coordinate bijection `g_r`, distance in the transported (calibrated)
    metric is strictly preserved: `d'_r(g_r x, g_r y) = d(x, y)`. -/
theorem metric_conjugation_preserves_distance {S S' D : Type}
    (d : S → S → D) (g : VisitGauge S S') (r : Nat) (x y : S) :
    transportedMetric d g r (g.fwd r x) (g.fwd r y) = d x y := by
  unfold transportedMetric
  rw [g.left_inv r x, g.left_inv r y]

/-- Exact 2D integer state vector for constructive finite-dimensional geometry witnesses. -/
structure Vec2 where
  x : Int
  y : Int
  deriving DecidableEq, Repr

/-- Exact squared Euclidean distance on `Vec2` (no floating-point rounding). -/
def rawDistSq (u v : Vec2) : Nat :=
  let dx := u.x - v.x
  let dy := u.y - v.y
  (dx * dx + dy * dy).toNat

/-- Exact squared Euclidean norm on `Vec2`. -/
def rawNormSq (v : Vec2) : Nat :=
  (v.x * v.x + v.y * v.y).toNat

/-- Positive diagonal coordinate rescaling by factor `2` on the first coordinate: `(x, y) ↦ (2x, y)`. -/
def diagScale2 (v : Vec2) : Vec2 :=
  ⟨2 * v.x, v.y⟩

/-- **Theorem 3b (`raw_metric_not_gl_invariant`):**
    Raw Euclidean distance AND raw step contraction ratio are NOT invariant under a positive
    diagonal coordinate rescaling `D_2(x, y) = (2x, y)`:
      1. Raw squared distance changes (`4 ≠ 1`).
      2. A strictly contractive 3-point trajectory `h0 = (0,0), h1 = (0,3), h2 = (2,3)`
         with `d^2(h2, h1) = 4 < 9 = d^2(h1, h0)` becomes STRICTLY EXPANSIVE after applying `D_2`:
         `d^2(D_2 h2, D_2 h1) = 16 > 9 = d^2(D_2 h1, D_2 h0)`. -/
theorem raw_metric_not_gl_invariant :
    let h0 : Vec2 := ⟨0, 0⟩
    let h1 : Vec2 := ⟨0, 3⟩
    let h2 : Vec2 := ⟨2, 3⟩
    rawDistSq (diagScale2 h0) (diagScale2 ⟨1, 0⟩) ≠ rawDistSq h0 ⟨1, 0⟩
    ∧ rawDistSq h2 h1 < rawDistSq h1 h0
    ∧ rawDistSq (diagScale2 h1) (diagScale2 h0) < rawDistSq (diagScale2 h2) (diagScale2 h1) := by
  decide

/-! ## Section 4: Constructive Separation Counterexamples -/

/-- Exact identity visit gauge on any state space `S`. -/
def idGauge (S : Type) : VisitGauge S S where
  fwd := fun _ x => x
  inv := fun _ x => x
  left_inv := fun _ _ => rfl
  right_inv := fun _ _ => rfl

/-- Static identity transition system on `Fin 2`. -/
def fin2IdSys : TransitionSystem (Fin 2) where
  step := fun _ x => x

/-- Bit-flip (swap) transition system on `Fin 2`: `0 ↦ 1, 1 ↦ 0`. -/
def fin2SwapSys : TransitionSystem (Fin 2) where
  step := fun _ x => ⟨1 - x.val, by omega⟩

/-- **Theorem 4 (`counterexample_static_alignment_not_dynamical_conjugation`):**
    Two recurrent systems on `Fin 2` have IDENTICAL per-visit reachable state sets (every state
    in `Fin 2` is attained at every visit `r` by both systems, so the identity bijection is an
    exact zero-error static alignment at every visit `r`), YET:
      (a) their transition operators do NOT commute with the static identity alignment, and
      (b) NO time-homogeneous map `g : Fin 2 → Fin 2` can conjugate step 0 of `fin2IdSys` to
          `fin2SwapSys`. -/
theorem counterexample_static_alignment_not_dynamical_conjugation :
    (∀ (r : Nat) (s : Fin 2),
      (∃ x0 : Fin 2, iterate fin2IdSys r x0 = s) ∧
      (∃ y0 : Fin 2, iterate fin2SwapSys r y0 = s))
    ∧ ¬ StepConjugated fin2IdSys fin2SwapSys (idGauge (Fin 2))
    ∧ ¬ ∃ g : Fin 2 → Fin 2, ∀ x : Fin 2, g (fin2IdSys.step 0 x) = fin2SwapSys.step 0 (g x) := by
  refine ⟨?_, ?_, ?_⟩
  · intro r s
    constructor
    · refine ⟨s, ?_⟩
      induction r with
      | zero => rfl
      | succ k ih => exact ih
    · have hswap_surj : ∀ (k : Nat) (t : Fin 2), ∃ y0 : Fin 2, iterate fin2SwapSys k y0 = t := by
        intro k
        induction k with
        | zero =>
          intro t; exact ⟨t, rfl⟩
        | succ k ih =>
          intro t
          let t' : Fin 2 := ⟨1 - t.val, by omega⟩
          rcases ih t' with ⟨y0, hy0⟩
          refine ⟨y0, ?_⟩
          change fin2SwapSys.step k (iterate fin2SwapSys k y0) = t
          rw [hy0]
          apply Fin.ext
          change 1 - (1 - t.val) = t.val
          omega
      exact hswap_surj r s
  · intro hconj
    have h0 := hconj 0 ⟨0, by omega⟩
    simp [idGauge, fin2IdSys, fin2SwapSys] at h0
  · rintro ⟨g, hg⟩
    have h0 := hg ⟨0, by omega⟩
    simp only [fin2IdSys, fin2SwapSys] at h0
    have hval := congrArg Fin.val h0
    dsimp at hval
    omega

/-- Cyclic forward shift on `Fin 3`: `x ↦ (x + 1) mod 3`. -/
def fin3FwdSys : TransitionSystem (Fin 3) where
  step := fun _ x => ⟨(x.val + 1) % 3, Nat.mod_lt _ (by omega)⟩

/-- Cyclic reverse shift on `Fin 3`: `x ↦ (x + 2) mod 3`. -/
def fin3RevSys : TransitionSystem (Fin 3) where
  step := fun _ x => ⟨(x.val + 2) % 3, Nat.mod_lt _ (by omega)⟩

/-- Reflection involution on `Fin 3`: `0 ↦ 0, 1 ↦ 2, 2 ↦ 1`. -/
def fin3Reflect (x : Fin 3) : Fin 3 :=
  ⟨(3 - x.val) % 3, Nat.mod_lt _ (by omega)⟩

def fin3ReflectGauge : VisitGauge (Fin 3) (Fin 3) where
  fwd := fun _ => fin3Reflect
  inv := fun _ => fin3Reflect
  left_inv := fun _ x => by
    apply Fin.ext
    change (3 - (3 - x.val) % 3) % 3 = x.val
    omega
  right_inv := fun _ y => by
    apply Fin.ext
    change (3 - (3 - y.val) % 3) % 3 = y.val
    omega

/-- **Theorem 5 (`counterexample_geometric_alignment_not_semantic_alignment`):**
    Two recurrent systems on the exact same finite manifold `Fin 3` satisfy:
      (a) IDENTICAL per-visit reachable state manifolds (all of `Fin 3` at every visit),
      (b) EXACT dynamical gauge conjugation `g_{r+1} ∘ Φ_r = Φ'_r ∘ g_r` (zero conjugation error),
      (c) Under shared semantic decoder `π_r(x) = x` and oracle operator `T(m) = (m + 1) mod 3`,
          Model A satisfies 100% semantic commutation (`∀ r x, π_{r+1}(Φ_r(x)) = T(π_r(x))`),
          while Model B achieves 0% semantic commutation (`∀ r x, π_{r+1}(Φ'_r(x)) ≠ T(π_r(x))`).
    Shows why gauge-covariant semantic decoding in Theorem 2 is non-redundant. -/
theorem counterexample_geometric_alignment_not_semantic_alignment :
    let pi : Nat → Fin 3 → Fin 3 := fun _ x => x
    let T : Fin 3 → Fin 3 := fun m => ⟨(m.val + 1) % 3, Nat.mod_lt _ (by omega)⟩
    StepConjugated fin3FwdSys fin3RevSys fin3ReflectGauge
    ∧ (∀ (r : Nat) (s : Fin 3),
        (∃ x0 : Fin 3, iterate fin3FwdSys r x0 = s) ∧
        (∃ y0 : Fin 3, iterate fin3RevSys r y0 = s))
    ∧ (∀ (r : Nat) (x : Fin 3), pi (r + 1) (fin3FwdSys.step r x) = T (pi r x))
    ∧ (∀ (r : Nat) (x : Fin 3), pi (r + 1) (fin3RevSys.step r x) ≠ T (pi r x)) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro r x
    apply Fin.ext
    change (3 - (x.val + 1) % 3) % 3 = ((3 - x.val) % 3 + 2) % 3
    omega
  · intro r s
    have hfwd_surj : ∀ (k : Nat) (t : Fin 3), ∃ x0 : Fin 3, iterate fin3FwdSys k x0 = t := by
      intro k
      induction k with
      | zero => intro t; exact ⟨t, rfl⟩
      | succ k ih =>
        intro t
        let prev : Fin 3 := ⟨(t.val + 2) % 3, Nat.mod_lt _ (by omega)⟩
        rcases ih prev with ⟨x0, hx0⟩
        refine ⟨x0, ?_⟩
        change fin3FwdSys.step k (iterate fin3FwdSys k x0) = t
        rw [hx0]
        apply Fin.ext
        change ((t.val + 2) % 3 + 1) % 3 = t.val
        omega
    have hrev_surj : ∀ (k : Nat) (t : Fin 3), ∃ y0 : Fin 3, iterate fin3RevSys k y0 = t := by
      intro k
      induction k with
      | zero => intro t; exact ⟨t, rfl⟩
      | succ k ih =>
        intro t
        let prev : Fin 3 := ⟨(t.val + 1) % 3, Nat.mod_lt _ (by omega)⟩
        rcases ih prev with ⟨y0, hy0⟩
        refine ⟨y0, ?_⟩
        change fin3RevSys.step k (iterate fin3RevSys k y0) = t
        rw [hy0]
        apply Fin.ext
        change ((t.val + 1) % 3 + 2) % 3 = t.val
        omega
    exact ⟨hfwd_surj r s, hrev_surj r s⟩
  · intro _r _x
    rfl
  · intro _r x heq
    have hval := congrArg Fin.val heq
    dsimp [fin3RevSys] at hval
    omega

/-- Reflection across the `x = 0` axis on `Vec2` (`Z_2` symmetry generator). -/
def reflectX (v : Vec2) : Vec2 :=
  ⟨-v.x, v.y⟩

/-- Constant-`x` projection transition on `Vec2`: `Φ_r(x, y) = (1, y)`. -/
def biasConstXSys : TransitionSystem Vec2 where
  step := fun _ v => ⟨1, v.y⟩

/-- **Theorem 6 (`counterexample_invariance_not_equivariance`):**
    Scalar observable `f(v) = rawNormSq v` is strictly `G`-invariant under `reflectX` both
    statically (`∀ v, f (g v) = f v`) AND after transition (`∀ r v, f (Φ_r (g v)) = f (Φ_r v)`),
    yet the transition operator `Φ` strictly fails `G`-equivariance
    (`g (Φ_0 (1, 0)) = (-1, 0) ≠ (1, 0) = Φ_0 (g (1, 0))`). -/
theorem counterexample_invariance_not_equivariance :
    (∀ v : Vec2, reflectX (reflectX v) = v)
    ∧ (∀ v : Vec2, rawNormSq (reflectX v) = rawNormSq v)
    ∧ (∀ (r : Nat) (v : Vec2),
        rawNormSq (biasConstXSys.step r (reflectX v)) = rawNormSq (biasConstXSys.step r v))
    ∧ reflectX (biasConstXSys.step 0 ⟨1, 0⟩) ≠ biasConstXSys.step 0 (reflectX ⟨1, 0⟩) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro v
    cases v with
    | mk x y => simp [reflectX]
  · intro v
    simp [rawNormSq, reflectX, Int.neg_mul_neg]
  · intro _r _v
    rfl
  · decide

/-! ## Section 5: Linking NK-02 Contraction into NK-GDL-01 Semantic Resolution -/

/-- Visit-indexed trajectory paired with a discrete constraint-violation count per visit. -/
structure ContractionTrajectory where
  state : Nat → Vec2
  violations : Nat → Nat

/-- Squared Euclidean displacement at visit step `r → r + 1`. -/
def stepDistSq (tr : ContractionTrajectory) (r : Nat) : Nat :=
  rawDistSq (tr.state (r + 1)) (tr.state r)

/-- Exact integer-ratio recurrent contraction predicate: `q * d^2(r+1) ≤ p * d^2(r)` with `0 < p < q`. -/
def IsContractive (tr : ContractionTrajectory) (p q : Nat) : Prop :=
  0 < p ∧ p < q ∧ ∀ r : Nat, q * stepDistSq tr (r + 1) ≤ p * stepDistSq tr r

/-- Moderate contraction (`γ = 1/2`, `γ² = 1/4`) that resolves constraint violations (`2 → 1 → 0`). -/
def trajModerateResolved : ContractionTrajectory where
  state := fun r => ⟨63 - (63 / (2 ^ r) : Nat), 0⟩
  violations := fun r => match r with
    | 0 => 2
    | 1 => 1
    | _ => 0

/-- Sharper contraction (`γ = 1/4`, `γ² = 1/16`) that locks into a violating attractor (`1 → 3`). -/
def trajSharpViolating : ContractionTrajectory where
  state := fun r => ⟨-(63 - (63 / (4 ^ r) : Nat)), 0⟩
  violations := fun r => match r with
    | 0 => 1
    | _ => 3

private theorem trajModerate_step_le (r : Nat) :
    4 * stepDistSq trajModerateResolved (r + 1) ≤ 1 * stepDistSq trajModerateResolved r := by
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
    simp only [stepDistSq, rawDistSq, trajModerateResolved, hdiv1, hdiv2]
    omega

private theorem trajSharp_step_le (r : Nat) :
    16 * stepDistSq trajSharpViolating (r + 1) ≤ 1 * stepDistSq trajSharpViolating r := by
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
    simp only [stepDistSq, rawDistSq, trajSharpViolating, hdiv1, hdiv2]
    omega

/-- **Theorem 7 (`counterexample_contraction_without_semantic_resolution`):**
    Exact witness where recurrent step contraction improves strictly (`1/16 < 1/4` in squared norm)
    while semantic constraint violation count strictly worsens (`0 < 3` at terminal visit `r = 3`,
    and violations increase from `1` to `3` along the sharper-contracting trajectory). -/
theorem counterexample_contraction_without_semantic_resolution :
    ∃ (trMod trSharp : ContractionTrajectory) (p1 q1 p2 q2 : Nat),
      IsContractive trMod p1 q1
      ∧ IsContractive trSharp p2 q2
      ∧ p2 * q1 < p1 * q2
      ∧ trMod.violations 3 < trMod.violations 0
      ∧ trSharp.violations 0 < trSharp.violations 3
      ∧ trMod.violations 3 < trSharp.violations 3 := by
  refine ⟨trajModerateResolved, trajSharpViolating, 1, 4, 1, 16,
    ⟨by omega, by omega, trajModerate_step_le⟩,
    ⟨by omega, by omega, trajSharp_step_le⟩,
    by omega, by decide, by decide, by decide⟩

/-! ## Section 6: Soundness of the Non-Compensatory Three-Layer Verdict Gate -/

/-- Three-layer NK-GDL-01 release/promotion verdict. -/
inductive ThreeLayerVerdict where
  | promoteToConfirm
  | holdDevBlocked
  | holdDiagnosticOnly
  deriving DecidableEq, Repr

/-- Structured input to the non-compensatory 3-layer gate:
    - Layer 1: Coordinate Geometry (`l1CoordGeomScore ≥ l1CoordGeomFloor`)
    - Layer 2: Shared Dynamical Structure (`l2DynamicalScore ≥ l2DynamicalFloor`)
    - Layer 3: Behavioral Semantic Evidence (`l3SemanticScore ≥ l3SemanticFloor` AND `evalMathGateReady = true`)
    - Custody: `sealedConfirmUntouched = true` -/
structure ThreeLayerGateContract where
  sealedConfirmUntouched : Bool
  l1CoordGeomScore : Int
  l1CoordGeomFloor : Int
  l2DynamicalScore : Int
  l2DynamicalFloor : Int
  l3SemanticScore : Int
  l3SemanticFloor : Int
  evalMathGateReady : Bool
  claimedVerdict : ThreeLayerVerdict

/-- Fail-closed non-compensatory verifier for the 3-layer verdict contract. -/
def verifyThreeLayerGate (c : ThreeLayerGateContract) : Bool :=
  c.sealedConfirmUntouched
  && match c.claimedVerdict with
     | .promoteToConfirm =>
         decide (c.l1CoordGeomScore ≥ c.l1CoordGeomFloor)
         && decide (c.l2DynamicalScore ≥ c.l2DynamicalFloor)
         && decide (c.l3SemanticScore ≥ c.l3SemanticFloor)
         && c.evalMathGateReady
     | .holdDevBlocked => true
     | .holdDiagnosticOnly => true

/-- **Theorem 8a (`non_compensatory_three_layer_gate_sound`):**
    If `verifyThreeLayerGate c = true`, then:
      (a) sealed confirmation cohorts remain strictly untouched, and
      (b) `claimedVerdict = promoteToConfirm` is possible ONLY when Layer 1 (Coordinate Geometry),
          Layer 2 (Shared Dynamical Structure), Layer 3 (Behavioral Semantic Evidence), AND the
          official EvalMath statistical gate ALL pass simultaneously. -/
theorem non_compensatory_three_layer_gate_sound (c : ThreeLayerGateContract)
    (hok : verifyThreeLayerGate c = true) :
    c.sealedConfirmUntouched = true
    ∧ (c.claimedVerdict = .promoteToConfirm →
         c.l1CoordGeomScore ≥ c.l1CoordGeomFloor
         ∧ c.l2DynamicalScore ≥ c.l2DynamicalFloor
         ∧ c.l3SemanticScore ≥ c.l3SemanticFloor
         ∧ c.evalMathGateReady = true) := by
  unfold verifyThreeLayerGate at hok
  simp only [Bool.and_eq_true] at hok
  rcases hok with ⟨hseal, hverd⟩
  refine ⟨hseal, ?_⟩
  intro hprom
  rw [hprom] at hverd
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hverd
  exact ⟨hverd.1.1.1, hverd.1.1.2, hverd.1.2, hverd.2⟩

/-- **Theorem 8b (`layers_1_2_cannot_override_layer_3_failure`):**
    Non-compensatory separation across layers: for ANY arbitrarily high Layer 1 (Coordinate
    Geometry) and Layer 2 (Shared Dynamical Structure) scores, if Layer 3 behavioral/commutation
    evidence fails (`l3SemanticScore < l3SemanticFloor` OR `evalMathGateReady = false`), then
    claiming `promoteToConfirm` MUST be rejected (`verifyThreeLayerGate c = false`). -/
theorem layers_1_2_cannot_override_layer_3_failure (c : ThreeLayerGateContract)
    (hprom : c.claimedVerdict = .promoteToConfirm)
    (hl3Fail : c.l3SemanticScore < c.l3SemanticFloor ∨ c.evalMathGateReady = false) :
    verifyThreeLayerGate c = false := by
  unfold verifyThreeLayerGate
  rw [hprom]
  rcases hl3Fail with hsem | heval
  · have hdec : decide (c.l3SemanticScore ≥ c.l3SemanticFloor) = false :=
      decide_eq_false (by omega)
    simp [hdec]
  · simp [heval]

end NkGdl01

/-! ## Kernel Axiom Audit (ZERO `sorryAx`; standard Lean axioms only) -/

#print axioms NkGdl01.gauge_conjugation_iterates_from
#print axioms NkGdl01.gauge_conjugation_iterates
#print axioms NkGdl01.conjugation_transfers_semantic_commutation
#print axioms NkGdl01.conjugation_transfers_k_step_semantic_commutation
#print axioms NkGdl01.metric_conjugation_preserves_distance
#print axioms NkGdl01.raw_metric_not_gl_invariant
#print axioms NkGdl01.counterexample_static_alignment_not_dynamical_conjugation
#print axioms NkGdl01.counterexample_geometric_alignment_not_semantic_alignment
#print axioms NkGdl01.counterexample_invariance_not_equivariance
#print axioms NkGdl01.counterexample_contraction_without_semantic_resolution
#print axioms NkGdl01.non_compensatory_three_layer_gate_sound
#print axioms NkGdl01.layers_1_2_cannot_override_layer_3_failure
