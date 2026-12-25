/-
  NK-GDL-02: Formal Foundations of the Perspectival Transition Atlas.

  Compiled in pure Lean 4.35.0 core (no Mathlib dependency), `-DwarningAsError=true`,
  ZERO `sorry`, standard Lean kernel axioms only (verified via `#print axioms` below).

  Theorems:
    1. `partial_commutation_transfer_on_supported_overlap`:
       Conditional transfer of partial semantic commutation across a local chart transition `ψ`
       restricted strictly to a supported overlap region `U` (making zero claim outside `U`).
    2. `partial_commutation_iterates_on_support`:
       Inductive `k`-step propagation of partial semantic commutation along a forward-invariant
       supported region `U`.
    3. `abstention_propagates_observably`:
       Non-support (`π h = none`) maps observably to `none` under `Option.map T_o` (1-step and
       `k`-step), rather than being masked into a default truth label.
    4. `counterexample_local_relational_not_global_relational`:
       Concrete `Fin 4` finite-metric witness with identical unique 1-nearest-neighbor relations
       at every point, yet strictly reversed global pairwise distance rankings.
    5. `counterexample_global_relational_not_metric`:
       Concrete `Fin 3` finite-metric witness with identical global strict pairwise distance
       rankings across all pairs, yet metric distance-ratio preservation fails (`2` vs. `5`).
    6. `counterexample_relational_and_metric_not_transition_dynamics`:
       Concrete `Fin 3` finite-metric witness with identical local relations, global relations,
       AND exact pairwise distances (`d1 = d2`), yet recurrent dynamics fail conjugation under
       every map (hence under every isometry).
    7. `counterexample_common_error_agreement_not_external_truth`:
       Common-error mirage witness: two distinct models share 100% identical local relations,
       global relations, exact metric distances, transition dynamics (`Φ1 = Φ2`), and chart
       predictions, yet both fail external semantic oracle `T_o` on 100% of supported states.
    8. `counterexample_forced_total_completion_creates_false_consistency`:
       Concrete `Fin 2` witness where a partial chart abstains (`none`) on unsupported state `1`
       with 0% false-consistency error, whereas ANY total completion `bar_pi : Fin 2 → Bool`
       commits an error on either `truth = true` or `truth = false`.
    9. `perspectival_atlas_cell_verdict_sound`:
       Exact biconditional soundness of the 4-valued cell classification
       (`RELIABLE_SHARED`, `COMMON_ERROR_MIRAGE`, `CHART_DISAGREE`, `ABSTAIN_UNSUPPORTED`).
   10. `similarity_cannot_override_external_truth_or_abstention`:
       Passing local relational, global relational, calibrated metric, and dynamical transition
       agreement can NEVER promote a cell to `RELIABLE_SHARED` when external support is absent
       (`ABSTAIN_UNSUPPORTED`) or external truth fails (`COMMON_ERROR_MIRAGE` / `CHART_DISAGREE`).
-/

namespace NkGdl02

/-! ## Section 1: Partial Context-Indexed Semantic Charts and Local Overlap Transfer -/

/-- A partial context-indexed semantic chart `(Φ, π)` on state space `V` into semantic space `S`.
    `pi h = none` explicitly represents abstention / unsupported state (never coerced to a default
    truth label). -/
structure PartialChart (V S : Type) where
  pi : V → Option S
  Phi : V → V

/-- Boolean support indicator: `true` iff `chart.pi h` is `some _` (not `none`). -/
def PartialChart.supportedBool {V S : Type} (chart : PartialChart V S) (h : V) : Bool :=
  (chart.pi h).isSome

/-- Propositional support predicate: `chart.pi h ≠ none`. -/
def PartialChart.supported {V S : Type} (chart : PartialChart V S) (h : V) : Prop :=
  chart.pi h ≠ none

/-- `k`-fold iterate of an endomap `f : A → A`. -/
def iterateFn {A : Type} (f : A → A) : Nat → A → A
  | 0, x => x
  | k + 1, x => f (iterateFn f k x)

/-- **Theorem 1 (`partial_commutation_transfer_on_supported_overlap`):**
    Given two local partial charts `c1 = (Φ1, π1)` and `c2 = (Φ2, π2)`, a supported overlap region
    `U : V1 → Prop`, and a chart transition `psi : V1 → V2` satisfying on `U`:
      (a) local dynamical conjugation: `psi (Φ1 h) = Φ2 (psi h)`,
      (b) chart semantic agreement on `U` and `Φ1(U)`:
          `π2 (psi h) = π1 h` and `π2 (psi (Φ1 h)) = π1 (Φ1 h)`, and
      (c) Chart 1 partial commutation: `π1 (Φ1 h) = Option.map T_o (π1 h)`,
    THEN Chart 2 satisfies `π2 (Φ2 (psi h)) = Option.map T_o (π2 (psi h))` and preserves support
    for all `h ∈ U` — making ZERO claim outside `U`. -/
theorem partial_commutation_transfer_on_supported_overlap
    {V1 V2 S : Type}
    (c1 : PartialChart V1 S) (c2 : PartialChart V2 S)
    (T_o : S → S) (U : V1 → Prop) (psi : V1 → V2)
    (hsupp : ∀ h, U h → c1.supported h)
    (hconj : ∀ h, U h → psi (c1.Phi h) = c2.Phi (psi h))
    (hagree0 : ∀ h, U h → c2.pi (psi h) = c1.pi h)
    (hagree1 : ∀ h, U h → c2.pi (psi (c1.Phi h)) = c1.pi (c1.Phi h))
    (hcomm1 : ∀ h, U h → c1.pi (c1.Phi h) = Option.map T_o (c1.pi h)) :
    ∀ h, U h →
      c2.pi (c2.Phi (psi h)) = Option.map T_o (c2.pi (psi h))
      ∧ c2.supported (psi h)
      ∧ c2.supported (c2.Phi (psi h)) := by
  intro h hU
  have hcomm2 : c2.pi (c2.Phi (psi h)) = Option.map T_o (c2.pi (psi h)) := by
    calc
      c2.pi (c2.Phi (psi h))
          = c2.pi (psi (c1.Phi h)) := by rw [← hconj h hU]
      _   = c1.pi (c1.Phi h) := hagree1 h hU
      _   = Option.map T_o (c1.pi h) := hcomm1 h hU
      _   = Option.map T_o (c2.pi (psi h)) := by rw [← hagree0 h hU]
  have hsupp2 : c2.supported (psi h) := by
    unfold PartialChart.supported
    rw [hagree0 h hU]
    exact hsupp h hU
  have hsupp2_step : c2.supported (c2.Phi (psi h)) := by
    unfold PartialChart.supported
    rw [hcomm2]
    cases hpi : c2.pi (psi h) with
    | none =>
      exact False.elim (hsupp2 hpi)
    | some s =>
      intro hnone
      cases hnone
  exact ⟨hcomm2, hsupp2, hsupp2_step⟩

/-- **Theorem 2 (`partial_commutation_iterates_on_support`):**
    If `U : V → Prop` is a forward-invariant supported region of `chart` on which 1-step partial
    commutation `π (Φ h) = Option.map T_o (π h)` holds, then `k`-step partial commutation
    `π (Φ^k h) = Option.map (T_o^k) (π h)` and support hold for every `k : Nat` and `h ∈ U`. -/
theorem partial_commutation_iterates_on_support
    {V S : Type}
    (chart : PartialChart V S) (T_o : S → S) (U : V → Prop)
    (hsupp : ∀ h, U h → chart.supported h)
    (hinv : ∀ h, U h → U (chart.Phi h))
    (hcomm : ∀ h, U h → chart.pi (chart.Phi h) = Option.map T_o (chart.pi h)) :
    ∀ (k : Nat) (h : V), U h →
      chart.pi (iterateFn chart.Phi k h) = Option.map (iterateFn T_o k) (chart.pi h)
      ∧ chart.supported (iterateFn chart.Phi k h) := by
  have hU_iter : ∀ (n : Nat) (h : V), U h → U (iterateFn chart.Phi n h) := by
    intro n
    induction n with
    | zero => intro h hU; exact hU
    | succ n ih => intro h hU; exact hinv _ (ih h hU)
  intro k h hU
  induction k with
  | zero =>
    refine ⟨?_, hsupp h hU⟩
    change chart.pi h = Option.map (iterateFn T_o 0) (chart.pi h)
    cases chart.pi h with
    | none => rfl
    | some s => rfl
  | succ k ih =>
    have hUk : U (iterateFn chart.Phi k h) := hU_iter k h hU
    have hUk1 : U (iterateFn chart.Phi (k + 1) h) := hU_iter (k + 1) h hU
    refine ⟨?_, hsupp _ hUk1⟩
    change chart.pi (chart.Phi (iterateFn chart.Phi k h)) =
      Option.map (iterateFn T_o (k + 1)) (chart.pi h)
    rw [hcomm _ hUk, ih.1]
    cases chart.pi h with
    | none => rfl
    | some s => rfl

/-- **Theorem 3 (`abstention_propagates_observably`):**
    Whenever a partial chart abstains (`π h = none`), mapping the external semantic operator `T_o`
    (1-step or `k`-step) returns `none` rather than fabricating a default truth label; if partial
    commutation holds at `h`, non-support propagates observably to `Φ h`. -/
theorem abstention_propagates_observably
    {V S : Type} (chart : PartialChart V S) (T_o : S → S) (h : V)
    (habst : chart.pi h = none) :
    Option.map T_o (chart.pi h) = none
    ∧ (chart.pi (chart.Phi h) = Option.map T_o (chart.pi h) → chart.pi (chart.Phi h) = none)
    ∧ (∀ k : Nat, Option.map (iterateFn T_o k) (chart.pi h) = none) := by
  refine ⟨?_, ?_, ?_⟩
  · rw [habst]; rfl
  · intro hcomm; rw [hcomm, habst]; rfl
  · intro k; rw [habst]; rfl

/-! ## Section 2: Lattice Separation Counterexamples (Local → Global → Metric → Dynamics) -/

/-- Exact discrete metric axioms on a finite state space `Fin n` with `Nat`-valued distances. -/
abbrev IsFiniteMetric {n : Nat} (d : Fin n → Fin n → Nat) : Prop :=
  (∀ x, d x x = 0)
  ∧ (∀ x y, x ≠ y → 0 < d x y)
  ∧ (∀ x y, d x y = d y x)
  ∧ (∀ x y z, d x z ≤ d x y + d y z)

/-- Unique strict 1-nearest-neighbor relation: `y` is the unique closest distinct neighbor of `x`. -/
abbrev isUniqueLocalNN {n : Nat} (d : Fin n → Fin n → Nat) (x y : Fin n) : Prop :=
  y ≠ x ∧ ∀ z : Fin n, z ≠ x → z ≠ y → d x y < d x z

/-- Concrete `Fin 4` integer distance table `d1`:
    local pairs `{0,1}` (dist 2) and `{2,3}` (dist 3);
    cross-pair distances `d1(1,2)=10 < d1(0,2)=11 < d1(1,3)=12 < d1(0,3)=13`. -/
def d4Local1 (x y : Fin 4) : Nat :=
  match x.val, y.val with
  | 0, 0 | 1, 1 | 2, 2 | 3, 3 => 0
  | 0, 1 | 1, 0 => 2
  | 2, 3 | 3, 2 => 3
  | 1, 2 | 2, 1 => 10
  | 0, 2 | 2, 0 => 11
  | 1, 3 | 3, 1 => 12
  | 0, 3 | 3, 0 => 13
  | _, _ => 0

/-- Concrete `Fin 4` integer distance table `d2`:
    identical unique 1-NN partners `{0,1}` (dist 3) and `{2,3}` (dist 2);
    strictly reversed cross-pair ranking `d2(0,3)=10 < d2(1,3)=11 < d2(0,2)=12 < d2(1,2)=13`. -/
def d4Local2 (x y : Fin 4) : Nat :=
  match x.val, y.val with
  | 0, 0 | 1, 1 | 2, 2 | 3, 3 => 0
  | 0, 1 | 1, 0 => 3
  | 2, 3 | 3, 2 => 2
  | 0, 3 | 3, 0 => 10
  | 1, 3 | 3, 1 => 11
  | 0, 2 | 2, 0 => 12
  | 1, 2 | 2, 1 => 13
  | _, _ => 0

/-- **Theorem 4 (`counterexample_local_relational_not_global_relational`):**
    Lattice separation 1 (`Fin 4` finite-metric witness): `d4Local1` and `d4Local2` are exact
    metrics with 100% IDENTICAL unique 1-nearest-neighbor relations at every point
    (`NN(0)=1, NN(1)=0, NN(2)=3, NN(3)=2`), yet strictly opposite global pairwise distance
    rankings across both local-pair scales (`2 < 3` vs. `3 > 2`) and all four cross-pair
    distances (`10 < 11 < 12 < 13` vs. `13 > 12 > 11 > 10`). -/
theorem counterexample_local_relational_not_global_relational :
    IsFiniteMetric d4Local1
    ∧ IsFiniteMetric d4Local2
    ∧ (∀ x : Fin 4, ∃ y : Fin 4, isUniqueLocalNN d4Local1 x y)
    ∧ (∀ x y : Fin 4, isUniqueLocalNN d4Local1 x y ↔ isUniqueLocalNN d4Local2 x y)
    ∧ (d4Local1 ⟨0, by omega⟩ ⟨1, by omega⟩ < d4Local1 ⟨2, by omega⟩ ⟨3, by omega⟩
       ∧ d4Local2 ⟨2, by omega⟩ ⟨3, by omega⟩ < d4Local2 ⟨0, by omega⟩ ⟨1, by omega⟩)
    ∧ (d4Local1 ⟨1, by omega⟩ ⟨2, by omega⟩ < d4Local1 ⟨0, by omega⟩ ⟨2, by omega⟩
       ∧ d4Local1 ⟨0, by omega⟩ ⟨2, by omega⟩ < d4Local1 ⟨1, by omega⟩ ⟨3, by omega⟩
       ∧ d4Local1 ⟨1, by omega⟩ ⟨3, by omega⟩ < d4Local1 ⟨0, by omega⟩ ⟨3, by omega⟩)
    ∧ (d4Local2 ⟨0, by omega⟩ ⟨3, by omega⟩ < d4Local2 ⟨1, by omega⟩ ⟨3, by omega⟩
       ∧ d4Local2 ⟨1, by omega⟩ ⟨3, by omega⟩ < d4Local2 ⟨0, by omega⟩ ⟨2, by omega⟩
       ∧ d4Local2 ⟨0, by omega⟩ ⟨2, by omega⟩ < d4Local2 ⟨1, by omega⟩ ⟨2, by omega⟩) := by
  decide

/-- Concrete `Fin 3` integer metric `d1`: collinear points `{0, 1, 3}` with distances `1, 2, 3`. -/
def d3Rank1 (x y : Fin 3) : Nat :=
  match x.val, y.val with
  | 0, 0 | 1, 1 | 2, 2 => 0
  | 0, 1 | 1, 0 => 1
  | 0, 2 | 2, 0 => 2
  | 1, 2 | 2, 1 => 3
  | _, _ => 0

/-- Concrete `Fin 3` integer metric `d2`: collinear points `{0, 1, 6}` with distances `1, 5, 6`. -/
def d3Rank2 (x y : Fin 3) : Nat :=
  match x.val, y.val with
  | 0, 0 | 1, 1 | 2, 2 => 0
  | 0, 1 | 1, 0 => 1
  | 0, 2 | 2, 0 => 5
  | 1, 2 | 2, 1 => 6
  | _, _ => 0

/-- **Theorem 5 (`counterexample_global_relational_not_metric`):**
    Lattice separation 2 (`Fin 3` finite-metric witness): `d3Rank1` and `d3Rank2` are exact
    metrics with 100% IDENTICAL global strict pairwise rank ordering across all pairs
    (`d1 x y < d1 u v ↔ d2 x y < d2 u v`), yet metric distance-ratio preservation strictly fails
    (`2 * d1(0,1) = d1(0,2)` while `2 * d2(0,1) ≠ d2(0,2)`, ratio `2` vs. ratio `5`) and no
    global scalar factor relates `d2` to `d1`. -/
theorem counterexample_global_relational_not_metric :
    IsFiniteMetric d3Rank1
    ∧ IsFiniteMetric d3Rank2
    ∧ (∀ x : Fin 3, ∃ y : Fin 3, isUniqueLocalNN d3Rank1 x y)
    ∧ (∀ x y : Fin 3, isUniqueLocalNN d3Rank1 x y ↔ isUniqueLocalNN d3Rank2 x y)
    ∧ (∀ x y u v : Fin 3, d3Rank1 x y < d3Rank1 u v ↔ d3Rank2 x y < d3Rank2 u v)
    ∧ (2 * d3Rank1 ⟨0, by omega⟩ ⟨1, by omega⟩ = d3Rank1 ⟨0, by omega⟩ ⟨2, by omega⟩)
    ∧ (2 * d3Rank2 ⟨0, by omega⟩ ⟨1, by omega⟩ ≠ d3Rank2 ⟨0, by omega⟩ ⟨2, by omega⟩)
    ∧ (5 * d3Rank2 ⟨0, by omega⟩ ⟨1, by omega⟩ = d3Rank2 ⟨0, by omega⟩ ⟨2, by omega⟩)
    ∧ (¬ ∃ c : Nat, ∀ x y : Fin 3, d3Rank2 x y = c * d3Rank1 x y) := by
  refine ⟨by decide, by decide, by decide, by decide, by decide, by decide, by decide, by decide, ?_⟩
  rintro ⟨c, hc⟩
  have h01 := hc ⟨0, by omega⟩ ⟨1, by omega⟩
  have h02 := hc ⟨0, by omega⟩ ⟨2, by omega⟩
  simp [d3Rank1, d3Rank2] at h01 h02
  omega

/-- Identity recurrent transition on `Fin 3`. -/
def phi3Id (x : Fin 3) : Fin 3 := x

/-- Cyclic 3-step recurrent transition on `Fin 3`: `x ↦ (x + 1) mod 3`. -/
def phi3Cycle (x : Fin 3) : Fin 3 :=
  ⟨(x.val + 1) % 3, Nat.mod_lt _ (by omega)⟩

/-- **Theorem 6 (`counterexample_relational_and_metric_not_transition_dynamics`):**
    Lattice separation 3 (`Fin 3` finite-metric witness): two systems share 100% identical local
    relations, global pairwise rank relations, AND exact pairwise distances (`d1 = d2 = d3Rank1`),
    yet recurrent transition dynamics disagree (`phi3Id ≠ phi3Cycle`) and NO isometry (in fact no
    map `psi : Fin 3 → Fin 3` at all) conjugates `phi3Id` to `phi3Cycle`. -/
theorem counterexample_relational_and_metric_not_transition_dynamics :
    let d1 := d3Rank1
    let d2 := d3Rank1
    IsFiniteMetric d1
    ∧ d1 = d2
    ∧ (∀ x : Fin 3, ∃ y : Fin 3, isUniqueLocalNN d1 x y)
    ∧ (∀ x y : Fin 3, isUniqueLocalNN d1 x y ↔ isUniqueLocalNN d2 x y)
    ∧ (∀ x y u v : Fin 3, d1 x y < d1 u v ↔ d2 x y < d2 u v)
    ∧ (phi3Id ≠ phi3Cycle)
    ∧ (¬ ∃ psi : Fin 3 → Fin 3,
        (∀ x y : Fin 3, d2 (psi x) (psi y) = d1 x y)
        ∧ (∀ x : Fin 3, psi (phi3Id x) = phi3Cycle (psi x))) := by
  refine ⟨by decide, rfl, by decide, by decide, by decide, ?_, ?_⟩
  · intro heq
    have h0 : phi3Id ⟨0, by omega⟩ = phi3Cycle ⟨0, by omega⟩ := congrFun heq ⟨0, by omega⟩
    simp [phi3Id, phi3Cycle] at h0
  · rintro ⟨psi, _hiso, hconj⟩
    have h0 := hconj ⟨0, by omega⟩
    have hval := congrArg Fin.val h0
    dsimp [phi3Id, phi3Cycle] at hval
    have hlt := (psi ⟨0, by omega⟩).isLt
    omega

/-! ## Section 3: Common-Error Mirage and Forced Total Completion Counterexamples -/

/-- A model annotated with a distinct model identifier, a finite metric, and a partial chart. -/
structure IndexedModelChart (V S : Type) where
  modelId : Nat
  dist : V → V → Nat
  chart : PartialChart V S

/-- External counterfactual obligation-flip semantic oracle on `Bool`: `true ↔ false`. -/
def oracleFlipBool (b : Bool) : Bool := !b

/-- Shared wrong-attractor chart on `Fin 3`: 100% supported (`0 ↦ true`, `1,2 ↦ false`),
    frozen transition `Φ(x) = x` that never flips obligation state. -/
def sharedWrongChart : PartialChart (Fin 3) Bool where
  pi := fun x => some (x.val == 0)
  Phi := phi3Id

/-- Distinct Model 1 carrying the shared metric and wrong-attractor dynamics. -/
def mirageModel1 : IndexedModelChart (Fin 3) Bool where
  modelId := 1
  dist := d3Rank1
  chart := sharedWrongChart

/-- Distinct Model 2 carrying the exact same metric and wrong-attractor dynamics. -/
def mirageModel2 : IndexedModelChart (Fin 3) Bool where
  modelId := 2
  dist := d3Rank1
  chart := sharedWrongChart

/-- **Theorem 7 (`counterexample_common_error_agreement_not_external_truth`):**
    Common-error mirage: two distinct models (`modelId 1 ≠ modelId 2`) share 100% identical
    local 1-NN relations, global pairwise distance rankings, exact metric distances (`d1 = d2`),
    exact transition dynamics (`Φ1 = Φ2`), and exact chart predictions (`π1 = π2`), with 100%
    support across all states — YET BOTH models fail external semantic oracle `oracleFlipBool`
    on 100% of supported states (common-error agreement ≠ truth alignment). -/
theorem counterexample_common_error_agreement_not_external_truth :
    mirageModel1.modelId ≠ mirageModel2.modelId
    ∧ IsFiniteMetric mirageModel1.dist
    ∧ mirageModel1.dist = mirageModel2.dist
    ∧ (∀ x : Fin 3, ∃ y : Fin 3, isUniqueLocalNN mirageModel1.dist x y)
    ∧ (∀ x y : Fin 3,
        isUniqueLocalNN mirageModel1.dist x y ↔ isUniqueLocalNN mirageModel2.dist x y)
    ∧ (∀ x y u v : Fin 3,
        mirageModel1.dist x y < mirageModel1.dist u v
          ↔ mirageModel2.dist x y < mirageModel2.dist u v)
    ∧ mirageModel1.chart.Phi = mirageModel2.chart.Phi
    ∧ mirageModel1.chart.pi = mirageModel2.chart.pi
    ∧ (∀ x : Fin 3, mirageModel1.chart.supported x ∧ mirageModel2.chart.supported x)
    ∧ (∀ x : Fin 3,
        mirageModel1.chart.pi (mirageModel1.chart.Phi x)
          ≠ Option.map oracleFlipBool (mirageModel1.chart.pi x))
    ∧ (∀ x : Fin 3,
        mirageModel2.chart.pi (mirageModel2.chart.Phi x)
          ≠ Option.map oracleFlipBool (mirageModel2.chart.pi x)) := by
  refine ⟨by decide, by decide, rfl, by decide, by decide, by decide, rfl, rfl, ?_, ?_, ?_⟩
  · intro x
    simp [mirageModel1, mirageModel2, sharedWrongChart, PartialChart.supported]
  · intro x
    simp [mirageModel1, sharedWrongChart, phi3Id, oracleFlipBool]
  · intro x
    simp [mirageModel2, sharedWrongChart, phi3Id, oracleFlipBool]

/-- Partial chart on `Fin 2`: supported on state `0` (`some true`), abstains (`none`) on
    unsupported state `1`. -/
def piPartialFin2 : Fin 2 → Option Bool
  | ⟨0, _⟩ => some true
  | ⟨1, _⟩ => none

/-- A partial chart commits a false-consistency error on `(h, truth)` iff it asserts a definite
    label `some pred` that disagrees with external ground truth `truth`. Abstaining (`none`)
    produces zero false-consistency error. -/
def partialFalseError (pi : Fin 2 → Option Bool) (h : Fin 2) (truth : Bool) : Prop :=
  ∃ pred : Bool, pi h = some pred ∧ pred ≠ truth

/-- **Theorem 8 (`counterexample_forced_total_completion_creates_false_consistency`):**
    Concrete `Fin 2` witness: `piPartialFin2` is supported on state `0` and abstains (`none`) on
    unsupported state `1`, achieving 0% false-consistency error on state `1` across all ground
    truths; by contrast, ANY total completion `bar_pi : Fin 2 → Bool` forced to output a label on
    unsupported state `1` necessarily commits an error on either `truth = true` or `truth = false`
    (proving why partial projection failure must remain an observable result rather than fitting a
    more flexible total alignment map). -/
theorem counterexample_forced_total_completion_creates_false_consistency :
    piPartialFin2 ⟨0, by omega⟩ = some true
    ∧ piPartialFin2 ⟨1, by omega⟩ = none
    ∧ (∀ truth : Bool, ¬ partialFalseError piPartialFin2 ⟨1, by omega⟩ truth)
    ∧ (∀ bar_pi : Fin 2 → Bool,
        (bar_pi ⟨1, by omega⟩ ≠ true ∨ bar_pi ⟨1, by omega⟩ ≠ false)
        ∧ ∃ truth : Bool, bar_pi ⟨1, by omega⟩ ≠ truth) := by
  refine ⟨rfl, rfl, ?_, ?_⟩
  · intro truth ⟨pred, hpi, _⟩
    cases hpi
  · intro bar_pi
    cases hb : bar_pi ⟨1, by omega⟩ with
    | false =>
      exact ⟨Or.inl (by decide), ⟨true, by decide⟩⟩
    | true =>
      exact ⟨Or.inr (by decide), ⟨false, by decide⟩⟩

/-! ## Section 4: Four-Valued Perspectival Atlas Cell Classification Soundness -/

/-- Four-valued cell verdict for each `(arch/pair, domain, visit)` cell of the Perspectival
    Transition Atlas. -/
inductive AtlasCellVerdict where
  | reliableShared
  | commonErrorMirage
  | chartDisagree
  | abstainUnsupported
  deriving DecidableEq, Repr

/-- Evidence record for one cell of the Perspectival Transition Atlas, separating the four
    internal similarity/dynamical lattice levels from external support, chart agreement, and
    external semantic truth verification. -/
structure AtlasCellEvidence where
  localRelationalPass : Bool
  globalRelationalPass : Bool
  calibratedMetricPass : Bool
  transitionDynamicsPass : Bool
  chartsSupported : Bool
  chartsAgree : Bool
  externalTruthPass : Bool
  deriving DecidableEq, Repr

/-- Conjunction of all four internal geometric and dynamical similarity criteria. -/
def allSimilarityPass (e : AtlasCellEvidence) : Bool :=
  e.localRelationalPass
  && e.globalRelationalPass
  && e.calibratedMetricPass
  && e.transitionDynamicsPass

/-- Fail-closed, non-compensatory 4-valued cell classifier for the Perspectival Transition Atlas:
    1. Unsupported charts MUST emit `abstainUnsupported` (`ABSTAIN_UNSUPPORTED`).
    2. Supported charts that disagree on predictions emit `chartDisagree` (`CHART_DISAGREE`).
    3. Supported charts that agree while failing external truth emit `commonErrorMirage`
       (`COMMON_ERROR_MIRAGE`), never `reliableShared`.
    4. Supported, agreeing, externally true cells emit `reliableShared` (`RELIABLE_SHARED`) iff
       all four internal similarity/dynamical criteria also pass; otherwise `chartDisagree`. -/
def classifyAtlasCell (e : AtlasCellEvidence) : AtlasCellVerdict :=
  if !e.chartsSupported then
    .abstainUnsupported
  else if !e.chartsAgree then
    .chartDisagree
  else if !e.externalTruthPass then
    .commonErrorMirage
  else if allSimilarityPass e then
    .reliableShared
  else
    .chartDisagree

/-- **Theorem 9 (`perspectival_atlas_cell_verdict_sound`):**
    Exact biconditional soundness of `classifyAtlasCell` across all four cell verdicts:
      (a) `reliableShared` holds iff charts are supported, charts agree, external truth passes,
          AND all four lattice levels (local relational, global relational, calibrated metric,
          transition dynamics) pass simultaneously;
      (b) `commonErrorMirage` holds iff charts are supported and agree while external truth fails;
      (c) `chartDisagree` holds iff charts are supported and either disagree on predictions or
          fail internal structural/dynamical agreement despite external truth passing;
      (d) `abstainUnsupported` holds iff external chart support is absent. -/
theorem perspectival_atlas_cell_verdict_sound (e : AtlasCellEvidence) :
    (classifyAtlasCell e = .reliableShared ↔
      e.chartsSupported = true
      ∧ e.chartsAgree = true
      ∧ e.externalTruthPass = true
      ∧ e.localRelationalPass = true
      ∧ e.globalRelationalPass = true
      ∧ e.calibratedMetricPass = true
      ∧ e.transitionDynamicsPass = true)
    ∧ (classifyAtlasCell e = .commonErrorMirage ↔
      e.chartsSupported = true
      ∧ e.chartsAgree = true
      ∧ e.externalTruthPass = false)
    ∧ (classifyAtlasCell e = .chartDisagree ↔
      e.chartsSupported = true
      ∧ (e.chartsAgree = false
         ∨ (e.chartsAgree = true ∧ e.externalTruthPass = true ∧ allSimilarityPass e = false)))
    ∧ (classifyAtlasCell e = .abstainUnsupported ↔
      e.chartsSupported = false) := by
  cases e with
  | mk loc glob met dyn supp agree truth =>
    cases loc <;> cases glob <;> cases met <;> cases dyn <;>
      cases supp <;> cases agree <;> cases truth <;>
      simp [classifyAtlasCell, allSimilarityPass]

/-- **Theorem 10 (`similarity_cannot_override_external_truth_or_abstention`):**
    Non-compensatory soundness: even when ALL FOUR internal similarity and dynamical criteria pass
    (`localRelationalPass`, `globalRelationalPass`, `calibratedMetricPass`,
    `transitionDynamicsPass` all `true`):
      (a) absent external support (`chartsSupported = false`) forces `abstainUnsupported`;
      (b) shared failure against external truth (`chartsSupported = true`, `chartsAgree = true`,
          `externalTruthPass = false`) forces `commonErrorMirage` (NOT `reliableShared`);
      (c) whenever `chartsSupported = false ∨ externalTruthPass = false`, the cell can NEVER be
          promoted to `reliableShared`. -/
theorem similarity_cannot_override_external_truth_or_abstention (e : AtlasCellEvidence)
    (hloc : e.localRelationalPass = true)
    (hglob : e.globalRelationalPass = true)
    (hmet : e.calibratedMetricPass = true)
    (hdyn : e.transitionDynamicsPass = true) :
    allSimilarityPass e = true
    ∧ (e.chartsSupported = false → classifyAtlasCell e = .abstainUnsupported)
    ∧ (e.chartsSupported = true → e.chartsAgree = true → e.externalTruthPass = false →
        classifyAtlasCell e = .commonErrorMirage)
    ∧ ((e.chartsSupported = false ∨ e.externalTruthPass = false) →
        classifyAtlasCell e ≠ .reliableShared) := by
  have hsim : allSimilarityPass e = true := by
    simp [allSimilarityPass, hloc, hglob, hmet, hdyn]
  refine ⟨hsim, ?_, ?_, ?_⟩
  · intro hsupp
    simp [classifyAtlasCell, hsupp]
  · intro hsupp hagree htruth
    simp [classifyAtlasCell, hsupp, hagree, htruth]
  · intro hfail
    rcases hfail with hsupp | htruth
    · simp [classifyAtlasCell, hsupp]
    · cases hsupp : e.chartsSupported <;> cases hagree : e.chartsAgree <;>
        simp [classifyAtlasCell, hsupp, hagree, htruth]

end NkGdl02

/-! ## Kernel Axiom Audit (ZERO `sorryAx`; standard Lean axioms only) -/

#print axioms NkGdl02.partial_commutation_transfer_on_supported_overlap
#print axioms NkGdl02.partial_commutation_iterates_on_support
#print axioms NkGdl02.abstention_propagates_observably
#print axioms NkGdl02.counterexample_local_relational_not_global_relational
#print axioms NkGdl02.counterexample_global_relational_not_metric
#print axioms NkGdl02.counterexample_relational_and_metric_not_transition_dynamics
#print axioms NkGdl02.counterexample_common_error_agreement_not_external_truth
#print axioms NkGdl02.counterexample_forced_total_completion_creates_false_consistency
#print axioms NkGdl02.perspectival_atlas_cell_verdict_sound
#print axioms NkGdl02.similarity_cannot_override_external_truth_or_abstention
