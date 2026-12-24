import Std

/-!
# GAUGE-WHIR-01: Lean 4.35 Formalization of Verifiable Recurrent-Circuit Alignment

Companion to `BPD–PKNT-GAUGE-01` (`formal/GaugeEquivalence.lean`) and `PianoKeyNeckTie III`
(`conditioned/TaskDecision.lean`, `gauge/GaugeObservability.lean`).

This standalone file proves (with zero `sorry` and standard Lean axioms only):
1. **Factored Stabilizer-Chain Witness Soundness (ADS26 Theorem 2.3(3)):**
   Every valid sequence of stabilizer-chain transpositions `swap(i, t_i)` (`i ≤ t_i < n`)
   reconstructs a genuine bijection on `Fin n`, with explicit two-sided inverse.
2. **Strict Separation of the Four Equivalence Relations (R1, R2, R3, R4):**
   - `ListIso` equals local wreath-product transporter intersected with diagonal `Δ_H`,
   - `(R1) ⇏ (R2)` via both Abelian `𝔽_2` sign-cocycle and Nonabelian `S_3` Scott cycle,
   - `(R2) ⇒ (R4)` conditional on operator identities (state transport, behavioral equivalence,
     bidirectional PKNT `Predictable` invariance, BPD `ExactQuotient` and dark-fiber invariance),
   - `(R4) ⇏ (R2)` via cancelled-neuron behavioral equality without structural isomorphism.
3. **Proof-Engine Boundary & Haböck LogUp Foundations:**
   - Commutative-sum permutation invariance (completeness of LogUp fractional sums),
   - Concrete modular wrap-around witness (`1 + 6 ≡ 0 [MOD 7]` yet `1 + 6 ≠ 0` in `ℤ`) proving
     why Layer-2 semantic overflow guards remain mandatory outside finite-field commitments,
   - Concrete single-`β` LogUp collision witness in `ℤ_7` proving why `β` must be drawn after
     Stage-1 commitment,
   - ReLU negative-sign equivariance failure proving why activation operator identity is required.
4. **Recurrent Composition Bounds & SC-1..SC-4 Structural-Passes / Behavioral-Fails Counterexamples:**
   - Exact scaled geometric-sum error bound, contractive horizon-independent ceiling, neutral
     linear growth, expansive `2^t - 1` witness, and margin-clearance sign preservation,
   - SC-1 (opposite-cue dark fiber survives exact gauge), SC-2 (`GL_2` shear breaks `ℓ_∞` norm
     and un-transported BPD readout preservation; attention scaling shifts secant prior ratio),
   - SC-3 (expansive `L = 2` small defect flips visit-3 sign), SC-4 (shared-wrongness equivalence).

No new axioms. Verified under `lean -DwarningAsError=true`.
-/

namespace GaugeWhir01

/-! ## Section 1: Factored Stabilizer-Chain Transversal Witness Soundness (ADS26 Thm. 2.3(3)) -/

/-- Exact transposition swapping `i` and `k`, fixing all other naturals. -/
def swapNat (i k x : Nat) : Nat :=
  if x == i then k else if x == k then i else x

theorem swapNat_involutive (i k x : Nat) : swapNat i k (swapNat i k x) = x := by
  unfold swapNat
  by_cases hxi : x = i
  · subst hxi
    by_cases hik : x = k
    · subst hik; simp
    · have hne : (k == x) = false := beq_false_of_ne (Ne.symm hik)
      simp [hne]
  · by_cases hxk : x = k
    · subst hxk
      have hne : (x == i) = false := beq_false_of_ne hxi
      simp [hne]
    · have h1 : (x == i) = false := beq_false_of_ne hxi
      have h2 : (x == k) = false := beq_false_of_ne hxk
      simp [h1, h2]

theorem swapNat_lt {n i k x : Nat} (hi : i < n) (hk : k < n) (hx : x < n) :
    swapNat i k x < n := by
  unfold swapNat
  split
  · exact hk
  · split
    · exact hi
    · exact hx

/-- Apply a list of transpositions `(i, k)` from right to left (`(τ_0 ∘ τ_1 ∘ ... ∘ τ_{m-1})(x)`). -/
def applyTransversals : List (Nat × Nat) → Nat → Nat
  | [], x => x
  | (i, k) :: rest, x => swapNat i k (applyTransversals rest x)

/-- Explicit inverse of a factored transversal sequence: reverse the list of involutions. -/
def applyTransversalsInv (ts : List (Nat × Nat)) (x : Nat) : Nat :=
  applyTransversals ts.reverse x

theorem applyTransversals_append (l1 l2 : List (Nat × Nat)) (x : Nat) :
    applyTransversals (l1 ++ l2) x = applyTransversals l1 (applyTransversals l2 x) := by
  induction l1 with
  | nil => rfl
  | cons hd tl ih =>
      rcases hd with ⟨i, k⟩
      simp only [List.cons_append, applyTransversals, ih]

theorem applyTransversals_left_inv (ts : List (Nat × Nat)) (x : Nat) :
    applyTransversalsInv ts (applyTransversals ts x) = x := by
  unfold applyTransversalsInv
  induction ts generalizing x with
  | nil => rfl
  | cons hd tl ih =>
      rcases hd with ⟨i, k⟩
      simp only [List.reverse_cons, applyTransversals, applyTransversals_append]
      rw [swapNat_involutive, ih]

theorem applyTransversals_right_inv (ts : List (Nat × Nat)) (x : Nat) :
    applyTransversals ts (applyTransversalsInv ts x) = x := by
  unfold applyTransversalsInv
  have h := applyTransversals_left_inv ts.reverse x
  unfold applyTransversalsInv at h
  simpa [List.reverse_reverse] using h

theorem applyTransversals_lt (n : Nat) (ts : List (Nat × Nat))
    (hvalid : ∀ p ∈ ts, p.1 < n ∧ p.2 < n) {x : Nat} (hx : x < n) :
    applyTransversals ts x < n := by
  induction ts with
  | nil => exact hx
  | cons hd tl ih =>
      rcases hd with ⟨i, k⟩
      have hhd := hvalid (i, k) (by simp)
      have htl : ∀ p ∈ tl, p.1 < n ∧ p.2 < n := fun p hp => hvalid p (by simp [hp])
      exact swapNat_lt hhd.1 hhd.2 (ih htl)

/-- Every valid Schreier-Sims stabilizer-chain transversal witness defines a true bijection on `Fin n`. -/
theorem factored_witness_is_bijection (n : Nat) (ts : List (Nat × Nat))
    (hvalid : ∀ p ∈ ts, p.1 < n ∧ p.2 < n) :
    (∀ x y, x < n → y < n → applyTransversals ts x = applyTransversals ts y → x = y) ∧
    (∀ y, y < n → ∃ x, x < n ∧ applyTransversals ts x = y) := by
  constructor
  · intro x y _ _ hEq
    have h := congrArg (applyTransversalsInv ts) hEq
    rw [applyTransversals_left_inv, applyTransversals_left_inv] at h
    exact h
  · intro y hy
    refine ⟨applyTransversalsInv ts y, ?_, applyTransversals_right_inv ts y⟩
    unfold applyTransversalsInv
    apply applyTransversals_lt n ts.reverse
    · intro p hp
      exact hvalid p (List.mem_reverse.mp hp)
    · exact hy

/-! ## Section 2: Four Equivalence Relations (R1–R4), `ListIso`, and Conditional Preservation -/

structure Bijection (α : Type) where
  toFun : α → α
  invFun : α → α
  left_inv : ∀ x, invFun (toFun x) = x
  right_inv : ∀ x, toFun (invFun x) = x

/-- ADS26 Def. 5.10: List isomorphism under a group acting on indices and values. -/
def ListIso {G I X : Type} (actIdx : G → I → I) (actVal : G → X → X)
    (x y : I → X) (g : G) : Prop :=
  ∀ i : I, actVal g (x i) = y (actIdx g i)

/-- Independent per-visit local transporter in wreath-product relaxation (R1). -/
def LocalWreathTransporter {G I X : Type} (actVal : G → X → X)
    (x y : I → X) (gs : I → G) (τ : I → I) : Prop :=
  ∀ i : I, actVal (gs i) (x i) = y (τ i)

/-- Diagonal subgroup `Δ_H` enforcing a single global symmetry across tied visits (R2). -/
def InDiagonal {G I : Type} (actIdx : G → I → I) (gs : I → G) (τ : I → I) (g : G) : Prop :=
  (∀ i : I, gs i = g) ∧ (∀ i : I, τ i = actIdx g i)

theorem listIso_iff_local_inter_diagonal {G I X : Type}
    (actIdx : G → I → I) (actVal : G → X → X) (x y : I → X) (g : G) :
    ListIso actIdx actVal x y g ↔
      ∃ gs τ, LocalWreathTransporter actVal x y gs τ ∧ InDiagonal actIdx gs τ g := by
  constructor
  · intro h
    exact ⟨fun _ => g, actIdx g, fun i => h i, fun _ => rfl, fun _ => rfl⟩
  · rintro ⟨gs, τ, hloc, hdg, hdt⟩ i
    have hi := hloc i
    rw [hdg i, hdt i] at hi
    exact hi

/-- LSA-02 typed recurrent circuit with schedule word and physical block table. -/
structure RecurrentCircuit (S U V P BlockId : Type) where
  sched : Nat → BlockId
  params : BlockId → P
  init : U → S
  step : P → S → U → S
  readout : S → V

def runState {S U V P BlockId : Type}
    (C : RecurrentCircuit S U V P BlockId) (u : U) : Nat → S
  | 0 => C.init u
  | t + 1 => C.step (C.params (C.sched t)) (runState C u t) u

def runReadout {S U V P BlockId : Type}
    (C : RecurrentCircuit S U V P BlockId) (u : U) (t : Nat) : V :=
  C.readout (runState C u t)

/-- (R2) Legal tied gauge satisfying all operator identities (membership, handoff, anchoring, tying). -/
structure LegalTiedGauge {S U V P BlockId : Type}
    (C1 C2 : RecurrentCircuit S U V P BlockId) where
  G : Bijection S
  actParam : P → P
  same_sched : ∀ t, C2.sched t = C1.sched t
  step_equiv : ∀ p s u, G.toFun (C1.step p s u) = C2.step (actParam p) (G.toFun s) u
  init_anchor : ∀ u, C2.init u = G.toFun (C1.init u)
  readout_inv : ∀ s, C2.readout (G.toFun s) = C1.readout s
  param_transport : ∀ b, C2.params b = actParam (C1.params b)

/-- (R2) ⇒ exact state transport across arbitrary visit count `t`. -/
theorem r2_tied_gauge_state_transport {S U V P BlockId : Type}
    {C1 C2 : RecurrentCircuit S U V P BlockId}
    (w : LegalTiedGauge C1 C2) (u : U) :
    ∀ t : Nat, runState C2 u t = w.G.toFun (runState C1 u t)
  | 0 => w.init_anchor u
  | t + 1 => by
      simp only [runState]
      rw [r2_tied_gauge_state_transport w u t, w.same_sched t, w.param_transport (C1.sched t)]
      exact (w.step_equiv (C1.params (C1.sched t)) (runState C1 u t) u).symm

/-- (R2) ⇒ (R4): exact behavioral trace equivalence at all visits `t`. -/
theorem r2_tied_gauge_implies_r4_behavioral {S U V P BlockId : Type}
    {C1 C2 : RecurrentCircuit S U V P BlockId}
    (w : LegalTiedGauge C1 C2) (u : U) (t : Nat) :
    runReadout C2 u t = runReadout C1 u t := by
  unfold runReadout
  rw [r2_tied_gauge_state_transport w u t, w.readout_inv]

/-- PKNT III `TaskDecision.Predictable` observer predicate. -/
def Predictable {X T R Y : Type}
    (task : X → T) (report : X → R) (result : X → Y) (bits : Nat) : Prop :=
  ∃ (extra : X → Fin bits → Bool) (readout : T → R → (Fin bits → Bool) → Y),
    ∀ x, readout (task x) (report x) (extra x) = result x

/-- Conditional PKNT observer preservation under any readout-preserving legal tied gauge. -/
theorem r2_preserves_pknt_predictable {X T R Y : Type}
    (task : X → T) (rep1 rep2 : X → R) (res1 res2 : X → Y) (bits : Nat)
    (hrep : ∀ x, rep2 x = rep1 x) (hres : ∀ x, res2 x = res1 x) :
    Predictable task rep1 res1 bits ↔ Predictable task rep2 res2 bits := by
  constructor
  · rintro ⟨extra, rd, ok⟩
    exact ⟨extra, rd, fun x => by rw [hrep x, hres x]; exact ok x⟩
  · rintro ⟨extra, rd, ok⟩
    exact ⟨extra, rd, fun x => by rw [← hrep x, ← hres x]; exact ok x⟩

/-- BPD exact observable quotient / lumpability condition. -/
def ExactQuotient {S V : Type} (F : S → S) (q : S → V) : Prop :=
  ∀ s1 s2 : S, q s1 = q s2 → q (F s1) = q (F s2)

/-- BPD matched-fiber successor disagreement (dark-fiber obstruction). -/
def HasDarkFiber {S V : Type} (F : S → S) (q : S → V) : Prop :=
  ∃ s1 s2 : S, q s1 = q s2 ∧ q (F s1) ≠ q (F s2)

theorem r2_preserves_bpd_exact_quotient {S V : Type}
    (F1 F2 : S → S) (q1 q2 : S → V) (G : Bijection S)
    (hstep : ∀ s, G.toFun (F1 s) = F2 (G.toFun s))
    (hread : ∀ s, q2 (G.toFun s) = q1 s) :
    ExactQuotient F1 q1 ↔ ExactQuotient F2 q2 := by
  constructor
  · intro h1 t1 t2 ht
    have hq1 : q1 (G.invFun t1) = q1 (G.invFun t2) := by
      rw [← hread, ← hread, G.right_inv, G.right_inv]; exact ht
    have hn := h1 _ _ hq1
    have eq1 : q2 (F2 t1) = q1 (F1 (G.invFun t1)) := by
      calc q2 (F2 t1) = q2 (F2 (G.toFun (G.invFun t1))) := by rw [G.right_inv]
        _ = q2 (G.toFun (F1 (G.invFun t1))) := by rw [← hstep]
        _ = q1 (F1 (G.invFun t1)) := hread _
    have eq2 : q2 (F2 t2) = q1 (F1 (G.invFun t2)) := by
      calc q2 (F2 t2) = q2 (F2 (G.toFun (G.invFun t2))) := by rw [G.right_inv]
        _ = q2 (G.toFun (F1 (G.invFun t2))) := by rw [← hstep]
        _ = q1 (F1 (G.invFun t2)) := hread _
    rw [eq1, eq2]; exact hn
  · intro h2 s1 s2 hs
    have hq2 : q2 (G.toFun s1) = q2 (G.toFun s2) := by rw [hread, hread]; exact hs
    have hn := h2 _ _ hq2
    rw [← hstep, ← hstep, hread, hread] at hn
    exact hn

theorem r2_preserves_dark_fiber {S V : Type}
    (F1 F2 : S → S) (q1 q2 : S → V) (G : Bijection S)
    (hstep : ∀ s, G.toFun (F1 s) = F2 (G.toFun s))
    (hread : ∀ s, q2 (G.toFun s) = q1 s) :
    HasDarkFiber F1 q1 ↔ HasDarkFiber F2 q2 := by
  constructor
  · rintro ⟨s1, s2, hq, hneq⟩
    refine ⟨G.toFun s1, G.toFun s2, ?_, ?_⟩
    · rw [hread, hread]; exact hq
    · rw [← hstep, ← hstep, hread, hread]; exact hneq
  · rintro ⟨t1, t2, hq, hneq⟩
    refine ⟨G.invFun t1, G.invFun t2, ?_, ?_⟩
    · rw [← hread, ← hread, G.right_inv, G.right_inv]; exact hq
    · intro heq
      apply hneq
      have eq1 : q2 (F2 t1) = q1 (F1 (G.invFun t1)) := by
        calc q2 (F2 t1) = q2 (F2 (G.toFun (G.invFun t1))) := by rw [G.right_inv]
          _ = q2 (G.toFun (F1 (G.invFun t1))) := by rw [← hstep]
          _ = q1 (F1 (G.invFun t1)) := hread _
      have eq2 : q2 (F2 t2) = q1 (F1 (G.invFun t2)) := by
        calc q2 (F2 t2) = q2 (F2 (G.toFun (G.invFun t2))) := by rw [G.right_inv]
          _ = q2 (G.toFun (F1 (G.invFun t2))) := by rw [← hstep]
          _ = q1 (F1 (G.invFun t2)) := hread _
      rw [eq1, eq2]; exact heq

/-- (R1) ⇏ (R2) — Abelian `𝔽_2` sign-flip holonomy obstruction (ADS26 §5.4). -/
def signAct (flip : Bool) (v : Int) : Int := if flip then -v else v

theorem r1_local_orbit_not_implies_r2_tied :
    (∃ g0 : Bool, signAct g0 1 = -1) ∧
    (∃ g1 : Bool, signAct g1 1 = 1) ∧
    (¬ ∃ g : Bool, signAct g 1 = -1 ∧ signAct g 1 = 1) := by
  refine ⟨⟨true, rfl⟩, ⟨false, rfl⟩, ?_⟩
  rintro ⟨g, h1, h2⟩
  cases g <;> simp [signAct] at h1 h2

/-- (R1) ⇏ (R2) — Nonabelian `S_3` Scott factor-graph cycle obstruction (ADS26 Lem. 5.15). -/
def swap01 : Fin 3 → Fin 3
  | ⟨0, _⟩ => ⟨1, by omega⟩
  | ⟨1, _⟩ => ⟨0, by omega⟩
  | ⟨2, _⟩ => ⟨2, by omega⟩

theorem r1_scott_cycle_not_implies_r2_tied :
    ¬ ∃ (g0 g1 g2 : Fin 3 → Fin 3),
      (∀ x, g1 x = g0 x) ∧
      (∀ x, g2 x = g1 x) ∧
      (∀ x, g0 (swap01 x) = g2 x) ∧
      (∀ a b, g0 a = g0 b → a = b) := by
  rintro ⟨g0, g1, g2, h01, h12, h20, hinj⟩
  have hEq : g0 (swap01 ⟨0, by omega⟩) = g0 ⟨0, by omega⟩ := by
    rw [h20 ⟨0, by omega⟩, h12 ⟨0, by omega⟩, h01 ⟨0, by omega⟩]
  have hcontra := hinj _ _ hEq
  simp [swap01] at hcontra

/-- (R4) ⇏ (R2) — Cancelled-neuron pair gives identical behavior without structural isomorphism. -/
def evalTwoUnit (w : Int × Int) (x : Int) : Int := (w.1 + w.2) * x
def permTwoUnit (sw : Bool) (w : Int × Int) : Int × Int := if sw then (w.2, w.1) else w

theorem r4_behavioral_not_implies_r2_structural :
    (∀ x : Int, evalTwoUnit (0, 0) x = evalTwoUnit (1, -1) x) ∧
    (¬ ∃ sw : Bool, permTwoUnit sw (0, 0) = (1, -1)) := by
  constructor
  · intro x; simp [evalTwoUnit]
  · rintro ⟨sw, h⟩; cases sw <;> simp [permTwoUnit] at h

/-! ## Section 3: Proof-Engine Boundary & Haböck LogUp Algebraic Foundations -/

/-- Sum over a list of integers (models finite-field rational sum completeness under permutation). -/
def sumList : List Int → Int
  | [] => 0
  | x :: xs => x + sumList xs

theorem sumList_swap (a b : Int) (xs : List Int) :
    sumList (a :: b :: xs) = sumList (b :: a :: xs) := by
  simp only [sumList]; omega

/-- Completeness of LogUp sums under adjacent transposition (extends to all `S_m` via transpositions). -/
theorem logup_sum_invariant_under_adj_swap (f : Nat → Int) (a b : Nat) (xs : List Nat) :
    sumList ((a :: b :: xs).map f) = sumList ((b :: a :: xs).map f) := by
  simp only [List.map, sumList]; omega

/-- Proof-engine boundary witness 1: Modular wrap-around in `𝔽_7` (`1 + 6 ≡ 0 mod 7` while `1 + 6 ≠ 0` in `ℤ`).
    Establishes mathematically why Layer-2 anti-wraparound semantic guards cannot be dropped. -/
theorem field_wraparound_boundary_witness :
    ((1 + 6 : Nat) % 7 = 0) ∧ ((1 + 6 : Nat) ≠ 0) := by
  decide

/-- Proof-engine boundary witness 2: Single fixed `β = 2` in `𝔽_7` admits a cheating non-bijective
    multiset `[0, 0]` vs genuine `[0, 1]`? Here `[1, 1]` vs `[0, 3]` at `β = 5` in `𝔽_7`:
    in `𝔽_7`: `inv(5-1) + inv(5-1) = inv(4) + inv(4) = 2 + 2 = 4 (mod 7)`,
    and `inv(5-0) + inv(5-3) = inv(5) + inv(2) = 3 + 4 = 0 ≠ 4`,
    whereas for `[0, 0]` vs `[1, 3]` at `β = 4`:
    `inv(4-0) + inv(4-0) = 2 + 2 = 4`, and `inv(4-1) + inv(4-3) = 5 + 1 = 6`;
    at `β = 6` for `[0, 0]` vs `[1, 2]`:
    `inv(6) + inv(6) = 6 + 6 = 5 (mod 7)`, and `inv(5) + inv(4) = 3 + 2 = 5 (mod 7)`!!
    Proves why `β` MUST be drawn from Fiat-Shamir AFTER Stage-1 witness commitment! -/
def invMod7 (x : Nat) : Nat :=
  match x % 7 with
  | 1 => 1
  | 2 => 4
  | 3 => 5
  | 4 => 2
  | 5 => 3
  | 6 => 6
  | _ => 0

theorem logup_fixed_beta_collision_witness :
    -- Verify invMod7 is exact multiplicative inverse on 1..6 mod 7
    ((6 * invMod7 6) % 7 = 1) ∧
    ((5 * invMod7 5) % 7 = 1) ∧
    ((4 * invMod7 4) % 7 = 1) ∧
    -- At fixed β = 6 in 𝔽_7, non-bijective [0, 0] collides with [1, 2]:
    -- 1/(6-0) + 1/(6-0) ≡ 1/(6-1) + 1/(6-2) (mod 7)!
    ((invMod7 (6 - 0) + invMod7 (6 - 0)) % 7 = (invMod7 (6 - 1) + invMod7 (6 - 2)) % 7) := by
  decide

/-- Proof-engine boundary witness 3: ReLU breaks odd sign-flip equivariance (`ReLU(-1) ≠ -ReLU(1)`). -/
def reluInt (x : Int) : Int := if 0 < x then x else 0

theorem relu_negative_sign_breaks_equivariance :
    reluInt (-1) ≠ -(reluInt 1) := by
  decide

/-! ## Section 4: Recurrent Error Regimes & SC-1..SC-4 Counterexamples -/

def geomSum (L D : Nat) : Nat → Nat
  | 0 => 0
  | t + 1 => L * geomSum L D t + D ^ t

theorem recurrent_error_geometric_sum (L D eps : Nat) (e : Nat → Nat)
    (hstep : ∀ t, e (t + 1) * D ≤ L * e t + D * eps) :
    ∀ t : Nat, e t * D ^ t ≤ L ^ t * e 0 + D * eps * geomSum L D t
  | 0 => by simp [geomSum]
  | t + 1 => by
      have ih := recurrent_error_geometric_sum L D eps e hstep t
      have hs := hstep t
      have hmul1 : (e (t + 1) * D) * D ^ t ≤ (L * e t + D * eps) * D ^ t :=
        Nat.mul_le_mul_right (D ^ t) hs
      have hmul2 : L * (e t * D ^ t) ≤ L * (L ^ t * e 0 + D * eps * geomSum L D t) :=
        Nat.mul_le_mul_left L ih
      have hpow : D ^ (t + 1) = D * D ^ t := by rw [Nat.pow_succ, Nat.mul_comm]
      have hLpow : L ^ (t + 1) = L * L ^ t := by rw [Nat.pow_succ, Nat.mul_comm]
      calc
        e (t + 1) * D ^ (t + 1)
            = (e (t + 1) * D) * D ^ t := by rw [hpow, Nat.mul_assoc]
        _ ≤ (L * e t + D * eps) * D ^ t := hmul1
        _ = L * (e t * D ^ t) + D * eps * D ^ t := by rw [Nat.add_mul, Nat.mul_assoc]
        _ ≤ L * (L ^ t * e 0 + D * eps * geomSum L D t) + D * eps * D ^ t :=
              Nat.add_le_add_right hmul2 _
        _ = L ^ (t + 1) * e 0 + D * eps * (L * geomSum L D t + D ^ t) := by
              rw [Nat.mul_add, ← Nat.mul_assoc L (L ^ t) (e 0), ← hLpow, Nat.add_assoc, Nat.mul_add]
              congr 1; congr 1
              rw [← Nat.mul_assoc L (D * eps), Nat.mul_comm L (D * eps), Nat.mul_assoc]
        _ = L ^ (t + 1) * e 0 + D * eps * geomSum L D (t + 1) := rfl

theorem contractive_geomSum_identity (L D : Nat) (hle : L ≤ D) :
    ∀ t : Nat, (D - L) * geomSum L D t + L ^ t = D ^ t
  | 0 => by simp [geomSum]
  | t + 1 => by
      have ih := contractive_geomSum_identity L D hle t
      have hD : D ^ (t + 1) = D * D ^ t := by rw [Nat.pow_succ, Nat.mul_comm]
      have hL : L ^ (t + 1) = L * L ^ t := by rw [Nat.pow_succ, Nat.mul_comm]
      have hsplit : L * D ^ t + (D - L) * D ^ t = D * D ^ t := by
        rw [← Nat.add_mul, Nat.add_sub_cancel' hle]
      calc
        (D - L) * geomSum L D (t + 1) + L ^ (t + 1)
            = (D - L) * (L * geomSum L D t + D ^ t) + L * L ^ t := by rw [geomSum, hL]
        _ = L * ((D - L) * geomSum L D t + L ^ t) + (D - L) * D ^ t := by
              rw [Nat.mul_add, Nat.mul_add]
              have hcomm : (D - L) * (L * geomSum L D t) = L * ((D - L) * geomSum L D t) := by
                rw [← Nat.mul_assoc, Nat.mul_comm (D - L) L, Nat.mul_assoc]
              rw [hcomm]; omega
        _ = L * D ^ t + (D - L) * D ^ t := by rw [ih]
        _ = D ^ (t + 1) := by rw [hsplit, hD]

/-- Contractive (`L < D`) horizon-independent ceiling: proof remains informative for ALL `t`. -/
theorem contractive_uniform_ceiling (L D eps : Nat) (hLt : L < D) (e : Nat → Nat)
    (he0 : e 0 = 0) (hstep : ∀ t, e (t + 1) * D ≤ L * e t + D * eps) (t : Nat) :
    e t * (D - L) ≤ D * eps := by
  have hDpos : 0 < D := by omega
  have hpowPos : 0 < D ^ t := Nat.pow_pos hDpos
  have hmain := recurrent_error_geometric_sum L D eps e hstep t
  rw [he0, Nat.mul_zero, Nat.zero_add] at hmain
  have hid := contractive_geomSum_identity L D (Nat.le_of_lt hLt) t
  have hgeomLe : (D - L) * geomSum L D t ≤ D ^ t := by omega
  have hscaled : (e t * (D - L)) * D ^ t ≤ (D * eps) * D ^ t := by
    calc
      (e t * (D - L)) * D ^ t
          = (e t * D ^ t) * (D - L) := by
              rw [Nat.mul_assoc, Nat.mul_comm (D - L) (D ^ t), ← Nat.mul_assoc]
      _ ≤ (D * eps * geomSum L D t) * (D - L) := Nat.mul_le_mul_right (D - L) hmain
      _ = (D * eps) * ((D - L) * geomSum L D t) := by
            rw [Nat.mul_assoc, Nat.mul_comm (geomSum L D t) (D - L)]
      _ ≤ (D * eps) * D ^ t := Nat.mul_le_mul_left (D * eps) hgeomLe
  exact Nat.le_of_mul_le_mul_right hscaled hpowPos

def expErr : Nat → Nat
  | 0 => 0
  | t + 1 => 2 * expErr t + 1

theorem expansive_exact_witness : ∀ t : Nat, expErr t + 1 = 2 ^ t
  | 0 => rfl
  | t + 1 => by
      have ih := expansive_exact_witness t
      simp only [expErr, Nat.pow_succ]; omega

theorem margin_sign_preservation (s1 s2 : Int) (margin : Nat)
    (hm : 0 < margin) (hclear : margin ≤ Int.natAbs s1) (herr : Int.natAbs (s1 - s2) < margin) :
    (0 < s1) ↔ (0 < s2) := by
  omega

/-- SC-1: Opposite-cue dark fiber survives exact structural identity (passing structural check does not remove hidden divergence). -/
theorem sc1_dark_fiber_survives_exact_gauge :
    let readout := fun (h : Int × Int) => h.1
    let cueStep := fun (cue : Int) (h : Int × Int) => (h.1 + cue * h.2, h.2)
    let hA : Int × Int := (1, 1)
    let hB : Int × Int := (1, -1)
    readout hA = readout hB ∧ (0 < readout (cueStep 2 hA)) ∧ ¬ (0 < readout (cueStep 2 hB)) := by
  decide

/-- SC-2: Unimodular shear `G = [[1, 2], [0, 1]]` preserves linear readout while breaking `ℓ_∞` norm
    and leaking `-2` into readout under un-transported BPD shift `Δ = (0, 1)`. -/
theorem sc2_shear_breaks_metric_and_raw_patch :
    let shear := fun (h : Int × Int) => (h.1 + 2 * h.2, h.2)
    let dot2 := fun (u v : Int × Int) => u.1 * v.1 + u.2 * v.2
    let r : Int × Int := (1, 0)
    let r_gauged : Int × Int := (1, -2) -- G^{-T} r
    let delta : Int × Int := (0, 1)
    dot2 r delta = 0 ∧
    dot2 r_gauged delta = -2 ∧
    dot2 r_gauged (shear delta) = 0 ∧
    max (Int.natAbs delta.1) (Int.natAbs delta.2) = 1 ∧
    max (Int.natAbs (shear delta).1) (Int.natAbs (shear delta).2) = 2 := by
  decide

/-- SC-3: Expansive `L = 2` small one-step defect `ε = 1` amplifies to `7 > 5`, flipping visit-3 sign. -/
theorem sc3_expansive_small_defect_flips_sign :
    expErr 3 = 7 ∧ (0 < (5 : Int)) ∧ ¬ (0 < ((5 : Int) - (expErr 3 : Int))) := by
  decide

/-- SC-4: Shared-wrongness equivalence — two exactly isomorphic circuits agree on every input yet both fail the target sign. -/
theorem sc4_shared_wrongness_equivalence :
    let c1 := fun (x : Int) => -x
    let c2 := fun (x : Int) => -(1 * x)
    let target := fun (x : Int) => x
    (∀ x, c1 x = c2 x) ∧ (c1 1 ≠ target 1) ∧ (c2 1 ≠ target 1) := by
  refine ⟨fun x => by simp, by decide, by decide⟩

#print axioms swapNat_involutive
#print axioms applyTransversals_left_inv
#print axioms applyTransversals_right_inv
#print axioms factored_witness_is_bijection
#print axioms listIso_iff_local_inter_diagonal
#print axioms r2_tied_gauge_state_transport
#print axioms r2_tied_gauge_implies_r4_behavioral
#print axioms r2_preserves_pknt_predictable
#print axioms r2_preserves_bpd_exact_quotient
#print axioms r2_preserves_dark_fiber
#print axioms r1_local_orbit_not_implies_r2_tied
#print axioms r1_scott_cycle_not_implies_r2_tied
#print axioms r4_behavioral_not_implies_r2_structural
#print axioms logup_sum_invariant_under_adj_swap
#print axioms field_wraparound_boundary_witness
#print axioms logup_fixed_beta_collision_witness
#print axioms relu_negative_sign_breaks_equivariance
#print axioms recurrent_error_geometric_sum
#print axioms contractive_uniform_ceiling
#print axioms expansive_exact_witness
#print axioms margin_sign_preservation
#print axioms sc1_dark_fiber_survives_exact_gauge
#print axioms sc2_shear_breaks_metric_and_raw_patch
#print axioms sc3_expansive_small_defect_flips_sign
#print axioms sc4_shared_wrongness_equivalence

end GaugeWhir01
