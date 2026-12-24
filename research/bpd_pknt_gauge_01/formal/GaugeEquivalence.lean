import Std

/-!
# BPD–PKNT-GAUGE-01: Lean 4.35 Formalization of Recurrent-Circuit Equivalence and Limitations

This file proves:
1. `ListIso` equals intersection of independent local transporters with the diagonal subgroup.
2. Conditional exact equivalence: an admissible tied gauge implies exact state transport,
   exact behavioral equivalence, bidirectional preservation of BPD exact observable quotients,
   bidirectional preservation of dark-fiber obstructions, and invariance of PKNT predictability.
3. Recurrent composition numerical error bounds in exact scaled natural arithmetic:
   - general geometric-sum bound `e_t * D^t ≤ L^t * e_0 + D * eps * geomSum L D t`,
   - contractive (`L < D`) horizon-independent ceiling `e_t * (D - L) ≤ D * eps`,
   - neutral (`L = D`) linear growth `e_t ≤ e_0 + t * eps`,
   - expansive (`L = 2 * D`) exact exponential witness `e_t = 2^t - 1`,
   - margin-clearance sign preservation.
4. Formal counterexamples proving the strict separation of equivalence notions:
   - behavioral equivalence does NOT imply structural isomorphism (CX-1),
   - small one-step error can flip a later decision under recurrence (CX-2),
   - uncut behavioral agreement does NOT imply agreement under external cue intervention (CX-3),
   - local per-visit isomorphism does NOT imply global tied isomorphism (diagonal obstruction, CX-4),
   - nonabelian factor-graph cycle obstruction (Scott's lemma cycle failure, CX-5),
   - unimodular shear preserves readout yet breaks `ℓ_∞` norm (CX-6).
5. Soundness of a concrete decidable finite certificate checker `verifyFiniteCert`.

Scope: These theorems cover the declared algebraic models, finite domains, and explicit
hypotheses. They do NOT assert general neural correctness, global canonicality without
hypotheses, intent, or absence of unmodeled side channels.
-/

namespace BPDPKNTGauge

/-! ## Section 1: Typed Recurrent Circuits, Bijections, and `ListIso` Diagonal Consistency -/

structure Bijection (α : Type) where
  toFun : α → α
  invFun : α → α
  left_inv : ∀ x, invFun (toFun x) = x
  right_inv : ∀ x, toFun (invFun x) = x

/-- ADS26 Def. 5.10: List isomorphism under a group acting on indices and values. -/
def ListIso {G I X : Type} (actIdx : G → I → I) (actVal : G → X → X)
    (x y : I → X) (g : G) : Prop :=
  ∀ i : I, actVal g (x i) = y (actIdx g i)

/-- Independent local transporter in the wreath product: each visit `i` picks its own `g_i`. -/
def LocalProductTransporter {G I X : Type} (actVal : G → X → X)
    (x y : I → X) (gs : I → G) (τ : I → I) : Prop :=
  ∀ i : I, actVal (gs i) (x i) = y (τ i)

/-- The diagonal subgroup embeds a single global symmetry `g` identically at every visit. -/
def InDiagonal {G I : Type} (actIdx : G → I → I) (gs : I → G) (τ : I → I) (g : G) : Prop :=
  (∀ i : I, gs i = g) ∧ (∀ i : I, τ i = actIdx g i)

/-- `ListIso` is exactly the intersection of independent local transporters with the diagonal. -/
theorem listIso_iff_local_inter_diagonal {G I X : Type}
    (actIdx : G → I → I) (actVal : G → X → X) (x y : I → X) (g : G) :
    ListIso actIdx actVal x y g ↔
      ∃ gs τ, LocalProductTransporter actVal x y gs τ ∧ InDiagonal actIdx gs τ g := by
  constructor
  · intro h
    exact ⟨fun _ => g, actIdx g, fun i => h i, fun _ => rfl, fun _ => rfl⟩
  · rintro ⟨gs, τ, hloc, hdiag_g, hdiag_τ⟩ i
    have hi := hloc i
    rw [hdiag_g i, hdiag_τ i] at hi
    exact hi

/-- Typed recurrent circuit with LSA-02 schedule word and shared physical parameter table. -/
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

/-- Admissible tied gauge witness between two circuits sharing the same architecture/schedule. -/
structure AdmissibleTiedGauge {S U V P BlockId : Type}
    (C1 C2 : RecurrentCircuit S U V P BlockId) where
  G : Bijection S
  actParam : P → P
  same_sched : ∀ t, C2.sched t = C1.sched t
  step_equiv : ∀ p s u, G.toFun (C1.step p s u) = C2.step (actParam p) (G.toFun s) u
  init_anchor : ∀ u, C2.init u = G.toFun (C1.init u)
  readout_inv : ∀ s, C2.readout (G.toFun s) = C1.readout s
  param_transport : ∀ b, C2.params b = actParam (C1.params b)

/-! ## Section 2: Conditional Exact Equivalence and Observable Quotient Invariance -/

theorem exact_gauge_state_transport {S U V P BlockId : Type}
    {C1 C2 : RecurrentCircuit S U V P BlockId}
    (w : AdmissibleTiedGauge C1 C2) (u : U) :
    ∀ t : Nat, runState C2 u t = w.G.toFun (runState C1 u t)
  | 0 => w.init_anchor u
  | t + 1 => by
      simp only [runState]
      rw [exact_gauge_state_transport w u t, w.same_sched t, w.param_transport (C1.sched t)]
      exact (w.step_equiv (C1.params (C1.sched t)) (runState C1 u t) u).symm

theorem exact_gauge_behavioral_equiv {S U V P BlockId : Type}
    {C1 C2 : RecurrentCircuit S U V P BlockId}
    (w : AdmissibleTiedGauge C1 C2) (u : U) (t : Nat) :
    runReadout C2 u t = runReadout C1 u t := by
  unfold runReadout
  rw [exact_gauge_state_transport w u t, w.readout_inv]

/-- BPD exact observable quotient / lumpability condition (`CAUSAL_QUOTIENT_ARG03.md` Prop. 1). -/
def ExactQuotient {S V : Type} (F : S → S) (q : S → V) : Prop :=
  ∀ s1 s2 : S, q s1 = q s2 → q (F s1) = q (F s2)

theorem exactQuotient_iff_factor {S V : Type} [Inhabited V] (F : S → S) (q : S → V) :
    ExactQuotient F q ↔ ∃ T : V → V, ∀ s, q (F s) = T (q s) := by
  constructor
  · intro hq
    classical
    have ex : ∀ v, ∃ w, ∀ s, q s = v → q (F s) = w := by
      intro v
      by_cases h : ∃ s0, q s0 = v
      · obtain ⟨s0, hs0⟩ := h
        exact ⟨q (F s0), fun s hs => hq s s0 (hs.trans hs0.symm)⟩
      · exact ⟨default, fun s hs => False.elim (h ⟨s, hs⟩)⟩
    exact ⟨fun v => Classical.choose (ex v),
      fun s => Classical.choose_spec (ex (q s)) s rfl⟩
  · rintro ⟨T, hT⟩ s1 s2 hEq
    rw [hT s1, hT s2, hEq]

/-- Single-step gauge conjugacy preserves BPD exact quotient closure bidirectionally. -/
theorem gauge_preserves_exact_quotient {S V : Type}
    (F1 F2 : S → S) (q1 q2 : S → V) (G : Bijection S)
    (hstep : ∀ s, G.toFun (F1 s) = F2 (G.toFun s))
    (hread : ∀ s, q2 (G.toFun s) = q1 s) :
    ExactQuotient F1 q1 ↔ ExactQuotient F2 q2 := by
  constructor
  · intro h1 s2a s2b hq2
    let s1a := G.invFun s2a
    let s1b := G.invFun s2b
    have ha : G.toFun s1a = s2a := G.right_inv s2a
    have hb : G.toFun s1b = s2b := G.right_inv s2b
    have hq1 : q1 s1a = q1 s1b := by
      rw [← hread s1a, ← hread s1b, ha, hb]
      exact hq2
    have hnext := h1 s1a s1b hq1
    have hstep_a : q2 (F2 s2a) = q1 (F1 s1a) := by
      rw [← ha, ← hstep s1a, hread (F1 s1a)]
    have hstep_b : q2 (F2 s2b) = q1 (F1 s1b) := by
      rw [← hb, ← hstep s1b, hread (F1 s1b)]
    rw [hstep_a, hstep_b]
    exact hnext
  · intro h2 s1a s1b hq1
    have hq2 : q2 (G.toFun s1a) = q2 (G.toFun s1b) := by
      rw [hread s1a, hread s1b]
      exact hq1
    have hnext := h2 (G.toFun s1a) (G.toFun s1b) hq2
    rw [← hstep s1a, ← hstep s1b, hread (F1 s1a), hread (F1 s1b)] at hnext
    exact hnext

/-- Matched-fiber successor disagreement (BPD dark-fiber witness) is strictly gauge invariant. -/
def HasDarkFiberObstruction {S V : Type} (F : S → S) (q : S → V) : Prop :=
  ∃ s1 s2 : S, q s1 = q s2 ∧ q (F s1) ≠ q (F s2)

theorem gauge_preserves_dark_fiber_obstruction {S V : Type}
    (F1 F2 : S → S) (q1 q2 : S → V) (G : Bijection S)
    (hstep : ∀ s, G.toFun (F1 s) = F2 (G.toFun s))
    (hread : ∀ s, q2 (G.toFun s) = q1 s) :
    HasDarkFiberObstruction F1 q1 ↔ HasDarkFiberObstruction F2 q2 := by
  constructor
  · rintro ⟨s1, s2, hq, hneq⟩
    refine ⟨G.toFun s1, G.toFun s2, ?_, ?_⟩
    · rw [hread s1, hread s2]; exact hq
    · rw [← hstep s1, ← hstep s2, hread (F1 s1), hread (F1 s2)]; exact hneq
  · rintro ⟨t1, t2, hq, hneq⟩
    refine ⟨G.invFun t1, G.invFun t2, ?_, ?_⟩
    · rw [← hread (G.invFun t1), ← hread (G.invFun t2), G.right_inv t1, G.right_inv t2]
      exact hq
    · intro heq
      apply hneq
      have h1 : q2 (F2 t1) = q1 (F1 (G.invFun t1)) :=
        calc q2 (F2 t1) = q2 (F2 (G.toFun (G.invFun t1))) := by rw [G.right_inv t1]
          _ = q2 (G.toFun (F1 (G.invFun t1))) := by rw [← hstep (G.invFun t1)]
          _ = q1 (F1 (G.invFun t1)) := hread _
      have h2 : q2 (F2 t2) = q1 (F1 (G.invFun t2)) :=
        calc q2 (F2 t2) = q2 (F2 (G.toFun (G.invFun t2))) := by rw [G.right_inv t2]
          _ = q2 (G.toFun (F1 (G.invFun t2))) := by rw [← hstep (G.invFun t2)]
          _ = q1 (F1 (G.invFun t2)) := hread _
      rw [h1, h2]
      exact heq

/-- PKNT III `TaskDecision.Predictable` definition (copied verbatim for cross-repo exactness). -/
def Predictable {X T R Y : Type}
    (task : X → T) (report : X → R) (result : X → Y) (bits : Nat) : Prop :=
  ∃ (extra : X → Fin bits → Bool) (readout : T → R → (Fin bits → Bool) → Y),
    ∀ x, readout (task x) (report x) (extra x) = result x

/-- Any admissible gauge preserving prefix reports and continuation results preserves PKNT bit cost. -/
theorem gauge_preserves_predictable {X T R Y : Type}
    (task : X → T) (rep1 rep2 : X → R) (res1 res2 : X → Y) (bits : Nat)
    (hrep : ∀ x, rep2 x = rep1 x) (hres : ∀ x, res2 x = res1 x) :
    Predictable task rep1 res1 bits ↔ Predictable task rep2 res2 bits := by
  constructor
  · rintro ⟨extra, rd, ok⟩
    exact ⟨extra, rd, fun x => by rw [hrep x, hres x]; exact ok x⟩
  · rintro ⟨extra, rd, ok⟩
    exact ⟨extra, rd, fun x => by rw [← hrep x, ← hres x]; exact ok x⟩

/-! ## Section 3: Recurrent Composition Numerical Error Bounds -/

/-- Homogeneous geometric sum `∑_{j=0}^{t-1} L^j * D^(t-1-j)`. -/
def geomSum (L D : Nat) : Nat → Nat
  | 0 => 0
  | t + 1 => L * geomSum L D t + D ^ t

/-- Exact recurrent error propagation under Lipschitz constant `L / D` and per-step defect `eps`. -/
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
        _ = L * (e t * D ^ t) + D * eps * D ^ t := by
              rw [Nat.add_mul, Nat.mul_assoc]
        _ ≤ L * (L ^ t * e 0 + D * eps * geomSum L D t) + D * eps * D ^ t :=
              Nat.add_le_add_right hmul2 _
        _ = L ^ (t + 1) * e 0 + D * eps * (L * geomSum L D t + D ^ t) := by
              rw [Nat.mul_add, ← Nat.mul_assoc L (L ^ t) (e 0), ← hLpow,
                  Nat.add_assoc, Nat.mul_add]
              congr 1
              congr 1
              rw [← Nat.mul_assoc L (D * eps), Nat.mul_comm L (D * eps), Nat.mul_assoc]
        _ = L ^ (t + 1) * e 0 + D * eps * geomSum L D (t + 1) := rfl

/-- Telescoping identity for contractive (`L ≤ D`) homogeneous geometric sums. -/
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
            = (D - L) * (L * geomSum L D t + D ^ t) + L * L ^ t := by
                rw [geomSum, hL]
        _ = L * ((D - L) * geomSum L D t + L ^ t) + (D - L) * D ^ t := by
              rw [Nat.mul_add, Nat.mul_add]
              have hcomm : (D - L) * (L * geomSum L D t) = L * ((D - L) * geomSum L D t) := by
                rw [← Nat.mul_assoc, Nat.mul_comm (D - L) L, Nat.mul_assoc]
              rw [hcomm]
              omega
        _ = L * D ^ t + (D - L) * D ^ t := by rw [ih]
        _ = D ^ (t + 1) := by rw [hsplit, hD]

/-- Contractive (`L < D`) horizon-independent ceiling when `e 0 = 0`: `e t * (D - L) ≤ D * eps`. -/
theorem contractive_uniform_ceiling (L D eps : Nat) (hLt : L < D) (e : Nat → Nat)
    (he0 : e 0 = 0)
    (hstep : ∀ t, e (t + 1) * D ≤ L * e t + D * eps) (t : Nat) :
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

/-- Neutral (`L = D`) geometric sum equals `t * D^(t-1)` (expressed multiplicatively without subtraction). -/
theorem neutral_geomSum_mul (D : Nat) : ∀ t : Nat, D * geomSum D D t = t * D ^ t
  | 0 => by simp [geomSum]
  | t + 1 => by
      have ih := neutral_geomSum_mul D t
      have hpow : D ^ (t + 1) = D * D ^ t := by rw [Nat.pow_succ, Nat.mul_comm]
      calc
        D * geomSum D D (t + 1)
            = D * (D * geomSum D D t + D ^ t) := rfl
        _ = D * (t * D ^ t) + D * D ^ t := by rw [Nat.mul_add, ih]
        _ = t * (D * D ^ t) + 1 * (D * D ^ t) := by
              rw [← Nat.mul_assoc, Nat.mul_comm D t, Nat.mul_assoc, Nat.one_mul]
        _ = (t + 1) * D ^ (t + 1) := by rw [← Nat.add_mul, hpow]

/-- Neutral (`L = D > 0`) linear error accumulation `e t ≤ e 0 + t * eps`. -/
theorem neutral_linear_growth (D eps : Nat) (hDpos : 0 < D) (e : Nat → Nat)
    (hstep : ∀ t, e (t + 1) * D ≤ D * e t + D * eps) (t : Nat) :
    e t ≤ e 0 + t * eps := by
  have hmain := recurrent_error_geometric_sum D D eps e hstep t
  have hng := neutral_geomSum_mul D t
  have hpowPos : 0 < D ^ t := Nat.pow_pos hDpos
  have hscaled : e t * D ^ t ≤ (e 0 + t * eps) * D ^ t := by
    calc
      e t * D ^ t ≤ D ^ t * e 0 + D * eps * geomSum D D t := hmain
      _ = e 0 * D ^ t + eps * (D * geomSum D D t) := by
            rw [Nat.mul_comm (D ^ t) (e 0)]
            congr 1
            rw [Nat.mul_comm D eps, Nat.mul_assoc]
      _ = e 0 * D ^ t + eps * (t * D ^ t) := by rw [hng]
      _ = e 0 * D ^ t + (t * eps) * D ^ t := by
            congr 1
            rw [← Nat.mul_assoc, Nat.mul_comm eps t]
      _ = (e 0 + t * eps) * D ^ t := by rw [Nat.add_mul]
  exact Nat.le_of_mul_le_mul_right hscaled hpowPos

/-- Expansive (`L = 2, D = 1`) exact exponential witness: `e t = 2^t - 1`. -/
def expErr : Nat → Nat
  | 0 => 0
  | t + 1 => 2 * expErr t + 1

theorem expansive_exact_witness : ∀ t : Nat, expErr t + 1 = 2 ^ t
  | 0 => rfl
  | t + 1 => by
      have ih := expansive_exact_witness t
      simp only [expErr, Nat.pow_succ]
      omega

/-- Decision sign preservation when readout error is strictly below certified decision margin. -/
theorem margin_sign_preservation (s1 s2 : Int) (margin : Nat)
    (hm : 0 < margin)
    (hclear : margin ≤ Int.natAbs s1)
    (herr : Int.natAbs (s1 - s2) < margin) :
    (0 < s1) ↔ (0 < s2) := by
  omega

/-! ## Section 4: Formal Counterexamples Separating the Four Equivalence Notions -/

/-- CX-1: Behavioral equivalence does NOT imply structural isomorphism.
    Two 2-weight linear circuits with `S_2` symmetry compute the identical map `x ↦ 0`
    on every input and every visit, yet `(1, -1)` is not in the `S_2`-orbit of `(0, 0)`. -/
def cx1_eval (w : Int × Int) (x : Int) : Int := (w.1 + w.2) * x

def cx1_perm (swap : Bool) (w : Int × Int) : Int × Int :=
  if swap then (w.2, w.1) else w

theorem cx1_behavioral_equiv_not_structural_iso :
    (∀ x : Int, cx1_eval (0, 0) x = cx1_eval (1, -1) x) ∧
    (¬ ∃ swap : Bool, cx1_perm swap (0, 0) = (1, -1)) := by
  constructor
  · intro x; simp [cx1_eval]
  · rintro ⟨swap, h⟩
    cases swap <;> simp [cx1_perm] at h

/-- CX-2: Small one-step error (`eps = 1`) on an expansive (`L = 2`) recurrence flips a
    decision of margin 5 by visit `t = 3` (`expErr 3 = 7 > 5`). -/
theorem cx2_small_step_error_flips_sign :
    expErr 3 = 7 ∧ (0 < (5 : Int)) ∧ ¬ (0 < ((5 : Int) - (expErr 3 : Int))) := by
  decide

/-- CX-3: Uncut behavioral agreement does NOT imply agreement under a common external cue
    (formal abstraction of PKNT III's 5/192 opposite-cue conflicts and BPD dark fibers). -/
def cx3_readout (h : Int × Int) : Int := h.1
def cx3_selfStep (h : Int × Int) : Int × Int := (h.1, h.2)
def cx3_cueStep (cue : Int) (h : Int × Int) : Int × Int := (h.1 + cue * h.2, h.2)

theorem cx3_uncut_agreement_diverges_under_cue :
    let hA : Int × Int := (1, 1)
    let hB : Int × Int := (1, -1)
    cx3_readout hA = cx3_readout hB ∧
    cx3_readout (cx3_selfStep hA) = cx3_readout (cx3_selfStep hB) ∧
    (0 < cx3_readout (cx3_cueStep 2 hA)) ∧
    ¬ (0 < cx3_readout (cx3_cueStep 2 hB)) := by
  decide

/-- CX-4: Local per-visit isomorphism does NOT imply global tied isomorphism
    (ADS26 Abelian sign-flip diagonal consistency obstruction in `𝔽_2`). -/
def cx4_act (flip : Bool) (v : Int) : Int := if flip then -v else v

theorem cx4_local_visit_iso_not_tied_iso :
    (∃ g0 : Bool, cx4_act g0 1 = -1) ∧
    (∃ g1 : Bool, cx4_act g1 1 = 1) ∧
    (¬ ∃ g : Bool, cx4_act g 1 = -1 ∧ cx4_act g 1 = 1) := by
  refine ⟨⟨true, rfl⟩, ⟨false, rfl⟩, ?_⟩
  rintro ⟨g, h1, h2⟩
  cases g <;> simp [cx4_act] at h1 h2

/-- CX-5: Nonabelian diagonal consistency obstruction (ADS26 Lemma 5.15 / Scott's lemma):
    three factors linked by `S_3` edge isomorphisms whose cycle composition is non-identity
    admit no globally consistent family of automorphisms `(g0, g1, g2)`. -/
def swap01 : Fin 3 → Fin 3
  | ⟨0, _⟩ => ⟨1, by omega⟩
  | ⟨1, _⟩ => ⟨0, by omega⟩
  | ⟨2, _⟩ => ⟨2, by omega⟩

theorem cx5_nonabelian_cycle_obstruction :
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

/-- CX-6: Unimodular shear `G = [[1, 2], [0, 1]]` preserves linear readout `r = (1, 0)`
    identically while strictly altering the `ℓ_∞` norm (so raw max-norm boxes are NOT `GL_2`-invariant). -/
def shear (h : Int × Int) : Int × Int := (h.1 + 2 * h.2, h.2)
def shearInv (h : Int × Int) : Int × Int := (h.1 - 2 * h.2, h.2)
def linf2 (h : Int × Int) : Nat := max (Int.natAbs h.1) (Int.natAbs h.2)

theorem cx6_shear_preserves_readout_breaks_linf :
    (∀ h, shearInv (shear h) = h) ∧
    (∀ h, shear (shearInv h) = h) ∧
    (∀ h, (shear h).1 - 2 * (shear h).2 = h.1) ∧
    linf2 (0, 1) = 1 ∧ linf2 (shear (0, 1)) = 2 := by
  refine ⟨?_, ?_, ?_, by decide, by decide⟩
  · intro ⟨x, y⟩; simp [shear, shearInv]
  · intro ⟨x, y⟩; simp [shear, shearInv]
  · intro ⟨x, y⟩; simp [shear]

/-! ## Section 5: Soundness of a Concrete Decidable Finite Certificate Checker -/

/-- Exact 2-unit odd-cubic residual block on 1D integer state with signed-permutation witness.
    `F(h) = h + u0 * (w0 * h)^3 + u1 * (w1 * h)^3`. -/
structure ToyBlock where
  w0 : Int
  w1 : Int
  u0 : Int
  u1 : Int
  deriving DecidableEq, Repr

def toyStep (b : ToyBlock) (h : Int) : Int :=
  h + b.u0 * ((b.w0 * h) * (b.w0 * h) * (b.w0 * h))
    + b.u1 * ((b.w1 * h) * (b.w1 * h) * (b.w1 * h))

def toyRun (b : ToyBlock) (h0 : Int) : Nat → Int
  | 0 => h0
  | t + 1 => toyStep b (toyRun b h0 t)

/-- Certificate specifying per-visit permutation (`swap0, swap1`) and sign flips (`s0, s1`)
    for a 2-visit tied schedule `w = R^2`. -/
structure ToyCert where
  b1 : ToyBlock
  b2 : ToyBlock
  swapVisit0 : Bool
  swapVisit1 : Bool
  s0Visit0 : Int
  s1Visit0 : Int
  s0Visit1 : Int
  s1Visit1 : Int
  deriving DecidableEq, Repr

def isUnitSign (s : Int) : Bool := (s == 1) || (s == -1)

def applySignedPerm (swap : Bool) (s0 s1 : Int) (b : ToyBlock) : ToyBlock :=
  if swap then
    { w0 := s0 * b.w1, w1 := s1 * b.w0, u0 := s0 * b.u1, u1 := s1 * b.u0 }
  else
    { w0 := s0 * b.w0, w1 := s1 * b.w1, u0 := s0 * b.u0, u1 := s1 * b.u1 }

/-- Independent fail-closed decidable certificate verifier checking:
    (1) legal sign membership `s_j ∈ {-1, 1}`,
    (2) tied diagonal consistency across visits 0 and 1,
    (3) exact parameter transport `g · b1 = b2`. -/
def verifyToyCert (c : ToyCert) : Bool :=
  isUnitSign c.s0Visit0 && isUnitSign c.s1Visit0 &&
  (c.swapVisit0 == c.swapVisit1) &&
  (c.s0Visit0 == c.s0Visit1) &&
  (c.s1Visit0 == c.s1Visit1) &&
  (applySignedPerm c.swapVisit0 c.s0Visit0 c.s1Visit0 c.b1 == c.b2)

private theorem sign_cube_cancel (s u w h : Int) (hs : s = 1 ∨ s = -1) :
    (s * u) * ((s * w * h) * (s * w * h) * (s * w * h)) =
      u * ((w * h) * (w * h) * (w * h)) := by
  rcases hs with rfl | rfl
  · simp
  · have h1 : (-1 : Int) * w * h = -(w * h) := by simp [Int.neg_mul]
    have h2 : (-1 : Int) * u = -u := by simp
    rw [h1, h2]
    simp [Int.neg_mul, Int.mul_neg]

theorem verifyToyCert_sound (c : ToyCert) (hok : verifyToyCert c = true) :
    ∀ (h0 : Int) (t : Nat), toyRun c.b2 h0 t = toyRun c.b1 h0 t := by
  unfold verifyToyCert at hok
  simp only [Bool.and_eq_true, beq_iff_eq, isUnitSign, Bool.or_eq_true] at hok
  obtain ⟨⟨⟨⟨⟨hs0, hs1⟩, _⟩, _⟩, _⟩, htrans⟩ := hok
  have hstep : ∀ h : Int, toyStep c.b2 h = toyStep c.b1 h := by
    intro h
    rw [← htrans]
    cases hsw : c.swapVisit0
    · simp only [applySignedPerm, Bool.false_eq_true, ↓reduceIte, toyStep]
      rw [sign_cube_cancel c.s0Visit0 c.b1.u0 c.b1.w0 h hs0,
          sign_cube_cancel c.s1Visit0 c.b1.u1 c.b1.w1 h hs1]
    · simp only [applySignedPerm, ↓reduceIte, toyStep]
      rw [sign_cube_cancel c.s0Visit0 c.b1.u1 c.b1.w1 h hs0,
          sign_cube_cancel c.s1Visit0 c.b1.u0 c.b1.w0 h hs1]
      omega
  intro h0 t
  induction t with
  | zero => rfl
  | succ k ih =>
      simp only [toyRun]
      rw [ih, hstep]

/-- Negative certificate test: inconsistent visit assignments are rejected by `verifyToyCert`. -/
theorem verifyToyCert_rejects_inconsistent_visit :
    verifyToyCert {
      b1 := { w0 := 2, w1 := 3, u0 := 5, u1 := 7 },
      b2 := { w0 := -2, w1 := 3, u0 := -5, u1 := 7 },
      swapVisit0 := false, swapVisit1 := false,
      s0Visit0 := -1, s1Visit0 := 1,
      s0Visit1 := 1, s1Visit1 := 1
    } = false := by decide

/-- Negative certificate test: illegal sign (`s0 = 2`) is rejected by `verifyToyCert`. -/
theorem verifyToyCert_rejects_illegal_sign :
    verifyToyCert {
      b1 := { w0 := 2, w1 := 3, u0 := 5, u1 := 7 },
      b2 := { w0 := 4, w1 := 3, u0 := 10, u1 := 7 },
      swapVisit0 := false, swapVisit1 := false,
      s0Visit0 := 2, s1Visit0 := 1,
      s0Visit1 := 2, s1Visit1 := 1
    } = false := by decide

#print axioms listIso_iff_local_inter_diagonal
#print axioms exact_gauge_state_transport
#print axioms exact_gauge_behavioral_equiv
#print axioms exactQuotient_iff_factor
#print axioms gauge_preserves_exact_quotient
#print axioms gauge_preserves_dark_fiber_obstruction
#print axioms gauge_preserves_predictable
#print axioms recurrent_error_geometric_sum
#print axioms contractive_geomSum_identity
#print axioms contractive_uniform_ceiling
#print axioms neutral_linear_growth
#print axioms expansive_exact_witness
#print axioms margin_sign_preservation
#print axioms cx1_behavioral_equiv_not_structural_iso
#print axioms cx2_small_step_error_flips_sign
#print axioms cx3_uncut_agreement_diverges_under_cue
#print axioms cx4_local_visit_iso_not_tied_iso
#print axioms cx5_nonabelian_cycle_obstruction
#print axioms cx6_shear_preserves_readout_breaks_linf
#print axioms verifyToyCert_sound
#print axioms verifyToyCert_rejects_inconsistent_visit
#print axioms verifyToyCert_rejects_illegal_sign

end BPDPKNTGauge
