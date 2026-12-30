/-
  NK-SPIRAL-02 — Semantic Transport and Wrong-Basin Separation
  Formal Lean 4.35.0 kernel verification (pure Init-only, zero Mathlib).

  Central question:
    Can Nietzsche's Key be represented as a transport-invariant semantic
    coordinate of latent reasoning, rather than merely a contracting
    geometric trajectory?

  Four Pillars (25 headline theorems + 2 ordered-field corollaries = 27 verified declarations):
    Pillar 1 — Approximate Semiconjugacy with Controlled Tangent-Kernel Leakage
               (T1–T7: defect_decomp_bound, linear_defect_exact_decomp,
                leaky_semiconjugacy_telescope, leaky_telescope_tight_witness,
                zero_leakage_reduces_to_section, contraction_geometric_sum_bound
                [+ _field], expansion_amplification_bound [+ _field])
    Pillar 2 — Successive Open-Chart Changes & Closed Holonomy Invariants
               (T8–T14: covariant_chart_defect_invariance,
                single_step_chart_change_defect_bound,
                successive_chart_change_telescope_bound,
                successive_chart_change_endpoint_bound,
                closed_holonomy_trace_power_invariance,
                open_holonomy_trace_mismatch_identity,
                open_chart_mismatch_nonzero_witness)
    Pillar 3 — Wrong-Basin Indistinguishability (WBI) Impossibility Theorem
               (T15–T18: isometry_preserves_gram_invariants,
                isometry_preserves_contraction_and_holonomy,
                wrong_basin_indistinguishability_impossibility,
                unsigned_line_witness_insufficient)
    Pillar 4 — Minimal Extra Observable (NK-WBS: Signed Contragredient Witness)
               (T19–T25: signed_witness_gl_invariant,
                mahalanobis_basin_llr_aff_invariant,
                mahalanobis_llr_affine_witness_form,
                minimal_signed_witness_separates_basins,
                leaky_witness_basin_certification,
                witness_dark_fiber_failure_counterexample,
                signed_witness_separation_iff)

  ZERO sorry, ZERO admit, ZERO custom axioms, set_option autoImplicit false.
-/

set_option autoImplicit false

universe u v w

namespace NkSpiral02

/-! ## Section 0: Pure-Init Algebraic, Ordered-Field, Matrix, and Metric Foundation -/

/-- Unital commutative ring in pure Lean 4 core. -/
class CRing (R : Type u) where
  zero : R
  one : R
  add : R → R → R
  neg : R → R
  mul : R → R → R
  add_assoc : ∀ a b c, add (add a b) c = add a (add b c)
  zero_add : ∀ a, add zero a = a
  add_zero : ∀ a, add a zero = a
  add_neg : ∀ a, add a (neg a) = zero
  add_comm : ∀ a b, add a b = add b a
  mul_assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c)
  one_mul : ∀ a, mul one a = a
  mul_one : ∀ a, mul a one = a
  mul_comm : ∀ a b, mul a b = mul b a
  left_distrib : ∀ a b c, mul a (add b c) = add (mul a b) (mul a c)

namespace CRing

variable {R : Type u} [CRing R]

def sub (a b : R) : R := add a (neg b)

def pow (a : R) : Nat → R
  | 0 => one
  | k + 1 => mul (pow a k) a

def natMul : Nat → R → R
  | 0, _ => zero
  | k + 1, x => add (natMul k x) x

theorem neg_add (a : R) : add (neg a) a = zero := by
  rw [add_comm, add_neg]

theorem add_left_cancel {a b c : R} (h : add a b = add a c) : b = c := by
  calc b = add zero b := (zero_add b).symm
    _ = add (add (neg a) a) b := by rw [neg_add]
    _ = add (neg a) (add a b) := add_assoc _ _ _
    _ = add (neg a) (add a c) := by rw [h]
    _ = add (add (neg a) a) c := (add_assoc _ _ _).symm
    _ = add zero c := by rw [neg_add]
    _ = c := zero_add c

theorem add_right_cancel {a b c : R} (h : add a c = add b c) : a = b := by
  apply add_left_cancel (a := c)
  rw [add_comm c a, add_comm c b]
  exact h

theorem neg_zero : neg (zero : R) = zero := by
  apply add_left_cancel (a := (zero : R))
  rw [add_neg, add_zero]

theorem neg_neg (a : R) : neg (neg a) = a := by
  apply add_left_cancel (a := neg a)
  rw [add_neg, neg_add]

theorem neg_add_rev (a b : R) : neg (add a b) = add (neg a) (neg b) := by
  apply add_left_cancel (a := add a b)
  rw [add_neg]
  calc zero = add zero zero := (add_zero zero).symm
    _ = add (add a (neg a)) (add b (neg b)) := by rw [add_neg, add_neg]
    _ = add a (add (neg a) (add b (neg b))) := add_assoc _ _ _
    _ = add a (add (add b (neg b)) (neg a)) := by rw [add_comm (neg a)]
    _ = add a (add b (add (neg b) (neg a))) := by rw [add_assoc b]
    _ = add (add a b) (add (neg b) (neg a)) := (add_assoc a b _).symm
    _ = add (add a b) (add (neg a) (neg b)) := by rw [add_comm (neg b) (neg a)]

theorem right_distrib (a b c : R) : mul (add a b) c = add (mul a c) (mul b c) := by
  rw [mul_comm, left_distrib, mul_comm c a, mul_comm c b]

theorem mul_zero (a : R) : mul a zero = zero := by
  apply add_left_cancel (a := mul a zero)
  rw [← left_distrib, add_zero, add_zero]

theorem zero_mul (a : R) : mul zero a = zero := by
  rw [mul_comm, mul_zero]

theorem mul_neg (a b : R) : mul a (neg b) = neg (mul a b) := by
  apply add_left_cancel (a := mul a b)
  rw [← left_distrib, add_neg, mul_zero, add_neg]

theorem neg_mul (a b : R) : mul (neg a) b = neg (mul a b) := by
  rw [mul_comm, mul_neg, mul_comm]

theorem neg_mul_neg (a b : R) : mul (neg a) (neg b) = mul a b := by
  rw [neg_mul, mul_neg, neg_neg]

theorem mul_sub (a b c : R) : mul a (sub b c) = sub (mul a b) (mul a c) := by
  unfold sub
  rw [left_distrib, mul_neg]

theorem sub_mul (a b c : R) : mul (sub a b) c = sub (mul a c) (mul b c) := by
  unfold sub
  rw [right_distrib, neg_mul]

theorem sub_self (a : R) : sub a a = zero := add_neg a

theorem sub_zero (a : R) : sub a zero = a := by
  unfold sub
  rw [neg_zero, add_zero]

theorem zero_sub (a : R) : sub zero a = neg a := by
  unfold sub
  rw [zero_add]

theorem add_sub_cancel (a b : R) : sub (add a b) b = a := by
  unfold sub
  rw [add_assoc, add_neg, add_zero]

theorem sub_add_cancel (a b : R) : add (sub a b) b = a := by
  unfold sub
  rw [add_assoc, neg_add, add_zero]

theorem sub_add_sub (a b c : R) : add (sub a b) (sub b c) = sub a c := by
  unfold sub
  calc add (add a (neg b)) (add b (neg c))
      = add a (add (neg b) (add b (neg c))) := add_assoc _ _ _
    _ = add a (add (add (neg b) b) (neg c)) := by rw [← add_assoc (neg b)]
    _ = add a (add zero (neg c)) := by rw [neg_add]
    _ = add a (neg c) := by rw [zero_add]

theorem sub_eq_zero_iff (a b : R) : sub a b = zero ↔ a = b := by
  constructor
  · intro h
    apply add_right_cancel (c := neg b)
    rw [add_neg]
    exact h
  · intro h
    rw [h]
    exact sub_self b

theorem sub_neg (a b : R) : sub a (neg b) = add a b := by
  unfold sub
  rw [neg_neg]

theorem neg_sub (a b : R) : neg (sub a b) = sub b a := by
  unfold sub
  rw [neg_add_rev, neg_neg, add_comm]

theorem pow_zero (a : R) : pow a 0 = one := rfl

theorem pow_succ (a : R) (k : Nat) : pow a (k + 1) = mul (pow a k) a := rfl

theorem pow_one (a : R) : pow a 1 = a := one_mul a

theorem mul_pow_succ (a : R) (k : Nat) : mul a (pow a k) = pow a (k + 1) := by
  rw [pow_succ, mul_comm]

theorem natMul_zero (x : R) : natMul 0 x = zero := rfl

theorem natMul_succ (k : Nat) (x : R) : natMul (k + 1) x = add (natMul k x) x := rfl

theorem natMul_mul_left (c x : R) : ∀ k : Nat, mul c (natMul k x) = natMul k (mul c x)
  | 0 => mul_zero c
  | k + 1 => by
      simp only [natMul, left_distrib]
      rw [natMul_mul_left c x k]

theorem natMul_mul_right (x c : R) : ∀ k : Nat, mul (natMul k x) c = natMul k (mul x c)
  | 0 => zero_mul c
  | k + 1 => by
      simp only [natMul, right_distrib]
      rw [natMul_mul_right x c k]

end CRing

/-- Totally ordered unital commutative ring. -/
class OrdCRing (R : Type u) extends CRing R where
  le : R → R → Prop
  lt : R → R → Prop
  le_refl : ∀ a, le a a
  le_trans : ∀ {a b c}, le a b → le b c → le a c
  le_antisymm : ∀ {a b}, le a b → le b a → a = b
  le_total : ∀ a b, le a b ∨ le b a
  lt_iff_le_and_ne : ∀ {a b}, lt a b ↔ le a b ∧ a ≠ b
  add_le_add_left : ∀ {a b}, le a b → ∀ c, le (CRing.add c a) (CRing.add c b)
  mul_nonneg : ∀ {a b}, le CRing.zero a → le CRing.zero b → le CRing.zero (CRing.mul a b)
  zero_lt_one : lt CRing.zero CRing.one

namespace OrdCRing

variable {R : Type u} [OrdCRing R]

theorem lt_le {a b : R} (h : lt a b) : le a b := (lt_iff_le_and_ne.mp h).1

theorem lt_ne {a b : R} (h : lt a b) : a ≠ b := (lt_iff_le_and_ne.mp h).2

theorem zero_le_one : le (CRing.zero : R) CRing.one := lt_le zero_lt_one

theorem add_le_add_right {a b : R} (h : le a b) (c : R) :
    le (CRing.add a c) (CRing.add b c) := by
  rw [CRing.add_comm a c, CRing.add_comm b c]
  exact add_le_add_left h c

theorem add_le_add {a b c d : R} (hab : le a b) (hcd : le c d) :
    le (CRing.add a c) (CRing.add b d) :=
  le_trans (add_le_add_right hab c) (add_le_add_left hcd b)

theorem add_lt_add_left {a b : R} (h : lt a b) (c : R) :
    lt (CRing.add c a) (CRing.add c b) := by
  rw [lt_iff_le_and_ne]
  refine ⟨add_le_add_left (lt_le h) c, ?_⟩
  intro heq
  exact lt_ne h (CRing.add_left_cancel heq)

theorem add_lt_add_right {a b : R} (h : lt a b) (c : R) :
    lt (CRing.add a c) (CRing.add b c) := by
  rw [CRing.add_comm a c, CRing.add_comm b c]
  exact add_lt_add_left h c

theorem lt_of_le_of_lt {a b c : R} (hab : le a b) (hbc : lt b c) : lt a c := by
  rw [lt_iff_le_and_ne]
  refine ⟨le_trans hab (lt_le hbc), ?_⟩
  intro hac
  subst hac
  exact lt_ne hbc (le_antisymm (lt_le hbc) hab)

theorem lt_of_lt_of_le {a b c : R} (hab : lt a b) (hbc : le b c) : lt a c := by
  rw [lt_iff_le_and_ne]
  refine ⟨le_trans (lt_le hab) hbc, ?_⟩
  intro hac
  subst hac
  exact lt_ne hab (le_antisymm (lt_le hab) hbc)

theorem lt_trans {a b c : R} (hab : lt a b) (hbc : lt b c) : lt a c :=
  lt_of_lt_of_le hab (lt_le hbc)

theorem sub_nonneg_of_le {a b : R} (h : le a b) : le CRing.zero (CRing.sub b a) := by
  have h1 := add_le_add_right h (CRing.neg a)
  rw [CRing.add_neg] at h1
  exact h1

theorem le_of_sub_nonneg {a b : R} (h : le CRing.zero (CRing.sub b a)) : le a b := by
  have h1 := add_le_add_right h a
  rw [CRing.zero_add, CRing.sub_add_cancel] at h1
  exact h1

theorem sub_pos_of_lt {a b : R} (h : lt a b) : lt CRing.zero (CRing.sub b a) := by
  have h1 := add_lt_add_right h (CRing.neg a)
  rw [CRing.add_neg] at h1
  exact h1

theorem lt_of_sub_pos {a b : R} (h : lt CRing.zero (CRing.sub b a)) : lt a b := by
  have h1 := add_lt_add_right h a
  rw [CRing.zero_add, CRing.sub_add_cancel] at h1
  exact h1

theorem neg_nonneg_of_nonpos {a : R} (h : le a CRing.zero) : le CRing.zero (CRing.neg a) := by
  have h1 := sub_nonneg_of_le h
  rw [CRing.zero_sub] at h1
  exact h1

theorem mul_le_mul_of_nonneg_left {a b c : R} (hab : le a b) (hc : le CRing.zero c) :
    le (CRing.mul c a) (CRing.mul c b) := by
  apply le_of_sub_nonneg
  rw [← CRing.mul_sub]
  exact mul_nonneg hc (sub_nonneg_of_le hab)

theorem mul_le_mul_of_nonneg_right {a b c : R} (hab : le a b) (hc : le CRing.zero c) :
    le (CRing.mul a c) (CRing.mul b c) := by
  rw [CRing.mul_comm a c, CRing.mul_comm b c]
  exact mul_le_mul_of_nonneg_left hab hc

theorem mul_le_mul {a b c d : R} (hab : le a b) (hcd : le c d)
    (ha : le CRing.zero a) (hd : le CRing.zero d) :
    le (CRing.mul a c) (CRing.mul b d) :=
  le_trans (mul_le_mul_of_nonneg_left hcd ha) (mul_le_mul_of_nonneg_right hab hd)

theorem pow_nonneg {a : R} (ha : le CRing.zero a) : ∀ k : Nat, le CRing.zero (CRing.pow a k)
  | 0 => zero_le_one
  | k + 1 => mul_nonneg (pow_nonneg ha k) ha

theorem sq_nonneg (a : R) : le CRing.zero (CRing.mul a a) := by
  cases le_total CRing.zero a with
  | inl h => exact mul_nonneg h h
  | inr h =>
    have hn : le CRing.zero (CRing.neg a) := neg_nonneg_of_nonpos h
    have hsq := mul_nonneg hn hn
    rw [CRing.neg_mul_neg] at hsq
    exact hsq

theorem natCast_pos (k : Nat) : lt (CRing.zero : R) (CRing.natMul (k + 1) (CRing.one : R)) := by
  induction k with
  | zero =>
    change lt (CRing.zero : R) (CRing.add (CRing.zero : R) (CRing.one : R))
    rw [CRing.zero_add]
    exact zero_lt_one
  | succ k ih =>
    change lt (CRing.zero : R) (CRing.add (CRing.natMul (k + 1) (CRing.one : R)) (CRing.one : R))
    have h1 := add_lt_add_left (zero_lt_one (R := R)) (CRing.natMul (k + 1) (CRing.one : R))
    rw [CRing.add_zero] at h1
    exact lt_trans ih h1

end OrdCRing

/-- Totally ordered field. -/
class OrdField (R : Type u) extends OrdCRing R where
  inv : R → R
  mul_inv_cancel : ∀ {a}, a ≠ CRing.zero → CRing.mul a (inv a) = CRing.one
  inv_pos : ∀ {a}, OrdCRing.lt CRing.zero a → OrdCRing.lt CRing.zero (inv a)

namespace OrdField

variable {R : Type u} [OrdField R]

theorem inv_mul_cancel {a : R} (ha : a ≠ CRing.zero) : CRing.mul (inv a) a = CRing.one := by
  rw [CRing.mul_comm, mul_inv_cancel ha]

theorem mul_pos {a b : R} (ha : OrdCRing.lt CRing.zero a) (hb : OrdCRing.lt CRing.zero b) :
    OrdCRing.lt CRing.zero (CRing.mul a b) := by
  rw [OrdCRing.lt_iff_le_and_ne]
  refine ⟨OrdCRing.mul_nonneg (OrdCRing.lt_le ha) (OrdCRing.lt_le hb), ?_⟩
  intro hzero
  have ha_ne : a ≠ CRing.zero := fun h => OrdCRing.lt_ne ha h.symm
  have h1 : CRing.mul (inv a) (CRing.mul a b) = CRing.zero := by
    rw [← hzero, CRing.mul_zero]
  rw [← CRing.mul_assoc, inv_mul_cancel ha_ne, CRing.one_mul] at h1
  exact OrdCRing.lt_ne hb h1.symm

theorem le_of_mul_le_left {a b c : R} (hc : OrdCRing.lt CRing.zero c)
    (h : OrdCRing.le (CRing.mul c a) (CRing.mul c b)) : OrdCRing.le a b := by
  have hc_ne : c ≠ CRing.zero := fun h0 => OrdCRing.lt_ne hc h0.symm
  have hinv_le : OrdCRing.le CRing.zero (inv c) := OrdCRing.lt_le (inv_pos hc)
  have h1 := OrdCRing.mul_le_mul_of_nonneg_left h hinv_le
  rw [← CRing.mul_assoc, ← CRing.mul_assoc, inv_mul_cancel hc_ne, CRing.one_mul, CRing.one_mul] at h1
  exact h1

theorem le_mul_inv_of_mul_le {a b c : R} (hc : OrdCRing.lt CRing.zero c)
    (h : OrdCRing.le (CRing.mul c a) b) : OrdCRing.le a (CRing.mul b (inv c)) := by
  apply le_of_mul_le_left hc
  have hc_ne : c ≠ CRing.zero := fun h0 => OrdCRing.lt_ne hc h0.symm
  have hr : CRing.mul c (CRing.mul b (inv c)) = b := by
    rw [CRing.mul_comm b (inv c), ← CRing.mul_assoc, mul_inv_cancel hc_ne, CRing.one_mul]
  rw [hr]
  exact h

theorem sq_pos_of_ne_zero {a : R} (ha : a ≠ CRing.zero) :
    OrdCRing.lt CRing.zero (CRing.mul a a) := by
  cases OrdCRing.le_total CRing.zero a with
  | inl h =>
    have hpos : OrdCRing.lt CRing.zero a := OrdCRing.lt_iff_le_and_ne.mpr ⟨h, fun h0 => ha h0.symm⟩
    exact mul_pos hpos hpos
  | inr h =>
    have hneg_le : OrdCRing.le CRing.zero (CRing.neg a) := OrdCRing.neg_nonneg_of_nonpos h
    have hneg_ne : CRing.zero ≠ CRing.neg a := by
      intro h0
      have h1 : a = CRing.zero := by
        calc a = CRing.neg (CRing.neg a) := (CRing.neg_neg a).symm
          _ = CRing.neg CRing.zero := by rw [← h0]
          _ = CRing.zero := CRing.neg_zero
      exact ha h1
    have hneg_pos : OrdCRing.lt CRing.zero (CRing.neg a) :=
      OrdCRing.lt_iff_le_and_ne.mpr ⟨hneg_le, hneg_ne⟩
    have hsq := mul_pos hneg_pos hneg_pos
    rw [CRing.neg_mul_neg] at hsq
    exact hsq

end OrdField

/-! ### Standard Instances: `Int` and `Rat` -/

instance : CRing Int where
  zero := 0
  one := 1
  add := Int.add
  neg := Int.neg
  mul := Int.mul
  add_assoc := Int.add_assoc
  zero_add := Int.zero_add
  add_zero := Int.add_zero
  add_neg := Int.add_right_neg
  add_comm := Int.add_comm
  mul_assoc := Int.mul_assoc
  one_mul := Int.one_mul
  mul_one := Int.mul_one
  mul_comm := Int.mul_comm
  left_distrib := Int.mul_add

instance : OrdCRing Int where
  le := (· ≤ ·)
  lt := (· < ·)
  le_refl := Int.le_refl
  le_trans := Int.le_trans
  le_antisymm := Int.le_antisymm
  le_total := Int.le_total
  lt_iff_le_and_ne := fun {a b} => by omega
  add_le_add_left := fun h c => Int.add_le_add_left h c
  mul_nonneg := Int.mul_nonneg
  zero_lt_one := by decide

instance : CRing Rat where
  zero := 0
  one := 1
  add := (· + ·)
  neg := (-·)
  mul := (· * ·)
  add_assoc := Rat.add_assoc
  zero_add := Rat.zero_add
  add_zero := Rat.add_zero
  add_neg := Rat.add_neg_cancel
  add_comm := Rat.add_comm
  mul_assoc := Rat.mul_assoc
  one_mul := Rat.one_mul
  mul_one := Rat.mul_one
  mul_comm := Rat.mul_comm
  left_distrib := Rat.mul_add

instance : OrdCRing Rat where
  le := (· ≤ ·)
  lt := (· < ·)
  le_refl := @Rat.le_refl
  le_trans := @Rat.le_trans
  le_antisymm := @Rat.le_antisymm
  le_total := fun a b => @Rat.le_total a b
  lt_iff_le_and_ne := @Rat.lt_iff_le_and_ne
  add_le_add_left := fun {a b} h c => (@Rat.add_le_add_left a b c).mpr h
  mul_nonneg := @Rat.mul_nonneg
  zero_lt_one := by decide

instance : OrdField Rat where
  inv := Rat.inv
  mul_inv_cancel := fun ha => Rat.mul_inv_cancel _ ha
  inv_pos := fun ha => Rat.inv_pos.mpr ha

theorem rat_sub_eq_cring_sub (a b : Rat) : a - b = CRing.sub a b :=
  Rat.sub_eq_add_neg a b

theorem rat_zero_mul (a : Rat) : (0 : Rat) * a = 0 := CRing.zero_mul (R := Rat) a
theorem rat_neg_mul (a b : Rat) : (-a) * b = -(a * b) := CRing.neg_mul (R := Rat) a b
theorem rat_neg_mul_neg (a b : Rat) : (-a) * (-b) = a * b := CRing.neg_mul_neg (R := Rat) a b

/-! ### `Rat.abs` Metric Helpers -/

theorem rat_abs_of_nonneg {x : Rat} (h : (0 : Rat) ≤ x) : x.abs = x := by
  unfold Rat.abs
  simp [h]

theorem rat_abs_nonneg (x : Rat) : (0 : Rat) ≤ x.abs := by
  unfold Rat.abs
  by_cases h : (0 : Rat) ≤ x
  · simp [h]
  · simp only [h, ↓reduceIte]
    have hle : x ≤ 0 := by
      cases Rat.le_total (a := (0 : Rat)) (b := x) with
      | inl h0 => exact absurd h0 h
      | inr h0 => exact h0
    exact OrdCRing.neg_nonneg_of_nonpos (R := Rat) hle

theorem rat_le_abs (x : Rat) : x ≤ x.abs := by
  unfold Rat.abs
  by_cases h : (0 : Rat) ≤ x
  · simp [h]
  · simp only [h, ↓reduceIte]
    have hle : x ≤ 0 := by
      cases Rat.le_total (a := (0 : Rat)) (b := x) with
      | inl h0 => exact absurd h0 h
      | inr h0 => exact h0
    exact Rat.le_trans hle (OrdCRing.neg_nonneg_of_nonpos (R := Rat) hle)

theorem rat_neg_le_abs (x : Rat) : -x ≤ x.abs := by
  have h := rat_le_abs (-x)
  rw [Rat.abs_neg] at h
  exact h

theorem rat_abs_add_le (x y : Rat) : (x + y).abs ≤ x.abs + y.abs := by
  unfold Rat.abs
  by_cases h : (0 : Rat) ≤ x + y
  · simp only [h, ↓reduceIte]
    exact OrdCRing.add_le_add (R := Rat) (rat_le_abs x) (rat_le_abs y)
  · simp only [h, ↓reduceIte]
    have hrev : -(x + y) = -x + -y := CRing.neg_add_rev (R := Rat) x y
    rw [hrev]
    exact OrdCRing.add_le_add (R := Rat) (rat_neg_le_abs x) (rat_neg_le_abs y)

theorem rat_abs_sub_comm (x y : Rat) : (x - y).abs = (y - x).abs := by
  have h : x - y = -(y - x) := by
    rw [rat_sub_eq_cring_sub, rat_sub_eq_cring_sub]
    exact (CRing.neg_sub (R := Rat) y x).symm
  rw [h, Rat.abs_neg]

theorem rat_abs_sub_triangle (x y z : Rat) : (x - z).abs ≤ (x - y).abs + (y - z).abs := by
  have h : x - z = (x - y) + (y - z) := by
    rw [rat_sub_eq_cring_sub, rat_sub_eq_cring_sub, rat_sub_eq_cring_sub]
    exact (CRing.sub_add_sub (R := Rat) x y z).symm
  rw [h]
  exact rat_abs_add_le (x - y) (y - z)

/-! ### Finite Sums over `Fin n` -/

def finSum {R : Type u} [CRing R] : {n : Nat} → (Fin n → R) → R
  | 0, _ => CRing.zero
  | n + 1, f => CRing.add (finSum (fun i : Fin n => f i.castSucc)) (f (Fin.last n))

section FinSum

variable {R : Type u} [CRing R]

theorem finSum_congr {n : Nat} {f g : Fin n → R} (h : ∀ i, f i = g i) :
    finSum f = finSum g := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [finSum]
    rw [ih (fun i => h i.castSucc), h (Fin.last n)]

theorem finSum_zero (n : Nat) : finSum (fun _ : Fin n => (CRing.zero : R)) = CRing.zero := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [finSum, ih, CRing.add_zero]

theorem finSum_const (n : Nat) (c : R) : finSum (fun _ : Fin n => c) = CRing.natMul n c := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [finSum, CRing.natMul]
    rw [ih]

theorem finSum_add {n : Nat} (f g : Fin n → R) :
    finSum (fun i => CRing.add (f i) (g i)) = CRing.add (finSum f) (finSum g) := by
  induction n with
  | zero => exact (CRing.add_zero CRing.zero).symm
  | succ n ih =>
    simp only [finSum, ih]
    calc CRing.add (CRing.add (finSum fun i : Fin n => f i.castSucc)
                              (finSum fun i : Fin n => g i.castSucc))
                   (CRing.add (f (Fin.last n)) (g (Fin.last n)))
        = CRing.add (finSum fun i : Fin n => f i.castSucc)
                    (CRing.add (finSum fun i : Fin n => g i.castSucc)
                               (CRing.add (f (Fin.last n)) (g (Fin.last n)))) := CRing.add_assoc _ _ _
      _ = CRing.add (finSum fun i : Fin n => f i.castSucc)
                    (CRing.add (CRing.add (finSum fun i : Fin n => g i.castSucc) (f (Fin.last n)))
                               (g (Fin.last n))) := by
            rw [← CRing.add_assoc (finSum fun i : Fin n => g i.castSucc) (f (Fin.last n)) (g (Fin.last n))]
      _ = CRing.add (finSum fun i : Fin n => f i.castSucc)
                    (CRing.add (CRing.add (f (Fin.last n)) (finSum fun i : Fin n => g i.castSucc))
                               (g (Fin.last n))) := by rw [CRing.add_comm (finSum fun i : Fin n => g i.castSucc)]
      _ = CRing.add (finSum fun i : Fin n => f i.castSucc)
                    (CRing.add (f (Fin.last n))
                               (CRing.add (finSum fun i : Fin n => g i.castSucc) (g (Fin.last n)))) := by
            rw [CRing.add_assoc (f (Fin.last n))]
      _ = CRing.add (CRing.add (finSum fun i : Fin n => f i.castSucc) (f (Fin.last n)))
                    (CRing.add (finSum fun i : Fin n => g i.castSucc) (g (Fin.last n))) :=
            (CRing.add_assoc _ _ _).symm

theorem finSum_neg {n : Nat} (f : Fin n → R) :
    finSum (fun i => CRing.neg (f i)) = CRing.neg (finSum f) := by
  induction n with
  | zero => exact CRing.neg_zero.symm
  | succ n ih => simp only [finSum, ih, CRing.neg_add_rev]

theorem finSum_sub {n : Nat} (f g : Fin n → R) :
    finSum (fun i => CRing.sub (f i) (g i)) = CRing.sub (finSum f) (finSum g) := by
  unfold CRing.sub
  rw [finSum_add, finSum_neg]

theorem finSum_mul_left {n : Nat} (c : R) (f : Fin n → R) :
    CRing.mul c (finSum f) = finSum (fun i => CRing.mul c (f i)) := by
  induction n with
  | zero => exact CRing.mul_zero c
  | succ n ih => simp only [finSum, CRing.left_distrib, ih]

theorem finSum_mul_right {n : Nat} (f : Fin n → R) (c : R) :
    CRing.mul (finSum f) c = finSum (fun i => CRing.mul (f i) c) := by
  induction n with
  | zero => exact CRing.zero_mul c
  | succ n ih => simp only [finSum, CRing.right_distrib, ih]

theorem finSum_comm {m n : Nat} (f : Fin m → Fin n → R) :
    finSum (fun i => finSum (fun j => f i j)) = finSum (fun j => finSum (fun i => f i j)) := by
  induction m with
  | zero =>
    simp only [finSum]
    exact (finSum_zero n).symm
  | succ m ih =>
    simp only [finSum, ih]
    exact (finSum_add (fun j => finSum (fun i : Fin m => f i.castSucc j))
                      (fun j => f (Fin.last m) j)).symm

theorem finSum_delta_left {n : Nat} (k : Fin n) (g : Fin n → R) :
    finSum (fun i => if i = k then g i else CRing.zero) = g k := by
  induction n with
  | zero => exact Fin.elim0 k
  | succ n ih =>
    refine Fin.lastCases ?_ ?_ k
    · simp only [finSum]
      have hzero : finSum (fun i : Fin n => if i.castSucc = Fin.last n then g i.castSucc else CRing.zero) = CRing.zero := by
        rw [finSum_congr (g := fun _ => CRing.zero)]
        · exact finSum_zero n
        · intro i
          have hne : i.castSucc ≠ Fin.last n := by
            intro h
            exact Nat.ne_of_lt i.isLt (congrArg Fin.val h)
          simp [hne]
      rw [hzero, CRing.zero_add]
      simp
    · intro j
      simp only [finSum]
      have hlast : (if Fin.last n = j.castSucc then g (Fin.last n) else CRing.zero) = CRing.zero := by
        have hne : Fin.last n ≠ j.castSucc := by
          intro h
          exact Nat.ne_of_gt j.isLt (congrArg Fin.val h)
        simp [hne]
      rw [hlast, CRing.add_zero]
      have hcast : finSum (fun i : Fin n => if i.castSucc = j.castSucc then g i.castSucc else CRing.zero) =
                   finSum (fun i : Fin n => if i = j then g i.castSucc else CRing.zero) := by
        apply finSum_congr
        intro i
        by_cases hij : i = j
        · subst hij; simp
        · have hne : i.castSucc ≠ j.castSucc := by
            intro h
            exact hij (Fin.ext (congrArg (Fin.val : Fin (n + 1) → Nat) h))
          simp [hij, hne]
      rw [hcast]
      exact ih j (fun i => g i.castSucc)

theorem finSum_delta_right {n : Nat} (k : Fin n) (g : Fin n → R) :
    finSum (fun i => if k = i then g i else CRing.zero) = g k := by
  have h : (fun i => if k = i then g i else CRing.zero) =
           (fun i => if i = k then g i else CRing.zero) := by
    funext i
    by_cases heq : i = k
    · subst heq; simp
    · have hne : k ≠ i := fun h => heq h.symm
      simp [heq, hne]
  rw [h]
  exact finSum_delta_left k g

theorem finSum_two (f : Fin 2 → R) :
    finSum f = CRing.add (f ⟨0, by decide⟩) (f ⟨1, by decide⟩) := by
  simp only [finSum, CRing.zero_add]
  rfl

end FinSum

theorem finSum_le {R : Type u} [OrdCRing R] {n : Nat} {f g : Fin n → R}
    (h : ∀ i, OrdCRing.le (f i) (g i)) : OrdCRing.le (finSum f) (finSum g) := by
  induction n with
  | zero => exact OrdCRing.le_refl CRing.zero
  | succ n ih =>
    simp only [finSum]
    exact OrdCRing.add_le_add (ih (fun i => h i.castSucc)) (h (Fin.last n))

theorem finSum_nonneg {R : Type u} [OrdCRing R] {n : Nat} {f : Fin n → R}
    (h : ∀ i, OrdCRing.le CRing.zero (f i)) : OrdCRing.le CRing.zero (finSum f) := by
  rw [← finSum_zero n]
  exact finSum_le h

theorem finSum_pos_of_exists_pos {R : Type u} [OrdCRing R] {n : Nat} {f : Fin n → R}
    (hnn : ∀ i, OrdCRing.le CRing.zero (f i)) (k : Fin n) (hk : OrdCRing.lt CRing.zero (f k)) :
    OrdCRing.lt CRing.zero (finSum f) := by
  induction n with
  | zero => exact Fin.elim0 k
  | succ n ih =>
    refine Fin.lastCases ?_ ?_ k hk
    · intro hlast
      simp only [finSum]
      have h1 : OrdCRing.le CRing.zero (finSum (fun i : Fin n => f i.castSucc)) :=
        finSum_nonneg (fun i => hnn i.castSucc)
      have h2 := OrdCRing.add_lt_add_left hlast (finSum (fun i : Fin n => f i.castSucc))
      rw [CRing.add_zero] at h2
      exact OrdCRing.lt_of_le_of_lt h1 h2
    · intro j hj
      simp only [finSum]
      have h1 : OrdCRing.lt CRing.zero (finSum (fun i : Fin n => f i.castSucc)) :=
        ih (fun i => hnn i.castSucc) j hj
      have h2 := OrdCRing.add_le_add_left (hnn (Fin.last n)) (finSum (fun i : Fin n => f i.castSucc))
      rw [CRing.add_zero] at h2
      exact OrdCRing.lt_of_lt_of_le h1 h2

/-! ### Vectors, Matrices, Transpose, `GLMat`, `OrthMat` -/

abbrev Vec (d : Nat) (R : Type u) := Fin d → R
abbrev Mat (n : Nat) (R : Type u) := Fin n → Fin n → R
abbrev RectMat (m n : Nat) (R : Type u) := Fin m → Fin n → R

def vecZero {d : Nat} {R : Type u} [CRing R] : Vec d R := fun _ => CRing.zero
def vecAdd {d : Nat} {R : Type u} [CRing R] (u v : Vec d R) : Vec d R :=
  fun i => CRing.add (u i) (v i)
def vecNeg {d : Nat} {R : Type u} [CRing R] (u : Vec d R) : Vec d R :=
  fun i => CRing.neg (u i)
def vecSub {d : Nat} {R : Type u} [CRing R] (u v : Vec d R) : Vec d R :=
  fun i => CRing.sub (u i) (v i)
def vecSMul {d : Nat} {R : Type u} [CRing R] (c : R) (u : Vec d R) : Vec d R :=
  fun i => CRing.mul c (u i)

def dot {d : Nat} {R : Type u} [CRing R] (u v : Vec d R) : R :=
  finSum (fun i => CRing.mul (u i) (v i))

def normSq {d : Nat} {R : Type u} [CRing R] (u : Vec d R) : R := dot u u

def rectMul {m n : Nat} {R : Type u} [CRing R] (M : RectMat m n R) (x : Vec n R) : Vec m R :=
  fun i => finSum (fun j => CRing.mul (M i j) (x j))

def mv {n : Nat} {R : Type u} [CRing R] (A : Mat n R) (x : Vec n R) : Vec n R :=
  rectMul A x

theorem vecAdd_assoc {d : Nat} {R : Type u} [CRing R] (u v w : Vec d R) :
    vecAdd (vecAdd u v) w = vecAdd u (vecAdd v w) := by
  funext i; exact CRing.add_assoc _ _ _

theorem vecAdd_zero {d : Nat} {R : Type u} [CRing R] (u : Vec d R) :
    vecAdd u vecZero = u := by
  funext i; exact CRing.add_zero _

theorem vecZero_add {d : Nat} {R : Type u} [CRing R] (u : Vec d R) :
    vecAdd vecZero u = u := by
  funext i; exact CRing.zero_add _

theorem vecSub_self {d : Nat} {R : Type u} [CRing R] (u : Vec d R) :
    vecSub u u = vecZero := by
  funext i; exact CRing.sub_self _

theorem vecSub_add_cancel {d : Nat} {R : Type u} [CRing R] (u v : Vec d R) :
    vecAdd (vecSub u v) v = u := by
  funext i; exact CRing.sub_add_cancel _ _

theorem vecAdd_sub_cancel {d : Nat} {R : Type u} [CRing R] (u v : Vec d R) :
    vecSub (vecAdd u v) v = u := by
  funext i; exact CRing.add_sub_cancel _ _

theorem vecSub_add_vecAdd_cancel {d : Nat} {R : Type u} [CRing R] (u v b : Vec d R) :
    vecSub (vecAdd u b) (vecAdd v b) = vecSub u v := by
  funext i
  change CRing.sub (CRing.add (u i) (b i)) (CRing.add (v i) (b i)) = CRing.sub (u i) (v i)
  unfold CRing.sub
  rw [CRing.neg_add_rev]
  calc CRing.add (CRing.add (u i) (b i)) (CRing.add (CRing.neg (v i)) (CRing.neg (b i)))
      = CRing.add (u i) (CRing.add (b i) (CRing.add (CRing.neg (v i)) (CRing.neg (b i)))) :=
          CRing.add_assoc _ _ _
    _ = CRing.add (u i) (CRing.add (b i) (CRing.add (CRing.neg (b i)) (CRing.neg (v i)))) := by
          rw [CRing.add_comm (CRing.neg (v i)) (CRing.neg (b i))]
    _ = CRing.add (u i) (CRing.add (CRing.add (b i) (CRing.neg (b i))) (CRing.neg (v i))) := by
          rw [← CRing.add_assoc (b i)]
    _ = CRing.add (u i) (CRing.add CRing.zero (CRing.neg (v i))) := by rw [CRing.add_neg]
    _ = CRing.add (u i) (CRing.neg (v i)) := by rw [CRing.zero_add]

theorem rectMul_zero {m n : Nat} {R : Type u} [CRing R] (M : RectMat m n R) :
    rectMul M (vecZero : Vec n R) = vecZero := by
  funext i
  unfold rectMul vecZero
  rw [finSum_congr (fun j => CRing.mul_zero (M i j))]
  exact finSum_zero n

theorem rectMul_add {m n : Nat} {R : Type u} [CRing R] (M : RectMat m n R) (u v : Vec n R) :
    rectMul M (vecAdd u v) = vecAdd (rectMul M u) (rectMul M v) := by
  funext i
  unfold rectMul vecAdd
  rw [finSum_congr (fun j => CRing.left_distrib (M i j) (u j) (v j))]
  exact finSum_add _ _

theorem rectMul_sub {m n : Nat} {R : Type u} [CRing R] (M : RectMat m n R) (u v : Vec n R) :
    rectMul M (vecSub u v) = vecSub (rectMul M u) (rectMul M v) := by
  funext i
  unfold rectMul vecSub
  rw [finSum_congr (fun j => CRing.mul_sub (M i j) (u j) (v j))]
  exact finSum_sub _ _

theorem mv_zero {n : Nat} {R : Type u} [CRing R] (A : Mat n R) :
    mv A (vecZero : Vec n R) = vecZero := rectMul_zero A

theorem mv_add {n : Nat} {R : Type u} [CRing R] (A : Mat n R) (u v : Vec n R) :
    mv A (vecAdd u v) = vecAdd (mv A u) (mv A v) := rectMul_add A u v

theorem mv_sub {n : Nat} {R : Type u} [CRing R] (A : Mat n R) (u v : Vec n R) :
    mv A (vecSub u v) = vecSub (mv A u) (mv A v) := rectMul_sub A u v

theorem dot_comm {d : Nat} {R : Type u} [CRing R] (u v : Vec d R) : dot u v = dot v u := by
  unfold dot
  apply finSum_congr
  intro i
  exact CRing.mul_comm _ _

theorem dot_sub_right {d : Nat} {R : Type u} [CRing R] (u v w : Vec d R) :
    dot u (vecSub v w) = CRing.sub (dot u v) (dot u w) := by
  unfold dot vecSub
  rw [finSum_congr (fun i => CRing.mul_sub (u i) (v i) (w i))]
  exact finSum_sub _ _

theorem dot_neg_right {d : Nat} {R : Type u} [CRing R] (u v : Vec d R) :
    dot u (vecNeg v) = CRing.neg (dot u v) := by
  unfold dot vecNeg
  rw [finSum_congr (fun i => CRing.mul_neg (u i) (v i))]
  exact finSum_neg _

namespace Mat

variable {n : Nat} {R : Type u} [CRing R]

def zero : Mat n R := fun _ _ => CRing.zero
def one : Mat n R := fun i j => if i = j then CRing.one else CRing.zero
def add (A B : Mat n R) : Mat n R := fun i j => CRing.add (A i j) (B i j)
def neg (A : Mat n R) : Mat n R := fun i j => CRing.neg (A i j)
def sub (A B : Mat n R) : Mat n R := fun i j => CRing.sub (A i j) (B i j)
def transpose (A : Mat n R) : Mat n R := fun i j => A j i
def mul (A B : Mat n R) : Mat n R := fun i j => finSum (fun k => CRing.mul (A i k) (B k j))
def pow (A : Mat n R) : Nat → Mat n R
  | 0 => one
  | k + 1 => mul (pow A k) A
def trace (A : Mat n R) : R := finSum (fun i => A i i)

omit [CRing R] in
theorem ext {A B : Mat n R} (h : ∀ i j, A i j = B i j) : A = B := by
  funext i j; exact h i j

omit [CRing R] in
theorem transpose_transpose (A : Mat n R) : transpose (transpose A) = A := rfl

theorem mul_assoc (A B C : Mat n R) : mul (mul A B) C = mul A (mul B C) := by
  apply ext; intro i j
  change finSum (fun k => CRing.mul (finSum (fun l => CRing.mul (A i l) (B l k))) (C k j)) =
         finSum (fun l => CRing.mul (A i l) (finSum (fun k => CRing.mul (B l k) (C k j))))
  calc finSum (fun k => CRing.mul (finSum (fun l => CRing.mul (A i l) (B l k))) (C k j))
      = finSum (fun k => finSum (fun l => CRing.mul (CRing.mul (A i l) (B l k)) (C k j))) := by
          apply finSum_congr; intro k; exact finSum_mul_right _ _
    _ = finSum (fun l => finSum (fun k => CRing.mul (CRing.mul (A i l) (B l k)) (C k j))) :=
          finSum_comm _
    _ = finSum (fun l => finSum (fun k => CRing.mul (A i l) (CRing.mul (B l k) (C k j)))) := by
          apply finSum_congr; intro l; apply finSum_congr; intro k; exact CRing.mul_assoc _ _ _
    _ = finSum (fun l => CRing.mul (A i l) (finSum (fun k => CRing.mul (B l k) (C k j)))) := by
          apply finSum_congr; intro l; exact (finSum_mul_left _ _).symm

theorem one_mul (A : Mat n R) : mul one A = A := by
  apply ext; intro i j
  change finSum (fun k => CRing.mul (if i = k then CRing.one else CRing.zero) (A k j)) = A i j
  have h : finSum (fun k => CRing.mul (if i = k then CRing.one else CRing.zero) (A k j)) =
           finSum (fun k => if i = k then A k j else CRing.zero) := by
    apply finSum_congr; intro k
    by_cases hik : i = k
    · simp [hik, CRing.one_mul]
    · simp [hik, CRing.zero_mul]
  rw [h]
  exact finSum_delta_right i (fun k => A k j)

theorem mul_one (A : Mat n R) : mul A one = A := by
  apply ext; intro i j
  change finSum (fun k => CRing.mul (A i k) (if k = j then CRing.one else CRing.zero)) = A i j
  have h : finSum (fun k => CRing.mul (A i k) (if k = j then CRing.one else CRing.zero)) =
           finSum (fun k => if k = j then A i k else CRing.zero) := by
    apply finSum_congr; intro k
    by_cases hkj : k = j
    · simp [hkj, CRing.mul_one]
    · simp [hkj, CRing.mul_zero]
  rw [h]
  exact finSum_delta_left j (fun k => A i k)

theorem sub_mul (A B C : Mat n R) : mul (sub A B) C = sub (mul A C) (mul B C) := by
  apply ext; intro i j
  change finSum (fun k => CRing.mul (CRing.sub (A i k) (B i k)) (C k j)) =
         CRing.sub (finSum (fun k => CRing.mul (A i k) (C k j)))
                   (finSum (fun k => CRing.mul (B i k) (C k j)))
  rw [finSum_congr (fun k => CRing.sub_mul (A i k) (B i k) (C k j))]
  exact finSum_sub _ _

theorem transpose_mul (A B : Mat n R) : transpose (mul A B) = mul (transpose B) (transpose A) := by
  apply ext; intro i j
  change finSum (fun k => CRing.mul (A j k) (B k i)) =
         finSum (fun k => CRing.mul (B k i) (A j k))
  apply finSum_congr; intro k; exact CRing.mul_comm _ _

theorem trace_sub (A B : Mat n R) : trace (sub A B) = CRing.sub (trace A) (trace B) :=
  finSum_sub (fun i => A i i) (fun i => B i i)

theorem trace_mul_comm (A B : Mat n R) : trace (mul A B) = trace (mul B A) := by
  unfold trace mul
  calc finSum (fun i => finSum (fun k => CRing.mul (A i k) (B k i)))
      = finSum (fun k => finSum (fun i => CRing.mul (A i k) (B k i))) := finSum_comm _
    _ = finSum (fun k => finSum (fun i => CRing.mul (B k i) (A i k))) := by
          apply finSum_congr; intro k; apply finSum_congr; intro i; exact CRing.mul_comm _ _

theorem mv_one (x : Vec n R) : mv (one : Mat n R) x = x := by
  funext i
  change finSum (fun j => CRing.mul (if i = j then CRing.one else CRing.zero) (x j)) = x i
  have h : finSum (fun j => CRing.mul (if i = j then CRing.one else CRing.zero) (x j)) =
           finSum (fun j => if i = j then x j else CRing.zero) := by
    apply finSum_congr; intro j
    by_cases hij : i = j
    · simp [hij, CRing.one_mul]
    · simp [hij, CRing.zero_mul]
  rw [h]
  exact finSum_delta_right i x

theorem mv_mul (A B : Mat n R) (x : Vec n R) : mv (mul A B) x = mv A (mv B x) := by
  funext i
  change finSum (fun k => CRing.mul (finSum (fun l => CRing.mul (A i l) (B l k))) (x k)) =
         finSum (fun l => CRing.mul (A i l) (finSum (fun k => CRing.mul (B l k) (x k))))
  calc finSum (fun k => CRing.mul (finSum (fun l => CRing.mul (A i l) (B l k))) (x k))
      = finSum (fun k => finSum (fun l => CRing.mul (CRing.mul (A i l) (B l k)) (x k))) := by
          apply finSum_congr; intro k; exact finSum_mul_right _ _
    _ = finSum (fun l => finSum (fun k => CRing.mul (CRing.mul (A i l) (B l k)) (x k))) :=
          finSum_comm _
    _ = finSum (fun l => finSum (fun k => CRing.mul (A i l) (CRing.mul (B l k) (x k)))) := by
          apply finSum_congr; intro l; apply finSum_congr; intro k; exact CRing.mul_assoc _ _ _
    _ = finSum (fun l => CRing.mul (A i l) (finSum (fun k => CRing.mul (B l k) (x k)))) := by
          apply finSum_congr; intro l; exact (finSum_mul_left _ _).symm

theorem dot_mv_left (A : Mat n R) (u v : Vec n R) :
    dot (mv A u) v = dot u (mv (transpose A) v) := by
  unfold dot mv rectMul transpose
  calc finSum (fun i => CRing.mul (finSum (fun j => CRing.mul (A i j) (u j))) (v i))
      = finSum (fun i => finSum (fun j => CRing.mul (CRing.mul (A i j) (u j)) (v i))) := by
          apply finSum_congr; intro i; exact finSum_mul_right _ _
    _ = finSum (fun j => finSum (fun i => CRing.mul (CRing.mul (A i j) (u j)) (v i))) :=
          finSum_comm _
    _ = finSum (fun j => finSum (fun i => CRing.mul (u j) (CRing.mul (A i j) (v i)))) := by
          apply finSum_congr; intro j; apply finSum_congr; intro i
          rw [CRing.mul_comm (A i j) (u j), CRing.mul_assoc]
    _ = finSum (fun j => CRing.mul (u j) (finSum (fun i => CRing.mul (A i j) (v i)))) := by
          apply finSum_congr; intro j; exact (finSum_mul_left _ _).symm

end Mat

/-- Invertible `n × n` chart gauge transformation `g ∈ GL(n, R)`. -/
structure GLMat (n : Nat) (R : Type u) [CRing R] where
  val : Mat n R
  inv : Mat n R
  mul_inv : Mat.mul val inv = Mat.one
  inv_mul : Mat.mul inv val = Mat.one

namespace GLMat

variable {n : Nat} {R : Type u} [CRing R]

def id : GLMat n R where
  val := Mat.one
  inv := Mat.one
  mul_inv := Mat.one_mul Mat.one
  inv_mul := Mat.one_mul Mat.one

def conj (G : GLMat n R) (A : Mat n R) : Mat n R :=
  Mat.mul (Mat.mul G.val A) G.inv

theorem conj_one (G : GLMat n R) : conj G Mat.one = Mat.one := by
  unfold conj; rw [Mat.mul_one, G.mul_inv]

theorem conj_mul (G : GLMat n R) (A B : Mat n R) :
    conj G (Mat.mul A B) = Mat.mul (conj G A) (conj G B) := by
  unfold conj
  calc Mat.mul (Mat.mul G.val (Mat.mul A B)) G.inv
      = Mat.mul (Mat.mul (Mat.mul G.val A) B) G.inv := by rw [Mat.mul_assoc G.val A B]
    _ = Mat.mul (Mat.mul (Mat.mul G.val A) (Mat.mul Mat.one B)) G.inv := by rw [Mat.one_mul]
    _ = Mat.mul (Mat.mul (Mat.mul G.val A) (Mat.mul (Mat.mul G.inv G.val) B)) G.inv := by rw [G.inv_mul]
    _ = Mat.mul (Mat.mul (Mat.mul (Mat.mul G.val A) G.inv) (Mat.mul G.val B)) G.inv := by
          rw [Mat.mul_assoc G.inv G.val B, ← Mat.mul_assoc (Mat.mul G.val A) G.inv (Mat.mul G.val B)]
    _ = Mat.mul (Mat.mul (Mat.mul G.val A) G.inv) (Mat.mul (Mat.mul G.val B) G.inv) := by
          rw [Mat.mul_assoc]

theorem conj_pow (G : GLMat n R) (A : Mat n R) :
    ∀ m : Nat, Mat.pow (conj G A) m = conj G (Mat.pow A m)
  | 0 => (conj_one G).symm
  | m + 1 => by rw [Mat.pow, conj_pow G A m, ← conj_mul, Mat.pow]

theorem trace_conj (G : GLMat n R) (A : Mat n R) :
    Mat.trace (conj G A) = Mat.trace A := by
  unfold conj
  rw [Mat.trace_mul_comm, ← Mat.mul_assoc, G.inv_mul, Mat.one_mul]

end GLMat

/-- Orthogonal `n × n` matrix `Q ∈ O(n, R)` (`Qᵀ Q = Q Qᵀ = I`). -/
structure OrthMat (n : Nat) (R : Type u) [CRing R] where
  val : Mat n R
  transpose_mul : Mat.mul (Mat.transpose val) val = Mat.one
  mul_transpose : Mat.mul val (Mat.transpose val) = Mat.one

namespace OrthMat

variable {n : Nat} {R : Type u} [CRing R]

def toGL (Q : OrthMat n R) : GLMat n R where
  val := Q.val
  inv := Mat.transpose Q.val
  mul_inv := Q.mul_transpose
  inv_mul := Q.transpose_mul

theorem preserves_dot (Q : OrthMat n R) (u v : Vec n R) :
    dot (mv Q.val u) (mv Q.val v) = dot u v := by
  rw [Mat.dot_mv_left, ← Mat.mv_mul, Q.transpose_mul, Mat.mv_one]

theorem preserves_normSq (Q : OrthMat n R) (u : Vec n R) :
    normSq (mv Q.val u) = normSq u :=
  preserves_dot Q u u

theorem mv_transpose_mv (Q : OrthMat n R) (u : Vec n R) :
    mv (Mat.transpose Q.val) (mv Q.val u) = u := by
  rw [← Mat.mv_mul, Q.transpose_mul, Mat.mv_one]

theorem mv_mv_transpose (Q : OrthMat n R) (u : Vec n R) :
    mv Q.val (mv (Mat.transpose Q.val) u) = u := by
  rw [← Mat.mv_mul, Q.mul_transpose, Mat.mv_one]

end OrthMat

/-- Abstract semimetric space valued in an ordered commutative ring `R`. -/
class SemiMetric (X : Type u) (R : Type v) [OrdCRing R] where
  dist : X → X → R
  dist_nonneg : ∀ x y, OrdCRing.le CRing.zero (dist x y)
  dist_self : ∀ x, dist x x = CRing.zero
  dist_symm : ∀ x y, dist x y = dist y x
  dist_triangle : ∀ x y z, OrdCRing.le (dist x z) (CRing.add (dist x y) (dist y z))

instance : SemiMetric Rat Rat where
  dist x y := (x - y).abs
  dist_nonneg x y := rat_abs_nonneg (x - y)
  dist_self x := by
    rw [rat_sub_eq_cring_sub, CRing.sub_self (R := Rat)]
    decide +kernel
  dist_symm x y := rat_abs_sub_comm x y
  dist_triangle x y z := rat_abs_sub_triangle x y z

/-! ## Pillar 1: Approximate Semiconjugacy with Controlled Tangent-Kernel Leakage -/

/-- Visit-indexed recurrent trajectory `chain F v x0 = F (v-1) (... (F 0 x0))`. -/
def chain {X : Nat → Type u} (F : ∀ v, X v → X (v + 1)) :
    (v : Nat) → X 0 → X v
  | 0, x0 => x0
  | v + 1, x0 => F v (chain F v x0)

theorem chain_zero {X : Nat → Type u} (F : ∀ v, X v → X (v + 1)) (x0 : X 0) :
    chain F 0 x0 = x0 := rfl

theorem chain_succ {X : Nat → Type u} (F : ∀ v, X v → X (v + 1)) (v : Nat) (x0 : X 0) :
    chain F (v + 1) x0 = F v (chain F v x0) := rfl

/-- Suffix product `∏_{j = start}^{V - 1} L_j`. -/
def suffixProd {R : Type u} [CRing R] (L : Nat → R) (start : Nat) : Nat → R
  | 0 => CRing.one
  | V + 1 => if start ≤ V then CRing.mul (suffixProd L start V) (L V) else CRing.one

theorem suffixProd_self {R : Type u} [CRing R] (L : Nat → R) (V : Nat) :
    suffixProd L V V = CRing.one := by
  cases V with
  | zero => rfl
  | succ V =>
    have h : ¬(V + 1 ≤ V) := Nat.not_succ_le_self V
    simp only [suffixProd, h, ↓reduceIte]

theorem suffixProd_succ_of_le {R : Type u} [CRing R] (L : Nat → R) {start V : Nat}
    (h : start ≤ V) :
    suffixProd L start (V + 1) = CRing.mul (suffixProd L start V) (L V) := by
  simp only [suffixProd, h, ↓reduceIte]

theorem suffixProd_nonneg {R : Type u} [OrdCRing R] {L : Nat → R}
    (hL : ∀ j, OrdCRing.le CRing.zero (L j)) (start V : Nat) :
    OrdCRing.le CRing.zero (suffixProd L start V) := by
  induction V with
  | zero => exact OrdCRing.zero_le_one
  | succ V ih =>
    unfold suffixProd
    by_cases h : start ≤ V
    · simp only [h, ↓reduceIte]
      exact OrdCRing.mul_nonneg ih (hL V)
    · simp only [h, ↓reduceIte]
      exact OrdCRing.zero_le_one

theorem suffixProd_le {R : Type u} [OrdCRing R] {L M : Nat → R}
    (hL : ∀ j, OrdCRing.le CRing.zero (L j))
    (hLM : ∀ j, OrdCRing.le (L j) (M j)) (start V : Nat) :
    OrdCRing.le (suffixProd L start V) (suffixProd M start V) := by
  induction V with
  | zero => exact OrdCRing.le_refl CRing.one
  | succ V ih =>
    unfold suffixProd
    by_cases h : start ≤ V
    · simp only [h, ↓reduceIte]
      exact OrdCRing.mul_le_mul ih (hLM V) (suffixProd_nonneg hL start V)
        (OrdCRing.le_trans (hL V) (hLM V))
    · simp only [h, ↓reduceIte]
      exact OrdCRing.le_refl CRing.one

/-- Weighted multi-visit transport certificate `∑_{v=0}^{V-1} a_v ∏_{j=v+1}^{V-1} L_j`. -/
def certSum {R : Type u} [CRing R] (a L : Nat → R) (V : Nat) : R :=
  finSum (fun v : Fin V => CRing.mul (a v.val) (suffixProd L (v.val + 1) V))

theorem certSum_zero {R : Type u} [CRing R] (a L : Nat → R) : certSum a L 0 = CRing.zero := rfl

theorem certSum_succ {R : Type u} [CRing R] (a L : Nat → R) (V : Nat) :
    certSum a L (V + 1) = CRing.add (CRing.mul (L V) (certSum a L V)) (a V) := by
  unfold certSum
  simp only [finSum]
  have hlast : CRing.mul (a (Fin.last V).val) (suffixProd L ((Fin.last V).val + 1) (V + 1)) = a V := by
    simp only [Fin.val_last]
    rw [suffixProd_self, CRing.mul_one]
  have hhead : finSum (fun v : Fin V => CRing.mul (a v.castSucc.val)
      (suffixProd L (v.castSucc.val + 1) (V + 1))) =
      CRing.mul (L V) (finSum (fun v : Fin V => CRing.mul (a v.val) (suffixProd L (v.val + 1) V))) := by
    rw [finSum_mul_left]
    apply finSum_congr
    intro v
    have hle : v.val + 1 ≤ V := v.isLt
    change CRing.mul (a v.val) (suffixProd L (v.val + 1) (V + 1)) =
           CRing.mul (L V) (CRing.mul (a v.val) (suffixProd L (v.val + 1) V))
    rw [suffixProd_succ_of_le L hle, CRing.mul_comm (L V), CRing.mul_assoc]
  rw [hhead, hlast]

theorem certSum_le {R : Type u} [OrdCRing R] {a b L M : Nat → R}
    (ha : ∀ v, OrdCRing.le CRing.zero (a v))
    (hab : ∀ v, OrdCRing.le (a v) (b v))
    (hL : ∀ j, OrdCRing.le CRing.zero (L j))
    (hLM : ∀ j, OrdCRing.le (L j) (M j)) (V : Nat) :
    OrdCRing.le (certSum a L V) (certSum b M V) := by
  unfold certSum
  apply finSum_le
  intro v
  exact OrdCRing.mul_le_mul (hab v.val) (suffixProd_le hL hLM (v.val + 1) V)
    (ha v.val) (suffixProd_nonneg (fun j => OrdCRing.le_trans (hL j) (hLM j)) (v.val + 1) V)

/-- Leaky multi-visit transport certificate `TC_leaky(V)`. -/
def leakyCert {R : Type u} [CRing R] (dPar etaKer L : Nat → R) (V : Nat) : R :=
  certSum (fun v => CRing.add (dPar v) (etaKer v)) L V

/-- Single-visit total commutation defect `δ_v(x) = dist(P_{v+1}(F_v(x)), G_v(P_v(x)))`. -/
def totalDefect {R : Type u} [OrdCRing R] {X Y : Nat → Type v}
    [∀ v, SemiMetric (Y v) R]
    (P : ∀ v, X v → Y v) (F : ∀ v, X v → X (v + 1)) (G : ∀ v, Y v → Y (v + 1))
    (v : Nat) (x : X v) : R :=
  SemiMetric.dist (P (v + 1) (F v x)) (G v (P v x))

/-- Horizontal section mismatch `δ_v^∥(x) = dist(P_{v+1}(F_v(Π_v^∥ x)), G_v(P_v(x)))`. -/
def sectionDefect {R : Type u} [OrdCRing R] {X Y : Nat → Type v}
    [∀ v, SemiMetric (Y v) R]
    (P : ∀ v, X v → Y v) (piPar : ∀ v, X v → X v)
    (F : ∀ v, X v → X (v + 1)) (G : ∀ v, Y v → Y (v + 1))
    (v : Nat) (x : X v) : R :=
  SemiMetric.dist (P (v + 1) (F v (piPar v x))) (G v (P v x))

/-- Tangent-kernel (dark-fiber) leakage `η_v^ker(x) = dist(P_{v+1}(F_v(x)), P_{v+1}(F_v(Π_v^∥ x)))`. -/
def kernelLeakage {R : Type u} [OrdCRing R] {X Y : Nat → Type v}
    [∀ v, SemiMetric (Y v) R]
    (P : ∀ v, X v → Y v) (piPar : ∀ v, X v → X v)
    (F : ∀ v, X v → X (v + 1))
    (v : Nat) (x : X v) : R :=
  SemiMetric.dist (P (v + 1) (F v x)) (P (v + 1) (F v (piPar v x)))

/-- **T1 (`defect_decomp_bound`).** Single-visit commutation defect decomposes into
horizontal section mismatch plus tangent-kernel (dark-fiber) leakage:
`δ_v(x) ≤ δ_v^∥(x) + η_v^ker(x)`. -/
theorem defect_decomp_bound {R : Type u} [OrdCRing R] {X Y : Nat → Type v}
    [∀ v, SemiMetric (Y v) R]
    (P : ∀ v, X v → Y v) (piPar : ∀ v, X v → X v)
    (F : ∀ v, X v → X (v + 1)) (G : ∀ v, Y v → Y (v + 1))
    (v : Nat) (x : X v) :
    OrdCRing.le (totalDefect (R := R) P F G v x)
      (CRing.add (sectionDefect (R := R) P piPar F G v x) (kernelLeakage (R := R) P piPar F v x)) := by
  unfold totalDefect sectionDefect kernelLeakage
  rw [CRing.add_comm]
  exact SemiMetric.dist_triangle (R := R)
    (P (v + 1) (F v x)) (P (v + 1) (F v (piPar v x))) (G v (P v x))

/-- **T2 (`linear_defect_exact_decomp`).** For linear compressed projections and
transitions with splitting `x = Π^∥ x + Π^ker x` (`P (Π^ker x) = 0`), we have
`P (Π^∥ x) = P x` AND exact additive decomposition of the linear commutation residual:
`Q(F x) - G(P x) = (Q(F (Π^∥ x)) - G(P x)) + Q(F (Π^ker x))`. -/
theorem linear_defect_exact_decomp {R : Type u} [CRing R] {d e k l : Nat}
    (P : RectMat k d R) (Q : RectMat l e R) (F : RectMat e d R) (G : RectMat l k R)
    (piPar piKer : Vec d R → Vec d R)
    (hsplit : ∀ x, x = vecAdd (piPar x) (piKer x))
    (hker : ∀ x, rectMul P (piKer x) = vecZero)
    (x : Vec d R) :
    rectMul P (piPar x) = rectMul P x ∧
    vecSub (rectMul Q (rectMul F x)) (rectMul G (rectMul P x)) =
      vecAdd (vecSub (rectMul Q (rectMul F (piPar x))) (rectMul G (rectMul P x)))
             (rectMul Q (rectMul F (piKer x))) := by
  constructor
  · have hpx : rectMul P x = vecAdd (rectMul P (piPar x)) (rectMul P (piKer x)) := by
      conv => lhs; rw [hsplit x]
      exact rectMul_add P (piPar x) (piKer x)
    rw [hker x, vecAdd_zero] at hpx
    exact hpx.symm
  · have hqfx : rectMul Q (rectMul F x) =
        vecAdd (rectMul Q (rectMul F (piPar x))) (rectMul Q (rectMul F (piKer x))) := by
      conv => lhs; rw [hsplit x]
      rw [rectMul_add F, rectMul_add Q]
    rw [hqfx]
    funext i
    change CRing.sub (CRing.add (rectMul Q (rectMul F (piPar x)) i) (rectMul Q (rectMul F (piKer x)) i))
                     (rectMul G (rectMul P x) i) =
           CRing.add (CRing.sub (rectMul Q (rectMul F (piPar x)) i) (rectMul G (rectMul P x) i))
                     (rectMul Q (rectMul F (piKer x)) i)
    unfold CRing.sub
    rw [CRing.add_assoc, CRing.add_comm (rectMul Q (rectMul F (piKer x)) i) (CRing.neg (rectMul G (rectMul P x) i)),
        ← CRing.add_assoc]

/-- **T3 (`leaky_semiconjugacy_telescope`).** For Lipschitz semantic transitions
`Lip(G_v) ≤ L_v` (`0 ≤ L_v`), horizontal section mismatch bounds `δ_v^∥`, and
tangent-kernel leakage bounds `η_v^ker`, the multi-visit trajectory error satisfies
`e_V ≤ ∑_{v=0}^{V-1} (δ_v^∥ + η_v^ker) ∏_{j=v+1}^{V-1} L_j`. -/
theorem leaky_semiconjugacy_telescope {R : Type u} [OrdCRing R] {X Y : Nat → Type v}
    [∀ v, SemiMetric (Y v) R]
    (P : ∀ v, X v → Y v) (piPar : ∀ v, X v → X v)
    (F : ∀ v, X v → X (v + 1)) (G : ∀ v, Y v → Y (v + 1))
    (dPar etaKer L : Nat → R) (x0 : X 0)
    (hL_nn : ∀ v, OrdCRing.le CRing.zero (L v))
    (hLip : ∀ v y1 y2, OrdCRing.le (SemiMetric.dist (R := R) (G v y1) (G v y2))
      (CRing.mul (L v) (SemiMetric.dist (R := R) y1 y2)))
    (hdPar : ∀ v, OrdCRing.le (sectionDefect (R := R) P piPar F G v (chain F v x0)) (dPar v))
    (heta : ∀ v, OrdCRing.le (kernelLeakage (R := R) P piPar F v (chain F v x0)) (etaKer v))
    (V : Nat) :
    OrdCRing.le
      (SemiMetric.dist (R := R) (P V (chain F V x0)) (chain G V (P 0 x0)))
      (leakyCert dPar etaKer L V) := by
  induction V with
  | zero =>
    unfold leakyCert
    rw [chain_zero, chain_zero, SemiMetric.dist_self (R := R), certSum_zero]
    exact OrdCRing.le_refl CRing.zero
  | succ V ih =>
    unfold leakyCert
    rw [certSum_succ, chain_succ, chain_succ]
    have htri := SemiMetric.dist_triangle (R := R)
      (P (V + 1) (F V (chain F V x0)))
      (G V (P V (chain F V x0)))
      (G V (chain G V (P 0 x0)))
    have hdef : OrdCRing.le
        (SemiMetric.dist (R := R) (P (V + 1) (F V (chain F V x0))) (G V (P V (chain F V x0))))
        (CRing.add (dPar V) (etaKer V)) :=
      OrdCRing.le_trans
        (defect_decomp_bound (R := R) P piPar F G V (chain F V x0))
        (OrdCRing.add_le_add (hdPar V) (heta V))
    have hprop : OrdCRing.le
        (SemiMetric.dist (R := R) (G V (P V (chain F V x0))) (G V (chain G V (P 0 x0))))
        (CRing.mul (L V) (leakyCert dPar etaKer L V)) :=
      OrdCRing.le_trans
        (hLip V (P V (chain F V x0)) (chain G V (P 0 x0)))
        (OrdCRing.mul_le_mul_of_nonneg_left ih (hL_nn V))
    have hsum := OrdCRing.add_le_add hdef hprop
    rw [CRing.add_comm (CRing.add (dPar V) (etaKer V))] at hsum
    exact OrdCRing.le_trans htri hsum

/-! ### Tightness Witness for `leaky_semiconjugacy_telescope` -/

private def tightF (_ : Nat) (x : Vec 2 Rat) : Vec 2 Rat :=
  fun i => if i.val = 0 then (1 / 2 : Rat) * x ⟨0, by decide⟩ + 1 + x ⟨1, by decide⟩
           else x ⟨1, by decide⟩

private def tightP (_ : Nat) (x : Vec 2 Rat) : Rat := x ⟨0, by decide⟩

private def tightPiPar (_ : Nat) (x : Vec 2 Rat) : Vec 2 Rat :=
  fun i => if i.val = 0 then x ⟨0, by decide⟩ else 0

private def tightG (_ : Nat) (y : Rat) : Rat := (1 / 2 : Rat) * y

private def tightX0 : Vec 2 Rat := fun i => if i.val = 0 then 0 else 2

private theorem tight_chain_coords (V : Nat) :
    (chain (X := fun _ => Vec 2 Rat) tightF V tightX0) ⟨1, by decide⟩ = 2 ∧
    (0 : Rat) ≤ (chain (X := fun _ => Vec 2 Rat) tightF V tightX0) ⟨0, by decide⟩ ∧
    chain (X := fun _ => Rat) tightG V (tightP 0 tightX0) = 0 ∧
    (chain (X := fun _ => Vec 2 Rat) tightF V tightX0) ⟨0, by decide⟩ =
      leakyCert (fun _ => (1 : Rat)) (fun _ => (2 : Rat)) (fun _ => (1 / 2 : Rat)) V := by
  induction V with
  | zero =>
    refine ⟨rfl, ?_, rfl, rfl⟩
    change (0 : Rat) ≤ (0 : Rat)
    exact Rat.le_refl
  | succ V ih =>
    rcases ih with ⟨h1, h0nn, hy, heq⟩
    have hx1 : (chain (X := fun _ => Vec 2 Rat) tightF (V + 1) tightX0) ⟨1, by decide⟩ = 2 := by
      rw [chain_succ]
      change (chain (X := fun _ => Vec 2 Rat) tightF V tightX0) ⟨1, by decide⟩ = 2
      exact h1
    have hx0_step : (chain (X := fun _ => Vec 2 Rat) tightF (V + 1) tightX0) ⟨0, by decide⟩ =
        (1 / 2 : Rat) * (chain (X := fun _ => Vec 2 Rat) tightF V tightX0) ⟨0, by decide⟩ + (1 + 2) := by
      rw [chain_succ]
      change (1 / 2 : Rat) * (chain (X := fun _ => Vec 2 Rat) tightF V tightX0) ⟨0, by decide⟩ + 1 +
             (chain (X := fun _ => Vec 2 Rat) tightF V tightX0) ⟨1, by decide⟩ = _
      rw [h1, Rat.add_assoc]
    have hx0_nn : (0 : Rat) ≤ (chain (X := fun _ => Vec 2 Rat) tightF (V + 1) tightX0) ⟨0, by decide⟩ := by
      rw [hx0_step]
      have ha : (0 : Rat) ≤ (1 / 2 : Rat) * (chain (X := fun _ => Vec 2 Rat) tightF V tightX0) ⟨0, by decide⟩ :=
        Rat.mul_nonneg (by decide +kernel) h0nn
      have hb : (0 : Rat) ≤ (1 + 2 : Rat) := by decide +kernel
      have hc : (0 : Rat) + 0 ≤
          (1 / 2 : Rat) * (chain (X := fun _ => Vec 2 Rat) tightF V tightX0) ⟨0, by decide⟩ + (1 + 2) :=
        OrdCRing.add_le_add (R := Rat) ha hb
      rw [Rat.add_zero] at hc
      exact hc
    have hy_step : chain (X := fun _ => Rat) tightG (V + 1) (tightP 0 tightX0) = 0 := by
      rw [chain_succ, hy]
      unfold tightG
      decide +kernel
    have hcert : (chain (X := fun _ => Vec 2 Rat) tightF (V + 1) tightX0) ⟨0, by decide⟩ =
        leakyCert (fun _ => (1 : Rat)) (fun _ => (2 : Rat)) (fun _ => (1 / 2 : Rat)) (V + 1) := by
      unfold leakyCert
      rw [certSum_succ, hx0_step, heq]
      rfl
    exact ⟨hx1, hx0_nn, hy_step, hcert⟩

/-- **T4 (`leaky_telescope_tight_witness`).** The leaky semiconjugacy telescope
bound is sharp: there exists a 2D-to-1D affine system with strictly positive
horizontal section defect `δ^∥ = 1 > 0`, strictly positive tangent-kernel
leakage `η^ker = 2 > 0`, and contracting factor `L = 1/2` achieving **exact
equality** `e_V = TC_leaky(V)` at every visit horizon `V : Nat`. -/
theorem leaky_telescope_tight_witness (V : Nat) :
    (∀ v, sectionDefect (R := Rat) (X := fun _ => Vec 2 Rat) (Y := fun _ => Rat)
            tightP tightPiPar tightF tightG v (chain (X := fun _ => Vec 2 Rat) tightF v tightX0) = (1 : Rat)) ∧
    (∀ v, kernelLeakage (R := Rat) (X := fun _ => Vec 2 Rat) (Y := fun _ => Rat)
            tightP tightPiPar tightF v (chain (X := fun _ => Vec 2 Rat) tightF v tightX0) = (2 : Rat)) ∧
    SemiMetric.dist (R := Rat)
      (tightP V (chain (X := fun _ => Vec 2 Rat) tightF V tightX0))
      (chain (X := fun _ => Rat) tightG V (tightP 0 tightX0)) =
      leakyCert (fun _ => (1 : Rat)) (fun _ => (2 : Rat)) (fun _ => (1 / 2 : Rat)) V := by
  refine ⟨?_, ?_, ?_⟩
  · intro v
    unfold sectionDefect SemiMetric.dist
    change (((1 / 2 : Rat) * (chain (X := fun _ => Vec 2 Rat) tightF v tightX0) ⟨0, by decide⟩ + 1 + 0) -
            ((1 / 2 : Rat) * (chain (X := fun _ => Vec 2 Rat) tightF v tightX0) ⟨0, by decide⟩)).abs = (1 : Rat)
    let a : Rat := (1 / 2 : Rat) * (chain (X := fun _ => Vec 2 Rat) tightF v tightX0) ⟨0, by decide⟩
    have hcalc : (a + 1 + 0) - a = (1 : Rat) := by
      rw [Rat.add_zero, rat_sub_eq_cring_sub]
      change CRing.sub (R := Rat) (CRing.add a 1) a = 1
      rw [CRing.add_comm a 1, CRing.add_sub_cancel]
    change ((a + 1 + 0) - a).abs = (1 : Rat)
    rw [hcalc]
    decide +kernel
  · intro v
    have h1 := (tight_chain_coords v).1
    unfold kernelLeakage SemiMetric.dist
    change (((1 / 2 : Rat) * (chain (X := fun _ => Vec 2 Rat) tightF v tightX0) ⟨0, by decide⟩ + 1 +
              (chain (X := fun _ => Vec 2 Rat) tightF v tightX0) ⟨1, by decide⟩) -
            ((1 / 2 : Rat) * (chain (X := fun _ => Vec 2 Rat) tightF v tightX0) ⟨0, by decide⟩ + 1 + 0)).abs = (2 : Rat)
    rw [h1]
    let b : Rat := (1 / 2 : Rat) * (chain (X := fun _ => Vec 2 Rat) tightF v tightX0) ⟨0, by decide⟩ + 1
    have hcalc : (b + 2) - (b + 0) = (2 : Rat) := by
      rw [Rat.add_zero, rat_sub_eq_cring_sub]
      change CRing.sub (R := Rat) (CRing.add b 2) b = 2
      rw [CRing.add_comm b 2, CRing.add_sub_cancel]
    change ((b + 2) - (b + 0)).abs = (2 : Rat)
    rw [hcalc]
    decide +kernel
  · rcases tight_chain_coords V with ⟨_, h0nn, hy, heq⟩
    change (tightP V (chain (X := fun _ => Vec 2 Rat) tightF V tightX0) -
            chain (X := fun _ => Rat) tightG V (tightP 0 tightX0)).abs = _
    rw [hy]
    change ((chain (X := fun _ => Vec 2 Rat) tightF V tightX0) ⟨0, by decide⟩ - 0).abs = _
    have hsub : (chain (X := fun _ => Vec 2 Rat) tightF V tightX0) ⟨0, by decide⟩ - 0 =
        (chain (X := fun _ => Vec 2 Rat) tightF V tightX0) ⟨0, by decide⟩ := by
      rw [rat_sub_eq_cring_sub]
      exact CRing.sub_zero (R := Rat) _
    rw [hsub, rat_abs_of_nonneg h0nn, heq]

/-- **T5 (`zero_leakage_reduces_to_section`).** When tangent-kernel leakage
vanishes (`η_v^ker = 0` for all `v < V`), the leaky transport certificate reduces
identically to the horizontal section-mismatch certificate `certSum dPar L V`. -/
theorem zero_leakage_reduces_to_section {R : Type u} [CRing R]
    (dPar etaKer L : Nat → R) (V : Nat) (hzero : ∀ v, v < V → etaKer v = CRing.zero) :
    leakyCert dPar etaKer L V = certSum dPar L V := by
  unfold leakyCert certSum
  apply finSum_congr
  intro v
  dsimp only
  rw [hzero v.val v.isLt, CRing.add_zero]

/-! ### Geometric Contraction & Expansion Bounds -/

theorem geom_sum_contraction_identity {R : Type u} [CRing R] (ρ : R) (V : Nat) :
    CRing.mul (CRing.sub CRing.one ρ) (certSum (fun _ => CRing.one) (fun _ => ρ) V) =
      CRing.sub CRing.one (CRing.pow ρ V) := by
  induction V with
  | zero =>
    rw [certSum_zero, CRing.mul_zero, CRing.pow_zero, CRing.sub_self]
  | succ V ih =>
    rw [certSum_succ, CRing.left_distrib, CRing.mul_one,
        ← CRing.mul_assoc, CRing.mul_comm (CRing.sub CRing.one ρ) ρ, CRing.mul_assoc, ih,
        CRing.mul_sub, CRing.mul_one, CRing.mul_pow_succ, CRing.add_comm]
    exact CRing.sub_add_sub CRing.one ρ (CRing.pow ρ (V + 1))

theorem geom_sum_expansion_identity {R : Type u} [CRing R] (κ : R) (V : Nat) :
    CRing.mul (CRing.sub κ CRing.one) (certSum (fun _ => CRing.one) (fun _ => κ) V) =
      CRing.sub (CRing.pow κ V) CRing.one := by
  induction V with
  | zero =>
    rw [certSum_zero, CRing.mul_zero, CRing.pow_zero, CRing.sub_self]
  | succ V ih =>
    rw [certSum_succ, CRing.left_distrib, CRing.mul_one,
        ← CRing.mul_assoc, CRing.mul_comm (CRing.sub κ CRing.one) κ, CRing.mul_assoc, ih,
        CRing.mul_sub, CRing.mul_one, CRing.mul_pow_succ]
    exact CRing.sub_add_sub (CRing.pow κ (V + 1)) κ CRing.one

theorem certSum_const_factor {R : Type u} [CRing R] (c : R) (L : Nat → R) (V : Nat) :
    certSum (fun _ => c) L V = CRing.mul c (certSum (fun _ => CRing.one) L V) := by
  unfold certSum
  rw [finSum_mul_left]
  apply finSum_congr
  intro v
  rw [CRing.one_mul]

/-- **T6 (`contraction_geometric_sum_bound`).** Under uniform contraction
`0 ≤ L_j ≤ ρ < 1` and bounded per-visit leaky defect `0 ≤ δ_v^∥ + η_v^ker ≤ dMax`:
`(1 - ρ) · TC_leaky(V) ≤ dMax · (1 - ρ^V) ≤ dMax` over any ordered commutative
ring `R` (and `TC_leaky(V) ≤ dMax · (1 - ρ^V) / (1 - ρ) ≤ dMax / (1 - ρ)` over
any ordered field `OrdField R`). -/
theorem contraction_geometric_sum_bound {R : Type u} [OrdCRing R]
    (dPar etaKer L : Nat → R) (ρ dMax : R) (V : Nat)
    (hρ_nn : OrdCRing.le CRing.zero ρ) (hρ_le : OrdCRing.le ρ CRing.one)
    (hL_nn : ∀ j, OrdCRing.le CRing.zero (L j)) (hL_le : ∀ j, OrdCRing.le (L j) ρ)
    (hd_nn : ∀ v, OrdCRing.le CRing.zero (CRing.add (dPar v) (etaKer v)))
    (hd_le : ∀ v, OrdCRing.le (CRing.add (dPar v) (etaKer v)) dMax)
    (hdMax_nn : OrdCRing.le CRing.zero dMax) :
    OrdCRing.le (CRing.mul (CRing.sub CRing.one ρ) (leakyCert dPar etaKer L V))
      (CRing.mul dMax (CRing.sub CRing.one (CRing.pow ρ V))) ∧
    OrdCRing.le (CRing.mul (CRing.sub CRing.one ρ) (leakyCert dPar etaKer L V)) dMax := by
  have h1 : OrdCRing.le (leakyCert dPar etaKer L V) (certSum (fun _ => dMax) (fun _ => ρ) V) :=
    certSum_le hd_nn hd_le hL_nn hL_le V
  have hgap : OrdCRing.le CRing.zero (CRing.sub CRing.one ρ) := OrdCRing.sub_nonneg_of_le hρ_le
  have h2 := OrdCRing.mul_le_mul_of_nonneg_left h1 hgap
  rw [certSum_const_factor, ← CRing.mul_assoc, CRing.mul_comm (CRing.sub CRing.one ρ) dMax,
      CRing.mul_assoc, geom_sum_contraction_identity] at h2
  have hpow_nn : OrdCRing.le CRing.zero (CRing.pow ρ V) := OrdCRing.pow_nonneg hρ_nn V
  have hsub_le_one : OrdCRing.le (CRing.sub CRing.one (CRing.pow ρ V)) CRing.one := by
    have hneg : OrdCRing.le (CRing.neg (CRing.pow ρ V)) CRing.zero := by
      have h := OrdCRing.add_le_add_right hpow_nn (CRing.neg (CRing.pow ρ V))
      rw [CRing.zero_add, CRing.add_neg] at h
      exact h
    have h := OrdCRing.add_le_add_left hneg CRing.one
    rw [CRing.add_zero] at h
    exact h
  have h3 : OrdCRing.le (CRing.mul dMax (CRing.sub CRing.one (CRing.pow ρ V))) dMax := by
    have h := OrdCRing.mul_le_mul_of_nonneg_left hsub_le_one hdMax_nn
    rw [CRing.mul_one] at h
    exact h
  exact ⟨h2, OrdCRing.le_trans h2 h3⟩

/-- Ordered-field uniform horizon-independent contraction bound `TC_leaky(V) ≤ dMax / (1 - ρ)`. -/
theorem contraction_geometric_sum_bound_field {R : Type u} [OrdField R]
    (dPar etaKer L : Nat → R) (ρ dMax : R) (V : Nat)
    (hρ_nn : OrdCRing.le CRing.zero ρ) (hρ_lt : OrdCRing.lt ρ CRing.one)
    (hL_nn : ∀ j, OrdCRing.le CRing.zero (L j)) (hL_le : ∀ j, OrdCRing.le (L j) ρ)
    (hd_nn : ∀ v, OrdCRing.le CRing.zero (CRing.add (dPar v) (etaKer v)))
    (hd_le : ∀ v, OrdCRing.le (CRing.add (dPar v) (etaKer v)) dMax)
    (hdMax_nn : OrdCRing.le CRing.zero dMax) :
    OrdCRing.le (leakyCert dPar etaKer L V)
      (CRing.mul (CRing.mul dMax (CRing.sub CRing.one (CRing.pow ρ V)))
                 (OrdField.inv (CRing.sub CRing.one ρ))) ∧
    OrdCRing.le (leakyCert dPar etaKer L V)
      (CRing.mul dMax (OrdField.inv (CRing.sub CRing.one ρ))) := by
  have hgap_pos : OrdCRing.lt CRing.zero (CRing.sub CRing.one ρ) := OrdCRing.sub_pos_of_lt hρ_lt
  have hring := contraction_geometric_sum_bound dPar etaKer L ρ dMax V hρ_nn
    (OrdCRing.lt_le hρ_lt) hL_nn hL_le hd_nn hd_le hdMax_nn
  exact ⟨OrdField.le_mul_inv_of_mul_le hgap_pos hring.1,
         OrdField.le_mul_inv_of_mul_le hgap_pos hring.2⟩

/-- **T7 (`expansion_amplification_bound`).** Under expansion factor `1 ≤ κ` with
`0 ≤ L_j ≤ κ` and `0 ≤ δ_v^∥ + η_v^ker ≤ dMax`:
`(κ - 1) · TC_leaky(V) ≤ dMax · (κ^V - 1)` (and over any `OrdField`,
`TC_leaky(V) ≤ dMax · (κ^V - 1) · (κ - 1)⁻¹`). -/
theorem expansion_amplification_bound {R : Type u} [OrdCRing R]
    (dPar etaKer L : Nat → R) (κ dMax : R) (V : Nat)
    (hκ_ge : OrdCRing.le CRing.one κ)
    (hL_nn : ∀ j, OrdCRing.le CRing.zero (L j)) (hL_le : ∀ j, OrdCRing.le (L j) κ)
    (hd_nn : ∀ v, OrdCRing.le CRing.zero (CRing.add (dPar v) (etaKer v)))
    (hd_le : ∀ v, OrdCRing.le (CRing.add (dPar v) (etaKer v)) dMax) :
    OrdCRing.le (CRing.mul (CRing.sub κ CRing.one) (leakyCert dPar etaKer L V))
      (CRing.mul dMax (CRing.sub (CRing.pow κ V) CRing.one)) := by
  have h1 : OrdCRing.le (leakyCert dPar etaKer L V) (certSum (fun _ => dMax) (fun _ => κ) V) :=
    certSum_le hd_nn hd_le hL_nn hL_le V
  have hgap : OrdCRing.le CRing.zero (CRing.sub κ CRing.one) := OrdCRing.sub_nonneg_of_le hκ_ge
  have h2 := OrdCRing.mul_le_mul_of_nonneg_left h1 hgap
  rw [certSum_const_factor, ← CRing.mul_assoc, CRing.mul_comm (CRing.sub κ CRing.one) dMax,
      CRing.mul_assoc, geom_sum_expansion_identity] at h2
  exact h2

theorem expansion_amplification_bound_field {R : Type u} [OrdField R]
    (dPar etaKer L : Nat → R) (κ dMax : R) (V : Nat)
    (hκ_gt : OrdCRing.lt CRing.one κ)
    (hL_nn : ∀ j, OrdCRing.le CRing.zero (L j)) (hL_le : ∀ j, OrdCRing.le (L j) κ)
    (hd_nn : ∀ v, OrdCRing.le CRing.zero (CRing.add (dPar v) (etaKer v)))
    (hd_le : ∀ v, OrdCRing.le (CRing.add (dPar v) (etaKer v)) dMax) :
    OrdCRing.le (leakyCert dPar etaKer L V)
      (CRing.mul (CRing.mul dMax (CRing.sub (CRing.pow κ V) CRing.one))
                 (OrdField.inv (CRing.sub κ CRing.one))) :=
  OrdField.le_mul_inv_of_mul_le (OrdCRing.sub_pos_of_lt hκ_gt)
    (expansion_amplification_bound dPar etaKer L κ dMax V (OrdCRing.lt_le hκ_gt) hL_nn hL_le hd_nn hd_le)

/-! ## Pillar 2: Successive Open-Chart Changes & Closed Holonomy Invariants -/

/-- Invertible chart isomorphism `g : X ≃ X'` at a single visit. -/
structure ChartIso (X : Type u) (X' : Type v) where
  toFun : X → X'
  invFun : X' → X
  left_inv : ∀ x, invFun (toFun x) = x
  right_inv : ∀ y, toFun (invFun y) = y

/-- Transported transition `F'_v = g_{v+1} ∘ F_v ∘ g_v⁻¹`. -/
def transportMap {X X' : Nat → Type v} (g : ∀ v, ChartIso (X v) (X' v))
    (F : ∀ v, X v → X (v + 1)) (v : Nat) (x' : X' v) : X' (v + 1) :=
  (g (v + 1)).toFun (F v ((g v).invFun x'))

/-- Covariantly transported horizontal projector `Π'_v^∥ = g_v ∘ Π_v^∥ ∘ g_v⁻¹`. -/
def transportSplit {X X' : Nat → Type v} (g : ∀ v, ChartIso (X v) (X' v))
    (piPar : ∀ v, X v → X v) (v : Nat) (x' : X' v) : X' v :=
  (g v).toFun (piPar v ((g v).invFun x'))

/-- Exact gauge-covariant observer `P'_v = P_v ∘ g_v⁻¹`. -/
def covariantObs {X X' Y : Nat → Type v} (g : ∀ v, ChartIso (X v) (X' v))
    (P : ∀ v, X v → Y v) (v : Nat) (x' : X' v) : Y v :=
  P v ((g v).invFun x')

theorem chain_transportMap {X X' : Nat → Type v} (g : ∀ v, ChartIso (X v) (X' v))
    (F : ∀ v, X v → X (v + 1)) (x0 : X 0) :
    ∀ V, chain (transportMap g F) V ((g 0).toFun x0) = (g V).toFun (chain F V x0)
  | 0 => rfl
  | V + 1 => by
    rw [chain_succ, chain_succ, chain_transportMap g F x0 V]
    unfold transportMap
    rw [(g V).left_inv]

/-- **T8 (`covariant_chart_defect_invariance`).** Under exact gauge-covariant
observer transport `P'_v = P_v ∘ g_v⁻¹` (`γ_v = 0`), total defect, horizontal
section mismatch, and tangent-kernel leakage are **identically invariant**
across arbitrary invertible chart changes (zero condition-number factor). -/
theorem covariant_chart_defect_invariance {R : Type u} [OrdCRing R]
    {X X' Y : Nat → Type v} [∀ v, SemiMetric (Y v) R]
    (g : ∀ v, ChartIso (X v) (X' v))
    (P : ∀ v, X v → Y v) (piPar : ∀ v, X v → X v)
    (F : ∀ v, X v → X (v + 1)) (G : ∀ v, Y v → Y (v + 1))
    (v : Nat) (x : X v) :
    totalDefect (R := R) (covariantObs g P) (transportMap g F) G v ((g v).toFun x) =
      totalDefect (R := R) P F G v x ∧
    sectionDefect (R := R) (covariantObs g P) (transportSplit g piPar) (transportMap g F) G v ((g v).toFun x) =
      sectionDefect (R := R) P piPar F G v x ∧
    kernelLeakage (R := R) (covariantObs g P) (transportSplit g piPar) (transportMap g F) v ((g v).toFun x) =
      kernelLeakage (R := R) P piPar F v x := by
  refine ⟨?_, ?_, ?_⟩
  · unfold totalDefect covariantObs transportMap
    rw [(g v).left_inv, (g (v + 1)).left_inv]
  · unfold sectionDefect covariantObs transportSplit transportMap
    rw [(g v).left_inv, (g v).left_inv, (g (v + 1)).left_inv]
  · unfold kernelLeakage covariantObs transportSplit transportMap
    rw [(g v).left_inv, (g v).left_inv, (g (v + 1)).left_inv, (g (v + 1)).left_inv]

/-- **T9 (`single_step_chart_change_defect_bound`).** Under imperfect observer
re-anchoring `dist(P'_v(g_v x), P_v(x)) ≤ γ_v` and `L_v`-Lipschitz `G_v`:
`dist(P'_{v+1}(F'_v(g_v x)), G_v(P'_v(g_v x))) ≤ δ_v^∥(x) + η_v^ker(x) + γ_{v+1} + L_v γ_v`. -/
theorem single_step_chart_change_defect_bound {R : Type u} [OrdCRing R]
    {X X' Y : Nat → Type v} [∀ v, SemiMetric (Y v) R]
    (g : ∀ v, ChartIso (X v) (X' v))
    (P : ∀ v, X v → Y v) (P' : ∀ v, X' v → Y v)
    (piPar : ∀ v, X v → X v)
    (F : ∀ v, X v → X (v + 1)) (G : ∀ v, Y v → Y (v + 1))
    (L γ : Nat → R) (v : Nat) (x : X v)
    (hL_nn : OrdCRing.le CRing.zero (L v))
    (hLip : ∀ y1 y2, OrdCRing.le (SemiMetric.dist (R := R) (G v y1) (G v y2))
      (CRing.mul (L v) (SemiMetric.dist (R := R) y1 y2)))
    (hγ_v : OrdCRing.le (SemiMetric.dist (R := R) (P' v ((g v).toFun x)) (P v x)) (γ v))
    (hγ_next : OrdCRing.le (SemiMetric.dist (R := R) (P' (v + 1) ((g (v + 1)).toFun (F v x))) (P (v + 1) (F v x))) (γ (v + 1))) :
    OrdCRing.le
      (totalDefect (R := R) P' (transportMap g F) G v ((g v).toFun x))
      (CRing.add
        (CRing.add (sectionDefect (R := R) P piPar F G v x) (kernelLeakage (R := R) P piPar F v x))
        (CRing.add (γ (v + 1)) (CRing.mul (L v) (γ v)))) := by
  unfold totalDefect transportMap
  rw [(g v).left_inv]
  have h1 := SemiMetric.dist_triangle (R := R)
    (P' (v + 1) ((g (v + 1)).toFun (F v x)))
    (P (v + 1) (F v x))
    (G v (P' v ((g v).toFun x)))
  have h2 := SemiMetric.dist_triangle (R := R)
    (P (v + 1) (F v x))
    (G v (P v x))
    (G v (P' v ((g v).toFun x)))
  have h3 : OrdCRing.le (SemiMetric.dist (R := R) (G v (P v x)) (G v (P' v ((g v).toFun x))))
      (CRing.mul (L v) (γ v)) := by
    have hlip := hLip (P v x) (P' v ((g v).toFun x))
    rw [SemiMetric.dist_symm (R := R) (P v x)] at hlip
    exact OrdCRing.le_trans hlip (OrdCRing.mul_le_mul_of_nonneg_left hγ_v hL_nn)
  have hdef := defect_decomp_bound (R := R) P piPar F G v x
  have h2' : OrdCRing.le
      (SemiMetric.dist (R := R) (P (v + 1) (F v x)) (G v (P' v ((g v).toFun x))))
      (CRing.add (CRing.add (sectionDefect (R := R) P piPar F G v x) (kernelLeakage (R := R) P piPar F v x))
                 (CRing.mul (L v) (γ v))) :=
    OrdCRing.le_trans h2 (OrdCRing.add_le_add hdef h3)
  have hall := OrdCRing.le_trans h1 (OrdCRing.add_le_add hγ_next h2')
  let A : R := CRing.add (sectionDefect (R := R) P piPar F G v x) (kernelLeakage (R := R) P piPar F v x)
  have hrearr :
      CRing.add (γ (v + 1)) (CRing.add A (CRing.mul (L v) (γ v))) =
      CRing.add A (CRing.add (γ (v + 1)) (CRing.mul (L v) (γ v))) := by
    calc CRing.add (γ (v + 1)) (CRing.add A (CRing.mul (L v) (γ v)))
        = CRing.add (CRing.add (γ (v + 1)) A) (CRing.mul (L v) (γ v)) := (CRing.add_assoc _ _ _).symm
      _ = CRing.add (CRing.add A (γ (v + 1))) (CRing.mul (L v) (γ v)) := by rw [CRing.add_comm (γ (v + 1)) A]
      _ = CRing.add A (CRing.add (γ (v + 1)) (CRing.mul (L v) (γ v))) := CRing.add_assoc _ _ _
  change OrdCRing.le _ (CRing.add A (CRing.add (γ (v + 1)) (CRing.mul (L v) (γ v))))
  rw [← hrearr]
  exact hall

/-- **T10 (`successive_chart_change_telescope_bound`).** Explicit multi-visit
error bound across successive open-chart changes `g_0, …, g_V` with imperfect
observer transport drift `γ_v`:
`e'_V ≤ ∑_{v=0}^{V-1} (δ_v^∥ + η_v^ker + γ_{v+1} + L_v γ_v) ∏_{j=v+1}^{V-1} L_j`. -/
theorem successive_chart_change_telescope_bound {R : Type u} [OrdCRing R]
    {X X' Y : Nat → Type v} [∀ v, SemiMetric (Y v) R]
    (g : ∀ v, ChartIso (X v) (X' v))
    (P : ∀ v, X v → Y v) (P' : ∀ v, X' v → Y v)
    (piPar : ∀ v, X v → X v)
    (F : ∀ v, X v → X (v + 1)) (G : ∀ v, Y v → Y (v + 1))
    (dPar etaKer L γ : Nat → R) (x0 : X 0)
    (hL_nn : ∀ v, OrdCRing.le CRing.zero (L v))
    (hLip : ∀ v y1 y2, OrdCRing.le (SemiMetric.dist (R := R) (G v y1) (G v y2))
      (CRing.mul (L v) (SemiMetric.dist (R := R) y1 y2)))
    (hdPar : ∀ v, OrdCRing.le (sectionDefect (R := R) P piPar F G v (chain F v x0)) (dPar v))
    (heta : ∀ v, OrdCRing.le (kernelLeakage (R := R) P piPar F v (chain F v x0)) (etaKer v))
    (hγ : ∀ v, OrdCRing.le (SemiMetric.dist (R := R) (P' v ((g v).toFun (chain F v x0))) (P v (chain F v x0))) (γ v))
    (V : Nat) :
    OrdCRing.le
      (SemiMetric.dist (R := R)
        (P' V (chain (transportMap g F) V ((g 0).toFun x0)))
        (chain G V (P' 0 ((g 0).toFun x0))))
      (certSum (fun v => CRing.add (CRing.add (dPar v) (etaKer v))
                                   (CRing.add (γ (v + 1)) (CRing.mul (L v) (γ v)))) L V) := by
  induction V with
  | zero =>
    rw [chain_zero, chain_zero, SemiMetric.dist_self (R := R), certSum_zero]
    exact OrdCRing.le_refl CRing.zero
  | succ V ih =>
    rw [certSum_succ, chain_succ, chain_succ]
    have htri := SemiMetric.dist_triangle (R := R)
      (P' (V + 1) (transportMap g F V (chain (transportMap g F) V ((g 0).toFun x0))))
      (G V (P' V (chain (transportMap g F) V ((g 0).toFun x0))))
      (G V (chain G V (P' 0 ((g 0).toFun x0))))
    have hstep_raw := single_step_chart_change_defect_bound (R := R) g P P' piPar F G L γ V (chain F V x0)
      (hL_nn V) (hLip V) (hγ V) (by rw [← chain_succ F V x0]; exact hγ (V + 1))
    rw [← chain_transportMap g F x0 V] at hstep_raw
    have hstep : OrdCRing.le
        (SemiMetric.dist (R := R)
          (P' (V + 1) (transportMap g F V (chain (transportMap g F) V ((g 0).toFun x0))))
          (G V (P' V (chain (transportMap g F) V ((g 0).toFun x0)))))
        (CRing.add (CRing.add (dPar V) (etaKer V)) (CRing.add (γ (V + 1)) (CRing.mul (L V) (γ V)))) :=
      OrdCRing.le_trans hstep_raw
        (OrdCRing.add_le_add (OrdCRing.add_le_add (hdPar V) (heta V)) (OrdCRing.le_refl _))
    have hprop := OrdCRing.le_trans
      (hLip V (P' V (chain (transportMap g F) V ((g 0).toFun x0))) (chain G V (P' 0 ((g 0).toFun x0))))
      (OrdCRing.mul_le_mul_of_nonneg_left ih (hL_nn V))
    have hsum := OrdCRing.add_le_add hstep hprop
    rw [CRing.add_comm (CRing.add (CRing.add (dPar V) (etaKer V)) _)] at hsum
    exact OrdCRing.le_trans htri hsum

theorem chain_lipschitz {R : Type u} [OrdCRing R] {Y : Nat → Type v}
    [∀ v, SemiMetric (Y v) R]
    (G : ∀ v, Y v → Y (v + 1)) (L : Nat → R)
    (hL_nn : ∀ v, OrdCRing.le CRing.zero (L v))
    (hLip : ∀ v y1 y2, OrdCRing.le (SemiMetric.dist (R := R) (G v y1) (G v y2))
      (CRing.mul (L v) (SemiMetric.dist (R := R) y1 y2)))
    (y1 y2 : Y 0) :
    ∀ V, OrdCRing.le (SemiMetric.dist (R := R) (chain G V y1) (chain G V y2))
      (CRing.mul (suffixProd L 0 V) (SemiMetric.dist (R := R) y1 y2))
  | 0 => by
    rw [chain_zero, chain_zero]
    change OrdCRing.le (SemiMetric.dist (R := R) y1 y2)
      (CRing.mul CRing.one (SemiMetric.dist (R := R) y1 y2))
    rw [CRing.one_mul]
    exact OrdCRing.le_refl _
  | V + 1 => by
    rw [chain_succ, chain_succ, suffixProd_succ_of_le L (Nat.zero_le V)]
    have h1 := hLip V (chain G V y1) (chain G V y2)
    have h2 := OrdCRing.mul_le_mul_of_nonneg_left (chain_lipschitz G L hL_nn hLip y1 y2 V) (hL_nn V)
    have h3 := OrdCRing.le_trans h1 h2
    rw [← CRing.mul_assoc, CRing.mul_comm (L V) (suffixProd L 0 V)] at h3
    exact h3

/-- **T11 (`successive_chart_change_endpoint_bound`).** Sharp endpoint-separated
bound proving interior observer drifts `γ_1, …, γ_{V-1}` cancel identically along
exact dynamical transport `F'_v = g_{v+1} F_v g_v⁻¹`:
1. Against original semantic rollout `y_V = chain G V (P_0 x_0)`:
   `dist(P'_V(x'_V), y_V) ≤ γ_V + TC_leaky(V)`.
2. Against transported semantic rollout `y'_V = chain G V (P'_0(g_0 x_0))`:
   `dist(P'_V(x'_V), y'_V) ≤ γ_V + (∏_{j=0}^{V-1} L_j) γ_0 + TC_leaky(V)`. -/
theorem successive_chart_change_endpoint_bound {R : Type u} [OrdCRing R]
    {X X' Y : Nat → Type v} [∀ v, SemiMetric (Y v) R]
    (g : ∀ v, ChartIso (X v) (X' v))
    (P : ∀ v, X v → Y v) (P' : ∀ v, X' v → Y v)
    (piPar : ∀ v, X v → X v)
    (F : ∀ v, X v → X (v + 1)) (G : ∀ v, Y v → Y (v + 1))
    (dPar etaKer L γ : Nat → R) (x0 : X 0)
    (hL_nn : ∀ v, OrdCRing.le CRing.zero (L v))
    (hLip : ∀ v y1 y2, OrdCRing.le (SemiMetric.dist (R := R) (G v y1) (G v y2))
      (CRing.mul (L v) (SemiMetric.dist (R := R) y1 y2)))
    (hdPar : ∀ v, OrdCRing.le (sectionDefect (R := R) P piPar F G v (chain F v x0)) (dPar v))
    (heta : ∀ v, OrdCRing.le (kernelLeakage (R := R) P piPar F v (chain F v x0)) (etaKer v))
    (hγ0 : OrdCRing.le (SemiMetric.dist (R := R) (P' 0 ((g 0).toFun x0)) (P 0 x0)) (γ 0))
    (hγV : ∀ V, OrdCRing.le (SemiMetric.dist (R := R) (P' V ((g V).toFun (chain F V x0))) (P V (chain F V x0))) (γ V))
    (V : Nat) :
    OrdCRing.le
      (SemiMetric.dist (R := R) (P' V (chain (transportMap g F) V ((g 0).toFun x0))) (chain G V (P 0 x0)))
      (CRing.add (γ V) (leakyCert dPar etaKer L V)) ∧
    OrdCRing.le
      (SemiMetric.dist (R := R) (P' V (chain (transportMap g F) V ((g 0).toFun x0))) (chain G V (P' 0 ((g 0).toFun x0))))
      (CRing.add (CRing.add (γ V) (CRing.mul (suffixProd L 0 V) (γ 0))) (leakyCert dPar etaKer L V)) := by
  have htel := leaky_semiconjugacy_telescope (R := R) P piPar F G dPar etaKer L x0 hL_nn hLip hdPar heta V
  have hbase : OrdCRing.le
      (SemiMetric.dist (R := R) (P' V (chain (transportMap g F) V ((g 0).toFun x0))) (chain G V (P 0 x0)))
      (CRing.add (γ V) (leakyCert dPar etaKer L V)) := by
    rw [chain_transportMap g F x0 V]
    exact OrdCRing.le_trans
      (SemiMetric.dist_triangle (R := R) (P' V ((g V).toFun (chain F V x0))) (P V (chain F V x0)) (chain G V (P 0 x0)))
      (OrdCRing.add_le_add (hγV V) htel)
  refine ⟨hbase, ?_⟩
  have htri := SemiMetric.dist_triangle (R := R)
    (P' V (chain (transportMap g F) V ((g 0).toFun x0)))
    (chain G V (P 0 x0))
    (chain G V (P' 0 ((g 0).toFun x0)))
  have hdrift : OrdCRing.le
      (SemiMetric.dist (R := R) (chain G V (P 0 x0)) (chain G V (P' 0 ((g 0).toFun x0))))
      (CRing.mul (suffixProd L 0 V) (γ 0)) := by
    have hcl := chain_lipschitz (R := R) G L hL_nn hLip (P 0 x0) (P' 0 ((g 0).toFun x0)) V
    rw [SemiMetric.dist_symm (R := R) (P 0 x0)] at hcl
    exact OrdCRing.le_trans hcl
      (OrdCRing.mul_le_mul_of_nonneg_left hγ0 (suffixProd_nonneg hL_nn 0 V))
  have hall := OrdCRing.le_trans htri (OrdCRing.add_le_add hbase hdrift)
  have hrearr :
      CRing.add (CRing.add (γ V) (leakyCert dPar etaKer L V)) (CRing.mul (suffixProd L 0 V) (γ 0)) =
      CRing.add (CRing.add (γ V) (CRing.mul (suffixProd L 0 V) (γ 0))) (leakyCert dPar etaKer L V) := by
    rw [CRing.add_assoc, CRing.add_comm (leakyCert dPar etaKer L V), ← CRing.add_assoc]
  rw [hrearr] at hall
  exact hall

/-! ### Matrix Visit Holonomy: Closed Invariance & Open Mismatch Identity -/

/-- Ordered visit-transport product `H_V = Φ_{V-1} ⋯ Φ_0`. -/
def holonomy {n : Nat} {R : Type u} [CRing R] : Nat → (Nat → Mat n R) → Mat n R
  | 0, _ => Mat.one
  | V + 1, Φ => Mat.mul (Φ V) (holonomy V Φ)

/-- Two-sided visit gauge transport `Φ'_v = g_{v+1} Φ_v g_v⁻¹`. -/
def gaugeTransport {n : Nat} {R : Type u} [CRing R]
    (g : Nat → GLMat n R) (Φ : Nat → Mat n R) (v : Nat) : Mat n R :=
  Mat.mul (Mat.mul (g (v + 1)).val (Φ v)) (g v).inv

theorem holonomy_gauge_telescope {n : Nat} {R : Type u} [CRing R]
    (V : Nat) (g : Nat → GLMat n R) (Φ : Nat → Mat n R) :
    holonomy V (gaugeTransport g Φ) = Mat.mul (Mat.mul (g V).val (holonomy V Φ)) (g 0).inv := by
  induction V with
  | zero =>
    simp only [holonomy]
    rw [Mat.mul_one, (g 0).mul_inv]
  | succ V ih =>
    change Mat.mul (gaugeTransport g Φ V) (holonomy V (gaugeTransport g Φ)) = _
    rw [ih]
    unfold gaugeTransport
    simp only [Mat.mul_assoc]
    rw [← Mat.mul_assoc (g V).inv (g V).val (Mat.mul (holonomy V Φ) (g 0).inv),
        (g V).inv_mul, Mat.one_mul, ← Mat.mul_assoc (Φ V) (holonomy V Φ) (g 0).inv]
    rfl

/-- **T12 (`closed_holonomy_trace_power_invariance`).** Whenever the visit gauge
closes (`g V = g 0`), all trace powers of the cycle holonomy are identically
invariant over any commutative ring `R`: `tr(H'^m) = tr(H^m)` for all `m`. -/
theorem closed_holonomy_trace_power_invariance {n : Nat} {R : Type u} [CRing R]
    (V m : Nat) (g : Nat → GLMat n R) (hclosed : g V = g 0) (Φ : Nat → Mat n R) :
    Mat.trace (Mat.pow (holonomy V (gaugeTransport g Φ)) m) =
      Mat.trace (Mat.pow (holonomy V Φ) m) := by
  rw [holonomy_gauge_telescope, hclosed]
  change Mat.trace (Mat.pow (GLMat.conj (g 0) (holonomy V Φ)) m) = _
  rw [GLMat.conj_pow, GLMat.trace_conj]

/-- **T13 (`open_holonomy_trace_mismatch_identity`).** Exact algebraic trace
mismatch identity for open-chain chart changes over ANY commutative ring `R`:
1. In the base chart (`h_base = g_0⁻¹ g_V`):
   `tr(H') - tr(H) = tr((g_0⁻¹ g_V - I) H)`.
2. In the `g_0`-transported chart (`h = g_V g_0⁻¹`, `H_0 = g_0 H g_0⁻¹`):
   `tr(H') - tr(H) = tr((g_V g_0⁻¹ - I) (g_0 H g_0⁻¹))`.
3. When anchored at `g_0 = I` (`h = g_V g_0⁻¹`):
   `tr(H') - tr(H) = tr((h - I) H)`. -/
theorem open_holonomy_trace_mismatch_identity {n : Nat} {R : Type u} [CRing R]
    (V : Nat) (g : Nat → GLMat n R) (Φ : Nat → Mat n R) :
    let H := holonomy V Φ
    let H' := holonomy V (gaugeTransport g Φ)
    let hBase := Mat.mul (g 0).inv (g V).val
    let hEnd := Mat.mul (g V).val (g 0).inv
    CRing.sub (Mat.trace H') (Mat.trace H) = Mat.trace (Mat.mul (Mat.sub hBase Mat.one) H) ∧
    CRing.sub (Mat.trace H') (Mat.trace H) = Mat.trace (Mat.mul (Mat.sub hEnd Mat.one) (GLMat.conj (g 0) H)) ∧
    (g 0 = GLMat.id → CRing.sub (Mat.trace H') (Mat.trace H) = Mat.trace (Mat.mul (Mat.sub hEnd Mat.one) H)) := by
  intro H H' hBase hEnd
  have htel : H' = Mat.mul (Mat.mul (g V).val H) (g 0).inv := holonomy_gauge_telescope V g Φ
  have h1 : CRing.sub (Mat.trace H') (Mat.trace H) =
      Mat.trace (Mat.mul (Mat.sub hBase Mat.one) H) := by
    rw [Mat.sub_mul, Mat.one_mul, Mat.trace_sub]
    have htr : Mat.trace H' = Mat.trace (Mat.mul hBase H) := by
      rw [htel, Mat.trace_mul_comm, ← Mat.mul_assoc]
    rw [htr]
  have h2 : CRing.sub (Mat.trace H') (Mat.trace H) =
      Mat.trace (Mat.mul (Mat.sub hEnd Mat.one) (GLMat.conj (g 0) H)) := by
    rw [Mat.sub_mul, Mat.one_mul, Mat.trace_sub, GLMat.trace_conj]
    have hmul : Mat.mul hEnd (GLMat.conj (g 0) H) = H' := by
      unfold hEnd GLMat.conj
      rw [htel]
      calc Mat.mul (Mat.mul (g V).val (g 0).inv) (Mat.mul (Mat.mul (g 0).val H) (g 0).inv)
          = Mat.mul (Mat.mul (Mat.mul (g V).val (g 0).inv) (Mat.mul (g 0).val H)) (g 0).inv :=
              (Mat.mul_assoc _ _ _).symm
        _ = Mat.mul (Mat.mul (g V).val (Mat.mul (g 0).inv (Mat.mul (g 0).val H))) (g 0).inv := by
              rw [Mat.mul_assoc (g V).val (g 0).inv]
        _ = Mat.mul (Mat.mul (g V).val (Mat.mul (Mat.mul (g 0).inv (g 0).val) H)) (g 0).inv := by
              rw [← Mat.mul_assoc (g 0).inv (g 0).val H]
        _ = Mat.mul (Mat.mul (g V).val H) (g 0).inv := by
              rw [(g 0).inv_mul, Mat.one_mul]
    rw [hmul]
  refine ⟨h1, h2, ?_⟩
  intro hg0
  rw [h2, hg0]
  have hconj_id : GLMat.conj (GLMat.id : GLMat n R) H = H := by
    unfold GLMat.conj GLMat.id
    rw [Mat.one_mul, Mat.mul_one]
  rw [hconj_id]

/-! ### Orthogonal Open-Chart Mismatch Integer Counterexamples -/

private def det2 {R : Type u} [CRing R] (A : Mat 2 R) : R :=
  CRing.sub (CRing.mul (A ⟨0, by decide⟩ ⟨0, by decide⟩) (A ⟨1, by decide⟩ ⟨1, by decide⟩))
            (CRing.mul (A ⟨0, by decide⟩ ⟨1, by decide⟩) (A ⟨1, by decide⟩ ⟨0, by decide⟩))

private def rot90Int : OrthMat 2 Int where
  val i j :=
    if i.val = 0 ∧ j.val = 1 then (-1 : Int)
    else if i.val = 1 ∧ j.val = 0 then (1 : Int)
    else 0
  transpose_mul := by apply Mat.ext; decide
  mul_transpose := by apply Mat.ext; decide

private def swapReflInt : OrthMat 2 Int where
  val i j :=
    if i.val = 0 ∧ j.val = 1 then (1 : Int)
    else if i.val = 1 ∧ j.val = 0 then (1 : Int)
    else 0
  transpose_mul := by apply Mat.ext; decide
  mul_transpose := by apply Mat.ext; decide

private def diag23Int : Mat 2 Int :=
  fun i j =>
    if i.val = 0 ∧ j.val = 0 then (2 : Int)
    else if i.val = 1 ∧ j.val = 1 then (3 : Int)
    else 0

private def openGaugeRot : Nat → GLMat 2 Int
  | 0 => GLMat.id
  | _ => rot90Int.toGL

private def openGaugeRefl : Nat → GLMat 2 Int
  | 0 => GLMat.id
  | _ => swapReflInt.toGL

/-- **T14 (`open_chart_mismatch_nonzero_witness`).** Exact integer `2 × 2`
counterexamples where the open-chart end-mismatch `h = g_1 g_0⁻¹ ∈ O(2, ℤ)` is
strictly orthogonal (`hᵀ h = I₂`) with either `det(h) = +1` (rotation `R(π/2)`)
or `det(h) = -1` (reflection swap), yet `tr(H') = 0 ≠ 5 = tr(H)`. -/
theorem open_chart_mismatch_nonzero_witness :
    det2 rot90Int.val = 1 ∧
    det2 swapReflInt.val = -1 ∧
    Mat.trace (holonomy 1 (gaugeTransport openGaugeRot (fun _ => diag23Int))) ≠
      Mat.trace (holonomy 1 (fun _ => diag23Int)) ∧
    Mat.trace (holonomy 1 (gaugeTransport openGaugeRefl (fun _ => diag23Int))) ≠
      Mat.trace (holonomy 1 (fun _ => diag23Int)) := by
  refine ⟨by decide, by decide, ?_, ?_⟩
  · have hL : Mat.trace (holonomy 1 (gaugeTransport openGaugeRot (fun _ => diag23Int))) = 0 := by decide
    have hR : Mat.trace (holonomy 1 (fun _ => diag23Int)) = 5 := by decide
    rw [hL, hR]; decide
  · have hL : Mat.trace (holonomy 1 (gaugeTransport openGaugeRefl (fun _ => diag23Int))) = 0 := by decide
    have hR : Mat.trace (holonomy 1 (fun _ => diag23Int)) = 5 := by decide
    rw [hL, hR]; decide

/-! ## Pillar 3: Wrong-Basin Indistinguishability (`WBI`) Impossibility Theorem -/

/-- Euclidean affine isometry action `x ↦ Q x + b` with `Q ∈ O(d, R)`. -/
def affIso {d : Nat} {R : Type u} [CRing R] (Q : OrthMat d R) (b : Vec d R) (x : Vec d R) : Vec d R :=
  vecAdd (mv Q.val x) b

/-- Inverse affine isometry `y ↦ Qᵀ (y - b)`. -/
def affIsoInv {d : Nat} {R : Type u} [CRing R] (Q : OrthMat d R) (b : Vec d R) (y : Vec d R) : Vec d R :=
  mv (Mat.transpose Q.val) (vecSub y b)

theorem affIso_left_inv {d : Nat} {R : Type u} [CRing R]
    (Q : OrthMat d R) (b x : Vec d R) : affIsoInv Q b (affIso Q b x) = x := by
  unfold affIsoInv affIso
  rw [vecAdd_sub_cancel, Q.mv_transpose_mv]

theorem affIso_right_inv {d : Nat} {R : Type u} [CRing R]
    (Q : OrthMat d R) (b y : Vec d R) : affIso Q b (affIsoInv Q b y) = y := by
  unfold affIsoInv affIso
  rw [Q.mv_mv_transpose, vecSub_add_cancel]

/-- Trajectory mean `x̄ = (1 / (V + 1)) ∑_t X_t` over an ordered field `R`. -/
def trajMean {V d : Nat} {R : Type u} [OrdField R] (X : Fin (V + 1) → Vec d R) : Vec d R :=
  vecSMul (OrdField.inv (CRing.natMul (V + 1) CRing.one))
    (fun i => finSum (fun t : Fin (V + 1) => X t i))

/-- Centered trajectory states `x̃_u = X_u - x̄`. -/
def trajCenter {V d : Nat} {R : Type u} [OrdField R] (X : Fin (V + 1) → Vec d R)
    (u : Fin (V + 1)) : Vec d R :=
  vecSub (X u) (trajMean X)

/-- Trajectory step displacements `Δ_u = X_{u+1} - X_u`. -/
def trajDelta {V d : Nat} {R : Type u} [CRing R] (X : Fin (V + 1) → Vec d R)
    (u : Fin V) : Vec d R :=
  vecSub (X u.succ) (X u.castSucc)

/-- Centered state Gram matrix `G^state_{u,v} = ⟨x_u - x̄, x_v - x̄⟩`. -/
def gramState {V d : Nat} {R : Type u} [OrdField R] (X : Fin (V + 1) → Vec d R) :
    Mat (V + 1) R :=
  fun u v => dot (trajCenter X u) (trajCenter X v)

/-- Uncentered state Gram matrix `G^raw_{u,v} = ⟨x_u, x_v⟩`. -/
def gramRaw {V d : Nat} {R : Type u} [CRing R] (X : Fin (V + 1) → Vec d R) :
    Mat (V + 1) R :=
  fun u v => dot (X u) (X v)

/-- Step-delta Gram matrix `G^delta_{u,v} = ⟨Δ_u, Δ_v⟩`. -/
def gramDelta {V d : Nat} {R : Type u} [CRing R] (X : Fin (V + 1) → Vec d R) :
    Mat V R :=
  fun u v => dot (trajDelta X u) (trajDelta X v)

/-- Cross state–delta Gram matrix `G^sd_{u,v} = ⟨x_u - x̄, Δ_v⟩`. -/
def gramStateDelta {V d : Nat} {R : Type u} [OrdField R] (X : Fin (V + 1) → Vec d R) :
    RectMat (V + 1) V R :=
  fun u v => dot (trajCenter X u) (trajDelta X v)

private theorem trajMean_affIso {V d : Nat} {R : Type u} [OrdField R]
    (Q : OrthMat d R) (b : Vec d R) (X : Fin (V + 1) → Vec d R) :
    trajMean (fun t => affIso Q b (X t)) = affIso Q b (trajMean X) := by
  have hN_pos : OrdCRing.lt CRing.zero (CRing.natMul (V + 1) (CRing.one : R)) :=
    OrdCRing.natCast_pos V
  have hN_ne : CRing.natMul (V + 1) (CRing.one : R) ≠ CRing.zero :=
    fun h => OrdCRing.lt_ne hN_pos h.symm
  funext i
  unfold trajMean affIso vecSMul vecAdd mv rectMul
  dsimp only
  have hsum_split :
      finSum (fun t : Fin (V + 1) => CRing.add (finSum (fun j => CRing.mul (Q.val i j) (X t j))) (b i)) =
      CRing.add (finSum (fun t : Fin (V + 1) => finSum (fun j => CRing.mul (Q.val i j) (X t j))))
                (finSum (fun _ : Fin (V + 1) => b i)) :=
    finSum_add _ _
  rw [hsum_split, finSum_const, finSum_comm, CRing.left_distrib]
  have hterm1 :
      CRing.mul (OrdField.inv (CRing.natMul (V + 1) CRing.one))
        (finSum (fun j : Fin d => finSum (fun t : Fin (V + 1) => CRing.mul (Q.val i j) (X t j)))) =
      finSum (fun j : Fin d => CRing.mul (Q.val i j)
        (CRing.mul (OrdField.inv (CRing.natMul (V + 1) CRing.one))
          (finSum (fun t : Fin (V + 1) => X t j)))) := by
    rw [finSum_mul_left]
    apply finSum_congr
    intro j
    rw [← finSum_mul_left (Q.val i j), ← CRing.mul_assoc,
        CRing.mul_comm (OrdField.inv _) (Q.val i j), CRing.mul_assoc]
  have hterm2 :
      CRing.mul (OrdField.inv (CRing.natMul (V + 1) CRing.one)) (CRing.natMul (V + 1) (b i)) = b i := by
    have hnat : CRing.natMul (V + 1) (b i) = CRing.mul (CRing.natMul (V + 1) CRing.one) (b i) := by
      rw [CRing.natMul_mul_right, CRing.one_mul]
    rw [hnat, ← CRing.mul_assoc, OrdField.inv_mul_cancel hN_ne, CRing.one_mul]
  rw [hterm1, hterm2]

private theorem trajCenter_affIso {V d : Nat} {R : Type u} [OrdField R]
    (Q : OrthMat d R) (b : Vec d R) (X : Fin (V + 1) → Vec d R) (u : Fin (V + 1)) :
    trajCenter (fun t => affIso Q b (X t)) u = mv Q.val (trajCenter X u) := by
  unfold trajCenter
  rw [trajMean_affIso]
  unfold affIso
  rw [vecSub_add_vecAdd_cancel, ← mv_sub]

private theorem trajDelta_affIso {V d : Nat} {R : Type u} [CRing R]
    (Q : OrthMat d R) (b : Vec d R) (X : Fin (V + 1) → Vec d R) (u : Fin V) :
    trajDelta (fun t => affIso Q b (X t)) u = mv Q.val (trajDelta X u) := by
  unfold trajDelta affIso
  rw [vecSub_add_vecAdd_cancel, ← mv_sub]

/-- **T15 (`isometry_preserves_gram_invariants`).** Under ANY Euclidean isometry
`(Q, b) ∈ O(d, R) ⋉ R^d`, all three trajectory Gram matrices (`G^state`,
`G^delta`, `G^sd`) — and consequently every functional factoring through them
(including `CanonSpiral`'s 36D `O(d)`-invariant block) — are identically invariant. -/
theorem isometry_preserves_gram_invariants {V d : Nat} {R : Type u} [OrdField R]
    (Q : OrthMat d R) (b : Vec d R) (X : Fin (V + 1) → Vec d R) :
    let X' := fun t => affIso Q b (X t)
    gramState X' = gramState X ∧
    gramDelta X' = gramDelta X ∧
    gramStateDelta X' = gramStateDelta X ∧
    (∀ {Ω : Type w} (Φ : Mat (V + 1) R → Mat V R → RectMat (V + 1) V R → Ω),
      Φ (gramState X') (gramDelta X') (gramStateDelta X') =
      Φ (gramState X) (gramDelta X) (gramStateDelta X)) := by
  intro X'
  have hS : gramState X' = gramState X := by
    apply Mat.ext; intro u v
    unfold gramState X'
    rw [trajCenter_affIso, trajCenter_affIso, Q.preserves_dot]
  have hD : gramDelta X' = gramDelta X := by
    apply Mat.ext; intro u v
    unfold gramDelta X'
    rw [trajDelta_affIso, trajDelta_affIso, Q.preserves_dot]
  have hSD : gramStateDelta X' = gramStateDelta X := by
    funext u v
    unfold gramStateDelta X'
    rw [trajCenter_affIso, trajDelta_affIso, Q.preserves_dot]
  refine ⟨hS, hD, hSD, ?_⟩
  intro Ω Φ
  rw [hS, hD, hSD]

/-- **T16 (`isometry_preserves_contraction_and_holonomy`).** Transporting a
recurrent map `F` by a Euclidean isometry `(Q, b)` via
`F̃(y) = Q F(Qᵀ(y - b)) + b` with attractor `x̃* = Q x* + b` preserves:
1. Exact squared contraction distance to the attractor;
2. Every closed holonomy trace power `tr((Q H Qᵀ)^m) = tr(H^m)`;
3. Zero commutation defect and zero tangent-kernel leakage under covariant
   observer `P̃(y) = P(Qᵀ(y - b))`. -/
theorem isometry_preserves_contraction_and_holonomy {d : Nat} {R : Type u} [OrdCRing R]
    {Y : Type v} [SemiMetric Y R]
    (Q : OrthMat d R) (b : Vec d R)
    (F : Vec d R → Vec d R) (P : Vec d R → Y) (piPar : Vec d R → Vec d R) (G : Y → Y)
    (H : Mat d R) (xStar : Vec d R) :
    let Ftilde := fun y => affIso Q b (F (affIsoInv Q b y))
    let Ptilde := fun y => P (affIsoInv Q b y)
    let piParTilde := fun y => affIso Q b (piPar (affIsoInv Q b y))
    let xStarTilde := affIso Q b xStar
    (∀ x, normSq (vecSub (Ftilde (affIso Q b x)) xStarTilde) = normSq (vecSub (F x) xStar) ∧
          normSq (vecSub (affIso Q b x) xStarTilde) = normSq (vecSub x xStar)) ∧
    (∀ m, Mat.trace (Mat.pow (GLMat.conj Q.toGL H) m) = Mat.trace (Mat.pow H m)) ∧
    ((∀ x, SemiMetric.dist (R := R) (P (F x)) (G (P x)) = CRing.zero) →
     ∀ y, SemiMetric.dist (R := R) (Ptilde (Ftilde y)) (G (Ptilde y)) = CRing.zero) ∧
    ((∀ x, SemiMetric.dist (R := R) (P (F x)) (P (F (piPar x))) = CRing.zero) →
     ∀ y, SemiMetric.dist (R := R) (Ptilde (Ftilde y)) (Ptilde (Ftilde (piParTilde y))) = CRing.zero) := by
  intro Ftilde Ptilde piParTilde xStarTilde
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro x
    constructor
    · unfold Ftilde xStarTilde
      rw [affIso_left_inv]
      unfold affIso
      rw [vecSub_add_vecAdd_cancel, ← mv_sub]
      exact Q.preserves_normSq (vecSub (F x) xStar)
    · unfold xStarTilde affIso
      rw [vecSub_add_vecAdd_cancel, ← mv_sub]
      exact Q.preserves_normSq (vecSub x xStar)
  · intro m
    rw [GLMat.conj_pow, GLMat.trace_conj]
  · intro hzero y
    unfold Ptilde Ftilde
    rw [affIso_left_inv]
    exact hzero (affIsoInv Q b y)
  · intro hzero y
    unfold Ptilde Ftilde piParTilde
    rw [affIso_left_inv, affIso_left_inv, affIso_left_inv]
    exact hzero (affIsoInv Q b y)

/-! ### Explicit 2D Contracting Inward-Spiral Pair for `WBI` -/

/-- Exact rational contracting inward spiral `A = (1/2) R(π/2)` (`r = 1/2`, `θ = π/2`). -/
def wbiSpiralMat : Mat 2 Rat :=
  fun i j =>
    if i.val = 0 ∧ j.val = 1 then (-1 / 2 : Rat)
    else if i.val = 1 ∧ j.val = 0 then (1 / 2 : Rat)
    else 0

/-- Orthogonal rotation-by-π isometry `Q = -I₂ ∈ SO(2) ⊂ O(2)`. -/
def wbiNegId : OrthMat 2 Rat where
  val i j := if i = j then (-1 : Rat) else 0
  transpose_mul := by apply Mat.ext; decide +kernel
  mul_transpose := by apply Mat.ext; decide +kernel

/-- `RESOLVE` attractor `x* = (1, 0)` (semantic label `+1`). -/
def wbiXResolve : Vec 2 Rat := fun i => if i.val = 0 then 1 else 0

/-- `REINFORCE_WRONG` attractor `x_w = -x* = (-1, 0)` (semantic label `-1`). -/
def wbiXWrong : Vec 2 Rat := fun i => if i.val = 0 then (-1 : Rat) else 0

/-- `RESOLVE` contracting inward-spiral map `F_+(x) = A(x - x*) + x*`. -/
def wbiFResolve (x : Vec 2 Rat) : Vec 2 Rat :=
  vecAdd (mv wbiSpiralMat (vecSub x wbiXResolve)) wbiXResolve

/-- `REINFORCE_WRONG` contracting inward-spiral map `F_-(x) = A(x - x_w) + x_w`. -/
def wbiFWrong (x : Vec 2 Rat) : Vec 2 Rat :=
  vecAdd (mv wbiSpiralMat (vecSub x wbiXWrong)) wbiXWrong

/-- Trajectory iterates starting from the SAME neutral origin `x_0 = (0, 0)`. -/
def wbiTrajResolve (v : Nat) : Vec 2 Rat :=
  chain (X := fun _ => Vec 2 Rat) (fun _ => wbiFResolve) v vecZero

def wbiTrajWrong (v : Nat) : Vec 2 Rat :=
  chain (X := fun _ => Vec 2 Rat) (fun _ => wbiFWrong) v vecZero

theorem wbiNegId_mv (x : Vec 2 Rat) : mv wbiNegId.val x = vecNeg x := by
  funext i
  unfold mv rectMul
  rw [finSum_two]
  match i with
  | ⟨0, _⟩ =>
    change ((-1 : Rat) * x ⟨0, by decide⟩ + 0 * x ⟨1, by decide⟩) = -(x ⟨0, by decide⟩)
    rw [rat_zero_mul, Rat.add_zero, rat_neg_mul, Rat.one_mul]
  | ⟨1, _⟩ =>
    change (0 * x ⟨0, by decide⟩ + (-1 : Rat) * x ⟨1, by decide⟩) = -(x ⟨1, by decide⟩)
    rw [rat_zero_mul, Rat.zero_add, rat_neg_mul, Rat.one_mul]

theorem wbiSpiralMat_contraction (u : Vec 2 Rat) :
    normSq (mv wbiSpiralMat u) = (1 / 4 : Rat) * normSq u := by
  have h0 : mv wbiSpiralMat u ⟨0, by decide⟩ = (-1 / 2 : Rat) * u ⟨1, by decide⟩ := by
    unfold mv rectMul
    rw [finSum_two]
    change ((0 : Rat) * u ⟨0, by decide⟩ + (-1 / 2 : Rat) * u ⟨1, by decide⟩) = _
    rw [rat_zero_mul, Rat.zero_add]
  have h1 : mv wbiSpiralMat u ⟨1, by decide⟩ = (1 / 2 : Rat) * u ⟨0, by decide⟩ := by
    unfold mv rectMul
    rw [finSum_two]
    change ((1 / 2 : Rat) * u ⟨0, by decide⟩ + (0 : Rat) * u ⟨1, by decide⟩) = _
    rw [rat_zero_mul, Rat.add_zero]
  unfold normSq dot
  rw [finSum_two, finSum_two]
  change (mv wbiSpiralMat u ⟨0, by decide⟩ * mv wbiSpiralMat u ⟨0, by decide⟩ +
          mv wbiSpiralMat u ⟨1, by decide⟩ * mv wbiSpiralMat u ⟨1, by decide⟩) =
         (1 / 4 : Rat) * (u ⟨0, by decide⟩ * u ⟨0, by decide⟩ + u ⟨1, by decide⟩ * u ⟨1, by decide⟩)
  rw [h0, h1]
  let a : Rat := u ⟨0, by decide⟩
  let b : Rat := u ⟨1, by decide⟩
  have hsq1 : ((-1 / 2 : Rat) * b) * ((-1 / 2 : Rat) * b) = (1 / 4 : Rat) * (b * b) := by
    calc ((-1 / 2 : Rat) * b) * ((-1 / 2 : Rat) * b)
        = ((-1 / 2 : Rat) * (-1 / 2 : Rat)) * (b * b) := by
            rw [Rat.mul_assoc, ← Rat.mul_assoc b, Rat.mul_comm b (-1 / 2 : Rat),
                Rat.mul_assoc (-1 / 2 : Rat), ← Rat.mul_assoc]
      _ = (1 / 4 : Rat) * (b * b) := by
            have hq : (-1 / 2 : Rat) * (-1 / 2 : Rat) = (1 / 4 : Rat) := by decide +kernel
            rw [hq]
  have hsq2 : ((1 / 2 : Rat) * a) * ((1 / 2 : Rat) * a) = (1 / 4 : Rat) * (a * a) := by
    calc ((1 / 2 : Rat) * a) * ((1 / 2 : Rat) * a)
        = ((1 / 2 : Rat) * (1 / 2 : Rat)) * (a * a) := by
            rw [Rat.mul_assoc, ← Rat.mul_assoc a, Rat.mul_comm a (1 / 2 : Rat),
                Rat.mul_assoc (1 / 2 : Rat), ← Rat.mul_assoc]
      _ = (1 / 4 : Rat) * (a * a) := by
            have hq : (1 / 2 : Rat) * (1 / 2 : Rat) = (1 / 4 : Rat) := by decide +kernel
            rw [hq]
  change ((-1 / 2 : Rat) * b) * ((-1 / 2 : Rat) * b) + ((1 / 2 : Rat) * a) * ((1 / 2 : Rat) * a) =
         (1 / 4 : Rat) * (a * a + b * b)
  rw [hsq1, hsq2, Rat.add_comm, ← Rat.mul_add]

theorem wbiSpiralMat_rotation_sq :
    Mat.pow wbiSpiralMat 2 = (fun i j => if i = j then (-1 / 4 : Rat) else 0) := by
  apply Mat.ext; decide +kernel

theorem wbiF_conjugate (x : Vec 2 Rat) :
    mv wbiNegId.val (wbiFResolve x) = wbiFWrong (mv wbiNegId.val x) := by
  have hx : mv wbiNegId.val wbiXResolve = wbiXWrong := by
    funext i
    match i with
    | ⟨0, _⟩ => exact (by decide +kernel : mv wbiNegId.val wbiXResolve ⟨0, by decide⟩ = wbiXWrong ⟨0, by decide⟩)
    | ⟨1, _⟩ => exact (by decide +kernel : mv wbiNegId.val wbiXResolve ⟨1, by decide⟩ = wbiXWrong ⟨1, by decide⟩)
  have hcomm : Mat.mul wbiNegId.val wbiSpiralMat = Mat.mul wbiSpiralMat wbiNegId.val := by
    apply Mat.ext; decide +kernel
  unfold wbiFResolve wbiFWrong
  rw [mv_add, hx]
  congr 1
  rw [← Mat.mv_mul, hcomm, Mat.mv_mul, mv_sub, hx]

theorem wbiTraj_isometry (v : Nat) :
    wbiTrajWrong v = mv wbiNegId.val (wbiTrajResolve v) := by
  induction v with
  | zero =>
    unfold wbiTrajWrong wbiTrajResolve
    rw [chain_zero, chain_zero, mv_zero]
  | succ v ih =>
    unfold wbiTrajWrong wbiTrajResolve
    rw [chain_succ, chain_succ]
    change wbiFWrong (wbiTrajWrong v) = mv wbiNegId.val (wbiFResolve (wbiTrajResolve v))
    rw [ih, ← wbiF_conjugate]

theorem wbiTraj_contraction (v : Nat) :
    normSq (vecSub (wbiTrajResolve (v + 1)) wbiXResolve) =
      (1 / 4 : Rat) * normSq (vecSub (wbiTrajResolve v) wbiXResolve) ∧
    normSq (vecSub (wbiTrajWrong (v + 1)) wbiXWrong) =
      (1 / 4 : Rat) * normSq (vecSub (wbiTrajWrong v) wbiXWrong) := by
  constructor
  · unfold wbiTrajResolve
    rw [chain_succ]
    change normSq (vecSub (vecAdd (mv wbiSpiralMat (vecSub (wbiTrajResolve v) wbiXResolve)) wbiXResolve)
                          wbiXResolve) = _
    rw [vecAdd_sub_cancel]
    exact wbiSpiralMat_contraction _
  · unfold wbiTrajWrong
    rw [chain_succ]
    change normSq (vecSub (vecAdd (mv wbiSpiralMat (vecSub (wbiTrajWrong v) wbiXWrong)) wbiXWrong)
                          wbiXWrong) = _
    rw [vecAdd_sub_cancel]
    exact wbiSpiralMat_contraction _

/-- **T17 (`wrong_basin_indistinguishability_impossibility` — WBI Theorem).**
For the explicit pair of 2D contracting inward-spiral systems (`RESOLVE`
converging to `x* = (1, 0)` vs `REINFORCE_WRONG` converging to `x_w = (-1, 0)`,
both starting from the identical origin `x_0 = (0, 0)`):
1. Attractors are strictly distinct (`x* ≠ x_w`), both are fixed points, and both
   trajectories contract geometrically by `1/4` per visit with genuine `π/2`
   spiral rotation (`A² = -(1/4) I₂`).
2. `X^- = (-I₂) · X^+` with `-I₂ ∈ O(2)`, giving identical `G^state`, `G^delta`,
   `G^sd`, `G^raw`, and identical holonomy trace powers `tr(H_-^m) = tr(H_+^m)`.
3. **Universal Impossibility:** NO observable `Obs` invariant under orthogonal
   isometries `O(2)` (and NO observable factoring through trajectory Gram
   matrices, including `CanonSpiral` 36D) can assign distinct values to `X^+`
   and `X^-`. -/
theorem wrong_basin_indistinguishability_impossibility (V : Nat) :
    let Xpos : Fin (V + 1) → Vec 2 Rat := fun t => wbiTrajResolve t.val
    let Xneg : Fin (V + 1) → Vec 2 Rat := fun t => wbiTrajWrong t.val
    wbiXResolve ≠ wbiXWrong ∧
    wbiFResolve wbiXResolve = wbiXResolve ∧
    wbiFWrong wbiXWrong = wbiXWrong ∧
    (∀ v, normSq (vecSub (wbiTrajResolve (v + 1)) wbiXResolve) =
            (1 / 4 : Rat) * normSq (vecSub (wbiTrajResolve v) wbiXResolve) ∧
          normSq (vecSub (wbiTrajWrong (v + 1)) wbiXWrong) =
            (1 / 4 : Rat) * normSq (vecSub (wbiTrajWrong v) wbiXWrong)) ∧
    gramState Xneg = gramState Xpos ∧
    gramDelta Xneg = gramDelta Xpos ∧
    gramStateDelta Xneg = gramStateDelta Xpos ∧
    gramRaw Xneg = gramRaw Xpos ∧
    (∀ m, Mat.trace (Mat.pow (GLMat.conj wbiNegId.toGL wbiSpiralMat) m) =
          Mat.trace (Mat.pow wbiSpiralMat m)) ∧
    (∀ {Ω : Type w} (Obs : (Fin (V + 1) → Vec 2 Rat) → Ω),
      (∀ (Q : OrthMat 2 Rat) (X : Fin (V + 1) → Vec 2 Rat),
        Obs (fun t => mv Q.val (X t)) = Obs X) →
      Obs Xneg = Obs Xpos) := by
  intro Xpos Xneg
  have hne : wbiXResolve ≠ wbiXWrong := by
    intro h
    have h0 := congrFun h ⟨0, by decide⟩
    change (1 : Rat) = (-1 : Rat) at h0
    exact (by decide +kernel : (1 : Rat) ≠ (-1 : Rat)) h0
  have hfixP : wbiFResolve wbiXResolve = wbiXResolve := by
    unfold wbiFResolve
    rw [vecSub_self, mv_zero, vecZero_add]
  have hfixW : wbiFWrong wbiXWrong = wbiXWrong := by
    unfold wbiFWrong
    rw [vecSub_self, mv_zero, vecZero_add]
  have hXneg_eq : Xneg = fun t => affIso wbiNegId vecZero (Xpos t) := by
    funext t
    unfold Xneg Xpos affIso
    rw [vecAdd_zero, wbiTraj_isometry]
  have hgram := isometry_preserves_gram_invariants.{0, 0} wbiNegId vecZero Xpos
  have hraw : gramRaw Xneg = gramRaw Xpos := by
    apply Mat.ext; intro u v
    unfold gramRaw Xneg Xpos
    rw [wbiTraj_isometry, wbiTraj_isometry, wbiNegId.preserves_dot]
  refine ⟨hne, hfixP, hfixW, wbiTraj_contraction, ?_, ?_, ?_, hraw, ?_, ?_⟩
  · rw [hXneg_eq]; exact hgram.1
  · rw [hXneg_eq]; exact hgram.2.1
  · rw [hXneg_eq]; exact hgram.2.2.1
  · intro m; rw [GLMat.conj_pow, GLMat.trace_conj]
  · intro Ω Obs hinv
    have hlin : Xneg = fun t => mv wbiNegId.val (Xpos t) := by
      funext t; exact wbiTraj_isometry t.val
    rw [hlin]
    exact hinv wbiNegId Xpos

/-- Canonical true semantic witness covector `w_true = (1, 0)` for the `WBI` pair. -/
def wbiTrueWitness : Vec 2 Rat := fun i => if i.val = 0 then 1 else 0

/-- **T18 (`unsigned_line_witness_insufficient`).** Even knowing the exact
separating semantic axis `w` without orientation (unsigned distance `|⟨w, x⟩|`)
fails identically to separate `RESOLVE` from `REINFORCE_WRONG` at every visit
and at the attractors. -/
theorem unsigned_line_witness_insufficient (w : Vec 2 Rat) :
    (dot w wbiXResolve).abs = (dot w wbiXWrong).abs ∧
    ∀ v, (dot w (wbiTrajResolve v)).abs = (dot w (wbiTrajWrong v)).abs := by
  constructor
  · have hx : wbiXWrong = vecNeg wbiXResolve := by
      funext i
      match i with
      | ⟨0, _⟩ => exact (by decide +kernel : wbiXWrong ⟨0, by decide⟩ = vecNeg wbiXResolve ⟨0, by decide⟩)
      | ⟨1, _⟩ => exact (by decide +kernel : wbiXWrong ⟨1, by decide⟩ = vecNeg wbiXResolve ⟨1, by decide⟩)
    rw [hx, dot_neg_right]
    change (dot w wbiXResolve).abs = (-(dot w wbiXResolve)).abs
    rw [Rat.abs_neg]
  · intro v
    rw [wbiTraj_isometry, wbiNegId_mv, dot_neg_right]
    change (dot w (wbiTrajResolve v)).abs = (-(dot w (wbiTrajResolve v))).abs
    rw [Rat.abs_neg]

/-! ## Pillar 4: Minimal Extra Observable (`NK-WBS`: Signed Contragredient Witness) -/

/-- Contragredient covector transport `w' = (g⁻¹)ᵀ w` (`w'ᵀ = wᵀ g⁻¹`). -/
def contragredientVec {d : Nat} {R : Type u} [CRing R] (g : GLMat d R) (w : Vec d R) : Vec d R :=
  mv (Mat.transpose g.inv) w

/-- Contragredient metric/precision transport `M' = (g⁻¹)ᵀ M g⁻¹`. -/
def contragredientMat {d : Nat} {R : Type u} [CRing R] (g : GLMat d R) (M : Mat d R) : Mat d R :=
  Mat.mul (Mat.mul (Mat.transpose g.inv) M) g.inv

/-- General invertible affine chart transformation `x ↦ g x + b`. -/
def affGL {d : Nat} {R : Type u} [CRing R] (g : GLMat d R) (b : Vec d R) (x : Vec d R) : Vec d R :=
  vecAdd (mv g.val x) b

/-- Metric quadratic form `q_M(u) = ⟨u, M u⟩`. -/
def quadForm {d : Nat} {R : Type u} [CRing R] (M : Mat d R) (u : Vec d R) : R :=
  dot u (mv M u)

/-- Affine-invariant Mahalanobis basin log-likelihood ratio
`Λ(x) = q_M(x - μ_w) - q_M(x - μ_v)`. -/
def mahalanobisLLR {d : Nat} {R : Type u} [CRing R]
    (M : Mat d R) (muValid muWrong x : Vec d R) : R :=
  CRing.sub (quadForm M (vecSub x muWrong)) (quadForm M (vecSub x muValid))

/-- **T19 (`signed_witness_gl_invariant`).** A 1D signed contragredient witness
`w' = (g⁻¹)ᵀ w` is strictly invariant under ALL invertible chart changes
`g ∈ GL(d, R)` (strictly stronger than `O(d)`): `⟨w', g x⟩ = ⟨w, x⟩`. -/
theorem signed_witness_gl_invariant {d : Nat} {R : Type u} [CRing R]
    (g : GLMat d R) (w x : Vec d R) :
    dot (contragredientVec g w) (mv g.val x) = dot w x := by
  unfold contragredientVec
  rw [Mat.dot_mv_left, Mat.transpose_transpose, ← Mat.mv_mul, g.inv_mul, Mat.mv_one]

/-- **T20 (`mahalanobis_basin_llr_aff_invariant`).** The Mahalanobis basin
log-likelihood ratio `Λ(x) = q_M(x - μ_w) - q_M(x - μ_v)` is strictly invariant
under ALL invertible affine chart changes `(g, b) ∈ GL(d, R) ⋉ R^d` when anchors
transform covariantly (`μ' = g μ + b`) and precision transforms contragrediently
(`M' = (g⁻¹)ᵀ M g⁻¹`). -/
theorem mahalanobis_basin_llr_aff_invariant {d : Nat} {R : Type u} [CRing R]
    (g : GLMat d R) (b : Vec d R) (M : Mat d R) (muValid muWrong x : Vec d R) :
    mahalanobisLLR (contragredientMat g M)
      (affGL g b muValid) (affGL g b muWrong) (affGL g b x) =
    mahalanobisLLR M muValid muWrong x := by
  have htr_one : Mat.transpose (Mat.one : Mat d R) = Mat.one := by
    apply Mat.ext; intro i j
    unfold Mat.transpose Mat.one
    by_cases hij : i = j
    · subst hij; simp
    · have hji : j ≠ i := fun h => hij h.symm
      simp [hij, hji]
  have hmat : Mat.mul (Mat.transpose g.val) (Mat.mul (contragredientMat g M) g.val) = M := by
    unfold contragredientMat
    calc Mat.mul (Mat.transpose g.val) (Mat.mul (Mat.mul (Mat.mul (Mat.transpose g.inv) M) g.inv) g.val)
        = Mat.mul (Mat.transpose g.val) (Mat.mul (Mat.mul (Mat.transpose g.inv) M) (Mat.mul g.inv g.val)) := by
            rw [Mat.mul_assoc (Mat.mul (Mat.transpose g.inv) M) g.inv g.val]
      _ = Mat.mul (Mat.transpose g.val) (Mat.mul (Mat.transpose g.inv) M) := by
            rw [g.inv_mul, Mat.mul_one]
      _ = Mat.mul (Mat.mul (Mat.transpose g.val) (Mat.transpose g.inv)) M :=
            (Mat.mul_assoc _ _ _).symm
      _ = Mat.mul (Mat.transpose (Mat.mul g.inv g.val)) M := by
            rw [← Mat.transpose_mul g.inv g.val]
      _ = M := by
            rw [g.inv_mul, htr_one, Mat.one_mul]
  have hquad : ∀ u : Vec d R, quadForm (contragredientMat g M) (mv g.val u) = quadForm M u := by
    intro u
    unfold quadForm
    rw [Mat.dot_mv_left, ← Mat.mv_mul, ← Mat.mv_mul, Mat.mul_assoc, hmat]
  unfold mahalanobisLLR affGL
  rw [vecSub_add_vecAdd_cancel, vecSub_add_vecAdd_cancel, ← mv_sub, ← mv_sub, hquad, hquad]

/-- **T20b (`mahalanobis_llr_affine_witness_form`).** For any symmetric precision
matrix `Mᵀ = M`, the Mahalanobis basin LLR reduces algebraically to a 1D signed
affine contragredient witness `⟨2 M (μ_v - μ_w), x⟩ + (q_M(μ_w) - q_M(μ_v))`
with zero quadratic term in `x`. -/
theorem mahalanobis_llr_affine_witness_form {d : Nat} {R : Type u} [CRing R]
    (M : Mat d R) (hM : Mat.transpose M = M) (muValid muWrong x : Vec d R) :
    let wAff := vecAdd (mv M (vecSub muValid muWrong)) (mv M (vecSub muValid muWrong))
    mahalanobisLLR M muValid muWrong x =
      CRing.add (dot wAff x) (CRing.sub (quadForm M muWrong) (quadForm M muValid)) := by
  intro wAff
  have hsymm : ∀ u v : Vec d R, dot u (mv M v) = dot v (mv M u) := by
    intro u v
    rw [dot_comm u (mv M v), Mat.dot_mv_left, hM]
  have hdot_add_left : ∀ u1 u2 v : Vec d R, dot (vecAdd u1 u2) v = CRing.add (dot u1 v) (dot u2 v) := by
    intro u1 u2 v
    unfold dot vecAdd
    rw [finSum_congr (fun i => CRing.right_distrib (u1 i) (u2 i) (v i))]
    exact finSum_add _ _
  have hdot_sub_left : ∀ u1 u2 v : Vec d R, dot (vecSub u1 u2) v = CRing.sub (dot u1 v) (dot u2 v) := by
    intro u1 u2 v
    unfold dot vecSub
    rw [finSum_congr (fun i => CRing.sub_mul (u1 i) (u2 i) (v i))]
    exact finSum_sub _ _
  have hexp : ∀ μ : Vec d R,
      quadForm M (vecSub x μ) =
        CRing.add (CRing.sub (quadForm M x) (CRing.add (dot (mv M μ) x) (dot (mv M μ) x)))
                  (quadForm M μ) := by
    intro μ
    have hcross : dot μ (mv M x) = dot (mv M μ) x := by
      rw [← hsymm x μ, dot_comm]
    unfold quadForm
    rw [mv_sub, hdot_sub_left, dot_sub_right, dot_sub_right, hsymm x μ, hcross]
    let qx := dot x (mv M x)
    let b := dot (mv M μ) x
    let qμ := dot μ (mv M μ)
    change CRing.sub (CRing.sub qx b) (CRing.sub b qμ) =
           CRing.add (CRing.sub qx (CRing.add b b)) qμ
    unfold CRing.sub
    rw [CRing.neg_add_rev b (CRing.neg qμ), CRing.neg_neg, CRing.neg_add_rev b b]
    calc CRing.add (CRing.add qx (CRing.neg b)) (CRing.add (CRing.neg b) qμ)
        = CRing.add (CRing.add (CRing.add qx (CRing.neg b)) (CRing.neg b)) qμ := (CRing.add_assoc _ _ _).symm
      _ = CRing.add (CRing.add qx (CRing.add (CRing.neg b) (CRing.neg b))) qμ := by rw [CRing.add_assoc qx]
  unfold mahalanobisLLR
  rw [hexp muWrong, hexp muValid]
  have hw : dot wAff x = CRing.sub (CRing.add (dot (mv M muValid) x) (dot (mv M muValid) x))
                                   (CRing.add (dot (mv M muWrong) x) (dot (mv M muWrong) x)) := by
    unfold wAff
    rw [hdot_add_left, mv_sub, hdot_sub_left]
    let a := dot (mv M muValid) x
    let b := dot (mv M muWrong) x
    change CRing.add (CRing.sub a b) (CRing.sub a b) = CRing.sub (CRing.add a a) (CRing.add b b)
    unfold CRing.sub
    rw [CRing.neg_add_rev b b]
    calc CRing.add (CRing.add a (CRing.neg b)) (CRing.add a (CRing.neg b))
        = CRing.add a (CRing.add (CRing.neg b) (CRing.add a (CRing.neg b))) := CRing.add_assoc _ _ _
      _ = CRing.add a (CRing.add (CRing.add (CRing.neg b) a) (CRing.neg b)) := by rw [← CRing.add_assoc (CRing.neg b)]
      _ = CRing.add a (CRing.add (CRing.add a (CRing.neg b)) (CRing.neg b)) := by rw [CRing.add_comm (CRing.neg b) a]
      _ = CRing.add a (CRing.add a (CRing.add (CRing.neg b) (CRing.neg b))) := by rw [CRing.add_assoc a]
      _ = CRing.add (CRing.add a a) (CRing.add (CRing.neg b) (CRing.neg b)) := (CRing.add_assoc a a _).symm
  rw [hw]
  let qx := quadForm M x
  let av := CRing.add (dot (mv M muValid) x) (dot (mv M muValid) x)
  let aw := CRing.add (dot (mv M muWrong) x) (dot (mv M muWrong) x)
  let qv := quadForm M muValid
  let qw := quadForm M muWrong
  change CRing.sub (CRing.add (CRing.sub qx aw) qw) (CRing.add (CRing.sub qx av) qv) =
         CRing.add (CRing.sub av aw) (CRing.sub qw qv)
  unfold CRing.sub
  rw [CRing.neg_add_rev (CRing.add qx (CRing.neg av)) qv,
      CRing.neg_add_rev qx (CRing.neg av), CRing.neg_neg]
  calc CRing.add (CRing.add (CRing.add qx (CRing.neg aw)) qw)
                 (CRing.add (CRing.add (CRing.neg qx) av) (CRing.neg qv))
      = CRing.add (CRing.add (CRing.add qx (CRing.neg aw)) (CRing.add (CRing.neg qx) av))
                  (CRing.add qw (CRing.neg qv)) := by
          calc CRing.add (CRing.add (CRing.add qx (CRing.neg aw)) qw)
                         (CRing.add (CRing.add (CRing.neg qx) av) (CRing.neg qv))
              = CRing.add (CRing.add qx (CRing.neg aw))
                          (CRing.add qw (CRing.add (CRing.add (CRing.neg qx) av) (CRing.neg qv))) :=
                  CRing.add_assoc _ _ _
            _ = CRing.add (CRing.add qx (CRing.neg aw))
                          (CRing.add (CRing.add qw (CRing.add (CRing.neg qx) av)) (CRing.neg qv)) := by
                  rw [← CRing.add_assoc qw]
            _ = CRing.add (CRing.add qx (CRing.neg aw))
                          (CRing.add (CRing.add (CRing.add (CRing.neg qx) av) qw) (CRing.neg qv)) := by
                  rw [CRing.add_comm qw]
            _ = CRing.add (CRing.add qx (CRing.neg aw))
                          (CRing.add (CRing.add (CRing.neg qx) av) (CRing.add qw (CRing.neg qv))) := by
                  rw [CRing.add_assoc (CRing.add (CRing.neg qx) av)]
            _ = CRing.add (CRing.add (CRing.add qx (CRing.neg aw)) (CRing.add (CRing.neg qx) av))
                          (CRing.add qw (CRing.neg qv)) := (CRing.add_assoc _ _ _).symm
    _ = CRing.add (CRing.add av (CRing.neg aw)) (CRing.add qw (CRing.neg qv)) := by
          congr 1
          calc CRing.add (CRing.add qx (CRing.neg aw)) (CRing.add (CRing.neg qx) av)
              = CRing.add qx (CRing.add (CRing.neg aw) (CRing.add (CRing.neg qx) av)) := CRing.add_assoc _ _ _
            _ = CRing.add qx (CRing.add (CRing.add (CRing.neg aw) (CRing.neg qx)) av) := by
                  rw [← CRing.add_assoc (CRing.neg aw)]
            _ = CRing.add qx (CRing.add (CRing.add (CRing.neg qx) (CRing.neg aw)) av) := by
                  rw [CRing.add_comm (CRing.neg aw) (CRing.neg qx)]
            _ = CRing.add qx (CRing.add (CRing.neg qx) (CRing.add (CRing.neg aw) av)) := by
                  rw [CRing.add_assoc (CRing.neg qx)]
            _ = CRing.add (CRing.add qx (CRing.neg qx)) (CRing.add (CRing.neg aw) av) := (CRing.add_assoc _ _ _).symm
            _ = CRing.add CRing.zero (CRing.add (CRing.neg aw) av) := by rw [CRing.add_neg]
            _ = CRing.add av (CRing.neg aw) := by rw [CRing.zero_add, CRing.add_comm]

/-! ### Exact Basin Separation & Leaky Certification -/

private theorem normSq_pos_of_ne_zero {d : Nat} {R : Type u} [OrdField R]
    {u : Vec d R} (hu : u ≠ vecZero) : OrdCRing.lt CRing.zero (normSq u) := by
  have hex : ∃ i : Fin d, u i ≠ CRing.zero := by
    induction d with
    | zero =>
      exfalso
      apply hu
      funext i
      exact Fin.elim0 i
    | succ d ih =>
      by_cases hlast : u (Fin.last d) = CRing.zero
      · have hsub : (fun i : Fin d => u i.castSucc) ≠ vecZero := by
          intro h0
          apply hu
          funext i
          refine Fin.lastCases ?_ ?_ i
          · exact hlast
          · intro j; exact congrFun h0 j
        rcases ih hsub with ⟨j, hj⟩
        exact ⟨j.castSucc, hj⟩
      · exact ⟨Fin.last d, hlast⟩
  rcases hex with ⟨k, hk⟩
  unfold normSq dot
  exact finSum_pos_of_exists_pos
    (fun i => OrdCRing.sq_nonneg (u i)) k (OrdField.sq_pos_of_ne_zero hk)

private theorem wbiTrajResolve_normSq_le (v : Nat) :
    normSq (vecSub (wbiTrajResolve (v + 1)) wbiXResolve) ≤ (1 / 4 : Rat) := by
  induction v with
  | zero =>
    have h0 : normSq (vecSub (wbiTrajResolve 0) wbiXResolve) = (1 : Rat) := by decide +kernel
    have h1 := (wbiTraj_contraction 0).1
    rw [h0, Rat.mul_one] at h1
    rw [h1]
    exact Rat.le_refl
  | succ v ih =>
    have hstep := (wbiTraj_contraction (v + 1)).1
    rw [hstep]
    have hq_nn : (0 : Rat) ≤ (1 / 4 : Rat) := by decide +kernel
    have h1 : (1 / 4 : Rat) * normSq (vecSub (wbiTrajResolve (v + 1)) wbiXResolve) ≤
              (1 / 4 : Rat) * (1 / 4 : Rat) :=
      OrdCRing.mul_le_mul_of_nonneg_left (R := Rat) ih hq_nn
    exact Rat.le_trans h1 (by decide +kernel)

private theorem wbiTrajResolve_x0_pos (v : Nat) :
    (0 : Rat) < dot wbiTrueWitness (wbiTrajResolve (v + 1)) := by
  have hbound := wbiTrajResolve_normSq_le v
  let x0 : Rat := (wbiTrajResolve (v + 1)) ⟨0, by decide⟩
  let x1 : Rat := (wbiTrajResolve (v + 1)) ⟨1, by decide⟩
  let d0 : Rat := x0 + (-1 : Rat)
  let d1 : Rat := x1 + (-(0 : Rat))
  have hnsq : normSq (vecSub (wbiTrajResolve (v + 1)) wbiXResolve) = d0 * d0 + d1 * d1 := by
    unfold normSq dot
    rw [finSum_two]
    rfl
  have hsq_le : d0 * d0 ≤ (1 / 4 : Rat) := by
    rw [hnsq] at hbound
    have hd1 : (0 : Rat) ≤ d1 * d1 := OrdCRing.sq_nonneg (R := Rat) d1
    have hle : d0 * d0 + 0 ≤ d0 * d0 + d1 * d1 := OrdCRing.add_le_add_left (R := Rat) hd1 (d0 * d0)
    rw [Rat.add_zero] at hle
    exact Rat.le_trans hle hbound
  have hdot : dot wbiTrueWitness (wbiTrajResolve (v + 1)) = x0 := by
    unfold dot
    rw [finSum_two]
    change (1 : Rat) * x0 + (0 : Rat) * x1 = x0
    rw [Rat.one_mul, rat_zero_mul, Rat.add_zero]
  rw [hdot]
  cases Rat.le_total (a := x0) (b := (0 : Rat)) with
  | inl hle0 =>
    exfalso
    have hneg_d0 : (1 : Rat) ≤ -d0 := by
      have h1 : (0 : Rat) ≤ -x0 := OrdCRing.neg_nonneg_of_nonpos (R := Rat) hle0
      have h2 : (1 : Rat) + 0 ≤ (1 : Rat) + -x0 := OrdCRing.add_le_add_left (R := Rat) h1 (1 : Rat)
      rw [Rat.add_zero] at h2
      have heq : (1 : Rat) + -x0 = -d0 := by
        change CRing.sub (R := Rat) 1 x0 = CRing.neg (CRing.sub (R := Rat) x0 1)
        exact (CRing.neg_sub (R := Rat) x0 1).symm
      rw [heq] at h2
      exact h2
    have h1_nn : (0 : Rat) ≤ (1 : Rat) := by decide +kernel
    have hnd_nn : (0 : Rat) ≤ (-d0) := Rat.le_trans h1_nn hneg_d0
    have hsq1 : (1 : Rat) ≤ d0 * d0 := by
      have hmul : (1 : Rat) * (1 : Rat) ≤ (-d0) * (-d0) :=
        OrdCRing.mul_le_mul (R := Rat) hneg_d0 hneg_d0 h1_nn hnd_nn
      rw [Rat.one_mul, rat_neg_mul_neg] at hmul
      exact hmul
    have hbad : (1 : Rat) ≤ (1 / 4 : Rat) := Rat.le_trans hsq1 hsq_le
    exact (by decide +kernel : ¬((1 : Rat) ≤ (1 / 4 : Rat))) hbad
  | inr hge0 =>
    rw [Rat.lt_iff_le_and_ne]
    refine ⟨hge0, ?_⟩
    intro h0
    have hd0_eq : d0 = (-1 : Rat) := by
      change x0 + (-1 : Rat) = (-1 : Rat)
      rw [← h0, Rat.zero_add]
    rw [hd0_eq] at hsq_le
    exact (by decide +kernel : ¬(((-1 : Rat) * (-1 : Rat)) ≤ (1 / 4 : Rat))) hsq_le

/-- **T21 (`minimal_signed_witness_separates_basins`).**
1. **Universal separation:** For ANY two distinct attractors `x* ≠ x_w` in `R^d`
   (over any ordered field `R`), the Euclidean Mahalanobis LLR strictly separates
   them: `Λ(I, x*, x_w, x*) > 0 > Λ(I, x*, x_w, x_w)`.
2. **Concrete `WBI` separation:** On the `WBI` inward-spiral pair, the 1D signed
   contragredient witness `w = (1, 0)` and Mahalanobis LLR strictly separate
   both the attractors (`W(x*) = 1 > 0 > -1 = W(x_w)`, `Λ(x*) = 4 > 0 > -4 = Λ(x_w)`)
   AND every post-initial spiral iterate (`W(X^+_{v+1}) > 0 > W(X^-_{v+1})` for
   all `v : Nat`). -/
theorem minimal_signed_witness_separates_basins :
    (∀ {d : Nat} {R : Type u} [OrdField R] (xStar xWrong : Vec d R),
      xStar ≠ xWrong →
      OrdCRing.lt CRing.zero (mahalanobisLLR Mat.one xStar xWrong xStar) ∧
      OrdCRing.lt (mahalanobisLLR Mat.one xStar xWrong xWrong) CRing.zero) ∧
    (dot wbiTrueWitness wbiXResolve = (1 : Rat) ∧
     dot wbiTrueWitness wbiXWrong = (-1 : Rat) ∧
     mahalanobisLLR Mat.one wbiXResolve wbiXWrong wbiXResolve = (4 : Rat) ∧
     mahalanobisLLR Mat.one wbiXResolve wbiXWrong wbiXWrong = (-4 : Rat)) ∧
    (∀ v : Nat,
      (0 : Rat) < dot wbiTrueWitness (wbiTrajResolve (v + 1)) ∧
      dot wbiTrueWitness (wbiTrajWrong (v + 1)) < (0 : Rat)) := by
  refine ⟨?_, ⟨by decide +kernel, by decide +kernel, by decide +kernel, by decide +kernel⟩, ?_⟩
  · intro d R _ xStar xWrong hne
    have hdiff_ne : vecSub xStar xWrong ≠ vecZero := by
      intro h0
      apply hne
      funext i
      exact (CRing.sub_eq_zero_iff (xStar i) (xWrong i)).mp (congrFun h0 i)
    have hdiff_ne' : vecSub xWrong xStar ≠ vecZero := by
      intro h0
      apply hne
      funext i
      exact ((CRing.sub_eq_zero_iff (xWrong i) (xStar i)).mp (congrFun h0 i)).symm
    have hpos1 : OrdCRing.lt CRing.zero (normSq (vecSub xStar xWrong)) :=
      normSq_pos_of_ne_zero hdiff_ne
    have hpos2 : OrdCRing.lt CRing.zero (normSq (vecSub xWrong xStar)) :=
      normSq_pos_of_ne_zero hdiff_ne'
    constructor
    · unfold mahalanobisLLR quadForm
      rw [Mat.mv_one, Mat.mv_one, vecSub_self]
      have hz : dot (vecZero : Vec d R) vecZero = CRing.zero := by
        unfold dot vecZero
        rw [finSum_congr (fun _ => CRing.mul_zero CRing.zero)]
        exact finSum_zero d
      rw [hz, CRing.sub_zero]
      exact hpos1
    · unfold mahalanobisLLR quadForm
      rw [Mat.mv_one, Mat.mv_one, vecSub_self]
      have hz : dot (vecZero : Vec d R) vecZero = CRing.zero := by
        unfold dot vecZero
        rw [finSum_congr (fun _ => CRing.mul_zero CRing.zero)]
        exact finSum_zero d
      rw [hz, CRing.zero_sub]
      have hneg := OrdCRing.add_lt_add_right hpos2 (CRing.neg (normSq (vecSub xWrong xStar)))
      rw [CRing.zero_add, CRing.add_neg] at hneg
      exact hneg
  · intro v
    have hp := wbiTrajResolve_x0_pos v
    refine ⟨hp, ?_⟩
    rw [wbiTraj_isometry, wbiNegId_mv, dot_neg_right]
    have hneg : (0 : Rat) + -(dot wbiTrueWitness (wbiTrajResolve (v + 1))) <
        dot wbiTrueWitness (wbiTrajResolve (v + 1)) + -(dot wbiTrueWitness (wbiTrajResolve (v + 1))) :=
      OrdCRing.add_lt_add_right (R := Rat) hp (-(dot wbiTrueWitness (wbiTrajResolve (v + 1))))
    rw [Rat.zero_add, Rat.add_neg_cancel] at hneg
    exact hneg

/-- **T22 (`leaky_witness_basin_certification`).** Combining Pillar 1
(`leaky_semiconjugacy_telescope`) with a 1-Lipschitz signed semantic witness
`W : Y_V → R` over ANY ordered commutative ring `R`: whenever the compressed
rollout witness strictly clears the leaky transport certificate
(`TC_leaky(V) < W(y_V)`), the true latent state `x_V` is kernel-certified
strictly inside the positive semantic basin (`0 < W(P_V(x_V))`). -/
theorem leaky_witness_basin_certification {R : Type u} [OrdCRing R] {X Y : Nat → Type v}
    [∀ v, SemiMetric (Y v) R]
    (P : ∀ v, X v → Y v) (piPar : ∀ v, X v → X v)
    (F : ∀ v, X v → X (v + 1)) (G : ∀ v, Y v → Y (v + 1))
    (dPar etaKer L : Nat → R) (x0 : X 0) (V : Nat)
    (W : Y V → R)
    (hL_nn : ∀ v, OrdCRing.le CRing.zero (L v))
    (hLipG : ∀ v y1 y2, OrdCRing.le (SemiMetric.dist (R := R) (G v y1) (G v y2))
      (CRing.mul (L v) (SemiMetric.dist (R := R) y1 y2)))
    (hdPar : ∀ v, OrdCRing.le (sectionDefect (R := R) P piPar F G v (chain F v x0)) (dPar v))
    (heta : ∀ v, OrdCRing.le (kernelLeakage (R := R) P piPar F v (chain F v x0)) (etaKer v))
    (hLipW : ∀ y1 y2, OrdCRing.le (CRing.sub (W y1) (W y2)) (SemiMetric.dist (R := R) y1 y2))
    (hclear : OrdCRing.lt (leakyCert dPar etaKer L V) (W (chain G V (P 0 x0)))) :
    OrdCRing.lt CRing.zero (W (P V (chain F V x0))) := by
  have htel := leaky_semiconjugacy_telescope (R := R) P piPar F G dPar etaKer L x0 hL_nn hLipG hdPar heta V
  let a : R := W (chain G V (P 0 x0))
  let b : R := W (P V (chain F V x0))
  have hdiff_le : OrdCRing.le (CRing.sub a b) (leakyCert dPar etaKer L V) := by
    have h1 := hLipW (chain G V (P 0 x0)) (P V (chain F V x0))
    rw [SemiMetric.dist_symm (R := R) (chain G V (P 0 x0))] at h1
    exact OrdCRing.le_trans h1 htel
  have hlt : OrdCRing.lt (CRing.sub a b) a := OrdCRing.lt_of_le_of_lt hdiff_le hclear
  have hadd := OrdCRing.add_lt_add_right hlt b
  rw [CRing.sub_add_cancel] at hadd
  have hadd2 := OrdCRing.add_lt_add_left hadd (CRing.neg a)
  rw [CRing.neg_add, ← CRing.add_assoc, CRing.neg_add, CRing.zero_add] at hadd2
  exact hadd2

/-- Dark-fiber blind witness covector `w_⊥ = (0, 1) ≠ 0` orthogonal to `x* - x_w = (2, 0)`. -/
def wbiDarkFiberWitness : Vec 2 Rat := fun i => if i.val = 1 then 1 else 0

/-- **T23 (`witness_dark_fiber_failure_counterexample` — `WBS-DF`).**
1. **General dark-fiber blindness:** Whenever `x* - x_w ∈ ker(w)` (`⟨w, x* - x_w⟩ = 0`),
   even a signed contragredient witness evaluates identically on both attractors
   in EVERY `GL(d)` chart: `⟨w', g x*⟩ = ⟨w', g x_w⟩`.
2. **Concrete `WBS-DF` counterexample:** On the `WBI` pair, `w_⊥ = (0, 1) ≠ 0`
   satisfies `x* - x_w ∈ ker(w_⊥)` and `⟨w_⊥, x*⟩ = 0 = ⟨w_⊥, x_w⟩`. -/
theorem witness_dark_fiber_failure_counterexample :
    (∀ {d : Nat} {R : Type u} [CRing R] (g : GLMat d R) (w xStar xWrong : Vec d R),
      dot w (vecSub xStar xWrong) = CRing.zero →
      dot w xStar = dot w xWrong ∧
      dot (contragredientVec g w) (mv g.val xStar) =
        dot (contragredientVec g w) (mv g.val xWrong)) ∧
    (wbiDarkFiberWitness ≠ vecZero ∧
     dot wbiDarkFiberWitness (vecSub wbiXResolve wbiXWrong) = (0 : Rat) ∧
     dot wbiDarkFiberWitness wbiXResolve = dot wbiDarkFiberWitness wbiXWrong) := by
  refine ⟨?_, ?_, by decide +kernel, by decide +kernel⟩
  · intro d R _ g w xStar xWrong hker
    rw [dot_sub_right] at hker
    have heq : dot w xStar = dot w xWrong := (CRing.sub_eq_zero_iff _ _).mp hker
    refine ⟨heq, ?_⟩
    rw [signed_witness_gl_invariant, signed_witness_gl_invariant, heq]
  · intro h0
    have h1 := congrFun h0 ⟨1, by decide⟩
    change (1 : Rat) = (0 : Rat) at h1
    exact (by decide +kernel : (1 : Rat) ≠ (0 : Rat)) h1

/-- **T24 (`signed_witness_separation_iff`).** Exact necessary-and-sufficient
boundary of Nietzsche's Key as a transport-invariant semantic coordinate:
1. Over any commutative ring `R`, a linear signed contragredient witness `w`
   distinguishes `x*` and `x_w` (`⟨w, x*⟩ ≠ ⟨w, x_w⟩`) **if and only if**
   `x* - x_w ∉ ker(w)` (`⟨w, x* - x_w⟩ ≠ 0`).
2. Over any ordered commutative ring `R`, up to orientation sign `±w`, `w`
   strictly orders `x*` above `x_w` **if and only if** `x* - x_w ∉ ker(w)`. -/
theorem signed_witness_separation_iff {d : Nat} {R : Type u} [OrdCRing R]
    (w xStar xWrong : Vec d R) :
    (dot w xStar ≠ dot w xWrong ↔ dot w (vecSub xStar xWrong) ≠ CRing.zero) ∧
    ((OrdCRing.lt (dot w xWrong) (dot w xStar) ∨
      OrdCRing.lt (dot (vecNeg w) xWrong) (dot (vecNeg w) xStar)) ↔
     dot w (vecSub xStar xWrong) ≠ CRing.zero) := by
  have hiff1 : dot w xStar ≠ dot w xWrong ↔ dot w (vecSub xStar xWrong) ≠ CRing.zero := by
    rw [dot_sub_right]
    constructor
    · intro hne hsub
      exact hne ((CRing.sub_eq_zero_iff _ _).mp hsub)
    · intro hsub heq
      exact hsub ((CRing.sub_eq_zero_iff _ _).mpr heq)
  refine ⟨hiff1, ?_⟩
  have hdot_neg : ∀ u : Vec d R, dot (vecNeg w) u = CRing.neg (dot w u) := by
    intro u
    rw [dot_comm, dot_neg_right, dot_comm]
  constructor
  · intro hor
    apply hiff1.mp
    intro heq
    cases hor with
    | inl hlt =>
      rw [heq] at hlt
      exact OrdCRing.lt_ne hlt rfl
    | inr hlt =>
      rw [hdot_neg, hdot_neg, heq] at hlt
      exact OrdCRing.lt_ne hlt rfl
  · intro hne_ker
    have hne : dot w xStar ≠ dot w xWrong := hiff1.mpr hne_ker
    cases OrdCRing.le_total (dot w xWrong) (dot w xStar) with
    | inl hle =>
      left
      exact OrdCRing.lt_iff_le_and_ne.mpr ⟨hle, fun h => hne h.symm⟩
    | inr hle =>
      right
      rw [hdot_neg, hdot_neg]
      have hpos : OrdCRing.lt CRing.zero (CRing.sub (dot w xWrong) (dot w xStar)) :=
        OrdCRing.sub_pos_of_lt (OrdCRing.lt_iff_le_and_ne.mpr ⟨hle, hne⟩)
      have hadd := OrdCRing.add_lt_add_right hpos (CRing.neg (dot w xWrong))
      rw [CRing.zero_add] at hadd
      have hsimp : CRing.add (CRing.sub (dot w xWrong) (dot w xStar)) (CRing.neg (dot w xWrong)) =
                   CRing.neg (dot w xStar) := by
        unfold CRing.sub
        rw [CRing.add_comm (dot w xWrong), CRing.add_assoc, CRing.add_neg, CRing.add_zero]
      rw [hsimp] at hadd
      exact hadd

end NkSpiral02

/-! ## Axiom Audit for All Headline Theorems -/

#print axioms NkSpiral02.defect_decomp_bound
#print axioms NkSpiral02.linear_defect_exact_decomp
#print axioms NkSpiral02.leaky_semiconjugacy_telescope
#print axioms NkSpiral02.leaky_telescope_tight_witness
#print axioms NkSpiral02.zero_leakage_reduces_to_section
#print axioms NkSpiral02.contraction_geometric_sum_bound
#print axioms NkSpiral02.contraction_geometric_sum_bound_field
#print axioms NkSpiral02.expansion_amplification_bound
#print axioms NkSpiral02.expansion_amplification_bound_field
#print axioms NkSpiral02.covariant_chart_defect_invariance
#print axioms NkSpiral02.single_step_chart_change_defect_bound
#print axioms NkSpiral02.successive_chart_change_telescope_bound
#print axioms NkSpiral02.successive_chart_change_endpoint_bound
#print axioms NkSpiral02.closed_holonomy_trace_power_invariance
#print axioms NkSpiral02.open_holonomy_trace_mismatch_identity
#print axioms NkSpiral02.open_chart_mismatch_nonzero_witness
#print axioms NkSpiral02.isometry_preserves_gram_invariants
#print axioms NkSpiral02.isometry_preserves_contraction_and_holonomy
#print axioms NkSpiral02.wrong_basin_indistinguishability_impossibility
#print axioms NkSpiral02.unsigned_line_witness_insufficient
#print axioms NkSpiral02.signed_witness_gl_invariant
#print axioms NkSpiral02.mahalanobis_basin_llr_aff_invariant
#print axioms NkSpiral02.mahalanobis_llr_affine_witness_form
#print axioms NkSpiral02.minimal_signed_witness_separates_basins
#print axioms NkSpiral02.leaky_witness_basin_certification
#print axioms NkSpiral02.witness_dark_fiber_failure_counterexample
#print axioms NkSpiral02.signed_witness_separation_iff

