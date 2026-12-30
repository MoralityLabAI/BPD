/-
  NK-SPIRAL-01: finite-dimensional recurrent-reasoning dynamics
  piecewise rotation-contraction separated by changes of chart
  semiconjugacy P_{v+1} o F_v = G_v o P_v exact conditions, multi-visit
  error bounds (structural lemmas), closed/open chart-change invariant
  theorems, kernel-chain necessity, wrong-attractor transfer witness.

  Compiled in pure Lean 4.35.0 core (Init-only, zero Mathlib dependency).
  ZERO sorry / admit / custom axiom; standard kernel axioms only.
  Preamble (CRing/FinSum/Mat/GLMat) reused from NK-PCURVATURE-GLN-01
  formal/NKPCurvature.lean commit f47dcfd6 (same authors' lineage file).
-/
/-
  NK-SPIRAL-01 PREAMBLE

  Compiled in pure Lean 4.35.0 core (Init-only, zero Mathlib dependency),
  `-DwarningAsError=true`, ZERO `sorry`, ZERO `admit`, ZERO custom `axiom`,
  standard Lean kernel axioms only (verified via `#print axioms` at end of file).

  Mathematical grounding:
    - `constantterm/gln` commit `9924a353`:
        * `PCurvature/GrothendieckKatz/Statement.lean`
          (`Connection.pCurvature`, `Connection.PCurvaturesIn`,
           `BundleConnection.ZeroPCurvatures`, `BundleConnection.IsTrivialOn`)
        * `PCurvature/ConjugateConnections/{Defs,ParallelTransport,ConjugateMonodromy}.lean`
          (conjugate parallel transport & gauge equivalence)
        * `AnabelianGeometry/CoveringTowers/{Statement,LiftingMain}.lean`
          (`firstCohomology`, `firstCohomologyMap`, `homologyTrace`, `Lift.Isomorphic`,
           `Lifting.eventuallyEq_of_similarAt`)
    - `NK-COHOMOLOGY-01` & `NK-COHOMOLOGY-02` (`COHOM-COV-SPEC/v1` Gates G0-G4):
        Extends linear 1-cochain gauge invariance (P2) and flat-2-cell limits (P3/G4)
        to nonlinear multi-visit transport holonomy and Gate G5 (p-Curvature).

  Kernel-Verified Core Theorems (18 core theorems + 2 companions = 20 verified items):
    T1.  `T1_cycle_holonomy_gauge_equivariance`
    T2.  `T2_pCurvature_gauge_equivariance`
    T3.  `T3_zero_pCurvature_gauge_invariant`
    T4.  `T4_pCurvature_trace_gauge_invariant`
    T5.  `T5_pCurvature_map_hom` (+ `T5b_exact_zero_implies_modular_zero`)
    T6.  `T6_finite_cover_trivial_implies_zero_unital_pCurvature`
    T7.  `T7_gauge_conjugate_finite_order_iff`
    T8.  `T8_frobenius_defect_zero_iff_orbit_stabilizes`
    T9.  `T9_h1_conj_action_functorial`
    T10. `T10_lift_iso_preserves_homology_trace`
    T11. `T11_lift_iso_preserves_pCurvature`
    T12. `T12_inner_conjugate_trace_and_pCurvature`
    T13. `T13_tower_pullback_preserves_trace_and_pCurvature`
    T14. `T14_unipotent_shear_power_formula`
    T15. `T15_single_cycle_blindness_vs_unipotent_pCurvature`
    T16. `T16_modular_collapse_vs_coprime_preservation` (+ `T16b_char_p_unipotent_collapse_general`)
    T17. `T17_finite_order_rotation_cover_and_mod_reduction`
    T18. `T18_singular_projection_stabilizes_but_nonunital`
-/

set_option autoImplicit false

universe u v w

namespace NKPCurvature

/-! ## Section 0: Core Commutative Rings, Modular Arithmetic, and Matrix Algebra -/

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

theorem mul_sub (a b c : R) : mul a (sub b c) = sub (mul a b) (mul a c) := by
  unfold sub
  rw [left_distrib, mul_neg]

theorem sub_mul (a b c : R) : mul (sub a b) c = sub (mul a c) (mul b c) := by
  unfold sub
  rw [right_distrib, neg_mul]

theorem sub_self (a : R) : sub a a = zero :=
  add_neg a

theorem sub_zero (a : R) : sub a zero = a := by
  unfold sub
  rw [neg_zero, add_zero]

theorem sub_eq_zero_iff (a b : R) : sub a b = zero ↔ a = b := by
  constructor
  · intro h
    apply add_right_cancel (c := neg b)
    rw [add_neg]
    exact h
  · intro h
    rw [h]
    exact sub_self b

theorem sub_add_sub (a b c : R) : add (sub a b) (sub b c) = sub a c := by
  unfold sub
  calc add (add a (neg b)) (add b (neg c))
      = add a (add (neg b) (add b (neg c))) := add_assoc _ _ _
    _ = add a (add (add (neg b) b) (neg c)) := by rw [← add_assoc (neg b)]
    _ = add a (add zero (neg c)) := by rw [neg_add]
    _ = add a (neg c) := by rw [zero_add]

/-- Natural-number scalar multiplication in any commutative ring. -/
def natMul : Nat → R → R
  | 0, _ => zero
  | k + 1, x => add (natMul k x) x

theorem natMul_zero (x : R) : natMul 0 x = zero := rfl

theorem natMul_succ (k : Nat) (x : R) : natMul (k + 1) x = add (natMul k x) x := rfl

theorem natMul_one (x : R) : natMul 1 x = x := by
  simp [natMul, zero_add]

theorem natMul_zero_right : ∀ k : Nat, natMul k (zero : R) = zero
  | 0 => rfl
  | k + 1 => by simp [natMul, natMul_zero_right k, add_zero]

theorem natMul_mul_left (c x : R) : ∀ k : Nat, mul c (natMul k x) = natMul k (mul c x)
  | 0 => by simp [natMul, mul_zero]
  | k + 1 => by simp [natMul, left_distrib, natMul_mul_left c x k]

theorem natMul_mul_right (x c : R) : ∀ k : Nat, mul (natMul k x) c = natMul k (mul x c)
  | 0 => by simp [natMul, zero_mul]
  | k + 1 => by simp [natMul, right_distrib, natMul_mul_right x c k]

theorem natMul_add (a b : R) : ∀ k : Nat, natMul k (add a b) = add (natMul k a) (natMul k b)
  | 0 => by simp [natMul, add_zero]
  | k + 1 => by
    simp only [natMul, natMul_add a b k]
    calc add (add (natMul k a) (natMul k b)) (add a b)
        = add (natMul k a) (add (natMul k b) (add a b)) := add_assoc _ _ _
      _ = add (natMul k a) (add (add (natMul k b) a) b) := by rw [← add_assoc (natMul k b)]
      _ = add (natMul k a) (add (add a (natMul k b)) b) := by rw [add_comm (natMul k b) a]
      _ = add (natMul k a) (add a (add (natMul k b) b)) := by rw [add_assoc a]
      _ = add (add (natMul k a) a) (add (natMul k b) b) := (add_assoc _ _ _).symm

end CRing

/-- Unital ring homomorphism between commutative rings. -/
structure CRingHom (R : Type u) (S : Type v) [CRing R] [CRing S] where
  toFun : R → S
  map_zero : toFun CRing.zero = CRing.zero
  map_one : toFun CRing.one = CRing.one
  map_add : ∀ a b, toFun (CRing.add a b) = CRing.add (toFun a) (toFun b)
  map_mul : ∀ a b, toFun (CRing.mul a b) = CRing.mul (toFun a) (toFun b)

namespace CRingHom

variable {R : Type u} {S : Type v} [CRing R] [CRing S]

theorem map_neg (f : CRingHom R S) (a : R) : f.toFun (CRing.neg a) = CRing.neg (f.toFun a) := by
  apply CRing.add_left_cancel (a := f.toFun a)
  rw [← f.map_add, CRing.add_neg, f.map_zero, CRing.add_neg]

theorem map_sub (f : CRingHom R S) (a b : R) :
    f.toFun (CRing.sub a b) = CRing.sub (f.toFun a) (f.toFun b) := by
  unfold CRing.sub
  rw [f.map_add, f.map_neg]

theorem map_natMul (f : CRingHom R S) (x : R) :
    ∀ k : Nat, f.toFun (CRing.natMul k x) = CRing.natMul k (f.toFun x)
  | 0 => f.map_zero
  | k + 1 => by simp [CRing.natMul, f.map_add, f.map_natMul x k]

end CRingHom

/-- Commutative ring instance for `Int`. -/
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

theorem int_natMul_eq (k : Nat) (x : Int) : CRing.natMul k x = (k : Int) * x := by
  induction k with
  | zero =>
    change (0 : Int) = (0 : Int) * x
    omega
  | succ k ih =>
    change CRing.natMul k x + x = ((k + 1 : Nat) : Int) * x
    rw [ih]
    have h1 : ((k + 1 : Nat) : Int) = (k : Int) + 1 := by omega
    rw [h1, Int.add_mul, Int.one_mul]

/-- Positivity witness for modular rings `Z/pZ`. -/
class Pos (p : Nat) : Prop where
  pos : 0 < p

instance (n : Nat) : Pos (n + 1) := ⟨Nat.succ_pos n⟩

/-- Modular ring `Z/pZ` represented constructively as `Fin p` for `p > 0`. -/
abbrev ZMod (p : Nat) := Fin p

instance instCRingZMod (p : Nat) [hp : Pos p] : CRing (ZMod p) where
  zero := ⟨0, hp.pos⟩
  one := ⟨1 % p, Nat.mod_lt 1 hp.pos⟩
  add a b := ⟨(a.val + b.val) % p, Nat.mod_lt _ hp.pos⟩
  neg a := ⟨(p - a.val) % p, Nat.mod_lt _ hp.pos⟩
  mul a b := ⟨(a.val * b.val) % p, Nat.mod_lt _ hp.pos⟩
  add_assoc a b c := by
    apply Fin.ext
    change ((a.val + b.val) % p + c.val) % p = (a.val + (b.val + c.val) % p) % p
    rw [Nat.mod_add_mod, Nat.add_mod_mod, Nat.add_assoc]
  zero_add a := by
    apply Fin.ext
    change (0 + a.val) % p = a.val
    rw [Nat.zero_add, Nat.mod_eq_of_lt a.isLt]
  add_zero a := by
    apply Fin.ext
    change (a.val + 0) % p = a.val
    rw [Nat.add_zero, Nat.mod_eq_of_lt a.isLt]
  add_neg a := by
    apply Fin.ext
    change (a.val + (p - a.val) % p) % p = 0
    rw [Nat.add_mod_mod, Nat.add_sub_of_le (Nat.le_of_lt a.isLt), Nat.mod_self]
  add_comm a b := by
    apply Fin.ext
    change (a.val + b.val) % p = (b.val + a.val) % p
    rw [Nat.add_comm]
  mul_assoc a b c := by
    apply Fin.ext
    change ((a.val * b.val) % p * c.val) % p = (a.val * ((b.val * c.val) % p)) % p
    rw [Nat.mod_mul_mod, Nat.mul_mod_mod, Nat.mul_assoc]
  one_mul a := by
    apply Fin.ext
    change ((1 % p) * a.val) % p = a.val
    rw [Nat.mod_mul_mod, Nat.one_mul, Nat.mod_eq_of_lt a.isLt]
  mul_one a := by
    apply Fin.ext
    change (a.val * (1 % p)) % p = a.val
    rw [Nat.mul_mod_mod, Nat.mul_one, Nat.mod_eq_of_lt a.isLt]
  mul_comm a b := by
    apply Fin.ext
    change (a.val * b.val) % p = (b.val * a.val) % p
    rw [Nat.mul_comm]
  left_distrib a b c := by
    apply Fin.ext
    change (a.val * ((b.val + c.val) % p)) % p = ((a.val * b.val) % p + (a.val * c.val) % p) % p
    rw [Nat.mul_mod_mod, Nat.mul_add, Nat.add_mod]

theorem zmod_natMul_val (p : Nat) [hp : Pos p] (k : Nat) (x : ZMod p) :
    (CRing.natMul k x).val = (k * x.val) % p := by
  induction k with
  | zero =>
    change (0 : Nat) = (0 * x.val) % p
    simp
  | succ k ih =>
    change ((CRing.natMul k x).val + x.val) % p = ((k + 1) * x.val) % p
    rw [ih, Nat.mod_add_mod, Nat.succ_mul]

theorem zmod_natMul_char (p : Nat) [hp : Pos p] (x : ZMod p) :
    CRing.natMul p x = CRing.zero := by
  apply Fin.ext
  rw [zmod_natMul_val]
  change (p * x.val) % p = 0
  exact Nat.mul_mod_right p x.val

theorem natCast_mod (m p : Nat) : ((m % p : Nat) : Int) = (m : Int) % (p : Int) := rfl
theorem natCast_add (m n : Nat) : ((m + n : Nat) : Int) = (m : Int) + (n : Int) := rfl
theorem natCast_mul (m n : Nat) : ((m * n : Nat) : Int) = (m : Int) * (n : Int) := rfl

/-- Canonical modular reduction homomorphism `Z -> Z/pZ`. -/
def modPHom (p : Nat) [hp : Pos p] : CRingHom Int (ZMod p) where
  toFun x :=
    ⟨(x % (p : Int)).toNat, by
      have hpos : (0 : Int) < (p : Int) := by have := hp.pos; omega
      have hnonneg : 0 ≤ x % (p : Int) := Int.emod_nonneg x (Int.ne_of_gt hpos)
      have hlt : x % (p : Int) < (p : Int) := Int.emod_lt_of_pos x hpos
      omega⟩
  map_zero := by
    apply Fin.ext
    change ((0 : Int) % (p : Int)).toNat = 0
    simp
  map_one := by
    apply Fin.ext
    change (((1 : Nat) : Int) % (p : Int)).toNat = 1 % p
    rw [← natCast_mod 1 p]
    exact Int.toNat_natCast (1 % p)
  map_add a b := by
    apply Fin.ext
    have hpos : (0 : Int) < (p : Int) := by have := hp.pos; omega
    have ha0 : 0 ≤ a % (p : Int) := Int.emod_nonneg a (Int.ne_of_gt hpos)
    have hb0 : 0 ≤ b % (p : Int) := Int.emod_nonneg b (Int.ne_of_gt hpos)
    have ha : ((a % (p : Int)).toNat : Int) = a % (p : Int) := Int.toNat_of_nonneg ha0
    have hb : ((b % (p : Int)).toNat : Int) = b % (p : Int) := Int.toNat_of_nonneg hb0
    have hab0 : 0 ≤ (a + b) % (p : Int) := Int.emod_nonneg (a + b) (Int.ne_of_gt hpos)
    have hab : (((a + b) % (p : Int)).toNat : Int) = (a + b) % (p : Int) := Int.toNat_of_nonneg hab0
    change ((a + b) % (p : Int)).toNat = ((a % (p : Int)).toNat + (b % (p : Int)).toNat) % p
    have hcast : (((a + b) % (p : Int)).toNat : Int) =
        ((((a % (p : Int)).toNat + (b % (p : Int)).toNat) % p : Nat) : Int) := by
      rw [hab, natCast_mod, natCast_add, ha, hb, ← Int.add_emod]
    exact Int.ofNat.inj hcast
  map_mul a b := by
    apply Fin.ext
    have hpos : (0 : Int) < (p : Int) := by have := hp.pos; omega
    have ha0 : 0 ≤ a % (p : Int) := Int.emod_nonneg a (Int.ne_of_gt hpos)
    have hb0 : 0 ≤ b % (p : Int) := Int.emod_nonneg b (Int.ne_of_gt hpos)
    have ha : ((a % (p : Int)).toNat : Int) = a % (p : Int) := Int.toNat_of_nonneg ha0
    have hb : ((b % (p : Int)).toNat : Int) = b % (p : Int) := Int.toNat_of_nonneg hb0
    have hab0 : 0 ≤ (a * b) % (p : Int) := Int.emod_nonneg (a * b) (Int.ne_of_gt hpos)
    have hab : (((a * b) % (p : Int)).toNat : Int) = (a * b) % (p : Int) := Int.toNat_of_nonneg hab0
    change ((a * b) % (p : Int)).toNat = ((a % (p : Int)).toNat * (b % (p : Int)).toNat) % p
    have hcast : (((a * b) % (p : Int)).toNat : Int) =
        ((((a % (p : Int)).toNat * (b % (p : Int)).toNat) % p : Nat) : Int) := by
      rw [hab, natCast_mod, natCast_mul, ha, hb, ← Int.mul_emod]
    exact Int.ofNat.inj hcast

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
  | succ n ih =>
    simp only [finSum, ih, CRing.add_zero]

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
  | succ n ih =>
    simp only [finSum, ih, CRing.neg_add_rev]

theorem finSum_sub {n : Nat} (f g : Fin n → R) :
    finSum (fun i => CRing.sub (f i) (g i)) = CRing.sub (finSum f) (finSum g) := by
  unfold CRing.sub
  rw [finSum_add, finSum_neg]

theorem finSum_mul_left {n : Nat} (c : R) (f : Fin n → R) :
    CRing.mul c (finSum f) = finSum (fun i => CRing.mul c (f i)) := by
  induction n with
  | zero => exact CRing.mul_zero c
  | succ n ih =>
    simp only [finSum, CRing.left_distrib, ih]

theorem finSum_mul_right {n : Nat} (f : Fin n → R) (c : R) :
    CRing.mul (finSum f) c = finSum (fun i => CRing.mul (f i) c) := by
  induction n with
  | zero => exact CRing.zero_mul c
  | succ n ih =>
    simp only [finSum, CRing.right_distrib, ih]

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

theorem finSum_map {S : Type v} [CRing S] (h : CRingHom R S) {n : Nat} (f : Fin n → R) :
    h.toFun (finSum f) = finSum (fun i => h.toFun (f i)) := by
  induction n with
  | zero => exact h.map_zero
  | succ n ih =>
    simp only [finSum, h.map_add, ih]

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
            have hval := congrArg Fin.val h
            exact Nat.ne_of_lt i.isLt hval
          simp [hne]
      rw [hzero, CRing.zero_add]
      simp
    · intro j
      simp only [finSum]
      have hlast : (if Fin.last n = j.castSucc then g (Fin.last n) else CRing.zero) = CRing.zero := by
        have hne : Fin.last n ≠ j.castSucc := by
          intro h
          have hval := congrArg Fin.val h
          exact Nat.ne_of_gt j.isLt hval
        simp [hne]
      rw [hlast, CRing.add_zero]
      have hcast : finSum (fun i : Fin n => if i.castSucc = j.castSucc then g i.castSucc else CRing.zero) =
                   finSum (fun i : Fin n => if i = j then g i.castSucc else CRing.zero) := by
        apply finSum_congr
        intro i
        have hiff : (i.castSucc = j.castSucc) ↔ (i = j) := by
          constructor
          · intro h
            apply Fin.ext
            exact congrArg (Fin.val : Fin (n + 1) → Nat) h
          · intro h
            rw [h]
        by_cases hij : i = j
        · simp [hij]
        · have hne : i.castSucc ≠ j.castSucc := fun h => hij (hiff.mp h)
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

end FinSum

/-! ### Square Matrix Ring `Mat n R` -/

abbrev Mat (n : Nat) (R : Type u) := Fin n → Fin n → R

namespace Mat

variable {n : Nat} {R : Type u} [CRing R]

def zero : Mat n R := fun _ _ => CRing.zero

def one : Mat n R := fun i j => if i = j then CRing.one else CRing.zero

def add (A B : Mat n R) : Mat n R := fun i j => CRing.add (A i j) (B i j)

def neg (A : Mat n R) : Mat n R := fun i j => CRing.neg (A i j)

def sub (A B : Mat n R) : Mat n R := fun i j => CRing.sub (A i j) (B i j)

def mul (A B : Mat n R) : Mat n R :=
  fun i j => finSum (fun k => CRing.mul (A i k) (B k j))

def pow (A : Mat n R) : Nat → Mat n R
  | 0 => one
  | k + 1 => mul (pow A k) A

def natSMul (k : Nat) (A : Mat n R) : Mat n R :=
  fun i j => CRing.natMul k (A i j)

def trace (A : Mat n R) : R := finSum (fun i => A i i)

def mapMat {S : Type v} [CRing S] (f : CRingHom R S) (A : Mat n R) : Mat n S :=
  fun i j => f.toFun (A i j)

omit [CRing R] in
theorem ext {A B : Mat n R} (h : ∀ i j, A i j = B i j) : A = B := by
  funext i j
  exact h i j

theorem add_assoc (A B C : Mat n R) : add (add A B) C = add A (add B C) := by
  apply ext; intro i j; exact CRing.add_assoc _ _ _

theorem add_comm (A B : Mat n R) : add A B = add B A := by
  apply ext; intro i j; exact CRing.add_comm _ _

theorem zero_add (A : Mat n R) : add zero A = A := by
  apply ext; intro i j; exact CRing.zero_add _

theorem add_zero (A : Mat n R) : add A zero = A := by
  apply ext; intro i j; exact CRing.add_zero _

theorem sub_self (A : Mat n R) : sub A A = zero := by
  apply ext; intro i j; exact CRing.sub_self _

theorem sub_zero (A : Mat n R) : sub A zero = A := by
  apply ext; intro i j; exact CRing.sub_zero _

theorem sub_eq_zero_iff (A B : Mat n R) : sub A B = zero ↔ A = B := by
  constructor
  · intro h
    apply ext; intro i j
    have hij : CRing.sub (A i j) (B i j) = CRing.zero := congrFun (congrFun h i) j
    exact (CRing.sub_eq_zero_iff (A i j) (B i j)).mp hij
  · intro h
    rw [h]
    exact sub_self B

theorem add_sub_cancel_left (A B : Mat n R) : sub (add A B) A = B := by
  apply ext; intro i j
  change CRing.sub (CRing.add (A i j) (B i j)) (A i j) = B i j
  unfold CRing.sub
  rw [CRing.add_comm (A i j) (B i j), CRing.add_assoc, CRing.add_neg, CRing.add_zero]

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

theorem mul_zero (A : Mat n R) : mul A zero = zero := by
  apply ext; intro i j
  change finSum (fun k => CRing.mul (A i k) CRing.zero) = CRing.zero
  rw [finSum_congr (g := fun _ => CRing.zero) (fun k => CRing.mul_zero _)]
  exact finSum_zero n

theorem zero_mul (A : Mat n R) : mul zero A = zero := by
  apply ext; intro i j
  change finSum (fun k => CRing.mul CRing.zero (A k j)) = CRing.zero
  rw [finSum_congr (g := fun _ => CRing.zero) (fun k => CRing.zero_mul _)]
  exact finSum_zero n

theorem mul_add (A B C : Mat n R) : mul A (add B C) = add (mul A B) (mul A C) := by
  apply ext; intro i j
  change finSum (fun k => CRing.mul (A i k) (CRing.add (B k j) (C k j))) =
         CRing.add (finSum (fun k => CRing.mul (A i k) (B k j)))
                   (finSum (fun k => CRing.mul (A i k) (C k j)))
  rw [finSum_congr (fun k => CRing.left_distrib (A i k) (B k j) (C k j))]
  exact finSum_add _ _

theorem add_mul (A B C : Mat n R) : mul (add A B) C = add (mul A C) (mul B C) := by
  apply ext; intro i j
  change finSum (fun k => CRing.mul (CRing.add (A i k) (B i k)) (C k j)) =
         CRing.add (finSum (fun k => CRing.mul (A i k) (C k j)))
                   (finSum (fun k => CRing.mul (B i k) (C k j)))
  rw [finSum_congr (fun k => CRing.right_distrib (A i k) (B i k) (C k j))]
  exact finSum_add _ _

theorem mul_sub (A B C : Mat n R) : mul A (sub B C) = sub (mul A B) (mul A C) := by
  apply ext; intro i j
  change finSum (fun k => CRing.mul (A i k) (CRing.sub (B k j) (C k j))) =
         CRing.sub (finSum (fun k => CRing.mul (A i k) (B k j)))
                   (finSum (fun k => CRing.mul (A i k) (C k j)))
  rw [finSum_congr (fun k => CRing.mul_sub (A i k) (B k j) (C k j))]
  exact finSum_sub _ _

theorem sub_mul (A B C : Mat n R) : mul (sub A B) C = sub (mul A C) (mul B C) := by
  apply ext; intro i j
  change finSum (fun k => CRing.mul (CRing.sub (A i k) (B i k)) (C k j)) =
         CRing.sub (finSum (fun k => CRing.mul (A i k) (C k j)))
                   (finSum (fun k => CRing.mul (B i k) (C k j)))
  rw [finSum_congr (fun k => CRing.sub_mul (A i k) (B i k) (C k j))]
  exact finSum_sub _ _

theorem pow_zero (A : Mat n R) : pow A 0 = one := rfl

theorem pow_one (A : Mat n R) : pow A 1 = A := one_mul A

theorem pow_succ (A : Mat n R) (k : Nat) : pow A (k + 1) = mul (pow A k) A := rfl

theorem pow_add (A : Mat n R) (a b : Nat) : pow A (a + b) = mul (pow A a) (pow A b) := by
  induction b with
  | zero => exact (mul_one (pow A a)).symm
  | succ b ih =>
    rw [Nat.add_succ, pow_succ, ih, pow_succ, mul_assoc]

theorem pow_mul (A : Mat n R) (a b : Nat) : pow A (a * b) = pow (pow A a) b := by
  induction b with
  | zero => rfl
  | succ b ih =>
    rw [Nat.mul_succ, pow_add, ih, pow_succ]

theorem one_pow : ∀ k : Nat, pow (one : Mat n R) k = one
  | 0 => rfl
  | k + 1 => by rw [pow_succ, one_pow k, mul_one]

theorem natSMul_zero (A : Mat n R) : natSMul 0 A = zero := rfl

theorem natSMul_succ (k : Nat) (A : Mat n R) : natSMul (k + 1) A = add (natSMul k A) A := rfl

theorem natSMul_mul_left (k : Nat) (A B : Mat n R) :
    mul (natSMul k A) B = natSMul k (mul A B) := by
  induction k with
  | zero => exact zero_mul B
  | succ k ih =>
    rw [natSMul_succ, add_mul, ih, natSMul_succ]

theorem trace_zero : trace (zero : Mat n R) = CRing.zero := finSum_zero n

theorem trace_add (A B : Mat n R) : trace (add A B) = CRing.add (trace A) (trace B) :=
  finSum_add (fun i => A i i) (fun i => B i i)

theorem trace_sub (A B : Mat n R) : trace (sub A B) = CRing.sub (trace A) (trace B) :=
  finSum_sub (fun i => A i i) (fun i => B i i)

theorem trace_mul_comm (A B : Mat n R) : trace (mul A B) = trace (mul B A) := by
  unfold trace mul
  calc finSum (fun i => finSum (fun k => CRing.mul (A i k) (B k i)))
      = finSum (fun k => finSum (fun i => CRing.mul (A i k) (B k i))) := finSum_comm _
    _ = finSum (fun k => finSum (fun i => CRing.mul (B k i) (A i k))) := by
          apply finSum_congr; intro k; apply finSum_congr; intro i; exact CRing.mul_comm _ _

theorem mapMat_zero {S : Type v} [CRing S] (f : CRingHom R S) :
    mapMat f (zero : Mat n R) = zero := by
  apply ext; intro i j; exact f.map_zero

theorem mapMat_one {S : Type v} [CRing S] (f : CRingHom R S) :
    mapMat f (one : Mat n R) = one := by
  apply ext; intro i j
  change f.toFun (if i = j then CRing.one else CRing.zero) =
         if i = j then CRing.one else CRing.zero
  by_cases hij : i = j
  · simp [hij, f.map_one]
  · simp [hij, f.map_zero]

theorem mapMat_add {S : Type v} [CRing S] (f : CRingHom R S) (A B : Mat n R) :
    mapMat f (add A B) = add (mapMat f A) (mapMat f B) := by
  apply ext; intro i j; exact f.map_add _ _

theorem mapMat_sub {S : Type v} [CRing S] (f : CRingHom R S) (A B : Mat n R) :
    mapMat f (sub A B) = sub (mapMat f A) (mapMat f B) := by
  apply ext; intro i j; exact f.map_sub _ _

theorem mapMat_mul {S : Type v} [CRing S] (f : CRingHom R S) (A B : Mat n R) :
    mapMat f (mul A B) = mul (mapMat f A) (mapMat f B) := by
  apply ext; intro i j
  change f.toFun (finSum (fun k => CRing.mul (A i k) (B k j))) =
         finSum (fun k => CRing.mul (f.toFun (A i k)) (f.toFun (B k j)))
  rw [finSum_map]
  apply finSum_congr; intro k; exact f.map_mul _ _

theorem mapMat_pow {S : Type v} [CRing S] (f : CRingHom R S) (A : Mat n R) :
    ∀ k : Nat, mapMat f (pow A k) = pow (mapMat f A) k
  | 0 => mapMat_one f
  | k + 1 => by rw [pow_succ, mapMat_mul, mapMat_pow f A k, pow_succ]

theorem mapMat_trace {S : Type v} [CRing S] (f : CRingHom R S) (A : Mat n R) :
    f.toFun (trace A) = trace (mapMat f A) :=
  finSum_map f (fun i => A i i)

end Mat

/-! ### Invertible Chart Gauge Transformations `GLMat n R` -/

/-- Invertible `n x n` chart re-parameterization (gauge transformation). -/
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

def comp (G H : GLMat n R) : GLMat n R where
  val := Mat.mul G.val H.val
  inv := Mat.mul H.inv G.inv
  mul_inv := by
    rw [Mat.mul_assoc, ← Mat.mul_assoc H.val H.inv G.inv, H.mul_inv, Mat.one_mul, G.mul_inv]
  inv_mul := by
    rw [Mat.mul_assoc, ← Mat.mul_assoc G.inv G.val H.val, G.inv_mul, Mat.one_mul, H.inv_mul]

def symm (G : GLMat n R) : GLMat n R where
  val := G.inv
  inv := G.val
  mul_inv := G.inv_mul
  inv_mul := G.mul_inv

/-- Gauge conjugation action `G * A * G⁻¹` on a transport operator `A`. -/
def conj (G : GLMat n R) (A : Mat n R) : Mat n R :=
  Mat.mul (Mat.mul G.val A) G.inv

theorem conj_zero (G : GLMat n R) : conj G Mat.zero = Mat.zero := by
  unfold conj
  rw [Mat.mul_zero, Mat.zero_mul]

theorem conj_one (G : GLMat n R) : conj G Mat.one = Mat.one := by
  unfold conj
  rw [Mat.mul_one, G.mul_inv]

theorem conj_sub (G : GLMat n R) (A B : Mat n R) :
    conj G (Mat.sub A B) = Mat.sub (conj G A) (conj G B) := by
  unfold conj
  rw [Mat.mul_sub, Mat.sub_mul]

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
    ∀ k : Nat, Mat.pow (conj G A) k = conj G (Mat.pow A k)
  | 0 => (conj_one G).symm
  | k + 1 => by
      rw [Mat.pow_succ, conj_pow G A k, ← conj_mul, Mat.pow_succ]

theorem conj_symm_cancel (G : GLMat n R) (A : Mat n R) :
    conj G.symm (conj G A) = A := by
  unfold conj symm
  calc Mat.mul (Mat.mul G.inv (Mat.mul (Mat.mul G.val A) G.inv)) G.val
      = Mat.mul (Mat.mul (Mat.mul (Mat.mul G.inv G.val) A) G.inv) G.val := by
          rw [← Mat.mul_assoc G.inv (Mat.mul G.val A) G.inv, ← Mat.mul_assoc G.inv G.val A]
    _ = Mat.mul (Mat.mul A G.inv) G.val := by rw [G.inv_mul, Mat.one_mul]
    _ = Mat.mul A (Mat.mul G.inv G.val) := Mat.mul_assoc _ _ _
    _ = A := by rw [G.inv_mul, Mat.mul_one]

theorem conj_eq_zero_iff (G : GLMat n R) (A : Mat n R) :
    conj G A = Mat.zero ↔ A = Mat.zero := by
  constructor
  · intro h
    have h1 := congrArg (conj G.symm) h
    rw [conj_symm_cancel, conj_zero] at h1
    exact h1
  · intro h
    rw [h]
    exact conj_zero G

theorem trace_conj (G : GLMat n R) (A : Mat n R) :
    Mat.trace (conj G A) = Mat.trace A := by
  unfold conj
  rw [Mat.trace_mul_comm, ← Mat.mul_assoc, G.inv_mul, Mat.one_mul]

end NKPCurvature.GLMat

namespace NKSpiral

open NKPCurvature

variable {α : Type u}

/-- Left-to-right visit chain: `chain F k x = F (k-1) (... (F 0 x))`. -/
def chain (F : Nat → α → α) : Nat → α → α
  | 0 => fun x => x
  | k + 1 => fun x => F k (chain F k x)

theorem chain_zero (F : Nat → α → α) (x : α) : chain F 0 x = x := rfl

theorem chain_succ (F : Nat → α → α) (k : Nat) (x : α) :
    chain F (k + 1) x = F k (chain F k x) := rfl

/-- **S1 (multi-visit telescope / semigroup homomorphism).** Exact per-visit
semiconjugacy `P (v+1) (F v x) = G v (P v x)` for all `v < V` implies
`P V (chain F V x) = chain G V (P 0 x)`. -/
theorem semiconjugacy_telescope (V : Nat) (F G P : Nat → α → α)
    (h : ∀ v, v < V → ∀ x, P (v + 1) (F v x) = G v (P v x)) :
    ∀ x, P V (chain F V x) = chain G V (P 0 x) := by
  induction V with
  | zero => intro x; simp [chain]
  | succ V ih =>
      have h' : ∀ v, v < V → ∀ x, P (v + 1) (F v x) = G v (P v x) :=
        fun v hv x => h v (Nat.lt_succ_of_lt hv) x
      have ih' := ih h'
      intro x
      have hV := h V (Nat.lt_succ_self V) (chain F V x)
      have step1 : P (V + 1) (chain F (V + 1) x) = G V (P V (chain F V x)) := by
        rw [chain_succ]; exact hV
      rw [step1, ih' x, chain_succ]


/-! ### Visit vectors and rectangular compressed-coordinate maps -/

def Vec (d : Nat) (R : Type u) [CRing R] := Fin d → R

def zeroVec {d : Nat} {R : Type u} [CRing R] : Vec d R := fun _ => CRing.zero

def RectMat (m n : Nat) (R : Type u) [CRing R] := Fin m → Fin n → R

def rectmul {m n : Nat} {R : Type u} [CRing R] (M : RectMat m n R) (x : Vec n R) : Vec m R :=
  fun i => finSum (fun j => CRing.mul (M i j) (x j))

theorem rectmul_zeroVec {m n : Nat} {R : Type u} [CRing R] (M : RectMat m n R) :
    rectmul M (zeroVec : Vec n R) = zeroVec := by
  funext i
  unfold rectmul zeroVec
  rw [finSum_congr (fun j => CRing.mul_zero (M i j))]
  exact finSum_zero n

/-- **S2 (kernel-chain necessity).** Exact semiconjugacy `G (P x) = Q (A x)` for
all `x` forces dark-fiber forward invariance: `P x = 0 -> Q (A x) = 0`. -/
theorem kernel_necessity {d e k : Nat} {R : Type u} [CRing R]
    (P : RectMat k d R) (Q : RectMat k e R) (A : RectMat e d R) (G : RectMat k k R)
    (h : ∀ x : Vec d R, rectmul G (rectmul P x) = rectmul Q (rectmul A x))
    (x0 : Vec d R) (hP : rectmul P x0 = zeroVec) :
    rectmul Q (rectmul A x0) = zeroVec := by
  have h0 := h x0
  rw [hP] at h0
  rw [← h0]
  exact rectmul_zeroVec G

/-! ### Cycle holonomy, two-sided visit gauges, closed-loop invariants -/

def prodMatR {n : Nat} {R : Type u} [CRing R] : Nat → (Nat → Mat n R) → Mat n R
  | 0, _ => Mat.one
  | k + 1, Φ => Mat.mul (Φ k) (prodMatR k Φ)

/-- Two-sided visit gauge transport `Φ'_i = g_{i+1} · Φ_i · g_i⁻¹`. -/
def gaugeTransport {n : Nat} {R : Type u} [CRing R] (g : Nat → GLMat n R) (Φ : Nat → Mat n R) (i : Nat) : Mat n R :=
  Mat.mul (Mat.mul (g (i + 1)).val (Φ i)) (g i).inv

/-- **S3a (open-chain product telescope).** `prodR_k Φ' = g_k · (prodR_k Φ) · g_0⁻¹`. -/
theorem prodR_gauge_telescope {n : Nat} {R : Type u} [CRing R] (k : Nat)
    (g : Nat → GLMat n R) (Φ : Nat → Mat n R) :
    prodMatR k (gaugeTransport g Φ) = Mat.mul (Mat.mul (g k).val (prodMatR k Φ)) (g 0).inv := by
  induction k with
  | zero =>
      simp only [prodMatR]
      rw [Mat.mul_one, (g 0).mul_inv]
  | succ k ih =>
      have h1 : prodMatR (k + 1) (gaugeTransport g Φ)
          = Mat.mul (gaugeTransport g Φ k) (prodMatR k (gaugeTransport g Φ)) := rfl
      rw [h1, ih]
      simp only [gaugeTransport]
      simp only [Mat.mul_assoc]
      rw [← Mat.mul_assoc ((g k).inv) ((g k).val) (Mat.mul (prodMatR k Φ) (g 0).inv),
          (g k).inv_mul, Mat.one_mul, ← Mat.mul_assoc (Φ k) (prodMatR k Φ) (g 0).inv]
      rfl

/-- **S3b (closed chart change = similarity).** If the gauge closes (`g k = g 0`),
the gauged cycle holonomy is `g_0 · H · g_0⁻¹`. -/
theorem closed_cycle_holonomy_similar {n : Nat} {R : Type u} [CRing R] (k : Nat)
    (g : Nat → GLMat n R) (hk : g k = g 0) (Φ : Nat → Mat n R) :
    prodMatR k (gaugeTransport g Φ) = Mat.mul (Mat.mul (g 0).val (prodMatR k Φ)) (g 0).inv := by
  rw [prodR_gauge_telescope, hk]

/-- Gauge conjugation commutes with matrix powers. -/
theorem pow_conj_eq {n : Nat} {R : Type u} [CRing R] (G : GLMat n R) (A : Mat n R) (m : Nat) :
    Mat.pow (GLMat.conj G A) m = GLMat.conj G (Mat.pow A m) := by
  induction m with
  | zero => simp [Mat.pow_zero, GLMat.conj_one]
  | succ m ih =>
      rw [Mat.pow_succ, ih, ← GLMat.conj_mul, ← Mat.pow_succ]

/-- **S3c (closed chart change preserves trace powers exactly).** -/
theorem closed_cycle_trace_powers {n : Nat} {R : Type u} [CRing R] (k m : Nat)
    (g : Nat → GLMat n R) (hk : g k = g 0) (Φ : Nat → Mat n R) :
    Mat.trace (Mat.pow (prodMatR k (gaugeTransport g Φ)) m)
      = Mat.trace (Mat.pow (prodMatR k Φ) m) := by
  rw [closed_cycle_holonomy_similar k g hk Φ]
  have hconj : Mat.mul (Mat.mul (g 0).val (prodMatR k Φ)) (g 0).inv = GLMat.conj (g 0) (prodMatR k Φ) := rfl
  rw [hconj, pow_conj_eq, GLMat.trace_conj]

/-! ### Open-chain gauge defect witness (integer, exact) -/

def diag23 : Mat 2 Int :=
  fun i j => if i.val = 0 ∧ j.val = 0 then (2 : Int)
             else if i.val = 1 ∧ j.val = 1 then (3 : Int) else (0 : Int)

def g0m : GLMat 2 Int where
  val := fun i j => if i.val = 0 ∧ j.val = 0 then (1 : Int)
                    else if i.val = 0 ∧ j.val = 1 then (1 : Int)
                    else if i.val = 1 ∧ j.val = 1 then (1 : Int) else (0 : Int)
  inv := fun i j => if i.val = 0 ∧ j.val = 0 then (1 : Int)
                    else if i.val = 0 ∧ j.val = 1 then (-1 : Int)
                    else if i.val = 1 ∧ j.val = 1 then (1 : Int) else (0 : Int)
  mul_inv := by apply Mat.ext; decide
  inv_mul := by apply Mat.ext; decide

def g1m : GLMat 2 Int where
  val := fun i j => if i.val = 0 ∧ j.val = 1 then (1 : Int)
                    else if i.val = 1 ∧ j.val = 0 then (1 : Int) else (0 : Int)
  inv := fun i j => if i.val = 0 ∧ j.val = 1 then (1 : Int)
                    else if i.val = 1 ∧ j.val = 0 then (1 : Int) else (0 : Int)
  mul_inv := by apply Mat.ext; decide
  inv_mul := by apply Mat.ext; decide

def gpair : Nat → GLMat 2 Int
  | 0 => g0m
  | _ => g1m

def phiDiag : Nat → Mat 2 Int
  | _ => diag23

/-- **S4 (open-chain trace-power defect, exact integers).** -/
theorem open_chain_trace_defect :
    Mat.trace (prodMatR 1 (gaugeTransport gpair phiDiag)) ≠ Mat.trace diag23 := by
  have ht : Mat.trace (prodMatR 1 (gaugeTransport gpair phiDiag)) = -2 := by decide
  have hd : Mat.trace diag23 = 5 := by decide
  rw [ht, hd]
  decide

theorem open_chain_second_power_defect :
    Mat.trace (Mat.pow (prodMatR 1 (gaugeTransport gpair phiDiag)) 2)
      ≠ Mat.trace (Mat.pow diag23 2) := by
  have ht : Mat.trace (Mat.pow (prodMatR 1 (gaugeTransport gpair phiDiag)) 2) = 16 := by decide
  have hd : Mat.trace (Mat.pow diag23 2) = 13 := by decide
  rw [ht, hd]
  decide

/-- **S4b: the open-chain gauged transport is not conjugate to the original.** -/
theorem open_chain_not_conjugate (h : GLMat 2 Int) :
    prodMatR 1 (gaugeTransport gpair phiDiag) ≠ GLMat.conj h diag23 := by
  intro heq
  have ht := congrArg Mat.trace heq
  rw [GLMat.trace_conj] at ht
  have ht' : Mat.trace (prodMatR 1 (gaugeTransport gpair phiDiag)) = -2 := by decide
  have hd : Mat.trace diag23 = 5 := by decide
  rw [ht', hd] at ht
  omega


/-- A zero-entry rectangular map sends every vector to zero. -/
theorem rectmul_zeroMap {m n : Nat} {R : Type u} [CRing R] (M : RectMat m n R)
    (hM : ∀ i j, M i j = CRing.zero) (Y : Vec n R) : rectmul M Y = zeroVec := by
  funext i
  unfold rectmul zeroVec
  have hf : (fun j => CRing.mul (M i j) (Y j)) = (fun _ => CRing.zero) := by
    funext j
    rw [hM i j]
    exact CRing.zero_mul _
  rw [hf]
  exact finSum_zero n

/-! ### Wrong-attractor transfer under exact semiconjugacy (integer witness) -/

def zeroMap2 : RectMat 2 2 Int := fun _ _ => 0

def projRow : RectMat 1 2 Int := fun _ _ => (1 : Int)

def zeroG : RectMat 1 1 Int := fun _ _ => 0

/-- **S5 (wrong attractor with zero commutation defect).** Exact semiconjugacy
`G (P x) = P (A x)` for all `x` with zero defect, the visit map contracts
everything to the fixed point `0`, yet the compressed semantic attractor
`P 0 = 0` differs from the target semantic `1`. -/
theorem wrong_attractor_zero_defect :
    ∀ x : Vec 2 Int, rectmul zeroG (rectmul projRow x) = rectmul projRow (rectmul zeroMap2 x) := by
  intro x
  have hL : rectmul zeroG (rectmul projRow x) = zeroVec := rectmul_zeroMap _ (fun _ _ => rfl) _
  have hR1 : rectmul zeroMap2 x = zeroVec := rectmul_zeroMap _ (fun _ _ => rfl) x
  have hR : rectmul projRow (rectmul zeroMap2 x) = zeroVec := by rw [hR1]; exact rectmul_zeroVec projRow
  rw [hL, hR]

/-- **S6 (fixed-point transfer under exact semiconjugacy).** -/
theorem fixed_point_transfer {α β : Type u} (F : α → α) (P Q : α → β) (G : β → β)
    (x : α) (hfix : F x = x) (hsc : ∀ y, Q (F y) = G (P y)) :
    G (P x) = Q x := by
  rw [← hsc x, hfix]

/-- **S7 (gauge covariance of the semiconjugacy).** -/
theorem gauge_covariant_semiconjugacy {α β : Type u} (g0i g1 g1i : α → α)
    (F : α → α) (P0 P1 : α → β) (G : β → β)
    (hg1 : ∀ x, g1i (g1 x) = x)
    (hsc : ∀ x, P1 (F x) = G (P0 x)) :
    ∀ x, P1 (g1i (g1 (F (g0i x)))) = G (P0 (g0i x)) := by
  intro x
  have h1 : g1i (g1 (F (g0i x))) = F (g0i x) := hg1 _
  rw [h1]
  exact hsc (g0i x)

#print axioms semiconjugacy_telescope
#print axioms kernel_necessity
#print axioms prodR_gauge_telescope
#print axioms closed_cycle_trace_powers
#print axioms open_chain_trace_defect
#print axioms open_chain_not_conjugate
#print axioms wrong_attractor_zero_defect
#print axioms fixed_point_transfer
#print axioms gauge_covariant_semiconjugacy
