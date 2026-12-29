/-
  NK-PCURVATURE-GLN-01: Grothendieck-Katz p-Curvature & Anabelian Covering-Tower
  Obstructions for Perspectival Cohomology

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

end GLMat

/-! ## Section 1: Discrete Connection & Grothendieck-Katz p-Curvature Calculus -/

section DiscretePCurvature

variable {n : Nat} {R : Type u} [CRing R]

/--
Discrete Grothendieck-Katz `p`-curvature comparing `p`-iterated transport `Phi^p`
against the `p`-step reference transport `Phi_p`:
  `Psi_p(Phi, Phi_p) = Phi^p - Phi_p`.
Direct discrete counterpart to `GrothendieckKatz.Connection.pCurvature`
(`(C.nabla D)^[p] - C.nabla D'`) in `constantterm/gln`.
-/
def pCurvature (p : Nat) (Phi Phi_p : Mat n R) : Mat n R :=
  Mat.sub (Mat.pow Phi p) Phi_p

/--
Unital `p`-curvature `Psi_p^(1)(Phi) = Phi^p - I` testing whether `Phi` trivializes
(closes to the identity) after `p` recurrent visits (cyclic cover of order dividing `p`).
-/
def unitalPCurvature (p : Nat) (Phi : Mat n R) : Mat n R :=
  pCurvature p Phi Mat.one

/--
Frobenius / orbit-stabilization defect `Delta_p(Phi) = Phi^p - Phi`.
-/
def frobeniusDefect (p : Nat) (Phi : Mat n R) : Mat n R :=
  pCurvature p Phi Phi

/-- Ordered path holonomy `Phi_{k-1} * ... * Phi_0` along a `k`-step visit chain. -/
def pathHolonomy : {k : Nat} → (Fin k → Mat n R) → Mat n R
  | 0, _ => Mat.one
  | k + 1, Phi => Mat.mul (Phi (Fin.last k)) (pathHolonomy (fun i : Fin k => Phi i.castSucc))

/-- Vertex-wise gauge transformation `Phi'_i = g_{i+1} * Phi_i * g_i⁻¹` along a `k`-step chain. -/
def gaugePath {k : Nat} (g : Fin (k + 1) → GLMat n R) (Phi : Fin k → Mat n R) :
    Fin k → Mat n R :=
  fun i => Mat.mul (Mat.mul (g i.succ).val (Phi i)) (g i.castSucc).inv

theorem pathHolonomy_gauge {k : Nat} (g : Fin (k + 1) → GLMat n R) (Phi : Fin k → Mat n R) :
    pathHolonomy (gaugePath g Phi) =
      Mat.mul (Mat.mul (g (Fin.last k)).val (pathHolonomy Phi)) (g ⟨0, Nat.succ_pos k⟩).inv := by
  induction k with
  | zero =>
    simp only [pathHolonomy, Mat.mul_one]
    exact (g ⟨0, Nat.succ_pos 0⟩).mul_inv.symm
  | succ k ih =>
    simp only [pathHolonomy]
    let gPrev : Fin (k + 1) → GLMat n R := fun i => g i.castSucc
    let phiPrev : Fin k → Mat n R := fun i => Phi i.castSucc
    have hstep : (fun i : Fin k => gaugePath g Phi i.castSucc) = gaugePath gPrev phiPrev := by
      funext i
      unfold gaugePath gPrev phiPrev
      have hsucc : (i.castSucc).succ = i.succ.castSucc := by
        apply Fin.ext; rfl
      rw [hsucc]
    rw [hstep, ih gPrev phiPrev]
    have h0 : gPrev ⟨0, Nat.succ_pos k⟩ = g ⟨0, Nat.succ_pos (k + 1)⟩ := rfl
    have hlast : gPrev (Fin.last k) = g (Fin.last k).castSucc := rfl
    have hlastSucc : (Fin.last k).succ = Fin.last (k + 1) := by
      apply Fin.ext; rfl
    rw [h0, hlast]
    unfold gaugePath
    rw [hlastSucc]
    let A := Mat.mul (g (Fin.last (k + 1))).val (Phi (Fin.last k))
    let Ginv := (g (Fin.last k).castSucc).inv
    let Gval := (g (Fin.last k).castSucc).val
    let H := pathHolonomy phiPrev
    let G0inv := (g ⟨0, Nat.succ_pos (k + 1)⟩).inv
    change Mat.mul (Mat.mul A Ginv) (Mat.mul (Mat.mul Gval H) G0inv) =
           Mat.mul (Mat.mul (g (Fin.last (k + 1))).val (Mat.mul (Phi (Fin.last k)) H)) G0inv
    calc Mat.mul (Mat.mul A Ginv) (Mat.mul (Mat.mul Gval H) G0inv)
        = Mat.mul (Mat.mul (Mat.mul A Ginv) (Mat.mul Gval H)) G0inv :=
            (Mat.mul_assoc (Mat.mul A Ginv) (Mat.mul Gval H) G0inv).symm
      _ = Mat.mul (Mat.mul A (Mat.mul Ginv (Mat.mul Gval H))) G0inv := by
            rw [Mat.mul_assoc A Ginv (Mat.mul Gval H)]
      _ = Mat.mul (Mat.mul A (Mat.mul (Mat.mul Ginv Gval) H)) G0inv := by
            rw [← Mat.mul_assoc Ginv Gval H]
      _ = Mat.mul (Mat.mul A H) G0inv := by
            rw [(g (Fin.last k).castSucc).inv_mul, Mat.one_mul]
      _ = Mat.mul (Mat.mul (g (Fin.last (k + 1))).val (Mat.mul (Phi (Fin.last k)) H)) G0inv := by
            rw [Mat.mul_assoc (g (Fin.last (k + 1))).val (Phi (Fin.last k)) H]

/--
**T1 (Cycle Holonomy Gauge Equivariance):**
Under arbitrary vertex-indexed invertible chart re-parameterizations `g_0, ..., g_k`
closing at the basepoint (`g_k = g_0`), the composed cycle holonomy transforms strictly
by basepoint conjugation `g_0 * H * g_0⁻¹`.
-/
theorem T1_cycle_holonomy_gauge_equivariance {k : Nat}
    (g : Fin (k + 1) → GLMat n R) (Phi : Fin k → Mat n R)
    (hclose : g (Fin.last k) = g ⟨0, Nat.succ_pos k⟩) :
    pathHolonomy (gaugePath g Phi) = GLMat.conj (g ⟨0, Nat.succ_pos k⟩) (pathHolonomy Phi) := by
  rw [pathHolonomy_gauge, hclose]
  rfl

/--
**T2 (Exact Gauge Equivariance of Discrete p-Curvature):**
`Psi_p(G Phi G⁻¹, G Phi_p G⁻¹) = G Psi_p(Phi, Phi_p) G⁻¹`.
Generalizes `NK-COHOMOLOGY-01` P2 gauge invariance to iterated nonlinear multi-visit transport.
-/
theorem T2_pCurvature_gauge_equivariance (p : Nat) (G : GLMat n R) (Phi Phi_p : Mat n R) :
    pCurvature p (GLMat.conj G Phi) (GLMat.conj G Phi_p) =
      GLMat.conj G (pCurvature p Phi Phi_p) := by
  unfold pCurvature
  rw [GLMat.conj_pow, GLMat.conj_sub]

/--
**T3 (Exact Gauge Invariance of Vanishing p-Curvature):**
`Psi_p(G Phi G⁻¹, G Phi_p G⁻¹) = 0 ↔ Psi_p(Phi, Phi_p) = 0`.
-/
theorem T3_zero_pCurvature_gauge_invariant (p : Nat) (G : GLMat n R) (Phi Phi_p : Mat n R) :
    pCurvature p (GLMat.conj G Phi) (GLMat.conj G Phi_p) = Mat.zero ↔
      pCurvature p Phi Phi_p = Mat.zero := by
  rw [T2_pCurvature_gauge_equivariance]
  exact GLMat.conj_eq_zero_iff G (pCurvature p Phi Phi_p)

/--
**T4 (Trace Invariance of p-Curvature under Gauge Shifts):**
`tr(Psi_p(G Phi G⁻¹, G Phi_p G⁻¹)) = tr(Psi_p(Phi, Phi_p))`.
-/
theorem T4_pCurvature_trace_gauge_invariant (p : Nat) (G : GLMat n R) (Phi Phi_p : Mat n R) :
    Mat.trace (pCurvature p (GLMat.conj G Phi) (GLMat.conj G Phi_p)) =
      Mat.trace (pCurvature p Phi Phi_p) := by
  rw [T2_pCurvature_gauge_equivariance]
  exact GLMat.trace_conj G _

/--
**T5 (Functoriality of p-Curvature under Ring Homomorphisms & Modular Reduction):**
For any commutative ring homomorphism `f : R -> S` (in particular `modPHom p : Z -> Z/pZ`),
`f(Psi_p(Phi, Phi_p)) = Psi_p(f(Phi), f(Phi_p))`.
-/
theorem T5_pCurvature_map_hom {S : Type v} [CRing S] (f : CRingHom R S)
    (p : Nat) (Phi Phi_p : Mat n R) :
    Mat.mapMat f (pCurvature p Phi Phi_p) =
      pCurvature p (Mat.mapMat f Phi) (Mat.mapMat f Phi_p) := by
  unfold pCurvature
  rw [Mat.mapMat_sub, Mat.mapMat_pow]

/--
**T5b (Exact Zero p-Curvature Implies Modular Zero p-Curvature mod p):**
Integral vanishing over `Z` forces vanishing after reduction mod `p` (necessary condition
mirroring `Connection.PCurvaturesIn` / `BundleConnection.ZeroPCurvatures` in `gln`).
-/
theorem T5b_exact_zero_implies_modular_zero (p : Nat) [hp : Pos p] (Phi Phi_p : Mat n Int)
    (h : pCurvature p Phi Phi_p = Mat.zero) :
    pCurvature p (Mat.mapMat (modPHom p) Phi) (Mat.mapMat (modPHom p) Phi_p) = Mat.zero := by
  rw [← T5_pCurvature_map_hom (modPHom p), h, Mat.mapMat_zero]

/--
**T6 (Finite-Cover Trivializability Implies Vanishing Unital p-Curvature):**
If `Phi` trivializes on a finite cyclic cover of order `m` (after arbitrary invertible
gauge change `G`, `(G Phi G⁻¹)^m = I`) and `m ∣ p`, then `Psi_p^(1)(Phi) = Phi^p - I = 0`.
Discrete counterpart to the necessity direction of Grothendieck's conjecture (`IsTrivialOn -> ZeroPCurvatures`).
-/
theorem T6_finite_cover_trivial_implies_zero_unital_pCurvature (m p : Nat) (Phi : Mat n R)
    (hcov : ∃ G : GLMat n R, Mat.pow (GLMat.conj G Phi) m = Mat.one)
    (hdvd : m ∣ p) :
    unitalPCurvature p Phi = Mat.zero := by
  obtain ⟨G, hG⟩ := hcov
  obtain ⟨q, rfl⟩ := hdvd
  have hPhiM : Mat.pow Phi m = Mat.one := by
    rw [GLMat.conj_pow] at hG
    have h1 := congrArg (GLMat.conj G.symm) hG
    rw [GLMat.conj_symm_cancel, GLMat.conj_one] at h1
    exact h1
  unfold unitalPCurvature pCurvature
  rw [Mat.pow_mul, hPhiM, Mat.one_pow, Mat.sub_self]

/--
**T7 (Gauge Invariance of Finite Cyclic Cover Trivializability):**
Existence of a trivializing gauge on an `m`-sheeted cyclic cover is equivalent to `Phi^m = I`.
-/
theorem T7_gauge_conjugate_finite_order_iff (m : Nat) (Phi : Mat n R) :
    (∃ G : GLMat n R, Mat.pow (GLMat.conj G Phi) m = Mat.one) ↔
      Mat.pow Phi m = Mat.one := by
  constructor
  · intro ⟨G, hG⟩
    rw [GLMat.conj_pow] at hG
    have h1 := congrArg (GLMat.conj G.symm) hG
    rw [GLMat.conj_symm_cancel, GLMat.conj_one] at h1
    exact h1
  · intro h
    refine ⟨GLMat.id, ?_⟩
    rw [GLMat.conj_pow, h, GLMat.conj_one]

/--
**T8 (Frobenius Defect Vanishing iff Orbit Stabilization):**
`Phi^p - Phi = 0` iff the forward power orbit stabilizes modulo period `p - 1`,
i.e., `∀ k, Phi^(p + k) = Phi^(1 + k)`.
-/
theorem T8_frobenius_defect_zero_iff_orbit_stabilizes (p : Nat) (Phi : Mat n R) :
    frobeniusDefect p Phi = Mat.zero ↔ ∀ k : Nat, Mat.pow Phi (p + k) = Mat.pow Phi (1 + k) := by
  unfold frobeniusDefect pCurvature
  rw [Mat.sub_eq_zero_iff]
  constructor
  · intro h k
    rw [Mat.pow_add, Mat.pow_add, h, Mat.pow_one]
  · intro h
    have h0 := h 0
    simpa [Mat.pow_one] using h0

end DiscretePCurvature

/-! ## Section 2: Anabelian Covering-Tower Obstructions & H^1 Outer-Conjugacy Invariance -/

/-- Lightweight group in pure Lean 4 core (no Mathlib). -/
class Grp (G : Type u) where
  one : G
  mul : G → G → G
  inv : G → G
  mul_assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c)
  one_mul : ∀ a, mul one a = a
  mul_one : ∀ a, mul a one = a
  mul_inv : ∀ a, mul a (inv a) = one
  inv_mul : ∀ a, mul (inv a) a = one

/-- Group homomorphism. -/
structure GrpHom (G : Type u) (H : Type v) [Grp G] [Grp H] where
  toFun : G → H
  map_one : toFun Grp.one = Grp.one
  map_mul : ∀ a b, toFun (Grp.mul a b) = Grp.mul (toFun a) (toFun b)

namespace GrpHom

theorem map_inv {G : Type u} {H : Type v} [Grp G] [Grp H] (f : GrpHom G H) (a : G) :
    f.toFun (Grp.inv a) = Grp.inv (f.toFun a) := by
  calc f.toFun (Grp.inv a)
      = Grp.mul Grp.one (f.toFun (Grp.inv a)) := (Grp.one_mul _).symm
    _ = Grp.mul (Grp.mul (Grp.inv (f.toFun a)) (f.toFun a)) (f.toFun (Grp.inv a)) := by
          rw [Grp.inv_mul]
    _ = Grp.mul (Grp.inv (f.toFun a)) (Grp.mul (f.toFun a) (f.toFun (Grp.inv a))) :=
          Grp.mul_assoc _ _ _
    _ = Grp.mul (Grp.inv (f.toFun a)) (f.toFun (Grp.mul a (Grp.inv a))) := by
          rw [← f.map_mul]
    _ = Grp.mul (Grp.inv (f.toFun a)) Grp.one := by rw [Grp.mul_inv, f.map_one]
    _ = Grp.inv (f.toFun a) := Grp.mul_one _

end GrpHom

/--
Discrete first cohomology `H^1(N, R) = Hom_Grp(N, (R, +))`
(discrete counterpart to `MainClauses.AnabelianReciprocity.Tower.firstCohomology` in `gln`).
-/
structure DiscreteH1 (N : Type u) [Grp N] (R : Type v) [CRing R] where
  toFun : N → R
  map_mul : ∀ x y, toFun (Grp.mul x y) = CRing.add (toFun x) (toFun y)

namespace DiscreteH1

variable {N : Type u} [Grp N] {R : Type v} [CRing R]

theorem ext {f g : DiscreteH1 N R} (h : ∀ x, f.toFun x = g.toFun x) : f = g := by
  cases f; cases g
  congr
  funext x
  exact h x

/-- Pullback / conjugation action on `H^1(N, R)` along an endomorphism `alpha : N -> N`. -/
def pullback (alpha : GrpHom N N) (f : DiscreteH1 N R) : DiscreteH1 N R where
  toFun x := f.toFun (alpha.toFun x)
  map_mul x y := by rw [alpha.map_mul, f.map_mul]

/-- Ambient group conjugation `x ↦ e * x * e⁻¹` as a group endomorphism of `E`. -/
def innerConjEndo {E : Type u} [Grp E] (e : E) : GrpHom E E where
  toFun x := Grp.mul (Grp.mul e x) (Grp.inv e)
  map_one := by rw [Grp.mul_one, Grp.mul_inv]
  map_mul x y := by
    calc Grp.mul (Grp.mul e (Grp.mul x y)) (Grp.inv e)
        = Grp.mul (Grp.mul (Grp.mul e x) y) (Grp.inv e) := by rw [Grp.mul_assoc e x y]
      _ = Grp.mul (Grp.mul (Grp.mul e x) (Grp.mul Grp.one y)) (Grp.inv e) := by rw [Grp.one_mul]
      _ = Grp.mul (Grp.mul (Grp.mul e x) (Grp.mul (Grp.mul (Grp.inv e) e) y)) (Grp.inv e) := by
            rw [Grp.inv_mul]
      _ = Grp.mul (Grp.mul (Grp.mul (Grp.mul e x) (Grp.inv e)) (Grp.mul e y)) (Grp.inv e) := by
            rw [Grp.mul_assoc (Grp.inv e) e y, ← Grp.mul_assoc (Grp.mul e x) (Grp.inv e)]
      _ = Grp.mul (Grp.mul (Grp.mul e x) (Grp.inv e)) (Grp.mul (Grp.mul e y) (Grp.inv e)) :=
            Grp.mul_assoc _ _ _

/--
**T9 (Functoriality of Conjugation Action on `H^1`):**
Discrete `firstCohomologyMap` satisfies identity and contravariant composition laws:
`(e_1 * e_2)^* f = e_2^* (e_1^* f)` and `1^* f = f`.
-/
theorem T9_h1_conj_action_functorial {E : Type u} [Grp E] (e1 e2 : E) (f : DiscreteH1 E R) :
    pullback (innerConjEndo (Grp.one : E)) f = f ∧
    pullback (innerConjEndo (Grp.mul e1 e2)) f =
      pullback (innerConjEndo e2) (pullback (innerConjEndo e1) f) := by
  constructor
  · apply ext; intro x
    change f.toFun (Grp.mul (Grp.mul Grp.one x) (Grp.inv Grp.one)) = f.toFun x
    have hinv1 : Grp.inv (Grp.one : E) = Grp.one := by
      calc Grp.inv (Grp.one : E) = Grp.mul Grp.one (Grp.inv Grp.one) := (Grp.one_mul _).symm
        _ = Grp.one := Grp.mul_inv Grp.one
    rw [Grp.one_mul, hinv1, Grp.mul_one]
  · apply ext; intro x
    change f.toFun (Grp.mul (Grp.mul (Grp.mul e1 e2) x) (Grp.inv (Grp.mul e1 e2))) =
           f.toFun (Grp.mul (Grp.mul e1 (Grp.mul (Grp.mul e2 x) (Grp.inv e2))) (Grp.inv e1))
    have hinv : Grp.inv (Grp.mul e1 e2) = Grp.mul (Grp.inv e2) (Grp.inv e1) := by
      calc Grp.inv (Grp.mul e1 e2)
          = Grp.mul (Grp.inv (Grp.mul e1 e2)) Grp.one := (Grp.mul_one _).symm
        _ = Grp.mul (Grp.inv (Grp.mul e1 e2))
                    (Grp.mul (Grp.mul e1 (Grp.mul e2 (Grp.inv e2))) (Grp.inv e1)) := by
              rw [Grp.mul_inv e2, Grp.mul_one e1, Grp.mul_inv e1]
        _ = Grp.mul (Grp.mul (Grp.inv (Grp.mul e1 e2)) (Grp.mul e1 e2))
                    (Grp.mul (Grp.inv e2) (Grp.inv e1)) := by
              rw [← Grp.mul_assoc e1 e2 (Grp.inv e2),
                  Grp.mul_assoc (Grp.mul e1 e2) (Grp.inv e2) (Grp.inv e1),
                  ← Grp.mul_assoc (Grp.inv (Grp.mul e1 e2))]
        _ = Grp.mul (Grp.inv e2) (Grp.inv e1) := by rw [Grp.inv_mul, Grp.one_mul]
    rw [hinv]
    congr 1
    rw [Grp.mul_assoc e1 e2 x, Grp.mul_assoc e1 (Grp.mul e2 x),
        ← Grp.mul_assoc (Grp.mul e2 x) (Grp.inv e2) (Grp.inv e1),
        ← Grp.mul_assoc e1]

end DiscreteH1

/-- Finite-rank matrix representation of a deck/loop group `E` on `H^1` (rank `n`). -/
structure DeckRep (E : Type u) [Grp E] (n : Nat) (R : Type v) [CRing R] where
  act : E → Mat n R
  map_one : act Grp.one = Mat.one
  map_mul : ∀ a b, act (Grp.mul a b) = Mat.mul (act a) (act b)

namespace DeckRep

variable {E : Type u} [Grp E] {n : Nat} {R : Type v} [CRing R]

/-- Homology trace `tr(rho(e))` (finite-rank counterpart of `CoveringTowers.homologyTrace`). -/
def homologyTrace (rho : DeckRep E n R) (e : E) : R :=
  Mat.trace (rho.act e)

/-- Outer-conjugacy / isomorphism of covering-tower lifts (`Lift.Isomorphic` on `H^1`). -/
def LiftIso (rho1 rho2 : DeckRep E n R) : Prop :=
  ∃ G : GLMat n R, ∀ e : E, rho2.act e = GLMat.conj G (rho1.act e)

/-- Invertible value `rho(e)` in `GLMat n R` from `e` and `e⁻¹`. -/
def toGL (rho : DeckRep E n R) (e : E) : GLMat n R where
  val := rho.act e
  inv := rho.act (Grp.inv e)
  mul_inv := by rw [← rho.map_mul, Grp.mul_inv, rho.map_one]
  inv_mul := by rw [← rho.map_mul, Grp.inv_mul, rho.map_one]

/-- Pullback of a level-`k` deck representation along a tower surjection `pi : E_{k+1} -> E_k`. -/
def pullback {E' : Type w} [Grp E'] (pi : GrpHom E' E) (rho : DeckRep E n R) :
    DeckRep E' n R where
  act y := rho.act (pi.toFun y)
  map_one := by rw [pi.map_one, rho.map_one]
  map_mul a b := by rw [pi.map_mul, rho.map_mul]

/--
**T10 (Covering-Tower Lift Isomorphism Preserves `H^1` Homology Trace):**
Conjugate / isomorphic deck lifts induce identical homology traces on every element `e`.
Counterpart to `Lifting.eventuallyEq_of_similarAt` in `gln/AnabelianGeometry/CoveringTowers/LiftingMain.lean`.
-/
theorem T10_lift_iso_preserves_homology_trace (rho1 rho2 : DeckRep E n R)
    (hiso : LiftIso rho1 rho2) (e : E) :
    rho2.homologyTrace e = rho1.homologyTrace e := by
  obtain ⟨G, hG⟩ := hiso
  unfold homologyTrace
  rw [hG e]
  exact GLMat.trace_conj G (rho1.act e)

/--
**T11 (Covering-Tower Lift Isomorphism Preserves p-Curvature Equivariance & Vanishing):**
Isomorphic deck lifts share conjugate `p`-curvatures and identical vanishing sets.
-/
theorem T11_lift_iso_preserves_pCurvature (rho1 rho2 : DeckRep E n R)
    (hiso : LiftIso rho1 rho2) (p : Nat) (e : E) :
    (∃ G : GLMat n R, unitalPCurvature p (rho2.act e) = GLMat.conj G (unitalPCurvature p (rho1.act e))) ∧
    (unitalPCurvature p (rho2.act e) = Mat.zero ↔ unitalPCurvature p (rho1.act e) = Mat.zero) := by
  obtain ⟨G, hG⟩ := hiso
  have heq : unitalPCurvature p (rho2.act e) = GLMat.conj G (unitalPCurvature p (rho1.act e)) := by
    unfold unitalPCurvature
    rw [hG e]
    have h2 := T2_pCurvature_gauge_equivariance p G (rho1.act e) Mat.one
    rw [GLMat.conj_one] at h2
    exact h2
  refine ⟨⟨G, heq⟩, ?_⟩
  rw [heq]
  exact GLMat.conj_eq_zero_iff G _

/--
**T12 (Inner-Conjugacy Class-Function Invariance of Trace and Unital p-Curvature):**
For conjugate loop elements `h * e * h⁻¹` in `E`, `homologyTrace` and unital `p`-curvature
vanishing are strictly invariant.
-/
theorem T12_inner_conjugate_trace_and_pCurvature (rho : DeckRep E n R) (p : Nat) (h e : E) :
    rho.homologyTrace (Grp.mul (Grp.mul h e) (Grp.inv h)) = rho.homologyTrace e ∧
    (unitalPCurvature p (rho.act (Grp.mul (Grp.mul h e) (Grp.inv h))) = Mat.zero ↔
     unitalPCurvature p (rho.act e) = Mat.zero) := by
  have hact : rho.act (Grp.mul (Grp.mul h e) (Grp.inv h)) =
      GLMat.conj (rho.toGL h) (rho.act e) := by
    rw [rho.map_mul, rho.map_mul]
    rfl
  constructor
  · unfold homologyTrace
    rw [hact]
    exact GLMat.trace_conj (rho.toGL h) (rho.act e)
  · rw [hact]
    unfold unitalPCurvature
    have h3 := T3_zero_pCurvature_gauge_invariant p (rho.toGL h) (rho.act e) Mat.one
    rw [GLMat.conj_one] at h3
    exact h3

/--
**T13 (Covering-Tower Restriction Compatibility):**
Pulling a level-`k` deck representation back along `pi : E_{k+1} -> E_k` preserves
both `homologyTrace` and exact unital `p`-curvature at every lifted element `y`.
-/
theorem T13_tower_pullback_preserves_trace_and_pCurvature {E' : Type w} [Grp E']
    (pi : GrpHom E' E) (rho : DeckRep E n R) (p : Nat) (y : E') :
    (rho.pullback pi).homologyTrace y = rho.homologyTrace (pi.toFun y) ∧
    unitalPCurvature p ((rho.pullback pi).act y) = unitalPCurvature p (rho.act (pi.toFun y)) := by
  exact ⟨rfl, rfl⟩

end DeckRep

/-! ## Section 3: Unipotent Shear, Single-Cycle Blindness, Modular Collapse & Singular Contraction -/

section ConcreteObstructions

/--
**T14 (Closed-Form Power Law for Square-Zero Unipotent Shears):**
For any matrix `N` over any commutative ring `R` with `N * N = 0`,
`(I + N)^k = I + k • N` for all `k : Nat`.
-/
theorem T14_unipotent_shear_power_formula {n : Nat} {R : Type u} [CRing R]
    (N : Mat n R) (hN2 : Mat.mul N N = Mat.zero) :
    ∀ k : Nat, Mat.pow (Mat.add Mat.one N) k = Mat.add Mat.one (Mat.natSMul k N)
  | 0 => by
      rw [Mat.pow_zero, Mat.natSMul_zero, Mat.add_zero]
  | k + 1 => by
      rw [Mat.pow_succ, T14_unipotent_shear_power_formula N hN2 k]
      rw [Mat.mul_add, Mat.add_mul, Mat.add_mul, Mat.one_mul, Mat.one_mul, Mat.mul_one,
          Mat.natSMul_mul_left, hN2]
      have hzero : Mat.natSMul k (Mat.zero : Mat n R) = Mat.zero := by
        apply Mat.ext; intro i j; exact CRing.natMul_zero_right k
      rw [hzero, Mat.add_zero, Mat.add_assoc, Mat.natSMul_succ]

/-- Naive 1-step state-difference cochain `omega_naive(i) = s(i+1) - s(i)` on a `k`-step chain. -/
def naiveEdgeCochain {R : Type u} [CRing R] {k : Nat} (s : Fin (k + 1) → R) : Fin k → R :=
  fun i => CRing.sub (s i.succ) (s i.castSucc)

theorem naive_path_telescopes {R : Type u} [CRing R] :
    ∀ {k : Nat} (s : Fin (k + 1) → R),
      finSum (naiveEdgeCochain s) = CRing.sub (s (Fin.last k)) (s ⟨0, Nat.succ_pos k⟩)
  | 0, s => (CRing.sub_self (s ⟨0, Nat.succ_pos 0⟩)).symm
  | k + 1, s => by
      simp only [finSum]
      let sPrev : Fin (k + 1) → R := fun i => s i.castSucc
      have hprev : (fun i : Fin k => naiveEdgeCochain s i.castSucc) = naiveEdgeCochain sPrev := by
        funext i
        unfold naiveEdgeCochain sPrev
        have hsucc : (i.castSucc).succ = i.succ.castSucc := by
          apply Fin.ext; rfl
        rw [hsucc]
      rw [hprev, naive_path_telescopes sPrev]
      unfold naiveEdgeCochain sPrev
      have hlastSucc : (Fin.last k).succ = Fin.last (k + 1) := by
        apply Fin.ext; rfl
      rw [hlastSucc, CRing.add_comm]
      exact CRing.sub_add_sub _ _ _

/-- Concrete 2x2 nilpotent shear generator `E_01 = [[0, 1], [0, 0]]` over any ring `R`. -/
def shearNilp (R : Type u) [CRing R] : Mat 2 R :=
  fun i j => if i.val = 0 ∧ j.val = 1 then CRing.one else CRing.zero

/-- Concrete 2x2 unipotent shear `Phi_shear = I_2 + E_01 = [[1, 1], [0, 1]]` over `R`. -/
def shearMat (R : Type u) [CRing R] : Mat 2 R :=
  Mat.add Mat.one (shearNilp R)

theorem shearNilp_sq (R : Type u) [CRing R] :
    Mat.mul (shearNilp R) (shearNilp R) = Mat.zero := by
  apply Mat.ext; intro i j
  change CRing.add
      (CRing.add CRing.zero
        (CRing.mul (if i.val = 0 ∧ (0 : Nat) = 1 then (CRing.one : R) else CRing.zero)
                   (if (0 : Nat) = 0 ∧ j.val = 1 then (CRing.one : R) else CRing.zero)))
      (CRing.mul (if i.val = 0 ∧ (1 : Nat) = 1 then (CRing.one : R) else CRing.zero)
                 (if (1 : Nat) = 0 ∧ j.val = 1 then (CRing.one : R) else CRing.zero)) =
    CRing.zero
  simp [CRing.zero_mul, CRing.mul_zero, CRing.add_zero]

theorem shearMat_pow {R : Type u} [CRing R] (k : Nat) :
    Mat.pow (shearMat R) k = Mat.add Mat.one (Mat.natSMul k (shearNilp R)) :=
  T14_unipotent_shear_power_formula (shearNilp R) (shearNilp_sq R) k

theorem shearMat_unitalPCurv {R : Type u} [CRing R] (p : Nat) :
    unitalPCurvature p (shearMat R) = Mat.natSMul p (shearNilp R) := by
  unfold unitalPCurvature pCurvature
  rw [shearMat_pow, Mat.add_sub_cancel_left]

theorem shearMat_trace_pow_int (k : Nat) :
    Mat.trace (Mat.pow (shearMat Int) k) = Mat.trace (Mat.one : Mat 2 Int) := by
  rw [shearMat_pow]
  rw [Mat.trace_add]
  have htr : Mat.trace (Mat.natSMul k (shearNilp Int)) = (0 : Int) := by
    change CRing.add (CRing.add (0 : Int) (CRing.natMul k (0 : Int))) (CRing.natMul k (0 : Int)) = 0
    rw [int_natMul_eq]
    change (0 : Int) + (k : Int) * 0 + (k : Int) * 0 = 0
    omega
  rw [htr]
  exact CRing.add_zero _

/--
**T15 (Single-Cycle Blindness vs Unipotent p-Curvature Separation):**
On any closed cycle of length `k`:
  (1) Every naive 1-step coboundary sums identically to `0` (`s_k = s_0`);
  (2) The unipotent shear `Phi_shear` has identical power traces to `I_2` (`tr(Phi^p) = tr(I_2) = 2`);
  (3) Yet for EVERY `p >= 1`, `unitalPCurvature p (shearMat Int) ≠ 0`, proving `Phi_shear`
      has non-trivializable infinite monodromy over `Z` (no finite cyclic cover trivializes it).
-/
theorem T15_single_cycle_blindness_vs_unipotent_pCurvature {k : Nat}
    (s : Fin (k + 1) → Int) (hclose : s (Fin.last k) = s ⟨0, Nat.succ_pos k⟩)
    (p : Nat) (hp : 0 < p) :
    finSum (naiveEdgeCochain s) = 0 ∧
    Mat.trace (Mat.pow (shearMat Int) p) = Mat.trace (Mat.one : Mat 2 Int) ∧
    unitalPCurvature p (shearMat Int) ≠ Mat.zero := by
  refine ⟨?_, shearMat_trace_pow_int p, ?_⟩
  · rw [naive_path_telescopes, hclose]
    exact CRing.sub_self _
  · intro hzero
    rw [shearMat_unitalPCurv] at hzero
    have h01 := congrFun (congrFun hzero ⟨0, by decide⟩) ⟨1, by decide⟩
    change CRing.natMul p (1 : Int) = (0 : Int) at h01
    rw [int_natMul_eq] at h01
    omega

/--
**T16b (General Characteristic-p Unipotent Collapse):**
In ANY dimension `n` and for ANY modulus `p > 0`, every square-zero unipotent shear
`I + N` over `Z/pZ` has identically zero unital `p`-curvature `(I + N)^p - I = 0`.
-/
theorem T16b_char_p_unipotent_collapse_general (n p : Nat) [hp : Pos p]
    (N : Mat n (ZMod p)) (hN2 : Mat.mul N N = Mat.zero) :
    unitalPCurvature p (Mat.add Mat.one N) = Mat.zero := by
  unfold unitalPCurvature pCurvature
  rw [T14_unipotent_shear_power_formula N hN2 p, Mat.add_sub_cancel_left]
  apply Mat.ext; intro i j
  exact zmod_natMul_char p (N i j)

theorem mapMat_modP_shearMat (p : Nat) [hp : Pos p] :
    Mat.mapMat (modPHom p) (shearMat Int) = shearMat (ZMod p) := by
  apply Mat.ext; intro i j
  unfold shearMat shearNilp Mat.mapMat Mat.add Mat.one
  dsimp only
  rw [(modPHom p).map_add]
  congr 1
  · split
    · exact (modPHom p).map_one
    · exact (modPHom p).map_zero
  · split
    · exact (modPHom p).map_one
    · exact (modPHom p).map_zero

/--
**T16 (Modular Monodromy Collapse at Resonant Step `p` vs Coprime Preservation at Step `q`):**
Reducing the infinite-monodromy integer shear `Phi_shear` modulo `p > 1`:
  (1) Resonant modular collapse: `Psi_p^(1)(Phi_shear mod p) = 0` in `Mat 2 (Z/pZ)`;
  (2) Exact coprime criterion: `Psi_q^(1)(Phi_shear mod p) = 0 ↔ p ∣ q`;
      hence every step `q` not divisible by `p` preserves non-zero modular `p`-curvature!
-/
theorem T16_modular_collapse_vs_coprime_preservation (p : Nat) [hp : Pos p] (hp1 : 1 < p) (q : Nat) :
    unitalPCurvature p (Mat.mapMat (modPHom p) (shearMat Int)) = Mat.zero ∧
    (unitalPCurvature q (Mat.mapMat (modPHom p) (shearMat Int)) = Mat.zero ↔ p ∣ q) := by
  rw [mapMat_modP_shearMat p]
  constructor
  · exact T16b_char_p_unipotent_collapse_general 2 p (shearNilp (ZMod p)) (shearNilp_sq (ZMod p))
  · rw [shearMat_unitalPCurv]
    constructor
    · intro hzero
      have h01 := congrFun (congrFun hzero ⟨0, by decide⟩) ⟨1, by decide⟩
      have hval := congrArg Fin.val h01
      change (CRing.natMul q (CRing.one : ZMod p)).val = 0 at hval
      rw [zmod_natMul_val] at hval
      have hone : (CRing.one : ZMod p).val = 1 := Nat.mod_eq_of_lt hp1
      rw [hone, Nat.mul_one] at hval
      exact Nat.dvd_of_mod_eq_zero hval
    · intro hdvd
      obtain ⟨k, rfl⟩ := hdvd
      apply Mat.ext; intro i j
      apply Fin.ext
      change (CRing.natMul (p * k) (shearNilp (ZMod p) i j)).val = 0
      rw [zmod_natMul_val, Nat.mul_assoc]
      exact Nat.mul_mod_right p _

/-- Concrete order-4 integer rotation `[[0, -1], [1, 0]]` representing a 4-sheeted finite cover. -/
def rot4Int : Mat 2 Int :=
  fun i j =>
    if i.val = 0 ∧ j.val = 1 then (-1 : Int)
    else if i.val = 1 ∧ j.val = 0 then (1 : Int)
    else (0 : Int)

theorem rot4Int_sq_ne_one : Mat.pow rot4Int 2 ≠ Mat.one := by
  intro h
  have h00 := congrFun (congrFun h ⟨0, by decide⟩) ⟨0, by decide⟩
  have heval : Mat.pow rot4Int 2 ⟨0, by decide⟩ ⟨0, by decide⟩ = (-1 : Int) := by
    decide
  rw [heval] at h00
  have hone : (Mat.one : Mat 2 Int) ⟨0, by decide⟩ ⟨0, by decide⟩ = (1 : Int) := rfl
  rw [hone] at h00
  omega

theorem rot4Int_pow4_eq_one : Mat.pow rot4Int 4 = Mat.one := by
  apply Mat.ext; intro i j
  match i, j with
  | ⟨0, _⟩, ⟨0, _⟩ => rfl
  | ⟨0, _⟩, ⟨1, _⟩ => rfl
  | ⟨1, _⟩, ⟨0, _⟩ => rfl
  | ⟨1, _⟩, ⟨1, _⟩ => rfl

theorem rot4Int_unital2 :
    unitalPCurvature 2 rot4Int = fun i j => if i = j then (-2 : Int) else (0 : Int) := by
  apply Mat.ext; intro i j
  match i, j with
  | ⟨0, _⟩, ⟨0, _⟩ => rfl
  | ⟨0, _⟩, ⟨1, _⟩ => rfl
  | ⟨1, _⟩, ⟨0, _⟩ => rfl
  | ⟨1, _⟩, ⟨1, _⟩ => rfl

/--
**T17 (Finite-Order Cyclic Cover Trivialization & Modular Order Collapse vs Preservation):**
For the concrete 4-sheeted cover transport `rot4Int = [[0, -1], [1, 0]]`:
  (1) Over `Z`, `Psi_2^(1)(rot4Int) ≠ 0`, while `Psi_p^(1)(rot4Int) = 0` for every `4 ∣ p`;
  (2) Modulo `2` (`Z/2Z`), order collapses `4 -> 2`: `Psi_2^(1)(rot4Int mod 2) = 0`;
  (3) Modulo `3` (`Z/3Z`), order `4` is preserved: `Psi_2^(1)(rot4Int mod 3) ≠ 0` and
      `Psi_4^(1)(rot4Int mod 3) = 0`.
-/
theorem T17_finite_order_rotation_cover_and_mod_reduction (p : Nat) (h4 : 4 ∣ p) :
    unitalPCurvature 2 rot4Int ≠ Mat.zero ∧
    unitalPCurvature p rot4Int = Mat.zero ∧
    unitalPCurvature 2 (Mat.mapMat (modPHom 2) rot4Int) = Mat.zero ∧
    unitalPCurvature 2 (Mat.mapMat (modPHom 3) rot4Int) ≠ Mat.zero ∧
    unitalPCurvature 4 (Mat.mapMat (modPHom 3) rot4Int) = Mat.zero := by
  have h4zero : unitalPCurvature 4 rot4Int = Mat.zero :=
    T6_finite_cover_trivial_implies_zero_unital_pCurvature 4 4 rot4Int
      ((T7_gauge_conjugate_finite_order_iff 4 rot4Int).mpr rot4Int_pow4_eq_one) (Nat.dvd_refl 4)
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · intro h
    exact rot4Int_sq_ne_one ((Mat.sub_eq_zero_iff _ _).mp h)
  · exact T6_finite_cover_trivial_implies_zero_unital_pCurvature 4 p rot4Int
      ((T7_gauge_conjugate_finite_order_iff 4 rot4Int).mpr rot4Int_pow4_eq_one) h4
  · unfold unitalPCurvature
    rw [← Mat.mapMat_one (modPHom 2), ← T5_pCurvature_map_hom (modPHom 2)]
    change Mat.mapMat (modPHom 2) (unitalPCurvature 2 rot4Int) = Mat.zero
    rw [rot4Int_unital2]
    apply Mat.ext; intro i j
    unfold Mat.mapMat
    by_cases hij : i = j
    · subst hij
      change (modPHom 2).toFun (if i = i then (-2 : Int) else 0) = CRing.zero
      simp
      rfl
    · change (modPHom 2).toFun (if i = j then (-2 : Int) else 0) = CRing.zero
      simp [hij]
      exact (modPHom 2).map_zero
  · intro h
    unfold unitalPCurvature at h
    rw [← Mat.mapMat_one (modPHom 3), ← T5_pCurvature_map_hom (modPHom 3)] at h
    change Mat.mapMat (modPHom 3) (unitalPCurvature 2 rot4Int) = Mat.zero at h
    rw [rot4Int_unital2] at h
    have h00 := congrFun (congrFun h ⟨0, by decide⟩) ⟨0, by decide⟩
    have hval := congrArg Fin.val h00
    change ((-2 : Int) % (3 : Int)).toNat = 0 at hval
    omega
  · unfold unitalPCurvature
    rw [← Mat.mapMat_one (modPHom 3), ← T5_pCurvature_map_hom (modPHom 3) 4 rot4Int Mat.one]
    change Mat.mapMat (modPHom 3) (unitalPCurvature 4 rot4Int) = Mat.zero
    rw [h4zero, Mat.mapMat_zero]

/-- Concrete singular rank-1 projection `[[1, 0], [0, 0]]` modeling dark-fiber collapse (`sigma_min -> 0`). -/
def singularProjInt : Mat 2 Int :=
  fun i j => if i.val = 0 ∧ j.val = 0 then (1 : Int) else (0 : Int)

theorem singularProjInt_sq : Mat.mul singularProjInt singularProjInt = singularProjInt := by
  apply Mat.ext; intro i j
  match i, j with
  | ⟨0, _⟩, ⟨0, _⟩ => rfl
  | ⟨0, _⟩, ⟨1, _⟩ => rfl
  | ⟨1, _⟩, ⟨0, _⟩ => rfl
  | ⟨1, _⟩, ⟨1, _⟩ => rfl

theorem singularProjInt_pow_succ (k : Nat) :
    Mat.pow singularProjInt (k + 1) = singularProjInt := by
  induction k with
  | zero => exact Mat.pow_one singularProjInt
  | succ k ih =>
      rw [Mat.pow_succ, ih, singularProjInt_sq]

/--
**T18 (Singular Contraction Separation: Frobenius Stabilization vs Non-Zero Unital p-Curvature):**
For the singular dark-fiber projection `Phi_sing = [[1, 0], [0, 0]]`, for every `p >= 1`:
  (1) Its Frobenius orbit stabilizes identically: `frobeniusDefect p Phi_sing = Phi^p - Phi = 0`;
  (2) Yet its unital `p`-curvature NEVER vanishes: `unitalPCurvature p Phi_sing = Phi^p - I ≠ 0`.
Separates singular dark-fiber collapse (Gate G5 fail) from true invertible finite-cover trivialization.
-/
theorem T18_singular_projection_stabilizes_but_nonunital (p : Nat) (hp : 0 < p) :
    frobeniusDefect p singularProjInt = Mat.zero ∧
    unitalPCurvature p singularProjInt ≠ Mat.zero := by
  obtain ⟨k, rfl⟩ := Nat.exists_eq_succ_of_ne_zero (Nat.ne_of_gt hp)
  constructor
  · unfold frobeniusDefect pCurvature
    rw [singularProjInt_pow_succ, Mat.sub_self]
  · intro hzero
    unfold unitalPCurvature pCurvature at hzero
    rw [singularProjInt_pow_succ] at hzero
    have h11 := congrFun (congrFun hzero ⟨1, by decide⟩) ⟨1, by decide⟩
    have hne : Mat.sub singularProjInt Mat.one ⟨1, by decide⟩ ⟨1, by decide⟩ ≠
        (Mat.zero : Mat 2 Int) ⟨1, by decide⟩ ⟨1, by decide⟩ := by
      decide
    exact hne h11

end ConcreteObstructions

/-! ## Axiom Audit (All 20 Verified Theorems) -/

#print axioms T1_cycle_holonomy_gauge_equivariance
#print axioms T2_pCurvature_gauge_equivariance
#print axioms T3_zero_pCurvature_gauge_invariant
#print axioms T4_pCurvature_trace_gauge_invariant
#print axioms T5_pCurvature_map_hom
#print axioms T5b_exact_zero_implies_modular_zero
#print axioms T6_finite_cover_trivial_implies_zero_unital_pCurvature
#print axioms T7_gauge_conjugate_finite_order_iff
#print axioms T8_frobenius_defect_zero_iff_orbit_stabilizes
#print axioms DiscreteH1.T9_h1_conj_action_functorial
#print axioms DeckRep.T10_lift_iso_preserves_homology_trace
#print axioms DeckRep.T11_lift_iso_preserves_pCurvature
#print axioms DeckRep.T12_inner_conjugate_trace_and_pCurvature
#print axioms DeckRep.T13_tower_pullback_preserves_trace_and_pCurvature
#print axioms T14_unipotent_shear_power_formula
#print axioms T15_single_cycle_blindness_vs_unipotent_pCurvature
#print axioms T16_modular_collapse_vs_coprime_preservation
#print axioms T16b_char_p_unipotent_collapse_general
#print axioms T17_finite_order_rotation_cover_and_mod_reduction
#print axioms T18_singular_projection_stabilizes_but_nonunital

end NKPCurvature
