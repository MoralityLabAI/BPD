/-
  NTH-NEST-WIRE20-01:
  Formal Foundations for Nth-Degree Nesting Architectures & Wire-20 / Wire 2.0

  Pure standalone Lean 4.35.0 (`Init`-only, zero Mathlib dependency,
  `set_option autoImplicit false`, `-DwarningAsError=true`,
  ZERO `sorry`, ZERO `admit`, ZERO custom `axiom` declarations).

  Unifies four mathematical pillars:
    Part A — N-Level Nested Covering Towers & Discrete p-Curvature
             (`NestedTower`, `NestedPCurv`)
    Part B — Recursive N-Degree Schur-Kreiss Shear Compounding vs.
             Positive-Gate / Normal Stability & Hierarchical `TC_leaky` Early Exit
    Part C — N-Fold Harder-Narasimhan Tensor Slopes &
             N-Stage Arakelov Dark-Fiber Projection Loss
    Part D — Wire-20 (`20 B/visit`) & Wire 2.0 (`72 B/visit`) Foundations:
             Pythagorean Dark-Fiber Conservation, Zero-Extra-Matmul Woodbury,
             Nested Wrong-Basin Indistinguishability (`Nested-WBI`),
             Minimal Signed Contragredient Witness (`W_aff`),
             Direct Minimax Wave / Visit Allocation Ceiling (`TGR-OMEGA-20`),
             and Exact Byte Accounting.
-/

set_option autoImplicit false

universe u v

namespace NthNestWire20

/-! ============================================================================
    SECTION 0: Core Arithmetic, Commutative Rings, Matrices, Vectors & Rationals
    ============================================================================ -/

private theorem int_sq_nonneg (x : Int) : 0 ≤ x * x := by
  by_cases hx : 0 ≤ x
  · exact Int.mul_nonneg hx hx
  · have h := Int.mul_nonneg (show 0 ≤ -x by omega) (show 0 ≤ -x by omega)
    rw [Int.neg_mul_neg] at h
    exact h

private theorem int_mul_pair_comm (a b : Int) :
    (a * b) * (a * b) = (a * a) * (b * b) := by
  calc
    (a * b) * (a * b) = a * (b * (a * b)) := Int.mul_assoc _ _ _
    _ = a * ((a * b) * b) := by rw [Int.mul_comm b (a * b)]
    _ = a * (a * (b * b)) := by rw [Int.mul_assoc a b b]
    _ = (a * a) * (b * b) := (Int.mul_assoc _ _ _).symm

private theorem int_sq_le_sq_of_abs_le {x b : Int} (hb : 0 ≤ b)
    (hlo : -b ≤ x) (hhi : x ≤ b) : x * x ≤ b * b := by
  by_cases hx : 0 ≤ x
  · exact Int.mul_le_mul hhi hhi hx hb
  · have hnx : 0 ≤ -x := by omega
    have hnb : -x ≤ b := by omega
    have hmul : (-x) * (-x) ≤ b * b := Int.mul_le_mul hnb hnb hnx hb
    rw [Int.neg_mul_neg] at hmul
    exact hmul

private theorem int_pow_sq_eq (a : Int) : ∀ t : Nat, (a ^ t) * (a ^ t) = (a * a) ^ t
  | 0 => by simp
  | k + 1 => by
    rw [Int.pow_succ a k, Int.pow_succ (a * a) k, int_mul_pair_comm (a ^ k) a, int_pow_sq_eq a k]

private theorem int_pow_lt_pow_of_lt {a b : Int} (ha : 0 ≤ a) (hab : a < b) :
    ∀ t : Nat, 1 ≤ t → a ^ t < b ^ t := by
  intro t ht
  cases t with
  | zero => omega
  | succ k =>
    clear ht
    induction k with
    | zero =>
      rw [Int.pow_one, Int.pow_one]
      exact hab
    | succ m ih =>
      rw [Int.pow_succ a (m + 1), Int.pow_succ b (m + 1)]
      have hbm : 0 < b ^ (m + 1) := Int.pow_pos (by omega)
      have h1 : a ^ (m + 1) * a ≤ b ^ (m + 1) * a :=
        Int.mul_le_mul_of_nonneg_right (Int.le_of_lt ih) ha
      have h2 : b ^ (m + 1) * a < b ^ (m + 1) * b :=
        Int.mul_lt_mul_of_pos_left hab hbm
      omega

/-- Lightweight unital commutative ring in pure Lean 4 core. -/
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

theorem sub_eq_zero_iff (a b : R) : sub a b = zero ↔ a = b := by
  constructor
  · intro h
    apply add_right_cancel (c := neg b)
    rw [add_neg]
    exact h
  · intro h
    rw [h]
    exact sub_self b

theorem add_sub_cancel (a b : R) : sub (add a b) b = a := by
  unfold sub
  rw [add_assoc, add_neg, add_zero]

theorem add_sub_cancel_left (a b : R) : sub (add a b) a = b := by
  rw [add_comm, add_sub_cancel]

theorem sub_add_cancel (a b : R) : add (sub a b) b = a := by
  unfold sub
  rw [add_assoc, neg_add, add_zero]

theorem add_sub_add_right (a b c : R) : sub (add a c) (add b c) = sub a b := by
  unfold sub
  rw [neg_add_rev]
  calc add (add a c) (add (neg b) (neg c))
      = add a (add c (add (neg b) (neg c))) := add_assoc _ _ _
    _ = add a (add (add (neg b) (neg c)) c) := by rw [add_comm c]
    _ = add a (add (neg b) (add (neg c) c)) := by rw [add_assoc (neg b)]
    _ = add a (add (neg b) zero) := by rw [neg_add]
    _ = add a (neg b) := by rw [add_zero]

/-- Natural-number scalar multiplication in any commutative ring. -/
def natMul : Nat → R → R
  | 0, _ => zero
  | k + 1, x => add (natMul k x) x

theorem natMul_zero_right : ∀ k : Nat, natMul k (zero : R) = zero
  | 0 => rfl
  | k + 1 => by simp [natMul, natMul_zero_right k, add_zero]

end CRing

/-- Unital commutative ring homomorphism. -/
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

end CRingHom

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

private theorem int_natMul_eq (k : Nat) (x : Int) : CRing.natMul k x = (k : Int) * x := by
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

private theorem zmod_natMul_val (p : Nat) [hp : Pos p] (k : Nat) (x : ZMod p) :
    (CRing.natMul k x).val = (k * x.val) % p := by
  induction k with
  | zero =>
    change (0 : Nat) = (0 * x.val) % p
    simp
  | succ k ih =>
    change ((CRing.natMul k x).val + x.val) % p = ((k + 1) * x.val) % p
    rw [ih, Nat.mod_add_mod, Nat.succ_mul]

private theorem zmod_natMul_char (p : Nat) [hp : Pos p] (x : ZMod p) :
    CRing.natMul p x = CRing.zero := by
  apply Fin.ext
  rw [zmod_natMul_val]
  change (p * x.val) % p = 0
  exact Nat.mul_mod_right p x.val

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
    have hcast : ((1 % p : Nat) : Int) = ((1 : Nat) : Int) % (p : Int) := rfl
    rw [← hcast]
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
      have hm : ((((a % (p : Int)).toNat + (b % (p : Int)).toNat) % p : Nat) : Int) =
          (((a % (p : Int)).toNat + (b % (p : Int)).toNat : Nat) : Int) % (p : Int) := rfl
      have hadd : (((a % (p : Int)).toNat + (b % (p : Int)).toNat : Nat) : Int) =
          ((a % (p : Int)).toNat : Int) + ((b % (p : Int)).toNat : Int) := rfl
      rw [hab, hm, hadd, ha, hb, ← Int.add_emod]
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
      have hm : ((((a % (p : Int)).toNat * (b % (p : Int)).toNat) % p : Nat) : Int) =
          (((a % (p : Int)).toNat * (b % (p : Int)).toNat : Nat) : Int) % (p : Int) := rfl
      have hmul : (((a % (p : Int)).toNat * (b % (p : Int)).toNat : Nat) : Int) =
          ((a % (p : Int)).toNat : Int) * ((b % (p : Int)).toNat : Int) := rfl
      rw [hab, hm, hmul, ha, hb, ← Int.mul_emod]
    exact Int.ofNat.inj hcast

/-! ### Finite Sums over `Fin n` -/

def finSum {R : Type u} [CRing R] : {n : Nat} → (Fin n → R) → R
  | 0, _ => CRing.zero
  | n + 1, f => CRing.add (finSum (fun i : Fin n => f i.castSucc)) (f (Fin.last n))

section FinSum

variable {R : Type u} [CRing R]

private theorem finSum_congr {n : Nat} {f g : Fin n → R} (h : ∀ i, f i = g i) :
    finSum f = finSum g := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [finSum]
    rw [ih (fun i => h i.castSucc), h (Fin.last n)]

private theorem finSum_zero (n : Nat) : finSum (fun _ : Fin n => (CRing.zero : R)) = CRing.zero := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [finSum, ih, CRing.add_zero]

private theorem finSum_add {n : Nat} (f g : Fin n → R) :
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

private theorem finSum_neg {n : Nat} (f : Fin n → R) :
    finSum (fun i => CRing.neg (f i)) = CRing.neg (finSum f) := by
  induction n with
  | zero => exact CRing.neg_zero.symm
  | succ n ih => simp only [finSum, ih, CRing.neg_add_rev]

private theorem finSum_sub {n : Nat} (f g : Fin n → R) :
    finSum (fun i => CRing.sub (f i) (g i)) = CRing.sub (finSum f) (finSum g) := by
  unfold CRing.sub
  rw [finSum_add, finSum_neg]

private theorem finSum_mul_left {n : Nat} (c : R) (f : Fin n → R) :
    CRing.mul c (finSum f) = finSum (fun i => CRing.mul c (f i)) := by
  induction n with
  | zero => exact CRing.mul_zero c
  | succ n ih => simp only [finSum, CRing.left_distrib, ih]

private theorem finSum_mul_right {n : Nat} (f : Fin n → R) (c : R) :
    CRing.mul (finSum f) c = finSum (fun i => CRing.mul (f i) c) := by
  induction n with
  | zero => exact CRing.zero_mul c
  | succ n ih => simp only [finSum, CRing.right_distrib, ih]

private theorem finSum_comm {m n : Nat} (f : Fin m → Fin n → R) :
    finSum (fun i => finSum (fun j => f i j)) = finSum (fun j => finSum (fun i => f i j)) := by
  induction m with
  | zero =>
    simp only [finSum]
    exact (finSum_zero n).symm
  | succ m ih =>
    simp only [finSum, ih]
    exact (finSum_add (fun j => finSum (fun i : Fin m => f i.castSucc j))
                      (fun j => f (Fin.last m) j)).symm

private theorem finSum_map {S : Type v} [CRing S] (h : CRingHom R S) {n : Nat} (f : Fin n → R) :
    h.toFun (finSum f) = finSum (fun i => h.toFun (f i)) := by
  induction n with
  | zero => exact h.map_zero
  | succ n ih => simp only [finSum, h.map_add, ih]

private theorem finSum_delta_left {n : Nat} (k : Fin n) (g : Fin n → R) :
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

private theorem finSum_delta_right {n : Nat} (k : Fin n) (g : Fin n → R) :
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

private theorem finSum_int_nonneg {n : Nat} (f : Fin n → Int) (h : ∀ i, 0 ≤ f i) :
    0 ≤ finSum f := by
  induction n with
  | zero => exact Int.le_refl 0
  | succ n ih =>
    change 0 ≤ finSum (fun i : Fin n => f i.castSucc) + f (Fin.last n)
    have h1 := ih (fun i => f i.castSucc) (fun i => h i.castSucc)
    have h2 := h (Fin.last n)
    omega

private theorem finSum_int_ge_elem {n : Nat} (f : Fin n → Int) (h : ∀ i, 0 ≤ f i) (k : Fin n) :
    f k ≤ finSum f := by
  induction n with
  | zero => exact Fin.elim0 k
  | succ n ih =>
    refine Fin.lastCases ?_ ?_ k
    · change f (Fin.last n) ≤ finSum (fun i : Fin n => f i.castSucc) + f (Fin.last n)
      have h1 := finSum_int_nonneg (fun i : Fin n => f i.castSucc) (fun i => h i.castSucc)
      omega
    · intro j
      change f j.castSucc ≤ finSum (fun i : Fin n => f i.castSucc) + f (Fin.last n)
      have h1 := ih (fun i => f i.castSucc) (fun i => h i.castSucc) j
      have h2 := h (Fin.last n)
      omega

/-! ### Vectors, Rectangular Matrices, Square Matrices, `GLMat` and `OrthMat` -/

abbrev Vec (n : Nat) (R : Type u) := Fin n → R
abbrev RMat (m n : Nat) (R : Type u) := Fin m → Fin n → R
abbrev Mat (n : Nat) (R : Type u) := RMat n n R

namespace Vec

variable {n : Nat} {R : Type u} [CRing R]

def zero : Vec n R := fun _ => CRing.zero
def add (u v : Vec n R) : Vec n R := fun i => CRing.add (u i) (v i)
def neg (u : Vec n R) : Vec n R := fun i => CRing.neg (u i)
def sub (u v : Vec n R) : Vec n R := fun i => CRing.sub (u i) (v i)
def dot (u v : Vec n R) : R := finSum (fun i => CRing.mul (u i) (v i))
def normSq (u : Vec n R) : R := dot u u

omit [CRing R] in
theorem ext {u v : Vec n R} (h : ∀ i, u i = v i) : u = v := funext h

theorem dot_comm (u v : Vec n R) : dot u v = dot v u :=
  finSum_congr (fun i => CRing.mul_comm (u i) (v i))

theorem dot_add_left (u v w : Vec n R) : dot (add u v) w = CRing.add (dot u w) (dot v w) := by
  unfold dot add
  rw [finSum_congr (fun i => CRing.right_distrib (u i) (v i) (w i))]
  exact finSum_add _ _

theorem dot_add_right (u v w : Vec n R) : dot u (add v w) = CRing.add (dot u v) (dot u w) := by
  unfold dot add
  rw [finSum_congr (fun i => CRing.left_distrib (u i) (v i) (w i))]
  exact finSum_add _ _

theorem dot_sub_right (u v w : Vec n R) : dot u (sub v w) = CRing.sub (dot u v) (dot u w) := by
  unfold dot sub
  rw [finSum_congr (fun i => CRing.mul_sub (u i) (v i) (w i))]
  exact finSum_sub _ _

theorem dot_neg_right (u v : Vec n R) : dot u (neg v) = CRing.neg (dot u v) := by
  unfold dot neg
  rw [finSum_congr (fun i => CRing.mul_neg (u i) (v i))]
  exact finSum_neg _

theorem dot_zero_right (u : Vec n R) : dot u zero = CRing.zero := by
  unfold dot zero
  rw [finSum_congr (g := fun _ => CRing.zero) (fun i => CRing.mul_zero (u i))]
  exact finSum_zero n

theorem sub_add_cancel (u v : Vec n R) : add (sub u v) v = u := by
  apply ext; intro i; exact CRing.sub_add_cancel (u i) (v i)

theorem add_sub_add_right (u v b : Vec n R) : sub (add u b) (add v b) = sub u v := by
  apply ext; intro i; exact CRing.add_sub_add_right (u i) (v i) (b i)

theorem sub_self (u : Vec n R) : sub u u = zero := by
  apply ext; intro i; exact CRing.sub_self (u i)

end Vec

namespace RMat

variable {m n p q : Nat} {R : Type u} [CRing R]

def zero : RMat m n R := fun _ _ => CRing.zero
def add (A B : RMat m n R) : RMat m n R := fun i j => CRing.add (A i j) (B i j)
def neg (A : RMat m n R) : RMat m n R := fun i j => CRing.neg (A i j)
def sub (A B : RMat m n R) : RMat m n R := fun i j => CRing.sub (A i j) (B i j)
def transpose (A : RMat m n R) : RMat n m R := fun i j => A j i

def mul (A : RMat m n R) (B : RMat n p R) : RMat m p R :=
  fun i k => finSum (fun j => CRing.mul (A i j) (B j k))

def mulVec (A : RMat m n R) (x : Vec n R) : Vec m R :=
  fun i => finSum (fun j => CRing.mul (A i j) (x j))

omit [CRing R] in
theorem ext {A B : RMat m n R} (h : ∀ i j, A i j = B i j) : A = B := by
  funext i j; exact h i j

theorem add_assoc (A B C : RMat m n R) : add (add A B) C = add A (add B C) := by
  apply ext; intro i j; exact CRing.add_assoc _ _ _

theorem add_comm (A B : RMat m n R) : add A B = add B A := by
  apply ext; intro i j; exact CRing.add_comm _ _

theorem zero_add (A : RMat m n R) : add zero A = A := by
  apply ext; intro i j; exact CRing.zero_add _

theorem add_zero (A : RMat m n R) : add A zero = A := by
  apply ext; intro i j; exact CRing.add_zero _

theorem sub_self (A : RMat m n R) : sub A A = zero := by
  apply ext; intro i j; exact CRing.sub_self _

theorem sub_eq_zero_iff (A B : RMat m n R) : sub A B = zero ↔ A = B := by
  constructor
  · intro h
    apply ext; intro i j
    exact (CRing.sub_eq_zero_iff (A i j) (B i j)).mp (congrFun (congrFun h i) j)
  · intro h; rw [h]; exact sub_self B

theorem add_sub_cancel_left (A B : RMat m n R) : sub (add A B) A = B := by
  apply ext; intro i j; exact CRing.add_sub_cancel_left (A i j) (B i j)

theorem mul_assoc (A : RMat m n R) (B : RMat n p R) (C : RMat p q R) :
    mul (mul A B) C = mul A (mul B C) := by
  apply ext; intro i l
  change finSum (fun k => CRing.mul (finSum (fun j => CRing.mul (A i j) (B j k))) (C k l)) =
         finSum (fun j => CRing.mul (A i j) (finSum (fun k => CRing.mul (B j k) (C k l))))
  calc finSum (fun k => CRing.mul (finSum (fun j => CRing.mul (A i j) (B j k))) (C k l))
      = finSum (fun k => finSum (fun j => CRing.mul (CRing.mul (A i j) (B j k)) (C k l))) := by
          apply finSum_congr; intro k; exact finSum_mul_right _ _
    _ = finSum (fun j => finSum (fun k => CRing.mul (CRing.mul (A i j) (B j k)) (C k l))) :=
          finSum_comm _
    _ = finSum (fun j => finSum (fun k => CRing.mul (A i j) (CRing.mul (B j k) (C k l)))) := by
          apply finSum_congr; intro j; apply finSum_congr; intro k; exact CRing.mul_assoc _ _ _
    _ = finSum (fun j => CRing.mul (A i j) (finSum (fun k => CRing.mul (B j k) (C k l)))) := by
          apply finSum_congr; intro j; exact (finSum_mul_left _ _).symm

theorem mul_add (A : RMat m n R) (B C : RMat n p R) :
    mul A (add B C) = add (mul A B) (mul A C) := by
  apply ext; intro i k
  change finSum (fun j => CRing.mul (A i j) (CRing.add (B j k) (C j k))) =
         CRing.add (finSum (fun j => CRing.mul (A i j) (B j k)))
                   (finSum (fun j => CRing.mul (A i j) (C j k)))
  rw [finSum_congr (fun j => CRing.left_distrib (A i j) (B j k) (C j k))]
  exact finSum_add _ _

theorem add_mul (A B : RMat m n R) (C : RMat n p R) :
    mul (add A B) C = add (mul A C) (mul B C) := by
  apply ext; intro i k
  change finSum (fun j => CRing.mul (CRing.add (A i j) (B i j)) (C j k)) =
         CRing.add (finSum (fun j => CRing.mul (A i j) (C j k)))
                   (finSum (fun j => CRing.mul (B i j) (C j k)))
  rw [finSum_congr (fun j => CRing.right_distrib (A i j) (B i j) (C j k))]
  exact finSum_add _ _

theorem mul_sub (A : RMat m n R) (B C : RMat n p R) :
    mul A (sub B C) = sub (mul A B) (mul A C) := by
  apply ext; intro i k
  change finSum (fun j => CRing.mul (A i j) (CRing.sub (B j k) (C j k))) =
         CRing.sub (finSum (fun j => CRing.mul (A i j) (B j k)))
                   (finSum (fun j => CRing.mul (A i j) (C j k)))
  rw [finSum_congr (fun j => CRing.mul_sub (A i j) (B j k) (C j k))]
  exact finSum_sub _ _

theorem sub_mul (A B : RMat m n R) (C : RMat n p R) :
    mul (sub A B) C = sub (mul A C) (mul B C) := by
  apply ext; intro i k
  change finSum (fun j => CRing.mul (CRing.sub (A i j) (B i j)) (C j k)) =
         CRing.sub (finSum (fun j => CRing.mul (A i j) (C j k)))
                   (finSum (fun j => CRing.mul (B i j) (C j k)))
  rw [finSum_congr (fun j => CRing.sub_mul (A i j) (B i j) (C j k))]
  exact finSum_sub _ _

theorem mul_zero (A : RMat m n R) : mul A (zero : RMat n p R) = zero := by
  apply ext; intro i k
  change finSum (fun j => CRing.mul (A i j) CRing.zero) = CRing.zero
  rw [finSum_congr (g := fun _ => CRing.zero) (fun j => CRing.mul_zero _)]
  exact finSum_zero n

theorem zero_mul (A : RMat n p R) : mul (zero : RMat m n R) A = zero := by
  apply ext; intro i k
  change finSum (fun j => CRing.mul CRing.zero (A j k)) = CRing.zero
  rw [finSum_congr (g := fun _ => CRing.zero) (fun j => CRing.zero_mul _)]
  exact finSum_zero n

theorem mulVec_mul (A : RMat m n R) (B : RMat n p R) (x : Vec p R) :
    mulVec (mul A B) x = mulVec A (mulVec B x) := by
  apply Vec.ext; intro i
  change finSum (fun k => CRing.mul (finSum (fun j => CRing.mul (A i j) (B j k))) (x k)) =
         finSum (fun j => CRing.mul (A i j) (finSum (fun k => CRing.mul (B j k) (x k))))
  calc finSum (fun k => CRing.mul (finSum (fun j => CRing.mul (A i j) (B j k))) (x k))
      = finSum (fun k => finSum (fun j => CRing.mul (CRing.mul (A i j) (B j k)) (x k))) := by
          apply finSum_congr; intro k; exact finSum_mul_right _ _
    _ = finSum (fun j => finSum (fun k => CRing.mul (CRing.mul (A i j) (B j k)) (x k))) :=
          finSum_comm _
    _ = finSum (fun j => finSum (fun k => CRing.mul (A i j) (CRing.mul (B j k) (x k)))) := by
          apply finSum_congr; intro j; apply finSum_congr; intro k; exact CRing.mul_assoc _ _ _
    _ = finSum (fun j => CRing.mul (A i j) (finSum (fun k => CRing.mul (B j k) (x k)))) := by
          apply finSum_congr; intro j; exact (finSum_mul_left _ _).symm

theorem mulVec_add (A : RMat m n R) (x y : Vec n R) :
    mulVec A (Vec.add x y) = Vec.add (mulVec A x) (mulVec A y) := by
  apply Vec.ext; intro i
  change finSum (fun j => CRing.mul (A i j) (CRing.add (x j) (y j))) =
         CRing.add (finSum (fun j => CRing.mul (A i j) (x j)))
                   (finSum (fun j => CRing.mul (A i j) (y j)))
  rw [finSum_congr (fun j => CRing.left_distrib (A i j) (x j) (y j))]
  exact finSum_add _ _

theorem mulVec_sub (A : RMat m n R) (x y : Vec n R) :
    mulVec A (Vec.sub x y) = Vec.sub (mulVec A x) (mulVec A y) := by
  apply Vec.ext; intro i
  change finSum (fun j => CRing.mul (A i j) (CRing.sub (x j) (y j))) =
         CRing.sub (finSum (fun j => CRing.mul (A i j) (x j)))
                   (finSum (fun j => CRing.mul (A i j) (y j)))
  rw [finSum_congr (fun j => CRing.mul_sub (A i j) (x j) (y j))]
  exact finSum_sub _ _

theorem add_mulVec (A B : RMat m n R) (x : Vec n R) :
    mulVec (add A B) x = Vec.add (mulVec A x) (mulVec B x) := by
  apply Vec.ext; intro i
  change finSum (fun j => CRing.mul (CRing.add (A i j) (B i j)) (x j)) =
         CRing.add (finSum (fun j => CRing.mul (A i j) (x j)))
                   (finSum (fun j => CRing.mul (B i j) (x j)))
  rw [finSum_congr (fun j => CRing.right_distrib (A i j) (B i j) (x j))]
  exact finSum_add _ _

theorem sub_mulVec (A B : RMat m n R) (x : Vec n R) :
    mulVec (sub A B) x = Vec.sub (mulVec A x) (mulVec B x) := by
  apply Vec.ext; intro i
  change finSum (fun j => CRing.mul (CRing.sub (A i j) (B i j)) (x j)) =
         CRing.sub (finSum (fun j => CRing.mul (A i j) (x j)))
                   (finSum (fun j => CRing.mul (B i j) (x j)))
  rw [finSum_congr (fun j => CRing.sub_mul (A i j) (B i j) (x j))]
  exact finSum_sub _ _

theorem dot_mulVec_transpose (A : RMat m n R) (u : Vec m R) (v : Vec n R) :
    Vec.dot (mulVec (transpose A) u) v = Vec.dot u (mulVec A v) := by
  unfold Vec.dot mulVec transpose
  calc finSum (fun j => CRing.mul (finSum (fun i => CRing.mul (A i j) (u i))) (v j))
      = finSum (fun j => finSum (fun i => CRing.mul (CRing.mul (A i j) (u i)) (v j))) := by
          apply finSum_congr; intro j; exact finSum_mul_right _ _
    _ = finSum (fun i => finSum (fun j => CRing.mul (CRing.mul (A i j) (u i)) (v j))) :=
          finSum_comm _
    _ = finSum (fun i => finSum (fun j => CRing.mul (u i) (CRing.mul (A i j) (v j)))) := by
          apply finSum_congr; intro i; apply finSum_congr; intro j
          rw [CRing.mul_comm (A i j) (u i), CRing.mul_assoc]
    _ = finSum (fun i => CRing.mul (u i) (finSum (fun j => CRing.mul (A i j) (v j)))) := by
          apply finSum_congr; intro i; exact (finSum_mul_left _ _).symm

end RMat

namespace Mat

variable {n : Nat} {R : Type u} [CRing R]

def one : Mat n R := fun i j => if i = j then CRing.one else CRing.zero

def pow (A : Mat n R) : Nat → Mat n R
  | 0 => one
  | k + 1 => RMat.mul (pow A k) A

def natSMul (k : Nat) (A : Mat n R) : Mat n R :=
  fun i j => CRing.natMul k (A i j)

def trace (A : Mat n R) : R := finSum (fun i => A i i)

def mapMat {S : Type v} [CRing S] (f : CRingHom R S) (A : Mat n R) : Mat n S :=
  fun i j => f.toFun (A i j)

theorem one_mul {p : Nat} (A : RMat n p R) : RMat.mul (one : Mat n R) A = A := by
  apply RMat.ext; intro i j
  change finSum (fun k => CRing.mul (if i = k then CRing.one else CRing.zero) (A k j)) = A i j
  have h : finSum (fun k => CRing.mul (if i = k then CRing.one else CRing.zero) (A k j)) =
           finSum (fun k => if i = k then A k j else CRing.zero) := by
    apply finSum_congr; intro k
    by_cases hik : i = k
    · simp [hik, CRing.one_mul]
    · simp [hik, CRing.zero_mul]
  rw [h]
  exact finSum_delta_right i (fun k => A k j)

theorem mul_one {m : Nat} (A : RMat m n R) : RMat.mul A (one : Mat n R) = A := by
  apply RMat.ext; intro i j
  change finSum (fun k => CRing.mul (A i k) (if k = j then CRing.one else CRing.zero)) = A i j
  have h : finSum (fun k => CRing.mul (A i k) (if k = j then CRing.one else CRing.zero)) =
           finSum (fun k => if k = j then A i k else CRing.zero) := by
    apply finSum_congr; intro k
    by_cases hkj : k = j
    · simp [hkj, CRing.mul_one]
    · simp [hkj, CRing.mul_zero]
  rw [h]
  exact finSum_delta_left j (fun k => A i k)

theorem one_mulVec (x : Vec n R) : RMat.mulVec (one : Mat n R) x = x := by
  apply Vec.ext; intro i
  change finSum (fun k => CRing.mul (if i = k then CRing.one else CRing.zero) (x k)) = x i
  have h : finSum (fun k => CRing.mul (if i = k then CRing.one else CRing.zero) (x k)) =
           finSum (fun k => if i = k then x k else CRing.zero) := by
    apply finSum_congr; intro k
    by_cases hik : i = k
    · simp [hik, CRing.one_mul]
    · simp [hik, CRing.zero_mul]
  rw [h]
  exact finSum_delta_right i x

theorem neg_one_mulVec (x : Vec n R) : RMat.mulVec (RMat.neg (one : Mat n R)) x = Vec.neg x := by
  apply Vec.ext; intro i
  change finSum (fun k => CRing.mul (CRing.neg (if i = k then CRing.one else CRing.zero)) (x k)) = CRing.neg (x i)
  have h : finSum (fun k => CRing.mul (CRing.neg (if i = k then CRing.one else CRing.zero)) (x k)) =
           finSum (fun k => CRing.neg (CRing.mul (if i = k then CRing.one else CRing.zero) (x k))) := by
    apply finSum_congr; intro k; exact CRing.neg_mul _ _
  rw [h, finSum_neg]
  exact congrArg CRing.neg (congrFun (one_mulVec x) i)

theorem pow_zero (A : Mat n R) : pow A 0 = one := rfl
theorem pow_one (A : Mat n R) : pow A 1 = A := one_mul A
theorem pow_succ (A : Mat n R) (k : Nat) : pow A (k + 1) = RMat.mul (pow A k) A := rfl

theorem pow_add (A : Mat n R) (a b : Nat) : pow A (a + b) = RMat.mul (pow A a) (pow A b) := by
  induction b with
  | zero => exact (mul_one (pow A a)).symm
  | succ b ih => rw [Nat.add_succ, pow_succ, ih, pow_succ, RMat.mul_assoc]

theorem pow_succ_left (A : Mat n R) (k : Nat) : pow A (k + 1) = RMat.mul A (pow A k) := by
  have h : k + 1 = 1 + k := by omega
  rw [h, pow_add, pow_one]

theorem pow_mul (A : Mat n R) (a b : Nat) : pow A (a * b) = pow (pow A a) b := by
  induction b with
  | zero => rfl
  | succ b ih => rw [Nat.mul_succ, pow_add, ih, pow_succ]

theorem one_pow : ∀ k : Nat, pow (one : Mat n R) k = one
  | 0 => rfl
  | k + 1 => by rw [pow_succ, one_pow k, mul_one]

theorem natSMul_zero (A : Mat n R) : natSMul 0 A = RMat.zero := rfl
theorem natSMul_succ (k : Nat) (A : Mat n R) : natSMul (k + 1) A = RMat.add (natSMul k A) A := rfl

theorem natSMul_mul_left (k : Nat) (A B : Mat n R) :
    RMat.mul (natSMul k A) B = natSMul k (RMat.mul A B) := by
  induction k with
  | zero => exact RMat.zero_mul B
  | succ k ih => rw [natSMul_succ, RMat.add_mul, ih, natSMul_succ]

theorem trace_mul_comm (A B : Mat n R) : trace (RMat.mul A B) = trace (RMat.mul B A) := by
  unfold trace RMat.mul
  calc finSum (fun i => finSum (fun k => CRing.mul (A i k) (B k i)))
      = finSum (fun k => finSum (fun i => CRing.mul (A i k) (B k i))) := finSum_comm _
    _ = finSum (fun k => finSum (fun i => CRing.mul (B k i) (A i k))) := by
          apply finSum_congr; intro k; apply finSum_congr; intro i; exact CRing.mul_comm _ _

theorem mapMat_zero {S : Type v} [CRing S] (f : CRingHom R S) :
    mapMat f (RMat.zero : Mat n R) = RMat.zero := by
  apply RMat.ext; intro i j; exact f.map_zero

theorem mapMat_one {S : Type v} [CRing S] (f : CRingHom R S) :
    mapMat f (one : Mat n R) = one := by
  apply RMat.ext; intro i j
  change f.toFun (if i = j then CRing.one else CRing.zero) =
         if i = j then CRing.one else CRing.zero
  by_cases hij : i = j
  · simp [hij, f.map_one]
  · simp [hij, f.map_zero]

theorem mapMat_add {S : Type v} [CRing S] (f : CRingHom R S) (A B : Mat n R) :
    mapMat f (RMat.add A B) = RMat.add (mapMat f A) (mapMat f B) := by
  apply RMat.ext; intro i j; exact f.map_add _ _

theorem mapMat_sub {S : Type v} [CRing S] (f : CRingHom R S) (A B : Mat n R) :
    mapMat f (RMat.sub A B) = RMat.sub (mapMat f A) (mapMat f B) := by
  apply RMat.ext; intro i j; exact f.map_sub _ _

theorem mapMat_mul {S : Type v} [CRing S] (f : CRingHom R S) (A B : Mat n R) :
    mapMat f (RMat.mul A B) = RMat.mul (mapMat f A) (mapMat f B) := by
  apply RMat.ext; intro i j
  change f.toFun (finSum (fun k => CRing.mul (A i k) (B k j))) =
         finSum (fun k => CRing.mul (f.toFun (A i k)) (f.toFun (B k j)))
  rw [finSum_map]
  apply finSum_congr; intro k; exact f.map_mul _ _

theorem mapMat_pow {S : Type v} [CRing S] (f : CRingHom R S) (A : Mat n R) :
    ∀ k : Nat, mapMat f (pow A k) = pow (mapMat f A) k
  | 0 => mapMat_one f
  | k + 1 => by rw [pow_succ, mapMat_mul, mapMat_pow f A k, pow_succ]

end Mat

/-- Invertible `n × n` matrix in `GL(n, R)`. -/
structure GLMat (n : Nat) (R : Type u) [CRing R] where
  val : Mat n R
  inv : Mat n R
  mul_inv : RMat.mul val inv = Mat.one
  inv_mul : RMat.mul inv val = Mat.one

namespace GLMat

variable {n : Nat} {R : Type u} [CRing R]

def id : GLMat n R where
  val := Mat.one
  inv := Mat.one
  mul_inv := Mat.one_mul Mat.one
  inv_mul := Mat.one_mul Mat.one

def symm (G : GLMat n R) : GLMat n R where
  val := G.inv
  inv := G.val
  mul_inv := G.inv_mul
  inv_mul := G.mul_inv

def conj (G : GLMat n R) (A : Mat n R) : Mat n R :=
  RMat.mul (RMat.mul G.val A) G.inv

theorem conj_one (G : GLMat n R) : conj G Mat.one = Mat.one := by
  unfold conj; rw [Mat.mul_one, G.mul_inv]

theorem conj_mul (G : GLMat n R) (A B : Mat n R) :
    conj G (RMat.mul A B) = RMat.mul (conj G A) (conj G B) := by
  unfold conj
  calc RMat.mul (RMat.mul G.val (RMat.mul A B)) G.inv
      = RMat.mul (RMat.mul (RMat.mul G.val A) B) G.inv := by rw [RMat.mul_assoc G.val A B]
    _ = RMat.mul (RMat.mul (RMat.mul G.val A) (RMat.mul Mat.one B)) G.inv := by rw [Mat.one_mul]
    _ = RMat.mul (RMat.mul (RMat.mul G.val A) (RMat.mul (RMat.mul G.inv G.val) B)) G.inv := by rw [G.inv_mul]
    _ = RMat.mul (RMat.mul (RMat.mul (RMat.mul G.val A) G.inv) (RMat.mul G.val B)) G.inv := by
          rw [RMat.mul_assoc G.inv G.val B, ← RMat.mul_assoc (RMat.mul G.val A) G.inv (RMat.mul G.val B)]
    _ = RMat.mul (RMat.mul (RMat.mul G.val A) G.inv) (RMat.mul (RMat.mul G.val B) G.inv) := by
          rw [RMat.mul_assoc]

theorem conj_pow (G : GLMat n R) (A : Mat n R) :
    ∀ k : Nat, Mat.pow (conj G A) k = conj G (Mat.pow A k)
  | 0 => (conj_one G).symm
  | k + 1 => by rw [Mat.pow_succ, conj_pow G A k, ← conj_mul, Mat.pow_succ]

theorem conj_symm_cancel (G : GLMat n R) (A : Mat n R) :
    conj G.symm (conj G A) = A := by
  unfold conj symm
  calc RMat.mul (RMat.mul G.inv (RMat.mul (RMat.mul G.val A) G.inv)) G.val
      = RMat.mul (RMat.mul (RMat.mul (RMat.mul G.inv G.val) A) G.inv) G.val := by
          rw [← RMat.mul_assoc G.inv (RMat.mul G.val A) G.inv, ← RMat.mul_assoc G.inv G.val A]
    _ = RMat.mul (RMat.mul A G.inv) G.val := by rw [G.inv_mul, Mat.one_mul]
    _ = RMat.mul A (RMat.mul G.inv G.val) := RMat.mul_assoc _ _ _
    _ = A := by rw [G.inv_mul, Mat.mul_one]

theorem trace_conj (G : GLMat n R) (A : Mat n R) :
    Mat.trace (conj G A) = Mat.trace A := by
  unfold conj
  rw [Mat.trace_mul_comm, ← RMat.mul_assoc, G.inv_mul, Mat.one_mul]

end GLMat

/-- Orthogonal matrix `Q ∈ O(d, R)` satisfying `Qᵀ Q = I` and `Q Qᵀ = I`. -/
structure OrthMat (d : Nat) (R : Type u) [CRing R] where
  val : Mat d R
  trans_mul : RMat.mul (RMat.transpose val) val = Mat.one
  mul_trans : RMat.mul val (RMat.transpose val) = Mat.one

namespace OrthMat

variable {d : Nat} {R : Type u} [CRing R]

def toGL (Q : OrthMat d R) : GLMat d R where
  val := Q.val
  inv := RMat.transpose Q.val
  mul_inv := Q.mul_trans
  inv_mul := Q.trans_mul

/-- Central sign reflection `-I ∈ O(d, R)`. -/
def negOne : OrthMat d R where
  val := RMat.neg Mat.one
  trans_mul := by
    apply RMat.ext; intro i j
    have htr : RMat.transpose (RMat.neg (Mat.one : Mat d R)) = RMat.neg Mat.one := by
      apply RMat.ext; intro r c
      change CRing.neg (if c = r then CRing.one else CRing.zero) =
             CRing.neg (if r = c then CRing.one else CRing.zero)
      by_cases hrc : r = c
      · subst hrc; simp
      · have hcr : c ≠ r := fun h => hrc h.symm
        simp [hrc, hcr]
    rw [htr]
    change finSum (fun k => CRing.mul (CRing.neg (Mat.one i k)) (CRing.neg (Mat.one k j))) = Mat.one i j
    rw [finSum_congr (fun k => CRing.neg_mul_neg (Mat.one i k) (Mat.one k j))]
    exact congrFun (congrFun (Mat.one_mul (Mat.one : Mat d R)) i) j
  mul_trans := by
    apply RMat.ext; intro i j
    have htr : RMat.transpose (RMat.neg (Mat.one : Mat d R)) = RMat.neg Mat.one := by
      apply RMat.ext; intro r c
      change CRing.neg (if c = r then CRing.one else CRing.zero) =
             CRing.neg (if r = c then CRing.one else CRing.zero)
      by_cases hrc : r = c
      · subst hrc; simp
      · have hcr : c ≠ r := fun h => hrc h.symm
        simp [hrc, hcr]
    rw [htr]
    change finSum (fun k => CRing.mul (CRing.neg (Mat.one i k)) (CRing.neg (Mat.one k j))) = Mat.one i j
    rw [finSum_congr (fun k => CRing.neg_mul_neg (Mat.one i k) (Mat.one k j))]
    exact congrFun (congrFun (Mat.one_mul (Mat.one : Mat d R)) i) j

end OrthMat

/-! ### Exact Nonnegative Rationals (`QNN`) -/

structure QNN where
  num : Nat
  den : Nat
  den_pos : 0 < den
deriving Repr

namespace QNN

def zero : QNN := ⟨0, 1, by omega⟩
def one : QNN := ⟨1, 1, by omega⟩
def ofNat (n : Nat) : QNN := ⟨n, 1, by omega⟩
def mkPos (p q : Nat) (hq : 0 < q) : QNN := ⟨p, q, hq⟩

def add (a b : QNN) : QNN :=
  ⟨a.num * b.den + b.num * a.den, a.den * b.den, Nat.mul_pos a.den_pos b.den_pos⟩

def mul (a b : QNN) : QNN :=
  ⟨a.num * b.num, a.den * b.den, Nat.mul_pos a.den_pos b.den_pos⟩

def pow (a : QNN) : Nat → QNN
  | 0 => QNN.one
  | k + 1 => QNN.mul (a.pow k) a

def le (a b : QNN) : Prop := a.num * b.den ≤ b.num * a.den
def lt (a b : QNN) : Prop := a.num * b.den < b.num * a.den
def eqv (a b : QNN) : Prop := a.num * b.den = b.num * a.den

theorem le_refl (a : QNN) : a.le a := Nat.le_refl _

theorem le_trans {a b c : QNN} (hab : a.le b) (hbc : b.le c) : a.le c := by
  unfold le at *
  have h1 : a.num * b.den * c.den ≤ b.num * a.den * c.den := Nat.mul_le_mul_right c.den hab
  have h2 : b.num * c.den * a.den ≤ c.num * b.den * a.den := Nat.mul_le_mul_right a.den hbc
  have hr1 : b.num * a.den * c.den = b.num * c.den * a.den := by ac_rfl
  have hr2 : a.num * b.den * c.den = (a.num * c.den) * b.den := by ac_rfl
  have hr3 : c.num * b.den * a.den = (c.num * a.den) * b.den := by ac_rfl
  have hcomb : (a.num * c.den) * b.den ≤ (c.num * a.den) * b.den := by
    rw [← hr2, ← hr3]
    exact Nat.le_trans h1 (by rw [hr1]; exact h2)
  exact Nat.le_of_mul_le_mul_right hcomb b.den_pos

theorem not_lt_of_le {a b : QNN} (h : a.le b) : ¬ b.lt a := by
  unfold le lt at *
  omega

theorem add_le_add {a b c d : QNN} (hac : a.le c) (hbd : b.le d) :
    (a.add b).le (c.add d) := by
  unfold le add at *
  dsimp only
  have h1 : a.num * b.den * (c.den * d.den) ≤ c.num * d.den * (a.den * b.den) := by
    have t1 : (a.num * c.den) * (b.den * d.den) ≤ (c.num * a.den) * (b.den * d.den) :=
      Nat.mul_le_mul_right (b.den * d.den) hac
    have e1 : a.num * b.den * (c.den * d.den) = (a.num * c.den) * (b.den * d.den) := by ac_rfl
    have e2 : c.num * d.den * (a.den * b.den) = (c.num * a.den) * (b.den * d.den) := by ac_rfl
    rw [e1, e2]; exact t1
  have h2 : b.num * a.den * (c.den * d.den) ≤ d.num * c.den * (a.den * b.den) := by
    have t2 : (b.num * d.den) * (a.den * c.den) ≤ (d.num * b.den) * (a.den * c.den) :=
      Nat.mul_le_mul_right (a.den * c.den) hbd
    have e1 : b.num * a.den * (c.den * d.den) = (b.num * d.den) * (a.den * c.den) := by ac_rfl
    have e2 : d.num * c.den * (a.den * b.den) = (d.num * b.den) * (a.den * c.den) := by ac_rfl
    rw [e1, e2]; exact t2
  rw [Nat.add_mul, Nat.add_mul]
  exact Nat.add_le_add h1 h2

theorem mul_le_mul {a b c d : QNN} (hac : a.le c) (hbd : b.le d) :
    (a.mul b).le (c.mul d) := by
  unfold le mul at *
  dsimp only
  have h := Nat.mul_le_mul hac hbd
  have e1 : a.num * b.num * (c.den * d.den) = (a.num * c.den) * (b.num * d.den) := by ac_rfl
  have e2 : c.num * d.num * (a.den * b.den) = (c.num * a.den) * (d.num * b.den) := by ac_rfl
  rw [e1, e2]; exact h

theorem zero_add_le (a : QNN) : (QNN.zero.add a).le a := by
  unfold le add zero; simp

theorem one_mul_le (a : QNN) : (QNN.one.mul a).le a := by
  unfold le mul one; simp

theorem le_one_mul (a : QNN) : a.le (QNN.one.mul a) := by
  unfold le mul one; simp

theorem add_mul_right_le (a b c : QNN) :
    ((a.mul c).add (b.mul c)).le ((a.add b).mul c) := by
  unfold le add mul
  dsimp only
  have hl :
      (a.num * c.num * (b.den * c.den) + b.num * c.num * (a.den * c.den)) *
          (a.den * b.den * c.den) =
        (a.num * b.den + b.num * a.den) * c.num * (a.den * c.den * (b.den * c.den)) := by
    rw [Nat.add_mul, Nat.add_mul, Nat.add_mul]
    congr 1 <;> ac_rfl
  rw [hl]; exact Nat.le_refl _

theorem mul_add_left_le (c a b : QNN) :
    (c.mul (a.add b)).le ((c.mul a).add (c.mul b)) := by
  unfold le add mul
  dsimp only
  have hl :
      c.num * (a.num * b.den + b.num * a.den) * (c.den * a.den * (c.den * b.den)) =
        (c.num * a.num * (c.den * b.den) + c.num * b.num * (c.den * a.den)) *
          (c.den * (a.den * b.den)) := by
    rw [Nat.mul_add, Nat.add_mul, Nat.add_mul]
    congr 1 <;> ac_rfl
  rw [hl]; exact Nat.le_refl _

theorem mul_assoc_le (a b c : QNN) : ((a.mul b).mul c).le (a.mul (b.mul c)) := by
  unfold le mul; dsimp only
  rw [Nat.mul_assoc a.num b.num c.num, Nat.mul_assoc a.den b.den c.den]
  exact Nat.le_refl _

theorem mul_assoc_ge (a b c : QNN) : (a.mul (b.mul c)).le ((a.mul b).mul c) := by
  unfold le mul; dsimp only
  rw [Nat.mul_assoc a.num b.num c.num, Nat.mul_assoc a.den b.den c.den]
  exact Nat.le_refl _

theorem mul_comm_le (a b : QNN) : (a.mul b).le (b.mul a) := by
  unfold le mul; dsimp only
  rw [Nat.mul_comm a.num b.num, Nat.mul_comm b.den a.den]
  exact Nat.le_refl _

theorem pow_num_den (a : QNN) (t : Nat) :
    (a.pow t).num = a.num ^ t ∧ (a.pow t).den = a.den ^ t := by
  induction t with
  | zero => simp [pow, one]
  | succ k ih => simp [pow, mul, ih.1, ih.2, Nat.pow_succ]

end QNN

def qnnSum (f : Nat → QNN) : Nat → QNN
  | 0 => QNN.zero
  | n + 1 => (qnnSum f n).add (f n)

def geomSum (r : QNN) : Nat → QNN
  | 0 => QNN.zero
  | n + 1 => (geomSum r n).add (r.pow n)

def geomSumPos (r : QNN) : Nat → QNN
  | 0 => QNN.zero
  | n + 1 => (geomSumPos r n).add (r.pow (n + 1))

def arithGeomSum (r : QNN) : Nat → QNN
  | 0 => QNN.zero
  | n + 1 => (arithGeomSum r n).add ((QNN.ofNat (n + 1)).mul (r.pow n))

private def geomNum0 (p q : Nat) : Nat → Nat
  | 0 => 0
  | m + 1 => q * geomNum0 p q m + p ^ m * q

private def geomNum1 (p q : Nat) : Nat → Nat
  | 0 => 0
  | m + 1 => q * geomNum1 p q m + p ^ (m + 1)

private def arithGeomNum (p q : Nat) : Nat → Nat
  | 0 => 0
  | m + 1 => q * arithGeomNum p q m + (m + 1) * p ^ m * q

private theorem geomNum0_identity (p q : Nat) (hpq : p ≤ q) :
    ∀ m : Nat, (q - p) * geomNum0 p q m + p ^ m * q = q ^ (m + 1) := by
  intro m
  induction m with
  | zero => simp [geomNum0]
  | succ k ih =>
    simp only [geomNum0]
    have hmul : (q - p) * (q * geomNum0 p q k + p ^ k * q) =
        q * ((q - p) * geomNum0 p q k) + (q - p) * (p ^ k * q) := by
      rw [Nat.mul_add]; congr 1; ac_rfl
    have hstep : (q - p) * (p ^ k * q) + p ^ (k + 1) * q = p ^ k * q * q := by
      have hp1 : p ^ (k + 1) * q = p * (p ^ k * q) := by
        rw [Nat.pow_succ]; ac_rfl
      rw [hp1, ← Nat.add_mul, Nat.sub_add_cancel hpq, Nat.mul_comm q (p ^ k * q)]
    have hpow : q ^ (k + 2) = q * q ^ (k + 1) := by rw [Nat.pow_succ, Nat.mul_comm]
    rw [hmul, Nat.add_assoc, hstep]
    have hqih : q * ((q - p) * geomNum0 p q k) + p ^ k * q * q = q * q ^ (k + 1) := by
      have hpq2 : p ^ k * q * q = q * (p ^ k * q) := Nat.mul_comm _ _
      rw [hpq2, ← Nat.mul_add, ih]
    rw [hqih, ← hpow]

private theorem geomNum1_identity (p q : Nat) (hpq : p ≤ q) :
    ∀ m : Nat, (q - p) * geomNum1 p q m + p ^ (m + 1) = p * q ^ m := by
  intro m
  induction m with
  | zero => simp [geomNum1]
  | succ k ih =>
    simp only [geomNum1]
    have hmul : (q - p) * (q * geomNum1 p q k + p ^ (k + 1)) =
        q * ((q - p) * geomNum1 p q k) + (q - p) * p ^ (k + 1) := by
      rw [Nat.mul_add]; congr 1; ac_rfl
    have hstep : (q - p) * p ^ (k + 1) + p ^ (k + 2) = q * p ^ (k + 1) := by
      have hp2 : p ^ (k + 2) = p * p ^ (k + 1) := by rw [Nat.pow_succ, Nat.mul_comm]
      rw [hp2, ← Nat.add_mul, Nat.sub_add_cancel hpq]
    rw [hmul, Nat.add_assoc, hstep, ← Nat.mul_add, ih]
    rw [Nat.pow_succ]; ac_rfl

private theorem arithGeomNum_identity (p q : Nat) (hpq : p ≤ q) :
    ∀ m : Nat,
      (q - p) * (q - p) * arithGeomNum p q m + (m + 1) * p ^ m * (q * q) =
        q ^ (m + 2) + m * p ^ (m + 1) * q := by
  intro m
  induction m with
  | zero => simp [arithGeomNum, Nat.pow_succ]
  | succ k ih =>
    simp only [arithGeomNum]
    have ihI :
        ((q : Int) - (p : Int)) * ((q : Int) - (p : Int)) * (arithGeomNum p q k : Int) +
          ((k + 1 : Nat) : Int) * ((p : Int) ^ k) * ((q : Int) * (q : Int)) =
        (q : Int) ^ (k + 2) + (k : Int) * ((p : Int) ^ (k + 1)) * (q : Int) := by
      have hcast := congrArg Int.ofNat ih
      simp only [Int.ofNat_eq_natCast, Int.natCast_add, Int.natCast_mul, Int.natCast_pow,
        Int.natCast_sub hpq] at hcast
      exact hcast
    suffices hgoal :
        ((q : Int) - (p : Int)) * ((q : Int) - (p : Int)) *
          ((q : Int) * (arithGeomNum p q k : Int) + ((k + 1 : Nat) : Int) * ((p : Int) ^ k) * (q : Int)) +
          ((k + 2 : Nat) : Int) * ((p : Int) ^ (k + 1)) * ((q : Int) * (q : Int)) =
        (q : Int) ^ (k + 3) + ((k + 1 : Nat) : Int) * ((p : Int) ^ (k + 2)) * (q : Int) by
      have hnat :
          (((q - p) * (q - p) * (q * arithGeomNum p q k + (k + 1) * p ^ k * q) +
              (k + 2) * p ^ (k + 1) * (q * q) : Nat) : Int) =
          ((q ^ (k + 3) + (k + 1) * p ^ (k + 2) * q : Nat) : Int) := by
        simp only [Int.natCast_add, Int.natCast_mul, Int.natCast_pow, Int.natCast_sub hpq]
        exact hgoal
      exact Int.ofNat.inj hnat
    have h1 :
        ((q : Int) - (p : Int)) * ((q : Int) - (p : Int)) *
          ((q : Int) * (arithGeomNum p q k : Int)) =
        (q : Int) * (((q : Int) - (p : Int)) * ((q : Int) - (p : Int)) * (arithGeomNum p q k : Int)) := by
      ac_rfl
    have hsq : ((q : Int) - (p : Int)) * ((q : Int) - (p : Int)) =
        (q : Int) * (q : Int) - 2 * ((q : Int) * (p : Int)) + (p : Int) * (p : Int) := by
      rw [Int.sub_mul, Int.mul_sub, Int.mul_sub, Int.mul_comm (p : Int) (q : Int)]
      omega
    have hfrom_ih :
        (q : Int) * (((q : Int) - (p : Int)) * ((q : Int) - (p : Int)) * (arithGeomNum p q k : Int)) =
        (q : Int) ^ (k + 3) + (k : Int) * ((p : Int) ^ (k + 1)) * ((q : Int) * (q : Int)) -
          ((k + 1 : Nat) : Int) * ((p : Int) ^ k) * ((q : Int) * (q : Int) * (q : Int)) := by
      have hqmul := congrArg (fun x => (q : Int) * x) ihI
      rw [Int.mul_add, Int.mul_add] at hqmul
      have hq3 : (q : Int) * (q : Int) ^ (k + 2) = (q : Int) ^ (k + 3) := by
        rw [Int.pow_succ (q : Int) (k + 2), Int.mul_comm]
      have ht1 : (q : Int) * (((k + 1 : Nat) : Int) * (p : Int) ^ k * ((q : Int) * (q : Int))) =
          ((k + 1 : Nat) : Int) * (p : Int) ^ k * ((q : Int) * (q : Int) * (q : Int)) := by ac_rfl
      have ht2 : (q : Int) * ((k : Int) * (p : Int) ^ (k + 1) * (q : Int)) =
          (k : Int) * (p : Int) ^ (k + 1) * ((q : Int) * (q : Int)) := by ac_rfl
      rw [hq3, ht1, ht2] at hqmul
      omega
    have hterm2 :
        ((q : Int) - (p : Int)) * ((q : Int) - (p : Int)) *
          (((k + 1 : Nat) : Int) * (p : Int) ^ k * (q : Int)) =
        ((k + 1 : Nat) : Int) * (p : Int) ^ k * ((q : Int) * (q : Int) * (q : Int)) -
          2 * (((k + 1 : Nat) : Int) * (p : Int) ^ (k + 1) * ((q : Int) * (q : Int))) +
          ((k + 1 : Nat) : Int) * (p : Int) ^ (k + 2) * (q : Int) := by
      rw [hsq, Int.add_mul, Int.sub_mul]
      have eA : (q : Int) * (q : Int) * (((k + 1 : Nat) : Int) * (p : Int) ^ k * (q : Int)) =
          ((k + 1 : Nat) : Int) * (p : Int) ^ k * ((q : Int) * (q : Int) * (q : Int)) := by ac_rfl
      have eB : 2 * ((q : Int) * (p : Int)) * (((k + 1 : Nat) : Int) * (p : Int) ^ k * (q : Int)) =
          2 * (((k + 1 : Nat) : Int) * (p : Int) ^ (k + 1) * ((q : Int) * (q : Int))) := by
        rw [Int.pow_succ (p : Int) k]; ac_rfl
      have eC : (p : Int) * (p : Int) * (((k + 1 : Nat) : Int) * (p : Int) ^ k * (q : Int)) =
          ((k + 1 : Nat) : Int) * (p : Int) ^ (k + 2) * (q : Int) := by
        rw [Int.pow_succ (p : Int) (k + 1), Int.pow_succ (p : Int) k]; ac_rfl
      rw [eA, eB, eC]
    have hcoeff :
        (k : Int) * (p : Int) ^ (k + 1) * ((q : Int) * (q : Int)) +
          ((k + 2 : Nat) : Int) * (p : Int) ^ (k + 1) * ((q : Int) * (q : Int)) =
        2 * (((k + 1 : Nat) : Int) * (p : Int) ^ (k + 1) * ((q : Int) * (q : Int))) := by
      have hc1 : ((k + 1 : Nat) : Int) = (k : Int) + 1 := Int.natCast_succ k
      have hc2 : ((k + 2 : Nat) : Int) = (k : Int) + 2 := by omega
      rw [hc1, hc2]
      have ha1 : ((k : Int) + 2) * (p : Int) ^ (k + 1) * ((q : Int) * (q : Int)) =
          (k : Int) * (p : Int) ^ (k + 1) * ((q : Int) * (q : Int)) +
            2 * ((p : Int) ^ (k + 1) * ((q : Int) * (q : Int))) := by
        rw [Int.add_mul, Int.add_mul]; congr 1; ac_rfl
      have ha2 : 2 * (((k : Int) + 1) * (p : Int) ^ (k + 1) * ((q : Int) * (q : Int))) =
          2 * ((k : Int) * (p : Int) ^ (k + 1) * ((q : Int) * (q : Int))) +
            2 * ((p : Int) ^ (k + 1) * ((q : Int) * (q : Int))) := by
        rw [Int.add_mul, Int.one_mul, Int.add_mul, Int.mul_add]
      omega
    rw [Int.mul_add, h1, hfrom_ih, hterm2]
    omega

private theorem arithGeomNum_le (p q : Nat) (hpq : p ≤ q) (m : Nat) :
    (q - p) * (q - p) * arithGeomNum p q m ≤ q ^ (m + 2) := by
  have hid := arithGeomNum_identity p q hpq m
  have hcomp : m * p ^ (m + 1) * q ≤ (m + 1) * p ^ m * (q * q) := by
    have h1 : m * p ^ (m + 1) * q = m * p ^ m * (p * q) := by rw [Nat.pow_succ]; ac_rfl
    have h2 : p * q ≤ q * q := Nat.mul_le_mul_right q hpq
    have h3 : m * p ^ m * (p * q) ≤ m * p ^ m * (q * q) := Nat.mul_le_mul_left _ h2
    have h4 : m * p ^ m ≤ (m + 1) * p ^ m := Nat.mul_le_mul_right (p ^ m) (Nat.le_succ m)
    have h5 : m * p ^ m * (q * q) ≤ (m + 1) * p ^ m * (q * q) := Nat.mul_le_mul_right (q * q) h4
    omega
  omega

private theorem geomSum_le_inv_one_sub (p q : Nat) (hpq : p < q) (m : Nat) :
    (geomSum (QNN.mkPos p q (by omega)) m).le (QNN.mkPos q (q - p) (by omega)) := by
  have hbridge : ∀ n : Nat,
      (geomSum (QNN.mkPos p q (by omega)) n).le
        (QNN.mkPos (geomNum0 p q n) (q ^ n) (Nat.pow_pos (by omega))) := by
    intro n
    induction n with
    | zero => unfold geomSum geomNum0 QNN.le QNN.zero QNN.mkPos; simp
    | succ k ih =>
      have hterm : ((QNN.mkPos p q (by omega)).pow k).le
          (QNN.mkPos (p ^ k * q) (q ^ (k + 1)) (Nat.pow_pos (by omega))) := by
        have hpd := QNN.pow_num_den (QNN.mkPos p q (by omega)) k
        unfold QNN.le; rw [hpd.1, hpd.2]; simp only [QNN.mkPos, Nat.pow_succ]
        have heq : p ^ k * (q ^ k * q) = p ^ k * q * q ^ k := by ac_rfl
        rw [heq]; exact Nat.le_refl _
      have hscale : (QNN.mkPos (geomNum0 p q k) (q ^ k) (Nat.pow_pos (by omega))).le
          (QNN.mkPos (q * geomNum0 p q k) (q ^ (k + 1)) (Nat.pow_pos (by omega))) := by
        unfold QNN.le QNN.mkPos; dsimp only; rw [Nat.pow_succ]
        have heq : geomNum0 p q k * (q ^ k * q) = q * geomNum0 p q k * q ^ k := by ac_rfl
        rw [heq]; exact Nat.le_refl _
      refine QNN.le_trans (QNN.add_le_add (QNN.le_trans ih hscale) hterm) ?_
      change (((QNN.mkPos (q * geomNum0 p q k) (q ^ (k + 1)) (Nat.pow_pos (by omega))).add
        (QNN.mkPos (p ^ k * q) (q ^ (k + 1)) (Nat.pow_pos (by omega)))).le
        (QNN.mkPos (q * geomNum0 p q k + p ^ k * q) (q ^ (k + 1)) (Nat.pow_pos (by omega))))
      unfold QNN.le QNN.add QNN.mkPos; dsimp only
      rw [← Nat.add_mul, Nat.mul_assoc]; exact Nat.le_refl _
  refine QNN.le_trans (hbridge m) ?_
  unfold QNN.le QNN.mkPos; dsimp only
  have hid := geomNum0_identity p q (by omega) m
  rw [Nat.mul_comm (q - p) (geomNum0 p q m), Nat.pow_succ, Nat.mul_comm (q ^ m) q] at hid
  omega

private theorem geomSumPos_le_rho_div_one_sub (p q : Nat) (hpq : p < q) (m : Nat) :
    (geomSumPos (QNN.mkPos p q (by omega)) m).le (QNN.mkPos p (q - p) (by omega)) := by
  have hbridge : ∀ n : Nat,
      (geomSumPos (QNN.mkPos p q (by omega)) n).le
        (QNN.mkPos (geomNum1 p q n) (q ^ n) (Nat.pow_pos (by omega))) := by
    intro n
    induction n with
    | zero => unfold geomSumPos geomNum1 QNN.le QNN.zero QNN.mkPos; simp
    | succ k ih =>
      have hterm : ((QNN.mkPos p q (by omega)).pow (k + 1)).le
          (QNN.mkPos (p ^ (k + 1)) (q ^ (k + 1)) (Nat.pow_pos (by omega))) := by
        have hpd := QNN.pow_num_den (QNN.mkPos p q (by omega)) (k + 1)
        unfold QNN.le; rw [hpd.1, hpd.2]; simp only [QNN.mkPos]; exact Nat.le_refl _
      have hscale : (QNN.mkPos (geomNum1 p q k) (q ^ k) (Nat.pow_pos (by omega))).le
          (QNN.mkPos (q * geomNum1 p q k) (q ^ (k + 1)) (Nat.pow_pos (by omega))) := by
        unfold QNN.le QNN.mkPos; dsimp only; rw [Nat.pow_succ]
        have heq : geomNum1 p q k * (q ^ k * q) = q * geomNum1 p q k * q ^ k := by ac_rfl
        rw [heq]; exact Nat.le_refl _
      refine QNN.le_trans (QNN.add_le_add (QNN.le_trans ih hscale) hterm) ?_
      change (((QNN.mkPos (q * geomNum1 p q k) (q ^ (k + 1)) (Nat.pow_pos (by omega))).add
        (QNN.mkPos (p ^ (k + 1)) (q ^ (k + 1)) (Nat.pow_pos (by omega)))).le
        (QNN.mkPos (q * geomNum1 p q k + p ^ (k + 1)) (q ^ (k + 1)) (Nat.pow_pos (by omega))))
      unfold QNN.le QNN.add QNN.mkPos; dsimp only
      rw [← Nat.add_mul, Nat.mul_assoc]; exact Nat.le_refl _
  refine QNN.le_trans (hbridge m) ?_
  unfold QNN.le QNN.mkPos; dsimp only
  have hid := geomNum1_identity p q (by omega) m
  rw [Nat.mul_comm (q - p) (geomNum1 p q m)] at hid
  omega

private theorem arithGeomSum_le_inv_one_sub_sq (p q : Nat) (hpq : p < q) (m : Nat) :
    (arithGeomSum (QNN.mkPos p q (by omega)) m).le
      (QNN.mkPos (q * q) ((q - p) * (q - p)) (Nat.mul_pos (by omega) (by omega))) := by
  have hbridge : ∀ n : Nat,
      (arithGeomSum (QNN.mkPos p q (by omega)) n).le
        (QNN.mkPos (arithGeomNum p q n) (q ^ n) (Nat.pow_pos (by omega))) := by
    intro n
    induction n with
    | zero => unfold arithGeomSum arithGeomNum QNN.le QNN.zero QNN.mkPos; simp
    | succ k ih =>
      have hterm : ((QNN.ofNat (k + 1)).mul ((QNN.mkPos p q (by omega)).pow k)).le
          (QNN.mkPos ((k + 1) * p ^ k * q) (q ^ (k + 1)) (Nat.pow_pos (by omega))) := by
        have hpd := QNN.pow_num_den (QNN.mkPos p q (by omega)) k
        unfold QNN.le QNN.mul QNN.ofNat; dsimp only
        rw [hpd.1, hpd.2]; simp only [QNN.mkPos, Nat.one_mul, Nat.pow_succ]
        have heq : (k + 1) * p ^ k * (q ^ k * q) = (k + 1) * p ^ k * q * q ^ k := by ac_rfl
        rw [heq]; exact Nat.le_refl _
      have hscale : (QNN.mkPos (arithGeomNum p q k) (q ^ k) (Nat.pow_pos (by omega))).le
          (QNN.mkPos (q * arithGeomNum p q k) (q ^ (k + 1)) (Nat.pow_pos (by omega))) := by
        unfold QNN.le QNN.mkPos; dsimp only; rw [Nat.pow_succ]
        have heq : arithGeomNum p q k * (q ^ k * q) = q * arithGeomNum p q k * q ^ k := by ac_rfl
        rw [heq]; exact Nat.le_refl _
      refine QNN.le_trans (QNN.add_le_add (QNN.le_trans ih hscale) hterm) ?_
      change (((QNN.mkPos (q * arithGeomNum p q k) (q ^ (k + 1)) (Nat.pow_pos (by omega))).add
        (QNN.mkPos ((k + 1) * p ^ k * q) (q ^ (k + 1)) (Nat.pow_pos (by omega)))).le
        (QNN.mkPos (q * arithGeomNum p q k + (k + 1) * p ^ k * q) (q ^ (k + 1)) (Nat.pow_pos (by omega))))
      unfold QNN.le QNN.add QNN.mkPos; dsimp only
      rw [← Nat.add_mul, Nat.mul_assoc]; exact Nat.le_refl _
  refine QNN.le_trans (hbridge m) ?_
  unfold QNN.le QNN.mkPos; dsimp only
  have hle := arithGeomNum_le p q (by omega) m
  have hpow : q ^ (m + 2) = q * q * q ^ m := by
    rw [Nat.pow_succ, Nat.pow_succ]; ac_rfl
  rw [Nat.mul_comm ((q - p) * (q - p)) (arithGeomNum p q m), hpow] at hle
  exact hle

/-! ============================================================================
    PART A: N-Level Nested Covering Towers & Discrete p-Curvature
            (`NestedTower`, `NestedPCurv`)
    ============================================================================ -/

/-- A reversible deterministic state-transition system over action alphabet `Act`. -/
structure RevSystem (Act : Type) where
  State : Type
  step : Act → State → State
  invStep : Act → State → State
  left_inv : ∀ a s, invStep a (step a s) = s
  right_inv : ∀ a s, step a (invStep a s) = s

def RevSystem.runWord {Act : Type} (S : RevSystem Act) : List Act → S.State → S.State
  | [], s => s
  | a :: w, s => S.runWord w (S.step a s)

def RevSystem.runWordInv {Act : Type} (S : RevSystem Act) : List Act → S.State → S.State
  | [], s => s
  | a :: w, s => S.invStep a (S.runWordInv w s)

def RevSystem.Connected {Act : Type} (S : RevSystem Act) : Prop :=
  ∀ s₁ s₂ : S.State, ∃ w : List Act, S.runWord w s₁ = s₂

private theorem RevSystem.runWord_append {Act : Type} (S : RevSystem Act)
    (w₁ w₂ : List Act) (s : S.State) :
    S.runWord (w₁ ++ w₂) s = S.runWord w₂ (S.runWord w₁ s) := by
  induction w₁ generalizing s with
  | nil => rfl
  | cons a w ih => exact ih (S.step a s)

/-- Surjective equivariant covering projection `π : Top → Base`. -/
structure CoverLift {Act : Type} (Top Base : RevSystem Act) where
  proj : Top.State → Base.State
  surj : Function.Surjective proj
  equivariant : ∀ a s, proj (Top.step a s) = Base.step a (proj s)

def CoverLift.id {Act : Type} (S : RevSystem Act) : CoverLift S S where
  proj := fun s => s
  surj := fun s => ⟨s, rfl⟩
  equivariant := fun _ _ => rfl

def CoverLift.comp {Act : Type} {S₂ S₁ S₀ : RevSystem Act}
    (f : CoverLift S₂ S₁) (g : CoverLift S₁ S₀) : CoverLift S₂ S₀ where
  proj := fun s => g.proj (f.proj s)
  surj := fun s₀ => by
    rcases g.surj s₀ with ⟨s₁, hs₁⟩
    rcases f.surj s₁ with ⟨s₂, hs₂⟩
    exact ⟨s₂, by dsimp only; rw [hs₂, hs₁]⟩
  equivariant := fun a s => by rw [f.equivariant, g.equivariant]

theorem CoverLift.inv_equivariant {Act : Type} {Top Base : RevSystem Act}
    (π : CoverLift Top Base) (a : Act) (s : Top.State) :
    π.proj (Top.invStep a s) = Base.invStep a (π.proj s) := by
  have h := π.equivariant a (Top.invStep a s)
  rw [Top.right_inv] at h
  have h2 := congrArg (Base.invStep a) h
  rw [Base.left_inv] at h2
  exact h2.symm

theorem CoverLift.runWord_equivariant {Act : Type} {Top Base : RevSystem Act}
    (π : CoverLift Top Base) (w : List Act) (s : Top.State) :
    π.proj (Top.runWord w s) = Base.runWord w (π.proj s) := by
  induction w generalizing s with
  | nil => rfl
  | cons a w ih =>
    simp only [RevSystem.runWord]
    rw [ih (Top.step a s), π.equivariant]

theorem CoverLift.runWordInv_equivariant {Act : Type} {Top Base : RevSystem Act}
    (π : CoverLift Top Base) (w : List Act) (s : Top.State) :
    π.proj (Top.runWordInv w s) = Base.runWordInv w (π.proj s) := by
  induction w generalizing s with
  | nil => rfl
  | cons a w ih =>
    simp only [RevSystem.runWordInv]
    rw [π.inv_equivariant, ih s]

/-- Deck automorphism of a covering lift `π : Top → Base`. -/
structure DeckAut {Act : Type} {Top Base : RevSystem Act} (π : CoverLift Top Base) where
  toFun : Top.State → Top.State
  invFun : Top.State → Top.State
  left_inv : ∀ s, invFun (toFun s) = s
  right_inv : ∀ s, toFun (invFun s) = s
  equivariant : ∀ a s, toFun (Top.step a s) = Top.step a (toFun s)
  fiber_preserving : ∀ s, π.proj (toFun s) = π.proj s

private theorem DeckAut.runWord_equivariant {Act : Type} {Top Base : RevSystem Act}
    {π : CoverLift Top Base} (σ : DeckAut π) (w : List Act) (s : Top.State) :
    σ.toFun (Top.runWord w s) = Top.runWord w (σ.toFun s) := by
  induction w generalizing s with
  | nil => rfl
  | cons a w ih =>
    simp only [RevSystem.runWord]
    rw [ih (Top.step a s), σ.equivariant]

def CoverLift.Regular {Act : Type} {Top Base : RevSystem Act} (π : CoverLift Top Base) : Prop :=
  ∀ s₁ s₂ : Top.State, π.proj s₁ = π.proj s₂ → ∃ σ : DeckAut π, σ.toFun s₁ = s₂

structure CoverIso {Act : Type} {Top₁ Top₂ Base : RevSystem Act}
    (π₁ : CoverLift Top₁ Base) (π₂ : CoverLift Top₂ Base) where
  toFun : Top₁.State → Top₂.State
  invFun : Top₂.State → Top₁.State
  left_inv : ∀ s, invFun (toFun s) = s
  right_inv : ∀ s, toFun (invFun s) = s
  equivariant : ∀ a s, toFun (Top₁.step a s) = Top₂.step a (toFun s)
  proj_compat : ∀ s, π₂.proj (toFun s) = π₁.proj s

/-- Inductive N-level nested reversible covering tower with per-level visit multiplicities `r`. -/
structure NestedTower (Act : Type) where
  level : Nat → RevSystem Act
  down : ∀ k : Nat, CoverLift (level (k + 1)) (level k)
  visitMult : Nat → Nat

/-- Composite total visit count `∏_{k=0}^{N-1} r(k)` across `N` nested loop levels. -/
def totalVisits (r : Nat → Nat) : Nat → Nat
  | 0 => 1
  | N + 1 => totalVisits r N * r N

/-- Repeat an action word `k` times sequentially. -/
def repeatWord {Act : Type} (w : List Act) : Nat → List Act
  | 0 => []
  | k + 1 => repeatWord w k ++ w

private theorem repeatWord_add {Act : Type} (w : List Act) (a b : Nat) :
    repeatWord w (a + b) = repeatWord w a ++ repeatWord w b := by
  induction b with
  | zero => simp [repeatWord]
  | succ k ih =>
    rw [Nat.add_succ, repeatWord, ih, repeatWord, List.append_assoc]

private theorem repeatWord_mul {Act : Type} (w : List Act) (a b : Nat) :
    repeatWord w (a * b) = repeatWord (repeatWord w a) b := by
  induction b with
  | zero => rfl
  | succ k ih =>
    rw [Nat.mul_succ, repeatWord_add, ih, repeatWord]

/-- Composite covering projection `level (k + m) → level k`. -/
def NestedTower.projDown {Act : Type} (T : NestedTower Act) (k : Nat) :
    (m : Nat) → CoverLift (T.level (k + m)) (T.level k)
  | 0 => CoverLift.id (T.level k)
  | m + 1 => (T.down (k + m)).comp (T.projDown k m)

/-- Composite covering projection from arbitrary nesting degree `N` down to base level `0`. -/
def NestedTower.projToBase {Act : Type} (T : NestedTower Act) :
    (N : Nat) → CoverLift (T.level N) (T.level 0)
  | 0 => CoverLift.id (T.level 0)
  | N + 1 => (T.down N).comp (T.projToBase N)

/-- **A1 (Inductive N-Level Word Equivariance):**
    Action-word execution commutes with the composite projection across arbitrary nesting degree `N`. -/
theorem nestedTower_word_equivariant {Act : Type} (T : NestedTower Act)
    (N : Nat) (w : List Act) (s : (T.level N).State) :
    (T.projToBase N).proj ((T.level N).runWord w s) =
      (T.level 0).runWord w ((T.projToBase N).proj s) :=
  (T.projToBase N).runWord_equivariant w s

/-- **A2 (Inductive N-Level Inverse-Word Equivariance):**
    Inverse-word execution commutes with the composite projection across arbitrary nesting degree `N`. -/
theorem nestedTower_invWord_equivariant {Act : Type} (T : NestedTower Act)
    (N : Nat) (w : List Act) (s : (T.level N).State) :
    (T.projToBase N).proj ((T.level N).runWordInv w s) =
      (T.level 0).runWordInv w ((T.projToBase N).proj s) :=
  (T.projToBase N).runWordInv_equivariant w s

/-- **A3 (Lossless Base-to-N Observable Lifting & Deck Invariance):**
    Any observable defined at base level `0` lifts losslessly to arbitrary nesting degree `N`,
    and is strictly invariant under all deck automorphisms of the N-level tower. -/
theorem nestedTower_observable_lossless_lift {Act Out : Type} (T : NestedTower Act)
    (N : Nat) (readout : (T.level 0).State → Out)
    (σ : DeckAut (T.projToBase N)) (w : List Act) (s : (T.level N).State) :
    readout ((T.projToBase N).proj ((T.level N).runWord w (σ.toFun s))) =
      readout ((T.level 0).runWord w ((T.projToBase N).proj s)) := by
  rw [nestedTower_word_equivariant, σ.fiber_preserving]

/-- **A4 (Unique Deck-Automorphism Determination on Connected Regular N-Towers):**
    Between any two level-`N` states in the same base fiber of a connected regular N-tower,
    there is a pointwise-unique deck automorphism mapping one to the other. -/
theorem nestedTower_deck_aut_unique_on_connected_regular {Act : Type} (T : NestedTower Act)
    (N : Nat) (hconn : (T.level N).Connected) (hreg : (T.projToBase N).Regular)
    (s₁ s₂ : (T.level N).State)
    (hfiber : (T.projToBase N).proj s₁ = (T.projToBase N).proj s₂) :
    ∃ σ : DeckAut (T.projToBase N), σ.toFun s₁ = s₂ ∧
      ∀ τ : DeckAut (T.projToBase N), τ.toFun s₁ = s₂ → ∀ s, τ.toFun s = σ.toFun s := by
  rcases hreg s₁ s₂ hfiber with ⟨σ, hσ⟩
  refine ⟨σ, hσ, ?_⟩
  intro τ hτ s
  rcases hconn s₁ s with ⟨w, rfl⟩
  rw [τ.runWord_equivariant, σ.runWord_equivariant, hτ, hσ]

/-- **A5 (N-Tower Covering-Isomorphism Uniqueness up to Unique Deck Automorphism):**
    Any two compatible N-level tower isomorphisms into a connected regular target tower
    differ by a pointwise-unique deck automorphism. -/
theorem nestedTower_cover_iso_unique_up_to_deck {Act : Type}
    {T₁ T₂ : NestedTower Act} (N : Nat)
    (hBase : T₁.level 0 = T₂.level 0)
    (hconn₁ : (T₁.level N).Connected) (hconn₂ : (T₂.level N).Connected)
    (hreg₂ : (T₂.projToBase N).Regular)
    (π₁ : CoverLift (T₁.level N) (T₂.level 0))
    (φ ψ : CoverIso π₁ (T₂.projToBase N)) (s₀ : (T₁.level N).State) :
    ∃ σ : DeckAut (T₂.projToBase N),
      (∀ s, ψ.toFun s = σ.toFun (φ.toFun s)) ∧
      (∀ τ : DeckAut (T₂.projToBase N),
        (∀ s, ψ.toFun s = τ.toFun (φ.toFun s)) → ∀ t, τ.toFun t = σ.toFun t) := by
  have _ := hBase
  have hfiber : (T₂.projToBase N).proj (φ.toFun s₀) = (T₂.projToBase N).proj (ψ.toFun s₀) := by
    rw [φ.proj_compat, ψ.proj_compat]
  rcases hreg₂ (φ.toFun s₀) (ψ.toFun s₀) hfiber with ⟨σ, hσ⟩
  refine ⟨σ, ?_, ?_⟩
  · intro s
    rcases hconn₁ s₀ s with ⟨w, rfl⟩
    have hOrbit : ∀ (u : (T₁.level N).State), ψ.toFun u = σ.toFun (φ.toFun u) →
        ∀ word : List Act,
          ψ.toFun ((T₁.level N).runWord word u) = σ.toFun (φ.toFun ((T₁.level N).runWord word u)) := by
      intro u hu word
      induction word generalizing u with
      | nil => exact hu
      | cons a rest ih =>
        simp only [RevSystem.runWord]
        apply ih ((T₁.level N).step a u)
        rw [ψ.equivariant, φ.equivariant, σ.equivariant, hu]
    exact hOrbit s₀ hσ.symm w
  · intro τ hτ t
    rcases hconn₂ (φ.toFun s₀) t with ⟨w, rfl⟩
    rw [τ.runWord_equivariant, σ.runWord_equivariant, ← hτ s₀, hσ]

/-- **A6 (Multiplicative Nested-Visit Composition & Base Equivariance):**
    Executing `totalVisits T.visitMult (N + 1)` repetitions of a word `w` at level `N + 1`
    factors as `T.visitMult N` outer iterations of the level-`N` composite visit word,
    and projects equivariantly down to level `0`. -/
theorem nestedTower_visit_product_composition {Act : Type} (T : NestedTower Act)
    (N : Nat) (w : List Act) (s : (T.level (N + 1)).State) :
    (T.projToBase (N + 1)).proj
        ((T.level (N + 1)).runWord (repeatWord w (totalVisits T.visitMult (N + 1))) s) =
      (T.level 0).runWord
        (repeatWord (repeatWord w (totalVisits T.visitMult N)) (T.visitMult N))
        ((T.projToBase (N + 1)).proj s) := by
  rw [totalVisits, repeatWord_mul]
  exact nestedTower_word_equivariant T (N + 1) _ s

/-- Positive visit multiplicities at every nesting level preserve strict positivity of `totalVisits`. -/
theorem totalVisits_pos (r : Nat → Nat) (N : Nat) (hr : ∀ k, k < N → 0 < r k) :
    0 < totalVisits r N := by
  induction N with
  | zero => exact Nat.succ_pos 0
  | succ k ih =>
    unfold totalVisits
    exact Nat.mul_pos (ih (fun j hj => hr j (Nat.lt_succ_of_lt hj))) (hr k (Nat.lt_succ_self k))

/-! ### Discrete `p`-Curvature & N-Level Unipotent vs. Cyclic-Cover Obstructions (`NestedPCurv`) -/

/-- Unital discrete `p`-curvature `Ψ_p(Φ) = Φ^p - I` over any commutative ring `R`. -/
def unitalPCurv {d : Nat} {R : Type u} [CRing R] (p : Nat) (Phi : Mat d R) : Mat d R :=
  RMat.sub (Mat.pow Phi p) Mat.one

/-- **A7 (Closed-Form Unipotent Shear `p`-Curvature Law):**
    For any square-zero shear `E` (`E² = 0`) in any dimension `d` over any ring `R`,
    `(I + E)^p = I + p • E` and `unitalPCurv p (I + E) = p • E`. -/
theorem unipotent_shear_pCurv_exact {d : Nat} {R : Type u} [CRing R]
    (E : Mat d R) (hE2 : RMat.mul E E = RMat.zero) (p : Nat) :
    Mat.pow (RMat.add Mat.one E) p = RMat.add Mat.one (Mat.natSMul p E) ∧
    unitalPCurv p (RMat.add Mat.one E) = Mat.natSMul p E := by
  have hpow : ∀ k : Nat, Mat.pow (RMat.add Mat.one E) k = RMat.add Mat.one (Mat.natSMul k E) := by
    intro k
    induction k with
    | zero => rw [Mat.pow_zero, Mat.natSMul_zero, RMat.add_zero]
    | succ m ih =>
      rw [Mat.pow_succ, ih, RMat.mul_add, RMat.add_mul, RMat.add_mul,
          Mat.one_mul, Mat.one_mul, Mat.mul_one, Mat.natSMul_mul_left, hE2]
      have hzero : Mat.natSMul m (RMat.zero : Mat d R) = RMat.zero := by
        apply RMat.ext; intro i j; exact CRing.natMul_zero_right m
      rw [hzero, RMat.add_zero, RMat.add_assoc, Mat.natSMul_succ]
  refine ⟨hpow p, ?_⟩
  unfold unitalPCurv
  rw [hpow p, RMat.add_sub_cancel_left]

/-- **A8 (Integral Unipotent Obstruction to Finite-Cover Trivialization):**
    Over `Int`, any nonzero square-zero shear `E` (`E² = 0`, `∃ i j, E i j ≠ 0`) prevents
    finite-cover trivialization at EVERY order `p > 0`, even up to arbitrary `GL(d, Int)` gauge. -/
theorem unipotent_shear_int_obstruction {d : Nat}
    (E : Mat d Int) (hE2 : RMat.mul E E = RMat.zero)
    (hNe : ∃ i j, E i j ≠ 0) (p : Nat) (hp : 0 < p) :
    unitalPCurv p (RMat.add Mat.one E) ≠ RMat.zero ∧
    ∀ G : GLMat d Int, Mat.pow (GLMat.conj G (RMat.add Mat.one E)) p ≠ Mat.one := by
  have hpc := (unipotent_shear_pCurv_exact E hE2 p).2
  have hNeZero : unitalPCurv p (RMat.add Mat.one E) ≠ RMat.zero := by
    intro h0
    rw [hpc] at h0
    rcases hNe with ⟨i, j, hij⟩
    have hEntry := congrFun (congrFun h0 i) j
    change CRing.natMul p (E i j) = (0 : Int) at hEntry
    rw [int_natMul_eq] at hEntry
    rcases Int.mul_eq_zero.mp hEntry with hp0 | he0
    · omega
    · exact hij he0
  refine ⟨hNeZero, ?_⟩
  intro G hG
  rw [GLMat.conj_pow] at hG
  have h1 := congrArg (GLMat.conj G.symm) hG
  rw [GLMat.conj_symm_cancel, GLMat.conj_one] at h1
  apply hNeZero
  unfold unitalPCurv
  rw [h1, RMat.sub_self]

/-- Elementary `2 × 2` nilpotent shear matrix `E_01 = [[0, 1], [0, 0]]` over any ring `R`. -/
def unitShear2 (R : Type u) [CRing R] : Mat 2 R :=
  fun i j => if i.val = 0 ∧ j.val = 1 then CRing.one else CRing.zero

private theorem unitShear2_sq (R : Type u) [CRing R] :
    RMat.mul (unitShear2 R) (unitShear2 R) = RMat.zero := by
  apply RMat.ext; intro i j
  change CRing.add
      (CRing.add CRing.zero
        (CRing.mul (if i.val = 0 ∧ (0 : Nat) = 1 then (CRing.one : R) else CRing.zero)
                   (if (0 : Nat) = 0 ∧ j.val = 1 then (CRing.one : R) else CRing.zero)))
      (CRing.mul (if i.val = 0 ∧ (1 : Nat) = 1 then (CRing.one : R) else CRing.zero)
                 (if (1 : Nat) = 0 ∧ j.val = 1 then (CRing.one : R) else CRing.zero)) =
    CRing.zero
  simp [CRing.zero_mul, CRing.mul_zero, CRing.add_zero]

/-- **A9 (Characteristic-`p` Quantization Blindness vs. Coprime Sensitivity):**
    Reducing ANY square-zero integral shear `I + E` modulo `p > 0` collapses its unital
    `p`-curvature identically to `0`, whereas for `E_01` and `p > 1`, `unitalPCurv q = 0 ↔ p ∣ q`. -/
theorem unipotent_shear_char_p_collapse {d : Nat} (p : Nat) [hp : Pos p]
    (E : Mat d Int) (hE2 : RMat.mul E E = RMat.zero) :
    unitalPCurv p (Mat.mapMat (modPHom p) (RMat.add Mat.one E)) = RMat.zero := by
  rw [Mat.mapMat_add, Mat.mapMat_one]
  have hE2p : RMat.mul (Mat.mapMat (modPHom p) E) (Mat.mapMat (modPHom p) E) = RMat.zero := by
    rw [← Mat.mapMat_mul, hE2, Mat.mapMat_zero]
  rw [(unipotent_shear_pCurv_exact (Mat.mapMat (modPHom p) E) hE2p p).2]
  apply RMat.ext; intro i j
  exact zmod_natMul_char p (Mat.mapMat (modPHom p) E i j)

/-- Companion coprime separation for unit shear `I + E_01` mod `p > 1`:
    modular `q`-curvature vanishes iff `p ∣ q`. -/
theorem unipotent_unitShear_mod_p_iff_dvd (p : Nat) [hp : Pos p] (hp1 : 1 < p) (q : Nat) :
    unitalPCurv q (Mat.mapMat (modPHom p) (RMat.add Mat.one (unitShear2 Int))) = RMat.zero ↔
      p ∣ q := by
  have hmap : Mat.mapMat (modPHom p) (unitShear2 Int) = unitShear2 (ZMod p) := by
    apply RMat.ext; intro i j
    unfold unitShear2 Mat.mapMat; dsimp only
    split
    · exact (modPHom p).map_one
    · exact (modPHom p).map_zero
  rw [Mat.mapMat_add, Mat.mapMat_one, hmap,
      (unipotent_shear_pCurv_exact (unitShear2 (ZMod p)) (unitShear2_sq (ZMod p)) q).2]
  constructor
  · intro h0
    have h01 := congrFun (congrFun h0 ⟨0, by decide⟩) ⟨1, by decide⟩
    have hval := congrArg Fin.val h01
    change (CRing.natMul q (CRing.one : ZMod p)).val = 0 at hval
    rw [zmod_natMul_val] at hval
    have hone : (CRing.one : ZMod p).val = 1 := Nat.mod_eq_of_lt hp1
    rw [hone, Nat.mul_one] at hval
    exact Nat.dvd_of_mod_eq_zero hval
  · intro hdvd
    rcases hdvd with ⟨k, rfl⟩
    apply RMat.ext; intro i j
    apply Fin.ext
    change (CRing.natMul (p * k) (unitShear2 (ZMod p) i j)).val = 0
    rw [zmod_natMul_val, Nat.mul_assoc]
    exact Nat.mul_mod_right p _

/-- Ordered product of `N` level transport operators `Φ(N-1) * ... * Φ(0)`. -/
def nestedMatProd {d : Nat} {R : Type u} [CRing R] : {N : Nat} → (Fin N → Mat d R) → Mat d R
  | 0, _ => Mat.one
  | N + 1, Phi => RMat.mul (Phi (Fin.last N)) (nestedMatProd (fun k : Fin N => Phi k.castSucc))

private theorem mat_pow_mul_of_comm {d : Nat} {R : Type u} [CRing R]
    (A B : Mat d R) (hcomm : RMat.mul A B = RMat.mul B A) :
    ∀ m : Nat, Mat.pow (RMat.mul A B) m = RMat.mul (Mat.pow A m) (Mat.pow B m) := by
  have hcomm_pow_right : ∀ k : Nat, RMat.mul B (Mat.pow A k) = RMat.mul (Mat.pow A k) B := by
    intro k
    induction k with
    | zero => rw [Mat.pow_zero, Mat.mul_one, Mat.one_mul]
    | succ j ih =>
      rw [Mat.pow_succ, ← RMat.mul_assoc, ih, RMat.mul_assoc, ← hcomm, ← RMat.mul_assoc]
  intro m
  induction m with
  | zero => rw [Mat.pow_zero, Mat.pow_zero, Mat.pow_zero, Mat.one_mul]
  | succ k ih =>
    rw [Mat.pow_succ, ih, Mat.pow_succ, Mat.pow_succ]
    calc RMat.mul (RMat.mul (Mat.pow A k) (Mat.pow B k)) (RMat.mul A B)
        = RMat.mul (Mat.pow A k) (RMat.mul (Mat.pow B k) (RMat.mul A B)) := RMat.mul_assoc _ _ _
      _ = RMat.mul (Mat.pow A k) (RMat.mul (RMat.mul (Mat.pow B k) A) B) := by
            rw [← RMat.mul_assoc (Mat.pow B k) A B]
      _ = RMat.mul (Mat.pow A k) (RMat.mul (RMat.mul A (Mat.pow B k)) B) := by
            have hBA : ∀ j : Nat, RMat.mul (Mat.pow B j) A = RMat.mul A (Mat.pow B j) := by
              intro j
              induction j with
              | zero => rw [Mat.pow_zero, Mat.one_mul, Mat.mul_one]
              | succ t iht =>
                rw [Mat.pow_succ, RMat.mul_assoc, ← hcomm, ← RMat.mul_assoc, iht, RMat.mul_assoc]
            rw [hBA k]
      _ = RMat.mul (Mat.pow A k) (RMat.mul A (RMat.mul (Mat.pow B k) B)) := by
            rw [RMat.mul_assoc A (Mat.pow B k) B]
      _ = RMat.mul (RMat.mul (Mat.pow A k) A) (RMat.mul (Mat.pow B k) B) :=
            (RMat.mul_assoc _ _ _).symm

/-- **A10 (Simultaneous Trivialization of N-Level Finite-Order Cyclic Covers):**
    If each level `k : Fin N` trivializes on a finite cyclic cover of order `m_k`
    (up to arbitrary `GL(d, R)` gauge `G_k`) and `∀ k, m_k ∣ M`, then EVERY level `k`
    simultaneously has vanishing unital `M`-curvature; moreover, if the level operators
    commute pairwise, their N-level composite product also trivializes at `M`. -/
theorem nested_cyclic_covers_simultaneous_trivialization {N d : Nat} {R : Type u} [CRing R]
    (Phi : Fin N → Mat d R) (m : Fin N → Nat) (M : Nat)
    (hcov : ∀ k : Fin N, ∃ G : GLMat d R, Mat.pow (GLMat.conj G (Phi k)) (m k) = Mat.one)
    (hdvd : ∀ k : Fin N, m k ∣ M) :
    (∀ k : Fin N, unitalPCurv M (Phi k) = RMat.zero) ∧
    ((∀ i j : Fin N, RMat.mul (Phi i) (Phi j) = RMat.mul (Phi j) (Phi i)) →
      unitalPCurv M (nestedMatProd Phi) = RMat.zero) := by
  have hpowM : ∀ k : Fin N, Mat.pow (Phi k) M = Mat.one := by
    intro k
    rcases hcov k with ⟨G, hG⟩
    rcases hdvd k with ⟨q, hq⟩
    rw [GLMat.conj_pow] at hG
    have h1 := congrArg (GLMat.conj G.symm) hG
    rw [GLMat.conj_symm_cancel, GLMat.conj_one] at h1
    rw [hq, Mat.pow_mul, h1, Mat.one_pow]
  refine ⟨fun k => by unfold unitalPCurv; rw [hpowM k, RMat.sub_self], ?_⟩
  intro hcomm
  have hprodPow : ∀ (K : Nat) (F : Fin K → Mat d R),
      (∀ i j, RMat.mul (F i) (F j) = RMat.mul (F j) (F i)) →
      (∀ k, Mat.pow (F k) M = Mat.one) →
      Mat.pow (nestedMatProd F) M = Mat.one := by
    intro K
    induction K with
    | zero =>
      intro _ _ _
      exact Mat.one_pow M
    | succ K ih =>
      intro F hFcomm hFpow
      simp only [nestedMatProd]
      have hcommLast : RMat.mul (F (Fin.last K)) (nestedMatProd (fun i : Fin K => F i.castSucc)) =
          RMat.mul (nestedMatProd (fun i : Fin K => F i.castSucc)) (F (Fin.last K)) := by
        have haux : ∀ (L : Nat) (A : Mat d R) (H : Fin L → Mat d R),
            (∀ i, RMat.mul A (H i) = RMat.mul (H i) A) →
            RMat.mul A (nestedMatProd H) = RMat.mul (nestedMatProd H) A := by
          intro L
          induction L with
          | zero => intro A _ _; simp only [nestedMatProd, Mat.mul_one, Mat.one_mul]
          | succ L ihL =>
            intro A H hAH
            simp only [nestedMatProd]
            rw [← RMat.mul_assoc, hAH (Fin.last L), RMat.mul_assoc,
                ihL A (fun i => H i.castSucc) (fun i => hAH i.castSucc), ← RMat.mul_assoc]
        exact haux K (F (Fin.last K)) (fun i => F i.castSucc)
          (fun i => hFcomm (Fin.last K) i.castSucc)
      rw [mat_pow_mul_of_comm _ _ hcommLast M, hFpow (Fin.last K),
          ih (fun i => F i.castSucc)
            (fun i j => hFcomm i.castSucc j.castSucc)
            (fun i => hFpow i.castSucc),
          Mat.one_mul]
  unfold unitalPCurv
  rw [hprodPow N Phi hcomm hpowM, RMat.sub_self]

/-- **A11 (Single-Level Unipotent Obstruction Breaks N-Tower Trivialization over `Int`):**
    If ANY level `k₀ : Fin N` of an N-level integral tower carries a nonzero unipotent shear
    `I + E`, then NO common finite order `M > 0` trivializes the tower over `Int`, even though
    for every `p > 0` dividing `M`, level `k₀`'s `M`-curvature collapses identically mod `p`. -/
theorem nested_level_unipotent_obstruction_breaks_tower {N d : Nat}
    (Phi : Fin N → Mat d Int) (k₀ : Fin N) (E : Mat d Int)
    (hLevel : Phi k₀ = RMat.add Mat.one E)
    (hE2 : RMat.mul E E = RMat.zero) (hNe : ∃ i j, E i j ≠ 0) :
    (∀ M : Nat, 0 < M → ¬ (∀ k : Fin N, unitalPCurv M (Phi k) = RMat.zero)) ∧
    (∀ (p M : Nat) [Pos p], p ∣ M →
      unitalPCurv M (Mat.mapMat (modPHom p) (Phi k₀)) = RMat.zero) := by
  constructor
  · intro M hM hall
    have hk := hall k₀
    rw [hLevel] at hk
    exact (unipotent_shear_int_obstruction E hE2 hNe M hM).1 hk
  · intro p M _ hpM
    rcases hpM with ⟨q, rfl⟩
    rw [hLevel]
    have hbase := unipotent_shear_char_p_collapse p E hE2
    have hpowP : Mat.pow (Mat.mapMat (modPHom p) (RMat.add Mat.one E)) p = Mat.one :=
      (RMat.sub_eq_zero_iff _ _).mp hbase
    unfold unitalPCurv
    rw [Mat.pow_mul, hpowP, Mat.one_pow, RMat.sub_self]

/-! ============================================================================
    PART B: Recursive N-Degree Schur-Kreiss Shear Compounding vs.
            Positive-Gate / Normal Stability & Hierarchical Early Exit
    ============================================================================ -/

/-- Exact 2D integer vector for 2×2 Schur-Kreiss dynamics. -/
structure Vec2 where
  x : Int
  y : Int
deriving DecidableEq, Repr

def Vec2.normSq (v : Vec2) : Int := v.x * v.x + v.y * v.y

/-- Exact 2×2 integer matrix. -/
structure Mat2 where
  a : Int
  b : Int
  c : Int
  d : Int
deriving DecidableEq, Repr

namespace Mat2

def eye : Mat2 := ⟨1, 0, 0, 1⟩
def transpose (M : Mat2) : Mat2 := ⟨M.a, M.c, M.b, M.d⟩
def mul (A B : Mat2) : Mat2 :=
  ⟨A.a * B.a + A.b * B.c, A.a * B.b + A.b * B.d,
   A.c * B.a + A.d * B.c, A.c * B.b + A.d * B.d⟩
def sub (A B : Mat2) : Mat2 := ⟨A.a - B.a, A.b - B.b, A.c - B.c, A.d - B.d⟩
def apply (M : Mat2) (v : Vec2) : Vec2 := ⟨M.a * v.x + M.b * v.y, M.c * v.x + M.d * v.y⟩
def frobSq (M : Mat2) : Int := M.a * M.a + M.b * M.b + M.c * M.c + M.d * M.d
def commutatorNormSq (M : Mat2) : Int :=
  ((M.transpose.mul M).sub (M.mul M.transpose)).frobSq

def pow (M : Mat2) : Nat → Mat2
  | 0 => eye
  | k + 1 => (pow M k).mul M

theorem mul_assoc (A B C : Mat2) : (A.mul B).mul C = A.mul (B.mul C) := by
  unfold mul
  simp only [Mat2.mk.injEq]
  refine ⟨?_, ?_, ?_, ?_⟩ <;>
  · rw [Int.add_mul, Int.add_mul, Int.mul_add, Int.mul_add]
    have e1 : A.a * B.a * C.a = A.a * (B.a * C.a) := Int.mul_assoc _ _ _
    have e2 : A.b * B.c * C.a = A.b * (B.c * C.a) := Int.mul_assoc _ _ _
    have e3 : A.a * B.b * C.c = A.a * (B.b * C.c) := Int.mul_assoc _ _ _
    have e4 : A.b * B.d * C.c = A.b * (B.d * C.c) := Int.mul_assoc _ _ _
    have e5 : A.a * B.a * C.b = A.a * (B.a * C.b) := Int.mul_assoc _ _ _
    have e6 : A.b * B.c * C.b = A.b * (B.c * C.b) := Int.mul_assoc _ _ _
    have e7 : A.a * B.b * C.d = A.a * (B.b * C.d) := Int.mul_assoc _ _ _
    have e8 : A.b * B.d * C.d = A.b * (B.d * C.d) := Int.mul_assoc _ _ _
    have e9 : A.c * B.a * C.a = A.c * (B.a * C.a) := Int.mul_assoc _ _ _
    have e10 : A.d * B.c * C.a = A.d * (B.c * C.a) := Int.mul_assoc _ _ _
    have e11 : A.c * B.b * C.c = A.c * (B.b * C.c) := Int.mul_assoc _ _ _
    have e12 : A.d * B.d * C.c = A.d * (B.d * C.c) := Int.mul_assoc _ _ _
    have e13 : A.c * B.a * C.b = A.c * (B.a * C.b) := Int.mul_assoc _ _ _
    have e14 : A.d * B.c * C.b = A.d * (B.c * C.b) := Int.mul_assoc _ _ _
    have e15 : A.c * B.b * C.d = A.c * (B.b * C.d) := Int.mul_assoc _ _ _
    have e16 : A.d * B.d * C.d = A.d * (B.d * C.d) := Int.mul_assoc _ _ _
    omega

theorem mul_eye (M : Mat2) : M.mul eye = M := by
  cases M; unfold mul eye; simp

theorem pow_add (M : Mat2) (a b : Nat) : M.pow (a + b) = (M.pow a).mul (M.pow b) := by
  induction b with
  | zero => exact (mul_eye (M.pow a)).symm
  | succ k ih => rw [Nat.add_succ, pow, ih, pow, mul_assoc]

theorem pow_mul (M : Mat2) (a b : Nat) : M.pow (a * b) = (M.pow a).pow b := by
  induction b with
  | zero => rfl
  | succ k ih => rw [Nat.mul_succ, pow_add, ih, pow]

end Mat2

/-- 2×2 upper-triangular Schur core `S(rho, eta) = [[rho, eta], [0, rho]]`. -/
def schurCore (rho eta : Int) : Mat2 := ⟨rho, eta, 0, rho⟩

/-- **B1 (Exact Closed-Form `k`-Step Power of 2×2 Schur Core):**
    `S(rho, eta)^k = [[rho^k, k * rho^(k-1) * eta], [0, rho^k]]` for all `k : Nat`. -/
theorem schur2_pow_exact (rho eta : Int) :
    ∀ k : Nat, (schurCore rho eta).pow k = ⟨rho ^ k, (k : Int) * rho ^ (k - 1) * eta, 0, rho ^ k⟩ := by
  intro k
  induction k with
  | zero =>
    unfold Mat2.pow Mat2.eye
    simp
  | succ m ih =>
    unfold Mat2.pow
    rw [ih]
    unfold schurCore Mat2.mul
    simp only [Mat2.mk.injEq]
    refine ⟨?_, ?_, ?_, ?_⟩
    · rw [Int.pow_succ]; omega
    · cases m with
      | zero => simp
      | succ n =>
        have h1 : n + 1 - 1 = n := by omega
        have h2 : n + 1 + 1 - 1 = n + 1 := by omega
        rw [h1, h2]
        have hcast : ((n + 1 + 1 : Nat) : Int) = ((n + 1 : Nat) : Int) + 1 := Int.natCast_succ (n + 1)
        rw [hcast, Int.add_mul, Int.add_mul, Int.one_mul, Int.pow_succ rho n]
        have ht : ((n + 1 : Nat) : Int) * rho ^ n * eta * rho =
            ((n + 1 : Nat) : Int) * (rho ^ n * rho) * eta := by ac_rfl
        rw [ht]
        omega
    · omega
    · rw [Int.pow_succ]; omega

/-- **B2 (Composition of Two 2×2 Schur Cores):**
    `S(r₁, e₁) * S(r₂, e₂) = S(r₁ * r₂, r₁ * e₂ + e₁ * r₂)`. -/
theorem schur2_comp_exact (r₁ e₁ r₂ e₂ : Int) :
    (schurCore r₁ e₁).mul (schurCore r₂ e₂) = schurCore (r₁ * r₂) (r₁ * e₂ + e₁ * r₂) := by
  unfold schurCore Mat2.mul
  simp

/-- Recursively nested `N`-level power `((S^r_0)^r_1 ... )^r_{N-1}`. -/
def nestedPowerMat2 (S : Mat2) (r : Nat → Nat) : Nat → Mat2
  | 0 => S
  | N + 1 => (nestedPowerMat2 S r N).pow (r N)

/-- **B3 (Exact N-Level Nested Power of a 2×2 Schur Core):**
    Nesting `N` loop levels with visit multiplicities `r(0), ..., r(N-1)` produces
    `S(rho, eta)^(totalVisits r N) = [[rho^K, K * rho^(K-1) * eta], [0, rho^K]]`. -/
theorem schur2_nested_power_exact (rho eta : Int) (r : Nat → Nat) (N : Nat) :
    nestedPowerMat2 (schurCore rho eta) r N =
      ⟨rho ^ (totalVisits r N),
       (totalVisits r N : Int) * rho ^ (totalVisits r N - 1) * eta,
       0,
       rho ^ (totalVisits r N)⟩ := by
  have hpow : ∀ n : Nat, nestedPowerMat2 (schurCore rho eta) r n =
      (schurCore rho eta).pow (totalVisits r n) := by
    intro n
    induction n with
    | zero =>
      unfold nestedPowerMat2 totalVisits
      simp only [Mat2.pow, Mat2.eye, schurCore, Mat2.mul]
      simp
    | succ k ih =>
      unfold nestedPowerMat2 totalVisits
      rw [ih, Mat2.pow_mul]
  rw [hpow N]
  exact schur2_pow_exact rho eta (totalVisits r N)

/-- Product of `N` normal scalar-gated Schur levels `∏_{k=0}^{N-1} S(g_k * rho_k, 0)`. -/
def normalGatedProd (g rho : Nat → Int) : Nat → Mat2
  | 0 => Mat2.eye
  | N + 1 => (normalGatedProd g rho N).mul (schurCore (g N * rho N) 0)

def intProd (f : Nat → Int) : Nat → Int
  | 0 => 1
  | N + 1 => intProd f N * f N

/-- **B4 (Normal / Zero-Shear Positive-Gate Monotone Non-Overshoot Across Arbitrary Nesting Degree `N`):**
    When shear vanishes (`eta = 0`) and every level `k < N` uses a strictly positive contractive
    scalar gate `0 < g_k ≤ q_k` and contractive eigenvalue `|rho_k| ≤ q_k` (representing
    `0 < g_k/q_k ≤ 1` and `|rho_k/q_k| ≤ 1`), the N-level composite operator is strictly diagonal
    with zero transient rebound: `‖(∏_k g_k rho_k) v‖² ≤ (∏_k q_k²)² ‖v‖²` for every `v` and `N`. -/
theorem normal_positive_gate_nested_monotone (g rho q : Nat → Int) (N : Nat)
    (hq : ∀ k, k < N → 0 < q k)
    (hg : ∀ k, k < N → 0 < g k ∧ g k ≤ q k)
    (hrho : ∀ k, k < N → -q k ≤ rho k ∧ rho k ≤ q k)
    (v : Vec2) :
    ((normalGatedProd g rho N).apply v).normSq ≤
      (intProd (fun k => q k * q k) N) * (intProd (fun k => q k * q k) N) * v.normSq := by
  have hdiag : ∀ n : Nat,
      normalGatedProd g rho n = schurCore (intProd (fun k => g k * rho k) n) 0 := by
    intro n
    induction n with
    | zero => rfl
    | succ k ih =>
      unfold normalGatedProd intProd
      rw [ih, schur2_comp_exact]
      unfold schurCore; simp
  have hbound : ∀ n : Nat,
      (∀ k, k < n → 0 < q k) →
      (∀ k, k < n → 0 < g k ∧ g k ≤ q k) →
      (∀ k, k < n → -q k ≤ rho k ∧ rho k ≤ q k) →
      (intProd (fun k => g k * rho k) n) * (intProd (fun k => g k * rho k) n) ≤
        (intProd (fun k => q k * q k) n) * (intProd (fun k => q k * q k) n) := by
    intro n
    induction n with
    | zero => intro _ _ _; unfold intProd; omega
    | succ k ih =>
      intro hqk hgk hrk
      unfold intProd
      have hprev := ih (fun j hj => hqk j (Nat.lt_succ_of_lt hj))
                       (fun j hj => hgk j (Nat.lt_succ_of_lt hj))
                       (fun j hj => hrk j (Nat.lt_succ_of_lt hj))
      have hqk_pos := hqk k (Nat.lt_succ_self k)
      have hgk_b := hgk k (Nat.lt_succ_self k)
      have hrk_b := hrk k (Nat.lt_succ_self k)
      have hq2_nn : 0 ≤ q k * q k := Int.mul_nonneg (by omega) (by omega)
      have hg2 : g k * g k ≤ q k * q k := Int.mul_le_mul hgk_b.2 hgk_b.2 (by omega) (by omega)
      have hr2 : rho k * rho k ≤ q k * q k := int_sq_le_sq_of_abs_le (by omega) hrk_b.1 hrk_b.2
      have hstep : (g k * rho k) * (g k * rho k) ≤ (q k * q k) * (q k * q k) := by
        rw [int_mul_pair_comm (g k) (rho k)]
        exact Int.mul_le_mul hg2 hr2 (int_sq_nonneg (rho k)) hq2_nn
      rw [int_mul_pair_comm (intProd (fun k => g k * rho k) k) (g k * rho k),
          int_mul_pair_comm (intProd (fun k => q k * q k) k) (q k * q k)]
      exact Int.mul_le_mul hprev hstep (int_sq_nonneg _) (int_sq_nonneg _)
  rw [hdiag N]
  unfold schurCore Mat2.apply Vec2.normSq
  simp only [Int.zero_mul, Int.add_zero, Int.zero_add]
  let P := intProd (fun k => g k * rho k) N
  let Q := intProd (fun k => q k * q k) N
  have hPQ : P * P ≤ Q * Q := hbound N hq hg hrho
  change (P * v.x) * (P * v.x) + (P * v.y) * (P * v.y) ≤ (Q * Q) * (v.x * v.x + v.y * v.y)
  rw [int_mul_pair_comm P v.x, int_mul_pair_comm P v.y, ← Int.mul_add]
  have hv_nn : 0 ≤ v.x * v.x + v.y * v.y := by
    have hx := int_sq_nonneg v.x
    have hy := int_sq_nonneg v.y
    omega
  exact Int.mul_le_mul_of_nonneg_right hPQ hv_nn

/-! ### Exponential-in-Nesting-Degree Shear Compounding Cascade `J_N(rho, eta)` -/

/-- `(N+1) × (N+1)` diagonal scalar matrix `rho • I`. -/
def diagScalarMat (n : Nat) (rho : Int) : Mat n Int :=
  fun i j => if i = j then rho else 0

/-- `(N+1) × (N+1)` upper-shift shear coupling matrix `eta • S_shift` coupling level `k+1` into `k`. -/
def upperShiftMat (N : Nat) (eta : Int) : Mat (N + 1) Int :=
  fun i j => if i.val + 1 = j.val then eta else 0

/-- N-level nested upper-bidiagonal Schur cascade `J_N(rho, eta) = rho • I + eta • S_shift`.
    Every nesting level has identical eigenvalue `rho`, coupled upward with off-diagonal shear `eta`. -/
def cascadeMat (N : Nat) (rho eta : Int) : Mat (N + 1) Int :=
  RMat.add (diagScalarMat (N + 1) rho) (upperShiftMat N eta)

/-- Unit impulse `e_N = (0, ..., 0, 1)` injected at the deepest nesting level `N`. -/
def basisLast (N : Nat) : Vec (N + 1) Int :=
  fun i => if i.val = N then 1 else 0

private theorem diagScalarMat_mulVec (n : Nat) (rho : Int) (v : Vec n Int) (i : Fin n) :
    RMat.mulVec (diagScalarMat n rho) v i = rho * v i := by
  change finSum (fun j : Fin n => (if i = j then rho else 0) * v j) = rho * v i
  have h : finSum (fun j : Fin n => (if i = j then rho else 0) * v j) =
           finSum (fun j : Fin n => if i = j then rho * v j else (0 : Int)) := by
    apply finSum_congr; intro j
    by_cases hij : i = j <;> simp [hij]
  rw [h]
  exact finSum_delta_right i (fun j => rho * v j)

private theorem upperShiftMat_mulVec (N : Nat) (eta : Int) (v : Vec (N + 1) Int) (i : Fin (N + 1)) :
    RMat.mulVec (upperShiftMat N eta) v i =
      if h : i.val + 1 < N + 1 then eta * v ⟨i.val + 1, h⟩ else 0 := by
  change finSum (fun j : Fin (N + 1) => (if i.val + 1 = j.val then eta else 0) * v j) = _
  split
  · rename_i hlt
    let k : Fin (N + 1) := ⟨i.val + 1, hlt⟩
    have h : finSum (fun j : Fin (N + 1) => (if i.val + 1 = j.val then eta else 0) * v j) =
             finSum (fun j : Fin (N + 1) => if j = k then eta * v j else (0 : Int)) := by
      apply finSum_congr; intro j
      have hiff : (i.val + 1 = j.val) ↔ (j = k) := by
        constructor
        · intro heq; apply Fin.ext; exact heq.symm
        · intro heq; rw [heq]
      by_cases hjk : j = k
      · have hval : i.val + 1 = j.val := hiff.mpr hjk
        simp [hjk, hval]
      · have hne : i.val + 1 ≠ j.val := fun heq => hjk (hiff.mp heq)
        simp [hjk, hne]
    rw [h]
    exact finSum_delta_left k (fun j => eta * v j)
  · rename_i hge
    have h : finSum (fun j : Fin (N + 1) => (if i.val + 1 = j.val then eta else 0) * v j) =
             finSum (fun _ : Fin (N + 1) => (0 : Int)) := by
      apply finSum_congr; intro j
      have hne : i.val + 1 ≠ j.val := by have := j.isLt; omega
      simp [hne]
    rw [h]
    exact finSum_zero (N + 1)

private theorem cascadeMat_mulVec (N : Nat) (rho eta : Int) (v : Vec (N + 1) Int) (i : Fin (N + 1)) :
    RMat.mulVec (cascadeMat N rho eta) v i =
      rho * v i + (if h : i.val + 1 < N + 1 then eta * v ⟨i.val + 1, h⟩ else 0) := by
  unfold cascadeMat
  rw [RMat.add_mulVec]
  change RMat.mulVec (diagScalarMat (N + 1) rho) v i + RMat.mulVec (upperShiftMat N eta) v i = _
  rw [diagScalarMat_mulVec, upperShiftMat_mulVec]

/-- **B5 (Upper-Triangularity and Uniform Spectrum of the N-Level Cascade):**
    `cascadeMat N rho eta` is strictly upper-triangular with all `N + 1` eigenvalues equal to `rho`. -/
theorem cascade_mat_upper_triangular_and_eigenvalues (N : Nat) (rho eta : Int) :
    (∀ i j : Fin (N + 1), j.val < i.val → cascadeMat N rho eta i j = 0) ∧
    (∀ i : Fin (N + 1), cascadeMat N rho eta i i = rho) := by
  constructor
  · intro i j hlt
    unfold cascadeMat RMat.add diagScalarMat upperShiftMat
    have h1 : i ≠ j := fun h => by subst h; omega
    have h2 : i.val + 1 ≠ j.val := by omega
    simp [h1, h2]; rfl
  · intro i
    unfold cascadeMat RMat.add diagScalarMat upperShiftMat
    simp
    exact Int.add_zero rho

/-- **B6 (Normal Zero-Shear Cascade Preserves Exact Contraction with Zero Overshoot):**
    When `eta = 0`, `‖(J_N(rho, 0))^t v‖² = (rho²)^t ‖v‖²` for EVERY nesting degree `N`,
    step `t`, and vector `v`. -/
theorem cascade_normal_zero_overshoot (N : Nat) (rho : Int) (v : Vec (N + 1) Int) (t : Nat) :
    Vec.normSq (RMat.mulVec (Mat.pow (cascadeMat N rho 0) t) v) =
      (rho * rho) ^ t * Vec.normSq v := by
  have hcoord : ∀ (k : Nat) (i : Fin (N + 1)),
      RMat.mulVec (Mat.pow (cascadeMat N rho 0) k) v i = rho ^ k * v i := by
    intro k
    induction k with
    | zero =>
      intro i
      rw [Mat.pow_zero, Mat.one_mulVec, Int.pow_zero, Int.one_mul]
    | succ m ih =>
      intro i
      rw [Mat.pow_succ_left, RMat.mulVec_mul, cascadeMat_mulVec]
      split
      · simp only [Int.zero_mul, Int.add_zero, ih, Int.pow_succ]
        ac_rfl
      · simp only [Int.add_zero, ih, Int.pow_succ]
        ac_rfl
  unfold Vec.normSq Vec.dot
  have hsum : finSum (fun i : Fin (N + 1) =>
      CRing.mul (RMat.mulVec (Mat.pow (cascadeMat N rho 0) t) v i)
                (RMat.mulVec (Mat.pow (cascadeMat N rho 0) t) v i)) =
      finSum (fun i : Fin (N + 1) => CRing.mul ((rho * rho) ^ t) (CRing.mul (v i) (v i))) := by
    apply finSum_congr; intro i
    change (RMat.mulVec (Mat.pow (cascadeMat N rho 0) t) v i) *
           (RMat.mulVec (Mat.pow (cascadeMat N rho 0) t) v i) =
           (rho * rho) ^ t * (v i * v i)
    rw [hcoord t i, int_mul_pair_comm (rho ^ t) (v i), int_pow_sq_eq rho t]
  rw [hsum, ← finSum_mul_left]
  rfl

/-- **B7 (Exact Closed-Form Exponential-in-Nesting-Degree Shear Compounding):**
    For arbitrary nesting degree `N`, iterating `J_N(rho, eta)` for `N` steps on unit impulse `e_N`
    yields exact top-level transient `(J_N^N e_N)_0 = eta^N` and bottom diagonal `(J_N^N e_N)_N = rho^N`. -/
theorem cascade_exponential_shear_compounding_exact (N : Nat) (rho eta : Int) :
    RMat.mulVec (Mat.pow (cascadeMat N rho eta) N) (basisLast N) ⟨0, Nat.succ_pos N⟩ = eta ^ N ∧
    RMat.mulVec (Mat.pow (cascadeMat N rho eta) N) (basisLast N) (Fin.last N) = rho ^ N := by
  let u : Nat → Vec (N + 1) Int := fun t => RMat.mulVec (Mat.pow (cascadeMat N rho eta) t) (basisLast N)
  have hzero : ∀ (t : Nat) (i : Fin (N + 1)), i.val + t < N → u t i = 0 := by
    intro t
    induction t with
    | zero =>
      intro i hi
      change RMat.mulVec Mat.one (basisLast N) i = 0
      rw [Mat.one_mulVec]
      unfold basisLast
      have hne : i.val ≠ N := by omega
      simp [hne]
    | succ k ih =>
      intro i hi
      change RMat.mulVec (Mat.pow (cascadeMat N rho eta) (k + 1)) (basisLast N) i = 0
      rw [Mat.pow_succ_left, RMat.mulVec_mul, cascadeMat_mulVec]
      have h1 : u k i = 0 := ih i (by omega)
      have hlt : i.val + 1 < N + 1 := by omega
      have h2 : u k ⟨i.val + 1, hlt⟩ = 0 := ih ⟨i.val + 1, hlt⟩ (by dsimp only; omega)
      change rho * u k i + (if h : i.val + 1 < N + 1 then eta * u k ⟨i.val + 1, h⟩ else 0) = 0
      simp [hlt, h1, h2]
  have hdiag_anti : ∀ (t : Nat) (i : Fin (N + 1)), i.val + t = N → u t i = eta ^ t := by
    intro t
    induction t with
    | zero =>
      intro i hi
      rw [Int.pow_zero]
      change RMat.mulVec Mat.one (basisLast N) i = 1
      rw [Mat.one_mulVec]
      unfold basisLast
      have heq : i.val = N := by omega
      simp [heq]
    | succ k ih =>
      intro i hi
      change RMat.mulVec (Mat.pow (cascadeMat N rho eta) (k + 1)) (basisLast N) i = eta ^ (k + 1)
      rw [Mat.pow_succ_left, RMat.mulVec_mul, cascadeMat_mulVec]
      have h1 : u k i = 0 := hzero k i (by omega)
      have hlt : i.val + 1 < N + 1 := by omega
      have h2 : u k ⟨i.val + 1, hlt⟩ = eta ^ k := ih ⟨i.val + 1, hlt⟩ (by dsimp only; omega)
      change rho * u k i + (if h : i.val + 1 < N + 1 then eta * u k ⟨i.val + 1, h⟩ else 0) = eta ^ (k + 1)
      simp only [hlt, dite_true]
      rw [h1, h2, Int.mul_zero, Int.zero_add, Int.pow_succ, Int.mul_comm]
  have hlast : ∀ t : Nat, u t (Fin.last N) = rho ^ t := by
    intro t
    induction t with
    | zero =>
      rw [Int.pow_zero]
      change RMat.mulVec Mat.one (basisLast N) (Fin.last N) = 1
      rw [Mat.one_mulVec]
      unfold basisLast Fin.last
      simp
    | succ k ih =>
      change RMat.mulVec (Mat.pow (cascadeMat N rho eta) (k + 1)) (basisLast N) (Fin.last N) = rho ^ (k + 1)
      rw [Mat.pow_succ_left, RMat.mulVec_mul, cascadeMat_mulVec]
      have hnot : ¬ ((Fin.last N).val + 1 < N + 1) := by simp [Fin.last]
      change rho * u k (Fin.last N) +
          (if h : (Fin.last N).val + 1 < N + 1 then eta * u k ⟨(Fin.last N).val + 1, h⟩ else 0) =
        rho ^ (k + 1)
      simp only [hnot, dite_false]
      rw [ih, Int.add_zero, Int.pow_succ, Int.mul_comm]
  exact ⟨hdiag_anti N ⟨0, Nat.succ_pos N⟩ (by simp), hlast N⟩

/-- **B8 (Exponential Transient Amplification Despite Strictly Contractive Eigenvalues):**
    Whenever `0 ≤ p < q < e` (every eigenvalue `ρ = p/q < 1`, shear `η = e/q > 1`),
    the squared norm of `(J_N(p, e)^N e_N)` is at least `(e²)^N` and strictly exceeds `(q²)^N`
    for every `N ≥ 1`, while the diagonal eigenvalue power `(p²)^N` decays strictly below `(q²)^N`. -/
theorem cascade_exponential_transient_amplification (N : Nat) (hN : 1 ≤ N)
    (p q e : Int) (hp : 0 ≤ p) (hpq : p < q) (hqe : q < e) :
    (p * p) ^ N < (q * q) ^ N ∧
    (q * q) ^ N < (e * e) ^ N ∧
    (e * e) ^ N ≤ Vec.normSq (RMat.mulVec (Mat.pow (cascadeMat N p e) N) (basisLast N)) := by
  have hp2q2 : p * p < q * q := by
    have h1 : p * p ≤ p * q := Int.mul_le_mul_of_nonneg_left (Int.le_of_lt hpq) hp
    have h2 : p * q < q * q := Int.mul_lt_mul_of_pos_right hpq (by omega)
    omega
  have hq2e2 : q * q < e * e := by
    have h1 : q * q < q * e := Int.mul_lt_mul_of_pos_left hqe (by omega)
    have h2 : q * e < e * e := Int.mul_lt_mul_of_pos_right hqe (by omega)
    omega
  refine ⟨int_pow_lt_pow_of_lt (int_sq_nonneg p) hp2q2 N hN,
          int_pow_lt_pow_of_lt (int_sq_nonneg q) hq2e2 N hN, ?_⟩
  have h0 := (cascade_exponential_shear_compounding_exact N p e).1
  unfold Vec.normSq Vec.dot
  have hge := finSum_int_ge_elem
    (fun i : Fin (N + 1) =>
      (RMat.mulVec (Mat.pow (cascadeMat N p e) N) (basisLast N) i) *
      (RMat.mulVec (Mat.pow (cascadeMat N p e) N) (basisLast N) i))
    (fun i => int_sq_nonneg _)
    ⟨0, Nat.succ_pos N⟩
  rw [h0, int_pow_sq_eq e N] at hge
  exact hge

/-- **B9 (Constructive Witness Comparing Flat `N = 1` vs. Nested `N = 2, 3, 4`):**
    With `ρ = 1/2 < 1` (`p = 1, q = 2`) and shear `η = 3` (`e = 6`), the normalized top-level
    transient amplitude `(J_N^N e_N)_0 / q^N` grows exponentially as `3, 9, 27, 81 = 3^N`,
    while the eigenvalue power `ρ^N` contracts as `1/2, 1/4, 1/8, 1/16`. -/
theorem cascade_flat_vs_nested_witness :
    RMat.mulVec (Mat.pow (cascadeMat 1 1 6) 1) (basisLast 1) ⟨0, by decide⟩ = 3 * 2 ^ 1 ∧
    RMat.mulVec (Mat.pow (cascadeMat 2 1 6) 2) (basisLast 2) ⟨0, by decide⟩ = 9 * 2 ^ 2 ∧
    RMat.mulVec (Mat.pow (cascadeMat 3 1 6) 3) (basisLast 3) ⟨0, by decide⟩ = 27 * 2 ^ 3 ∧
    RMat.mulVec (Mat.pow (cascadeMat 4 1 6) 4) (basisLast 4) ⟨0, by decide⟩ = 81 * 2 ^ 4 := by
  have h1 := (cascade_exponential_shear_compounding_exact 1 1 6).1
  have h2 := (cascade_exponential_shear_compounding_exact 2 1 6).1
  have h3 := (cascade_exponential_shear_compounding_exact 3 1 6).1
  have h4 := (cascade_exponential_shear_compounding_exact 4 1 6).1
  rw [h1, h2, h3, h4]
  decide

/-! ### Signed Per-Channel Gate Symmetry Breaking vs. Isotropic Positive Gate (`NB-EBR-GLN-TRANSIENT-01`) -/

/-- Diagonal 2×2 channel gate `diag(g₁, g₂)`. -/
def diagGate2 (g₁ g₂ : Int) : Mat2 := ⟨g₁, 0, 0, g₂⟩

/-- Symmetric 2×2 core `[[a, b], [b, d]]`. -/
def symMat2 (a b d : Int) : Mat2 := ⟨a, b, b, d⟩

/-- **B10 (Signed Per-Channel Gate Breaks Symmetry & Injects Nonzero Henrici / Commutator Shear):**
    Multiplying a symmetric matrix `M = [[a, b], [b, d]]` by `G = diag(1, -1)` yields:
    (1) Exact commutator penalty `‖(G M)ᵀ (G M) - (G M) (G M)ᵀ‖_F² = 8 b² (a + d)²`;
    (2) Whenever `b ≠ 0` and `a + d ≠ 0`, `(G M)ᵀ ≠ G M` and commutator shear is strictly `> 0`. -/
theorem signed_gate_breaks_symmetry_and_normality (a b d : Int) :
    let A := (diagGate2 1 (-1)).mul (symMat2 a b d)
    A.commutatorNormSq = 8 * (b * b) * ((a + d) * (a + d)) ∧
    (b ≠ 0 → a + d ≠ 0 → A.transpose ≠ A ∧ 0 < A.commutatorNormSq) := by
  dsimp only
  have hcomm : ((diagGate2 1 (-1)).mul (symMat2 a b d)).commutatorNormSq =
      8 * (b * b) * ((a + d) * (a + d)) := by
    unfold diagGate2 symMat2 Mat2.commutatorNormSq Mat2.transpose Mat2.mul Mat2.sub Mat2.frobSq
    simp only
    have c11 : (1 * a + 0 * b) * (1 * a + 0 * b) + (0 * a + -1 * b) * (0 * a + -1 * b) -
        ((1 * a + 0 * b) * (1 * a + 0 * b) + (1 * b + 0 * d) * (1 * b + 0 * d)) = 0 := by
      simp only [Int.one_mul, Int.zero_mul, Int.add_zero, Int.zero_add, Int.neg_mul, Int.mul_neg, Int.neg_neg]
      omega
    have c22 : (1 * b + 0 * d) * (1 * b + 0 * d) + (0 * b + -1 * d) * (0 * b + -1 * d) -
        ((0 * a + -1 * b) * (0 * a + -1 * b) + (0 * b + -1 * d) * (0 * b + -1 * d)) = 0 := by
      simp only [Int.one_mul, Int.zero_mul, Int.add_zero, Int.zero_add, Int.neg_mul, Int.mul_neg, Int.neg_neg]
      omega
    have c12 : (1 * a + 0 * b) * (1 * b + 0 * d) + (0 * a + -1 * b) * (0 * b + -1 * d) -
        ((1 * a + 0 * b) * (0 * a + -1 * b) + (1 * b + 0 * d) * (0 * b + -1 * d)) =
        2 * (b * (a + d)) := by
      simp only [Int.one_mul, Int.zero_mul, Int.add_zero, Int.zero_add, Int.neg_mul, Int.mul_neg, Int.neg_neg]
      rw [Int.mul_add b a d, Int.mul_comm a b]
      omega
    have c21 : (1 * b + 0 * d) * (1 * a + 0 * b) + (0 * b + -1 * d) * (0 * a + -1 * b) -
        ((0 * a + -1 * b) * (1 * a + 0 * b) + (0 * b + -1 * d) * (1 * b + 0 * d)) =
        2 * (b * (a + d)) := by
      simp only [Int.one_mul, Int.zero_mul, Int.add_zero, Int.zero_add, Int.neg_mul, Int.mul_neg, Int.neg_neg]
      rw [Int.mul_add b a d, Int.mul_comm d b]
      omega
    rw [c11, c12, c21, c22]
    have hsq : (2 * (b * (a + d))) * (2 * (b * (a + d))) =
        4 * (b * b) * ((a + d) * (a + d)) := by
      rw [int_mul_pair_comm 2 (b * (a + d)), int_mul_pair_comm b (a + d)]
      have h4 : (2 : Int) * 2 = 4 := by decide
      rw [h4]; ac_rfl
    have h8 : 8 * (b * b) * ((a + d) * (a + d)) =
        4 * (b * b) * ((a + d) * (a + d)) + 4 * (b * b) * ((a + d) * (a + d)) := by
      rw [show (8 : Int) = 4 + 4 by decide, Int.add_mul, Int.add_mul]
    rw [hsq, h8]
    omega
  refine ⟨hcomm, ?_⟩
  intro hb had
  constructor
  · intro hsym
    unfold diagGate2 symMat2 Mat2.transpose Mat2.mul at hsym
    simp only [Mat2.mk.injEq] at hsym
    omega
  · rw [hcomm]
    have hb2 : 0 < b * b := by
      have hnn := int_sq_nonneg b
      by_cases h0 : b * b = 0
      · rcases Int.mul_eq_zero.mp h0 with h | h <;> exact absurd h hb
      · omega
    have had2 : 0 < (a + d) * (a + d) := by
      have hnn := int_sq_nonneg (a + d)
      by_cases h0 : (a + d) * (a + d) = 0
      · rcases Int.mul_eq_zero.mp h0 with h | h <;> exact absurd h had
      · omega
    exact Int.mul_pos (Int.mul_pos (by omega) hb2) had2

/-- **B11 (Isotropic Positive Scalar Gate Preserves Exact Symmetry & Zero Henrici Shear):**
    Multiplying any symmetric matrix `M = [[a, b], [b, d]]` by `diag(g, g)` preserves
    `(G M)ᵀ = G M` and `commutatorNormSq (G M) = 0` identically. -/
theorem isotropic_positive_gate_preserves_symmetry_and_normality (g a b d : Int) :
    let A := (diagGate2 g g).mul (symMat2 a b d)
    A.transpose = A ∧ A.commutatorNormSq = 0 := by
  dsimp only
  refine ⟨?_, ?_⟩
  · unfold diagGate2 symMat2 Mat2.transpose Mat2.mul
    simp
  · unfold diagGate2 symMat2 Mat2.commutatorNormSq Mat2.transpose Mat2.mul Mat2.sub Mat2.frobSq
    simp only [Int.zero_mul, Int.add_zero, Int.zero_add]
    have h1 : g * a * (g * b) = g * b * (g * a) := by ac_rfl
    have h2 : g * b * (g * d) = g * d * (g * b) := by ac_rfl
    rw [h1, h2]
    omega

/-- **B12 (Concrete Contractive Witness: Signed Gate vs. Isotropic Positive Gate):**
    For the contractive symmetric matrix `M = (1/10) [[4, 2], [2, 4]]` (eigenvalues `0.6, 0.2`),
    `diag(1, -1) * M` breaks symmetry with commutator norm² `= 2048 > 0`, whereas `diag(1, 1) * M`
    preserves exact symmetry and commutator norm² `= 0`. -/
theorem signed_vs_isotropic_gate_concrete_witness :
    let M := symMat2 4 2 4
    let A_signed := (diagGate2 1 (-1)).mul M
    let A_iso := (diagGate2 1 1).mul M
    A_signed.transpose ≠ A_signed ∧ A_signed.commutatorNormSq = 2048 ∧
    A_iso.transpose = A_iso ∧ A_iso.commutatorNormSq = 0 := by
  decide

/-! ### Single-Level Schur-Kreiss & Hierarchical N-Level Nested Early-Exit Telescoping (`TC_leaky`) -/

/-- Exact nonnegative-rational metric space abstraction for iterative trajectories. -/
class MetricSpaceQ (S : Type) where
  dist : S → S → QNN
  dist_self : ∀ x, dist x x = QNN.zero
  dist_symm : ∀ x y, (dist x y).le (dist y x)
  dist_triangle : ∀ x y z, (dist x z).le ((dist x y).add (dist y z))

private theorem qnnSum_mono {f g : Nat → QNN} (h : ∀ k, (f k).le (g k)) :
    ∀ m : Nat, (qnnSum f m).le (qnnSum g m)
  | 0 => QNN.le_refl _
  | k + 1 => QNN.add_le_add (qnnSum_mono h k) (h k)

private theorem qnnSum_mul_right_le (f : Nat → QNN) (delta : QNN) :
    ∀ m : Nat, (qnnSum (fun k => (f k).mul delta) m).le ((qnnSum f m).mul delta)
  | 0 => by unfold qnnSum QNN.le QNN.mul QNN.zero; simp
  | k + 1 => QNN.le_trans (QNN.add_le_add (qnnSum_mul_right_le f delta k) (QNN.le_refl _))
               (QNN.add_mul_right_le _ _ _)

private theorem qnnSum_add_le (f h : Nat → QNN) :
    ∀ m : Nat, (qnnSum (fun j => (f j).add (h j)) m).le ((qnnSum f m).add (qnnSum h m))
  | 0 => by unfold qnnSum QNN.le QNN.add QNN.zero; simp
  | k + 1 => by
    simp only [qnnSum]
    refine QNN.le_trans (QNN.add_le_add (qnnSum_add_le f h k) (QNN.le_refl _)) ?_
    let A := qnnSum f k
    let B := qnnSum h k
    let C := f k
    let D := h k
    change ((A.add B).add (C.add D)).le ((A.add C).add (B.add D))
    unfold QNN.le QNN.add; dsimp only
    have hden : A.den * C.den * (B.den * D.den) = A.den * B.den * (C.den * D.den) := by ac_rfl
    rw [hden]
    have hlhs :
        (A.num * B.den + B.num * A.den) * (C.den * D.den) +
          (C.num * D.den + D.num * C.den) * (A.den * B.den) =
        (A.num * C.den + C.num * A.den) * (B.den * D.den) +
          (B.num * D.den + D.num * B.den) * (A.den * C.den) := by
      rw [Nat.add_mul, Nat.add_mul, Nat.add_mul, Nat.add_mul]
      have t1 : A.num * B.den * (C.den * D.den) = A.num * C.den * (B.den * D.den) := by ac_rfl
      have t2 : B.num * A.den * (C.den * D.den) = B.num * D.den * (A.den * C.den) := by ac_rfl
      have t3 : C.num * D.den * (A.den * B.den) = C.num * A.den * (B.den * D.den) := by ac_rfl
      have t4 : D.num * C.den * (A.den * B.den) = D.num * B.den * (A.den * C.den) := by ac_rfl
      rw [t1, t2, t3, t4]; omega
    rw [hlhs]; exact Nat.le_refl _

private theorem traj_dist_le_step_sum {S : Type} [MetricSpaceQ S] (x : Nat → S) (t0 : Nat) :
    ∀ m : Nat,
      (MetricSpaceQ.dist (x (t0 + 1)) (x (t0 + 1 + m))).le
        (qnnSum (fun k => MetricSpaceQ.dist (x (t0 + 1 + k)) (x (t0 + 2 + k))) m)
  | 0 => by simp only [Nat.add_zero, MetricSpaceQ.dist_self, qnnSum]; exact QNN.le_refl _
  | k + 1 => by
    have htri := MetricSpaceQ.dist_triangle
      (x (t0 + 1)) (x (t0 + 1 + k)) (x (t0 + 1 + (k + 1)))
    have hidx : t0 + 1 + (k + 1) = t0 + 2 + k := by omega
    rw [hidx] at htri ⊢
    exact QNN.le_trans htri (QNN.add_le_add (traj_dist_le_step_sum x t0 k) (QNN.le_refl _))

/-- Shear-corrected Schur-Kreiss early-exit gate (`ρ = p/q < 1`, shear `η = e/q`). -/
structure KreissEarlyExitGate where
  p : Nat
  e : Nat
  q : Nat
  contracting : p < q

def KreissEarlyExitGate.rho (g : KreissEarlyExitGate) : QNN :=
  QNN.mkPos g.p g.q (by have := g.contracting; omega)

def KreissEarlyExitGate.eta (g : KreissEarlyExitGate) : QNN :=
  QNN.mkPos g.e g.q (by have := g.contracting; omega)

def KreissEarlyExitGate.stepFactor (g : KreissEarlyExitGate) (j : Nat) : QNN :=
  (g.rho.pow (j + 1)).add (((QNN.ofNat (j + 1)).mul (g.rho.pow j)).mul g.eta)

def KreissEarlyExitGate.certMultiplier (g : KreissEarlyExitGate) : QNN :=
  (QNN.mkPos g.p (g.q - g.p) (by have := g.contracting; omega)).add
    (QNN.mkPos (g.e * g.q) ((g.q - g.p) * (g.q - g.p))
      (Nat.mul_pos (by have := g.contracting; omega) (by have := g.contracting; omega)))

/-- **B13 (Single-Level Schur-Kreiss Certified Early-Exit Bound):**
    For any Schur-bounded trajectory with spectral radius `ρ = p/q < 1` and shear `η = e/q`,
    stopping at `dist(x_{t0}, x_{t0+1}) ≤ δ` certifies
    `dist(x_{t0+1}, x_{t0+H}) ≤ (ρ/(1 - ρ) + η/(1 - ρ)²) · δ` for every horizon `H ≥ 1`. -/
theorem single_level_schur_kreiss_early_exit {S : Type} [MetricSpaceQ S]
    (g : KreissEarlyExitGate) (x : Nat → S) (t0 : Nat) (delta : QNN)
    (hres : (MetricSpaceQ.dist (x t0) (x (t0 + 1))).le delta)
    (hschur : ∀ j : Nat,
      (MetricSpaceQ.dist (x (t0 + 1 + j)) (x (t0 + 2 + j))).le
        ((g.stepFactor j).mul (MetricSpaceQ.dist (x t0) (x (t0 + 1)))))
    (H : Nat) (hH : 1 ≤ H) :
    (MetricSpaceQ.dist (x (t0 + 1)) (x (t0 + H))).le (g.certMultiplier.mul delta) := by
  let m : Nat := H - 1
  have hHm : t0 + H = t0 + 1 + m := by omega
  rw [hHm]
  have h1 := traj_dist_le_step_sum x t0 m
  have h2 : (qnnSum (fun j => MetricSpaceQ.dist (x (t0 + 1 + j)) (x (t0 + 2 + j))) m).le
      (qnnSum (fun j => (g.stepFactor j).mul delta) m) :=
    qnnSum_mono (fun j => QNN.le_trans (hschur j) (QNN.mul_le_mul (QNN.le_refl _) hres)) m
  have h3 := qnnSum_mul_right_le g.stepFactor delta m
  have hsplit := qnnSum_add_le (fun j => g.rho.pow (j + 1))
    (fun j => ((QNN.ofNat (j + 1)).mul (g.rho.pow j)).mul g.eta) m
  have hgp : ∀ n, (qnnSum (fun j => g.rho.pow (j + 1)) n).le (geomSumPos g.rho n) := by
    intro n; induction n with
    | zero => exact QNN.le_refl _
    | succ k ih => exact QNN.add_le_add ih (QNN.le_refl _)
  have hag : ∀ n, (qnnSum (fun j => (QNN.ofNat (j + 1)).mul (g.rho.pow j)) n).le
      (arithGeomSum g.rho n) := by
    intro n; induction n with
    | zero => exact QNN.le_refl _
    | succ k ih => exact QNN.add_le_add ih (QNN.le_refl _)
  have hpart1 : (qnnSum (fun j => g.rho.pow (j + 1)) m).le
      (QNN.mkPos g.p (g.q - g.p) (by have := g.contracting; omega)) :=
    QNN.le_trans (hgp m) (geomSumPos_le_rho_div_one_sub g.p g.q g.contracting m)
  have hpart2 :
      (qnnSum (fun j => ((QNN.ofNat (j + 1)).mul (g.rho.pow j)).mul g.eta) m).le
        (QNN.mkPos (g.e * g.q) ((g.q - g.p) * (g.q - g.p))
          (Nat.mul_pos (by have := g.contracting; omega) (by have := g.contracting; omega))) := by
    refine QNN.le_trans (qnnSum_mul_right_le _ g.eta m) ?_
    refine QNN.le_trans (QNN.mul_le_mul (hag m) (QNN.le_refl g.eta)) ?_
    refine QNN.le_trans (QNN.mul_le_mul (arithGeomSum_le_inv_one_sub_sq g.p g.q g.contracting m)
      (QNN.le_refl g.eta)) ?_
    unfold QNN.le QNN.mul KreissEarlyExitGate.eta QNN.mkPos; dsimp only
    have heq : g.q * g.q * g.e * ((g.q - g.p) * (g.q - g.p)) =
        g.e * g.q * ((g.q - g.p) * (g.q - g.p) * g.q) := by ac_rfl
    rw [heq]; exact Nat.le_refl _
  exact QNN.le_trans h1
    (QNN.le_trans h2
      (QNN.le_trans h3
        (QNN.mul_le_mul (QNN.le_trans hsplit (QNN.add_le_add hpart1 hpart2)) (QNN.le_refl delta))))

/-- **B14 (N-Level Nested Early-Exit Telescoping & Uniform `TC_leaky` Damping Bound):**
    (1) Telescoping across `N` nested levels with per-level Schur-Kreiss gates `gate k` and
        contractive leaky pass-through weights `leak k ≤ 1` bounds total hierarchical error
        by `∑_{k=0}^{N-1} gate_k.certMultiplier * δ_k`.
    (2) Under strictly contractive recursive leaky damping `E(k+1) ≤ (p/q) E(k) + ε` (`p < q`,
        `E(0) = 0`), the error across ANY nesting depth `N` is uniformly bounded by
        `(q / (q - p)) · ε`, independent of `N`. -/
theorem nested_early_exit_telescoping_bound {S : Type} [MetricSpaceQ S]
    (approx : Nat → S) (traj : Nat → Nat → S)
    (gate : Nat → KreissEarlyExitGate) (t0 H : Nat → Nat) (delta leak : Nat → QNN)
    (hH : ∀ k, 1 ≤ H k)
    (hres : ∀ k, (MetricSpaceQ.dist (traj k (t0 k)) (traj k (t0 k + 1))).le (delta k))
    (hschur : ∀ k j,
      (MetricSpaceQ.dist (traj k (t0 k + 1 + j)) (traj k (t0 k + 2 + j))).le
        (((gate k).stepFactor j).mul (MetricSpaceQ.dist (traj k (t0 k)) (traj k (t0 k + 1)))))
    (hstep : ∀ k,
      (MetricSpaceQ.dist (approx k) (approx (k + 1))).le
        ((leak k).mul (MetricSpaceQ.dist (traj k (t0 k + 1)) (traj k (t0 k + H k)))))
    (hleak : ∀ k, (leak k).le QNN.one)
    (N : Nat) :
    (MetricSpaceQ.dist (approx 0) (approx N)).le
      (qnnSum (fun k => (gate k).certMultiplier.mul (delta k)) N) := by
  induction N with
  | zero =>
    rw [MetricSpaceQ.dist_self]
    exact QNN.le_refl _
  | succ k ih =>
    have htri := MetricSpaceQ.dist_triangle (approx 0) (approx k) (approx (k + 1))
    have htail := single_level_schur_kreiss_early_exit (gate k) (traj k) (t0 k) (delta k)
      (hres k) (hschur k) (H k) (hH k)
    have hlocal : (MetricSpaceQ.dist (approx k) (approx (k + 1))).le
        ((gate k).certMultiplier.mul (delta k)) :=
      QNN.le_trans (hstep k)
        (QNN.le_trans (QNN.mul_le_mul (hleak k) htail) (QNN.one_mul_le _))
    exact QNN.le_trans htri (QNN.add_le_add ih hlocal)

/-- **B15 (Uniform-in-Depth `TC_leaky` Contraction Ceiling):**
    For any nested error sequence `E : Nat → QNN` satisfying `E 0 = 0` and
    `E (k + 1) ≤ (p/q) · E k + ε` with strict leaky contraction `p < q`,
    `E N ≤ (q / (q - p)) · ε` holds uniformly for ALL nesting degrees `N`. -/
theorem tc_leaky_uniform_depth_ceiling (E : Nat → QNN) (p q : Nat) (hpq : p < q) (eps : QNN)
    (h0 : (E 0).le QNN.zero)
    (hrec : ∀ k, (E (k + 1)).le (((QNN.mkPos p q (by omega)).mul (E k)).add eps))
    (N : Nat) :
    (E N).le ((QNN.mkPos q (q - p) (by omega)).mul eps) := by
  let a : QNN := QNN.mkPos p q (by omega)
  have hgeom : ∀ n : Nat, (E n).le ((geomSum a n).mul eps) := by
    intro n
    induction n with
    | zero =>
      refine QNN.le_trans h0 ?_
      unfold geomSum QNN.le QNN.mul QNN.zero; simp
    | succ k ih =>
      have h1 := QNN.le_trans (hrec k)
        (QNN.add_le_add (QNN.mul_le_mul (QNN.le_refl a) ih) (QNN.le_one_mul eps))
      -- Show `a * (geomSum a k * eps) + 1 * eps ≤ (geomSum a (k + 1)) * eps`
      have hshift : ∀ m : Nat, (a.mul (geomSum a m)).le (geomSumPos a m) := by
        intro m
        induction m with
        | zero => unfold geomSum geomSumPos QNN.le QNN.mul QNN.zero; simp
        | succ j ihj =>
          simp only [geomSum, geomSumPos]
          refine QNN.le_trans (QNN.mul_add_left_le a (geomSum a j) (a.pow j)) ?_
          exact QNN.add_le_add ihj (QNN.mul_comm_le a (a.pow j))
      have hplus1 : ∀ m : Nat, ((geomSumPos a m).add QNN.one).le (geomSum a (m + 1)) := by
        intro m
        induction m with
        | zero =>
          unfold geomSumPos geomSum QNN.pow QNN.le QNN.add QNN.zero QNN.one; simp
        | succ j ihj =>
          simp only [geomSumPos, geomSum]
          have hswap : (((geomSumPos a j).add (a.pow (j + 1))).add QNN.one).le
              (((geomSumPos a j).add QNN.one).add (a.pow (j + 1))) := by
            let X := geomSumPos a j
            let Y := a.pow (j + 1)
            let Z := QNN.one
            change ((X.add Y).add Z).le ((X.add Z).add Y)
            unfold QNN.le QNN.add; dsimp only
            have hden : X.den * Z.den * Y.den = X.den * Y.den * Z.den := by ac_rfl
            rw [hden]
            have hnum : (X.num * Y.den + Y.num * X.den) * Z.den + Z.num * (X.den * Y.den) =
                (X.num * Z.den + Z.num * X.den) * Y.den + Y.num * (X.den * Z.den) := by
              rw [Nat.add_mul, Nat.add_mul]
              have t1 : X.num * Y.den * Z.den = X.num * Z.den * Y.den := by ac_rfl
              have t2 : Y.num * X.den * Z.den = Y.num * (X.den * Z.den) := by ac_rfl
              have t3 : Z.num * (X.den * Y.den) = Z.num * X.den * Y.den := by ac_rfl
              rw [t1, t2, t3]; omega
            rw [hnum]; exact Nat.le_refl _
          exact QNN.le_trans hswap (QNN.add_le_add ihj (QNN.le_refl _))
      have hterm1 : (a.mul ((geomSum a k).mul eps)).le ((geomSumPos a k).mul eps) :=
        QNN.le_trans (QNN.mul_assoc_ge a (geomSum a k) eps)
          (QNN.mul_le_mul (hshift k) (QNN.le_refl eps))
      exact QNN.le_trans h1
        (QNN.le_trans (QNN.add_le_add hterm1 (QNN.le_refl _))
          (QNN.le_trans (QNN.add_mul_right_le (geomSumPos a k) QNN.one eps)
            (QNN.mul_le_mul (hplus1 k) (QNN.le_refl eps))))
  exact QNN.le_trans (hgeom N)
    (QNN.mul_le_mul (geomSum_le_inv_one_sub p q hpq N) (QNN.le_refl eps))

/-! ============================================================================
    PART C: N-Fold Harder-Narasimhan Tensor Slopes &
            N-Stage Arakelov Dark-Fiber Projection Loss
    ============================================================================ -/

/-- Exact integer rational slope `num / den` with `den > 0`. -/
structure RatSlope where
  num : Int
  den : Nat
  den_pos : 0 < den
deriving DecidableEq, Repr

namespace RatSlope

def ofInt (z : Int) : RatSlope := ⟨z, 1, by omega⟩
def zero : RatSlope := ofInt 0

def add (a b : RatSlope) : RatSlope :=
  ⟨a.num * (b.den : Int) + b.num * (a.den : Int), a.den * b.den, Nat.mul_pos a.den_pos b.den_pos⟩

def sumList : List RatSlope → RatSlope
  | [] => zero
  | a :: as => a.add (sumList as)

def le (a b : RatSlope) : Prop := a.num * (b.den : Int) ≤ b.num * (a.den : Int)

def SlopeBound (Δdeg Δrk : Int) (a : RatSlope) : Prop :=
  Δdeg * (a.den : Int) ≤ a.num * Δrk

theorem den_int_nonneg (a : RatSlope) : (0 : Int) ≤ (a.den : Int) := Int.natCast_nonneg a.den

theorem slopeBound_add {d₁ d₂ r₁ r₂ : Int} {a : RatSlope}
    (h1 : SlopeBound d₁ r₁ a) (h2 : SlopeBound d₂ r₂ a) :
    SlopeBound (d₁ + d₂) (r₁ + r₂) a := by
  unfold SlopeBound at *
  rw [Int.add_mul, Int.mul_add]
  exact Int.add_le_add h1 h2

theorem slopeBound_tens_leibniz {d₁ d₂ r₁ r₂ : Int} {a b : RatSlope}
    (hr1 : 0 ≤ r₁) (hr2 : 0 ≤ r₂)
    (h1 : SlopeBound d₁ r₁ a) (h2 : SlopeBound d₂ r₂ b) :
    SlopeBound (r₂ * d₁ + r₁ * d₂) (r₁ * r₂) (a.add b) := by
  unfold SlopeBound add at *
  simp only [Int.natCast_mul]
  have t1 : (d₁ * (a.den : Int)) * (r₂ * (b.den : Int)) ≤
            (a.num * r₁) * (r₂ * (b.den : Int)) :=
    Int.mul_le_mul_of_nonneg_right h1 (Int.mul_nonneg hr2 b.den_int_nonneg)
  have t2 : (d₂ * (b.den : Int)) * (r₁ * (a.den : Int)) ≤
            (b.num * r₂) * (r₁ * (a.den : Int)) :=
    Int.mul_le_mul_of_nonneg_right h2 (Int.mul_nonneg hr1 a.den_int_nonneg)
  have hsum := Int.add_le_add t1 t2
  have lhs_eq :
      (r₂ * d₁ + r₁ * d₂) * ((a.den : Int) * (b.den : Int)) =
      (d₁ * (a.den : Int)) * (r₂ * (b.den : Int)) +
      (d₂ * (b.den : Int)) * (r₁ * (a.den : Int)) := by
    rw [Int.add_mul]; congr 1 <;> ac_rfl
  have rhs_eq :
      (a.num * (b.den : Int) + b.num * (a.den : Int)) * (r₁ * r₂) =
      (a.num * r₁) * (r₂ * (b.den : Int)) +
      (b.num * r₂) * (r₁ * (a.den : Int)) := by
    rw [Int.add_mul]; congr 1 <;> ac_rfl
  rw [lhs_eq, rhs_eq]
  exact hsum

end RatSlope

/-- Single BPD parameter component with positive rank, divisor volume, and non-negative height. -/
structure BPDComponent where
  rk : Nat
  rk_pos : 0 < rk
  vol : Int
  ht : Int
  ht_nonneg : 0 ≤ ht

namespace BPDComponent

def deg (c : BPDComponent) : Int := c.vol - c.ht

def unit : BPDComponent where
  rk := 1
  rk_pos := Nat.succ_pos 0
  vol := 0
  ht := 0
  ht_nonneg := Int.le_refl 0

def tens (c₁ c₂ : BPDComponent) : BPDComponent where
  rk := c₁.rk * c₂.rk
  rk_pos := Nat.mul_pos c₁.rk_pos c₂.rk_pos
  vol := (c₂.rk : Int) * c₁.vol + (c₁.rk : Int) * c₂.vol
  ht := (c₂.rk : Int) * c₁.ht + (c₁.rk : Int) * c₂.ht
  ht_nonneg := Int.add_nonneg
    (Int.mul_nonneg (Int.natCast_nonneg _) c₁.ht_nonneg)
    (Int.mul_nonneg (Int.natCast_nonneg _) c₂.ht_nonneg)

theorem tens_deg (c₁ c₂ : BPDComponent) :
    (c₁.tens c₂).deg = (c₂.rk : Int) * c₁.deg + (c₁.rk : Int) * c₂.deg := by
  unfold deg tens; simp only; rw [Int.mul_sub, Int.mul_sub]; omega

/-- Disjoint-site N-fold tensor product `c₁ ⊗ c₂ ⊗ ... ⊗ c_N`. -/
def nFoldTens : List BPDComponent → BPDComponent
  | [] => unit
  | c :: cs => c.tens (nFoldTens cs)

def listRkProd : List BPDComponent → Nat
  | [] => 1
  | c :: cs => c.rk * listRkProd cs

def totalRk : List BPDComponent → Nat
  | [] => 0
  | c :: cs => c.rk + totalRk cs

def totalDeg : List BPDComponent → Int
  | [] => 0
  | c :: cs => c.deg + totalDeg cs

def FamilySlopesLe (xs : List BPDComponent) (a : RatSlope) : Prop :=
  ∀ c ∈ xs, RatSlope.SlopeBound c.deg (c.rk : Int) a

/-- **C1 (N-Fold Disjoint Tensor Rank Multiplicativity):**
    `rk(c₁ ⊗ ... ⊗ c_N) = ∏_{k=1}^N rk(c_k)`. -/
theorem nFoldTens_rk : ∀ cs : List BPDComponent, (nFoldTens cs).rk = listRkProd cs
  | [] => rfl
  | c :: cs => by simp [nFoldTens, tens, listRkProd, nFoldTens_rk cs]

/-- **C2 (N-Fold Disjoint-Site Tensor Slope Additivity by Induction on `N`):**
    If each component `c_k` has slope `≤ μ_k`, then the N-fold disjoint tensor product
    `c₁ ⊗ ... ⊗ c_N` satisfies `μ(c₁ ⊗ ... ⊗ c_N) ≤ ∑_{k=1}^N μ_k`. -/
theorem nFoldTens_slope_add :
    ∀ (pairs : List (BPDComponent × RatSlope)),
      (∀ p ∈ pairs, RatSlope.SlopeBound p.1.deg (p.1.rk : Int) p.2) →
      RatSlope.SlopeBound
        (nFoldTens (pairs.map Prod.fst)).deg
        ((nFoldTens (pairs.map Prod.fst)).rk : Int)
        (RatSlope.sumList (pairs.map Prod.snd))
  | [], _ => by
    unfold nFoldTens unit deg RatSlope.sumList RatSlope.zero RatSlope.ofInt RatSlope.SlopeBound
    simp
  | (c, a) :: rest, h => by
    have hc := h (c, a) (by simp)
    have hrest := nFoldTens_slope_add rest (fun p hp => h p (by simp [hp]))
    simp only [List.map_cons, nFoldTens, RatSlope.sumList]
    rw [tens_deg]
    have hrk : ((c.tens (nFoldTens (rest.map Prod.fst))).rk : Int) =
        (c.rk : Int) * ((nFoldTens (rest.map Prod.fst)).rk : Int) := by
      simp [tens, Int.natCast_mul]
    rw [hrk]
    exact RatSlope.slopeBound_tens_leibniz
      (Int.natCast_nonneg _) (Int.natCast_nonneg _) hc hrest

/-- Predicate asserting an N-tuple of components belongs factor-wise to `N` families. -/
def TupleInFamilies : List BPDComponent → List (List BPDComponent) → Prop
  | [], [] => True
  | c :: cs, F :: Fs => c ∈ F ∧ TupleInFamilies cs Fs
  | _, _ => False

/-- Factor-wise family slope bounds across `N` disjoint-site nesting levels. -/
def AllFamiliesSlopesLe : List (List BPDComponent) → List RatSlope → Prop
  | [], [] => True
  | F :: Fs, a :: as => FamilySlopesLe F a ∧ AllFamiliesSlopesLe Fs as
  | _, _ => False

private theorem tuple_tens_slope_of_families :
    ∀ (cs : List BPDComponent) (Fs : List (List BPDComponent)) (as : List RatSlope),
      TupleInFamilies cs Fs →
      AllFamiliesSlopesLe Fs as →
      RatSlope.SlopeBound (nFoldTens cs).deg ((nFoldTens cs).rk : Int) (RatSlope.sumList as)
  | [], [], [], _, _ => by
    unfold nFoldTens unit deg RatSlope.sumList RatSlope.zero RatSlope.ofInt RatSlope.SlopeBound
    simp
  | c :: cs, F :: Fs, a :: as, ⟨hcF, hTail⟩, ⟨hFa, hFs⟩ => by
    have hc : RatSlope.SlopeBound c.deg (c.rk : Int) a := hFa c hcF
    have hrest := tuple_tens_slope_of_families cs Fs as hTail hFs
    simp only [nFoldTens, RatSlope.sumList]
    rw [tens_deg]
    have hrk : ((c.tens (nFoldTens cs)).rk : Int) = (c.rk : Int) * ((nFoldTens cs).rk : Int) := by
      simp [tens, Int.natCast_mul]
    rw [hrk]
    exact RatSlope.slopeBound_tens_leibniz
      (Int.natCast_nonneg _) (Int.natCast_nonneg _) hc hrest
  | [], _ :: _, _, h, _ => False.elim h
  | _ :: _, [], _, h, _ => False.elim h
  | [], [], _ :: _, _, h => False.elim h
  | _ :: _, _ :: _, [], _, h => False.elim h

/-- **C3 (N-Fold Harder-Narasimhan Tensor Slope Stability for ALL Entangled Subsets `Z`):**
    Given `N` disjoint-site factor families `F₁, ..., F_N` with maximal slopes `μ₁, ..., μ_N`,
    EVERY arbitrary subset `Z` of N-fold tensor products `c₁ ⊗ ... ⊗ c_N` (`c_k ∈ F_k`) satisfies
    `μ(Z) ≤ ∑_{k=1}^N μ_k`. -/
theorem nFold_family_tensor_slopes_add {Fs : List (List BPDComponent)} {as : List RatSlope}
    (hFam : AllFamiliesSlopesLe Fs as) :
    ∀ Z : List (List BPDComponent),
      (∀ cs ∈ Z, TupleInFamilies cs Fs) →
      RatSlope.SlopeBound
        (totalDeg (Z.map nFoldTens))
        ((totalRk (Z.map nFoldTens)) : Int)
        (RatSlope.sumList as)
  | [], _ => by unfold totalDeg totalRk RatSlope.SlopeBound; simp
  | cs :: rest, hZ => by
    have hHead := tuple_tens_slope_of_families cs Fs as (hZ cs (by simp)) hFam
    have hTail := nFold_family_tensor_slopes_add hFam rest (fun x hx => hZ x (by simp [hx]))
    simp only [List.map_cons, totalDeg, totalRk]
    simpa [Int.natCast_add] using RatSlope.slopeBound_add hHead hTail

/-- **C4 (Constructive Counterexample When Site-Disjointness Fails at Nesting Boundaries):**
    When `N` rank-1 levels each have slope `1` (additive sum `N`) but cross-level boundary
    interference adds `+1` synergy degree at rank `1` (total degree `N + 1`), the combined
    slope strictly violates `∑_{k=1}^N μ_k = N` for EVERY nesting depth `N`. -/
theorem nFold_non_disjoint_boundary_counterexample (N : Nat) :
    let slopes : List RatSlope := List.replicate N (RatSlope.ofInt 1)
    ¬ RatSlope.SlopeBound ((N : Int) + 1) 1 (RatSlope.sumList slopes) := by
  have hsum : ∀ k : Nat, RatSlope.sumList (List.replicate k (RatSlope.ofInt 1)) =
      ⟨(k : Int), 1, by omega⟩ := by
    intro k
    induction k with
    | zero => rfl
    | succ m ih =>
      rw [List.replicate_succ, RatSlope.sumList, ih]
      unfold RatSlope.add RatSlope.ofInt
      simp only [Nat.mul_one]
      congr 1
      omega
  dsimp only
  rw [hsum N]
  unfold RatSlope.SlopeBound
  dsimp only
  omega

end BPDComponent

/-! ### N-Stage Nested Arakelov Dark-Fiber Projection Loss -/

/-- Minimal finite-rank Arakelov subobject lattice (`deg D X = vol D X - ht X`, `ht ≥ 0`). -/
structure ArakelovLattice where
  Sub : Type
  Div : Type
  bot : Sub
  inf : Sub → Sub → Sub
  Bdl : Sub → Prop
  rk : Sub → Nat
  vol : Div → Sub → Int
  ht : Sub → Int
  bdl_bot : Bdl bot
  bdl_inf : ∀ {X Y}, Bdl X → Bdl Y → Bdl (inf X Y)
  rk_bot : rk bot = 0
  vol_bot : ∀ D, vol D bot = 0
  ht_bot : ht bot = 0
  ht_nonneg : ∀ {X}, Bdl X → 0 ≤ ht X

def ArakelovLattice.deg (L : ArakelovLattice) (D : L.Div) (X : L.Sub) : Int :=
  L.vol D X - L.ht X

theorem ArakelovLattice.deg_bot (L : ArakelovLattice) (D : L.Div) : L.deg D L.bot = 0 := by
  unfold deg; rw [L.vol_bot, L.ht_bot]; omega

theorem ArakelovLattice.deg_le_vol (L : ArakelovLattice) (D : L.Div) {X : L.Sub} (hX : L.Bdl X) :
    L.deg D X ≤ L.vol D X := by
  unfold deg; have := L.ht_nonneg hX; omega

/-- Exact linear bottleneck projection `f : L₁ → L₂` obeying rank & Arakelov degree exactness. -/
structure ExactProjection (L₁ L₂ : ArakelovLattice) (D : L₁.Div) (E : L₂.Div) where
  ker : L₁.Sub
  img : L₁.Sub → L₂.Sub
  bdl_ker : L₁.Bdl ker
  bdl_img : ∀ {X}, L₁.Bdl X → L₂.Bdl (img X)
  rk_exact : ∀ X, L₁.rk X = L₁.rk (L₁.inf X ker) + L₂.rk (img X)
  deg_exact : ∀ {X}, L₁.Bdl X → L₁.deg D X ≤ L₁.deg D (L₁.inf X ker) + L₂.deg E (img X)

/-- N-stage chain of nested Arakelov bottleneck projections `L₀ → L₁ → ... → L_N`. -/
structure NestedBottleneck where
  lat : Nat → ArakelovLattice
  div : ∀ k : Nat, (lat k).Div
  stage : ∀ k : Nat, ExactProjection (lat k) (lat (k + 1)) (div k) (div (k + 1))

namespace NestedBottleneck

def pushState (B : NestedBottleneck) (X : (B.lat 0).Sub) : (k : Nat) → (B.lat k).Sub
  | 0 => X
  | k + 1 => (B.stage k).img (B.pushState X k)

theorem pushState_bdl (B : NestedBottleneck) {X : (B.lat 0).Sub} (hX : (B.lat 0).Bdl X) :
    ∀ k : Nat, (B.lat k).Bdl (B.pushState X k)
  | 0 => hX
  | k + 1 => (B.stage k).bdl_img (B.pushState_bdl hX k)

def totalKerDeg (B : NestedBottleneck) (X : (B.lat 0).Sub) : Nat → Int
  | 0 => 0
  | N + 1 =>
    B.totalKerDeg X N +
      (B.lat N).deg (B.div N) ((B.lat N).inf (B.pushState X N) (B.stage N).ker)

def totalKerVol (B : NestedBottleneck) (X : (B.lat 0).Sub) : Nat → Int
  | 0 => 0
  | N + 1 =>
    B.totalKerVol X N +
      (B.lat N).vol (B.div N) ((B.lat N).inf (B.pushState X N) (B.stage N).ker)

def totalKerRk (B : NestedBottleneck) (X : (B.lat 0).Sub) : Nat → Nat
  | 0 => 0
  | N + 1 =>
    B.totalKerRk X N +
      (B.lat N).rk ((B.lat N).inf (B.pushState X N) (B.stage N).ker)

/-- **C5 (N-Stage Nested Arakelov Dark-Fiber Degree-Loss Bound):**
    Across `N` nested bottleneck projections `f₀, ..., f_{N-1}`, total Arakelov degree loss
    is bounded by the sum of dark-fiber kernel degrees `∑_{k=0}^{N-1} deg(X_k ∩ ker f_k)`. -/
theorem nested_bottleneck_dark_fiber_deg_loss (B : NestedBottleneck)
    {X : (B.lat 0).Sub} (hX : (B.lat 0).Bdl X) (N : Nat) :
    (B.lat 0).deg (B.div 0) X - (B.lat N).deg (B.div N) (B.pushState X N) ≤
      B.totalKerDeg X N := by
  induction N with
  | zero =>
    unfold pushState totalKerDeg
    omega
  | succ k ih =>
    unfold pushState totalKerDeg
    have hstep := (B.stage k).deg_exact (B.pushState_bdl hX k)
    omega

/-- **C6 (N-Stage Nested Arakelov Dark-Fiber Volume-Loss Bound):**
    Total degree loss across all `N` nested bottlenecks is bounded by both
    `∑_{k=0}^{N-1} deg(ker_k)` and `∑_{k=0}^{N-1} vol(ker_k)` (since `ht ≥ 0`). -/
theorem nested_bottleneck_dark_fiber_vol_loss (B : NestedBottleneck)
    {X : (B.lat 0).Sub} (hX : (B.lat 0).Bdl X) (N : Nat) :
    B.totalKerDeg X N ≤ B.totalKerVol X N ∧
    (B.lat 0).deg (B.div 0) X - (B.lat N).deg (B.div N) (B.pushState X N) ≤
      B.totalKerVol X N := by
  have hdv : ∀ n : Nat, B.totalKerDeg X n ≤ B.totalKerVol X n := by
    intro n
    induction n with
    | zero => unfold totalKerDeg totalKerVol; omega
    | succ k ih =>
      unfold totalKerDeg totalKerVol
      have hkerBdl := (B.lat k).bdl_inf (B.pushState_bdl hX k) (B.stage k).bdl_ker
      have hle := (B.lat k).deg_le_vol (B.div k) hkerBdl
      omega
  have h1 := hdv N
  have h2 := B.nested_bottleneck_dark_fiber_deg_loss hX N
  exact ⟨h1, Int.le_trans h2 h1⟩

/-- **C7 (N-Stage Nested Bottleneck Exact Rank Conservation):**
    `rk(X) = rk(pushState X N) + ∑_{k=0}^{N-1} rk(pushState X k ∩ ker f_k)`. -/
theorem nested_bottleneck_rank_conservation (B : NestedBottleneck)
    (X : (B.lat 0).Sub) (N : Nat) :
    (B.lat 0).rk X = (B.lat N).rk (B.pushState X N) + B.totalKerRk X N := by
  induction N with
  | zero => unfold pushState totalKerRk; omega
  | succ k ih =>
    unfold pushState totalKerRk
    have hstep := (B.stage k).rk_exact (B.pushState X k)
    omega

/-- **C8 (Faithful N-Stage Nested Bottleneck Incurs Zero Degree Loss):**
    If every stage `k < N` has trivial dark fiber (`X_k ∩ ker f_k = ⊥`), then
    `deg(X) ≤ deg(f_{N-1} ∘ ... ∘ f₀(X))`. -/
theorem nested_bottleneck_faithful_zero_loss (B : NestedBottleneck)
    {X : (B.lat 0).Sub} (hX : (B.lat 0).Bdl X) (N : Nat)
    (hfaith : ∀ k, k < N → (B.lat k).inf (B.pushState X k) (B.stage k).ker = (B.lat k).bot) :
    (B.lat 0).deg (B.div 0) X ≤ (B.lat N).deg (B.div N) (B.pushState X N) := by
  have hzero : ∀ n : Nat,
      (∀ k, k < n → (B.lat k).inf (B.pushState X k) (B.stage k).ker = (B.lat k).bot) →
      B.totalKerDeg X n = 0 := by
    intro n
    induction n with
    | zero => intro _; rfl
    | succ k ih =>
      intro hf
      unfold totalKerDeg
      rw [ih (fun j hj => hf j (Nat.lt_succ_of_lt hj)), hf k (Nat.lt_succ_self k),
          (B.lat k).deg_bot]
      omega
  have hloss := B.nested_bottleneck_dark_fiber_deg_loss hX N
  rw [hzero N hfaith] at hloss
  omega

end NestedBottleneck

/-! ============================================================================
    PART D: Wire-20 (`20 B/visit`) & Wire 2.0 (`72 B/visit`) Foundations
            (`Pythagoras`, `Woodbury`, `Nested-WBI`, `W_aff`, `Minimax Wave`, `Bytes`)
    ============================================================================ -/

/-- **D1 (Pythagorean Dark-Fiber Conservation):**
    For any ambient vector decomposition `x_std = x_wire + x_resid` over any commutative ring `R`
    in any dimension `d` with orthogonality `⟨x_wire, x_resid⟩ = 0`,
    `‖x_std‖² = ‖x_wire‖² + ‖x_resid‖²`. -/
theorem pythagorean_dark_fiber_conservation {d : Nat} {R : Type u} [CRing R]
    (x_wire x_resid : Vec d R) (horth : Vec.dot x_wire x_resid = CRing.zero) :
    Vec.normSq (Vec.add x_wire x_resid) =
      CRing.add (Vec.normSq x_wire) (Vec.normSq x_resid) := by
  unfold Vec.normSq
  rw [Vec.dot_add_left, Vec.dot_add_right, Vec.dot_add_right,
      horth, Vec.dot_comm x_resid x_wire, horth, CRing.add_zero, CRing.zero_add]

/-- **D2 (Orthogonal-Projector Dark-Fiber Pythagoras):**
    For any symmetric idempotent projector `P` (`Pᵀ = P`, `P² = P`) and any state `x : Vec d R`,
    the wire projection `x_wire = P x` and dark-fiber residual `x_resid = x - P x` are
    strictly orthogonal and satisfy exact energy conservation `‖x‖² = ‖x_wire‖² + ‖x_resid‖²`. -/
theorem orthogonal_projector_dark_fiber_pythagoras {d : Nat} {R : Type u} [CRing R]
    (P : Mat d R) (hsym : RMat.transpose P = P) (hidem : RMat.mul P P = P) (x : Vec d R) :
    let x_wire := RMat.mulVec P x
    let x_resid := Vec.sub x x_wire
    Vec.dot x_wire x_resid = CRing.zero ∧
    Vec.normSq x = CRing.add (Vec.normSq x_wire) (Vec.normSq x_resid) := by
  dsimp only
  have horth : Vec.dot (RMat.mulVec P x) (Vec.sub x (RMat.mulVec P x)) = CRing.zero := by
    calc Vec.dot (RMat.mulVec P x) (Vec.sub x (RMat.mulVec P x))
        = Vec.dot (RMat.mulVec (RMat.transpose P) x) (Vec.sub x (RMat.mulVec P x)) := by rw [hsym]
      _ = Vec.dot x (RMat.mulVec P (Vec.sub x (RMat.mulVec P x))) := RMat.dot_mulVec_transpose P _ _
      _ = Vec.dot x (Vec.sub (RMat.mulVec P x) (RMat.mulVec P (RMat.mulVec P x))) := by
            rw [RMat.mulVec_sub]
      _ = Vec.dot x (Vec.sub (RMat.mulVec P x) (RMat.mulVec (RMat.mul P P) x)) := by
            rw [RMat.mulVec_mul]
      _ = Vec.dot x (Vec.sub (RMat.mulVec P x) (RMat.mulVec P x)) := by rw [hidem]
      _ = Vec.dot x Vec.zero := by rw [Vec.sub_self]
      _ = CRing.zero := Vec.dot_zero_right x
  refine ⟨horth, ?_⟩
  have hsum : Vec.add (RMat.mulVec P x) (Vec.sub x (RMat.mulVec P x)) = x := by
    apply Vec.ext; intro i
    change CRing.add (RMat.mulVec P x i) (CRing.sub (x i) (RMat.mulVec P x i)) = x i
    rw [CRing.add_comm]
    exact CRing.sub_add_cancel (x i) (RMat.mulVec P x i)
  have hpyth := pythagorean_dark_fiber_conservation (RMat.mulVec P x) (Vec.sub x (RMat.mulVec P x)) horth
  rw [hsum] at hpyth
  exact hpyth

/-- **D3 (Zero-Extra-Matmul Woodbury Low-Rank Wire Reconstruction Identity):**
    For any invertible ambient base `A ∈ GL(d, R)`, rank-`r` codec factors `U ∈ R^{d×r}`,
    `V ∈ R^{r×d}`, invertible core `C ∈ GL(r, R)`, and invertible capacitance matrix
    `S = C⁻¹ + V A⁻¹ U ∈ GL(r, R)`:
    (1) `W = A⁻¹ - A⁻¹ U S⁻¹ V A⁻¹` is the exact two-sided inverse of `B = A + U C V`;
    (2) Applying `W` to any vector `y` factors strictly through the rank-`r` wire coordinate
        `z = V (A⁻¹ y)` with zero extra `d × d` matrix multiplication. -/
theorem woodbury_low_rank_wire_identity {d r : Nat} {R : Type u} [CRing R]
    (A : GLMat d R) (U : RMat d r R) (C : GLMat r R) (V : RMat r d R) (S : GLMat r R)
    (hCap : S.val = RMat.add C.inv (RMat.mul (RMat.mul V A.inv) U)) :
    let B := RMat.add A.val (RMat.mul (RMat.mul U C.val) V)
    let W := RMat.sub A.inv (RMat.mul (RMat.mul (RMat.mul (RMat.mul A.inv U) S.inv) V) A.inv)
    RMat.mul B W = Mat.one ∧
    RMat.mul W B = Mat.one ∧
    ∀ y : Vec d R,
      RMat.mulVec W y =
        Vec.sub (RMat.mulVec A.inv y)
          (RMat.mulVec A.inv (RMat.mulVec U (RMat.mulVec S.inv (RMat.mulVec V (RMat.mulVec A.inv y))))) := by
  dsimp only
  let VAiU : Mat r R := RMat.mul (RMat.mul V A.inv) U
  have hC_right : C.val = RMat.add S.inv (RMat.mul (RMat.mul C.val VAiU) S.inv) := by
    calc C.val = RMat.mul C.val Mat.one := (Mat.mul_one C.val).symm
      _ = RMat.mul C.val (RMat.mul S.val S.inv) := by rw [S.mul_inv]
      _ = RMat.mul (RMat.mul C.val S.val) S.inv := (RMat.mul_assoc _ _ _).symm
      _ = RMat.mul (RMat.mul C.val (RMat.add C.inv VAiU)) S.inv := by rw [hCap]
      _ = RMat.mul (RMat.add (RMat.mul C.val C.inv) (RMat.mul C.val VAiU)) S.inv := by rw [RMat.mul_add]
      _ = RMat.mul (RMat.add Mat.one (RMat.mul C.val VAiU)) S.inv := by rw [C.mul_inv]
      _ = RMat.add (RMat.mul Mat.one S.inv) (RMat.mul (RMat.mul C.val VAiU) S.inv) := RMat.add_mul _ _ _
      _ = RMat.add S.inv (RMat.mul (RMat.mul C.val VAiU) S.inv) := by rw [Mat.one_mul]
  have hC_left : C.val = RMat.add S.inv (RMat.mul S.inv (RMat.mul VAiU C.val)) := by
    calc C.val = RMat.mul Mat.one C.val := (Mat.one_mul C.val).symm
      _ = RMat.mul (RMat.mul S.inv S.val) C.val := by rw [S.inv_mul]
      _ = RMat.mul S.inv (RMat.mul S.val C.val) := RMat.mul_assoc _ _ _
      _ = RMat.mul S.inv (RMat.mul (RMat.add C.inv VAiU) C.val) := by rw [hCap]
      _ = RMat.mul S.inv (RMat.add (RMat.mul C.inv C.val) (RMat.mul VAiU C.val)) := by rw [RMat.add_mul]
      _ = RMat.mul S.inv (RMat.add Mat.one (RMat.mul VAiU C.val)) := by rw [C.inv_mul]
      _ = RMat.add (RMat.mul S.inv Mat.one) (RMat.mul S.inv (RMat.mul VAiU C.val)) := RMat.mul_add _ _ _
      _ = RMat.add S.inv (RMat.mul S.inv (RMat.mul VAiU C.val)) := by rw [Mat.mul_one]
  refine ⟨?_, ?_, ?_⟩
  · -- B * W = I
    let T1 : Mat d R := RMat.mul (RMat.mul (RMat.mul U S.inv) V) A.inv
    let T2 : Mat d R := RMat.mul (RMat.mul (RMat.mul (RMat.mul (RMat.mul U C.val) VAiU) S.inv) V) A.inv
    rw [RMat.add_mul, RMat.mul_sub, RMat.mul_sub, A.mul_inv]
    have h1 : RMat.mul A.val (RMat.mul (RMat.mul (RMat.mul (RMat.mul A.inv U) S.inv) V) A.inv) = T1 := by
      simp only [T1]
      rw [← RMat.mul_assoc A.val, ← RMat.mul_assoc A.val, ← RMat.mul_assoc A.val,
          ← RMat.mul_assoc A.val, A.mul_inv, Mat.one_mul]
    have h2 : RMat.mul (RMat.mul (RMat.mul U C.val) V) A.inv = RMat.add T1 T2 := by
      simp only [T1, T2]
      conv => lhs; rw [hC_right]
      rw [RMat.mul_add, RMat.add_mul, RMat.add_mul]
      congr 1
      rw [RMat.mul_assoc U C.val VAiU, RMat.mul_assoc U (RMat.mul C.val VAiU) S.inv]
    have h3 : RMat.mul (RMat.mul (RMat.mul U C.val) V)
                (RMat.mul (RMat.mul (RMat.mul (RMat.mul A.inv U) S.inv) V) A.inv) = T2 := by
      simp only [T2, VAiU]
      calc RMat.mul (RMat.mul (RMat.mul U C.val) V)
              (RMat.mul (RMat.mul (RMat.mul (RMat.mul A.inv U) S.inv) V) A.inv)
          = RMat.mul (RMat.mul (RMat.mul (RMat.mul (RMat.mul U C.val) V)
              (RMat.mul (RMat.mul (RMat.mul A.inv U) S.inv) V)) A.inv) Mat.one := by
                rw [Mat.mul_one, ← RMat.mul_assoc]
        _ = RMat.mul (RMat.mul (RMat.mul (RMat.mul (RMat.mul (RMat.mul U C.val) V)
              (RMat.mul (RMat.mul A.inv U) S.inv)) V) A.inv) Mat.one := by
                rw [← RMat.mul_assoc (RMat.mul (RMat.mul U C.val) V) _ V]
        _ = RMat.mul (RMat.mul (RMat.mul (RMat.mul (RMat.mul U C.val)
              (RMat.mul (RMat.mul V A.inv) U)) S.inv) V) A.inv := by
                rw [Mat.mul_one]
                congr 2
                rw [← RMat.mul_assoc (RMat.mul (RMat.mul U C.val) V) (RMat.mul A.inv U) S.inv]
                congr 1
                rw [RMat.mul_assoc (RMat.mul U C.val) V (RMat.mul A.inv U),
                    ← RMat.mul_assoc V A.inv U]
    rw [h1, h2, h3]
    apply RMat.ext; intro i j
    change CRing.add (CRing.sub (Mat.one i j) (T1 i j))
             (CRing.sub (CRing.add (T1 i j) (T2 i j)) (T2 i j)) = Mat.one i j
    rw [CRing.add_sub_cancel, CRing.sub_add_cancel]
  · -- W * B = I
    let K1 : Mat d R := RMat.mul (RMat.mul (RMat.mul A.inv U) S.inv) V
    let K2 : Mat d R := RMat.mul (RMat.mul (RMat.mul (RMat.mul (RMat.mul A.inv U) S.inv) VAiU) C.val) V
    rw [RMat.sub_mul, RMat.mul_add, RMat.mul_add, A.inv_mul]
    have h1 : RMat.mul (RMat.mul (RMat.mul (RMat.mul (RMat.mul A.inv U) S.inv) V) A.inv) A.val = K1 := by
      simp only [K1]
      rw [RMat.mul_assoc _ A.inv A.val, A.inv_mul, Mat.mul_one]
    have h2 : RMat.mul A.inv (RMat.mul (RMat.mul U C.val) V) = RMat.add K1 K2 := by
      simp only [K1, K2]
      conv => lhs; rw [hC_left]
      rw [RMat.mul_add U, RMat.add_mul _ _ V, RMat.mul_add A.inv]
      congr 1
      · rw [← RMat.mul_assoc A.inv (RMat.mul U S.inv) V, ← RMat.mul_assoc A.inv U S.inv]
      · rw [← RMat.mul_assoc A.inv _ V]
        congr 1
        rw [← RMat.mul_assoc A.inv U _,
            ← RMat.mul_assoc (RMat.mul A.inv U) S.inv _,
            ← RMat.mul_assoc (RMat.mul (RMat.mul A.inv U) S.inv) VAiU C.val]
    have h3 : RMat.mul (RMat.mul (RMat.mul (RMat.mul (RMat.mul A.inv U) S.inv) V) A.inv)
                (RMat.mul (RMat.mul U C.val) V) = K2 := by
      simp only [K2, VAiU]
      rw [← RMat.mul_assoc _ (RMat.mul U C.val) V]
      congr 1
      rw [← RMat.mul_assoc _ U C.val]
      congr 1
      rw [RMat.mul_assoc (RMat.mul (RMat.mul A.inv U) S.inv) V A.inv,
          RMat.mul_assoc (RMat.mul (RMat.mul A.inv U) S.inv) (RMat.mul V A.inv) U]
    rw [h1, h2, h3]
    apply RMat.ext; intro i j
    change CRing.sub (CRing.add (Mat.one i j) (CRing.add (K1 i j) (K2 i j)))
             (CRing.add (K1 i j) (K2 i j)) = Mat.one i j
    exact CRing.add_sub_cancel _ _
  · -- Zero-extra-matmul vector action
    intro y
    rw [RMat.sub_mulVec, RMat.mulVec_mul, RMat.mulVec_mul, RMat.mulVec_mul, RMat.mulVec_mul]

/-! ### Nested Wrong-Basin Indistinguishability (`Nested-WBI`) -/

/-- An N-level nested trajectory carrying states `x_k(t) ∈ R^d` and transport operators `Φ_k`. -/
structure NestedTraj (N d : Nat) (R : Type u) where
  state : Fin N → Nat → Vec d R
  transport : Fin N → Mat d R

/-- Orthogonal group `O(d, R)` action on N-level nested trajectories. -/
def orthAct {N d : Nat} {R : Type u} [CRing R]
    (Q : OrthMat d R) (tr : NestedTraj N d R) : NestedTraj N d R where
  state k t := RMat.mulVec Q.val (tr.state k t)
  transport k := GLMat.conj Q.toGL (tr.transport k)

/-- Any purely `O(d)`-invariant wire encoding `N`-level nested trajectories into ANY output type `Out`
    (finite or infinite bytes). -/
structure OrthInvariantWire (N d : Nat) (R : Type u) [CRing R] (Out : Type v) where
  encode : NestedTraj N d R → Out
  orth_inv : ∀ (Q : OrthMat d R) (tr : NestedTraj N d R), encode (orthAct Q tr) = encode tr

/-- **D4 (Universal `O(d)`-Invariance of Norms, Inner Products, Gram Matrices & Holonomy Traces):**
    Every pairwise inner product `⟨x_k(t), x_l(s)⟩`, squared norm `‖x_k(t)‖²`, and iterated
    holonomy trace `tr(Φ_k^p)` is strictly invariant under `O(d, R)`. -/
theorem gram_and_holonomy_traces_are_orth_invariant {N d : Nat} {R : Type u} [CRing R]
    (Q : OrthMat d R) (tr : NestedTraj N d R) :
    (∀ (k l : Fin N) (t s : Nat),
      Vec.dot ((orthAct Q tr).state k t) ((orthAct Q tr).state l s) =
        Vec.dot (tr.state k t) (tr.state l s)) ∧
    (∀ (k : Fin N) (t : Nat),
      Vec.normSq ((orthAct Q tr).state k t) = Vec.normSq (tr.state k t)) ∧
    (∀ (k : Fin N) (p : Nat),
      Mat.trace (Mat.pow ((orthAct Q tr).transport k) p) = Mat.trace (Mat.pow (tr.transport k) p)) := by
  have hdot : ∀ (u v : Vec d R), Vec.dot (RMat.mulVec Q.val u) (RMat.mulVec Q.val v) = Vec.dot u v := by
    intro u v
    calc Vec.dot (RMat.mulVec Q.val u) (RMat.mulVec Q.val v)
        = Vec.dot (RMat.mulVec Q.val v) (RMat.mulVec Q.val u) := Vec.dot_comm _ _
      _ = Vec.dot v (RMat.mulVec (RMat.transpose Q.val) (RMat.mulVec Q.val u)) := by
            have := RMat.dot_mulVec_transpose (RMat.transpose Q.val) v (RMat.mulVec Q.val u)
            have htr : RMat.transpose (RMat.transpose Q.val) = Q.val := rfl
            rw [htr] at this
            exact this
      _ = Vec.dot v (RMat.mulVec (RMat.mul (RMat.transpose Q.val) Q.val) u) := by
            rw [RMat.mulVec_mul]
      _ = Vec.dot v (RMat.mulVec Mat.one u) := by rw [Q.trans_mul]
      _ = Vec.dot v u := by rw [Mat.one_mulVec]
      _ = Vec.dot u v := Vec.dot_comm _ _
  refine ⟨fun k l t s => hdot _ _, fun k t => hdot _ _, ?_⟩
  intro k p
  change Mat.trace (Mat.pow (GLMat.conj Q.toGL (tr.transport k)) p) = _
  rw [GLMat.conj_pow, GLMat.trace_conj]

/-- Constructive `N`-level nested `RESOLVE` inward spiral in `Z^{d+1}` converging to `+10 · e₀`. -/
def resolveSpiral (N d : Nat) : NestedTraj N (d + 1) Int where
  state _ t i :=
    if i.val = 0 then (10 : Int) + (if t < 4 then (4 - (t : Int)) else 0)
    else if i.val = 1 then (if t % 2 = 0 then (1 : Int) else (-1 : Int)) * (if t < 4 then (4 - (t : Int)) else 0)
    else 0
  transport _ := Mat.one

/-- Reflected `REINFORCE_WRONG` twin of `resolveSpiral` under `-I ∈ O(d+1, Int)`, converging to `-10 · e₀`. -/
def wrongSpiral (N d : Nat) : NestedTraj N (d + 1) Int :=
  orthAct OrthMat.negOne (resolveSpiral N d)

/-- **D5 (Nested Wrong-Basin Indistinguishability — `Nested-WBI`):**
    For ANY nesting degree `N`, ANY dimension `d + 1 ≥ 1`, ANY output space `Out`
    (even infinite bytes), and ANY purely `O(d+1)`-invariant wire `W`:
    (1) `W.encode (resolveSpiral N d) = W.encode (wrongSpiral N d)` identically across all `N` levels;
    (2) Every cross-level inner product, norm, and holonomy trace is identical;
    (3) Yet at EVERY nesting level `k` and step `t`, the `RESOLVE` and `REINFORCE_WRONG`
        states lie in strictly opposite basins (`x_0 ≥ 10 > 0` vs `x_0 ≤ -10 < 0`, hence distinct). -/
theorem nested_wbi_indistinguishability (N d : Nat) {Out : Type v}
    (W : OrthInvariantWire N (d + 1) Int Out) :
    W.encode (resolveSpiral N d) = W.encode (wrongSpiral N d) ∧
    (∀ (k l : Fin N) (t s : Nat),
      Vec.dot ((wrongSpiral N d).state k t) ((wrongSpiral N d).state l s) =
        Vec.dot ((resolveSpiral N d).state k t) ((resolveSpiral N d).state l s)) ∧
    (∀ (k : Fin N) (t : Nat),
      (resolveSpiral N d).state k t ⟨0, Nat.succ_pos d⟩ ≥ 10 ∧
      (wrongSpiral N d).state k t ⟨0, Nat.succ_pos d⟩ ≤ -10 ∧
      (resolveSpiral N d).state k t ≠ (wrongSpiral N d).state k t) := by
  refine ⟨(W.orth_inv OrthMat.negOne (resolveSpiral N d)).symm,
          (gram_and_holonomy_traces_are_orth_invariant OrthMat.negOne (resolveSpiral N d)).1, ?_⟩
  intro k t
  have hres : (resolveSpiral N d).state k t ⟨0, Nat.succ_pos d⟩ ≥ 10 := by
    unfold resolveSpiral; dsimp only
    split <;> omega
  have hneg : (wrongSpiral N d).state k t = Vec.neg ((resolveSpiral N d).state k t) := by
    unfold wrongSpiral orthAct OrthMat.negOne; dsimp only
    exact Mat.neg_one_mulVec _
  have hwrong : (wrongSpiral N d).state k t ⟨0, Nat.succ_pos d⟩ ≤ -10 := by
    rw [hneg]
    change -((resolveSpiral N d).state k t ⟨0, Nat.succ_pos d⟩) ≤ -10
    omega
  refine ⟨hres, hwrong, ?_⟩
  intro heq
  have h0 := congrFun heq ⟨0, Nat.succ_pos d⟩
  omega

/-! ### Minimal Signed Contragredient Witness Theorem (Wire-20 `W_aff` Slot) -/

/-- Invertible affine chart transformation `(A, b) ∈ GL(d, R) ⋉ R^d`. -/
structure AffChart (d : Nat) (R : Type u) [CRing R] where
  lin : GLMat d R
  shift : Vec d R

/-- Wire-20 signed affine functional `W_aff(w, c, x) = ⟨w, x - c⟩`. -/
def wAff {d : Nat} {R : Type u} [CRing R] (w c x : Vec d R) : R :=
  Vec.dot w (Vec.sub x c)

/-- Primal affine chart action `x' = A x + b`. -/
def affPrimal {d : Nat} {R : Type u} [CRing R] (ch : AffChart d R) (x : Vec d R) : Vec d R :=
  Vec.add (RMat.mulVec ch.lin.val x) ch.shift

/-- Contragredient covector chart action `w' = (A⁻¹)ᵀ w`. -/
def affContragredient {d : Nat} {R : Type u} [CRing R] (ch : AffChart d R) (w : Vec d R) : Vec d R :=
  RMat.mulVec (RMat.transpose ch.lin.inv) w

/-- **D6 (Exact `GL(d) ⋉ R^d` Contragredient Affine Invariance of `W_aff`):**
    Under ALL invertible affine chart changes `(A, b) ∈ GL(d, R) ⋉ R^d` with
    `x' = A x + b`, `c' = A c + b`, and contragredient covector `w' = (A⁻¹)ᵀ w`,
    `W_aff(w', c', x') = W_aff(w, c, x)` holds identically in every dimension `d`. -/
theorem wAff_affine_contragredient_invariant {d : Nat} {R : Type u} [CRing R]
    (ch : AffChart d R) (w c x : Vec d R) :
    wAff (affContragredient ch w) (affPrimal ch c) (affPrimal ch x) = wAff w c x := by
  unfold wAff affContragredient affPrimal
  rw [Vec.add_sub_add_right, ← RMat.mulVec_sub,
      RMat.dot_mulVec_transpose ch.lin.inv w (RMat.mulVec ch.lin.val (Vec.sub x c)),
      ← RMat.mulVec_mul, ch.lin.inv_mul, Mat.one_mulVec]

/-- **D7 (Exact Separation Criterion for `W_aff`):**
    `W_aff(w, c, x_star) ≠ W_aff(w, c, x_wrong)` if and only if `⟨w, x_star - x_wrong⟩ ≠ 0`. -/
theorem wAff_separates_iff_non_ker {d : Nat} {R : Type u} [CRing R]
    (w c x_star x_wrong : Vec d R) :
    wAff w c x_star ≠ wAff w c x_wrong ↔ Vec.dot w (Vec.sub x_star x_wrong) ≠ CRing.zero := by
  have hdiff : CRing.sub (wAff w c x_star) (wAff w c x_wrong) =
      Vec.dot w (Vec.sub x_star x_wrong) := by
    unfold wAff
    rw [← Vec.dot_sub_right]
    congr 1
    apply Vec.ext; intro i
    change CRing.sub (CRing.sub (x_star i) (c i)) (CRing.sub (x_wrong i) (c i)) =
           CRing.sub (x_star i) (x_wrong i)
    unfold CRing.sub
    rw [CRing.neg_add_rev, CRing.neg_neg]
    calc CRing.add (CRing.add (x_star i) (CRing.neg (c i))) (CRing.add (CRing.neg (x_wrong i)) (c i))
        = CRing.add (x_star i) (CRing.add (CRing.neg (c i)) (CRing.add (CRing.neg (x_wrong i)) (c i))) :=
            CRing.add_assoc _ _ _
      _ = CRing.add (x_star i) (CRing.add (CRing.add (CRing.neg (x_wrong i)) (c i)) (CRing.neg (c i))) := by
            rw [CRing.add_comm (CRing.neg (c i))]
      _ = CRing.add (x_star i) (CRing.add (CRing.neg (x_wrong i)) (CRing.add (c i) (CRing.neg (c i)))) := by
            rw [CRing.add_assoc (CRing.neg (x_wrong i))]
      _ = CRing.add (x_star i) (CRing.add (CRing.neg (x_wrong i)) CRing.zero) := by rw [CRing.add_neg]
      _ = CRing.add (x_star i) (CRing.neg (x_wrong i)) := by rw [CRing.add_zero]
  constructor
  · intro hne hzero
    rw [← hdiff] at hzero
    exact hne ((CRing.sub_eq_zero_iff _ _).mp hzero)
  · intro hne heq
    apply hne
    rw [← hdiff, heq, CRing.sub_self]

/-- **D8 (Single Signed Scalar `W_aff` Breaks `Nested-WBI` Across All `N` Levels):**
    With basis covector `w = e₀` and `c = 0`, `W_aff` takes strictly opposite signs on
    `resolveSpiral` (`≥ 10`) vs `wrongSpiral` (`≤ -10`) at EVERY nesting level `k` and step `t`,
    strictly breaking `Nested-WBI` with 1 signed scalar (2 bytes fp16). -/
theorem wAff_breaks_nested_wbi_sign_flip (N d : Nat) (k : Fin N) (t : Nat) :
    let w0 : Vec (d + 1) Int := fun i => if i.val = 0 then 1 else 0
    wAff w0 Vec.zero ((wrongSpiral N d).state k t) =
      -(wAff w0 Vec.zero ((resolveSpiral N d).state k t)) ∧
    10 ≤ wAff w0 Vec.zero ((resolveSpiral N d).state k t) ∧
    wAff w0 Vec.zero ((wrongSpiral N d).state k t) ≤ -10 ∧
    wAff w0 Vec.zero ((resolveSpiral N d).state k t) ≠
      wAff w0 Vec.zero ((wrongSpiral N d).state k t) := by
  dsimp only
  let w0 : Vec (d + 1) Int := fun i => if i.val = 0 then 1 else 0
  have heval : ∀ v : Vec (d + 1) Int, wAff w0 Vec.zero v = v ⟨0, Nat.succ_pos d⟩ := by
    intro v
    unfold wAff Vec.dot Vec.sub Vec.zero
    have hcongr : finSum (fun i : Fin (d + 1) => CRing.mul (w0 i) (CRing.sub (v i) CRing.zero)) =
        finSum (fun i : Fin (d + 1) => if i = ⟨0, Nat.succ_pos d⟩ then v i else (0 : Int)) := by
      apply finSum_congr; intro i
      by_cases hi : i = ⟨0, Nat.succ_pos d⟩
      · subst hi
        simp only [ite_true]
        change (1 : Int) * (v ⟨0, Nat.succ_pos d⟩ + -(0 : Int)) = v ⟨0, Nat.succ_pos d⟩
        omega
      · have hv : i.val ≠ 0 := fun h => hi (Fin.ext h)
        simp only [hi, ite_false]
        change (if i.val = 0 then (1 : Int) else 0) * (v i + -(0 : Int)) = 0
        simp only [hv, ite_false]
        omega
    rw [hcongr]
    exact finSum_delta_left ⟨0, Nat.succ_pos d⟩ v
  have hneg : (wrongSpiral N d).state k t = Vec.neg ((resolveSpiral N d).state k t) := by
    unfold wrongSpiral orthAct OrthMat.negOne; dsimp only
    exact Mat.neg_one_mulVec _
  rw [heval, heval, hneg]
  have hneg0 : Vec.neg ((resolveSpiral N d).state k t) ⟨0, Nat.succ_pos d⟩ =
      -((resolveSpiral N d).state k t ⟨0, Nat.succ_pos d⟩) := rfl
  rw [hneg0]
  have hres : 10 ≤ (resolveSpiral N d).state k t ⟨0, Nat.succ_pos d⟩ := by
    unfold resolveSpiral; dsimp only
    split <;> omega
  refine ⟨rfl, hres, by omega, by omega⟩

/-- **D9 (Dark-Fiber Null Counterexample for `W_aff`):**
    When the basin difference `x_star - x_wrong` lies in the dark fiber `ker(w)`,
    `x_star ≠ x_wrong` yet `W_aff(w, c, x_star) = W_aff(w, c, x_wrong)` for every center `c`. -/
theorem wAff_dark_fiber_null_counterexample (c : Vec 2 Int) :
    let w : Vec 2 Int := fun i => if i.val = 0 then 1 else 0
    let x_star : Vec 2 Int := fun i => if i.val = 1 then 1 else 0
    let x_wrong : Vec 2 Int := fun i => if i.val = 1 then -1 else 0
    x_star ≠ x_wrong ∧
    Vec.dot w (Vec.sub x_star x_wrong) = 0 ∧
    wAff w c x_star = wAff w c x_wrong := by
  dsimp only
  let w : Vec 2 Int := fun i => if i.val = 0 then 1 else 0
  let x_star : Vec 2 Int := fun i => if i.val = 1 then 1 else 0
  let x_wrong : Vec 2 Int := fun i => if i.val = 1 then -1 else 0
  have hne : x_star ≠ x_wrong := by
    intro h
    have h1 := congrFun h ⟨1, by decide⟩
    change (1 : Int) = (-1 : Int) at h1
    omega
  have hker : Vec.dot w (Vec.sub x_star x_wrong) = 0 := by decide
  have heq : wAff w c x_star = wAff w c x_wrong := by
    by_cases h : wAff w c x_star = wAff w c x_wrong
    · exact h
    · exact absurd hker ((wAff_separates_iff_non_ker w c x_star x_wrong).mp h)
  exact ⟨hne, hker, heq⟩

/-! ### Direct Minimax Wave / Visit Allocation Ceiling (`TGR-OMEGA-20` Foundation) -/

/-- Finite sum of natural numbers indexed by `Fin m`. -/
def natFinSum : {m : Nat} → (Fin m → Nat) → Nat
  | 0, _ => 0
  | m + 1, f => natFinSum (fun i : Fin m => f i.castSucc) + f (Fin.last m)

/-- Prefix sum `∑_{i ≤ k} f(i)` over `Fin m`. -/
def natPrefixSum {m : Nat} (f : Fin m → Nat) (k : Nat) : Nat :=
  natFinSum (fun i : Fin m => if i.val ≤ k then f i else 0)

private theorem natFinSum_mono {m : Nat} {f g : Fin m → Nat} (h : ∀ i, f i ≤ g i) :
    natFinSum f ≤ natFinSum g := by
  induction m with
  | zero => exact Nat.le_refl 0
  | succ m ih =>
    simp only [natFinSum]
    exact Nat.add_le_add (ih (fun i => h i.castSucc)) (h (Fin.last m))

private theorem natFinSum_mul_left {m : Nat} (c : Nat) (f : Fin m → Nat) :
    c * natFinSum f = natFinSum (fun i => c * f i) := by
  induction m with
  | zero => simp [natFinSum]
  | succ m ih =>
    simp only [natFinSum, Nat.mul_add, ih]

private theorem natFinSum_mul_right {m : Nat} (f : Fin m → Nat) (c : Nat) :
    natFinSum f * c = natFinSum (fun i => f i * c) := by
  induction m with
  | zero => simp [natFinSum]
  | succ m ih =>
    simp only [natFinSum, Nat.add_mul, ih]

private theorem natFinSum_ge_elem {m : Nat} (f : Fin m → Nat) (k : Fin m) :
    f k ≤ natFinSum f := by
  induction m with
  | zero => exact Fin.elim0 k
  | succ m ih =>
    refine Fin.lastCases ?_ ?_ k
    · simp only [natFinSum]; omega
    · intro j
      simp only [natFinSum]
      have h := ih (fun i => f i.castSucc) j
      omega

theorem natPrefixSum_pos {m : Nat} (w : Fin m → Nat) (hw : ∀ i, 0 < w i)
    {k : Nat} (hk : k < m) : 0 < natPrefixSum w k := by
  unfold natPrefixSum
  have hge := natFinSum_ge_elem (fun i : Fin m => if i.val ≤ k then w i else 0) ⟨k, hk⟩
  simp only [Nat.le_refl, ite_true] at hge
  have hpos := hw ⟨k, hk⟩
  omega

theorem natFinSum_pos {m : Nat} (hm : 0 < m) (w : Fin m → Nat) (hw : ∀ i, 0 < w i) :
    0 < natFinSum w := by
  have hge := natFinSum_ge_elem w ⟨0, hm⟩
  have hpos := hw ⟨0, hm⟩
  omega

/-- Deadline-attained rational ceiling `C_k / ∑_{j ≤ k} w_j` at wave prefix `k`. -/
def deadlineCeiling {m : Nat} (w C : Fin m → Nat) (hw : ∀ i, 0 < w i) (k : Fin m) : QNN :=
  QNN.mkPos (C k) (natPrefixSum w k.val) (natPrefixSum_pos w hw k.isLt)

/-- **D10 (Direct Minimax Prefix-Deadline Wave Allocation Ceiling):**
    For ANY discrete wave schedule `a : Fin m → Nat` feasible under cumulative deadline
    capacities `∀ k, ∑_{j ≤ k} a_j ≤ C_k`, any uniform rational rate `R : QNN` achieved
    across all waves (`∀ i, R ≤ a_i / w_i`) cannot exceed ANY prefix deadline ceiling:
    `∀ k : Fin m, R ≤ C_k / ∑_{j ≤ k} w_j`. -/
theorem minimax_wave_prefix_ceiling_upper_bound {m : Nat}
    (w C a : Fin m → Nat) (hw : ∀ i, 0 < w i)
    (hfeas : ∀ k : Fin m, natPrefixSum a k.val ≤ C k)
    (R : QNN) (hach : ∀ i : Fin m, R.le (QNN.mkPos (a i) (w i) (hw i))) :
    ∀ k : Fin m, R.le (deadlineCeiling w C hw k) := by
  intro k
  unfold QNN.le deadlineCeiling QNN.mkPos
  dsimp only
  have hpoint : ∀ i : Fin m,
      R.num * (if i.val ≤ k.val then w i else 0) ≤ (if i.val ≤ k.val then a i else 0) * R.den := by
    intro i
    split
    · exact hach i
    · simp
  have hsum : natFinSum (fun i : Fin m => R.num * (if i.val ≤ k.val then w i else 0)) ≤
      natFinSum (fun i : Fin m => (if i.val ≤ k.val then a i else 0) * R.den) :=
    natFinSum_mono hpoint
  rw [← natFinSum_mul_left, ← natFinSum_mul_right] at hsum
  have hcap : natPrefixSum a k.val * R.den ≤ C k * R.den :=
    Nat.mul_le_mul_right R.den (hfeas k)
  exact Nat.le_trans hsum hcap

/-- **D11 (Total-Capacity Rational & Discrete Minimax Allocation Ceiling):**
    Under total visit capacity `∑_i a_i ≤ cap` (`0 < m`), any feasible schedule achieving
    uniform rate `R` satisfies `R ≤ cap / ∑_i w_i`; for unit weights, any uniform discrete
    visit allocation `r ≤ a_i` satisfies `r * m ≤ cap`. -/
theorem minimax_wave_total_capacity_ceiling {m : Nat} (hm : 0 < m)
    (w a : Fin m → Nat) (cap : Nat) (hw : ∀ i, 0 < w i)
    (hcap : natFinSum a ≤ cap)
    (R : QNN) (hach : ∀ i : Fin m, R.le (QNN.mkPos (a i) (w i) (hw i))) :
    R.le (QNN.mkPos cap (natFinSum w) (natFinSum_pos hm w hw)) ∧
    (∀ r : Nat, (∀ i : Fin m, r ≤ a i) → r * m ≤ cap) := by
  constructor
  · unfold QNN.le QNN.mkPos; dsimp only
    have hsum : natFinSum (fun i : Fin m => R.num * w i) ≤
        natFinSum (fun i : Fin m => a i * R.den) :=
      natFinSum_mono (fun i => hach i)
    rw [← natFinSum_mul_left, ← natFinSum_mul_right] at hsum
    exact Nat.le_trans hsum (Nat.mul_le_mul_right R.den hcap)
  · intro r hr
    have hsum_const : ∀ n : Nat, natFinSum (fun _ : Fin n => r) = r * n := by
      intro n
      induction n with
      | zero => simp [natFinSum]
      | succ k ih =>
        simp only [natFinSum, ih, Nat.mul_succ]
    have hle : natFinSum (fun _ : Fin m => r) ≤ natFinSum a := natFinSum_mono hr
    rw [hsum_const m] at hle
    exact Nat.le_trans hle hcap

/-- **D12 (Exact Minimax Attainment for Deadline-Profile-Matching Schedules):**
    If a feasible schedule `aStar` matches a bottleneck deadline `kStar`
    (`∀ i, deadlineCeiling kStar ≤ aStar_i / w_i`), then:
    (1) `deadlineCeiling kStar` is the global minimum across all deadlines `k`;
    (2) NO feasible schedule `a` can achieve ANY rational rate strictly exceeding `deadlineCeiling kStar`. -/
theorem minimax_wave_profile_exact_attainment {m : Nat}
    (w C aStar : Fin m → Nat) (hw : ∀ i, 0 < w i) (kStar : Fin m)
    (hfeasStar : ∀ k : Fin m, natPrefixSum aStar k.val ≤ C k)
    (hmatch : ∀ i : Fin m, (deadlineCeiling w C hw kStar).le (QNN.mkPos (aStar i) (w i) (hw i))) :
    (∀ k : Fin m, (deadlineCeiling w C hw kStar).le (deadlineCeiling w C hw k)) ∧
    (∀ (a : Fin m → Nat) (R : QNN),
      (∀ k : Fin m, natPrefixSum a k.val ≤ C k) →
      (∀ i : Fin m, R.le (QNN.mkPos (a i) (w i) (hw i))) →
      R.le (deadlineCeiling w C hw kStar) ∧ ¬ (deadlineCeiling w C hw kStar).lt R) := by
  refine ⟨minimax_wave_prefix_ceiling_upper_bound w C aStar hw hfeasStar
            (deadlineCeiling w C hw kStar) hmatch, ?_⟩
  intro a R hfeas hach
  have hle := minimax_wave_prefix_ceiling_upper_bound w C a hw hfeas R hach kStar
  exact ⟨hle, QNN.not_lt_of_le hle⟩

/-- Concrete 4-wave `TGR-OMEGA-20` weights, prefix deadline capacities, and optimal schedule. -/
def omega20W : Fin 4 → Nat
  | ⟨0, _⟩ => 1 | ⟨1, _⟩ => 2 | ⟨2, _⟩ => 4 | ⟨3, _⟩ => 8

def omega20C : Fin 4 → Nat
  | ⟨0, _⟩ => 4 | ⟨1, _⟩ => 10 | ⟨2, _⟩ => 21 | ⟨3, _⟩ => 50

def omega20AStar : Fin 4 → Nat
  | ⟨0, _⟩ => 3 | ⟨1, _⟩ => 6 | ⟨2, _⟩ => 12 | ⟨3, _⟩ => 24

theorem omega20W_pos : ∀ i : Fin 4, 0 < omega20W i
  | ⟨0, _⟩ | ⟨1, _⟩ | ⟨2, _⟩ | ⟨3, _⟩ => by dsimp only [omega20W]; decide

/-- **D13 (Constructive `TGR-OMEGA-20` 4-Wave Minimax Optimum Witness):**
    Weights `[1, 2, 4, 8]`, prefix capacities `[4, 10, 21, 50]` (tight bottleneck at wave 2:
    `21 / (1 + 2 + 4) = 3`), and schedule `aStar = [3, 6, 12, 24]` attain the exact minimax
    optimum rate `3` across all 4 waves, and no feasible schedule can beat rate `3`. -/
theorem omega20_wave_schedule_optimum_witness :
    (∀ k : Fin 4, natPrefixSum omega20AStar k.val ≤ omega20C k) ∧
    (deadlineCeiling omega20W omega20C omega20W_pos ⟨2, by decide⟩).eqv (QNN.ofNat 3) ∧
    (∀ (a : Fin 4 → Nat) (R : QNN),
      (∀ k : Fin 4, natPrefixSum a k.val ≤ omega20C k) →
      (∀ i : Fin 4, R.le (QNN.mkPos (a i) (omega20W i) (omega20W_pos i))) →
      R.le (QNN.ofNat 3)) := by
  have hfeasStar : ∀ k : Fin 4, natPrefixSum omega20AStar k.val ≤ omega20C k := by
    intro k
    match k with
    | ⟨0, _⟩ | ⟨1, _⟩ | ⟨2, _⟩ | ⟨3, _⟩ =>
      dsimp only [omega20C, omega20AStar, natPrefixSum, natFinSum]
      decide
  have heqv : (deadlineCeiling omega20W omega20C omega20W_pos ⟨2, by decide⟩).eqv (QNN.ofNat 3) := by
    unfold QNN.eqv deadlineCeiling QNN.mkPos QNN.ofNat
    dsimp only [omega20C, omega20W, natPrefixSum, natFinSum]
    decide
  have hceilLe : (deadlineCeiling omega20W omega20C omega20W_pos ⟨2, by decide⟩).le (QNN.ofNat 3) := by
    unfold QNN.le deadlineCeiling QNN.mkPos QNN.ofNat
    dsimp only [omega20C, omega20W, natPrefixSum, natFinSum]
    decide
  refine ⟨hfeasStar, heqv, ?_⟩
  intro a R hfeas hach
  have hle := minimax_wave_prefix_ceiling_upper_bound omega20W omega20C a omega20W_pos hfeas R hach ⟨2, by decide⟩
  exact QNN.le_trans hle hceilLe

/-! ### Exact Byte Accounting for Wire-20 (`20 B/visit`) & Wire 2.0 (`72 B/visit`) -/

/-- Wire-20 (`20 B/visit` = `10 × fp16`) per-visit telemetry packet layout. -/
structure Wire20Layout where
  normBlockBytes : Nat        -- 4 B (2 × fp16)
  signedWitnessBytes : Nat    -- 2 B (1 × fp16 `W_aff`)
  anglePhaseBytes : Nat       -- 4 B (2 × fp16)
  shearCurvBytes : Nat        -- 4 B (2 × fp16)
  residDarkFiberBytes : Nat   -- 4 B (2 × fp16)
  exitGateMetaBytes : Nat     -- 2 B (1 × fp16)
deriving DecidableEq, Repr

def Wire20Layout.totalBytes (L : Wire20Layout) : Nat :=
  L.normBlockBytes + L.signedWitnessBytes + L.anglePhaseBytes +
  L.shearCurvBytes + L.residDarkFiberBytes + L.exitGateMetaBytes

def canonicalWire20 : Wire20Layout := ⟨4, 2, 4, 4, 4, 2⟩

/-- Wire 2.0 (`72 B/visit` = `36 × fp16`) extended per-visit telemetry packet layout. -/
structure Wire20V2Layout where
  subspaceProjBytes : Nat     -- 64 B (32 × fp16)
  spectralNormBytes : Nat     -- 4 B  (2 × fp16)
  signedWitnessBytes : Nat    -- 2 B  (1 × fp16 `W_aff`)
  gateFlagsBytes : Nat        -- 2 B  (1 × fp16)
deriving DecidableEq, Repr

def Wire20V2Layout.totalBytes (L : Wire20V2Layout) : Nat :=
  L.subspaceProjBytes + L.spectralNormBytes + L.signedWitnessBytes + L.gateFlagsBytes

def canonicalWire20V2 : Wire20V2Layout := ⟨64, 4, 2, 2⟩

/-- Total wire telemetry bytes across an `N`-level nested run with visit multiplicities `r`. -/
def nestedWireBytes (bytesPerVisit : Nat) (r : Nat → Nat) (N : Nat) : Nat :=
  bytesPerVisit * totalVisits r N

/-- **D14 (Exact Wire-20 & Wire 2.0 Byte Accounting and Nested Bandwidth Ratio):**
    (1) `Wire-20 = 4 + 2 + 4 + 4 + 4 + 2 = 20 B/visit = 10 × fp16`;
    (2) `Wire-2.0 = 64 + 4 + 2 + 2 = 72 B/visit = 36 × fp16`;
    (3) Exact `3.6×` ratio: `5 * Wire2.0 = 18 * Wire20` across arbitrary N-level nesting! -/
theorem wire20_and_wire2_0_byte_accounting (r : Nat → Nat) (N : Nat) :
    canonicalWire20.totalBytes = 20 ∧
    canonicalWire20.totalBytes = 10 * 2 ∧
    canonicalWire20V2.totalBytes = 72 ∧
    canonicalWire20V2.totalBytes = 36 * 2 ∧
    5 * nestedWireBytes canonicalWire20V2.totalBytes r N =
      18 * nestedWireBytes canonicalWire20.totalBytes r N := by
  refine ⟨by decide, by decide, by decide, by decide, ?_⟩
  unfold nestedWireBytes canonicalWire20V2 canonicalWire20 Wire20V2Layout.totalBytes Wire20Layout.totalBytes
  dsimp only
  omega

end NthNestWire20

/-! ============================================================================
    AXIOM AUDIT: `#print axioms` on EVERY Headline Theorem (50 Headline Theorems)
    ============================================================================ -/

-- Part A: N-Level Nested Covering Towers & Discrete p-Curvature
#print axioms NthNestWire20.nestedTower_word_equivariant
#print axioms NthNestWire20.nestedTower_invWord_equivariant
#print axioms NthNestWire20.nestedTower_observable_lossless_lift
#print axioms NthNestWire20.nestedTower_deck_aut_unique_on_connected_regular
#print axioms NthNestWire20.nestedTower_cover_iso_unique_up_to_deck
#print axioms NthNestWire20.nestedTower_visit_product_composition
#print axioms NthNestWire20.totalVisits_pos
#print axioms NthNestWire20.unipotent_shear_pCurv_exact
#print axioms NthNestWire20.unipotent_shear_int_obstruction
#print axioms NthNestWire20.unipotent_shear_char_p_collapse
#print axioms NthNestWire20.unipotent_unitShear_mod_p_iff_dvd
#print axioms NthNestWire20.nested_cyclic_covers_simultaneous_trivialization
#print axioms NthNestWire20.nested_level_unipotent_obstruction_breaks_tower

-- Part B: Recursive N-Degree Schur-Kreiss Shear Compounding & Stability
#print axioms NthNestWire20.schur2_pow_exact
#print axioms NthNestWire20.schur2_comp_exact
#print axioms NthNestWire20.schur2_nested_power_exact
#print axioms NthNestWire20.normal_positive_gate_nested_monotone
#print axioms NthNestWire20.cascade_mat_upper_triangular_and_eigenvalues
#print axioms NthNestWire20.cascade_normal_zero_overshoot
#print axioms NthNestWire20.cascade_exponential_shear_compounding_exact
#print axioms NthNestWire20.cascade_exponential_transient_amplification
#print axioms NthNestWire20.cascade_flat_vs_nested_witness
#print axioms NthNestWire20.signed_gate_breaks_symmetry_and_normality
#print axioms NthNestWire20.isotropic_positive_gate_preserves_symmetry_and_normality
#print axioms NthNestWire20.signed_vs_isotropic_gate_concrete_witness
#print axioms NthNestWire20.single_level_schur_kreiss_early_exit
#print axioms NthNestWire20.nested_early_exit_telescoping_bound
#print axioms NthNestWire20.tc_leaky_uniform_depth_ceiling

-- Part C: N-Fold Harder-Narasimhan Tensor Slopes & Arakelov Dark-Fiber Loss
#print axioms NthNestWire20.BPDComponent.nFoldTens_rk
#print axioms NthNestWire20.BPDComponent.nFoldTens_slope_add
#print axioms NthNestWire20.BPDComponent.nFold_family_tensor_slopes_add
#print axioms NthNestWire20.BPDComponent.nFold_non_disjoint_boundary_counterexample
#print axioms NthNestWire20.NestedBottleneck.nested_bottleneck_dark_fiber_deg_loss
#print axioms NthNestWire20.NestedBottleneck.nested_bottleneck_dark_fiber_vol_loss
#print axioms NthNestWire20.NestedBottleneck.nested_bottleneck_rank_conservation
#print axioms NthNestWire20.NestedBottleneck.nested_bottleneck_faithful_zero_loss

-- Part D: Wire-20 & Wire 2.0 Mathematical Foundations
#print axioms NthNestWire20.pythagorean_dark_fiber_conservation
#print axioms NthNestWire20.orthogonal_projector_dark_fiber_pythagoras
#print axioms NthNestWire20.woodbury_low_rank_wire_identity
#print axioms NthNestWire20.gram_and_holonomy_traces_are_orth_invariant
#print axioms NthNestWire20.nested_wbi_indistinguishability
#print axioms NthNestWire20.wAff_affine_contragredient_invariant
#print axioms NthNestWire20.wAff_separates_iff_non_ker
#print axioms NthNestWire20.wAff_breaks_nested_wbi_sign_flip
#print axioms NthNestWire20.wAff_dark_fiber_null_counterexample
#print axioms NthNestWire20.minimax_wave_prefix_ceiling_upper_bound
#print axioms NthNestWire20.minimax_wave_total_capacity_ceiling
#print axioms NthNestWire20.minimax_wave_profile_exact_attainment
#print axioms NthNestWire20.omega20_wave_schedule_optimum_witness
#print axioms NthNestWire20.wire20_and_wire2_0_byte_accounting
