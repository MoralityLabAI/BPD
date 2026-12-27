/-
  NK-COHOMOLOGY-01: Local-to-Global Semantic Consistency (Centipede Local Observers)

  Compiled in pure Lean 4.35.0 core (no Mathlib dependency), `-DwarningAsError=true`,
  ZERO `sorry`, standard Lean kernel axioms only (verified via `#print axioms` below).

  Theorems (16 core theorems + 2 companions = 18 kernel-verified results):
    T1.  `naive_cochain_is_coboundary`
    T2.  `cochain_complex_iff_flat`
    T3.  `layer1_latent_transport_invariance`
    T4.  `layer2_sheaf_iso_cochain_and_exactness` (+ `layer2_local_system_delta1_and_flatness`)
    T5.  `layer3_affine_shift_invariance`
    T6.  `hodge_pythagoras_optimality_unique`
    T7.  `tree_vanishing_invertible`
    T8.  `fundamental_cycle_exact_iff_invertible`
    T9.  `centipede_prism_bianchi_identity`
    T10. `quad_holonomy_conservation`
    T11. `prism_exact_iff_base_and_walls`
    T12. `anchored_uniqueness_and_observability` (+ `anchored_kernel_trivial_connected_inv`)
    T13. `ce1_tree_noninvertible_obstruction`
    T14. `ce2_hidden_cycle_blindness`
    T15. `ce3_dark_fiber_and_ce4_curvature`
    T16. `ce5_hollow_cylinder_and_ce6_relu_gap`
-/

namespace NkCohomology01

/-! ## Section 0: Lightweight Core Algebraic Structures (No Mathlib) -/

/-- Abelian group in core Lean 4. -/
class AbGroup (A : Type u) where
  zero : A
  add  : A → A → A
  neg  : A → A
  add_assoc : ∀ a b c, add (add a b) c = add a (add b c)
  zero_add  : ∀ a, add zero a = a
  add_zero  : ∀ a, add a zero = a
  add_neg   : ∀ a, add a (neg a) = zero
  add_comm  : ∀ a b, add a b = add b a

namespace AbGroup

def sub {A : Type u} [AbGroup A] (a b : A) : A := add a (neg b)

theorem neg_add {A : Type u} [AbGroup A] (a : A) : add (neg a) a = zero := by
  rw [add_comm, add_neg]

theorem add_left_cancel {A : Type u} [AbGroup A] {a b c : A}
    (h : add a b = add a c) : b = c := by
  calc b = add zero b := (zero_add b).symm
    _ = add (add (neg a) a) b := by rw [neg_add]
    _ = add (neg a) (add a b) := add_assoc _ _ _
    _ = add (neg a) (add a c) := by rw [h]
    _ = add (add (neg a) a) c := (add_assoc _ _ _).symm
    _ = add zero c := by rw [neg_add]
    _ = c := zero_add c

theorem add_right_cancel {A : Type u} [AbGroup A] {a b c : A}
    (h : add a c = add b c) : a = b := by
  apply add_left_cancel (a := c)
  rw [add_comm c a, add_comm c b]
  exact h

theorem neg_zero {A : Type u} [AbGroup A] : neg (zero : A) = zero := by
  apply add_left_cancel (a := (zero : A))
  rw [add_neg, add_zero]

theorem neg_neg {A : Type u} [AbGroup A] (a : A) : neg (neg a) = a := by
  apply add_left_cancel (a := neg a)
  rw [add_neg, neg_add]

theorem neg_add_rev {A : Type u} [AbGroup A] (a b : A) :
    neg (add a b) = add (neg a) (neg b) := by
  apply add_left_cancel (a := add a b)
  rw [add_neg]
  calc zero = add zero zero := (add_zero zero).symm
    _ = add (add a (neg a)) (add b (neg b)) := by rw [add_neg, add_neg]
    _ = add a (add (neg a) (add b (neg b))) := add_assoc _ _ _
    _ = add a (add (add b (neg b)) (neg a)) := by rw [add_comm (neg a)]
    _ = add a (add b (add (neg b) (neg a))) := by rw [add_assoc b]
    _ = add (add a b) (add (neg b) (neg a)) := (add_assoc _ _ _).symm
    _ = add (add a b) (add (neg a) (neg b)) := by rw [add_comm (neg b) (neg a)]

theorem sub_self {A : Type u} [AbGroup A] (a : A) : sub a a = zero :=
  add_neg a

theorem sub_zero {A : Type u} [AbGroup A] (a : A) : sub a zero = a := by
  unfold sub; rw [neg_zero, add_zero]

theorem zero_sub {A : Type u} [AbGroup A] (a : A) : sub zero a = neg a := by
  unfold sub; rw [zero_add]

theorem sub_eq_zero_iff {A : Type u} [AbGroup A] {a b : A} :
    sub a b = zero ↔ a = b := by
  constructor
  · intro h
    apply add_right_cancel (c := neg b)
    rw [add_neg]
    exact h
  · intro h
    subst h
    exact sub_self a

theorem sub_eq_iff_eq_add {A : Type u} [AbGroup A] {a b c : A} :
    sub a b = c ↔ a = add b c := by
  constructor
  · intro h
    unfold sub at h
    calc a = add a zero := (add_zero a).symm
      _ = add a (add (neg b) b) := by rw [neg_add]
      _ = add (add a (neg b)) b := (add_assoc _ _ _).symm
      _ = add c b := by rw [h]
      _ = add b c := add_comm _ _
  · intro h
    unfold sub
    rw [h, add_comm b c, add_assoc c b (neg b), add_neg, add_zero]

theorem add_sub_cancel {A : Type u} [AbGroup A] (a b : A) :
    sub (add a b) b = a := by
  unfold sub
  rw [add_assoc, add_neg, add_zero]

theorem sub_add_cancel {A : Type u} [AbGroup A] (a b : A) :
    add (sub a b) b = a := by
  unfold sub
  rw [add_assoc, neg_add, add_zero]

theorem add_sub_assoc {A : Type u} [AbGroup A] (a b c : A) :
    add a (sub b c) = sub (add a b) c := by
  unfold sub
  exact (add_assoc a b (neg c)).symm

theorem add_four_swap {A : Type u} [AbGroup A] (a b c d : A) :
    add (add a b) (add c d) = add (add a c) (add b d) := by
  calc add (add a b) (add c d)
      = add a (add b (add c d)) := add_assoc _ _ _
    _ = add a (add (add b c) d) := by rw [← add_assoc b c d]
    _ = add a (add (add c b) d) := by rw [add_comm b c]
    _ = add a (add c (add b d)) := by rw [add_assoc c b d]
    _ = add (add a c) (add b d) := (add_assoc _ _ _).symm

theorem sub_sub_sub {A : Type u} [AbGroup A] (a b c d : A) :
    sub (sub a b) (sub c d) = add (sub a c) (sub d b) := by
  unfold sub
  rw [neg_add_rev, neg_neg, add_four_swap, add_comm (neg b) d]

theorem telescope_diff {A : Type u} [AbGroup A] (x y z : A) :
    add (sub x y) (sub y z) = sub x z := by
  unfold sub
  rw [add_assoc, ← add_assoc (neg y) y (neg z), neg_add, zero_add]

theorem diff_same_head {A : Type u} [AbGroup A] (x y z : A) :
    sub (sub x y) (sub x z) = sub z y := by
  rw [sub_sub_sub, sub_self, zero_add]

end AbGroup

instance : AbGroup Int where
  zero := 0
  add := Int.add
  neg := Int.neg
  add_assoc := Int.add_assoc
  zero_add := Int.zero_add
  add_zero := Int.add_zero
  add_neg := Int.add_right_neg
  add_comm := Int.add_comm

/-- Additive group homomorphism. -/
structure AddHom (A B : Type u) [AbGroup A] [AbGroup B] where
  toFun   : A → B
  map_add : ∀ x y, toFun (AbGroup.add x y) = AbGroup.add (toFun x) (toFun y)

namespace AddHom

def id (A : Type u) [AbGroup A] : AddHom A A where
  toFun := fun x => x
  map_add := fun _ _ => rfl

def zero (A B : Type u) [AbGroup A] [AbGroup B] : AddHom A B where
  toFun := fun _ => AbGroup.zero
  map_add := fun _ _ => (AbGroup.add_zero AbGroup.zero).symm

def negHom (A : Type u) [AbGroup A] : AddHom A A where
  toFun := AbGroup.neg
  map_add := AbGroup.neg_add_rev

theorem map_zero {A B : Type u} [AbGroup A] [AbGroup B] (f : AddHom A B) :
    f.toFun AbGroup.zero = AbGroup.zero := by
  apply AbGroup.add_left_cancel (a := f.toFun AbGroup.zero)
  rw [← f.map_add, AbGroup.add_zero, AbGroup.add_zero]

theorem map_neg {A B : Type u} [AbGroup A] [AbGroup B] (f : AddHom A B) (x : A) :
    f.toFun (AbGroup.neg x) = AbGroup.neg (f.toFun x) := by
  apply AbGroup.add_left_cancel (a := f.toFun x)
  rw [← f.map_add, AbGroup.add_neg, f.map_zero, AbGroup.add_neg]

theorem map_sub {A B : Type u} [AbGroup A] [AbGroup B] (f : AddHom A B) (x y : A) :
    f.toFun (AbGroup.sub x y) = AbGroup.sub (f.toFun x) (f.toFun y) := by
  unfold AbGroup.sub
  rw [f.map_add, f.map_neg]

end AddHom

/-- Additive group isomorphism. -/
structure AddEquiv (A B : Type u) [AbGroup A] [AbGroup B] extends AddHom A B where
  invFun    : B → A
  left_inv  : ∀ x, invFun (toFun x) = x
  right_inv : ∀ y, toFun (invFun y) = y

namespace AddEquiv

theorem inv_add {A B : Type u} [AbGroup A] [AbGroup B] (e : AddEquiv A B) (x y : B) :
    e.invFun (AbGroup.add x y) = AbGroup.add (e.invFun x) (e.invFun y) := by
  have h : e.toFun (e.invFun (AbGroup.add x y)) =
           e.toFun (AbGroup.add (e.invFun x) (e.invFun y)) := by
    rw [e.right_inv, e.map_add, e.right_inv, e.right_inv]
  have h2 := congrArg e.invFun h
  rw [e.left_inv, e.left_inv] at h2
  exact h2

theorem injective {A B : Type u} [AbGroup A] [AbGroup B] (e : AddEquiv A B)
    {x y : A} (h : e.toFun x = e.toFun y) : x = y := by
  have h2 := congrArg e.invFun h
  rw [e.left_inv, e.left_inv] at h2
  exact h2

end AddEquiv

/-- Plain bijection between arbitrary types (for Layer-1 latent coordinate transport). -/
structure Bijection (A B : Type u) where
  toFun     : A → B
  invFun    : B → A
  left_inv  : ∀ x, invFun (toFun x) = x
  right_inv : ∀ y, toFun (invFun y) = y

/-- Lightweight ordered commutative ring for algebraic Hodge orthogonality & optimality. -/
class OrderedCommRing (R : Type u) extends AbGroup R where
  one : R
  mul : R → R → R
  le  : R → R → Prop
  mul_comm : ∀ a b, mul a b = mul b a
  mul_assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c)
  left_distrib : ∀ a b c, mul a (add b c) = add (mul a b) (mul a c)
  le_refl : ∀ a, le a a
  le_trans : ∀ a b c, le a b → le b c → le a c
  add_le_add_right : ∀ a b c, le a b → le (add a c) (add b c)

instance : OrderedCommRing Int where
  zero := 0
  add := Int.add
  neg := Int.neg
  add_assoc := Int.add_assoc
  zero_add := Int.zero_add
  add_zero := Int.add_zero
  add_neg := Int.add_right_neg
  add_comm := Int.add_comm
  one := 1
  mul := Int.mul
  le := Int.le
  mul_comm := Int.mul_comm
  mul_assoc := Int.mul_assoc
  left_distrib := Int.mul_add
  le_refl := Int.le_refl
  le_trans := fun _ _ _ => Int.le_trans
  add_le_add_right := fun _ _ c h => Int.add_le_add_right h c

/-! ## Section 1: Finite Oriented Graphs, Cellular Sheaves & Local Systems -/

/-- A finite oriented graph (parallel edges and self-loops allowed). -/
structure FinGraph (V E : Type) where
  src : E → V
  tgt : E → V

/-- A cellular sheaf of abelian groups on `G` with possibly non-invertible restriction maps
    `ρSrc e : SV (src e) → SE e` and `ρTgt e : SV (tgt e) → SE e`. -/
structure CellularSheaf {V E : Type} (G : FinGraph V E) where
  SV : V → Type
  SE : E → Type
  instV : ∀ v, AbGroup (SV v)
  instE : ∀ e, AbGroup (SE e)
  ρSrc : ∀ e, @AddHom (SV (G.src e)) (SE e) (instV (G.src e)) (instE e)
  ρTgt : ∀ e, @AddHom (SV (G.tgt e)) (SE e) (instV (G.tgt e)) (instE e)

def SheafC0 {V E : Type} {G : FinGraph V E} (F : CellularSheaf G) : Type :=
  ∀ v : V, F.SV v

def SheafC1 {V E : Type} {G : FinGraph V E} (F : CellularSheaf G) : Type :=
  ∀ e : E, F.SE e

/-- 0-coboundary operator of a cellular sheaf: `(δ0 s) e = ρTgt e (s (tgt e)) - ρSrc e (s (src e))`. -/
def sheafDelta0 {V E : Type} {G : FinGraph V E} (F : CellularSheaf G)
    (s : SheafC0 F) : SheafC1 F :=
  fun e =>
    @AbGroup.sub (F.SE e) (F.instE e)
      (@AddHom.toFun (F.SV (G.tgt e)) (F.SE e) (F.instV (G.tgt e)) (F.instE e) (F.ρTgt e) (s (G.tgt e)))
      (@AddHom.toFun (F.SV (G.src e)) (F.SE e) (F.instV (G.src e)) (F.instE e) (F.ρSrc e) (s (G.src e)))

def sheafIsCoboundary {V E : Type} {G : FinGraph V E} (F : CellularSheaf G)
    (ω : SheafC1 F) : Prop :=
  ∃ s : SheafC0 F, sheafDelta0 F s = ω

/-- Uniform-stalk local-transport system on `G` (possibly non-invertible additive `T e : A → A`). -/
structure LocalSystem {V E : Type} (G : FinGraph V E) (A : Type) [AbGroup A] where
  T : E → AddHom A A

def delta0 {V E : Type} {G : FinGraph V E} {A : Type} [AbGroup A]
    (L : LocalSystem G A) (s : V → A) : E → A :=
  fun e => AbGroup.sub (s (G.tgt e)) ((L.T e).toFun (s (G.src e)))

def isCoboundary {V E : Type} {G : FinGraph V E} {A : Type} [AbGroup A]
    (L : LocalSystem G A) (ω : E → A) : Prop :=
  ∃ s : V → A, delta0 L s = ω

def cochainAdd {I A : Type} [AbGroup A] (x y : I → A) : I → A :=
  fun i => AbGroup.add (x i) (y i)

def cochainSub {I A : Type} [AbGroup A] (x y : I → A) : I → A :=
  fun i => AbGroup.sub (x i) (y i)

theorem delta0_add {V E : Type} {G : FinGraph V E} {A : Type} [AbGroup A]
    (L : LocalSystem G A) (s1 s2 : V → A) :
    delta0 L (cochainAdd s1 s2) = cochainAdd (delta0 L s1) (delta0 L s2) := by
  funext e
  unfold delta0 cochainAdd AbGroup.sub
  rw [(L.T e).map_add, AbGroup.neg_add_rev, AbGroup.add_four_swap]

/-- Oriented diamond square 2-cell:
      `e1 : v0 → v1`, `e2 : v1 → v2` (top path)
      `e4 : v0 → v3`, `e3 : v3 → v2` (bottom path). -/
structure Square {V E : Type} (G : FinGraph V E) where
  v0 : V
  v1 : V
  v2 : V
  v3 : V
  e1 : E
  e2 : E
  e3 : E
  e4 : E
  he1_src : G.src e1 = v0
  he1_tgt : G.tgt e1 = v1
  he2_src : G.src e2 = v1
  he2_tgt : G.tgt e2 = v2
  he3_src : G.src e3 = v3
  he3_tgt : G.tgt e3 = v2
  he4_src : G.src e4 = v0
  he4_tgt : G.tgt e4 = v3

/-- Twisted 1-coboundary on a square 2-cell (requires NO invertibility of `T`):
    `(δ1 ω) f = [ω(e2) + T(e2)(ω(e1))] - [ω(e3) + T(e3)(ω(e4))]`. -/
def delta1Sq {V E : Type} {G : FinGraph V E} {A : Type} [AbGroup A]
    (L : LocalSystem G A) (f : Square G) (ω : E → A) : A :=
  AbGroup.sub
    (AbGroup.add (ω f.e2) ((L.T f.e2).toFun (ω f.e1)))
    (AbGroup.add (ω f.e3) ((L.T f.e3).toFun (ω f.e4)))

/-- Flatness of transport on a square 2-cell: `T(e2) ∘ T(e1) = T(e3) ∘ T(e4)`. -/
def isFlatSq {V E : Type} {G : FinGraph V E} {A : Type} [AbGroup A]
    (L : LocalSystem G A) (f : Square G) : Prop :=
  ∀ a : A, (L.T f.e2).toFun ((L.T f.e1).toFun a) = (L.T f.e3).toFun ((L.T f.e4).toFun a)

theorem delta1Sq_add {V E : Type} {G : FinGraph V E} {A : Type} [AbGroup A]
    (L : LocalSystem G A) (f : Square G) (ω1 ω2 : E → A) :
    delta1Sq L f (cochainAdd ω1 ω2) = AbGroup.add (delta1Sq L f ω1) (delta1Sq L f ω2) := by
  unfold delta1Sq cochainAdd
  rw [(L.T f.e2).map_add, (L.T f.e3).map_add]
  unfold AbGroup.sub
  rw [AbGroup.add_four_swap (ω1 f.e2) (ω2 f.e2),
      AbGroup.add_four_swap (ω1 f.e3) (ω2 f.e3),
      AbGroup.neg_add_rev,
      AbGroup.add_four_swap]

/-! ## Section 2: T1 & T2 — Fake-Cohomology Audit & Exact Cochain Identity -/

/-- **Theorem 1 (`naive_cochain_is_coboundary`):**
    Any 1-cochain defined directly as edge differences of a single global vertex tuple
    `ω_naive(e) = ρTgt e (π (tgt e) (h (tgt e))) - ρSrc e (π (src e) (h (src e)))`
    is ALWAYS a 1-coboundary (`ω_naive ∈ im(δ0)`). -/
theorem naive_cochain_is_coboundary
    {V E : Type} {G : FinGraph V E} (F : CellularSheaf G)
    (H : V → Type) (h : ∀ v, H v) (π : ∀ v, H v → F.SV v) :
    let ω_naive : SheafC1 F := fun e =>
      @AbGroup.sub (F.SE e) (F.instE e)
        (@AddHom.toFun (F.SV (G.tgt e)) (F.SE e) (F.instV (G.tgt e)) (F.instE e)
          (F.ρTgt e) (π (G.tgt e) (h (G.tgt e))))
        (@AddHom.toFun (F.SV (G.src e)) (F.SE e) (F.instV (G.src e)) (F.instE e)
          (F.ρSrc e) (π (G.src e) (h (G.src e))))
    sheafIsCoboundary F ω_naive := by
  intro ω_naive
  exact ⟨fun v => π v (h v), rfl⟩

/-- Exact formula for `δ1 (δ0 s)` on any diamond square (valid even without invertibility). -/
theorem delta1Sq_delta0_eq
    {V E : Type} {G : FinGraph V E} {A : Type} [AbGroup A]
    (L : LocalSystem G A) (f : Square G) (s : V → A) :
    delta1Sq L f (delta0 L s) =
      AbGroup.sub
        ((L.T f.e3).toFun ((L.T f.e4).toFun (s f.v0)))
        ((L.T f.e2).toFun ((L.T f.e1).toFun (s f.v0))) := by
  unfold delta1Sq delta0
  rw [f.he1_src, f.he1_tgt, f.he2_src, f.he2_tgt, f.he3_src, f.he3_tgt, f.he4_src, f.he4_tgt]
  rw [(L.T f.e2).map_sub, (L.T f.e3).map_sub]
  rw [AbGroup.telescope_diff, AbGroup.telescope_diff, AbGroup.diff_same_head]

/-- **Theorem 2 (`cochain_complex_iff_flat`):**
    On any oriented square `f`, `(∀ s, δ1 (δ0 s) f = 0)` holds IF AND ONLY IF transport on `f`
    is flat (`T(e2) ∘ T(e1) = T(e3) ∘ T(e4)`). Requires NO invertibility of `T`. -/
theorem cochain_complex_iff_flat
    {V E : Type} [DecidableEq V] {G : FinGraph V E} {A : Type} [AbGroup A]
    (L : LocalSystem G A) (f : Square G) :
    (∀ s : V → A, delta1Sq L f (delta0 L s) = AbGroup.zero) ↔ isFlatSq L f := by
  constructor
  · intro hzero a
    let s : V → A := fun v => if v = f.v0 then a else AbGroup.zero
    have hs := hzero s
    rw [delta1Sq_delta0_eq] at hs
    have hv0 : s f.v0 = a := by simp [s]
    rw [hv0] at hs
    exact (AbGroup.sub_eq_zero_iff.mp hs).symm
  · intro hflat s
    rw [delta1Sq_delta0_eq, hflat (s f.v0), AbGroup.sub_self]

/-! ## Section 3: T3, T4, T5 — Coordinate Transport Invariance (All 3 Gauge Layers) -/

/-- Intertwining discrepancy 1-cochain `ω_int(e) = π_w(Φ_e(h_u)) - T_e(π_u(h_u)) - c_e`. -/
def omegaInt {V E : Type} {G : FinGraph V E} {A : Type} [AbGroup A]
    (L : LocalSystem G A) (H : V → Type)
    (Φ : ∀ e, H (G.src e) → H (G.tgt e))
    (π : ∀ v, H v → A)
    (h : ∀ v, H v) (c : E → A) : E → A :=
  fun e =>
    AbGroup.sub
      (AbGroup.sub (π (G.tgt e) (Φ e (h (G.src e)))) ((L.T e).toFun (π (G.src e) (h (G.src e)))))
      (c e)

/-- Finite sum in an abelian group. -/
def abSum {A : Type} [AbGroup A] : List A → A
  | [] => AbGroup.zero
  | x :: xs => AbGroup.add x (abSum xs)

/-- Edge-overlap aggregated discrepancy `ω_offset(e) = Σ_{(hu, hw) ∈ U_e} (π_w(hw) - T_e(π_u(hu))) - c_e`. -/
def omegaOverlapSum {V E : Type} {G : FinGraph V E} {A : Type} [AbGroup A]
    (L : LocalSystem G A) (H : V → Type)
    (π : ∀ v, H v → A)
    (pairs : ∀ e, List (H (G.src e) × H (G.tgt e)))
    (c : E → A) : E → A :=
  fun e =>
    AbGroup.sub
      (abSum ((pairs e).map (fun p => AbGroup.sub (π (G.tgt e) p.2) ((L.T e).toFun (π (G.src e) p.1)))))
      (c e)

/-- **Theorem 3 (`layer1_latent_transport_invariance`):**
    Under arbitrary vertex bijections `g v : H v ≃ H' v`, transporting `Φ`, `π`, `h`, and
    edge-overlap sample lists leaves BOTH `ω_int` and `ω_offset` strictly identical as 1-cochains. -/
theorem layer1_latent_transport_invariance
    {V E : Type} {G : FinGraph V E} {A : Type} [AbGroup A]
    (L : LocalSystem G A) (H H' : V → Type)
    (g : ∀ v, Bijection (H v) (H' v))
    (Φ : ∀ e, H (G.src e) → H (G.tgt e))
    (π : ∀ v, H v → A)
    (h : ∀ v, H v)
    (pairs : ∀ e, List (H (G.src e) × H (G.tgt e)))
    (c : E → A) :
    let Φ' : ∀ e, H' (G.src e) → H' (G.tgt e) :=
      fun e x => (g (G.tgt e)).toFun (Φ e ((g (G.src e)).invFun x))
    let π' : ∀ v, H' v → A := fun v x => π v ((g v).invFun x)
    let h' : ∀ v, H' v := fun v => (g v).toFun (h v)
    let pairs' : ∀ e, List (H' (G.src e) × H' (G.tgt e)) :=
      fun e => (pairs e).map (fun p => ((g (G.src e)).toFun p.1, (g (G.tgt e)).toFun p.2))
    omegaInt L H' Φ' π' h' c = omegaInt L H Φ π h c
    ∧ omegaOverlapSum L H' π' pairs' c = omegaOverlapSum L H π pairs c := by
  intro Φ' π' h' pairs'
  constructor
  · funext e
    simp only [omegaInt, Φ', π', h', (g (G.src e)).left_inv, (g (G.tgt e)).left_inv]
  · funext e
    simp only [omegaOverlapSum, pairs', π', List.map_map]
    congr 1
    congr 1
    apply List.map_congr_left
    intro p _
    simp only [Function.comp_apply, (g (G.src e)).left_inv, (g (G.tgt e)).left_inv]

/-- Isomorphism of cellular sheaves `(αV, αE)` intertwining restriction maps. -/
structure SheafIso {V E : Type} {G : FinGraph V E}
    (F1 F2 : CellularSheaf G) where
  αV : ∀ v, @AddEquiv (F1.SV v) (F2.SV v) (F1.instV v) (F2.instV v)
  αE : ∀ e, @AddEquiv (F1.SE e) (F2.SE e) (F1.instE e) (F2.instE e)
  commSrc : ∀ e x,
    letI := F1.instV (G.src e); letI := F2.instV (G.src e)
    letI := F1.instE e; letI := F2.instE e
    (F2.ρSrc e).toFun ((αV (G.src e)).toFun x) = (αE e).toFun ((F1.ρSrc e).toFun x)
  commTgt : ∀ e x,
    letI := F1.instV (G.tgt e); letI := F2.instV (G.tgt e)
    letI := F1.instE e; letI := F2.instE e
    (F2.ρTgt e).toFun ((αV (G.tgt e)).toFun x) = (αE e).toFun ((F1.ρTgt e).toFun x)

/-- **Theorem 4 (`layer2_sheaf_iso_cochain_and_exactness`):**
    An admissible semantic sheaf isomorphism `(αV, αE)` induces a cochain isomorphism commuting
    with `δ0`, preserving exactness (`ω ∈ im(δ0) ↔ α1 ω ∈ im(δ0')`). -/
theorem layer2_sheaf_iso_cochain_and_exactness
    {V E : Type} {G : FinGraph V E}
    (F1 F2 : CellularSheaf G) (α : SheafIso F1 F2) :
    let α0 : SheafC0 F1 → SheafC0 F2 := fun s v =>
      letI := F1.instV v; letI := F2.instV v
      (α.αV v).toFun (s v)
    let α1 : SheafC1 F1 → SheafC1 F2 := fun ω e =>
      letI := F1.instE e; letI := F2.instE e
      (α.αE e).toFun (ω e)
    (∀ s, sheafDelta0 F2 (α0 s) = α1 (sheafDelta0 F1 s))
    ∧ (∀ ω, sheafIsCoboundary F1 ω ↔ sheafIsCoboundary F2 (α1 ω)) := by
  intro α0 α1
  have hcomm : ∀ s, sheafDelta0 F2 (α0 s) = α1 (sheafDelta0 F1 s) := by
    intro s
    funext e
    letI := F1.instV (G.src e); letI := F2.instV (G.src e)
    letI := F1.instV (G.tgt e); letI := F2.instV (G.tgt e)
    letI := F1.instE e; letI := F2.instE e
    change AbGroup.sub ((F2.ρTgt e).toFun ((α.αV (G.tgt e)).toFun (s (G.tgt e))))
                       ((F2.ρSrc e).toFun ((α.αV (G.src e)).toFun (s (G.src e)))) =
           (α.αE e).toFun (AbGroup.sub ((F1.ρTgt e).toFun (s (G.tgt e)))
                                       ((F1.ρSrc e).toFun (s (G.src e))))
    rw [α.commTgt e (s (G.tgt e)), α.commSrc e (s (G.src e)), (α.αE e).toAddHom.map_sub]
  refine ⟨hcomm, ?_⟩
  intro ω
  constructor
  · rintro ⟨s, hs⟩
    refine ⟨α0 s, ?_⟩
    rw [hcomm, hs]
  · rintro ⟨s2, hs2⟩
    let s1 : SheafC0 F1 := fun v =>
      letI := F1.instV v; letI := F2.instV v
      (α.αV v).invFun (s2 v)
    refine ⟨s1, ?_⟩
    funext e
    letI := F1.instE e; letI := F2.instE e
    apply (α.αE e).injective
    have hstep := congrFun (hcomm s1) e
    have hs2' : α0 s1 = s2 := by
      funext v
      letI := F1.instV v; letI := F2.instV v
      exact (α.αV v).right_inv (s2 v)
    rw [hs2', hs2] at hstep
    exact hstep.symm

/-- Layer-2 companion for `LocalSystem` squares: semantic stalk automorphisms intertwine `δ1` and flatness. -/
theorem layer2_local_system_delta1_and_flatness
    {V E : Type} {G : FinGraph V E} {A B : Type} [AbGroup A] [AbGroup B]
    (L1 : LocalSystem G A) (L2 : LocalSystem G B)
    (α : V → AddEquiv A B)
    (hT : ∀ e x, (L2.T e).toFun ((α (G.src e)).toFun x) = (α (G.tgt e)).toFun ((L1.T e).toFun x))
    (f : Square G) :
    let α1 : (E → A) → (E → B) := fun ω e => (α (G.tgt e)).toFun (ω e)
    (∀ ω, delta1Sq L2 f (α1 ω) = (α f.v2).toFun (delta1Sq L1 f ω))
    ∧ (isFlatSq L1 f ↔ isFlatSq L2 f) := by
  intro α1
  have hd1 : ∀ ω, delta1Sq L2 f (α1 ω) = (α f.v2).toFun (delta1Sq L1 f ω) := by
    intro ω
    unfold delta1Sq α1
    have h2 : (L2.T f.e2).toFun ((α (G.tgt f.e1)).toFun (ω f.e1)) =
              (α f.v2).toFun ((L1.T f.e2).toFun (ω f.e1)) := by
      have hsrc : G.tgt f.e1 = G.src f.e2 := by rw [f.he1_tgt, f.he2_src]
      have htgt : G.tgt f.e2 = f.v2 := f.he2_tgt
      rw [hsrc, hT f.e2 (ω f.e1), htgt]
    have h3 : (L2.T f.e3).toFun ((α (G.tgt f.e4)).toFun (ω f.e4)) =
              (α f.v2).toFun ((L1.T f.e3).toFun (ω f.e4)) := by
      have hsrc : G.tgt f.e4 = G.src f.e3 := by rw [f.he4_tgt, f.he3_src]
      have htgt : G.tgt f.e3 = f.v2 := f.he3_tgt
      rw [hsrc, hT f.e3 (ω f.e4), htgt]
    rw [h2, h3, f.he2_tgt, f.he3_tgt]
    rw [← (α f.v2).map_add, ← (α f.v2).map_add, ← (α f.v2).toAddHom.map_sub]
  refine ⟨hd1, ?_⟩
  have hcomp : ∀ a,
      (L2.T f.e2).toFun ((L2.T f.e1).toFun ((α f.v0).toFun a)) =
        (α f.v2).toFun ((L1.T f.e2).toFun ((L1.T f.e1).toFun a)) ∧
      (L2.T f.e3).toFun ((L2.T f.e4).toFun ((α f.v0).toFun a)) =
        (α f.v2).toFun ((L1.T f.e3).toFun ((L1.T f.e4).toFun a)) := by
    intro a
    constructor
    · have h1 := hT f.e1 a
      rw [f.he1_src, f.he1_tgt] at h1
      rw [h1]
      have h2 := hT f.e2 ((L1.T f.e1).toFun a)
      rw [f.he2_src, f.he2_tgt] at h2
      exact h2
    · have h4 := hT f.e4 a
      rw [f.he4_src, f.he4_tgt] at h4
      rw [h4]
      have h3 := hT f.e3 ((L1.T f.e4).toFun a)
      rw [f.he3_src, f.he3_tgt] at h3
      exact h3
  constructor
  · intro hf1 b
    have := hcomp ((α f.v0).invFun b)
    rw [(α f.v0).right_inv b] at this
    rw [this.1, this.2, hf1 ((α f.v0).invFun b)]
  · intro hf2 a
    apply (α f.v2).injective
    have := hcomp a
    rw [← this.1, ← this.2, hf2 ((α f.v0).toFun a)]

/-- **Theorem 5 (`layer3_affine_shift_invariance`):**
    Shifting local observers by `b : V → A` transforms `ω ↦ ω + δ0 b`, preserving exactness,
    `δ1` on flat squares, and the harmonic component `h` of any orthogonal Hodge split. -/
theorem layer3_affine_shift_invariance
    {V E : Type} {G : FinGraph V E} {A : Type} [AbGroup A]
    (L : LocalSystem G A) (ω : E → A) (b : V → A) :
    (isCoboundary L (cochainAdd ω (delta0 L b)) ↔ isCoboundary L ω)
    ∧ (∀ f : Square G, isFlatSq L f → delta1Sq L f (cochainAdd ω (delta0 L b)) = delta1Sq L f ω)
    ∧ (∀ {R : Type} [OrderedCommRing R] (ip : (E → A) → (E → A) → R)
         (bStar : V → A) (h : E → A),
         ω = cochainAdd (delta0 L bStar) h →
         (∀ c : V → A, ip (delta0 L c) h = AbGroup.zero) →
         cochainAdd ω (delta0 L b) = cochainAdd (delta0 L (cochainAdd bStar b)) h
         ∧ (∀ c : V → A, ip (delta0 L c) h = AbGroup.zero)) := by
  refine ⟨?_, ?_, ?_⟩
  · constructor
    · rintro ⟨s, hs⟩
      refine ⟨cochainSub s b, ?_⟩
      funext e
      have he : AbGroup.add (ω e) (delta0 L b e) = delta0 L s e := (congrFun hs e).symm
      unfold delta0 cochainSub
      rw [(L.T e).map_sub]
      apply AbGroup.add_right_cancel (c := delta0 L b e)
      rw [he]
      unfold delta0 AbGroup.sub
      rw [AbGroup.neg_add_rev, AbGroup.neg_neg]
      calc AbGroup.add (AbGroup.add (AbGroup.add (s (G.tgt e)) (AbGroup.neg (b (G.tgt e))))
            (AbGroup.add (AbGroup.neg ((L.T e).toFun (s (G.src e)))) ((L.T e).toFun (b (G.src e)))))
            (AbGroup.add (b (G.tgt e)) (AbGroup.neg ((L.T e).toFun (b (G.src e)))))
          = AbGroup.add
              (AbGroup.add (s (G.tgt e)) (AbGroup.neg ((L.T e).toFun (s (G.src e)))))
              (AbGroup.add (AbGroup.add (AbGroup.neg (b (G.tgt e))) ((L.T e).toFun (b (G.src e))))
                (AbGroup.add (b (G.tgt e)) (AbGroup.neg ((L.T e).toFun (b (G.src e)))))) := by
            rw [AbGroup.add_four_swap (s (G.tgt e)), AbGroup.add_assoc]
        _ = AbGroup.add (s (G.tgt e)) (AbGroup.neg ((L.T e).toFun (s (G.src e)))) := by
            rw [AbGroup.add_four_swap (AbGroup.neg (b (G.tgt e))), AbGroup.neg_add,
                AbGroup.add_neg, AbGroup.add_zero, AbGroup.add_zero]
    · rintro ⟨s, hs⟩
      refine ⟨cochainAdd s b, ?_⟩
      rw [delta0_add, hs]
  · intro f hf
    rw [delta1Sq_add, delta1Sq_delta0_eq, hf (b f.v0), AbGroup.sub_self, AbGroup.add_zero]
  · intro R _ ip bStar h hsplit horth
    refine ⟨?_, horth⟩
    rw [hsplit, delta0_add]
    funext e
    unfold cochainAdd
    rw [AbGroup.add_assoc, AbGroup.add_comm (h e) (delta0 L b e), ← AbGroup.add_assoc]

/-! ## Section 4: T6 — Algebraic Discrete Hodge Pythagoras, Optimality & Uniqueness -/

/-- Symmetric PSD bilinear form on a cochain space `C` valued in an `OrderedCommRing R`. -/
structure BilinForm (C R : Type) [AbGroup C] [OrderedCommRing R] where
  ip : C → C → R
  symm : ∀ x y, ip x y = ip y x
  add_left : ∀ x y z, ip (AbGroup.add x y) z = AbGroup.add (ip x z) (ip y z)
  neg_left : ∀ x y, ip (AbGroup.neg x) y = AbGroup.neg (ip x y)
  psd : ∀ x, OrderedCommRing.le AbGroup.zero (ip x x)

theorem BilinForm.add_right {C R : Type} [AbGroup C] [OrderedCommRing R]
    (B : BilinForm C R) (x y z : C) :
    B.ip x (AbGroup.add y z) = AbGroup.add (B.ip x y) (B.ip x z) := by
  rw [B.symm, B.add_left, B.symm y x, B.symm z x]

theorem BilinForm.sub_left {C R : Type} [AbGroup C] [OrderedCommRing R]
    (B : BilinForm C R) (x y z : C) :
    B.ip (AbGroup.sub x y) z = AbGroup.sub (B.ip x z) (B.ip y z) := by
  unfold AbGroup.sub; rw [B.add_left, B.neg_left]

theorem BilinForm.sub_right {C R : Type} [AbGroup C] [OrderedCommRing R]
    (B : BilinForm C R) (x y z : C) :
    B.ip x (AbGroup.sub y z) = AbGroup.sub (B.ip x y) (B.ip x z) := by
  rw [B.symm, B.sub_left, B.symm y x, B.symm z x]

/-- **Theorem 6 (`hodge_pythagoras_optimality_unique`):**
    For any Hodge split `ω = d(b*) + h` with `h ⊥ im(d)` under a symmetric PSD bilinear form `B`:
    (1) Exact Pythagoras: `‖ω‖² = ‖d(b*)‖² + ‖h‖²`;
    (2) Global least-squares optimality: `∀ b, ‖h‖² ≤ ‖ω - d(b)‖²`;
    (3) Uniqueness of `h` whenever `B` is positive-definite (`‖x‖² = 0 → x = 0`). -/
theorem hodge_pythagoras_optimality_unique
    {C0 C1 R : Type} [AbGroup C0] [AbGroup C1] [OrderedCommRing R]
    (d : AddHom C0 C1) (B : BilinForm C1 R)
    (ω : C1) (bStar : C0) (h : C1)
    (hsplit : ω = AbGroup.add (d.toFun bStar) h)
    (horth : ∀ c : C0, B.ip (d.toFun c) h = AbGroup.zero) :
    B.ip ω ω = AbGroup.add (B.ip (d.toFun bStar) (d.toFun bStar)) (B.ip h h)
    ∧ (∀ b : C0, OrderedCommRing.le (B.ip h h) (B.ip (AbGroup.sub ω (d.toFun b)) (AbGroup.sub ω (d.toFun b))))
    ∧ ((∀ x : C1, B.ip x x = AbGroup.zero → x = AbGroup.zero) →
       ∀ b2 h2, ω = AbGroup.add (d.toFun b2) h2 →
         (∀ c : C0, B.ip (d.toFun c) h2 = AbGroup.zero) → h2 = h) := by
  have pyth : ∀ c : C0, ∀ k : C1, (∀ z, B.ip (d.toFun z) k = AbGroup.zero) →
      B.ip (AbGroup.add (d.toFun c) k) (AbGroup.add (d.toFun c) k) =
      AbGroup.add (B.ip (d.toFun c) (d.toFun c)) (B.ip k k) := by
    intro c k hk
    rw [B.add_left, B.add_right, B.add_right, hk c, B.symm k (d.toFun c), hk c,
        AbGroup.add_zero, AbGroup.zero_add]
  refine ⟨?_, ?_, ?_⟩
  · rw [hsplit]; exact pyth bStar h horth
  · intro b
    have hdiff : AbGroup.sub ω (d.toFun b) = AbGroup.add (d.toFun (AbGroup.sub bStar b)) h := by
      rw [hsplit, d.map_sub]
      unfold AbGroup.sub
      rw [AbGroup.add_assoc, AbGroup.add_comm h (AbGroup.neg (d.toFun b)), ← AbGroup.add_assoc]
    rw [hdiff, pyth (AbGroup.sub bStar b) h horth]
    have h0 := OrderedCommRing.add_le_add_right AbGroup.zero
      (B.ip (d.toFun (AbGroup.sub bStar b)) (d.toFun (AbGroup.sub bStar b)))
      (B.ip h h) (B.psd _)
    rw [AbGroup.zero_add] at h0
    exact h0
  · intro hpd b2 h2 hsplit2 horth2
    have hsub : AbGroup.sub h2 h = d.toFun (AbGroup.sub bStar b2) := by
      rw [d.map_sub]
      have heq : AbGroup.add (d.toFun bStar) h = AbGroup.add (d.toFun b2) h2 := by
        rw [← hsplit, hsplit2]
      apply AbGroup.add_right_cancel (c := h)
      rw [AbGroup.sub_add_cancel]
      apply AbGroup.add_left_cancel (a := d.toFun b2)
      rw [← heq]
      unfold AbGroup.sub
      calc AbGroup.add (d.toFun bStar) h
          = AbGroup.add (AbGroup.add AbGroup.zero (d.toFun bStar)) h := by rw [AbGroup.zero_add]
        _ = AbGroup.add (AbGroup.add (AbGroup.add (d.toFun b2) (AbGroup.neg (d.toFun b2))) (d.toFun bStar)) h := by
            rw [AbGroup.add_neg]
        _ = AbGroup.add (AbGroup.add (d.toFun b2) (AbGroup.add (AbGroup.neg (d.toFun b2)) (d.toFun bStar))) h := by
            rw [AbGroup.add_assoc (d.toFun b2) (AbGroup.neg (d.toFun b2)) (d.toFun bStar)]
        _ = AbGroup.add (d.toFun b2) (AbGroup.add (AbGroup.add (AbGroup.neg (d.toFun b2)) (d.toFun bStar)) h) :=
            AbGroup.add_assoc _ _ _
        _ = AbGroup.add (d.toFun b2) (AbGroup.add (AbGroup.add (d.toFun bStar) (AbGroup.neg (d.toFun b2))) h) := by
            rw [AbGroup.add_comm (AbGroup.neg (d.toFun b2)) (d.toFun bStar)]
    have hzero : B.ip (AbGroup.sub h2 h) (AbGroup.sub h2 h) = AbGroup.zero := by
      calc B.ip (AbGroup.sub h2 h) (AbGroup.sub h2 h)
          = B.ip (d.toFun (AbGroup.sub bStar b2)) (AbGroup.sub h2 h) := by rw [hsub]
        _ = AbGroup.sub (B.ip (d.toFun (AbGroup.sub bStar b2)) h2)
                        (B.ip (d.toFun (AbGroup.sub bStar b2)) h) := B.sub_right _ _ _
        _ = AbGroup.sub AbGroup.zero AbGroup.zero := by rw [horth2, horth]
        _ = AbGroup.zero := AbGroup.sub_self _
    exact AbGroup.sub_eq_zero_iff.mp (hpd _ hzero)

/-! ## Section 5: T7 & T8 — Spanning-Tree Transport, Tree Vanishing & Cycle Holonomy -/

/-- Invertible local-transport system (`T e ∈ Aut(A)` for every edge `e`). -/
structure InvLocalSystem {V E : Type} (G : FinGraph V E) (A : Type) [AbGroup A] where
  T : E → AddEquiv A A

def InvLocalSystem.toLocal {V E : Type} {G : FinGraph V E} {A : Type} [AbGroup A]
    (L : InvLocalSystem G A) : LocalSystem G A :=
  ⟨fun e => (L.T e).toAddHom⟩

/-- Rooted spanning tree witness on a finite connected graph `G`. -/
structure SpanTree {V E : Type} (G : FinGraph V E) where
  root   : V
  depth  : V → Nat
  parent : V → Option (E × Bool)
  root_parent : parent root = none
  parent_none_iff : ∀ v, parent v = none → v = root
  parent_fwd : ∀ v e, parent v = some (e, true) →
    G.tgt e = v ∧ depth (G.src e) < depth v
  parent_bwd : ∀ v e, parent v = some (e, false) →
    G.src e = v ∧ depth (G.tgt e) < depth v

def SpanTree.isTreeEdge {V E : Type} {G : FinGraph V E} (Tr : SpanTree G) (e : E) : Prop :=
  Tr.parent (G.tgt e) = some (e, true) ∨ Tr.parent (G.src e) = some (e, false)

/-- Affine transport from `Tr.root` (starting at `x`) to vertex `v` along the spanning tree. -/
def treeAff {V E : Type} {G : FinGraph V E} {A : Type} [AbGroup A]
    (L : InvLocalSystem G A) (Tr : SpanTree G) (ω : E → A) (x : A) (v : V) : A :=
  match hp : Tr.parent v with
  | none => x
  | some (e, true) =>
    have _ : Tr.depth (G.src e) < Tr.depth v := (Tr.parent_fwd v e hp).2
    AbGroup.add ((L.T e).toFun (treeAff L Tr ω x (G.src e))) (ω e)
  | some (e, false) =>
    have _ : Tr.depth (G.tgt e) < Tr.depth v := (Tr.parent_bwd v e hp).2
    (L.T e).invFun (AbGroup.sub (treeAff L Tr ω x (G.tgt e)) (ω e))
termination_by Tr.depth v

/-- Linear transport along the spanning tree (`ω = 0`). -/
def treeLin {V E : Type} {G : FinGraph V E} {A : Type} [AbGroup A]
    (L : InvLocalSystem G A) (Tr : SpanTree G) (x : A) (v : V) : A :=
  treeAff L Tr (fun _ => AbGroup.zero) x v

/-- Inverse linear transport from vertex `v` back to `Tr.root` along the spanning tree. -/
def treeLinInv {V E : Type} {G : FinGraph V E} {A : Type} [AbGroup A]
    (L : InvLocalSystem G A) (Tr : SpanTree G) (v : V) (y : A) : A :=
  match hp : Tr.parent v with
  | none => y
  | some (e, true) =>
    have _ : Tr.depth (G.src e) < Tr.depth v := (Tr.parent_fwd v e hp).2
    treeLinInv L Tr (G.src e) ((L.T e).invFun y)
  | some (e, false) =>
    have _ : Tr.depth (G.tgt e) < Tr.depth v := (Tr.parent_bwd v e hp).2
    treeLinInv L Tr (G.tgt e) ((L.T e).toFun y)
termination_by Tr.depth v

theorem treeAff_none {V E : Type} {G : FinGraph V E} {A : Type} [AbGroup A]
    (L : InvLocalSystem G A) (Tr : SpanTree G) (ω : E → A) (x : A) (v : V)
    (hp : Tr.parent v = none) : treeAff L Tr ω x v = x := by
  rw [treeAff]; split <;> simp_all

theorem treeAff_fwd {V E : Type} {G : FinGraph V E} {A : Type} [AbGroup A]
    (L : InvLocalSystem G A) (Tr : SpanTree G) (ω : E → A) (x : A) (v : V) (e : E)
    (hp : Tr.parent v = some (e, true)) :
    treeAff L Tr ω x v = AbGroup.add ((L.T e).toFun (treeAff L Tr ω x (G.src e))) (ω e) := by
  rw [treeAff]; split <;> simp_all

theorem treeAff_bwd {V E : Type} {G : FinGraph V E} {A : Type} [AbGroup A]
    (L : InvLocalSystem G A) (Tr : SpanTree G) (ω : E → A) (x : A) (v : V) (e : E)
    (hp : Tr.parent v = some (e, false)) :
    treeAff L Tr ω x v = (L.T e).invFun (AbGroup.sub (treeAff L Tr ω x (G.tgt e)) (ω e)) := by
  rw [treeAff]; split <;> simp_all

theorem treeLinInv_none {V E : Type} {G : FinGraph V E} {A : Type} [AbGroup A]
    (L : InvLocalSystem G A) (Tr : SpanTree G) (v : V) (y : A)
    (hp : Tr.parent v = none) : treeLinInv L Tr v y = y := by
  rw [treeLinInv]; split <;> simp_all

theorem treeLinInv_fwd {V E : Type} {G : FinGraph V E} {A : Type} [AbGroup A]
    (L : InvLocalSystem G A) (Tr : SpanTree G) (v : V) (e : E) (y : A)
    (hp : Tr.parent v = some (e, true)) :
    treeLinInv L Tr v y = treeLinInv L Tr (G.src e) ((L.T e).invFun y) := by
  rw [treeLinInv]; split <;> simp_all

theorem treeLinInv_bwd {V E : Type} {G : FinGraph V E} {A : Type} [AbGroup A]
    (L : InvLocalSystem G A) (Tr : SpanTree G) (v : V) (e : E) (y : A)
    (hp : Tr.parent v = some (e, false)) :
    treeLinInv L Tr v y = treeLinInv L Tr (G.tgt e) ((L.T e).toFun y) := by
  rw [treeLinInv]; split <;> simp_all

theorem treeLinInv_add {V E : Type} {G : FinGraph V E} {A : Type} [AbGroup A]
    (L : InvLocalSystem G A) (Tr : SpanTree G) (v : V) (x y : A) :
    treeLinInv L Tr v (AbGroup.add x y) =
      AbGroup.add (treeLinInv L Tr v x) (treeLinInv L Tr v y) := by
  cases hp : Tr.parent v with
  | none =>
    rw [treeLinInv_none L Tr v _ hp, treeLinInv_none L Tr v _ hp, treeLinInv_none L Tr v _ hp]
  | some p =>
    rcases p with ⟨e, dir⟩
    cases dir with
    | true =>
      have _ : Tr.depth (G.src e) < Tr.depth v := (Tr.parent_fwd v e hp).2
      rw [treeLinInv_fwd L Tr v e _ hp, treeLinInv_fwd L Tr v e _ hp, treeLinInv_fwd L Tr v e _ hp,
          (L.T e).inv_add]
      exact treeLinInv_add L Tr (G.src e) _ _
    | false =>
      have _ : Tr.depth (G.tgt e) < Tr.depth v := (Tr.parent_bwd v e hp).2
      rw [treeLinInv_bwd L Tr v e _ hp, treeLinInv_bwd L Tr v e _ hp, treeLinInv_bwd L Tr v e _ hp,
          (L.T e).map_add]
      exact treeLinInv_add L Tr (G.tgt e) _ _
termination_by Tr.depth v

theorem treeAff_split {V E : Type} {G : FinGraph V E} {A : Type} [AbGroup A]
    (L : InvLocalSystem G A) (Tr : SpanTree G) (ω : E → A) (x : A) (v : V) :
    treeAff L Tr ω x v = AbGroup.add (treeLin L Tr x v) (treeAff L Tr ω AbGroup.zero v) := by
  unfold treeLin
  cases hp : Tr.parent v with
  | none =>
    rw [treeAff_none L Tr ω x v hp, treeAff_none L Tr _ x v hp, treeAff_none L Tr ω AbGroup.zero v hp,
        AbGroup.add_zero]
  | some p =>
    rcases p with ⟨e, dir⟩
    cases dir with
    | true =>
      have _ : Tr.depth (G.src e) < Tr.depth v := (Tr.parent_fwd v e hp).2
      rw [treeAff_fwd L Tr ω x v e hp, treeAff_fwd L Tr _ x v e hp, treeAff_fwd L Tr ω AbGroup.zero v e hp,
          AbGroup.add_zero]
      have ih := treeAff_split L Tr ω x (G.src e)
      unfold treeLin at ih
      rw [ih, (L.T e).map_add, AbGroup.add_assoc]
    | false =>
      have _ : Tr.depth (G.tgt e) < Tr.depth v := (Tr.parent_bwd v e hp).2
      rw [treeAff_bwd L Tr ω x v e hp, treeAff_bwd L Tr _ x v e hp, treeAff_bwd L Tr ω AbGroup.zero v e hp,
          AbGroup.sub_zero]
      have ih := treeAff_split L Tr ω x (G.tgt e)
      unfold treeLin at ih
      rw [ih, ← AbGroup.add_sub_assoc, (L.T e).inv_add]
termination_by Tr.depth v

theorem treeLinInv_left_inv {V E : Type} {G : FinGraph V E} {A : Type} [AbGroup A]
    (L : InvLocalSystem G A) (Tr : SpanTree G) (v : V) (x : A) :
    treeLinInv L Tr v (treeLin L Tr x v) = x := by
  unfold treeLin
  cases hp : Tr.parent v with
  | none =>
    rw [treeAff_none L Tr _ x v hp, treeLinInv_none L Tr v x hp]
  | some p =>
    rcases p with ⟨e, dir⟩
    cases dir with
    | true =>
      have _ : Tr.depth (G.src e) < Tr.depth v := (Tr.parent_fwd v e hp).2
      rw [treeAff_fwd L Tr _ x v e hp, AbGroup.add_zero, treeLinInv_fwd L Tr v e _ hp, (L.T e).left_inv]
      exact treeLinInv_left_inv L Tr (G.src e) x
    | false =>
      have _ : Tr.depth (G.tgt e) < Tr.depth v := (Tr.parent_bwd v e hp).2
      rw [treeAff_bwd L Tr _ x v e hp, AbGroup.sub_zero, treeLinInv_bwd L Tr v e _ hp, (L.T e).right_inv]
      exact treeLinInv_left_inv L Tr (G.tgt e) x
termination_by Tr.depth v

theorem treeLinInv_right_inv {V E : Type} {G : FinGraph V E} {A : Type} [AbGroup A]
    (L : InvLocalSystem G A) (Tr : SpanTree G) (v : V) (y : A) :
    treeLin L Tr (treeLinInv L Tr v y) v = y := by
  unfold treeLin
  cases hp : Tr.parent v with
  | none =>
    rw [treeLinInv_none L Tr v y hp, treeAff_none L Tr _ y v hp]
  | some p =>
    rcases p with ⟨e, dir⟩
    cases dir with
    | true =>
      have _ : Tr.depth (G.src e) < Tr.depth v := (Tr.parent_fwd v e hp).2
      rw [treeLinInv_fwd L Tr v e y hp, treeAff_fwd L Tr _ _ v e hp, AbGroup.add_zero]
      have ih := treeLinInv_right_inv L Tr (G.src e) ((L.T e).invFun y)
      unfold treeLin at ih
      rw [ih, (L.T e).right_inv]
    | false =>
      have _ : Tr.depth (G.tgt e) < Tr.depth v := (Tr.parent_bwd v e hp).2
      rw [treeLinInv_bwd L Tr v e y hp, treeAff_bwd L Tr _ _ v e hp, AbGroup.sub_zero]
      have ih := treeLinInv_right_inv L Tr (G.tgt e) ((L.T e).toFun y)
      unfold treeLin at ih
      rw [ih, (L.T e).left_inv]
termination_by Tr.depth v

theorem treeAff_on_treeEdge {V E : Type} {G : FinGraph V E} {A : Type} [AbGroup A]
    (L : InvLocalSystem G A) (Tr : SpanTree G) (ω : E → A) (x : A)
    (e : E) (ht : Tr.isTreeEdge e) :
    delta0 L.toLocal (treeAff L Tr ω x) e = ω e := by
  rcases ht with hfwd | hbwd
  · unfold delta0 InvLocalSystem.toLocal
    rw [treeAff_fwd L Tr ω x (G.tgt e) e hfwd, AbGroup.add_comm, AbGroup.add_sub_cancel]
  · unfold delta0 InvLocalSystem.toLocal
    rw [treeAff_bwd L Tr ω x (G.src e) e hbwd, (L.T e).right_inv]
    unfold AbGroup.sub
    rw [AbGroup.neg_add_rev, AbGroup.neg_neg, ← AbGroup.add_assoc, AbGroup.add_neg, AbGroup.zero_add]

theorem solution_eq_treeAff {V E : Type} {G : FinGraph V E} {A : Type} [AbGroup A]
    (L : InvLocalSystem G A) (Tr : SpanTree G) (ω : E → A) (s : V → A)
    (hs : delta0 L.toLocal s = ω) (v : V) :
    s v = treeAff L Tr ω (s Tr.root) v := by
  cases hp : Tr.parent v with
  | none =>
    rw [treeAff_none L Tr ω (s Tr.root) v hp, Tr.parent_none_iff v hp]
  | some p =>
    rcases p with ⟨e, dir⟩
    cases dir with
    | true =>
      have ⟨htgt, _⟩ := Tr.parent_fwd v e hp
      rw [treeAff_fwd L Tr ω (s Tr.root) v e hp, ← solution_eq_treeAff L Tr ω s hs (G.src e)]
      have he := congrFun hs e
      unfold delta0 InvLocalSystem.toLocal at he
      rw [htgt] at he
      exact AbGroup.sub_eq_iff_eq_add.mp he
    | false =>
      have ⟨hsrc, _⟩ := Tr.parent_bwd v e hp
      rw [treeAff_bwd L Tr ω (s Tr.root) v e hp, ← solution_eq_treeAff L Tr ω s hs (G.tgt e)]
      have he := congrFun hs e
      unfold delta0 InvLocalSystem.toLocal at he
      rw [hsrc] at he
      have he2 := AbGroup.sub_eq_iff_eq_add.mp he
      have he3 : (L.T e).toFun (s v) = AbGroup.sub (s (G.tgt e)) (ω e) := by
        rw [he2, AbGroup.add_sub_cancel]
      have he4 := congrArg (L.T e).invFun he3
      rw [(L.T e).left_inv] at he4
      exact he4
termination_by Tr.depth v

/-- **Theorem 7 (`tree_vanishing_invertible`):**
    On any finite tree (`∀ e, Tr.isTreeEdge e`) with invertible transitions `T e ∈ Aut(A)`,
    `H¹(G; F) = 0`: every 1-cochain `ω` is a gauge-removable 1-coboundary. -/
theorem tree_vanishing_invertible
    {V E : Type} {G : FinGraph V E} {A : Type} [AbGroup A]
    (L : InvLocalSystem G A) (Tr : SpanTree G)
    (htree : ∀ e : E, Tr.isTreeEdge e) (ω : E → A) :
    isCoboundary L.toLocal ω := by
  refine ⟨treeAff L Tr ω AbGroup.zero, ?_⟩
  funext e
  exact treeAff_on_treeEdge L Tr ω AbGroup.zero e (htree e)

/-- Fundamental-cycle linear monodromy `cycleLin e x = treeLinInv(tgt e) (T_e (treeLin x (src e)))`. -/
def cycleLin {V E : Type} {G : FinGraph V E} {A : Type} [AbGroup A]
    (L : InvLocalSystem G A) (Tr : SpanTree G) (e : E) (x : A) : A :=
  treeLinInv L Tr (G.tgt e) ((L.T e).toFun (treeLin L Tr x (G.src e)))

/-- Fundamental-cycle twisted holonomy of `ω` around edge `e`. -/
def cycleHol {V E : Type} {G : FinGraph V E} {A : Type} [AbGroup A]
    (L : InvLocalSystem G A) (Tr : SpanTree G) (ω : E → A) (e : E) : A :=
  AbGroup.sub
    (treeLinInv L Tr (G.tgt e) (AbGroup.add ((L.T e).toFun (treeAff L Tr ω AbGroup.zero (G.src e))) (ω e)))
    (treeLinInv L Tr (G.tgt e) (treeAff L Tr ω AbGroup.zero (G.tgt e)))

/-- **Theorem 8 (`fundamental_cycle_exact_iff_invertible`):**
    On any finite connected graph `G` with spanning tree `Tr` and invertible transitions `T e ∈ Aut(A)`:
    (a) Exact general criterion (allowing nontrivial monodromy `cycleLin e ≠ id`):
        `ω ∈ im(δ0) ↔ ∃ x : A, ∀ e, ¬Tr.isTreeEdge e → x - cycleLin e x = cycleHol ω e`.
    (b) Monodromy-free (globally flat) corollary (`∀ e ∉ Tr, cycleLin e = id`):
        `ω ∈ im(δ0) ↔ ∀ e, ¬Tr.isTreeEdge e → cycleHol ω e = 0`. -/
theorem fundamental_cycle_exact_iff_invertible
    {V E : Type} {G : FinGraph V E} {A : Type} [AbGroup A]
    (L : InvLocalSystem G A) (Tr : SpanTree G) (ω : E → A) :
    (isCoboundary L.toLocal ω ↔
      ∃ x : A, ∀ e : E, ¬Tr.isTreeEdge e →
        AbGroup.sub x (cycleLin L Tr e x) = cycleHol L Tr ω e)
    ∧ ((∀ e : E, ¬Tr.isTreeEdge e → ∀ x : A, cycleLin L Tr e x = x) →
       (isCoboundary L.toLocal ω ↔
         ∀ e : E, ¬Tr.isTreeEdge e → cycleHol L Tr ω e = AbGroup.zero)) := by
  have hmain : isCoboundary L.toLocal ω ↔
      ∃ x : A, ∀ e : E, ¬Tr.isTreeEdge e →
        AbGroup.sub x (cycleLin L Tr e x) = cycleHol L Tr ω e := by
    have hedge : ∀ x e,
        delta0 L.toLocal (treeAff L Tr ω x) e = ω e ↔
        AbGroup.sub x (cycleLin L Tr e x) = cycleHol L Tr ω e := by
      intro x e
      unfold delta0 InvLocalSystem.toLocal cycleLin cycleHol
      rw [AbGroup.sub_eq_iff_eq_add]
      rw [treeAff_split L Tr ω x (G.tgt e), treeAff_split L Tr ω x (G.src e), (L.T e).map_add]
      constructor
      · intro h
        have h1 := congrArg (treeLinInv L Tr (G.tgt e)) h
        rw [treeLinInv_add, treeLinInv_left_inv, AbGroup.add_assoc, treeLinInv_add] at h1
        apply AbGroup.sub_eq_iff_eq_add.mpr
        apply AbGroup.add_right_cancel (c := treeLinInv L Tr (G.tgt e) (treeAff L Tr ω AbGroup.zero (G.tgt e)))
        rw [AbGroup.add_assoc, AbGroup.sub_add_cancel]
        exact h1
      · intro h
        have h1 := AbGroup.sub_eq_iff_eq_add.mp h
        have h2 : treeLinInv L Tr (G.tgt e) (AbGroup.add (treeLin L Tr x (G.tgt e)) (treeAff L Tr ω AbGroup.zero (G.tgt e))) =
            treeLinInv L Tr (G.tgt e) (AbGroup.add ((L.T e).toFun (treeLin L Tr x (G.src e)))
              (AbGroup.add ((L.T e).toFun (treeAff L Tr ω AbGroup.zero (G.src e))) (ω e))) := by
          rw [treeLinInv_add, treeLinInv_left_inv, treeLinInv_add]
          calc AbGroup.add x (treeLinInv L Tr (G.tgt e) (treeAff L Tr ω AbGroup.zero (G.tgt e)))
              = AbGroup.add
                  (AbGroup.add (treeLinInv L Tr (G.tgt e) ((L.T e).toFun (treeLin L Tr x (G.src e))))
                    (AbGroup.sub (treeLinInv L Tr (G.tgt e) (AbGroup.add ((L.T e).toFun (treeAff L Tr ω AbGroup.zero (G.src e))) (ω e)))
                      (treeLinInv L Tr (G.tgt e) (treeAff L Tr ω AbGroup.zero (G.tgt e)))))
                  (treeLinInv L Tr (G.tgt e) (treeAff L Tr ω AbGroup.zero (G.tgt e))) := by rw [← h1]
            _ = AbGroup.add (treeLinInv L Tr (G.tgt e) ((L.T e).toFun (treeLin L Tr x (G.src e))))
                  (treeLinInv L Tr (G.tgt e) (AbGroup.add ((L.T e).toFun (treeAff L Tr ω AbGroup.zero (G.src e))) (ω e))) := by
                rw [AbGroup.add_assoc, AbGroup.sub_add_cancel]
        have h3 := congrArg (fun z => treeLin L Tr z (G.tgt e)) h2
        rw [treeLinInv_right_inv, treeLinInv_right_inv, ← AbGroup.add_assoc] at h3
        exact h3
    constructor
    · rintro ⟨s, hs⟩
      refine ⟨s Tr.root, ?_⟩
      intro e _
      have hs_eq : s = treeAff L Tr ω (s Tr.root) := by
        funext v; exact solution_eq_treeAff L Tr ω s hs v
      rw [hs_eq] at hs
      exact (hedge (s Tr.root) e).mp (congrFun hs e)
    · rintro ⟨x, hx⟩
      refine ⟨treeAff L Tr ω x, ?_⟩
      funext e
      by_cases ht : Tr.isTreeEdge e
      · exact treeAff_on_treeEdge L Tr ω x e ht
      · exact (hedge x e).mpr (hx e ht)
  refine ⟨hmain, ?_⟩
  intro hmono
  rw [hmain]
  constructor
  · rintro ⟨x, hx⟩ e hnt
    have := hx e hnt
    rw [hmono e hnt x, AbGroup.sub_self] at this
    exact this.symm
  · intro h0
    refine ⟨AbGroup.zero, ?_⟩
    intro e hnt
    rw [hmono e hnt AbGroup.zero, AbGroup.sub_self, h0 e hnt]

/-! ## Section 6: T9, T10, T11 — Centipede Quad Prism `P_{R+1} × C_4` Exact Theory -/

/-- Edge type of the Centipede Quad Prism `P_{R+1} × C_4`. -/
inductive PrismEdge (R : Nat) where
  | quad  (r : Fin (R + 1)) (k : Fin 4) : PrismEdge R
  | visit (r : Fin R)       (i : Fin 4) : PrismEdge R
deriving DecidableEq

def quadSrc : Fin 4 → Fin 4
  | ⟨0, _⟩ => ⟨0, by decide⟩
  | ⟨1, _⟩ => ⟨1, by decide⟩
  | ⟨2, _⟩ => ⟨3, by decide⟩
  | ⟨3, _⟩ => ⟨0, by decide⟩

def quadTgt : Fin 4 → Fin 4
  | ⟨0, _⟩ => ⟨1, by decide⟩
  | ⟨1, _⟩ => ⟨2, by decide⟩
  | ⟨2, _⟩ => ⟨2, by decide⟩
  | ⟨3, _⟩ => ⟨3, by decide⟩

def prismGraph (R : Nat) : FinGraph (Fin (R + 1) × Fin 4) (PrismEdge R) where
  src
    | .quad r k  => (r, quadSrc k)
    | .visit r i => (r.castSucc, i)
  tgt
    | .quad r k  => (r, quadTgt k)
    | .visit r i => (r.succ, i)

/-- Within-visit quad square `Q_r` at visit `r : Fin (R + 1)`. -/
def prismQuadSq (R : Nat) (r : Fin (R + 1)) : Square (prismGraph R) where
  v0 := (r, ⟨0, by decide⟩)
  v1 := (r, ⟨1, by decide⟩)
  v2 := (r, ⟨2, by decide⟩)
  v3 := (r, ⟨3, by decide⟩)
  e1 := .quad r ⟨0, by decide⟩
  e2 := .quad r ⟨1, by decide⟩
  e3 := .quad r ⟨2, by decide⟩
  e4 := .quad r ⟨3, by decide⟩
  he1_src := rfl; he1_tgt := rfl
  he2_src := rfl; he2_tgt := rfl
  he3_src := rfl; he3_tgt := rfl
  he4_src := rfl; he4_tgt := rfl

/-- Side-wall square `W_{r,k}` connecting quad edge `k` at visit `r` to visit `r+1`. -/
def prismWallSq (R : Nat) (r : Fin R) (k : Fin 4) : Square (prismGraph R) where
  v0 := (r.castSucc, quadSrc k)
  v1 := (r.castSucc, quadTgt k)
  v2 := (r.succ, quadTgt k)
  v3 := (r.succ, quadSrc k)
  e1 := .quad r.castSucc k
  e2 := .visit r (quadTgt k)
  e3 := .quad r.succ k
  e4 := .visit r (quadSrc k)
  he1_src := rfl; he1_tgt := rfl
  he2_src := rfl; he2_tgt := rfl
  he3_src := rfl; he3_tgt := rfl
  he4_src := rfl; he4_tgt := rfl

def prismQuadHol {R : Nat} {A : Type} [AbGroup A]
    (L : LocalSystem (prismGraph R) A) (r : Fin (R + 1)) (ω : PrismEdge R → A) : A :=
  delta1Sq L (prismQuadSq R r) ω

def prismWallCurv {R : Nat} {A : Type} [AbGroup A]
    (L : LocalSystem (prismGraph R) A) (r : Fin R) (k : Fin 4) (ω : PrismEdge R → A) : A :=
  delta1Sq L (prismWallSq R r k) ω

/-- Pure abelian-group cancellation helper for Theorem 9 (Discrete Bianchi Identity). -/
theorem bianchi_abelian_cancel {A : Type} [AbGroup A]
    (x_e2 x_e1 x_e3 x_e4 x_e2' x_e1' x_e3' x_e4' x_v2 x_v1 x_v3 x_v0 : A) :
    AbGroup.sub
      (AbGroup.sub (AbGroup.add x_e2 x_e1) (AbGroup.add x_e3 x_e4))
      (AbGroup.sub (AbGroup.add x_e2' x_e1') (AbGroup.add x_e3' x_e4'))
    =
    AbGroup.sub
      (AbGroup.add
        (AbGroup.sub (AbGroup.add x_v1 x_e1) (AbGroup.add x_e1' x_v0))
        (AbGroup.sub (AbGroup.add x_v2 x_e2) (AbGroup.add x_e2' x_v1)))
      (AbGroup.add
        (AbGroup.sub (AbGroup.add x_v2 x_e3) (AbGroup.add x_e3' x_v3))
        (AbGroup.sub (AbGroup.add x_v3 x_e4) (AbGroup.add x_e4' x_v0))) := by
  have hTop : AbGroup.add
      (AbGroup.sub (AbGroup.add x_v1 x_e1) (AbGroup.add x_e1' x_v0))
      (AbGroup.sub (AbGroup.add x_v2 x_e2) (AbGroup.add x_e2' x_v1))
      = AbGroup.sub (AbGroup.add x_v2 (AbGroup.add x_e2 x_e1))
                    (AbGroup.add (AbGroup.add x_e2' x_e1') x_v0) := by
    unfold AbGroup.sub
    rw [AbGroup.neg_add_rev x_e1' x_v0, AbGroup.neg_add_rev x_e2' x_v1,
        AbGroup.neg_add_rev (AbGroup.add x_e2' x_e1') x_v0, AbGroup.neg_add_rev x_e2' x_e1']
    calc AbGroup.add (AbGroup.add (AbGroup.add x_v1 x_e1) (AbGroup.add (AbGroup.neg x_e1') (AbGroup.neg x_v0)))
                     (AbGroup.add (AbGroup.add x_v2 x_e2) (AbGroup.add (AbGroup.neg x_e2') (AbGroup.neg x_v1)))
        = AbGroup.add (AbGroup.add (AbGroup.add x_v1 x_e1) (AbGroup.add x_v2 x_e2))
                      (AbGroup.add (AbGroup.add (AbGroup.neg x_e1') (AbGroup.neg x_v0))
                                   (AbGroup.add (AbGroup.neg x_e2') (AbGroup.neg x_v1))) :=
          AbGroup.add_four_swap _ _ _ _
      _ = AbGroup.add (AbGroup.add x_v1 (AbGroup.add x_v2 (AbGroup.add x_e2 x_e1)))
                      (AbGroup.add (AbGroup.neg x_v1)
                        (AbGroup.add (AbGroup.add (AbGroup.neg x_e2') (AbGroup.neg x_e1')) (AbGroup.neg x_v0))) := by
          congr 1
          · rw [AbGroup.add_assoc x_v1 x_e1, AbGroup.add_comm x_e1 (AbGroup.add x_v2 x_e2),
                AbGroup.add_assoc x_v2 x_e2 x_e1]
          · rw [AbGroup.add_four_swap (AbGroup.neg x_e1') (AbGroup.neg x_v0),
                AbGroup.add_comm (AbGroup.neg x_e1') (AbGroup.neg x_e2'),
                AbGroup.add_comm (AbGroup.neg x_v0) (AbGroup.neg x_v1),
                AbGroup.add_comm (AbGroup.add (AbGroup.neg x_e2') (AbGroup.neg x_e1')),
                AbGroup.add_assoc (AbGroup.neg x_v1),
                AbGroup.add_comm (AbGroup.neg x_v0) (AbGroup.add (AbGroup.neg x_e2') (AbGroup.neg x_e1'))]
      _ = AbGroup.add (AbGroup.add x_v2 (AbGroup.add x_e2 x_e1))
                      (AbGroup.add (AbGroup.add (AbGroup.neg x_e2') (AbGroup.neg x_e1')) (AbGroup.neg x_v0)) := by
          rw [AbGroup.add_four_swap x_v1, AbGroup.add_neg, AbGroup.zero_add]
  have hBot : AbGroup.add
      (AbGroup.sub (AbGroup.add x_v2 x_e3) (AbGroup.add x_e3' x_v3))
      (AbGroup.sub (AbGroup.add x_v3 x_e4) (AbGroup.add x_e4' x_v0))
      = AbGroup.sub (AbGroup.add x_v2 (AbGroup.add x_e3 x_e4))
                    (AbGroup.add (AbGroup.add x_e3' x_e4') x_v0) := by
    rw [AbGroup.add_comm]
    unfold AbGroup.sub
    rw [AbGroup.neg_add_rev x_e4' x_v0, AbGroup.neg_add_rev x_e3' x_v3,
        AbGroup.neg_add_rev (AbGroup.add x_e3' x_e4') x_v0, AbGroup.neg_add_rev x_e3' x_e4']
    calc AbGroup.add (AbGroup.add (AbGroup.add x_v3 x_e4) (AbGroup.add (AbGroup.neg x_e4') (AbGroup.neg x_v0)))
                     (AbGroup.add (AbGroup.add x_v2 x_e3) (AbGroup.add (AbGroup.neg x_e3') (AbGroup.neg x_v3)))
        = AbGroup.add (AbGroup.add (AbGroup.add x_v3 x_e4) (AbGroup.add x_v2 x_e3))
                      (AbGroup.add (AbGroup.add (AbGroup.neg x_e4') (AbGroup.neg x_v0))
                                   (AbGroup.add (AbGroup.neg x_e3') (AbGroup.neg x_v3))) :=
          AbGroup.add_four_swap _ _ _ _
      _ = AbGroup.add (AbGroup.add x_v3 (AbGroup.add x_v2 (AbGroup.add x_e3 x_e4)))
                      (AbGroup.add (AbGroup.neg x_v3)
                        (AbGroup.add (AbGroup.add (AbGroup.neg x_e3') (AbGroup.neg x_e4')) (AbGroup.neg x_v0))) := by
          congr 1
          · rw [AbGroup.add_assoc x_v3 x_e4, AbGroup.add_comm x_e4 (AbGroup.add x_v2 x_e3),
                AbGroup.add_assoc x_v2 x_e3 x_e4]
          · rw [AbGroup.add_four_swap (AbGroup.neg x_e4') (AbGroup.neg x_v0),
                AbGroup.add_comm (AbGroup.neg x_e4') (AbGroup.neg x_e3'),
                AbGroup.add_comm (AbGroup.neg x_v0) (AbGroup.neg x_v3),
                AbGroup.add_comm (AbGroup.add (AbGroup.neg x_e3') (AbGroup.neg x_e4')),
                AbGroup.add_assoc (AbGroup.neg x_v3),
                AbGroup.add_comm (AbGroup.neg x_v0) (AbGroup.add (AbGroup.neg x_e3') (AbGroup.neg x_e4'))]
      _ = AbGroup.add (AbGroup.add x_v2 (AbGroup.add x_e3 x_e4))
                      (AbGroup.add (AbGroup.add (AbGroup.neg x_e3') (AbGroup.neg x_e4')) (AbGroup.neg x_v0)) := by
          rw [AbGroup.add_four_swap x_v3, AbGroup.add_neg, AbGroup.zero_add]
  rw [hTop, hBot]
  have hL : AbGroup.sub (AbGroup.sub (AbGroup.add x_v2 (AbGroup.add x_e2 x_e1)) (AbGroup.add (AbGroup.add x_e2' x_e1') x_v0))
                        (AbGroup.sub (AbGroup.add x_v2 (AbGroup.add x_e3 x_e4)) (AbGroup.add (AbGroup.add x_e3' x_e4') x_v0)) =
            AbGroup.add (AbGroup.sub (AbGroup.add x_e2 x_e1) (AbGroup.add x_e3 x_e4))
                        (AbGroup.sub (AbGroup.add x_e3' x_e4') (AbGroup.add x_e2' x_e1')) := by
    rw [AbGroup.sub_sub_sub]
    congr 1
    · unfold AbGroup.sub
      rw [AbGroup.neg_add_rev x_v2, AbGroup.add_four_swap x_v2, AbGroup.add_neg, AbGroup.zero_add]
    · unfold AbGroup.sub
      rw [AbGroup.add_comm (AbGroup.add x_e3' x_e4') x_v0,
          AbGroup.add_comm (AbGroup.add x_e2' x_e1') x_v0,
          AbGroup.neg_add_rev x_v0, AbGroup.add_four_swap x_v0, AbGroup.add_neg, AbGroup.zero_add]
  rw [hL, AbGroup.sub_sub_sub]
  unfold AbGroup.sub
  rw [AbGroup.add_four_swap, AbGroup.add_comm (AbGroup.neg (AbGroup.add x_e2' x_e1')) (AbGroup.neg (AbGroup.add x_e3 x_e4)),
      AbGroup.add_four_swap]

/-- **Theorem 9 (`centipede_prism_bianchi_identity`):**
    Discrete Bianchi / Stokes identity on slice `r` of the Centipede quad prism `P_{R+1} × C_4`
    (NO invertibility required!): if `W_{r,1}`, `W_{r,2}`, and `Q_{r+1}` are flat, then
      `T_{v2}(hol Q_r) - hol Q_{r+1} = T_{e'2}(W_{r,0}) + W_{r,1} - W_{r,2} - T_{e'3}(W_{r,3})`. -/
theorem centipede_prism_bianchi_identity
    {R : Nat} {A : Type} [AbGroup A]
    (L : LocalSystem (prismGraph R) A) (r : Fin R)
    (hW1 : isFlatSq L (prismWallSq R r ⟨1, by decide⟩))
    (hW2 : isFlatSq L (prismWallSq R r ⟨2, by decide⟩))
    (hQr1 : isFlatSq L (prismQuadSq R r.succ))
    (ω : PrismEdge R → A) :
    AbGroup.sub
      ((L.T (.visit r ⟨2, by decide⟩)).toFun (prismQuadHol L r.castSucc ω))
      (prismQuadHol L r.succ ω)
    =
    AbGroup.sub
      (AbGroup.add
        ((L.T (.quad r.succ ⟨1, by decide⟩)).toFun (prismWallCurv L r ⟨0, by decide⟩ ω))
        (prismWallCurv L r ⟨1, by decide⟩ ω))
      (AbGroup.add
        (prismWallCurv L r ⟨2, by decide⟩ ω)
        ((L.T (.quad r.succ ⟨2, by decide⟩)).toFun (prismWallCurv L r ⟨3, by decide⟩ ω))) := by
  unfold prismQuadHol prismWallCurv delta1Sq prismQuadSq prismWallSq
  dsimp only [quadSrc, quadTgt]
  rw [(L.T (.visit r ⟨2, by decide⟩)).map_sub,
      (L.T (.visit r ⟨2, by decide⟩)).map_add,
      (L.T (.visit r ⟨2, by decide⟩)).map_add,
      (L.T (.quad r.succ ⟨1, by decide⟩)).map_sub,
      (L.T (.quad r.succ ⟨1, by decide⟩)).map_add,
      (L.T (.quad r.succ ⟨1, by decide⟩)).map_add,
      (L.T (.quad r.succ ⟨2, by decide⟩)).map_sub,
      (L.T (.quad r.succ ⟨2, by decide⟩)).map_add,
      (L.T (.quad r.succ ⟨2, by decide⟩)).map_add]
  have hf1 := hW1 (ω (.quad r.castSucc ⟨0, by decide⟩))
  have hf2 := hW2 (ω (.quad r.castSucc ⟨3, by decide⟩))
  have hfq := hQr1 (ω (.visit r ⟨0, by decide⟩))
  dsimp only [prismWallSq, prismQuadSq, quadSrc, quadTgt] at hf1 hf2 hfq
  rw [hf1, hf2, hfq]
  exact bianchi_abelian_cancel _ _ _ _ _ _ _ _ _ _ _ _

/-- Compose the visit transport `T(visit r, play 2)` from visit `0` to visit `k ≤ R`. -/
def composeVisitT2 {R : Nat} {A : Type} [AbGroup A]
    (L : LocalSystem (prismGraph R) A) : (k : Nat) → (hk : k ≤ R) → A → A
  | 0, _, a => a
  | k + 1, hk, a =>
    (L.T (.visit ⟨k, hk⟩ ⟨2, by decide⟩)).toFun (composeVisitT2 L k (Nat.le_of_succ_le hk) a)

/-- **Theorem 10 (`quad_holonomy_conservation`):**
    On a flat-walled Centipede prism `P_{R+1} × C_4`:
    (1) If all side walls have zero curvature, `hol(Q_R) = composeVisitT2 R (hol Q_0)`.
    (2) `RESOLVE` Curvature Corollary: if `composeVisitT2 R` is injective, `hol(Q_0) ≠ 0`,
        and `hol(Q_R) = 0`, then at least one side wall MUST have nonzero curvature! -/
theorem quad_holonomy_conservation
    {R : Nat} {A : Type} [AbGroup A]
    (L : LocalSystem (prismGraph R) A)
    (hWallsFlat : ∀ (r : Fin R) (k : Fin 4), isFlatSq L (prismWallSq R r k))
    (hQuadsFlat : ∀ (r : Fin (R + 1)), isFlatSq L (prismQuadSq R r))
    (ω : PrismEdge R → A) :
    ((∀ (r : Fin R) (k : Fin 4), prismWallCurv L r k ω = AbGroup.zero) →
      prismQuadHol L ⟨R, Nat.lt_succ_self R⟩ ω =
        composeVisitT2 L R (Nat.le_refl R) (prismQuadHol L ⟨0, Nat.zero_lt_succ R⟩ ω))
    ∧ ((∀ x y, composeVisitT2 L R (Nat.le_refl R) x = composeVisitT2 L R (Nat.le_refl R) y → x = y) →
       prismQuadHol L ⟨0, Nat.zero_lt_succ R⟩ ω ≠ AbGroup.zero →
       prismQuadHol L ⟨R, Nat.lt_succ_self R⟩ ω = AbGroup.zero →
       ¬ (∀ (r : Fin R) (k : Fin 4), prismWallCurv L r k ω = AbGroup.zero)) := by
  have hcons : (∀ (r : Fin R) (k : Fin 4), prismWallCurv L r k ω = AbGroup.zero) →
      ∀ (k : Nat) (hk : k ≤ R),
        prismQuadHol L ⟨k, Nat.lt_succ_of_le hk⟩ ω =
          composeVisitT2 L k hk (prismQuadHol L ⟨0, Nat.zero_lt_succ R⟩ ω) := by
    intro hzero k
    induction k with
    | zero => intro _; rfl
    | succ k ih =>
      intro hk
      have hbi := centipede_prism_bianchi_identity L ⟨k, hk⟩
        (hWallsFlat ⟨k, hk⟩ ⟨1, by decide⟩)
        (hWallsFlat ⟨k, hk⟩ ⟨2, by decide⟩)
        (hQuadsFlat ⟨k + 1, Nat.succ_lt_succ hk⟩) ω
      rw [hzero ⟨k, hk⟩ ⟨0, by decide⟩, hzero ⟨k, hk⟩ ⟨1, by decide⟩,
          hzero ⟨k, hk⟩ ⟨2, by decide⟩, hzero ⟨k, hk⟩ ⟨3, by decide⟩,
          (L.T _).map_zero, (L.T _).map_zero, AbGroup.add_zero,
          AbGroup.sub_self] at hbi
      have hstep := AbGroup.sub_eq_zero_iff.mp hbi
      have hcast : (⟨k, hk⟩ : Fin R).castSucc = ⟨k, Nat.lt_succ_of_le (Nat.le_of_succ_le hk)⟩ := rfl
      have hsucc : (⟨k, hk⟩ : Fin R).succ = ⟨k + 1, Nat.lt_succ_of_le hk⟩ := rfl
      rw [hcast, hsucc] at hstep
      unfold composeVisitT2
      rw [← ih (Nat.le_of_succ_le hk), hstep]
  refine ⟨fun hz => hcons hz R (Nat.le_refl R), ?_⟩
  intro hinj hne0 hzeroR hall
  have heq := hcons hall R (Nat.le_refl R)
  rw [hzeroR] at heq
  have hmap0 : composeVisitT2 L R (Nat.le_refl R) AbGroup.zero = AbGroup.zero := by
    have aux : ∀ (k : Nat) (hk : k ≤ R), composeVisitT2 L k hk AbGroup.zero = AbGroup.zero := by
      intro k
      induction k with
      | zero => intro _; rfl
      | succ k ih =>
        intro hk
        unfold composeVisitT2
        rw [ih (Nat.le_of_succ_le hk), (L.T _).map_zero]
    exact aux R (Nat.le_refl R)
  rw [← hmap0] at heq
  exact hne0 (hinj _ _ heq.symm)

/-- Forward-recursive DAG section on `prismGraph R` starting from `0` at `(0, 0)` (no inverses needed!). -/
def prismBuild {R : Nat} {A : Type} [AbGroup A]
    (L : LocalSystem (prismGraph R) A) (ω : PrismEdge R → A) :
    (k : Nat) → (hk : k < R + 1) → Fin 4 → A
  | 0, hk, ⟨0, _⟩ => AbGroup.zero
  | 0, hk, ⟨1, _⟩ => ω (.quad ⟨0, hk⟩ ⟨0, by decide⟩)
  | 0, hk, ⟨3, _⟩ => ω (.quad ⟨0, hk⟩ ⟨3, by decide⟩)
  | 0, hk, ⟨2, _⟩ =>
      AbGroup.add
        ((L.T (.quad ⟨0, hk⟩ ⟨1, by decide⟩)).toFun (ω (.quad ⟨0, hk⟩ ⟨0, by decide⟩)))
        (ω (.quad ⟨0, hk⟩ ⟨1, by decide⟩))
  | k + 1, hk, i =>
      AbGroup.add
        ((L.T (.visit ⟨k, Nat.lt_of_succ_lt_succ hk⟩ i)).toFun
          (prismBuild L ω k (Nat.lt_trans (Nat.lt_succ_self k) hk) i))
        (ω (.visit ⟨k, Nat.lt_of_succ_lt_succ hk⟩ i))

/-- **Theorem 11 (`prism_exact_iff_base_and_walls`):**
    On a Centipede quad prism `P_{R+1} × C_4` whose base quad `Q_0` and all `4R` side walls
    `W_{r,k}` are flat (NO invertibility required!):
      `ω ∈ im(δ0) ↔ hol(Q_0)(ω) = 0 ∧ ∀ r k, (δ1 ω)(W_{r,k}) = 0`. -/
theorem prism_exact_iff_base_and_walls
    {R : Nat} {A : Type} [AbGroup A]
    (L : LocalSystem (prismGraph R) A)
    (hQ0Flat : isFlatSq L (prismQuadSq R ⟨0, Nat.zero_lt_succ R⟩))
    (hWallsFlat : ∀ (r : Fin R) (k : Fin 4), isFlatSq L (prismWallSq R r k))
    (ω : PrismEdge R → A) :
    isCoboundary L ω ↔
      prismQuadHol L ⟨0, Nat.zero_lt_succ R⟩ ω = AbGroup.zero
      ∧ ∀ (r : Fin R) (k : Fin 4), prismWallCurv L r k ω = AbGroup.zero := by
  constructor
  · rintro ⟨s, hs⟩
    subst hs
    constructor
    · unfold prismQuadHol
      rw [delta1Sq_delta0_eq, hQ0Flat _, AbGroup.sub_self]
    · intro r k
      unfold prismWallCurv
      rw [delta1Sq_delta0_eq, hWallsFlat r k _, AbGroup.sub_self]
  · rintro ⟨hQ0, hW⟩
    let s : Fin (R + 1) × Fin 4 → A := fun p => prismBuild L ω p.1.val p.1.isLt p.2
    have hquad_ok : ∀ (k : Nat) (hk : k < R + 1) (j : Fin 4),
        delta0 L s (.quad ⟨k, hk⟩ j) = ω (.quad ⟨k, hk⟩ j) := by
      intro k
      induction k with
      | zero =>
        intro hk j
        match j with
        | ⟨0, _⟩ =>
          unfold delta0 s prismGraph quadSrc quadTgt prismBuild
          rw [(L.T _).map_zero, AbGroup.sub_zero]
        | ⟨1, _⟩ =>
          unfold delta0 s prismGraph quadSrc quadTgt prismBuild
          rw [AbGroup.add_comm, AbGroup.add_sub_cancel]
        | ⟨3, _⟩ =>
          unfold delta0 s prismGraph quadSrc quadTgt prismBuild
          rw [(L.T _).map_zero, AbGroup.sub_zero]
        | ⟨2, _⟩ =>
          unfold delta0 s prismGraph quadSrc quadTgt prismBuild
          unfold prismQuadHol delta1Sq prismQuadSq at hQ0
          have hq := AbGroup.sub_eq_zero_iff.mp hQ0
          have hq2 : AbGroup.add ((L.T (.quad ⟨0, hk⟩ ⟨1, by decide⟩)).toFun (ω (.quad ⟨0, hk⟩ ⟨0, by decide⟩)))
                       (ω (.quad ⟨0, hk⟩ ⟨1, by decide⟩)) =
                     AbGroup.add ((L.T (.quad ⟨0, hk⟩ ⟨2, by decide⟩)).toFun (ω (.quad ⟨0, hk⟩ ⟨3, by decide⟩)))
                       (ω (.quad ⟨0, hk⟩ ⟨2, by decide⟩)) := by
            rw [AbGroup.add_comm, hq, AbGroup.add_comm]
          rw [hq2, AbGroup.add_comm, AbGroup.add_sub_cancel]
      | succ k ih =>
        intro hk j
        have hlt : k < R := Nat.lt_of_succ_lt_succ hk
        have hprev := ih (Nat.lt_trans (Nat.lt_succ_self k) hk) j
        have hprev_eq : s (⟨k, Nat.lt_trans (Nat.lt_succ_self k) hk⟩, quadTgt j) =
            AbGroup.add ((L.T (.quad ⟨k, Nat.lt_trans (Nat.lt_succ_self k) hk⟩ j)).toFun
                          (s (⟨k, Nat.lt_trans (Nat.lt_succ_self k) hk⟩, quadSrc j)))
                        (ω (.quad ⟨k, Nat.lt_trans (Nat.lt_succ_self k) hk⟩ j)) :=
          AbGroup.sub_eq_iff_eq_add.mp hprev
        have hw := hW ⟨k, hlt⟩ j
        unfold prismWallCurv delta1Sq prismWallSq at hw
        dsimp only at hw
        have hw_eq := AbGroup.sub_eq_zero_iff.mp hw
        have hfl := hWallsFlat ⟨k, hlt⟩ j (s (⟨k, Nat.lt_trans (Nat.lt_succ_self k) hk⟩, quadSrc j))
        dsimp only [prismWallSq] at hfl
        have hcast_eq : (⟨k, hlt⟩ : Fin R).castSucc = ⟨k, Nat.lt_trans (Nat.lt_succ_self k) hk⟩ := rfl
        have hsucc_eq : (⟨k, hlt⟩ : Fin R).succ = ⟨k + 1, hk⟩ := rfl
        rw [hcast_eq, hsucc_eq] at hw_eq hfl
        unfold delta0 prismGraph
        dsimp only
        have hs_tgt : s (⟨k + 1, hk⟩, quadTgt j) =
            AbGroup.add ((L.T (.visit ⟨k, hlt⟩ (quadTgt j))).toFun
                          (s (⟨k, Nat.lt_trans (Nat.lt_succ_self k) hk⟩, quadTgt j)))
                        (ω (.visit ⟨k, hlt⟩ (quadTgt j))) := rfl
        have hs_src : s (⟨k + 1, hk⟩, quadSrc j) =
            AbGroup.add ((L.T (.visit ⟨k, hlt⟩ (quadSrc j))).toFun
                          (s (⟨k, Nat.lt_trans (Nat.lt_succ_self k) hk⟩, quadSrc j)))
                        (ω (.visit ⟨k, hlt⟩ (quadSrc j))) := rfl
        rw [hs_tgt, hs_src, hprev_eq, (L.T _).map_add, (L.T _).map_add, hfl]
        have hw_eq' : AbGroup.add
              ((L.T (.visit ⟨k, hlt⟩ (quadTgt j))).toFun (ω (.quad ⟨k, Nat.lt_trans (Nat.lt_succ_self k) hk⟩ j)))
              (ω (.visit ⟨k, hlt⟩ (quadTgt j))) =
            AbGroup.add
              ((L.T (.quad ⟨k + 1, hk⟩ j)).toFun (ω (.visit ⟨k, hlt⟩ (quadSrc j))))
              (ω (.quad ⟨k + 1, hk⟩ j)) := by
          rw [AbGroup.add_comm, hw_eq, AbGroup.add_comm]
        rw [AbGroup.add_assoc, hw_eq', ← AbGroup.add_assoc, AbGroup.add_comm _ (ω (.quad ⟨k + 1, hk⟩ j)),
            AbGroup.add_sub_cancel]
    refine ⟨s, ?_⟩
    funext e
    cases e with
    | quad r j => exact hquad_ok r.val r.isLt j
    | visit r i =>
      rcases r with ⟨rv, hrv⟩
      change AbGroup.sub
        (AbGroup.add ((L.T (.visit ⟨rv, hrv⟩ i)).toFun (prismBuild L ω rv (Nat.lt_trans hrv (Nat.lt_succ_self R)) i))
                     (ω (.visit ⟨rv, hrv⟩ i)))
        ((L.T (.visit ⟨rv, hrv⟩ i)).toFun (prismBuild L ω rv (Nat.lt_trans hrv (Nat.lt_succ_self R)) i)) =
        ω (.visit ⟨rv, hrv⟩ i)
      rw [AbGroup.add_comm, AbGroup.add_sub_cancel]

/-! ## Section 7: T12 — Anchored Uniqueness & Latent-to-Semantic Observability -/

/-- **Theorem 12 (`anchored_uniqueness_and_observability`):**
    (a) Anchored section uniqueness holds iff `ker(δ0) ∩ ker(res_Anc) = {0}`.
    (b) Combining (a) with zero target-relevant dark fiber (`π v h1 = π v h2 → q v h1 = q v h2`
        on reachable states `Reach v`) yields unique recovery of the true semantic trajectory `q(h)`. -/
theorem anchored_uniqueness_and_observability
    {V E : Type} {G : FinGraph V E} {A : Type} [AbGroup A]
    (L : LocalSystem G A) (Anc : V → Prop) :
    ((∀ s1 s2 : V → A, delta0 L s1 = delta0 L s2 →
        (∀ v, Anc v → s1 v = s2 v) → s1 = s2)
      ↔ (∀ d : V → A, delta0 L d = (fun _ => AbGroup.zero) →
          (∀ v, Anc v → d v = AbGroup.zero) → d = (fun _ => AbGroup.zero)))
    ∧ (∀ (H : V → Type) (Reach : ∀ v, H v → Prop)
         (π q : ∀ v, H v → A),
         (∀ d : V → A, delta0 L d = (fun _ => AbGroup.zero) →
           (∀ v, Anc v → d v = AbGroup.zero) → d = (fun _ => AbGroup.zero)) →
         (∀ v h1 h2, Reach v h1 → Reach v h2 → π v h1 = π v h2 → q v h1 = q v h2) →
         ∀ (h1 h2 : ∀ v, H v),
           (∀ v, Reach v (h1 v)) → (∀ v, Reach v (h2 v)) →
           delta0 L (fun v => π v (h1 v)) = delta0 L (fun v => π v (h2 v)) →
           (∀ v, Anc v → π v (h1 v) = π v (h2 v)) →
           (fun v => q v (h1 v)) = (fun v => q v (h2 v))) := by
  have hiff : (∀ s1 s2 : V → A, delta0 L s1 = delta0 L s2 →
        (∀ v, Anc v → s1 v = s2 v) → s1 = s2)
      ↔ (∀ d : V → A, delta0 L d = (fun _ => AbGroup.zero) →
          (∀ v, Anc v → d v = AbGroup.zero) → d = (fun _ => AbGroup.zero)) := by
    constructor
    · intro huniq d hd hanc
      apply huniq d (fun _ => AbGroup.zero)
      · rw [hd]
        funext e
        unfold delta0
        rw [(L.T e).map_zero, AbGroup.sub_self]
      · exact hanc
    · intro hker s1 s2 hs hanc
      have hdiff0 : delta0 L (cochainSub s1 s2) = fun _ => AbGroup.zero := by
        funext e
        have he := congrFun hs e
        have hsub0 : AbGroup.sub (delta0 L s1 e) (delta0 L s2 e) = AbGroup.zero :=
          AbGroup.sub_eq_zero_iff.mpr he
        unfold delta0 at hsub0
        unfold delta0 cochainSub
        rw [(L.T e).map_sub]
        have hrearr :
            AbGroup.sub (AbGroup.sub (s1 (G.tgt e)) (s2 (G.tgt e)))
                        (AbGroup.sub ((L.T e).toFun (s1 (G.src e))) ((L.T e).toFun (s2 (G.src e)))) =
            AbGroup.sub (AbGroup.sub (s1 (G.tgt e)) ((L.T e).toFun (s1 (G.src e))))
                        (AbGroup.sub (s2 (G.tgt e)) ((L.T e).toFun (s2 (G.src e)))) := by
          rw [AbGroup.sub_sub_sub, AbGroup.sub_sub_sub]
          unfold AbGroup.sub
          rw [AbGroup.add_four_swap, AbGroup.add_comm (AbGroup.neg ((L.T e).toFun (s1 (G.src e)))) (AbGroup.neg (s2 (G.tgt e))),
              AbGroup.add_four_swap]
        rw [hrearr]
        exact hsub0
      have hanc0 : ∀ v, Anc v → cochainSub s1 s2 v = AbGroup.zero := fun v hv =>
        AbGroup.sub_eq_zero_iff.mpr (hanc v hv)
      have hz := hker (cochainSub s1 s2) hdiff0 hanc0
      funext v
      exact AbGroup.sub_eq_zero_iff.mp (congrFun hz v)
  refine ⟨hiff, ?_⟩
  intro H Reach π q hker hdark h1 h2 hr1 hr2 hδ hanc
  have hπeq : (fun v => π v (h1 v)) = (fun v => π v (h2 v)) :=
    hiff.mpr hker (fun v => π v (h1 v)) (fun v => π v (h2 v)) hδ hanc
  funext v
  exact hdark v (h1 v) (h2 v) (hr1 v) (hr2 v) (congrFun hπeq v)

/-- Connected invertible-transport corollary: any nonempty anchor set kills `ker(δ0) ∩ ker(res_Anc)`. -/
theorem anchored_kernel_trivial_connected_inv
    {V E : Type} {G : FinGraph V E} {A : Type} [AbGroup A]
    (L : InvLocalSystem G A) (Tr : SpanTree G) (Anc : V → Prop)
    (v0 : V) (hv0 : Anc v0) :
    ∀ d : V → A, delta0 L.toLocal d = (fun _ => AbGroup.zero) →
      (∀ v, Anc v → d v = AbGroup.zero) → d = (fun _ => AbGroup.zero) := by
  intro d hd hanc
  have htree : ∀ v, d v = treeLin L Tr (d Tr.root) v := fun v =>
    solution_eq_treeAff L Tr (fun _ => AbGroup.zero) d hd v
  have hv0_eq : treeLin L Tr (d Tr.root) v0 = AbGroup.zero := by
    rw [← htree v0, hanc v0 hv0]
  have hroot0 : d Tr.root = AbGroup.zero := by
    have h1 := congrArg (treeLinInv L Tr v0) hv0_eq
    rw [treeLinInv_left_inv] at h1
    have hinv0 : treeLinInv L Tr v0 AbGroup.zero = AbGroup.zero := by
      apply AbGroup.add_left_cancel (a := treeLinInv L Tr v0 AbGroup.zero)
      rw [← treeLinInv_add, AbGroup.add_zero, AbGroup.add_zero]
    rw [hinv0] at h1
    exact h1
  funext v
  rw [htree v, hroot0]
  have hlin0 : ∀ w, treeLin L Tr AbGroup.zero w = AbGroup.zero := by
    intro w
    have h2 : treeLin L Tr (treeLinInv L Tr w AbGroup.zero) w = AbGroup.zero :=
      treeLinInv_right_inv L Tr w AbGroup.zero
    have hinv0 : treeLinInv L Tr w AbGroup.zero = AbGroup.zero := by
      apply AbGroup.add_left_cancel (a := treeLinInv L Tr w AbGroup.zero)
      rw [← treeLinInv_add, AbGroup.add_zero, AbGroup.add_zero]
    rw [hinv0] at h2
    exact h2
  exact hlin0 v

/-! ## Section 8: T13–T16 — Six Exact Finite Counterexamples (`CE-1` .. `CE-6`) -/

/-- **Theorem 13 (`ce1_tree_noninvertible_obstruction`):**
    On the 3-vertex convergent fork tree (`β₁ = 0`, 2 edges into a common sink `w`) with
    non-invertible `T = (0, 0)`, `ω = (0, 1)` is NOT a coboundary (`H¹(tree; F) ≠ 0`). -/
theorem ce1_tree_noninvertible_obstruction :
    let G : FinGraph (Fin 3) (Fin 2) :=
      { src := fun e => if e.val = 0 then ⟨0, by decide⟩ else ⟨1, by decide⟩
        tgt := fun _ => ⟨2, by decide⟩ }
    let L : LocalSystem G Int := ⟨fun _ => AddHom.zero Int Int⟩
    let ω : Fin 2 → Int := fun e => if e.val = 0 then 0 else 1
    ¬ isCoboundary L ω := by
  intro G L ω ⟨s, hs⟩
  have h0 : delta0 L s ⟨0, by decide⟩ = 0 := congrFun hs ⟨0, by decide⟩
  have h1 : delta0 L s ⟨1, by decide⟩ = 1 := congrFun hs ⟨1, by decide⟩
  simp only [delta0, L, G, AddHom.zero, AbGroup.sub, AbGroup.zero, AbGroup.add, AbGroup.neg] at h0 h1
  omega

/-- Directed 3-cycle `0 → 1 → 2 → 0`. -/
def c3Graph : FinGraph (Fin 3) (Fin 3) where
  src
    | ⟨0, _⟩ => ⟨0, by decide⟩
    | ⟨1, _⟩ => ⟨1, by decide⟩
    | ⟨2, _⟩ => ⟨2, by decide⟩
  tgt
    | ⟨0, _⟩ => ⟨1, by decide⟩
    | ⟨1, _⟩ => ⟨2, by decide⟩
    | ⟨2, _⟩ => ⟨0, by decide⟩

/-- **Theorem 14 (`ce2_hidden_cycle_blindness`):**
    Complete non-invertible directed 3-cycle dichotomy (`T_3 ∘ T_2 ∘ T_1 = 0`):
    (a) CE-2a (general cellular sheaf false negative): `ρ⁻=(1,1,0), ρ⁺=(1,0,1), ω=(1,0,0)` has
        zero forward round-trip defect `0`, yet `¬ sheafIsCoboundary F ω`;
    (b) CE-2b (surjectivity lemma + local-transport false positive): for ANY `L` on `C_3` with
        `T_3 ∘ T_2 ∘ T_1 = 0`, `δ0` is surjective; specifically `T=(1,1,0), ω'=(0,0,1)` has
        nonzero forward round-trip defect `1`, yet `ω' = δ0 (1, 1, 1)`;
    (c) CE-2c (anchored local-transport false negative): `T=(1,1,0), ω=(1,0,0)` with anchor
        `s(1) = 0` has zero forward round-trip defect `0`, yet NO anchored solution exists. -/
theorem ce2_hidden_cycle_blindness :
    let F_2a : CellularSheaf c3Graph :=
      { SV := fun _ => Int, SE := fun _ => Int
        instV := fun _ => inferInstance, instE := fun _ => inferInstance
        ρSrc := fun e => if e.val = 2 then AddHom.zero Int Int else AddHom.id Int
        ρTgt := fun e => if e.val = 1 then AddHom.zero Int Int else AddHom.id Int }
    let ω_100 : Fin 3 → Int := fun e => if e.val = 0 then 1 else 0
    let ω_001 : Fin 3 → Int := fun e => if e.val = 2 then 1 else 0
    let L_2bc : LocalSystem c3Graph Int :=
      ⟨fun e => if e.val = 2 then AddHom.zero Int Int else AddHom.id Int⟩
    (¬ sheafIsCoboundary F_2a ω_100)
    ∧ (∀ (L : LocalSystem c3Graph Int),
        (∀ x, (L.T ⟨2, by decide⟩).toFun ((L.T ⟨1, by decide⟩).toFun ((L.T ⟨0, by decide⟩).toFun x)) = 0) →
        ∀ ω, isCoboundary L ω)
    ∧ (isCoboundary L_2bc ω_001
        ∧ (ω_001 ⟨2, by decide⟩ + (L_2bc.T ⟨2, by decide⟩).toFun (ω_001 ⟨1, by decide⟩)
          + (L_2bc.T ⟨2, by decide⟩).toFun ((L_2bc.T ⟨1, by decide⟩).toFun (ω_001 ⟨0, by decide⟩)) = 1))
    ∧ (¬ ∃ s : Fin 3 → Int, delta0 L_2bc s = ω_100 ∧ s ⟨1, by decide⟩ = 0) := by
  intro F_2a ω_100 ω_001 L_2bc
  refine ⟨?_, ?_, ?_, ?_⟩
  · rintro ⟨s, hs⟩
    have h0 : s ⟨1, by decide⟩ + -(s ⟨0, by decide⟩) = 1 := congrFun hs ⟨0, by decide⟩
    have h1 : (0 : Int) + -(s ⟨1, by decide⟩) = 0 := congrFun hs ⟨1, by decide⟩
    have h2 : s ⟨0, by decide⟩ + -(0 : Int) = 0 := congrFun hs ⟨2, by decide⟩
    have ha : s ⟨0, by decide⟩ = 0 := by rw [Int.neg_zero, Int.add_zero] at h2; exact h2
    have hb : s ⟨1, by decide⟩ = 0 := by
      rw [Int.zero_add] at h1
      have h1' := congrArg (fun x : Int => -x) h1
      rw [Int.neg_neg, Int.neg_zero] at h1'
      exact h1'
    rw [ha, hb] at h0
    exact absurd h0 (by decide)
  · intro L hnil ω
    let s0 : Int :=
      ω ⟨2, by decide⟩
      + (L.T ⟨2, by decide⟩).toFun (ω ⟨1, by decide⟩)
      + (L.T ⟨2, by decide⟩).toFun ((L.T ⟨1, by decide⟩).toFun (ω ⟨0, by decide⟩))
    let s1 : Int := (L.T ⟨0, by decide⟩).toFun s0 + ω ⟨0, by decide⟩
    let s2 : Int := (L.T ⟨1, by decide⟩).toFun s1 + ω ⟨1, by decide⟩
    let s : Fin 3 → Int
      | ⟨0, _⟩ => s0
      | ⟨1, _⟩ => s1
      | ⟨2, _⟩ => s2
    refine ⟨s, ?_⟩
    funext e
    match e with
    | ⟨0, _⟩ =>
      change s1 + -((L.T ⟨0, by decide⟩).toFun s0) = ω ⟨0, by decide⟩
      dsimp only [s1]; omega
    | ⟨1, _⟩ =>
      change s2 + -((L.T ⟨1, by decide⟩).toFun s1) = ω ⟨1, by decide⟩
      dsimp only [s2]; omega
    | ⟨2, _⟩ =>
      change s0 + -((L.T ⟨2, by decide⟩).toFun s2) = ω ⟨2, by decide⟩
      have hm1 : (L.T ⟨1, by decide⟩).toFun ((L.T ⟨0, by decide⟩).toFun s0 + ω ⟨0, by decide⟩) =
          (L.T ⟨1, by decide⟩).toFun ((L.T ⟨0, by decide⟩).toFun s0)
          + (L.T ⟨1, by decide⟩).toFun (ω ⟨0, by decide⟩) :=
        (L.T ⟨1, by decide⟩).map_add _ _
      have hm2 : (L.T ⟨2, by decide⟩).toFun
          (((L.T ⟨1, by decide⟩).toFun ((L.T ⟨0, by decide⟩).toFun s0)
            + (L.T ⟨1, by decide⟩).toFun (ω ⟨0, by decide⟩)) + ω ⟨1, by decide⟩) =
          (L.T ⟨2, by decide⟩).toFun
            ((L.T ⟨1, by decide⟩).toFun ((L.T ⟨0, by decide⟩).toFun s0)
              + (L.T ⟨1, by decide⟩).toFun (ω ⟨0, by decide⟩))
          + (L.T ⟨2, by decide⟩).toFun (ω ⟨1, by decide⟩) :=
        (L.T ⟨2, by decide⟩).map_add _ _
      have hm3 : (L.T ⟨2, by decide⟩).toFun
          ((L.T ⟨1, by decide⟩).toFun ((L.T ⟨0, by decide⟩).toFun s0)
            + (L.T ⟨1, by decide⟩).toFun (ω ⟨0, by decide⟩)) =
          (L.T ⟨2, by decide⟩).toFun ((L.T ⟨1, by decide⟩).toFun ((L.T ⟨0, by decide⟩).toFun s0))
          + (L.T ⟨2, by decide⟩).toFun ((L.T ⟨1, by decide⟩).toFun (ω ⟨0, by decide⟩)) :=
        (L.T ⟨2, by decide⟩).map_add _ _
      have hs2 : (L.T ⟨2, by decide⟩).toFun s2 =
          (L.T ⟨2, by decide⟩).toFun ((L.T ⟨1, by decide⟩).toFun (ω ⟨0, by decide⟩))
          + (L.T ⟨2, by decide⟩).toFun (ω ⟨1, by decide⟩) := by
        dsimp only [s2, s1]
        rw [hm1, hm2, hm3, hnil s0]
        omega
      rw [hs2]
      dsimp only [s0]; omega
  · constructor
    · refine ⟨fun _ => 1, ?_⟩
      funext e
      match e with
      | ⟨0, _⟩ => rfl
      | ⟨1, _⟩ => rfl
      | ⟨2, _⟩ => rfl
    · rfl
  · rintro ⟨s, hs, hanc⟩
    have h0 : s ⟨1, by decide⟩ + -(s ⟨0, by decide⟩) = 1 := congrFun hs ⟨0, by decide⟩
    have h2 : s ⟨0, by decide⟩ + -(0 : Int) = 0 := congrFun hs ⟨2, by decide⟩
    omega

/-- **Theorem 15 (`ce3_dark_fiber_and_ce4_curvature`):**
    (a) CE-3a (dark-fiber ghost trajectory on `prism 1`, even WITH external anchor!):
        `H = Int × Int`, `Φ = id`, `π = fst`, `q = snd`, anchor `(0, 0)`: opposite trajectories
        `h+ ≡ (0, +1)` and `h- ≡ (0, -1)` have identical `π = 0`, `ω_int = 0`, anchor `0`, yet
        `q(h+) = +1 ≠ -1 = q(h-)` at every vertex!
    (b) CE-3b (unanchored `H⁰` ghost): `s+ ≡ +1`, `s- ≡ -1` both satisfy `δ0 s± = 0` yet differ everywhere.
    (c) CE-4 (curved invertible transport breaks cochain complex): single diamond square with
        `T = (+1, +1, -1, +1)` and `b = (1, 0, 0, 0)` gives `(δ1 (δ0 b)) f = -2 ≠ 0`. -/
theorem ce3_dark_fiber_and_ce4_curvature :
    let L_id : LocalSystem (prismGraph 1) Int := ⟨fun _ => AddHom.id Int⟩
    let Φ_id : ∀ _ : PrismEdge 1, (Int × Int) → (Int × Int) := fun _ x => x
    let π_fst : ∀ _ : Fin 2 × Fin 4, (Int × Int) → Int := fun _ x => x.1
    let q_snd : ∀ _ : Fin 2 × Fin 4, (Int × Int) → Int := fun _ x => x.2
    let hPlus  : Fin 2 × Fin 4 → Int × Int := fun _ => (0, 1)
    let hMinus : Fin 2 × Fin 4 → Int × Int := fun _ => (0, -1)
    (omegaInt L_id (fun _ => Int × Int) Φ_id π_fst hPlus (fun _ => 0) = (fun _ => 0)
      ∧ omegaInt L_id (fun _ => Int × Int) Φ_id π_fst hMinus (fun _ => 0) = (fun _ => 0)
      ∧ π_fst (⟨0, by decide⟩, ⟨0, by decide⟩) (hPlus (⟨0, by decide⟩, ⟨0, by decide⟩)) =
        π_fst (⟨0, by decide⟩, ⟨0, by decide⟩) (hMinus (⟨0, by decide⟩, ⟨0, by decide⟩))
      ∧ ∀ v : Fin 2 × Fin 4, q_snd v (hPlus v) ≠ q_snd v (hMinus v))
    ∧ (delta0 L_id (fun _ => (1 : Int)) = (fun _ => 0)
      ∧ delta0 L_id (fun _ => (-1 : Int)) = (fun _ => 0)
      ∧ ∀ _ : Fin 2 × Fin 4, (1 : Int) ≠ (-1 : Int))
    ∧ (let sqG : FinGraph (Fin 4) (Fin 4) := { src := quadSrc, tgt := quadTgt }
       let sqF : Square sqG :=
         { v0 := ⟨0, by decide⟩, v1 := ⟨1, by decide⟩, v2 := ⟨2, by decide⟩, v3 := ⟨3, by decide⟩
           e1 := ⟨0, by decide⟩, e2 := ⟨1, by decide⟩, e3 := ⟨2, by decide⟩, e4 := ⟨3, by decide⟩
           he1_src := rfl, he1_tgt := rfl, he2_src := rfl, he2_tgt := rfl
           he3_src := rfl, he3_tgt := rfl, he4_src := rfl, he4_tgt := rfl }
       let L_curv : LocalSystem sqG Int :=
         ⟨fun e => if e.val = 2 then AddHom.negHom Int else AddHom.id Int⟩
       let b : Fin 4 → Int := fun v => if v.val = 0 then 1 else 0
       delta1Sq L_curv sqF (delta0 L_curv b) = -2 ∧ delta1Sq L_curv sqF (delta0 L_curv b) ≠ 0) := by
  refine ⟨?_, ?_, ?_⟩
  · refine ⟨?_, ?_, rfl, ?_⟩
    · funext e; rfl
    · funext e; rfl
    · intro _; dsimp only; decide
  · refine ⟨?_, ?_, ?_⟩
    · funext e; rfl
    · funext e; rfl
    · intro _; decide
  · constructor <;> decide

/-- Integer ReLU and its away-from-0 derivative + sign readout for CE-6. -/
def intRelu (x : Int) : Int := if 0 ≤ x then x else 0
def intReluDeriv (x : Int) : Int := if 0 ≤ x then 1 else 0
def intSignPole (z : Int) : Int := if 0 ≤ 2 * z + 1 then 1 else -1

/-- Standard Euclidean dot product on `PrismEdge 1 → Int` (sum over all 12 edges). -/
def prism1Dot (x y : PrismEdge 1 → Int) : Int :=
  x (.quad ⟨0, by decide⟩ ⟨0, by decide⟩) * y (.quad ⟨0, by decide⟩ ⟨0, by decide⟩) +
  x (.quad ⟨0, by decide⟩ ⟨1, by decide⟩) * y (.quad ⟨0, by decide⟩ ⟨1, by decide⟩) +
  x (.quad ⟨0, by decide⟩ ⟨2, by decide⟩) * y (.quad ⟨0, by decide⟩ ⟨2, by decide⟩) +
  x (.quad ⟨0, by decide⟩ ⟨3, by decide⟩) * y (.quad ⟨0, by decide⟩ ⟨3, by decide⟩) +
  x (.quad ⟨1, by decide⟩ ⟨0, by decide⟩) * y (.quad ⟨1, by decide⟩ ⟨0, by decide⟩) +
  x (.quad ⟨1, by decide⟩ ⟨1, by decide⟩) * y (.quad ⟨1, by decide⟩ ⟨1, by decide⟩) +
  x (.quad ⟨1, by decide⟩ ⟨2, by decide⟩) * y (.quad ⟨1, by decide⟩ ⟨2, by decide⟩) +
  x (.quad ⟨1, by decide⟩ ⟨3, by decide⟩) * y (.quad ⟨1, by decide⟩ ⟨3, by decide⟩) +
  x (.visit ⟨0, by decide⟩ ⟨0, by decide⟩) * y (.visit ⟨0, by decide⟩ ⟨0, by decide⟩) +
  x (.visit ⟨0, by decide⟩ ⟨1, by decide⟩) * y (.visit ⟨0, by decide⟩ ⟨1, by decide⟩) +
  x (.visit ⟨0, by decide⟩ ⟨2, by decide⟩) * y (.visit ⟨0, by decide⟩ ⟨2, by decide⟩) +
  x (.visit ⟨0, by decide⟩ ⟨3, by decide⟩) * y (.visit ⟨0, by decide⟩ ⟨3, by decide⟩)

/-- **Theorem 16 (`ce5_hollow_cylinder_and_ce6_relu_gap`):**
    (a) CE-5 (locally flat on every 2-cell of hollow cylinder `X_cyl`, yet globally obstructed):
        `ω^(4)` (`4` on `e2, e'2`, `0` elsewhere) on `prism 1` has `δ1_wall ω^(4) = 0` on all 4 walls,
        yet `¬ isCoboundary L_id ω^(4)`, with exact integer Hodge split `ω^(4) = δ0 b + ω_harm`,
        `ω_harm ⊥ im(δ0)`, `δ1_wall ω_harm = 0`, and Pythagoras `32 = 24 + 8` (`η_obs = 1/4`).
    (b) CE-6 (non-transfer of synthetic linear cohomology to nonlinear ReLU transitions):
        On the ReLU diamond square (`Φ₁ x = x, Φ₂ x = relu x, Φ₄ x = x+2, Φ₃ x = relu x - 2`,
        contract `c = (0, 0, -2, 2)`): for ALL calibration inputs `x ≥ 1`, `ω_int = 0`,
        `δ1 ω_int = 0`, and Jacobians are flat (`1 = 1`); yet at held-out `x = -1`,
        `δ1 ω_int = 1 ≠ 0`, Jacobian flatness fails (`0 ≠ 1`), and downstream readout flips to
        opposite poles (`+1 ≠ -1`). -/
theorem ce5_hollow_cylinder_and_ce6_relu_gap :
    let L_id : LocalSystem (prismGraph 1) Int := ⟨fun _ => AddHom.id Int⟩
    let ω4 : PrismEdge 1 → Int
      | .quad _ ⟨1, _⟩ => 4
      | _ => 0
    let bStar : Fin 2 × Fin 4 → Int
      | (_, ⟨0, _⟩) => 0
      | (_, ⟨1, _⟩) => -1
      | (_, ⟨2, _⟩) => 2
      | (_, ⟨3, _⟩) => 1
    let ωHarm : PrismEdge 1 → Int
      | .quad _ ⟨0, _⟩ => 1
      | .quad _ ⟨1, _⟩ => 1
      | .quad _ ⟨2, _⟩ => -1
      | .quad _ ⟨3, _⟩ => -1
      | .visit _ _     => 0
    ((∀ k : Fin 4, prismWallCurv L_id ⟨0, by decide⟩ k ω4 = 0)
      ∧ ¬ isCoboundary L_id ω4
      ∧ ω4 = cochainAdd (delta0 L_id bStar) ωHarm
      ∧ (∀ c : Fin 2 × Fin 4 → Int, prism1Dot (delta0 L_id c) ωHarm = 0)
      ∧ (∀ k : Fin 4, prismWallCurv L_id ⟨0, by decide⟩ k ωHarm = 0)
      ∧ prism1Dot ω4 ω4 = 32
      ∧ prism1Dot (delta0 L_id bStar) (delta0 L_id bStar) = 24
      ∧ prism1Dot ωHarm ωHarm = 8)
    ∧ (let sqG : FinGraph (Fin 4) (Fin 4) := { src := quadSrc, tgt := quadTgt }
       let sqF : Square sqG :=
         { v0 := ⟨0, by decide⟩, v1 := ⟨1, by decide⟩, v2 := ⟨2, by decide⟩, v3 := ⟨3, by decide⟩
           e1 := ⟨0, by decide⟩, e2 := ⟨1, by decide⟩, e3 := ⟨2, by decide⟩, e4 := ⟨3, by decide⟩
           he1_src := rfl, he1_tgt := rfl, he2_src := rfl, he2_tgt := rfl
           he3_src := rfl, he3_tgt := rfl, he4_src := rfl, he4_tgt := rfl }
       let L_sq : LocalSystem sqG Int := ⟨fun _ => AddHom.id Int⟩
       let Φ_relu : Fin 4 → Int → Int
         | ⟨0, _⟩, x => x
         | ⟨1, _⟩, x => intRelu x
         | ⟨2, _⟩, x => intRelu x - 2
         | ⟨3, _⟩, x => x + 2
       let c_sq : Fin 4 → Int
         | ⟨2, _⟩ => -2
         | ⟨3, _⟩ => 2
         | _ => 0
       let hState (x0 : Int) : Fin 4 → Int
         | ⟨0, _⟩ => x0
         | ⟨1, _⟩ => x0
         | ⟨2, _⟩ => intRelu x0
         | ⟨3, _⟩ => x0 + 2
       (∀ x0 : Int, 1 ≤ x0 →
          omegaInt L_sq (fun _ => Int) Φ_relu (fun _ x => x) (hState x0) c_sq = (fun _ => 0)
          ∧ delta1Sq L_sq sqF (omegaInt L_sq (fun _ => Int) Φ_relu (fun _ x => x) (hState x0) c_sq) = 0
          ∧ intReluDeriv x0 * 1 = intReluDeriv (x0 + 2) * 1)
       ∧ (delta1Sq L_sq sqF (omegaInt L_sq (fun _ => Int) Φ_relu (fun _ x => x) (hState (-1)) c_sq) = 1
          ∧ intReluDeriv (-1) * 1 ≠ intReluDeriv (-1 + 2) * 1
          ∧ intSignPole (Φ_relu ⟨1, by decide⟩ (Φ_relu ⟨0, by decide⟩ (-1)))
            ≠ intSignPole (Φ_relu ⟨2, by decide⟩ (Φ_relu ⟨3, by decide⟩ (-1))))) := by
  refine ⟨?_, ?_⟩
  · refine ⟨?_, ?_, ?_, ?_, ?_, rfl, rfl, rfl⟩
    · intro k
      match k with
      | ⟨0, _⟩ => rfl
      | ⟨1, _⟩ => rfl
      | ⟨2, _⟩ => rfl
      | ⟨3, _⟩ => rfl
    · rintro ⟨s, hs⟩
      let L1 : LocalSystem (prismGraph 1) Int := ⟨fun _ => AddHom.id Int⟩
      let ω1 : PrismEdge 1 → Int
        | .quad _ ⟨1, _⟩ => 4
        | _ => 0
      have hs1 : delta0 L1 s = ω1 := hs
      have hq0 : prismQuadHol L1 ⟨0, by decide⟩ ω1 = 4 := rfl
      rw [← hs1] at hq0
      have h0 : prismQuadHol L1 ⟨0, by decide⟩ (delta0 L1 s) = 0 := by
        unfold prismQuadHol
        rw [delta1Sq_delta0_eq]
        exact AbGroup.sub_self _
      rw [h0] at hq0
      omega
    · funext e
      cases e with
      | quad r k =>
        match r, k with
        | ⟨0, _⟩, ⟨0, _⟩ => rfl | ⟨0, _⟩, ⟨1, _⟩ => rfl | ⟨0, _⟩, ⟨2, _⟩ => rfl | ⟨0, _⟩, ⟨3, _⟩ => rfl
        | ⟨1, _⟩, ⟨0, _⟩ => rfl | ⟨1, _⟩, ⟨1, _⟩ => rfl | ⟨1, _⟩, ⟨2, _⟩ => rfl | ⟨1, _⟩, ⟨3, _⟩ => rfl
      | visit r i =>
        match r, i with
        | ⟨0, _⟩, ⟨0, _⟩ => rfl | ⟨0, _⟩, ⟨1, _⟩ => rfl | ⟨0, _⟩, ⟨2, _⟩ => rfl | ⟨0, _⟩, ⟨3, _⟩ => rfl
    · intro c
      change
        (c (⟨0, by decide⟩, ⟨1, by decide⟩) + -(c (⟨0, by decide⟩, ⟨0, by decide⟩))) * 1 +
        (c (⟨0, by decide⟩, ⟨2, by decide⟩) + -(c (⟨0, by decide⟩, ⟨1, by decide⟩))) * 1 +
        (c (⟨0, by decide⟩, ⟨2, by decide⟩) + -(c (⟨0, by decide⟩, ⟨3, by decide⟩))) * (-1) +
        (c (⟨0, by decide⟩, ⟨3, by decide⟩) + -(c (⟨0, by decide⟩, ⟨0, by decide⟩))) * (-1) +
        (c (⟨1, by decide⟩, ⟨1, by decide⟩) + -(c (⟨1, by decide⟩, ⟨0, by decide⟩))) * 1 +
        (c (⟨1, by decide⟩, ⟨2, by decide⟩) + -(c (⟨1, by decide⟩, ⟨1, by decide⟩))) * 1 +
        (c (⟨1, by decide⟩, ⟨2, by decide⟩) + -(c (⟨1, by decide⟩, ⟨3, by decide⟩))) * (-1) +
        (c (⟨1, by decide⟩, ⟨3, by decide⟩) + -(c (⟨1, by decide⟩, ⟨0, by decide⟩))) * (-1) +
        (c (⟨1, by decide⟩, ⟨0, by decide⟩) + -(c (⟨0, by decide⟩, ⟨0, by decide⟩))) * 0 +
        (c (⟨1, by decide⟩, ⟨1, by decide⟩) + -(c (⟨0, by decide⟩, ⟨1, by decide⟩))) * 0 +
        (c (⟨1, by decide⟩, ⟨2, by decide⟩) + -(c (⟨0, by decide⟩, ⟨2, by decide⟩))) * 0 +
        (c (⟨1, by decide⟩, ⟨3, by decide⟩) + -(c (⟨0, by decide⟩, ⟨3, by decide⟩))) * 0 = 0
      omega
    · intro k
      match k with
      | ⟨0, _⟩ => rfl
      | ⟨1, _⟩ => rfl
      | ⟨2, _⟩ => rfl
      | ⟨3, _⟩ => rfl
  · refine ⟨?_, ?_⟩
    · intro x0 hx
      let sqG : FinGraph (Fin 4) (Fin 4) := { src := quadSrc, tgt := quadTgt }
      let L_sq : LocalSystem sqG Int := ⟨fun _ => AddHom.id Int⟩
      let Φ_relu : Fin 4 → Int → Int
        | ⟨0, _⟩, x => x
        | ⟨1, _⟩, x => intRelu x
        | ⟨2, _⟩, x => intRelu x - 2
        | ⟨3, _⟩, x => x + 2
      let c_sq : Fin 4 → Int
        | ⟨2, _⟩ => -2
        | ⟨3, _⟩ => 2
        | _ => 0
      let hState : Fin 4 → Int
        | ⟨0, _⟩ => x0
        | ⟨1, _⟩ => x0
        | ⟨2, _⟩ => intRelu x0
        | ⟨3, _⟩ => x0 + 2
      have hω : omegaInt L_sq (fun _ => Int) Φ_relu (fun _ x => x) hState c_sq = (fun _ => 0) := by
        funext e
        match e with
        | ⟨0, _⟩ =>
          change (x0 + -x0) + -(0 : Int) = 0; omega
        | ⟨1, _⟩ =>
          change (intRelu x0 + -x0) + -(0 : Int) = 0
          unfold intRelu; split <;> omega
        | ⟨2, _⟩ =>
          change ((intRelu (x0 + 2) - 2) + -(x0 + 2)) + -(-2 : Int) = 0
          unfold intRelu; split <;> omega
        | ⟨3, _⟩ =>
          change ((x0 + 2) + -x0) + -(2 : Int) = 0; omega
      refine ⟨hω, ?_, ?_⟩
      · rw [hω]; rfl
      · unfold intReluDeriv
        split <;> split <;> omega
    · refine ⟨by decide, by decide, by decide⟩

/-! ## Section 9: Kernel Axiom Audit (`sorry`-Free Verification) -/

#print axioms naive_cochain_is_coboundary
#print axioms cochain_complex_iff_flat
#print axioms layer1_latent_transport_invariance
#print axioms layer2_sheaf_iso_cochain_and_exactness
#print axioms layer2_local_system_delta1_and_flatness
#print axioms layer3_affine_shift_invariance
#print axioms hodge_pythagoras_optimality_unique
#print axioms tree_vanishing_invertible
#print axioms fundamental_cycle_exact_iff_invertible
#print axioms centipede_prism_bianchi_identity
#print axioms quad_holonomy_conservation
#print axioms prism_exact_iff_base_and_walls
#print axioms anchored_uniqueness_and_observability
#print axioms anchored_kernel_trivial_connected_inv
#print axioms ce1_tree_noninvertible_obstruction
#print axioms ce2_hidden_cycle_blindness
#print axioms ce3_dark_fiber_and_ce4_curvature
#print axioms ce5_hollow_cylinder_and_ce6_relu_gap

end NkCohomology01
