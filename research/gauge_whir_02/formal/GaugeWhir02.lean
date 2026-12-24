import Std

/-!
# GAUGE-WHIR-02: Lean 4.35 Formalization of Intrinsic-Metric Observability & Proof-Engine Boundaries

Companion to `BPD-PKNT-GAUGE-02` (`0c948208`) and banked `GAUGE-WHIR-01` (`b3a2e8ba`).

Proves (zero `sorry`, standard Lean axioms only, checked under `lean -DwarningAsError=true`):
1. **Contragredient Bilinear Form Transport & SPD Preservation (Gadget 3 + Gadget 4):**
   - `quadForm (G^T M2 G) v = quadForm M2 (G v)` for all `M2, G, v`,
   - Strict positive-definiteness preserved under injective `G` (`M2` SPD ⇒ `G^T M2 G` SPD),
   - Sylvester `LDL^T` pivot positivity (`0 < d0`, `0 < d1`) implies strict positive-definiteness
     of `L * diag(d0, d1) * L^T` on every nonzero vector.
2. **Generalized Eigenpair, `M`-Orthonormality, Rayleigh Quotient, & Dark-Fiber Invariance (Gadget 5):**
   - If `W1 = G^T W2 G`, `M1 = G^T M2 G`, and `G * G_inv = I`, then
     `W1 v = λ (M1 v) → W2 (G v) = λ (M2 (G v))`,
   - `M`-inner products and Rayleigh quotients are strictly invariant under `G ∈ GL_2`,
   - Dark fiber `ker(r^T)` transports covariantly under `G^T r2 = r1`: `r1^T v = 0 ↔ r2^T (G v) = 0`.
3. **Concrete Shear Counterexample (Euclidean & FC-1 Ridge Break; Intrinsic Invariant):**
   - Under unimodular shear `G = [[1, 2], [0, 1]]`, intrinsic Rayleigh quotient stays `4 / 1 = 4`,
     while ordinary Euclidean Rayleigh quotient shifts to `4 / 5` and FC-1 naive Euclidean ridge
     `M2 + I` breaks metric invariance (`6 ≠ 2`).
4. **Tri-State `UNKNOWN` Non-Coercion & Circular-Metric Boundary (Gadget 6 + Layer-1/Layer-2):**
   - Whenever domain containment, margin clearance, or threshold clearance fails, the tri-state
     nonlinear gate strictly abstains (`UNKNOWN`), never coercing to `ACCEPT`,
   - Circular metric `M = W` (with SPD `W`) satisfies every algebraic SPD/transport/eigenpair
     identity with trivial eigenvalue `λ = 1`, proving why non-circular metric provenance
     (`metric_source_id ∈ {1, 2, 3}`) is semantically irreducible.
5. **Goldilocks Anti-Wraparound Soundness for Gadget 3 Pivots (`p = 2^64 - 2^32 + 1`):**
   - Any non-positive rational pivot `a / b` (`a ≤ 0`, `|a|, b ≤ 2^30`) can NEVER satisfy
     `a * k ≡ b * n (mod p)` for `n, k ∈ [1, 2^30]`, because `0 < b * n - a * k < p`.
-/

namespace GaugeWhir02

/-! ## Section 1: Exact 2×2 Linear & Bilinear Algebra over `Int` -/

abbrev Vec2 := Int × Int

structure Mat2 where
  a00 : Int
  a01 : Int
  a10 : Int
  a11 : Int
  deriving DecidableEq, Repr

def matI : Mat2 := ⟨1, 0, 0, 1⟩

def matT (M : Mat2) : Mat2 := ⟨M.a00, M.a10, M.a01, M.a11⟩

def matMul (A B : Mat2) : Mat2 :=
  ⟨ A.a00 * B.a00 + A.a01 * B.a10,
    A.a00 * B.a01 + A.a01 * B.a11,
    A.a10 * B.a00 + A.a11 * B.a10,
    A.a10 * B.a01 + A.a11 * B.a11 ⟩

def matVec (A : Mat2) (v : Vec2) : Vec2 :=
  (A.a00 * v.1 + A.a01 * v.2, A.a10 * v.1 + A.a11 * v.2)

def dot2 (u v : Vec2) : Int :=
  u.1 * v.1 + u.2 * v.2

def scaleVec (lam : Int) (v : Vec2) : Vec2 :=
  (lam * v.1, lam * v.2)

def bilinear (M : Mat2) (u v : Vec2) : Int :=
  dot2 u (matVec M v)

def quadForm (M : Mat2) (v : Vec2) : Int :=
  bilinear M v v

def contragredient (G M : Mat2) : Mat2 :=
  matMul (matT G) (matMul M G)

def IsSPD (M : Mat2) : Prop :=
  ∀ v : Vec2, v ≠ (0, 0) → 0 < quadForm M v

def IsInjective (G : Mat2) : Prop :=
  ∀ v : Vec2, matVec G v = (0, 0) → v = (0, 0)

theorem matVec_mul (A B : Mat2) (v : Vec2) :
    matVec (matMul A B) v = matVec A (matVec B v) := by
  cases A; cases B; cases v
  simp only [matMul, matVec, Prod.mk.injEq]
  constructor
  · rw [Int.mul_add, Int.mul_add, Int.add_mul, Int.add_mul]
    simp only [Int.mul_assoc]; omega
  · rw [Int.mul_add, Int.mul_add, Int.add_mul, Int.add_mul]
    simp only [Int.mul_assoc]; omega

theorem matVec_id (v : Vec2) : matVec matI v = v := by
  cases v; simp [matI, matVec]

theorem dot2_transpose_left (A : Mat2) (u v : Vec2) :
    dot2 u (matVec (matT A) v) = dot2 (matVec A u) v := by
  cases A; cases u; cases v
  simp only [dot2, matVec, matT]
  rw [Int.mul_add, Int.mul_add, Int.add_mul, Int.add_mul]
  have h1 : ∀ x y z : Int, x * (y * z) = (y * x) * z := by
    intro x y z; rw [← Int.mul_assoc, Int.mul_comm x y]
  rw [h1, h1, h1, h1]
  omega

/-- Bilinear form identity under contragredient transport `M1 = G^T M2 G`. -/
theorem contragredient_preserves_bilinear (G M2 : Mat2) (u v : Vec2) :
    bilinear (contragredient G M2) u v = bilinear M2 (matVec G u) (matVec G v) := by
  unfold bilinear contragredient
  rw [matVec_mul, dot2_transpose_left, matVec_mul]

/-- Quadratic form identity: `v^T (G^T M2 G) v = (G v)^T M2 (G v)`. -/
theorem contragredient_preserves_quadForm (G M2 : Mat2) (v : Vec2) :
    quadForm (contragredient G M2) v = quadForm M2 (matVec G v) :=
  contragredient_preserves_bilinear G M2 v v

/-- Strict SPD preservation under injective contragredient transport (Gadget 3 + Gadget 4). -/
theorem contragredient_preserves_spd (G M2 : Mat2) (hG : IsInjective G) (hM2 : IsSPD M2) :
    IsSPD (contragredient G M2) := by
  intro v hv
  rw [contragredient_preserves_quadForm]
  apply hM2 (matVec G v)
  intro hzero
  exact hv (hG v hzero)

/-- Sylvester `LDL^T` soundness for unit lower-triangular `L = [[1,0],[l,1]]` and positive pivots `d0, d1 > 0`. -/
def ldltMat (l d0 d1 : Int) : Mat2 :=
  ⟨d0, d0 * l, d0 * l, d0 * l * l + d1⟩

theorem quadForm_ldltMat (l d0 d1 : Int) (v : Vec2) :
    quadForm (ldltMat l d0 d1) v = d0 * (v.1 + l * v.2) * (v.1 + l * v.2) + d1 * v.2 * v.2 := by
  cases v with
  | mk x y =>
    simp only [quadForm, bilinear, dot2, matVec, ldltMat]
    have hexp :
        d0 * (x + l * y) * (x + l * y) =
          d0 * x * x + d0 * l * x * y + d0 * l * x * y + d0 * l * l * y * y := by
      rw [Int.mul_add d0 x (l * y), Int.add_mul, Int.mul_add, Int.mul_add]
      have h1 : d0 * x * (l * y) = d0 * l * x * y := by
        rw [Int.mul_assoc, Int.mul_left_comm x l y, ← Int.mul_assoc, ← Int.mul_assoc]
      have h2 : d0 * (l * y) * x = d0 * l * x * y := by
        rw [← Int.mul_assoc d0 l y, Int.mul_assoc (d0 * l) y x, Int.mul_comm y x, ← Int.mul_assoc]
      have h3 : d0 * (l * y) * (l * y) = d0 * l * l * y * y := by
        rw [← Int.mul_assoc d0 l y, Int.mul_assoc (d0 * l) y (l * y),
            ← Int.mul_assoc y l y, Int.mul_comm y l, Int.mul_assoc l y y,
            ← Int.mul_assoc (d0 * l) l (y * y), ← Int.mul_assoc (d0 * l * l) y y]
      rw [h1, h2, h3]; omega
    rw [hexp]
    rw [Int.mul_add x, Int.mul_add y, Int.add_mul (d0 * l * l) d1 y, Int.mul_add y]
    have a1 : x * (d0 * x) = d0 * x * x := by
      rw [← Int.mul_assoc, Int.mul_comm x d0]
    have a2 : x * (d0 * l * y) = d0 * l * x * y := by
      rw [← Int.mul_assoc, Int.mul_comm x (d0 * l)]
    have a3 : y * (d0 * l * x) = d0 * l * x * y := by
      rw [Int.mul_comm y (d0 * l * x)]
    have a4 : y * (d0 * l * l * y) = d0 * l * l * y * y := by
      rw [Int.mul_comm y (d0 * l * l * y), Int.mul_assoc (d0 * l * l) y y,
          Int.mul_comm y y, ← Int.mul_assoc]
    have a5 : y * (d1 * y) = d1 * y * y := by
      rw [← Int.mul_assoc, Int.mul_comm y d1]
    rw [a1, a2, a3, a4, a5]
    omega

theorem int_sq_nonneg (z : Int) : 0 ≤ z * z := by
  by_cases h : 0 ≤ z
  · exact Int.mul_nonneg h h
  · have hlt : z < 0 := Int.lt_of_not_ge h
    have hneg : 0 ≤ -z := by omega
    have heq : z * z = (-z) * (-z) := by simp [Int.neg_mul, Int.mul_neg]
    rw [heq]
    exact Int.mul_nonneg hneg hneg

theorem int_sq_pos_of_ne_zero {z : Int} (hz : z ≠ 0) : 0 < z * z := by
  by_cases h : 0 < z
  · exact Int.mul_pos h h
  · have hlt : 0 < -z := by omega
    have heq : z * z = (-z) * (-z) := by simp [Int.neg_mul, Int.mul_neg]
    rw [heq]
    exact Int.mul_pos hlt hlt

/-- Gadget 3 soundness: strictly positive Sylvester `LDL^T` pivots certify strict positive-definiteness. -/
theorem sylvester_ldlt_2x2_strict_spd (l d0 d1 : Int) (hd0 : 0 < d0) (hd1 : 0 < d1) :
    IsSPD (ldltMat l d0 d1) := by
  intro v hv
  rw [quadForm_ldltMat]
  cases v with
  | mk x y =>
    simp only
    have hsq1 : 0 ≤ (x + l * y) * (x + l * y) := int_sq_nonneg _
    have hsq2 : 0 ≤ y * y := int_sq_nonneg _
    have ht1 : 0 ≤ d0 * (x + l * y) * (x + l * y) := by
      rw [Int.mul_assoc]; exact Int.mul_nonneg (Int.le_of_lt hd0) hsq1
    have ht2 : 0 ≤ d1 * y * y := by
      rw [Int.mul_assoc]; exact Int.mul_nonneg (Int.le_of_lt hd1) hsq2
    by_cases hy : y = 0
    · subst hy
      have hx : x ≠ 0 := by intro h; exact hv (by simp [h])
      have hpos : 0 < x * x := int_sq_pos_of_ne_zero hx
      have ht1p : 0 < d0 * (x + l * 0) * (x + l * 0) := by
        simp only [Int.mul_zero, Int.add_zero, Int.mul_assoc]
        exact Int.mul_pos hd0 hpos
      omega
    · have hpos : 0 < y * y := int_sq_pos_of_ne_zero hy
      have ht2p : 0 < d1 * y * y := by
        rw [Int.mul_assoc]; exact Int.mul_pos hd1 hpos
      omega

/-! ## Section 2: Generalized Eigenpair, Rayleigh Quotient & Dark-Fiber Invariance -/

theorem matVec_scale (A : Mat2) (lam : Int) (v : Vec2) :
    matVec A (scaleVec lam v) = scaleVec lam (matVec A v) := by
  cases A with
  | mk a00 a01 a10 a11 =>
    cases v with
    | mk x y =>
      simp only [matVec, scaleVec, Prod.mk.injEq]
      constructor
      · rw [Int.mul_add, Int.mul_left_comm a00 lam x, Int.mul_left_comm a01 lam y]
      · rw [Int.mul_add, Int.mul_left_comm a10 lam x, Int.mul_left_comm a11 lam y]

theorem matT_mul_inv_left (G Ginv : Mat2) (h : matMul G Ginv = matI) :
    matMul (matT Ginv) (matT G) = matI := by
  cases G with
  | mk g00 g01 g10 g11 =>
    cases Ginv with
    | mk i00 i01 i10 i11 =>
      simp only [matMul, matT, matI, Mat2.mk.injEq] at h ⊢
      rcases h with ⟨h00, h01, h10, h11⟩
      refine ⟨?_, ?_, ?_, ?_⟩
      · rw [Int.mul_comm i00 g00, Int.mul_comm i10 g01]; exact h00
      · rw [Int.mul_comm i00 g10, Int.mul_comm i10 g11]; exact h10
      · rw [Int.mul_comm i01 g00, Int.mul_comm i11 g01]; exact h01
      · rw [Int.mul_comm i01 g10, Int.mul_comm i11 g11]; exact h11

/-- Generalized eigenpair invariance: `W1 v = λ M1 v ⇒ W2 (G v) = λ M2 (G v)` under `GL_2`. -/
theorem generalized_eigenpair_contragredient_invariance
    (G Ginv W2 M2 : Mat2) (lam : Int) (v : Vec2)
    (hinv : matMul G Ginv = matI)
    (heig : matVec (contragredient G W2) v = scaleVec lam (matVec (contragredient G M2) v)) :
    matVec W2 (matVec G v) = scaleVec lam (matVec M2 (matVec G v)) := by
  have hT := matT_mul_inv_left G Ginv hinv
  have h1 := congrArg (matVec (matT Ginv)) heig
  unfold contragredient at h1
  rw [matVec_mul, matVec_mul, ← matVec_mul (matT Ginv) (matT G), hT, matVec_id] at h1
  rw [matVec_scale, matVec_mul, matVec_mul, ← matVec_mul (matT Ginv) (matT G), hT, matVec_id] at h1
  exact h1

/-- Rayleigh quotient cross-multiplication invariance under contragredient transport. -/
theorem rayleigh_quotient_invariance (G W2 M2 : Mat2) (v : Vec2) :
    quadForm (contragredient G W2) v * quadForm M2 (matVec G v) =
      quadForm W2 (matVec G v) * quadForm (contragredient G M2) v := by
  rw [contragredient_preserves_quadForm, contragredient_preserves_quadForm]

theorem dot2_comm (u v : Vec2) : dot2 u v = dot2 v u := by
  cases u with
  | mk u1 u2 =>
    cases v with
    | mk v1 v2 =>
      simp only [dot2]
      rw [Int.mul_comm u1 v1, Int.mul_comm u2 v2]

/-- Dark-fiber transport: under `G^T r2 = r1`, `r1^T v = 0 ↔ r2^T (G v) = 0`. -/
theorem dark_fiber_transport_invariance (G : Mat2) (r1 r2 v : Vec2)
    (hr : matVec (matT G) r2 = r1) :
    dot2 r1 v = 0 ↔ dot2 r2 (matVec G v) = 0 := by
  have heq : dot2 r1 v = dot2 r2 (matVec G v) := by
    rw [← hr, dot2_comm, dot2_transpose_left, dot2_comm]
  rw [heq]

/-! ## Section 3: Concrete Shear Counterexample (Euclidean & FC-1 Break; Intrinsic Invariant) -/

theorem shear_breaks_euclidean_and_fc1_but_intrinsic_invariant :
    let G : Mat2 := ⟨1, 2, 0, 1⟩
    let W1 : Mat2 := ⟨1, 0, 0, 4⟩
    let M1 : Mat2 := matI
    let W2 : Mat2 := ⟨1, -2, -2, 8⟩
    let M2 : Mat2 := ⟨1, -2, -2, 5⟩
    let M1_fc1 : Mat2 := ⟨2, 0, 0, 2⟩   -- M1 + I
    let M2_fc1 : Mat2 := ⟨2, -2, -2, 6⟩ -- M2 + I (naive Euclidean ridge!)
    let v : Vec2 := (0, 1)
    let gv : Vec2 := matVec G v
    contragredient G W2 = W1 ∧
    contragredient G M2 = M1 ∧
    -- Intrinsic generalized Rayleigh quotient is 4 / 1 on BOTH circuits:
    quadForm W1 v = 4 ∧ quadForm M1 v = 1 ∧
    quadForm W2 gv = 4 ∧ quadForm M2 gv = 1 ∧
    -- Ordinary Euclidean Rayleigh quotient breaks (4/1 vs 4/5):
    dot2 v v = 1 ∧ dot2 gv gv = 5 ∧
    quadForm W1 v * dot2 gv gv ≠ quadForm W2 gv * dot2 v v ∧
    -- Failed Conjecture FC-1 naive Euclidean ridge breaks invariance (2 vs 6):
    quadForm M1_fc1 v = 2 ∧ quadForm M2_fc1 gv = 6 ∧
    quadForm M1_fc1 v ≠ quadForm M2_fc1 gv := by
  decide

/-! ## Section 4: Tri-State `UNKNOWN` Non-Coercion & Circular-Metric Boundary -/

inductive TriVerdict where
  | acceptExact
  | acceptNonlinear
  | unknown
  | reject
  deriving DecidableEq, Repr

def nonlinearAcceptGate (domainOk marginOk obsOk : Bool) : TriVerdict :=
  if domainOk && marginOk && obsOk then .acceptNonlinear else .unknown

/-- Tri-state non-coercion: if ANY of domain containment, margin clearance, or observability
    threshold fails, the gate MUST emit `unknown` and can NEVER emit `acceptNonlinear`. -/
theorem nonlinear_gate_never_coerces_unknown (domainOk marginOk obsOk : Bool)
    (hfail : domainOk = false ∨ marginOk = false ∨ obsOk = false) :
    nonlinearAcceptGate domainOk marginOk obsOk = .unknown := by
  cases domainOk <;> cases marginOk <;> cases obsOk <;> simp [nonlinearAcceptGate] at hfail ⊢

/-- Circular metric `M := W` (for SPD `W`) trivially satisfies EVERY algebraic SPD, transport,
    and generalized eigenpair identity with trivial eigenvalue `λ = 1`, proving mathematically
    why non-circular metric provenance (`metric_source_id ∈ {1, 2, 3}`) is irreducible. -/
theorem circular_metric_trivially_satisfies_algebra (G W2 : Mat2) (v : Vec2) :
    let W1 := contragredient G W2
    let M1 := W1
    let M2 := W2
    contragredient G M2 = M1 ∧
    matVec W1 v = scaleVec 1 (matVec M1 v) ∧
    matVec W2 (matVec G v) = scaleVec 1 (matVec M2 (matVec G v)) := by
  refine ⟨rfl, ?_, ?_⟩
  · cases matVec (contragredient G W2) v; simp [scaleVec]
  · cases matVec W2 (matVec G v); simp [scaleVec]

/-! ## Section 5: Goldilocks Anti-Wraparound Soundness for Gadget 3 Pivots -/

def goldilocksP : Int := 18446744069414584321

/-- If a true rational pivot `a / b` is non-positive (`a ≤ 0`) with bounded magnitude (`|a|, b ≤ 2^30`),
    then for any positive 30-bit witness pair `(n, k) ∈ [1, 2^30]^2`, the integer `b * n - a * k`
    lies strictly in `(0, p)` and therefore CANNOT be `0 mod p`. Thus Gadget 3's pivot positivity
    check `D_i * k = n` is provably wraparound-free in Goldilocks. -/
theorem goldilocks_pivot_positivity_no_wraparound
    (a b n k : Int)
    (ha_nonpos : a ≤ 0)
    (ha_bound : -a ≤ 1073741824)
    (hb_lo : 1 ≤ b) (hb_hi : b ≤ 1073741824)
    (hn_lo : 1 ≤ n) (hn_hi : n ≤ 1073741824)
    (hk_lo : 1 ≤ k) (hk_hi : k ≤ 1073741824) :
    0 < b * n - a * k ∧ b * n - a * k < goldilocksP := by
  have hbn_pos : 1 ≤ b * n := Int.mul_le_mul hb_lo hn_lo (by omega) (by omega)
  have hbn_hi : b * n ≤ 1073741824 * 1073741824 :=
    Int.mul_le_mul hb_hi hn_hi (by omega) (by omega)
  have hna_nonneg : 0 ≤ (-a) * k := Int.mul_nonneg (by omega) (by omega)
  have hna_hi : (-a) * k ≤ 1073741824 * 1073741824 :=
    Int.mul_le_mul ha_bound hk_hi (by omega) (by omega)
  have heq : b * n - a * k = b * n + (-a) * k := by
    rw [Int.neg_mul]; omega
  rw [heq]
  unfold goldilocksP
  omega

#print axioms contragredient_preserves_bilinear
#print axioms contragredient_preserves_quadForm
#print axioms contragredient_preserves_spd
#print axioms sylvester_ldlt_2x2_strict_spd
#print axioms generalized_eigenpair_contragredient_invariance
#print axioms rayleigh_quotient_invariance
#print axioms dark_fiber_transport_invariance
#print axioms shear_breaks_euclidean_and_fc1_but_intrinsic_invariant
#print axioms nonlinear_gate_never_coerces_unknown
#print axioms circular_metric_trivially_satisfies_algebra
#print axioms goldilocks_pivot_positivity_no_wraparound

end GaugeWhir02
