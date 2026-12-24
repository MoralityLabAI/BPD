import Std

/-!
# BPD–PKNT-GAUGE-02: Intrinsic Geometry of Recurrent Observability (Lean 4.35.0)

Machine-checked theorems and counterexamples establishing:
1. Contragredient transformation laws for observability Gramians `W' = G⁻ᵀ W G⁻¹` and
   positive-definite state metrics `M' = G⁻ᵀ M G⁻¹`.
2. Conditional Invariance Theorem: under consistent metric transport, generalized Rayleigh
   quotients, generalized eigenpairs `(v, λ) ↔ (G v, λ)`, dark-fiber restricted generalized
   eigenvalues, input-anchored metrics, and `M`-ellipsoids are strictly invariant under all `G ∈ GL`.
3. Separation of rank invariance (unconditional kernel bijection) from ordinary Euclidean
   eigenvalue failure under unimodular shear `G = [[1, 2], [0, 1]]`.
4. Local nonlinear enclosure lower-bound certification and multi-visit error propagation,
   plus proof that insufficient enclosure forces `UNKNOWN` (Failed Conjecture FC-2).
5. Formal counterexamples for:
   - inconsistent metric transport (`cx_inconsistent_metric_transport`),
   - degenerate PSD metric with unbounded gain (`cx_degenerate_metric_unbounded`),
   - degenerate singular pencil / non-identifiability (`cx_degenerate_metric_singular_pencil`),
   - naive Euclidean ridge breaking `GL_2` invariance (Failed Conjecture FC-1),
   - equal instantaneous observation with different verified later outcome (Failed Conjecture FC-3).
6. Soundness of a concrete decidable `2×2` intrinsic certificate checker `verifyIntrinsic2x2Cert`.

Zero `sorry`, standard Lean kernel axioms only (`lean -DwarningAsError=true`).
-/

namespace BPDPKNTGauge02

/-! ## Section 1: Abstract Contragredient Transport and Conditional Invariance -/

structure Bijection (α : Type) where
  toFun : α → α
  invFun : α → α
  left_inv : ∀ x, invFun (toFun x) = x
  right_inv : ∀ x, toFun (invFun x) = x

/-- Contragredient `(0,2)`-tensor transport `B'(u, v) = B(G⁻¹ u, G⁻¹ v)`. -/
def transportForm {S : Type} (G : Bijection S) (B : S → S → Int) (u v : S) : Int :=
  B (G.invFun u) (G.invFun v)

/-- If observability operator transforms covariantly `O2 (G u) = O1 u`, then its bilinear
    Gramian `W_i(u, v) = ⟨O_i u, O_i v⟩` transforms by contragredient congruence `W2 = transportForm G W1`. -/
theorem gramian_transport_law {S Y : Type} (G : Bijection S)
    (O1 O2 : S → Y) (innerY : Y → Y → Int)
    (hO : ∀ u, O2 (G.toFun u) = O1 u) (u v : S) :
    innerY (O2 u) (O2 v) = transportForm G (fun a b => innerY (O1 a) (O1 b)) u v := by
  unfold transportForm
  have hu : O2 u = O1 (G.invFun u) := by
    calc O2 u = O2 (G.toFun (G.invFun u)) := by rw [G.right_inv u]
      _ = O1 (G.invFun u) := hO (G.invFun u)
  have hv : O2 v = O1 (G.invFun v) := by
    calc O2 v = O2 (G.toFun (G.invFun v)) := by rw [G.right_inv v]
      _ = O1 (G.invFun v) := hO (G.invFun v)
  rw [hu, hv]

/-- Exact metric transport preserves inner products: `M'(G u, G v) = M(u, v)`. -/
theorem metric_transport_preserves_inner {S : Type} (G : Bijection S)
    (M : S → S → Int) (u v : S) :
    transportForm G M (G.toFun u) (G.toFun v) = M u v := by
  unfold transportForm
  rw [G.left_inv u, G.left_inv v]

/-- Unconditional rank/nullity invariance: `ker(O2)` is in exact bijection with `ker(O1)`. -/
theorem kernel_bijection_rank_invariant {S Y : Type} (G : Bijection S)
    (O1 O2 : S → Y) (zeroY : Y) (hO : ∀ u, O2 (G.toFun u) = O1 u) (v : S) :
    O2 (G.toFun v) = zeroY ↔ O1 v = zeroY := by
  rw [hO v]

/-- Generalized Rayleigh numerator and denominator are BOTH identically invariant under consistent transport. -/
theorem generalized_rayleigh_invariant {S : Type} (G : Bijection S)
    (W M : S → S → Int) (v : S) :
    transportForm G W (G.toFun v) (G.toFun v) = W v v ∧
    transportForm G M (G.toFun v) (G.toFun v) = M v v :=
  ⟨metric_transport_preserves_inner G W v v, metric_transport_preserves_inner G M v v⟩

/-- Weak form of generalized eigenpair `(v, λ)`: `∀ u, W(v, u) = λ * M(v, u)`. -/
def IsGenEigenpair {S : Type} (W M : S → S → Int) (v : S) (lam : Int) : Prop :=
  ∀ u : S, W v u = lam * M v u

/-- Conditional Invariance Theorem (Full Space): under consistent metric & Gramian transport,
    `(v, λ)` is a generalized eigenpair of `(W, M)` iff `(G v, λ)` is a generalized eigenpair of `(W', M')`. -/
theorem generalized_eigenvalue_invariant {S : Type} (G : Bijection S)
    (W M : S → S → Int) (v : S) (lam : Int) :
    IsGenEigenpair W M v lam ↔
      IsGenEigenpair (transportForm G W) (transportForm G M) (G.toFun v) lam := by
  constructor
  · intro h u'
    unfold transportForm
    rw [G.left_inv v]
    exact h (G.invFun u')
  · intro h u
    have hu := h (G.toFun u)
    unfold transportForm at hu
    rw [G.left_inv v, G.left_inv u] at hu
    exact hu

/-- Dark-fiber restricted generalized eigenpair on `K = { u | q u = 0 }`. -/
def IsDarkGenEigenpair {S : Type} (W M : S → S → Int) (q : S → Int) (v : S) (lam : Int) : Prop :=
  q v = 0 ∧ ∀ u : S, q u = 0 → W v u = lam * M v u

/-- Conditional Invariance Theorem (Dark Fiber `K = ker q`): restricted generalized eigenvalues
    are strictly invariant under any admissible coordinate change `G` with consistent metric transport. -/
theorem dark_fiber_restricted_generalized_eigenvalue_invariant {S : Type} (G : Bijection S)
    (W M : S → S → Int) (q1 q2 : S → Int) (hq : ∀ u, q2 (G.toFun u) = q1 u)
    (v : S) (lam : Int) :
    IsDarkGenEigenpair W M q1 v lam ↔
      IsDarkGenEigenpair (transportForm G W) (transportForm G M) q2 (G.toFun v) lam := by
  constructor
  · rintro ⟨hv0, heig⟩
    refine ⟨by rw [hq v]; exact hv0, ?_⟩
    intro u' hu'
    have hu_inv : q1 (G.invFun u') = 0 := by
      rw [← hq (G.invFun u'), G.right_inv u']
      exact hu'
    unfold transportForm
    rw [G.left_inv v]
    exact heig (G.invFun u') hu_inv
  · rintro ⟨hv0, heig⟩
    refine ⟨by rw [← hq v]; exact hv0, ?_⟩
    intro u hu
    have hu' : q2 (G.toFun u) = 0 := by rw [hq u]; exact hu
    have hres := heig (G.toFun u) hu'
    unfold transportForm at hres
    rw [G.left_inv v, G.left_inv u] at hres
    exact hres

/-- Non-circular Input-Anchored Metric automatically satisfies consistent metric transport:
    if `E2 = G ∘ E1` and `M_i(u, v) = M_ext(E_i⁻¹ u, E_i⁻¹ v)`, then `M2 = transportForm G M1`. -/
theorem input_anchored_metric_auto_transport {S U : Type}
    (G : Bijection S) (E1_inv E2_inv : S → U) (M_ext : U → U → Int)
    (h_inv_comp : ∀ s, E2_inv s = E1_inv (G.invFun s)) (u v : S) :
    M_ext (E2_inv u) (E2_inv v) = transportForm G (fun a b => M_ext (E1_inv a) (E1_inv b)) u v := by
  unfold transportForm
  rw [h_inv_comp u, h_inv_comp v]

/-- Coordinate-free `M`-ellipsoid containment is strictly covariant under consistent metric transport. -/
theorem ellipsoid_covariant {S : Type} (G : Bijection S)
    (sub : S → S → S) (hlin : ∀ a b, sub (G.toFun a) (G.toFun b) = G.toFun (sub a b))
    (M : S → S → Int) (h0 h : S) (rhoSq : Int) :
    transportForm G M (sub (G.toFun h) (G.toFun h0)) (sub (G.toFun h) (G.toFun h0)) ≤ rhoSq ↔
      M (sub h h0) (sub h h0) ≤ rhoSq := by
  rw [hlin h h0, metric_transport_preserves_inner G M (sub h h0) (sub h h0)]

/-! ## Section 2: Concrete 2×2 Matrix Algebra — Similarity, Congruence & Shear Contrast -/

structure Mat2 where
  a : Int
  b : Int
  c : Int
  d : Int
  deriving DecidableEq, Repr

def Mat2.id : Mat2 := ⟨1, 0, 0, 1⟩
def Mat2.T (M : Mat2) : Mat2 := ⟨M.a, M.c, M.b, M.d⟩
def Mat2.det (M : Mat2) : Int := M.a * M.d - M.b * M.c
def Mat2.tr (M : Mat2) : Int := M.a + M.d

def Mat2.mul (A B : Mat2) : Mat2 :=
  ⟨A.a * B.a + A.b * B.c, A.a * B.b + A.b * B.d,
   A.c * B.a + A.d * B.c, A.c * B.b + A.d * B.d⟩

def Mat2.vec (A : Mat2) (v : Int × Int) : Int × Int :=
  (A.a * v.1 + A.b * v.2, A.c * v.1 + A.d * v.2)

def Mat2.quad (A : Mat2) (v : Int × Int) : Int :=
  v.1 * (A.a * v.1 + A.b * v.2) + v.2 * (A.c * v.1 + A.d * v.2)

def Mat2.add (A B : Mat2) : Mat2 :=
  ⟨A.a + B.a, A.b + B.b, A.c + B.c, A.d + B.d⟩

def Mat2.scale (k : Int) (A : Mat2) : Mat2 :=
  ⟨k * A.a, k * A.b, k * A.c, k * A.d⟩

def vecScale (k : Int) (v : Int × Int) : Int × Int := (k * v.1, k * v.2)

/-- Associativity of 2×2 matrix multiplication. -/
theorem Mat2.mul_assoc (A B C : Mat2) : (A.mul B).mul C = A.mul (B.mul C) := by
  cases A with | mk a1 a2 a3 a4 =>
  cases B with | mk b1 b2 b3 b4 =>
  cases C with | mk c1 c2 c3 c4 =>
  simp only [Mat2.mul]
  congr 1 <;> (simp only [Int.add_mul, Int.mul_add, Int.mul_assoc]; omega)

theorem Mat2.mul_id_right (A : Mat2) : A.mul Mat2.id = A := by
  cases A; simp [Mat2.mul, Mat2.id]

theorem Mat2.mul_id_left (A : Mat2) : Mat2.id.mul A = A := by
  cases A; simp [Mat2.mul, Mat2.id]

theorem Mat2.mul_vec (A B : Mat2) (v : Int × Int) : (A.mul B).vec v = A.vec (B.vec v) := by
  cases A; cases B; cases v
  simp only [Mat2.mul, Mat2.vec]
  apply Prod.ext <;> (simp only [Int.add_mul, Int.mul_add, Int.mul_assoc]; omega)

/-- Exact operator similarity law: if `G * G_inv = I` and `G_inv * G = I`, then
    `(G * M_inv * Gᵀ) * (G_invᵀ * W * G_inv) = G * (M_inv * W) * G_inv`. -/
theorem mat2_operator_similarity (G G_inv M_inv W : Mat2)
    (hgt : G.T.mul G_inv.T = Mat2.id) :
    ((G.mul M_inv).mul G.T).mul ((G_inv.T.mul W).mul G_inv) =
      (G.mul (M_inv.mul W)).mul G_inv := by
  calc
    ((G.mul M_inv).mul G.T).mul ((G_inv.T.mul W).mul G_inv)
        = (G.mul M_inv).mul (G.T.mul ((G_inv.T.mul W).mul G_inv)) := by rw [Mat2.mul_assoc]
    _ = (G.mul M_inv).mul ((G.T.mul (G_inv.T.mul W)).mul G_inv) := by rw [Mat2.mul_assoc G.T]
    _ = (G.mul M_inv).mul (((G.T.mul G_inv.T).mul W).mul G_inv) := by rw [← Mat2.mul_assoc G.T G_inv.T W]
    _ = (G.mul M_inv).mul ((Mat2.id.mul W).mul G_inv) := by rw [hgt]
    _ = (G.mul M_inv).mul (W.mul G_inv) := by rw [Mat2.mul_id_left]
    _ = ((G.mul M_inv).mul W).mul G_inv := by rw [← Mat2.mul_assoc]
    _ = (G.mul (M_inv.mul W)).mul G_inv := by rw [Mat2.mul_assoc G M_inv W]

/-- Concrete separation of ordinary Euclidean eigenvalues vs intrinsic generalized eigenvalues:
    Under unimodular shear `G = [[1, 2], [0, 1]]`, `W = [[1, 0], [0, 0]]` transforms to
    `W' = [[1, -2], [-2, 4]]` whose ordinary Euclidean trace/eigenvalue jumps `1 → 5`,
    while its generalized eigenvalues relative to consistently transported `M' = G⁻ᵀ I_2 G⁻¹`
    remain identically `(1, 0)`! -/
theorem ordinary_eigenvalue_breaks_under_shear_while_generalized_invariant :
    let G : Mat2 := ⟨1, 2, 0, 1⟩
    let G_inv : Mat2 := ⟨1, -2, 0, 1⟩
    let W : Mat2 := ⟨1, 0, 0, 0⟩
    let M : Mat2 := Mat2.id
    let W' := (G_inv.T.mul W).mul G_inv
    let M' := (G_inv.T.mul M).mul G_inv
    G_inv.mul G = Mat2.id ∧
    W.tr = 1 ∧
    W'.tr = 5 ∧
    W'.vec (G.vec (1, 0)) = vecScale 1 (M'.vec (G.vec (1, 0))) ∧
    W'.vec (G.vec (0, 1)) = vecScale 0 (M'.vec (G.vec (0, 1))) := by
  decide

/-! ## Section 3: Bounded Local Nonlinear Enclosure & Multi-Visit Remainder Propagation -/

/-- If linearized gain `lin` and nonlinear gain `nl` satisfy `lin ≤ nl + R` (enclosure radius `R`),
    then `R + tau < lin` certifies strictly positive nonlinear observability `tau < nl`. -/
theorem nonlinear_enclosure_certifies_lower_bound (lin nl R tau : Nat)
    (hencl : lin ≤ nl + R) (hclear : R + tau < lin) :
    tau < nl := by
  omega

/-- Failed Conjecture FC-2: when remainder `R` is at least `lin`, a strictly positive linear
    Gramian gain (`lin = 3 > 0`) cannot exclude zero finite-displacement nonlinear response (`nl = 0`)
    or distinguish it from `nl = 6` — forcing `UNKNOWN`. -/
theorem nonlinear_enclosure_insufficient_allows_zero :
    let lin : Nat := 3
    let R : Nat := 3
    let nl_zero : Nat := 0
    let nl_pos : Nat := 6
    0 < lin ∧
    lin ≤ nl_zero + R ∧ nl_zero ≤ lin + R ∧
    lin ≤ nl_pos + R ∧ nl_pos ≤ lin + R := by
  decide

/-- Multi-visit nonlinear + quantization remainder sequence in integer-scaled arithmetic:
    `r_{t+1} * D ≤ L * r_t + D * q_step` where `q_step` bounds the per-step quadratic + quantization error. -/
def geomSum (L D : Nat) : Nat → Nat
  | 0 => 0
  | t + 1 => L * geomSum L D t + D ^ t

theorem recurrent_nonlinear_error_induction (L D q_step : Nat) (r : Nat → Nat)
    (hr0 : r 0 = 0)
    (hstep : ∀ t, r (t + 1) * D ≤ L * r t + D * q_step) :
    ∀ t : Nat, r t * D ^ t ≤ D * q_step * geomSum L D t
  | 0 => by simp [hr0, geomSum]
  | t + 1 => by
      have ih := recurrent_nonlinear_error_induction L D q_step r hr0 hstep t
      have hs := hstep t
      have hmul1 : (r (t + 1) * D) * D ^ t ≤ (L * r t + D * q_step) * D ^ t :=
        Nat.mul_le_mul_right (D ^ t) hs
      have hmul2 : L * (r t * D ^ t) ≤ L * (D * q_step * geomSum L D t) :=
        Nat.mul_le_mul_left L ih
      have hpow : D ^ (t + 1) = D * D ^ t := by rw [Nat.pow_succ, Nat.mul_comm]
      calc
        r (t + 1) * D ^ (t + 1)
            = (r (t + 1) * D) * D ^ t := by rw [hpow, Nat.mul_assoc]
        _ ≤ (L * r t + D * q_step) * D ^ t := hmul1
        _ = L * (r t * D ^ t) + D * q_step * D ^ t := by rw [Nat.add_mul, Nat.mul_assoc]
        _ ≤ L * (D * q_step * geomSum L D t) + D * q_step * D ^ t :=
              Nat.add_le_add_right hmul2 _
        _ = D * q_step * (L * geomSum L D t + D ^ t) := by
              rw [Nat.mul_add]
              congr 1
              rw [← Nat.mul_assoc L (D * q_step), Nat.mul_comm L (D * q_step), Nat.mul_assoc]
        _ = D * q_step * geomSum L D (t + 1) := rfl

/-! ## Section 4: Mandatory Counterexamples & Preserved Failed Conjectures -/

/-- Counterexample 1 (Inconsistent Metric Transport):
    Transporting `W` by `G = [[1, 2], [0, 1]]` while leaving `M = I_2` untransported breaks the
    generalized eigenvalue `λ = 1` (yields `W'(1, -2) = (5, -10) ≠ (1, -2)`). -/
theorem cx_inconsistent_metric_transport :
    let G_inv : Mat2 := ⟨1, -2, 0, 1⟩
    let W : Mat2 := ⟨1, 0, 0, 0⟩
    let W' := (G_inv.T.mul W).mul G_inv
    let M_untransported : Mat2 := Mat2.id
    W.vec (1, 0) = vecScale 1 (M_untransported.vec (1, 0)) ∧
    W'.vec (1, -2) = vecScale 5 (M_untransported.vec (1, -2)) ∧
    W'.vec (1, -2) ≠ vecScale 1 (M_untransported.vec (1, -2)) := by
  decide

/-- Counterexample 2 (Degenerate Metric — Unbounded Observability Gain):
    PSD metric `M = [[1, 0], [0, 0]]` with `W = [[0, 0], [0, 1]]` has `M(v, v) = 0` and
    `W(v, v) = 1 > 0` on `v = (0, 1)`, so NO finite `λ` satisfies `W(v, v) ≤ λ * M(v, v)`. -/
theorem cx_degenerate_metric_unbounded :
    let M : Mat2 := ⟨1, 0, 0, 0⟩
    let W : Mat2 := ⟨0, 0, 0, 1⟩
    let v : Int × Int := (0, 1)
    M.quad v = 0 ∧ W.quad v = 1 ∧ ∀ lam : Int, ¬ (W.quad v ≤ lam * M.quad v) := by
  refine ⟨by decide, by decide, ?_⟩
  intro lam
  simp [Mat2.quad]

/-- Counterexample 3 (Degenerate Metric — Singular Pencil / Complete Non-Identifiability):
    When `v = (0, 1) ∈ ker M ∩ ker W`, `W v = λ * M v` holds for EVERY integer `λ : Int`,
    making the generalized eigenvalue on `ker M ∩ ker W` completely non-identifiable. -/
theorem cx_degenerate_metric_singular_pencil :
    let M : Mat2 := ⟨1, 0, 0, 0⟩
    let W : Mat2 := ⟨1, 0, 0, 0⟩
    let v : Int × Int := (0, 1)
    v ≠ (0, 0) ∧ ∀ lam : Int, W.vec v = vecScale lam (M.vec v) := by
  refine ⟨by decide, ?_⟩
  intro lam
  simp [Mat2.vec, vecScale]

/-- Counterexample 4 (Failed Conjecture FC-1 — Naive Euclidean Ridge Breaks GL_2 Invariance):
    Adding Euclidean ridge `ε = 1` (`M_reg = M + I_2`) to `M = W = [[1, 0], [0, 0]]` gives
    generalized eigenvalue `1/2` (`2 W v = 1 M_reg v`) in original coordinates, whereas in
    shear coordinates `M'_reg = G⁻ᵀ M G⁻¹ + I_2 = [[2, -2], [-2, 5]]` yields eigenvalue `5/6`
    (`6 W' (1, -2) = 5 M'_reg (1, -2)`), breaking invariance (`1/2 ≠ 5/6`)! -/
theorem cx_fc1_naive_ridge_breaks_invariance :
    let G_inv : Mat2 := ⟨1, -2, 0, 1⟩
    let M : Mat2 := ⟨1, 0, 0, 0⟩
    let W : Mat2 := ⟨1, 0, 0, 0⟩
    let M_reg := M.add Mat2.id
    let W' := (G_inv.T.mul W).mul G_inv
    let M'_reg := ((G_inv.T.mul M).mul G_inv).add Mat2.id
    vecScale 2 (W.vec (1, 0)) = vecScale 1 (M_reg.vec (1, 0)) ∧
    vecScale 6 (W'.vec (1, -2)) = vecScale 5 (M'_reg.vec (1, -2)) ∧
    vecScale 2 (W'.vec (1, -2)) ≠ vecScale 1 (M'_reg.vec (1, -2)) := by
  decide

/-- Counterexample 5 (Failed Conjecture FC-3 — Equal Instantaneous Observation, Different Verified Later Outcome):
    States `hA = (1, 1)` and `hB = (1, -1)` share identical instantaneous readout `q(h) = h.1 = 1`
    and identical self-step readout, yet have strictly positive intrinsic separation
    `M_in(hA - hB) = 4 > 0` and opposite verified signs under a common external cue continuation. -/
def instReadout (h : Int × Int) : Int := h.1
def cueStep (cue : Int) (h : Int × Int) : Int × Int := (h.1 + cue * h.2, h.2)

theorem cx_equal_instant_obs_different_later_outcome :
    let hA : Int × Int := (1, 1)
    let hB : Int × Int := (1, -1)
    let diff : Int × Int := (hA.1 - hB.1, hA.2 - hB.2)
    instReadout hA = instReadout hB ∧
    Mat2.id.quad diff = 4 ∧
    (0 < instReadout (cueStep 2 hA)) ∧
    ¬ (0 < instReadout (cueStep 2 hB)) := by
  decide

/-! ## Section 5: Soundness of Decidable 2×2 Intrinsic Certificate Checker -/

structure Intrinsic2x2Cert where
  G : Mat2
  G_inv : Mat2
  M1 : Mat2
  M2 : Mat2
  W1 : Mat2
  W2 : Mat2
  v1 : Int × Int
  lam : Int
  deriving DecidableEq, Repr

/-- Decidable fail-closed checker verifying:
    (1) `G * G_inv = I` and `G_inv * G = I`,
    (2) `M1` symmetric & strict SPD via Sylvester minors (`a > 0` and `det > 0`),
    (3) consistent transport `Gᵀ * M2 * G = M1` and `Gᵀ * W2 * G = W1`,
    (4) generalized eigenpair `W1 v1 = lam * M1 v1`. -/
def verifyIntrinsic2x2Cert (c : Intrinsic2x2Cert) : Bool :=
  (c.G.mul c.G_inv == Mat2.id) &&
  (c.G_inv.mul c.G == Mat2.id) &&
  (c.M1.b == c.M1.c) &&
  decide (0 < c.M1.a) &&
  decide (0 < c.M1.det) &&
  ((c.G.T.mul c.M2).mul c.G == c.M1) &&
  ((c.G.T.mul c.W2).mul c.G == c.W1) &&
  (c.W1.vec c.v1 == vecScale c.lam (c.M1.vec c.v1))

private theorem vec_eq_of_mul_left_inv (A A_inv : Mat2) (hinv : A_inv.mul A = Mat2.id)
    (x y : Int × Int) (h : A.vec x = A.vec y) : x = y := by
  have h1 : A_inv.vec (A.vec x) = A_inv.vec (A.vec y) := congrArg A_inv.vec h
  rw [← Mat2.mul_vec, ← Mat2.mul_vec, hinv] at h1
  cases x; cases y
  simpa [Mat2.vec, Mat2.id] using h1

private theorem transpose_mul_inv (G G_inv : Mat2) (h : G.mul G_inv = Mat2.id) :
    G_inv.T.mul G.T = Mat2.id := by
  have ha : G.a * G_inv.a + G.b * G_inv.c = 1 := congrArg Mat2.a h
  have hb : G.a * G_inv.b + G.b * G_inv.d = 0 := congrArg Mat2.b h
  have hc : G.c * G_inv.a + G.d * G_inv.c = 0 := congrArg Mat2.c h
  have hd : G.c * G_inv.b + G.d * G_inv.d = 1 := congrArg Mat2.d h
  simp only [Mat2.mul, Mat2.T, Mat2.id]
  congr 1
  · rw [Int.mul_comm G_inv.a G.a, Int.mul_comm G_inv.c G.b]; exact ha
  · rw [Int.mul_comm G_inv.a G.c, Int.mul_comm G_inv.c G.d]; exact hc
  · rw [Int.mul_comm G_inv.b G.a, Int.mul_comm G_inv.d G.b]; exact hb
  · rw [Int.mul_comm G_inv.b G.c, Int.mul_comm G_inv.d G.d]; exact hd

private theorem mat2_vec_scale (A : Mat2) (k : Int) (v : Int × Int) :
    A.vec (vecScale k v) = vecScale k (A.vec v) := by
  cases A; cases v
  simp only [Mat2.vec, vecScale]
  apply Prod.ext <;> simp only [Int.mul_add, Int.mul_left_comm]

/-- Soundness theorem: if `verifyIntrinsic2x2Cert c = true`, then `(G v1, lam)` is guaranteed
    to be a generalized eigenpair of `(W2, M2)`. -/
theorem verifyIntrinsic2x2Cert_sound (c : Intrinsic2x2Cert) (hok : verifyIntrinsic2x2Cert c = true) :
    c.W2.vec (c.G.vec c.v1) = vecScale c.lam (c.M2.vec (c.G.vec c.v1)) := by
  unfold verifyIntrinsic2x2Cert at hok
  simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hok
  obtain ⟨⟨⟨⟨⟨⟨⟨hGGinv, _⟩, _⟩, _⟩, _⟩, hMtr⟩, hWtr⟩, heig⟩ := hok
  have hTinv : c.G_inv.T.mul c.G.T = Mat2.id := transpose_mul_inv c.G c.G_inv hGGinv
  apply vec_eq_of_mul_left_inv c.G.T c.G_inv.T hTinv
  calc
    c.G.T.vec (c.W2.vec (c.G.vec c.v1))
        = ((c.G.T.mul c.W2).mul c.G).vec c.v1 := by rw [Mat2.mul_vec, Mat2.mul_vec]
    _ = c.W1.vec c.v1 := by rw [hWtr]
    _ = vecScale c.lam (c.M1.vec c.v1) := heig
    _ = vecScale c.lam (((c.G.T.mul c.M2).mul c.G).vec c.v1) := by rw [hMtr]
    _ = vecScale c.lam (c.G.T.vec (c.M2.vec (c.G.vec c.v1))) := by rw [Mat2.mul_vec, Mat2.mul_vec]
    _ = c.G.T.vec (vecScale c.lam (c.M2.vec (c.G.vec c.v1))) := (mat2_vec_scale c.G.T c.lam _).symm

#print axioms gramian_transport_law
#print axioms metric_transport_preserves_inner
#print axioms kernel_bijection_rank_invariant
#print axioms generalized_rayleigh_invariant
#print axioms generalized_eigenvalue_invariant
#print axioms dark_fiber_restricted_generalized_eigenvalue_invariant
#print axioms input_anchored_metric_auto_transport
#print axioms ellipsoid_covariant
#print axioms mat2_operator_similarity
#print axioms ordinary_eigenvalue_breaks_under_shear_while_generalized_invariant
#print axioms nonlinear_enclosure_certifies_lower_bound
#print axioms nonlinear_enclosure_insufficient_allows_zero
#print axioms recurrent_nonlinear_error_induction
#print axioms cx_inconsistent_metric_transport
#print axioms cx_degenerate_metric_unbounded
#print axioms cx_degenerate_metric_singular_pencil
#print axioms cx_fc1_naive_ridge_breaks_invariance
#print axioms cx_equal_instant_obs_different_later_outcome
#print axioms verifyIntrinsic2x2Cert_sound

end BPDPKNTGauge02
