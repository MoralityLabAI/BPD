/-
  POSITRON-01: Mathematical Foundations of Learned Bidirectional Interpretability

  Pure Lean 4.35.0 formalization (no external Mathlib dependencies, zero `sorry`,
  zero custom axioms, verified with `-DwarningAsError=true`).

  Grounded in committed BPD foundations:
    - BLC-22 @ 7aa7e7d60e1a580189b1ce409b761715c1e5711e (forward-backward adjoint duality & BLC limits)
    - BAE-01 (Dark Fibers K_s = ker Dq(s), Euclidean MSE vs behavioral distortion, trajectory fidelity)
    - GAUGE-05 @ 6352667aa22181283794f6631d0a584fad0ed58f (MAM-01 non-compensatory floors)
    - NietzscheKey @ d48c5360d06aa4918cc0512cb1929973fbf70de4 (perspectival transition atlas, UNKNOWN abstention)

  Proved Theorems:
    1. `exact_adjoint_conservation`:
       For all `M : Mat2`, `v lam : Vec2`,
         `dot lam (mulVec M v) = dot (mulVec (transpose M) lam) v`.
    2. `multi_step_adjoint_conservation` & `k_step_adjoint_conservation`:
       Two-step and arbitrary `k`-step recurrent forward-tangent vs backward-costate
       exact inner-product conservation ("electron-positron" duality).
    3. `conservation_does_not_imply_reversibility`:
       Explicit witness `M = diag(1, 0)` satisfies exact adjoint conservation universally,
       yet collides `(0, 1)` and `(0, 0)` (not injective, no left inverse).
    4. `conservation_and_reversibility_do_not_imply_semantic_preservation`:
       Explicit orthogonal witness `M = diag(1, -1)` satisfies exact adjoint conservation,
       exact invertibility (`M^T M = I`, `M M^T = I`), zero reconstruction error, and
       Euclidean isometry, yet breaks semantic preservation relative to an identity
       semantic transition `T_sem`.
    5. `approx_reversibility_does_not_imply_semantic_preservation`:
       Constructive family parameterized by any absolute tolerance `eps >= 1` and relative
       precision factor `K >= 1`, achieving uniform reconstruction defect `<= 1 <= eps`
       and relative MSE `< 1 / K`, yet flipping semantic transition labels.
    6. `perfect_reconstruction_coexists_with_wrong_causal_attribution` &
       `lower_euclidean_mse_strictly_worse_causal_attribution`:
       (a) An observer with exact 0 static reconstruction error and 0 observational readout
           error on the observational manifold can still have strictly inverted causal
           perturbation attribution and spurious nonzero attribution along a dark fiber.
       (b) When dark-fiber nuisance variance dominates Euclidean energy, a rank-1 Euclidean
           observer achieves strictly smaller Euclidean reconstruction error (`1 < 100`)
           than a rank-1 causal observer, yet incurs strictly worse causal perturbation
           attribution (`1 > 0`, while the causal observer achieves exact `0` error for
           every perturbation).
    7. `commuting_bidirectional_consistency_certificate` (+ companion necessity lemmas
       `dark_fiber_kills_adjoint_witness`, `geom_invariance_alone_does_not_certify`,
       `abstention_outside_support`):
       Positive conditional certificate specifying the exact hypotheses (calibrated support
       domain with UNKNOWN abstention, non-compensatory calibration gate, adjoint pullback
       with non-degeneracy outside `ker(Dq)` and linearization margin, and commuting
       semantic diagram) under which a partial chart `pi` plus backward adjoint witness
       `lam` jointly certify a grounded, sign-faithful semantic transition.
-/

namespace Positron01

/-! ## Section 1: Exact Finite-Dimensional Linear Algebra on `Vec2` and `Mat2` -/

/-- Exact 2D integer vector representing latent tangents, states, or costates. -/
structure Vec2 where
  x : Int
  y : Int
deriving DecidableEq, Repr

/-- Exact 2x2 integer matrix `[[a, b], [c, d]]` representing a linearized transition Jacobian. -/
structure Mat2 where
  a : Int
  b : Int
  c : Int
  d : Int
deriving DecidableEq, Repr

/-- Zero vector in `Vec2`. -/
def Vec2.zero : Vec2 := ⟨0, 0⟩

/-- Vector addition in `Vec2`. -/
def Vec2.add (u v : Vec2) : Vec2 :=
  ⟨u.x + v.x, u.y + v.y⟩

/-- Vector subtraction in `Vec2`. -/
def Vec2.sub (u v : Vec2) : Vec2 :=
  ⟨u.x - v.x, u.y - v.y⟩

/-- Standard Euclidean inner product `⟨u, v⟩ = u.x * v.x + u.y * v.y`. -/
def dot (u v : Vec2) : Int :=
  u.x * v.x + u.y * v.y

/-- Squared Euclidean norm `‖v‖₂² = ⟨v, v⟩`. -/
def normSq (v : Vec2) : Int :=
  dot v v

/-- Squared Euclidean distance `‖u - v‖₂²`. -/
def distSq (u v : Vec2) : Int :=
  normSq (Vec2.sub u v)

/-- Matrix-vector product `M v`. -/
def mulVec (M : Mat2) (v : Vec2) : Vec2 :=
  ⟨M.a * v.x + M.b * v.y, M.c * v.x + M.d * v.y⟩

/-- Matrix transpose `M^T`. -/
def transpose (M : Mat2) : Mat2 :=
  ⟨M.a, M.c, M.b, M.d⟩

/-- Matrix-matrix product `A B`. -/
def mulMat (A B : Mat2) : Mat2 :=
  ⟨A.a * B.a + A.b * B.c, A.a * B.b + A.b * B.d,
   A.c * B.a + A.d * B.c, A.c * B.b + A.d * B.d⟩

/-- 2x2 identity matrix `I`. -/
def Mat2.id : Mat2 := ⟨1, 0, 0, 1⟩

/-- 2x2 diagonal matrix `diag(d1, d2)`. -/
def Mat2.diag (d1 d2 : Int) : Mat2 := ⟨d1, 0, 0, d2⟩

/-- Forward composition of a finite list of linear transitions `[M₁, ..., Mₖ]` on tangent `v`. -/
def forwardChain : List Mat2 → Vec2 → Vec2
  | [], v => v
  | M :: rest, v => forwardChain rest (mulVec M v)

/-- Backward adjoint pullback of a costate `lam` through `[M₁, ..., Mₖ]` in reverse order:
    `M₁^T (M₂^T (... (Mₖ^T lam)))`. -/
def backwardChain : List Mat2 → Vec2 → Vec2
  | [], lam => lam
  | M :: rest, lam => mulVec (transpose M) (backwardChain rest lam)

/-! ## Section 2: Theorem 1 & Theorem 2 — Exact Adjoint Conservation -/

/-- **Theorem 1 (`exact_adjoint_conservation`):**
    For every `M : Mat2` and all `v lam : Vec2`, the forward pushforward `M v` and
    backward adjoint pullback `M^T lam` preserve the inner product identically:
      `⟨lam, M v⟩ = ⟨M^T lam, v⟩`. -/
theorem exact_adjoint_conservation (M : Mat2) (v lam : Vec2) :
    dot lam (mulVec M v) = dot (mulVec (transpose M) lam) v := by
  simp only [dot, mulVec, transpose]
  rw [Int.mul_add, Int.mul_add, Int.add_mul, Int.add_mul]
  have h1 : lam.x * (M.a * v.x) = M.a * lam.x * v.x := by
    rw [← Int.mul_assoc, Int.mul_comm lam.x M.a]
  have h2 : lam.x * (M.b * v.y) = M.b * lam.x * v.y := by
    rw [← Int.mul_assoc, Int.mul_comm lam.x M.b]
  have h3 : lam.y * (M.c * v.x) = M.c * lam.y * v.x := by
    rw [← Int.mul_assoc, Int.mul_comm lam.y M.c]
  have h4 : lam.y * (M.d * v.y) = M.d * lam.y * v.y := by
    rw [← Int.mul_assoc, Int.mul_comm lam.y M.d]
  rw [h1, h2, h3, h4]
  omega

/-- **Theorem 2 (`multi_step_adjoint_conservation`):**
    Two-step recurrent composition of forward tangent propagation `v₂ = M₂ (M₁ v₀)`
    and backward costate pullback `λ₀ = M₁^T (M₂^T λ₂)` satisfies exact inner-product
    conservation ("electron-positron" duality):
      `⟨lam, M₂ (M₁ v)⟩ = ⟨M₁^T (M₂^T lam), v⟩`. -/
theorem multi_step_adjoint_conservation (M1 M2 : Mat2) (v lam : Vec2) :
    dot lam (mulVec M2 (mulVec M1 v)) =
    dot (mulVec (transpose M1) (mulVec (transpose M2) lam)) v := by
  rw [exact_adjoint_conservation M2 (mulVec M1 v) lam]
  rw [exact_adjoint_conservation M1 v (mulVec (transpose M2) lam)]

/-- **Theorem 2b (`k_step_adjoint_conservation`):**
    Arbitrary finite-depth `k`-step recurrent composition satisfies exact forward-tangent
    vs backward-costate inner-product conservation:
      `⟨lam, forwardChain Ms v⟩ = ⟨backwardChain Ms lam, v⟩`. -/
theorem k_step_adjoint_conservation (Ms : List Mat2) (v lam : Vec2) :
    dot lam (forwardChain Ms v) = dot (backwardChain Ms lam) v := by
  induction Ms generalizing v with
  | nil =>
    rfl
  | cons M rest ih =>
    simp only [forwardChain, backwardChain]
    rw [ih (mulVec M v)]
    exact exact_adjoint_conservation M v (backwardChain rest lam)

/-! ## Section 3: Theorem 3 — Exact Adjoint Conservation Does Not Imply Reversibility -/

/-- Injectivity of a state map on `Vec2`. -/
def IsInjective (f : Vec2 → Vec2) : Prop :=
  ∀ u v : Vec2, f u = f v → u = v

/-- Existence of an exact linear left inverse `L M = I`. -/
def HasLeftInverse (M : Mat2) : Prop :=
  ∃ L : Mat2, mulMat L M = Mat2.id

/-- Explicit singular projection witness `M = diag(1, 0)`. -/
def diag10 : Mat2 := Mat2.diag 1 0

/-- **Theorem 3 (`conservation_does_not_imply_reversibility`):**
    The singular projection `M = diag(1, 0)` satisfies exact adjoint conservation
    universally for all `v, lam : Vec2`, yet destroys information along the second
    coordinate: `mulVec M ⟨0, 1⟩ = mulVec M ⟨0, 0⟩` with `⟨0, 1⟩ ≠ ⟨0, 0⟩`, so `M` is
    neither injective nor left-invertible (not reversible). -/
theorem conservation_does_not_imply_reversibility :
    ∃ M : Mat2,
      (∀ v lam : Vec2, dot lam (mulVec M v) = dot (mulVec (transpose M) lam) v) ∧
      mulVec M ⟨0, 1⟩ = mulVec M ⟨0, 0⟩ ∧
      (⟨0, 1⟩ : Vec2) ≠ ⟨0, 0⟩ ∧
      ¬ IsInjective (mulVec M) ∧
      ¬ HasLeftInverse M := by
  refine ⟨diag10, ?_, ?_, ?_, ?_, ?_⟩
  · intro v lam
    exact exact_adjoint_conservation diag10 v lam
  · decide
  · decide
  · intro hinj
    have hEq : mulVec diag10 ⟨0, 1⟩ = mulVec diag10 ⟨0, 0⟩ := by decide
    have hne : (⟨0, 1⟩ : Vec2) ≠ ⟨0, 0⟩ := by decide
    exact hne (hinj ⟨0, 1⟩ ⟨0, 0⟩ hEq)
  · rintro ⟨L, hLM⟩
    have hEntry : (mulMat L diag10).d = Mat2.id.d := congrArg Mat2.d hLM
    simp [mulMat, diag10, Mat2.diag, Mat2.id] at hEntry

/-! ## Section 4: Theorem 4 — Conservation AND Exact Reversibility Do Not Imply Semantic Preservation -/

/-- Explicit orthogonal reflection witness `M = diag(1, -1)`. -/
def diag1m1 : Mat2 := Mat2.diag 1 (-1)

/-- **Theorem 4 (`conservation_and_reversibility_do_not_imply_semantic_preservation`):**
    The orthogonal reflection `M = diag(1, -1)` satisfies:
      1. Exact adjoint conservation universally (`⟨lam, M v⟩ = ⟨M^T lam, v⟩`),
      2. Exact orthogonality & invertibility (`M^T M = I` and `M M^T = I`),
      3. Exact zero reconstruction error for every state (`distSq (M^T (M h)) h = 0`),
      4. Exact Euclidean isometry (`⟨M u, M v⟩ = ⟨u, v⟩`),
    yet strictly breaks semantic preservation relative to an identity semantic transition
    `T_sem = id` on the semantic observer `sem h := decide (0 < h.y)`:
      `sem (mulVec M ⟨1, 1⟩) ≠ T_sem (sem ⟨1, 1⟩)`. -/
theorem conservation_and_reversibility_do_not_imply_semantic_preservation :
    ∃ (M : Mat2) (sem : Vec2 → Bool) (T_sem : Bool → Bool) (h : Vec2),
      (∀ v lam : Vec2, dot lam (mulVec M v) = dot (mulVec (transpose M) lam) v) ∧
      mulMat (transpose M) M = Mat2.id ∧
      mulMat M (transpose M) = Mat2.id ∧
      (∀ x : Vec2, distSq (mulVec (transpose M) (mulVec M x)) x = 0) ∧
      (∀ u v : Vec2, dot (mulVec M u) (mulVec M v) = dot u v) ∧
      (∀ b : Bool, T_sem b = b) ∧
      sem (mulVec M h) ≠ T_sem (sem h) := by
  refine ⟨diag1m1, (fun x => decide (0 < x.y)), id, ⟨1, 1⟩, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro v lam
    exact exact_adjoint_conservation diag1m1 v lam
  · decide
  · decide
  · intro x
    simp only [distSq, normSq, dot, Vec2.sub, mulVec, transpose, diag1m1, Mat2.diag]
    omega
  · intro u v
    simp only [dot, mulVec, diag1m1, Mat2.diag]
    have hx : (1 * u.x + 0 * u.y) * (1 * v.x + 0 * v.y) = u.x * v.x := by
      simp
    have hy : (0 * u.x + -1 * u.y) * (0 * v.x + -1 * v.y) = u.y * v.y := by
      simp [Int.neg_mul_neg]
    rw [hx, hy]
  · intro b
    rfl
  · decide

/-! ## Section 5: Theorem 5 — Approximate Reversibility Does Not Imply Semantic Preservation -/

/-- **Theorem 5 (`approx_reversibility_does_not_imply_semantic_preservation`):**
    For EVERY positive squared-error budget `eps >= 1` and EVERY relative precision
    denominator `K >= 1`, there exist a state `h`, a forward transition `Phi`, an
    approximate inverse `inv`, a semantic observer `sem`, and an identity canonical
    semantic transition `T_sem = id` such that:
      1. Uniform bounded reconstruction defect everywhere:
           `∀ x, distSq (inv (Phi x)) x ≤ eps` (in fact `= 1`),
      2. Arbitrarily small relative reconstruction defect at `h` (`NMSE < 1 / K`):
           `K * distSq (inv (Phi h)) h < normSq h`,
      3. Yet BOTH `Phi h` and the reconstructed state `inv (Phi h)` flip the semantic
         transition label relative to `T_sem (sem h)`.

    This formalizes why a tiny perturbation orthogonal to the dark fiber near a
    decision margin (`BAE-01` Proposition 1) breaks semantic preservation despite
    arbitrarily small Euclidean reconstruction error. -/
theorem approx_reversibility_does_not_imply_semantic_preservation
    (eps K : Int) (heps : 1 ≤ eps) (hK : 1 ≤ K) :
    ∃ (Phi inv : Vec2 → Vec2) (sem : Vec2 → Bool) (T_sem : Bool → Bool) (h : Vec2),
      (∀ x : Vec2, distSq (inv (Phi x)) x ≤ eps) ∧
      K * distSq (inv (Phi h)) h < normSq h ∧
      (∀ b : Bool, T_sem b = b) ∧
      sem (Phi h) ≠ T_sem (sem h) ∧
      sem (inv (Phi h)) ≠ T_sem (sem h) := by
  let Phi : Vec2 → Vec2 := fun x => ⟨x.x - 1, x.y⟩
  let inv : Vec2 → Vec2 := fun x => x
  let sem : Vec2 → Bool := fun x => decide (0 ≤ x.x)
  let h : Vec2 := ⟨0, K + 1⟩
  refine ⟨Phi, inv, sem, id, h, ?_, ?_, ?_, ?_, ?_⟩
  · intro x
    have hd : distSq (inv (Phi x)) x = 1 := by
      simp only [distSq, normSq, dot, Vec2.sub, inv, Phi]
      have hx : x.x - 1 - x.x = -1 := by omega
      have hy : x.y - x.y = 0 := by omega
      rw [hx, hy]
      decide
    rw [hd]
    exact heps
  · have hd : distSq (inv (Phi h)) h = 1 := by
      simp only [distSq, normSq, dot, Vec2.sub, inv, Phi, h]
      have hy : K + 1 - (K + 1) = 0 := by omega
      rw [hy]
      decide
    have hn : normSq h = (K + 1) * (K + 1) := by
      simp only [normSq, dot, h]
      omega
    rw [hd, hn]
    have hsq : K * K ≥ K := by
      have h1 : K * 1 ≤ K * K := Int.mul_le_mul_of_nonneg_left hK (by omega)
      omega
    have hexp : (K + 1) * (K + 1) = K * K + 2 * K + 1 := by
      rw [Int.add_mul, Int.mul_add, Int.mul_add]
      omega
    omega
  · intro b
    rfl
  · simp [Phi, sem, h]
  · simp [Phi, inv, sem, h]

/-! ## Section 6: Theorem 6 — Perfect / Lower Static Reconstruction Error Coexists With Wrong Causal Attribution -/

/-- Interventional causal effect of perturbation `δ` on readout `q` at base state `h`:
    `Δq(h; δ) = q(h + δ) - q(h)`. -/
def causalEffect (q : Vec2 → Int) (h δ : Vec2) : Int :=
  q (Vec2.add h δ) - q h

/-- Squared attribution error between an attributed causal effect `attr` and true `causalEffect`. -/
def causalAttrErrSq (trueEff attrEff : Int) : Int :=
  (attrEff - trueEff) * (attrEff - trueEff)

/-- **Theorem 6a (`perfect_reconstruction_coexists_with_wrong_causal_attribution`):**
    Consider the behavioral readout `q(h) = h.x`, whose dark fiber is
    `K = ker(Dq) = {δ | δ.x = 0}` (spanned by `δ_dark = ⟨0, 1⟩`).
    There exist an observer with:
      1. Exact ZERO static Euclidean reconstruction error everywhere (`∀ h, distSq (reconst h) h = 0`),
      2. Exact ZERO observational readout error on the observational manifold `{h | h.x = h.y}`
         (`q_obs h = q h`),
    yet whose causal perturbation attribution is:
      3. Strictly INVERTED in sign on a causal intervention `δ_causal = ⟨1, 0⟩`
         (`trueEff = +1`, `attrEff = -1`, `trueEff * attrEff < 0`, error `4 > 0`), AND
      4. Spuriously NONZERO on a pure dark-fiber perturbation `δ_dark = ⟨0, 1⟩` whose true
         causal effect is `0` (`trueEff = 0`, `attrEff = +2 ≠ 0`). -/
theorem perfect_reconstruction_coexists_with_wrong_causal_attribution :
    ∃ (q q_obs : Vec2 → Int) (reconst : Vec2 → Vec2) (δ_causal δ_dark : Vec2),
      (∀ h : Vec2, distSq (reconst h) h = 0) ∧
      (∀ h : Vec2, h.x = h.y → q_obs h = q h) ∧
      (∀ h : Vec2, causalEffect q h δ_dark = 0) ∧
      (∀ h : Vec2,
        causalEffect q h δ_causal * causalEffect q_obs h δ_causal < 0 ∧
        0 < causalAttrErrSq (causalEffect q h δ_causal) (causalEffect q_obs h δ_causal)) ∧
      (∀ h : Vec2,
        causalEffect q_obs h δ_dark ≠ 0 ∧
        0 < causalAttrErrSq (causalEffect q h δ_dark) (causalEffect q_obs h δ_dark)) := by
  let q : Vec2 → Int := fun h => h.x
  let q_obs : Vec2 → Int := fun h => 2 * h.y - h.x
  let reconst : Vec2 → Vec2 := fun h => h
  let δ_causal : Vec2 := ⟨1, 0⟩
  let δ_dark : Vec2 := ⟨0, 1⟩
  refine ⟨q, q_obs, reconst, δ_causal, δ_dark, ?_, ?_, ?_, ?_, ?_⟩
  · intro h
    simp only [distSq, normSq, dot, Vec2.sub, reconst]
    have hx : h.x - h.x = 0 := by omega
    have hy : h.y - h.y = 0 := by omega
    rw [hx, hy]
    decide
  · intro h hdiag
    simp only [q, q_obs]
    omega
  · intro h
    simp only [causalEffect, q, Vec2.add, δ_dark]
    omega
  · intro h
    have h1 : causalEffect q h δ_causal = 1 := by
      simp only [causalEffect, q, Vec2.add, δ_causal]; omega
    have h2 : causalEffect q_obs h δ_causal = -1 := by
      simp only [causalEffect, q_obs, Vec2.add, δ_causal]; omega
    rw [h1, h2]
    exact ⟨by decide, by decide⟩
  · intro h
    have h1 : causalEffect q h δ_dark = 0 := by
      simp only [causalEffect, q, Vec2.add, δ_dark]; omega
    have h2 : causalEffect q_obs h δ_dark = 2 := by
      simp only [causalEffect, q_obs, Vec2.add, δ_dark]; omega
    rw [h1, h2]
    exact ⟨by decide, by decide⟩

/-- **Theorem 6b (`lower_euclidean_mse_strictly_worse_causal_attribution`):**
    Equal-capacity rank-1 bottleneck comparison when dark-fiber nuisance dominates Euclidean
    variance (`h = ⟨1, 10⟩`, readout `q(v) = v.x`, dark fiber `span{⟨0, 1⟩}`):
      - `P_euclid = diag(0, 1)` (captures high-variance dark-fiber axis `y`) achieves
        100x smaller static Euclidean reconstruction error than `P_causal = diag(1, 0)`:
          `distSq (mulVec P_euclid h) h = 1 < 100 = distSq (mulVec P_causal h) h`.
      - Yet `P_causal` achieves exact ZERO causal attribution error for EVERY perturbation
        `δ : Vec2`, while `P_euclid` incurs strictly positive causal attribution error on
        the causal perturbation `δ_causal = ⟨1, 0⟩` (`0 < 1`). -/
theorem lower_euclidean_mse_strictly_worse_causal_attribution :
    ∃ (q : Vec2 → Int) (P_euclid P_causal : Mat2) (h δ_causal : Vec2),
      distSq (mulVec P_euclid h) h < distSq (mulVec P_causal h) h ∧
      (∀ δ : Vec2,
        causalAttrErrSq
          (causalEffect q h δ)
          (causalEffect (fun v => q (mulVec P_causal v)) h δ) = 0) ∧
      causalAttrErrSq
        (causalEffect q h δ_causal)
        (causalEffect (fun v => q (mulVec P_causal v)) h δ_causal) <
      causalAttrErrSq
        (causalEffect q h δ_causal)
        (causalEffect (fun v => q (mulVec P_euclid v)) h δ_causal) := by
  let q : Vec2 → Int := fun v => v.x
  let P_euclid : Mat2 := Mat2.diag 0 1
  let P_causal : Mat2 := Mat2.diag 1 0
  let h : Vec2 := ⟨1, 10⟩
  let δ_causal : Vec2 := ⟨1, 0⟩
  refine ⟨q, P_euclid, P_causal, h, δ_causal, ?_, ?_, ?_⟩
  · decide
  · intro δ
    simp only [causalAttrErrSq, causalEffect, q, mulVec, Vec2.add, P_causal, Mat2.diag, h]
    have heq : 1 * (1 + δ.x) + 0 * (10 + δ.y) - (1 * 1 + 0 * 10) - (1 + δ.x - 1) = 0 := by omega
    rw [heq]
    decide
  · decide

/-! ## Section 7: Theorem 7 — Positive Conditional Bidirectional Consistency Certificate -/

/-- Non-compensatory multi-axis calibration & reliability gate (GAUGE-05 / MAM-01):
    Geometric/rewrite invariance alone can NEVER override a behavioral reliability or
    calibration failure. -/
structure CalibrationGate where
  geom_invariance_ok : Prop
  reliability_floor_ok : Prop
  calibration_floor_ok : Prop

/-- A `CalibrationGate` passes iff ALL three non-compensatory floors hold simultaneously. -/
def CalibrationGate.passed (g : CalibrationGate) : Prop :=
  g.geom_invariance_ok ∧ g.reliability_floor_ok ∧ g.calibration_floor_ok

/-- Membership in the local dark fiber `K = ker(Dq)` for a linear readout covector `w_q`. -/
def InDarkFiber (w_q : Vec2) (v : Vec2) : Prop :=
  dot w_q v = 0

/-- Certified outcome bundled by `commuting_bidirectional_consistency_certificate`:
    combines partial-chart semantic commutation (non-`UNKNOWN`), exact adjoint pullback
    dark-fiber clearance, sign-faithful post-transition behavioral sensitivity, and
    non-compensatory calibration gate clearance. -/
structure SemanticTransitionCertificate
    {S : Type}
    (Phi : Vec2 → Vec2) (T_o : S → S)
    (pi_r pi_next : Vec2 → Option S)
    (Supp_next : Vec2 → Prop)
    (M : Mat2) (w_q lam : Vec2)
    (h δ : Vec2) (actualDelta : Int)
    (cal : CalibrationGate) where
  pre_state : S
  pre_grounded : pi_r h = some pre_state
  post_in_support : Supp_next (Phi h)
  abstain_outside : ∀ y : Vec2, ¬ Supp_next y → pi_next y = none
  commutes : pi_next (Phi h) = some (T_o pre_state)
  adjoint_identity : dot lam δ = dot w_q (mulVec M δ)
  adjoint_nondegenerate : dot lam δ ≠ 0
  behavioral_nonzero : actualDelta ≠ 0
  sign_faithful_pos : 0 < dot lam δ → 0 < actualDelta
  sign_faithful_neg : dot lam δ < 0 → actualDelta < 0
  gate_cleared : cal.passed

/-- **Theorem 7 (`commuting_bidirectional_consistency_certificate`):**
    Positive conditional theorem establishing WHEN a partial semantic chart pair
    `(pi_r, pi_next)` plus a backward adjoint witness `lam` yields a valid
    semantic-transition certificate.

    Explicitly required hypotheses:
      1. **Support domain & `UNKNOWN` abstention (`h_supp_h`, `h_supp_fwd`, `h_supp_dom`,
         `h_abstain`):** `h` lies in calibrated support `Supp_r`, `Phi` preserves support
         into `Supp_next`, `pi_r` is grounded on `Supp_r`, and `pi_next` abstains (`none` =
         `UNKNOWN`) outside `Supp_next`.
      2. **Non-compensatory calibration (`h_cal`):** All floors of `cal` (geometric
         invariance, behavioral reliability, and calibration) pass simultaneously.
      3. **Exact backward adjoint pullback + non-degeneracy outside `ker(Dq)` + calibrated
         local linearization margin (`h_adj`, `h_nondeg`, `h_lin_eq`, `h_lin_margin`):**
         `lam = M^T w_q`, the pushed tangent `M δ` lies strictly outside the dark fiber
         `ker(Dq)`, and the linearization remainder satisfies `|rem| < |⟨lam, δ⟩|`.
      4. **Commuting semantic diagram on calibrated support (`h_comm`):**
         `pi_next (Phi x) = some (T_o s)` whenever `Supp_r x` and `pi_r x = some s`.

    Under (1)–(4), `(pi_r, pi_next, lam)` certifies a grounded commuting transition
    `pi_next (Phi h) = some (T_o s)` (never `UNKNOWN`), dark-fiber clearance
    `⟨lam, δ⟩ ≠ 0`, exact sign-faithful post-transition behavioral shift `actualDelta`,
    and non-compensatory calibration clearance. -/
theorem commuting_bidirectional_consistency_certificate
    {S : Type}
    (Phi : Vec2 → Vec2) (T_o : S → S)
    (pi_r pi_next : Vec2 → Option S)
    (Supp_r Supp_next : Vec2 → Prop)
    (M : Mat2) (w_q lam : Vec2)
    (h δ : Vec2) (actualDelta rem : Int)
    (cal : CalibrationGate)
    -- (1) Calibrated support domain & UNKNOWN abstention outside support
    (h_supp_h : Supp_r h)
    (h_supp_fwd : ∀ x : Vec2, Supp_r x → Supp_next (Phi x))
    (h_supp_dom : ∀ x : Vec2, Supp_r x → ∃ s : S, pi_r x = some s)
    (h_abstain : ∀ y : Vec2, ¬ Supp_next y → pi_next y = none)
    -- (2) Non-compensatory calibration & reliability gate
    (h_cal : cal.passed)
    -- (3) Backward adjoint pullback, non-degeneracy outside ker(Dq), and linearization margin
    (h_adj : lam = mulVec (transpose M) w_q)
    (h_nondeg : ¬ InDarkFiber w_q (mulVec M δ))
    (h_lin_eq : actualDelta = dot w_q (mulVec M δ) + rem)
    (h_lin_margin : Int.natAbs rem < Int.natAbs (dot lam δ))
    -- (4) Commuting semantic diagram on calibrated support
    (h_comm : ∀ (x : Vec2) (s : S), Supp_r x → pi_r x = some s → pi_next (Phi x) = some (T_o s)) :
    Nonempty (SemanticTransitionCertificate Phi T_o pi_r pi_next Supp_next M w_q lam h δ actualDelta cal) := by
  rcases h_supp_dom h h_supp_h with ⟨s, hs⟩
  have hpost_supp : Supp_next (Phi h) := h_supp_fwd h h_supp_h
  have hcomm_h : pi_next (Phi h) = some (T_o s) := h_comm h s h_supp_h hs
  have hadj_id : dot lam δ = dot w_q (mulVec M δ) := by
    rw [h_adj]
    exact (exact_adjoint_conservation M δ w_q).symm
  have hlam_nz : dot lam δ ≠ 0 := by
    rw [hadj_id]
    exact h_nondeg
  have hdelta_eq : actualDelta = dot lam δ + rem := by
    rw [h_lin_eq, ← hadj_id]
  have hsign_pos : 0 < dot lam δ → 0 < actualDelta := by
    intro hpos
    rw [hdelta_eq]
    omega
  have hsign_neg : dot lam δ < 0 → actualDelta < 0 := by
    intro hneg
    rw [hdelta_eq]
    omega
  have hdelta_nz : actualDelta ≠ 0 := by
    have hcases : 0 < dot lam δ ∨ dot lam δ < 0 := by omega
    rcases hcases with hpos | hneg
    · have := hsign_pos hpos; omega
    · have := hsign_neg hneg; omega
  exact ⟨{
    pre_state := s
    pre_grounded := hs
    post_in_support := hpost_supp
    abstain_outside := h_abstain
    commutes := hcomm_h
    adjoint_identity := hadj_id
    adjoint_nondegenerate := hlam_nz
    behavioral_nonzero := hdelta_nz
    sign_faithful_pos := hsign_pos
    sign_faithful_neg := hsign_neg
    gate_cleared := h_cal
  }⟩

/-- **Necessity Lemma 7a (`dark_fiber_kills_adjoint_witness`):**
    If the pushed forward tangent `M δ` lies inside the dark fiber `K = ker(Dq)`,
    then the backward adjoint pullback witness `lam = M^T w_q` vanishes identically
    on `δ` (`dot lam δ = 0`). Thus non-degeneracy outside `ker(Dq)` is strictly
    necessary for the backward witness to certify sensitivity. -/
theorem dark_fiber_kills_adjoint_witness
    (M : Mat2) (w_q lam δ : Vec2)
    (h_adj : lam = mulVec (transpose M) w_q)
    (h_dark : InDarkFiber w_q (mulVec M δ)) :
    dot lam δ = 0 := by
  rw [h_adj, ← exact_adjoint_conservation M δ w_q]
  exact h_dark

/-- **Necessity Lemma 7b (`geom_invariance_alone_does_not_certify`):**
    Non-compensatory floor enforcement (GAUGE-05 / MAM-01): even when geometric/rewrite
    invariance holds (`geom_invariance_ok`), failure of either the behavioral reliability
    floor or the calibration floor blocks the calibration gate (`¬ cal.passed`). -/
theorem geom_invariance_alone_does_not_certify
    (cal : CalibrationGate)
    (_h_geom : cal.geom_invariance_ok)
    (h_fail : ¬ cal.reliability_floor_ok ∨ ¬ cal.calibration_floor_ok) :
    ¬ cal.passed := by
  intro hpass
  rcases hpass with ⟨_, hrel, hcal⟩
  rcases h_fail with hnorel | hnocal
  · exact hnorel hrel
  · exact hnocal hcal

/-- **Necessity Lemma 7c (`abstention_outside_support`):**
    Explicit `UNKNOWN` (`none`) abstention discipline (NietzscheKey): any state outside
    calibrated support `Supp_next` yields `pi_next y = none` rather than a fabricated
    semantic state. -/
theorem abstention_outside_support
    {S : Type} (pi_next : Vec2 → Option S) (Supp_next : Vec2 → Prop)
    (h_abstain : ∀ y : Vec2, ¬ Supp_next y → pi_next y = none)
    (y : Vec2) (hout : ¬ Supp_next y) :
    pi_next y = none :=
  h_abstain y hout

/-! ## Section 8: Kernel Axiom Audits -/

#print axioms exact_adjoint_conservation
#print axioms multi_step_adjoint_conservation
#print axioms k_step_adjoint_conservation
#print axioms conservation_does_not_imply_reversibility
#print axioms conservation_and_reversibility_do_not_imply_semantic_preservation
#print axioms approx_reversibility_does_not_imply_semantic_preservation
#print axioms perfect_reconstruction_coexists_with_wrong_causal_attribution
#print axioms lower_euclidean_mse_strictly_worse_causal_attribution
#print axioms commuting_bidirectional_consistency_certificate
#print axioms dark_fiber_kills_adjoint_witness
#print axioms geom_invariance_alone_does_not_certify
#print axioms abstention_outside_support

end Positron01
