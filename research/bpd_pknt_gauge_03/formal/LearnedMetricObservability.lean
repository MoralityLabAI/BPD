/-
  BPD-PKNT-GAUGE-03: Formal Lean 4 Extensions for Learned-Model Metric Qualification

  Extends GAUGE-02 (IntrinsicObservability.lean) to:
    1. Abstract & concrete contravariant output-space observability (no inversion needed),
    2. Supported-subspace factor transport and covariant regularization invariance,
    3. Exact Schur-complement dark-fiber conditional covariance (GL_2-covariant & annihilates C),
    4. Failed Conjecture FC-5: Moore-Penrose pseudoinverse fails GL_2 covariance on rank-1 states,
    5. Ad hoc Euclidean ridge breaks contravariant transport (FC-1 contravariant form),
    6. Failed Conjecture FC-6: unsupported-subspace zero does not preclude arbitrary hidden gain,
    7. Combined finite-sample calibration CI + nonlinear enclosure + decision-margin soundness & UNKNOWN necessity,
    8. Verified decidable 2x2 GAUGE-03 certificate checker.

  Zero sorry. Standard Lean kernel axioms only. Compiles with -DwarningAsError=true.
-/

namespace BPDPKNTGauge03

/-! ## Section 1: Abstract Contravariant Geometry & Supported-Subspace Invariance -/

structure LinIso (V : Type) where
  fwd : V → V
  inv : V → V
  left_inv : ∀ v, inv (fwd v) = v
  right_inv : ∀ v, fwd (inv v) = v

/-- Finite-sum contravariant output-space Gramian entry for calibration deviations `e`,
    weights `w`, and linear readout `O : V -> Int`. -/
def outputGramianSum {V : Type} (O : V → Int) (items : List (Int × V)) : Int :=
  items.foldl (fun acc p => acc + p.1 * (O p.2) * (O p.2)) 0

/-- Transport calibration deviations contravariantly by `G.fwd`. -/
def transportItems {V : Type} (G : LinIso V) (items : List (Int × V)) : List (Int × V) :=
  items.map (fun p => (p.1, G.fwd p.2))

/-- Transport a covariant readout by pullback `O' = O ∘ G.inv`. -/
def transportReadout {V : Type} (G : LinIso V) (O : V → Int) : V → Int :=
  fun v => O (G.inv v)

private theorem foldl_output_eq {V : Type} (G : LinIso V) (O : V → Int) :
    ∀ (items : List (Int × V)) (acc : Int),
      (transportItems G items).foldl
        (fun a p => a + p.1 * (transportReadout G O p.2) * (transportReadout G O p.2)) acc
      = items.foldl (fun a p => a + p.1 * (O p.2) * (O p.2)) acc
  | [], _ => rfl
  | (w, v) :: rest, acc => by
      simp only [transportItems, List.map, List.foldl, transportReadout, G.left_inv]
      exact foldl_output_eq G O rest (acc + w * O v * O v)

/-- Theorem 1 (Abstract Contravariant Output-Space Invariance):
    `O' Sigma' O'^T = O Sigma O^T` entry-for-entry under ANY invertible gauge `G`,
    even when `Sigma` is rank-deficient and has no inverse. -/
theorem contravariant_output_gramian_exact_invariant {V : Type}
    (G : LinIso V) (O : V → Int) (items : List (Int × V)) :
    outputGramianSum (transportReadout G O) (transportItems G items)
      = outputGramianSum O items := by
  exact foldl_output_eq G O items 0

/-- Theorem 2 (Supported-Subspace Factor Transport):
    Factoring `Sigma = E Lambda E^T` on the excited subspace `im(E)` transports as
    `E' = G ∘ E` with exact preservation of every projected readout evaluation `O(E c)`. -/
theorem supported_subspace_factor_transport {V R : Type}
    (G : LinIso V) (E : R → V) (O : V → Int) (c : R) :
    transportReadout G O (G.fwd (E c)) = O (E c) := by
  simp only [transportReadout, G.left_inv]

/-- Theorem 3 (Covariant Regularization Preserves Invariance):
    Linear/convex blend `a * Sigma + b * Ctrl` of two contravariant tensors preserves
    exact GL-invariance for all blend weights `(a, b)`. -/
theorem covariant_regularization_preserves_invariance {V : Type}
    (G : LinIso V) (O : V → Int) (a b : Int)
    (sigmaItems ctrlItems : List (Int × V)) :
    a * outputGramianSum (transportReadout G O) (transportItems G sigmaItems)
      + b * outputGramianSum (transportReadout G O) (transportItems G ctrlItems)
    = a * outputGramianSum O sigmaItems + b * outputGramianSum O ctrlItems := by
  rw [contravariant_output_gramian_exact_invariant,
      contravariant_output_gramian_exact_invariant]

/-! ## Section 2: Concrete 2x2 Matrix Algebra & Exact Schur Dark-Fiber Covariance -/

structure Vec2 where
  x : Int
  y : Int
deriving DecidableEq

structure Mat2 where
  a : Int
  b : Int
  c : Int
  d : Int
deriving DecidableEq

def Mat2.id : Mat2 := ⟨1, 0, 0, 1⟩
def Mat2.zero : Mat2 := ⟨0, 0, 0, 0⟩
def Mat2.tr (M : Mat2) : Mat2 := ⟨M.a, M.c, M.b, M.d⟩

def Mat2.mul (A B : Mat2) : Mat2 :=
  ⟨A.a * B.a + A.b * B.c, A.a * B.b + A.b * B.d,
   A.c * B.a + A.d * B.c, A.c * B.b + A.d * B.d⟩

def Mat2.scale (k : Int) (A : Mat2) : Mat2 :=
  ⟨k * A.a, k * A.b, k * A.c, k * A.d⟩

def Mat2.add (A B : Mat2) : Mat2 :=
  ⟨A.a + B.a, A.b + B.b, A.c + B.c, A.d + B.d⟩

def Mat2.sub (A B : Mat2) : Mat2 :=
  ⟨A.a - B.a, A.b - B.b, A.c - B.c, A.d - B.d⟩

def Mat2.mulVec (A : Mat2) (v : Vec2) : Vec2 :=
  ⟨A.a * v.x + A.b * v.y, A.c * v.x + A.d * v.y⟩

def Vec2.dot (u v : Vec2) : Int := u.x * v.x + u.y * v.y

def Vec2.outer (u v : Vec2) : Mat2 :=
  ⟨u.x * v.x, u.x * v.y, u.y * v.x, u.y * v.y⟩

/-- Row-vector pullback `r' = r G^{-1}` stored as column `Vec2` (`(G^{-1})^T r`). -/
def pullRow (Ginv : Mat2) (r : Vec2) : Vec2 :=
  Mat2.mulVec (Mat2.tr Ginv) r

/-- Contravariant tensor transport `Sigma' = G Sigma G^T`. -/
def pushSigma (G Sigma : Mat2) : Mat2 :=
  Mat2.mul (Mat2.mul G Sigma) (Mat2.tr G)

/-- Scalar quadratic form `r^T Sigma r`. -/
def quadForm (r : Vec2) (Sigma : Mat2) : Int :=
  Vec2.dot r (Mat2.mulVec Sigma r)

/-- Exact cleared-denominator Schur conditional covariance on `ker(C)`:
    `schurTilde(Sigma, C) = (C Sigma C^T) * Sigma - (Sigma C^T)(Sigma C^T)^T`.
    When `C Sigma C^T > 0`, dividing by `C Sigma C^T` yields the exact Schur complement
    `Sigma_{|C} = Sigma - Sigma C^T (C Sigma C^T)^{-1} C Sigma`. -/
def schurTilde (Sigma : Mat2) (C : Vec2) : Mat2 :=
  let v := quadForm C Sigma
  let sc := Mat2.mulVec Sigma C
  Mat2.sub (Mat2.scale v Sigma) (Vec2.outer sc sc)

private theorem mat2_assoc (A B C : Mat2) :
    Mat2.mul (Mat2.mul A B) C = Mat2.mul A (Mat2.mul B C) := by
  cases A; cases B; cases C
  simp only [Mat2.mul]
  congr 1 <;> grind

private theorem mat2_mulVec_assoc (A B : Mat2) (v : Vec2) :
    Mat2.mulVec A (Mat2.mulVec B v) = Mat2.mulVec (Mat2.mul A B) v := by
  cases A; cases B; cases v
  simp only [Mat2.mulVec, Mat2.mul]
  congr 1 <;> grind

private theorem mat2_id_mulVec (v : Vec2) : Mat2.mulVec Mat2.id v = v := by
  cases v
  simp only [Mat2.id, Mat2.mulVec, Int.one_mul, Int.zero_mul, Int.add_zero, Int.zero_add]

private theorem vec2_dot_mulVec_tr (A : Mat2) (u v : Vec2) :
    Vec2.dot (Mat2.mulVec (Mat2.tr A) u) v = Vec2.dot u (Mat2.mulVec A v) := by
  cases A; cases u; cases v
  simp only [Vec2.dot, Mat2.mulVec, Mat2.tr]
  grind

private theorem mat2_tr_mul (A B : Mat2) :
    Mat2.tr (Mat2.mul A B) = Mat2.mul (Mat2.tr B) (Mat2.tr A) := by
  cases A; cases B
  simp only [Mat2.tr, Mat2.mul]
  congr 1 <;> grind

private theorem mat2_tr_id : Mat2.tr Mat2.id = Mat2.id := rfl

private theorem mat2_mul_id (A : Mat2) : Mat2.mul A Mat2.id = A := by
  cases A
  simp only [Mat2.mul, Mat2.id, Int.mul_one, Int.mul_zero, Int.add_zero, Int.zero_add]

private theorem mat2_id_mul (A : Mat2) : Mat2.mul Mat2.id A = A := by
  cases A
  simp only [Mat2.mul, Mat2.id, Int.one_mul, Int.zero_mul, Int.add_zero, Int.zero_add]

private theorem mat2_scale_mul (k : Int) (A B : Mat2) :
    Mat2.mul (Mat2.scale k A) B = Mat2.scale k (Mat2.mul A B) := by
  cases A; cases B; simp only [Mat2.scale, Mat2.mul]; congr 1 <;> grind

private theorem mat2_mul_scale (k : Int) (A B : Mat2) :
    Mat2.mul A (Mat2.scale k B) = Mat2.scale k (Mat2.mul A B) := by
  cases A; cases B; simp only [Mat2.scale, Mat2.mul]; congr 1 <;> grind

private theorem mat2_sub_mul (A B C : Mat2) :
    Mat2.mul (Mat2.sub A B) C = Mat2.sub (Mat2.mul A C) (Mat2.mul B C) := by
  cases A; cases B; cases C; simp only [Mat2.sub, Mat2.mul]; congr 1 <;> grind

private theorem mat2_mul_sub (A B C : Mat2) :
    Mat2.mul A (Mat2.sub B C) = Mat2.sub (Mat2.mul A B) (Mat2.mul A C) := by
  cases A; cases B; cases C; simp only [Mat2.sub, Mat2.mul]; congr 1 <;> grind

private theorem push_outer (G : Mat2) (u : Vec2) :
    pushSigma G (Vec2.outer u u) = Vec2.outer (Mat2.mulVec G u) (Mat2.mulVec G u) := by
  cases G; cases u
  simp only [pushSigma, Vec2.outer, Mat2.mul, Mat2.tr, Mat2.mulVec]
  congr 1 <;> grind

/-- Theorem 4 (Exact 2x2 Contravariant Output Variance Invariance):
    `(r G^{-1}) (G Sigma G^T) (r G^{-1})^T = r Sigma r^T` for ANY `Sigma` (rank 0, 1, or 2). -/
theorem mat2_contravariant_quadForm_invariant
    (G Ginv Sigma : Mat2)
    (hleft : Mat2.mul Ginv G = Mat2.id)
    (r : Vec2) :
    quadForm (pullRow Ginv r) (pushSigma G Sigma) = quadForm r Sigma := by
  unfold quadForm pullRow pushSigma
  rw [vec2_dot_mulVec_tr, mat2_mulVec_assoc, mat2_mulVec_assoc]
  have htr : Mat2.mul (Mat2.tr G) (Mat2.tr Ginv) = Mat2.id := by
    rw [← mat2_tr_mul, hleft, mat2_tr_id]
  have hmat :
      Mat2.mul (Mat2.mul (Mat2.mul Ginv (Mat2.mul G Sigma)) (Mat2.tr G)) (Mat2.tr Ginv)
      = Sigma := by
    rw [← mat2_assoc Ginv G Sigma, hleft, mat2_id_mul, mat2_assoc, htr, mat2_mul_id]
  have hrew :
      Mat2.mul (Mat2.mul Ginv (Mat2.mul (Mat2.mul G Sigma) (Mat2.tr G))) (Mat2.tr Ginv)
      = Sigma := by
    rw [← mat2_assoc Ginv (Mat2.mul G Sigma) (Mat2.tr G)]
    exact hmat
  rw [hrew]

/-- Theorem 5 (Schur Conditional Covariance Annihilates Instantaneous Readout `C`):
    For symmetric `Sigma`, `schurTilde(Sigma, C) * C = 0`, meaning `im(Sigma_{|C}) ⊆ ker(C)`
    (every excited mode of the Schur conditional covariance lies strictly inside the dark fiber). -/
theorem schur_conditional_cov_annihilates_C_2x2 (Sigma : Mat2) (hsym : Sigma.b = Sigma.c) (C : Vec2) :
    Mat2.mulVec (schurTilde Sigma C) C = ⟨0, 0⟩ := by
  cases Sigma; cases C
  simp only at hsym
  subst hsym
  simp only [schurTilde, quadForm, Vec2.dot, Vec2.outer, Mat2.mulVec, Mat2.scale, Mat2.sub]
  congr 1 <;> grind

/-- Theorem 6 (Exact GL_2 Covariance of Schur Dark-Fiber Conditional Covariance):
    `schurTilde(G Sigma G^T, C G^{-1}) = G * schurTilde(Sigma, C) * G^T` for ANY `Sigma`
    (full-rank OR rank-deficient!). -/
theorem schur_conditional_cov_covariant_2x2
    (G Ginv Sigma : Mat2)
    (hleft : Mat2.mul Ginv G = Mat2.id)
    (C : Vec2) :
    schurTilde (pushSigma G Sigma) (pullRow Ginv C)
      = pushSigma G (schurTilde Sigma C) := by
  unfold schurTilde
  rw [mat2_contravariant_quadForm_invariant G Ginv Sigma hleft C]
  have htr : Mat2.mul (Mat2.tr G) (Mat2.tr Ginv) = Mat2.id := by
    rw [← mat2_tr_mul, hleft, mat2_tr_id]
  have hsc :
      Mat2.mulVec (pushSigma G Sigma) (pullRow Ginv C)
      = Mat2.mulVec G (Mat2.mulVec Sigma C) := by
    unfold pushSigma pullRow
    rw [mat2_mulVec_assoc, mat2_mulVec_assoc, mat2_assoc, htr, mat2_mul_id, ← mat2_mulVec_assoc]
  rw [hsc]
  unfold pushSigma
  rw [mat2_mul_sub, mat2_sub_mul, mat2_mul_scale, mat2_scale_mul]
  have ho :
      Mat2.mul (Mat2.mul G (Vec2.outer (Mat2.mulVec Sigma C) (Mat2.mulVec Sigma C))) (Mat2.tr G)
      = Vec2.outer (Mat2.mulVec G (Mat2.mulVec Sigma C)) (Mat2.mulVec G (Mat2.mulVec Sigma C)) := by
    exact push_outer G (Mat2.mulVec Sigma C)
  rw [ho]

/-- Theorem 7 (Exact GL_2 Invariance of Delayed Dark-Fiber Observability via Schur Complement):
    `O_del' * schurTilde(Sigma', C') * O_del'^T = O_del * schurTilde(Sigma, C) * O_del^T`. -/
theorem schur_dark_observability_invariant_2x2
    (G Ginv Sigma : Mat2)
    (hleft : Mat2.mul Ginv G = Mat2.id)
    (C O_del : Vec2) :
    quadForm (pullRow Ginv O_del) (schurTilde (pushSigma G Sigma) (pullRow Ginv C))
      = quadForm O_del (schurTilde Sigma C) := by
  rw [schur_conditional_cov_covariant_2x2 G Ginv Sigma hleft C]
  exact mat2_contravariant_quadForm_invariant G Ginv (schurTilde Sigma C) hleft O_del

/-! ## Section 3: Formal Counterexamples (FC-5, Ad Hoc Ridge, FC-6) -/

/-- Theorem 8 (Failed Conjecture FC-5 — Moore-Penrose Pseudoinverse Breaks GL_2 Covariance):
    For rank-1 `Sigma = e_1 e_1^T` and unimodular shear `G = [[1, 0], [1, 1]]`:
    - `Sigma' = G Sigma G^T = [[1, 1], [1, 1]]`,
    - Its exact scaled Moore-Penrose pseudoinverse (`4 * (Sigma')^+ = [[1, 1], [1, 1]]`)
      satisfies all four Penrose axioms (cleared by factor 4),
    - Yet `4 * (Sigma')^+ ≠ 4 * (G^{-T} Sigma^+ G^{-1})`!
    Thus replacing `Sigma^{-1}` with `Sigma^+` violates the GL_2 geometric contract. -/
theorem cx_fc5_moore_penrose_not_gl_covariant :
    let Sigma : Mat2 := ⟨1, 0, 0, 0⟩
    let SigmaPinv : Mat2 := ⟨1, 0, 0, 0⟩
    let G : Mat2 := ⟨1, 0, 1, 1⟩
    let Ginv : Mat2 := ⟨1, 0, -1, 1⟩
    let Sigma' := pushSigma G Sigma
    let fourSigma'Pinv : Mat2 := ⟨1, 1, 1, 1⟩
    let transportedPinv := Mat2.mul (Mat2.mul (Mat2.tr Ginv) SigmaPinv) Ginv
    -- G is invertible
    Mat2.mul G Ginv = Mat2.id
    ∧ Mat2.mul Ginv G = Mat2.id
    -- Penrose axiom 1 (cleared denom 4): Sigma' * (4 * Sigma'^+) * Sigma' = 4 * Sigma'
    ∧ Mat2.mul (Mat2.mul Sigma' fourSigma'Pinv) Sigma' = Mat2.scale 4 Sigma'
    -- Penrose axiom 2 (cleared denom 16): (4*P) * Sigma' * (4*P) = 4 * (4*P)
    ∧ Mat2.mul (Mat2.mul fourSigma'Pinv Sigma') fourSigma'Pinv = Mat2.scale 4 fourSigma'Pinv
    -- Penrose axioms 3 & 4: symmetry of Sigma'*P and P*Sigma'
    ∧ Mat2.tr (Mat2.mul Sigma' fourSigma'Pinv) = Mat2.mul Sigma' fourSigma'Pinv
    ∧ Mat2.tr (Mat2.mul fourSigma'Pinv Sigma') = Mat2.mul fourSigma'Pinv Sigma'
    -- Yet Moore-Penrose pseudoinverse does NOT match covariant transport!
    ∧ fourSigma'Pinv ≠ Mat2.scale 4 transportedPinv := by
  decide

/-- Theorem 9 (Ad Hoc Euclidean Ridge Breaks Contravariant Transport):
    For any nonzero ridge `eps ≠ 0` and shear `G = [[1, 1], [0, 1]]`,
    `G (Sigma + eps * I) G^T ≠ G Sigma G^T + eps * I`. -/
theorem cx_ad_hoc_euclidean_ridge_breaks_contravariant_transport (Sigma : Mat2) (eps : Int) (heps : eps ≠ 0) :
    let G : Mat2 := ⟨1, 1, 0, 1⟩
    pushSigma G (Mat2.add Sigma (Mat2.scale eps Mat2.id))
      ≠ Mat2.add (pushSigma G Sigma) (Mat2.scale eps Mat2.id) := by
  intro G heq
  cases Sigma
  simp only [G, pushSigma, Mat2.add, Mat2.scale, Mat2.id, Mat2.mul, Mat2.tr] at heq
  injection heq with ha hb hc hd
  omega

/-- Theorem 10 (Failed Conjecture FC-6 — Unsupported Direction Allows Arbitrary Hidden Gain):
    For rank-1 calibration covariance `Sigma = e_1 e_1^T` and readout `O = (0, K)`,
    the supported-subspace observable variance `O Sigma O^T = 0` identically,
    yet the uncalibrated perturbation `v = e_2 ∉ im(Sigma)` produces readout `K`
    for arbitrarily large `K`. -/
theorem cx_fc6_unsupported_direction_arbitrary_hidden_gain (K : Int) :
    let Sigma : Mat2 := ⟨1, 0, 0, 0⟩
    let O : Vec2 := ⟨0, K⟩
    let v : Vec2 := ⟨0, 1⟩
    quadForm O Sigma = 0 ∧ Vec2.dot O v = K := by
  simp only [quadForm, Vec2.dot, Mat2.mulVec]
  constructor <;> omega

/-! ## Section 4: Combined Finite-Sample Calibration CI + Nonlinear Enclosure & Margin Soundness -/

/-- Theorem 11 (Combined Calibration CI + Nonlinear Enclosure Soundness):
    If `|g_true - g_hat| <= delta_cal` and `|g_nl - g_true| <= delta_nl`,
    then certifying `g_hat - delta_cal - delta_nl > tau` strictly proves `g_nl > tau`. -/
theorem calibration_plus_nonlinear_ci_sound
    (g_hat g_true g_nl delta_cal delta_nl tau : Int)
    (hcal : g_hat - g_true ≤ delta_cal)
    (hnl : g_true - g_nl ≤ delta_nl)
    (hcert : g_hat - delta_cal - delta_nl > tau) :
    g_nl > tau := by
  omega

/-- Theorem 12 (Insufficiency Forces Calibrated UNKNOWN):
    Whenever `delta_cal + delta_nl >= g_hat >= 0` with `delta_cal >= 0` and `delta_nl >= 0`,
    there exist admissible `g_true >= 0` and `g_nl = 0` satisfying both error bounds —
    so certifying positive observability would be unsound; `UNKNOWN` is mandatory. -/
theorem calibration_plus_nonlinear_ci_insufficient_allows_zero
    (g_hat delta_cal delta_nl : Int)
    (hg : g_hat ≥ 0)
    (hc : delta_cal ≥ 0)
    (hn : delta_nl ≥ 0)
    (hinsuff : delta_cal + delta_nl ≥ g_hat) :
    ∃ g_true : Int,
      g_true ≥ 0
      ∧ g_hat - g_true ≤ delta_cal
      ∧ g_true - g_hat ≤ delta_cal
      ∧ g_true - 0 ≤ delta_nl := by
  refine ⟨if g_hat ≤ delta_cal then 0 else g_hat - delta_cal, ?_, ?_, ?_, ?_⟩ <;> split <;> omega

/-- Theorem 13 (Decision-Margin CI Soundness):
    If true logit `z_true` differs from nominal logit `z_hat` by at most `err_cal + err_nl`,
    and `z_hat > err_cal + err_nl` (positive margin clearance), then `z_true > 0` (no sign flip). -/
theorem decision_margin_ci_sound
    (z_hat z_true err_cal err_nl : Int)
    (herr : z_hat - z_true ≤ err_cal + err_nl)
    (hclear : z_hat > err_cal + err_nl) :
    z_true > 0 := by
  omega

/-- Theorem 14 (Margin Crossing Admits Sign Flip — Forces UNKNOWN_MARGIN_UNRESOLVED):
    Whenever `err_cal + err_nl >= z_hat >= 0`, `z_true = 0` (or `-1` if strictly larger)
    is admissible within the uncertainty envelope. -/
theorem decision_margin_ci_crossing_allows_flip
    (z_hat err_cal err_nl : Int)
    (hz : z_hat ≥ 0)
    (hcross : err_cal + err_nl ≥ z_hat) :
    ∃ z_true : Int, z_true ≤ 0 ∧ z_hat - z_true ≤ err_cal + err_nl ∧ z_true - z_hat ≤ err_cal + err_nl := by
  exact ⟨0, Int.le_refl 0, by omega, by omega⟩

/-! ## Section 5: Verified Decidable 2x2 GAUGE-03 Certificate Checker -/

structure Gauge03Cert2x2 where
  G : Mat2
  Ginv : Mat2
  Sigma1 : Mat2
  Sigma2 : Mat2
  C1 : Vec2
  C2 : Vec2
  O1 : Vec2
  O2 : Vec2
  g_hat : Int
  delta_cal : Int
  delta_nl : Int
  tau : Int
  leakage : Int
  leakage_tol : Int

def verifyGauge03Cert2x2 (cert : Gauge03Cert2x2) : Bool :=
  decide (Mat2.mul cert.Ginv cert.G = Mat2.id)
  && decide (Mat2.mul cert.G cert.Ginv = Mat2.id)
  && decide (cert.Sigma1.b = cert.Sigma1.c)
  && decide (cert.Sigma2 = pushSigma cert.G cert.Sigma1)
  && decide (cert.C2 = pullRow cert.Ginv cert.C1)
  && decide (cert.O2 = pullRow cert.Ginv cert.O1)
  && decide (cert.leakage ≤ cert.leakage_tol)
  && decide (cert.g_hat - cert.delta_cal - cert.delta_nl > cert.tau)

/-- Theorem 15 (Soundness of Decidable GAUGE-03 2x2 Checker):
    Passing `verifyGauge03Cert2x2` guarantees exact Schur dark-fiber observability invariance
    across `(C1, O1, Sigma1) -> (C2, O2, Sigma2)`, bounded leakage, AND positive certified
    lower bound exceeding `tau` for any `g_nl` within `(delta_cal, delta_nl)`. -/
theorem verifyGauge03Cert2x2_sound (cert : Gauge03Cert2x2)
    (hok : verifyGauge03Cert2x2 cert = true) :
    quadForm cert.O2 (schurTilde cert.Sigma2 cert.C2)
      = quadForm cert.O1 (schurTilde cert.Sigma1 cert.C1)
    ∧ Mat2.mulVec (schurTilde cert.Sigma1 cert.C1) cert.C1 = ⟨0, 0⟩
    ∧ cert.leakage ≤ cert.leakage_tol
    ∧ ∀ g_true g_nl : Int,
        cert.g_hat - g_true ≤ cert.delta_cal →
        g_true - g_nl ≤ cert.delta_nl →
        g_nl > cert.tau := by
  unfold verifyGauge03Cert2x2 at hok
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hok
  rcases hok with ⟨⟨⟨⟨⟨⟨⟨hleft, _hright⟩, hsym⟩, hS2⟩, hC2⟩, hO2⟩, hleak⟩, hcert⟩
  refine ⟨?_, ?_, hleak, ?_⟩
  · rw [hO2, hS2, hC2]
    exact schur_dark_observability_invariant_2x2 cert.G cert.Ginv cert.Sigma1 hleft cert.C1 cert.O1
  · exact schur_conditional_cov_annihilates_C_2x2 cert.Sigma1 hsym cert.C1
  · intro g_true g_nl hcal hnl
    exact calibration_plus_nonlinear_ci_sound cert.g_hat g_true g_nl cert.delta_cal cert.delta_nl cert.tau hcal hnl hcert

/-! ## Axiom Audit (zero sorryAx; standard Lean kernel axioms only) -/

#print axioms contravariant_output_gramian_exact_invariant
#print axioms supported_subspace_factor_transport
#print axioms covariant_regularization_preserves_invariance
#print axioms mat2_contravariant_quadForm_invariant
#print axioms schur_conditional_cov_annihilates_C_2x2
#print axioms schur_conditional_cov_covariant_2x2
#print axioms schur_dark_observability_invariant_2x2
#print axioms cx_fc5_moore_penrose_not_gl_covariant
#print axioms cx_ad_hoc_euclidean_ridge_breaks_contravariant_transport
#print axioms cx_fc6_unsupported_direction_arbitrary_hidden_gain
#print axioms calibration_plus_nonlinear_ci_sound
#print axioms calibration_plus_nonlinear_ci_insufficient_allows_zero
#print axioms decision_margin_ci_sound
#print axioms decision_margin_ci_crossing_allows_flip
#print axioms verifyGauge03Cert2x2_sound

end BPDPKNTGauge03
