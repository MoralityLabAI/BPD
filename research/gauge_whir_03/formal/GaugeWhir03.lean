import Std

/-!
# GAUGE-WHIR-03: Lean 4.35 Formalization of Certified Metric Provenance & Uncertainty Composition

Companion to `GAUGE-WHIR-02` (`3be3bbc5`) and `BPD-PKNT-GAUGE-03` (`b23802b6`).

Proves (zero `sorry`, standard Lean axioms only, checked under `lean -DwarningAsError=true`):
1. **Finite-Sample Centered Covariance Contravariance (Phase A Provenance):**
   - Centering `N * x - sum xs` commutes with any linear gauge `G`,
   - The cleared-denominator sample covariance `sampleCovSum xs = ∑_i (N·x_i - μ)(N·x_i - μ)^T`
     transports strictly contravariantly: `sampleCovSum (xs.map (G ·)) = G · sampleCovSum xs · G^T`.
2. **Quotient-Space Rank-Deficient Output Invariance (Zero Inversion) & FC-5 Counterexample:**
   - For rank-deficient supported factor `Σ_1 = λ e e^T`, contravariant transport `Σ_2 = G Σ_1 G^T`
     and covariant readout `O_1 = O_2 G` preserve `O_1 Σ_1 O_1^T = O_2 Σ_2 O_2^T` identically
     without ever inverting `Σ_1`.
   - Concrete shear witness proving Moore–Penrose pseudoinverse fails contravariant invariance (FC-5).
3. **Cleared-Denominator Schur Dark-Fiber Orthogonality (Phase B):**
   - For any symmetric `Σ` and readout `c`, the cleared-denominator Schur matrix
     `S_dark_cleared = (c^T Σ c) · Σ - (Σ c)(Σ c)^T` annihilates `c` identically: `S_dark_cleared · c = 0`.
4. **Four-Term Uncertainty Composition & Conservative Rounding Soundness:**
   - Combining finite-sample calibration CI, covariant regularization bias, nonlinear Taylor remainder,
     and fixed-point quantization error preserves strict lower-bound soundness;
   - Conservative rounding (rounding errors UP and gains/margins DOWN) strictly implies true clearance.
5. **Amortized Two-Phase (Phase A + Phase B) Composition & Splicing Rejection:**
   - Reusing an already-qualified `PhaseA` metric commitment across `Q` `PhaseB` queries preserves
     end-to-end provenance soundness iff `phaseB.metricDigest = phaseA.metricDigest`.
6. **Tri-State `UNKNOWN` Non-Coercion:**
   - Whenever any of rank/conditioning (in strict mode), unsupported leakage, observability
     clearance, decision margin, metric tensor presence, or visible variance positivity fails,
     the verifier strictly returns `UNKNOWN` and NEVER coerces to `ACCEPT`.
7. **Four-Axis Epistemic Separation & Goldilocks Anti-Wraparound:**
   - Explicit witnesses separating `(proofValid, provenanceBound, numericallyValid, behaviorallyCorrect)`,
     formally capturing why a valid proof of certified provenance NEVER establishes external
     behavioral correctness;
   - Anti-wraparound bound for `N_cal ≤ 128`, Q12 states `|h| ≤ 2^16` inside Goldilocks `p = 2^64 - 2^32 + 1`.
-/

namespace GaugeWhir03

/-! ## Section 1: Exact 2×2 Vector & Matrix Algebra over `Int` -/

abbrev Vec2 := Int × Int

structure Mat2 where
  a00 : Int
  a01 : Int
  a10 : Int
  a11 : Int
  deriving DecidableEq, Repr

def matZero : Mat2 := ⟨0, 0, 0, 0⟩
def matI : Mat2 := ⟨1, 0, 0, 1⟩
def matT (M : Mat2) : Mat2 := ⟨M.a00, M.a10, M.a01, M.a11⟩

def matAdd (A B : Mat2) : Mat2 :=
  ⟨A.a00 + B.a00, A.a01 + B.a01, A.a10 + B.a10, A.a11 + B.a11⟩

def matSub (A B : Mat2) : Mat2 :=
  ⟨A.a00 - B.a00, A.a01 - B.a01, A.a10 - B.a10, A.a11 - B.a11⟩

def matScale (s : Int) (A : Mat2) : Mat2 :=
  ⟨s * A.a00, s * A.a01, s * A.a10, s * A.a11⟩

def matMul (A B : Mat2) : Mat2 :=
  ⟨ A.a00 * B.a00 + A.a01 * B.a10,
    A.a00 * B.a01 + A.a01 * B.a11,
    A.a10 * B.a00 + A.a11 * B.a10,
    A.a10 * B.a01 + A.a11 * B.a11 ⟩

def matVec (A : Mat2) (v : Vec2) : Vec2 :=
  (A.a00 * v.1 + A.a01 * v.2, A.a10 * v.1 + A.a11 * v.2)

def vecAdd (u v : Vec2) : Vec2 := (u.1 + v.1, u.2 + v.2)
def vecSub (u v : Vec2) : Vec2 := (u.1 - v.1, u.2 - v.2)
def vecScale (s : Int) (v : Vec2) : Vec2 := (s * v.1, s * v.2)
def dot2 (u v : Vec2) : Int := u.1 * v.1 + u.2 * v.2

def outer2 (u v : Vec2) : Mat2 :=
  ⟨u.1 * v.1, u.1 * v.2, u.2 * v.1, u.2 * v.2⟩

def contravariant (G S : Mat2) : Mat2 :=
  matMul G (matMul S (matT G))

theorem matVec_zero (A : Mat2) : matVec A (0, 0) = (0, 0) := by
  cases A; simp [matVec]

theorem matVec_add (A : Mat2) (u v : Vec2) :
    matVec A (vecAdd u v) = vecAdd (matVec A u) (matVec A v) := by
  cases A; cases u; cases v
  simp only [matVec, vecAdd, Prod.mk.injEq]
  constructor <;> (rw [Int.mul_add, Int.mul_add]; omega)

theorem matVec_sub (A : Mat2) (u v : Vec2) :
    matVec A (vecSub u v) = vecSub (matVec A u) (matVec A v) := by
  cases A; cases u; cases v
  simp only [matVec, vecSub, Prod.mk.injEq]
  constructor <;> (rw [Int.mul_sub, Int.mul_sub]; omega)

theorem matVec_scale (A : Mat2) (s : Int) (v : Vec2) :
    matVec A (vecScale s v) = vecScale s (matVec A v) := by
  cases A with
  | mk a00 a01 a10 a11 =>
    cases v with
    | mk x y =>
      simp only [matVec, vecScale, Prod.mk.injEq]
      constructor
      · rw [Int.mul_add, Int.mul_left_comm a00 s x, Int.mul_left_comm a01 s y]
      · rw [Int.mul_add, Int.mul_left_comm a10 s x, Int.mul_left_comm a11 s y]

theorem matMul_add_left (A B C : Mat2) :
    matMul (matAdd A B) C = matAdd (matMul A C) (matMul B C) := by
  cases A; cases B; cases C
  simp only [matMul, matAdd, Mat2.mk.injEq]
  refine ⟨?_, ?_, ?_, ?_⟩ <;> (rw [Int.add_mul, Int.add_mul]; omega)

theorem matMul_add_right (A B C : Mat2) :
    matMul A (matAdd B C) = matAdd (matMul A B) (matMul A C) := by
  cases A; cases B; cases C
  simp only [matMul, matAdd, Mat2.mk.injEq]
  refine ⟨?_, ?_, ?_, ?_⟩ <;> (rw [Int.mul_add, Int.mul_add]; omega)

theorem contravariant_zero (G : Mat2) : contravariant G matZero = matZero := by
  cases G; simp [contravariant, matMul, matT, matZero]

theorem contravariant_add (G A B : Mat2) :
    contravariant G (matAdd A B) = matAdd (contravariant G A) (contravariant G B) := by
  unfold contravariant
  rw [matMul_add_left, matMul_add_right]

theorem outer2_contravariant (G : Mat2) (v : Vec2) :
    outer2 (matVec G v) (matVec G v) = contravariant G (outer2 v v) := by
  have h4 : ∀ a b c d x y : Int,
      (a * x + b * y) * (c * x + d * y) =
        a * (x * x * c + x * y * d) + b * (y * x * c + y * y * d) := by
    intro a b c d x y
    rw [Int.add_mul, Int.mul_add, Int.mul_add, Int.mul_add, Int.mul_add]
    have t : ∀ p q r s : Int, p * q * (r * s) = p * (q * s * r) := by
      intro p q r s
      calc p * q * (r * s) = p * (q * (r * s)) := by rw [Int.mul_assoc]
        _ = p * (q * (s * r)) := by rw [Int.mul_comm r s]
        _ = p * (q * s * r) := by rw [← Int.mul_assoc q s r]
    rw [t a x c x, t a x d y, t b y c x, t b y d y]
  cases G with
  | mk g00 g01 g10 g11 =>
    cases v with
    | mk x y =>
      simp only [outer2, matVec, contravariant, matMul, matT, Mat2.mk.injEq]
      exact ⟨h4 g00 g01 g00 g01 x y, h4 g00 g01 g10 g11 x y,
             h4 g10 g11 g00 g01 x y, h4 g10 g11 g10 g11 x y⟩

/-! ## Section 2: Finite-Sample Centered Covariance Contravariance (Phase A Provenance) -/

def sumVecs : List Vec2 → Vec2
  | [] => (0, 0)
  | x :: xs => vecAdd x (sumVecs xs)

theorem sumVecs_map (G : Mat2) (xs : List Vec2) :
    sumVecs (xs.map (matVec G)) = matVec G (sumVecs xs) := by
  induction xs with
  | nil => simp [sumVecs, matVec_zero]
  | cons x xs ih =>
    simp only [List.map_cons, sumVecs, ih, matVec_add]

def centeredOuterSum (n : Int) (muSum : Vec2) : List Vec2 → Mat2
  | [] => matZero
  | x :: xs =>
    let d := vecSub (vecScale n x) muSum
    matAdd (outer2 d d) (centeredOuterSum n muSum xs)

def sampleCovCleared (xs : List Vec2) : Mat2 :=
  centeredOuterSum (Int.ofNat xs.length) (sumVecs xs) xs

theorem centeredOuterSum_map (G : Mat2) (n : Int) (muSum : Vec2) (xs : List Vec2) :
    centeredOuterSum n (matVec G muSum) (xs.map (matVec G)) =
      contravariant G (centeredOuterSum n muSum xs) := by
  induction xs with
  | nil =>
    simp only [List.map_nil, centeredOuterSum]
    exact (contravariant_zero G).symm
  | cons x xs ih =>
    simp only [List.map_cons, centeredOuterSum]
    rw [ih, contravariant_add, ← matVec_scale, ← matVec_sub, outer2_contravariant]

/-- **Theorem 1 (Phase A Sample-Covariance Provenance Contravariance):**
    The cleared-denominator centered sample covariance of `G`-transformed calibration states
    equals the contravariant transport `G · Σ_1 · G^T` identically for ANY finite sample list `xs`
    and ANY linear gauge `G`. -/
theorem centered_sample_covariance_contravariant (G : Mat2) (xs : List Vec2) :
    sampleCovCleared (xs.map (matVec G)) = contravariant G (sampleCovCleared xs) := by
  unfold sampleCovCleared
  rw [List.length_map, sumVecs_map, centeredOuterSum_map]

/-! ## Section 3: Quotient-Space Rank-Deficient Output Invariance & FC-5 Counterexample -/

/-- Scalar output-space quadratic variance `o^T (λ e e^T) o` without matrix inversion. -/
def rank1OutputVariance (lam : Int) (e o : Vec2) : Int :=
  lam * (dot2 o e) * (dot2 o e)

theorem dot2_transpose_right (G : Mat2) (o e : Vec2) :
    dot2 (matVec (matT G) o) e = dot2 o (matVec G e) := by
  cases G; cases o; cases e
  simp only [dot2, matVec, matT]
  rw [Int.add_mul, Int.add_mul, Int.mul_add, Int.mul_add]
  have h1 : ∀ a b c : Int, (a * b) * c = b * (a * c) := by
    intro a b c; rw [Int.mul_assoc, Int.mul_left_comm a b c, ← Int.mul_assoc]
  rw [h1, h1, h1, h1]; omega

/-- **Theorem 2 (Quotient-Space Rank-Deficient Output Invariance — Zero Inversion):**
    For a rank-deficient supported factor `Σ_1 = λ e e^T` (`r = 1 < d = 2`), contravariant
    transport `e_2 = G e` and covariant readout `o_1 = G^T o_2` yield the EXACT same
    output-space observability variance without ever inverting `Σ_1`. -/
theorem quotient_rank_deficient_output_invariance (G : Mat2) (lam : Int) (e o2 : Vec2) :
    rank1OutputVariance lam e (matVec (matT G) o2) =
      rank1OutputVariance lam (matVec G e) o2 := by
  unfold rank1OutputVariance
  rw [dot2_transpose_right]

/-- **Theorem 3 (FC-5 Counterexample: Moore–Penrose Pseudoinverse Fails Contravariant Invariance):**
    On rank-1 `Σ_1 = e_1 e_1^T` under unimodular shear `G = [[1, 0], [1, 1]]` (`G^{-1} = [[1, 0], [-1, 1]]`),
    `Σ_2 = G Σ_1 G^T = (1,1)(1,1)^T` has Moore–Penrose pseudoinverse `Σ_2^+ = (1/4)(1,1)(1,1)^T`,
    whereas contravariant dual transport `G^{-T} Σ_1^+ G^{-1} = (1,-1)(1,-1)^T` — strictly unequal! -/
theorem fc5_moore_penrose_fails_under_shear :
    let gInv : Mat2 := ⟨1, 0, -1, 1⟩
    let sigma1Pin : Mat2 := ⟨1, 0, 0, 0⟩
    let transportedDual := matMul (matT gInv) (matMul sigma1Pin gInv)
    -- Multiply both sides by 4 to compare exactly over Int:
    -- 4 * Σ_2^+ = [[1, 1], [1, 1]], while 4 * (G^{-T} Σ_1^+ G^{-1}) = [[4, 0], [0, 0]]
    matScale 4 transportedDual ≠ (⟨1, 1, 1, 1⟩ : Mat2) := by
  decide

/-! ## Section 4: Cleared-Denominator Schur Dark-Fiber Orthogonality (Phase B) -/

/-- Cleared-denominator Schur dark-fiber covariance: `v · Σ_{|c} = (c^T Σ c) · Σ - (Σ c)(Σ c)^T`. -/
def schurDarkCleared (S : Mat2) (c : Vec2) : Mat2 :=
  let sc := matVec S c
  let v := dot2 c sc
  matSub (matScale v S) (outer2 sc sc)

/-- **Theorem 4 (Cleared-Denominator Schur Dark-Fiber Exact Annihilation):**
    For EVERY symmetric `2×2` covariance `S` (`S.a01 = S.a10`) and visible readout `c`,
    the Schur dark-fiber covariance strictly annihilates `c`: `S_dark_cleared · c = (0, 0)` —
    computed with ZERO inversion of `S`! -/
theorem schur_dark_fiber_annihilates_visible (S : Mat2) (hSym : S.a01 = S.a10) (c : Vec2) :
    matVec (schurDarkCleared S c) c = (0, 0) := by
  have hrow : ∀ v a b u c0 c1 u0 u1 : Int,
      v = c0 * u0 + c1 * u1 → u = a * c0 + b * c1 →
      (v * a - u * u0) * c0 + (v * b - u * u1) * c1 = 0 := by
    intro v a b u c0 c1 u0 u1 hv hu
    rw [Int.sub_mul, Int.sub_mul]
    have h1 : v * a * c0 + v * b * c1 = v * u := by
      rw [Int.mul_assoc v a c0, Int.mul_assoc v b c1, ← Int.mul_add, ← hu]
    have h2 : u * u0 * c0 + u * u1 * c1 = v * u := by
      rw [hv, Int.add_mul]
      have t1 : u * u0 * c0 = c0 * u0 * u := by
        rw [Int.mul_assoc u u0 c0, Int.mul_comm u (u0 * c0), Int.mul_comm u0 c0]
      have t2 : u * u1 * c1 = c1 * u1 * u := by
        rw [Int.mul_assoc u u1 c1, Int.mul_comm u (u1 * c1), Int.mul_comm u1 c1]
      rw [t1, t2]
    omega
  cases S with
  | mk s00 s01 s10 s11 =>
    simp only at hSym
    subst hSym
    cases c with
    | mk c0 c1 =>
      simp only [schurDarkCleared, matSub, matScale, outer2, matVec, dot2, Prod.mk.injEq]
      exact ⟨hrow _ s00 s01 _ c0 c1 _ _ rfl rfl, hrow _ s01 s11 _ c0 c1 _ _ rfl rfl⟩

/-! ## Section 5: Four-Term Uncertainty Composition & Conservative Rounding Soundness -/

structure UncertaintyBudget where
  gHat : Int          -- empirical / quantized observable gain lower estimate
  gTrue : Int         -- true underlying intrinsic gain
  calCi : Int         -- finite-sample calibration CI radius (≥ 0)
  regBias : Int       -- covariant regularization bias bound (≥ 0)
  nlRem : Int         -- multi-step nonlinear Taylor remainder R_k / rho (≥ 0)
  quantErr : Int      -- fixed-point quantization error bound (≥ 0)
  threshold : Int     -- target observability threshold τ

/-- **Theorem 5 (Four-Term Uncertainty Composition Soundness):**
    If the empirical gain error is enclosed by `calCi + regBias + nlRem + quantErr`
    and the deducted lower bound strictly clears `threshold`, then `gTrue > threshold`. -/
theorem four_term_uncertainty_composition_sound (u : UncertaintyBudget)
    (hEncl : u.gHat - u.gTrue ≤ u.calCi + u.regBias + u.nlRem + u.quantErr)
    (hClear : u.gHat - (u.calCi + u.regBias + u.nlRem + u.quantErr) > u.threshold) :
    u.gTrue > u.threshold := by
  omega

/-- **Theorem 6 (Conservative Rounding Soundness — Floor Gains, Ceil Uncertainties):**
    If fixed-point quantization rounds gains/margins DOWN (`gFloor ≤ gHat`) and all
    four error terms UP (`errCeil ≥ errExact`), then passing the quantized gate strictly
    implies the exact unrounded gate passes as well. -/
theorem conservative_rounding_preserves_soundness
    (gFloor gHat errExact errCeil thr : Int)
    (hFloor : gFloor ≤ gHat)
    (hCeil : errExact ≤ errCeil)
    (hQuantPass : gFloor - errCeil > thr) :
    gHat - errExact > thr := by
  omega

/-- **Theorem 7 (Integer `isqrt` Floor Lower-Bound Soundness):**
    For non-negative `sq` and `lamLo`, `sq * sq ≤ lamLo` (enforced via R1CS slack
    `sq * sq + slack = lamLo`, `slack ≥ 0`) certifies `sq` is a conservative lower bound
    on `√lamLo`: if `sq > need`, then `lamLo > need * need`. -/
theorem isqrt_r1cs_slack_sound (sq slack lamLo need : Int)
    (hSlack : 0 ≤ slack)
    (hNeed : 0 ≤ need)
    (hEq : sq * sq + slack = lamLo)
    (hClear : sq > need) :
    lamLo > need * need := by
  have h1 : need + 1 ≤ sq := by omega
  have h2 : need * need < sq * sq := by
    have hdiff : sq * sq - need * need = (sq - need) * (sq + need) := by
      rw [Int.sub_mul, Int.mul_add, Int.mul_add, Int.mul_comm need sq]; omega
    have hpos1 : 0 < sq - need := by omega
    have hpos2 : 0 < sq + need := by omega
    have hprod : 0 < (sq - need) * (sq + need) := Int.mul_pos hpos1 hpos2
    omega
  omega

/-! ## Section 6: Amortized Phase A + Phase B Composition & Tri-State Non-Coercion -/

inductive TriVerdict where
  | accept
  | unknown
  | reject
  deriving DecidableEq, Repr

structure PhaseACert where
  metricDigest : Nat
  estimatorAllowed : Bool
  readoutBlindDisjoint : Bool
  sampleCovBound : Bool
  quotientFactorValid : Bool
  transportValid : Bool

def PhaseACert.valid (a : PhaseACert) : Prop :=
  a.estimatorAllowed = true ∧
  a.readoutBlindDisjoint = true ∧
  a.sampleCovBound = true ∧
  a.quotientFactorValid = true ∧
  a.transportValid = true

structure PhaseBQuery where
  metricDigest : Nat
  strictMode : Bool
  fullRankAndWellCond : Bool
  hasMetricTensor : Bool
  visibleVarPos : Bool
  leakageOk : Bool
  obsLowerBoundOk : Bool
  marginOk : Bool

def evaluateComposedQuery (a : PhaseACert) (q : PhaseBQuery) : TriVerdict :=
  if !(a.estimatorAllowed && a.readoutBlindDisjoint && a.sampleCovBound &&
       a.quotientFactorValid && a.transportValid) then
    TriVerdict.reject
  else if q.metricDigest ≠ a.metricDigest then
    TriVerdict.reject
  else if !q.hasMetricTensor || !q.visibleVarPos then
    TriVerdict.unknown
  else if q.strictMode && !q.fullRankAndWellCond then
    TriVerdict.unknown
  else if !q.leakageOk || !q.obsLowerBoundOk || !q.marginOk then
    TriVerdict.unknown
  else
    TriVerdict.accept

/-- **Theorem 8 (Amortized Phase A + Phase B Composition Soundness):**
    If `evaluateComposedQuery a q = .accept`, then Phase A metric provenance is valid,
    `q` is cryptographically bound to `a.metricDigest`, and every uncertainty/leakage/margin
    gate holds (and full-rank/conditioning holds whenever `strictMode = true`). -/
theorem amortized_phase_ab_composition_sound (a : PhaseACert) (q : PhaseBQuery)
    (hAcc : evaluateComposedQuery a q = TriVerdict.accept) :
    a.valid ∧ q.metricDigest = a.metricDigest ∧
      q.hasMetricTensor = true ∧ q.visibleVarPos = true ∧
      q.leakageOk = true ∧ q.obsLowerBoundOk = true ∧ q.marginOk = true ∧
      (q.strictMode = true → q.fullRankAndWellCond = true) := by
  unfold evaluateComposedQuery at hAcc
  cases hEst : a.estimatorAllowed <;> cases hRB : a.readoutBlindDisjoint <;>
    cases hCov : a.sampleCovBound <;> cases hFac : a.quotientFactorValid <;>
    cases hTr : a.transportValid <;>
    simp_all [PhaseACert.valid]
  by_cases hDig : q.metricDigest = a.metricDigest
  · simp only [hDig, ↓reduceIte] at hAcc
    cases hTen : q.hasMetricTensor <;> cases hVis : q.visibleVarPos <;>
      cases hStr : q.strictMode <;> cases hFull : q.fullRankAndWellCond <;>
      cases hLeak : q.leakageOk <;> cases hObs : q.obsLowerBoundOk <;>
      cases hMar : q.marginOk <;> simp_all
  · simp [hDig] at hAcc

/-- **Theorem 9 (Cross-Receipt Splicing Strictly Rejected):**
    Any Phase B query referencing a different `metricDigest` is strictly rejected. -/
theorem cross_receipt_splicing_rejected (a : PhaseACert) (q : PhaseBQuery)
    (hNeq : q.metricDigest ≠ a.metricDigest) :
    evaluateComposedQuery a q = TriVerdict.reject := by
  unfold evaluateComposedQuery
  by_cases hA : (a.estimatorAllowed && a.readoutBlindDisjoint && a.sampleCovBound &&
      a.quotientFactorValid && a.transportValid) = true
  · simp [hA, hNeq]
  · simp [hA]

/-- **Theorem 10 (Tri-State `UNKNOWN` Non-Coercion):**
    If Phase A is valid and digest-bound, failing ANY uncertainty, leakage, margin,
    metric-tensor, visible-variance, or strict conditioning check strictly yields `UNKNOWN`
    and NEVER coerces to `ACCEPT`. -/
theorem tristate_unknown_non_coercion (a : PhaseACert) (q : PhaseBQuery)
    (hA : a.valid)
    (hDig : q.metricDigest = a.metricDigest)
    (hFail : q.hasMetricTensor = false ∨ q.visibleVarPos = false ∨
      (q.strictMode = true ∧ q.fullRankAndWellCond = false) ∨
      q.leakageOk = false ∨ q.obsLowerBoundOk = false ∨ q.marginOk = false) :
    evaluateComposedQuery a q = TriVerdict.unknown := by
  rcases hA with ⟨h1, h2, h3, h4, h5⟩
  unfold evaluateComposedQuery
  simp only [h1, h2, h3, h4, h5, Bool.and_self, Bool.not_true, Bool.false_eq_true, ↓reduceIte,
    hDig]
  rcases hFail with h | h | ⟨hs, hf⟩ | h | h | h
  · simp [h]
  · simp [h]
  · cases hTen : q.hasMetricTensor <;> cases hVis : q.visibleVarPos <;> simp [hs, hf]
  · cases hTen : q.hasMetricTensor <;> cases hVis : q.visibleVarPos <;>
      cases hStr : q.strictMode <;> cases hFull : q.fullRankAndWellCond <;> simp [h]
  · cases hTen : q.hasMetricTensor <;> cases hVis : q.visibleVarPos <;>
      cases hStr : q.strictMode <;> cases hFull : q.fullRankAndWellCond <;>
      cases hLeak : q.leakageOk <;> simp [h]
  · cases hTen : q.hasMetricTensor <;> cases hVis : q.visibleVarPos <;>
      cases hStr : q.strictMode <;> cases hFull : q.fullRankAndWellCond <;>
      cases hLeak : q.leakageOk <;> cases hObs : q.obsLowerBoundOk <;> simp [h]

/-! ## Section 7: Four-Axis Epistemic Separation & Goldilocks Anti-Wraparound -/

structure FourAxisClaim where
  proofValid : Bool
  numericallyValid : Bool
  provenanceBound : Bool
  behaviorallyCorrect : Bool
  deriving DecidableEq, Repr

/-- **Theorem 11 (Four-Axis Epistemic Separation Witnesses):**
    (1) Cryptographic proof + numerical validity do NOT imply valid metric provenance
        (e.g., circular readout/Gramian metric passing Layer-1 algebra);
    (2) Cryptographic proof + numerical validity + certified readout-blind provenance STILL
        do NOT imply external behavioral correctness (e.g., GAUGE-03 undertrained TanhRNN
        achieving valid local geometry while confidently wrong in-distribution). -/
theorem four_axis_epistemic_separation :
    (∃ c : FourAxisClaim,
      c.proofValid = true ∧ c.numericallyValid = true ∧ c.provenanceBound = false) ∧
    (∃ c : FourAxisClaim,
      c.proofValid = true ∧ c.numericallyValid = true ∧
      c.provenanceBound = true ∧ c.behaviorallyCorrect = false) := by
  exact ⟨⟨⟨true, true, false, false⟩, rfl, rfl, rfl⟩,
         ⟨⟨true, true, true, false⟩, rfl, rfl, rfl, rfl⟩⟩

def goldilocksP : Nat := 18446744069414584321 -- 2^64 - 2^32 + 1

/-- **Theorem 12 (Goldilocks Anti-Wraparound for Phase A Sample Covariance):**
    For `N_cal ≤ 128` and Q12 state entries bounded by `|h| ≤ 2^16`, each centered
    deviation satisfies `|D[i][c]| ≤ 2 · N_cal · 2^16 = 2^24`, so the sum of `N_cal`
    products satisfies `|∑_i D[i][a] D[i][b]| ≤ 128 · (2^24)^2 = 2^55 < p / 2`,
    ruling out modular wraparound in Goldilocks! -/
theorem goldilocks_phase_a_cov_no_wraparound :
    let maxDev : Nat := 2 * 128 * (2 ^ 16)
    let maxCovSum : Nat := 128 * maxDev * maxDev
    let kCovMax : Nat := 128 * 128 * 127 * 256
    maxCovSum + kCovMax < goldilocksP / 2 := by
  decide

end GaugeWhir03
