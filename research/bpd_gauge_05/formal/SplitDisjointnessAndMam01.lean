/-
  BPD-GAUGE-05: Formal Lean 4 Proofs for:
  1. Independently Evidenced Split Disjointness (closing GAUGE-WHIR-03 §5.1):
     strict ascending digest order proves true pairwise example disjointness across partitions,
     whereas unequal split encodings alone do NOT imply disjointness.
  2. MAM-01 Non-Compensatory Assurance Gates:
     Layer-1 geometric invariance pass can NEVER override Layer-3 reliability or calibration failure,
     plus exact integer witness of scalar-weighted compensation failure (MAM-01 §2).
  3. Conditional Selective Risk vs. Unconditional False-Accept Separation:
     whenever 0 < m < n and k > 0, conditional risk k/m strictly exceeds unconditional k/n.
  4. Soundness of the Decidable Narrow WHIR Reliability Contract Checker.

  Zero sorry. Standard Lean kernel axioms only. Compiles with -DwarningAsError=true.
-/

namespace BPDGauge05

/-! ## Section 1: Independently Evidenced Example-Level Split Disjointness (Closing GAUGE-WHIR-03 §5.1) -/

structure DigestEntry where
  digest : Nat
  partition : Nat
deriving DecidableEq

/-- Adjacent strict monotonicity predicate on a sorted list of canonical item digests. -/
def StrictlySorted : List DigestEntry → Prop
  | [] => True
  | [_] => True
  | a :: b :: rest => a.digest < b.digest ∧ StrictlySorted (b :: rest)

/-- Decidable Boolean checker matching the CPU / WHIR sorted-digest disjointness verifier. -/
def checkStrictlySorted : List DigestEntry → Bool
  | [] => true
  | [_] => true
  | a :: b :: rest => decide (a.digest < b.digest) && checkStrictlySorted (b :: rest)

/-- Theorem 1 (Soundness of Boolean Sorted-Digest Checker):
    `checkStrictlySorted xs = true` implies `StrictlySorted xs`. -/
theorem checkStrictlySorted_sound : ∀ xs : List DigestEntry,
    checkStrictlySorted xs = true → StrictlySorted xs
  | [], _ => trivial
  | [_], _ => trivial
  | a :: b :: rest, h => by
      simp only [checkStrictlySorted, Bool.and_eq_true, decide_eq_true_eq] at h
      exact ⟨h.1, checkStrictlySorted_sound (b :: rest) h.2⟩

private theorem strictlySorted_head_lt_mem :
    ∀ (a : DigestEntry) (xs : List DigestEntry),
      StrictlySorted (a :: xs) → ∀ e ∈ xs, a.digest < e.digest
  | _, [], _, _, hmem => nomatch hmem
  | a, b :: rest, hss, e, hmem => by
      rcases hss with ⟨hab, hrest⟩
      rcases List.mem_cons.mp hmem with rfl | htail
      · exact hab
      · have hlt := strictlySorted_head_lt_mem b rest hrest e htail
        omega

/-- Theorem 2 (Exact Pairwise Example Disjointness Across Partitions):
    If `xs` is strictly sorted by canonical item digest, then NO two distinct positions
    can share a digest; in particular, no digest can appear in two different partitions! -/
theorem strictlySorted_cross_partition_disjoint :
    ∀ (xs : List DigestEntry),
      StrictlySorted xs →
      ∀ e1 ∈ xs, ∀ e2 ∈ xs, e1.partition ≠ e2.partition → e1.digest ≠ e2.digest
  | [], _, _, h1, _, _, _ => nomatch h1
  | a :: rest, hss, e1, h1, e2, h2, hpart => by
      rcases List.mem_cons.mp h1 with heq1 | h1t
      · rcases List.mem_cons.mp h2 with heq2 | h2t
        · subst heq1; subst heq2; exact absurd rfl hpart
        · have hlt := strictlySorted_head_lt_mem a rest hss e2 h2t
          rw [heq1]
          omega
      · rcases List.mem_cons.mp h2 with heq2 | h2t
        · have hlt := strictlySorted_head_lt_mem a rest hss e1 h1t
          rw [heq2]
          omega
        · have hrest : StrictlySorted rest := by
            cases rest with
            | nil => trivial
            | cons b bs => exact hss.2
          exact strictlySorted_cross_partition_disjoint rest hrest e1 h1t e2 h2t hpart

/-- Theorem 3 (Counterexample: Unequal Split Files Do NOT Imply Example Disjointness):
    Two distinct split lists `[1, 2]` and `[1, 3]` are unequal (`s1 ≠ s2`), yet share example `1`!
    Formally motivates closing GAUGE-WHIR-03 §5.1 with sorted item-digest witnesses. -/
theorem unequal_splits_do_not_imply_disjoint :
    ∃ (s1 s2 : List Nat) (x : Nat), s1 ≠ s2 ∧ x ∈ s1 ∧ x ∈ s2 := by
  refine ⟨[1, 2], [1, 3], 1, ?_, by simp, by simp⟩
  decide

/-! ## Section 2: MAM-01 Non-Compensatory Assurance Gates & Compensation Counterexample -/

/-- Exact integer version of MAM-01 §2 compensation counterexample:
    `x = (95, 95, 95, 95, 2)` has higher sum (`382 > 360`) than `y = (72, 72, 72, 72, 72)`,
    yet `x` violates the predeclared construct floor `40` while `y` satisfies it everywhere. -/
theorem mam01_scalar_compensation_counterexample :
    let x := [95, 95, 95, 95, 2]
    let y := [72, 72, 72, 72, 72]
    (x.sum > y.sum)
    ∧ (∃ s ∈ x, s < 40)
    ∧ (∀ s ∈ y, s ≥ 40) := by
  refine ⟨by decide, ⟨2, by simp, by omega⟩, ?_⟩
  intro s hs
  simp only [List.mem_cons, List.not_mem_nil, or_false] at hs
  omega

/-- MAM-01 non-compensatory release decision: hard feasibility AND every registered floor met. -/
def mam01ReleaseGate
    (hardFeasible : Bool)
    (lGeom tGeom lRel tRel lCal tCal : Int) : Bool :=
  hardFeasible
  && decide (lGeom ≥ tGeom)
  && decide (lRel ≥ tRel)
  && decide (lCal ≥ tCal)

/-- Theorem 4 (Geometric Invariance Cannot Override Reliability Failure):
    For ANY arbitrarily large geometric invariance score `lGeom ≥ tGeom`,
    if reliability lower bound `lRel < tRel`, `mam01ReleaseGate` MUST return `false` (`HOLD`). -/
theorem geom_invariance_cannot_override_reliability_failure
    (hardFeasible : Bool) (lGeom tGeom lRel tRel lCal tCal : Int)
    (hRelFail : lRel < tRel) :
    mam01ReleaseGate hardFeasible lGeom tGeom lRel tRel lCal tCal = false := by
  unfold mam01ReleaseGate
  have hdec : decide (lRel ≥ tRel) = false := decide_eq_false (by omega)
  simp [hdec]

/-- Theorem 5 (Geometric Invariance Cannot Override Calibration Failure):
    If calibration lower bound `lCal < tCal`, `mam01ReleaseGate` MUST return `false` (`HOLD`). -/
theorem geom_invariance_cannot_override_calibration_failure
    (hardFeasible : Bool) (lGeom tGeom lRel tRel lCal tCal : Int)
    (hCalFail : lCal < tCal) :
    mam01ReleaseGate hardFeasible lGeom tGeom lRel tRel lCal tCal = false := by
  unfold mam01ReleaseGate
  have hdec : decide (lCal ≥ tCal) = false := decide_eq_false (by omega)
  simp [hdec]

/-! ## Section 3: Conditional Selective Risk vs. Unconditional False-Accept Rate -/

/-- Theorem 6 (Strict Separation of Conditional Selective Risk and Unconditional False Accepts):
    Whenever coverage is partial (`0 < m < n`) and at least one accepted root is wrong (`k > 0`),
    conditional risk `k / m` strictly exceeds unconditional false-accept rate `k / n`
    (exact cleared-denominator inequality `k * n > k * m`). -/
theorem conditional_risk_strictly_exceeds_unconditional_fa
    (k m n : Nat) (hk : k > 0) (hm : m < n) :
    k * n > k * m := by
  exact Nat.mul_lt_mul_of_pos_left hm hk

/-! ## Section 4: Soundness of the Decidable Narrow WHIR Reliability Contract Checker -/

inductive NarrowVerdict where
  | acceptPromoted
  | unknownInsufficientEvidence
  | holdReliabilityBlocked
deriving DecidableEq

structure NarrowWhirContract where
  whir03ProvenanceBound : Bool
  disjointEntries : List DigestEntry
  calParityVerified : Bool
  zeroKnowledge : Bool
  lGeom : Int
  tGeom : Int
  lRel : Int
  tRel : Int
  claimedVerdict : NarrowVerdict

/-- Fail-closed checker:
    - Always requires `whir03ProvenanceBound`, `checkStrictlySorted disjointEntries`,
      `calParityVerified`, and transparent (`zeroKnowledge = false`).
    - Allows `acceptPromoted` ONLY when BOTH `lGeom ≥ tGeom` AND `lRel ≥ tRel`.
    - Never allows coercing a failed reliability gate into `acceptPromoted`. -/
def verifyNarrowWhirContract (c : NarrowWhirContract) : Bool :=
  c.whir03ProvenanceBound
  && checkStrictlySorted c.disjointEntries
  && c.calParityVerified
  && (!c.zeroKnowledge)
  && match c.claimedVerdict with
     | .acceptPromoted => decide (c.lGeom ≥ c.tGeom) && decide (c.lRel ≥ c.tRel)
     | .unknownInsufficientEvidence => true
     | .holdReliabilityBlocked => true

/-- Theorem 7 (Soundness & Non-Coercion of Narrow WHIR Reliability Contract):
    If `verifyNarrowWhirContract c = true`, then:
    (a) `GAUGE-WHIR-03` provenance is bound,
    (b) all committed split items are mathematically pairwise disjoint across partitions,
    (c) calibration decoding parity passed,
    (d) `zero_knowledge = false` is honestly disclosed, and
    (e) if `claimedVerdict = acceptPromoted`, BOTH geometric and reliability floors were met. -/
theorem verifyNarrowWhirContract_sound (c : NarrowWhirContract)
    (hok : verifyNarrowWhirContract c = true) :
    c.whir03ProvenanceBound = true
    ∧ (∀ e1 ∈ c.disjointEntries, ∀ e2 ∈ c.disjointEntries,
         e1.partition ≠ e2.partition → e1.digest ≠ e2.digest)
    ∧ c.calParityVerified = true
    ∧ c.zeroKnowledge = false
    ∧ (c.claimedVerdict = .acceptPromoted → c.lGeom ≥ c.tGeom ∧ c.lRel ≥ c.tRel) := by
  unfold verifyNarrowWhirContract at hok
  simp only [Bool.and_eq_true, Bool.not_eq_true'] at hok
  rcases hok with ⟨⟨⟨⟨hprov, hsort⟩, hpar⟩, hzk⟩, hverd⟩
  refine ⟨hprov, ?_, hpar, hzk, ?_⟩
  · exact strictlySorted_cross_partition_disjoint c.disjointEntries (checkStrictlySorted_sound _ hsort)
  · intro hacc
    rw [hacc] at hverd
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hverd
    exact hverd

/-! ## Axiom Audit (zero sorryAx; standard kernel axioms only) -/

#print axioms checkStrictlySorted_sound
#print axioms strictlySorted_cross_partition_disjoint
#print axioms unequal_splits_do_not_imply_disjoint
#print axioms mam01_scalar_compensation_counterexample
#print axioms geom_invariance_cannot_override_reliability_failure
#print axioms geom_invariance_cannot_override_calibration_failure
#print axioms conditional_risk_strictly_exceeds_unconditional_fa
#print axioms verifyNarrowWhirContract_sound

end BPDGauge05
