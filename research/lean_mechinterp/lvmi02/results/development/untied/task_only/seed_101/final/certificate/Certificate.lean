import Std

/-!
LVMI02 exact 3-visit (and 2-visit extrapolation) integer transformer semantics.

Specifies the exact online step-fed uniform-attention (Q = K = 0) integer
transformer on the Z4 affine transition monoid, cross-visit narrow/transported/
shuffled-sham/upstream-bundle interventions, and universal structural theorems:
- causal non-leakage of donor captures at Visit 1 and Visit 2,
- minimal causally upstream state bundle (Token 0, Token 1, Token 3),
- tied 3-visit unrolling identity,
- exact squared L2 norm preservation under coordinate permutations (shuffled shams).

No sorry or custom axioms. Covers exported integer models and exact integer
transport operators on the declared finite domain; optimizer correctness and
floating-point backend equivalence remain outside the Lean theorem scope.
-/
namespace LVMI02

abbrev Vec := List Int
abbrev State := List Vec

inductive Op where
  | ID | INC | ADD2 | DEC
  | RST0 | RST2
  | REF0 | REF1 | REF2 | REF3
  | RST1 | RST3
  deriving DecidableEq, Repr

def opA : Op → Int
  | .ID | .INC | .ADD2 | .DEC => 1
  | .REF0 | .REF1 | .REF2 | .REF3 => -1
  | .RST0 | .RST1 | .RST2 | .RST3 => 0

def opB : Op → Nat
  | .ID | .RST0 | .REF0 => 0
  | .INC | .RST1 | .REF1 => 1
  | .ADD2 | .RST2 | .REF2 => 2
  | .DEC | .RST3 | .REF3 => 3

def applyOp (s : Nat) (op : Op) : Nat :=
  let v : Int := (opA op * Int.ofNat s + Int.ofNat (opB op)) % 4
  v.toNat

def applySeq (s : Nat) (ops : List Op) : Nat :=
  ops.foldl applyOp s

def stateX (scale : Int) : Nat → Int
  | 0 => scale
  | 2 => -scale
  | _ => 0

def stateY (scale : Int) : Nat → Int
  | 1 => scale
  | 3 => -scale
  | _ => 0

def signed (scale : Int) (b : Bool) : Int := if b then scale else -scale

def embedInit (scale : Int) (s0 : Nat) (nu : Bool) : State := [
  [stateX scale s0, stateY scale s0, 0, 0, 0, 0, 0, 0],
  [0, 0, signed scale nu, 0, 0, 0, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, scale]]

def embedOp (scale : Int) (op : Op) : Vec :=
  let aRot : Int := if opA op == 1 then scale else 0
  let aRef : Int := if opA op == -1 then scale else 0
  [0, 0, 0, aRot, aRef, stateX scale (opB op), stateY scale (opB op), 0]

def injectOp (scale : Int) (xs : State) (op : Op) : State :=
  xs.set 2 (embedOp scale op)

structure Block where
  attentionWeight : List Vec
  attentionBias : Vec
  mlpInWeight : List Vec
  mlpInBias : Vec
  mlpOutWeight : List Vec
  mlpOutBias : Vec
  deriving DecidableEq, Repr

structure Model where
  scale : Int
  depth : Nat
  b1 : Block
  b2 : Block
  b3 : Block
  headWeight : List Vec
  headBias : Vec
  tied : Bool
  deriving DecidableEq, Repr

def dotGo (acc : Int) : Vec → Vec → Int
  | a :: as, b :: bs => dotGo (acc + a * b) as bs
  | _, _ => acc

def dot (w x : Vec) : Int := dotGo 0 w x

def affine (scale : Int) (weights : List Vec) (bias x : Vec) : Vec :=
  match weights, bias with
  | w :: ws, b :: bs => (dotGo 0 w x / scale + b) :: affine scale ws bs x
  | _, _ => []

def add : Vec → Vec → Vec
  | a :: as, b :: bs => (a + b) :: add as bs
  | _, _ => []

def tokenMean (xs : State) : Vec :=
  match xs with
  | [t0, t1, t2, t3] => (add (add t0 t1) (add t2 t3)).map (· / 4)
  | _ =>
    (List.range 8).map fun j =>
      ((xs.map (fun x => x[j]?.getD 0)).foldl (fun a b => a + b) 0) / 4

theorem list_eq_cons {α : Type} {a b : α} {as bs : List α} (h1 : a = b) (h2 : as = bs) :
    a :: as = b :: bs := by
  rw [h1, h2]

def blockToken (scale : Int) (p : Block) (att token : Vec) : Vec :=
  let r := add token att
  let h := (affine scale p.mlpInWeight p.mlpInBias r).map (fun z => max z 0)
  add r (affine scale p.mlpOutWeight p.mlpOutBias h)

def block (scale : Int) (p : Block) (xs : State) : State :=
  let att := affine scale p.attentionWeight p.attentionBias (tokenMean xs)
  xs.map (blockToken scale p att)

def blockQuery (scale : Int) (p : Block) (xs : State) : Vec :=
  let att := affine scale p.attentionWeight p.attentionBias (tokenMean xs)
  blockToken scale p att (xs[3]?.getD [])

theorem block_query_eq (scale : Int) (p : Block) (t0 t1 t2 t3 : Vec) :
    (block scale p [t0, t1, t2, t3])[3]?.getD [] = blockQuery scale p [t0, t1, t2, t3] := rfl

def head (m : Model) (xs : State) : Vec :=
  affine m.scale m.headWeight m.headBias (xs[3]?.getD [])

def headFromQuery (m : Model) (q : Vec) : Vec :=
  affine m.scale m.headWeight m.headBias q

def stepVisit (scale : Int) (p : Block) (xs : State) (op : Op) : State :=
  block scale p (injectOp scale xs op)

def visit1State (m : Model) (s0 : Nat) (nu : Bool) (op1 : Op) : State :=
  stepVisit m.scale m.b1 (embedInit m.scale s0 nu) op1

def visit2State (m : Model) (s0 : Nat) (nu : Bool) (op1 op2 : Op) : State :=
  stepVisit m.scale m.b2 (visit1State m s0 nu op1) op2

def resumeV2Logits (m : Model) (st : State) (op3 : Op) : Vec :=
  head m (stepVisit m.scale m.b3 st op3)

def resumeV1ToV2Logits (m : Model) (st : State) (op2 : Op) : Vec :=
  head m (stepVisit m.scale m.b2 st op2)

def resumeV1ToV3Logits (m : Model) (st : State) (op2 op3 : Op) : Vec :=
  resumeV2Logits m (stepVisit m.scale m.b2 st op2) op3

theorem resumeV2Logits_query_eq (m : Model) (t0 t1 t2 t3 : Vec) (op3 : Op) :
    resumeV2Logits m [t0, t1, t2, t3] op3 =
      headFromQuery m (blockQuery m.scale m.b3 [t0, t1, embedOp m.scale op3, t3]) := rfl

theorem resumeV1ToV2Logits_query_eq (m : Model) (t0 t1 t2 t3 : Vec) (op2 : Op) :
    resumeV1ToV2Logits m [t0, t1, t2, t3] op2 =
      headFromQuery m (blockQuery m.scale m.b2 [t0, t1, embedOp m.scale op2, t3]) := rfl

def argmax4 (lg : Vec) : Nat :=
  let l0 := lg[0]?.getD 0
  let l1 := lg[1]?.getD 0
  let l2 := lg[2]?.getD 0
  let l3 := lg[3]?.getD 0
  let (i1, v1) := if l1 > l0 then (1, l1) else (0, l0)
  let (i2, v2) := if l2 > v1 then (2, l2) else (i1, v1)
  if l3 > v2 then 3 else i2

-- Persistent upstream bundle (Tokens 0, 1, 3) & interventions
def sliceVec (v : Vec) (start len : Nat) : Vec := (v.drop start).take len

def addPersistentDelta (st : State) (d24 : Vec) : State :=
  [ add (st[0]?.getD []) (sliceVec d24 0 8),
    add (st[1]?.getD []) (sliceVec d24 8 8),
    st[2]?.getD [],
    add (st[3]?.getD []) (sliceVec d24 16 8) ]

def narrowDelta (ref donor : State) : Int × Int :=
  let r3 := ref[3]?.getD []
  let d3 := donor[3]?.getD []
  ((d3[0]?.getD 0) - (r3[0]?.getD 0), (d3[1]?.getD 0) - (r3[1]?.getD 0))

def rawShiftDelta (d0 d1 : Int) : Vec :=
  [0, 0, 0, 0, 0, 0, 0, 0,
   0, 0, 0, 0, 0, 0, 0, 0,
   d0, d1, 0, 0, 0, 0, 0, 0]

def transportDelta (scale : Int) (mat : List Vec) (d0 d1 : Int) : Vec :=
  mat.map fun row => ((row[0]?.getD 0) * d0 + (row[1]?.getD 0) * d1) / scale

def upstreamBundle (recip donor : State) : State :=
  [donor[0]?.getD [], donor[1]?.getD [], recip[2]?.getD [], donor[3]?.getD []]

def l2Sq (v : Vec) : Int :=
  v.foldr (fun x acc => x * x + acc) 0

def matrixShape (rows cols : Nat) (m : List Vec) : Bool :=
  m.length == rows && m.all (fun r => r.length == cols)

def blockWellFormed (p : Block) : Bool :=
  matrixShape 8 8 p.attentionWeight && p.attentionBias.length == 8 &&
  matrixShape 24 8 p.mlpInWeight && p.mlpInBias.length == 24 &&
  matrixShape 8 24 p.mlpOutWeight && p.mlpOutBias.length == 8

def wellFormed (m : Model) : Bool :=
  decide (0 < m.scale) && (m.depth == 2 || m.depth == 3) &&
  blockWellFormed m.b1 && blockWellFormed m.b2 && blockWellFormed m.b3 &&
  matrixShape 4 8 m.headWeight && m.headBias.length == 4 &&
  (!m.tied || (decide (m.b2 = m.b1) && decide (m.b3 = m.b1)))

-- Universal structural theorems

structure Traj3 where
  s0 : Nat
  nu : Bool
  op1 : Op
  op2 : Op
  op3 : Op
  deriving DecidableEq, Repr

def visit1OfTraj (m : Model) (t : Traj3) : State := visit1State m t.s0 t.nu t.op1
def visit2OfTraj (m : Model) (t : Traj3) : State := visit2State m t.s0 t.nu t.op1 t.op2

/-- Donor capture at Visit 1 never sees continuation operations op2 or op3. -/
theorem donor_capture_v1_independent_of_suffix (m : Model) (t1 t2 : Traj3)
    (hs : t1.s0 = t2.s0) (hn : t1.nu = t2.nu) (ho1 : t1.op1 = t2.op1) :
    visit1OfTraj m t1 = visit1OfTraj m t2 := by
  simp only [visit1OfTraj, hs, hn, ho1]

/-- Donor capture at Visit 2 never sees continuation operation op3. -/
theorem donor_capture_v2_independent_of_suffix (m : Model) (t1 t2 : Traj3)
    (hs : t1.s0 = t2.s0) (hn : t1.nu = t2.nu) (ho1 : t1.op1 = t2.op1) (ho2 : t1.op2 = t2.op2) :
    visit2OfTraj m t1 = visit2OfTraj m t2 := by
  simp only [visit2OfTraj, hs, hn, ho1, ho2]

/-- Token 2 is overwritten before Visit 3, so (Token 0, Token 1, Token 3) is the exact
    minimal causally upstream state bundle specified by the architecture. -/
theorem token2_not_causally_upstream (m : Model) (t0 t1 t2 t2' t3 : Vec) (op3 : Op) :
    resumeV2Logits m [t0, t1, t2, t3] op3 = resumeV2Logits m [t0, t1, t2', t3] op3 := rfl

/-- Transplanting the 3-token upstream bundle from a 4-token donor yields exact donor Visit-3 logits. -/
theorem upstream_bundle_matches_donor (m : Model) (r0 r1 r2 r3 d0 d1 d2 d3 : Vec) (op3 : Op) :
    resumeV2Logits m (upstreamBundle [r0, r1, r2, r3] [d0, d1, d2, d3]) op3 =
      resumeV2Logits m [d0, d1, d2, d3] op3 := rfl

/-- Tied 3-visit unrolling identity (does not assert correctness at arbitrary loop counts). -/
theorem tied_three_visit_unroll (m : Model) (h2 : m.b2 = m.b1) (h3 : m.b3 = m.b1)
    (s0 : Nat) (nu : Bool) (op1 op2 op3 : Op) :
    resumeV2Logits m (visit2State m s0 nu op1 op2) op3 =
      head m (stepVisit m.scale m.b1
        (stepVisit m.scale m.b1
          (stepVisit m.scale m.b1 (embedInit m.scale s0 nu) op1) op2) op3) := by
  simp only [resumeV2Logits, visit2State, visit1State, h2, h3]

/-- Any row permutation (shuffled-map sham) preserves exact squared Euclidean displacement. -/
theorem perm_preserves_l2Sq {v w : Vec} (h : List.Perm v w) : l2Sq v = l2Sq w := by
  induction h with
  | nil => rfl
  | cons x _ ih => simp only [l2Sq, List.foldr_cons] at ih ⊢; rw [ih]
  | swap x y l => simp only [l2Sq, List.foldr_cons]; omega
  | trans _ _ ih1 ih2 => exact Eq.trans ih1 ih2

#print axioms donor_capture_v1_independent_of_suffix
#print axioms donor_capture_v2_independent_of_suffix
#print axioms token2_not_causally_upstream
#print axioms upstream_bundle_matches_donor
#print axioms tied_three_visit_unroll
#print axioms perm_preserves_l2Sq

end LVMI02


set_option maxRecDepth 60000
set_option maxHeartbeats 80000000
namespace LVMI02.Checked
-- Exact exported model SHA-256: 38c6bb86fc0c41e8e34d2b1412382bb2a17344e4397b5c4d6c6a5b14fec7731c
-- Exact exported transport spec SHA-256: c738d283266d5d81e279762b586f7d68ea10c144aaa075a174ea0f38df5b1767
def block1 : Block := {
  attentionWeight := [[(-27), 2, 1, (-32), (-22), 0, (-8), 11], [(-15), (-41), 0, 51, (-8), 10, (-45), (-10)], [22, (-14), (-43), 40, (-28), 28, 2, (-10)], [(-3), (-5), 3, 8, 23, (-59), (-9), (-10)], [9, 17, 0, (-29), (-4), (-20), 23, (-6)], [12, (-4), 3, (-33), (-27), 21, 5, 4], [(-22), (-3), 0, 15, 57, (-2), 10, (-17)], [(-1), 26, (-2), 4, (-17), (-60), 4, 9]],
  attentionBias := [6, (-3), 0, 1, 5, 4, (-11), (-13)],
  mlpInWeight := [[2, (-15), (-19), (-45), (-37), 46, (-23), 11], [(-20), (-11), (-11), 35, 25, (-68), 2, 14], [(-41), (-1), 1, 4, 61, 34, 27, (-1)], [(-23), 7, 0, (-51), (-49), 12, 70, (-13)], [(-10), 38, (-6), 95, (-34), (-29), 73, (-10)], [44, (-45), (-3), (-12), 46, (-29), 93, (-9)], [24, (-44), 1, 41, 56, 7, 13, 1], [(-9), 10, 16, 6, 12, 10, 0, 6], [(-4), (-11), (-41), 5, (-21), 16, 33, 2], [(-30), 25, (-2), (-36), (-29), 9, 71, (-34)], [(-5), (-10), 6, 11, 24, 24, 9, 2], [38, 7, (-3), (-39), (-51), 17, 61, (-24)], [(-1), 2, 6, 4, 2, 8, 7, (-1)], [(-4), 3, (-4), (-5), (-6), 7, (-18), 3], [13, (-8), (-4), (-23), 20, 83, (-3), (-10)], [(-20), 36, 0, (-41), (-78), 12, (-11), 0], [(-4), 2, (-25), (-37), 27, 27, 34, 5], [(-1), (-2), 3, 21, 34, 14, 12, 3], [(-3), 13, (-20), (-31), 16, 54, (-10), (-10)], [(-25), (-38), (-1), (-41), 10, 65, 127, (-12)], [12, (-19), (-20), (-36), 76, (-23), 53, (-20)], [(-22), 16, 28, 55, 21, (-52), 26, 6], [(-21), (-39), 0, (-56), 17, 24, 31, (-2)], [(-8), (-1), 23, (-4), (-53), 24, (-10), 24]],
  mlpInBias := [(-12), 2, (-17), (-22), (-6), (-7), (-12), (-19), (-11), (-12), (-17), (-25), (-10), (-12), (-24), (-10), (-17), (-13), (-9), (-21), (-11), (-5), (-8), (-8)],
  mlpOutWeight := [[7, 17, 14, 22, (-10), (-29), (-33), (-1), 9, 77, (-7), (-76), (-8), (-4), (-19), 10, 4, 1, 6, 73, 8, (-1), 6, 11], [25, 5, 31, 3, (-23), 70, 46, 0, (-7), (-10), 36, 13, 11, (-18), (-5), (-68), 1, 18, (-17), (-11), (-5), (-15), 62, 17], [11, 30, 14, 1, 8, 16, (-28), (-14), 54, 8, 16, (-2), (-3), 19, 20, 11, 25, 0, 53, (-11), 49, (-59), (-28), (-53)], [7, (-10), (-15), 5, (-43), (-3), (-4), (-1), (-3), 10, 2, (-10), 1, (-2), 2, 16, 1, 5, 0, 37, 27, (-21), (-8), (-5)], [0, (-6), (-13), (-14), 5, (-26), 4, 3, (-10), 8, (-5), (-20), (-1), 4, 13, 9, (-13), 4, (-9), 20, (-1), (-7), (-6), 8], [(-5), 18, 5, (-20), 2, 6, (-1), 3, (-9), 2, 2, 3, 12, 1, (-22), (-7), (-3), (-5), 1, (-22), 2, 10, 0, 0], [1, (-6), (-28), 28, (-10), (-9), (-11), 3, 0, (-25), 2, 14, 4, 5, 0, 19, (-9), (-1), (-15), (-3), 6, (-1), 1, 11], [(-33), (-26), (-16), 49, (-19), 3, 0, 1, 2, 26, 15, (-30), 5, 2, (-10), 21, (-6), 6, (-10), 47, 16, (-7), (-4), (-21)]],
  mlpOutBias := [(-3), (-3), (-2), (-1), (-2), 1, 0, (-3)]
}
def block2 : Block := {
  attentionWeight := [[(-25), 19, 0, 18, 22, 8, 0, (-36)], [(-15), 16, 5, (-53), (-55), (-4), (-4), (-7)], [15, 1, (-53), (-11), (-10), 48, 1, 4], [10, (-26), 30, 47, 50, (-31), 0, (-24)], [4, (-15), (-5), 3, 2, (-82), 0, (-26)], [(-11), 29, 4, (-56), (-57), (-4), (-1), 7], [22, (-48), (-5), 75, 73, (-27), (-2), 14], [30, (-11), 5, 21, 22, 58, 3, (-53)]],
  attentionBias := [(-1), 0, (-2), 2, 4, 2, (-2), (-5)],
  mlpInWeight := [[7, (-47), 5, (-5), (-65), (-51), 64, 15], [1, 2, (-21), 32, 38, (-43), (-36), (-5)], [(-40), 22, 10, (-3), 30, 51, 32, 0], [(-21), 42, (-6), (-26), (-37), 33, 39, 9], [(-20), 22, 2, 50, (-6), 9, 57, (-4)], [17, (-29), (-6), 24, 32, (-34), 71, 0], [2, (-34), (-5), 44, 28, (-7), 96, 4], [(-13), 3, 18, 16, (-6), 2, 13, 5], [(-15), (-12), (-10), (-7), (-44), (-41), 92, 29], [(-12), 1, 9, 3, 0, 13, 1, 2], [6, 14, 5, (-19), 1, 47, (-30), (-14)], [17, 3, 12, (-12), 18, 21, (-88), 1], [(-2), 0, 0, 1, 0, 6, 5, (-3)], [3, (-1), (-2), (-2), (-7), (-4), (-3), (-2)], [12, (-2), (-2), (-54), (-58), 74, 8, (-4)], [(-3), 22, (-13), (-26), (-6), 50, (-51), (-15)], [(-17), (-1), (-19), (-20), 22, (-16), 70, 20], [5, (-3), 0, 7, 19, 10, 8, (-2)], [(-17), 26, (-9), 2, 10, 3, 38, 0], [(-1), (-4), (-17), 23, (-35), 63, 65, (-10)], [(-1), (-10), (-12), (-55), 10, (-15), (-8), (-20)], [2, (-9), 19, 54, 29, (-39), 43, 0], [3, (-11), 0, 0, 3, (-13), 19, 1], [2, (-4), 10, (-9), (-15), 5, 19, 7]],
  mlpInBias := [(-10), 1, (-3), (-2), (-10), (-4), (-3), (-12), 2, (-24), (-20), (-4), (-5), (-11), 1, (-13), (-3), (-13), (-13), (-3), (-5), 5, (-16), (-21)],
  mlpOutWeight := [[(-22), (-1), 11, 16, (-4), (-34), (-33), 7, 50, 13, 42, (-41), 1, (-1), (-52), 40, 28, 6, 6, 21, 13, (-9), 1, 9], [43, (-3), 1, 0, (-10), 44, 70, (-3), (-45), 1, (-38), 49, 3, (-5), 24, (-59), (-16), 10, (-15), 4, (-3), 11, 12, 6], [(-35), 23, (-36), (-30), 0, 51, 19, (-16), 24, 5, (-83), (-16), (-1), 8, 60, 24, 19, (-1), 19, 8, 15, (-16), (-4), (-8)], [27, (-10), (-1), 3, (-29), (-9), (-21), (-1), 6, (-1), 4, 1, 6, (-6), 4, 5, (-1), 1, (-3), (-1), 20, (-26), (-4), (-3)], [9, (-12), 1, 6, 9, (-20), (-10), 3, 15, (-1), 3, (-8), 2, 5, 15, 7, (-9), (-1), (-6), (-4), 1, (-12), (-4), 7], [(-1), 14, (-5), 10, (-8), (-9), (-17), 5, 7, (-5), 15, (-1), 8, 1, (-18), (-12), (-2), 0, (-3), (-19), 10, 17, 4, 2], [31, 15, 2, (-23), (-4), (-10), (-25), (-3), (-4), 2, (-1), 14, 7, 7, (-6), 20, (-13), (-2), (-4), (-5), (-8), (-18), (-8), 4], [(-70), (-26), (-33), 10, 1, 40, 23, (-12), (-15), 23, 22, (-12), 6, (-4), 18, 0, 8, 5, 7, 27, 16, 5, (-11), (-5)]],
  mlpOutBias := [6, (-3), (-4), (-1), (-1), 0, (-3), 9]
}
def block3 : Block := {
  attentionWeight := [[3, 9, (-1), (-20), (-18), 105, (-90), 13], [(-49), 33, 22, 6, 8, (-84), 89, 24], [34, (-34), (-24), (-14), (-1), 144, 6, (-2)], [18, (-19), (-10), (-32), (-32), 6, 17, (-14)], [27, (-19), (-22), (-18), (-18), (-87), (-95), (-18)], [21, (-25), (-22), (-129), (-129), 56, 85, (-16)], [25, (-22), (-15), 139, 139, 18, 30, (-22)], [26, (-30), 8, 14, 18, 2, 70, 27]],
  attentionBias := [4, 0, 5, 1, 0, (-1), (-3), 2],
  mlpInWeight := [[(-24), 1, (-16), (-38), (-18), (-28), 15, 38], [(-12), 1, (-10), 16, 23, (-54), 86, (-53)], [(-49), 10, (-29), 52, 75, 95, (-78), (-13)], [(-51), 43, (-14), 10, (-18), (-10), 113, (-5)], [(-65), 79, (-1), 20, (-66), 91, (-82), 27], [19, (-47), (-3), (-16), 8, (-43), 57, (-2)], [38, (-68), 44, 13, (-36), 60, 69, (-1)], [21, (-1), 45, (-8), (-71), 69, (-57), 20], [(-40), 27, (-30), (-23), (-19), (-25), 51, 19], [(-44), 27, (-4), 41, (-10), 115, (-77), 6], [6, (-18), (-4), 49, 62, 51, (-73), (-46)], [4, 1, 4, 14, 31, 32, (-76), (-18)], [12, (-33), 10, 8, 12, 6, 32, (-7)], [16, (-12), 34, (-34), (-86), (-11), 82, 1], [25, (-16), 38, 28, (-40), 153, (-110), (-42)], [(-15), 6, 1, 29, (-41), 40, 89, (-2)], [(-86), 107, (-57), (-3), 2, (-32), (-71), 6], [(-6), (-5), (-1), 6, 12, 14, (-1), (-7)], [8, 13, (-1), 24, (-19), 99, (-69), 11], [(-44), 40, 7, 37, (-28), 164, (-74), 0], [3, (-29), (-8), 5, 36, 42, (-77), (-47)], [(-14), 64, (-35), 14, 40, (-56), (-1), 7], [19, (-42), 23, 5, (-35), 20, 23, (-1)], [19, (-26), (-4), 13, 24, 71, (-111), (-34)]],
  mlpInBias := [(-2), (-40), (-6), (-24), 5, 10, (-44), 21, (-7), (-16), (-10), (-24), (-5), (-3), (-7), (-9), (-17), (-8), (-5), (-4), (-18), 10, (-26), (-19)],
  mlpOutWeight := [[11, (-21), (-82), 55, (-58), 4, (-44), 27, 30, (-40), 52, 35, 3, (-17), 21, 10, 18, (-2), (-37), (-32), 40, (-18), (-23), 78], [(-16), (-1), 60, (-69), (-52), 32, (-72), 4, (-15), 68, 9, 0, 8, 44, (-93), 37, 47, 4, 2, 66, 2, (-33), (-10), (-37)], [5, 22, (-106), 28, (-80), 21, (-66), 58, 23, 23, 13, 4, 13, (-32), 27, 1, 49, 4, 19, 46, 13, (-24), (-28), 19], [1, (-45), (-19), (-17), (-133), 15, (-118), 33, 4, 44, 71, 35, 32, 49, (-92), 55, 83, (-4), (-28), 15, 60, (-55), (-62), 18], [3, (-70), 65, 12, 22, (-21), (-3), (-46), 2, (-56), 87, 50, 9, 68, (-75), 34, (-10), (-4), (-68), (-94), 68, (-20), (-10), 40], [(-2), 16, (-103), 9, (-103), 32, (-83), 77, 19, 27, 5, 5, 26, (-22), 0, 28, 65, 2, 12, 56, 23, (-13), (-36), 18], [(-8), 47, (-40), (-52), (-63), 29, (-74), 41, (-11), 90, (-81), (-48), 18, (-10), (-42), 24, 38, (-3), 50, 97, (-57), (-21), (-48), (-54)], [(-33), (-4), 69, (-63), (-14), 32, (-40), 4, (-21), 88, (-27), (-28), 14, 17, (-60), 29, 29, 1, 31, 69, (-29), (-19), (-21), (-70)]],
  mlpOutBias := [(-6), (-3), (-10), (-2), 8, (-6), (-11), (-7)]
}
def model : Model := {
  scale := 64, depth := 3,
  b1 := block1, b2 := block2, b3 := block3,
  headWeight := [[(-3), (-98), (-14), (-124), (-26), (-44), (-57), (-63)], [(-17), 87, 54, 73, (-63), 54, 131, 55], [(-61), (-8), (-71), (-96), 47, (-94), (-70), (-4)], [66, 17, 64, 146, 67, 74, (-4), 8]],
  headBias := [(-1), (-7), 6, 0],
  tied := false
}
def mInt : List Vec := [[11, (-8)], [(-2), 9], [36, 29], [(-41), 10], [15, (-8)], [(-7), 1], [1, (-1)], [(-22), (-19)], [9, (-9)], [1, 10], [33, 27], [(-41), 9], [16, (-7)], [(-7), 2], [0, 0], [(-20), (-20)], [4, (-2)], [1, 16], [25, (-3)], [(-4), 4], [9, 0], [0, 6], [20, 5], [12, 2]]
def sham0Int : List Vec := [[(-20), (-20)], [1, 16], [(-4), 4], [4, (-2)], [(-41), 9], [25, (-3)], [(-22), (-19)], [0, 6], [20, 5], [(-41), 10], [(-7), 2], [33, 27], [(-7), 1], [15, (-8)], [(-2), 9], [9, 0], [12, 2], [0, 0], [36, 29], [1, 10], [9, (-9)], [11, (-8)], [1, (-1)], [16, (-7)]]
theorem model_well_formed : wellFormed model = true := by decide
theorem v1_0 : visit1State model 0 false Op.ID = [[35, 6, 27, (-20), (-14), 5, (-15), (-36)], [(-4), (-16), (-13), (-11), (-10), 1, (-17), (-34)], [(-24), 15, 44, 28, (-1), 55, (-30), (-53)], [(-2), (-6), 8, (-14), (-3), 2, (-8), 28]] := rfl
theorem v1_1 : visit1State model 1 true Op.ID = [[27, 7, 20, (-3), (-1), (-2), (-11), (-3)], [1, (-8), 50, (-16), (-5), 1, (-9), (-25)], [(-24), 9, 25, 28, 0, 50, (-29), (-46)], [3, (-2), (-12), (-14), (-5), 0, (-8), 31]] := rfl
theorem v1_2 : visit1State model 2 false Op.ID = [[(-1), (-25), 14, (-4), (-9), (-9), (-4), 9], [19, (-11), (-19), (-10), (-14), (-5), (-9), (-27)], [(-15), 4, 32, 17, (-2), 51, (-17), (-53)], [11, (-2), 1, (-13), (-8), (-4), 2, 33]] := rfl
theorem v1_3 : visit1State model 3 true Op.ID = [[(-1), (-18), (-3), (-16), (-18), 3, (-12), (-44)], [16, (-11), 54, (-9), (-8), 2, (-5), (-29)], [(-18), 0, 36, 17, (-6), 55, (-25), (-65)], [5, (-4), (-6), (-8), (-9), 0, (-1), 26]] := rfl
theorem v2_0 : visit2State model 0 false Op.ID Op.ID = [[(-9), 34, 62, (-15), (-20), (-11), (-19), 7], [(-27), (-1), 20, (-7), (-20), (-10), (-25), 4], [8, 18, 8, 39, (-10), 25, (-27), 59], [(-21), 14, 27, (-11), (-12), (-5), (-18), 54]] := by
  unfold visit2State
  rw [v1_0]
  rfl
theorem v2_1 : visit2State model 0 false Op.ID Op.INC = [[9, 25, 33, (-8), (-5), (-4), (-14), (-13)], [(-8), (-11), (-7), (-2), (-7), 1, (-16), (-20)], [(-30), 172, 100, (-57), (-41), (-51), (-51), 96], [(-8), 4, (-2), (-8), 0, 1, (-12), 43]] := by
  unfold visit2State
  rw [v1_0]
  rfl
theorem v2_2 : visit2State model 3 true Op.ID Op.DEC = [[(-5), (-16), 0, 0, (-8), (-1), (-14), (-23)], [11, (-1), 31, (-5), (-6), 5, (-10), (-13)], [(-41), 47, (-8), 52, (-22), 22, (-39), (-28)], [26, (-15), (-6), 0, (-2), 0, (-9), 40]] := by
  unfold visit2State
  rw [v1_3]
  rfl
theorem v2_3 : visit2State model 1 true Op.ID Op.ADD2 = [[(-1), 41, 15, (-10), 1, 2, (-15), 1], [(-16), 15, 26, (-16), 5, 2, (-15), (-23)], [(-94), 152, 82, (-43), (-47), (-51), (-54), 25], [(-5), 19, (-4), (-14), 1, (-2), (-14), 36]] := by
  unfold visit2State
  rw [v1_1]
  rfl
theorem clean_0 : resumeV2Logits model (visit2State model 0 false Op.ID Op.ID) Op.ID = [393, (-192), (-33), (-185)] := by
  rw [v2_0, resumeV2Logits_query_eq]
  rfl
theorem clean_1 : resumeV2Logits model (visit2State model 0 false Op.ID Op.ID) Op.INC = [(-20), 516, 88, (-635)] := by
  rw [v2_0, resumeV2Logits_query_eq]
  rfl
theorem clean_2 : resumeV2Logits model (visit2State model 0 false Op.ID Op.ID) Op.DEC = [(-50), (-249), (-82), 396] := by
  rw [v2_0, resumeV2Logits_query_eq]
  rfl
theorem clean_3 : resumeV2Logits model (visit2State model 0 false Op.ID Op.ID) Op.ADD2 = [(-72), (-147), 362, (-153)] := by
  rw [v2_0, resumeV2Logits_query_eq]
  rfl
theorem clean_4 : resumeV2Logits model (visit2State model 0 false Op.ID Op.ID) Op.RST0 = [812, (-218), (-298), (-343)] := by
  rw [v2_0, resumeV2Logits_query_eq]
  rfl
theorem clean_5 : resumeV2Logits model (visit2State model 0 false Op.ID Op.INC) Op.ID = [(-277), 284, (-288), 283] := by
  rw [v2_1, resumeV2Logits_query_eq]
  rfl
theorem clean_6 : resumeV2Logits model (visit2State model 0 false Op.ID Op.INC) Op.INC = [215, (-214), 221, (-230)] := by
  rw [v2_1, resumeV2Logits_query_eq]
  rfl
theorem clean_7 : resumeV2Logits model (visit2State model 0 false Op.ID Op.INC) Op.DEC = [156, (-163), 155, (-156)] := by
  rw [v2_1, resumeV2Logits_query_eq]
  rfl
theorem clean_8 : resumeV2Logits model (visit2State model 0 false Op.ID Op.INC) Op.ADD2 = [(-185), 192, (-217), 195] := by
  rw [v2_1, resumeV2Logits_query_eq]
  rfl
theorem clean_9 : resumeV2Logits model (visit2State model 0 false Op.ID Op.INC) Op.RST0 = [500, (-86), (-561), 120] := by
  rw [v2_1, resumeV2Logits_query_eq]
  rfl
theorem clean_10 : resumeV2Logits model (visit2State model 3 true Op.ID Op.DEC) Op.ID = [287, (-316), 294, (-274)] := by
  rw [v2_2, resumeV2Logits_query_eq]
  rfl
theorem clean_11 : resumeV2Logits model (visit2State model 3 true Op.ID Op.DEC) Op.INC = [(-341), 302, (-272), 305] := by
  rw [v2_2, resumeV2Logits_query_eq]
  rfl
theorem clean_12 : resumeV2Logits model (visit2State model 3 true Op.ID Op.DEC) Op.DEC = [(-199), 206, (-212), 201] := by
  rw [v2_2, resumeV2Logits_query_eq]
  rfl
theorem clean_13 : resumeV2Logits model (visit2State model 3 true Op.ID Op.DEC) Op.ADD2 = [170, (-173), 171, (-189)] := by
  rw [v2_2, resumeV2Logits_query_eq]
  rfl
theorem clean_14 : resumeV2Logits model (visit2State model 3 true Op.ID Op.DEC) Op.RST0 = [1278, (-888), 71, (-500)] := by
  rw [v2_2, resumeV2Logits_query_eq]
  rfl
theorem clean_15 : resumeV2Logits model (visit2State model 1 true Op.ID Op.ADD2) Op.ID = [(-205), 215, (-234), 218] := by
  rw [v2_3, resumeV2Logits_query_eq]
  rfl
theorem clean_16 : resumeV2Logits model (visit2State model 1 true Op.ID Op.ADD2) Op.INC = [223, (-192), 231, (-281)] := by
  rw [v2_3, resumeV2Logits_query_eq]
  rfl
theorem clean_17 : resumeV2Logits model (visit2State model 1 true Op.ID Op.ADD2) Op.DEC = [235, (-243), 227, (-237)] := by
  rw [v2_3, resumeV2Logits_query_eq]
  rfl
theorem clean_18 : resumeV2Logits model (visit2State model 1 true Op.ID Op.ADD2) Op.ADD2 = [(-335), 351, (-385), 347] := by
  rw [v2_3, resumeV2Logits_query_eq]
  rfl
theorem clean_19 : resumeV2Logits model (visit2State model 1 true Op.ID Op.ADD2) Op.RST0 = [699, (-332), (-320), (-80)] := by
  rw [v2_3, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_0 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [[(-8), 33, 62, (-14), (-20), (-11), (-20), 8], [(-27), (-1), 21, (-7), (-20), (-10), (-25), 4], [9, 17, 8, 40, (-9), 26, (-26), 59], [(-21), 22, 28, (-13), (-13), (-5), (-21), 59]] := by
  rw [v1_0, v1_1]
  rfl
theorem v1p_0 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID = [463, (-243), (-9), (-230)] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_0, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_1 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [[9, 25, 33, (-8), (-5), (-4), (-14), (-13)], [(-9), (-11), (-6), (-2), (-8), 1, (-16), (-21)], [(-30), 170, 101, (-56), (-41), (-50), (-51), 96], [(-5), 10, (-1), (-8), 0, 0, (-13), 43]] := by
  rw [v1_0, v1_1]
  rfl
theorem v1p_1 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC = [251, (-234), 258, (-286)] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_1, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_2 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [[(-9), 33, 62, (-14), (-21), (-11), (-20), 7], [(-27), (-2), 20, (-6), (-20), (-10), (-25), 4], [7, 19, 9, 39, (-10), 26, (-27), 59], [(-15), 22, 28, (-11), (-13), (-6), (-17), 56]] := by
  rw [v1_0, v1_2]
  rfl
theorem v1p_2 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID = [354, (-144), (-39), (-192)] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_2, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_3 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [[7, 25, 34, (-8), (-5), (-4), (-14), (-12)], [(-9), (-12), (-6), (-2), (-7), 1, (-16), (-19)], [(-32), 172, 101, (-57), (-41), (-51), (-52), 97], [0, 11, 0, (-8), 0, 0, (-12), 44]] := by
  rw [v1_0, v1_2]
  rfl
theorem v1p_3 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC = [196, (-194), 209, (-222)] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_3, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_4 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [[(-9), 33, 61, (-14), (-21), (-11), (-20), 7], [(-27), (-2), 19, (-6), (-20), (-10), (-25), 4], [7, 19, 8, 39, (-10), 25, (-27), 59], [(-17), 18, 26, (-10), (-13), (-5), (-18), 55]] := by
  rw [v1_0, v1_3]
  rfl
theorem v1p_4 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID = [400, (-189), (-35), (-196)] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_4, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_5 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [[8, 24, 33, (-7), (-6), (-3), (-14), (-12)], [(-10), (-12), (-7), (-1), (-8), 1, (-16), (-20)], [(-32), 172, 102, (-56), (-41), (-51), (-51), 96], [(-3), 6, (-2), (-7), 0, 1, (-12), 44]] := by
  rw [v1_0, v1_3]
  rfl
theorem v1p_5 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC = [219, (-215), 228, (-242)] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_5, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_6 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [[12, 16, 16, 3, (-18), (-9), (-11), 14], [(-27), 11, 55, (-5), (-16), (-11), (-6), (-14)], [0, 34, 10, 27, (-16), 16, (-36), 62], [6, (-15), (-4), 4, (-7), (-6), (-8), 27]] := by
  rw [v1_1, v1_0]
  rfl
theorem v1p_6 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID = [(-216), 221, (-239), 221] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_6, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_7 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [[19, 9, 2, 0, (-5), 1, (-9), 1], [(-4), (-9), 28, (-9), (-4), 1, (-10), (-16)], [(-39), 196, 114, (-64), (-49), (-63), (-54), 94], [20, (-30), (-16), (-2), 0, 0, (-8), 31]] := by
  rw [v1_1, v1_0]
  rfl
theorem v1p_7 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC = [(-289), 242, (-214), 251] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_7, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_8 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [[12, 17, 15, 3, (-18), (-9), (-11), 15], [(-27), 11, 54, (-5), (-16), (-10), (-6), (-14)], [0, 35, 10, 27, (-16), 15, (-36), 65], [12, (-6), (-4), 3, (-7), (-7), (-7), 30]] := by
  rw [v1_1, v1_2]
  rfl
theorem v1p_8 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID = [(-246), 243, (-255), 243] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_8, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_9 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [[19, 9, 3, 0, (-5), 1, (-9), 2], [(-3), (-10), 28, (-9), (-5), 1, (-10), (-15)], [(-39), 196, 113, (-64), (-49), (-62), (-54), 94], [29, (-25), (-16), (-3), (-1), 0, (-8), 35]] := by
  rw [v1_1, v1_2]
  rfl
theorem v1p_9 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC = [(-289), 240, (-212), 249] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_9, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_10 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [[13, 17, 14, 4, (-18), (-9), (-11), 14], [(-27), 11, 54, (-4), (-16), (-10), (-6), (-15)], [0, 35, 9, 27, (-17), 16, (-36), 63], [10, (-11), (-4), 4, (-8), (-6), (-8), 29]] := by
  rw [v1_1, v1_3]
  rfl
theorem v1p_10 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID = [(-245), 239, (-246), 240] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_10, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_11 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [[20, 8, 3, (-1), (-5), 1, (-9), 2], [(-3), (-11), 28, (-10), (-4), 1, (-10), (-16)], [(-39), 199, 114, (-65), (-50), (-63), (-55), 95], [25, (-26), (-16), (-2), (-1), 0, (-7), 32]] := by
  rw [v1_1, v1_3]
  rfl
theorem v1p_11 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC = [(-286), 243, (-219), 250] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_11, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_12 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [[2, (-18), 7, 11, (-8), (-10), 12, (-31)], [3, (-4), (-2), 6, (-13), (-14), 1, (-34)], [(-8), 44, 9, 15, (-12), 16, (-35), 51], [22, (-24), 12, 8, 1, (-7), 11, (-1)]] := by
  rw [v1_2, v1_0]
  rfl
theorem v1p_12 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID = [182, (-376), 469, (-252)] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_12, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_13 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [[(-22), 16, 24, (-9), (-8), (-14), (-8), 0], [7, (-1), (-10), (-5), (-11), (-8), (-4), (-21)], [(-47), 206, 126, (-76), (-47), (-66), (-56), 89], [9, 2, 22, (-12), (-1), (-11), (-6), 27]] := by
  rw [v1_2, v1_0]
  rfl
theorem v1p_13 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC = [282, (-274), 278, (-288)] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_13, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_14 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [[2, (-20), 5, 11, (-8), (-10), 12, (-31)], [2, (-3), (-3), 6, (-13), (-14), (-1), (-32)], [(-8), 43, 9, 16, (-12), 16, (-35), 50], [25, (-20), 14, 6, 0, (-7), 8, 5]] := by
  rw [v1_2, v1_1]
  rfl
theorem v1p_14 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID = [104, (-288), 410, (-207)] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_14, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_15 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [[(-23), 16, 25, (-10), (-9), (-14), (-9), 2], [7, (-2), (-10), (-5), (-11), (-7), (-5), (-20)], [(-48), 207, 125, (-77), (-47), (-66), (-57), 91], [13, 3, 21, (-12), (-1), (-9), (-6), 30]] := by
  rw [v1_2, v1_1]
  rfl
theorem v1p_15 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC = [266, (-237), 283, (-318)] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_15, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_16 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [[2, (-20), 5, 11, (-8), (-10), 12, (-31)], [2, (-3), (-3), 6, (-13), (-14), (-1), (-32)], [(-8), 43, 9, 16, (-12), 16, (-35), 50], [25, (-20), 13, 7, 0, (-8), 10, 2]] := by
  rw [v1_2, v1_3]
  rfl
theorem v1p_16 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID = [137, (-328), 439, (-228)] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_16, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_17 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [[(-23), 16, 25, (-10), (-9), (-14), (-9), 2], [7, (-2), (-10), (-5), (-11), (-7), (-5), (-20)], [(-48), 207, 125, (-77), (-47), (-66), (-57), 91], [13, 5, 22, (-12), (-2), (-10), (-5), 29]] := by
  rw [v1_2, v1_3]
  rfl
theorem v1p_17 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC = [272, (-251), 288, (-315)] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_17, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_18 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [[(-29), 2, 25, (-2), (-22), (-11), (-17), (-13)], [(-12), 18, 59, 0, (-18), (-7), (-8), (-8)], [5, 31, 4, 34, (-12), 22, (-32), 62], [12, (-12), 1, 9, (-8), (-3), (-8), 33]] := by
  rw [v1_3, v1_0]
  rfl
theorem v1p_18 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID = [(-242), 257, (-288), 259] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_18, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_19 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [[(-6), (-16), 0, 0, (-9), (-1), (-15), (-23)], [9, 0, 30, (-5), (-6), 4, (-12), (-13)], [(-36), 186, 111, (-63), (-45), (-56), (-56), 105], [20, (-21), (-8), 1, (-1), 1, (-10), 39]] := by
  rw [v1_3, v1_0]
  rfl
theorem v1p_19 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC = [(-308), 264, (-228), 267] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_19, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_20 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [[(-28), 1, 26, (-2), (-22), (-11), (-18), (-12)], [(-13), 19, 59, 0, (-18), (-8), (-9), (-7)], [6, 28, 4, 35, (-12), 23, (-31), 61], [12, (-4), 1, 7, (-10), (-4), (-9), 37]] := by
  rw [v1_3, v1_1]
  rfl
theorem v1p_20 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID = [(-244), 269, (-309), 268] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_20, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_21 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [[(-6), (-16), 2, 0, (-9), (-1), (-15), (-23)], [9, 0, 31, (-5), (-7), 4, (-12), (-13)], [(-36), 186, 109, (-62), (-45), (-55), (-55), 103], [25, (-19), (-10), 2, (-2), 2, (-8), 38]] := by
  rw [v1_3, v1_1]
  rfl
theorem v1p_21 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC = [(-294), 252, (-223), 256] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_21, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_22 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [[(-30), 3, 25, (-1), (-22), (-11), (-17), (-13)], [(-13), 18, 59, 0, (-18), (-7), (-8), (-8)], [4, 31, 6, 34, (-13), 22, (-32), 63], [18, (-3), 3, 8, (-9), (-5), (-6), 35]] := by
  rw [v1_3, v1_2]
  rfl
theorem v1p_22 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID = [(-286), 299, (-330), 301] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_22, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_23 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [[(-7), (-16), 1, 0, (-9), (-1), (-15), (-23)], [9, (-1), 31, (-5), (-6), 5, (-12), (-12)], [(-37), 186, 112, (-62), (-45), (-55), (-55), 104], [28, (-14), (-9), 0, (-2), 1, (-9), 41]] := by
  rw [v1_3, v1_2]
  rfl
theorem v1p_23 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC = [(-332), 307, (-287), 302] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_23, resumeV2Logits_query_eq]
  rfl
theorem sham_dose_0 : let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); l2Sq (transportDelta model.scale sham0Int d.1 d.2) = l2Sq (transportDelta model.scale mInt d.1 d.2) := by
  rw [v1_0, v1_1]
  rfl
theorem raw_st_0 : addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2) = [[(-9), 34, 62, (-15), (-20), (-11), (-19), 7], [(-27), (-1), 20, (-7), (-20), (-10), (-25), 4], [8, 18, 8, 39, (-10), 25, (-27), 59], [(-16), 18, 27, (-11), (-12), (-5), (-18), 54]] := by
  rw [v2_0, v1_0, v1_1]
  rfl
theorem trans_st_0 : addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2) = [[(-9), 34, 66, (-18), (-20), (-12), (-19), 4], [(-27), (-1), 24, (-10), (-20), (-11), (-25), 1], [8, 18, 8, 39, (-10), 25, (-27), 59], [(-21), 15, 28, (-12), (-12), (-5), (-17), 55]] := by
  rw [v2_0, v1_0, v1_1]
  rfl
theorem sham_st_0 : addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2) = [[(-12), 35, 61, (-15), (-23), (-10), (-22), 7], [(-26), (-4), 19, (-3), (-21), (-10), (-25), 4], [8, 18, 8, 39, (-10), 25, (-27), 59], [(-20), 14, 31, (-11), (-12), (-5), (-18), 54]] := by
  rw [v2_0, v1_0, v1_1]
  rfl
theorem raw_0 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [391, (-187), (-47), (-176)] := by
  rw [raw_st_0, resumeV2Logits_query_eq]
  rfl
theorem trans_0 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID = [447, (-231), (-16), (-217)] := by
  rw [trans_st_0, resumeV2Logits_query_eq]
  rfl
theorem sham_0 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID = [344, (-161), (-81), (-115)] := by
  rw [sham_st_0, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_0 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 0 false Op.ID Op.INC)) Op.ID = [(-277), 284, (-288), 283] := by
  have h := clean_5
  rw [v2_0, v2_1, upstream_bundle_matches_donor]
  rw [v2_1] at h
  exact h
theorem raw_1 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [(-17), 518, 59, (-611)] := by
  rw [raw_st_0, resumeV2Logits_query_eq]
  rfl
theorem trans_1 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC = [(-58), 588, 77, (-661)] := by
  rw [trans_st_0, resumeV2Logits_query_eq]
  rfl
theorem sham_1 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC = [12, 450, 79, (-585)] := by
  rw [sham_st_0, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_1 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 0 false Op.ID Op.INC)) Op.INC = [215, (-214), 221, (-230)] := by
  have h := clean_6
  rw [v2_0, v2_1, upstream_bundle_matches_donor]
  rw [v2_1] at h
  exact h
theorem raw_2 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.DEC = [(-35), (-267), (-71), 386] := by
  rw [raw_st_0, resumeV2Logits_query_eq]
  rfl
theorem trans_2 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC = [(-70), (-262), (-114), 463] := by
  rw [trans_st_0, resumeV2Logits_query_eq]
  rfl
theorem sham_2 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC = [(-11), (-303), (-46), 378] := by
  rw [sham_st_0, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_2 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 0 false Op.ID Op.INC)) Op.DEC = [156, (-163), 155, (-156)] := by
  have h := clean_7
  rw [v2_0, v2_1, upstream_bundle_matches_donor]
  rw [v2_1] at h
  exact h
theorem raw_3 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2 = [(-71), (-138), 333, (-138)] := by
  rw [raw_st_0, resumeV2Logits_query_eq]
  rfl
theorem trans_3 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2 = [(-51), (-183), 409, (-186)] := by
  rw [trans_st_0, resumeV2Logits_query_eq]
  rfl
theorem sham_3 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2 = [(-100), (-101), 277, (-86)] := by
  rw [sham_st_0, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_3 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 0 false Op.ID Op.INC)) Op.ADD2 = [(-185), 192, (-217), 195] := by
  have h := clean_8
  rw [v2_0, v2_1, upstream_bundle_matches_donor]
  rw [v2_1] at h
  exact h
theorem raw_4 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.RST0 = [835, (-220), (-327), (-337)] := by
  rw [raw_st_0, resumeV2Logits_query_eq]
  rfl
theorem trans_4 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0 = [813, (-174), (-312), (-378)] := by
  rw [trans_st_0, resumeV2Logits_query_eq]
  rfl
theorem sham_4 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0 = [842, (-286), (-315), (-282)] := by
  rw [sham_st_0, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_4 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 0 false Op.ID Op.INC)) Op.RST0 = [500, (-86), (-561), 120] := by
  have h := clean_9
  rw [v2_0, v2_1, upstream_bundle_matches_donor]
  rw [v2_1] at h
  exact h
theorem sham_dose_1 : let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); l2Sq (transportDelta model.scale sham0Int d.1 d.2) = l2Sq (transportDelta model.scale mInt d.1 d.2) := by
  rw [v1_0, v1_2]
  rfl
theorem raw_st_1 : addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2) = [[(-9), 34, 62, (-15), (-20), (-11), (-19), 7], [(-27), (-1), 20, (-7), (-20), (-10), (-25), 4], [8, 18, 8, 39, (-10), 25, (-27), 59], [(-8), 18, 27, (-11), (-12), (-5), (-18), 54]] := by
  rw [v2_0, v1_0, v1_2]
  rfl
theorem trans_st_1 : addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2) = [[(-8), 34, 71, (-23), (-18), (-13), (-19), 1], [(-26), (-1), 28, (-15), (-18), (-12), (-25), (-2)], [8, 18, 8, 39, (-10), 25, (-27), 59], [(-21), 15, 31, (-12), (-11), (-5), (-14), 56]] := by
  rw [v2_0, v1_0, v1_2]
  rfl
theorem sham_st_1 : addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2) = [[(-15), 35, 61, (-15), (-28), (-7), (-25), 7], [(-23), (-9), 18, 1, (-22), (-8), (-25), 5], [8, 18, 8, 39, (-10), 25, (-27), 59], [(-19), 14, 36, (-11), (-11), (-4), (-18), 56]] := by
  rw [v2_0, v1_0, v1_2]
  rfl
theorem raw_5 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [407, (-191), (-88), (-149)] := by
  rw [raw_st_1, resumeV2Logits_query_eq]
  rfl
theorem trans_5 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID = [542, (-301), 47, (-307)] := by
  rw [trans_st_1, resumeV2Logits_query_eq]
  rfl
theorem sham_5 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID = [572, (-296), (-56), (-237)] := by
  rw [sham_st_1, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_5 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 3 true Op.ID Op.DEC)) Op.ID = [287, (-316), 294, (-274)] := by
  have h := clean_10
  rw [v2_0, v2_2, upstream_bundle_matches_donor]
  rw [v2_2] at h
  exact h
theorem raw_6 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [27, 442, 81, (-599)] := by
  rw [raw_st_1, resumeV2Logits_query_eq]
  rfl
theorem trans_6 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC = [(-136), 732, 81, (-738)] := by
  rw [trans_st_1, resumeV2Logits_query_eq]
  rfl
theorem sham_6 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC = [(-41), 610, (-4), (-616)] := by
  rw [sham_st_1, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_6 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 3 true Op.ID Op.DEC)) Op.INC = [(-341), 302, (-272), 305] := by
  have h := clean_11
  rw [v2_0, v2_2, upstream_bundle_matches_donor]
  rw [v2_2] at h
  exact h
theorem raw_7 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.DEC = [29, (-344), (-16), 343] := by
  rw [raw_st_1, resumeV2Logits_query_eq]
  rfl
theorem trans_7 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC = [(-116), (-249), (-159), 545] := by
  rw [trans_st_1, resumeV2Logits_query_eq]
  rfl
theorem sham_7 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC = [1, (-352), (-87), 462] := by
  rw [sham_st_1, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_7 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 3 true Op.ID Op.DEC)) Op.DEC = [(-199), 206, (-212), 201] := by
  have h := clean_12
  rw [v2_0, v2_2, upstream_bundle_matches_donor]
  rw [v2_2] at h
  exact h
theorem raw_8 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2 = [(-89), (-109), 270, (-87)] := by
  rw [raw_st_1, resumeV2Logits_query_eq]
  rfl
theorem trans_8 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2 = [(-33), (-241), 535, (-272)] := by
  rw [trans_st_1, resumeV2Logits_query_eq]
  rfl
theorem sham_8 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2 = [(-22), (-205), 372, (-149)] := by
  rw [sham_st_1, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_8 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 3 true Op.ID Op.DEC)) Op.ADD2 = [170, (-173), 171, (-189)] := by
  have h := clean_13
  rw [v2_0, v2_2, upstream_bundle_matches_donor]
  rw [v2_2] at h
  exact h
theorem raw_9 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.RST0 = [910, (-301), (-350), (-306)] := by
  rw [raw_st_1, resumeV2Logits_query_eq]
  rfl
theorem trans_9 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0 = [763, (-86), (-299), (-433)] := by
  rw [trans_st_1, resumeV2Logits_query_eq]
  rfl
theorem sham_9 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0 = [1001, (-327), (-357), (-363)] := by
  rw [sham_st_1, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_9 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 3 true Op.ID Op.DEC)) Op.RST0 = [1278, (-888), 71, (-500)] := by
  have h := clean_14
  rw [v2_0, v2_2, upstream_bundle_matches_donor]
  rw [v2_2] at h
  exact h
theorem sham_dose_2 : let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); l2Sq (transportDelta model.scale sham0Int d.1 d.2) = l2Sq (transportDelta model.scale mInt d.1 d.2) := by
  rw [v1_0, v1_3]
  rfl
theorem raw_st_2 : addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2) = [[(-9), 34, 62, (-15), (-20), (-11), (-19), 7], [(-27), (-1), 20, (-7), (-20), (-10), (-25), 4], [8, 18, 8, 39, (-10), 25, (-27), 59], [(-14), 16, 27, (-11), (-12), (-5), (-18), 54]] := by
  rw [v2_0, v1_0, v1_3]
  rfl
theorem trans_st_2 : addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2) = [[(-9), 34, 66, (-20), (-19), (-12), (-19), 4], [(-27), (-1), 24, (-12), (-19), (-11), (-25), 1], [8, 18, 8, 39, (-10), 25, (-27), 59], [(-21), 14, 29, (-12), (-12), (-5), (-16), 55]] := by
  rw [v2_0, v1_0, v1_3]
  rfl
theorem sham_st_2 : addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2) = [[(-12), 34, 61, (-15), (-25), (-9), (-22), 7], [(-25), (-6), 19, (-3), (-21), (-9), (-25), 4], [8, 18, 8, 39, (-10), 25, (-27), 59], [(-20), 14, 31, (-11), (-12), (-5), (-18), 55]] := by
  rw [v2_0, v1_0, v1_3]
  rfl
theorem raw_10 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [386, (-181), (-74), (-149)] := by
  rw [raw_st_2, resumeV2Logits_query_eq]
  rfl
theorem trans_10 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID = [559, (-298), 22, (-303)] := by
  rw [trans_st_2, resumeV2Logits_query_eq]
  rfl
theorem sham_10 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID = [501, (-265), (-51), (-200)] := by
  rw [sham_st_2, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_10 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 1 true Op.ID Op.ADD2)) Op.ID = [(-205), 215, (-234), 218] := by
  have h := clean_15
  rw [v2_0, v2_3, upstream_bundle_matches_donor]
  rw [v2_3] at h
  exact h
theorem raw_11 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [10, 471, 77, (-609)] := by
  rw [raw_st_2, resumeV2Logits_query_eq]
  rfl
theorem trans_11 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC = [(-123), 733, 53, (-724)] := by
  rw [trans_st_2, resumeV2Logits_query_eq]
  rfl
theorem sham_11 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC = [(-45), 573, 41, (-620)] := by
  rw [sham_st_2, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_11 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 1 true Op.ID Op.ADD2)) Op.INC = [223, (-192), 231, (-281)] := by
  have h := clean_16
  rw [v2_0, v2_3, upstream_bundle_matches_donor]
  rw [v2_3] at h
  exact h
theorem raw_12 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.DEC = [(-11), (-306), (-50), 381] := by
  rw [raw_st_2, resumeV2Logits_query_eq]
  rfl
theorem trans_12 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC = [(-89), (-246), (-147), 500] := by
  rw [trans_st_2, resumeV2Logits_query_eq]
  rfl
theorem sham_12 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC = [(-9), (-368), (-65), 466] := by
  rw [sham_st_2, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_12 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 1 true Op.ID Op.ADD2)) Op.DEC = [235, (-243), 227, (-237)] := by
  have h := clean_17
  rw [v2_0, v2_3, upstream_bundle_matches_donor]
  rw [v2_3] at h
  exact h
theorem raw_13 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2 = [(-83), (-122), 301, (-110)] := by
  rw [raw_st_2, resumeV2Logits_query_eq]
  rfl
theorem trans_13 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2 = [(-5), (-260), 527, (-273)] := by
  rw [trans_st_2, resumeV2Logits_query_eq]
  rfl
theorem sham_13 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2 = [(-54), (-193), 385, (-146)] := by
  rw [sham_st_2, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_13 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 1 true Op.ID Op.ADD2)) Op.ADD2 = [(-335), 351, (-385), 347] := by
  have h := clean_18
  rw [v2_0, v2_3, upstream_bundle_matches_donor]
  rw [v2_3] at h
  exact h
theorem raw_14 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.RST0 = [866, (-265), (-331), (-318)] := by
  rw [raw_st_2, resumeV2Logits_query_eq]
  rfl
theorem trans_14 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0 = [829, (-126), (-304), (-455)] := by
  rw [trans_st_2, resumeV2Logits_query_eq]
  rfl
theorem sham_14 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0 = [911, (-305), (-320), (-330)] := by
  rw [sham_st_2, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_14 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 1 true Op.ID Op.ADD2)) Op.RST0 = [699, (-332), (-320), (-80)] := by
  have h := clean_19
  rw [v2_0, v2_3, upstream_bundle_matches_donor]
  rw [v2_3] at h
  exact h
theorem sham_dose_3 : let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); l2Sq (transportDelta model.scale sham0Int d.1 d.2) = l2Sq (transportDelta model.scale mInt d.1 d.2) := by
  rw [v1_1, v1_0]
  rfl
theorem raw_st_3 : addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2) = [[9, 25, 33, (-8), (-5), (-4), (-14), (-13)], [(-8), (-11), (-7), (-2), (-7), 1, (-16), (-20)], [(-30), 172, 100, (-57), (-41), (-51), (-51), 96], [(-13), 0, (-2), (-8), 0, 1, (-12), 43]] := by
  rw [v2_1, v1_1, v1_0]
  rfl
theorem trans_st_3 : addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2) = [[8, 24, 28, (-6), (-6), (-4), (-15), (-11)], [(-9), (-12), (-12), 0, (-8), 1, (-16), (-18)], [(-30), 172, 100, (-57), (-41), (-51), (-51), 96], [(-9), 2, (-4), (-8), (-1), 0, (-14), 41]] := by
  rw [v2_1, v1_1, v1_0]
  rfl
theorem sham_st_3 : addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2) = [[11, 23, 33, (-9), (-3), (-6), (-12), (-14)], [(-10), (-9), (-7), (-7), (-7), 0, (-17), (-21)], [(-30), 172, 100, (-57), (-41), (-51), (-51), 96], [(-10), 4, (-7), (-9), (-1), 0, (-13), 42]] := by
  rw [v2_1, v1_1, v1_0]
  rfl
theorem raw_15 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [(-271), 280, (-282), 276] := by
  rw [raw_st_3, resumeV2Logits_query_eq]
  rfl
theorem trans_15 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID = [(-256), 269, (-280), 268] := by
  rw [trans_st_3, resumeV2Logits_query_eq]
  rfl
theorem sham_15 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID = [(-233), 265, (-295), 259] := by
  rw [sham_st_3, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_15 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 0 false Op.ID Op.ID)) Op.ID = [393, (-192), (-33), (-185)] := by
  have h := clean_0
  rw [v2_1, v2_0, upstream_bundle_matches_donor]
  rw [v2_0] at h
  exact h
theorem raw_16 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [223, (-225), 225, (-228)] := by
  rw [raw_st_3, resumeV2Logits_query_eq]
  rfl
theorem trans_16 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC = [194, (-186), 195, (-211)] := by
  rw [trans_st_3, resumeV2Logits_query_eq]
  rfl
theorem sham_16 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC = [277, (-252), 268, (-306)] := by
  rw [sham_st_3, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_16 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 0 false Op.ID Op.ID)) Op.INC = [(-20), 516, 88, (-635)] := by
  have h := clean_1
  rw [v2_1, v2_0, upstream_bundle_matches_donor]
  rw [v2_0] at h
  exact h
theorem raw_17 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.DEC = [155, (-159), 154, (-157)] := by
  rw [raw_st_3, resumeV2Logits_query_eq]
  rfl
theorem trans_17 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC = [157, (-164), 153, (-154)] := by
  rw [trans_st_3, resumeV2Logits_query_eq]
  rfl
theorem sham_17 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC = [194, (-217), 199, (-186)] := by
  rw [sham_st_3, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_17 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 0 false Op.ID Op.ID)) Op.DEC = [(-50), (-249), (-82), 396] := by
  have h := clean_2
  rw [v2_1, v2_0, upstream_bundle_matches_donor]
  rw [v2_0] at h
  exact h
theorem raw_18 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2 = [(-189), 198, (-225), 202] := by
  rw [raw_st_3, resumeV2Logits_query_eq]
  rfl
theorem trans_18 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2 = [(-163), 165, (-190), 173] := by
  rw [trans_st_3, resumeV2Logits_query_eq]
  rfl
theorem sham_18 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2 = [(-231), 209, (-216), 222] := by
  rw [sham_st_3, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_18 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 0 false Op.ID Op.ID)) Op.ADD2 = [(-72), (-147), 362, (-153)] := by
  have h := clean_3
  rw [v2_1, v2_0, upstream_bundle_matches_donor]
  rw [v2_0] at h
  exact h
theorem raw_19 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.RST0 = [489, (-82), (-560), 127] := by
  rw [raw_st_3, resumeV2Logits_query_eq]
  rfl
theorem trans_19 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0 = [497, (-164), (-587), 234] := by
  rw [trans_st_3, resumeV2Logits_query_eq]
  rfl
theorem sham_19 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0 = [495, (-100), (-572), 149] := by
  rw [sham_st_3, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_19 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 0 false Op.ID Op.ID)) Op.RST0 = [812, (-218), (-298), (-343)] := by
  have h := clean_4
  rw [v2_1, v2_0, upstream_bundle_matches_donor]
  rw [v2_0] at h
  exact h
theorem sham_dose_4 : let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); l2Sq (transportDelta model.scale sham0Int d.1 d.2) = l2Sq (transportDelta model.scale mInt d.1 d.2) := by
  rw [v1_1, v1_2]
  rfl
theorem raw_st_4 : addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2) = [[9, 25, 33, (-8), (-5), (-4), (-14), (-13)], [(-8), (-11), (-7), (-2), (-7), 1, (-16), (-20)], [(-30), 172, 100, (-57), (-41), (-51), (-51), 96], [0, 4, (-2), (-8), 0, 1, (-12), 43]] := by
  rw [v2_1, v1_1, v1_2]
  rfl
theorem trans_st_4 : addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2) = [[10, 24, 37, (-14), (-4), (-5), (-14), (-16)], [(-7), (-11), (-3), (-8), (-5), 0, (-16), (-23)], [(-30), 172, 100, (-57), (-41), (-51), (-51), 96], [(-8), 4, 1, (-9), 1, 1, (-10), 44]] := by
  rw [v2_1, v1_1, v1_2]
  rfl
theorem sham_st_4 : addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2) = [[6, 25, 32, (-8), (-11), (-1), (-17), (-13)], [(-6), (-17), (-8), 2, (-8), 2, (-17), (-19)], [(-30), 172, 100, (-57), (-41), (-51), (-51), 96], [(-7), 4, 2, (-8), 1, 2, (-12), 45]] := by
  rw [v2_1, v1_1, v1_2]
  rfl
theorem raw_20 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [(-251), 260, (-273), 263] := by
  rw [raw_st_4, resumeV2Logits_query_eq]
  rfl
theorem trans_20 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID = [(-277), 305, (-325), 297] := by
  rw [trans_st_4, resumeV2Logits_query_eq]
  rfl
theorem sham_20 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID = [(-233), 263, (-289), 261] := by
  rw [sham_st_4, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_20 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 3 true Op.ID Op.DEC)) Op.ID = [287, (-316), 294, (-274)] := by
  have h := clean_10
  rw [v2_1, v2_2, upstream_bundle_matches_donor]
  rw [v2_2] at h
  exact h
theorem raw_21 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [175, (-172), 181, (-194)] := by
  rw [raw_st_4, resumeV2Logits_query_eq]
  rfl
theorem trans_21 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC = [273, (-260), 284, (-305)] := by
  rw [trans_st_4, resumeV2Logits_query_eq]
  rfl
theorem sham_21 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC = [225, (-210), 219, (-241)] := by
  rw [sham_st_4, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_21 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 3 true Op.ID Op.DEC)) Op.INC = [(-341), 302, (-272), 305] := by
  have h := clean_11
  rw [v2_1, v2_2, upstream_bundle_matches_donor]
  rw [v2_2] at h
  exact h
theorem raw_22 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.DEC = [129, (-139), 127, (-126)] := by
  rw [raw_st_4, resumeV2Logits_query_eq]
  rfl
theorem trans_22 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC = [155, (-169), 157, (-149)] := by
  rw [trans_st_4, resumeV2Logits_query_eq]
  rfl
theorem sham_22 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC = [124, (-139), 123, (-112)] := by
  rw [sham_st_4, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_22 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 3 true Op.ID Op.DEC)) Op.DEC = [(-199), 206, (-212), 201] := by
  have h := clean_12
  rw [v2_1, v2_2, upstream_bundle_matches_donor]
  rw [v2_2] at h
  exact h
theorem raw_23 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2 = [(-132), 132, (-156), 139] := by
  rw [raw_st_4, resumeV2Logits_query_eq]
  rfl
theorem trans_23 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2 = [(-195), 195, (-219), 206] := by
  rw [trans_st_4, resumeV2Logits_query_eq]
  rfl
theorem sham_23 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2 = [(-134), 130, (-151), 142] := by
  rw [sham_st_4, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_23 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 3 true Op.ID Op.DEC)) Op.ADD2 = [170, (-173), 171, (-189)] := by
  have h := clean_13
  rw [v2_1, v2_2, upstream_bundle_matches_donor]
  rw [v2_2] at h
  exact h
theorem raw_24 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.RST0 = [534, (-134), (-585), 156] := by
  rw [raw_st_4, resumeV2Logits_query_eq]
  rfl
theorem trans_24 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0 = [527, 14, (-625), 48] := by
  rw [trans_st_4, resumeV2Logits_query_eq]
  rfl
theorem sham_24 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0 = [596, (-138), (-603), 117] := by
  rw [sham_st_4, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_24 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 3 true Op.ID Op.DEC)) Op.RST0 = [1278, (-888), 71, (-500)] := by
  have h := clean_14
  rw [v2_1, v2_2, upstream_bundle_matches_donor]
  rw [v2_2] at h
  exact h
theorem sham_dose_5 : let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); l2Sq (transportDelta model.scale sham0Int d.1 d.2) = l2Sq (transportDelta model.scale mInt d.1 d.2) := by
  rw [v1_1, v1_3]
  rfl
theorem raw_st_5 : addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2) = [[9, 25, 33, (-8), (-5), (-4), (-14), (-13)], [(-8), (-11), (-7), (-2), (-7), 1, (-16), (-20)], [(-30), 172, 100, (-57), (-41), (-51), (-51), 96], [(-6), 2, (-2), (-8), 0, 1, (-12), 43]] := by
  rw [v2_1, v1_1, v1_3]
  rfl
theorem trans_st_5 : addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2) = [[9, 24, 33, (-10), (-5), (-5), (-14), (-14)], [(-8), (-12), (-7), (-4), (-7), 0, (-16), (-20)], [(-30), 172, 100, (-57), (-41), (-51), (-51), 96], [(-8), 3, (-2), (-9), 0, 0, (-12), 43]] := by
  rw [v2_1, v1_1, v1_3]
  rfl
theorem sham_st_5 : addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2) = [[9, 24, 32, (-8), (-7), (-4), (-15), (-14)], [(-8), (-13), (-8), (-2), (-8), 1, (-17), (-20)], [(-30), 172, 100, (-57), (-41), (-51), (-51), 96], [(-8), 4, (-2), (-9), 0, 1, (-12), 43]] := by
  rw [v2_1, v1_1, v1_3]
  rfl
theorem raw_25 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [(-275), 282, (-287), 281] := by
  rw [raw_st_5, resumeV2Logits_query_eq]
  rfl
theorem trans_25 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID = [(-259), 277, (-291), 274] := by
  rw [trans_st_5, resumeV2Logits_query_eq]
  rfl
theorem sham_25 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID = [(-274), 298, (-315), 291] := by
  rw [sham_st_5, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_25 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 1 true Op.ID Op.ADD2)) Op.ID = [(-205), 215, (-234), 218] := by
  have h := clean_15
  rw [v2_1, v2_3, upstream_bundle_matches_donor]
  rw [v2_3] at h
  exact h
theorem raw_26 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [188, (-187), 198, (-207)] := by
  rw [raw_st_5, resumeV2Logits_query_eq]
  rfl
theorem trans_26 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC = [233, (-227), 240, (-255)] := by
  rw [trans_st_5, resumeV2Logits_query_eq]
  rfl
theorem sham_26 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC = [244, (-233), 249, (-268)] := by
  rw [sham_st_5, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_26 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 1 true Op.ID Op.ADD2)) Op.INC = [223, (-192), 231, (-281)] := by
  have h := clean_16
  rw [v2_1, v2_3, upstream_bundle_matches_donor]
  rw [v2_3] at h
  exact h
theorem raw_27 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.DEC = [146, (-151), 142, (-144)] := by
  rw [raw_st_5, resumeV2Logits_query_eq]
  rfl
theorem trans_27 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC = [175, (-186), 175, (-173)] := by
  rw [trans_st_5, resumeV2Logits_query_eq]
  rfl
theorem sham_27 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC = [152, (-165), 152, (-146)] := by
  rw [sham_st_5, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_27 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 1 true Op.ID Op.ADD2)) Op.DEC = [235, (-243), 227, (-237)] := by
  have h := clean_17
  rw [v2_1, v2_3, upstream_bundle_matches_donor]
  rw [v2_3] at h
  exact h
theorem raw_28 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2 = [(-165), 170, (-195), 174] := by
  rw [raw_st_5, resumeV2Logits_query_eq]
  rfl
theorem trans_28 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2 = [(-186), 188, (-215), 198] := by
  rw [trans_st_5, resumeV2Logits_query_eq]
  rfl
theorem sham_28 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2 = [(-180), 180, (-205), 190] := by
  rw [sham_st_5, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_28 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 1 true Op.ID Op.ADD2)) Op.ADD2 = [(-335), 351, (-385), 347] := by
  have h := clean_18
  rw [v2_1, v2_3, upstream_bundle_matches_donor]
  rw [v2_3] at h
  exact h
theorem raw_29 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.RST0 = [505, (-104), (-582), 154] := by
  rw [raw_st_5, resumeV2Logits_query_eq]
  rfl
theorem trans_29 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0 = [474, (-76), (-582), 158] := by
  rw [trans_st_5, resumeV2Logits_query_eq]
  rfl
theorem sham_29 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0 = [508, (-57), (-620), 140] := by
  rw [sham_st_5, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_29 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 1 true Op.ID Op.ADD2)) Op.RST0 = [699, (-332), (-320), (-80)] := by
  have h := clean_19
  rw [v2_1, v2_3, upstream_bundle_matches_donor]
  rw [v2_3] at h
  exact h
theorem sham_dose_6 : let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); l2Sq (transportDelta model.scale sham0Int d.1 d.2) = l2Sq (transportDelta model.scale mInt d.1 d.2) := by
  rw [v1_2, v1_0]
  rfl
theorem raw_st_6 : addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2) = [[(-5), (-16), 0, 0, (-8), (-1), (-14), (-23)], [11, (-1), 31, (-5), (-6), 5, (-10), (-13)], [(-41), 47, (-8), 52, (-22), 22, (-39), (-28)], [13, (-19), (-6), 0, (-2), 0, (-9), 40]] := by
  rw [v2_2, v1_2, v1_0]
  rfl
theorem trans_st_6 : addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2) = [[(-7), (-17), (-10), 7, (-11), 0, (-15), (-18)], [9, (-2), 22, 2, (-9), 6, (-10), (-8)], [(-41), 47, (-8), 52, (-22), 22, (-39), (-28)], [25, (-17), (-11), 0, (-4), (-1), (-14), 37]] := by
  rw [v2_2, v1_2, v1_0]
  rfl
theorem sham_st_6 : addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2) = [[0, (-18), 0, (-1), (-1), (-6), (-9), (-24)], [6, 6, 32, (-14), (-5), 2, (-11), (-15)], [(-41), 47, (-8), 52, (-22), 22, (-39), (-28)], [23, (-15), (-16), (-1), (-4), (-2), (-10), 37]] := by
  rw [v2_2, v1_2, v1_0]
  rfl
theorem raw_30 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [254, (-279), 268, (-248)] := by
  rw [raw_st_6, resumeV2Logits_query_eq]
  rfl
theorem trans_30 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID = [273, (-309), 296, (-269)] := by
  rw [trans_st_6, resumeV2Logits_query_eq]
  rfl
theorem sham_30 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID = [143, (-170), 157, (-142)] := by
  rw [sham_st_6, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_30 : resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.ID)) Op.ID = [393, (-192), (-33), (-185)] := by
  have h := clean_0
  rw [v2_2, v2_0, upstream_bundle_matches_donor]
  rw [v2_0] at h
  exact h
theorem raw_31 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [(-315), 275, (-250), 287] := by
  rw [raw_st_6, resumeV2Logits_query_eq]
  rfl
theorem trans_31 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC = [(-300), 258, (-225), 260] := by
  rw [trans_st_6, resumeV2Logits_query_eq]
  rfl
theorem sham_31 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC = [(-174), 141, (-136), 155] := by
  rw [sham_st_6, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_31 : resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.ID)) Op.INC = [(-20), 516, 88, (-635)] := by
  have h := clean_1
  rw [v2_2, v2_0, upstream_bundle_matches_donor]
  rw [v2_0] at h
  exact h
theorem raw_32 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.DEC = [(-171), 180, (-180), 169] := by
  rw [raw_st_6, resumeV2Logits_query_eq]
  rfl
theorem trans_32 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC = [(-196), 204, (-211), 196] := by
  rw [trans_st_6, resumeV2Logits_query_eq]
  rfl
theorem sham_32 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC = [(-100), 98, (-106), 94] := by
  rw [sham_st_6, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_32 : resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.ID)) Op.DEC = [(-50), (-249), (-82), 396] := by
  have h := clean_2
  rw [v2_2, v2_0, upstream_bundle_matches_donor]
  rw [v2_0] at h
  exact h
theorem raw_33 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2 = [162, (-161), 151, (-169)] := by
  rw [raw_st_6, resumeV2Logits_query_eq]
  rfl
theorem trans_33 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2 = [186, (-185), 181, (-203)] := by
  rw [trans_st_6, resumeV2Logits_query_eq]
  rfl
theorem sham_33 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2 = [102, (-108), 92, (-113)] := by
  rw [sham_st_6, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_33 : resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.ID)) Op.ADD2 = [(-72), (-147), 362, (-153)] := by
  have h := clean_3
  rw [v2_2, v2_0, upstream_bundle_matches_donor]
  rw [v2_0] at h
  exact h
theorem raw_34 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.RST0 = [1189, (-804), 37, (-458)] := by
  rw [raw_st_6, resumeV2Logits_query_eq]
  rfl
theorem trans_34 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0 = [1187, (-873), 79, (-427)] := by
  rw [trans_st_6, resumeV2Logits_query_eq]
  rfl
theorem sham_34 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0 = [1050, (-736), (-90), (-260)] := by
  rw [sham_st_6, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_34 : resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.ID)) Op.RST0 = [812, (-218), (-298), (-343)] := by
  have h := clean_4
  rw [v2_2, v2_0, upstream_bundle_matches_donor]
  rw [v2_0] at h
  exact h
theorem sham_dose_7 : let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); l2Sq (transportDelta model.scale sham0Int d.1 d.2) = l2Sq (transportDelta model.scale mInt d.1 d.2) := by
  rw [v1_2, v1_1]
  rfl
theorem raw_st_7 : addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2) = [[(-5), (-16), 0, 0, (-8), (-1), (-14), (-23)], [11, (-1), 31, (-5), (-6), 5, (-10), (-13)], [(-41), 47, (-8), 52, (-22), 22, (-39), (-28)], [18, (-15), (-6), 0, (-2), 0, (-9), 40]] := by
  rw [v2_2, v1_2, v1_1]
  rfl
theorem trans_st_7 : addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2) = [[(-7), (-16), (-5), 5, (-10), (-1), (-15), (-21)], [9, (-2), 26, 0, (-8), 5, (-10), (-11)], [(-41), 47, (-8), 52, (-22), 22, (-39), (-28)], [25, (-16), (-10), 0, (-4), 0, (-12), 38]] := by
  rw [v2_2, v1_2, v1_1]
  rfl
theorem sham_st_7 : addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2) = [[(-3), (-17), 0, (-1), (-3), (-5), (-12), (-23)], [8, 4, 31, (-10), (-6), 3, (-10), (-15)], [(-41), 47, (-8), 52, (-22), 22, (-39), (-28)], [24, (-15), (-11), (-1), (-4), (-2), (-10), 38]] := by
  rw [v2_2, v1_2, v1_1]
  rfl
theorem raw_35 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [238, (-264), 248, (-229)] := by
  rw [raw_st_7, resumeV2Logits_query_eq]
  rfl
theorem trans_35 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID = [280, (-313), 294, (-272)] := by
  rw [trans_st_7, resumeV2Logits_query_eq]
  rfl
theorem sham_35 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID = [181, (-202), 179, (-170)] := by
  rw [sham_st_7, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_35 : resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.INC)) Op.ID = [(-277), 284, (-288), 283] := by
  have h := clean_5
  rw [v2_2, v2_1, upstream_bundle_matches_donor]
  rw [v2_1] at h
  exact h
theorem raw_36 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [(-318), 279, (-253), 288] := by
  rw [raw_st_7, resumeV2Logits_query_eq]
  rfl
theorem trans_36 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC = [(-328), 288, (-258), 291] := by
  rw [trans_st_7, resumeV2Logits_query_eq]
  rfl
theorem sham_36 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC = [(-237), 210, (-202), 217] := by
  rw [sham_st_7, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_36 : resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.INC)) Op.INC = [215, (-214), 221, (-230)] := by
  have h := clean_6
  rw [v2_2, v2_1, upstream_bundle_matches_donor]
  rw [v2_1] at h
  exact h
theorem raw_37 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.DEC = [(-169), 176, (-179), 168] := by
  rw [raw_st_7, resumeV2Logits_query_eq]
  rfl
theorem trans_37 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC = [(-192), 198, (-207), 194] := by
  rw [trans_st_7, resumeV2Logits_query_eq]
  rfl
theorem sham_37 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC = [(-122), 122, (-132), 122] := by
  rw [sham_st_7, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_37 : resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.INC)) Op.DEC = [156, (-163), 155, (-156)] := by
  have h := clean_7
  rw [v2_2, v2_1, upstream_bundle_matches_donor]
  rw [v2_1] at h
  exact h
theorem raw_38 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2 = [180, (-183), 175, (-191)] := by
  rw [raw_st_7, resumeV2Logits_query_eq]
  rfl
theorem trans_38 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2 = [182, (-184), 180, (-200)] := by
  rw [trans_st_7, resumeV2Logits_query_eq]
  rfl
theorem sham_38 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2 = [134, (-141), 129, (-147)] := by
  rw [sham_st_7, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_38 : resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.INC)) Op.ADD2 = [(-185), 192, (-217), 195] := by
  have h := clean_8
  rw [v2_2, v2_1, upstream_bundle_matches_donor]
  rw [v2_1] at h
  exact h
theorem raw_39 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.RST0 = [1196, (-804), 22, (-450)] := by
  rw [raw_st_7, resumeV2Logits_query_eq]
  rfl
theorem trans_39 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0 = [1257, (-926), 68, (-434)] := by
  rw [trans_st_7, resumeV2Logits_query_eq]
  rfl
theorem sham_39 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0 = [1119, (-764), (-61), (-331)] := by
  rw [sham_st_7, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_39 : resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.INC)) Op.RST0 = [500, (-86), (-561), 120] := by
  have h := clean_9
  rw [v2_2, v2_1, upstream_bundle_matches_donor]
  rw [v2_1] at h
  exact h
theorem sham_dose_8 : let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); l2Sq (transportDelta model.scale sham0Int d.1 d.2) = l2Sq (transportDelta model.scale mInt d.1 d.2) := by
  rw [v1_2, v1_3]
  rfl
theorem raw_st_8 : addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2) = [[(-5), (-16), 0, 0, (-8), (-1), (-14), (-23)], [11, (-1), 31, (-5), (-6), 5, (-10), (-13)], [(-41), 47, (-8), 52, (-22), 22, (-39), (-28)], [20, (-17), (-6), 0, (-2), 0, (-9), 40]] := by
  rw [v2_2, v1_2, v1_3]
  rfl
theorem trans_st_8 : addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2) = [[(-6), (-17), (-5), 3, (-10), (-1), (-15), (-21)], [10, (-2), 27, (-2), (-8), 5, (-10), (-11)], [(-41), 47, (-8), 52, (-22), 22, (-39), (-28)], [25, (-16), (-9), 0, (-3), (-1), (-12), 38]] := by
  rw [v2_2, v1_2, v1_3]
  rfl
theorem sham_st_8 : addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2) = [[(-3), (-17), 0, (-1), (-5), (-4), (-12), (-24)], [8, 2, 31, (-9), (-6), 3, (-11), (-14)], [(-41), 47, (-8), 52, (-22), 22, (-39), (-28)], [24, (-15), (-11), (-1), (-3), (-1), (-10), 38]] := by
  rw [v2_2, v1_2, v1_3]
  rfl
theorem raw_40 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [267, (-291), 272, (-255)] := by
  rw [raw_st_8, resumeV2Logits_query_eq]
  rfl
theorem trans_40 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID = [260, (-281), 255, (-244)] := by
  rw [trans_st_8, resumeV2Logits_query_eq]
  rfl
theorem sham_40 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID = [202, (-219), 194, (-189)] := by
  rw [sham_st_8, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_40 : resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 1 true Op.ID Op.ADD2)) Op.ID = [(-205), 215, (-234), 218] := by
  have h := clean_15
  rw [v2_2, v2_3, upstream_bundle_matches_donor]
  rw [v2_3] at h
  exact h
theorem raw_41 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [(-328), 291, (-267), 298] := by
  rw [raw_st_8, resumeV2Logits_query_eq]
  rfl
theorem trans_41 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC = [(-275), 247, (-224), 244] := by
  rw [trans_st_8, resumeV2Logits_query_eq]
  rfl
theorem sham_41 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC = [(-213), 190, (-178), 190] := by
  rw [sham_st_8, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_41 : resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 1 true Op.ID Op.ADD2)) Op.INC = [223, (-192), 231, (-281)] := by
  have h := clean_16
  rw [v2_2, v2_3, upstream_bundle_matches_donor]
  rw [v2_3] at h
  exact h
theorem raw_42 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.DEC = [(-184), 191, (-198), 187] := by
  rw [raw_st_8, resumeV2Logits_query_eq]
  rfl
theorem trans_42 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC = [(-173), 172, (-184), 178] := by
  rw [trans_st_8, resumeV2Logits_query_eq]
  rfl
theorem sham_42 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC = [(-132), 128, (-140), 134] := by
  rw [sham_st_8, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_42 : resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 1 true Op.ID Op.ADD2)) Op.DEC = [235, (-243), 227, (-237)] := by
  have h := clean_17
  rw [v2_2, v2_3, upstream_bundle_matches_donor]
  rw [v2_3] at h
  exact h
theorem raw_43 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2 = [187, (-191), 184, (-199)] := by
  rw [raw_st_8, resumeV2Logits_query_eq]
  rfl
theorem trans_43 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2 = [191, (-201), 197, (-208)] := by
  rw [trans_st_8, resumeV2Logits_query_eq]
  rfl
theorem sham_43 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2 = [160, (-170), 159, (-172)] := by
  rw [sham_st_8, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_43 : resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 1 true Op.ID Op.ADD2)) Op.ADD2 = [(-335), 351, (-385), 347] := by
  have h := clean_18
  rw [v2_2, v2_3, upstream_bundle_matches_donor]
  rw [v2_3] at h
  exact h
theorem raw_44 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.RST0 = [1250, (-865), 66, (-487)] := by
  rw [raw_st_8, resumeV2Logits_query_eq]
  rfl
theorem trans_44 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0 = [1221, (-927), 14, (-337)] := by
  rw [trans_st_8, resumeV2Logits_query_eq]
  rfl
theorem sham_44 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0 = [1135, (-811), (-47), (-309)] := by
  rw [sham_st_8, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_44 : resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 1 true Op.ID Op.ADD2)) Op.RST0 = [699, (-332), (-320), (-80)] := by
  have h := clean_19
  rw [v2_2, v2_3, upstream_bundle_matches_donor]
  rw [v2_3] at h
  exact h
theorem sham_dose_9 : let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); l2Sq (transportDelta model.scale sham0Int d.1 d.2) = l2Sq (transportDelta model.scale mInt d.1 d.2) := by
  rw [v1_3, v1_0]
  rfl
theorem raw_st_9 : addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2) = [[(-1), 41, 15, (-10), 1, 2, (-15), 1], [(-16), 15, 26, (-16), 5, 2, (-15), (-23)], [(-94), 152, 82, (-43), (-47), (-51), (-54), 25], [(-12), 17, (-4), (-14), 1, (-2), (-14), 36]] := by
  rw [v2_3, v1_3, v1_0]
  rfl
theorem trans_st_9 : addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2) = [[(-2), 40, 10, (-6), (-1), 2, (-16), 4], [(-17), 14, 21, (-12), 3, 2, (-15), (-21)], [(-94), 152, 82, (-43), (-47), (-51), (-54), 25], [(-6), 18, (-7), (-14), 0, (-3), (-17), 34]] := by
  rw [v2_3, v1_3, v1_0]
  rfl
theorem sham_st_9 : addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2) = [[1, 40, 15, (-11), 5, (-1), (-12), 0], [(-19), 19, 26, (-21), 5, 0, (-16), (-24)], [(-94), 152, 82, (-43), (-47), (-51), (-54), 25], [(-7), 19, (-9), (-15), 0, (-3), (-15), 34]] := by
  rw [v2_3, v1_3, v1_0]
  rfl
theorem raw_45 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [(-177), 185, (-201), 187] := by
  rw [raw_st_9, resumeV2Logits_query_eq]
  rfl
theorem trans_45 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID = [(-162), 168, (-185), 171] := by
  rw [trans_st_9, resumeV2Logits_query_eq]
  rfl
theorem sham_45 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID = [(-113), 133, (-161), 129] := by
  rw [sham_st_9, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_45 : resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.ID)) Op.ID = [393, (-192), (-33), (-185)] := by
  have h := clean_0
  rw [v2_3, v2_0, upstream_bundle_matches_donor]
  rw [v2_0] at h
  exact h
theorem raw_46 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [260, (-231), 264, (-309)] := by
  rw [raw_st_9, resumeV2Logits_query_eq]
  rfl
theorem trans_46 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC = [196, (-168), 198, (-245)] := by
  rw [trans_st_9, resumeV2Logits_query_eq]
  rfl
theorem sham_46 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC = [254, (-214), 257, (-319)] := by
  rw [sham_st_9, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_46 : resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.ID)) Op.INC = [(-20), 516, 88, (-635)] := by
  have h := clean_1
  rw [v2_3, v2_0, upstream_bundle_matches_donor]
  rw [v2_0] at h
  exact h
theorem raw_47 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.DEC = [200, (-201), 190, (-205)] := by
  rw [raw_st_9, resumeV2Logits_query_eq]
  rfl
theorem trans_47 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC = [238, (-241), 225, (-241)] := by
  rw [trans_st_9, resumeV2Logits_query_eq]
  rfl
theorem sham_47 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC = [181, (-191), 175, (-185)] := by
  rw [sham_st_9, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_47 : resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.ID)) Op.DEC = [(-50), (-249), (-82), 396] := by
  have h := clean_2
  rw [v2_3, v2_0, upstream_bundle_matches_donor]
  rw [v2_0] at h
  exact h
theorem raw_48 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2 = [(-368), 388, (-424), 384] := by
  rw [raw_st_9, resumeV2Logits_query_eq]
  rfl
theorem trans_48 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2 = [(-323), 341, (-376), 334] := by
  rw [trans_st_9, resumeV2Logits_query_eq]
  rfl
theorem sham_48 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2 = [(-385), 397, (-437), 399] := by
  rw [sham_st_9, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_48 : resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.ID)) Op.ADD2 = [(-72), (-147), 362, (-153)] := by
  have h := clean_3
  rw [v2_3, v2_0, upstream_bundle_matches_donor]
  rw [v2_0] at h
  exact h
theorem raw_49 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.RST0 = [706, (-303), (-281), (-157)] := by
  rw [raw_st_9, resumeV2Logits_query_eq]
  rfl
theorem trans_49 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0 = [691, (-439), (-294), 18] := by
  rw [trans_st_9, resumeV2Logits_query_eq]
  rfl
theorem sham_49 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0 = [726, (-388), (-274), (-96)] := by
  rw [sham_st_9, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_49 : resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.ID)) Op.RST0 = [812, (-218), (-298), (-343)] := by
  have h := clean_4
  rw [v2_3, v2_0, upstream_bundle_matches_donor]
  rw [v2_0] at h
  exact h
theorem sham_dose_10 : let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); l2Sq (transportDelta model.scale sham0Int d.1 d.2) = l2Sq (transportDelta model.scale mInt d.1 d.2) := by
  rw [v1_3, v1_1]
  rfl
theorem raw_st_10 : addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2) = [[(-1), 41, 15, (-10), 1, 2, (-15), 1], [(-16), 15, 26, (-16), 5, 2, (-15), (-23)], [(-94), 152, 82, (-43), (-47), (-51), (-54), 25], [(-7), 21, (-4), (-14), 1, (-2), (-14), 36]] := by
  rw [v2_3, v1_3, v1_1]
  rfl
theorem trans_st_10 : addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2) = [[(-2), 41, 14, (-9), 0, 2, (-16), 1], [(-17), 15, 25, (-15), 4, 2, (-15), (-23)], [(-94), 152, 82, (-43), (-47), (-51), (-54), 25], [(-6), 19, (-5), (-14), 0, (-2), (-15), 35]] := by
  rw [v2_3, v1_3, v1_1]
  rfl
theorem sham_st_10 : addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2) = [[(-1), 41, 15, (-11), 2, 1, (-15), 1], [(-17), 16, 26, (-17), 5, 1, (-15), (-24)], [(-94), 152, 82, (-43), (-47), (-51), (-54), 25], [(-6), 19, (-5), (-14), 0, (-3), (-15), 35]] := by
  rw [v2_3, v1_3, v1_1]
  rfl
theorem raw_50 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [(-180), 193, (-211), 191] := by
  rw [raw_st_10, resumeV2Logits_query_eq]
  rfl
theorem trans_50 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID = [(-182), 194, (-215), 196] := by
  rw [trans_st_10, resumeV2Logits_query_eq]
  rfl
theorem sham_50 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID = [(-135), 155, (-187), 158] := by
  rw [sham_st_10, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_50 : resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.INC)) Op.ID = [(-277), 284, (-288), 283] := by
  have h := clean_5
  rw [v2_3, v2_1, upstream_bundle_matches_donor]
  rw [v2_1] at h
  exact h
theorem raw_51 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [247, (-214), 258, (-308)] := by
  rw [raw_st_10, resumeV2Logits_query_eq]
  rfl
theorem trans_51 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC = [218, (-185), 220, (-273)] := by
  rw [trans_st_10, resumeV2Logits_query_eq]
  rfl
theorem sham_51 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC = [237, (-194), 232, (-296)] := by
  rw [sham_st_10, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_51 : resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.INC)) Op.INC = [215, (-214), 221, (-230)] := by
  have h := clean_6
  rw [v2_3, v2_1, upstream_bundle_matches_donor]
  rw [v2_1] at h
  exact h
theorem raw_52 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.DEC = [211, (-216), 203, (-215)] := by
  rw [raw_st_10, resumeV2Logits_query_eq]
  rfl
theorem trans_52 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC = [236, (-243), 226, (-238)] := by
  rw [trans_st_10, resumeV2Logits_query_eq]
  rfl
theorem sham_52 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC = [214, (-227), 208, (-214)] := by
  rw [sham_st_10, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_52 : resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.INC)) Op.DEC = [156, (-163), 155, (-156)] := by
  have h := clean_7
  rw [v2_3, v2_1, upstream_bundle_matches_donor]
  rw [v2_1] at h
  exact h
theorem raw_53 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2 = [(-364), 380, (-415), 376] := by
  rw [raw_st_10, resumeV2Logits_query_eq]
  rfl
theorem trans_53 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2 = [(-327), 341, (-377), 340] := by
  rw [trans_st_10, resumeV2Logits_query_eq]
  rfl
theorem sham_53 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2 = [(-355), 364, (-398), 365] := by
  rw [sham_st_10, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_53 : resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.INC)) Op.ADD2 = [(-185), 192, (-217), 195] := by
  have h := clean_8
  rw [v2_3, v2_1, upstream_bundle_matches_donor]
  rw [v2_1] at h
  exact h
theorem raw_54 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.RST0 = [711, (-320), (-292), (-133)] := by
  rw [raw_st_10, resumeV2Logits_query_eq]
  rfl
theorem trans_54 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0 = [721, (-395), (-314), (-41)] := by
  rw [trans_st_10, resumeV2Logits_query_eq]
  rfl
theorem sham_54 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0 = [716, (-417), (-314), (-12)] := by
  rw [sham_st_10, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_54 : resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.INC)) Op.RST0 = [500, (-86), (-561), 120] := by
  have h := clean_9
  rw [v2_3, v2_1, upstream_bundle_matches_donor]
  rw [v2_1] at h
  exact h
theorem sham_dose_11 : let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); l2Sq (transportDelta model.scale sham0Int d.1 d.2) = l2Sq (transportDelta model.scale mInt d.1 d.2) := by
  rw [v1_3, v1_2]
  rfl
theorem raw_st_11 : addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2) = [[(-1), 41, 15, (-10), 1, 2, (-15), 1], [(-16), 15, 26, (-16), 5, 2, (-15), (-23)], [(-94), 152, 82, (-43), (-47), (-51), (-54), 25], [1, 21, (-4), (-14), 1, (-2), (-14), 36]] := by
  rw [v2_3, v1_3, v1_2]
  rfl
theorem trans_st_11 : addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2) = [[(-1), 41, 19, (-14), 2, 1, (-15), (-2)], [(-16), 15, 29, (-20), 6, 1, (-15), (-26)], [(-94), 152, 82, (-43), (-47), (-51), (-54), 25], [(-5), 19, (-2), (-15), 1, (-2), (-12), 37]] := by
  rw [v2_3, v1_3, v1_2]
  rfl
theorem sham_st_11 : addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2) = [[(-4), 41, 14, (-10), (-3), 4, (-18), 1], [(-14), 11, 25, (-13), 4, 3, (-15), (-23)], [(-94), 152, 82, (-43), (-47), (-51), (-54), 25], [(-4), 19, 0, (-14), 1, (-2), (-14), 37]] := by
  rw [v2_3, v1_3, v1_2]
  rfl
theorem raw_55 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [(-214), 221, (-241), 226] := by
  rw [raw_st_11, resumeV2Logits_query_eq]
  rfl
theorem trans_55 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID = [(-223), 248, (-281), 249] := by
  rw [trans_st_11, resumeV2Logits_query_eq]
  rfl
theorem sham_55 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID = [(-239), 264, (-298), 269] := by
  rw [sham_st_11, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_55 : resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 3 true Op.ID Op.DEC)) Op.ID = [287, (-316), 294, (-274)] := by
  have h := clean_10
  rw [v2_3, v2_2, upstream_bundle_matches_donor]
  rw [v2_2] at h
  exact h
theorem raw_56 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [208, (-180), 216, (-264)] := by
  rw [raw_st_11, resumeV2Logits_query_eq]
  rfl
theorem trans_56 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC = [265, (-220), 265, (-328)] := by
  rw [trans_st_11, resumeV2Logits_query_eq]
  rfl
theorem sham_56 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC = [223, (-184), 219, (-275)] := by
  rw [sham_st_11, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_56 : resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 3 true Op.ID Op.DEC)) Op.INC = [(-341), 302, (-272), 305] := by
  have h := clean_11
  rw [v2_3, v2_2, upstream_bundle_matches_donor]
  rw [v2_2] at h
  exact h
theorem raw_57 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.DEC = [265, (-273), 255, (-265)] := by
  rw [raw_st_11, resumeV2Logits_query_eq]
  rfl
theorem trans_57 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC = [235, (-248), 228, (-230)] := by
  rw [trans_st_11, resumeV2Logits_query_eq]
  rfl
theorem sham_57 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC = [285, (-301), 275, (-274)] := by
  rw [sham_st_11, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_57 : resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 3 true Op.ID Op.DEC)) Op.DEC = [(-199), 206, (-212), 201] := by
  have h := clean_12
  rw [v2_3, v2_2, upstream_bundle_matches_donor]
  rw [v2_2] at h
  exact h
theorem raw_58 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2 = [(-299), 312, (-345), 307] := by
  rw [raw_st_11, resumeV2Logits_query_eq]
  rfl
theorem trans_58 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2 = [(-328), 336, (-370), 340] := by
  rw [trans_st_11, resumeV2Logits_query_eq]
  rfl
theorem sham_58 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2 = [(-282), 288, (-316), 290] := by
  rw [sham_st_11, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_58 : resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 3 true Op.ID Op.DEC)) Op.ADD2 = [170, (-173), 171, (-189)] := by
  have h := clean_13
  rw [v2_3, v2_2, upstream_bundle_matches_donor]
  rw [v2_2] at h
  exact h
theorem raw_59 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.RST0 = [698, (-335), (-361), (-36)] := by
  rw [raw_st_11, resumeV2Logits_query_eq]
  rfl
theorem trans_59 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0 = [734, (-274), (-387), (-111)] := by
  rw [trans_st_11, resumeV2Logits_query_eq]
  rfl
theorem sham_59 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0 = [724, (-331), (-431), 8] := by
  rw [sham_st_11, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_59 : resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 3 true Op.ID Op.DEC)) Op.RST0 = [1278, (-888), 71, (-500)] := by
  have h := clean_14
  rw [v2_3, v2_2, upstream_bundle_matches_donor]
  rw [v2_2] at h
  exact h
theorem bundle_v1_0 : resumeV2Logits model (visit1State model 0 false Op.ID) Op.ID = [1051, (-703), 145, (-513)] := by
  rw [v1_0, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_1 : resumeV2Logits model (visit1State model 0 false Op.ID) Op.INC = [143, 488, (-206), (-472)] := by
  rw [v1_0, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_2 : resumeV2Logits model (visit1State model 0 false Op.ID) Op.DEC = [(-121), (-350), (-201), 725] := by
  rw [v1_0, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_3 : resumeV2Logits model (visit1State model 0 false Op.ID) Op.ADD2 = [32, (-345), 389, (-64)] := by
  rw [v1_0, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_4 : resumeV2Logits model (visit1State model 0 false Op.ID) Op.RST0 = [1322, (-642), (-532), (-188)] := by
  rw [v1_0, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_5 : resumeV2Logits model (visit1State model 1 true Op.ID) Op.ID = [(-91), 122, (-160), 119] := by
  rw [v1_1, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_6 : resumeV2Logits model (visit1State model 1 true Op.ID) Op.INC = [254, (-229), 267, (-308)] := by
  rw [v1_1, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_7 : resumeV2Logits model (visit1State model 1 true Op.ID) Op.DEC = [69, (-81), 62, (-62)] := by
  rw [v1_1, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_8 : resumeV2Logits model (visit1State model 1 true Op.ID) Op.ADD2 = [(-113), 108, (-138), 122] := by
  rw [v1_1, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_9 : resumeV2Logits model (visit1State model 1 true Op.ID) Op.RST0 = [819, (-129), (-574), (-173)] := by
  rw [v1_1, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_10 : resumeV2Logits model (visit1State model 2 false Op.ID) Op.ID = [123, (-65), (-5), (-61)] := by
  rw [v1_2, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_11 : resumeV2Logits model (visit1State model 2 false Op.ID) Op.INC = [102, 42, 142, (-302)] := by
  rw [v1_2, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_12 : resumeV2Logits model (visit1State model 2 false Op.ID) Op.DEC = [(-27), 11, (-18), 33] := by
  rw [v1_2, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_13 : resumeV2Logits model (visit1State model 2 false Op.ID) Op.ADD2 = [(-86), 49, (-34), 58] := by
  rw [v1_2, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_14 : resumeV2Logits model (visit1State model 2 false Op.ID) Op.RST0 = [909, 16, (-461), (-535)] := by
  rw [v1_2, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_15 : resumeV2Logits model (visit1State model 3 true Op.ID) Op.ID = [778, (-453), 155, (-511)] := by
  rw [v1_3, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_16 : resumeV2Logits model (visit1State model 3 true Op.ID) Op.INC = [(-41), 583, (-141), (-454)] := by
  rw [v1_3, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_17 : resumeV2Logits model (visit1State model 3 true Op.ID) Op.DEC = [(-94), (-87), (-114), 307] := by
  rw [v1_3, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_18 : resumeV2Logits model (visit1State model 3 true Op.ID) Op.ADD2 = [(-32), (-93), 201, (-90)] := by
  rw [v1_3, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_19 : resumeV2Logits model (visit1State model 3 true Op.ID) Op.RST0 = [1287, (-302), (-416), (-650)] := by
  rw [v1_3, resumeV2Logits_query_eq]
  rfl
def wrongIndices (lgs : List Vec) (tgts : List Nat) : List Nat :=
  ((List.range lgs.length).zip (lgs.zip tgts)).filterMap fun (i, (lg, y)) =>
    if argmax4 lg != y then some i else none
def cleanLogitsTable : List Vec := [resumeV2Logits model (visit2State model 0 false Op.ID Op.ID) Op.ID, resumeV2Logits model (visit2State model 0 false Op.ID Op.ID) Op.INC, resumeV2Logits model (visit2State model 0 false Op.ID Op.ID) Op.DEC, resumeV2Logits model (visit2State model 0 false Op.ID Op.ID) Op.ADD2, resumeV2Logits model (visit2State model 0 false Op.ID Op.ID) Op.RST0, resumeV2Logits model (visit2State model 0 false Op.ID Op.INC) Op.ID, resumeV2Logits model (visit2State model 0 false Op.ID Op.INC) Op.INC, resumeV2Logits model (visit2State model 0 false Op.ID Op.INC) Op.DEC, resumeV2Logits model (visit2State model 0 false Op.ID Op.INC) Op.ADD2, resumeV2Logits model (visit2State model 0 false Op.ID Op.INC) Op.RST0, resumeV2Logits model (visit2State model 3 true Op.ID Op.DEC) Op.ID, resumeV2Logits model (visit2State model 3 true Op.ID Op.DEC) Op.INC, resumeV2Logits model (visit2State model 3 true Op.ID Op.DEC) Op.DEC, resumeV2Logits model (visit2State model 3 true Op.ID Op.DEC) Op.ADD2, resumeV2Logits model (visit2State model 3 true Op.ID Op.DEC) Op.RST0, resumeV2Logits model (visit2State model 1 true Op.ID Op.ADD2) Op.ID, resumeV2Logits model (visit2State model 1 true Op.ID Op.ADD2) Op.INC, resumeV2Logits model (visit2State model 1 true Op.ID Op.ADD2) Op.DEC, resumeV2Logits model (visit2State model 1 true Op.ID Op.ADD2) Op.ADD2, resumeV2Logits model (visit2State model 1 true Op.ID Op.ADD2) Op.RST0]
theorem clean_logit_table : cleanLogitsTable = [[393, (-192), (-33), (-185)], [(-20), 516, 88, (-635)], [(-50), (-249), (-82), 396], [(-72), (-147), 362, (-153)], [812, (-218), (-298), (-343)], [(-277), 284, (-288), 283], [215, (-214), 221, (-230)], [156, (-163), 155, (-156)], [(-185), 192, (-217), 195], [500, (-86), (-561), 120], [287, (-316), 294, (-274)], [(-341), 302, (-272), 305], [(-199), 206, (-212), 201], [170, (-173), 171, (-189)], [1278, (-888), 71, (-500)], [(-205), 215, (-234), 218], [223, (-192), 231, (-281)], [235, (-243), 227, (-237)], [(-335), 351, (-385), 347], [699, (-332), (-320), (-80)]] := list_eq_cons clean_0 (list_eq_cons clean_1 (list_eq_cons clean_2 (list_eq_cons clean_3 (list_eq_cons clean_4 (list_eq_cons clean_5 (list_eq_cons clean_6 (list_eq_cons clean_7 (list_eq_cons clean_8 (list_eq_cons clean_9 (list_eq_cons clean_10 (list_eq_cons clean_11 (list_eq_cons clean_12 (list_eq_cons clean_13 (list_eq_cons clean_14 (list_eq_cons clean_15 (list_eq_cons clean_16 (list_eq_cons clean_17 (list_eq_cons clean_18 (list_eq_cons clean_19 (rfl))))))))))))))))))))
theorem clean_wrong_exact : wrongIndices cleanLogitsTable [0, 1, 3, 2, 0, 1, 2, 0, 3, 0, 2, 3, 1, 0, 0, 3, 0, 2, 1, 0] = [13, 16, 17] := by
  rw [clean_logit_table]
  rfl
def v1PosLogitsTable : List Vec := [resumeV1ToV3Logits model (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC]
theorem v1_pos_logit_table : v1PosLogitsTable = [[463, (-243), (-9), (-230)], [251, (-234), 258, (-286)], [354, (-144), (-39), (-192)], [196, (-194), 209, (-222)], [400, (-189), (-35), (-196)], [219, (-215), 228, (-242)], [(-216), 221, (-239), 221], [(-289), 242, (-214), 251], [(-246), 243, (-255), 243], [(-289), 240, (-212), 249], [(-245), 239, (-246), 240], [(-286), 243, (-219), 250], [182, (-376), 469, (-252)], [282, (-274), 278, (-288)], [104, (-288), 410, (-207)], [266, (-237), 283, (-318)], [137, (-328), 439, (-228)], [272, (-251), 288, (-315)], [(-242), 257, (-288), 259], [(-308), 264, (-228), 267], [(-244), 269, (-309), 268], [(-294), 252, (-223), 256], [(-286), 299, (-330), 301], [(-332), 307, (-287), 302]] := list_eq_cons v1p_0 (list_eq_cons v1p_1 (list_eq_cons v1p_2 (list_eq_cons v1p_3 (list_eq_cons v1p_4 (list_eq_cons v1p_5 (list_eq_cons v1p_6 (list_eq_cons v1p_7 (list_eq_cons v1p_8 (list_eq_cons v1p_9 (list_eq_cons v1p_10 (list_eq_cons v1p_11 (list_eq_cons v1p_12 (list_eq_cons v1p_13 (list_eq_cons v1p_14 (list_eq_cons v1p_15 (list_eq_cons v1p_16 (list_eq_cons v1p_17 (list_eq_cons v1p_18 (list_eq_cons v1p_19 (list_eq_cons v1p_20 (list_eq_cons v1p_21 (list_eq_cons v1p_22 (list_eq_cons v1p_23 (rfl))))))))))))))))))))))))
theorem v1_pos_wrong_exact : wrongIndices v1PosLogitsTable [1, 3, 2, 0, 3, 1, 0, 2, 2, 0, 3, 1, 0, 2, 1, 3, 3, 1, 0, 2, 1, 3, 2, 0] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15, 16, 17, 18, 19, 22, 23] := by
  rw [v1_pos_logit_table]
  rfl
def rawLogitsTable : List Vec := [resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.RST0]
theorem raw_logit_table : rawLogitsTable = [[391, (-187), (-47), (-176)], [(-17), 518, 59, (-611)], [(-35), (-267), (-71), 386], [(-71), (-138), 333, (-138)], [835, (-220), (-327), (-337)], [407, (-191), (-88), (-149)], [27, 442, 81, (-599)], [29, (-344), (-16), 343], [(-89), (-109), 270, (-87)], [910, (-301), (-350), (-306)], [386, (-181), (-74), (-149)], [10, 471, 77, (-609)], [(-11), (-306), (-50), 381], [(-83), (-122), 301, (-110)], [866, (-265), (-331), (-318)], [(-271), 280, (-282), 276], [223, (-225), 225, (-228)], [155, (-159), 154, (-157)], [(-189), 198, (-225), 202], [489, (-82), (-560), 127], [(-251), 260, (-273), 263], [175, (-172), 181, (-194)], [129, (-139), 127, (-126)], [(-132), 132, (-156), 139], [534, (-134), (-585), 156], [(-275), 282, (-287), 281], [188, (-187), 198, (-207)], [146, (-151), 142, (-144)], [(-165), 170, (-195), 174], [505, (-104), (-582), 154], [254, (-279), 268, (-248)], [(-315), 275, (-250), 287], [(-171), 180, (-180), 169], [162, (-161), 151, (-169)], [1189, (-804), 37, (-458)], [238, (-264), 248, (-229)], [(-318), 279, (-253), 288], [(-169), 176, (-179), 168], [180, (-183), 175, (-191)], [1196, (-804), 22, (-450)], [267, (-291), 272, (-255)], [(-328), 291, (-267), 298], [(-184), 191, (-198), 187], [187, (-191), 184, (-199)], [1250, (-865), 66, (-487)], [(-177), 185, (-201), 187], [260, (-231), 264, (-309)], [200, (-201), 190, (-205)], [(-368), 388, (-424), 384], [706, (-303), (-281), (-157)], [(-180), 193, (-211), 191], [247, (-214), 258, (-308)], [211, (-216), 203, (-215)], [(-364), 380, (-415), 376], [711, (-320), (-292), (-133)], [(-214), 221, (-241), 226], [208, (-180), 216, (-264)], [265, (-273), 255, (-265)], [(-299), 312, (-345), 307], [698, (-335), (-361), (-36)]] := list_eq_cons raw_0 (list_eq_cons raw_1 (list_eq_cons raw_2 (list_eq_cons raw_3 (list_eq_cons raw_4 (list_eq_cons raw_5 (list_eq_cons raw_6 (list_eq_cons raw_7 (list_eq_cons raw_8 (list_eq_cons raw_9 (list_eq_cons raw_10 (list_eq_cons raw_11 (list_eq_cons raw_12 (list_eq_cons raw_13 (list_eq_cons raw_14 (list_eq_cons raw_15 (list_eq_cons raw_16 (list_eq_cons raw_17 (list_eq_cons raw_18 (list_eq_cons raw_19 (list_eq_cons raw_20 (list_eq_cons raw_21 (list_eq_cons raw_22 (list_eq_cons raw_23 (list_eq_cons raw_24 (list_eq_cons raw_25 (list_eq_cons raw_26 (list_eq_cons raw_27 (list_eq_cons raw_28 (list_eq_cons raw_29 (list_eq_cons raw_30 (list_eq_cons raw_31 (list_eq_cons raw_32 (list_eq_cons raw_33 (list_eq_cons raw_34 (list_eq_cons raw_35 (list_eq_cons raw_36 (list_eq_cons raw_37 (list_eq_cons raw_38 (list_eq_cons raw_39 (list_eq_cons raw_40 (list_eq_cons raw_41 (list_eq_cons raw_42 (list_eq_cons raw_43 (list_eq_cons raw_44 (list_eq_cons raw_45 (list_eq_cons raw_46 (list_eq_cons raw_47 (list_eq_cons raw_48 (list_eq_cons raw_49 (list_eq_cons raw_50 (list_eq_cons raw_51 (list_eq_cons raw_52 (list_eq_cons raw_53 (list_eq_cons raw_54 (list_eq_cons raw_55 (list_eq_cons raw_56 (list_eq_cons raw_57 (list_eq_cons raw_58 (list_eq_cons raw_59 (rfl))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))
theorem raw_wrong_exact : wrongIndices rawLogitsTable [1, 2, 0, 3, 0, 2, 3, 1, 0, 0, 3, 0, 2, 1, 0, 0, 1, 3, 2, 0, 2, 3, 1, 0, 0, 3, 0, 2, 1, 0, 0, 1, 3, 2, 0, 1, 2, 0, 3, 0, 3, 0, 2, 1, 0, 0, 1, 3, 2, 0, 1, 2, 0, 3, 0, 2, 3, 1, 0, 0] = [0, 1, 2, 3, 5, 6, 7, 8, 10, 11, 12, 13, 15, 16, 17, 18, 20, 21, 22, 23, 25, 26, 27, 28, 30, 31, 32, 33, 35, 36, 37, 38, 40, 41, 42, 43, 45, 46, 47, 48, 53, 55, 56, 57, 58] := by
  rw [raw_logit_table]
  rfl
def transLogitsTable : List Vec := [resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0]
theorem trans_logit_table : transLogitsTable = [[447, (-231), (-16), (-217)], [(-58), 588, 77, (-661)], [(-70), (-262), (-114), 463], [(-51), (-183), 409, (-186)], [813, (-174), (-312), (-378)], [542, (-301), 47, (-307)], [(-136), 732, 81, (-738)], [(-116), (-249), (-159), 545], [(-33), (-241), 535, (-272)], [763, (-86), (-299), (-433)], [559, (-298), 22, (-303)], [(-123), 733, 53, (-724)], [(-89), (-246), (-147), 500], [(-5), (-260), 527, (-273)], [829, (-126), (-304), (-455)], [(-256), 269, (-280), 268], [194, (-186), 195, (-211)], [157, (-164), 153, (-154)], [(-163), 165, (-190), 173], [497, (-164), (-587), 234], [(-277), 305, (-325), 297], [273, (-260), 284, (-305)], [155, (-169), 157, (-149)], [(-195), 195, (-219), 206], [527, 14, (-625), 48], [(-259), 277, (-291), 274], [233, (-227), 240, (-255)], [175, (-186), 175, (-173)], [(-186), 188, (-215), 198], [474, (-76), (-582), 158], [273, (-309), 296, (-269)], [(-300), 258, (-225), 260], [(-196), 204, (-211), 196], [186, (-185), 181, (-203)], [1187, (-873), 79, (-427)], [280, (-313), 294, (-272)], [(-328), 288, (-258), 291], [(-192), 198, (-207), 194], [182, (-184), 180, (-200)], [1257, (-926), 68, (-434)], [260, (-281), 255, (-244)], [(-275), 247, (-224), 244], [(-173), 172, (-184), 178], [191, (-201), 197, (-208)], [1221, (-927), 14, (-337)], [(-162), 168, (-185), 171], [196, (-168), 198, (-245)], [238, (-241), 225, (-241)], [(-323), 341, (-376), 334], [691, (-439), (-294), 18], [(-182), 194, (-215), 196], [218, (-185), 220, (-273)], [236, (-243), 226, (-238)], [(-327), 341, (-377), 340], [721, (-395), (-314), (-41)], [(-223), 248, (-281), 249], [265, (-220), 265, (-328)], [235, (-248), 228, (-230)], [(-328), 336, (-370), 340], [734, (-274), (-387), (-111)]] := list_eq_cons trans_0 (list_eq_cons trans_1 (list_eq_cons trans_2 (list_eq_cons trans_3 (list_eq_cons trans_4 (list_eq_cons trans_5 (list_eq_cons trans_6 (list_eq_cons trans_7 (list_eq_cons trans_8 (list_eq_cons trans_9 (list_eq_cons trans_10 (list_eq_cons trans_11 (list_eq_cons trans_12 (list_eq_cons trans_13 (list_eq_cons trans_14 (list_eq_cons trans_15 (list_eq_cons trans_16 (list_eq_cons trans_17 (list_eq_cons trans_18 (list_eq_cons trans_19 (list_eq_cons trans_20 (list_eq_cons trans_21 (list_eq_cons trans_22 (list_eq_cons trans_23 (list_eq_cons trans_24 (list_eq_cons trans_25 (list_eq_cons trans_26 (list_eq_cons trans_27 (list_eq_cons trans_28 (list_eq_cons trans_29 (list_eq_cons trans_30 (list_eq_cons trans_31 (list_eq_cons trans_32 (list_eq_cons trans_33 (list_eq_cons trans_34 (list_eq_cons trans_35 (list_eq_cons trans_36 (list_eq_cons trans_37 (list_eq_cons trans_38 (list_eq_cons trans_39 (list_eq_cons trans_40 (list_eq_cons trans_41 (list_eq_cons trans_42 (list_eq_cons trans_43 (list_eq_cons trans_44 (list_eq_cons trans_45 (list_eq_cons trans_46 (list_eq_cons trans_47 (list_eq_cons trans_48 (list_eq_cons trans_49 (list_eq_cons trans_50 (list_eq_cons trans_51 (list_eq_cons trans_52 (list_eq_cons trans_53 (list_eq_cons trans_54 (list_eq_cons trans_55 (list_eq_cons trans_56 (list_eq_cons trans_57 (list_eq_cons trans_58 (list_eq_cons trans_59 (rfl))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))
theorem trans_wrong_exact : wrongIndices transLogitsTable [1, 2, 0, 3, 0, 2, 3, 1, 0, 0, 3, 0, 2, 1, 0, 0, 1, 3, 2, 0, 2, 3, 1, 0, 0, 3, 0, 2, 1, 0, 0, 1, 3, 2, 0, 1, 2, 0, 3, 0, 3, 0, 2, 1, 0, 0, 1, 3, 2, 0, 1, 2, 0, 3, 0, 2, 3, 1, 0, 0] = [0, 1, 2, 3, 5, 6, 7, 8, 10, 11, 12, 13, 15, 16, 17, 18, 20, 21, 22, 23, 25, 26, 27, 28, 30, 31, 32, 33, 35, 36, 37, 38, 40, 41, 42, 43, 45, 46, 47, 48, 50, 53, 55, 56, 57, 58] := by
  rw [trans_logit_table]
  rfl
def shamLogitsTable : List Vec := [resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0]
theorem sham_logit_table : shamLogitsTable = [[344, (-161), (-81), (-115)], [12, 450, 79, (-585)], [(-11), (-303), (-46), 378], [(-100), (-101), 277, (-86)], [842, (-286), (-315), (-282)], [572, (-296), (-56), (-237)], [(-41), 610, (-4), (-616)], [1, (-352), (-87), 462], [(-22), (-205), 372, (-149)], [1001, (-327), (-357), (-363)], [501, (-265), (-51), (-200)], [(-45), 573, 41, (-620)], [(-9), (-368), (-65), 466], [(-54), (-193), 385, (-146)], [911, (-305), (-320), (-330)], [(-233), 265, (-295), 259], [277, (-252), 268, (-306)], [194, (-217), 199, (-186)], [(-231), 209, (-216), 222], [495, (-100), (-572), 149], [(-233), 263, (-289), 261], [225, (-210), 219, (-241)], [124, (-139), 123, (-112)], [(-134), 130, (-151), 142], [596, (-138), (-603), 117], [(-274), 298, (-315), 291], [244, (-233), 249, (-268)], [152, (-165), 152, (-146)], [(-180), 180, (-205), 190], [508, (-57), (-620), 140], [143, (-170), 157, (-142)], [(-174), 141, (-136), 155], [(-100), 98, (-106), 94], [102, (-108), 92, (-113)], [1050, (-736), (-90), (-260)], [181, (-202), 179, (-170)], [(-237), 210, (-202), 217], [(-122), 122, (-132), 122], [134, (-141), 129, (-147)], [1119, (-764), (-61), (-331)], [202, (-219), 194, (-189)], [(-213), 190, (-178), 190], [(-132), 128, (-140), 134], [160, (-170), 159, (-172)], [1135, (-811), (-47), (-309)], [(-113), 133, (-161), 129], [254, (-214), 257, (-319)], [181, (-191), 175, (-185)], [(-385), 397, (-437), 399], [726, (-388), (-274), (-96)], [(-135), 155, (-187), 158], [237, (-194), 232, (-296)], [214, (-227), 208, (-214)], [(-355), 364, (-398), 365], [716, (-417), (-314), (-12)], [(-239), 264, (-298), 269], [223, (-184), 219, (-275)], [285, (-301), 275, (-274)], [(-282), 288, (-316), 290], [724, (-331), (-431), 8]] := list_eq_cons sham_0 (list_eq_cons sham_1 (list_eq_cons sham_2 (list_eq_cons sham_3 (list_eq_cons sham_4 (list_eq_cons sham_5 (list_eq_cons sham_6 (list_eq_cons sham_7 (list_eq_cons sham_8 (list_eq_cons sham_9 (list_eq_cons sham_10 (list_eq_cons sham_11 (list_eq_cons sham_12 (list_eq_cons sham_13 (list_eq_cons sham_14 (list_eq_cons sham_15 (list_eq_cons sham_16 (list_eq_cons sham_17 (list_eq_cons sham_18 (list_eq_cons sham_19 (list_eq_cons sham_20 (list_eq_cons sham_21 (list_eq_cons sham_22 (list_eq_cons sham_23 (list_eq_cons sham_24 (list_eq_cons sham_25 (list_eq_cons sham_26 (list_eq_cons sham_27 (list_eq_cons sham_28 (list_eq_cons sham_29 (list_eq_cons sham_30 (list_eq_cons sham_31 (list_eq_cons sham_32 (list_eq_cons sham_33 (list_eq_cons sham_34 (list_eq_cons sham_35 (list_eq_cons sham_36 (list_eq_cons sham_37 (list_eq_cons sham_38 (list_eq_cons sham_39 (list_eq_cons sham_40 (list_eq_cons sham_41 (list_eq_cons sham_42 (list_eq_cons sham_43 (list_eq_cons sham_44 (list_eq_cons sham_45 (list_eq_cons sham_46 (list_eq_cons sham_47 (list_eq_cons sham_48 (list_eq_cons sham_49 (list_eq_cons sham_50 (list_eq_cons sham_51 (list_eq_cons sham_52 (list_eq_cons sham_53 (list_eq_cons sham_54 (list_eq_cons sham_55 (list_eq_cons sham_56 (list_eq_cons sham_57 (list_eq_cons sham_58 (list_eq_cons sham_59 (rfl))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))
theorem sham_wrong_exact : wrongIndices shamLogitsTable [1, 2, 0, 3, 0, 2, 3, 1, 0, 0, 3, 0, 2, 1, 0, 0, 1, 3, 2, 0, 2, 3, 1, 0, 0, 3, 0, 2, 1, 0, 0, 1, 3, 2, 0, 1, 2, 0, 3, 0, 3, 0, 2, 1, 0, 0, 1, 3, 2, 0, 1, 2, 0, 3, 0, 2, 3, 1, 0, 0] = [0, 1, 2, 3, 5, 6, 7, 8, 10, 11, 12, 13, 15, 16, 17, 18, 20, 21, 22, 23, 25, 26, 27, 28, 30, 31, 32, 33, 35, 36, 37, 38, 40, 41, 42, 43, 45, 46, 47, 48, 50, 51, 55, 56, 57, 58] := by
  rw [sham_logit_table]
  rfl
def bundleV2LogitsTable : List Vec := [resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 0 false Op.ID Op.INC)) Op.ID, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 0 false Op.ID Op.INC)) Op.INC, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 0 false Op.ID Op.INC)) Op.DEC, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 0 false Op.ID Op.INC)) Op.ADD2, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 0 false Op.ID Op.INC)) Op.RST0, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 3 true Op.ID Op.DEC)) Op.ID, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 3 true Op.ID Op.DEC)) Op.INC, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 3 true Op.ID Op.DEC)) Op.DEC, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 3 true Op.ID Op.DEC)) Op.ADD2, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 3 true Op.ID Op.DEC)) Op.RST0, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 1 true Op.ID Op.ADD2)) Op.ID, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 1 true Op.ID Op.ADD2)) Op.INC, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 1 true Op.ID Op.ADD2)) Op.DEC, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 1 true Op.ID Op.ADD2)) Op.ADD2, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 1 true Op.ID Op.ADD2)) Op.RST0, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 0 false Op.ID Op.ID)) Op.ID, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 0 false Op.ID Op.ID)) Op.INC, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 0 false Op.ID Op.ID)) Op.DEC, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 0 false Op.ID Op.ID)) Op.ADD2, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 0 false Op.ID Op.ID)) Op.RST0, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 3 true Op.ID Op.DEC)) Op.ID, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 3 true Op.ID Op.DEC)) Op.INC, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 3 true Op.ID Op.DEC)) Op.DEC, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 3 true Op.ID Op.DEC)) Op.ADD2, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 3 true Op.ID Op.DEC)) Op.RST0, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 1 true Op.ID Op.ADD2)) Op.ID, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 1 true Op.ID Op.ADD2)) Op.INC, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 1 true Op.ID Op.ADD2)) Op.DEC, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 1 true Op.ID Op.ADD2)) Op.ADD2, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 1 true Op.ID Op.ADD2)) Op.RST0, resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.ID)) Op.ID, resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.ID)) Op.INC, resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.ID)) Op.DEC, resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.ID)) Op.ADD2, resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.ID)) Op.RST0, resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.INC)) Op.ID, resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.INC)) Op.INC, resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.INC)) Op.DEC, resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.INC)) Op.ADD2, resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.INC)) Op.RST0, resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 1 true Op.ID Op.ADD2)) Op.ID, resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 1 true Op.ID Op.ADD2)) Op.INC, resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 1 true Op.ID Op.ADD2)) Op.DEC, resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 1 true Op.ID Op.ADD2)) Op.ADD2, resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 1 true Op.ID Op.ADD2)) Op.RST0, resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.ID)) Op.ID, resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.ID)) Op.INC, resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.ID)) Op.DEC, resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.ID)) Op.ADD2, resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.ID)) Op.RST0, resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.INC)) Op.ID, resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.INC)) Op.INC, resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.INC)) Op.DEC, resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.INC)) Op.ADD2, resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.INC)) Op.RST0, resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 3 true Op.ID Op.DEC)) Op.ID, resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 3 true Op.ID Op.DEC)) Op.INC, resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 3 true Op.ID Op.DEC)) Op.DEC, resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 3 true Op.ID Op.DEC)) Op.ADD2, resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 3 true Op.ID Op.DEC)) Op.RST0]
theorem bundle_v2_logit_table : bundleV2LogitsTable = [[(-277), 284, (-288), 283], [215, (-214), 221, (-230)], [156, (-163), 155, (-156)], [(-185), 192, (-217), 195], [500, (-86), (-561), 120], [287, (-316), 294, (-274)], [(-341), 302, (-272), 305], [(-199), 206, (-212), 201], [170, (-173), 171, (-189)], [1278, (-888), 71, (-500)], [(-205), 215, (-234), 218], [223, (-192), 231, (-281)], [235, (-243), 227, (-237)], [(-335), 351, (-385), 347], [699, (-332), (-320), (-80)], [393, (-192), (-33), (-185)], [(-20), 516, 88, (-635)], [(-50), (-249), (-82), 396], [(-72), (-147), 362, (-153)], [812, (-218), (-298), (-343)], [287, (-316), 294, (-274)], [(-341), 302, (-272), 305], [(-199), 206, (-212), 201], [170, (-173), 171, (-189)], [1278, (-888), 71, (-500)], [(-205), 215, (-234), 218], [223, (-192), 231, (-281)], [235, (-243), 227, (-237)], [(-335), 351, (-385), 347], [699, (-332), (-320), (-80)], [393, (-192), (-33), (-185)], [(-20), 516, 88, (-635)], [(-50), (-249), (-82), 396], [(-72), (-147), 362, (-153)], [812, (-218), (-298), (-343)], [(-277), 284, (-288), 283], [215, (-214), 221, (-230)], [156, (-163), 155, (-156)], [(-185), 192, (-217), 195], [500, (-86), (-561), 120], [(-205), 215, (-234), 218], [223, (-192), 231, (-281)], [235, (-243), 227, (-237)], [(-335), 351, (-385), 347], [699, (-332), (-320), (-80)], [393, (-192), (-33), (-185)], [(-20), 516, 88, (-635)], [(-50), (-249), (-82), 396], [(-72), (-147), 362, (-153)], [812, (-218), (-298), (-343)], [(-277), 284, (-288), 283], [215, (-214), 221, (-230)], [156, (-163), 155, (-156)], [(-185), 192, (-217), 195], [500, (-86), (-561), 120], [287, (-316), 294, (-274)], [(-341), 302, (-272), 305], [(-199), 206, (-212), 201], [170, (-173), 171, (-189)], [1278, (-888), 71, (-500)]] := list_eq_cons bundle_v2_0 (list_eq_cons bundle_v2_1 (list_eq_cons bundle_v2_2 (list_eq_cons bundle_v2_3 (list_eq_cons bundle_v2_4 (list_eq_cons bundle_v2_5 (list_eq_cons bundle_v2_6 (list_eq_cons bundle_v2_7 (list_eq_cons bundle_v2_8 (list_eq_cons bundle_v2_9 (list_eq_cons bundle_v2_10 (list_eq_cons bundle_v2_11 (list_eq_cons bundle_v2_12 (list_eq_cons bundle_v2_13 (list_eq_cons bundle_v2_14 (list_eq_cons bundle_v2_15 (list_eq_cons bundle_v2_16 (list_eq_cons bundle_v2_17 (list_eq_cons bundle_v2_18 (list_eq_cons bundle_v2_19 (list_eq_cons bundle_v2_20 (list_eq_cons bundle_v2_21 (list_eq_cons bundle_v2_22 (list_eq_cons bundle_v2_23 (list_eq_cons bundle_v2_24 (list_eq_cons bundle_v2_25 (list_eq_cons bundle_v2_26 (list_eq_cons bundle_v2_27 (list_eq_cons bundle_v2_28 (list_eq_cons bundle_v2_29 (list_eq_cons bundle_v2_30 (list_eq_cons bundle_v2_31 (list_eq_cons bundle_v2_32 (list_eq_cons bundle_v2_33 (list_eq_cons bundle_v2_34 (list_eq_cons bundle_v2_35 (list_eq_cons bundle_v2_36 (list_eq_cons bundle_v2_37 (list_eq_cons bundle_v2_38 (list_eq_cons bundle_v2_39 (list_eq_cons bundle_v2_40 (list_eq_cons bundle_v2_41 (list_eq_cons bundle_v2_42 (list_eq_cons bundle_v2_43 (list_eq_cons bundle_v2_44 (list_eq_cons bundle_v2_45 (list_eq_cons bundle_v2_46 (list_eq_cons bundle_v2_47 (list_eq_cons bundle_v2_48 (list_eq_cons bundle_v2_49 (list_eq_cons bundle_v2_50 (list_eq_cons bundle_v2_51 (list_eq_cons bundle_v2_52 (list_eq_cons bundle_v2_53 (list_eq_cons bundle_v2_54 (list_eq_cons bundle_v2_55 (list_eq_cons bundle_v2_56 (list_eq_cons bundle_v2_57 (list_eq_cons bundle_v2_58 (list_eq_cons bundle_v2_59 (rfl))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))
theorem bundle_v2_wrong_exact : wrongIndices bundleV2LogitsTable [1, 2, 0, 3, 0, 2, 3, 1, 0, 0, 3, 0, 2, 1, 0, 0, 1, 3, 2, 0, 2, 3, 1, 0, 0, 3, 0, 2, 1, 0, 0, 1, 3, 2, 0, 1, 2, 0, 3, 0, 3, 0, 2, 1, 0, 0, 1, 3, 2, 0, 1, 2, 0, 3, 0, 2, 3, 1, 0, 0] = [8, 11, 12, 23, 26, 27, 41, 42, 58] := by
  rw [bundle_v2_logit_table]
  rfl
def bundleV1LogitsTable : List Vec := [resumeV2Logits model (visit1State model 0 false Op.ID) Op.ID, resumeV2Logits model (visit1State model 0 false Op.ID) Op.INC, resumeV2Logits model (visit1State model 0 false Op.ID) Op.DEC, resumeV2Logits model (visit1State model 0 false Op.ID) Op.ADD2, resumeV2Logits model (visit1State model 0 false Op.ID) Op.RST0, resumeV2Logits model (visit1State model 1 true Op.ID) Op.ID, resumeV2Logits model (visit1State model 1 true Op.ID) Op.INC, resumeV2Logits model (visit1State model 1 true Op.ID) Op.DEC, resumeV2Logits model (visit1State model 1 true Op.ID) Op.ADD2, resumeV2Logits model (visit1State model 1 true Op.ID) Op.RST0, resumeV2Logits model (visit1State model 2 false Op.ID) Op.ID, resumeV2Logits model (visit1State model 2 false Op.ID) Op.INC, resumeV2Logits model (visit1State model 2 false Op.ID) Op.DEC, resumeV2Logits model (visit1State model 2 false Op.ID) Op.ADD2, resumeV2Logits model (visit1State model 2 false Op.ID) Op.RST0, resumeV2Logits model (visit1State model 3 true Op.ID) Op.ID, resumeV2Logits model (visit1State model 3 true Op.ID) Op.INC, resumeV2Logits model (visit1State model 3 true Op.ID) Op.DEC, resumeV2Logits model (visit1State model 3 true Op.ID) Op.ADD2, resumeV2Logits model (visit1State model 3 true Op.ID) Op.RST0]
theorem bundle_v1_logit_table : bundleV1LogitsTable = [[1051, (-703), 145, (-513)], [143, 488, (-206), (-472)], [(-121), (-350), (-201), 725], [32, (-345), 389, (-64)], [1322, (-642), (-532), (-188)], [(-91), 122, (-160), 119], [254, (-229), 267, (-308)], [69, (-81), 62, (-62)], [(-113), 108, (-138), 122], [819, (-129), (-574), (-173)], [123, (-65), (-5), (-61)], [102, 42, 142, (-302)], [(-27), 11, (-18), 33], [(-86), 49, (-34), 58], [909, 16, (-461), (-535)], [778, (-453), 155, (-511)], [(-41), 583, (-141), (-454)], [(-94), (-87), (-114), 307], [(-32), (-93), 201, (-90)], [1287, (-302), (-416), (-650)]] := list_eq_cons bundle_v1_0 (list_eq_cons bundle_v1_1 (list_eq_cons bundle_v1_2 (list_eq_cons bundle_v1_3 (list_eq_cons bundle_v1_4 (list_eq_cons bundle_v1_5 (list_eq_cons bundle_v1_6 (list_eq_cons bundle_v1_7 (list_eq_cons bundle_v1_8 (list_eq_cons bundle_v1_9 (list_eq_cons bundle_v1_10 (list_eq_cons bundle_v1_11 (list_eq_cons bundle_v1_12 (list_eq_cons bundle_v1_13 (list_eq_cons bundle_v1_14 (list_eq_cons bundle_v1_15 (list_eq_cons bundle_v1_16 (list_eq_cons bundle_v1_17 (list_eq_cons bundle_v1_18 (list_eq_cons bundle_v1_19 (rfl))))))))))))))))))))
theorem bundle_v1_wrong_exact : wrongIndices bundleV1LogitsTable [0, 1, 3, 2, 0, 1, 2, 0, 3, 0, 2, 3, 1, 0, 0, 3, 0, 2, 1, 0] = [10, 11, 12, 13, 15, 16, 17, 18] := by
  rw [bundle_v1_logit_table]
  rfl
theorem all_sham_doses_exact : (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); l2Sq (transportDelta model.scale sham0Int d.1 d.2) = l2Sq (transportDelta model.scale mInt d.1 d.2)) ∧ (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); l2Sq (transportDelta model.scale sham0Int d.1 d.2) = l2Sq (transportDelta model.scale mInt d.1 d.2)) ∧ (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); l2Sq (transportDelta model.scale sham0Int d.1 d.2) = l2Sq (transportDelta model.scale mInt d.1 d.2)) ∧ (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); l2Sq (transportDelta model.scale sham0Int d.1 d.2) = l2Sq (transportDelta model.scale mInt d.1 d.2)) ∧ (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); l2Sq (transportDelta model.scale sham0Int d.1 d.2) = l2Sq (transportDelta model.scale mInt d.1 d.2)) ∧ (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); l2Sq (transportDelta model.scale sham0Int d.1 d.2) = l2Sq (transportDelta model.scale mInt d.1 d.2)) ∧ (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); l2Sq (transportDelta model.scale sham0Int d.1 d.2) = l2Sq (transportDelta model.scale mInt d.1 d.2)) ∧ (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); l2Sq (transportDelta model.scale sham0Int d.1 d.2) = l2Sq (transportDelta model.scale mInt d.1 d.2)) ∧ (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); l2Sq (transportDelta model.scale sham0Int d.1 d.2) = l2Sq (transportDelta model.scale mInt d.1 d.2)) ∧ (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); l2Sq (transportDelta model.scale sham0Int d.1 d.2) = l2Sq (transportDelta model.scale mInt d.1 d.2)) ∧ (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); l2Sq (transportDelta model.scale sham0Int d.1 d.2) = l2Sq (transportDelta model.scale mInt d.1 d.2)) ∧ (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); l2Sq (transportDelta model.scale sham0Int d.1 d.2) = l2Sq (transportDelta model.scale mInt d.1 d.2)) := ⟨sham_dose_0, sham_dose_1, sham_dose_2, sham_dose_3, sham_dose_4, sham_dose_5, sham_dose_6, sham_dose_7, sham_dose_8, sham_dose_9, sham_dose_10, sham_dose_11⟩
#print axioms model_well_formed
#print axioms clean_logit_table
#print axioms v1_pos_logit_table
#print axioms raw_logit_table
#print axioms trans_logit_table
#print axioms sham_logit_table
#print axioms bundle_v2_logit_table
#print axioms bundle_v1_logit_table
#print axioms clean_wrong_exact
#print axioms v1_pos_wrong_exact
#print axioms raw_wrong_exact
#print axioms trans_wrong_exact
#print axioms sham_wrong_exact
#print axioms bundle_v2_wrong_exact
#print axioms bundle_v1_wrong_exact
#print axioms all_sham_doses_exact
end LVMI02.Checked
