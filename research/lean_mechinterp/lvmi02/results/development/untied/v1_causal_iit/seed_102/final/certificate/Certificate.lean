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
-- Exact exported model SHA-256: 1027b99a7c947c37278c3c0348e75f4c12ebe5dcdba900f5b3a6f8520e1bef28
-- Exact exported transport spec SHA-256: c738d283266d5d81e279762b586f7d68ea10c144aaa075a174ea0f38df5b1767
def block1 : Block := {
  attentionWeight := [[14, 55, 1, 55, (-61), 54, (-42), 19], [20, (-35), 2, (-67), 16, (-99), 124, 9], [40, 41, 0, 8, (-65), (-46), 19, 10], [14, (-29), 0, (-50), 3, (-53), (-83), (-23)], [(-36), (-17), 0, 65, 103, 23, 17, (-37)], [(-8), (-1), 0, 28, 31, (-21), (-21), 0], [34, (-49), 0, (-79), 21, 46, (-70), 15], [(-25), (-22), (-1), (-3), 37, (-45), (-35), (-30)]],
  attentionBias := [8, 16, 5, 5, (-13), (-9), 6, (-14)],
  mlpInWeight := [[(-16), 0, 6, 41, 26, (-17), (-12), (-31)], [(-3), 3, (-32), 18, (-39), 14, (-4), (-23)], [(-3), 10, (-35), 80, 62, 38, (-17), 3], [7, 4, (-20), 16, 26, 14, 20, (-28)], [(-38), (-28), (-28), 17, 64, (-38), 74, 2], [(-1), 0, 1, 46, 42, (-22), (-38), (-38)], [(-2), 15, 6, (-7), (-47), 34, (-20), (-47)], [(-28), (-17), 13, 33, (-57), (-74), 63, (-14)], [(-12), (-38), (-5), (-15), 29, (-11), (-23), (-24)], [(-14), 3, 25, 26, 30, (-18), 24, (-12)], [16, 14, (-37), (-70), 176, (-31), 7, 1], [(-6), 9, 34, 6, 117, 36, (-96), (-6)], [(-3), (-20), 11, 24, 9, (-42), (-40), (-3)], [28, (-60), (-9), (-17), (-1), 37, (-50), (-3)], [13, (-55), (-24), 27, 137, 81, 18, 20], [(-31), (-54), (-49), 33, 108, 62, (-10), 31], [3, (-7), (-11), (-37), (-50), 24, (-5), 17], [(-27), 7, 1, 9, (-8), (-16), (-9), (-3)], [8, 6, 17, (-6), (-74), 30, (-91), 0], [24, (-23), 22, (-95), 7, 11, (-58), (-13)], [(-4), 1, 43, (-23), (-77), (-50), (-20), 20], [(-10), (-2), 18, (-11), 6, 12, (-67), 25], [(-54), 5, 5, 90, 40, 62, 37, 6], [(-4), 0, 29, 89, (-102), 25, 15, 3]],
  mlpInBias := [6, (-13), (-9), (-13), (-21), 9, (-7), (-10), (-15), (-9), (-13), (-1), (-11), (-20), (-11), (-12), (-4), (-19), (-26), (-33), (-2), 4, (-20), 7],
  mlpOutWeight := [[2, (-36), 97, 7, 85, 28, 81, 85, 50, (-35), (-40), 95, 17, 60, (-87), 10, 16, 33, (-79), (-134), 25, 14, 19, (-80)], [19, (-6), (-64), (-10), 88, 11, (-24), (-23), (-26), 40, (-92), (-67), (-1), 69, 26, 72, (-13), 10, (-101), 51, 23, 43, (-100), (-38)], [5, 55, 16, 33, 9, 16, (-12), (-3), 17, (-27), 12, 6, (-4), 5, 2, 6, 18, (-3), (-1), (-8), (-27), (-2), (-4), (-16)], [(-3), (-3), (-6), (-3), 0, (-5), 4, 3, 6, 5, 11, 0, (-4), (-4), 2, (-3), 4, 6, (-4), 6, 3, (-3), 3, (-12)], [(-11), 12, (-4), (-3), (-3), (-7), 4, (-2), (-5), (-10), (-11), (-4), 1, 4, (-3), 2, 14, 10, 5, (-3), 8, 1, (-4), 12], [5, 3, 2, 1, 3, 9, (-4), 1, 4, 3, 3, (-1), 3, 1, (-3), (-3), (-9), (-4), 4, (-2), (-1), (-4), (-1), (-2)], [3, 0, 5, (-5), (-1), 14, 1, 1, (-5), (-9), (-9), 6, 8, 6, (-4), 0, 0, 0, 2, (-7), 1, 6, (-6), 9], [22, 18, 11, 8, 4, 28, 2, 3, 6, 7, (-6), 1, 15, 3, (-3), 1, (-10), (-8), 4, (-1), (-7), (-4), (-3), 11]],
  mlpOutBias := [9, 6, 2, (-3), (-5), 0, 1, (-8)]
}
def block2 : Block := {
  attentionWeight := [[(-17), (-3), 9, (-69), (-98), (-1), 30, 37], [(-4), (-9), (-2), 5, 21, (-16), 3, (-4)], [1, 7, (-14), 1, (-48), (-34), 6, 24], [4, 3, (-3), (-39), 40, (-30), (-26), (-11)], [1, (-6), (-1), 27, 21, (-69), 7, (-8)], [(-4), 3, 1, (-45), (-83), (-2), 10, 6], [(-1), (-3), 3, (-71), 35, (-7), (-53), 27], [(-2), 8, 2, (-30), (-24), 41, (-5), (-72)]],
  attentionBias := [17, (-4), 3, 7, 1, 7, 1, (-11)],
  mlpInWeight := [[(-9), (-10), (-7), 53, 35, 8, 26, (-22)], [(-5), 4, (-11), 21, (-10), 15, (-13), (-1)], [(-6), 6, (-16), 24, (-10), 12, (-19), (-6)], [(-28), (-19), (-25), 46, 31, (-25), 41, (-18)], [(-8), (-2), (-7), (-13), 5, (-14), 20, (-9)], [(-20), (-18), (-3), (-33), 54, 9, (-60), (-19)], [(-25), 22, 1, (-63), (-14), (-27), (-45), 6], [(-15), 11, 21, (-3), (-11), (-7), 26, (-25)], [10, (-16), (-2), (-49), (-29), 2, 34, (-26)], [(-26), (-9), 17, 12, 29, (-3), (-2), 13], [(-37), 37, (-2), (-14), 33, (-51), (-24), 9], [2, 9, 16, (-1), 31, (-38), (-47), (-8)], [23, (-19), (-2), 25, 28, (-46), 1, 14], [(-26), (-25), (-13), (-30), (-20), (-58), (-4), (-15)], [12, (-16), 6, 32, 3, 4, 36, 18], [(-18), (-15), (-30), (-7), 1, (-6), (-48), 17], [(-29), 25, (-18), 4, (-32), (-49), 31, 15], [(-21), 8, 2, 16, 38, (-4), (-11), (-6)], [7, 9, 12, (-46), (-52), (-9), (-35), 0], [12, 14, (-1), (-22), 31, 36, (-52), (-7)], [(-12), (-44), 14, (-18), (-14), 7, 6, 20], [7, (-17), (-1), 2, 15, 34, (-3), 24], [(-15), 15, 8, 6, 30, (-28), 54, 8], [23, 11, 11, (-23), (-44), 9, 2, 11]],
  mlpInBias := [(-1), (-14), (-18), (-17), (-21), (-9), (-14), (-19), (-9), (-2), (-3), 13, 11, 0, (-20), 9, (-22), (-15), (-9), (-16), (-24), (-19), 11, 3],
  mlpOutWeight := [[(-5), (-5), 6, (-45), 5, (-71), 110, 28, (-17), 3, (-12), (-25), (-39), 97, (-27), 19, 52, (-14), (-27), 36, 3, (-17), 16, (-61)], [25, 0, (-10), 13, 10, 14, (-42), 0, 4, 17, (-20), 0, 32, 12, 14, 24, (-19), (-7), (-20), (-7), 28, 31, (-30), (-27)], [19, 13, 3, (-25), 4, (-44), 59, 4, 5, 10, (-10), (-32), 9, 7, (-26), 12, 36, (-20), (-5), 43, (-11), 6, (-24), (-29)], [(-14), 11, (-9), 1, (-6), (-8), 21, 1, 15, (-2), (-13), (-9), (-6), 7, 5, (-3), 19, 3, 15, (-7), 2, 4, 5, (-8)], [(-19), 2, (-3), (-22), 10, (-20), 23, 10, 6, (-5), (-22), (-7), (-8), 14, (-11), 8, 31, (-12), 16, 15, 0, (-4), (-12), 7], [(-14), (-1), 6, 22, 9, 7, (-24), 8, 1, 4, 16, 4, 21, 2, (-1), (-10), (-29), 21, 8, (-15), (-6), (-1), 10, (-13)], [(-3), 4, 1, (-17), (-4), (-17), 19, 9, (-13), 3, (-16), 2, 8, 5, (-18), 13, 28, (-4), 17, 17, (-1), 2, (-14), (-9)], [9, 1, 10, 39, (-3), 53, (-38), 8, 17, 7, 13, 20, 1, (-10), 10, (-6), (-31), (-6), (-10), (-6), (-1), (-1), 18, 14]],
  mlpOutBias := [(-7), 1, 2, (-1), (-1), (-2), 0, (-7)]
}
def block3 : Block := {
  attentionWeight := [[(-34), 9, 6, 83, 49, 24, (-6), 19], [(-4), (-33), (-16), (-22), (-7), (-103), 8, 4], [1, (-12), (-23), 85, 101, (-28), 62, 40], [7, (-11), 6, 17, 46, (-18), (-69), (-25)], [(-25), (-24), (-27), 117, 123, (-17), 38, (-4)], [6, (-10), 9, (-60), (-68), (-79), 5, 0], [(-5), 1, 13, 77, 77, (-26), (-96), 15], [5, (-4), (-3), (-30), (-40), 11, (-22), (-28)]],
  attentionBias := [(-3), 2, 2, 0, (-3), 2, 0, (-14)],
  mlpInWeight := [[18, (-6), 17, 62, 42, (-22), 88, (-26)], [(-19), 6, (-5), 2, (-39), 38, (-108), (-29)], [(-21), 11, (-50), 13, (-103), 76, (-23), (-11)], [16, 23, 18, 66, 53, 14, 100, (-27)], [37, (-28), 26, 7, 49, (-113), 36, (-47)], [27, 14, 79, 0, 102, (-14), (-38), (-44)], [(-33), 14, (-14), (-39), (-46), 27, (-109), 1], [41, (-14), 14, 43, 48, (-53), 144, (-42)], [(-9), (-20), (-69), 4, (-111), (-22), (-10), (-8)], [(-17), 18, (-16), 18, (-44), 80, (-76), (-15)], [(-18), (-13), (-35), (-6), (-28), (-25), (-9), 30], [31, (-4), 54, 5, 93, (-43), (-30), (-47)], [33, (-39), (-4), 36, 37, (-101), 34, (-29)], [(-32), 18, (-64), 19, (-113), 64, 19, 13], [31, (-38), 33, (-8), 61, (-79), (-20), (-28)], [40, (-37), (-1), 36, 38, (-63), 55, (-6)], [(-9), (-2), (-33), (-24), (-60), (-20), (-51), 24], [4, 27, 68, (-2), 98, 20, 1, (-29)], [0, (-20), (-42), (-23), (-87), (-10), (-96), 0], [(-29), 43, 7, (-33), (-49), 117, (-100), 2], [(-24), (-21), (-52), (-41), (-76), (-38), (-43), 40], [32, (-31), 31, 16, 50, (-73), 10, (-16)], [23, 36, 89, 10, 114, 62, 57, (-38)], [(-32), 28, (-21), 12, (-67), 104, (-2), 10]],
  mlpInBias := [(-9), (-18), (-16), 1, (-10), 5, (-3), (-16), 6, (-16), (-7), (-4), (-2), 8, (-4), (-7), (-7), (-4), 0, 10, (-21), (-6), 5, 10],
  mlpOutWeight := [[(-22), (-102), 53, (-11), (-14), 34, (-31), 7, 52, (-54), 14, 11, (-52), 22, (-18), (-26), 27, 66, 28, (-86), 12, (-4), 49, (-14)], [(-6), 21, 31, (-46), 68, (-41), (-46), (-27), (-55), 64, (-11), 10, 58, 34, 53, 29, (-34), (-37), (-75), 66, (-2), 35, (-22), 55], [63, 83, (-73), 58, (-28), (-6), 99, 118, (-25), 57, (-9), 2, 7, (-41), (-36), 31, (-10), (-45), 11, 71, (-19), (-16), (-49), (-53)], [(-33), (-84), 53, (-37), (-25), 49, (-21), (-9), 52, (-54), 11, 15, (-44), 55, 10, (-30), 19, 57, 6, (-78), 5, 4, 13, 14], [31, 66, (-78), 51, (-13), (-25), 70, 33, (-18), 16, (-16), (-18), 5, (-31), (-40), 21, 11, (-42), 36, 51, 1, (-14), (-25), (-26)], [4, (-28), 61, (-54), (-37), 44, 11, 60, (-43), 39, (-11), 58, 47, 71, 49, 5, (-71), (-30), (-91), 45, (-50), (-19), (-101), 11], [(-52), (-38), 85, (-67), 62, 1, (-83), (-64), (-25), 1, (-2), 23, 37, 44, 75, 5, (-6), 5, (-74), 11, 2, 36, 11, 75], [39, (-109), 41, (-55), (-125), 160, 81, 117, 27, (-6), (-16), 148, (-42), 133, 4, (-12), (-34), 8, (-43), (-47), (-27), (-39), (-98), (-55)]],
  mlpOutBias := [0, (-3), 0, (-1), 0, (-6), (-2), (-7)]
}
def model : Model := {
  scale := 64, depth := 3,
  b1 := block1, b2 := block2, b3 := block3,
  headWeight := [[21, (-67), 10, 20, 5, (-2), (-67), 69], [(-27), 33, 25, (-72), 36, (-37), (-12), (-108)], [(-26), 58, 24, (-29), (-7), 110, 15, 71], [21, 28, (-100), 32, (-67), (-16), 60, (-45)]],
  headBias := [0, 4, (-6), 2],
  tied := false
}
def mInt : List Vec := [[11, (-8)], [(-2), 9], [36, 29], [(-41), 10], [15, (-8)], [(-7), 1], [1, (-1)], [(-22), (-19)], [9, (-9)], [1, 10], [33, 27], [(-41), 9], [16, (-7)], [(-7), 2], [0, 0], [(-20), (-20)], [4, (-2)], [1, 16], [25, (-3)], [(-4), 4], [9, 0], [0, 6], [20, 5], [12, 2]]
def sham0Int : List Vec := [[(-20), (-20)], [1, 16], [(-4), 4], [4, (-2)], [(-41), 9], [25, (-3)], [(-22), (-19)], [0, 6], [20, 5], [(-41), 10], [(-7), 2], [33, 27], [(-7), 1], [15, (-8)], [(-2), 9], [9, 0], [12, 2], [0, 0], [36, 29], [1, 10], [9, (-9)], [11, (-8)], [1, (-1)], [16, (-7)]]
theorem model_well_formed : wellFormed model = true := by decide
theorem v1_0 : visit1State model 0 false Op.ID = [[76, 51, 6, (-22), (-14), (-12), 9, (-47)], [64, (-46), (-15), (-23), (-13), (-9), 8, (-41)], [18, (-140), 33, 13, (-4), 53, 29, 5], [55, 9, 1, (-23), (-7), (-14), 11, 9]] := rfl
theorem v1_1 : visit1State model 1 true Op.ID = [[9, 11, 1, (-27), (-14), (-9), (-15), (-47)], [13, 45, 45, (-29), (-6), (-10), (-7), (-43)], [98, (-95), 42, 2, (-2), 56, 16, 4], [5, 65, 2, (-30), (-2), (-15), (-12), 6]] := rfl
theorem v1_2 : visit1State model 2 false Op.ID = [[(-9), (-42), 11, (-25), (-10), (-2), (-10), (-25)], [(-37), (-52), (-15), (-18), (-9), (-3), (-20), (-31)], [124, (-63), 46, 8, (-2), 55, 12, 15], [(-51), 0, 4, (-22), (-1), (-11), (-14), 18]] := rfl
theorem v1_3 : visit1State model 3 true Op.ID = [[37, 34, 15, (-17), (-8), (-6), 9, (-31)], [21, 17, 37, (-20), (-3), (-7), 13, (-33)], [30, (-146), 39, 16, (-3), 54, 26, 17], [(-6), (-55), (-1), (-16), (-5), (-9), 7, 20]] := rfl
theorem v2_0 : visit2State model 0 false Op.ID Op.ID = [[(-2), 4, (-19), (-18), (-2), (-7), (-6), (-19)], [14, (-55), (-21), (-13), (-7), 8, (-13), (-16)], [(-5), 29, 32, 57, (-23), 62, (-16), 21], [(-19), (-15), (-21), (-24), (-6), 1, (-5), 31]] := by
  unfold visit2State
  rw [v1_0]
  rfl
theorem v2_1 : visit2State model 0 false Op.ID Op.INC = [[23, 14, 2, (-26), 16, (-6), (-9), (-30)], [(-4), (-43), (-19), (-24), 1, 12, (-23), (-8)], [(-53), 43, (-7), 53, (-44), 32, 4, 51], [5, (-5), (-1), (-31), 12, 2, (-8), 20]] := by
  unfold visit2State
  rw [v1_0]
  rfl
theorem v2_2 : visit2State model 3 true Op.ID Op.DEC = [[1, 18, (-5), (-9), (-3), (-1), 2, (-23)], [(-3), 1, 17, (-11), 0, 2, 5, (-21)], [(-48), 49, 3, 47, (-18), 11, (-48), 29], [13, (-19), 9, (-6), 2, 3, 14, 9]] := by
  unfold visit2State
  rw [v1_3]
  rfl
theorem v2_3 : visit2State model 1 true Op.ID Op.ADD2 = [[(-8), 13, 1, (-11), 0, 6, (-11), (-29)], [7, 25, 35, (-12), 12, 5, (-3), (-23)], [(-130), 72, (-36), 62, (-68), 10, (-28), 91], [(-4), 34, (-8), (-18), 4, 9, (-16), 29]] := by
  unfold visit2State
  rw [v1_1]
  rfl
theorem clean_0 : resumeV2Logits model (visit2State model 0 false Op.ID Op.ID) Op.ID = [444, (-134), (-630), (-90)] := by
  rw [v2_0, resumeV2Logits_query_eq]
  rfl
theorem clean_1 : resumeV2Logits model (visit2State model 0 false Op.ID Op.ID) Op.INC = [7, 670, 11, (-779)] := by
  rw [v2_0, resumeV2Logits_query_eq]
  rfl
theorem clean_2 : resumeV2Logits model (visit2State model 0 false Op.ID Op.ID) Op.DEC = [53, (-721), 92, 618] := by
  rw [v2_0, resumeV2Logits_query_eq]
  rfl
theorem clean_3 : resumeV2Logits model (visit2State model 0 false Op.ID Op.ID) Op.ADD2 = [(-357), (-50), 712, 58] := by
  rw [v2_0, resumeV2Logits_query_eq]
  rfl
theorem clean_4 : resumeV2Logits model (visit2State model 0 false Op.ID Op.ID) Op.RST0 = [407, (-153), (-454), (-198)] := by
  rw [v2_0, resumeV2Logits_query_eq]
  rfl
theorem clean_5 : resumeV2Logits model (visit2State model 0 false Op.ID Op.INC) Op.ID = [(-249), 251, (-207), 252] := by
  rw [v2_1, resumeV2Logits_query_eq]
  rfl
theorem clean_6 : resumeV2Logits model (visit2State model 0 false Op.ID Op.INC) Op.INC = [242, (-277), 263, (-281)] := by
  rw [v2_1, resumeV2Logits_query_eq]
  rfl
theorem clean_7 : resumeV2Logits model (visit2State model 0 false Op.ID Op.INC) Op.DEC = [180, (-200), 192, (-236)] := by
  rw [v2_1, resumeV2Logits_query_eq]
  rfl
theorem clean_8 : resumeV2Logits model (visit2State model 0 false Op.ID Op.INC) Op.ADD2 = [(-228), 233, (-230), 245] := by
  rw [v2_1, resumeV2Logits_query_eq]
  rfl
theorem clean_9 : resumeV2Logits model (visit2State model 0 false Op.ID Op.INC) Op.RST0 = [422, (-125), (-539), (-157)] := by
  rw [v2_1, resumeV2Logits_query_eq]
  rfl
theorem clean_10 : resumeV2Logits model (visit2State model 3 true Op.ID Op.DEC) Op.ID = [(-472), 92, 585, 123] := by
  rw [v2_2, resumeV2Logits_query_eq]
  rfl
theorem clean_11 : resumeV2Logits model (visit2State model 3 true Op.ID Op.DEC) Op.INC = [30, (-681), 110, 565] := by
  rw [v2_2, resumeV2Logits_query_eq]
  rfl
theorem clean_12 : resumeV2Logits model (visit2State model 3 true Op.ID Op.DEC) Op.DEC = [(-38), 519, 106, (-680)] := by
  rw [v2_2, resumeV2Logits_query_eq]
  rfl
theorem clean_13 : resumeV2Logits model (visit2State model 3 true Op.ID Op.DEC) Op.ADD2 = [383, (-228), (-396), (-118)] := by
  rw [v2_2, resumeV2Logits_query_eq]
  rfl
theorem clean_14 : resumeV2Logits model (visit2State model 3 true Op.ID Op.DEC) Op.RST0 = [387, (-93), (-597), (-67)] := by
  rw [v2_2, resumeV2Logits_query_eq]
  rfl
theorem clean_15 : resumeV2Logits model (visit2State model 1 true Op.ID Op.ADD2) Op.ID = [(-160), 240, (-380), 256] := by
  rw [v2_3, resumeV2Logits_query_eq]
  rfl
theorem clean_16 : resumeV2Logits model (visit2State model 1 true Op.ID Op.ADD2) Op.INC = [212, (-146), 201, (-327)] := by
  rw [v2_3, resumeV2Logits_query_eq]
  rfl
theorem clean_17 : resumeV2Logits model (visit2State model 1 true Op.ID Op.ADD2) Op.DEC = [229, (-317), 235, (-217)] := by
  rw [v2_3, resumeV2Logits_query_eq]
  rfl
theorem clean_18 : resumeV2Logits model (visit2State model 1 true Op.ID Op.ADD2) Op.ADD2 = [(-261), 215, (-88), 216] := by
  rw [v2_3, resumeV2Logits_query_eq]
  rfl
theorem clean_19 : resumeV2Logits model (visit2State model 1 true Op.ID Op.ADD2) Op.RST0 = [470, (-277), (-601), (-22)] := by
  rw [v2_3, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_0 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [[(-2), 2, (-16), (-18), (-2), (-6), (-7), (-17)], [12, (-57), (-20), (-13), (-8), 8, (-13), (-14)], [(-4), 27, 33, 57, (-23), 63, (-17), 23], [1, 1, 0, (-17), (-2), (-11), (-2), 18]] := by
  rw [v1_0, v1_1]
  rfl
theorem v1p_0 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID = [(-189), 216, (-239), 220] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_0, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_1 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [[23, 11, 3, (-26), 16, (-5), (-9), (-28)], [(-3), (-46), (-17), (-23), 0, 13, (-23), (-7)], [(-50), 42, (-3), 53, (-44), 32, 5, 51], [23, 7, 19, (-24), 15, (-8), (-9), 11]] := by
  rw [v1_0, v1_1]
  rfl
theorem v1p_1 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC = [147, (-682), 111, 390] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_1, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_2 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [[3, 3, (-17), (-20), 1, (-7), (-6), (-18)], [10, (-57), (-22), (-14), (-7), 10, (-14), (-15)], [0, 26, 31, 55, (-21), 64, (-16), 21], [25, (-20), 22, (-15), 2, (-11), 7, 5]] := by
  rw [v1_0, v1_2]
  rfl
theorem v1p_2 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID = [(-419), 76, 487, 138] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_2, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_3 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [[28, 14, 3, (-28), 18, (-5), (-8), (-29)], [1, (-45), (-18), (-25), 3, 13, (-22), (-7)], [(-43), 44, (-5), 51, (-41), 32, 7, 48], [(-11), (-9), 12, (-25), 3, (-1), (-12), 24]] := by
  rw [v1_0, v1_2]
  rfl
theorem v1p_3 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC = [210, (-82), 233, (-435)] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_3, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_4 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [[3, 7, (-19), (-20), 1, (-8), (-5), (-20)], [12, (-54), (-24), (-15), (-6), 8, (-13), (-17)], [1, 29, 30, 55, (-20), 62, (-15), 18], [12, (-23), (-2), (-20), (-2), (-2), 0, 20]] := by
  rw [v1_0, v1_3]
  rfl
theorem v1p_4 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID = [(-112), 195, (-343), 204] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_4, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_5 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [[27, 17, 1, (-28), 19, (-6), (-8), (-31)], [(-1), (-40), (-20), (-26), 3, 12, (-22), (-7)], [(-47), 45, (-8), 51, (-41), 32, 6, 49], [(-28), (-11), (-15), (-30), (-1), 9, (-16), 37]] := by
  rw [v1_0, v1_3]
  rfl
theorem v1p_5 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC = [19, 627, 18, (-763)] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_5, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_6 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [[(-16), (-17), (-17), (-9), (-11), 0, (-11), (-25)], [(-31), 2, 18, (-14), (-4), (-3), (-1), (-18)], [(-24), 33, 10, 68, (-38), 65, (-8), 34], [(-15), (-12), (-24), (-23), (-6), 0, (-5), 32]] := by
  rw [v1_1, v1_0]
  rfl
theorem v1p_6 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID = [458, (-153), (-727), (-12)] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_6, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_7 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [[(-21), (-6), (-12), (-19), (-1), 3, (-20), (-19)], [(-7), 11, 35, (-21), 13, (-3), (-5), (-26)], [(-74), 50, (-29), 63, (-65), 40, 12, 79], [8, (-1), (-3), (-29), 12, 2, (-9), 24]] := by
  rw [v1_1, v1_0]
  rfl
theorem v1p_7 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC = [204, (-340), 220, (-115)] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_7, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_8 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [[(-21), (-17), (-21), (-10), (-12), 1, (-11), (-21)], [(-28), 1, 17, (-15), (-3), (-3), 0, (-17)], [(-21), 32, 5, 67, (-38), 65, (-8), 35], [33, (-18), 19, (-13), 3, (-13), 6, 7]] := by
  rw [v1_1, v1_2]
  rfl
theorem v1p_8 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID = [(-469), 62, 611, 131] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_8, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_9 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [[(-18), (-8), (-13), (-20), 0, 3, (-20), (-19)], [(-2), 10, 35, (-23), 15, (-3), (-4), (-27)], [(-62), 50, (-29), 61, (-62), 39, 13, 74], [(-6), (-6), 7, (-23), 3, (-3), (-15), 27]] := by
  rw [v1_1, v1_2]
  rfl
theorem v1p_9 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC = [233, (-149), 228, (-385)] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_9, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_10 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [[(-17), (-15), (-20), (-10), (-10), 0, (-11), (-24)], [(-27), 4, 17, (-15), (-1), (-4), 0, (-19)], [(-20), 35, 7, 66, (-36), 64, (-7), 32], [13, (-20), (-6), (-19), (-3), (-3), 0, 23]] := by
  rw [v1_1, v1_3]
  rfl
theorem v1p_10 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID = [(-198), 272, (-384), 281] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_10, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_11 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [[(-19), (-6), (-14), (-21), 1, 2, (-19), (-20)], [(-3), 13, 34, (-23), 15, (-3), (-4), (-28)], [(-67), 51, (-31), 61, (-63), 39, 13, 75], [(-23), (-8), (-18), (-29), (-1), 8, (-16), 37]] := by
  rw [v1_1, v1_3]
  rfl
theorem v1p_11 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC = [70, 588, (-71), (-726)] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_11, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_12 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [[6, (-40), (-2), (-10), (-7), 3, (-7), (-16)], [17, (-20), (-27), (-7), (-10), 2, (-14), (-15)], [(-15), 30, 9, 59, (-36), 60, (-5), 16], [(-14), (-9), (-24), (-23), (-5), (-1), (-5), 29]] := by
  rw [v1_2, v1_0]
  rfl
theorem v1p_12 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID = [347, (-99), (-605), 8] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_12, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_13 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [[(-28), (-30), (-11), (-21), (-4), 12, (-22), (-2)], [(-25), (-17), (-42), (-19), (-6), 8, (-31), 1], [(-63), 48, (-29), 55, (-63), 33, 15, 59], [8, 2, (-4), (-29), 12, 1, (-9), 20]] := by
  rw [v1_2, v1_0]
  rfl
theorem v1p_13 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC = [207, (-303), 229, (-165)] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_13, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_14 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [[5, (-42), (-2), (-11), (-7), 3, (-7), (-15)], [19, (-22), (-26), (-7), (-11), 3, (-13), (-15)], [(-17), 28, 8, 59, (-37), 61, (-5), 18], [5, 5, (-5), (-16), (-1), (-13), (-3), 17]] := by
  rw [v1_2, v1_1]
  rfl
theorem v1p_14 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID = [(-254), 277, (-276), 278] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_14, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_15 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [[(-27), (-34), (-10), (-21), (-4), 12, (-22), (-1)], [(-22), (-19), (-39), (-18), (-7), 9, (-30), 1], [(-58), 45, (-27), 55, (-62), 33, 16, 58], [27, 12, 15, (-23), 15, (-11), (-10), 10]] := by
  rw [v1_2, v1_1]
  rfl
theorem v1p_15 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC = [71, (-695), 85, 543] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_15, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_16 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [[7, (-40), (-4), (-12), (-6), 3, (-7), (-17)], [17, (-20), (-29), (-9), (-9), 3, (-13), (-16)], [(-12), 31, 6, 57, (-34), 60, (-4), 14], [13, (-21), (-6), (-18), (-2), (-3), (-1), 19]] := by
  rw [v1_2, v1_3]
  rfl
theorem v1p_16 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID = [(-156), 224, (-345), 239] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_16, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_17 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [[(-27), (-31), (-12), (-23), (-3), 11, (-21), (-3)], [(-22), (-18), (-42), (-20), (-4), 8, (-30), 0], [(-57), 50, (-31), 53, (-61), 33, 17, 57], [(-24), (-10), (-17), (-29), (-1), 7, (-16), 33]] := by
  rw [v1_2, v1_3]
  rfl
theorem v1p_17 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC = [99, 493, (-119), (-624)] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_17, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_18 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [[(-21), (-3), (-13), (-16), (-6), (-4), (-7), (-15)], [(-33), (-15), 9, (-18), (-4), (-2), (-5), (-16)], [(-4), 22, 23, 54, (-25), 58, (-15), 12], [(-16), (-11), (-25), (-21), (-8), 0, (-4), 31]] := by
  rw [v1_3, v1_0]
  rfl
theorem v1p_18 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID = [476, (-185), (-687), (-37)] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_18, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_19 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [[1, 7, 5, (-24), 11, (-2), (-10), (-24)], [(-24), (-2), 17, (-27), 9, 1, (-12), (-16)], [(-54), 41, (-13), 50, (-48), 28, 6, 45], [7, (-2), (-6), (-28), 10, 2, (-9), 22]] := by
  rw [v1_3, v1_0]
  rfl
theorem v1p_19 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC = [226, (-256), 237, (-254)] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_19, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_20 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [[(-20), (-6), (-11), (-15), (-6), (-2), (-7), (-13)], [(-33), (-18), 10, (-17), (-4), (-1), (-5), (-14)], [(-5), 20, 23, 55, (-27), 60, (-16), 14], [0, 6, (-7), (-14), (-3), (-10), (-2), 21]] := by
  rw [v1_3, v1_1]
  rfl
theorem v1p_20 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID = [(-116), 197, (-352), 218] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_20, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_21 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [[5, 4, 9, (-23), 12, (-1), (-10), (-24)], [(-20), (-5), 21, (-26), 10, 2, (-12), (-16)], [(-50), 39, (-9), 50, (-47), 29, 7, 44], [21, 13, 12, (-21), 13, (-8), (-10), 13]] := by
  rw [v1_3, v1_1]
  rfl
theorem v1p_21 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC = [123, (-652), 116, 396] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_21, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_22 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [[(-17), (-3), (-13), (-17), (-4), (-3), (-6), (-15)], [(-31), (-15), 7, (-19), (-3), (-1), (-4), (-15)], [1, 22, 22, 52, (-24), 59, (-14), 12], [31, (-17), 18, (-12), 1, (-12), 7, 4]] := by
  rw [v1_3, v1_2]
  rfl
theorem v1p_22 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID = [(-453), 65, 562, 146] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_22, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_23 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [[8, 6, 7, (-25), 14, (-2), (-9), (-25)], [(-17), (-3), 20, (-28), 12, 2, (-10), (-17)], [(-44), 40, (-13), 48, (-45), 28, 9, 41], [(-8), (-5), 6, (-22), 2, (-1), (-13), 24]] := by
  rw [v1_3, v1_2]
  rfl
theorem v1p_23 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC = [226, (-189), 242, (-343)] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_23, resumeV2Logits_query_eq]
  rfl
theorem sham_dose_0 : let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); l2Sq (transportDelta model.scale sham0Int d.1 d.2) = l2Sq (transportDelta model.scale mInt d.1 d.2) := by
  rw [v1_0, v1_1]
  rfl
theorem raw_st_0 : addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2) = [[(-2), 4, (-19), (-18), (-2), (-7), (-6), (-19)], [14, (-55), (-21), (-13), (-7), 8, (-13), (-16)], [(-5), 29, 32, 57, (-23), 62, (-16), 21], [(-69), 41, (-21), (-24), (-6), 1, (-5), 31]] := by
  rw [v2_0, v1_0, v1_1]
  rfl
theorem trans_st_0 : addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2) = [[(-18), 13, (-22), 22, (-21), (-1), (-8), (-19)], [(-1), (-48), (-24), 26, (-26), 15, (-13), (-18)], [(-5), 29, 32, 57, (-23), 62, (-16), 21], [(-24), (-2), (-44), (-18), (-14), 6, (-17), 23]] := by
  rw [v2_0, v1_0, v1_1]
  rfl
theorem sham_st_0 : addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2) = [[(-4), 17, (-13), (-23), 37, (-30), (-6), (-14)], [2, (-15), (-14), (-16), (-1), (-11), (-4), (-24)], [(-5), 29, 32, 57, (-23), 62, (-16), 21], [(-27), (-15), (-24), (-17), (-21), (-15), (-7), 12]] := by
  rw [v2_0, v1_0, v1_1]
  rfl
theorem raw_0 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [251, (-136), (-208), (-131)] := by
  rw [raw_st_0, resumeV2Logits_query_eq]
  rfl
theorem trans_0 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID = [190, 60, (-711), 163] := by
  rw [trans_st_0, resumeV2Logits_query_eq]
  rfl
theorem sham_0 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID = [151, (-61), (-383), 105] := by
  rw [sham_st_0, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_0 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 0 false Op.ID Op.INC)) Op.ID = [(-249), 251, (-207), 252] := by
  have h := clean_5
  rw [v2_0, v2_1, upstream_bundle_matches_donor]
  rw [v2_1] at h
  exact h
theorem raw_1 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [(-241), 795, 459, (-892)] := by
  rw [raw_st_0, resumeV2Logits_query_eq]
  rfl
theorem trans_1 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC = [187, 366, (-261), (-499)] := by
  rw [trans_st_0, resumeV2Logits_query_eq]
  rfl
theorem sham_1 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC = [38, 284, 170, (-517)] := by
  rw [sham_st_0, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_1 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 0 false Op.ID Op.INC)) Op.INC = [242, (-277), 263, (-281)] := by
  have h := clean_6
  rw [v2_0, v2_1, upstream_bundle_matches_donor]
  rw [v2_1] at h
  exact h
theorem raw_2 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.DEC = [(-185), (-740), 513, 675] := by
  rw [raw_st_0, resumeV2Logits_query_eq]
  rfl
theorem trans_2 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC = [168, (-583), 3, 361] := by
  rw [trans_st_0, resumeV2Logits_query_eq]
  rfl
theorem sham_2 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC = [183, (-593), 268, 127] := by
  rw [sham_st_0, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_2 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 0 false Op.ID Op.INC)) Op.DEC = [180, (-200), 192, (-236)] := by
  have h := clean_7
  rw [v2_0, v2_1, upstream_bundle_matches_donor]
  rw [v2_1] at h
  exact h
theorem raw_3 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2 = [(-592), 37, 1121, (-4)] := by
  rw [raw_st_0, resumeV2Logits_query_eq]
  rfl
theorem trans_3 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2 = [(-165), (-166), 347, 182] := by
  rw [trans_st_0, resumeV2Logits_query_eq]
  rfl
theorem sham_3 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2 = [(-403), 90, 260, 302] := by
  rw [sham_st_0, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_3 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 0 false Op.ID Op.INC)) Op.ADD2 = [(-228), 233, (-230), 245] := by
  have h := clean_8
  rw [v2_0, v2_1, upstream_bundle_matches_donor]
  rw [v2_1] at h
  exact h
theorem raw_4 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.RST0 = [136, (-35), 29, (-292)] := by
  rw [raw_st_0, resumeV2Logits_query_eq]
  rfl
theorem trans_4 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0 = [632, (-362), (-830), (-15)] := by
  rw [trans_st_0, resumeV2Logits_query_eq]
  rfl
theorem sham_4 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0 = [320, (-292), (-332), 6] := by
  rw [sham_st_0, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_4 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 0 false Op.ID Op.INC)) Op.RST0 = [422, (-125), (-539), (-157)] := by
  have h := clean_9
  rw [v2_0, v2_1, upstream_bundle_matches_donor]
  rw [v2_1] at h
  exact h
theorem sham_dose_1 : let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); l2Sq (transportDelta model.scale sham0Int d.1 d.2) = l2Sq (transportDelta model.scale mInt d.1 d.2) := by
  rw [v1_0, v1_2]
  rfl
theorem raw_st_1 : addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2) = [[(-2), 4, (-19), (-18), (-2), (-7), (-6), (-19)], [14, (-55), (-21), (-13), (-7), 8, (-13), (-16)], [(-5), 29, 32, 57, (-23), 62, (-16), 21], [(-125), (-24), (-21), (-24), (-6), 1, (-5), 31]] := by
  rw [v2_0, v1_0, v1_2]
  rfl
theorem trans_st_1 : addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2) = [[(-20), 6, (-83), 48, (-26), 4, (-8), 20], [0, (-59), (-80), 53, (-33), 19, (-13), 19], [(-5), 29, 32, 57, (-23), 62, (-16), 21], [(-26), (-19), (-62), (-18), (-21), 0, (-39), 10]] := by
  rw [v2_0, v1_0, v1_2]
  rfl
theorem sham_st_1 : addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2) = [[33, 0, (-13), (-25), 64, (-48), 33, (-20)], [(-20), 11, (-10), (-72), 4, (-16), (-11), (-31)], [(-5), 29, 32, 57, (-23), 62, (-16), 21], [(-40), (-15), (-85), (-28), (-20), (-17), (-7), 5]] := by
  rw [v2_0, v1_0, v1_2]
  rfl
theorem raw_5 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [371, (-98), (-391), (-231)] := by
  rw [raw_st_1, resumeV2Logits_query_eq]
  rfl
theorem trans_5 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID = [(-684), 448, (-117), 625] := by
  rw [trans_st_1, resumeV2Logits_query_eq]
  rfl
theorem sham_5 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID = [342, (-147), (-370), (-140)] := by
  rw [sham_st_1, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_5 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 3 true Op.ID Op.DEC)) Op.ID = [(-472), 92, 585, 123] := by
  have h := clean_10
  rw [v2_0, v2_2, upstream_bundle_matches_donor]
  rw [v2_2] at h
  exact h
theorem raw_6 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [(-108), 815, 260, (-982)] := by
  rw [raw_st_1, resumeV2Logits_query_eq]
  rfl
theorem trans_6 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC = [109, (-547), 439, 84] := by
  rw [trans_st_1, resumeV2Logits_query_eq]
  rfl
theorem sham_6 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC = [(-174), 815, 341, (-931)] := by
  rw [sham_st_1, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_6 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 3 true Op.ID Op.DEC)) Op.INC = [30, (-681), 110, 565] := by
  have h := clean_11
  rw [v2_0, v2_2, upstream_bundle_matches_donor]
  rw [v2_2] at h
  exact h
theorem raw_7 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.DEC = [(-43), (-714), 302, 574] := by
  rw [raw_st_1, resumeV2Logits_query_eq]
  rfl
theorem trans_7 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC = [(-288), 356, 141, (-83)] := by
  rw [trans_st_1, resumeV2Logits_query_eq]
  rfl
theorem sham_7 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC = [(-17), (-985), 389, 780] := by
  rw [sham_st_1, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_7 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 3 true Op.ID Op.DEC)) Op.DEC = [(-38), 519, 106, (-680)] := by
  have h := clean_12
  rw [v2_0, v2_2, upstream_bundle_matches_donor]
  rw [v2_2] at h
  exact h
theorem raw_8 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2 = [(-440), 41, 947, (-123)] := by
  rw [raw_st_1, resumeV2Logits_query_eq]
  rfl
theorem trans_8 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2 = [31, (-193), (-35), 186] := by
  rw [trans_st_1, resumeV2Logits_query_eq]
  rfl
theorem sham_8 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2 = [(-541), 8, 1113, (-43)] := by
  rw [sham_st_1, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_8 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 3 true Op.ID Op.DEC)) Op.ADD2 = [383, (-228), (-396), (-118)] := by
  have h := clean_13
  rw [v2_0, v2_2, upstream_bundle_matches_donor]
  rw [v2_2] at h
  exact h
theorem raw_9 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.RST0 = [267, (-19), (-170), (-374)] := by
  rw [raw_st_1, resumeV2Logits_query_eq]
  rfl
theorem trans_9 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0 = [605, 151, (-1148), (-270)] := by
  rw [trans_st_1, resumeV2Logits_query_eq]
  rfl
theorem sham_9 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0 = [220, (-35), (-109), (-321)] := by
  rw [sham_st_1, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_9 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 3 true Op.ID Op.DEC)) Op.RST0 = [387, (-93), (-597), (-67)] := by
  have h := clean_14
  rw [v2_0, v2_2, upstream_bundle_matches_donor]
  rw [v2_2] at h
  exact h
theorem sham_dose_2 : let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); l2Sq (transportDelta model.scale sham0Int d.1 d.2) = l2Sq (transportDelta model.scale mInt d.1 d.2) := by
  rw [v1_0, v1_3]
  rfl
theorem raw_st_2 : addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2) = [[(-2), 4, (-19), (-18), (-2), (-7), (-6), (-19)], [14, (-55), (-21), (-13), (-7), 8, (-13), (-16)], [(-5), 29, 32, 57, (-23), 62, (-16), 21], [(-80), (-79), (-21), (-24), (-6), 1, (-5), 31]] := by
  rw [v2_0, v1_0, v1_3]
  rfl
theorem trans_st_2 : addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2) = [[(-5), (-4), (-83), 11, (-9), (-2), (-6), 20], [14, (-66), (-80), 17, (-16), 12, (-13), 23], [(-5), 29, 32, 57, (-23), 62, (-16), 21], [(-21), (-32), (-42), (-25), (-15), (-5), (-30), 17]] := by
  rw [v2_0, v1_0, v1_3]
  rfl
theorem sham_st_2 : addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2) = [[37, (-13), (-20), (-20), 28, (-28), 33, (-25)], [(-11), (-26), (-17), (-72), (-2), 1, (-21), (-25)], [(-5), 29, 32, 57, (-23), 62, (-16), 21], [(-33), (-15), (-85), (-35), (-6), (-2), (-5), 22]] := by
  rw [v2_0, v1_0, v1_3]
  rfl
theorem raw_10 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [449, (-81), (-697), (-121)] := by
  rw [raw_st_2, resumeV2Logits_query_eq]
  rfl
theorem trans_10 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID = [(-208), 324, (-412), 253] := by
  rw [trans_st_2, resumeV2Logits_query_eq]
  rfl
theorem sham_10 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID = [423, (-87), (-476), (-258)] := by
  rw [sham_st_2, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_10 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 1 true Op.ID Op.ADD2)) Op.ID = [(-160), 240, (-380), 256] := by
  have h := clean_15
  rw [v2_0, v2_3, upstream_bundle_matches_donor]
  rw [v2_3] at h
  exact h
theorem raw_11 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [131, 635, (-147), (-828)] := by
  rw [raw_st_2, resumeV2Logits_query_eq]
  rfl
theorem trans_11 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC = [377, (-248), 317, (-576)] := by
  rw [trans_st_2, resumeV2Logits_query_eq]
  rfl
theorem sham_11 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC = [(-99), 898, 245, (-1075)] := by
  rw [sham_st_2, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_11 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 1 true Op.ID Op.ADD2)) Op.INC = [212, (-146), 201, (-327)] := by
  have h := clean_16
  rw [v2_0, v2_3, upstream_bundle_matches_donor]
  rw [v2_3] at h
  exact h
theorem raw_12 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.DEC = [104, (-617), (-34), 509] := by
  rw [raw_st_2, resumeV2Logits_query_eq]
  rfl
theorem trans_12 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC = [1, (-65), (-24), 81] := by
  rw [trans_st_2, resumeV2Logits_query_eq]
  rfl
theorem sham_12 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC = [45, (-886), 307, 629] := by
  rw [sham_st_2, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_12 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 1 true Op.ID Op.ADD2)) Op.DEC = [229, (-317), 235, (-217)] := by
  have h := clean_17
  rw [v2_0, v2_3, upstream_bundle_matches_donor]
  rw [v2_3] at h
  exact h
theorem raw_13 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2 = [(-205), (-56), 515, (-37)] := by
  rw [raw_st_2, resumeV2Logits_query_eq]
  rfl
theorem trans_13 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2 = [(-17), 56, 16, (-53)] := by
  rw [trans_st_2, resumeV2Logits_query_eq]
  rfl
theorem sham_13 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2 = [(-468), 69, 1022, (-165)] := by
  rw [sham_st_2, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_13 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 1 true Op.ID Op.ADD2)) Op.ADD2 = [(-261), 215, (-88), 216] := by
  have h := clean_18
  rw [v2_0, v2_3, upstream_bundle_matches_donor]
  rw [v2_3] at h
  exact h
theorem raw_14 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.RST0 = [537, (-144), (-650), (-276)] := by
  rw [raw_st_2, resumeV2Logits_query_eq]
  rfl
theorem trans_14 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0 = [625, 243, (-950), (-575)] := by
  rw [trans_st_2, resumeV2Logits_query_eq]
  rfl
theorem sham_14 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0 = [297, 58, (-213), (-472)] := by
  rw [sham_st_2, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_14 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 1 true Op.ID Op.ADD2)) Op.RST0 = [470, (-277), (-601), (-22)] := by
  have h := clean_19
  rw [v2_0, v2_3, upstream_bundle_matches_donor]
  rw [v2_3] at h
  exact h
theorem sham_dose_3 : let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); l2Sq (transportDelta model.scale sham0Int d.1 d.2) = l2Sq (transportDelta model.scale mInt d.1 d.2) := by
  rw [v1_1, v1_0]
  rfl
theorem raw_st_3 : addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2) = [[23, 14, 2, (-26), 16, (-6), (-9), (-30)], [(-4), (-43), (-19), (-24), 1, 12, (-23), (-8)], [(-53), 43, (-7), 53, (-44), 32, 4, 51], [55, (-61), (-1), (-31), 12, 2, (-8), 20]] := by
  rw [v2_1, v1_1, v1_0]
  rfl
theorem trans_st_3 : addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2) = [[38, 4, 4, (-67), 34, (-13), (-8), (-31)], [10, (-51), (-17), (-64), 19, 4, (-23), (-7)], [(-53), 43, (-7), 53, (-44), 32, 4, 51], [9, (-19), 21, (-38), 19, (-4), 3, 27]] := by
  rw [v2_1, v1_1, v1_0]
  rfl
theorem sham_st_3 : addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2) = [[24, 0, (-5), (-22), (-24), 16, (-10), (-36)], [7, (-84), (-27), (-22), (-6), 30, (-33), (-1)], [(-53), 43, (-7), 53, (-44), 32, 4, 51], [12, (-5), 1, (-39), 26, 17, (-7), 38]] := by
  rw [v2_1, v1_1, v1_0]
  rfl
theorem raw_15 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [(-549), 393, 21, 363] := by
  rw [raw_st_3, resumeV2Logits_query_eq]
  rfl
theorem trans_15 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID = [178, 59, (-247), (-173)] := by
  rw [trans_st_3, resumeV2Logits_query_eq]
  rfl
theorem sham_15 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID = [274, 52, (-597), (-40)] := by
  rw [sham_st_3, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_15 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 0 false Op.ID Op.ID)) Op.ID = [444, (-134), (-630), (-90)] := by
  have h := clean_0
  rw [v2_1, v2_0, upstream_bundle_matches_donor]
  rw [v2_0] at h
  exact h
theorem raw_16 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [27, (-449), 268, 231] := by
  rw [raw_st_3, resumeV2Logits_query_eq]
  rfl
theorem trans_16 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC = [(-4), 416, 254, (-675)] := by
  rw [trans_st_3, resumeV2Logits_query_eq]
  rfl
theorem sham_16 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC = [199, 320, 47, (-705)] := by
  rw [sham_st_3, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_16 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 0 false Op.ID Op.ID)) Op.INC = [7, 670, 11, (-779)] := by
  have h := clean_1
  rw [v2_1, v2_0, upstream_bundle_matches_donor]
  rw [v2_0] at h
  exact h
theorem raw_17 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.DEC = [9, 171, 267, (-456)] := by
  rw [raw_st_3, resumeV2Logits_query_eq]
  rfl
theorem trans_17 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC = [(-98), (-398), 288, 346] := by
  rw [trans_st_3, resumeV2Logits_query_eq]
  rfl
theorem sham_17 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC = [75, (-425), 37, 314] := by
  rw [sham_st_3, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_17 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 0 false Op.ID Op.ID)) Op.DEC = [53, (-721), 92, 618] := by
  have h := clean_2
  rw [v2_1, v2_0, upstream_bundle_matches_donor]
  rw [v2_0] at h
  exact h
theorem raw_18 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2 = [131, (-56), (-208), (-12)] := by
  rw [raw_st_3, resumeV2Logits_query_eq]
  rfl
theorem trans_18 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2 = [(-504), 324, 226, 218] := by
  rw [trans_st_3, resumeV2Logits_query_eq]
  rfl
theorem sham_18 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2 = [(-285), 179, 339, (-15)] := by
  rw [sham_st_3, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_18 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 0 false Op.ID Op.ID)) Op.ADD2 = [(-357), (-50), 712, 58] := by
  have h := clean_3
  rw [v2_1, v2_0, upstream_bundle_matches_donor]
  rw [v2_0] at h
  exact h
theorem raw_19 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.RST0 = [607, (-181), (-968), (-36)] := by
  rw [raw_st_3, resumeV2Logits_query_eq]
  rfl
theorem trans_19 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0 = [164, 97, (-108), (-353)] := by
  rw [trans_st_3, resumeV2Logits_query_eq]
  rfl
theorem sham_19 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0 = [491, (-49), (-623), (-297)] := by
  rw [sham_st_3, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_19 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 0 false Op.ID Op.ID)) Op.RST0 = [407, (-153), (-454), (-198)] := by
  have h := clean_4
  rw [v2_1, v2_0, upstream_bundle_matches_donor]
  rw [v2_0] at h
  exact h
theorem sham_dose_4 : let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); l2Sq (transportDelta model.scale sham0Int d.1 d.2) = l2Sq (transportDelta model.scale mInt d.1 d.2) := by
  rw [v1_1, v1_2]
  rfl
theorem raw_st_4 : addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2) = [[23, 14, 2, (-26), 16, (-6), (-9), (-30)], [(-4), (-43), (-19), (-24), 1, 12, (-23), (-8)], [(-53), 43, (-7), 53, (-44), 32, 4, 51], [(-51), (-70), (-1), (-31), 12, 2, (-8), 20]] := by
  rw [v2_1, v1_1, v1_2]
  rfl
theorem trans_st_4 : addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2) = [[21, 6, (-59), (-1), 11, (-1), (-9), 8], [(-3), (-55), (-76), 2, (-6), 16, (-23), 29], [(-53), 43, (-7), 53, (-44), 32, 4, 51], [3, (-23), (-20), (-32), 4, (-5), (-31), 7]] := by
  rw [v2_1, v1_1, v1_2]
  rfl
theorem sham_st_4 : addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2) = [[60, (-4), 1, (-28), 42, (-25), 29, (-37)], [(-27), (-18), (-15), (-81), 6, 7, (-31), (-16)], [(-53), 43, (-7), 53, (-44), 32, 4, 51], [(-8), (-5), (-62), (-43), 13, 0, (-8), 13]] := by
  rw [v2_1, v1_1, v1_2]
  rfl
theorem raw_20 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [(-333), 301, (-205), 310] := by
  rw [raw_st_4, resumeV2Logits_query_eq]
  rfl
theorem trans_20 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID = [(-616), 6, 586, 456] := by
  rw [trans_st_4, resumeV2Logits_query_eq]
  rfl
theorem sham_20 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID = [443, (-12), (-581), (-263)] := by
  rw [sham_st_4, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_20 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 3 true Op.ID Op.DEC)) Op.ID = [(-472), 92, 585, 123] := by
  have h := clean_10
  rw [v2_1, v2_2, upstream_bundle_matches_donor]
  rw [v2_2] at h
  exact h
theorem raw_21 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [263, (-340), 296, (-282)] := by
  rw [raw_st_4, resumeV2Logits_query_eq]
  rfl
theorem trans_21 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC = [93, (-907), 376, 518] := by
  rw [trans_st_4, resumeV2Logits_query_eq]
  rfl
theorem sham_21 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC = [(-69), 952, 135, (-1067)] := by
  rw [sham_st_4, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_21 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 3 true Op.ID Op.DEC)) Op.INC = [30, (-681), 110, 565] := by
  have h := clean_11
  rw [v2_1, v2_2, upstream_bundle_matches_donor]
  rw [v2_2] at h
  exact h
theorem raw_22 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.DEC = [154, (-131), 144, (-241)] := by
  rw [raw_st_4, resumeV2Logits_query_eq]
  rfl
theorem trans_22 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC = [(-212), 319, 296, (-316)] := by
  rw [trans_st_4, resumeV2Logits_query_eq]
  rfl
theorem sham_22 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC = [49, (-774), 190, 617] := by
  rw [sham_st_4, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_22 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 3 true Op.ID Op.DEC)) Op.DEC = [(-38), 519, 106, (-680)] := by
  have h := clean_12
  rw [v2_1, v2_2, upstream_bundle_matches_donor]
  rw [v2_2] at h
  exact h
theorem raw_23 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2 = [(-140), 172, (-238), 178] := by
  rw [raw_st_4, resumeV2Logits_query_eq]
  rfl
theorem trans_23 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2 = [240, (-474), (-204), 248] := by
  rw [trans_st_4, resumeV2Logits_query_eq]
  rfl
theorem sham_23 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2 = [(-444), 148, 913, (-174)] := by
  rw [sham_st_4, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_23 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 3 true Op.ID Op.DEC)) Op.ADD2 = [383, (-228), (-396), (-118)] := by
  have h := clean_13
  rw [v2_1, v2_2, upstream_bundle_matches_donor]
  rw [v2_2] at h
  exact h
theorem raw_24 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.RST0 = [571, (-109), (-774), (-242)] := by
  rw [raw_st_4, resumeV2Logits_query_eq]
  rfl
theorem trans_24 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0 = [316, 290, (-803), (-228)] := by
  rw [trans_st_4, resumeV2Logits_query_eq]
  rfl
theorem sham_24 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0 = [319, 111, (-324), (-450)] := by
  rw [sham_st_4, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_24 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 3 true Op.ID Op.DEC)) Op.RST0 = [387, (-93), (-597), (-67)] := by
  have h := clean_14
  rw [v2_1, v2_2, upstream_bundle_matches_donor]
  rw [v2_2] at h
  exact h
theorem sham_dose_5 : let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); l2Sq (transportDelta model.scale sham0Int d.1 d.2) = l2Sq (transportDelta model.scale mInt d.1 d.2) := by
  rw [v1_1, v1_3]
  rfl
theorem raw_st_5 : addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2) = [[23, 14, 2, (-26), 16, (-6), (-9), (-30)], [(-4), (-43), (-19), (-24), 1, 12, (-23), (-8)], [(-53), 43, (-7), 53, (-44), 32, 4, 51], [(-6), (-125), (-1), (-31), 12, 2, (-8), 20]] := by
  rw [v2_1, v1_1, v1_3]
  rfl
theorem trans_st_5 : addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2) = [[36, (-3), (-59), (-38), 28, (-7), (-8), 9], [11, (-62), (-76), (-34), 11, 9, (-23), 32], [(-53), 43, (-7), 53, (-44), 32, 4, 51], [8, (-36), 0, (-38), 10, (-10), (-21), 14]] := by
  rw [v2_1, v1_1, v1_3]
  rfl
theorem sham_st_5 : addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2) = [[63, (-17), (-5), (-23), 6, (-5), 30, (-42)], [(-17), (-55), (-22), (-81), 0, 24, (-40), (-10)], [(-53), 43, (-7), 53, (-44), 32, 4, 51], [(-1), (-5), (-62), (-50), 27, 15, (-7), 30]] := by
  rw [v2_1, v1_1, v1_3]
  rfl
theorem raw_25 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [(-669), 485, (-48), 489] := by
  rw [raw_st_5, resumeV2Logits_query_eq]
  rfl
theorem trans_25 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID = [(-283), (-67), 254, 288] := by
  rw [trans_st_5, resumeV2Logits_query_eq]
  rfl
theorem sham_25 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID = [518, 90, (-669), (-439)] := by
  rw [sham_st_5, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_25 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 1 true Op.ID Op.ADD2)) Op.ID = [(-160), 240, (-380), 256] := by
  have h := clean_15
  rw [v2_1, v2_3, upstream_bundle_matches_donor]
  rw [v2_3] at h
  exact h
theorem raw_26 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [(-50), (-359), 387, 150] := by
  rw [raw_st_5, resumeV2Logits_query_eq]
  rfl
theorem trans_26 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC = [349, (-699), 431, (-149)] := by
  rw [trans_st_5, resumeV2Logits_query_eq]
  rfl
theorem sham_26 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC = [(-1), 1080, 43, (-1257)] := by
  rw [sham_st_5, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_26 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 1 true Op.ID Op.ADD2)) Op.INC = [212, (-146), 201, (-327)] := by
  have h := clean_16
  rw [v2_1, v2_3, upstream_bundle_matches_donor]
  rw [v2_3] at h
  exact h
theorem raw_27 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.DEC = [(-114), 193, 273, (-304)] := by
  rw [raw_st_5, resumeV2Logits_query_eq]
  rfl
theorem trans_27 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC = [(-66), 201, (-24), (-138)] := by
  rw [trans_st_5, resumeV2Logits_query_eq]
  rfl
theorem sham_27 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC = [140, (-713), 113, 456] := by
  rw [sham_st_5, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_27 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 1 true Op.ID Op.ADD2)) Op.DEC = [229, (-317), 235, (-217)] := by
  have h := clean_17
  rw [v2_1, v2_3, upstream_bundle_matches_donor]
  rw [v2_3] at h
  exact h
theorem raw_28 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2 = [(-17), 16, (-87), 43] := by
  rw [raw_st_5, resumeV2Logits_query_eq]
  rfl
theorem trans_28 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2 = [117, (-218), (-213), 177] := by
  rw [trans_st_5, resumeV2Logits_query_eq]
  rfl
theorem sham_28 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2 = [(-376), 249, 829, (-341)] := by
  rw [sham_st_5, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_28 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 1 true Op.ID Op.ADD2)) Op.ADD2 = [(-261), 215, (-88), 216] := by
  have h := clean_18
  rw [v2_1, v2_3, upstream_bundle_matches_donor]
  rw [v2_3] at h
  exact h
theorem raw_29 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.RST0 = [579, (-58), (-1029), (-98)] := by
  rw [raw_st_5, resumeV2Logits_query_eq]
  rfl
theorem trans_29 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0 = [419, 467, (-671), (-706)] := by
  rw [trans_st_5, resumeV2Logits_query_eq]
  rfl
theorem sham_29 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0 = [386, 220, (-410), (-622)] := by
  rw [sham_st_5, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_29 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 1 true Op.ID Op.ADD2)) Op.RST0 = [470, (-277), (-601), (-22)] := by
  have h := clean_19
  rw [v2_1, v2_3, upstream_bundle_matches_donor]
  rw [v2_3] at h
  exact h
theorem sham_dose_6 : let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); l2Sq (transportDelta model.scale sham0Int d.1 d.2) = l2Sq (transportDelta model.scale mInt d.1 d.2) := by
  rw [v1_2, v1_0]
  rfl
theorem raw_st_6 : addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2) = [[1, 18, (-5), (-9), (-3), (-1), 2, (-23)], [(-3), 1, 17, (-11), 0, 2, 5, (-21)], [(-48), 49, 3, 47, (-18), 11, (-48), 29], [119, (-10), 9, (-6), 2, 3, 14, 9]] := by
  rw [v2_2, v1_2, v1_0]
  rfl
theorem trans_st_6 : addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2) = [[18, 15, 58, (-76), 20, (-13), 3, (-63)], [10, 4, 75, (-78), 25, (-10), 5, (-57)], [(-48), 49, 3, 47, (-18), 11, (-48), 29], [19, (-16), 49, (-13), 16, 3, 47, 29]] := by
  rw [v2_2, v1_2, v1_0]
  rfl
theorem sham_st_6 : addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2) = [[(-35), 21, (-12), (-3), (-70), 39, (-38), (-23)], [30, (-66), 5, 47, (-12), 25, 2, (-7)], [(-48), 49, 3, 47, (-18), 11, (-48), 29], [33, (-19), 72, (-3), 15, 20, 15, 34]] := by
  rw [v2_2, v1_2, v1_0]
  rfl
theorem raw_30 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [(-523), 55, 845, 23] := by
  rw [raw_st_6, resumeV2Logits_query_eq]
  rfl
theorem trans_30 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID = [51, (-216), (-27), 154] := by
  rw [trans_st_6, resumeV2Logits_query_eq]
  rfl
theorem sham_30 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID = [(-507), 8, 831, (-14)] := by
  rw [sham_st_6, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_30 : resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.ID)) Op.ID = [444, (-134), (-630), (-90)] := by
  have h := clean_0
  rw [v2_2, v2_0, upstream_bundle_matches_donor]
  rw [v2_0] at h
  exact h
theorem raw_31 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [(-86), (-712), 383, 551] := by
  rw [raw_st_6, resumeV2Logits_query_eq]
  rfl
theorem trans_31 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC = [(-283), 402, 262, (-235)] := by
  rw [trans_st_6, resumeV2Logits_query_eq]
  rfl
theorem sham_31 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC = [(-48), (-794), 319, 556] := by
  rw [sham_st_6, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_31 : resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.ID)) Op.INC = [7, 670, 11, (-779)] := by
  have h := clean_1
  rw [v2_2, v2_0, upstream_bundle_matches_donor]
  rw [v2_0] at h
  exact h
theorem raw_32 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.DEC = [(-114), 526, 368, (-790)] := by
  rw [raw_st_6, resumeV2Logits_query_eq]
  rfl
theorem trans_32 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC = [(-9), (-656), 468, 330] := by
  rw [trans_st_6, resumeV2Logits_query_eq]
  rfl
theorem sham_32 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC = [(-93), 480, 330, (-818)] := by
  rw [sham_st_6, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_32 : resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.ID)) Op.DEC = [53, (-721), 92, 618] := by
  have h := clean_2
  rw [v2_2, v2_0, upstream_bundle_matches_donor]
  rw [v2_0] at h
  exact h
theorem raw_33 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2 = [318, (-235), (-97), (-257)] := by
  rw [raw_st_6, resumeV2Logits_query_eq]
  rfl
theorem trans_33 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2 = [(-665), 182, 302, 553] := by
  rw [trans_st_6, resumeV2Logits_query_eq]
  rfl
theorem sham_33 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2 = [372, (-305), (-193), (-268)] := by
  rw [sham_st_6, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_33 : resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.ID)) Op.ADD2 = [(-357), (-50), 712, 58] := by
  have h := clean_3
  rw [v2_2, v2_0, upstream_bundle_matches_donor]
  rw [v2_0] at h
  exact h
theorem raw_34 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.RST0 = [(-6), 238, (-684), 256] := by
  rw [raw_st_6, resumeV2Logits_query_eq]
  rfl
theorem trans_34 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0 = [27, (-356), 190, 135] := by
  rw [trans_st_6, resumeV2Logits_query_eq]
  rfl
theorem sham_34 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0 = [(-354), 300, (-120), 260] := by
  rw [sham_st_6, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_34 : resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.ID)) Op.RST0 = [407, (-153), (-454), (-198)] := by
  have h := clean_4
  rw [v2_2, v2_0, upstream_bundle_matches_donor]
  rw [v2_0] at h
  exact h
theorem sham_dose_7 : let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); l2Sq (transportDelta model.scale sham0Int d.1 d.2) = l2Sq (transportDelta model.scale mInt d.1 d.2) := by
  rw [v1_2, v1_1]
  rfl
theorem raw_st_7 : addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2) = [[1, 18, (-5), (-9), (-3), (-1), 2, (-23)], [(-3), 1, 17, (-11), 0, 2, 5, (-21)], [(-48), 49, 3, 47, (-18), 11, (-48), 29], [69, 46, 9, (-6), 2, 3, 14, 9]] := by
  rw [v2_2, v1_2, v1_1]
  rfl
theorem trans_st_7 : addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2) = [[2, 25, 55, (-35), 2, (-7), 1, (-62)], [(-5), 12, 73, (-38), 6, (-3), 5, (-59)], [(-48), 49, 3, 47, (-18), 11, (-48), 29], [14, (-2), 27, (-6), 9, 9, 36, 21]] := by
  rw [v2_2, v1_2, v1_1]
  rfl
theorem sham_st_7 : addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2) = [[(-37), 35, (-5), (-8), (-30), 17, (-37), (-17)], [19, (-25), 12, 45, (-6), 7, 12, (-14)], [(-48), 49, 3, 47, (-18), 11, (-48), 29], [25, (-19), 69, 5, 0, 4, 13, 15]] := by
  rw [v2_2, v1_2, v1_1]
  rfl
theorem raw_35 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [(-307), 18, 461, 47] := by
  rw [raw_st_7, resumeV2Logits_query_eq]
  rfl
theorem trans_35 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID = [11, (-46), 19, 0] := by
  rw [trans_st_7, resumeV2Logits_query_eq]
  rfl
theorem sham_35 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID = [(-421), 4, 879, (-243)] := by
  rw [sham_st_7, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_35 : resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.INC)) Op.ID = [(-249), 251, (-207), 252] := by
  have h := clean_5
  rw [v2_2, v2_1, upstream_bundle_matches_donor]
  rw [v2_1] at h
  exact h
theorem raw_36 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [102, (-675), 27, 516] := by
  rw [raw_st_7, resumeV2Logits_query_eq]
  rfl
theorem trans_36 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC = [(-65), 75, (-47), 36] := by
  rw [trans_st_7, resumeV2Logits_query_eq]
  rfl
theorem sham_36 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC = [36, (-794), 370, 324] := by
  rw [sham_st_7, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_36 : resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.INC)) Op.INC = [242, (-277), 263, (-281)] := by
  have h := clean_6
  rw [v2_2, v2_1, upstream_bundle_matches_donor]
  rw [v2_1] at h
  exact h
theorem raw_37 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.DEC = [102, 474, (-22), (-743)] := by
  rw [raw_st_7, resumeV2Logits_query_eq]
  rfl
theorem trans_37 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC = [320, (-428), 372, (-376)] := by
  rw [trans_st_7, resumeV2Logits_query_eq]
  rfl
theorem sham_37 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC = [(-8), 467, 370, (-1029)] := by
  rw [sham_st_7, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_37 : resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.INC)) Op.DEC = [180, (-200), 192, (-236)] := by
  have h := clean_7
  rw [v2_2, v2_1, upstream_bundle_matches_donor]
  rw [v2_1] at h
  exact h
theorem raw_38 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2 = [392, (-176), (-444), (-148)] := by
  rw [raw_st_7, resumeV2Logits_query_eq]
  rfl
theorem trans_38 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2 = [(-306), 244, (-191), 300] := by
  rw [trans_st_7, resumeV2Logits_query_eq]
  rfl
theorem sham_38 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2 = [456, (-305), (-139), (-503)] := by
  rw [sham_st_7, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_38 : resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.INC)) Op.ADD2 = [(-228), 233, (-230), 245] := by
  have h := clean_8
  rw [v2_2, v2_1, upstream_bundle_matches_donor]
  rw [v2_1] at h
  exact h
theorem raw_39 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.RST0 = [315, (-132), (-450), (-15)] := by
  rw [raw_st_7, resumeV2Logits_query_eq]
  rfl
theorem trans_39 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0 = [215, (-539), (-136), 317] := by
  rw [trans_st_7, resumeV2Logits_query_eq]
  rfl
theorem sham_39 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0 = [(-424), 120, 543, 23] := by
  rw [sham_st_7, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_39 : resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.INC)) Op.RST0 = [422, (-125), (-539), (-157)] := by
  have h := clean_9
  rw [v2_2, v2_1, upstream_bundle_matches_donor]
  rw [v2_1] at h
  exact h
theorem sham_dose_8 : let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); l2Sq (transportDelta model.scale sham0Int d.1 d.2) = l2Sq (transportDelta model.scale mInt d.1 d.2) := by
  rw [v1_2, v1_3]
  rfl
theorem raw_st_8 : addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2) = [[1, 18, (-5), (-9), (-3), (-1), 2, (-23)], [(-3), 1, 17, (-11), 0, 2, 5, (-21)], [(-48), 49, 3, 47, (-18), 11, (-48), 29], [58, (-74), 9, (-6), 2, 3, 14, 9]] := by
  rw [v2_2, v1_2, v1_3]
  rfl
theorem trans_st_8 : addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2) = [[15, 8, (-5), (-47), 14, (-7), 3, (-23)], [11, (-7), 17, (-48), 17, (-5), 5, (-18)], [(-48), 49, 3, 47, (-18), 11, (-48), 29], [17, (-33), 29, (-13), 8, (-3), 23, 15]] := by
  rw [v2_2, v1_2, v1_3]
  rfl
theorem sham_st_8 : addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2) = [[4, 4, (-12), (-5), (-40), 19, 2, (-29)], [6, (-37), 10, (-11), (-6), 19, (-5), (-15)], [(-48), 49, 3, 47, (-18), 11, (-48), 29], [19, (-19), 9, (-14), 16, 17, 15, 26]] := by
  rw [v2_2, v1_2, v1_3]
  rfl
theorem raw_40 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [(-668), 135, 923, 93] := by
  rw [raw_st_8, resumeV2Logits_query_eq]
  rfl
theorem trans_40 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID = [(-279), 60, 188, 190] := by
  rw [trans_st_8, resumeV2Logits_query_eq]
  rfl
theorem sham_40 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID = [(-365), 264, (-56), 299] := by
  rw [sham_st_8, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_40 : resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 1 true Op.ID Op.ADD2)) Op.ID = [(-160), 240, (-380), 256] := by
  have h := clean_15
  rw [v2_2, v2_3, upstream_bundle_matches_donor]
  rw [v2_3] at h
  exact h
theorem raw_41 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [(-233), (-585), 468, 570] := by
  rw [raw_st_8, resumeV2Logits_query_eq]
  rfl
theorem trans_41 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC = [254, (-540), 151, 37] := by
  rw [trans_st_8, resumeV2Logits_query_eq]
  rfl
theorem sham_41 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC = [267, (-501), 283, (-95)] := by
  rw [sham_st_8, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_41 : resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 1 true Op.ID Op.ADD2)) Op.INC = [212, (-146), 201, (-327)] := by
  have h := clean_16
  rw [v2_2, v2_3, upstream_bundle_matches_donor]
  rw [v2_3] at h
  exact h
theorem raw_42 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.DEC = [(-260), 568, 481, (-702)] := by
  rw [raw_st_8, resumeV2Logits_query_eq]
  rfl
theorem trans_42 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC = [163, 114, 26, (-462)] := by
  rw [trans_st_8, resumeV2Logits_query_eq]
  rfl
theorem sham_42 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC = [146, (-19), 184, (-375)] := by
  rw [sham_st_8, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_42 : resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 1 true Op.ID Op.ADD2)) Op.DEC = [229, (-317), 235, (-217)] := by
  have h := clean_17
  rw [v2_2, v2_3, upstream_bundle_matches_donor]
  rw [v2_3] at h
  exact h
theorem raw_43 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2 = [168, (-178), 26, (-188)] := by
  rw [raw_st_8, resumeV2Logits_query_eq]
  rfl
theorem trans_43 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2 = [(-121), 206, (-494), 274] := by
  rw [trans_st_8, resumeV2Logits_query_eq]
  rfl
theorem sham_43 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2 = [(-72), 112, (-313), 202] := by
  rw [sham_st_8, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_43 : resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 1 true Op.ID Op.ADD2)) Op.ADD2 = [(-261), 215, (-88), 216] := by
  have h := clean_18
  rw [v2_2, v2_3, upstream_bundle_matches_donor]
  rw [v2_3] at h
  exact h
theorem raw_44 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.RST0 = [(-62), 289, (-718), 297] := by
  rw [raw_st_8, resumeV2Logits_query_eq]
  rfl
theorem trans_44 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0 = [255, 41, (-328), (-239)] := by
  rw [trans_st_8, resumeV2Logits_query_eq]
  rfl
theorem sham_44 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0 = [509, 4, (-738), (-272)] := by
  rw [sham_st_8, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_44 : resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 1 true Op.ID Op.ADD2)) Op.RST0 = [470, (-277), (-601), (-22)] := by
  have h := clean_19
  rw [v2_2, v2_3, upstream_bundle_matches_donor]
  rw [v2_3] at h
  exact h
theorem sham_dose_9 : let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); l2Sq (transportDelta model.scale sham0Int d.1 d.2) = l2Sq (transportDelta model.scale mInt d.1 d.2) := by
  rw [v1_3, v1_0]
  rfl
theorem raw_st_9 : addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2) = [[(-8), 13, 1, (-11), 0, 6, (-11), (-29)], [7, 25, 35, (-12), 12, 5, (-3), (-23)], [(-130), 72, (-36), 62, (-68), 10, (-28), 91], [57, 98, (-8), (-18), 4, 9, (-16), 29]] := by
  rw [v2_3, v1_3, v1_0]
  rfl
theorem trans_st_9 : addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2) = [[(-6), 20, 64, (-41), 6, 0, (-12), (-69)], [6, 35, 93, (-43), 20, 0, (-3), (-63)], [(-130), 72, (-36), 62, (-68), 10, (-28), 91], [(-3), 50, 12, (-18), 12, 15, 8, 42]] := by
  rw [v2_3, v1_3, v1_0]
  rfl
theorem sham_st_9 : addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2) = [[(-48), 29, 1, (-10), (-31), 26, (-51), (-23)], [31, (-5), 30, 46, 6, 11, 4, (-15)], [(-130), 72, (-36), 62, (-68), 10, (-28), 91], [9, 34, 55, (-8), 3, 11, (-17), 37]] := by
  rw [v2_3, v1_3, v1_0]
  rfl
theorem raw_45 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [(-84), 175, (-367), 214] := by
  rw [raw_st_9, resumeV2Logits_query_eq]
  rfl
theorem trans_45 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID = [251, (-550), (-278), 394] := by
  rw [trans_st_9, resumeV2Logits_query_eq]
  rfl
theorem sham_45 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID = [(-456), 195, 674, (-146)] := by
  rw [sham_st_9, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_45 : resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.ID)) Op.ID = [444, (-134), (-630), (-90)] := by
  have h := clean_0
  rw [v2_3, v2_0, upstream_bundle_matches_donor]
  rw [v2_0] at h
  exact h
theorem raw_46 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [176, (-110), 142, (-260)] := by
  rw [raw_st_9, resumeV2Logits_query_eq]
  rfl
theorem trans_46 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC = [(-174), 163, 417, (-252)] := by
  rw [trans_st_9, resumeV2Logits_query_eq]
  rfl
theorem sham_46 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC = [7, (-606), 160, 418] := by
  rw [sham_st_9, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_46 : resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.ID)) Op.INC = [7, 670, 11, (-779)] := by
  have h := clean_1
  rw [v2_3, v2_0, upstream_bundle_matches_donor]
  rw [v2_0] at h
  exact h
theorem raw_47 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.DEC = [262, (-389), 292, (-226)] := by
  rw [raw_st_9, resumeV2Logits_query_eq]
  rfl
theorem trans_47 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC = [(-61), (-1120), 424, 972] := by
  rw [trans_st_9, resumeV2Logits_query_eq]
  rfl
theorem sham_47 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC = [(-41), 668, 161, (-944)] := by
  rw [sham_st_9, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_47 : resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.ID)) Op.DEC = [53, (-721), 92, 618] := by
  have h := clean_2
  rw [v2_3, v2_0, upstream_bundle_matches_donor]
  rw [v2_0] at h
  exact h
theorem raw_48 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2 = [(-330), 252, (-99), 295] := by
  rw [raw_st_9, resumeV2Logits_query_eq]
  rfl
theorem trans_48 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2 = [(-556), (-377), 992, 507] := by
  rw [trans_st_9, resumeV2Logits_query_eq]
  rfl
theorem sham_48 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2 = [417, (-115), (-339), (-401)] := by
  rw [sham_st_9, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_48 : resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.ID)) Op.ADD2 = [(-357), (-50), 712, 58] := by
  have h := clean_3
  rw [v2_3, v2_0, upstream_bundle_matches_donor]
  rw [v2_0] at h
  exact h
theorem raw_49 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.RST0 = [335, (-299), (-396), 70] := by
  rw [raw_st_9, resumeV2Logits_query_eq]
  rfl
theorem trans_49 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0 = [219, (-672), (-43), 350] := by
  rw [trans_st_9, resumeV2Logits_query_eq]
  rfl
theorem sham_49 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0 = [(-43), 141, (-414), 182] := by
  rw [sham_st_9, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_49 : resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.ID)) Op.RST0 = [407, (-153), (-454), (-198)] := by
  have h := clean_4
  rw [v2_3, v2_0, upstream_bundle_matches_donor]
  rw [v2_0] at h
  exact h
theorem sham_dose_10 : let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); l2Sq (transportDelta model.scale sham0Int d.1 d.2) = l2Sq (transportDelta model.scale mInt d.1 d.2) := by
  rw [v1_3, v1_1]
  rfl
theorem raw_st_10 : addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2) = [[(-8), 13, 1, (-11), 0, 6, (-11), (-29)], [7, 25, 35, (-12), 12, 5, (-3), (-23)], [(-130), 72, (-36), 62, (-68), 10, (-28), 91], [7, 154, (-8), (-18), 4, 9, (-16), 29]] := by
  rw [v2_3, v1_3, v1_1]
  rfl
theorem trans_st_10 : addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2) = [[(-22), 29, 61, 0, (-13), 6, (-13), (-69)], [(-9), 43, 91, (-3), 1, 7, (-3), (-64)], [(-130), 72, (-36), 62, (-68), 10, (-28), 91], [(-8), 64, (-10), (-12), 5, 20, (-4), 34]] := by
  rw [v2_3, v1_3, v1_1]
  rfl
theorem sham_st_10 : addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2) = [[(-49), 43, 7, (-15), 9, 4, (-51), (-18)], [19, 36, 37, 44, 12, (-8), 13, (-22)], [(-130), 72, (-36), 62, (-68), 10, (-28), 91], [1, 34, 52, 0, (-12), (-5), (-18), 18]] := by
  rw [v2_3, v1_3, v1_1]
  rfl
theorem raw_50 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [64, (-65), (-85), 29] := by
  rw [raw_st_10, resumeV2Logits_query_eq]
  rfl
theorem trans_50 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID = [238, (-281), (-413), 239] := by
  rw [trans_st_10, resumeV2Logits_query_eq]
  rfl
theorem sham_50 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID = [(-353), 245, 696, (-444)] := by
  rw [sham_st_10, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_50 : resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.INC)) Op.ID = [(-249), 251, (-207), 252] := by
  have h := clean_5
  rw [v2_3, v2_1, upstream_bundle_matches_donor]
  rw [v2_1] at h
  exact h
theorem raw_51 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [(-132), 291, 300, (-362)] := by
  rw [raw_st_10, resumeV2Logits_query_eq]
  rfl
theorem trans_51 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC = [28, 93, 25, (-167)] := by
  rw [trans_st_10, resumeV2Logits_query_eq]
  rfl
theorem sham_51 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC = [107, (-544), 182, 113] := by
  rw [sham_st_10, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_51 : resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.INC)) Op.INC = [242, (-277), 263, (-281)] := by
  have h := clean_6
  rw [v2_3, v2_1, upstream_bundle_matches_donor]
  rw [v2_1] at h
  exact h
theorem raw_52 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.DEC = [(-76), (-422), 366, 280] := by
  rw [raw_st_10, resumeV2Logits_query_eq]
  rfl
theorem trans_52 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC = [265, (-878), 348, 253] := by
  rw [trans_st_10, resumeV2Logits_query_eq]
  rfl
theorem sham_52 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC = [51, 728, 202, (-1249)] := by
  rw [sham_st_10, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_52 : resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.INC)) Op.DEC = [180, (-200), 192, (-236)] := by
  have h := clean_7
  rw [v2_3, v2_1, upstream_bundle_matches_donor]
  rw [v2_1] at h
  exact h
theorem raw_53 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2 = [(-606), 340, 230, 365] := by
  rw [raw_st_10, resumeV2Logits_query_eq]
  rfl
theorem trans_53 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2 = [(-289), (-304), 432, 446] := by
  rw [trans_st_10, resumeV2Logits_query_eq]
  rfl
theorem sham_53 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2 = [513, (-62), (-307), (-701)] := by
  rw [sham_st_10, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_53 : resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.INC)) Op.ADD2 = [(-228), 233, (-230), 245] := by
  have h := clean_8
  rw [v2_3, v2_1, upstream_bundle_matches_donor]
  rw [v2_1] at h
  exact h
theorem raw_54 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.RST0 = [56, (-166), 106, (-42)] := by
  rw [raw_st_10, resumeV2Logits_query_eq]
  rfl
theorem trans_54 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0 = [447, (-845), (-431), 508] := by
  rw [trans_st_10, resumeV2Logits_query_eq]
  rfl
theorem sham_54 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0 = [(-284), 300, 116, (-45)] := by
  rw [sham_st_10, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_54 : resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.INC)) Op.RST0 = [422, (-125), (-539), (-157)] := by
  have h := clean_9
  rw [v2_3, v2_1, upstream_bundle_matches_donor]
  rw [v2_1] at h
  exact h
theorem sham_dose_11 : let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); l2Sq (transportDelta model.scale sham0Int d.1 d.2) = l2Sq (transportDelta model.scale mInt d.1 d.2) := by
  rw [v1_3, v1_2]
  rfl
theorem raw_st_11 : addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2) = [[(-8), 13, 1, (-11), 0, 6, (-11), (-29)], [7, 25, 35, (-12), 12, 5, (-3), (-23)], [(-130), 72, (-36), 62, (-68), 10, (-28), 91], [(-49), 89, (-8), (-18), 4, 9, (-16), 29]] := by
  rw [v2_3, v1_3, v1_2]
  rfl
theorem trans_st_11 : addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2) = [[(-23), 22, 0, 26, (-18), 11, (-13), (-30)], [(-8), 32, 35, 24, (-6), 11, (-3), (-27)], [(-130), 72, (-36), 62, (-68), 10, (-28), 91], [(-9), 47, (-29), (-12), (-3), 14, (-26), 22]] := by
  rw [v2_3, v1_3, v1_2]
  rfl
theorem sham_st_11 : addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2) = [[(-12), 26, 7, (-16), 36, (-15), (-12), (-24)], [(-3), 62, 41, (-12), 17, (-13), 6, (-30)], [(-130), 72, (-36), 62, (-68), 10, (-28), 91], [(-11), 34, (-9), (-11), (-11), (-6), (-18), 11]] := by
  rw [v2_3, v1_3, v1_2]
  rfl
theorem raw_55 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [176, (-94), (-251), 1] := by
  rw [raw_st_11, resumeV2Logits_query_eq]
  rfl
theorem trans_55 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID = [(-450), 414, (-185), 351] := by
  rw [trans_st_11, resumeV2Logits_query_eq]
  rfl
theorem sham_55 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID = [(-361), 262, 176, 100] := by
  rw [sham_st_11, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_55 : resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 3 true Op.ID Op.DEC)) Op.ID = [(-472), 92, 585, 123] := by
  have h := clean_10
  rw [v2_3, v2_2, upstream_bundle_matches_donor]
  rw [v2_2] at h
  exact h
theorem raw_56 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [(-23), 281, 247, (-486)] := by
  rw [raw_st_11, resumeV2Logits_query_eq]
  rfl
theorem trans_56 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC = [58, (-316), 222, 90] := by
  rw [trans_st_11, resumeV2Logits_query_eq]
  rfl
theorem sham_56 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC = [110, (-406), 81, 183] := by
  rw [sham_st_11, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_56 : resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 3 true Op.ID Op.DEC)) Op.INC = [30, (-681), 110, 565] := by
  have h := clean_11
  rw [v2_3, v2_2, upstream_bundle_matches_donor]
  rw [v2_2] at h
  exact h
theorem raw_57 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.DEC = [(-5), (-426), 236, 270] := by
  rw [raw_st_11, resumeV2Logits_query_eq]
  rfl
theorem trans_57 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC = [186, (-18), 277, (-520)] := by
  rw [trans_st_11, resumeV2Logits_query_eq]
  rfl
theorem sham_57 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC = [257, 43, 269, (-720)] := by
  rw [sham_st_11, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_57 : resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 3 true Op.ID Op.DEC)) Op.DEC = [(-38), 519, 106, (-680)] := by
  have h := clean_12
  rw [v2_3, v2_2, upstream_bundle_matches_donor]
  rw [v2_2] at h
  exact h
theorem raw_58 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2 = [(-458), 247, 220, 239] := by
  rw [raw_st_11, resumeV2Logits_query_eq]
  rfl
theorem trans_58 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2 = [46, 104, (-206), (-45)] := by
  rw [trans_st_11, resumeV2Logits_query_eq]
  rfl
theorem sham_58 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2 = [68, 124, (-372), (-18)] := by
  rw [sham_st_11, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_58 : resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 3 true Op.ID Op.DEC)) Op.ADD2 = [383, (-228), (-396), (-118)] := by
  have h := clean_13
  rw [v2_3, v2_2, upstream_bundle_matches_donor]
  rw [v2_2] at h
  exact h
theorem raw_59 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.RST0 = [201, (-156), (-118), (-121)] := by
  rw [raw_st_11, resumeV2Logits_query_eq]
  rfl
theorem trans_59 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0 = [632, (-452), (-889), 161] := by
  rw [trans_st_11, resumeV2Logits_query_eq]
  rfl
theorem sham_59 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0 = [371, (-356), (-459), 122] := by
  rw [sham_st_11, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_59 : resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 3 true Op.ID Op.DEC)) Op.RST0 = [387, (-93), (-597), (-67)] := by
  have h := clean_14
  rw [v2_3, v2_2, upstream_bundle_matches_donor]
  rw [v2_2] at h
  exact h
theorem bundle_v1_0 : resumeV2Logits model (visit1State model 0 false Op.ID) Op.ID = [370, (-14), (-514), (-221)] := by
  rw [v1_0, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_1 : resumeV2Logits model (visit1State model 0 false Op.ID) Op.INC = [(-142), 957, 205, (-1035)] := by
  rw [v1_0, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_2 : resumeV2Logits model (visit1State model 0 false Op.ID) Op.DEC = [13, (-846), 252, 682] := by
  rw [v1_0, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_3 : resumeV2Logits model (visit1State model 0 false Op.ID) Op.ADD2 = [(-506), 131, 970, (-127)] := by
  rw [v1_0, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_4 : resumeV2Logits model (visit1State model 0 false Op.ID) Op.RST0 = [249, 109, (-248), (-422)] := by
  rw [v1_0, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_5 : resumeV2Logits model (visit1State model 1 true Op.ID) Op.ID = [301, (-356), (-283), 68] := by
  rw [v1_1, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_6 : resumeV2Logits model (visit1State model 1 true Op.ID) Op.INC = [(-219), 625, 426, (-736)] := by
  rw [v1_1, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_7 : resumeV2Logits model (visit1State model 1 true Op.ID) Op.DEC = [(-60), (-1182), 474, 979] := by
  rw [v1_1, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_8 : resumeV2Logits model (visit1State model 1 true Op.ID) Op.ADD2 = [(-576), (-198), 1190, 162] := by
  rw [v1_1, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_9 : resumeV2Logits model (visit1State model 1 true Op.ID) Op.RST0 = [174, (-234), (-28), (-111)] := by
  rw [v1_1, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_10 : resumeV2Logits model (visit1State model 2 false Op.ID) Op.ID = [324, (-98), (-377), (-148)] := by
  rw [v1_2, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_11 : resumeV2Logits model (visit1State model 2 false Op.ID) Op.INC = [(-117), 746, 291, (-901)] := by
  rw [v1_2, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_12 : resumeV2Logits model (visit1State model 2 false Op.ID) Op.DEC = [(-98), (-692), 325, 636] := by
  rw [v1_2, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_13 : resumeV2Logits model (visit1State model 2 false Op.ID) Op.ADD2 = [(-519), 87, 839, 45] := by
  rw [v1_2, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_14 : resumeV2Logits model (visit1State model 2 false Op.ID) Op.RST0 = [215, (-3), (-143), (-314)] := by
  rw [v1_2, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_15 : resumeV2Logits model (visit1State model 3 true Op.ID) Op.ID = [445, (-52), (-822), (-46)] := by
  rw [v1_3, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_16 : resumeV2Logits model (visit1State model 3 true Op.ID) Op.INC = [155, 687, (-253), (-836)] := by
  rw [v1_3, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_17 : resumeV2Logits model (visit1State model 3 true Op.ID) Op.DEC = [198, (-693), (-150), 539] := by
  rw [v1_3, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_18 : resumeV2Logits model (visit1State model 3 true Op.ID) Op.ADD2 = [(-194), (-62), 455, 8] := by
  rw [v1_3, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_19 : resumeV2Logits model (visit1State model 3 true Op.ID) Op.RST0 = [568, (-105), (-772), (-268)] := by
  rw [v1_3, resumeV2Logits_query_eq]
  rfl
def wrongIndices (lgs : List Vec) (tgts : List Nat) : List Nat :=
  ((List.range lgs.length).zip (lgs.zip tgts)).filterMap fun (i, (lg, y)) =>
    if argmax4 lg != y then some i else none
def cleanLogitsTable : List Vec := [resumeV2Logits model (visit2State model 0 false Op.ID Op.ID) Op.ID, resumeV2Logits model (visit2State model 0 false Op.ID Op.ID) Op.INC, resumeV2Logits model (visit2State model 0 false Op.ID Op.ID) Op.DEC, resumeV2Logits model (visit2State model 0 false Op.ID Op.ID) Op.ADD2, resumeV2Logits model (visit2State model 0 false Op.ID Op.ID) Op.RST0, resumeV2Logits model (visit2State model 0 false Op.ID Op.INC) Op.ID, resumeV2Logits model (visit2State model 0 false Op.ID Op.INC) Op.INC, resumeV2Logits model (visit2State model 0 false Op.ID Op.INC) Op.DEC, resumeV2Logits model (visit2State model 0 false Op.ID Op.INC) Op.ADD2, resumeV2Logits model (visit2State model 0 false Op.ID Op.INC) Op.RST0, resumeV2Logits model (visit2State model 3 true Op.ID Op.DEC) Op.ID, resumeV2Logits model (visit2State model 3 true Op.ID Op.DEC) Op.INC, resumeV2Logits model (visit2State model 3 true Op.ID Op.DEC) Op.DEC, resumeV2Logits model (visit2State model 3 true Op.ID Op.DEC) Op.ADD2, resumeV2Logits model (visit2State model 3 true Op.ID Op.DEC) Op.RST0, resumeV2Logits model (visit2State model 1 true Op.ID Op.ADD2) Op.ID, resumeV2Logits model (visit2State model 1 true Op.ID Op.ADD2) Op.INC, resumeV2Logits model (visit2State model 1 true Op.ID Op.ADD2) Op.DEC, resumeV2Logits model (visit2State model 1 true Op.ID Op.ADD2) Op.ADD2, resumeV2Logits model (visit2State model 1 true Op.ID Op.ADD2) Op.RST0]
theorem clean_logit_table : cleanLogitsTable = [[444, (-134), (-630), (-90)], [7, 670, 11, (-779)], [53, (-721), 92, 618], [(-357), (-50), 712, 58], [407, (-153), (-454), (-198)], [(-249), 251, (-207), 252], [242, (-277), 263, (-281)], [180, (-200), 192, (-236)], [(-228), 233, (-230), 245], [422, (-125), (-539), (-157)], [(-472), 92, 585, 123], [30, (-681), 110, 565], [(-38), 519, 106, (-680)], [383, (-228), (-396), (-118)], [387, (-93), (-597), (-67)], [(-160), 240, (-380), 256], [212, (-146), 201, (-327)], [229, (-317), 235, (-217)], [(-261), 215, (-88), 216], [470, (-277), (-601), (-22)]] := list_eq_cons clean_0 (list_eq_cons clean_1 (list_eq_cons clean_2 (list_eq_cons clean_3 (list_eq_cons clean_4 (list_eq_cons clean_5 (list_eq_cons clean_6 (list_eq_cons clean_7 (list_eq_cons clean_8 (list_eq_cons clean_9 (list_eq_cons clean_10 (list_eq_cons clean_11 (list_eq_cons clean_12 (list_eq_cons clean_13 (list_eq_cons clean_14 (list_eq_cons clean_15 (list_eq_cons clean_16 (list_eq_cons clean_17 (list_eq_cons clean_18 (list_eq_cons clean_19 (rfl))))))))))))))))))))
theorem clean_wrong_exact : wrongIndices cleanLogitsTable [0, 1, 3, 2, 0, 1, 2, 0, 3, 0, 2, 3, 1, 0, 0, 3, 0, 2, 1, 0] = [5, 7, 18] := by
  rw [clean_logit_table]
  rfl
def v1PosLogitsTable : List Vec := [resumeV1ToV3Logits model (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC]
theorem v1_pos_logit_table : v1PosLogitsTable = [[(-189), 216, (-239), 220], [147, (-682), 111, 390], [(-419), 76, 487, 138], [210, (-82), 233, (-435)], [(-112), 195, (-343), 204], [19, 627, 18, (-763)], [458, (-153), (-727), (-12)], [204, (-340), 220, (-115)], [(-469), 62, 611, 131], [233, (-149), 228, (-385)], [(-198), 272, (-384), 281], [70, 588, (-71), (-726)], [347, (-99), (-605), 8], [207, (-303), 229, (-165)], [(-254), 277, (-276), 278], [71, (-695), 85, 543], [(-156), 224, (-345), 239], [99, 493, (-119), (-624)], [476, (-185), (-687), (-37)], [226, (-256), 237, (-254)], [(-116), 197, (-352), 218], [123, (-652), 116, 396], [(-453), 65, 562, 146], [226, (-189), 242, (-343)]] := list_eq_cons v1p_0 (list_eq_cons v1p_1 (list_eq_cons v1p_2 (list_eq_cons v1p_3 (list_eq_cons v1p_4 (list_eq_cons v1p_5 (list_eq_cons v1p_6 (list_eq_cons v1p_7 (list_eq_cons v1p_8 (list_eq_cons v1p_9 (list_eq_cons v1p_10 (list_eq_cons v1p_11 (list_eq_cons v1p_12 (list_eq_cons v1p_13 (list_eq_cons v1p_14 (list_eq_cons v1p_15 (list_eq_cons v1p_16 (list_eq_cons v1p_17 (list_eq_cons v1p_18 (list_eq_cons v1p_19 (list_eq_cons v1p_20 (list_eq_cons v1p_21 (list_eq_cons v1p_22 (list_eq_cons v1p_23 (rfl))))))))))))))))))))))))
theorem v1_pos_wrong_exact : wrongIndices v1PosLogitsTable [1, 3, 2, 0, 3, 1, 0, 2, 2, 0, 3, 1, 0, 2, 1, 3, 3, 1, 0, 2, 1, 3, 2, 0] = [0, 3, 14, 20, 23] := by
  rw [v1_pos_logit_table]
  rfl
def rawLogitsTable : List Vec := [resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.RST0]
theorem raw_logit_table : rawLogitsTable = [[251, (-136), (-208), (-131)], [(-241), 795, 459, (-892)], [(-185), (-740), 513, 675], [(-592), 37, 1121, (-4)], [136, (-35), 29, (-292)], [371, (-98), (-391), (-231)], [(-108), 815, 260, (-982)], [(-43), (-714), 302, 574], [(-440), 41, 947, (-123)], [267, (-19), (-170), (-374)], [449, (-81), (-697), (-121)], [131, 635, (-147), (-828)], [104, (-617), (-34), 509], [(-205), (-56), 515, (-37)], [537, (-144), (-650), (-276)], [(-549), 393, 21, 363], [27, (-449), 268, 231], [9, 171, 267, (-456)], [131, (-56), (-208), (-12)], [607, (-181), (-968), (-36)], [(-333), 301, (-205), 310], [263, (-340), 296, (-282)], [154, (-131), 144, (-241)], [(-140), 172, (-238), 178], [571, (-109), (-774), (-242)], [(-669), 485, (-48), 489], [(-50), (-359), 387, 150], [(-114), 193, 273, (-304)], [(-17), 16, (-87), 43], [579, (-58), (-1029), (-98)], [(-523), 55, 845, 23], [(-86), (-712), 383, 551], [(-114), 526, 368, (-790)], [318, (-235), (-97), (-257)], [(-6), 238, (-684), 256], [(-307), 18, 461, 47], [102, (-675), 27, 516], [102, 474, (-22), (-743)], [392, (-176), (-444), (-148)], [315, (-132), (-450), (-15)], [(-668), 135, 923, 93], [(-233), (-585), 468, 570], [(-260), 568, 481, (-702)], [168, (-178), 26, (-188)], [(-62), 289, (-718), 297], [(-84), 175, (-367), 214], [176, (-110), 142, (-260)], [262, (-389), 292, (-226)], [(-330), 252, (-99), 295], [335, (-299), (-396), 70], [64, (-65), (-85), 29], [(-132), 291, 300, (-362)], [(-76), (-422), 366, 280], [(-606), 340, 230, 365], [56, (-166), 106, (-42)], [176, (-94), (-251), 1], [(-23), 281, 247, (-486)], [(-5), (-426), 236, 270], [(-458), 247, 220, 239], [201, (-156), (-118), (-121)]] := list_eq_cons raw_0 (list_eq_cons raw_1 (list_eq_cons raw_2 (list_eq_cons raw_3 (list_eq_cons raw_4 (list_eq_cons raw_5 (list_eq_cons raw_6 (list_eq_cons raw_7 (list_eq_cons raw_8 (list_eq_cons raw_9 (list_eq_cons raw_10 (list_eq_cons raw_11 (list_eq_cons raw_12 (list_eq_cons raw_13 (list_eq_cons raw_14 (list_eq_cons raw_15 (list_eq_cons raw_16 (list_eq_cons raw_17 (list_eq_cons raw_18 (list_eq_cons raw_19 (list_eq_cons raw_20 (list_eq_cons raw_21 (list_eq_cons raw_22 (list_eq_cons raw_23 (list_eq_cons raw_24 (list_eq_cons raw_25 (list_eq_cons raw_26 (list_eq_cons raw_27 (list_eq_cons raw_28 (list_eq_cons raw_29 (list_eq_cons raw_30 (list_eq_cons raw_31 (list_eq_cons raw_32 (list_eq_cons raw_33 (list_eq_cons raw_34 (list_eq_cons raw_35 (list_eq_cons raw_36 (list_eq_cons raw_37 (list_eq_cons raw_38 (list_eq_cons raw_39 (list_eq_cons raw_40 (list_eq_cons raw_41 (list_eq_cons raw_42 (list_eq_cons raw_43 (list_eq_cons raw_44 (list_eq_cons raw_45 (list_eq_cons raw_46 (list_eq_cons raw_47 (list_eq_cons raw_48 (list_eq_cons raw_49 (list_eq_cons raw_50 (list_eq_cons raw_51 (list_eq_cons raw_52 (list_eq_cons raw_53 (list_eq_cons raw_54 (list_eq_cons raw_55 (list_eq_cons raw_56 (list_eq_cons raw_57 (list_eq_cons raw_58 (list_eq_cons raw_59 (rfl))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))
theorem raw_wrong_exact : wrongIndices rawLogitsTable [1, 2, 0, 3, 0, 2, 3, 1, 0, 0, 3, 0, 2, 1, 0, 0, 1, 3, 2, 0, 2, 3, 1, 0, 0, 3, 0, 2, 1, 0, 0, 1, 3, 2, 0, 1, 2, 0, 3, 0, 3, 0, 2, 1, 0, 0, 1, 3, 2, 0, 1, 2, 0, 3, 0, 2, 3, 1, 0, 0] = [0, 1, 2, 3, 5, 6, 7, 8, 10, 11, 12, 13, 15, 16, 17, 18, 20, 21, 22, 23, 26, 28, 30, 31, 32, 33, 34, 35, 36, 37, 38, 40, 41, 42, 43, 44, 45, 46, 47, 48, 50, 52, 54, 55, 56, 57, 58] := by
  rw [raw_logit_table]
  rfl
def transLogitsTable : List Vec := [resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0]
theorem trans_logit_table : transLogitsTable = [[190, 60, (-711), 163], [187, 366, (-261), (-499)], [168, (-583), 3, 361], [(-165), (-166), 347, 182], [632, (-362), (-830), (-15)], [(-684), 448, (-117), 625], [109, (-547), 439, 84], [(-288), 356, 141, (-83)], [31, (-193), (-35), 186], [605, 151, (-1148), (-270)], [(-208), 324, (-412), 253], [377, (-248), 317, (-576)], [1, (-65), (-24), 81], [(-17), 56, 16, (-53)], [625, 243, (-950), (-575)], [178, 59, (-247), (-173)], [(-4), 416, 254, (-675)], [(-98), (-398), 288, 346], [(-504), 324, 226, 218], [164, 97, (-108), (-353)], [(-616), 6, 586, 456], [93, (-907), 376, 518], [(-212), 319, 296, (-316)], [240, (-474), (-204), 248], [316, 290, (-803), (-228)], [(-283), (-67), 254, 288], [349, (-699), 431, (-149)], [(-66), 201, (-24), (-138)], [117, (-218), (-213), 177], [419, 467, (-671), (-706)], [51, (-216), (-27), 154], [(-283), 402, 262, (-235)], [(-9), (-656), 468, 330], [(-665), 182, 302, 553], [27, (-356), 190, 135], [11, (-46), 19, 0], [(-65), 75, (-47), 36], [320, (-428), 372, (-376)], [(-306), 244, (-191), 300], [215, (-539), (-136), 317], [(-279), 60, 188, 190], [254, (-540), 151, 37], [163, 114, 26, (-462)], [(-121), 206, (-494), 274], [255, 41, (-328), (-239)], [251, (-550), (-278), 394], [(-174), 163, 417, (-252)], [(-61), (-1120), 424, 972], [(-556), (-377), 992, 507], [219, (-672), (-43), 350], [238, (-281), (-413), 239], [28, 93, 25, (-167)], [265, (-878), 348, 253], [(-289), (-304), 432, 446], [447, (-845), (-431), 508], [(-450), 414, (-185), 351], [58, (-316), 222, 90], [186, (-18), 277, (-520)], [46, 104, (-206), (-45)], [632, (-452), (-889), 161]] := list_eq_cons trans_0 (list_eq_cons trans_1 (list_eq_cons trans_2 (list_eq_cons trans_3 (list_eq_cons trans_4 (list_eq_cons trans_5 (list_eq_cons trans_6 (list_eq_cons trans_7 (list_eq_cons trans_8 (list_eq_cons trans_9 (list_eq_cons trans_10 (list_eq_cons trans_11 (list_eq_cons trans_12 (list_eq_cons trans_13 (list_eq_cons trans_14 (list_eq_cons trans_15 (list_eq_cons trans_16 (list_eq_cons trans_17 (list_eq_cons trans_18 (list_eq_cons trans_19 (list_eq_cons trans_20 (list_eq_cons trans_21 (list_eq_cons trans_22 (list_eq_cons trans_23 (list_eq_cons trans_24 (list_eq_cons trans_25 (list_eq_cons trans_26 (list_eq_cons trans_27 (list_eq_cons trans_28 (list_eq_cons trans_29 (list_eq_cons trans_30 (list_eq_cons trans_31 (list_eq_cons trans_32 (list_eq_cons trans_33 (list_eq_cons trans_34 (list_eq_cons trans_35 (list_eq_cons trans_36 (list_eq_cons trans_37 (list_eq_cons trans_38 (list_eq_cons trans_39 (list_eq_cons trans_40 (list_eq_cons trans_41 (list_eq_cons trans_42 (list_eq_cons trans_43 (list_eq_cons trans_44 (list_eq_cons trans_45 (list_eq_cons trans_46 (list_eq_cons trans_47 (list_eq_cons trans_48 (list_eq_cons trans_49 (list_eq_cons trans_50 (list_eq_cons trans_51 (list_eq_cons trans_52 (list_eq_cons trans_53 (list_eq_cons trans_54 (list_eq_cons trans_55 (list_eq_cons trans_56 (list_eq_cons trans_57 (list_eq_cons trans_58 (list_eq_cons trans_59 (rfl))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))
theorem trans_wrong_exact : wrongIndices transLogitsTable [1, 2, 0, 3, 0, 2, 3, 1, 0, 0, 3, 0, 2, 1, 0, 0, 1, 3, 2, 0, 2, 3, 1, 0, 0, 3, 0, 2, 1, 0, 0, 1, 3, 2, 0, 1, 2, 0, 3, 0, 3, 0, 2, 1, 0, 0, 1, 3, 2, 0, 1, 2, 0, 3, 0, 2, 3, 1, 0, 0] = [0, 1, 2, 3, 5, 6, 8, 10, 12, 18, 23, 26, 27, 28, 29, 30, 32, 33, 34, 35, 36, 37, 39, 42, 43, 45, 46, 49, 50, 51, 52, 54, 55, 56, 57, 58] := by
  rw [trans_logit_table]
  rfl
def shamLogitsTable : List Vec := [resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0]
theorem sham_logit_table : shamLogitsTable = [[151, (-61), (-383), 105], [38, 284, 170, (-517)], [183, (-593), 268, 127], [(-403), 90, 260, 302], [320, (-292), (-332), 6], [342, (-147), (-370), (-140)], [(-174), 815, 341, (-931)], [(-17), (-985), 389, 780], [(-541), 8, 1113, (-43)], [220, (-35), (-109), (-321)], [423, (-87), (-476), (-258)], [(-99), 898, 245, (-1075)], [45, (-886), 307, 629], [(-468), 69, 1022, (-165)], [297, 58, (-213), (-472)], [274, 52, (-597), (-40)], [199, 320, 47, (-705)], [75, (-425), 37, 314], [(-285), 179, 339, (-15)], [491, (-49), (-623), (-297)], [443, (-12), (-581), (-263)], [(-69), 952, 135, (-1067)], [49, (-774), 190, 617], [(-444), 148, 913, (-174)], [319, 111, (-324), (-450)], [518, 90, (-669), (-439)], [(-1), 1080, 43, (-1257)], [140, (-713), 113, 456], [(-376), 249, 829, (-341)], [386, 220, (-410), (-622)], [(-507), 8, 831, (-14)], [(-48), (-794), 319, 556], [(-93), 480, 330, (-818)], [372, (-305), (-193), (-268)], [(-354), 300, (-120), 260], [(-421), 4, 879, (-243)], [36, (-794), 370, 324], [(-8), 467, 370, (-1029)], [456, (-305), (-139), (-503)], [(-424), 120, 543, 23], [(-365), 264, (-56), 299], [267, (-501), 283, (-95)], [146, (-19), 184, (-375)], [(-72), 112, (-313), 202], [509, 4, (-738), (-272)], [(-456), 195, 674, (-146)], [7, (-606), 160, 418], [(-41), 668, 161, (-944)], [417, (-115), (-339), (-401)], [(-43), 141, (-414), 182], [(-353), 245, 696, (-444)], [107, (-544), 182, 113], [51, 728, 202, (-1249)], [513, (-62), (-307), (-701)], [(-284), 300, 116, (-45)], [(-361), 262, 176, 100], [110, (-406), 81, 183], [257, 43, 269, (-720)], [68, 124, (-372), (-18)], [371, (-356), (-459), 122]] := list_eq_cons sham_0 (list_eq_cons sham_1 (list_eq_cons sham_2 (list_eq_cons sham_3 (list_eq_cons sham_4 (list_eq_cons sham_5 (list_eq_cons sham_6 (list_eq_cons sham_7 (list_eq_cons sham_8 (list_eq_cons sham_9 (list_eq_cons sham_10 (list_eq_cons sham_11 (list_eq_cons sham_12 (list_eq_cons sham_13 (list_eq_cons sham_14 (list_eq_cons sham_15 (list_eq_cons sham_16 (list_eq_cons sham_17 (list_eq_cons sham_18 (list_eq_cons sham_19 (list_eq_cons sham_20 (list_eq_cons sham_21 (list_eq_cons sham_22 (list_eq_cons sham_23 (list_eq_cons sham_24 (list_eq_cons sham_25 (list_eq_cons sham_26 (list_eq_cons sham_27 (list_eq_cons sham_28 (list_eq_cons sham_29 (list_eq_cons sham_30 (list_eq_cons sham_31 (list_eq_cons sham_32 (list_eq_cons sham_33 (list_eq_cons sham_34 (list_eq_cons sham_35 (list_eq_cons sham_36 (list_eq_cons sham_37 (list_eq_cons sham_38 (list_eq_cons sham_39 (list_eq_cons sham_40 (list_eq_cons sham_41 (list_eq_cons sham_42 (list_eq_cons sham_43 (list_eq_cons sham_44 (list_eq_cons sham_45 (list_eq_cons sham_46 (list_eq_cons sham_47 (list_eq_cons sham_48 (list_eq_cons sham_49 (list_eq_cons sham_50 (list_eq_cons sham_51 (list_eq_cons sham_52 (list_eq_cons sham_53 (list_eq_cons sham_54 (list_eq_cons sham_55 (list_eq_cons sham_56 (list_eq_cons sham_57 (list_eq_cons sham_58 (list_eq_cons sham_59 (rfl))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))
theorem sham_wrong_exact : wrongIndices shamLogitsTable [1, 2, 0, 3, 0, 2, 3, 1, 0, 0, 3, 0, 2, 1, 0, 0, 1, 3, 2, 0, 2, 3, 1, 0, 0, 3, 0, 2, 1, 0, 0, 1, 3, 2, 0, 1, 2, 0, 3, 0, 3, 0, 2, 1, 0, 0, 1, 3, 2, 0, 1, 2, 0, 3, 0, 2, 3, 1, 0, 0] = [0, 1, 2, 5, 6, 7, 8, 10, 11, 12, 13, 20, 21, 22, 23, 25, 26, 27, 28, 30, 31, 32, 33, 34, 35, 37, 38, 39, 41, 43, 45, 46, 47, 48, 49, 50, 52, 53, 54, 55, 57, 58] := by
  rw [sham_logit_table]
  rfl
def bundleV2LogitsTable : List Vec := [resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 0 false Op.ID Op.INC)) Op.ID, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 0 false Op.ID Op.INC)) Op.INC, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 0 false Op.ID Op.INC)) Op.DEC, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 0 false Op.ID Op.INC)) Op.ADD2, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 0 false Op.ID Op.INC)) Op.RST0, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 3 true Op.ID Op.DEC)) Op.ID, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 3 true Op.ID Op.DEC)) Op.INC, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 3 true Op.ID Op.DEC)) Op.DEC, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 3 true Op.ID Op.DEC)) Op.ADD2, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 3 true Op.ID Op.DEC)) Op.RST0, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 1 true Op.ID Op.ADD2)) Op.ID, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 1 true Op.ID Op.ADD2)) Op.INC, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 1 true Op.ID Op.ADD2)) Op.DEC, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 1 true Op.ID Op.ADD2)) Op.ADD2, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 1 true Op.ID Op.ADD2)) Op.RST0, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 0 false Op.ID Op.ID)) Op.ID, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 0 false Op.ID Op.ID)) Op.INC, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 0 false Op.ID Op.ID)) Op.DEC, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 0 false Op.ID Op.ID)) Op.ADD2, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 0 false Op.ID Op.ID)) Op.RST0, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 3 true Op.ID Op.DEC)) Op.ID, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 3 true Op.ID Op.DEC)) Op.INC, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 3 true Op.ID Op.DEC)) Op.DEC, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 3 true Op.ID Op.DEC)) Op.ADD2, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 3 true Op.ID Op.DEC)) Op.RST0, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 1 true Op.ID Op.ADD2)) Op.ID, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 1 true Op.ID Op.ADD2)) Op.INC, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 1 true Op.ID Op.ADD2)) Op.DEC, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 1 true Op.ID Op.ADD2)) Op.ADD2, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 1 true Op.ID Op.ADD2)) Op.RST0, resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.ID)) Op.ID, resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.ID)) Op.INC, resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.ID)) Op.DEC, resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.ID)) Op.ADD2, resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.ID)) Op.RST0, resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.INC)) Op.ID, resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.INC)) Op.INC, resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.INC)) Op.DEC, resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.INC)) Op.ADD2, resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.INC)) Op.RST0, resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 1 true Op.ID Op.ADD2)) Op.ID, resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 1 true Op.ID Op.ADD2)) Op.INC, resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 1 true Op.ID Op.ADD2)) Op.DEC, resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 1 true Op.ID Op.ADD2)) Op.ADD2, resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 1 true Op.ID Op.ADD2)) Op.RST0, resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.ID)) Op.ID, resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.ID)) Op.INC, resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.ID)) Op.DEC, resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.ID)) Op.ADD2, resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.ID)) Op.RST0, resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.INC)) Op.ID, resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.INC)) Op.INC, resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.INC)) Op.DEC, resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.INC)) Op.ADD2, resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.INC)) Op.RST0, resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 3 true Op.ID Op.DEC)) Op.ID, resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 3 true Op.ID Op.DEC)) Op.INC, resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 3 true Op.ID Op.DEC)) Op.DEC, resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 3 true Op.ID Op.DEC)) Op.ADD2, resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 3 true Op.ID Op.DEC)) Op.RST0]
theorem bundle_v2_logit_table : bundleV2LogitsTable = [[(-249), 251, (-207), 252], [242, (-277), 263, (-281)], [180, (-200), 192, (-236)], [(-228), 233, (-230), 245], [422, (-125), (-539), (-157)], [(-472), 92, 585, 123], [30, (-681), 110, 565], [(-38), 519, 106, (-680)], [383, (-228), (-396), (-118)], [387, (-93), (-597), (-67)], [(-160), 240, (-380), 256], [212, (-146), 201, (-327)], [229, (-317), 235, (-217)], [(-261), 215, (-88), 216], [470, (-277), (-601), (-22)], [444, (-134), (-630), (-90)], [7, 670, 11, (-779)], [53, (-721), 92, 618], [(-357), (-50), 712, 58], [407, (-153), (-454), (-198)], [(-472), 92, 585, 123], [30, (-681), 110, 565], [(-38), 519, 106, (-680)], [383, (-228), (-396), (-118)], [387, (-93), (-597), (-67)], [(-160), 240, (-380), 256], [212, (-146), 201, (-327)], [229, (-317), 235, (-217)], [(-261), 215, (-88), 216], [470, (-277), (-601), (-22)], [444, (-134), (-630), (-90)], [7, 670, 11, (-779)], [53, (-721), 92, 618], [(-357), (-50), 712, 58], [407, (-153), (-454), (-198)], [(-249), 251, (-207), 252], [242, (-277), 263, (-281)], [180, (-200), 192, (-236)], [(-228), 233, (-230), 245], [422, (-125), (-539), (-157)], [(-160), 240, (-380), 256], [212, (-146), 201, (-327)], [229, (-317), 235, (-217)], [(-261), 215, (-88), 216], [470, (-277), (-601), (-22)], [444, (-134), (-630), (-90)], [7, 670, 11, (-779)], [53, (-721), 92, 618], [(-357), (-50), 712, 58], [407, (-153), (-454), (-198)], [(-249), 251, (-207), 252], [242, (-277), 263, (-281)], [180, (-200), 192, (-236)], [(-228), 233, (-230), 245], [422, (-125), (-539), (-157)], [(-472), 92, 585, 123], [30, (-681), 110, 565], [(-38), 519, 106, (-680)], [383, (-228), (-396), (-118)], [387, (-93), (-597), (-67)]] := list_eq_cons bundle_v2_0 (list_eq_cons bundle_v2_1 (list_eq_cons bundle_v2_2 (list_eq_cons bundle_v2_3 (list_eq_cons bundle_v2_4 (list_eq_cons bundle_v2_5 (list_eq_cons bundle_v2_6 (list_eq_cons bundle_v2_7 (list_eq_cons bundle_v2_8 (list_eq_cons bundle_v2_9 (list_eq_cons bundle_v2_10 (list_eq_cons bundle_v2_11 (list_eq_cons bundle_v2_12 (list_eq_cons bundle_v2_13 (list_eq_cons bundle_v2_14 (list_eq_cons bundle_v2_15 (list_eq_cons bundle_v2_16 (list_eq_cons bundle_v2_17 (list_eq_cons bundle_v2_18 (list_eq_cons bundle_v2_19 (list_eq_cons bundle_v2_20 (list_eq_cons bundle_v2_21 (list_eq_cons bundle_v2_22 (list_eq_cons bundle_v2_23 (list_eq_cons bundle_v2_24 (list_eq_cons bundle_v2_25 (list_eq_cons bundle_v2_26 (list_eq_cons bundle_v2_27 (list_eq_cons bundle_v2_28 (list_eq_cons bundle_v2_29 (list_eq_cons bundle_v2_30 (list_eq_cons bundle_v2_31 (list_eq_cons bundle_v2_32 (list_eq_cons bundle_v2_33 (list_eq_cons bundle_v2_34 (list_eq_cons bundle_v2_35 (list_eq_cons bundle_v2_36 (list_eq_cons bundle_v2_37 (list_eq_cons bundle_v2_38 (list_eq_cons bundle_v2_39 (list_eq_cons bundle_v2_40 (list_eq_cons bundle_v2_41 (list_eq_cons bundle_v2_42 (list_eq_cons bundle_v2_43 (list_eq_cons bundle_v2_44 (list_eq_cons bundle_v2_45 (list_eq_cons bundle_v2_46 (list_eq_cons bundle_v2_47 (list_eq_cons bundle_v2_48 (list_eq_cons bundle_v2_49 (list_eq_cons bundle_v2_50 (list_eq_cons bundle_v2_51 (list_eq_cons bundle_v2_52 (list_eq_cons bundle_v2_53 (list_eq_cons bundle_v2_54 (list_eq_cons bundle_v2_55 (list_eq_cons bundle_v2_56 (list_eq_cons bundle_v2_57 (list_eq_cons bundle_v2_58 (list_eq_cons bundle_v2_59 (rfl))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))
theorem bundle_v2_wrong_exact : wrongIndices bundleV2LogitsTable [1, 2, 0, 3, 0, 2, 3, 1, 0, 0, 3, 0, 2, 1, 0, 0, 1, 3, 2, 0, 2, 3, 1, 0, 0, 3, 0, 2, 1, 0, 0, 1, 3, 2, 0, 1, 2, 0, 3, 0, 3, 0, 2, 1, 0, 0, 1, 3, 2, 0, 1, 2, 0, 3, 0, 2, 3, 1, 0, 0] = [0, 2, 13, 28, 35, 37, 43, 50, 52] := by
  rw [bundle_v2_logit_table]
  rfl
def bundleV1LogitsTable : List Vec := [resumeV2Logits model (visit1State model 0 false Op.ID) Op.ID, resumeV2Logits model (visit1State model 0 false Op.ID) Op.INC, resumeV2Logits model (visit1State model 0 false Op.ID) Op.DEC, resumeV2Logits model (visit1State model 0 false Op.ID) Op.ADD2, resumeV2Logits model (visit1State model 0 false Op.ID) Op.RST0, resumeV2Logits model (visit1State model 1 true Op.ID) Op.ID, resumeV2Logits model (visit1State model 1 true Op.ID) Op.INC, resumeV2Logits model (visit1State model 1 true Op.ID) Op.DEC, resumeV2Logits model (visit1State model 1 true Op.ID) Op.ADD2, resumeV2Logits model (visit1State model 1 true Op.ID) Op.RST0, resumeV2Logits model (visit1State model 2 false Op.ID) Op.ID, resumeV2Logits model (visit1State model 2 false Op.ID) Op.INC, resumeV2Logits model (visit1State model 2 false Op.ID) Op.DEC, resumeV2Logits model (visit1State model 2 false Op.ID) Op.ADD2, resumeV2Logits model (visit1State model 2 false Op.ID) Op.RST0, resumeV2Logits model (visit1State model 3 true Op.ID) Op.ID, resumeV2Logits model (visit1State model 3 true Op.ID) Op.INC, resumeV2Logits model (visit1State model 3 true Op.ID) Op.DEC, resumeV2Logits model (visit1State model 3 true Op.ID) Op.ADD2, resumeV2Logits model (visit1State model 3 true Op.ID) Op.RST0]
theorem bundle_v1_logit_table : bundleV1LogitsTable = [[370, (-14), (-514), (-221)], [(-142), 957, 205, (-1035)], [13, (-846), 252, 682], [(-506), 131, 970, (-127)], [249, 109, (-248), (-422)], [301, (-356), (-283), 68], [(-219), 625, 426, (-736)], [(-60), (-1182), 474, 979], [(-576), (-198), 1190, 162], [174, (-234), (-28), (-111)], [324, (-98), (-377), (-148)], [(-117), 746, 291, (-901)], [(-98), (-692), 325, 636], [(-519), 87, 839, 45], [215, (-3), (-143), (-314)], [445, (-52), (-822), (-46)], [155, 687, (-253), (-836)], [198, (-693), (-150), 539], [(-194), (-62), 455, 8], [568, (-105), (-772), (-268)]] := list_eq_cons bundle_v1_0 (list_eq_cons bundle_v1_1 (list_eq_cons bundle_v1_2 (list_eq_cons bundle_v1_3 (list_eq_cons bundle_v1_4 (list_eq_cons bundle_v1_5 (list_eq_cons bundle_v1_6 (list_eq_cons bundle_v1_7 (list_eq_cons bundle_v1_8 (list_eq_cons bundle_v1_9 (list_eq_cons bundle_v1_10 (list_eq_cons bundle_v1_11 (list_eq_cons bundle_v1_12 (list_eq_cons bundle_v1_13 (list_eq_cons bundle_v1_14 (list_eq_cons bundle_v1_15 (list_eq_cons bundle_v1_16 (list_eq_cons bundle_v1_17 (list_eq_cons bundle_v1_18 (list_eq_cons bundle_v1_19 (rfl))))))))))))))))))))
theorem bundle_v1_wrong_exact : wrongIndices bundleV1LogitsTable [0, 1, 3, 2, 0, 1, 2, 0, 3, 0, 2, 3, 1, 0, 0, 3, 0, 2, 1, 0] = [5, 6, 7, 8, 10, 11, 12, 13, 15, 16, 17, 18] := by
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
