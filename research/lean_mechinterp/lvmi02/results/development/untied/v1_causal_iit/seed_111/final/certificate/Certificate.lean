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
-- Exact exported model SHA-256: 7980541bf1e5bdbc3947ea7c48a6779eaf08f906cca7c6c8df803c6f10eab283
-- Exact exported transport spec SHA-256: c738d283266d5d81e279762b586f7d68ea10c144aaa075a174ea0f38df5b1767
def block1 : Block := {
  attentionWeight := [[(-8), (-32), 0, (-7), (-87), 32, 39, (-14)], [(-15), 74, 1, (-4), 129, 18, 73, (-22)], [12, 14, 0, (-39), 3, (-46), 37, 12], [14, 7, 0, (-38), (-26), (-68), (-39), (-3)], [35, (-27), 0, (-42), (-91), 3, 22, 30], [41, 32, 0, (-88), (-31), (-36), (-52), 13], [19, 51, 0, (-57), 50, 86, (-68), (-2)], [22, 0, 0, (-43), (-50), (-62), (-13), (-2)]],
  attentionBias := [(-3), (-3), (-6), 3, 7, 9, 7, (-8)],
  mlpInWeight := [[(-9), 17, (-7), (-8), 11, 18, 20, (-33)], [(-9), 3, (-23), 16, (-40), (-31), (-36), 12], [(-69), 32, 13, 81, (-44), 98, 25, 27], [(-3), 12, 2, 32, 25, (-18), (-8), (-1)], [(-32), 19, 22, 64, (-33), 69, 24, 1], [45, 52, (-18), (-69), (-64), (-89), 21, (-7)], [(-7), 37, 44, (-61), (-9), 11, 21, (-19)], [32, 4, 7, 36, 40, (-11), (-38), (-16)], [61, (-76), (-17), 70, 51, 42, (-6), 35], [(-15), 9, (-29), 30, 16, 12, (-18), (-24)], [10, (-34), (-30), 22, 33, (-42), 4, 12], [9, (-16), 15, 2, (-24), (-21), 2, 21], [(-37), 12, (-14), (-34), (-95), 17, 121, 8], [0, (-22), (-22), 57, (-12), 55, 20, 15], [2, 12, (-8), (-30), (-63), 67, 87, (-20)], [(-9), (-8), 5, (-13), 37, (-6), (-19), 5], [36, (-15), 34, 30, 35, (-14), (-80), 15], [(-14), (-35), (-2), (-23), (-66), (-45), 15, 4], [(-18), (-9), 13, 53, 26, 35, 6, 27], [(-22), 56, 13, (-47), (-49), (-52), (-4), (-4)], [31, (-47), 0, (-5), 117, 44, 97, 11], [22, 43, 32, (-17), 97, 72, (-24), 18], [4, 11, (-29), (-4), (-9), (-15), 4, (-23)], [(-31), 30, 0, 6, (-70), (-57), (-72), 8]],
  mlpInBias := [(-18), (-18), 10, (-19), (-32), (-2), (-15), (-20), (-17), 5, 3, 2, 9, (-4), (-32), 4, (-10), (-11), (-4), (-32), 5, 2, (-14), (-18)],
  mlpOutWeight := [[70, 25, 44, 14, (-65), (-60), 68, (-42), (-50), 30, 26, 0, 39, (-42), (-110), (-1), 52, (-24), (-48), (-8), 57, (-31), 49, 51], [38, 13, (-65), 5, 57, (-79), (-43), (-39), 46, (-42), 29, 14, 84, (-25), (-98), 8, (-10), 34, 4, (-73), (-59), 65, 12, (-1)], [13, 12, (-2), 11, (-19), 13, (-37), 11, (-5), 71, 30, (-14), 1, 8, 11, (-10), (-9), 9, (-13), 8, 4, (-12), 52, (-14)], [0, (-5), 0, 0, (-1), 4, 0, 1, (-2), (-9), (-3), (-7), 4, (-1), (-1), 1, (-7), 8, (-5), 0, 0, 0, 5, (-5)], [(-9), 1, (-1), (-10), 2, 0, 0, (-4), 1, (-9), (-1), (-1), 2, 1, 6, (-11), (-1), 10, (-3), 2, (-10), (-7), 4, 12], [(-2), 3, 1, 0, (-1), (-1), (-1), 5, 0, 0, 3, 6, (-2), (-1), (-2), 4, 2, 2, 1, 1, (-6), (-2), 0, 7], [(-8), 1, 2, (-5), (-2), (-1), (-9), 12, 2, (-6), 8, 10, (-9), 0, (-5), 4, 2, 6, 0, 10, (-20), (-7), (-3), 18], [0, (-2), (-1), (-3), (-1), (-4), 5, 0, 1, 7, (-1), (-11), (-1), 0, 2, (-12), 6, (-5), 4, (-5), 3, 0, 0, 1]],
  mlpOutBias := [(-11), 11, (-1), (-4), (-7), 1, (-3), (-4)]
}
def block2 : Block := {
  attentionWeight := [[(-12), 9, 5, (-48), (-60), 3, 3, 15], [4, (-11), 0, 43, 74, 12, 13, (-18)], [0, (-6), (-47), 70, (-34), (-46), (-58), (-4)], [0, (-2), (-6), (-68), 0, (-20), (-13), 2], [(-1), (-7), 5, (-14), (-57), 15, 28, 10], [0, 2, 5, (-12), 24, (-55), 12, (-11)], [4, (-3), 5, 3, 74, 27, (-52), 0], [(-6), 6, (-3), 14, (-20), (-53), 9, (-47)]],
  attentionBias := [6, (-10), (-1), 1, 2, 3, (-8), (-13)],
  mlpInWeight := [[(-7), 6, 6, (-48), (-5), (-9), 22, 6], [(-14), 12, 19, 13, 32, 1, (-52), 27], [19, 31, 9, 64, (-17), 55, 66, 21], [(-2), 5, 5, 22, 88, (-36), (-32), (-27)], [(-21), (-8), (-19), 34, (-16), (-5), 33, 33], [13, 35, 12, (-24), (-10), (-25), 38, 8], [5, 3, 18, (-64), (-23), 42, 18, (-13)], [19, (-12), 4, 36, 45, (-52), (-37), (-19)], [10, 10, (-26), 27, 17, 17, (-23), 29], [7, 13, (-17), 53, 12, 52, (-14), (-9)], [9, (-1), (-3), 49, 12, (-72), 10, 24], [6, 2, 13, (-33), (-47), (-53), 17, (-2)], [(-17), (-22), (-27), 3, (-30), (-20), 37, 13], [(-9), (-14), 11, 40, (-19), 42, 56, 11], [32, 35, (-23), (-8), 1, (-9), 11, (-5)], [(-15), 24, 2, (-55), 33, (-39), (-24), 13], [13, 15, 11, (-12), 28, 6, (-29), 23], [(-14), (-11), 28, (-45), (-11), (-56), 22, (-6)], [(-24), 17, 61, (-21), (-1), (-8), 23, 25], [(-5), 7, (-2), (-39), 13, (-46), (-27), (-13)], [19, (-20), (-25), 33, (-9), (-18), 94, 8], [17, 19, 17, (-2), 23, 2, (-61), (-13)], [(-19), 17, (-15), 7, (-40), (-27), 63, 3], [(-13), 18, 7, (-20), (-40), (-49), 15, 8]],
  mlpInBias := [2, (-15), (-16), (-11), 0, (-1), 2, 10, (-10), (-2), 4, 6, 5, (-10), (-2), (-20), (-21), (-13), (-16), (-13), (-11), (-7), (-13), (-5)],
  mlpOutWeight := [[9, 31, 39, (-8), 9, (-29), (-3), (-39), (-4), (-22), 8, 6, 26, (-17), (-25), 28, 16, 40, (-34), 7, (-30), (-10), 44, 20], [14, (-19), (-73), (-4), 36, (-12), (-6), 40, (-11), (-1), 12, 17, 37, 75, (-15), (-11), (-36), (-13), 41, (-29), 59, (-47), (-66), 8], [5, 42, (-26), 13, (-42), 7, (-29), (-27), (-27), (-30), 34, (-12), 29, (-1), (-14), 34, (-4), 15, (-54), 15, 21, (-15), (-16), (-24)], [20, 5, 1, (-18), 2, (-12), 15, (-13), 7, (-18), (-27), 4, (-2), (-2), (-14), 27, 7, 14, (-9), 13, 5, 13, 3, 7], [(-6), 3, 16, (-31), (-6), (-11), 9, (-6), 7, (-7), 3, 16, 12, (-16), 7, (-1), 4, 10, (-14), 3, (-15), (-4), 5, 9], [2, 7, 8, 0, 10, (-2), (-15), 7, (-8), (-14), 9, 20, 3, (-12), (-3), 9, (-3), 13, (-8), 7, (-8), 4, 5, 1], [(-8), (-1), 9, 4, 8, (-26), 3, (-8), (-3), (-17), (-12), 4, (-5), (-19), (-7), 27, 23, 13, (-11), 17, (-6), 26, 6, 21], [(-14), (-10), (-36), (-1), (-15), 8, 4, 31, (-13), 47, (-15), (-21), (-22), 25, 18, (-31), (-7), (-34), 6, (-17), 23, (-9), (-28), (-6)]],
  mlpOutBias := [2, 15, 7, (-4), (-2), 0, (-5), 1]
}
def block3 : Block := {
  attentionWeight := [[(-3), (-11), (-2), 104, 49, (-3), (-70), 14], [4, (-3), 12, (-127), (-48), 48, 14, (-35)], [12, 4, 16, 55, 1, 64, 51, 4], [9, (-16), (-15), 48, 64, (-96), 21, (-7)], [(-1), (-22), (-29), 113, (-13), 36, 17, 28], [15, 3, 11, 28, 23, (-116), (-53), (-11)], [(-4), 37, (-20), 64, 159, 49, (-54), 10], [(-15), 1, 13, (-101), (-78), (-64), 98, (-15)]],
  attentionBias := [0, 9, 0, (-2), 7, 7, (-7), (-2)],
  mlpInWeight := [[49, (-23), 22, (-3), 44, (-117), 124, (-71)], [(-53), 32, (-15), 20, 1, 24, (-72), 92], [37, (-14), 0, 81, 12, 91, 56, (-31)], [61, (-31), 86, 6, 33, (-52), 0, (-68)], [(-76), 50, 31, 17, (-89), 48, (-15), 62], [(-34), 31, (-19), (-76), (-42), (-51), (-19), (-2)], [31, 9, 27, (-44), 12, 17, 5, (-10)], [56, (-5), (-3), (-6), 3, (-32), 83, (-92)], [(-2), (-6), 61, (-6), 52, 21, (-62), 63], [41, (-22), (-12), 69, (-11), 82, 53, (-40)], [(-36), 20, (-25), (-21), (-10), (-87), (-46), 75], [32, (-60), 123, 21, 73, (-79), (-40), (-6)], [5, (-27), (-8), (-15), (-14), (-15), 38, 7], [(-2), (-13), 8, 10, (-3), (-3), 18, 7], [28, (-3), (-7), (-25), 10, 17, 0, (-5)], [(-10), (-26), (-4), (-31), 69, (-112), (-60), 36], [(-71), 12, 13, 42, 13, (-101), (-70), 121], [(-12), (-69), 80, (-25), 64, (-75), (-20), 20], [(-64), 32, 63, 46, (-87), (-94), 76, 23], [(-33), 33, 25, (-45), (-8), (-119), (-52), 41], [41, (-15), (-6), (-22), (-10), (-30), 102, (-62)], [51, (-32), (-7), (-4), 37, 12, 48, (-57)], [84, (-34), 2, 40, 10, 61, 136, (-95)], [(-47), 27, 36, (-29), (-17), (-104), (-31), 39]],
  mlpInBias := [(-3), 2, (-1), (-1), (-6), (-33), 39, (-18), 0, (-7), 11, 17, 1, (-7), 34, (-23), (-33), (-40), (-39), 2, (-7), (-36), (-11), 12],
  mlpOutWeight := [[123, (-59), 97, (-3), 20, 124, 9, (-44), (-48), 75, (-65), 42, 0, (-1), 13, (-68), 88, (-39), 34, (-18), (-6), (-19), (-168), (-49)], [(-1), (-60), (-44), (-21), 27, (-6), 23, (-52), (-49), (-58), (-7), 82, 6, 8, 18, (-92), (-112), (-59), 60, (-51), (-29), (-92), 24, (-41)], [(-4), 4, 60, (-16), (-66), 31, (-38), 16, 7, 70, 37, (-9), (-18), 2, (-27), 41, 48, (-2), 2, 72, 3, 55, 13, 55], [(-1), 79, (-54), 58, 31, (-77), (-10), 50, 41, (-61), (-20), (-77), 4, (-2), (-10), 49, 13, 57, (-68), (-22), 42, 20, 38, 14], [(-75), (-76), (-7), (-89), (-28), 18, 27, (-71), (-41), (-14), 51, 107, (-6), (-5), 19, (-55), (-126), (-78), 116, 21, (-61), (-46), 91, 4], [69, 67, (-59), 115, 84, (-58), (-11), 61, 30, (-80), (-64), (-77), 30, 1, 1, (-6), 50, 68, (-116), (-61), 47, 10, (-38), (-50)], [(-15), 47, 49, 13, (-51), 3, (-22), 20, 38, 67, 30, (-40), (-32), (-12), (-28), 88, 106, 39, (-31), 59, 7, 82, (-26), 59], [(-24), 62, (-28), 31, (-16), (-51), (-18), 56, 31, (-13), 13, (-69), (-3), (-3), (-15), 64, 21, 36, (-53), 14, 30, 37, 54, 42]],
  mlpOutBias := [2, 33, (-22), (-6), 21, 6, (-32), (-15)]
}
def model : Model := {
  scale := 64, depth := 3,
  b1 := block1, b2 := block2, b3 := block3,
  headWeight := [[(-61), 24, 64, (-46), 126, (-121), 6, 3], [66, (-94), 73, 8, (-121), 33, 82, 28], [(-117), 4, (-58), 87, (-48), 95, (-25), 66], [98, 77, (-84), (-53), 30, 27, (-96), (-70)]],
  headBias := [(-1), (-14), 0, 12],
  tied := false
}
def mInt : List Vec := [[11, (-8)], [(-2), 9], [36, 29], [(-41), 10], [15, (-8)], [(-7), 1], [1, (-1)], [(-22), (-19)], [9, (-9)], [1, 10], [33, 27], [(-41), 9], [16, (-7)], [(-7), 2], [0, 0], [(-20), (-20)], [4, (-2)], [1, 16], [25, (-3)], [(-4), 4], [9, 0], [0, 6], [20, 5], [12, 2]]
def sham0Int : List Vec := [[(-20), (-20)], [1, 16], [(-4), 4], [4, (-2)], [(-41), 9], [25, (-3)], [(-22), (-19)], [0, 6], [20, 5], [(-41), 10], [(-7), 2], [33, 27], [(-7), 1], [15, (-8)], [(-2), 9], [9, 0], [12, 2], [0, 0], [36, 29], [1, 10], [9, (-9)], [11, (-8)], [1, (-1)], [16, (-7)]]
theorem model_well_formed : wellFormed model = true := by decide
theorem v1_0 : visit1State model 0 false Op.ID = [[56, (-128), 16, (-22), (-7), (-16), (-9), (-35)], [98, (-29), 25, (-25), (-7), (-13), (-10), (-32)], [(-75), (-145), 15, 23, (-19), 45, (-25), (-22)], [59, (-6), (-5), (-23), (-6), (-13), (-5), 26]] := rfl
theorem v1_1 : visit1State model 1 true Op.ID = [[(-17), (-74), 30, (-16), (-8), (-17), 0, (-46)], [40, (-36), 23, (-20), (-9), (-16), 1, (-39)], [(-69), (-129), 22, 26, (-24), 44, (-15), (-31)], [3, 53, (-4), (-18), (-10), (-15), 5, 19]] := rfl
theorem v1_2 : visit1State model 2 false Op.ID = [[(-17), 35, 26, (-24), (-4), (-27), 5, (-53)], [6, (-23), 43, (-24), (-10), (-29), (-2), (-52)], [(-18), (-105), 27, 21, (-22), 32, (-12), (-38)], [(-55), (-1), 1, (-24), (-7), (-27), 7, 6]] := rfl
theorem v1_3 : visit1State model 3 true Op.ID = [[38, (-49), 11, (-30), (-4), (-26), (-7), (-46)], [17, (-78), 28, (-29), (-2), (-27), (-9), (-44)], [(-29), (-109), 29, 19, (-16), 33, (-22), (-29)], [(-2), (-56), 1, (-29), (-3), (-25), (-3), 15]] := rfl
theorem v2_0 : visit2State model 0 false Op.ID Op.ID = [[31, (-53), (-1), (-26), 4, 3, (-14), (-50)], [47, (-12), (-23), (-27), 3, 1, (-3), (-39)], [(-8), (-4), (-108), 33, 0, 37, (-41), 28], [25, 20, (-18), (-35), 5, (-4), (-21), 13]] := by
  unfold visit2State
  rw [v1_0]
  rfl
theorem v2_1 : visit2State model 0 false Op.ID Op.INC = [[13, (-77), (-18), (-31), (-3), 7, (-37), (-13)], [39, (-24), (-28), (-25), (-3), 8, (-20), (-12)], [8, 101, (-57), 32, (-8), 8, 2, 6], [30, (-8), (-34), (-23), 5, 2, (-23), 33]] := by
  unfold visit2State
  rw [v1_0]
  rfl
theorem v2_2 : visit2State model 3 true Op.ID Op.DEC = [[29, (-22), 10, (-11), 0, 5, (-8), (-41)], [17, (-47), 33, (-8), 4, 8, (-9), (-45)], [(-46), (-14), (-15), 35, (-31), 19, (-87), 63], [19, (-18), 32, (-11), 1, 7, (-8), (-6)]] := by
  unfold visit2State
  rw [v1_3]
  rfl
theorem v2_3 : visit2State model 1 true Op.ID Op.ADD2 = [[(-20), (-64), 31, (-9), (-4), 13, (-29), (-20)], [21, (-35), 9, (-11), (-7), 12, (-22), (-7)], [(-33), 74, 27, (-6), (-26), (-10), (-59), 38], [7, 27, 6, (-3), (-11), 10, (-20), 29]] := by
  unfold visit2State
  rw [v1_1]
  rfl
theorem clean_0 : resumeV2Logits model (visit2State model 0 false Op.ID Op.ID) Op.ID = [666, (-114), (-808), 81] := by
  rw [v2_0, resumeV2Logits_query_eq]
  rfl
theorem clean_1 : resumeV2Logits model (visit2State model 0 false Op.ID Op.ID) Op.INC = [147, 588, 311, (-1098)] := by
  rw [v2_0, resumeV2Logits_query_eq]
  rfl
theorem clean_2 : resumeV2Logits model (visit2State model 0 false Op.ID Op.ID) Op.DEC = [89, (-510), (-23), 480] := by
  rw [v2_0, resumeV2Logits_query_eq]
  rfl
theorem clean_3 : resumeV2Logits model (visit2State model 0 false Op.ID Op.ID) Op.ADD2 = [(-556), 57, 460, 156] := by
  rw [v2_0, resumeV2Logits_query_eq]
  rfl
theorem clean_4 : resumeV2Logits model (visit2State model 0 false Op.ID Op.ID) Op.RST0 = [1317, 386, (-1107), (-946)] := by
  rw [v2_0, resumeV2Logits_query_eq]
  rfl
theorem clean_5 : resumeV2Logits model (visit2State model 0 false Op.ID Op.INC) Op.ID = [(-581), 491, 118, 5] := by
  rw [v2_1, resumeV2Logits_query_eq]
  rfl
theorem clean_6 : resumeV2Logits model (visit2State model 0 false Op.ID Op.INC) Op.INC = [124, 111, 429, (-658)] := by
  rw [v2_1, resumeV2Logits_query_eq]
  rfl
theorem clean_7 : resumeV2Logits model (visit2State model 0 false Op.ID Op.INC) Op.DEC = [301, (-61), 88, (-356)] := by
  rw [v2_1, resumeV2Logits_query_eq]
  rfl
theorem clean_8 : resumeV2Logits model (visit2State model 0 false Op.ID Op.INC) Op.ADD2 = [(-164), 180, (-366), 289] := by
  rw [v2_1, resumeV2Logits_query_eq]
  rfl
theorem clean_9 : resumeV2Logits model (visit2State model 0 false Op.ID Op.INC) Op.RST0 = [1257, 164, (-963), (-771)] := by
  rw [v2_1, resumeV2Logits_query_eq]
  rfl
theorem clean_10 : resumeV2Logits model (visit2State model 3 true Op.ID Op.DEC) Op.ID = [(-988), 190, 644, 375] := by
  rw [v2_2, resumeV2Logits_query_eq]
  rfl
theorem clean_11 : resumeV2Logits model (visit2State model 3 true Op.ID Op.DEC) Op.INC = [91, (-525), (-133), 589] := by
  rw [v2_2, resumeV2Logits_query_eq]
  rfl
theorem clean_12 : resumeV2Logits model (visit2State model 3 true Op.ID Op.DEC) Op.DEC = [31, 476, 184, (-693)] := by
  rw [v2_2, resumeV2Logits_query_eq]
  rfl
theorem clean_13 : resumeV2Logits model (visit2State model 3 true Op.ID Op.DEC) Op.ADD2 = [610, (-10), (-937), 138] := by
  rw [v2_2, resumeV2Logits_query_eq]
  rfl
theorem clean_14 : resumeV2Logits model (visit2State model 3 true Op.ID Op.DEC) Op.RST0 = [738, (-189), (-823), 102] := by
  rw [v2_2, resumeV2Logits_query_eq]
  rfl
theorem clean_15 : resumeV2Logits model (visit2State model 1 true Op.ID Op.ADD2) Op.ID = [(-491), 87, (-24), 496] := by
  rw [v2_3, resumeV2Logits_query_eq]
  rfl
theorem clean_16 : resumeV2Logits model (visit2State model 1 true Op.ID Op.ADD2) Op.INC = [374, (-206), 38, (-236)] := by
  rw [v2_3, resumeV2Logits_query_eq]
  rfl
theorem clean_17 : resumeV2Logits model (visit2State model 1 true Op.ID Op.ADD2) Op.DEC = [61, 94, 300, (-423)] := by
  rw [v2_3, resumeV2Logits_query_eq]
  rfl
theorem clean_18 : resumeV2Logits model (visit2State model 1 true Op.ID Op.ADD2) Op.ADD2 = [(-63), 297, (-399), 81] := by
  rw [v2_3, resumeV2Logits_query_eq]
  rfl
theorem clean_19 : resumeV2Logits model (visit2State model 1 true Op.ID Op.ADD2) Op.RST0 = [1151, 124, (-896), (-652)] := by
  rw [v2_3, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_0 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [[35, (-54), (-4), (-26), 3, 3, (-17), (-45)], [51, (-14), (-27), (-27), 2, 2, (-5), (-35)], [(-5), (-4), (-111), 33, (-3), 37, (-43), 32], [1, 45, (-1), (-12), 4, (-3), (-4), (-12)]] := by
  rw [v1_0, v1_1]
  rfl
theorem v1p_0 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID = [(-390), 431, (-146), 99] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_0, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_1 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [[18, (-78), (-20), (-31), (-3), 8, (-40), (-9)], [44, (-27), (-32), (-24), (-3), 9, (-22), (-9)], [9, 103, (-58), 32, (-10), 8, (-1), 11], [14, 8, 5, (-1), 4, 5, (-10), 2]] := by
  rw [v1_0, v1_1]
  rfl
theorem v1p_1 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC = [108, (-594), (-230), 722] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_1, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_2 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [[34, (-54), (-2), (-27), 3, 3, (-17), (-44)], [49, (-14), (-26), (-28), 2, 1, (-5), (-34)], [(-3), (-7), (-109), 33, 0, 37, (-43), 32], [(-8), 28, 12, 1, 11, 2, 8, (-40)]] := by
  rw [v1_0, v1_2]
  rfl
theorem v1p_2 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID = [(-1148), 507, 1032, (-138)] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_2, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_3 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [[16, (-80), (-19), (-31), (-3), 8, (-39), (-8)], [44, (-28), (-30), (-25), (-3), 9, (-20), (-9)], [9, 102, (-56), 31, (-8), 8, (-1), 11], [(-22), 6, 28, (-5), 4, 10, (-22), 0]] := by
  rw [v1_0, v1_2]
  rfl
theorem v1p_3 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC = [314, (-313), 27, (-42)] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_3, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_4 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [[31, (-52), 0, (-27), 3, 2, (-15), (-48)], [44, (-11), (-22), (-28), 1, 1, (-4), (-37)], [(-8), (-3), (-109), 34, 1, 36, (-42), 30], [10, (-9), 12, (-23), 12, 0, (-14), (-15)]] := by
  rw [v1_0, v1_3]
  rfl
theorem v1p_4 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID = [(-467), 112, (-63), 472] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_4, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_5 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [[11, (-77), (-17), (-32), (-4), 7, (-38), (-11)], [38, (-25), (-27), (-25), (-4), 8, (-19), (-12)], [5, 102, (-56), 31, (-8), 8, 0, 8], [(-10), (-23), (-1), (-26), 4, 3, (-37), 27]] := by
  rw [v1_0, v1_3]
  rfl
theorem v1p_5 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC = [293, 716, 388, (-1485)] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_5, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_6 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [[(-10), (-40), 23, (-18), 5, 3, (-7), (-72)], [27, (-12), (-5), (-19), 3, 1, (-3), (-53)], [(-5), (-15), (-105), 30, 3, 39, (-48), 39], [31, 18, (-19), (-38), 4, (-4), (-23), 18]] := by
  rw [v1_1, v1_0]
  rfl
theorem v1p_6 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID = [846, (-191), (-905), 48] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_6, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_7 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [[(-33), (-56), 11, (-23), (-4), 7, (-29), (-31)], [8, (-27), (-14), (-23), (-3), 6, (-23), (-17)], [3, 93, (-62), 27, (-3), 10, (-7), 22], [36, (-11), (-37), (-25), 5, 2, (-24), 36]] := by
  rw [v1_1, v1_0]
  rfl
theorem v1p_7 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC = [137, 196, 483, (-812)] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_7, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_8 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [[(-7), (-41), 21, (-19), 4, 3, (-9), (-67)], [30, (-14), (-6), (-20), 3, 2, (-4), (-49)], [0, (-21), (-105), 31, 4, 40, (-50), 41], [(-3), 29, 10, 0, 10, 3, 7, (-36)]] := by
  rw [v1_1, v1_2]
  rfl
theorem v1p_8 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID = [(-1119), 482, 976, (-91)] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_8, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_9 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [[(-32), (-57), 9, (-24), (-4), 7, (-31), (-26)], [11, (-28), (-15), (-24), (-4), 6, (-25), (-13)], [4, 93, (-62), 26, (-3), 10, (-10), 27], [(-17), 7, 24, (-7), 2, 10, (-24), 4]] := by
  rw [v1_1, v1_2]
  rfl
theorem v1p_9 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC = [357, (-184), 137, (-329)] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_9, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_10 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [[(-11), (-38), 23, (-18), 4, 3, (-7), (-70)], [26, (-12), (-5), (-19), 3, 1, (-2), (-52)], [(-3), (-17), (-106), 31, 5, 40, (-48), 38], [17, (-9), 9, (-24), 10, 1, (-14), (-11)]] := by
  rw [v1_1, v1_3]
  rfl
theorem v1p_10 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID = [(-397), 109, (-202), 519] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_10, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_11 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [[(-34), (-56), 11, (-24), (-3), 7, (-28), (-30)], [7, (-26), (-13), (-24), (-3), 6, (-22), (-16)], [2, 93, (-61), 26, (-2), 10, (-7), 24], [(-3), (-25), (-3), (-27), 4, 4, (-36), 31]] := by
  rw [v1_1, v1_3]
  rfl
theorem v1p_11 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC = [270, 936, 406, (-1718)] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_11, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_12 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [[(-4), 23, 11, (-4), 0, 2, 8, (-74)], [12, (-15), 13, (-11), 1, 4, (-5), (-63)], [12, (-29), (-128), 35, (-1), 48, (-57), 49], [38, 12, (-22), (-38), 2, (-3), (-24), 20]] := by
  rw [v1_2, v1_0]
  rfl
theorem v1p_12 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID = [564, (-37), (-701), 21] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_12, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_13 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [[(-15), 9, 13, (-6), (-6), 8, (-10), (-43)], [(-10), (-29), 5, (-16), (-6), 8, (-26), (-26)], [13, 87, (-88), 34, (-8), 16, (-15), 36], [42, (-17), (-40), (-25), 2, 2, (-26), 37]] := by
  rw [v1_2, v1_0]
  rfl
theorem v1p_13 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC = [146, 40, 321, (-508)] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_13, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_14 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [[(-2), 22, 7, (-6), 0, 2, 5, (-68)], [14, (-18), 11, (-11), 1, 3, (-8), (-58)], [16, (-34), (-129), 36, (-2), 47, (-59), 52], [12, 38, (-5), (-16), 1, (-2), (-8), (-4)]] := by
  rw [v1_2, v1_1]
  rfl
theorem v1p_14 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID = [(-495), 438, (-53), 136] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_14, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_15 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [[(-12), 5, 10, (-7), (-6), 8, (-13), (-38)], [(-7), (-32), 2, (-17), (-6), 8, (-29), (-21)], [14, 88, (-87), 33, (-9), 16, (-18), 40], [24, 0, (-4), (-3), 2, 5, (-14), 10]] := by
  rw [v1_2, v1_1]
  rfl
theorem v1p_15 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC = [107, (-585), (-168), 662] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_15, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_16 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [[(-7), 23, 12, (-5), (-1), 2, 8, (-71)], [8, (-14), 14, (-12), 0, 3, (-7), (-60)], [12, (-32), (-127), 36, 1, 47, (-58), 51], [21, (-14), 9, (-27), 9, 1, (-19), (-6)]] := by
  rw [v1_2, v1_3]
  rfl
theorem v1p_16 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID = [(-507), 112, (-31), 495] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_16, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_17 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [[(-16), 9, 16, (-6), (-7), 8, (-9), (-41)], [(-11), (-27), 6, (-18), (-7), 7, (-26), (-24)], [12, 87, (-88), 33, (-6), 16, (-15), 37], [2, (-28), (-5), (-29), 2, 3, (-40), 34]] := by
  rw [v1_2, v1_3]
  rfl
theorem v1p_17 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC = [298, 959, 395, (-1767)] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_17, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_18 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [[20, (-20), (-13), (-22), 0, 1, (-8), (-51)], [9, (-42), 11, (-22), 3, 3, (-11), (-56)], [7, (-16), (-129), 40, (-3), 44, (-49), 38], [30, 18, (-13), (-36), 3, (-3), (-23), 16]] := by
  rw [v1_3, v1_0]
  rfl
theorem v1p_18 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID = [870, (-181), (-901), 5] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_18, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_19 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [[2, (-33), (-21), (-26), (-6), 5, (-28), (-17)], [(-12), (-57), 0, (-25), (-4), 7, (-31), (-19)], [17, 94, (-78), 39, (-11), 15, (-5), 19], [35, (-11), (-30), (-24), 5, 2, (-24), 35]] := by
  rw [v1_3, v1_0]
  rfl
theorem v1p_19 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC = [115, 183, 475, (-765)] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_19, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_20 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [[24, (-22), (-16), (-22), 1, 1, (-10), (-48)], [13, (-44), 9, (-22), 4, 3, (-12), (-53)], [11, (-20), (-130), 40, (-4), 44, (-50), 40], [6, 44, 3, (-11), 3, (-2), (-4), (-11)]] := by
  rw [v1_3, v1_1]
  rfl
theorem v1p_20 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID = [(-572), 441, 114, 72] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_20, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_21 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [[7, (-36), (-23), (-25), (-6), 6, (-30), (-14)], [(-9), (-59), (-2), (-25), (-4), 7, (-34), (-15)], [18, 94, (-78), 39, (-13), 14, (-8), 23], [19, 5, 11, 0, 3, 6, (-11), 5]] := by
  rw [v1_3, v1_1]
  rfl
theorem v1p_21 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC = [77, (-578), (-184), 705] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_21, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_22 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [[21, (-22), (-15), (-24), (-1), 1, (-10), (-46)], [10, (-45), 9, (-23), 3, 3, (-13), (-50)], [11, (-20), (-128), 40, (-2), 44, (-51), 42], [(-5), 26, 17, 0, 10, 2, 4, (-36)]] := by
  rw [v1_3, v1_2]
  rfl
theorem v1p_22 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID = [(-1029), 377, 882, 3] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_22, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_23 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [[6, (-35), (-23), (-26), (-6), 6, (-30), (-13)], [(-9), (-59), (-1), (-26), (-4), 7, (-33), (-15)], [17, 95, (-77), 38, (-11), 14, (-8), 25], [(-19), 3, 31, (-6), 2, 8, (-25), 5]] := by
  rw [v1_3, v1_2]
  rfl
theorem v1p_23 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC = [389, (-214), 71, (-273)] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_23, resumeV2Logits_query_eq]
  rfl
theorem sham_dose_0 : let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); l2Sq (transportDelta model.scale sham0Int d.1 d.2) = l2Sq (transportDelta model.scale mInt d.1 d.2) := by
  rw [v1_0, v1_1]
  rfl
theorem raw_st_0 : addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2) = [[31, (-53), (-1), (-26), 4, 3, (-14), (-50)], [47, (-12), (-23), (-27), 3, 1, (-3), (-39)], [(-8), (-4), (-108), 33, 0, 37, (-41), 28], [(-31), 79, (-18), (-35), 5, (-4), (-21), 13]] := by
  rw [v2_0, v1_0, v1_1]
  rfl
theorem trans_st_0 : addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2) = [[14, (-43), (-6), 19, (-17), 10, (-16), (-49)], [30, (-4), (-27), 17, (-18), 8, (-3), (-40)], [(-8), (-4), (-108), 33, 0, 37, (-41), 28], [19, 33, (-43), (-28), (-3), 1, (-34), 4]] := by
  rw [v2_0, v1_0, v1_1]
  rfl
theorem sham_st_0 : addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2) = [[30, (-40), 6, (-32), 48, (-22), (-13), (-45)], [34, 33, (-16), (-31), 10, (-20), 7, (-47)], [(-8), (-4), (-108), 33, 0, 37, (-41), 28], [16, 20, (-23), (-27), (-12), (-21), (-23), (-8)]] := by
  rw [v2_0, v1_0, v1_1]
  rfl
theorem raw_0 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [1266, 67, (-1104), (-546)] := by
  rw [raw_st_0, resumeV2Logits_query_eq]
  rfl
theorem trans_0 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID = [(-1117), 618, 690, (-14)] := by
  rw [trans_st_0, resumeV2Logits_query_eq]
  rfl
theorem sham_0 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID = [(-115), (-223), (-140), 488] := by
  rw [sham_st_0, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_0 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 0 false Op.ID Op.INC)) Op.ID = [(-581), 491, 118, 5] := by
  have h := clean_5
  rw [v2_0, v2_1, upstream_bundle_matches_donor]
  rw [v2_1] at h
  exact h
theorem raw_1 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [(-223), 1710, 304, (-1925)] := by
  rw [raw_st_0, resumeV2Logits_query_eq]
  rfl
theorem trans_1 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC = [63, (-308), 110, 154] := by
  rw [trans_st_0, resumeV2Logits_query_eq]
  rfl
theorem sham_1 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC = [(-633), 32, 903, (-121)] := by
  rw [sham_st_0, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_1 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 0 false Op.ID Op.INC)) Op.INC = [124, 111, 429, (-658)] := by
  have h := clean_6
  rw [v2_0, v2_1, upstream_bundle_matches_donor]
  rw [v2_1] at h
  exact h
theorem raw_2 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.DEC = [(-210), (-410), (-167), 824] := by
  rw [raw_st_0, resumeV2Logits_query_eq]
  rfl
theorem trans_2 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC = [(-30), 381, 496, (-817)] := by
  rw [trans_st_0, resumeV2Logits_query_eq]
  rfl
theorem sham_2 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC = [433, 37, (-468), (-133)] := by
  rw [sham_st_0, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_2 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 0 false Op.ID Op.INC)) Op.DEC = [301, (-61), 88, (-356)] := by
  have h := clean_7
  rw [v2_0, v2_1, upstream_bundle_matches_donor]
  rw [v2_1] at h
  exact h
theorem raw_3 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2 = [(-982), 79, 1204, (-39)] := by
  rw [raw_st_0, resumeV2Logits_query_eq]
  rfl
theorem trans_3 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2 = [345, (-103), (-731), 345] := by
  rw [trans_st_0, resumeV2Logits_query_eq]
  rfl
theorem sham_3 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2 = [(-761), 854, (-198), 61] := by
  rw [sham_st_0, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_3 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 0 false Op.ID Op.INC)) Op.ADD2 = [(-164), 180, (-366), 289] := by
  have h := clean_8
  rw [v2_0, v2_1, upstream_bundle_matches_donor]
  rw [v2_1] at h
  exact h
theorem raw_4 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.RST0 = [1337, 1225, (-1460), (-1606)] := by
  rw [raw_st_0, resumeV2Logits_query_eq]
  rfl
theorem trans_4 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0 = [1042, (-147), (-1065), (-94)] := by
  rw [trans_st_0, resumeV2Logits_query_eq]
  rfl
theorem sham_4 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0 = [353, 95, (-392), (-171)] := by
  rw [sham_st_0, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_4 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 0 false Op.ID Op.INC)) Op.RST0 = [1257, 164, (-963), (-771)] := by
  have h := clean_9
  rw [v2_0, v2_1, upstream_bundle_matches_donor]
  rw [v2_1] at h
  exact h
theorem sham_dose_1 : let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); l2Sq (transportDelta model.scale sham0Int d.1 d.2) = l2Sq (transportDelta model.scale mInt d.1 d.2) := by
  rw [v1_0, v1_2]
  rfl
theorem raw_st_1 : addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2) = [[31, (-53), (-1), (-26), 4, 3, (-14), (-50)], [47, (-12), (-23), (-27), 3, 1, (-3), (-39)], [(-8), (-4), (-108), 33, 0, 37, (-41), 28], [(-89), 25, (-18), (-35), 5, (-4), (-21), 13]] := by
  rw [v2_0, v1_0, v1_2]
  rfl
theorem trans_st_1 : addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2) = [[10, (-49), (-63), 47, (-24), 15, (-16), (-13)], [30, (-13), (-80), 46, (-27), 13, (-3), (-5)], [(-8), (-4), (-108), 33, 0, 37, (-41), 28], [17, 19, (-63), (-28), (-12), (-4), (-57), (-9)]] := by
  rw [v2_0, v1_0, v1_2]
  rfl
theorem sham_st_1 : addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2) = [[65, (-54), 6, (-34), 77, (-42), 23, (-50)], [11, 61, (-11), (-84), 15, (-27), 1, (-56)], [(-8), (-4), (-108), 33, 0, 37, (-41), 28], [3, 20, (-80), (-36), (-12), (-25), (-23), (-17)]] := by
  rw [v2_0, v1_0, v1_2]
  rfl
theorem raw_5 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [1088, 1118, (-860), (-1740)] := by
  rw [raw_st_1, resumeV2Logits_query_eq]
  rfl
theorem trans_5 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID = [(-2050), 1748, 1926, (-1279)] := by
  rw [trans_st_1, resumeV2Logits_query_eq]
  rfl
theorem sham_5 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID = [(-103), (-3), (-6), 94] := by
  rw [sham_st_1, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_5 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 3 true Op.ID Op.DEC)) Op.ID = [(-988), 190, 644, 375] := by
  have h := clean_10
  rw [v2_0, v2_2, upstream_bundle_matches_donor]
  rw [v2_2] at h
  exact h
theorem raw_6 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [(-567), 3013, 640, (-3295)] := by
  rw [raw_st_1, resumeV2Logits_query_eq]
  rfl
theorem trans_6 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC = [(-531), 497, 504, (-420)] := by
  rw [trans_st_1, resumeV2Logits_query_eq]
  rfl
theorem sham_6 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC = [(-1428), 1307, 1299, (-1014)] := by
  rw [sham_st_1, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_6 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 3 true Op.ID Op.DEC)) Op.INC = [91, (-525), (-133), 589] := by
  have h := clean_11
  rw [v2_0, v2_2, upstream_bundle_matches_donor]
  rw [v2_2] at h
  exact h
theorem raw_7 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.DEC = [(-131), (-105), 106, 158] := by
  rw [raw_st_1, resumeV2Logits_query_eq]
  rfl
theorem trans_7 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC = [(-1020), 1946, 1206, (-2026)] := by
  rw [trans_st_1, resumeV2Logits_query_eq]
  rfl
theorem sham_7 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC = [(-709), 394, (-76), 385] := by
  rw [sham_st_1, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_7 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 3 true Op.ID Op.DEC)) Op.DEC = [31, 476, 184, (-693)] := by
  have h := clean_12
  rw [v2_0, v2_2, upstream_bundle_matches_donor]
  rw [v2_2] at h
  exact h
theorem raw_8 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2 = [(-1348), 1126, 1454, (-1015)] := by
  rw [raw_st_1, resumeV2Logits_query_eq]
  rfl
theorem trans_8 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2 = [484, 654, (-271), (-1051)] := by
  rw [trans_st_1, resumeV2Logits_query_eq]
  rfl
theorem sham_8 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2 = [(-1492), 779, 1258, (-324)] := by
  rw [sham_st_1, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_8 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 3 true Op.ID Op.DEC)) Op.ADD2 = [610, (-10), (-937), 138] := by
  have h := clean_13
  rw [v2_0, v2_2, upstream_bundle_matches_donor]
  rw [v2_2] at h
  exact h
theorem raw_9 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.RST0 = [1067, 2471, (-1213), (-2918)] := by
  rw [raw_st_1, resumeV2Logits_query_eq]
  rfl
theorem trans_9 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0 = [(-1385), 1325, 656, (-485)] := by
  rw [trans_st_1, resumeV2Logits_query_eq]
  rfl
theorem sham_9 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0 = [(-86), 1068, (-217), (-935)] := by
  rw [sham_st_1, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_9 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 3 true Op.ID Op.DEC)) Op.RST0 = [738, (-189), (-823), 102] := by
  have h := clean_14
  rw [v2_0, v2_2, upstream_bundle_matches_donor]
  rw [v2_2] at h
  exact h
theorem sham_dose_2 : let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); l2Sq (transportDelta model.scale sham0Int d.1 d.2) = l2Sq (transportDelta model.scale mInt d.1 d.2) := by
  rw [v1_0, v1_3]
  rfl
theorem raw_st_2 : addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2) = [[31, (-53), (-1), (-26), 4, 3, (-14), (-50)], [47, (-12), (-23), (-27), 3, 1, (-3), (-39)], [(-8), (-4), (-108), 33, 0, 37, (-41), 28], [(-36), (-30), (-18), (-35), 5, (-4), (-21), 13]] := by
  rw [v2_0, v1_0, v1_3]
  rfl
theorem trans_st_2 : addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2) = [[26, (-59), (-58), 5, (-5), 8, (-15), (-15)], [45, (-21), (-76), 5, (-7), 6, (-3), (-5)], [(-8), (-4), (-108), 33, 0, 37, (-41), 28], [22, 6, (-40), (-35), (-4), (-9), (-44), 0]] := by
  rw [v2_0, v1_0, v1_3]
  rfl
theorem sham_st_2 : addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2) = [[65, (-67), (-1), (-29), 36, (-19), 21, (-55)], [24, 19, (-18), (-80), 8, (-8), (-9), (-48)], [(-8), (-4), (-108), 33, 0, 37, (-41), 28], [12, 20, (-75), (-44), 3, (-9), (-22), 3]] := by
  rw [v2_0, v1_0, v1_3]
  rfl
theorem raw_10 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [1141, 231, (-704), (-945)] := by
  rw [raw_st_2, resumeV2Logits_query_eq]
  rfl
theorem trans_10 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID = [(-1431), 1035, 1027, (-420)] := by
  rw [trans_st_2, resumeV2Logits_query_eq]
  rfl
theorem sham_10 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID = [878, 148, (-744), (-519)] := by
  rw [sham_st_2, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_10 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 1 true Op.ID Op.ADD2)) Op.ID = [(-491), 87, (-24), 496] := by
  have h := clean_15
  rw [v2_0, v2_3, upstream_bundle_matches_donor]
  rw [v2_3] at h
  exact h
theorem raw_11 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [(-342), 2097, 763, (-2633)] := by
  rw [raw_st_2, resumeV2Logits_query_eq]
  rfl
theorem trans_11 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC = [125, (-274), 11, 121] := by
  rw [trans_st_2, resumeV2Logits_query_eq]
  rfl
theorem sham_11 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC = [(-668), 1873, 576, (-1849)] := by
  rw [sham_st_2, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_11 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 1 true Op.ID Op.ADD2)) Op.INC = [374, (-206), 38, (-236)] := by
  have h := clean_16
  rw [v2_0, v2_3, upstream_bundle_matches_donor]
  rw [v2_3] at h
  exact h
theorem raw_12 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.DEC = [(-24), (-408), (-75), 532] := by
  rw [raw_st_2, resumeV2Logits_query_eq]
  rfl
theorem trans_12 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC = [(-395), 820, 732, (-1094)] := by
  rw [trans_st_2, resumeV2Logits_query_eq]
  rfl
theorem sham_12 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC = [(-341), (-168), 97, 464] := by
  rw [sham_st_2, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_12 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 1 true Op.ID Op.ADD2)) Op.DEC = [61, 94, 300, (-423)] := by
  have h := clean_17
  rw [v2_0, v2_3, upstream_bundle_matches_donor]
  rw [v2_3] at h
  exact h
theorem raw_13 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2 = [(-746), 166, 1175, (-376)] := by
  rw [raw_st_2, resumeV2Logits_query_eq]
  rfl
theorem trans_13 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2 = [463, (-33), (-748), 142] := by
  rw [trans_st_2, resumeV2Logits_query_eq]
  rfl
theorem sham_13 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2 = [(-1234), 374, 1484, (-340)] := by
  rw [sham_st_2, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_13 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 1 true Op.ID Op.ADD2)) Op.ADD2 = [(-63), 297, (-399), 81] := by
  have h := clean_18
  rw [v2_0, v2_3, upstream_bundle_matches_donor]
  rw [v2_3] at h
  exact h
theorem raw_14 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.RST0 = [855, 1854, (-705), (-2422)] := by
  rw [raw_st_2, resumeV2Logits_query_eq]
  rfl
theorem trans_14 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0 = [636, 248, (-722), (-381)] := by
  rw [trans_st_2, resumeV2Logits_query_eq]
  rfl
theorem sham_14 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0 = [429, 1810, (-703), (-1893)] := by
  rw [sham_st_2, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_14 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 1 true Op.ID Op.ADD2)) Op.RST0 = [1151, 124, (-896), (-652)] := by
  have h := clean_19
  rw [v2_0, v2_3, upstream_bundle_matches_donor]
  rw [v2_3] at h
  exact h
theorem sham_dose_3 : let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); l2Sq (transportDelta model.scale sham0Int d.1 d.2) = l2Sq (transportDelta model.scale mInt d.1 d.2) := by
  rw [v1_1, v1_0]
  rfl
theorem raw_st_3 : addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2) = [[13, (-77), (-18), (-31), (-3), 7, (-37), (-13)], [39, (-24), (-28), (-25), (-3), 8, (-20), (-12)], [8, 101, (-57), 32, (-8), 8, 2, 6], [86, (-67), (-34), (-23), 5, 2, (-23), 33]] := by
  rw [v2_1, v1_1, v1_0]
  rfl
theorem trans_st_3 : addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2) = [[30, (-88), (-14), (-77), 17, (-1), (-36), (-15)], [55, (-33), (-25), (-70), 17, 0, (-20), (-12)], [8, 101, (-57), 32, (-8), 8, 2, 6], [35, (-22), (-10), (-31), 12, (-4), (-11), 41]] := by
  rw [v2_1, v1_1, v1_0]
  rfl
theorem sham_st_3 : addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2) = [[13, (-91), (-26), (-26), (-48), 31, (-39), (-19)], [51, (-70), (-36), (-22), (-11), 28, (-31), (-5)], [8, 101, (-57), 32, (-8), 8, 2, 6], [38, (-8), (-30), (-32), 21, 19, (-22), 53]] := by
  rw [v2_1, v1_1, v1_0]
  rfl
theorem raw_15 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [(-1102), 747, 1000, (-437)] := by
  rw [raw_st_3, resumeV2Logits_query_eq]
  rfl
theorem trans_15 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID = [1091, 37, (-816), (-563)] := by
  rw [trans_st_3, resumeV2Logits_query_eq]
  rfl
theorem sham_15 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID = [154, 878, (-391), (-820)] := by
  rw [sham_st_3, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_15 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 0 false Op.ID Op.ID)) Op.ID = [666, (-114), (-808), 81] := by
  have h := clean_0
  rw [v2_1, v2_0, upstream_bundle_matches_donor]
  rw [v2_0] at h
  exact h
theorem raw_16 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [5, (-89), (-82), 138] := by
  rw [raw_st_3, resumeV2Logits_query_eq]
  rfl
theorem trans_16 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC = [(-435), 1765, 682, (-2076)] := by
  rw [trans_st_3, resumeV2Logits_query_eq]
  rfl
theorem sham_16 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC = [824, 769, 133, (-1938)] := by
  rw [sham_st_3, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_16 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 0 false Op.ID Op.ID)) Op.INC = [147, 588, 311, (-1098)] := by
  have h := clean_1
  rw [v2_1, v2_0, upstream_bundle_matches_donor]
  rw [v2_0] at h
  exact h
theorem raw_17 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.DEC = [(-152), 1084, 483, (-1429)] := by
  rw [raw_st_3, resumeV2Logits_query_eq]
  rfl
theorem trans_17 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC = [(-62), (-359), (-92), 540] := by
  rw [trans_st_3, resumeV2Logits_query_eq]
  rfl
theorem sham_17 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC = [(-304), (-56), 414, 37] := by
  rw [sham_st_3, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_17 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 0 false Op.ID Op.ID)) Op.DEC = [89, (-510), (-23), 480] := by
  have h := clean_2
  rw [v2_1, v2_0, upstream_bundle_matches_donor]
  rw [v2_0] at h
  exact h
theorem raw_18 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2 = [673, 353, (-989), (-299)] := by
  rw [raw_st_3, resumeV2Logits_query_eq]
  rfl
theorem trans_18 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2 = [(-885), 163, 1261, (-288)] := by
  rw [trans_st_3, resumeV2Logits_query_eq]
  rfl
theorem sham_18 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2 = [(-273), (-30), 579, (-179)] := by
  rw [sham_st_3, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_18 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 0 false Op.ID Op.ID)) Op.ADD2 = [(-556), 57, 460, 156] := by
  have h := clean_3
  rw [v2_1, v2_0, upstream_bundle_matches_donor]
  rw [v2_0] at h
  exact h
theorem raw_19 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.RST0 = [176, 108, (-198), (-157)] := by
  rw [raw_st_3, resumeV2Logits_query_eq]
  rfl
theorem trans_19 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0 = [743, 1572, (-745), (-1935)] := by
  rw [trans_st_3, resumeV2Logits_query_eq]
  rfl
theorem sham_19 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0 = [1866, 901, (-1117), (-2149)] := by
  rw [sham_st_3, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_19 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 0 false Op.ID Op.ID)) Op.RST0 = [1317, 386, (-1107), (-946)] := by
  have h := clean_4
  rw [v2_1, v2_0, upstream_bundle_matches_donor]
  rw [v2_0] at h
  exact h
theorem sham_dose_4 : let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); l2Sq (transportDelta model.scale sham0Int d.1 d.2) = l2Sq (transportDelta model.scale mInt d.1 d.2) := by
  rw [v1_1, v1_2]
  rfl
theorem raw_st_4 : addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2) = [[13, (-77), (-18), (-31), (-3), 7, (-37), (-13)], [39, (-24), (-28), (-25), (-3), 8, (-20), (-12)], [8, 101, (-57), 32, (-8), 8, 2, 6], [(-28), (-62), (-34), (-23), 5, 2, (-23), 33]] := by
  rw [v2_1, v1_1, v1_2]
  rfl
theorem trans_st_4 : addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2) = [[9, (-83), (-76), (-3), (-10), 12, (-38), 22], [38, (-34), (-81), 4, (-12), 12, (-20), 23], [8, 101, (-57), 32, (-8), 8, 2, 6], [28, (-23), (-55), (-23), (-4), (-4), (-46), 20]] := by
  rw [v2_1, v1_1, v1_2]
  rfl
theorem sham_st_4 : addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2) = [[48, (-92), (-18), (-33), 26, (-14), (-2), (-19)], [16, 4, (-24), (-78), 2, 1, (-26), (-21)], [8, 101, (-57), 32, (-8), 8, 2, 6], [17, (-8), (-92), (-33), 4, (-2), (-24), 24]] := by
  rw [v2_1, v1_1, v1_2]
  rfl
theorem raw_20 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [390, 178, (-213), (-483)] := by
  rw [raw_st_4, resumeV2Logits_query_eq]
  rfl
theorem trans_20 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID = [(-1697), 1502, 1605, (-1140)] := by
  rw [trans_st_4, resumeV2Logits_query_eq]
  rfl
theorem sham_20 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID = [732, (-151), (-654), (-114)] := by
  rw [sham_st_4, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_20 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 3 true Op.ID Op.DEC)) Op.ID = [(-988), 190, 644, 375] := by
  have h := clean_10
  rw [v2_1, v2_2, upstream_bundle_matches_donor]
  rw [v2_2] at h
  exact h
theorem raw_21 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [(-182), 1436, 830, (-2153)] := by
  rw [raw_st_4, resumeV2Logits_query_eq]
  rfl
theorem trans_21 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC = [(-219), 264, 246, (-302)] := by
  rw [trans_st_4, resumeV2Logits_query_eq]
  rfl
theorem sham_21 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC = [(-236), 1151, 532, (-1506)] := by
  rw [sham_st_4, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_21 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 3 true Op.ID Op.DEC)) Op.INC = [91, (-525), (-133), 589] := by
  have h := clean_11
  rw [v2_1, v2_2, upstream_bundle_matches_donor]
  rw [v2_2] at h
  exact h
theorem raw_22 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.DEC = [141, (-285), (-62), 190] := by
  rw [raw_st_4, resumeV2Logits_query_eq]
  rfl
theorem trans_22 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC = [(-673), 1608, 907, (-1796)] := by
  rw [trans_st_4, resumeV2Logits_query_eq]
  rfl
theorem sham_22 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC = [(-30), (-255), (-229), 484] := by
  rw [sham_st_4, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_22 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 3 true Op.ID Op.DEC)) Op.DEC = [31, 476, 184, (-693)] := by
  have h := clean_12
  rw [v2_1, v2_2, upstream_bundle_matches_donor]
  rw [v2_2] at h
  exact h
theorem raw_23 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2 = [(-346), 282, 413, (-300)] := by
  rw [raw_st_4, resumeV2Logits_query_eq]
  rfl
theorem trans_23 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2 = [646, 470, (-637), (-721)] := by
  rw [trans_st_4, resumeV2Logits_query_eq]
  rfl
theorem sham_23 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2 = [(-543), 257, 889, (-479)] := by
  rw [sham_st_4, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_23 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 3 true Op.ID Op.DEC)) Op.ADD2 = [610, (-10), (-937), 138] := by
  have h := clean_13
  rw [v2_1, v2_2, upstream_bundle_matches_donor]
  rw [v2_2] at h
  exact h
theorem raw_24 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.RST0 = [1074, 1255, (-592), (-2112)] := by
  rw [raw_st_4, resumeV2Logits_query_eq]
  rfl
theorem trans_24 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0 = [(-662), 1021, 242, (-617)] := by
  rw [trans_st_4, resumeV2Logits_query_eq]
  rfl
theorem sham_24 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0 = [843, 1131, (-732), (-1590)] := by
  rw [sham_st_4, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_24 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 3 true Op.ID Op.DEC)) Op.RST0 = [738, (-189), (-823), 102] := by
  have h := clean_14
  rw [v2_1, v2_2, upstream_bundle_matches_donor]
  rw [v2_2] at h
  exact h
theorem sham_dose_5 : let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); l2Sq (transportDelta model.scale sham0Int d.1 d.2) = l2Sq (transportDelta model.scale mInt d.1 d.2) := by
  rw [v1_1, v1_3]
  rfl
theorem raw_st_5 : addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2) = [[13, (-77), (-18), (-31), (-3), 7, (-37), (-13)], [39, (-24), (-28), (-25), (-3), 8, (-20), (-12)], [8, 101, (-57), 32, (-8), 8, 2, 6], [25, (-117), (-34), (-23), 5, 2, (-23), 33]] := by
  rw [v2_1, v1_1, v1_3]
  rfl
theorem trans_st_5 : addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2) = [[25, (-93), (-71), (-45), 9, 5, (-36), 21], [53, (-42), (-77), (-38), 7, 5, (-20), 23], [8, 101, (-57), 32, (-8), 8, 2, 6], [33, (-36), (-31), (-30), 4, (-9), (-34), 28]] := by
  rw [v2_1, v1_1, v1_3]
  rfl
theorem sham_st_5 : addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2) = [[48, (-105), (-25), (-28), (-16), 10, (-3), (-24)], [28, (-38), (-31), (-74), (-5), 20, (-36), (-13)], [8, 101, (-57), 32, (-8), 8, 2, 6], [25, (-8), (-87), (-41), 19, 14, (-22), 43]] := by
  rw [v2_1, v1_1, v1_3]
  rfl
theorem raw_25 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [(-954), 923, 695, (-577)] := by
  rw [raw_st_5, resumeV2Logits_query_eq]
  rfl
theorem trans_25 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID = [(-957), 880, 548, (-379)] := by
  rw [trans_st_5, resumeV2Logits_query_eq]
  rfl
theorem sham_25 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID = [1471, 409, (-986), (-1283)] := by
  rw [sham_st_5, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_25 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 1 true Op.ID Op.ADD2)) Op.ID = [(-491), 87, (-24), 496] := by
  have h := clean_15
  rw [v2_1, v2_3, upstream_bundle_matches_donor]
  rw [v2_3] at h
  exact h
theorem raw_26 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [72, 238, 417, (-754)] := by
  rw [raw_st_5, resumeV2Logits_query_eq]
  rfl
theorem trans_26 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC = [203, 62, 296, (-588)] := by
  rw [trans_st_5, resumeV2Logits_query_eq]
  rfl
theorem sham_26 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC = [393, 2170, 160, (-3027)] := by
  rw [sham_st_5, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_26 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 1 true Op.ID Op.ADD2)) Op.INC = [374, (-206), 38, (-236)] := by
  have h := clean_16
  rw [v2_1, v2_3, upstream_bundle_matches_donor]
  rw [v2_3] at h
  exact h
theorem raw_27 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.DEC = [278, 465, 44, (-874)] := by
  rw [raw_st_5, resumeV2Logits_query_eq]
  rfl
theorem trans_27 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC = [110, 279, 245, (-654)] := by
  rw [trans_st_5, resumeV2Logits_query_eq]
  rfl
theorem sham_27 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC = [256, (-486), (-400), 577] := by
  rw [sham_st_5, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_27 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 1 true Op.ID Op.ADD2)) Op.DEC = [61, 94, 300, (-423)] := by
  have h := clean_17
  rw [v2_1, v2_3, upstream_bundle_matches_donor]
  rw [v2_3] at h
  exact h
theorem raw_28 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2 = [140, 576, (-640), (-260)] := by
  rw [raw_st_5, resumeV2Logits_query_eq]
  rfl
theorem trans_28 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2 = [49, 159, (-559), 235] := by
  rw [trans_st_5, resumeV2Logits_query_eq]
  rfl
theorem sham_28 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2 = [(-142), 97, 719, (-590)] := by
  rw [sham_st_5, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_28 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 1 true Op.ID Op.ADD2)) Op.ADD2 = [(-63), 297, (-399), 81] := by
  have h := clean_18
  rw [v2_1, v2_3, upstream_bundle_matches_donor]
  rw [v2_3] at h
  exact h
theorem raw_29 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.RST0 = [772, 246, (-286), (-922)] := by
  rw [raw_st_5, resumeV2Logits_query_eq]
  rfl
theorem trans_29 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0 = [1192, 170, (-892), (-778)] := by
  rw [trans_st_5, resumeV2Logits_query_eq]
  rfl
theorem sham_29 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0 = [1605, 2045, (-1238), (-3026)] := by
  rw [sham_st_5, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_29 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 1 true Op.ID Op.ADD2)) Op.RST0 = [1151, 124, (-896), (-652)] := by
  have h := clean_19
  rw [v2_1, v2_3, upstream_bundle_matches_donor]
  rw [v2_3] at h
  exact h
theorem sham_dose_6 : let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); l2Sq (transportDelta model.scale sham0Int d.1 d.2) = l2Sq (transportDelta model.scale mInt d.1 d.2) := by
  rw [v1_2, v1_0]
  rfl
theorem raw_st_6 : addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2) = [[29, (-22), 10, (-11), 0, 5, (-8), (-41)], [17, (-47), 33, (-8), 4, 8, (-9), (-45)], [(-46), (-14), (-15), 35, (-31), 19, (-87), 63], [133, (-23), 32, (-11), 1, 7, (-8), (-6)]] := by
  rw [v2_2, v1_2, v1_0]
  rfl
theorem trans_st_6 : addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2) = [[49, (-27), 71, (-85), 27, (-8), (-7), (-79)], [33, (-46), 89, (-82), 33, (-5), (-9), (-80)], [(-46), (-14), (-15), 35, (-31), 19, (-87), 63], [26, (-18), 76, (-19), 17, 6, 27, 15]] := by
  rw [v2_2, v1_2, v1_0]
  rfl
theorem sham_st_6 : addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2) = [[(-6), (-22), 2, (-4), (-74), 49, (-46), (-42)], [52, (-121), 20, 48, (-9), 35, (-14), (-29)], [(-46), (-14), (-15), 35, (-31), 19, (-87), 63], [40, (-18), 93, (-10), 17, 27, (-7), 23]] := by
  rw [v2_2, v1_2, v1_0]
  rfl
theorem raw_30 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [(-1489), 1221, 1078, (-528)] := by
  rw [raw_st_6, resumeV2Logits_query_eq]
  rfl
theorem trans_30 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID = [1137, 78, (-1053), (-461)] := by
  rw [trans_st_6, resumeV2Logits_query_eq]
  rfl
theorem sham_30 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID = [(-2529), 2073, 1750, (-937)] := by
  rw [sham_st_6, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_30 : resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.ID)) Op.ID = [666, (-114), (-808), 81] := by
  have h := clean_0
  rw [v2_2, v2_0, upstream_bundle_matches_donor]
  rw [v2_0] at h
  exact h
theorem raw_31 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [(-30), 55, (-222), 194] := by
  rw [raw_st_6, resumeV2Logits_query_eq]
  rfl
theorem trans_31 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC = [(-557), 2064, 508, (-2129)] := by
  rw [trans_st_6, resumeV2Logits_query_eq]
  rfl
theorem sham_31 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC = [(-1150), 1000, 602, (-359)] := by
  rw [sham_st_6, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_31 : resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.ID)) Op.INC = [147, 588, 311, (-1098)] := by
  have h := clean_1
  rw [v2_2, v2_0, upstream_bundle_matches_donor]
  rw [v2_0] at h
  exact h
theorem raw_32 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.DEC = [(-387), 1774, 474, (-1864)] := by
  rw [raw_st_6, resumeV2Logits_query_eq]
  rfl
theorem trans_32 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC = [(-597), (-488), 405, 865] := by
  rw [trans_st_6, resumeV2Logits_query_eq]
  rfl
theorem sham_32 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC = [(-1621), 994, 1427, (-462)] := by
  rw [sham_st_6, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_32 : resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.ID)) Op.DEC = [89, (-510), (-23), 480] := by
  have h := clean_2
  rw [v2_2, v2_0, upstream_bundle_matches_donor]
  rw [v2_0] at h
  exact h
theorem raw_33 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2 = [926, 697, (-801), (-1093)] := by
  rw [raw_st_6, resumeV2Logits_query_eq]
  rfl
theorem trans_33 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2 = [(-1912), 874, 1952, (-522)] := by
  rw [trans_st_6, resumeV2Logits_query_eq]
  rfl
theorem sham_33 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2 = [(-264), (-67), 219, 180] := by
  rw [sham_st_6, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_33 : resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.ID)) Op.ADD2 = [(-556), 57, 460, 156] := by
  have h := clean_3
  rw [v2_2, v2_0, upstream_bundle_matches_donor]
  rw [v2_0] at h
  exact h
theorem raw_34 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.RST0 = [(-1085), 112, 810, 449] := by
  rw [raw_st_6, resumeV2Logits_query_eq]
  rfl
theorem trans_34 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0 = [1122, 1393, (-1429), (-1583)] := by
  rw [trans_st_6, resumeV2Logits_query_eq]
  rfl
theorem sham_34 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0 = [(-1065), 1588, 397, (-902)] := by
  rw [sham_st_6, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_34 : resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.ID)) Op.RST0 = [1317, 386, (-1107), (-946)] := by
  have h := clean_4
  rw [v2_2, v2_0, upstream_bundle_matches_donor]
  rw [v2_0] at h
  exact h
theorem sham_dose_7 : let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); l2Sq (transportDelta model.scale sham0Int d.1 d.2) = l2Sq (transportDelta model.scale mInt d.1 d.2) := by
  rw [v1_2, v1_1]
  rfl
theorem raw_st_7 : addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2) = [[29, (-22), 10, (-11), 0, 5, (-8), (-41)], [17, (-47), 33, (-8), 4, 8, (-9), (-45)], [(-46), (-14), (-15), 35, (-31), 19, (-87), 63], [77, 36, 32, (-11), 1, 7, (-8), (-6)]] := by
  rw [v2_2, v1_2, v1_1]
  rfl
theorem trans_st_7 : addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2) = [[32, (-17), 67, (-40), 6, (-1), (-8), (-77)], [17, (-38), 85, (-38), 12, 3, (-9), (-80)], [(-46), (-14), (-15), 35, (-31), 19, (-87), 63], [20, (-4), 52, (-12), 9, 12, 14, 6]] := by
  rw [v2_2, v1_2, v1_1]
  rfl
theorem sham_st_7 : addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2) = [[(-6), (-8), 9, (-10), (-30), 25, (-44), (-36)], [39, (-76), 28, 44, (-2), 14, (-4), (-37)], [(-46), (-14), (-15), 35, (-31), 19, (-87), 63], [31, (-18), 89, (-2), 1, 10, (-8), 2]] := by
  rw [v2_2, v1_2, v1_1]
  rfl
theorem raw_35 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [(-1337), 416, 1083, 168] := by
  rw [raw_st_7, resumeV2Logits_query_eq]
  rfl
theorem trans_35 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID = [756, (-493), (-712), 319] := by
  rw [trans_st_7, resumeV2Logits_query_eq]
  rfl
theorem sham_35 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID = [(-2207), 1133, 1652, (-146)] := by
  rw [sham_st_7, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_35 : resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.INC)) Op.ID = [(-581), 491, 118, 5] := by
  have h := clean_5
  rw [v2_2, v2_1, upstream_bundle_matches_donor]
  rw [v2_1] at h
  exact h
theorem raw_36 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [22, (-613), (-117), 765] := by
  rw [raw_st_7, resumeV2Logits_query_eq]
  rfl
theorem trans_36 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC = [(-269), 799, 564, (-1086)] := by
  rw [trans_st_7, resumeV2Logits_query_eq]
  rfl
theorem sham_36 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC = [(-795), 56, 403, 486] := by
  rw [sham_st_7, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_36 : resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.INC)) Op.INC = [124, 111, 429, (-658)] := by
  have h := clean_6
  rw [v2_2, v2_1, upstream_bundle_matches_donor]
  rw [v2_1] at h
  exact h
theorem raw_37 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.DEC = [(-420), 1139, 694, (-1339)] := by
  rw [raw_st_7, resumeV2Logits_query_eq]
  rfl
theorem trans_37 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC = [(-355), (-336), 111, 685] := by
  rw [trans_st_7, resumeV2Logits_query_eq]
  rfl
theorem sham_37 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC = [(-793), 1315, 667, (-1081)] := by
  rw [sham_st_7, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_37 : resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.INC)) Op.DEC = [301, (-61), 88, (-356)] := by
  have h := clean_7
  rw [v2_2, v2_1, upstream_bundle_matches_donor]
  rw [v2_1] at h
  exact h
theorem raw_38 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2 = [613, 237, (-702), (-330)] := by
  rw [raw_st_7, resumeV2Logits_query_eq]
  rfl
theorem trans_38 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2 = [(-1496), 528, 1223, 40] := by
  rw [trans_st_7, resumeV2Logits_query_eq]
  rfl
theorem sham_38 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2 = [657, 165, (-619), (-377)] := by
  rw [sham_st_7, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_38 : resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.INC)) Op.ADD2 = [(-164), 180, (-366), 289] := by
  have h := clean_8
  rw [v2_2, v2_1, upstream_bundle_matches_donor]
  rw [v2_1] at h
  exact h
theorem raw_39 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.RST0 = [(-376), 368, (-224), 241] := by
  rw [raw_st_7, resumeV2Logits_query_eq]
  rfl
theorem trans_39 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0 = [1027, 511, (-950), (-899)] := by
  rw [trans_st_7, resumeV2Logits_query_eq]
  rfl
theorem sham_39 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0 = [(-1079), 699, 436, 88] := by
  rw [sham_st_7, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_39 : resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.INC)) Op.RST0 = [1257, 164, (-963), (-771)] := by
  have h := clean_9
  rw [v2_2, v2_1, upstream_bundle_matches_donor]
  rw [v2_1] at h
  exact h
theorem sham_dose_8 : let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); l2Sq (transportDelta model.scale sham0Int d.1 d.2) = l2Sq (transportDelta model.scale mInt d.1 d.2) := by
  rw [v1_2, v1_3]
  rfl
theorem raw_st_8 : addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2) = [[29, (-22), 10, (-11), 0, 5, (-8), (-41)], [17, (-47), 33, (-8), 4, 8, (-9), (-45)], [(-46), (-14), (-15), 35, (-31), 19, (-87), 63], [72, (-73), 32, (-11), 1, 7, (-8), (-6)]] := by
  rw [v2_2, v1_2, v1_3]
  rfl
theorem trans_st_8 : addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2) = [[44, (-32), 14, (-54), 19, (-2), (-7), (-43)], [32, (-55), 37, (-50), 23, 0, (-9), (-45)], [(-46), (-14), (-15), 35, (-31), 19, (-87), 63], [24, (-31), 55, (-18), 8, 1, 4, 2]] := by
  rw [v2_2, v1_2, v1_3]
  rfl
theorem sham_st_8 : addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2) = [[29, (-35), 3, (-6), (-42), 28, (-10), (-47)], [29, (-90), 25, (-4), (-3), 27, (-19), (-38)], [(-46), (-14), (-15), 35, (-31), 19, (-87), 63], [27, (-18), 36, (-19), 16, 22, (-7), 13]] := by
  rw [v2_2, v1_2, v1_3]
  rfl
theorem raw_40 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [(-1421), 932, 1043, (-291)] := by
  rw [raw_st_8, resumeV2Logits_query_eq]
  rfl
theorem trans_40 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID = [575, (-338), (-632), 281] := by
  rw [trans_st_8, resumeV2Logits_query_eq]
  rfl
theorem sham_40 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID = [(-1079), 1190, 343, (-396)] := by
  rw [sham_st_8, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_40 : resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 1 true Op.ID Op.ADD2)) Op.ID = [(-491), 87, (-24), 496] := by
  have h := clean_15
  rw [v2_2, v2_3, upstream_bundle_matches_donor]
  rw [v2_3] at h
  exact h
theorem raw_41 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [(-26), (-137), (-190), 337] := by
  rw [raw_st_8, resumeV2Logits_query_eq]
  rfl
theorem trans_41 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC = [(-88), 637, 323, (-901)] := by
  rw [trans_st_8, resumeV2Logits_query_eq]
  rfl
theorem sham_41 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC = [373, 259, 185, (-895)] := by
  rw [sham_st_8, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_41 : resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 1 true Op.ID Op.ADD2)) Op.INC = [374, (-206), 38, (-236)] := by
  have h := clean_16
  rw [v2_2, v2_3, upstream_bundle_matches_donor]
  rw [v2_3] at h
  exact h
theorem raw_42 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.DEC = [39, 1081, 26, (-1212)] := by
  rw [raw_st_8, resumeV2Logits_query_eq]
  rfl
theorem trans_42 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC = [(-23), (-214), (-50), 315] := by
  rw [trans_st_8, resumeV2Logits_query_eq]
  rfl
theorem sham_42 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC = [(-533), (-147), 635, 236] := by
  rw [sham_st_8, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_42 : resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 1 true Op.ID Op.ADD2)) Op.DEC = [61, 94, 300, (-423)] := by
  have h := clean_17
  rw [v2_2, v2_3, upstream_bundle_matches_donor]
  rw [v2_3] at h
  exact h
theorem raw_43 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2 = [1105, 211, (-1256), (-381)] := by
  rw [raw_st_8, resumeV2Logits_query_eq]
  rfl
theorem trans_43 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2 = [(-1052), 554, 664, (-6)] := by
  rw [trans_st_8, resumeV2Logits_query_eq]
  rfl
theorem sham_43 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2 = [(-13), (-533), (-239), 812] := by
  rw [sham_st_8, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_43 : resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 1 true Op.ID Op.ADD2)) Op.ADD2 = [(-63), 297, (-399), 81] := by
  have h := clean_18
  rw [v2_2, v2_3, upstream_bundle_matches_donor]
  rw [v2_3] at h
  exact h
theorem raw_44 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.RST0 = [(-669), 130, 185, 467] := by
  rw [raw_st_8, resumeV2Logits_query_eq]
  rfl
theorem trans_44 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0 = [1142, 442, (-1035), (-878)] := by
  rw [trans_st_8, resumeV2Logits_query_eq]
  rfl
theorem sham_44 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0 = [1252, 580, (-942), (-1241)] := by
  rw [sham_st_8, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_44 : resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 1 true Op.ID Op.ADD2)) Op.RST0 = [1151, 124, (-896), (-652)] := by
  have h := clean_19
  rw [v2_2, v2_3, upstream_bundle_matches_donor]
  rw [v2_3] at h
  exact h
theorem sham_dose_9 : let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); l2Sq (transportDelta model.scale sham0Int d.1 d.2) = l2Sq (transportDelta model.scale mInt d.1 d.2) := by
  rw [v1_3, v1_0]
  rfl
theorem raw_st_9 : addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2) = [[(-20), (-64), 31, (-9), (-4), 13, (-29), (-20)], [21, (-35), 9, (-11), (-7), 12, (-22), (-7)], [(-33), 74, 27, (-6), (-26), (-10), (-59), 38], [68, 77, 6, (-3), (-11), 10, (-20), 29]] := by
  rw [v2_3, v1_3, v1_0]
  rfl
theorem trans_st_9 : addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2) = [[(-16), (-59), 87, (-41), 4, 7, (-29), (-56)], [22, (-27), 61, (-44), 2, 6, (-22), (-42)], [(-33), 74, 27, (-6), (-26), (-10), (-59), 38], [9, 40, 27, (-4), (-3), 14, 2, 42]] := by
  rw [v2_3, v1_3, v1_0]
  rfl
theorem sham_st_9 : addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2) = [[(-55), (-51), 30, (-7), (-37), 34, (-65), (-16)], [43, (-67), 3, 41, (-13), 20, (-17), 1], [(-33), 74, 27, (-6), (-26), (-10), (-59), 38], [20, 27, 62, 5, (-10), 14, (-20), 38]] := by
  rw [v2_3, v1_3, v1_0]
  rfl
theorem raw_45 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [(-1158), 301, 908, 230] := by
  rw [raw_st_9, resumeV2Logits_query_eq]
  rfl
theorem trans_45 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID = [865, 6, (-591), (-461)] := by
  rw [trans_st_9, resumeV2Logits_query_eq]
  rfl
theorem sham_45 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID = [(-1851), 1004, 1303, (-115)] := by
  rw [sham_st_9, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_45 : resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.ID)) Op.ID = [666, (-114), (-808), 81] := by
  have h := clean_0
  rw [v2_3, v2_0, upstream_bundle_matches_donor]
  rw [v2_0] at h
  exact h
theorem raw_46 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [(-111), (-397), (-13), 577] := by
  rw [raw_st_9, resumeV2Logits_query_eq]
  rfl
theorem trans_46 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC = [(-781), 1885, 966, (-2060)] := by
  rw [trans_st_9, resumeV2Logits_query_eq]
  rfl
theorem sham_46 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC = [(-484), (-61), 163, 461] := by
  rw [sham_st_9, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_46 : resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.ID)) Op.INC = [147, 588, 311, (-1098)] := by
  have h := clean_1
  rw [v2_3, v2_0, upstream_bundle_matches_donor]
  rw [v2_0] at h
  exact h
theorem raw_47 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.DEC = [(-226), 611, 615, (-923)] := by
  rw [raw_st_9, resumeV2Logits_query_eq]
  rfl
theorem trans_47 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC = [(-744), (-375), 435, 884] := by
  rw [trans_st_9, resumeV2Logits_query_eq]
  rfl
theorem sham_47 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC = [(-636), 711, 623, (-559)] := by
  rw [sham_st_9, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_47 : resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.ID)) Op.DEC = [89, (-510), (-23), 480] := by
  have h := clean_2
  rw [v2_3, v2_0, upstream_bundle_matches_donor]
  rw [v2_0] at h
  exact h
theorem raw_48 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2 = [522, (-99), (-820), 239] := by
  rw [raw_st_9, resumeV2Logits_query_eq]
  rfl
theorem trans_48 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2 = [(-1693), 382, 1945, (-206)] := by
  rw [trans_st_9, resumeV2Logits_query_eq]
  rfl
theorem sham_48 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2 = [559, (-277), (-608), 210] := by
  rw [sham_st_9, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_48 : resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.ID)) Op.ADD2 = [(-556), 57, 460, 156] := by
  have h := clean_3
  rw [v2_3, v2_0, upstream_bundle_matches_donor]
  rw [v2_0] at h
  exact h
theorem raw_49 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.RST0 = [636, (-12), (-818), 27] := by
  rw [raw_st_9, resumeV2Logits_query_eq]
  rfl
theorem trans_49 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0 = [889, 1224, (-962), (-1523)] := by
  rw [trans_st_9, resumeV2Logits_query_eq]
  rfl
theorem sham_49 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0 = [(-417), 611, (-168), (-44)] := by
  rw [sham_st_9, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_49 : resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.ID)) Op.RST0 = [1317, 386, (-1107), (-946)] := by
  have h := clean_4
  rw [v2_3, v2_0, upstream_bundle_matches_donor]
  rw [v2_0] at h
  exact h
theorem sham_dose_10 : let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); l2Sq (transportDelta model.scale sham0Int d.1 d.2) = l2Sq (transportDelta model.scale mInt d.1 d.2) := by
  rw [v1_3, v1_1]
  rfl
theorem raw_st_10 : addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2) = [[(-20), (-64), 31, (-9), (-4), 13, (-29), (-20)], [21, (-35), 9, (-11), (-7), 12, (-22), (-7)], [(-33), 74, 27, (-6), (-26), (-10), (-59), 38], [12, 136, 6, (-3), (-11), 10, (-20), 29]] := by
  rw [v2_3, v1_3, v1_1]
  rfl
theorem trans_st_10 : addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2) = [[(-33), (-49), 83, 4, (-17), 14, (-31), (-55)], [6, (-18), 57, 1, (-18), 14, (-22), (-43)], [(-33), 74, 27, (-6), (-26), (-10), (-59), 38], [3, 54, 2, 3, (-11), 20, (-10), 33]] := by
  rw [v2_3, v1_3, v1_1]
  rfl
theorem sham_st_10 : addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2) = [[(-56), (-37), 37, (-13), 8, 9, (-64), (-10)], [31, (-22), 11, 37, (-6), (-1), (-7), (-7)], [(-33), 74, 27, (-6), (-26), (-10), (-59), 38], [11, 27, 58, 14, (-26), (-3), (-22), 18]] := by
  rw [v2_3, v1_3, v1_1]
  rfl
theorem raw_50 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [(-124), 397, (-445), 111] := by
  rw [raw_st_10, resumeV2Logits_query_eq]
  rfl
theorem trans_50 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID = [(-68), (-36), (-285), 379] := by
  rw [trans_st_10, resumeV2Logits_query_eq]
  rfl
theorem sham_50 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID = [(-1110), 787, 741, (-207)] := by
  rw [sham_st_10, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_50 : resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.INC)) Op.ID = [(-581), 491, 118, 5] := by
  have h := clean_5
  rw [v2_3, v2_1, upstream_bundle_matches_donor]
  rw [v2_1] at h
  exact h
theorem raw_51 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [147, 89, 291, (-524)] := by
  rw [raw_st_10, resumeV2Logits_query_eq]
  rfl
theorem trans_51 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC = [176, (-71), 364, (-441)] := by
  rw [trans_st_10, resumeV2Logits_query_eq]
  rfl
theorem sham_51 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC = [268, (-313), (-489), 475] := by
  rw [sham_st_10, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_51 : resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.INC)) Op.INC = [124, 111, 429, (-658)] := by
  have h := clean_6
  rw [v2_3, v2_1, upstream_bundle_matches_donor]
  rw [v2_1] at h
  exact h
theorem raw_52 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.DEC = [226, (-540), 130, 241] := by
  rw [raw_st_10, resumeV2Logits_query_eq]
  rfl
theorem trans_52 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC = [172, (-307), 75, 94] := by
  rw [trans_st_10, resumeV2Logits_query_eq]
  rfl
theorem sham_52 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC = [41, 1285, 62, (-1468)] := by
  rw [sham_st_10, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_52 : resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.INC)) Op.DEC = [301, (-61), 88, (-356)] := by
  have h := clean_7
  rw [v2_3, v2_1, upstream_bundle_matches_donor]
  rw [v2_1] at h
  exact h
theorem raw_53 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2 = [(-682), (-32), 279, 550] := by
  rw [raw_st_10, resumeV2Logits_query_eq]
  rfl
theorem trans_53 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2 = [(-534), 312, 136, 133] := by
  rw [trans_st_10, resumeV2Logits_query_eq]
  rfl
theorem sham_53 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2 = [1175, 334, (-1254), (-595)] := by
  rw [sham_st_10, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_53 : resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.INC)) Op.ADD2 = [(-164), 180, (-366), 289] := by
  have h := clean_8
  rw [v2_3, v2_1, upstream_bundle_matches_donor]
  rw [v2_1] at h
  exact h
theorem raw_54 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.RST0 = [1399, (-96), (-1366), (-277)] := by
  rw [raw_st_10, resumeV2Logits_query_eq]
  rfl
theorem trans_54 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0 = [1008, 155, (-785), (-615)] := by
  rw [trans_st_10, resumeV2Logits_query_eq]
  rfl
theorem sham_54 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0 = [(-424), (-183), 188, 547] := by
  rw [sham_st_10, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_54 : resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.INC)) Op.RST0 = [1257, 164, (-963), (-771)] := by
  have h := clean_9
  rw [v2_3, v2_1, upstream_bundle_matches_donor]
  rw [v2_1] at h
  exact h
theorem sham_dose_11 : let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); l2Sq (transportDelta model.scale sham0Int d.1 d.2) = l2Sq (transportDelta model.scale mInt d.1 d.2) := by
  rw [v1_3, v1_2]
  rfl
theorem raw_st_11 : addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2) = [[(-20), (-64), 31, (-9), (-4), 13, (-29), (-20)], [21, (-35), 9, (-11), (-7), 12, (-22), (-7)], [(-33), 74, 27, (-6), (-26), (-10), (-59), 38], [(-46), 82, 6, (-3), (-11), 10, (-20), 29]] := by
  rw [v2_3, v1_3, v1_2]
  rfl
theorem trans_st_11 : addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2) = [[(-36), (-55), 26, 33, (-24), 19, (-31), (-19)], [5, (-28), 4, 30, (-27), 19, (-22), (-8)], [(-33), 74, 27, (-6), (-26), (-10), (-59), 38], [1, 39, (-18), 3, (-19), 15, (-33), 20]] := by
  rw [v2_3, v1_3, v1_2]
  rfl
theorem sham_st_11 : addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2) = [[(-21), (-52), 37, (-15), 37, (-11), (-28), (-15)], [8, 7, 16, (-16), (-1), (-8), (-13), (-15)], [(-33), 74, 27, (-6), (-26), (-10), (-59), 38], [(-2), 27, 1, 4, (-27), (-6), (-22), 9]] := by
  rw [v2_3, v1_3, v1_2]
  rfl
theorem raw_55 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [822, (-16), (-862), (-155)] := by
  rw [raw_st_11, resumeV2Logits_query_eq]
  rfl
theorem trans_55 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID = [(-1408), 632, 1113, (-50)] := by
  rw [trans_st_11, resumeV2Logits_query_eq]
  rfl
theorem sham_55 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID = [(-471), 89, 516, (-5)] := by
  rw [sham_st_11, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_55 : resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 3 true Op.ID Op.DEC)) Op.ID = [(-988), 190, 644, 375] := by
  have h := clean_10
  rw [v2_3, v2_2, upstream_bundle_matches_donor]
  rw [v2_2] at h
  exact h
theorem raw_56 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [(-192), 1107, 586, (-1536)] := by
  rw [raw_st_11, resumeV2Logits_query_eq]
  rfl
theorem trans_56 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC = [(-85), (-400), (-25), 537] := by
  rw [trans_st_11, resumeV2Logits_query_eq]
  rfl
theorem sham_56 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC = [(-441), 107, 253, 149] := by
  rw [sham_st_11, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_56 : resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 3 true Op.ID Op.DEC)) Op.INC = [91, (-525), (-133), 589] := by
  have h := clean_11
  rw [v2_3, v2_2, upstream_bundle_matches_donor]
  rw [v2_2] at h
  exact h
theorem raw_57 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.DEC = [28, (-606), (-46), 672] := by
  rw [raw_st_11, resumeV2Logits_query_eq]
  rfl
theorem trans_57 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC = [(-387), 962, 606, (-1126)] := by
  rw [trans_st_11, resumeV2Logits_query_eq]
  rfl
theorem sham_57 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC = [779, 370, (-457), (-890)] := by
  rw [sham_st_11, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_57 : resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 3 true Op.ID Op.DEC)) Op.DEC = [31, 476, 184, (-693)] := by
  have h := clean_12
  rw [v2_3, v2_2, upstream_bundle_matches_donor]
  rw [v2_2] at h
  exact h
theorem raw_58 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2 = [(-998), 41, 1084, 124] := by
  rw [raw_st_11, resumeV2Logits_query_eq]
  rfl
theorem trans_58 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2 = [577, 136, (-715), (-190)] := by
  rw [trans_st_11, resumeV2Logits_query_eq]
  rfl
theorem sham_58 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2 = [268, 594, (-981), (-118)] := by
  rw [sham_st_11, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_58 : resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 3 true Op.ID Op.DEC)) Op.ADD2 = [610, (-10), (-937), 138] := by
  have h := clean_13
  rw [v2_3, v2_2, upstream_bundle_matches_donor]
  rw [v2_2] at h
  exact h
theorem raw_59 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.RST0 = [1326, 609, (-1189), (-1140)] := by
  rw [raw_st_11, resumeV2Logits_query_eq]
  rfl
theorem trans_59 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0 = [(-111), 187, (-316), 197] := by
  rw [trans_st_11, resumeV2Logits_query_eq]
  rfl
theorem sham_59 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0 = [291, (-144), (-340), 122] := by
  rw [sham_st_11, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_59 : resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 3 true Op.ID Op.DEC)) Op.RST0 = [738, (-189), (-823), 102] := by
  have h := clean_14
  rw [v2_3, v2_2, upstream_bundle_matches_donor]
  rw [v2_2] at h
  exact h
theorem bundle_v1_0 : resumeV2Logits model (visit1State model 0 false Op.ID) Op.ID = [289, (-214), (-43), (-55)] := by
  rw [v1_0, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_1 : resumeV2Logits model (visit1State model 0 false Op.ID) Op.INC = [(-641), 1326, 952, (-1594)] := by
  rw [v1_0, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_2 : resumeV2Logits model (visit1State model 0 false Op.ID) Op.DEC = [54, 8, (-560), 415] := by
  rw [v1_0, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_3 : resumeV2Logits model (visit1State model 0 false Op.ID) Op.ADD2 = [(-914), 944, 578, (-524)] := by
  rw [v1_0, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_4 : resumeV2Logits model (visit1State model 0 false Op.ID) Op.RST0 = [208, 1298, 132, (-1792)] := by
  rw [v1_0, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_5 : resumeV2Logits model (visit1State model 1 true Op.ID) Op.ID = [287, 1273, 31, (-1775)] := by
  rw [v1_1, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_6 : resumeV2Logits model (visit1State model 1 true Op.ID) Op.INC = [(-1388), 3263, 1592, (-3470)] := by
  rw [v1_1, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_7 : resumeV2Logits model (visit1State model 1 true Op.ID) Op.DEC = [(-662), (-141), 836, 167] := by
  rw [v1_1, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_8 : resumeV2Logits model (visit1State model 1 true Op.ID) Op.ADD2 = [(-2019), 1424, 2134, (-1178)] := by
  rw [v1_1, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_9 : resumeV2Logits model (visit1State model 1 true Op.ID) Op.RST0 = [132, 2744, (-188), (-3049)] := by
  rw [v1_1, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_10 : resumeV2Logits model (visit1State model 2 false Op.ID) Op.ID = [(-34), 2369, 86, (-2692)] := by
  rw [v1_2, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_11 : resumeV2Logits model (visit1State model 2 false Op.ID) Op.INC = [(-1727), 4300, 1640, (-4299)] := by
  rw [v1_2, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_12 : resumeV2Logits model (visit1State model 2 false Op.ID) Op.DEC = [(-1083), 768, 1175, (-665)] := by
  rw [v1_2, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_13 : resumeV2Logits model (visit1State model 2 false Op.ID) Op.ADD2 = [(-2714), 2576, 2672, (-2154)] := by
  rw [v1_2, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_14 : resumeV2Logits model (visit1State model 2 false Op.ID) Op.RST0 = [(-78), 3734, (-254), (-3871)] := by
  rw [v1_2, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_15 : resumeV2Logits model (visit1State model 3 true Op.ID) Op.ID = [149, 1307, 362, (-1955)] := by
  rw [v1_3, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_16 : resumeV2Logits model (visit1State model 3 true Op.ID) Op.INC = [(-1549), 3342, 1812, (-3576)] := by
  rw [v1_3, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_17 : resumeV2Logits model (visit1State model 3 true Op.ID) Op.DEC = [(-488), 183, 607, (-185)] := by
  rw [v1_3, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_18 : resumeV2Logits model (visit1State model 3 true Op.ID) Op.ADD2 = [(-1887), 1759, 1870, (-1468)] := by
  rw [v1_3, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_19 : resumeV2Logits model (visit1State model 3 true Op.ID) Op.RST0 = [(-524), 3242, 644, (-3588)] := by
  rw [v1_3, resumeV2Logits_query_eq]
  rfl
def wrongIndices (lgs : List Vec) (tgts : List Nat) : List Nat :=
  ((List.range lgs.length).zip (lgs.zip tgts)).filterMap fun (i, (lg, y)) =>
    if argmax4 lg != y then some i else none
def cleanLogitsTable : List Vec := [resumeV2Logits model (visit2State model 0 false Op.ID Op.ID) Op.ID, resumeV2Logits model (visit2State model 0 false Op.ID Op.ID) Op.INC, resumeV2Logits model (visit2State model 0 false Op.ID Op.ID) Op.DEC, resumeV2Logits model (visit2State model 0 false Op.ID Op.ID) Op.ADD2, resumeV2Logits model (visit2State model 0 false Op.ID Op.ID) Op.RST0, resumeV2Logits model (visit2State model 0 false Op.ID Op.INC) Op.ID, resumeV2Logits model (visit2State model 0 false Op.ID Op.INC) Op.INC, resumeV2Logits model (visit2State model 0 false Op.ID Op.INC) Op.DEC, resumeV2Logits model (visit2State model 0 false Op.ID Op.INC) Op.ADD2, resumeV2Logits model (visit2State model 0 false Op.ID Op.INC) Op.RST0, resumeV2Logits model (visit2State model 3 true Op.ID Op.DEC) Op.ID, resumeV2Logits model (visit2State model 3 true Op.ID Op.DEC) Op.INC, resumeV2Logits model (visit2State model 3 true Op.ID Op.DEC) Op.DEC, resumeV2Logits model (visit2State model 3 true Op.ID Op.DEC) Op.ADD2, resumeV2Logits model (visit2State model 3 true Op.ID Op.DEC) Op.RST0, resumeV2Logits model (visit2State model 1 true Op.ID Op.ADD2) Op.ID, resumeV2Logits model (visit2State model 1 true Op.ID Op.ADD2) Op.INC, resumeV2Logits model (visit2State model 1 true Op.ID Op.ADD2) Op.DEC, resumeV2Logits model (visit2State model 1 true Op.ID Op.ADD2) Op.ADD2, resumeV2Logits model (visit2State model 1 true Op.ID Op.ADD2) Op.RST0]
theorem clean_logit_table : cleanLogitsTable = [[666, (-114), (-808), 81], [147, 588, 311, (-1098)], [89, (-510), (-23), 480], [(-556), 57, 460, 156], [1317, 386, (-1107), (-946)], [(-581), 491, 118, 5], [124, 111, 429, (-658)], [301, (-61), 88, (-356)], [(-164), 180, (-366), 289], [1257, 164, (-963), (-771)], [(-988), 190, 644, 375], [91, (-525), (-133), 589], [31, 476, 184, (-693)], [610, (-10), (-937), 138], [738, (-189), (-823), 102], [(-491), 87, (-24), 496], [374, (-206), 38, (-236)], [61, 94, 300, (-423)], [(-63), 297, (-399), 81], [1151, 124, (-896), (-652)]] := list_eq_cons clean_0 (list_eq_cons clean_1 (list_eq_cons clean_2 (list_eq_cons clean_3 (list_eq_cons clean_4 (list_eq_cons clean_5 (list_eq_cons clean_6 (list_eq_cons clean_7 (list_eq_cons clean_8 (list_eq_cons clean_9 (list_eq_cons clean_10 (list_eq_cons clean_11 (list_eq_cons clean_12 (list_eq_cons clean_13 (list_eq_cons clean_14 (list_eq_cons clean_15 (list_eq_cons clean_16 (list_eq_cons clean_17 (list_eq_cons clean_18 (list_eq_cons clean_19 (rfl))))))))))))))))))))
theorem clean_wrong_exact : wrongIndices cleanLogitsTable [0, 1, 3, 2, 0, 1, 2, 0, 3, 0, 2, 3, 1, 0, 0, 3, 0, 2, 1, 0] = [] := by
  rw [clean_logit_table]
  rfl
def v1PosLogitsTable : List Vec := [resumeV1ToV3Logits model (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC]
theorem v1_pos_logit_table : v1PosLogitsTable = [[(-390), 431, (-146), 99], [108, (-594), (-230), 722], [(-1148), 507, 1032, (-138)], [314, (-313), 27, (-42)], [(-467), 112, (-63), 472], [293, 716, 388, (-1485)], [846, (-191), (-905), 48], [137, 196, 483, (-812)], [(-1119), 482, 976, (-91)], [357, (-184), 137, (-329)], [(-397), 109, (-202), 519], [270, 936, 406, (-1718)], [564, (-37), (-701), 21], [146, 40, 321, (-508)], [(-495), 438, (-53), 136], [107, (-585), (-168), 662], [(-507), 112, (-31), 495], [298, 959, 395, (-1767)], [870, (-181), (-901), 5], [115, 183, 475, (-765)], [(-572), 441, 114, 72], [77, (-578), (-184), 705], [(-1029), 377, 882, 3], [389, (-214), 71, (-273)]] := list_eq_cons v1p_0 (list_eq_cons v1p_1 (list_eq_cons v1p_2 (list_eq_cons v1p_3 (list_eq_cons v1p_4 (list_eq_cons v1p_5 (list_eq_cons v1p_6 (list_eq_cons v1p_7 (list_eq_cons v1p_8 (list_eq_cons v1p_9 (list_eq_cons v1p_10 (list_eq_cons v1p_11 (list_eq_cons v1p_12 (list_eq_cons v1p_13 (list_eq_cons v1p_14 (list_eq_cons v1p_15 (list_eq_cons v1p_16 (list_eq_cons v1p_17 (list_eq_cons v1p_18 (list_eq_cons v1p_19 (list_eq_cons v1p_20 (list_eq_cons v1p_21 (list_eq_cons v1p_22 (list_eq_cons v1p_23 (rfl))))))))))))))))))))))))
theorem v1_pos_wrong_exact : wrongIndices v1PosLogitsTable [1, 3, 2, 0, 3, 1, 0, 2, 2, 0, 3, 1, 0, 2, 1, 3, 3, 1, 0, 2, 1, 3, 2, 0] = [] := by
  rw [v1_pos_logit_table]
  rfl
def rawLogitsTable : List Vec := [resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.RST0]
theorem raw_logit_table : rawLogitsTable = [[1266, 67, (-1104), (-546)], [(-223), 1710, 304, (-1925)], [(-210), (-410), (-167), 824], [(-982), 79, 1204, (-39)], [1337, 1225, (-1460), (-1606)], [1088, 1118, (-860), (-1740)], [(-567), 3013, 640, (-3295)], [(-131), (-105), 106, 158], [(-1348), 1126, 1454, (-1015)], [1067, 2471, (-1213), (-2918)], [1141, 231, (-704), (-945)], [(-342), 2097, 763, (-2633)], [(-24), (-408), (-75), 532], [(-746), 166, 1175, (-376)], [855, 1854, (-705), (-2422)], [(-1102), 747, 1000, (-437)], [5, (-89), (-82), 138], [(-152), 1084, 483, (-1429)], [673, 353, (-989), (-299)], [176, 108, (-198), (-157)], [390, 178, (-213), (-483)], [(-182), 1436, 830, (-2153)], [141, (-285), (-62), 190], [(-346), 282, 413, (-300)], [1074, 1255, (-592), (-2112)], [(-954), 923, 695, (-577)], [72, 238, 417, (-754)], [278, 465, 44, (-874)], [140, 576, (-640), (-260)], [772, 246, (-286), (-922)], [(-1489), 1221, 1078, (-528)], [(-30), 55, (-222), 194], [(-387), 1774, 474, (-1864)], [926, 697, (-801), (-1093)], [(-1085), 112, 810, 449], [(-1337), 416, 1083, 168], [22, (-613), (-117), 765], [(-420), 1139, 694, (-1339)], [613, 237, (-702), (-330)], [(-376), 368, (-224), 241], [(-1421), 932, 1043, (-291)], [(-26), (-137), (-190), 337], [39, 1081, 26, (-1212)], [1105, 211, (-1256), (-381)], [(-669), 130, 185, 467], [(-1158), 301, 908, 230], [(-111), (-397), (-13), 577], [(-226), 611, 615, (-923)], [522, (-99), (-820), 239], [636, (-12), (-818), 27], [(-124), 397, (-445), 111], [147, 89, 291, (-524)], [226, (-540), 130, 241], [(-682), (-32), 279, 550], [1399, (-96), (-1366), (-277)], [822, (-16), (-862), (-155)], [(-192), 1107, 586, (-1536)], [28, (-606), (-46), 672], [(-998), 41, 1084, 124], [1326, 609, (-1189), (-1140)]] := list_eq_cons raw_0 (list_eq_cons raw_1 (list_eq_cons raw_2 (list_eq_cons raw_3 (list_eq_cons raw_4 (list_eq_cons raw_5 (list_eq_cons raw_6 (list_eq_cons raw_7 (list_eq_cons raw_8 (list_eq_cons raw_9 (list_eq_cons raw_10 (list_eq_cons raw_11 (list_eq_cons raw_12 (list_eq_cons raw_13 (list_eq_cons raw_14 (list_eq_cons raw_15 (list_eq_cons raw_16 (list_eq_cons raw_17 (list_eq_cons raw_18 (list_eq_cons raw_19 (list_eq_cons raw_20 (list_eq_cons raw_21 (list_eq_cons raw_22 (list_eq_cons raw_23 (list_eq_cons raw_24 (list_eq_cons raw_25 (list_eq_cons raw_26 (list_eq_cons raw_27 (list_eq_cons raw_28 (list_eq_cons raw_29 (list_eq_cons raw_30 (list_eq_cons raw_31 (list_eq_cons raw_32 (list_eq_cons raw_33 (list_eq_cons raw_34 (list_eq_cons raw_35 (list_eq_cons raw_36 (list_eq_cons raw_37 (list_eq_cons raw_38 (list_eq_cons raw_39 (list_eq_cons raw_40 (list_eq_cons raw_41 (list_eq_cons raw_42 (list_eq_cons raw_43 (list_eq_cons raw_44 (list_eq_cons raw_45 (list_eq_cons raw_46 (list_eq_cons raw_47 (list_eq_cons raw_48 (list_eq_cons raw_49 (list_eq_cons raw_50 (list_eq_cons raw_51 (list_eq_cons raw_52 (list_eq_cons raw_53 (list_eq_cons raw_54 (list_eq_cons raw_55 (list_eq_cons raw_56 (list_eq_cons raw_57 (list_eq_cons raw_58 (list_eq_cons raw_59 (rfl))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))
theorem raw_wrong_exact : wrongIndices rawLogitsTable [1, 2, 0, 3, 0, 2, 3, 1, 0, 0, 3, 0, 2, 1, 0, 0, 1, 3, 2, 0, 2, 3, 1, 0, 0, 3, 0, 2, 1, 0, 0, 1, 3, 2, 0, 1, 2, 0, 3, 0, 3, 0, 2, 1, 0, 0, 1, 3, 2, 0, 1, 2, 0, 3, 0, 2, 3, 1, 0, 0] = [0, 1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 20, 21, 22, 23, 24, 25, 26, 27, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 52, 55, 56, 57, 58] := by
  rw [raw_logit_table]
  rfl
def transLogitsTable : List Vec := [resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0]
theorem trans_logit_table : transLogitsTable = [[(-1117), 618, 690, (-14)], [63, (-308), 110, 154], [(-30), 381, 496, (-817)], [345, (-103), (-731), 345], [1042, (-147), (-1065), (-94)], [(-2050), 1748, 1926, (-1279)], [(-531), 497, 504, (-420)], [(-1020), 1946, 1206, (-2026)], [484, 654, (-271), (-1051)], [(-1385), 1325, 656, (-485)], [(-1431), 1035, 1027, (-420)], [125, (-274), 11, 121], [(-395), 820, 732, (-1094)], [463, (-33), (-748), 142], [636, 248, (-722), (-381)], [1091, 37, (-816), (-563)], [(-435), 1765, 682, (-2076)], [(-62), (-359), (-92), 540], [(-885), 163, 1261, (-288)], [743, 1572, (-745), (-1935)], [(-1697), 1502, 1605, (-1140)], [(-219), 264, 246, (-302)], [(-673), 1608, 907, (-1796)], [646, 470, (-637), (-721)], [(-662), 1021, 242, (-617)], [(-957), 880, 548, (-379)], [203, 62, 296, (-588)], [110, 279, 245, (-654)], [49, 159, (-559), 235], [1192, 170, (-892), (-778)], [1137, 78, (-1053), (-461)], [(-557), 2064, 508, (-2129)], [(-597), (-488), 405, 865], [(-1912), 874, 1952, (-522)], [1122, 1393, (-1429), (-1583)], [756, (-493), (-712), 319], [(-269), 799, 564, (-1086)], [(-355), (-336), 111, 685], [(-1496), 528, 1223, 40], [1027, 511, (-950), (-899)], [575, (-338), (-632), 281], [(-88), 637, 323, (-901)], [(-23), (-214), (-50), 315], [(-1052), 554, 664, (-6)], [1142, 442, (-1035), (-878)], [865, 6, (-591), (-461)], [(-781), 1885, 966, (-2060)], [(-744), (-375), 435, 884], [(-1693), 382, 1945, (-206)], [889, 1224, (-962), (-1523)], [(-68), (-36), (-285), 379], [176, (-71), 364, (-441)], [172, (-307), 75, 94], [(-534), 312, 136, 133], [1008, 155, (-785), (-615)], [(-1408), 632, 1113, (-50)], [(-85), (-400), (-25), 537], [(-387), 962, 606, (-1126)], [577, 136, (-715), (-190)], [(-111), 187, (-316), 197]] := list_eq_cons trans_0 (list_eq_cons trans_1 (list_eq_cons trans_2 (list_eq_cons trans_3 (list_eq_cons trans_4 (list_eq_cons trans_5 (list_eq_cons trans_6 (list_eq_cons trans_7 (list_eq_cons trans_8 (list_eq_cons trans_9 (list_eq_cons trans_10 (list_eq_cons trans_11 (list_eq_cons trans_12 (list_eq_cons trans_13 (list_eq_cons trans_14 (list_eq_cons trans_15 (list_eq_cons trans_16 (list_eq_cons trans_17 (list_eq_cons trans_18 (list_eq_cons trans_19 (list_eq_cons trans_20 (list_eq_cons trans_21 (list_eq_cons trans_22 (list_eq_cons trans_23 (list_eq_cons trans_24 (list_eq_cons trans_25 (list_eq_cons trans_26 (list_eq_cons trans_27 (list_eq_cons trans_28 (list_eq_cons trans_29 (list_eq_cons trans_30 (list_eq_cons trans_31 (list_eq_cons trans_32 (list_eq_cons trans_33 (list_eq_cons trans_34 (list_eq_cons trans_35 (list_eq_cons trans_36 (list_eq_cons trans_37 (list_eq_cons trans_38 (list_eq_cons trans_39 (list_eq_cons trans_40 (list_eq_cons trans_41 (list_eq_cons trans_42 (list_eq_cons trans_43 (list_eq_cons trans_44 (list_eq_cons trans_45 (list_eq_cons trans_46 (list_eq_cons trans_47 (list_eq_cons trans_48 (list_eq_cons trans_49 (list_eq_cons trans_50 (list_eq_cons trans_51 (list_eq_cons trans_52 (list_eq_cons trans_53 (list_eq_cons trans_54 (list_eq_cons trans_55 (list_eq_cons trans_56 (list_eq_cons trans_57 (list_eq_cons trans_58 (list_eq_cons trans_59 (rfl))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))
theorem trans_wrong_exact : wrongIndices transLogitsTable [1, 2, 0, 3, 0, 2, 3, 1, 0, 0, 3, 0, 2, 1, 0, 0, 1, 3, 2, 0, 2, 3, 1, 0, 0, 3, 0, 2, 1, 0, 0, 1, 3, 2, 0, 1, 2, 0, 3, 0, 3, 0, 2, 1, 0, 0, 1, 3, 2, 0, 1, 2, 0, 3, 0, 2, 3, 1, 0, 0] = [0, 1, 2, 3, 6, 8, 9, 10, 12, 13, 19, 21, 24, 25, 26, 27, 28, 34, 35, 36, 37, 38, 40, 41, 42, 43, 49, 50, 53, 59] := by
  rw [trans_logit_table]
  rfl
def shamLogitsTable : List Vec := [resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0]
theorem sham_logit_table : shamLogitsTable = [[(-115), (-223), (-140), 488], [(-633), 32, 903, (-121)], [433, 37, (-468), (-133)], [(-761), 854, (-198), 61], [353, 95, (-392), (-171)], [(-103), (-3), (-6), 94], [(-1428), 1307, 1299, (-1014)], [(-709), 394, (-76), 385], [(-1492), 779, 1258, (-324)], [(-86), 1068, (-217), (-935)], [878, 148, (-744), (-519)], [(-668), 1873, 576, (-1849)], [(-341), (-168), 97, 464], [(-1234), 374, 1484, (-340)], [429, 1810, (-703), (-1893)], [154, 878, (-391), (-820)], [824, 769, 133, (-1938)], [(-304), (-56), 414, 37], [(-273), (-30), 579, (-179)], [1866, 901, (-1117), (-2149)], [732, (-151), (-654), (-114)], [(-236), 1151, 532, (-1506)], [(-30), (-255), (-229), 484], [(-543), 257, 889, (-479)], [843, 1131, (-732), (-1590)], [1471, 409, (-986), (-1283)], [393, 2170, 160, (-3027)], [256, (-486), (-400), 577], [(-142), 97, 719, (-590)], [1605, 2045, (-1238), (-3026)], [(-2529), 2073, 1750, (-937)], [(-1150), 1000, 602, (-359)], [(-1621), 994, 1427, (-462)], [(-264), (-67), 219, 180], [(-1065), 1588, 397, (-902)], [(-2207), 1133, 1652, (-146)], [(-795), 56, 403, 486], [(-793), 1315, 667, (-1081)], [657, 165, (-619), (-377)], [(-1079), 699, 436, 88], [(-1079), 1190, 343, (-396)], [373, 259, 185, (-895)], [(-533), (-147), 635, 236], [(-13), (-533), (-239), 812], [1252, 580, (-942), (-1241)], [(-1851), 1004, 1303, (-115)], [(-484), (-61), 163, 461], [(-636), 711, 623, (-559)], [559, (-277), (-608), 210], [(-417), 611, (-168), (-44)], [(-1110), 787, 741, (-207)], [268, (-313), (-489), 475], [41, 1285, 62, (-1468)], [1175, 334, (-1254), (-595)], [(-424), (-183), 188, 547], [(-471), 89, 516, (-5)], [(-441), 107, 253, 149], [779, 370, (-457), (-890)], [268, 594, (-981), (-118)], [291, (-144), (-340), 122]] := list_eq_cons sham_0 (list_eq_cons sham_1 (list_eq_cons sham_2 (list_eq_cons sham_3 (list_eq_cons sham_4 (list_eq_cons sham_5 (list_eq_cons sham_6 (list_eq_cons sham_7 (list_eq_cons sham_8 (list_eq_cons sham_9 (list_eq_cons sham_10 (list_eq_cons sham_11 (list_eq_cons sham_12 (list_eq_cons sham_13 (list_eq_cons sham_14 (list_eq_cons sham_15 (list_eq_cons sham_16 (list_eq_cons sham_17 (list_eq_cons sham_18 (list_eq_cons sham_19 (list_eq_cons sham_20 (list_eq_cons sham_21 (list_eq_cons sham_22 (list_eq_cons sham_23 (list_eq_cons sham_24 (list_eq_cons sham_25 (list_eq_cons sham_26 (list_eq_cons sham_27 (list_eq_cons sham_28 (list_eq_cons sham_29 (list_eq_cons sham_30 (list_eq_cons sham_31 (list_eq_cons sham_32 (list_eq_cons sham_33 (list_eq_cons sham_34 (list_eq_cons sham_35 (list_eq_cons sham_36 (list_eq_cons sham_37 (list_eq_cons sham_38 (list_eq_cons sham_39 (list_eq_cons sham_40 (list_eq_cons sham_41 (list_eq_cons sham_42 (list_eq_cons sham_43 (list_eq_cons sham_44 (list_eq_cons sham_45 (list_eq_cons sham_46 (list_eq_cons sham_47 (list_eq_cons sham_48 (list_eq_cons sham_49 (list_eq_cons sham_50 (list_eq_cons sham_51 (list_eq_cons sham_52 (list_eq_cons sham_53 (list_eq_cons sham_54 (list_eq_cons sham_55 (list_eq_cons sham_56 (list_eq_cons sham_57 (list_eq_cons sham_58 (list_eq_cons sham_59 (rfl))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))
theorem sham_wrong_exact : wrongIndices shamLogitsTable [1, 2, 0, 3, 0, 2, 3, 1, 0, 0, 3, 0, 2, 1, 0, 0, 1, 3, 2, 0, 2, 3, 1, 0, 0, 3, 0, 2, 1, 0, 0, 1, 3, 2, 0, 1, 2, 0, 3, 0, 3, 0, 2, 1, 0, 0, 1, 3, 2, 0, 1, 2, 0, 3, 0, 2, 3, 1, 0, 0] = [0, 3, 5, 6, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 32, 34, 35, 36, 37, 38, 39, 40, 43, 45, 46, 47, 48, 49, 51, 52, 53, 54, 56, 57, 58] := by
  rw [sham_logit_table]
  rfl
def bundleV2LogitsTable : List Vec := [resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 0 false Op.ID Op.INC)) Op.ID, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 0 false Op.ID Op.INC)) Op.INC, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 0 false Op.ID Op.INC)) Op.DEC, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 0 false Op.ID Op.INC)) Op.ADD2, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 0 false Op.ID Op.INC)) Op.RST0, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 3 true Op.ID Op.DEC)) Op.ID, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 3 true Op.ID Op.DEC)) Op.INC, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 3 true Op.ID Op.DEC)) Op.DEC, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 3 true Op.ID Op.DEC)) Op.ADD2, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 3 true Op.ID Op.DEC)) Op.RST0, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 1 true Op.ID Op.ADD2)) Op.ID, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 1 true Op.ID Op.ADD2)) Op.INC, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 1 true Op.ID Op.ADD2)) Op.DEC, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 1 true Op.ID Op.ADD2)) Op.ADD2, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 1 true Op.ID Op.ADD2)) Op.RST0, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 0 false Op.ID Op.ID)) Op.ID, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 0 false Op.ID Op.ID)) Op.INC, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 0 false Op.ID Op.ID)) Op.DEC, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 0 false Op.ID Op.ID)) Op.ADD2, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 0 false Op.ID Op.ID)) Op.RST0, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 3 true Op.ID Op.DEC)) Op.ID, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 3 true Op.ID Op.DEC)) Op.INC, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 3 true Op.ID Op.DEC)) Op.DEC, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 3 true Op.ID Op.DEC)) Op.ADD2, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 3 true Op.ID Op.DEC)) Op.RST0, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 1 true Op.ID Op.ADD2)) Op.ID, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 1 true Op.ID Op.ADD2)) Op.INC, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 1 true Op.ID Op.ADD2)) Op.DEC, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 1 true Op.ID Op.ADD2)) Op.ADD2, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 1 true Op.ID Op.ADD2)) Op.RST0, resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.ID)) Op.ID, resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.ID)) Op.INC, resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.ID)) Op.DEC, resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.ID)) Op.ADD2, resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.ID)) Op.RST0, resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.INC)) Op.ID, resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.INC)) Op.INC, resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.INC)) Op.DEC, resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.INC)) Op.ADD2, resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.INC)) Op.RST0, resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 1 true Op.ID Op.ADD2)) Op.ID, resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 1 true Op.ID Op.ADD2)) Op.INC, resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 1 true Op.ID Op.ADD2)) Op.DEC, resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 1 true Op.ID Op.ADD2)) Op.ADD2, resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 1 true Op.ID Op.ADD2)) Op.RST0, resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.ID)) Op.ID, resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.ID)) Op.INC, resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.ID)) Op.DEC, resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.ID)) Op.ADD2, resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.ID)) Op.RST0, resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.INC)) Op.ID, resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.INC)) Op.INC, resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.INC)) Op.DEC, resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.INC)) Op.ADD2, resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.INC)) Op.RST0, resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 3 true Op.ID Op.DEC)) Op.ID, resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 3 true Op.ID Op.DEC)) Op.INC, resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 3 true Op.ID Op.DEC)) Op.DEC, resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 3 true Op.ID Op.DEC)) Op.ADD2, resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 3 true Op.ID Op.DEC)) Op.RST0]
theorem bundle_v2_logit_table : bundleV2LogitsTable = [[(-581), 491, 118, 5], [124, 111, 429, (-658)], [301, (-61), 88, (-356)], [(-164), 180, (-366), 289], [1257, 164, (-963), (-771)], [(-988), 190, 644, 375], [91, (-525), (-133), 589], [31, 476, 184, (-693)], [610, (-10), (-937), 138], [738, (-189), (-823), 102], [(-491), 87, (-24), 496], [374, (-206), 38, (-236)], [61, 94, 300, (-423)], [(-63), 297, (-399), 81], [1151, 124, (-896), (-652)], [666, (-114), (-808), 81], [147, 588, 311, (-1098)], [89, (-510), (-23), 480], [(-556), 57, 460, 156], [1317, 386, (-1107), (-946)], [(-988), 190, 644, 375], [91, (-525), (-133), 589], [31, 476, 184, (-693)], [610, (-10), (-937), 138], [738, (-189), (-823), 102], [(-491), 87, (-24), 496], [374, (-206), 38, (-236)], [61, 94, 300, (-423)], [(-63), 297, (-399), 81], [1151, 124, (-896), (-652)], [666, (-114), (-808), 81], [147, 588, 311, (-1098)], [89, (-510), (-23), 480], [(-556), 57, 460, 156], [1317, 386, (-1107), (-946)], [(-581), 491, 118, 5], [124, 111, 429, (-658)], [301, (-61), 88, (-356)], [(-164), 180, (-366), 289], [1257, 164, (-963), (-771)], [(-491), 87, (-24), 496], [374, (-206), 38, (-236)], [61, 94, 300, (-423)], [(-63), 297, (-399), 81], [1151, 124, (-896), (-652)], [666, (-114), (-808), 81], [147, 588, 311, (-1098)], [89, (-510), (-23), 480], [(-556), 57, 460, 156], [1317, 386, (-1107), (-946)], [(-581), 491, 118, 5], [124, 111, 429, (-658)], [301, (-61), 88, (-356)], [(-164), 180, (-366), 289], [1257, 164, (-963), (-771)], [(-988), 190, 644, 375], [91, (-525), (-133), 589], [31, 476, 184, (-693)], [610, (-10), (-937), 138], [738, (-189), (-823), 102]] := list_eq_cons bundle_v2_0 (list_eq_cons bundle_v2_1 (list_eq_cons bundle_v2_2 (list_eq_cons bundle_v2_3 (list_eq_cons bundle_v2_4 (list_eq_cons bundle_v2_5 (list_eq_cons bundle_v2_6 (list_eq_cons bundle_v2_7 (list_eq_cons bundle_v2_8 (list_eq_cons bundle_v2_9 (list_eq_cons bundle_v2_10 (list_eq_cons bundle_v2_11 (list_eq_cons bundle_v2_12 (list_eq_cons bundle_v2_13 (list_eq_cons bundle_v2_14 (list_eq_cons bundle_v2_15 (list_eq_cons bundle_v2_16 (list_eq_cons bundle_v2_17 (list_eq_cons bundle_v2_18 (list_eq_cons bundle_v2_19 (list_eq_cons bundle_v2_20 (list_eq_cons bundle_v2_21 (list_eq_cons bundle_v2_22 (list_eq_cons bundle_v2_23 (list_eq_cons bundle_v2_24 (list_eq_cons bundle_v2_25 (list_eq_cons bundle_v2_26 (list_eq_cons bundle_v2_27 (list_eq_cons bundle_v2_28 (list_eq_cons bundle_v2_29 (list_eq_cons bundle_v2_30 (list_eq_cons bundle_v2_31 (list_eq_cons bundle_v2_32 (list_eq_cons bundle_v2_33 (list_eq_cons bundle_v2_34 (list_eq_cons bundle_v2_35 (list_eq_cons bundle_v2_36 (list_eq_cons bundle_v2_37 (list_eq_cons bundle_v2_38 (list_eq_cons bundle_v2_39 (list_eq_cons bundle_v2_40 (list_eq_cons bundle_v2_41 (list_eq_cons bundle_v2_42 (list_eq_cons bundle_v2_43 (list_eq_cons bundle_v2_44 (list_eq_cons bundle_v2_45 (list_eq_cons bundle_v2_46 (list_eq_cons bundle_v2_47 (list_eq_cons bundle_v2_48 (list_eq_cons bundle_v2_49 (list_eq_cons bundle_v2_50 (list_eq_cons bundle_v2_51 (list_eq_cons bundle_v2_52 (list_eq_cons bundle_v2_53 (list_eq_cons bundle_v2_54 (list_eq_cons bundle_v2_55 (list_eq_cons bundle_v2_56 (list_eq_cons bundle_v2_57 (list_eq_cons bundle_v2_58 (list_eq_cons bundle_v2_59 (rfl))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))
theorem bundle_v2_wrong_exact : wrongIndices bundleV2LogitsTable [1, 2, 0, 3, 0, 2, 3, 1, 0, 0, 3, 0, 2, 1, 0, 0, 1, 3, 2, 0, 2, 3, 1, 0, 0, 3, 0, 2, 1, 0, 0, 1, 3, 2, 0, 1, 2, 0, 3, 0, 3, 0, 2, 1, 0, 0, 1, 3, 2, 0, 1, 2, 0, 3, 0, 2, 3, 1, 0, 0] = [] := by
  rw [bundle_v2_logit_table]
  rfl
def bundleV1LogitsTable : List Vec := [resumeV2Logits model (visit1State model 0 false Op.ID) Op.ID, resumeV2Logits model (visit1State model 0 false Op.ID) Op.INC, resumeV2Logits model (visit1State model 0 false Op.ID) Op.DEC, resumeV2Logits model (visit1State model 0 false Op.ID) Op.ADD2, resumeV2Logits model (visit1State model 0 false Op.ID) Op.RST0, resumeV2Logits model (visit1State model 1 true Op.ID) Op.ID, resumeV2Logits model (visit1State model 1 true Op.ID) Op.INC, resumeV2Logits model (visit1State model 1 true Op.ID) Op.DEC, resumeV2Logits model (visit1State model 1 true Op.ID) Op.ADD2, resumeV2Logits model (visit1State model 1 true Op.ID) Op.RST0, resumeV2Logits model (visit1State model 2 false Op.ID) Op.ID, resumeV2Logits model (visit1State model 2 false Op.ID) Op.INC, resumeV2Logits model (visit1State model 2 false Op.ID) Op.DEC, resumeV2Logits model (visit1State model 2 false Op.ID) Op.ADD2, resumeV2Logits model (visit1State model 2 false Op.ID) Op.RST0, resumeV2Logits model (visit1State model 3 true Op.ID) Op.ID, resumeV2Logits model (visit1State model 3 true Op.ID) Op.INC, resumeV2Logits model (visit1State model 3 true Op.ID) Op.DEC, resumeV2Logits model (visit1State model 3 true Op.ID) Op.ADD2, resumeV2Logits model (visit1State model 3 true Op.ID) Op.RST0]
theorem bundle_v1_logit_table : bundleV1LogitsTable = [[289, (-214), (-43), (-55)], [(-641), 1326, 952, (-1594)], [54, 8, (-560), 415], [(-914), 944, 578, (-524)], [208, 1298, 132, (-1792)], [287, 1273, 31, (-1775)], [(-1388), 3263, 1592, (-3470)], [(-662), (-141), 836, 167], [(-2019), 1424, 2134, (-1178)], [132, 2744, (-188), (-3049)], [(-34), 2369, 86, (-2692)], [(-1727), 4300, 1640, (-4299)], [(-1083), 768, 1175, (-665)], [(-2714), 2576, 2672, (-2154)], [(-78), 3734, (-254), (-3871)], [149, 1307, 362, (-1955)], [(-1549), 3342, 1812, (-3576)], [(-488), 183, 607, (-185)], [(-1887), 1759, 1870, (-1468)], [(-524), 3242, 644, (-3588)]] := list_eq_cons bundle_v1_0 (list_eq_cons bundle_v1_1 (list_eq_cons bundle_v1_2 (list_eq_cons bundle_v1_3 (list_eq_cons bundle_v1_4 (list_eq_cons bundle_v1_5 (list_eq_cons bundle_v1_6 (list_eq_cons bundle_v1_7 (list_eq_cons bundle_v1_8 (list_eq_cons bundle_v1_9 (list_eq_cons bundle_v1_10 (list_eq_cons bundle_v1_11 (list_eq_cons bundle_v1_12 (list_eq_cons bundle_v1_13 (list_eq_cons bundle_v1_14 (list_eq_cons bundle_v1_15 (list_eq_cons bundle_v1_16 (list_eq_cons bundle_v1_17 (list_eq_cons bundle_v1_18 (list_eq_cons bundle_v1_19 (rfl))))))))))))))))))))
theorem bundle_v1_wrong_exact : wrongIndices bundleV1LogitsTable [0, 1, 3, 2, 0, 1, 2, 0, 3, 0, 2, 3, 1, 0, 0, 3, 0, 2, 1, 0] = [3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 19] := by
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
