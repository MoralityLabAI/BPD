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
-- Exact exported model SHA-256: fb177452ce8954cb3d72ca24df6455dd36db95b785690ce7a117293fa709323e
-- Exact exported transport spec SHA-256: 8cafd0623926212f6b233bd533eb6d79f6617e609053e43c0c31bfe3e7d44c9f
def block1 : Block := {
  attentionWeight := [[(-50), 9, (-4), 0, (-41), (-11), (-28), 6], [(-5), (-53), (-3), 8, 82, (-109), (-19), (-6)], [(-81), 74, (-34), (-79), 152, (-13), 37, 57], [33, (-7), (-2), (-78), (-87), (-2), (-30), (-4)], [(-42), (-19), (-5), 122, 64, (-8), 38, (-32)], [12, 28, 1, (-67), (-15), (-143), (-16), 11], [(-6), 3, 1, 27, 28, (-13), (-89), (-5)], [11, (-26), 2, 20, (-52), 85, 6, (-76)]],
  attentionBias := [3, 1, (-22), 13, (-18), 0, (-3), (-10)],
  mlpInWeight := [[(-30), (-14), 3, 66, 30, 36, (-6), (-36)], [(-6), (-5), 8, 76, (-1), 42, (-134), 4], [(-4), (-7), (-21), 32, 63, 43, (-121), 15], [(-14), (-5), (-15), 7, 62, 13, 123, 13], [2, 8, (-4), (-73), (-37), (-45), 76, 1], [(-5), 7, (-6), 94, (-22), (-38), (-14), (-17)], [(-9), (-4), 0, (-1), 4, 8, (-16), (-9)], [(-33), 53, (-8), 9, 16, 44, 37, 0], [(-31), (-10), (-15), 21, 70, (-96), 16, 3], [(-7), (-1), 0, 12, 5, 2, (-7), (-3)], [(-9), 19, 7, (-68), 75, 55, (-47), (-3)], [(-5), (-2), 4, 18, 16, 9, (-26), (-13)], [(-22), (-4), (-36), 19, 106, (-31), (-87), 23], [(-7), (-1), 24, 59, (-3), 102, (-50), 9], [(-4), 6, (-3), (-87), (-7), (-70), (-35), 0], [(-19), (-28), (-29), 51, 85, (-34), 124, 20], [8, 6, (-50), (-48), (-12), (-39), (-33), 13], [(-29), 8, (-4), 28, 37, 0, (-10), (-5)], [5, (-41), 11, 97, (-7), 69, 35, 21], [(-23), 14, 15, (-55), 75, 43, 4, 18], [(-28), 4, 11, (-86), 76, (-21), 17, 28], [15, (-36), 3, 27, 42, (-26), 24, (-4)], [(-22), (-1), 0, (-32), 80, 32, 72, 13], [29, 0, 12, 6, (-82), 80, (-6), (-6)]],
  mlpInBias := [10, (-22), (-2), (-16), (-23), (-25), (-23), (-22), (-18), (-14), (-12), (-26), (-45), (-39), (-13), (-45), 8, (-34), (-10), (-46), (-49), (-72), (-38), (-6)],
  mlpOutWeight := [[50, 16, 20, 4, 26, (-23), 13, 41, 53, (-1), (-4), 14, (-6), 63, (-4), (-54), (-17), 6, (-25), (-12), (-21), 14, 60, (-25)], [43, (-74), 86, (-55), 8, (-28), 11, (-39), 16, 13, (-59), 10, (-78), 15, 46, 103, (-19), (-2), 74, (-7), 55, 21, (-48), 8], [(-4), 49, 122, 124, 60, 11, (-8), 8, 116, 9, (-45), (-15), (-158), 88, (-92), (-117), 97, 9, (-87), (-47), (-32), 15, 62, 15], [0, (-39), (-24), (-7), 7, (-20), 11, (-1), (-20), (-10), 13, (-7), 38, (-10), 24, 7, (-9), 14, 3, 2, 9, 40, (-16), (-4)], [4, 15, 23, (-36), 17, 2, (-3), 9, (-7), (-10), (-27), 1, (-45), 15, 2, 21, 6, 4, (-14), (-29), (-2), (-7), 5, 28], [(-2), 2, 42, (-20), 27, (-1), 2, (-8), 12, (-2), (-15), 2, (-41), 11, 46, 44, (-2), 14, 11, (-29), 20, 16, (-3), (-4)], [0, (-10), 13, (-25), 4, (-1), 0, 1, (-8), 1, (-11), 1, (-18), 1, 35, 33, (-2), (-6), 6, (-12), 16, 1, (-8), 5], [10, (-102), (-56), 13, (-34), 31, 16, 37, (-19), 4, 11, 12, 63, 1, (-9), (-49), (-2), (-16), (-4), 73, (-33), (-35), 11, (-4)]],
  mlpOutBias := [(-14), (-9), (-37), 3, (-2), (-7), (-5), 7]
}
def block2 : Block := block1
def block3 : Block := block1
def model : Model := {
  scale := 64, depth := 3,
  b1 := block1, b2 := block2, b3 := block3,
  headWeight := [[(-10), (-222), (-34), 41, (-213), (-196), (-189), 66], [126, (-61), 242, (-153), 75, 5, (-86), (-87)], [(-82), 258, 26, (-11), 163, 214, 116, (-86)], [(-30), 35, (-273), 92, (-40), (-6), 143, 83]],
  headBias := [9, (-10), (-13), 15],
  tied := true
}
def mInt : List Vec := [[36, 0], [4, 61], [(-23), (-22)], [(-2), 0], [(-4), 1], [1, 1], [0, (-2)], [(-2), 5], [12, 3], [2, 37], [(-21), (-22)], [(-2), 0], [(-6), 1], [1, 0], [0, (-1)], [(-3), 3], [18, 6], [14, 36], [(-13), 4], [2, (-2)], [(-2), 1], [2, 0], [(-1), (-2)], [(-17), 8]]
def sham0Int : List Vec := [[(-3), 3], [14, 36], [2, (-2)], [18, 6], [(-2), 0], [(-13), 4], [(-2), 5], [2, 0], [(-1), (-2)], [(-2), 0], [1, 0], [(-21), (-22)], [1, 1], [(-4), 1], [4, 61], [(-2), 1], [(-17), 8], [0, (-1)], [(-23), (-22)], [2, 37], [12, 3], [36, 0], [0, (-2)], [(-6), 1]]
theorem model_well_formed : wellFormed model = true := by decide
theorem v1_0 : visit1State model 0 false Op.ID = [[47, (-25), 53, (-5), (-2), (-20), 5, (-16)], [(-19), (-21), 0, (-3), (-16), (-9), 7, (-16)], [29, 159, (-42), (-17), 31, 80, 12, (-128)], [(-7), (-12), 28, 1, (-15), (-13), 6, 44]] := rfl
theorem v1_1 : visit1State model 1 true Op.ID = [[11, 47, 49, (-6), 4, 3, 18, (-36)], [17, (-10), 21, (-1), (-5), (-8), 15, (-26)], [43, 133, (-40), (-8), 25, 66, 9, (-104)], [11, (-10), 73, (-13), 3, 3, 16, 23]] := rfl
theorem v1_2 : visit1State model 2 false Op.ID = [[(-8), 51, 50, (-9), 4, 18, 26, (-55)], [27, 8, 11, (-6), 7, 6, 22, (-38)], [45, 134, (-31), 1, 31, 56, 10, (-90)], [27, 35, 36, (-4), 9, 11, 27, 15]] := rfl
theorem v1_3 : visit1State model 3 true Op.ID = [[2, (-13), (-16), (-2), (-1), 7, 23, (-39)], [36, 25, 98, (-10), 6, (-4), 14, (-30)], [5, 157, (-95), 0, 21, 67, 13, (-100)], [(-2), 18, (-27), 11, (-13), (-3), 18, 41]] := rfl
theorem v2_0 : visit2State model 0 false Op.ID Op.ID = [[47, (-31), 67, (-7), (-2), (-25), 1, (-16)], [(-30), (-32), 51, (-13), (-15), (-14), 1, (-16)], [70, 204, (-19), (-31), 51, 122, 9, (-172)], [(-18), (-22), 37, 0, (-20), (-23), (-1), 46]] := by
  unfold visit2State
  rw [v1_0]
  rfl
theorem v2_1 : visit2State model 0 false Op.ID Op.INC = [[24, 26, 56, (-15), 25, 11, (-13), (-57)], [(-14), 21, 47, (-18), 4, 11, (-21), (-53)], [(-54), 230, (-194), 42, (-12), 64, 59, (-26)], [(-21), (-1), 63, (-17), 2, 6, (-25), (-9)]] := by
  unfold visit2State
  rw [v1_0]
  rfl
theorem v2_2 : visit2State model 3 true Op.ID Op.DEC = [[(-24), 10, 11, (-8), (-7), 11, 25, (-65)], [27, 10, 16, (-4), 8, (-16), 15, (-29)], [108, (-58), 179, (-76), 31, 39, (-87), (-243)], [(-54), 31, 37, 0, (-14), 9, 24, 4]] := by
  unfold visit2State
  rw [v1_3]
  rfl
theorem v2_3 : visit2State model 1 true Op.ID Op.ADD2 = [[42, 3, (-71), 2, 6, 0, (-4), 1], [9, 17, (-43), (-4), 8, 8, (-1), (-32)], [40, 24, 53, (-4), 6, (-14), (-26), (-54)], [(-10), (-30), (-34), (-8), (-3), 10, (-7), 26]] := by
  unfold visit2State
  rw [v1_1]
  rfl
theorem clean_0 : resumeV2Logits model (visit2State model 0 false Op.ID Op.ID) Op.ID = [365, 175, (-365), (-244)] := by
  rw [v2_0, resumeV2Logits_query_eq]
  rfl
theorem clean_1 : resumeV2Logits model (visit2State model 0 false Op.ID Op.ID) Op.INC = [(-16), 336, 74, (-414)] := by
  rw [v2_0, resumeV2Logits_query_eq]
  rfl
theorem clean_2 : resumeV2Logits model (visit2State model 0 false Op.ID Op.ID) Op.DEC = [157, (-372), (-83), 295] := by
  rw [v2_0, resumeV2Logits_query_eq]
  rfl
theorem clean_3 : resumeV2Logits model (visit2State model 0 false Op.ID Op.ID) Op.ADD2 = [(-269), (-169), 300, 151] := by
  rw [v2_0, resumeV2Logits_query_eq]
  rfl
theorem clean_4 : resumeV2Logits model (visit2State model 0 false Op.ID Op.ID) Op.RST0 = [553, (-184), (-449), 67] := by
  rw [v2_0, resumeV2Logits_query_eq]
  rfl
theorem clean_5 : resumeV2Logits model (visit2State model 0 false Op.ID Op.INC) Op.ID = [(-94), 275, 57, (-284)] := by
  rw [v2_1, resumeV2Logits_query_eq]
  rfl
theorem clean_6 : resumeV2Logits model (visit2State model 0 false Op.ID Op.INC) Op.INC = [(-151), (-42), 217, (-13)] := by
  rw [v2_1, resumeV2Logits_query_eq]
  rfl
theorem clean_7 : resumeV2Logits model (visit2State model 0 false Op.ID Op.INC) Op.DEC = [149, 10, (-150), (-31)] := by
  rw [v2_1, resumeV2Logits_query_eq]
  rfl
theorem clean_8 : resumeV2Logits model (visit2State model 0 false Op.ID Op.INC) Op.ADD2 = [106, (-179), (-84), 177] := by
  rw [v2_1, resumeV2Logits_query_eq]
  rfl
theorem clean_9 : resumeV2Logits model (visit2State model 0 false Op.ID Op.INC) Op.RST0 = [416, (-244), (-355), 168] := by
  rw [v2_1, resumeV2Logits_query_eq]
  rfl
theorem clean_10 : resumeV2Logits model (visit2State model 3 true Op.ID Op.DEC) Op.ID = [(-312), (-82), 366, 21] := by
  rw [v2_2, resumeV2Logits_query_eq]
  rfl
theorem clean_11 : resumeV2Logits model (visit2State model 3 true Op.ID Op.DEC) Op.INC = [50, (-412), 72, 323] := by
  rw [v2_2, resumeV2Logits_query_eq]
  rfl
theorem clean_12 : resumeV2Logits model (visit2State model 3 true Op.ID Op.DEC) Op.DEC = [29, 286, (-41), (-335)] := by
  rw [v2_2, resumeV2Logits_query_eq]
  rfl
theorem clean_13 : resumeV2Logits model (visit2State model 3 true Op.ID Op.DEC) Op.ADD2 = [529, (-44), (-592), 75] := by
  rw [v2_2, resumeV2Logits_query_eq]
  rfl
theorem clean_14 : resumeV2Logits model (visit2State model 3 true Op.ID Op.DEC) Op.RST0 = [222, (-54), (-164), (-43)] := by
  rw [v2_2, resumeV2Logits_query_eq]
  rfl
theorem clean_15 : resumeV2Logits model (visit2State model 1 true Op.ID Op.ADD2) Op.ID = [122, (-223), (-108), 213] := by
  rw [v2_3, resumeV2Logits_query_eq]
  rfl
theorem clean_16 : resumeV2Logits model (visit2State model 1 true Op.ID Op.ADD2) Op.INC = [155, 72, (-131), (-105)] := by
  rw [v2_3, resumeV2Logits_query_eq]
  rfl
theorem clean_17 : resumeV2Logits model (visit2State model 1 true Op.ID Op.ADD2) Op.DEC = [(-28), (-33), 82, (-32)] := by
  rw [v2_3, resumeV2Logits_query_eq]
  rfl
theorem clean_18 : resumeV2Logits model (visit2State model 1 true Op.ID Op.ADD2) Op.ADD2 = [(-180), 228, 189, (-245)] := by
  rw [v2_3, resumeV2Logits_query_eq]
  rfl
theorem clean_19 : resumeV2Logits model (visit2State model 1 true Op.ID Op.ADD2) Op.RST0 = [393, 129, (-365), (-207)] := by
  rw [v2_3, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_0 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [[39, (-37), 65, (-7), (-5), (-28), (-1), (-10)], [(-34), (-38), 51, (-13), (-19), (-17), (-2), (-10)], [72, 204, (-13), (-36), 54, 125, 8, (-180)], [(-7), (-32), 57, (-3), (-19), (-28), (-5), 51]] := by
  rw [v1_0, v1_1]
  rfl
theorem v1p_0 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID = [372, 135, (-376), (-195)] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_0, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_1 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [[23, 19, 67, (-19), 24, 12, (-15), (-67)], [(-17), 15, 53, (-21), 3, 12, (-24), (-60)], [(-58), 231, (-207), 44, (-14), 65, 59, (-21)], [(-12), (-1), 72, (-19), 6, 7, (-25), (-17)]] := by
  rw [v1_0, v1_1]
  rfl
theorem v1p_1 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC = [(-141), (-42), 199, (-2)] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_1, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_2 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [[29, (-53), 41, (-3), (-11), (-31), (-3), (-8)], [(-32), (-54), 60, (-15), (-22), (-22), (-6), (-8)], [83, 229, 24, (-48), 63, 139, 13, (-201)], [(-8), (-10), 49, 0, (-19), (-30), (-4), 55]] := by
  rw [v1_0, v1_2]
  rfl
theorem v1p_2 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID = [345, 139, (-342), (-213)] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_2, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_3 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [[29, 0, 63, (-20), 17, 8, (-20), (-71)], [(-17), 16, 76, (-30), 10, 18, (-22), (-78)], [(-67), 232, (-237), 48, (-23), 65, 61, (-18)], [2, 48, 116, (-29), 12, 16, (-22), (-32)]] := by
  rw [v1_0, v1_2]
  rfl
theorem v1p_3 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC = [61, (-296), 16, 251] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_3, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_4 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [[41, (-41), 47, (-4), (-5), (-28), 0, (-14)], [(-26), (-41), 63, (-16), (-16), (-16), (-2), (-16)], [82, 220, 9, (-40), 60, 131, 11, (-190)], [(-12), (-10), 76, (-6), (-16), (-25), (-4), 46]] := by
  rw [v1_0, v1_3]
  rfl
theorem v1p_4 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID = [288, 3, (-266), (-74)] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_4, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_5 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [[28, 12, 55, (-17), 22, 10, (-15), (-63)], [(-16), 20, 55, (-23), 9, 15, (-20), (-65)], [(-58), 228, (-209), 45, (-17), 63, 59, (-24)], [(-21), 31, 75, (-20), 8, 12, (-21), (-19)]] := by
  rw [v1_0, v1_3]
  rfl
theorem v1p_5 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC = [(-142), (-302), 247, 235] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_5, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_6 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [[20, 42, 64, (-12), 12, 2, 16, (-39)], [28, (-6), 84, (-13), 3, (-1), 15, (-38)], [52, 128, (-37), (-25), 30, 88, (-9), (-149)], [(-2), 20, 55, (-13), 7, 17, 24, 3]] := by
  rw [v1_1, v1_0]
  rfl
theorem v1p_6 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID = [(-206), 192, 186, (-205)] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_6, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_7 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [[(-17), 35, (-26), (-7), 9, 11, (-9), (-42)], [2, 10, 28, (-14), 11, 11, (-9), (-39)], [(-60), 209, (-114), 25, (-6), 53, 49, (-48)], [(-38), 12, (-32), (-7), (-2), 24, (-3), 7]] := by
  rw [v1_1, v1_0]
  rfl
theorem v1p_7 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC = [63, (-188), (-2), 146] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_7, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_8 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [[2, 21, 33, (-7), 2, (-5), 11, (-31)], [18, (-37), 75, (-11), (-7), (-11), 6, (-28)], [72, 140, 30, (-43), 40, 103, (-10), (-177)], [9, 11, 30, (-7), 4, 0, 15, 28]] := by
  rw [v1_1, v1_2]
  rfl
theorem v1p_8 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID = [(-28), 60, 2, (-66)] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_8, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_9 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [[(-13), 34, (-25), (-7), 5, 10, (-13), (-42)], [(-3), 19, 41, (-18), 16, 17, (-8), (-50)], [(-68), 209, (-156), 32, (-15), 54, 49, (-38)], [(-10), 24, (-4), (-12), 4, 20, (-10), 8]] := by
  rw [v1_1, v1_2]
  rfl
theorem v1p_9 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC = [(-66), (-131), 113, 103] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_9, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_10 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [[15, 33, 48, (-9), 9, 0, 15, (-36)], [30, (-22), 87, (-13), 0, (-5), 11, (-34)], [65, 133, (-6), (-32), 35, 93, (-9), (-159)], [(-1), 32, 50, (-11), 7, 14, 23, 8]] := by
  rw [v1_1, v1_3]
  rfl
theorem v1p_10 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID = [(-226), 231, 205, (-251)] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_10, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_11 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [[(-16), 29, (-36), (-6), 7, 9, (-10), (-40)], [1, 14, 31, (-17), 15, 15, (-7), (-45)], [(-59), 206, (-126), 28, (-9), 52, 49, (-45)], [(-44), 30, (-41), (-7), 0, 23, (-3), 9]] := by
  rw [v1_1, v1_3]
  rfl
theorem v1p_11 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC = [71, (-363), 21, 306] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_11, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_12 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [[14, 85, 75, (-15), 20, 29, 35, (-71)], [31, 30, (-11), 0, 9, 16, 32, (-40)], [35, 68, (-39), (-16), 15, 53, (-27), (-118)], [(-29), 66, (-49), 10, (-6), 35, 44, (-17)]] := by
  rw [v1_2, v1_0]
  rfl
theorem v1p_12 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID = [(-371), (-376), 481, 302] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_12, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_13 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [[(-33), 36, (-102), 4, (-16), 9, (-3), (-27)], [15, (-11), (-49), 0, (-6), 8, (-7), (-26)], [(-42), 144, (-90), 28, (-12), 21, 31, (-26)], [(-8), (-13), (-63), 6, (-24), 6, (-7), 37]] := by
  rw [v1_2, v1_0]
  rfl
theorem v1p_13 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC = [374, 289, (-392), (-312)] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_13, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_14 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [[10, 77, 75, (-15), 17, 26, 31, (-66)], [29, 17, (-6), 0, 5, 11, 27, (-34)], [38, 65, (-28), (-20), 14, 55, (-29), (-124)], [(-14), 50, (-42), 7, (-2), 27, 39, (-7)]] := by
  rw [v1_2, v1_1]
  rfl
theorem v1p_14 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID = [(-310), (-379), 397, 328] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_14, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_15 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [[(-32), 37, (-87), 2, (-13), 11, (-4), (-31)], [13, (-12), (-42), 0, (-6), 8, (-10), (-23)], [(-47), 150, (-102), 29, (-13), 24, 31, (-25)], [(-5), (-5), (-49), 5, (-13), 11, (-5), 25]] := by
  rw [v1_2, v1_1]
  rfl
theorem v1p_15 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC = [296, 179, (-319), (-193)] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_15, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_16 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [[10, 77, 69, (-16), 20, 29, 33, (-71)], [34, 18, 18, (-7), 11, 15, 28, (-41)], [47, 72, (-20), (-22), 18, 59, (-26), (-128)], [(-15), 70, (-11), 4, 0, 29, 39, (-11)]] := by
  rw [v1_2, v1_3]
  rfl
theorem v1p_16 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID = [(-477), (-144), 539, 95] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_16, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_17 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [[(-32), 38, (-89), (-1), (-9), 13, (-1), (-35)], [12, (-13), (-39), (-4), (-1), 11, (-7), (-31)], [(-42), 155, (-91), 25, (-8), 27, 35, (-32)], [(-19), 9, (-73), 7, (-21), 7, (-5), 35]] := by
  rw [v1_2, v1_3]
  rfl
theorem v1p_17 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC = [308, 89, (-301), (-131)] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_17, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_18 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [[(-14), 4, (-12), (-4), (-2), 8, 21, (-52)], [55, 47, 70, (-9), 18, 4, 21, (-36)], [44, 118, (-54), (-18), 27, 80, (-14), (-143)], [(-37), 14, (-58), 16, (-26), 0, 18, 30]] := by
  rw [v1_3, v1_0]
  rfl
theorem v1p_18 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID = [120, (-490), (-30), 415] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_18, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_19 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [[14, (-13), 4, (-11), 1, 2, (-17), (-33)], [12, 34, (-28), (-2), 13, 11, (-4), (-40)], [(-52), 191, (-121), 31, (-9), 42, 42, (-42)], [(-8), (-17), 16, 3, (-19), (-5), (-24), 44]] := by
  rw [v1_3, v1_0]
  rfl
theorem v1p_19 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC = [113, 389, (-99), (-433)] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_19, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_20 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [[(-20), (-2), (-18), (-2), (-6), 4, 18, (-47)], [50, 38, 69, (-8), 14, (-1), 16, (-30)], [43, 117, (-51), (-22), 25, 82, (-16), (-149)], [(-29), 10, (-52), 13, (-22), (-3), 16, 35]] := by
  rw [v1_3, v1_1]
  rfl
theorem v1p_20 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID = [105, (-428), (-31), 364] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_20, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_21 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [[14, (-8), 14, (-12), 1, 2, (-20), (-34)], [11, 32, (-15), (-4), 14, 10, (-8), (-38)], [(-58), 197, (-131), 32, (-12), 45, 42, (-38)], [3, (-27), 32, 2, (-19), (-9), (-28), 46]] := by
  rw [v1_3, v1_1]
  rfl
theorem v1p_21 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC = [70, 462, (-62), (-499)] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_21, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_22 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [[(-17), (-4), 0, (-8), 0, 7, 19, (-53)], [40, 23, 45, (-5), 8, (-4), 15, (-28)], [54, 122, (-32), (-30), 28, 90, (-14), (-162)], [(-8), 1, (-2), 8, (-19), (-17), 7, 50]] := by
  rw [v1_3, v1_2]
  rfl
theorem v1p_22 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID = [273, (-119), (-278), 88] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_22, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_23 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [[7, (-1), 24, (-17), 8, 10, (-16), (-44)], [0, 15, (-40), 0, 9, 7, (-10), (-33)], [(-61), 208, (-138), 29, (-10), 52, 46, (-43)], [(-5), 14, 35, (-2), (-7), (-3), (-23), 36]] := by
  rw [v1_3, v1_2]
  rfl
theorem v1p_23 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC = [(-143), 147, 172, (-191)] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_23, resumeV2Logits_query_eq]
  rfl
theorem sham_dose_0 : let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); l2Sq (transportDelta model.scale sham0Int d.1 d.2) = l2Sq (transportDelta model.scale mInt d.1 d.2) := by
  rw [v1_0, v1_1]
  rfl
theorem raw_st_0 : addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2) = [[47, (-31), 67, (-7), (-2), (-25), 1, (-16)], [(-30), (-32), 51, (-13), (-15), (-14), 1, (-16)], [70, 204, (-19), (-31), 51, 122, 9, (-172)], [0, (-20), 37, 0, (-20), (-23), (-1), 46]] := by
  rw [v2_0, v1_0, v1_1]
  rfl
theorem trans_st_0 : addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2) = [[57, (-28), 59, (-8), (-4), (-25), 0, (-17)], [(-27), (-31), 44, (-14), (-17), (-14), 0, (-17)], [70, 204, (-19), (-31), 51, 122, 9, (-172)], [(-13), (-17), 33, 0, (-21), (-23), (-2), 41]] := by
  rw [v2_0, v1_0, v1_1]
  rfl
theorem sham_st_0 : addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2) = [[46, (-26), 67, (-2), (-3), (-29), 0, (-16)], [(-31), (-33), 51, (-20), (-15), (-16), 4, (-17)], [70, 204, (-19), (-31), 51, 122, 9, (-172)], [(-23), (-23), 29, 1, (-17), (-13), (-2), 44]] := by
  rw [v2_0, v1_0, v1_1]
  rfl
theorem raw_0 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [376, 212, (-390), (-272)] := by
  rw [raw_st_0, resumeV2Logits_query_eq]
  rfl
theorem trans_0 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID = [429, 183, (-417), (-269)] := by
  rw [trans_st_0, resumeV2Logits_query_eq]
  rfl
theorem sham_0 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID = [342, 151, (-328), (-227)] := by
  rw [sham_st_0, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_0 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 0 false Op.ID Op.INC)) Op.ID = [(-94), 275, 57, (-284)] := by
  have h := clean_5
  rw [v2_0, v2_1, upstream_bundle_matches_donor]
  rw [v2_1] at h
  exact h
theorem raw_1 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [(-72), 521, 107, (-585)] := by
  rw [raw_st_0, resumeV2Logits_query_eq]
  rfl
theorem trans_1 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC = [(-57), 584, 108, (-662)] := by
  rw [trans_st_0, resumeV2Logits_query_eq]
  rfl
theorem sham_1 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC = [(-74), 500, 127, (-571)] := by
  rw [sham_st_0, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_1 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 0 false Op.ID Op.INC)) Op.INC = [(-151), (-42), 217, (-13)] := by
  have h := clean_6
  rw [v2_0, v2_1, upstream_bundle_matches_donor]
  rw [v2_1] at h
  exact h
theorem raw_2 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.DEC = [153, (-402), (-84), 334] := by
  rw [raw_st_0, resumeV2Logits_query_eq]
  rfl
theorem trans_2 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC = [171, (-479), (-83), 398] := by
  rw [trans_st_0, resumeV2Logits_query_eq]
  rfl
theorem sham_2 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC = [130, (-465), (-40), 385] := by
  rw [sham_st_0, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_2 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 0 false Op.ID Op.INC)) Op.DEC = [149, 10, (-150), (-31)] := by
  have h := clean_7
  rw [v2_0, v2_1, upstream_bundle_matches_donor]
  rw [v2_1] at h
  exact h
theorem raw_3 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2 = [(-352), (-105), 381, 94] := by
  rw [raw_st_0, resumeV2Logits_query_eq]
  rfl
theorem trans_3 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2 = [(-366), (-90), 392, 85] := by
  rw [trans_st_0, resumeV2Logits_query_eq]
  rfl
theorem sham_3 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2 = [(-530), 41, 527, (-22)] := by
  rw [sham_st_0, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_3 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 0 false Op.ID Op.INC)) Op.ADD2 = [106, (-179), (-84), 177] := by
  have h := clean_8
  rw [v2_0, v2_1, upstream_bundle_matches_donor]
  rw [v2_1] at h
  exact h
theorem raw_4 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.RST0 = [521, (-184), (-422), 75] := by
  rw [raw_st_0, resumeV2Logits_query_eq]
  rfl
theorem trans_4 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0 = [525, (-212), (-401), 86] := by
  rw [trans_st_0, resumeV2Logits_query_eq]
  rfl
theorem sham_4 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0 = [411, (-151), (-293), 36] := by
  rw [sham_st_0, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_4 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 0 false Op.ID Op.INC)) Op.RST0 = [416, (-244), (-355), 168] := by
  have h := clean_9
  rw [v2_0, v2_1, upstream_bundle_matches_donor]
  rw [v2_1] at h
  exact h
theorem sham_dose_1 : let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); l2Sq (transportDelta model.scale sham0Int d.1 d.2) = l2Sq (transportDelta model.scale mInt d.1 d.2) := by
  rw [v1_0, v1_2]
  rfl
theorem raw_st_1 : addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2) = [[47, (-31), 67, (-7), (-2), (-25), 1, (-16)], [(-30), (-32), 51, (-13), (-15), (-14), 1, (-16)], [70, 204, (-19), (-31), 51, 122, 9, (-172)], [16, 25, 37, 0, (-20), (-23), (-1), 46]] := by
  rw [v2_0, v1_0, v1_2]
  rfl
theorem trans_st_1 : addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2) = [[66, 15, 38, (-9), (-4), (-24), (-1), (-14)], [(-22), (-4), 23, (-15), (-18), (-14), 0, (-16)], [70, 204, (-19), (-31), 51, 122, 9, (-172)], [(-5), 11, 33, (-1), (-21), (-22), (-3), 42]] := by
  rw [v2_0, v1_0, v1_2]
  rfl
theorem sham_st_1 : addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2) = [[47, 2, 66, 6, (-4), (-29), 3, (-15)], [(-32), (-34), 51, (-41), (-14), (-16), 47, (-17)], [70, 204, (-19), (-31), 51, 122, 9, (-172)], [(-22), (-23), 8, 28, (-12), (-4), (-3), 43]] := by
  rw [v2_0, v1_0, v1_2]
  rfl
theorem raw_5 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [340, (-32), (-318), (-42)] := by
  rw [raw_st_1, resumeV2Logits_query_eq]
  rfl
theorem trans_5 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID = [511, (-115), (-456), 18] := by
  rw [trans_st_1, resumeV2Logits_query_eq]
  rfl
theorem sham_5 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID = [360, 318, (-341), (-373)] := by
  rw [sham_st_1, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_5 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 3 true Op.ID Op.DEC)) Op.ID = [(-312), (-82), 366, 21] := by
  have h := clean_10
  rw [v2_0, v2_2, upstream_bundle_matches_donor]
  rw [v2_2] at h
  exact h
theorem raw_6 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [(-231), 591, 269, (-658)] := by
  rw [raw_st_1, resumeV2Logits_query_eq]
  rfl
theorem trans_6 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC = [(-113), 631, 164, (-696)] := by
  rw [trans_st_1, resumeV2Logits_query_eq]
  rfl
theorem sham_6 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC = [44, 842, (-48), (-834)] := by
  rw [sham_st_1, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_6 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 3 true Op.ID Op.DEC)) Op.INC = [50, (-412), 72, 323] := by
  have h := clean_11
  rw [v2_0, v2_2, upstream_bundle_matches_donor]
  rw [v2_2] at h
  exact h
theorem raw_7 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.DEC = [10, (-314), 10, 286] := by
  rw [raw_st_1, resumeV2Logits_query_eq]
  rfl
theorem trans_7 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC = [(-47), (-663), 165, 584] := by
  rw [trans_st_1, resumeV2Logits_query_eq]
  rfl
theorem sham_7 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC = [(-436), (-463), 563, 386] := by
  rw [sham_st_1, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_7 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 3 true Op.ID Op.DEC)) Op.DEC = [29, 286, (-41), (-335)] := by
  have h := clean_12
  rw [v2_0, v2_2, upstream_bundle_matches_donor]
  rw [v2_2] at h
  exact h
theorem raw_8 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2 = [(-322), 22, 297, (-3)] := by
  rw [raw_st_1, resumeV2Logits_query_eq]
  rfl
theorem trans_8 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2 = [(-437), (-32), 437, 66] := by
  rw [trans_st_1, resumeV2Logits_query_eq]
  rfl
theorem sham_8 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2 = [(-1076), 855, 1010, (-766)] := by
  rw [sham_st_1, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_8 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 3 true Op.ID Op.DEC)) Op.ADD2 = [529, (-44), (-592), 75] := by
  have h := clean_13
  rw [v2_0, v2_2, upstream_bundle_matches_donor]
  rw [v2_2] at h
  exact h
theorem raw_9 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.RST0 = [400, (-58), (-317), (-47)] := by
  rw [raw_st_1, resumeV2Logits_query_eq]
  rfl
theorem trans_9 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0 = [379, (-201), (-235), 80] := by
  rw [trans_st_1, resumeV2Logits_query_eq]
  rfl
theorem sham_9 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0 = [19, 489, 58, (-547)] := by
  rw [sham_st_1, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_9 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 3 true Op.ID Op.DEC)) Op.RST0 = [222, (-54), (-164), (-43)] := by
  have h := clean_14
  rw [v2_0, v2_2, upstream_bundle_matches_donor]
  rw [v2_2] at h
  exact h
theorem sham_dose_2 : let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); l2Sq (transportDelta model.scale sham0Int d.1 d.2) = l2Sq (transportDelta model.scale mInt d.1 d.2) := by
  rw [v1_0, v1_3]
  rfl
theorem raw_st_2 : addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2) = [[47, (-31), 67, (-7), (-2), (-25), 1, (-16)], [(-30), (-32), 51, (-13), (-15), (-14), 1, (-16)], [70, 204, (-19), (-31), 51, 122, 9, (-172)], [(-13), 8, 37, 0, (-20), (-23), (-1), 46]] := by
  rw [v2_0, v1_0, v1_3]
  rfl
theorem trans_st_2 : addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2) = [[49, (-3), 54, (-8), (-2), (-25), 0, (-14)], [(-28), (-15), 39, (-14), (-15), (-14), 0, (-15)], [70, 204, (-19), (-31), 51, 122, 9, (-172)], [(-14), (-5), 37, (-1), (-20), (-23), (-3), 48]] := by
  rw [v2_0, v1_0, v1_3]
  rfl
theorem sham_st_2 : addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2) = [[48, (-14), 66, (-3), (-3), (-25), 3, (-16)], [(-32), (-33), 51, (-25), (-15), (-14), 29, (-16)], [70, 204, (-19), (-31), 51, 122, 9, (-172)], [(-16), (-23), 24, 17, (-18), (-21), (-2), 46]] := by
  rw [v2_0, v1_0, v1_3]
  rfl
theorem raw_10 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [263, 98, (-243), (-179)] := by
  rw [raw_st_2, resumeV2Logits_query_eq]
  rfl
theorem trans_10 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID = [398, (-9), (-372), (-68)] := by
  rw [trans_st_2, resumeV2Logits_query_eq]
  rfl
theorem sham_10 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID = [447, 179, (-440), (-252)] := by
  rw [sham_st_2, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_10 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 1 true Op.ID Op.ADD2)) Op.ID = [122, (-223), (-108), 213] := by
  have h := clean_15
  rw [v2_0, v2_3, upstream_bundle_matches_donor]
  rw [v2_3] at h
  exact h
theorem raw_11 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [(-219), 481, 281, (-566)] := by
  rw [raw_st_2, resumeV2Logits_query_eq]
  rfl
theorem trans_11 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC = [(-127), 556, 174, (-624)] := by
  rw [trans_st_2, resumeV2Logits_query_eq]
  rfl
theorem sham_11 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC = [132, 693, (-112), (-736)] := by
  rw [sham_st_2, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_11 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 1 true Op.ID Op.ADD2)) Op.INC = [155, 72, (-131), (-105)] := by
  have h := clean_16
  rw [v2_0, v2_3, upstream_bundle_matches_donor]
  rw [v2_3] at h
  exact h
theorem raw_12 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.DEC = [134, (-260), (-106), 213] := by
  rw [raw_st_2, resumeV2Logits_query_eq]
  rfl
theorem trans_12 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC = [17, (-534), 69, 472] := by
  rw [trans_st_2, resumeV2Logits_query_eq]
  rfl
theorem sham_12 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC = [80, (-625), 38, 538] := by
  rw [sham_st_2, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_12 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 1 true Op.ID Op.ADD2)) Op.DEC = [(-28), (-33), 82, (-32)] := by
  have h := clean_17
  rw [v2_0, v2_3, upstream_bundle_matches_donor]
  rw [v2_3] at h
  exact h
theorem raw_13 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2 = [(-265), (-67), 254, 75] := by
  rw [raw_st_2, resumeV2Logits_query_eq]
  rfl
theorem trans_13 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2 = [(-359), (-79), 365, 94] := by
  rw [trans_st_2, resumeV2Logits_query_eq]
  rfl
theorem sham_13 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2 = [(-647), 397, 643, (-379)] := by
  rw [sham_st_2, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_13 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 1 true Op.ID Op.ADD2)) Op.ADD2 = [(-180), 228, 189, (-245)] := by
  have h := clean_18
  rw [v2_0, v2_3, upstream_bundle_matches_donor]
  rw [v2_3] at h
  exact h
theorem raw_14 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.RST0 = [467, (-142), (-363), 18] := by
  rw [raw_st_2, resumeV2Logits_query_eq]
  rfl
theorem trans_14 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0 = [428, (-222), (-303), 105] := by
  rw [trans_st_2, resumeV2Logits_query_eq]
  rfl
theorem sham_14 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0 = [330, 263, (-245), (-360)] := by
  rw [sham_st_2, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_14 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 1 true Op.ID Op.ADD2)) Op.RST0 = [393, 129, (-365), (-207)] := by
  have h := clean_19
  rw [v2_0, v2_3, upstream_bundle_matches_donor]
  rw [v2_3] at h
  exact h
theorem sham_dose_3 : let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); l2Sq (transportDelta model.scale sham0Int d.1 d.2) = l2Sq (transportDelta model.scale mInt d.1 d.2) := by
  rw [v1_1, v1_0]
  rfl
theorem raw_st_3 : addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2) = [[24, 26, 56, (-15), 25, 11, (-13), (-57)], [(-14), 21, 47, (-18), 4, 11, (-21), (-53)], [(-54), 230, (-194), 42, (-12), 64, 59, (-26)], [(-39), (-3), 63, (-17), 2, 6, (-25), (-9)]] := by
  rw [v2_1, v1_1, v1_0]
  rfl
theorem trans_st_3 : addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2) = [[13, 22, 63, (-15), 26, 10, (-13), (-57)], [(-18), 19, 53, (-18), 5, 10, (-21), (-53)], [(-54), 230, (-194), 42, (-12), 64, 59, (-26)], [(-27), (-7), 66, (-18), 2, 5, (-25), (-5)]] := by
  rw [v2_1, v1_1, v1_0]
  rfl
theorem sham_st_3 : addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2) = [[24, 20, 55, (-21), 25, 14, (-13), (-58)], [(-14), 21, 46, (-12), 3, 12, (-25), (-53)], [(-54), 230, (-194), 42, (-12), 64, 59, (-26)], [(-17), (-1), 70, (-19), (-2), (-5), (-25), (-8)]] := by
  rw [v2_1, v1_1, v1_0]
  rfl
theorem raw_15 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [(-204), 263, 190, (-288)] := by
  rw [raw_st_3, resumeV2Logits_query_eq]
  rfl
theorem trans_15 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID = [(-227), 256, 198, (-265)] := by
  rw [trans_st_3, resumeV2Logits_query_eq]
  rfl
theorem sham_15 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID = [(-120), 295, 76, (-300)] := by
  rw [sham_st_3, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_15 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 0 false Op.ID Op.ID)) Op.ID = [365, 175, (-365), (-244)] := by
  have h := clean_0
  rw [v2_1, v2_0, upstream_bundle_matches_donor]
  rw [v2_0] at h
  exact h
theorem raw_16 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [(-149), (-142), 240, 75] := by
  rw [raw_st_3, resumeV2Logits_query_eq]
  rfl
theorem trans_16 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC = [(-177), (-133), 253, 81] := by
  rw [trans_st_3, resumeV2Logits_query_eq]
  rfl
theorem sham_16 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC = [(-106), (-76), 163, 28] := by
  rw [sham_st_3, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_16 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 0 false Op.ID Op.ID)) Op.INC = [(-16), 336, 74, (-414)] := by
  have h := clean_1
  rw [v2_1, v2_0, upstream_bundle_matches_donor]
  rw [v2_0] at h
  exact h
theorem raw_17 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.DEC = [176, 46, (-164), (-89)] := by
  rw [raw_st_3, resumeV2Logits_query_eq]
  rfl
theorem trans_17 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC = [151, 89, (-158), (-115)] := by
  rw [trans_st_3, resumeV2Logits_query_eq]
  rfl
theorem sham_17 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC = [104, 46, (-115), (-62)] := by
  rw [sham_st_3, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_17 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 0 false Op.ID Op.ID)) Op.DEC = [157, (-372), (-83), 295] := by
  have h := clean_2
  rw [v2_1, v2_0, upstream_bundle_matches_donor]
  rw [v2_0] at h
  exact h
theorem raw_18 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2 = [171, (-196), (-149), 192] := by
  rw [raw_st_3, resumeV2Logits_query_eq]
  rfl
theorem trans_18 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2 = [174, (-181), (-156), 180] := by
  rw [trans_st_3, resumeV2Logits_query_eq]
  rfl
theorem sham_18 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2 = [34, (-147), (-6), 135] := by
  rw [sham_st_3, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_18 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 0 false Op.ID Op.ID)) Op.ADD2 = [(-269), (-169), 300, 151] := by
  have h := clean_3
  rw [v2_1, v2_0, upstream_bundle_matches_donor]
  rw [v2_0] at h
  exact h
theorem raw_19 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.RST0 = [360, (-213), (-293), 130] := by
  rw [raw_st_3, resumeV2Logits_query_eq]
  rfl
theorem trans_19 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0 = [351, (-237), (-295), 169] := by
  rw [trans_st_3, resumeV2Logits_query_eq]
  rfl
theorem sham_19 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0 = [401, (-241), (-344), 168] := by
  rw [sham_st_3, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_19 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 0 false Op.ID Op.ID)) Op.RST0 = [553, (-184), (-449), 67] := by
  have h := clean_4
  rw [v2_1, v2_0, upstream_bundle_matches_donor]
  rw [v2_0] at h
  exact h
theorem sham_dose_4 : let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); l2Sq (transportDelta model.scale sham0Int d.1 d.2) = l2Sq (transportDelta model.scale mInt d.1 d.2) := by
  rw [v1_1, v1_2]
  rfl
theorem raw_st_4 : addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2) = [[24, 26, 56, (-15), 25, 11, (-13), (-57)], [(-14), 21, 47, (-18), 4, 11, (-21), (-53)], [(-54), 230, (-194), 42, (-12), 64, 59, (-26)], [(-5), 44, 63, (-17), 2, 6, (-25), (-9)]] := by
  rw [v2_1, v1_1, v1_2]
  rfl
theorem trans_st_4 : addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2) = [[33, 69, 34, (-16), 24, 11, (-15), (-54)], [(-9), 47, 26, (-19), 3, 11, (-22), (-52)], [(-54), 230, (-194), 42, (-12), 64, 59, (-26)], [(-13), 27, 62, (-18), 2, 6, (-27), (-8)]] := by
  rw [v2_1, v1_1, v1_2]
  rfl
theorem sham_st_4 : addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2) = [[25, 54, 55, (-7), 24, 10, (-10), (-57)], [(-16), 20, 47, (-39), 4, 10, 22, (-53)], [(-54), 230, (-194), 42, (-12), 64, 59, (-26)], [(-20), (-2), 41, 9, 7, 15, (-27), (-10)]] := by
  rw [v2_1, v1_1, v1_2]
  rfl
theorem raw_20 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [(-134), 50, 126, (-65)] := by
  rw [raw_st_4, resumeV2Logits_query_eq]
  rfl
theorem trans_20 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID = [75, (-132), (-59), 109] := by
  rw [trans_st_4, resumeV2Logits_query_eq]
  rfl
theorem sham_20 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID = [282, 218, (-310), (-235)] := by
  rw [sham_st_4, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_20 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 3 true Op.ID Op.DEC)) Op.ID = [(-312), (-82), 366, 21] := by
  have h := clean_10
  rw [v2_1, v2_2, upstream_bundle_matches_donor]
  rw [v2_2] at h
  exact h
theorem raw_21 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [(-91), (-159), 164, 108] := by
  rw [raw_st_4, resumeV2Logits_query_eq]
  rfl
theorem trans_21 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC = [75, (-63), (-12), 28] := by
  rw [trans_st_4, resumeV2Logits_query_eq]
  rfl
theorem sham_21 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC = [125, 533, (-128), (-513)] := by
  rw [sham_st_4, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_21 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 3 true Op.ID Op.DEC)) Op.INC = [50, (-412), 72, 323] := by
  have h := clean_11
  rw [v2_1, v2_2, upstream_bundle_matches_donor]
  rw [v2_2] at h
  exact h
theorem raw_22 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.DEC = [(-77), (-50), 70, 50] := by
  rw [raw_st_4, resumeV2Logits_query_eq]
  rfl
theorem trans_22 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC = [(-59), (-53), 76, 28] := by
  rw [trans_st_4, resumeV2Logits_query_eq]
  rfl
theorem sham_22 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC = [102, (-218), (-83), 204] := by
  rw [sham_st_4, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_22 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 3 true Op.ID Op.DEC)) Op.DEC = [29, 286, (-41), (-335)] := by
  have h := clean_12
  rw [v2_1, v2_2, upstream_bundle_matches_donor]
  rw [v2_2] at h
  exact h
theorem raw_23 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2 = [47, (-113), (-49), 123] := by
  rw [raw_st_4, resumeV2Logits_query_eq]
  rfl
theorem trans_23 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2 = [(-99), 129, 85, (-126)] := by
  rw [trans_st_4, resumeV2Logits_query_eq]
  rfl
theorem sham_23 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2 = [(-459), 592, 414, (-542)] := by
  rw [sham_st_4, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_23 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 3 true Op.ID Op.DEC)) Op.ADD2 = [529, (-44), (-592), 75] := by
  have h := clean_13
  rw [v2_1, v2_2, upstream_bundle_matches_donor]
  rw [v2_2] at h
  exact h
theorem raw_24 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.RST0 = [278, (-193), (-212), 112] := by
  rw [raw_st_4, resumeV2Logits_query_eq]
  rfl
theorem trans_24 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0 = [336, (-59), (-260), (-31)] := by
  rw [trans_st_4, resumeV2Logits_query_eq]
  rfl
theorem sham_24 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0 = [173, 580, (-158), (-614)] := by
  rw [sham_st_4, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_24 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 3 true Op.ID Op.DEC)) Op.RST0 = [222, (-54), (-164), (-43)] := by
  have h := clean_14
  rw [v2_1, v2_2, upstream_bundle_matches_donor]
  rw [v2_2] at h
  exact h
theorem sham_dose_5 : let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); l2Sq (transportDelta model.scale sham0Int d.1 d.2) = l2Sq (transportDelta model.scale mInt d.1 d.2) := by
  rw [v1_1, v1_3]
  rfl
theorem raw_st_5 : addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2) = [[24, 26, 56, (-15), 25, 11, (-13), (-57)], [(-14), 21, 47, (-18), 4, 11, (-21), (-53)], [(-54), 230, (-194), 42, (-12), 64, 59, (-26)], [(-34), 27, 63, (-17), 2, 6, (-25), (-9)]] := by
  rw [v2_1, v1_1, v1_3]
  rfl
theorem trans_st_5 : addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2) = [[16, 51, 51, (-15), 26, 11, (-14), (-55)], [(-16), 36, 41, (-18), 5, 10, (-22), (-52)], [(-54), 230, (-194), 42, (-12), 64, 59, (-26)], [(-23), 11, 67, (-19), 2, 5, (-26), (-3)]] := by
  rw [v2_1, v1_1, v1_3]
  rfl
theorem sham_st_5 : addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2) = [[25, 38, 54, (-17), 25, 15, (-11), (-58)], [(-15), 21, 46, (-24), 4, 12, 4, (-53)], [(-54), 230, (-194), 42, (-12), 64, 59, (-26)], [(-15), (-2), 58, (-2), 0, (-2), (-26), (-8)]] := by
  rw [v2_1, v1_1, v1_3]
  rfl
theorem raw_25 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [(-238), 136, 245, (-171)] := by
  rw [raw_st_5, resumeV2Logits_query_eq]
  rfl
theorem trans_25 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID = [(-124), 59, 110, (-65)] := by
  rw [trans_st_5, resumeV2Logits_query_eq]
  rfl
theorem sham_25 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID = [175, 217, (-214), (-229)] := by
  rw [sham_st_5, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_25 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 1 true Op.ID Op.ADD2)) Op.ID = [122, (-223), (-108), 213] := by
  have h := clean_15
  rw [v2_1, v2_3, upstream_bundle_matches_donor]
  rw [v2_3] at h
  exact h
theorem raw_26 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [(-154), (-263), 267, 184] := by
  rw [raw_st_5, resumeV2Logits_query_eq]
  rfl
theorem trans_26 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC = [(-3), (-284), 84, 239] := by
  rw [trans_st_5, resumeV2Logits_query_eq]
  rfl
theorem sham_26 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC = [(-38), 272, 65, (-298)] := by
  rw [sham_st_5, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_26 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 1 true Op.ID Op.ADD2)) Op.INC = [155, 72, (-131), (-105)] := by
  have h := clean_16
  rw [v2_1, v2_3, upstream_bundle_matches_donor]
  rw [v2_3] at h
  exact h
theorem raw_27 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.DEC = [52, 3, (-44), (-34)] := by
  rw [raw_st_5, resumeV2Logits_query_eq]
  rfl
theorem trans_27 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC = [31, 67, (-35), (-88)] := by
  rw [trans_st_5, resumeV2Logits_query_eq]
  rfl
theorem sham_27 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC = [191, (-130), (-182), 108] := by
  rw [sham_st_5, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_27 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 1 true Op.ID Op.ADD2)) Op.DEC = [(-28), (-33), 82, (-32)] := by
  have h := clean_17
  rw [v2_1, v2_3, upstream_bundle_matches_donor]
  rw [v2_3] at h
  exact h
theorem raw_28 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2 = [177, (-191), (-167), 193] := by
  rw [raw_st_5, resumeV2Logits_query_eq]
  rfl
theorem trans_28 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2 = [98, (-52), (-91), 47] := by
  rw [trans_st_5, resumeV2Logits_query_eq]
  rfl
theorem sham_28 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2 = [(-88), (-43), 117, 29] := by
  rw [sham_st_5, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_28 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 1 true Op.ID Op.ADD2)) Op.ADD2 = [(-180), 228, 189, (-245)] := by
  have h := clean_18
  rw [v2_1, v2_3, upstream_bundle_matches_donor]
  rw [v2_3] at h
  exact h
theorem raw_29 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.RST0 = [306, (-296), (-217), 201] := by
  rw [raw_st_5, resumeV2Logits_query_eq]
  rfl
theorem trans_29 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0 = [335, (-170), (-279), 96] := by
  rw [trans_st_5, resumeV2Logits_query_eq]
  rfl
theorem sham_29 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0 = [486, 112, (-457), (-171)] := by
  rw [sham_st_5, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_29 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 1 true Op.ID Op.ADD2)) Op.RST0 = [393, 129, (-365), (-207)] := by
  have h := clean_19
  rw [v2_1, v2_3, upstream_bundle_matches_donor]
  rw [v2_3] at h
  exact h
theorem sham_dose_6 : let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); l2Sq (transportDelta model.scale sham0Int d.1 d.2) = l2Sq (transportDelta model.scale mInt d.1 d.2) := by
  rw [v1_2, v1_0]
  rfl
theorem raw_st_6 : addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2) = [[(-24), 10, 11, (-8), (-7), 11, 25, (-65)], [27, 10, 16, (-4), 8, (-16), 15, (-29)], [108, (-58), 179, (-76), 31, 39, (-87), (-243)], [(-88), (-16), 37, 0, (-14), 9, 24, 4]] := by
  rw [v2_2, v1_2, v1_0]
  rfl
theorem trans_st_6 : addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2) = [[(-44), (-37), 39, (-7), (-6), 9, 26, (-68)], [18, (-19), 43, (-3), 10, (-17), 15, (-30)], [108, (-58), 179, (-76), 31, 39, (-87), (-243)], [(-68), (-3), 40, 0, (-14), 7, 26, 7]] := by
  rw [v2_2, v1_2, v1_0]
  rfl
theorem sham_st_6 : addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2) = [[(-25), (-24), 11, (-22), (-6), 14, 22, (-67)], [29, 11, 15, 23, 6, (-15), (-32), (-29)], [108, (-58), 179, (-76), 31, 39, (-87), (-243)], [(-51), 31, 65, (-29), (-23), (-11), 25, 6]] := by
  rw [v2_2, v1_2, v1_0]
  rfl
theorem raw_30 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [(-375), (-444), 507, 353] := by
  rw [raw_st_6, resumeV2Logits_query_eq]
  rfl
theorem trans_30 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID = [(-401), (-458), 521, 378] := by
  rw [trans_st_6, resumeV2Logits_query_eq]
  rfl
theorem sham_30 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID = [(-664), 365, 654, (-400)] := by
  rw [sham_st_6, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_30 : resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.ID)) Op.ID = [365, 175, (-365), (-244)] := by
  have h := clean_0
  rw [v2_2, v2_0, upstream_bundle_matches_donor]
  rw [v2_0] at h
  exact h
theorem raw_31 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [233, (-429), (-141), 369] := by
  rw [raw_st_6, resumeV2Logits_query_eq]
  rfl
theorem trans_31 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC = [321, (-556), (-217), 489] := by
  rw [trans_st_6, resumeV2Logits_query_eq]
  rfl
theorem sham_31 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC = [(-453), (-279), 550, 213] := by
  rw [sham_st_6, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_31 : resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.ID)) Op.INC = [(-16), 336, 74, (-414)] := by
  have h := clean_1
  rw [v2_2, v2_0, upstream_bundle_matches_donor]
  rw [v2_0] at h
  exact h
theorem raw_32 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.DEC = [(-397), 426, 432, (-506)] := by
  rw [raw_st_6, resumeV2Logits_query_eq]
  rfl
theorem trans_32 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC = [(-531), 582, 534, (-647)] := by
  rw [trans_st_6, resumeV2Logits_query_eq]
  rfl
theorem sham_32 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC = [(-38), 462, (-15), (-493)] := by
  rw [sham_st_6, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_32 : resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.ID)) Op.DEC = [157, (-372), (-83), 295] := by
  have h := clean_2
  rw [v2_2, v2_0, upstream_bundle_matches_donor]
  rw [v2_0] at h
  exact h
theorem raw_33 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2 = [465, 237, (-518), (-239)] := by
  rw [raw_st_6, resumeV2Logits_query_eq]
  rfl
theorem trans_33 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2 = [574, 215, (-651), (-200)] := by
  rw [trans_st_6, resumeV2Logits_query_eq]
  rfl
theorem sham_33 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2 = [173, 225, (-242), (-201)] := by
  rw [sham_st_6, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_33 : resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.ID)) Op.ADD2 = [(-269), (-169), 300, 151] := by
  have h := clean_3
  rw [v2_2, v2_0, upstream_bundle_matches_donor]
  rw [v2_0] at h
  exact h
theorem raw_34 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.RST0 = [83, 172, (-48), (-259)] := by
  rw [raw_st_6, resumeV2Logits_query_eq]
  rfl
theorem trans_34 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0 = [65, 8, (-21), (-90)] := by
  rw [trans_st_6, resumeV2Logits_query_eq]
  rfl
theorem sham_34 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0 = [(-30), (-123), 80, 49] := by
  rw [sham_st_6, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_34 : resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.ID)) Op.RST0 = [553, (-184), (-449), 67] := by
  have h := clean_4
  rw [v2_2, v2_0, upstream_bundle_matches_donor]
  rw [v2_0] at h
  exact h
theorem sham_dose_7 : let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); l2Sq (transportDelta model.scale sham0Int d.1 d.2) = l2Sq (transportDelta model.scale mInt d.1 d.2) := by
  rw [v1_2, v1_1]
  rfl
theorem raw_st_7 : addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2) = [[(-24), 10, 11, (-8), (-7), 11, 25, (-65)], [27, 10, 16, (-4), 8, (-16), 15, (-29)], [108, (-58), 179, (-76), 31, 39, (-87), (-243)], [(-70), (-14), 37, 0, (-14), 9, 24, 4]] := by
  rw [v2_2, v1_2, v1_1]
  rfl
theorem trans_st_7 : addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2) = [[(-33), (-34), 32, (-8), (-7), 10, 26, (-69)], [21, (-17), 36, (-4), 8, (-17), 15, (-31)], [108, (-58), 179, (-76), 31, 39, (-87), (-243)], [(-63), 2, 37, 0, (-15), 8, 25, 2]] := by
  rw [v2_2, v1_2, v1_1]
  rfl
theorem sham_st_7 : addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2) = [[(-26), (-19), 11, (-17), (-7), 11, 21, (-66)], [28, 10, 15, 16, 7, (-16), (-29), (-30)], [108, (-58), 179, (-76), 31, 39, (-87), (-243)], [(-56), 31, 58, (-27), (-20), 0, 25, 4]] := by
  rw [v2_2, v1_2, v1_1]
  rfl
theorem raw_35 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [(-307), (-413), 422, 332] := by
  rw [raw_st_7, resumeV2Logits_query_eq]
  rfl
theorem trans_35 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID = [(-313), (-544), 442, 458] := by
  rw [trans_st_7, resumeV2Logits_query_eq]
  rfl
theorem sham_35 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID = [(-634), 318, 644, (-367)] := by
  rw [sham_st_7, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_35 : resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.INC)) Op.ID = [(-94), 275, 57, (-284)] := by
  have h := clean_5
  rw [v2_2, v2_1, upstream_bundle_matches_donor]
  rw [v2_1] at h
  exact h
theorem raw_36 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [172, (-345), (-86), 285] := by
  rw [raw_st_7, resumeV2Logits_query_eq]
  rfl
theorem trans_36 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC = [266, (-476), (-165), 406] := by
  rw [trans_st_7, resumeV2Logits_query_eq]
  rfl
theorem sham_36 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC = [(-236), (-480), 353, 407] := by
  rw [sham_st_7, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_36 : resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.INC)) Op.INC = [(-151), (-42), 217, (-13)] := by
  have h := clean_6
  rw [v2_2, v2_1, upstream_bundle_matches_donor]
  rw [v2_1] at h
  exact h
theorem raw_37 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.DEC = [(-288), 336, 328, (-418)] := by
  rw [raw_st_7, resumeV2Logits_query_eq]
  rfl
theorem trans_37 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC = [(-409), 506, 420, (-579)] := by
  rw [trans_st_7, resumeV2Logits_query_eq]
  rfl
theorem sham_37 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC = [87, 586, (-169), (-601)] := by
  rw [sham_st_7, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_37 : resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.INC)) Op.DEC = [149, 10, (-150), (-31)] := by
  have h := clean_7
  rw [v2_2, v2_1, upstream_bundle_matches_donor]
  rw [v2_1] at h
  exact h
theorem raw_38 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2 = [459, 181, (-512), (-175)] := by
  rw [raw_st_7, resumeV2Logits_query_eq]
  rfl
theorem trans_38 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2 = [505, 246, (-576), (-237)] := by
  rw [trans_st_7, resumeV2Logits_query_eq]
  rfl
theorem sham_38 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2 = [415, 206, (-499), (-175)] := by
  rw [sham_st_7, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_38 : resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.INC)) Op.ADD2 = [106, (-179), (-84), 177] := by
  have h := clean_8
  rw [v2_2, v2_1, upstream_bundle_matches_donor]
  rw [v2_1] at h
  exact h
theorem raw_39 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.RST0 = [223, 186, (-198), (-270)] := by
  rw [raw_st_7, resumeV2Logits_query_eq]
  rfl
theorem trans_39 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0 = [139, 67, (-96), (-158)] := by
  rw [trans_st_7, resumeV2Logits_query_eq]
  rfl
theorem sham_39 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0 = [42, (-198), 21, 117] := by
  rw [sham_st_7, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_39 : resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.INC)) Op.RST0 = [416, (-244), (-355), 168] := by
  have h := clean_9
  rw [v2_2, v2_1, upstream_bundle_matches_donor]
  rw [v2_1] at h
  exact h
theorem sham_dose_8 : let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); l2Sq (transportDelta model.scale sham0Int d.1 d.2) = l2Sq (transportDelta model.scale mInt d.1 d.2) := by
  rw [v1_2, v1_3]
  rfl
theorem raw_st_8 : addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2) = [[(-24), 10, 11, (-8), (-7), 11, 25, (-65)], [27, 10, 16, (-4), 8, (-16), 15, (-29)], [108, (-58), 179, (-76), 31, 39, (-87), (-243)], [(-83), 14, 37, 0, (-14), 9, 24, 4]] := by
  rw [v2_2, v1_2, v1_3]
  rfl
theorem trans_st_8 : addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2) = [[(-41), (-9), 27, (-8), (-6), 10, 25, (-66)], [20, (-1), 31, (-4), 10, (-17), 15, (-29)], [108, (-58), 179, (-76), 31, 39, (-87), (-243)], [(-64), 15, 41, (-1), (-14), 8, 24, 9]] := by
  rw [v2_2, v1_2, v1_3]
  rfl
theorem sham_st_8 : addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2) = [[(-24), (-6), 10, (-18), (-7), 15, 24, (-66)], [27, 10, 15, 11, 7, (-15), (-4), (-29)], [108, (-58), 179, (-76), 31, 39, (-87), (-243)], [(-49), 31, 53, (-11), (-21), (-8), 24, 6]] := by
  rw [v2_2, v1_2, v1_3]
  rfl
theorem raw_40 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [(-405), (-274), 518, 182] := by
  rw [raw_st_8, resumeV2Logits_query_eq]
  rfl
theorem trans_40 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID = [(-447), (-218), 533, 146] := by
  rw [trans_st_8, resumeV2Logits_query_eq]
  rfl
theorem sham_40 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID = [(-609), 295, 610, (-335)] := by
  rw [sham_st_8, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_40 : resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 1 true Op.ID Op.ADD2)) Op.ID = [122, (-223), (-108), 213] := by
  have h := clean_15
  rw [v2_2, v2_3, upstream_bundle_matches_donor]
  rw [v2_3] at h
  exact h
theorem raw_41 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [181, (-501), (-62), 420] := by
  rw [raw_st_8, resumeV2Logits_query_eq]
  rfl
theorem trans_41 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC = [186, (-554), (-66), 477] := by
  rw [trans_st_8, resumeV2Logits_query_eq]
  rfl
theorem sham_41 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC = [(-195), (-262), 296, 182] := by
  rw [sham_st_8, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_41 : resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 1 true Op.ID Op.ADD2)) Op.INC = [155, 72, (-131), (-105)] := by
  have h := clean_16
  rw [v2_2, v2_3, upstream_bundle_matches_donor]
  rw [v2_3] at h
  exact h
theorem raw_42 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.DEC = [(-199), 426, 197, (-484)] := by
  rw [raw_st_8, resumeV2Logits_query_eq]
  rfl
theorem trans_42 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC = [(-168), 458, 153, (-509)] := by
  rw [trans_st_8, resumeV2Logits_query_eq]
  rfl
theorem sham_42 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC = [27, 311, (-41), (-367)] := by
  rw [sham_st_8, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_42 : resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 1 true Op.ID Op.ADD2)) Op.DEC = [(-28), (-33), 82, (-32)] := by
  have h := clean_17
  rw [v2_2, v2_3, upstream_bundle_matches_donor]
  rw [v2_3] at h
  exact h
theorem raw_43 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2 = [595, 33, (-649), (-25)] := by
  rw [raw_st_8, resumeV2Logits_query_eq]
  rfl
theorem trans_43 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2 = [607, (-22), (-663), 39] := by
  rw [trans_st_8, resumeV2Logits_query_eq]
  rfl
theorem sham_43 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2 = [270, (-84), (-291), 90] := by
  rw [sham_st_8, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_43 : resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 1 true Op.ID Op.ADD2)) Op.ADD2 = [(-180), 228, 189, (-245)] := by
  have h := clean_18
  rw [v2_2, v2_3, upstream_bundle_matches_donor]
  rw [v2_3] at h
  exact h
theorem raw_44 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.RST0 = [155, 96, (-104), (-196)] := by
  rw [raw_st_8, resumeV2Logits_query_eq]
  rfl
theorem trans_44 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0 = [140, 77, (-100), (-166)] := by
  rw [trans_st_8, resumeV2Logits_query_eq]
  rfl
theorem sham_44 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0 = [161, (-95), (-102), 1] := by
  rw [sham_st_8, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_44 : resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 1 true Op.ID Op.ADD2)) Op.RST0 = [393, 129, (-365), (-207)] := by
  have h := clean_19
  rw [v2_2, v2_3, upstream_bundle_matches_donor]
  rw [v2_3] at h
  exact h
theorem sham_dose_9 : let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); l2Sq (transportDelta model.scale sham0Int d.1 d.2) = l2Sq (transportDelta model.scale mInt d.1 d.2) := by
  rw [v1_3, v1_0]
  rfl
theorem raw_st_9 : addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2) = [[42, 3, (-71), 2, 6, 0, (-4), 1], [9, 17, (-43), (-4), 8, 8, (-1), (-32)], [40, 24, 53, (-4), 6, (-14), (-26), (-54)], [(-15), (-60), (-34), (-8), (-3), 10, (-7), 26]] := by
  rw [v2_3, v1_3, v1_0]
  rfl
theorem trans_st_9 : addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2) = [[39, (-26), (-59), 2, 5, (-1), (-4), (-2)], [6, (-1), (-32), (-4), 8, 7, (-1), (-34)], [40, 24, 53, (-4), 6, (-14), (-26), (-54)], [(-15), (-48), (-35), (-8), (-4), 9, (-6), 23]] := by
  rw [v2_3, v1_3, v1_0]
  rfl
theorem sham_st_9 : addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2) = [[40, (-15), (-71), (-3), 6, (-1), (-7), 0], [10, 17, (-44), 7, 7, 7, (-30), (-33)], [40, 24, 53, (-4), 6, (-14), (-26), (-54)], [(-13), (-30), (-22), (-26), (-6), 7, (-7), 26]] := by
  rw [v2_3, v1_3, v1_0]
  rfl
theorem raw_45 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [81, (-374), (-43), 364] := by
  rw [raw_st_9, resumeV2Logits_query_eq]
  rfl
theorem trans_45 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID = [68, (-430), (-16), 409] := by
  rw [trans_st_9, resumeV2Logits_query_eq]
  rfl
theorem sham_45 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID = [(-242), 144, 223, (-149)] := by
  rw [sham_st_9, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_45 : resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.ID)) Op.ID = [365, 175, (-365), (-244)] := by
  have h := clean_0
  rw [v2_3, v2_0, upstream_bundle_matches_donor]
  rw [v2_0] at h
  exact h
theorem raw_46 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [281, 130, (-277), (-151)] := by
  rw [raw_st_9, resumeV2Logits_query_eq]
  rfl
theorem trans_46 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC = [276, 34, (-263), (-59)] := by
  rw [trans_st_9, resumeV2Logits_query_eq]
  rfl
theorem sham_46 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC = [(-11), 11, 46, (-49)] := by
  rw [sham_st_9, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_46 : resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.ID)) Op.INC = [(-16), 336, 74, (-414)] := by
  have h := clean_1
  rw [v2_3, v2_0, upstream_bundle_matches_donor]
  rw [v2_0] at h
  exact h
theorem raw_47 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.DEC = [(-170), (-144), 264, 63] := by
  rw [raw_st_9, resumeV2Logits_query_eq]
  rfl
theorem trans_47 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC = [(-213), 67, 288, (-156)] := by
  rw [trans_st_9, resumeV2Logits_query_eq]
  rfl
theorem sham_47 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC = [35, 103, (-7), (-161)] := by
  rw [sham_st_9, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_47 : resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.ID)) Op.DEC = [157, (-372), (-83), 295] := by
  have h := clean_2
  rw [v2_3, v2_0, upstream_bundle_matches_donor]
  rw [v2_0] at h
  exact h
theorem raw_48 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2 = [(-192), 283, 207, (-313)] := by
  rw [raw_st_9, resumeV2Logits_query_eq]
  rfl
theorem trans_48 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2 = [(-27), 188, 50, (-229)] := by
  rw [trans_st_9, resumeV2Logits_query_eq]
  rfl
theorem sham_48 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2 = [157, 11, (-147), (-29)] := by
  rw [sham_st_9, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_48 : resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.ID)) Op.ADD2 = [(-269), (-169), 300, 151] := by
  have h := clean_3
  rw [v2_3, v2_0, upstream_bundle_matches_donor]
  rw [v2_0] at h
  exact h
theorem raw_49 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.RST0 = [383, 166, (-355), (-240)] := by
  rw [raw_st_9, resumeV2Logits_query_eq]
  rfl
theorem trans_49 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0 = [404, 135, (-386), (-205)] := by
  rw [trans_st_9, resumeV2Logits_query_eq]
  rfl
theorem sham_49 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0 = [446, (-100), (-410), 33] := by
  rw [sham_st_9, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_49 : resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.ID)) Op.RST0 = [553, (-184), (-449), 67] := by
  have h := clean_4
  rw [v2_3, v2_0, upstream_bundle_matches_donor]
  rw [v2_0] at h
  exact h
theorem sham_dose_10 : let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); l2Sq (transportDelta model.scale sham0Int d.1 d.2) = l2Sq (transportDelta model.scale mInt d.1 d.2) := by
  rw [v1_3, v1_1]
  rfl
theorem raw_st_10 : addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2) = [[42, 3, (-71), 2, 6, 0, (-4), 1], [9, 17, (-43), (-4), 8, 8, (-1), (-32)], [40, 24, 53, (-4), 6, (-14), (-26), (-54)], [3, (-58), (-34), (-8), (-3), 10, (-7), 26]] := by
  rw [v2_3, v1_3, v1_1]
  rfl
theorem trans_st_10 : addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2) = [[49, (-23), (-67), 1, 4, (-1), (-4), (-2)], [10, 1, (-38), (-5), 6, 8, (-1), (-34)], [40, 24, 53, (-4), 6, (-14), (-26), (-54)], [(-9), (-43), (-39), (-7), (-4), 10, (-7), 19]] := by
  rw [v2_3, v1_3, v1_1]
  rfl
theorem sham_st_10 : addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2) = [[40, (-10), (-70), 3, 5, (-5), (-7), 1], [9, 16, (-43), 1, 7, 6, (-27), (-33)], [40, 24, 53, (-4), 6, (-14), (-26), (-54)], [(-17), (-30), (-30), (-24), (-2), 17, (-7), 24]] := by
  rw [v2_3, v1_3, v1_1]
  rfl
theorem raw_50 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [89, (-313), (-71), 316] := by
  rw [raw_st_10, resumeV2Logits_query_eq]
  rfl
theorem trans_50 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID = [100, (-442), (-46), 419] := by
  rw [trans_st_10, resumeV2Logits_query_eq]
  rfl
theorem sham_50 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID = [(-126), 42, 128, (-59)] := by
  rw [sham_st_10, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_50 : resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.INC)) Op.ID = [(-94), 275, 57, (-284)] := by
  have h := clean_5
  rw [v2_3, v2_1, upstream_bundle_matches_donor]
  rw [v2_1] at h
  exact h
theorem raw_51 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [257, 174, (-265), (-187)] := by
  rw [raw_st_10, resumeV2Logits_query_eq]
  rfl
theorem trans_51 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC = [315, 104, (-303), (-133)] := by
  rw [trans_st_10, resumeV2Logits_query_eq]
  rfl
theorem sham_51 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC = [59, (-6), (-24), (-28)] := by
  rw [sham_st_10, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_51 : resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.INC)) Op.INC = [(-151), (-42), 217, (-13)] := by
  have h := clean_6
  rw [v2_3, v2_1, upstream_bundle_matches_donor]
  rw [v2_1] at h
  exact h
theorem raw_52 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.DEC = [(-121), (-196), 201, 133] := by
  rw [raw_st_10, resumeV2Logits_query_eq]
  rfl
theorem trans_52 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC = [(-172), (-33), 257, (-56)] := by
  rw [trans_st_10, resumeV2Logits_query_eq]
  rfl
theorem sham_52 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC = [0, 42, 48, (-111)] := by
  rw [sham_st_10, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_52 : resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.INC)) Op.DEC = [149, 10, (-150), (-31)] := by
  have h := clean_7
  rw [v2_3, v2_1, upstream_bundle_matches_donor]
  rw [v2_1] at h
  exact h
theorem raw_53 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2 = [(-272), 291, 279, (-308)] := by
  rw [raw_st_10, resumeV2Logits_query_eq]
  rfl
theorem trans_53 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2 = [(-140), 235, 158, (-272)] := by
  rw [trans_st_10, resumeV2Logits_query_eq]
  rfl
theorem sham_53 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2 = [164, 150, (-175), (-157)] := by
  rw [sham_st_10, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_53 : resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.INC)) Op.ADD2 = [106, (-179), (-84), 177] := by
  have h := clean_8
  rw [v2_3, v2_1, upstream_bundle_matches_donor]
  rw [v2_1] at h
  exact h
theorem raw_54 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.RST0 = [387, 219, (-375), (-282)] := by
  rw [raw_st_10, resumeV2Logits_query_eq]
  rfl
theorem trans_54 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0 = [451, 152, (-424), (-234)] := by
  rw [trans_st_10, resumeV2Logits_query_eq]
  rfl
theorem sham_54 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0 = [436, (-102), (-399), 37] := by
  rw [sham_st_10, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_54 : resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.INC)) Op.RST0 = [416, (-244), (-355), 168] := by
  have h := clean_9
  rw [v2_3, v2_1, upstream_bundle_matches_donor]
  rw [v2_1] at h
  exact h
theorem sham_dose_11 : let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); l2Sq (transportDelta model.scale sham0Int d.1 d.2) = l2Sq (transportDelta model.scale mInt d.1 d.2) := by
  rw [v1_3, v1_2]
  rfl
theorem raw_st_11 : addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2) = [[42, 3, (-71), 2, 6, 0, (-4), 1], [9, 17, (-43), (-4), 8, 8, (-1), (-32)], [40, 24, 53, (-4), 6, (-14), (-26), (-54)], [19, (-13), (-34), (-8), (-3), 10, (-7), 26]] := by
  rw [v2_3, v1_3, v1_2]
  rfl
theorem trans_st_11 : addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2) = [[58, 21, (-88), 1, 4, 0, (-5), 1], [15, 27, (-59), (-5), 5, 8, (-2), (-33)], [40, 24, 53, (-4), 6, (-14), (-26), (-54)], [(-1), (-15), (-39), (-8), (-4), 10, (-8), 20]] := by
  rw [v2_3, v1_3, v1_2]
  rfl
theorem sham_st_11 : addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2) = [[41, 18, (-71), 11, 5, (-5), (-4), 1], [8, 16, (-43), (-20), 8, 6, 17, (-33)], [40, 24, 53, (-4), 6, (-14), (-26), (-54)], [(-16), (-31), (-51), 2, 3, 26, (-8), 23]] := by
  rw [v2_3, v1_3, v1_2]
  rfl
theorem raw_55 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [191, (-1), (-218), 6] := by
  rw [raw_st_11, resumeV2Logits_query_eq]
  rfl
theorem trans_55 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID = [207, (-10), (-207), (-11)] := by
  rw [trans_st_11, resumeV2Logits_query_eq]
  rfl
theorem sham_55 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID = [94, (-296), (-50), 273] := by
  rw [sham_st_11, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_55 : resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 3 true Op.ID Op.DEC)) Op.ID = [(-312), (-82), 366, 21] := by
  have h := clean_10
  rw [v2_3, v2_2, upstream_bundle_matches_donor]
  rw [v2_2] at h
  exact h
theorem raw_56 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [20, 153, (-4), (-178)] := by
  rw [raw_st_11, resumeV2Logits_query_eq]
  rfl
theorem trans_56 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC = [36, 244, (-4), (-286)] := by
  rw [trans_st_11, resumeV2Logits_query_eq]
  rfl
theorem sham_56 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC = [332, 248, (-328), (-250)] := by
  rw [sham_st_11, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_56 : resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 3 true Op.ID Op.DEC)) Op.INC = [50, (-412), 72, 323] := by
  have h := clean_11
  rw [v2_3, v2_2, upstream_bundle_matches_donor]
  rw [v2_2] at h
  exact h
theorem raw_57 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.DEC = [87, (-110), (-63), 77] := by
  rw [raw_st_11, resumeV2Logits_query_eq]
  rfl
theorem trans_57 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC = [92, (-274), (-23), 216] := by
  rw [trans_st_11, resumeV2Logits_query_eq]
  rfl
theorem sham_57 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC = [(-236), (-152), 332, 72] := by
  rw [sham_st_11, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_57 : resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 3 true Op.ID Op.DEC)) Op.DEC = [29, 286, (-41), (-335)] := by
  have h := clean_12
  rw [v2_3, v2_2, upstream_bundle_matches_donor]
  rw [v2_2] at h
  exact h
theorem raw_58 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2 = [(-311), 184, 311, (-185)] := by
  rw [raw_st_11, resumeV2Logits_query_eq]
  rfl
theorem trans_58 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2 = [(-332), 53, 355, (-60)] := by
  rw [trans_st_11, resumeV2Logits_query_eq]
  rfl
theorem sham_58 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2 = [(-167), 246, 165, (-246)] := by
  rw [sham_st_11, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_58 : resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 3 true Op.ID Op.DEC)) Op.ADD2 = [529, (-44), (-592), 75] := by
  have h := clean_13
  rw [v2_3, v2_2, upstream_bundle_matches_donor]
  rw [v2_2] at h
  exact h
theorem raw_59 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.RST0 = [483, 2, (-455), (-68)] := by
  rw [raw_st_11, resumeV2Logits_query_eq]
  rfl
theorem trans_59 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0 = [553, (-34), (-493), (-52)] := by
  rw [trans_st_11, resumeV2Logits_query_eq]
  rfl
theorem sham_59 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0 = [291, 368, (-266), (-428)] := by
  rw [sham_st_11, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_59 : resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 3 true Op.ID Op.DEC)) Op.RST0 = [222, (-54), (-164), (-43)] := by
  have h := clean_14
  rw [v2_3, v2_2, upstream_bundle_matches_donor]
  rw [v2_2] at h
  exact h
theorem bundle_v1_0 : resumeV2Logits model (visit1State model 0 false Op.ID) Op.ID = [255, 29, (-256), (-75)] := by
  rw [v1_0, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_1 : resumeV2Logits model (visit1State model 0 false Op.ID) Op.INC = [10, 277, 30, (-339)] := by
  rw [v1_0, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_2 : resumeV2Logits model (visit1State model 0 false Op.ID) Op.DEC = [88, (-367), (-11), 293] := by
  rw [v1_0, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_3 : resumeV2Logits model (visit1State model 0 false Op.ID) Op.ADD2 = [(-300), (-99), 315, 92] := by
  rw [v1_0, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_4 : resumeV2Logits model (visit1State model 0 false Op.ID) Op.RST0 = [535, (-230), (-449), 127] := by
  rw [v1_0, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_5 : resumeV2Logits model (visit1State model 1 true Op.ID) Op.ID = [(-89), 267, 23, (-246)] := by
  rw [v1_1, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_6 : resumeV2Logits model (visit1State model 1 true Op.ID) Op.INC = [(-110), (-59), 146, 37] := by
  rw [v1_1, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_7 : resumeV2Logits model (visit1State model 1 true Op.ID) Op.DEC = [191, 85, (-223), (-88)] := by
  rw [v1_1, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_8 : resumeV2Logits model (visit1State model 1 true Op.ID) Op.ADD2 = [154, (-140), (-156), 155] := by
  rw [v1_1, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_9 : resumeV2Logits model (visit1State model 1 true Op.ID) Op.RST0 = [391, (-237), (-360), 194] := by
  rw [v1_1, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_10 : resumeV2Logits model (visit1State model 2 false Op.ID) Op.ID = [(-339), 27, 296, 4] := by
  rw [v1_2, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_11 : resumeV2Logits model (visit1State model 2 false Op.ID) Op.INC = [(-11), (-262), 42, 256] := by
  rw [v1_2, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_12 : resumeV2Logits model (visit1State model 2 false Op.ID) Op.DEC = [(-26), 265, (-19), (-271)] := by
  rw [v1_2, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_13 : resumeV2Logits model (visit1State model 2 false Op.ID) Op.ADD2 = [413, 1, (-476), 47] := by
  rw [v1_2, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_14 : resumeV2Logits model (visit1State model 2 false Op.ID) Op.RST0 = [239, 3, (-264), (-18)] := by
  rw [v1_2, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_15 : resumeV2Logits model (visit1State model 3 true Op.ID) Op.ID = [89, (-337), (-49), 296] := by
  rw [v1_3, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_16 : resumeV2Logits model (visit1State model 3 true Op.ID) Op.INC = [191, 28, (-162), (-85)] := by
  rw [v1_3, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_17 : resumeV2Logits model (visit1State model 3 true Op.ID) Op.DEC = [(-158), (-60), 228, (-34)] := by
  rw [v1_3, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_18 : resumeV2Logits model (visit1State model 3 true Op.ID) Op.ADD2 = [(-120), 252, 104, (-277)] := by
  rw [v1_3, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_19 : resumeV2Logits model (visit1State model 3 true Op.ID) Op.RST0 = [451, 168, (-426), (-272)] := by
  rw [v1_3, resumeV2Logits_query_eq]
  rfl
def wrongIndices (lgs : List Vec) (tgts : List Nat) : List Nat :=
  ((List.range lgs.length).zip (lgs.zip tgts)).filterMap fun (i, (lg, y)) =>
    if argmax4 lg != y then some i else none
def cleanLogitsTable : List Vec := [resumeV2Logits model (visit2State model 0 false Op.ID Op.ID) Op.ID, resumeV2Logits model (visit2State model 0 false Op.ID Op.ID) Op.INC, resumeV2Logits model (visit2State model 0 false Op.ID Op.ID) Op.DEC, resumeV2Logits model (visit2State model 0 false Op.ID Op.ID) Op.ADD2, resumeV2Logits model (visit2State model 0 false Op.ID Op.ID) Op.RST0, resumeV2Logits model (visit2State model 0 false Op.ID Op.INC) Op.ID, resumeV2Logits model (visit2State model 0 false Op.ID Op.INC) Op.INC, resumeV2Logits model (visit2State model 0 false Op.ID Op.INC) Op.DEC, resumeV2Logits model (visit2State model 0 false Op.ID Op.INC) Op.ADD2, resumeV2Logits model (visit2State model 0 false Op.ID Op.INC) Op.RST0, resumeV2Logits model (visit2State model 3 true Op.ID Op.DEC) Op.ID, resumeV2Logits model (visit2State model 3 true Op.ID Op.DEC) Op.INC, resumeV2Logits model (visit2State model 3 true Op.ID Op.DEC) Op.DEC, resumeV2Logits model (visit2State model 3 true Op.ID Op.DEC) Op.ADD2, resumeV2Logits model (visit2State model 3 true Op.ID Op.DEC) Op.RST0, resumeV2Logits model (visit2State model 1 true Op.ID Op.ADD2) Op.ID, resumeV2Logits model (visit2State model 1 true Op.ID Op.ADD2) Op.INC, resumeV2Logits model (visit2State model 1 true Op.ID Op.ADD2) Op.DEC, resumeV2Logits model (visit2State model 1 true Op.ID Op.ADD2) Op.ADD2, resumeV2Logits model (visit2State model 1 true Op.ID Op.ADD2) Op.RST0]
theorem clean_logit_table : cleanLogitsTable = [[365, 175, (-365), (-244)], [(-16), 336, 74, (-414)], [157, (-372), (-83), 295], [(-269), (-169), 300, 151], [553, (-184), (-449), 67], [(-94), 275, 57, (-284)], [(-151), (-42), 217, (-13)], [149, 10, (-150), (-31)], [106, (-179), (-84), 177], [416, (-244), (-355), 168], [(-312), (-82), 366, 21], [50, (-412), 72, 323], [29, 286, (-41), (-335)], [529, (-44), (-592), 75], [222, (-54), (-164), (-43)], [122, (-223), (-108), 213], [155, 72, (-131), (-105)], [(-28), (-33), 82, (-32)], [(-180), 228, 189, (-245)], [393, 129, (-365), (-207)]] := list_eq_cons clean_0 (list_eq_cons clean_1 (list_eq_cons clean_2 (list_eq_cons clean_3 (list_eq_cons clean_4 (list_eq_cons clean_5 (list_eq_cons clean_6 (list_eq_cons clean_7 (list_eq_cons clean_8 (list_eq_cons clean_9 (list_eq_cons clean_10 (list_eq_cons clean_11 (list_eq_cons clean_12 (list_eq_cons clean_13 (list_eq_cons clean_14 (list_eq_cons clean_15 (list_eq_cons clean_16 (list_eq_cons clean_17 (list_eq_cons clean_18 (list_eq_cons clean_19 (rfl))))))))))))))))))))
theorem clean_wrong_exact : wrongIndices cleanLogitsTable [0, 1, 3, 2, 0, 1, 2, 0, 3, 0, 2, 3, 1, 0, 0, 3, 0, 2, 1, 0] = [] := by
  rw [clean_logit_table]
  rfl
def v1PosLogitsTable : List Vec := [resumeV1ToV3Logits model (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC]
theorem v1_pos_logit_table : v1PosLogitsTable = [[372, 135, (-376), (-195)], [(-141), (-42), 199, (-2)], [345, 139, (-342), (-213)], [61, (-296), 16, 251], [288, 3, (-266), (-74)], [(-142), (-302), 247, 235], [(-206), 192, 186, (-205)], [63, (-188), (-2), 146], [(-28), 60, 2, (-66)], [(-66), (-131), 113, 103], [(-226), 231, 205, (-251)], [71, (-363), 21, 306], [(-371), (-376), 481, 302], [374, 289, (-392), (-312)], [(-310), (-379), 397, 328], [296, 179, (-319), (-193)], [(-477), (-144), 539, 95], [308, 89, (-301), (-131)], [120, (-490), (-30), 415], [113, 389, (-99), (-433)], [105, (-428), (-31), 364], [70, 462, (-62), (-499)], [273, (-119), (-278), 88], [(-143), 147, 172, (-191)]] := list_eq_cons v1p_0 (list_eq_cons v1p_1 (list_eq_cons v1p_2 (list_eq_cons v1p_3 (list_eq_cons v1p_4 (list_eq_cons v1p_5 (list_eq_cons v1p_6 (list_eq_cons v1p_7 (list_eq_cons v1p_8 (list_eq_cons v1p_9 (list_eq_cons v1p_10 (list_eq_cons v1p_11 (list_eq_cons v1p_12 (list_eq_cons v1p_13 (list_eq_cons v1p_14 (list_eq_cons v1p_15 (list_eq_cons v1p_16 (list_eq_cons v1p_17 (list_eq_cons v1p_18 (list_eq_cons v1p_19 (list_eq_cons v1p_20 (list_eq_cons v1p_21 (list_eq_cons v1p_22 (list_eq_cons v1p_23 (rfl))))))))))))))))))))))))
theorem v1_pos_wrong_exact : wrongIndices v1PosLogitsTable [1, 3, 2, 0, 3, 1, 0, 2, 2, 0, 3, 1, 0, 2, 1, 3, 3, 1, 0, 2, 1, 3, 2, 0] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23] := by
  rw [v1_pos_logit_table]
  rfl
def rawLogitsTable : List Vec := [resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.RST0]
theorem raw_logit_table : rawLogitsTable = [[376, 212, (-390), (-272)], [(-72), 521, 107, (-585)], [153, (-402), (-84), 334], [(-352), (-105), 381, 94], [521, (-184), (-422), 75], [340, (-32), (-318), (-42)], [(-231), 591, 269, (-658)], [10, (-314), 10, 286], [(-322), 22, 297, (-3)], [400, (-58), (-317), (-47)], [263, 98, (-243), (-179)], [(-219), 481, 281, (-566)], [134, (-260), (-106), 213], [(-265), (-67), 254, 75], [467, (-142), (-363), 18], [(-204), 263, 190, (-288)], [(-149), (-142), 240, 75], [176, 46, (-164), (-89)], [171, (-196), (-149), 192], [360, (-213), (-293), 130], [(-134), 50, 126, (-65)], [(-91), (-159), 164, 108], [(-77), (-50), 70, 50], [47, (-113), (-49), 123], [278, (-193), (-212), 112], [(-238), 136, 245, (-171)], [(-154), (-263), 267, 184], [52, 3, (-44), (-34)], [177, (-191), (-167), 193], [306, (-296), (-217), 201], [(-375), (-444), 507, 353], [233, (-429), (-141), 369], [(-397), 426, 432, (-506)], [465, 237, (-518), (-239)], [83, 172, (-48), (-259)], [(-307), (-413), 422, 332], [172, (-345), (-86), 285], [(-288), 336, 328, (-418)], [459, 181, (-512), (-175)], [223, 186, (-198), (-270)], [(-405), (-274), 518, 182], [181, (-501), (-62), 420], [(-199), 426, 197, (-484)], [595, 33, (-649), (-25)], [155, 96, (-104), (-196)], [81, (-374), (-43), 364], [281, 130, (-277), (-151)], [(-170), (-144), 264, 63], [(-192), 283, 207, (-313)], [383, 166, (-355), (-240)], [89, (-313), (-71), 316], [257, 174, (-265), (-187)], [(-121), (-196), 201, 133], [(-272), 291, 279, (-308)], [387, 219, (-375), (-282)], [191, (-1), (-218), 6], [20, 153, (-4), (-178)], [87, (-110), (-63), 77], [(-311), 184, 311, (-185)], [483, 2, (-455), (-68)]] := list_eq_cons raw_0 (list_eq_cons raw_1 (list_eq_cons raw_2 (list_eq_cons raw_3 (list_eq_cons raw_4 (list_eq_cons raw_5 (list_eq_cons raw_6 (list_eq_cons raw_7 (list_eq_cons raw_8 (list_eq_cons raw_9 (list_eq_cons raw_10 (list_eq_cons raw_11 (list_eq_cons raw_12 (list_eq_cons raw_13 (list_eq_cons raw_14 (list_eq_cons raw_15 (list_eq_cons raw_16 (list_eq_cons raw_17 (list_eq_cons raw_18 (list_eq_cons raw_19 (list_eq_cons raw_20 (list_eq_cons raw_21 (list_eq_cons raw_22 (list_eq_cons raw_23 (list_eq_cons raw_24 (list_eq_cons raw_25 (list_eq_cons raw_26 (list_eq_cons raw_27 (list_eq_cons raw_28 (list_eq_cons raw_29 (list_eq_cons raw_30 (list_eq_cons raw_31 (list_eq_cons raw_32 (list_eq_cons raw_33 (list_eq_cons raw_34 (list_eq_cons raw_35 (list_eq_cons raw_36 (list_eq_cons raw_37 (list_eq_cons raw_38 (list_eq_cons raw_39 (list_eq_cons raw_40 (list_eq_cons raw_41 (list_eq_cons raw_42 (list_eq_cons raw_43 (list_eq_cons raw_44 (list_eq_cons raw_45 (list_eq_cons raw_46 (list_eq_cons raw_47 (list_eq_cons raw_48 (list_eq_cons raw_49 (list_eq_cons raw_50 (list_eq_cons raw_51 (list_eq_cons raw_52 (list_eq_cons raw_53 (list_eq_cons raw_54 (list_eq_cons raw_55 (list_eq_cons raw_56 (list_eq_cons raw_57 (list_eq_cons raw_58 (list_eq_cons raw_59 (rfl))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))
theorem raw_wrong_exact : wrongIndices rawLogitsTable [1, 2, 0, 3, 0, 2, 3, 1, 0, 0, 3, 0, 2, 1, 0, 0, 1, 3, 2, 0, 2, 3, 1, 0, 0, 3, 0, 2, 1, 0, 0, 1, 3, 2, 0, 1, 2, 0, 3, 0, 3, 0, 2, 1, 0, 0, 1, 3, 2, 0, 1, 2, 0, 3, 0, 2, 3, 1, 0, 0] = [0, 1, 2, 3, 5, 6, 7, 8, 10, 11, 12, 13, 15, 16, 17, 18, 21, 22, 23, 25, 26, 27, 28, 30, 31, 32, 33, 34, 35, 36, 37, 38, 40, 41, 42, 43, 45, 46, 47, 48, 50, 51, 52, 53, 55, 56, 57, 58] := by
  rw [raw_logit_table]
  rfl
def transLogitsTable : List Vec := [resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0]
theorem trans_logit_table : transLogitsTable = [[429, 183, (-417), (-269)], [(-57), 584, 108, (-662)], [171, (-479), (-83), 398], [(-366), (-90), 392, 85], [525, (-212), (-401), 86], [511, (-115), (-456), 18], [(-113), 631, 164, (-696)], [(-47), (-663), 165, 584], [(-437), (-32), 437, 66], [379, (-201), (-235), 80], [398, (-9), (-372), (-68)], [(-127), 556, 174, (-624)], [17, (-534), 69, 472], [(-359), (-79), 365, 94], [428, (-222), (-303), 105], [(-227), 256, 198, (-265)], [(-177), (-133), 253, 81], [151, 89, (-158), (-115)], [174, (-181), (-156), 180], [351, (-237), (-295), 169], [75, (-132), (-59), 109], [75, (-63), (-12), 28], [(-59), (-53), 76, 28], [(-99), 129, 85, (-126)], [336, (-59), (-260), (-31)], [(-124), 59, 110, (-65)], [(-3), (-284), 84, 239], [31, 67, (-35), (-88)], [98, (-52), (-91), 47], [335, (-170), (-279), 96], [(-401), (-458), 521, 378], [321, (-556), (-217), 489], [(-531), 582, 534, (-647)], [574, 215, (-651), (-200)], [65, 8, (-21), (-90)], [(-313), (-544), 442, 458], [266, (-476), (-165), 406], [(-409), 506, 420, (-579)], [505, 246, (-576), (-237)], [139, 67, (-96), (-158)], [(-447), (-218), 533, 146], [186, (-554), (-66), 477], [(-168), 458, 153, (-509)], [607, (-22), (-663), 39], [140, 77, (-100), (-166)], [68, (-430), (-16), 409], [276, 34, (-263), (-59)], [(-213), 67, 288, (-156)], [(-27), 188, 50, (-229)], [404, 135, (-386), (-205)], [100, (-442), (-46), 419], [315, 104, (-303), (-133)], [(-172), (-33), 257, (-56)], [(-140), 235, 158, (-272)], [451, 152, (-424), (-234)], [207, (-10), (-207), (-11)], [36, 244, (-4), (-286)], [92, (-274), (-23), 216], [(-332), 53, 355, (-60)], [553, (-34), (-493), (-52)]] := list_eq_cons trans_0 (list_eq_cons trans_1 (list_eq_cons trans_2 (list_eq_cons trans_3 (list_eq_cons trans_4 (list_eq_cons trans_5 (list_eq_cons trans_6 (list_eq_cons trans_7 (list_eq_cons trans_8 (list_eq_cons trans_9 (list_eq_cons trans_10 (list_eq_cons trans_11 (list_eq_cons trans_12 (list_eq_cons trans_13 (list_eq_cons trans_14 (list_eq_cons trans_15 (list_eq_cons trans_16 (list_eq_cons trans_17 (list_eq_cons trans_18 (list_eq_cons trans_19 (list_eq_cons trans_20 (list_eq_cons trans_21 (list_eq_cons trans_22 (list_eq_cons trans_23 (list_eq_cons trans_24 (list_eq_cons trans_25 (list_eq_cons trans_26 (list_eq_cons trans_27 (list_eq_cons trans_28 (list_eq_cons trans_29 (list_eq_cons trans_30 (list_eq_cons trans_31 (list_eq_cons trans_32 (list_eq_cons trans_33 (list_eq_cons trans_34 (list_eq_cons trans_35 (list_eq_cons trans_36 (list_eq_cons trans_37 (list_eq_cons trans_38 (list_eq_cons trans_39 (list_eq_cons trans_40 (list_eq_cons trans_41 (list_eq_cons trans_42 (list_eq_cons trans_43 (list_eq_cons trans_44 (list_eq_cons trans_45 (list_eq_cons trans_46 (list_eq_cons trans_47 (list_eq_cons trans_48 (list_eq_cons trans_49 (list_eq_cons trans_50 (list_eq_cons trans_51 (list_eq_cons trans_52 (list_eq_cons trans_53 (list_eq_cons trans_54 (list_eq_cons trans_55 (list_eq_cons trans_56 (list_eq_cons trans_57 (list_eq_cons trans_58 (list_eq_cons trans_59 (rfl))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))
theorem trans_wrong_exact : wrongIndices transLogitsTable [1, 2, 0, 3, 0, 2, 3, 1, 0, 0, 3, 0, 2, 1, 0, 0, 1, 3, 2, 0, 2, 3, 1, 0, 0, 3, 0, 2, 1, 0, 0, 1, 3, 2, 0, 1, 2, 0, 3, 0, 3, 0, 2, 1, 0, 0, 1, 3, 2, 0, 1, 2, 0, 3, 0, 2, 3, 1, 0, 0] = [0, 1, 2, 3, 5, 6, 7, 8, 10, 11, 12, 13, 15, 16, 17, 18, 20, 21, 22, 23, 25, 26, 27, 28, 30, 31, 32, 33, 35, 36, 37, 38, 40, 41, 42, 43, 45, 46, 47, 48, 50, 51, 52, 53, 55, 56, 57, 58] := by
  rw [trans_logit_table]
  rfl
def shamLogitsTable : List Vec := [resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0]
theorem sham_logit_table : shamLogitsTable = [[342, 151, (-328), (-227)], [(-74), 500, 127, (-571)], [130, (-465), (-40), 385], [(-530), 41, 527, (-22)], [411, (-151), (-293), 36], [360, 318, (-341), (-373)], [44, 842, (-48), (-834)], [(-436), (-463), 563, 386], [(-1076), 855, 1010, (-766)], [19, 489, 58, (-547)], [447, 179, (-440), (-252)], [132, 693, (-112), (-736)], [80, (-625), 38, 538], [(-647), 397, 643, (-379)], [330, 263, (-245), (-360)], [(-120), 295, 76, (-300)], [(-106), (-76), 163, 28], [104, 46, (-115), (-62)], [34, (-147), (-6), 135], [401, (-241), (-344), 168], [282, 218, (-310), (-235)], [125, 533, (-128), (-513)], [102, (-218), (-83), 204], [(-459), 592, 414, (-542)], [173, 580, (-158), (-614)], [175, 217, (-214), (-229)], [(-38), 272, 65, (-298)], [191, (-130), (-182), 108], [(-88), (-43), 117, 29], [486, 112, (-457), (-171)], [(-664), 365, 654, (-400)], [(-453), (-279), 550, 213], [(-38), 462, (-15), (-493)], [173, 225, (-242), (-201)], [(-30), (-123), 80, 49], [(-634), 318, 644, (-367)], [(-236), (-480), 353, 407], [87, 586, (-169), (-601)], [415, 206, (-499), (-175)], [42, (-198), 21, 117], [(-609), 295, 610, (-335)], [(-195), (-262), 296, 182], [27, 311, (-41), (-367)], [270, (-84), (-291), 90], [161, (-95), (-102), 1], [(-242), 144, 223, (-149)], [(-11), 11, 46, (-49)], [35, 103, (-7), (-161)], [157, 11, (-147), (-29)], [446, (-100), (-410), 33], [(-126), 42, 128, (-59)], [59, (-6), (-24), (-28)], [0, 42, 48, (-111)], [164, 150, (-175), (-157)], [436, (-102), (-399), 37], [94, (-296), (-50), 273], [332, 248, (-328), (-250)], [(-236), (-152), 332, 72], [(-167), 246, 165, (-246)], [291, 368, (-266), (-428)]] := list_eq_cons sham_0 (list_eq_cons sham_1 (list_eq_cons sham_2 (list_eq_cons sham_3 (list_eq_cons sham_4 (list_eq_cons sham_5 (list_eq_cons sham_6 (list_eq_cons sham_7 (list_eq_cons sham_8 (list_eq_cons sham_9 (list_eq_cons sham_10 (list_eq_cons sham_11 (list_eq_cons sham_12 (list_eq_cons sham_13 (list_eq_cons sham_14 (list_eq_cons sham_15 (list_eq_cons sham_16 (list_eq_cons sham_17 (list_eq_cons sham_18 (list_eq_cons sham_19 (list_eq_cons sham_20 (list_eq_cons sham_21 (list_eq_cons sham_22 (list_eq_cons sham_23 (list_eq_cons sham_24 (list_eq_cons sham_25 (list_eq_cons sham_26 (list_eq_cons sham_27 (list_eq_cons sham_28 (list_eq_cons sham_29 (list_eq_cons sham_30 (list_eq_cons sham_31 (list_eq_cons sham_32 (list_eq_cons sham_33 (list_eq_cons sham_34 (list_eq_cons sham_35 (list_eq_cons sham_36 (list_eq_cons sham_37 (list_eq_cons sham_38 (list_eq_cons sham_39 (list_eq_cons sham_40 (list_eq_cons sham_41 (list_eq_cons sham_42 (list_eq_cons sham_43 (list_eq_cons sham_44 (list_eq_cons sham_45 (list_eq_cons sham_46 (list_eq_cons sham_47 (list_eq_cons sham_48 (list_eq_cons sham_49 (list_eq_cons sham_50 (list_eq_cons sham_51 (list_eq_cons sham_52 (list_eq_cons sham_53 (list_eq_cons sham_54 (list_eq_cons sham_55 (list_eq_cons sham_56 (list_eq_cons sham_57 (list_eq_cons sham_58 (list_eq_cons sham_59 (rfl))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))
theorem sham_wrong_exact : wrongIndices shamLogitsTable [1, 2, 0, 3, 0, 2, 3, 1, 0, 0, 3, 0, 2, 1, 0, 0, 1, 3, 2, 0, 2, 3, 1, 0, 0, 3, 0, 2, 1, 0, 0, 1, 3, 2, 0, 1, 2, 0, 3, 0, 3, 0, 2, 1, 0, 0, 1, 3, 2, 0, 1, 2, 0, 3, 0, 2, 3, 1, 0, 0] = [0, 1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16, 17, 18, 20, 21, 22, 23, 24, 25, 26, 27, 28, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 45, 46, 47, 48, 50, 51, 52, 53, 55, 56, 57, 58, 59] := by
  rw [sham_logit_table]
  rfl
def bundleV2LogitsTable : List Vec := [resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 0 false Op.ID Op.INC)) Op.ID, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 0 false Op.ID Op.INC)) Op.INC, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 0 false Op.ID Op.INC)) Op.DEC, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 0 false Op.ID Op.INC)) Op.ADD2, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 0 false Op.ID Op.INC)) Op.RST0, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 3 true Op.ID Op.DEC)) Op.ID, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 3 true Op.ID Op.DEC)) Op.INC, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 3 true Op.ID Op.DEC)) Op.DEC, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 3 true Op.ID Op.DEC)) Op.ADD2, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 3 true Op.ID Op.DEC)) Op.RST0, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 1 true Op.ID Op.ADD2)) Op.ID, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 1 true Op.ID Op.ADD2)) Op.INC, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 1 true Op.ID Op.ADD2)) Op.DEC, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 1 true Op.ID Op.ADD2)) Op.ADD2, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 1 true Op.ID Op.ADD2)) Op.RST0, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 0 false Op.ID Op.ID)) Op.ID, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 0 false Op.ID Op.ID)) Op.INC, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 0 false Op.ID Op.ID)) Op.DEC, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 0 false Op.ID Op.ID)) Op.ADD2, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 0 false Op.ID Op.ID)) Op.RST0, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 3 true Op.ID Op.DEC)) Op.ID, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 3 true Op.ID Op.DEC)) Op.INC, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 3 true Op.ID Op.DEC)) Op.DEC, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 3 true Op.ID Op.DEC)) Op.ADD2, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 3 true Op.ID Op.DEC)) Op.RST0, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 1 true Op.ID Op.ADD2)) Op.ID, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 1 true Op.ID Op.ADD2)) Op.INC, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 1 true Op.ID Op.ADD2)) Op.DEC, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 1 true Op.ID Op.ADD2)) Op.ADD2, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 1 true Op.ID Op.ADD2)) Op.RST0, resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.ID)) Op.ID, resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.ID)) Op.INC, resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.ID)) Op.DEC, resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.ID)) Op.ADD2, resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.ID)) Op.RST0, resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.INC)) Op.ID, resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.INC)) Op.INC, resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.INC)) Op.DEC, resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.INC)) Op.ADD2, resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.INC)) Op.RST0, resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 1 true Op.ID Op.ADD2)) Op.ID, resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 1 true Op.ID Op.ADD2)) Op.INC, resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 1 true Op.ID Op.ADD2)) Op.DEC, resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 1 true Op.ID Op.ADD2)) Op.ADD2, resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 1 true Op.ID Op.ADD2)) Op.RST0, resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.ID)) Op.ID, resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.ID)) Op.INC, resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.ID)) Op.DEC, resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.ID)) Op.ADD2, resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.ID)) Op.RST0, resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.INC)) Op.ID, resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.INC)) Op.INC, resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.INC)) Op.DEC, resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.INC)) Op.ADD2, resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.INC)) Op.RST0, resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 3 true Op.ID Op.DEC)) Op.ID, resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 3 true Op.ID Op.DEC)) Op.INC, resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 3 true Op.ID Op.DEC)) Op.DEC, resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 3 true Op.ID Op.DEC)) Op.ADD2, resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 3 true Op.ID Op.DEC)) Op.RST0]
theorem bundle_v2_logit_table : bundleV2LogitsTable = [[(-94), 275, 57, (-284)], [(-151), (-42), 217, (-13)], [149, 10, (-150), (-31)], [106, (-179), (-84), 177], [416, (-244), (-355), 168], [(-312), (-82), 366, 21], [50, (-412), 72, 323], [29, 286, (-41), (-335)], [529, (-44), (-592), 75], [222, (-54), (-164), (-43)], [122, (-223), (-108), 213], [155, 72, (-131), (-105)], [(-28), (-33), 82, (-32)], [(-180), 228, 189, (-245)], [393, 129, (-365), (-207)], [365, 175, (-365), (-244)], [(-16), 336, 74, (-414)], [157, (-372), (-83), 295], [(-269), (-169), 300, 151], [553, (-184), (-449), 67], [(-312), (-82), 366, 21], [50, (-412), 72, 323], [29, 286, (-41), (-335)], [529, (-44), (-592), 75], [222, (-54), (-164), (-43)], [122, (-223), (-108), 213], [155, 72, (-131), (-105)], [(-28), (-33), 82, (-32)], [(-180), 228, 189, (-245)], [393, 129, (-365), (-207)], [365, 175, (-365), (-244)], [(-16), 336, 74, (-414)], [157, (-372), (-83), 295], [(-269), (-169), 300, 151], [553, (-184), (-449), 67], [(-94), 275, 57, (-284)], [(-151), (-42), 217, (-13)], [149, 10, (-150), (-31)], [106, (-179), (-84), 177], [416, (-244), (-355), 168], [122, (-223), (-108), 213], [155, 72, (-131), (-105)], [(-28), (-33), 82, (-32)], [(-180), 228, 189, (-245)], [393, 129, (-365), (-207)], [365, 175, (-365), (-244)], [(-16), 336, 74, (-414)], [157, (-372), (-83), 295], [(-269), (-169), 300, 151], [553, (-184), (-449), 67], [(-94), 275, 57, (-284)], [(-151), (-42), 217, (-13)], [149, 10, (-150), (-31)], [106, (-179), (-84), 177], [416, (-244), (-355), 168], [(-312), (-82), 366, 21], [50, (-412), 72, 323], [29, 286, (-41), (-335)], [529, (-44), (-592), 75], [222, (-54), (-164), (-43)]] := list_eq_cons bundle_v2_0 (list_eq_cons bundle_v2_1 (list_eq_cons bundle_v2_2 (list_eq_cons bundle_v2_3 (list_eq_cons bundle_v2_4 (list_eq_cons bundle_v2_5 (list_eq_cons bundle_v2_6 (list_eq_cons bundle_v2_7 (list_eq_cons bundle_v2_8 (list_eq_cons bundle_v2_9 (list_eq_cons bundle_v2_10 (list_eq_cons bundle_v2_11 (list_eq_cons bundle_v2_12 (list_eq_cons bundle_v2_13 (list_eq_cons bundle_v2_14 (list_eq_cons bundle_v2_15 (list_eq_cons bundle_v2_16 (list_eq_cons bundle_v2_17 (list_eq_cons bundle_v2_18 (list_eq_cons bundle_v2_19 (list_eq_cons bundle_v2_20 (list_eq_cons bundle_v2_21 (list_eq_cons bundle_v2_22 (list_eq_cons bundle_v2_23 (list_eq_cons bundle_v2_24 (list_eq_cons bundle_v2_25 (list_eq_cons bundle_v2_26 (list_eq_cons bundle_v2_27 (list_eq_cons bundle_v2_28 (list_eq_cons bundle_v2_29 (list_eq_cons bundle_v2_30 (list_eq_cons bundle_v2_31 (list_eq_cons bundle_v2_32 (list_eq_cons bundle_v2_33 (list_eq_cons bundle_v2_34 (list_eq_cons bundle_v2_35 (list_eq_cons bundle_v2_36 (list_eq_cons bundle_v2_37 (list_eq_cons bundle_v2_38 (list_eq_cons bundle_v2_39 (list_eq_cons bundle_v2_40 (list_eq_cons bundle_v2_41 (list_eq_cons bundle_v2_42 (list_eq_cons bundle_v2_43 (list_eq_cons bundle_v2_44 (list_eq_cons bundle_v2_45 (list_eq_cons bundle_v2_46 (list_eq_cons bundle_v2_47 (list_eq_cons bundle_v2_48 (list_eq_cons bundle_v2_49 (list_eq_cons bundle_v2_50 (list_eq_cons bundle_v2_51 (list_eq_cons bundle_v2_52 (list_eq_cons bundle_v2_53 (list_eq_cons bundle_v2_54 (list_eq_cons bundle_v2_55 (list_eq_cons bundle_v2_56 (list_eq_cons bundle_v2_57 (list_eq_cons bundle_v2_58 (list_eq_cons bundle_v2_59 (rfl))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))
theorem bundle_v2_wrong_exact : wrongIndices bundleV2LogitsTable [1, 2, 0, 3, 0, 2, 3, 1, 0, 0, 3, 0, 2, 1, 0, 0, 1, 3, 2, 0, 2, 3, 1, 0, 0, 3, 0, 2, 1, 0, 0, 1, 3, 2, 0, 1, 2, 0, 3, 0, 3, 0, 2, 1, 0, 0, 1, 3, 2, 0, 1, 2, 0, 3, 0, 2, 3, 1, 0, 0] = [] := by
  rw [bundle_v2_logit_table]
  rfl
def bundleV1LogitsTable : List Vec := [resumeV2Logits model (visit1State model 0 false Op.ID) Op.ID, resumeV2Logits model (visit1State model 0 false Op.ID) Op.INC, resumeV2Logits model (visit1State model 0 false Op.ID) Op.DEC, resumeV2Logits model (visit1State model 0 false Op.ID) Op.ADD2, resumeV2Logits model (visit1State model 0 false Op.ID) Op.RST0, resumeV2Logits model (visit1State model 1 true Op.ID) Op.ID, resumeV2Logits model (visit1State model 1 true Op.ID) Op.INC, resumeV2Logits model (visit1State model 1 true Op.ID) Op.DEC, resumeV2Logits model (visit1State model 1 true Op.ID) Op.ADD2, resumeV2Logits model (visit1State model 1 true Op.ID) Op.RST0, resumeV2Logits model (visit1State model 2 false Op.ID) Op.ID, resumeV2Logits model (visit1State model 2 false Op.ID) Op.INC, resumeV2Logits model (visit1State model 2 false Op.ID) Op.DEC, resumeV2Logits model (visit1State model 2 false Op.ID) Op.ADD2, resumeV2Logits model (visit1State model 2 false Op.ID) Op.RST0, resumeV2Logits model (visit1State model 3 true Op.ID) Op.ID, resumeV2Logits model (visit1State model 3 true Op.ID) Op.INC, resumeV2Logits model (visit1State model 3 true Op.ID) Op.DEC, resumeV2Logits model (visit1State model 3 true Op.ID) Op.ADD2, resumeV2Logits model (visit1State model 3 true Op.ID) Op.RST0]
theorem bundle_v1_logit_table : bundleV1LogitsTable = [[255, 29, (-256), (-75)], [10, 277, 30, (-339)], [88, (-367), (-11), 293], [(-300), (-99), 315, 92], [535, (-230), (-449), 127], [(-89), 267, 23, (-246)], [(-110), (-59), 146, 37], [191, 85, (-223), (-88)], [154, (-140), (-156), 155], [391, (-237), (-360), 194], [(-339), 27, 296, 4], [(-11), (-262), 42, 256], [(-26), 265, (-19), (-271)], [413, 1, (-476), 47], [239, 3, (-264), (-18)], [89, (-337), (-49), 296], [191, 28, (-162), (-85)], [(-158), (-60), 228, (-34)], [(-120), 252, 104, (-277)], [451, 168, (-426), (-272)]] := list_eq_cons bundle_v1_0 (list_eq_cons bundle_v1_1 (list_eq_cons bundle_v1_2 (list_eq_cons bundle_v1_3 (list_eq_cons bundle_v1_4 (list_eq_cons bundle_v1_5 (list_eq_cons bundle_v1_6 (list_eq_cons bundle_v1_7 (list_eq_cons bundle_v1_8 (list_eq_cons bundle_v1_9 (list_eq_cons bundle_v1_10 (list_eq_cons bundle_v1_11 (list_eq_cons bundle_v1_12 (list_eq_cons bundle_v1_13 (list_eq_cons bundle_v1_14 (list_eq_cons bundle_v1_15 (list_eq_cons bundle_v1_16 (list_eq_cons bundle_v1_17 (list_eq_cons bundle_v1_18 (list_eq_cons bundle_v1_19 (rfl))))))))))))))))))))
theorem bundle_v1_wrong_exact : wrongIndices bundleV1LogitsTable [0, 1, 3, 2, 0, 1, 2, 0, 3, 0, 2, 3, 1, 0, 0, 3, 0, 2, 1, 0] = [] := by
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
