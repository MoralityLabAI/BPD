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
-- Exact exported model SHA-256: cc8debcd82c8e08ec7c9684498131ac6de926174f9fa4712e59d9afc896f6ee6
-- Exact exported transport spec SHA-256: 746d71a966813259ddfd5e13f383a0bbae2cc6fbba4ced9be1bcb0c32433937d
def block1 : Block := {
  attentionWeight := [[(-12), 43, 0, 13, (-121), 76, 29, (-13)], [10, 22, 1, 26, 1, (-113), 210, 23], [(-22), (-66), (-8), (-80), (-130), 141, (-10), 21], [(-5), (-52), 0, (-7), 58, 18, (-44), (-8)], [(-1), (-29), 0, (-89), 0, (-102), (-18), 9], [51, 10, 1, (-94), (-129), (-25), 23, 24], [(-26), 21, (-1), 116, 41, (-46), (-2), (-10)], [33, 7, 2, 5, (-25), (-90), 181, (-56)]],
  attentionBias := [(-2), (-4), 11, (-10), 3, 28, (-19), (-29)],
  mlpInWeight := [[10, 10, 3, (-64), (-23), 109, 107, 1], [(-41), (-9), (-2), 62, 85, (-65), 4, (-7)], [26, (-35), (-8), 60, 97, (-14), (-19), 8], [(-4), 2, (-2), (-6), (-3), 9, (-2), (-12)], [(-11), 7, (-1), (-40), (-125), (-174), (-6), 26], [13, 8, (-7), (-12), 10, (-10), 9, 6], [36, 19, (-10), (-37), (-7), 56, 192, 27], [(-20), 6, 3, (-68), (-125), (-78), 38, 24], [5, (-48), 17, (-52), (-60), (-47), 25, 43], [(-12), (-29), 3, 36, (-8), (-48), (-129), (-20)], [39, (-38), 18, (-21), 53, 53, (-17), 44], [61, (-73), 22, (-61), (-17), (-21), 42, 87], [5, 2, 7, (-18), 1, 3, 10, (-2)], [2, 3, 6, (-17), 1, 2, (-13), (-12)], [(-13), (-4), (-2), (-15), (-32), 11, (-4), (-4)], [1, 4, (-2), (-9), 7, (-1), (-1), (-12)], [(-29), 38, (-14), (-41), (-82), (-134), 89, 40], [0, (-3), (-2), 5, (-3), 7, 17, (-13)], [69, (-89), 13, (-19), (-30), (-6), 100, 22], [50, 7, (-1), (-57), (-112), (-14), 25, 23], [49, 16, (-4), 30, 34, 65, (-24), (-30)], [(-22), (-9), (-20), 0, 20, (-18), 205, (-2)], [(-27), (-36), 2, 27, (-39), (-169), 17, (-1)], [5, (-3), 0, (-74), (-110), 70, (-17), 18]],
  mlpInBias := [(-34), (-29), (-45), (-30), (-19), (-49), (-73), (-58), (-82), (-32), (-14), (-56), (-25), (-35), (-38), (-24), (-37), (-27), (-86), (-68), (-14), (-10), (-10), 13],
  mlpOutWeight := [[(-82), 78, 58, (-5), (-52), 20, (-107), (-96), (-9), 93, (-24), 68, 4, 27, (-5), 10, 91, 1, (-132), 3, (-21), 97, (-46), 57], [(-31), (-71), (-45), 2, (-141), 10, (-129), 82, (-106), 43, 24, 55, 0, 23, 4, (-8), (-38), 5, (-129), 150, (-89), 78, 131, 25], [15, 71, 103, 3, 17, 11, (-78), (-132), 53, 19, (-111), 93, 21, 31, 15, (-1), 62, 17, (-86), (-41), 68, 85, (-35), 51], [(-4), 0, 17, (-2), 15, (-11), 7, (-8), 39, 1, (-3), (-1), 32, (-9), (-14), 4, 12, 12, (-20), (-22), 30, 5, (-20), 20], [(-9), (-27), (-22), 8, (-8), (-24), (-25), (-9), 9, 8, (-1), (-20), 9, (-4), 3, 7, 5, 0, (-11), 35, (-25), 24, 26, 19], [3, 12, (-17), (-7), 12, (-3), 9, 12, 15, (-12), 9, (-19), (-22), (-3), 1, 1, 0, (-4), 5, (-2), (-8), 0, 5, (-27)], [(-10), 15, (-1), 2, 10, 18, 38, (-2), (-14), 6, 26, 17, 6, (-23), 0, 12, (-18), (-24), 22, (-29), 23, (-31), (-26), (-14)], [(-9), (-58), (-44), (-9), 38, 3, 63, 111, 3, (-36), 79, (-98), (-7), (-11), 19, (-16), (-72), (-2), 31, 1, 19, (-3), 68, (-35)]],
  mlpOutBias := [(-32), (-29), (-39), (-5), (-20), (-1), 18, 32]
}
def block2 : Block := block1
def block3 : Block := block1
def model : Model := {
  scale := 64, depth := 2,
  b1 := block1, b2 := block2, b3 := block3,
  headWeight := [[255, 56, 134, (-8), (-133), (-179), 57, (-187)], [91, 315, (-30), (-99), 110, 10, (-3), 160], [(-301), (-10), (-168), 25, 28, 103, 50, 110], [(-71), (-388), 87, 69, 27, 71, (-97), (-64)]],
  headBias := [(-17), 14, (-24), 28],
  tied := true
}
def mInt : List Vec := [[28, (-24)], [(-6), 18], [(-277), (-56)], [(-3), 6], [1, 2], [2, 1], [2, 3], [(-10), (-5)], [17, (-17)], [(-2), (-3)], [(-260), (-45)], [(-3), 5], [0, 2], [(-4), 5], [10, (-2)], [(-4), 9], [88, 29], [10, 70], [(-16), 45], [6, 17], [3, (-7)], [(-2), 3], [6, (-1)], [(-1), 10]]
def sham0Int : List Vec := [[(-4), 9], [10, 70], [6, 17], [88, 29], [(-3), 5], [(-16), 45], [(-10), (-5)], [(-2), 3], [6, (-1)], [(-3), 6], [(-4), 5], [(-260), (-45)], [2, 1], [1, 2], [(-6), 18], [3, (-7)], [(-1), 10], [10, (-2)], [(-277), (-56)], [(-2), (-3)], [17, (-17)], [28, (-24)], [2, 3], [0, 2]]
theorem model_well_formed : wellFormed model = true := by decide
theorem v1_0 : visit1State model 0 false Op.ID = [[86, (-7), 93, 24, (-32), (-39), (-15), (-63)], [69, (-29), 23, 23, (-38), (-31), (-11), (-78)], [(-22), (-175), 190, 125, (-81), 25, 15, (-56)], [60, 4, 68, 20, (-23), (-33), (-23), (-4)]] := rfl
theorem v1_1 : visit1State model 1 true Op.ID = [[(-26), 53, 19, 7, (-34), (-30), (-19), (-16)], [(-3), 12, 73, 1, (-29), (-32), (-21), (-29)], [(-21), (-165), 181, 111, (-83), 13, 17, (-74)], [(-1), 64, 15, 3, (-25), (-39), (-26), 32]] := rfl
theorem v1_2 : visit1State model 2 false Op.ID = [[(-155), 13, (-33), (-4), (-28), (-15), (-11), 88], [(-44), (-51), (-39), 6, (-33), (-23), (-5), 16], [(-12), (-157), 145, 109, (-81), 17, 33, (-54)], [(-64), (-4), 1, 7, (-26), (-25), (-14), 106]] := rfl
theorem v1_3 : visit1State model 3 true Op.ID = [[(-2), (-23), 1, (-8), (-15), (-28), (-11), (-22)], [43, 4, 118, 13, (-28), (-26), (-9), (-54)], [5, (-159), 157, 123, (-76), 27, 30, (-45)], [6, (-70), 70, 25, (-30), (-24), (-10), 26]] := rfl
theorem v2_0 : visit2State model 0 false Op.ID Op.ID = [[(-8), (-44), 50, 3, (-53), (-52), 24, (-64)], [(-52), (-112), (-8), 7, (-49), (-44), 5, (-75)], [(-259), (-334), (-18), 128, (-96), 71, 87, 150], [106, 111, 63, 6, (-37), (-55), 12, (-52)]] := by
  unfold visit2State
  rw [v1_0]
  rfl
theorem v2_1 : visit2State model 0 false Op.ID Op.INC = [[(-10), 92, 35, 17, (-39), (-34), 27, 36], [(-72), (-1), (-34), 24, (-38), (-23), 14, 38], [(-333), (-386), (-31), 93, (-64), 93, 123, 344], [9, 154, (-13), 6, (-31), (-33), 31, 71]] := by
  unfold visit2State
  rw [v1_0]
  rfl
theorem v2_2 : visit2State model 3 true Op.ID Op.DEC = [[(-17), (-29), (-30), (-17), 0, 1, 3, (-20)], [(-14), (-134), 107, 25, (-46), (-2), 40, (-54)], [207, (-196), 205, 114, (-58), (-10), 18, (-127)], [(-149), (-116), (-94), (-21), (-35), (-5), 58, 64]] := by
  unfold visit2State
  rw [v1_3]
  rfl
theorem v2_3 : visit2State model 1 true Op.ID Op.ADD2 = [[(-45), (-29), 38, (-16), (-5), 3, (-1), (-30)], [(-87), (-47), 47, (-31), (-8), (-1), 13, (-8)], [189, 13, 72, 28, 38, 2, 20, 25], [(-21), (-81), 1, (-16), (-7), (-4), 9, 6]] := by
  unfold visit2State
  rw [v1_1]
  rfl
theorem clean_0 : resumeV2Logits model (visit2State model 0 false Op.ID Op.ID) Op.ID = [(-923), 101, 1050, (-157)] := by
  rw [v2_0, resumeV2Logits_query_eq]
  rfl
theorem clean_1 : resumeV2Logits model (visit2State model 0 false Op.ID Op.ID) Op.INC = [(-2046), (-431), 2199, 434] := by
  rw [v2_0, resumeV2Logits_query_eq]
  rfl
theorem clean_2 : resumeV2Logits model (visit2State model 0 false Op.ID Op.ID) Op.DEC = [(-1607), (-930), 1722, 999] := by
  rw [v2_0, resumeV2Logits_query_eq]
  rfl
theorem clean_3 : resumeV2Logits model (visit2State model 0 false Op.ID Op.ID) Op.ADD2 = [(-2332), (-1430), 2363, 1673] := by
  rw [v2_0, resumeV2Logits_query_eq]
  rfl
theorem clean_4 : resumeV2Logits model (visit2State model 0 false Op.ID Op.ID) Op.RST0 = [(-912), 415, 901, (-324)] := by
  rw [v2_0, resumeV2Logits_query_eq]
  rfl
theorem clean_5 : resumeV2Logits model (visit2State model 0 false Op.ID Op.INC) Op.ID = [(-4292), 554, 4266, (-356)] := by
  rw [v2_1, resumeV2Logits_query_eq]
  rfl
theorem clean_6 : resumeV2Logits model (visit2State model 0 false Op.ID Op.INC) Op.INC = [(-4799), 285, 4724, 21] := by
  rw [v2_1, resumeV2Logits_query_eq]
  rfl
theorem clean_7 : resumeV2Logits model (visit2State model 0 false Op.ID Op.INC) Op.DEC = [(-3314), 90, 3244, 156] := by
  rw [v2_1, resumeV2Logits_query_eq]
  rfl
theorem clean_8 : resumeV2Logits model (visit2State model 0 false Op.ID Op.INC) Op.ADD2 = [(-3867), (-171), 3752, 521] := by
  rw [v2_1, resumeV2Logits_query_eq]
  rfl
theorem clean_9 : resumeV2Logits model (visit2State model 0 false Op.ID Op.INC) Op.RST0 = [(-3480), 343, 3688, (-407)] := by
  rw [v2_1, resumeV2Logits_query_eq]
  rfl
theorem clean_10 : resumeV2Logits model (visit2State model 3 true Op.ID Op.DEC) Op.ID = [(-489), 357, 0, 283] := by
  rw [v2_2, resumeV2Logits_query_eq]
  rfl
theorem clean_11 : resumeV2Logits model (visit2State model 3 true Op.ID Op.DEC) Op.INC = [248, (-253), (-743), 883] := by
  rw [v2_2, resumeV2Logits_query_eq]
  rfl
theorem clean_12 : resumeV2Logits model (visit2State model 3 true Op.ID Op.DEC) Op.DEC = [411, 1193, (-972), (-574)] := by
  rw [v2_2, resumeV2Logits_query_eq]
  rfl
theorem clean_13 : resumeV2Logits model (visit2State model 3 true Op.ID Op.DEC) Op.ADD2 = [935, 587, (-1488), 19] := by
  rw [v2_2, resumeV2Logits_query_eq]
  rfl
theorem clean_14 : resumeV2Logits model (visit2State model 3 true Op.ID Op.DEC) Op.RST0 = [(-227), 80, 90, 139] := by
  rw [v2_2, resumeV2Logits_query_eq]
  rfl
theorem clean_15 : resumeV2Logits model (visit2State model 1 true Op.ID Op.ADD2) Op.ID = [(-189), 427, 170, (-405)] := by
  rw [v2_3, resumeV2Logits_query_eq]
  rfl
theorem clean_16 : resumeV2Logits model (visit2State model 1 true Op.ID Op.ADD2) Op.INC = [(-417), 45, 359, 58] := by
  rw [v2_3, resumeV2Logits_query_eq]
  rfl
theorem clean_17 : resumeV2Logits model (visit2State model 1 true Op.ID Op.ADD2) Op.DEC = [243, (-256), (-329), 375] := by
  rw [v2_3, resumeV2Logits_query_eq]
  rfl
theorem clean_18 : resumeV2Logits model (visit2State model 1 true Op.ID Op.ADD2) Op.ADD2 = [(-47), (-353), (-103), 567] := by
  rw [v2_3, resumeV2Logits_query_eq]
  rfl
theorem clean_19 : resumeV2Logits model (visit2State model 1 true Op.ID Op.ADD2) Op.RST0 = [694, 166, (-843), (-66)] := by
  rw [v2_3, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_0 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [[(-95), (-72), 12, (-24), (-55), (-60), 28, (-63)], [(-151), (-133), (-83), (-21), (-53), (-50), 18, (-54)], [(-300), (-396), (-32), 117, (-106), 64, 99, 160], [2, 126, 10, 10, (-11), (-28), (-49), 49]] := by
  rw [v1_0, v1_1]
  rfl
theorem v1p_0 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID = [(-37), 344, (-77), (-205)] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_0, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_1 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [[(-122), 43, (-45), (-7), (-51), (-40), 45, 54], [(-149), 3, (-99), (-3), (-42), (-32), 23, 54], [(-289), (-421), 18, 84, (-64), 80, 117, 278], [(-92), 30, (-53), 10, (-19), (-8), (-24), 91]] := by
  rw [v1_0, v1_1]
  rfl
theorem v1p_1 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC = [(-1004), (-284), 879, 504] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_1, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_2 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [[(-109), (-155), 17, (-16), (-56), (-49), 41, (-26)], [(-150), (-187), (-90), (-15), (-49), (-39), 31, (-9)], [(-216), (-309), 6, 113, (-86), 63, 84, 130], [(-145), (-28), (-9), 19, (-32), (-13), (-17), 155]] := by
  rw [v1_0, v1_2]
  rfl
theorem v1p_2 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID = [(-202), 208, (-40), 147] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_2, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_3 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [[(-62), (-25), 12, 4, (-49), (-36), 50, 32], [(-80), (-49), (-51), 8, (-37), (-25), 28, 44], [(-228), (-394), 36, 85, (-49), 85, 109, 278], [14, (-39), 85, 32, (-20), (-11), (-23), 53]] := by
  rw [v1_0, v1_2]
  rfl
theorem v1p_3 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC = [172, 979, (-157), (-1020)] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_3, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_4 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [[(-25), (-154), 49, 21, (-68), (-39), 43, (-32)], [(-53), (-205), (-31), 24, (-61), (-30), 30, (-32)], [(-182), (-250), 13, 124, (-77), 72, 73, 121], [(-15), (-126), 37, 13, (-54), (-37), 45, (-17)]] := by
  rw [v1_0, v1_3]
  rfl
theorem v1p_4 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID = [(-11), (-929), 139, 945] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_4, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_5 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [[44, 63, 64, 27, (-37), (-27), 28, 35], [(-9), (-23), 8, 33, (-39), (-18), 17, 23], [(-267), (-299), (-9), 87, (-45), 93, 112, 325], [112, 79, 72, 16, (-40), (-34), 45, 5]] := by
  rw [v1_0, v1_3]
  rfl
theorem v1p_5 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC = [(-3520), 463, 3978, (-769)] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_5, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_6 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [[26, 36, 71, 4, (-29), (-34), (-27), (-84)], [65, 3, 140, (-1), (-24), (-39), (-28), (-109)], [(-224), (-337), 73, 116, (-90), 68, 78, 63], [100, 70, 31, (-23), (-24), (-62), 6, (-65)]] := by
  rw [v1_1, v1_0]
  rfl
theorem v1p_6 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID = [(-207), 444, 402, (-669)] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_6, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_7 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [[(-46), 60, 34, (-11), (-17), (-19), (-25), (-40)], [(-25), 60, 102, (-22), (-7), (-25), (-26), (-47)], [(-347), (-381), 24, 74, (-62), 90, 125, 288], [33, 167, (-35), (-28), (-11), (-44), 16, 36]] := by
  rw [v1_1, v1_0]
  rfl
theorem v1p_7 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC = [(-2235), (-104), 2189, 257] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_7, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_8 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [[(-48), (-31), (-5), 0, (-39), (-26), (-2), 0], [(-3), (-21), 63, (-14), (-23), (-32), (-11), (-28)], [(-186), (-317), 94, 103, (-83), 59, 77, 42], [(-150), (-45), (-53), (-12), (-19), (-20), (-23), 148]] := by
  rw [v1_1, v1_2]
  rfl
theorem v1p_8 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID = [(-489), 58, 276, 245] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_8, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_9 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [[(-21), (-3), 25, (-5), (-21), (-15), (-17), (-17)], [(-36), 27, 47, (-28), (-14), (-24), (-8), (-18)], [(-268), (-361), 50, 66, (-46), 80, 120, 264], [10, (-76), 46, 3, (-11), (-18), (-27), 43]] := by
  rw [v1_1, v1_2]
  rfl
theorem v1p_9 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC = [200, 465, (-233), (-472)] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_9, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_10 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [[24, (-18), 63, 10, (-35), (-26), (-6), (-72)], [78, (-30), 125, 4, (-30), (-33), (-5), (-99)], [(-158), (-265), 96, 112, (-73), 70, 68, 40], [(-18), (-152), 2, (-20), (-39), (-45), 39, (-30)]] := by
  rw [v1_1, v1_3]
  rfl
theorem v1p_10 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID = [(-494), (-1825), 647, 1864] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_10, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_11 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [[4, 62, 56, (-6), (-14), (-16), (-14), (-49)], [(-8), 27, 90, (-15), (-14), (-18), (-6), (-32)], [(-254), (-290), 65, 77, (-37), 82, 109, 253], [118, 64, 35, (-15), (-26), (-43), 36, (-19)]] := by
  rw [v1_1, v1_3]
  rfl
theorem v1p_11 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC = [(-1861), 321, 2257, (-656)] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_11, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_12 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [[(-151), 5, 14, 1, (-30), (-15), (-19), 53], [41, 2, 60, (-2), (-21), (-31), (-12), (-88)], [(-141), (-287), 245, 123, (-89), 58, 55, (-50)], [103, 68, 90, (-7), (-35), (-55), 24, (-42)]] := by
  rw [v1_2, v1_0]
  rfl
theorem v1p_12 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID = [(-1385), (-546), 1659, 396] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_12, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_13 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [[(-66), 82, 86, (-1), (-3), (-8), (-51), (-1)], [(-20), 16, 68, (-11), (-14), (-18), (-10), (-52)], [(-242), (-261), 144, 78, (-52), 68, 107, 167], [31, 165, 18, (-16), (-22), (-38), 33, 57]] := by
  rw [v1_2, v1_0]
  rfl
theorem v1p_13 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC = [(-3087), 42, 2943, 267] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_13, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_14 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [[(-169), (-9), 2, 0, (-30), (-12), (-34), 96], [(-97), (-43), (-15), (-15), (-31), (-24), (-10), 13], [(-135), (-282), 264, 111, (-92), 44, 51, (-85)], [(-3), 69, 37, (-2), (-11), (-28), (-36), 51]] := by
  rw [v1_2, v1_1]
  rfl
theorem v1p_14 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID = [403, (-205), (-436), 258] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_14, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_15 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [[(-41), 56, 112, 5, (-3), (-6), (-69), 20], [(-14), 24, 64, (-11), (-15), (-20), (-22), (-22)], [(-265), (-294), 130, 70, (-61), 66, 118, 192], [(-79), 2, (-10), (-5), (-14), (-10), (-20), 81]] := by
  rw [v1_2, v1_1]
  rfl
theorem v1p_15 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC = [(-351), (-40), 229, 203] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_15, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_16 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [[(-186), 45, 12, (-8), (-17), (-8), (-21), 86], [(-12), 71, 29, (-14), (-6), (-24), (-18), (-30)], [(-129), (-283), 227, 122, (-86), 62, 64, (-41)], [(-54), (-126), 58, (-9), (-42), (-37), 44, 12]] := by
  rw [v1_2, v1_3]
  rfl
theorem v1p_16 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID = [(-2349), (-1024), 2066, 1674] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_16, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_17 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [[(-51), 37, 89, 6, (-2), (-4), (-30), 5], [(-15), 10, 40, (-7), (-14), (-14), 7, (-28)], [(-116), (-156), 203, 89, (-19), 48, 86, 118], [98, 67, 84, (-5), (-34), (-38), 51, 8]] := by
  rw [v1_2, v1_3]
  rfl
theorem v1p_17 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC = [(-1844), 195, 2062, (-308)] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_17, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_18 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [[73, 9, 55, (-4), (-13), (-36), (-30), (-75)], [49, (-9), 173, 21, (-36), (-36), (-15), (-77)], [(-151), (-241), 92, 123, (-79), 59, 53, 63], [91, 105, 91, 9, (-40), (-54), 15, (-51)]] := by
  rw [v1_3, v1_0]
  rfl
theorem v1p_18 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID = [(-1324), 287, 1505, (-427)] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_18, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_19 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [[(-53), 12, (-11), (-19), (-8), (-19), (-10), 16], [(-40), 48, 119, 9, (-25), (-20), (-3), 9], [(-302), (-325), 16, 82, (-62), 80, 111, 280], [(-10), 148, 7, 10, (-36), (-31), 36, 75]] := by
  rw [v1_3, v1_0]
  rfl
theorem v1p_19 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC = [(-3411), (-50), 3250, 406] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_19, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_20 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [[(-42), 5, (-35), (-27), (-17), (-38), (-23), (-14)], [(-52), (-14), 86, (-8), (-31), (-41), (-14), (-41)], [(-207), (-313), 61, 114, (-97), 50, 74, 68], [(-10), 133, 29, 15, (-15), (-26), (-48), 56]] := by
  rw [v1_3, v1_1]
  rfl
theorem v1p_20 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID = [277, (-197), (-308), 231] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_20, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_21 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [[(-78), 24, (-61), (-26), (-5), (-20), (-23), 48], [(-121), 81, 28, (-12), (-25), (-26), 1, 47], [(-244), (-375), 54, 84, (-62), 73, 106, 245], [(-117), 22, (-43), 15, (-26), (-5), (-19), 106]] := by
  rw [v1_3, v1_1]
  rfl
theorem v1p_21 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC = [147, (-107), (-358), 342] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_21, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_22 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [[(-71), (-68), (-44), (-19), (-20), (-27), (-4), 47], [(-50), (-103), 89, 0, (-39), (-32), 12, (-16)], [(-138), (-239), 88, 108, (-80), 49, 63, 39], [(-158), (-21), 8, 24, (-35), (-10), (-16), 170]] := by
  rw [v1_3, v1_2]
  rfl
theorem v1p_22 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID = [(-862), 114, 653, 231] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_22, resumeV2Logits_query_eq]
  rfl
theorem v1p_mid_23 : stepVisit model.scale model.b2 (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [[3, (-31), 18, (-10), (-8), (-19), (-10), 20], [(-50), 29, 84, (-3), (-28), (-24), 14, 18], [(-167), (-292), 70, 79, (-43), 73, 97, 231], [1, (-45), 107, 38, (-27), (-9), (-20), 64]] := by
  rw [v1_3, v1_2]
  rfl
theorem v1p_23 : resumeV1ToV3Logits model (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC = [689, 509, (-706), (-529)] := by
  unfold resumeV1ToV3Logits
  rw [v1p_mid_23, resumeV2Logits_query_eq]
  rfl
theorem sham_dose_0 : let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); l2Sq (transportDelta model.scale sham0Int d.1 d.2) = l2Sq (transportDelta model.scale mInt d.1 d.2) := by
  rw [v1_0, v1_1]
  rfl
theorem raw_st_0 : addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2) = [[(-8), (-44), 50, 3, (-53), (-52), 24, (-64)], [(-52), (-112), (-8), 7, (-49), (-44), 5, (-75)], [(-259), (-334), (-18), 128, (-96), 71, 87, 150], [45, 171, 63, 6, (-37), (-55), 12, (-52)]] := by
  rw [v2_0, v1_0, v1_1]
  rfl
theorem trans_st_0 : addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2) = [[(-58), (-22), 261, 11, (-53), (-53), 24, (-60)], [(-85), (-113), 197, 14, (-48), (-36), (-7), (-63)], [(-259), (-334), (-18), 128, (-96), 71, 87, 150], [49, 167, 120, 16, (-47), (-51), 5, (-42)]] := by
  rw [v2_0, v1_0, v1_1]
  rfl
theorem sham_st_0 : addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2) = [[4, 12, 60, (-54), (-46), 5, 28, (-60)], [(-59), (-104), 0, 212, (-50), (-44), 27, (-85)], [(-259), (-334), (-18), 128, (-96), 71, 87, 150], [116, 99, 274, 5, (-70), (-105), 12, (-51)]] := by
  rw [v2_0, v1_0, v1_1]
  rfl
theorem raw_0 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [(-1757), (-344), 1828, 399] := by
  rw [raw_st_0, resumeV2Logits_query_eq]
  rfl
theorem trans_0 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID = [(-2150), (-136), 2168, 251] := by
  rw [trans_st_0, resumeV2Logits_query_eq]
  rfl
theorem sham_0 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID = [(-4296), (-1530), 4195, 2046] := by
  rw [sham_st_0, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_0 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 0 false Op.ID Op.INC)) Op.ID = [(-4292), 554, 4266, (-356)] := by
  have h := clean_5
  rw [v2_0, v2_1, upstream_bundle_matches_donor]
  rw [v2_1] at h
  exact h
theorem raw_1 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [(-2315), (-639), 2353, 785] := by
  rw [raw_st_0, resumeV2Logits_query_eq]
  rfl
theorem trans_1 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC = [(-2697), (-414), 2675, 628] := by
  rw [trans_st_0, resumeV2Logits_query_eq]
  rfl
theorem sham_1 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC = [(-3221), (-1104), 3072, 1580] := by
  rw [sham_st_0, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_1 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 0 false Op.ID Op.INC)) Op.INC = [(-4799), 285, 4724, 21] := by
  have h := clean_6
  rw [v2_0, v2_1, upstream_bundle_matches_donor]
  rw [v2_1] at h
  exact h
theorem raw_2 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.DEC = [(-831), (-859), 863, 959] := by
  rw [raw_st_0, resumeV2Logits_query_eq]
  rfl
theorem trans_2 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC = [(-1217), (-617), 1197, 776] := by
  rw [trans_st_0, resumeV2Logits_query_eq]
  rfl
theorem sham_2 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC = [(-3915), (-1439), 3728, 2037] := by
  rw [sham_st_0, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_2 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 0 false Op.ID Op.INC)) Op.DEC = [(-3314), 90, 3244, 156] := by
  have h := clean_7
  rw [v2_0, v2_1, upstream_bundle_matches_donor]
  rw [v2_1] at h
  exact h
theorem raw_3 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2 = [(-1436), (-1226), 1406, 1461] := by
  rw [raw_st_0, resumeV2Logits_query_eq]
  rfl
theorem trans_3 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2 = [(-1742), (-868), 1669, 1137] := by
  rw [trans_st_0, resumeV2Logits_query_eq]
  rfl
theorem sham_3 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2 = [(-2768), (-1206), 2551, 1749] := by
  rw [sham_st_0, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_3 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 0 false Op.ID Op.INC)) Op.ADD2 = [(-3867), (-171), 3752, 521] := by
  have h := clean_8
  rw [v2_0, v2_1, upstream_bundle_matches_donor]
  rw [v2_1] at h
  exact h
theorem raw_4 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.RST0 = [(-291), 75, 351, (-68)] := by
  rw [raw_st_0, resumeV2Logits_query_eq]
  rfl
theorem trans_4 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0 = [(-453), 413, 490, (-399)] := by
  rw [trans_st_0, resumeV2Logits_query_eq]
  rfl
theorem sham_4 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0 = [(-2459), (-934), 2552, 1095] := by
  rw [sham_st_0, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_4 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 0 false Op.ID Op.INC)) Op.RST0 = [(-3480), 343, 3688, (-407)] := by
  have h := clean_9
  rw [v2_0, v2_1, upstream_bundle_matches_donor]
  rw [v2_1] at h
  exact h
theorem sham_dose_1 : let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); l2Sq (transportDelta model.scale sham0Int d.1 d.2) = l2Sq (transportDelta model.scale mInt d.1 d.2) := by
  rw [v1_0, v1_2]
  rfl
theorem raw_st_1 : addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2) = [[(-8), (-44), 50, 3, (-53), (-52), 24, (-64)], [(-52), (-112), (-8), 7, (-49), (-44), 5, (-75)], [(-259), (-334), (-18), 128, (-96), 71, 87, 150], [(-18), 103, 63, 6, (-37), (-55), 12, (-52)]] := by
  rw [v2_0, v1_0, v1_2]
  rfl
theorem trans_st_1 : addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2) = [[(-60), (-35), 593, 8, (-56), (-56), 19, (-44)], [(-83), (-108), 501, 12, (-50), (-37), (-15), (-69)], [(-259), (-334), (-18), 128, (-96), 71, 87, 150], [(-69), 82, 88, (-8), (-42), (-52), 0, (-52)]] := by
  rw [v2_0, v1_0, v1_2]
  rfl
theorem sham_st_1 : addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2) = [[(-2), (-73), 36, (-172), (-48), (-27), 44, (-61)], [(-64), (-107), (-1), 516, (-53), (-47), 14, (-80)], [(-259), (-334), (-18), 128, (-96), 71, 87, 150], [106, 91, 606, 10, (-68), (-107), 7, (-53)]] := by
  rw [v2_0, v1_0, v1_2]
  rfl
theorem raw_5 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [(-826), (-343), 715, 551] := by
  rw [raw_st_1, resumeV2Logits_query_eq]
  rfl
theorem trans_5 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID = [(-281), (-220), 88, 494] := by
  rw [trans_st_1, resumeV2Logits_query_eq]
  rfl
theorem sham_5 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID = [(-8252), (-2389), 7408, 4195] := by
  rw [sham_st_1, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_5 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 3 true Op.ID Op.DEC)) Op.ID = [(-489), 357, 0, 283] := by
  have h := clean_10
  rw [v2_0, v2_2, upstream_bundle_matches_donor]
  rw [v2_2] at h
  exact h
theorem raw_6 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [(-1401), (-666), 1223, 1008] := by
  rw [raw_st_1, resumeV2Logits_query_eq]
  rfl
theorem trans_6 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC = [(-743), (-761), 489, 1167] := by
  rw [trans_st_1, resumeV2Logits_query_eq]
  rfl
theorem sham_6 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC = [(-6933), (-2474), 6056, 4234] := by
  rw [sham_st_1, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_6 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 3 true Op.ID Op.DEC)) Op.INC = [248, (-253), (-743), 883] := by
  have h := clean_11
  rw [v2_0, v2_2, upstream_bundle_matches_donor]
  rw [v2_2] at h
  exact h
theorem raw_7 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.DEC = [139, (-694), (-287), 935] := by
  rw [raw_st_1, resumeV2Logits_query_eq]
  rfl
theorem trans_7 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC = [601, 236, (-836), 28] := by
  rw [trans_st_1, resumeV2Logits_query_eq]
  rfl
theorem sham_7 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC = [(-7839), (-2346), 6921, 4221] := by
  rw [sham_st_1, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_7 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 3 true Op.ID Op.DEC)) Op.DEC = [411, 1193, (-972), (-574)] := by
  have h := clean_12
  rw [v2_0, v2_2, upstream_bundle_matches_donor]
  rw [v2_2] at h
  exact h
theorem raw_8 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2 = [(-449), (-1047), 232, 1427] := by
  rw [raw_st_1, resumeV2Logits_query_eq]
  rfl
theorem trans_8 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2 = [212, (-507), (-500), 899] := by
  rw [trans_st_1, resumeV2Logits_query_eq]
  rfl
theorem sham_8 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2 = [(-6517), (-2416), 5569, 4239] := by
  rw [sham_st_1, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_8 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 3 true Op.ID Op.DEC)) Op.ADD2 = [935, 587, (-1488), 19] := by
  have h := clean_13
  rw [v2_0, v2_2, upstream_bundle_matches_donor]
  rw [v2_2] at h
  exact h
theorem raw_9 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.RST0 = [448, 192, (-465), (-160)] := by
  rw [raw_st_1, resumeV2Logits_query_eq]
  rfl
theorem trans_9 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0 = [322, (-46), (-352), 111] := by
  rw [trans_st_1, resumeV2Logits_query_eq]
  rfl
theorem sham_9 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0 = [(-6517), (-2340), 5956, 3721] := by
  rw [sham_st_1, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_9 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 3 true Op.ID Op.DEC)) Op.RST0 = [(-227), 80, 90, 139] := by
  have h := clean_14
  rw [v2_0, v2_2, upstream_bundle_matches_donor]
  rw [v2_2] at h
  exact h
theorem sham_dose_2 : let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); l2Sq (transportDelta model.scale sham0Int d.1 d.2) = l2Sq (transportDelta model.scale mInt d.1 d.2) := by
  rw [v1_0, v1_3]
  rfl
theorem raw_st_2 : addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2) = [[(-8), (-44), 50, 3, (-53), (-52), 24, (-64)], [(-52), (-112), (-8), 7, (-49), (-44), 5, (-75)], [(-259), (-334), (-18), 128, (-96), 71, 87, 150], [52, 37, 63, 6, (-37), (-55), 12, (-52)]] := by
  rw [v2_0, v1_0, v1_3]
  rfl
theorem trans_st_2 : addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2) = [[(-4), (-60), 348, (-2), (-57), (-55), 18, (-50)], [(-47), (-107), 263, 3, (-52), (-47), (-2), (-83)], [(-259), (-334), (-18), 128, (-96), 71, 87, 150], [(-2), 21, 24, (-19), (-32), (-57), 8, (-63)]] := by
  rw [v2_0, v1_0, v1_3]
  rfl
theorem sham_st_2 : addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2) = [[(-16), (-134), 25, (-105), (-57), (-91), 38, (-66)], [(-56), (-117), (-11), 278, (-52), (-48), (-11), (-70)], [(-259), (-334), (-18), 128, (-96), 71, 87, 150], [95, 104, 361, 11, (-32), (-51), 6, (-55)]] := by
  rw [v2_0, v1_0, v1_3]
  rfl
theorem raw_10 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [(-40), 84, 107, (-124)] := by
  rw [raw_st_2, resumeV2Logits_query_eq]
  rfl
theorem trans_10 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID = [165, 234, (-203), (-191)] := by
  rw [trans_st_2, resumeV2Logits_query_eq]
  rfl
theorem sham_10 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID = [(-1961), (-1265), 1871, 1679] := by
  rw [sham_st_2, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_10 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 1 true Op.ID Op.ADD2)) Op.ID = [(-189), 427, 170, (-405)] := by
  have h := clean_15
  rw [v2_0, v2_3, upstream_bundle_matches_donor]
  rw [v2_3] at h
  exact h
theorem raw_11 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [(-1045), (-311), 1073, 388] := by
  rw [raw_st_2, resumeV2Logits_query_eq]
  rfl
theorem trans_11 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC = [(-913), (-452), 866, 614] := by
  rw [trans_st_2, resumeV2Logits_query_eq]
  rfl
theorem sham_11 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC = [(-1810), (-893), 1684, 1313] := by
  rw [sham_st_2, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_11 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 1 true Op.ID Op.ADD2)) Op.INC = [(-417), 45, 359, 58] := by
  have h := clean_16
  rw [v2_0, v2_3, upstream_bundle_matches_donor]
  rw [v2_3] at h
  exact h
theorem raw_12 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.DEC = [(-686), (-548), 658, 696] := by
  rw [raw_st_2, resumeV2Logits_query_eq]
  rfl
theorem trans_12 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC = [(-94), 225, 24, (-131)] := by
  rw [trans_st_2, resumeV2Logits_query_eq]
  rfl
theorem sham_12 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC = [(-1537), (-1216), 1373, 1699] := by
  rw [sham_st_2, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_12 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 1 true Op.ID Op.ADD2)) Op.DEC = [243, (-256), (-329), 375] := by
  have h := clean_17
  rw [v2_0, v2_3, upstream_bundle_matches_donor]
  rw [v2_3] at h
  exact h
theorem raw_13 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2 = [(-1488), (-1070), 1353, 1422] := by
  rw [raw_st_2, resumeV2Logits_query_eq]
  rfl
theorem trans_13 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2 = [(-1294), (-32), 1169, 289] := by
  rw [trans_st_2, resumeV2Logits_query_eq]
  rfl
theorem sham_13 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2 = [(-1512), (-1359), 1244, 1965] := by
  rw [sham_st_2, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_13 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 1 true Op.ID Op.ADD2)) Op.ADD2 = [(-47), (-353), (-103), 567] := by
  have h := clean_18
  rw [v2_0, v2_3, upstream_bundle_matches_donor]
  rw [v2_3] at h
  exact h
theorem raw_14 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.RST0 = [206, 482, (-287), (-393)] := by
  rw [raw_st_2, resumeV2Logits_query_eq]
  rfl
theorem trans_14 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0 = [(-321), 214, 174, (-24)] := by
  rw [trans_st_2, resumeV2Logits_query_eq]
  rfl
theorem sham_14 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0 = [(-781), (-404), 942, 419] := by
  rw [sham_st_2, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_14 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 1 true Op.ID Op.ADD2)) Op.RST0 = [694, 166, (-843), (-66)] := by
  have h := clean_19
  rw [v2_0, v2_3, upstream_bundle_matches_donor]
  rw [v2_3] at h
  exact h
theorem sham_dose_3 : let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); l2Sq (transportDelta model.scale sham0Int d.1 d.2) = l2Sq (transportDelta model.scale mInt d.1 d.2) := by
  rw [v1_1, v1_0]
  rfl
theorem raw_st_3 : addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2) = [[(-10), 92, 35, 17, (-39), (-34), 27, 36], [(-72), (-1), (-34), 24, (-38), (-23), 14, 38], [(-333), (-386), (-31), 93, (-64), 93, 123, 344], [70, 94, (-13), 6, (-31), (-33), 31, 71]] := by
  rw [v2_1, v1_1, v1_0]
  rfl
theorem trans_st_3 : addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2) = [[39, 69, (-177), 8, (-40), (-34), 26, 31], [(-40), (-1), (-240), 16, (-40), (-32), 25, 25], [(-333), (-386), (-31), 93, (-64), 93, 123, 344], [65, 97, (-71), (-5), (-22), (-38), 37, 60]] := by
  rw [v2_1, v1_1, v1_0]
  rfl
theorem sham_st_3 : addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2) = [[(-23), 35, 24, 73, (-47), (-92), 22, 31], [(-66), (-10), (-43), (-182), (-38), (-24), (-9), 47], [(-333), (-386), (-31), 93, (-64), 93, 123, 344], [(-2), 165, (-225), 6, 1, 16, 30, 69]] := by
  rw [v2_1, v1_1, v1_0]
  rfl
theorem raw_15 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [(-2787), 590, 3082, (-798)] := by
  rw [raw_st_3, resumeV2Logits_query_eq]
  rfl
theorem trans_15 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID = [(-2904), 390, 3189, (-570)] := by
  rw [trans_st_3, resumeV2Logits_query_eq]
  rfl
theorem sham_15 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID = [(-3353), (-2607), 3590, 2732] := by
  rw [sham_st_3, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_15 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 0 false Op.ID Op.ID)) Op.ID = [(-923), 101, 1050, (-157)] := by
  have h := clean_0
  rw [v2_1, v2_0, upstream_bundle_matches_donor]
  rw [v2_0] at h
  exact h
theorem raw_16 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [(-3450), 324, 3669, (-390)] := by
  rw [raw_st_3, resumeV2Logits_query_eq]
  rfl
theorem trans_16 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC = [(-3660), 180, 3882, (-235)] := by
  rw [trans_st_3, resumeV2Logits_query_eq]
  rfl
theorem sham_16 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC = [(-4536), (-3050), 4759, 3302] := by
  rw [sham_st_3, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_16 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 0 false Op.ID Op.ID)) Op.INC = [(-2046), (-431), 2199, 434] := by
  have h := clean_1
  rw [v2_1, v2_0, upstream_bundle_matches_donor]
  rw [v2_0] at h
  exact h
theorem raw_17 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.DEC = [(-2481), 83, 2623, (-92)] := by
  rw [raw_st_3, resumeV2Logits_query_eq]
  rfl
theorem trans_17 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC = [(-2760), (-498), 2843, 613] := by
  rw [trans_st_3, resumeV2Logits_query_eq]
  rfl
theorem sham_17 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC = [(-3530), (-2954), 3663, 3234] := by
  rw [sham_st_3, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_17 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 0 false Op.ID Op.ID)) Op.DEC = [(-1607), (-930), 1722, 999] := by
  have h := clean_2
  rw [v2_1, v2_0, upstream_bundle_matches_donor]
  rw [v2_0] at h
  exact h
theorem raw_18 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2 = [(-3153), (-149), 3223, 276] := by
  rw [raw_st_3, resumeV2Logits_query_eq]
  rfl
theorem trans_18 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2 = [(-3644), (-1003), 3625, 1319] := by
  rw [trans_st_3, resumeV2Logits_query_eq]
  rfl
theorem sham_18 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2 = [(-4941), (-3217), 5072, 3622] := by
  rw [sham_st_3, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_18 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 0 false Op.ID Op.ID)) Op.ADD2 = [(-2332), (-1430), 2363, 1673] := by
  have h := clean_3
  rw [v2_1, v2_0, upstream_bundle_matches_donor]
  rw [v2_0] at h
  exact h
theorem raw_19 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.RST0 = [(-2413), 772, 2843, (-1145)] := by
  rw [raw_st_3, resumeV2Logits_query_eq]
  rfl
theorem trans_19 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0 = [(-2983), (-19), 3282, (-117)] := by
  rw [trans_st_3, resumeV2Logits_query_eq]
  rfl
theorem sham_19 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0 = [(-2699), (-2486), 2743, 2790] := by
  rw [sham_st_3, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_19 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 0 false Op.ID Op.ID)) Op.RST0 = [(-912), 415, 901, (-324)] := by
  have h := clean_4
  rw [v2_1, v2_0, upstream_bundle_matches_donor]
  rw [v2_0] at h
  exact h
theorem sham_dose_4 : let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); l2Sq (transportDelta model.scale sham0Int d.1 d.2) = l2Sq (transportDelta model.scale mInt d.1 d.2) := by
  rw [v1_1, v1_2]
  rfl
theorem raw_st_4 : addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2) = [[(-10), 92, 35, 17, (-39), (-34), 27, 36], [(-72), (-1), (-34), 24, (-38), (-23), 14, 38], [(-333), (-386), (-31), 93, (-64), 93, 123, 344], [(-54), 86, (-13), 6, (-31), (-33), 31, 71]] := by
  rw [v2_1, v1_1, v1_2]
  rfl
theorem trans_st_4 : addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2) = [[(-13), 78, 367, 13, (-43), (-38), 21, 51], [(-71), 4, 269, 21, (-41), (-25), 6, 32], [(-333), (-386), (-31), 93, (-64), 93, 123, 344], [(-109), 69, (-46), (-18), (-27), (-35), 26, 61]] := by
  rw [v2_1, v1_1, v1_2]
  rfl
theorem sham_st_4 : addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2) = [[(-16), 7, 11, (-101), (-42), (-67), 42, 34], [(-77), (-5), (-36), 327, (-42), (-27), 0, 42], [(-333), (-386), (-31), 93, (-64), 93, 123, 344], [(-1), 146, 319, 11, (-30), (-36), 25, 68]] := by
  rw [v2_1, v1_1, v1_2]
  rfl
theorem raw_20 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [(-3382), 148, 3146, 282] := by
  rw [raw_st_4, resumeV2Logits_query_eq]
  rfl
theorem trans_20 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID = [(-2318), (-34), 2055, 457] := by
  rw [trans_st_4, resumeV2Logits_query_eq]
  rfl
theorem sham_20 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID = [(-4743), (-1319), 4103, 2477] := by
  rw [sham_st_4, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_20 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 3 true Op.ID Op.DEC)) Op.ID = [(-489), 357, 0, 283] := by
  have h := clean_10
  rw [v2_1, v2_2, upstream_bundle_matches_donor]
  rw [v2_2] at h
  exact h
theorem raw_21 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [(-3906), (-148), 3627, 682] := by
  rw [raw_st_4, resumeV2Logits_query_eq]
  rfl
theorem trans_21 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC = [(-2896), (-361), 2581, 902] := by
  rw [trans_st_4, resumeV2Logits_query_eq]
  rfl
theorem sham_21 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC = [(-5217), (-1349), 4591, 2521] := by
  rw [sham_st_4, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_21 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 3 true Op.ID Op.DEC)) Op.INC = [248, (-253), (-743), 883] := by
  have h := clean_11
  rw [v2_1, v2_2, upstream_bundle_matches_donor]
  rw [v2_2] at h
  exact h
theorem raw_22 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.DEC = [(-2402), (-312), 2118, 794] := by
  rw [raw_st_4, resumeV2Logits_query_eq]
  rfl
theorem trans_22 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC = [(-1365), (-487), 1061, 953] := by
  rw [trans_st_4, resumeV2Logits_query_eq]
  rfl
theorem sham_22 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC = [(-4339), (-1280), 3629, 2505] := by
  rw [sham_st_4, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_22 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 3 true Op.ID Op.DEC)) Op.DEC = [411, 1193, (-972), (-574)] := by
  have h := clean_12
  rw [v2_1, v2_2, upstream_bundle_matches_donor]
  rw [v2_2] at h
  exact h
theorem raw_23 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2 = [(-2921), (-599), 2587, 1190] := by
  rw [raw_st_4, resumeV2Logits_query_eq]
  rfl
theorem trans_23 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2 = [(-1921), (-820), 1561, 1407] := by
  rw [trans_st_4, resumeV2Logits_query_eq]
  rfl
theorem sham_23 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2 = [(-4838), (-1488), 4156, 2722] := by
  rw [sham_st_4, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_23 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 3 true Op.ID Op.DEC)) Op.ADD2 = [935, 587, (-1488), 19] := by
  have h := clean_13
  rw [v2_1, v2_2, upstream_bundle_matches_donor]
  rw [v2_2] at h
  exact h
theorem raw_24 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.RST0 = [(-2564), 305, 2571, (-188)] := by
  rw [raw_st_4, resumeV2Logits_query_eq]
  rfl
theorem trans_24 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0 = [(-1500), 107, 1489, (-6)] := by
  rw [trans_st_4, resumeV2Logits_query_eq]
  rfl
theorem sham_24 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0 = [(-4085), (-876), 3732, 1654] := by
  rw [sham_st_4, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_24 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 3 true Op.ID Op.DEC)) Op.RST0 = [(-227), 80, 90, 139] := by
  have h := clean_14
  rw [v2_1, v2_2, upstream_bundle_matches_donor]
  rw [v2_2] at h
  exact h
theorem sham_dose_5 : let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); l2Sq (transportDelta model.scale sham0Int d.1 d.2) = l2Sq (transportDelta model.scale mInt d.1 d.2) := by
  rw [v1_1, v1_3]
  rfl
theorem raw_st_5 : addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2) = [[(-10), 92, 35, 17, (-39), (-34), 27, 36], [(-72), (-1), (-34), 24, (-38), (-23), 14, 38], [(-333), (-386), (-31), 93, (-64), 93, 123, 344], [16, 20, (-13), 6, (-31), (-33), 31, 71]] := by
  rw [v2_1, v1_1, v1_3]
  rfl
theorem trans_st_5 : addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2) = [[43, 53, 121, 4, (-44), (-36), 20, 45], [(-35), 5, 31, 13, (-43), (-34), 19, 18], [(-333), (-386), (-31), 93, (-64), 93, 123, 344], [(-43), 8, (-109), (-29), (-17), (-40), 33, 49]] := by
  rw [v2_1, v1_1, v1_3]
  rfl
theorem sham_st_5 : addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2) = [[(-30), (-54), 0, (-35), (-50), (-130), 36, 29], [(-70), (-14), (-45), 89, (-40), (-28), (-25), 52], [(-333), (-386), (-31), 93, (-64), 93, 123, 344], [(-13), 159, 73, 12, 6, 20, 24, 66]] := by
  rw [v2_1, v1_1, v1_3]
  rfl
theorem raw_25 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [(-1765), 375, 1876, (-409)] := by
  rw [raw_st_5, resumeV2Logits_query_eq]
  rfl
theorem trans_25 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID = [(-1713), 232, 1657, (-92)] := by
  rw [trans_st_5, resumeV2Logits_query_eq]
  rfl
theorem sham_25 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID = [(-2108), (-1344), 2088, 1651] := by
  rw [sham_st_5, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_25 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 1 true Op.ID Op.ADD2)) Op.ID = [(-189), 427, 170, (-405)] := by
  have h := clean_15
  rw [v2_1, v2_3, upstream_bundle_matches_donor]
  rw [v2_3] at h
  exact h
theorem raw_26 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [(-2335), 261, 2392, (-190)] := by
  rw [raw_st_5, resumeV2Logits_query_eq]
  rfl
theorem trans_26 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC = [(-2344), (-173), 2221, 457] := by
  rw [trans_st_5, resumeV2Logits_query_eq]
  rfl
theorem sham_26 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC = [(-2780), (-1913), 2670, 2405] := by
  rw [sham_st_5, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_26 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 1 true Op.ID Op.ADD2)) Op.INC = [(-417), 45, 359, 58] := by
  have h := clean_16
  rw [v2_1, v2_3, upstream_bundle_matches_donor]
  rw [v2_3] at h
  exact h
theorem raw_27 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.DEC = [(-1357), 69, 1341, 47] := by
  rw [raw_st_5, resumeV2Logits_query_eq]
  rfl
theorem trans_27 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC = [(-1147), (-828), 958, 1186] := by
  rw [trans_st_5, resumeV2Logits_query_eq]
  rfl
theorem sham_27 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC = [(-1886), (-2425), 1727, 2977] := by
  rw [sham_st_5, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_27 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 1 true Op.ID Op.ADD2)) Op.DEC = [243, (-256), (-329), 375] := by
  have h := clean_17
  rw [v2_1, v2_3, upstream_bundle_matches_donor]
  rw [v2_3] at h
  exact h
theorem raw_28 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2 = [(-2007), (-238), 1916, 500] := by
  rw [raw_st_5, resumeV2Logits_query_eq]
  rfl
theorem trans_28 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2 = [(-1826), (-1424), 1543, 1975] := by
  rw [trans_st_5, resumeV2Logits_query_eq]
  rfl
theorem sham_28 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2 = [(-2560), (-3035), 2311, 3775] := by
  rw [sham_st_5, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_28 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 1 true Op.ID Op.ADD2)) Op.ADD2 = [(-47), (-353), (-103), 567] := by
  have h := clean_18
  rw [v2_1, v2_3, upstream_bundle_matches_donor]
  rw [v2_3] at h
  exact h
theorem raw_29 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.RST0 = [(-1505), 758, 1848, (-1087)] := by
  rw [raw_st_5, resumeV2Logits_query_eq]
  rfl
theorem trans_29 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0 = [(-1768), (-356), 1818, 441] := by
  rw [trans_st_5, resumeV2Logits_query_eq]
  rfl
theorem sham_29 : resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0 = [(-2637), (-2341), 2734, 2649] := by
  rw [sham_st_5, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_29 : resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 1 true Op.ID Op.ADD2)) Op.RST0 = [694, 166, (-843), (-66)] := by
  have h := clean_19
  rw [v2_1, v2_3, upstream_bundle_matches_donor]
  rw [v2_3] at h
  exact h
theorem sham_dose_6 : let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); l2Sq (transportDelta model.scale sham0Int d.1 d.2) = l2Sq (transportDelta model.scale mInt d.1 d.2) := by
  rw [v1_2, v1_0]
  rfl
theorem raw_st_6 : addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2) = [[(-17), (-29), (-30), (-17), 0, 1, 3, (-20)], [(-14), (-134), 107, 25, (-46), (-2), 40, (-54)], [207, (-196), 205, 114, (-58), (-10), 18, (-127)], [(-25), (-108), (-94), (-21), (-35), (-5), 58, 64]] := by
  rw [v2_2, v1_2, v1_0]
  rfl
theorem trans_st_6 : addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2) = [[34, (-39), (-574), (-23), 2, 5, 7, (-40)], [16, (-139), (-403), 19, (-46), (-10), 59, (-61)], [207, (-196), 205, 114, (-58), (-10), 18, (-127)], [25, (-88), (-120), (-8), (-31), (-9), 69, 63]] := by
  rw [v2_2, v1_2, v1_0]
  rfl
theorem sham_st_6 : addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2) = [[(-24), (-1), (-17), 157, (-6), (-25), (-17), (-24)], [(-3), (-140), 99, (-485), (-42), 0, 30, (-50)], [207, (-196), 205, 114, (-58), (-10), 18, (-127)], [(-150), (-97), (-638), (-26), (-5), 46, 62, 64]] := by
  rw [v2_2, v1_2, v1_0]
  rfl
theorem raw_30 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [(-296), (-1154), 507, 1057] := by
  rw [raw_st_6, resumeV2Logits_query_eq]
  rfl
theorem trans_30 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID = [(-788), (-718), 1189, 398] := by
  rw [trans_st_6, resumeV2Logits_query_eq]
  rfl
theorem sham_30 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID = [21, (-1432), (-382), 1779] := by
  rw [sham_st_6, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_30 : resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.ID)) Op.ID = [(-923), 101, 1050, (-157)] := by
  have h := clean_0
  rw [v2_2, v2_0, upstream_bundle_matches_donor]
  rw [v2_0] at h
  exact h
theorem raw_31 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [200, (-18), (-69), (-91)] := by
  rw [raw_st_6, resumeV2Logits_query_eq]
  rfl
theorem trans_31 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC = [(-376), 149, 649, (-402)] := by
  rw [trans_st_6, resumeV2Logits_query_eq]
  rfl
theorem sham_31 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC = [(-1593), (-900), 1204, 1349] := by
  rw [sham_st_6, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_31 : resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.ID)) Op.INC = [(-2046), (-431), 2199, 434] := by
  have h := clean_1
  rw [v2_2, v2_0, upstream_bundle_matches_donor]
  rw [v2_0] at h
  exact h
theorem raw_32 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.DEC = [26, (-1271), 27, 1349] := by
  rw [raw_st_6, resumeV2Logits_query_eq]
  rfl
theorem trans_32 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC = [(-909), (-1433), 1127, 1382] := by
  rw [trans_st_6, resumeV2Logits_query_eq]
  rfl
theorem sham_32 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC = [580, (-2533), (-938), 2921] := by
  rw [sham_st_6, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_32 : resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.ID)) Op.DEC = [(-1607), (-930), 1722, 999] := by
  have h := clean_2
  rw [v2_2, v2_0, upstream_bundle_matches_donor]
  rw [v2_0] at h
  exact h
theorem raw_33 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2 = [66, (-294), (-98), 411] := by
  rw [raw_st_6, resumeV2Logits_query_eq]
  rfl
theorem trans_33 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2 = [(-771), (-649), 851, 704] := by
  rw [trans_st_6, resumeV2Logits_query_eq]
  rfl
theorem sham_33 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2 = [(-1034), (-2002), 649, 2490] := by
  rw [sham_st_6, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_33 : resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.ID)) Op.ADD2 = [(-2332), (-1430), 2363, 1673] := by
  have h := clean_3
  rw [v2_2, v2_0, upstream_bundle_matches_donor]
  rw [v2_0] at h
  exact h
theorem raw_34 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.RST0 = [569, (-648), (-442), 546] := by
  rw [raw_st_6, resumeV2Logits_query_eq]
  rfl
theorem trans_34 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0 = [201, (-16), 68, (-271)] := by
  rw [trans_st_6, resumeV2Logits_query_eq]
  rfl
theorem sham_34 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0 = [295, (-1648), (-765), 2119] := by
  rw [sham_st_6, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_34 : resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.ID)) Op.RST0 = [(-912), 415, 901, (-324)] := by
  have h := clean_4
  rw [v2_2, v2_0, upstream_bundle_matches_donor]
  rw [v2_0] at h
  exact h
theorem sham_dose_7 : let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); l2Sq (transportDelta model.scale sham0Int d.1 d.2) = l2Sq (transportDelta model.scale mInt d.1 d.2) := by
  rw [v1_2, v1_1]
  rfl
theorem raw_st_7 : addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2) = [[(-17), (-29), (-30), (-17), 0, 1, 3, (-20)], [(-14), (-134), 107, 25, (-46), (-2), 40, (-54)], [207, (-196), 205, 114, (-58), (-10), 18, (-127)], [(-86), (-48), (-94), (-21), (-35), (-5), 58, 64]] := by
  rw [v2_2, v1_2, v1_1]
  rfl
theorem trans_st_7 : addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2) = [[(-15), (-16), (-363), (-14), 3, 4, 8, (-36)], [(-16), (-140), (-197), 27, (-44), (-1), 47, (-49)], [207, (-196), 205, 114, (-58), (-10), 18, (-127)], [(-32), (-32), (-62), 2, (-40), (-4), 62, 73]] := by
  rw [v2_2, v1_2, v1_1]
  rfl
theorem sham_st_7 : addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2) = [[(-12), 55, (-7), 100, 2, 33, (-13), (-19)], [(-10), (-131), 108, (-279), (-43), 1, 53, (-59)], [207, (-196), 205, 114, (-58), (-10), 18, (-127)], [(-140), (-109), (-427), (-27), (-37), (-3), 63, 66]] := by
  rw [v2_2, v1_2, v1_1]
  rfl
theorem raw_35 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [178, (-388), (-381), 674] := by
  rw [raw_st_7, resumeV2Logits_query_eq]
  rfl
theorem trans_35 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID = [(-818), (-927), 798, 1101] := by
  rw [trans_st_7, resumeV2Logits_query_eq]
  rfl
theorem sham_35 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID = [(-467), 123, 306, (-22)] := by
  rw [sham_st_7, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_35 : resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.INC)) Op.ID = [(-4292), 554, 4266, (-356)] := by
  have h := clean_5
  rw [v2_2, v2_1, upstream_bundle_matches_donor]
  rw [v2_1] at h
  exact h
theorem raw_36 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [(-530), (-410), 320, 742] := by
  rw [raw_st_7, resumeV2Logits_query_eq]
  rfl
theorem trans_36 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC = [(-812), (-233), 738, 421] := by
  rw [trans_st_7, resumeV2Logits_query_eq]
  rfl
theorem sham_36 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC = [(-1421), 394, 1258, (-236)] := by
  rw [sham_st_7, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_36 : resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.INC)) Op.INC = [(-4799), 285, 4724, 21] := by
  have h := clean_6
  rw [v2_2, v2_1, upstream_bundle_matches_donor]
  rw [v2_1] at h
  exact h
theorem raw_37 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.DEC = [489, 202, (-745), 97] := by
  rw [raw_st_7, resumeV2Logits_query_eq]
  rfl
theorem trans_37 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC = [(-304), (-1049), 209, 1298] := by
  rw [trans_st_7, resumeV2Logits_query_eq]
  rfl
theorem sham_37 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC = [(-742), (-430), 613, 544] := by
  rw [sham_st_7, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_37 : resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.INC)) Op.DEC = [(-3314), 90, 3244, 156] := by
  have h := clean_7
  rw [v2_2, v2_1, upstream_bundle_matches_donor]
  rw [v2_1] at h
  exact h
theorem raw_38 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2 = [(-242), (-385), (-93), 854] := by
  rw [raw_st_7, resumeV2Logits_query_eq]
  rfl
theorem trans_38 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2 = [(-398), (-476), 244, 759] := by
  rw [trans_st_7, resumeV2Logits_query_eq]
  rfl
theorem sham_38 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2 = [(-1655), 374, 1451, (-154)] := by
  rw [sham_st_7, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_38 : resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.INC)) Op.ADD2 = [(-3867), (-171), 3752, 521] := by
  have h := clean_8
  rw [v2_2, v2_1, upstream_bundle_matches_donor]
  rw [v2_1] at h
  exact h
theorem raw_39 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.RST0 = [281, 149, (-259), (-160)] := by
  rw [raw_st_7, resumeV2Logits_query_eq]
  rfl
theorem trans_39 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0 = [133, 555, 68, (-781)] := by
  rw [trans_st_7, resumeV2Logits_query_eq]
  rfl
theorem sham_39 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0 = [(-519), 447, 265, (-280)] := by
  rw [sham_st_7, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_39 : resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.INC)) Op.RST0 = [(-3480), 343, 3688, (-407)] := by
  have h := clean_9
  rw [v2_2, v2_1, upstream_bundle_matches_donor]
  rw [v2_1] at h
  exact h
theorem sham_dose_8 : let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); l2Sq (transportDelta model.scale sham0Int d.1 d.2) = l2Sq (transportDelta model.scale mInt d.1 d.2) := by
  rw [v1_2, v1_3]
  rfl
theorem raw_st_8 : addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2) = [[(-17), (-29), (-30), (-17), 0, 1, 3, (-20)], [(-14), (-134), 107, 25, (-46), (-2), 40, (-54)], [207, (-196), 205, 114, (-58), (-10), 18, (-127)], [(-79), (-182), (-94), (-21), (-35), (-5), 58, 64]] := by
  rw [v2_2, v1_2, v1_3]
  rfl
theorem trans_st_8 : addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2) = [[38, (-55), (-276), (-27), (-1), 2, 2, (-26)], [22, (-134), (-131), 16, (-49), (-12), 53, (-68)], [207, (-196), 205, 114, (-58), (-10), 18, (-127)], [(-83), (-178), (-158), (-32), (-25), (-11), 65, 52]] := by
  rw [v2_2, v1_2, v1_3]
  rfl
theorem sham_st_8 : addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2) = [[(-31), (-91), (-41), 49, (-9), (-63), (-3), (-26)], [(-7), (-144), 97, (-213), (-45), (-3), 14, (-44)], [207, (-196), 205, 114, (-58), (-10), 18, (-127)], [(-161), (-103), (-340), (-21), 1, 50, 57, 61]] := by
  rw [v2_2, v1_2, v1_3]
  rfl
theorem raw_40 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [(-1054), (-1231), 1031, 1483] := by
  rw [raw_st_8, resumeV2Logits_query_eq]
  rfl
theorem trans_40 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID = [157, (-637), (-189), 758] := by
  rw [trans_st_8, resumeV2Logits_query_eq]
  rfl
theorem sham_40 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID = [(-220), (-1288), (-1), 1564] := by
  rw [sham_st_8, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_40 : resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 1 true Op.ID Op.ADD2)) Op.ID = [(-189), 427, 170, (-405)] := by
  have h := clean_15
  rw [v2_2, v2_3, upstream_bundle_matches_donor]
  rw [v2_3] at h
  exact h
theorem raw_41 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [713, (-481), (-790), 636] := by
  rw [raw_st_8, resumeV2Logits_query_eq]
  rfl
theorem trans_41 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC = [756, 299, (-859), (-182)] := by
  rw [trans_st_8, resumeV2Logits_query_eq]
  rfl
theorem sham_41 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC = [(-1534), (-731), 1299, 1075] := by
  rw [sham_st_8, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_41 : resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 1 true Op.ID Op.ADD2)) Op.INC = [(-417), 45, 359, 58] := by
  have h := clean_16
  rw [v2_2, v2_3, upstream_bundle_matches_donor]
  rw [v2_3] at h
  exact h
theorem raw_42 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.DEC = [(-438), (-736), 272, 1084] := by
  rw [raw_st_8, resumeV2Logits_query_eq]
  rfl
theorem trans_42 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC = [349, (-359), (-558), 650] := by
  rw [trans_st_8, resumeV2Logits_query_eq]
  rfl
theorem sham_42 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC = [1050, (-2061), (-1357), 2426] := by
  rw [sham_st_8, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_42 : resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 1 true Op.ID Op.ADD2)) Op.DEC = [243, (-256), (-329), 375] := by
  have h := clean_17
  rw [v2_2, v2_3, upstream_bundle_matches_donor]
  rw [v2_3] at h
  exact h
theorem raw_43 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2 = [667, (-47), (-886), 349] := by
  rw [raw_st_8, resumeV2Logits_query_eq]
  rfl
theorem trans_43 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2 = [413, 675, (-648), (-418)] := by
  rw [trans_st_8, resumeV2Logits_query_eq]
  rfl
theorem sham_43 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2 = [72, (-1125), (-485), 1624] := by
  rw [sham_st_8, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_43 : resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 1 true Op.ID Op.ADD2)) Op.ADD2 = [(-47), (-353), (-103), 567] := by
  have h := clean_18
  rw [v2_2, v2_3, upstream_bundle_matches_donor]
  rw [v2_3] at h
  exact h
theorem raw_44 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.RST0 = [(-112), (-1354), 179, 1414] := by
  rw [raw_st_8, resumeV2Logits_query_eq]
  rfl
theorem trans_44 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0 = [89, (-303), (-92), 333] := by
  rw [trans_st_8, resumeV2Logits_query_eq]
  rfl
theorem sham_44 : resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0 = [62, (-1294), (-391), 1670] := by
  rw [sham_st_8, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_44 : resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 1 true Op.ID Op.ADD2)) Op.RST0 = [694, 166, (-843), (-66)] := by
  have h := clean_19
  rw [v2_2, v2_3, upstream_bundle_matches_donor]
  rw [v2_3] at h
  exact h
theorem sham_dose_9 : let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); l2Sq (transportDelta model.scale sham0Int d.1 d.2) = l2Sq (transportDelta model.scale mInt d.1 d.2) := by
  rw [v1_3, v1_0]
  rfl
theorem raw_st_9 : addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2) = [[(-45), (-29), 38, (-16), (-5), 3, (-1), (-30)], [(-87), (-47), 47, (-31), (-8), (-1), 13, (-8)], [189, 13, 72, 28, 38, 2, 20, 25], [33, (-7), 1, (-16), (-7), (-4), 9, 6]] := by
  rw [v2_3, v1_3, v1_0]
  rfl
theorem trans_st_9 : addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2) = [[(-50), (-14), (-261), (-12), (-2), 5, 4, (-45)], [(-93), (-53), (-225), (-28), (-6), 1, 19, (-1)], [189, 13, 72, 28, 38, 2, 20, 25], [86, 8, 39, 8, (-13), (-3), 12, 16]] := by
  rw [v2_3, v1_3, v1_0]
  rfl
theorem sham_st_9 : addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2) = [[(-38), 60, 62, 91, (-2), 41, (-16), (-29)], [(-84), (-43), 49, (-303), (-6), 2, 28, (-14)], [189, 13, 72, 28, 38, 2, 20, 25], [(-11), (-75), (-298), (-22), (-13), (-9), 14, 8]] := by
  rw [v2_3, v1_3, v1_0]
  rfl
theorem raw_45 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [753, (-242), (-798), 267] := by
  rw [raw_st_9, resumeV2Logits_query_eq]
  rfl
theorem trans_45 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID = [710, (-251), (-567), 98] := by
  rw [trans_st_9, resumeV2Logits_query_eq]
  rfl
theorem sham_45 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID = [1420, (-640), (-1630), 736] := by
  rw [sham_st_9, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_45 : resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.ID)) Op.ID = [(-923), 101, 1050, (-157)] := by
  have h := clean_0
  rw [v2_3, v2_0, upstream_bundle_matches_donor]
  rw [v2_0] at h
  exact h
theorem raw_46 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [(-4), 357, (-83), (-271)] := by
  rw [raw_st_9, resumeV2Logits_query_eq]
  rfl
theorem trans_46 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC = [437, 824, (-300), (-1017)] := by
  rw [trans_st_9, resumeV2Logits_query_eq]
  rfl
theorem sham_46 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC = [(-79), (-155), (-166), 356] := by
  rw [sham_st_9, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_46 : resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.ID)) Op.INC = [(-2046), (-431), 2199, 434] := by
  have h := clean_1
  rw [v2_3, v2_0, upstream_bundle_matches_donor]
  rw [v2_0] at h
  exact h
theorem raw_47 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.DEC = [(-18), (-521), (-14), 585] := by
  rw [raw_st_9, resumeV2Logits_query_eq]
  rfl
theorem trans_47 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC = [(-283), (-1288), 383, 1290] := by
  rw [trans_st_9, resumeV2Logits_query_eq]
  rfl
theorem sham_47 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC = [1297, (-1289), (-1480), 1411] := by
  rw [sham_st_9, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_47 : resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.ID)) Op.DEC = [(-1607), (-930), 1722, 999] := by
  have h := clean_2
  rw [v2_3, v2_0, upstream_bundle_matches_donor]
  rw [v2_0] at h
  exact h
theorem raw_48 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2 = [(-642), 79, 590, 14] := by
  rw [raw_st_9, resumeV2Logits_query_eq]
  rfl
theorem trans_48 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2 = [(-838), (-611), 892, 662] := by
  rw [trans_st_9, resumeV2Logits_query_eq]
  rfl
theorem sham_48 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2 = [(-232), (-764), 15, 988] := by
  rw [sham_st_9, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_48 : resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.ID)) Op.ADD2 = [(-2332), (-1430), 2363, 1673] := by
  have h := clean_3
  rw [v2_3, v2_0, upstream_bundle_matches_donor]
  rw [v2_0] at h
  exact h
theorem raw_49 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.RST0 = [433, (-145), (-603), 313] := by
  rw [raw_st_9, resumeV2Logits_query_eq]
  rfl
theorem trans_49 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0 = [838, (-265), (-864), 287] := by
  rw [trans_st_9, resumeV2Logits_query_eq]
  rfl
theorem sham_49 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0 = [1594, (-794), (-1913), 1014] := by
  rw [sham_st_9, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_49 : resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.ID)) Op.RST0 = [(-912), 415, 901, (-324)] := by
  have h := clean_4
  rw [v2_3, v2_0, upstream_bundle_matches_donor]
  rw [v2_0] at h
  exact h
theorem sham_dose_10 : let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); l2Sq (transportDelta model.scale sham0Int d.1 d.2) = l2Sq (transportDelta model.scale mInt d.1 d.2) := by
  rw [v1_3, v1_1]
  rfl
theorem raw_st_10 : addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2) = [[(-45), (-29), 38, (-16), (-5), 3, (-1), (-30)], [(-87), (-47), 47, (-31), (-8), (-1), 13, (-8)], [189, 13, 72, 28, 38, 2, 20, 25], [(-28), 53, 1, (-16), (-7), (-4), 9, 6]] := by
  rw [v2_3, v1_3, v1_1]
  rfl
theorem trans_st_10 : addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2) = [[(-99), 9, (-49), (-4), (-1), 4, 5, (-40)], [(-125), (-54), (-19), (-21), (-4), 9, 7, 11], [189, 13, 72, 28, 38, 2, 20, 25], [30, 64, 96, 18, (-22), 2, 6, 27]] := by
  rw [v2_3, v1_3, v1_1]
  rfl
theorem sham_st_10 : addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2) = [[(-26), 116, 72, 35, 5, 98, (-11), (-24)], [(-90), (-35), 57, (-97), (-7), 3, 51, (-23)], [189, 13, 72, 28, 38, 2, 20, 25], [0, (-87), (-86), (-23), (-45), (-58), 15, 10]] := by
  rw [v2_3, v1_3, v1_1]
  rfl
theorem raw_50 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [143, (-502), (-171), 576] := by
  rw [raw_st_10, resumeV2Logits_query_eq]
  rfl
theorem trans_50 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID = [(-807), 878, 725, (-773)] := by
  rw [trans_st_10, resumeV2Logits_query_eq]
  rfl
theorem sham_50 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID = [(-1668), (-236), 1560, 493] := by
  rw [sham_st_10, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_50 : resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.INC)) Op.ID = [(-4292), 554, 4266, (-356)] := by
  have h := clean_5
  rw [v2_3, v2_1, upstream_bundle_matches_donor]
  rw [v2_1] at h
  exact h
theorem raw_51 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [466, 13, (-537), 59] := by
  rw [raw_st_10, resumeV2Logits_query_eq]
  rfl
theorem trans_51 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC = [(-960), 128, 859, 43] := by
  rw [trans_st_10, resumeV2Logits_query_eq]
  rfl
theorem sham_51 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC = [1, 374, (-171), (-205)] := by
  rw [sham_st_10, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_51 : resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.INC)) Op.INC = [(-4799), 285, 4724, 21] := by
  have h := clean_6
  rw [v2_3, v2_1, upstream_bundle_matches_donor]
  rw [v2_1] at h
  exact h
theorem raw_52 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.DEC = [(-132), (-199), 216, 131] := by
  rw [raw_st_10, resumeV2Logits_query_eq]
  rfl
theorem trans_52 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC = [(-468), 151, 437, (-62)] := by
  rw [trans_st_10, resumeV2Logits_query_eq]
  rfl
theorem sham_52 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC = [(-1484), (-939), 1428, 1168] := by
  rw [sham_st_10, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_52 : resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.INC)) Op.DEC = [(-3314), 90, 3244, 156] := by
  have h := clean_7
  rw [v2_3, v2_1, upstream_bundle_matches_donor]
  rw [v2_1] at h
  exact h
theorem raw_53 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2 = [102, 427, (-151), (-379)] := by
  rw [raw_st_10, resumeV2Logits_query_eq]
  rfl
theorem trans_53 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2 = [(-145), (-467), 46, 647] := by
  rw [trans_st_10, resumeV2Logits_query_eq]
  rfl
theorem sham_53 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2 = [(-153), (-174), 78, 283] := by
  rw [sham_st_10, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_53 : resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.INC)) Op.ADD2 = [(-3867), (-171), 3752, 521] := by
  have h := clean_8
  rw [v2_3, v2_1, upstream_bundle_matches_donor]
  rw [v2_1] at h
  exact h
theorem raw_54 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.RST0 = [686, (-160), (-767), 240] := by
  rw [raw_st_10, resumeV2Logits_query_eq]
  rfl
theorem trans_54 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0 = [1005, (-85), (-1114), 201] := by
  rw [trans_st_10, resumeV2Logits_query_eq]
  rfl
theorem sham_54 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0 = [1064, (-381), (-1149), 436] := by
  rw [sham_st_10, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_54 : resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.INC)) Op.RST0 = [(-3480), 343, 3688, (-407)] := by
  have h := clean_9
  rw [v2_3, v2_1, upstream_bundle_matches_donor]
  rw [v2_1] at h
  exact h
theorem sham_dose_11 : let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); l2Sq (transportDelta model.scale sham0Int d.1 d.2) = l2Sq (transportDelta model.scale mInt d.1 d.2) := by
  rw [v1_3, v1_2]
  rfl
theorem raw_st_11 : addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2) = [[(-45), (-29), 38, (-16), (-5), 3, (-1), (-30)], [(-87), (-47), 47, (-31), (-8), (-1), 13, (-8)], [189, 13, 72, 28, 38, 2, 20, 25], [(-91), (-15), 1, (-16), (-7), (-4), 9, 6]] := by
  rw [v2_3, v1_3, v1_2]
  rfl
theorem trans_st_11 : addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2) = [[(-101), (-4), 283, (-7), (-5), 1, (-1), (-25)], [(-124), (-48), 284, (-23), (-6), 8, 0, 5], [189, 13, 72, 28, 38, 2, 20, 25], [(-88), (-20), 64, (-6), (-18), 1, 1, 17]] := by
  rw [v2_3, v1_3, v1_2]
  rfl
theorem sham_st_11 : addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2) = [[(-32), 32, 48, (-83), 3, 66, 4, (-25)], [(-95), (-38), 56, 206, (-10), (-1), 38, (-19)], [189, 13, 72, 28, 38, 2, 20, 25], [(-10), (-94), 246, (-17), (-44), (-60), 9, 8]] := by
  rw [v2_3, v1_3, v1_2]
  rfl
theorem raw_55 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID = [(-712), 334, 632, (-175)] := by
  rw [raw_st_11, resumeV2Logits_query_eq]
  rfl
theorem trans_55 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID = [(-1998), 675, 1810, (-323)] := by
  rw [trans_st_11, resumeV2Logits_query_eq]
  rfl
theorem sham_55 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID = [(-5926), (-1117), 5274, 2443] := by
  rw [sham_st_11, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_55 : resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 3 true Op.ID Op.DEC)) Op.ID = [(-489), 357, 0, 283] := by
  have h := clean_10
  rw [v2_3, v2_2, upstream_bundle_matches_donor]
  rw [v2_2] at h
  exact h
theorem raw_56 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC = [(-303), (-235), 211, 409] := by
  rw [raw_st_11, resumeV2Logits_query_eq]
  rfl
theorem trans_56 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC = [(-1258), 105, 1066, 231] := by
  rw [trans_st_11, resumeV2Logits_query_eq]
  rfl
theorem sham_56 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC = [(-3886), (-537), 3133, 1801] := by
  rw [sham_st_11, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_56 : resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 3 true Op.ID Op.DEC)) Op.INC = [248, (-253), (-743), 883] := by
  have h := clean_11
  rw [v2_3, v2_2, upstream_bundle_matches_donor]
  rw [v2_2] at h
  exact h
theorem raw_57 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.DEC = [391, 717, (-458), (-665)] := by
  rw [raw_st_11, resumeV2Logits_query_eq]
  rfl
theorem trans_57 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC = [(-138), 902, (-26), (-687)] := by
  rw [trans_st_11, resumeV2Logits_query_eq]
  rfl
theorem sham_57 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC = [(-5535), (-1050), 4806, 2451] := by
  rw [sham_st_11, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_57 : resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 3 true Op.ID Op.DEC)) Op.DEC = [411, 1193, (-972), (-574)] := by
  have h := clean_12
  rw [v2_3, v2_2, upstream_bundle_matches_donor]
  rw [v2_2] at h
  exact h
theorem raw_58 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2 = [615, 260, (-778), (-79)] := by
  rw [raw_st_11, resumeV2Logits_query_eq]
  rfl
theorem trans_58 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2 = [375, 568, (-629), (-263)] := by
  rw [trans_st_11, resumeV2Logits_query_eq]
  rfl
theorem sham_58 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2 = [(-3538), (-527), 2710, 1868] := by
  rw [sham_st_11, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_58 : resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 3 true Op.ID Op.DEC)) Op.ADD2 = [935, 587, (-1488), 19] := by
  have h := clean_13
  rw [v2_3, v2_2, upstream_bundle_matches_donor]
  rw [v2_2] at h
  exact h
theorem raw_59 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.RST0 = [640, 68, (-703), (-16)] := by
  rw [raw_st_11, resumeV2Logits_query_eq]
  rfl
theorem trans_59 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0 = [394, 625, (-492), (-527)] := by
  rw [trans_st_11, resumeV2Logits_query_eq]
  rfl
theorem sham_59 : resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0 = [(-4581), (-1450), 4181, 2438] := by
  rw [sham_st_11, resumeV2Logits_query_eq]
  rfl
theorem bundle_v2_59 : resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 3 true Op.ID Op.DEC)) Op.RST0 = [(-227), 80, 90, 139] := by
  have h := clean_14
  rw [v2_3, v2_2, upstream_bundle_matches_donor]
  rw [v2_2] at h
  exact h
theorem bundle_v1_0 : resumeV2Logits model (visit1State model 0 false Op.ID) Op.ID = [1026, 469, (-888), (-714)] := by
  rw [v1_0, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_1 : resumeV2Logits model (visit1State model 0 false Op.ID) Op.INC = [102, 899, 25, (-1095)] := by
  rw [v1_0, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_2 : resumeV2Logits model (visit1State model 0 false Op.ID) Op.DEC = [(-84), (-764), 141, 742] := by
  rw [v1_0, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_3 : resumeV2Logits model (visit1State model 0 false Op.ID) Op.ADD2 = [(-1103), (-458), 1134, 516] := by
  rw [v1_0, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_4 : resumeV2Logits model (visit1State model 0 false Op.ID) Op.RST0 = [1020, 242, (-1096), (-239)] := by
  rw [v1_0, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_5 : resumeV2Logits model (visit1State model 1 true Op.ID) Op.ID = [(-49), 661, 2, (-665)] := by
  rw [v1_1, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_6 : resumeV2Logits model (visit1State model 1 true Op.ID) Op.INC = [(-654), 296, 614, (-250)] := by
  rw [v1_1, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_7 : resumeV2Logits model (visit1State model 1 true Op.ID) Op.DEC = [338, (-43), (-294), (-33)] := by
  rw [v1_1, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_8 : resumeV2Logits model (visit1State model 1 true Op.ID) Op.ADD2 = [(-152), (-389), 86, 499] := by
  rw [v1_1, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_9 : resumeV2Logits model (visit1State model 1 true Op.ID) Op.RST0 = [740, 123, (-834), (-67)] := by
  rw [v1_1, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_10 : resumeV2Logits model (visit1State model 2 false Op.ID) Op.ID = [(-1238), 31, 1102, 233] := by
  rw [v1_2, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_11 : resumeV2Logits model (visit1State model 2 false Op.ID) Op.INC = [(-12), (-361), (-186), 633] := by
  rw [v1_2, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_12 : resumeV2Logits model (visit1State model 2 false Op.ID) Op.DEC = [(-384), 567, 267, (-400)] := by
  rw [v1_2, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_13 : resumeV2Logits model (visit1State model 2 false Op.ID) Op.ADD2 = [916, 353, (-1137), (-140)] := by
  rw [v1_2, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_14 : resumeV2Logits model (visit1State model 2 false Op.ID) Op.RST0 = [542, (-70), (-619), 152] := by
  rw [v1_2, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_15 : resumeV2Logits model (visit1State model 3 true Op.ID) Op.ID = [96, (-925), (-12), 908] := by
  rw [v1_3, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_16 : resumeV2Logits model (visit1State model 3 true Op.ID) Op.INC = [898, 401, (-818), (-543)] := by
  rw [v1_3, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_17 : resumeV2Logits model (visit1State model 3 true Op.ID) Op.DEC = [(-955), (-596), 1065, 573] := by
  rw [v1_3, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_18 : resumeV2Logits model (visit1State model 3 true Op.ID) Op.ADD2 = [(-33), 405, (-35), (-341)] := by
  rw [v1_3, resumeV2Logits_query_eq]
  rfl
theorem bundle_v1_19 : resumeV2Logits model (visit1State model 3 true Op.ID) Op.RST0 = [707, (-192), (-686), 128] := by
  rw [v1_3, resumeV2Logits_query_eq]
  rfl
theorem clean_2v_0 : resumeV1ToV2Logits model (visit1State model 0 false Op.ID) Op.ID = [1026, 469, (-888), (-714)] := by
  rw [v1_0, resumeV1ToV2Logits_query_eq]
  rfl
theorem clean_2v_1 : resumeV1ToV2Logits model (visit1State model 0 false Op.ID) Op.INC = [102, 899, 25, (-1095)] := by
  rw [v1_0, resumeV1ToV2Logits_query_eq]
  rfl
theorem clean_2v_2 : resumeV1ToV2Logits model (visit1State model 0 false Op.ID) Op.DEC = [(-84), (-764), 141, 742] := by
  rw [v1_0, resumeV1ToV2Logits_query_eq]
  rfl
theorem clean_2v_3 : resumeV1ToV2Logits model (visit1State model 0 false Op.ID) Op.ADD2 = [(-1103), (-458), 1134, 516] := by
  rw [v1_0, resumeV1ToV2Logits_query_eq]
  rfl
theorem clean_2v_4 : resumeV1ToV2Logits model (visit1State model 0 false Op.ID) Op.RST0 = [1020, 242, (-1096), (-239)] := by
  rw [v1_0, resumeV1ToV2Logits_query_eq]
  rfl
theorem clean_2v_5 : resumeV1ToV2Logits model (visit1State model 1 true Op.ID) Op.ID = [(-49), 661, 2, (-665)] := by
  rw [v1_1, resumeV1ToV2Logits_query_eq]
  rfl
theorem clean_2v_6 : resumeV1ToV2Logits model (visit1State model 1 true Op.ID) Op.INC = [(-654), 296, 614, (-250)] := by
  rw [v1_1, resumeV1ToV2Logits_query_eq]
  rfl
theorem clean_2v_7 : resumeV1ToV2Logits model (visit1State model 1 true Op.ID) Op.DEC = [338, (-43), (-294), (-33)] := by
  rw [v1_1, resumeV1ToV2Logits_query_eq]
  rfl
theorem clean_2v_8 : resumeV1ToV2Logits model (visit1State model 1 true Op.ID) Op.ADD2 = [(-152), (-389), 86, 499] := by
  rw [v1_1, resumeV1ToV2Logits_query_eq]
  rfl
theorem clean_2v_9 : resumeV1ToV2Logits model (visit1State model 1 true Op.ID) Op.RST0 = [740, 123, (-834), (-67)] := by
  rw [v1_1, resumeV1ToV2Logits_query_eq]
  rfl
theorem clean_2v_10 : resumeV1ToV2Logits model (visit1State model 2 false Op.ID) Op.ID = [(-1238), 31, 1102, 233] := by
  rw [v1_2, resumeV1ToV2Logits_query_eq]
  rfl
theorem clean_2v_11 : resumeV1ToV2Logits model (visit1State model 2 false Op.ID) Op.INC = [(-12), (-361), (-186), 633] := by
  rw [v1_2, resumeV1ToV2Logits_query_eq]
  rfl
theorem clean_2v_12 : resumeV1ToV2Logits model (visit1State model 2 false Op.ID) Op.DEC = [(-384), 567, 267, (-400)] := by
  rw [v1_2, resumeV1ToV2Logits_query_eq]
  rfl
theorem clean_2v_13 : resumeV1ToV2Logits model (visit1State model 2 false Op.ID) Op.ADD2 = [916, 353, (-1137), (-140)] := by
  rw [v1_2, resumeV1ToV2Logits_query_eq]
  rfl
theorem clean_2v_14 : resumeV1ToV2Logits model (visit1State model 2 false Op.ID) Op.RST0 = [542, (-70), (-619), 152] := by
  rw [v1_2, resumeV1ToV2Logits_query_eq]
  rfl
theorem clean_2v_15 : resumeV1ToV2Logits model (visit1State model 3 true Op.ID) Op.ID = [96, (-925), (-12), 908] := by
  rw [v1_3, resumeV1ToV2Logits_query_eq]
  rfl
theorem clean_2v_16 : resumeV1ToV2Logits model (visit1State model 3 true Op.ID) Op.INC = [898, 401, (-818), (-543)] := by
  rw [v1_3, resumeV1ToV2Logits_query_eq]
  rfl
theorem clean_2v_17 : resumeV1ToV2Logits model (visit1State model 3 true Op.ID) Op.DEC = [(-955), (-596), 1065, 573] := by
  rw [v1_3, resumeV1ToV2Logits_query_eq]
  rfl
theorem clean_2v_18 : resumeV1ToV2Logits model (visit1State model 3 true Op.ID) Op.ADD2 = [(-33), 405, (-35), (-341)] := by
  rw [v1_3, resumeV1ToV2Logits_query_eq]
  rfl
theorem clean_2v_19 : resumeV1ToV2Logits model (visit1State model 3 true Op.ID) Op.RST0 = [707, (-192), (-686), 128] := by
  rw [v1_3, resumeV1ToV2Logits_query_eq]
  rfl
def wrongIndices (lgs : List Vec) (tgts : List Nat) : List Nat :=
  ((List.range lgs.length).zip (lgs.zip tgts)).filterMap fun (i, (lg, y)) =>
    if argmax4 lg != y then some i else none
def cleanLogitsTable : List Vec := [resumeV2Logits model (visit2State model 0 false Op.ID Op.ID) Op.ID, resumeV2Logits model (visit2State model 0 false Op.ID Op.ID) Op.INC, resumeV2Logits model (visit2State model 0 false Op.ID Op.ID) Op.DEC, resumeV2Logits model (visit2State model 0 false Op.ID Op.ID) Op.ADD2, resumeV2Logits model (visit2State model 0 false Op.ID Op.ID) Op.RST0, resumeV2Logits model (visit2State model 0 false Op.ID Op.INC) Op.ID, resumeV2Logits model (visit2State model 0 false Op.ID Op.INC) Op.INC, resumeV2Logits model (visit2State model 0 false Op.ID Op.INC) Op.DEC, resumeV2Logits model (visit2State model 0 false Op.ID Op.INC) Op.ADD2, resumeV2Logits model (visit2State model 0 false Op.ID Op.INC) Op.RST0, resumeV2Logits model (visit2State model 3 true Op.ID Op.DEC) Op.ID, resumeV2Logits model (visit2State model 3 true Op.ID Op.DEC) Op.INC, resumeV2Logits model (visit2State model 3 true Op.ID Op.DEC) Op.DEC, resumeV2Logits model (visit2State model 3 true Op.ID Op.DEC) Op.ADD2, resumeV2Logits model (visit2State model 3 true Op.ID Op.DEC) Op.RST0, resumeV2Logits model (visit2State model 1 true Op.ID Op.ADD2) Op.ID, resumeV2Logits model (visit2State model 1 true Op.ID Op.ADD2) Op.INC, resumeV2Logits model (visit2State model 1 true Op.ID Op.ADD2) Op.DEC, resumeV2Logits model (visit2State model 1 true Op.ID Op.ADD2) Op.ADD2, resumeV2Logits model (visit2State model 1 true Op.ID Op.ADD2) Op.RST0]
theorem clean_logit_table : cleanLogitsTable = [[(-923), 101, 1050, (-157)], [(-2046), (-431), 2199, 434], [(-1607), (-930), 1722, 999], [(-2332), (-1430), 2363, 1673], [(-912), 415, 901, (-324)], [(-4292), 554, 4266, (-356)], [(-4799), 285, 4724, 21], [(-3314), 90, 3244, 156], [(-3867), (-171), 3752, 521], [(-3480), 343, 3688, (-407)], [(-489), 357, 0, 283], [248, (-253), (-743), 883], [411, 1193, (-972), (-574)], [935, 587, (-1488), 19], [(-227), 80, 90, 139], [(-189), 427, 170, (-405)], [(-417), 45, 359, 58], [243, (-256), (-329), 375], [(-47), (-353), (-103), 567], [694, 166, (-843), (-66)]] := list_eq_cons clean_0 (list_eq_cons clean_1 (list_eq_cons clean_2 (list_eq_cons clean_3 (list_eq_cons clean_4 (list_eq_cons clean_5 (list_eq_cons clean_6 (list_eq_cons clean_7 (list_eq_cons clean_8 (list_eq_cons clean_9 (list_eq_cons clean_10 (list_eq_cons clean_11 (list_eq_cons clean_12 (list_eq_cons clean_13 (list_eq_cons clean_14 (list_eq_cons clean_15 (list_eq_cons clean_16 (list_eq_cons clean_17 (list_eq_cons clean_18 (list_eq_cons clean_19 (rfl))))))))))))))))))))
theorem clean_wrong_exact : wrongIndices cleanLogitsTable [0, 1, 3, 2, 0, 1, 2, 0, 3, 0, 2, 3, 1, 0, 0, 3, 0, 2, 1, 0] = [0, 1, 2, 4, 5, 7, 8, 9, 10, 14, 15, 16, 17, 18] := by
  rw [clean_logit_table]
  rfl
def v1PosLogitsTable : List Vec := [resumeV1ToV3Logits model (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 0 false Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 1 true Op.ID) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 2 false Op.ID) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID Op.ID, resumeV1ToV3Logits model (addPersistentDelta (visit1State model 3 true Op.ID) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC Op.INC]
theorem v1_pos_logit_table : v1PosLogitsTable = [[(-37), 344, (-77), (-205)], [(-1004), (-284), 879, 504], [(-202), 208, (-40), 147], [172, 979, (-157), (-1020)], [(-11), (-929), 139, 945], [(-3520), 463, 3978, (-769)], [(-207), 444, 402, (-669)], [(-2235), (-104), 2189, 257], [(-489), 58, 276, 245], [200, 465, (-233), (-472)], [(-494), (-1825), 647, 1864], [(-1861), 321, 2257, (-656)], [(-1385), (-546), 1659, 396], [(-3087), 42, 2943, 267], [403, (-205), (-436), 258], [(-351), (-40), 229, 203], [(-2349), (-1024), 2066, 1674], [(-1844), 195, 2062, (-308)], [(-1324), 287, 1505, (-427)], [(-3411), (-50), 3250, 406], [277, (-197), (-308), 231], [147, (-107), (-358), 342], [(-862), 114, 653, 231], [689, 509, (-706), (-529)]] := list_eq_cons v1p_0 (list_eq_cons v1p_1 (list_eq_cons v1p_2 (list_eq_cons v1p_3 (list_eq_cons v1p_4 (list_eq_cons v1p_5 (list_eq_cons v1p_6 (list_eq_cons v1p_7 (list_eq_cons v1p_8 (list_eq_cons v1p_9 (list_eq_cons v1p_10 (list_eq_cons v1p_11 (list_eq_cons v1p_12 (list_eq_cons v1p_13 (list_eq_cons v1p_14 (list_eq_cons v1p_15 (list_eq_cons v1p_16 (list_eq_cons v1p_17 (list_eq_cons v1p_18 (list_eq_cons v1p_19 (list_eq_cons v1p_20 (list_eq_cons v1p_21 (list_eq_cons v1p_22 (list_eq_cons v1p_23 (rfl))))))))))))))))))))))))
theorem v1_pos_wrong_exact : wrongIndices v1PosLogitsTable [1, 3, 2, 0, 3, 1, 0, 2, 2, 0, 3, 1, 0, 2, 1, 3, 3, 1, 0, 2, 1, 3, 2, 0] = [1, 2, 3, 5, 6, 9, 11, 12, 14, 15, 16, 17, 18, 20] := by
  rw [v1_pos_logit_table]
  rfl
def rawLogitsTable : List Vec := [resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); rawShiftDelta d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); rawShiftDelta d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); rawShiftDelta d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); rawShiftDelta d.1 d.2)) Op.RST0]
theorem raw_logit_table : rawLogitsTable = [[(-1757), (-344), 1828, 399], [(-2315), (-639), 2353, 785], [(-831), (-859), 863, 959], [(-1436), (-1226), 1406, 1461], [(-291), 75, 351, (-68)], [(-826), (-343), 715, 551], [(-1401), (-666), 1223, 1008], [139, (-694), (-287), 935], [(-449), (-1047), 232, 1427], [448, 192, (-465), (-160)], [(-40), 84, 107, (-124)], [(-1045), (-311), 1073, 388], [(-686), (-548), 658, 696], [(-1488), (-1070), 1353, 1422], [206, 482, (-287), (-393)], [(-2787), 590, 3082, (-798)], [(-3450), 324, 3669, (-390)], [(-2481), 83, 2623, (-92)], [(-3153), (-149), 3223, 276], [(-2413), 772, 2843, (-1145)], [(-3382), 148, 3146, 282], [(-3906), (-148), 3627, 682], [(-2402), (-312), 2118, 794], [(-2921), (-599), 2587, 1190], [(-2564), 305, 2571, (-188)], [(-1765), 375, 1876, (-409)], [(-2335), 261, 2392, (-190)], [(-1357), 69, 1341, 47], [(-2007), (-238), 1916, 500], [(-1505), 758, 1848, (-1087)], [(-296), (-1154), 507, 1057], [200, (-18), (-69), (-91)], [26, (-1271), 27, 1349], [66, (-294), (-98), 411], [569, (-648), (-442), 546], [178, (-388), (-381), 674], [(-530), (-410), 320, 742], [489, 202, (-745), 97], [(-242), (-385), (-93), 854], [281, 149, (-259), (-160)], [(-1054), (-1231), 1031, 1483], [713, (-481), (-790), 636], [(-438), (-736), 272, 1084], [667, (-47), (-886), 349], [(-112), (-1354), 179, 1414], [753, (-242), (-798), 267], [(-4), 357, (-83), (-271)], [(-18), (-521), (-14), 585], [(-642), 79, 590, 14], [433, (-145), (-603), 313], [143, (-502), (-171), 576], [466, 13, (-537), 59], [(-132), (-199), 216, 131], [102, 427, (-151), (-379)], [686, (-160), (-767), 240], [(-712), 334, 632, (-175)], [(-303), (-235), 211, 409], [391, 717, (-458), (-665)], [615, 260, (-778), (-79)], [640, 68, (-703), (-16)]] := list_eq_cons raw_0 (list_eq_cons raw_1 (list_eq_cons raw_2 (list_eq_cons raw_3 (list_eq_cons raw_4 (list_eq_cons raw_5 (list_eq_cons raw_6 (list_eq_cons raw_7 (list_eq_cons raw_8 (list_eq_cons raw_9 (list_eq_cons raw_10 (list_eq_cons raw_11 (list_eq_cons raw_12 (list_eq_cons raw_13 (list_eq_cons raw_14 (list_eq_cons raw_15 (list_eq_cons raw_16 (list_eq_cons raw_17 (list_eq_cons raw_18 (list_eq_cons raw_19 (list_eq_cons raw_20 (list_eq_cons raw_21 (list_eq_cons raw_22 (list_eq_cons raw_23 (list_eq_cons raw_24 (list_eq_cons raw_25 (list_eq_cons raw_26 (list_eq_cons raw_27 (list_eq_cons raw_28 (list_eq_cons raw_29 (list_eq_cons raw_30 (list_eq_cons raw_31 (list_eq_cons raw_32 (list_eq_cons raw_33 (list_eq_cons raw_34 (list_eq_cons raw_35 (list_eq_cons raw_36 (list_eq_cons raw_37 (list_eq_cons raw_38 (list_eq_cons raw_39 (list_eq_cons raw_40 (list_eq_cons raw_41 (list_eq_cons raw_42 (list_eq_cons raw_43 (list_eq_cons raw_44 (list_eq_cons raw_45 (list_eq_cons raw_46 (list_eq_cons raw_47 (list_eq_cons raw_48 (list_eq_cons raw_49 (list_eq_cons raw_50 (list_eq_cons raw_51 (list_eq_cons raw_52 (list_eq_cons raw_53 (list_eq_cons raw_54 (list_eq_cons raw_55 (list_eq_cons raw_56 (list_eq_cons raw_57 (list_eq_cons raw_58 (list_eq_cons raw_59 (rfl))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))
theorem raw_wrong_exact : wrongIndices rawLogitsTable [1, 2, 0, 3, 0, 2, 3, 1, 0, 0, 3, 0, 2, 1, 0, 0, 1, 3, 2, 0, 2, 3, 1, 0, 0, 3, 0, 2, 1, 0, 0, 1, 3, 2, 0, 1, 2, 0, 3, 0, 3, 0, 2, 1, 0, 0, 1, 3, 2, 0, 1, 2, 0, 3, 0, 2, 3, 1, 0, 0] = [0, 2, 4, 6, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 19, 21, 22, 23, 24, 25, 26, 28, 29, 30, 31, 33, 35, 36, 42, 43, 44, 50, 51, 52, 53] := by
  rw [raw_logit_table]
  rfl
def transLogitsTable : List Vec := [resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale mInt d.1 d.2)) Op.RST0]
theorem trans_logit_table : transLogitsTable = [[(-2150), (-136), 2168, 251], [(-2697), (-414), 2675, 628], [(-1217), (-617), 1197, 776], [(-1742), (-868), 1669, 1137], [(-453), 413, 490, (-399)], [(-281), (-220), 88, 494], [(-743), (-761), 489, 1167], [601, 236, (-836), 28], [212, (-507), (-500), 899], [322, (-46), (-352), 111], [165, 234, (-203), (-191)], [(-913), (-452), 866, 614], [(-94), 225, 24, (-131)], [(-1294), (-32), 1169, 289], [(-321), 214, 174, (-24)], [(-2904), 390, 3189, (-570)], [(-3660), 180, 3882, (-235)], [(-2760), (-498), 2843, 613], [(-3644), (-1003), 3625, 1319], [(-2983), (-19), 3282, (-117)], [(-2318), (-34), 2055, 457], [(-2896), (-361), 2581, 902], [(-1365), (-487), 1061, 953], [(-1921), (-820), 1561, 1407], [(-1500), 107, 1489, (-6)], [(-1713), 232, 1657, (-92)], [(-2344), (-173), 2221, 457], [(-1147), (-828), 958, 1186], [(-1826), (-1424), 1543, 1975], [(-1768), (-356), 1818, 441], [(-788), (-718), 1189, 398], [(-376), 149, 649, (-402)], [(-909), (-1433), 1127, 1382], [(-771), (-649), 851, 704], [201, (-16), 68, (-271)], [(-818), (-927), 798, 1101], [(-812), (-233), 738, 421], [(-304), (-1049), 209, 1298], [(-398), (-476), 244, 759], [133, 555, 68, (-781)], [157, (-637), (-189), 758], [756, 299, (-859), (-182)], [349, (-359), (-558), 650], [413, 675, (-648), (-418)], [89, (-303), (-92), 333], [710, (-251), (-567), 98], [437, 824, (-300), (-1017)], [(-283), (-1288), 383, 1290], [(-838), (-611), 892, 662], [838, (-265), (-864), 287], [(-807), 878, 725, (-773)], [(-960), 128, 859, 43], [(-468), 151, 437, (-62)], [(-145), (-467), 46, 647], [1005, (-85), (-1114), 201], [(-1998), 675, 1810, (-323)], [(-1258), 105, 1066, 231], [(-138), 902, (-26), (-687)], [375, 568, (-629), (-263)], [394, 625, (-492), (-527)]] := list_eq_cons trans_0 (list_eq_cons trans_1 (list_eq_cons trans_2 (list_eq_cons trans_3 (list_eq_cons trans_4 (list_eq_cons trans_5 (list_eq_cons trans_6 (list_eq_cons trans_7 (list_eq_cons trans_8 (list_eq_cons trans_9 (list_eq_cons trans_10 (list_eq_cons trans_11 (list_eq_cons trans_12 (list_eq_cons trans_13 (list_eq_cons trans_14 (list_eq_cons trans_15 (list_eq_cons trans_16 (list_eq_cons trans_17 (list_eq_cons trans_18 (list_eq_cons trans_19 (list_eq_cons trans_20 (list_eq_cons trans_21 (list_eq_cons trans_22 (list_eq_cons trans_23 (list_eq_cons trans_24 (list_eq_cons trans_25 (list_eq_cons trans_26 (list_eq_cons trans_27 (list_eq_cons trans_28 (list_eq_cons trans_29 (list_eq_cons trans_30 (list_eq_cons trans_31 (list_eq_cons trans_32 (list_eq_cons trans_33 (list_eq_cons trans_34 (list_eq_cons trans_35 (list_eq_cons trans_36 (list_eq_cons trans_37 (list_eq_cons trans_38 (list_eq_cons trans_39 (list_eq_cons trans_40 (list_eq_cons trans_41 (list_eq_cons trans_42 (list_eq_cons trans_43 (list_eq_cons trans_44 (list_eq_cons trans_45 (list_eq_cons trans_46 (list_eq_cons trans_47 (list_eq_cons trans_48 (list_eq_cons trans_49 (list_eq_cons trans_50 (list_eq_cons trans_51 (list_eq_cons trans_52 (list_eq_cons trans_53 (list_eq_cons trans_54 (list_eq_cons trans_55 (list_eq_cons trans_56 (list_eq_cons trans_57 (list_eq_cons trans_58 (list_eq_cons trans_59 (rfl))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))
theorem trans_wrong_exact : wrongIndices transLogitsTable [1, 2, 0, 3, 0, 2, 3, 1, 0, 0, 3, 0, 2, 1, 0, 0, 1, 3, 2, 0, 2, 3, 1, 0, 0, 3, 0, 2, 1, 0, 0, 1, 3, 2, 0, 1, 2, 0, 3, 0, 3, 0, 2, 1, 0, 0, 1, 3, 2, 0, 1, 2, 0, 3, 0, 2, 3, 1, 0, 0] = [0, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 19, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 35, 37, 39, 42, 44, 52, 56, 58, 59] := by
  rw [trans_logit_table]
  rfl
def shamLogitsTable : List Vec := [resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.ID) (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 0 false Op.ID Op.INC) (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 3 true Op.ID Op.DEC) (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ID, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.INC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.DEC, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.ADD2, resumeV2Logits model (addPersistentDelta (visit2State model 1 true Op.ID Op.ADD2) (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); transportDelta model.scale sham0Int d.1 d.2)) Op.RST0]
theorem sham_logit_table : shamLogitsTable = [[(-4296), (-1530), 4195, 2046], [(-3221), (-1104), 3072, 1580], [(-3915), (-1439), 3728, 2037], [(-2768), (-1206), 2551, 1749], [(-2459), (-934), 2552, 1095], [(-8252), (-2389), 7408, 4195], [(-6933), (-2474), 6056, 4234], [(-7839), (-2346), 6921, 4221], [(-6517), (-2416), 5569, 4239], [(-6517), (-2340), 5956, 3721], [(-1961), (-1265), 1871, 1679], [(-1810), (-893), 1684, 1313], [(-1537), (-1216), 1373, 1699], [(-1512), (-1359), 1244, 1965], [(-781), (-404), 942, 419], [(-3353), (-2607), 3590, 2732], [(-4536), (-3050), 4759, 3302], [(-3530), (-2954), 3663, 3234], [(-4941), (-3217), 5072, 3622], [(-2699), (-2486), 2743, 2790], [(-4743), (-1319), 4103, 2477], [(-5217), (-1349), 4591, 2521], [(-4339), (-1280), 3629, 2505], [(-4838), (-1488), 4156, 2722], [(-4085), (-876), 3732, 1654], [(-2108), (-1344), 2088, 1651], [(-2780), (-1913), 2670, 2405], [(-1886), (-2425), 1727, 2977], [(-2560), (-3035), 2311, 3775], [(-2637), (-2341), 2734, 2649], [21, (-1432), (-382), 1779], [(-1593), (-900), 1204, 1349], [580, (-2533), (-938), 2921], [(-1034), (-2002), 649, 2490], [295, (-1648), (-765), 2119], [(-467), 123, 306, (-22)], [(-1421), 394, 1258, (-236)], [(-742), (-430), 613, 544], [(-1655), 374, 1451, (-154)], [(-519), 447, 265, (-280)], [(-220), (-1288), (-1), 1564], [(-1534), (-731), 1299, 1075], [1050, (-2061), (-1357), 2426], [72, (-1125), (-485), 1624], [62, (-1294), (-391), 1670], [1420, (-640), (-1630), 736], [(-79), (-155), (-166), 356], [1297, (-1289), (-1480), 1411], [(-232), (-764), 15, 988], [1594, (-794), (-1913), 1014], [(-1668), (-236), 1560, 493], [1, 374, (-171), (-205)], [(-1484), (-939), 1428, 1168], [(-153), (-174), 78, 283], [1064, (-381), (-1149), 436], [(-5926), (-1117), 5274, 2443], [(-3886), (-537), 3133, 1801], [(-5535), (-1050), 4806, 2451], [(-3538), (-527), 2710, 1868], [(-4581), (-1450), 4181, 2438]] := list_eq_cons sham_0 (list_eq_cons sham_1 (list_eq_cons sham_2 (list_eq_cons sham_3 (list_eq_cons sham_4 (list_eq_cons sham_5 (list_eq_cons sham_6 (list_eq_cons sham_7 (list_eq_cons sham_8 (list_eq_cons sham_9 (list_eq_cons sham_10 (list_eq_cons sham_11 (list_eq_cons sham_12 (list_eq_cons sham_13 (list_eq_cons sham_14 (list_eq_cons sham_15 (list_eq_cons sham_16 (list_eq_cons sham_17 (list_eq_cons sham_18 (list_eq_cons sham_19 (list_eq_cons sham_20 (list_eq_cons sham_21 (list_eq_cons sham_22 (list_eq_cons sham_23 (list_eq_cons sham_24 (list_eq_cons sham_25 (list_eq_cons sham_26 (list_eq_cons sham_27 (list_eq_cons sham_28 (list_eq_cons sham_29 (list_eq_cons sham_30 (list_eq_cons sham_31 (list_eq_cons sham_32 (list_eq_cons sham_33 (list_eq_cons sham_34 (list_eq_cons sham_35 (list_eq_cons sham_36 (list_eq_cons sham_37 (list_eq_cons sham_38 (list_eq_cons sham_39 (list_eq_cons sham_40 (list_eq_cons sham_41 (list_eq_cons sham_42 (list_eq_cons sham_43 (list_eq_cons sham_44 (list_eq_cons sham_45 (list_eq_cons sham_46 (list_eq_cons sham_47 (list_eq_cons sham_48 (list_eq_cons sham_49 (list_eq_cons sham_50 (list_eq_cons sham_51 (list_eq_cons sham_52 (list_eq_cons sham_53 (list_eq_cons sham_54 (list_eq_cons sham_55 (list_eq_cons sham_56 (list_eq_cons sham_57 (list_eq_cons sham_58 (list_eq_cons sham_59 (rfl))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))
theorem sham_wrong_exact : wrongIndices shamLogitsTable [1, 2, 0, 3, 0, 2, 3, 1, 0, 0, 3, 0, 2, 1, 0, 0, 1, 3, 2, 0, 2, 3, 1, 0, 0, 3, 0, 2, 1, 0, 0, 1, 3, 2, 0, 1, 2, 0, 3, 0, 3, 0, 2, 1, 0, 0, 1, 3, 2, 0, 1, 2, 0, 3, 0, 2, 3, 1, 0, 0] = [0, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 19, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 33, 34, 35, 37, 38, 39, 41, 42, 43, 44, 46, 48, 50, 51, 52, 56, 57, 58, 59] := by
  rw [sham_logit_table]
  rfl
def bundleV2LogitsTable : List Vec := [resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 0 false Op.ID Op.INC)) Op.ID, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 0 false Op.ID Op.INC)) Op.INC, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 0 false Op.ID Op.INC)) Op.DEC, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 0 false Op.ID Op.INC)) Op.ADD2, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 0 false Op.ID Op.INC)) Op.RST0, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 3 true Op.ID Op.DEC)) Op.ID, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 3 true Op.ID Op.DEC)) Op.INC, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 3 true Op.ID Op.DEC)) Op.DEC, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 3 true Op.ID Op.DEC)) Op.ADD2, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 3 true Op.ID Op.DEC)) Op.RST0, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 1 true Op.ID Op.ADD2)) Op.ID, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 1 true Op.ID Op.ADD2)) Op.INC, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 1 true Op.ID Op.ADD2)) Op.DEC, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 1 true Op.ID Op.ADD2)) Op.ADD2, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.ID) (visit2State model 1 true Op.ID Op.ADD2)) Op.RST0, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 0 false Op.ID Op.ID)) Op.ID, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 0 false Op.ID Op.ID)) Op.INC, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 0 false Op.ID Op.ID)) Op.DEC, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 0 false Op.ID Op.ID)) Op.ADD2, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 0 false Op.ID Op.ID)) Op.RST0, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 3 true Op.ID Op.DEC)) Op.ID, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 3 true Op.ID Op.DEC)) Op.INC, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 3 true Op.ID Op.DEC)) Op.DEC, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 3 true Op.ID Op.DEC)) Op.ADD2, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 3 true Op.ID Op.DEC)) Op.RST0, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 1 true Op.ID Op.ADD2)) Op.ID, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 1 true Op.ID Op.ADD2)) Op.INC, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 1 true Op.ID Op.ADD2)) Op.DEC, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 1 true Op.ID Op.ADD2)) Op.ADD2, resumeV2Logits model (upstreamBundle (visit2State model 0 false Op.ID Op.INC) (visit2State model 1 true Op.ID Op.ADD2)) Op.RST0, resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.ID)) Op.ID, resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.ID)) Op.INC, resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.ID)) Op.DEC, resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.ID)) Op.ADD2, resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.ID)) Op.RST0, resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.INC)) Op.ID, resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.INC)) Op.INC, resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.INC)) Op.DEC, resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.INC)) Op.ADD2, resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 0 false Op.ID Op.INC)) Op.RST0, resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 1 true Op.ID Op.ADD2)) Op.ID, resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 1 true Op.ID Op.ADD2)) Op.INC, resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 1 true Op.ID Op.ADD2)) Op.DEC, resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 1 true Op.ID Op.ADD2)) Op.ADD2, resumeV2Logits model (upstreamBundle (visit2State model 3 true Op.ID Op.DEC) (visit2State model 1 true Op.ID Op.ADD2)) Op.RST0, resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.ID)) Op.ID, resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.ID)) Op.INC, resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.ID)) Op.DEC, resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.ID)) Op.ADD2, resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.ID)) Op.RST0, resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.INC)) Op.ID, resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.INC)) Op.INC, resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.INC)) Op.DEC, resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.INC)) Op.ADD2, resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 0 false Op.ID Op.INC)) Op.RST0, resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 3 true Op.ID Op.DEC)) Op.ID, resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 3 true Op.ID Op.DEC)) Op.INC, resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 3 true Op.ID Op.DEC)) Op.DEC, resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 3 true Op.ID Op.DEC)) Op.ADD2, resumeV2Logits model (upstreamBundle (visit2State model 1 true Op.ID Op.ADD2) (visit2State model 3 true Op.ID Op.DEC)) Op.RST0]
theorem bundle_v2_logit_table : bundleV2LogitsTable = [[(-4292), 554, 4266, (-356)], [(-4799), 285, 4724, 21], [(-3314), 90, 3244, 156], [(-3867), (-171), 3752, 521], [(-3480), 343, 3688, (-407)], [(-489), 357, 0, 283], [248, (-253), (-743), 883], [411, 1193, (-972), (-574)], [935, 587, (-1488), 19], [(-227), 80, 90, 139], [(-189), 427, 170, (-405)], [(-417), 45, 359, 58], [243, (-256), (-329), 375], [(-47), (-353), (-103), 567], [694, 166, (-843), (-66)], [(-923), 101, 1050, (-157)], [(-2046), (-431), 2199, 434], [(-1607), (-930), 1722, 999], [(-2332), (-1430), 2363, 1673], [(-912), 415, 901, (-324)], [(-489), 357, 0, 283], [248, (-253), (-743), 883], [411, 1193, (-972), (-574)], [935, 587, (-1488), 19], [(-227), 80, 90, 139], [(-189), 427, 170, (-405)], [(-417), 45, 359, 58], [243, (-256), (-329), 375], [(-47), (-353), (-103), 567], [694, 166, (-843), (-66)], [(-923), 101, 1050, (-157)], [(-2046), (-431), 2199, 434], [(-1607), (-930), 1722, 999], [(-2332), (-1430), 2363, 1673], [(-912), 415, 901, (-324)], [(-4292), 554, 4266, (-356)], [(-4799), 285, 4724, 21], [(-3314), 90, 3244, 156], [(-3867), (-171), 3752, 521], [(-3480), 343, 3688, (-407)], [(-189), 427, 170, (-405)], [(-417), 45, 359, 58], [243, (-256), (-329), 375], [(-47), (-353), (-103), 567], [694, 166, (-843), (-66)], [(-923), 101, 1050, (-157)], [(-2046), (-431), 2199, 434], [(-1607), (-930), 1722, 999], [(-2332), (-1430), 2363, 1673], [(-912), 415, 901, (-324)], [(-4292), 554, 4266, (-356)], [(-4799), 285, 4724, 21], [(-3314), 90, 3244, 156], [(-3867), (-171), 3752, 521], [(-3480), 343, 3688, (-407)], [(-489), 357, 0, 283], [248, (-253), (-743), 883], [411, 1193, (-972), (-574)], [935, 587, (-1488), 19], [(-227), 80, 90, 139]] := list_eq_cons bundle_v2_0 (list_eq_cons bundle_v2_1 (list_eq_cons bundle_v2_2 (list_eq_cons bundle_v2_3 (list_eq_cons bundle_v2_4 (list_eq_cons bundle_v2_5 (list_eq_cons bundle_v2_6 (list_eq_cons bundle_v2_7 (list_eq_cons bundle_v2_8 (list_eq_cons bundle_v2_9 (list_eq_cons bundle_v2_10 (list_eq_cons bundle_v2_11 (list_eq_cons bundle_v2_12 (list_eq_cons bundle_v2_13 (list_eq_cons bundle_v2_14 (list_eq_cons bundle_v2_15 (list_eq_cons bundle_v2_16 (list_eq_cons bundle_v2_17 (list_eq_cons bundle_v2_18 (list_eq_cons bundle_v2_19 (list_eq_cons bundle_v2_20 (list_eq_cons bundle_v2_21 (list_eq_cons bundle_v2_22 (list_eq_cons bundle_v2_23 (list_eq_cons bundle_v2_24 (list_eq_cons bundle_v2_25 (list_eq_cons bundle_v2_26 (list_eq_cons bundle_v2_27 (list_eq_cons bundle_v2_28 (list_eq_cons bundle_v2_29 (list_eq_cons bundle_v2_30 (list_eq_cons bundle_v2_31 (list_eq_cons bundle_v2_32 (list_eq_cons bundle_v2_33 (list_eq_cons bundle_v2_34 (list_eq_cons bundle_v2_35 (list_eq_cons bundle_v2_36 (list_eq_cons bundle_v2_37 (list_eq_cons bundle_v2_38 (list_eq_cons bundle_v2_39 (list_eq_cons bundle_v2_40 (list_eq_cons bundle_v2_41 (list_eq_cons bundle_v2_42 (list_eq_cons bundle_v2_43 (list_eq_cons bundle_v2_44 (list_eq_cons bundle_v2_45 (list_eq_cons bundle_v2_46 (list_eq_cons bundle_v2_47 (list_eq_cons bundle_v2_48 (list_eq_cons bundle_v2_49 (list_eq_cons bundle_v2_50 (list_eq_cons bundle_v2_51 (list_eq_cons bundle_v2_52 (list_eq_cons bundle_v2_53 (list_eq_cons bundle_v2_54 (list_eq_cons bundle_v2_55 (list_eq_cons bundle_v2_56 (list_eq_cons bundle_v2_57 (list_eq_cons bundle_v2_58 (list_eq_cons bundle_v2_59 (rfl))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))
theorem bundle_v2_wrong_exact : wrongIndices bundleV2LogitsTable [1, 2, 0, 3, 0, 2, 3, 1, 0, 0, 3, 0, 2, 1, 0, 0, 1, 3, 2, 0, 2, 3, 1, 0, 0, 3, 0, 2, 1, 0, 0, 1, 3, 2, 0, 1, 2, 0, 3, 0, 3, 0, 2, 1, 0, 0, 1, 3, 2, 0, 1, 2, 0, 3, 0, 2, 3, 1, 0, 0] = [0, 2, 3, 4, 5, 9, 10, 11, 12, 13, 15, 16, 17, 19, 20, 24, 25, 26, 27, 28, 30, 31, 32, 34, 35, 37, 38, 39, 40, 41, 42, 43, 45, 46, 47, 49, 50, 52, 53, 54, 55, 59] := by
  rw [bundle_v2_logit_table]
  rfl
def bundleV1LogitsTable : List Vec := [resumeV2Logits model (visit1State model 0 false Op.ID) Op.ID, resumeV2Logits model (visit1State model 0 false Op.ID) Op.INC, resumeV2Logits model (visit1State model 0 false Op.ID) Op.DEC, resumeV2Logits model (visit1State model 0 false Op.ID) Op.ADD2, resumeV2Logits model (visit1State model 0 false Op.ID) Op.RST0, resumeV2Logits model (visit1State model 1 true Op.ID) Op.ID, resumeV2Logits model (visit1State model 1 true Op.ID) Op.INC, resumeV2Logits model (visit1State model 1 true Op.ID) Op.DEC, resumeV2Logits model (visit1State model 1 true Op.ID) Op.ADD2, resumeV2Logits model (visit1State model 1 true Op.ID) Op.RST0, resumeV2Logits model (visit1State model 2 false Op.ID) Op.ID, resumeV2Logits model (visit1State model 2 false Op.ID) Op.INC, resumeV2Logits model (visit1State model 2 false Op.ID) Op.DEC, resumeV2Logits model (visit1State model 2 false Op.ID) Op.ADD2, resumeV2Logits model (visit1State model 2 false Op.ID) Op.RST0, resumeV2Logits model (visit1State model 3 true Op.ID) Op.ID, resumeV2Logits model (visit1State model 3 true Op.ID) Op.INC, resumeV2Logits model (visit1State model 3 true Op.ID) Op.DEC, resumeV2Logits model (visit1State model 3 true Op.ID) Op.ADD2, resumeV2Logits model (visit1State model 3 true Op.ID) Op.RST0]
theorem bundle_v1_logit_table : bundleV1LogitsTable = [[1026, 469, (-888), (-714)], [102, 899, 25, (-1095)], [(-84), (-764), 141, 742], [(-1103), (-458), 1134, 516], [1020, 242, (-1096), (-239)], [(-49), 661, 2, (-665)], [(-654), 296, 614, (-250)], [338, (-43), (-294), (-33)], [(-152), (-389), 86, 499], [740, 123, (-834), (-67)], [(-1238), 31, 1102, 233], [(-12), (-361), (-186), 633], [(-384), 567, 267, (-400)], [916, 353, (-1137), (-140)], [542, (-70), (-619), 152], [96, (-925), (-12), 908], [898, 401, (-818), (-543)], [(-955), (-596), 1065, 573], [(-33), 405, (-35), (-341)], [707, (-192), (-686), 128]] := list_eq_cons bundle_v1_0 (list_eq_cons bundle_v1_1 (list_eq_cons bundle_v1_2 (list_eq_cons bundle_v1_3 (list_eq_cons bundle_v1_4 (list_eq_cons bundle_v1_5 (list_eq_cons bundle_v1_6 (list_eq_cons bundle_v1_7 (list_eq_cons bundle_v1_8 (list_eq_cons bundle_v1_9 (list_eq_cons bundle_v1_10 (list_eq_cons bundle_v1_11 (list_eq_cons bundle_v1_12 (list_eq_cons bundle_v1_13 (list_eq_cons bundle_v1_14 (list_eq_cons bundle_v1_15 (list_eq_cons bundle_v1_16 (list_eq_cons bundle_v1_17 (list_eq_cons bundle_v1_18 (list_eq_cons bundle_v1_19 (rfl))))))))))))))))))))
theorem bundle_v1_wrong_exact : wrongIndices bundleV1LogitsTable [0, 1, 3, 2, 0, 1, 2, 0, 3, 0, 2, 3, 1, 0, 0, 3, 0, 2, 1, 0] = [] := by
  rw [bundle_v1_logit_table]
  rfl
theorem all_sham_doses_exact : (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 1 true Op.ID); l2Sq (transportDelta model.scale sham0Int d.1 d.2) = l2Sq (transportDelta model.scale mInt d.1 d.2)) ∧ (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 2 false Op.ID); l2Sq (transportDelta model.scale sham0Int d.1 d.2) = l2Sq (transportDelta model.scale mInt d.1 d.2)) ∧ (let d := narrowDelta (visit1State model 0 false Op.ID) (visit1State model 3 true Op.ID); l2Sq (transportDelta model.scale sham0Int d.1 d.2) = l2Sq (transportDelta model.scale mInt d.1 d.2)) ∧ (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 0 false Op.ID); l2Sq (transportDelta model.scale sham0Int d.1 d.2) = l2Sq (transportDelta model.scale mInt d.1 d.2)) ∧ (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 2 false Op.ID); l2Sq (transportDelta model.scale sham0Int d.1 d.2) = l2Sq (transportDelta model.scale mInt d.1 d.2)) ∧ (let d := narrowDelta (visit1State model 1 true Op.ID) (visit1State model 3 true Op.ID); l2Sq (transportDelta model.scale sham0Int d.1 d.2) = l2Sq (transportDelta model.scale mInt d.1 d.2)) ∧ (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 0 false Op.ID); l2Sq (transportDelta model.scale sham0Int d.1 d.2) = l2Sq (transportDelta model.scale mInt d.1 d.2)) ∧ (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 1 true Op.ID); l2Sq (transportDelta model.scale sham0Int d.1 d.2) = l2Sq (transportDelta model.scale mInt d.1 d.2)) ∧ (let d := narrowDelta (visit1State model 2 false Op.ID) (visit1State model 3 true Op.ID); l2Sq (transportDelta model.scale sham0Int d.1 d.2) = l2Sq (transportDelta model.scale mInt d.1 d.2)) ∧ (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 0 false Op.ID); l2Sq (transportDelta model.scale sham0Int d.1 d.2) = l2Sq (transportDelta model.scale mInt d.1 d.2)) ∧ (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 1 true Op.ID); l2Sq (transportDelta model.scale sham0Int d.1 d.2) = l2Sq (transportDelta model.scale mInt d.1 d.2)) ∧ (let d := narrowDelta (visit1State model 3 true Op.ID) (visit1State model 2 false Op.ID); l2Sq (transportDelta model.scale sham0Int d.1 d.2) = l2Sq (transportDelta model.scale mInt d.1 d.2)) := ⟨sham_dose_0, sham_dose_1, sham_dose_2, sham_dose_3, sham_dose_4, sham_dose_5, sham_dose_6, sham_dose_7, sham_dose_8, sham_dose_9, sham_dose_10, sham_dose_11⟩
def clean2vLogitsTable : List Vec := [resumeV1ToV2Logits model (visit1State model 0 false Op.ID) Op.ID, resumeV1ToV2Logits model (visit1State model 0 false Op.ID) Op.INC, resumeV1ToV2Logits model (visit1State model 0 false Op.ID) Op.DEC, resumeV1ToV2Logits model (visit1State model 0 false Op.ID) Op.ADD2, resumeV1ToV2Logits model (visit1State model 0 false Op.ID) Op.RST0, resumeV1ToV2Logits model (visit1State model 1 true Op.ID) Op.ID, resumeV1ToV2Logits model (visit1State model 1 true Op.ID) Op.INC, resumeV1ToV2Logits model (visit1State model 1 true Op.ID) Op.DEC, resumeV1ToV2Logits model (visit1State model 1 true Op.ID) Op.ADD2, resumeV1ToV2Logits model (visit1State model 1 true Op.ID) Op.RST0, resumeV1ToV2Logits model (visit1State model 2 false Op.ID) Op.ID, resumeV1ToV2Logits model (visit1State model 2 false Op.ID) Op.INC, resumeV1ToV2Logits model (visit1State model 2 false Op.ID) Op.DEC, resumeV1ToV2Logits model (visit1State model 2 false Op.ID) Op.ADD2, resumeV1ToV2Logits model (visit1State model 2 false Op.ID) Op.RST0, resumeV1ToV2Logits model (visit1State model 3 true Op.ID) Op.ID, resumeV1ToV2Logits model (visit1State model 3 true Op.ID) Op.INC, resumeV1ToV2Logits model (visit1State model 3 true Op.ID) Op.DEC, resumeV1ToV2Logits model (visit1State model 3 true Op.ID) Op.ADD2, resumeV1ToV2Logits model (visit1State model 3 true Op.ID) Op.RST0]
theorem clean_2v_logit_table : clean2vLogitsTable = [[1026, 469, (-888), (-714)], [102, 899, 25, (-1095)], [(-84), (-764), 141, 742], [(-1103), (-458), 1134, 516], [1020, 242, (-1096), (-239)], [(-49), 661, 2, (-665)], [(-654), 296, 614, (-250)], [338, (-43), (-294), (-33)], [(-152), (-389), 86, 499], [740, 123, (-834), (-67)], [(-1238), 31, 1102, 233], [(-12), (-361), (-186), 633], [(-384), 567, 267, (-400)], [916, 353, (-1137), (-140)], [542, (-70), (-619), 152], [96, (-925), (-12), 908], [898, 401, (-818), (-543)], [(-955), (-596), 1065, 573], [(-33), 405, (-35), (-341)], [707, (-192), (-686), 128]] := list_eq_cons clean_2v_0 (list_eq_cons clean_2v_1 (list_eq_cons clean_2v_2 (list_eq_cons clean_2v_3 (list_eq_cons clean_2v_4 (list_eq_cons clean_2v_5 (list_eq_cons clean_2v_6 (list_eq_cons clean_2v_7 (list_eq_cons clean_2v_8 (list_eq_cons clean_2v_9 (list_eq_cons clean_2v_10 (list_eq_cons clean_2v_11 (list_eq_cons clean_2v_12 (list_eq_cons clean_2v_13 (list_eq_cons clean_2v_14 (list_eq_cons clean_2v_15 (list_eq_cons clean_2v_16 (list_eq_cons clean_2v_17 (list_eq_cons clean_2v_18 (list_eq_cons clean_2v_19 (rfl))))))))))))))))))))
theorem clean_2v_wrong_exact : wrongIndices clean2vLogitsTable [0, 1, 3, 2, 0, 1, 2, 0, 3, 0, 2, 3, 1, 0, 0, 3, 0, 2, 1, 0] = [] := by
  rw [clean_2v_logit_table]
  rfl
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
#print axioms clean_2v_logit_table
#print axioms clean_2v_wrong_exact
end LVMI02.Checked
