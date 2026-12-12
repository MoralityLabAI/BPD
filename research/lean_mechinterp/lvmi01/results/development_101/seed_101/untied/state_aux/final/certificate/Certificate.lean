import Std

/-!
LVMI01 exact deployment semantics.

The model is a two-visit, four-token, uniform-attention transformer. Integer
division is Euclidean division by positive scales, so it rounds down. These
definitions specify the deployable integer model; they make no assertion
about an optimizer or a floating-point backend.
-/
namespace LVMI01

abbrev Vec := List Int
abbrev State := List Vec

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
  first : Block
  second : Block
  headWeight : Vec
  headBias : Int
  tied : Bool
  deriving DecidableEq, Repr

structure Bits where
  a : Bool
  b : Bool
  nuisance : Bool
  deriving DecidableEq, Repr

def domain : List Bits := [
  ⟨false, false, false⟩, ⟨false, false, true⟩,
  ⟨false, true, false⟩, ⟨false, true, true⟩,
  ⟨true, false, false⟩, ⟨true, false, true⟩,
  ⟨true, true, false⟩, ⟨true, true, true⟩]

theorem domain_complete (x : Bits) : x ∈ domain := by
  cases x with
  | mk a b n => cases a <;> cases b <;> cases n <;> decide

def dot (w x : Vec) : Int :=
  (w.zipWith (fun a b => a * b) x).foldl (fun a b => a + b) 0

def affine (scale : Int) (weights : List Vec) (bias x : Vec) : Vec :=
  weights.zipWith (fun w b => dot w x / scale + b) bias

def add (x y : Vec) : Vec := x.zipWith (fun a b => a + b) y

def tokenMean (xs : State) : Vec :=
  (List.range 4).map fun j =>
    ((xs.map (fun x => x[j]?.getD 0)).foldl (fun a b => a + b) 0) / 4

def block (scale : Int) (p : Block) (xs : State) : State :=
  let attention := affine scale p.attentionWeight p.attentionBias (tokenMean xs)
  xs.map fun x =>
    let r := add x attention
    let hidden := (affine scale p.mlpInWeight p.mlpInBias r).map (fun z => max z 0)
    add r (affine scale p.mlpOutWeight p.mlpOutBias hidden)

def signed (scale : Int) (x : Bool) : Int := if x then scale else -scale

def embed (scale : Int) (x : Bits) : State := [
  [signed scale x.a, 0, 0, 0],
  [0, signed scale x.b, 0, 0],
  [0, 0, signed scale x.nuisance, 0],
  [0, 0, 0, scale]]

def firstState (m : Model) (x : Bits) : State := block m.scale m.first (embed m.scale x)

def head (m : Model) (xs : State) : Int :=
  dot m.headWeight (xs[3]?.getD []) / m.scale + m.headBias

def cleanLogit (m : Model) (x : Bits) : Int :=
  head m (block m.scale m.second (firstState m x))

def patch (base donor : State) : State :=
  base.set 3 ((base[3]?.getD []).set 0 ((donor[3]?.getD [])[0]?.getD 0))

def interchangeLogit (m : Model) (base donor : Bits) : Int :=
  head m (block m.scale m.second (patch (firstState m base) (firstState m donor)))

def target (x : Bits) : Bool := x.a.xor x.b
def interchangeTarget (base donor : Bits) : Bool := donor.a.xor base.b
def predicts (logit : Int) : Bool := decide (0 < logit)

def matrixShape (rows cols : Nat) (m : List Vec) : Bool :=
  m.length == rows && m.all (fun r => r.length == cols)

def blockWellFormed (p : Block) : Bool :=
  matrixShape 4 4 p.attentionWeight && p.attentionBias.length == 4 &&
  matrixShape 8 4 p.mlpInWeight && p.mlpInBias.length == 8 &&
  matrixShape 4 8 p.mlpOutWeight && p.mlpOutBias.length == 4

def wellFormed (m : Model) : Bool :=
  decide (0 < m.scale) && blockWellFormed m.first && blockWellFormed m.second &&
  m.headWeight.length == 4 && (!m.tied || decide (m.first = m.second))

def cleanLogits (m : Model) : List Int := domain.map (cleanLogit m)
def interchangeLogits (m : Model) : List Int :=
  domain.flatMap fun base => domain.map (interchangeLogit m base)

def cleanWrong (m : Model) : List Bits :=
  domain.filter fun x => predicts (cleanLogit m x) != target x

def interchangeWrong (m : Model) : List (Bits × Bits) :=
  (domain.flatMap fun base => domain.map fun donor => (base, donor)).filter fun p =>
    predicts (interchangeLogit m p.1 p.2) != interchangeTarget p.1 p.2

/- Reusing an identical block has exactly the finite unrolled semantics above.
   This equality does not assert task correctness at other loop counts. -/
theorem tied_two_visit_unroll (m : Model) (h : m.second = m.first) (x : Bits) :
    cleanLogit m x = head m (block m.scale m.first (block m.scale m.first (embed m.scale x))) := by
  simp only [cleanLogit, firstState, h]

theorem patch_only_query_coordinate (base donor : State) (j : Nat) (h : j ≠ 3) :
    (patch base donor)[j]? = base[j]? := by
  simp [patch, List.getElem?_set, h, Ne.symm h]

#print axioms domain_complete
#print axioms tied_two_visit_unroll
#print axioms patch_only_query_coordinate

end LVMI01


set_option maxRecDepth 30000
set_option maxHeartbeats 50000000
namespace LVMI01.Checked

-- Exact deployment model SHA-256: 466a441738c81b1991df692f937724881d52e57932fd98343553514a52bb8fa2

def firstBlock : Block := {
  attentionWeight := [[40, 39, (-1), 10], [(-62), 75, (-8), 4], [(-62), (-16), 6, 12], [(-25), (-62), (-7), (-16)]],
  attentionBias := [2, (-2), (-2), (-8)],
  mlpInWeight := [[8, 45, (-37), (-59)], [15, 41, 8, (-49)], [24, 64, 77, 3], [(-48), 2, 45, 18], [24, (-69), (-42), 16], [20, 16, 8, (-32)], [(-12), (-64), (-18), (-33)], [(-61), 42, 49, 13]],
  mlpInBias := [20, 8, 9, 14, 16, 6, 2, 12],
  mlpOutWeight := [[1, 4, (-38), (-26), 47, 12, 8, (-38)], [44, 37, 28, (-10), (-44), 22, (-43), 39], [15, (-8), 8, 22, (-20), (-20), 28, 55], [(-8), (-15), (-28), 53, (-6), (-36), (-8), 34]],
  mlpOutBias := [10, 0, (-6), (-7)]
}

def secondBlock : Block := {
  attentionWeight := [[19, 79, (-6), (-38)], [(-59), 64, 8, 32], [(-56), (-22), 11, 63], [32, (-67), (-5), 27]],
  attentionBias := [11, (-6), (-7), 4],
  mlpInWeight := [[52, (-7), (-69), (-35)], [59, 76, 39, (-43)], [10, (-4), 17, 67], [(-37), 6, 38, (-5)], [32, (-11), (-22), (-33)], [(-1), (-9), 6, (-20)], [27, (-7), (-55), (-44)], [(-65), 14, 57, 24]],
  mlpInBias := [13, 3, 44, 5, 4, (-7), 27, (-11)],
  mlpOutWeight := [[45, (-57), (-42), 28, 47, 4, 34, 46], [51, (-58), (-41), 27, 31, 15, 33, 57], [48, (-54), (-45), 18, 24, 0, 40, 57], [39, (-51), (-54), 34, 32, (-6), 31, 48]],
  mlpOutBias := [(-26), (-23), (-23), (-26)]
}

def model : Model := {
  scale := 64, first := firstBlock, second := secondBlock,
  headWeight := [(-48), (-65), (-67), (-44)], headBias := 19,
  tied := false
}

theorem model_well_formed : wellFormed model = true := by decide

theorem first_0 : firstState model ⟨false, false, false⟩ = [[(-165), 39, 134, 130], [39, (-163), 30, 22], [30, (-23), (-52), (-6)], [(-63), 19, 77, 132]] := by decide

theorem first_1 : firstState model ⟨false, false, true⟩ = [[(-166), 32, 140, 128], [39, (-172), 35, 19], [(-153), 81, 197, 74], [(-63), 12, 79, 131]] := by decide

theorem first_2 : firstState model ⟨false, true, false⟩ = [[(-148), 153, 118, 43], [(-95), 332, 91, (-84)], [28, 123, (-51), (-60)], [(-64), 85, 64, 62]] := by decide

theorem first_3 : firstState model ⟨false, true, true⟩ = [[(-148), 147, 119, 40], [(-95), 326, 92, (-87)], [(-129), 187, 166, (-31)], [(-63), 80, 67, 60]] := by decide

theorem first_4 : firstState model ⟨true, false, false⟩ = [[149, (-96), (-37), (-32)], [123, (-257), (-15), (-34)], [99, (-115), (-81), (-30)], [65, (-94), (-34), 62]] := by decide

theorem first_5 : firstState model ⟨true, false, true⟩ = [[149, (-105), (-32), (-37)], [124, (-266), (-9), (-38)], [(-22), (-44), 93, 13], [65, (-103), (-28), 59]] := by decide

theorem first_6 : firstState model ⟨true, true, false⟩ = [[135, 75, (-42), (-102)], [6, 238, (-7), (-117)], [94, 30, (-83), (-81)], [64, (-20), (-38), 20]] := by decide

theorem first_7 : firstState model ⟨true, true, true⟩ = [[138, 66, (-38), (-107)], [8, 233, (-6), (-122)], [(-16), 97, 61, (-87)], [65, (-25), (-35), 16]] := by decide

theorem clean_0 : cleanLogit model ⟨false, false, false⟩ = (-949) := by
  unfold cleanLogit
  rw [first_0]
  decide

theorem clean_1 : cleanLogit model ⟨false, false, true⟩ = (-1155) := by
  unfold cleanLogit
  rw [first_1]
  decide

theorem clean_2 : cleanLogit model ⟨false, true, false⟩ = 1043 := by
  unfold cleanLogit
  rw [first_2]
  decide

theorem clean_3 : cleanLogit model ⟨false, true, true⟩ = 1409 := by
  unfold cleanLogit
  rw [first_3]
  decide

theorem clean_4 : cleanLogit model ⟨true, false, false⟩ = 1188 := by
  unfold cleanLogit
  rw [first_4]
  decide

theorem clean_5 : cleanLogit model ⟨true, false, true⟩ = 1019 := by
  unfold cleanLogit
  rw [first_5]
  decide

theorem clean_6 : cleanLogit model ⟨true, true, false⟩ = (-1859) := by
  unfold cleanLogit
  rw [first_6]
  decide

theorem clean_7 : cleanLogit model ⟨true, true, true⟩ = (-1656) := by
  unfold cleanLogit
  rw [first_7]
  decide

theorem interchange_0 : interchangeLogit model ⟨false, false, false⟩ ⟨false, false, false⟩ = (-949) := by
  unfold interchangeLogit
  rw [first_0]
  decide

theorem interchange_1 : interchangeLogit model ⟨false, false, false⟩ ⟨false, false, true⟩ = (-949) := by
  unfold interchangeLogit
  rw [first_0, first_1]
  decide

theorem interchange_2 : interchangeLogit model ⟨false, false, false⟩ ⟨false, true, false⟩ = (-954) := by
  unfold interchangeLogit
  rw [first_0, first_2]
  decide

theorem interchange_3 : interchangeLogit model ⟨false, false, false⟩ ⟨false, true, true⟩ = (-949) := by
  unfold interchangeLogit
  rw [first_0, first_3]
  decide

theorem interchange_4 : interchangeLogit model ⟨false, false, false⟩ ⟨true, false, false⟩ = (-308) := by
  unfold interchangeLogit
  rw [first_0, first_4]
  decide

theorem interchange_5 : interchangeLogit model ⟨false, false, false⟩ ⟨true, false, true⟩ = (-308) := by
  unfold interchangeLogit
  rw [first_0, first_5]
  decide

theorem interchange_6 : interchangeLogit model ⟨false, false, false⟩ ⟨true, true, false⟩ = (-311) := by
  unfold interchangeLogit
  rw [first_0, first_6]
  decide

theorem interchange_7 : interchangeLogit model ⟨false, false, false⟩ ⟨true, true, true⟩ = (-308) := by
  unfold interchangeLogit
  rw [first_0, first_7]
  decide

theorem interchange_8 : interchangeLogit model ⟨false, false, true⟩ ⟨false, false, false⟩ = (-1155) := by
  unfold interchangeLogit
  rw [first_1, first_0]
  decide

theorem interchange_9 : interchangeLogit model ⟨false, false, true⟩ ⟨false, false, true⟩ = (-1155) := by
  unfold interchangeLogit
  rw [first_1]
  decide

theorem interchange_10 : interchangeLogit model ⟨false, false, true⟩ ⟨false, true, false⟩ = (-1161) := by
  unfold interchangeLogit
  rw [first_1, first_2]
  decide

theorem interchange_11 : interchangeLogit model ⟨false, false, true⟩ ⟨false, true, true⟩ = (-1155) := by
  unfold interchangeLogit
  rw [first_1, first_3]
  decide

theorem interchange_12 : interchangeLogit model ⟨false, false, true⟩ ⟨true, false, false⟩ = (-313) := by
  unfold interchangeLogit
  rw [first_1, first_4]
  decide

theorem interchange_13 : interchangeLogit model ⟨false, false, true⟩ ⟨true, false, true⟩ = (-313) := by
  unfold interchangeLogit
  rw [first_1, first_5]
  decide

theorem interchange_14 : interchangeLogit model ⟨false, false, true⟩ ⟨true, true, false⟩ = (-319) := by
  unfold interchangeLogit
  rw [first_1, first_6]
  decide

theorem interchange_15 : interchangeLogit model ⟨false, false, true⟩ ⟨true, true, true⟩ = (-313) := by
  unfold interchangeLogit
  rw [first_1, first_7]
  decide

theorem interchange_16 : interchangeLogit model ⟨false, true, false⟩ ⟨false, false, false⟩ = 1040 := by
  unfold interchangeLogit
  rw [first_2, first_0]
  decide

theorem interchange_17 : interchangeLogit model ⟨false, true, false⟩ ⟨false, false, true⟩ = 1040 := by
  unfold interchangeLogit
  rw [first_2, first_1]
  decide

theorem interchange_18 : interchangeLogit model ⟨false, true, false⟩ ⟨false, true, false⟩ = 1043 := by
  unfold interchangeLogit
  rw [first_2]
  decide

theorem interchange_19 : interchangeLogit model ⟨false, true, false⟩ ⟨false, true, true⟩ = 1040 := by
  unfold interchangeLogit
  rw [first_2, first_3]
  decide

theorem interchange_20 : interchangeLogit model ⟨false, true, false⟩ ⟨true, false, false⟩ = 555 := by
  unfold interchangeLogit
  rw [first_2, first_4]
  decide

theorem interchange_21 : interchangeLogit model ⟨false, true, false⟩ ⟨true, false, true⟩ = 555 := by
  unfold interchangeLogit
  rw [first_2, first_5]
  decide

theorem interchange_22 : interchangeLogit model ⟨false, true, false⟩ ⟨true, true, false⟩ = 557 := by
  unfold interchangeLogit
  rw [first_2, first_6]
  decide

theorem interchange_23 : interchangeLogit model ⟨false, true, false⟩ ⟨true, true, true⟩ = 555 := by
  unfold interchangeLogit
  rw [first_2, first_7]
  decide

theorem interchange_24 : interchangeLogit model ⟨false, true, true⟩ ⟨false, false, false⟩ = 1409 := by
  unfold interchangeLogit
  rw [first_3, first_0]
  decide

theorem interchange_25 : interchangeLogit model ⟨false, true, true⟩ ⟨false, false, true⟩ = 1409 := by
  unfold interchangeLogit
  rw [first_3, first_1]
  decide

theorem interchange_26 : interchangeLogit model ⟨false, true, true⟩ ⟨false, true, false⟩ = 1408 := by
  unfold interchangeLogit
  rw [first_3, first_2]
  decide

theorem interchange_27 : interchangeLogit model ⟨false, true, true⟩ ⟨false, true, true⟩ = 1409 := by
  unfold interchangeLogit
  rw [first_3]
  decide

theorem interchange_28 : interchangeLogit model ⟨false, true, true⟩ ⟨true, false, false⟩ = 978 := by
  unfold interchangeLogit
  rw [first_3, first_4]
  decide

theorem interchange_29 : interchangeLogit model ⟨false, true, true⟩ ⟨true, false, true⟩ = 978 := by
  unfold interchangeLogit
  rw [first_3, first_5]
  decide

theorem interchange_30 : interchangeLogit model ⟨false, true, true⟩ ⟨true, true, false⟩ = 982 := by
  unfold interchangeLogit
  rw [first_3, first_6]
  decide

theorem interchange_31 : interchangeLogit model ⟨false, true, true⟩ ⟨true, true, true⟩ = 978 := by
  unfold interchangeLogit
  rw [first_3, first_7]
  decide

theorem interchange_32 : interchangeLogit model ⟨true, false, false⟩ ⟨false, false, false⟩ = 722 := by
  unfold interchangeLogit
  rw [first_4, first_0]
  decide

theorem interchange_33 : interchangeLogit model ⟨true, false, false⟩ ⟨false, false, true⟩ = 722 := by
  unfold interchangeLogit
  rw [first_4, first_1]
  decide

theorem interchange_34 : interchangeLogit model ⟨true, false, false⟩ ⟨false, true, false⟩ = 714 := by
  unfold interchangeLogit
  rw [first_4, first_2]
  decide

theorem interchange_35 : interchangeLogit model ⟨true, false, false⟩ ⟨false, true, true⟩ = 722 := by
  unfold interchangeLogit
  rw [first_4, first_3]
  decide

theorem interchange_36 : interchangeLogit model ⟨true, false, false⟩ ⟨true, false, false⟩ = 1188 := by
  unfold interchangeLogit
  rw [first_4]
  decide

theorem interchange_37 : interchangeLogit model ⟨true, false, false⟩ ⟨true, false, true⟩ = 1188 := by
  unfold interchangeLogit
  rw [first_4, first_5]
  decide

theorem interchange_38 : interchangeLogit model ⟨true, false, false⟩ ⟨true, true, false⟩ = 1188 := by
  unfold interchangeLogit
  rw [first_4, first_6]
  decide

theorem interchange_39 : interchangeLogit model ⟨true, false, false⟩ ⟨true, true, true⟩ = 1188 := by
  unfold interchangeLogit
  rw [first_4, first_7]
  decide

theorem interchange_40 : interchangeLogit model ⟨true, false, true⟩ ⟨false, false, false⟩ = 435 := by
  unfold interchangeLogit
  rw [first_5, first_0]
  decide

theorem interchange_41 : interchangeLogit model ⟨true, false, true⟩ ⟨false, false, true⟩ = 435 := by
  unfold interchangeLogit
  rw [first_5, first_1]
  decide

theorem interchange_42 : interchangeLogit model ⟨true, false, true⟩ ⟨false, true, false⟩ = 426 := by
  unfold interchangeLogit
  rw [first_5, first_2]
  decide

theorem interchange_43 : interchangeLogit model ⟨true, false, true⟩ ⟨false, true, true⟩ = 435 := by
  unfold interchangeLogit
  rw [first_5, first_3]
  decide

theorem interchange_44 : interchangeLogit model ⟨true, false, true⟩ ⟨true, false, false⟩ = 1019 := by
  unfold interchangeLogit
  rw [first_5, first_4]
  decide

theorem interchange_45 : interchangeLogit model ⟨true, false, true⟩ ⟨true, false, true⟩ = 1019 := by
  unfold interchangeLogit
  rw [first_5]
  decide

theorem interchange_46 : interchangeLogit model ⟨true, false, true⟩ ⟨true, true, false⟩ = 1010 := by
  unfold interchangeLogit
  rw [first_5, first_6]
  decide

theorem interchange_47 : interchangeLogit model ⟨true, false, true⟩ ⟨true, true, true⟩ = 1019 := by
  unfold interchangeLogit
  rw [first_5, first_7]
  decide

theorem interchange_48 : interchangeLogit model ⟨true, true, false⟩ ⟨false, false, false⟩ = (-1379) := by
  unfold interchangeLogit
  rw [first_6, first_0]
  decide

theorem interchange_49 : interchangeLogit model ⟨true, true, false⟩ ⟨false, false, true⟩ = (-1379) := by
  unfold interchangeLogit
  rw [first_6, first_1]
  decide

theorem interchange_50 : interchangeLogit model ⟨true, true, false⟩ ⟨false, true, false⟩ = (-1366) := by
  unfold interchangeLogit
  rw [first_6, first_2]
  decide

theorem interchange_51 : interchangeLogit model ⟨true, true, false⟩ ⟨false, true, true⟩ = (-1379) := by
  unfold interchangeLogit
  rw [first_6, first_3]
  decide

theorem interchange_52 : interchangeLogit model ⟨true, true, false⟩ ⟨true, false, false⟩ = (-1870) := by
  unfold interchangeLogit
  rw [first_6, first_4]
  decide

theorem interchange_53 : interchangeLogit model ⟨true, true, false⟩ ⟨true, false, true⟩ = (-1870) := by
  unfold interchangeLogit
  rw [first_6, first_5]
  decide

theorem interchange_54 : interchangeLogit model ⟨true, true, false⟩ ⟨true, true, false⟩ = (-1859) := by
  unfold interchangeLogit
  rw [first_6]
  decide

theorem interchange_55 : interchangeLogit model ⟨true, true, false⟩ ⟨true, true, true⟩ = (-1870) := by
  unfold interchangeLogit
  rw [first_6, first_7]
  decide

theorem interchange_56 : interchangeLogit model ⟨true, true, true⟩ ⟨false, false, false⟩ = (-1175) := by
  unfold interchangeLogit
  rw [first_7, first_0]
  decide

theorem interchange_57 : interchangeLogit model ⟨true, true, true⟩ ⟨false, false, true⟩ = (-1175) := by
  unfold interchangeLogit
  rw [first_7, first_1]
  decide

theorem interchange_58 : interchangeLogit model ⟨true, true, true⟩ ⟨false, true, false⟩ = (-1174) := by
  unfold interchangeLogit
  rw [first_7, first_2]
  decide

theorem interchange_59 : interchangeLogit model ⟨true, true, true⟩ ⟨false, true, true⟩ = (-1175) := by
  unfold interchangeLogit
  rw [first_7, first_3]
  decide

theorem interchange_60 : interchangeLogit model ⟨true, true, true⟩ ⟨true, false, false⟩ = (-1656) := by
  unfold interchangeLogit
  rw [first_7, first_4]
  decide

theorem interchange_61 : interchangeLogit model ⟨true, true, true⟩ ⟨true, false, true⟩ = (-1656) := by
  unfold interchangeLogit
  rw [first_7, first_5]
  decide

theorem interchange_62 : interchangeLogit model ⟨true, true, true⟩ ⟨true, true, false⟩ = (-1656) := by
  unfold interchangeLogit
  rw [first_7, first_6]
  decide

theorem interchange_63 : interchangeLogit model ⟨true, true, true⟩ ⟨true, true, true⟩ = (-1656) := by
  unfold interchangeLogit
  rw [first_7]
  decide

theorem clean_logit_table : cleanLogits model = [(-949), (-1155), 1043, 1409, 1188, 1019, (-1859), (-1656)] := by
  simp only [cleanLogits, domain, List.map_cons, List.map_nil, clean_0, clean_1, clean_2, clean_3, clean_4, clean_5, clean_6, clean_7]

theorem interchange_logit_table : interchangeLogits model = [(-949), (-949), (-954), (-949), (-308), (-308), (-311), (-308), (-1155), (-1155), (-1161), (-1155), (-313), (-313), (-319), (-313), 1040, 1040, 1043, 1040, 555, 555, 557, 555, 1409, 1409, 1408, 1409, 978, 978, 982, 978, 722, 722, 714, 722, 1188, 1188, 1188, 1188, 435, 435, 426, 435, 1019, 1019, 1010, 1019, (-1379), (-1379), (-1366), (-1379), (-1870), (-1870), (-1859), (-1870), (-1175), (-1175), (-1174), (-1175), (-1656), (-1656), (-1656), (-1656)] := by
  simp only [interchangeLogits, domain, List.flatMap_cons, List.flatMap_nil, List.map_cons, List.map_nil, interchange_0, interchange_1, interchange_2, interchange_3, interchange_4, interchange_5, interchange_6, interchange_7, interchange_8, interchange_9, interchange_10, interchange_11, interchange_12, interchange_13, interchange_14, interchange_15, interchange_16, interchange_17, interchange_18, interchange_19, interchange_20, interchange_21, interchange_22, interchange_23, interchange_24, interchange_25, interchange_26, interchange_27, interchange_28, interchange_29, interchange_30, interchange_31, interchange_32, interchange_33, interchange_34, interchange_35, interchange_36, interchange_37, interchange_38, interchange_39, interchange_40, interchange_41, interchange_42, interchange_43, interchange_44, interchange_45, interchange_46, interchange_47, interchange_48, interchange_49, interchange_50, interchange_51, interchange_52, interchange_53, interchange_54, interchange_55, interchange_56, interchange_57, interchange_58, interchange_59, interchange_60, interchange_61, interchange_62, interchange_63]
  rfl

theorem clean_wrong_exact : cleanWrong model = [] := by
  simp [cleanWrong, domain, predicts, target, clean_0, clean_1, clean_2, clean_3, clean_4, clean_5, clean_6, clean_7]

theorem interchange_wrong_exact : interchangeWrong model = [(⟨false, false, false⟩, ⟨true, false, false⟩), (⟨false, false, false⟩, ⟨true, false, true⟩), (⟨false, false, false⟩, ⟨true, true, false⟩), (⟨false, false, false⟩, ⟨true, true, true⟩), (⟨false, false, true⟩, ⟨true, false, false⟩), (⟨false, false, true⟩, ⟨true, false, true⟩), (⟨false, false, true⟩, ⟨true, true, false⟩), (⟨false, false, true⟩, ⟨true, true, true⟩), (⟨false, true, false⟩, ⟨true, false, false⟩), (⟨false, true, false⟩, ⟨true, false, true⟩), (⟨false, true, false⟩, ⟨true, true, false⟩), (⟨false, true, false⟩, ⟨true, true, true⟩), (⟨false, true, true⟩, ⟨true, false, false⟩), (⟨false, true, true⟩, ⟨true, false, true⟩), (⟨false, true, true⟩, ⟨true, true, false⟩), (⟨false, true, true⟩, ⟨true, true, true⟩), (⟨true, false, false⟩, ⟨false, false, false⟩), (⟨true, false, false⟩, ⟨false, false, true⟩), (⟨true, false, false⟩, ⟨false, true, false⟩), (⟨true, false, false⟩, ⟨false, true, true⟩), (⟨true, false, true⟩, ⟨false, false, false⟩), (⟨true, false, true⟩, ⟨false, false, true⟩), (⟨true, false, true⟩, ⟨false, true, false⟩), (⟨true, false, true⟩, ⟨false, true, true⟩), (⟨true, true, false⟩, ⟨false, false, false⟩), (⟨true, true, false⟩, ⟨false, false, true⟩), (⟨true, true, false⟩, ⟨false, true, false⟩), (⟨true, true, false⟩, ⟨false, true, true⟩), (⟨true, true, true⟩, ⟨false, false, false⟩), (⟨true, true, true⟩, ⟨false, false, true⟩), (⟨true, true, true⟩, ⟨false, true, false⟩), (⟨true, true, true⟩, ⟨false, true, true⟩)] := by
  simp [interchangeWrong, domain, predicts, interchangeTarget, interchange_0, interchange_1, interchange_2, interchange_3, interchange_4, interchange_5, interchange_6, interchange_7, interchange_8, interchange_9, interchange_10, interchange_11, interchange_12, interchange_13, interchange_14, interchange_15, interchange_16, interchange_17, interchange_18, interchange_19, interchange_20, interchange_21, interchange_22, interchange_23, interchange_24, interchange_25, interchange_26, interchange_27, interchange_28, interchange_29, interchange_30, interchange_31, interchange_32, interchange_33, interchange_34, interchange_35, interchange_36, interchange_37, interchange_38, interchange_39, interchange_40, interchange_41, interchange_42, interchange_43, interchange_44, interchange_45, interchange_46, interchange_47, interchange_48, interchange_49, interchange_50, interchange_51, interchange_52, interchange_53, interchange_54, interchange_55, interchange_56, interchange_57, interchange_58, interchange_59, interchange_60, interchange_61, interchange_62, interchange_63]

theorem clean_contract (x : Bits) : predicts (cleanLogit model x) = target x := by
  cases x with
  | mk a b n =>
    cases a <;> cases b <;> cases n <;>
      simp only [clean_0, clean_1, clean_2, clean_3, clean_4, clean_5, clean_6, clean_7] <;> decide

#print axioms model_well_formed

#print axioms clean_logit_table

#print axioms interchange_logit_table

#print axioms clean_wrong_exact

#print axioms interchange_wrong_exact

#print axioms clean_contract

end LVMI01.Checked
