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

-- Exact deployment model SHA-256: d2236cd31e7d22abed4a0d768639032a029c8198850ed1634ddf5387a27be4bb

def firstBlock : Block := {
  attentionWeight := [[53, 58, 8, (-8)], [(-70), 25, 24, (-5)], [11, (-66), (-41), (-80)], [(-54), 58, (-50), (-4)]],
  attentionBias := [17, 7, 7, (-5)],
  mlpInWeight := [[(-9), 51, (-22), 53], [75, (-38), (-37), 27], [10, 21, (-57), 39], [(-57), (-35), 12, (-36)], [61, (-22), (-28), 8], [(-47), (-64), 42, (-61)], [(-51), (-23), 32, (-68)], [34, 19, (-47), 39]],
  mlpInBias := [26, 13, 5, 27, 13, 16, 29, (-12)],
  mlpOutWeight := [[(-36), 50, (-41), 9, 29, (-34), (-27), (-36)], [50, 28, (-55), 16, (-29), (-52), (-23), (-32)], [14, 47, (-54), (-52), 41, (-47), (-52), (-54)], [43, 21, (-24), (-68), 21, (-62), (-67), (-18)]],
  mlpOutBias := [25, 15, 26, (-5)]
}

def secondBlock : Block := firstBlock

def model : Model := {
  scale := 64, first := firstBlock, second := secondBlock,
  headWeight := [(-58), (-61), (-69), (-47)], headBias := (-33),
  tied := true
}

theorem model_well_formed : wellFormed model = true := by decide

theorem first_0 : firstState model ⟨false, false, false⟩ = [[(-139), 0, (-146), (-220)], [(-27), (-105), (-104), (-204)], [(-48), 15, (-77), (-4)], [(-66), 59, 18, 109]] := by decide

theorem first_1 : firstState model ⟨false, false, true⟩ = [[(-133), 9, (-171), (-252)], [(-22), (-95), (-125), (-231)], [(-47), (-16), (-58), (-200)], [(-67), 55, (-14), 76]] := by decide

theorem first_2 : firstState model ⟨false, true, false⟩ = [[(-107), 68, (-59), 18], [(-108), 105, (-72), 75], [(-49), (-16), (-109), 75], [(-67), 32, (-37), 159]] := by decide

theorem first_3 : firstState model ⟨false, true, true⟩ = [[(-112), 63, (-100), (-25)], [(-107), 100, (-103), 44], [16, 80, 60, 37], [(-67), 27, (-67), 128]] := by decide

theorem first_4 : firstState model ⟨true, false, false⟩ = [[199, (-21), 145, 6], [10, (-180), (-113), (-289)], [61, (-51), (-43), (-88)], [61, 17, 86, 69]] := by decide

theorem first_5 : firstState model ⟨true, false, true⟩ = [[204, (-12), 124, (-23)], [14, (-171), (-135), (-318)], [(-49), (-102), (-117), (-317)], [63, 15, 58, 40]] := by decide

theorem first_6 : firstState model ⟨true, true, false⟩ = [[243, (-35), 126, 72], [21, 62, 7, 48], [80, (-59), (-31), 48], [61, (-11), 42, 132]] := by decide

theorem first_7 : firstState model ⟨true, true, true⟩ = [[244, (-38), 98, 41], [22, 59, (-22), 17], [99, (-9), 71, (-45)], [62, (-14), 13, 101]] := by decide

theorem clean_0 : cleanLogit model ⟨false, false, false⟩ = (-677) := by
  unfold cleanLogit
  rw [first_0]
  decide

theorem clean_1 : cleanLogit model ⟨false, false, true⟩ = (-705) := by
  unfold cleanLogit
  rw [first_1]
  decide

theorem clean_2 : cleanLogit model ⟨false, true, false⟩ = 760 := by
  unfold cleanLogit
  rw [first_2]
  decide

theorem clean_3 : cleanLogit model ⟨false, true, true⟩ = 702 := by
  unfold cleanLogit
  rw [first_3]
  decide

theorem clean_4 : cleanLogit model ⟨true, false, false⟩ = 796 := by
  unfold cleanLogit
  rw [first_4]
  decide

theorem clean_5 : cleanLogit model ⟨true, false, true⟩ = 987 := by
  unfold cleanLogit
  rw [first_5]
  decide

theorem clean_6 : cleanLogit model ⟨true, true, false⟩ = (-658) := by
  unfold cleanLogit
  rw [first_6]
  decide

theorem clean_7 : cleanLogit model ⟨true, true, true⟩ = (-752) := by
  unfold cleanLogit
  rw [first_7]
  decide

theorem interchange_0 : interchangeLogit model ⟨false, false, false⟩ ⟨false, false, false⟩ = (-677) := by
  unfold interchangeLogit
  rw [first_0]
  decide

theorem interchange_1 : interchangeLogit model ⟨false, false, false⟩ ⟨false, false, true⟩ = (-677) := by
  unfold interchangeLogit
  rw [first_0, first_1]
  decide

theorem interchange_2 : interchangeLogit model ⟨false, false, false⟩ ⟨false, true, false⟩ = (-677) := by
  unfold interchangeLogit
  rw [first_0, first_2]
  decide

theorem interchange_3 : interchangeLogit model ⟨false, false, false⟩ ⟨false, true, true⟩ = (-677) := by
  unfold interchangeLogit
  rw [first_0, first_3]
  decide

theorem interchange_4 : interchangeLogit model ⟨false, false, false⟩ ⟨true, false, false⟩ = (-672) := by
  unfold interchangeLogit
  rw [first_0, first_4]
  decide

theorem interchange_5 : interchangeLogit model ⟨false, false, false⟩ ⟨true, false, true⟩ = (-671) := by
  unfold interchangeLogit
  rw [first_0, first_5]
  decide

theorem interchange_6 : interchangeLogit model ⟨false, false, false⟩ ⟨true, true, false⟩ = (-672) := by
  unfold interchangeLogit
  rw [first_0, first_6]
  decide

theorem interchange_7 : interchangeLogit model ⟨false, false, false⟩ ⟨true, true, true⟩ = (-671) := by
  unfold interchangeLogit
  rw [first_0, first_7]
  decide

theorem interchange_8 : interchangeLogit model ⟨false, false, true⟩ ⟨false, false, false⟩ = (-703) := by
  unfold interchangeLogit
  rw [first_1, first_0]
  decide

theorem interchange_9 : interchangeLogit model ⟨false, false, true⟩ ⟨false, false, true⟩ = (-705) := by
  unfold interchangeLogit
  rw [first_1]
  decide

theorem interchange_10 : interchangeLogit model ⟨false, false, true⟩ ⟨false, true, false⟩ = (-705) := by
  unfold interchangeLogit
  rw [first_1, first_2]
  decide

theorem interchange_11 : interchangeLogit model ⟨false, false, true⟩ ⟨false, true, true⟩ = (-705) := by
  unfold interchangeLogit
  rw [first_1, first_3]
  decide

theorem interchange_12 : interchangeLogit model ⟨false, false, true⟩ ⟨true, false, false⟩ = (-727) := by
  unfold interchangeLogit
  rw [first_1, first_4]
  decide

theorem interchange_13 : interchangeLogit model ⟨false, false, true⟩ ⟨true, false, true⟩ = (-726) := by
  unfold interchangeLogit
  rw [first_1, first_5]
  decide

theorem interchange_14 : interchangeLogit model ⟨false, false, true⟩ ⟨true, true, false⟩ = (-727) := by
  unfold interchangeLogit
  rw [first_1, first_6]
  decide

theorem interchange_15 : interchangeLogit model ⟨false, false, true⟩ ⟨true, true, true⟩ = (-725) := by
  unfold interchangeLogit
  rw [first_1, first_7]
  decide

theorem interchange_16 : interchangeLogit model ⟨false, true, false⟩ ⟨false, false, false⟩ = 762 := by
  unfold interchangeLogit
  rw [first_2, first_0]
  decide

theorem interchange_17 : interchangeLogit model ⟨false, true, false⟩ ⟨false, false, true⟩ = 760 := by
  unfold interchangeLogit
  rw [first_2, first_1]
  decide

theorem interchange_18 : interchangeLogit model ⟨false, true, false⟩ ⟨false, true, false⟩ = 760 := by
  unfold interchangeLogit
  rw [first_2]
  decide

theorem interchange_19 : interchangeLogit model ⟨false, true, false⟩ ⟨false, true, true⟩ = 760 := by
  unfold interchangeLogit
  rw [first_2, first_3]
  decide

theorem interchange_20 : interchangeLogit model ⟨false, true, false⟩ ⟨true, false, false⟩ = 291 := by
  unfold interchangeLogit
  rw [first_2, first_4]
  decide

theorem interchange_21 : interchangeLogit model ⟨false, true, false⟩ ⟨true, false, true⟩ = 287 := by
  unfold interchangeLogit
  rw [first_2, first_5]
  decide

theorem interchange_22 : interchangeLogit model ⟨false, true, false⟩ ⟨true, true, false⟩ = 291 := by
  unfold interchangeLogit
  rw [first_2, first_6]
  decide

theorem interchange_23 : interchangeLogit model ⟨false, true, false⟩ ⟨true, true, true⟩ = 287 := by
  unfold interchangeLogit
  rw [first_2, first_7]
  decide

theorem interchange_24 : interchangeLogit model ⟨false, true, true⟩ ⟨false, false, false⟩ = 699 := by
  unfold interchangeLogit
  rw [first_3, first_0]
  decide

theorem interchange_25 : interchangeLogit model ⟨false, true, true⟩ ⟨false, false, true⟩ = 702 := by
  unfold interchangeLogit
  rw [first_3, first_1]
  decide

theorem interchange_26 : interchangeLogit model ⟨false, true, true⟩ ⟨false, true, false⟩ = 702 := by
  unfold interchangeLogit
  rw [first_3, first_2]
  decide

theorem interchange_27 : interchangeLogit model ⟨false, true, true⟩ ⟨false, true, true⟩ = 702 := by
  unfold interchangeLogit
  rw [first_3]
  decide

theorem interchange_28 : interchangeLogit model ⟨false, true, true⟩ ⟨true, false, false⟩ = 221 := by
  unfold interchangeLogit
  rw [first_3, first_4]
  decide

theorem interchange_29 : interchangeLogit model ⟨false, true, true⟩ ⟨true, false, true⟩ = 213 := by
  unfold interchangeLogit
  rw [first_3, first_5]
  decide

theorem interchange_30 : interchangeLogit model ⟨false, true, true⟩ ⟨true, true, false⟩ = 221 := by
  unfold interchangeLogit
  rw [first_3, first_6]
  decide

theorem interchange_31 : interchangeLogit model ⟨false, true, true⟩ ⟨true, true, true⟩ = 221 := by
  unfold interchangeLogit
  rw [first_3, first_7]
  decide

theorem interchange_32 : interchangeLogit model ⟨true, false, false⟩ ⟨false, false, false⟩ = 1379 := by
  unfold interchangeLogit
  rw [first_4, first_0]
  decide

theorem interchange_33 : interchangeLogit model ⟨true, false, false⟩ ⟨false, false, true⟩ = 1378 := by
  unfold interchangeLogit
  rw [first_4, first_1]
  decide

theorem interchange_34 : interchangeLogit model ⟨true, false, false⟩ ⟨false, true, false⟩ = 1378 := by
  unfold interchangeLogit
  rw [first_4, first_2]
  decide

theorem interchange_35 : interchangeLogit model ⟨true, false, false⟩ ⟨false, true, true⟩ = 1378 := by
  unfold interchangeLogit
  rw [first_4, first_3]
  decide

theorem interchange_36 : interchangeLogit model ⟨true, false, false⟩ ⟨true, false, false⟩ = 796 := by
  unfold interchangeLogit
  rw [first_4]
  decide

theorem interchange_37 : interchangeLogit model ⟨true, false, false⟩ ⟨true, false, true⟩ = 779 := by
  unfold interchangeLogit
  rw [first_4, first_5]
  decide

theorem interchange_38 : interchangeLogit model ⟨true, false, false⟩ ⟨true, true, false⟩ = 796 := by
  unfold interchangeLogit
  rw [first_4, first_6]
  decide

theorem interchange_39 : interchangeLogit model ⟨true, false, false⟩ ⟨true, true, true⟩ = 789 := by
  unfold interchangeLogit
  rw [first_4, first_7]
  decide

theorem interchange_40 : interchangeLogit model ⟨true, false, true⟩ ⟨false, false, false⟩ = 1531 := by
  unfold interchangeLogit
  rw [first_5, first_0]
  decide

theorem interchange_41 : interchangeLogit model ⟨true, false, true⟩ ⟨false, false, true⟩ = 1537 := by
  unfold interchangeLogit
  rw [first_5, first_1]
  decide

theorem interchange_42 : interchangeLogit model ⟨true, false, true⟩ ⟨false, true, false⟩ = 1537 := by
  unfold interchangeLogit
  rw [first_5, first_2]
  decide

theorem interchange_43 : interchangeLogit model ⟨true, false, true⟩ ⟨false, true, true⟩ = 1537 := by
  unfold interchangeLogit
  rw [first_5, first_3]
  decide

theorem interchange_44 : interchangeLogit model ⟨true, false, true⟩ ⟨true, false, false⟩ = 993 := by
  unfold interchangeLogit
  rw [first_5, first_4]
  decide

theorem interchange_45 : interchangeLogit model ⟨true, false, true⟩ ⟨true, false, true⟩ = 987 := by
  unfold interchangeLogit
  rw [first_5]
  decide

theorem interchange_46 : interchangeLogit model ⟨true, false, true⟩ ⟨true, true, false⟩ = 993 := by
  unfold interchangeLogit
  rw [first_5, first_6]
  decide

theorem interchange_47 : interchangeLogit model ⟨true, false, true⟩ ⟨true, true, true⟩ = 987 := by
  unfold interchangeLogit
  rw [first_5, first_7]
  decide

theorem interchange_48 : interchangeLogit model ⟨true, true, false⟩ ⟨false, false, false⟩ = 100 := by
  unfold interchangeLogit
  rw [first_6, first_0]
  decide

theorem interchange_49 : interchangeLogit model ⟨true, true, false⟩ ⟨false, false, true⟩ = 106 := by
  unfold interchangeLogit
  rw [first_6, first_1]
  decide

theorem interchange_50 : interchangeLogit model ⟨true, true, false⟩ ⟨false, true, false⟩ = 106 := by
  unfold interchangeLogit
  rw [first_6, first_2]
  decide

theorem interchange_51 : interchangeLogit model ⟨true, true, false⟩ ⟨false, true, true⟩ = 106 := by
  unfold interchangeLogit
  rw [first_6, first_3]
  decide

theorem interchange_52 : interchangeLogit model ⟨true, true, false⟩ ⟨true, false, false⟩ = (-658) := by
  unfold interchangeLogit
  rw [first_6, first_4]
  decide

theorem interchange_53 : interchangeLogit model ⟨true, true, false⟩ ⟨true, false, true⟩ = (-663) := by
  unfold interchangeLogit
  rw [first_6, first_5]
  decide

theorem interchange_54 : interchangeLogit model ⟨true, true, false⟩ ⟨true, true, false⟩ = (-658) := by
  unfold interchangeLogit
  rw [first_6]
  decide

theorem interchange_55 : interchangeLogit model ⟨true, true, false⟩ ⟨true, true, true⟩ = (-661) := by
  unfold interchangeLogit
  rw [first_6, first_7]
  decide

theorem interchange_56 : interchangeLogit model ⟨true, true, true⟩ ⟨false, false, false⟩ = 98 := by
  unfold interchangeLogit
  rw [first_7, first_0]
  decide

theorem interchange_57 : interchangeLogit model ⟨true, true, true⟩ ⟨false, false, true⟩ = 109 := by
  unfold interchangeLogit
  rw [first_7, first_1]
  decide

theorem interchange_58 : interchangeLogit model ⟨true, true, true⟩ ⟨false, true, false⟩ = 109 := by
  unfold interchangeLogit
  rw [first_7, first_2]
  decide

theorem interchange_59 : interchangeLogit model ⟨true, true, true⟩ ⟨false, true, true⟩ = 109 := by
  unfold interchangeLogit
  rw [first_7, first_3]
  decide

theorem interchange_60 : interchangeLogit model ⟨true, true, true⟩ ⟨true, false, false⟩ = (-745) := by
  unfold interchangeLogit
  rw [first_7, first_4]
  decide

theorem interchange_61 : interchangeLogit model ⟨true, true, true⟩ ⟨true, false, true⟩ = (-756) := by
  unfold interchangeLogit
  rw [first_7, first_5]
  decide

theorem interchange_62 : interchangeLogit model ⟨true, true, true⟩ ⟨true, true, false⟩ = (-745) := by
  unfold interchangeLogit
  rw [first_7, first_6]
  decide

theorem interchange_63 : interchangeLogit model ⟨true, true, true⟩ ⟨true, true, true⟩ = (-752) := by
  unfold interchangeLogit
  rw [first_7]
  decide

theorem clean_logit_table : cleanLogits model = [(-677), (-705), 760, 702, 796, 987, (-658), (-752)] := by
  simp only [cleanLogits, domain, List.map_cons, List.map_nil, clean_0, clean_1, clean_2, clean_3, clean_4, clean_5, clean_6, clean_7]

theorem interchange_logit_table : interchangeLogits model = [(-677), (-677), (-677), (-677), (-672), (-671), (-672), (-671), (-703), (-705), (-705), (-705), (-727), (-726), (-727), (-725), 762, 760, 760, 760, 291, 287, 291, 287, 699, 702, 702, 702, 221, 213, 221, 221, 1379, 1378, 1378, 1378, 796, 779, 796, 789, 1531, 1537, 1537, 1537, 993, 987, 993, 987, 100, 106, 106, 106, (-658), (-663), (-658), (-661), 98, 109, 109, 109, (-745), (-756), (-745), (-752)] := by
  simp only [interchangeLogits, domain, List.flatMap_cons, List.flatMap_nil, List.map_cons, List.map_nil, interchange_0, interchange_1, interchange_2, interchange_3, interchange_4, interchange_5, interchange_6, interchange_7, interchange_8, interchange_9, interchange_10, interchange_11, interchange_12, interchange_13, interchange_14, interchange_15, interchange_16, interchange_17, interchange_18, interchange_19, interchange_20, interchange_21, interchange_22, interchange_23, interchange_24, interchange_25, interchange_26, interchange_27, interchange_28, interchange_29, interchange_30, interchange_31, interchange_32, interchange_33, interchange_34, interchange_35, interchange_36, interchange_37, interchange_38, interchange_39, interchange_40, interchange_41, interchange_42, interchange_43, interchange_44, interchange_45, interchange_46, interchange_47, interchange_48, interchange_49, interchange_50, interchange_51, interchange_52, interchange_53, interchange_54, interchange_55, interchange_56, interchange_57, interchange_58, interchange_59, interchange_60, interchange_61, interchange_62, interchange_63]
  rfl

theorem clean_wrong_exact : cleanWrong model = [] := by
  simp [cleanWrong, domain, predicts, target, clean_0, clean_1, clean_2, clean_3, clean_4, clean_5, clean_6, clean_7]

theorem interchange_wrong_exact : interchangeWrong model = [(⟨false, false, false⟩, ⟨true, false, false⟩), (⟨false, false, false⟩, ⟨true, false, true⟩), (⟨false, false, false⟩, ⟨true, true, false⟩), (⟨false, false, false⟩, ⟨true, true, true⟩), (⟨false, false, true⟩, ⟨true, false, false⟩), (⟨false, false, true⟩, ⟨true, false, true⟩), (⟨false, false, true⟩, ⟨true, true, false⟩), (⟨false, false, true⟩, ⟨true, true, true⟩), (⟨false, true, false⟩, ⟨true, false, false⟩), (⟨false, true, false⟩, ⟨true, false, true⟩), (⟨false, true, false⟩, ⟨true, true, false⟩), (⟨false, true, false⟩, ⟨true, true, true⟩), (⟨false, true, true⟩, ⟨true, false, false⟩), (⟨false, true, true⟩, ⟨true, false, true⟩), (⟨false, true, true⟩, ⟨true, true, false⟩), (⟨false, true, true⟩, ⟨true, true, true⟩), (⟨true, false, false⟩, ⟨false, false, false⟩), (⟨true, false, false⟩, ⟨false, false, true⟩), (⟨true, false, false⟩, ⟨false, true, false⟩), (⟨true, false, false⟩, ⟨false, true, true⟩), (⟨true, false, true⟩, ⟨false, false, false⟩), (⟨true, false, true⟩, ⟨false, false, true⟩), (⟨true, false, true⟩, ⟨false, true, false⟩), (⟨true, false, true⟩, ⟨false, true, true⟩)] := by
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
