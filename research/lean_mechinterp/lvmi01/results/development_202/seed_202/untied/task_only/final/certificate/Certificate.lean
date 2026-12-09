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

-- Exact deployment model SHA-256: bcb8b53b99d343717629359431b394f0dff5804cfbb3c133265650208c535a91

def firstBlock : Block := {
  attentionWeight := [[53, 68, 17, 7], [(-65), 35, 18, (-6)], [34, (-57), (-39), (-15)], [(-54), 58, (-40), (-24)]],
  attentionBias := [1, 3, 8, (-19)],
  mlpInWeight := [[(-49), 35, (-14), 9], [64, (-55), (-3), 5], [(-5), 40, (-39), 20], [(-57), (-9), (-4), (-22)], [26, (-38), 16, (-47)], [(-83), (-35), 38, (-16)], [(-45), 41, 11, (-39)], [61, 38, (-43), 33]],
  mlpInBias := [16, 20, 3, 9, 1, 25, 26, 16],
  mlpOutWeight := [[(-37), 43, (-10), (-44), 44, (-47), (-42), 32], [27, (-19), 27, 18, (-23), (-16), 24, 27], [(-4), 35, (-22), (-25), 25, 7, (-35), (-38)], [(-6), (-33), 45, (-48), (-12), (-50), (-49), (-3)]],
  mlpOutBias := [17, 3, 6, (-16)]
}

def secondBlock : Block := {
  attentionWeight := [[15, 57, (-33), (-21)], [(-70), 34, (-22), (-8)], [(-8), (-61), 14, (-69)], [(-25), 57, (-100), 9]],
  attentionBias := [11, 3, 21, 6],
  mlpInWeight := [[23, 27, (-36), 33], [74, (-70), (-15), (-2)], [30, 39, (-55), 34], [(-37), (-42), 21, (-31)], [(-26), (-16), 39, (-44)], [(-55), (-62), 30, (-47)], [(-52), 46, 23, (-10)], [43, 50, (-42), 36]],
  mlpInBias := [(-21), 27, (-4), 6, (-15), 1, 20, (-15)],
  mlpOutWeight := [[(-29), 50, (-47), (-35), (-22), (-46), 45, (-44)], [(-29), 54, (-51), (-35), (-27), (-45), 48, (-34)], [(-34), 48, (-47), (-43), (-35), (-35), 48, (-44)], [(-42), 41, (-29), (-30), (-32), (-40), 34, (-50)]],
  mlpOutBias := [34, 34, 34, 34]
}

def model : Model := {
  scale := 64, first := firstBlock, second := secondBlock,
  headWeight := [(-56), (-53), (-62), (-39)], headBias := (-33),
  tied := false
}

theorem model_well_formed : wellFormed model = true := by decide

theorem first_0 : firstState model ⟨false, false, false⟩ = [[(-387), 70, (-61), (-324)], [(-97), (-88), 41, (-203)], [(-140), 66, (-100), (-123)], [(-119), 29, 4, (-48)]] := by decide

theorem first_1 : firstState model ⟨false, false, true⟩ = [[(-369), 90, (-89), (-329)], [(-74), (-73), 18, (-214)], [(-153), 33, 28, (-226)], [(-95), 57, (-34), (-51)]] := by decide

theorem first_2 : firstState model ⟨false, true, false⟩ = [[(-245), 94, (-73), (-154)], [(-35), 204, (-117), (-21)], [16, 113, (-151), 14], [33, 90, (-62), 81]] := by decide

theorem first_3 : firstState model ⟨false, true, true⟩ = [[(-228), 116, (-103), (-155)], [(-26), 228, (-155), (-40)], [(-19), 61, 6, (-77)], [47, 110, (-95), 68]] := by decide

theorem first_4 : firstState model ⟨true, false, false⟩ = [[199, (-80), 121, (-125)], [20, (-166), 122, (-244)], [(-17), (-37), (-15), (-169)], [(-14), (-52), 67, (-76)]] := by decide

theorem first_5 : firstState model ⟨true, false, true⟩ = [[217, (-65), 92, (-154)], [47, (-151), 99, (-254)], [(-34), (-47), 100, (-252)], [13, (-37), 44, (-86)]] := by decide

theorem first_6 : firstState model ⟨true, true, false⟩ = [[270, (-29), 51, (-106)], [27, 118, (-59), (-57)], [123, 6, (-60), (-50)], [112, (-1), 12, 3]] := by decide

theorem first_7 : firstState model ⟨true, true, true⟩ = [[293, (-16), 25, (-129)], [39, 141, (-97), (-76)], [96, (-29), 95, (-123)], [129, 20, (-22), (-11)]] := by decide

theorem clean_0 : cleanLogit model ⟨false, false, false⟩ = (-1169) := by
  unfold cleanLogit
  rw [first_0]
  decide

theorem clean_1 : cleanLogit model ⟨false, false, true⟩ = (-1036) := by
  unfold cleanLogit
  rw [first_1]
  decide

theorem clean_2 : cleanLogit model ⟨false, true, false⟩ = 2839 := by
  unfold cleanLogit
  rw [first_2]
  decide

theorem clean_3 : cleanLogit model ⟨false, true, true⟩ = 2836 := by
  unfold cleanLogit
  rw [first_3]
  decide

theorem clean_4 : cleanLogit model ⟨true, false, false⟩ = 2083 := by
  unfold cleanLogit
  rw [first_4]
  decide

theorem clean_5 : cleanLogit model ⟨true, false, true⟩ = 1939 := by
  unfold cleanLogit
  rw [first_5]
  decide

theorem clean_6 : cleanLogit model ⟨true, true, false⟩ = (-1201) := by
  unfold cleanLogit
  rw [first_6]
  decide

theorem clean_7 : cleanLogit model ⟨true, true, true⟩ = (-1249) := by
  unfold cleanLogit
  rw [first_7]
  decide

theorem interchange_0 : interchangeLogit model ⟨false, false, false⟩ ⟨false, false, false⟩ = (-1169) := by
  unfold interchangeLogit
  rw [first_0]
  decide

theorem interchange_1 : interchangeLogit model ⟨false, false, false⟩ ⟨false, false, true⟩ = (-1111) := by
  unfold interchangeLogit
  rw [first_0, first_1]
  decide

theorem interchange_2 : interchangeLogit model ⟨false, false, false⟩ ⟨false, true, false⟩ = (-656) := by
  unfold interchangeLogit
  rw [first_0, first_2]
  decide

theorem interchange_3 : interchangeLogit model ⟨false, false, false⟩ ⟨false, true, true⟩ = (-603) := by
  unfold interchangeLogit
  rw [first_0, first_3]
  decide

theorem interchange_4 : interchangeLogit model ⟨false, false, false⟩ ⟨true, false, false⟩ = (-844) := by
  unfold interchangeLogit
  rw [first_0, first_4]
  decide

theorem interchange_5 : interchangeLogit model ⟨false, false, false⟩ ⟨true, false, true⟩ = (-736) := by
  unfold interchangeLogit
  rw [first_0, first_5]
  decide

theorem interchange_6 : interchangeLogit model ⟨false, false, false⟩ ⟨true, true, false⟩ = (-351) := by
  unfold interchangeLogit
  rw [first_0, first_6]
  decide

theorem interchange_7 : interchangeLogit model ⟨false, false, false⟩ ⟨true, true, true⟩ = (-281) := by
  unfold interchangeLogit
  rw [first_0, first_7]
  decide

theorem interchange_8 : interchangeLogit model ⟨false, false, true⟩ ⟨false, false, false⟩ = (-1126) := by
  unfold interchangeLogit
  rw [first_1, first_0]
  decide

theorem interchange_9 : interchangeLogit model ⟨false, false, true⟩ ⟨false, false, true⟩ = (-1036) := by
  unfold interchangeLogit
  rw [first_1]
  decide

theorem interchange_10 : interchangeLogit model ⟨false, false, true⟩ ⟨false, true, false⟩ = (-558) := by
  unfold interchangeLogit
  rw [first_1, first_2]
  decide

theorem interchange_11 : interchangeLogit model ⟨false, false, true⟩ ⟨false, true, true⟩ = (-503) := by
  unfold interchangeLogit
  rw [first_1, first_3]
  decide

theorem interchange_12 : interchangeLogit model ⟨false, false, true⟩ ⟨true, false, false⟩ = (-740) := by
  unfold interchangeLogit
  rw [first_1, first_4]
  decide

theorem interchange_13 : interchangeLogit model ⟨false, false, true⟩ ⟨true, false, true⟩ = (-639) := by
  unfold interchangeLogit
  rw [first_1, first_5]
  decide

theorem interchange_14 : interchangeLogit model ⟨false, false, true⟩ ⟨true, true, false⟩ = (-247) := by
  unfold interchangeLogit
  rw [first_1, first_6]
  decide

theorem interchange_15 : interchangeLogit model ⟨false, false, true⟩ ⟨true, true, true⟩ = (-181) := by
  unfold interchangeLogit
  rw [first_1, first_7]
  decide

theorem interchange_16 : interchangeLogit model ⟨false, true, false⟩ ⟨false, false, false⟩ = 2403 := by
  unfold interchangeLogit
  rw [first_2, first_0]
  decide

theorem interchange_17 : interchangeLogit model ⟨false, true, false⟩ ⟨false, false, true⟩ = 2499 := by
  unfold interchangeLogit
  rw [first_2, first_1]
  decide

theorem interchange_18 : interchangeLogit model ⟨false, true, false⟩ ⟨false, true, false⟩ = 2839 := by
  unfold interchangeLogit
  rw [first_2]
  decide

theorem interchange_19 : interchangeLogit model ⟨false, true, false⟩ ⟨false, true, true⟩ = 2808 := by
  unfold interchangeLogit
  rw [first_2, first_3]
  decide

theorem interchange_20 : interchangeLogit model ⟨false, true, false⟩ ⟨true, false, false⟩ = 2769 := by
  unfold interchangeLogit
  rw [first_2, first_4]
  decide

theorem interchange_21 : interchangeLogit model ⟨false, true, false⟩ ⟨true, false, true⟩ = 2807 := by
  unfold interchangeLogit
  rw [first_2, first_5]
  decide

theorem interchange_22 : interchangeLogit model ⟨false, true, false⟩ ⟨true, true, false⟩ = 2656 := by
  unfold interchangeLogit
  rw [first_2, first_6]
  decide

theorem interchange_23 : interchangeLogit model ⟨false, true, false⟩ ⟨true, true, true⟩ = 2615 := by
  unfold interchangeLogit
  rw [first_2, first_7]
  decide

theorem interchange_24 : interchangeLogit model ⟨false, true, true⟩ ⟨false, false, false⟩ = 2343 := by
  unfold interchangeLogit
  rw [first_3, first_0]
  decide

theorem interchange_25 : interchangeLogit model ⟨false, true, true⟩ ⟨false, false, true⟩ = 2440 := by
  unfold interchangeLogit
  rw [first_3, first_1]
  decide

theorem interchange_26 : interchangeLogit model ⟨false, true, true⟩ ⟨false, true, false⟩ = 2819 := by
  unfold interchangeLogit
  rw [first_3, first_2]
  decide

theorem interchange_27 : interchangeLogit model ⟨false, true, true⟩ ⟨false, true, true⟩ = 2836 := by
  unfold interchangeLogit
  rw [first_3]
  decide

theorem interchange_28 : interchangeLogit model ⟨false, true, true⟩ ⟨true, false, false⟩ = 2751 := by
  unfold interchangeLogit
  rw [first_3, first_4]
  decide

theorem interchange_29 : interchangeLogit model ⟨false, true, true⟩ ⟨true, false, true⟩ = 2788 := by
  unfold interchangeLogit
  rw [first_3, first_5]
  decide

theorem interchange_30 : interchangeLogit model ⟨false, true, true⟩ ⟨true, true, false⟩ = 2688 := by
  unfold interchangeLogit
  rw [first_3, first_6]
  decide

theorem interchange_31 : interchangeLogit model ⟨false, true, true⟩ ⟨true, true, true⟩ = 2641 := by
  unfold interchangeLogit
  rw [first_3, first_7]
  decide

theorem interchange_32 : interchangeLogit model ⟨true, false, false⟩ ⟨false, false, false⟩ = 2294 := by
  unfold interchangeLogit
  rw [first_4, first_0]
  decide

theorem interchange_33 : interchangeLogit model ⟨true, false, false⟩ ⟨false, false, true⟩ = 2274 := by
  unfold interchangeLogit
  rw [first_4, first_1]
  decide

theorem interchange_34 : interchangeLogit model ⟨true, false, false⟩ ⟨false, true, false⟩ = 1874 := by
  unfold interchangeLogit
  rw [first_4, first_2]
  decide

theorem interchange_35 : interchangeLogit model ⟨true, false, false⟩ ⟨false, true, true⟩ = 1814 := by
  unfold interchangeLogit
  rw [first_4, first_3]
  decide

theorem interchange_36 : interchangeLogit model ⟨true, false, false⟩ ⟨true, false, false⟩ = 2083 := by
  unfold interchangeLogit
  rw [first_4]
  decide

theorem interchange_37 : interchangeLogit model ⟨true, false, false⟩ ⟨true, false, true⟩ = 1962 := by
  unfold interchangeLogit
  rw [first_4, first_5]
  decide

theorem interchange_38 : interchangeLogit model ⟨true, false, false⟩ ⟨true, true, false⟩ = 1502 := by
  unfold interchangeLogit
  rw [first_4, first_6]
  decide

theorem interchange_39 : interchangeLogit model ⟨true, false, false⟩ ⟨true, true, true⟩ = 1383 := by
  unfold interchangeLogit
  rw [first_4, first_7]
  decide

theorem interchange_40 : interchangeLogit model ⟨true, false, true⟩ ⟨false, false, false⟩ = 2273 := by
  unfold interchangeLogit
  rw [first_5, first_0]
  decide

theorem interchange_41 : interchangeLogit model ⟨true, false, true⟩ ⟨false, false, true⟩ = 2258 := by
  unfold interchangeLogit
  rw [first_5, first_1]
  decide

theorem interchange_42 : interchangeLogit model ⟨true, false, true⟩ ⟨false, true, false⟩ = 1844 := by
  unfold interchangeLogit
  rw [first_5, first_2]
  decide

theorem interchange_43 : interchangeLogit model ⟨true, false, true⟩ ⟨false, true, true⟩ = 1783 := by
  unfold interchangeLogit
  rw [first_5, first_3]
  decide

theorem interchange_44 : interchangeLogit model ⟨true, false, true⟩ ⟨true, false, false⟩ = 2059 := by
  unfold interchangeLogit
  rw [first_5, first_4]
  decide

theorem interchange_45 : interchangeLogit model ⟨true, false, true⟩ ⟨true, false, true⟩ = 1939 := by
  unfold interchangeLogit
  rw [first_5]
  decide

theorem interchange_46 : interchangeLogit model ⟨true, false, true⟩ ⟨true, true, false⟩ = 1481 := by
  unfold interchangeLogit
  rw [first_5, first_6]
  decide

theorem interchange_47 : interchangeLogit model ⟨true, false, true⟩ ⟨true, true, true⟩ = 1367 := by
  unfold interchangeLogit
  rw [first_5, first_7]
  decide

theorem interchange_48 : interchangeLogit model ⟨true, true, false⟩ ⟨false, false, false⟩ = 200 := by
  unfold interchangeLogit
  rw [first_6, first_0]
  decide

theorem interchange_49 : interchangeLogit model ⟨true, true, false⟩ ⟨false, false, true⟩ = 86 := by
  unfold interchangeLogit
  rw [first_6, first_1]
  decide

theorem interchange_50 : interchangeLogit model ⟨true, true, false⟩ ⟨false, true, false⟩ = (-765) := by
  unfold interchangeLogit
  rw [first_6, first_2]
  decide

theorem interchange_51 : interchangeLogit model ⟨true, true, false⟩ ⟨false, true, true⟩ = (-856) := by
  unfold interchangeLogit
  rw [first_6, first_3]
  decide

theorem interchange_52 : interchangeLogit model ⟨true, true, false⟩ ⟨true, false, false⟩ = (-451) := by
  unfold interchangeLogit
  rw [first_6, first_4]
  decide

theorem interchange_53 : interchangeLogit model ⟨true, true, false⟩ ⟨true, false, true⟩ = (-638) := by
  unfold interchangeLogit
  rw [first_6, first_5]
  decide

theorem interchange_54 : interchangeLogit model ⟨true, true, false⟩ ⟨true, true, false⟩ = (-1201) := by
  unfold interchangeLogit
  rw [first_6]
  decide

theorem interchange_55 : interchangeLogit model ⟨true, true, false⟩ ⟨true, true, true⟩ = (-1278) := by
  unfold interchangeLogit
  rw [first_6, first_7]
  decide

theorem interchange_56 : interchangeLogit model ⟨true, true, true⟩ ⟨false, false, false⟩ = 209 := by
  unfold interchangeLogit
  rw [first_7, first_0]
  decide

theorem interchange_57 : interchangeLogit model ⟨true, true, true⟩ ⟨false, false, true⟩ = 94 := by
  unfold interchangeLogit
  rw [first_7, first_1]
  decide

theorem interchange_58 : interchangeLogit model ⟨true, true, true⟩ ⟨false, true, false⟩ = (-739) := by
  unfold interchangeLogit
  rw [first_7, first_2]
  decide

theorem interchange_59 : interchangeLogit model ⟨true, true, true⟩ ⟨false, true, true⟩ = (-836) := by
  unfold interchangeLogit
  rw [first_7, first_3]
  decide

theorem interchange_60 : interchangeLogit model ⟨true, true, true⟩ ⟨true, false, false⟩ = (-411) := by
  unfold interchangeLogit
  rw [first_7, first_4]
  decide

theorem interchange_61 : interchangeLogit model ⟨true, true, true⟩ ⟨true, false, true⟩ = (-600) := by
  unfold interchangeLogit
  rw [first_7, first_5]
  decide

theorem interchange_62 : interchangeLogit model ⟨true, true, true⟩ ⟨true, true, false⟩ = (-1175) := by
  unfold interchangeLogit
  rw [first_7, first_6]
  decide

theorem interchange_63 : interchangeLogit model ⟨true, true, true⟩ ⟨true, true, true⟩ = (-1249) := by
  unfold interchangeLogit
  rw [first_7]
  decide

theorem clean_logit_table : cleanLogits model = [(-1169), (-1036), 2839, 2836, 2083, 1939, (-1201), (-1249)] := by
  simp only [cleanLogits, domain, List.map_cons, List.map_nil, clean_0, clean_1, clean_2, clean_3, clean_4, clean_5, clean_6, clean_7]

theorem interchange_logit_table : interchangeLogits model = [(-1169), (-1111), (-656), (-603), (-844), (-736), (-351), (-281), (-1126), (-1036), (-558), (-503), (-740), (-639), (-247), (-181), 2403, 2499, 2839, 2808, 2769, 2807, 2656, 2615, 2343, 2440, 2819, 2836, 2751, 2788, 2688, 2641, 2294, 2274, 1874, 1814, 2083, 1962, 1502, 1383, 2273, 2258, 1844, 1783, 2059, 1939, 1481, 1367, 200, 86, (-765), (-856), (-451), (-638), (-1201), (-1278), 209, 94, (-739), (-836), (-411), (-600), (-1175), (-1249)] := by
  simp only [interchangeLogits, domain, List.flatMap_cons, List.flatMap_nil, List.map_cons, List.map_nil, interchange_0, interchange_1, interchange_2, interchange_3, interchange_4, interchange_5, interchange_6, interchange_7, interchange_8, interchange_9, interchange_10, interchange_11, interchange_12, interchange_13, interchange_14, interchange_15, interchange_16, interchange_17, interchange_18, interchange_19, interchange_20, interchange_21, interchange_22, interchange_23, interchange_24, interchange_25, interchange_26, interchange_27, interchange_28, interchange_29, interchange_30, interchange_31, interchange_32, interchange_33, interchange_34, interchange_35, interchange_36, interchange_37, interchange_38, interchange_39, interchange_40, interchange_41, interchange_42, interchange_43, interchange_44, interchange_45, interchange_46, interchange_47, interchange_48, interchange_49, interchange_50, interchange_51, interchange_52, interchange_53, interchange_54, interchange_55, interchange_56, interchange_57, interchange_58, interchange_59, interchange_60, interchange_61, interchange_62, interchange_63]
  rfl

theorem clean_wrong_exact : cleanWrong model = [] := by
  simp [cleanWrong, domain, predicts, target, clean_0, clean_1, clean_2, clean_3, clean_4, clean_5, clean_6, clean_7]

theorem interchange_wrong_exact : interchangeWrong model = [(⟨false, false, false⟩, ⟨true, false, false⟩), (⟨false, false, false⟩, ⟨true, false, true⟩), (⟨false, false, false⟩, ⟨true, true, false⟩), (⟨false, false, false⟩, ⟨true, true, true⟩), (⟨false, false, true⟩, ⟨true, false, false⟩), (⟨false, false, true⟩, ⟨true, false, true⟩), (⟨false, false, true⟩, ⟨true, true, false⟩), (⟨false, false, true⟩, ⟨true, true, true⟩), (⟨false, true, false⟩, ⟨true, false, false⟩), (⟨false, true, false⟩, ⟨true, false, true⟩), (⟨false, true, false⟩, ⟨true, true, false⟩), (⟨false, true, false⟩, ⟨true, true, true⟩), (⟨false, true, true⟩, ⟨true, false, false⟩), (⟨false, true, true⟩, ⟨true, false, true⟩), (⟨false, true, true⟩, ⟨true, true, false⟩), (⟨false, true, true⟩, ⟨true, true, true⟩), (⟨true, false, false⟩, ⟨false, false, false⟩), (⟨true, false, false⟩, ⟨false, false, true⟩), (⟨true, false, false⟩, ⟨false, true, false⟩), (⟨true, false, false⟩, ⟨false, true, true⟩), (⟨true, false, true⟩, ⟨false, false, false⟩), (⟨true, false, true⟩, ⟨false, false, true⟩), (⟨true, false, true⟩, ⟨false, true, false⟩), (⟨true, false, true⟩, ⟨false, true, true⟩), (⟨true, true, false⟩, ⟨false, true, false⟩), (⟨true, true, false⟩, ⟨false, true, true⟩), (⟨true, true, true⟩, ⟨false, true, false⟩), (⟨true, true, true⟩, ⟨false, true, true⟩)] := by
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
