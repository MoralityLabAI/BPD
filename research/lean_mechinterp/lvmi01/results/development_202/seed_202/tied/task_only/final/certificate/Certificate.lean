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

-- Exact deployment model SHA-256: 850a69104c723995d9cf45afbca6793003f82c4e10d95ae5b5eb141ff7f3b234

def firstBlock : Block := {
  attentionWeight := [[14, 62, (-11), (-9)], [(-71), 39, 20, (-2)], [38, (-75), (-9), (-71)], [(-63), 64, (-44), (-44)]],
  attentionBias := [13, 3, 25, (-15)],
  mlpInWeight := [[14, 43, (-25), 33], [78, (-72), (-2), (-3)], [24, 48, (-63), 30], [(-53), (-52), 30, (-31)], [51, (-40), (-7), (-23)], [(-74), (-66), 44, (-37)], [(-47), 5, 19, (-53)], [53, 47, (-56), 29]],
  mlpInBias := [20, 16, (-12), 10, 14, 14, 28, (-28)],
  mlpOutWeight := [[8, 53, (-55), (-35), 56, (-46), (-39), (-49)], [34, 37, (-30), (-34), (-17), (-46), 31, (-11)], [(-20), 50, (-53), (-48), 32, (-40), (-47), (-53)], [44, (-4), (-4), (-53), (-10), (-60), (-69), (-56)]],
  mlpOutBias := [33, 18, 25, 5]
}

def secondBlock : Block := firstBlock

def model : Model := {
  scale := 64, first := firstBlock, second := secondBlock,
  headWeight := [(-61), (-57), (-68), (-46)], headBias := (-39),
  tied := true
}

theorem model_well_formed : wellFormed model = true := by decide

theorem first_0 : firstState model ⟨false, false, false⟩ = [[(-221), (-52), (-159), (-287)], [(-14), (-105), (-32), (-235)], [4, 40, (-68), (-32)], [31, 43, 30, 79]] := by decide

theorem first_1 : firstState model ⟨false, false, true⟩ = [[(-244), (-38), (-184), (-340)], [(-52), (-99), (-71), (-287)], [(-129), (-18), (-64), (-263)], [11, 57, 10, 29]] := by decide

theorem first_2 : firstState model ⟨false, true, false⟩ = [[(-51), 65, (-62), (-8)], [(-69), 104, (-167), 13], [(-56), 27, (-219), (-13)], [(-29), 54, (-123), 86]] := by decide

theorem first_3 : firstState model ⟨false, true, true⟩ = [[(-74), 79, (-87), (-61)], [(-84), 121, (-183), (-29)], [41, 82, 34, (-17)], [(-45), 54, (-137), 64]] := by decide

theorem first_4 : firstState model ⟨true, false, false⟩ = [[247, 24, 163, (-132)], [(-15), (-177), (-44), (-393)], [30, (-29), (-39), (-198)], [16, (-45), 27, (-98)]] := by decide

theorem first_5 : firstState model ⟨true, false, true⟩ = [[206, 29, 122, (-185)], [(-56), (-172), (-86), (-447)], [(-145), (-99), (-90), (-422)], [(-25), (-40), (-14), (-151)]] := by decide

theorem first_6 : firstState model ⟨true, true, false⟩ = [[307, 67, 145, (-50)], [18, 86, (-54), (-26)], [107, 22, (-38), (-36)], [127, 51, 54, 64]] := by decide

theorem first_7 : firstState model ⟨true, true, true⟩ = [[288, 67, 129, (-71)], [(-1), 106, (-72), (-71)], [52, 10, 48, (-173)], [107, 51, 37, 43]] := by decide

theorem clean_0 : cleanLogit model ⟨false, false, false⟩ = (-663) := by
  unfold cleanLogit
  rw [first_0]
  decide

theorem clean_1 : cleanLogit model ⟨false, false, true⟩ = (-860) := by
  unfold cleanLogit
  rw [first_1]
  decide

theorem clean_2 : cleanLogit model ⟨false, true, false⟩ = 1355 := by
  unfold cleanLogit
  rw [first_2]
  decide

theorem clean_3 : cleanLogit model ⟨false, true, true⟩ = 1406 := by
  unfold cleanLogit
  rw [first_3]
  decide

theorem clean_4 : cleanLogit model ⟨true, false, false⟩ = 1634 := by
  unfold cleanLogit
  rw [first_4]
  decide

theorem clean_5 : cleanLogit model ⟨true, false, true⟩ = 1653 := by
  unfold cleanLogit
  rw [first_5]
  decide

theorem clean_6 : cleanLogit model ⟨true, true, false⟩ = (-1315) := by
  unfold cleanLogit
  rw [first_6]
  decide

theorem clean_7 : cleanLogit model ⟨true, true, true⟩ = (-1173) := by
  unfold cleanLogit
  rw [first_7]
  decide

theorem interchange_0 : interchangeLogit model ⟨false, false, false⟩ ⟨false, false, false⟩ = (-663) := by
  unfold interchangeLogit
  rw [first_0]
  decide

theorem interchange_1 : interchangeLogit model ⟨false, false, false⟩ ⟨false, false, true⟩ = (-651) := by
  unfold interchangeLogit
  rw [first_0, first_1]
  decide

theorem interchange_2 : interchangeLogit model ⟨false, false, false⟩ ⟨false, true, false⟩ = (-625) := by
  unfold interchangeLogit
  rw [first_0, first_2]
  decide

theorem interchange_3 : interchangeLogit model ⟨false, false, false⟩ ⟨false, true, true⟩ = (-615) := by
  unfold interchangeLogit
  rw [first_0, first_3]
  decide

theorem interchange_4 : interchangeLogit model ⟨false, false, false⟩ ⟨true, false, false⟩ = (-653) := by
  unfold interchangeLogit
  rw [first_0, first_4]
  decide

theorem interchange_5 : interchangeLogit model ⟨false, false, false⟩ ⟨true, false, true⟩ = (-627) := by
  unfold interchangeLogit
  rw [first_0, first_5]
  decide

theorem interchange_6 : interchangeLogit model ⟨false, false, false⟩ ⟨true, true, false⟩ = (-894) := by
  unfold interchangeLogit
  rw [first_0, first_6]
  decide

theorem interchange_7 : interchangeLogit model ⟨false, false, false⟩ ⟨true, true, true⟩ = (-828) := by
  unfold interchangeLogit
  rw [first_0, first_7]
  decide

theorem interchange_8 : interchangeLogit model ⟨false, false, true⟩ ⟨false, false, false⟩ = (-853) := by
  unfold interchangeLogit
  rw [first_1, first_0]
  decide

theorem interchange_9 : interchangeLogit model ⟨false, false, true⟩ ⟨false, false, true⟩ = (-860) := by
  unfold interchangeLogit
  rw [first_1]
  decide

theorem interchange_10 : interchangeLogit model ⟨false, false, true⟩ ⟨false, true, false⟩ = (-845) := by
  unfold interchangeLogit
  rw [first_1, first_2]
  decide

theorem interchange_11 : interchangeLogit model ⟨false, false, true⟩ ⟨false, true, true⟩ = (-834) := by
  unfold interchangeLogit
  rw [first_1, first_3]
  decide

theorem interchange_12 : interchangeLogit model ⟨false, false, true⟩ ⟨true, false, false⟩ = (-856) := by
  unfold interchangeLogit
  rw [first_1, first_4]
  decide

theorem interchange_13 : interchangeLogit model ⟨false, false, true⟩ ⟨true, false, true⟩ = (-847) := by
  unfold interchangeLogit
  rw [first_1, first_5]
  decide

theorem interchange_14 : interchangeLogit model ⟨false, false, true⟩ ⟨true, true, false⟩ = (-909) := by
  unfold interchangeLogit
  rw [first_1, first_6]
  decide

theorem interchange_15 : interchangeLogit model ⟨false, false, true⟩ ⟨true, true, true⟩ = (-852) := by
  unfold interchangeLogit
  rw [first_1, first_7]
  decide

theorem interchange_16 : interchangeLogit model ⟨false, true, false⟩ ⟨false, false, false⟩ = 1261 := by
  unfold interchangeLogit
  rw [first_2, first_0]
  decide

theorem interchange_17 : interchangeLogit model ⟨false, true, false⟩ ⟨false, false, true⟩ = 1324 := by
  unfold interchangeLogit
  rw [first_2, first_1]
  decide

theorem interchange_18 : interchangeLogit model ⟨false, true, false⟩ ⟨false, true, false⟩ = 1355 := by
  unfold interchangeLogit
  rw [first_2]
  decide

theorem interchange_19 : interchangeLogit model ⟨false, true, false⟩ ⟨false, true, true⟩ = 1349 := by
  unfold interchangeLogit
  rw [first_2, first_3]
  decide

theorem interchange_20 : interchangeLogit model ⟨false, true, false⟩ ⟨true, false, false⟩ = 1301 := by
  unfold interchangeLogit
  rw [first_2, first_4]
  decide

theorem interchange_21 : interchangeLogit model ⟨false, true, false⟩ ⟨true, false, true⟩ = 1355 := by
  unfold interchangeLogit
  rw [first_2, first_5]
  decide

theorem interchange_22 : interchangeLogit model ⟨false, true, false⟩ ⟨true, true, false⟩ = 875 := by
  unfold interchangeLogit
  rw [first_2, first_6]
  decide

theorem interchange_23 : interchangeLogit model ⟨false, true, false⟩ ⟨true, true, true⟩ = 961 := by
  unfold interchangeLogit
  rw [first_2, first_7]
  decide

theorem interchange_24 : interchangeLogit model ⟨false, true, true⟩ ⟨false, false, false⟩ = 1294 := by
  unfold interchangeLogit
  rw [first_3, first_0]
  decide

theorem interchange_25 : interchangeLogit model ⟨false, true, true⟩ ⟨false, false, true⟩ = 1357 := by
  unfold interchangeLogit
  rw [first_3, first_1]
  decide

theorem interchange_26 : interchangeLogit model ⟨false, true, true⟩ ⟨false, true, false⟩ = 1407 := by
  unfold interchangeLogit
  rw [first_3, first_2]
  decide

theorem interchange_27 : interchangeLogit model ⟨false, true, true⟩ ⟨false, true, true⟩ = 1406 := by
  unfold interchangeLogit
  rw [first_3]
  decide

theorem interchange_28 : interchangeLogit model ⟨false, true, true⟩ ⟨true, false, false⟩ = 1344 := by
  unfold interchangeLogit
  rw [first_3, first_4]
  decide

theorem interchange_29 : interchangeLogit model ⟨false, true, true⟩ ⟨true, false, true⟩ = 1413 := by
  unfold interchangeLogit
  rw [first_3, first_5]
  decide

theorem interchange_30 : interchangeLogit model ⟨false, true, true⟩ ⟨true, true, false⟩ = 882 := by
  unfold interchangeLogit
  rw [first_3, first_6]
  decide

theorem interchange_31 : interchangeLogit model ⟨false, true, true⟩ ⟨true, true, true⟩ = 970 := by
  unfold interchangeLogit
  rw [first_3, first_7]
  decide

theorem interchange_32 : interchangeLogit model ⟨true, false, false⟩ ⟨false, false, false⟩ = 1504 := by
  unfold interchangeLogit
  rw [first_4, first_0]
  decide

theorem interchange_33 : interchangeLogit model ⟨true, false, false⟩ ⟨false, false, true⟩ = 1681 := by
  unfold interchangeLogit
  rw [first_4, first_1]
  decide

theorem interchange_34 : interchangeLogit model ⟨true, false, false⟩ ⟨false, true, false⟩ = 2052 := by
  unfold interchangeLogit
  rw [first_4, first_2]
  decide

theorem interchange_35 : interchangeLogit model ⟨true, false, false⟩ ⟨false, true, true⟩ = 2186 := by
  unfold interchangeLogit
  rw [first_4, first_3]
  decide

theorem interchange_36 : interchangeLogit model ⟨true, false, false⟩ ⟨true, false, false⟩ = 1634 := by
  unfold interchangeLogit
  rw [first_4]
  decide

theorem interchange_37 : interchangeLogit model ⟨true, false, false⟩ ⟨true, false, true⟩ = 2008 := by
  unfold interchangeLogit
  rw [first_4, first_5]
  decide

theorem interchange_38 : interchangeLogit model ⟨true, false, false⟩ ⟨true, true, false⟩ = 632 := by
  unfold interchangeLogit
  rw [first_4, first_6]
  decide

theorem interchange_39 : interchangeLogit model ⟨true, false, false⟩ ⟨true, true, true⟩ = 810 := by
  unfold interchangeLogit
  rw [first_4, first_7]
  decide

theorem interchange_40 : interchangeLogit model ⟨true, false, true⟩ ⟨false, false, false⟩ = 1160 := by
  unfold interchangeLogit
  rw [first_5, first_0]
  decide

theorem interchange_41 : interchangeLogit model ⟨true, false, true⟩ ⟨false, false, true⟩ = 1346 := by
  unfold interchangeLogit
  rw [first_5, first_1]
  decide

theorem interchange_42 : interchangeLogit model ⟨true, false, true⟩ ⟨false, true, false⟩ = 1686 := by
  unfold interchangeLogit
  rw [first_5, first_2]
  decide

theorem interchange_43 : interchangeLogit model ⟨true, false, true⟩ ⟨false, true, true⟩ = 1813 := by
  unfold interchangeLogit
  rw [first_5, first_3]
  decide

theorem interchange_44 : interchangeLogit model ⟨true, false, true⟩ ⟨true, false, false⟩ = 1300 := by
  unfold interchangeLogit
  rw [first_5, first_4]
  decide

theorem interchange_45 : interchangeLogit model ⟨true, false, true⟩ ⟨true, false, true⟩ = 1653 := by
  unfold interchangeLogit
  rw [first_5]
  decide

theorem interchange_46 : interchangeLogit model ⟨true, false, true⟩ ⟨true, true, false⟩ = 296 := by
  unfold interchangeLogit
  rw [first_5, first_6]
  decide

theorem interchange_47 : interchangeLogit model ⟨true, false, true⟩ ⟨true, true, true⟩ = 479 := by
  unfold interchangeLogit
  rw [first_5, first_7]
  decide

theorem interchange_48 : interchangeLogit model ⟨true, true, false⟩ ⟨false, false, false⟩ = (-820) := by
  unfold interchangeLogit
  rw [first_6, first_0]
  decide

theorem interchange_49 : interchangeLogit model ⟨true, true, false⟩ ⟨false, false, true⟩ = (-717) := by
  unfold interchangeLogit
  rw [first_6, first_1]
  decide

theorem interchange_50 : interchangeLogit model ⟨true, true, false⟩ ⟨false, true, false⟩ = (-396) := by
  unfold interchangeLogit
  rw [first_6, first_2]
  decide

theorem interchange_51 : interchangeLogit model ⟨true, true, false⟩ ⟨false, true, true⟩ = (-249) := by
  unfold interchangeLogit
  rw [first_6, first_3]
  decide

theorem interchange_52 : interchangeLogit model ⟨true, true, false⟩ ⟨true, false, false⟩ = (-745) := by
  unfold interchangeLogit
  rw [first_6, first_4]
  decide

theorem interchange_53 : interchangeLogit model ⟨true, true, false⟩ ⟨true, false, true⟩ = (-430) := by
  unfold interchangeLogit
  rw [first_6, first_5]
  decide

theorem interchange_54 : interchangeLogit model ⟨true, true, false⟩ ⟨true, true, false⟩ = (-1315) := by
  unfold interchangeLogit
  rw [first_6]
  decide

theorem interchange_55 : interchangeLogit model ⟨true, true, false⟩ ⟨true, true, true⟩ = (-1214) := by
  unfold interchangeLogit
  rw [first_6, first_7]
  decide

theorem interchange_56 : interchangeLogit model ⟨true, true, true⟩ ⟨false, false, false⟩ = (-808) := by
  unfold interchangeLogit
  rw [first_7, first_0]
  decide

theorem interchange_57 : interchangeLogit model ⟨true, true, true⟩ ⟨false, false, true⟩ = (-708) := by
  unfold interchangeLogit
  rw [first_7, first_1]
  decide

theorem interchange_58 : interchangeLogit model ⟨true, true, true⟩ ⟨false, true, false⟩ = (-506) := by
  unfold interchangeLogit
  rw [first_7, first_2]
  decide

theorem interchange_59 : interchangeLogit model ⟨true, true, true⟩ ⟨false, true, true⟩ = (-421) := by
  unfold interchangeLogit
  rw [first_7, first_3]
  decide

theorem interchange_60 : interchangeLogit model ⟨true, true, true⟩ ⟨true, false, false⟩ = (-733) := by
  unfold interchangeLogit
  rw [first_7, first_4]
  decide

theorem interchange_61 : interchangeLogit model ⟨true, true, true⟩ ⟨true, false, true⟩ = (-524) := by
  unfold interchangeLogit
  rw [first_7, first_5]
  decide

theorem interchange_62 : interchangeLogit model ⟨true, true, true⟩ ⟨true, true, false⟩ = (-1258) := by
  unfold interchangeLogit
  rw [first_7, first_6]
  decide

theorem interchange_63 : interchangeLogit model ⟨true, true, true⟩ ⟨true, true, true⟩ = (-1173) := by
  unfold interchangeLogit
  rw [first_7]
  decide

theorem clean_logit_table : cleanLogits model = [(-663), (-860), 1355, 1406, 1634, 1653, (-1315), (-1173)] := by
  simp only [cleanLogits, domain, List.map_cons, List.map_nil, clean_0, clean_1, clean_2, clean_3, clean_4, clean_5, clean_6, clean_7]

theorem interchange_logit_table : interchangeLogits model = [(-663), (-651), (-625), (-615), (-653), (-627), (-894), (-828), (-853), (-860), (-845), (-834), (-856), (-847), (-909), (-852), 1261, 1324, 1355, 1349, 1301, 1355, 875, 961, 1294, 1357, 1407, 1406, 1344, 1413, 882, 970, 1504, 1681, 2052, 2186, 1634, 2008, 632, 810, 1160, 1346, 1686, 1813, 1300, 1653, 296, 479, (-820), (-717), (-396), (-249), (-745), (-430), (-1315), (-1214), (-808), (-708), (-506), (-421), (-733), (-524), (-1258), (-1173)] := by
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
