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

-- Exact deployment model SHA-256: 998f001f177fa8483439a4b357bacd189d31757480888ca4b38674d3375b84cd

def firstBlock : Block := {
  attentionWeight := [[(-11), 39, 41, (-28)], [(-120), 1, (-5), (-49)], [(-86), (-49), 4, 69], [58, (-68), (-22), (-41)]],
  attentionBias := [(-42), (-4), 17, (-10)],
  mlpInWeight := [[(-42), (-20), (-45), 12], [(-8), 46, (-16), (-111)], [65, (-45), 40, (-80)], [(-115), 83, (-32), 20], [8, 28, (-19), (-109)], [(-70), (-80), (-1), 0], [19, (-79), (-62), 47], [15, (-84), (-69), 45]],
  mlpInBias := [5, 8, 32, 10, 9, (-24), (-16), (-3)],
  mlpOutWeight := [[(-44), 18, (-11), 13, 18, 68, 44, 48], [(-3), (-166), 86, 101, (-146), 0, 73, 76], [6, 18, (-19), (-9), (-4), 20, (-41), (-34)], [41, (-7), 49, 74, (-3), 45, 26, 59]],
  mlpOutBias := [(-45), (-38), 34, 49]
}

def secondBlock : Block := firstBlock

def model : Model := {
  scale := 64, first := firstBlock, second := secondBlock,
  headWeight := [42, 162, (-34), (-10)], headBias := (-56),
  tied := true
}

theorem model_well_formed : wellFormed model = true := by decide

theorem first_0 : firstState model ⟨false, false, false⟩ = [[(-38), 223, 115, 385], [(-10), 30, 116, 197], [(-57), 9, 42, 241], [(-59), 180, 92, 275]] := by decide

theorem first_1 : firstState model ⟨false, false, true⟩ = [[(-27), 73, 118, 296], [(-12), 36, 103, 160], [(-79), 48, 146, 135], [(-63), 109, 94, 195]] := by decide

theorem first_2 : firstState model ⟨false, true, false⟩ = [[(-9), (-145), 101, 287], [7, (-293), 82, 177], [(-31), (-334), 22, 156], [(-67), 131, 65, 187]] := by decide

theorem first_3 : firstState model ⟨false, true, true⟩ = [[(-4), (-256), 95, 222], [21, (-396), 82, 141], [(-48), (-259), 122, 82], [(-64), 79, 65, 128]] := by decide

theorem first_4 : firstState model ⟨true, false, false⟩ = [[22, 61, 18, 186], [171, 117, 2, 404], [74, 265, (-71), 440], [65, 202, 13, 440]] := by decide

theorem first_5 : firstState model ⟨true, false, true⟩ = [[21, 104, 4, 181], [174, 161, (-13), 395], [(-11), (-3), 134, 165], [65, 130, 16, 354]] := by decide

theorem first_6 : firstState model ⟨true, true, false⟩ = [[27, 74, (-33), 178], [(-56), (-72), 35, 192], [90, 82, (-99), 358], [64, 167, (-20), 363]] := by decide

theorem first_7 : firstState model ⟨true, true, true⟩ = [[35, 41, (-46), 173], [(-38), (-195), 34, 127], [(-16), 1, 90, 150], [65, 91, (-19), 273]] := by decide

theorem clean_0 : cleanLogit model ⟨false, false, false⟩ = (-560) := by
  unfold cleanLogit
  rw [first_0]
  decide

theorem clean_1 : cleanLogit model ⟨false, false, true⟩ = (-580) := by
  unfold cleanLogit
  rw [first_1]
  decide

theorem clean_2 : cleanLogit model ⟨false, true, false⟩ = 669 := by
  unfold cleanLogit
  rw [first_2]
  decide

theorem clean_3 : cleanLogit model ⟨false, true, true⟩ = 567 := by
  unfold cleanLogit
  rw [first_3]
  decide

theorem clean_4 : cleanLogit model ⟨true, false, false⟩ = 711 := by
  unfold cleanLogit
  rw [first_4]
  decide

theorem clean_5 : cleanLogit model ⟨true, false, true⟩ = 693 := by
  unfold cleanLogit
  rw [first_5]
  decide

theorem clean_6 : cleanLogit model ⟨true, true, false⟩ = (-561) := by
  unfold cleanLogit
  rw [first_6]
  decide

theorem clean_7 : cleanLogit model ⟨true, true, true⟩ = (-505) := by
  unfold cleanLogit
  rw [first_7]
  decide

theorem interchange_0 : interchangeLogit model ⟨false, false, false⟩ ⟨false, false, false⟩ = (-560) := by
  unfold interchangeLogit
  rw [first_0]
  decide

theorem interchange_1 : interchangeLogit model ⟨false, false, false⟩ ⟨false, false, true⟩ = (-575) := by
  unfold interchangeLogit
  rw [first_0, first_1]
  decide

theorem interchange_2 : interchangeLogit model ⟨false, false, false⟩ ⟨false, true, false⟩ = (-581) := by
  unfold interchangeLogit
  rw [first_0, first_2]
  decide

theorem interchange_3 : interchangeLogit model ⟨false, false, false⟩ ⟨false, true, true⟩ = (-594) := by
  unfold interchangeLogit
  rw [first_0, first_3]
  decide

theorem interchange_4 : interchangeLogit model ⟨false, false, false⟩ ⟨true, false, false⟩ = 588 := by
  unfold interchangeLogit
  rw [first_0, first_4]
  decide

theorem interchange_5 : interchangeLogit model ⟨false, false, false⟩ ⟨true, false, true⟩ = 588 := by
  unfold interchangeLogit
  rw [first_0, first_5]
  decide

theorem interchange_6 : interchangeLogit model ⟨false, false, false⟩ ⟨true, true, false⟩ = 558 := by
  unfold interchangeLogit
  rw [first_0, first_6]
  decide

theorem interchange_7 : interchangeLogit model ⟨false, false, false⟩ ⟨true, true, true⟩ = 588 := by
  unfold interchangeLogit
  rw [first_0, first_7]
  decide

theorem interchange_8 : interchangeLogit model ⟨false, false, true⟩ ⟨false, false, false⟩ = (-546) := by
  unfold interchangeLogit
  rw [first_1, first_0]
  decide

theorem interchange_9 : interchangeLogit model ⟨false, false, true⟩ ⟨false, false, true⟩ = (-580) := by
  unfold interchangeLogit
  rw [first_1]
  decide

theorem interchange_10 : interchangeLogit model ⟨false, false, true⟩ ⟨false, true, false⟩ = (-625) := by
  unfold interchangeLogit
  rw [first_1, first_2]
  decide

theorem interchange_11 : interchangeLogit model ⟨false, false, true⟩ ⟨false, true, true⟩ = (-591) := by
  unfold interchangeLogit
  rw [first_1, first_3]
  decide

theorem interchange_12 : interchangeLogit model ⟨false, false, true⟩ ⟨true, false, false⟩ = 612 := by
  unfold interchangeLogit
  rw [first_1, first_4]
  decide

theorem interchange_13 : interchangeLogit model ⟨false, false, true⟩ ⟨true, false, true⟩ = 612 := by
  unfold interchangeLogit
  rw [first_1, first_5]
  decide

theorem interchange_14 : interchangeLogit model ⟨false, false, true⟩ ⟨true, true, false⟩ = 601 := by
  unfold interchangeLogit
  rw [first_1, first_6]
  decide

theorem interchange_15 : interchangeLogit model ⟨false, false, true⟩ ⟨true, true, true⟩ = 612 := by
  unfold interchangeLogit
  rw [first_1, first_7]
  decide

theorem interchange_16 : interchangeLogit model ⟨false, true, false⟩ ⟨false, false, false⟩ = 599 := by
  unfold interchangeLogit
  rw [first_2, first_0]
  decide

theorem interchange_17 : interchangeLogit model ⟨false, true, false⟩ ⟨false, false, true⟩ = 630 := by
  unfold interchangeLogit
  rw [first_2, first_1]
  decide

theorem interchange_18 : interchangeLogit model ⟨false, true, false⟩ ⟨false, true, false⟩ = 669 := by
  unfold interchangeLogit
  rw [first_2]
  decide

theorem interchange_19 : interchangeLogit model ⟨false, true, false⟩ ⟨false, true, true⟩ = 648 := by
  unfold interchangeLogit
  rw [first_2, first_3]
  decide

theorem interchange_20 : interchangeLogit model ⟨false, true, false⟩ ⟨true, false, false⟩ = (-518) := by
  unfold interchangeLogit
  rw [first_2, first_4]
  decide

theorem interchange_21 : interchangeLogit model ⟨false, true, false⟩ ⟨true, false, true⟩ = (-518) := by
  unfold interchangeLogit
  rw [first_2, first_5]
  decide

theorem interchange_22 : interchangeLogit model ⟨false, true, false⟩ ⟨true, true, false⟩ = (-502) := by
  unfold interchangeLogit
  rw [first_2, first_6]
  decide

theorem interchange_23 : interchangeLogit model ⟨false, true, false⟩ ⟨true, true, true⟩ = (-518) := by
  unfold interchangeLogit
  rw [first_2, first_7]
  decide

theorem interchange_24 : interchangeLogit model ⟨false, true, true⟩ ⟨false, false, false⟩ = 528 := by
  unfold interchangeLogit
  rw [first_3, first_0]
  decide

theorem interchange_25 : interchangeLogit model ⟨false, true, true⟩ ⟨false, false, true⟩ = 561 := by
  unfold interchangeLogit
  rw [first_3, first_1]
  decide

theorem interchange_26 : interchangeLogit model ⟨false, true, true⟩ ⟨false, true, false⟩ = 597 := by
  unfold interchangeLogit
  rw [first_3, first_2]
  decide

theorem interchange_27 : interchangeLogit model ⟨false, true, true⟩ ⟨false, true, true⟩ = 567 := by
  unfold interchangeLogit
  rw [first_3]
  decide

theorem interchange_28 : interchangeLogit model ⟨false, true, true⟩ ⟨true, false, false⟩ = (-589) := by
  unfold interchangeLogit
  rw [first_3, first_4]
  decide

theorem interchange_29 : interchangeLogit model ⟨false, true, true⟩ ⟨true, false, true⟩ = (-589) := by
  unfold interchangeLogit
  rw [first_3, first_5]
  decide

theorem interchange_30 : interchangeLogit model ⟨false, true, true⟩ ⟨true, true, false⟩ = (-582) := by
  unfold interchangeLogit
  rw [first_3, first_6]
  decide

theorem interchange_31 : interchangeLogit model ⟨false, true, true⟩ ⟨true, true, true⟩ = (-589) := by
  unfold interchangeLogit
  rw [first_3, first_7]
  decide

theorem interchange_32 : interchangeLogit model ⟨true, false, false⟩ ⟨false, false, false⟩ = (-646) := by
  unfold interchangeLogit
  rw [first_4, first_0]
  decide

theorem interchange_33 : interchangeLogit model ⟨true, false, false⟩ ⟨false, false, true⟩ = (-621) := by
  unfold interchangeLogit
  rw [first_4, first_1]
  decide

theorem interchange_34 : interchangeLogit model ⟨true, false, false⟩ ⟨false, true, false⟩ = (-598) := by
  unfold interchangeLogit
  rw [first_4, first_2]
  decide

theorem interchange_35 : interchangeLogit model ⟨true, false, false⟩ ⟨false, true, true⟩ = (-604) := by
  unfold interchangeLogit
  rw [first_4, first_3]
  decide

theorem interchange_36 : interchangeLogit model ⟨true, false, false⟩ ⟨true, false, false⟩ = 711 := by
  unfold interchangeLogit
  rw [first_4]
  decide

theorem interchange_37 : interchangeLogit model ⟨true, false, false⟩ ⟨true, false, true⟩ = 711 := by
  unfold interchangeLogit
  rw [first_4, first_5]
  decide

theorem interchange_38 : interchangeLogit model ⟨true, false, false⟩ ⟨true, true, false⟩ = 679 := by
  unfold interchangeLogit
  rw [first_4, first_6]
  decide

theorem interchange_39 : interchangeLogit model ⟨true, false, false⟩ ⟨true, true, true⟩ = 711 := by
  unfold interchangeLogit
  rw [first_4, first_7]
  decide

theorem interchange_40 : interchangeLogit model ⟨true, false, true⟩ ⟨false, false, false⟩ = (-604) := by
  unfold interchangeLogit
  rw [first_5, first_0]
  decide

theorem interchange_41 : interchangeLogit model ⟨true, false, true⟩ ⟨false, false, true⟩ = (-576) := by
  unfold interchangeLogit
  rw [first_5, first_1]
  decide

theorem interchange_42 : interchangeLogit model ⟨true, false, true⟩ ⟨false, true, false⟩ = (-550) := by
  unfold interchangeLogit
  rw [first_5, first_2]
  decide

theorem interchange_43 : interchangeLogit model ⟨true, false, true⟩ ⟨false, true, true⟩ = (-576) := by
  unfold interchangeLogit
  rw [first_5, first_3]
  decide

theorem interchange_44 : interchangeLogit model ⟨true, false, true⟩ ⟨true, false, false⟩ = 693 := by
  unfold interchangeLogit
  rw [first_5, first_4]
  decide

theorem interchange_45 : interchangeLogit model ⟨true, false, true⟩ ⟨true, false, true⟩ = 693 := by
  unfold interchangeLogit
  rw [first_5]
  decide

theorem interchange_46 : interchangeLogit model ⟨true, false, true⟩ ⟨true, true, false⟩ = 687 := by
  unfold interchangeLogit
  rw [first_5, first_6]
  decide

theorem interchange_47 : interchangeLogit model ⟨true, false, true⟩ ⟨true, true, true⟩ = 693 := by
  unfold interchangeLogit
  rw [first_5, first_7]
  decide

theorem interchange_48 : interchangeLogit model ⟨true, true, false⟩ ⟨false, false, false⟩ = 455 := by
  unfold interchangeLogit
  rw [first_6, first_0]
  decide

theorem interchange_49 : interchangeLogit model ⟨true, true, false⟩ ⟨false, false, true⟩ = 486 := by
  unfold interchangeLogit
  rw [first_6, first_1]
  decide

theorem interchange_50 : interchangeLogit model ⟨true, true, false⟩ ⟨false, true, false⟩ = 523 := by
  unfold interchangeLogit
  rw [first_6, first_2]
  decide

theorem interchange_51 : interchangeLogit model ⟨true, true, false⟩ ⟨false, true, true⟩ = 490 := by
  unfold interchangeLogit
  rw [first_6, first_3]
  decide

theorem interchange_52 : interchangeLogit model ⟨true, true, false⟩ ⟨true, false, false⟩ = (-558) := by
  unfold interchangeLogit
  rw [first_6, first_4]
  decide

theorem interchange_53 : interchangeLogit model ⟨true, true, false⟩ ⟨true, false, true⟩ = (-558) := by
  unfold interchangeLogit
  rw [first_6, first_5]
  decide

theorem interchange_54 : interchangeLogit model ⟨true, true, false⟩ ⟨true, true, false⟩ = (-561) := by
  unfold interchangeLogit
  rw [first_6]
  decide

theorem interchange_55 : interchangeLogit model ⟨true, true, false⟩ ⟨true, true, true⟩ = (-558) := by
  unfold interchangeLogit
  rw [first_6, first_7]
  decide

theorem interchange_56 : interchangeLogit model ⟨true, true, true⟩ ⟨false, false, false⟩ = 525 := by
  unfold interchangeLogit
  rw [first_7, first_0]
  decide

theorem interchange_57 : interchangeLogit model ⟨true, true, true⟩ ⟨false, false, true⟩ = 557 := by
  unfold interchangeLogit
  rw [first_7, first_1]
  decide

theorem interchange_58 : interchangeLogit model ⟨true, true, true⟩ ⟨false, true, false⟩ = 595 := by
  unfold interchangeLogit
  rw [first_7, first_2]
  decide

theorem interchange_59 : interchangeLogit model ⟨true, true, true⟩ ⟨false, true, true⟩ = 564 := by
  unfold interchangeLogit
  rw [first_7, first_3]
  decide

theorem interchange_60 : interchangeLogit model ⟨true, true, true⟩ ⟨true, false, false⟩ = (-505) := by
  unfold interchangeLogit
  rw [first_7, first_4]
  decide

theorem interchange_61 : interchangeLogit model ⟨true, true, true⟩ ⟨true, false, true⟩ = (-505) := by
  unfold interchangeLogit
  rw [first_7, first_5]
  decide

theorem interchange_62 : interchangeLogit model ⟨true, true, true⟩ ⟨true, true, false⟩ = (-505) := by
  unfold interchangeLogit
  rw [first_7, first_6]
  decide

theorem interchange_63 : interchangeLogit model ⟨true, true, true⟩ ⟨true, true, true⟩ = (-505) := by
  unfold interchangeLogit
  rw [first_7]
  decide

theorem clean_logit_table : cleanLogits model = [(-560), (-580), 669, 567, 711, 693, (-561), (-505)] := by
  simp only [cleanLogits, domain, List.map_cons, List.map_nil, clean_0, clean_1, clean_2, clean_3, clean_4, clean_5, clean_6, clean_7]

theorem interchange_logit_table : interchangeLogits model = [(-560), (-575), (-581), (-594), 588, 588, 558, 588, (-546), (-580), (-625), (-591), 612, 612, 601, 612, 599, 630, 669, 648, (-518), (-518), (-502), (-518), 528, 561, 597, 567, (-589), (-589), (-582), (-589), (-646), (-621), (-598), (-604), 711, 711, 679, 711, (-604), (-576), (-550), (-576), 693, 693, 687, 693, 455, 486, 523, 490, (-558), (-558), (-561), (-558), 525, 557, 595, 564, (-505), (-505), (-505), (-505)] := by
  simp only [interchangeLogits, domain, List.flatMap_cons, List.flatMap_nil, List.map_cons, List.map_nil, interchange_0, interchange_1, interchange_2, interchange_3, interchange_4, interchange_5, interchange_6, interchange_7, interchange_8, interchange_9, interchange_10, interchange_11, interchange_12, interchange_13, interchange_14, interchange_15, interchange_16, interchange_17, interchange_18, interchange_19, interchange_20, interchange_21, interchange_22, interchange_23, interchange_24, interchange_25, interchange_26, interchange_27, interchange_28, interchange_29, interchange_30, interchange_31, interchange_32, interchange_33, interchange_34, interchange_35, interchange_36, interchange_37, interchange_38, interchange_39, interchange_40, interchange_41, interchange_42, interchange_43, interchange_44, interchange_45, interchange_46, interchange_47, interchange_48, interchange_49, interchange_50, interchange_51, interchange_52, interchange_53, interchange_54, interchange_55, interchange_56, interchange_57, interchange_58, interchange_59, interchange_60, interchange_61, interchange_62, interchange_63]
  rfl

theorem clean_wrong_exact : cleanWrong model = [] := by
  simp [cleanWrong, domain, predicts, target, clean_0, clean_1, clean_2, clean_3, clean_4, clean_5, clean_6, clean_7]

theorem interchange_wrong_exact : interchangeWrong model = [] := by
  simp [interchangeWrong, domain, predicts, interchangeTarget, interchange_0, interchange_1, interchange_2, interchange_3, interchange_4, interchange_5, interchange_6, interchange_7, interchange_8, interchange_9, interchange_10, interchange_11, interchange_12, interchange_13, interchange_14, interchange_15, interchange_16, interchange_17, interchange_18, interchange_19, interchange_20, interchange_21, interchange_22, interchange_23, interchange_24, interchange_25, interchange_26, interchange_27, interchange_28, interchange_29, interchange_30, interchange_31, interchange_32, interchange_33, interchange_34, interchange_35, interchange_36, interchange_37, interchange_38, interchange_39, interchange_40, interchange_41, interchange_42, interchange_43, interchange_44, interchange_45, interchange_46, interchange_47, interchange_48, interchange_49, interchange_50, interchange_51, interchange_52, interchange_53, interchange_54, interchange_55, interchange_56, interchange_57, interchange_58, interchange_59, interchange_60, interchange_61, interchange_62, interchange_63]

theorem clean_contract (x : Bits) : predicts (cleanLogit model x) = target x := by
  cases x with
  | mk a b n =>
    cases a <;> cases b <;> cases n <;>
      simp only [clean_0, clean_1, clean_2, clean_3, clean_4, clean_5, clean_6, clean_7] <;> decide

theorem interchange_contract (base donor : Bits) :
    predicts (interchangeLogit model base donor) = interchangeTarget base donor := by
  cases base with
  | mk a b n =>
    cases donor with
    | mk c d z =>
      cases a <;> cases b <;> cases n <;> cases c <;> cases d <;> cases z <;>
        simp only [interchange_0, interchange_1, interchange_2, interchange_3, interchange_4, interchange_5, interchange_6, interchange_7, interchange_8, interchange_9, interchange_10, interchange_11, interchange_12, interchange_13, interchange_14, interchange_15, interchange_16, interchange_17, interchange_18, interchange_19, interchange_20, interchange_21, interchange_22, interchange_23, interchange_24, interchange_25, interchange_26, interchange_27, interchange_28, interchange_29, interchange_30, interchange_31, interchange_32, interchange_33, interchange_34, interchange_35, interchange_36, interchange_37, interchange_38, interchange_39, interchange_40, interchange_41, interchange_42, interchange_43, interchange_44, interchange_45, interchange_46, interchange_47, interchange_48, interchange_49, interchange_50, interchange_51, interchange_52, interchange_53, interchange_54, interchange_55, interchange_56, interchange_57, interchange_58, interchange_59, interchange_60, interchange_61, interchange_62, interchange_63] <;> decide

#print axioms model_well_formed

#print axioms clean_logit_table

#print axioms interchange_logit_table

#print axioms clean_wrong_exact

#print axioms interchange_wrong_exact

#print axioms clean_contract

#print axioms interchange_contract

end LVMI01.Checked
