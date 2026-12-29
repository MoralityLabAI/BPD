/-!
# BPD Harder–Narasimhan Tensor Subobject Slopes, Arakelov `distAt` Metric, and `IsGate` Locality

Extrapolated from `constantterm/gln` (`GaussianModel.Foundations.Defs.TensorSubobjectAxioms`,
`GaussianModel.Foundations.Defs.FactorExchange`, `GaussianModel.Foundations.Slopes.Degree`,
`GaussianModel.Foundations.Slopes.RankDegreeLattice`, `GaussianModel.Foundations.Slopes.TensorSlopes`,
`GaussianModel.Foundations.Sheaves.Reduction.Length`, `GaussianModel.Foundations.ChargedBits.Defs`,
and `GaussianModel.Foundations.Assembly.GatesAndCharges`) into Behavioral Parameter Decomposition
(BPD), Bounded Autoencoder / Bidirectional Latent Compactification (BAE / BLC) bottleneck geometry,
bilinear attention (`W_Q^T W_K`) tensor composition, and local reversible circuit edits.

All proofs are self-contained (`Init`-only Lean 4.35.0), use exact integer / cross-multiplied
rational arithmetic (`RatSlope`), contain zero `sorry` / `admit` / custom `axiom` declarations,
and are verified via `#print axioms`.
-/

namespace BPD.HNSlopes

/-! ## Section 1: Exact Rational Slope Arithmetic (`RatSlope`) -/

/-- An exact rational slope `num / den` with strictly positive denominator `den > 0`.
Using exact integer cross-multiplication avoids any real-number or floating-point axioms. -/
structure RatSlope where
  num : Int
  den : Nat
  den_pos : 0 < den
  deriving DecidableEq, Repr

namespace RatSlope

def ofInt (z : Int) : RatSlope := ⟨z, 1, by decide⟩

def zero : RatSlope := ofInt 0

def add (a b : RatSlope) : RatSlope :=
  ⟨a.num * (b.den : Int) + b.num * (a.den : Int), a.den * b.den, Nat.mul_pos a.den_pos b.den_pos⟩

def neg (a : RatSlope) : RatSlope :=
  ⟨-a.num, a.den, a.den_pos⟩

def le (a b : RatSlope) : Prop :=
  a.num * (b.den : Int) ≤ b.num * (a.den : Int)

def eqv (a b : RatSlope) : Prop :=
  a.num * (b.den : Int) = b.num * (a.den : Int)

def maxSlope (a b : RatSlope) : RatSlope :=
  if a.num * (b.den : Int) ≤ b.num * (a.den : Int) then b else a

theorem den_int_pos (a : RatSlope) : (0 : Int) < (a.den : Int) := by
  have h := a.den_pos
  omega

theorem den_int_nonneg (a : RatSlope) : (0 : Int) ≤ (a.den : Int) :=
  Int.natCast_nonneg a.den

theorem le_refl (a : RatSlope) : a.le a := Int.le_refl _

theorem le_trans {a b c : RatSlope} (hab : a.le b) (hbc : b.le c) : a.le c := by
  unfold le at *
  have hb : (0 : Int) < (b.den : Int) := b.den_int_pos
  have hc : (0 : Int) ≤ (c.den : Int) := c.den_int_nonneg
  have ha : (0 : Int) ≤ (a.den : Int) := a.den_int_nonneg
  have h1 : a.num * (b.den : Int) * (c.den : Int) ≤ b.num * (a.den : Int) * (c.den : Int) :=
    Int.mul_le_mul_of_nonneg_right hab hc
  have h2 : b.num * (c.den : Int) * (a.den : Int) ≤ c.num * (b.den : Int) * (a.den : Int) :=
    Int.mul_le_mul_of_nonneg_right hbc ha
  have h3 : a.num * (c.den : Int) * (b.den : Int) ≤ c.num * (a.den : Int) * (b.den : Int) := by
    have e1 : a.num * (c.den : Int) * (b.den : Int) = a.num * (b.den : Int) * (c.den : Int) := by
      rw [Int.mul_assoc, Int.mul_comm (c.den : Int) (b.den : Int), ← Int.mul_assoc]
    have e2 : b.num * (a.den : Int) * (c.den : Int) = b.num * (c.den : Int) * (a.den : Int) := by
      rw [Int.mul_assoc, Int.mul_comm (a.den : Int) (c.den : Int), ← Int.mul_assoc]
    have e3 : c.num * (b.den : Int) * (a.den : Int) = c.num * (a.den : Int) * (b.den : Int) := by
      rw [Int.mul_assoc, Int.mul_comm (b.den : Int) (a.den : Int), ← Int.mul_assoc]
    rw [e1]
    exact Int.le_trans h1 (by rw [e2]; exact Int.le_trans h2 (by rw [e3]; exact Int.le_refl _))
  exact Int.le_of_mul_le_mul_right h3 hb

theorem add_comm_eqv (a b : RatSlope) : (a.add b).eqv (b.add a) := by
  unfold eqv add
  simp only [Int.natCast_mul]
  rw [Int.add_comm (a.num * (b.den : Int)) (b.num * (a.den : Int)),
      Int.mul_comm (a.den : Int) (b.den : Int)]

theorem add_le_add {a₁ a₂ b₁ b₂ : RatSlope} (ha : a₁.le a₂) (hb : b₁.le b₂) :
    (a₁.add b₁).le (a₂.add b₂) := by
  unfold le add at *
  simp only [Int.natCast_mul]
  have ha1 : (0 : Int) ≤ (a₁.den : Int) := a₁.den_int_nonneg
  have ha2 : (0 : Int) ≤ (a₂.den : Int) := a₂.den_int_nonneg
  have hb1 : (0 : Int) ≤ (b₁.den : Int) := b₁.den_int_nonneg
  have hb2 : (0 : Int) ≤ (b₂.den : Int) := b₂.den_int_nonneg
  have hbb : (0 : Int) ≤ (b₁.den : Int) * (b₂.den : Int) := Int.mul_nonneg hb1 hb2
  have haa : (0 : Int) ≤ (a₁.den : Int) * (a₂.den : Int) := Int.mul_nonneg ha1 ha2
  have t1 : (a₁.num * (a₂.den : Int)) * ((b₁.den : Int) * (b₂.den : Int)) ≤
            (a₂.num * (a₁.den : Int)) * ((b₁.den : Int) * (b₂.den : Int)) :=
    Int.mul_le_mul_of_nonneg_right ha hbb
  have t2 : (b₁.num * (b₂.den : Int)) * ((a₁.den : Int) * (a₂.den : Int)) ≤
            (b₂.num * (b₁.den : Int)) * ((a₁.den : Int) * (a₂.den : Int)) :=
    Int.mul_le_mul_of_nonneg_right hb haa
  have hsum := Int.add_le_add t1 t2
  have lhs_eq :
      (a₁.num * (b₁.den : Int) + b₁.num * (a₁.den : Int)) * ((a₂.den : Int) * (b₂.den : Int)) =
      (a₁.num * (a₂.den : Int)) * ((b₁.den : Int) * (b₂.den : Int)) +
      (b₁.num * (b₂.den : Int)) * ((a₁.den : Int) * (a₂.den : Int)) := by
    rw [Int.add_mul]
    congr 1 <;> ac_rfl
  have rhs_eq :
      (a₂.num * (b₂.den : Int) + b₂.num * (a₂.den : Int)) * ((a₁.den : Int) * (b₁.den : Int)) =
      (a₂.num * (a₁.den : Int)) * ((b₁.den : Int) * (b₂.den : Int)) +
      (b₂.num * (b₁.den : Int)) * ((a₁.den : Int) * (a₂.den : Int)) := by
    rw [Int.add_mul]
    congr 1 <;> ac_rfl
  rw [lhs_eq, rhs_eq]
  exact hsum

theorem le_maxSlope_left (a b : RatSlope) : a.le (a.maxSlope b) := by
  unfold maxSlope le
  split
  · assumption
  · exact Int.le_refl _

theorem le_maxSlope_right (a b : RatSlope) : b.le (a.maxSlope b) := by
  unfold maxSlope le
  split
  · exact Int.le_refl _
  · rename_i h
    exact Int.le_of_lt (Int.not_le.mp h)

theorem maxSlope_le {a b c : RatSlope} (ha : a.le c) (hb : b.le c) : (a.maxSlope b).le c := by
  unfold maxSlope
  split
  · exact hb
  · exact ha

/-- Cross-multiplied slope inequality: `Δdeg / Δrk ≤ a` (with `Δrk ≥ 0`), written without division. -/
def SlopeBound (Δdeg : Int) (Δrk : Int) (a : RatSlope) : Prop :=
  Δdeg * (a.den : Int) ≤ a.num * Δrk

theorem slopeBound_mono {Δdeg Δrk : Int} {a b : RatSlope}
    (hrk : 0 ≤ Δrk) (h : SlopeBound Δdeg Δrk a) (hab : a.le b) :
    SlopeBound Δdeg Δrk b := by
  unfold SlopeBound RatSlope.le at *
  have ha : (0 : Int) < (a.den : Int) := a.den_int_pos
  have hb : (0 : Int) ≤ (b.den : Int) := b.den_int_nonneg
  have h1 : Δdeg * (a.den : Int) * (b.den : Int) ≤ a.num * Δrk * (b.den : Int) :=
    Int.mul_le_mul_of_nonneg_right h hb
  have h2 : a.num * (b.den : Int) * Δrk ≤ b.num * (a.den : Int) * Δrk :=
    Int.mul_le_mul_of_nonneg_right hab hrk
  have e1 : Δdeg * (b.den : Int) * (a.den : Int) = Δdeg * (a.den : Int) * (b.den : Int) := by
    rw [Int.mul_assoc, Int.mul_comm (b.den : Int) (a.den : Int), ← Int.mul_assoc]
  have e2 : a.num * Δrk * (b.den : Int) = a.num * (b.den : Int) * Δrk := by
    rw [Int.mul_assoc, Int.mul_comm Δrk (b.den : Int), ← Int.mul_assoc]
  have e3 : b.num * (a.den : Int) * Δrk = b.num * Δrk * (a.den : Int) := by
    rw [Int.mul_assoc, Int.mul_comm (a.den : Int) Δrk, ← Int.mul_assoc]
  have h3 : Δdeg * (b.den : Int) * (a.den : Int) ≤ b.num * Δrk * (a.den : Int) := by
    rw [e1]
    exact Int.le_trans h1 (by rw [e2]; exact Int.le_trans h2 (by rw [e3]; exact Int.le_refl _))
  exact Int.le_of_mul_le_mul_right h3 ha

theorem slopeBound_add {d₁ d₂ r₁ r₂ : Int} {a : RatSlope}
    (h1 : SlopeBound d₁ r₁ a) (h2 : SlopeBound d₂ r₂ a) :
    SlopeBound (d₁ + d₂) (r₁ + r₂) a := by
  unfold SlopeBound at *
  rw [Int.add_mul, Int.mul_add]
  exact Int.add_le_add h1 h2

/-- Core algebraic identity powering tensor-product slope additivity:
if `d₁ / r₁ ≤ a` and `d₂ / r₂ ≤ b` with `r₁, r₂ ≥ 0`, then
`(r₂ * d₁ + r₁ * d₂) / (r₁ * r₂) ≤ a + b`. -/
theorem slopeBound_tens_leibniz {d₁ d₂ r₁ r₂ : Int} {a b : RatSlope}
    (hr1 : 0 ≤ r₁) (hr2 : 0 ≤ r₂)
    (h1 : SlopeBound d₁ r₁ a) (h2 : SlopeBound d₂ r₂ b) :
    SlopeBound (r₂ * d₁ + r₁ * d₂) (r₁ * r₂) (a.add b) := by
  unfold SlopeBound RatSlope.add at *
  simp only [Int.natCast_mul]
  have ha : (0 : Int) ≤ (a.den : Int) := a.den_int_nonneg
  have hb : (0 : Int) ≤ (b.den : Int) := b.den_int_nonneg
  have t1 : (d₁ * (a.den : Int)) * (r₂ * (b.den : Int)) ≤
            (a.num * r₁) * (r₂ * (b.den : Int)) :=
    Int.mul_le_mul_of_nonneg_right h1 (Int.mul_nonneg hr2 hb)
  have t2 : (d₂ * (b.den : Int)) * (r₁ * (a.den : Int)) ≤
            (b.num * r₂) * (r₁ * (a.den : Int)) :=
    Int.mul_le_mul_of_nonneg_right h2 (Int.mul_nonneg hr1 ha)
  have hsum := Int.add_le_add t1 t2
  have lhs_eq :
      (r₂ * d₁ + r₁ * d₂) * ((a.den : Int) * (b.den : Int)) =
      (d₁ * (a.den : Int)) * (r₂ * (b.den : Int)) +
      (d₂ * (b.den : Int)) * (r₁ * (a.den : Int)) := by
    rw [Int.add_mul]
    congr 1 <;> ac_rfl
  have rhs_eq :
      (a.num * (b.den : Int) + b.num * (a.den : Int)) * (r₁ * r₂) =
      (a.num * r₁) * (r₂ * (b.den : Int)) +
      (b.num * r₂) * (r₁ * (a.den : Int)) := by
    rw [Int.add_mul]
    congr 1 <;> ac_rfl
  rw [lhs_eq, rhs_eq]
  exact hsum

end RatSlope

/-! ## Section 2: Abstract Finite-Rank Arakelov Subobject Lattice & Exact Projections

Mirrors `TensorSubobjectAxioms.lean` (`Degrees`, `deg D X = vol D X - ht X`, `exact`, `SlopesLe`),
`Slopes/Degree.lean` (`deg_prod`, `deg_sup_add_inf`, `deg_le_vol`), and
`Slopes/RankDegreeLattice.lean` (`HarderNarasimhanLattice`, `Le.trans`, `Le.inf`). -/

/-- A finite-rank modular subobject lattice with bundle predicate `Bdl`, divisor volume `vol`,
non-negative description height `ht`, and supermodular degree `deg D X = vol D X - ht X`. -/
structure ArakelovLattice where
  Sub : Type
  Div : Type
  le : Sub → Sub → Prop
  bot : Sub
  top : Sub
  sup : Sub → Sub → Sub
  inf : Sub → Sub → Sub
  Bdl : Sub → Prop
  rk : Sub → Nat
  vol : Div → Sub → Int
  ht : Sub → Int
  -- Lattice axioms
  le_refl : ∀ X, le X X
  le_trans : ∀ {X Y Z}, le X Y → le Y Z → le X Z
  le_antisymm : ∀ {X Y}, le X Y → le Y X → X = Y
  bot_le : ∀ X, le bot X
  le_top : ∀ X, le X top
  le_sup_left : ∀ X Y, le X (sup X Y)
  le_sup_right : ∀ X Y, le Y (sup X Y)
  sup_le : ∀ {X Y Z}, le X Z → le Y Z → le (sup X Y) Z
  inf_le_left : ∀ X Y, le (inf X Y) X
  inf_le_right : ∀ X Y, le (inf X Y) Y
  le_inf : ∀ {X Y Z}, le Z X → le Z Y → le Z (inf X Y)
  -- Bundle class closure (`Class L` in `gln`)
  bdl_bot : Bdl bot
  bdl_top : Bdl top
  bdl_sup : ∀ {X Y}, Bdl X → Bdl Y → Bdl (sup X Y)
  bdl_inf : ∀ {X Y}, Bdl X → Bdl Y → Bdl (inf X Y)
  -- Rank axioms (`Ranked L` in `gln`)
  rk_bot : rk bot = 0
  rk_mono : ∀ {X Y}, le X Y → rk X ≤ rk Y
  rk_modular : ∀ X Y, rk (sup X Y) + rk (inf X Y) = rk X + rk Y
  -- Volume & description height axioms (`Degrees L` in `gln`)
  vol_bot : ∀ D, vol D bot = 0
  ht_bot : ht bot = 0
  ht_top : ht top = 0
  ht_nonneg : ∀ {X}, Bdl X → 0 ≤ ht X
  -- Supermodularity of degree (`deg_sup_add_inf` in `gln`, derived below from `exact` on direct sums)
  deg_supermodular : ∀ (D : Div) {X Y}, Bdl X → Bdl Y →
    (vol D X - ht X) + (vol D Y - ht Y) ≤ (vol D (sup X Y) - ht (sup X Y)) + (vol D (inf X Y) - ht (inf X Y))

namespace ArakelovLattice

/-- Arakelov degree `deg D X = vol D X - ht X` (`TensorSubobjectAxioms.lean` line 75). -/
def deg (L : ArakelovLattice) (D : L.Div) (X : L.Sub) : Int :=
  L.vol D X - L.ht X

/-- Exact cross-multiplied Harder–Narasimhan maximal slope bound (`TensorSubobjectAxioms.lean` line 77):
every bundle subobject `X` in `[Y', Y]` satisfies `(deg D X - deg D Y') / (rk X - rk Y') ≤ a`. -/
def SlopesLe (L : ArakelovLattice) (D : L.Div) (Y' Y : L.Sub) (a : RatSlope) : Prop :=
  ∀ X, L.Bdl X → L.le Y' X → L.le X Y →
    RatSlope.SlopeBound (L.deg D X - L.deg D Y') ((L.rk X : Int) - (L.rk Y' : Int)) a

theorem deg_bot (L : ArakelovLattice) (D : L.Div) : L.deg D L.bot = 0 := by
  simp [deg, L.vol_bot, L.ht_bot]

theorem deg_le_vol (L : ArakelovLattice) (D : L.Div) {X : L.Sub} (hX : L.Bdl X) :
    L.deg D X ≤ L.vol D X := by
  unfold deg
  have h := L.ht_nonneg hX
  omega

theorem deg_sup_add_inf (L : ArakelovLattice) (D : L.Div) {X Y : L.Sub}
    (hX : L.Bdl X) (hY : L.Bdl Y) :
    L.deg D X + L.deg D Y ≤ L.deg D (L.sup X Y) + L.deg D (L.inf X Y) :=
  L.deg_supermodular D hX hY

theorem slopesLe_refl (L : ArakelovLattice) (D : L.Div) (Y : L.Sub) (a : RatSlope) :
    L.SlopesLe D Y Y a := by
  intro X _ h1 h2
  have hEq : X = Y := L.le_antisymm h2 h1
  subst hEq
  unfold RatSlope.SlopeBound
  simp

theorem slopesLe_mono (L : ArakelovLattice) {D : L.Div} {Y' Y : L.Sub} {a b : RatSlope}
    (h : L.SlopesLe D Y' Y a) (hab : a.le b) :
    L.SlopesLe D Y' Y b := by
  intro X hX h1 h2
  have hrk : (0 : Int) ≤ (L.rk X : Int) - (L.rk Y' : Int) := by
    have := L.rk_mono h1
    omega
  exact RatSlope.slopeBound_mono hrk (h X hX h1 h2) hab

theorem slopesLe_sub (L : ArakelovLattice) {D : L.Div} {Y' Y₁ Y₂ : L.Sub} {a : RatSlope}
    (h : L.SlopesLe D Y' Y₂ a) (hle : L.le Y₁ Y₂) :
    L.SlopesLe D Y' Y₁ a :=
  fun X hX h1 h2 => h X hX h1 (L.le_trans h2 hle)

/-- Harder–Narasimhan transitivity (`RankDegreeLattice.lean` `Le.trans`):
if `SlopesLe D A B a` and `SlopesLe D B C a`, then `SlopesLe D A C a`. -/
theorem slopesLe_trans (L : ArakelovLattice) {D : L.Div} {A B C : L.Sub} {a : RatSlope}
    (hB : L.Bdl B) (hAB : L.le A B) (hBC : L.le B C)
    (sAB : L.SlopesLe D A B a) (sBC : L.SlopesLe D B C a) :
    L.SlopesLe D A C a := by
  intro X hX hAX hXC
  have hInfBdl : L.Bdl (L.inf X B) := L.bdl_inf hX hB
  have hSupBdl : L.Bdl (L.sup X B) := L.bdl_sup hX hB
  have h1 := sAB (L.inf X B) hInfBdl (L.le_inf hAX hAB) (L.inf_le_right X B)
  have h2 := sBC (L.sup X B) hSupBdl (L.le_sup_right X B) (L.sup_le hXC hBC)
  have hSum := RatSlope.slopeBound_add h1 h2
  have hMod : L.rk (L.sup X B) + L.rk (L.inf X B) = L.rk X + L.rk B := L.rk_modular X B
  have hSuper : L.deg D X + L.deg D B ≤ L.deg D (L.sup X B) + L.deg D (L.inf X B) :=
    L.deg_sup_add_inf D hX hB
  have hRkEq :
      ((L.rk (L.inf X B) : Int) - (L.rk A : Int)) + ((L.rk (L.sup X B) : Int) - (L.rk B : Int)) =
      (L.rk X : Int) - (L.rk A : Int) := by omega
  have hDegLe :
      L.deg D X - L.deg D A ≤
      (L.deg D (L.inf X B) - L.deg D A) + (L.deg D (L.sup X B) - L.deg D B) := by omega
  unfold RatSlope.SlopeBound at *
  rw [hRkEq] at hSum
  have hMul : (L.deg D X - L.deg D A) * (a.den : Int) ≤
      ((L.deg D (L.inf X B) - L.deg D A) + (L.deg D (L.sup X B) - L.deg D B)) * (a.den : Int) :=
    Int.mul_le_mul_of_nonneg_right hDegLe a.den_int_nonneg
  exact Int.le_trans hMul hSum

/-- Intersection restriction of HN slope bounds (`RankDegreeLattice.lean` `h0_inf_le` / `Le.inf`). -/
theorem slopesLe_inf_right (L : ArakelovLattice) {D : L.Div} {A B Z : L.Sub} {a : RatSlope}
    (hA : L.Bdl A) (hAB : L.le A B) (sAB : L.SlopesLe D A B a) :
    L.SlopesLe D (L.inf A Z) (L.inf B Z) a := by
  intro X hX hAZX hXBZ
  have hSupBdl : L.Bdl (L.sup X A) := L.bdl_sup hX hA
  have hXB : L.le X B := L.le_trans hXBZ (L.inf_le_left B Z)
  have hXZ : L.le X Z := L.le_trans hXBZ (L.inf_le_right B Z)
  have hInfEq : L.inf X A = L.inf A Z := by
    apply L.le_antisymm
    · exact L.le_inf (L.inf_le_right X A) (L.le_trans (L.inf_le_left X A) hXZ)
    · exact L.le_inf hAZX (L.inf_le_left A Z)
  have hBound := sAB (L.sup X A) hSupBdl (L.le_sup_right X A) (L.sup_le hXB hAB)
  have hMod : L.rk (L.sup X A) + L.rk (L.inf X A) = L.rk X + L.rk A := L.rk_modular X A
  have hSuper : L.deg D X + L.deg D A ≤ L.deg D (L.sup X A) + L.deg D (L.inf X A) :=
    L.deg_sup_add_inf D hX hA
  rw [hInfEq] at hMod hSuper
  have hRkEq : (L.rk (L.sup X A) : Int) - (L.rk A : Int) = (L.rk X : Int) - (L.rk (L.inf A Z) : Int) := by
    omega
  have hDegLe : L.deg D X - L.deg D (L.inf A Z) ≤ L.deg D (L.sup X A) - L.deg D A := by omega
  unfold RatSlope.SlopeBound at *
  rw [hRkEq] at hBound
  exact Int.le_trans (Int.mul_le_mul_of_nonneg_right hDegLe a.den_int_nonneg) hBound

/-- Simultaneous intersection stability (`RankDegreeLattice.lean` `Le.inf`):
if `SlopesLe D A B a` and `SlopesLe D C E a`, then `SlopesLe D (A ⊓ C) (B ⊓ E) a`. -/
theorem slopesLe_inf (L : ArakelovLattice) {D : L.Div} {A B C E : L.Sub} {a : RatSlope}
    (hA : L.Bdl A) (hB : L.Bdl B) (hC : L.Bdl C)
    (hAB : L.le A B) (hCE : L.le C E)
    (sAB : L.SlopesLe D A B a) (sCE : L.SlopesLe D C E a) :
    L.SlopesLe D (L.inf A C) (L.inf B E) a := by
  have h1 : L.SlopesLe D (L.inf A C) (L.inf B C) a := L.slopesLe_inf_right hA hAB sAB
  have hInfComm : ∀ U V : L.Sub, L.inf U V = L.inf V U := fun U V =>
    L.le_antisymm (L.le_inf (L.inf_le_right U V) (L.inf_le_left U V))
                  (L.le_inf (L.inf_le_right V U) (L.inf_le_left V U))
  have h2' : L.SlopesLe D (L.inf C B) (L.inf E B) a := L.slopesLe_inf_right hC hCE sCE
  have h2 : L.SlopesLe D (L.inf B C) (L.inf B E) a := by
    rw [hInfComm B C, hInfComm B E]
    exact h2'
  have hLe1 : L.le (L.inf A C) (L.inf B C) :=
    L.le_inf (L.le_trans (L.inf_le_left A C) hAB) (L.inf_le_right A C)
  have hLe2 : L.le (L.inf B C) (L.inf B E) :=
    L.le_inf (L.inf_le_left B C) (L.le_trans (L.inf_le_right B C) hCE)
  exact L.slopesLe_trans (L.bdl_inf hB hC) hLe1 hLe2 h1 h2

/-! ### Exact Linear Projections (BAE / BLC Bottleneck Compression Laws) -/

/-- An exact integral linear projection `f : L₁ → L₂` mirroring `Degrees.exact`
(`TensorSubobjectAxioms.lean` line 63–64) and `rk_exact` (`LinearAlgebra/Rank.lean`). -/
structure ExactProjection (L₁ L₂ : ArakelovLattice) (D : L₁.Div) (E : L₂.Div) where
  ker : L₁.Sub
  img : L₁.Sub → L₂.Sub
  bdl_ker : L₁.Bdl ker
  bdl_img : ∀ {X}, L₁.Bdl X → L₂.Bdl (img X)
  img_mono : ∀ {X Y}, L₁.le X Y → L₂.le (img X) (img Y)
  rk_exact : ∀ X, L₁.rk X = L₁.rk (L₁.inf X ker) + L₂.rk (img X)
  deg_exact : ∀ {X}, L₁.Bdl X → L₁.deg D X ≤ L₁.deg D (L₁.inf X ker) + L₂.deg E (img X)

/-- **BAE / BLC Bottleneck Degree-Loss Law**:
Under any exact linear readout / autoencoder bottleneck `f`, the total Arakelov degree lost
in passing from `X` to `f(X)` is bounded above by the degree of the dark fiber `X ∩ ker f`. -/
theorem projection_degree_loss_bound {L₁ L₂ : ArakelovLattice} {D : L₁.Div} {E : L₂.Div}
    (f : ExactProjection L₁ L₂ D E) {X : L₁.Sub} (hX : L₁.Bdl X) :
    L₁.deg D X - L₂.deg E (f.img X) ≤ L₁.deg D (L₁.inf X f.ker) := by
  have h := f.deg_exact hX
  omega

/-- Because description height `ht (X ∩ ker f) ≥ 0`, bottleneck degree loss is also
bounded by the dark-fiber divisor volume `vol D (X ∩ ker f)`. -/
theorem projection_loss_le_ker_vol {L₁ L₂ : ArakelovLattice} {D : L₁.Div} {E : L₂.Div}
    (f : ExactProjection L₁ L₂ D E) {X : L₁.Sub} (hX : L₁.Bdl X) :
    L₁.deg D X - L₂.deg E (f.img X) ≤ L₁.vol D (L₁.inf X f.ker) := by
  have h1 := projection_degree_loss_bound f hX
  have h2 := L₁.deg_le_vol D (L₁.bdl_inf hX f.bdl_ker)
  omega

/-- A faithful (injective-on-`X`) encoder never loses Arakelov degree (`Degree.lean` `deg_le_map`). -/
theorem projection_injective_deg_mono {L₁ L₂ : ArakelovLattice} {D : L₁.Div} {E : L₂.Div}
    (f : ExactProjection L₁ L₂ D E) {X : L₁.Sub} (hX : L₁.Bdl X)
    (hinj : L₁.inf X f.ker = L₁.bot) :
    L₁.deg D X ≤ L₂.deg E (f.img X) := by
  have h := f.deg_exact hX
  rw [hinj, L₁.deg_bot] at h
  omega

/-- **Quantitative BAE / BLC Bottleneck Retention Bound**:
If the dark fiber `X ∩ ker f` has maximal slope `≤ a`, then the bottleneck image `f(X)` retains
at least `deg(X) - a * rk(X ∩ ker f)` of Arakelov degree (in exact cross-multiplied form). -/
theorem projection_visible_retention_bound {L₁ L₂ : ArakelovLattice} {D : L₁.Div} {E : L₂.Div}
    (f : ExactProjection L₁ L₂ D E) {X : L₁.Sub} {a : RatSlope} (hX : L₁.Bdl X)
    (hKerSlope : L₁.SlopesLe D L₁.bot (L₁.inf X f.ker) a) :
    (L₁.deg D X - L₂.deg E (f.img X)) * (a.den : Int) ≤
      a.num * (L₁.rk (L₁.inf X f.ker) : Int) := by
  have hLoss := projection_degree_loss_bound f hX
  have hKer := hKerSlope (L₁.inf X f.ker) (L₁.bdl_inf hX f.bdl_ker)
    (L₁.bot_le _) (L₁.le_refl _)
  unfold RatSlope.SlopeBound at hKer
  rw [L₁.deg_bot, L₁.rk_bot] at hKer
  simp only [Int.sub_zero, Int.natCast_zero] at hKer
  have hMul := Int.mul_le_mul_of_nonneg_right hLoss a.den_int_nonneg
  exact Int.le_trans hMul hKer

/-- **Exact Projection Slope Stability**:
If the kernel `X ∩ ker f` has slope `≤ a` and the image `f(X)` has slope `≤ b`, then `X` itself
has slope `≤ max(a, b)` over `⊥`. -/
theorem projection_total_slope_le_max {L₁ L₂ : ArakelovLattice} {D : L₁.Div} {E : L₂.Div}
    (f : ExactProjection L₁ L₂ D E) {X : L₁.Sub} {a b : RatSlope}
    (hKer : L₁.SlopesLe D L₁.bot (L₁.inf X f.ker) a)
    (hImg : L₂.SlopesLe E L₂.bot (f.img X) b) :
    L₁.SlopesLe D L₁.bot X (a.maxSlope b) := by
  intro Z hZ _ hZX
  let c := a.maxSlope b
  have hZKerLe : L₁.le (L₁.inf Z f.ker) (L₁.inf X f.ker) :=
    L₁.le_inf (L₁.le_trans (L₁.inf_le_left Z f.ker) hZX) (L₁.inf_le_right Z f.ker)
  have hZImgLe : L₂.le (f.img Z) (f.img X) := f.img_mono hZX
  have s1 := hKer (L₁.inf Z f.ker) (L₁.bdl_inf hZ f.bdl_ker) (L₁.bot_le _) hZKerLe
  have s2 := hImg (f.img Z) (f.bdl_img hZ) (L₂.bot_le _) hZImgLe
  have s1c := RatSlope.slopeBound_mono (by rw [L₁.rk_bot]; omega) s1 (RatSlope.le_maxSlope_left a b)
  have s2c := RatSlope.slopeBound_mono (by rw [L₂.rk_bot]; omega) s2 (RatSlope.le_maxSlope_right a b)
  have sSum := RatSlope.slopeBound_add s1c s2c
  unfold RatSlope.SlopeBound at *
  rw [L₁.deg_bot, L₁.rk_bot, L₂.deg_bot, L₂.rk_bot] at *
  simp only [Int.sub_zero, Int.natCast_zero] at *
  have hDeg := f.deg_exact hZ
  have hRk := f.rk_exact Z
  have hRkInt : (L₁.rk (L₁.inf Z f.ker) : Int) + (L₂.rk (f.img Z) : Int) = (L₁.rk Z : Int) := by
    omega
  rw [hRkInt] at sSum
  exact Int.le_trans (Int.mul_le_mul_of_nonneg_right hDeg c.den_int_nonneg) sSum

/-! ### Direct-Sum / Product Additivity of Degree and Height (`deg_prod`, `ht_prod`) -/

/-- Direct-sum / Cartesian product coupling of two Arakelov subobject lattices (`X × Y`).
Mirrors `Degrees.ht_prod`, `Degrees.vol_prod`, and `Degree.lean`'s `deg_prod`. -/
structure DirectProduct (L₁ L₂ L₁₂ : ArakelovLattice) (D : L₁.Div) (E : L₂.Div) (DE : L₁₂.Div) where
  prod : L₁.Sub → L₂.Sub → L₁₂.Sub
  bdl_prod : ∀ {X Y}, L₁.Bdl X → L₂.Bdl Y → L₁₂.Bdl (prod X Y)
  rk_prod : ∀ X Y, L₁₂.rk (prod X Y) = L₁.rk X + L₂.rk Y
  vol_prod : ∀ X Y, L₁₂.vol DE (prod X Y) = L₁.vol D X + L₂.vol E Y
  ht_prod : ∀ {X Y}, L₁.Bdl X → L₂.Bdl Y → L₁₂.ht (prod X Y) = L₁.ht X + L₂.ht Y

theorem DirectProduct.deg_prod {L₁ L₂ L₁₂ : ArakelovLattice} {D : L₁.Div} {E : L₂.Div} {DE : L₁₂.Div}
    (P : DirectProduct L₁ L₂ L₁₂ D E DE) {X : L₁.Sub} {Y : L₂.Sub}
    (hX : L₁.Bdl X) (hY : L₂.Bdl Y) :
    L₁₂.deg DE (P.prod X Y) = L₁.deg D X + L₂.deg E Y := by
  unfold ArakelovLattice.deg
  rw [P.vol_prod X Y, P.ht_prod hX hY]
  omega

/-- Derivation of Arakelov supermodularity (`deg(X) + deg(Y) ≤ deg(X ⊔ Y) + deg(X ⊓ Y)`)
directly from `deg_prod` and `ExactProjection.deg_exact` applied to the difference/sum map
`X × Y → X ⊔ Y` whose kernel has degree `deg(X ⊓ Y)` (mirrors `Slopes/Degree.lean` line 95). -/
theorem deg_supermodular_of_exact_diff {L L₂ : ArakelovLattice} {D : L.Div} {DD : L₂.Div}
    (P : DirectProduct L L L₂ D D DD)
    (diffProj : ExactProjection L₂ L DD D)
    {X Y : L.Sub} (hX : L.Bdl X) (hY : L.Bdl Y)
    (hKerEq : L₂.deg DD (L₂.inf (P.prod X Y) diffProj.ker) = L.deg D (L.inf X Y))
    (hImgEq : diffProj.img (P.prod X Y) = L.sup X Y) :
    L.deg D X + L.deg D Y ≤ L.deg D (L.sup X Y) + L.deg D (L.inf X Y) := by
  have hEx := diffProj.deg_exact (P.bdl_prod hX hY)
  rw [P.deg_prod hX hY, hKerEq, hImgEq] at hEx
  omega

/-- Direct-sum slope stability: if `X` has slope `≤ a` and `Y` has slope `≤ b`,
then `X × Y` has slope `≤ max(a, b)`. -/
theorem DirectProduct.slope_prod_le_max {L₁ L₂ L₁₂ : ArakelovLattice}
    {D : L₁.Div} {E : L₂.Div} {DE : L₁₂.Div}
    (P : DirectProduct L₁ L₂ L₁₂ D E DE) {X : L₁.Sub} {Y : L₂.Sub} {a b : RatSlope}
    (hX : L₁.Bdl X) (hY : L₂.Bdl Y)
    (sX : RatSlope.SlopeBound (L₁.deg D X) (L₁.rk X : Int) a)
    (sY : RatSlope.SlopeBound (L₂.deg E Y) (L₂.rk Y : Int) b) :
    RatSlope.SlopeBound (L₁₂.deg DE (P.prod X Y)) (L₁₂.rk (P.prod X Y) : Int) (a.maxSlope b) := by
  have sXc := RatSlope.slopeBound_mono (Int.natCast_nonneg _) sX (RatSlope.le_maxSlope_left a b)
  have sYc := RatSlope.slopeBound_mono (Int.natCast_nonneg _) sY (RatSlope.le_maxSlope_right a b)
  have hSum := RatSlope.slopeBound_add sXc sYc
  rw [P.deg_prod hX hY, P.rk_prod X Y]
  simpa [Int.natCast_add] using hSum

/-! ### Harder–Narasimhan Filtration Telescoping & Maximal-Slope Stability -/

/-- A finite filtration `X₀ ≤ X₁ ≤ ... ≤ Xₙ` in `L` with step slope bounds `≤ μ`.
Telescoping via `slopesLe_trans` proves `SlopesLe D X₀ Xₙ μ`. -/
theorem slopesLe_chain (L : ArakelovLattice) (D : L.Div) (μ : RatSlope) :
    ∀ (chain : List L.Sub) (X₀ : L.Sub),
      L.Bdl X₀ →
      (∀ Y ∈ chain, L.Bdl Y) →
      (∀ (i : Nat) (h : i < chain.length),
        let prev := if i = 0 then X₀ else chain[i - 1]'(by omega)
        let curr := chain[i]'h
        L.le prev curr ∧ L.SlopesLe D prev curr μ) →
      match chain.getLast? with
      | none => L.SlopesLe D X₀ X₀ μ
      | some Xn => L.le X₀ Xn ∧ L.SlopesLe D X₀ Xn μ
  | [], X₀, _, _, _ => L.slopesLe_refl D X₀ μ
  | [X₁], X₀, _, _, hSteps => by
    have h0 := hSteps 0 (by simp)
    simpa using h0
  | X₁ :: X₂ :: rest, X₀, hBdl0, hBdlAll, hSteps => by
    have hBdl1 : L.Bdl X₁ := hBdlAll X₁ (by simp)
    have hStep0 : L.le X₀ X₁ ∧ L.SlopesLe D X₀ X₁ μ := by
      have h0 := hSteps 0 (by simp)
      dsimp at h0
      exact h0
    have hTailBdl : ∀ Y ∈ (X₂ :: rest), L.Bdl Y := fun Y hY => hBdlAll Y (by simp [hY])
    have hTailSteps : ∀ (i : Nat) (h : i < (X₂ :: rest).length),
        let prev := if i = 0 then X₁ else (X₂ :: rest)[i - 1]'(by omega)
        let curr := (X₂ :: rest)[i]'h
        L.le prev curr ∧ L.SlopesLe D prev curr μ := by
      intro i hi
      have hi' : i + 1 < (X₁ :: X₂ :: rest).length := by simp at hi ⊢; omega
      have hs := hSteps (i + 1) hi'
      cases i with
      | zero =>
        dsimp at hs ⊢
        exact hs
      | succ k =>
        dsimp at hs ⊢
        exact hs
    have ih := slopesLe_chain L D μ (X₂ :: rest) X₁ hBdl1 hTailBdl hTailSteps
    cases hLast : (X₂ :: rest).getLast? with
    | none => simp at hLast
    | some Xn =>
      rw [hLast] at ih
      have hLastCons : (X₁ :: X₂ :: rest).getLast? = some Xn := by
        simpa [List.getLast?_cons_cons] using hLast
      rw [hLastCons]
      exact ⟨L.le_trans hStep0.1 ih.1, L.slopesLe_trans hBdl1 hStep0.1 ih.1 hStep0.2 ih.2⟩

end ArakelovLattice

/-! ## Section 3: Tensor-Product Degree Leibniz Law & Harder–Narasimhan Tensor Slope Stability

Mirrors `TensorSubobjectAxioms.lean` (`On`, `Tensor`, `deg_tens`, `slopes_tens`) and
`Slopes/TensorSlopes.lean` (`Product`, `Product.numbers`, `Adds.le`).
Includes BOTH:
1. The abstract disjoint-site tensor product calculus (`DisjointTensorSystem`), proving `deg_tens`,
   `rk_tens_quot`, `deg_tens_quot`, and `slopes_tens_add_box`.
2. A completely constructive, non-circular finite BPD component tensor space (`ComponentSpace`)
   proving `component_slopes_tens_add` for **every** arbitrary subset `Z` of bilinear pairs
   `(i, j)` (not merely separable rectangles!), plus an explicit counterexample theorem
   `non_disjoint_slope_violation` showing that site overlap / constructive interference can strictly
   break slope additivity. -/

/-- Disjoint-site tensor product of two Arakelov subobject lattices (`On S X`, `On Sᶜ Y`). -/
structure DisjointTensorSystem (L₁ L₂ L₁₂ : ArakelovLattice) (D : L₁.Div) (E : L₂.Div) (F : L₁₂.Div) where
  Site : Type
  On₁ : (Site → Prop) → L₁.Sub → Prop
  On₂ : (Site → Prop) → L₂.Sub → Prop
  tens : L₁.Sub → L₂.Sub → L₁₂.Sub
  bdl_tens : ∀ {S X Y}, On₁ S X → On₂ (fun s => ¬ S s) Y → L₁.Bdl X → L₂.Bdl Y → L₁₂.Bdl (tens X Y)
  rk_tens : ∀ {S X Y}, On₁ S X → On₂ (fun s => ¬ S s) Y → L₁₂.rk (tens X Y) = L₁.rk X * L₂.rk Y
  vol_tens : ∀ {S X Y}, On₁ S X → On₂ (fun s => ¬ S s) Y →
    L₁₂.vol F (tens X Y) = (L₂.rk Y : Int) * L₁.vol D X + (L₁.rk X : Int) * L₂.vol E Y
  ht_tens : ∀ {S X Y}, On₁ S X → On₂ (fun s => ¬ S s) Y → L₁.Bdl X → L₂.Bdl Y →
    L₁₂.ht (tens X Y) = (L₂.rk Y : Int) * L₁.ht X + (L₁.rk X : Int) * L₂.ht Y
  tens_inf : ∀ X₁ X₂ Y₁ Y₂,
    L₁₂.inf (tens X₁ Y₁) (tens X₂ Y₂) = tens (L₁.inf X₁ X₂) (L₂.inf Y₁ Y₂)
  deg_tens_join : ∀ {S X' X Y' Y},
    On₁ S X' → On₁ S X → On₂ (fun s => ¬ S s) Y' → On₂ (fun s => ¬ S s) Y →
    L₁.Bdl X' → L₁.Bdl X → L₂.Bdl Y' → L₂.Bdl Y →
    L₁.le X' X → L₂.le Y' Y →
    L₁₂.deg F (L₁₂.sup (tens X' Y) (tens X Y')) =
      L₁₂.deg F (tens X' Y) + L₁₂.deg F (tens X Y') - L₁₂.deg F (tens X' Y')

namespace DisjointTensorSystem

/-- **Tensor-Product Degree Leibniz Law** (`TensorSubobjectAxioms.lean` line 99–100):
derived directly from `vol_tens` and `ht_tens`. -/
theorem deg_tens {L₁ L₂ L₁₂ : ArakelovLattice} {D : L₁.Div} {E : L₂.Div} {F : L₁₂.Div}
    (T : DisjointTensorSystem L₁ L₂ L₁₂ D E F)
    {S : T.Site → Prop} {X : L₁.Sub} {Y : L₂.Sub}
    (oX : T.On₁ S X) (oY : T.On₂ (fun s => ¬ S s) Y)
    (hX : L₁.Bdl X) (hY : L₂.Bdl Y) :
    L₁₂.deg F (T.tens X Y) = (L₂.rk Y : Int) * L₁.deg D X + (L₁.rk X : Int) * L₂.deg E Y := by
  unfold ArakelovLattice.deg
  rw [T.vol_tens oX oY, T.ht_tens oX oY hX hY, Int.mul_sub, Int.mul_sub]
  omega

/-- Exact rank of the tensor quotient `(X ⊗ Y) / (X' ⊗ Y ⊔ X ⊗ Y')`
(`Slopes/TensorSlopes.lean` `Product.numbers.1`). -/
theorem rk_tens_quot {L₁ L₂ L₁₂ : ArakelovLattice} {D : L₁.Div} {E : L₂.Div} {F : L₁₂.Div}
    (T : DisjointTensorSystem L₁ L₂ L₁₂ D E F)
    {S : T.Site → Prop} {X' X : L₁.Sub} {Y' Y : L₂.Sub}
    (oX' : T.On₁ S X') (oX : T.On₁ S X)
    (oY' : T.On₂ (fun s => ¬ S s) Y') (oY : T.On₂ (fun s => ¬ S s) Y)
    (hX : L₁.le X' X) (hY : L₂.le Y' Y) :
    (L₁₂.rk (T.tens X Y) : Int) - (L₁₂.rk (L₁₂.sup (T.tens X' Y) (T.tens X Y')) : Int) =
      ((L₁.rk X : Int) - (L₁.rk X' : Int)) * ((L₂.rk Y : Int) - (L₂.rk Y' : Int)) := by
  have hMod := L₁₂.rk_modular (T.tens X' Y) (T.tens X Y')
  have hInf : L₁₂.inf (T.tens X' Y) (T.tens X Y') = T.tens X' Y' := by
    rw [T.tens_inf]
    have eX : L₁.inf X' X = X' := L₁.le_antisymm (L₁.inf_le_left X' X) (L₁.le_inf (L₁.le_refl X') hX)
    have eY : L₂.inf Y Y' = Y' := L₂.le_antisymm (L₂.inf_le_right Y Y') (L₂.le_inf hY (L₂.le_refl Y'))
    rw [eX, eY]
  rw [hInf] at hMod
  rw [T.rk_tens oX oY, T.rk_tens oX' oY, T.rk_tens oX oY', T.rk_tens oX' oY'] at *
  have hModI : (L₁₂.rk (L₁₂.sup (T.tens X' Y) (T.tens X Y')) : Int) =
      (L₁.rk X' : Int) * (L₂.rk Y : Int) + (L₁.rk X : Int) * (L₂.rk Y' : Int) -
      (L₁.rk X' : Int) * (L₂.rk Y' : Int) := by
    have : (L₁₂.rk (L₁₂.sup (T.tens X' Y) (T.tens X Y')) : Int) +
           ((L₁.rk X' * L₂.rk Y' : Nat) : Int) =
           ((L₁.rk X' * L₂.rk Y : Nat) : Int) + ((L₁.rk X * L₂.rk Y' : Nat) : Int) := by
      exact_mod_cast hMod
    simp only [Int.natCast_mul] at this
    omega
  rw [hModI]
  simp only [Int.natCast_mul]
  rw [Int.sub_mul, Int.mul_sub, Int.mul_sub]
  omega

/-- Exact degree of the tensor quotient `(X ⊗ Y) / (X' ⊗ Y ⊔ X ⊗ Y')`
(`Slopes/TensorSlopes.lean` `Product.numbers.2`). -/
theorem deg_tens_quot {L₁ L₂ L₁₂ : ArakelovLattice} {D : L₁.Div} {E : L₂.Div} {F : L₁₂.Div}
    (T : DisjointTensorSystem L₁ L₂ L₁₂ D E F)
    {S : T.Site → Prop} {X' X : L₁.Sub} {Y' Y : L₂.Sub}
    (oX' : T.On₁ S X') (oX : T.On₁ S X)
    (oY' : T.On₂ (fun s => ¬ S s) Y') (oY : T.On₂ (fun s => ¬ S s) Y)
    (hX' : L₁.Bdl X') (hX : L₁.Bdl X) (hY' : L₂.Bdl Y') (hY : L₂.Bdl Y)
    (lX : L₁.le X' X) (lY : L₂.le Y' Y) :
    L₁₂.deg F (T.tens X Y) - L₁₂.deg F (L₁₂.sup (T.tens X' Y) (T.tens X Y')) =
      ((L₂.rk Y : Int) - (L₂.rk Y' : Int)) * (L₁.deg D X - L₁.deg D X') +
      ((L₁.rk X : Int) - (L₁.rk X' : Int)) * (L₂.deg E Y - L₂.deg E Y') := by
  rw [T.deg_tens_join oX' oX oY' oY hX' hX hY' hY lX lY,
      T.deg_tens oX oY hX hY, T.deg_tens oX' oY hX' hY,
      T.deg_tens oX oY' hX hY', T.deg_tens oX' oY' hX' hY']
  rw [Int.sub_mul, Int.sub_mul, Int.mul_sub, Int.mul_sub, Int.mul_sub, Int.mul_sub]
  omega

/-- **Harder–Narasimhan Tensor Slope Additivity for Disjoint-Site Tensor Boxes**:
If `SlopesLe D X' X a` and `SlopesLe E Y' Y b`, then for EVERY intermediate tensor subobject
`X₁ ⊗ Y₁` (`X' ≤ X₁ ≤ X`, `Y' ≤ Y₁ ≤ Y`) on disjoint sites, the tensor quotient slope is `≤ a + b`. -/
theorem slopes_tens_add_box {L₁ L₂ L₁₂ : ArakelovLattice} {D : L₁.Div} {E : L₂.Div} {F : L₁₂.Div}
    (T : DisjointTensorSystem L₁ L₂ L₁₂ D E F)
    {S : T.Site → Prop} {X' X₁ X : L₁.Sub} {Y' Y₁ Y : L₂.Sub} {a b : RatSlope}
    (oX' : T.On₁ S X') (oX₁ : T.On₁ S X₁)
    (oY' : T.On₂ (fun s => ¬ S s) Y') (oY₁ : T.On₂ (fun s => ¬ S s) Y₁)
    (hX' : L₁.Bdl X') (hX₁ : L₁.Bdl X₁) (hY' : L₂.Bdl Y') (hY₁ : L₂.Bdl Y₁)
    (lX1 : L₁.le X' X₁) (lX2 : L₁.le X₁ X)
    (lY1 : L₂.le Y' Y₁) (lY2 : L₂.le Y₁ Y)
    (sX : L₁.SlopesLe D X' X a) (sY : L₂.SlopesLe E Y' Y b) :
    RatSlope.SlopeBound
      (L₁₂.deg F (T.tens X₁ Y₁) - L₁₂.deg F (L₁₂.sup (T.tens X' Y₁) (T.tens X₁ Y')))
      ((L₁₂.rk (T.tens X₁ Y₁) : Int) - (L₁₂.rk (L₁₂.sup (T.tens X' Y₁) (T.tens X₁ Y')) : Int))
      (a.add b) := by
  rw [T.deg_tens_quot oX' oX₁ oY' oY₁ hX' hX₁ hY' hY₁ lX1 lY1,
      T.rk_tens_quot oX' oX₁ oY' oY₁ lX1 lY1]
  have hr1 : (0 : Int) ≤ (L₁.rk X₁ : Int) - (L₁.rk X' : Int) := by
    have := L₁.rk_mono lX1; omega
  have hr2 : (0 : Int) ≤ (L₂.rk Y₁ : Int) - (L₂.rk Y' : Int) := by
    have := L₂.rk_mono lY1; omega
  exact RatSlope.slopeBound_tens_leibniz hr1 hr2 (sX X₁ hX₁ lX1 lX2) (sY Y₁ hY₁ lY1 lY2)

end DisjointTensorSystem

/-! ### Constructive BPD Factor-Space Tensor Slope Theorem (ALL Subsets, Zero Circularity)

In a Behavioral Parameter Decomposition (BPD) of orthogonal / disjoint-site bilinear factors
`W_Q = ∑_i A_i` and `W_K = ∑_j B_j`, every component `i` carries rank `rk > 0`, divisor volume
`vol`, and description height `ht ≥ 0`. Here we prove **without any tensor-stability axiom**
that if every subobject of `X` has slope `≤ a` and every subobject of `Y` has slope `≤ b`,
then **EVERY arbitrary subset `Z` of tensor pairs `(i, j)`** (including non-separable / entangled
subsets of bilinear attention heads!) satisfies the additive slope bound `≤ a + b`. -/

/-- A single BPD parameter component with positive rank, divisor volume, and non-negative height. -/
structure BPDComponent where
  rk : Nat
  rk_pos : 0 < rk
  vol : Int
  ht : Int
  ht_nonneg : 0 ≤ ht

namespace BPDComponent

def deg (c : BPDComponent) : Int := c.vol - c.ht

/-- Disjoint-site tensor product of two BPD components (`A_i ⊗ B_j`) obeying the Leibniz law
for both volume and height. -/
def tens (c₁ c₂ : BPDComponent) : BPDComponent where
  rk := c₁.rk * c₂.rk
  rk_pos := Nat.mul_pos c₁.rk_pos c₂.rk_pos
  vol := (c₂.rk : Int) * c₁.vol + (c₁.rk : Int) * c₂.vol
  ht := (c₂.rk : Int) * c₁.ht + (c₁.rk : Int) * c₂.ht
  ht_nonneg := Int.add_nonneg
    (Int.mul_nonneg (Int.natCast_nonneg _) c₁.ht_nonneg)
    (Int.mul_nonneg (Int.natCast_nonneg _) c₂.ht_nonneg)

theorem tens_deg (c₁ c₂ : BPDComponent) :
    (c₁.tens c₂).deg = (c₂.rk : Int) * c₁.deg + (c₁.rk : Int) * c₂.deg := by
  unfold deg tens
  simp only
  rw [Int.mul_sub, Int.mul_sub]
  omega

def totalRk : List BPDComponent → Nat
  | [] => 0
  | c :: cs => c.rk + totalRk cs

def totalDeg : List BPDComponent → Int
  | [] => 0
  | c :: cs => c.deg + totalDeg cs

/-- Every sub-list (subobject) of a BPD component family has slope `≤ a`. -/
def FamilySlopesLe (xs : List BPDComponent) (a : RatSlope) : Prop :=
  ∀ c ∈ xs, RatSlope.SlopeBound c.deg (c.rk : Int) a

/-- If every component in `xs` has slope `≤ a`, then ANY subset `sub` (`∀ c ∈ sub, c ∈ xs`)
has total slope `≤ a`. -/
theorem totalSlope_le_of_family {xs : List BPDComponent} {a : RatSlope}
    (hFam : FamilySlopesLe xs a) :
    ∀ sub : List BPDComponent, (∀ c ∈ sub, c ∈ xs) →
      RatSlope.SlopeBound (totalDeg sub) (totalRk sub : Int) a
  | [], _ => by unfold totalDeg totalRk RatSlope.SlopeBound; simp
  | c :: cs, hSub => by
    have hc : RatSlope.SlopeBound c.deg (c.rk : Int) a := hFam c (hSub c (by simp))
    have hcs : RatSlope.SlopeBound (totalDeg cs) (totalRk cs : Int) a :=
      totalSlope_le_of_family hFam cs (fun x hx => hSub x (by simp [hx]))
    unfold totalDeg totalRk
    simpa [Int.natCast_add] using RatSlope.slopeBound_add hc hcs

/-- **Constructive Harder–Narasimhan Tensor Slope Stability for ALL Subsets of `X ⊗ Y`**:
Given BPD factor families `xs` (slope `≤ a`) and `ys` (slope `≤ b`), EVERY arbitrary list `Z`
of bilinear tensor pairs `(x, y) ∈ xs × ys` (separable or non-separable!) has total slope `≤ a + b`. -/
theorem component_slopes_tens_add {xs ys : List BPDComponent} {a b : RatSlope}
    (hX : FamilySlopesLe xs a) (hY : FamilySlopesLe ys b) :
    ∀ Z : List (BPDComponent × BPDComponent),
      (∀ p ∈ Z, p.1 ∈ xs ∧ p.2 ∈ ys) →
      RatSlope.SlopeBound
        (totalDeg (Z.map fun p => p.1.tens p.2))
        (totalRk (Z.map fun p => p.1.tens p.2) : Int)
        (a.add b)
  | [], _ => by unfold totalDeg totalRk RatSlope.SlopeBound; simp
  | (c₁, c₂) :: rest, hZ => by
    have hMem := hZ (c₁, c₂) (by simp)
    have h1 := hX c₁ hMem.1
    have h2 := hY c₂ hMem.2
    have hPair : RatSlope.SlopeBound (c₁.tens c₂).deg ((c₁.tens c₂).rk : Int) (a.add b) := by
      rw [tens_deg]
      have : ((c₁.tens c₂).rk : Int) = (c₁.rk : Int) * (c₂.rk : Int) := by
        simp [tens, Int.natCast_mul]
      rw [this]
      exact RatSlope.slopeBound_tens_leibniz (Int.natCast_nonneg _) (Int.natCast_nonneg _) h1 h2
    have hRest := component_slopes_tens_add hX hY rest (fun p hp => hZ p (by simp [hp]))
    simp only [List.map_cons, totalDeg, totalRk]
    simpa [Int.natCast_add] using RatSlope.slopeBound_add hPair hRest

/-- **Necessity of Site-Disjointness (Explicit Interference Witness)**:
When two rank-1 components with slopes `1` and `1` interact constructively on a shared site
with synergy bonus `+1` (yielding combined degree `3` at rank `1`), their slope strictly
exceeds the disjoint-site additive bound `1 + 1 = 2`. -/
theorem non_disjoint_slope_violation :
    let a := RatSlope.ofInt 1
    let b := RatSlope.ofInt 1
    ¬ RatSlope.SlopeBound 3 1 (a.add b) := by
  dsimp [RatSlope.SlopeBound, RatSlope.add, RatSlope.ofInt]
  omega

end BPDComponent

/-! ## Section 4: Divisor-Weighted Subspace Distance `distAt` & Gauge Invariance

Mirrors `TensorSubobjectAxioms.lean` (`lenAt`, `distAt`, `Invariant`) and
`Sheaves/Reduction/Length.lean` (`mul_distAt`, `lenDist_comm`, `distAt_liouville`, `distAt_perm`). -/

/-- Pure rank pseudometric `rkDist X Y = 2 * rk(X ⊔ Y) - rk X - rk Y` on an `ArakelovLattice`. -/
def rkDist (L : ArakelovLattice) (X Y : L.Sub) : Int :=
  2 * (L.rk (L.sup X Y) : Int) - (L.rk X : Int) - (L.rk Y : Int)

theorem rkDist_nonneg (L : ArakelovLattice) (X Y : L.Sub) : 0 ≤ rkDist L X Y := by
  unfold rkDist
  have h1 := L.rk_mono (L.le_sup_left X Y)
  have h2 := L.rk_mono (L.le_sup_right X Y)
  omega

theorem rkDist_comm (L : ArakelovLattice) (X Y : L.Sub) : rkDist L X Y = rkDist L Y X := by
  unfold rkDist
  have hSup : L.sup X Y = L.sup Y X :=
    L.le_antisymm (L.sup_le (L.le_sup_right Y X) (L.le_sup_left Y X))
                  (L.sup_le (L.le_sup_right X Y) (L.le_sup_left X Y))
  rw [hSup]
  omega

theorem rkDist_self (L : ArakelovLattice) (X : L.Sub) : rkDist L X X = 0 := by
  unfold rkDist
  have hSup : L.sup X X = X := L.le_antisymm (L.sup_le (L.le_refl X) (L.le_refl X)) (L.le_sup_left X X)
  rw [hSup]
  omega

theorem rkDist_triangle (L : ArakelovLattice) (X Y Z : L.Sub) :
    rkDist L X Z ≤ rkDist L X Y + rkDist L Y Z := by
  unfold rkDist
  have hSupLe : L.le (L.sup X Z) (L.sup (L.sup X Y) (L.sup Y Z)) :=
    L.sup_le (L.le_trans (L.le_sup_left X Y) (L.le_sup_left _ _))
             (L.le_trans (L.le_sup_right Y Z) (L.le_sup_right _ _))
  have hInfGe : L.le Y (L.inf (L.sup X Y) (L.sup Y Z)) :=
    L.le_inf (L.le_sup_right X Y) (L.le_sup_left Y Z)
  have h1 := L.rk_mono hSupLe
  have h2 := L.rk_mono hInfGe
  have hMod := L.rk_modular (L.sup X Y) (L.sup Y Z)
  omega

/-- Arakelov divisor-weighted length & distance system (`lenAt`, `distAt`, `Invariant` in `gln`). -/
structure DistAtSystem (L : ArakelovLattice) where
  Gauge : Type
  act : Gauge → L.Sub → L.Sub
  ddeg : L.Div → Nat
  lenAt : L.Div → L.Sub → L.Sub → Int
  -- Symmetry of `lenAt V (.fst + .snd) (X.prod Y)` (`Length.lean`)
  lenAt_comm : ∀ V X Y, lenAt V X Y = lenAt V Y X
  -- Upper bound `lenAt ≤ ddeg V * rk(X ⊔ Y)` (`Length.lean` line 108)
  lenAt_le : ∀ V X Y, lenAt V X Y ≤ (ddeg V : Int) * (L.rk (L.sup X Y) : Int)
  -- Liouville height gap (`Length.lean` line 170 `distAt_liouville`)
  lenAt_liouville : ∀ V {X Y}, L.Bdl X → L.Bdl Y →
    (ddeg V : Int) * (L.rk (L.sup X Y) : Int) - lenAt V X Y ≤ L.ht X + L.ht Y
  -- Gauge / site-permutation invariance (`TensorSubobjectAxioms.lean` `Invariant`, `Length.lean` line 184–186)
  rk_act : ∀ g X, L.rk (act g X) = L.rk X
  lenAt_act : ∀ g V X Y, lenAt V (act g X) (act g Y) = lenAt V X Y

namespace DistAtSystem

/-- Numerator `lenDist V X Y = ddeg V * distAt V X Y = 2 * lenAt V X Y - ddeg V * (rk X + rk Y)`
(`Sheaves/Reduction/Length.lean` line 14 & 125 `mul_distAt`). -/
def lenDist {L : ArakelovLattice} (S : DistAtSystem L) (V : L.Div) (X Y : L.Sub) : Int :=
  2 * S.lenAt V X Y - (S.ddeg V : Int) * ((L.rk X : Int) + (L.rk Y : Int))

/-- Exact rational divisor-weighted distance `distAt V X Y = lenDist V X Y / ddeg V`
(`TensorSubobjectAxioms.lean` line 82) for any positive-degree divisor `ddeg V > 0`. -/
def distAt {L : ArakelovLattice} (S : DistAtSystem L) (V : L.Div) (hV : 0 < S.ddeg V)
    (X Y : L.Sub) : RatSlope :=
  ⟨S.lenDist V X Y, S.ddeg V, hV⟩

/-- Exact symmetry of `lenDist` and `distAt` (`CodesAndCurves/Length.lean` line 46). -/
theorem lenDist_comm {L : ArakelovLattice} (S : DistAtSystem L) (V : L.Div) (X Y : L.Sub) :
    S.lenDist V X Y = S.lenDist V Y X := by
  unfold lenDist
  rw [S.lenAt_comm V X Y, Int.add_comm (L.rk X : Int) (L.rk Y : Int)]

theorem distAt_comm {L : ArakelovLattice} (S : DistAtSystem L) (V : L.Div) (hV : 0 < S.ddeg V)
    (X Y : L.Sub) :
    S.distAt V hV X Y = S.distAt V hV Y X := by
  unfold distAt
  simp [S.lenDist_comm V X Y]

/-- Divisor-weighted distance never exceeds the pure rank distance (`Length.lean` line 48). -/
theorem lenDist_le_rkDist {L : ArakelovLattice} (S : DistAtSystem L) (V : L.Div) (X Y : L.Sub) :
    S.lenDist V X Y ≤ (S.ddeg V : Int) * rkDist L X Y := by
  unfold lenDist rkDist
  have h := S.lenAt_le V X Y
  rw [Int.mul_sub, Int.mul_sub, Int.mul_add]
  have h2 : (S.ddeg V : Int) * (2 * (L.rk (L.sup X Y) : Int)) =
            2 * ((S.ddeg V : Int) * (L.rk (L.sup X Y) : Int)) := by
    simp only [Int.mul_left_comm]
  rw [h2]
  omega

/-- Liouville gap between rank distance and `distAt` is controlled by description height
(`Sheaves/Reduction/Length.lean` line 170 `distAt_liouville`). -/
theorem distAt_liouville_gap {L : ArakelovLattice} (S : DistAtSystem L) (V : L.Div)
    {X Y : L.Sub} (hX : L.Bdl X) (hY : L.Bdl Y) :
    (S.ddeg V : Int) * rkDist L X Y - S.lenDist V X Y ≤ 2 * (L.ht X + L.ht Y) := by
  unfold lenDist rkDist
  have h := S.lenAt_liouville V hX hY
  rw [Int.mul_sub, Int.mul_sub, Int.mul_add]
  have h2 : (S.ddeg V : Int) * (2 * (L.rk (L.sup X Y) : Int)) =
            2 * ((S.ddeg V : Int) * (L.rk (L.sup X Y) : Int)) := by
    simp only [Int.mul_left_comm]
  rw [h2]
  omega

/-- Under tight packing / neutral height (`ht X = 0`, `ht Y = 0`), `lenDist` coincides
exactly with `ddeg V * rkDist X Y`. -/
theorem lenDist_eq_rkDist_of_tight {L : ArakelovLattice} (S : DistAtSystem L) (V : L.Div)
    {X Y : L.Sub} (hX : L.Bdl X) (hY : L.Bdl Y)
    (htX : L.ht X = 0) (htY : L.ht Y = 0) :
    S.lenDist V X Y = (S.ddeg V : Int) * rkDist L X Y := by
  have h1 := S.lenDist_le_rkDist V X Y
  have h2 := S.distAt_liouville_gap V hX hY
  rw [htX, htY] at h2
  omega

/-- Vanishing of `distAt` on identical subobjects under tight packing (`ht X = 0`). -/
theorem lenDist_self_zero_of_tight {L : ArakelovLattice} (S : DistAtSystem L) (V : L.Div)
    {X : L.Sub} (hX : L.Bdl X) (htX : L.ht X = 0) :
    S.lenDist V X X = 0 := by
  rw [S.lenDist_eq_rkDist_of_tight V hX hX htX htX, rkDist_self, Int.mul_zero]

theorem distAt_self_zero_of_tight {L : ArakelovLattice} (S : DistAtSystem L) (V : L.Div)
    (hV : 0 < S.ddeg V) {X : L.Sub} (hX : L.Bdl X) (htX : L.ht X = 0) :
    (S.distAt V hV X X).eqv RatSlope.zero := by
  unfold distAt RatSlope.eqv RatSlope.zero RatSlope.ofInt
  simp [S.lenDist_self_zero_of_tight V hX htX]

/-- Triangle inequality for `lenDist` on tightly packed (neutral) subobjects. -/
theorem lenDist_triangle_of_tight {L : ArakelovLattice} (S : DistAtSystem L) (V : L.Div)
    {X Y Z : L.Sub} (hX : L.Bdl X) (hY : L.Bdl Y) (hZ : L.Bdl Z)
    (htX : L.ht X = 0) (htY : L.ht Y = 0) (htZ : L.ht Z = 0) :
    S.lenDist V X Z ≤ S.lenDist V X Y + S.lenDist V Y Z := by
  rw [S.lenDist_eq_rkDist_of_tight V hX hZ htX htZ,
      S.lenDist_eq_rkDist_of_tight V hX hY htX htY,
      S.lenDist_eq_rkDist_of_tight V hY hZ htY htZ,
      ← Int.mul_add]
  exact Int.mul_le_mul_of_nonneg_left (rkDist_triangle L X Y Z) (Int.natCast_nonneg _)

/-- Exact gauge / site-permutation invariance of `lenDist` and `distAt`
(`Sheaves/Reduction/Length.lean` line 185 `distAt_perm`). -/
theorem lenDist_act_inv {L : ArakelovLattice} (S : DistAtSystem L) (g : S.Gauge)
    (V : L.Div) (X Y : L.Sub) :
    S.lenDist V (S.act g X) (S.act g Y) = S.lenDist V X Y := by
  unfold lenDist
  rw [S.lenAt_act g V X Y, S.rk_act g X, S.rk_act g Y]

theorem distAt_act_inv {L : ArakelovLattice} (S : DistAtSystem L) (g : S.Gauge)
    (V : L.Div) (hV : 0 < S.ddeg V) (X Y : L.Sub) :
    S.distAt V hV (S.act g X) (S.act g Y) = S.distAt V hV X Y := by
  unfold distAt
  simp [S.lenDist_act_inv g V X Y]

end DistAtSystem

/-! ## Section 5: `IsGate` Local Circuit-Edit Algebra

Mirrors `ChargedBits/Defs.lean` (`structure IsGate`) and `Assembly/GatesAndCharges.lean`
(`isGate_inv`, `perm_graph`, conjugation by site permutations `bits k * γ * (bits k)⁻¹`).
Generalized from `Bool` to any state alphabet `Val` (covering Boolean circuits, finite discrete
states, or continuous/rational neuron coordinates). -/

/-- Self-contained bijection (permutation) on a type `α`, avoiding Mathlib `Equiv.Perm`. -/
structure Bijection (α : Type) where
  toFun : α → α
  invFun : α → α
  left_inv : ∀ x, invFun (toFun x) = x
  right_inv : ∀ x, toFun (invFun x) = x

namespace Bijection

def id (α : Type) : Bijection α where
  toFun := fun x => x
  invFun := fun x => x
  left_inv := fun _ => rfl
  right_inv := fun _ => rfl

def inv {α : Type} (f : Bijection α) : Bijection α where
  toFun := f.invFun
  invFun := f.toFun
  left_inv := f.right_inv
  right_inv := f.left_inv

def comp {α : Type} (f g : Bijection α) : Bijection α where
  toFun := fun x => f.toFun (g.toFun x)
  invFun := fun x => g.invFun (f.invFun x)
  left_inv := fun x => by rw [f.left_inv, g.left_inv]
  right_inv := fun x => by rw [g.right_inv, f.right_inv]

theorem ext {α : Type} {f g : Bijection α} (h : ∀ x, f.toFun x = g.toFun x) : f = g := by
  cases f with
  | mk fTo fInv fL fR =>
    cases g with
    | mk gTo gInv gL gR =>
      have hTo : fTo = gTo := funext h
      subst hTo
      have hInv : fInv = gInv := funext fun y => by
        calc fInv y = fInv (fTo (gInv y)) := by rw [gR]
          _ = gInv y := fL (gInv y)
      subst hInv
      rfl

@[simp] theorem id_toFun {α : Type} (x : α) : (Bijection.id α).toFun x = x := rfl
@[simp] theorem inv_toFun {α : Type} (f : Bijection α) (x : α) : f.inv.toFun x = f.invFun x := rfl
@[simp] theorem comp_toFun {α : Type} (f g : Bijection α) (x : α) :
    (f.comp g).toFun x = f.toFun (g.toFun x) := rfl

end Bijection

/-- A local reversible circuit edit `γ` supported on site set `I : β → Prop`
(`ChargedBits/Defs.lean` lines 10–12):
- `writes`: leaves every coordinate `b ∉ I` untouched;
- `reads`: output on `I` depends only on input coordinates in `I`. -/
structure IsGate {β Val : Type} (I : β → Prop) (γ : Bijection (β → Val)) : Prop where
  writes : ∀ (x : β → Val) (b : β), ¬ I b → γ.toFun x b = x b
  reads : ∀ (x y : β → Val), (∀ b, I b → x b = y b) → ∀ b, I b → γ.toFun x b = γ.toFun y b

theorem isGate_id {β Val : Type} (I : β → Prop) : IsGate I (Bijection.id (β → Val)) where
  writes := fun _ _ _ => rfl
  reads := fun _ _ h b hb => h b hb

/-- Monotonicity of gate support: any gate on `I` is also a gate on any superset `J ⊇ I`. -/
theorem isGate_mono {β Val : Type} {I J : β → Prop} [DecidablePred I] {γ : Bijection (β → Val)}
    (hIJ : ∀ b, I b → J b) (h : IsGate I γ) : IsGate J γ where
  writes := fun x b hbJ => h.writes x b (fun hbI => hbJ (hIJ b hbI))
  reads := fun x y hxy b hbJ => by
    by_cases hbI : I b
    · exact h.reads x y (fun c hcI => hxy c (hIJ c hcI)) b hbI
    · rw [h.writes x b hbI, h.writes y b hbI, hxy b hbJ]

/-- **Exact Invertibility of Local Gates** (`Assembly/GatesAndCharges.lean` lines 9–14 `isGate_inv`):
if `γ` is a local gate on decidable site mask `I`, its inverse `γ⁻¹` is also a local gate on `I`. -/
theorem isGate_inv {β Val : Type} {I : β → Prop} [DecidablePred I] {γ : Bijection (β → Val)}
    (h : IsGate I γ) : IsGate I γ.inv where
  writes := fun x b hb => by
    have hw := h.writes (γ.invFun x) b hb
    have hr := congrFun (γ.right_inv x) b
    exact hw.symm.trans hr
  reads := fun x y hxy b hb => by
    let z : β → Val := fun c => if I c then γ.invFun x c else y c
    have hγz : γ.toFun z = y := funext fun c => by
      by_cases hc : I c
      · have hEq : ∀ d, I d → z d = γ.invFun x d := fun d hd => by simp [z, hd]
        have hr := h.reads z (γ.invFun x) hEq c hc
        have hrx := congrFun (γ.right_inv x) c
        exact hr.trans (hrx.trans (hxy c hc))
      · have hw := h.writes z c hc
        simpa [z, hc] using hw
    have hzEq : z = γ.invFun y := by
      calc z = γ.invFun (γ.toFun z) := (γ.left_inv z).symm
        _ = γ.invFun y := by rw [hγz]
    have hzb := congrFun hzEq b
    simpa [z, hb] using hzb

/-- **Composition Closure on Union of Supports**:
if `γ` is a local gate on `I` and `δ` is a local gate on `J`, then `γ ∘ δ` is a local gate on `I ∪ J`. -/
theorem isGate_comp {β Val : Type} {I J : β → Prop} [DecidablePred I] [DecidablePred J]
    {γ δ : Bijection (β → Val)} (hγ : IsGate I γ) (hδ : IsGate J δ) :
    IsGate (fun b => I b ∨ J b) (γ.comp δ) where
  writes := fun x b hNot => by
    have hI : ¬ I b := fun hi => hNot (Or.inl hi)
    have hJ : ¬ J b := fun hj => hNot (Or.inr hj)
    simp only [Bijection.comp_toFun]
    rw [hγ.writes (δ.toFun x) b hI, hδ.writes x b hJ]
  reads := fun x y hxy b hb => by
    have hδOnI : ∀ c, I c → δ.toFun x c = δ.toFun y c := fun c hcI => by
      by_cases hcJ : J c
      · exact hδ.reads x y (fun d hdJ => hxy d (Or.inr hdJ)) c hcJ
      · rw [hδ.writes x c hcJ, hδ.writes y c hcJ, hxy c (Or.inl hcI)]
    simp only [Bijection.comp_toFun]
    by_cases hbI : I b
    · exact hγ.reads (δ.toFun x) (δ.toFun y) hδOnI b hbI
    · have hbJ : J b := by
        cases hb with
        | inl hi => exact False.elim (hbI hi)
        | inr hj => exact hj
      rw [hγ.writes (δ.toFun x) b hbI, hγ.writes (δ.toFun y) b hbI]
      exact hδ.reads x y (fun d hdJ => hxy d (Or.inr hdJ)) b hbJ

/-- Gates supported on a fixed site set `I` are closed under composition (hence form a group). -/
theorem isGate_comp_same {β Val : Type} {I : β → Prop} [DecidablePred I]
    {γ δ : Bijection (β → Val)} (hγ : IsGate I γ) (hδ : IsGate I δ) :
    IsGate I (γ.comp δ) where
  writes := fun x b hb => by
    simp only [Bijection.comp_toFun]
    rw [hγ.writes (δ.toFun x) b hb, hδ.writes x b hb]
  reads := fun x y hxy b hb => by
    simp only [Bijection.comp_toFun]
    exact hγ.reads (δ.toFun x) (δ.toFun y) (hδ.reads x y hxy) b hb

/-- **Disjoint-Support Commutativity**:
Any two local circuit edits `γ` on `I` and `δ` on `J` with disjoint supports (`I ∩ J = ∅`)
commute identically (`γ ∘ δ = δ ∘ γ`). -/
theorem isGate_comm_disjoint {β Val : Type} {I J : β → Prop} [DecidablePred I] [DecidablePred J]
    {γ δ : Bijection (β → Val)}
    (hγ : IsGate I γ) (hδ : IsGate J δ) (hDisj : ∀ b, ¬ (I b ∧ J b)) :
    γ.comp δ = δ.comp γ := by
  apply Bijection.ext
  intro x
  funext b
  simp only [Bijection.comp_toFun]
  by_cases hbI : I b
  · have hbNotJ : ¬ J b := fun hj => hDisj b ⟨hbI, hj⟩
    have hδFixI : ∀ c, I c → δ.toFun x c = x c :=
      fun c hcI => hδ.writes x c (fun hcJ => hDisj c ⟨hcI, hcJ⟩)
    rw [hγ.reads (δ.toFun x) x hδFixI b hbI, hδ.writes (γ.toFun x) b hbNotJ]
  · by_cases hbJ : J b
    · have hγFixJ : ∀ c, J c → γ.toFun x c = x c :=
        fun c hcJ => hγ.writes x c (fun hcI => hDisj c ⟨hcI, hcJ⟩)
      rw [hγ.writes (δ.toFun x) b hbI, hδ.reads x (γ.toFun x) (fun c hc => (hγFixJ c hc).symm) b hbJ]
    · rw [hγ.writes (δ.toFun x) b hbI, hδ.writes x b hbJ,
          hδ.writes (γ.toFun x) b hbJ, hγ.writes x b hbI]

/-- Permutation action on circuit states induced by a site permutation `σ : Bijection β`
(counterpart of `bits k` in `Assembly/GatesAndCharges.lean`). -/
def siteAction {β Val : Type} (σ : Bijection β) : Bijection (β → Val) where
  toFun := fun x b => x (σ.invFun b)
  invFun := fun x b => x (σ.toFun b)
  left_inv := fun x => funext fun b => congrArg x (σ.left_inv b)
  right_inv := fun x => funext fun b => congrArg x (σ.right_inv b)

/-- Conjugating a gate `γ` by a site permutation `σ` (`bits k * γ * (bits k)⁻¹` in `gln`). -/
def conjGate {β Val : Type} (σ : Bijection β) (γ : Bijection (β → Val)) : Bijection (β → Val) :=
  (siteAction σ).comp (γ.comp (siteAction σ).inv)

/-- **Site-Permutation Equivariance (`isGate_conj`)**:
Conjugating a local gate `γ` on `I` by a site permutation `σ` yields a local gate on the
transported support `σ(I) = {b | σ⁻¹(b) ∈ I}`. -/
theorem isGate_conj {β Val : Type} {I : β → Prop} (σ : Bijection β) {γ : Bijection (β → Val)}
    (h : IsGate I γ) :
    IsGate (fun b => I (σ.invFun b)) (conjGate σ γ) where
  writes := fun x b hb => by
    simp only [conjGate, Bijection.comp_toFun, Bijection.inv_toFun, siteAction]
    rw [h.writes (fun c => x (σ.toFun c)) (σ.invFun b) hb, σ.right_inv b]
  reads := fun x y hxy b hb => by
    simp only [conjGate, Bijection.comp_toFun, Bijection.inv_toFun, siteAction]
    refine h.reads (fun c => x (σ.toFun c)) (fun c => y (σ.toFun c)) ?_ (σ.invFun b) hb
    intro c hc
    have hσ : I (σ.invFun (σ.toFun c)) := by rw [σ.left_inv c]; exact hc
    exact hxy (σ.toFun c) hσ

theorem conjGate_comp {β Val : Type} (σ : Bijection β) (γ δ : Bijection (β → Val)) :
    conjGate σ (γ.comp δ) = (conjGate σ γ).comp (conjGate σ δ) := by
  apply Bijection.ext
  intro x
  funext b
  simp only [conjGate, Bijection.comp_toFun, Bijection.inv_toFun, siteAction]
  have hInner : (fun d => δ.toFun (fun e => x (σ.toFun e)) (σ.invFun (σ.toFun d))) =
      δ.toFun (fun e => x (σ.toFun e)) := funext fun d => by rw [σ.left_inv d]
  rw [hInner]

/-! ### Section 5B: Bridge Between Local `IsGate` Edits and `distAt` Subspace Invariance

Mirrors `ChargedBits/Defs.lean` (`Charges.gate_fix`, `Charges.height_gate`):
a local edit supported on `I` acts as a `DistAtSystem` gauge isometry that fixes every
complementary subobject supported on `Iᶜ`, hence leaves complementary subobjects at zero
`distAt` displacement while commuting with any edit on a disjoint site set `J`. -/

structure LocalEditAction (β Val : Type) (L : ArakelovLattice) (S : DistAtSystem L) where
  On : (β → Prop) → L.Sub → Prop
  applyGate : Bijection (β → Val) → S.Gauge
  applyGate_comp : ∀ γ δ X, S.act (applyGate (γ.comp δ)) X = S.act (applyGate γ) (S.act (applyGate δ) X)
  gate_fix_compl : ∀ {I : β → Prop} {γ : Bijection (β → Val)} {X : L.Sub},
    IsGate I γ → On (fun b => ¬ I b) X → S.act (applyGate γ) X = X

theorem localEdit_preserves_distAt {β Val : Type} {L : ArakelovLattice} {S : DistAtSystem L}
    (A : LocalEditAction β Val L S) (γ : Bijection (β → Val))
    (V : L.Div) (hV : 0 < S.ddeg V) (X Y : L.Sub) :
    S.distAt V hV (S.act (A.applyGate γ) X) (S.act (A.applyGate γ) Y) = S.distAt V hV X Y :=
  S.distAt_act_inv (A.applyGate γ) V hV X Y

theorem localEdit_zero_displacement_off_support {β Val : Type} {L : ArakelovLattice}
    {S : DistAtSystem L} (A : LocalEditAction β Val L S)
    {I : β → Prop} {γ : Bijection (β → Val)} {X : L.Sub}
    (hγ : IsGate I γ) (hOff : A.On (fun b => ¬ I b) X)
    (hBdl : L.Bdl X) (hTight : L.ht X = 0) (V : L.Div) (hV : 0 < S.ddeg V) :
    (S.distAt V hV (S.act (A.applyGate γ) X) X).eqv RatSlope.zero := by
  rw [A.gate_fix_compl hγ hOff]
  exact S.distAt_self_zero_of_tight V hV hBdl hTight

theorem localEdit_comm_on_subobjects {β Val : Type} {L : ArakelovLattice} {S : DistAtSystem L}
    (A : LocalEditAction β Val L S)
    {I J : β → Prop} [DecidablePred I] [DecidablePred J]
    {γ δ : Bijection (β → Val)}
    (hγ : IsGate I γ) (hδ : IsGate J δ) (hDisj : ∀ b, ¬ (I b ∧ J b)) (X : L.Sub) :
    S.act (A.applyGate γ) (S.act (A.applyGate δ) X) =
    S.act (A.applyGate δ) (S.act (A.applyGate γ) X) := by
  rw [← A.applyGate_comp γ δ X, isGate_comm_disjoint hγ hδ hDisj, A.applyGate_comp δ γ X]

end BPD.HNSlopes

/-! ## Axiom Audit (`#print axioms`) -/

#print axioms BPD.HNSlopes.RatSlope.le_trans
#print axioms BPD.HNSlopes.RatSlope.add_le_add
#print axioms BPD.HNSlopes.RatSlope.slopeBound_tens_leibniz
#print axioms BPD.HNSlopes.ArakelovLattice.deg_le_vol
#print axioms BPD.HNSlopes.ArakelovLattice.slopesLe_trans
#print axioms BPD.HNSlopes.ArakelovLattice.slopesLe_inf
#print axioms BPD.HNSlopes.ArakelovLattice.projection_degree_loss_bound
#print axioms BPD.HNSlopes.ArakelovLattice.projection_visible_retention_bound
#print axioms BPD.HNSlopes.ArakelovLattice.projection_total_slope_le_max
#print axioms BPD.HNSlopes.ArakelovLattice.DirectProduct.deg_prod
#print axioms BPD.HNSlopes.ArakelovLattice.deg_supermodular_of_exact_diff
#print axioms BPD.HNSlopes.ArakelovLattice.DirectProduct.slope_prod_le_max
#print axioms BPD.HNSlopes.ArakelovLattice.slopesLe_chain
#print axioms BPD.HNSlopes.DisjointTensorSystem.deg_tens
#print axioms BPD.HNSlopes.DisjointTensorSystem.rk_tens_quot
#print axioms BPD.HNSlopes.DisjointTensorSystem.deg_tens_quot
#print axioms BPD.HNSlopes.DisjointTensorSystem.slopes_tens_add_box
#print axioms BPD.HNSlopes.BPDComponent.component_slopes_tens_add
#print axioms BPD.HNSlopes.BPDComponent.non_disjoint_slope_violation
#print axioms BPD.HNSlopes.rkDist_triangle
#print axioms BPD.HNSlopes.DistAtSystem.distAt_comm
#print axioms BPD.HNSlopes.DistAtSystem.distAt_liouville_gap
#print axioms BPD.HNSlopes.DistAtSystem.distAt_self_zero_of_tight
#print axioms BPD.HNSlopes.DistAtSystem.lenDist_triangle_of_tight
#print axioms BPD.HNSlopes.DistAtSystem.distAt_act_inv
#print axioms BPD.HNSlopes.isGate_id
#print axioms BPD.HNSlopes.isGate_mono
#print axioms BPD.HNSlopes.isGate_inv
#print axioms BPD.HNSlopes.isGate_comp
#print axioms BPD.HNSlopes.isGate_comm_disjoint
#print axioms BPD.HNSlopes.isGate_conj
#print axioms BPD.HNSlopes.conjGate_comp
#print axioms BPD.HNSlopes.localEdit_preserves_distAt
#print axioms BPD.HNSlopes.localEdit_zero_displacement_off_support
#print axioms BPD.HNSlopes.localEdit_comm_on_subobjects
