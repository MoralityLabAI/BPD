"""Harder-Narasimhan tensor subobject slopes, Arakelov distAt metric, and IsGate locality for BPD.

Extrapolated from `constantterm/gln` (`TensorSubobjectAxioms.lean`, `FactorExchange.lean`,
`Slopes/Degree.lean`, `Slopes/RankDegreeLattice.lean`, `Slopes/TensorSlopes.lean`,
`Sheaves/Reduction/Length.lean`, `ChargedBits/Defs.lean`, `Assembly/GatesAndCharges.lean`).

Provides:
1. Exact-rational (`fractions.Fraction`) Harder-Narasimhan slope polygon & canonical filtration
   builder for BPD parameter decompositions and disjoint-site tensor products.
2. Exact-rational (`Fraction`) vector-subspace lattice over Q^d with:
   - exact RREF, sum (sup), intersection (inf), kernel, and image;
   - exact tropical/matroid divisor volume `vol_D(X)` satisfying `Degrees.exact`;
   - exact Plucker-GCD saturated-lattice squared covolume `covol_sq(X)` and Arakelov height
     `ht(X) = 0.5 * log(covol_sq(X))`;
   - exact prime-divisor `F_p`-reduction `lenAt` and `distAt` with Liouville height gap.
3. Floating-point synthetic BPD / BAE / BLC bottleneck projection & bilinear Q-K attention
   (`W_Q^T W_K`) tensor-slope and orthogonal-gauge `distAt` verification harnesses.
4. Exhaustive `IsGate` local reversible circuit-edit algebra over finite discrete state graphs.

CPU-only, deterministic seeds, zero GPU VRAM.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations, product
import json
import math
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np


# =============================================================================
# 1. Exact-Rational Harder-Narasimhan Component & Polygon Calculus
# =============================================================================


@dataclass(frozen=True)
class ExactComponent:
    """Single BPD parameter component with exact rational volume and height."""

    name: str
    rank: int
    volume: Fraction
    height: Fraction

    def __post_init__(self) -> None:
        if self.rank <= 0:
            raise ValueError(f"Component rank must be > 0, got {self.rank}")
        if self.height < 0:
            raise ValueError(f"Description height must be >= 0, got {self.height}")

    @property
    def degree(self) -> Fraction:
        return self.volume - self.height

    @property
    def slope(self) -> Fraction:
        return self.degree / Fraction(self.rank)

    def tensor(self, other: "ExactComponent") -> "ExactComponent":
        """Disjoint-site tensor product obeying the Leibniz degree/height/volume laws."""
        r1 = Fraction(self.rank)
        r2 = Fraction(other.rank)
        return ExactComponent(
            name=f"{self.name}⊗{other.name}",
            rank=self.rank * other.rank,
            volume=r2 * self.volume + r1 * other.volume,
            height=r2 * self.height + r1 * other.height,
        )


@dataclass(frozen=True)
class HNPiece:
    """One semistable step in the canonical Harder-Narasimhan filtration."""

    names: Tuple[str, ...]
    rank: int
    degree: Fraction
    slope: Fraction


@dataclass(frozen=True)
class HNPolygon:
    """Canonical Harder-Narasimhan filtration and upper concave polygon."""

    pieces: Tuple[HNPiece, ...]
    vertices: Tuple[Tuple[int, Fraction], ...]
    mu_max: Fraction
    mu_min: Fraction
    total_rank: int
    total_degree: Fraction
    is_strictly_concave: bool

    def eval_at_rank(self, r: int) -> Fraction:
        """Piecewise-linear upper concave envelope evaluated at integer rank r."""
        if r < 0 or r > self.total_rank:
            raise ValueError(f"Rank {r} out of range [0, {self.total_rank}]")
        if r == 0:
            return Fraction(0)
        for (r0, d0), (r1, d1) in zip(self.vertices[:-1], self.vertices[1:]):
            if r0 <= r <= r1:
                slope = (d1 - d0) / Fraction(r1 - r0)
                return d0 + slope * Fraction(r - r0)
        raise RuntimeError("Unreachable rank interpolation state")


def build_exact_hn_polygon(components: Sequence[ExactComponent]) -> HNPolygon:
    """Build the canonical Harder-Narasimhan filtration & concave polygon in exact Fraction arithmetic.

    For orthogonal/direct-sum BPD components, the canonical HN filtration orders semistable
    pieces in strictly decreasing slope order (`mu_1 > mu_2 > ... > mu_k`), maximizing
    `deg(F_i)` at every rank and forming the tight upper concave hull of all subobjects.
    """
    if not components:
        return HNPolygon(
            pieces=(),
            vertices=((0, Fraction(0)),),
            mu_max=Fraction(0),
            mu_min=Fraction(0),
            total_rank=0,
            total_degree=Fraction(0),
            is_strictly_concave=True,
        )

    ordered = sorted(components, key=lambda c: (-c.slope, c.name))
    pieces: List[HNPiece] = []
    for comp in ordered:
        if pieces and pieces[-1].slope == comp.slope:
            prev = pieces[-1]
            pieces[-1] = HNPiece(
                names=prev.names + (comp.name,),
                rank=prev.rank + comp.rank,
                degree=prev.degree + comp.degree,
                slope=prev.slope,
            )
        else:
            pieces.append(
                HNPiece(
                    names=(comp.name,),
                    rank=comp.rank,
                    degree=comp.degree,
                    slope=comp.slope,
                )
            )

    vertices: List[Tuple[int, Fraction]] = [(0, Fraction(0))]
    cum_r = 0
    cum_d = Fraction(0)
    for p in pieces:
        cum_r += p.rank
        cum_d += p.degree
        vertices.append((cum_r, cum_d))

    strictly_concave = all(
        pieces[i].slope > pieces[i + 1].slope for i in range(len(pieces) - 1)
    )
    return HNPolygon(
        pieces=tuple(pieces),
        vertices=tuple(vertices),
        mu_max=pieces[0].slope,
        mu_min=pieces[-1].slope,
        total_rank=cum_r,
        total_degree=cum_d,
        is_strictly_concave=strictly_concave,
    )


def build_upper_concave_hull(points: Sequence[Tuple[int, Fraction]]) -> List[Tuple[int, Fraction]]:
    """Exact rational upper concave hull (Harder-Narasimhan polygon) of arbitrary (rk, deg) points."""
    best_by_rank: Dict[int, Fraction] = {}
    for r, d in points:
        if r not in best_by_rank or d > best_by_rank[r]:
            best_by_rank[r] = d
    sorted_pts = sorted(best_by_rank.items(), key=lambda kv: kv[0])
    hull: List[Tuple[int, Fraction]] = []
    for pt in sorted_pts:
        while len(hull) >= 2:
            r0, d0 = hull[-2]
            r1, d1 = hull[-1]
            r2, d2 = pt
            # Keep only strictly decreasing slopes: (d1 - d0)/(r1 - r0) > (d2 - d1)/(r2 - r1)
            if (d1 - d0) * Fraction(r2 - r1) <= (d2 - d1) * Fraction(r1 - r0):
                hull.pop()
            else:
                break
        hull.append(pt)
    return hull


def tensor_components(
    xs: Sequence[ExactComponent], ys: Sequence[ExactComponent]
) -> List[ExactComponent]:
    """Disjoint-site Kronecker / tensor product of two BPD component families."""
    return [x.tensor(y) for x in xs for y in ys]


def slope_multiset(poly: HNPolygon) -> Dict[Fraction, int]:
    """Discrete slope measure (rank weight per exact slope), analogue of `HarderNarasimhanLattice.law`."""
    counts: Dict[Fraction, int] = {}
    for p in poly.pieces:
        counts[p.slope] = counts.get(p.slope, 0) + p.rank
    return counts


def convolve_slope_multisets(
    m1: Dict[Fraction, int], m2: Dict[Fraction, int]
) -> Dict[Fraction, int]:
    """Exact Minkowski convolution `m1 * m2` of discrete slope laws (`TensorSlopes.lean` `Adds.law_eq`)."""
    out: Dict[Fraction, int] = {}
    for s1, w1 in m1.items():
        for s2, w2 in m2.items():
            s = s1 + s2
            out[s] = out.get(s, 0) + w1 * w2
    return out


# =============================================================================
# 2. Exact-Rational Subspace Lattice over Q^d, Tropical Volume & Arakelov Height
# =============================================================================


RationalMatrix = List[List[Fraction]]


def _to_frac_matrix(rows: Sequence[Sequence[int | Fraction]]) -> RationalMatrix:
    return [[Fraction(x) for x in row] for row in rows]


def rref_rational(rows: Sequence[Sequence[int | Fraction]], ncols: Optional[int] = None) -> Tuple[RationalMatrix, List[int]]:
    """Exact reduced row echelon form over Q, returning nonzero basis rows and pivot columns."""
    mat = _to_frac_matrix(rows)
    if not mat:
        return [], []
    m = len(mat)
    n = len(mat[0]) if ncols is None else ncols
    pivots: List[int] = []
    r = 0
    for c in range(n):
        pivot = None
        for i in range(r, m):
            if mat[i][c] != 0:
                pivot = i
                break
        if pivot is None:
            continue
        mat[r], mat[pivot] = mat[pivot], mat[r]
        pv = mat[r][c]
        mat[r] = [v / pv for v in mat[r]]
        for i in range(m):
            if i != r and mat[i][c] != 0:
                factor = mat[i][c]
                mat[i] = [mat[i][j] - factor * mat[r][j] for j in range(n)]
        pivots.append(c)
        r += 1
        if r == m:
            break
    basis = [row for row in mat[:r] if any(v != 0 for v in row)]
    return basis, pivots


def subspace_rank(basis: Sequence[Sequence[int | Fraction]], ncols: int) -> int:
    b, _ = rref_rational(basis, ncols=ncols)
    return len(b)


def subspace_sum(
    b1: Sequence[Sequence[int | Fraction]],
    b2: Sequence[Sequence[int | Fraction]],
    ncols: int,
) -> RationalMatrix:
    """Lattice join X ⊔ Y = X + Y in Q^d."""
    combined = list(b1) + list(b2)
    b, _ = rref_rational(combined, ncols=ncols)
    return b


def nullspace_rational(rows: Sequence[Sequence[int | Fraction]], ncols: int) -> RationalMatrix:
    """Exact basis for {x in Q^ncols : A x = 0}."""
    rref, pivots = rref_rational(rows, ncols=ncols)
    pivot_set = set(pivots)
    free_cols = [c for c in range(ncols) if c not in pivot_set]
    ns: RationalMatrix = []
    for fc in free_cols:
        vec = [Fraction(0)] * ncols
        vec[fc] = Fraction(1)
        for row_idx, pc in enumerate(pivots):
            vec[pc] = -rref[row_idx][fc]
        ns.append(vec)
    basis, _ = rref_rational(ns, ncols=ncols)
    return basis


def subspace_inter(
    b1: Sequence[Sequence[int | Fraction]],
    b2: Sequence[Sequence[int | Fraction]],
    ncols: int,
) -> RationalMatrix:
    """Lattice meet X ⊓ Y = X ∩ Y in Q^d via dual orthogonal complements."""
    perp1 = nullspace_rational(b1, ncols=ncols)
    perp2 = nullspace_rational(b2, ncols=ncols)
    perp_sum = subspace_sum(perp1, perp2, ncols=ncols)
    return nullspace_rational(perp_sum, ncols=ncols)


def subspace_image(
    mat_f: Sequence[Sequence[int | Fraction]],
    basis_x: Sequence[Sequence[int | Fraction]],
) -> RationalMatrix:
    """Linear image f(X) where f : Q^d -> Q^k is represented by k x d matrix mat_f."""
    k = len(mat_f)
    if k == 0 or not basis_x:
        return []
    f_frac = _to_frac_matrix(mat_f)
    x_frac = _to_frac_matrix(basis_x)
    imgs: RationalMatrix = []
    for v in x_frac:
        imgs.append([sum(f_frac[row][col] * v[col] for col in range(len(v))) for row in range(k)])
    b, _ = rref_rational(imgs, ncols=k)
    return b


def is_integral_map(
    mat_f: Sequence[Sequence[int | Fraction]],
    divisor_d: Sequence[Fraction],
    divisor_e: Sequence[Fraction],
) -> bool:
    """Check `Mat.Integral f D E` from `TensorSubobjectAxioms.lean`: f[k, i] != 0 => D[i] <= E[k]."""
    for k, row in enumerate(mat_f):
        for i, val in enumerate(row):
            if Fraction(val) != 0 and divisor_d[i] > divisor_e[k]:
                return False
    return True


def _det_rational(mat: RationalMatrix) -> Fraction:
    """Exact determinant of a square rational matrix via Gaussian elimination."""
    n = len(mat)
    if n == 0:
        return Fraction(1)
    a = [row[:] for row in mat]
    det = Fraction(1)
    for col in range(n):
        pivot = None
        for r in range(col, n):
            if a[r][col] != 0:
                pivot = r
                break
        if pivot is None:
            return Fraction(0)
        if pivot != col:
            a[col], a[pivot] = a[pivot], a[col]
            det = -det
        pv = a[col][col]
        det *= pv
        for r in range(col + 1, n):
            if a[r][col] != 0:
                factor = a[r][col] / pv
                for j in range(col, n):
                    a[r][j] -= factor * a[col][j]
    return det


def tropical_vol(divisor_d: Sequence[Fraction], basis: Sequence[Sequence[int | Fraction]]) -> Fraction:
    """Exact matroid/tropical Arakelov divisor volume `vol_D(X) = min_{basis I of X} sum_{i in I} D[i]`.

    Satisfies `vol_zero`, `vol_bot`, `vol_add`, `vol_prod`, `vol_diagonal`, and `Degrees.exact`
    from `constantterm/gln`'s `TensorSubobjectAxioms.lean`.
    """
    d = len(divisor_d)
    rref, _ = rref_rational(basis, ncols=d)
    r = len(rref)
    if r == 0:
        return Fraction(0)
    # Matroid greedy selection: sort coordinates by D[i] ascending and include column if it increases rank.
    order = sorted(range(d), key=lambda i: (divisor_d[i], i))
    selected_cols: List[int] = []
    # Track column-space rank by maintaining transpose rows of selected columns
    col_rows: RationalMatrix = []
    total = Fraction(0)
    for col in order:
        cand_col = [rref[row][col] for row in range(r)]
        if all(v == 0 for v in cand_col):
            continue
        test_rows = col_rows + [cand_col]
        new_rref, _ = rref_rational(test_rows, ncols=r)
        if len(new_rref) > len(col_rows):
            col_rows = new_rref
            selected_cols.append(col)
            total += divisor_d[col]
            if len(selected_cols) == r:
                break
    if len(selected_cols) != r:
        raise RuntimeError("Failed to find matroid basis for full-rank RREF matrix")
    return total


def _lcm(a: int, b: int) -> int:
    return abs(a * b) // math.gcd(a, b) if a and b else 0


def exact_arakelev_covol_sq(basis: Sequence[Sequence[int | Fraction]], ncols: int) -> int:
    """Exact squared covolume `det(B_sat B_sat^T) in Z_{>= 1}` of the saturated integer lattice `X ∩ Z^d`.

    Computed basis-independently via Cauchy-Binet & Plucker-minor GCD:
        covol_sq(X) = sum_{|I|=r} (det(B_Z[:, I]) / gcd_minors)^2.
    Gives genuine Arakelov/Schmidt height `ht(X) = 0.5 * log(covol_sq(X)) >= 0`.
    """
    rref, _ = rref_rational(basis, ncols=ncols)
    r = len(rref)
    if r == 0 or r == ncols:
        return 1
    # Clear row denominators to obtain an integer basis matrix B_Z
    int_rows: List[List[int]] = []
    for row in rref:
        denom_lcm = 1
        for v in row:
            denom_lcm = _lcm(denom_lcm, v.denominator)
        irow = [int(v * denom_lcm) for v in row]
        row_g = 0
        for x in irow:
            row_g = math.gcd(row_g, abs(x))
        if row_g > 1:
            irow = [x // row_g for x in irow]
        int_rows.append(irow)

    minors: List[int] = []
    for cols in combinations(range(ncols), r):
        sub = [[Fraction(int_rows[i][j]) for j in cols] for i in range(r)]
        det_val = _det_rational(sub)
        assert det_val.denominator == 1
        m_int = int(det_val.numerator)
        if m_int != 0:
            minors.append(m_int)
    if not minors:
        raise RuntimeError("Zero Plucker minors for nonzero basis")
    g = 0
    for m_val in minors:
        g = math.gcd(g, abs(m_val))
    return sum((m_val // g) ** 2 for m_val in minors)


def arakelov_height(basis: Sequence[Sequence[int | Fraction]], ncols: int) -> float:
    """Genuine Arakelov/Schmidt height `ht(X) = 0.5 * log(covol_sq(X)) >= 0`."""
    return 0.5 * math.log(exact_arakelev_covol_sq(basis, ncols=ncols))


def _rref_mod_p(rows: Sequence[Sequence[int]], p: int, ncols: int) -> int:
    """Exact rank over the finite field F_p."""
    if not rows:
        return 0
    mat = [[x % p for x in row] for row in rows]
    m = len(mat)
    r = 0
    for c in range(ncols):
        pivot = None
        for i in range(r, m):
            if mat[i][c] % p != 0:
                pivot = i
                break
        if pivot is None:
            continue
        mat[r], mat[pivot] = mat[pivot], mat[r]
        inv = pow(mat[r][c], p - 2, p)
        mat[r] = [(v * inv) % p for v in mat[r]]
        for i in range(m):
            if i != r and mat[i][c] != 0:
                fac = mat[i][c]
                mat[i] = [(mat[i][j] - fac * mat[r][j]) % p for j in range(ncols)]
        r += 1
        if r == m:
            break
    return r


def _saturated_int_basis(basis: Sequence[Sequence[int | Fraction]], ncols: int) -> List[List[int]]:
    """Construct an exact Z-basis of the saturated lattice `X ∩ Z^d` via primitive completion.

    Uses Hermite Normal Form of the dual integral annihilator `X^perp ∩ Z^d`? Simpler and exact:
    compute exact row-reduced integer basis `B_Z`, then saturate by dividing out prime factors of
    the Plucker GCD using exact Smith/Hermite extraction via F_p kernel reduction.
    """
    rref, _ = rref_rational(basis, ncols=ncols)
    r = len(rref)
    if r == 0:
        return []
    int_rows: List[List[int]] = []
    for row in rref:
        denom_lcm = 1
        for v in row:
            denom_lcm = _lcm(denom_lcm, v.denominator)
        irow = [int(v * denom_lcm) for v in row]
        rg = 0
        for x in irow:
            rg = math.gcd(rg, abs(x))
        if rg > 1:
            irow = [x // rg for x in irow]
        int_rows.append(irow)

    # Iteratively saturate by factoring out any prime p dividing the gcd of all r x r minors.
    while True:
        g = 0
        for cols in combinations(range(ncols), r):
            sub = [[Fraction(int_rows[i][j]) for j in cols] for i in range(r)]
            det_val = _det_rational(sub)
            g = math.gcd(g, abs(int(det_val.numerator)))
        if g <= 1:
            break
        # Find smallest prime dividing g
        p = 2
        while p * p <= g and g % p != 0:
            p += 1
        if g % p != 0:
            p = g
        # Find a nonzero combination c in F_p^r with sum_i c_i * int_rows[i] = 0 mod p
        # Build transpose matrix (ncols x r) mod p and find one vector in its F_p nullspace.
        found_comb: Optional[List[int]] = None
        for coeffs in product(range(p), repeat=r):
            if not any(coeffs):
                continue
            comb = [sum(coeffs[i] * int_rows[i][j] for i in range(r)) for j in range(ncols)]
            if all(v % p == 0 for v in comb):
                found_comb = list(coeffs)
                break
        if found_comb is None:
            raise RuntimeError("Plucker GCD prime must yield a nontrivial F_p row relation")
        # Pick an index idx with found_comb[idx] % p != 0; replace int_rows[idx] by comb / p
        idx = next(i for i, c in enumerate(found_comb) if c % p != 0)
        inv_c = pow(found_comb[idx], p - 2, p)
        scaled = [(c * inv_c) % p for c in found_comb]
        new_row = [
            sum(scaled[i] * int_rows[i][j] for i in range(r)) // p for j in range(ncols)
        ]
        int_rows[idx] = new_row
    return int_rows


def exact_prime_dist_at(
    p: int,
    basis_x: Sequence[Sequence[int | Fraction]],
    basis_y: Sequence[Sequence[int | Fraction]],
    ncols: int,
) -> Dict[str, float | int]:
    """Exact prime-divisor `distAt([p], X, Y)` from `constantterm/gln` (`Sheaves/Reduction/Length.lean`).

    For a prime `p`, let `red_p(X) = (X ∩ Z^d) mod p ⊆ F_p^d`.
    In `log(p)` units (`ddeg([p]) = log p`):
      - `lenAt([p], X, Y) = log(p) * rk_{F_p}(red_p(X) + red_p(Y))`
      - `distAt([p], X, Y) = 2 * rk_{F_p}(red_p(X) + red_p(Y)) - rk(X) - rk(Y)` (exact integer!)
      - `rkDist(X, Y) = 2 * rk(X ⊔ Y) - rk(X) - rk(Y)`
      - Liouville height gap: `0 <= log(p) * (rkDist - distAt) <= 2 * (ht(X) + ht(Y))`.
    """
    sat_x = _saturated_int_basis(basis_x, ncols=ncols)
    sat_y = _saturated_int_basis(basis_y, ncols=ncols)
    rk_x = len(sat_x)
    rk_y = len(sat_y)
    rk_sup = subspace_rank(subspace_sum(basis_x, basis_y, ncols=ncols), ncols=ncols)
    rk_sup_mod_p = _rref_mod_p(sat_x + sat_y, p=p, ncols=ncols)

    rk_dist = 2 * rk_sup - rk_x - rk_y
    dist_at_int = 2 * rk_sup_mod_p - rk_x - rk_y
    log_p = math.log(p)
    ht_x = arakelov_height(basis_x, ncols=ncols)
    ht_y = arakelov_height(basis_y, ncols=ncols)
    liouville_lhs = log_p * (rk_dist - dist_at_int)
    liouville_rhs = 2.0 * (ht_x + ht_y)

    return {
        "prime": p,
        "rk_x": rk_x,
        "rk_y": rk_y,
        "rk_sup": rk_sup,
        "rk_sup_mod_p": rk_sup_mod_p,
        "rk_dist": rk_dist,
        "dist_at": dist_at_int,
        "len_at_over_log_p": rk_sup_mod_p,
        "ht_x": ht_x,
        "ht_y": ht_y,
        "liouville_lhs": liouville_lhs,
        "liouville_rhs": liouville_rhs,
        "liouville_holds": liouville_lhs <= liouville_rhs + 1e-12,
    }


# =============================================================================
# 3. Floating-Point BPD / BAE / Bilinear Attention & Orthogonal-Gauge distAt
# =============================================================================


def orthonormal_basis(mat: np.ndarray, tol: float = 1e-10) -> np.ndarray:
    """Return an orthonormal column basis Q (d x r) for the column space of mat."""
    if mat.size == 0 or mat.shape[1] == 0:
        return np.zeros((mat.shape[0], 0), dtype=np.float64)
    u, s, _ = np.linalg.svd(mat, full_matrices=False)
    r = int(np.sum(s > tol))
    return u[:, :r]


def continuous_dist_at(
    basis_x: np.ndarray,
    basis_y: np.ndarray,
    divisor_weights: Optional[np.ndarray] = None,
    tol: float = 1e-10,
) -> Dict[str, float]:
    """Gauge-invariant Grassmannian / divisor-weighted subspace distance `distAt` in R^d.

    For column-space bases X, Y in R^d and positive scalar/spectral divisor weight `V`:
      - Pure rank distance: `rkDist(X, Y) = 2 * rk(X ⊔ Y) - rk(X) - rk(Y)`
      - Continuous principal-angle chordal-length analogue (invariant under ALL orthogonal
        gauge rotations `Q in O(d)` and component re-indexings):
          `sin^2`-weighted effective join rank `len_eff(X, Y) = rk(X) + rk(Y) - sum_i cos^2(theta_i)`
          where `cos(theta_i)` are the singular values of `Q_X^T Q_Y`.
        Then `dist_eff(X, Y) = 2 * len_eff(X, Y) - rk(X) - rk(Y) = rk(X) + rk(Y) - 2 * ||Q_X^T Q_Y||_F^2`,
        which is symmetric, vanishes iff X = Y, satisfies `dist_eff(Q X, Q Y) = dist_eff(X, Y)`
        for every orthogonal gauge `Q in O(d)`, and equals `rkDist(X, Y)` on coordinate subspaces!
    """
    qx = orthonormal_basis(basis_x, tol=tol)
    qy = orthonormal_basis(basis_y, tol=tol)
    rx = qx.shape[1]
    ry = qy.shape[1]
    q_sup = orthonormal_basis(np.hstack([qx, qy]), tol=tol) if (rx + ry) > 0 else np.zeros((basis_x.shape[0], 0))
    r_sup = q_sup.shape[1]
    rk_dist = float(2 * r_sup - rx - ry)

    overlap_sq = float(np.sum((qx.T @ qy) ** 2)) if (rx > 0 and ry > 0) else 0.0
    len_eff = float(rx + ry) - overlap_sq
    dist_eff = 2.0 * len_eff - float(rx + ry)

    ddeg = float(np.sum(divisor_weights)) if divisor_weights is not None else 1.0
    return {
        "rk_x": float(rx),
        "rk_y": float(ry),
        "rk_sup": float(r_sup),
        "rk_dist": rk_dist,
        "len_at": ddeg * len_eff,
        "ddeg": ddeg,
        "dist_at": dist_eff,
    }


def float_hn_polygon(
    ranks: Sequence[int], volumes: Sequence[float], heights: Sequence[float]
) -> Dict[str, object]:
    """Floating-point Harder-Narasimhan polygon builder for BPD component decompositions."""
    items = []
    for idx, (r, v, h) in enumerate(zip(ranks, volumes, heights)):
        deg = float(v) - float(h)
        items.append({"idx": idx, "rank": int(r), "vol": float(v), "ht": float(h), "deg": deg, "slope": deg / r})
    items.sort(key=lambda x: -x["slope"])
    verts = [(0, 0.0)]
    cr, cd = 0, 0.0
    for it in items:
        cr += it["rank"]
        cd += it["deg"]
        verts.append((cr, cd))
    slopes = [it["slope"] for it in items]
    return {
        "ordered": items,
        "vertices": verts,
        "mu_max": slopes[0] if slopes else 0.0,
        "mu_min": slopes[-1] if slopes else 0.0,
        "total_rank": cr,
        "total_degree": cd,
    }


# =============================================================================
# 4. `IsGate` Local Reversible Circuit-Edit Algebra on Finite State Graphs
# =============================================================================


State = Tuple[int, ...]


@dataclass(frozen=True)
class FiniteCircuitGate:
    """Reversible bijection on `alphabet^n_sites` with declared local support mask `support`."""

    name: str
    n_sites: int
    alphabet_size: int
    support: frozenset[int]
    mapping: Dict[State, State]
    inverse_mapping: Dict[State, State]

    def __call__(self, state: State) -> State:
        return self.mapping[state]

    def inv(self) -> "FiniteCircuitGate":
        return FiniteCircuitGate(
            name=f"{self.name}^-1",
            n_sites=self.n_sites,
            alphabet_size=self.alphabet_size,
            support=self.support,
            mapping=self.inverse_mapping,
            inverse_mapping=self.mapping,
        )

    def compose(self, other: "FiniteCircuitGate") -> "FiniteCircuitGate":
        if self.n_sites != other.n_sites or self.alphabet_size != other.alphabet_size:
            raise ValueError("Incompatible circuit dimensions for gate composition")
        comp_map = {s: self.mapping[other.mapping[s]] for s in self.mapping}
        inv_map = {v: k for k, v in comp_map.items()}
        return FiniteCircuitGate(
            name=f"({self.name}∘{other.name})",
            n_sites=self.n_sites,
            alphabet_size=self.alphabet_size,
            support=self.support | other.support,
            mapping=comp_map,
            inverse_mapping=inv_map,
        )

    def conjugate_by_site_perm(self, perm: Sequence[int]) -> "FiniteCircuitGate":
        """Conjugate gate by site permutation `sigma`: `(sigma * gamma * sigma^-1)(x)[b] = gamma(x ∘ sigma)[sigma^-1(b)]`."""
        n = self.n_sites
        if sorted(perm) != list(range(n)):
            raise ValueError("perm must be a bijection on 0..n_sites-1")
        inv_perm = [0] * n
        for i, p in enumerate(perm):
            inv_perm[p] = i

        def act(x: State) -> State:
            return tuple(x[inv_perm[b]] for b in range(n))

        def act_inv(x: State) -> State:
            return tuple(x[perm[b]] for b in range(n))

        conj_map = {s: act(self.mapping[act_inv(s)]) for s in self.mapping}
        conj_inv = {v: k for k, v in conj_map.items()}
        new_support = frozenset(perm[i] for i in self.support)
        return FiniteCircuitGate(
            name=f"conj({self.name})",
            n_sites=n,
            alphabet_size=self.alphabet_size,
            support=new_support,
            mapping=conj_map,
            inverse_mapping=conj_inv,
        )


def make_gate_from_fn(
    name: str,
    n_sites: int,
    alphabet_size: int,
    support: Iterable[int],
    fn: Callable[[State], State],
) -> FiniteCircuitGate:
    states = list(product(range(alphabet_size), repeat=n_sites))
    mapping = {s: fn(s) for s in states}
    if len(set(mapping.values())) != len(states):
        raise ValueError(f"Gate {name} is not a bijection on {alphabet_size}^{n_sites}")
    inv_mapping = {v: k for k, v in mapping.items()}
    return FiniteCircuitGate(
        name=name,
        n_sites=n_sites,
        alphabet_size=alphabet_size,
        support=frozenset(support),
        mapping=mapping,
        inverse_mapping=inv_mapping,
    )


def verify_is_gate(gate: FiniteCircuitGate, support: Optional[frozenset[int]] = None) -> Dict[str, bool]:
    """Exhaustively check `IsGate I gamma` (`writes` and `reads`) over the entire finite state graph."""
    sup = gate.support if support is None else support
    states = list(gate.mapping.keys())
    outside = [b for b in range(gate.n_sites) if b not in sup]
    inside = sorted(sup)

    writes_ok = True
    for x in states:
        gx = gate.mapping[x]
        for b in outside:
            if gx[b] != x[b]:
                writes_ok = False
                break
        if not writes_ok:
            break

    # `reads`: group states by their restriction to `inside`; output on `inside` must be constant per group.
    reads_ok = True
    seen: Dict[Tuple[int, ...], Tuple[int, ...]] = {}
    for x in states:
        key = tuple(x[b] for b in inside)
        out = tuple(gate.mapping[x][b] for b in inside)
        if key in seen:
            if seen[key] != out:
                reads_ok = False
                break
        else:
            seen[key] = out

    is_bijection = len(set(gate.mapping.values())) == len(states) and all(
        gate.inverse_mapping[gate.mapping[s]] == s for s in states
    )
    return {
        "is_bijection": is_bijection,
        "writes": writes_ok,
        "reads": reads_ok,
        "is_gate": is_bijection and writes_ok and reads_ok,
    }


# =============================================================================
# 5. Deterministic Verification Suite & Receipt Generator
# =============================================================================


def run_experiment_a_projections(seed: int = 20261229) -> Dict[str, object]:
    """Experiment (a): Exact projection subadditivity across rational & synthetic BAE/BLC bottlenecks."""
    rng = np.random.default_rng(seed)

    # (a1) Exact rational subspaces over Q^5 with coordinate projections & general integral maps
    d = 5
    exact_trials = 40
    exact_passes = 0
    max_vol_slack = Fraction(0)
    min_ht_surplus = float("inf")
    max_deg_violation = 0.0

    for t in range(exact_trials):
        rk_target = int(rng.integers(1, 4))
        raw = rng.integers(-2, 3, size=(rk_target, d)).tolist()
        bx, _ = rref_rational(raw, ncols=d)
        if not bx:
            bx = [[Fraction(1 if j == 0 else 0) for j in range(d)]]
        # Divisor weights D on Q^d
        d_weights = [Fraction(int(w), 2) for w in rng.integers(1, 9, size=d)]
        # Coordinate projection onto k coordinates (exact orthogonal projection & integral for E = D_S)
        k = int(rng.integers(1, d))
        keep = sorted(rng.choice(d, size=k, replace=False).tolist())
        mat_f = [[Fraction(1 if col == row_idx else 0) for col in range(d)] for row_idx in keep]
        e_weights = [d_weights[idx] for idx in keep]
        assert is_integral_map(mat_f, d_weights, e_weights)

        ker_f = nullspace_rational(mat_f, ncols=d)
        x_cap_ker = subspace_inter(bx, ker_f, ncols=d)
        fx = subspace_image(mat_f, bx)

        # Verify exact rank identity
        assert len(bx) == len(x_cap_ker) + len(fx)

        # Verify exact tropical volume subadditivity
        vol_x = tropical_vol(d_weights, bx)
        vol_ker = tropical_vol(d_weights, x_cap_ker)
        vol_img = tropical_vol(e_weights, fx)
        assert vol_x <= vol_ker + vol_img
        if (vol_ker + vol_img - vol_x) > max_vol_slack:
            max_vol_slack = vol_ker + vol_img - vol_x

        # Verify genuine Arakelov height superadditivity: ht(X) >= ht(X ∩ ker f) + ht(f(X))
        cov_x = exact_arakelev_covol_sq(bx, ncols=d)
        cov_ker = exact_arakelev_covol_sq(x_cap_ker, ncols=d)
        cov_img = exact_arakelev_covol_sq(fx, ncols=k)
        assert cov_x >= cov_ker * cov_img
        ht_x = 0.5 * math.log(cov_x)
        ht_ker = 0.5 * math.log(cov_ker)
        ht_img = 0.5 * math.log(cov_img)
        ht_surplus = ht_x - (ht_ker + ht_img)
        min_ht_surplus = min(min_ht_surplus, ht_surplus)

        deg_x = float(vol_x) - ht_x
        deg_ker = float(vol_ker) - ht_ker
        deg_img = float(vol_img) - ht_img
        violation = deg_x - (deg_ker + deg_img)
        max_deg_violation = max(max_deg_violation, violation)
        assert deg_x <= deg_ker + deg_img + 1e-12
        # Bottleneck degree loss bound: deg(X) - deg(f(X)) <= deg(X ∩ ker f) <= vol(X ∩ ker f)
        assert (deg_x - deg_img) <= deg_ker + 1e-12 <= float(vol_ker) + 1e-12
        exact_passes += 1

    # (a2) Synthetic BAE / BLC linear autoencoder bottleneck sweep on W = sum_c A_c B_c^T
    d_model = 8
    n_comp = 6
    u_orth, _ = np.linalg.qr(rng.normal(size=(d_model, n_comp)))
    v_orth, _ = np.linalg.qr(rng.normal(size=(d_model, n_comp)))
    sigmas = np.array([5.0, 4.0, 3.0, 2.0, 1.2, 0.6], dtype=np.float64)
    w_mat = u_orth @ np.diag(sigmas) @ v_orth.T

    # Rotate into an arbitrary orthogonal basis for the BAE bottleneck projections
    q_enc, _ = np.linalg.qr(rng.normal(size=(d_model, d_model)))
    # Intrinsic nonnegative superadditive MDL complexity height:
    #   ht(M) = alpha * ||M||_F^2 * log(1 + ||M||_F^2 / scale)
    # Because g(t) = alpha * t * log(1 + t / scale) is strictly convex with g(0) = 0,
    # it is 100% intrinsic to M (independent of any projection f), O(d)-invariant, and
    # strictly superadditive under orthonormal splits: ht(W) >= ht(f W) + ht(f_ker W).
    alpha_ht = 0.05
    scale_ht = 10.0

    def intrinsic_height(mat: np.ndarray) -> float:
        e = float(np.sum(mat ** 2))
        return alpha_ht * e * math.log1p(e / scale_ht)

    vol_total = float(np.sum(w_mat ** 2))
    ht_total = intrinsic_height(w_mat)
    deg_total = vol_total - ht_total

    bae_sweep = []
    for k in range(1, d_model + 1):
        f_enc = q_enc[:k, :]  # k x d orthonormal encoder (f f^T = I_k)
        f_ker = q_enc[k:, :]  # (d-k) x d orthogonal dark-fiber basis
        w_img = f_enc @ w_mat
        w_ker = f_ker @ w_mat
        # Energy volume decomposition (exact Pythagorean identity)
        vol_img = float(np.sum(w_img ** 2))
        vol_ker = float(np.sum(w_ker ** 2))
        ht_img = intrinsic_height(w_img)
        ht_ker = intrinsic_height(w_ker)

        deg_img = vol_img - ht_img
        deg_ker = vol_ker - ht_ker
        assert abs(vol_total - (vol_img + vol_ker)) < 1e-10
        assert ht_total >= ht_img + ht_ker - 1e-12
        assert deg_total <= deg_img + deg_ker + 1e-10
        assert (deg_total - deg_img) <= deg_ker + 1e-10 <= vol_ker + 1e-10
        bae_sweep.append(
            {
                "bottleneck_k": k,
                "vol_total": round(vol_total, 6),
                "vol_img": round(vol_img, 6),
                "vol_ker": round(vol_ker, 6),
                "ht_total": round(ht_total, 6),
                "ht_img": round(ht_img, 6),
                "ht_ker": round(ht_ker, 6),
                "deg_total": round(deg_total, 6),
                "deg_img": round(deg_img, 6),
                "deg_ker": round(deg_ker, 6),
                "degree_loss": round(deg_total - deg_img, 6),
                "dark_fiber_bound": round(deg_ker, 6),
            }
        )

    return {
        "exact_rational_trials": exact_trials,
        "exact_rational_passes": exact_passes,
        "max_tropical_vol_slack": str(max_vol_slack),
        "min_arakelov_ht_surplus": round(min_ht_surplus, 8),
        "max_exact_deg_violation": max_deg_violation,
        "bae_bottleneck_sweep_count": len(bae_sweep),
        "bae_bottleneck_sweep": bae_sweep,
        "passed": exact_passes == exact_trials and max_deg_violation <= 1e-12,
    }


def run_experiment_b_tensor_slopes(seed: int = 20261229) -> Dict[str, object]:
    """Experiment (b): Tensor slope additivity on disjoint bilinear Q-K circuits vs non-disjoint interference."""
    # (b1) Exact-rational bilinear Q-K component tensor composition
    q_components = [
        ExactComponent("Q_head0", rank=1, volume=Fraction(17, 2), height=Fraction(1, 2)),  # slope 8
        ExactComponent("Q_head1", rank=2, volume=Fraction(11, 1), height=Fraction(2, 1)),  # slope 9/2
        ExactComponent("Q_head2", rank=1, volume=Fraction(3, 1), height=Fraction(1, 1)),   # slope 2
    ]
    k_components = [
        ExactComponent("K_head0", rank=1, volume=Fraction(13, 2), height=Fraction(1, 2)),  # slope 6
        ExactComponent("K_head1", rank=2, volume=Fraction(7, 1), height=Fraction(1, 1)),   # slope 3
        ExactComponent("K_head2", rank=1, volume=Fraction(1, 1), height=Fraction(3, 2)),   # slope -1/2
    ]
    poly_q = build_exact_hn_polygon(q_components)
    poly_k = build_exact_hn_polygon(k_components)
    qk_components = tensor_components(q_components, k_components)
    poly_qk = build_exact_hn_polygon(qk_components)

    # Exact slope additivity: mu_max(Q ⊗ K) == mu_max(Q) + mu_max(K), mu_min(Q ⊗ K) == mu_min(Q) + mu_min(K)
    assert poly_qk.mu_max == poly_q.mu_max + poly_k.mu_max
    assert poly_qk.mu_min == poly_q.mu_min + poly_k.mu_min
    assert poly_qk.is_strictly_concave

    # Exact convolution law of discrete slope measures (`TensorSlopes.lean` `Adds.law_eq`)
    law_q = slope_multiset(poly_q)
    law_k = slope_multiset(poly_k)
    law_qk = slope_multiset(poly_qk)
    assert law_qk == convolve_slope_multisets(law_q, law_k)

    # Exhaustive check over ALL 2^9 - 1 = 511 non-empty subsets Z of Q ⊗ K (including non-separable!)
    n_subsets = 0
    for mask in range(1, 1 << len(qk_components)):
        sub = [qk_components[i] for i in range(len(qk_components)) if (mask >> i) & 1]
        sub_rk = sum(c.rank for c in sub)
        sub_deg = sum(c.degree for c in sub)
        assert sub_deg <= poly_qk.eval_at_rank(sub_rk)
        assert sub_deg / Fraction(sub_rk) <= poly_q.mu_max + poly_k.mu_max
        n_subsets += 1

    # (b2) Continuous SVD / Arakelov bilinear Q-K matrix composition vs non-disjoint interference
    # Disjoint sites S = {0,1,2}, S^c = {3,4,5} embedded via Kronecker product W_Q ⊗ W_K on R^3 ⊗ R^3.
    rng = np.random.default_rng(seed + 1)
    uq, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    vq, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    uk, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    vk, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    s_q = np.array([4.0, 2.0, 1.0])
    s_k = np.array([3.0, 1.5, 0.5])
    # Log singular values act additively under Kronecker product: log(sigma_i(W_Q ⊗ W_K)) = log(s_q[a]) + log(s_k[b])!
    wq_mat = uq @ np.diag(s_q) @ vq.T
    wk_mat = uk @ np.diag(s_k) @ vk.T
    w_kron = np.kron(wq_mat, wk_mat)
    sv_kron = np.linalg.svd(w_kron, compute_uv=False)

    # Arakelov heights for rank-1 factors (zero for orthogonal unit-norm factors, plus explicit positive MDL heights)
    ht_q = [0.2, 0.3, 0.4]
    ht_k = [0.1, 0.25, 0.35]
    vol_q = [math.log(x) for x in s_q]
    vol_k = [math.log(x) for x in s_k]
    fpoly_q = float_hn_polygon([1, 1, 1], vol_q, ht_q)
    fpoly_k = float_hn_polygon([1, 1, 1], vol_k, ht_k)

    # Disjoint Kronecker tensor volumes and heights
    vol_kron = [math.log(s_q[i] * s_k[j]) for i in range(3) for j in range(3)]
    ht_kron = [ht_q[i] + ht_k[j] for i in range(3) for j in range(3)]
    fpoly_kron = float_hn_polygon([1] * 9, vol_kron, ht_kron)
    kron_sv_max_err = float(
        np.max(np.abs(np.sort(sv_kron)[::-1] - np.sort([a * b for a in s_q for b in s_k])[::-1]))
    )
    assert kron_sv_max_err < 1e-12
    assert abs(float(fpoly_kron["mu_max"]) - (float(fpoly_q["mu_max"]) + float(fpoly_k["mu_max"]))) < 1e-12

    # Non-disjoint interfering bilinear matrix contraction W_Q_shared @ W_K_shared:
    # Two rank-1 Q-heads (strengths s_q[0]=4, s_q[1]=2) and two rank-1 K-heads (s_k[0]=3, s_k[1]=1.5)
    # share latent coordinates and align constructively onto the SAME rank-1 output mode e_0 e_0^T:
    #   W_Q_shared = 4 e_0 e_0^T + 2 e_0 e_1^T,  W_K_shared = 3 e_0 e_0^T + 1.5 e_1 e_0^T
    # Notice W_Q_shared has singular value sqrt(4^2 + 2^2) vs component norms (4, 2), and
    # the contracted matrix W_interf = W_Q_shared @ W_K_shared = (4*3 + 2*1.5) e_0 e_0^T = 15 e_0 e_0^T
    # attains top singular value 15.0 > 12.0 = s_q[0] * s_k[0] at rank 1!
    w_q_shared = np.array([[s_q[0], s_q[1], 0.0], [0.0, 0.0, s_q[2]], [0.0, 0.0, 0.0]])
    w_k_shared = np.array([[s_k[0], 0.0, 0.0], [s_k[1], 0.0, 0.0], [0.0, s_k[2], 0.0]])
    w_interf = w_q_shared @ w_k_shared
    sv_interf_top = float(np.linalg.svd(w_interf, compute_uv=False)[0])
    assert abs(sv_interf_top - (s_q[0] * s_k[0] + s_q[1] * s_k[1])) < 1e-12

    disjoint_mu_max = float(fpoly_q["mu_max"]) + float(fpoly_k["mu_max"])
    # Pure volume violation even at zero height difference (log(15) - log(12) = log(1.25) > 0),
    # plus full height-adjusted violation when sharing the site pays ht_q[0] + ht_k[0] vs amortized max:
    interfering_mu_same_ht = math.log(sv_interf_top) - (ht_q[0] + ht_k[0])
    interfering_mu_shared_ht = math.log(sv_interf_top) - max(ht_q[0], ht_k[0])
    interference_excess_same_ht = interfering_mu_same_ht - disjoint_mu_max
    interference_excess_shared_ht = interfering_mu_shared_ht - disjoint_mu_max
    assert interference_excess_same_ht > 0.2
    assert interference_excess_shared_ht > 0.3

    return {
        "exact_mu_max_q": str(poly_q.mu_max),
        "exact_mu_max_k": str(poly_k.mu_max),
        "exact_mu_max_qk": str(poly_qk.mu_max),
        "exact_additivity_holds": poly_qk.mu_max == poly_q.mu_max + poly_k.mu_max,
        "exact_convolution_law_holds": law_qk == convolve_slope_multisets(law_q, law_k),
        "exhaustive_subsets_checked": n_subsets,
        "kron_sv_max_err": kron_sv_max_err,
        "disjoint_top_sv": float(s_q[0] * s_k[0]),
        "interfering_top_sv": round(sv_interf_top, 8),
        "float_disjoint_mu_max": round(disjoint_mu_max, 8),
        "float_kron_mu_max": round(float(fpoly_kron["mu_max"]), 8),
        "float_interfering_mu_same_ht": round(interfering_mu_same_ht, 8),
        "float_interfering_mu_shared_ht": round(interfering_mu_shared_ht, 8),
        "non_disjoint_excess_same_ht": round(interference_excess_same_ht, 8),
        "non_disjoint_excess_shared_ht": round(interference_excess_shared_ht, 8),
        "passed": True,
    }


def run_experiment_c_dist_at_gauge(seed: int = 20261229) -> Dict[str, object]:
    """Experiment (c): Arakelov `distAt` symmetry, tight-packing vanishing, Liouville gap, and gauge invariance."""
    rng = np.random.default_rng(seed + 2)

    # (c1) Exact prime-divisor `distAt([p], X, Y)` from `constantterm/gln` over Q^4
    # Include the canonical collision witness X = span(1,0,0,0), Y = span(1,2,0,0) at p = 2!
    d_q = 4
    x_witness = [[Fraction(1), Fraction(0), Fraction(0), Fraction(0)]]
    y_witness = [[Fraction(1), Fraction(2), Fraction(0), Fraction(0)]]
    w_res = exact_prime_dist_at(2, x_witness, y_witness, ncols=d_q)
    assert w_res["rk_dist"] == 2
    assert w_res["dist_at"] == 0  # Collide mod 2!
    assert w_res["liouville_holds"]

    exact_gauge_checks = 0
    primes = [2, 3, 5]
    for _ in range(15):
        r1 = int(rng.integers(1, 3))
        r2 = int(rng.integers(1, 3))
        bx, _ = rref_rational(rng.integers(-2, 3, size=(r1, d_q)).tolist(), ncols=d_q)
        by, _ = rref_rational(rng.integers(-2, 3, size=(r2, d_q)).tolist(), ncols=d_q)
        if not bx or not by:
            continue
        # Signed site permutation g in B_4 (exact isometry of Z^4)
        perm = rng.permutation(d_q).tolist()
        signs = rng.choice([-1, 1], size=d_q).tolist()
        gx = [[row[perm[j]] * signs[j] for j in range(d_q)] for row in bx]
        gy = [[row[perm[j]] * signs[j] for j in range(d_q)] for row in by]

        for p in primes:
            d_xy = exact_prime_dist_at(p, bx, by, ncols=d_q)
            d_yx = exact_prime_dist_at(p, by, bx, ncols=d_q)
            d_xx = exact_prime_dist_at(p, bx, bx, ncols=d_q)
            d_g = exact_prime_dist_at(p, gx, gy, ncols=d_q)
            assert d_xy["dist_at"] == d_yx["dist_at"]
            assert d_xx["dist_at"] == 0
            assert d_xy["dist_at"] == d_g["dist_at"]
            assert d_xy["liouville_holds"]
            exact_gauge_checks += 1

    # (c2) Continuous orthogonal-gauge + component-permutation invariance on BPD subspaces in R^12
    d_cont = 12
    max_orth_gauge_err = 0.0
    max_perm_gauge_err = 0.0
    max_sym_err = 0.0
    max_self_err = 0.0
    cont_trials = 30
    for _ in range(cont_trials):
        rx = int(rng.integers(1, 6))
        ry = int(rng.integers(1, 6))
        bx = rng.normal(size=(d_cont, rx))
        by = rng.normal(size=(d_cont, ry))
        q_orth, _ = np.linalg.qr(rng.normal(size=(d_cont, d_cont)))
        perm_idx = rng.permutation(d_cont)
        p_mat = np.eye(d_cont)[perm_idx]
        comp_perm_x = rng.permutation(rx)
        comp_perm_y = rng.permutation(ry)

        d_xy = continuous_dist_at(bx, by)["dist_at"]
        d_yx = continuous_dist_at(by, bx)["dist_at"]
        d_xx = continuous_dist_at(bx, bx)["dist_at"]
        d_orth = continuous_dist_at(q_orth @ bx[:, comp_perm_x], q_orth @ by[:, comp_perm_y])["dist_at"]
        d_perm = continuous_dist_at(p_mat @ bx, p_mat @ by)["dist_at"]

        max_sym_err = max(max_sym_err, abs(d_xy - d_yx))
        max_self_err = max(max_self_err, abs(d_xx))
        max_orth_gauge_err = max(max_orth_gauge_err, abs(d_xy - d_orth))
        max_perm_gauge_err = max(max_perm_gauge_err, abs(d_xy - d_perm))

    assert max_sym_err < 1e-12
    assert max_self_err < 1e-12
    assert max_orth_gauge_err < 1e-11
    assert max_perm_gauge_err < 1e-12

    return {
        "mod2_collision_witness": w_res,
        "exact_prime_gauge_checks": exact_gauge_checks,
        "continuous_trials": cont_trials,
        "max_sym_err": max_sym_err,
        "max_self_err": max_self_err,
        "max_orth_gauge_err": max_orth_gauge_err,
        "max_perm_gauge_err": max_perm_gauge_err,
        "passed": True,
    }


def run_experiment_d_isgate(seed: int = 20261229) -> Dict[str, object]:
    """Experiment (d): Exhaustive `IsGate` local circuit-edit algebra on Boolean & ternary state graphs."""
    rng = np.random.default_rng(seed + 3)

    # Boolean 5-bit circuit state space (2^5 = 32 states)
    n_bits = 5
    id_gate = make_gate_from_fn("id", n_bits, 2, [], lambda s: s)

    # CNOT on (0 -> 1), support {0, 1}
    cnot_01 = make_gate_from_fn(
        "CNOT_01", n_bits, 2, [0, 1],
        lambda s: (s[0], s[1] ^ s[0], s[2], s[3], s[4]),
    )
    # Toffoli on (2, 3 -> 4), support {2, 3, 4} (DISJOINT from {0, 1}!)
    toff_234 = make_gate_from_fn(
        "Toffoli_234", n_bits, 2, [2, 3, 4],
        lambda s: (s[0], s[1], s[2], s[3], s[4] ^ (s[2] & s[3])),
    )
    # Overlapping CNOT on (1 -> 2), support {1, 2} (OVERLAPS {0, 1} at bit 1!)
    cnot_12 = make_gate_from_fn(
        "CNOT_12", n_bits, 2, [1, 2],
        lambda s: (s[0], s[1], s[2] ^ s[1], s[3], s[4]),
    )
    # Non-involution 3-bit reversible S-box on {2, 3, 4}: cyclic permutation on (s2, s3, s4)
    # (000->001->011->010->110->111->101->100->000, Gray-code 8-cycle, so gamma != gamma^-1!)
    gray_cycle = [
        (0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0),
        (1, 1, 0), (1, 1, 1), (1, 0, 1), (1, 0, 0),
    ]
    gray_next = {gray_cycle[i]: gray_cycle[(i + 1) % 8] for i in range(8)}
    sbox_234 = make_gate_from_fn(
        "GraySBox_234", n_bits, 2, [2, 3, 4],
        lambda s: (s[0], s[1]) + gray_next[(s[2], s[3], s[4])],
    )

    # Check IsGate for base gates and their inverses (`isGate_id`, `isGate_inv`)
    for g in [id_gate, cnot_01, toff_234, cnot_12, sbox_234]:
        assert verify_is_gate(g)["is_gate"]
        assert verify_is_gate(g.inv())["is_gate"]
    assert sbox_234.mapping != sbox_234.inv().mapping  # Non-trivial inverse verified!

    # Check composition (`isGate_comp`)
    comp_disj_lr = cnot_01.compose(sbox_234)
    comp_disj_rl = sbox_234.compose(cnot_01)
    assert verify_is_gate(comp_disj_lr, frozenset({0, 1, 2, 3, 4}))["is_gate"]
    # Disjoint commutativity (`isGate_comm_disjoint`)
    assert comp_disj_lr.mapping == comp_disj_rl.mapping
    assert cnot_01.compose(toff_234).mapping == toff_234.compose(cnot_01).mapping

    # Overlapping non-commutativity witness
    overlap_commutes = cnot_01.compose(cnot_12).mapping == cnot_12.compose(cnot_01).mapping
    assert not overlap_commutes

    # Site-permutation equivariance (`isGate_conj`) across 10 random permutations of 5 sites
    conj_checks = 0
    for _ in range(10):
        perm = rng.permutation(n_bits).tolist()
        for g in [cnot_01, toff_234, sbox_234]:
            cg = g.conjugate_by_site_perm(perm)
            assert verify_is_gate(cg)["is_gate"]
            assert verify_is_gate(cg.inv())["is_gate"]
            conj_checks += 1

    # Non-Boolean ternary 3-site circuit (`{0,1,2}^3`, 27 states): modular addition gate on {0, 1} + shift on {2}
    tern_01 = make_gate_from_fn(
        "TernAdd_01", 3, 3, [0, 1],
        lambda s: (s[0], (s[1] + s[0]) % 3, s[2]),
    )
    tern_2 = make_gate_from_fn(
        "TernShift_2", 3, 3, [2],
        lambda s: (s[0], s[1], (s[2] + 1) % 3),
    )
    assert verify_is_gate(tern_01)["is_gate"]
    assert verify_is_gate(tern_01.inv())["is_gate"]
    assert verify_is_gate(tern_2)["is_gate"]
    assert verify_is_gate(tern_2.inv())["is_gate"]
    assert tern_01.compose(tern_2).mapping == tern_2.compose(tern_01).mapping

    # Bridge check: local gate permutation matrix on R^32 fixes every subspace supported on I^c = {2,3,4}
    # Construct the 32x32 permutation matrix for CNOT_01 and a subspace X spanning functions of (s2, s3, s4) only!
    states = list(product(range(2), repeat=n_bits))
    idx_of = {s: i for i, s in enumerate(states)}
    p_cnot = np.zeros((32, 32), dtype=np.float64)
    for s in states:
        p_cnot[idx_of[cnot_01(s)], idx_of[s]] = 1.0
    # Subspace X supported on I^c = {2, 3, 4}: indicator functions of the 8 values of (s2, s3, s4)
    basis_off_support = np.zeros((32, 8), dtype=np.float64)
    for i, s in enumerate(states):
        col = (s[2] << 2) | (s[3] << 1) | s[4]
        basis_off_support[i, col] = 1.0
    dist_off = continuous_dist_at(p_cnot @ basis_off_support, basis_off_support)["dist_at"]
    assert abs(dist_off) < 1e-12

    return {
        "boolean_state_space_size": 32,
        "ternary_state_space_size": 27,
        "non_involution_inverse_verified": True,
        "disjoint_gates_commute": True,
        "overlapping_gates_noncommute_witness": not overlap_commutes,
        "site_perm_conjugation_checks": conj_checks,
        "off_support_subspace_dist_at": dist_off,
        "passed": True,
    }


def run_all_experiments(seed: int = 20261229) -> Dict[str, object]:
    """Run all four deterministic CPU verification experiments and return structured receipt dict."""
    exp_a = run_experiment_a_projections(seed=seed)
    exp_b = run_experiment_b_tensor_slopes(seed=seed)
    exp_c = run_experiment_c_dist_at_gauge(seed=seed)
    exp_d = run_experiment_d_isgate(seed=seed)
    all_passed = all(e["passed"] for e in (exp_a, exp_b, exp_c, exp_d))
    return {
        "track": "bpd-hn-slopes-gln-01",
        "seed": seed,
        "device": "CPU-only (0 MiB GPU VRAM)",
        "evidence_tier": "formal_lean4_and_deterministic_cpu_synthetic_fixtures",
        "all_passed": all_passed,
        "experiment_a_projections": exp_a,
        "experiment_b_tensor_slopes": exp_b,
        "experiment_c_dist_at_gauge": exp_c,
        "experiment_d_isgate": exp_d,
    }


if __name__ == "__main__":
    receipt = run_all_experiments()
    out_path = Path(__file__).resolve().parent.parent / "receipts" / "bpd_hn_slopes_receipt.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote receipt ({receipt['all_passed']=}) to {out_path.name}")
