"""Core finite cellular sheaf, twisted 2-complex, exact-rational & weighted Hodge engine for NK-COHOMOLOGY-01.

Implements:
  - Finite oriented graphs G = (V, E) and oriented diamond 2-complexes X = (V, E, F)
  - Centipede Quad Prism P_{R+1} x C_4 (4(R+1) vertices, 8R+4 edges, 4R walls, R+1 quads)
  - Exact rational (fractions.Fraction) coboundaries delta0, delta1, linear solvability, and Hodge projection
  - Weighted SPD discrete Hodge decomposition (1-skeleton 2-way & flat 2-complex 3-way)
  - Anchored least-squares reconstruction, spectral gap sigma_min(delta0_anc), and Loewner (1 +/- a) audits
  - Partial-support subcomplex restriction X_supp with explicit UNDECIDABLE_ACYCLIC classification
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Callable, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Exact Rational Linear Algebra (Zero Floating-Point Rounding Error)
# ---------------------------------------------------------------------------

def frac_mat(rows: Sequence[Sequence[int | Fraction]]) -> list[list[Fraction]]:
    return [[Fraction(x) for x in row] for row in rows]


def frac_vec(vals: Sequence[int | Fraction]) -> list[Fraction]:
    return [Fraction(x) for x in vals]


def frac_matvec(A: list[list[Fraction]], x: list[Fraction]) -> list[Fraction]:
    return [sum((a * b for a, b in zip(row, x)), Fraction(0)) for row in A]


def frac_transpose(A: list[list[Fraction]]) -> list[list[Fraction]]:
    if not A:
        return []
    m, n = len(A), len(A[0])
    return [[A[i][j] for i in range(m)] for j in range(n)]


def frac_matmul(A: list[list[Fraction]], B: list[list[Fraction]]) -> list[list[Fraction]]:
    if not A or not B:
        return []
    m, k, n = len(A), len(A[0]), len(B[0])
    assert k == len(B)
    return [
        [sum((A[i][p] * B[p][j] for p in range(k)), Fraction(0)) for j in range(n)]
        for i in range(m)
    ]


def frac_dot(x: list[Fraction], y: list[Fraction]) -> Fraction:
    return sum((a * b for a, b in zip(x, y)), Fraction(0))


def frac_solve_linear(A: list[list[Fraction]], b: list[Fraction]) -> tuple[bool, list[Fraction] | None]:
    """Exact Gaussian elimination over Q: returns (solvable, particular_solution)."""
    m = len(A)
    n = len(A[0]) if m > 0 else 0
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    pivots: list[tuple[int, int]] = []
    r = 0
    for c in range(n):
        piv = None
        for i in range(r, m):
            if M[i][c] != 0:
                piv = i
                break
        if piv is None:
            continue
        M[r], M[piv] = M[piv], M[r]
        pv = M[r][c]
        M[r] = [v / pv for v in M[r]]
        for i in range(m):
            if i != r and M[i][c] != 0:
                fac = M[i][c]
                M[i] = [M[i][j] - fac * M[r][j] for j in range(n + 1)]
        pivots.append((r, c))
        r += 1
        if r == m:
            break
    for i in range(r, m):
        if M[i][n] != 0:
            return False, None
    x = [Fraction(0)] * n
    for pr, pc in pivots:
        x[pc] = M[pr][n]
    return True, x


def frac_hodge_split(
    D0: list[list[Fraction]],
    omega: list[Fraction],
    W1: list[list[Fraction]] | None = None,
) -> dict[str, Any]:
    """Exact rational 1-skeleton Hodge split: omega = D0 b* + omega_harm with D0^T W1 omega_harm = 0."""
    m = len(D0)
    n = len(D0[0])
    if W1 is None:
        W1 = [[Fraction(1 if i == j else 0) for j in range(m)] for i in range(m)]
    D0T = frac_transpose(D0)
    D0T_W1 = frac_matmul(D0T, W1)
    L = frac_matmul(D0T_W1, D0)
    rhs = frac_matvec(D0T_W1, omega)
    ok, b_star = frac_solve_linear(L, rhs)
    assert ok and b_star is not None, "Normal equations L b* = D0^T W1 omega must always be consistent."
    exact_part = frac_matvec(D0, b_star)
    harm_part = [w - e for w, e in zip(omega, exact_part)]
    orth_res = frac_matvec(D0T_W1, harm_part)
    assert all(v == 0 for v in orth_res), f"Exact Hodge orthogonality failed: {orth_res}"

    w_norm2 = frac_dot(omega, frac_matvec(W1, omega))
    ex_norm2 = frac_dot(exact_part, frac_matvec(W1, exact_part))
    hm_norm2 = frac_dot(harm_part, frac_matvec(W1, harm_part))
    assert w_norm2 == ex_norm2 + hm_norm2, "Exact Pythagoras failed!"
    eta_obs = (hm_norm2 / w_norm2) if w_norm2 != 0 else Fraction(0)
    return {
        "b_star": b_star,
        "exact_part": exact_part,
        "harm_part": harm_part,
        "omega_norm2": w_norm2,
        "exact_norm2": ex_norm2,
        "harm_norm2": hm_norm2,
        "eta_obs": eta_obs,
        "is_coboundary": all(v == 0 for v in harm_part),
    }


# ---------------------------------------------------------------------------
# Centipede Graph & Quad Prism P_{R+1} x C_4 Builder
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class OrientedSquare:
    name: str
    kind: str  # "quad" or "wall"
    v0: int
    v1: int
    v2: int
    v3: int
    e1: int
    e2: int
    e3: int
    e4: int


@dataclass
class CentipedeComplex:
    n_vertices: int
    vertex_names: list[str]
    edges: list[tuple[int, int]]  # (src, tgt)
    edge_names: list[str]
    edge_kinds: list[str]         # "flip", "rew", "visit", etc.
    squares: list[OrientedSquare]
    n_slices: int = 0

    def connected_components_and_betti1(
        self,
        active_vertices: Sequence[int] | None = None,
        active_edges: Sequence[int] | None = None,
    ) -> dict[str, int]:
        vset = set(range(self.n_vertices) if active_vertices is None else active_vertices)
        eset = [
            ei for ei in (range(len(self.edges)) if active_edges is None else active_edges)
            if self.edges[ei][0] in vset and self.edges[ei][1] in vset
        ]
        adj: dict[int, list[int]] = {v: [] for v in vset}
        for ei in eset:
            u, w = self.edges[ei]
            adj[u].append(w)
            adj[w].append(u)
        seen: set[int] = set()
        comps = 0
        for v in vset:
            if v not in seen:
                comps += 1
                stack = [v]
                seen.add(v)
                while stack:
                    cur = stack.pop()
                    for nb in adj[cur]:
                        if nb not in seen:
                            seen.add(nb)
                            stack.append(nb)
        nv = len(vset)
        ne = len(eset)
        b1 = ne - nv + comps if nv > 0 else 0
        return {"n_vertices": nv, "n_edges": ne, "b0": comps, "beta1": b1}


def build_centipede_prism(n_slices: int) -> CentipedeComplex:
    """Build Centipede Quad Prism P_{R+1} x C_4 (R = n_slices >= 1, R+1 visits).

    Vertices: (r, i) -> 4*r + i, i in {0: orig_sat, 1: orig_unsat, 2: rew_unsat, 3: rew_sat}.
    Quad edges at visit r (4*(R+1) edges):
      k=0 (flip): (r,0)->(r,1)
      k=1 (rew):  (r,1)->(r,2)
      k=2 (flip): (r,3)->(r,2)
      k=3 (rew):  (r,0)->(r,3)
    Visit edges at slice r (4*R edges):
      i=0..3: (r,i)->(r+1,i)
    """
    play_names = ["orig_sat", "orig_unsat", "rew_unsat", "rew_sat"]
    quad_pairs = [(0, 1, "flip"), (1, 2, "rew"), (3, 2, "flip"), (0, 3, "rew")]
    n_visits = n_slices + 1
    vertex_names = [f"v{r}_{play_names[i]}" for r in range(n_visits) for i in range(4)]

    edges: list[tuple[int, int]] = []
    edge_names: list[str] = []
    edge_kinds: list[str] = []
    quad_idx: dict[tuple[int, int], int] = {}
    visit_idx: dict[tuple[int, int], int] = {}

    for r in range(n_visits):
        for k, (i0, i1, kind) in enumerate(quad_pairs):
            eid = len(edges)
            quad_idx[(r, k)] = eid
            edges.append((4 * r + i0, 4 * r + i1))
            edge_names.append(f"q_v{r}_e{k}_{kind}")
            edge_kinds.append(kind)

    for r in range(n_slices):
        for i in range(4):
            eid = len(edges)
            visit_idx[(r, i)] = eid
            edges.append((4 * r + i, 4 * (r + 1) + i))
            edge_names.append(f"vis_r{r}_p{i}")
            edge_kinds.append("visit")

    squares: list[OrientedSquare] = []
    for r in range(n_visits):
        squares.append(OrientedSquare(
            name=f"Q_{r}",
            kind="quad",
            v0=4 * r + 0, v1=4 * r + 1, v2=4 * r + 2, v3=4 * r + 3,
            e1=quad_idx[(r, 0)], e2=quad_idx[(r, 1)],
            e3=quad_idx[(r, 2)], e4=quad_idx[(r, 3)],
        ))
    for r in range(n_slices):
        for k, (i0, i1, kind) in enumerate(quad_pairs):
            squares.append(OrientedSquare(
                name=f"W_{r}_{k}_{kind}",
                kind="wall",
                v0=4 * r + i0, v1=4 * r + i1,
                v2=4 * (r + 1) + i1, v3=4 * (r + 1) + i0,
                e1=quad_idx[(r, k)], e2=visit_idx[(r, i1)],
                e3=quad_idx[(r + 1, k)], e4=visit_idx[(r, i0)],
            ))

    return CentipedeComplex(
        n_vertices=4 * n_visits,
        vertex_names=vertex_names,
        edges=edges,
        edge_names=edge_names,
        edge_kinds=edge_kinds,
        squares=squares,
        n_slices=n_slices,
    )


def build_single_visit_chain(n_visits: int) -> CentipedeComplex:
    """Build unbranched single-play visit chain P_{n_visits} (tree, beta1 = 0)."""
    vertex_names = [f"v{r}" for r in range(n_visits)]
    edges = [(r, r + 1) for r in range(n_visits - 1)]
    edge_names = [f"vis_{r}_to_{r+1}" for r in range(n_visits - 1)]
    edge_kinds = ["visit"] * (n_visits - 1)
    return CentipedeComplex(
        n_vertices=n_visits,
        vertex_names=vertex_names,
        edges=edges,
        edge_names=edge_names,
        edge_kinds=edge_kinds,
        squares=[],
        n_slices=n_visits - 1,
    )


# ---------------------------------------------------------------------------
# Float64 Weighted Cochain, Discrete Hodge & Loewner Engine
# ---------------------------------------------------------------------------

def assemble_delta0(
    cplx: CentipedeComplex,
    T_edges: Sequence[np.ndarray],
    rho_tgt_edges: Sequence[np.ndarray] | None = None,
) -> np.ndarray:
    """Assemble matrix D0 of shape (E*d, V*d) for (delta0 s)(e) = rho_tgt_e s(tgt) - T_e s(src)."""
    d = T_edges[0].shape[0]
    nV = cplx.n_vertices
    nE = len(cplx.edges)
    D0 = np.zeros((nE * d, nV * d), dtype=np.float64)
    for ei, (u, w) in enumerate(cplx.edges):
        R_tgt = np.eye(d, dtype=np.float64) if rho_tgt_edges is None else rho_tgt_edges[ei]
        D0[ei * d:(ei + 1) * d, w * d:(w + 1) * d] += R_tgt
        D0[ei * d:(ei + 1) * d, u * d:(u + 1) * d] -= T_edges[ei]
    return D0


def assemble_delta1(
    cplx: CentipedeComplex,
    T_edges: Sequence[np.ndarray],
    squares: Sequence[OrientedSquare] | None = None,
) -> np.ndarray:
    """Assemble matrix D1 of shape (F*d, E*d) for (delta1 omega)(f) = [w(e2)+T2 w(e1)] - [w(e3)+T3 w(e4)]."""
    sq_list = cplx.squares if squares is None else list(squares)
    d = T_edges[0].shape[0]
    nE = len(cplx.edges)
    nF = len(sq_list)
    D1 = np.zeros((nF * d, nE * d), dtype=np.float64)
    I_d = np.eye(d, dtype=np.float64)
    for fi, sq in enumerate(sq_list):
        rs = slice(fi * d, (fi + 1) * d)
        D1[rs, sq.e2 * d:(sq.e2 + 1) * d] += I_d
        D1[rs, sq.e1 * d:(sq.e1 + 1) * d] += T_edges[sq.e2]
        D1[rs, sq.e3 * d:(sq.e3 + 1) * d] -= I_d
        D1[rs, sq.e4 * d:(sq.e4 + 1) * d] -= T_edges[sq.e3]
    return D1


def weighted_norm2(x: np.ndarray, W: np.ndarray) -> float:
    return float(x @ (W @ x))


def hodge_decompose_1skeleton(
    D0: np.ndarray,
    omega: np.ndarray,
    W0: np.ndarray | None = None,
    W1: np.ndarray | None = None,
) -> dict[str, Any]:
    """Exact SPD-weighted 1-skeleton Hodge decomposition: omega = D0 b* + omega_harm."""
    m, n = D0.shape
    if W0 is None:
        W0 = np.eye(n, dtype=np.float64)
    if W1 is None:
        W1 = np.eye(m, dtype=np.float64)
    # Solve in W1-whitened / W0-whitened coordinates for maximum numerical accuracy
    L1 = np.linalg.cholesky(W1)
    L0 = np.linalg.cholesky(W0)
    # D0_hat = L1^T D0 L0^{-T}, omega_hat = L1^T omega
    L0_invT = np.linalg.solve(L0.T, np.eye(n, dtype=np.float64))
    D0_hat = L1.T @ D0 @ L0_invT
    omega_hat = L1.T @ omega
    b_hat, *_ = np.linalg.lstsq(D0_hat, omega_hat, rcond=1e-12)
    b_star = L0_invT @ b_hat
    exact_part = D0 @ b_star
    harm_part = omega - exact_part

    w_norm2 = weighted_norm2(omega, W1)
    ex_norm2 = weighted_norm2(exact_part, W1)
    hm_norm2 = weighted_norm2(harm_part, W1)
    orth_err = float(np.linalg.norm(D0.T @ (W1 @ harm_part)))
    eta_obs = (hm_norm2 / w_norm2) if w_norm2 > 1e-24 else 0.0
    return {
        "b_star": b_star,
        "exact_part": exact_part,
        "harm_part": harm_part,
        "omega_norm": float(np.sqrt(max(0.0, w_norm2))),
        "exact_norm": float(np.sqrt(max(0.0, ex_norm2))),
        "harm_norm": float(np.sqrt(max(0.0, hm_norm2))),
        "omega_norm2": w_norm2,
        "exact_norm2": ex_norm2,
        "harm_norm2": hm_norm2,
        "pythagoras_abs_err": abs(w_norm2 - (ex_norm2 + hm_norm2)),
        "orthogonality_err": orth_err,
        "eta_obs": eta_obs,
    }


def hodge_decompose_2complex(
    D0: np.ndarray,
    D1: np.ndarray,
    omega: np.ndarray,
    W0: np.ndarray | None = None,
    W1: np.ndarray | None = None,
    W2: np.ndarray | None = None,
) -> dict[str, Any]:
    """Full 3-way SPD-weighted Hodge split on a flat 2-complex (D1 @ D0 == 0):
    omega = exact (im D0) + topological_harmonic (ker D0* cap ker D1) + coexact (im D1*)."""
    m, n = D0.shape
    f_dim = D1.shape[0]
    if W0 is None:
        W0 = np.eye(n, dtype=np.float64)
    if W1 is None:
        W1 = np.eye(m, dtype=np.float64)
    if W2 is None:
        W2 = np.eye(f_dim, dtype=np.float64)

    flat_err = float(np.max(np.abs(D1 @ D0))) if f_dim > 0 else 0.0
    h1 = hodge_decompose_1skeleton(D0, omega, W0=W0, W1=W1)
    if f_dim == 0:
        return {
            **h1,
            "flatness_err": flat_err,
            "top_harm_part": h1["harm_part"],
            "coexact_part": np.zeros_like(omega),
            "top_harm_norm2": h1["harm_norm2"],
            "coexact_norm2": 0.0,
            "eta_top": h1["eta_obs"],
            "eta_curv": 0.0,
        }

    # D1* = W1^{-1} D1^T W2. Project harm_part onto im(D1*) in W1 inner product:
    # min_k || L1^T (harm_part - D1* k) ||_2^2
    L1 = np.linalg.cholesky(W1)
    D1_star = np.linalg.solve(W1, D1.T @ W2)
    A_coex = L1.T @ D1_star
    rhs = L1.T @ h1["harm_part"]
    kappa, *_ = np.linalg.lstsq(A_coex, rhs, rcond=1e-12)
    coexact_part = D1_star @ kappa
    top_harm_part = h1["harm_part"] - coexact_part

    top_norm2 = weighted_norm2(top_harm_part, W1)
    coex_norm2 = weighted_norm2(coexact_part, W1)
    w_norm2 = h1["omega_norm2"]
    return {
        **h1,
        "flatness_err": flat_err,
        "top_harm_part": top_harm_part,
        "coexact_part": coexact_part,
        "top_harm_norm2": top_norm2,
        "coexact_norm2": coex_norm2,
        "top_harm_norm": float(np.sqrt(max(0.0, top_norm2))),
        "coexact_norm": float(np.sqrt(max(0.0, coex_norm2))),
        "eta_top": (top_norm2 / w_norm2) if w_norm2 > 1e-24 else 0.0,
        "eta_curv": (coex_norm2 / w_norm2) if w_norm2 > 1e-24 else 0.0,
        "three_way_pythagoras_err": abs(w_norm2 - (h1["exact_norm2"] + top_norm2 + coex_norm2)),
        "top_in_ker_D1_err": float(np.linalg.norm(D1 @ top_harm_part)),
    }


def solve_anchored_gluing(
    D0: np.ndarray,
    omega: np.ndarray,
    anchor_indices: Sequence[int],
    y_anc: np.ndarray,
    d: int,
    W0: np.ndarray | None = None,
    W1: np.ndarray | None = None,
    W_anc: np.ndarray | None = None,
) -> dict[str, Any]:
    """Solve anchored least-squares gluing min_s (||D0 s - omega||_{W1}^2 + ||R_anc s - y_anc||_{W_anc}^2)."""
    m, n = D0.shape
    a_dim = len(anchor_indices) * d
    if W0 is None:
        W0 = np.eye(n, dtype=np.float64)
    if W1 is None:
        W1 = np.eye(m, dtype=np.float64)
    if W_anc is None:
        W_anc = np.eye(a_dim, dtype=np.float64)

    R_anc = np.zeros((a_dim, n), dtype=np.float64)
    for k, vi in enumerate(anchor_indices):
        R_anc[k * d:(k + 1) * d, vi * d:(vi + 1) * d] = np.eye(d, dtype=np.float64)

    L0 = np.linalg.cholesky(W0)
    L1 = np.linalg.cholesky(W1)
    La = np.linalg.cholesky(W_anc)
    L0_invT = np.linalg.solve(L0.T, np.eye(n, dtype=np.float64))

    A_hat = np.vstack([L1.T @ D0 @ L0_invT, La.T @ R_anc @ L0_invT])
    rhs_hat = np.concatenate([L1.T @ omega, La.T @ y_anc])
    svals = np.linalg.svd(A_hat, compute_uv=False)
    sigma_min = float(svals[-1]) if len(svals) > 0 else 0.0
    s_hat, *_ = np.linalg.lstsq(A_hat, rhs_hat, rcond=1e-12)
    s_star = L0_invT @ s_hat

    edge_res = D0 @ s_star - omega
    anc_res = R_anc @ s_star - y_anc
    edge_res_norm = float(np.sqrt(max(0.0, weighted_norm2(edge_res, W1))))
    anc_res_norm = float(np.sqrt(max(0.0, weighted_norm2(anc_res, W_anc))))
    tot_res_norm = float(np.sqrt(edge_res_norm ** 2 + anc_res_norm ** 2))
    return {
        "s_star": s_star,
        "sigma_min_anc": sigma_min,
        "edge_res_norm": edge_res_norm,
        "anc_res_norm": anc_res_norm,
        "tot_res_norm": tot_res_norm,
    }


def evaluate_supported_subcomplex(
    cplx: CentipedeComplex,
    T_edges: Sequence[np.ndarray],
    omega_full: np.ndarray,
    supported_vertex_mask: Sequence[bool],
    d: int = 1,
) -> dict[str, Any]:
    """Restrict a Centipede complex strictly to supported vertices/edges X_supp.

    Tags acyclic supported subgraphs (beta1 == 0 with invertible edge transports) explicitly as
    'UNDECIDABLE_ACYCLIC' so they are NEVER misreported as 'consistent' (Theorem T7 / Prediction P5).
    """
    active_v = [v for v, ok in enumerate(supported_vertex_mask) if ok]
    v_map = {v: i for i, v in enumerate(active_v)}
    active_e = [
        ei for ei, (u, w) in enumerate(cplx.edges)
        if supported_vertex_mask[u] and supported_vertex_mask[w]
    ]
    topo = cplx.connected_components_and_betti1(active_v, active_e)
    if len(active_e) == 0:
        return {
            "status": "ABSTAIN_NO_SUPPORTED_EDGES",
            "topology": topo,
            "harm_norm": None,
            "eta_obs": None,
        }
    sub_edges = [(v_map[cplx.edges[ei][0]], v_map[cplx.edges[ei][1]]) for ei in active_e]
    sub_cplx = CentipedeComplex(
        n_vertices=len(active_v),
        vertex_names=[cplx.vertex_names[v] for v in active_v],
        edges=sub_edges,
        edge_names=[cplx.edge_names[ei] for ei in active_e],
        edge_kinds=[cplx.edge_kinds[ei] for ei in active_e],
        squares=[],
    )
    sub_T = [T_edges[ei] for ei in active_e]
    sub_omega = np.concatenate([omega_full[ei * d:(ei + 1) * d] for ei in active_e])
    D0 = assemble_delta0(sub_cplx, sub_T)
    h = hodge_decompose_1skeleton(D0, sub_omega)
    all_invertible = all(abs(np.linalg.det(T)) > 1e-9 for T in sub_T)
    if topo["beta1"] == 0 and all_invertible:
        status = "UNDECIDABLE_ACYCLIC"
    elif h["harm_norm"] <= 1e-10:
        status = "COHOMOLOGICALLY_GLUABLE_ON_XSUPP"
    else:
        status = "OBSTRUCTED_ON_XSUPP"
    return {
        "status": status,
        "topology": topo,
        "harm_norm": h["harm_norm"],
        "omega_norm": h["omega_norm"],
        "eta_obs": h["eta_obs"],
    }
