"""Exact rational and quantized recurrent neural circuit primitives for BPD-PKNT-GAUGE-01.

Zero external search dependencies. Uses exact `fractions.Fraction` arithmetic for
structural symmetry action, matrix inversion, determinant checks, and exact replay,
plus domain-separated BLAKE3 commitments over canonical JSON serialization.
"""

from __future__ import annotations

from fractions import Fraction
import hashlib
import json
import math
from typing import Any, Iterable, Sequence

try:
    import blake3 as _blake3
except ImportError:  # pragma: no cover
    _blake3 = None


COMMITMENT_DOMAIN_CIRCUIT = "BPD-PKNT-GAUGE-01/CIRCUIT/V1"
COMMITMENT_DOMAIN_WITNESS = "BPD-PKNT-GAUGE-01/WITNESS/V1"
COMMITMENT_DOMAIN_CERT = "BPD-PKNT-GAUGE-01/CERT/V1"


def Q(val: Any) -> Fraction:
    """Parse an exact rational from int, str ('p/q' or decimal), [p, q] pair, or Fraction.

    Rejects floats with non-finite values and booleans (since bool subclasses int in Python).
    """
    if isinstance(val, bool):
        raise ValueError("boolean is not a valid rational coefficient")
    if isinstance(val, Fraction):
        return val
    if isinstance(val, int):
        return Fraction(val, 1)
    if isinstance(val, str):
        s = val.strip()
        if not s:
            raise ValueError("empty rational string")
        return Fraction(s)
    if isinstance(val, (list, tuple)) and len(val) == 2:
        p, q = val
        if isinstance(p, bool) or isinstance(q, bool) or not isinstance(p, int) or not isinstance(q, int):
            raise ValueError("rational pair must contain ints")
        if q == 0:
            raise ValueError("zero denominator")
        return Fraction(p, q)
    if isinstance(val, float):
        if not math.isfinite(val):
            raise ValueError("non-finite float rejected")
        return Fraction(val)
    raise ValueError(f"unsupported rational encoding: {type(val).__name__}")


def q_to_json(x: Fraction) -> str:
    """Canonical rational string 'p/q' (or 'p' if q == 1)."""
    return str(x.numerator) if x.denominator == 1 else f"{x.numerator}/{x.denominator}"


def _encode_json_obj(obj: Any) -> Any:
    if isinstance(obj, Fraction):
        return q_to_json(obj)
    if isinstance(obj, dict):
        return {str(k): _encode_json_obj(v) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))}
    if isinstance(obj, (list, tuple)):
        return [_encode_json_obj(v) for v in obj]
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError("non-finite float in canonical JSON")
        return obj
    if isinstance(obj, (str, int, bool)) or obj is None:
        return obj
    raise TypeError(f"cannot canonically serialize {type(obj).__name__}")


def canonical_bytes(obj: Any) -> bytes:
    """Deterministic UTF-8 canonical JSON byte representation."""
    encoded = _encode_json_obj(obj)
    return json.dumps(encoded, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def blake3_hex(domain: str, payload: bytes) -> str:
    """Domain-separated BLAKE3-256 commitment hex digest."""
    if _blake3 is None:  # pragma: no cover
        raise RuntimeError("blake3 package is required")
    h = _blake3.blake3(derive_key_context=domain)
    h.update(payload)
    return h.hexdigest()


def sha256_hex(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def commit_circuit(circuit_dict: dict[str, Any]) -> str:
    """Canonical BLAKE3 commitment to a circuit definition (excluding any pre-attached digest)."""
    body = {k: v for k, v in circuit_dict.items() if k != "commitment_blake3"}
    return blake3_hex(COMMITMENT_DOMAIN_CIRCUIT, canonical_bytes(body))


def commit_witness(witness_dict: dict[str, Any]) -> str:
    """Canonical BLAKE3 commitment to a witness payload (excluding digest fields)."""
    body = {k: v for k, v in witness_dict.items() if k != "witness_blake3"}
    return blake3_hex(COMMITMENT_DOMAIN_WITNESS, canonical_bytes(body))


# ---------------------------------------------------------------------------
# Exact rational linear algebra
# ---------------------------------------------------------------------------

def vec_q(xs: Sequence[Any]) -> list[Fraction]:
    return [Q(x) for x in xs]


def mat_q(rows: Sequence[Sequence[Any]]) -> list[list[Fraction]]:
    return [vec_q(r) for r in rows]


def mat_shape(M: Sequence[Sequence[Any]]) -> tuple[int, int]:
    if not M:
        return (0, 0)
    cols = len(M[0])
    for r in M:
        if len(r) != cols:
            raise ValueError("ragged matrix")
    return (len(M), cols)


def eye_q(n: int) -> list[list[Fraction]]:
    return [[Fraction(1 if i == j else 0) for j in range(n)] for i in range(n)]


def mat_transpose(M: Sequence[Sequence[Fraction]]) -> list[list[Fraction]]:
    r, c = mat_shape(M)
    return [[M[i][j] for i in range(r)] for j in range(c)]


def mat_vec(M: Sequence[Sequence[Fraction]], x: Sequence[Fraction]) -> list[Fraction]:
    r, c = mat_shape(M)
    if len(x) != c:
        raise ValueError(f"mat_vec dimension mismatch: ({r},{c}) vs ({len(x)},)")
    return [sum((M[i][j] * x[j] for j in range(c)), Fraction(0)) for i in range(r)]


def mat_mul(A: Sequence[Sequence[Fraction]], B: Sequence[Sequence[Fraction]]) -> list[list[Fraction]]:
    ar, ac = mat_shape(A)
    br, bc = mat_shape(B)
    if ac != br:
        raise ValueError(f"mat_mul dimension mismatch: ({ar},{ac}) x ({br},{bc})")
    return [
        [sum((A[i][k] * B[k][j] for k in range(ac)), Fraction(0)) for j in range(bc)]
        for i in range(ar)
    ]


def vec_add(x: Sequence[Fraction], y: Sequence[Fraction]) -> list[Fraction]:
    if len(x) != len(y):
        raise ValueError("vec_add dimension mismatch")
    return [a + b for a, b in zip(x, y, strict=True)]


def vec_sub(x: Sequence[Fraction], y: Sequence[Fraction]) -> list[Fraction]:
    if len(x) != len(y):
        raise ValueError("vec_sub dimension mismatch")
    return [a - b for a, b in zip(x, y, strict=True)]


def vec_dot(x: Sequence[Fraction], y: Sequence[Fraction]) -> Fraction:
    if len(x) != len(y):
        raise ValueError("vec_dot dimension mismatch")
    return sum((a * b for a, b in zip(x, y, strict=True)), Fraction(0))


def vec_linf(x: Sequence[Fraction]) -> Fraction:
    return max((abs(v) for v in x), default=Fraction(0))


def vec_l1(x: Sequence[Fraction]) -> Fraction:
    return sum((abs(v) for v in x), Fraction(0))


def mat_linf_diff(A: Sequence[Sequence[Fraction]], B: Sequence[Sequence[Fraction]]) -> Fraction:
    if mat_shape(A) != mat_shape(B):
        raise ValueError("matrix shape mismatch in diff")
    best = Fraction(0)
    for r1, r2 in zip(A, B, strict=True):
        for a, b in zip(r1, r2, strict=True):
            d = abs(a - b)
            if d > best:
                best = d
    return best


def mat_inf_op_norm(M: Sequence[Sequence[Fraction]]) -> Fraction:
    """Induced l_inf operator norm: max_i sum_j |M_ij|."""
    return max((sum((abs(v) for v in row), Fraction(0)) for row in M), default=Fraction(0))


def mat_det_and_inv(M: Sequence[Sequence[Fraction]]) -> tuple[Fraction, list[list[Fraction]] | None]:
    """Exact Gauss-Jordan elimination returning (det, M^{-1} or None if singular)."""
    r, c = mat_shape(M)
    if r != c or r == 0:
        raise ValueError("matrix must be non-empty square")
    n = r
    aug = [list(M[i]) + [Fraction(1 if i == j else 0) for j in range(n)] for i in range(n)]
    det = Fraction(1)
    for col in range(n):
        pivot = None
        for row in range(col, n):
            if aug[row][col] != 0:
                pivot = row
                break
        if pivot is None:
            return (Fraction(0), None)
        if pivot != col:
            aug[col], aug[pivot] = aug[pivot], aug[col]
            det = -det
        pv = aug[col][col]
        det *= pv
        aug[col] = [v / pv for v in aug[col]]
        for row in range(n):
            if row != col and aug[row][col] != 0:
                factor = aug[row][col]
                aug[row] = [aug[row][j] - factor * aug[col][j] for j in range(2 * n)]
    inv = [row[n:] for row in aug]
    return (det, inv)


# ---------------------------------------------------------------------------
# Activations and exact / float evaluation for Family A: RecurrentMLPCircuit
# ---------------------------------------------------------------------------

VALID_ACTIVATIONS = ("odd_cubic", "relu", "tanh")


def eval_activation_exact(name: str, x: Fraction) -> Fraction:
    if name == "odd_cubic":
        # phi(x) = x/2 + x^3/16 : exact rational odd activation, phi(-x) = -phi(x)
        return x * Fraction(1, 2) + (x * x * x) * Fraction(1, 16)
    if name == "relu":
        return x if x > 0 else Fraction(0)
    if name == "tanh":
        # High-precision float fallback ONLY for replay comparison; exact proofs use odd_cubic/relu or interval tanh
        return Fraction(math.tanh(float(x)))
    raise ValueError(f"unknown activation: {name}")


def eval_activation_float(name: str, x: float) -> float:
    if name == "odd_cubic":
        return 0.5 * x + 0.0625 * (x * x * x)
    if name == "relu":
        return x if x > 0.0 else 0.0
    if name == "tanh":
        return math.tanh(x)
    raise ValueError(f"unknown activation: {name}")


def parse_mlp_circuit(raw: dict[str, Any]) -> dict[str, Any]:
    """Validate and parse a RecurrentMLPCircuit dictionary into exact Rationals."""
    if raw.get("family") != "recurrent_mlp_v1":
        raise ValueError(f"unsupported circuit family: {raw.get('family')}")
    d = raw["state_dim"]
    m = raw["hidden_dim"]
    din = raw["input_dim"]
    act = raw["activation"]
    if not (isinstance(d, int) and d >= 1 and isinstance(m, int) and m >= 1 and isinstance(din, int) and din >= 1):
        raise ValueError("invalid dimensions")
    if act not in VALID_ACTIVATIONS:
        raise ValueError(f"unsupported activation: {act}")
    schedule = raw["schedule"]
    if not isinstance(schedule, list) or not schedule or not all(isinstance(b, str) for b in schedule):
        raise ValueError("invalid schedule")
    blocks_raw = raw["blocks"]
    if not isinstance(blocks_raw, dict):
        raise ValueError("blocks must be dict")
    blocks: dict[str, dict[str, Any]] = {}
    for bid in set(schedule):
        if bid not in blocks_raw:
            raise ValueError(f"schedule references missing physical block '{bid}'")
    for bid, blk in blocks_raw.items():
        W_in = mat_q(blk["W_in"])
        b_in = vec_q(blk["b_in"])
        W_out = mat_q(blk["W_out"])
        b_out = vec_q(blk["b_out"])
        B_inp = mat_q(blk["B_inp"])
        alpha_res = Q(blk.get("alpha_res", 1))
        if mat_shape(W_in) != (m, d) or len(b_in) != m:
            raise ValueError(f"block '{bid}' W_in/b_in shape mismatch")
        if mat_shape(W_out) != (d, m) or len(b_out) != d:
            raise ValueError(f"block '{bid}' W_out/b_out shape mismatch")
        if mat_shape(B_inp) != (d, din):
            raise ValueError(f"block '{bid}' B_inp shape mismatch")
        blocks[bid] = {
            "W_in": W_in,
            "b_in": b_in,
            "W_out": W_out,
            "b_out": b_out,
            "B_inp": B_inp,
            "alpha_res": alpha_res,
        }
    E_in = mat_q(raw["E_in"])
    r = vec_q(raw["r"])
    rb = Q(raw["rb"])
    if mat_shape(E_in) != (d, din) or len(r) != d:
        raise ValueError("E_in or readout shape mismatch")
    return {
        "family": "recurrent_mlp_v1",
        "state_dim": d,
        "hidden_dim": m,
        "input_dim": din,
        "activation": act,
        "schedule": list(schedule),
        "blocks": blocks,
        "E_in": E_in,
        "r": r,
        "rb": rb,
    }


def serialize_mlp_circuit(parsed: dict[str, Any], include_commitment: bool = True) -> dict[str, Any]:
    """Serialize a parsed RecurrentMLPCircuit back to canonical JSON-compatible dict."""
    out: dict[str, Any] = {
        "family": parsed["family"],
        "state_dim": parsed["state_dim"],
        "hidden_dim": parsed["hidden_dim"],
        "input_dim": parsed["input_dim"],
        "activation": parsed["activation"],
        "schedule": list(parsed["schedule"]),
        "blocks": {
            bid: {
                "W_in": [[q_to_json(v) for v in row] for row in blk["W_in"]],
                "b_in": [q_to_json(v) for v in blk["b_in"]],
                "W_out": [[q_to_json(v) for v in row] for row in blk["W_out"]],
                "b_out": [q_to_json(v) for v in blk["b_out"]],
                "B_inp": [[q_to_json(v) for v in row] for row in blk["B_inp"]],
                "alpha_res": q_to_json(blk["alpha_res"]),
            }
            for bid, blk in sorted(parsed["blocks"].items())
        },
        "E_in": [[q_to_json(v) for v in row] for row in parsed["E_in"]],
        "r": [q_to_json(v) for v in parsed["r"]],
        "rb": q_to_json(parsed["rb"]),
    }
    if include_commitment:
        out["commitment_blake3"] = commit_circuit(out)
    return out


def step_mlp_exact(blk: dict[str, Any], activation: str, h: list[Fraction], u: list[Fraction]) -> list[Fraction]:
    pre = vec_add(mat_vec(blk["W_in"], h), blk["b_in"])
    hid = [eval_activation_exact(activation, z) for z in pre]
    delta = vec_add(mat_vec(blk["W_out"], hid), blk["b_out"])
    forced = mat_vec(blk["B_inp"], u)
    return [blk["alpha_res"] * hi + di + fi for hi, di, fi in zip(h, delta, forced, strict=True)]


def replay_mlp_exact(circuit: dict[str, Any], u_raw: Sequence[Any]) -> tuple[list[list[Fraction]], list[Fraction]]:
    """Exact rational forward replay across all visits in `circuit['schedule']`."""
    u = vec_q(u_raw)
    h = mat_vec(circuit["E_in"], u)
    states = [h]
    scores = [vec_dot(circuit["r"], h) + circuit["rb"]]
    for bid in circuit["schedule"]:
        h = step_mlp_exact(circuit["blocks"][bid], circuit["activation"], h, u)
        states.append(h)
        scores.append(vec_dot(circuit["r"], h) + circuit["rb"])
    return states, scores


def replay_mlp_float(circuit: dict[str, Any], u_raw: Sequence[Any]) -> tuple[list[list[float]], list[float]]:
    """Float64 forward replay (used for numerical error & latency comparison)."""
    u = [float(Q(x)) for x in u_raw]
    E_in = [[float(v) for v in row] for row in circuit["E_in"]]
    r = [float(v) for v in circuit["r"]]
    rb = float(circuit["rb"])
    act = circuit["activation"]
    h = [sum(row[j] * u[j] for j in range(len(u))) for row in E_in]
    states = [h]
    scores = [sum(r[i] * h[i] for i in range(len(h))) + rb]
    for bid in circuit["schedule"]:
        blk = circuit["blocks"][bid]
        W_in = [[float(v) for v in row] for row in blk["W_in"]]
        b_in = [float(v) for v in blk["b_in"]]
        W_out = [[float(v) for v in row] for row in blk["W_out"]]
        b_out = [float(v) for v in blk["b_out"]]
        B_inp = [[float(v) for v in row] for row in blk["B_inp"]]
        a_res = float(blk["alpha_res"])
        hid = [eval_activation_float(act, sum(W_in[i][j] * h[j] for j in range(len(h))) + b_in[i]) for i in range(len(b_in))]
        h = [
            a_res * h[i]
            + sum(W_out[i][j] * hid[j] for j in range(len(hid)))
            + b_out[i]
            + sum(B_inp[i][j] * u[j] for j in range(len(u)))
            for i in range(len(h))
        ]
        states.append(h)
        scores.append(sum(r[i] * h[i] for i in range(len(h))) + rb)
    return states, scores


def apply_monomial_and_state_gauge_to_block(
    blk: dict[str, Any],
    G_in: list[list[Fraction]],
    G_in_inv: list[list[Fraction]],
    G_out: list[list[Fraction]],
    perm: Sequence[int],
    scales: Sequence[Fraction],
) -> dict[str, Any]:
    """Transport a single MLP block by state gauges (G_in, G_out) and hidden monomial (perm, scales).

    Convention:
      h'_in = G_in h_in,  h'_out = G_out h_out
      z'_j  = scales[j] * z_{perm[j]}
      For odd activation (tanh / odd_cubic): scales[j] in {-1, +1}, so phi(z'_j) = scales[j] * phi(z_{perm[j]}),
      and W'_out[:, j] = (1 / scales[j]) * G_out W_out[:, perm[j]] = scales[j] * G_out W_out[:, perm[j]].
      For ReLU: scales[j] > 0, phi(z'_j) = scales[j] * phi(z_{perm[j]}),
      so W'_out[:, j] = (1 / scales[j]) * G_out W_out[:, perm[j]].
      Note: For residual term `alpha_res * h`, exact equivariance requires `G_out = G_in` when `alpha_res != 0`!
    """
    m = len(perm)
    d = len(G_out)
    # W_in @ G_in_inv has shape (m, d)
    W_in_rot = mat_mul(blk["W_in"], G_in_inv)
    W_in_new = [[scales[j] * W_in_rot[perm[j]][c] for c in range(d)] for j in range(m)]
    b_in_new = [scales[j] * blk["b_in"][perm[j]] for j in range(m)]
    # G_out @ W_out has shape (d, m)
    W_out_rot = mat_mul(G_out, blk["W_out"])
    W_out_new = [[(W_out_rot[r_i][perm[j]] / scales[j]) for j in range(m)] for r_i in range(d)]
    b_out_new = mat_vec(G_out, blk["b_out"])
    B_inp_new = mat_mul(G_out, blk["B_inp"])
    return {
        "W_in": W_in_new,
        "b_in": b_in_new,
        "W_out": W_out_new,
        "b_out": b_out_new,
        "B_inp": B_inp_new,
        "alpha_res": blk["alpha_res"],
    }


def apply_tied_gauge_to_mlp_circuit(
    circuit: dict[str, Any],
    G: list[list[Fraction]],
    block_monomials: dict[str, tuple[Sequence[int], Sequence[Fraction]]],
) -> dict[str, Any]:
    """Apply a consistent global state gauge G and per-physical-block monomial gauge to `circuit`."""
    det, G_inv = mat_det_and_inv(G)
    if det == 0 or G_inv is None:
        raise ValueError("state gauge G must be invertible")
    new_blocks = {}
    for bid, blk in circuit["blocks"].items():
        perm, scales = block_monomials[bid]
        new_blocks[bid] = apply_monomial_and_state_gauge_to_block(blk, G, G_inv, G, perm, scales)
    E_in_new = mat_mul(G, circuit["E_in"])
    # r' = G^{-T} r  =>  r'^T (G h) = r^T G^{-1} G h = r^T h
    r_new = mat_vec(mat_transpose(G_inv), circuit["r"])
    return {
        "family": circuit["family"],
        "state_dim": circuit["state_dim"],
        "hidden_dim": circuit["hidden_dim"],
        "input_dim": circuit["input_dim"],
        "activation": circuit["activation"],
        "schedule": list(circuit["schedule"]),
        "blocks": new_blocks,
        "E_in": E_in_new,
        "r": r_new,
        "rb": circuit["rb"],
    }


def certify_step_lipschitz_inf(blk: dict[str, Any], activation: str, state_radius: Fraction) -> Fraction:
    """Independently compute a sound upper bound L on the l_inf Lipschitz constant of `blk`
    over the closed l_inf ball ||h||_inf <= state_radius."""
    if state_radius < 0:
        raise ValueError("negative state radius")
    win_norm = mat_inf_op_norm(blk["W_in"])
    wout_norm = mat_inf_op_norm(blk["W_out"])
    if activation in ("relu", "tanh"):
        phi_lip = Fraction(1)
    elif activation == "odd_cubic":
        # phi'(z) = 1/2 + 3/16 * z^2, bounded on |z| <= ||W_in||_inf * R + ||b_in||_inf
        z_max = win_norm * state_radius + vec_linf(blk["b_in"])
        phi_lip = Fraction(1, 2) + Fraction(3, 16) * (z_max * z_max)
    else:
        raise ValueError(f"unsupported activation: {activation}")
    return abs(blk["alpha_res"]) + wout_norm * phi_lip * win_norm


def certify_step_defect_inf(
    blk_transported: dict[str, Any],
    blk_target: dict[str, Any],
    activation: str,
    state_radius: Fraction,
    input_radius: Fraction,
) -> Fraction:
    """Compute a sound upper bound eps_step on sup_{||h||_inf<=R, ||u||_inf<=U} ||F_tr(h,u) - F_tgt(h,u)||_inf."""
    d_alpha = abs(blk_transported["alpha_res"] - blk_target["alpha_res"])
    d_b_out = vec_linf(vec_sub(blk_transported["b_out"], blk_target["b_out"]))
    d_B_inp = mat_inf_op_norm([
        [a - b for a, b in zip(r1, r2, strict=True)]
        for r1, r2 in zip(blk_transported["B_inp"], blk_target["B_inp"], strict=True)
    ])
    d_W_in = mat_inf_op_norm([
        [a - b for a, b in zip(r1, r2, strict=True)]
        for r1, r2 in zip(blk_transported["W_in"], blk_target["W_in"], strict=True)
    ])
    d_b_in = vec_linf(vec_sub(blk_transported["b_in"], blk_target["b_in"]))
    d_W_out = mat_inf_op_norm([
        [a - b for a, b in zip(r1, r2, strict=True)]
        for r1, r2 in zip(blk_transported["W_out"], blk_target["W_out"], strict=True)
    ])

    z_tr_max = mat_inf_op_norm(blk_transported["W_in"]) * state_radius + vec_linf(blk_transported["b_in"])
    z_tg_max = mat_inf_op_norm(blk_target["W_in"]) * state_radius + vec_linf(blk_target["b_in"])
    z_max = max(z_tr_max, z_tg_max)
    if activation == "relu":
        phi_max = z_max
        phi_lip = Fraction(1)
    elif activation == "tanh":
        phi_max = min(Fraction(1), z_max)
        phi_lip = Fraction(1)
    elif activation == "odd_cubic":
        phi_max = z_max * Fraction(1, 2) + (z_max * z_max * z_max) * Fraction(1, 16)
        phi_lip = Fraction(1, 2) + Fraction(3, 16) * (z_max * z_max)
    else:
        raise ValueError(f"unsupported activation: {activation}")

    # ||W_out_tr phi(z_tr) - W_out_tg phi(z_tg)||_inf
    # <= ||W_out_tr - W_out_tg||_inf * phi_max + ||W_out_tg||_inf * phi_lip * (||W_in_tr - W_in_tg||_inf * R + ||b_in_tr - b_in_tg||_inf)
    mlp_err = (
        d_W_out * phi_max
        + mat_inf_op_norm(blk_target["W_out"]) * phi_lip * (d_W_in * state_radius + d_b_in)
    )
    return d_alpha * state_radius + mlp_err + d_b_out + d_B_inp * input_radius


def geometric_error_sum(L: Fraction, horizon: int) -> Fraction:
    """Exact rational sum_{j=0}^{horizon-1} L^j."""
    total = Fraction(0)
    power = Fraction(1)
    for _ in range(horizon):
        total += power
        power *= L
    return total


# ---------------------------------------------------------------------------
# Family B: PKNT III 44-Parameter Attention+MLP Cell (Exact Gauge Action)
# ---------------------------------------------------------------------------

def parse_pknt_circuit(raw: dict[str, Any]) -> dict[str, Any]:
    """Parse a PKNT III 44-parameter attention+MLP cell with explicit interface maps."""
    if raw.get("family") != "pknt3_attention_v1":
        raise ValueError(f"unsupported PKNT family: {raw.get('family')}")
    p = raw["params"]
    parsed = {
        "q": vec_q(p["q"]),
        "qb": vec_q(p["qb"]),
        "k": vec_q(p["k"]),
        "v": vec_q(p["v"]),
        "o": vec_q(p["o"]),
        "w": mat_q(p["w"]),  # shape (2, 6)
        "b": vec_q(p["b"]),  # shape (6,)
        "u": mat_q(p["u"]),  # shape (6, 2)
        "d": vec_q(p["d"]),  # shape (2,)
        "r": vec_q(p["r"]),  # shape (2,)
        "rb": vec_q(p["rb"]),  # shape (1,)
    }
    if (
        len(parsed["q"]) != 2 or len(parsed["qb"]) != 1
        or len(parsed["k"]) != 2 or len(parsed["v"]) != 2 or len(parsed["o"]) != 2
        or mat_shape(parsed["w"]) != (2, 6) or len(parsed["b"]) != 6
        or mat_shape(parsed["u"]) != (6, 2) or len(parsed["d"]) != 2
        or len(parsed["r"]) != 2 or len(parsed["rb"]) != 1
    ):
        raise ValueError("PKNT III parameter shape violation")
    E_in = mat_q(raw.get("E_in", [[1, 0], [0, 1]]))
    k_ext = vec_q(raw.get("k_ext", parsed["k"]))
    v_ext = vec_q(raw.get("v_ext", parsed["v"]))
    if mat_shape(E_in) != (2, 2) or len(k_ext) != 2 or len(v_ext) != 2:
        raise ValueError("PKNT III interface shape violation")
    horizon = raw.get("horizon", 4)
    if not isinstance(horizon, int) or horizon < 1:
        raise ValueError("invalid horizon")
    return {
        "family": "pknt3_attention_v1",
        "horizon": horizon,
        "params": parsed,
        "E_in": E_in,
        "k_ext": k_ext,
        "v_ext": v_ext,
    }


def apply_pknt_gauge(
    circuit: dict[str, Any],
    perm: Sequence[int],
    signs: Sequence[Fraction],
    alpha: Fraction,
    beta: Fraction,
    G: list[list[Fraction]],
) -> dict[str, Any]:
    """Apply exact admissible symmetry g = ((perm, signs), (alpha, beta), G) in B_6 x (Q*)^2 x GL_2(Q)."""
    if alpha == 0 or beta == 0:
        raise ValueError("attention rescalings must be nonzero")
    det, G_inv = mat_det_and_inv(G)
    if det == 0 or G_inv is None:
        raise ValueError("state gauge G must be invertible")
    G_inv_T = mat_transpose(G_inv)
    p = circuit["params"]

    q_new = [alpha * x for x in mat_vec(G_inv_T, p["q"])]
    qb_new = [alpha * p["qb"][0]]
    k_new = [x / alpha for x in mat_vec(G_inv_T, p["k"])]
    v_new = [beta * x for x in mat_vec(G_inv_T, p["v"])]
    o_new = [x / beta for x in mat_vec(G, p["o"])]
    k_ext_new = [x / alpha for x in circuit["k_ext"]]
    v_ext_new = [beta * x for x in circuit["v_ext"]]

    # w has shape (2, 6): w' = G^{-T} w (P Sigma)
    w_rot = mat_mul(G_inv_T, p["w"])
    w_new = [[signs[j] * w_rot[i][perm[j]] for j in range(6)] for i in range(2)]
    b_new = [signs[j] * p["b"][perm[j]] for j in range(6)]
    # u has shape (6, 2): u' = (P Sigma)^T u G^T
    u_rot = mat_mul(p["u"], mat_transpose(G))
    u_new = [[signs[j] * u_rot[perm[j]][i] for i in range(2)] for j in range(6)]
    d_new = mat_vec(G, p["d"])
    r_new = mat_vec(G_inv_T, p["r"])
    rb_new = list(p["rb"])
    E_in_new = mat_mul(G, circuit["E_in"])

    return {
        "family": "pknt3_attention_v1",
        "horizon": circuit["horizon"],
        "params": {
            "q": q_new, "qb": qb_new, "k": k_new, "v": v_new, "o": o_new,
            "w": w_new, "b": b_new, "u": u_new, "d": d_new, "r": r_new, "rb": rb_new,
        },
        "E_in": E_in_new,
        "k_ext": k_ext_new,
        "v_ext": v_ext_new,
    }


def serialize_pknt_circuit(parsed: dict[str, Any], include_commitment: bool = True) -> dict[str, Any]:
    p = parsed["params"]
    out: dict[str, Any] = {
        "family": parsed["family"],
        "horizon": parsed["horizon"],
        "params": {
            "q": [q_to_json(v) for v in p["q"]],
            "qb": [q_to_json(v) for v in p["qb"]],
            "k": [q_to_json(v) for v in p["k"]],
            "v": [q_to_json(v) for v in p["v"]],
            "o": [q_to_json(v) for v in p["o"]],
            "w": [[q_to_json(v) for v in row] for row in p["w"]],
            "b": [q_to_json(v) for v in p["b"]],
            "u": [[q_to_json(v) for v in row] for row in p["u"]],
            "d": [q_to_json(v) for v in p["d"]],
            "r": [q_to_json(v) for v in p["r"]],
            "rb": [q_to_json(v) for v in p["rb"]],
        },
        "E_in": [[q_to_json(v) for v in row] for row in parsed["E_in"]],
        "k_ext": [q_to_json(v) for v in parsed["k_ext"]],
        "v_ext": [q_to_json(v) for v in parsed["v_ext"]],
    }
    if include_commitment:
        out["commitment_blake3"] = commit_circuit(out)
    return out
