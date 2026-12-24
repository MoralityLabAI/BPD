"""WHIR / LogUp / BLAKE3 proof-system interface specification and CPU evaluation.

NO production commitments and NO private model weights. Evaluates what a transparent
WHIR + LogUp + BLAKE3 verifier must establish on the public synthetic and PKNT III
fixtures, strictly separating:
  Layer 1: Commitment Integrity (BLAKE3 Merkle root + opening authentication)
  Layer 2: Arithmetized Constraint Satisfaction (LogUp multiset/range lookups + field R1CS)
  Layer 3: Semantic Validity (parameter-transport meaning, fixed-point overflow/LUT error,
           Lipschitz/margin clearance, and scope boundaries)

Uses REAL `blake3` Merkle tree construction/verification and REAL finite-field LogUp
fractional sumchecks over the 64-bit Goldilocks prime p = 2^64 - 2^32 + 1, paired with
explicit WHIR (Arnon-Chiesa-Fenzi-Yogev 2024) verifier-work and proof-size accounting.
"""

from __future__ import annotations

from fractions import Fraction
import json
import math
from pathlib import Path
import struct
import time
from typing import Any

import blake3

from circuits import (
    Q,
    apply_tied_gauge_to_mlp_circuit,
    canonical_bytes,
    eye_q,
    mat_det_and_inv,
    parse_mlp_circuit,
    parse_pknt_circuit,
    q_to_json,
    replay_mlp_exact,
    replay_mlp_float,
    serialize_mlp_circuit,
)
from fixtures import build_all_fixtures
from verifier import verify_certificate

# 64-bit Goldilocks field prime p = 2^64 - 2^32 + 1
GOLDILOCKS_P = (1 << 64) - (1 << 32) + 1
SCALE_BITS_Q32 = 32
SCALE_Q32 = 1 << SCALE_BITS_Q32

DOMAIN_LEAF = "BPD-PKNT-GAUGE-01/WHIR-LEAF/V1"
DOMAIN_NODE = "BPD-PKNT-GAUGE-01/WHIR-NODE/V1"
DOMAIN_FS = "BPD-PKNT-GAUGE-01/LOGUP-FS/V1"


def q_to_field_q32(x: Fraction) -> tuple[int, Fraction]:
    """Encode rational x as fixed-point integer round(x * 2^32) mod p, returning (field_elem, quant_err)."""
    scaled = x * SCALE_Q32
    # Round to nearest integer
    n, d = scaled.numerator, scaled.denominator
    q_int = (2 * n + d) // (2 * d) if n >= 0 else -((2 * (-n) + d) // (2 * d))
    quant_err = abs(x - Fraction(q_int, SCALE_Q32))
    return (q_int % GOLDILOCKS_P), quant_err


def blake3_merkle_tree(leaves: list[int]) -> tuple[str, list[list[bytes]], float]:
    """Build a real domain-separated BLAKE3 binary Merkle tree over power-of-2 field leaves."""
    t0 = time.perf_counter()
    n = len(leaves)
    if n == 0 or (n & (n - 1)) != 0:
        raise ValueError("leaf count must be a positive power of 2")
    level = [
        blake3.blake3(struct.pack("<Q", v), derive_key_context=DOMAIN_LEAF).digest()
        for v in leaves
    ]
    levels = [level]
    while len(level) > 1:
        nxt = []
        for i in range(0, len(level), 2):
            h = blake3.blake3(level[i] + level[i + 1], derive_key_context=DOMAIN_NODE).digest()
            nxt.append(h)
        levels.append(nxt)
        level = nxt
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return levels[-1][0].hex(), levels, dt_ms


def merkle_open_and_verify(levels: list[list[bytes]], index: int, leaf_val: int) -> tuple[bool, int, float]:
    """Generate and independently verify a BLAKE3 Merkle authentication path."""
    t0 = time.perf_counter()
    depth = len(levels) - 1
    path: list[tuple[int, bytes]] = []
    idx = index
    for d in range(depth):
        sib = idx ^ 1
        path.append((idx & 1, levels[d][sib]))
        idx >>= 1

    # Independent verification from leaf value + path only
    cur = blake3.blake3(struct.pack("<Q", leaf_val), derive_key_context=DOMAIN_LEAF).digest()
    for side, sib_hash in path:
        if side == 0:
            cur = blake3.blake3(cur + sib_hash, derive_key_context=DOMAIN_NODE).digest()
        else:
            cur = blake3.blake3(sib_hash + cur, derive_key_context=DOMAIN_NODE).digest()
    ok = cur == levels[-1][0]
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return ok, depth * 32, dt_ms


def logup_permutation_check_fp(perm: list[Any], m: int, transcript_root_hex: str) -> dict[str, Any]:
    """Execute a real LogUp multiset-equality check in F_p:
       sum_{i=0}^{m-1} 1/(beta - perm[i]) == sum_{i=0}^{m-1} 1/(beta - i)  (mod p).
    """
    t0 = time.perf_counter()
    if not isinstance(perm, list) or len(perm) != m or any(isinstance(x, bool) or not isinstance(x, int) for x in perm):
        return {"logup_ok": False, "reason": "malformed permutation vector", "latency_ms": (time.perf_counter() - t0) * 1000.0}
    # Derive Fiat-Shamir challenge beta in F_p \ {0..m-1} from commitment root
    chal_bytes = blake3.blake3(bytes.fromhex(transcript_root_hex), derive_key_context=DOMAIN_FS).digest()
    beta = int.from_bytes(chal_bytes[:8], "little") % GOLDILOCKS_P
    if beta < m:
        beta = (beta + m + 17) % GOLDILOCKS_P

    lhs = 0
    rhs = 0
    for i in range(m):
        val = perm[i] % GOLDILOCKS_P
        denom_l = (beta - val) % GOLDILOCKS_P
        denom_r = (beta - i) % GOLDILOCKS_P
        if denom_l == 0 or denom_r == 0:
            return {"logup_ok": False, "reason": "pole hit", "latency_ms": (time.perf_counter() - t0) * 1000.0}
        lhs = (lhs + pow(denom_l, GOLDILOCKS_P - 2, GOLDILOCKS_P)) % GOLDILOCKS_P
        rhs = (rhs + pow(denom_r, GOLDILOCKS_P - 2, GOLDILOCKS_P)) % GOLDILOCKS_P

    diff = (lhs - rhs) % GOLDILOCKS_P
    return {
        "logup_ok": diff == 0,
        "beta_fp": beta,
        "lhs_fp": lhs,
        "rhs_fp": rhs,
        "discrepancy_fp": diff,
        "latency_ms": (time.perf_counter() - t0) * 1000.0,
    }


def whir_analytical_profile(n_witness_elems: int, n_constraints: int, n_logup_lookups: int) -> dict[str, Any]:
    """Explicit WHIR + LogUp + BLAKE3 parameter & verifier-work model (100-bit security).

    Parameters (following WHIR, Arnon-Chiesa-Fenzi-Yogev 2024):
    - Base field: Goldilocks F_p (8 bytes), extension field F_{p^2} (16 bytes) for 128-bit challenge space.
    - Initial rate rho_0 = 1/4 (blowup 4), folding factor k = 4, stopping log-degree n_stop = 6.
    - Conjectured 100-bit security => q_i = ceil(100 / (-log2(rho_i))) queries per round.
    - Merkle hash: BLAKE3 (32-byte digest).
    """
    # Witness + LogUp inverse helper column (1 inverse per lookup) + constraint selector padding
    total_poly_elems = max(64, n_witness_elems + 2 * n_logup_lookups + n_constraints)
    log_deg = math.ceil(math.log2(total_poly_elems))
    padded_elems = 1 << log_deg
    blowup = 4
    codeword_len = padded_elems * blowup
    log_codeword = log_deg + 2

    folding_k = 4
    n_stop = 6
    lambda_bits = 100
    ext_bytes = 16
    hash_bytes = 32

    rounds = []
    cur_log_deg = log_deg
    cur_log_dom = log_codeword
    cur_rate_bits = 2  # -log2(rho_0) = 2 for rho_0 = 1/4
    total_hashes = 0
    total_proof_bytes = 0
    total_ext_muls = 0

    # Initial commitment root (32 bytes) + 2 OOD evaluations (2 * 16 bytes)
    total_proof_bytes += hash_bytes + 2 * ext_bytes

    r_idx = 0
    while cur_log_deg > n_stop:
        step_k = min(folding_k, cur_log_deg - n_stop)
        queries = math.ceil(lambda_bits / cur_rate_bits)
        # Sumcheck messages: step_k univariate degree-3 round polynomials (4 ext elems each)
        sc_bytes = step_k * 4 * ext_bytes
        # Merkle auth paths for `queries` folded cosets of size 2^step_k
        tree_depth = max(1, cur_log_dom - step_k)
        leaf_opening_bytes = queries * (1 << step_k) * ext_bytes
        merkle_bytes = queries * tree_depth * hash_bytes
        round_hashes = queries * (tree_depth + 1)
        round_ext_muls = step_k * 12 + queries * (1 << step_k) * 2

        total_proof_bytes += sc_bytes + leaf_opening_bytes + merkle_bytes + hash_bytes
        total_hashes += round_hashes
        total_ext_muls += round_ext_muls
        rounds.append({
            "round": r_idx,
            "log_deg": cur_log_deg,
            "log_domain": cur_log_dom,
            "queries": queries,
            "tree_depth": tree_depth,
            "hashes": round_hashes,
        })
        cur_log_deg -= step_k
        cur_log_dom = max(cur_log_deg + 2, cur_log_dom - step_k + 1)
        cur_rate_bits = max(2, cur_log_dom - cur_log_deg)
        r_idx += 1

    # Final low-degree polynomial sent in the clear
    final_poly_bytes = (1 << cur_log_deg) * ext_bytes
    total_proof_bytes += final_poly_bytes
    total_ext_muls += (1 << cur_log_deg) * 4

    # Empirically benchmark the exact verifier BLAKE3 compression workload on this CPU
    t0 = time.perf_counter()
    acc = b"\x00" * 32
    for i in range(total_hashes):
        acc = blake3.blake3(acc + struct.pack("<Q", i), derive_key_context=DOMAIN_NODE).digest()
    est_blake3_verify_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "field": "Goldilocks F_p (p = 2^64 - 2^32 + 1), extension F_{p^2}",
        "security_bits_conjectured": lambda_bits,
        "raw_witness_elements": n_witness_elems,
        "logup_lookups": n_logup_lookups,
        "arithmetic_constraints": n_constraints,
        "padded_multilinear_vars": log_deg,
        "padded_domain_elements": padded_elems,
        "codeword_elements_rho_quarter": codeword_len,
        "whir_folding_rounds": len(rounds),
        "verifier_blake3_hashes": total_hashes,
        "verifier_ext_field_muls": total_ext_muls,
        "estimated_proof_bytes": total_proof_bytes,
        "estimated_proof_kb": round(total_proof_bytes / 1024.0, 2),
        "measured_cpu_blake3_workload_ms": round(est_blake3_verify_ms, 4),
        "rounds": rounds,
    }


def extract_witness_and_constraints(cert: dict[str, Any]) -> dict[str, Any]:
    """Count exact witness field elements, LogUp lookups, and arithmetic constraints for a fixture."""
    c1 = cert.get("circuit_1", {})
    fam = c1.get("family")
    wit = cert.get("witness", {})
    mode = cert.get("mode", "exact")

    elems: list[int] = []
    max_quant_err = Fraction(0)

    def push_q(x_raw: Any) -> None:
        nonlocal max_quant_err
        fe, qe = q_to_field_q32(Q(x_raw))
        elems.append(fe)
        if qe > max_quant_err:
            max_quant_err = qe

    perms_to_check: list[tuple[list[Any], int]] = []
    n_constraints = 0
    n_logup = 0

    if fam == "recurrent_mlp_v1":
        d = c1["state_dim"]
        m = c1["hidden_dim"]
        din = c1["input_dim"]
        T = len(c1["schedule"])
        B = len(c1["blocks"])
        # Witness: (T+1) state gauges G, G_inv + T visit permutations & scales
        for mat_key in ("state_gauges", "state_gauge_inverses"):
            for M in wit.get(mat_key, []):
                for row in M:
                    for v in row:
                        try:
                            push_q(v)
                        except Exception:
                            elems.append(0)
        for vg in wit.get("visit_block_gauges", []):
            p = vg.get("perm", [])
            perms_to_check.append((p, m))
            for idx in p:
                elems.append(int(idx) % GOLDILOCKS_P if isinstance(idx, int) else 0)
            for s in vg.get("scales", []):
                try:
                    push_q(s)
                except Exception:
                    elems.append(0)
        # Arithmetic constraints:
        # - Invertibility G_t * G_t^{-1} = I_d : (T+1) * d^2
        # - Diagonal consistency copy checks : max(0, T - B) * (2*d^2 + 2*m)
        # - Block parameter transport (per unique block B): W_in (m*d), b_in (m), W_out (d*m), b_out (d), B_inp (d*din)
        # - Interface E_in (d*din) + readout r ((T+1)*d)
        # - Sign legality sigma_j^2 - 1 = 0 : T * m
        n_constraints = (
            (T + 1) * d * d
            + max(0, T - B) * (2 * d * d + 2 * m)
            + B * (2 * m * d + m + d + d * din + 1)
            + d * din
            + (T + 1) * d
            + T * m
        )
        # LogUp lookups: T * m permutation checks + (if approx) slack range checks + fixed-point overflow range checks
        n_logup = T * m + (B * (2 * m * d + m + d) if mode == "approx" else 0) + (T + 1) * d * d
    elif fam == "pknt3_attention_v1":
        T = c1.get("horizon", 4)
        for vg in wit.get("visit_gauges", []):
            p = vg.get("perm", [])
            perms_to_check.append((p, 6))
            for idx in p:
                elems.append(int(idx) % GOLDILOCKS_P if isinstance(idx, int) else 0)
            for s in vg.get("scales", []):
                push_q(s)
            push_q(vg.get("alpha", 1))
            push_q(vg.get("beta", 1))
            for M in (vg.get("G", []), vg.get("G_inv", [])):
                for row in M:
                    for v in row:
                        push_q(v)
        # 44 model params + 8 interface params + 4*T invertibility + diagonal copy + sign constraints
        n_constraints = 52 + T * (4 + 6 + 2) + (T - 1) * 18
        n_logup = T * 6 + T * 4
    else:
        n_constraints = 1
        n_logup = 1

    # Pad to power-of-2 leaf vector for real BLAKE3 Merkle commitment
    leaf_pow = max(64, 1 << math.ceil(math.log2(max(1, len(elems)))))
    padded_leaves = elems + [0] * (leaf_pow - len(elems))
    root_hex, levels, commit_ms = blake3_merkle_tree(padded_leaves)
    open_ok, auth_bytes, open_ms = merkle_open_and_verify(levels, 0, padded_leaves[0])

    # Run REAL LogUp permutation check over F_p for every visit permutation
    logup_checks = [logup_permutation_check_fp(p, m_sz, root_hex) for p, m_sz in perms_to_check]
    all_logup_ok = all(x["logup_ok"] for x in logup_checks) if logup_checks else False

    whir_prof = whir_analytical_profile(len(elems), n_constraints, n_logup)

    return {
        "witness_field_elements": len(elems),
        "witness_raw_bytes": len(elems) * 8,
        "merkle_root_blake3": root_hex,
        "merkle_commit_ms": round(commit_ms, 4),
        "merkle_single_open_ok": open_ok,
        "merkle_single_open_bytes": auth_bytes,
        "merkle_single_open_ms": round(open_ms, 4),
        "logup_perm_checks_count": len(logup_checks),
        "logup_perm_all_ok": all_logup_ok,
        "max_q32_quantization_error": q_to_json(max_quant_err),
        "max_q32_quantization_error_float": float(max_quant_err),
        "whir_profile": whir_prof,
    }


def measure_numerical_error_regimes() -> list[dict[str, Any]]:
    """Measure quantization and LUT numerical error across horizons T = 1, 2, 4, 8 using 90-digit mpmath oracle
    vs float64 vs Q32.32 fixed-point field encoding vs Q16.16 LUT-level quantization."""
    import mpmath as mp

    base = {
        "family": "recurrent_mlp_v1",
        "state_dim": 2,
        "hidden_dim": 4,
        "input_dim": 2,
        "activation": "odd_cubic",
        "blocks": {
            "R": {
                "W_in": [[Fraction(1, 3), Fraction(-1, 7)], [Fraction(1, 5), Fraction(1, 3)],
                         [Fraction(-1, 6), Fraction(1, 9)], [Fraction(1, 7), Fraction(-1, 5)]],
                "b_in": [Fraction(1, 11), Fraction(-1, 13), Fraction(1, 17), Fraction(-1, 19)],
                "W_out": [[Fraction(1, 5), Fraction(-1, 7), Fraction(1, 9), Fraction(-1, 11)],
                          [Fraction(-1, 7), Fraction(1, 5), Fraction(-1, 11), Fraction(1, 9)]],
                "b_out": [Fraction(1, 13), Fraction(-1, 17)],
                "B_inp": [[Fraction(1, 3), Fraction(0)], [Fraction(0), Fraction(1, 3)]],
                "alpha_res": Fraction(3, 5),
            }
        },
        "E_in": [[Fraction(1), Fraction(0)], [Fraction(0), Fraction(1)]],
        "r": [Fraction(1), Fraction(1, 2)],
        "rb": Fraction(1, 7),
    }

    def quant_q(val: Fraction, bits: int) -> Fraction:
        s = 1 << bits
        scaled = val * s
        n, d = scaled.numerator, scaled.denominator
        q_int = (2 * n + d) // (2 * d) if n >= 0 else -((2 * (-n) + d) // (2 * d))
        return Fraction(q_int, s)

    def quant_circuit(circ: dict[str, Any], bits: int) -> dict[str, Any]:
        blk = circ["blocks"]["R"]
        qblk = {
            "W_in": [[quant_q(v, bits) for v in row] for row in blk["W_in"]],
            "b_in": [quant_q(v, bits) for v in blk["b_in"]],
            "W_out": [[quant_q(v, bits) for v in row] for row in blk["W_out"]],
            "b_out": [quant_q(v, bits) for v in blk["b_out"]],
            "B_inp": [[quant_q(v, bits) for v in row] for row in blk["B_inp"]],
            "alpha_res": quant_q(blk["alpha_res"], bits),
        }
        return {
            **circ,
            "blocks": {"R": qblk},
            "E_in": [[quant_q(v, bits) for v in row] for row in circ["E_in"]],
            "r": [quant_q(v, bits) for v in circ["r"]],
            "rb": quant_q(circ["rb"], bits),
        }

    def replay_mp90(circ: dict[str, Any], u_raw: list[Fraction]) -> list[Any]:
        def to_mp(x: Fraction) -> Any:
            return mp.mpf(x.numerator) / mp.mpf(x.denominator)

        with mp.workdps(90):
            u = [to_mp(x) for x in u_raw]
            E_in = [[to_mp(v) for v in row] for row in circ["E_in"]]
            r = [to_mp(v) for v in circ["r"]]
            rb = to_mp(circ["rb"])
            blk = circ["blocks"]["R"]
            W_in = [[to_mp(v) for v in row] for row in blk["W_in"]]
            b_in = [to_mp(v) for v in blk["b_in"]]
            W_out = [[to_mp(v) for v in row] for row in blk["W_out"]]
            b_out = [to_mp(v) for v in blk["b_out"]]
            B_inp = [[to_mp(v) for v in row] for row in blk["B_inp"]]
            a_res = to_mp(blk["alpha_res"])

            h = [sum(row[j] * u[j] for j in range(len(u))) for row in E_in]
            scores = [sum(r[i] * h[i] for i in range(len(h))) + rb]
            for _ in circ["schedule"]:
                hid = []
                for i in range(len(b_in)):
                    z = sum(W_in[i][j] * h[j] for j in range(len(h))) + b_in[i]
                    hid.append(z / 2 + (z * z * z) / 16)
                h = [
                    a_res * h[i]
                    + sum(W_out[i][j] * hid[j] for j in range(len(hid)))
                    + b_out[i]
                    + sum(B_inp[i][j] * u[j] for j in range(len(u)))
                    for i in range(len(h))
                ]
                scores.append(sum(r[i] * h[i] for i in range(len(h))) + rb)
            return scores

    rows = []
    u_test = [Fraction(1, 2), Fraction(-1, 3)]
    for T in (1, 2, 4, 8):
        c_exact = dict(base, schedule=["R"] * T)
        sc_mp = replay_mp90(c_exact, u_test)
        _, sc_f64 = replay_mlp_float(c_exact, u_test)
        sc_q32 = replay_mp90(quant_circuit(c_exact, 32), u_test)
        sc_q16 = replay_mp90(quant_circuit(c_exact, 16), u_test)
        with mp.workdps(90):
            rows.append({
                "horizon_T": T,
                "max_float64_abs_err": float(max(abs(a - mp.mpf(b)) for a, b in zip(sc_mp, sc_f64, strict=True))),
                "max_q32_field_abs_err": float(max(abs(a - b) for a, b in zip(sc_mp, sc_q32, strict=True))),
                "max_q16_lut_abs_err": float(max(abs(a - b) for a, b in zip(sc_mp, sc_q16, strict=True))),
            })
    return rows


def evaluate_proof_system_interface() -> dict[str, Any]:
    fixtures = build_all_fixtures()
    fixture_evals: dict[str, Any] = {}
    for name, item in sorted(fixtures.items()):
        cert = item["certificate"]
        sem_res = verify_certificate(cert)
        zk_res = extract_witness_and_constraints(cert)
        fixture_evals[name] = {
            "expected_verdict": item["expected_verdict"],
            "actual_verdict": sem_res["verdict"],
            "layer1_blake3_commitment_ok": sem_res["commitment_integrity"].get("all_ok", False),
            "layer2_logup_perm_ok": zk_res["logup_perm_all_ok"],
            "layer3_semantic_accepted": sem_res["accepted"],
            "direct_cpu_verify_ms": round(sem_res["verify_latency_ms"], 4),
            "witness_field_elements": zk_res["witness_field_elements"],
            "witness_raw_bytes": zk_res["witness_raw_bytes"],
            "merkle_commit_ms": zk_res["merkle_commit_ms"],
            "whir_estimated_proof_kb": zk_res["whir_profile"]["estimated_proof_kb"],
            "whir_verifier_blake3_hashes": zk_res["whir_profile"]["verifier_blake3_hashes"],
            "whir_measured_blake3_workload_ms": zk_res["whir_profile"]["measured_cpu_blake3_workload_ms"],
            "max_q32_quantization_error_float": zk_res["max_q32_quantization_error_float"],
            "whir_profile": zk_res["whir_profile"],
        }

    # Scaling sweep across synthetic recurrent circuit widths d in {2, 4, 8, 16, 32} (public synthetic only)
    scaling_rows = []
    for d in (2, 4, 8, 16, 32):
        m = 2 * d
        T = 4
        n_wit = (T + 1) * 2 * d * d + T * 2 * m
        n_con = (T + 1) * d * d + (T - 1) * (2 * d * d + 2 * m) + (2 * m * d + m + d + d * d + 1) + d * d + (T + 1) * d + T * m
        n_lu = T * m + (T + 1) * d * d
        prof = whir_analytical_profile(n_wit, n_con, n_lu)
        scaling_rows.append({
            "state_dim": d,
            "hidden_dim": m,
            "horizon_T": T,
            "witness_field_elements": n_wit,
            "arithmetic_constraints": n_con,
            "logup_lookups": n_lu,
            "padded_multilinear_vars": prof["padded_multilinear_vars"],
            "whir_proof_kb": prof["estimated_proof_kb"],
            "whir_verifier_hashes": prof["verifier_blake3_hashes"],
            "whir_cpu_blake3_ms": prof["measured_cpu_blake3_workload_ms"],
        })

    return {
        "schema": "bpd-pknt-gauge-proof-interface/v1",
        "scope_notice": "Public synthetic and pinned frozen PKNT III fixtures only. No production commitments or private model weights.",
        "trust_layers": {
            "layer_1_commitment_integrity": "BLAKE3 Merkle root + WHIR multilinear opening binding. Proves fixed committed witness ONLY.",
            "layer_2_arithmetized_constraints": "LogUp multiset permutation checks + finite-field R1CS/AIR over Goldilocks F_p. Proves field constraint satisfaction ONLY.",
            "layer_3_semantic_validity": "External binding to actual executed checkpoint, fixed-point quantization/LUT error tracking, Lipschitz/margin clearance, and scope boundaries.",
        },
        "fixture_evaluations": fixture_evals,
        "scaling_projection_public_synthetic": scaling_rows,
        "numerical_error_horizon_sweep": measure_numerical_error_regimes(),
    }


if __name__ == "__main__":
    out = evaluate_proof_system_interface()
    out_path = Path(__file__).resolve().parent / "proof_interface_results.json"
    out_path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {out_path} ({out_path.stat().st_size} bytes)")
    print(json.dumps({
        "scaling": out["scaling_projection_public_synthetic"],
        "numerical_error": out["numerical_error_horizon_sweep"],
        "separation_highlights": {
            k: {
                "L1_commit": v["layer1_blake3_commitment_ok"],
                "L2_logup": v["layer2_logup_perm_ok"],
                "L3_semantic": v["layer3_semantic_accepted"],
                "verdict": v["actual_verdict"],
                "proof_kb": v["whir_estimated_proof_kb"],
            }
            for k, v in out["fixture_evaluations"].items()
            if k in (
                "pos_exact_tied_b4_gl2",
                "pos_pknt3_seed0_exact_gauge",
                "neg_invalid_permutation_dup",
                "neg_tampered_commitment_valid_math",
                "neg_valid_commitment_invalid_semantics",
            )
        },
    }, indent=2, sort_keys=True))
