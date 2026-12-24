"""Independent fail-closed CPU certificate verifier for BPD-PKNT-GAUGE-01.

Verifies legal symmetry membership, tied-parameter diagonal consistency (`ListIso`,
Abelian sign-flip cocycles, Nonabelian Scott factor cycles), exact parameter
reconstruction, and explicit recurrent composition error bounds completely
independently of any alignment search.

Design principles:
- Fail-closed by default: missing, malformed, or incomplete evidence is REJECTED.
- Separate commitment integrity (BLAKE3) from semantic validity in every verdict.
- Never silently accept an approximate bound whose propagated readout error fails
  to clear the certified decision margin (emit explicit UNKNOWN_MARGIN_UNRESOLVED).
- Never trust prover-claimed Lipschitz constants or step defects without independent
  re-certification from circuit parameters.
"""

from __future__ import annotations

from fractions import Fraction
import time
from typing import Any, Sequence

from circuits import (
    Q,
    apply_monomial_and_state_gauge_to_block,
    apply_pknt_gauge,
    certify_step_defect_inf,
    certify_step_lipschitz_inf,
    commit_circuit,
    commit_witness,
    eye_q,
    geometric_error_sum,
    mat_det_and_inv,
    mat_inf_op_norm,
    mat_linf_diff,
    mat_mul,
    mat_q,
    mat_shape,
    mat_transpose,
    mat_vec,
    parse_mlp_circuit,
    parse_pknt_circuit,
    q_to_json,
    replay_mlp_exact,
    vec_l1,
    vec_linf,
    vec_q,
    vec_sub,
)

CERT_SCHEMA_VERSION = "bpd-pknt-gauge-cert/v1"


def _is_valid_permutation(perm: Any, m: int) -> bool:
    if not isinstance(perm, list) or len(perm) != m:
        return False
    if any(isinstance(x, bool) or not isinstance(x, int) for x in perm):
        return False
    return sorted(perm) == list(range(m))


def _check_matrix_inverse(G: list[list[Fraction]], G_inv: list[list[Fraction]]) -> bool:
    n = len(G)
    if mat_shape(G) != (n, n) or mat_shape(G_inv) != (n, n):
        return False
    I = eye_q(n)
    return mat_mul(G, G_inv) == I and mat_mul(G_inv, G) == I


def _check_isometry_subgroup(G: list[list[Fraction]], subgroup: str) -> bool:
    n = len(G)
    if subgroup == "gl":
        return True
    if subgroup == "orthogonal":
        return mat_mul(mat_transpose(G), G) == eye_q(n)
    if subgroup == "signed_perm":
        # Exact l_inf isometry group B_n: exactly one +/-1 entry per row and column
        for row in G:
            nz = [v for v in row if v != 0]
            if len(nz) != 1 or abs(nz[0]) != 1:
                return False
        for col_idx in range(n):
            nz = [G[r][col_idx] for r in range(n) if G[r][col_idx] != 0]
            if len(nz) != 1 or abs(nz[0]) != 1:
                return False
        return True
    return False


def _compose_perm(p: Sequence[int], q: Sequence[int]) -> list[int]:
    """Composition (p o q)(i) = p[q[i]]."""
    return [p[q[i]] for i in range(len(q))]


def _verify_scott_factor_graph(graph: dict[str, Any]) -> tuple[bool, list[str]]:
    """Verify ADS26 Lemma 5.15 nonabelian diagonal consistency on a factor-isomorphism graph.

    Each factor v in `factors` has an assigned permutation `g_v in S_k`.
    Each directed edge (u, v, theta_x, theta_y) requires:
        g_v o theta_x == theta_y o g_u.
    """
    reasons: list[str] = []
    try:
        degree = graph["degree"]
        if not isinstance(degree, int) or degree < 2:
            return False, ["scott_graph: invalid degree"]
        assignments = graph["factor_assignments"]
        edges = graph["edges"]
        if not isinstance(assignments, dict) or not isinstance(edges, list):
            return False, ["scott_graph: malformed structure"]
        parsed_g: dict[str, list[int]] = {}
        for fid, perm in assignments.items():
            if not _is_valid_permutation(perm, degree):
                return False, [f"scott_graph: factor '{fid}' assignment is not a valid permutation in S_{degree}"]
            parsed_g[str(fid)] = perm
        for idx, edge in enumerate(edges):
            u = str(edge["src"])
            v = str(edge["dst"])
            tx = edge["theta_x"]
            ty = edge["theta_y"]
            if u not in parsed_g or v not in parsed_g:
                return False, [f"scott_graph: edge {idx} references unknown factor"]
            if not _is_valid_permutation(tx, degree) or not _is_valid_permutation(ty, degree):
                return False, [f"scott_graph: edge {idx} carries invalid permutation isomorphism"]
            lhs = _compose_perm(parsed_g[v], tx)
            rhs = _compose_perm(ty, parsed_g[u])
            if lhs != rhs:
                reasons.append(
                    f"scott_graph: nonabelian cycle inconsistency on edge {idx} ({u}->{v}): "
                    f"g_dst o theta_x = {lhs} != {rhs} = theta_y o g_src"
                )
        return (len(reasons) == 0), reasons
    except (KeyError, TypeError, ValueError) as exc:
        return False, [f"scott_graph: incomplete or malformed field ({exc})"]


def _verify_abelian_sign_cocycle(cocycle: dict[str, Any]) -> tuple[bool, list[str]]:
    """Verify ADS26 Sec. 5.4 Abelian consistency in F_2^m:
    given local per-visit sign vectors n_i in {0,1}^m and tied pairs (i, j) with stabilizer
    masks J_ij (0 = fixed/non-stabilized coordinate, 1 = stabilized), require
    (n_i XOR n_j) masked outside stabilizer == 0, AND existence of a single global sign vector n_global.
    """
    reasons: list[str] = []
    try:
        m = cocycle["width"]
        local_signs = cocycle["local_visit_signs"]
        global_sign = cocycle["global_sign"]
        tied_pairs = cocycle["tied_pairs"]
        if not isinstance(m, int) or m < 1:
            return False, ["abelian_cocycle: invalid width"]
        if not isinstance(global_sign, list) or len(global_sign) != m or not all(v in (-1, 1) and not isinstance(v, bool) for v in global_sign):
            return False, ["abelian_cocycle: invalid global_sign"]
        if not isinstance(local_signs, list) or not local_signs:
            return False, ["abelian_cocycle: missing local_visit_signs"]
        for t, svec in enumerate(local_signs):
            if not isinstance(svec, list) or len(svec) != m or not all(v in (-1, 1) and not isinstance(v, bool) for v in svec):
                return False, [f"abelian_cocycle: invalid local sign vector at visit {t}"]
        for i, j in tied_pairs:
            if not (0 <= i < len(local_signs) and 0 <= j < len(local_signs)):
                return False, [f"abelian_cocycle: tied pair ({i},{j}) out of range"]
            if local_signs[i] != local_signs[j]:
                reasons.append(f"abelian_cocycle: F_2^m holonomy mismatch between tied visits {i} and {j}")
            if local_signs[i] != global_sign:
                reasons.append(f"abelian_cocycle: visit {i} sign vector disagrees with global diagonal sign")
        return (len(reasons) == 0), reasons
    except (KeyError, TypeError, ValueError) as exc:
        return False, [f"abelian_cocycle: malformed field ({exc})"]


def _verify_commitments(cert: dict[str, Any]) -> tuple[dict[str, bool], list[str]]:
    """Independently check BLAKE3 commitments on circuit_1, circuit_2, and witness."""
    reasons: list[str] = []
    c1 = cert.get("circuit_1")
    c2 = cert.get("circuit_2")
    wit = cert.get("witness")
    comm = cert.get("commitments")
    if not isinstance(comm, dict):
        return {
            "circuit_1_ok": False,
            "circuit_2_ok": False,
            "witness_ok": False,
            "all_ok": False,
        }, ["missing commitments block"]

    c1_exp = comm.get("circuit_1_blake3")
    c2_exp = comm.get("circuit_2_blake3")
    w_exp = comm.get("witness_blake3")
    if not (isinstance(c1_exp, str) and isinstance(c2_exp, str) and isinstance(w_exp, str)):
        return {
            "circuit_1_ok": False,
            "circuit_2_ok": False,
            "witness_ok": False,
            "all_ok": False,
        }, ["incomplete commitment digests (all three BLAKE3 digests required)"]

    c1_actual = commit_circuit(c1) if isinstance(c1, dict) else ""
    c2_actual = commit_circuit(c2) if isinstance(c2, dict) else ""
    w_actual = commit_witness(wit) if isinstance(wit, dict) else ""

    c1_ok = (c1_actual == c1_exp) and (
        "commitment_blake3" not in c1 or c1["commitment_blake3"] == c1_actual
    )
    c2_ok = (c2_actual == c2_exp) and (
        "commitment_blake3" not in c2 or c2["commitment_blake3"] == c2_actual
    )
    w_ok = (w_actual == w_exp)

    if not c1_ok:
        reasons.append("circuit_1 BLAKE3 commitment mismatch")
    if not c2_ok:
        reasons.append("circuit_2 BLAKE3 commitment mismatch")
    if not w_ok:
        reasons.append("witness BLAKE3 commitment mismatch")

    return {
        "circuit_1_ok": c1_ok,
        "circuit_2_ok": c2_ok,
        "witness_ok": w_ok,
        "all_ok": c1_ok and c2_ok and w_ok,
    }, reasons


def _verify_mlp_certificate(cert: dict[str, Any], commitment_info: dict[str, bool], comm_reasons: list[str]) -> dict[str, Any]:
    mode = cert.get("mode")
    if mode not in ("exact", "approx"):
        return _result("REJECT_INCOMPLETE_EVIDENCE", commitment_info, {}, comm_reasons + ["mode must be 'exact' or 'approx'"], {})

    try:
        c1 = parse_mlp_circuit(cert["circuit_1"])
        c2 = parse_mlp_circuit(cert["circuit_2"])
    except Exception as exc:
        return _result("REJECT_INCOMPLETE_EVIDENCE", commitment_info, {"schema_ok": False}, comm_reasons + [f"circuit parse failed: {exc}"], {})

    if (
        c1["state_dim"] != c2["state_dim"]
        or c1["hidden_dim"] != c2["hidden_dim"]
        or c1["input_dim"] != c2["input_dim"]
        or c1["activation"] != c2["activation"]
        or c1["schedule"] != c2["schedule"]
    ):
        return _result("REJECT_INCOMPLETE_EVIDENCE", commitment_info, {"schema_ok": False}, comm_reasons + ["architecture/schedule mismatch between circuit_1 and circuit_2"], {})

    d = c1["state_dim"]
    m = c1["hidden_dim"]
    act = c1["activation"]
    schedule = c1["schedule"]
    T = len(schedule)

    wit = cert.get("witness")
    if not isinstance(wit, dict):
        return _result("REJECT_INCOMPLETE_EVIDENCE", commitment_info, {"schema_ok": False}, comm_reasons + ["missing witness dict"], {})

    state_subgroup = wit.get("state_subgroup", "gl")
    if state_subgroup not in ("gl", "orthogonal", "signed_perm"):
        return _result("REJECT_INVALID_SYMMETRY", commitment_info, {"schema_ok": True, "symmetry_ok": False}, comm_reasons + [f"unknown state_subgroup '{state_subgroup}'"], {})

    # Parse explicit visit-level gauges: boundaries t = 0..T and visit blocks t = 0..T-1
    try:
        G_list_raw = wit["state_gauges"]
        G_inv_raw = wit["state_gauge_inverses"]
        visit_gauges_raw = wit["visit_block_gauges"]
    except KeyError as exc:
        return _result("REJECT_INCOMPLETE_EVIDENCE", commitment_info, {"schema_ok": False}, comm_reasons + [f"missing witness field {exc}"], {})

    if (
        not isinstance(G_list_raw, list) or len(G_list_raw) != T + 1
        or not isinstance(G_inv_raw, list) or len(G_inv_raw) != T + 1
        or not isinstance(visit_gauges_raw, list) or len(visit_gauges_raw) != T
    ):
        return _result("REJECT_INCOMPLETE_EVIDENCE", commitment_info, {"schema_ok": False}, comm_reasons + ["witness length does not match schedule horizon T"], {})

    # 1. Legal symmetry membership
    G_list: list[list[list[Fraction]]] = []
    G_inv_list: list[list[list[Fraction]]] = []
    sym_reasons: list[str] = []
    try:
        for t in range(T + 1):
            Gt = mat_q(G_list_raw[t])
            Gt_inv = mat_q(G_inv_raw[t])
            if mat_shape(Gt) != (d, d) or mat_shape(Gt_inv) != (d, d):
                sym_reasons.append(f"state gauge shape mismatch at boundary {t}")
                continue
            det, exact_inv = mat_det_and_inv(Gt)
            if det == 0 or exact_inv is None:
                sym_reasons.append(f"singular state gauge at boundary {t} (det=0)")
                continue
            if not _check_matrix_inverse(Gt, Gt_inv):
                sym_reasons.append(f"claimed inverse G_inv does not invert G at boundary {t}")
                continue
            if not _check_isometry_subgroup(Gt, state_subgroup):
                sym_reasons.append(f"state gauge at boundary {t} violates declared subgroup '{state_subgroup}'")
            G_list.append(Gt)
            G_inv_list.append(Gt_inv)
    except Exception as exc:
        return _result("REJECT_INCOMPLETE_EVIDENCE", commitment_info, {"schema_ok": False}, comm_reasons + [f"malformed state gauge: {exc}"], {})

    visit_gauges: list[tuple[str, list[int], list[Fraction]]] = []
    try:
        for t in range(T):
            vg = visit_gauges_raw[t]
            bid = vg["block_id"]
            if bid != schedule[t]:
                sym_reasons.append(f"visit {t} block_id '{bid}' != schedule[{t}] '{schedule[t]}'")
            perm = vg["perm"]
            scales = vec_q(vg["scales"])
            if not _is_valid_permutation(perm, m):
                sym_reasons.append(f"visit {t} perm is not a valid bijection in S_{m}")
            if len(scales) != m:
                sym_reasons.append(f"visit {t} scales length != {m}")
            else:
                if act in ("odd_cubic", "tanh"):
                    for j, sc in enumerate(scales):
                        if sc not in (Fraction(1), Fraction(-1)):
                            sym_reasons.append(f"visit {t} unit {j}: illegal scale {sc} for odd activation '{act}' (must be +/-1)")
                elif act == "relu":
                    for j, sc in enumerate(scales):
                        if sc <= 0:
                            sym_reasons.append(f"visit {t} unit {j}: illegal non-positive scale {sc} for ReLU (must be > 0)")
            visit_gauges.append((bid, perm, scales))
    except Exception as exc:
        return _result("REJECT_INCOMPLETE_EVIDENCE", commitment_info, {"schema_ok": False}, comm_reasons + [f"malformed visit_block_gauges: {exc}"], {})

    if sym_reasons:
        return _result(
            "REJECT_INVALID_SYMMETRY",
            commitment_info,
            {"schema_ok": True, "symmetry_ok": False, "diagonal_consistency_ok": False, "interface_ok": False, "reconstruction_ok": False},
            comm_reasons + sym_reasons,
            {},
        )

    # 2. Tied-parameter diagonal consistency (ListIso / chain handoff / optional Abelian & Scott checks)
    diag_reasons: list[str] = []
    # Check residual stream consistency when alpha_res != 0: G_out == G_in at visit t
    for t in range(T):
        bid = schedule[t]
        if c1["blocks"][bid]["alpha_res"] != 0 and G_list[t + 1] != G_list[t]:
            diag_reasons.append(f"visit {t} (block '{bid}'): residual skip requires G_{t+1} == G_{t}")

    # Tied block visits t1 ~_P t2 MUST receive identical (G_in, G_out, perm, scales)
    first_seen: dict[str, tuple[int, list[list[Fraction]], list[list[Fraction]], list[int], list[Fraction]]] = {}
    for t in range(T):
        bid, perm, scales = visit_gauges[t]
        G_in, G_out = G_list[t], G_list[t + 1]
        if bid not in first_seen:
            first_seen[bid] = (t, G_in, G_out, perm, scales)
        else:
            t0, G_in0, G_out0, perm0, scales0 = first_seen[bid]
            if (G_in, G_out, perm, scales) != (G_in0, G_out0, perm0, scales0):
                diag_reasons.append(
                    f"diagonal consistency violation on tied block '{bid}': visit {t} gauge disagrees with visit {t0}"
                )

    if "abelian_cocycle" in wit:
        ok_ab, ab_reasons = _verify_abelian_sign_cocycle(wit["abelian_cocycle"])
        if not ok_ab:
            diag_reasons.extend(ab_reasons)
    if "scott_factor_graph" in wit:
        ok_sc, sc_reasons = _verify_scott_factor_graph(wit["scott_factor_graph"])
        if not ok_sc:
            diag_reasons.extend(sc_reasons)

    if diag_reasons:
        return _result(
            "REJECT_DIAGONAL_CONSISTENCY",
            commitment_info,
            {"schema_ok": True, "symmetry_ok": True, "diagonal_consistency_ok": False, "interface_ok": False, "reconstruction_ok": False},
            comm_reasons + diag_reasons,
            {},
        )

    # 3. Interface anchoring (E_in and readout r, rb)
    E_in_transported = mat_mul(G_list[0], c1["E_in"])
    E_in_diff = mat_linf_diff(E_in_transported, c2["E_in"])
    # Readout checked at every visit boundary t = 0..T (must satisfy r2^T G_t = r1^T => r2 = G_t^{-T} r1)
    max_r_diff = Fraction(0)
    for t in range(T + 1):
        r_tr = mat_vec(mat_transpose(G_inv_list[t]), c1["r"])
        diff_r = vec_linf(vec_sub(r_tr, c2["r"]))
        if diff_r > max_r_diff:
            max_r_diff = diff_r
    rb_diff = abs(c1["rb"] - c2["rb"])

    # 4. Block parameter transport discrepancy
    max_param_diff = max(E_in_diff, max_r_diff, rb_diff)
    transported_blocks: dict[str, dict[str, Any]] = {}
    for bid, (t0, G_in, G_out, perm, scales) in first_seen.items():
        G_in_inv = G_inv_list[t0]
        blk_tr = apply_monomial_and_state_gauge_to_block(c1["blocks"][bid], G_in, G_in_inv, G_out, perm, scales)
        transported_blocks[bid] = blk_tr
        blk_tg = c2["blocks"][bid]
        diffs = [
            mat_linf_diff(blk_tr["W_in"], blk_tg["W_in"]),
            vec_linf(vec_sub(blk_tr["b_in"], blk_tg["b_in"])),
            mat_linf_diff(blk_tr["W_out"], blk_tg["W_out"]),
            vec_linf(vec_sub(blk_tr["b_out"], blk_tg["b_out"])),
            mat_linf_diff(blk_tr["B_inp"], blk_tg["B_inp"]),
            abs(blk_tr["alpha_res"] - blk_tg["alpha_res"]),
        ]
        max_param_diff = max(max_param_diff, *diffs)

    metrics: dict[str, Any] = {
        "max_param_diff": q_to_json(max_param_diff),
        "max_param_diff_float": float(max_param_diff),
        "E_in_diff": q_to_json(E_in_diff),
        "readout_r_diff": q_to_json(max_r_diff),
        "readout_rb_diff": q_to_json(rb_diff),
        "horizon": T,
        "unique_blocks": len(first_seen),
    }

    # Exact mode
    if mode == "exact":
        if E_in_diff != 0 or max_r_diff != 0 or rb_diff != 0:
            return _result(
                "REJECT_INTERFACE_MISMATCH",
                commitment_info,
                {"schema_ok": True, "symmetry_ok": True, "diagonal_consistency_ok": True, "interface_ok": False, "reconstruction_ok": False},
                comm_reasons + ["interface anchoring (E_in or readout) is not exact"],
                metrics,
            )
        if max_param_diff != 0:
            return _result(
                "REJECT_RECONSTRUCTION_MISMATCH",
                commitment_info,
                {"schema_ok": True, "symmetry_ok": True, "diagonal_consistency_ok": True, "interface_ok": True, "reconstruction_ok": False},
                comm_reasons + [f"exact parameter reconstruction failed: max_param_diff = {q_to_json(max_param_diff)}"],
                metrics,
            )
        if not commitment_info["all_ok"]:
            return _result(
                "REJECT_COMMITMENT_MISMATCH",
                commitment_info,
                {"schema_ok": True, "symmetry_ok": True, "diagonal_consistency_ok": True, "interface_ok": True, "reconstruction_ok": True},
                comm_reasons,
                metrics,
            )
        return _result(
            "ACCEPT_EXACT",
            commitment_info,
            {"schema_ok": True, "symmetry_ok": True, "diagonal_consistency_ok": True, "interface_ok": True, "reconstruction_ok": True, "error_bound_ok": True, "margin_cleared": True},
            [],
            metrics,
        )

    # Approximate mode: require explicit error-bound contract (fail-closed if omitted!)
    bounds_raw = cert.get("error_bounds")
    if not isinstance(bounds_raw, dict):
        return _result("REJECT_INCOMPLETE_EVIDENCE", commitment_info, {"schema_ok": False}, comm_reasons + ["approx mode requires explicit error_bounds object"], metrics)
    try:
        param_tol = Q(bounds_raw["param_tol"])
        readout_tol = Q(bounds_raw["readout_tol"])
        state_radius = Q(bounds_raw["state_radius"])
        input_radius = Q(bounds_raw["input_radius"])
        claimed_L = Q(bounds_raw["claimed_lipschitz"])
        decision_margin = Q(bounds_raw["decision_margin"])
    except Exception as exc:
        return _result("REJECT_INCOMPLETE_EVIDENCE", commitment_info, {"schema_ok": False}, comm_reasons + [f"incomplete error_bounds: {exc}"], metrics)

    if min(param_tol, readout_tol, state_radius, input_radius, claimed_L, decision_margin) < 0:
        return _result("REJECT_INCOMPLETE_EVIDENCE", commitment_info, {"schema_ok": False}, comm_reasons + ["negative tolerance/radius/margin rejected"], metrics)

    # Independently certify Lipschitz constant L_cert and per-step defect eps_step_cert
    L_cert = Fraction(0)
    eps_step_cert = Fraction(0)
    for bid, blk_tr in transported_blocks.items():
        blk_tg = c2["blocks"][bid]
        L_b = certify_step_lipschitz_inf(blk_tg, act, state_radius)
        eps_b = certify_step_defect_inf(blk_tr, blk_tg, act, state_radius, input_radius)
        if L_b > L_cert:
            L_cert = L_b
        if eps_b > eps_step_cert:
            eps_step_cert = eps_b

    eps_init_cert = mat_inf_op_norm([
        [a - b for a, b in zip(r1, r2, strict=True)]
        for r1, r2 in zip(E_in_transported, c2["E_in"], strict=True)
    ]) * input_radius

    geom = geometric_error_sum(L_cert, T)
    state_err_T = (L_cert ** T) * eps_init_cert + eps_step_cert * geom
    # Readout defect on ||h||_inf <= state_radius: ||r_tr - r2||_1 * R + |rb1 - rb2| + ||r2||_1 * state_err_T
    max_r_l1_diff = max(
        vec_l1(vec_sub(mat_vec(mat_transpose(G_inv_list[t]), c1["r"]), c2["r"]))
        for t in range(T + 1)
    )
    readout_err_T = vec_l1(c2["r"]) * state_err_T + max_r_l1_diff * state_radius + rb_diff

    metrics.update({
        "claimed_lipschitz": q_to_json(claimed_L),
        "certified_lipschitz": q_to_json(L_cert),
        "certified_lipschitz_float": float(L_cert),
        "certified_eps_init": q_to_json(eps_init_cert),
        "certified_eps_step": q_to_json(eps_step_cert),
        "geometric_factor": q_to_json(geom),
        "certified_state_err_T": q_to_json(state_err_T),
        "certified_state_err_T_float": float(state_err_T),
        "certified_readout_err_T": q_to_json(readout_err_T),
        "certified_readout_err_T_float": float(readout_err_T),
        "param_tol": q_to_json(param_tol),
        "readout_tol": q_to_json(readout_tol),
        "decision_margin": q_to_json(decision_margin),
    })

    if claimed_L < L_cert:
        return _result(
            "REJECT_LIPSCHITZ_UNDERSTATED",
            commitment_info,
            {"schema_ok": True, "symmetry_ok": True, "diagonal_consistency_ok": True, "interface_ok": True, "reconstruction_ok": False, "error_bound_ok": False, "margin_cleared": False},
            comm_reasons + [f"claimed_lipschitz {float(claimed_L):.6g} < certified {float(L_cert):.6g}"],
            metrics,
        )

    if max_param_diff > param_tol or readout_err_T > readout_tol:
        return _result(
            "REJECT_RECONSTRUCTION_MISMATCH",
            commitment_info,
            {"schema_ok": True, "symmetry_ok": True, "diagonal_consistency_ok": True, "interface_ok": True, "reconstruction_ok": False, "error_bound_ok": False, "margin_cleared": False},
            comm_reasons + [
                f"approximate error bound exceeded: max_param_diff={float(max_param_diff):.6g} (tol {float(param_tol):.6g}), "
                f"readout_err_T={float(readout_err_T):.6g} (tol {float(readout_tol):.6g})"
            ],
            metrics,
        )

    if not commitment_info["all_ok"]:
        return _result(
            "REJECT_COMMITMENT_MISMATCH",
            commitment_info,
            {"schema_ok": True, "symmetry_ok": True, "diagonal_consistency_ok": True, "interface_ok": True, "reconstruction_ok": True, "error_bound_ok": True, "margin_cleared": readout_err_T < decision_margin},
            comm_reasons,
            metrics,
        )

    if decision_margin <= 0 or readout_err_T >= decision_margin:
        return _result(
            "UNKNOWN_MARGIN_UNRESOLVED",
            commitment_info,
            {"schema_ok": True, "symmetry_ok": True, "diagonal_consistency_ok": True, "interface_ok": True, "reconstruction_ok": True, "error_bound_ok": True, "margin_cleared": False},
            [f"propagated readout error {float(readout_err_T):.6g} does not strictly clear decision margin {float(decision_margin):.6g}"],
            metrics,
        )

    return _result(
        "ACCEPT_APPROX",
        commitment_info,
        {"schema_ok": True, "symmetry_ok": True, "diagonal_consistency_ok": True, "interface_ok": True, "reconstruction_ok": True, "error_bound_ok": True, "margin_cleared": True},
        [],
        metrics,
    )


def _verify_pknt_certificate(cert: dict[str, Any], commitment_info: dict[str, bool], comm_reasons: list[str]) -> dict[str, Any]:
    if cert.get("mode") != "exact":
        return _result("REJECT_INCOMPLETE_EVIDENCE", commitment_info, {"schema_ok": False}, comm_reasons + ["PKNT family currently certifies exact mode"], {})
    try:
        c1 = parse_pknt_circuit(cert["circuit_1"])
        c2 = parse_pknt_circuit(cert["circuit_2"])
        wit = cert["witness"]
        T = c1["horizon"]
        if c2["horizon"] != T:
            raise ValueError("horizon mismatch")
        visits = wit["visit_gauges"]
        if not isinstance(visits, list) or len(visits) != T:
            raise ValueError("visit_gauges length must equal horizon")
    except Exception as exc:
        return _result("REJECT_INCOMPLETE_EVIDENCE", commitment_info, {"schema_ok": False}, comm_reasons + [f"PKNT parse error: {exc}"], {})

    parsed_visits = []
    sym_reasons: list[str] = []
    for t, vg in enumerate(visits):
        try:
            perm = vg["perm"]
            signs = vec_q(vg["signs"])
            alpha = Q(vg["alpha"])
            beta = Q(vg["beta"])
            G = mat_q(vg["G"])
            G_inv = mat_q(vg["G_inv"])
        except Exception as exc:
            return _result("REJECT_INCOMPLETE_EVIDENCE", commitment_info, {"schema_ok": False}, comm_reasons + [f"visit {t} missing gauge field: {exc}"], {})
        if not _is_valid_permutation(perm, 6):
            sym_reasons.append(f"visit {t}: invalid permutation in S_6")
        if len(signs) != 6 or any(s not in (Fraction(1), Fraction(-1)) for s in signs):
            sym_reasons.append(f"visit {t}: invalid sign vector for tanh B_6")
        if alpha == 0 or beta == 0:
            sym_reasons.append(f"visit {t}: zero attention scaling")
        det, _ = mat_det_and_inv(G)
        if det == 0 or not _check_matrix_inverse(G, G_inv):
            sym_reasons.append(f"visit {t}: singular G or invalid G_inv")
        parsed_visits.append((perm, signs, alpha, beta, G))

    if sym_reasons:
        return _result("REJECT_INVALID_SYMMETRY", commitment_info, {"schema_ok": True, "symmetry_ok": False}, comm_reasons + sym_reasons, {})

    # Tied diagonal consistency across all T visits of PKNT III
    v0 = parsed_visits[0]
    for t in range(1, T):
        if parsed_visits[t] != v0:
            return _result(
                "REJECT_DIAGONAL_CONSISTENCY",
                commitment_info,
                {"schema_ok": True, "symmetry_ok": True, "diagonal_consistency_ok": False},
                comm_reasons + [f"PKNT tied diagonal consistency failed: visit {t} != visit 0"],
                {},
            )

    perm, signs, alpha, beta, G = v0
    c1_tr = apply_pknt_gauge(c1, perm, signs, alpha, beta, G)

    # Compare every single parameter and interface tensor exactly
    diffs: list[Fraction] = []
    for k in ("q", "qb", "k", "v", "o", "b", "d", "r", "rb"):
        diffs.append(vec_linf(vec_sub(c1_tr["params"][k], c2["params"][k])))
    for k in ("w", "u"):
        diffs.append(mat_linf_diff(c1_tr["params"][k], c2["params"][k]))
    diffs.append(mat_linf_diff(c1_tr["E_in"], c2["E_in"]))
    diffs.append(vec_linf(vec_sub(c1_tr["k_ext"], c2["k_ext"])))
    diffs.append(vec_linf(vec_sub(c1_tr["v_ext"], c2["v_ext"])))
    max_diff = max(diffs)
    metrics = {"max_param_diff": q_to_json(max_diff), "max_param_diff_float": float(max_diff), "horizon": T}

    if max_diff != 0:
        return _result(
            "REJECT_RECONSTRUCTION_MISMATCH",
            commitment_info,
            {"schema_ok": True, "symmetry_ok": True, "diagonal_consistency_ok": True, "interface_ok": True, "reconstruction_ok": False},
            comm_reasons + [f"PKNT exact reconstruction failed: max_diff={q_to_json(max_diff)}"],
            metrics,
        )
    if not commitment_info["all_ok"]:
        return _result(
            "REJECT_COMMITMENT_MISMATCH",
            commitment_info,
            {"schema_ok": True, "symmetry_ok": True, "diagonal_consistency_ok": True, "interface_ok": True, "reconstruction_ok": True},
            comm_reasons,
            metrics,
        )
    return _result(
        "ACCEPT_EXACT",
        commitment_info,
        {"schema_ok": True, "symmetry_ok": True, "diagonal_consistency_ok": True, "interface_ok": True, "reconstruction_ok": True, "error_bound_ok": True, "margin_cleared": True},
        [],
        metrics,
    )


def _result(
    verdict: str,
    commitment_info: dict[str, bool],
    semantic_checks: dict[str, Any],
    reasons: list[str],
    metrics: dict[str, Any],
) -> dict[str, Any]:
    return {
        "verdict": verdict,
        "accepted": verdict in ("ACCEPT_EXACT", "ACCEPT_APPROX"),
        "unknown": verdict.startswith("UNKNOWN_"),
        "rejected": verdict.startswith("REJECT_"),
        "commitment_integrity": commitment_info,
        "semantic_checks": semantic_checks,
        "reasons": reasons,
        "metrics": metrics,
    }


def verify_certificate(cert: Any) -> dict[str, Any]:
    """Top-level fail-closed independent certificate verifier.

    Always measures wall-clock verification latency in milliseconds and never raises
    an uncaught exception on adversarial/malformed input (returns REJECT_INCOMPLETE_EVIDENCE).
    """
    t0 = time.perf_counter()
    if not isinstance(cert, dict):
        res = _result("REJECT_INCOMPLETE_EVIDENCE", {"all_ok": False}, {"schema_ok": False}, ["certificate root must be JSON object"], {})
        res["verify_latency_ms"] = (time.perf_counter() - t0) * 1000.0
        return res

    if cert.get("schema_version") != CERT_SCHEMA_VERSION:
        res = _result("REJECT_INCOMPLETE_EVIDENCE", {"all_ok": False}, {"schema_ok": False}, [f"unsupported schema_version: {cert.get('schema_version')}"], {})
        res["verify_latency_ms"] = (time.perf_counter() - t0) * 1000.0
        return res

    commitment_info, comm_reasons = _verify_commitments(cert)

    c1_raw = cert.get("circuit_1")
    if not isinstance(c1_raw, dict):
        res = _result("REJECT_INCOMPLETE_EVIDENCE", commitment_info, {"schema_ok": False}, comm_reasons + ["missing circuit_1"], {})
        res["verify_latency_ms"] = (time.perf_counter() - t0) * 1000.0
        return res

    fam = c1_raw.get("family")
    if fam == "recurrent_mlp_v1":
        res = _verify_mlp_certificate(cert, commitment_info, comm_reasons)
    elif fam == "pknt3_attention_v1":
        res = _verify_pknt_certificate(cert, commitment_info, comm_reasons)
    else:
        res = _result("REJECT_INCOMPLETE_EVIDENCE", commitment_info, {"schema_ok": False}, comm_reasons + [f"unknown family: {fam}"], {})

    res["verify_latency_ms"] = (time.perf_counter() - t0) * 1000.0
    return res


def exact_replay_audit(
    circuit_1_raw: dict[str, Any],
    circuit_2_raw: dict[str, Any],
    inputs: Sequence[Sequence[Any]],
) -> dict[str, Any]:
    """Independent exact rational replay oracle over a finite input roster.

    Used by EvalMath to benchmark exact replay latency and verify zero false acceptances.
    """
    t0 = time.perf_counter()
    c1 = parse_mlp_circuit(circuit_1_raw)
    c2 = parse_mlp_circuit(circuit_2_raw)
    max_score_diff = Fraction(0)
    sign_flips = 0
    min_abs_margin_c1 = None
    for u in inputs:
        _, s1 = replay_mlp_exact(c1, u)
        _, s2 = replay_mlp_exact(c2, u)
        for v1, v2 in zip(s1, s2, strict=True):
            d = abs(v1 - v2)
            if d > max_score_diff:
                max_score_diff = d
            if (v1 > 0) != (v2 > 0):
                sign_flips += 1
            av1 = abs(v1)
            if min_abs_margin_c1 is None or av1 < min_abs_margin_c1:
                min_abs_margin_c1 = av1
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "n_inputs": len(inputs),
        "max_score_diff": q_to_json(max_score_diff),
        "max_score_diff_float": float(max_score_diff),
        "sign_flips": sign_flips,
        "exact_behavioral_match": max_score_diff == 0,
        "decision_match": sign_flips == 0,
        "min_abs_margin_c1": q_to_json(min_abs_margin_c1 or Fraction(0)),
        "min_abs_margin_c1_float": float(min_abs_margin_c1 or Fraction(0)),
        "replay_latency_ms": dt_ms,
    }
