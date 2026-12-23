"""Minimal zero-trust independent checker for finite-circuit gamma/tau certificates.

Design contract (mirrors TranscendgramReals check_creal_invariant.js & RLEA-01):
  - PURE Python standard library ONLY (exact `fractions.Fraction` arithmetic; zero NumPy,
    zero PyTorch, zero floating-point rounding ambiguity, zero imports from any simulator,
    model runner, or benchmark generator).
  - Emits strictly one of three verdicts:
      * CERTIFIED : all exact rational invariants hold (P1 numerical error envelope,
                    certified region/domain containment, P3a reference oracle == y_gold,
                    P3b strict pairwise margin > ||w_{y*} - w_j||_2 * E_L, zero witnesses).
      * VIOLATED  : an exact refutation exists (reference wrong label, verified observed
                    execution failure, or concrete perturbation witness within E_L flips label).
      * UNKNOWN   : no refutation witnessed, but >=1 certification prerequisite is missing,
                    empirical-only, out-of-domain, at exact boundary contact, or loose.
  - Explicitly separates (P1) numerical error E_L, (P2) contraction/norm/cosine metadata
    (NON-SUFFICIENT!), and (P3) verified decision preservation.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from fractions import Fraction
from typing import Any, Mapping, Sequence


class Verdict(str, Enum):
    CERTIFIED = "CERTIFIED"
    VIOLATED = "VIOLATED"
    UNKNOWN = "UNKNOWN"


def _parse_exact_fraction(val: Any, field_name: str) -> Fraction:
    """Strictly parse int, Fraction, or exact 'num/den' / decimal string; reject IEEE floats."""
    if isinstance(val, bool):
        raise ValueError(f"{field_name}: bool not allowed")
    if isinstance(val, Fraction):
        return val
    if isinstance(val, int):
        return Fraction(val, 1)
    if isinstance(val, str):
        s = val.strip()
        if not s:
            raise ValueError(f"{field_name}: empty string")
        return Fraction(s)
    raise ValueError(f"{field_name}: non-exact type {type(val).__name__} (pass int or exact string)")


def _parse_vec(raw: Any, name: str, dim: int | None = None) -> list[Fraction]:
    if not isinstance(raw, (list, tuple)) or len(raw) == 0:
        raise ValueError(f"{name}: expected non-empty vector")
    out = [_parse_exact_fraction(x, f"{name}[{i}]") for i, x in enumerate(raw)]
    if dim is not None and len(out) != dim:
        raise ValueError(f"{name}: expected dim={dim}, got {len(out)}")
    return out


def _dot(a: Sequence[Fraction], b: Sequence[Fraction]) -> Fraction:
    return sum((x * y for x, y in zip(a, b)), Fraction(0, 1))


def _norm2_sq(a: Sequence[Fraction]) -> Fraction:
    return sum((x * x for x in a), Fraction(0, 1))


def _sub(a: Sequence[Fraction], b: Sequence[Fraction]) -> list[Fraction]:
    return [x - y for x, y in zip(a, b)]


def _argmax_exact(logits: Sequence[Fraction]) -> int:
    """Exact argmax with deterministic lowest-index tie-break (matches ATG-36/TGR convention)."""
    best_i = 0
    best_v = logits[0]
    for i in range(1, len(logits)):
        if logits[i] > best_v:
            best_v = logits[i]
            best_i = i
    return best_i


def _frac_str(q: Fraction) -> str:
    return f"{q.numerator}/{q.denominator}" if q.denominator != 1 else str(q.numerator)


def _check_domain_containment(
    x_k: Sequence[Fraction],
    E_k: Fraction,
    domain: Mapping[str, Any],
) -> tuple[bool, str]:
    """Exact rational check that closed L2 ball B_2(x_k, E_k) is contained in certified domain Omega_k."""
    kind = domain.get("kind")
    d = len(x_k)
    if kind == "global_unrestricted":
        # Admissible ONLY if explicitly attested as globally valid on all of R^d (e.g., global affine/tanh)
        if domain.get("certified_global") is True:
            return True, "global_certified"
        return False, "UNATTESTED_GLOBAL_DOMAIN"
    if kind == "l2_ball":
        center = _parse_vec(domain.get("center"), "domain.center", dim=d)
        radius = _parse_exact_fraction(domain.get("radius"), "domain.radius")
        if radius < 0:
            return False, "NEGATIVE_DOMAIN_RADIUS"
        # B_2(x_k, E_k) subset B_2(center, radius) iff ||x_k - center||_2 + E_k <= radius
        # Exact rational equivalent: (radius - E_k >= 0) and (||x_k - center||_2^2 <= (radius - E_k)^2)
        rem = radius - E_k
        if rem < 0:
            return False, "BALL_RADIUS_EXCEEDED_BY_ERROR"
        dist_sq = _norm2_sq(_sub(x_k, center))
        if dist_sq <= rem * rem:
            return True, "ball_contained"
        return False, "DOMAIN_BALL_ESCAPED"
    if kind == "box":
        lo = _parse_vec(domain.get("lo"), "domain.lo", dim=d)
        hi = _parse_vec(domain.get("hi"), "domain.hi", dim=d)
        # Since ||u||_inf <= ||u||_2 <= E_k, B_2(x_k, E_k) subset [lo, hi] iff forall i: lo[i] <= x[i]-E_k and x[i]+E_k <= hi[i]
        for i in range(d):
            if lo[i] > hi[i]:
                return False, "INVALID_BOX_BOUNDS"
            if x_k[i] - E_k < lo[i] or x_k[i] + E_k > hi[i]:
                return False, f"DOMAIN_BOX_ESCAPED_COORD_{i}"
        return True, "box_contained"
    return False, f"UNKNOWN_DOMAIN_KIND_{kind}"


@dataclass(frozen=True)
class CheckResult:
    verdict: Verdict
    reasons: tuple[str, ...]
    p1_numerical_error: dict[str, Any]
    p2_dynamics_metadata: dict[str, Any]
    p3_decision_check: dict[str, Any]
    rigor_tier: str = "EXACT"

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict.value,
            "reasons": list(self.reasons),
            "p1_numerical_error": self.p1_numerical_error,
            "p2_dynamics_metadata": self.p2_dynamics_metadata,
            "p3_decision_check": self.p3_decision_check,
            "rigor_tier": self.rigor_tier,
        }


def check_certificate(payload: Mapping[str, Any]) -> CheckResult:
    """Independently check a finite-circuit or empirical receipt payload -> CERTIFIED | VIOLATED | UNKNOWN.

    Supported payload modes:
      1. `mode == "finite_circuit"` (full exact rational verification of P1, P2, P3).
      2. `mode == "empirical_receipt"` (read-only audit of real-model diagnostic receipts such as
         Nanbeige NPU/BF16: detects verified behavioral violations -> VIOLATED, otherwise refuses
         to certify -> UNKNOWN with explicit missing-prerequisite reason codes).
    """
    if not isinstance(payload, Mapping):
        return CheckResult(Verdict.UNKNOWN, ("INVALID_PAYLOAD_TYPE",), {}, {}, {})

    mode = payload.get("mode", "finite_circuit")
    if mode == "empirical_receipt":
        return _check_empirical_receipt(payload)
    if mode != "finite_circuit":
        return CheckResult(Verdict.UNKNOWN, (f"UNSUPPORTED_MODE_{mode}",), {}, {}, {})

    # ------------------------------------------------------------------
    # Mode 1: Exact rational finite-circuit verification (zero floats!)
    # ------------------------------------------------------------------
    reasons_unknown: list[str] = []
    reasons_violated: list[str] = []

    try:
        L = payload.get("num_visits")
        if not isinstance(L, int) or isinstance(L, bool) or L < 1 or L > 1024:
            raise ValueError("num_visits must be int in [1, 1024]")
        y_gold = payload.get("y_gold")
        if not isinstance(y_gold, int) or isinstance(y_gold, bool):
            raise ValueError("y_gold must be int")
        W_raw = payload.get("W_head")
        if not isinstance(W_raw, (list, tuple)) or len(W_raw) < 2:
            raise ValueError("W_head must have >= 2 classes")
        if not (0 <= y_gold < len(W_raw)):
            raise ValueError("y_gold out of range for W_head")
        d = len(W_raw[0])
        W = [_parse_vec(row, f"W_head[{j}]", dim=d) for j, row in enumerate(W_raw)]

        traj_raw = payload.get("reference_trajectory")
        if not isinstance(traj_raw, (list, tuple)) or len(traj_raw) != L + 1:
            raise ValueError(f"reference_trajectory must have length L+1={L+1}")
        traj = [_parse_vec(st, f"reference_trajectory[{k}]", dim=d) for k, st in enumerate(traj_raw)]

        eps0 = _parse_exact_fraction(payload.get("eps0"), "eps0")
        if eps0 < 0:
            raise ValueError("eps0 must be >= 0")

        L_raw = payload.get("visit_lipschitz_bounds")
        eta_raw = payload.get("visit_eta_bounds")
        if not isinstance(L_raw, (list, tuple)) or len(L_raw) != L:
            raise ValueError("visit_lipschitz_bounds must have length L")
        if not isinstance(eta_raw, (list, tuple)) or len(eta_raw) != L:
            raise ValueError("visit_eta_bounds must have length L")
        L_bounds = [_parse_exact_fraction(v, f"L[{k}]") for k, v in enumerate(L_raw)]
        eta_bounds = [_parse_exact_fraction(v, f"eta[{k}]") for k, v in enumerate(eta_raw)]
        if any(v < 0 for v in L_bounds) or any(v < 0 for v in eta_bounds):
            raise ValueError("L_k and eta_k must be >= 0")
    except Exception as exc:
        return CheckResult(Verdict.UNKNOWN, (f"SCHEMA_OR_PARSE_ERROR:{exc}",), {}, {}, {})

    # Check provenance attestation flags (reject empirical-only bounds!)
    if payload.get("lipschitz_is_certified") is not True:
        reasons_unknown.append("EMPIRICAL_OR_UNCERTIFIED_LIPSCHITZ")
    if payload.get("eta_is_certified") is not True:
        reasons_unknown.append("EMPIRICAL_OR_UNCERTIFIED_ETA")

    # P1: Exact rational discrete Gronwall induction E_0..E_L
    E_seq: list[Fraction] = [eps0]
    for k in range(L):
        E_seq.append(L_bounds[k] * E_seq[-1] + eta_bounds[k])
    E_L = E_seq[-1]

    # Exact domain containment check at EVERY visit k = 0..L-1
    domains = payload.get("visit_domains")
    domain_checks: list[dict[str, Any]] = []
    all_domains_ok = True
    if not isinstance(domains, (list, tuple)) or len(domains) != L:
        all_domains_ok = False
        reasons_unknown.append("MISSING_VISIT_DOMAINS")
    else:
        for k in range(L):
            if not isinstance(domains[k], Mapping):
                all_domains_ok = False
                reasons_unknown.append(f"INVALID_DOMAIN_VISIT_{k}")
                domain_checks.append({"visit": k, "contained": False, "detail": "INVALID_DOMAIN"})
                continue
            try:
                ok_d, det_d = _check_domain_containment(traj[k], E_seq[k], domains[k])
            except Exception as exc:
                ok_d, det_d = False, f"DOMAIN_PARSE_ERR:{exc}"
            domain_checks.append({"visit": k, "contained": ok_d, "detail": det_d})
            if not ok_d:
                all_domains_ok = False
                reasons_unknown.append(f"DOMAIN_ESCAPE_VISIT_{k}:{det_d}")

    # P2: Dynamics / stability metadata (explicitly NON-SUFFICIENT for certification!)
    prod_L = Fraction(1, 1)
    for lk in L_bounds:
        prod_L *= lk
    norm_sq_seq = [_norm2_sq(st) for st in traj]
    max_norm_sq = max(norm_sq_seq)
    # Exact cross-visit cosine sign & squared value between x_{L-1} and x_L
    dot_last = _dot(traj[L - 1], traj[L])
    n_prev_sq = norm_sq_seq[L - 1]
    n_last_sq = norm_sq_seq[L]
    cos_sq_last = (
        Fraction(dot_last * dot_last, n_prev_sq * n_last_sq)
        if (n_prev_sq > 0 and n_last_sq > 0)
        else Fraction(0, 1)
    )
    cos_last_ge_075 = bool(
        dot_last > 0 and (16 * dot_last * dot_last >= 9 * n_prev_sq * n_last_sq) and n_prev_sq > 0 and n_last_sq > 0
    )
    p2_meta = {
        "sufficient_for_certification": False,
        "all_visits_contractive": all(lk < 1 for lk in L_bounds),
        "last_visit_contractive": bool(L_bounds[-1] < 1),
        "product_L_exact": _frac_str(prod_L),
        "product_contractive": bool(prod_L < 1),
        "max_norm_sq_exact": _frac_str(max_norm_sq),
        "last_adj_cos_positive": bool(dot_last > 0),
        "last_adj_cos_sq_exact": _frac_str(cos_sq_last),
        "last_adj_cos_ge_0_75": cos_last_ge_075,
    }

    # P3a: Reference oracle correctness check (SEPARATE from P1 & P2!)
    x_L = traj[L]
    logits_ref = [_dot(w_j, x_L) for w_j in W]
    y_ref = _argmax_exact(logits_ref)
    ref_matches_gold = bool(y_ref == y_gold)
    if not ref_matches_gold:
        reasons_violated.append(f"REFERENCE_WRONG_LABEL:ref={y_ref}_gold={y_gold}")

    # Optional concrete implementation / witness refutation check
    witness_raw = payload.get("witness_perturbed_xL")
    witness_checked = False
    witness_flipped = False
    witness_within_EL = False
    if witness_raw is not None:
        try:
            x_wit = _parse_vec(witness_raw, "witness_perturbed_xL", dim=d)
            dist_wit_sq = _norm2_sq(_sub(x_wit, x_L))
            witness_within_EL = bool(dist_wit_sq <= E_L * E_L)
            y_wit = _argmax_exact([_dot(w_j, x_wit) for w_j in W])
            witness_checked = True
            if y_wit != y_gold:
                witness_flipped = True
                # Even if witness is outside certified E_L (e.g. domain-escape real execution!),
                # if caller marks it `witness_is_actual_execution=True` OR if within E_L, it refutes!
                if witness_within_EL:
                    reasons_violated.append(f"WITNESS_INSIDE_EL_FLIPS_LABEL:wit={y_wit}_gold={y_gold}")
                elif payload.get("witness_is_actual_execution") is True:
                    reasons_violated.append(f"ACTUAL_EXECUTION_FLIPS_LABEL:wit={y_wit}_gold={y_gold}")
        except Exception as exc:
            reasons_unknown.append(f"WITNESS_PARSE_ERROR:{exc}")

    obs_exact = payload.get("observed_exact_match")
    if obs_exact is False:
        reasons_violated.append("OBSERVED_VERIFIER_FAILURE")

    # P3b: Strict pairwise readout preservation check against y_gold
    # Required for EVERY j != y_gold:  m_j > 0  AND  m_j^2 > ||w_{y_gold} - w_j||_2^2 * E_L^2
    pairwise_ok = True
    exact_contact = False
    per_comp: list[dict[str, Any]] = []
    for j in range(len(W)):
        if j == y_gold:
            continue
        dw = _sub(W[y_gold], W[j])
        m_j = _dot(dw, x_L)
        dw_sq = _norm2_sq(dw)
        lhs = m_j * m_j
        rhs = dw_sq * E_L * E_L
        strict_ok = (m_j > 0) and (lhs > rhs)
        if m_j > 0 and lhs == rhs:
            exact_contact = True
        if not strict_ok:
            pairwise_ok = False
        per_comp.append({
            "class_j": j,
            "margin_exact": _frac_str(m_j),
            "dw_norm_sq_exact": _frac_str(dw_sq),
            "margin_sq_gt_req_sq": bool(strict_ok),
        })

    if not pairwise_ok:
        if exact_contact and all(c["margin_sq_gt_req_sq"] or _parse_exact_fraction(c["margin_exact"], "m") > 0 for c in per_comp):
            reasons_unknown.append("EXACT_BOUNDARY_CONTACT")
        elif ref_matches_gold:
            reasons_unknown.append("MARGIN_INSUFFICIENT_FOR_E_L")

    p1_info = {
        "eps0_exact": _frac_str(eps0),
        "E_seq_exact": [_frac_str(e) for e in E_seq],
        "E_L_exact": _frac_str(E_L),
        "all_domains_contained": all_domains_ok,
        "domain_checks": domain_checks,
    }
    p3_info = {
        "y_gold": y_gold,
        "y_ref": y_ref,
        "ref_matches_gold": ref_matches_gold,
        "pairwise_margin_certified": pairwise_ok,
        "witness_checked": witness_checked,
        "witness_within_EL": witness_within_EL,
        "witness_flipped": witness_flipped,
        "per_competitor": per_comp,
    }

    # Priority: concrete VIOLATED > UNKNOWN > CERTIFIED (zero false certifications!)
    if reasons_violated:
        return CheckResult(Verdict.VIOLATED, tuple(reasons_violated), p1_info, p2_meta, p3_info)
    if reasons_unknown or not (all_domains_ok and pairwise_ok and ref_matches_gold):
        return CheckResult(Verdict.UNKNOWN, tuple(reasons_unknown or ["PREREQUISITES_INCOMPLETE"]), p1_info, p2_meta, p3_info)
    return CheckResult(Verdict.CERTIFIED, ("ALL_EXACT_INVARIANTS_VERIFIED",), p1_info, p2_meta, p3_info)


def _check_empirical_receipt(payload: Mapping[str, Any]) -> CheckResult:
    """Audit a real-checkpoint empirical record (e.g., Nanbeige NPU proxy or Phase 1b BF16).

    Never falsely certifies an uncertified neural checkpoint:
      - If verified exact_match is False or finite is False -> VIOLATED.
      - Otherwise -> UNKNOWN with explicit missing-prerequisite reason codes.
    """
    finite = payload.get("finite")
    exact_match = payload.get("exact_match")
    schema_valid = payload.get("schema_valid")
    is_proxy = bool(payload.get("is_quantized_proxy", False))
    n_loops = payload.get("n_loops")

    p2_meta = {
        "sufficient_for_certification": False,
        "n_loops": n_loops,
        "exit_norm": payload.get("exit_norm"),
        "exit_adj_cos": payload.get("exit_adj_cos"),
        "step_mult_g_k": payload.get("step_mult_g_k"),
    }
    p3_info = {
        "finite": finite,
        "schema_valid": schema_valid,
        "exact_match": exact_match,
    }
    p1_info = {
        "has_certified_global_lipschitz": bool(payload.get("has_certified_global_lipschitz", False)),
        "has_certified_kernel_eta": bool(payload.get("has_certified_kernel_eta", False)),
        "has_certified_domain_containment": bool(payload.get("has_certified_domain_containment", False)),
        "is_quantized_proxy": is_proxy,
    }

    viol: list[str] = []
    if finite is False:
        viol.append("NON_FINITE_LOGITS")
    if schema_valid is False:
        viol.append("SCHEMA_INVALID")
    if exact_match is False:
        viol.append("VERIFIED_DECISION_MISMATCH")
    if viol:
        return CheckResult(Verdict.VIOLATED, tuple(viol), p1_info, p2_meta, p3_info, rigor_tier="EMPIRICAL_OBSERVATION")

    unk: list[str] = []
    if not p1_info["has_certified_global_lipschitz"]:
        unk.append("MISSING_CERTIFIED_GLOBAL_LIPSCHITZ")
    if not p1_info["has_certified_kernel_eta"]:
        unk.append("MISSING_CERTIFIED_KERNEL_ETA")
    if not p1_info["has_certified_domain_containment"]:
        unk.append("MISSING_CERTIFIED_DOMAIN_CONTAINMENT")
    if is_proxy:
        unk.append("PROXY_CHECKPOINT_NOT_BF16_43")
    if exact_match is not True:
        unk.append("MISSING_VERIFIED_OUTCOME")
    if not unk:
        unk.append("EMPIRICAL_MODE_CANNOT_ISSUE_FORMAL_CERTIFICATE")
    return CheckResult(Verdict.UNKNOWN, tuple(unk), p1_info, p2_meta, p3_info, rigor_tier="EMPIRICAL_OBSERVATION")
