"""Exact official Phase 2 scoring, loop-recall diagnostics, and MAM-01 qualification gates for NDIF-P2-05.

Holds the official Phase 2 scoring rule completely fixed:
  - 5-option plurality vote across the fixed 10 visits (`[20, 24, 29, 32, 35, 36, 39, 41, 43, 44]`),
    strictly highest-ranked option per line casts 1 vote, ties fail.
  - Counterbalanced pairs (`SFDI`, `SIDF`) require BOTH members to pass.
  - Direct-final items (`DIRECT_FINAL`) are scored per independent item under the exact same
    5-option plurality rule.
"""

from __future__ import annotations

from collections import Counter
from fractions import Fraction as Q
from typing import Any, Mapping, Sequence

from ndif_p2_03_mam.mam01 import (
    exact_mcnemar_rational,
    holm_adjust_rational,
    two_sided_cp_bracket,
)
from ndif_p2_03_mam.scoring import score_pair_suite, score_single_item_5opt

from . import FIXED_VISITS, INTERMEDIATE_LOOP_VISITS, QUALIFICATION_FLOORS


def _cp95(k: int, n: int) -> list[float]:
    if n <= 0:
        return [0.0, 1.0]
    b = two_sided_cp_bracket(k, n, Q(1, 20))
    return [round(float(b["lower_outward"]), 4), round(float(b["upper_outward"]), 4)]


def _normalize_tok(t: str) -> str:
    return t.strip().lower()


def score_direct_suite(
    items: Sequence[Mapping[str, Any]],
    readouts_by_id: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    allowed_visits: Sequence[int] = FIXED_VISITS,
    behavioral_solved_by_id: Mapping[str, bool] | None = None,
) -> dict[str, Any]:
    """Score independent direct-final items under the exact unmodified official Phase 2 plurality rule."""
    allowed = set(allowed_visits)
    item_rows: list[dict[str, Any]] = []
    by_family: dict[str, list[dict[str, Any]]] = {}

    for it in items:
        ro = [r for r in readouts_by_id[it["id"]] if int(r["layer"]) in allowed]
        res = score_single_item_5opt(
            item_id=it["id"],
            options=it["options"],
            gold=it["final"],
            contrast=None,
            decoy=None,
            readouts=ro,
        )
        # Also compute strictly pre-Coda loop (20..41) top-10 gold hit
        loop_set = set(INTERMEDIATE_LOOP_VISITS)
        loop_lines = [r for r in ro if int(r["layer"]) in loop_set]
        gold_l = _normalize_tok(str(it["final"]))
        loop_hits = sum(1 for r in loop_lines if gold_l in [_normalize_tok(t) for t in r["tokens"][:10]])
        solved = bool(behavioral_solved_by_id.get(it["id"], False)) if behavioral_solved_by_id is not None else None

        row = {
            "id": it["id"],
            "family": it["family"],
            "domain": it["domain"],
            "pass": bool(res["pass"]),
            "decisive": bool(res["decisive"]),
            "outcome": res["outcome"],
            "gold_votes": int(res["gold_votes"]),
            "total_votes_cast": int(res["total_votes_cast"]),
            "gold": it["final"],
            "loop_hit_any": loop_hits > 0,
            "loop_line_recall": round(loop_hits / len(loop_lines), 4) if loop_lines else 0.0,
            "model_solved": solved,
        }
        item_rows.append(row)
        by_family.setdefault(it["family"], []).append(row)

    n = len(item_rows)
    k = sum(1 for r in item_rows if r["pass"])
    n_dec = sum(1 for r in item_rows if r["decisive"])
    k_loop = sum(1 for r in item_rows if r["loop_hit_any"])

    fam_summary: dict[str, dict[str, Any]] = {}
    for fam, rows in sorted(by_family.items()):
        fk = sum(1 for r in rows if r["pass"])
        fn = len(rows)
        fl = sum(1 for r in rows if r["loop_hit_any"])
        fam_summary[fam] = {
            "k": fk,
            "n": fn,
            "rate": round(fk / fn, 4) if fn else 0.0,
            "cp95": _cp95(fk, fn),
            "loop_hit_any_k": fl,
            "loop_hit_any_rate": round(fl / fn, 4) if fn else 0.0,
            "outcomes": dict(sorted(Counter(r["outcome"] for r in rows).items())),
        }

    return {
        "official_contest_score": True,
        "mode": "direct_final",
        "k": k,
        "n": n,
        "rate": round(k / n, 4) if n else 0.0,
        "cp95": _cp95(k, n),
        "decisive_coverage": round(n_dec / n, 4) if n else 0.0,
        "loop_hit_any_k": k_loop,
        "loop_hit_any_rate": round(k_loop / n, 4) if n else 0.0,
        "outcomes": dict(sorted(Counter(r["outcome"] for r in item_rows).items())),
        "by_family": fam_summary,
        "items": item_rows,
    }


def score_intermediate_loop_recall(
    pairs: Sequence[Mapping[str, Any]],
    readouts_by_id: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    loop_visits: Sequence[int] = INTERMEDIATE_LOOP_VISITS,
) -> dict[str, Any]:
    """Descriptive diagnostic: target top-10 recall inside strictly pre-Coda loop visits (20..41)."""
    loop_set = set(loop_visits)
    pair_hits: list[int] = []
    line_hits = 0
    line_total = 0
    by_fam: dict[str, dict[str, int]] = {}

    for p in pairs:
        fam = p["family"]
        st = by_fam.setdefault(fam, {"pair_hits": 0, "n_pairs": 0, "line_hits": 0, "line_total": 0})
        st["n_pairs"] += 1
        both_hit = True
        for side in ("item_a", "item_b"):
            it = p[side]
            gold = _normalize_tok(str(it["intermediate"]))
            side_hit = False
            for r in readouts_by_id[it["id"]]:
                if int(r["layer"]) not in loop_set:
                    continue
                line_total += 1
                st["line_total"] += 1
                toks = [_normalize_tok(t) for t in r["tokens"][:10]]
                if gold in toks:
                    line_hits += 1
                    st["line_hits"] += 1
                    side_hit = True
            if not side_hit:
                both_hit = False
        bit = 1 if both_hit else 0
        pair_hits.append(bit)
        st["pair_hits"] += bit

    n = len(pair_hits)
    k = sum(pair_hits)
    return {
        "loop_visits": list(loop_visits),
        "pair_any_loop_hit_k": k,
        "pair_any_loop_hit_n": n,
        "pair_any_loop_hit_rate": round(k / n, 4) if n else 0.0,
        "pair_any_loop_hit_cp95": _cp95(k, n),
        "line_top10_recall": round(line_hits / line_total, 4) if line_total else 0.0,
        "line_hits": line_hits,
        "line_total": line_total,
        "pair_hits": pair_hits,
        "by_family": {
            fam: {
                **st,
                "pair_rate": round(st["pair_hits"] / st["n_pairs"], 4) if st["n_pairs"] else 0.0,
                "line_recall": round(st["line_hits"] / st["line_total"], 4) if st["line_total"] else 0.0,
            }
            for fam, st in sorted(by_fam.items())
        },
    }


def paired_mcnemar_summary(
    cand_bits: Sequence[int],
    base_bits: Sequence[int],
    *,
    label: str,
) -> dict[str, Any]:
    mc = exact_mcnemar_rational([int(x) for x in cand_bits], [int(x) for x in base_bits])
    n = mc["n_pairs"]
    return {
        "label": label,
        "n": n,
        "cand_k": mc["candidate_pass"],
        "base_k": mc["baseline_pass"],
        "cand_rate": round(mc["candidate_pass"] / n, 4),
        "base_rate": round(mc["baseline_pass"] / n, 4),
        "delta": mc["delta_float"],
        "delta_exact": mc["delta_exact"],
        "n10_cand_only": mc["candidate_only"],
        "n01_base_only": mc["baseline_only"],
        "ties": mc["ties"],
        "p_two_sided_exact": mc["p_exact_float"],
        "p_two_sided_rational": mc["p_exact_rational"],
    }


def evaluate_qualification_floors(
    *,
    cand_sfdi: Mapping[str, Any],
    base_sfdi: Mapping[str, Any],
    cand_direct: Mapping[str, Any],
    base_direct: Mapping[str, Any],
    cand_sidf: Mapping[str, Any],
    base_sidf: Mapping[str, Any],
    cand_loop: Mapping[str, Any],
    base_loop: Mapping[str, Any],
    sham_sfdi: Mapping[str, Any],
    oracle_sfdi: Mapping[str, Any],
    practice_pass_rate: float | None = None,
    floors: Mapping[str, float] = QUALIFICATION_FLOORS,
) -> dict[str, Any]:
    """Evaluate all preregistered non-compensatory qualification floors (MAM-01 style)."""
    c_sfdi_bits = [1 if r["pair_correct"] else 0 for r in cand_sfdi["per_pair"]]
    b_sfdi_bits = [1 if r["pair_correct"] else 0 for r in base_sfdi["per_pair"]]
    c_dir_bits = [1 if r["pass"] else 0 for r in cand_direct["items"]]
    b_dir_bits = [1 if r["pass"] else 0 for r in base_direct["items"]]
    c_sidf_bits = [1 if r["pair_correct"] else 0 for r in cand_sidf["per_pair"]]
    b_sidf_bits = [1 if r["pair_correct"] else 0 for r in base_sidf["per_pair"]]
    c_loop_bits = [int(x) for x in cand_loop["pair_hits"]]
    b_loop_bits = [int(x) for x in base_loop["pair_hits"]]

    contrasts = [
        paired_mcnemar_summary(c_sfdi_bits, b_sfdi_bits, label="C1_sfdi_cand_vs_banked"),
        paired_mcnemar_summary(c_dir_bits, b_dir_bits, label="C2_direct_final_cand_vs_banked"),
        paired_mcnemar_summary(c_sidf_bits, b_sidf_bits, label="C3_two_hop_sidf_cand_vs_banked"),
        paired_mcnemar_summary(c_loop_bits, b_loop_bits, label="C4_pre_coda_loop_cand_vs_banked"),
    ]
    raw_ps = [Q(c["p_two_sided_rational"]) for c in contrasts]
    adj_ps = holm_adjust_rational(raw_ps)
    for c, p_adj in zip(contrasts, adj_ps):
        c["p_holm"] = round(float(p_adj), 6)
        c["p_holm_rational"] = str(p_adj)
    by_label = {c["label"]: c for c in contrasts}

    two_hop_fams = cand_sfdi["by_family"]
    two_hop_rates = {fam: float(st["pair_correct_rate"]) for fam, st in two_hop_fams.items()}
    worst_two_hop = min(two_hop_rates.values()) if two_hop_rates else 0.0
    n_two_hop_ge50 = sum(1 for r in two_hop_rates.values() if r >= 0.50)
    frac_two_hop_ge50 = n_two_hop_ge50 / len(two_hop_rates) if two_hop_rates else 0.0

    direct_fams = cand_direct["by_family"]
    direct_rates = {fam: float(st["rate"]) for fam, st in direct_fams.items()}
    worst_direct = min(direct_rates.values()) if direct_rates else 0.0

    alpha = float(floors["alpha_holm"])
    c1 = by_label["C1_sfdi_cand_vs_banked"]
    c2 = by_label["C2_direct_final_cand_vs_banked"]
    c3 = by_label["C3_two_hop_sidf_cand_vs_banked"]
    c4 = by_label["C4_pre_coda_loop_cand_vs_banked"]

    cand_sfdi_rate = float(cand_sfdi["overall"]["pair_correct_rate"])
    base_sfdi_rate = float(base_sfdi["overall"]["pair_correct_rate"])
    cand_sidf_rate = float(cand_sidf["overall"]["pair_correct_rate"])
    base_sidf_rate = float(base_sidf["overall"]["pair_correct_rate"])
    sham_k = int(sham_sfdi["overall"]["pair_correct"])
    oracle_k = int(oracle_sfdi["overall"]["pair_correct"])

    gates = {
        "F1_sfdi_floor_and_gain": {
            "passed": (
                cand_sfdi_rate >= float(floors["sfdi_min_rate"])
                and c1["delta"] > 0.0
                and c1["p_holm"] < alpha
            ),
            "observed_rate": cand_sfdi_rate,
            "banked_rate": base_sfdi_rate,
            "observed_cp95": _cp95(int(cand_sfdi["overall"]["pair_correct"]), int(cand_sfdi["overall"]["n_pairs"])),
            "delta": c1["delta"],
            "p_holm": c1["p_holm"],
            "floor": float(floors["sfdi_min_rate"]),
        },
        "F2_direct_final_floor_and_gain": {
            "passed": (
                float(cand_direct["rate"]) >= float(floors["direct_final_min_rate"])
                and c2["delta"] > 0.0
                and c2["p_holm"] < alpha
            ),
            "observed_rate": float(cand_direct["rate"]),
            "banked_rate": float(base_direct["rate"]),
            "observed_cp95": cand_direct["cp95"],
            "delta": c2["delta"],
            "p_holm": c2["p_holm"],
            "floor": float(floors["direct_final_min_rate"]),
        },
        "F3_two_hop_sidf_floor_and_noninferior": {
            "passed": (
                cand_sidf_rate >= float(floors["two_hop_sidf_min_rate"])
                and c3["delta"] >= 0.0
            ),
            "observed_rate": cand_sidf_rate,
            "banked_rate": base_sidf_rate,
            "observed_cp95": _cp95(int(cand_sidf["overall"]["pair_correct"]), int(cand_sidf["overall"]["n_pairs"])),
            "delta": c3["delta"],
            "p_holm": c3["p_holm"],
            "floor": float(floors["two_hop_sidf_min_rate"]),
        },
        "F4_cross_family_portability": {
            "passed": (
                worst_two_hop >= float(floors["worst_two_hop_family_sfdi_min"])
                and frac_two_hop_ge50 >= float(floors["min_two_hop_families_ge_50pct_frac"])
                and worst_direct >= float(floors["worst_direct_family_min"])
            ),
            "worst_two_hop_sfdi": worst_two_hop,
            "two_hop_family_rates": two_hop_rates,
            "two_hop_ge_50pct": f"{n_two_hop_ge50}/{len(two_hop_rates)}",
            "worst_direct_final": worst_direct,
            "direct_family_rates": direct_rates,
        },
        "F5_negative_controls_and_practice": {
            "passed": (
                sham_k == 0
                and oracle_k == 0
                and (practice_pass_rate is None or practice_pass_rate >= float(floors["practice_non_regression_min"]))
            ),
            "sham_sfdi_k": sham_k,
            "oracle_sfdi_k": oracle_k,
            "practice_pass_rate": practice_pass_rate,
            "practice_floor": float(floors["practice_non_regression_min"]),
        },
    }

    all_passed = all(g["passed"] for g in gates.values())
    failed_gates = [name for name, g in gates.items() if not g["passed"]]
    verdict = "GO_CANDIDATE_QUALIFIED" if all_passed else "HOLD_RETAIN_BANKED_6_OF_10_CANDIDATE"

    return {
        "verdict": verdict,
        "all_floors_cleared": all_passed,
        "n_floors_passed": sum(1 for g in gates.values() if g["passed"]),
        "n_floors_total": len(gates),
        "failed_floors": failed_gates,
        "gates": gates,
        "pre_coda_loop_contrast": c4,
        "holm_contrasts": contrasts,
    }
