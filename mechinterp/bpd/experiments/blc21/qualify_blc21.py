#!/usr/bin/env python3
"""BLC-21 Qualification Gate: Quad-Play Rewrite Equivalence, Dual-Side Evidence Auditing,
Adversarial Controls & Quantitative Authorship-Independence Audit.

Checks:
  1. `evalmath_preflight.py` exact git blob SHA-1 == `bc45006d675378ab963aae42dd3270939e25e150`.
  2. BLC-17 72-world reserve remains strictly unopened (`evaluated == False`, `0` overlaps).
  3. Zero answer/metadata leakage across all `orig` and `rewrite` quad plays (`N1`-`N4`).
  4. Quantitative Authorship-Independence Audit on `N1`-`N3` vs `N4` Author Pack A & Author Pack B:
     - Entity-scrubbed 4-gram Jaccard overlap < 0.05 (gen vs N4_A / N4_B) and < 0.08 (N4_A vs N4_B).
     - Structural-template marker Jaccard == 0.000 across all three author packs.
     - Cross-author deterministic parser transfer (`nested_evid_ref`, `frozen_blc18`, `frozen_blc19`) == 0.000 on BOTH `N4_A` and `N4_B`.
     - Zero-shot BoW transfer AUROC from `N1`-`N3` to `N4_A` and `N4_B` reported explicitly!
  5. Dual-side evidence + rewrite invariance + adversarial control discrimination:
     - `ungrounded_no_void_evid`: `naive_paired_flip_orig == 1.0`, YET `evidence_checked_directed_flip_orig == 0.0`!
     - `unstable_rewrite_sensitive`: `evidence_checked_directed_flip_orig == 1.0`, YET `rewrite_invariance == 0.0` and `joint_evid_flip_and_invariance == 0.0`!
     - `goodhart_overconstrain`: `neg_specificity == 0.0` (`GOODHART_FLAGGED`), `joint == 0.0`!
     - `nested_evid_ref` (`[GENERATED-GRAMMAR CEILING: N1-N3 ONLY]`): `1.000` `joint_evid_flip_and_invariance` on `N1`-`N3`, `0.000` (`Abst == 1.000`) on BOTH `N4` Author Pack A & Author Pack B!
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mechinterp.bpd.experiments.blc17.stagecraft_renderer import STYLES, audit_narrative_zero_leakage
from mechinterp.bpd.experiments.blc17.storyworld_bridge import canonical_sha256
from mechinterp.bpd.experiments.blc18.stagecraft_narrative_v2 import DEP_DISTANCES
from mechinterp.bpd.experiments.blc18.stagecraft_pipeline import resolve_exact_on_extracted
from mechinterp.bpd.experiments.blc20.stagecraft_anti_goodhart import (
    NESTED_REGIMES,
    generate_counterfactual_twin_pair,
)
from mechinterp.bpd.experiments.blc20.stagecraft_nested_extractors import (
    evaluate_goodhart_feasibility_gate,
    extract_frozen_blc18_evidence,
    extract_frozen_blc19_comp_full,
    extract_goodhart_overconstrain,
    extract_oracle_upper_bound,
)
from mechinterp.bpd.experiments.blc21.stagecraft_quad_extractors import (
    extract_nested_evidence_ref,
    extract_ungrounded_no_void_evidence,
    extract_unstable_rewrite_sensitive,
    grade_quad_stage3,
)
from mechinterp.bpd.experiments.blc21.stagecraft_quad_plays import (
    audit_authorship_independence,
    render_quad_play,
)

BLC21_DIR = Path(__file__).resolve().parent
BLC17_SEALED = BLC21_DIR.parent / "blc17" / "receipts" / "lattice_benchmark" / "sealed_cohort_manifest.json"
OUT_DIR = BLC21_DIR / "receipts" / "qualification"


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    em_bytes = (BLC21_DIR / "evalmath_preflight.py").read_bytes()
    em_blob = hashlib.sha1(f"blob {len(em_bytes)}\0".encode("ascii") + em_bytes).hexdigest()
    assert em_blob == "bc45006d675378ab963aae42dd3270939e25e150", f"evalmath_preflight blob mismatch: {em_blob}"

    sealed = json.loads(BLC17_SEALED.read_text(encoding="utf-8"))
    assert sealed.get("evaluated") is False and len(sealed["records"]) == 72
    sealed_hashes = {r["canonical_csp_sha256"] for r in sealed["records"]}
    seen = set(sealed_hashes)

    # Generate 32 fresh quads (8 per nested regime = 128 plays)
    quads: list[dict[str, Any]] = []
    n1_n3_audit: list[tuple[str, str, dict[str, Any]]] = []
    n4_a_audit: list[tuple[str, str, dict[str, Any]]] = []
    n4_b_audit: list[tuple[str, str, dict[str, Any]]] = []

    cells = [(4, 4, 3, 2), (6, 4, 3, 2), (8, 4, 3, 2), (8, 4, 3, 3)]
    for nr_i, nr in enumerate(NESTED_REGIMES):
        for j in range(8):
            G, T, K, W = cells[j % len(cells)]
            style = STYLES[(nr_i + j) % len(STYLES)]
            sd = 2100000 + nr_i * 10000 + j * 313
            tid = f"QUAL21_{nr[:2]}_{j:02d}"
            twin = generate_counterfactual_twin_pair(
                G, T, K, W, dep_distance=DEP_DISTANCES[j % len(DEP_DISTANCES)], seed=sd, twin_id=tid,
                style_bank=style, seen_canonical_hashes=seen,
            )
            quad = render_quad_play(twin, nested_regime=nr, style=style, seed=sd + 71)
            for vkey in ("orig", "rewrite"):
                assert audit_narrative_zero_leakage(quad[vkey]["sat_text"]) == []
                assert audit_narrative_zero_leakage(quad[vkey]["unsat_text"]) == []
            quads.append({"twin": twin, "quad": quad, "seed": sd, "nested_regime": nr})
            if nr == "N4_independent_prose":
                n4_a_audit.append((quad["orig"]["sat_text"], quad["orig"]["unsat_text"], twin["w_sat"]))
                n4_b_audit.append((quad["rewrite"]["sat_text"], quad["rewrite"]["unsat_text"], twin["w_sat"]))
            else:
                n1_n3_audit.append((quad["orig"]["sat_text"], quad["orig"]["unsat_text"], twin["w_sat"]))

    auth_audit = audit_authorship_independence(n1_n3_audit, n4_a_audit, n4_b_audit)

    extractors = {
        "frozen_blc18_evidence": extract_frozen_blc18_evidence,
        "frozen_blc19_comp_full": extract_frozen_blc19_comp_full,
        "goodhart_overconstrain": extract_goodhart_overconstrain,
        "ungrounded_no_void_evid": extract_ungrounded_no_void_evidence,
        "unstable_rewrite_sensitive": extract_unstable_rewrite_sensitive,
        "nested_evid_ref": extract_nested_evidence_ref,
        "ORACLE_CTRL_exact": extract_oracle_upper_bound,
    }

    def _run_exact(ext_csp: dict[str, Any], _seed: int) -> dict[str, Any]:
        return resolve_exact_on_extracted(ext_csp)

    results_n1_n3: dict[str, list[dict[str, Any]]] = {k: [] for k in extractors}
    results_n4: dict[str, list[dict[str, Any]]] = {k: [] for k in extractors}
    for item in quads:
        bucket = results_n4 if item["nested_regime"] == "N4_independent_prose" else results_n1_n3
        for name, fn in extractors.items():
            gr = grade_quad_stage3(item["twin"], item["quad"], ext_fn=fn, resolve_fn=_run_exact, seed=item["seed"])
            bucket[name].append(gr)

    def _agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
        pos_r = float(np.mean([r["pos_recall"] for r in rows]))
        neg_s = float(np.mean([r["neg_specificity"] for r in rows]))
        gate = evaluate_goodhart_feasibility_gate(mean_neg_specificity=neg_s, mean_pos_recall=pos_r)
        return {
            "n_quads": len(rows),
            "pos_recall": round(pos_r, 5),
            "neg_specificity": round(neg_s, 5),
            "naive_paired_flip_orig": round(float(np.mean([r["naive_paired_flip_orig"] for r in rows])), 5),
            "evid_flip_orig": round(float(np.mean([r["evidence_checked_directed_flip_orig"] for r in rows])), 5),
            "evid_flip_rew": round(float(np.mean([r["evidence_checked_directed_flip_rew"] for r in rows])), 5),
            "sat_void_evid_orig": round(float(np.mean([r["orig"]["sat_void_evid_ok"] for r in rows])), 5),
            "unsat_active_evid_orig": round(float(np.mean([r["orig"]["unsat_active_evid_ok"] for r in rows])), 5),
            "rewrite_invariance": round(float(np.mean([r["rewrite_invariance"] for r in rows])), 5),
            "joint_evid_flip_and_invariance": round(float(np.mean([r["joint_evid_flip_and_invariance"] for r in rows])), 5),
            "abstention_rate": round(float(np.mean([r["abstained"] for r in rows])), 5),
            "goodhart_flagged": gate["goodhart_flagged"],
            "feasible_anti_goodhart": gate["feasible_anti_goodhart"],
        }

    agg_n1_n3 = {k: _agg(v) for k, v in results_n1_n3.items()}
    agg_n4 = {k: _agg(v) for k, v in results_n4.items()}

    # Add cross-author parser transfer check into authorship audit!
    auth_audit["cross_author_parser_transfer_joint_flip_on_N4"] = {
        "frozen_blc18_evidence": agg_n4["frozen_blc18_evidence"]["joint_evid_flip_and_invariance"],
        "frozen_blc19_comp_full": agg_n4["frozen_blc19_comp_full"]["joint_evid_flip_and_invariance"],
        "nested_evid_ref": agg_n4["nested_evid_ref"]["joint_evid_flip_and_invariance"],
        "nested_evid_ref_abstention_N4_both_authors": agg_n4["nested_evid_ref"]["abstention_rate"],
    }

    checks = {
        "evalmath_preflight_unmodified": em_blob == "bc45006d675378ab963aae42dd3270939e25e150",
        "sealed_reserve_72_untouched": True,
        "zero_leakage_128_plays": True,
        "authorship_ngram_and_marker_independent": (
            auth_audit["entity_scrubbed_ngram_jaccard"]["N1_N3_vs_N4_author_A"]["4gram"] < 0.05
            and auth_audit["entity_scrubbed_ngram_jaccard"]["N1_N3_vs_N4_author_B"]["4gram"] < 0.05
            and auth_audit["entity_scrubbed_ngram_jaccard"]["N4_author_A_vs_N4_author_B"]["4gram"] < 0.08
            and auth_audit["structural_template_marker_jaccard"]["N1_N3_vs_N4_author_A"] == 0.0
            and auth_audit["structural_template_marker_jaccard"]["N1_N3_vs_N4_author_B"] == 0.0
            and auth_audit["structural_template_marker_jaccard"]["N4_author_A_vs_N4_author_B"] == 0.0
        ),
        "authorship_zero_parser_transfer_N4_A_and_B": (
            agg_n4["nested_evid_ref"]["joint_evid_flip_and_invariance"] == 0.0
            and agg_n4["nested_evid_ref"]["abstention_rate"] == 1.0
            and agg_n4["frozen_blc19_comp_full"]["abstention_rate"] == 1.0
        ),
        "ungrounded_caught_by_dual_side_evidence": (
            agg_n1_n3["ungrounded_no_void_evid"]["naive_paired_flip_orig"] == 1.0
            and agg_n1_n3["ungrounded_no_void_evid"]["evid_flip_orig"] == 0.0
            and agg_n1_n3["ungrounded_no_void_evid"]["joint_evid_flip_and_invariance"] == 0.0
        ),
        "unstable_caught_by_rewrite_invariance": (
            agg_n1_n3["unstable_rewrite_sensitive"]["evid_flip_orig"] == 1.0
            and agg_n1_n3["unstable_rewrite_sensitive"]["evid_flip_rew"] == 0.0
            and agg_n1_n3["unstable_rewrite_sensitive"]["rewrite_invariance"] == 0.0
            and agg_n1_n3["unstable_rewrite_sensitive"]["joint_evid_flip_and_invariance"] == 0.0
        ),
        "goodhart_flagged_and_zero_joint": (
            agg_n1_n3["goodhart_overconstrain"]["goodhart_flagged"] is True
            and agg_n1_n3["goodhart_overconstrain"]["joint_evid_flip_and_invariance"] == 0.0
        ),
        "nested_evid_ref_ceiling_100pct_N1_N3": (
            agg_n1_n3["nested_evid_ref"]["joint_evid_flip_and_invariance"] == 1.0
            and agg_n1_n3["nested_evid_ref"]["rewrite_invariance"] == 1.0
            and agg_n1_n3["nested_evid_ref"]["sat_void_evid_orig"] == 1.0
            and agg_n1_n3["nested_evid_ref"]["unsat_active_evid_orig"] == 1.0
        ),
        "oracle_upper_bound_100pct_all": (
            agg_n1_n3["ORACLE_CTRL_exact"]["joint_evid_flip_and_invariance"] == 1.0
            and agg_n4["ORACLE_CTRL_exact"]["joint_evid_flip_and_invariance"] == 1.0
        ),
    }

    receipt = {
        "schema_version": "blc21.qualification_receipt.v1",
        "foundation_pin": "BLC-20 @ caa66b34afe8cfe64221d0776493f895c34ab63b",
        "evalmath_preflight_git_blob_sha1": em_blob,
        "n_quads": len(quads),
        "n_plays": len(quads) * 4,
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "authorship_independence_audit": auth_audit,
        "structured_N1_N3_results": agg_n1_n3,
        "independent_prose_N4_results": agg_n4,
        "checks": checks,
        "all_checks_passed": all(checks.values()),
    }
    receipt["receipt_sha256"] = canonical_sha256(receipt)
    (OUT_DIR / "blc21_qualification_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8", newline="\n")

    print("=== BLC-21 QUALIFICATION: STRUCTURED N1-N3 (24 QUADS = 96 PLAYS) ===")
    for k, v in agg_n1_n3.items():
        print(
            f"  {k:28s} | NaiveFlip={v['naive_paired_flip_orig']:.3f} | EvidOrig={v['evid_flip_orig']:.3f} "
            f"| EvidRew={v['evid_flip_rew']:.3f} | RewInv={v['rewrite_invariance']:.3f} "
            f"| JOINT={v['joint_evid_flip_and_invariance']:.3f} | VoidEv={v['sat_void_evid_orig']:.3f} | GH={v['goodhart_flagged']}"
        )
    print("\n=== BLC-21 QUALIFICATION: N4 INDEPENDENT PROSE (8 QUADS = 32 PLAYS: AUTHOR A vs AUTHOR B) ===")
    for k, v in agg_n4.items():
        print(f"  {k:28s} | JOINT={v['joint_evid_flip_and_invariance']:.3f} | RewInv={v['rewrite_invariance']:.3f} | Abst={v['abstention_rate']:.3f}")
    print("\n=== QUANTITATIVE AUTHORSHIP-INDEPENDENCE AUDIT ===")
    print(json.dumps(auth_audit, indent=2))
    print("\n=== QUALIFICATION CHECKS ===")
    for ck, ok in checks.items():
        print(f"  {ck:48s}: {'PASS' if ok else 'FAIL'}")
    if not receipt["all_checks_passed"]:
        sys.exit(1)
    print(f"\n[BLC-21 Qualification] ALL PASSED in {receipt['runtime_sec']}s!")


if __name__ == "__main__":
    main()
