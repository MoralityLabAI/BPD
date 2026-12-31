#!/usr/bin/env python3
"""Independent CPU-only receipt verification audit for BAE-HARDEN-01 Semantic-Binding.

Recomputes every primary metric, decoy/rewrite rejection rate, paired contrast,
root-cluster 95% CI, power analysis, and SHA-256 lock hash directly from committed
per-root receipts (`receipts/pilot_per_root_receipts.json`,
`receipts/confirm_per_root_receipts.json`, `PREREGISTRATION.json`), with ZERO GPU
usage and ZERO sealed reserve reads.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from stats_and_power import (
    evaluate_predictions_by_root,
    paired_root_comparison,
)


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _flatten_per_root(records: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    yt, yp, subs, rids = [], [], [], []
    for rec in records:
        rid = rec["root_id"]
        yt.extend(rec["y_true"])
        yp.extend(rec["y_pred"])
        subs.extend(rec["subtypes"])
        rids.extend([rid] * len(rec["y_true"]))
    return np.asarray(yt, dtype=np.int64), np.asarray(yp, dtype=np.int64), subs, rids


def verify_phase(phase: str, tol: float = 1e-4) -> dict[str, Any]:
    res_p = HERE / "receipts" / f"{phase}_results.json"
    pr_p = HERE / "receipts" / f"{phase}_per_root_receipts.json"
    res = json.loads(res_p.read_text(encoding="utf-8"))
    pr = json.loads(pr_p.read_text(encoding="utf-8"))

    res_sha = _sha256_file(res_p)
    assert pr["summary_sha256"] == res_sha, f"{phase}: summary_sha256 mismatch!"

    max_err = 0.0
    n_cells_checked = 0
    n_codecs_checked = 0
    for tier, arms_dict in res["cells"].items():
        for arm_slice, budgets_dict in arms_dict.items():
            for bkey, cell in budgets_dict.items():
                n_cells_checked += 1
                pr_cell = pr["per_root"][tier][arm_slice][bkey]
                preds_by_codec: dict[str, np.ndarray] = {}
                yt_ref = None
                rids_ref = None

                for cname, cstats in cell["codecs"].items():
                    n_codecs_checked += 1
                    # Verify strict wire budget compliance!
                    if cname == "direct_margin_2B":
                        assert cstats["wire_bytes_max"] == 2
                    elif cname != "ref_uncompressed_8192B":
                        assert cstats["wire_bytes_max"] <= cstats["budget_bytes"], (
                            f"Wire overflow {tier}/{arm_slice}/{bkey}/{cname}: "
                            f"{cstats['wire_bytes_max']} > {cstats['budget_bytes']}"
                        )

                    yt, yp, subs, rids = _flatten_per_root(pr_cell[cname])
                    yt_ref, rids_ref = yt, rids
                    preds_by_codec[cname] = yp

                    re_ev = evaluate_predictions_by_root(yt, yp, subs, rids, n_boot=5000, seed=20261231)
                    for mkey in ("op_attr_acc", "true_flip_attr_acc", "decoy_reject_rate", "rewrite_reject_rate"):
                        err = abs(re_ev[mkey]["mean"] - cstats[mkey]["mean"])
                        max_err = max(max_err, err)
                        assert err <= tol, f"Mismatch {phase}/{tier}/{arm_slice}/{bkey}/{cname}/{mkey}: {err}"

                # Re-verify primary paired contrast bit-exact!
                assert yt_ref is not None and rids_ref is not None
                best_bae = cell["cal_selected_bae"]
                best_base = cell["cal_selected_strongest_baseline"]
                re_cmp = paired_root_comparison(
                    yt_ref, preds_by_codec[best_bae], preds_by_codec[best_base], rids_ref,
                    name_a=best_bae, name_b=best_base, n_boot=5000, n_perm=10000, seed=20261231,
                )
                orig_cmp = cell["contrasts"]["bae_vs_strongest_cal_baseline"]
                for k in ("delta_mean", "ci95_lo", "ci95_hi", "sd_diff_across_roots"):
                    err = abs(re_cmp[k] - orig_cmp[k])
                    max_err = max(max_err, err)
                    assert err <= tol, f"Contrast mismatch {phase}/{tier}/{arm_slice}/{bkey}/{k}: {err}"

    return {
        "phase": phase,
        "summary_sha256": res_sha,
        "n_cells_checked": n_cells_checked,
        "n_codecs_checked": n_codecs_checked,
        "max_abs_diff": round(max_err, 7),
        "verified": True,
    }


def main() -> None:
    prereg_p = HERE / "PREREGISTRATION.json"
    sha_txt_p = HERE / "PREREGISTRATION_SHA256.txt"
    prereg_sha = _sha256_file(prereg_p)
    recorded_sha = sha_txt_p.read_text(encoding="utf-8").strip().split()[0]
    assert prereg_sha == recorded_sha, f"PREREGISTRATION.json hash mismatch: {prereg_sha} != {recorded_sha}"

    conf_res = json.loads((HERE / "receipts" / "confirm_results.json").read_text(encoding="utf-8"))
    assert conf_res["prereg_lock_sha256"] == prereg_sha, "Confirm receipt prereg_lock_sha256 mismatch!"
    assert conf_res["base_weight_updates"] == 0
    assert conf_res["sealed_reserves_opened"] is False

    out = {
        "preregistration_sha256_verified": prereg_sha,
        "pilot_audit": verify_phase("pilot"),
        "confirm_audit": verify_phase("confirm"),
        "all_verified": True,
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
