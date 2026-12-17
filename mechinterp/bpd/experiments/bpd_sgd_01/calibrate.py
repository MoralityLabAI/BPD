"""Freeze fit-only curvature, covariance and AdamW projections before assessment."""

import argparse
import json
from pathlib import Path

import numpy as np

from .adamw import predict


def calibrate(fit, hvps):
    if len(hvps) != 3 or any(
        h["seed"] != fit["seed"] or h["rank"] != fit["rank"]
        or h["source_sha256"] != fit["source_sha256"]
        or h["roots"][0]["question_sha256"] != fit["roots"][i]["question_sha256"]
        for i, h in enumerate(hvps)
    ):
        raise ValueError("curvature must use the first three fit-only roots on the same basis")
    output = {k: fit[k] for k in ("seed", "rank", "summaries", "source_sha256")}
    output["fit_root_ids"] = [r["id"] for r in fit["roots"]]
    output["mean_hessian"] = {}
    output["adamw_prediction"] = {}
    for basis in fit["summaries"]:
        h = np.mean([next(r["projected"] for r in v["curvature"] if r["basis"] == basis)
                     for v in hvps], axis=0)
        h = (h + h.T) / 2
        output["mean_hessian"][basis] = h.tolist()
        gradients = [r["projected"][basis] for r in fit["roots"]]
        output["adamw_prediction"][basis] = [
            predict(gradients, h, steps, lr) for steps, lr in ((2, 0.0001), (4, 0.00005))
        ]
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fit", type=Path)
    parser.add_argument("hvps", type=Path, nargs=3)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    fit, *hvps = [json.loads(p.read_text(encoding="utf-8")) for p in (args.fit, *args.hvps)]
    result = calibrate(fit, hvps)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
