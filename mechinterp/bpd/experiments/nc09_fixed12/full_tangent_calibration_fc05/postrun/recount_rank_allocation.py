"""Recount published FC05 development task outcomes without running any model."""

import argparse
import csv
import hashlib
import io
import json
from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from statistics import mean
from zipfile import ZipFile


SOURCE_COMMIT = "f5e846895b355a1bf78b5613e7442d36f03eb92c"
RESULTS = Path(__file__).resolve().parents[1] / "results"
SOURCE_HASHES = {
    "FC05_PER_ROOT.csv": "d5607f24b71f7b5c0ee2d055508116a5cb65d2ae86718ba0db7a18cb8b199326",
    "FC05_TASK_RECEIPT_AUDIT.json": "1b0f77bf8860c9b7dbc348ff5d3b27929509f9c38785422d0ccaf4237986ce49",
    "FC05_ORIGINAL_SHA256.csv": "ca430b7c8fc137271a9208f97372ecd37fd66c7c6d73d558939cea1abc619c34",
}
ARCHIVE_HASH = "44b7ec94472b11444d7c71fc9668740d925c76367b27f51c0921556d93769986"
ROOT_IDS = set(range(16000, 16059))
TASK_CASES = 1024
MARGIN = Decimal("0.020")
AUDIT_TOLERANCE = Decimal("0.000001")
SHAMS = tuple(f"sham_{index}" for index in range(8))
COMPARISONS = ("dose_matched_flat3", "mean_matched_sham", "best_nll_sham", "flat4")


@dataclass(frozen=True)
class Root:
    seed: int
    ranks: tuple[int, int, int, int]
    published: dict[str, Decimal]
    nll: dict[str, Decimal]

    @property
    def best_sham(self):
        return min(SHAMS, key=self.nll.__getitem__)


def read_locked(name):
    raw = (RESULTS / name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE_HASHES[name]:
        raise ValueError(f"published evidence SHA-256 mismatch: {name}")
    return raw.decode("utf-8")


def load_roots():
    original = list(csv.DictReader(io.StringIO(read_locked("FC05_PER_ROOT.csv"))))
    published_audit = json.loads(read_locked("FC05_TASK_RECEIPT_AUDIT.json"), parse_float=Decimal)
    audit_rows = published_audit["per_root"]
    audits = {row["root"]: row for row in audit_rows}
    if (len(original) != 59 or len(audit_rows) != 59 or set(audits) != ROOT_IDS
            or {int(row["root"]) for row in original} != ROOT_IDS or not published_audit["passed"]):
        raise ValueError("expected the complete 59-root audited development cohort")
    roots = []
    for row in original:
        seed = int(row["root"])
        audit = audits[seed]
        if (row["eligible"] != "True" or row["errors"] or row["selected_shams"] != "8"
                or not all(audit[key] for key in ("eligible", "task_audit_complete", "task_audit_passed",
                                                  "task_inputs_match_registered_seed", "task_labels_match_input_oracle"))
                or audit["technical_errors"] or audit["root_json_sha256"] != row["original_json_sha256"]):
            raise ValueError(f"root {seed} failed audit binding")
        ranks = tuple(json.loads(row["rank_tuple"]))
        if len(ranks) != 4 or sum(ranks) != 12 or min(ranks) <= 0:
            raise ValueError(f"invalid selected rank tuple at root {seed}")
        published = {
            "dose_matched_flat3": Decimal(row["D_dose_flat3_minus_dp12"]),
            "mean_matched_sham": Decimal(row["S_mean_sham_minus_dp12"]),
            "flat4": -Decimal(row["F_dp12_minus_flat4"]),
        }
        nll = audit["recomputed_nll"]
        if set(nll) != {"clean", "dp12", "flat3", "flat3_dose", "flat4", "reverse", *SHAMS}:
            raise ValueError(f"missing or unexpected audited task arms at root {seed}")
        recomputed = {"dose_matched_flat3": nll["flat3_dose"], "flat4": nll["flat4"],
                      "mean_matched_sham": mean(nll[sham] for sham in SHAMS)}
        for arm, loss in recomputed.items():
            if abs(loss - nll["dp12"] - published[arm]) > AUDIT_TOLERANCE:
                raise ValueError(f"CSV and independently audited {arm} disagree at root {seed}")
        roots.append(Root(seed, ranks, published, nll))
    return sorted(roots, key=lambda root: root.seed)


def signs(values):
    return {"n": len(values), "wins": sum(x > 0 for x in values),
            "losses": sum(x < 0 for x in values), "ties": sum(x == 0 for x in values)}


def nll_summary(contrasts):
    effects = [effect for effect, _, _ in contrasts]
    return {**signs(effects), "mean_comparator_minus_dp12_nats": float(mean(effects)),
            "mean_dp12_nll": float(mean(dp12 for _, dp12, _ in contrasts)),
            "mean_comparator_nll": float(mean(control for _, _, control in contrasts)),
            "above_0_020": sum(x > MARGIN for x in effects),
            "below_minus_0_020": sum(x < -MARGIN for x in effects)}


def references(root):
    return {"dose_matched_flat3": ("flat3_dose",), "mean_matched_sham": SHAMS,
            "best_nll_sham": (root.best_sham,), "flat4": ("flat4",),
            **{sham: (sham,) for sham in SHAMS}}


def contrast(root, name):
    dp12 = root.nll["dp12"]
    control = mean(root.nll[arm] for arm in references(root)[name])
    return root.published.get(name, control - dp12), dp12, control


def load_task_archive(path, roots):
    """Read only the 59 hash-locked development task members from the original ZIP."""
    import numpy as np

    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != ARCHIVE_HASH:
            raise ValueError("expected the original published FC05 calibration ZIP")
    manifest = list(csv.DictReader(io.StringIO(read_locked("FC05_ORIGINAL_SHA256.csv"))))
    task_members = {int(row["root"]): row for row in manifest if row["kind"] == "task_archive"}
    if set(task_members) != ROOT_IDS:
        raise ValueError("original task archive roster differs from registered development roots")
    correctness = {}
    with ZipFile(path) as archive:
        members = defaultdict(list)
        for info in archive.infolist():
            members[Path(info.filename).name].append(info)
        for root in roots:
            item = task_members[root.seed]
            if item["file"] != f"nc09_fc05_root_{root.seed}_task.npz":
                raise ValueError(f"unexpected task member for root {root.seed}")
            candidates = members[item["file"]]
            if len(candidates) != 1 or candidates[0].file_size != int(item["size_bytes"]):
                raise ValueError(f"missing, duplicate, or wrong-sized member for root {root.seed}")
            raw = archive.read(candidates[0])
            if hashlib.sha256(raw).hexdigest() != item["sha256"]:
                raise ValueError(f"task member SHA-256 mismatch at root {root.seed}")
            with np.load(io.BytesIO(raw), allow_pickle=False) as arrays:
                labels = arrays["labels"]
                if labels.shape != (TASK_CASES,) or not np.isin(labels, (0, 1)).all():
                    raise ValueError(f"invalid binary task labels at root {root.seed}")
                predictions = {}
                for arm, expected_nll in root.nll.items():
                    if arm == "clean":
                        key = "clean_logits"
                    elif arm in SHAMS:
                        key = arm.replace("_", "__", 1)
                    else:
                        key = "arm__" + arm
                    logits = arrays[key].astype(np.float64)
                    if logits.shape != labels.shape or not np.isfinite(logits).all():
                        raise ValueError(f"invalid final logits at root {root.seed}, {arm}")
                    # FC05 stores the half-log-odds score z, so log-odds are 2z.
                    nll = np.logaddexp(0., np.where(labels, -2. * logits, 2. * logits)).mean()
                    if abs(nll - float(expected_nll)) > float(AUDIT_TOLERANCE):
                        raise ValueError(f"task logits NLL fails published cross-check at root {root.seed}, {arm}")
                    predictions[arm] = (logits >= 0) == labels
                correctness[root.seed] = predictions
    return correctness


def accuracy_summary(roots, correctness, contrast_name):
    deltas = []
    won = lost = repeated_cases = dp12_correct = control_correct = 0
    for root in roots:
        outcomes = correctness[root.seed]
        dp12 = outcomes["dp12"]
        controls = references(root)[contrast_name]
        root_won = root_lost = 0
        for arm in controls:
            control = outcomes[arm]
            root_won += int((dp12 & ~control).sum())
            root_lost += int((~dp12 & control).sum())
            dp12_correct += int(dp12.sum())
            control_correct += int(control.sum())
        root_cases = TASK_CASES * len(controls)
        deltas.append((root_won - root_lost) / root_cases)
        won += root_won
        lost += root_lost
        repeated_cases += root_cases
    return {**signs(deltas), "mean_dp12_minus_comparator_percentage_points": 100 * mean(deltas),
            "mean_dp12_accuracy": dp12_correct / repeated_cases,
            "mean_comparator_accuracy": control_correct / repeated_cases,
            "dp12_only_correct": won, "comparator_only_correct": lost,
            "paired_case_comparisons_within_roots": repeated_cases}


def recount(archive):
    roots = load_roots()
    accuracy = load_task_archive(archive, roots) if archive else None
    strata = defaultdict(list)
    for root in roots:
        strata[root.ranks].append(root)

    def summarize(group, names):
        return {name: nll_summary([contrast(root, name) for root in group]) for name in names}

    return {
        "schema": "bpd/nc09-fc05-rank-allocation-recount/v1", "source_commit": SOURCE_COMMIT,
        "published_input_sha256": SOURCE_HASHES, "independent_model_roots": len(roots),
        "heldout_cases_per_root": TASK_CASES, "root_roster": [root.seed for root in roots],
        "selected_shams": len(roots) * len(SHAMS), "evidence_class": "exposed_calibration_development",
        "mean_rank_by_visit": [mean(root.ranks[visit] for root in roots) for visit in range(4)],
        "roots_with_dp12_beating_at_least_one_sham": sum(
            any(root.nll[sham] > root.nll["dp12"] for sham in SHAMS) for root in roots),
        "root_nll": summarize(roots, COMPARISONS),
        "sham_index_nll": summarize(roots, SHAMS),
        "sham_pair_nll_within_roots": nll_summary([contrast(root, sham) for root in roots for sham in SHAMS]),
        "strata": [{"rank_tuple": ranks, "n_roots": len(group), "nll": summarize(group, COMPARISONS),
                    "accuracy": {name: accuracy_summary(group, accuracy, name) for name in COMPARISONS} if accuracy else None}
                   for ranks, group in sorted(strata.items(), key=lambda item: (-len(item[1]), item[0]))],
        "accuracy": {"status": "recomputed_from_final_logits_and_binary_labels" if accuracy else
                     "unavailable_from_committed_csv_and_task_audit",
                     "raw_task_zip_sha256": ARCHIVE_HASH if accuracy else None,
                     "contrasts": {name: accuracy_summary(roots, accuracy, name) for name in (*COMPARISONS, *SHAMS)}
                     if accuracy else None},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="original published FC05 ZIP for an exact accuracy recount")
    options = parser.parse_args()
    print(json.dumps(recount(options.archive), indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
