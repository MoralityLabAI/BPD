"""Score the frozen SWL hybrid and same-run coda with the official local judge."""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

from hybrid_score import MODEL, MODIFIED, VISITS, evaluate, input_controls, row_format
from bpd_dev_score import AutoTokenizer, ROOT, official_data, pairs, sha, write_lines

OUT = ROOT / "outputs/swl-hybrid"
ARMS = ("hybrid", "reference")


def main():
    questions_path, questions, comparisons_sources = input_controls()
    ids = list(questions)
    bundle = OUT / "hybrid-ids.npz"
    bundle_hash = sha(bundle)
    with np.load(bundle, allow_pickle=False) as archive:
        assert archive["ids"].tolist() == ids
        assert tuple(archive["visits"].tolist()) == VISITS
        matrices = {name: archive[name] for name in ARMS}
    assert sha(bundle) == bundle_hash
    for name, matrix in matrices.items():
        assert matrix.shape == (72, 10, 10) and matrix.dtype.kind in "iu", name
        assert matrix.min() >= 0 and matrix.max() < 200058, name
        assert (np.diff(np.sort(matrix, axis=-1), axis=-1) > 0).all(), name
    untouched = [i for i, visit in enumerate(VISITS) if visit not in MODIFIED]
    primary, reference = matrices["hybrid"], matrices["reference"]
    assert len(untouched) == 7 and primary.dtype == reference.dtype
    assert primary[:, untouched].tobytes() == reference[:, untouched].tobytes()
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    token_ids = {int(t) for matrix in matrices.values() for t in np.unique(matrix)}
    decoded = {t: tokenizer.decode([t]) or tokenizer.convert_ids_to_tokens(t) for t in sorted(token_ids)}
    assert all(isinstance(text, str) for text in decoded.values())

    arms = {}
    for name, matrix in matrices.items():
        rows = [{"id": rid, "readouts": [
                    {"layer": visit, "tokens": [decoded[int(t)] for t in top]}
                    for visit, top in zip(VISITS, row, strict=True)]}
                for rid, row in zip(ids, matrix, strict=True)]
        dest = OUT / "readouts" / (name + ".jsonl")
        dest.parent.mkdir(parents=True, exist_ok=True)
        write_lines(dest, rows)
        arms[name] = {"path": dest, "outcomes": evaluate(rows, questions), "format_defects": row_format(rows)}
    arms.update(comparisons_sources)
    families = sorted({q["family"] for q in questions.values()})
    family_rows = {family: [i for i, rid in enumerate(ids) if questions[rid]["family"] == family]
                   for family in families}
    assert len(ids) == 72 and set(map(len, family_rows.values())) == {12}
    bits = {name: [int(x == "pass") for x in arm["outcomes"]] for name, arm in arms.items()}

    def comparison(left, right):
        a, b = bits[left], bits[right]
        return {"all": pairs(a, b),
                "wins_ids": [rid for rid, x, y in zip(ids, a, b, strict=True) if x > y],
                "losses_ids": [rid for rid, x, y in zip(ids, a, b, strict=True) if x < y],
                "families": {f: pairs([a[i] for i in ix], [b[i] for i in ix]) for f, ix in family_rows.items()}}

    matchups = [("hybrid", "reference"),
                ("hybrid", "historical_coda"), ("reference", "historical_coda"),
                ("hybrid", "fresh_incumbent"), ("reference", "fresh_incumbent")]
    comparisons = {f"{left}_vs_{right}": comparison(left, right) for left, right in matchups}
    pair_path = OUT / "paired.jsonl"
    write_lines(pair_path, [
        {"id": rid, "family": questions[rid]["family"],
         "statuses": {name: arm["outcomes"][i] for name, arm in arms.items()},
         "differences": {f"{a}_vs_{b}": bits[a][i] - bits[b][i] for a, b in matchups}}
        for i, rid in enumerate(ids)
    ])
    results = {
        "score": "official local exact-string option matching and strict visit plurality",
        "primary_comparison": "hybrid_vs_reference",
        "secondary_comparisons": "historical coda and fresh incumbent; development reference outcomes",
        "roots": len(ids),
        "families": {name: len(rows) for name, rows in family_rows.items()},
        "paired_test": "two-sided exact McNemar p on discordant roots; descriptive",
        "input_ids_sha256": bundle_hash,
        "question_bank_sha256": sha(questions_path),
        "scorer_helper_sha256": sha(ROOT / "work/bpd_dev_score.py"),
        "hybrid_helper_sha256": sha(ROOT / "work/hybrid_score.py"),
        "scorer_sha256": sha(Path(__file__)),
        "official_data_source_sha256": sha(Path(official_data.__file__)),
        "paired_rows_sha256": sha(pair_path),
        "unchanged_visits": [VISITS[i] for i in untouched],
        "exact_ordered_unchanged_rows": len(ids) * len(untouched),
        "modified_visits": sorted(MODIFIED),
        "changed_ordered_readouts_by_modified_visit": {
            str(visit): int(np.any(primary[:, i] != reference[:, i], axis=-1).sum())
            for i, visit in enumerate(VISITS) if visit in MODIFIED
        },
        "arms": {
            name: {"passes": sum(bits[name]), "status_counts": dict(Counter(arm["outcomes"])),
                   "family_passes": {family: sum(bits[name][i] for i in rows)
                                     for family, rows in family_rows.items()},
                   "input_readouts_sha256": sha(arm["path"]),
                   **({"format_defects": arm["format_defects"]} if "format_defects" in arm else {})}
            for name, arm in arms.items()
        },
        "comparisons": comparisons,
    }
    dest = OUT / "scores.json"
    temp = dest.with_suffix(".partial")
    temp.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(dest)
    print(json.dumps({"arms": {name: data["passes"] for name, data in results["arms"].items()},
                      "primary": comparisons["hybrid_vs_reference"]}, indent=2), flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["--controls-only"]:
        _, _, controls = input_controls()
        print({name: Counter(arm["outcomes"]) for name, arm in controls.items()})
    else:
        main()
