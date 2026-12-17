"""Check the five BPD entries and two leading alternatives with the official dataset wrapper."""

from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

from bpd_dev_score import OLD, OUT, ROOT, SCRATCH, STARTER, lines, write_lines
from evaluator import Dataset, score


def main():
    os.environ["LENS_EVAL_JUDGE"] = "string-match"
    paired = lines(OUT / "paired.jsonl")
    target = defaultdict(list)
    for q in lines(OLD / "work/diagnostics/development/private/questions.jsonl"):
        target[q["family"]].append(q)
    scores = json.loads((OUT / "scores.json").read_bytes())
    paths = {
        k: OUT / "readouts" / (k.replace("/", "--") + ".jsonl")
        for k in scores["arms"]
        if k.endswith("@10") and ("bpd." in k or "/bpd-" in k or k == "ladder/L3@10")
    }
    paths["ladder/singleton_L1-packaged@10"] = OUT / "singleton-package-readouts.jsonl"
    paths["fresh_incumbent"] = OUT / "fresh-incumbent-readouts.jsonl"
    verified = {}
    for name, path in paths.items():
        rows = {r["id"]: r for r in lines(path)}
        assert len(rows) == 72
        with tempfile.TemporaryDirectory(dir=SCRATCH) as tmp:
            cohorts = []
            for family, questions in target.items():
                folder = Path(tmp) / family
                folder.mkdir()
                write_lines(folder / "questions.jsonl", questions)
                write_lines(
                    folder / "readouts.jsonl", [rows[q["id"]] for q in questions]
                )
                cohorts.append(Dataset(family, folder, folder, folder))
            result = score(cohorts)
        assert result["ok"], result.get("message")
        official = result["details"]["outcomes"]
        assert set(official.values()) <= {"pass", "fail"}
        for row in paired:
            expected = (
                row["controls"][name]
                if name == "fresh_incumbent"
                else row["arms"][name]
            )
            assert int(official[row["id"]] == "pass") == expected
        verified[name] = {
            "passes": sum(v == "pass" for v in official.values()),
            "roots": len(official),
        }
    receipt = {
        "official_string_match": verified,
        "public_files_sha256": {
            p.relative_to(OUT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(OUT.rglob("*"))
            if p.is_file() and p.name != "verification.json"
        },
        "scorer_sha256": hashlib.sha256(
            (ROOT / "work/bpd_dev_score.py").read_bytes()
        ).hexdigest(),
        "official_wrapper_sha256": hashlib.sha256(
            (STARTER / "evaluator/evaluate.py").read_bytes()
        ).hexdigest(),
    }
    (OUT / "verification.json").write_bytes(
        (json.dumps(receipt, indent=2) + "\n").encode()
    )
    print(f"Verified {len(verified) * 72} root outcomes through the official wrapper.")


if __name__ == "__main__":
    main()
