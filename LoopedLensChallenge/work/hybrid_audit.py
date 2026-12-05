"""Check the development comparison against its source readouts and summarize changed visits."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

from bpd_dev_score import OLD, lines, write_lines
from evaluator import Dataset, score


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/bpd-hybrid"
SCRATCH = ROOT / "work/bpd-hybrid"
if __name__ == "__main__" and sys.argv[1:] == ["--replicate"]:
    OUT = OUT / "replicate"
    SCRATCH = ROOT / "work/bpd-hybrid-replicate"
MIX = {17, 29, 41}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    input_path = SCRATCH / "captures.npz"
    receipt = json.loads((OUT / "capture.json").read_bytes())
    assert digest(input_path) == receipt["capture_sha256"]
    with np.load(input_path, allow_pickle=False) as capture, np.load(OUT / "hybrid-ids.npz", allow_pickle=False) as bank:
        assert np.array_equal(capture["ids"], bank["ids"])
        reference = bank["reference"]
        visits = bank["visits"].tolist()
        assert np.array_equal(capture["reference_ids"], reference)
        assert len(visits) == len(set(visits)) == 10 and set(capture["blend_visits"]) == MIX
        assert receipt["roots"] == len(capture["ids"]) == 72
        details = {}
        for arm in ("L5", "L6"):
            edited = bank[arm]
            assert edited.shape == reference.shape == (72,10,10)
            change_count = 0
            per_visit = {}
            for index, visit in enumerate(visits):
                before, after = reference[:,index], edited[:,index]
                ordered = np.any(before != after, axis=1)
                membership = np.any(np.sort(before,axis=1) != np.sort(after,axis=1),axis=1)
                if visit not in MIX:
                    assert not np.any(ordered)
                change_count += int(ordered.sum())
                per_visit[visit] = dict(ordered_lists_changed=int(ordered.sum()),
                                         token_sets_changed=int(membership.sum()),
                                         top_token_changed=int(np.sum(before[:,0]!=after[:,0])))
            details[arm] = dict(reference_ordered_lists_changed=change_count,per_visit=per_visit)
        files = ["protocol.md","capture.json","hybrid-ids.npz","scores.json","paired.jsonl"]
        for path in sorted((OUT/"readouts").glob("*.jsonl")):
            rows = [json.loads(line) for line in path.read_bytes().splitlines()]
            assert [r["id"] for r in rows] == bank["ids"].tolist()
            assert all([item["layer"] for item in r["readouts"]]==visits for r in rows)
            assert all(len(item["tokens"])==10 and all(isinstance(t,str) and 0<len(t)<=64 for t in item["tokens"])
                       for r in rows for item in r["readouts"])
            files.append(path.relative_to(OUT).as_posix())
    questions = lines(OLD / "work/diagnostics/development/private/questions.jsonl")
    paired = lines(OUT / "paired.jsonl")
    for arm in ("L5","L6","reference"):
        outputs = {r["id"]:r for r in lines(OUT/"readouts"/f"{arm}.jsonl")}
        with tempfile.TemporaryDirectory(dir=SCRATCH) as tmp:
            datasets = []
            for family in sorted({q["family"] for q in questions}):
                folder = Path(tmp)/family
                folder.mkdir()
                subset = [q for q in questions if q["family"]==family]
                write_lines(folder/"questions.jsonl",subset)
                write_lines(folder/"readouts.jsonl",[outputs[q["id"]] for q in subset])
                datasets.append(Dataset(family,folder,folder,folder))
            official = score(datasets)
        assert official["ok"],official["message"]
        statuses = official["details"]["outcomes"]
        assert set(statuses.values()) <= {"pass","fail"}
        assert all(statuses[row["id"]]==row["statuses"][arm] for row in paired)
    result = dict(design="two fixed per-visit probability mixtures",roots=72,official_wrapper_outcomes_verified=216,
                  unchanged_visits=sorted(set(visits)-MIX), readout_changes=details,
                  examined_files_sha256={k:digest(OUT/k) for k in files})
    (OUT/"verification.json").write_bytes((json.dumps(result,indent=2)+"\n").encode())
    print({arm:stats["reference_ordered_lists_changed"] for arm,stats in details.items()})


if __name__=="__main__":
    main()
