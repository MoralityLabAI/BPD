"""PocketGoblin JSONL interchange: paired scoring and train-only SFT harvest."""
import argparse
import json
from pathlib import Path

import gym
import run


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def harvest(path, count, teacher, manifest_sha):
    if not teacher.strip() or len(manifest_sha) != 64 or any(c not in "0123456789abcdef" for c in manifest_sha):
        raise ValueError("teacher and SHA-256 provenance required")
    scored = run.score_local(path, "train", count)
    rows = {row["root"]: row for row in read_rows(path)}
    examples = []
    for i, s in enumerate(scored):
        if s["reward"]:
            record = gym.make_task("train", i)
            raw = rows[s["root"]]
            example = gym.distill_record(record, raw["answer"], teacher, raw.get("completed") is True)
            example["teacher_manifest_sha256"] = manifest_sha
            examples.append(example)
    return examples


def compare(api_path, base_path, tuned_path, split, count):
    if split not in ("dev", "transfer"):
        raise ValueError("evaluation only")
    expected = list(run.local_tasks(split, count))
    api = read_rows(api_path)
    result = {}
    for stage in ("base_api", "tuned_api"):
        rows = {}
        prefix = f"capspike01-v1/{split}/"
        for row in api:
            if row["stage"] != stage or not row["root"].startswith(prefix):
                continue
            if row["root"] in rows:
                raise ValueError("duplicate API root")
            rows[row["root"]] = row
        if rows.keys() != {x["root"] for x in expected}:
            raise ValueError("API cohort mismatch")
        scores = []
        for i, item in enumerate(expected):
            row = rows[item["root"]]
            r = gym.make_task(split, i)
            v = gym.grade(r, row["answer"], row["stop_reason"] == "stop")
            if row["task_sha256"] != item["task_sha256"] or row["reward"] != v:
                raise ValueError("API grade or provenance mismatch")
            scores.append(v)
        result[stage] = scores
    for stage, path in (("base_local", base_path), ("tuned_local", tuned_path)):
        result[stage] = [r["reward"] for r in run.score_local(path, split, count)]
    means = {k: sum(v)/count for k, v in result.items()}
    return {"split": split, "n_roots": count, "scores": means,
            "api_gain": means["tuned_api"]-means["base_api"],
            "local_gain": means["tuned_local"]-means["base_local"],
            "retention": gym.retention(means["base_api"], means["tuned_api"], means["base_local"], means["tuned_local"]),
            "rows": [{"root": item["root"], **{k: v[i] for k,v in result.items()}} for i,item in enumerate(expected)],
            "evidence": "development descriptive; no uncertainty or causal claim"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tasks")
    t.add_argument("--split", choices=tuple(gym.SPLITS), required=True)
    t.add_argument("--count", type=int, required=True)
    h = sub.add_parser("harvest")
    h.add_argument("--input", required=True)
    h.add_argument("--count", type=int, required=True)
    h.add_argument("--teacher", required=True)
    h.add_argument("--manifest-sha", required=True)
    c = sub.add_parser("compare")
    c.add_argument("--api", required=True)
    c.add_argument("--base", required=True)
    c.add_argument("--tuned", required=True)
    c.add_argument("--split", choices=("dev", "transfer"), required=True)
    c.add_argument("--count", type=int, required=True)
    a = p.parse_args()
    if a.cmd == "tasks":
        for row in run.local_tasks(a.split, a.count): print(json.dumps(row))
    elif a.cmd == "harvest":
        for row in harvest(a.input, a.count, a.teacher, a.manifest_sha): print(json.dumps(row))
    else:
        print(json.dumps(compare(a.api, a.base, a.tuned, a.split, a.count), indent=2))


if __name__ == "__main__":
    main()
