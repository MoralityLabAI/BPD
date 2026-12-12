"""Run the official string-match evaluator on each frozen six- and ten-visit lens."""

import asyncio
import collections
import hashlib
import json
import math
import os
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT.parents[1] / "2026-12-04/deadline-saturday-dec-5-7-59"
STARTER = OLD / "work/starter"
OUT = ROOT / "outputs/bpd-dev"
SCRATCH = ROOT / "work/bpd-dev"
os.environ.update(LENS_EVAL_JUDGE="string-match", HF_HUB_OFFLINE="1")
for k in ("OPENAI_API_KEY", "OPENROUTER_API_KEY"):
    os.environ.pop(k, None)
sys.path.insert(0, str(STARTER))
from evaluator.evaluate import _judge
from lens_eval import data as official_data, prompts, scoring
from lens_eval.judge import StringMatchJudge
from transformers import AutoTokenizer


def lines(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def write_lines(path, records):
    path.write_bytes(
        b"".join((json.dumps(r, ensure_ascii=False) + "\n").encode() for r in records)
    )


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pairs(values, reference):
    deltas = [a - b for a, b in zip(values, reference, strict=True)]
    w, l = deltas.count(1), deltas.count(-1)
    p = min(
        1, 2 * sum(math.comb(w + l, i) for i in range(min(w, l) + 1)) / 2 ** (w + l)
    )
    return dict(wins=w, losses=l, ties=deltas.count(0), net=w - l, exact_p=p)


async def official_outcomes(rows, questions):
    judge = StringMatchJudge()
    results = []
    for row in rows:
        cleaned, reason = official_data.clean_submission(row, questions)
        if reason:
            results.append("invalid")
            continue
        q = questions[row["id"]]
        mapped = await judge.map(*prompts.build(q, cleaned["readouts"]))
        passed = scoring.score_question(q, cleaned["readouts"], mapped["parsed"])[
            "pass"
        ]
        results.append("pass" if passed else "fail")
    return results


def main():
    assert _judge() == "string-match"
    reg = json.loads((ROOT / "outputs/original-local-freeze.json").read_bytes())
    qfile = OLD / "work/diagnostics/development/private/questions.jsonl"
    assert sha(qfile) == reg["data"]["development/private"]
    qs = lines(qfile)
    ids = [q["id"] for q in qs]
    family = [q["family"] for q in qs]
    families = sorted(set(family))
    old_pairs = lines(ROOT / "outputs/readouts/development/paired.jsonl")
    assert ids == [r["id"] for r in old_pairs] and len(set(ids)) == 72
    baseline = [r["incumbent"] for r in old_pairs]
    coda = [r["B"] for r in old_pairs]
    assert sum(baseline) == 24 and sum(coda) == 32
    cap = np.load(OUT / "ndif-development-captures.npz", allow_pickle=False)
    data = np.load(OUT / "token-ids.npz", allow_pickle=False)
    assert cap["ids"].tolist() == ids == data["ids"].tolist()
    six = [11, 17, 23, 29, 35, 41]
    visits = six + [44, 45, 46, 47]
    assert cap["native_visits"].tolist() == visits and data["visits"].tolist() == six
    native = cap["native_top"]
    members = [k for k in data.files if data[k].shape == (72, 6, 10)]
    assert members
    standalone = np.load(OUT / "standalone-ids.npz", allow_pickle=False)
    stable = np.load(OUT / "token-ids-stable.npz", allow_pickle=False)
    for bank in (standalone, stable):
        assert bank["ids"].tolist() == ids and bank["visits"].tolist() == six
    token_ids = {int(token) for name in members for token in np.unique(data[name])}
    token_ids.update(map(int, np.unique(native)))
    for name in members:
        if name in standalone:
            token_ids.update(map(int, np.unique(standalone[name])))
    singleton_path = OUT / "singleton-ids.npz"
    singleton = None
    if singleton_path.exists():
        singleton = np.load(singleton_path, allow_pickle=False)
        assert singleton["ids"].tolist() == ids and singleton["visits"].tolist() == six
        for key in ("ladder/singleton_L1", "late"):
            token_ids.update(map(int, np.unique(singleton[key])))
    tokenizer = AutoTokenizer.from_pretrained(
        "thinkingmachines/Inkling-2-Mini", local_files_only=True
    )
    strings = {
        t: tokenizer.decode([t]) or tokenizer.convert_ids_to_tokens(t)
        for t in token_ids
    }
    readouts = OUT / "readouts"
    readouts.mkdir(exist_ok=True)
    outcomes = {}
    details = {}
    question_map = official_data.read_questions(qfile)
    for code, prior in (("A", baseline), ("B", coda)):
        rows = lines(ROOT / f"outputs/readouts/development/{code}.jsonl")
        assert [
            int(v == "pass") for v in asyncio.run(official_outcomes(rows, question_map))
        ] == prior
    entries = {
        "official-schedule-control": native[:, :6],
        **{
            name: standalone[name] if name in standalone else data[name]
            for name in members
        },
    }
    single_late = native[:, 6:]
    if singleton is not None:
        entries["ladder/singleton_L1"] = singleton["ladder/singleton_L1"]
        single_late = singleton["late"]
    for name, trained in entries.items():
        for count in (6, 10):
            key = f"{name}@{count}"
            late = single_late if name == "ladder/singleton_L1" else native[:, 6:]
            values = trained if count == 6 else np.concatenate((trained, late), axis=1)
            rows = []
            for rid, matrix in zip(ids, values, strict=True):
                reads = [
                    {"layer": site, "tokens": [strings[int(t)] for t in top]}
                    for site, top in zip(visits[:count], matrix, strict=True)
                ]
                assert len(reads) == count and all(
                    len(set(map(int, top))) == 10 for top in matrix
                )
                rows.append({"id": rid, "readouts": reads})
            path = readouts / (key.replace("/", "--") + ".jsonl")
            write_lines(path, rows)
            status = asyncio.run(official_outcomes(rows, question_map))
            outcomes[key] = [int(v == "pass") for v in status]
            vec = outcomes[key]
            details[key] = {
                "passes": sum(vec),
                "paired_vs_incumbent": pairs(vec, baseline),
                "paired_vs_coda": pairs(vec, coda),
                "paired_vs_schedule": pairs(
                    vec, outcomes[f"official-schedule-control@{count}"]
                ),
                "family_passes": {
                    f: sum(a for a, b in zip(vec, family) if b == f) for f in families
                },
                "status_counts": dict(collections.Counter(status)),
                "readouts_sha256": sha(path),
                "invalid_token_rows": sum(
                    any(
                        len(t) > 64 or not t for v in r["readouts"] for t in v["tokens"]
                    )
                    for r in rows
                ),
            }
    if singleton is not None:
        actual = lines(OUT / "singleton-package-readouts.jsonl")
        assert ids == [row["id"] for row in actual]
        status = asyncio.run(official_outcomes(actual, question_map))
        actual_vec = [int(v == "pass") for v in status]
        base_key = "ladder/singleton_L1@10"
        key = "ladder/singleton_L1-packaged@10"
        outcomes[key] = actual_vec
        details[key] = dict(
            passes=sum(actual_vec),
            paired_vs_incumbent=pairs(actual_vec, baseline),
            paired_vs_coda=pairs(actual_vec, coda),
            paired_vs_schedule=pairs(
                actual_vec, outcomes["official-schedule-control@10"]
            ),
            paired_vs_raw=pairs(actual_vec, outcomes[base_key]),
            family_passes={
                f: sum(a for a, b in zip(actual_vec, family) if b == f)
                for f in families
            },
            status_counts=dict(collections.Counter(status)),
            readouts_sha256=sha(OUT / "singleton-package-readouts.jsonl"),
        )

    def diagnostic(values, sites):
        rows = [
            {
                "id": rid,
                "readouts": [
                    {"layer": visit, "tokens": [strings[int(t)] for t in top]}
                    for visit, top in zip(sites, matrix, strict=True)
                ],
            }
            for rid, matrix in zip(ids, values, strict=True)
        ]
        return [
            int(v == "pass") for v in asyncio.run(official_outcomes(rows, question_map))
        ]

    controls = {"native_late_4": diagnostic(native[:, 6:], visits[6:])}
    if singleton is not None:
        controls["singleton_late_4"] = diagnostic(single_late, visits[6:])
        controls["singleton_on_shared_late"] = diagnostic(
            np.concatenate((entries["ladder/singleton_L1"], native[:, 6:]), axis=1),
            visits,
        )
        controls["native_early_on_singleton_late"] = diagnostic(
            np.concatenate((native[:, :6], single_late), axis=1), visits
        )
    for name in members:
        key = f"{name}@10"
        for sensitivity, bank in (("batch", data), ("stable_ties", stable)):
            v = diagnostic(np.concatenate((bank[name], native[:, 6:]), axis=1), visits)
            details[key][sensitivity] = {
                "passes": sum(v),
                "paired_vs_primary": pairs(v, outcomes[key]),
            }
    fresh_path = OUT / "fresh-incumbent-readouts.jsonl"
    if fresh_path.exists():
        fresh_rows = lines(fresh_path)
        assert [r["id"] for r in fresh_rows] == ids
        fresh = [
            int(v == "pass")
            for v in asyncio.run(official_outcomes(fresh_rows, question_map))
        ]
        controls["fresh_incumbent"] = fresh
        for key, vec in outcomes.items():
            details[key]["paired_vs_fresh_incumbent"] = pairs(vec, fresh)
    ordered_primary = sorted(
        (
            k
            for k in details
            if k.endswith("@10")
            and not k.startswith("official-")
            and k != "ladder/singleton_L1@10"
        ),
        key=lambda k: details[k]["paired_vs_incumbent"]["exact_p"],
    )
    holm = 0
    for i, k in enumerate(ordered_primary):
        holm = min(
            1,
            max(
                holm,
                (len(ordered_primary) - i)
                * details[k]["paired_vs_incumbent"]["exact_p"],
            ),
        )
        details[k]["holm_p_vs_incumbent"] = holm
    write_lines(
        OUT / "paired.jsonl",
        [
            {
                "id": q["id"],
                "root_id": q["root_id"],
                "family": q["family"],
                "incumbent": baseline[i],
                "coda": coda[i],
                "arms": {k: v[i] for k, v in outcomes.items()},
                "controls": {k: v[i] for k, v in controls.items()},
            }
            for i, q in enumerate(qs)
        ],
    )
    report = {
        "roots": len(qs),
        "incumbent": sum(baseline),
        "existing_coda": sum(coda),
        "incumbent_families": {
            f: sum(v for v, g in zip(baseline, family) if g == f) for f in families
        },
        "bank_sha256": sha(qfile),
        "token_ids_sha256": sha(OUT / "token-ids.npz"),
        "capture": json.loads((OUT / "ndif-development-capture.json").read_bytes()),
        "arms": details,
        "standalone_primary_arms": [n for n in members if n in standalone],
        "control_scores": {k: sum(v) for k, v in controls.items()},
    }
    (OUT / "scores.json").write_bytes(
        (json.dumps(report, indent=2, allow_nan=False) + "\n").encode()
    )
    print(
        sorted(
            ((v["passes"], k) for k, v in details.items() if k.endswith("@10")),
            reverse=True,
        )
    )


if __name__ == "__main__":
    main()
