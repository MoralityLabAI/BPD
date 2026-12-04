"""Replay all hosted checkpoints and derive root-paired behavioral outcomes."""

import argparse
import json
import random
from collections import Counter, defaultdict
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from statistics import mean, median

from tml_renderers.renderers import Inkling2

import hosted
import runner

TOKENIZER = Inkling2(0.1).tokenizer


@lru_cache(maxsize=8192)
def tokens(text):
    if isinstance(text, str):
        return len(TOKENIZER.encode_ordinary(text))
    return None


def reasoning_tokens(receipt):
    details = receipt.get("usage", {}).get("completion_tokens_details") or {}
    if type(details.get("reasoning_tokens")) is int:
        return details["reasoning_tokens"]
    return tokens(receipt.get("reasoning"))


def checks(out):
    roots = {}
    statuses = Counter()
    for path in sorted(out.glob("root-*.jsonl")):
        seed = int(path.stem.split("-")[1])
        root = {}
        for r in hosted.load_lines(path):
            if r.get("event") == "start":
                continue
            q = r["query"]
            statuses[str(r["http_status"])] += 1
            if "content" in r:
                raw = json.loads(r["body"])
                choice = raw["choices"][0]
                assert raw["model"] == hosted.MODEL
                assert r["usage"] == raw.get("usage", {})
                assert r["content"] == choice["message"]["content"]
                assert r["reasoning"] == choice["message"].get("reasoning_content")
                assert r["finish"] == choice["finish_reason"]
            if not r["terminal"]:
                continue
            if q["id"] in root:
                raise ValueError("duplicate terminal receipt")
            r["exact"] = r["output"] == q["expected"]
            if r["status"] == "ok":
                assert runner.parse(r["content"], q["expected"]) == r["output"]
            if q["task"].get("task") in runner.INSTRUCTIONS:
                expected = runner.reference(q["task"])
                if q["arm"] in (hosted.STRATEGIES | hosted.DIRECT_ANSWER):
                    expected = {"match": expected["match"]}
                assert expected == q["expected"]
            else:
                assert (
                    q["expected"]["answer"]
                    == runner.gym.trace(q["task"]["graph"], q["task"]["start"])[-1]
                )
            assert runner.gym.graph_hash(q["task"]["graph"]) == q["graph_sha256"]
            root[q["id"]] = r
        if root:
            roots[seed] = list(root.values())
    return roots, dict(statuses)


def quantile(values, proportion):
    values = sorted(values)
    return values[round((len(values) - 1) * proportion)] if values else None


def bootstrap(values):
    values = list(values)
    if not values:
        return None
    rng = random.Random(0xB1C07)
    draws = [mean(rng.choices(values, k=len(values))) for _ in range(4000)]
    return {
        "n_roots": len(values),
        "mean": mean(values),
        "ci95": [quantile(draws, 0.025), quantile(draws, 0.975)],
    }


def measures(rows):
    valid = [r for r in rows if r["status"] == "ok"]
    keyed = [
        (
            r,
            next(
                key
                for key in ("answer", "start", "match")
                if key in r["query"]["expected"]
            ),
        )
        for r in valid
    ]
    observed = [x for r in rows if (x := reasoning_tokens(r)) is not None]
    lengths = [
        r["usage"]["completion_tokens"]
        for r in rows
        if type(r.get("usage", {}).get("completion_tokens")) is int
    ]
    prompts = [
        r["usage"]["prompt_tokens"]
        for r in rows
        if type(r.get("usage", {}).get("prompt_tokens")) is int
    ]
    latency = [r["latency_s"] for r in rows]
    fields = {}
    if "match" in rows[0]["query"]["expected"]:
        negatives = [r for r in rows if r["query"]["expected"]["match"] is False]
        fields.update(
            incompatible_n=len(negatives),
            false_match=sum(
                r["status"] == "ok" and r["output"]["match"] is True for r in negatives
            ),
        )
    return dict(
        n=len(rows),
        valid=len(valid),
        exact=sum(r["exact"] for r in rows),
        answer_exact=sum(
            r["output"][key] == r["query"]["expected"][key] for r, key in keyed
        ),
        length_capped=sum(r.get("finish") == "length" for r in rows),
        reasoning_n=len(observed),
        reasoning_mean=mean(observed) if observed else None,
        reasoning_total=sum(observed),
        completion_mean=mean(lengths) if lengths else None,
        completion_total=sum(lengths),
        prompt_mean=mean(prompts) if prompts else None,
        latency_median=median(latency),
        latency_p95=quantile(latency, 0.95),
        **fields,
    )


def pair_summary(pairs):
    n = len(pairs)
    compared = [(reasoning_tokens(a), reasoning_tokens(b)) for a, b in pairs]
    joint = [
        (reasoning_tokens(a), reasoning_tokens(b))
        for a, b in pairs
        if a["exact"] and b["exact"]
    ]
    return {
        "n": n,
        "exact_delta": mean(int(b["exact"]) - int(a["exact"]) for a, b in pairs),
        "token_n": sum(a is not None and b is not None for a, b in compared),
        "tokens_saved": [a - b for a, b in compared if a is not None and b is not None],
        "joint_exact": sum(a["exact"] and b["exact"] for a, b in pairs),
        "joint_exact_tokens_saved": [
            a - b for a, b in joint if a is not None and b is not None
        ],
        "latency_saved": mean(a["latency_s"] - b["latency_s"] for a, b in pairs),
    }


def report_band(roots, depths):
    methods = defaultdict(list)
    core_inputs, core_receipts, extensions = [], [], defaultdict(list)
    winning = {}
    root_contrasts = defaultdict(list)
    for seed, rows in roots.items():
        grouped = defaultdict(dict)
        for r in rows:
            q = r["query"]
            if q["depth"] not in depths:
                continue
            methods[q["arm"]].append(r)
            grouped[q["case_id"]][q["arm"]] = r
        forward = [g["forward"] for g in grouped.values() if "forward" in g]
        if forward:
            winning[seed] = mean(
                r["status"] == "ok"
                and r["output"]["answer"] == r["query"]["expected"]["answer"]
                for r in forward
            )
        for group in grouped.values():
            if set(runner.ARMS) <= group.keys():
                for arm in runner.ARMS:
                    r = group[arm]
                    core_inputs.append(r["query"])
                    core_receipts.append(
                        dict(
                            r,
                            usage={},
                            **{k: r["query"][k] for k in ("id", "arm", "case_id")},
                        )
                    )
            for lhs, rhs in (
                ("forward_cot", "bidirectional"),
                ("direct", "forward_cot"),
                ("direct", "backward_cot"),
                ("direct", "bidirectional"),
                ("direct_answer", "forward_cot"),
                ("direct_answer", "backward_cot"),
                ("direct_answer", "bidirectional"),
                ("prefix_supervision", "intermediate_supervision"),
            ):
                if lhs in group and rhs in group:
                    extensions[(lhs, rhs, seed)].append((group[lhs], group[rhs]))
    for (lhs, rhs, _), pairs in extensions.items():
        root_contrasts[f"{rhs}_vs_{lhs}"].append(pair_summary(pairs))
    contrasts = {}
    for name, values in root_contrasts.items():
        tokens_used = [mean(r["tokens_saved"]) for r in values if r["tokens_saved"]]
        jointly_correct = [
            mean(r["joint_exact_tokens_saved"])
            for r in values
            if r["joint_exact_tokens_saved"]
        ]
        contrasts[name] = {
            "accuracy_delta": bootstrap(r["exact_delta"] for r in values),
            "latency_seconds_saved": bootstrap(r["latency_saved"] for r in values),
            "observed_reasoning_tokens_saved": bootstrap(tokens_used),
            "jointly_exact_reasoning_tokens_saved": bootstrap(jointly_correct),
            "jointly_exact_pairs": sum(r["joint_exact"] for r in values),
            "paired_token_receipts": sum(r["token_n"] for r in values),
        }
    core = (
        runner.summarize(core_inputs, core_receipts)["pairs"] if core_inputs else None
    )
    if core:
        by_case = defaultdict(dict)
        for q, r in zip(core_inputs, core_receipts):
            by_case[q["case_id"]][q["arm"]] = r
        core["nuisance_unchanged"] = sum(
            g["forward"]["status"] == g["nuisance"]["status"] == "ok"
            and g["forward"]["output"]["answer"] == g["nuisance"]["output"]["answer"]
            for g in by_case.values()
        )
        core["incompatible_false_match"] = sum(
            g["meet_no"]["status"] == "ok" and g["meet_no"]["output"]["match"] is True
            for g in by_case.values()
        )
    return {
        "methods": {k: measures(v) for k, v in methods.items()},
        "pairs": core,
        "contrasts": contrasts,
        "forward_vs_uniform": bootstrap(winning.values()),
    }


def behavioral_preflight(roots):
    pilot = []
    for seed, rows in roots.items():
        deep = {r["query"]["arm"]: r for r in rows if r["query"]["depth"] in (5, 6)}
        needed = ("bidirectional", "forward_cot", "forward", "nuisance")
        if all(arm in deep for arm in needed):
            pilot.append(
                {
                    "unit_id": str(seed),
                    "paired_effect": int(deep["bidirectional"]["exact"])
                    - int(deep["forward_cot"]["exact"]),
                    "sham_effects": [
                        int(deep["nuisance"]["exact"]) - int(deep["forward"]["exact"])
                    ],
                }
            )
    return {
        "schema_version": 1,
        "experiment_id": "BLC07-OBSERVABLE-SENSITIVITY-ONLY",
        "independent_unit": "generator seed; one depth 5–6 graph per seed",
        "physical_dose": None,
        "sham_definition": "ordinary nuisance input edit; behavioral surrogate only",
        "alpha": ".05",
        "scientific_min_effect": ".08",
        "target_effect": ".15",
        "measurement_resolution": str(Fraction(1, len(pilot))) if pilot else "1",
        "sham_quantile": ".95",
        "sham_confidence": ".95",
        "planned_comparisons": 8,
        "confirm_units_planned": 64,
        "pilot_from_development_only": True,
        "heldout_sealed": False,
        "units_independent": True,
        "pilot": pilot,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pilot", type=Path)
    p.add_argument("--direct-checkpoint", type=Path)
    args = p.parse_args()
    roots, statuses = checks(args.checkpoint)
    primary_root_sizes = {seed: len(rows) for seed, rows in roots.items()}
    direct_count = 0
    if args.direct_checkpoint:
        direct_roots, direct_statuses = checks(args.direct_checkpoint)
        for seed, direct in direct_roots.items():
            base = {
                r["query"]["case_id"]: r["query"]
                for r in roots[seed]
                if r["query"]["arm"] == "direct"
            }
            for receipt in direct:
                q = receipt["query"]
                control = base[q["case_id"]]
                assert q["arm"] == "direct_answer"
                assert (
                    q["task"] == control["task"]
                    and q["expected"] == control["expected"]
                )
            roots[seed].extend(direct)
        direct_count = sum(map(len, direct_roots.values()))
        statuses = dict(Counter(statuses) + Counter(direct_statuses))
    dev = {seed: r for seed, r in roots.items() if seed >= hosted.SEED}
    train = {seed: r for seed, r in roots.items() if seed < hosted.SEED}
    evaluation_graphs = {r["query"]["graph_sha256"] for rr in dev.values() for r in rr}
    train_graphs = {r["query"]["graph_sha256"] for rr in train.values() for r in rr}
    if evaluation_graphs & train_graphs:
        raise ValueError("train and development receipts share graph hashes")
    depth_sets = [
        (2, 3, 4),
        (5, 6),
        *((d,) for d in range(2, 7)),
        *((d,) for d in hosted.EXTENSION_DEPTHS),
    ]
    bands = {
        "-".join(map(str, d)): report_band(dev, d)
        for d in depth_sets
        if any(r["query"]["depth"] in d for rr in dev.values() for r in rr)
    }
    report = {
        "model": hosted.MODEL,
        "http_attempt_statuses": statuses,
        "terminal": sum(map(len, roots.values())),
        "dev_roots": len(dev),
        "complete_main_roots": sum(primary_root_sizes[seed] == 24 for seed in dev),
        "separate_answer_only_requests": direct_count,
        "train_roots": len(train),
        "bands": bands,
    }
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    if args.pilot:
        args.pilot.write_text(json.dumps(behavioral_preflight(dev), indent=2) + "\n")


if __name__ == "__main__":
    main()
