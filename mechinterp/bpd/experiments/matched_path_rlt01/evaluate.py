"""Score frozen students with BLC-05 and paired connectivity checks. No fitting."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from fractions import Fraction
from math import comb
from pathlib import Path

import numpy as np
import torch

from path_gym import FIELDS, check, double_swaps, native
from train import JOBS, LOCAL, SEEDS, Reader, canonical, digest, key, tensorize


def load_panels(bank):
    panels = {}
    seen = set()
    for name, split, count in [
        ("train", "train", 192),
        ("calibration", "dev", 64),
        ("same", "dev", 96),
        ("long", "depth_dev", 96),
        ("native", "dev", 96),
    ]:
        cases = json.loads((bank / f"{name}.json").read_text())
        if len(cases) != count:
            raise ValueError("wrong panel size")
        for c in cases:
            ids = check(c, split, name != "native")
            if seen.intersection(ids):
                raise ValueError("repeated evaluation input")
            seen.update(ids)
        if name in ("same", "long", "native"):
            panels[name] = cases
    panels["double"] = json.loads((bank / "double.json").read_text())
    if double_swaps(96, seen) != panels["double"]:
        raise ValueError("reconnection panel changed")
    return panels


def index(folders, bank, stage):
    records = {}
    for folder in folders:
        manifest = json.loads((folder / "index.json").read_text())
        if manifest["train"] != digest(bank / "train.json"):
            raise ValueError("training bank differs")
        if manifest["phase"] == "distill" and manifest["stage"] != digest(
            stage / "stage.json"
        ):
            raise ValueError("training stage differs")
        for r in manifest["records"]:
            a, m, s = r["arm"], r["mode"], r["seed"]
            name = f"{a}-{m}-{s}.npz"
            if (
                (a, m) not in JOBS
                or s not in SEEDS
                or (a, m, s) in records
                or r["file"] != name
            ):
                raise ValueError("invalid checkpoint roster")
            if r["sha256"] != digest(folder / name):
                raise ValueError("checkpoint digest")
            records[a, m, s] = (folder / name, r)
    if len(records) != len(SEEDS) * len(JOBS):
        raise ValueError("incomplete comparison")
    for s in SEEDS:
        rows = [records[a, m, s][1] for a, m in JOBS]
        for col in ("initial", "batches", "steps", "parameters", "examples"):
            if len({r[col] for r in rows}) != 1:
                raise ValueError("unmatched budget or initialization")
        if (
            len(
                {
                    r["targets"]
                    for r in rows
                    if r["targets"] is not None and r["arm"] not in LOCAL
                }
            )
            != 4
        ):
            raise ValueError("supervision controls collapsed")
    return records


def teacher_delta(folder, bank, cases):
    meta = json.loads((folder / "manifest.json").read_text())
    path = folder / "measurements.jsonl"
    if meta["bank"] != digest(bank / "same.json") or meta["capture"] != digest(path):
        raise ValueError("held teacher capture mismatch")
    rows = [json.loads(s) for s in path.read_text().splitlines()]
    if any(r["case_sha256"] != key(c) for c, r in zip(cases, rows, strict=True)):
        raise ValueError("held teacher join mismatch")
    p = torch.tensor(
        [[r["scores"][k] for k in ("patch", "off")] for r in rows]
    ).softmax(-1)
    return p[:, 0] - p[:, 1]


def score_net(net, cases, name, response):
    if name == "double":
        items = [(c[k], c["start"]) for c in cases for k in ("restore", "divert")]
        (g, s), gold, lengths = tensorize(items)
        # Depth five and six share a padded batch. Read each sequence at its last real hop.
        final_index = (torch.arange(len(items)), lengths - 1)
        last = net(g, s).argmax(-1)[final_index].view(-1, 2).numpy()
        y = gold[final_index].view(-1, 2).numpy()
        if (y < 0).any():
            raise ValueError("padding in the reconnection targets")
        ok = last == y
        return (
            {
                "n": len(cases),
                "exact": int(ok[:, 0].sum()),
                "both": int(ok.all(1).sum()),
                "diverted": int(ok[:, 1].sum()),
            },
            {"answers": last, "gold": y},
            ok.all(1),
        )
    inputs, _, lengths = tensorize([(c[k], c["start"]) for c in cases for k in FIELDS])
    count = len(cases)
    g, s = inputs
    reads = []
    z = net(g, s, reads=reads).reshape(count, 3, -1, 8)
    boundary = torch.tensor([c["boundary"] for c in cases])
    donors = torch.tensor([c["donor"] for c in cases])
    patched = net(g[::3], s[::3], (boundary, donors)).argmax(-1)
    pos = torch.arange(count)
    t = lengths[::3] - 1
    final = z[pos, :, t].argmax(-1).numpy()
    trace = z[:, 0].argmax(-1)
    pa = patched[pos, t].tolist()
    predictions = {}
    for i, c in enumerate(cases):
        base, causal, nuisance = final[i].tolist()
        predictions[c["id"]] = {
            "answer": base,
            "trace": trace[i, : len(c["graph"])].tolist(),
            "causal_answer": causal,
            "nuisance_answer": nuisance,
            "patched_answer": pa[i],
        }
    metric = native.score(cases, predictions)
    read_ids = torch.stack(reads, 1)[::3].argmax(-1)
    metric["read_correct"] = sum(
        int(read_ids[i, c["boundary"] - 1])
        == native.trace(c["graph"], c["start"])[c["boundary"] - 1]
        for i, c in enumerate(cases)
    )
    y = np.array(
        [
            [native.gold(c)[k] for k in ("answer", "causal_answer", "nuisance_answer")]
            for c in cases
        ]
    )
    ok = final == y
    complete = ok.all(1)
    # Ask about each of the two terminals on both versions of exactly the same world.
    matches = final[:, :2, None] == y[:, None, :2]
    truth = np.eye(2, dtype=bool)[None, :, :]
    if not np.array_equal((matches == truth).all((1, 2)), ok[:, :2].all(1)):
        raise ValueError("paired answer accounting")
    metric.update(
        complete=int(complete.sum()),
        binary_correct=int((matches == truth).sum()),
        binary_n=4 * count,
        all_with_trace=sum(
            bool(hit) and predictions[c["id"]]["trace"] == native.gold(c)["trace"]
            for c, hit in zip(cases, complete, strict=True)
        ),
    )
    payload = {
        "answers": final,
        "gold": y,
        "traces": trace.numpy(),
        "reads": read_ids.numpy(),
        "patched": np.array(pa),
    }
    if name == "same":
        p = z[pos, :, boundary - 1].softmax(-1)
        delta = p[:, 1] - p[:, 2]
        agreement = torch.nn.functional.cosine_similarity(delta, response, eps=1e-5)
        metric["response_cosine_sum"] = agreement.double().sum().item()
        payload.update(student_delta=delta.numpy(), teacher_delta=response.numpy())
    return metric, payload, complete


def infer(path, mode, panels, response, out):
    net = Reader(mode).eval()
    with np.load(path, allow_pickle=False) as w:
        net.load_state_dict({k: torch.from_numpy(v) for k, v in w.items()})
    metrics, arrays, passed = {}, {}, {}
    with torch.inference_mode():
        for name, cases in panels.items():
            row, data, hit = score_net(net, cases, name, response)
            metrics[name] = row
            arrays.update({name + "_" + k: v for k, v in data.items()})
            passed[name] = hit
    archive = out / path.name
    np.savez_compressed(archive, **arrays)
    return metrics, passed, digest(archive)


def compare(out, long_cases, events):
    summary = {}
    rng = np.random.default_rng(76341)
    shams = events["shuffle1"] - events["shuffle2"]
    for left, right in [("matched", "repeated"), ("patch", "input")]:
        delta = events[left] - events[right]
        per_root = delta.sum(0)
        per_seed = delta.sum(1)
        win = int((per_root > 0).sum())
        loss = int((per_root < 0).sum())
        p = min(
            1.0,
            2
            * sum(comb(win + loss, i) for i in range(min(win, loss) + 1))
            / 2 ** (win + loss),
        )
        tag = left + "-vs-" + right
        boot = rng.choice(per_root, (20000, len(per_root))).mean(1) / len(SEEDS)
        summary[tag] = {
            "mean": float(delta.mean()),
            "wins": win,
            "losses": loss,
            "ties": len(per_root) - win - loss,
            "seed_difference": per_seed.tolist(),
            "sign_p": p,
            "bootstrap95": np.quantile(boot, [0.025, 0.975]).tolist(),
        }
        units = [
            {
                "unit_id": c["id"],
                "paired_effect": str(Fraction(int(per_root[i]), len(SEEDS))),
                "sham_effects": [str(Fraction(int(shams[:, i].sum()), len(SEEDS)))],
            }
            for i, c in enumerate(long_cases)
        ]
        spec = {
            "schema_version": 1,
            "experiment_id": "matched-path-rlt01-" + tag,
            "independent_unit": "new BLC-05 depth development graph conditional on the frozen fits",
            "alpha": "0.05",
            "scientific_min_effect": "0.08",
            "target_effect": "0.12",
            "measurement_resolution": "1/8",
            "sham_quantile": "0.95",
            "sham_confidence": "0.95",
            "planned_comparisons": 2,
            "confirm_units_planned": 96,
            "pilot_from_development_only": True,
            "heldout_sealed": False,
            "units_independent": True,
            "pilot": units,
        }
        (out / (tag + "-pilot.json")).write_text(canonical(spec) + "\n")
    running = 0.0
    for i, r in enumerate(sorted(summary.values(), key=lambda x: x["sign_p"])):
        running = max(running, min(1.0, (2 - i) * r["sign_p"]))
        r["holm_sign_p"] = running
    return summary


def save_csv(path, rows):
    with path.open("x", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=list(dict.fromkeys(k for row in rows for k in row)),
            lineterminator="\n",
        )
        w.writeheader()
        w.writerows(rows)


def run(bank, controls, distill, stage, held, out):
    torch.set_num_threads(1)
    panels = load_panels(bank)
    records = index((controls, distill), bank, stage)
    response = teacher_delta(held, bank, panels["same"])
    out.mkdir(parents=True, exist_ok=False)
    by_seed = []
    aggregates = []
    events = {}
    for arm, mode in JOBS:
        totals = {k: Counter() for k in panels}
        results = []
        for seed in SEEDS:
            path, record = records[arm, mode, seed]
            metrics, hits, pred_sha = infer(path, mode, panels, response, out)
            results.append(hits["long"])
            for name, row in metrics.items():
                totals[name].update(row)
                by_seed.append(
                    dict(
                        arm=arm,
                        mode=mode,
                        seed=seed,
                        panel=name,
                        checkpoint=record["sha256"],
                        predictions=pred_sha,
                        **row,
                    )
                )
        if mode == "rlt":
            events[arm] = np.array(results, dtype=int)
        aggregates.extend(
            dict(arm=arm, mode=mode, panel=k, **row) for k, row in totals.items()
        )
    save_csv(out / "seeds.csv", by_seed)
    save_csv(out / "scores.csv", aggregates)
    report = compare(out, panels["long"], events)
    (out / "effects.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for field in ("bank", "controls", "distill", "stage", "held", "out"):
        parser.add_argument("--" + field, type=Path, required=True)
    run(**vars(parser.parse_args()))
