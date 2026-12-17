"""Describe paired changes after the three Stage 1 selections and scores are final."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
from zipfile import ZipFile


def score_pairs(rows):
    """Treat each world as one independent unit and each rendering as one measurement."""
    by_world = defaultdict(list)
    for row in rows:
        by_world[row["world_id"]].append(row)
    groups = {"world_gains": 0, "world_losses": 0, "world_ties": 0}
    changes = {"gained_renderings": [], "lost_renderings": []}
    net = 0
    for world, variants in sorted(by_world.items()):
        assert len(variants) == 2 and len({v["variant"] for v in variants}) == 2
        delta = sum(v["bpd"] - v["control"] for v in variants)
        net += delta
        groups["world_gains" if delta > 0 else "world_losses" if delta < 0 else "world_ties"] += 1
        for row in sorted(variants, key=lambda r: r["variant"]):
            if row["control"] != row["bpd"]:
                key = "gained_renderings" if row["bpd"] else "lost_renderings"
                changes[key].append([world, row["variant"]])
    assert net == len(changes["gained_renderings"]) - len(changes["lost_renderings"])
    return {"worlds": len(by_world), "renderings": len(rows), "accuracy_difference": net / len(rows),
            **groups, **changes}


def describe(root, seed):
    folder = root / f"seed-{seed}"
    with ZipFile(folder / "rankings.zip") as archive:
        rows = [json.loads(line) for line in archive.read("rankings.jsonl").splitlines()]
    by_key = {(r["world_id"], r["variant"], r["arm"], r["visit"]): r for r in rows}
    assert len(by_key) == len(rows)
    reference = json.loads((folder / "pilot-report.json").read_bytes())["reference"]
    result = {}
    controls = sorted({r["arm"] for r in rows} - {"bpd"})
    for control in controls:
        visits = defaultdict(list)
        for r in rows:
            if r["arm"] == "bpd":
                c = by_key.get((r["world_id"], r["variant"], control, r["visit"]))
                if c is None:
                    assert control in ("initial", "prompt", "frequency") and r["visit"] != 29
                    continue
                assert (r["target"], r["family"]) == (c["target"], c["family"])
                visits[r["visit"]].append(dict(world_id=r["world_id"], variant=r["variant"], family=r["family"],
                                                bpd=r["correct"], control=c["correct"]))
        expected = {29} if control in ("initial", "prompt", "frequency") else {11, 23, 35, 17, 29, 41}
        assert set(visits) == expected
        summaries = {}
        for visit, pairs in sorted(visits.items()):
            total = score_pairs(pairs)
            families = {f: score_pairs([r for r in pairs if r["family"] == f]) for f in sorted(reference["family"])}
            assert total["worlds"] == 96 and all(v["worlds"] == 24 for v in families.values())
            if visit == 29 and control in reference["accuracy"]:
                assert abs(total["accuracy_difference"] - (reference["accuracy"]["bpd"] - reference["accuracy"][control])) < 1.e-12
                for f, group in families.items():
                    accuracy = reference["family"][f]["accuracy"]
                    assert abs(group["accuracy_difference"] - (accuracy["bpd"] - accuracy[control])) < 1.e-12
            summaries[visit] = {"overall": total, "families": families}
        result[control] = summaries
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence", required=True, type=Path)
    args = parser.parse_args()
    result = {str(seed): describe(args.evidence, seed) for seed in (151, 163, 167)}
    payload = json.dumps(result, sort_keys=True, separators=(",", ":")).encode() + b"\n"
    out = args.evidence / "paired-passes.json.gz"
    out.write_bytes(gzip.compress(payload, mtime=0))
    count = sum(len(visits) for controls in result.values() for visits in controls.values())
    print(f"Verified {count} paired visit comparisons across three seeds and eight controls: {out}")


if __name__ == "__main__":
    main()
