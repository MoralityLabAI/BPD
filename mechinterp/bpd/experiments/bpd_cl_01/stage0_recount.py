"""Verify final Stage 0 solve counts from the compact committed receipts using stdlib."""
from collections import Counter
import json
from pathlib import Path

import cap_replay


def recount(folder):
    original = json.loads((folder / "original_preparation.json").read_bytes())
    manifest = json.loads((folder / "replay_manifest.json").read_bytes())
    audited = json.loads((folder / "replay_audit.json").read_bytes())
    curve = json.loads((folder / "budget-1536.json").read_bytes())["budgets"]
    outcomes = cap_replay.read(folder / "root_outcomes.jsonl")
    caps = set(manifest["cap_roots"])
    eos = {k for keys in manifest["eos_controls_by_family"].values() for k in keys}
    assert len(caps) == 207 and len(eos) == 12 and caps.isdisjoint(eos)
    assert len(outcomes) == len(caps | eos) and {r["root_id"] for r in outcomes} == caps | eos
    recovered = {family: cell["correct"] for family, cell in original["families"].items()}
    assert sum(cell["roots"] for cell in original["families"].values()) == 768
    changes = {"gains": set(), "losses": set()}
    observed = Counter()
    for row in outcomes:
        root = row["root_id"]
        assert row["prefix"]["exact"] and row["prefix"]["first_difference"] is None
        if root in eos:
            assert row["old_stop"] == row["new_stop"] == "eos"
            assert row["original_ids_sha256"] == row["replay_ids_sha256"]
            assert row["old_answer"] == row["new_answer"]
            continue
        assert row["old_stop"] == "cap"
        correct = row["new_answer"] == row["target"]
        old_correct = row["old_answer"] == row["target"]
        if correct != old_correct:
            changes["gains" if correct else "losses"].add(root)
        recovered[row["family"]] += int(correct) - int(old_correct)
        observed["added_tokens"] += row["new_tokens"] - cap_replay.OLD
        if row["new_stop"] == "cap":
            assert row["new_tokens"] == cap_replay.NEW
            observed["still_capped"] += 1
            observed["still_capped_correct"] += int(correct)
        else:
            assert row["new_stop"] == "eos"
            outcome = "completed_correct" if correct else ("completed_malformed" if row["new_answer"] is None else "completed_wrong")
            observed[outcome] += 1
    outcomes = {key: observed[key] for key in ("added_tokens", "still_capped", "still_capped_correct",
                                               "completed_correct", "completed_wrong", "completed_malformed")}
    assert all(value == audited["total"][key] for key, value in outcomes.items())
    previous = next(row for row in curve if row["budget"] == cap_replay.OLD)
    assert all(previous["families"][family]["correct"] == cell["correct"] for family, cell in original["families"].items())
    # Track signed changes so a root can gain then lose between intermediate caps.
    net = Counter()
    for row in curve[curve.index(previous) + 1:]:
        gains, losses = (row["changes_since_previous_budget"][key] for key in ("gains", "losses"))
        assert set(gains).isdisjoint(losses) and set(gains + losses) <= caps
        net.update(gains)
        net.subtract(losses)
        assert row["total"]["correct"] == previous["total"]["correct"] + len(gains) - len(losses)
        previous = row
    assert previous["budget"] == cap_replay.NEW
    assert {root for root, count in net.items() if count == 1} == changes["gains"]
    assert {root for root, count in net.items() if count == -1} == changes["losses"]
    assert all(count in (-1, 0, 1) for count in net.values())
    assert len(changes["gains"]) == audited["total"]["wrong_to_correct"]
    assert len(changes["losses"]) == audited["total"]["correct_to_wrong"]
    for family, correct in recovered.items():
        assert correct == audited["families"][family]["extended_correct"] == previous["families"][family]["correct"]
    assert sum(recovered.values()) == audited["total"]["extended_correct"] == previous["total"]["correct"]
    return recovered, outcomes, {key: len(value) for key, value in changes.items()}


if __name__ == "__main__":
    recovered, observed, changes = recount(Path(__file__).with_name("stage0_evidence"))
    print(json.dumps(dict(verified_by_family=recovered, outcomes=observed, paired=changes), sort_keys=True))
