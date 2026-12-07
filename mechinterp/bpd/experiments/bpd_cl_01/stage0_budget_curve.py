"""Grade fixed prefixes of the observed dense greedy trajectories at common token budgets."""
import argparse
import json
from collections import Counter
from pathlib import Path

import cap_replay
import stage0_native as native


BUDGETS = (64, 128, 256, 384, 512, 768, 1024, 1536)


def at_budgets(original, final, budgets, grade):
    results = []
    previous = {}
    for budget in budgets:
        families = {}
        current = {}
        transitions = {"gains": [], "losses": []}
        for rid, before in sorted(original.items()):
            row = final[rid]
            tokens = row["generated_token_ids"][:budget]
            parsed, correct = grade(tokens, row["target"])
            parsed = None if parsed is None else int(parsed)
            assert correct == (parsed == row["target"])
            if budget == cap_replay.OLD:
                native.need(parsed == before["parsed_final"], "384-token parser parity")
            if len(tokens) == len(row["generated_token_ids"]):
                native.need(parsed == row["parsed_final"], "complete trajectory parser parity")
            current[rid] = correct
            family = families.setdefault(row["family"], Counter())
            family.update(roots=1, generated_tokens=len(tokens), correct=int(correct),
                          unparsed=int(parsed is None), eos=int(tokens[-1] == native.EOS))
            if previous:
                gain = correct and not previous[rid]
                loss = previous[rid] and not correct
                family.update(gains=int(gain), losses=int(loss))
                if gain:
                    transitions["gains"].append(rid)
                if loss:
                    transitions["losses"].append(rid)
        total = sum(families.values(), Counter())
        # Counter addition drops zero cells; retain all measured quantities in each row.
        all_keys = set().union(*(f.keys() for f in families.values()))
        totals = {name: total[name] for name in sorted(all_keys)}
        result = dict(budget=budget, total=totals, families=families)
        if previous:
            assert sum(current.values()) - sum(previous.values()) == totals["gains"] - totals["losses"]
            result["changes_since_previous_budget"] = transitions
        results.append(result)
        previous = current
    return results


def summarize(args):
    from tokenizers import Tokenizer

    original, indexed, _ = native.bound_inputs(args.work)
    proof = Path(__file__).with_name("stage0_evidence") / "original_preparation.json"
    pinned = json.loads(proof.read_bytes())["files"]["original.jsonl"]
    native.need(native.sha(args.work / "original.jsonl") == pinned, "registered original journal")
    native.need(native.sha(args.tokenizer) == native.TOKENIZER, "tokenizer identity")
    tok = Tokenizer.from_file(str(args.tokenizer))
    grade = native.load_module(args.lens_sources / "behavior.py", native.PARSER, "original_behavior").grade
    final = indexed.copy()
    hashes = {"original": pinned, "parser": native.PARSER, "tokenizer": native.TOKENIZER}
    budgets = BUDGETS[:4]
    if args.extended:
        replay_path = args.work / "replay.jsonl"
        replay = cap_replay.read(replay_path)
        audited = cap_replay.audit(original, replay)
        native.need(audited == json.loads((args.work / "replay_audit.json").read_bytes()), "full replay gate")
        for row in replay:
            final[row["root_id"]] = row
        hashes["replay"] = native.sha(replay_path)
        hashes["audit"] = native.sha(args.work / "replay_audit.json")
        budgets = BUDGETS
    results = at_budgets(indexed, final, budgets, lambda ids, label: grade(tok, ids, label))
    native.need(results[3]["total"]["correct"] == 564, "original 384-token score")
    if args.extended:
        native.need(results[-1]["total"]["correct"] == audited["total"]["extended_correct"], "1536-token score")
    return dict(source_hashes=hashes, budgets=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "lens-sources", "tokenizer", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--extended", action="store_true")
    args = parser.parse_args()
    result = summarize(args)
    native.save(args.output, native.encoded(result), immutable=True)
    print("cap | correct | unparsed | generated tokens | gains | losses")
    for row in result["budgets"]:
        cells = row["total"]
        print(row["budget"], cells["correct"], cells["unparsed"], cells["generated_tokens"],
              cells.get("gains", "—"), cells.get("losses", "—"), sep=" | ")
