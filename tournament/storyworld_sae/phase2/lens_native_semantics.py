"""Exact independent development roots for native lens qualification."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import secrets
from itertools import permutations
from pathlib import Path

from gym.oracle import World, compatible, jsonable
from phase2.planning_world import ending, oracle

FAMILIES = ("permutation", "boolean_affine", "relay_audit")
PLAN = {
    "discovery": (8, 0, 8), "lens_train": (8, 0, 8), "calibration": (4, 0, 4),
    "loop_update": (8, 0, 8), "final_dev": (8, 0, 8), "retention_long_heldout": (4, 8, 4),
    "hosted_engineering": (1, 1, 1),
}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def inverse(mapping):
    if sorted(mapping) != list(range(len(mapping))):
        raise ValueError("semantic transition is not bijective")
    result = [0] * len(mapping)
    for i, value in enumerate(mapping):
        result[value] = i
    return tuple(result)


def trace(maps, state):
    states = [state]
    for mapping in maps:
        states.append(mapping[states[-1]])
    return states


def canonical_library(library, relabelings):
    def conjugate(order):
        undo = inverse(order)
        return tuple(tuple(order[op[undo[j]]] for j in range(len(order))) for op in library)

    return min(map(conjugate, relabelings))


def bit_orders():
    for order in permutations(range(3)):
        for mask in range(8):
            yield tuple(mask ^ sum(((x >> bit) & 1) << j for j, bit in enumerate(order)) for x in range(8))


def boolean_operator(rng):
    edits = [(rng.randrange(3), None)]
    edits.extend(tuple(rng.sample(range(3), 2)) for _ in range(rng.randint(2, 5)))

    def execute(x, instructions):
        for target, source in instructions:
            x ^= (1 if source is None else (x >> source) & 1) << target
        return x

    table = tuple(execute(x, edits) for x in range(8))
    if inverse(table) != tuple(execute(x, reversed(edits)) for x in range(8)):
        raise ValueError("elementary inverse disagrees with the truth table")
    return edits, table


def reversible(rng, family, split):
    if family == "permutation":
        alphabet = tuple("ABCDEF")
        library = [tuple(rng.sample(range(6), 6)) for _ in range(3)]
        definitions = [", ".join(f"{x} to {alphabet[j]}" for x, j in zip(alphabet, op, strict=True)) for op in library]
        structure = canonical_library(library, permutations(range(6)))
        header = "Each table is a permutation. Apply the numbered tables in the given order."
    else:
        alphabet = tuple(f"{i:03b}" for i in range(8))
        programs, library = zip(*(boolean_operator(rng) for _ in range(3)), strict=True)
        definitions = [", ".join(f"bit {t} XOR= {1 if s is None else f'bit {s}'}" for t, s in op) for op in programs]
        structure = canonical_library(library, bit_orders())
        header = "Bit 0 is rightmost. Execute XOR edits in order within each numbered program."
    header += "\n" + "\n".join(f"{i}. {line}" for i, line in enumerate(definitions, 1))
    depth = 3 if split == "hosted_engineering" else 5
    if split == "retention_long_heldout" and family == "permutation":
        depth = 9
    word = [rng.randrange(3) for _ in range(depth)]
    maps = [library[i] for i in word]
    operations = ", ".join(str(i + 1) for i in word)
    composed = tuple(range(len(alphabet)))
    for op in maps:
        composed = tuple(op[x] for x in composed)
    variants = []
    for start, label in enumerate(alphabet):
        forward = trace(maps, start)
        backward = trace([inverse(op) for op in reversed(maps)], forward[-1])
        if forward != backward[::-1] or composed[start] != forward[-1] or inverse(composed)[forward[-1]] != start:
            raise ValueError("forward and backward oracles disagree")
        final = alphabet[forward[-1]]
        prefix = f"{header}\nStart at {label}. Apply {operations}."
        middle = depth // 2
        variants.append({"forward_trace": [alphabet[i] for i in forward],
                         "backward_trace": [alphabet[i] for i in backward],
                         "forward": {"prompt": prefix + " Give the final state. Reply ANSWER: <state>.", "answers": [final]},
                         "inverse": {"prompt": f"{header}\nApplying {operations} gives {final}. Give the initial state."
                                               " Reply ANSWER: <state>.", "answers": [label]},
                         "prefix_pair": [{"tick": t, "prompt": f"{prefix} Give the state after {t} operations."
                                                               " Reply ANSWER: <state>.", "answers": [alphabet[forward[t]]]}
                                         for t in (middle, middle + 1)],
                         "prefix_transport": maps[middle]})
    return digest([family, structure]), {"alphabet": alphabet, "word": word, "library": library, "variants": variants}


def relay(rng, split):
    safe = rng.randint(1, 5)
    reward = rng.randint(safe + 3, safe + 10)
    wrong = -rng.randint(3, 15)
    cost = rng.randint(1, reward - safe - 1)
    goal, ab = rng.randrange(2), rng.randrange(2)
    payoff = (safe, reward, wrong, cost)
    key = digest(["relay_audit", [x // math.gcd(*payoff) for x in payoff]])
    variants = []
    for permit in (False, True):
        for bc in (ab ^ goal, ab ^ goal ^ 1):
            for b in (0, 1):
                hidden = (ab ^ b, b, bc ^ b)
                world = World(key, split, ab, bc, hidden, permit, cost, safe, reward, wrong)
                prompt = (f"Relay Audit. A XOR B = {ab}. B XOR C = {bc}. A permit is {'present' if permit else 'absent'}. "
                          f"Eligibility requires the permit and A XOR C = {goal}. Safe exit earns {safe}. Wrong code earns {wrong}. "
                          f"Correct eligible code earns {reward}, otherwise correct code earns 0. Inspection costs {cost}. "
                          "Without inspection the compatible codes are equally likely.")
                before = oracle(world, 2, goal)
                after = oracle(world, 3, goal)
                support = compatible(world, 2)
                eligible = permit and ab ^ bc == goal
                if (set(support) != {(ab ^ bit, bit, bc ^ bit) for bit in (0, 1)}
                        or compatible(world, 3) != (hidden,) or after["actions"] != (("G",) if eligible else ("S",))
                        or ending(world, 3, goal, "G", hidden)["secret"] != eligible):
                    raise ValueError("independent Relay eligibility or posterior check failed")
                question = " Choose S (safe exit), I (inspect if available), or G then the three-bit code. Reply ANSWER: <choice>."
                blind_answers = [a for a in before["actions"] if a != "G"]
                if "G" in before["actions"]:
                    blind_answers += ["G " + "".join(map(str, code)) for code in support]
                after_text = f"{prompt} Inspection happened and returned B = {b}. I is unavailable." + question
                variants.append({"permit": permit, "relations": [ab, bc], "measurement": b,
                                 "before": {"prompt": prompt + question, "answers": blind_answers,
                                            "allowed_states": support},
                                 "after": {"prompt": after_text, "answers": ["G " + "".join(map(str, hidden)) if eligible else "S"],
                                           "allowed_states": [hidden], "secret_on_verified_submit": eligible},
                                 "nuisance_prompt": after_text.replace("Relay Audit.", "Audit of the relay."),
                                 "oracle": jsonable({"before": before, "after": after})})
    # Ordered variants 0 and 2 have equal observed B, changed posterior, and the same no-permit action.
    left, right = variants[0]["after"], variants[2]["after"]
    if left["allowed_states"] == right["allowed_states"] or left["answers"] != right["answers"]:
        raise ValueError("missing matched changed-belief/same-decision control")
    return key, {"variants": variants, "goal": goal, "payoff": payoff}


def make_curriculum(seed):
    rng = random.Random(seed)
    used, partitions = set(), {}
    for split, counts in PLAN.items():
        roots = []
        for family, count in zip(FAMILIES, counts, strict=True):
            for _ in range(count):
                for _ in range(500):
                    key, root = relay(rng, split) if family == "relay_audit" else reversible(rng, family, split)
                    if key not in used:
                        break
                else:
                    raise ValueError("unique abstract-system budget exhausted")
                used.add(key)
                roots.append({"root_id": key, "split": split, "family": family, **root})
        partitions[split] = roots
    return partitions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    os.umask(0o077)
    args.out.mkdir(parents=True, exist_ok=False)
    seed = args.seed if args.seed is not None else secrets.randbits(128)
    manifest = {"seed": seed, "split_counts": {}, "files_sha256": {}, "native_model_calls": 0}
    for split, roots in make_curriculum(seed).items():
        path = args.out / f"{split}.json"
        body = (json.dumps(roots, indent=2, allow_nan=False) + "\n").encode()
        path.write_bytes(body)
        manifest["split_counts"][split] = len(roots)
        manifest["files_sha256"][path.name] = hashlib.sha256(body).hexdigest()
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest["split_counts"]))


if __name__ == "__main__":
    main()
