"""Export verified train-only BLC-09B permutation trajectories for DataGoblin."""

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import random
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from tml_renderers.renderers import Inkling2

import transpose as gym

SCHEMA = "datagoblin.blc09b.train.v1"
BASE_SOURCE = "6a7eca333f635c79b0f25f74d51c46c2fab9ea38"
TRAIN_SEED = 202612053100
TRAIN_ROOTS = 64


def training_cases(excluded):
    seen = set(excluded)
    for root in range(TRAIN_SEED, TRAIN_SEED + TRAIN_ROOTS):
        for depth in gym.DEPTHS:
            rng = random.Random(f"blc09b:train:{root}:{depth}")
            while True:
                g = [rng.sample(range(8), 8) for _ in range(depth)]
                inv = gym.invert(g)
                base, inverse = gym.digest(g), gym.digest(inv)
                pair = {base, inverse}
                if (
                    len(pair) == 2
                    and not seen & pair
                    and all(int(h, 16) % 10 < 8 for h in pair)
                ):
                    seen.update(pair)
                    break
            start = rng.randrange(8)
            target = gym.solve({"direction": "forward", "rows": g, "node": start})
            yield {
                "root": root,
                "depth": depth,
                "graph": g,
                "graph_hash": base,
                "inverse_hash": inverse,
                "start": start,
                "end": target,
            }


def witness(task):
    node = task["node"]
    states = [node]
    reverse = task["direction"] == "inverse"
    for row in reversed(task["rows"]) if reverse else task["rows"]:
        node = (
            next(i for i, mapped in enumerate(row) if mapped == node)
            if reverse
            else row[node]
        )
        states.append(node)
    return states


def export(out):
    dev = {
        h
        for case in gym.registry(64, gym.DEPTHS)
        for h in (case["graph_hash"], case["inverse_hash"])
    }
    transport = Path(__file__).resolve().parent.parent / "blc08" / "run.py"
    gym.load_transport(
        transport
    )  # Verify the renderer source blob and free model identity.
    spec = importlib.util.spec_from_file_location("blc08_transport", transport)
    provider = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(provider)
    tokenizer = Inkling2(0.1).tokenizer
    rows, train = [], set()
    for case in training_cases(dev):
        graph_hash, inverse_hash = case["graph_hash"], case["inverse_hash"]
        train.update((graph_hash, inverse_hash))
        traces = {}
        for arm in gym.ARMS[:-1]:
            task, gold = gym.task_for(case, arm)
            states = witness(task)
            traces[arm] = states
            assert states[-1] == gold
            user = provider.prompt(task)
            assistant = json.dumps({"answer": gold}, separators=(",", ":"))
            rows.append(
                {
                    "id": gym.digest([SCHEMA, graph_hash, arm]),
                    "split": "train",
                    "arm": arm,
                    "root": case["root"],
                    "depth": case["depth"],
                    "graph_hash": graph_hash,
                    "inverse_hash": inverse_hash,
                    "task": task,
                    "witness": states,
                    "source": "exact_solver",
                    "source_commit": BASE_SOURCE,
                    "prompt_tokens": len(tokenizer.encode_ordinary(user)),
                    "target_tokens": len(tokenizer.encode_ordinary(assistant)),
                    "messages": [
                        {"role": "user", "content": user},
                        {"role": "assistant", "content": assistant},
                    ],
                }
            )
        assert (
            traces["inverse_search"]
            == traces["inverse_indexed"]
            == traces["forward"][::-1]
        )
    assert not train & dev and len(train) == 4 * TRAIN_ROOTS
    payload = "".join(
        json.dumps(row, separators=(",", ":")) + "\n" for row in rows
    ).encode()
    manifest = {
        "schema_version": SCHEMA,
        "bpd_base_commit": BASE_SOURCE,
        "source_repository": "MoralityLabAI/BPD",
        "source": "exact_solver",
        "model_inference_calls": 0,
        "train_only": True,
        "development_rows_exported": 0,
        "training_roots": TRAIN_ROOTS,
        "training_graphs": 2 * TRAIN_ROOTS,
        "training_oriented_hashes": len(train),
        "verified_sft_rows": len(rows),
        "cross_split_graph_overlap": 0,
        "checked_development_oriented_hashes": len(dev),
        "development_hash_commitment": gym.digest(sorted(dev)),
        "transport_git_blob": gym.TRANSPORT_BLOB,
        "tokenizer": f"tml-renderers {importlib.metadata.version('tml-renderers')} Inkling2/H200k",
        "token_counts_scope": "message content only",
        "files_sha256": {"sft.jsonl": hashlib.sha256(payload).hexdigest()},
    }
    with ZipFile(out, "x") as archive:
        for name, data in (
            ("manifest.json", (json.dumps(manifest, indent=2) + "\n").encode()),
            ("sft.jsonl", payload),
        ):
            entry = ZipInfo(name)
            entry.compress_type = ZIP_DEFLATED
            archive.writestr(entry, data)
    print(json.dumps(manifest, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    export(parser.parse_args().out)


if __name__ == "__main__":
    main()
