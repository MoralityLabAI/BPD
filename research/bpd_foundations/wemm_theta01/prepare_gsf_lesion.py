"""Freeze source-law GSF-10 prefixes and train the two registered target roots."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import time

import torch

from research.bpd_foundations.nan_theta01.native_parity import HostBudget
from research.bpd_foundations.theta01.probe import configure
from research.bpd_foundations.wemm_theta01 import run_gsf_feedback as gsf
from research.bpd_foundations.wemm_theta01.prepare_recurrent_feedback import write_json
from research.bpd_foundations.wemm_theta01.run_gsf_components import HOST_FREE_FLOOR, PROCESS_RSS_CAP
from research.bpd_foundations.wemm_theta01.run_nan_theta_wemm import sha256_file


NAMESPACE = "BPD/wemm-theta/gsf-reversible-lesion/v1"
ROOTS = ("archived", "431", "659")
FIT_COUNT = 64
DEV_COUNT = 96
TRAIN_COUNT = 256
SETTINGS = {"base_steps": 240, "batch": 16}


def rosters(gym):
    prior = {tuple(gym.world(split, i)["prefix"]) for split in gym.SPLITS for i in range(1024)}
    for version in ("gsf_feedback_metrics.json", "gsf_component_metrics.json"):
        receipt = json.loads(Path(__file__).with_name(version).read_text(encoding="utf-8"))
        prior.update(tuple(row["prefix"]) for group in receipt["roster"].values() for row in group)
    seen = set(prior)
    roots = {}
    for root in ROOTS:
        groups = {"fit": FIT_COUNT, "development": DEV_COUNT}
        if root != "archived":
            groups["train"] = TRAIN_COUNT
        roots[root] = {}
        for role, count in groups.items():
            rows = []
            for index in range(count):
                source = hashlib.sha256(f"{NAMESPACE}/{root}/{role}/{index}".encode()).hexdigest()
                rng = random.Random(int(source, 16))
                parity = index % 2
                prefix = (rng.choice(range(parity, gym.VOCAB, 2)), *(
                    rng.randrange(gym.VOCAB) for _ in range(gym.PREFIX - 1)
                ))
                if prefix in seen:
                    raise ValueError(f"Registered prefix collision in {root}/{role}/{index}")
                seen.add(prefix)
                period = 1 + prefix[0] % 2
                target = gym.truth({"prefix": prefix, "period": period})[gym.PREFIX]
                rows.append({"id": source, "prefix": prefix, "period": period, "target": target})
            roots[root][role] = rows
    return roots, len(prior)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    configure()
    torch.set_num_interop_threads(1)
    budget = HostBudget(min_available_bytes=HOST_FREE_FLOOR, max_rss_bytes=PROCESS_RSS_CAP)
    budget.check()
    start = time.monotonic()
    gym, _ = gsf.target_model(args.source, args.checkpoint)
    roots, prior_count = rosters(gym)
    args.out.mkdir()
    write_json(args.out / "rosters.json", {"namespace": NAMESPACE, "roots": roots, "excluded_prefixes": prior_count})
    receipts = {"archived": {"checkpoint_sha256": gsf.CHECKPOINT_SHA256, "weights_hash": gsf.STATE_SHA256}}
    for root in ROOTS[1:]:
        budget.check()
        started = time.monotonic()
        model, receipt = gym.fit_target("final_only", int(root), roots[root]["train"], SETTINGS)
        if not math.isfinite(receipt["last_loss"]):
            raise ValueError(f"Nonfinite loss in registered target fit {root}")
        checkpoint = args.out / f"trained_{root}.pt"
        torch.save(model.state_dict(), checkpoint)
        receipts[root] = {**receipt, "seed": int(root), "checkpoint_sha256": sha256_file(checkpoint),
                          "seconds": time.monotonic() - started}
        write_json(args.out / f"trained_{root}.json", receipts[root])
        print(f"Trained GSF-10 seed {root}: {receipt['last_loss']:.7f}", flush=True)
    budget.check()
    write_json(args.out / "training.json", {"target_source_commit": gsf.SOURCE_COMMIT,
               "target_source_sha256": gsf.SOURCE_SHA256, "roster_sha256": sha256_file(args.out / "rosters.json"),
               "roots": receipts, "torch": str(torch.__version__), "elapsed_seconds": time.monotonic() - start,
               "minimum_sampled_available_bytes": budget.min_available, "peak_sampled_rss_bytes": budget.peak_rss})


if __name__ == "__main__":
    main()
