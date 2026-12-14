"""Train fixed GSF-10 roots and freeze blinded component-lesion rosters."""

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
from research.bpd_foundations.wemm_theta01.prepare_gsf_lesion import SETTINGS
from research.bpd_foundations.wemm_theta01.prepare_recurrent_feedback import write_json
from research.bpd_foundations.wemm_theta01.run_gsf_components import HOST_FREE_FLOOR, PROCESS_RSS_CAP
from research.bpd_foundations.wemm_theta01.run_nan_theta_wemm import sha256_file


SEEDS = (1009, 1013, 1019, 1021, 1031, 1033, 1039, 1049)
NAMESPACE = "BPD/wemm-theta/gsf-paired-head-localization/v1"
COUNTS = {"train": 256, "fit": 64, "development": 96}
EARLIER = ("gsf_feedback_metrics.json", "gsf_component_metrics.json", "gsf_lesion_metrics.json")


def prefixed_rows(gym, seed, role, count, seen, namespace=NAMESPACE):
    rows = []
    for index in range(count):
        parity = index % 2
        nonce = 0
        while True:
            source = hashlib.sha256(f"{namespace}/{seed}/{role}/{index}/{nonce}".encode()).hexdigest()
            rng = random.Random(int(source, 16))
            prefix = (rng.choice(range(parity, gym.VOCAB, 2)), *(
                rng.randrange(gym.VOCAB) for _ in range(gym.PREFIX - 1)
            ))
            if prefix not in seen:
                break
            nonce += 1
        seen.add(prefix)
        period = 1 + prefix[0] % 2
        target = gym.truth({"prefix": prefix, "period": period})[gym.PREFIX]
        rows.append({"id": source, "prefix": list(prefix), "period": period, "target": target, "nonce": nonce})
    return rows


def lesion_roster(seeds=SEEDS, namespace=NAMESPACE):
    records = {}
    for i, seed in enumerate(seeds):
        digest = hashlib.sha256(f"{namespace}/lesion/{seed}".encode()).digest()
        rng = random.Random(int.from_bytes(digest, "big"))
        if i % 2 == 0:
            tier, mask = "leading", rng.sample(range(8), 4)
        else:
            tier, mask = "mixed", rng.sample(range(8), 2) + rng.sample(range(8, 20), 2)
        records[str(seed)] = {"tier": tier, "components": sorted(mask)}
    return records


def rosters(gym, seeds=SEEDS, namespace=NAMESPACE, earlier=EARLIER):
    seen = {tuple(gym.world(split, i)["prefix"]) for split in gym.SPLITS for i in range(1024)}
    for name in earlier:
        receipt = json.loads(Path(__file__).with_name(name).read_text(encoding="utf-8"))
        groups = [receipt["roster"]] if "roster" in receipt else receipt["rosters"].values()
        seen.update(tuple(row["prefix"]) for group in groups for rows in group.values() for row in rows)
    excluded = len(seen)
    return {str(seed): {role: prefixed_rows(gym, seed, role, count, seen, namespace)
                       for role, count in COUNTS.items()}
            for seed in seeds}, excluded


def main(seeds=SEEDS, namespace=NAMESPACE, earlier=EARLIER):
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
    rows, excluded = rosters(gym, seeds, namespace, earlier)
    args.out.mkdir()
    write_json(args.out / "rosters.json", {"namespace": namespace, "roots": rows, "excluded_prefixes": excluded})
    write_json(args.out / "lesions.json", lesion_roster(seeds, namespace))
    finished = {}
    for seed in seeds:
        budget.check()
        model, receipt = gym.fit_target("final_only", seed, rows[str(seed)]["train"], SETTINGS)
        if not math.isfinite(receipt["last_loss"]):
            raise ValueError(f"Nonfinite training loss for registered seed {seed}")
        checkpoint = args.out / f"trained_{seed}.pt"
        torch.save(model.state_dict(), checkpoint)
        finished[str(seed)] = {**receipt, "seed": seed, "checkpoint_sha256": sha256_file(checkpoint)}
        write_json(args.out / f"trained_{seed}.json", finished[str(seed)])
        print(f"Trained GSF-10 seed {seed}: final batch NLL {receipt['last_loss']:.7f}", flush=True)
    budget.check()
    write_json(args.out / "training.json", {
        "source_sha256": gsf.SOURCE_SHA256, "source_commit": gsf.SOURCE_COMMIT,
        "roster_sha256": sha256_file(args.out / "rosters.json"), "lesions_sha256": sha256_file(args.out / "lesions.json"),
        "roots": finished, "torch": str(torch.__version__), "elapsed_seconds": time.monotonic() - start,
        "peak_sampled_rss_bytes": budget.peak_rss, "minimum_sampled_available_bytes": budget.min_available,
    })


if __name__ == "__main__":
    main()
