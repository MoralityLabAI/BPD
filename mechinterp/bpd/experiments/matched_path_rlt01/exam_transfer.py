"""Structured transfer only, with a partial mapping repeated three times per decision."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

from train import SEEDS, Reader, digest
from warmup import ARMS


def score(folder, exam, output):
    torch.set_num_threads(1)
    rows = json.loads(exam.read_text())
    if len(rows) != 288 or len({r["root"] for r in rows}) != 72:
        raise ValueError("wrong public GRADER rewiring panel")
    for i in range(0, len(rows), 4):
        group = rows[i : i + 4]
        if len({r["root"] for r in group}) != 1 or [r["truth"] for r in group] != [
            True,
            True,
            False,
            False,
        ]:
            raise ValueError("unpaired transfer")
    graph = torch.tensor([r["table"] for r in rows])[:, None, :].expand(-1, 3, -1)
    start = torch.tensor([r["start"] for r in rows])
    end = torch.tensor([r["target"] for r in rows])
    truth = torch.tensor([r["truth"] for r in rows])
    # The independent oracle checks only the test labels.
    for r in rows:
        x = r["start"]
        for _ in range(3):
            x = r["table"][x]
        if (x == r["target"]) != r["truth"]:
            raise ValueError("bad table label")
    with output.open("x", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "arm",
                "mode",
                "seed",
                "correct",
                "positive",
                "negative",
                "complete",
                "n",
                "sha256",
            ]
        )
        for arm, mode in ARMS:
            for seed in SEEDS:
                model = Reader(mode)
                path = folder / f"{arm}-{mode}-{seed}.npz"
                if (
                    digest(path)
                    != json.loads(path.with_suffix(".json").read_text())["sha256"]
                ):
                    raise ValueError("changed checkpoint")
                with np.load(path, allow_pickle=False) as store:
                    model.load_state_dict(
                        {k: torch.from_numpy(x) for k, x in store.items()}
                    )
                with torch.inference_mode():
                    decision = model(graph, start)[:, -1].argmax(-1) == end
                ok = decision == truth
                writer.writerow(
                    [
                        arm,
                        mode,
                        seed,
                        int(ok.sum()),
                        int(ok[truth].sum()),
                        int(ok[~truth].sum()),
                        int(ok.reshape(-1, 4).all(1).sum()),
                        72,
                        digest(path),
                    ]
                )


if __name__ == "__main__":
    score(*(Path(x) for x in sys.argv[1:]))
