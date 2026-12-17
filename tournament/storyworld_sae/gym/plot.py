"""Render observed probe RMSE by visit and exact semantic target."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np


def plot(results, output, method="sae"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    report = json.loads(Path(results).read_text())
    if report.get("schema") != "swl01/probe-evaluation/v1":
        raise ValueError("plot needs an evaluated capture receipt")
    visits = report["visits"]
    names = list(visits[0]["methods"][method]["target_root_rmse"])
    data = np.array([[v["methods"][method]["target_root_rmse"][name] for v in visits] for name in names])
    fig, ax = plt.subplots(figsize=(max(6, len(visits)*0.6), max(4, len(names)*0.3)))
    image = ax.imshow(data, aspect="auto", cmap="viridis_r", interpolation="nearest", vmin=0)
    ax.set_xticks(range(len(visits)), [str(v["address"]["visit"]) for v in visits])
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("Actual captured layer visit")
    ax.set_title(f"{method.upper()} semantic decoding: root-weighted RMSE\n{report['n_roots']} fresh evaluation roots")
    fig.colorbar(image, ax=ax, label="RMSE in target units (lower is better)")
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results")
    p.add_argument("output")
    p.add_argument("--method", choices=("sae", "raw", "pca", "random"), default="sae")
    a = p.parse_args()
    plot(a.results, a.output, a.method)
