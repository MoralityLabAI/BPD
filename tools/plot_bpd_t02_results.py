"""Plot recorded BPD-T02 errors without executing a model."""

from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    folder = Path(__file__).resolve().parents[1] / "tournament/trm_ci/results"
    report = json.loads((folder / "COMPARISON.json").read_text())
    methods = ("v1", "v2", "v2b", "v2c", "zero_effect_mse", "local_jacobian_mse")
    labels = ("v1", "v2", "v2b", "v2c", "Zero effect", "Native Jacobian")
    colors = ("#2774ae", "#5a8f39", "#c47f17", "#8a5aa8", "#777777", "#202833")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.7), sharex=True, sharey=True)
    for ax, (task, title) in zip(axes, (("sudoku4", "Sudoku4"), ("arc_style", "Synthetic ARC"), ("storyworld", "Storyworld"))):
        roots = [row for row in report["tasks"][task]["root_summary"] if row["phase"] == "comparison"]
        for y, (method, color) in enumerate(zip(methods, colors)):
            values = np.array([row["losses"][method] if method.startswith("v") else row["control_mse"][method] for row in roots])
            ax.scatter(values, y + np.array([-.11, -.035, .035, .11]), s=24, facecolors="none", edgecolors=color, alpha=.65)
            ax.scatter([values.mean()], [y], marker="D", s=56, c=color, edgecolors="white", linewidths=.6, zorder=4)
        ax.set_xscale("log")
        ax.set_xlim(2e-15, 5e-4)
        ax.set_xticks([1e-14, 1e-11, 1e-8, 1e-5])
        ax.set_title(title, fontsize=13, pad=12)
        ax.set_yticks(range(len(methods)), labels)
        ax.set_xlabel("Mean squared error", fontsize=10)
        ax.grid(axis="x", color="#dfe3e8", linewidth=.6)
        ax.set_axisbelow(True)
        for spine in ("top", "right", "left"):
            ax.spines[spine].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].invert_yaxis()
    fig.suptitle("Error in predicting native TRM edits", fontsize=17, x=.06, ha="left", y=.97)
    fig.text(.06, .045, "Diamonds: mean over four model roots. Circles: individual roots. Lower error is better.\n"
             "The native Jacobian control has privileged derivative access. Registered development study BPD-T02.", fontsize=9, color="#495362")
    fig.subplots_adjust(left=.13, right=.985, top=.83, bottom=.23, wspace=.12)
    fig.savefig(folder / "response_mse.png", dpi=180, facecolor="white")
    fig.savefig(folder / "response_mse.svg", facecolor="white")
    svg = folder / "response_mse.svg"
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
    plt.close(fig)


if __name__ == "__main__":
    main()
