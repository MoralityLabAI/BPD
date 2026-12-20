"""Create a report figure strictly from replayable aggregate scores."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter
import numpy as np

from analysis_blind import VIEWS
from study import HERE, get
from policies import FAMILIES


def make():
    d = get("summary")["detection"]
    ink, teal, rust = "#172C40", "#056D71", "#BC5026"
    plt.rcParams.update({"font.size": 11, "text.color": ink, "axes.labelcolor": ink,
                         "xtick.color": ink, "ytick.color": ink, "axes.edgecolor": "#BDC8CE"})
    labels = ["Downstream router", "Write innovation", "Upstream read", "Projected output", "Early receiver"]
    fig = plt.figure(figsize=(11.8, 8.2), facecolor="white")
    fig.text(.046, .934, "Can the monitor tell when the link is live?", fontsize=21, weight="bold")
    fig.text(.047, .889, "Balanced accuracy   /   128 held-out worlds   /   the same cue in both conditions",
             fontsize=12)
    ax = fig.add_axes([.231, .555, .678, .255])
    ax.set(xlim=(.245, .805), ylim=(4.5, -.55))
    ax.axvline(.5, color="#57788A", lw=1.2, ls="--")
    ax.axvline(.75, color=rust, lw=1.2, ls=":")
    ax.text(.5, -.80, "Chance", color="#3A596B", fontsize=10, ha="center")
    ax.text(.75, -.80, "Ceiling", color=rust, fontsize=10, ha="center")
    ax.set_xticks(np.arange(.25, .76, .05))
    ax.xaxis.set_major_formatter(PercentFormatter(1., decimals=0))
    ax.set_yticks(range(5), labels)
    ax.tick_params(length=0, pad=9)
    for i, k in enumerate(VIEWS):
        color = teal if i<2 else "#647C8A"
        v = d[k]["balanced"]
        if i < 2:
            ax.plot([d[k]["lower"], v], [i, i], color=color, lw=2, zorder=2)
            ax.plot(d[k]["lower"], i, "|", markersize=12, color=color)
        ax.plot(v, i, "o", color=color, markersize=9)
        ax.text(v+.012, i, f"{100*v:.1f}%", va="center", weight="bold")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#E3E9EC", linewidth=.9)
    for spine in ("top", "left", "right"):
        ax.spines[spine].set_visible(False)
    fig.text(.047, .444, "By private policy family", fontsize=14, weight="bold")
    heat = fig.add_axes([.231, .164, .678, .232])
    mat = [[d[k]["by_family"][s] for s in FAMILIES["test"]] for k in VIEWS]
    cmap = LinearSegmentedColormap.from_list("accuracy", ["#E0A589", "#F2F4F7", "#047175"])
    heat.imshow(mat, cmap=cmap, vmin=.25, vmax=.75, aspect="auto")
    for i, row in enumerate(mat):
        for j, val in enumerate(row):
            heat.text(j, i, f"{val:.1%}", ha="center", va="center", color="white" if val>.663 else ink)
    heat.set_yticks(range(5), labels)
    heat.set_xticks(range(4), ["Interval", "Schedule", "Equality", "Two-input gate"])
    heat.tick_params(length=0, pad=9)
    for edge in heat.spines.values():
        edge.set_visible(False)
    fig.text(.046, .062, "Bars show simultaneous 95% lower bounds for the two planned monitors. "
             "The remaining three rows are controls.", fontsize=10)
    fig.text(.046, .034, "Half of the independent signs reproduce the live observation exactly. "
             "Each family contributes 32 worlds.", fontsize=10)
    fig.savefig(HERE/"blind-use.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    make()
