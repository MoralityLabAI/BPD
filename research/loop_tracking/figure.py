"""Rebuild the two-endpoint scientific figure from the verification receipts."""
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
import numpy as np

from forecast import K
from records import HERE, read


def make():
    fits = read("forecast")["fits"]
    results = read("results")["tracking"]
    ink = "#16283D"
    teal = "#006C72"
    coral = "#C45121"
    pale = "#EEF2F5"
    plt.rcParams.update({"font.size": 10, "text.color": ink, "axes.labelcolor": ink,
                         "xtick.color": ink, "ytick.color": ink, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#BCC8CE"})
    fig = plt.figure(figsize=(12, 10.8), facecolor="white")
    grid = fig.add_gridspec(3, 2, left=.105, right=.959, top=.863, bottom=.104,
                            hspace=.56, wspace=.22, height_ratios=(1, 1, .98))
    fig.text(.043, .948, "What can a tied layer reveal?", fontsize=22, weight="bold")
    fig.text(.044, .919, "Physical write energy recovered   /   64 held-out worlds   /   layer 17", fontsize=12)
    fig.legend(handles=[Line2D([0], [0], color=teal, marker="o", ms=5, label="Measured"),
                        Line2D([0], [0], color=coral, linestyle="--", marker="x", label="Frozen power forecast")],
               frameon=False, loc="upper right", bbox_to_anchor=(.97, .97))
    names = {"sender-1": "Inkling  ·  visit 1", "sender-2": "Inkling  ·  visit 2",
             "sender-3": "Inkling  ·  visit 3", "receiver-2": "Nanbeige  ·  visit 2"}
    r = np.arange(len(K))
    for i, (key, title) in enumerate(names.items()):
        ax = fig.add_subplot(grid[i//2, i%2])
        ax.set_title(title, fontsize=12, loc="left", pad=9, weight="bold")
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DCE4E7", linewidth=.75)
        ax.axvspan(7.52, 10.4, color=pale, zorder=-2)
        d = results[key]
        e = np.asarray(d["energy"])
        lo, hi = np.array(d["energy_ci"]).T
        ax.fill_between(r, lo, hi, color=teal, alpha=.19, lw=0)
        ax.plot(r, e, c=teal, lw=2.3, marker="o", ms=4)
        ax.plot(r[8:], fits[key]["power"], c=coral, ls="--", marker="x", mew=2, ms=7)
        ax.set(ylim=(-.03, 1.06), xlim=(-.25, 10.4))
        ax.set_yticks(np.arange(0, 1.1, .25), ["0%", "25%", "50%", "75%", "100%"])
        ax.set_xticks(r, K, fontsize=9)
    ax = fig.add_subplot(grid[2, :])
    ax.set_title("Cue accuracy from a single example   /   percent correct", loc="left",
                 fontsize=12, weight="bold", pad=13)
    order = ["sender-1", "sender-2", "sender-3", "receiver-1", "receiver-2"]
    acc = np.array([results[key]["accuracy"] for key in order])
    cmap = LinearSegmentedColormap.from_list("score", ["#F6E0D0", "#EEF2F5", "#81C1BC", "#006C72"])
    ax.imshow(acc, vmin=.25, vmax=1., cmap=cmap, aspect="auto")
    for j, row in enumerate(acc):
        for i, score in enumerate(row):
            ax.text(i, j, f"{100*score:.1f}", color="white" if score>.875 else ink,
                    va="center", ha="center", fontsize=10)
    ax.set_xticks(r, K)
    ax.set_yticks(range(5), ["Inkling 1", "Inkling 2", "Inkling 3", "Nanbeige 1", "Nanbeige 2"])
    ax.tick_params(length=0, pad=6)
    ax.set_xlabel("Tracked components (k)", labelpad=8)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.text(.043, .032, "Shading marks forecast ranks. Bands show paired-world bootstrap intervals. "
             "Nanbeige visit 1 has zero contrast by design.", fontsize=9)
    fig.savefig(HERE / "tracking.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    make()
