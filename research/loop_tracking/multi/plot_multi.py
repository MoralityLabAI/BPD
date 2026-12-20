"""Render directly from the verified summaries and per-prompt measurements."""
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter, MaxNLocator
import numpy as np

from ledger import HERE, read


def draw():
    result, behavior = read("result"), read("behavior")
    navy, mid, grid = "#162E46", "#496075", "#DDE5E8"
    teal, orange = "#007973", "#C45A23"
    plt.rcParams.update({"font.size":10.5, "text.color":navy, "axes.labelcolor":navy,
                         "xtick.color":mid, "ytick.color":mid, "axes.edgecolor":grid,
                         "axes.spines.top":False, "axes.spines.right":False,
                         "axes.spines.left":False, "ytick.left":False})
    fig = plt.figure(figsize=(11.8, 8.7), facecolor="white")
    fig.text(.06, .937, "Does BPD recognize a live link on a new adapter?", fontsize=21, weight="bold")
    fig.text(.06, .893, "96 matched pairs of Inkling Mini adapters   /   64 worlds   /   Public cue fixed within each comparison",
             fontsize=11.5, color=mid)
    ax = fig.add_axes([.222, .508, .672, .311])
    ax.set_axisbelow(True)
    ax.set_xlim(.10, .90)
    ax.set_ylim(-.6, 3.6)
    ax.set_xticks(np.arange(.1, .901, .1))
    ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
    ax.grid(axis="x", linewidth=.8, color=grid)
    ax.set_yticks([3, 2, 1, 0], labels=["One  /  unseen", "One  /  familiar",
                                      "Two  /  unseen", "Two  /  familiar"])
    for x, label in [(.50, "Chance"), (.60, "Target")]:
        ax.axvline(x, linestyle="--", linewidth=1, color=mid)
        ax.text(x, 1.036, label, ha="center", transform=ax.get_xaxis_transform(), color=mid, fontsize=10)
    ax.axhline(1.5, color=grid, lw=1)
    rng = np.random.default_rng(15)
    for k in [1, 2]:
        b = result["budgets"][str(k)]
        for j, key in enumerate(["unseen", "familiar"]):
            y = 3-(k-1)*2-j
            cohort = b[key]
            c = orange if j else teal
            values = np.array(cohort["per_fit"])[:, 0]
            ax.scatter(values, y+rng.uniform(-.205,.205,len(values)), s=17,
                       alpha=.40, c=c, edgecolor="none")
            if not j:
                p = b["primary"]
                ax.plot([p["low"], p["high"]], [y, y], color=navy, lw=2.0, zorder=4)
            ax.scatter(cohort["mean"], y, marker="D", color=navy, edgecolor="white", s=59, zorder=5)
            ax.text(1.018, y, f'{cohort["mean"]:.1%}', transform=ax.get_yaxis_transform(),
                    weight="bold", va="center", fontsize=11)
    ax.set_xlabel("Balanced accuracy for live versus independently routed observations", labelpad=9)
    fig.text(.06,.413,"Each dot is one fit. Diamonds show means. Lines show simultaneous 95% bounds for unseen directions.",
             color=mid, fontsize=10.5)
    fig.text(.06,.338,"How much do adapters change the next-token distribution?", fontsize=15.5, weight="bold")
    bx = fig.add_axes([.114,.103,.55,.178])
    tv = np.asarray([r["tv"] for r in behavior["pairs"]])
    names = ["Route", "Team", "Stack", "Grid"]
    for j in range(4):
        y = 3-j
        v = tv[:, 2*j:2*j+2].ravel()
        bx.scatter(v, y+rng.uniform(-.21,.21,len(v)), s=13, color=teal, alpha=.38, edgecolor="none")
        bx.scatter(v.mean(), y, marker="D", color=navy, s=53, edgecolor="white", zorder=4)
    bx.set_yticks([3,2,1,0], labels=names)
    bx.set_xlim(0,max(1.e-5, tv.max()*1.06))
    bx.set_axisbelow(True)
    bx.xaxis.set_major_locator(MaxNLocator(nbins=6))
    bx.xaxis.set_major_formatter(PercentFormatter(1, decimals=None))
    bx.grid(axis="x", color=grid)
    bx.set_xlabel("Total variation between independent fits", labelpad=7)
    h = result["heads"]["pairs"]
    fig.text(.712,.245,f'{h["mean_tv"]:.3%}',color=teal,fontsize=19,weight="bold")
    fig.text(.712,.218,"mean total variation",fontsize=10,color=mid)
    fig.text(.712,.166,f'{h["argmax_changes"]} of {h["n"]}',fontsize=17,weight="bold")
    fig.text(.712,.138,"top tokens changed",fontsize=10,color=mid)
    fig.text(.712,.091,"48 disjoint pairs × 8 prompts",fontsize=10,color=mid)
    fig.savefig(HERE/"transfer_multi.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    draw()
