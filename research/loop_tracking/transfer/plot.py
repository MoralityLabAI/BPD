"""Regenerate the paired adapter comparison from the replay receipt."""
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from binding import HERE, read
from cases import FAMILIES


def make():
    report = read("result")
    values = np.array([r["meters"]["innovation"] for r in report["rows"][1:]]).reshape(-1, 2)
    new, known = values.T
    p = report["primary"]
    teal, rust, ink = "#006D6B", "#BA4B1A", "#192C41"
    plt.rcParams.update({"font.size":11, "text.color":ink, "axes.labelcolor":ink,
                         "xtick.color":ink, "ytick.color":ink, "axes.edgecolor":"#C7D1D6",
                         "axes.spines.top":False, "axes.spines.right":False})
    fig = plt.figure(figsize=(12, 8.2))
    fig.text(.06, .931, "Does the frozen detector transfer to new meters?", fontsize=21, weight="bold")
    fig.text(.061, .886, "Projected write residual   /   96 paired adapter fits   /   64 common worlds",
             fontsize=12)
    ax = fig.add_axes([.098, .465, .84, .325])
    x = np.arange(1, len(values)+1)
    ax.vlines(x, new, known, color="#CBDAE0", lw=1.05)
    ax.scatter(x, known, label="Familiar meter, retrained", c=teal, s=19, zorder=3)
    ax.scatter(x, new, label="Unseen meter", c=rust, s=22, zorder=4)
    ax.set(xlim=(0, 97), ylim=(.235,.77), xlabel="Independent training set", xticks=[1,16,32,48,64,80,96])
    ax.set_yticks([.25,.35,.45,.5,.6,.7,.75])
    ax.yaxis.set_major_formatter(PercentFormatter(1,0))
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#E8EBEF")
    ax.axhline(.5, color="#4B6C81", linestyle="--", lw=1.2)
    ax.axhline(.6, color="#867656", linestyle=":", lw=1.2)
    ax.legend(ncol=2, loc="lower left", bbox_to_anchor=(-.02,1.01), frameon=False)
    ax.text(1.004, .50, "Chance", fontsize=9, color="#496376",
            transform=ax.get_yaxis_transform(), va="center")
    ax.text(1.004, .60, "Target", fontsize=9, color="#7B623D",
            transform=ax.get_yaxis_transform(), va="center")
    fig.text(.06, .343, "Balanced accuracy by simulator policy", fontsize=14, weight="bold")
    tbl = fig.add_axes([.055, .144, .89, .165])
    tbl.axis("off")
    body = []
    for name, key in [("Unseen meter", "unseen"), ("Familiar meter", "familiar")]:
        record = report[key]
        body.append([name]+[f"{record['by_family'][f]:.1%}" for f in FAMILIES]+[
                     f"{record['means']['innovation']:.1%}"])
    table = tbl.table(cellText=body, colLabels=["", "Spend cap", "Race rank", "Trend", "Majority", "Pooled"],
                      colWidths=[.215,.16,.16,.16,.16,.145], cellLoc="center", bbox=[0,0,1,1])
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    for (i,j),cell in table.get_celld().items():
        cell.set_facecolor(["#EDF1F5","#FDF1EB","#E7F3F2"][i])
        cell.set_edgecolor("white")
        cell.get_text().set_color([ink,rust,teal][i])
        if not i or j in (0,5):
            cell.get_text().set_weight("bold")
    fig.text(.06, .087, f"Unseen mean {p['mean']:.1%}    ·    95% adapter-level bound {p['low']:.1%} to {p['high']:.1%}"
             "    ·    60% practical target    ·    75% single-row ceiling", fontsize=11)
    fig.text(.06, .046, "Each vertical segment pairs two fits trained on identical examples. "
             "The detector receives neither adapter identity nor meter direction.", fontsize=9.5)
    fig.savefig(HERE/"transfer.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    make()
