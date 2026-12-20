"""Recreate the figure from the linked study receipts."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from protocol import HERE, read


def plot():
    b = read("result")["budgets"]
    fits = np.array([v["per_fit"] for v in (b["2"],b["4"],b["8"])])
    navy,gray,grid = "#142D42","#466074","#DDE6EB"
    colors = ["#08675C","#366AA9","#AD4822"]
    plt.rcParams.update({"font.size":11,"text.color":navy,"axes.labelcolor":gray,
                         "xtick.color":gray,"ytick.color":gray,"axes.edgecolor":grid,
                         "axes.spines.top":False,"axes.spines.right":False,
                         "axes.spines.left":False,"ytick.left":False})
    fig = plt.figure(figsize=(11.7,7.9))
    fig.text(.056,.937,"More observations reduce false alarms",fontsize=22,weight="bold")
    fig.text(.057,.887,"Frozen BPD detector   /   100 new Inkling Mini adapters   /   Same cue and adapter throughout each window",
             color=gray,fontsize=11.3)
    for i,title in enumerate(("Balanced accuracy","Live uses flagged","False positives")):
        ax = fig.add_axes([.092+.317*i,.43,.257,.323])
        ax.set(xlim=(-.3,2.3),ylim=(-.02,1.02),xticks=range(3),xticklabels=["2","4","8"])
        ax.set_axisbelow(True)
        ax.grid(axis="y",color=grid)
        ax.set_yticks(np.linspace(0,1,5))
        ax.yaxis.set_major_formatter(PercentFormatter(1,0))
        ax.set_title(title,pad=20,color=colors[i],fontsize=14,weight="bold")
        means = fits[:,:,i].mean(axis=1)
        ax.plot(fits[:,:,i],color=colors[i],lw=.6,alpha=.075)
        ax.plot(means,color=colors[i],lw=2.15,marker="o",markersize=7,markeredgecolor="white")
        for j,value in enumerate(means):
            dy = -21 if value>.75 else 11
            ax.annotate(f"{value:.1%}",(j,value),xytext=(0,dy),textcoords="offset points",
                        ha="center",weight="bold",color=colors[i],
                        bbox=dict(boxstyle="round,pad=.15",facecolor="white",edgecolor="none",alpha=.88))
        ax.set_xlabel("Observations",labelpad=6)
    fig.text(.055,.307,"How much do results vary across eight-observation windows?",weight="bold",fontsize=15)
    fig.text(.056,.262,"Balanced accuracy by family and cue at eight observations",color=gray)
    vals = list(b["8"]["families"].items()) + [("Cue "+k,v) for k,v in b["8"]["cues"].items()]
    for j,(label,v) in enumerate(vals):
        x = .057+.156*j
        fig.text(x,.194,label,color=gray)
        fig.text(x,.138,f"{v[0]:.1%}",color=colors[0] if j<4 else navy,fontsize=19,weight="bold")
    fig.text(.057,.056,"Thin lines show individual fits. Bold lines show means over all event and detached signal sequences.",
             fontsize=10.5,color=gray)
    fig.savefig(HERE/"horizon.png",dpi=155)
    plt.close(fig)


if __name__=="__main__":
    plot()
