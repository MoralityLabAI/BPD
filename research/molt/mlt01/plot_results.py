"""Render the registered seed-level effects without inferential intervals."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent
ARMS = [("residual", "Residual loop"), ("molt_r", "MoLT-R"),
        ("molt_kv", "MoLT-KV"), ("umolt", "U-MoLT")]


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, ax = plt.subplots(figsize=(9, 5.2), constrained_layout=True)
    colors = ["#64748b", "#8057a1", "#b86d32", "#087f8c"]
    for col, (arm, label) in enumerate(ARMS):
        effects = []
        for seed, offset in zip((11, 23, 37), (-.12, 0, .12)):
            record = json.loads((ROOT / f"results/pilot/{arm}_seed{seed}/result.json").read_text())
            value = 100 * record["primary_effect"]
            effects.append(value)
            ax.scatter(col + offset, value, s=58, marker="o", zorder=4,
                       facecolors=colors[col] if record["base_fidelity_gate_passed"] else "white",
                       edgecolors=colors[col], linewidths=1.6)
            if not record["structural_checks_passed"]:
                ax.scatter(col + offset, value, marker="x", s=40, color="#b91c1c", zorder=5)
        mean = sum(effects) / len(effects)
        ax.plot([col - .23, col + .23], [mean, mean], color=colors[col], lw=2)
        ax.text(col + .27, mean, f"{mean:.2f}", color=colors[col], va="center", fontsize=9)
    ax.axhline(10, color="#64748b", lw=1.2, ls="--")
    ax.text(3.42, 10.45, "Registered minimum: 10 pp", ha="right", color="#475569", fontsize=9)
    ax.axhline(0, color="#cbd5e1", lw=.8)
    ax.set_xticks(range(4), [label for _, label in ARMS])
    ax.set_ylim(-2, 21)
    ax.set_xlim(-.45, 3.55)
    ax.set_ylabel("Complete donor signature gain over matched shams (pp)")
    ax.set_title("MLT-01: last-position KV transport", loc="left", weight="bold", pad=15)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=.13)
    legend = [Line2D([], [], marker="o", color="#475569", linestyle="none", label="Clean fidelity passed"),
              Line2D([], [], marker="o", color="#475569", markerfacecolor="white", linestyle="none", label="Clean fidelity failed"),
              Line2D([], [], color="#475569", label="Mean across 3 seeds"),
              Line2D([], [], marker="x", color="#b91c1c", linestyle="none", label="FP32 parity gate failed")]
    ax.legend(handles=legend, loc="upper left", frameon=False, fontsize=8, ncol=2)
    fig.supxlabel("Each dot is one trained model. All seeds retained; 64 prefix pairs per model, 20 continuations per pair.\nDevelopment pilot. Data source: results/pilot/*/result.json", fontsize=8, color="#475569")
    folder = ROOT / "figures"
    folder.mkdir(exist_ok=True)
    fig.savefig(folder / "primary_effects.png", dpi=180)
    fig.savefig(folder / "primary_effects.svg")
    vector_path = folder / "primary_effects.svg"
    vector_path.write_text("\n".join(line.rstrip() for line in vector_path.read_text().splitlines()) + "\n")


if __name__ == "__main__":
    main()
