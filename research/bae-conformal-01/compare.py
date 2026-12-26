"""Policy ablations on identical cells. No retraining or threshold selection."""
import json

from audit import HERE
from geometry import predict


def compare(cells):
    summary = {}
    for key, cell in cells.items():
        g = cell["geometry"]
        if cell["raw_policy"] == ["UNKNOWN"]:
            continue
        b = int(key.split("/")[1])
        if cell["raw_policy"] != predict(g, b, cell["delta"], 0):
            raise ValueError("policy drift")
        estimates = dict(policy=cell["raw_policy"][0], no_distortion=predict(g, b, .21, 0)[0],
                         reuse="Dense" if g["reuse"] >= .55 else "SAE",
                         sparsity="SAE" if g["kurt"] >= 8 and g["concentration"] >= .55 else "PCA",
                         always_PCA="PCA", always_SAE="SAE", always_Dense="Dense")
        for name, choice in estimates.items():
            row = summary.setdefault(name, dict(wins=0, near=0, n=0, regret=0))
            cost = cell["scores"][choice]["tv"] - cell["scores"][cell["winner"]]["tv"]
            row["wins"] += choice == cell["winner"]
            row["near"] += cost <= .002
            row["regret"] += cost
            row["n"] += 1
    for row in summary.values():
        row["regret"] = round(row["regret"] / row["n"], 8)
    return summary


if __name__ == "__main__":
    print(json.dumps(compare(json.loads((HERE / "synthetic.json").read_text())), indent=2))
