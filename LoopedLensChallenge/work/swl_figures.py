"""Build study figures exclusively from measured captures and frozen predictions."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/swl01"
LOCAL = OUT / "local"
FIG = OUT / "figures"
os.environ["MPLCONFIGDIR"] = str(ROOT / "work/mpl")
os.environ["OPENBLAS_NUM_THREADS"] = "2"
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
sys.path.insert(0, str(ROOT / "work/swl01-source/tournament/storyworld_sae"))
from gym import analyze
from gym.sae import TopKSAE


def read(path):
    return json.loads(path.read_bytes())


def write_table(name, records):
    with (FIG / name).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)


def render(ax, matrix, columns, rows, *, cmap, low=None, high=None):
    plot = ax.imshow(matrix, aspect="auto", cmap=cmap, vmin=low, vmax=high)
    ax.set_xticks(range(len(columns)), columns)
    ax.set_yticks(range(len(rows)), rows)
    ax.tick_params(axis="both", length=0, labelsize=9)
    for edge in ax.spines.values():
        edge.set_visible(False)
    return plot


def semantic(remote=False):
    dataset = OUT / "ndif-fit" if remote else LOCAL
    prefix = "ndif-" if remote else ""
    fitted = dataset / "frozen"
    evaluation = dataset / "evaluation"
    result = read(evaluation / "results.json")
    addresses = [v["address"]["visit"] for v in result["visits"]]
    meta = read(dataset / ("evaluation-capture/manifest.json" if remote else "capture-evaluation-manifest.json"))
    rows = meta["rows"]
    targets, names = analyze.load_targets(OUT / "bank/evaluator/evaluation_targets.npz", rows)
    with np.load(fitted / "probe_0_raw.npz") as data:
        average = data["target_mean"]
    groups = {
        "Joint posterior": [i for i, name in enumerate(names) if len(name) == 5 and name.startswith("p_") and set(name[2:]) <= {"0", "1"}],
        "P(A XOR C)": [names.index("p_A_xor_C")],
        "Value of information": [names.index("information_value_gross")],
        "Optimal actions": [i for i, name in enumerate(names) if name.endswith("_optimal")],
    }
    assert [len(indices) for indices in groups.values()] == [8, 1, 1, 3]
    methods = {"raw": "Raw residual", "pca": "Rank-8 PCA", "sae": "TopK SAE", "random": "Random dictionary"}
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 6.6), constrained_layout=True)
    records = []
    for (method, title), ax in zip(methods.items(), axes.flat):
        grid = np.zeros((4, len(addresses)))
        for i, visit in enumerate(addresses):
            with np.load(evaluation / f"predictions_{i}_{method}.npz") as data:
                assert data["case_ids"].tolist() == [r["case_id"] for r in rows]
                pred = data["prediction"]
            for g, (label, indices) in enumerate(groups.items()):
                rmse = np.sqrt(np.mean((pred[:,indices]-targets[:,indices])**2))
                baseline = np.sqrt(np.mean((average[indices]-targets[:,indices])**2))
                grid[g,i] = 1-rmse/baseline
                records.append(dict(method=method, target=label, visit=visit, rmse=rmse, training_mean_rmse=baseline, relative_gain=grid[g,i]))
        plot = render(ax, grid, addresses, list(groups), cmap="RdBu", low=-1, high=1)
        ax.set_title(title, loc="left")
        ax.set_xlabel("Actual model visit")
    fig.colorbar(plot, ax=axes, shrink=0.8, label="1 − RMSE / training-mean RMSE   (higher is better)", extend="both")
    title = "NDIF readouts at early and late visits" if remote else "Local semantic readouts across recurrent visits"
    fig.suptitle(f"{title}\n{result['n_roots']} held-out worlds · {len(rows)} table prompts · equal weight per world", fontsize=15)
    fig.savefig(FIG / (prefix+"semantic-readouts.png"), dpi=170)
    plt.close(fig)
    write_table(prefix+"semantic-readouts.csv", records)
    if remote:
        return
    with np.load(LOCAL / "capture-evaluation.npz") as data:
        states = data["activations"]
    stages = np.array([r["evidence_stage"] for r in rows])
    selection = read(LOCAL / "feature-selection.json")["feature_ids"]
    sae = TopKSAE.load(fitted / f"sae_{addresses.index(12)}.npz")
    by_pass, coeff = [], []
    for visit in (12,24,36):
        z = sae.encode(states[:,addresses.index(visit),:])[:,selection]
        by_pass.extend(np.stack([z[stages==s].mean(axis=0) for s in range(4)]))
        for r, vector in zip(rows, z):
            for k, value in zip(selection, vector):
                coeff.append(dict(case_id=r["case_id"], visit=visit, feature=k, activation=value))
    write_table("anchored-features.csv", coeff)
    fig, ax = plt.subplots(figsize=(6.2, 6.3), constrained_layout=True)
    plot = render(ax, np.asarray(by_pass), [str(i) for i in selection],
                  [f"Visit {v}  ·  E{s}" for v in (12,24,36) for s in range(4)], cmap="viridis", low=0)
    ax.set_xlabel("Frozen visit-12 SAE feature")
    fig.colorbar(plot, ax=ax, label="Mean activation coefficient")
    ax.set_title("Parity-selected features across passes\nSame encoder applied to six held-out worlds", loc="left")
    fig.savefig(FIG / "anchored-features.png", dpi=170)
    plt.close(fig)
    transfer = []
    parity = groups["P(A XOR C)"][0]
    for first in (12,17):
        with np.load(fitted / f"probe_{addresses.index(first)}_raw.npz") as probe:
            for dest in (first,first+12,first+24):
                p = analyze.predict(states[:,addresses.index(dest),:], probe)[:,parity]
                transfer.append(dict(fit_visit=first, read_visit=dest, roots=result["n_roots"],
                    rmse=float(np.sqrt(np.mean((p-targets[:,parity])**2))),
                    training_mean_rmse=float(np.sqrt(np.mean((average[parity]-targets[:,parity])**2)))))
    write_table("parity-transfer.csv", transfer)


def components(factor, native_shard):
    from safetensors import safe_open
    expected = "c7f1049f5964ce3c7e03127e5dafd6ffb81e2201d6d9c74defc989b9cd7747d3"
    assert hashlib.sha256(factor.read_bytes()).hexdigest() == expected
    stem = "model.layers.17.self_attn.q_proj.linear."
    with safe_open(str(factor), framework="pt", device="cpu") as f:
        v = f.get_tensor(stem+"V").float().numpy()
        u = f.get_tensor(stem+"U").float().numpy()
    observed = LOCAL / "query-inputs.npz"
    if not observed.exists():
        observed = LOCAL / "capture-evaluation.npz"
    with np.load(observed) as data:
        ids = data["ids"].astype(str)
        roots = ["/".join(s.split("/")[:-3]) for s in ids]
        keep = np.isin(roots, sorted(set(roots))[:2])
        ids = ids[keep]
        query = data["query_input"][keep].astype(np.float32)
        qout = data["query_output"][keep].astype(np.float32) if "query_output" in data else None
        visits = data["query_visits" if "query_visits" in data else "visits"].tolist()
    assert query.shape == (8, 3, 2304) and visits == [17,29,41]
    coefficient = query @ v
    signed = coefficient * np.linalg.norm(u, axis=1)
    total = coefficient @ u
    stages = np.array([int(case.split("/")[-3][1:]) for case in ids])
    rows = []
    for i, case in enumerate(ids):
        for j, visit in enumerate(visits):
            for k in range(8):
                rows.append(dict(case_id=case,visit=visit,component=k,coefficient=coefficient[i,j,k],signed_write_l2=signed[i,j,k]))
    write_table("bpd-component-writes.csv", rows)
    arrays = dict(case_ids=ids, visits=visits, component_coefficients=coefficient,
                  component_directions=u, signed_component_l2=signed, total_rank8_write=total)
    if qout is not None:
        arrays["native_query_projection"] = qout
    elif native_shard:
        with safe_open(str(native_shard),framework="pt",device="cpu") as f:
            weight = f.get_tensor("model.llm.layers.17.attn.wq_du.weight").float().numpy()
        assert weight.shape == (3072,2304)
        qout = query @ weight.T
        arrays["reconstructed_dense_q_fp32"] = qout
    if qout is not None:
        tiny = np.finfo(np.float32).tiny
        ratio = np.linalg.norm(total,axis=2)/np.maximum(np.linalg.norm(qout,axis=2),tiny)
        cosines = (total*qout).sum(axis=2)/np.maximum(np.linalg.norm(total,axis=2)*np.linalg.norm(qout,axis=2),tiny)
        relative = np.linalg.norm(total-qout,axis=2)/np.maximum(np.linalg.norm(qout,axis=2),tiny)
        arrays.update(rank8_to_dense_norm_ratio=ratio,rank8_to_dense_cosine=cosines,rank8_relative_residual=relative)
        write_table("bpd-query-reference.csv",[
            dict(case_id=case,visit=visit,norm_ratio=ratio[i,j],cosine=cosines[i,j],relative_residual=relative[i,j])
            for i,case in enumerate(ids) for j,visit in enumerate(visits)
        ])
    np.savez_compressed(FIG / "bpd-component-writes.npz", **arrays)
    fig, axes = plt.subplots(1,4, figsize=(10.5,4.8), constrained_layout=True)
    means = [np.mean(np.abs(signed[stages==s]),axis=0).T for s in range(4)]
    for s, ax in enumerate(axes):
        plot = render(ax, means[s], visits, range(8), cmap="magma", low=0, high=np.max(means))
        ax.set_title(f"Evidence E{s}")
        ax.set_xlabel("Actual visit")
    axes[0].set_ylabel("Archived BPD component")
    fig.colorbar(plot, ax=axes, label="Mean component write norm")
    fig.suptitle("Layer 17 query component writes on measured Inkling inputs\nTwo held-out worlds · offline rank-8 decomposition", fontsize=14)
    fig.savefig(FIG / "bpd-component-writes.png", dpi=170)
    plt.close(fig)


def causal():
    receipt = read(OUT/"contest/swl-dose-repair.json")
    raw = OUT/"contest/swl-dose-repair.npz"
    assert hashlib.sha256(raw.read_bytes()).hexdigest()==receipt["raw_sha256"]
    panels=receipt["panels"]
    assert all(p["comparison_eligible"] for p in panels)
    fig, axes = plt.subplots(1,len(panels),figsize=(9,4.5),constrained_layout=True,sharey=True)
    records=[]
    for p,ax in zip(panels,axes,strict=True):
        for name,arm in p["arms"].items():
            for visit in (12,24,36):
                records.append(dict(root=p["root"],arm=name,visit=visit,delivered_l2=arm["delivered_l2"],
                    downstream_l2=arm["downstream_l2"][str(visit)],final_tv=arm["final_tv"]))
            if name=="clean":
                continue
            visits=(12,24,36)
            ax.plot(visits,[arm["downstream_l2"][str(v)] for v in visits],marker="o",
                    label=name.replace("_"," ").capitalize(),linewidth=2)
        ax.set_xticks([12,24,36])
        ax.set_xlabel("Actual visit of physical layer 12")
        ax.set_title("World "+p["root"].split("/")[-1],loc="left")
        ax.spines[["top","right"]].set_visible(False)
    axes[0].set_ylabel("L2 displacement from clean residual")
    axes[-1].legend(frameon=False,fontsize=9)
    fig.suptitle("Propagation after a unit-dose edit at visit 12\nNDIF native BF16 · equal prewrite states · paired donor and random orientations")
    fig.savefig(FIG/"native-propagation.png",dpi=170)
    plt.close(fig)
    write_table("native-propagation.csv",records)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("semantic","ndif","components","causal"))
    p.add_argument("--factor", type=Path)
    p.add_argument("--native-shard", type=Path)
    args = p.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)
    if args.mode in ("ndif","semantic"):
        semantic(remote=args.mode=="ndif")
    elif args.mode=="causal":
        causal()
    else:
        components(args.factor,args.native_shard)
