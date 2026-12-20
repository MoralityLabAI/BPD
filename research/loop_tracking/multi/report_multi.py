"""Join held-out predictions to measured routes and report both budgets."""
import math
import numpy as np

from analysis_blind import instrument
from statistics_transfer import delivery
from design import FIRST, rates, routes
from ledger import HERE, FITS, ROOTS, PAIRS, read, emit, pins, sha256_file
from worlds import FAMILIES


def summarize(x, rows, k):
    values = x.mean(axis=1)
    ba = values[:, 0]
    assert len(ba) == FITS
    indices = np.arange(ROOTS) if k == 1 else FIRST
    def breakdown(label, keys):
        return {key: float(x[:, [rows[i][label]==key for i in indices], 0].mean()) for key in keys}
    return dict(mean=float(ba.mean()), tpr=float(values[:, 1].mean()), fpr=float(values[:, 2].mean()),
                quantiles=np.quantile(ba, [0, .25, .5, .75, 1]).tolist(),
                above_target=int(sum(ba > .6)), below_chance=int(sum(ba < .5)),
                family=breakdown("family", FAMILIES), cue=breakdown("cue", "AB"),
                per_fit=values.tolist())


def decision(x, k):
    span = 1-2**(-k)
    hw = span*math.sqrt(math.log(80)/(2*FITS))
    lo, hi = max((1-span)/2, x-hw), min((1+span)/2, x+hw)
    outcome = "passes" if lo>.6 else "below target" if hi<.6 else "inconclusive"
    return dict(mean=x, low=lo, high=hi, status=outcome, threshold=.6)


def output_stats(rows):
    tv = np.array([r["tv"] for r in rows])
    flips = np.array([r["flips"] for r in rows])
    changes = np.array([r["max_logit"] for r in rows])
    assert tv.shape == flips.shape == changes.shape == (len(rows), 8)
    assert np.all((tv >= 0) & (tv <= 1)) and np.all(changes >= 0)
    return dict(n=tv.size, mean_tv=float(tv.mean()), median_tv=float(np.median(tv)),
                max_tv=float(tv.max()), argmax_changes=int(flips.sum()),
                nonidentical=int(np.count_nonzero(changes)), largest_logit=float(changes.max()))


def report():
    scores, tx, rx, fits, behavior = [read(k) for k in ("scores", "tx", "rx", "fits", "behavior")]
    path = HERE/"margins.npz"
    assert sha256_file(path) == scores["margins"]
    budgets = {}
    with np.load(path, allow_pickle=False) as z:
        for k, r in enumerate(routes(tx["adapters"][1:]), 1):
            h = z[f"h{k}"]
            assert np.isfinite(h).all() and h.shape == (*r.shape, 2**k)
            x = rates(h, r)
            new = summarize(x[::2], tx["rows"], k)
            refit = summarize(x[1::2], tx["rows"], k)
            delta = (x[1::2, :, 0]-x[::2, :, 0]).mean(axis=1)
            budgets[str(k)] = dict(primary=decision(new["mean"], k), unseen=new, familiar=refit,
                                   gap=float(delta.mean()), familiar_higher=int(sum(delta>0)),
                                   ties=int(np.count_nonzero(h==0)))
    heads = {key: output_stats(behavior[key]) for key in ("pairs", "base", "duplicates")}
    audit = behavior["audit"]
    heads.update(weight_error=max(d["weight_error"] for d in audit),
                 write_error=max(d["write_error"] for d in audit),
                 mean_norm=float(np.mean([d["actual_norm"] for d in audit])))
    return dict(source=pins("report_multi.py", "../blind/analysis_blind.py", "../metrics.py",
                            "../transfer/statistics_transfer.py"),
                scores=scores["receipt_sha256"], behavior=behavior["receipt_sha256"], heads=heads,
                budgets=budgets, receiver=instrument(tx["rows"], rx["rows"]),
                delivery=dict(unseen=delivery(tx["adapters"][1::2]), familiar=delivery(tx["adapters"][2::2])),
                train=dict(unseen=sum(f["new"]["correct"] for f in fits["fits"]),
                           familiar=sum(f["familiar"]["correct"] for f in fits["fits"]), trials=2*PAIRS*FITS))


if __name__ == "__main__":
    result = report()
    emit("result", **result)
    for key, b in result["budgets"].items():
        print(key, b["primary"], b["familiar"]["mean"])
    print(result["heads"])
