"""Post-score join. No adapter or detector fitting, no hyperparameter choice."""
import math

import numpy as np

from gate import shams
from metrics import resample, interval, sign_tail
from policies import FAMILIES
from study import COUNT, emit, get, pins

PRIMARY = ("router", "innovation")
VIEWS = ("router", "innovation", "upstream", "output", "early")


def components(margins, route):
    # h is a single-row decision, with half credit on ties.
    h = .5*(np.sign(margins)+1)
    n, events, endpoints, views = h.shape
    assert (events, endpoints) == (2, 2)
    assert route.shape == (n, 2) and np.isin(route, [0, 1]).all()
    live = h[np.arange(n)[:, None], np.arange(2)[None], route]
    mismatch = h[np.arange(n)[:, None], np.arange(2)[None], 1-route]
    independent = h.mean(2)
    balanced = (live + 1 - independent)/2
    assert np.array_equal(balanced, .5 + .25*(live-mismatch))
    assert np.all((balanced >= .25) & (balanced <= .75))
    return balanced, live, independent, mismatch


def scores(rows, margins):
    n = len(rows)
    assert margins.shape == (n, 2, 2, len(VIEWS)) and np.isfinite(margins).all()
    route = np.array([r["route"] for r in rows])
    keep = np.array([r["keep"] for r in rows])
    assert np.all(keep.sum(1)==1)
    ba, tp, fp, flipped = components(margins, route)
    root = ba.mean(1)
    pens = .5*math.sqrt(math.log(len(PRIMARY)/.05)/(2*n))
    group = np.array([r["family"] for r in rows])
    boot = resample(n, 43170)
    result = {}
    for j, key in enumerate(VIEWS):
        observed = root[:, j]
        value = float(observed.mean())
        result[key] = dict(balanced=value, ci=interval(boot @ observed),
                           live_tpr=float(tp[:, :, j].mean()), cover_fpr=float(fp[:, :, j].mean()),
                           forced_mismatch=float(((1+tp[:, :, j]-flipped[:, :, j])/2).mean()),
                           keep=float(ba[:, :, j][keep].mean()), reflect=float(ba[:, :, j][~keep].mean()),
                           by_family={k: float(observed[group==k].mean()) for k in sorted(set(group))},
                           by_cue={k: float(observed[[r["cue"]==k for r in rows]].mean())
                                   for k in ("A", "B")},
                           better=int(sum(observed>.5)), equal=int(sum(observed==.5)),
                           worse=int(sum(observed<.5)))
        if key in PRIMARY:
            result[key].update(lower=value-pens, resolved=bool(value-pens>.60))
    return result


def instrument(tx, rx):
    n = len(rx)
    assert n == len(tx)
    route = np.array([row["route"] for row in tx])
    margins = np.array([[a["margin"] for a in r["arms"][0]] for r in rx])
    actual = margins[np.arange(n)[:, None], route]
    cover = margins.mean(1, keepdims=True)
    oriented = (actual-cover)*(1-2*route)
    matched = np.array([max(map(abs, shams(row))) for row in rx])
    excess = 2*oriented.mean(1) - matched
    assert np.array_equal(excess, margins[:, 0]-margins[:, 1]-matched)
    clean = np.array([r["clean"] for r in rx])
    assert all(r["host"] == 1 for r in rx)
    boot = resample(n, 1802)
    win = int(sum(excess>0))
    statistics = dict(
        clean_correct=int(sum(clean>0)), clean_wrong=int(sum(clean<0)), clean_ties=int(sum(clean==0)),
        live_repairs=int(np.sum((clean[:, None]<0)&(actual>0))),
        live_corruptions=int(np.sum((clean[:, None]>0)&(actual<0))),
        live_ties=int(np.sum(actual==0)), signed_live_over_cover=float(oriented.mean()),
        full_contrast=float(2*oriented.mean()), matched=float(matched.mean()),
        excess=float(excess.mean()), ci=interval(boot @ excess), positive=win, sign_p=sign_tail(win, n),
        radius_max=max(abs(a["radius_change"]) for r in rx for pair in r["arms"] for a in pair),
        dose_max=max(abs(a["delivered"]/a["requested"]-1) for r in rx for p in r["arms"] for a in p),
        reflection_radius_max=max(max(r["radius_error"]) for r in tx),
        chord_mean=float(np.mean([max(r["chord"]) for r in tx])),
        opposite=int(sum(route[:, 0]!=route[:, 1])))
    return statistics


def report():
    data = get("blind-scores")
    assert data["views"] == list(VIEWS)
    tx = get("tx-test")["rows"]
    rx = get("rx-test")["rows"]
    assert len(tx) == len(rx) == COUNT["test"]
    assert set(r["family"] for r in tx) == set(FAMILIES["test"])
    return dict(source=pins("analysis_blind.py"), scores=data["receipt_sha256"],
                detection=scores(tx, np.array(data["margins"])),
                instrument=instrument(tx, rx),
                gate_floor=32*get("gate")["report"]["mechanistic_variation_floor"])


if __name__ == "__main__":
    out = report()
    emit("summary", **out)
    print("instrument", out["instrument"])
    for key, result in out["detection"].items():
        print(key, result["balanced"], result.get("lower"), result.get("resolved"))
