"""Join scored observations to private simulator labels only after inference."""
import math
import numpy as np

from analysis_blind import components, instrument, VIEWS
from binding import FITS, ROOTS, PAIRS, HERE, emit, read, pins, sha256_file
from cases import FAMILIES
from metrics import interval, resample


def classify(values):
    n = len(values)
    center = float(np.mean(values))
    radius = math.sqrt(math.log(40)/(8*n))
    low, high = max(.25, center-radius), min(.75, center+radius)
    status = "passes" if low>.6 else "below target" if high<.6 else "inconclusive"
    return dict(mean=center, low=low, high=high, threshold=.60, status=status)


def by_fit(margins, row, panel):
    routes = np.array(row["route"])
    keep = np.array([r["keep"] for r in panel])
    ba, tp, fp, _ = components(margins, routes)
    scores = ba.mean(1)
    if row["opposite"] == ROOTS:
        assert np.all(scores[:, VIEWS.index("upstream")]==.5)
    assert np.all(scores[:, VIEWS.index("early")]==.5)
    i = VIEWS.index("innovation")
    return dict(index=row["index"], meters=dict(zip(VIEWS, scores.mean(0).tolist(), strict=True)),
                tpr=float(tp[:, :, i].mean()), fpr=float(fp[:, :, i].mean()),
                preserve=float(ba[:, :, i][keep].mean()), reflect=float(ba[:, :, i][~keep].mean()),
                by_family={key: float(scores[[r["family"]==key for r in panel], i].mean())
                           for key in FAMILIES},
                by_cue={cue: float(scores[[r["cue"]==cue for r in panel], i].mean())
                        for cue in ("A", "B")})


def describe(rows):
    metrics = {name: np.array([r["meters"][name] for r in rows]) for name in VIEWS}
    x = metrics["innovation"]
    return dict(n=len(x), means={k: float(v.mean()) for k, v in metrics.items()},
                sd=float(x.std(ddof=1)), quantiles=np.quantile(x, [0, .1, .25, .5, .75, .9, 1]).tolist(),
                above_chance=int(sum(x>.5)), chance=int(sum(x==.5)), below_chance=int(sum(x<.5)),
                above_target=int(sum(x>.6)), below_40=int(sum(x<.4)),
                **{k:float(np.mean([r[k] for r in rows])) for k in ("tpr", "fpr", "preserve", "reflect")},
                **{k:{s:float(np.mean([r[k][s] for r in rows])) for s in rows[0][k]}
                   for k in ("by_family","by_cue")})


def delivery(adapters):
    return dict(cue_correct=sum(r["cue_correct"] for r in adapters), trials=len(adapters)*ROOTS,
                opposite=sum(r["opposite"] for r in adapters), zero=sum(r["zero"] for r in adapters),
                largest_radius=max(r["max_radius"] for r in adapters),
                mean_chord=float(np.mean([r["mean_displacement"] for r in adapters])))


def report():
    data, tx, rx = read("scores"), read("tx"), read("rx")
    path = HERE / "decisions.npz"
    assert sha256_file(path) == data["decisions"]
    with np.load(path, allow_pickle=False) as archive:
        m = archive["margins"]
    assert np.isfinite(m).all() and m.shape == (2*FITS+1, ROOTS, 2, 2, len(VIEWS))
    rows = [by_fit(a, s, tx["rows"]) for a, s in zip(m, tx["adapters"], strict=True)]
    new, control = rows[1::2], rows[2::2]
    x, y = [np.array([r["meters"]["innovation"] for r in cohort]) for cohort in (new, control)]
    delta = y-x
    weights = resample(FITS, 601109)
    sets = read("fits")["fits"]
    response = instrument(tx["rows"], rx["rows"])
    return dict(source=pins("statistics_transfer.py","../blind/analysis_blind.py","../metrics.py"),
                scores=data["receipt_sha256"], primary=classify(x), unseen=describe(new),
                familiar=describe(control), reference=rows[0], rows=rows,
                gap=dict(mean=float(delta.mean()), paired_ci=interval(weights@delta),
                         familiar_higher=int(sum(delta>0))),
                delivery={"unseen": delivery(tx["adapters"][1::2]),
                          "familiar": delivery(tx["adapters"][2::2])},
                train=dict(unseen=sum(f["new"]["correct"] for f in sets),
                           familiar=sum(f["familiar"]["correct"] for f in sets),
                           trials=2*PAIRS*FITS),
                receiver=response)


if __name__ == "__main__":
    result = report()
    emit("result", **result)
    for k in ["primary", "unseen", "familiar", "reference", "gap", "delivery", "train", "receiver"]:
        print(k, result[k])
