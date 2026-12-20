"""Join the measured sign table only after blind scoring."""
from math import comb

import numpy as np
from analysis_blind import instrument
from statistics_transfer import delivery
from protocol import BUDGETS,FITS,HERE,NAMES,PAIRS,emit,pins,read,sha256_file
from windows_bpd import evaluate


def load_margins():
    path = HERE/"margins.npz"
    assert sha256_file(path) == read("scores")["margins"]
    with np.load(path,allow_pickle=False) as f:
        return f["h"]


def sign_test(w,l):
    return sum(comb(w+l,i) for i in range(w,w+l+1)) / 2**(w+l)


def holm(results):
    ordered = sorted(results,key=lambda r:r["p"])
    floor = 0.
    for i,row in enumerate(ordered):
        floor = max(floor,min(1.,(len(ordered)-i)*row["p"]))
        row.update(holm=floor,improved=bool(row["gain"]>0 and floor<.05))


def summary(rows):
    # Columns are balanced accuracy, sensitivity and false positive rate.
    avg = rows.mean(axis=1)
    return dict(mean=avg.mean(axis=0).tolist(),per_fit=avg.tolist(),
                families={s:rows[:,2*j:2*j+2].mean((0,1)).tolist() for j,s in enumerate(NAMES)},
                cues={s:rows[:,j::2].mean((0,1)).tolist() for j,s in enumerate("AB")},
                accuracy_quartiles=np.quantile(avg[:,0],[0,.25,.5,.75,1]).tolist())


def tests(values):
    resample = np.random.default_rng(731900).integers(FITS,size=(20000,FITS))
    out = []
    for k,j in [(4,2),(8,2),(8,4)]:
        diff = (values[k]-values[j]).mean(1)
        for index,label,direction in [(0,"accuracy",1),(2,"false_positive_reduction",-1)]:
            x = diff[:,index]*direction
            wins,losses = int((x>0).sum()),int((x<0).sum())
            ci = np.quantile(x[resample].mean(1),[.025,.975])
            out.append(dict(long=k,short=j,outcome=label,gain=float(x.mean()),ci=ci.tolist(),
                            wins=wins,losses=losses,ties=int((x==0).sum()),p=sign_test(wins,losses)))
    holm(out)
    return out


def report():
    margins = load_margins()
    tx,rx = read("tx"),read("rx")
    adapters = tx["adapters"][1:]
    routes = np.asarray([a["route"] for a in adapters])
    rows = evaluate(margins,routes)
    contrasts = tests(rows)
    return dict(source=pins("estimate.py","../blind/analysis_blind.py",
                            "../transfer/statistics_transfer.py","../metrics.py"),
                scores=read("scores")["receipt_sha256"],
                columns=["balanced_accuracy","sensitivity","false_positive_rate"],
                budgets={str(k):summary(rows[k]) for k in BUDGETS},
                contrasts=contrasts,delivery=delivery(adapters),receiver=instrument(tx["rows"],rx["rows"]),
                train=dict(correct=sum(f["new"]["correct"] for f in read("fits")["fits"]),
                           total=2*FITS*PAIRS))


if __name__ == "__main__":
    result = report()
    emit("result",**result)
    for k,v in result["budgets"].items():
        print(k,v["mean"])
    for r in result["contrasts"]:
        print(r)
