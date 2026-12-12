"""Six-fold root-held-out activation-only routing on frozen same-forward readouts."""
import json
from pathlib import Path

import numpy as np

from hybrid_score import evaluate, input_controls
from swl_visit_choices import DEST, VISITS


def main():
    _, questions, controls = input_controls()
    ids = list(questions)
    assert len({q["root_id"] for q in questions.values()}) == len(ids) == 72
    records = {}
    for arm in ("reference", "hybrid"):
        path = DEST / "readouts" / (arm + ".jsonl")
        records[arm] = [json.loads(line) for line in path.read_bytes().splitlines()]
        assert [r["id"] for r in records[arm]] == ids
    with np.load(DEST.parents[1] / "work/bpd-hybrid/captures.npz") as bank:
        assert bank["ids"].tolist() == ids and tuple(bank["blend_visits"]) == VISITS
        x = bank["states"].astype(np.float64)
    assert x.shape == (72,3,2304) and np.isfinite(x).all()

    def route(masks):
        rows = []
        for i, mask in enumerate(masks):
            selected = {v for j,v in enumerate(VISITS) if mask & (1 << j)}
            base = records["reference"][i]["readouts"]
            alt = records["hybrid"][i]["readouts"]
            assert [r["layer"] for r in base] == [r["layer"] for r in alt]
            rows.append({"id":ids[i],"readouts":[b if a["layer"] in selected else a
                                                 for a,b in zip(base,alt,strict=True)]})
        return rows

    def grade(rows):
        outcomes = evaluate(rows,questions)
        assert set(outcomes) <= {"pass","fail"}
        return np.array([int(s=="pass") for s in outcomes])

    table = np.stack([grade(route([m]*72)) for m in range(8)],axis=1)
    folds = json.loads((DEST/"visit-choices.json").read_bytes())["folds"]
    mask = np.full(72,-1)
    margins = np.zeros((72,3))
    fold_rows = []
    for fold in folds:
        test = np.array([ids.index(v) for v in fold["held_ids"]])
        train = np.setdiff1d(np.arange(72),test)
        assert len(test)==12 and len(train)==60 and (mask[test]==-1).all()
        mask[test] = 0
        for j in range(3):
            bit = 1<<j
            off = np.array([m for m in range(8) if not m & bit])
            y = (table[train][:,off+bit]-table[train][:,off]).mean(axis=1)
            mean = x[train,j].mean(axis=0)
            features = x[train,j]-mean
            gram = features @ features.T
            penalty = np.trace(gram)/len(train)
            weights = features.T @ np.linalg.solve(gram+penalty*np.eye(len(train)),y-y.mean())
            margin = (x[test,j]-mean) @ weights + y.mean()
            margins[test,j] = margin
            mask[test] += (margin>0).astype(int)*bit
        fold_rows.append({"held_ids":fold["held_ids"],"passed":int(table[test,mask[test]].sum())})
    assert (mask>=0).all()
    rows = route(mask)
    scored = grade(rows)
    assert np.array_equal(scored,table[np.arange(72),mask])
    historical = np.array([s=="pass" for s in controls["historical_coda"]["outcomes"]])
    base, hybrid = table[:,0], table[:,7]
    def names(t):
        return [rid for rid,keep in zip(ids,t,strict=True) if keep]
    out = DEST/"activation-gate"
    out.mkdir(exist_ok=True)
    report = dict(method="One centered linear ridge per visit predicts its mean incremental training pass credit across the four settings of the other two visits. Penalty equals mean training Gram diagonal. Positive selects hybrid; zero selects coda. Fixed design, no hyperparameter search.",
        visits=VISITS,folds=fold_rows,matched_coda=int(base.sum()),hybrid=int(hybrid.sum()),gate=int(scored.sum()),
        oracle_ceiling=int(table.max(axis=1).sum()),wins=names(scored>base),losses=names(scored<base),
        hybrid_wins_retained=names((hybrid>base)&(scored==1)),historical_only_vs_matched=names(historical & (base==0)),
        historical_only_recovered=names(historical & (base==0) & (scored==1)),
        historical_only_reachable=names(historical & (base==0) & (table.max(axis=1)==1)),
        hybrid_choices_by_visit=[int(((mask>>j)&1).sum()) for j in range(3)])
    (out/"result.json").write_text(json.dumps(report,indent=2)+"\n")
    with (out/"paired.jsonl").open("w",encoding="utf8") as f:
        for i,rid in enumerate(ids):
            f.write(json.dumps(dict(id=rid,gate=int(scored[i]),reference=int(base[i]),hybrid=int(hybrid[i]),
                historical=int(historical[i]),margin=margins[i].tolist(),mask=int(mask[i]),eight_masks=table[i].tolist()))+"\n")
    print(json.dumps({k:v for k,v in report.items() if k not in ("method","folds")}))


if __name__=="__main__":
    main()
