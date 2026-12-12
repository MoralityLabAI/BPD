"""Evaluate eight globally fixed same-visit coda/hybrid schedules."""
from collections import defaultdict
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

from hybrid_score import evaluate, input_controls


DEST = Path(__file__).resolve().parents[1]/"outputs/swl-hybrid"
VISITS = (17,29,41)


def main():
    _,questions,_=input_controls()
    ids=list(questions)
    arms={}
    for arm in ("reference","hybrid"):
        rows=[json.loads(line) for line in (DEST/"readouts"/(arm+".jsonl")).read_bytes().splitlines()]
        assert [r["id"] for r in rows]==ids
        arms[arm]=rows
    policies=[choice for n in range(4) for choice in combinations(VISITS,n)]
    scores={}
    for choice in policies:
        mixed=[]
        for ref,hybrid in zip(arms["reference"],arms["hybrid"],strict=True):
            assert len(ref["readouts"])==len(hybrid["readouts"])==10
            selected=[]
            for a,b in zip(ref["readouts"],hybrid["readouts"],strict=True):
                assert a["layer"]==b["layer"]
                selected.append(b if a["layer"] in choice else a)
            mixed.append({"id":ref["id"],"readouts":selected})
        outcomes=evaluate(mixed,questions)
        assert set(outcomes)<={"pass","fail"}
        scores[choice]=[o=="pass" for o in outcomes]
    groups=defaultdict(list)
    for i,root in enumerate(ids):
        groups[questions[root]["family"]].append(i)
    folds=[[] for _ in range(6)]
    for group in groups.values():
        assert len(group)==12
        for rank,i in enumerate(sorted(group,key=lambda j:sha256(ids[j].encode()).digest())):
            folds[rank%6].append(i)
    def select(indices):
        return min(policies,key=lambda p:(-sum(scores[p][i] for i in indices),len(p),p))
    def summary(bits):
        base=scores[()]
        return dict(passed=sum(bits),wins=[rid for rid,v,b in zip(ids,bits,base) if v and not b],
                    losses=[rid for rid,v,b in zip(ids,bits,base) if b and not v])
    all_indices=set(range(len(ids)))
    best=select(all_indices)
    by_fold=[]
    checked=[None]*72
    for held in folds:
        trained=all_indices-set(held)
        chosen=select(trained)
        for i in held:
            checked[i]=scores[chosen][i]
        by_fold.append(dict(held_ids=[ids[i] for i in held],visits=chosen,train_passed=sum(scores[chosen][i] for i in trained)))
    assert None not in checked
    result=dict(method="Fixed hybrid source on selected visits, coda elsewhere. Six family-balanced folds, two roots per family per test fold. Select using the other 60 roots. Ties favor fewer changed visits then ascending tuple.",
                reference=summary(scores[()]),all_hybrid=summary(scores[VISITS]),
                all_policies=[dict(visits=p,**summary(scores[p])) for p in policies],
                hindsight=dict(visits=best,**summary(scores[best])),out_of_fold=summary(checked),folds=by_fold,
                scope="Exploratory development only, all roots were previously exposed. No fresh public score.")
    dest=DEST/"visit-choices.json"
    dest.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:result[k] for k in ("reference","all_hybrid","hindsight","out_of_fold")}))


if __name__=="__main__":
    main()
