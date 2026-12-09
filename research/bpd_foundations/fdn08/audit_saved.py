"""FDN-08 read-only saved-logit audit. NumPy only; no model fit or inference."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import numpy as np

WORDS = [(i,) for i in range(4)] + list(itertools.product(range(4), repeat=2))
TABLE = np.array([[0, 1], [1, 0], [0, 0], [1, 1]])
REV = [i for i,w in enumerate(WORDS) if max(w)<2]
RESET = [i for i in range(20) if i not in REV]

def need(ok, message):
    if not ok:
        raise ValueError(message)

def apply(s, word):
    for op in word:
        s = TABLE[op,s]
    return s

GROUPS = {}
for j,w in enumerate(WORDS):
    GROUPS.setdefault(tuple(apply(np.arange(2),w)), []).append(j)

def roster(k):
    return np.array([int(apply(s,w)) for s in range(2)
                     for w in itertools.product(range(4),repeat=k)])

def labels(s,tokens):
    return np.stack([tokens[apply(s,w)] for w in WORDS],axis=1)

def first_break(hit):
    return [int(x) for x in np.bincount(
        np.where(hit.all(1),20,(~hit).argmax(1)),minlength=21)]

def score(logits, target, donor, clean, tokens):
    need(logits.shape == (*target.shape,11) and np.isfinite(logits).all(),"logits")
    pred = logits.argmax(-1)
    hit = pred==target
    fidelity = pred==donor
    isbit = np.isin(pred,tokens[:2])
    competent = (donor==target).all(1)
    clean_hit = clean==target
    count = lambda x: int(x.sum())
    cols = lambda x: x.sum(0).tolist()
    disagree = {str(k):count((pred[:,v]!=pred[:,v[:1]]).any(1))
                for k,v in GROUPS.items()}
    unequal_pairs = {str(k):sum(count(pred[:,a]!=pred[:,b])
                                for a,b in itertools.combinations(v,2))
                     for k,v in GROUPS.items()}
    return dict(full=count(hit.all(1)), rev_all=count(hit[:,REV].all(1)),
                both=count(hit[:,:2].all(1)), ix=count(hit[:,:2]),
                reset=count(hit[:,RESET]), reset_all=count(hit[:,RESET].all(1)),
                per_word=cols(hit), wrong_bit=cols(isbit&~hit),
                nonbit=cols(~isbit), equivalent_group_disagreement=disagree,
                equivalent_word_pair_disagreement=unequal_pairs,
                fidelity_full=count(fidelity.all(1)), fidelity_per_word=cols(fidelity),
                competent_pairs=count(competent),
                competent_full=count(hit.all(1)&competent),
                reset_corrupted=count((clean_hit&~hit)[:,RESET]),
                reset_recovered=count((~clean_hit&hit)[:,RESET]),
                first_algebra_break=first_break(hit),
                first_fidelity_break=first_break(fidelity))

def read_json(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def audit(base, pinned, run):
    """Check original/replay bytes, pinned receipts, oracle, donor IDs and scores."""
    full, donor_key, start, expected = (
        ("donor_full","opposite_donor",1261101,1038) if run=="fdn06"
        else ("full_donor","donor",1261201,1055))
    manifest = read_json(pinned/"raw-manifest.json")
    index = {x["path"]:x for x in manifest["files"]}
    need(len(index)==len(manifest["files"]),"duplicate manifest path")
    def verify(rel):
        p = base/rel
        entry = index[rel]
        need(p.is_file() and p.stat().st_size==entry["bytes"] and
             sha(p)==entry["sha256"],f"manifest mismatch: {rel}")
        return p
    main = read_json(verify(f"{run}/receipt.json"))
    replay = read_json(verify(f"{run}-replay/receipt.json"))
    need(main==read_json(pinned/"receipt.json"),"main differs from pinned receipt")
    need(replay==read_json(pinned/"replay-receipt.json"),"replay differs from pinned receipt")
    for key in ("roots","raw_sha256","source_sha256","scope"):
        need(main[key]==replay[key],f"recorded replay mismatch: {key}")
    need(main["scope"]=="fresh development only","unexpected scope")
    need([r["seed"] for r in main["roots"]]==list(range(start,start+12)),"root roster")
    need(len(main["raw_sha256"])==12,"raw roster")
    train = np.concatenate([roster(k) for k in range(3)])
    rows = []
    for r in main["roots"]:
        fn = f"raw-{r['seed']}.npz"
        p = verify(f"{run}/{fn}")
        q = verify(f"{run}-replay/{fn}")
        need(sha(p)==sha(q)==main["raw_sha256"][fn],"raw replay mismatch")
        with np.load(p,allow_pickle=False) as z:
            s,t = z["state"],z["tokens"]
            need(np.array_equal(s,roster(3)) and t.shape==(6,) and
                 t.tolist()==r["tokens"] and len(set(t.tolist()))==6,"root labels")
            target = labels(1-s,t)
            need(np.array_equal(z["gold"],labels(s,t)) and
                 np.array_equal(z["counterfactual"],target),"oracle labels")
            idx = z[donor_key]
            need(idx.shape==(128,) and np.issubdtype(idx.dtype,np.integer)
                 and ((idx>=0)&(idx<len(train))).all(),"donor indices")
            need((train[idx]==1-s).all(),"opposite donor")
            if "train_state" in z:
                need(np.array_equal(z["train_state"],train),"train roster")
            donor = z[full+"_logits"].argmax(-1)
            clean = z["clean_logits"].argmax(-1)
            # Same donor, same continuation; archived outputs are a proxy only.
            for j in np.unique(idx):
                a = donor[idx==j]
                need((a==a[:1]).all(),"inconsistent archived outputs for repeated donor")
            arms = {}
            for name,record in r["arms"].items():
                a = score(z[name+"_logits"],target,donor,clean,t)
                for key in ("full","rev_all","both","ix","reset","reset_all",
                            "per_word","reset_corrupted","reset_recovered"):
                    if key in record:
                        need(a[key]==record[key],f"{r['seed']} {name} {key}")
                arms[name] = a
            rows.append(dict(seed=r["seed"],selected_donor_counts=np.bincount(
                idx,minlength=len(train)).tolist(),arms=arms))
    need(sum(r["arms"][full]["full"] for r in rows)==expected,"full swap historical count")
    return dict(run=run,roots=rows,words=WORDS,
                donor_reference="archived full swap proxy; independent native donor replay pending",
                full_algebra_total=expected,raw_and_receipt_manifest_verified=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",choices=("fdn06","fdn07"),required=True)
    p.add_argument("--local-root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    pinned=Path(__file__).resolve().parents[1]/a.run/"results"
    report=audit(a.local_root,pinned,a.run)
    with a.out.open("x",encoding="utf-8") as f:
        json.dump(report,f,indent=2)
        f.write("\n")
    print(a.run,"verified raw audit; native replay still required")

if __name__=="__main__":
    main()
