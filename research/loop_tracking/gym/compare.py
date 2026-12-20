"""Development-only comparison of the pair monitor and the all-ones control."""
import argparse
import json
from pathlib import Path

import numpy as np

from bpd_gym import (HERE,MODEL,PARAMS,archive,canonical_hash,digest,labels,
                     require,rescore,summarize)


def compare():
    original,info = archive()
    baseline = rescore(HERE/"alignment.py",MODEL/"detector.npz")
    r,_ = labels(info)
    rates = {}
    for name,h in (("replay",original),("alignment",baseline)):
        expected = json.loads((HERE/(name+".json")).read_bytes())
        require(expected.pop("receipt_sha256")==canonical_hash(expected),"invalid receipt "+name)
        for key,value in summarize(h,r,None).items():
            require(value==expected[key],"stale results "+name)
        require(expected["monitor"]["parameters"]==PARAMS,"invalid preprocessing")
        require(expected["monitor"]["source"]==digest(
            MODEL/"detector.py" if name=="replay" else HERE/"alignment.py"),"wrong scorer")
        rates[name]=expected["rates"]
    with np.load(MODEL/"detector.npz",allow_pickle=False) as f:
        w = f["cross2"]
        singular = np.linalg.svd(w,compute_uv=False)
    changed = np.sign(original)!=np.sign(baseline)
    return dict(exposure="post_hoc_development",matrix=list(w.shape),
                rank_one_energy=float(singular[0]**2/(singular**2).sum()),
                cosine_with_ones=float(w.mean()/np.sqrt((w*w).mean())),
                cells=changed.size,changed=int(changed.sum()),
                fits_with_changes=int(changed.any(axis=(1,2,3,4)).sum()),
                ties=int((baseline==0).sum()),rates=rates,
                source={key:digest(HERE/key) for key in
                        ("compare.py","bpd_gym.py","alignment.py","engine.py")})


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,help="save a new receipt instead of checking the bundled one")
    args = cli.parse_args()
    result = compare()
    result["receipt_sha256"]=canonical_hash(result)
    if args.out:
        with args.out.open("x",encoding="utf-8",newline="\n") as f:
            json.dump(result,f,sort_keys=True,indent=2)
            f.write("\n")
    else:
        prior=json.loads((HERE/"comparison.json").read_bytes())
        require(prior.pop("receipt_sha256")==canonical_hash(prior),"receipt mismatch")
        for field in ("rank_one_energy","cosine_with_ones"):
            require(abs(prior.pop(field)-result[field])<1.e-12,"factor mismatch")
        require(all(result[k]==v for k,v in prior.items()),"changed decision statistics")
    print("Decisions that changed:",result["changed"],"of",result["cells"])
    print("Fits with at least one change:",result["fits_with_changes"])
    print("Leading singular component, fraction of squared norm:",result["rank_one_energy"])
