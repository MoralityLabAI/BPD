"""Disjoint head families, matched-suffix quartets, exact finite state oracle."""
from __future__ import annotations
import hashlib,itertools,json
import numpy as np
import torch
from tasks import SYMBOLS,CONTINUATIONS,execute,prefix,example,evaluation_arrays

def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()

def rosters():
    heads=["".join(t) for t in itertools.product(SYMBOLS,repeat=5)]
    groups={s:sorted([w for w in heads if any(c in "ZO" for c in w) and execute(0,w)==s],
                     key=lambda w:digest("MLT03/head/"+w)) for s in (0,1)}
    dev={s:groups[s][:160] for s in (0,1)}
    cal={s:groups[s][160:240] for s in (0,1)}
    reserved=set(sum(dev.values(),[])+sum(cal.values(),[]))
    train=sorted(set(heads)-reserved)
    tails=["".join(t) for t in itertools.product("IX",repeat=3)]
    def pairs(pool,n,tag):
        # Each group uses two reset-containing heads per pre-tail state.
        p={s:sorted(pool[s],key=lambda w:digest("MLT03/"+tag+"/"+w)) for s in (0,1)}
        out=[]
        for i in range(n):
            tail=tails[i%8];block=i//8
            initial=block%2
            # Four calibration groups per tail cover all combinations once.
            rstate=(block//2)%2
            def entry(state,j):
                # XOR tail acts bijectively, hence required pre-tail state is exact.
                before=state ^ (tail.count("X")%2)
                head=p[before][2*i+j]
                w=head+tail
                assert execute(initial,w)==state
                return dict(initial=initial,head=head,word=w,state=state,tokens=prefix(initial,w))
            out.append(dict(pair_id=f"{tag}-{i:03}",tail=tail,recipient=entry(rstate,0),
                donor=entry(1-rstate,0),same=entry(rstate,1),alternate=entry(1-rstate,1)))
        return out
    r=dict(training_heads=train,calibration_heads=sorted(sum(cal.values(),[])),
           development_heads=sorted(sum(dev.values(),[])),
           calibration_pairs=pairs(cal,32,"cal"),development_pairs=pairs(dev,64,"dev"))
    r["content_sha256"]=digest(json.dumps(r,sort_keys=True,separators=(",",":")))
    return r

def audit(r):
    splits=[set(r[k+"_heads"]) for k in ("training","calibration","development")]
    assert sum(map(len,splits))==1024 and len(set.union(*splits))==1024
    output={}
    for stage,n in (("calibration",32),("development",64)):
        pairs=r[stage+"_pairs"];seen=set();cross={1:0,2:0,4:0}
        for p in pairs:
            a=p["recipient"]
            for role in ("recipient","donor","same","alternate"):
                b=p[role]
                assert b["head"] in r[stage+"_heads"] and b["head"] not in seen
                seen.add(b["head"])
                assert b["initial"]==a["initial"] and b["word"][-3:]==p["tail"]
                assert all(c in "IX" for c in p["tail"])
                assert b["state"]==execute(b["initial"],b["word"])
                assert (b["state"]!=a["state"])==(role in ("donor","alternate"))
                assert b["tokens"][-4:]==a["tokens"][-4:]
            for cut in cross:
                k=cut-1
                hybrid=(a["word"][:-k]+p["donor"]["word"][-k:]) if k else a["word"]
                assert hybrid==a["word"]
                cross[cut]+=execute(a["initial"],hybrid)==p["donor"]["state"]
        for tail in sorted({x["tail"] for x in pairs}):
            rows=[x for x in pairs if x["tail"]==tail]
            cells={(i,s):sum(x["recipient"]["initial"]==i and x["recipient"]["state"]==s for x in rows)
                   for i in (0,1) for s in (0,1)}
            assert set(cells.values())=={n//32}
        assert len(pairs)==n and len(seen)==4*n and set(cross.values())=={0}
        output[stage]=dict(pairs=n,unique_heads=len(seen),lexical_donor_signatures=cross,
                           identical_last_four_tokens=True,reset_free_suffix=True)
    return output

def arrays(r,stage):
    pairs=r[stage+"_pairs"]
    arr=evaluation_arrays({"development_pairs":pairs})
    arr["same"]=np.asarray([p["same"]["tokens"] for p in pairs])
    arr["alternate"]=np.asarray([p["alternate"]["tokens"] for p in pairs])
    return arr

def batch(heads,generator,n=64):
    tails=["".join(t) for t in itertools.product("IX",repeat=3)]
    h=torch.randint(len(heads),(n,),generator=generator).tolist()
    t=torch.randint(8,(n,),generator=generator).tolist()
    b=torch.randint(2,(n,),generator=generator).tolist()
    c=torch.randint(20,(n,),generator=generator).tolist()
    xs=[];ys=[]
    for i,j,k,l in zip(h,t,b,c):
        x,y=example(k,heads[i]+tails[j],CONTINUATIONS[l])
        xs.append(x+[7]*(14-len(x)));ys.append(y+[-1]*(14-len(y)))
    return torch.tensor(xs),torch.tensor(ys)
