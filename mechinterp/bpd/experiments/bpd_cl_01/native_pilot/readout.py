"""Fit single-residual bridges and compare full-vocabulary readouts."""
import json
import math

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from mechinterp.bpd.components import _svd_or_random_factors
from .native import query_path
from .registration import integer
from .worlds import FAMILIES, canonical_bytes, file_hash, flatten, hash_bytes, read_jsonl

ARMS=("bpd","svd","affine","reconstruction","random","frequency","shuffled","prompt","initial")
CORE=("bpd","svd","affine")
DIAGNOSTIC={"prompt","initial","frequency"}
LAYERS=(11,17)


def ridge(x,y,strength):
    """Unpenalized intercept and dimensionless ridge on the nonzero spectrum."""
    x,y=x.double(),y.double()
    xm,ym=x.mean(0),y.mean(0)
    x,y=x-xm,y-ym
    dual=len(x)<x.shape[1]
    gram=x@x.T if dual else x.T@x
    eig=torch.linalg.eigvalsh(gram)
    values=eig[eig>eig.max()*torch.finfo(x.dtype).eps*max(x.shape)]
    penalty=float(strength*values.mean()) if len(values) else 1.
    gram.diagonal().add_(penalty)
    w=x.T@torch.linalg.solve(gram,y) if dual else torch.linalg.solve(gram,x.T@y)
    return w.float().contiguous(),(ym-xm@w).float().contiguous()


def bag(tokenizer,rows):
    """Seed-free count sketch of tokenizer unigrams and adjacent token pairs."""
    counts=torch.zeros(len(rows),256)
    for i,row in enumerate(rows):
        ids=tokenizer.encode(row["prompt"],add_special_tokens=False).ids
        for token in ids: counts[i,token%128]+=1
        for a,b in zip(ids,ids[1:]): counts[i,128+(257*a+b)%128]+=1
    return F.normalize(counts,dim=1)


def labels(rows,seed,permute):
    lookup={r["world_id"]:r["target"] for r in rows}
    if permute:
        for fam in FAMILIES:
            roots=sorted({r["world_id"] for r in rows if r["family"]==fam})
            order=sorted(roots,key=lambda k:hash_bytes(f"shuffle/{seed}/{k}".encode()))
            vals=[lookup[k] for k in order]
            lookup.update(zip(roots,vals,strict=True))
    return F.one_hot(torch.tensor([lookup[r["world_id"]] for r in rows]),8).float()


def stage_rows(work,reg,stage):
    p=work/(stage+".jsonl")
    assert file_hash(p)==reg["cohorts"][stage]
    return flatten(read_jsonl(p))


class Fit:
    def __init__(self,model,tok,data,rows,work,reg,seed):
        self.model,self.tok,self.data,self.rows,self.seed=model,tok,data,rows,seed
        self.ck={}
        for step in (0,8,32):
            p=work/f"seed-{seed}"/f"ck-{step}.safetensors"
            receipt=json.loads((p.parent/"receipt.json").read_bytes())
            assert file_hash(p)==receipt["snapshots"][str(step)]["sha256"]
            self.ck[step]=load_file(str(p))
        self.svd={17:self.ck[0]["V"],11:_svd_or_random_factors(model.get_submodule(query_path(11)).weight,8,init_svd=True)[0].cpu()}
        rng=torch.Generator().manual_seed(seed)
        self.random={l:torch.linalg.qr(torch.randn(self.svd[l].shape,generator=rng)).Q.contiguous() for l in LAYERS}
        self.bridges={}
        self.prompt=bag(tok,rows)
        self.reg=reg
        self.valid={int(k):v for k,v in reg["numerical_tokens"].items()}
        self.representable=torch.tensor([bool(self.valid[r["target"]]) for r in rows])
        token_ids=[self.valid[y][0] if self.valid[y] else 0 for y in range(8)]
        self.prototypes=F.normalize(model.lm_head.weight[token_ids].detach().float().cpu(),dim=1)

    def directions(self,layer,arm,option):
        if arm=="random": return self.random[layer], "random"
        if layer==11 or arm=="svd": return self.svd[layer], "svd"
        tag="recV" if arm=="reconstruction" else "V"
        return self.ck[option][tag],f"{tag}-{option}"

    def bridge(self,layer,directions,name):
        key=layer,name
        if key not in self.bridges:
            h=self.data[f"h{layer}"].float().flatten(0,1)
            q=self.data[f"q{layer}"].float().flatten(0,1)
            v=F.normalize(directions,dim=0)
            w,b=ridge(h,q@v,.01)
            self.bridges[key]=(w,b,v)
        return self.bridges[key]

    def fit(self,arm,option,full):
        result={"prototypes":self.prototypes}
        y=labels(self.rows,self.seed,arm=="shuffled")
        keep=self.representable
        if arm=="frequency":
            counts=(y[keep].sum(0)).tolist()
            logits=torch.full((self.reg["vocabulary_size"],),math.log(1./self.reg["vocabulary_size"]))
            for label,n in enumerate(counts):
                if self.valid[label]: logits[self.valid[label][0]]=math.log(n+1./len(logits))
            result["prior"]=logits
            return result
        strength=.01 if arm in ("bpd","reconstruction","shuffled") else option
        sites=[(17,1)] if not full or arm in DIAGNOSTIC else [(l,j) for l in LAYERS for j in range(3)]
        for l,j in sites:
            key=f"{l}.{j}"
            if arm=="affine": features=self.data[f"h{l}"][:,j].float()
            elif arm=="initial": features=self.data["initial"].float()
            elif arm=="prompt": features=self.prompt
            else:
                dirs,tag=self.directions(l,arm,option)
                w,b,v=self.bridge(l,dirs,tag)
                result[f"B{l}.weight"],result[f"B{l}.bias"],result[f"B{l}.direction"]=w,b,v
                features=self.data[f"h{l}"][:,j].float()@w+b
            result[key+".weight"],result[key+".bias"]=ridge(features[keep],y[keep],strength)
        return result


def vectors(fit,states,arm,layer,j,prompt):
    if arm=="prompt": x=prompt
    elif arm=="initial": x=states["initial"].float()
    else: x=states[f"h{layer}"][:,j].float()
    if f"B{layer}.weight" in fit:
        x=x@fit[f"B{layer}.weight"]+fit[f"B{layer}.bias"]
    weights=x@fit[f"{layer}.{j}.weight"]+fit[f"{layer}.{j}.bias"]
    return weights@fit["prototypes"]


@torch.inference_mode()
def predict(model,tok,fit,states,rows,reg,arm,layer,j,prompt):
    result=[]
    vocab=reg["vocabulary_size"]
    assert vocab==tok.get_vocab_size()
    device=model.lm_head.weight.device
    vec=None if arm=="frequency" else vectors(fit,states,arm,layer,j,prompt)
    values={int(k):v for k,v in reg["numerical_tokens"].items()}
    all_ids=torch.arange(vocab,device=device)
    for start in range(0,len(rows),16):
        batch=rows[start:start+16]
        if arm=="frequency":
            logits=fit["prior"].to(device).expand(len(batch),-1)
        else:
            x=model.model.norm(vec[start:start+len(batch)].to(device=device,dtype=model.lm_head.weight.dtype))
            logits=model.logit_softcap(model.lm_head(x).float())[:,:vocab]
        assert torch.isfinite(logits).all()
        ordered=torch.argsort(logits,descending=True,dim=1,stable=True)[:,:10].cpu().tolist()
        normal=torch.logsumexp(logits,dim=1)
        for i,(r,top) in enumerate(zip(batch,ordered,strict=True)):
            aliases=values[r["target"]]
            strings=tok.decode_batch([[k] for k in top],skip_special_tokens=False)
            value=integer(strings[0])
            if aliases:
                local=logits[i,aliases]
                best=local.max()
                first=aliases[int(local.argmax())]
                rank=1+int(((logits[i]>best)|((logits[i]==best)&(all_ids<first))).sum())
                ce=float(normal[i]-torch.logsumexp(local,dim=0))
            else: rank,ce=None,None
            result.append(dict(world_id=r["world_id"],family=r["family"],variant=r["id"],visit=layer+12*j,
                            target=r["target"],target_token_id=aliases[0] if aliases else None,
                            token_ids=top,tokens=strings,value=value,correct=bool(aliases) and value==r["target"],rank=rank,ce=ce))
    return result


def stats(rows):
    """Grouping is by family, then world, then variant, with equal group weights."""
    grouped={f:{} for f in FAMILIES}
    for r in rows:
        grouped[r["family"]].setdefault(r["world_id"],[]).append(r)
    def avg(values): return sum(values)/len(values)
    acc,ce=[],[]
    for roots in grouped.values():
        acc.append(avg([avg([int(r["correct"]) for r in vs]) for vs in roots.values()]))
        local=[avg([r["ce"] for r in vs if r["ce"] is not None]) for vs in roots.values() if any(r["ce"] is not None for r in vs)]
        if local: ce.append(avg(local))
    return dict(accuracy=avg(acc),ce=avg(ce) if ce else None,ce_variants=sum(r["ce"] is not None for r in rows))


def bridge_error(fit,states):
    if "B17.weight" not in fit: return None
    h=states["h17"][:,1].float()
    truth=states["q17"][:,1].float()@fit["B17.direction"]
    estimate=h@fit["B17.weight"]+fit["B17.bias"]
    return dict(rmse=float((truth-estimate).square().mean().sqrt()),
                relative_to_rms=float((truth-estimate).norm()/truth.norm().clamp_min(1e-12)))


def tune(args,model,tok,reg,seed,fit_data,tune_data):
    folder=args.work/f"seed-{seed}"
    fit_rows=stage_rows(args.work,reg,"fit")
    rows=stage_rows(args.work,reg,"tune")
    builder=Fit(model,tok,fit_data,fit_rows,args.work,reg,seed)
    prompt=bag(tok,rows)
    decisions={}
    for arm in ARMS:
        scores=[]
        for option in reg["options"][arm]:
            fitted=builder.fit(arm,option,False)
            predictions=predict(model,tok,fitted,tune_data,rows,reg,arm,17,1,prompt)
            scores.append(dict(option=option,**stats(predictions),bridge_error=bridge_error(fitted,tune_data)))
        index=max(range(len(scores)),key=lambda i:(scores[i]["accuracy"],-scores[i]["ce"] if scores[i]["ce"] is not None else -math.inf,-i))
        chosen=scores[index]["option"]
        frozen=builder.fit(arm,chosen,True)
        path=folder/(arm+".safetensors")
        save_file(frozen,str(path))
        decisions[arm]=dict(option=chosen,candidates=scores,sha256=file_hash(path))
    dest=folder/"selection.json"
    payload=canonical_bytes(dict(registration=file_hash(args.work/"registration.json"),seed=seed,arms=decisions))
    if dest.exists() and dest.read_bytes()!=payload: raise ValueError("Frozen selection changed")
    dest.write_bytes(payload)
    print("Locked seed",seed,{a:r["option"] for a,r in decisions.items()},flush=True)
