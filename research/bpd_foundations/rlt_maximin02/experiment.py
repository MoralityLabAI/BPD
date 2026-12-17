"""RLT-MAXIMIN-02: privileged CPU dose/attainability diagnostic."""
import argparse, hashlib, itertools, json, platform, random, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from research.bpd_foundations.fdn03.causal import PureSudokuTRM, TABLE, roster, roll, head

SEEDS=(1268201,1268202,1268203,1268204)
DOSES=(.5,1.,1.5,1.9)
WORDS=tuple((i,) for i in range(4))+tuple(itertools.product(range(4),repeat=2))
REV=[i for i,w in enumerate(WORDS) if len(w)==2 and max(w)<2]
RESET=[i for i,w in enumerate(WORDS) if max(w)>=2]
RESET2=[i for i in RESET if len(WORDS[i])==2]

def norm(x): return x.norm(dim=-1,keepdim=True)

def edit(x,d,chord):
    r=norm(x); assert bool((r>1e-8).all())
    assert bool(((chord>=0)&(chord<=2*r+1e-6)).all())
    u=x/r; t=d-(d*u).sum(-1,keepdim=True)*u
    assert bool((norm(t)>1e-8).all())
    c=(1-chord.square()/(2*r.square())).clamp(-1,1)
    return r*(c*u+(1-c.square()).clamp_min(0).sqrt()*t/norm(t))

def labels(s,tokens):
    out=[]
    for w in WORDS:
        b=s
        for op in w: b=TABLE[op,b]
        out.append(tokens[b])
    return torch.stack(out,1)

def rollout(m,h,l,tokens,d0,d1,dose,repeat,record=False):
    n=len(h); path=norm(l)*dose; first=path/2 if repeat else path
    ll=l if d0 is None else edit(l,d0,first)
    op=tokens[2:6].repeat_interleave(n).reshape(-1,1)
    a,b=m.act_step(h.repeat(4,1,1),ll.repeat(4,1,1),m.encode_inputs(op))
    one=head(m,a)[:,-1].reshape(4,n,-1).transpose(0,1)
    bb=edit(b,d1,first.repeat(4,1,1)) if repeat else b
    aa=a.reshape(4,n,*h.shape[1:]).repeat_interleave(4,0).flatten(0,1)
    b2=bb.reshape(4,n,*l.shape[1:]).repeat_interleave(4,0).flatten(0,1)
    a2,_=m.act_step(aa,b2,m.encode_inputs(op.repeat(4,1)))
    z=torch.cat((one,head(m,a2)[:,-1].reshape(16,n,-1).transpose(0,1)),1)
    if not record: return z
    e0=norm(ll-l); e1=norm(bb-b)
    errors=[(norm(ll)-norm(l)).abs().max(),(norm(bb)-norm(b)).abs().max(),
            (e0-first).abs().max(),(e1-(first.repeat(4,1,1) if repeat else 0)).abs().max(),
            (e0.repeat(4,1,1)+e1-path.repeat(4,1,1)).abs().max()]
    cert=float(torch.stack(errors).max())
    assert cert<1e-4 and bool(torch.isfinite(z).all())
    return z,cert,(ll,b,bb)

def margin(z,y):
    return z.gather(-1,y[...,None]).squeeze(-1)-z.masked_fill(F.one_hot(y,11).bool(),-torch.inf).amax(-1)

def cost(z,y,kind):
    ce=F.cross_entropy(z.transpose(1,2),y,reduction="none")
    worst=F.softplus(-margin(z,y)[:,REV].amin(1)) if kind=="margin" else ce[:,REV].amax(1)
    return worst+.25*ce[:,RESET2].mean(1)

def score(z,y,clean):
    hit=z.argmax(-1)==y
    worst=margin(z,y)[:,REV].amin(1)
    return dict(rev4=int(hit[:,REV].all(1).sum()),full2=int(hit[:,4:].all(1).sum()),
                full20=int(hit.all(1).sum()),reset=int(hit[:,RESET].sum()),
                reset_corrupt=int((clean[:,RESET]&~hit[:,RESET]).sum()),
                mean_worst=float(worst.mean()),positive_margin=int((worst>0).sum()))

def run(seed,smoke):
    torch.manual_seed(seed); tokens=torch.tensor(random.Random(seed).sample(range(1,11),6))
    m=PureSudokuTRM(hidden_size=32,num_heads=4,l_layers=1,h_cycles=1,l_cycles=1,puzzle_emb_len=1,seq_len=1).cpu().float()
    opt=torch.optim.AdamW(m.parameters(),lr=.004); teacher=[]
    for _ in range(8 if smoke else 128):
        loss=sum(F.cross_entropy(head(m,h)[:,-1],tokens[s]) for h,l,s in roll(m,roster(2),tokens))/3
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),2.,error_if_nonfinite=True); opt.step()
        teacher.append(float(loss.detach()))
    m.eval().requires_grad_(False)
    digest=hashlib.sha256()
    for k,v in sorted(m.state_dict().items()): digest.update(k.encode()); digest.update(v.detach().numpy().tobytes())
    with torch.no_grad():
        th,tl,ts=(torch.cat(a) for a in zip(*(roll(m,roster(k),tokens)[-1] for k in (1,2))))
        h,l,s=roll(m,roster(3),tokens)[-1]; target=1-s; y=labels(target,tokens)
        centroid=tl[ts==1].mean(0)-tl[ts==0].mean(0)
        d0=(2*target-1).float()[:,None,None]*centroid
        t1=torch.cat([TABLE[op,target] for op in range(4)])
        d1=(2*t1-1).float()[:,None,None]*centroid
        z0,cert,_=rollout(m,h,l,tokens,None,None,0.,False,True); clean=z0.argmax(-1)==y
    raw=dict(H=h.numpy(),L=l.numpy(),state=s.numpy(),tokens=tokens.numpy(),target=y.numpy(),clean=z0.numpy())
    metrics={"clean":score(z0,y,clean)}; gen=torch.Generator().manual_seed(seed+70000)
    def noise(x): return torch.randn(x.shape,generator=gen)
    def save(name,z,cert,states):
        metrics[name]=dict(score(z,y,clean),geometry=cert)
        raw[name+"_logits"]=z.numpy()
        for k,x in zip(("L0","L1","L1_edit"),states): raw[name+"_"+k]=x.numpy()
    for dose in DOSES:
        for repeat in (False,True):
            tag=f"{dose:g}_{'repeat' if repeat else 'once'}"
            # Scalar and two random controls use precisely the same path budget.
            with torch.no_grad():
                for j,(a,b) in enumerate(((d0,d1),(noise(d0),noise(d1)),(noise(d0),noise(d1)))):
                    z,c,st=rollout(m,h,l,tokens,a,b,dose,repeat,True)
                    save(tag+("_scalar" if j==0 else f"_sham{j-1}"),z,c,st)
            # CE comparator is restricted to the original one-write dose.
            starts=((d0,d1),(noise(d0),noise(d1)))
            for kind in (("margin","ce") if dose==1. and not repeat else ("margin",)):
                pool=[]; loss_traces=[]
                for j in range(2):
                    a=torch.nn.Parameter(starts[j][0].clone())
                    b=torch.nn.Parameter(starts[j][1].clone())
                    optimizer=torch.optim.AdamW([a,b] if repeat else [a],lr=.03,weight_decay=0.)
                    trace=[]
                    for _ in range(2 if smoke else 24):
                        z=rollout(m,h,l,tokens,a,b,dose,repeat)
                        v=cost(z,y,kind); assert bool(torch.isfinite(v).all())
                        optimizer.zero_grad(set_to_none=True); v.sum().backward(); optimizer.step()
                        trace.append(v.detach().numpy())
                    with torch.no_grad():
                        z,c,st=rollout(m,h,l,tokens,a,b,dose,repeat,True)
                        key=tag+f"_{kind}_restart{j}"; save(key,z,c,st)
                        pool.append((z,st)); loss_traces.append(np.stack(trace))
                with torch.no_grad():
                    v=torch.stack([margin(z,y)[:,REV].amin(1) for z,_ in pool])
                    choose=v.argmax(0); ii=torch.arange(len(s)); z=torch.stack([z for z,_ in pool])[choose,ii]
                    st=[]
                    for k in range(3):
                        x=torch.stack([a[k] for _,a in pool])
                        st.append(x[choose,ii] if k==0 else x.reshape(2,4,len(s),*l.shape[1:])[choose, :,ii].transpose(0,1).flatten(0,1))
                    key=tag+"_"+kind
                    # Reconcile selection using the recorded physical state witnesses.
                    e0=norm(st[0]-l); e1=norm(st[2]-st[1]); path=norm(l)*dose
                    c=max(float((norm(st[0])-norm(l)).abs().max()),float((norm(st[2])-norm(st[1])).abs().max()),
                          float((e0-(path/2 if repeat else path)).abs().max()),
                          float((e1-(path.repeat(4,1,1)/2 if repeat else 0)).abs().max()),
                          float((e0.repeat(4,1,1)+e1-path.repeat(4,1,1)).abs().max()))
                    assert c<1e-4
                    save(key,z,c,st); raw[key+"_choice"]=choose.numpy(); raw[key+"_traces"]=np.stack(loss_traces)
    def frac(k): return metrics[k]["rev4"]/128
    primary=frac("1_once_margin")-frac("1_once_ce")
    shams=[frac("1_once_sham0")-frac("clean"),frac("1_once_sham1")-frac("clean"),frac("1_once_sham0")-frac("1_once_sham1")]
    return dict(seed=seed,weight_sha256=digest.hexdigest(),teacher=teacher,metrics=metrics,primary=primary,shams=shams),raw

def main():
    p=argparse.ArgumentParser(); p.add_argument("--out",required=True,type=Path); p.add_argument("--smoke",action="store_true"); a=p.parse_args()
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    a.out.mkdir(parents=True,exist_ok=False); roots=[]; hashes={}; start=time.monotonic()
    for seed in ((1268299,) if a.smoke else SEEDS):
        try: r,raw=run(seed,a.smoke)
        except Exception as exc:
            (a.out/"failure.json").write_text(json.dumps(dict(seed=seed,error=repr(exc),completed=roots),indent=2)+"\n"); raise
        f=a.out/f"{seed}.npz"; np.savez_compressed(f,**raw); hashes[f.name]=hashlib.sha256(f.read_bytes()).hexdigest(); roots.append(r)
        print(seed,r["primary"],[(k,v["rev4"]) for k,v in r["metrics"].items() if k.endswith("_margin")],flush=True)
    receipt=dict(scope="engineering smoke" if a.smoke else "privileged development",torch=str(torch.__version__),python=platform.python_version(),numpy=np.__version__,
                 source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),wall_seconds=time.monotonic()-start,roots=roots,raw_sha256=hashes)
    (a.out/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
    if not a.smoke:
        spec=dict(schema_version=1,experiment_id="RLT-MAXIMIN-02",independent_unit="independently fitted model and symbol environment within one fixed unary algebra",
          alpha=".05",scientific_min_effect=".10",target_effect=".20",measurement_resolution="1/128",sham_quantile=".95",sham_confidence=".95",planned_comparisons=1,
          confirm_units_planned=64,pilot_from_development_only=True,heldout_sealed=False,units_independent=True,
          pilot=[dict(unit_id=str(r["seed"]),paired_effect=str(r["primary"]),sham_effects=list(map(str,r["shams"]))) for r in roots])
        (a.out/"pilot.json").write_text(json.dumps(spec,indent=2)+"\n")
if __name__=="__main__": main()
