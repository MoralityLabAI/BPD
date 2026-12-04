"""BLC-06 warm-started learned pointer-attention pilot, CPU development only."""
import json
from fractions import Fraction
from pathlib import Path
import numpy as np
import torch
from torch import nn
from gym import N, gold, sample, score

ROOTS, SEED, TRAIN, EVAL, STEPS = 64, 202612050600, 192, 96, 160
ARMS = ('endpoint', 'trace', 'sham1', 'sham2')
H = 16


def tensors(cases, field='graph'):
    d = max(len(c[field]) for c in cases)
    g = [c[field] + [list(range(N))]*(d-len(c[field])) for c in cases]
    t = [gold(c)['trace'] + [0]*(d-len(c['graph'])) for c in cases]
    return (torch.tensor(g), torch.tensor([c['start'] for c in cases]),
            torch.tensor([len(c['graph']) for c in cases]), torch.tensor(t))


class Student(nn.Module):
    def __init__(self, gen):
        super().__init__()
        def param(a, b, scale=1.):
            x = torch.randn(1, a, b, generator=gen)*scale/a**.5
            return nn.Parameter(x.repeat(len(ARMS), 1, 1))
        self.v, self.q, self.c = param(N,H), param(H,N,3.), param(H,N,3.)

    def forward(self, g, s, boundary=None, donor=None):
        h = self.v[:,s]; states = []
        for t in range(g.shape[1]):
            attn = (h @ self.q).softmax(-1)
            dest = self.v[:,g[:,t]]
            h = (attn.unsqueeze(-1)*dest).sum(-2)
            if boundary is not None:
                h = torch.where((boundary == t+1)[None,:,None], self.v[:,donor], h)
            states.append(h @ self.c)
        return torch.stack(states, 2)


def evaluate(model, cases):
    g,s,d,_=tensors(cases)
    b=torch.tensor([c['boundary'] for c in cases]); donor=torch.tensor([c['donor'] for c in cases])
    with torch.no_grad():
        base=model(g,s).argmax(-1).tolist()
        ca=model(tensors(cases,'causal')[0],s).argmax(-1).tolist()
        nu=model(tensors(cases,'nuisance')[0],s).argmax(-1).tolist()
        pa=model(g,s,b,donor).argmax(-1).tolist()
    result={}
    for i,a in enumerate(ARMS):
        pred={c['id']:dict(answer=base[i][j][len(c['graph'])-1],trace=base[i][j][:len(c['graph'])],
            causal_answer=ca[i][j][len(c['graph'])-1],nuisance_answer=nu[i][j][len(c['graph'])-1],
            patched_answer=pa[i][j][len(c['graph'])-1]) for j,c in enumerate(cases)}
        result[a]=score(cases,pred)
    return result


def root(seed):
    seen=set()
    train=sample(seed,'train',TRAIN,seen); dev=sample(seed+100000,'dev',EVAL,seen)
    extra=sample(seed+200000,'depth_dev',EVAL,seen)
    g,s,d,y=tensors(train); gen=torch.Generator().manual_seed(seed)
    model=Student(gen); opt=torch.optim.Adam(model.parameters(),lr=.01)
    # Shared one-step training; all four parameter batches receive identical labels.
    rng=np.random.default_rng(seed+300000)
    pg=torch.tensor(np.repeat(np.stack([rng.permutation(N) for _ in range(32)]),N,axis=0)[:,None,:])
    ps=torch.arange(N).repeat(32); py=pg[torch.arange(len(ps)),0,ps]
    for _ in range(160):
        ids=torch.randint(len(ps),(48,),generator=gen)
        logits=model(pg[ids],ps[ids])[:,:,0,:]
        loss=nn.functional.cross_entropy(logits.reshape(-1,N),py[ids].repeat(len(ARMS)))
        opt.zero_grad(); loss.backward(); opt.step()
    # Reset Adam moments identically before the multi-step phase.
    opt=torch.optim.Adam(model.parameters(),lr=.01)
    shams=[]
    for _ in range(2):
        yy=y.clone()
        for depth in (2,3,4):
            ids=torch.where(d==depth)[0]; perm=ids[torch.randperm(len(ids),generator=gen)]
            yy[ids,:depth-1]=y[perm,:depth-1]
        shams.append(yy)
    labels=torch.stack([y,y,*shams]); aux=torch.tensor([0.,1.,1.,1.])
    for _ in range(STEPS):
        ids=torch.randint(TRAIN,(48,),generator=gen)
        logits=model(g[ids],s[ids]); target=labels[:,ids]
        ce=nn.functional.cross_entropy(logits.reshape(-1,N),target.reshape(-1),reduction='none').reshape(len(ARMS),len(ids),-1)
        terminal=(torch.arange(g.shape[1])[None,:]==d[ids,None]-1)
        intermediate=(torch.arange(g.shape[1])[None,:]<d[ids,None]-1)
        task=(ce*terminal).sum((1,2))/len(ids)
        mid=(ce*intermediate).sum((1,2))/intermediate.sum()
        opt.zero_grad(); (task+aux*mid).sum().backward(); opt.step()
    a=evaluate(model,dev); b=evaluate(model,extra)
    effect=b['trace']['exact']-b['endpoint']['exact']; sham=b['sham1']['exact']-b['sham2']['exact']
    return dict(unit_id=f'blc06-dev-{seed}',seed=seed,paired_effect=str(Fraction(effect,EVAL)),
                sham_effects=[str(Fraction(sham,EVAL))],same_depth=a,depth_transfer=b,unique_graphs=len(seen))


def main():
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    out=Path(__file__).resolve().parent; path=out/'roots.jsonl'
    if path.exists(): raise SystemExit('use a fresh directory to replay')
    rows=[]
    for i in range(ROOTS):
        r=root(SEED+i); rows.append(r)
        with path.open('a') as f: f.write(json.dumps(r)+'\n')
        print(i+1,r['paired_effect'],r['same_depth']['endpoint']['exact'],r['depth_transfer']['trace']['exact'],flush=True)
    spec=dict(schema_version=1,experiment_id='BLC-06-COMPETENCE-DEV',independent_unit='independent data/initialization root, shared structural family',alpha='0.05',scientific_min_effect='0.08',target_effect='0.12',measurement_resolution=str(Fraction(1,EVAL)),sham_quantile='0.95',sham_confidence='0.95',planned_comparisons=1,confirm_units_planned=64,pilot_from_development_only=True,heldout_sealed=False,units_independent=True,pilot=rows)
    def aggregate(split):
        return {a:{k:sum(r[split][a][k] for r in rows) for k in rows[0][split][a]} for a in ARMS}
    e=np.array([float(Fraction(r['paired_effect'])) for r in rows]); rng=np.random.default_rng(1941)
    summary=dict(roots=ROOTS,fits=ROOTS*len(ARMS),same_depth=aggregate('same_depth'),depth_transfer=aggregate('depth_transfer'),primary=float(e.mean()),root_sd=float(e.std(ddof=1)),root_signs=[int((e>0).sum()),int((e==0).sum()),int((e<0).sum())],descriptive_bootstrap95=np.quantile(e[rng.integers(ROOTS,size=(10000,ROOTS))].mean(1),[.025,.975]).tolist(),unique_graphs_sum=sum(r['unique_graphs'] for r in rows),torch=torch.__version__,numpy=np.__version__)
    (out/'pilot.json').write_text(json.dumps(spec,indent=2)+'\n'); (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n'); print(json.dumps(summary,indent=2))


if __name__=='__main__': main()
