"""BLC-02 CPU-only development; run from any directory with torch and numpy."""
import json
from fractions import Fraction
from pathlib import Path
import numpy as np
import torch
from torch import nn

ROOTS, TRAIN, EVAL, D, H, S, O, T, R, STEPS = 16, 512, 256, 12, 24, 8, 4, 6, 4, 180
ARMS = ('task_only', 'forward', 'backward', 'joint', 'rrr', 'sham1', 'sham2')
DOSE = .25

def top(a, r=R):
    return np.linalg.eigh((a+a.T)/2)[1][:, -r:]

def teacher(x, e, a, c):
    h = np.tanh(x @ e)
    states = []
    for _ in range(T):
        h = np.tanh(h @ a)
        states.append(h)
    return np.stack(states, axis=1), h @ c

def maps(states, y, a, c):
    result = []
    jac = np.broadcast_to(c, (len(y), H, O)).copy()
    for t in reversed(range(T)):
        h = states[:, t]
        centered = h - h.mean(0)
        p = centered.T @ centered / len(h)
        vals, vecs = np.linalg.eigh(p)
        vals = np.maximum(vals, 1e-7)
        sqrt = (vecs * np.sqrt(vals)) @ vecs.T
        inv = (vecs / np.sqrt(vals)) @ vecs.T
        w = np.einsum('nho,nko->hk', jac, jac) / len(h)
        cross = inv @ centered.T @ (y-y.mean(0)) / len(h)
        result.append({'forward': top(p), 'backward': top(w),
                       'joint': inv @ top(sqrt @ w @ sqrt),
                       'rrr': inv @ top(cross @ cross.T)})
        # row-vector forward map: h_next=tanh(h@a); dy/dh=a diag(1-h_next^2) dy/dh_next
        jac = a @ ((1-h*h)[:, :, None] * jac)
    return result[::-1]

class Students(nn.Module):
    def __init__(self, gen):
        super().__init__()
        def param(a,b):
            base=torch.randn((1,a,b),generator=gen)/np.sqrt(a)
            return nn.Parameter(base.repeat(len(ARMS),1,1))
        self.e=param(D,S); self.a=param(S,S); self.c=param(S,O); self.q=param(S,R)
    def forward(self,x):
        h=torch.tanh(x.unsqueeze(0) @ self.e)
        ys=[]; zs=[]
        for _ in range(T):
            h=torch.tanh(h @ self.a + .5*h)
            ys.append(h @ self.c); zs.append(h @ self.q)
        return torch.stack(ys,2), torch.stack(zs,2)

def root(seed):
    rng=np.random.default_rng(seed)
    e=rng.normal(size=(D,H))/np.sqrt(D)
    a=rng.normal(size=(H,H))/np.sqrt(H)
    a*=1.35/np.linalg.norm(a,2)*2
    c=rng.normal(size=(H,O))/np.sqrt(H)
    x=rng.normal(size=(TRAIN+EVAL,D))
    states, y=teacher(x,e,a,c)
    center=y[:TRAIN].mean(0); scale=np.maximum(y[:TRAIN].std(0),1e-7)
    y=(y-center)/scale
    features=maps(states[:TRAIN],y[:TRAIN],a,c/scale)
    for f in features:
        for sham in ('sham1','sham2'):
            f[sham]=np.linalg.qr(rng.normal(size=(H,R)))[0]
    labels=np.zeros((len(ARMS),TRAIN,T,R))
    for i,name in enumerate(ARMS[1:],1):
        for t,f in enumerate(features):
            raw=states[:TRAIN,t]@f[name]
            labels[i,:,t]=(raw-raw.mean(0))/np.maximum(raw.std(0),1e-7)
    # All train targets frozen before fits. No evaluation examples enter feature fitting.
    xt=torch.tensor(x,dtype=torch.float32); yt=torch.tensor(y,dtype=torch.float32)
    zt=torch.tensor(labels,dtype=torch.float32)
    gen=torch.Generator().manual_seed(seed)
    model=Students(gen); opt=torch.optim.Adam(model.parameters(),lr=.004)
    mask=torch.tensor([0]+[1]*(len(ARMS)-1),dtype=torch.float32)
    for _ in range(STEPS):
        ids=torch.randint(TRAIN,(64,),generator=gen)
        pred,z=model(xt[ids]); target=yt[ids][None,:,None,:]
        task=(pred-target).square().mean((1,2,3))
        aux=(z-zt[:,ids]).square().mean((1,2,3))*mask
        opt.zero_grad(); (task+.25*aux).sum().backward(); opt.step()
    with torch.no_grad():
        pred,_=model(xt[TRAIN:]); truth=yt[TRAIN:] > 0
        correct=((pred>0)==truth[None,:,None,:]).sum((1,3)).numpy()
        exact=((pred>0)==truth[None,:,None,:]).all(-1).sum(1).numpy()
    denom=EVAL*O*3
    early=correct[:,:3].sum(1)
    # Finite equal-raw-dose intervention in the null of each teacher feature map.
    h=states[TRAIN:,1]; noise=rng.normal(size=h.shape)
    interventions={}
    for name,f in features[1].items():
        basis=np.linalg.qr(f)[0]; d=noise-(noise@basis)@basis.T
        d*=DOSE/np.linalg.norm(d,axis=1,keepdims=True)
        edited=h+d
        for _ in range(T-2): edited=np.tanh(edited@a)
        out=(edited@c-center)/scale
        clean=y[TRAIN:]
        interventions[name]={'mse':float(np.mean((out-clean)**2)),
            'corrupt_bits':int(np.sum((out>0)!=(clean>0))), 'recovered_bits':0,
            'max_dose_error':float(np.max(np.abs(np.linalg.norm(d,axis=1)-DOSE))),
            'max_feature_change':float(np.max(np.abs(d@f)))}
    return {'unit_id':f'blc02-dev-{seed}', 'seed':seed,
        'correct_by_visit':dict(zip(ARMS,correct.tolist())),
        'exact_by_visit':dict(zip(ARMS,exact.tolist())),
        'early_correct':dict(zip(ARMS,early.tolist())),
        'paired_effect':str(Fraction(int(early[3]-early[4]),denom)),
        'sham_effects':[str(Fraction(int(early[5]-early[6]),denom))],
        'finite_interventions':interventions}

def main():
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    rows=[]
    for i in range(ROOTS):
        rows.append(root(202612040200+i)); print('root',i+1,rows[-1]['paired_effect'],flush=True)
    spec=dict(schema_version=1,experiment_id='BLC-02-SYNTHETIC-DEV',independent_unit='independently seeded synthetic teacher and student initialization',alpha='0.05',scientific_min_effect='0.08',target_effect='0.12',measurement_resolution=str(Fraction(1,EVAL*O*3)),sham_quantile='0.95',sham_confidence='0.95',planned_comparisons=1,confirm_units_planned=64,pilot_from_development_only=True,heldout_sealed=False,units_independent=True,pilot=rows)
    output=Path(__file__).resolve().parent
    (output/'pilot.json').write_text(json.dumps(spec,indent=2)+'\n')
    summary={'n_roots':ROOTS,'eval_examples':ROOTS*EVAL,'fits':ROOTS*len(ARMS),'torch':torch.__version__,'numpy':np.__version__,
        'bit_accuracy_by_visit':{a:(np.mean([r['correct_by_visit'][a] for r in rows],axis=0)/(EVAL*O)).tolist() for a in ARMS},
        'early_bit_accuracy':{a:float(np.mean([r['early_correct'][a] for r in rows])/(EVAL*O*3)) for a in ARMS},
        'joint_minus_rrr':float(np.mean([float(Fraction(r['paired_effect'])) for r in rows])),
        'root_signs':[sum(float(Fraction(r['paired_effect']))>0 for r in rows),sum(float(Fraction(r['paired_effect']))==0 for r in rows),sum(float(Fraction(r['paired_effect']))<0 for r in rows)],
        'finite_intervention_mse':{a:float(np.mean([r['finite_interventions'][a]['mse'] for r in rows])) for a in ARMS[1:]},
        'finite_intervention_corrupt_bits':{a:sum(r['finite_interventions'][a]['corrupt_bits'] for r in rows) for a in ARMS[1:]},
        'max_dose_error':max(v['max_dose_error'] for r in rows for v in r['finite_interventions'].values()),
        'max_feature_change':max(v['max_feature_change'] for r in rows for v in r['finite_interventions'].values())}
    (output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n'); print(json.dumps(summary,indent=2))
if __name__=='__main__': main()
