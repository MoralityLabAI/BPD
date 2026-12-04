"""BLC-03 development-only synthetic pair distillation, CPU."""
import json
from fractions import Fraction
from pathlib import Path
import numpy as np
import torch
from torch import nn

ROOTS, TRAIN, EVAL, D, H, S, O, T, STEPS = 64, 512, 256, 12, 24, 8, 4, 6, 150
ARMS = ('task', 'kd', 'delta', 'sham1', 'sham2')
DOSE, SEED = .5, 202612050300


def teacher(x,e,a,c):
    h=np.tanh(x@e)
    for _ in range(T): h=np.tanh(h@a)
    return h@c


class Students(nn.Module):
    def __init__(self,gen):
        super().__init__()
        def param(a,b):
            return nn.Parameter((torch.randn((1,a,b),generator=gen)/np.sqrt(a)).repeat(len(ARMS),1,1))
        self.e,self.a,self.c=param(D,S),param(S,S),param(S,O)
    def forward(self,x):
        n=x.shape[0]; h=torch.tanh(x.reshape(1,n*2,D)@self.e); out=[]
        for _ in range(T):
            h=torch.tanh(h@self.a+.5*h); out.append(h@self.c)
        return torch.stack(out,2).reshape(len(ARMS),n,2,T,O)


def root(seed):
    rng=np.random.default_rng(seed)
    e=rng.normal(size=(D,H))/np.sqrt(D); a=rng.normal(size=(H,H))/np.sqrt(H)
    a*=2.7/np.linalg.norm(a,2); c=rng.normal(size=(H,O))/np.sqrt(H)
    x=rng.normal(size=(TRAIN+EVAL,D)); d=rng.normal(size=x.shape)
    d*=DOSE/np.linalg.norm(d,axis=1,keepdims=True); x=np.stack((x-d/2,x+d/2),axis=1)
    y=teacher(x,e,a,c); y=(y-y[:TRAIN].mean((0,1)))/np.maximum(y[:TRAIN].std((0,1)),1e-7)
    diff=y[:,1]-y[:,0]; power=max(float(np.mean(diff[:TRAIN]**2)),1e-6)
    signs=np.ones((len(ARMS),TRAIN,1)); signs[3:]=rng.choice([-1.,1.],size=(2,TRAIN,1))
    xt=torch.tensor(x,dtype=torch.float32); yt=torch.tensor(y,dtype=torch.float32)
    td=torch.tensor(signs*diff[None,:TRAIN],dtype=torch.float32)
    gen=torch.Generator().manual_seed(seed); model=Students(gen); opt=torch.optim.Adam(model.parameters(),lr=.004)
    kd_mask=torch.tensor([0.,1.,1.,1.,1.]); delta_mask=torch.tensor([0.,0.,1.,1.,1.]); algebra_error=0.
    for _ in range(STEPS):
        ids=torch.randint(TRAIN,(64,),generator=gen); pred=model(xt[ids])
        target=yt[ids][None,:,:,None,:].expand_as(pred)
        bce=nn.functional.binary_cross_entropy_with_logits(pred,(target>0).float(),reduction='none').mean((1,2,3,4))
        err=pred-target; endpoint=err.square().mean((1,2,3,4))
        delta=(pred[:,:,1]-pred[:,:,0]-td[:,ids,None,:]).square().mean((1,2,3))/power
        loss=bce+.5*kd_mask*endpoint+.25*delta_mask*delta
        with torch.no_grad():
            m=(err[2,:,0]+err[2,:,1])/2; v=err[2,:,1]-err[2,:,0]
            equivalent=.5*m.square().mean()+(.125+.25/power)*v.square().mean()
            algebra_error=max(algebra_error,float(abs(.5*endpoint[2]+.25*delta[2]-equivalent)))
        opt.zero_grad(); loss.sum().backward(); opt.step()
    with torch.no_grad(): pred=model(xt[TRAIN:]).numpy()
    truth=y[TRAIN:]>0; pr=pred>0; ok=pr==truth[None,:,:,None,:]
    exact=ok.all(-1).sum((1,2)); bits=ok.sum((1,2,4)); early=exact[:,:3].sum(1)
    response=pred[:,:,1]-pred[:,:,0]
    response_nmse=np.mean((response-diff[None,TRAIN:,None,:])**2,axis=(1,3))/power
    truthflip=truth[:,0]!=truth[:,1]; prflip=pr[:,:,0]!=pr[:,:,1]; agree=prflip==truthflip[None,:,None,:]
    before=pr[:,:,0]==truth[None,:,1,None,:]; after=pr[:,:,1]==truth[None,:,1,None,:]
    dose_error=float(np.max(np.abs(np.linalg.norm(x[:,1]-x[:,0],axis=1)-DOSE)))
    assert dose_error<1e-12 and algebra_error<1e-4
    def by_arm(v): return dict(zip(ARMS,v.tolist()))
    return dict(unit_id=f'blc03-dev-{seed}',seed=seed,paired_effect=str(Fraction(int(early[2]-early[1]),EVAL*2*3)),
        sham_effects=[str(Fraction(int(early[3]-early[4]),EVAL*2*3))],early_exact=by_arm(early),exact_by_visit=by_arm(exact),bit_by_visit=by_arm(bits),
        response_nmse_by_visit=by_arm(response_nmse),flip_agree_by_visit=by_arm(agree.sum((1,3))),transition_exact_by_visit=by_arm(agree.all(-1).sum(1)),
        recovery_by_visit=by_arm((~before&after).sum((1,3))),corruption_by_visit=by_arm((before&~after).sum((1,3))),
        true_positive_flip_by_visit=by_arm((prflip&truthflip[None,:,None,:]).sum((1,3))),pred_flip_by_visit=by_arm(prflip.sum((1,3))),
        truth_flip_bits=int(truthflip.sum()),train_response_power=power,max_input_dose_error=dose_error,max_loss_identity_error=algebra_error)


def main():
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    out=Path(__file__).resolve().parent; rows=[]
    if (out/'roots.jsonl').exists(): raise SystemExit('Use a fresh directory for replay')
    for i in range(ROOTS):
        rows.append(root(SEED+i))
        with (out/'roots.jsonl').open('a') as f: f.write(json.dumps(rows[-1])+'\n')
        print(f'root {i+1}/{ROOTS}',rows[-1]['paired_effect'],flush=True)
    spec=dict(schema_version=1,experiment_id='BLC-03-SYNTHETIC-DEV',independent_unit='independently seeded synthetic teacher/student system',alpha='0.05',scientific_min_effect='0.08',target_effect='0.12',measurement_resolution=str(Fraction(1,EVAL*2*3)),sham_quantile='0.95',sham_confidence='0.95',planned_comparisons=1,confirm_units_planned=64,pilot_from_development_only=True,heldout_sealed=False,units_independent=True,pilot=rows)
    def avg(field,denom=1): return {a:(np.mean([r[field][a] for r in rows],axis=0)/denom).tolist() for a in ARMS}
    effects=[float(Fraction(r['paired_effect'])) for r in rows]
    summary=dict(roots=ROOTS,fits=ROOTS*len(ARMS),train_pairs=ROOTS*TRAIN,eval_pairs=ROOTS*EVAL,teacher_endpoint_queries=ROOTS*(TRAIN+EVAL)*2,torch=torch.__version__,numpy=np.__version__,
        exact_by_visit=avg('exact_by_visit',EVAL*2),bit_by_visit=avg('bit_by_visit',EVAL*2*O),early_exact=avg('early_exact',EVAL*2*3),response_nmse_by_visit=avg('response_nmse_by_visit'),
        flip_agreement_by_visit=avg('flip_agree_by_visit',EVAL*O),transition_exact_by_visit=avg('transition_exact_by_visit',EVAL),recovery_by_visit=avg('recovery_by_visit',EVAL*O),corruption_by_visit=avg('corruption_by_visit',EVAL*O),true_positive_flip_by_visit=avg('true_positive_flip_by_visit',EVAL*O),pred_flip_by_visit=avg('pred_flip_by_visit',EVAL*O),
        mean_primary=float(np.mean(effects)),root_sd=float(np.std(effects,ddof=1)),root_signs=[sum(v>0 for v in effects),sum(v==0 for v in effects),sum(v<0 for v in effects)],mean_truth_flip_rate=sum(r['truth_flip_bits'] for r in rows)/(ROOTS*EVAL*O),max_input_dose_error=max(r['max_input_dose_error'] for r in rows),max_loss_identity_error=max(r['max_loss_identity_error'] for r in rows))
    (out/'pilot.json').write_text(json.dumps(spec,indent=2)+'\n'); (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n'); print(json.dumps(summary,indent=2))

if __name__=='__main__': main()
