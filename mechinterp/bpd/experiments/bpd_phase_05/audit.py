"""Independent ridge least-squares refit, paired-bit accounting and frozen replay."""
import importlib.util,json
from pathlib import Path
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('phase05',HERE/'run.py');m5=importlib.util.module_from_spec(spec);spec.loader.exec_module(m5)
import numpy as np,torch
R=json.loads((HERE/'receipts.json').read_text());bits=json.loads((HERE/'paired_bits.json').read_text());assert R['protocol_sha256']==m5.sha(HERE/'protocol.json')
def refit_predict(x,y,q):
    mu=x.mean(0);std=np.maximum(x.std(0),1e-5);ans=[]
    for j in range(x.shape[1]):
        a=np.c_[np.ones(len(x)),(x[:,j]-mu[j])/std[j]];z=np.c_[np.ones(len(q)),(q[:,j]-mu[j])/std[j]];reg=np.eye(a.shape[1])*np.sqrt(m5.C['ridge']*len(x));reg[0,0]=0
        b=np.linalg.lstsq(np.r_[a,reg],np.r_[y[:,j],np.zeros(a.shape[1])],rcond=None)[0];ans.append(z@b)
    return np.stack(ans,1)
for seed in m5.C['seeds']:
    path=m5.SRC/f'checkpoint_{seed}.pt';model=m5.Loop();model.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'));model.eval().requires_grad_(False);rs=m5.split(seed);rng=np.random.default_rng(seed+91000);clean=[m5.infer(model,r) for r in rs];cs=[v[0][:,m5.D-1] for v in clean];goal=[r['goal'].numpy() for r in rs];noise=[m5.norm(rng.normal(size=h.shape)) for h in cs];perm=[rng.permutation(len(h)) for h in cs];rnd=[rng.integers(6,size=len(h)) for h in cs]
    with np.load(HERE/f'trace_{seed}.npz') as a, np.load(HERE.parent/'bpd_phase_04'/f'trace_{seed}.npz') as prior:
        bank=a['bank'];assert np.array_equal(bank[:6],prior['bank']);assert not bank[6].any();assert np.array_equal(a['ids'],rs[2]['ids']);assert np.array_equal(a['fit_ids'],rs[0]['ids']);assert np.array_equal(a['dev_ids'],rs[1]['ids']);assert np.array_equal(a['goal'],goal[2]);assert np.array_equal(a['graph'],rs[2]['a']);assert np.array_equal(a['start'],rs[2]['start']);ix=np.arange(len(cs[2]));dose=np.linalg.norm(bank[0]);assert np.allclose(np.linalg.norm(bank[:6],axis=1),dose)
        for row in [x for x in R['results'] if x['seed']==seed]:
            t=str(row['noise']);assert row['checkpoint_sha256']==m5.sha(path);ns=[n*row['noise_l2'] for n in noise];assert np.allclose(ns[2],a[t+'_noise']);hs=[m5.infer(model,r,edit=torch.tensor(n,dtype=torch.float32))[0][:,m5.D-1] for r,n in zip(rs,ns)];f=m5.bank_preds(model,rs[0],ns[0],bank)==goal[0][:,None];pred=m5.bank_preds(model,rs[2],ns[2],bank);assert np.array_equal(pred,a[t+'_pred_bank']);correct=pred==goal[2][:,None];base=correct[:,6];assert base.sum()==row['baseline']
            def design(i,h):
                b,c=m5.features(model,h,rs[i]['a'],bank);_,sh=m5.features(model,h,rs[i]['a'][perm[i]],bank);return {'context':np.concatenate([b,c],-1),'blind':b,'shuffled':np.concatenate([b,sh],-1)}
            fit=design(0,hs[0]);fixed=int(f[:,:6].mean(0).argmax());assert fixed==row['fit_best_action']
            def independent(h):
                q=design(2,h);sc={k:refit_predict(fit[k],f,q[k]) for k in fit};p={k:v[:,:6].argmax(1) for k,v in sc.items()};p.update(fixed=np.full(len(h),fixed),random=rnd[2],permuted_context=refit_predict(fit['context'],f,q['shuffled'])[:,:6].argmax(1));p['gated']=np.where(sc['context'][:,:6].max(1)-sc['context'][:,6]>=m5.C['abstain_gain'],p['context'],6);return p
            picks=independent(hs[2]);picks['oracle']=correct[:,:6].argmax(1);cp=independent(cs[2]);cleanbank=m5.bank_preds(model,rs[2],np.zeros_like(ns[2]),bank);assert np.array_equal(cleanbank,a[t+'_clean_bank']);br=next(b for b in bits if b['seed']==seed and b['noise']==row['noise']);assert m5.record_bits(base)==br['base'];assert [m5.record_bits(correct[:,j]) for j in range(7)]==br['bank']
            for k,p in picks.items():
                assert np.array_equal(p,a[t+'_pick_'+k]),(seed,t,k,'pick');pout=pred[ix,p];assert np.array_equal(pout,a[t+'_pred_'+k]);assert m5.effect(base,pout==goal[2])==row['edits'][k];assert m5.record_bits(pout==goal[2])==br['success'][k];assert np.all(np.isclose(np.linalg.norm(bank[p],axis=1),dose)|((k=='gated')&(p==6)))
            for k,p in cp.items():
                assert np.array_equal(p,a[t+'_clean_pick_'+k]);assert m5.effect(np.ones(len(ix),bool),cleanbank[ix,p]==goal[2])==row['clean'][k]
            assert m5.record_bits(np.ones(len(ix),bool))==br['success']['undo'];assert np.array_equal(clean[2][3][:,-1],a[t+'_pred_undo']);assert row['oracle_union_repair']==int((~base&correct[:,:6].any(1)).sum());assert row['oracle_unavoidable_harm']==int((base&~correct[:,:6].any(1)).sum());print('PASS',seed,t,'independent ridge refit, picks, frozen bank, dose, outcomes, clean safety, packed bits')
