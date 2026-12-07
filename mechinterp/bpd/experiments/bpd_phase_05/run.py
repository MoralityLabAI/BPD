"""PHASE-05: exact PHASE-04 bank; one-hop graph context; fresh development roots."""
import os,sys,json,hashlib,time,resource
from pathlib import Path
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
import numpy as np,torch
HERE=Path(__file__).resolve().parent; SRC=HERE.parent/'bpd_phase_02'/'routing_extension';os.chdir(SRC);sys.path.insert(0,str(SRC))
from run import Loop,roots,infer,effect,N,H,D,T,P
C=json.loads((HERE/'protocol.json').read_text());sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
METHODS=['context','blind','shuffled','fixed','random','permuted_context','gated','oracle','undo']
def split(s):
    old=set()
    for p in [SRC/f'traces_{s}.npz',SRC/'stress'/f'stress_{s}.npz']+[HERE.parent/f'bpd_phase_0{i}'/f'trace_{s}.npz' for i in (3,4)]:
        with np.load(p) as a:
            for k in ('ids','fit_ids','dev_ids'):old.update(a[k])
    for j in range(P['steps']):old.update(roots(s*1000000+10000+j,P['batch'])['ids'])
    rs=[roots(s*1000000+i,n) for i,n in zip(C['offsets'],C['counts'])];groups=[set(r['ids']) for r in rs]
    assert all(len(g)==n and not g&old for g,n in zip(groups,C['counts']));assert all(not g&h for i,g in enumerate(groups) for h in groups[i+1:]);return rs
def norm(v):return v/np.linalg.norm(v,axis=1,keepdims=True)
def features(m,h,g,bank):
    # All features use only the edited shallow state and one memory lookup.
    # The zero action is the last candidate. Never compute a goal or path here.
    with torch.no_grad():
        x=torch.tensor(h[:,None,:]+bank[None,:,:],dtype=torch.float32); k=m.key(m.emb.weight);w=(m.q(x)@k.T/H**.5).softmax(-1); dest=w@torch.nn.functional.one_hot(g,N).float();v=dest@m.val(m.emb.weight); selfmass=(w*(g==torch.arange(N))[...,None,:]).sum(-1,keepdim=True);ent=-(dest*dest.clamp_min(1e-30).log()).sum(-1,keepdim=True)
        blind=torch.cat([x,w],-1);ctx=torch.cat([dest,selfmass,v.norm(dim=-1,keepdim=True),ent],-1)
    return blind.numpy().astype(float),ctx.numpy().astype(float)
def model_fit(x,y):
    # Separate candidate heads; training-only feature normalization, unpenalized intercept.
    mu=x.mean(0);std=x.std(0);std=np.maximum(std,1e-5);z=(x-mu)/std;beta=[]
    for j in range(x.shape[1]):
        a=np.c_[np.ones(len(x)),z[:,j]];reg=np.eye(a.shape[1])*C['ridge']*len(x);reg[0,0]=0;beta.append(np.linalg.solve(a.T@a+reg,a.T@y[:,j]))
    return mu,std,np.stack(beta)
def score(m,x):
    mu,std,b=m;z=(x-mu)/std;return np.einsum('nkd,kd->nk',z,b[:,1:])+b[:,0]
def bank_preds(m,r,n,bank):return np.stack([infer(m,r,edit=torch.tensor(n+e,dtype=torch.float32))[3][:,-1] for e in bank],1)
def record_bits(x):return np.packbits(x.astype(np.uint8),bitorder='little').tobytes().hex()
def trial(s):
    path=SRC/f'checkpoint_{s}.pt';m=Loop();m.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'));m.eval().requires_grad_(False);rs=split(s);rng=np.random.default_rng(s+91000);clean=[infer(m,r) for r in rs];cs=[v[0][:,D-1] for v in clean];goals=[r['goal'].numpy() for r in rs];assert all(np.array_equal(v[3][:,-1],g) for v,g in zip(clean,goals))
    with np.load(HERE.parent/'bpd_phase_04'/f'trace_{s}.npz') as prev:bank6=prev['bank'].copy()
    bank=np.r_[bank6,np.zeros((1,H))];dose=float(np.linalg.norm(bank6[0]));assert np.allclose(np.linalg.norm(bank6,axis=1),dose);scale=dose/.15
    noise=[norm(rng.normal(size=h.shape)) for h in cs];perm=[rng.permutation(len(h)) for h in cs];rnd=[rng.integers(6,size=len(h)) for h in cs];rows=[];bits=[];archive={'bank':bank,'ids':np.array(rs[2]['ids']),'fit_ids':np.array(rs[0]['ids']),'dev_ids':np.array(rs[1]['ids']),'goal':goals[2],'graph':rs[2]['a'].numpy(),'start':rs[2]['start'].numpy()}
    for frac in C['noise']:
        ns=[n*frac*scale for n in noise];hs=[infer(m,r,edit=torch.tensor(n,dtype=torch.float32))[0][:,D-1] for r,n in zip(rs,ns)];pred=[bank_preds(m,r,n,bank) for r,n in zip(rs,ns)];ys=[p==g[:,None] for p,g in zip(pred,goals)]
        def design(i,h):
            b,c=features(m,h,rs[i]['a'],bank);_,sh=features(m,h,rs[i]['a'][perm[i]],bank);return {'context':np.concatenate([b,c],-1),'blind':b,'shuffled':np.concatenate([b,sh],-1)}
        fit=design(0,hs[0]);models={k:model_fit(x,ys[0]) for k,x in fit.items()};fixed=int(ys[0][:,:6].mean(0).argmax())
        def select(i,h):
            feat=design(i,h);sc={k:score(v,feat[k]) for k,v in models.items()};p={k:v[:,:6].argmax(1) for k,v in sc.items()};p.update(fixed=np.full(len(h),fixed),random=rnd[i],permuted_context=score(models['context'],feat['shuffled'])[:,:6].argmax(1));p['gated']=np.where(sc['context'][:,:6].max(1)-sc['context'][:,6]>=C['abstain_gain'],p['context'],6);return p
        picks=[select(i,h) for i,h in enumerate(hs)];dev={k:effect(ys[1][:,6],ys[1][np.arange(len(hs[1])),p]) for k,p in picks[1].items()};ix=np.arange(len(hs[2]));base=ys[2][:,6];picks[2]['oracle']=ys[2][:,:6].argmax(1);out={k:pred[2][ix,p] for k,p in picks[2].items()};out['undo']=infer(m,rs[2],edit=torch.tensor(ns[2]-ns[2],dtype=torch.float32))[3][:,-1];assert np.array_equal(out['undo'],goals[2]);assert np.array_equal(out['oracle']==goals[2],ys[2][:,:6].any(1))
        # Clean safety uses the same frozen policies and their same physical dose.
        cp=select(2,cs[2]);cleanbank=bank_preds(m,rs[2],np.zeros_like(ns[2]),bank);safety={k:effect(np.ones(len(ix),bool),cleanbank[ix,p]==goals[2]) for k,p in cp.items()};edits={k:effect(base,v==goals[2]) for k,v in out.items()};gate=bool(.10<=base.mean()<=.95 and clean[2][2][:,:D].mean()>=.80)
        for k,p in picks[2].items():
            assert np.all(np.isclose(np.linalg.norm(bank[p],axis=1),dose)|((k=='gated')&(p==6)))
        row=dict(seed=s,noise=frac,n=len(ix),checkpoint_sha256=sha(path),eligible=gate,dose=dose,noise_l2=frac*scale,baseline=int(base.sum()),clean_shallow=float(clean[2][2][:,:D].mean()),gated_coverage=float((picks[2]['gated']!=6).mean()),fit_best_action=fixed,dev=dev,edits=edits,clean=safety,oracle_union_repair=int((~base&ys[2][:,:6].any(1)).sum()),oracle_unavoidable_harm=int((base&~ys[2][:,:6].any(1)).sum()));rows.append(row)
        bits.append(dict(seed=s,noise=frac,n=len(ix),base=record_bits(base),success={k:record_bits(v==goals[2]) for k,v in out.items()},bank=[record_bits(ys[2][:,j]) for j in range(7)]));t=str(frac);archive.update({t+'_noise':ns[2],t+'_pred_bank':pred[2],t+'_clean_bank':cleanbank,**{t+'_pick_'+k:p for k,p in picks[2].items()},**{t+'_clean_pick_'+k:p for k,p in cp.items()},**{t+'_pred_'+k:v for k,v in out.items()}})
    np.savez_compressed(HERE/f'trace_{s}.npz',**archive);return rows,bits,set(rs[2]['ids'])
def main():
    st=time.perf_counter();rr=[trial(s) for s in C['seeds']];assert all(not a[2]&b[2] for i,a in enumerate(rr) for b in rr[i+1:]);rows=[v for a in rr for v in a[0]];bits=[v for a in rr for v in a[1]];result=dict(protocol_sha256=sha(HERE/'protocol.json'),results=rows,wall_seconds=time.perf_counter()-st,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,verdict='REDESIGN_OR_PILOT_ONLY');(HERE/'receipts.json').write_text(json.dumps(result,indent=2)+'\n');(HERE/'paired_bits.json').write_text(json.dumps(bits,separators=(',',':'))+'\n')
if __name__=='__main__':main()
