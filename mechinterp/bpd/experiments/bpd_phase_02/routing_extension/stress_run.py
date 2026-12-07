from run import *
from scipy.linalg import eigh
S=json.loads(Path('stress/protocol.json').read_text());O=Path('stress')
def normalized(v,n):
 z=np.linalg.norm(v,axis=1,keepdims=True);assert (z>1e-12).all();return v/z*n

def trial(seed):
 m=Loop();m.load_state_dict(torch.load(f'checkpoint_{seed}.pt',weights_only=True,map_location='cpu'));m.eval();m.requires_grad_(False)
 f,d,r=[roots(seed*1000000+i,n) for i,n in [(4,192),(5,192),(6,384)]]; prior=np.load(f'traces_{seed}.npz');old=set(prior['ids'])|set(prior['fit_ids'])|set(prior['dev_ids']);train=set()
 for step in range(P['steps']):train.update(roots(seed*1000000+10000+step,P['batch'])['ids'])
 ss=[set(x['ids']) for x in [f,d,r]];assert all(not a&b for i,a in enumerate(ss) for b in ss[i+1:]);assert all(not a&(old|train) for a in ss)
 fh,_,fy,_=infer(m,f,depth=D);h,z,y,p=infer(m,r);goal=r['goal'].numpy();clean=p[:,-1]==goal;assert clean.all();mu=fh.reshape(-1,H).mean(0);_,_,vt=np.linalg.svd(fh.reshape(-1,H)-mu,full_matrices=False);V=vt[:K].T
 scale=float(np.median(np.linalg.norm(fh[:,D-1]-mu,axis=1)));dose=.15*scale;X=(fh.reshape(-1,H)-mu)@V;B=cov(X);rng=np.random.default_rng(seed+50000);nd=normalized(rng.normal(size=(len(d['ids']),H)),1);nr=normalized(rng.normal(size=(len(r['ids']),H)),1);random=V@np.linalg.qr(rng.normal(size=(K,R)))[0][:,:R];perm=rng.permutation(len(r['ids']));rows=[];archive={}
 for frac in S['noise_fractions']:
  tag=str(frac).replace('.','p');dn=nd*frac*scale;rn=nr*frac*scale
  dh,_,_,_=infer(m,d,edit=torch.tensor(dn,dtype=torch.float32));qh,qz,qy,qp=infer(m,r,edit=torch.tensor(rn,dtype=torch.float32));base=qp[:,-1]==goal;Q=(dh[:,D:].reshape(-1,H)-mu)@V;ev,W,cond=spec(cov(Q),B);spans={'high':np.linalg.qr(V@W[:,-R:])[0][:,:R],'low':np.linalg.qr(V@W[:,:R])[0][:,:R],'random':random};tr=qh[:,D-1]-mu
  es={k:normalized(-(tr@u)@u.T,dose) for k,u in spans.items()};es['shuffled']=es['high'][perm];es['oracle_matched']=-nr*dose;es['oracle_undo']=-rn;ef={};preds={};
  for k,e in es.items():
   _,_,_,pr=infer(m,r,edit=torch.tensor(rn+e,dtype=torch.float32));preds[k]=pr[:,-1];ef[k]=effect(base,pr[:,-1]==goal)
  assert np.array_equal(preds['oracle_undo'],p[:,-1]);scores={k:np.linalg.norm(tr@u,axis=1) for k,u in spans.items()};zz=qz[:,D-1];pp=np.exp(zz-zz.max(1,keepdims=True));pp/=pp.sum(1,keepdims=True);scores['uncertainty']=1-pp.max(1);aucs={k:float(roc_auc_score(~base,v)) if 0<base.sum()<len(base) else None for k,v in scores.items()}
  row=dict(seed=seed,noise_fraction=frac,clean_shallow_accuracy=float(y[:,:D].mean()),clean_terminal=int(clean.sum()),corrupted_terminal=int(base.sum()),n=len(base),corrupted_shallow_accuracy=float(qy[:,:D].mean()),calibration_gamma=float(ev[-1]),source_condition=cond,gate=bool(.10<=base.mean()<=.95 and y[:,:D].mean()>=.80),risk_auc=aucs,edits=ef,noise_l2=frac*scale,dose_l2=dose,max_dose_error=float(max(np.abs(np.linalg.norm(e,axis=1)-dose).max() for k,e in es.items() if k!='oracle_undo')));rows.append(row);print(json.dumps(row),flush=True)
  archive.update({tag+'_base_pred':qp[:,-1],tag+'_observed_h4':qh[:,D-1].astype('float32'),tag+'_noise':rn.astype('float32'),tag+'_eigenvalues':ev,**{tag+'_pred_'+k:v for k,v in preds.items()},**{tag+'_edit_'+k:v.astype('float32') for k,v in es.items()},**{tag+'_score_'+k:v for k,v in scores.items()}})
 np.savez_compressed(O/f'stress_{seed}.npz',goal=goal,ids=np.array(r['ids']),fit_ids=np.array(f['ids']),dev_ids=np.array(d['ids']),graph=r['a'].numpy(),start=r['start'].numpy(),clean_pred=p[:,-1],**archive);return rows
if __name__=='__main__':
 t=time.perf_counter();rows=[r for s in S['checkpoint_seeds'] for r in trial(s)];out=dict(protocol_sha256=hashlib.sha256((O/'protocol.json').read_bytes()).hexdigest(),results=rows,wall_seconds=time.perf_counter()-t,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,verdict='ARTIFICIAL_STRESS_DEVELOPMENT_ONLY');(O/'receipts.json').write_text(json.dumps(out,indent=2)+'\n')
