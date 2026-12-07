"""PHASE-06 fresh fits and shifted distractor graphs; fixed dose development only."""
import os,sys,json,time,hashlib,resource
from pathlib import Path
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
import numpy as np,torch
HERE=Path(__file__).resolve().parent; SRC=HERE.parent/'bpd_phase_02'/'routing_extension'
os.chdir(SRC);sys.path.insert(0,str(SRC))
from run import Loop,roots,infer,effect,N,H,D,T
C=json.loads((HERE/'protocol.json').read_text());sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
SH=['sham%d'%j for j in range(C['shams'])]
PRIMARY=['route_mass','next_mass','head','graph_only','blind','sham_mean','fixed','random']
def make(seed,n,shift=False):
 r=roots(seed,n)
 if shift:
  rng=np.random.default_rng(seed+999999);a=r['a'].numpy().copy();y=r['y'].numpy();s=r['start'].numpy();g=r['goal'].numpy()
  for i in range(n):
   path=set([s[i],*y[i]])
   for j in sorted(set(range(N))-path):
    k=int(rng.integers(N-1));a[i,j]=k+(k>=j)
  r['a']=torch.from_numpy(a);r['ids']=[hashlib.sha256(np.asarray([*a[i],s[i],g[i]],dtype='<i8').tobytes()).hexdigest() for i in range(n)]
 return r
def train(seed):
 torch.manual_seed(seed);m=Loop();opt=torch.optim.AdamW(m.parameters(),lr=.003,weight_decay=.001);ids=set();losses=[]
 for j in range(C['steps']):
  r=make(seed*1000000+10000+j,C['batch']);ids.update(r['ids']);_,z=m(r['a'],r['start'],D);loss=torch.nn.functional.cross_entropy(z.reshape(-1,N),r['y'][:,:D].reshape(-1));opt.zero_grad();loss.backward();opt.step()
  if j in (0,C['steps']-1):losses.append(float(loss.detach()))
 m.eval().requires_grad_(False);torch.save(m.state_dict(),HERE/f'checkpoint_{seed}.pt');return m,ids,losses
def unit(a):return a/np.linalg.norm(a,axis=1,keepdims=True)
def features(m,h,r,bank,perms):
 a=r['a'];s=r['start'].numpy().copy();ix=np.arange(len(h));eye=np.eye(N)
 for _ in range(D):s=a.numpy()[ix,s]
 nxt=a.numpy()[ix,s]
 with torch.no_grad():
  x=torch.tensor(h[:,None,:]+bank[None,:,:],dtype=torch.float32);k=m.key(m.emb.weight);w=(m.q(x)@k.T/H**.5).softmax(-1);b=torch.cat([x,w],-1).numpy().astype(float)
  def ctx(g):
   dest=w@torch.nn.functional.one_hot(g,N).float();v=dest@m.val(m.emb.weight);sm=(w*(g==torch.arange(N))[:,None,:]).sum(-1,keepdim=True);ent=-(dest*dest.clamp_min(1e-30).log()).sum(-1,keepdim=True)
   return torch.cat([dest,sm,v.norm(dim=-1,keepdim=True),ent],-1).numpy().astype(float)
  c=ctx(a);z=m.out(x).numpy();target=z[ix,:,s];rivals=z.copy();rivals[ix,:,s]=-np.inf
  go=np.c_[eye[a.numpy()].reshape(len(h),-1),eye[r['start'].numpy()],eye[s]];go=np.repeat(go[:,None,:],len(bank),axis=1)
 X={'context':np.concatenate([b,c],-1),'blind':b,'graph_only':go};X.update({name:np.concatenate([b,ctx(a[p])],-1) for name,p in zip(SH,perms)})
 return X,{'route_mass':w.numpy()[ix,:,s],'next_mass':c[ix,:,nxt],'head':target-rivals.max(-1)}
def fit(x,y,audit=False):
 mu=x.mean(0);sd=np.maximum(x.std(0),1e-5);z=(x-mu)/sd;bs=[]
 for j in range(x.shape[1]):
  a=np.c_[np.ones(len(x)),z[:,j]];reg=np.eye(a.shape[1])*C['ridge']*len(x);reg[0,0]=0
  beta=np.linalg.lstsq(np.vstack([a,np.sqrt(reg)]),np.r_[y[:,j],np.zeros(a.shape[1])],rcond=None)[0] if audit else np.linalg.solve(a.T@a+reg,a.T@y[:,j]);bs.append(beta)
 return mu,sd,np.stack(bs)
def score(m,x):
 mu,sd,b=m;return np.einsum('nkd,kd->nk',(x-mu)/sd,b[:,1:])+b[:,0]
def pred_bank(m,r,n,bank):return np.stack([infer(m,r,edit=torch.tensor(n+e,dtype=torch.float32))[3][:,-1] for e in bank],1)
def bits(x):return np.packbits(x.astype(np.uint8),bitorder='little').tobytes().hex()
def trial(seed,m,audit=False):
 rs=[make(seed*1000000+i,n,shift) for i,n,shift in [(21,C['bank_n'],False),(22,C['fit_n'],False),(23,C['read_n'],False),(24,C['read_n'],True)]]
 groups=[set(r['ids']) for r in rs];assert all(len(g)==len(r['ids']) for g,r in zip(groups,rs));assert all(not a&b for j,a in enumerate(groups) for b in groups[j+1:]);clean=[infer(m,r) for r in rs];hs=[x[0][:,D-1] for x in clean];mu=hs[0].mean(0);scale=float(np.median(np.linalg.norm(hs[0]-mu,axis=1)));axes=np.linalg.svd(hs[0]-mu,full_matrices=False)[2][:3];dose=C['dose_fraction']*scale;bank=np.r_[axes,-axes,np.zeros((1,H))]*dose
 assert np.allclose(np.linalg.norm(bank[:6],axis=1),dose);assert np.linalg.norm(bank[6])==0
 rng=np.random.default_rng(seed+61000);noise=[unit(rng.normal(size=h.shape)) for h in hs];perms=[[rng.permutation(len(h)) for _ in SH] for h in hs];rand=[rng.integers(6,size=len(h)) for h in hs];rows=[];packed=[];archive={'bank':bank,**{f'ids_{j}':np.array(r['ids']) for j,r in enumerate(rs)}}
 for frac in C['noise']:
  ns=[x*scale*frac for x in noise];oh=[infer(m,r,edit=torch.tensor(n,dtype=torch.float32))[0][:,D-1] for r,n in zip(rs,ns)];ys=[pred_bank(m,r,n,bank)==r['goal'].numpy()[:,None] for r,n in zip(rs,ns)]
  X,_=features(m,oh[1],rs[1],bank,perms[1]);models={k:fit(x,ys[1],audit) for k,x in X.items()};fixed=int(ys[1][:,:6].mean(0).argmax())
  def select(j,h):
   X,heur=features(m,h,rs[j],bank,perms[j]);sc={k:score(v,X[k]) for k,v in models.items()};p={k:v[:,:6].argmax(1) for k,v in {**sc,**heur}.items()};p.update(fixed=np.full(len(h),fixed),random=rand[j]);p['gated']=np.where(sc['context'][:,:6].max(1)-sc['context'][:,6]>=.05,p['context'],6);return p
  for j,fam in [(2,'iid'),(3,'distractor_edges')]:
   g=rs[j]['goal'].numpy();ix=np.arange(len(g));base=ys[j][:,6];p=select(j,oh[j]);cp=select(j,hs[j]);p['oracle']=ys[j][:,:6].argmax(1);cb=pred_bank(m,rs[j],np.zeros_like(ns[j]),bank)==g[:,None];cleanbase=cb[:,6];assert np.array_equal(cleanbase,clean[j][3][:,-1]==g)
   out={k:ys[j][ix,idx] for k,idx in p.items()};out['undo']=cleanbase.copy();assert np.array_equal(out['oracle'],ys[j][:,:6].any(1))
   for k,idx in p.items():
    assert np.all(np.isclose(np.linalg.norm(bank[idx],axis=1),dose)|((k=='gated')&(idx==6)))
    actual=infer(m,rs[j],edit=torch.tensor(ns[j]+bank[idx],dtype=torch.float32))[3][:,-1]==g;assert np.array_equal(actual,out[k]),(seed,fam,frac,k)
   ef={k:effect(base,z) for k,z in out.items()};sf={k:effect(cleanbase,cb[ix,idx]) for k,idx in cp.items()};elig=bool(.1<=base.mean()<=.95 and clean[j][2][:,:D].mean()>=.8 and cleanbase.mean()>=.95)
   rows.append(dict(seed=seed,family=fam,noise=frac,n=len(g),eligible=elig,clean_shallow=float(clean[j][2][:,:D].mean()),clean_terminal=int(cleanbase.sum()),baseline=int(base.sum()),dose=dose,edits=ef,clean=sf,gated_coverage=float((p['gated']!=6).mean()),oracle_available_repair=int((~base&ys[j][:,:6].any(1)).sum())))
   packed.append(dict(seed=seed,family=fam,noise=frac,n=len(g),base=bits(base),success={k:bits(z) for k,z in out.items()},bank=[bits(ys[j][:,a]) for a in range(7)],clean=bits(cleanbase),clean_success={k:bits(cb[ix,idx]) for k,idx in cp.items()}));tag=f'{fam}_{frac}';archive.update({tag+'_noise':ns[j],tag+'_bank':ys[j],**{tag+'_pick_'+k:idx for k,idx in p.items()},**{tag+'_clean_pick_'+k:idx for k,idx in cp.items()}})
 if not audit:np.savez_compressed(HERE/f'trace_{seed}.npz',**archive)
 else:
  with np.load(HERE/f'trace_{seed}.npz') as a:
   assert set(a.files)==set(archive)
   for k,v in archive.items():assert np.array_equal(a[k],v),(seed,k)
 return rows,packed,groups
def main():
 st=time.perf_counter();selected=[int(s) for s in sys.argv[1:]] or C['seeds']
 for seed in selected:
  m,tr,loss=train(seed);r,b,groups=trial(seed,m);g=set.union(*groups);assert not tr&g;np.save(HERE/f'train_ids_{seed}.npy',np.array(sorted(tr)));out=dict(seed=seed,train_unique=len(tr),loss=loss,checkpoint_sha256=sha(HERE/f'checkpoint_{seed}.pt'),results=r,paired=b,seconds=time.perf_counter()-st,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);(HERE/f'run_{seed}.json').write_text(json.dumps(out,separators=(',',':'))+'\n');print(seed,[(x['family'],x['noise'],x['baseline'],x['edits']['context']['net'],x['edits']['route_mass']['net']) for x in r],flush=True)
if __name__=='__main__':main()
