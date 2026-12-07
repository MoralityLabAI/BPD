import os
os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
import json,math,time,hashlib,resource,platform
from pathlib import Path
import numpy as np
import torch
from torch import nn
from scipy.linalg import eigh
from sklearn.metrics import roc_auc_score
P=json.loads(Path('protocol.json').read_text());N=16;H=48;D=4;T=12;K=12;R=3
torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
def roots(seed,n):
 rng=np.random.default_rng(seed);o=np.stack([rng.permutation(N) for _ in range(n)]);l=rng.integers(6,13,n);a=np.tile(np.arange(N),(n,1));b=a.copy()
 for i,(v,k) in enumerate(zip(o,l)):
  a[i,v[:k]]=v[1:k+1];b[i]=a[i];b[i,v[5]]=v[5]
 start=o[:,0];goal=o[np.arange(n),l];y=o[np.arange(n)[:,None],np.minimum(np.arange(1,T+1)[None,:],l[:,None])];by=o[np.arange(n)[:,None],np.minimum(np.arange(1,T+1)[None,:],5)]
 ids=[hashlib.sha256(np.asarray([*a[i],start[i],goal[i]],dtype='<i8').tobytes()).hexdigest() for i in range(n)]
 return {k:torch.from_numpy(v).long() for k,v in dict(a=a,b=b,start=start,goal=goal,y=y,by=by).items()}|{'ids':ids,'lengths':l}
class Loop(nn.Module):
 def __init__(self):
  super().__init__();self.emb=nn.Embedding(N,H);self.key=nn.Linear(H,H,bias=False);self.val=nn.Linear(H,H,bias=False);self.q=nn.Linear(H,H,bias=False);self.mix=nn.Linear(H,H);self.ff=nn.Sequential(nn.Linear(H,2*H),nn.GELU(),nn.Linear(2*H,H));self.n1=nn.LayerNorm(H);self.n2=nn.LayerNorm(H);self.out=nn.Linear(H,N)
  with torch.no_grad():
   for layer in [self.key,self.val,self.q,self.mix]:layer.weight.copy_(torch.eye(H))
   self.mix.bias.zero_();self.ff[-1].weight.zero_();self.ff[-1].bias.zero_()
 def forward(self,a,start,depth,edit=None):
  k=self.key(self.emb.weight);v=self.val(self.emb(a));h=self.emb(start);hs=[];zs=[]
  for t in range(1,depth+1):
   w=(self.q(h)@k.T/math.sqrt(H)).softmax(-1);z=(w[:,None,:]@v).squeeze(1);h=self.n1(.1*h+self.mix(z));h=self.n2(h+self.ff(h))
   if t==D and edit is not None:h=h+edit
   hs.append(h);zs.append(self.out(h))
  return torch.stack(hs,1),torch.stack(zs,1)
def infer(m,r,blocked=False,edit=None,depth=T):
 with torch.no_grad():h,z=m(r['b' if blocked else 'a'],r['start'],depth,edit)
 h=h.numpy().astype(float);z=z.numpy().astype(float);p=z.argmax(-1);return h,z,p==r['by' if blocked else 'y'].numpy()[:,:depth],p
def cov(x):return x.T@x/len(x)
def spec(a,b):
 c=float(np.linalg.cond(b));assert c<1e8,c
 v,w=eigh(a,b);return v,w,c
def effect(a,b):return dict(n=len(a),base=int(a.sum()),solved=int(b.sum()),repair=int((~a&b).sum()),harm=int((a&~b).sum()),net=int(b.sum()-a.sum()))
def run(seed):
 t=time.perf_counter();torch.manual_seed(seed);m=Loop();opt=torch.optim.AdamW(m.parameters(),lr=.003,weight_decay=.001);train=set();losses=[]
 for s in range(P['steps']):
  r=roots(seed*1000000+10000+s,P['batch']);train.update(r['ids']);_,z=m(r['a'],r['start'],D);loss=nn.functional.cross_entropy(z.reshape(-1,N),r['y'][:,:D].reshape(-1));opt.zero_grad();loss.backward();opt.step()
  if s%50==0 or s==P['steps']-1:losses.append([s,float(loss.detach())])
 m.eval();m.requires_grad_(False);f=roots(seed*1000000+1,192);d=roots(seed*1000000+2,192);r=roots(seed*1000000+3,384);sets=[train,set(f['ids']),set(d['ids']),set(r['ids'])];assert all(not a&b for i,a in enumerate(sets) for b in sets[i+1:]);assert len(sets[-1])==384
 fh,_,fy,_=infer(m,f,depth=D);dh,_,_,_=infer(m,d);h,z,y,p=infer(m,r);bh,bz,by,bp=infer(m,r,True);mu=fh.reshape(-1,H).mean(0);_,_,vt=np.linalg.svd(fh.reshape(-1,H)-mu,full_matrices=False);V=vt[:K].T
 def feat(h,inter=False):
  x=(h.reshape(-1,H)-mu)@V;return np.column_stack([np.ones(len(x)),x]) if inter else x
 x=feat(fh);q=feat(dh[:,D:]);vals,W,cond=spec(cov(q),cov(x));rng=np.random.default_rng(seed+900);spans={'high':np.linalg.qr(V@W[:,-R:])[0][:,:R],'low':np.linalg.qr(V@W[:,:R])[0][:,:R],'random':V@np.linalg.qr(rng.normal(size=(K,R)))[0][:,:R]};dose=float(.15*np.median(np.linalg.norm(fh[:,D-1]-mu,axis=1)));goal=r['goal'].numpy();base=p[:,-1]==goal;bbase=bp[:,-1]==goal
 def edits(h,blocked,base):
  tr=h[:,D-1]-mu;ed={}
  for k,u in spans.items():
   v=-(tr@u)@u.T;n=np.linalg.norm(v,axis=1,keepdims=True);assert (n>1e-12).all();ed[k]=v/n*dose
  ed['shuffled']=ed['high'][rng.permutation(len(tr))];ef={};preds={}
  for k,e in ed.items():
   _,_,_,pr=infer(m,r,blocked,torch.tensor(e,dtype=torch.float32));ef[k]=effect(base,pr[:,-1]==goal);preds[k]=pr
  return ed,ef,preds
 ed,ef,ep=edits(h,False,base);bed,bef,bep=edits(bh,True,bbase);tr=h[:,D-1]-mu;scores={k:np.linalg.norm(tr@u,axis=1) for k,u in spans.items()};zz=z[:,D-1];pp=np.exp(zz-zz.max(1,keepdims=True));pp/=pp.sum(1,keepdims=True);scores['uncertainty']=1-pp.max(1);aucs={k:float(roc_auc_score(~base,s)) if 0<base.sum()<len(base) else None for k,s in scores.items()}
 X=feat(fh,True);cs=feat(h[:,:D],True);ct=feat(h[:,D:],True);Q=feat(dh[:,D:],True);beta=np.linalg.solve(X.T@X+.001*np.eye(K+1),X.T@fy.reshape(-1));ys=y[:,:D].reshape(-1);yt=y[:,D:].reshape(-1);es=cs@beta-ys;et=ct@beta-yt;ss=float(np.mean(es**2));tt=float(np.mean(et**2));checks=[]
 for sx,tx in [(X,Q),(cs,ct)]:
  B=cov(sx);A=cov(tx);ev,ew,co=spec(A,B);w=ew[:,-1];g=float(ev[-1]);rat=float((w@A@w)/(w@B@w));worst=float(max((u@A@u)/(u@B@u) for u in rng.normal(size=(256,K+1))));assert abs(rat/g-1)<1e-7 and worst<=g*(1+1e-7);checks.append(dict(gamma=g,witness_ratio=rat,random_max_ratio=worst,condition=co,min_psd_eigenvalue=float(np.linalg.eigvalsh(g*B-A)[0])))
 g=checks[-1]['gamma'];c=np.linalg.lstsq(cs,es,rcond=None)[0];ds=float(np.sqrt(np.mean((es-cs@c)**2)));dt=float(np.sqrt(np.mean((et-ct@c)**2)));rel=float(np.sqrt(g)*(np.sqrt(ss)+ds)+dt);assert np.sqrt(tt)<=rel+1e-8
 torch.save(m.state_dict(),f'checkpoint_{seed}.pt');np.savez_compressed(f'traces_{seed}.npz',fit_h=fh.astype('float32'),fit_y=fy,dev_h=dh.astype('float32'),test_h=h.astype('float32'),test_y=y,test_pred=p,blocked_h=bh.astype('float32'),blocked_y=by,blocked_pred=bp,goal=goal,lengths=r['lengths'],ids=np.array(r['ids']),fit_ids=np.array(f['ids']),dev_ids=np.array(d['ids']),graph=r['a'].numpy(),blocked_graph=r['b'].numpy(),start=r['start'].numpy(),mu=mu,V=V,beta=beta,**{f'edit_{k}':v.astype('float32') for k,v in ed.items()},**{f'blocked_edit_{k}':v.astype('float32') for k,v in bed.items()},**{f'pred_{k}':v for k,v in ep.items()},**{f'blocked_pred_{k}':v for k,v in bep.items()},**{f'score_{k}':v for k,v in scores.items()},**{f'span_{k}':v for k,v in spans.items()})
 out=dict(seed=seed,parameters=sum(p.numel() for p in m.parameters()),losses=losses,train_roots_unique=len(train),split_disjoint=True,n=len(base),shallow_accuracy=float(y[:,:D].mean()),deep_accuracy=float(y[:,D:].mean()),local_accuracy_by_depth=y.mean(0).tolist(),goal_matches_by_depth=(p==goal[:,None]).sum(0).tolist(),open_terminal=int(base.sum()),blocked_terminal=int(bbase.sum()),risk_auc=aucs,edits=ef,blocked_edits=bef,dose=dose,max_dose_error=float(max(np.abs(np.linalg.norm(v,axis=1)-dose).max() for v in [*ed.values(),*bed.values()])),edit_spectrum=vals.tolist(),edit_condition=cond,checks=checks,probe=dict(source_mse=ss,target_mse=tt,constant_target_mse=float(np.mean((fy.mean()-yt)**2)),ratio=tt/ss if ss else None,naive_bound_mse=g*ss,naive_covers=bool(tt<=g*ss),delta_source=ds,delta_target=dt,relaxed_bound_rmse=rel),paired_shallow_argmax_equal=int((p[:,:D]==bp[:,:D]).all(1).sum()),paired_shallow_h_l2_mean=float(np.linalg.norm(h[:,D-1]-bh[:,D-1],axis=1).mean()),seconds=time.perf_counter()-t)
 print(json.dumps(out),flush=True);return out
if __name__=='__main__':
 t=time.perf_counter();rs=[run(s) for s in P['seeds']];out=dict(protocol_sha256=hashlib.sha256(Path('protocol.json').read_bytes()).hexdigest(),versions=dict(python=platform.python_version(),torch=torch.__version__,numpy=np.__version__),results=rs,wall_seconds=time.perf_counter()-t,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,verdict='DEVELOPMENT_SURROGATE_ONLY');Path('receipts.json').write_text(json.dumps(out,indent=2)+'\n')
