"""WB-RLT-02, development-only trained Sudoku recurrence compiler."""
import json, hashlib, time, argparse
from pathlib import Path
from fractions import Fraction
import numpy as np
import torch
from torch import nn
U=np.array([[9*r+c for c in range(9)] for r in range(9)]+[[9*r+c for r in range(9)] for c in range(9)]+[[9*(r+i)+c+j for i in range(3) for j in range(3)] for r in range(0,9,3) for c in range(0,9,3)])
M=np.array([np.where((U==i).any(1))[0] for i in range(81)])
RULES=[(e,h,m) for e in (0,1,2) for h in range(8) for m in (0,1)]
GOLD=(1,7,0); DEPTHS=[1,2,4,8,16]
def solve(g,rng=None,limit=2):
 b=list(map(int,g)); a=[0]*27
 for i,v in enumerate(b):
  if v:
   k=1<<(v-1)
   if any(a[j]&k for j in M[i]):return []
   for j in M[i]:a[j]|=k
 ans=[]
 def rec():
  if len(ans)>=limit:return
  best=-1;n=10;opts=0
  for i,v in enumerate(b):
   if v:continue
   j,k,l=M[i];o=511&~(a[j]|a[k]|a[l]);c=o.bit_count()
   if c<n:best,n,opts=i,c,o
   if n<=1:break
  if best<0:ans.append(b.copy());return
  if not opts:return
  vs=[k for k in range(9) if opts>>k&1]
  if rng is not None:rng.shuffle(vs)
  for k in vs:
   bit=1<<k;b[best]=k+1
   for j in M[best]:a[j]|=bit
   rec();b[best]=0
   for j in M[best]:a[j]^=bit
   if len(ans)>=limit:return
 rec();return ans
def initial(g):
 s=np.ones((81,9),bool);fixed=g>0;s[fixed]=g[fixed,None]==np.arange(1,10);return s
def puzzle(rng,clues):
 sol=np.array(solve([0]*81,rng,1)[0]);g=sol.copy()
 for i in rng.permutation(81):
  if np.count_nonzero(g)<=clues:break
  v=g[i];g[i]=0
  if len(solve(g))!=1:g[i]=v
 return g,sol,initial(g)
def stats(s):
 active=s.sum(-1)>1;single=s&(s.sum(-1)==1)[...,None]
 peer=single[...,U,:].sum(-2)[...,M,:]-single[..., :,None,:];cnt=s[...,U,:].sum(-2)[...,M,:]
 e=s&active[...,None]&(peer.max(-2)>0);h=s[..., :,None,:]&(cnt==1)&active[..., :,None,None]
 return active,peer,cnt,e,h
def proposal(s,rule,st=None):
 active,peer,cnt,e,h=stats(s) if st is None else st
 a,b,c=rule;d=e if a==1 else (s&active[...,None]&(peer[..., :2,:].max(-2)>0) if a==2 else np.zeros_like(s))
 if b:
  f=h[..., [j for j in range(3) if b>>j&1],:].any(-2); hd=s&~f&(f.sum(-1)==1)[...,None]
  if c==0:hd=hd&~d.any(axis=(-2,-1))[...,None,None]
  d=d|hd
 return d
def features(s,st=None):
 active,peer,cnt,e,h=stats(s) if st is None else st
 bc=lambda v:np.broadcast_to(v,s.shape)
 f=[s,bc(s.sum(-1)[...,None]/9),bc(e.any(axis=(-2,-1))[...,None,None])]+[peer[...,j,:]/8 for j in range(3)]+[cnt[...,j,:]/9 for j in range(3)]+[bc(active[...,None])]
 for j in range(3):f.append((h[...,j,:].sum(-1,keepdims=True)-h[...,j,:])/9)
 return np.stack(f,-1).astype(np.float32)
class Teacher(nn.Module):
 def __init__(self):super().__init__();self.net=nn.Sequential(nn.Linear(13,48),nn.SiLU(),nn.Linear(48,48),nn.SiLU(),nn.Linear(48,1))
 def forward(self,x):return self.net(x).squeeze(-1)
 @torch.no_grad()
 def delete(self,s):return (self(torch.from_numpy(features(s))).numpy()>0)&s&(s.sum(-1)>1)[...,None]
def perturb(s,sol,rng,targeted):
 # Both intervention conditions use the same gold-safe admissibility constraint.
 i,j=np.where((s.sum(-1)>1)[:,None] & (np.arange(1,10)[None,:]!=sol[:,None]) & ((~s)|(s.sum(-1)>2)[:,None]))
 if len(i)==0:return None
 ix=rng.choice(len(i),min(24,len(i)),replace=False);a=np.repeat(s[None],len(ix),0);a[np.arange(len(ix)),i[ix],j[ix]]^=True
 if not targeted:return a[0]
 st=stats(a);p=np.stack([proposal(a,r,st) for r in RULES]).mean(0);return a[np.argmax((p*(1-p)).sum((-2,-1)))]
def train(boards,steps):
 rng=np.random.default_rng(26120502);torch.manual_seed(26120502);model=Teacher();xs=[];ys=[]
 for k in range(boards):
  _,sol,s=puzzle(rng,int(rng.integers(30,39)))
  for t in range(4):
   st=stats(s);d=proposal(s,GOLD,st);xs.append(features(s,st));ys.append(d)
   if t in (1,3):
    v=perturb(s,sol,rng,False)
    if v is not None:xs.append(features(v));ys.append(proposal(v,GOLD))
   s=s&~d
 x=torch.from_numpy(np.concatenate([v.reshape(-1,13) for v in xs]));y=torch.from_numpy(np.concatenate([v.ravel() for v in ys])).float()
 keep=(x[:,0]>0)&(x[:,9]>0);x=x[keep];y=y[keep];pos=torch.where(y>0)[0];neg=torch.where(y==0)[0]
 opt=torch.optim.AdamW(model.parameters(),lr=.003);gen=torch.Generator().manual_seed(26120503)
 for t in range(steps):
  ii=torch.cat([pos[torch.randint(len(pos),(512,),generator=gen)],neg[torch.randint(len(neg),(1536,),generator=gen)]])
  opt.zero_grad();loss=nn.functional.binary_cross_entropy_with_logits(model(x[ii]),y[ii]);loss.backward();opt.step()
 return model,{'eligible_examples':len(y),'positive':len(pos),'last_loss':float(loss.detach()),'parameters':sum(p.numel() for p in model.parameters())}
def choose(s,y):
 st=stats(s);loss=[int(np.count_nonzero(proposal(s,r,st)!=y)) for r in RULES];return RULES[int(np.argmin(loss))],min(loss),sum(v==min(loss) for v in loss)
def score(model,g,sol,s,rules):
 states={k:s.copy() for k in ['teacher','gold',*rules]};out={}
 for t in range(1,17):
  for k,v in states.items():states[k]=v&~(model.delete(v) if k=='teacher' else proposal(v,GOLD if k=='gold' else rules[k]))
  if t in DEPTHS:
   out[str(t)]={}
   for k,v in states.items():
    a=np.argmax(v,axis=-1)+1;ret=v[np.arange(81),sol-1];cells=int(((v.sum(-1)==1)&ret).sum());solved=bool(cells==81 and (a[g>0]==g[g>0]).all() and (np.sort(a[U],axis=-1)==np.arange(1,10)).all())
    out[str(t)][k]={'correct_cells':cells,'solved':solved,'retained':int(ret.sum()),'teacher_agreement':float((v==states['teacher']).mean()),'mask':np.packbits(v).tolist()}
 return out
def run(roots,boards,steps,out):
 torch.set_num_threads(2);start=time.monotonic();model,fit=train(boards,steps);print('trained',fit,flush=True);rows=[]
 for root in range(roots):
  rng=np.random.default_rng(np.random.SeedSequence([26120504,root]));eg,sol,s=puzzle(rng,34)
  for _ in range(int(rng.integers(0,6))):s=s&~proposal(s,GOLD)
  base=s.copy();passive=s&~proposal(s,GOLD);iv=[perturb(s,sol,rng,k=='causal') for k in ['causal','sham1','sham2']];ok=all(v is not None for v in iv);iv=[base if v is None else v for v in iv]
  label=model.delete(base);rules={};fits={}
  for k,v in dict(passive=passive,**dict(zip(['causal','sham1','sham2'],iv))).items():
   yl=model.delete(v);r,l,t=choose(np.stack([base,v]),np.stack([label,yl]));rules[k]=r;fits[k]={'rule':r,'errors':l,'ties':t,'dose':int((v!=base).sum()),'mask':np.packbits(v).tolist(),'label':np.packbits(yl).tolist()}
  g,truth,init=puzzle(rng,32);rows.append({'root':root,'dose_ok':ok,'extraction_givens':eg.tolist(),'extraction_solution':sol.tolist(),'base':np.packbits(base).tolist(),'base_label':np.packbits(label).tolist(),'fit':fits,'givens':g.tolist(),'solution':truth.tolist(),'scores':score(model,g,truth,init,rules)})
  if (root+1)%16==0:print('roots',root+1,flush=True)
 summary={d:{k:{m:float(np.mean([r['scores'][d][k][m] for r in rows])) for m in ['correct_cells','solved','retained','teacher_agreement']} for k in rows[0]['scores'][d]} for d in map(str,DEPTHS)}
 out.mkdir(exist_ok=True,parents=True);receipt={'class':'development; single trained teacher','training':fit,'train_boards':boards,'steps':steps,'root_count':roots,'queries_per_arm_per_root':2,'grammar_size':len(RULES),'dose_failures':sum(not r['dose_ok'] for r in rows),'summary':summary,'rows':rows,'elapsed_s':time.monotonic()-start,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()};(out/'results.json').write_text(json.dumps(receipt,indent=2)+'\n');torch.save(model.state_dict(),out/'teacher.pt')
 def val(r,k):return Fraction(sum(r['scores'][str(d)][k]['correct_cells'] for d in (8,16)),162)
 spec={'schema_version':1,'experiment_id':'WB-RLT-02','independent_unit':'disjoint extraction/evaluation board episodes conditional on one teacher','alpha':'0.05','scientific_min_effect':'0.08','target_effect':'0.15','measurement_resolution':'1/162','sham_quantile':'0.95','sham_confidence':'0.95','planned_comparisons':1,'confirm_units_planned':128,'pilot_from_development_only':True,'heldout_sealed':False,'units_independent':True,'pilot':[{'unit_id':str(r['root']),'paired_effect':str(val(r,'causal')-val(r,'passive')),'sham_effects':[str(val(r,'sham1')-val(r,'sham2'))]} for r in rows]};(out/'pilot.json').write_text(json.dumps(spec,indent=2)+'\n');print(json.dumps(summary,indent=1),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--roots',type=int,default=64);p.add_argument('--boards',type=int,default=96);p.add_argument('--steps',type=int,default=1600);p.add_argument('--out',type=Path,default=Path('.'));a=p.parse_args();run(a.roots,a.boards,a.steps,a.out)
