"""RG-04: fresh graph-spectrum development; no native or confirmation data."""
import hashlib,json,math,platform,sys
from pathlib import Path
import numpy as np
import torch as t
from torch import nn
from torch.nn import functional as F
N,D,R,T=8,32,4,9
ARMS=('graph_low','graph_high','rot0','rot1','rot2','aligned_random','dct_low','dct_high','pos_random')
def dump(p,x):Path(p).write_text(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n')
def codes(g):return (g*t.tensor([8**i for i in range(8)])).sum(-1).tolist()
def hop(g,s):return g.gather(1,s[:,None])[:,0]
def lst(x):return x.detach().cpu().tolist()
class Core(nn.Module):
 def __init__(self):
  super().__init__();self.src=nn.Embedding(N,D);self.dst=nn.Embedding(N,D);self.edge=nn.Parameter(t.zeros(D));self.query=nn.Parameter(t.zeros(D));self.inject=nn.LayerNorm(D);self.ln=nn.LayerNorm(D);self.qkv=nn.Linear(D,3*D);self.out=nn.Linear(D,D);self.ff=nn.Sequential(nn.LayerNorm(D),nn.Linear(D,2*D),nn.GELU(),nn.Linear(2*D,D));self.head=nn.Sequential(nn.LayerNorm(D),nn.Linear(D,N))
 def embed(self,g,s,o):return t.cat((self.src(o)+self.dst(g.gather(1,o))+self.edge,(self.src(s)+self.query)[:,None]),1)
 def step(self,h,e):
  x=self.inject(h)+e;b,n,d=x.shape;q,k,v=self.qkv(self.ln(x)).view(b,n,3,4,8).permute(2,0,3,1,4);x=x+self.out(F.scaled_dot_product_attention(q,k,v).transpose(1,2).reshape(b,n,d));return x+self.ff(x)
 def trace(self,g,s,o):
  e=self.embed(g,s,o);h=self.step(t.zeros_like(e),e);h2=self.step(h,e);return e,[h,h2],t.stack((self.head(h[:,-1]),self.head(h2[:,-1])))
 def resume(self,h,e,r):return self.head((self.step(h,e) if r==1 else h)[:,-1])
def fit(seed):
 t.manual_seed(seed);rng=t.Generator().manual_seed(seed+100000);m=Core();opt=t.optim.AdamW(m.parameters(),lr=.003);seen=set();losses=[]
 for i in range(1600):
  g=t.randint(8,(64,8),generator=rng);s=t.randint(8,(64,),generator=rng);y=hop(g,s);seen.update(codes(g));_,_,z=m.trace(g,s,t.arange(8).expand(64,8));loss=F.cross_entropy(z[0],y)+F.cross_entropy(z[1],hop(g,y));opt.zero_grad();loss.backward();t.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
  if i>=1550:losses.append(float(loss.detach()))
 h=hashlib.sha256()
 for k,v in sorted(m.state_dict().items()):h.update(k.encode());h.update(v.detach().contiguous().numpy().tobytes())
 return m.eval(),seen,dict(seed=seed,parameters=sum(p.numel() for p in m.parameters()),train_graphs=len(seen),last50_loss=float(np.mean(losses)),state_sha256=h.hexdigest())
def worlds(seen):
 rng=t.Generator().manual_seed(2612120401);used=set(seen);rows=[];reject=0
 while len(rows)<128:
  g=t.randint(8,(8,),generator=rng);s=int(t.randint(8,(),generator=rng));y=int(g[g[s]]);gc=codes(g)
  if gc in used:reject+=1;continue
  gd=None
  for j in range(8):
   for a in range(8):
    if a==int(g[j]):continue
    c=g.clone();c[j]=a
    if int(c[c[s]])!=y and codes(c) not in used:gd=c;break
   if gd is not None:break
  if gd is None:reject+=1;continue
  used.update((gc,codes(gd)));rows.append(dict(root=len(rows),g=lst(g),gd=lst(gd),s=s,y=y,yd=int(gd[gd[s]]),o=lst(t.randperm(8,generator=rng))))
 return rows,reject
def qr(n,k,seed):return t.linalg.qr(t.randn(n,k,generator=t.Generator().manual_seed(seed),dtype=t.float64)).Q
def bases(g,s):
 a=t.zeros(9,9,dtype=t.float64)
 for i,j in enumerate(g):
  if i!=j:a[i,j]=a[j,i]=1
 a[8,s]=a[s,8]=1;lam,v=t.linalg.eigh(t.diag(a.sum(1))-a);low=v[:,:4].T;high=v[:,-4:].T;out={'graph_low':low,'graph_high':high};dc=t.ones(8,1,dtype=t.float64)/math.sqrt(8);b=t.linalg.qr(t.cat((dc,t.eye(8,dtype=t.float64)[:,:7]),1)).Q[:,1:]
 for i in range(3):
  u=t.eye(9,dtype=t.float64);u[:8,:8]=dc@dc.T+b@qr(7,7,8400+i)@b.T;t.testing.assert_close(u@u.T,t.eye(9,dtype=u.dtype),atol=1e-10,rtol=1e-10);t.testing.assert_close(u[-1],t.eye(9,dtype=u.dtype)[-1]);t.testing.assert_close(u@t.ones(9,dtype=u.dtype),t.ones(9,dtype=u.dtype));out['rot'+str(i)]=low@u.T
 k=t.arange(9,dtype=t.float64)[:,None];j=t.arange(9,dtype=t.float64)[None,:];q=math.sqrt(2/9)*t.cos(math.pi*k*(j+.5)/9);q[0]/=math.sqrt(2);out.update(aligned_random=qr(9,4,8500).T,dct_low=q[:4],dct_high=q[-4:],pos_random=qr(9,4,8501).T);return out,[float(lam[4]-lam[3]),float(lam[5]-lam[4])]
def positional(a):return a.startswith('dct') or a=='pos_random'
def panel(rows):
 data={k:[] for k in ('g','gd','s','y','yd','o')};b={k:[] for k in ARMS};gaps=[]
 for row in rows:
  q,gap=bases(row['g'],row['s']);gaps.append(gap)
  for o in (list(range(8)),row['o']):
   for k in data:data[k].append(o if k=='o' else row[k])
   for k in b:b[k].append(q[k] if positional(k) else q[k][:,o+[8]])
 b={k:t.stack(v) for k,v in b.items()}
 for q in b.values():t.testing.assert_close(q@q.transpose(1,2),t.eye(4,dtype=q.dtype).expand(len(q),4,4),atol=1e-10,rtol=1e-10)
 return [t.tensor(v) for v in data.values()],b,gaps
def margin(z,y,yd):return z.gather(1,yd[:,None])[:,0]-z.gather(1,y[:,None])[:,0]
@t.no_grad()
def evaluate(m,data,b):
 g,gd,s,y,yd,o=data;e,hs,h=m.trace(g,s,o);ed,hds,d=m.trace(gd,s,o);z=h[-1];zd=d[-1];p=z.argmax(1);clean=p==y;eligible=p!=yd;ce=clean&eligible;cm=margin(z,y,yd);loops=[]
 for v in (z,zd):t.testing.assert_close(v[::2],v[1::2],atol=2e-5,rtol=2e-5)
 for r,(x,xd) in enumerate(zip(hs,hds),1):
  t.testing.assert_close(m.resume(x,e,r),z);t.testing.assert_close(m.resume(xd,ed,r),zd);radius=x.double().flatten(1).norm(dim=1);full=m.resume(xd,e,r);arms={}
  for a,q in b.items():
   d=q.transpose(1,2)@(q@(xd.double()-x.double()));norm=d.flatten(1).norm(dim=1);ok=(norm>1e-10)&(radius>1e-10);delta=d*(.35*radius/norm.clamp_min(1e-10))[:,None,None];xp=t.where(ok[:,None,None],x+delta.float(),x);actual=(xp.double()-x.double()).flatten(1).norm(dim=1);t.testing.assert_close(actual[ok],(.35*radius)[ok],atol=1e-5,rtol=2e-5);t.testing.assert_close(m.resume(x+0*delta.float(),e,r),z);pred=m.resume(xp,e,r);top=pred.argmax(1);score=t.where(ok,t.tanh((margin(pred,y,yd)-cm)/4),0.)
   if not positional(a):t.testing.assert_close(pred[::2],pred[1::2],atol=5e-5,rtol=5e-5)
   arms[a]=dict(score=lst(score),logits=lst(pred),switch=lst((eligible&ok&(top==yd)).int()),clean_switch=lst((ce&ok&(top==yd)).int()),recovery=lst((~clean&ok&(top==y)).int()),corruption=lst((clean&(top!=y)).int()),delivered=lst(ok.int()),dose=lst(actual/radius),radius_ratio=lst(xp.double().flatten(1).norm(dim=1)/radius),state_energy=lst((q@x.double()).square().sum((1,2))/radius.square()),direction_energy=lst(norm.square()/(xd.double()-x.double()).square().sum((1,2)).clamp_min(1e-20)))
  loops.append(dict(loop=r,full_donor_logits=lst(full),full_donor_clean_switch=lst((ce&(full.argmax(1)==yd)).int()),arms=arms))
 return dict(clean_logits=lst(z),donor_logits=lst(zd),clean=lst(clean.int()),donor_correct=lst((zd.argmax(1)==yd).int()),eligible=lst(eligible.int()),clean_eligible=lst(ce.int()),loops=loops)
def summarize(f):
 n=len(f['clean']);out=dict(clean=sum(f['clean'])/n,donor=sum(f['donor_correct'])/n,clean_eligible=sum(f['clean_eligible']),loops=[])
 for l in f['loops']:
  arms={}
  for a,r in l['arms'].items():
   x=np.array(r['score']).reshape(-1,2);z=np.array(r['logits']).reshape(-1,2,8);p=z.argmax(2);arms[a]=dict(score=float(x.mean()),order_score_gap=float(np.abs(x[:,0]-x[:,1]).mean()),max_order_logit_gap=float(np.abs(z[:,0]-z[:,1]).max()),order_top_disagreements=int((p[:,0]!=p[:,1]).sum()),failed=n-sum(r['delivered']),energy=float(np.mean(r['state_energy'])),direction_energy=float(np.mean(r['direction_energy'])),radius_min=min(r['radius_ratio']),radius_max=max(r['radius_ratio']),max_dose_error=float(np.max(np.abs(np.array(r['dose'])[np.array(r['delivered'],bool)]-.35),initial=0)),**{k:sum(r[k]) for k in ('switch','clean_switch','recovery','corruption')})
  out['loops'].append(dict(loop=l['loop'],full_donor_clean_switch=sum(l['full_donor_clean_switch']),arms=arms))
 return out
def main():
 out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True);t.set_num_threads(1);t.use_deterministic_algorithms(True);models=[];seen=set();meta=[]
 for seed in (7401,7402):
  m,s,f=fit(seed);models.append(m);seen.update(s);meta.append(f);print('fit',f,flush=True)
 rows,reject=worlds(seen);data,b,gaps=panel(rows);fits=[evaluate(m,data,b) for m in models];summ=[summarize(f) for f in fits];a=fits[0]['loops'][0]['arms'];score=lambda k:np.array(a[k]['score']).reshape(128,2).mean(1);effects=(score('graph_low')-score('rot0'))/2;shams=[(score('rot1')-score('rot0'))/2,(score('rot2')-score('rot0'))/2];spec=dict(schema_version=1,experiment_id='BPD-RG-04',independent_unit='fresh graph root conditional on fixed fit 7401 and controls',alpha='0.05',scientific_min_effect='0.08',target_effect='0.25',measurement_resolution='0.000001',sham_quantile='0.95',sham_confidence='0.95',planned_comparisons=1,confirm_units_planned=128,pilot_from_development_only=True,heldout_sealed=False,units_independent=True,pilot=[dict(unit_id=f'rg04-{i:03}',paired_effect=str(float(effects[i])),sham_effects=[str(float(s[i])) for s in shams]) for i in range(128)]);gate=summ[0]['clean']>=.8 and summ[0]['donor']>=.8 and summ[0]['clean_eligible']>0 and summ[0]['loops'][0]['full_donor_clean_switch']>=.5*summ[0]['clean_eligible'];dump(out/'results.json',dict(evidence='synthetic trained development',source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),python=platform.python_version(),torch=str(t.__version__),numpy=np.__version__,train_union=len(seen),rejected_roots=reject,rows=rows,eigen_gaps=gaps,fit_meta=meta,fits=fits));dump(out/'power_input.json',spec);dump(out/'summary.json',dict(fit_meta=meta,train_union=len(seen),rejected_roots=reject,cutoff_ties=[sum(g[j]<1e-9 for g in gaps) for j in range(2)],fidelity_gate=gate,primary_mean=float(effects.mean()),summary=summ));print('primary',float(effects.mean()),'fidelity',gate,flush=True)
if __name__=='__main__':main()
