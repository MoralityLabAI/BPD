"""WB-RLT-03 development only: regime-balanced training, dose-matched state queries."""
from base import *
from collections import Counter
from preflight import preflight
DOSES=(1,2,4,8,16)
MASTER=261205030

def phase(s,d):
 return 'peer' if proposal(s,(1,0,0)).any() else ('hidden' if d.any() else 'idle')
def eligible(s,sol):
 return np.flatnonzero(((s.sum(-1)>1)[:,None]&(np.arange(1,10)[None,:]!=sol[:,None])).ravel())
def construct(s,sol,k,rng,structured=False):
 el=eligible(s,sol)
 if len(el)<k:return None
 core=[]
 if structured:
  if rng.random()<.35:
   ed=np.flatnonzero(proposal(s,(1,0,0)).ravel())
   if 0<len(ed)<=k and np.isin(ed,el).all():core=ed.tolist()
  if not core:
   for i in rng.permutation(81):
    if s[i].sum()<=1:continue
    j=sol[i]-1;u=U[rng.choice(M[i])];other=u[(u!=i)&s[u,j]];ids=other*9+j
    if 0<len(ids)<=k and np.isin(ids,el).all():core=ids.tolist();break
 ids=np.concatenate([np.asarray(core,dtype=int),rng.choice(np.setdiff1d(el,core),k-len(core),replace=False)])
 v=s.copy();v.ravel()[ids]^=True
 assert np.count_nonzero(v!=s)==k and v[np.arange(81),sol-1].all()
 return v

def digest(s):return hashlib.sha256(np.asarray(s,dtype=np.uint8).tobytes()).hexdigest()
def pack(s):return np.packbits(s).tolist()
def train_balanced(seed,boards,steps):
 rng=np.random.default_rng(np.random.SeedSequence([MASTER,0,seed]));torch.manual_seed(MASTER+seed);model=Teacher();xs=[];ys=[];ps=[];hashes=[];coverage=Counter()
 def add(v):
  st=stats(v);d=proposal(v,GOLD,st);p=phase(v,d);coverage[p]+=1
  x=features(v,st).reshape(-1,13);y=d.ravel();keep=(x[:,0]>0)&(x[:,9]>0);xs.append(x[keep]);ys.append(y[keep]);ps.append(np.full(keep.sum(),('peer','hidden','idle').index(p),np.int8))
 for _ in range(boards):
  g,sol,s=puzzle(rng,int(rng.integers(27,35)));hashes.append(digest(g))
  for t in range(24):
   d=proposal(s,GOLD);add(s)
   if t%3==1 and d.any():
    v=construct(s,sol,int(rng.choice(DOSES)),rng,True)
    if v is not None:add(v)
   if not d.any():break
   s=s&~d
 x=torch.from_numpy(np.concatenate(xs));y=torch.from_numpy(np.concatenate(ys)).float();p=torch.from_numpy(np.concatenate(ps));groups=[];counts={}
 for j,name in enumerate(('peer','hidden','idle')):
  for l in (0,1):
   ii=torch.where((p==j)&(y==l))[0];counts[f'{name}_{l}']=len(ii)
   if len(ii):groups.append((ii,384 if j==1 else 256))
 assert counts['hidden_1']>0 and counts['hidden_0']>0
 opt=torch.optim.AdamW(model.parameters(),lr=.003);gen=torch.Generator().manual_seed(MASTER+100+seed)
 for t in range(steps):
  ii=torch.cat([g[torch.randint(len(g),(n,),generator=gen)] for g,n in groups]);opt.zero_grad();loss=nn.functional.binary_cross_entropy_with_logits(model(x[ii]),y[ii]);loss.backward();opt.step()
 return model.eval(),{'seed':seed,'boards':boards,'steps':steps,'phase_states':dict(coverage),'eligible_examples':counts,'last_loss':float(loss.detach()),'parameters':sum(p.numel() for p in model.parameters()),'training_board_sha256':hashes}

def posterior(s,y):
 st=stats(s);loss=np.array([np.count_nonzero(proposal(s,r,st)!=y) for r in RULES]);return [r for r,l in zip(RULES,loss) if l==loss.min()]
def disagreement(states,hyp):
 st=stats(states);p=np.stack([proposal(states,r,st) for r in hyp]).mean(0);return (p*(1-p)).sum((-2,-1))
def fit(s,y,v,model):
 yl=model.delete(v);r,l,t=choose(np.stack([s,v]),np.stack([y,yl]));return {'rule':list(r),'errors':l,'ties':t,'dose':int((v!=s).sum()),'mask':pack(v),'label':pack(yl)}
def fidelity(model,sol,s):
 counts=Counter();exact=Counter();corrupt=0
 for _ in range(24):
  d=proposal(s,GOLD);p=phase(s,d);pred=model.delete(s);counts[p]+=1;exact[p]+=int(np.array_equal(pred,d));corrupt+=int(pred[np.arange(81),sol-1].sum())
  if not d.any():break
  s=s&~d
 return {'states':dict(counts),'exact':dict(exact),'true_deletions':corrupt}
def episode(model,seed,root):
 rng=np.random.default_rng(np.random.SeedSequence([MASTER,1,seed,root]));eg,sol,s=puzzle(rng,34);trajectory=[s.copy()]
 for _ in range(23):trajectory.append(trajectory[-1]&~proposal(trajectory[-1],GOLD))
 bi=int(rng.integers(0,6));base=trajectory[bi];y=model.delete(base);hyp=posterior(base,y);pd=disagreement(np.stack(trajectory),hyp)
 variants={'passive':trajectory[int(np.argmax(pd))]};acq={};failed=[]
 for k in DOSES:
  pool=[construct(base,sol,k,rng,i>=12) for i in range(24)]
  if any(v is None for v in pool):failed.append(k);pool=[base.copy() for _ in range(24)]
  a=np.stack(pool);dis=disagreement(a,hyp);idx=int(np.argmax(dis));sh1,sh2=rng.choice(24,2,replace=False);u=int(rng.integers(0,12));st=int(rng.integers(12,24));keys={'target':idx,'sham1':int(sh1),'sham2':int(sh2),'uniform':u,'structured':st}
  for tag,i in keys.items():variants[f'{tag}_{k}']=a[i]
  acq[str(k)]={'max':float(dis.max()),'uniform_max':float(dis[:12].max()),'structured_max':float(dis[12:].max()),'selected':keys,'scores':dis.tolist(),'unique_candidates':len({digest(v) for v in a}),'candidate_masks':[pack(v) for v in a]}
 fits={k:fit(base,y,v,model) for k,v in variants.items()};g,truth,init=puzzle(rng,32)
 return {'seed':seed,'root':root,'base_index':bi,'extraction_givens':eg.tolist(),'extraction_solution':sol.tolist(),'base':pack(base),'base_label':pack(y),'base_hypotheses':[list(r) for r in hyp],'passive_disagreement':float(pd.max()),'passive_index':int(np.argmax(pd)),'acquisition':acq,'dose_failures':failed,'fit':fits,'givens':g.tolist(),'solution':truth.tolist(),'fidelity':fidelity(model,truth,init),'scores':score(model,g,truth,init,{k:tuple(v['rule']) for k,v in fits.items()})}
def value(r,a):return Fraction(sum(r['scores'][str(d)][a]['correct_cells'] for d in (8,16)),162)
def analyze(rows,fits,out):
 seeds=sorted({r['seed'] for r in rows});n=len(rows);summary={}
 for a in rows[0]['scores']['16']:
  summary[a]={'depth16_solved':sum(r['scores']['16'][a]['solved'] for r in rows),'depth16_cells':float(np.mean([r['scores']['16'][a]['correct_cells'] for r in rows])),'primary_score':float(sum(value(r,a) for r in rows)/n),'true_candidate_losses':sum(81-r['scores'][str(d)][a]['retained'] for r in rows for d in DEPTHS)}
 effects={};specs={}
 for k in DOSES:
  a=f'target_{k}';b='passive';s1=f'sham1_{k}';s2=f'sham2_{k}'
  roots=[{'unit_id':str(seed),'paired_effect':str(sum(value(r,a)-value(r,b) for r in rows if r['seed']==seed)/sum(r['seed']==seed for r in rows)),'sham_effects':[str(sum(value(r,s1)-value(r,s2) for r in rows if r['seed']==seed)/sum(r['seed']==seed for r in rows))]} for seed in seeds]
  effects[str(k)]={'gain_pp':100*(summary[a]['primary_score']-summary[b]['primary_score']),'vs_sham1_pp':100*(summary[a]['primary_score']-summary[s1]['primary_score']),'reachable':sum(r['acquisition'][str(k)]['max']>0 for r in rows),'uniform_reachable':sum(r['acquisition'][str(k)]['uniform_max']>0 for r in rows),'structured_reachable':sum(r['acquisition'][str(k)]['structured_max']>0 for r in rows),'dose_failures':sum(k in r['dose_failures'] for r in rows),'model_effects':roots,'target_rules':dict(Counter(str(r['fit'][a]['rule']) for r in rows))}
  spec={'schema_version':1,'experiment_id':f'WB-RLT-03-dose{k}','independent_unit':'independently trained teacher with disjoint board episodes','alpha':'0.05','scientific_min_effect':'0.08','target_effect':'0.15','measurement_resolution':str(Fraction(1,162*sum(r['seed']==seeds[0] for r in rows))),'sham_quantile':'0.95','sham_confidence':'0.95','planned_comparisons':5,'confirm_units_planned':128,'pilot_from_development_only':True,'heldout_sealed':False,'units_independent':True,'pilot':roots};specs[str(k)]={'spec':spec,'result':preflight(spec)}
 c=Counter();e=Counter()
 for r in rows:c.update(r['fidelity']['states']);e.update(r['fidelity']['exact'])
 receipt={'evidence':'development only; engineered recurrent MLP; state-query, privileged grammar and gold-safe edits; no native activations','teacher_count':len(seeds),'episodes':n,'training':fits,'summary':summary,'effects':effects,'passive_reachable':sum(r['passive_disagreement']>0 for r in rows),'fidelity':{'states':dict(c),'exact':dict(e),'true_deletions':sum(r['fidelity']['true_deletions'] for r in rows)},'preflight':specs};(out/'summary.json').write_text(json.dumps(receipt,indent=2)+'\n');(out/'rows.json').write_text(json.dumps(rows,separators=(',',':'))+'\n');print(json.dumps(receipt,indent=2),flush=True)
def main():
 p=argparse.ArgumentParser();p.add_argument('--models',type=int,default=4);p.add_argument('--episodes',type=int,default=16);p.add_argument('--boards',type=int,default=96);p.add_argument('--steps',type=int,default=1600);p.add_argument('--out',type=Path,default=Path('run'));args=p.parse_args();out=args.out;out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2);rows=[];fits=[]
 for seed in range(args.models):
  model,t=train_balanced(seed,args.boards,args.steps);torch.save(model.state_dict(),out/f'teacher_{seed}.pt');fits.append(t);print('trained',seed,t['phase_states'],t['last_loss'],flush=True)
  for root in range(args.episodes):rows.append(episode(model,seed,root))
  (out/f'partial_{seed}.json').write_text(json.dumps({'training':t,'rows':[r for r in rows if r['seed']==seed]},separators=(',',':'))+'\n');print('scored',seed,flush=True)
 analyze(rows,fits,out)
if __name__=='__main__':main()
