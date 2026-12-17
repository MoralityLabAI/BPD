"""Development-only deployment-weighted rule compilation."""
from regime import *
R=tuple(r for r in RULES if r[2]==0 or (r[0] and r[1]))
MASTER04=261205040
ARMS={'weighted':'mixed','entropy':'mixed','bitvar':'mixed','random1':'mixed','random2':'mixed','natural_entropy':'natural','witness_entropy':'witness'}
def predictions(pool):
 st=stats(pool);return np.stack([proposal(pool,r,st) for r in R])
def posterior_ids(pred,labels):
 loss=np.count_nonzero(pred!=labels[None],axis=(1,2,3));return np.flatnonzero(loss==loss.min()),int(loss.min())
def acquisition_scores(pred,hyp,cost,method):
 p=pred[hyp]
 if method=='bitvar':
  a=p.mean(0);return (a*(1-a)).sum(axis=(1,2))
 keys=np.packbits(p.reshape(len(hyp),p.shape[1],-1),axis=-1);out=[];w=cost[np.ix_(hyp,hyp)]
 for j in range(p.shape[1]):
  _,inv,cnt=np.unique(keys[:,j],axis=0,return_inverse=True,return_counts=True)
  if method=='entropy':
   a=cnt/len(hyp);out.append(float(-np.sum(a*np.log2(a))))
  elif method=='weighted':out.append(float((w*(inv[:,None]!=inv[None,:])).sum()/len(hyp)**2))
  else:raise ValueError(method)
 return np.array(out)
def medoid(hyp,cost):return int(hyp[np.argmin(cost[np.ix_(hyp,hyp)].mean(1))])
def calibration():
 rng=np.random.default_rng(np.random.SeedSequence([MASTER04,0]));boards=[];s=[]
 for _ in range(16):
  g,_,x=puzzle(rng,int(rng.integers(28,35)));boards.append(g.tolist());s.append(x)
 # No solution labels used to compute singleton-digit disagreements.
 x=np.stack(s);outputs=[]
 for r in R:
  v=x.copy();trace=[]
  for t in range(1,17):
   v &= ~proposal(v,r)
   if t in (8,16):trace.append(np.where(v.sum(-1)==1,v.argmax(-1)+1,0))
  outputs.append(np.stack(trace).ravel())
 a=np.stack(outputs);return boards,(a[:,None,:]!=a[None,:,:]).mean(-1)
def witnesses(rng):
 # Geometry-derived synthetic masks with compatible Latin Sudoku completion, independent of target puzzle solutions.
 masks=[];meta=[]
 for j in range(24):
  sol=np.array([(i//9*3+(i//9)//3+i%9)%9 for i in range(81)])
  sol=rng.permutation(9)[sol];s=np.ones((81,9),bool)
  if j<12:
   kind=j%6;axes=[kind] if kind<3 else [] if kind==3 else [0,1,2];ns=int(kind in (3,5))
  else:
   axes=list(rng.integers(0,3,size=int(rng.integers(2,9))));ns=int(rng.integers(0,4))
  ops=[]
  for ax in axes:
   unit=int(ax)*9+int(rng.integers(9));d=int(rng.integers(9));cells=U[unit];s[cells[sol[cells]!=d],d]=False;ops.append([unit,d])
  fixed=rng.choice(81,ns,replace=False).tolist()
  for i in fixed:s[i]=False;s[i,sol[i]]=True
  assert s[np.arange(81),sol].all();masks.append(s);meta.append({'completion':(sol+1).tolist(),'hidden_ops':ops,'singletons':fixed})
 return np.stack(masks),meta

def acquire(pool,pred,base_pred,y,model,cost,arm,rng):
 use=ARMS[arm];avail=list(range(48) if use=='mixed' else range(24) if use=='natural' else range(24,48));obs=[y];pp=[base_pred];hist=[];fits={}
 for q in range(2,9):
  hyp,_=posterior_ids(np.stack(pp,axis=1),np.stack(obs))
  if arm.startswith('random'):pos=int(rng.integers(len(avail)));acq=None
  else:
   method=arm if arm in ('weighted','bitvar') else 'entropy';a=acquisition_scores(pred[:,avail],hyp,cost,method);pos=int(np.argmax(a));acq=float(a[pos])
  idx=avail.pop(pos);v=pool[idx];label=model.delete(v);obs.append(label);pp.append(pred[:,idx]);h,e=posterior_ids(np.stack(pp,axis=1),np.stack(obs));choice=medoid(h,cost)
  record={'index':idx,'objective':acq,'label':pack(label),'hypotheses':h.tolist(),'fit_error':e,'rule':list(R[choice]),'lex_rule':list(R[h[0]]),'gold_survives':R.index(GOLD) in h,'teacher_gold_match':bool(np.array_equal(label,pred[R.index(GOLD),idx]))};hist.append(record)
  if q in BUDGETS:fits[str(q)]=record.copy()
 return fits,hist

def score_unique(model,g,sol,s,rules):
 u={r:f'r{i}' for i,r in enumerate(sorted(set(rules.values())))};z=score(model,g,sol,s,{v:k for k,v in u.items()})
 return {d:{'teacher':a['teacher'],'gold':a['gold'],**{k:a[u[r]] for k,r in rules.items()}} for d,a in z.items()}
def episode(model,seed,root,cost):
 rng=np.random.default_rng(np.random.SeedSequence([MASTER04,1,seed,root]));eg,es,s=puzzle(rng,34);traj=[s.copy()]
 for _ in range(23):traj.append(traj[-1]&~proposal(traj[-1],GOLD))
 bi=int(rng.integers(0,6));base=traj[bi];y=model.delete(base);w,meta=witnesses(rng);pool=np.concatenate([np.stack(traj),w]);pred=predictions(pool);bp=pred[:,bi];fits={};hist={};rules={}
 for ai,a in enumerate(ARMS):
  f,h=acquire(pool,pred,bp,y,model,cost,a,np.random.default_rng(np.random.SeedSequence([MASTER04,2,seed,root,ai])));fits[a]=f;hist[a]=h
  for q,v in f.items():rules[f'{a}_{q}']=tuple(v['rule']);rules[f'{a}_{q}_lex']=tuple(v['lex_rule'])
 g,sol,s=puzzle(rng,32);scores=score_unique(model,g,sol,s,rules)
 # Diagnostic labels collected after all decisions, excluded from acquisition.
 lab=model.delete(pool);exact=np.all(lab==pred[R.index(GOLD)],axis=(1,2));hp,_=posterior_ids(bp[:,None],y[None]);full,_=posterior_ids(pred,lab)
 return {'seed':seed,'root':root,'extraction_givens':eg.tolist(),'extraction_solution':es.tolist(),'base_index':bi,'base_label':pack(y),'pool':[pack(v) for v in pool],'witness_design':meta,'givens':g.tolist(),'solution':sol.tolist(),'fits':fits,'histories':hist,'scores':scores,'diagnostics':{'natural_exact':int(exact[:24].sum()),'witness_exact':int(exact[24:].sum()),'initial_hypotheses':hp.tolist(),'all_pool_hypotheses':full.tolist(),'all_pool_labels':[pack(v) for v in lab]}}
def summarize(rows):
 summary={}
 for k in rows[0]['scores']['16']:
  summary[k]={'solved16':sum(r['scores']['16'][k]['solved'] for r in rows),'primary_score':float(sum(value(r,k) for r in rows)/len(rows)),'true_candidate_losses':sum(81-r['scores'][str(d)][k]['retained'] for r in rows for d in DEPTHS)}
 for a in ARMS:
  for q in BUDGETS:
   k=f'{a}_{q}';f=[r['fits'][a][str(q)] for r in rows];summary[k].update({'exact_rule':sum(tuple(v['rule'])==GOLD for v in f),'gold_survives':sum(v['gold_survives'] for v in f),'posterior_size_mean':float(np.mean([len(v['hypotheses']) for v in f])),'witness_queries':sum(x['index']>=24 for r in rows for x in r['histories'][a][:q-1])})
 plans={}
 for q in BUDGETS:
  a,b=f'weighted_{q}',f'entropy_{q}';p=[]
  for s in range(4):
   rr=[r for r in rows if r['seed']==s];avg=lambda a,b:sum(value(r,a)-value(r,b) for r in rr)/len(rr);p.append({'unit_id':f'teacher-{s}','paired_effect':str(avg(a,b)),'sham_effects':[str(avg(f'random1_{q}',f'random2_{q}'))]})
  spec={'schema_version':1,'experiment_id':f'WB-RLT-04-q{q}','independent_unit':'four reused independent teacher trainings; new puzzle episodes nested within teacher','alpha':'0.05','scientific_min_effect':'0.08','target_effect':'0.15','measurement_resolution':'1/162','sham_quantile':'0.95','sham_confidence':'0.95','planned_comparisons':3,'confirm_units_planned':128,'pilot_from_development_only':True,'heldout_sealed':False,'units_independent':True,'pilot':p};plans[str(q)]={'input':spec,'result':preflight(spec)}
 return {'evidence':'development only; reused four teachers; variable dose, same-pool random diagnostics not physically dose matched; no confirmation','n_episodes':len(rows),'n_teachers':4,'canonical_rules':len(R),'primary':'weighted vs exact entropy at 2 queries, medoid decision; 4 and 8 secondary','summary':summary,'preflight':plans,'teacher_exact_natural':sum(r['diagnostics']['natural_exact'] for r in rows),'teacher_exact_witness':sum(r['diagnostics']['witness_exact'] for r in rows),'all_pool_exact_identification':sum(r['diagnostics']['all_pool_hypotheses']==[R.index(GOLD)] for r in rows)}
def main():
 torch.set_num_threads(2);out=Path('run');boards,cost=calibration();(out/'calibration.json').write_text(json.dumps({'boards':boards,'rules':R,'cost':cost.tolist()},separators=(',',':'))+'\n');rows=[]
 for seed in range(4):
  m=Teacher();m.load_state_dict(torch.load(out/f'teacher_{seed}.pt',weights_only=True));m.eval()
  for root in range(16):rows.append(episode(m,seed,root,cost))
  print('completed teacher',seed,flush=True)
 (out/'rows.json').write_text(json.dumps(rows,separators=(',',':'))+'\n');result=summarize(rows);(out/'summary.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='preflight'},indent=2),flush=True)
if __name__=='__main__':main()
