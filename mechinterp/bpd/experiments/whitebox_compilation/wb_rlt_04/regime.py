"""03B: exploratory regime-completion query acquisition. Variable dose, no causal superiority claim."""
from experiment import *
BUDGETS=(2,4,8)
def close_peer(s):
 v=s.copy()
 for _ in range(81):
  d=proposal(v,(1,0,0))
  if not d.any():return v
  v &= ~d
 raise AssertionError('peer closure did not converge')
def choose_many(states,labels):
 st=stats(states);loss=np.array([np.count_nonzero(proposal(states,r,st)!=labels) for r in RULES]);return RULES[int(np.argmin(loss))], [r for r,l in zip(RULES,loss) if l==loss.min()],int(loss.min())
def state_pool(base,sol,rng):
 c=close_peer(base);pool=[c]
 for _ in range(23):
  el=eligible(c,sol)
  if not len(el):v=c.copy()
  else:
   k=min(int(rng.choice([1,2,4,8,16])),len(el));v=construct(c,sol,k,rng,True);v=close_peer(v)
  assert v[np.arange(81),sol-1].all() and not proposal(v,(1,0,0)).any()
  pool.append(v)
 return np.stack(pool)
def acquire(m,base,y,pool,rng,active):
 ss=[base];ys=[y];available=list(range(len(pool)));receipt={};history=[]
 for t in range(2,9):
  _,hyp,_=choose_many(np.stack(ss),np.stack(ys));ds=disagreement(pool[available],hyp);idx=available.pop(int(np.argmax(ds)) if active else int(rng.integers(len(available))));v=pool[idx];label=m.delete(v);ss.append(v);ys.append(label);rule,hyp,err=choose_many(np.stack(ss),np.stack(ys));history.append({'index':idx,'dose':int((v!=base).sum()),'disagreement':float(ds.max()),'label':pack(label),'posterior_size':len(hyp),'gold_survives':GOLD in hyp,'rule':list(rule),'error':err})
  if t in BUDGETS:receipt[str(t)]=history[-1].copy()
 return receipt,history

def main():
 torch.set_num_threads(2);out=Path('run');rows=[]
 for seed in range(4):
  m=Teacher();m.load_state_dict(torch.load(out/f'teacher_{seed}.pt',weights_only=True));m.eval()
  for root in range(16):
   rng=np.random.default_rng(np.random.SeedSequence([MASTER,2,seed,root]));eg,sol,s=puzzle(rng,34);traj=[s.copy()]
   for _ in range(23):traj.append(traj[-1]&~proposal(traj[-1],GOLD))
   bi=int(rng.integers(0,6));base=traj[bi];y=m.delete(base);natural=np.stack(traj);edited=state_pool(base,sol,rng);pools={'passive':natural,'closure_active':edited,'closure_random':edited};fits={};hist={};rules={}
   for a,pool in pools.items():
    f,h=acquire(m,base,y,pool,rng,a!='closure_random');fits[a]=f;hist[a]=h
    for q,v in f.items():rules[f'{a}_{q}']=tuple(v['rule'])
   g,truth,init=puzzle(rng,32);rows.append({'seed':seed,'root':root,'extraction_givens':eg.tolist(),'extraction_solution':sol.tolist(),'base_index':bi,'base':pack(base),'base_label':pack(y),'natural_pool':[pack(v) for v in natural],'closure_pool':[pack(v) for v in edited],'fits':fits,'histories':hist,'givens':g.tolist(),'solution':truth.tolist(),'scores':score(m,g,truth,init,rules)})
 summary={}
 for a in ['passive','closure_active','closure_random']:
  for q in BUDGETS:
   k=f'{a}_{q}';summary[k]={'solved16':sum(r['scores']['16'][k]['solved'] for r in rows),'primary_score':float(sum(value(r,k) for r in rows)/len(rows)),'exact_gold_rule':sum(tuple(r['fits'][a][str(q)]['rule'])==GOLD for r in rows),'gold_survives':sum(r['fits'][a][str(q)]['gold_survives'] for r in rows),'mean_posterior_size':float(np.mean([r['fits'][a][str(q)]['posterior_size'] for r in rows])),'mean_selected_dose':float(np.mean([x['dose'] for r in rows for x in r['histories'][a][:q-1]]))}
 result={'evidence':'exploratory, reused four teacher checkpoints, new board episodes; variable dose and same-pool random control not dose matched; no confirmation','n_episodes':len(rows),'n_teachers':4,'summary':summary,'teacher_solved16':sum(r['scores']['16']['teacher']['solved'] for r in rows),'gold_solved16':sum(r['scores']['16']['gold']['solved'] for r in rows),'hidden_pool_reachable':sum(any(phase(v,proposal(v,GOLD))=='hidden' for v in [np.unpackbits(np.array(p,np.uint8),count=729).reshape(81,9).astype(bool) for p in r['closure_pool']]) for r in rows),'rows':rows};(out/'regime.json').write_text(json.dumps(result,separators=(',',':'))+'\n');print(json.dumps({k:v for k,v in result.items() if k!='rows'},indent=2))
if __name__=='__main__':main()
