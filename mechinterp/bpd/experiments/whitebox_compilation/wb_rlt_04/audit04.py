"""Replay all selection, label and deployment receipts; validate disjoint puzzle populations."""
from wb04 import *
from collections import Counter

def unpack(v):return np.unpackbits(np.array(v,np.uint8),count=729).reshape(81,9).astype(bool)
def main():
 torch.set_num_threads(2);out=Path('run');seen=set(json.loads((out/'prior_board_hashes.json').read_text()));counts=Counter();rows=json.loads((out/'rows.json').read_text());c=json.loads((out/'calibration.json').read_text());boards,cost=calibration();assert boards==c['boards'] and np.array_equal(cost,np.array(c['cost']));assert c['rules']==[list(r) for r in R]
 for g in boards:
  h=digest(g);assert h not in seen;seen.add(h);assert len(solve(g))==1;counts['calibration_boards']+=1
 models={}
 for r in rows:
  seed,root=r['seed'],r['root'];g,sol,eg,es=map(np.array,(r['givens'],r['solution'],r['extraction_givens'],r['extraction_solution']))
  for b,t in [(g,sol),(eg,es)]:
   h=digest(b);assert h not in seen;seen.add(h);assert solve(b)==[t.tolist()];counts['new_unique_puzzles']+=1
  if seed not in models:
   m=Teacher();m.load_state_dict(torch.load(out/f'teacher_{seed}.pt',weights_only=True));models[seed]=m.eval()
  m=models[seed];p=np.stack([unpack(v) for v in r['pool']]);assert np.array_equal(p[0],initial(eg));assert all(np.array_equal(v,u&~proposal(u,GOLD)) for u,v in zip(p[:23],p[1:24]));assert p[:24,np.arange(81),es-1].all()
  for v,meta in zip(p[24:],r['witness_design']):
   t=np.array(meta['completion'])-1;assert (np.sort(t[U],axis=-1)==np.arange(9)).all();x=np.ones((81,9),bool)
   for u,d in meta['hidden_ops']:
    cells=U[u];x[cells[t[cells]!=d],d]=False
   for i in meta['singletons']:x[i]=False;x[i,t[i]]=True
   assert np.array_equal(v,x) and v[np.arange(81),t].all()
  counts['pool_states']+=len(p);pred=predictions(p);bp=pred[:,r['base_index']];y=m.delete(p[r['base_index']]);assert np.array_equal(y,unpack(r['base_label']));rules={}
  for ai,a in enumerate(ARMS):
   f,h=acquire(p,pred,bp,y,m,cost,a,np.random.default_rng(np.random.SeedSequence([MASTER04,2,seed,root,ai])));assert f==r['fits'][a] and h==r['histories'][a];counts['acquisition_labels']+=len(h)
   for q,v in f.items():rules[f'{a}_{q}']=tuple(v['rule']);rules[f'{a}_{q}_lex']=tuple(v['lex_rule'])
  z=score_unique(m,g,sol,initial(g),rules);assert z==r['scores'];counts['arm_depth_outputs']+=sum(len(a) for a in z.values())
  labs=m.delete(p);assert np.array_equal(labs,np.stack([unpack(v) for v in r['diagnostics']['all_pool_labels']]));ex=np.all(labs==pred[R.index(GOLD)],axis=(1,2));assert int(ex[:24].sum())==r['diagnostics']['natural_exact'] and int(ex[24:].sum())==r['diagnostics']['witness_exact'];counts['post_selection_diagnostic_labels']+=len(p)
 assert summarize(rows)==json.loads((out/'summary.json').read_text());res={'status':'PASS','counts':dict(counts),'distinct_puzzle_hashes_including_640_prior':len(seen),'scope':'same-host checkpoint and acquisition replay; no teacher retraining or confirmation'};(out/'audit.json').write_text(json.dumps(res,indent=2)+'\n');print(json.dumps(res,indent=2))
if __name__=='__main__':main()
