"""04B: post-pilot exact finite teaching set + fresh development checkpoint test."""
from wb04 import *
from itertools import combinations

def find_teaching_set(pool):
 a=predictions(pool);sig=np.packbits(a.reshape(len(R),len(pool),-1),axis=-1);ii,jj=np.triu_indices(len(R),1);sep=(sig[ii]!=sig[jj]).any(-1).T
 assert not sep.all(1).any()
 pairs=[(i,j) for i,j in combinations(range(len(pool)),2) if (sep[i]|sep[j]).all()]
 assert pairs
 return pairs,sep

def main():
 torch.set_num_threads(2);out=Path('run');rng=np.random.default_rng(np.random.SeedSequence([MASTER04,3]));pool,meta=witnesses(rng);pairs,sep=find_teaching_set(pool);indices=list(pairs[0]);probes=pool[indices];pred=predictions(probes);sig=np.packbits(pred.reshape(len(R),-1),axis=-1);assert len(np.unique(sig,axis=0))==len(R)
 # A one-query lower bound for GOLD specifically:
 # If full peer elimination is active, every sequential full-peer rule, whatever hidden mask, agrees.
 # If it is inactive, hidden-only rule (0,7,0) agrees. Both alternatives are canonical.
 # Verify witness cases too; this finite check is not itself the universal proof.
 gi=R.index(GOLD);assert all(any(i!=gi and np.array_equal(predictions(pool[j:j+1])[i],predictions(pool[j:j+1])[gi]) for i in range(len(R))) for j in range(len(pool)))
 old=json.loads((out/'rows.json').read_text());seen=set(json.loads((out/'prior_board_hashes.json').read_text()));seen.update(digest(g) for g in json.loads((out/'calibration.json').read_text())['boards']);seen.update(digest(r[k]) for r in old for k in ['givens','extraction_givens']);fits=[];rows=[]
 for seed in range(4):
  m=Teacher();m.load_state_dict(torch.load(out/f'teacher_{seed}.pt',weights_only=True));m.eval();y=m.delete(probes);h,e=posterior_ids(pred,y);fit={'teacher':seed,'label_masks':[pack(v) for v in y],'hypotheses':h.tolist(),'errors':e,'rule':list(R[h[0]]),'exact_gold':bool(e==0 and h.tolist()==[gi])};fits.append(fit)
  for root in range(16):
   r=np.random.default_rng(np.random.SeedSequence([MASTER04,4,seed,root]));g,sol,s=puzzle(r,32);hh=digest(g);assert hh not in seen;seen.add(hh);assert solve(g)==[sol.tolist()];z=score(m,g,sol,s,{'compiled':R[h[0]]});rows.append({'seed':seed,'root':root,'givens':g.tolist(),'solution':sol.tolist(),'scores':z})
 exact_states=sum(r['scores'][str(d)]['compiled']['mask']==r['scores'][str(d)]['teacher']['mask'] for r in rows for d in DEPTHS)
 result={'evidence':'post-pilot grammar-only probe design; fresh development puzzles; same four checkpoints; no latent intervention or confirmation','rules':R,'candidate_pairs':len(R)*(len(R)-1)//2,'single_max_pairs_distinguished':int(sep.sum(1).max()),'full_separating_pairs':pairs,'selected_indices':indices,'selected_masks':[pack(v) for v in probes],'selected_designs':[meta[i] for i in indices],'all_probe_masks':[pack(v) for v in pool],'all_probe_designs':meta,'signatures':[v.tolist() for v in sig],'teacher_fits':fits,'teacher_queries_per_checkpoint':2,'compiled_solved16':sum(r['scores']['16']['compiled']['solved'] for r in rows),'teacher_solved16':sum(r['scores']['16']['teacher']['solved'] for r in rows),'matched_teacher_masks':exact_states,'recorded_teacher_masks':len(rows)*len(DEPTHS),'distinct_puzzle_hashes_including_earlier':len(seen),'rows':rows};(out/'teaching_set.json').write_text(json.dumps(result,separators=(',',':'))+'\n');print(json.dumps({k:v for k,v in result.items() if k not in ['rows','rules','selected_masks','selected_designs','all_probe_masks','all_probe_designs','signatures','teacher_fits']},indent=2));print('exact fits:',[f['exact_gold'] for f in fits])
if __name__=='__main__':main()
