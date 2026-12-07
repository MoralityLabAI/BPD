"""Combine frozen per-model outcomes; independent units are training seeds."""
import json,hashlib
from fractions import Fraction
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;C=json.loads((HERE/'protocol.json').read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
SH=['sham%d'%j for j in range(C['shams'])];PRIMARY=['route_mass','next_mass','head','graph_only','blind','sham_mean','fixed','random']
def main():
 runs=[json.loads((HERE/f'run_{s}.json').read_text()) for s in C['seeds']];rows=[x for r in runs for x in r['results']];bits=[x for r in runs for x in r['paired']];allg=set();allt=set();old=set()
 for phase in (2,3,4,5):
  for p in (HERE.parent/f'bpd_phase_0{phase}').rglob('*.npz'):
   with np.load(p) as a:
    for k in ('ids','fit_ids','dev_ids'):
     if k in a:old.update(a[k].tolist())
 trains={s:set(np.load(HERE/f'train_ids_{s}.npy').tolist()) for s in C['seeds']};allt=set.union(*trains.values());overlaps=[];affected=set()
 for s in C['seeds']:
  with np.load(HERE/f'trace_{s}.npz') as a:groups=[set(a[f'ids_{i}'].tolist()) for i in range(4)]
  for i,g in enumerate(groups):
   assert not g&(allg|old|trains[s]);allg.update(g)
   hits=g&allt
   if hits:
    overlaps.append({'seed':s,'split':['bank','fit','iid_readout','shift_readout'][i],'count':len(hits),'ids':sorted(hits),'other_training_seeds':sorted(t for t,v in trains.items() if v&hits)});affected.add(s)
   if i>=2:assert not hits
 res={'protocol_sha256':sha(HERE/'protocol.json'),'models':[{k:v for k,v in r.items() if k not in ('results','paired')} for r in runs],'results':rows,'summary':{},'split_audit':{'unique_new_bank_fit_readout_roots':len(allg),'unique_train_roots_union':len(allt),'prior_public_archived_root_ids_checked':len(old),'train_readout_disjoint':True,'cross_model_bank_fit_overlaps':overlaps,'full_registered_split_gate':not overlaps},'verdict':'REDESIGN_OR_PILOT_ONLY'}
 for fam in C['families']:
  res['summary'][fam]={}
  for label in ('all','eligible','unaffected_sensitivity'):
   rr=[x for x in rows if x['family']==fam and (label=='all' or (label=='eligible' and x['eligible']) or (label=='unaffected_sensitivity' and x['seed'] not in affected))];n=sum(x['n'] for x in rr);a={'conditions':len(rr),'cases':n,'baseline':sum(x['baseline'] for x in rr),'clean_terminal':sum(x['clean_terminal'] for x in rr),'oracle_available_repair':sum(x['oracle_available_repair'] for x in rr),'totals':{},'contrasts':{}}
   for k in rr[0]['edits']:
    a['totals'][k]={m:sum(x['edits'][k][m] for x in rr) for m in ('repair','harm','net','solved')};a['totals'][k]['clean_harm']=sum(x['clean'][k]['harm'] for x in rr) if k in rr[0]['clean'] else None
   a['gated_coverage']=sum(x['gated_coverage']*x['n'] for x in rr)/n
   for k in PRIMARY+['zero']:
    eff=[]
    for s in C['seeds']:
     sr=[x for x in rr if x['seed']==s];nn=sum(x['n'] for x in sr)
     if not nn:continue
     f=lambda x:0 if k=='zero' else np.mean([x['edits'][j]['net'] for j in SH]) if k=='sham_mean' else x['edits'][k]['net']
     eff.append({'seed':s,'delta':sum(x['edits']['context']['net']-f(x) for x in sr)/nn})
    ds=np.array([e['delta'] for e in eff]);rng=np.random.default_rng(62202);boot=ds[rng.integers(len(ds),size=(10000,len(ds)))].mean(1)
    a['contrasts'][k]={'mean_model_pp':float(100*ds.mean()),'model_bootstrap95_pp':(100*np.quantile(boot,[.025,.975])).tolist(),'model_effects':eff}
   a['gate_all_primary_2pp']=all(a['contrasts'][k]['mean_model_pp']>=C['min_pp'] for k in PRIMARY);a['gate_every_model_positive']=all(e['delta']>0 for e in a['contrasts']['zero']['model_effects']);res['summary'][fam][label]=a
 # Post-pilot: use all iid and shifted rows (predefined ITT), pair independent shuffled-context arms within model.
 p=[]
 for s in C['seeds']:
  rr=[x for x in rows if x['seed']==s];n=sum(x['n'] for x in rr);f=lambda k:sum(x['edits'][k]['net'] for x in rr)
  p.append(dict(unit_id=str(s),paired_effect=str(Fraction(f('context')-f('route_mass'),n)),sham_effects=[str(Fraction(f(SH[j])-f(SH[j+1]),n)) for j in range(0,len(SH),2)]))
 pilot=dict(schema_version=1,experiment_id='BPD-PHASE-06-post',independent_unit='independently trained checkpoint',alpha='0.05',scientific_min_effect='0.02',target_effect='0.05',measurement_resolution='0.001',sham_quantile='0.95',sham_confidence='0.95',planned_comparisons=16,confirm_units_planned=64,pilot_from_development_only=True,heldout_sealed=False,units_independent=False,pilot=p,notes='All conditions, context minus registered route_mass; within-model paired independent shuffle policies; no external independence audit or sealed holdout.')
 (HERE/'pilot_post.json').write_text(json.dumps(pilot,indent=2)+'\n');(HERE/'receipts.json').write_text(json.dumps(res,separators=(',',':'))+'\n');(HERE/'paired_bits.json').write_text(json.dumps(bits,separators=(',',':'))+'\n')
 for fam in C['families']:
  for label,a in res['summary'][fam].items():
   print(fam,label,a['conditions'],a['cases'],'baseline',a['baseline'],'oracle repairs',a['oracle_available_repair']);print({k:tuple(v[m] for m in ('repair','harm','net','clean_harm')) for k,v in a['totals'].items() if k not in SH});print('contrasts', {k:round(v['mean_model_pp'],3) for k,v in a['contrasts'].items()});print('gates',a['gate_all_primary_2pp'],a['gate_every_model_positive'])
 print(res['split_audit'])
if __name__=='__main__':main()
