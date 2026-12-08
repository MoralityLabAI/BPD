"""Reconcile held-out row scores, controls, split identities and checkpoints."""
import hashlib,json,math
from collections import defaultdict,Counter
from pathlib import Path
OUT=Path('D:/Codex/q4-balanced-boolean-agn02-20261208')
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
def load(p):return json.loads((OUT/p).read_text())
def rows(p):return [json.loads(s) for s in (OUT/p).read_text().splitlines()]
def mean(v):return sum(v)/len(v)
def main():
    cases=rows('cases.jsonl'); case={x['id']:x for x in cases};assert len(case)==96
    plan=load('readout-plan.json');result=load('readout-result.json');scored=rows('readout-scores.jsonl')
    binding=load('training-binding.json')
    assert binding['training_plan_sha256']==sha(OUT/'readout-plan.json') and binding['capture_result_sha256']==sha(OUT/'capture-result.json')
    assert result['training_binding_sha256']==sha(OUT/'training-binding.json')
    assert result['status']=='complete' and sha(OUT/'readout-scores.jsonl')==result['scores_sha256']
    train=[x for x in cases if x['split']=='train'];dev=[x for x in cases if x['split']=='development']
    for family in plan['families']:
        roots={x['root'] for x in train if x['family']==family};flipped=set(plan['sham_flip_roots'][family])
        assert len(roots)==8 and len(flipped)==4 and flipped<=roots and not flipped&{x['root'] for x in dev}
        for root in roots:
            rr=[x for x in train if x['root']==root]
            assert Counter(x['target_code'] for x in rr)=={'A':2,'B':2}
            assert Counter(('B' if x['target_code']=='A' else 'A') if root in flipped else x['target_code'] for x in rr)=={'A':2,'B':2}
    expected={(x['id'],site) for x in dev for site in plan['sites']};assert len(expected)==192
    arms=set(plan['arms']);assert {x['arm'] for x in scored}==arms and set(result['arms'])==arms
    rootscores={}
    for arm in arms:
        these=[x for x in scored if x['arm']==arm]
        assert len(these)==192 and {(x['id'],x['site']) for x in these}==expected
        grouped=defaultdict(list)
        for x in these:
            c=case[x['id']];assert c['split']=='development' and x['root']==c['root'] and x['family']==c['family']
            assert x['target']==ord(c['target_code'])-65 and x['correct']==int(x['prediction']==x['target'])
            assert x['semantic_prediction']==c['option_order'][x['prediction']] and math.isfinite(x['log_loss'])
            grouped[(x['family'],x['root'])].append(x['correct'])
        assert len(grouped)==8 and all(len(v)==24 for v in grouped.values())
        avg=mean([mean(v) for v in grouped.values()]);assert abs(avg-result['arms'][arm]['equal_root_accuracy'])<1e-10
        rootscores[arm]=avg
    for arm,digest in result['checkpoint_sha256'].items():assert sha(OUT/f'readout-{arm}.pt')==digest
    transfer=load('transfer-result.json');assert transfer['status']=='complete' and sha(OUT/'transfer-scores.jsonl')==transfer['scores_sha256']
    tb=load('transfer-binding.json')
    assert tb['plan_sha256']==sha(OUT/'transfer-plan.json') and tb['capture_sha256']==sha(OUT/'capture-result.json') and transfer['binding_sha256']==sha(OUT/'transfer-binding.json')
    tp=load('transfer-plan.json');tr=rows('transfer-scores.jsonl')
    for name,d in transfer['directions'].items():
        target=d['target_family'];support=set(tp['target_support_roots'][target]);assert len(support)==4
        assert support<={x['root'] for x in train if x['family']==target} and not support&{x['root'] for x in dev}
        for arm,s in d['arms'].items():
            group=defaultdict(list);rr=[x for x in tr if x['direction']==name and x['arm']==arm]
            assert len(rr)==96
            for x in rr:
                c=case[x['id']];assert c['split']=='development' and c['family']==target and x['correct']==int(x['prediction']==x['target']) and x['target']==ord(c['target_code'])-65
                group[x['root']].append(x['correct'])
            assert len(group)==4 and all(len(v)==24 for v in group.values())
            assert abs(mean([mean(v) for v in group.values()])-s['equal_root_accuracy'])<1e-10
    df_status='not_completed'
    if (OUT/'df-result.json').exists():
        df=load('df-result.json');assert df['status']=='complete' and load('df-head-parity.json')['status']=='passed' and load('df-feasibility.json')['status']=='passed'
        for arm in ('forward','sham'):
            d=load(f'df-{arm}-scores.json');assert sha(OUT/f'df-{arm}.pt')==d['checkpoint_sha256']
            assert max(d['max_train_displacement'],d['max_dev_displacement'])<=.200001
            group=defaultdict(list)
            for x in d['rows']:
                c=case[x['id']];assert c['split']=='development' and c['root']==x['root'] and x['target']==ord(c['target_code'])-65
                group[(x['family'],x['root'])].append(x['conditional_top1'])
            assert len(group)==8 and all(len(v)==24 for v in group.values())
            assert abs(mean([mean(v) for v in group.values()])-df['arms'][arm]['equal_root_accuracy'])<1e-10
        df_status='complete_and_reconciled'
    elif (OUT/'df-head-parity.json').exists() and load('df-head-parity.json')['status']=='failed':df_status='held_failed_native_head_parity'
    elif (OUT/'df-feasibility.json').exists() and load('df-feasibility.json')['status']=='failed':df_status='held_failed_feasibility'
    result={'status':'passed','development_roots':8,'scores_per_arm':192,'readout_arms':sorted(arms),
            'sham_changed_training_roots_per_family':4,'direct_equal_root_accuracy':rootscores,
            'transfer_directions':len(transfer['directions']),'derivative_free':df_status,
            'scope':'Arithmetic, split, label, balance and checkpoint reconciliation; not an independent scientific replication.'}
    path=OUT/'result-audit.json'
    if path.exists():raise FileExistsError(path)
    path.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))
if __name__=='__main__':main()
