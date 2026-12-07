"""Offline LT-08 hash, endpoint and same-root local-response audit; build strict EvalMath input."""
import argparse,hashlib,json
from fractions import Fraction
from pathlib import Path
import numpy as np
from .roster import ROOT,REG,sha,qhash
from .transport import ARMS
from Manifold.gym.looptrace07_native.fit_sudoku import validate

def norm(z):return float(np.linalg.norm(z.ravel()))
def rel(a,b):return norm(a-b)/max(norm(b),1e-30)
def score(logits,q,a):
    mask=np.array([c=='.' for c in q]);labels=np.array([int(c)-1 for c in a])
    assert logits.shape==(81,9) and np.isfinite(logits).all()
    hit=logits.argmax(-1)==labels
    l=logits[mask].astype(np.float64);y=labels[mask];mx=l.max(1)
    nll=np.mean(mx+np.log(np.exp(l-mx[:,None]).sum(1))-l[np.arange(len(y)),y])
    return hit,int(hit[mask].sum()),float(nll)

def audit(folder,reg):
    r=json.loads((folder/'receipt.json').read_text());p=folder/'responses.npz'
    assert r['status']=='ALL_ADMITTED' and r['zero_full_head_and_coupled_parity']
    assert r['registration_sha256']==sha(REG) and r['responses_sha256']==sha(p)
    validate(r['question'],r['answer']);assert qhash(r['question'])==r['root_sha256']
    assert r['source_sha256']==sha(ROOT/'transport.py')
    assert [z['arm'] for z in r['rows']]==list(ARMS)
    q,a=r['question'],r['answer'];mask=np.array([c=='.' for c in q])
    with np.load(p,allow_pickle=False) as f:
        assert all(np.isfinite(f[k]).all() for k in f.files)
        head=f['full_head']
        full=f['clean_full_logits']
        assert full.shape==(f['clean_states'].shape[-2],head.shape[0])
        assert full.dtype==np.float32 and np.array_equal(f['zero_full_logits'],full)
        assert np.array_equal(full[-81:,2:11],f['clean_digit_logits'])
        base,n,nll=score(f['clean_digit_logits'],q,a)
        assert n==r['clean']['correct_blanks'] and abs(nll-r['clean']['blank_nll'])<2e-5
        x=f['clean_local_input'].astype(np.float64)
        target=np.linalg.norm(f['fit_local_requested'].astype(np.float64),axis=-1)
        for z in r['rows']:
            k=z['arm'];d=f[k+'_delta'].astype(np.float64)
            requested_fp32=f[k+'_local_requested'];actual_fp32=f[k+'_local_actual'];out=f['clean_local_output']
            assert requested_fp32.dtype==actual_fp32.dtype==out.dtype==np.float32
            assert np.array_equal((out+requested_fp32)-out,actual_fp32)
            request=requested_fp32.astype(np.float64);actual=actual_fp32.astype(np.float64)
            assert z['admitted'] and rel(request,x@d.T)<2e-5
            assert rel(actual,request)<=reg['delivery']['relative_l2']
            assert rel(np.linalg.norm(request,axis=-1),target)<=reg['delivery']['requested_token_dose_relative_l2']
            assert rel(np.linalg.norm(actual,axis=-1),target)<=reg['delivery']['actual_token_dose_relative_l2']
            full=f[k+'_full_logits']
            assert full.shape==f['zero_full_logits'].shape and full.dtype==np.float32
            assert np.array_equal(full[-81:,2:11],f[k+'_digit_logits'])
            hit,count,nll=score(f[k+'_digit_logits'],q,a)
            sc=z['score'];assert count==sc['correct_blanks'] and abs(nll-sc['blank_nll'])<2e-5
            assert int((~base&hit&mask).sum())==sc['recovered'] and int((base&~hit&mask).sum())==sc['corrupted']
            assert f[k+'_displacement'].shape==f['clean_states'][r['visit']+1:].shape
    return r

def main():
    p=argparse.ArgumentParser();p.add_argument('--runs',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--fixture',action='store_true')
    p.add_argument('--roster',type=Path);a=p.parse_args()
    reg=json.loads(REG.read_text());a.out.mkdir(parents=True,exist_ok=True)
    if a.fixture:
        r=audit(a.runs,reg);assert r['scope']=='random-weight architecture fixture'
        print(json.dumps({'status':'PASS','scope':r['scope'],'audited_arms':len(r['rows'])}))
        return
    if not a.roster:p.error('development reducer needs locked roster')
    ros=json.loads(a.roster.read_text());assert ros['registration_sha256']==sha(REG)
    expected=reg['development_seeds'];assert [z['seed'] for z in ros['rows']]==expected
    result=[];failures=[];pilot=[]
    for rr in ros['rows']:
        seed=rr['seed'];folder=a.runs/str(seed)
        try:
            r=audit(folder,reg)
            assert r['scope']=='locked development root; no confirmation' and r['seed']==seed
            assert r['visit']==reg['development_visit'] and r['root_sha256']==rr['root_sha256']
            assert r['roster_sha256']==sha(a.roster) and r['checkpoint_sha256']==reg['checkpoint_sha256']
            resource=json.loads((a.runs/f'{seed}.resource.json').read_text())
            assert resource['exit_code']==0 and resource['limit_exceeded'] is None
            assert resource['elapsed_seconds']<=25.5 and resource['sampled_peak_rss_bytes']<=6*1024**3
            assert r['adapter_sha256']==reg['adapter_sha256']
            result.append(r)
            n=r['clean']['blank_count'];clean=r['clean']['correct_blanks']
            fitted=r['rows'][0]['score']['correct_blanks']; controls=[z['score']['correct_blanks'] for z in r['rows'][1:]]
            pilot.append({'unit_id':r['root_sha256'],'paired_effect':str(Fraction(4*fitted-sum(controls),4*n)),
                 'sham_effects':[str(Fraction(c-clean,n)) for c in controls]})
        except Exception as e:failures.append({'seed':seed,'reason':f'{type(e).__name__}: {e}'})
    assert len({z['root_sha256'] for z in result})==len(result)
    summary={'scope':'development; no scientific confirmation','planned_roots':len(expected),
        'admitted_roots':len(result),'failures':failures,'paired_effects':pilot,
        'verdict':'INCOMPLETE_PILOT' if failures else 'PREFLIGHT_REQUIRED'}
    (a.out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    if failures:print(json.dumps(summary));raise SystemExit(2)
    spec={'schema_version':1,'experiment_id':'LT08-native-transport','independent_unit':'generated Sudoku root conditional on shared checkpoint and edit',
      'alpha':reg['alpha'],'scientific_min_effect':reg['scientific_min_effect'],'target_effect':reg['target_effect'],
      'measurement_resolution':reg['measurement_resolution'],'sham_quantile':'0.95','sham_confidence':'0.95',
      'planned_comparisons':reg['planned_comparisons'],'confirm_units_planned':256,
      'pilot_from_development_only':True,'heldout_sealed':False,'units_independent':False,'pilot':pilot}
    (a.out/'preflight-input.json').write_text(json.dumps(spec,indent=2)+'\n')
    print(json.dumps(summary))
if __name__=='__main__':main()
