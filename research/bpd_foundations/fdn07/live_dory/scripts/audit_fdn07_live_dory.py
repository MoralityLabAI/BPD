"""Independently audit the live-Dory component receipt and controls."""
from pathlib import Path
import hashlib,json,math

out=Path('D:/Codex/fdn07-live-dory-20261208');spec=json.loads((out/'registration.json').read_text());r=json.loads((out/'live-results.json').read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert r['status']=='complete' and r['dory_calls']==81 and len(r['records'])==24
assert sha(out/'live-dory.jsonl')==r['native_raw_sha256'] and sha(out/'live-requests.jsonl')==r['requests_sha256']
assert sha(out/'native-runtime.log')==r['gpu_log_sha256']
assert (out/'live.exit').read_text().strip()=='0' and (out/'train.exit').read_text().strip()=='0' and (out/'unit-v2.exit').read_text().strip()=='0'
requests=[json.loads(s) for s in (out/'live-requests.jsonl').read_text().splitlines()]
assert len(requests)==81 and len({x['id'] for x in requests})==81
assert requests[0]['id']=='repeat-probe' and requests[0]['rendered']==requests[1]['rendered']
count=0;repeat=None;equal_repeat=False
with (out/'live-dory.jsonl').open(encoding='utf8') as f:
    for i,line in enumerate(f):
        row=json.loads(line);assert row['id']==requests[i]['id'] and row['loops']==2
        assert len(row['states']['l_out-95'])==2560 and all(math.isfinite(x) for x in row['states']['l_out-95'])
        if i==0:repeat=row
        if i==1:equal_repeat=(row['full_head_fingerprint']==repeat['full_head_fingerprint'] and max(abs(a-b) for a,b in zip(row['states']['l_out-95'],repeat['states']['l_out-95']))<=1e-4)
        count+=1
assert count==81 and equal_repeat and r['repeat_fingerprint_matches']
log=(out/'native-runtime.log').read_text(errors='replace')
assert 'offloaded 4/113 layers to GPU' in log and 'CUDA0' in log
tokens=json.loads((out/'native-training.json').read_text())['result']['tokens']
summary={a:{'correct':0,'total':0,'all_six':0,'contexts':4} for a in ('baseline','dory','wrong_history','random')}
contexts={a:{} for a in summary};influenced=0;maxerr=0.
for row in r['records']:
    bit=row['initial']
    for op in row['prefix']:
        if op==1:bit=1-bit
    bit=1-bit
    for op in row['word']:
        if op==1:bit=1-bit
    target=tokens[bit]
    for arm,entry in row['arms'].items():
        assert entry['target']==target and len(entry['logits'])==11
        pred=max(range(11),key=lambda k:entry['logits'][k])
        assert pred==entry['prediction'] and entry['correct']==int(pred==target)
        summary[arm]['correct']+=entry['correct'];summary[arm]['total']+=1
        contexts[arm].setdefault(row['context'],[]).append(entry['correct'])
        assert len(entry['doses'])==len(row['word'])
        for dose in entry['doses']:
            maxerr=max(maxerr,abs(dose['requested_norm']-dose['actual_norm']))
            expected=0 if arm=='baseline' else spec['residual_input_norm_fraction']*dose['input_norm']
            assert abs(dose['requested_norm']-expected)<1e-5 and abs(dose['actual_norm']-expected)<1e-5
    if max(row['arms']['dory']['h_difference_from_baseline'],row['arms']['dory']['l_difference_from_baseline'])>1e-6:influenced+=1
for arm in summary:
    assert sorted(contexts[arm])==list(range(4)) and all(len(v)==6 for v in contexts[arm].values())
    summary[arm]['all_six']=sum(all(v) for v in contexts[arm].values())
assert summary==r['summary'] and maxerr<=1e-5 and influenced>0
telemetry=[json.loads(s) for s in (out/'telemetry.jsonl').read_text().splitlines()]
assert telemetry and max(x['gpu_used_mib'] for x in telemetry)>0
result={'status':'passed','live_forwards':count,'scored_endpoints_per_arm':24,'contexts':4,
        'max_dose_error':maxerr,'dory_changed_native_state_endpoints':influenced,
        'gpu_peak_used_mib':max(x['gpu_used_mib'] for x in telemetry),'gpu_peak_c':max(x['gpu_c'] for x in telemetry),
        'summary':summary,'receipt_sha256':sha(out/'live-results.json'),
        'scope':'Independently checked finite labels, saved logits, live-request roster, recorded norms and GPU log; did not recompute model forwards.'}
dest=out/'audit.json';assert not dest.exists();dest.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
