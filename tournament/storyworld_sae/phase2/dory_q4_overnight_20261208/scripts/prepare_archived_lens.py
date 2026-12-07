"""Freeze a small, fit-only, already-exposed Q4 activation engineering panel."""
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT.parent / 'outputs' / 'q4-archived-lens-pilot'
SCRATCH = Path('/var/tmp/codex-dory-q4-1000-98a74c97ea09ac72f6ceda1559808fc0a2f447ce')
SHA = '7c70b0d949722201a5af6bc42c1d2552a300901d93d194f13c3fe1fb1cea3cab'
SITES = ('l_out-25','l_out-45','l_out-55','l_out-65','l_out-85','l_out-95')
COUNTS = {'AGN-02':5,'rlt_revision':5,'gsm8k':6}

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''): h.update(b)
    return h.hexdigest()

def lines(path):
    with path.open(encoding='utf8') as f:
        for line in f:
            if line.strip(): yield json.loads(line)

def main():
    OUT.mkdir(parents=True,exist_ok=False)
    story=SCRATCH/'story-sae'; bench=SCRATCH/'benchmark-sae-v1'
    if json.loads((story/'model_receipt.json').read_text())['model_sha256']!=SHA:
        raise ValueError('AGN checkpoint identity mismatch')
    if json.loads((bench/'registration.json').read_text())['model_sha256']!=SHA:
        raise ValueError('benchmark checkpoint identity mismatch')
    grouped=defaultdict(list)
    for row in lines(story/'calibration_cases.jsonl'):
        if row.get('group')=='fit': grouped['AGN-02',row['root']].append(row)
    for row in lines(bench/'clean_two_cases.jsonl'):
        if row.get('split')=='fit' and row['suite'] in ('rlt_revision','gsm8k'):
            if row['suite']=='gsm8k' and row.get('task')!='train':
                raise ValueError('GSM8K fit row is not from upstream training set')
            grouped[row['suite'],row['root']].append(row)
    selected=[]
    for family,count in COUNTS.items():
        roots=sorted((root for fam,root in grouped if fam==family),
                     key=lambda r:hashlib.sha256(('q4-archived-lens-pilot-v1/'+r).encode()).hexdigest())[:count]
        if len(roots)!=count: raise ValueError('insufficient eligible fit roots')
        for root in roots:
            members=grouped[family,root]
            expected={'deploy','hold'} if family=='AGN-02' else {'A','B'}
            if len(members)!=2 or {r['expected'] for r in members}!=expected:
                raise ValueError('root is not an opposite-label pair')
            selected.extend((family,row) for row in members)
    ids={row['id'] for _,row in selected}
    if len(ids)!=len(selected): raise ValueError('duplicate selected case id')
    receipts={}
    sources=[story/'calibration_native.jsonl',bench/'clean_two_native.jsonl']
    for file in sources:
        for row in lines(file):
            if row['id'] in ids:
                if row['id'] in receipts: raise ValueError('duplicate source receipt')
                receipts[row['id']]=row
    if set(receipts)!=ids: raise ValueError('missing native fit captures')
    output=OUT/'fit-captures.jsonl'
    with output.open('x',encoding='utf8',newline='\n') as f:
        for family,case in selected:
            result=receipts[case['id']]
            if result['loops']!=2 or result['suffix_ids']!=case['suffix_ids'] or set(result['states'])!=set(SITES):
                raise ValueError('capture identity or site roster mismatch')
            target=case['action_ids'][case['expected']]
            allowed=sorted(case['action_ids'].values())
            for site in SITES:
                vector=result['states'][site]
                if len(vector)!=2560 or not all(math.isfinite(x) for x in vector): raise ValueError('invalid activation')
                row={'family':family,'root':case['root'],'id':case['id'],'site':site,'target_token':target,
                     'swap_tokens':allowed,'state':vector}
                f.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
    spec={'schema':'dory-q4-archived-lens-engineering-v1','model_sha256':SHA,
          'source_model':'Dory1.0-4B Q4_K_M GGUF, two-loop CUDA', 'source_policy':'Previously exposed fit captures only; no final LENS evaluation roots.',
          'roots_by_family':COUNTS,'roots':sum(COUNTS.values()),'paired_cases':len(selected),'captured_rows':len(selected)*len(SITES),
          'source_files':{str(p):sha(p) for p in sources},'cases_sha256':sha(output),
          'sites':SITES,'global_semantic_token_roster':[1349,1398,8681,127733],
          'arms':['full_vocab_forward_ce','full_vocab_ce_plus_presentation_swap_kl'],
          'arm_caveat':'Swap consistency is presentation/action equivariance on exposed pairs, not a qualified semantic reversibility lens.',
          'parameterization':'same shared 2560-to-32-to-2560 residual translator and six-site one-hot; frozen Q6_K head with Q8_1 forward and straight-through gradient',
          'optimizer':'Adam, learning rate 0.001; same initialization, root/site batch schedule and 512 steps per arm',
          'eval_policy':'In-sample engineering diagnostics only, grouped by source root and family; no independent heldout or causal claim.',
          'checkpoint_steps':[0,1,2,4,8,16,32,64,128,256,512]}
    (OUT/'registration.json').write_text(json.dumps(spec,indent=2)+'\n',encoding='utf8')
    print(json.dumps({'roots':spec['roots'],'rows':spec['captured_rows'],'families':COUNTS,'capture_sha256':spec['cases_sha256']}),flush=True)

if __name__=='__main__': main()
