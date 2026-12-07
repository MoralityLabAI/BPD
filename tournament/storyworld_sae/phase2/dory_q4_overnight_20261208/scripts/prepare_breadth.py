"""Freeze and independently recheck exposed, train-only Data Goblin gym examples."""
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT=Path(__file__).resolve().parent
OUT=ROOT.parent/'outputs'/'q4-datagoblin-breadth'
WORK=Path('/mnt/c/Users/patri/Documents/Codex/2026-11-28/get-dor/work')
SNAP=WORK.parent/'outputs/gym_corpus_100m/pretrain_snapshots/d494-n541-0ebc442b'
COUNTS={'BSAR-05':6,'DataGoblin LDT array sorter':4,'SGRT history':6}

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(8<<20),b''): h.update(chunk)
    return h.hexdigest()

def records(path):
    with gzip.open(path,'rt',encoding='utf8') as f:
        for line in f: yield json.loads(line)

def main():
    sys.path[:0]=[str(WORK),str(WORK/'datagoblin'),str(WORK/'datagoblin/src')]
    from datagoblin.experiments.ldt_array_sorter import taste_policy
    from datagoblin.training_gym.sgrt_holoarc_gym import apply_operator
    import dory_bench_native as native
    manifest=json.loads((SNAP/'source_snapshot_manifest.json').read_text())
    for key in ('train_source_traces','verified_action_candidates'):
        spec=manifest['shards'][key]
        if sha(SNAP/spec['path'])!=spec['sha256']: raise ValueError('source snapshot hash mismatch: '+key)
    traces={row['trace']['trace_id']:row['trace'] for row in records(SNAP/'train_source_traces.jsonl.gz')}
    available=defaultdict(dict)
    for row in records(SNAP/'verified_action_candidates.jsonl.gz'):
        family=row['family']
        if family not in COUNTS or row['split']!='train' or row['source_receipt']['turn']!=0: continue
        trace=traces.get(row['source_receipt']['episode_id'])
        if not trace or trace['case']['split']!='train' or trace['case']['gym']!=family or trace['case']['root']!=row['root']:
            raise ValueError('candidate not bound to train source trace')
        if family=='SGRT history':
            turns=trace.get('turn_traces',[])
            if not turns or turns[0].get('observation',{}).get('exact') is not True:
                raise ValueError('source first-turn verifier did not pass')
        elif trace['verification'].get('verified_requested_fields') is not True:
            raise ValueError('source verifier did not pass')
        if family=='BSAR-05':
            m=re.search(r'Given M=(-?\d+), I_m=(-?\d+), d_prev=(-?\d+), d_next=(-?\d+)',row['input']['prompt'])
            if not m: raise ValueError('missing arithmetic premises')
            M,I,prev,nxt=map(int,m.groups())
            conditions={'m_positive':M>0,'next_nonnegative':nxt>=0,'window_ode':M*(nxt-prev)<=I*nxt,'half_budget':2*I<=M}
            failed={k for k,v in conditions.items() if not v}
            expected='ADMISSIBLE' if not failed else 'REJECTED'
            if row['target']['label']!=expected or set(row['target']['failed_gates'])!=failed: raise ValueError('BSAR oracle mismatch')
            code={'ADMISSIBLE':'A','REJECTED':'B'}[expected]
            instruction='For this probe, report only a code: A means ADMISSIBLE; B means REJECTED.'
        elif family=='DataGoblin LDT array sorter':
            pref,why=taste_policy(trace['case']['source_input'])
            if row['target']!={'preference':pref,'rationale_code':why}: raise ValueError('LDT oracle mismatch')
            code={'LEFT':'A','RIGHT':'B','TRADEOFF':'C'}[pref]
            instruction='For this probe, report only a code: A means LEFT; B means RIGHT; C means TRADEOFF.'
        else:
            m=re.search(r'Initial state (\d+)\. Current event (\w+)',row['input']['prompt'])
            if not m: raise ValueError('missing initial SGRT state or operator')
            value=apply_operator(m.group(2),int(m.group(1)))
            if row['target']!={'state':value}: raise ValueError('SGRT oracle mismatch')
            code=chr(ord('A')+value)
            instruction='For this probe, encode the resulting state as one letter: A=0, B=1, C=2, D=3, E=4, F=5, G=6, H=7, I=8, J=9, K=10, L=11, M=12, N=13, O=14, P=15.'
        record={'family':family,'root':row['root'],'candidate_id':row['id'],'source_trace_id':trace['trace_id'],
                'source_variant':row['variant'],'target_code':code,'target':row['target'],'source_prompt':row['input']['prompt'],
                'probe_instruction':instruction,'source_prompt_sha256':row['source_receipt']['prompt_sha256']}
        available[family].setdefault(row['root'],record)
    chosen=[]
    for family,count in COUNTS.items():
        roots=sorted(available[family],key=lambda s:hashlib.sha256(('q4-breadth-v1/'+s).encode()).hexdigest())[:count]
        if len(roots)!=count: raise ValueError('insufficient rechecked train roots: '+family)
        chosen.extend(available[family][root] for root in roots)
    OUT.mkdir(parents=True,exist_ok=False)
    info=json.loads((WORK/'storyworld_live/model_info.json').read_text())
    template=native.template(info)
    with (OUT/'cases.jsonl').open('x',encoding='utf8',newline='\n') as out, (OUT/'native-input.jsonl').open('x',encoding='utf8',newline='\n') as requests:
        for i,row in enumerate(chosen):
            prompt=row['source_prompt']+'\n\n'+row['probe_instruction']+' End with ANSWER: followed by the code.'
            rendered=native.render(template,prompt)+'\nANSWER:'
            row['id']=f'breadth-{i:02d}'
            out.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n')
            requests.write(json.dumps({'id':row['id'],'rendered':rendered,'options':list('ABCDEFGHIJKLMNOP')},ensure_ascii=False,separators=(',',':'))+'\n')
    spec={'schema':'dory-q4-datagoblin-breadth-engineering-v1','scope':'source-checked, previously exposed training examples only; no heldout claims',
          'roots_by_family':COUNTS,'roots':len(chosen),'source_snapshot_manifest_sha256':sha(SNAP/'source_snapshot_manifest.json'),
          'source_candidates_sha256':manifest['shards']['verified_action_candidates']['sha256'],
          'source_traces_sha256':manifest['shards']['train_source_traces']['sha256'],
          'cases_sha256':sha(OUT/'cases.jsonl'),'requests_sha256':sha(OUT/'native-input.jsonl'),
          'codes':'Fixed per-family label-to-letter map; all 16 possible letter tokens must tokenize as one continuation; logits remain full-vocabulary.',
          'oracle_checks':'Independent BSAR integer inequalities, source LDT taste_policy, and source SGRT apply_operator; only first SGRT turn.',
          'annotation':'The exact source prompt remains visible; added code instruction changes output format, not its answer.',
          'eval_policy':'Training/engineering only; no evaluation roots, no score as a generalization estimate.'}
    (OUT/'registration.json').write_text(json.dumps(spec,indent=2)+'\n',encoding='utf8')
    print(json.dumps({'roots':len(chosen),'by_family':COUNTS,'cases_sha256':spec['cases_sha256']}),flush=True)

if __name__=='__main__': main()
