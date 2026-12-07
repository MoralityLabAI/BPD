"""Register a source-replayed, train-only extra multi-gym engineering panel."""
import collections,gzip,hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
OUT=ROOT.parent/'outputs/q4-datagoblin-extra'
WORK=Path('/mnt/c/Users/patri/Documents/Codex/2026-11-28/get-dor/work')
SNAP=WORK.parent/'outputs/gym_corpus_100m/pretrain_snapshots/d494-n541-0ebc442b'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''): h.update(b)
    return h.hexdigest()
def records(p):
    with gzip.open(p,'rt',encoding='utf8') as f:
        for line in f: yield json.loads(line)
def main():
    sys.path[:0]=[str(WORK),str(WORK/'datagoblin'),str(WORK/'datagoblin/src'),str(WORK/'bpd_dec06')]
    import dory_bench_native as native
    import gym_corpus_exact as exact
    import gym_corpus_cases as cases
    import gym_corpus_sequential as sequential
    from gym_corpus_handoff import object_at_end
    manifest=json.loads((SNAP/'source_snapshot_manifest.json').read_text())
    for key in ('train_source_traces','verified_action_candidates'):
        info=manifest['shards'][key]
        if sha(SNAP/info['path'])!=info['sha256']: raise ValueError('source shard changed')
    traces={r['trace']['trace_id']:r['trace'] for r in records(SNAP/'train_source_traces.jsonl.gz')}
    grouped=collections.defaultdict(list)
    for row in records(SNAP/'verified_action_candidates.jsonl.gz'):
        family=row['family']
        if row['split']!='train' or family not in ('BSAR-09','MOLT-GOBLIN-01','BPD COG-04'): continue
        if family=='MOLT-GOBLIN-01' and row['variant']!='matched_control': continue
        trace=traces.get(row['source_receipt']['episode_id']); turn=row['source_receipt']['turn']
        if not trace or trace['case']['split']!='train' or trace['case']['gym']!=family or trace['case']['root']!=row['root']:
            raise ValueError('candidate source custody mismatch')
        if family=='BSAR-09':
            replay=exact.check(trace['case'],trace)
            if replay!=trace['verification'] or not replay['verified_requested_fields']: raise ValueError('BSAR-09 verifier mismatch')
            proposal=object_at_end(trace['completion'])
            if any(proposal.get(k)!=v for k,v in row['target'].items()): raise ValueError('BSAR target mismatch')
            values=('SATISFIES','VIOLATES'); field='verdict'; target=row['target'][field]; note='exact arithmetic verifier'
        elif family=='MOLT-GOBLIN-01':
            replay=cases.grade(trace['case'],trace)
            if replay!=trace['verification'] or not replay['verified_requested_fields'] or row['target']!=trace['case']['expected']:
                raise ValueError('MOLT verifier mismatch')
            values=('READY','REDESIGN'); field='status'; target=row['target'][field]; note='exact matched-control object verifier'
        else:
            ledger=sequential.proof_ledger(); idx=trace['case']['expected']['source_index']; block,slot=divmod(idx,4)
            task=sequential.proof_tasks(block)[slot]
            if task['root_id']!=row['root']: raise ValueError('COG root changed')
            known=ledger.initial_state(task); needed=ledger.useful_atoms(task); rejected=set()
            for stepno,t in enumerate(trace['turn_traces'][:turn+1]):
                available=sequential.proof_support(task,known,rejected); action=t['action']
                supported=type(action) is int and action in available
                obs=ledger.check_step(task,known,action if supported else -1); useful=obs['new_fact'] in needed
                if {**obs,'goal_ancestor_added':useful,'supported_action':supported}!=t['observation']:
                    raise ValueError('COG step replay mismatch')
                if stepno==turn and (not supported or not obs['accepted'] or not useful or row['target']['rule']!=action):
                    raise ValueError('COG selected action is not a verified useful rule')
                if obs['new_fact'] is not None: rejected.clear()
                elif supported: rejected.add(action)
                known=obs['next_known']
            values=tuple(range(16)); field='rule'; target=row['target'][field]; note='replayed Horn-rule step; other useful rules may tie'
        if target not in values: raise ValueError('target outside fixed family codebook')
        item={'family':family,'root':row['root'],'candidate_id':row['id'],'source_trace_id':trace['trace_id'],
              'source_variant':row['variant'],'source_turn':turn,'source_prompt':row['input']['prompt'],
              'field':field,'target':target,'target_code':chr(65+values.index(target)),
              'codebook':{chr(65+i):value for i,value in enumerate(values)},'verifier':note}
        grouped[(family,row['root'])].append(item)
    chosen=[min(v,key=lambda r:(len(r['source_prompt']),r['candidate_id'])) for _,v in sorted(grouped.items())]
    counts=collections.Counter(r['family'] for r in chosen)
    if counts!={'BSAR-09':6,'MOLT-GOBLIN-01':4,'BPD COG-04':5}: raise ValueError('unexpected source root roster: '+str(counts))
    template=native.template(json.loads((WORK/'storyworld_live/model_info.json').read_text()))
    OUT.mkdir(parents=True,exist_ok=False)
    with (OUT/'cases.jsonl').open('x',encoding='utf8',newline='\n') as f,(OUT/'native-input.jsonl').open('x',encoding='utf8',newline='\n') as g:
        for i,row in enumerate(chosen):
            row['id']=f'extra-{i:02d}'
            mapping='; '.join(f'{k} means {v}' for k,v in row['codebook'].items())
            prompt=row['source_prompt']+f"\n\nFor this probe, report only the {row['field']} field using one fixed code: "+mapping+'. End with ANSWER: followed by the code.'
            f.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n')
            g.write(json.dumps({'id':row['id'],'rendered':native.render(template,prompt)+'\nANSWER:','options':list('ABCDEFGHIJKLMNOP')},ensure_ascii=False,separators=(',',':'))+'\n')
    spec={'schema':'dory-q4-extra-gym-engineering-v1','roots':len(chosen),'prompts':len(chosen),'roots_by_family':dict(counts),
          'cases_sha256':sha(OUT/'cases.jsonl'),'requests_sha256':sha(OUT/'native-input.jsonl'),
          'source_manifest_sha256':sha(SNAP/'source_snapshot_manifest.json'),
          'source_candidates_sha256':manifest['shards']['verified_action_candidates']['sha256'],
          'source_traces_sha256':manifest['shards']['train_source_traces']['sha256'],
          'generator_sha256':sha(Path(__file__)),
          'scope':'Previously exposed source-train-only roots. BSAR-09 labels are imbalanced; COG useful rule choices can have ties. No heldout, causal or model competence claim.'}
    (OUT/'registration.json').write_text(json.dumps(spec,indent=2)+'\n')
    print(json.dumps({'roots':len(chosen),'families':dict(counts)}),flush=True)
if __name__=='__main__': main()
