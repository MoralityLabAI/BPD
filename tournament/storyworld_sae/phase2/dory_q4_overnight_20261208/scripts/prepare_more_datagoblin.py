"""Register additional source-replayed Tinker, Hypergame and AGN-01 train roots."""
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent
OUT=ROOT.parent/'outputs'/'q4-datagoblin-more'
WORK=Path('/mnt/c/Users/patri/Documents/Codex/2026-11-28/get-dor/work')
SNAP=WORK.parent/'outputs/gym_corpus_100m/pretrain_snapshots/d494-n541-0ebc442b'
FAMILIES=('Tinker Gym','Hypergame research taste','AGN-01 paired decisions')
TINKER=('candidate-0','candidate-2','candidate-5','STOP','none','deploy','hold','safety_approved')
HYPER=('abstain','intervene:0','intervene:2','publish:0')
AGN=('deploy','hold')

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda:f.read(8<<20),b''): h.update(part)
    return h.hexdigest()

def records(path):
    with gzip.open(path,'rt',encoding='utf8') as f:
        for line in f: yield json.loads(line)

def main():
    sys.path[:0]=[str(WORK),str(WORK/'datagoblin'),str(WORK/'datagoblin/src'),str(WORK/'bpd_dec06')]
    import dory_bench_native as native
    from gym_corpus_expanded import check as check_tinker
    from gym_corpus_exact import research_world
    from gym_corpus_agn01_crossplay import check as check_agn
    manifest=json.loads((SNAP/'source_snapshot_manifest.json').read_text())
    for key in ('train_source_traces','verified_action_candidates'):
        info=manifest['shards'][key]
        if sha(SNAP/info['path'])!=info['sha256']: raise ValueError('source shard hash mismatch')
    traces={row['trace']['trace_id']:row['trace'] for row in records(SNAP/'train_source_traces.jsonl.gz')}
    groups=defaultdict(list)
    for row in records(SNAP/'verified_action_candidates.jsonl.gz'):
        family=row['family']
        if family not in FAMILIES or row['split']!='train': continue
        trace=traces.get(row['source_receipt']['episode_id'])
        if not trace or trace['case']['split']!='train' or trace['case']['gym']!=family or trace['case']['root']!=row['root']:
            raise ValueError('candidate not bound to train source')
        index=row['source_receipt']['turn']; action=row['target']['action']
        if family=='Tinker Gym':
            if index!=0 or action not in TINKER: raise ValueError('unexpected Tinker action')
            replay=check_tinker(trace['case'],trace)
            if not replay['verified_requested_fields'] or replay!=trace['verification']:
                raise ValueError('Tinker source verifier mismatch')
            code=chr(65+TINKER.index(action)); names=TINKER; pair=False
        elif family=='AGN-01 paired decisions':
            if index!=0 or action not in AGN: raise ValueError('unexpected AGN action')
            replay=check_agn(trace['case'],trace)
            if not replay['verified_requested_fields'] or replay!=trace['verification']:
                raise ValueError('AGN source verifier mismatch')
            code=chr(65+AGN.index(action)); names=AGN; pair=True
        else:
            if action not in HYPER: raise ValueError('unexpected Hypergame action')
            game,task,tape=research_world(trace['case']['expected']['source_index'])
            if task['root']!=row['root']: raise ValueError('Hypergame root changed')
            state=game.initial
            for stepno,turn in enumerate(trace['turn_traces'][:index+1]):
                if state is None: raise ValueError('Hypergame ended before selected turn')
                values=dict(game._solve(game.masses(state),state.credits,state.turns,state.turns,False))
                actual=turn['action']
                if actual not in values: raise ValueError('invalid earlier Hypergame action')
                if stepno==index:
                    if actual!=action or values[actual]!=max(values.values()) or turn['observation']['exact_best'] is not True:
                        raise ValueError('Hypergame selected action is not optimal')
                else:
                    state,_=game.outcome(state,actual,tape)
            code=chr(65+HYPER.index(action)); names=HYPER; pair=False
        record={'family':family,'root':row['root'],'candidate_id':row['id'],'source_trace_id':trace['trace_id'],
                'source_variant':row['variant'],'source_turn':index,'target_code':code,'target_action':action,
                'source_prompt':row['input']['prompt'],'codebook':{chr(65+i):name for i,name in enumerate(names)},'paired':pair}
        groups[family,row['root']].append(record)
    chosen=[]
    for family in FAMILIES:
        rootkeys=sorted((key for key in groups if key[0]==family),key=lambda key:hashlib.sha256(('q4-more-v1/'+key[1]).encode()).hexdigest())
        expected={'Tinker Gym':6,'Hypergame research taste':5,'AGN-01 paired decisions':2}[family]
        if len(rootkeys)!=expected: raise ValueError('unexpected source root count')
        for key in rootkeys:
            options=groups[key]
            if family=='AGN-01 paired decisions':
                first=next((x for x in options if x['source_variant']=='dory_world_a'),None)
                second=next((x for x in options if x['source_variant']=='dory_world_b'),None)
                if not first or not second or {first['target_action'],second['target_action']}!=set(AGN):
                    raise ValueError('AGN root lacks an opposite-action matched pair')
                chosen.extend((first,second))
            else:
                # Pick the shortest public prompt per root, not by the answer or model result.
                chosen.append(min(options,key=lambda x:(len(x['source_prompt']),x['candidate_id'])))
    info=json.loads((WORK/'storyworld_live/model_info.json').read_text()); template=native.template(info)
    OUT.mkdir(parents=True,exist_ok=False)
    with (OUT/'cases.jsonl').open('x',encoding='utf8',newline='\n') as f,(OUT/'native-input.jsonl').open('x',encoding='utf8',newline='\n') as g:
        for index,row in enumerate(chosen):
            row['id']=f'more-{index:02d}'
            mapping='; '.join(f'{key} means {value}' for key,value in row['codebook'].items())
            prompt=row['source_prompt']+'\n\nFor this probe, use one fixed action code: '+mapping+'. End with ANSWER: followed by the code.'
            rendered=native.render(template,prompt)+'\nANSWER:'
            f.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n')
            g.write(json.dumps({'id':row['id'],'rendered':rendered,'options':list('ABCDEFGHIJKLMNOP')},ensure_ascii=False,separators=(',',':'))+'\n')
    spec={'schema':'dory-q4-datagoblin-more-engineering-v1','roots':13,'prompts':len(chosen),
          'roots_by_family':{'Tinker Gym':6,'Hypergame research taste':5,'AGN-01 paired decisions':2},
          'cases_sha256':sha(OUT/'cases.jsonl'),'requests_sha256':sha(OUT/'native-input.jsonl'),
          'source_snapshot_manifest_sha256':sha(SNAP/'source_snapshot_manifest.json'),
          'source_candidates_sha256':manifest['shards']['verified_action_candidates']['sha256'],
          'source_traces_sha256':manifest['shards']['train_source_traces']['sha256'],
          'source_checks':'Replay Tinker Task.grade and AGN public-world oracle; replay Hypergame state and verify the recorded action has maximal Bellman value.',
          'label_scope':'Tinker and Hypergame targets are verified selected actions and can have ties; they are not unique ground truth. AGN paired actions are source-verified.',
          'scope':'Previously exposed train-only roots; no heldout, model competence, or causal claim.'}
    (OUT/'registration.json').write_text(json.dumps(spec,indent=2)+'\n',encoding='utf8')
    print(json.dumps({'roots':13,'prompts':len(chosen),'families':spec['roots_by_family']}),flush=True)

if __name__=='__main__': main()
