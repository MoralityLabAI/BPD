"""Register matched forward/reversible lens fits after complete Q4 captures."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
OUTPUTS=ROOT.parent/'outputs'
SOURCE=OUTPUTS/'q4-boolean-semantic-gym'
OUT=OUTPUTS/'q4-boolean-lens-pilot'

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda:f.read(8<<20),b''): h.update(part)
    return h.hexdigest()

def main():
    capture=json.loads((SOURCE/'capture-result.json').read_text())
    registration=json.loads((SOURCE/'registration.json').read_text())
    if capture['status']!='complete' or sha(SOURCE/'fit-captures.jsonl')!=capture['fit_captures_sha256']:
        raise ValueError('Boolean capture is incomplete or changed')
    pairs=defaultdict(dict); counts=Counter(); roots=set()
    with (SOURCE/'fit-captures.jsonl').open(encoding='utf8') as f:
        for line in f:
            row=json.loads(line); key=(row['root'],row['start'],row['site']); tick=row['tick']
            if tick in pairs[key]: raise ValueError('duplicate semantic tick')
            pairs[key][tick]=row; counts[row['target_token']]+=1; roots.add(row['root'])
    roster=capture['semantic_token_roster']
    for pair in pairs.values():
        if set(pair)!={1,2}: raise ValueError('missing paired semantic tick')
        a,b=pair[1],pair[2]; transition=a['transition']
        if transition!=b['transition'] or sorted(transition)!=list(range(8)) or transition[a['semantic_state']]!=b['semantic_state']:
            raise ValueError('semantic transport is not the verifier permutation')
        if a['target_token']!=roster[a['semantic_state']] or b['target_token']!=roster[b['semantic_state']]:
            raise ValueError('semantic target token mismatch')
    if len(roots)!=registration['roots'] or sum(counts.values())!=capture['captured_rows'] or len(pairs)*2!=sum(counts.values()):
        raise ValueError('unexpected semantic panel size')
    OUT.mkdir(parents=True,exist_ok=False)
    # Keep the exact same captured rows; no model input or labels are altered.
    src=SOURCE/'fit-captures.jsonl'; dst=OUT/'fit-captures.jsonl'
    with src.open('rb') as r,dst.open('xb') as w:
        for block in iter(lambda:r.read(8<<20),b''): w.write(block)
    spec={'schema':'dory-q4-boolean-lens-engineering-v1','model_sha256':'7c70b0d949722201a5af6bc42c1d2552a300901d93d194f13c3fe1fb1cea3cab',
          'roots':len(roots),'roots_by_family':{'boolean_affine_single_edit_engineering':len(roots)},
          'captured_rows':sum(counts.values()),'paired_root_start_site_units':len(pairs),
          'cases_sha256':sha(dst),'source_native_sha256':capture['native_receipts_sha256'],
          'source_gym_registration_sha256':sha(SOURCE/'registration.json'),
          'sites':capture['sites'],'global_semantic_token_roster':roster,'target_token_counts':dict(counts),
          'arms':['forward_full_vocabulary_ce','reversible_full_vocabulary_ce_plus_symmetric_semantic_transport_kl'],
          'semantics':'The global eight-state code roster is fixed. Each paired prompt has exact verifier permutation P between tick 1 and tick 2; KL compares P-pushed distributions symmetrically.',
          'model':'One shared residual translator 2560-to-32-to-2560, with six Dory virtual-layer addresses; frozen Q6_K head and Q8_1 forward.',
          'optimizer':'Adam, learning rate 0.001, gradient clip 1.0; matched initialization, sampled root/start/site schedule, 2048 steps per arm; KL weight 0.1',
          'gradient_scope':'Straight-through Q8 head surrogate, previously tested against finite native head perturbations. No end-to-end native model gradient is claimed.',
          'checkpoint_steps':[0,1,2,4,8,16,32,64,128,256,512,1024,2048],
          'runner_sha256':sha(ROOT/'train_semantic_lens.py'),'head_gate_sha256':sha(OUTPUTS/'q4-head-gradient/result.json'),
          'eval_policy':'Simplified engineering grammar after failed native competence gate. Fit and metrics are in-sample; final evaluation and BF16 transfer remain unopened.'}
    (OUT/'registration.json').write_text(json.dumps(spec,indent=2)+'\n',encoding='utf8')
    print(json.dumps({'roots':len(roots),'rows':sum(counts.values()),'pairs':len(pairs),'token_counts':dict(counts)}))

if __name__=='__main__': main()
