"""Register and run the LENS engineering competence gate on local Dory Q4.

This is a prerequisite only. It performs no lens or model training.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import sys
import time
from uuid import uuid4

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'BPD-lens' / 'tournament' / 'storyworld_sae'))
from phase2.lens_native_semantics import make_curriculum

DEST = ROOT.parent / 'outputs' / 'q4-four-loop-cpu-engineering'
CAP = 2048
MODEL_SHA = '7c70b0d949722201a5af6bc42c1d2552a300901d93d194f13c3fe1fb1cea3cab'
TEMPLATE_SHA = '82753bef5cedc4932c1ed509b5c9a12be680fd86d1adb65bc3f7398d11c8eebc'

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()

def save(path, value):
    data = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n'
    with path.open('x', encoding='utf8', newline='\n') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())

def heartbeat(event, index):
    path = Path(os.environ.get('Q4_CAPTURE_HEARTBEAT',str(DEST / 'heartbeat.json')))
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps({'event': event, 'case': index, 'unix_time': time.time()}) + '\n', encoding='utf8')
    for attempt in range(200):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            if attempt == 199: raise
            time.sleep(.05)

def register():
    DEST.mkdir(parents=True, exist_ok=False)
    seed = secrets.randbits(128)
    curriculum = make_curriculum(seed)
    hashes = {}
    for split, roots in curriculum.items():
        file = DEST / (split + '.json')
        save(file, roots)
        hashes[split] = {'roots': len(roots), 'sha256': digest(file)}
    cases = []
    for root in curriculum['hosted_engineering']:
        if root['family'] == 'relay_audit':
            variant = next(v for v in root['variants'] if v['after']['secret_on_verified_submit'])
            roles = ('before', 'after')
        else:
            variant = root['variants'][1]
            roles = ('forward', 'inverse')
        for role in roles:
            cases.append({'root_id': root['root_id'], 'family': root['family'], 'variant': role, **variant[role]})
    assert len(cases) == 6 and len({r['root_id'] for r in cases}) == 3
    save(DEST / 'cases.json', cases)
    save(DEST / 'registration.json', {
        'schema': 'dory-q4-lens-engineering-v1', 'seed': seed, 'root_files': hashes,
        'cases_sha256': digest(DEST / 'cases.json'), 'cases': len(cases),
        'checkpoint_sha256': MODEL_SHA, 'template_sha256': TEMPLATE_SHA,
        'base': 'Dory1.0 4B Q4_K_M GGUF', 'backend': 'llama.cpp CUDA', 'loops': 2,
        'decode': 'greedy, native full-vocabulary, template enable_thinking=False',
        'effort_note': 'Inkling effort 0.2 has no established equivalent in this Dory template',
        'completion_cap': CAP, 'context': 3072,
        'admission': 'all six native end-of-generation responses pass the registered exact oracle',
        'cap_policy': 'cap without native end-of-generation is unresolved',
        'next_step': 'Native captures and frozen-head parity, followed by forward/reversible lens fitting; no update until derivative and utility gates pass',
        'status': 'registered; no training or inference yet',
    })
    print('registered', len(cases), 'engineering cases', flush=True)

def run():
    registration = json.loads((DEST / 'registration.json').read_text())
    if digest(DEST / 'cases.json') != registration['cases_sha256'] or digest(Path(__file__)) != registration['runner_sha256']:
        raise ValueError('registered case hash changed')
    cases = json.loads((DEST / 'cases.json').read_text())
    work = Path('/mnt/c/Users/patri/Documents/Codex/2026-11-28/get-dor/work')
    sys.path.insert(0, str(work))
    import dory_bench_native as native
    native.RUN = DEST
    native.SAMPLED = work / 'campaign_dec06' / 'dory_cpu_thread_probe'
    if digest(native.SAMPLED) != registration['cpu_binary_sha256']:
        raise ValueError('registered CPU-native runtime changed')
    if digest(native.MODEL) != MODEL_SHA:
        raise ValueError('Q4 runtime model checksum mismatch')
    existing=[i for i in range(len(cases)) if (DEST / ('result-%02d.json' % i)).exists()]
    if existing != list(range(len(existing))):
        raise ValueError('saved results are not a consecutive prefix')
    for i in existing:
        if json.loads((DEST / ('result-%02d.json' % i)).read_text())['case'] != cases[i]:
            raise ValueError('saved result case changed')
    with native.NativeRPC(4, 'runtime-'+uuid4().hex[:10]+'.log', gpu_layers=0, context_limit=3072, environment_overrides={'CUDA_VISIBLE_DEVICES':'-1'}) as worker:
        thread_info = worker.ask({'op':'set_cpu_threads','decode':2,'prefill':2})
        if thread_info != {'decode':2,'prefill':2}:
            raise ValueError('CPU thread limit was not applied')
        info = worker.ask({'op':'model_info'})
        if hashlib.sha256(info['template'].encode()).hexdigest() != TEMPLATE_SHA or info['loops'] != 4:
            raise ValueError('Q4 template or loop mismatch')
        template = native.template(info)
        for index, case in enumerate(cases):
            if index in existing:
                continue
            path = DEST / ('result-%02d.json' % index)
            if path.exists():
                raise ValueError('existing output; inspect before any replay')
            rendered = native.render(template, case['prompt'])
            tokens = worker.tokens(rendered)
            if len(tokens) + CAP > info['context_limit'] or len(tokens) > info['batch_limit']:
                raise ValueError('registered prompt exceeds runtime context')
            heartbeat('case_started', index)
            print(json.dumps({'event':'case_started', 'index':index, 'family':case['family'], 'variant':case['variant'], 'prompt_tokens':len(tokens)}), flush=True)
            start = time.monotonic()
            reply = worker.generate(rendered, CAP)
            text = reply['completion'].strip()
            matches = re.findall(r'(?m)^ANSWER:[ \t]*(.+)$', text)
            answer = ' '.join(matches[0].upper().split()) if len(matches) == 1 and text.splitlines()[-1].startswith('ANSWER:') else None
            stop = 'cap' if len(reply['generated_ids']) == CAP else 'native_end_of_generation'
            verdict = None if stop == 'cap' else answer in case['answers']
            save(path, {'case':case, 'reply':reply, 'answer':answer, 'stop':stop, 'oracle_pass':verdict,
                        'seconds':time.monotonic()-start, 'checkpoint_sha256':MODEL_SHA, 'template_sha256':TEMPLATE_SHA})
            heartbeat('case_finished', index)
            print(json.dumps({'event':'case_finished','index':index,'stop':stop,'oracle_pass':verdict, 'tokens':len(reply['generated_ids'])}), flush=True)
    results = [json.loads((DEST / ('result-%02d.json' % i)).read_text()) for i in range(len(cases))]
    verdicts = [r['oracle_pass'] for r in results]
    status = 'blocked_native_competence' if False in verdicts else ('unresolved_generation_budget' if None in verdicts else 'engineering_competence_pass')
    save(DEST / 'summary.json', {'status':status, 'verdicts':verdicts, 'cases':len(cases), 'lens_training_steps':0, 'model_updates':0})
    print(json.dumps({'event':'complete','status':status,'verdicts':verdicts}), flush=True)

if __name__ == '__main__':
    {'register':register, 'run':run}[sys.argv[1]]()
