"""Check token-journalled CPU greedy decoding against the existing CPU probe."""
import hashlib,json,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
OUT=ROOT.parent/'outputs/q4-long-boolean-cpu-preflight-v2'
WORK=Path('/mnt/c/Users/patri/Documents/Codex/2026-11-28/get-dor/work')
RUNTIME=Path('/var/tmp/codex-dory-q4-1000-98a74c97ea09ac72f6ceda1559808fc0a2f447ce')
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''): h.update(b)
    return h.hexdigest()
def main():
    sys.path.insert(0,str(WORK)); import dory_bench_native as native
    source=ROOT.parent/'outputs/q4-lens-engineering'; spec=json.loads((source/'registration.json').read_text())
    if sha(source/'cases.json')!=spec['cases_sha256'] or sha(native.MODEL)!=spec['checkpoint_sha256']: raise ValueError('source identity changed')
    case=json.loads((source/'cases.json').read_text())[3]
    if (case['family'],case['variant'])!=('boolean_affine','inverse'): raise ValueError('wrong case')
    OUT.mkdir(parents=True,exist_ok=False); native.RUN=OUT
    stock=WORK/'campaign_dec06/dory_cpu_thread_probe'; new=ROOT/'q4_long_boolean_cpu'
    info_ref=None; results={}
    for phase in ('stock','cold','resume','replay_only'):
        native.SAMPLED=stock if phase=='stock' else new
        env={'CUDA_VISIBLE_DEVICES':'-1','Q4_TOKEN_JOURNAL':str(OUT/(phase+'-tokens.jsonl'))}
        with native.NativeRPC(2,phase+'-runtime.log',gpu_layers=0,context_limit=4096,environment_overrides=env) as worker:
            threads=worker.ask({'op':'set_cpu_threads','decode':2,'prefill':2})
            if threads!={'decode':2,'prefill':2}: raise ValueError('CPU thread limit changed')
            info=worker.ask({'op':'model_info'}); template=native.template(info); rendered=native.render(template,case['prompt'])
            if hashlib.sha256(info['template'].encode()).hexdigest()!=spec['template_sha256'] or info['loops']!=2: raise ValueError('registered runtime template changed')
            if info_ref is None: info_ref=info
            elif info['template']!=info_ref['template'] or info['loops']!=2: raise ValueError('runtime template or loops changed')
            request={'id':phase,'rendered':rendered,'generate':20}
            if phase=='resume': request.update({'generate':10,'resume_ids':results['cold']['generated_ids'][:10]})
            if phase=='replay_only': request.update({'generate':0,'resume_ids':results['cold']['generated_ids']})
            results[phase]=worker.ask(request)
            if results[phase]['id']!=phase or results[phase]['loops']!=2: raise ValueError('runtime receipt identity changed')
    def journal(phase): return [json.loads(s) for s in (OUT/(phase+'-tokens.jsonl')).read_text().splitlines()]
    cold=results['cold']['generated_ids']; resumed=results['resume']['generated_ids']; stock_ids=results['stock']['generated_ids']
    c=journal('cold'); r=journal('resume')
    replay=results['replay_only']['generated_ids']; replay_journal=journal('replay_only')
    equal=(cold==stock_ids==resumed==replay and not replay_journal and [x['token'] for x in c]==cold and [x['index'] for x in c]==list(range(1,21))
           and [x['token'] for x in r]==cold[10:] and [x['index'] for x in r]==list(range(11,21))
           and results['cold']['full_head_fingerprint']==results['stock']['full_head_fingerprint'])
    result={'status':'passed' if equal else 'failed','token_count':len(cold),'stock_cold_resume_tokens_equal':cold==stock_ids==resumed==replay, 'replay_only_journal_empty':not replay_journal,
      'initial_head_fingerprint_equal':results['cold']['full_head_fingerprint']==results['stock']['full_head_fingerprint'],
      'journal_index_and_token_match':([x['token'] for x in c]==cold and [x['token'] for x in r]==cold[10:]),
      'cases_sha256':sha(source/'cases.json'),'model_sha256':sha(native.MODEL),'new_binary_sha256':sha(new),'new_source_sha256':sha(ROOT/'q4_long_boolean_cpu.cpp'),
      'stock_binary_sha256':sha(stock),'scope':'Twenty-token greedy CPU replay, prefix-resume and full-prefix replay-only checks; does not establish long-context or CUDA parity.'}
    (OUT/'result.json').write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps(result),flush=True)
    if not equal: raise ValueError('journalled runtime preflight failed')
if __name__=='__main__': main()
