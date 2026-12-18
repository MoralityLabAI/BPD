"""Run Dory live inside a bounded unary TRM composite inference step."""
from pathlib import Path
import ctypes,hashlib,json,os,queue,shutil,subprocess,sys,threading,time
import numpy as np
import torch

root=Path(__file__).resolve().parent.parent;checkout=root/'work/fdn07-checkout'
sys.path.insert(0,str(checkout));sys.path.insert(0,str(root/'work'))
import research.bpd_foundations.fdn07.consistency as gym
from live_dory_model import LiveDoryComponent,LiveDoryTRM

out=Path('D:/Codex/fdn07-live-dory-20261208');spec=json.loads((out/'registration.json').read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
training=json.loads((out/'native-training.json').read_text())
assert sha(out/'native-model.pt')==training['model_sha256'] and sha(out/'native-training-raw.npz')==training['raw_sha256']
assert (out/'unit-v2.exit').read_text().strip()=='0'
assert not (out/'live-results.json').exists() and not (out/'live-failure.json').exists()
torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
checkpoint=torch.load(out/'native-model.pt',map_location='cpu',weights_only=False)
m=gym.PureSudokuTRM(hidden_size=32,num_heads=4,l_layers=1,h_cycles=1,l_cycles=1,puzzle_emb_len=1,seq_len=1).cpu().float()
m.load_state_dict(checkpoint['state_dict']);m.eval();m.requires_grad_(False)
weight=hashlib.sha256()
for k,v in sorted(m.state_dict().items()):weight.update(k.encode());weight.update(v.contiguous().numpy().tobytes())
assert weight.hexdigest()==training['result']['weight_sha256']==checkpoint['weight_sha256']
tokens=torch.tensor(checkpoint['tokens']); policy=torch.as_tensor(checkpoint['maximin6_policy'])
with np.load(out/'native-training-raw.npz',allow_pickle=False) as z:
    registered_logits=z['maximin6_logits'].copy();registered_cf=z['counterfactual'].copy()
_,singular,vh=torch.linalg.svd(m.lm_head.weight.double(),full_matrices=False)
basis=vh[singular>1e-8*singular[0]]
def null(x):return x-(x@basis.T)@basis
roster=gym.roster(3);words=[tuple(w) for w in spec['words']]
assert len(words)==6 and all(w in gym.WORDS for w in words)

class MemoryStatus(ctypes.Structure):
    _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong),('total_phys',ctypes.c_ulonglong),('avail_phys',ctypes.c_ulonglong),
              ('total_page',ctypes.c_ulonglong),('avail_page',ctypes.c_ulonglong),('total_virtual',ctypes.c_ulonglong),
              ('avail_virtual',ctypes.c_ulonglong),('avail_extended',ctypes.c_ulonglong)]
def available_memory():
    status=MemoryStatus();status.length=ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):raise OSError('memory query failed')
    return status.avail_phys

class StreamingDory:
    def __init__(self):
        exe='C:/Users/patri/Documents/Codex/2026-11-28/get-dor/work/vramorama/target/release/vramorama.exe'
        script='/mnt/c/Users/patri/Documents/Codex/2026-12-07/dory-finished-at-11-34-p/work/run_q4_dory_live_stream.sh'
        cmd=[exe,'run','--vram','2G','--owner','fdn07-live-dory','--wait','1200','--max-commit','80','--guard-power','60','--allow-display-off',
             '--','wsl.exe','-d','Ubuntu','-u','root','--','bash',script]
        self.log=(out/'native-runtime.log').open('xb');self.raw=(out/'live-dory.jsonl').open('x',encoding='utf8',newline='\n')
        self.requests=(out/'live-requests.jsonl').open('x',encoding='utf8',newline='\n')
        self.telemetry=(out/'telemetry.jsonl').open('x',encoding='utf8',newline='\n');self.noise=(out/'backend-noise.log').open('x',encoding='utf8')
        self.proc=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.log,text=True,encoding='utf8',bufsize=1)
        self.queue=queue.Queue();self.calls=0;self.last_check=0.;self.hot_since=None
        def reader():
            try:
                for line in self.proc.stdout:self.queue.put(line)
            finally:self.queue.put(None)
        self.thread=threading.Thread(target=reader,daemon=True);self.thread.start()
    def guard(self):
        now=time.monotonic()
        if now-self.last_check<5:return
        self.last_check=now
        r=subprocess.run(['nvidia-smi','--query-gpu=memory.used,memory.free,temperature.gpu,utilization.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=10,check=True)
        used,free,temp,util=map(float,r.stdout.strip().split(','))
        mem=available_memory();disk_c=shutil.disk_usage('C:/').free;disk_d=shutil.disk_usage('D:/').free
        self.telemetry.write(json.dumps({'time':time.time(),'gpu_used_mib':used,'gpu_free_mib':free,'gpu_c':temp,'gpu_util_pct':util,
                                         'host_available_bytes':mem,'c_free_bytes':disk_c,'d_free_bytes':disk_d})+'\n');self.telemetry.flush()
        self.hot_since=(self.hot_since or now) if temp>=92 else None
        if mem<3*1024**3 or disk_c<1024**3 or disk_d<1.5*1024**3:raise RuntimeError('resource reserve reached')
        if self.hot_since is not None and now-self.hot_since>=90:raise RuntimeError('sustained GPU temperature limit reached')
    def infer(self,request):
        assert self.proc.poll() is None
        self.requests.write(json.dumps(request,separators=(',',':'))+'\n');self.requests.flush()
        self.proc.stdin.write(json.dumps(request,separators=(',',':'))+'\n');self.proc.stdin.flush()
        start=time.monotonic()
        while True:
            self.guard()
            if time.monotonic()-start>300:raise TimeoutError('Dory forward timed out')
            try:line=self.queue.get(timeout=1)
            except queue.Empty:continue
            if line is None:raise RuntimeError('native Dory exited before response')
            if not line.startswith('{'):
                self.noise.write(line);self.noise.flush();continue
            row=json.loads(line)
            if row.get('id')!=request['id'] or row.get('loops')!=2:raise ValueError('unexpected Dory response')
            self.calls+=1
            self.raw.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n');self.raw.flush();os.fsync(self.raw.fileno())
            return row
    def close(self):
        try:
            if self.proc.stdin and not self.proc.stdin.closed:self.proc.stdin.close()
            code=self.proc.wait(timeout=60)
            if code:raise RuntimeError('Dory runtime returned '+str(code))
        finally:
            if self.proc.poll() is None:self.proc.terminate()
            self.raw.close();self.requests.close();self.telemetry.close();self.noise.close();self.log.close()

names=('I','X')
def request(initial,prefix,word_so_far,identifier):
    prior=', '.join(names[i] for i in prefix);after=', '.join(names[i] for i in word_so_far)
    prompt=(f'One bit begins as {initial}. I keeps it unchanged and X flips it. '
            f'Apply the history {prior} in order, then invert the bit once. '
            f'From that intervened state apply {after} in order. Which bit results? '
            'A = 0; B = 1. Reply ANSWER: followed by A or B.')
    rendered=f'<|im_start|>system\n<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think></think>\nANSWER:'
    return {'id':identifier,'rendered':rendered,'options':['A','B']}

backend=None;records=[];start_time=time.monotonic();native_parity=0.;dose_error=0.;repeat_error=None;repeat_head=None
try:
    backend=StreamingDory();component=LiveDoryComponent(backend,spec['projection_seed']);model=LiveDoryTRM(m,component,spec['residual_input_norm_fraction'])
    first=request(spec['starts'][0],spec['prefixes'][0],words[0],'repeat-probe');repeat=backend.infer(first)
    random_gen=torch.Generator().manual_seed(spec['random_seed'])
    with torch.no_grad():
        for prefix_index,prefix in enumerate(spec['prefixes']):
            for initial in spec['starts']:
                context_index=prefix_index*len(spec['starts'])+spec['starts'].index(initial)
                idx=roster.index((initial,tuple(prefix)));h,l,s=gym.roll(m,[roster[idx]],tokens)[-1]
                t=1-s;eh,el=gym.edit(h.double(),l.double(),policy[t],null);h0,l0=eh.float(),el.float()
                prior=gym.future(m,h0,l0,tokens,gym.WORDS).numpy()[0]
                err=float(np.max(np.abs(prior-registered_logits[idx])));native_parity=max(native_parity,err)
                if err>1e-5:raise ValueError('restored native policy parity failed')
                for wi,word in enumerate(words):
                    arms={name:(h0.clone(),l0.clone()) for name in ('baseline','dory','wrong_history','random')};certs={name:[] for name in arms}
                    for j,op in enumerate(word):
                        actual=request(initial,prefix,word[:j+1],f'dory-{context_index}-{wi}-{j}')
                        wrong=request(1-initial,prefix,word[:j+1],f'wrong-{context_index}-{wi}-{j}')
                        for name in arms:
                            prompt=actual if name=='dory' else wrong if name=='wrong_history' else None
                            h1,l1,cert=model(*arms[name],tokens[op+2].reshape(1,1),name,prompt,random_gen)
                            arms[name]=(h1,l1);certs[name].append(cert)
                            dose_error=max(dose_error,abs(cert['actual_norm']-cert['requested_norm']))
                        if context_index==0 and wi==0 and j==0:
                            rows=[json.loads(x) for x in (out/'live-dory.jsonl').read_text().splitlines()]
                            actual_row=next(x for x in rows if x['id']==actual['id'])
                            repeat_error=max(abs(a-b) for a,b in zip(repeat['states']['l_out-95'],actual_row['states']['l_out-95']))
                            repeat_head=repeat['full_head_fingerprint']==actual_row['full_head_fingerprint']
                            if repeat_error>1e-4 or not repeat_head:raise ValueError('live Dory repeatability check failed')
                    target=int(registered_cf[idx,gym.WORDS.index(word)])
                    values={}
                    for name,(h1,l1) in arms.items():
                        logits=gym.head(m,h1)[0,-1];pred=int(logits.argmax())
                        values[name]={'prediction':pred,'correct':int(pred==target),'target':target,'logits':logits.tolist(),
                                      'h_difference_from_baseline':float((h1-arms['baseline'][0]).abs().max()),
                                      'l_difference_from_baseline':float((l1-arms['baseline'][1]).abs().max()),'doses':certs[name]}
                    records.append({'context':context_index,'initial':initial,'prefix':prefix,'word':list(word),'arms':values})
                    print(json.dumps({'contexts_completed':context_index,'words_completed':len(records),'of':24,'dory_calls':backend.calls}),flush=True)
    assert len(records)==24 and backend.calls==81 and repeat_error is not None and dose_error<=1e-5
    backend.close();backend=None
    log=(out/'native-runtime.log').read_text(errors='replace')
    if 'offloaded 4/113 layers to GPU' not in log or 'CUDA0' not in log:raise ValueError('GPU offload was not verified')
    summary={}
    for arm in ('baseline','dory','wrong_history','random'):
        total=sum(r['arms'][arm]['correct'] for r in records)
        all6=sum(all(r['arms'][arm]['correct'] for r in records if r['context']==i) for i in range(4))
        summary[arm]={'correct':total,'total':24,'all_six':all6,'contexts':4}
    receipt={'status':'complete','scope':spec['scope'],'model_seed':spec['seed'],'weights_sha256':weight.hexdigest(),
             'dory_model_sha256':spec['model_sha256'],'native_raw_sha256':sha(out/'live-dory.jsonl'),'requests_sha256':sha(out/'live-requests.jsonl'),
             'gpu_log_sha256':sha(out/'native-runtime.log'),'dory_calls':81,'dory_repeat_max_error':repeat_error,
             'repeat_fingerprint_matches':repeat_head,'restored_native_logits_max_error':native_parity,
             'max_input_residual_norm_error':dose_error,'summary':summary,'records':records,'wall_seconds':time.monotonic()-start_time,
             'source_sha256':sha(Path(__file__)),'bridge_sha256':sha(root/'work/live_dory_model.py'),
             'reader_sha256':sha(root/'work/q4_dory_live_stream')}
    (out/'live-results.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps({'status':'complete','summary':summary,'calls':81,'wall_seconds':receipt['wall_seconds']}),flush=True)
except Exception as exc:
    if backend is not None:
        try:backend.close()
        except Exception as stop:print('runtime cleanup error:',repr(stop),file=sys.stderr)
    (out/'live-failure.json').write_text(json.dumps({'error':repr(exc),'completed_words':len(records),'records':records},indent=2)+'\n')
    raise
