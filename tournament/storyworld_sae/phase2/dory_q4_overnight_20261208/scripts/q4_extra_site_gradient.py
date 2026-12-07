"""Finite Q8_K head checks on three predeclared source-gym hidden states."""
import hashlib,json,os,subprocess,sys,time
from pathlib import Path
from uuid import uuid4
import numpy as np
ROOT=Path(__file__).resolve().parent
OUT=ROOT.parent/'outputs/q4-extra-site-gradient'
SRC=ROOT.parent/'outputs/q4-datagoblin-extra'
OLD=ROOT.parent/'outputs/q4-head-gradient'
HEAD=ROOT.parent/'outputs/q4-cpu-native-head/q8k-result.json'
GRAD=ROOT.parent/'outputs/q4-cpu-q8k-gradient/result.json'
RUNTIME=Path('/var/tmp/codex-dory-q4-1000-98a74c97ea09ac72f6ceda1559808fc0a2f447ce')
MODEL=RUNTIME/'storyworld/sprite-dory-Q4_K_M.gguf'
sys.path.insert(0,str(RUNTIME/'llama.cpp-98a74c97ea09ac72f6ceda1559808fc0a2f447ce/gguf-py'))
import gguf
from gguf.quants import dequantize
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''): h.update(b)
    return h.hexdigest()
def heartbeat(completed):
    p=Path(os.environ['Q4_CAPTURE_HEARTBEAT']); t=p.with_suffix('.tmp')
    t.write_text(json.dumps({'completed':completed,'unix_time':time.time()})+'\n')
    for i in range(200):
        try: t.replace(p); return
        except PermissionError:
            if i==199: raise
            time.sleep(.05)
def main():
    plan=json.loads((OUT/'plan.json').read_text()); capture=json.loads((SRC/'capture-result.json').read_text())
    if sha(Path(__file__))!=plan['runner_sha256']: raise ValueError('site-check runner changed')
    head=json.loads(HEAD.read_text()); grad=json.loads(GRAD.read_text()); old=json.loads((OLD/'registration.json').read_text())
    if capture['status']!='complete' or sha(SRC/'native.jsonl')!=capture['native_sha256'] or sha(SRC/'fit-captures.jsonl')!=capture['fit_captures_sha256']:
        raise ValueError('extra-gym capture changed')
    if head['status']!='passed' or grad['surrogate_finite_gate']!='passed' or sha(MODEL)!=head['model_sha256'] or sha(ROOT/'q4_head_probe')!=old['probe_binary_sha256'] or sha(OLD/'initial.jsonl')!=old['initial_sha256']:
        raise ValueError('source model or prior CPU head gate changed')
    native={r['id']:r for r in [json.loads(s) for s in (SRC/'native.jsonl').read_text().splitlines()]}
    prompt=json.loads((OLD/'initial.jsonl').read_text())['rendered']; rng=np.random.default_rng(plan['seed']); requests=[]; targets=[]
    for i,selection in enumerate(plan['selections']):
        row=native[selection['id']]; h=np.asarray(row['states'][selection['site']],dtype=np.float32)
        v=rng.standard_normal(len(h)).astype(np.float32); v/=np.linalg.norm(v); hn=float(np.linalg.norm(h))
        targets.append(capture['token_ids'][ord(selection['target_code'])-65])
        requests.append({'id':f's{i}-base','rendered':prompt,'options':[],'writes':{'result_norm':h.tolist()}})
        for radius in plan['relative_radii']:
            for sign in (-1,1):
                moved=(h+np.float32(sign*radius*hn)*v).astype(np.float32)
                requests.append({'id':f's{i}-r{radius}-s{sign}','rendered':prompt,'options':[],'writes':{'result_norm':moved.tolist()}})
    request=OUT/'perturbations.jsonl'; nativepath=OUT/'native.jsonl'
    if request.exists():
        if [json.loads(s) for s in request.read_text().splitlines()]!=requests: raise ValueError('registered perturbation plan changed')
    else:
        with request.open('x',encoding='utf8',newline='\n') as f:
            for r in requests: f.write(json.dumps(r,separators=(',',':'))+'\n')
    env={**os.environ,'CUDA_VISIBLE_DEVICES':'-1','LD_LIBRARY_PATH':str(RUNTIME/'cuda/lib')+':/usr/lib/wsl/lib','GGML_CUDA_DISABLE_GRAPHS':'1'}
    results=[json.loads(s) for s in nativepath.read_text().splitlines()] if nativepath.exists() else []
    if [r['id'] for r in results]!=[r['id'] for r in requests[:len(results)]]: raise ValueError('perturbation prefix mismatch')
    if len(results)<len(requests):
        runid=uuid4().hex[:10]; pending=OUT/f'pending-{runid}.jsonl'
        with pending.open('x',encoding='utf8',newline='\n') as f:
            for r in requests[len(results):]: f.write(json.dumps(r,separators=(',',':'))+'\n')
        heartbeat(len(results))
        with nativepath.open('a',encoding='utf8',newline='\n') as f,(OUT/f'native-{runid}.log').open('xb') as log:
            p=subprocess.Popen([str(ROOT/'q4_head_probe'),str(MODEL),'2','0',str(pending),'512'],stdout=subprocess.PIPE,stderr=log,text=True,encoding='utf8',env=env)
            try:
                for line in p.stdout:
                    row=json.loads(line)
                    if row['id']!=requests[len(results)]['id']: raise ValueError('native perturbation order mismatch')
                    f.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n'); f.flush(); os.fsync(f.fileno())
                    results.append(row); heartbeat(len(results)); print(json.dumps({'completed':len(results),'total':len(requests)}),flush=True)
                if p.wait(): raise RuntimeError('CPU-native site perturbation probe failed')
            finally:
                if p.poll() is None: p.terminate(); p.wait(timeout=15)
    if len(results)!=len(requests): raise ValueError('native perturbations incomplete')
    hidden=np.asarray([r['states']['result_norm'] for r in results],dtype=np.float32)
    if not all(np.array_equal(hidden[j],np.asarray(r['writes']['result_norm'],dtype=np.float32)) for j,r in enumerate(requests)):
        raise ValueError('native head write failed')
    logits=np.asarray([r['full_logits'] for r in results],dtype=np.float32)
    blocks=hidden.reshape(len(hidden),-1,256); idx=np.abs(blocks).argmax(axis=2); signed=np.take_along_axis(blocks,idx[:,:,None],axis=2)
    inv=np.divide(np.float32(-127),signed,out=np.zeros_like(signed),where=signed!=0); scaled=(blocks*inv).astype(np.float32)
    nearest=((scaled+np.float32(12582912.)).astype(np.float32).view(np.int32)&np.int32(0x007fffff))-np.int32(0x00400000)
    q=np.minimum(nearest,127).astype(np.int8); d=np.divide(np.float32(1.),inv,out=np.zeros_like(inv),where=inv!=0)
    xq=(q.astype(np.float32)*d).reshape(hidden.shape)
    reader=gguf.GGUFReader(MODEL); ts={t.name:t for t in reader.tensors if t.name in ('output.weight','output_scale.weight')}
    weights=ts['output.weight']; scales=np.asarray(ts['output_scale.weight'].data,dtype=np.float32)/np.float32(reader.fields['dory.init_std'].contents())
    lookup={r['id']:i for i,r in enumerate(results)}; base=[lookup[f's{i}-base'] for i in range(3)]
    probs=[]
    for j,target in zip(base,targets):
        z=logits[j].astype(np.float64); p=np.exp(z-z.max()); p/=p.sum(); p[target]-=1; probs.append(p)
    probs=np.stack(probs); gradient=np.zeros((3,hidden.shape[1]),dtype=np.float64); predicted=np.empty_like(logits)
    for start in range(0,len(scales),1024):
        end=min(start+1024,len(scales)); W=dequantize(weights.data[start:end],weights.tensor_type)
        predicted[:,start:end]=(W@xq.T).T*scales[start:end]
        gradient+=(W.T.astype(np.float64)@(probs[:,start:end]*scales[start:end]).T).T
    delta=predicted.astype(np.float64)-logits.astype(np.float64); maximum=float(np.abs(delta).max()); rms=float(np.sqrt(np.mean(delta*delta)))
    argmax=bool(np.array_equal(np.argmax(predicted,axis=1),np.argmax(logits,axis=1)))
    def ce(a,target):
        a=a.astype(np.float64); m=a.max(); return float(m+np.log(np.exp(a-m).sum())-a[target])
    trials=[]
    for i,target in enumerate(targets):
        for radius in plan['relative_radii']:
            lo=lookup[f's{i}-r{radius}-s-1']; hi=lookup[f's{i}-r{radius}-s1']
            shift=hidden[hi].astype(np.float64)-hidden[lo].astype(np.float64)
            pred=float(gradient[i]@shift); observed=ce(logits[hi],target)-ce(logits[lo],target)
            rel=abs(pred-observed)/max(abs(observed),1e-12)
            trials.append({'site_index':i,'radius':radius,'observed_loss_difference':observed,'surrogate_prediction':pred,
                           'relative_error':rel,'resolved_sign_correct':bool(abs(observed)>=.0001 and observed*pred>0 and rel<=.35)})
    passed_sites=sum(any(t['resolved_sign_correct'] for t in trials if t['site_index']==i) for i in range(3))
    forward=maximum<=.0001 and rms<=.00001 and argmax
    result={'forward_gate':'passed' if forward else 'failed','surrogate_finite_gate':'passed' if passed_sites>=2 else 'failed',
       'max_abs':maximum,'rms':rms,'argmax_equal':argmax,'resolved_sites':passed_sites,'trials':trials,
       'plan_sha256':sha(OUT/'plan.json'),'source_capture_sha256':sha(SRC/'capture-result.json'),'prior_head_gate_sha256':sha(HEAD),'prior_finite_gate_sha256':sha(GRAD),
       'native_receipts_sha256':sha(nativepath),'scope':plan['scope']}
    (OUT/'result.json').write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps(result),flush=True)
    if not forward or passed_sites<2: raise ValueError('site finite gate failed')
if __name__=='__main__': main()
