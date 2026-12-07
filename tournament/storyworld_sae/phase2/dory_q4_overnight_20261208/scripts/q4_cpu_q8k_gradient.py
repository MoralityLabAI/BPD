"""CPU-native Q8_K head finite-perturbation and surrogate-direction gate."""
import hashlib,json,os,subprocess,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
OUT=ROOT.parent/'outputs/q4-cpu-q8k-gradient'
HEAD=ROOT.parent/'outputs/q4-cpu-native-head'
OLD=ROOT.parent/'outputs/q4-head-gradient'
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
def main():
    gate=json.loads((HEAD/'q8k-result.json').read_text()); old=json.loads((OLD/'registration.json').read_text())
    if gate['status']!='passed' or sha(MODEL)!=gate['model_sha256'] or sha(HEAD/'native.jsonl')!=gate['native_sha256'] or sha(ROOT/'q4_head_probe')!=old['probe_binary_sha256']:
        raise ValueError('CPU Q8_K head gate or source identity changed')
    first=json.loads((HEAD/'native.jsonl').read_text().splitlines()[0]); h=np.asarray(first['states']['result_norm'],dtype=np.float32)
    rng=np.random.default_rng(old['seed']); directions=rng.standard_normal((3,len(h))).astype(np.float32)
    directions/=np.linalg.norm(directions,axis=1,keepdims=True); hn=float(np.linalg.norm(h))
    prompt=json.loads((OLD/'initial.jsonl').read_text())['rendered']; radii=(.03,.1)
    plan=[{'id':'noop','rendered':prompt,'options':[],'writes':{'result_norm':h.tolist()}}]
    for i,v in enumerate(directions):
        for radius in radii:
            for sign in (-1,1):
                modified=(h+np.float32(sign*radius*hn)*v).astype(np.float32)
                plan.append({'id':f'd{i}-r{radius}-s{sign}','rendered':prompt,'options':[],'writes':{'result_norm':modified.tolist()}})
    OUT.mkdir(parents=True,exist_ok=False)
    with (OUT/'perturbations.jsonl').open('x',encoding='utf8',newline='\n') as f:
        for x in plan: f.write(json.dumps(x,separators=(',',':'))+'\n')
    env={**os.environ,'CUDA_VISIBLE_DEVICES':'-1','LD_LIBRARY_PATH':str(RUNTIME/'cuda/lib')+':/usr/lib/wsl/lib','GGML_CUDA_DISABLE_GRAPHS':'1'}
    with (OUT/'native.jsonl').open('xb') as f,(OUT/'native.log').open('xb') as log:
        p=subprocess.run([str(ROOT/'q4_head_probe'),str(MODEL),'2','0',str(OUT/'perturbations.jsonl'),'512'],stdout=f,stderr=log,env=env,timeout=3600)
    if p.returncode: raise RuntimeError('native CPU perturbation probe failed')
    rows=[json.loads(s) for s in (OUT/'native.jsonl').read_text().splitlines()]
    if len(rows)!=len(plan) or [r['id'] for r in rows]!=[r['id'] for r in plan]: raise ValueError('native perturbation receipt mismatch')
    allrows=[first,*rows]; logits=np.asarray([r['full_logits'] for r in allrows],dtype=np.float32)
    hidden=np.asarray([r['states']['result_norm'] for r in allrows],dtype=np.float32)
    blocks=hidden.reshape(len(hidden),-1,256); idx=np.abs(blocks).argmax(axis=2)
    signed=np.take_along_axis(blocks,idx[:,:,None],axis=2)
    iscale=np.divide(np.float32(-127),signed,out=np.zeros_like(signed),where=signed!=0)
    scaled=(blocks*iscale).astype(np.float32)
    nearest=((scaled+np.float32(12582912.)).astype(np.float32).view(np.int32)&np.int32(0x007fffff))-np.int32(0x00400000)
    quant=np.minimum(nearest,127).astype(np.int8)
    d=np.divide(np.float32(1.),iscale,out=np.zeros_like(iscale),where=iscale!=0)
    xq=(quant.astype(np.float32)*d).reshape(hidden.shape)
    reader=gguf.GGUFReader(MODEL); ts={t.name:t for t in reader.tensors if t.name in ('output.weight','output_scale.weight')}
    weights=ts['output.weight']; scales=np.asarray(ts['output_scale.weight'].data,dtype=np.float32)/np.float32(reader.fields['dory.init_std'].contents())
    target=old['target_token']; scores=logits[0].astype(np.float64); probs=np.exp(scores-np.max(scores)); probs/=probs.sum(); probs[target]-=1
    gradient=np.zeros(len(h),dtype=np.float64); predicted=np.empty_like(logits)
    for start in range(0,len(scales),1024):
        end=min(start+1024,len(scales)); W=dequantize(weights.data[start:end],weights.tensor_type)
        predicted[:,start:end]=(W@xq.T).T*scales[start:end]
        gradient+=W.T.astype(np.float64)@(probs[start:end]*scales[start:end])
    delta=predicted.astype(np.float64)-logits.astype(np.float64); maximum=float(np.abs(delta).max()); rms=float(np.sqrt(np.mean(delta*delta)))
    noop=(first['full_head_fingerprint']==rows[0]['full_head_fingerprint'] and first['states']==rows[0]['states'])
    argmax=bool(np.all(np.argmax(predicted,axis=1)==np.argmax(logits,axis=1)))
    def ce(a):
        a=a.astype(np.float64); m=a.max(); return float(m+np.log(np.exp(a-m).sum())-a[target])
    losses=[ce(a) for a in logits]; lookup={r['id']:i+1 for i,r in enumerate(rows)}; trials=[]
    for i in range(3):
        for radius in radii:
            lo=lookup[f'd{i}-r{radius}-s-1']; hi=lookup[f'd{i}-r{radius}-s1']
            shift=hidden[hi].astype(np.float64)-hidden[lo].astype(np.float64)
            prediction=float(gradient@shift); observed=losses[hi]-losses[lo]
            rel=abs(observed-prediction)/max(abs(observed),1e-12)
            trials.append({'direction':i,'radius':radius,'observed_loss_difference':observed,'surrogate_prediction':prediction,
                           'relative_error':rel,'resolved_sign_correct':bool(abs(observed)>=.0001 and observed*prediction>0 and rel<=.35)})
    passed_dirs=sum(any(t['resolved_sign_correct'] for t in trials if t['direction']==i) for i in range(3))
    forward=noop and argmax and maximum<=.0001 and rms<=.00001
    result={'forward_gate':'passed' if forward else 'failed','surrogate_finite_gate':'passed' if passed_dirs>=2 else 'failed',
      'noop_equal':noop,'argmax_equal':argmax,'max_abs':maximum,'rms':rms,'directions_with_resolved_match':passed_dirs,'trials':trials,
      'head_gate_sha256':sha(HEAD/'q8k-result.json'),'native_receipts_sha256':sha(OUT/'native.jsonl'),
      'scope':'One CPU-native Q4 prompt and three directions at radii .03 and .1. Straight-through Q8_K surrogate only; not native end-to-end backpropagation or BF16 transfer.'}
    (OUT/'result.json').write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps(result),flush=True)
    if not forward or passed_dirs<2: raise ValueError('CPU Q8_K finite-perturbation gate failed')
if __name__=='__main__': main()
