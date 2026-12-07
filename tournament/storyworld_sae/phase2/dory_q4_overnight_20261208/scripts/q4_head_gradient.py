"""Prospective Q4 full-head replay and finite perturbation engineering test."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
OUT = ROOT.parent / 'outputs' / 'q4-head-gradient'
SHA = '7c70b0d949722201a5af6bc42c1d2552a300901d93d194f13c3fe1fb1cea3cab'
SEED = 473829
RADII = (.003, .01, .03, .1)
TARGET = 22177  # fixed from the earlier exposed engineering head diagnostic

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8<<20),b''): h.update(block)
    return h.hexdigest()

def write(path,value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf8')

def register():
    OUT.mkdir(parents=True,exist_ok=False)
    prompt = '<|im_start|>system\n<|im_end|>\n<|im_start|>user\nWrite one short sentence welcoming a visitor.\n<|im_end|>\n<|im_start|>assistant\n<think></think>\n'
    row = {'id':'independent-head-base','rendered':prompt,'options':[]}
    (OUT/'initial.jsonl').write_text(json.dumps(row)+'\n',encoding='utf8')
    write(OUT/'registration.json',{'schema':'dory-q4-head-perturbation-v1','checkpoint_sha256':SHA,
          'runner_sha256':digest(Path(__file__)),'probe_source_sha256':digest(ROOT/'q4_head_probe.cpp'),
          'probe_binary_sha256':digest(ROOT/'q4_head_probe'),'initial_sha256':digest(OUT/'initial.jsonl'),
          'seed':SEED,'directions':3,'relative_radii':RADII,'target_token':TARGET,
          'forward_gate':'Across every perturbation, full-vocabulary max absolute error <= 0.0001, RMS <= 0.00001 and identical top token; exact same-value no-op parity.',
          'surrogate_gate':'At least 2 of 3 fixed directions have a sign-correct central loss secant, signal >= 0.0001, relative error <= 0.35 at one registered radius.',
          'scope':'Post-hoc Q8 emulation tested on a new engineering prompt. Straight-through derivative is a surrogate; this is not native model-backward qualification or BF16 transfer.'})
    print('registered independent head and finite-perturbation test',flush=True)

def run():
    import numpy as np
    runtime = Path('/var/tmp/codex-dory-q4-1000-98a74c97ea09ac72f6ceda1559808fc0a2f447ce')
    sys.path.insert(0,str(runtime/'llama.cpp-98a74c97ea09ac72f6ceda1559808fc0a2f447ce'/'gguf-py'))
    import gguf
    from gguf.quants import dequantize
    spec = json.loads((OUT/'registration.json').read_text())
    model = runtime/'storyworld'/'sprite-dory-Q4_K_M.gguf'
    if (digest(model)!=SHA or digest(Path(__file__))!=spec['runner_sha256'] or digest(OUT/'initial.jsonl')!=spec['initial_sha256']
            or digest(ROOT/'q4_head_probe.cpp')!=spec['probe_source_sha256'] or digest(ROOT/'q4_head_probe')!=spec['probe_binary_sha256']):
        raise ValueError('registered model, prompt or probe source changed')
    env = {**os.environ,'LD_LIBRARY_PATH':str(runtime/'cuda/lib')+':/usr/lib/wsl/lib','GGML_CUDA_DISABLE_GRAPHS':'1'}
    def native(input_path,stem):
        with (OUT/(stem+'.jsonl')).open('xb') as out, (OUT/(stem+'.log')).open('xb') as log:
            p=subprocess.run([str(ROOT/'q4_head_probe'),str(model),'2','113',str(input_path),'512'],stdout=out,stderr=log,env=env,timeout=900)
        if p.returncode: raise RuntimeError(f'{stem} exit {p.returncode}')
        return [json.loads(s) for s in (OUT/(stem+'.jsonl')).read_text().splitlines()]
    initial=native(OUT/'initial.jsonl','initial-native')
    if len(initial)!=1: raise ValueError('missing initial capture')
    first=initial[0]
    h=np.asarray(first['states']['result_norm'],dtype=np.float32)
    hn=float(np.linalg.norm(h))
    rng=np.random.default_rng(SEED)
    vectors=rng.standard_normal((3,len(h))).astype(np.float32)
    vectors/=np.linalg.norm(vectors,axis=1,keepdims=True)
    prompt=json.loads((OUT/'initial.jsonl').read_text())['rendered']
    plan=[{'id':'noop','rendered':prompt,'options':[],'writes':{'result_norm':h.tolist()}}]
    for i,v in enumerate(vectors):
        for radius in RADII:
            for sign in (-1,1):
                modified=(h+np.float32(sign*radius*hn)*v).astype(np.float32)
                plan.append({'id':f'd{i}-r{radius}-s{sign}','rendered':prompt,'options':[],
                             'writes':{'result_norm':modified.tolist()}})
    with (OUT/'perturbations.jsonl').open('x',encoding='utf8') as f:
        for item in plan: f.write(json.dumps(item,separators=(',',':'))+'\n')
    rows=native(OUT/'perturbations.jsonl','perturbed-native')
    if len(rows)!=len(plan) or any(a['id']!=b['id'] for a,b in zip(plan,rows)):
        raise ValueError('missing or reordered native perturbations')
    allrows=[first,*rows]
    native_logits=np.asarray([row['full_logits'] for row in allrows],dtype=np.float32)
    hidden=np.asarray([row['states']['result_norm'] for row in allrows],dtype=np.float32)
    if not np.isfinite(native_logits).all() or not np.isfinite(hidden).all(): raise ValueError('nonfinite native data')
    group=hidden.reshape(len(hidden),-1,32)
    scale=np.max(np.abs(group),axis=2,keepdims=True)/np.float32(127)
    ratio=np.divide(group,scale,out=np.zeros_like(group),where=scale!=0)
    rounded=np.sign(ratio)*np.floor(np.abs(ratio)+np.float32(.5))
    xq=(rounded*scale.astype(np.float16).astype(np.float32)).reshape(hidden.shape)
    reader=gguf.GGUFReader(model)
    ts={t.name:t for t in reader.tensors if t.name in ('output.weight','output_scale.weight')}
    head=ts['output.weight']; scales=np.asarray(ts['output_scale.weight'].data,dtype=np.float32)
    init=np.float32(reader.fields['dory.init_std'].contents()); scales=scales/init
    scores=native_logits[0].astype(np.float64); probs=np.exp(scores-np.max(scores)); probs/=probs.sum(); probs[TARGET]-=1
    gradient=np.zeros(len(h),dtype=np.float64)
    prediction=np.empty_like(native_logits)
    for start in range(0,len(scales),1024):
        end=min(start+1024,len(scales)); matrix=dequantize(head.data[start:end],head.tensor_type)
        prediction[:,start:end]=(matrix@xq.T).T*scales[start:end]
        gradient+=matrix.T.astype(np.float64)@(probs[start:end]*scales[start:end])
    diff=prediction.astype(np.float64)-native_logits.astype(np.float64)
    maxerr=float(np.max(np.abs(diff))); rms=float(np.sqrt(np.mean(diff*diff)))
    argmax_equal=bool(np.all(np.argmax(prediction,axis=1)==np.argmax(native_logits,axis=1)))
    noop_equal=(first['full_head_fingerprint']==rows[0]['full_head_fingerprint'] and first['states']==rows[0]['states'])
    def ce(a):
        a=a.astype(np.float64); m=a.max(); return float(m+np.log(np.exp(a-m).sum())-a[TARGET])
    losses=[ce(a) for a in native_logits]
    trials=[]
    lookup={row['id']:i+1 for i,row in enumerate(rows)}
    for i,v in enumerate(vectors):
        dot=float(gradient@v.astype(np.float64))
        for radius in RADII:
            lo=lookup[f'd{i}-r{radius}-s-1']; hi=lookup[f'd{i}-r{radius}-s1']
            actual=hidden[hi].astype(np.float64)-hidden[lo].astype(np.float64)
            predicted=float(gradient@actual)
            signal=losses[hi]-losses[lo]
            rel=abs(signal-predicted)/max(abs(signal),1e-12)
            trials.append({'direction':i,'radius':radius,'gradient_dot_unit':dot,'actual_displacement_norm':float(np.linalg.norm(actual)),
                           'loss_difference':signal,'predicted_difference':predicted,'relative_error':rel,
                           'resolved_sign_correct':bool(abs(signal)>=.0001 and signal*predicted>0 and rel<=.35)})
    passed_dirs=sum(any(t['resolved_sign_correct'] for t in trials if t['direction']==i) for i in range(3))
    forward=bool(noop_equal and argmax_equal and maxerr<=.0001 and rms<=.00001)
    result={'forward_gate':'passed' if forward else 'failed','noop_equal':noop_equal,'argmax_equal':argmax_equal,
            'max_absolute_error':maxerr,'rms_error':rms,'surrogate_finite_gate':'passed' if passed_dirs>=2 else 'failed',
            'directions_with_resolved_match':passed_dirs,'gradient_kind':'straight-through Q8 surrogate; not native end-to-end gradient',
            'trials':trials,'native_receipts_sha256':digest(OUT/'perturbed-native.jsonl')}
    write(OUT/'result.json',result); print(json.dumps(result),flush=True)

if __name__=='__main__': {'register':register,'run':run}[sys.argv[1]]()
