"""Check full-vocabulary CPU Q8 head replay and surrogate gradient against native receipts."""
import hashlib,json,sys,time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parent
OUT=ROOT.parent/'outputs/q4-cpu-head-preflight'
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
    torch.set_num_threads(2)
    source=ROOT.parent/'outputs/q4-head-gradient'
    previous=json.loads((source/'result.json').read_text())
    reg=json.loads((source/'registration.json').read_text())
    if sha(MODEL)!=reg['checkpoint_sha256'] or previous['forward_gate']!='passed' or previous['surrogate_finite_gate']!='passed': raise ValueError('source gate or checkpoint mismatch')
    native=json.loads((source/'initial-native.jsonl').read_text().splitlines()[0])
    h=np.asarray(native['states']['result_norm'],dtype=np.float32); expected=np.asarray(native['full_logits'],dtype=np.float32)
    reader=gguf.GGUFReader(MODEL); ts={t.name:t for t in reader.tensors if t.name in ('output.weight','output_scale.weight')}
    qt=ts['output.weight']; n=ts['output_scale.weight'].data.shape[0]
    W=torch.empty((n,2560),dtype=torch.float32)
    t0=time.monotonic()
    for start in range(0,n,1024):
        end=min(start+1024,n); W[start:end].copy_(torch.from_numpy(dequantize(qt.data[start:end],qt.tensor_type)))
    load_seconds=time.monotonic()-t0
    scale=torch.as_tensor(np.asarray(ts['output_scale.weight'].data,dtype=np.float32).copy())/float(reader.fields['dory.init_std'].contents())
    def head(x):
        block=x.reshape(-1,80,32); d=block.abs().amax(dim=-1,keepdim=True)/127.
        ratio=torch.where(d>0,block/torch.clamp_min(d,1e-30),torch.zeros_like(block))
        q=(torch.sign(ratio)*torch.floor(ratio.abs()+.5)*d.to(torch.float16).float()).reshape_as(x)
        return F.linear(x+(q-x).detach(),W)*scale
    x=torch.tensor(h[None,:],requires_grad=True); t0=time.monotonic(); logits=head(x)
    loss=F.cross_entropy(logits,torch.tensor([reg['target_token']])); loss.backward()
    step_seconds=time.monotonic()-t0
    actual=logits.detach().numpy()[0]; delta=actual.astype(np.float64)-expected.astype(np.float64)
    max_abs=float(np.abs(delta).max()); rms=float(np.sqrt(np.mean(delta*delta)))
    rng=np.random.default_rng(reg['seed']); dirs=rng.standard_normal((3,len(h))).astype(np.float32)
    dirs/=np.linalg.norm(dirs,axis=1,keepdims=True)
    dots=(dirs.astype(np.float64)@x.grad.detach().numpy()[0].astype(np.float64)).tolist()
    refs=[next(t['gradient_dot_unit'] for t in previous['trials'] if t['direction']==i) for i in range(3)]
    dot_abs=[abs(a-b) for a,b in zip(dots,refs)]
    passed=max_abs<=.0001 and rms<=.00001 and int(np.argmax(actual))==int(np.argmax(expected)) and max(dot_abs)<.001
    OUT.mkdir(parents=True,exist_ok=True)
    result={'status':'passed' if passed else 'failed','max_abs':max_abs,'rms':rms,
            'argmax_equal':bool(np.argmax(actual)==np.argmax(expected)),'gradient_dot_cpu':dots,
            'gradient_dot_reference':refs,'gradient_dot_absolute_difference':dot_abs,
            'head_load_seconds':load_seconds,'one_full_head_forward_backward_seconds':step_seconds,
            'model_sha256':sha(MODEL),'native_receipt_sha256':sha(source/'initial-native.jsonl'),
            'gradient_gate_sha256':sha(source/'result.json'),
            'scope':'CPU Q8 straight-through head reconstruction; matched to one saved native Q4 prompt and three previously tested directions. Not native end-to-end backpropagation or BF16 transfer.'}
    (OUT/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result),flush=True)
    if not passed: raise ValueError('CPU head preflight failed')
if __name__=='__main__': main()
