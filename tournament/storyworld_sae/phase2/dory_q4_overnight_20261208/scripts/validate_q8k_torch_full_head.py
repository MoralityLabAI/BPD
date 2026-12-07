"""Compare the exact torch training quantizer with native CPU head receipts."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parent
OUT=ROOT.parent/'outputs/q4-cpu-q8k-gradient'
HEAD=ROOT.parent/'outputs/q4-cpu-native-head'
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
    gate=json.loads((OUT/'result.json').read_text())
    if gate['forward_gate']!='passed' or gate['surrogate_finite_gate']!='passed' or sha(OUT/'native.jsonl')!=gate['native_receipts_sha256']:
        raise ValueError('finite gate or receipts changed')
    rows=[json.loads((HEAD/'native.jsonl').read_text().splitlines()[0])]+[json.loads(s) for s in (OUT/'native.jsonl').read_text().splitlines()]
    states=np.asarray([r['states']['result_norm'] for r in rows],dtype=np.float32)
    expected=np.asarray([r['full_logits'] for r in rows],dtype=np.float32)
    b=torch.from_numpy(states).reshape(-1,10,256); idx=b.abs().argmax(dim=2,keepdim=True); signed=b.gather(2,idx)
    inv=torch.where(signed!=0,-127./signed,torch.zeros_like(signed)); q=torch.round(b*inv).clamp(max=127)
    d=torch.where(inv!=0,1./inv,torch.zeros_like(inv)); reconstructed=(q*d).reshape(states.shape).numpy()
    reader=gguf.GGUFReader(MODEL); ts={t.name:t for t in reader.tensors if t.name in ('output.weight','output_scale.weight')}
    weights=ts['output.weight']; scale=np.asarray(ts['output_scale.weight'].data,dtype=np.float32)/np.float32(reader.fields['dory.init_std'].contents())
    actual=np.empty_like(expected)
    for start in range(0,len(scale),1024):
        end=min(start+1024,len(scale)); W=dequantize(weights.data[start:end],weights.tensor_type)
        actual[:,start:end]=(W@reconstructed.T).T*scale[start:end]
    delta=actual.astype(np.float64)-expected.astype(np.float64); maximum=float(np.abs(delta).max()); rms=float(np.sqrt(np.mean(delta*delta)))
    same=bool(np.array_equal(np.argmax(actual,axis=1),np.argmax(expected,axis=1)))
    passed=maximum<=.0001 and rms<=.00001 and same
    result={'status':'passed' if passed else 'failed','states':len(rows),'max_abs':maximum,'rms':rms,'all_argmax_equal':same,
      'native_receipts_sha256':sha(OUT/'native.jsonl'),'finite_gate_sha256':sha(OUT/'result.json'),
      'scope':'Full-vocabulary CPU Q8_K head replay using torch training quantization on 14 native perturbation states; same original numeric tolerances, not a new threshold.'}
    (OUT/'torch-full-head-parity.json').write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps(result))
    if not passed: raise ValueError('torch CPU Q8_K full-head parity failed')
if __name__=='__main__': main()
