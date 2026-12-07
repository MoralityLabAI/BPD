"""Check native CPU Q4 output head against the existing Q8 lens-head reconstruction."""
import hashlib,json,os,subprocess,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
OUT=ROOT.parent/'outputs/q4-cpu-native-head'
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
    previous=json.loads((OLD/'registration.json').read_text())
    if sha(MODEL)!=previous['checkpoint_sha256'] or sha(ROOT/'q4_head_probe')!=previous['probe_binary_sha256'] or sha(OLD/'initial.jsonl')!=previous['initial_sha256']:
        raise ValueError('registered model or probe identity changed')
    OUT.mkdir(parents=True,exist_ok=False)
    env={**os.environ,'CUDA_VISIBLE_DEVICES':'-1','LD_LIBRARY_PATH':str(RUNTIME/'cuda/lib')+':/usr/lib/wsl/lib','GGML_CUDA_DISABLE_GRAPHS':'1'}
    with (OUT/'native.jsonl').open('xb') as out,(OUT/'native.log').open('xb') as log:
        p=subprocess.run([str(ROOT/'q4_head_probe'),str(MODEL),'2','0',str(OLD/'initial.jsonl'),'512'],stdout=out,stderr=log,env=env,timeout=1800)
    if p.returncode: raise RuntimeError('native CPU head probe failed: '+str(p.returncode))
    rows=[json.loads(s) for s in (OUT/'native.jsonl').read_text().splitlines()]
    if len(rows)!=1: raise ValueError('native CPU receipt missing')
    row=rows[0]; h=np.asarray(row['states']['result_norm'],dtype=np.float32); expected=np.asarray(row['full_logits'],dtype=np.float32)
    blocks=h.reshape(-1,32); d=np.max(np.abs(blocks),axis=1,keepdims=True)/np.float32(127)
    ratio=np.divide(blocks,d,out=np.zeros_like(blocks),where=d!=0)
    q=(np.sign(ratio)*np.floor(np.abs(ratio)+np.float32(.5))*d.astype(np.float16).astype(np.float32)).reshape(-1)
    reader=gguf.GGUFReader(MODEL); ts={t.name:t for t in reader.tensors if t.name in ('output.weight','output_scale.weight')}
    weights=ts['output.weight']; scale=np.asarray(ts['output_scale.weight'].data,dtype=np.float32)/np.float32(reader.fields['dory.init_std'].contents())
    actual=np.empty_like(expected)
    for start in range(0,len(scale),1024):
        end=min(start+1024,len(scale)); W=dequantize(weights.data[start:end],weights.tensor_type)
        actual[start:end]=(W@q)*scale[start:end]
    diff=actual.astype(np.float64)-expected.astype(np.float64); maximum=float(np.abs(diff).max()); rms=float(np.sqrt(np.mean(diff*diff)))
    passed=maximum<=.0001 and rms<=.00001 and int(np.argmax(actual))==int(np.argmax(expected))
    result={'status':'passed' if passed else 'failed','max_abs':maximum,'rms':rms,'argmax_equal':bool(np.argmax(actual)==np.argmax(expected)),
       'model_sha256':sha(MODEL),'probe_sha256':sha(ROOT/'q4_head_probe'),'native_sha256':sha(OUT/'native.jsonl'),
       'scope':'One native CPU Q4 prompt; tests full-vocabulary output head against Q8 reconstruction on its matched CPU hidden state. No end-to-end gradient or BF16 transfer claim.'}
    (OUT/'result.json').write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps(result),flush=True)
    if not passed: raise ValueError('CPU-native head parity failed')
if __name__=='__main__': main()
