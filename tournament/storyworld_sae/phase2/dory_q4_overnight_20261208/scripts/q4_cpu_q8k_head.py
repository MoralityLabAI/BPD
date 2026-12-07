"""Test CPU-native Q6_K head replay using its Q8_K activation quantizer."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
OUT=ROOT.parent/'outputs/q4-cpu-native-head'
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
    original=json.loads((OUT/'result.json').read_text())
    if sha(MODEL)!=original['model_sha256'] or sha(OUT/'native.jsonl')!=original['native_sha256']: raise ValueError('native receipt changed')
    row=json.loads((OUT/'native.jsonl').read_text().splitlines()[0])
    h=np.asarray(row['states']['result_norm'],dtype=np.float32); expected=np.asarray(row['full_logits'],dtype=np.float32)
    blocks=h.reshape(-1,256); positions=np.abs(blocks).argmax(axis=1)
    signed_max=blocks[np.arange(len(blocks)),positions,None]
    iscale=np.divide(np.float32(-127),signed_max,out=np.zeros_like(signed_max),where=signed_max!=0)
    scaled=(blocks*iscale).astype(np.float32)
    nearest=((scaled+np.float32(12582912.)).astype(np.float32).view(np.int32)&np.int32(0x007fffff))-np.int32(0x00400000)
    quant=np.minimum(nearest,127).astype(np.int8)
    d=np.divide(np.float32(1.),iscale,out=np.zeros_like(iscale),where=iscale!=0)
    q=(quant.astype(np.float32)*d).reshape(-1)
    reader=gguf.GGUFReader(MODEL); ts={t.name:t for t in reader.tensors if t.name in ('output.weight','output_scale.weight')}
    weights=ts['output.weight']; scale=np.asarray(ts['output_scale.weight'].data,dtype=np.float32)/np.float32(reader.fields['dory.init_std'].contents())
    actual=np.empty_like(expected)
    for start in range(0,len(scale),1024):
        end=min(start+1024,len(scale)); W=dequantize(weights.data[start:end],weights.tensor_type)
        actual[start:end]=(W@q)*scale[start:end]
    delta=actual.astype(np.float64)-expected.astype(np.float64); maximum=float(np.abs(delta).max()); rms=float(np.sqrt(np.mean(delta*delta)))
    passed=maximum<=.0001 and rms<=.00001 and int(np.argmax(actual))==int(np.argmax(expected))
    result={'status':'passed' if passed else 'failed','max_abs':maximum,'rms':rms,'argmax_equal':bool(np.argmax(actual)==np.argmax(expected)),
       'model_sha256':sha(MODEL),'native_sha256':sha(OUT/'native.jsonl'),'quantizer':'Q8_K, signed maximum per 256 values, float32 scale, ggml nearest_int',
       'scope':'Full-vocabulary CPU-native Q4 head replay on one matched hidden state. Q8_K differs from the CUDA Q8_1 head; no gradient, causal or BF16 transfer claim.'}
    (OUT/'q8k-result.json').write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps(result),flush=True)
    if not passed: raise ValueError('CPU-native Q8_K head parity failed')
if __name__=='__main__': main()
