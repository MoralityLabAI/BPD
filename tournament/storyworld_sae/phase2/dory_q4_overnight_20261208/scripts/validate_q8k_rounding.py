"""Compare torch Q8_K quantization to ggml's exact nearest-int formula."""
import json
from pathlib import Path
import numpy as np
import torch
root=Path(__file__).resolve().parent.parent/'outputs'
data=[json.loads((root/'q4-cpu-native-head/native.jsonl').read_text().splitlines()[0])]
data += [json.loads(s) for s in (root/'q4-cpu-q8k-gradient/native.jsonl').read_text().splitlines()]
states=np.asarray([r['states']['result_norm'] for r in data],dtype=np.float32)
blocks=states.reshape(len(states),10,256); idx=np.abs(blocks).argmax(axis=2)
signed=np.take_along_axis(blocks,idx[:,:,None],axis=2)
inv=np.divide(np.float32(-127),signed,out=np.zeros_like(signed),where=signed!=0)
scaled=(blocks*inv).astype(np.float32)
nearest=((scaled+np.float32(12582912.)).astype(np.float32).view(np.int32)&np.int32(0x007fffff))-np.int32(0x00400000)
q=np.minimum(nearest,127).astype(np.int8)
d=np.divide(np.float32(1.),inv,out=np.zeros_like(inv),where=inv!=0)
reference=q.astype(np.float32)*d
t=torch.from_numpy(states).reshape(-1,10,256); ti=t.abs().argmax(dim=2,keepdim=True); ts=t.gather(2,ti)
tinv=torch.where(ts!=0,-127./ts,torch.zeros_like(ts)); tq=torch.round(t*tinv).clamp(max=127)
td=torch.where(tinv!=0,1./tinv,torch.zeros_like(tinv)); actual=(tq*td).numpy()
diff=np.abs(reference.astype(np.float64)-actual.astype(np.float64)); maximum=float(diff.max())
result={'states':len(states),'integer_values_equal':bool(np.array_equal(q,tq.numpy().astype(np.int8))),
        'max_dequantized_abs_error':maximum,'status':'passed' if maximum==0 and np.array_equal(q,tq.numpy().astype(np.int8)) else 'failed',
        'scope':'CPU Q8_K torch versus ggml rounding on the one matched head state and 13 native finite-perturbation receipts.'}
(root/'q4-cpu-q8k-gradient/torch-rounding-audit.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
if result['status']!='passed': raise ValueError('Q8_K torch quantization mismatch')
