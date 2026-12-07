"""Register a selection-exposed normalization follow-up on the 45-root fit."""
import hashlib,json,shutil
from pathlib import Path

root=Path(__file__).resolve().parent
src=root.parent/'outputs/q4-more-lens-pilot'
out=root.parent/'outputs/q4-more-normalized-lens-pilot'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
old=json.loads((src/'registration.json').read_text())
if sha(src/'fit-captures.jsonl')!=old['cases_sha256']: raise ValueError('source changed')
code=(root/'train_more_lens.py').read_text()
def repl(a,b):
    global code
    if code.count(a)!=1: raise ValueError('expected exactly one occurrence: '+a)
    code=code.replace(a,b)
repl("OUT=ROOT.parent/'outputs'/'q4-more-lens-pilot'","OUT=ROOT.parent/'outputs'/'q4-more-normalized-lens-pilot'")
repl("    grouped={}\n    for row in rows:","    arrays=[np.asarray([r['state'] for r in rows if r['site']==site],dtype=np.float32) for site in sites]\n    centers=np.stack([a.mean(axis=0,dtype=np.float64).astype(np.float32) for a in arrays])\n    scales=np.asarray([max(float(np.sqrt(np.mean((a-centers[i])**2))),1e-6) for i,a in enumerate(arrays)],dtype=np.float32)\n    grouped={}\n    for row in rows:")
repl("            nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)","            self.register_buffer('center',torch.as_tensor(centers)); self.register_buffer('scale',torch.as_tensor(scales))\n            nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)")
repl("            return x+(0.2/math.sqrt(2560))*torch.tanh(self.out(F.gelu(self.inp(torch.cat((x,o),dim=-1)))) )","            normalized=(x-self.center[site])/self.scale[site,None]\n            return x+(0.2/math.sqrt(2560))*torch.tanh(self.out(F.gelu(self.inp(torch.cat((normalized,o),dim=-1)))) )")
runner=root/'train_more_normalized_lens.py'; runner.write_text(code,encoding='utf8',newline='\n')
wrapper=(root/'train_more_lens_supervised.sh').read_text()
wrapper=wrapper.replace('codex-dory-q4-more-lens','codex-dory-q4-more-normalized-lens').replace('q4-more-lens-pilot','q4-more-normalized-lens-pilot').replace('train_more_lens.py','train_more_normalized_lens.py')
(root/'train_more_normalized_lens_supervised.sh').write_text(wrapper,encoding='utf8',newline='\n')
out.mkdir(parents=True,exist_ok=False)
shutil.copyfile(src/'fit-captures.jsonl',out/'fit-captures.jsonl')
if sha(out/'fit-captures.jsonl')!=old['cases_sha256']: raise ValueError('copy changed')
old.update({'schema':'dory-q4-more-gym-normalized-engineering-v1','runner_sha256':sha(runner),
 'normalization':'Per-site mean and scalar RMS fitted only on these training activations and stored in frozen buffers.',
 'selection_caveat':'Adaptive follow-up after seeing normalized Boolean improvement and previous multi-gym fit; all 45 roots are training roots. No generalization claim.'})
(out/'registration.json').write_text(json.dumps(old,indent=2)+'\n')
print(json.dumps({'roots':old['roots'],'rows':old['captured_rows'],'runner_sha256':old['runner_sha256']}))
