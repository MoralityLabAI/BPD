"""Engineering-only differentiation check of pinned Theta token reconstruction."""
import hashlib,importlib.util,json,subprocess,sys,types
from pathlib import Path
import torch
from research.bpd_foundations.rlt01.lens import Lens

source=Path(sys.argv[1]); output=Path(sys.argv[2])
head=subprocess.check_output(['git','-C',str(source),'rev-parse','HEAD'],text=True).strip()
if head!='4c77ccff3332889664bd60f9fd81ff9ac7562998': raise ValueError('unexpected upstream source')
package=types.ModuleType('theta');package.__path__=[str(source/'src'/'theta')];sys.modules['theta']=package
def load(name):
    path=source/'src'/'theta'/(name+'.py')
    spec=importlib.util.spec_from_file_location('theta.'+name,path)
    mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod)
    return mod,path
tokenizer,tp=load('tokenizer');windowing,wp=load('windowing')
torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
torch.manual_seed(1261890);model=Lens().float()
state={k:v.detach().clone() for k,v in sorted(model.state_dict().items())}
tok=tokenizer.ThetaTokenizer();tokens,mask,pos=tok.tokenize(state)
keys=sorted(state);base=torch.cat([state[k].flatten() for k in keys])
def reconstruct(z):
    values=windowing.to_state_dict([windowing.Window(z,mask,pos)],state,tok)
    return torch.cat([values[k].flatten() for k in keys])
generator=torch.Generator().manual_seed(1261895)
direction=torch.randn(tokens.shape,generator=generator);direction/=direction.norm()
v=torch.randn(base.shape,generator=generator)
with torch.no_grad():
    d0=reconstruct(tokens);assert torch.equal(base+(reconstruct(tokens)-d0),base)
    j1=(reconstruct(tokens+.03*direction)-reconstruct(tokens-.03*direction))/.06
    j2=(reconstruct(tokens+.015*direction)-reconstruct(tokens-.015*direction))/.03
z=tokens.clone().requires_grad_(True)
back=torch.autograd.grad((reconstruct(z)*v).sum(),z)[0]
exact=float((back*direction).sum());approx=float(v@j2)
half=float((j1-j2).norm()/j2.norm().clamp_min(1e-12))
vjp=abs(exact-approx)/max(abs(exact),1e-12)
result={'status':'PASS' if half<=.05 and vjp<=.05 else 'FAIL',
        'scope':'synthetic tokens through actual upstream tokenizer only; not Theta decoding or CUDA parity',
        'upstream_commit':head,'tokenizer_sha256':hashlib.sha256(tp.read_bytes()).hexdigest(),
        'windowing_sha256':hashlib.sha256(wp.read_bytes()).hexdigest(),
        'exact_residual_initialization':True,'half_step_relative_error':half,'vjp_relative_error':vjp}
output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8');print(json.dumps(result))
if result['status']!='PASS': raise SystemExit(1)
