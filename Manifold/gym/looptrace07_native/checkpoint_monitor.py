"""LT-07S: benign paired local-projection portability instrument.

Native runs require a supplied cached SHA-locked checkpoint, one model/root
per process. Fixtures use random weights. No downloads or model optimization.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from mechinterp.loopscope02.scripts import trm_sudoku as trm
from .fit_sudoku import before_final, validate
from .matched_controls import matched_output_controls
from .monitor_root import hadamard

ROOT=Path(__file__).resolve().parent
REG=ROOT/'LT07S_REGISTRATION.json'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()
def tsha(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def norm(x):return float(x.detach().double().norm())
def relative(a,b):return norm(a-b)/max(norm(b),1e-30)

def roots(reg):
    old=ROOT/'LT07L_REGISTRATION.json'
    original=json.loads(old.read_text())
    seeds=reg['calibration_seeds']+reg['evaluation_seeds']
    assert seeds==original['calibration_seeds']+original['evaluation_seeds']
    seen=set();out={}
    for s in seeds:
        p=ROOT/'lt07l_monitor'/str(s)/'receipt.json'
        r=json.loads(p.read_text())
        assert r['seed']==s and r['status']=='ALL_ADMITTED'
        assert r['registration_sha256']==sha(old)
        assert r['checkpoint_sha256']==original['checkpoint_sha256']
        assert hashlib.sha256(r['question'].encode()).hexdigest()==r['root_sha256']
        assert r['root_sha256'] not in seen
        seen.add(r['root_sha256']);validate(r['question'],r['answer'])
        assert r['split']==('calibration' if s in reg['calibration_seeds'] else 'evaluation')
        out[s]={k:r[k] for k in ('seed','root_sha256','split','question')}
        out[s]['source_receipt_sha256']=sha(p)
    return out

def model_fingerprint(model):
    h=hashlib.sha256()
    for k,v in sorted(model.state_dict().items()):
        a=v.detach().cpu().contiguous().numpy()
        h.update(json.dumps([k,str(a.dtype),list(a.shape)],separators=(',',':')).encode()+b'\0')
        h.update(a.tobytes())
    return h.hexdigest()

def native_family(reg):
    j=ROOT/'lt07j_development/761101';p=j/'responses.npz'
    r=json.loads((j/'receipt.json').read_text())
    old=json.loads((ROOT/'LT07L_REGISTRATION.json').read_text())
    assert r['status']=='ALL_ADMITTED' and sha(p)==r['responses_sha256']
    assert r['checkpoint_sha256']==old['checkpoint_sha256'] and r['adapter_sha256']==old['adapter_sha256']
    a=ROOT/'fit_receipts/adapter.npz';assert sha(a)==old['adapter_sha256']
    with np.load(p,allow_pickle=False) as z,np.load(a,allow_pickle=False) as f:
        ds={k:torch.from_numpy(z[k+'_delta'].copy()) for k in reg['arms']}
        assert np.array_equal(ds['fit'].numpy(),f['delta'])
    return ds,sha(p)

def fixture_family():
    g=torch.Generator().manual_seed(77100)
    d=torch.randn(32,2,generator=g)@torch.randn(2,32,generator=g)
    return {'fit':d,**{f'control_{i}':z for i,(z,_) in enumerate(matched_output_controls(d))}},None

def load_model(name,checkpoint,reg,fixture):
    if fixture:
        assert name in reg['fixture_models'] and checkpoint is None
        torch.manual_seed(reg['fixture_models'][name])
        m=trm.PureSudokuTRM(hidden_size=32,num_heads=4,l_layers=2,h_cycles=3,l_cycles=6).eval()
        raw,source=fixture_family();cp=None
    else:
        assert name in reg['native_models'] and checkpoint is not None
        cp=sha(checkpoint);assert cp==reg['native_models'][name]==trm.TRM_CHECKPOINTS[name]['sha256']
        sd=torch.load(checkpoint,map_location='cpu',weights_only=True)
        m=trm.PureSudokuTRM.from_state_dict(sd,dtype=torch.float32).eval();del sd
        raw,source=native_family(reg)
    m.requires_grad_(False)
    w=m.layers[0].o_proj.weight.detach()
    assert all(d.shape==w.shape and d.dtype==torch.float32 and torch.isfinite(d).all() for d in raw.values())
    factor=reg['relative_weight_norm']*norm(w)/norm(raw['fit'])
    ds={k:d*factor for k,d in raw.items()}
    g=ds['fit'].double().T@ds['fit'].double()
    assert all(relative(d.double().T@d.double(),g)<2e-6 for d in ds.values())
    assert all(abs(norm(d)/norm(w)-reg['relative_weight_norm'])<1e-6 for d in ds.values())
    prov={'model':name,'checkpoint_sha256':cp,'model_state_sha256':model_fingerprint(m),
        'base_weight_sha256':tsha(w.numpy()),'raw_family_sha256':{k:tsha(d.numpy()) for k,d in raw.items()},
        'family_archive_sha256':source,'scope':'random-weight architecture fixture' if fixture else 'native exposed-root portability engineering',
        'relative_weight_norm':norm(ds['fit'])/norm(w),'scale':factor,'weight_l2':norm(w),
        'site':reg['site'],'visit':reg['visit'],'torch_version':str(torch.__version__),
        'attention_backend':'math','registration_sha256':sha(REG),'source_sha256':sha(Path(__file__))}
    return m,ds,prov

def sketch(width):
    g=torch.Generator().manual_seed(761390)
    selected=torch.randperm(97,generator=g)[:96]
    sign=torch.randint(0,2,(width,),generator=g).float().mul_(2).sub_(1)
    permutation=torch.randperm(width,generator=g)
    q=(sign[:,None]*hadamard(width))[:,permutation]
    assert torch.allclose(q.T@q,torch.eye(width),atol=2e-6,rtol=0)
    return selected,sign,permutation,q

def noise_seed(model,seed,regime,arm):
    data=f'lt07s|{model}|{seed}|{regime}|{arm}'.encode()
    return int.from_bytes(hashlib.sha256(data).digest()[:8],'big')%(2**63)

def measure_scores(clean,edited,q,model,seed,reg):
    scale=clean.square().mean().sqrt().clamp_min(1e-8)
    scores={}
    for regime,sigma in reg['regimes'].items():
        scores[regime]={}
        for arm in ('zero',*reg['arms']):
            y=clean if arm=='zero' else edited[arm]
            c=clean if regime=='fp32' else clean.bfloat16().float()
            e=y if regime=='fp32' else y.bfloat16().float()
            g=torch.Generator().manual_seed(noise_seed(model,seed,regime,arm))
            c=c+sigma*scale*torch.randn(c.shape,generator=g)
            e=e+sigma*scale*torch.randn(e.shape,generator=g)
            cp=c@q;diff=(e-c)@q
            scores[regime][arm]={}
            for n,p in reg['budgets']:
                scores[regime][arm][f'{n}x{p}']=float(diff[:n,:p].square().mean().sqrt()/cp[:n,:p].square().mean().sqrt().clamp_min(1e-8))
    return scores

def frame(out,ds,prov):
    out.mkdir(parents=True,exist_ok=True);p=out/'frame.npz';r=out/'frame.json'
    arrays={k:d.numpy() for k,d in ds.items()}
    if p.exists() or r.exists():
        assert p.exists() and r.exists()
        old=json.loads(r.read_text())
        assert old['identity']==prov and old['arrays_sha256']==sha(p)
        with np.load(p,allow_pickle=False) as f:
            assert set(f.files)==set(arrays)
            assert all(np.array_equal(f[k],v) for k,v in arrays.items())
    else:
        np.savez_compressed(p,**arrays)
        r.write_text(json.dumps({'identity':prov,'arrays_sha256':sha(p)},indent=2,allow_nan=False)+'\n')
    return sha(p)

@torch.no_grad()
def run_root(model,ds,prov,row,reg,out,frame_sha):
    start=time.monotonic()
    if out.exists():raise FileExistsError('preserve old receipts; use a fresh output directory')
    out.mkdir(parents=True)
    m=model;module=m.layers[0].o_proj;caps=[]
    state=before_final(m,row['question'])
    def hook(_m,inp,y):
        caps.append((inp[0].clone(),y.clone()));return y
    with module.register_forward_hook(hook):
        h=m.run_l_level(*state)
    x0=m.encode_inputs(trm.encode_questions([row['question']],'cpu'))
    hf,lf=m.act_step(*m.init_states(1),x0)
    assert len(caps)==1 and torch.equal(h,hf) and torch.equal(m.lm_head(h),m.lm_head(hf))
    x,clean=caps[0]
    assert torch.equal(F.linear(x,module.weight),clean)
    selected,sign,perm,q=sketch(clean.shape[-1])
    x=x[0,selected].float();clean=clean[0,selected].float()
    w=module.weight.detach().float()
    edited={};checks=[]
    fit_dose=F.linear(x,ds['fit']).norm(dim=-1)
    for arm,d in ds.items():
        ref=F.linear(x,d);actual=F.linear(x,w+d)-clean
        y=F.linear(x,w+d)
        err=relative(actual,ref);assert torch.equal(actual,y-clean)
        dose_err=relative(ref.norm(dim=-1),fit_dose)
        admitted=bool(norm(ref)>0 and err<=reg['delivery_relative_l2'] and dose_err<=2e-6)
        # Arithmetic diagnostic on the same stored FP32 base and request.
        # It is not a native BF16 forward or the measurement-rounding regime.
        cb=clean.bfloat16();ab=(cb+ref.bfloat16()).float()-cb.float()
        bf_error=relative(ab,ref)
        checks.append({'arm':arm,'admitted':admitted,'merged_fp32_relative_error':err,
             'requested_token_dose_relative_error':dose_err,'request_l2':norm(ref),
             'local_bf16_add_relative_error':bf_error,'local_bf16_add_pass':bf_error<=reg['delivery_relative_l2']})
        edited[arm]=y
    arrays={'input':x.numpy(),'clean':clean.numpy(),'selected':selected.numpy(),
         'sketch_sign':sign.numpy(),'sketch_permutation':perm.numpy(),
         **{'edited_'+a:y.numpy() for a,y in edited.items()}}
    p=out/'measurements.npz';np.savez_compressed(p,**arrays)
    r={**row,'identity':prov,'frame_sha256':frame_sha,'measurements_sha256':sha(p),
       'clean_full_head_parity':True,'status':'ALL_ADMITTED' if all(c['admitted'] for c in checks) else 'DELIVERY_FAILED',
       'delivery':checks,'scores':measure_scores(clean,edited,q,prov['model'],row['seed'],reg),
       'seconds':time.monotonic()-start}
    (out/'receipt.json').write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'model':prov['model'],'seed':row['seed'],'status':r['status'],'seconds':r['seconds']}),flush=True)
    return r['status']=='ALL_ADMITTED'

def main():
    p=argparse.ArgumentParser();p.add_argument('--fixture',action='store_true')
    p.add_argument('--model');p.add_argument('--checkpoint',type=Path)
    p.add_argument('--seed',type=int);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    reg=json.loads(REG.read_text());rows=roots(reg);torch.set_num_threads(1)
    if a.fixture:
        if a.model or a.seed or a.checkpoint:p.error('fixture runs fixed complete matrix')
        models=list(reg['fixture_models']);seeds=list(rows)
    else:
        if a.model not in reg['native_models'] or a.seed not in rows or not a.checkpoint:
            p.error('native requires registered model, root seed and cached checkpoint')
        models=[a.model];seeds=[a.seed]
    ok=True
    with sdpa_kernel(SDPBackend.MATH):
        for name in models:
            m,ds,prov=load_model(name,a.checkpoint,reg,a.fixture)
            dest=a.out/name;f=frame(dest,ds,prov)
            for seed in seeds:
                ok=run_root(m,ds,prov,rows[seed],reg,dest/str(seed),f) and ok
    if not ok:raise SystemExit(2)
if __name__=='__main__':main()
