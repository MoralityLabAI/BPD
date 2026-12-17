"""LT-07A: native Sudoku TRM paired projection delivery gate.
Run from repository root. Checkpoint bytes must match the existing LoopScope pin.
Random-weight fixture is an engineering test only; no behavioral claims."""
import argparse, hashlib, json, time
from pathlib import Path
import torch
from torch.nn import functional as F
from mechinterp.loopscope02.scripts.trm_sudoku import PureSudokuTRM, TRM_CHECKPOINTS

def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def run(model,dtype):
    model=model.to(dtype=dtype).eval(); model.cos=model.cos.float(); model.sin=model.sin.float()
    g=torch.Generator().manual_seed(712)
    x=torch.randint(1,11,(1,81),generator=g)
    captures={}
    mods={name:mod for name,mod in model.named_modules() if isinstance(mod,torch.nn.Linear) and name.startswith('layers.')}
    hooks=[]
    for name,mod in mods.items():
        def hook(m,inp,out,name=name):
            if name not in captures: captures[name]=(inp[0].detach().clone(),out.detach().clone())
        hooks.append(mod.register_forward_hook(hook))
    with torch.no_grad():
        try:
            zh,zl=model.init_states(1); emb=model.encode_inputs(x)
            zh,zl=model.act_step(zh,zl,emb)
        finally:
            for h in hooks: h.remove()
        assert set(captures)==set(mods)
        receipts=[]
        for name,mod in mods.items():
            inp,clean=captures[name]; orig=mod.weight.detach().clone()
            u=F.normalize(torch.randn(orig.shape[0],generator=g),dim=0)
            v=F.normalize(torch.randn(orig.shape[1],generator=g),dim=0)
            requested=.01*orig.float().norm()*torch.outer(u,v)
            merged=(orig.float()+requested).to(dtype)
            delivered=merged.float()-orig.float()
            assert torch.equal(mod(inp),clean)
            try:
                mod.weight.copy_(merged)
                observed=mod(inp).float()-clean.float()
            finally: mod.weight.copy_(orig)
            assert torch.equal(mod(inp),clean)
            expected=F.linear(inp.float(),delivered)
            ideal=F.linear(inp.float(),requested)
            rel=lambda a,b:float((a-b).norm()/b.norm().clamp_min(1e-12))
            # Engineering check: native FP32 should match local linear identity.
            e=rel(observed,expected)
            if dtype==torch.float32: assert e<.002,(name,e)
            receipts.append({'site':name,'shape':list(orig.shape),'input_shape':list(inp.shape),
              'requested_relative_norm':float(requested.norm()/orig.float().norm()),
              'weight_rounding_relative_error':rel(delivered,requested),
              'observed_vs_delivered_linear_error':e,'observed_vs_requested_linear_error':rel(observed,ideal),
              'nonzero_delivered':int(delivered.count_nonzero()),'rollback_exact':True})
    return receipts

def main():
    p=argparse.ArgumentParser(); p.add_argument('--checkpoint',type=Path); p.add_argument('--fixture',action='store_true'); p.add_argument('--dtype',choices=['fp32','bf16'],default='fp32'); p.add_argument('--threads',type=int,default=2); a=p.parse_args()
    assert bool(a.checkpoint)!=a.fixture
    torch.set_num_threads(a.threads); torch.manual_seed(719)
    dt={'fp32':torch.float32,'bf16':torch.bfloat16}[a.dtype]
    start=time.monotonic()
    if a.fixture:
        m=PureSudokuTRM(hidden_size=32,num_heads=4,l_layers=2,h_cycles=1,l_cycles=2); sha=None
    else:
        sha=digest(a.checkpoint)
        assert sha==TRM_CHECKPOINTS['gaoxin492']['sha256'],'checkpoint hash mismatch'
        sd=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
        m=PureSudokuTRM.from_state_dict(sd,dtype=dt); del sd
    print(json.dumps({'scope':'random native architecture fixture' if a.fixture else 'pinned pretrained native projection delivery only',
      'checkpoint_sha256':sha,'dtype':a.dtype,'sites':run(m,dt),'seconds':time.monotonic()-start},indent=2,allow_nan=False))
if __name__=='__main__': main()
