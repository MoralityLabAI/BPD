"""Development-only LoopedChase full-prefix spectral adapter; no weight downloads.
Run from BPD root: python research/bpd_rg_03/native_chase.py --smoke
Native: explicit local SHA-locked checkpoint + fresh dev seed, after protocol review.
"""
import argparse, hashlib, json, math, sys
from pathlib import Path
import torch
from torch import nn


def file_sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''): h.update(chunk)
    return h.hexdigest()


def basis(length,rank,kind,seed=0):
    if not 0<rank<=length: raise ValueError('invalid rank')
    if kind=='random':
        return torch.linalg.qr(torch.randn(length,rank,generator=torch.Generator().manual_seed(seed),dtype=torch.float64)).Q.T
    if kind not in ('low','high'): raise ValueError('invalid band')
    k=torch.arange(0 if kind=='low' else length-rank,rank if kind=='low' else length,dtype=torch.float64)[:,None]
    t=torch.arange(length,dtype=torch.float64)[None,:]
    q=math.sqrt(2/length)*torch.cos(math.pi*k*(t+.5)/length)
    q[k[:,0]==0]/=math.sqrt(2)
    return q


def matched_patch(h,hd,q,dose):
    if h.shape!=hd.shape or h.ndim!=3 or q.shape[1]!=h.shape[1] or not 0<=dose<=1: raise ValueError('shape/dose')
    if not all(torch.isfinite(t).all() for t in (h,hd,q)): raise ValueError('nonfinite')
    q=q.to(h.device,dtype=torch.float64)
    torch.testing.assert_close(q@q.T,torch.eye(q.shape[0],device=q.device,dtype=q.dtype),atol=1e-10,rtol=1e-10)
    d=q.T@(q@(hd.double()-h.double()))
    norm=d.flatten(1).norm(dim=1); radius=h.double().flatten(1).norm(dim=1); target=dose*radius
    ok=((norm>1e-10)&(radius>1e-10)) | (dose==0)
    delta=d*(target/norm.clamp_min(1e-10))[:,None,None]
    edited=torch.where(ok[:,None,None],h+delta.to(h.dtype),h)
    actual=(edited.double()-h.double()).flatten(1).norm(dim=1)
    # FP32 only; fail closed on unsupported precision or delivery mismatch.
    if h.dtype!=torch.float32: raise ValueError('FP32 delivery required')
    torch.testing.assert_close(actual[ok],target[ok],atol=1e-5,rtol=2e-5)
    return edited,ok,actual,radius


class ChaseAdapter:
    """Same per-loop input reinjection as LoopedChase.forward, including cursor head."""
    def __init__(self,model): self.m=model.eval()
    def embed(self,tokens):
        m=self.m;n=m.n_nodes
        edges=tokens[:,:2*n].reshape(len(tokens),n,2)
        h=torch.cat([m.tok(edges[...,0])+m.dst(edges[...,1]),m.tok(tokens[:,2*n:])],1)
        return h+m.pos(torch.arange(h.shape[1],device=tokens.device))
    def step(self,h,e):
        h=self.m.inject(h)+e
        for blk in self.m.core: h=blk(h)
        return h
    def trace(self,tokens,loops):
        e=self.embed(tokens);h=torch.zeros_like(e);states=[]
        for _ in range(loops):
            h=self.step(h,e);states.append(h)
        head=self.m.readout(torch.stack([s[:,-1] for s in states]))
        torch.testing.assert_close(head,self.m.readout(self.m(tokens,loops)),atol=1e-5,rtol=1e-5)
        return e,states,head
    def resume(self,e,h,completed,horizon):
        if not 1<=completed<=horizon: raise ValueError('completed loop count')
        for _ in range(completed,horizon): h=self.step(h,e)
        return self.m.readout(h[:,-1])


def cases(nodes,depth,n,seed):
    """Fresh independent graph roots, equal-length paired prompts; no future targets in tokens.
    First edge swap yielding distinct exact answer is a controlled offline counterfactual.
    A root without a donor fails closed and is retained with valid=False.
    """
    rng=torch.Generator().manual_seed(seed); rows=[]
    def target(p,start):
        for _ in range(depth): start=int(p[start])
        return start
    for i in range(n):
        p=torch.randperm(nodes,generator=rng);order=torch.randperm(nodes,generator=rng);start=int(torch.randint(nodes,(),generator=rng));y=target(p,start)
        pd=p.clone();valid=False
        for a in range(nodes):
            for b in range(a+1,nodes):
                candidate=p.clone();candidate[a],candidate[b]=p[b],p[a]
                if target(candidate,start)!=y:
                    pd=candidate;valid=True;break
            if valid:break
        for variant,o in enumerate((order,torch.randperm(nodes,generator=rng))):
            def prompt(mapping): return torch.cat((torch.stack((o,mapping[o]),1).flatten(),torch.tensor([nodes+depth,start])))
            rows.append(dict(root=i,variant=variant,tokens=prompt(p).tolist(),donor=prompt(pd).tolist(),answer=y,donor_answer=target(pd,start),valid=valid))
    return rows


@torch.no_grad()
def evaluate(model,rows,horizon,dose,rank):
    if horizon<2: raise ValueError('at least two loops')
    a=ChaseAdapter(model);x=torch.tensor([r['tokens'] for r in rows]);xd=torch.tensor([r['donor'] for r in rows]);y=torch.tensor([r['answer'] for r in rows]);yd=torch.tensor([r['donor_answer'] for r in rows]);valid=torch.tensor([r['valid'] for r in rows])
    e,hs,heads=a.trace(x,horizon);ed,hds,donor_heads=a.trace(xd,horizon)
    baseline=heads[-1];donor_base=donor_heads[-1];clean=baseline.argmax(-1)==y;donor_clean=donor_base.argmax(-1)==yd;eligible=valid & (baseline.argmax(-1)!=yd)
    out=[]
    for r in (1,2):
        h,hd=hs[r-1],hds[r-1];torch.testing.assert_close(a.resume(e,h,r,horizon),baseline,atol=1e-5,rtol=1e-5)
        torch.testing.assert_close(a.resume(ed,hd,r,horizon),donor_base,atol=1e-5,rtol=1e-5)
        full=a.resume(e,hd,r,horizon) # recipient prompt reinjected; full donor reference may fail
        q=basis(h.shape[1],rank,'low');z,ok,actual,radius=matched_patch(h,hd,q,0)
        assert ok.all() and (actual==0).all();torch.testing.assert_close(a.resume(e,z,r,horizon),baseline,atol=1e-5,rtol=1e-5)
        arms={}
        for name,kind,seed in [('low','low',0),('high','high',0),('r0','random',801),('r1','random',802),('r2','random',803)]:
            hp,ok,actual,radius=matched_patch(h,hd,basis(h.shape[1],rank,kind,seed),dose);pred=a.resume(e,hp,r,horizon);top=pred.argmax(-1)
            margin=(pred.gather(1,yd[:,None])-pred.gather(1,y[:,None])).squeeze(1)
            arms[name]=dict(recover=(eligible&ok&(top==yd)).int().tolist(),corrupt=(clean&(top!=y)).int().tolist(),delivered=ok.int().tolist(),actual=actual.tolist(),radius=radius.tolist(),margin=margin.tolist())
        out.append(dict(completed=r,full_donor_recover=(eligible&(full.argmax(-1)==yd)).int().tolist(),arms=arms))
    return dict(roots=rows,clean=clean.int().tolist(),donor_clean=donor_clean.int().tolist(),eligible=eligible.int().tolist(),loops=out)


class Fixture(nn.Module):
    """Untrained interface fixture only; no model-performance evidence."""
    def __init__(self):
        super().__init__();self.n_nodes=8;self.tok=nn.Embedding(25,12);self.dst=nn.Embedding(8,12);self.pos=nn.Embedding(11,12);self.inject=nn.LayerNorm(12);self.core=nn.ModuleList([nn.Linear(12,12),nn.GELU()]);self.head=nn.Linear(12,8)
    def readout(self,h):return self.head(h)
    def forward(self,tokens,n_loops):
        n=self.n_nodes;edges=tokens[:,:2*n].reshape(len(tokens),n,2);e=torch.cat((self.tok(edges[...,0])+self.dst(edges[...,1]),self.tok(tokens[:,2*n:])),1)+self.pos(torch.arange(n+2));h=torch.zeros_like(e);s=[]
        for _ in range(n_loops):
            h=self.inject(h)+e
            for blk in self.core:h=blk(h)
            s.append(h[:,-1])
        return torch.stack(s)


def main():
    p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');p.add_argument('--checkpoint',type=Path);p.add_argument('--sha256');p.add_argument('--dev-seed',type=int);p.add_argument('--depth',type=int,default=2);p.add_argument('--horizon',type=int,default=4);p.add_argument('--rank',type=int,default=4);p.add_argument('--dose',type=float);p.add_argument('--roots',type=int,default=64);p.add_argument('--out',type=Path);a=p.parse_args();torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    if a.smoke:
        torch.manual_seed(77);m=Fixture();r=cases(8,2,8,2612110399);result=evaluate(m,r,4,.25,4)
        assert len(r)==16 and all(len(v['arms']['low']['recover'])==16 for v in result['loops'])
        assert all(sum(v['arms']['low']['delivered'])==16 for v in result['loops'])
        print('PASS: 16 fixture rows, 2 loop boundaries, 5 rank-matched arms, full-head parity, physical dose');return
    if not all((a.checkpoint,a.sha256,a.dev_seed is not None,a.out,a.dose is not None)):p.error('native development requires checkpoint, SHA256, explicit fresh dev seed, dose, out')
    if file_sha(a.checkpoint)!=a.sha256:raise ValueError('checkpoint SHA mismatch')
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
    from mechinterp.bpd.adapters.looped_chase import load_looped_chase_checkpoint
    m=load_looped_chase_checkpoint(a.checkpoint,device='cpu').float().eval()
    rows=cases(m.n_nodes,a.depth,a.roots,a.dev_seed);result=evaluate(m,rows,a.horizon,a.dose,a.rank)
    result.update(checkpoint_sha256=a.sha256,source_sha256=file_sha(__file__),torch=str(torch.__version__),seed=a.dev_seed,dose=a.dose,rank=a.rank,depth=a.depth,horizon=a.horizon,evidence='unconfirmed native LoopedChase development, require independent protocol and preflight')
    a.out.write_text(json.dumps(result,sort_keys=True)+'\n')

if __name__=='__main__':main()
