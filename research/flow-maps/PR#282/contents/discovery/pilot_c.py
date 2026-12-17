"""NFM-01C synthetic rotated teacher; no native models or confirmation."""
import sys,json,hashlib,platform,copy
from pathlib import Path
from fractions import Fraction
import torch
from torch import nn
P=Path(__file__).resolve().parent
sys.path[:0]=[str(P.parent),str(P.parent/'lift')]
from pilot_b import Flow,Pair,quotient
from preflight import preflight
torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
G,W,N,D,A=64,12,512,256,64
RHOS=(0.,.15,.7,1.)
def draw(shape,seed,dtype=torch.float64):return torch.randn(shape,generator=torch.Generator().manual_seed(seed),dtype=dtype)
def teacher(x,O,rho):
    z=x@O
    for _ in range(8):
        a,b=z.chunk(2,-1);a=torch.cat((rho*a[...,:1],a[...,1:]),-1)
        b=b+.25*torch.tanh(a.roll(1,-1)+.3*a)
        a=a+.25*torch.tanh(b.roll(-1,-1)-.2*b);z=torch.cat((a,b),-1)
    return z@O.T
def bias(x):return torch.cat((x,torch.ones_like(x[...,:1])),-1)
def lin(x,y):return torch.linalg.lstsq(bias(x),y,driver='gelsd').solution
def angle(v,u):return float(torch.rad2deg(torch.acos((v@u).abs().clamp(max=1))))
def digest(x):return hashlib.sha256(x.numpy().tobytes()).hexdigest()
def geometry(O,x,rho):
    h=1e-4;e=h*torch.eye(8,dtype=x.dtype)
    J=(teacher(x[:,None]+e,O,rho)-teacher(x[:,None]-e,O,rho))/(2*h)
    s,V=torch.linalg.svd(J.transpose(-1,-2).reshape(-1,8),full_matrices=False)[1:]
    y=teacher(x,O,rho);_,sl,vl=torch.linalg.svd(lin(x,y)[:-1].T);_,sp,vp=torch.linalg.svd(x-x.mean(0),full_matrices=False)
    return dict(rank=max(1,int((s/s[0]>.01).sum())),ratio=float(s[-1]/s[0]),angle=angle(V[-1],O[:,0]),ols_angle=angle(vl[-1],O[:,0]),pca_angle=angle(vp[-1],O[:,0]),ols_ratio=float(sl[-1]/sl[0]),pca_ratio=float(sp[-1]/sp[0])),V
class Ambient(nn.Module):
    def __init__(self):
        super().__init__();self.nets=nn.ModuleList(nn.Sequential(nn.Linear(a,42),nn.Tanh(),nn.Linear(42,8)) for a in (8,9))
        for n in self.nets:nn.init.zeros_(n[-1].weight);nn.init.zeros_(n[-1].bias)
    def forward(self,x,inverse=False,stash=None):return x+self.nets[int(inverse)](torch.cat((x,stash),-1) if inverse else x)
def fit(m,x,y,seed,stash=None,B=None):
    opt=torch.optim.Adam(m.parameters(),lr=.003);g=torch.Generator().manual_seed(seed)
    for _ in range(400):
        i=torch.randint(N,(128,),generator=g);a,b=x[i],y[i]
        if stash is None:loss=(m(a)-b).square().mean()+(m(b,True)-a).square().mean()
        else:loss=((m(a)-b)@B).square().mean()+(m(b,True,stash[i])-a).square().mean()
        opt.zero_grad();loss.backward();opt.step()
    return m.eval()
def pack(z):return f'{sum(int(v)<<j for j,v in enumerate(z.tolist())):064x}'
def main():
    out={'geometry':[],'learned':[],'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'dependencies':{n:hashlib.sha256((P.parent/n).read_bytes()).hexdigest() for n in ('pilot.py','preflight.py','lift/pilot_b.py')},'torch':torch.__version__,'python':platform.python_version()};rows=[]
    for w in range(G):
        seed=261023000+100*w;O=torch.linalg.qr(draw((8,8),seed)).Q;anchors=draw((A,8),seed+1);geom=[];V=None
        for rho in RHOS:
            g,v=geometry(O,anchors,rho);g['rho']=rho;geom.append(g)
            if rho==0.:V=v
        out['geometry'].append({'world':w,'rotation_sha256':digest(O),'anchor_sha256':digest(anchors),'regimes':geom})
        if w>=W:continue
        if geom[0]['rank']!=7:raise RuntimeError(f'erased world {w} rank failure')
        B=V[:7].T.float();u=V[-1:].T.float();x=draw((N,8),seed+2).float();d=draw((D,8),seed+3).float();y=teacher(x,O.float(),0.);e=teacher(d,O.float(),0.);a=x@B;b=y@B;q=d@B;t=e@B;stash=d@u
        truth=d>0;rec=lambda z:z@B.T+stash@u.T;good=lambda z:((z>0)==truth).all(-1)
        torch.manual_seed(seed+4);f=fit(Flow(),a,b,seed+7)
        torch.manual_seed(seed+5);m=fit(Pair(),a,b,seed+7)
        torch.manual_seed(seed+6);am=fit(Ambient(),x,y,seed+7,x@u,B)
        wf,wi=lin(a,b),lin(b,a);base=rec(bias(t)@wi)
        with torch.no_grad():
            oracle=torch.cat(((d@O.float())[:,:1],quotient((e@O.float())[:,1:],inverse=True)),-1)@O.float().T
            assert (oracle-d).abs().max()<1e-5
            collision=float((teacher(d+O.float()[:,0],O.float(),0.)-e).abs().max());assert collision<1e-5
            arms={};preds={}
            for name,forward,back in [('flow',f(q),rec(f(t,True))),('quotient_mlp',m(q),rec(m(t,True))),('ambient_mlp',am(d)@B,am(e,True,stash)),('linear',bias(q)@wf,base),('oracle',t,oracle)]:
                bits=good(back);preds[name]=back;arms[name]={'forward_projected_mse':float((forward-t).square().mean()),'inverse_mse':float((back-d).square().mean()),'signs':int(bits.sum()),'bits':pack(bits)}
            delta=preds['flow']-base;dose=delta.norm(dim=-1,keepdim=True);v=preds['quotient_mlp']-base;v=v/v.norm(dim=-1,keepdim=True).clamp_min(1e-12)*dose
            sh=draw((4,D,7),seed+8,torch.float32);sh=sh/sh.norm(dim=-1,keepdim=True).clamp_min(1e-12)*dose;sh=sh@B.T
            assert (v.norm(dim=-1,keepdim=True)-dose).abs().max()<1e-5 and (sh.norm(dim=-1,keepdim=True)-dose).abs().max()<1e-5
            z,h=good(base+v),good(base+sh);bb=good(base);ff=good(preds['flow']);eff=lambda a,b:str(Fraction(int(a.sum())-int(b.sum()),D))
            rows.append(dict(unit_id=f'world-{w:02}',paired_effect=eff(ff,z),sham_effects=[eff(t0,bb) for t0 in h]))
            rt={}
            for dt in (torch.float64,torch.float32,torch.bfloat16):
                f0=copy.deepcopy(f).to(dt);v0=q.to(dt);rt[str(dt)]=float((f0(f0(v0),True).float()-v0.float()).abs().max())
            assert rt['torch.float32']<1e-4
            out['learned'].append(dict(world=w,train_sha256=digest(x),dev_sha256=digest(d),arms=arms,params={n:sum(p.numel() for p in obj.parameters()) for n,obj in [('flow',f),('quotient_mlp',m),('ambient_mlp',am)]},matched={'flow':pack(ff),'baseline':pack(bb),'mlp':pack(z),'shams':[pack(t0) for t0 in h],'dose_mean':float(dose.mean()),'dose_max':float(dose.max()),'flow_recovery':int((ff&~bb).sum()),'flow_corruption':int((~ff&bb).sum()),'mlp_recovery':int((z&~bb).sum()),'mlp_corruption':int((~z&bb).sum())},roundtrip=rt,oracle_max=float((oracle-d).abs().max()),collision_max=collision))
        print('world',w,geom[0]['rank'],{n:a['signs'] for n,a in arms.items()},flush=True)
    spec=dict(schema_version=1,experiment_id='NFM-01C',independent_unit='independent synthetic rotation, training inputs and fit seeds per world',alpha='0.05',scientific_min_effect='0.08',target_effect='0.16',measurement_resolution='0.00390625',sham_quantile='0.95',sham_confidence='0.95',planned_comparisons=1,confirm_units_planned=128,pilot_from_development_only=True,heldout_sealed=False,units_independent=True,pilot=rows)
    out['preflight']=preflight(spec);spec.pop('pilot');out['spec']=spec
    (P/'receipt.json').write_text(json.dumps(out,sort_keys=True,separators=(',',':'))+'\n');print(json.dumps(out['preflight'],indent=2))
if __name__=='__main__':main()
