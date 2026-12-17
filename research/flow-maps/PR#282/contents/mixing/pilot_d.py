"""NFM-01D: learned orthogonal conjugation, synthetic development only."""
import sys,json,hashlib,time,platform,copy
from pathlib import Path
from fractions import Fraction
P=Path(__file__).resolve().parent
sys.path[:0]=[str(P.parent/'discovery'),str(P.parent/'lift'),str(P.parent)]
from pilot_c import torch,nn,draw,teacher,geometry,lin,bias,digest,pack,Flow,Pair,preflight
from pilot import timing
W,N,D=12,512,256
class Mixed(nn.Module):
    def __init__(self,R=None,learn=False):
        super().__init__();self.flow=Flow();self.learn=learn
        self.register_buffer('fixed',torch.eye(7) if R is None else R)
        i,j=torch.triu_indices(7,7,1);basis=torch.zeros(21,7,7);basis[torch.arange(21),i,j]=1;basis[torch.arange(21),j,i]=-1
        self.register_buffer('basis',basis);self.register_buffer('eye',torch.eye(7))
        if learn:self.theta=nn.Parameter(torch.zeros(21))
        self.register_buffer('cached',None)
    def rotation(self):
        if not self.learn:return self.fixed
        A=(self.theta[:,None,None]*self.basis).sum(0)
        return torch.linalg.solve(self.eye+A,self.eye-A)
    def forward(self,x,inverse=False):
        R=self.rotation() if self.cached is None else self.cached
        return self.flow(x@R,inverse)@R.T
    def freeze(self):self.cached=self.rotation().detach()

def fit(m,x,y,seed):
    opt=torch.optim.Adam(m.parameters(),lr=.003);g=torch.Generator().manual_seed(seed);t=time.perf_counter()
    for _ in range(400):
        i=torch.randint(N,(128,),generator=g);a,b=x[i],y[i]
        loss=(m(a)-b).square().mean()+(m(b,True)-a).square().mean()
        opt.zero_grad();loss.backward();opt.step()
    if isinstance(m,Mixed):m.freeze()
    return m.eval(),time.perf_counter()-t

def main():
    out={'schema':'NFM-01D/v1','source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'dependencies':{n:hashlib.sha256((P.parent/n).read_bytes()).hexdigest() for n in ('pilot.py','preflight.py','lift/pilot_b.py','discovery/pilot_c.py')},'python':platform.python_version(),'torch':torch.__version__,'worlds':[]};rows=[]
    for w in range(W):
        seed=261024000+100*w;O=torch.linalg.qr(draw((8,8),seed)).Q;anchors=draw((64,8),seed+1);g,V=geometry(O,anchors,0.)
        assert g['rank']==7
        B=V[:7].T.float();u=V[-1:].T.float();x=draw((N,8),seed+2).float();d=draw((D,8),seed+3).float();y=teacher(x,O.float(),0.);e=teacher(d,O.float(),0.)
        a,b,q,t=x@B,y@B,d@B,e@B;stash=d@u
        rec=lambda z:z@B.T+stash@u.T;good=lambda z:((z>0)==(d>0)).all(-1)
        random=torch.linalg.qr(draw((7,7),seed+8)).Q.float();oracle=(V[:7]@O[:,1:]).float();wf,wi=lin(a,b),lin(b,a);base=rec(bias(t)@wi);bb=good(base)
        result={'world':w,'input_hashes':{k:digest(z) for k,z in [('O',O),('anchors',anchors),('train',x),('dev',d)]},'geometry':g,'arms':{},'linear':pack(bb)};preds={}
        for name,R,learn in [('svd',None,False),('random',random,False),('learned',None,True),('aligned',oracle,False),('mlp',None,False)]:
            torch.manual_seed(seed+4 if name!='mlp' else seed+5);m=Pair() if name=='mlp' else Mixed(R,learn);m,seconds=fit(m,a,b,seed+7)
            with torch.no_grad():
                pred=rec(m(t,True));bits=good(pred);preds[name]=pred
                arm={'signs':int(bits.sum()),'bits':pack(bits),'forward_mse':float((m(q)-t).square().mean()),'inverse_mse':float((pred-d).square().mean()),'params':sum(p.numel() for p in m.parameters()),'fit_s':seconds,'us_forward':timing(m,q[:1]),'us_inverse':timing(lambda z:m(z,True),t[:1])}
                if isinstance(m,Mixed):
                    R0=m.cached;arm['orthogonality']=float((R0.T@R0-torch.eye(7)).abs().max());assert arm['orthogonality']<1e-5
                    arm['rotation_from_identity']=float((R0-torch.eye(7)).norm());rt={}
                    for dt in (torch.float64,torch.float32,torch.bfloat16):
                        z=copy.deepcopy(m).to(dt);z.cached=None
                        # CPU BF16 solve unsupported: form rotation in FP32 and cast for inference.
                        if dt==torch.bfloat16:z.cached=m.rotation().to(dt)
                        else:z.freeze()
                        v=q.to(dt);rt[str(dt)]=float((z(z(v),True).double()-v.double()).abs().max())
                    assert rt['torch.float32']<1e-4;arm['roundtrip']=rt
                result['arms'][name]=arm
        with torch.no_grad():
            delta=preds['learned']-base;dose=delta.norm(dim=-1,keepdim=True);v=preds['mlp']-base;v=v/v.norm(dim=-1,keepdim=True).clamp_min(1e-12)*dose
            sh=draw((4,D,7),seed+9,torch.float32);sh=sh/sh.norm(dim=-1,keepdim=True).clamp_min(1e-12)*dose;sh=sh@B.T
            err=max(float((v.norm(dim=-1,keepdim=True)-dose).abs().max()),float((sh.norm(dim=-1,keepdim=True)-dose).abs().max()));assert err<1e-5
            ff,mm,hh=good(preds['learned']),good(base+v),good(base+sh);eff=lambda a,b:str(Fraction(int(a.sum())-int(b.sum()),D))
            rows.append(dict(unit_id=f'world-{w:02}',paired_effect=eff(ff,mm),sham_effects=[eff(z,bb) for z in hh]))
            result['matched']={'mlp':pack(mm),'shams':[pack(z) for z in hh],'dose_mean':float(dose.mean()),'dose_max':float(dose.max()),'dose_error':err,'recovery_corruption':[int(z.sum()) for z in (ff&~bb,bb&~ff,mm&~bb,bb&~mm)]}
        out['worlds'].append(result);print(w,{k:v['signs'] for k,v in result['arms'].items()},flush=True)
    spec=dict(schema_version=1,experiment_id='NFM-01D',independent_unit='fresh rotation, train and dev samples and fit seeds per synthetic world',alpha='0.05',scientific_min_effect='0.08',target_effect='0.16',measurement_resolution='0.00390625',sham_quantile='0.95',sham_confidence='0.95',planned_comparisons=1,confirm_units_planned=128,pilot_from_development_only=True,heldout_sealed=False,units_independent=True,pilot=rows)
    out['preflight']=preflight(spec);out['spec']=spec;(P/'receipt.json').write_text(json.dumps(out,sort_keys=True,separators=(',',':'))+'\n');print(json.dumps(out['preflight'],indent=2),flush=True)
if __name__=='__main__':main()
