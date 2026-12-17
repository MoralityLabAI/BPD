"""NFM-01E: train-only Jacobian coupling basis, synthetic CPU development."""
import sys,json,hashlib,time,platform,copy
from pathlib import Path
from fractions import Fraction
P=Path(__file__).resolve().parent
sys.path[:0]=[str(P.parent/'mixing'),str(P.parent/'discovery'),str(P.parent/'lift'),str(P.parent)]
from pilot_d import Mixed,fit,W,N,D
from pilot_c import torch,nn,draw,teacher,geometry,lin,bias,digest,pack,Pair,preflight
from pilot import teacher as native_teacher,timing
ARMS=('svd','random','identity','jac_fixed','jac_learned','aligned','mlp')
DEPS=('pilot.py','preflight.py','lift/pilot_b.py','discovery/pilot_c.py','mixing/pilot_d.py')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
class Initialized(Mixed):
    def rotation(self):
        R=super().rotation()
        return self.fixed@R if self.learn else R

def structure(O,anchors,V,seed):
    t0=time.perf_counter();h=1e-4;eye=torch.eye(8,dtype=torch.float64)
    one=lambda x:native_teacher(x@O,1,True)@O.T
    J=(one(anchors[:,None]+h*eye)-one(anchors[:,None]-h*eye))/(2*h)
    B=V[:7].T;M=B.T@J@B-torch.eye(7,dtype=torch.float64)
    scale=M.square().mean().clamp_min(1e-30)
    obj=lambda U:(U.T@M@U).square().mean()/scale
    candidates=[]
    for k in range(3):
        X=nn.Parameter(draw((7,4),seed+10+k));opt=torch.optim.Adam([X],lr=.03)
        for _ in range(200):
            U=torch.linalg.qr(X,mode='reduced').Q;loss=obj(U)
            opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():
            Q=torch.linalg.qr(X,mode='complete').Q;U=Q[:,:4]
            R=torch.cat((Q[:,4:],U),-1);candidates.append((float(obj(U)),R.detach()))
    winner=min(range(3),key=lambda k:candidates[k][0]);loss,R=candidates[winner]
    elapsed=time.perf_counter()-t0
    # Privileged geometry readout only, after train-only selection.
    U=R[:,3:];truth=V[:7]@O[:,4:];sv=torch.linalg.svdvals(U.T@truth).clamp(0,1)
    return R.float(),dict(loss=loss,restart_losses=[z[0] for z in candidates],winner=winner,projector_overlap=float(sv.square().mean()),max_angle=float(torch.rad2deg(torch.acos(sv.min()))),seconds=elapsed,jacobian_input_sha256=digest(anchors))

def main():
    out=dict(schema='NFM-01E/v1',source_sha256=sha(Path(__file__)),dependencies={n:sha(P.parent/n) for n in DEPS},python=platform.python_version(),torch=torch.__version__,worlds=[]);rows=[]
    for w in range(W):
        seed=261025000+100*w;O=torch.linalg.qr(draw((8,8),seed)).Q;anchors=draw((64,8),seed+1)
        t0=time.perf_counter();g,V=geometry(O,anchors,0.);geo_s=time.perf_counter()-t0;assert g['rank']==7
        B=V[:7].T.float();u=V[-1:].T.float();R,st=structure(O,anchors,V,seed)
        x=draw((N,8),seed+2).float();d=draw((D,8),seed+3).float();y=teacher(x,O.float(),0.);e=teacher(d,O.float(),0.)
        a,b,q,t=x@B,y@B,d@B,e@B;stash=d@u
        rec=lambda z:z@B.T+stash@u.T;good=lambda z:((z>0)==(d>0)).all(-1)
        random=torch.linalg.qr(draw((7,7),seed+8)).Q.float();oracle=(V[:7]@O[:,1:]).float();wi=lin(b,a);base=rec(bias(t)@wi);bb=good(base)
        specs=[('svd',None,False),('random',random,False),('identity',None,True),('jac_fixed',R,False),('jac_learned',R,True),('aligned',oracle,False),('mlp',None,False)]
        result=dict(world=w,input_hashes={k:digest(z) for k,z in [('O',O),('anchors',anchors),('train',x),('dev',d)]},geometry=g,geometry_s=geo_s,structure=st,arms={},linear=pack(bb));preds={}
        for name,R0,learn in specs:
            torch.manual_seed(seed+4 if name!='mlp' else seed+5);m=Pair() if name=='mlp' else Initialized(R0,learn);m,seconds=fit(m,a,b,seed+7)
            with torch.no_grad():
                pred=rec(m(t,True));bits=good(pred);preds[name]=pred
                arm=dict(signs=int(bits.sum()),bits=pack(bits),forward_mse=float((m(q)-t).square().mean()),inverse_mse=float((pred-d).square().mean()),params=sum(p.numel() for p in m.parameters()),fit_s=seconds,us_forward=timing(m,q[:1]),us_inverse=timing(lambda z:m(z,True),t[:1]))
                if isinstance(m,Mixed):
                    arm['orthogonality']=float((m.cached.T@m.cached-torch.eye(7)).abs().max());assert arm['orthogonality']<1e-5
                    rt={}
                    for dt in (torch.float64,torch.float32,torch.bfloat16):
                        z=copy.deepcopy(m).to(dt);z.cached=None
                        if dt==torch.bfloat16:z.cached=m.rotation().to(dt)
                        else:z.freeze()
                        v=q.to(dt);rt[str(dt)]=float((z(z(v),True).double()-v.double()).abs().max())
                    assert rt['torch.float32']<1e-4;arm['roundtrip']=rt
                result['arms'][name]=arm
        with torch.no_grad():
            delta=preds['jac_learned']-base;dose=delta.norm(dim=-1,keepdim=True);v=preds['mlp']-base;v=v/v.norm(dim=-1,keepdim=True).clamp_min(1e-12)*dose
            sh=draw((4,D,7),seed+9,torch.float32);sh=sh/sh.norm(dim=-1,keepdim=True).clamp_min(1e-12)*dose;sh=sh@B.T
            err=max(float((v.norm(dim=-1,keepdim=True)-dose).abs().max()),float((sh.norm(dim=-1,keepdim=True)-dose).abs().max()));assert err<1e-5
            ff,mm,hh=good(preds['jac_learned']),good(base+v),good(base+sh);eff=lambda a,b:str(Fraction(int(a.sum())-int(b.sum()),D))
            rows.append(dict(unit_id=f'world-{w:02}',paired_effect=eff(ff,mm),sham_effects=[eff(z,bb) for z in hh]))
            result['matched']=dict(mlp=pack(mm),shams=[pack(z) for z in hh],dose_mean=float(dose.mean()),dose_max=float(dose.max()),dose_error=err,recovery_corruption=[int(z.sum()) for z in (ff&~bb,bb&~ff,mm&~bb,bb&~mm)])
        out['worlds'].append(result);print(w,round(st['projector_overlap'],6),{k:v['signs'] for k,v in result['arms'].items()},flush=True)
    spec=dict(schema_version=1,experiment_id='NFM-01E',independent_unit='fresh rotation, train and dev samples and fit seeds per synthetic world',alpha='0.05',scientific_min_effect='0.08',target_effect='0.16',measurement_resolution='0.00390625',sham_quantile='0.95',sham_confidence='0.95',planned_comparisons=1,confirm_units_planned=128,pilot_from_development_only=True,heldout_sealed=False,units_independent=True,pilot=rows)
    out['preflight']=preflight(spec);out['spec']=spec;(P/'receipt.json').write_text(json.dumps(out,sort_keys=True,separators=(',',':'))+'\n');print(json.dumps(out['preflight'],indent=2),flush=True)
if __name__=='__main__':main()
