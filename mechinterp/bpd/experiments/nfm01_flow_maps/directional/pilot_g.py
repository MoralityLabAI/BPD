"""NFM-01G: shared adaptive geometry + conditional directional shams; CPU only."""
import sys,json,hashlib,time,platform,copy,argparse,math,random,statistics
from pathlib import Path
from fractions import Fraction
from concurrent.futures import ProcessPoolExecutor
P=Path(__file__).resolve().parent
sys.path[:0]=[str(P.parent/k) for k in ('calibration','structure','mixing','discovery','lift','')]
from pilot_f import DEPS as OLD_DEPS
from pilot_e import Initialized,sha,native_teacher
from pilot_d import fit
from pilot_c import torch,nn,draw,teacher,geometry,lin,bias,digest,pack,Pair,preflight
DEPS=(*OLD_DEPS,'calibration/pilot_f.py')
W,N,D=64,512,256
BASE=261100000
NAMES=('linear','flow','mlp_raw','mlp_matched','fixed3',*[f'iso{i}' for i in range(4)],*[f'dir{i}' for i in range(4)])

def basis_search(O,anchors,V,seed):
    start=time.perf_counter();h=1e-4;eye=torch.eye(8,dtype=torch.float64)
    one=lambda x:native_teacher(x@O,1,True)@O.T
    J=(one(anchors[:,None]+h*eye)-one(anchors[:,None]-h*eye))/(2*h)
    B=V[:7].T;M=B.T@J@B-torch.eye(7,dtype=torch.float64)
    scale=M.square().mean().clamp_min(1e-30)
    obj=lambda U:(U.T@M@U).square().mean()/scale
    candidates=[];rotations=[];snapshots={};truth=V[:7]@O[:,4:]
    for k in range(12):
        X=nn.Parameter(draw((7,4),seed+10+k));opt=torch.optim.Adam([X],lr=.03)
        for _ in range(200):
            U=torch.linalg.qr(X,mode='reduced').Q;loss=obj(U)
            opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():
            Q=torch.linalg.qr(X,mode='complete').Q;U=Q[:,:4];R=torch.cat((Q[:,4:],U),-1)
            sv=torch.linalg.svdvals(U.T@truth).clamp(0,1)
            candidates.append(dict(loss=float(obj(U)),overlap=float(sv.square().mean()),max_angle=float(torch.rad2deg(torch.acos(sv.min())))))
            rotations.append(R.float())
        if k>=2:
            winner=min(range(k+1),key=lambda j:candidates[j]['loss'])
            snap=dict(starts=k+1,winner=winner,seconds=time.perf_counter()-start,**candidates[winner])
            if k==2:snapshots['fixed']=snap
            if snap['loss']<=1e-6 or k==11:
                snapshots['adaptive']=snap;break
    return rotations[snapshots['fixed']['winner']],rotations[snapshots['adaptive']['winner']],dict(candidates=candidates,**snapshots)

class SharedMLP(Initialized):
    def __init__(self,R):
        super().__init__(R,True);self.flow=Pair()

def unit(v):return v/v.norm(dim=-1,keepdim=True).clamp_min(1e-30)

def matched_shams(base,f,m,seed):
    # FP64 quotient coordinates; full-state stash is identical in all arms.
    df=f-base;dm=m-base;dose=df.norm(dim=-1,keepdim=True)
    # Deterministic fallback for zero MLP direction; never select using labels.
    norm=dm.norm(dim=-1,keepdim=True);fallback=torch.zeros_like(dm);fallback[...,0]=1
    u=torch.where(norm>1e-12,unit(dm),fallback)
    matched=base+u*dose
    r=base-(base*u).sum(-1,keepdim=True)*u;rn=r.norm(dim=-1,keepdim=True)
    v=torch.where(rn>1e-12,unit(r),torch.zeros_like(r))
    project=lambda x:(x*u).sum(-1,keepdim=True)*u+(x*v).sum(-1,keepdim=True)*v
    proj=project(df);res=(df-proj).norm(dim=-1,keepdim=True)
    noise=draw((4,D,7),seed+30);iso=unit(noise)*dose
    noise2=draw((4,D,7),seed+31);perp=noise2-project(noise2)
    assert float(perp.norm(dim=-1).min())>1e-12
    ds=proj+res*unit(perp)
    iso_states=base+iso;dir_states=base+ds
    # Norm, dot product, and output radius checks. Dot error also bounds cosine when dose is nonzero.
    nerr=max(float(((matched-base).norm(dim=-1,keepdim=True)-dose).abs().max()),float((iso.norm(dim=-1,keepdim=True)-dose).abs().max()),float((ds.norm(dim=-1,keepdim=True)-dose).abs().max()))
    perr=float((project(ds)-proj).abs().max())
    radiuserr=float((dir_states.norm(dim=-1)-f.norm(dim=-1)).abs().max())
    valid=dose.squeeze(-1)>1e-12
    coserr=float((((ds*u).sum(-1)-(df*u).sum(-1))/dose.squeeze(-1).clamp_min(1e-30))[...,valid].abs().max()) if bool(valid.any()) else 0.
    assert max(nerr,perr,radiuserr,coserr)<1e-5
    return matched,iso_states,dir_states,dict(dose_mean=float(dose.mean()),dose_max=float(dose.max()),dose_error=nerr,projection_error=perr,radius_error=radiuserr,cosine_error=coserr,zero_mlp_directions=int((norm<=1e-12).sum()),rank_one_spans=int((rn<=1e-12).sum()),mean_flow_cosine=float(((df*u).sum(-1)/dose.squeeze(-1).clamp_min(1e-30)).mean()),mean_mlp_radius_delta=float((matched.norm(dim=-1)-f.norm(dim=-1)).abs().mean()))

def run_world(w):
    seed=BASE+100*w
    O=torch.linalg.qr(draw((8,8),seed)).Q;anchors=draw((64,8),seed+1)
    start=time.perf_counter();g,V=geometry(O,anchors,0.);rank_s=time.perf_counter()-start;assert g['rank']==7
    B=V[:7].T.float();u=V[-1:].T.float();R3,R,st=basis_search(O,anchors,V,seed)
    x=draw((N,8),seed+2).float();d=draw((D,8),seed+3).float();y=teacher(x,O.float(),0.);e=teacher(d,O.float(),0.)
    a,b,q,t=x@B,y@B,d@B,e@B;stash=(d@u).double();B64=B.double();u64=u.double()
    rec=lambda z:z.double()@B64.T+stash@u64.T;good=lambda z:((rec(z)>0)==(d>0)).all(-1)
    wf,wi=lin(a,b),lin(b,a);base=(bias(t)@wi).double();bits={'linear':good(base)};preds={}
    out=dict(world=w,seed=seed,input_hashes={k:digest(z) for k,z in [('O',O),('anchors',anchors),('train',x),('dev',d)]},geometry=g,rank_s=rank_s,structure=st,arms={})
    for name,rotation in [('flow',R),('mlp_raw',R),('fixed3',R3)]:
        torch.manual_seed(seed+(5 if name=='mlp_raw' else 4));m=SharedMLP(rotation) if name=='mlp_raw' else Initialized(rotation,True)
        m,seconds=fit(m,a,b,seed+7)
        with torch.no_grad():
            pred=m(t,True).double();preds[name]=pred;bits[name]=good(pred)
            arm=dict(signs=int(bits[name].sum()),forward_mse=float((m(q)-t).square().mean()),inverse_mse=float((rec(pred)-d).square().mean()),params=sum(p.numel() for p in m.parameters()),fit_s=seconds,orthogonality=float((m.cached.T@m.cached-torch.eye(7)).abs().max()))
            assert arm['orthogonality']<1e-5
            if name!='mlp_raw':
                rt={}
                for dt in (torch.float32,torch.bfloat16):
                    z=copy.deepcopy(m).to(dt);z.cached=None
                    if dt==torch.bfloat16:z.cached=m.rotation().to(dt)
                    else:z.freeze()
                    v=q.to(dt);rt[str(dt)]=float((z(z(v),True).double()-v.double()).abs().max())
                assert rt['torch.float32']<1e-4;arm['roundtrip']=rt
            out['arms'][name]=arm
    with torch.no_grad():
        m,iso,ds,metrics=matched_shams(base,preds['flow'],preds['mlp_raw'],seed)
        # Check physical ambient geometry too (basis was stored FP32).
        flowdelta=rec(preds['flow'])-rec(base);amp=flowdelta.norm(dim=-1)
        ambient_dose=max(float(((rec(m)-rec(base)).norm(dim=-1)-amp).abs().max()),float(((rec(iso)-rec(base)).norm(dim=-1)-amp).abs().max()),float(((rec(ds)-rec(base)).norm(dim=-1)-amp).abs().max()))
        ambient_radius=float((rec(ds).norm(dim=-1)-rec(preds['flow']).norm(dim=-1)).abs().max())
        assert max(ambient_dose,ambient_radius)<1e-5
        metrics.update(ambient_dose_error=ambient_dose,ambient_radius_error=ambient_radius)
        bits['mlp_matched']=good(m)
        for i in range(4):bits[f'iso{i}']=good(iso[i]);bits[f'dir{i}']=good(ds[i])
        bb,ff,mm=[bits[k] for k in ('linear','flow','mlp_matched')]
        metrics['recovery_corruption']=[int(z.sum()) for z in (ff&~bb,bb&~ff,mm&~bb,bb&~mm,ff&~mm,mm&~ff)]
        out['matched']=metrics;out['masks']={k:pack(bits[k]) for k in NAMES}
    return out

def specs(worlds):
    pop=lambda s:int(s,16).bit_count();rows={'directional':[],'historical':[]}
    for w in worlds:
        c={k:pop(v) for k,v in w['masks'].items()};eff=lambda a,b:str(Fraction(c[a]-c[b],D))
        for gate,prefix,baseline in [('directional','dir','mlp_matched'),('historical','iso','linear')]:
            rows[gate].append(dict(unit_id=f"world-{w['world']:02}",paired_effect=eff('flow','mlp_matched'),sham_effects=[eff(f'{prefix}{i}',baseline) for i in range(4)]))
    return {k:dict(schema_version=1,experiment_id='NFM-01G-'+k,independent_unit='fresh rotation, train and dev draws and fit seeds within one synthetic teacher family',alpha='0.05',scientific_min_effect='0.08',target_effect='0.16',measurement_resolution='0.00390625',sham_quantile='0.95',sham_confidence='0.95',planned_comparisons=1,confirm_units_planned=128,pilot_from_development_only=True,heldout_sealed=False,units_independent=True,pilot=v) for k,v in rows.items()}

def summarize(worlds):
    pop=lambda s:int(s,16).bit_count();counts=[{k:pop(v) for k,v in w['masks'].items()} for w in worlds]
    effects=[(c['flow']-c['mlp_matched'])/D for c in counts];n=len(effects);win=sum(v>0 for v in effects);loss=sum(v<0 for v in effects);m=win+loss
    rng=random.Random(261106999);boots=sorted(statistics.mean(rng.choices(effects,k=n)) for _ in range(10000))
    return dict(n=n,totals={k:sum(c[k] for c in counts) for k in NAMES},wins=win,losses=loss,ties=n-m,sign_p=min(1.,2*sum(math.comb(m,i) for i in range(min(win,loss)+1))/2**m),bootstrap95=[boots[250],boots[9749]],primary=statistics.mean(effects),root_sd=statistics.stdev(effects),adaptive_vs_fixed_pp=100*statistics.mean((c['flow']-c['fixed3'])/D for c in counts),adaptive_vs_fixed_wins=sum(c['flow']>c['fixed3'] for c in counts),adaptive_vs_fixed_losses=sum(c['flow']<c['fixed3'] for c in counts),geometry={k:dict(success=sum(w['structure'][k]['max_angle']<=.1 for w in worlds),objective_pass=sum(w['structure'][k]['loss']<=1e-6 for w in worlds),starts=sum(w['structure'][k]['starts'] for w in worlds),mean_s=statistics.mean(w['structure'][k]['seconds'] for w in worlds)) for k in ('fixed','adaptive')},arms={k:{j:statistics.mean(w['arms'][k][j] for w in worlds) for j in ('forward_mse','inverse_mse','fit_s','params')} for k in ('flow','mlp_raw','fixed3')},mean_dose=statistics.mean(w['matched']['dose_mean'] for w in worlds),max_dose=max(w['matched']['dose_max'] for w in worlds),mean_cosine=statistics.mean(w['matched']['mean_flow_cosine'] for w in worlds),max_errors={k:max(w['matched'][k] for w in worlds) for k in ('dose_error','projection_error','radius_error','cosine_error','ambient_dose_error','ambient_radius_error')},degenerate={k:sum(w['matched'][k] for w in worlds) for k in ('zero_mlp_directions','rank_one_spans')},recovery_corruption=[sum(w['matched']['recovery_corruption'][i] for w in worlds) for i in range(6)],roundtrip={dt:max(w['arms']['flow']['roundtrip'][dt] for w in worlds) for dt in ('torch.float32','torch.bfloat16')},preflight={k:preflight(v) for k,v in specs(worlds).items()})

def main():
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=4);p.add_argument('--smoke',action='store_true');args=p.parse_args()
    if args.smoke:
        r=run_world(-10);print(json.dumps(r['matched'],indent=2));return
    worlds=[];start=time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for r in ex.map(run_world,range(W)):
            worlds.append(r);print('world',r['world'],r['arms']['flow']['signs'],int(r['masks']['mlp_matched'],16).bit_count(),flush=True)
            (P/'partial.json').write_text(json.dumps(worlds,sort_keys=True,separators=(',',':'))+'\n')
    out=dict(schema='NFM-01G/v1',source_sha256=sha(Path(__file__)),dependencies={n:sha(P.parent/n) for n in DEPS},python=platform.python_version(),torch=torch.__version__,workers=args.workers,wall_s=time.perf_counter()-start,worlds=worlds)
    (P/'receipt.json').write_text(json.dumps(out,sort_keys=True,separators=(',',':'))+'\n')
    for k,v in specs(worlds).items():(P/f'pilot_{k}.json').write_text(json.dumps(v,indent=2,sort_keys=True)+'\n')
    s=summarize(worlds);(P/'summary.json').write_text(json.dumps(s,indent=2,sort_keys=True)+'\n');print(json.dumps(s,indent=2),flush=True)
if __name__=='__main__':main()
