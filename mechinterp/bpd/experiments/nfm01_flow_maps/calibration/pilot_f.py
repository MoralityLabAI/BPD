"""NFM-01F: disjoint bounded restart geometry and frozen E calibration, CPU."""
import sys, json, hashlib, time, platform, copy, argparse, math, random, statistics
from fractions import Fraction
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
P=Path(__file__).resolve().parent
sys.path[:0]=[str(P.parent/k) for k in ('structure','mixing','discovery','lift','')]
from pilot_e import Initialized, structure, sha, native_teacher
from pilot_d import fit
from pilot_c import torch, nn, draw, teacher, geometry, lin, bias, digest, pack, Pair, preflight
from pilot import timing
DEPS=('pilot.py','preflight.py','lift/pilot_b.py','discovery/pilot_c.py','mixing/pilot_d.py','structure/pilot_e.py')
W,N,D=64,512,256

def geometry_world(w):
    seed=261026000+100*w
    O=torch.linalg.qr(draw((8,8),seed)).Q; anchors=draw((64,8),seed+1)
    t0=time.perf_counter(); g,V=geometry(O,anchors,0.); rank_s=time.perf_counter()-t0
    assert g['rank']==7
    t0=time.perf_counter(); h=1e-4; eye=torch.eye(8,dtype=torch.float64)
    one=lambda x:native_teacher(x@O,1,True)@O.T
    J=(one(anchors[:,None]+h*eye)-one(anchors[:,None]-h*eye))/(2*h)
    B=V[:7].T; M=B.T@J@B-torch.eye(7,dtype=torch.float64)
    scale=M.square().mean().clamp_min(1e-30)
    obj=lambda U:(U.T@M@U).square().mean()/scale
    truth=V[:7]@O[:,4:]; candidates=[]; snapshots={}
    for k in range(12):
        X=nn.Parameter(draw((7,4),seed+10+k)); opt=torch.optim.Adam([X],lr=.03)
        for _ in range(200):
            U=torch.linalg.qr(X,mode='reduced').Q; loss=obj(U)
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            U=torch.linalg.qr(X,mode='reduced').Q; s=torch.linalg.svdvals(U.T@truth).clamp(0,1)
            candidates.append(dict(loss=float(obj(U)),overlap=float(s.square().mean()),max_angle=float(torch.rad2deg(torch.acos(s.min())))))
        if k>=2:
            win=min(range(k+1),key=lambda i:candidates[i]['loss'])
            snap=dict(starts=k+1,winner=win,seconds=time.perf_counter()-t0,**candidates[win])
            if k==2:snapshots['fixed']=snap
            if snap['loss']<=1e-6 or k==11:
                snapshots['bounded']=snap;break
    return dict(world=w,seed=seed,rank=g,rank_s=rank_s,input_hashes={'rotation':digest(O),'anchors':digest(anchors)},candidates=candidates,**snapshots)

def calibration_world(w):
    seed=261036000+100*w
    O=torch.linalg.qr(draw((8,8),seed)).Q; anchors=draw((64,8),seed+1)
    t0=time.perf_counter();g,V=geometry(O,anchors,0.);rank_s=time.perf_counter()-t0;assert g['rank']==7
    B=V[:7].T.float();u=V[-1:].T.float();R,st=structure(O,anchors,V,seed)
    x=draw((N,8),seed+2).float();d=draw((D,8),seed+3).float();y=teacher(x,O.float(),0.);e=teacher(d,O.float(),0.)
    a,b,q,t=x@B,y@B,d@B,e@B;stash=d@u
    rec=lambda z:z@B.T+stash@u.T;good=lambda z:((z>0)==(d>0)).all(-1)
    wi=lin(b,a);base=rec(bias(t)@wi);bb=good(base)
    out=dict(world=w,seed=seed,input_hashes={k:digest(z) for k,z in [('O',O),('anchors',anchors),('train',x),('dev',d)]},geometry=g,rank_s=rank_s,structure=st,linear=pack(bb),arms={});preds={}
    for name in ('flow','mlp'):
        torch.manual_seed(seed+(4 if name=='flow' else 5));m=Initialized(R,True) if name=='flow' else Pair();m,seconds=fit(m,a,b,seed+7)
        with torch.no_grad():
            pred=rec(m(t,True));bits=good(pred);preds[name]=pred
            arm=dict(bits=pack(bits),signs=int(bits.sum()),forward_mse=float((m(q)-t).square().mean()),inverse_mse=float((pred-d).square().mean()),params=sum(p.numel() for p in m.parameters()),fit_s=seconds)
            if name=='flow':
                arm['orthogonality']=float((m.cached.T@m.cached-torch.eye(7)).abs().max());assert arm['orthogonality']<1e-5
                rt={}
                for dt in (torch.float32,torch.bfloat16):
                    z=copy.deepcopy(m).to(dt);z.cached=None
                    if dt==torch.bfloat16:z.cached=m.rotation().to(dt)
                    else:z.freeze()
                    v=q.to(dt);rt[str(dt)]=float((z(z(v),True).double()-v.double()).abs().max())
                assert rt['torch.float32']<1e-4;arm['roundtrip']=rt
            out['arms'][name]=arm
    with torch.no_grad():
        delta=preds['flow']-base;dose=delta.norm(dim=-1,keepdim=True);v=preds['mlp']-base;v=v/v.norm(dim=-1,keepdim=True).clamp_min(1e-12)*dose
        sh=draw((4,D,7),seed+9,torch.float32);sh=sh/sh.norm(dim=-1,keepdim=True).clamp_min(1e-12)*dose;sh=sh@B.T
        err=max(float((v.norm(dim=-1,keepdim=True)-dose).abs().max()),float((sh.norm(dim=-1,keepdim=True)-dose).abs().max()));assert err<1e-5
        ff,mm,hh=good(preds['flow']),good(base+v),good(base+sh)
        out['matched']=dict(mlp=pack(mm),shams=[pack(z) for z in hh],dose_mean=float(dose.mean()),dose_max=float(dose.max()),dose_error=err,recovery_corruption=[int(z.sum()) for z in (ff&~bb,bb&~ff,mm&~bb,bb&~mm)])
    return out

def spec_from(worlds):
    pop=lambda s:int(s,16).bit_count()
    rows=[]
    for w in worlds:
        base=pop(w['linear']); f=pop(w['arms']['flow']['bits']); m=pop(w['matched']['mlp'])
        rows.append(dict(unit_id=f"world-{w['world']:02}",paired_effect=str(Fraction(f-m,D)),sham_effects=[str(Fraction(pop(h)-base,D)) for h in w['matched']['shams']]))
    return dict(schema_version=1,experiment_id='NFM-01F',independent_unit='fresh rotation, train and dev draws and fit seeds within one synthetic teacher family',alpha='0.05',scientific_min_effect='0.08',target_effect='0.16',measurement_resolution='0.00390625',sham_quantile='0.95',sham_confidence='0.95',planned_comparisons=1,confirm_units_planned=128,pilot_from_development_only=True,heldout_sealed=False,units_independent=True,pilot=rows)

def summarize(g,c):
    pop=lambda s:int(s,16).bit_count()
    effects=[(pop(w['arms']['flow']['bits'])-pop(w['matched']['mlp']))/D for w in c]
    n=len(effects); win=sum(v>0 for v in effects);loss=sum(v<0 for v in effects);k=min(win,loss);m=win+loss
    rng=random.Random(261036999);boots=sorted(statistics.mean(rng.choices(effects,k=n)) for _ in range(10000))
    return dict(geometry={k:dict(success=sum(w[k]['max_angle']<=.1 for w in g),objective_pass=sum(w[k]['loss']<=1e-6 for w in g),starts=sum(w[k]['starts'] for w in g),mean_seconds=statistics.mean(w[k]['seconds'] for w in g)) for k in ('fixed','bounded')},calibration=dict(roots=n,flow=sum(pop(w['arms']['flow']['bits']) for w in c),mlp=sum(pop(w['arms']['mlp']['bits']) for w in c),matched_mlp=sum(pop(w['matched']['mlp']) for w in c),linear=sum(pop(w['linear']) for w in c),shams=[sum(pop(w['matched']['shams'][j]) for w in c) for j in range(4)],wins=win,losses=loss,ties=n-m,sign_p=min(1.,2*sum(math.comb(m,i) for i in range(k+1))/2**m),bootstrap95=[boots[250],boots[9749]],recovery_corruption=[sum(w['matched']['recovery_corruption'][i] for w in c) for i in range(4)],geometry_success=sum(w['structure']['max_angle']<=.1 for w in c),max_fp32=max(w['arms']['flow']['roundtrip']['torch.float32'] for w in c),max_bf16=max(w['arms']['flow']['roundtrip']['torch.bfloat16'] for w in c),max_dose_error=max(w['matched']['dose_error'] for w in c),dose_mean=statistics.mean(w['matched']['dose_mean'] for w in c),dose_max=max(w['matched']['dose_max'] for w in c),arms={name:{key:statistics.mean(w['arms'][name][key] for w in c) for key in ('forward_mse','inverse_mse','fit_s')} for name in ('flow','mlp')}))

def main():
    a=argparse.ArgumentParser();a.add_argument('--workers',type=int,default=3);a.add_argument('--stage',choices=('geometry','calibration','all'),default='all');args=a.parse_args()
    stages=('geometry','calibration') if args.stage=='all' else (args.stage,)
    for stage in stages:
        fn=geometry_world if stage=='geometry' else calibration_world; rows=[];start=time.perf_counter()
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for r in ex.map(fn,range(W)):
                rows.append(r);print(stage,r['world'],flush=True)
                (P/f'{stage}.partial.json').write_text(json.dumps(rows,sort_keys=True,separators=(',',':'))+'\n')
        data=dict(schema='NFM-01F/'+stage+'/v1',source_sha256=sha(Path(__file__)),dependencies={n:sha(P.parent/n) for n in DEPS},python=platform.python_version(),torch=torch.__version__,workers=args.workers,wall_s=time.perf_counter()-start,worlds=rows)
        (P/f'{stage}.json').write_text(json.dumps(data,sort_keys=True,separators=(',',':'))+'\n')
    if all((P/f'{k}.json').exists() for k in ('geometry','calibration')):
        g,c=[json.loads((P/f'{k}.json').read_text())['worlds'] for k in ('geometry','calibration')];s=spec_from(c)
        (P/'pilot.json').write_text(json.dumps(s,indent=2,sort_keys=True)+'\n')
        summary=summarize(g,c);summary['preflight']=preflight(s)
        (P/'summary.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n');print(json.dumps(summary,indent=2),flush=True)
if __name__=='__main__':main()
