"""Fresh-development spectral relocation; use sibling rg02 pilot.py."""
import hashlib, json, sys
from pathlib import Path
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'bpd_rg_02'))
from pilot import fit,make_x,dct,project,patch,exact,T
P=json.loads((HERE/'protocol.json').read_text())

def dump(path,obj):
    Path(path).write_text(json.dumps(obj,sort_keys=True,separators=(',',':'))+'\n')

def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def world(seed,n):
    rng=torch.Generator().manual_seed(seed)
    s=torch.tensor([[-1.,-1.],[-1.,1.],[1.,-1.],[1.,1.]]).repeat(n,1)
    sd=s.clone();sd[:,1]*=-1
    noise=.35*torch.randn(n,T,generator=rng).repeat_interleave(4,0)
    x,xd=make_x(s,noise),make_x(sd,noise)
    perm=torch.stack([torch.randperm(T,generator=rng) for _ in range(n)]).repeat_interleave(4,0)
    bases={'low':dct()[:4],'high':dct()[-4:]}
    for i in range(3): bases['r'+str(i)]=torch.linalg.qr(torch.randn(T,4,generator=rng)).Q.T
    return x,xd,(s+1)/2,(sd+1)/2,perm,bases

@torch.no_grad()
def measure(m,w,dose,mode):
    x,xd,y,yd,perm,bases=w
    ix=perm[:,:,None].expand_as(x)
    if mode=='joint': x,xd=x.gather(1,ix),xd.gather(1,ix)
    if mode=='phase_only':
        x,xd=x.clone(),xd.clone()
        x[:,:,1]=x[:,:,1].gather(1,perm);xd[:,:,1]=xd[:,:,1].gather(1,perm)
    clean,donor=m(x),m(xd); cs,ds=m.states(x),m.states(xd)
    if mode=='joint':
        torch.testing.assert_close(clean,m(w[0]),atol=1e-5,rtol=1e-5)
        torch.testing.assert_close(donor,m(w[1]),atol=1e-5,rtol=1e-5)
    ok0=exact(clean,y); eligible=~exact(clean,yd)
    rows={}; bits={}; n=len(x)//4
    for loop in (0,1):
        h,hd=cs[loop],ds[loop]
        torch.testing.assert_close(m.resume(h,loop),clean)
        z,ok,actual=patch(h,hd-h,0.)
        assert ok.all() and (actual==0).all()
        torch.testing.assert_close(m.resume(z,loop),clean)
        torch.testing.assert_close(m.resume(hd,loop),donor)
        for name,basis in bases.items():
            hp,ok,actual=patch(h,project(hd-h,basis),dose)
            pred=m.resume(hp,loop); recovered=eligible&exact(pred,yd)&ok
            corrupt=ok0&~exact(pred,y)
            key=f'{loop}:{name}'; bits[key]=recovered.float().reshape(n,4).mean(1)
            rows[key]={'recover':int(recovered.sum()),'corrupt':int(corrupt.sum()),'failed':int((~ok).sum()),'mean_relative_dose':float((actual/h.flatten(1).norm(dim=1)).mean()),'recover_bits':recovered.int().tolist(),'corrupt_bits':corrupt.int().tolist(),'delivery_bits':ok.int().tolist()}
    def interaction(a,b): return ((bits['1:'+a]-bits['1:'+b])-(bits['0:'+a]-bits['0:'+b]))/2
    effects=interaction('low','high'); shams=[interaction('r1','r0'),interaction('r2','r0')]
    roots=[dict(unit_id=f'rg03-{i:03}',paired_effect=str(float(effects[i])),sham_effects=[str(float(s[i])) for s in shams]) for i in range(n)]
    return dict(mode=mode,dose=dose,n_cases=len(x),clean=int(ok0.sum()),donor=int(exact(donor,yd).sum()),eligible=int(eligible.sum()),interaction=float(effects.mean()),sham_max=float(torch.stack(shams).abs().max()),rows=rows,roots=roots)

def main():
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    models=[fit(seed)[0] for seed in P['fit_seeds']]
    cal=world(P['calibration_seed'],P['calibration_roots'])
    candidates=[measure(models[0],cal,d,'ordered') for d in P['dose_candidates']]
    chosen=max(candidates,key=lambda r:(r['interaction'],-r['dose']))['dose']
    dump(HERE/'selection.json',dict(protocol_sha256=digest(HERE/'protocol.json'),selected_dose=chosen,calibration=candidates))
    # Fresh development is generated only after dose selection is persisted.
    dev=world(P['development_seed'],P['development_roots'])
    fits=[]
    for seed,m in zip(P['fit_seeds'],models):
        fits.append(dict(seed=seed,modes=[measure(m,dev,chosen,mode) for mode in ('ordered','joint','phase_only')]))
    primary=fits[0]['modes'][0]
    spec=dict(schema_version=1,experiment_id='BPD-RG-03',independent_unit=P['unit'],alpha='0.05',scientific_min_effect='0.08',target_effect='0.25',measurement_resolution='0.125',sham_quantile='0.95',sham_confidence='0.95',planned_comparisons=1,confirm_units_planned=128,pilot_from_development_only=True,heldout_sealed=False,units_independent=True,pilot=primary['roots'])
    dump(HERE/'power_input.json',spec)
    dump(HERE/'results.json',dict(protocol_sha256=digest(HERE/'protocol.json'),source_sha256=digest(__file__),parent_source_sha256=digest(HERE.parent/'bpd_rg_02'/'pilot.py'),selection_sha256=digest(HERE/'selection.json'),selected_dose=chosen,torch=str(torch.__version__),fits=fits))
    print('calibration',[(r['dose'],r['interaction']) for r in candidates],'selected',chosen)
    for f in fits:
        for r in f['modes']:
            print(f['seed'],r['mode'],r['clean'],r['donor'],r['interaction'],r['sham_max'],*[r['rows'][key]['recover'] for key in ('0:low','0:high','0:r0','1:low','1:high','1:r0')])
    print('all dose and full-head parity assertions passed')

if __name__=='__main__': main()
