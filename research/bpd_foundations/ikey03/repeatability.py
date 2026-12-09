"""Post-primary exploratory repeatability audit; reuses roots, resamples anchors."""
import json, sys
from pathlib import Path
import numpy as np
import pilot as p

def run(root):
    allrows=[]
    original=json.loads((root/'receipt.json').read_text())
    for i,s in enumerate(np.random.SeedSequence(p.SEED).spawn(p.R)):
        regime='exchange' if np.random.default_rng(s).integers(2)==0 else 'sign'
        r=np.random.default_rng(s.spawn(3)[2]); prob=np.array([.09,.09,.16,.24] if regime=='exchange' else [.5,.08,.14,.22])
        m=[p.frame(r,w,True) for w in (4,6,8)]; f=[]; cal=[]; labels=[]; noise=[]
        for j,M in enumerate(m):
            z=((r.random((p.N,p.D))<prob)-prob)/np.sqrt(prob*(1-prob))*r.choice([.7,1.3],(p.N,1)); f.append(p.fit(z@M,i*3+j))
            st=r.choice([-1.,1.],(128,p.D)); st[:,0]=np.tile([-1.,1.],64); cal.append(p.norm((st*r.uniform(.4,.8,(128,p.D)))@M)); labels.append(st[:,0]); noise.append(r.random(128))
        ab,bc,ac=p.cost(f[0],f[1]),p.cost(f[1],f[2]),p.cost(f[0],f[2]); loss=ab[:,None]+ac[None,:]+bc[p.REL]; g=p.atlas(f,loss)
        amp=r.uniform(.85,1.15,(p.K,p.D)); amp[:,0]=r.uniform(1.1,1.4,p.K); x=p.norm((p.DS*amp)@m[0]); base=p.norm((p.RS*amp)@m[2]); dec=np.linalg.pinv(m[2])
        def sc(T):
            b,e=p.evaluate(base,x@T,dec); assert b is not None and e<1e-10
            return p.score(b)
        geom=sc(g); y=[a[:32]*np.where(b[:32]<.2,-1,1) for a,b in zip(labels,noise)]; a=[p.anchor(ff,xx[:32],yy) for ff,xx,yy in zip(f,cal,y)]; h=p.atlas(f,loss,a); gate=all(z[2] for z in a)
        ref=[sc(h),sc(h if gate else g),gate]; o=original['rows'][i][2]
        assert geom==o['arms']['geometry'] and ref[0]==o['arms']['hard_32_20'] and ref[1]==o['arms']['gate_32_20'] and gate==o['gate']['32_20']
        rr=np.random.default_rng(np.random.SeedSequence([410903,9031,i])); rep=[]
        for j in range(4):
            a=[]
            for ff,M in zip(f,m):
                st=rr.choice([-1.,1.],(32,p.D)); st[:,0]=np.tile([-1.,1.],16); zz=p.norm((st*rr.uniform(.4,.8,(32,p.D)))@M); yy=st[:,0]*np.where(rr.random(32)<.2,-1,1); a.append(p.anchor(ff,zz,yy))
            use=all(z[2] for z in a); h=p.atlas(f,loss,a); rep.append([sc(h),sc(h if use else g),use])
        allrows.append(dict(root=i,ref=ref,rep=rep))
    return allrows

if __name__=='__main__':
    root=Path(sys.argv[1]); rows=run(root); (root/'repeat_receipt.json').write_text(json.dumps(rows,separators=(',',':'))+'\n')
    diffs=[[[(r['rep'][j][k][0]-r['ref'][k][0])/p.K for j in range(4)] for k in range(2)] for r in rows]; d=np.array(diffs)
    # At n=64, sample maximum covers 95th percentile with >=95% confidence.
    floor=np.max(np.abs(d),axis=(0,2)); mean=np.mean([[[z[k][0]/p.K for k in (0,1)] for z in r['rep']] for r in rows],axis=(0,1))
    out=dict(replay_roots=len(rows),mean_repeat_accuracy=mean.tolist(),max_repeat_difference=floor.tolist(),nonzero_roots=(np.max(np.abs(d),axis=2)>0).sum(0).tolist(),gate_acceptances=int(sum(z[2] for r in rows for z in r['rep'])),repeat_banks=4*len(rows))
    (root/'repeat_summary.json').write_text(json.dumps(out,sort_keys=True,separators=(',',':'))+'\n')
    spec=json.loads((root/'planner_input.json').read_text()); spec['experiment_id']+='-REPEATABILITY-SENSITIVITY'; spec['external_sham_floor']=f'{int(round(floor[1]*p.K))}/96'; spec['external_sham_source']='Exploratory 95/95 sample-max of gated anchor repeatability, four independent model-local calibration banks per root vs original; reliability sensitivity, not a calibrated null.'; (root/'repeat_planner.json').write_text(json.dumps(spec,sort_keys=True,separators=(',',':'))+'\n')
