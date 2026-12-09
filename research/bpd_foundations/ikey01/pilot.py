"""BPD-IKEY-01: synthetic engineering diagnostic; not upstream iKey."""
import argparse, hashlib, itertools, json, platform
from pathlib import Path
import numpy as np
import sklearn
from sklearn.decomposition import FastICA

D, N, CASES, ROOTS = 4, 4096, 128, 64
PERMS = list(itertools.permutations(range(D)))

def draw(rng, n):
    p = np.array([.045, .075, .12, .18])
    u = (rng.random((n,D)) < p).astype(float)
    shared = rng.choice([.7, 1.3], size=(n,1))
    return (u-p)/np.sqrt(p*(1-p))*shared

def orth(rng):
    q,r = np.linalg.qr(rng.normal(size=(D,D)))
    return q * np.sign(np.diag(r))

def concepts(x, seed):
    fit = FastICA(n_components=D, whiten='unit-variance', random_state=seed,
                  max_iter=1000, tol=1e-5).fit(x)
    a = fit.transform(x)
    skew = np.mean(a**3,axis=0)
    sign = np.where(skew>=0,1.,-1.)
    a = a*sign
    # Polar orthogonalization: an actual orthogonal transport, not whitening.
    u,_,v = np.linalg.svd(fit.components_.T*sign,full_matrices=False)
    basis = u@v
    return basis, np.corrcoef((a*a).T), np.abs(skew), np.mean(a**4,axis=0)-3, int(fit.n_iter_)

def align(a,b,seed):
    ua,ca,sa,ka,ia=concepts(a,seed)
    ub,cb,sb,kb,ib=concepts(b,seed+1)
    def cost(p):
        p=list(p)
        return (np.mean((ca-cb[np.ix_(p,p)])**2) +
                np.mean(((sa-sb[p])/5)**2) + np.mean(((ka-kb[p])/25)**2))
    p=min(PERMS,key=cost)
    return ua@ub[:,p].T, max(ia,ib)

def procrustes(a,b):
    u,_,v=np.linalg.svd(a.T@b)
    return u@v

def score(r, x, qb, bit):
    # Each of the 20 unary continuation words either resets or XORs the bit.
    # Complete signature equality is equivalent to initial bit equality since
    # the fixed words include identity. Do not count the words as new roots.
    pred=(x@r@qb.T)[:,0]>0
    return int(np.count_nonzero(pred==bit))

def run(seed=410901):
    rows=[]
    for i,seq in enumerate(np.random.SeedSequence(seed).spawn(ROOTS)):
        rng=np.random.default_rng(seq)
        qa,qb,qc=[orth(rng) for _ in range(3)]
        # All fitting samples independently generated, no cross-model pairs.
        a,b,c=[draw(rng,N)@q for q in (qa,qb,qc)]
        ab,ia=align(a,b,i*10); bc,ib=align(b,c,i*10+2); ac,ic=align(a,c,i*10+4)
        latent=draw(rng,CASES); x=latent@qa; bit=latent[:,0]>0
        paired=draw(rng,N); oracle=procrustes(paired@qa,paired@qb)
        # Frozen random orthogonal maps preserve the state radius exactly,
        # but do not match recipient-relative displacement; synthetic only.
        random_maps=[orth(rng) for _ in range(5)]
        rs=[score(r,x,qb,bit) for r in random_maps]
        rows.append(dict(root=i,ikey=score(ab,x,qb,bit),paired=score(oracle,x,qb,bit),
            random=rs, direct=score(ac,x,qc,bit), via=score(ab@bc,x,qc,bit),
            orientation_error=float(np.linalg.norm(ab-qa.T@qb)/np.sqrt(D)),
            cycle_error=float(np.linalg.norm(ac-ab@bc)/np.sqrt(D)),
            max_ica_iterations=max(ia,ib,ic), positive_bits=int(bit.sum())))
    # Explicit exact ambiguity: two equiprobable points with opposite labels.
    points=np.array([[-1.],[1.]])
    assert np.array_equal(np.sort(points[:,0]),np.sort((-points)[:,0]))
    assert np.mean((points[:,0]>0)==((-points[:,0])>0))==0
    return dict(seed=seed,roots=ROOTS,cases_per_root=CASES,fit_samples_per_model=N,
        python=platform.python_version(),numpy=np.__version__,sklearn=sklearn.__version__,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        symmetry={'distribution_equal':True,'identity_accuracy':1,'reflection_accuracy':0},rows=rows)

def planner(receipt):
    # Pilot inputs only; no actual confirmation cohort has been generated/sealed.
    return dict(schema_version=1,experiment_id='BPD-IKEY-01-SYNTHETIC',
        independent_unit='fresh synthetic latent world and coordinate frames',alpha='0.05',
        scientific_min_effect='0.08',target_effect='0.25',measurement_resolution='1/128',
        sham_quantile='0.95',sham_confidence='0.95',planned_comparisons=3,
        confirm_units_planned=64,pilot_from_development_only=True,heldout_sealed=False,
        units_independent=True,pilot=[dict(unit_id=str(r['root']),
          paired_effect=f"{r['ikey']-r['random'][0]}/{CASES}",
          sham_effects=[f"{s-r['random'][0]}/{CASES}" for s in r['random'][1:]]) for r in receipt['rows']])

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='.')
    args=p.parse_args();out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    r=run();(out/'receipt.json').write_text(json.dumps(r,indent=2)+'\n')
    (out/'planner_input.json').write_text(json.dumps(planner(r),indent=2)+'\n')
    print({k:np.mean([r[k] for r in r['rows']])/CASES for k in ('ikey','paired','direct','via')})
    print('random',np.mean([r['random'][0] for r in r['rows']])/CASES)
