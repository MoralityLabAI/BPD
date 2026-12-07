"""LT-07O: cross-cycle tangent-frame compression on an admitted LT-07N archive.

Offline only. No model execution, behavior labels, fitted interventions, or
new independent units. Fit frames on two cycles and measure projection
energy on the third. A projection score assumes the observed test vector;
it is a compression diagnostic, not a forecast of an unseen response.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

RANKS=(1,2,4,8)
VIEWS=('coupled','H','L','logits')
METHODS=('pooled','phase_matched','phase_offset','heldout_oracle')

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

def tensor_sha(a): return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def eig(g):
    e,u=np.linalg.eigh((g+g.T)/2)
    order=np.argsort(e)[::-1]
    e=e[order].clip(0); u=u[:,order]
    keep=e>max(float(e[0])*1e-12,1e-24)
    return e[keep],u[:,keep]

def load(atlas,summary):
    f=json.loads((atlas/'frame.json').read_text())
    s=json.loads(summary.read_text())
    assert s['identity']==f['identity'] and s['engineering_pass']
    assert not s['missing_arms'] and not s['failed_delivery_arms']
    assert s['received_arms']==s['expected_arms']
    assert sha(atlas/'frame.npz')==f['arrays_sha256']
    with np.load(atlas/'frame.npz',allow_pickle=False) as z:
        basis=z['basis']
    identity=f['identity']; n=f['frame']['effective_weight_dimension']; roles=identity['roles']
    assert len(basis)==n and tensor_sha(basis)==identity['frame_tensor_sha256']
    assert roles==['L']*6+['H']+['L']*6+['H']+['L']*6+['H']
    result={k:[] for k in VIEWS}; local_ranks=[]; receipts=[]
    for t in range(len(roles)):
        local=[]; state=[]; logits=[]
        for k in range(n):
            name=f'c{k:02d}_v{t:02d}'; folder=atlas/name
            r=json.loads((folder/'receipt.json').read_text())
            assert r['identity']==identity and r['frame_sha256']==f['arrays_sha256']
            assert r['arm']==name and r['direction']==k and r['visit']==t
            assert r['direction_sha256']==tensor_sha(basis[k])
            assert r['report']==s['reports'][name] and r['report']['delivery_pass']
            p=folder/'responses.npz'; assert sha(p)==r['arrays_sha256']
            with np.load(p,allow_pickle=False) as z:
                l=z['local'].astype(np.float64); h=z['jvp'].astype(np.float64); y=z['logit_jvp'].astype(np.float64)
            assert all(np.isfinite(x).all() for x in (l,h,y))
            local.append(l.ravel());state.append(h);logits.append(y.ravel())
            receipts.append({'arm':name,'receipt_sha256':sha(folder/'receipt.json'),'response_sha256':r['arrays_sha256']})
        local=np.stack(local); state=np.stack(state); logits=np.stack(logits)
        ev,u=eig(local@local.T); assert len(ev)>0
        assert len(ev)==s['spectra'][f'v{t:02d}']['local_rank']
        # W local = orthonormal rows; changing physical coordinate basis by
        # an invertible map changes the resulting local frame by rotation.
        w=u.T/np.sqrt(ev)[:,None]
        np.testing.assert_allclose((w@local)@(w@local).T,np.eye(len(ev)),atol=1e-7,rtol=1e-7)
        local_ranks.append(len(ev))
        for k,z in [('coupled',state),('H',state[:,0]),('L',state[:,1]),('logits',logits)]:
            result[k].append(w@z.reshape(n,-1))
    return result,{'identity':identity,'local_ranks':local_ranks,'source_summary_sha256':sha(summary),'source_frame_sha256':f['arrays_sha256'],'receipts':receipts}

def rows_of(blocks,visits):
    return np.concatenate([blocks[t] for t in visits],axis=0)

def compressed_spectrum(g):
    e,_=eig(g)
    if not len(e): return {'numerical_rank':0,'participation_rank':0.,'energy_fraction_at_rank':{str(k):None for k in RANKS}}
    return {'numerical_rank':len(e),'participation_rank':float(e.sum()**2/(e@e)),
            'energy_fraction_at_rank':{str(k):float(e[:k].sum()/e.sum()) for k in RANKS}}

class Blocks:
    def __init__(self,blocks):
        self.blocks=blocks
        self.energy=np.array([float(np.sum(b*b)) for b in blocks])
        # A zero response (e.g. the L buffer at the final H update) is
        # structurally possible. Never turn it into a perfect projection.
        self.valid=self.energy>1e-20
        self.starts=np.cumsum([0]+[len(b) for b in blocks])
        self.x=np.concatenate(blocks)
        self.g=self.x@self.x.T
    def indices(self,visits):
        valid=[t for t in visits if self.valid[t]]
        return np.concatenate([np.arange(self.starts[t],self.starts[t+1]) for t in valid]) if valid else np.array([],dtype=int)
    def fit(self,visits):
        idx=self.indices(visits)
        if not len(idx): return idx,np.array([]),np.empty((0,0)),np.array([])
        # Equal total energy per training visit. Avoid selecting a basis
        # just because one late visit has a much larger write-normalized response.
        weights=np.concatenate([np.full(len(self.blocks[t]),1/np.sqrt(self.energy[t])) for t in visits if self.valid[t]])
        g=self.g[np.ix_(idx,idx)]*weights[:,None]*weights[None,:]
        ev,u=eig(g)
        return idx,ev,u,weights
    def score(self,fit,t):
        idx,ev,u,w=fit
        if not self.valid[t] or not len(ev): return {str(k):None for k in RANKS}
        test=self.indices([t])
        c=self.g[np.ix_(test,idx)]*w[None,:]
        coeff=c@u/np.sqrt(ev)[None,:]
        out={}
        for k in RANKS:
            used=min(k,len(ev))
            captured=float(np.sum(coeff[:,:used]**2)/self.energy[t])
            assert -1e-8<=captured<=1+1e-6,captured
            out[str(k)]={'captured_energy':min(1.,max(0.,captured)),'basis_rank':used}
        return out
    def span(self,t):
        idx=self.indices([t])
        if not len(idx): return idx,np.empty((0,0))
        ev,u=eig(self.g[np.ix_(idx,idx)])
        return idx,u/np.sqrt(ev)[None,:]
    def angles(self,i,j):
        a,u=self.span(i); b,v=self.span(j)
        if not len(a) or not len(b): return None
        sv=np.linalg.svd(u.T@self.g[np.ix_(a,b)]@v,compute_uv=False).clip(0,1)
        return {'cosines':sv.tolist(),'mean_squared_cosine':float(np.mean(sv**2)),
                'rank_i':u.shape[1],'rank_j':v.shape[1]}

def aggregate(rows):
    result={}
    for method in METHODS:
        result[method]={}
        for k in RANKS:
            vals=[(r['scores'][method][str(k)],r['energy']) for r in rows]
            vals=[(v,e) for v,e in vals if v is not None]
            result[method][str(k)]={'n_visits':len(vals),
                'mean_visit_energy_fraction':float(np.mean([v['captured_energy'] for v,e in vals])) if vals else None,
                'energy_weighted_fraction':float(sum(v['captured_energy']*e for v,e in vals)/sum(e for v,e in vals)) if vals else None,
                'minimum_visit_energy_fraction':min((v['captured_energy'] for v,e in vals),default=None),
                'effective_basis_ranks':sorted({v['basis_rank'] for v,e in vals})}
    return result

def analyze(blocks):
    assert len(blocks)==21
    b=Blocks(blocks); rows=[]; folds=[]
    for cycle in range(3):
        test=list(range(cycle*7,(cycle+1)*7))
        train=[t for t in range(21) if t not in test]
        assert set(train).isdisjoint(test)
        pooled=b.fit(train)
        oracle=b.fit(test) # retrospective upper-reference, never a transfer score
        fold=[]
        for t in test:
            phase=t%7
            matched=[s for s in train if s%7==phase]
            offset=[s for s in train if s%7==(phase+1)%7]
            row={'visit':t,'cycle':cycle,'phase':phase,'energy':float(b.energy[t]),
                 'resolved':bool(b.valid[t]),'scores':{
                    'pooled':b.score(pooled,t),'phase_matched':b.score(b.fit(matched),t),
                    'phase_offset':b.score(b.fit(offset),t),'heldout_oracle':b.score(oracle,t)}}
            rows.append(row);fold.append(row)
        folds.append({'heldout_cycle':cycle,'training_visits':train,'evaluation_visits':test,
                      'aggregate':aggregate(fold)})
    pairs=[]
    for i in range(21):
        for j in range(i+1,21):
            if i//7==j//7: continue
            z=b.angles(i,j)
            if z is not None: pairs.append({'i':i,'j':j,'same_phase':i%7==j%7,**z})
    group={}
    for k in (True,False):
        vals=[r['mean_squared_cosine'] for r in pairs if r['same_phase']==k]
        group['same_phase' if k else 'different_phase']={'pairs':len(vals),'mean_squared_cosine':float(np.mean(vals)) if vals else None}
    idx,ev,u,w=b.fit(list(range(21)))
    g=b.g[np.ix_(idx,idx)]*w[:,None]*w[None,:]
    return {'aggregate':aggregate(rows),'folds':folds,'rows':rows,
      'all_visit_equal_energy_spectrum_descriptive':compressed_spectrum(g),
      'cross_cycle_span_alignment':group,'angle_pairs':pairs}

def selftest():
    blocks=[np.array([[1.,0.,0.,0.],[0.,2.,0.,0.]]) for _ in range(21)]
    z=analyze(blocks)
    for method in METHODS:
        assert abs(z['aggregate'][method]['2']['mean_visit_energy_fraction']-1)<1e-12
    b=Blocks([np.array([[1.,0.]]),np.array([[0.,1.]]),np.zeros((1,2))])
    assert b.score(b.fit([0]),1)['1']['captured_energy']==0
    assert b.score(b.fit([0]),2)['1'] is None
    # Orthogonal reparameterization of a visit leaves energy scores and spans invariant.
    a=np.array([[.6,.8],[-.8,.6]])
    z2=analyze([a@p if i%2 else p for i,p in enumerate(blocks)])
    np.testing.assert_allclose(z['aggregate']['pooled']['1']['mean_visit_energy_fraction'],z2['aggregate']['pooled']['1']['mean_visit_energy_fraction'],atol=1e-12)
    assert z['cross_cycle_span_alignment']['same_phase']['mean_squared_cosine']>1-1e-12
    return True

def main():
    p=argparse.ArgumentParser();p.add_argument('--atlas',type=Path,required=True)
    p.add_argument('--summary',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    assert selftest()
    blocks,provenance=load(a.atlas,a.summary)
    result={'schema':'lt07o/cross-cycle-frame/v1','scope':'offline response compression on one existing root; no behavior prediction or independent validation',
        'provenance':provenance,'rank_grid':RANKS,'training_metric':'equal total energy per resolved local-whitened visit',
        'primary_diagnostic':'rank-4 pooled mean heldout-visit captured energy in coupled state',
        'views':{name:analyze(z) for name,z in blocks.items()},
        'source_sha256':sha(Path(__file__)),'new_independent_roots':0}
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'scope':result['scope'],'views':{
        k:{'rank4':{m:v['aggregate'][m]['4'] for m in METHODS},
           'pooled_rank_curve':{str(r):v['aggregate']['pooled'][str(r)]['mean_visit_energy_fraction'] for r in RANKS},
           'pooled_rank4_by_cycle':[x['aggregate']['pooled']['4']['mean_visit_energy_fraction'] for x in v['folds']],
           'all_visit_spectrum':v['all_visit_equal_energy_spectrum_descriptive'],
           'alignment':v['cross_cycle_span_alignment']} for k,v in result['views'].items()}},allow_nan=False))
if __name__=='__main__': main()
