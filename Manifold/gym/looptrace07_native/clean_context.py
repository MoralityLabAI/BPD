"""LT-07Q: clean-context conditional response forecasting.

Retrospective, checkpoint-free analysis of the committed LT-07J/K
benign Sudoku engineering archives. No answer labels enter features,
no new edits or fitting of model weights, no confirmation.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

from .response_forecast import ROOT, ARMS, native_load, sha, score, aggregate

RIDGE=.1
DIGITS='123456789'
POS=np.arange(81)
ROW=POS//9
COL=POS%9
BOX=3*(ROW//3)+COL//3
GROUPS=(ROW,COL,BOX)
POSITION=np.concatenate([np.eye(9)[g] for g in GROUPS],axis=1)
PEERS=np.stack([np.stack([(g==g[i])&(POS!=i) for i in POS]) for g in GROUPS])

def encode(clean,question):
    clean=np.asarray(clean,dtype=np.float64)
    assert clean.shape==(81,9) and np.isfinite(clean).all()
    assert len(question)==81 and all(c in '.'+DIGITS for c in question)
    # Deterministic tie policy: stable ordering, lower digit index first.
    order=np.argsort(-clean,axis=1,kind='stable')
    ranked=np.take_along_axis(clean,order,axis=1)
    gaps=np.log1p(np.maximum(0.,ranked[:,:1]-ranked[:,1:]))
    raw_gaps=np.log1p(np.maximum(0.,ranked[:,:1]-clean))
    clue=np.array([c!='.' for c in question],dtype=np.float64)[:,None]
    clue_digit=np.array([[float(c==d) for d in DIGITS] for c in question])
    top=np.eye(9)[order[:,0]]
    # No labels, edits or true answers: only the puzzle and clean logits.
    invariant=np.concatenate([clue,gaps],axis=1)
    peer_inv=[];peer_digit=[]
    for p in PEERS:
        peer_inv.append(p@invariant/8)
        peer_digit.append(p@top/8)
    rank=np.concatenate([invariant,*peer_inv],axis=1)
    digit=np.concatenate([rank,raw_gaps,top,clue_digit,*peer_digit],axis=1)
    assert np.isfinite(digit).all()
    return {'order':order,'blank':clue[:,0]==0,'rank':rank,'digit':digit,
            'position':POSITION,'context':np.concatenate([digit,POSITION],axis=1)}

def rank_encode(y,f):
    assert y.shape==(81,9)
    return np.take_along_axis(y,f['order'],axis=1)

def rank_decode(z,f):
    assert z.shape==(81,9)
    y=np.empty_like(z)
    np.put_along_axis(y,f['order'],z,axis=1)
    return y

def ridge(x,y,z):
    # Training-only standardization, equal rows per training board.
    # Fixed regularization; no held-out target rescaling or tuning.
    assert len(x)==len(y)>0
    mean=x.mean(0); sd=x.std(0)
    sd=np.where(sd>1e-10,sd,1.)
    x=(x-mean)/sd; z=(z-mean)/sd
    ym=y.mean(0)
    gram=x.T@x
    w=np.linalg.solve(gram+RIDGE*len(x)*np.eye(x.shape[1]),x.T@(y-ym))
    return z@w+ym

def load():
    data,prov=native_load()
    features={}; roots={}
    for r in data:
        seed=r['seed']
        if seed in features: continue
        d=ROOT/f"lt07{r['cohort'].lower()}_development"/str(seed)
        rp=d/'receipt.json'
        assert sha(rp)==prov['root_receipts'][str(seed)]['receipt_sha256']
        rec=json.loads(rp.read_text())
        path=d/'responses.npz'
        assert sha(path)==prov['root_receipts'][str(seed)]['response_sha256']
        assert rec['root_sha256']==r['root']
        question=rec['question']
        with np.load(path,allow_pickle=False) as z: clean=z['clean_digit_logits'].astype(np.float64)
        features[seed]=encode(clean,question)
        roots[str(seed)]={'root_sha256':r['root'],'blank_count':int(features[seed]['blank'].sum()),
                         'clean_logits_sha256':hashlib.sha256(clean.tobytes()).hexdigest()}
    assert len(features)==16
    return data,features,{**prov,'clean_inputs':roots}

def predict(train,test,features,view):
    state=view=='state'
    if state:
        # Prefix tokens have no corresponding cell logit. Predict them by
        # the training-only mean for the same arm, identical across
        # conditional models. Score prefix, board and blanks separately.
        y=[r[view][16:] for r in train]
        prefix=np.mean([r[view][:16] for r in train],axis=0)
    else:
        y=[r[view] for r in train]
    ft=[features[r['seed']] for r in train]; f=features[test['seed']]
    ys=np.concatenate(y)
    mean=ys.mean(0)
    template=np.mean(y,axis=0)
    result={'zero':np.zeros_like(template),'same_arm_position_mean':template,
            'same_arm_role_mean':np.broadcast_to(mean,template.shape).copy()}
    for key in ('position','rank','digit','context'):
        x=np.concatenate([z[key] for z in ft],axis=0)
        result['ridge_'+key]=ridge(x,ys,f[key])
    if not state:
        rank_y=np.concatenate([rank_encode(a,b) for a,b in zip(y,ft)],axis=0)
        result['rank_aligned_mean']=rank_decode(np.broadcast_to(rank_y.mean(0),template.shape).copy(),f)
        for key in ('rank','digit','context'):
            x=np.concatenate([z[key] for z in ft],axis=0)
            result['rank_aligned_ridge_'+key]=rank_decode(ridge(x,rank_y,f[key]),f)
        # Preserve the centered-logit subspace exactly up to roundoff.
        result={k:v-v.mean(axis=1,keepdims=True) for k,v in result.items()}
    else:
        result={k:np.concatenate([np.zeros_like(prefix) if k=='zero' else prefix,v],axis=0) for k,v in result.items()}
        result['same_arm_role_mean'][:16]=prefix.mean(axis=0)
    return result

def evaluate(data,features):
    rows=[]
    for view in ('state','logits'):
        for cohort in ('J','K'):
            for arm in ARMS:
                train=[r for r in data if r['cohort']!=cohort and r['arm']==arm]
                test=[r for r in data if r['cohort']==cohort and r['arm']==arm]
                assert len(train)==len(test)==8
                assert not {r['root'] for r in train}&{r['root'] for r in test}
                for r in test:
                    # The predictor receives the seed only; held-out edited
                    # activations, logits, answer and behavior remain outside.
                    predictions=predict(train,{'seed':r['seed']},features,view)
                    truth=r[view]
                    mask=features[r['seed']]['blank']
                    for method,pred in predictions.items():
                        if view=='state':
                            subsets={'all':(pred,truth),'prefix':(pred[:16],truth[:16]),
                                'board':(pred[16:],truth[16:]),'blanks':(pred[16:][mask],truth[16:][mask])}
                        else:
                            subsets={'all':(pred,truth),'blanks':(pred[mask],truth[mask])}
                        for part,(p,y) in subsets.items():
                            rows.append({'view':view,'part':part,'arm':arm,'cohort':cohort,
                                'seed':r['seed'],'method':method,**score(p,y)})
    result={}
    for view in ('state','logits'):
        result[view]={}
        for part in ('all','prefix','board','blanks') if view=='state' else ('all','blanks'):
            z=[r for r in rows if r['view']==view and r['part']==part]
            result[view][part]={'aggregate':aggregate(z),
              'by_cohort':{c:aggregate([r for r in z if r['cohort']==c]) for c in ('J','K')},
              'by_arm':{a:aggregate([r for r in z if r['arm']==a]) for a in ARMS}}
    return result,rows

def selftest():
    g=np.random.default_rng(7707)
    clean=g.normal(size=(81,9)); y=g.normal(size=(81,9))
    q='.'*81; f=encode(clean,q)
    np.testing.assert_array_equal(rank_decode(rank_encode(y,f),f),y)
    perm=g.permutation(9); fp=encode(clean[:,perm],q)
    np.testing.assert_allclose(f['rank'],fp['rank'])
    np.testing.assert_allclose(rank_encode(y,f),rank_encode(y[:,perm],fp))
    # Constant targets must be exactly retained by ridge with intercept.
    x=g.normal(size=(81,3)); yy=np.full((81,2),3.)
    np.testing.assert_allclose(ridge(x,yy,x[:5]),3.)
    # Holdout features can change a prediction, never its fitted coefficient.
    z=ridge(x,x[:,:2],x[:3]); z2=ridge(x,x[:,:2],np.concatenate([x[:3],x[4:7]]))
    np.testing.assert_allclose(z,z2[:3],atol=1e-12)
    return True

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    assert selftest()
    data,features,prov=load(); result,rows=evaluate(data,features)
    d={'schema':'lt07q/clean-context-response/v1','scope':'retrospective prediction on exposed native responses, no model execution',
       'provenance':prov,'source_sha256':sha(Path(__file__)),'ridge':RIDGE,
       'primary_diagnostic':'cross-roster state board response, ridge_context versus same-arm position mean and zero',
       'results':result,'rows':rows,'new_independent_roots':0,
       'limitations':['one shared checkpoint and fixed edit family','two previously scored rosters',
       'cell observations are clustered by board','clean logits and puzzle clues available at prediction',
       'no true answer features or test-response normalization','rank ties use stable digit order; not strictly permutation equivariant at ties',
       'no trained BPD factors, causal or behavioral claim']}
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
    def compact(z):
        return {m:{'skill':v['energy_weighted_skill_vs_zero'],'mean_case_skill':v['mean_case_skill_vs_zero'],
                   'cosine':v['mean_cosine_nonzero_pairs'],'n':v['n']} for m,v in z.items()}
    for view in result:
        for part,r in result[view].items():
            print('LT07Q',view,part,json.dumps({'all':compact(r['aggregate']),
                'fit':compact(r['by_arm']['fit']),
                'cohorts':{k:compact(v) for k,v in r['by_cohort'].items()}},allow_nan=False))

if __name__=='__main__': main()
