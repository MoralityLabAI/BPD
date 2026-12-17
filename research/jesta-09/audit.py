"""Post-pilot engineering audit: unobserved mixture writes and detector controls."""
import json
import numpy as np
import run as r

def unobserved_mixture():
    # No measurements or changing cue evidence: fixed component priors and
    # transitions; expected moments calculated analytically, not sampled.
    rng=np.random.default_rng(26166000); errs=[];changes=[];gauge=[];disagreements=[]
    for i in range(64):
        G=rng.normal(size=(7,7));G=G@G.T+.5*np.eye(7)
        Ms=rng.normal(0,.4,(4,4,7));w=rng.dirichlet(np.ones(4));M0=np.sum(w[:,None,None]*Ms,0)
        # Unequal feature moments simulate component-dependent beliefs.
        F=rng.normal(size=(4,7,7));F=F@r.tr(F)+.5*np.eye(7)
        Y=Ms@F
        component=(Y+6*Ms@G)@np.linalg.inv(F+6*G)
        errs.append(float(np.max(np.abs(component-Ms))))
        ff=np.sum(w[:,None,None]*F,0);yf=np.sum(w[:,None,None]*Y,0)
        pool=(yf+6*M0@G)@np.linalg.inv(ff+6*G)
        # Exact algebraic discrepancy identity.
        correction=np.sum(w[:,None,None]*(Ms-M0)@F,0)@np.linalg.inv(ff+6*G)
        disagreements.append(float(np.max(np.abs(pool-M0-correction))))
        changes.append(float(np.linalg.norm(pool-M0)))
        P=rng.normal(size=(7,7));P=np.linalg.qr(P)[0]@np.diag(np.geomspace(.5,2,7));Q=np.linalg.qr(rng.normal(size=(4,4)))[0]@np.diag([.25,.63,1.6,4]);Pi=np.linalg.inv(P)
        fp=P@ff@P.T;yp=Q@yf@P.T;gp=P@G@P.T;mp=Q@M0@Pi
        poolp=(yp+6*mp@gp)@np.linalg.inv(fp+6*gp)
        gauge.append(float(np.max(np.abs(poolp-Q@pool@Pi))))
    assert max(errs)<1e-12 and max(disagreements)<1e-12 and max(gauge)<1e-10
    # Scalar example: two deterministic components M=0 and M=2, equally
    # weighted, F=1 and F=4. Unweighted operator mean=1, regularization=1,
    # aggregate ridge solution=(4+1)/(2.5+1)=10/7 without observations.
    return dict(roots=64,component_invariance_max=max(errs),identity_error=max(disagreements),transport_error=max(gauge),pooled_change_min=min(changes),pooled_change_mean=float(np.mean(changes)),pooled_change_max=max(changes),nonzero_pool_changes=sum(x>1e-10 for x in changes),scalar_example={'anchor':1,'updated':'10/7','change':'3/7'})

def periodic_baseline():
    result={}
    for name,start,shift in [('nominal',26162000,False),('shift',26163000,True)]:
        data,_=r.dataset(np.arange(r.R).reshape(r.R,1)+start,shift)
        periodic=np.broadcast_to((np.arange(r.T)+1)%24==0,(r.R,r.T))
        rows=r.detection_stats(periodic,np.zeros_like(periodic),data);s=rows.sum(0)
        result[name]=dict(counts=s.tolist(),precision=float(s[2]/s[0]),recall=float(s[2]/s[1]))
    return result
if __name__=='__main__':
    print(json.dumps(dict(mixture=unobserved_mixture(),periodic_boundary=periodic_baseline(),checks=['component_no_information_fixed_point','mixture_disagreement_identity','mixture_gauge_transport']),sort_keys=True,separators=(',',':')))
