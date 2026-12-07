"""HCM-BPD-01 N2 synthetic estimator tournament. CPU, no pretrained evidence."""
import json, time, resource
import numpy as np

FAMILIES = ('linear', 'even', 'saturating', 'variance', 'mediated', 'null')
DOSE = .4
N_FIT, N_EVAL, N_GOLD = 768, 1024, 4096


def mechanism(family, strength, x):
    mu = np.zeros_like(x)
    sigma = np.full_like(x, .45)
    if family == 'linear': mu = strength*x
    if family == 'even': mu = strength*x*x
    if family == 'saturating': mu = strength*np.tanh(x)
    if family == 'variance': sigma *= np.exp(strength*np.tanh(x))
    return mu, sigma


def sample(family, strength, clock, dose, n, seed):
    rng = np.random.default_rng(seed)
    pre = rng.normal(size=(n,3))
    x,y,m = pre.T.copy()
    paths = [np.stack((x,y),axis=1)]
    for t in range(4):
        z = x + (dose if t == 0 else 0.)
        mu,sigma = mechanism(family,strength,z)
        e = rng.normal(size=(n,3))
        yn = .45*y + mu + sigma*e[:,1] + clock*(t+1)
        if family == 'mediated': yn += .75*m
        mn = .35*m + .4*e[:,2]
        if family == 'mediated': mn += strength*z
        xn = .55*x + .4*e[:,0] + clock*(t+1)
        if t == 0: target = yn.copy()
        x,y,m = xn,yn,mn
        paths.append(np.stack((x,y),axis=1))
    return pre,target,np.stack(paths,axis=1).reshape(n,-1)


def features(pre):
    x,y,m = pre.T
    return np.stack((np.ones_like(x),x,x*x,x*x*x,np.tanh(x),y,m),axis=1)


def fit_cond(pre,target):
    f=features(pre)
    def ridge(z): return np.linalg.solve(f.T@f+.01*np.eye(f.shape[1]),f.T@z)
    b=ridge(target)
    sq=(target-f@b)**2
    v=ridge(np.log(sq+1e-6))
    scale=np.mean(sq/np.exp(np.clip(f@v,-8,5)))
    return b,v,scale


def predict(model,pre):
    b,v,scale=model; f=features(pre)
    return f@b,np.maximum(1e-6,scale*np.exp(np.clip(f@v,-8,5)))


def normal_kl(m1,v1,m0,v0):
    return .5*(np.log(v0/v1)+(v1+(m1-m0)**2)/v0-1)


def normal_logpdf(y,m,v):
    return -.5*(np.log(2*np.pi*v)+(y-m)**2/v)


def fit_path(x):
    return x.mean(0),np.linalg.cholesky(np.cov(x,rowvar=False)+1e-5*np.eye(x.shape[1]))


def path_logpdf(x,law):
    m,l=law; z=np.linalg.solve(l,(x-m).T)
    return -.5*((z*z).sum(0)+2*np.log(np.diag(l)).sum()+len(m)*np.log(2*np.pi))


def reverse(x): return x.reshape(len(x),-1,2)[:,::-1,:].reshape(x.shape)


def ratio(x,p,q): return float(np.mean(path_logpdf(x,p)-path_logpdf(x,q)))


def case(k,family,strength,clock):
    seed=20261207+100*k
    fit=[sample(family,strength,clock,u,N_FIT,seed+i) for i,u in enumerate((0.,DOSE,-DOSE))]
    ev=[sample(family,strength,clock,u,N_EVAL,seed+10+i) for i,u in enumerate((0.,DOSE,-DOSE))]
    laws=[fit_path(z[2]) for z in fit]
    arrows=[ratio(z[2],law,fit_path(reverse(t[2]))) for z,law,t in zip(ev,laws,fit)]
    cond=[fit_cond(z[0],z[1]) for z in fit]
    pre=ev[0][0]; base=predict(cond[0],pre)
    conditional=np.mean([np.mean(normal_kl(*predict(c,pre),*base)) for c in cond[1:]])/DOSE**2
    heldout=np.mean([np.mean(normal_logpdf(z[1],*predict(c,z[0]))-normal_logpdf(z[1],*predict(cond[0],z[0]))) for z,c in zip(ev[1:],cond[1:])])/DOSE**2
    e=np.zeros_like(pre);e[:,0]=.001
    mean_fd=(predict(cond[0],pre+e)[0]-predict(cond[0],pre-e)[0])/.002
    jvp=np.mean(mean_fd**2/(2*base[1]))
    paired=[sample(family,strength,clock,u,N_EVAL,seed+30)[1] for u in (0.,DOSE,-DOSE)]
    paired_pre=sample(family,strength,clock,0.,N_EVAL,seed+30)[0]
    disp=np.mean(((paired[1]-paired[0])**2+(paired[2]-paired[0])**2)/(4*predict(cond[0],paired_pre)[1]))/DOSE**2
    gold_x=np.random.default_rng(seed+50).normal(size=N_GOLD)
    mu0,s0=mechanism(family,strength,gold_x)
    gold=np.mean([np.mean(normal_kl(mu,s*s,mu0,s0*s0)) for mu,s in (mechanism(family,strength,gold_x+DOSE),mechanism(family,strength,gold_x-DOSE))])/DOSE**2
    return dict(case=k,family=family,strength=strength,clock=clock,gold=float(gold),
                mean_jvp=float(jvp),paired_displacement=float(disp),
                joint_path_kl=np.mean([ratio(z[2],l,laws[0]) for z,l in zip(ev[1:],laws[1:])])/DOSE**2,
                arrow_first=abs(arrows[1]-arrows[2])/(2*DOSE),
                arrow_second=abs(arrows[1]+arrows[2]-2*arrows[0])/DOSE**2,
                conditional_kl=float(conditional),conditional_heldout=float(heldout),arrow_baseline=arrows[0])


METRICS=('mean_jvp','paired_displacement','joint_path_kl','arrow_first','arrow_second','conditional_kl','conditional_heldout')


def rank(x):
    _,inv,count=np.unique(x,return_inverse=True,return_counts=True)
    return (np.cumsum(count)-(count+1)/2)[inv]


def evaluate(rows):
    g=np.array([r['gold'] for r in rows]); positive=g>1e-10
    results={}
    for name in METRICS:
        s=np.array([r[name] for r in rows]); delta=s[positive,None]-s[None,~positive]
        results[name]={'auroc':float(np.mean((delta>0)+.5*(delta==0))),
                       'spearman':float(np.corrcoef(rank(s),rank(g))[0,1]),
                       'precision_at_64':float(positive[np.argsort(-s,kind='stable')[:64]].mean()),
                       'median_by_family':{f:float(np.median([r[name] for r in rows if r['family']==f])) for f in FAMILIES}}
    return results


def main():
    t=time.monotonic();rows=[]
    for i,f in enumerate(FAMILIES):
        for j in range(16): rows.append(case(16*i+j,f,.2+.7*j/15,.25 if j%2 else 0.))
    summary=evaluate(rows)
    checks={'96_cases':len(rows)==96,'64_direct':sum(r['gold']>1e-10 for r in rows)==64,
            'mediated_and_null_gold_zero':all(abs(r['gold'])<1e-10 for r in rows if r['family'] in ('mediated','null')),
            'finite_scores':all(np.isfinite(r[m]) for r in rows for m in METRICS),
            'variance_only_gold_positive':all(r['gold']>0 for r in rows if r['family']=='variance')}
    out={'scope':'synthetic estimator comparison; no native checkpoint, BPD, repair or confirmation evidence',
         'config':{'dose':DOSE,'fit_per_arm':N_FIT,'eval_per_arm':N_EVAL,'gold_roots':N_GOLD,'cases_per_family':16,'seed_rule':'20261207+100*case; fit 0..2, eval 10..12, paired 30, gold 50'},
         'checks':checks,'summary':summary,'rows':rows,'seconds':time.monotonic()-t,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    print(json.dumps(out,indent=2,allow_nan=False));raise SystemExit(0 if all(checks.values()) else 1)


if __name__=='__main__': main()
