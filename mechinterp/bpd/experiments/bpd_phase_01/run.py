import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'): os.environ[k]='1'
import numpy as np, scipy, sklearn, json, time, hashlib, platform, warnings, argparse
from pathlib import Path
from numpy.polynomial.legendre import leggauss,legvander
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel,RBF,WhiteKernel
from sklearn.neural_network import MLPRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.compose import TransformedTargetRegressor
HERE=Path(__file__).resolve().parent; C=json.loads((HERE/'protocol.json').read_text())
def grid(t):
    z,w=leggauss(C['quadrature']); T,M=np.meshgrid(np.mean(t)+np.diff(t)[0]*z/2,1.5*z,indexing='ij'); return np.c_[T.ravel(),M.ravel()],np.outer(w/2,w/2).ravel()
def poly(x,p):
    d=C['degree']; a=legvander((2*x[:,0]-sum(p))/(p[1]-p[0]),d); b=legvander(x[:,1]/1.5,d)
    return np.column_stack([a[:,i]*b[:,j] for i in range(d+1) for j in range(d+1-i)])
def rff(seed):
    rng=np.random.default_rng(seed+17000); d=C['rff']; W=rng.normal(size=(2,d))/np.array([.45,.7])[:,None]; b=rng.uniform(0,2*np.pi,d)
    return lambda x:np.c_[np.ones(len(x)),np.sqrt(2/d)*np.cos(x@W+b)]
def mse(e,w):return float(w@(e*e))
def bound(X,Y,wp,wq):
    _,s,Vt=np.linalg.svd(np.sqrt(wp)[:,None]*X,full_matrices=False); cond=float(s[0]/max(s[-1],np.finfo(float).tiny))
    if len(s)<X.shape[1] or cond>C['max_condition']:return {'status':'ABSTAIN_ILL_CONDITIONED','condition':cond}
    T=Vt.T/s; _,v,Wt=np.linalg.svd(np.sqrt(wq)[:,None]*(Y@T),full_matrices=False); gamma=float(v[0]**2); u=T@Wt[0]; ratio=mse(Y@u,wq)/mse(X@u,wp)
    return {'status':'NUMERICAL_BOUND','condition':cond,'gamma':gamma,'witness_ratio':ratio,'witness_relative_error':abs(ratio/gamma-1)}
def phase(predict,tc,a,b):
    t=np.linspace(-.85,.95,361); m=np.linspace(-1.5,1.5,301); z=np.zeros_like(t); h=.01
    curv=(predict(np.c_[t,z+h])+predict(np.c_[t,z-h])-2*predict(np.c_[t,z]))/h**2; crossings=np.where((curv[:-1]<0)&(curv[1:]>=0))[0]; critical=None
    if len(crossings)==1:
        i=crossings[0]; critical=float(t[i]-curv[i]*(t[i+1]-t[i])/(curv[i+1]-curv[i]))
    T,M=np.meshgrid(t,m,indexing='ij'); mag=np.abs(m[predict(np.c_[T.ravel(),M.ravel()]).reshape(T.shape).argmin(axis=1)]); truth=np.sqrt(np.maximum(a*(tc-t)/(2*b),0)); q=(t>=C['Q'][0])&(t<=C['Q'][1]); p=(t>=C['P'][0])&(t<=C['P'][1])
    return {'critical':critical,'critical_error':None if critical is None else abs(critical-tc),'crossings':int(len(crossings)),'order_rmse':float(np.sqrt(np.mean((mag[q]-truth[q])**2))),'source_false_order':float(np.mean(mag[p]>.1))}
def physical(seed):
    rng=np.random.default_rng(seed); tc=rng.uniform(-.045,.045); a=rng.uniform(.8,1.2); b=rng.uniform(.4,.65); c=rng.normal(0,.05,3)
    def f(x):
        t,m=x.T; return a*(t-tc)*m*m+b*m**4+c[0]+c[1]*t+c[2]*t*t
    n=C['n']; train=np.c_[rng.uniform(*C['P'],n),rng.uniform(*C['m'],n)]; y=f(train)+rng.normal(0,C['noise'],n); xp,wp=grid(C['P']); xq,wq=grid(C['Q']); fp,fq=f(xp),f(xq); rows=[]
    def score(name,pred,cert=None):
        p=mse(pred(xp)-fp,wp); q=mse(pred(xq)-fq,wq); r={'name':name,'mse_p':p,'mse_q':q,'transfer':q/p,'residual_exact_class':name=='polynomial','certificate':cert,**phase(pred,tc,a,b)}
        if cert and 'gamma' in cert:r['below_gamma']=q/p<=cert['gamma']*(1+C['tolerance'])
        rows.append(r)
    for name,phi in [('polynomial',lambda x:poly(x,C['P'])),('rff',rff(seed))]:
        X,Y=phi(xp),phi(xq); w=np.linalg.lstsq(phi(train),y,rcond=1e-12)[0]; cert=bound(X,Y,wp,wq); u=rng.normal(size=X.shape[1]); cert['random_ratio']=mse(Y@u,wq)/mse(X@u,wp)
        if 'gamma'in cert:cert['random_pass']=cert['random_ratio']<=cert['gamma']*(1+C['tolerance'])
        score(name,lambda x:phi(x)@w,cert)
    gp=GaussianProcessRegressor(kernel=ConstantKernel(1)*RBF([.45,.7])+WhiteKernel(C['noise']**2),optimizer=None,normalize_y=True,random_state=seed).fit(train,y); score('gp',gp.predict)
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter('always',ConvergenceWarning)
        net=TransformedTargetRegressor(regressor=make_pipeline(StandardScaler(),MLPRegressor(hidden_layer_sizes=(48,48),activation='tanh',solver='lbfgs',max_iter=350,max_fun=12000,random_state=seed,alpha=1e-4)),transformer=StandardScaler()).fit(train,y)
    score('mlp',net.predict); rows[-1]['convergence_warning']=any(issubclass(w.category,ConvergenceWarning) for w in ws)
    return {'seed':seed,'tc':tc,'models':rows}
def distance():
    xq,wq=grid(C['Q']); out=[]; rf=rff(101)
    for gap in C['gaps']:
        p=[gap,gap+C['source_width']]; xp,wp=grid(p)
        for name,phi in [('polynomial',lambda x:poly(x,p)),('rff',rf)]:out.append({'gap':gap,'name':name,**bound(phi(xp),phi(xq),wp,wq)})
    return out
def reasoning(seed):
    rng=np.random.default_rng(seed+90000)
    def make(n,budgets):
        rows=[]
        for _ in range(n):
            L=int(rng.integers(12,49)); nodes=rng.permutation(L+1); nxt=dict(zip(nodes[:-1],nodes[1:])); gate=int(np.floor(C['stall_fraction']*L))
            for frac in budgets:
                d=int(np.rint(frac*L)); values=[]
                for blocked in (False,True):
                    node=nodes[0]; steps=0
                    for _ in range(d):
                        if node==nodes[-1] or (blocked and steps>=gate):break
                        node=nxt[node]; steps+=1
                    values.extend([steps/L,int(node==nodes[-1])])
                rows.append([d/L,*values])
        return np.array(rows)
    tr=make(C['reason_train_roots'],C['shallow']); te=make(C['reason_test_roots'],C['deep']); assert np.array_equal(tr[:,1:3],tr[:,3:5]); assert tr[:,2].max()==0
    X=np.c_[np.ones(len(tr)),tr[:,0]]; w=np.linalg.lstsq(X,tr[:,1],rcond=None)[0]; z=np.c_[np.ones(len(te)),te[:,0]]@w; pred=z>=1-1e-10
    return {'seed':seed,'train_rows':len(tr),'test_pairs':len(te),'shallow_identical':True,'open_accuracy':float(np.mean(pred==te[:,2])),'direct_open_accuracy':float(np.mean(te[:,2]==0)),'blocked_accuracy':float(np.mean(pred==te[:,4])),'blocked_false_positive':float(np.mean(pred)),'paired_bayes_error':float(.5*np.mean(te[:,2]!=te[:,4])),'open_progress_rmse':float(np.sqrt(np.mean((np.clip(z,0,1)-te[:,1])**2))),'blocked_progress_rmse':float(np.sqrt(np.mean((np.clip(z,0,1)-te[:,3])**2))),'weights':w.tolist()}
def median(v):
    v=[x for x in v if x is not None];return float(np.median(v)) if v else None
def summary(phys,dist,reason):
    models={}
    for name in ['polynomial','rff','gp','mlp']:
        a=[r for x in phys for r in x['models'] if r['name']==name]; c=[r for r in a if r['certificate'] and 'gamma'in r['certificate']]
        models[name]={'roots':len(a),'critical_found':sum(r['critical'] is not None for r in a),'critical_within_0_05':sum(r['critical_error'] is not None and r['critical_error']<=.05 for r in a),**{k:median([r[k] for r in a]) for k in ['critical_error','mse_p','mse_q','transfer','order_rmse','source_false_order']},'bound_available':len(c),'below_gamma':sum(r['below_gamma'] for r in c),'witness_pass':sum(r['certificate']['witness_relative_error']<=C['tolerance'] for r in c),'random_pass':sum(r['certificate']['random_pass'] for r in c),'warnings':sum(r.get('convergence_warning',False) for r in a)}
    slopes={}
    for name in ['polynomial','rff']:
        a=[r for r in dist if r['name']==name and 'gamma'in r]; x=np.log([1+r['gap']/.8 for r in a]); y=np.log([r['gamma'] for r in a]); slopes[name]={'valid':len(a),'slope_log_1_plus_gap_over_width':float(np.polyfit(x,y,1)[0]),'first_gamma':a[0]['gamma'],'last_gamma':a[-1]['gamma']}
    rr={k:median([r[k] for r in reason]) for k in ['open_accuracy','direct_open_accuracy','blocked_accuracy','blocked_false_positive','paired_bayes_error','open_progress_rmse','blocked_progress_rmse']}; checks={'polynomial_bound_all':models['polynomial']['below_gamma']==len(phys),'all_available_witnesses':all(v['witness_pass']==v['bound_available'] for v in models.values()),'all_random_pass':all(v['random_pass']==v['bound_available'] for v in models.values()),'open_control':rr['open_accuracy']>=.95,'blocked_control':rr['blocked_false_positive']>=.5}
    return {'models':models,'distance':slopes,'reasoning':rr,'checks':checks,'verdict':'SYNTHETIC_PILOT_ONLY'}
def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--out',type=Path,default=HERE/'receipts.json'); args=parser.parse_args(); start=time.perf_counter(); phys=[physical(s) for s in C['seeds']]; dist=distance(); reason=[reasoning(s) for s in C['seeds']]; s=summary(phys,dist,reason)
    result={'protocol_sha256':hashlib.sha256((HERE/'protocol.json').read_bytes()).hexdigest(),'runtime':{'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,'sklearn':sklearn.__version__,'seconds':time.perf_counter()-start},'summary':s,'physical':phys,'distance':dist,'reasoning':reason}; args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps(s,indent=2));return 0 if all(s['checks'].values()) else 1
if __name__=='__main__':raise SystemExit(main())
