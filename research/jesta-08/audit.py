"""Independent Gaussian joint-conditioning and no-information regression checks."""
import json
import numpy as np
from run import update,moments,solveop,mv,outer,tr

def main():
    rng=np.random.default_rng(26157000);maxerr=dict(mean=0.,cov=0.,cross=0.,loglik=0.,no_information_moment=0.,no_information_ridge=0.);mean_only=[]
    for i in range(64):
        d=4;a=3;M=rng.normal(0,.3,(d,d+a));mu=rng.normal(size=d);u=rng.normal(size=a);F=rng.normal(size=(d,d));P=F@F.T+.1*np.eye(d);F=rng.normal(size=(d,d));Q=F@F.T+.1*np.eye(d);C=rng.normal(size=(2,d));N=np.diag(rng.uniform(.1,1,2));obs=rng.normal(size=2)
        result=update(mu[None,None],P[None,None],M[None,None],Q[None,None],C[None,None],N[None,None],u[None,None],obs[None,None],True);m,P1,ll,sm,Ps,cross=[x[0,0] for x in result]
        pred=M@np.r_[mu,u];V=M[:,:d]@P@M[:,:d].T+Q;Cxy=P@M[:,:d].T
        joint=np.block([[P,Cxy],[Cxy.T,V]]);jc=joint[:,d:]@C.T;S=C@V@C.T+N;inn=obs-C@pred;condmean=np.r_[mu,pred]+jc@np.linalg.solve(S,inn);condcov=joint-jc@np.linalg.solve(S,jc.T)
        def err(name,a,b):maxerr[name]=max(maxerr[name],float(np.max(np.abs(a-b))))
        err('mean',np.r_[sm,m],condmean);err('cov',np.block([[Ps,cross.T],[cross,P1]]),condcov);err('cross',cross,condcov[d:,:d]);err('loglik',ll,-.5*(np.linalg.slogdet(S)[1]+inn@np.linalg.solve(S,inn)))
        # No measurements: posterior moment identities do not create new information.
        ff=np.zeros((1,7,7));yf=np.zeros((1,4,7));f0=ff.copy();y0=yf.copy();h=mu[None,None];cov=P[None,None];G=np.eye(7)[None];pi=np.ones((1,1))
        for _ in range(24):
            u=rng.normal(size=(1,1,3));m,P1,_,sm,Ps,cross=update(h,cov,M[None,None],Q[None,None],C[None,None],N[None,None],u,np.zeros((1,1,2)),False)
            a,b=moments(m,P1,sm,Ps,cross,u,pi,True);aa,bb=moments(m,P1,sm,Ps,cross,u,pi,False);ff+=a;yf+=b;f0+=aa;y0+=bb;h,cov=m,P1
        # The point-mean variant also has no new information under zero innovation;
        # covariance affects conditioning, not the no-information fixed point.
        err('no_information_moment',yf,M[None]@ff);err('no_information_ridge',solveop(ff,yf,M[None],G),M[None]);mean_only.append(float(np.linalg.norm(solveop(f0,y0,M[None],G)-M[None])))
    assert max(maxerr.values())<1e-8,maxerr
    print(json.dumps(dict(roots=64,joint_conditioning_checks=64,unobserved_transitions=1536,max_errors=maxerr,mean_only_fixed_point_max=max(mean_only),scope='Gaussian fixed-model identity, no learned improvement claim'),sort_keys=True,indent=2))
if __name__=='__main__':main()
