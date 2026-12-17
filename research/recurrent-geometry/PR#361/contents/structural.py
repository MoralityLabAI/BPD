"""Selection-exposed follow-up on RLG02 roots: amplitude vs phase drift."""
import json,hashlib,pathlib,sys
import numpy as np
from pilot import *
ETA=.05
NAMES=('base_replay','spectral_cap','cap_full_hidden','energy','cap_energy')

def energy_grad(A,W,x):
    hs,zs=forward(A,W,x,T); r=np.sum(x*x,axis=-2)
    err=[np.sum(h*h,axis=-2)-r for h in hs[1:]]
    loss=ETA*sum(np.mean(e*e,axis=-1) for e in err)/T
    ga=np.zeros_like(A); gw=np.zeros_like(W); adj=np.zeros_like(hs[0])
    for k in reversed(range(T)):
        adj=adj+4*ETA*err[k][...,None,:]*hs[k+1]/(T*x.shape[-1]); dz=ALPHA*adj*(1-zs[k]**2)
        ga+=adj@hs[k].swapaxes(-1,-2); gw+=dz@hs[k].swapaxes(-1,-2)
        adj=A.swapaxes(-1,-2)@adj+W.swapaxes(-1,-2)@dz
    return loss,ga,gw

def self_test_energy():
    rng=np.random.default_rng(19); A=rng.normal(0,.1,(D,D)); W=rng.normal(0,.1,(D,D)); x,y=data(rng,.7,.3,5)
    l,g,h=energy_grad(A,W,x); da=rng.normal(size=A.shape); dw=rng.normal(size=W.shape); e=1e-6
    fd=(energy_grad(A+e*da,W+e*dw,x)[0]-energy_grad(A-e*da,W-e*dw,x)[0])/(2*e)
    assert abs(fd-np.sum(g*da)-np.sum(h*dw))<1e-8

def oracle(x,y,xe,ye):
    # Fits two coefficients from the first supervised step, no long readout.
    q=x[:2]; z=y[0]; phi=np.arctan2(q[0]*z[1]-q[1]*z[0],np.sum(q*z,axis=0))
    a,b=np.linalg.lstsq(np.column_stack([np.ones(x.shape[-1]),np.sum(q*q,axis=0)-.6]),phi,rcond=None)[0]
    p=np.arctan2(xe[1],xe[0]); r=np.linalg.norm(xe[:2],axis=0); omega=a+b*(r*r-.6)
    out=[]
    for k in DEPTHS:
        h=r*np.array([np.cos(p+k*omega),np.sin(p+k*omega)]); z=ye[k-1]
        out.append(dict(n=int(np.all((h>=0)==(z>=0),axis=0).sum()),mse=float(np.mean((h-z)**2))))
    return out

def run_followup():
    roots=[]
    for seed in range(26121100,26121100+N):
        rng=np.random.default_rng(seed); a=rng.uniform(.2,1.25); b=rng.uniform(.1,.45)*rng.choice([-1,1]); x,y=data(rng,a,b,B); xe,ye=data(rng,a,b,E)
        A=.65*np.eye(D)+rng.normal(0,.1,(D,D)); W=rng.normal(0,.2,(D,D)); m=np.zeros((2,D,D)); v=m.copy()
        for i in range(1,WARM+1):
            _,ga,gw=task_grad(A,W,x,y[:T]); step(A,W,m,v,(ga,gw),.008,i)
        us=bases(A,W,x,rng); hs,_=forward(A,W,x,T); anchors=np.concatenate([hs[0][:,:8],hs[3][:,:8]],axis=1)
        hidden=np.eye(D)[:,2:]; P=np.zeros((len(NAMES),D,D)); P[2]=hidden@hidden.T/(D-2)
        aa=np.repeat(A[None,:,:],len(NAMES),axis=0); ww=np.repeat(W[None,:,:],len(NAMES),axis=0); m=np.repeat(m[:,None],len(NAMES),axis=1); v=np.repeat(v[:,None],len(NAMES),axis=1)
        for i in range(1,STEPS+1):
            _,ga,gw=task_grad(aa,ww,x,y[:T]); _,ra,rw=reg_grad(aa,ww,anchors,P); _,ea,ew=energy_grad(aa[3:],ww[3:],x)
            ga[3:]+=ea; gw[3:]+=ew; step(aa,ww,m,v,(ga+ra,gw+rw),.008,WARM+i)
            for j in (1,2,4):
                # Radial rescaling bounds ||A||_2, not ||J||_2.
                aa[j]/=max(1.,np.linalg.norm(aa[j],2))
        loss=task_grad(aa,ww,x,y[:T])[0]; arms={}
        for j,name in enumerate(NAMES):
            arms[name]=dict(loss=float(loss[j]),A_norm=float(np.linalg.norm(aa[j],2)),A_rho=float(max(abs(np.linalg.eigvals(aa[j])))),metrics=measure(aa[j],ww[j],xe,ye,us))
        roots.append(dict(seed=seed,arms=arms,oracle=oracle(x,y,xe,ye)))
        print('followup root',seed,'done',file=sys.stderr,flush=True)
    return dict(experiment='RLG02-structural-exposed',source_sha256=hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),pilot_sha256=hashlib.sha256(pathlib.Path(__file__).with_name('pilot.py').read_bytes()).hexdigest(),roots=roots)

if __name__=='__main__':
    self_test_energy(); print(json.dumps(run_followup(),indent=2,allow_nan=False))
