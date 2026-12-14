"""JESTA-07 development-only recurrent observers and metric-aware operator recall."""
import hashlib,json,sys
import numpy as np
import torch
from torch import nn
R,K,L,T=64,4,16,192
BASE=26140000

def sha(*xs):
    h=hashlib.sha256()
    for x in xs:h.update(np.ascontiguousarray(x).tobytes())
    return h.hexdigest()
def template(i):
    r=np.random.default_rng(BASE+i); a=np.linalg.qr(r.normal(size=(4,4)))[0]*.83
    b=r.normal(0,.32,(3,4));c=r.normal(size=(4,8));c/=np.linalg.norm(c,axis=0)
    return a,b,c

def world(i,seed,shift=False):
    a,b,c=template(i);r=np.random.default_rng(seed)
    aa=a+r.normal(0,.095,(K,4,4));aa*=np.minimum(1,.96/np.linalg.norm(aa,ord=2,axis=(1,2)))[:,None,None]
    bb=b+r.normal(0,.15,(K,3,4));keys=r.normal(size=(K,8));keys/=np.linalg.norm(keys,axis=1,keepdims=True)
    order=np.concatenate([r.permutation(K) for _ in range(3)]);mode=np.repeat(order,L)
    x=np.zeros((T+1,4));u=r.normal(0,.8,(T,3));cue=np.zeros((T+1,8));x[0]=r.normal(0,.5,4)
    for j,k in enumerate(order):
        v=keys[k]+r.normal(0,.12 if not shift else .24,8);cue[j*L]=v/np.linalg.norm(v)
    for t,k in enumerate(mode):x[t+1]=x[t]@aa[k]+u[t]@bb[k]+r.normal(0,.06,4)
    mask=np.zeros((T+1,8));offset=4 if shift else 8
    for t in range(T+1):
        if t%L<offset:mask[t,r.choice(8,2,replace=False)]=1
    sd=.16 if shift else .08
    sensor=np.tanh(x@c+r.normal(0,sd,(T+1,8)))*mask
    log=np.arctanh(np.clip(sensor,-.9999,.9999))*mask
    nu=r.normal(0,2 if shift else 1,(T+1,4))
    return x,u,cue,log,mask,nu,aa[mode],bb[mode],c,np.array(sd)

def dataset(seeds,shift=False):
    rows=[world(i,int(s),shift) for i,row in enumerate(seeds) for s in row]
    vals=[np.stack(v).reshape(*seeds.shape,*v[0].shape) for v in zip(*rows)]
    return vals,[sha(*d) for d in rows]

def ridge(f,y,reg=.1):
    f=f.reshape(R,-1,f.shape[-1]);y=y.reshape(R,-1,y.shape[-1]);return np.linalg.solve(f.swapaxes(-1,-2)@f+reg*np.eye(f.shape[-1]),f.swapaxes(-1,-2)@y)

def fit_linear(data):
    x,u,_,o,m,nu,*_=data;f=np.concatenate((x[:,:,:-1],u),-1);w=ridge(f,x[:,:,1:]);a,b=w[:,:4],w[:,4:]
    e=x[:,:,1:]-np.einsum('rbti,rij->rbtj',f,w);e=e.reshape(R,-1,4);q=e.swapaxes(-1,-2)@e/e.shape[1]+.001*np.eye(4)
    xx=x.reshape(R,-1,4);oo=o.reshape(R,-1,8);mm=m.reshape(R,-1,8);cc=[];rr=[]
    for k in range(8):
        z=xx*mm[:,:,k,None];y=oo[:,:,k,None];v=np.linalg.solve(z.swapaxes(-1,-2)@z+.1*np.eye(4),z.swapaxes(-1,-2)@y);cc.append(v[...,0]);er=(np.einsum('rti,rij->rtj',z,v)[...,0]-y[...,0])*mm[:,:,k];rr.append(np.maximum(.002,(er**2).sum(1)/mm[:,:,k].sum(1)))
    return a,b,np.stack(cc,-1),q,np.stack(rr,-1)

def lag_features(data):
    x,u,_,o,m,nu,*_=data;pa=np.concatenate((np.zeros_like(u[:,:,:1]),u),2);v=np.concatenate((o,m,nu,pa),-1);parts=[]
    for k in range(5):parts.append(np.concatenate((np.zeros_like(v[:,:,:k]),v[:,:,:v.shape[2]-k]),2) if k else v)
    return np.concatenate(parts+[np.ones_like(v[:,:,:,:1])],-1)

def gains(data,fit,oracle=False,reset=0):
    x,u,_,o,m,_,aa,bb,cc,sd=data;B=x.shape[1];a,b,c,q,r=fit
    if oracle:c=cc[:,0];q=np.broadcast_to(.06**2*np.eye(4),(R,4,4));r=np.repeat(sd[:,:1]**2,8,axis=1)
    P=np.broadcast_to(np.eye(4),(R,B,4,4)).copy();Ks=[];As=[];Bs=[];Cs=[]
    for t in range(T+1):
        cold=t==0 or (reset and t%reset==0)
        at=aa[:,:,t-1] if oracle and t else np.broadcast_to(a[:,None],(R,B,4,4));bt=bb[:,:,t-1] if oracle and t else np.broadcast_to(b[:,None],(R,B,3,4))
        if cold:P[:]=np.eye(4);at=np.zeros_like(at);bt=np.zeros_like(bt)
        else:P=at.swapaxes(-1,-2)@P@at+q[:,None]
        ct=c[:,None]*m[:,:,t,None,:]; pc=P@ct;s=ct.swapaxes(-1,-2)@pc+np.eye(8)*r[:,None,None,:]
        kt=np.linalg.solve(s,pc.swapaxes(-1,-2));j=np.eye(4)-ct@kt
        P=j.swapaxes(-1,-2)@P@j+kt.swapaxes(-1,-2)@(r[:,None,:,None]*kt)
        assert np.isfinite(P).all() and np.min(np.diagonal(P,axis1=-2,axis2=-1))>=-1e-10
        Ks.append(kt);As.append(at);Bs.append(bt);Cs.append(ct)
    pa=np.concatenate((np.zeros_like(u[:,:,:1]),u),2)
    return tuple(np.stack(v,2) for v in (As,Bs,Cs,Ks))+(pa,o,m)

class Observer(nn.Module):
    def __init__(self):
        super().__init__();r=np.random.default_rng(26145000);self.w=nn.Parameter(torch.tensor(r.normal(0,.1,(R,27,16)),dtype=torch.float32));self.b=nn.Parameter(torch.zeros(R,16));self.v=nn.Parameter(torch.tensor(r.normal(0,.025,(R,16,4)),dtype=torch.float32));self.d=nn.Parameter(torch.zeros(R,4))
    def correct(self,p,k,e,m,u):
        f=torch.cat((p,k,e,m,u),-1);a=torch.tanh(torch.einsum('rbi,rij->rbj',f,self.w)+self.b[:,None]);return .25*torch.tanh(torch.einsum('rbi,rij->rbj',a,self.v)+self.d[:,None])

def rollout(seq,model=None):
    A,B,C,Ks,U,O,M=seq;h=torch.zeros_like(O[:,:,0,:4]);hs=[]
    for t in range(O.shape[2]):
        mm=lambda x,y:torch.einsum('rbi,rbij->rbj',x,y)
        p=mm(h,A[:,:,t])+mm(U[:,:,t],B[:,:,t]);e=(O[:,:,t]-mm(p,C[:,:,t]))*M[:,:,t];k=p+mm(e,Ks[:,:,t]);h=k if model is None else k+model.correct(p,k,e,M[:,:,t],U[:,:,t]);hs.append(h)
    return torch.stack(hs,2)

def tensor(xs):return tuple(torch.tensor(v,dtype=torch.float32) for v in xs)

def train(data,fit,kind):
    model=Observer();opt=torch.optim.AdamW(model.parameters(),lr=.008);seq=tensor(gains(data,fit,reset=L));x=torch.tensor(data[0],dtype=torch.float32);a,b,c=map(lambda v:torch.tensor(v,dtype=torch.float32),fit[:3]);hist=[]
    for step in range(24):
        start=(step%12)*L;w=slice(2*(step//12),2*(step//12)+2);v=tuple(s[:,w,start:start+L] for s in seq);h=rollout(v,model);xx=x[:,w,start:start+L]
        state=(h-xx).square().mean((1,2,3));pred=torch.einsum('rbti,rij->rbtj',h[:,:,:-1],a)+torch.einsum('rbti,rij->rbtj',v[4][:,:,1:],b);sensor=torch.einsum('rbti,rij->rbtj',pred,c);m=v[6][:,:,1:];p=((sensor-v[5][:,:,1:]).square()*m).sum((1,2,3))/m.sum((1,2,3)).clamp_min(1)
        cur=torch.einsum('rbti,rij->rbtj',h,c);mc=v[6];rec=((cur-v[5]).square()*mc).sum((1,2,3))/mc.sum((1,2,3)).clamp_min(1)
        loss=state if kind=='state' else state+.2*p if kind=='predictive' else rec+.2*p
        opt.zero_grad();loss.sum().backward();assert all(torch.isfinite(p.grad).all() for p in model.parameters());opt.step();hist.append(loss.detach().mean().item())
    return model,hist

@torch.no_grad()
def observe(data,fit,models,lag):
    seq=tensor(gains(data,fit));x=data[0];out={'kf':rollout(seq).numpy().astype('float64'),'ridge':np.einsum('rbti,rij->rbtj',lag_features(data),lag),'zero':np.zeros_like(x),'oracle':rollout(tensor(gains(data,fit,True))).numpy().astype('float64')}
    for name,model in models.items():out[name]=rollout(seq,model).numpy().astype('float64')
    d=out['predictive']-out['kf'];n=np.linalg.norm(d,axis=-1,keepdims=True);r=np.random.default_rng(26146000)
    for name in ('sham0','sham1'):
        v=r.normal(size=d.shape);v*=n/np.maximum(1e-30,np.linalg.norm(v,axis=-1,keepdims=True));assert np.max(np.abs(np.linalg.norm(v,axis=-1)-n[...,0]))<1e-12;out[name]=out['kf']+v
    return out

def metrics(out,data):
    x=data[0];m=data[4];mask=m.sum(-1)==0;results={}
    for name,p in out.items():
        er=((x-p)**2).mean(-1)[:,:,L:];b=er/(er+.05);black=mask[:,:,L:];results[name]=np.stack((b.mean((1,2)),er.mean((1,2)),(er*black).sum((1,2))/black.sum((1,2))),-1)
    return results

def main():
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);tr=np.arange(R*4).reshape(R,4)+26141000;dev=np.arange(R).reshape(R,1)+26142000;shift=np.arange(R).reshape(R,1)+26143000;assert len(set(tr.flat)|set(dev.flat)|set(shift.flat))==R*6
    td,th=dataset(tr);nd,nh=dataset(dev);sd,sh=dataset(shift,True);fit=fit_linear(td);lag=ridge(lag_features(td),td[0]);models={};hist={}
    for name in ('state','predictive','sensor'):models[name],hist[name]=train(td,fit,name)
    no=observe(nd,fit,models,lag);so=observe(sd,fit,models,lag);n=metrics(no,nd);s=metrics(so,sd)
    # Suffix perturbation leaves all causal learned estimates up to t=80 fixed.
    dd=list(sd);dd[3]=dd[3].copy();dd[3][:,:,81:]+=1.25*dd[4][:,:,81:];mut=observe(dd,fit,models,lag);assert np.array_equal(so['predictive'][:,:,:81],mut['predictive'][:,:,:81]);again=observe(sd,fit,models,lag);assert all(np.array_equal(so[k],again[k]) for k in so)
    p=s['predictive'][:,0];effects={'primary':s['kf'][:,0]-p,'nominal':n['kf'][:,0]-n['predictive'][:,0],'ridge':s['ridge'][:,0]-p,'state':s['state'][:,0]-p,'sensor':s['sensor'][:,0]-p,'sham':(s['sham0'][:,0]+s['sham1'][:,0])/2-p,'zero':s['zero'][:,0]-p,'oracle':s['oracle'][:,0]-p};sham=s['sham0'][:,0]-s['sham1'][:,0];boot=np.random.default_rng(26147000).integers(0,R,(2000,R))
    contrasts={k:{'mean':float(v.mean()),'wins':int((v>0).sum()),'losses':int((v<0).sum()),'ci':np.quantile(v[boot].mean(1),[.025,.975]).tolist()} for k,v in effects.items()}
    pilot=dict(schema_version=1,experiment_id='JESTA-07-observer',independent_unit='independent renderer/dynamics template and paired fits',alpha='0.05',scientific_min_effect='0.02',target_effect='0.08',measurement_resolution='0.000001',sham_quantile='0.95',sham_confidence='0.95',planned_comparisons=8,confirm_units_planned=128,pilot_from_development_only=True,heldout_sealed=False,units_independent=True,pilot=[dict(unit_id=str(BASE+i),paired_effect=f'{a:.10f}',sham_effects=[f'{b:.10f}']) for i,(a,b) in enumerate(zip(effects['primary'],sham))])
    # Save only synthetic beliefs/data for separate engineering audit, regenerated by run.
    to=observe(td,fit,models,lag);np.savez('beliefs.npz',train=to['predictive'],train_u=td[1],z=so['predictive'],u=sd[1],cue=sd[2],x=sd[0])
    print(json.dumps(dict(roots=R,checks=['seed_disjoint','observation_suffix_causality','same_state_replay','matched_sham_norm','covariance_finite'],history=hist,hashes={'train':th,'nominal':nh,'shift':sh},aggregate={name:{k:v.mean(0).tolist() for k,v in a.items()} for name,a in [('nominal',n),('shift',s)]},rows={name:{k:v.tolist() for k,v in a.items()} for name,a in [('nominal',n),('shift',s)]},contrasts=contrasts,pilot=pilot,torch=torch.__version__,numpy=np.__version__,python=sys.version),sort_keys=True,separators=(',',':')))
if __name__=='__main__':main()
