"""Paired-response BLC covariance-weighted finite Krylov reduction.
Row-vector convention. A fitted local surrogate, not a nonlinear quotient proof.
"""
import numpy as np
from v2c import OperatorDictionary, TransitionExample, RolloutExample, TrainingConfig

def ridge(x,y,lam=1e-3):
    x,y=np.asarray(x,dtype=np.float64),np.asarray(y,dtype=np.float64)
    return np.linalg.solve(x.T@x+lam*np.eye(x.shape[1]),x.T@y)

def pair_states(edges,deltas,names,steps):
    from tournament.trm_ci.collection import EDIT_ACTIONS
    count=len(edges)//(len(names)*steps)
    if count*len(names)*steps!=len(edges): raise ValueError("incomplete discovery grid")
    ds,rs,acts=[],[],[]
    def flat(h,l):
        return np.concatenate((h.detach().cpu().double().numpy().ravel(),l.detach().cpu().double().numpy().ravel()))
    for i in range(count):
        chunk=edges[i*len(names)*steps:(i+1)*len(names)*steps]; clean=chunk[:steps]
        if clean[0].action!="clean": raise ValueError("clean trajectory ordering")
        for a in EDIT_ACTIONS:
            j=names.index(a); path=chunk[j*steps:(j+1)*steps]
            if path[0].action!=a or any(e.action!="clean" for e in path[1:]): raise ValueError("action ordering")
            h,l=path[0].z_h,path[0].z_l;dh,dl=deltas[a]
            d=[flat(h+dh,l+dl)-flat(h,l)];r=[np.zeros(clean[0].next_prob.numel())]
            for e,c in zip(path,clean):
                d.append(flat(e.next_h,e.next_l)-flat(c.next_h,c.next_l))
                r.append((e.next_prob.double()-c.next_prob.double()).cpu().numpy().ravel())
            ds.append(d);rs.append(r);acts.append(a)
    return np.asarray(ds),np.asarray(rs),tuple(acts)

class Reduced:
    def __init__(self,d,r,rank=8,mode="joint",seed=0):
        d,r=np.asarray(d,dtype=np.float64),np.asarray(r,dtype=np.float64)
        if d.ndim!=3 or r.ndim!=3 or d.shape[:2]!=r.shape[:2]: raise ValueError("trajectory geometry")
        if not np.isfinite(d).all() or not np.isfinite(r).all(): raise ValueError("nonfinite discovery")
        flat=d.reshape(-1,d.shape[-1])
        _,sv,vt=np.linalg.svd(flat,full_matrices=False)
        valid=int(np.sum(sv>max(1e-12,sv[0]*1e-7)));k=min(24,valid)
        if k<1: raise ValueError("empty response span")
        rank=min(rank,k);V=vt[:k].T;s=sv[:k]/np.sqrt(len(flat))
        scale=max(float(s[0]),1e-12);q=(d@V)/scale;S=s/scale
        A=ridge(q[:,:-1].reshape(-1,k),q[:,1:].reshape(-1,k))
        C=ridge(q.reshape(-1,k),r.reshape(-1,r.shape[-1]))
        cols=[C]
        for _ in range(3): cols.append(A@cols[-1])
        O=np.concatenate(cols,axis=1)
        if mode=="joint":
            Q=np.linalg.svd(S[:,None]*O,full_matrices=True)[0][:,:rank];E=V@(Q/s[:,None])
        elif mode=="pca": E=V[:,:rank]/s[:rank]
        elif mode=="adjoint":
            Q=np.linalg.svd(O,full_matrices=True)[0][:,:rank];E=V@Q
            E=E/np.maximum(np.sqrt(np.mean((flat@E)**2,axis=0)),1e-12)
        elif mode=="random":
            Q=np.linalg.qr(np.random.default_rng(seed).normal(size=(k,rank)))[0];E=V@(Q/s[:,None])
        elif mode=="full": E=V/s
        else: raise ValueError(mode)
        self.E=E;self.Z=d@E;z=self.Z;k=z.shape[-1]
        self.A=ridge(z[:,:-1].reshape(-1,k),z[:,1:].reshape(-1,k))
        self.C=ridge(z[:,1:].reshape(-1,k),r[:,1:].reshape(-1,r.shape[-1]))
        self.summary={"mode":mode,"raw_width":d.shape[-1],"discovery_rank":valid,"parent_rank":len(s),
            "reduced_rank":k,"stored_parameters":int(E.size+self.A.size+self.C.size),
            "spectral_radius":float(max(abs(np.linalg.eigvals(self.A)))),"operator_norm":float(np.linalg.norm(self.A,2)),
            "one_step_state_mse":float(np.mean((z[:,:-1]@self.A-z[:,1:])**2)),
            "fit_readout_mse":float(np.mean((z[:,1:]@self.C-r[:,1:])**2))}
    def predict(self,d,horizon):
        return np.asarray(d)@self.E@np.linalg.matrix_power(self.A,horizon)@self.C

def context_features(x,dose): return np.kron(np.asarray(dose,dtype=np.float64),np.asarray(x,dtype=np.float64))

class ContextResponse:
    def __init__(self,red,initial,doses):
        self.red=red
        self.B=ridge(np.stack([context_features(x,d) for x,d in zip(initial,doses)]),red.Z[:,1],lam=1e-2)
    def predict(self,x,dose,horizon):
        return context_features(x,dose)@self.B@np.linalg.matrix_power(self.red.A,horizon-1)@self.red.C

class PairedDictionary:
    def __init__(self,red,r,root,seed,steps=64):
        z=red.Z;width=z.shape[-1];self.E=red.E
        self.scale=max(float(np.sqrt(np.mean(r[:,1:]**2))),1e-10)
        self.model=OperatorDictionary(width,("continue",),width,readout=red.C.T/self.scale,seed=seed)
        rows=[TransitionExample(tuple(z[i,t]),"continue",tuple(z[i,t+1]),root)
              for i in range(len(z)) for t in range(z.shape[1]-1)]
        paths=[RolloutExample(tuple(z[i,0]),("continue",)*t,tuple(r[i,t]/self.scale),root)
               for i in range(len(z)) for t in range(1,z.shape[1])]
        self.history=self.model.train(rows,rollouts=paths,config=TrainingConfig(steps=steps,
            learning_rate=.01,rollout_weight=.1,sparsity_weight=1e-4,checkpoint_every=steps,gradient_clip=1.))
    def predict(self,d,horizon):
        return self.scale*self.model.rollout(np.asarray(d)@self.E,("continue",)*horizon)

def bounded(v):
    v=np.asarray(v,dtype=np.float64)
    if not np.isfinite(v).all(): raise FloatingPointError("nonfinite prediction")
    return np.clip(v,-1,1)

def structural():
    lam=.9999;full=1/(1-lam);trunc=sum(lam**j for j in range(512))
    z=.001;eps=1e-9;p0=z/(z+(1-z)*eps)
    return {"lambda":lam,"512_step_relative_adjoint_error":abs(full-trunc)/full,
            "restart_wrong_mass":p0,"original_stationarity_L1":2*eps*p0,
            "native_equilibrium_claim":False}
