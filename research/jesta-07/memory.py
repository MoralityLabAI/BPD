"""Separate engineering lane: episodic operators on frozen observer beliefs."""
import json
import numpy as np
from run import R,K,L,T
ARMS=('ttt','soft','shuffle0','shuffle1')

def maps(j):
    # Independent predetermined gauges at every episode boundary.
    qs=[]
    for i in range(R):
        r=np.random.default_rng(26148000+i*16+j)
        a=np.linalg.qr(r.normal(size=(4,4)))[0];b=np.linalg.qr(r.normal(size=(4,4)))[0]
        qs.append(a@np.diag([.25,.63,1.6,4])@b)
    q=np.stack(qs);p=np.broadcast_to(np.eye(7),(R,7,7)).copy();p[:,:4,:4]=q
    return p,q

def norm(w,g,hi):
    return np.sqrt(np.maximum(0,np.sum(w*((g@w)@hi),axis=(-1,-2))))

def evaluate(data,kind):
    z,u,c,x=[data[k][:,0] for k in ('z','u','cue','x')];tf=np.concatenate((data['train'][:,:,:-1],data['train_u']),-1).reshape(R,-1,7);ty=data['train'][:,:,1:].reshape(R,-1,4)
    g0=tf.swapaxes(-1,-2)@tf/tf.shape[1]+.1*np.eye(7);h0=ty.swapaxes(-1,-2)@ty/ty.shape[1]+.1*np.eye(4)
    w=np.zeros((R,7,4));cache=[];rng=np.random.default_rng(26149000);oldp=np.broadcast_to(np.eye(7),(R,7,7));oldq=np.broadcast_to(np.eye(4),(R,4,4));raw={a:[] for a in ARMS};preds={a:[] for a in ARMS};calls=0;maxstep=0.;radius=0.
    mv=lambda f,m:np.einsum('ri,rij->rj',f,m)
    for j in range(T//L):
        p,q=(oldp,oldq) if kind=='canonical' else maps(j)
        # Transform existing operators from old coordinate frame to new.
        P=np.linalg.solve(oldp,p);Q=np.linalg.solve(oldq,q);Pi=np.linalg.inv(P)
        w=Pi@w@Q;cache=[(key,Pi@v@Q) for key,v in cache];oldp,oldq=p,q
        g=p.swapaxes(-1,-2)@g0@p;h=q.swapaxes(-1,-2)@h0@q
        if kind=='naive':g=np.broadcast_to(np.eye(7),g.shape);h=np.broadcast_to(np.eye(4),h.shape)
        gi=np.linalg.inv(g);hi=np.linalg.inv(h);qi=np.linalg.inv(q)
        start=j*L;cue=c[:,start]
        if j>=K:
            keys,values=map(lambda a:np.stack(a,1),zip(*cache));log=12*np.einsum('rki,ri->rk',keys,cue);alpha=np.exp(log-log.max(-1,keepdims=True));alpha/=alpha.sum(-1,keepdims=True)
            mats={'soft':np.einsum('rk,rkij->rij',alpha,values)}
            for arm in ('shuffle0','shuffle1'):
                idx=rng.random((R,len(cache))).argsort(-1);mats[arm]=np.einsum('rk,rkij->rij',alpha,np.take_along_axis(values,idx[...,None,None],1))
        F=[];Y=[]
        for off in range(L):
            t=start+off;f=mv(np.concatenate((z[:,t],u[:,t]),-1),p);y=mv(z[:,t+1],q);base=mv(f,w)
            if j>=K:
                out={'ttt':base}
                for arm,v in mats.items():out[arm]=base+.85*mv(f,v-w) if off<4 else base
                calls+=int(off<4)
                for arm,v in out.items():
                    dec=mv(v,qi);preds[arm].append(dec);raw[arm].append(np.mean((dec-x[:,t+1])**2,axis=-1))
            # Next belief is only used here, after scoring forecast.
            vf=np.einsum('rij,rj->ri',gi,f);delta=.6*vf[...,None]*(y-base)[:,None,:]/(.1+np.sum(f*vf,-1))[:,None,None]
            delta*=np.minimum(1,.25/np.maximum(norm(delta,g,hi),1e-30))[:,None,None]
            nw=w+delta;nw*=np.minimum(1,5/np.maximum(norm(nw,g,hi),1e-30))[:,None,None]
            maxstep=max(maxstep,float(norm(nw-w,g,hi).max()));radius=max(radius,float(norm(nw,g,hi).max()));w=nw;F.append(f);Y.append(y)
        F=np.stack(F,1);Y=np.stack(Y,1);v=np.linalg.solve(F.swapaxes(-1,-2)@F+.1*g,F.swapaxes(-1,-2)@Y);cache=(cache+[(cue,v)])[-8:]
    assert calls==32
    # A naive re-gauge may move the state outside the newly imposed Euclidean
    # radius even before its first update; log that violation, do not discard.
    if kind!='naive':assert maxstep<=.250000001 and radius<=5.000000001
    early=np.arange(T-K*L)%L<4;res={}
    for k,v in raw.items():
        v=np.stack(v,1);b=v/(v+.05);res[k]=np.stack((b[:,early].mean(1),b.mean(1),v[:,early].mean(1),v.mean(1)),-1)
    return res,{a:np.stack(v,1) for a,v in preds.items()},dict(calls=calls,max_update=maxstep,max_radius=radius)

def main():
    d=np.load('beliefs.npz');out={};pred={};diag={}
    for name in ('canonical','transport','naive'):out[name],pred[name],diag[name]=evaluate(d,name)
    err=max(float(np.max(np.abs(pred['canonical'][k]-pred['transport'][k]))) for k in ARMS);er2=max(float(np.max(np.abs(out['canonical'][k]-out['transport'][k]))) for k in ARMS)
    assert err<1e-8 and er2<1e-8,(err,er2)
    again,_,_=evaluate(d,'canonical');assert all(np.array_equal(again[k],out['canonical'][k]) for k in ARMS)
    v=out['canonical'];diff=(v['shuffle0'][:,0]+v['shuffle1'][:,0])/2-v['soft'][:,0]
    print(json.dumps(dict(roots=R,scored_steps=T-K*L,early_steps=32,diag=diag,max_forecast_gauge_error=err,max_summary_gauge_error=er2,naive_max_forecast_error=max(float(np.max(np.abs(pred['canonical'][k]-pred['naive'][k]))) for k in ARMS),association_mean=float(diff.mean()),association_wins=int((diff>0).sum()),aggregate={k:{a:v.mean(0).tolist() for a,v in r.items()} for k,r in out.items()},rows={k:{a:v.tolist() for a,v in r.items()} for k,r in out.items()},checks=['time_varying_gauge_all_forecasts','canonical_exact_replay','quota','canonical_transport_update_bounds']),sort_keys=True,separators=(',',':')))
if __name__=='__main__':main()
