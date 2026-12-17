"""JESTA-06: causal observation compression and metric-aware episodic recall."""
import json, hashlib, sys
import numpy as np
import torch
from torch import nn
from headroom import world, digest

R=64; K=8; L=24; Z=4; A=3; D=41; H=24; STEPS=40
ARMS=('ttt','soft','nearest','shuffle0','shuffle1','zero')

# One fixed observation renderer per fit root; same renderer on its disjoint worlds.
def render(seed,root,cycles):
    x,u,c,order=world(int(seed),cycles=cycles)
    r=np.random.default_rng(26129000+int(root))
    P=r.normal(size=(4,12)); P/=np.linalg.norm(P,axis=0,keepdims=True)
    bias=r.uniform(-.6,.6,12)
    n=np.random.default_rng(int(seed)+700000)
    s=np.tanh(1.5*(x@P+bias))+n.normal(0,.04,(len(x),12))
    phase=(np.arange(len(x))%2)*2-1
    s[:,:6]*=(phase[:,None]<0);s[:,6:]*=(phase[:,None]>0)
    nuisance=n.normal(0,1.5,(len(x),6))
    o=np.concatenate((s,nuisance,phase[:,None]),axis=-1)
    prev=np.concatenate((np.zeros((1,19)),o[:-1])); pa=np.concatenate((np.zeros((1,3)),u))
    return x,u,c,np.concatenate((o,prev,pa),axis=-1),order

def dataset(seeds,cycles):
    allrows=[render(s,i,cycles) for i,row in enumerate(seeds) for s in row]
    hashes=[digest(*d) for d in allrows]
    return tuple(np.stack(v).reshape(*seeds.shape,*v[0].shape).astype(np.float32) for v in zip(*allrows) if v[0].ndim>=2),hashes

def init(seed):
    g=torch.Generator().manual_seed(int(seed));out=[]
    for a,b in ((D,H),(H,Z),(Z,H),(H,4)):
        out.extend((torch.randn(a,b,generator=g)*(2/(a+b))**.5,torch.zeros(b)))
    return out
class Codec(nn.Module):
    def __init__(self,seeds):
        super().__init__();self.p=nn.ParameterList([nn.Parameter(torch.stack(v)) for v in zip(*map(init,seeds))])
        for i in range(4):self.register_buffer('e'+str(i),self.p[i].detach().clone())
    def mlp(self,x,p):
        def lin(x,w,b):return torch.einsum('r...d,rdh->r...h',x,w)+b.reshape(b.shape[0],*([1]*(x.ndim-2)),b.shape[-1])
        a,b,c,d=p;return lin(torch.nn.functional.silu(lin(x,a,b)),c,d)
    def enc(self,x,ema=False):return self.mlp(x,[getattr(self,'e'+str(i)) for i in range(4)] if ema else self.p[:4])
    def dec(self,z):return self.mlp(z,self.p[4:])
    @torch.no_grad()
    def update(self):
        for i in range(4):getattr(self,'e'+str(i)).lerp_(self.p[i],.08)

def fit(seeds,data,predictive):
    X,U,C,O=map(torch.from_numpy,data); net=Codec(seeds); opt=torch.optim.AdamW(net.parameters(),lr=.008);hist=[]
    for t in range(STEPS):
        sl=slice(2*(t%2),2*(t%2)+2);x,u,c,o=(v[:,sl] for v in (X,U,C,O))
        z=net.enc(o);target=net.enc(o,True).detach();zz=z.reshape(R,-1,Z);center=zz-zz.mean(1,keepdim=True);cov=center.transpose(-1,-2)@center/(zz.shape[1]-1)
        def rms(v):return v.reshape(R,-1).square().mean(-1)
        loss=rms(net.dec(z)-x)+.5*rms(net.dec(target)-x)+.3*rms(cov-torch.eye(Z))
        if predictive:
            f=torch.cat((z[:,:,:-1],u),-1).reshape(R,2,2*K,L,Z+A);y=target[:,:,1:].reshape(R,2,2*K,L,Z)
            a,b=f[:,:,:K],y[:,:,:K];m=torch.linalg.solve(a.transpose(-1,-2)@a+.1*torch.eye(Z+A),a.transpose(-1,-2)@b)
            keys=c[:,:,:-1:L];weights=(12*(keys[:,:,K:]@keys[:,:,:K].transpose(-1,-2))).softmax(-1)
            mix=torch.einsum('rbqk,rbkij->rbqij',weights,m);pred=f[:,:,K:]@mix
            truth=x[:,:,K*L+1:].reshape(R,2,K,L,4)
            loss=loss+rms(net.dec(pred)-truth)+.25*rms(pred-y[:,:,K:])
        opt.zero_grad();loss.sum().backward();assert all(torch.isfinite(p.grad).all() for p in net.parameters());opt.step();net.update();hist.append(loss.detach().tolist())
    return net,hist

def mm(a,b):return np.einsum('r...i,rij->r...j',a,b)
def linear_fit(x,y,lam=.1):
    x=x.reshape(R,-1,x.shape[-1]).astype('float64');y=y.reshape(R,-1,y.shape[-1]).astype('float64')
    return np.linalg.solve(x.swapaxes(-1,-2)@x+lam*np.eye(x.shape[-1]),x.swapaxes(-1,-2)@y)

def norm(w,g,hi):
    return np.sqrt(np.maximum(0,np.einsum('rnij,rnij->rn',w,(g[:,None]@w)@hi[:,None])))

def metric(z,u):
    f=np.concatenate((z[:,:,:-1],u),-1).reshape(R,-1,Z+A); y=z[:,:,1:].reshape(R,-1,Z)
    return f.swapaxes(-1,-2)@f/f.shape[1]+.1*np.eye(Z+A),y.swapaxes(-1,-2)@y/y.shape[1]+.1*np.eye(Z)

def transform():
    out=[]
    for i in range(R):
        r=np.random.default_rng(26136000+i); a=np.linalg.qr(r.normal(size=(4,4)))[0];b=np.linalg.qr(r.normal(size=(4,4)))[0];out.append(a@np.diag([.25,.63,1.6,4])@b)
    return np.stack(out)

# Shadow forecasts share persistent state within each arm; observed latent only updates it.
def evaluate(z,u,c,x,decode,G,Hm,mutate=False):
    z,u,c,x=[np.asarray(v,dtype=np.float64) for v in (z,u,c,x)]; B=z.shape[1]; N=u.shape[2]
    f=np.concatenate((z[:,:,:-1],u),-1);y=z[:,:,1:].copy();truth=x[:,:,1:].copy()
    if mutate:y[:,:,200]+=3;truth[:,:,200]+=3
    gi=np.linalg.inv(G);hi=np.linalg.inv(Hm);w=np.zeros((R,B,Z+A,Z));cache=[];rng=np.random.default_rng(26137000); raw={a:[] for a in ARMS}; trace=[]; maxstep=0;calls=0
    for j in range(N//L):
        cue=c[:,:,j*L]
        if j>=K:
            keys=np.stack([p[0] for p in cache],2);m=np.stack([p[1] for p in cache],2);l=12*np.einsum('rbki,rbi->rbk',keys,cue);a=np.exp(l-l.max(-1,keepdims=True));a/=a.sum(-1,keepdims=True);one=np.eye(len(cache))[l.argmax(-1)]
            pool=lambda a,v:np.einsum('rbk,rbkij->rbij',a,v)
            mats=dict(soft=pool(a,m),nearest=pool(one,m))
            for key in ('shuffle0','shuffle1'):
                idx=rng.random((R,B,len(cache))).argsort(-1);mats[key]=pool(a,np.take_along_axis(m,idx[...,None,None],2))
        for off in range(L):
            t=j*L+off; ft=f[:,:,t];p=np.einsum('rbi,rbij->rbj',ft,w)
            if j>=K:
                pred=dict(ttt=decode(p),zero=np.zeros_like(p))
                for key,v in mats.items():pred[key]=decode(p+.85*np.einsum('rbi,rbij->rbj',ft,v-w)) if off<4 else pred['ttt']
                if off<4:calls+=1
                if t<=200:trace.append(np.stack([pred[a] for a in ARMS]))
                for key,v in pred.items():raw[key].append(((v-truth[:,:,t])**2).mean(-1))
            vf=np.einsum('rij,rbj->rbi',gi,ft);d=.6*vf[...,None]*(y[:,:,t]-p)[...,None,:]/(.1+(ft*vf).sum(-1))[...,None,None]
            d*=np.minimum(1,.25/np.maximum(norm(d,G,hi),1e-12))[...,None,None]
            nw=w+d;nw*=np.minimum(1,5/np.maximum(norm(nw,G,hi),1e-12))[...,None,None];maxstep=max(maxstep,float(norm(nw-w,G,hi).max()));w=nw
        a=f[:,:,j*L:(j+1)*L];b=y[:,:,j*L:(j+1)*L];v=np.linalg.solve(a.swapaxes(-1,-2)@a+.1*G[:,None],a.swapaxes(-1,-2)@b);cache=(cache+[(cue,v)])[-24:]
    assert calls==96 and maxstep<.250000001,(calls,maxstep)
    early=np.arange(N-K*L)%L<4;out={}
    for a,v in raw.items():
        v=np.stack(v,-1);b=v/(v+.05);out[a]=np.stack((b[:,:,early].mean((1,2)),b.mean((1,2)),v[:,:,early].mean((1,2)),v.mean((1,2))),-1)
    return out,np.stack(trace),maxstep

def main():
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    seeds=np.arange(R)+26130000; tr=np.arange(R*4).reshape(R,4)+26131000;dev=np.arange(R).reshape(R,1)+26134000
    assert not set(tr.flat)&set(dev.flat);td,th=dataset(tr,2);dd,dh=dataset(dev,4)
    X,U,C,O=td;x,u,c,o=dd;results={};diag={};hist={};checks=[]
    for name,flag in [('jepa',True),('recon',False)]:
        model,hist[name]=fit(seeds,td,flag)
        with torch.no_grad():
            trainz=model.enc(torch.from_numpy(O)).numpy().astype('float64');z=model.enc(torch.from_numpy(o)).numpy().astype('float64')
        @torch.no_grad()
        def dec(v):return model.dec(torch.tensor(v,dtype=torch.float32)).numpy().astype('float64')
        G,Hm=metric(trainz,U);res,t,m=evaluate(z,u,c,x,dec,G,Hm);results[name]=res;diag[name]={'max_update':m,'reconstruction_mse':((dec(z)-x)**2).mean((1,2,3)).tolist()}
        if flag:
            q=transform();p=np.repeat(np.eye(7)[None],R,0);p[:,:4,:4]=q;gp=p.transpose(0,2,1)@G@p;hp=q.transpose(0,2,1)@Hm@q;qi=np.linalg.inv(q)
            decg=lambda v:dec(mm(v,qi));zg=mm(z,q)
            g,tg,_=evaluate(zg,u,c,x,decg,gp,hp);results['gauge_metric']=g
            n,tn,_=evaluate(zg,u,c,x,decg,np.broadcast_to(np.eye(7),gp.shape),np.broadcast_to(np.eye(4),hp.shape));results['gauge_euclidean']=n
            e=float(np.max(np.abs(t-tg)));full=max(float(np.max(np.abs(res[a]-g[a]))) for a in ARMS);assert e<5e-6 and full<5e-6,(e,full);checks.append('metric_gauge_prediction_parity')
            diag['gauge']={'prefix_max':e,'all_metric_max':full,'euclidean_prefix_max':float(np.max(np.abs(t-tn)))}
            v,tm,_=evaluate(z,u,c,x,dec,G,Hm,mutate=True);assert np.array_equal(t,tm);checks.append('target_mutation_prefix')
            v,tm,_=evaluate(z,u,c,x,dec,G,Hm);assert np.array_equal(t,tm) and all(np.array_equal(res[a],v[a]) for a in ARMS);checks.append('fixed_state_exact_replay')
        zz=z.reshape(R,-1,4);center=zz-zz.mean(1,keepdims=True);ev=np.maximum(np.linalg.eigvalsh(center.transpose(0,2,1)@center/(zz.shape[1]-1)),1e-30);pr=ev/ev.sum(-1,keepdims=True);diag[name]['effective_rank']=np.exp(-(pr*np.log(pr)).sum(-1)).tolist()
    # Frozen supervised linear encoder has identical physical labels at fit time.
    lin=linear_fit(O,X);trainz=mm(O,lin);z=mm(o,lin);G,Hm=metric(trainz,U);results['linear'],_,_=evaluate(z,u,c,x,lambda v:v,G,Hm)
    # Frozen random nonlinear four-coordinate features, train-only linear readout.
    P=np.stack([np.random.default_rng(int(s)+500000).normal(0,1/np.sqrt(D),(D,4)) for s in seeds]);trainz=np.tanh(mm(O,P));z=np.tanh(mm(o,P));readout=linear_fit(trainz,X);G,Hm=metric(trainz,U);results['random'],_,_=evaluate(z,u,c,x,lambda v:mm(v,readout),G,Hm)
    G,Hm=metric(X,U);results['privileged'],_,_=evaluate(x,u,c,x,lambda v:v,G,Hm)
    w=results['jepa'];primary=(w['shuffle0'][:,0]+w['shuffle1'][:,0])/2-w['soft'][:,0];sh=w['shuffle0'][:,0]-w['shuffle1'][:,0]
    effects=dict(primary=primary,ttt=w['ttt'][:,0]-w['soft'][:,0],nearest=w['nearest'][:,0]-w['soft'][:,0],recon=results['recon']['soft'][:,0]-w['soft'][:,0],linear=results['linear']['soft'][:,0]-w['soft'][:,0],random=results['random']['soft'][:,0]-w['soft'][:,0],privileged=results['privileged']['soft'][:,0]-w['soft'][:,0],gauge_naive=results['gauge_euclidean']['soft'][:,0]-w['soft'][:,0],zero=w['zero'][:,0]-w['soft'][:,0])
    boot=np.random.default_rng(26138000).integers(0,R,(2000,R));stats={k:dict(mean=float(v.mean()),wins=int((v>0).sum()),losses=int((v<0).sum()),ci=np.quantile(v[boot].mean(1),[.025,.975]).tolist()) for k,v in effects.items()}
    pilot=dict(schema_version=1,experiment_id='JESTA-06',independent_unit='independent renderer, codec fit and disjoint development world',alpha='0.05',scientific_min_effect='0.02',target_effect='0.15',measurement_resolution='0.000001',sham_quantile='0.95',sham_confidence='0.95',planned_comparisons=9,confirm_units_planned=128,pilot_from_development_only=True,heldout_sealed=False,units_independent=True,pilot=[dict(unit_id=str(s),paired_effect=f'{a:.10f}',sham_effects=[f'{b:.10f}']) for s,a,b in zip(seeds,primary,sh)])
    print(json.dumps(dict(roots=R,fit_seeds=tr.tolist(),dev_seeds=dev.tolist(),train_hashes=th,dev_hashes=dh,history=hist,checks=checks+['seed_disjoint','quota_update_bounds'],diagnostics=diag,aggregate={k:{a:v.mean(0).tolist() for a,v in r.items()} for k,r in results.items()},rows={k:{a:v.tolist() for a,v in r.items()} for k,r in results.items()},contrasts=stats,pilot=pilot,torch=torch.__version__,numpy=np.__version__,python=sys.version),sort_keys=True,separators=(',',':')))

if __name__=='__main__':main()
