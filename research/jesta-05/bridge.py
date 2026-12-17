"""JESTA-05: independently fitted batched latent codecs and episodic operators."""
import hashlib,json
import numpy as np
import torch
from torch import nn
from headroom import world,digest

R,K,L,H,Z,A=64,8,24,24,4,3
STEPS=48
ARMS=('ttt','soft','nearest','shuffle0','shuffle1','zero')

def worlds(seeds,cycles):
    data=[world(int(s),cycles=cycles) for s in seeds.flat]
    arrays=[np.stack(v).reshape(*seeds.shape,*v[0].shape) for v in zip(*data)]
    hashes=[digest(*v) for v in data]
    return [torch.tensor(v,dtype=torch.float32) for v in arrays[:3]],hashes

def params(seed):
    g=torch.Generator().manual_seed(int(seed))
    out=[]
    for a,b in [(4,H),(H,Z),(Z,H),(H,4)]:
        out.extend([torch.randn(a,b,generator=g)*(2/(a+b))**.5,torch.zeros(b)])
    return out

class Codec(nn.Module):
    def __init__(self,seeds):
        super().__init__()
        self.p=nn.ParameterList([nn.Parameter(torch.stack(v)) for v in zip(*map(params,seeds))])
        for i in range(4):self.register_buffer('ema'+str(i),self.p[i].detach().clone())
    def mlp(self,x,p):
        a,b,c,d=p
        def linear(v,w,b):
            return torch.einsum('r...d,rdh->r...h',v,w)+b.reshape(b.shape[0],*([1]*(v.ndim-2)),b.shape[-1])
        return linear(torch.nn.functional.silu(linear(x,a,b)),c,d)
    def enc(self,x,target=False):
        return self.mlp(x,[getattr(self,'ema'+str(i)) for i in range(4)] if target else self.p[:4])
    def dec(self,z):return self.mlp(z,self.p[4:])
    @torch.no_grad()
    def update(self):
        for i in range(4):getattr(self,'ema'+str(i)).lerp_(self.p[i],.05)

def fit(seed,data,white):
    net=Codec(seed); opt=torch.optim.AdamW(net.parameters(),lr=.006)
    x,u,c=data; hist=[]; eye=torch.eye(7); iz=torch.eye(4)
    for step in range(STEPS):
        sl=slice((step%2)*4,(step%2+1)*4)
        X,U,C=x[:,sl],u[:,sl],c[:,sl]
        z=net.enc(X); target=net.enc(X,True).detach()
        F=torch.cat([z[:,:,:-1],U],-1).reshape(R,4,2*K,L,7)
        Y=target[:,:,1:].reshape(R,4,2*K,L,Z)
        f=F[:,:,:K]; y=Y[:,:,:K]
        M=torch.linalg.solve(f.transpose(-1,-2)@f+.1*eye,f.transpose(-1,-2)@y)
        key=C[:,:,:-1:L]; alpha=(12*(key[:,:,K:]@key[:,:,:K].transpose(-1,-2))).softmax(-1)
        mix=torch.einsum('rbqk,rbkij->rbqij',alpha,M)
        pred=F[:,:,K:]@mix
        truth=X[:,:,K*L+1:].reshape(R,4,K,L,4)
        def rms(a):return a.reshape(R,-1).square().mean(1)
        zz=z.reshape(R,-1,Z); cen=zz-zz.mean(1,keepdim=True)
        cov=cen.transpose(-1,-2)@cen/(zz.shape[1]-1)
        std=cov.diagonal(dim1=-2,dim2=-1).clamp_min(1e-8).sqrt()
        off=cov-torch.diag_embed(cov.diagonal(dim1=-2,dim2=-1))
        reg=rms(cov-iz) if white else (.5-std).relu().mean(1)+.02*rms(off)
        obj=rms(net.dec(pred)-truth)+.25*rms(pred-Y[:,:,K:])+rms(net.dec(z)-X)+reg
        opt.zero_grad(); obj.sum().backward()
        assert all(torch.isfinite(p.grad).all() for p in net.parameters())
        opt.step();net.update()
        hist.append(dict(step=step,objective=obj.detach().tolist(),std=std.mean(1).detach().tolist()))
    return net,hist

@torch.no_grad()
def evaluate(net,data,devseeds,mutate=False):
    X,U,C=data; B=X.shape[1]; N=U.shape[2]
    x=X.numpy().astype('float64'); u=U.numpy().astype('float64'); c=C.numpy().astype('float64')
    z=(net.enc(X).numpy() if net else x).astype('float64')
    y=(net.enc(X,True).numpy() if net else x).astype('float64')[:,:,1:].copy()
    truth=x[:,:,1:].copy()
    if mutate:y[:,:,200]+=3;truth[:,:,200]+=3
    f=np.concatenate([z[:,:,:-1],u],axis=-1)
    w=np.zeros((R,B,7,4)); cache=[]; maxstep=0.; calls=0; trace=[]
    raw={a:[] for a in ARMS}
    rng=np.random.default_rng(93519); perms=[]
    def dec(v):return net.dec(torch.tensor(v,dtype=torch.float32)).numpy().astype('float64') if net else v
    for j in range(N//L):
        t=j*L; cue=c[:,:,t] # fixed selective cue latch across episode
        if j>=K:
            keys=np.stack([p[0] for p in cache],axis=2); m=np.stack([p[1] for p in cache],axis=2)
            logits=12*np.einsum('rbki,rbi->rbk',keys,cue); exp=np.exp(logits-logits.max(-1,keepdims=True)); al=exp/exp.sum(-1,keepdims=True)
            one=np.eye(len(cache))[logits.argmax(-1)]
            mix=lambda weight,values:np.einsum('rbk,rbkij->rbij',weight,values)
            mats={'soft':mix(al,m),'nearest':mix(one,m)}
            for a in ('shuffle0','shuffle1'):
                idx=rng.random((R,B,len(cache))).argsort(-1)
                mats[a]=mix(al,np.take_along_axis(m,idx[...,None,None],axis=2))
        for off in range(L):
            t=j*L+off; ft=f[:,:,t]; p=np.einsum('rbi,rbij->rbj',ft,w)
            if j>=K:
                forecast={'ttt':dec(p),'zero':np.zeros_like(p)}
                for a,v in mats.items():
                    forecast[a]=dec(p+.85*np.einsum('rbi,rbij->rbj',ft,v-w)) if off<4 else forecast['ttt']
                calls+=int(off<4)
                if t<=200:trace.append(np.stack([forecast[a] for a in ARMS]))
                for a,v in forecast.items():raw[a].append(((v-truth[:,:,t])**2).mean(-1))
            delta=.6*ft[...,None]*(y[:,:,t]-p)[...,None,:]/(.1+(ft*ft).sum(-1))[...,None,None]
            norm=np.linalg.norm(delta,axis=(-1,-2)); delta*=np.minimum(1,.25/np.maximum(norm,1e-12))[...,None,None]
            new=w+delta; new*=np.minimum(1,5/np.maximum(np.linalg.norm(new,axis=(-1,-2)),1e-12))[...,None,None]
            maxstep=max(maxstep,float(np.linalg.norm(new-w,axis=(-1,-2)).max()));w=new
        F=f[:,:,j*L:(j+1)*L]; Y=y[:,:,j*L:(j+1)*L]
        m=np.linalg.solve(F.swapaxes(-1,-2)@F+.1*np.eye(7),F.swapaxes(-1,-2)@Y)
        cache=(cache+[(cue,m)])[-24:]
    assert calls==96 and maxstep<=.250000001
    early=np.arange(N-K*L)%L<4
    out={}
    for a,v in raw.items():
        v=np.stack(v,axis=-1); b=v/(v+.05)
        out[a]=np.stack([b[:,:,early].mean((1,2)),b.mean((1,2)),v[:,:,early].mean((1,2)),v.mean((1,2))],axis=-1)
    cov=[]
    for v in (z,y):
        v=v.reshape(R,-1,4); cen=v-v.mean(1,keepdims=True); E=np.maximum(np.linalg.eigvalsh(cen.transpose(0,2,1)@cen/(v.shape[1]-1)),1e-30); P=E/E.sum(-1,keepdims=True)
        cov.append(np.stack([np.exp(-(P*np.log(P)).sum(-1)),np.sqrt(np.diagonal(cen.transpose(0,2,1)@cen/(v.shape[1]-1),axis1=1,axis2=2)).mean(-1),E[:,0]],axis=-1))
    rec=((dec(z)-x)**2).mean((1,2,3))
    return out,np.stack(trace),np.stack(cov,axis=1),rec,maxstep

def main():
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    seeds=np.arange(R)+26125000; train=np.arange(R*8).reshape(R,8)+26126000; dev=np.arange(R*2).reshape(R,2)+26127000
    assert not set(train.flat)&set(dev.flat)
    tr,th=worlds(train,2); de,dh=worlds(dev,4)
    fits={}; hist={}
    for name,white in [('variance',False),('whiten',True)]:fits[name],hist[name]=fit(seeds,tr,white)
    fits.update(untrained=Codec(seeds),physical=None)
    results={};diag={}; traces={}
    for name,net in fits.items():
        o,t,c,r,m=evaluate(net,de,dev);results[name]=o;diag[name]={'cov':c.tolist(),'reconstruction':r.tolist(),'max_update':m};traces[name]=t
    o,t,*_=evaluate(fits['whiten'],de,dev);assert np.array_equal(t,traces['whiten']) and all(np.array_equal(o[a],results['whiten'][a]) for a in ARMS)
    _,t,*_=evaluate(fits['whiten'],de,dev,mutate=True);assert np.array_equal(t,traces['whiten'])
    w=results['whiten'];v=results['variance'];p=results['physical'];u=results['untrained'];
    primary=(w['shuffle0'][:,0]+w['shuffle1'][:,0])/2-w['soft'][:,0];sh=w['shuffle0'][:,0]-w['shuffle1'][:,0]
    effects={'primary':primary,'ttt':w['ttt'][:,0]-w['soft'][:,0],'nearest':w['nearest'][:,0]-w['soft'][:,0],'physical_soft':p['soft'][:,0]-w['soft'][:,0],'physical_nearest':p['nearest'][:,0]-w['nearest'][:,0],'variance':v['soft'][:,0]-w['soft'][:,0],'zero':w['zero'][:,0]-w['soft'][:,0],'untrained':u['soft'][:,0]-w['soft'][:,0]}
    boot=np.random.default_rng(4315).integers(0,R,(2000,R))
    stats={k:dict(mean=float(a.mean()),wins=int((a>0).sum()),losses=int((a<0).sum()),ci=np.quantile(a[boot].mean(1),[.025,.975]).tolist()) for k,a in effects.items()}
    pilot=dict(schema_version=1,experiment_id='JESTA-05',independent_unit='independent codec fit and disjoint development-world pair',alpha='0.05',scientific_min_effect='0.02',target_effect='0.25',measurement_resolution='0.000001',sham_quantile='0.95',sham_confidence='0.95',planned_comparisons=8,confirm_units_planned=128,pilot_from_development_only=True,heldout_sealed=False,units_independent=True,pilot=[dict(unit_id=str(s),paired_effect=f'{e:.10f}',sham_effects=[f'{h:.10f}']) for s,e,h in zip(seeds,primary,sh)])
    print(json.dumps(dict(roots=R,train_seeds=train.tolist(),dev_seeds=dev.tolist(),train_hashes=th,dev_hashes=dh,history=hist,diagnostics=diag,checks=['disjoint_seeds','fixed_state_replay','target_mutation_prefix','quota_update_bounds'],aggregate={k:{a:m.mean(0).tolist() for a,m in v.items()} for k,v in results.items()},rows={k:{a:m.tolist() for a,m in v.items()} for k,v in results.items()},contrasts=stats,pilot=pilot,torch=torch.__version__,numpy=np.__version__),sort_keys=True,separators=(',',':')))

if __name__=='__main__':main()
