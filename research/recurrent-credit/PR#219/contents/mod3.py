"""Independent anchored GF(3) constraint graphs; exact elimination and certificates."""
import torch
from torch import nn
from torch.nn import functional as F
W,B,T,R,EVAL=12,12,4,6,10
Q=3

def verify(n,anchors,rels):
    rows=[]
    for j,v in anchors:
        a=[0]*(n+1);a[j]=1;a[-1]=v;rows.append(a)
    for ids,coeff,v in rels:
        a=[0]*(n+1)
        for j,c in zip(ids,coeff):a[j]=c
        a[-1]=v;rows.append(a)
    for j in range(n):
        k=next((k for k in range(j,len(rows)) if rows[k][j]%3),None)
        assert k is not None,'underdetermined'
        rows[j],rows[k]=rows[k],rows[j];a=rows[j];a=[(v*pow(a[j],-1,3))%3 for v in a];rows[j]=a
        for k,b in enumerate(rows):
            if k!=j and b[j]:rows[k]=[(v-b[j]*u)%3 for u,v in zip(a,b)]
    assert all(not any(row) for row in rows[n:]),'inconsistent'
    return [row[-1] for row in rows[:n]]

def batch(r,b,n,family):
    IX=[];CO=[];RH=[];KN=[];Y=[]
    for _ in range(b):
        bits=[r.randrange(3) for _ in range(n)];perm=list(range(n));r.shuffle(perm)
        anchors=[(perm[j],bits[j]) for j in range(2)];rels=[]
        def add(ids):
            # Signed coefficients are nonzero in GF(3), including both 1 and 2.
            co=[r.choice((1,2)) for _ in ids];rels.append(([perm[k] for k in ids],co,sum(bits[k]*c for k,c in zip(ids,co))%3))
        for j in range(2,n):
            ar=3 if family=='ternary' or (family=='mixed' and r.random()<.6) else 2
            parent=j-1 if r.random()<.65 else r.randrange(j);parents=[parent]
            if ar==3:parents.append(r.choice([k for k in range(j) if k!=parent]))
            add([j]+parents)
        for _ in range(n//3):
            ar=3 if family=='ternary' or (family=='mixed' and r.random()<.6) else 2
            add(r.sample(range(n),ar))
        y=verify(n,anchors,rels);assert all(y[perm[j]]==bits[j] for j in range(n))
        kn=[-1]*n
        for j,v in anchors:kn[j]=v
        IX.append([ids+[n]*(3-len(ids)) for ids,co,v in rels]);CO.append([co+[0]*(3-len(co)) for ids,co,v in rels]);RH.append([v for ids,co,v in rels]);KN.append(kn);Y.append(y)
    return torch.tensor(IX),torch.tensor(CO),torch.tensor(RH),torch.tensor(KN),torch.tensor(Y)

class Net(nn.Module):
    def __init__(self):
        super().__init__();self.selfmap=nn.Linear(W,W,bias=False);self.msg=nn.Linear(W,W,bias=False);self.head=nn.Linear(W,Q,bias=False);self.anchor=nn.Parameter(torch.randn(Q,W)*.15)
        with torch.no_grad():self.selfmap.weight.mul_(.2);self.msg.weight.mul_(.5)
    def forward(self,data,t,window=None,weight=None):
        ix,co,rhs,kn,y=data;b,n=kn.shape;known=kn>=0
        one=F.one_hot(kn.clamp_min(0),Q).float()*known[...,None];anchor=one@self.anchor;h=anchor;out=[]
        flat=ix.flatten(1);valid=flat!=n;deg=torch.zeros(b,n+1).scatter_add_(1,flat,valid.float())[:,:n].clamp_min(1)
        q=torch.arange(Q);rev=(co[...,None]*q)%Q;read=(rhs[...,None,None]-co[...,None]*q)%Q
        # In GF(3), 1 and 2 are self-inverse. P(c*x=s)=P(x=c*s).
        # Dummy index has deterministic value zero; coefficient 0 is handled explicitly.
        dummy=torch.tensor([1.,0.,0.]).expand(b,1,Q)
        for i in range(t):
            if window is not None and i==t-window:h=h.detach()
            p=torch.where(known[...,None],one,self.head(h).softmax(-1));p=torch.cat((p,dummy),1)
            v=p.gather(1,flat[...,None].expand(-1,-1,Q)).reshape(*ix.shape,Q).gather(-1,rev)
            v=torch.where((co==0)[...,None],dummy[0].reshape(1,1,1,Q),v)
            a,c,d=v.unbind(-2)
            def conv(x,y):return sum(x[...,j,None]*torch.roll(y,j,-1) for j in range(Q))
            msg=torch.stack((conv(c,d),conv(a,d),conv(a,c)),dim=-2).gather(-1,read)
            # Center around uniform to preserve the uninformative message fixed point.
            msg=(msg-1/3).reshape(b,-1,Q)*valid[...,None]
            sums=torch.zeros(b,n+1,Q).scatter_add_(1,flat[...,None].expand(-1,-1,Q),msg)[:,:n]
            ab=torch.zeros(b,n+1,Q).scatter_add_(1,flat[...,None].expand(-1,-1,Q),msg.abs())[:,:n]
            mean=sums/deg[...,None]; conf=ab/deg[...,None]
            features=torch.cat((mean,mean*conf,mean*deg.sqrt()[...,None],one),-1)
            h=(self.selfmap(h)+(self.msg(features) if weight is None else F.linear(features,weight))+anchor).tanh();out.append(self.head(h))
        return torch.stack(out,1)

def obj(m,data,t=R,window=4,weight=None,deep=False,shuffle=None):
    z=m(data,t,window,weight);kn,y=data[-2:];mask=kn<0
    if shuffle is not None:y=y[:,shuffle]
    if deep:return F.cross_entropy(z[mask[:,None,:].expand(-1,t,-1)],y[:,None,:].expand(-1,t,-1)[mask[:,None,:].expand(-1,t,-1)])
    return F.cross_entropy(z[:,-1][mask],y[mask])

def grad(m,data,w,shuffle=None):
    w=w.detach().requires_grad_(True);return torch.autograd.grad(obj(m,data,weight=w,shuffle=shuffle),w)[0].detach()

@torch.no_grad()
def score(m,data,w):
    ix,co,rhs,kn,y=data;z=m(data,EVAL,weight=w)[:,-1];pred=torch.where(kn>=0,kn,z.argmax(-1));hit=pred==y
    p=torch.cat((pred,torch.zeros(len(y),1,dtype=torch.long)),1)
    sat=((p.gather(1,ix.flatten(1)).reshape_as(ix)*co).sum(-1)%3==rhs).all(1)
    assert torch.equal(sat,hit.all(1));mask=kn<0
    return dict(acc=float(hit[mask].float().mean()),exact=float(sat.float().mean()),loss=float(F.cross_entropy(z[mask],y[mask])),correct=int(hit[mask].sum()),unknown=int(mask.sum()),solved=int(sat.sum()),graphs=len(y))
