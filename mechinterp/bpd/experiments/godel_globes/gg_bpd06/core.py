import numpy as np,torch,json,sys,time
from torch import nn
from scipy.stats import rankdata,spearmanr
from pathlib import Path
torch.set_num_threads(1)
D=24;N=5;K=48;A=6
names=['idle','flip a','b XOR a','swap c,d','rotate','e XOR (a AND c)']
def oracle(s,a):
 o=s.clone()
 for k in range(A):
  m=a==k;v=s[m];y=v.clone()
  if k==1:y[:,0]=1-v[:,0]
  if k==2:y[:,1]=v[:,1]+v[:,0]-2*v[:,1]*v[:,0]
  if k==3:y[:,2]=v[:,3];y[:,3]=v[:,2]
  if k==4:y=v.roll(1,1)
  if k==5:z=v[:,0]*v[:,2];y[:,4]=v[:,4]+z-2*v[:,4]*z
  o[m]=y
 return o
def make(r,n,t):
 x=torch.tensor(r.integers(0,2,(n,N)),dtype=torch.float32);a=torch.tensor(r.integers(A,size=(n,t)));ys=[x]
 for j in range(t):ys.append(oracle(ys[-1],a[:,j]))
 return x,a,torch.stack(ys,1)
class Model(nn.Module):
 def __init__(self):
  super().__init__();self.enc=nn.Linear(N,D);self.v=nn.Linear(D,K,bias=False);self.u=nn.Linear(K,D,bias=False);self.g=nn.Embedding(A,K);self.b=nn.Embedding(A,D);self.r=nn.Linear(D,N);nn.init.normal_(self.g.weight,1,.25);nn.init.zeros_(self.b.weight)
 def step(self,h,a):return torch.tanh(self.u(self.v(h)*self.g(a))+self.b(a))
 def run(self,x,a):
  hs=[torch.tanh(self.enc(x*2-1))]
  for j in range(a.shape[1]):hs.append(self.step(hs[-1],a[:,j]))
  return torch.stack(hs,1)
 def W(self):return torch.einsum('dc,ac,ce->ade',self.u.weight,self.g.weight,self.v.weight)
def train(seed,steps):
 torch.manual_seed(seed);r=np.random.default_rng(seed);m=Model();opt=torch.optim.AdamW(m.parameters(),lr=.004)
 for i in range(steps):
  x,a,y=make(r,128,6);loss=nn.functional.binary_cross_entropy_with_logits(m.r(m.run(x,a)),y);opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),2);opt.step()
 return m,float(loss.detach())
@torch.no_grad()
def trace(m,h,a):
 hs=[h];js=[];W=m.W()
 for j in range(a.shape[1]):
  n=m.step(hs[-1],a[:,j]);js.append((1-n.square()).unsqueeze(-1)*W[a[:,j]]);hs.append(n)
 return torch.stack(hs,1).numpy().astype(float),torch.stack(js,1).numpy().astype(float)
def T(a):return a.swapaxes(-1,-2)

@torch.no_grad()
def setup(m,rng,n,depth):
 x,a,y=make(rng,n,depth+4);h=m.run(x,a[:,:depth])[:,-1];q=a[:,depth:];H,J=trace(m,h,q);R=m.r.weight.numpy().astype(float);u=m.u.weight.numpy().astype(float);v=m.v.weight.numpy().astype(float);g=m.g(q[:,0]).numpy().astype(float);pre=m.u(m.v(h)*m.g(q[:,0]))+m.b(q[:,0]);gain=1-H[:,1]**2
 tail=np.broadcast_to(R,(n,N,D)).copy()
 for j in range(3,0,-1):tail=tail@J[:,j]
 # downstream directional influence of rank-one component c at the first transition
 E=(tail*gain[:,None,:])@u*g[:,None,:];atoms=E.transpose(0,2,1)[:,:,:,None]*v[None,:,None,:]
 score=(atoms**2).sum((2,3));act=(m.v(h).numpy()*g)**2*(u*u).sum(0)[None,:]
 return h,q,pre,g,u,v,atoms,score,act

def mask_top(s,k):
 ids=np.argsort(-s,axis=1,kind='stable')[:,:k];z=np.zeros_like(s);np.put_along_axis(z,ids,1,axis=1);return z


import argparse,hashlib

def topframe(c,r):
    _,u=np.linalg.eigh((c+c.T)/2);return u[:,-r:][:,::-1].copy()
def projector(u):return u@T(u)
def energy(a):return np.sum(a*a,axis=(-2,-1))
def atom_routes(V,P):return np.argmax(np.stack([np.sum((V@p)*V,axis=1) for p in P]),axis=0)
def qframes(V,w,seed,overlap=True):
    """Weighted K-subspaces; disjoint restricted to common optimal atom rank 10."""
    rng=np.random.default_rng(seed);best=None
    G=topframe((V*w[:,None]).T@V,10)
    for start in range(5):
        if overlap:
            U=np.stack([np.linalg.qr(rng.normal(size=(D,5)))[0] for _ in range(2)])
        else:
            u=G@np.linalg.qr(rng.normal(size=(10,10)))[0];U=np.stack([u[:,:5],u[:,5:]])
        route=atom_routes(V,projector(U))
        for it in range(50):
            cov=[(V*(w*(route==j))[:,None]).T@V for j in range(2)]
            if overlap: U=np.stack([topframe(c,5) for c in cov])
            else:
                Q=topframe(G.T@(cov[0]-cov[1])@G,10);U=np.stack([G@Q[:,:5],G@Q[:,5:]])
            nr=atom_routes(V,projector(U))
            if np.array_equal(nr,route):break
            route=nr
        val=np.sum(w*np.sum((np.einsum('kd,kde->ke',V,projector(U)[route]))*V,axis=1))
        if best is None or val>best[0]:best=(val,U,route)
    return best[1:]

def fit_signed(atoms,actions,selected,U,routes,overlap):
    """Alternate signed least-squares frame optimization and per-action routing.
    Routes are frozen after dev. One route per selected component per action.
    """
    routes=np.tile(routes,(A,1));F=atoms*selected[actions,:,None,None];target=F.sum(1);denom=float(np.sum(target**2))
    def groups():return np.stack([np.einsum('nk,nkij->nij',routes[actions]==j,F) for j in range(2)])
    def getU(param):
        if overlap:return torch.linalg.qr(param)[0]
        q=torch.linalg.qr(param)[0];return torch.stack([q[:,:5],q[:,5:]])
    history=[]
    for outer in range(5):
        g=groups();param=torch.nn.Parameter(torch.tensor(U if overlap else np.concatenate(U,axis=1),dtype=torch.float64));opt=torch.optim.Adam([param],lr=.025)
        gt=torch.tensor(g,dtype=torch.float64);tt=torch.tensor(target,dtype=torch.float64)
        best=None
        for i in range(81):
            Q=getU(param);P=Q@Q.transpose(-1,-2);loss=((gt@P[:,None]).sum(0)-tt).square().sum()/denom
            if best is None or float(loss.detach())<best[0]:best=(float(loss.detach()),Q.detach().numpy().copy())
            if i<80:opt.zero_grad();loss.backward();opt.step()
        U=best[1];P=projector(U)
        for a in range(A):
            ff=F[actions==a];r=(g[:,actions==a]@P[:,None]).sum(0)-target[actions==a]
            for _ in range(3):
                changed=0
                for c in np.flatnonzero(selected[a]):
                    j=routes[a,c];delta=ff[:,c]@(P[1-j]-P[j]);cost=2*np.sum(r*delta)+np.sum(delta**2)
                    if cost < -1e-12:routes[a,c]=1-j;r+=delta;changed+=1
                if not changed:break
        g=groups();history.append(float(np.sum(((g@P[:,None]).sum(0)-target)**2)/denom))
    return U,routes,history

def chart_matrix(V,U,route,action):
    # component row read vectors projected into assigned chart, each component uses five coordinates
    P=projector(U);return np.einsum('kd,nkde->nke',V,P[route[action]])

