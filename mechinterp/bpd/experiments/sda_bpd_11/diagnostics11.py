"""Separate fresh development diagnostics, not the primary campaign.
Pinned single-core stage timing, same-stream forks after first accepted
post-shift migration. 8 roots/dimension; 64 candidate null permutations;
exact support count, <=5% relative discarded energy, distinct new support.
If no eligible proposal or no match retain root and do not score a fork.
Future 256 writes + clean queries shared across branches, no further routing.
"""
import pilot11 as p
import os, json, time, statistics as st
import numpy as np

def mask_support(route):
 g=np.sort(route.reshape(-1,4),axis=1);return g[np.argsort(g[:,0])]

def migrate(old,new,B):
 d=len(old);inv=np.empty(d,np.int32);inv[old]=np.arange(d);idx=inv[new].reshape(-1,4)
 a=idx[:,:,None];b=idx[:,None,:];mask=a//4==b//4
 out=np.where(mask,B[a,b%4],0.).reshape(d,4);kept=np.sum(out*out);energy=np.sum(B*B)
 return np.ascontiguousarray(out),int(mask.sum()),float(max(0.,energy-kept))

def fork(d,root):
 g=2;p0,p2,X,Y,TX,TY=p.stream(d,root,g);n=len(X);ep=n//8;L=p.libs[64]
 rng=np.random.default_rng(np.random.SeedSequence([0x11a9,d,root,g]));q,B,U,V=p.state(d,4,2,p.route(rng,d),rng);seed=int(rng.integers(1,2**32-1,dtype=np.uint32));h=L.create_router11(d,12,32,0,seed,1,1,1,1);assert h
 work=np.empty(d+4);losses=np.empty(n);row=dict(d=d,root=root,status='no_accepted_postshift_proposal')
 try:
  for start in range(0,n,ep):
   L.train_epoch(h,d,4,2,ep,*(p.ptr(a) for a in (q,B,U,V,X[start:],Y[start:])),.8,p.ptr(work),p.ptr(losses[start:]));L.take_edge_samples11(h)
   if start+ep==n:break
   old=q.copy();prior=B.copy();o=np.empty(14);L.regroup_router(h,p.ptr(q),p.ptr(B),1,p.ptr(o))
   if start+ep<=n//2 or not o[0]:continue
   inf=q.copy();target,count,lost=migrate(old,inf,prior)
   assert np.max(np.abs(target-B))<1e-12 and count==int(o[9]) and abs(lost-o[1])<1e-8
   rr=np.random.default_rng(np.random.SeedSequence([0x11d0,d,root]));support=mask_support(inf);best=None;eligible=0;min_gap=None
   for j in range(64):
    mapping=np.empty(d,np.uint16)
    for a in old.reshape(-1,4):mapping[a]=rr.permutation(a)
    cand=mapping[inf]
    if np.array_equal(mask_support(cand),support):continue
    b,c,l=migrate(old,cand,prior);assert c==count
    gap=abs(l-lost);min_gap=gap if min_gap is None else min(min_gap,gap)
    if gap<=.05*lost+1e-12:
     eligible+=1
     if best is None or gap<best[0]:best=(gap,cand,b,l)
   row.update(status='unmatched' if best is None else 'matched',after=start+ep,support_count=count,informed_lost=lost,min_gap=min_gap,eligible=eligible,informative_route=inf.tolist())
   if best is None:return row
   gap,cand,b,l=best;row.update(null_lost=l,dose_gap=gap,null_route=cand.tolist());horizon=min(256,n-start-ep);a=start+ep
   def score(route,block):
    s=[route.copy(),block.copy(),U.copy(),V.copy()];w=np.empty(d+4);ls=np.empty(horizon)
    L.train_epoch(None,d,4,2,horizon,*(p.ptr(z) for z in (*s,X[a:],Y[a:])),.8,p.ptr(w),p.ptr(ls))
    y=p.read(s,TX);test=np.sum((y-TY)**2,axis=1)
    return {'mse':float(test.mean()),'test_losses':test.tolist(),'write_losses':ls.tolist()}
   row.update(informed=score(inf,target),null=score(cand,b),hold=score(old,prior));return row
  return row
 finally:L.destroy_router(h)

def main():
 os.sched_setaffinity(0,{min(os.sched_getaffinity(0))});profile=[]
 for d in p.DIMS:
  for rep in range(3):
   root=900+rep;data=p.stream(d,root,2)
   for name in (('legacy','full','edge4') if rep%2==0 else ('edge4','full','legacy')):
    z=p.arm11(d,root,2,name,data,profile=True);profile.append(dict(d=d,root=root,arm=name,train_ms=z['train_ms'],regroup_ms=z['regroup_ms'],stage_ms=z['stage_ms'],mse=z['mse']))
  print('profile',d,flush=True)
 rows=[]
 for d in p.DIMS:
  for root in range(920,928):rows.append(fork(d,root))
  print('forks',d,flush=True)
 (p.H/'DIAGNOSTICS.json').write_text(json.dumps(dict(affinity=sorted(os.sched_getaffinity(0)),profile=profile,forks=rows),separators=(',',':'))+'\n')
if __name__=='__main__':main()
