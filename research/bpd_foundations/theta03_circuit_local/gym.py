"""Local injection-weight compiler; CPU smoke or leased RTX 3050 development.
No checkpoint downloads or confirmation mode. Each model root has its own support bank.
"""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key]='2'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import argparse, hashlib, itertools, json, math, multiprocessing as mp, subprocess, sys, time
from concurrent.futures import ProcessPoolExecutor, TimeoutError
from pathlib import Path
import numpy as np
import psutil
import torch
from torch import nn
from torch.nn import functional as F
from torch.func import functional_call

NS='BPD-THETA-03-circuit-local-new'
KEY='core.inj_proj.weight'
ARMS=('pca','tinylora','random','direct','bpd_sparse','linear','uniform','gradient','bpd','shuffled','wrong_task','dense')
CONTROLS=('pca','tinylora','uniform','gradient','shuffled','linear','direct','bpd_sparse','random','wrong_task')

def seed(s): return int.from_bytes(hashlib.sha256(s.encode()).digest()[:4],'little') & 0x7fffffff

def digest(a): return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def save(path,obj):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n'); tmp.replace(path)

def configure(s,threads=2):
    torch.set_num_threads(threads); torch.manual_seed(s); torch.use_deterministic_algorithms(True)

class RMSNorm(nn.Module):
    def __init__(self,d):
        super().__init__(); self.weight=nn.Parameter(torch.ones(d))
    def forward(self,x): return x*torch.rsqrt(x.square().mean(-1,keepdim=True)+1e-5)*self.weight

class Core(nn.Module):
    def __init__(self,d):
        super().__init__(); self.d=d; self.norm1=RMSNorm(d); self.norm2=RMSNorm(d)
        self.qkv_proj=nn.Linear(d,3*d,bias=False); self.o_proj=nn.Linear(d,d,bias=False)
        self.mlp_up=nn.Linear(d,2*d,bias=False); self.mlp_gate=nn.Linear(d,2*d,bias=False)
        self.mlp_down=nn.Linear(2*d,d,bias=False); self.inj_proj=nn.Linear(d,d,bias=False)
    def forward(self,h,x):
        b,s,d=h.shape; u=self.norm1(h+self.inj_proj(x)); q,k,v=self.qkv_proj(u).chunk(3,-1)
        q,k,v=[a.reshape(b,s,4,d//4).transpose(1,2) for a in (q,k,v)]
        a=((q@k.transpose(-2,-1))/math.sqrt(d//4)).softmax(-1)@v
        h=h+self.o_proj(a.transpose(1,2).contiguous().reshape(b,s,d)); m=self.norm2(h)
        return h+self.mlp_down(F.silu(self.mlp_gate(m))*self.mlp_up(m))

class Model(nn.Module):
    def __init__(self,d):
        super().__init__(); self.prelude_embed=nn.Embedding(5,d); self.prelude_pos=nn.Parameter(torch.randn(1,16,d)*.02)
        self.prelude_norm=RMSNorm(d); self.core=Core(d); self.coda_norm=RMSNorm(d); self.coda_head=nn.Linear(d,4)
    def forward(self,x,steps=4,trace=False):
        x=self.prelude_norm(self.prelude_embed(x)+self.prelude_pos); h=x; hs=[h]
        for _ in range(steps): h=self.core(h,x); hs.append(h)
        y=self.coda_head(self.coda_norm(h)); return (y,hs) if trace else y

def boards():
    rows=list(itertools.permutations(range(4))); out=[]
    for a,b,c,d in itertools.product(rows,repeat=4):
        if any(len(set(col))!=4 for col in zip(a,b,c,d)): continue
        if any(len(set(x+y))!=4 for x,y in ((a[:2],b[:2]),(a[2:],b[2:]),(c[:2],d[:2]),(c[2:],d[2:]))): continue
        out.append(a+b+c+d)
    return np.array(out,dtype=np.int64)

def datasets(rid,small=False):
    rng=np.random.default_rng(seed(rid+':data')); bs=boards(); order=rng.permutation(len(bs)); splits={}
    sizes=(120,48,40,40,40); pos=0
    for name,n,blanks,repeat in zip(('train','donor','adapt','clean','repair'),sizes,(5,8,8,5,8),(4,1,1,1,1)):
        idx=order[pos:pos+n]; pos+=n; xx=[]; yy=[]
        if small: idx=idx[:16 if name in ('train','donor') else 8]; repeat=1
        for i in idx:
            for _ in range(repeat):
                for _ in range(2000):
                    known=np.sort(rng.choice(16,16-blanks,replace=False)); y=bs[i]; x=np.full(16,4,dtype=np.int64); x[known]=y[known]
                    if int((bs[:,known]==y[known]).all(1).sum())==1: break
                else: raise RuntimeError('unique puzzle generation failed')
                xx.append(x); yy.append(y)
        splits[name]=(np.stack(xx),np.stack(yy))
    for a,b in itertools.combinations(splits,2):
        if set(map(tuple,splits[a][1])) & set(map(tuple,splits[b][1])): raise RuntimeError('solution leakage')
    return splits

def loss(y,t): return F.cross_entropy(y.reshape(-1,4),t.reshape(-1))
def exact(y,t): return (y.argmax(-1)==t).all(-1)
def patch(m,w,x,delta,trace=False,steps=4): return functional_call(m,{KEY:w+delta.reshape_as(w)},(x,),{'steps':steps,'trace':trace})
def tensor_pairs(data,device): return {k:tuple(torch.as_tensor(v,device=device) for v in vs) for k,vs in data.items()}
def normalize(v):
    n=v.norm()
    if not torch.isfinite(n) or n<=1e-10: raise ValueError('zero/nonfinite direction')
    return v/n

def prepare(job):
    rid,cfg=job; t=time.monotonic(); configure(seed(rid)); data=datasets(rid,cfg['smoke']); ds=tensor_pairs(data,'cpu'); m=Model(cfg['d']); opt=torch.optim.AdamW(m.parameters(),lr=.003); x,y=ds['train']; g=torch.Generator().manual_seed(seed(rid+':train'))
    for _ in range(cfg['epochs']):
        for idx in torch.randperm(len(x),generator=g).split(32):
            opt.zero_grad(); loss(m(x[idx]),y[idx]).backward(); opt.step()
    for p in m.parameters(): p.requires_grad_(False)
    w=dict(m.named_parameters())[KEY].detach(); radius=.01*w.norm(); x,y=ds['donor']; cut=cfg['donors']+1; xa,ya=x[cut:],y[cut:]; x,y=x[:cut],y[:cut]; base=exact(m(xa),ya); deltas=[]; q=[]; grads=[]; wrong=[]
    # Donor and scoring support are disjoint solution sets. Query labels are never used here.
    for i in range(cfg['donors']):
        ids=torch.tensor([i%len(x),(i+1)%len(x)]); v=torch.zeros_like(w,requires_grad=True); o=torch.optim.SGD([v],lr=.05)
        for step in range(4):
            o.zero_grad(); loss(patch(m,w,x[ids],v),y[ids]).backward(); o.step()
            if step in (0,3):
                d=normalize(v.detach().flatten())
                for sign in (1,-1):
                    direction=d*sign; after=exact(patch(m,w,xa,radius*direction),ya)
                    q.append(max(0.,float((after & ~base).float().mean()-(base & ~after).float().mean())))
                    deltas.append(direction); grads.append(float(v.grad.norm()))
        v=torch.zeros_like(w,requires_grad=True); wrongloss=loss(patch(m,w,x[ids],v),(y[ids]+1)%4); wg,=torch.autograd.grad(wrongloss,v); wrong.append(normalize(-wg.flatten()))
    bank=torch.stack(deltas); _,s,V=torch.linalg.svd(bank,full_matrices=False); k,mr=cfg['k'],cfg['m']
    if int((s>s[0]*1e-6).sum())<k+mr: raise ValueError('donor rank deficient')
    B=V[:k].T.contiguous(); U=V[k:k+mr].T.contiguous(); wrongbank=torch.stack(wrong); _,sw,Vw=torch.linalg.svd(wrongbank,full_matrices=False)
    if int((sw>sw[0]*1e-6).sum())<k: raise ValueError('wrong-task rank deficient')
    # Sparse ranking uses the same fit-only adaptation support, never query.
    v=torch.zeros_like(w,requires_grad=True); gg,=torch.autograd.grad(loss(patch(m,w,xa,v),ya),v); flat=gg.flatten(); candidates=flat.abs().topk(min(4*k,flat.numel())).indices; scores=[]
    for j in candidates:
        dd=torch.zeros_like(flat); dd[j]=-radius*flat[j].sign(); after=exact(patch(m,w,xa,dd),ya); scores.append(float(after.float().mean()-base.float().mean()))
    order=torch.argsort(torch.tensor(scores),descending=True,stable=True); sparse=candidates[order[:k]]
    return {'rid':rid,'state':{a:b.detach().numpy() for a,b in m.state_dict().items()},'data':data,'B':B.numpy(),'U':U.numpy(),'bank':bank.numpy(),'q':q,'g':grads,'wrong':Vw[:k].T.contiguous().numpy(),'direct':candidates[:k].numpy(),'sparse':sparse.numpy(),'singular':s.numpy(),'prep_s':time.monotonic()-t,'hashes':{a:[digest(x),digest(y)] for a,(x,y) in data.items()}}

def match(fn,z,w,radius):
    d=normalize(z.detach()); lo=0.; hi=1.
    def dose(t): return float(fn(d*t).detach().norm())
    for _ in range(20):
        if dose(hi)>=1.: break
        hi*=2
    else: raise ValueError('unbracketed latent ray')
    for _ in range(40):
        mid=(lo+hi)/2
        if dose(mid)<1.: lo=mid
        else: hi=mid
    delta=radius*fn(d*((lo+hi)/2)).detach(); actual=((w+delta.reshape_as(w))-w).norm()/w.norm()
    if not torch.isfinite(actual) or abs(float(actual)-.01)>1e-5: raise ValueError('actual dose failed')
    return delta,float(actual)

def evaluate(p,cfg,guard,partial):
    t=time.monotonic(); dev=cfg['device']; configure(seed(p['rid']+':consumer')); m=Model(cfg['d']).to(dev); m.load_state_dict({k:torch.as_tensor(v,device=dev) for k,v in p['state'].items()}); m.eval()
    for v in m.parameters(): v.requires_grad_(False)
    w=dict(m.named_parameters())[KEY]; radius=.01*w.norm(); data=tensor_pairs(p['data'],dev); x,y=data['adapt']; B,U,bank=[torch.as_tensor(p[k],device=dev) for k in ('B','U','bank')]; k=cfg['k']; n=w.numel(); g=torch.Generator(device=dev).manual_seed(seed(p['rid']+':controls')); out={}; bases={}; traj={}
    cpu_error=0.
    if dev=='cuda':
        ref=Model(cfg['d']); ref.load_state_dict({a:torch.from_numpy(b) for a,b in p['state'].items()}); ref.eval()
        with torch.no_grad():
            ry,rh=ref(x[:4].cpu(),trace=True); gy,gh=m(x[:4],trace=True); cpu_error=max(float((a-b.cpu()).abs().max()) for a,b in zip([ry]+rh,[gy]+gh))
        if cpu_error>1e-4: raise RuntimeError('CPU/CUDA forward parity failed')
    with torch.no_grad():
        for s in ('clean','repair'):
            xx,yy=data[s]; logits,hs=m(xx,trace=True); check,js=patch(m,w,xx,torch.zeros_like(w),trace=True)
            if not torch.equal(logits,check) or any(not torch.equal(a,b) for a,b in zip(hs,js)): raise RuntimeError('anchor parity')
            bases[s]=exact(logits,yy); traj[s]=(hs,logits)
    q=torch.tensor(p['q'],device=dev); q=(1+q/(q.mean()+1e-8)).clamp(max=3); q=q/q.mean(); grad=torch.tensor(p['g'],device=dev); grad=(1+grad/(grad.mean()+1e-8)).clamp(max=3); grad=grad/grad.mean()
    for arm in ARMS:
        guard(); start=time.monotonic(); fit=0.; A=None; mat=B
        if arm=='random': mat=torch.linalg.qr(torch.randn(n,k,device=dev,generator=g)).Q
        if arm=='tinylora':
            a=torch.randn(w.shape[0],k,device=dev,generator=g); b=torch.randn(w.shape[1],k,device=dev,generator=g); mat=torch.stack([normalize(torch.outer(a[:,i],b[:,i]).flatten()) for i in range(k)],1)
        if arm in ('direct','bpd_sparse'):
            idx=torch.as_tensor(p['direct' if arm=='direct' else 'sparse'],device=dev); mat=F.one_hot(idx,n).T.to(w.dtype)
        if arm=='wrong_task': mat=torch.as_tensor(p['wrong'],device=dev)
        if arm in ('linear','uniform','gradient','bpd','shuffled'):
            # Identical nonzero initialization avoids the square map's zero gradient in A.
            local=torch.Generator(device=dev).manual_seed(seed(p['rid']+':decoder')); A=(torch.randn(cfg['m'],k,device=dev,generator=local)*.05).requires_grad_(); opt=torch.optim.Adam([A],lr=.03); zbank=bank@B; weights={'gradient':grad,'bpd':q,'shuffled':q[torch.randperm(len(q),device=dev,generator=local)]}.get(arm,torch.ones_like(q))
            for _ in range(cfg['decoder_steps']):
                opt.zero_grad(); h=zbank@A.T; pred=zbank@B.T+(h if arm=='linear' else h.tanh().square())@U.T; ((pred-bank).square().sum(1)*weights).mean().backward(); opt.step(); guard()
            A=A.detach(); fit=time.monotonic()-start
        if arm=='dense': fn=lambda z:z; dim=n
        elif A is not None: fn=lambda z: B@z+U@((A@z) if arm=='linear' else (A@z).tanh().square()); dim=k
        else: fn=lambda z:mat@z; dim=k
        z=torch.zeros(dim,device=dev,requires_grad=True); opt=torch.optim.Adam([z],lr=.05); status='ok'; dose=0.
        try:
            for _ in range(cfg['steps']):
                opt.zero_grad(); loss(patch(m,w,x,radius*fn(z)),y).backward(); opt.step(); guard()
            delta,dose=match(fn,z,w,radius)
        except ValueError as exc: status=str(exc); delta=torch.zeros_like(w).flatten()
        record={'status':status,'dose':dose,'fit_s':fit,'seconds':time.monotonic()-start,'coordinates':dim,'decoder_bytes':0 if arm=='dense' else (mat.numel() if A is None else B.numel()+U.numel()+A.numel())*4}
        with torch.no_grad():
            for s in ('clean','repair'):
                xx,yy=data[s]; logits,hs=patch(m,w,xx,delta,trace=True); a=exact(logits,yy); b=bases[s]; record[s]={'base':b.tolist(),'after':a.tolist(),'acc':float(a.float().mean()),'recovery':int((~b&a).sum()),'corruption':int((b&~a).sum()),'n':len(a),'drift':[float((j-h).norm()/(h.norm()+1e-8)) for j,h in zip(hs,traj[s][0])], 'logit_drift':float((logits-traj[s][1]).norm()/(traj[s][1].norm()+1e-8))}
        if any(not torch.equal(v.detach().cpu(),torch.from_numpy(p['state'][name])) for name,v in m.state_dict().items()): raise RuntimeError('base mutated')
        out[arm]=record; save(partial,{'rid':p['rid'],'arms':out}); guard()
    return {'rid':p['rid'],'hashes':p['hashes'],'base_hashes':{a:digest(b) for a,b in p['state'].items()},'donor_singular':p['singular'].tolist(),'bpd_weights':q.tolist(),'prep_s':p['prep_s'],'consumer_s':time.monotonic()-t,'cpu_cuda_max_abs':cpu_error,'base_clean':float(bases['clean'].float().mean()),'base_repair':float(bases['repair'].float().mean()),'arms':out}

class Guard:
    def __init__(self,cfg,out):
        self.cfg=cfg; self.out=out; self.start=time.monotonic(); self.last=0.; self.parent=psutil.Process(); self.base=self.parent.memory_info().rss; self.peak=0
        if cfg['device']=='cuda':
            from research.bpd_foundations.theta02_functional.hardware import verify_vramorama_lease,enforce_vram_budget
            l=verify_vramorama_lease(min_mib=3072); assert any(x.get('id')==l['lease_id'] and x.get('vram_mib')==3072 for x in l['ledger']['leases'])
            if '3050' not in torch.cuda.get_device_name(0): raise RuntimeError('requires RTX 3050')
            enforce_vram_budget(3.0); torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    def __call__(self):
        now=time.monotonic()
        if now-self.start>self.cfg['seconds']: raise RuntimeError('session cutoff')
        if now-self.last<.5: return
        self.last=now; rss=self.parent.memory_info().rss
        for child in self.parent.children(recursive=True):
            try: rss+=child.memory_info().rss
            except psutil.NoSuchProcess: pass
        self.peak=max(rss,self.peak)
        if rss-self.base>6000000000 or psutil.virtual_memory().available<2*1024**3: raise RuntimeError('host RAM limit')
        row={'elapsed_s':now-self.start,'tree_rss':rss,'available':psutil.virtual_memory().available}
        if self.cfg['device']=='cuda':
            torch.cuda.synchronize(); cooling=False
            while True:
                a=subprocess.check_output(['nvidia-smi','--query-gpu=name,temperature.gpu,memory.used','--format=csv,noheader,nounits'],text=True,timeout=10).splitlines(); a=[s for s in a if '3050' in s]
                if len(a)!=1: raise RuntimeError('ambiguous GPU telemetry')
                _,temp,used=a[0].split(','); temp=float(temp); used=float(used); row.update(temp_c=temp,used_mib=used)
                with (self.out/'telemetry.jsonl').open('a') as f: f.write(json.dumps(row)+'\n')
                if temp>=84.5 or used>3379: raise RuntimeError('GPU safety stop')
                if temp<=(71 if cooling else 76): break
                cooling=True
                if time.monotonic()-self.start>self.cfg['seconds']: raise RuntimeError('cooldown cutoff')
                time.sleep(3)
            time.sleep(.18)
        else:
            with (self.out/'telemetry.jsonl').open('a') as f: f.write(json.dumps(row)+'\n')

def run(cfg,out):
    out=Path(out); out.mkdir(parents=True,exist_ok=False); save(out/'config.json',cfg); guard=Guard(cfg,out); rows={}; selected=None
    roster={s:[f'{NS}:{"engineering" if cfg["smoke"] else "development"}:{s}:{i:03d}' for i in range(cfg['roots'])] for s in ('fit','dev')}
    assert len({seed(r) for rs in roster.values() for r in rs})==2*cfg['roots']; save(out/'roster.json',roster)
    pool=ProcessPoolExecutor(max_workers=cfg['workers'],mp_context=mp.get_context('spawn')); pending=[]
    try:
        for split in ('fit','dev'):
            if split=='dev' and not cfg['smoke']:
                if len(rows['fit'])!=cfg['roots'] or np.median([r['base_clean'] for r in rows['fit']])<.5 or not .05<=np.median([r['base_repair'] for r in rows['fit']])<=.8:
                    save(out/'blocked.json',{'reason':'fit-only fidelity/headroom gate'}); break
            rows[split]=[]; it=iter(roster[split]); pending=[pool.submit(prepare,(r,cfg)) for r in itertools.islice(it,2)]
            while pending:
                guard()
                try: p=pending[0].result(timeout=1)
                except TimeoutError: continue
                pending.pop(0); nxt=next(it,None)
                if nxt is not None: pending.append(pool.submit(prepare,(nxt,cfg)))
                partial=out/(p['rid'].replace(':','_')+'.partial.json'); r=evaluate(p,cfg,guard,partial); save(out/(p['rid'].replace(':','_')+'.json'),r); partial.unlink(); rows[split].append(r)
            if split=='fit':
                selected=max(CONTROLS,key=lambda a:sum(r['arms'][a]['repair']['acc'] for r in rows[split])); save(out/'fit_lock.json',{'comparator':selected,'roots':roster['fit'],'source_sha256':digest(np.frombuffer(Path(__file__).read_bytes(),dtype=np.uint8))})
        result={'evidence':'engineering_only' if cfg['smoke'] else 'development_only','confirmation_authorized':False,'comparator':selected,'counts':{s:len(r) for s,r in rows.items()},'peak_tree_rss':guard.peak,'wall_s':time.monotonic()-guard.start}
        if rows.get('dev'):
            eff=[r['arms']['bpd']['repair']['acc']-r['arms'][selected]['repair']['acc'] for r in rows['dev']]; result['effects']=eff; result['mean_pp']=100*float(np.mean(eff)); result['arm_mean']={a:float(np.mean([r['arms'][a]['repair']['acc'] for r in rows['dev']])) for a in ARMS}; result['sham_calibration']='not_run'; result['evalmath']='pending independent calibration and preflight'; result['scientific_units']=0 if cfg['smoke'] else len(eff)
        save(out/'summary.json',result); print(json.dumps(result,sort_keys=True))
    except BaseException as exc:
        save(out/'failed.json',{'type':type(exc).__name__,'message':str(exc),'completed':{s:len(r) for s,r in rows.items()}}); raise
    finally:
        for f in pending: f.cancel()
        for proc in list(getattr(pool,'_processes',{}).values()):
            if proc.is_alive(): proc.terminate()
        pool.shutdown(wait=True,cancel_futures=True)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--out',required=True); ap.add_argument('--smoke',action='store_true'); ap.add_argument('--device',choices=('cpu','cuda'),default='cpu'); ap.add_argument('--workers',type=int,choices=(1,2),default=2); a=ap.parse_args()
    if not a.smoke and a.device!='cuda': ap.error('development requires leased 3050; use --smoke for CPU engineering')
    cfg=dict(smoke=a.smoke,device=a.device,workers=a.workers,roots=1 if a.smoke else 12,d=12 if a.smoke else 48,k=4 if a.smoke else 16,m=2 if a.smoke else 8,epochs=2 if a.smoke else 110,donors=8 if a.smoke else 32,decoder_steps=3 if a.smoke else 50,steps=2 if a.smoke else 10,seconds=300 if a.smoke else 19800)
    run(cfg,a.out)

if __name__=='__main__': main()
