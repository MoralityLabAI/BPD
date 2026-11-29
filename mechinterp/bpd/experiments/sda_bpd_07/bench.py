"""SDA-BPD-07 development only; native FP64 read and online SGD pilot.
Build native.so with OpenBLAS + OpenMP, see README. Run python bench.py.
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import ctypes as ct
import hashlib
import json
import pathlib
import platform
import resource
import statistics
import subprocess
import sys
import time
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
lib = ct.CDLL(str(HERE / "native.so"))
I, P, D = ct.c_int, ct.c_void_p, ct.c_double
for name, args in {
    "threads": [I], "packed": [I,I,I,I,P,P,P,P,P,P],
    "dense": [I,I,P,P,P], "update": [I,I,I,P,P,P,P,P,P,D,I,P],
    "dense_update": [I,P,P,P,D,P],
    "train_packed": [I,I,I,I,P,P,P,P,P,P,D,I,P,P],
    "train_dense": [I,I,P,P,P,D,P,P],
}.items():
    fun = getattr(lib, name)
    fun.argtypes = args
    fun.restype = D if name in ("update", "dense_update") else None


def ptr(a):
    assert a.flags.c_contiguous
    return a.ctypes.data


def route(rng, d):
    return rng.permutation(d).astype(np.uint16)


def unit(x):
    return np.ascontiguousarray(x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-15))


def state(d, b, r, p, rng, random=False):
    B = rng.normal(size=(d,b)) / np.sqrt(b) if random else np.zeros((d,b))
    U = rng.normal(size=(r,d)) / np.sqrt(d) if random else np.zeros((r,d))
    V = unit(rng.normal(size=(r,d))) if r else np.empty((0,d))
    return (p, B, U, V)


def materialize(s):
    p,B,U,V = s
    d,b = B.shape
    A = U.T @ V
    for h in range(0,d,b):
        g = p[h:h+b]
        A[np.ix_(g,g)] += B[h:h+b]
    return np.ascontiguousarray(A)


def read(s, X, Y):
    p,B,U,V = s
    d,b = B.shape
    lib.packed(d,b,U.shape[0],len(X),ptr(p),ptr(B),ptr(U),ptr(V),ptr(X),ptr(Y))


def dense_read(A, X, Y):
    lib.dense(A.shape[0],len(X),ptr(A),ptr(X),ptr(Y))


def bytes_state(s):
    return sum(x.nbytes for x in s)


def timed(fn, loops):
    t = time.perf_counter_ns()
    for _ in range(loops):
        fn()
    return (time.perf_counter_ns()-t)/loops/1e3


def read_bench():
    rows=[]
    for d in (32,64,128,256,512,1024):
        rng=np.random.default_rng(7021+d)
        s=state(d,4,2,route(rng,d),rng,True)
        A=materialize(s)
        for batch in (1,8,64):
            X=unit(rng.normal(size=(batch,d))); Y=np.empty_like(X); Z=np.empty_like(X)
            for threads in (1,4):
                lib.threads(threads)
                p,B,U,V=s
                args=(d,4,2,batch,ptr(p),ptr(B),ptr(U),ptr(V),ptr(X),ptr(Y))
                dense_args=(d,batch,ptr(A),ptr(X),ptr(Z))
                fp=lambda:lib.packed(*args); fd=lambda:lib.dense(*dense_args)
                fp(); fd(); parity=float(np.max(np.abs(Y-Z)))
                assert parity<1e-10
                for _ in range(16): fp(); fd()
                loops=max(12,min(1024,4000000//(d*d*batch)))
                # Alternate order; timing includes identical ctypes boundary.
                a=[]; b=[]
                for rep in range(5):
                    if rep%2: b.append(timed(fd,loops)); a.append(timed(fp,loops))
                    else: a.append(timed(fp,loops)); b.append(timed(fd,loops))
                rows.append(dict(d=d,batch=batch,threads=threads,loops=loops,parity=parity,
                    packed_bytes=bytes_state(s),dense_bytes=A.nbytes,packed_us=a,dense_us=b,
                    packed_median_us=statistics.median(a),dense_median_us=statistics.median(b)))
    return rows


def cold_bench():
    lib.threads(1); rows=[]; flush=np.ones(64*1024*1024//8)
    for d in (256,1024):
        rng=np.random.default_rng(397+d); s=state(d,4,2,route(rng,d),rng,True); A=materialize(s)
        X=unit(rng.normal(size=(1,d))); Y=np.empty_like(X)
        p,B,U,V=s
        a=(d,4,2,1,ptr(p),ptr(B),ptr(U),ptr(V),ptr(X),ptr(Y)); b=(d,1,ptr(A),ptr(X),ptr(Y))
        t={"packed":[],"dense":[]}; checksum=0.
        for k in range(7):
            for name,fn,args in (("packed",lib.packed,a),("dense",lib.dense,b)) if k%2==0 else (("dense",lib.dense,b),("packed",lib.packed,a)):
                checksum+=float(flush.sum())
                start=time.perf_counter_ns(); fn(*args); t[name].append((time.perf_counter_ns()-start)/1e3)
        rows.append(dict(d=d,times_us=t,checksum=checksum,note="64 MiB sequential read before call; cache eviction not hardware verified"))
    return rows


def rss_now():
    return int(pathlib.Path("/proc/self/statm").read_text().split()[1])*os.sysconf("SC_PAGE_SIZE")


def rss_child(kind,d,copies):
    lib.threads(1); rng=np.random.default_rng(9); before=rss_now(); peak_before=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if kind=="dense": a=[np.full((d,d),.01) for _ in range(copies)]; payload=sum(x.nbytes for x in a); checksum=sum(float(x.sum()) for x in a)
    else:
        a=[state(d,4,2,route(rng,d),rng,True) for _ in range(copies)]
        payload=sum(bytes_state(x) for x in a); checksum=sum(float(x[1].sum()) for x in a)
    return dict(kind=kind,d=d,copies=copies,before_rss=before,after_rss=rss_now(),payload_bytes=payload,
        peak_before_kib=peak_before,peak_after_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,checksum=checksum)


def rss_bench():
    return [json.loads(subprocess.check_output([sys.executable,str(__file__),"rss",kind,str(d),"32"],text=True))
            for d in (256,1024) for kind in ("packed","dense")]


def teacher(rng,d,p,kind):
    B=materialize(state(d,4,0,p,rng,True)); B*=np.sqrt(d)/np.linalg.norm(B)
    if kind=="local": return B
    if kind in ("rank2","moving"):
        U=unit(rng.normal(size=(2,d))); V=unit(rng.normal(size=(2,d))); C=U.T@V
    elif kind=="overlap": C=materialize(state(d,4,0,route(rng,d),rng,True))
    elif kind=="permutation":
        C=np.zeros((d,d)); C[np.arange(d),rng.permutation(d)]=rng.choice([-1.,1.],d)
        return C
    else: raise ValueError(kind)
    C*=np.sqrt(d)/np.linalg.norm(C); A=.6*B+.8*C
    return np.ascontiguousarray(A*np.sqrt(d)/np.linalg.norm(A))


def gradient_smoke():
    rng=np.random.default_rng(891); d=8; p=route(rng,d); s=state(d,4,2,p,rng,True)
    x=unit(rng.normal(size=d)); y=unit(rng.normal(size=d)); A=materialize(s); e=y-A@x
    B,U,V=s[1:]; z=V@x; g=U@e
    db=np.zeros_like(B)
    for h in range(0,d,4):
        q=p[h:h+4]; db[h:h+4]=np.outer(e[q],x[q])
    du=np.outer(z,e); dv=np.outer(g,x)
    rate=.3/max(1.,np.sqrt(np.sum(db*db)+np.sum(du*du)+np.sum(dv*dv)))
    exp=[B+rate*db,U+rate*du,V+rate*dv]; work=np.empty(d+4)
    loss=lib.update(d,4,2,ptr(p),ptr(B),ptr(U),ptr(V),ptr(x),ptr(y),.3,0,ptr(work))
    delta=max(float(np.max(np.abs(a-b))) for a,b in zip(exp,(B,U,V)))
    assert delta<1e-12 and abs(loss-np.dot(e,e))<1e-12
    return dict(max_parameter_error=delta,loss_error=abs(loss-np.dot(e,e)))


def online():
    # Frozen development protocol: 64 new roots, 5 nested regimes, 7 arms.
    # Same 1024 writes, same clean evaluation keys per arm; 10% corrupted writes.
    # Known original teacher route vs shuffled route; shift changes target and
    # route after write 512, learner route frozen. Dense teacher only generator.
    # Main descriptive contrast hybrid vs equal-word block8, pooled regimes.
    # No physical sham calibration, confirmation or native LM claim.
    lib.threads(1); d=64; n=1024; q=64; lr=.8; roots=[]
    kinds=("local","rank2","overlap","permutation","moving")
    arms=("dense","block4","block8","hybrid","frozen_v","random_route","rank2_only")
    for root in range(64):
        regimes={}
        for j,kind in enumerate(kinds):
            rng=np.random.default_rng(np.random.SeedSequence([0x5a1707,root,j])); p=route(rng,d)
            A=teacher(rng,d,p,kind); Z=teacher(rng,d,route(rng,d),kind) if kind=="moving" else A
            X=unit(rng.normal(size=(n,d))); Y=np.ascontiguousarray(X@A.T); Y[512:]=X[512:]@Z.T
            corrupt=rng.random(n)<.10; Y[corrupt]=unit(rng.normal(size=(int(corrupt.sum()),d)))
            TX=unit(rng.normal(size=(q,d))); TY=TX@Z.T; res={}
            for arm in arms:
                rr=np.random.default_rng(np.random.SeedSequence([0x7d07,root,j])); out=np.empty_like(TY); losses=np.empty(n)
                if arm=="dense":
                    W=np.zeros((d,d)); work=np.empty(d); t=time.perf_counter_ns(); lib.train_dense(d,n,ptr(W),ptr(X),ptr(Y),lr,ptr(work),ptr(losses)); ms=(time.perf_counter_ns()-t)/1e6; dense_read(W,TX,out); payload=W.nbytes
                else:
                    b=8 if arm=="block8" else 4; r=0 if arm in ("block4","block8") else 2
                    pp=route(rr,d) if arm=="random_route" else p.copy()
                    s=state(d,b,r,pp,rr); B,U,V=s[1:]; work=np.empty(d+2*r)
                    if arm=="rank2_only":
                        # A zero block is frozen by using separate rank-only reference below.
                        # Exclude from sparse kernel update: use equivalent vector SGD.
                        t=time.perf_counter_ns()
                        for k in range(n):
                            z=V@X[k]; e=Y[k]-U.T@z; g=U@e; du=np.outer(z,e); dv=np.outer(g,X[k]); a=lr/max(1.,np.sqrt(np.sum(du*du)+np.sum(dv*dv))); U+=a*du; V+=a*dv; losses[k]=e@e
                        ms=(time.perf_counter_ns()-t)/1e6; out[:]=(TX@V.T)@U; payload=U.nbytes+V.nbytes; work=np.empty(0)
                    else:
                        t=time.perf_counter_ns(); lib.train_packed(d,b,r,n,ptr(pp),ptr(B),ptr(U),ptr(V),ptr(X),ptr(Y),lr,int(arm=="frozen_v"),ptr(work),ptr(losses)); ms=(time.perf_counter_ns()-t)/1e6; read(s,TX,out); payload=bytes_state(s)
                test=np.sum((out-TY)**2,axis=1); assert np.all(np.isfinite(test)) and np.all(np.isfinite(losses))
                res[arm]=dict(nmse=float(test.mean()),test_losses=test.tolist(),write_losses=losses.tolist(),update_ms=ms,payload_bytes=payload,workspace_bytes=work.nbytes if arm!="rank2_only" else None)
            regimes[kind]=res
        roots.append(dict(id=f"sda07-dev-{root}",regimes=regimes))
    summary={k:{a:{f:float(np.mean([z["regimes"][k][a][f] for z in roots])) for f in ("nmse","update_ms","payload_bytes")} for a in arms} for k in kinds}
    return dict(roots=roots,summary=summary,regimes=kinds,arms=arms,d=d,writes=n,queries=q,lr=lr)


def main():
    if len(sys.argv)>1 and sys.argv[1]=="rss":
        print(json.dumps(rss_child(sys.argv[2],int(sys.argv[3]),int(sys.argv[4])))); return
    if len(sys.argv)>1 and sys.argv[1]=="read":
        print(json.dumps(dict(read=read_bench(),cold=cold_bench(),rss=rss_bench()))); return
    if len(sys.argv)>1 and sys.argv[1]=="online":
        print(json.dumps(dict(gradient=gradient_smoke(),online=online()))); return
    print(json.dumps(dict(platform=platform.platform(),python=sys.version,numpy=np.__version__,
        source_sha256=hashlib.sha256((HERE/"native.cpp").read_bytes()).hexdigest(),
        gradient=gradient_smoke(),read=read_bench(),cold=cold_bench(),rss=rss_bench(),online=online())))


if __name__=="__main__": main()
