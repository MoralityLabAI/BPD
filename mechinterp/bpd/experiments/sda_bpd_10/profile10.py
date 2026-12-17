"""Separate post-development FP32 fixed-route kernel smoke and RSS profile.
No projection quality or FP32 online router claim; only fixed packed read/update.
"""
import ctypes as ct,json,os,pathlib,statistics as st,subprocess,sys,time,hashlib
import numpy as np
import pilot10 as p
H=pathlib.Path(__file__).resolve().parent

def generate32():
 f=H.parent/'sda_bpd_09'/'parent_native.cpp'
 if not f.exists():f=H.parent/'sda_bpd_07'/'native.cpp'
 s=f.read_text();assert hashlib.sha256(s.encode()).hexdigest()=='17f365df848b0e8e59e31548e6210d7456331cb883372feddae8a8bd94c30d8e'
 (H/'native32.cpp').write_text(s.replace('FP64','FP32').replace('double','float').replace('dgemv','sgemv').replace('dgemm','sgemm').replace('std::max(1.0,','std::max(1.0f,'))

def rss():return int(pathlib.Path('/proc/self/statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')
def child(kind,d,copies):
 p.lib.threads(1);rng=np.random.default_rng(7712+d);X=p.unit(rng.normal(size=(32,d)));Y=p.unit(rng.normal(size=(32,d)));l=np.empty(32);o=np.empty(14);states=[];handles=[];total=0
 before=rss()
 for _ in range(copies):
  if kind=='dense':
   A=np.full((d,d),.01);w=np.full(d,.01);states.append((A,w));total+=A.nbytes+w.nbytes
  else:
   s=p.state(d,4,2,p.route(rng,d),rng);w=np.empty(d+4);q,B,U,V=s
   h=p.lib.create_router10(d,12,32,0,int(rng.integers(1,2**32-1)),4,1,0,0);assert h
   p.lib.train_epoch(h,d,4,2,len(X),p.ptr(q),p.ptr(B),p.ptr(U),p.ptr(V),p.ptr(X),p.ptr(Y),.8,p.ptr(w),p.ptr(l));p.lib.regroup_router(h,p.ptr(q),p.ptr(B),1,p.ptr(o))
   handles.append(h);states.append((s,w));total+=sum(a.nbytes for a in s)+w.nbytes+p.lib.router_bytes(h,0)+p.lib.router_bytes(h,1)
 after=rss()
 for h in handles:p.lib.destroy_router(h)
 return dict(kind=kind,d=d,copies=copies,before=before,after=after,delta=after-before,capacity_bytes=total)

def profile32():
 lib=ct.CDLL(str(H/'native32.so'));I,P,F=ct.c_int,ct.c_void_p,ct.c_float
 for name,args in {'threads':[I],'packed':[I,I,I,I,P,P,P,P,P,P],'dense':[I,I,P,P,P],'train_packed':[I,I,I,I,P,P,P,P,P,P,F,I,P,P]}.items():
  getattr(lib,name).argtypes=args;getattr(lib,name).restype=None
 lib.threads(1);p.lib.threads(1);rows=[]
 for d in (64,256,512,1024):
  rng=np.random.default_rng(0x32310+d);q=p.route(rng,d);B=np.ascontiguousarray(rng.normal(size=(d,4))/2,dtype=np.float32);U=np.ascontiguousarray(rng.normal(size=(2,d))/np.sqrt(d),dtype=np.float32);V=np.ascontiguousarray(p.unit(rng.normal(size=(2,d))),dtype=np.float32)
  A=U.T@V
  for h in range(0,d,4):g=q[h:h+4];A[np.ix_(g,g)]+=B[h:h+4]
  A=np.ascontiguousarray(A);X=np.ascontiguousarray(p.unit(rng.normal(size=(16,d))),dtype=np.float32);Y=np.empty_like(X);Z=np.empty_like(X)
  for batch in (1,16):
   args=(d,4,2,batch,p.ptr(q),p.ptr(B),p.ptr(U),p.ptr(V),p.ptr(X),p.ptr(Y));dense=(d,batch,p.ptr(A),p.ptr(X),p.ptr(Z));fp=lambda:lib.packed(*args);fd=lambda:lib.dense(*dense)
   fp();fd();parity=float(np.max(np.abs(Y[:batch]-Z[:batch])));assert parity<1e-5
   for _ in range(32):fp();fd()
   loops=max(32,min(4096,8000000//(d*d*batch)));a=[];b=[]
   def bench(fn):
    t=time.perf_counter_ns()
    for _ in range(loops):fn()
    return (time.perf_counter_ns()-t)/loops/1000
   for i in range(7):
    if i%2:b.append(bench(fd));a.append(bench(fp))
    else:a.append(bench(fp));b.append(bench(fd))
   rows.append(dict(d=d,batch=batch,loops=loops,parity=parity,packed_bytes=sum(x.nbytes for x in (q,B,U,V)),dense_bytes=A.nbytes,packed_us=a,dense_us=b,median_packed_us=st.median(a),median_dense_us=st.median(b)))
  # Independent FP64 trajectory from exactly the same FP32-rounded initial weights/data.
  W=[B.copy(),U.copy(),V.copy()];W64=[x.astype(np.float64) for x in W];X64=p.unit(rng.normal(size=(256,d)));T64=p.unit(rng.normal(size=(256,d)));X32=X64.astype(np.float32);T32=T64.astype(np.float32);X64=X32.astype(np.float64);T64=T32.astype(np.float64)
  scratch32=np.empty(d+4,np.float32);scratch64=np.empty(d+4);l32=np.empty(256,np.float32);l64=np.empty(256)
  p.lib.train_epoch(None,d,4,2,256,p.ptr(q),*(p.ptr(x) for x in W64),p.ptr(X64),p.ptr(T64),.8,p.ptr(scratch64),p.ptr(l64));lib.train_packed(d,4,2,256,p.ptr(q),*(p.ptr(x) for x in W),p.ptr(X32),p.ptr(T32),.8,0,p.ptr(scratch32),p.ptr(l32))
  err=max(float(np.max(np.abs(x-y))) for x,y in zip(W,W64));le=float(np.max(np.abs(l32-l64)));assert err<1e-4 and le<1e-4
  rows.append(dict(d=d,update_steps=256,parameter_max_error=err,write_loss_max_error=le))
 return rows
if __name__=='__main__':
 if len(sys.argv)>1 and sys.argv[1]=='generate':generate32();sys.exit(0)
 if len(sys.argv)>1 and sys.argv[1]=='rss':print(json.dumps(child(sys.argv[2],int(sys.argv[3]),32)));sys.exit(0)
 try:os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
 except (AttributeError,OSError):pass
 result=dict(affinity=sorted(os.sched_getaffinity(0)),fp32=profile32(),rss=[json.loads(subprocess.check_output([sys.executable,__file__,'rss',kind,str(d)],text=True)) for d in (256,1024) for kind in ('router','dense')]);print(json.dumps(result,indent=2))
