"""SDA08 native streaming update scaling, no dense teacher or covariance allocation."""
import json,time,tracemalloc,statistics,os,pathlib,sys,subprocess
import numpy as np
import pilot as p

def measure(d,epoch=256,k=12):
    rng=np.random.default_rng(10808+d);route=p.permutation(rng,d)
    teacher=p.state(d,4,2,route,rng);teacher[1][:]=rng.normal(size=(d,4))/2;teacher[2][:]=rng.normal(size=(2,d))/np.sqrt(d)
    X=p.unit(rng.normal(size=(epoch,d)));Y=p.read(teacher,X)
    base=p.state(d,4,2,p.permutation(rng,d),rng);nbr=p.init_edges(d,k,rng);perm=p.permutation(rng,d)
    def fit(mode):
        s=[x.copy() for x in base];sums=np.zeros((d,k));work=np.empty(d+4);loss=np.empty(epoch)
        t=time.perf_counter_ns();p.lib.train_sketch(d,4,2,k,epoch,p.ptr(s[0]),p.ptr(s[1]),p.ptr(s[2]),p.ptr(s[3]),p.ptr(X),p.ptr(Y),.8,p.ptr(work),p.ptr(nbr),p.ptr(sums),mode,p.ptr(perm),p.ptr(loss));elapsed=(time.perf_counter_ns()-t)/1e6
        return s,sums,loss,elapsed
    p.lib.threads(1);fit(0);fit(-1)
    a=[];b=[];route_ms=[];max_update_error=0.;max_sketch_error=0.;peak=0;edges=0;second=0
    for i in range(5):
        if i%2:s0,z0,l0,t0=fit(-1);s1,z1,l1,t1=fit(0)
        else:s1,z1,l1,t1=fit(0);s0,z0,l0,t0=fit(-1)
        a.append(t0);b.append(t1)
        max_update_error=max(max_update_error,max(float(np.max(np.abs(x-y),initial=0.)) for x,y in zip(s0,s1)),float(np.max(np.abs(l0-l1))))
        # Check the native accumulator against a scalar-column NumPy dot product.
        for row in (0,d//2,d-1):
            expected=Y[:,row]@X[:,nbr[row]];max_sketch_error=max(max_sketch_error,float(np.max(np.abs(expected-z1[row]))))
        rr=np.random.default_rng(90+i);nb=nbr.copy();ss=z1.copy();fallback=p.permutation(rr,d)
        t=time.perf_counter_ns();new,e,e2=p.regroup(nb,ss,fallback);p.migrate(s1,new);p.refresh(nb,ss,rr);route_ms.append((time.perf_counter_ns()-t)/1e6)
        edges=max(edges,e);second=max(second,e2)
    rr=np.random.default_rng(90);s1,z1,_,_=fit(0);nb=nbr.copy();ss=z1.copy();fallback=p.permutation(rr,d)
    tracemalloc.start();new,e,e2=p.regroup(nb,ss,fallback);p.migrate(s1,new);p.refresh(nb,ss,rr);_,peak=tracemalloc.get_traced_memory();tracemalloc.stop()
    assert max_update_error==0 and max_sketch_error<1e-12 and edges<=d*k and second<=d*k
    state_bytes=sum(x.nbytes for x in base)+nbr.nbytes+z1.nbytes+perm.nbytes
    return {'d':d,'epoch':epoch,'degree':k,'state_bytes':state_bytes,'dense_state_bytes':8*d*d,'update_workspace_bytes':8*(d+4),'migration_numeric_scratch_lower_bound':8*(d+4)+base[1].nbytes+6*d,'input_output_stream_bytes':X.nbytes+Y.nbytes,'python_traced_regroup_peak_bytes':peak,'max_edges':edges,'max_pair_edges':second,'update_ms':a,'sketch_update_ms':b,'regroup_ms':route_ms,'median_update_ms':statistics.median(a),'median_sketch_update_ms':statistics.median(b),'median_regroup_ms':statistics.median(route_ms),'max_update_error':max_update_error,'max_sketch_error':max_sketch_error}

def rss_now():return int(pathlib.Path('/proc/self/statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')
def rss_child(d,kind,copies=32):
    rng=np.random.default_rng(19);before=rss_now();states=[];payload=0
    for _ in range(copies):
        if kind=='dense':a=[np.full((d,d),.01)]
        else:
            a=p.state(d,4,2,p.permutation(rng,d),rng);a[1].fill(.01);a[2].fill(.01);a.extend([p.init_edges(d,12,rng),np.full((d,12),.01),p.permutation(rng,d)])
        payload+=sum(x.nbytes for x in a);states.append(a)
    return {'d':d,'kind':kind,'copies':copies,'before_rss':before,'after_rss':rss_now(),'payload_bytes':payload,'checksum':sum(float(a[1 if kind=='sketch' else 0].sum()) for a in states)}

if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='rss':print(json.dumps(rss_child(int(sys.argv[2]),sys.argv[3])));sys.exit(0)
    rows=[measure(d) for d in (64,128,256,512,1024)]
    rss=[json.loads(subprocess.check_output([sys.executable,__file__,'rss',str(d),kind],text=True)) for d in (256,1024) for kind in ('sketch','dense')]
    print(json.dumps({'rows':rows,'rss':rss},indent=2))
