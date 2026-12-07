"""TRMP-GYM-13B: scaling and SAT-tactic hybrid prepass. Exploratory CPU trial."""
import ctypes as ct,json,random,re,time,resource
import numpy as np
import sat_scheduler as s

CAPS=(128,512,2048,8192)
POLICIES=('static1','static2','static4','greedy4','learned4')
NOISE=dict(static1=.35,static2=.55,static4=.35,greedy4=.55,learned4=.55)
class FastZ3(s.Z3):
    def solve(self,n,c):
        t=time.process_time();cfg=self.z.Z3_mk_config();ctx=self.z.Z3_mk_context(cfg);self.z.Z3_del_config(cfg)
        a=None
        try:
            decl=''.join(f'(declare-const x{i} Bool)' for i in range(n))
            lit=lambda x:f'x{abs(int(x))-1}' if x>0 else f'(not x{abs(int(x))-1})'
            assertions=''.join('(assert (or '+' '.join(map(lit,row))+'))' for row in c)
            out=self.z.Z3_eval_smtlib2_string(ctx,(decl+assertions+'(check-sat-using sat)').encode()).decode().strip()
            if out!='unsat':
                assert out=='sat',out
                out=self.z.Z3_eval_smtlib2_string(ctx,('(get-value ('+' '.join(f'x{i}' for i in range(n))+'))').encode()).decode()
                values={int(i):v=='true' for i,v in re.findall(r'\(x(\d+) (true|false)\)',out)}
                assert len(values)==n,out
                a=np.array([values[i] for i in range(n)],dtype=np.int8);assert s.check(c,a)
        finally:self.z.Z3_del_context(ctx)
        return a,time.process_time()-t

def main():
    prev=json.load(open('receipt_sat.json'));w=np.array(prev['fit']['weights']);z=FastZ3();checks=s.smoke(z);t0=time.process_time();dev=[];rows=[];bases=[];hybrid=[];formulas=[];generator=[]
    def collect(split,roots,count,seed0):
        for i in range(roots):
            for j,(n,d) in enumerate(s.TEST):
                seed=seed0+1000*i+100*j;ff,g=s.make(z,n,d,seed,count);generator.append(dict(split=split,root=i,stratum=j,**g))
                for l,(c,_) in enumerate(ff):yield i,j,n,seed+l,c
    def trial(i,j,n,seed,c):
        a,t=z.solve(n,c);assert a is not None and s.check(c,a)
        exact=dict(root=i,stratum=j,seed=seed,cpu=t,assignment=''.join(map(str,a.tolist())))
        rr=[];jobs=[(mode,cap) for mode in POLICIES for cap in CAPS];random.Random(seed+5).shuffle(jobs)
        for mode,cap in jobs:rr.append(dict(root=i,stratum=j,seed=seed,**s.run(n,c,seed+50000,mode,NOISE[mode],cap,w)))
        return exact,rr
    devbase=[]
    for i,j,n,seed,c in collect('dev',3,4,4020000):
        ex,rr=trial(i,j,n,seed,c);devbase.append(ex);dev.extend(rr)
    def mean(a,k):return sum(q[k] for q in a)/len(a)
    budgets={};selected={};hchoice={}
    for j in range(3):
        ds=[q for q in dev if q['stratum']==j];bs={q['seed']:q for q in devbase if q['stratum']==j}
        # Independent development mean CPU allowance set by one 2048-flip trajectory.
        b=mean([q for q in ds if q['mode']=='static1' and q['cap']==2048],'cpu');budgets[j]=b
        h=[(mean(list(bs.values()),'cpu'),'exact',0)]
        for mode in POLICIES:
            cells=[]
            for cap in CAPS:
                a=[q for q in ds if q['mode']==mode and q['cap']==cap];cost=mean(a,'cpu');sol=mean(a,'solved');cells.append((cap,cost,sol))
                h.append((sum(q['cpu']+(0 if q['solved'] else bs[q['seed']]['cpu']) for q in a)/len(a),mode,cap))
            feasible=[c for c in cells if c[1]<=b]
            selected[f'{j}:{mode}']=max(feasible,key=lambda c:(c[2],-c[1]))[0] if feasible else min(cells,key=lambda c:c[1])[0]
        hchoice[j]=min(h)
    print('calibration',budgets,selected,hchoice,flush=True)
    for i,j,n,seed,c in collect('test',8,8,4030000):
        ex,rr=trial(i,j,n,seed,c);bases.append(ex);rows.extend(rr);formulas.append(dict(root=i,stratum=j,seed=seed,n=n,clauses=c.tolist()))
        _,mode,cap=hchoice[j];start=time.process_time();used=False;pre=None
        if mode!='exact':
            pre=s.run(n,c,seed+50000,mode,NOISE[mode],cap,w)
            if pre['solved']:a=np.array(list(map(int,pre['assignment'])),np.int8);used=True
        if not used:a,_=z.solve(n,c)
        assert a is not None and s.check(c,a)
        hybrid.append(dict(root=i,stratum=j,seed=seed,prepass=mode,cap=cap,prepass_solved=int(used),cpu=time.process_time()-start,assignment=''.join(map(str,a.tolist()))))
        if j==2 and seed%100==7:print('eval root',i+1,flush=True)
    def summ(a):return dict(solved=sum(q['solved'] for q in a),exact=mean(a,'solved'),root_counts=[sum(q['solved'] for q in a if q['root']==i) for i in range(8)],cpu_ms=1000*mean(a,'cpu'),flips=mean(a,'used'))
    scale={f'{m}:{cap}':summ([q for q in rows if q['mode']==m and q['cap']==cap]) for m in POLICIES for cap in CAPS}
    calibrated={m:summ([q for q in rows if q['mode']==m and q['cap']==selected[f'{q["stratum"]}:{m}']]) for m in POLICIES}
    return dict(schema='TRMP-GYM-13B/v1',scope='exploratory fixed-flip scaling, dev-calibrated approximate CPU and complete-solver hybrid; no strict runtime cap',config=dict(caps=CAPS,modes=POLICIES,noise=NOISE,dev_seed=4020000,test_seed=4030000,dev_roots=3,roots=8,dev_count=4,count=8,reserved=[610000,610063]),checks=checks,fit_source='receipt_sat.json',budgets=budgets,selected_caps=selected,hybrid_choice=hchoice,scale=scale,calibrated=calibrated,exact=dict(solved=len(bases),cpu_ms=1000*mean(bases,'cpu'),strata_ms=[1000*mean([q for q in bases if q['stratum']==j],'cpu') for j in range(3)]),hybrid=dict(solved=len(hybrid),prepass_solved=sum(q['prepass_solved'] for q in hybrid),cpu_ms=1000*mean(hybrid,'cpu'),strata_ms=[1000*mean([q for q in hybrid if q['stratum']==j],'cpu') for j in range(3)],root_ms=[1000*mean([q for q in hybrid if q['root']==i],'cpu') for i in range(8)]),generator=generator,dev=dev,dev_exact=devbase,rows=rows,baseline=bases,hybrid_rows=hybrid,formulas=formulas,cpu=time.process_time()-t0,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':
    r=main();open('receipt_hybrid.json','w').write(json.dumps(r,indent=2)+'\n');print(json.dumps({k:r[k] for k in ('budgets','selected_caps','hybrid_choice','scale','calibrated','exact','hybrid','cpu','rss_kib')},indent=2))
