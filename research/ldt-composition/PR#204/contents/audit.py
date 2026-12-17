"""Independent layered quotient compiler and regret audit of all extracted candidates."""
import hashlib
import json
from pathlib import Path
from statistics import mean
from exact import Machine, gate_machine, compile_plan, simulate, worlds
from regularize import disagreement


def layer_compile(m, pairs, A, c, head=1, horizons=(1,2,4,8,16)):
    k=len(pairs);reach=[{m.start}]
    for a,b in pairs:reach.append({m.T[s][x] for s in reach[-1] for x in (a,b)})
    labels=[{} for _ in reach];edges=[None]*k;terminal=sorted({m.Y[s] for s in reach[-1]})
    labels[k]={s:terminal.index(m.Y[s]) for s in reach[k]}
    for t in range(k-1,-1,-1):
        a,b=pairs[t];keys={}
        for s in sorted(reach[t]):
            z=(labels[t+1][m.T[s][a]],labels[t+1][m.T[s][b]])
            labels[t][s]=keys.setdefault(z,len(keys))
        edges[t]=list(keys)
    M=[None]*(k+1);V=[None]*(k+1);P=[None]*(k+1)
    M[k]=[A if y else -A for y in terminal];V[k]=[max(0,y)-head for y in M[k]];P[k]=[0]*len(terminal)
    for t in range(k-1,-1,-1):
        M[t]=[M[t+1][a]+M[t+1][b] for a,b in edges[t]];v=[max(0,x) for x in M[t]];p=[0]*len(v);scale=1<<(k-t)
        for d in dict.fromkeys(min(h,k-t) for h in horizons):
            u=V[t+d]
            for j in range(t+d-1,t-1,-1):u=[u[a]+u[b] for a,b in edges[j]]
            for i,x in enumerate(u):
                z=x-c*d*scale
                if z>v[i]:v[i]=z;p[i]=d
        V[t]=[x-head*scale for x in v];P[t]=p
    return dict(M=M,V=V,P=P,labels=labels,edges=edges,slots=sum(map(len,M)))


def main():
    layers=[];checks=0
    for root,pairs,A,c,easy in worlds():
        m=gate_machine(easy);p=compile_plan(m,pairs,A,c);q=layer_compile(m,pairs,A,c)
        for t,lab in enumerate(q['labels']):
            for s,i in lab.items():
                assert (p['M'][t][s],p['V'][t][s],p['P'][t][s])==(q['M'][t][i],q['V'][t][i],q['P'][t][i]);checks+=1
        assert p['slots']==q['slots']
        layers.append(dict(root=root,slots=q['slots'],reachable_slots=p['reachable_slots'],full_slots=4*(len(pairs)+1)))
    candidates=[];receipt=json.loads(Path('regularize_receipt.json').read_text());truth=gate_machine(0)
    for r in receipt['rows']:
        for j,x in enumerate(r['candidates']):
            h=Machine(**x['machine']);rows=[]
            for root,pairs,A,c,easy in worlds():
                if easy:continue
                p=compile_plan(h,pairs,A,c);q=compile_plan(truth,pairs,A,c);n=1<<len(pairs);v=simulate(h,truth,pairs,A,c,p)['value'];err=disagreement(h,truth,pairs);regret=q['value']/n-v;bound=2*A*err/n
                assert 0<=regret<=bound
                rows.append(dict(root=root,value=v,regret=regret,bound=bound,error=err/n))
            candidates.append(dict(kind=r['kind'],seed=r['seed'],states=x['states'],selected=j==r['selected'],mean_value=mean(z['value'] for z in rows),mean_regret=mean(z['regret'] for z in rows),mean_bound=mean(z['bound'] for z in rows),mean_error=mean(z['error'] for z in rows),rows=rows))
    result=dict(source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),layer_checks=checks,layer_worlds=layers,slots=sum(x['slots'] for x in layers),reachable_slots=sum(x['reachable_slots'] for x in layers),full_slots=sum(x['full_slots'] for x in layers),candidate_world_checks=sum(len(x['rows']) for x in candidates),candidates=candidates)
    Path('audit_receipt.json').write_text(json.dumps(result,indent=2)+'\n');print({k:v for k,v in result.items() if k not in ('layer_worlds','candidates')});print([{k:v for k,v in x.items() if k!='rows'} for x in candidates])

if __name__=='__main__':main()
