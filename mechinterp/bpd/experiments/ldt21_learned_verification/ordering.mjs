/* LDT21A: exact ROBDD portfolio ordering and trained selection. */
export function orderingCampaign(){
  const assert=(p,m="assertion")=>{if(!p)throw Error(m)};
  const sum=a=>a.reduce((s,x)=>s+x,0),mean=a=>sum(a)/a.length;
  function rng(seed){let x=seed>>>0;return n=>{x^=x<<13;x^=x>>>17;x^=x<<5;return (x>>>0)%n}}
  function shuffle(a,R){a=a.slice();for(let i=a.length-1;i>0;i--){let j=R(i+1);[a[i],a[j]]=[a[j],a[i]]}return a}
  function fit(rows,lambda=.03){
    const d=rows[0].x.length,m=Array.from({length:d},(_,i)=>mean(rows.map(r=>r.x[i]))),sd=m.map((a,i)=>Math.max(1e-6,Math.sqrt(mean(rows.map(r=>(r.x[i]-a)**2)))));
    const X=r=>[1,...r.x.map((v,i)=>(v-m[i])/sd[i])],n=d+1,A=Array.from({length:n},()=>Array(n+1).fill(0));
    for(const r of rows){const x=X(r);for(let i=0;i<n;i++){for(let j=0;j<n;j++)A[i][j]+=x[i]*x[j]/rows.length;A[i][n]+=x[i]*r.y/rows.length}}
    for(let i=1;i<n;i++)A[i][i]+=lambda;
    for(let i=0;i<n;i++){let p=i;for(let j=i+1;j<n;j++)if(Math.abs(A[j][i])>Math.abs(A[p][i]))p=j;[A[i],A[p]]=[A[p],A[i]];let v=A[i][i];assert(Math.abs(v)>1e-12);A[i]=A[i].map(x=>x/v);for(let j=0;j<n;j++)if(j!==i){v=A[j][i];A[j]=A[j].map((x,k)=>x-v*A[i][k])}}
    const beta=A.map(r=>r[n]);return {m,sd,beta,predict:x=>sum(X({x}).map((v,i)=>v*beta[i]))}
  }
  class BDD{
    constructor(n){this.n=n;this.nodes=[{v:n},{v:n}];this.unique=new Map();this.memo=new Map();this.arcs=0;this.lits=Array.from({length:n},(_,v)=>this.mk(v,0,1))}
    mk(v,l,h){if(l===h)return l;const k=[v,l,h].join(",");if(this.unique.has(k))return this.unique.get(k);let i=this.nodes.length;this.nodes.push({v,l,h});this.unique.set(k,i);return i}
    and(a,b){if(a>b)[a,b]=[b,a];if(!a)return 0;if(a===1||a===b)return b;const k=a+","+b;if(this.memo.has(k))return this.memo.get(k);this.arcs++;
      const A=this.nodes[a],B=this.nodes[b],v=Math.min(A.v,B.v),z=this.mk(v,this.and(A.v===v?A.l:a,B.v===v?B.l:b),this.and(A.v===v?A.h:a,B.v===v?B.h:b));this.memo.set(k,z);return z}
    clause(v,w,tab){if(v>w){[v,w]=[w,v];tab=[tab[0],tab[2],tab[1],tab[3]]}return this.mk(v,this.mk(w,tab[0],tab[1]),this.mk(w,tab[2],tab[3]))}
    count(a,level=0,mem=new Map()){if(!a)return 0;if(a===1)return 2**(this.n-level);const {v,l,h}=this.nodes[a];if(!mem.has(a))mem.set(a,this.count(l,v+1,mem)+this.count(h,v+1,mem));return mem.get(a)*2**(v-level)}
    reach(a){const seen=new Set();const rec=x=>{if(x<2||seen.has(x))return;seen.add(x);rec(this.nodes[x].l);rec(this.nodes[x].h)};rec(a);return seen.size}
    eval(a,bits){while(a>1){const {v,l,h}=this.nodes[a];a=bits[v]?h:l}return a}
  }
  function world(root,split){
    const R=rng(root*8191+20261130),deep=split==="pilot",n=deep?12+2*R(3):8+2*R(3),family=deep?["matching","blocks","chain","ladder"][root%4]:["matching","blocks","chain"][root%3],perm=shuffle(Array.from({length:n},(_,i)=>i),R),edges=[],seen=new Set(),truth=Array.from({length:n},()=>R(2));
    function edge(i,j,eq=false){i=perm[i];j=perm[j];if(i>j)[i,j]=[j,i];const k=i+","+j;if(seen.has(k))return;seen.add(k);const t=truth[i]*2+truth[j];let tab;if(eq||R(3)===0){tab=[0,0,0,0];tab[t]=tab[3-t]=1}else{tab=[1,1,1,1];let bad=R(3);if(bad>=t)bad++;tab[bad]=0}edges.push({i,j,tab})}
    if(family==="matching")for(let i=0;i<n;i+=2)edge(i,i+1,true);
    if(family==="blocks"){for(let i=0;i<n;i+=4){for(let a=i;a<Math.min(n,i+4);a++)for(let b=a+1;b<Math.min(n,i+4);b++)if(b===a+1||R(3)===0)edge(a,b)}}
    if(family==="chain"){for(let i=0;i<n-1;i++)edge(i,i+1);for(let i=0;i<n-2;i++)if(R(4)===0)edge(i,i+2)}
    if(family==="ladder"){const k=n/2;for(let i=0;i<k;i++){edge(i,i+k);if(i<k-1){edge(i,i+1);edge(i+k,i+k+1);if(R(2))edge(i,i+k+1)}}}
    return {root,split,n,family,edges,truth}
  }
  function candidates(w){
    const {n,edges}=w,all=Array.from({length:n},(_,i)=>i),adj=all.map(i=>new Set(edges.flatMap(e=>e.i===i?[e.j]:e.j===i?[e.i]:[])));
    function bfs(){const seen=new Set(),out=[];for(const s of all.slice().sort((a,b)=>adj[a].size-adj[b].size||a-b)){if(seen.has(s))continue;const q=[s];seen.add(s);for(const i of q){out.push(i);for(const j of [...adj[i]].sort((a,b)=>adj[a].size-adj[b].size||a-b))if(!seen.has(j)){seen.add(j);q.push(j)}}}return out}
    function dfs(){const seen=new Set(),out=[];function rec(i){if(seen.has(i))return;seen.add(i);out.push(i);for(const j of [...adj[i]].sort((a,b)=>adj[a].size-adj[b].size||a-b))rec(j)}for(const i of all.slice().sort((a,b)=>adj[a].size-adj[b].size||a-b))rec(i);return out}
    function frontier(prefix){const S=new Set(prefix);return [prefix.filter(i=>[...adj[i]].some(j=>!S.has(j))).length,edges.filter(e=>S.has(e.i)!==S.has(e.j)).length]}
    function front(){let p=[];while(p.length<n){const choices=all.filter(i=>!p.includes(i));choices.sort((a,b)=>{let A=frontier([...p,a]),B=frontier([...p,b]);return A[0]-B[0]||A[1]-B[1]||adj[a].size-adj[b].size||a-b});p.push(choices[0])}return p}
    function minfill(){const g=adj.map(a=>new Set(a)),out=[];while(out.length<n){let rem=all.filter(i=>!out.includes(i));const fill=i=>{const v=[...g[i]];let z=0;for(let a=0;a<v.length;a++)for(let b=a+1;b<v.length;b++)if(!g[v[a]].has(v[b]))z++;return z};rem.sort((a,b)=>fill(a)-fill(b)||g[a].size-g[b].size||a-b);let i=rem[0],v=[...g[i]];for(let a=0;a<v.length;a++)for(let b=a+1;b<v.length;b++){g[v[a]].add(v[b]);g[v[b]].add(v[a])}for(const j of v)g[j].delete(i);g[i].clear();out.push(i)}return out}
    const fill=minfill();
    return {natural:all,random_a:shuffle(all,rng(w.root+91)),random_b:shuffle(all,rng(w.root+923)),degree:all.slice().sort((a,b)=>adj[b].size-adj[a].size||a-b),bfs:bfs(),dfs:dfs(),frontier:front(),minfill:fill,minfill_reverse:fill.slice().reverse()}
  }
  function features(w,order){
    const p=Array(w.n);order.forEach((x,i)=>p[x]=i);let fronts=[],cuts=[],eqcuts=[];
    for(let t=0;t<w.n;t++){const active=new Set(),cross=w.edges.filter(e=>(p[e.i]<=t)!==(p[e.j]<=t));for(const e of cross)active.add(p[e.i]<=t?e.i:e.j);fronts.push(active.size);cuts.push(cross.length);eqcuts.push(cross.filter(e=>sum(e.tab)===2).length)}
    const spans=w.edges.map(e=>Math.abs(p[e.i]-p[e.j]));
    return [w.n,w.edges.length/w.n,Math.max(...fronts),mean(fronts),Math.log2(mean(fronts.map(x=>2**x))),Math.max(...cuts),mean(cuts),Math.max(...eqcuts),mean(eqcuts),mean(spans),Math.max(...spans),w.edges.filter(e=>sum(e.tab)===2).length/w.edges.length]
  }
  function compile(w,order){
    const p=Array(w.n);order.forEach((x,i)=>p[x]=i);const b=new BDD(w.n);let f=1;
    for(const e of w.edges)f=b.and(f,b.clause(p[e.i],p[e.j],e.tab));
    assert(b.eval(f,order.map(i=>w.truth[i]))===1);return {b,f,count:b.count(f),reachable:b.reach(f),allocated:b.nodes.length,applyArcs:b.arcs}
  }
  let exactChecks=0,truthChecks=0;
  function collect(split,start,n){
    const rows=[];for(let root=start;root<start+n;root++){const w=world(root,split),C=candidates(w),arms={};let ct=null;
      for(const [name,o] of Object.entries(C)){const r=compile(w,o);if(ct===null)ct=r.count;assert(ct===r.count);exactChecks++;
        if(split==="train"&&root<start+8){for(let t=0;t<2**w.n;t++){const z=w.edges.every(e=>e.tab[((t>>e.i)&1)*2+((t>>e.j)&1)]===1);assert(r.b.eval(r.f,o.map(i=>t>>i&1))===Number(z));truthChecks++}}
        arms[name]={x:features(w,o),reachable:r.reachable,allocated:r.allocated,applyArcs:r.applyArcs}
      }
      rows.push({root,family:w.family,n:w.n,edgeCount:w.edges.length,modelCount:ct,arms})
    }return rows
  }
  const train=collect("train",21101,60),dev=collect("dev",21201,24),pilot=collect("pilot",21301,48),names=Object.keys(train[0].arms);
  const samples=train.flatMap(r=>Object.values(r.arms).map(a=>({x:a.x,y:Math.log2(1+a.reachable)})));
  const models=[.001,.03,.3].map(l=>({lambda:l,model:fit(samples,l)}));
  function pick(r,m){return names.reduce((a,b)=>m.predict(r.arms[b].x)<m.predict(r.arms[a].x)?b:a)}
  let selected=models.reduce((a,b)=>sum(dev.map(r=>r.arms[pick(r,b.model)].reachable))<sum(dev.map(r=>r.arms[pick(r,a.model)].reachable))?b:a);
  const fixed=names.reduce((a,b)=>sum(dev.map(r=>r.arms[b].reachable))<sum(dev.map(r=>r.arms[a].reachable))?b:a);
  function analytic(r){return names.reduce((a,b)=>{let x=r.arms[a].x,y=r.arms[b].x;return y[4]<x[4]||y[4]===x[4]&&y[9]<x[9]?b:a})}
  function summary(rows){let arms={};for(const k of [...names,"best_dev_fixed","frontier_score","learned","portfolio_oracle"]){const chosen=rows.map(r=>k==="best_dev_fixed"?fixed:k==="learned"?pick(r,selected.model):k==="frontier_score"?analytic(r):k==="portfolio_oracle"?names.reduce((a,b)=>r.arms[b].reachable<r.arms[a].reachable?b:a):k);const z=rows.map((r,i)=>r.arms[chosen[i]]),regret=z.map((v,i)=>v.reachable-Math.min(...names.map(k=>rows[i].arms[k].reachable)));arms[k]={meanReachable:mean(z.map(a=>a.reachable)),meanAllocated:mean(z.map(a=>a.allocated)),meanApplyArcs:mean(z.map(a=>a.applyArcs)),meanNodeRegret:mean(regret),optimalRoots:regret.filter(x=>x===0).length,chosen:Object.fromEntries(names.map(n=>[n,chosen.filter(x=>x===n).length]))}}return arms}
  const counts={train:train.length,dev:dev.length,pilot:pilot.length};
  return {evidence:"synthetic trained ridge portfolio selector; exact BDD node counts, no timing or neural claim",counts,trainingPairs:samples.length,exactModelCountChecks:exactChecks,directTruthChecks:truthChecks,bestDevFixed:fixed,selectedLambda:selected.lambda,model:{m:selected.model.m,sd:selected.model.sd,beta:selected.model.beta},dev:summary(dev),pilot:summary(pilot),byFamily:Object.fromEntries([...new Set(pilot.map(r=>r.family))].map(f=>[f,summary(pilot.filter(r=>r.family===f))])),rows:{train,dev,pilot}}
}
