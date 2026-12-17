/* LDT22: executed hierarchical acquisition and certified budget caps. */
export function microCampaign(collectTiming=false){
  const assert=(p,m="assert")=>{if(!p)throw Error(m)},sum=x=>x.reduce((a,b)=>a+b,0),mean=x=>sum(x)/x.length;
  const pop=x=>{let n=0;while(x){x&=x-1n;n++}return n};
  function rng(seed){let x=seed>>>0;return n=>{x^=x<<13;x^=x>>>17;x^=x<<5;return (x>>>0)%n}}
  const T=[[0,1,1,0,0,3,3,0],[0,1,0,1,1,2,2,1],[3,2,3,2,1,2,1,2],[3,2,2,3,0,3,0,3]],Y=[0,0,1,0];
  function world(root,split){
    const R=rng(root*8191+20261130),deep=split==="pilot",m=deep?6+R(3):4+R(3),N=2**m,all=(1n<<BigInt(N))-1n,family=deep?["machine","parity","mux","mixed"][root%4]:["machine","parity"][root%2],cost=Array.from({length:m},()=>1+R(3)),qs=Array.from({length:m},(_,j)=>{let b=0n;for(let x=0;x<N;x++)if(x>>j&1)b|=1n<<BigInt(x);return b});
    const cells=[],used=new Set();while(cells.length<m){const i=R(32);if(used.has(i))continue;used.add(i);const a=T[i>>3][i%8];let b=R(3);if(b>=a)b++;cells.push({i,options:R(2)?[a,b]:[b,a]})}
    function vars(k){const v=[];while(v.length<k){let j=R(m);if(!v.includes(j))v.push(j)}return v}
    function sample(){const f=family==="mixed"?["machine","parity","mux"][R(3)]:family;let fn;if(f==="parity"){const v=vars(1+R(Math.min(5,m))),b=R(2);fn=x=>v.reduce((a,j)=>a^(x>>j&1),b)}else if(f==="mux"){const [g,a,b]=vars(3),z=R(2);fn=x=>((x>>(x>>g&1?b:a))&1)^z}else{const word=Array.from({length:5+R(14)},()=>R(8));fn=x=>{let s=0;for(const a of word){const j=cells.findIndex(c=>c.i===8*s+a);s=j<0?T[s][a]:cells[j].options[x>>j&1]}return Y[s]}}
      let mask=0n;for(let x=0;x<N;x++)if(fn(x))mask|=1n<<BigInt(x);return mask}
    return {root,m,N,all,qs,cost,family,h:deep?4:3,plan:Array.from({length:32},sample),test:Array.from({length:96},sample)}
  }
  const fixed=["stop","greedy","forced","two_step","exact"],methods=["micro","micro_bundle","micro_bundle_2"],prices=[0,.0001,.001,.005,.02],timing={};
  function engine(w){
    const {all,qs,cost,N,m}=w,cv=new Map(),mass=new Map(),memo=new Map();const F=new Map();for(const f of w.plan)F.set(f,(F.get(f)||0)+1);
    const work={grouping:w.plan.length,inspections:0,arcs:0,gates:0,assembly:0},units=()=>sum(Object.values(work));let cap=Infinity;
    const exhausted=Symbol("exhausted");function charge(k,n=1){if(units()+n>cap)throw exhausted;work[k]+=n}
    function size(S){if(!mass.has(S))mass.set(S,pop(S));return mass.get(S)}
    function C(S){if(!cv.has(S)){charge("inspections",F.size);let v=0;for(const [f,n] of F)if(!(S&f)||(S&f)===S)v+=n;cv.set(S,v)}return cv.get(S)}
    function splits(S){return qs.map((q,j)=>({j,a:S&~q,b:S&q})).filter(q=>q.a&&q.b)}
    function leaf(S,h){return {S,h,v:size(S)*C(S),j:-1}}
    function node(S,h,q,a,b){return {S,h,j:q.j,a,b,v:a.v+b.v-size(S)*cost[q.j]}}
    function exact(S,h){const k=S+":"+h;if(memo.has(k))return memo.get(k);let best=leaf(S,h);if(h)for(const q of splits(S)){charge("arcs");const z=node(S,h,q,exact(q.a,h-1),exact(q.b,h-1));if(z.v>best.v)best=z}memo.set(k,best);return best}
    function greedy(S,h,force=false,two=false){let best=leaf(S,h);if(!h)return best;let val=force?-Infinity:best.v,qbest=null;
      if(two){qbest=splits(S).find(q=>q.j===exact(S,Math.min(2,h)).j)??null}
      else for(const q of splits(S)){charge("arcs");const z=node(S,h,q,leaf(q.a,h-1),leaf(q.b,h-1));if(z.v>val){val=z.v;qbest=q}}
      if(qbest)best=node(S,h,qbest,greedy(qbest.a,h-1,force,two),greedy(qbest.b,h-1,force,two));return best}
    function structure(p){charge("assembly");const o=new Map();function walk(q){o.set(q.S+":"+q.h,q.j);if(q.j>=0){charge("assembly",2);walk(q.a);walk(q.b)}}walk(p);return o}
    // Store a mutable incumbent tree. Each accepted leaf replacement improves
    // exact planning utility immediately; no partial subtree is committed.
    function micro(price,D,kind){
      let root=leaf(all,w.h);charge("assembly");const base=root.v/N,baseUnits=units(),limit=price?baseUnits+Math.floor(D/price):Infinity;let attempts=0,accepted=0,aborted=false;
      function gate(){if(units()+1>limit)return false;charge("gates");return true}
      function leaves(q,path=[],out=[]){if(q.j<0){if(q.h)out.push({q,path});return out}leaves(q.a,[...path,"a"],out);leaves(q.b,[...path,"b"],out);return out}
      function update(old,q){const p=old.path.map(String);let ptr=root;const chain=[];for(const k of p){chain.push([ptr,k]);ptr=ptr[k]}assert(ptr===old.q);if(!p.length)root=q;else{const [a,k]=chain.at(-1);a[k]=q;for(let i=chain.length-1;i>=0;i--){const [z]=chain[i];z.v=z.a.v+z.b.v-size(z.S)*cost[z.j]}}}
      // Preorder based on an optimistic gross benefit weighted by branch mass.
      // Track processed leaf identities; each pass evaluates one leaf's proposals.
      const done=new Set();
      while(true){const ls=leaves(root).filter(z=>!done.has(z.q));if(!ls.length||!gate())break;
        ls.sort((a,b)=>{const gap=z=>size(z.q.S)*(32-C(z.q.S)-Math.min(...splits(z.q.S).map(q=>cost[q.j])));return gap(b)-gap(a)});const old=ls[0],v=old.q;done.add(v);
        const sp=splits(v.S),optimistic=Math.max(0,size(v.S)*(32-Math.min(...sp.map(q=>cost[q.j])))-v.v)/N;
        if(!sp.length||price&&optimistic<=price)continue;
        // Always retain any completed feasible proposal when cap interrupts.
        let best=v;cap=price?Math.min(limit,units()+Math.floor(optimistic/price)):Infinity;
        const order=sp.slice().sort((a,b)=>cost[a.j]-cost[b.j]||a.j-b.j);
        function keep(q){if(q.v>best.v)best=q}
        try{
          for(const q of order){charge("arcs");attempts++;keep(node(v.S,v.h,q,leaf(q.a,v.h-1),leaf(q.b,v.h-1)))}
          if(kind!=="micro"&&v.h>=2){
            // Two-step candidate root: greedily choose a separate child query
            // for each observed branch, allowing either child to stop.
            const candidates=kind==="micro_bundle_2"?order.slice(0,2):order;
            function child(S,h){let z=leaf(S,h);for(const r of splits(S).sort((a,b)=>cost[a.j]-cost[b.j]||a.j-b.j)){charge("arcs");const a=node(S,h,r,leaf(r.a,h-1),leaf(r.b,h-1));if(a.v>z.v)z=a}return z}
            for(const q of candidates){charge("arcs");attempts++;keep(node(v.S,v.h,q,child(q.a,v.h-1),child(q.b,v.h-1)))}
          }
        }catch(e){if(e!==exhausted)throw e;aborted=true}finally{cap=Infinity}
        // Cost of changing a tree is counted; if cap cannot pay, retain incumbent.
        const delta=best.v-v.v;
        if(delta>0){const k=1+old.path.length;if(units()+k<=limit){charge("assembly",k);update(old,best);accepted++}}
        if(aborted)break;
      }
      const p=new Map();function encode(q){p.set(q.S+":"+q.h,q.j);if(q.j>=0){encode(q.a);encode(q.b)}}encode(root);
      // Every stage charged before the work. Final traversal for map export is
      // common evaluation representation, not necessary for executing the tree.
      assert(!price||price*(units()-baseUnits)<=D+1e-8);
      assert(root.v/N>=base);
      return {p,info:{baseline:base,lower:root.v/N,upper:Math.max(base,32-Math.min(...cost)),baseUnits,accepted,attempts,aborted}};
    }
    function compile(a){let tree;if(a==="stop")tree=leaf(all,w.h);else if(a==="exact")tree=exact(all,w.h);else tree=greedy(all,w.h,a==="forced",a==="two_step");return structure(tree)}
    return {compile,micro,stats:()=>({units:units(),work:{...work},states:memo.size,distinctFunctions:F.size})}
  }
  function score(w,p){let plan=0,test=0,calls=0,cert=0;for(let x=0;x<w.N;x++){let S=w.all,h=w.h,c=0;while(p.get(S+":"+h)>=0){const j=p.get(S+":"+h);assert(h);S=x>>j&1?S&w.qs[j]:S&~w.qs[j];h--;c+=w.cost[j];calls++}assert(p.has(S+":"+h)&&S&(1n<<BigInt(x)));plan+=w.plan.reduce((z,f)=>z+Number(!(S&f)||(S&f)===S),0)-c;
      for(const f of w.test){const z=S&f;if(!z||z===S){assert(Number(z===S)===Number(!!(f&(1n<<BigInt(x)))));test++;cert++}}test-=3*c}return {plan:plan/w.N,test:test/(3*w.N),calls:calls/w.N,certificates:cert}}
  const make=(s,start,n)=>Array.from({length:n},(_,i)=>world(start+i,s)),dev=make("pilot",26101,16),pilot=make("pilot",26201,48);let checks=0;
  function run(w,a,price=0,D=2,time=false){const t0=time&&collectTiming?Date.now():0,e=engine(w),z=methods.includes(a)?e.micro(price,D,a):{p:e.compile(a),info:{}},dt=time&&collectTiming?Date.now()-t0:0;if(time&&collectTiming){const k=methods.includes(a)?a+":"+price:a;timing[k]=(timing[k]||0)+dt}
    const r={...score(w,z.p),...e.stats(),policyStates:z.p.size,...z.info};if(methods.includes(a))assert(Math.abs(r.plan-r.lower)<1e-10);return r}
  const limits={};for(const price of prices){limits[price]={};for(const arm of methods){const v=[0,.5,1,2,4].map(D=>({D,value:mean(dev.map(w=>{const r=run(w,arm,price,D);return r.test-price*r.units}))}));limits[price][arm]={chosen:v.reduce((a,b)=>b.value>a.value?b:a).D,dev:v}}}
  function collect(ws,time){return ws.map(w=>{const F=Object.fromEntries(fixed.map(a=>[a,run(w,a,0,2,time)])),levels={};for(const p of prices){levels[p]={};for(const a of methods){const D=limits[p][a].chosen,z=run(w,a,p,D,time);assert(z.lower<=F.exact.plan&&F.exact.plan<=z.upper);checks+=2;if(p){assert(z.plan-p*z.units>=z.baseline-p*z.baseUnits-D-1e-8);checks++}levels[p][a]=z}}return {root:w.root,family:w.family,m:w.m,fixed:F,levels}})}
  const d=collect(dev,false),p=collect(pilot,true);
  function summarize(rows){return Object.fromEntries(prices.map(price=>[price,Object.fromEntries([...fixed,...methods].map(a=>{const r=rows.map(x=>methods.includes(a)?x.levels[price][a]:x.fixed[a]);return [a,{plan:mean(r.map(z=>z.plan)),test:mean(r.map(z=>z.test)),net:mean(r.map(z=>z.test-price*z.units)),units:mean(r.map(z=>z.units)),calls:mean(r.map(z=>z.calls)),distinctFunctions:mean(r.map(z=>z.distinctFunctions)),accepted:mean(r.map(z=>z.accepted||0)),aborts:r.filter(z=>z.aborted).length}]}))]))}
  const ds=summarize(d),ps=summarize(p),chosen=Object.fromEntries(prices.map(price=>[price,[...fixed,...methods].reduce((a,b)=>ds[price][b].net>ds[price][a].net?b:a)]));
  return {receipt:{evidence:"fresh pilot-informed synthetic micro-commit search, exact integer coverage, no pretrained model",roots:{dev:16,pilot:48},checks,limits,chosen,dev:ds,pilot:ps,rows:{dev:d,pilot:p},limitations:"explicit masks; uniform prior; cost proxy charges grouping, unique function coverage scans, query candidate arcs, gates and accepted tree-path edits; leaf ordering, map export, other bookkeeping and preprocessing not fully charged. All arms use same grouped coverage. Price 0 ignores downside cap. Fresh dev/pilot use 6-8 cells and all four families; exposed redesign."},timing:collectTiming?{totalMs:timing,rootCount:48,contract:"one coarse Date.now serial planning invocation per root/arm; generation, scoring excluded, timings do not drive choices"}:null}
}
