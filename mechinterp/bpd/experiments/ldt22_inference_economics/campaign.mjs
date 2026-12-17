/* LDT22: executed hierarchical acquisition and certified budget caps. */
export function ldt22(collectTiming=false){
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
  function engine(w,beta=null){
    const {m,N,all,qs,cost,plan}=w,cv=new Map(),mass=new Map(),memo=new Map(),upperMemo=new Map();
    let mandatory=null,cap=Infinity,pruned=0;const work={inspections:0,arcs:0,bounds:0,mandatory:0,score:0,gates:0,assembly:0},units=()=>sum(Object.values(work));
    const exhausted=Symbol("exhausted");
    function charge(k,n=1){if(units()+n>cap)throw exhausted;work[k]+=n}
    const size=S=>{if(!mass.has(S))mass.set(S,pop(S));return mass.get(S)};
    function C(S){if(!cv.has(S)){charge("inspections",plan.length);cv.set(S,plan.reduce((v,f)=>v+Number(!(S&f)||(S&f)===S),0))}return cv.get(S)}
    function splits(S){return qs.map((q,j)=>({j,a:S&~q,b:S&q})).filter(z=>z.a&&z.b)}
    function mand(){if(mandatory===null){charge("mandatory",m*plan.length);mandatory=plan.map(f=>qs.reduce((z,q,j)=>{const low=all&~q;return z|(((f^(f>>BigInt(2**j)))&low)===low?1<<j:0)},0))}return mandatory}
    function ub(S,known,h,strong){const key=[S,h,strong].join(":");if(upperMemo.has(key))return upperMemo.get(key);charge("bounds");const c=C(S),sp=splits(S);let u=c;
      if(h&&sp.length){let possible=plan.length;if(strong){const ms=mand();charge("mandatory",ms.length);possible=ms.filter(z=>pop(BigInt(z&~known))<=h).length}u=Math.max(c,possible-Math.min(...sp.map(q=>cost[q.j])))}
      const v=size(S)*u;upperMemo.set(key,v);return v}
    function feat(S,h,q){const c=C(S),ca=C(q.a),cb=C(q.b),g=(size(q.a)*ca+size(q.b)*cb)/size(S)-c;return [1,g,g-cost[q.j],c/32,h/4,cost[q.j],Math.abs(ca-cb)/32,splits(S).length/8]}
    function solve(S,known,h,mode="exact"){const key=[S,h,mode].join(":");if(memo.has(key))return memo.get(key);const n=size(S);let best={v:n*C(S),a:-1};
      if(h){let opts=splits(S);if(mode!=="exact"){opts=opts.map(q=>{charge("arcs");const x=feat(S,h,q);let rank=x[2];if(mode==="learned"){charge("score",x.length);rank+=sum(x.map((z,i)=>z*beta[i]))}return {...q,rank}}).sort((a,b)=>b.rank-a.rank||a.j-b.j)}
        for(const q of opts){charge("arcs");const kn=known|1<<q.j,c=cost[q.j]*n;if(mode!=="exact"&&ub(q.a,kn,h-1,mode==="mandatory")+ub(q.b,kn,h-1,mode==="mandatory")-c<=best.v){pruned++;continue}
          const v=solve(q.a,kn,h-1,mode).v+solve(q.b,kn,h-1,mode).v-c;if(v>best.v)best={v,a:q.j}}}
      memo.set(key,best);return best}
    function compile(arm){const p=new Map();function walk(S,known,h){charge("assembly");let j=-1;if(h&&arm!=="stop"){if(["exact","bb","mandatory","learned","two_step"].includes(arm))j=solve(S,known,arm==="two_step"?Math.min(h,2):h,({bb:"analytic",mandatory:"mandatory",learned:"learned"})[arm]||"exact").a;else{let best=arm==="forced"?-Infinity:size(S)*C(S);for(const q of splits(S)){charge("arcs");const v=size(q.a)*C(q.a)+size(q.b)*C(q.b)-size(S)*cost[q.j];if(v>best){best=v;j=q.j}}}}p.set(`${S}:${h}`,j);C(S);if(j>=0){walk(S&~qs[j],known|1<<j,h-1);walk(S&qs[j],known|1<<j,h-1)}}walk(all,0,w.h);return p}
    function truncated(d,mode){const p=new Map();function walk(S,known,h,left){charge("assembly");const j=left?solve(S,known,left,mode).a:-1;p.set(`${S}:${h}`,j);if(j>=0){walk(S&~qs[j],known|1<<j,h-1,left-1);walk(S&qs[j],known|1<<j,h-1,left-1)}}walk(all,0,w.h,d);return p}
    function hierarchy(price,D,learned){const base=C(all);charge("assembly");const baseUnits=units(),limit=price?baseUnits+Math.floor(D/price):Infinity;let L=base,U=Math.max(L,plan.length-Math.min(...cost)),p=new Map([[`${all}:${w.h}`,-1]]),stages=[];
      for(let d=1;d<=w.h;d++){if(units()+1>limit)break;charge("gates");if(U===L||price&&U-L<=price)break;const before=units();cap=price?Math.min(limit,before+Math.floor((U-L)/price)):Infinity;const mode=d===1?"exact":learned&&d===w.h?"learned":"analytic";
        try{const v=solve(all,0,d,mode).v/N,q=truncated(d,mode);if(v>L){L=v;p=q}if(d===w.h)U=L;stages.push({depth:d,mode,status:"complete",increment:units()-before,value:v})}
        catch(e){if(e!==exhausted)throw e;stages.push({depth:d,mode,status:"aborted",increment:units()-before});break}
        finally{cap=Infinity}}
      assert(!price||price*(units()-baseUnits)<=D+1e-8);return {p,info:{baseline:base,lower:L,upper:U,baseUnits,stages,aborted:stages.some(z=>z.status==="aborted")}}}
    function training(){solve(all,0,w.h);const out=[];for(const key of [...memo.keys()]){const [s,h0]=key.split(":"),S=BigInt(s),h=+h0;if(!h)continue;const known=qs.reduce((z,q,j)=>z|(!(S&q&&S&~q)?1<<j:0),0),n=size(S);for(const q of splits(S)){const x=feat(S,h,q),v=(solve(q.a,known|1<<q.j,h-1).v+solve(q.b,known|1<<q.j,h-1).v)/n-cost[q.j]-C(S);out.push({x,y:v-x[2]})}}return out}
    function stats(){return {units:units(),work:{...work},states:memo.size,pruned}}
    return {compile,hierarchy,training,stats}
  }
  function score(w,p){let plan=0,test=0,calls=0,cert=0;for(let x=0;x<w.N;x++){let S=w.all,h=w.h,c=0;while(p.get(`${S}:${h}`)>=0){const j=p.get(`${S}:${h}`);assert(h);S=x>>j&1?S&w.qs[j]:S&~w.qs[j];h--;c+=w.cost[j];calls++}assert(p.has(`${S}:${h}`)&&S&(1n<<BigInt(x)));plan+=w.plan.reduce((z,f)=>z+Number(!(S&f)||(S&f)===S),0)-c;
      for(const f of w.test){const z=S&f;if(!z||z===S){assert(Number(z===S)===Number(!!(f&(1n<<BigInt(x)))));test++;cert++}}test-=3*c}return {plan:plan/w.N,test:test/(3*w.N),calls:calls/w.N,certificates:cert}}
  function fit(rows){const d=rows[0].x.length,A=Array.from({length:d},()=>Array(d+1).fill(0));for(const {x,y} of rows)for(let i=0;i<d;i++){for(let j=0;j<d;j++)A[i][j]+=x[i]*x[j]/rows.length;A[i][d]+=x[i]*y/rows.length}for(let i=1;i<d;i++)A[i][i]+=.03;
    for(let i=0;i<d;i++){let p=i;for(let j=i+1;j<d;j++)if(Math.abs(A[j][i])>Math.abs(A[p][i]))p=j;[A[i],A[p]]=[A[p],A[i]];const v=A[i][i];assert(Math.abs(v)>1e-12);A[i]=A[i].map(a=>a/v);for(let j=0;j<d;j++)if(i!==j){const z=A[j][i];A[j]=A[j].map((a,k)=>a-z*A[i][k])}}return A.map(r=>r[d])}
  const make=(s,start,n)=>Array.from({length:n},(_,i)=>world(start+i,s)),train=make("train",25001,32),dev=make("dev",25101,16),pilot=make("pilot",25201,48),labels=train.flatMap(w=>engine(w).training()),beta=fit(labels);
  const fixed=["stop","greedy","forced","two_step","exact","bb","mandatory","learned"],hier=["hierarchy","hierarchy_analytic"],prices=[0,.0001,.001,.005,.02],timing={};let boundChecks=0,exactChecks=0;
  function run(w,a,price=0,D=2,time=false){const t0=time&&collectTiming?Date.now():0,e=engine(w,beta),z=hier.includes(a)?e.hierarchy(price,D,a==="hierarchy"):{p:e.compile(a),info:{}},dt=time&&collectTiming?Date.now()-t0:0;if(time&&collectTiming){const k=hier.includes(a)?a+":"+price:a;timing[k]=(timing[k]||0)+dt}
    const r={...score(w,z.p),...e.stats(),policyStates:z.p.size,...z.info};if(hier.includes(a))assert(Math.abs(r.plan-r.lower)<1e-10);return r}
  const limits={};for(const price of prices){const v=[.5,1,2,4].map(D=>({D,value:mean(dev.map(w=>{const r=run(w,"hierarchy",price,D);return r.test-price*r.units}))}));limits[price]={chosen:v.reduce((a,b)=>b.value>a.value?b:a).D,dev:v}}
  function collect(ws,time){return ws.map(w=>{const F=Object.fromEntries(fixed.map(a=>[a,run(w,a,0,2,time)]));for(const a of ["bb","mandatory","learned"]){assert(F[a].plan===F.exact.plan);exactChecks++}
      const levels={};for(const p of prices){levels[p]={};for(const a of hier){const z=run(w,a,p,limits[p].chosen,time);assert(z.lower<=F.exact.plan&&F.exact.plan<=z.upper);boundChecks+=2;if(p)assert(z.plan-p*z.units>=z.baseline-p*z.baseUnits-limits[p].chosen-1e-8);levels[p][a]=z}}
      return {root:w.root,family:w.family,m:w.m,h:w.h,fixed:F,levels}})}
  const d=collect(dev,false),p=collect(pilot,true);
  function summarize(rows){return Object.fromEntries(prices.map(price=>[price,Object.fromEntries([...fixed,...hier].map(a=>{const r=rows.map(x=>hier.includes(a)?x.levels[price][a]:x.fixed[a]);return [a,{plan:mean(r.map(z=>z.plan)),test:mean(r.map(z=>z.test)),net:mean(r.map(z=>z.test-price*z.units)),units:mean(r.map(z=>z.units)),states:mean(r.map(z=>z.states)),pruned:mean(r.map(z=>z.pruned)),calls:mean(r.map(z=>z.calls)),aborts:r.filter(z=>z.aborted).length}]}))]))}
  const ds=summarize(d),ps=summarize(p),chosen=Object.fromEntries(prices.map(price=>[price,[...fixed,...hier].reduce((a,b)=>ds[price][b].net>ds[price][a].net?b:a)]));
  return {receipt:{evidence:"synthetic development; exact finite bounds, trained ridge search ordering; priced counters not CPU time",roots:{train:32,dev:16,pilot:48},trainingLabels:labels.length,beta,limits,exactChecks,boundChecks,chosen,dev:ds,pilot:ps,rows:{dev:d,pilot:p},limitations:"explicit truth masks, uniform product prior; masks and training uncharged; units count uncached coverage inspections, query arcs including ranking, bound computations, mandatory scans, linear score terms, gates and policy assembly. Split/mass/cache overhead and arithmetic cost incompletely counted. Root sets public development; no pretrained model or confirmation."},timing:collectTiming?{totalMs:timing,rootCount:48,contract:"Date.now coarse wall clock, one serial compile per pilot root and arm; includes engine construction, policy search and assembly; excludes generation, scoring and training; no decisions depend on timing"}:null}
}
