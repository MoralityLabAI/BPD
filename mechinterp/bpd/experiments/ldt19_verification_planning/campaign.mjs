/* LDT19 exact finite stationary version-space query planning. */
export function campaign(){
  const assert=(p,m)=>{if(!p)throw Error(m||"assertion failed")};
  const pop=x=>{let n=0;while(x){x&=x-1n;n++}return n};
  const rng=seed=>{let x=seed>>>0;return n=>{x^=x<<13;x^=x>>>17;x^=x<<5;return (x>>>0)%n}};
  const ref={T:[[0,1,1,0,0,3,3,0],[0,1,0,1,1,2,2,1],[3,2,3,2,1,2,1,2],[3,2,2,3,0,3,0,3]],Y:[0,0,1,0],start:0};
  function words(R,n,L,k,exclude=new Set()){const rows=[];while(rows.length<n){const w=Array.from({length:L},()=>R(k)),key=w.join(",");if(!exclude.has(key)){exclude.add(key);rows.push(w)}}return rows}
  function world(root){
    const R=rng(20261130+root*7919),m=6,cells=[],T=ref.T.flat(),used=new Set();
    while(cells.length<m){let i=R(T.length);if(used.has(i))continue;used.add(i);let a=T[i],b=R(3);if(b>=a)b++;cells.push({s:Math.floor(i/8),a:i%8,options:R(2)?[a,b]:[b,a]})}
    const length=6+R(13),seen=new Set(),plan=words(R,32,length,8,seen),test=words(R,32,length,8,seen);
    return {root,...ref,cells,plan,test,cost:1,h:3};
  }
  function prepare(w){
    const {T,Y,start,cells}=w,n=1<<cells.length,all=(1n<<BigInt(n))-1n,qs=cells.map((_,i)=>{let mask=0n;for(let t=0;t<n;t++)if(t>>i&1)mask|=1n<<BigInt(t);return mask});
    const tables=Array.from({length:n},(_,i)=>{const t=T.map(r=>r.slice());cells.forEach((c,j)=>t[c.s][c.a]=c.options[i>>j&1]);return t});
    function outputMasks(ws){return ws.map(word=>{let mask=0n;for(let i=0;i<n;i++){let s=start;for(const a of word)s=tables[i][s][a];if(Y[s])mask|=1n<<BigInt(i)}return mask})}
    const plan=outputMasks(w.plan),test=outputMasks(w.test),mass=new Map();
    function size(S){if(!mass.has(S))mass.set(S,pop(S));return mass.get(S)}
    const cov=(S,ms)=>ms.reduce((z,M)=>z+Number((S&M)===0n||(S&M)===S),0);
    const available=S=>qs.map((Q,j)=>({j,a:S&~Q,b:S&Q})).filter(q=>q.a&&q.b);
    return {w,n,all,qs,tables,plan,test,size,cov,available}
  }
  function solve(P){
    const {all,size,cov,available,plan,w}=P,C=w.cost,cache=new Map(),worstCache=new Map();
    function dp(S,h){const key=S+":"+h;if(cache.has(key))return cache.get(key);const N=size(S),base=cov(S,plan)*N;let out={v:base,a:-1};
      if(h)for(const {j,a,b} of available(S)){const v=dp(a,h-1).v+dp(b,h-1).v-C*N;if(v>out.v)out={v,a:j}}
      cache.set(key,out);return out}
    function robust(S,h){const key=S+":"+h;if(worstCache.has(key))return worstCache.get(key);let best={v:cov(S,plan),a:-1};
      if(h)for(const {j,a,b} of available(S)){const v=Math.min(robust(a,h-1).v,robust(b,h-1).v)-C;if(v>best.v)best={v,a:j}}worstCache.set(key,best);return best}
    function greedy(S,h,force=false){if(!h)return -1;const N=size(S),base=cov(S,plan)*N;let a=-1,best=force?-Infinity:base;
      for(const q of available(S)){const v=size(q.a)*cov(q.a,plan)+size(q.b)*cov(q.b,plan)-C*N;if(v>best){best=v;a=q.j}}return a}
    function fixedValue(mask){const groups=new Map();for(let i=0;i<P.n;i++){const g=i&mask;groups.set(g,(groups.get(g)||0n)|(1n<<BigInt(i)))}return [...groups.values()].reduce((s,S)=>s+size(S)*(cov(S,plan)-C*pop(BigInt(mask))),0)}
    let fixed={mask:0,v:fixedValue(0)};for(let m=1;m<P.n;m++)if(pop(BigInt(m))<=w.h){const v=fixedValue(m);if(v>fixed.v)fixed={mask:m,v}}
    const R=rng(w.root+2027),randomOrder=Array.from({length:w.cells.length},(_,i)=>i);for(let i=randomOrder.length-1;i>0;i--){const j=R(i+1);[randomOrder[i],randomOrder[j]]=[randomOrder[j],randomOrder[i]]}
    function run(arm,truth){
      let S=all,h=w.h,calls=0;
      while(h){let j=-1;if(arm==="adaptive")j=dp(S,h).a;else if(arm==="robust")j=robust(S,h).a;else if(arm==="greedy")j=greedy(S,h);else if(arm==="greedy_forced")j=greedy(S,h,true);else if(arm==="fixed")j=available(S).find(q=>fixed.mask>>q.j&1)?.j??-1;else if(arm==="random")j=randomOrder.find(j=>available(S).some(q=>q.j===j))??-1;
        if(j<0)break;S=truth>>j&1?S&P.qs[j]:S&~P.qs[j];calls++;h--}
      assert(S&(1n<<BigInt(truth)));
      for(const M of P.test){let C=(S&M)===0n?0:(S&M)===S?1:-1;if(C>=0)assert(C===Number(!!(M&(1n<<BigInt(truth)))));}
      return {cert:cov(S,P.test),plan:cov(S,plan),calls,net:cov(S,P.test)-C*calls,planNet:cov(S,plan)-C*calls}
    }
    const arms=["stop","random","greedy","greedy_forced","fixed","robust","adaptive"],metrics={};
    for(const arm of arms){const rows=Array.from({length:P.n},(_,i)=>run(arm,i));metrics[arm]={sumCert:rows.reduce((z,r)=>z+r.cert,0),sumCalls:rows.reduce((z,r)=>z+r.calls,0),sumNet:rows.reduce((z,r)=>z+r.net,0),sumPlanNet:rows.reduce((z,r)=>z+r.planNet,0),worstPlanNet:Math.min(...rows.map(r=>r.planNet)),actualReference:rows[w.cells.reduce((s,c,i)=>s|((c.options.indexOf(w.T[c.s][c.a])===1?1:0)<<i),0)]}}
    assert(metrics.adaptive.sumPlanNet===dp(all,w.h).v);assert(metrics.robust.worstPlanNet===robust(all,w.h).v);assert(metrics.adaptive.sumPlanNet>=metrics.fixed.sumPlanNet&&metrics.adaptive.sumPlanNet>=metrics.greedy.sumPlanNet);
    return {metrics,cacheStates:cache.size,worstCacheStates:worstCache.size,optimalFirst:dp(all,w.h).a,greedyFirst:greedy(all,w.h)};
  }
  // A gate cell chooses one of two downstream cells. Certify word [0,1].
  // The unobserved branch has no value for this task. Every one-step query is valueless.
  const witness={root:0,T:[[1,0],[1,3],[2,3],[3,3],[4,4]],Y:[0,0,0,0,1],start:0,
    cells:[{s:0,a:0,options:[1,2]},{s:1,a:1,options:[3,4]},{s:2,a:1,options:[3,4]}],plan:Array.from({length:4},()=>[0,1]),test:Array.from({length:4},()=>[0,1]),cost:1,h:2};
  const wp=prepare(witness),wr=solve(wp);assert(wr.optimalFirst===0&&wr.greedyFirst===-1);assert(wr.metrics.adaptive.sumNet===16&&wr.metrics.fixed.sumNet===0);assert(wr.metrics.adaptive.sumCert===32&&wr.metrics.adaptive.sumCalls===16);
  // Independent tree enumeration on the witness and 16 tiny random variants, horizon 2:
  // explicit hypothesis lists rather than bitsets and independent aggregation.
  function brute(w,P){
    const ids=Array.from({length:P.n},(_,i)=>i);
    function coverage(H){return w.plan.filter(word=>{const vals=H.map(i=>{let s=w.start;for(const a of word)s=P.tables[i][s][a];return w.Y[s]});return vals.every(v=>v===vals[0])}).length}
    function rec(H,remaining,h){let values=[coverage(H)*H.length];if(h)for(const j of remaining){const A=H.filter(i=>!(i>>j&1)),B=H.filter(i=>i>>j&1);if(A.length&&B.length)for(const a of rec(A,remaining.filter(i=>i!==j),h-1))for(const b of rec(B,remaining.filter(i=>i!==j),h-1))values.push(a+b-w.cost*H.length)}return values}
    return Math.max(...rec(ids,w.cells.map((_,i)=>i),w.h));
  }
  assert(brute(witness,wp)===wr.metrics.adaptive.sumPlanNet);let bruteChecks=1;
  for(let i=1;i<=16;i++){const w=world(i);w.cells=w.cells.slice(0,3);w.h=2;const p=prepare(w),r=solve(p);assert(brute(w,p)===r.metrics.adaptive.sumPlanNet);bruteChecks++}
  const rows=[];for(let root=19001;root<19065;root++){const w=world(root);rows.push({root,...solve(prepare(w))})}
  const arms=Object.keys(rows[0].metrics),den=rows.length*64,agg={};for(const arm of arms){const R=rows.map(r=>r.metrics[arm]),mean=k=>R.reduce((s,x)=>s+x[k],0)/den;agg[arm]={meanCertified:mean("sumCert"),meanQueries:mean("sumCalls"),meanNet:mean("sumNet"),meanPlanningNet:mean("sumPlanNet"),referenceMeanNet:R.reduce((s,x)=>s+x.actualReference.net,0)/rows.length,referenceMeanCertified:R.reduce((s,x)=>s+x.actualReference.cert,0)/rows.length}}
  return {evidence:"exact synthetic stationary-completion version spaces; uniform finite prior, unit query cost in certified-word equivalents; no neural or native BPD experiment",rootCount:rows.length,completionCount:64,planningWords:32,testWords:32,budget:3,bruteChecks,witness:{world:witness,result:wr},summary:agg,certificateTruthChecks:rows.length*64*32*arms.length,rows}
}
