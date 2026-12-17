/* LDT25A: automatic gate discovery and content-verified fragment cache. */
export function campaign(){
 const ok=(b,m="assert")=>{if(!b)throw Error(m)},sum=a=>a.reduce((x,y)=>x+y,0),mean=a=>sum(a)/a.length;
 const pop=x=>{let n=0;while(x){x&=x-1n;n++}return n};
 function rng(seed){let x=seed>>>0;return n=>{x^=x<<13;x^=x>>>17;x^=x<<5;return (x>>>0)%n}}
 function shuffle(a,R){a=a.slice();for(let i=a.length-1;i>0;i--){let j=R(i+1);[a[i],a[j]]=[a[j],a[i]]}return a}
 function sort(a,cmp){for(let i=1;i<a.length;i++){let x=a[i],j=i;while(j>0&&cmp(a[j-1],x)>0){a[j]=a[j-1];j--}a[j]=x}return a}
 const universes=new Map();
 function U(m){if(universes.has(m))return universes.get(m);const N=2**m,all=(1n<<BigInt(N))-1n,qs=Array.from({length:m},(_,j)=>{let q=0n;for(let x=0;x<N;x++)if(x>>j&1)q|=1n<<BigInt(x);return q}),u={m,N,all,qs};universes.set(m,u);return u}
 function mask(u,f){let z=0n;for(let x=0;x<u.N;x++)if(f(x))z|=1n<<BigInt(x);return z}
 function bank(R,u,n,kind){return Array.from({length:n},()=>{const v=shuffle(Array.from({length:u.m},(_,i)=>i),R),k=1+R(Math.min(u.m,4)),t=kind==="mixed"?R(4):kind==="parity"?1:kind==="and"?2:3,neg=R(2);return mask(u,x=>{const b=i=>x>>i&1;return (t===0?0:t===1?v.slice(0,k).reduce((a,j)=>a^b(j),0):t===2?Number(v.slice(0,k).every(i=>b(i))):b(v[b(v[0])?2:1]))^neg})})}
 function embed(x,g,b){return (x&((1<<g)-1))|((x>>g)<<(g+1))|(b<<g)}
 function join(u,g,a,b){let z=0n;for(let x=0;x<u.N/2;x++){if(a&(1n<<BigInt(x)))z|=1n<<BigInt(embed(x,g,0));if(b&(1n<<BigInt(x)))z|=1n<<BigInt(embed(x,g,1))}return z}
 function session(seed,shared,len,train=false){
  const R=rng(seed*8191+20261130),u=U(train?5+R(2):6+R(2)),r=U(u.m-1),c=Array.from({length:r.m},()=>1+R(2)),kind=train?["mixed","parity","and"][seed%3]:["mixed","parity","and","mux"][seed%4];
  const banks=Array.from({length:8},()=>bank(R,r,24,kind)),tests=Array.from({length:8},()=>bank(R,r,48,kind)),events=[];
  for(let t=0;t<len;t++){
   if(shared&&t&&R(100)<18){events.push(events[R(events.length)]);continue}
   const g=R(u.m),a=R(8),b=R(8),cost=c.slice();cost.splice(g,0,1+R(2));
   const p0=shuffle(shared?banks[a]:bank(R,r,24,kind),R),p1=shuffle(shared?banks[b]:bank(R,r,24,kind),R),t0=shuffle(shared?tests[a]:bank(R,r,48,kind),R),t1=shuffle(shared?tests[b]:bank(R,r,48,kind),R);
   const combine=(x,y)=>x.map((f,i)=>join(u,g,R(2)?r.all^f:f,R(2)?r.all^y[i]:y[i]));
   events.push({...u,id:seed+":"+t,h:3,cost,plan:combine(p0,p1),test:combine(t0,t1),hiddenGate:g,kind})
  }return {seed,shared,events,kind}
 }
 const work=()=>({group:0,inspect:0,arcs:0,assembly:0,feature:0,score:0,cofactor:0,signature:0,lookup:0,store:0,eviction:0,history:0});
 const units=w=>sum(Object.values(w));
 function weights(u,fs,w){const F=new Map();for(const f of fs){w.group++;const z=f<(u.all^f)?f:u.all^f;F.set(z,(F.get(z)||0)+1)}return F}
 function compile(u,cost,fs,h,mode,w){
  const F=weights(u,fs,w),cv=new Map(),memo=new Map();
  function C(S){if(!cv.has(S)){let z=0;for(const [f,n] of F){w.inspect++;const a=S&f;if(!a||a===S)z+=n}cv.set(S,z)}return cv.get(S)}
  function solve(S,d){const k=S+":"+d;if(memo.has(k))return memo.get(k);const n=pop(S);let best={v:n*C(S),j:-1};
   if(d)for(let j=0;j<u.m;j++){const a=S&~u.qs[j],b=S&u.qs[j];if(!a||!b)continue;w.arcs++;const v=(mode==="greedy"?pop(a)*C(a)+pop(b)*C(b):solve(a,d-1).v+solve(b,d-1).v)-n*cost[j];if(v>best.v)best={v,j}}
   memo.set(k,best);return best
  }
  function tree(S,d){w.assembly++;const r=solve(S,d);if(r.j<0)return {j:-1,n:1};const a=tree(S&~u.qs[r.j],d-1),b=tree(S&u.qs[r.j],d-1);return {j:r.j,a,b,n:1+a.n+b.n}}
  const t=tree(u.all,h);return {tree:t,value:solve(u.all,h).v/u.N}
 }
 // Ungrouped independent reference, with conditional weights computed by direct enumeration.
 function oracle(u,cost,fs,h){
  const memo=new Map();
  function solve(S,d){const k=S+":"+d;if(memo.has(k))return memo.get(k);let n=pop(S),C=fs.filter(f=>!(S&f)||(S&f)===S).length,best=n*C;if(d)for(let j=0;j<u.m;j++){const a=S&~u.qs[j],b=S&u.qs[j];if(a&&b)best=Math.max(best,solve(a,d-1)+solve(b,d-1)-n*cost[j])}memo.set(k,best);return best}
  return solve(u.all,h)/u.N
 }
 function evaluate(u,cost,fs,h,t){
  let total=0,calls=0,cert=0;
  for(let x=0;x<u.N;x++){let S=u.all,d=h,c=0,z=t;while(z.j>=0){const j=z.j;ok(d>0&&(S&u.qs[j])&&(S&~u.qs[j]),"invalid query");S=x>>j&1?S&u.qs[j]:S&~u.qs[j];c+=cost[j];calls++;d--;z=x>>j&1?z.b:z.a}ok(S&(1n<<BigInt(x)));let n=0;for(const f of fs){const p=S&f;if(!p||p===S){ok(Number(p===S)===Number(!!(f&(1n<<BigInt(x)))));n++;cert++}}total+=n-c*fs.length/24}
  return {value:total/u.N*24/fs.length,calls:calls/u.N,cert}
 }
 function cofactor(u,f,j,b,w){let z=(f>>BigInt(b*2**j))&(u.all^u.qs[j]);w.cofactor+=2;for(let k=j+1;k<u.m;k++){z=(z&~u.qs[k])|((z&u.qs[k])>>BigInt(2**(k-1)));w.cofactor+=4}ok(z<=U(u.m-1).all);return z}
 function residual(wd,g,b,w,needKey=true){const u=U(wd.m-1),cost=wd.cost.filter((_,i)=>i!==g),fs=wd.plan.map(f=>cofactor(wd,f,g,b,w)),F=new Map();let offset=0,key=null;
  if(needKey){for(const f of fs){w.signature++;if(!f||f===u.all){offset++;continue}const z=f<(u.all^f)?f:u.all^f;F.set(z,(F.get(z)||0)+1)}
   const p=sort([...F],(a,b)=>{w.signature++;return a[0]<b[0]?-1:a[0]>b[0]?1:0});key=["v1",u.m,wd.h-1,cost.join(","),...p.map(([f,n])=>f.toString(16)+":"+n)].join("/");w.signature+=key.length
  }return {u,cost,fs,key,offset}
 }
 function profiles(wd,w,history){const {m,qs,all,N}=wd,rows=[];
  for(let j=0;j<m;j++){let inf=0,active=0,c0=0,c1=0,bias=0,H0=new Map(),H1=new Map();const low=all^qs[j],hi=qs[j];
   for(const f of wd.plan){w.feature+=4;const z=pop((f^(f>>BigInt(2**j)))&low),a=pop(f&low),b=pop(f&hi);inf+=z;active+=Number(z>0);c0+=Number(a===0||a===N/2);c1+=Number(b===0||b===N/2);const x=Math.min(a,N/2-a),y=Math.min(b,N/2-b);bias+=x+y;if(history){H0.set(x,(H0.get(x)||0)+1);H1.set(y,(H1.get(y)||0)+1);w.history+=2}}
   const fp=H=>{const a=sort([...H],(a,b)=>{w.history++;return a[0]-b[0]});const k=[m-1,wd.h-1,wd.cost.filter((_,i)=>i!==j).join(","),...a.map(([v,n])=>v+":"+n)].join("/");w.history+=k.length;return k};
   const x=[1,inf/(24*N/2),active/24,(c0+c1)/48,Math.abs(c0-c1)/24,bias/(24*N/2),wd.cost[j],Math.min(c0,c1)/24];
   rows.push({j,x,fp:history?[fp(H0),fp(H1)]:[],immediate:(c0+c1)/2-wd.cost[j],influence:x[1]})
  }return rows
 }
 function fit(rows){const d=rows[0].x.length,M=Array.from({length:d},()=>Array(d+1).fill(0));
  for(const r of rows)for(let i=0;i<d;i++){for(let j=0;j<d;j++)M[i][j]+=r.x[i]*r.x[j]/rows.length;M[i][d]+=r.x[i]*r.y/rows.length}for(let i=1;i<d;i++)M[i][i]+=.01;
  for(let i=0;i<d;i++){let p=i;for(let j=i+1;j<d;j++)if(Math.abs(M[j][i])>Math.abs(M[p][i]))p=j;[M[p],M[i]]=[M[i],M[p]];let v=M[i][i];ok(Math.abs(v)>1e-10);M[i]=M[i].map(x=>x/v);for(let j=0;j<d;j++)if(j!==i){const z=M[j][i];M[j]=M[j].map((x,k)=>x-z*M[i][k])}}
  return M.map(r=>r[d])
 }
 let cofactorChecks=0;for(let s=0;s<10;s++){const u=U(3+s%5),R=rng(903+s),f=mask(u,()=>R(2));for(let g=0;g<u.m;g++)for(const b of [0,1]){const z=cofactor(u,f,g,b,work());for(let x=0;x<u.N/2;x++){ok(Number(!!(z&(1n<<BigInt(x))))===Number(!!(f&(1n<<BigInt(embed(x,g,b))))));cofactorChecks++}}}
 const training=[];for(let s=36001;s<36009;s++){const d=session(s,true,24,true);for(const w of d.events)for(const r of profiles(w,work(),false))training.push({x:r.x,y:Number(r.j===w.hiddenGate)})}
 const beta=fit(training),pred=x=>sum(x.map((v,i)=>v*beta[i]));
 class LRU{
  constructor(cap){this.cap=cap;this.used=0;this.map=new Map()}
  get(k,w){w.lookup++;const v=this.map.get(k);if(!v)return null;this.map.delete(k);this.map.set(k,v);return v}
  put(k,v,w){const n=v.tree.n;if(n>this.cap)return;if(this.map.has(k)){this.used-=this.map.get(k).tree.n;this.map.delete(k)}while(this.used+n>this.cap){const a=this.map.keys().next().value;this.used-=this.map.get(a).tree.n;this.map.delete(a);w.eviction++}this.map.set(k,v);this.used+=n;w.store+=n;ok(this.used<=this.cap)}
 }
 function lift(t,g,w){w.assembly++;if(t.j<0)return {j:-1,n:1};const a=lift(t.a,g,w),b=lift(t.b,g,w);return {j:t.j+(t.j>=g?1:0),a,b,n:1+a.n+b.n}}
 const modes=["greedy","exact","whole_handle","known_cold","known_cache","immediate_cache","influence_cache","learned_cold","learned_cache","history_cache"];
 function run(data,cap,alpha,admit,selected=modes){
  const O=new Map(),arms={},checks={hits:0,root:0,cert:0};
  function optimum(wd){if(!O.has(wd.id))O.set(wd.id,oracle(wd,wd.cost,wd.plan,wd.h));return O.get(wd.id)}
  for(const mode of selected){const cache=new LRU(cap),freq=new Map(),seen=new Map(),rows=[];
   for(const wd of data.events){const w=work();let tree=null,g=-1,hit=0,cross=0,build=0,pv=null;
    if(mode==="greedy"||mode==="exact"){tree=compile(wd,wd.cost,wd.plan,wd.h,mode,w).tree;build++}
    else if(mode==="whole_handle"){
     const key="issued/"+wd.id;w.signature+=key.length;if(!seen.has(key)){seen.set(key,1);w.signature+=sum(wd.plan.map(f=>f.toString(16).length+1))}
     const old=cache.get(key,w);if(old){tree=old.tree;hit++}else{tree=compile(wd,wd.cost,wd.plan,wd.h,"exact",w).tree;build++;cache.put(key,{tree,origin:wd.id},w)}
    }else{
     const pr=mode.startsWith("known")?null:profiles(wd,w,mode==="history_cache");
     if(mode.startsWith("known"))g=wd.hiddenGate;
     else{let best=-Infinity;for(const r of pr){let v;if(mode==="immediate_cache")v=r.immediate;else if(mode==="influence_cache")v=r.influence;else{w.score+=r.x.length;v=pred(r.x);if(mode==="history_cache"){for(const k of r.fp){w.history++;v+=alpha*Math.log1p(freq.get(k)||0)}}}if(v>best){best=v;g=r.j}}}
     const cacheOn=!mode.endsWith("_cold"),branches=[];
     for(const b of [0,1]){
      const r=residual(wd,g,b,w,cacheOn),key=r.key;let found=null;
      if(cacheOn){found=cache.get(key,w);w.history++;seen.set(key,(seen.get(key)||0)+1)}
      let v,t;
      if(found){hit++;cross+=Number(found.origin!==wd.id);t=found.tree;v=found.relative+r.offset;const realized=evaluate(r.u,r.cost,r.fs,wd.h-1,t).value;ok(realized===oracle(r.u,r.cost,r.fs,wd.h-1)&&v===realized,"cache hit mismatch");checks.hits++}
      else{const z=compile(r.u,r.cost,r.fs,wd.h-1,"exact",w);t=z.tree;v=z.value;build++;if(cacheOn&&(seen.get(key)||0)>=admit)cache.put(key,{tree:t,relative:v-r.offset,origin:wd.id},w)}
      branches.push({tree:t,v});
     }
     if(mode==="history_cache")for(const k of pr[g].fp){w.history++;freq.set(k,(freq.get(k)||0)+1)}
     w.inspect+=wd.plan.length;const stop=wd.plan.filter(f=>!f||f===wd.all).length,value=(branches[0].v+branches[1].v)/2-wd.cost[g];w.assembly++;
     if(value>stop){const a=lift(branches[0].tree,g,w),b=lift(branches[1].tree,g,w);tree={j:g,a,b,n:1+a.n+b.n};pv=value}else{tree={j:-1,n:1};pv=stop}
    }
    const p=evaluate(wd,wd.cost,wd.plan,wd.h,tree),q=evaluate(wd,wd.cost,wd.test,wd.h,tree),opt=optimum(wd);ok(p.value<=opt);if(pv!==null){ok(p.value===pv);checks.root++}if(mode==="exact"||mode==="whole_handle"){ok(p.value===opt);checks.root++}checks.cert+=p.cert+q.cert;
    rows.push({id:wd.id,gate:g,correctGate:g===wd.hiddenGate,hit,cross,build,work:units(w),components:w,plan:p.value,gross:q.value,regret:opt-p.value,calls:q.calls,slots:cache.used});
   }
   arms[mode]={};for(const k of ["hit","cross","build","work","plan","gross","regret","calls"])arms[mode][k]=sum(rows.map(r=>r[k]));arms[mode].gateAccuracy=mode.includes("cache")||mode.includes("cold")?mean(rows.map(r=>Number(r.correctGate))):null;arms[mode].rows=rows
  }return {seed:data.seed,shared:data.shared,kind:data.kind,checks,arms}
 }
 const dev=Array.from({length:4},(_,i)=>session(36101+i,i%2===0,24,false)),trials=[];
 for(const alpha of [0,.15,.5])for(const admit of [1,2]){const z=dev.map(d=>run(d,128,alpha,admit,["history_cache"]).arms.history_cache);trials.push({alpha,admit,net:mean(z.map(a=>a.gross-.001*a.work))})}
 const choice=trials.reduce((a,b)=>b.net>a.net?b:a),rows=[];
 for(const shared of [true,false])for(let s=36201;s<36207;s++)rows.push(run(session(s,shared,36),128,choice.alpha,choice.admit));
 const summary={};
 for(const shared of [true,false]){const r=rows.filter(x=>x.shared===shared),arms={};for(const a of modes){const z=r.map(x=>x.arms[a]),v={};for(const k of ["hit","cross","build","work","plan","gross","regret","calls"])v[k]=mean(z.map(q=>q[k]));v.gateAccuracy=z[0].gateAccuracy===null?null:mean(z.map(q=>q.gateAccuracy));for(const p of [.0001,.001,.005])v["net_"+p]=mean(z.map(q=>q.gross-p*q.work));arms[a]=v}summary[shared?"shared":"unrelated"]=arms}
 const compact=rows.map(r=>({...r,arms:Object.fromEntries(Object.entries(r.arms).map(([a,{rows,...v}])=>[a,v]))}));
 return {evidence:"executed synthetic gate discovery and content-verified subtree reuse; no neural or measured latency",cofactorChecks,trainingExamples:training.length,beta,devTrials:trials,choice,config:{trainSessions:8,devSessions:4,pilotSessionsPerPanel:6,requests:36,cacheSlots:128},summary,checks:{hits:sum(rows.map(r=>r.checks.hits)),root:sum(rows.map(r=>r.checks.root)),cert:sum(rows.map(r=>r.checks.cert))},rows:compact,trace:rows.filter(r=>r.seed===36201),limits:"uniform independent bits; generator supplies common remaining-coordinate order, hidden gate available only in training labels and known-gate controls; mux absent from training families. Keys include residual masks, costs, horizon and fixed prior/contract schema; no trusted bank identities. Whole-task handle is privileged baseline. Hit checks use independent ungrouped oracle. Costs count grouped scans, arcs, assembly, profile inspections/popcount proxy, score terms, cofactor bitwise operations, explicit sorting/key length, history, lookup/store/eviction. BigInt widths, hashing, full storage bytes, generator, fit, independent oracle/evaluation and some bookkeeping unpriced. No actual latency, native intervention or confirmation."}
}
