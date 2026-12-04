/* LDT25A: automatic gate discovery and content-verified fragment cache. */
export function fastDiscovery(){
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
 const A=ok,configs=[4,8,12,24],train=Array.from({length:8},(_,i)=>session(37001+i,true,24,true)),dev=Array.from({length:4},(_,i)=>session(37101+i,i%2===0,24,false)),models={},labels={};
 function sampled(wd,w,n){
   const {m,qs,all,N}=wd,rows=[];
   for(let j=0;j<m;j++){
    let inf=0,active=0,c0=0,c1=0,bias=0;const low=all^qs[j],hi=qs[j];
    for(const f of wd.plan.slice(0,n)){w.feature+=4;const z=pop((f^(f>>BigInt(2**j)))&low),a=pop(f&low),b=pop(f&hi);inf+=z;active+=Number(z>0);c0+=Number(a===0||a===N/2);c1+=Number(b===0||b===N/2);bias+=Math.min(a,N/2-a)+Math.min(b,N/2-b)}
    rows.push({j,x:[1,inf/(n*N/2),active/n,(c0+c1)/(2*n),Math.abs(c0-c1)/n,bias/(n*N/2),wd.cost[j],Math.min(c0,c1)/n],influence:inf/(n*N/2)});
   }return rows;
 }
 for(const n of configs){
  const r=[];for(const s of train)for(const w of s.events)for(const p of sampled(w,work(),n))r.push({x:p.x,y:Number(p.j===w.hiddenGate)});
  models[n]=fit(r);labels[n]=r.length;
 }
 function lift(t,g,w){w.assembly++;if(t.j<0)return {j:-1,n:1};const a=lift(t.a,g,w),b=lift(t.b,g,w);return {j:t.j+(t.j>=g?1:0),a,b,n:1+a.n+b.n}}
 const MOD=(1n<<64n)-1n;
 function fastResidual(wd,g,b,w,key=true,forceCollision=false){
   const u=U(wd.m-1),cost=wd.cost.filter((_,i)=>i!==g),fs=wd.plan.map(f=>cofactor(wd,f,g,b,w)),F=new Map();let offset=0;
   if(!key)return {u,cost,fs,offset,F:null,hash:null,meta:null};
   for(let f of fs){w.signature+=2;if(f===0n||f===u.all){offset++;continue}if(f>(u.all^f))f=u.all^f;F.set(f,(F.get(f)||0)+1)}
   // Order-independent bucket index; equality is separately checked on hits.
   let h=0n;
   for(const [f,n] of F){let z=f^(f>>64n);z=(z*0x9e3779b185ebca87n)&MOD;h=(h+z*BigInt(n))&MOD;w.signature+=7}
   const meta=[u.m,wd.h-1,...cost].join(","),hash=forceCollision?"forced":meta+"/"+h.toString(16);w.signature+=hash.length+meta.length;
   return {u,cost,fs,F,offset,hash,meta}
 }
 function equal(a,b,w){w.lookup++;if(a.meta!==b.meta||a.F.size!==b.F.size)return false;for(const [f,n] of b.F){w.lookup++;if(a.F.get(f)!==n)return false}return true}
 class Index{
   constructor(cap){this.cap=cap;this.used=0;this.map=new Map()}
   get(r,w){w.lookup++;const e=this.map.get(r.hash);if(!e)return {entry:null,collision:false};if(!equal(e,r,w))return {entry:null,collision:true};this.map.delete(r.hash);this.map.set(r.hash,e);return {entry:e,collision:false}}
   put(r,t,v,id,w){const slots=t.n;if(slots>this.cap)return;if(this.map.has(r.hash)){this.used-=this.map.get(r.hash).tree.n;this.map.delete(r.hash)}while(this.used+slots>this.cap){const k=this.map.keys().next().value;this.used-=this.map.get(k).tree.n;this.map.delete(k);w.eviction++}this.map.set(r.hash,{F:r.F,meta:r.meta,tree:t,relative:v-r.offset,origin:id});this.used+=slots;w.store+=slots+r.F.size;A(this.used<=this.cap)}
 }
 function run(data,mode,n,cap=128,forceCollision=false){
   const cache=new Index(cap),O=new Map(),rows=[];let hitChecks=0,rootChecks=0,certChecks=0;
   function opt(w){if(!O.has(w.id))O.set(w.id,oracle(w,w.cost,w.plan,w.h));return O.get(w.id)}
   for(const wd of data.events){
     const w=work();let tree,g=-1,planValue=null,hits=0,cross=0,collisions=0,build=0;
     if(mode==="greedy"||mode==="exact"||mode==="stop"){
       if(mode==="stop"){w.inspect+=wd.plan.length;w.assembly++;tree={j:-1,n:1}}
       else{tree=compile(wd,wd.cost,wd.plan,wd.h,mode,w).tree;build++}
     }else{
       if(mode==="known_cache")g=wd.hiddenGate;
       else{let best=-Infinity;for(const p of sampled(wd,w,n)){const v=mode==="influence_cache"?p.influence:(w.score+=p.x.length,sum(p.x.map((x,i)=>x*models[n][i])));if(v>best){best=v;g=p.j}}}
       const branches=[],cacheOn=mode!=="learned_cold";
       for(const b of [0,1]){
         const r=fastResidual(wd,g,b,w,cacheOn,forceCollision);let old=null;
         if(cacheOn){const z=cache.get(r,w);old=z.entry;collisions+=Number(z.collision)}
         let t,v;
         if(old){t=old.tree;v=old.relative+r.offset;hits++;cross+=Number(old.origin!==wd.id);
           const actual=evaluate(r.u,r.cost,r.fs,wd.h-1,t).value;A(actual===v&&actual===oracle(r.u,r.cost,r.fs,wd.h-1),"unsafe hash reuse");hitChecks++;
         }else{const z=compile(r.u,r.cost,r.fs,wd.h-1,"exact",w);t=z.tree;v=z.value;build++;if(cacheOn)cache.put(r,t,v,wd.id,w)}
         branches.push({tree:t,v});
       }
       w.inspect+=wd.plan.length;const stop=wd.plan.filter(f=>!f||f===wd.all).length,v=(branches[0].v+branches[1].v)/2-wd.cost[g];w.assembly++;
       if(v>stop){const a=lift(branches[0].tree,g,w),b=lift(branches[1].tree,g,w);tree={j:g,a,b,n:1+a.n+b.n};planValue=v}
       else{tree={j:-1,n:1};planValue=stop}
     }
     const p=evaluate(wd,wd.cost,wd.plan,wd.h,tree),q=evaluate(wd,wd.cost,wd.test,wd.h,tree),o=opt(wd);A(p.value<=o);
     if(planValue!==null){A(p.value===planValue);rootChecks++}if(mode==="exact"){A(p.value===o);rootChecks++}certChecks+=p.cert+q.cert;
     rows.push({id:wd.id,g,gate:Number(g===wd.hiddenGate),gross:q.value,plan:p.value,regret:o-p.value,work:units(w),hits,cross,collisions,build,components:w})
   }
   const totals={};for(const k of ["gross","plan","regret","work","hits","cross","collisions","build"])totals[k]=sum(rows.map(r=>r[k]));totals.accuracy=mean(rows.map(r=>r.gate));return {seed:data.seed,kind:data.kind,shared:data.shared,mode,n,totals,hitChecks,rootChecks,certChecks,rows}
 }
 const devAccuracy=configs.map(n=>({n,accuracy:mean(dev.flatMap(d=>d.events.map(w=>{let best=-Infinity,j=-1;for(const p of sampled(w,work(),n)){const z=sum(p.x.map((x,i)=>x*models[n][i]));if(z>best){best=z;j=p.j}}return Number(j===w.hiddenGate)})))}));
 const devCost=configs.map(n=>{const r=dev.map(d=>run(d,"learned_cache",n));return {n,net0001:mean(r.map(x=>x.totals.gross-.0001*x.totals.work)),net001:mean(r.map(x=>x.totals.gross-.001*x.totals.work))}});
 const chosen=devCost.reduce((a,b)=>b.net0001>a.net0001?b:a).n;
 const rows=[],modes=["stop","greedy","exact","known_cache","influence_cache","learned_cold","learned_cache","learned_full"];
 for(const shared of [true,false])for(let s=37201;s<37207;s++){
   const d=session(s,shared,36,false);
   for(const mode of modes){const n=mode==="learned_full"?24:chosen;const r=run(d,mode==="learned_full"?"learned_cache":mode,n);r.mode=mode;rows.push(r)}
 }
 const forced=run(session(37301,true,24,false),"known_cache",chosen,128,true);A(forced.totals.collisions>0,"collision control did not collide");
 const summary={};for(const shared of [true,false]){const arms={};for(const mode of modes){const z=rows.filter(r=>r.shared===shared&&r.mode===mode),v={};for(const k of Object.keys(z[0].totals))v[k]=mean(z.map(r=>r.totals[k]));for(const p of [.0001,.001,.005])v["net_"+p]=mean(z.map(r=>r.totals.gross-p*r.totals.work));arms[mode]=v}summary[shared?"shared":"unrelated"]=arms}
 const {rows:forcedRows,...forcedSummary}=forced;
 return {evidence:"fresh synthetic sampled gate scoring and collision-verified unordered indexing; no measured latency or native model claim",config:{trainSessions:8,devSessions:4,pilotSessionsPerPanel:6,requests:36,capacity:128,samples:configs},cofactorChecks,labels,models,devAccuracy,devCost,chosen,summary,checks:{hits:sum(rows.map(r=>r.hitChecks)),root:sum(rows.map(r=>r.rootChecks)),cert:sum(rows.map(r=>r.certChecks))},forcedCollision:forcedSummary,rows:rows.map(({rows,...r})=>r),limits:"same uniform independent prior and ordered remaining coordinates as A. Trained on known synthetic gate labels; mux absent from training families. Sample count selected on dev at hypothetical price .0001. Hash index is only a candidate lookup, exact equality of residual multiset and metadata required; forced collisions cause misses. Constant offset removed from cached value. Cache capacity counts policy nodes only; signature maps/metadata outside capacity, storage work charges map entries. Work counts explicit bitset cofactor ops, sampled feature inspection proxy, score terms, grouping/DP, signature construction and arithmetic, lookup/equality/storage, assembly. BigInt operand widths, hashing internals, generation, model fit, evaluation and independent audit unpriced. No actual runtime, confirmation or production benefit."}
}
