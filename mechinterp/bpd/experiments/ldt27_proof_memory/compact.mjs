/* LDT27B: macro-checkable compact proof envelopes and tighter transfer. */
export function compactCampaign(){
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
 const A=ok;
 function W(){return {...work(),proof:0,verify:0,intern:0,ref:0,metadata:0}}
 function spec(u,cost,h,fs,w){
   const F=new Map();let offset=0;
   for(let f of fs){w.group++;if(!f||f===u.all){offset++;continue}if(f>(u.all^f))f=u.all^f;F.set(f,(F.get(f)||0)+1)}
   return {u,cost:cost.slice(),h,F,offset,W:sum([...F.values()]),schema:"LDT27/product-uniform/unanimity-v1"};
 }
 function meta(s){return JSON.stringify([s.schema,s.u.m,s.h,s.cost])}
 function same(a,b,w){w.lookup++;if(meta(a)!==meta(b)||a.F.size!==b.F.size)return false;for(const [f,n] of b.F){w.lookup++;if(a.F.get(f)!==n)return false}return true}
 function cov(s,S,w){let c=0;for(const [f,n] of s.F){w.inspect++;const z=S&f;if(!z||z===S)c+=n}return c}
 function queries(s,S){return s.u.qs.map((q,j)=>({j,a:S&~q,b:S&q})).filter(q=>q.a&&q.b)}
 // Exact global mandatory variables, independently recomputed by the verifier.
 // Flipping any still-unknown mandatory variable changes the output.
 function mandatory(s,w){const out=new Map();for(const f of s.F.keys()){let k=0;for(let j=0;j<s.u.m;j++){w.proof+=4;const low=s.u.all^s.u.qs[j];if(((f^(f>>BigInt(2**j)))&low)===low)k|=1<<j}out.set(f,k)}return out}
 function cap(s,S,h,C,kind,mand,w){const q=queries(s,S);w.proof++;if(!h||!q.length)return pop(S)*C;
   let possible=s.W;if(kind==="mandatory"){let unknown=0;for(const r of q)unknown|=1<<r.j;possible=0;for(const [f,n] of s.F){w.proof++;if(pop(BigInt(mand.get(f)&unknown))<=h)possible+=n}}
   return pop(S)*Math.max(C,possible-Math.min(...q.map(r=>s.cost[r.j])));
 }
 function build(s,depth,kind,w){
   const records=new Map(),mand=kind==="mandatory"&&depth<s.h?mandatory(s,w):null;
   function solve(S,h,d){const key=S+":"+h;if(records.has(key))return records.get(key);const n=pop(S),C=cov(s,S,w);let lo=n*C,hi=lo,j=-1,cut=d===0||h===0;
     if(cut)hi=cap(s,S,h,C,kind,mand,w);
     else for(const q of queries(s,S)){w.arcs++;const a=solve(q.a,h-1,d-1),b=solve(q.b,h-1,d-1),l=a.lo+b.lo-n*s.cost[q.j],u=a.hi+b.hi-n*s.cost[q.j];if(l>lo){lo=l;j=q.j}if(u>hi)hi=u}
     A(lo<=hi);const r={lo,hi,j,cut};records.set(key,r);w.proof++;return r}
   const root=solve(s.u.all,s.h,depth);
   function tree(S,h){w.assembly++;const r=records.get(S+":"+h);if(r.j<0)return {j:-1,n:1};const a=tree(S&~s.u.qs[r.j],h-1),b=tree(S&s.u.qs[r.j],h-1);return {j:r.j,a,b,n:1+a.n+b.n}}
   const t=tree(s.u.all,s.h),upper=new Map([...records].map(([k,r])=>[k,{hi:r.hi,cut:r.cut}]));
   return {depth,kind,tree:t,lower:root.lo,upper:root.hi,gap:root.hi-root.lo,records:upper};
 }
 // Check a proof, not the producer's selected action values. Every legal
 // alternate query must be covered by child upper bounds or a valid cut.
 function verify(s,p,w){
   A(["free","mandatory"].includes(p.kind)&&Number.isInteger(p.depth)&&p.depth>=0&&p.depth<=s.h,"proof format");
   const seen=new Map(),cv=new Map();let mand=null;
   function C(S){if(!cv.has(S))cv.set(S,cov(s,S,w));return cv.get(S)}
   function check(S,h){const key=S+":"+h;if(seen.has(key))return seen.get(key);w.verify++;const r=p.records.get(key);A(r&&typeof r.cut==="boolean"&&Number.isSafeInteger(r.hi)&&r.hi>=0,"missing or malformed upper record");
     const n=pop(S),c=C(S);A(r.hi>=n*c,"upper below stop");
     if(r.cut){if(p.kind==="mandatory"&&h&&!mand)mand=mandatory(s,w);A(r.hi>=cap(s,S,h,c,p.kind,mand,w),"invalid cut")}
     else{A(h>0,"invalid expansion");for(const q of queries(s,S)){w.arcs++;const a=check(q.a,h-1),b=check(q.b,h-1);A(r.hi>=a+b-n*s.cost[q.j],"Bellman inequality")}}
     seen.set(key,r.hi);return r.hi
   }
   function lower(S,h,t){w.verify++;A(t&&Number.isInteger(t.j),"invalid policy node");const n=pop(S);if(t.j===-1)return n*C(S);A(h>0&&t.j>=0&&t.j<s.u.m,"illegal query");const q=s.u.qs[t.j],a=S&~q,b=S&q;A(a&&b,"redundant query");return lower(a,h-1,t.a)+lower(b,h-1,t.b)-n*s.cost[t.j]}
   const hi=check(s.u.all,s.h),lo=lower(s.u.all,s.h,p.tree);
   A(seen.size===p.records.size,"extraneous upper record");A(p.lower===lo&&p.upper===hi&&p.gap===hi-lo&&lo<=hi,"root claim mismatch");
   return {lower:lo/s.u.N+s.offset,upper:hi/s.u.N+s.offset,gap:(hi-lo)/s.u.N};
 }
 function compactProof(p){return JSON.stringify([p.kind,p.depth,p.lower,p.upper,p.gap,p.tree,[...p.records].map(([k,v])=>[k,v.hi,Number(v.cut)])]).length}
 function directValue(s,t,fs){return evaluate(s.u,s.cost,fs,s.h,t)}
 function clone(p){return {...p,records:new Map([...p.records].map(([k,v])=>[k,{...v}]))}}
 let rejects=0,adversarialCases=0;
 function reject(f){adversarialCases++;let threw=false;try{f()}catch(e){threw=true}A(threw,"invalid proof accepted");rejects++}
 // A small analytically transparent instance for tampering and contract tests.
 {
   const u=U(4),fs=[...Array(12).fill(u.qs[0]),...Array(12).fill(u.qs[1])],s=spec(u,[1,1,2,2],2,fs,W()),p=build(s,2,"free",W());
   const v=verify(s,p,W());A(v.lower===22&&v.gap===0);
   let z=clone(p);z.lower++;reject(()=>verify(s,z,W()));
   z=clone(p);z.upper--;reject(()=>verify(s,z,W()));
   z=clone(p);z.records.get(u.all+":2").hi=0;reject(()=>verify(s,z,W()));
   z=clone(p);z.records.delete((u.all&u.qs[0])+":1");reject(()=>verify(s,z,W()));
   z=clone(p);z.tree={j:4};reject(()=>verify(s,z,W()));
   z=clone(p);z.tree={j:0,a:{j:0,a:{j:-1},b:{j:-1}},b:{j:-1}};reject(()=>verify(s,z,W()));
   z=build(s,0,"free",W());A(z.gap>0);z.gap=0;reject(()=>verify(s,z,W()));
   z=build(s,0,"mandatory",W());z.records.get(u.all+":2").hi=0;z.upper=0;z.gap=0;reject(()=>verify(s,z,W()));
   const wrong=spec(u,[1,2,2,2],2,fs,W());reject(()=>A(same(s,wrong,W()),"cost drift"));
   const changed=spec(u,[1,1,2,2],2,Array(24).fill(u.qs[2]),W());reject(()=>A(same(s,changed,W()),"semantic drift"));
   reject(()=>A(same(s,{...s,schema:"different-prior"},W()),"prior drift"));
 }
 // Use exact full Bellman upper values but omit records for the bottom k
 // levels. The verifier solves these bounded subproblems, not trusting a claim.
 function compressed(full,k,w,lowerPolicy=full){
   A(Number.isInteger(k)&&k>=0);
   const records=new Map();for(const [key,r] of full.records){w.proof++;if(+key.split(":").at(-1)>k)records.set(key,{hi:r.hi})}
   return {macro:k,tree:lowerPolicy.tree,lower:lowerPolicy.lower,upper:full.upper,gap:full.upper-lowerPolicy.lower,records}
 }
 function payload(p){return JSON.stringify([p.macro,p.lower,p.upper,p.gap,p.tree,[...p.records].map(([k,r])=>[k,r.hi])]).length}
 function policyNumerator(s,t,w,cv=new Map()){
   function C(S){if(!cv.has(S))cv.set(S,cov(s,S,w));return cv.get(S)}
   function rec(S,h,t){w.verify++;A(t&&Number.isInteger(t.j),"policy node");const n=pop(S);if(t.j===-1)return n*C(S);
     A(h>0&&t.j>=0&&t.j<s.u.m,"policy feasibility");const q=s.u.qs[t.j],a=S&~q,b=S&q;A(a&&b,"query already fixed");return rec(a,h-1,t.a)+rec(b,h-1,t.b)-n*s.cost[t.j]}
   return rec(s.u.all,s.h,t)
 }
 function macroVerify(s,p,w){
   A(Number.isInteger(p.macro)&&p.macro>=0&&p.macro<=s.h,"macro bound");
   const cv=new Map(),computed=new Map(),checked=new Map();
   function C(S){if(!cv.has(S))cv.set(S,cov(s,S,w));return cv.get(S)}
   function exact(S,h){const key=S+":"+h;if(computed.has(key))return computed.get(key);w.verify++;let n=pop(S),v=n*C(S);if(h)for(const q of queries(s,S)){w.arcs++;v=Math.max(v,exact(q.a,h-1)+exact(q.b,h-1)-n*s.cost[q.j])}computed.set(key,v);return v}
   function check(S,h){if(h<=p.macro)return exact(S,h);
     const key=S+":"+h;if(checked.has(key))return checked.get(key);w.verify++;const r=p.records.get(key);A(r&&Number.isSafeInteger(r.hi),"missing or malformed proof entry");const n=pop(S);A(r.hi>=n*C(S),"stop bound");
     for(const q of queries(s,S)){w.arcs++;A(r.hi>=check(q.a,h-1)+check(q.b,h-1)-n*s.cost[q.j],"upper bound")}
     checked.set(key,r.hi);return r.hi}
   const hi=check(s.u.all,s.h),lo=policyNumerator(s,p.tree,w,cv);
   A(checked.size===p.records.size&&hi===p.upper&&lo===p.lower&&p.gap===hi-lo&&lo<=hi,"bad root claim");
   return {lower:lo/s.u.N+s.offset,upper:hi/s.u.N+s.offset,gap:(hi-lo)/s.u.N,recomputed:computed.size,checked:checked.size}
 }
 let macroRejects=0;
 function rejectMacro(fn){let threw=false;try{fn()}catch(e){threw=true}A(threw,"invalid macro proof accepted");macroRejects++}
 {
   const u=U(4),s=spec(u,[1,1,2,2],2,[...Array(12).fill(u.qs[0]),...Array(12).fill(u.qs[1])],W()),full=build(s,2,"free",W()),p=compressed(full,1,W());
   A(macroVerify(s,p,W()).gap===0);rejectMacro(()=>macroVerify(s,{...p,macro:3},W()));
   rejectMacro(()=>macroVerify(s,{...p,lower:p.lower+1},W()));
   rejectMacro(()=>macroVerify(s,{...p,records:new Map()},W()));
   const r=new Map([...p.records].map(([k,v])=>[k,{hi:v.hi-1}]));rejectMacro(()=>macroVerify(s,{...p,records:r},W()));
   rejectMacro(()=>macroVerify(s,{...p,tree:{j:4}},W()));
   const all=compressed(full,2,W());A(all.records.size===0&&macroVerify(s,all,W()).lower===22);
   rejectMacro(()=>macroVerify(s,{...all,upper:all.upper-1},W()));
 }
 const rows=[];let checks=0,certificates=0;
 function compare(wd,fs,cost,h,panel,id){
   const s=spec(wd,cost,h,fs,W()),opt=oracle(wd,cost,fs,h),bw=W(),full=build(s,h,"free",bw),vw=W(),a=verify(s,full,vw),arms={full:{lower:a.lower,gap:a.gap,records:full.records.size,bytes:compactProof(full),producer:units(bw),verify:units(vw),recomputed:0}};
   A(a.lower===opt&&a.gap===0);checks++;
   for(let k=0;k<=h;k++){const cw=W(),c=compressed(full,k,cw),z=W(),r=macroVerify(s,c,z),e=directValue(s,c.tree,fs);
     A(r.lower===opt&&r.gap===0&&r.lower===e.value);checks+=3;certificates+=e.cert;
     arms["macro_"+k]={lower:r.lower,gap:r.gap,records:c.records.size,bytes:payload(c),producer:units(bw)+units(cw),verify:units(z),recomputed:r.recomputed}
   }
   rows.push({panel,id,m:wd.m,h,arms})
 }
 for(let seed=39301;seed<39333;seed++){
   const wd=session(seed,true,1,false).events[0];compare(wd,wd.plan,wd.cost,wd.h,"whole",wd.id);
   const g=wd.hiddenGate,u=U(wd.m-1),cost=wd.cost.filter((_,i)=>i!==g);
   const fs=wd.plan.map(f=>cofactor(wd,f,g,seed%2,W()));compare(u,fs,cost,wd.h-1,"conditional",wd.id)
 }
 const summary={};for(const panel of ["whole","conditional"]){const rs=rows.filter(r=>r.panel===panel),arms={};for(const name of Object.keys(rs[0].arms)){const x=rs.map(r=>r.arms[name]);arms[name]={};for(const k of Object.keys(x[0]))arms[name][k]=mean(x.map(v=>v[k]))}summary[panel]=arms}
 function counts(u,fs){const m=new Map();for(const f of fs){const z=f<(u.all^f)?f:u.all^f;m.set(z,(m.get(z)||0)+1)}return m}
 function distance(a,b){return sum([...new Set([...a.keys(),...b.keys()])].map(k=>Math.abs((a.get(k)||0)-(b.get(k)||0))))}
 const transfers=[];let transferChecks=0;
 for(let seed=39401;seed<39449;seed++){
   const wd=session(seed,true,1,false).events[0],s=spec(wd,wd.cost,wd.h,wd.plan,W()),full=build(s,wd.h,"free",W()),lower=build(s,wd.h-1,"free",W()),p=compressed(full,1,W(),lower),q=macroVerify(s,p,W()),exact=macroVerify(s,compressed(full,1,W()),W()),R=rng(seed*137+19),row={seed,oldGap:q.gap,arms:{}};
   for(const k of [1,2,4,8]){
     const fs=wd.plan.slice(),b=bank(R,wd,k,wd.kind);for(let i=0;i<k;i++)fs[i]=b[i];
     const nw=W(),ns=spec(wd,wd.cost,wd.h,fs,nw),d=distance(counts(wd,wd.plan),counts(wd,fs)),opt=oracle(wd,wd.cost,fs,wd.h),a=policyNumerator(ns,p.tree,nw)/wd.N+ns.offset,e=policyNumerator(ns,full.tree,nw)/wd.N+ns.offset;
     const r=opt-a,r0=opt-e,bound=q.gap+d,better=q.upper+d/2-a,bound0=d,better0=exact.upper+d/2-e;
     A(r>=0&&r<=better&&better<=bound&&r0>=0&&r0<=better0&&better0<=bound0&&d<=2*k);transferChecks+=7;
     A(a===evaluate(wd,wd.cost,fs,wd.h,p.tree).value&&e===evaluate(wd,wd.cost,fs,wd.h,full.tree).value);transferChecks+=2;
     row.arms[k]={d,regret:r,bound,refined:better,exactRegret:r0,exactBound:bound0,exactRefined:better0,reevaluateWork:units(nw)}
   }transfers.push(row)
 }
 const transferSummary={};
 for(const k of [1,2,4,8]){const z=transfers.map(r=>r.arms[k]),out={};for(const name of Object.keys(z[0]))out[name]=mean(z.map(r=>r[name]));for(const budget of [2,4,8])for(const field of ["bound","refined","exactBound","exactRefined"])out[field+"Accepted"+budget]=z.filter(r=>r[field]<=budget).length;transferSummary[k]=out}
 return {evidence:"fresh exact macro proof compression and refined workload-transfer audit; synthetic development only",config:{roots:32,conditionalRoots:32,transferRoots:48},cofactorChecks,macroRejects,checks,certificates,summary,rows,transferChecks,transferSummary,transfers,limits:"exact bounded terminal recomputation is a trusted verifier algorithm, so compression trades proof payload for checker work; producer still solves full optimum and charges compression pass. No general succinct-proof or verification-speed claim. Payload ASCII JSON character count, not physical heap or wire protocol. Same prior/cost/feasible policy space in transfer, equal total weight. Target policy evaluated exactly under new masks. Distance calculation and oracle/scoring unpriced, reevaluateWork includes normalized target spec construction and two policy traversals, not full system runtime. No neural or measured latency."}
}
