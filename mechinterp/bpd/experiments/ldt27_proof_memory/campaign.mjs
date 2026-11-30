/* LDT27: checked Bellman proof envelopes and interned semantic contracts. */
export function proofCampaign(){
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
 const panel=[];let boundChecks=0,policyChecks=0,certificateChecks=0;
 for(let seed=39001;seed<39033;seed++){
   const wd=session(seed,true,1,false).events[0],s=spec(wd,wd.cost,wd.h,wd.plan,W()),opt=oracle(wd,wd.cost,wd.plan,wd.h),arms={};
   for(const kind of ["free","mandatory"])for(let d=0;d<=wd.h;d++){
     const bw=W(),vw=W(),p=build(s,d,kind,bw),z=verify(s,p,vw),e=directValue(s,p.tree,wd.plan);A(z.lower===e.value);policyChecks++;certificateChecks+=e.cert;
     A(z.lower<=opt&&opt<=z.upper);boundChecks+=2;if(d===wd.h)A(z.lower===opt&&z.gap===0);
     if(d){const old=arms[kind+"_"+(d-1)];A(z.lower>=old.lower&&z.upper<=old.upper);boundChecks+=2}
     arms[kind+"_"+d]={...z,actualRegret:opt-z.lower,states:p.records.size,bytes:compactProof(p),build:units(bw),verify:units(vw)};
   }
   panel.push({seed,m:wd.m,kind:wd.kind,opt,arms});
 }
 const proofSummary={};for(const key of Object.keys(panel[0].arms)){const x=panel.map(r=>r.arms[key]);proofSummary[key]={};for(const k of Object.keys(x[0]))proofSummary[key][k]=mean(x.map(r=>r[k]));proofSummary[key].gapAtMost2=x.filter(r=>r.gap<=2).length}
 // The dictionary shares exact mask data across otherwise distinct roots.
 // Its IDs are local immutable capabilities, not cryptographic digests.
 class Registry{
   constructor(kind,limit){this.kind=kind;this.limit=limit;this.roots=new Map();this.byMask=new Map();this.byId=new Map();this.next=1;this.peakMetadata=0;this.peakProof=0;this.peakCombined=0;this.peakFunctions=0;this.audits=0;this.evictions=0}
   token(s,w){const ids=[];let key;
     if(this.kind==="dict"){
       for(const [f,n] of s.F){const name=s.u.m+":"+f.toString(16);w.intern++;let e=this.byMask.get(name);if(!e){e={id:this.next++,name,m:s.u.m,f,refs:0};this.byMask.set(name,e);this.byId.set(e.id,e);w.store+=1+name.length}e.refs++;w.ref++;ids.push([e.id,n])}
       sort(ids,(a,b)=>{w.signature++;return a[0]-b[0]});key=JSON.stringify([meta(s),ids]);
     }else{const pairs=sort([...s.F],(a,b)=>{w.signature++;return a[0]<b[0]?-1:a[0]>b[0]?1:0});key=JSON.stringify([meta(s),pairs.map(([f,n])=>[f.toString(16),n])])}
     w.signature+=key.length;
     return {key,ids}
   }
   release(ids,w){for(const [id] of ids){const e=this.byId.get(id);A(e&&e.refs>0);w.ref++;e.refs--;if(!e.refs){this.byId.delete(id);this.byMask.delete(e.name);w.eviction++}}}
   get(t,s,w){w.lookup++;const r=this.roots.get(t.key);if(!r)return null;
     if(this.kind==="dict"){A(r.ids.length===s.F.size);for(const [id,n] of r.ids){w.lookup++;const e=this.byId.get(id);A(e&&e.m===s.u.m&&s.F.get(e.f)===n,"dictionary semantic mismatch")}}
     else {A(same(r.spec,s,w),"inline contract mismatch")}
     A(r.meta===meta(s));this.roots.delete(t.key);this.roots.set(t.key,r);return r
   }
   remove(k,w){const r=this.roots.get(k);this.roots.delete(k);this.release(r.ids,w);w.eviction++;this.evictions++}
   put(t,s,p,w){
     if(this.roots.has(t.key))this.remove(t.key,w);
     while(this.roots.size>=this.limit)this.remove(this.roots.keys().next().value,w);
     const r={ids:t.ids,meta:meta(s),proof:p,bytes:compactProof(p)};
     if(this.kind!=="dict")r.spec={...s,F:new Map(s.F)};
     this.roots.set(t.key,r);w.store++;w.metadata+=t.ids.length;
   }
   audit(pending=[]){
     let metadata=0,proof=0;const refs=new Map();
     for(const [key,r] of this.roots){metadata+=key.length;proof+=r.bytes;for(const [id] of r.ids)refs.set(id,(refs.get(id)||0)+1)}
     for(const [id] of pending)refs.set(id,(refs.get(id)||0)+1);
     if(this.kind==="dict"){for(const [id,e] of this.byId){A(e.refs===refs.get(id)&&this.byMask.get(e.name)===e);metadata+=JSON.stringify([id,e.name]).length;this.audits++}A(refs.size===this.byId.size&&this.byMask.size===this.byId.size)}
     else A(this.byId.size===0&&this.byMask.size===0);
     this.peakMetadata=Math.max(this.peakMetadata,metadata);this.peakProof=Math.max(this.peakProof,proof);this.peakCombined=Math.max(this.peakCombined,metadata+proof);this.peakFunctions=Math.max(this.peakFunctions,this.byId.size);A(this.roots.size<=this.limit);this.audits+=this.roots.size+1;
   }
   finish(w){for(const k of [...this.roots.keys()])this.remove(k,w);this.audit();A(this.byId.size===0&&this.roots.size===0)}
 }
 function residualTask(wd,b){const g=wd.hiddenGate,u=U(wd.m-1),w=W(),cost=wd.cost.filter((_,i)=>i!==g),fs=wd.plan.map(f=>cofactor(wd,f,g,b,w)),test=wd.test.map(f=>cofactor(wd,f,g,b,w));return {u,cost,h:wd.h-1,fs,test,id:wd.id+":"+b}}
 // Repeated residual contracts with independently generated new bank pairs.
 // All arms see the same stream. The gate is supplied here to isolate the
 // proof/metadata layer, not credited as newly discovered structure.
 function life(data){
   const tasks=data.events.flatMap(wd=>[residualTask(wd,0),residualTask(wd,1)]),arms={},reference=[],modes=["solve_each","proof_each","inline_solver","inline_proof","dict_proof"];
   for(const t of tasks)reference.push(oracle(t.u,t.cost,t.fs,t.h));
   let hitsChecked=0,valuesChecked=0,certChecked=0;
   for(const mode of modes){
     const cache=mode.includes("inline")||mode==="dict_proof"?new Registry(mode==="dict_proof"?"dict":"inline",12):null;
     let gross=0,builds=0,hits=0,solver=0,checker=0,overhead=0;
     for(let i=0;i<tasks.length;i++){
       const t=tasks[i],w=W(),s=spec(t.u,t.cost,t.h,t.fs,w);let p,token=null,r=null;
       if(cache){token=cache.token(s,w);r=cache.get(token,s,w)}
       if(r){p=r.proof;hits++;if(mode.endsWith("proof")){A(p.gap===0);hitsChecked++}cache.release(token.ids,w)}
       else{
         const bw=W();builds++;
         if(mode==="solve_each"||mode==="inline_solver"){const c=compile(t.u,t.cost,t.fs,t.h,"exact",bw);p={tree:c.tree,lower:Math.round((c.value-s.offset)*t.u.N),upper:Math.round((c.value-s.offset)*t.u.N),gap:0,records:new Map(),kind:"solver",depth:t.h}}
         else{p=build(s,t.h,"free",bw);const vw=W(),z=verify(s,p,vw);A(z.gap===0&&z.lower===reference[i]);checker+=units(vw)}
         solver+=units(bw);
         if(cache)cache.put(token,s,p,w);
       }
       if(cache)cache.audit();
       const e=directValue(s,p.tree,t.fs),q=directValue(s,p.tree,t.test);A(e.value===reference[i]&&e.value===p.lower/t.u.N+s.offset,"lifecycle value mismatch");valuesChecked++;certChecked+=e.cert+q.cert;gross+=q.value;overhead+=units(w)
     }
     const end=W();if(cache)cache.finish(end);overhead+=units(end);
     arms[mode]={gross,builds,hits,solver,checker,overhead,work:solver+checker+overhead,metadataBytes:cache?cache.peakMetadata:0,proofBytes:cache?cache.peakProof:0,combinedBytes:cache?cache.peakCombined:0,functions:cache?cache.peakFunctions:0,audits:cache?cache.audits:0,evictions:cache?cache.evictions:0}
   }
   return {seed:data.seed,shared:data.shared,tasks:tasks.length,arms,hitsChecked,valuesChecked,certChecked}
 }
 const sessions=[];for(const shared of [true,false])for(let seed=39101;seed<39107;seed++)sessions.push(life(session(seed,shared,24,false)));
 const lifecycle={};for(const shared of [true,false]){const a=sessions.filter(r=>r.shared===shared),out={};for(const mode of Object.keys(a[0].arms)){const rows=a.map(r=>r.arms[mode]),r={};for(const k of Object.keys(rows[0]))r[k]=mean(rows.map(z=>z[k]));r.net0001=r.gross-.0001*r.work;r.net001=r.gross-.001*r.work;out[mode]=r}lifecycle[shared?"shared":"unrelated"]=out}
 // Reuse an old checked proof with an exact workload-distance certificate.
 // Equal total weights, same prior, horizon and costs. Constants are included
 // in the distance; output polarity is ignored, not answer correctness.
 function fullCounts(u,fs){const m=new Map();for(const f of fs){const z=f<(u.all^f)?f:u.all^f;m.set(z,(m.get(z)||0)+1)}return m}
 function distance(a,b){return sum([...new Set([...a.keys(),...b.keys()])].map(k=>Math.abs((a.get(k)||0)-(b.get(k)||0))))}
 const transfer=[];let transferChecks=0;
 for(let seed=39201;seed<39233;seed++){
   const wd=session(seed,true,1,false).events[0],s=spec(wd,wd.cost,wd.h,wd.plan,W()),old=build(s,wd.h-1,"free",W()),checked=verify(s,old,W()),exact=build(s,wd.h,"free",W()),ex=verify(s,exact,W()),R=rng(seed*137+89),row={seed,arms:{}};
   for(const k of [1,2,4,8]){const fs=wd.plan.slice(),replacement=bank(R,wd,k,wd.kind);for(let i=0;i<k;i++)fs[i]=replacement[i];const d=distance(fullCounts(wd,wd.plan),fullCounts(wd,fs)),o=oracle(wd,wd.cost,fs,wd.h),a=evaluate(wd,wd.cost,fs,wd.h,old.tree),b=evaluate(wd,wd.cost,fs,wd.h,exact.tree);
     const r=o-a.value,r0=o-b.value;A(r>=0&&r<=checked.gap+d&&r0>=0&&r0<=ex.gap+d&&d<=2*k);transferChecks+=5;row.arms[k]={d,oldGap:checked.gap,regret:r,bound:checked.gap+d,exactRegret:r0,exactBound:d};certificateChecks+=a.cert+b.cert
   }transfer.push(row)
 }
 const transferSummary={};for(const k of [1,2,4,8]){const x=transfer.map(r=>r.arms[k]);transferSummary[k]={};for(const z of Object.keys(x[0]))transferSummary[k][z]=mean(x.map(a=>a[z]));transferSummary[k].approxAccepted=x.filter(a=>a.bound<=2).length;transferSummary[k].exactAccepted=x.filter(a=>a.exactBound<=2).length}
 return {evidence:"executed exact finite proof-carrying policy envelopes and semantic dictionary lifecycle; no neural or runtime experiment",config:{proofRoots:32,horizon:3,sessionRootsPerPanel:6,requests:24,residualTasks:48,rootCapacity:12,transferRoots:32},cofactorChecks,boundChecks,policyChecks,certificateChecks,adversarialCases,rejects,proofSummary,panel,lifecycle,sessions,lifecycleChecks:{hits:sum(sessions.map(r=>r.hitsChecked)),values:sum(sessions.map(r=>r.valuesChecked)),certificates:sum(sessions.map(r=>r.certChecked)),dictionaryAudits:sum(sessions.map(r=>r.arms.dict_proof.audits))},transferChecks,transferSummary,transfer,limits:"uniform independent binary prior, unit-weight Boolean workloads and integer query costs; gate supplied for residual lifecycle to isolate proof layer. Root cache equal entry count (not equal memory), 12 roots. ASCII serialized metadata/proof payload lengths are deterministic logical storage proxies, not actual heap bytes, key/index/refcount overhead excluded; dictionary references released on eviction and teardown. Exact contract matching uses full masks, fixed dimension/cost/horizon/schema; dictionary ID is local, not authenticated. Proof checker work counted, builder and cache overhead separately; BigInt widths, real hashing/Map overhead, serialization execution time, workload generation/cofactor for supplied residuals, scoring and independent oracle unpriced. Checked records assumed immutable/owned after validation; no malicious memory or concurrent execution claim. No native model, CI pending, no mechanistic confirmation."};
}
