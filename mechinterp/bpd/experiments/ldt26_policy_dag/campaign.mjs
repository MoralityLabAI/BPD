/* LDT26: exact content-verified cache roots and immutable policy DAG. */
export function dagCampaign(){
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
 const beta=[-0.45987832090581104,0.5454681691832743,0.8180489150612167,0.256357177144676,-0.3822661361880693,-0.43672414555258365,0.07731439789077879,0.44749024523871117];
 const A=ok,MOD=(1n<<64n)-1n;
 function W(){return {...work(),intern:0,ref:0,admission:0,metadata:0}}
 function residualIndex(wd,g,b,w,forced=false,needKey=true){
   const u=U(wd.m-1),cost=wd.cost.filter((_,i)=>i!==g),fs=wd.plan.map(f=>cofactor(wd,f,g,b,w)),F=new Map();let offset=0,h=0n;
   if(!needKey)return {u,cost,fs,offset:0};
   for(let f of fs){w.signature+=2;if(!f||f===u.all){offset++;continue}if(f>(u.all^f))f=u.all^f;F.set(f,(F.get(f)||0)+1)}
   for(const [f,n] of F){let z=f^(f>>64n);z=(z*0x9e3779b185ebca87n)&MOD;h=(h+z*BigInt(n))&MOD;w.signature+=7}
   const meta=["policy-v1","uniform",u.m,wd.h-1,...cost].join(","),key=forced?"one-bucket":meta+"/"+h.toString(16);w.signature+=meta.length+key.length;
   return {u,cost,fs,F,offset,meta,key,slots:1+F.size}
 }
 function equals(a,b,w){w.lookup++;if(a.meta!==b.meta||a.F.size!==b.F.size)return false;for(const [f,n] of b.F){w.lookup++;if(a.F.get(f)!==n)return false}return true}
 // Hash-consing is by exact structural tuple. Interned nodes are immutable.
 // Query nodes with identical children are intentionally NOT collapsed.
 class Graph{
   constructor(){this.nodes=new Map();this.keys=new Map();this.refs=new Map();this.next=1}
   retain(i,w){A(this.nodes.has(i),"retain unknown");this.refs.set(i,this.refs.get(i)+1);w.ref++}
   release(i,w){A(this.nodes.has(i)&&this.refs.get(i)>0,"release unknown");const v=this.refs.get(i)-1;w.ref++;if(v){this.refs.set(i,v);return}
     const n=this.nodes.get(i);this.nodes.delete(i);this.refs.delete(i);this.keys.delete(n.key);w.eviction++;if(n.j>=0){this.release(n.a,w);this.release(n.b,w)}}
   intern(t,w,seen){let a=0,b=0;if(t.j>=0){a=this.intern(t.a,w,seen);b=this.intern(t.b,w,seen)}
     const key=t.j<0?"S":t.j+"/"+a+"/"+b;w.intern+=1+(t.j>=0?3:1);let i=this.keys.get(key);
     if(i===undefined){i=this.next++;this.keys.set(key,i);this.nodes.set(i,Object.freeze({j:t.j,a,b,key}));this.refs.set(i,0);w.store++;if(t.j>=0){this.retain(a,w);this.retain(b,w)}}
     seen.add(i);return i}
   view(i){const n=this.nodes.get(i);A(n!==undefined,"dangling policy pointer");return n}
   audit(roots){const refs=new Map(),seen=new Set();for(const i of this.nodes.keys())refs.set(i,0);
     for(const [i,n] of this.nodes){A(this.keys.get(n.key)===i&&this.refs.has(i));A(Object.isFrozen(n));if(n.j>=0){for(const c of [n.a,n.b]){A(c<i&&refs.has(c),"cycle or dangling child");refs.set(c,refs.get(c)+1)}}}
     function walk(i,G){A(G.nodes.has(i));if(seen.has(i))return;seen.add(i);const n=G.nodes.get(i);if(n.j>=0){walk(n.a,G);walk(n.b,G)}}
     for(const i of roots){A(refs.has(i));refs.set(i,refs.get(i)+1);walk(i,this)}
     A(seen.size===this.nodes.size&&this.keys.size===this.nodes.size&&this.refs.size===this.nodes.size,"unreachable nodes");
     for(const [i,v] of refs)A(v===this.refs.get(i)&&v>0,"reference count mismatch");
     return this.nodes.size+roots.length;
   }
 }
 class Cache{
   constructor(kind,cap){this.kind=kind;this.cap=cap;this.map=new Map();this.meta=0;this.treeNodes=0;this.G=kind==="dag"?new Graph():null;this.peak=0;this.stagePeak=0;this.peakNodes=0;this.peakTreeEquivalent=0;this.peakRoots=0;this.auditChecks=0;this.rejected=0;this.evictions=0;this.marginalNodes=0;this.admitted=0;this.hits=0;this.collisions=0}
   used(){return this.meta+(this.G?this.G.nodes.size:this.treeNodes)}
   get(r,w){w.lookup++;const x=this.map.get(r.key);if(!x)return null;if(!equals(x,r,w)){this.collisions++;return null}this.map.delete(r.key);this.map.set(r.key,x);this.hits++;return x}
   remove(k,w,evict=true){const x=this.map.get(k);A(x);this.map.delete(k);this.meta-=x.slots;this.treeNodes-=x.treeSize;if(this.G)this.G.release(x.root,w);w.metadata++;if(evict){w.eviction++;this.evictions++}}
   audit(){let meta=0,tree=0;for(const x of this.map.values()){meta+=x.slots;tree+=x.treeSize;A(x.slots===1+x.F.size)}A(meta===this.meta&&tree===this.treeNodes&&this.used()<=this.cap,"capacity/accounting");this.auditChecks+=this.map.size+1;
     if(this.G)this.auditChecks+=this.G.audit([...this.map.values()].map(x=>x.root));
     this.peak=Math.max(this.peak,this.used());this.peakNodes=Math.max(this.peakNodes,this.G?this.G.nodes.size:this.treeNodes);this.peakTreeEquivalent=Math.max(this.peakTreeEquivalent,this.treeNodes);this.peakRoots=Math.max(this.peakRoots,this.map.size)}
   admit(r,t,v,id,w){w.admission++;let root=null,nodeCount=t.n,newNodes=t.n;
     if(this.G){const before=this.G.nodes.size,seen=new Set();root=this.G.intern(t,w,seen);this.G.retain(root,w);nodeCount=seen.size;newNodes=this.G.nodes.size-before;this.stagePeak=Math.max(this.stagePeak,this.used()+r.slots)}
     else this.stagePeak=Math.max(this.stagePeak,this.used()+t.n+r.slots);
     // A candidate that cannot fit alone is rejected without evicting existing entries.
     if(r.slots+nodeCount>this.cap){this.rejected++;if(this.G)this.G.release(root,w);this.audit();return}
     if(this.map.has(r.key))this.remove(r.key,w,false);
     // Staged DAG root is already pinned; resident root eviction cannot delete it.
     while(this.used()+r.slots+(this.G?0:t.n)>this.cap&&this.map.size)this.remove(this.map.keys().next().value,w);
     A(this.used()+r.slots+(this.G?0:t.n)<=this.cap);
     const e={meta:r.meta,F:new Map(r.F),slots:r.slots,relative:v-r.offset,origin:id,treeSize:t.n};
     if(this.G)e.root=root;else e.tree=t;
     this.map.set(r.key,e);this.meta+=r.slots;this.treeNodes+=t.n;w.metadata+=r.slots;if(!this.G)w.store+=t.n;
     this.admitted++;this.marginalNodes+=newNodes;this.audit();
   }
   cursor(e){return this.G?{G:this.G,ptr:e.root}:{G:null,ptr:e.tree}}
   finish(w){this.audit();for(const k of [...this.map.keys()])this.remove(k,w,false);this.audit();A(this.used()===0&&this.map.size===0);return this.auditChecks}
 }
 function node(c){return c.G?c.G.view(c.ptr):c.ptr}
 function child(c,b){const n=node(c);return {G:c.G,ptr:b?n.b:n.a}}
 // Evaluate directly through graph IDs, rather than materializing cached trees.
 // Recompute all certificates on current workload masks.
 function evalPlan(u,cost,fs,h,policy){
   let utility=0,calls=0,cert=0,paths=[];
   for(let x=0;x<u.N;x++){
     let S=u.all,d=h,c=0,cur,gate=-1,used=[];
     function take(j){A(d>0&&(S&u.qs[j])&&(S&~u.qs[j]),"infeasible policy");const b=x>>j&1;S=b?S&u.qs[j]:S&~u.qs[j];d--;c+=cost[j];calls++;used.push(j);return b}
     if(policy.parts){gate=policy.g;cur=policy.parts[take(gate)]}
     else cur=policy.cursor;
     while(node(cur).j>=0){const n=node(cur),j=n.j+(gate>=0&&n.j>=gate?1:0),b=take(j);cur=child(cur,b)}
     A(S&(1n<<BigInt(x)));let n=0;for(const f of fs){const z=S&f;if(!z||z===S){A(Number(z===S)===Number(!!(f&(1n<<BigInt(x)))));n++;cert++}}
     utility+=n-c*fs.length/24;paths.push(used.join(","));
   }
   return {value:utility/u.N*24/fs.length,calls:calls/u.N,cert,paths}
 }
 // Structural witness: the same child may appear twice; deleting the query
 // would lose certification value. A separate root contract owns utility.
 let witnessChecks=0;
 {
   const u=U(2),w=W(),G=new Graph(),stop={j:-1,n:1},t={j:0,a:stop,b:stop,n:3},seen=new Set(),r=G.intern(t,w,seen);G.retain(r,w);
   A(G.nodes.size===2&&G.view(r).a===G.view(r).b);G.audit([r]);
   const q=evalPlan(u,[1,1],Array(24).fill(u.qs[0]),1,{cursor:{G,ptr:r}}),s=evalPlan(u,[1,1],Array(24).fill(u.qs[0]),1,{cursor:{G:null,ptr:stop}}),different=evalPlan(u,[1,1],Array(24).fill(u.qs[1]),1,{cursor:{G,ptr:r}});
   A(q.value===23&&s.value===0&&different.value===-1);G.release(r,w);A(G.audit([])===0);witnessChecks=5;
 }
 // Stress the ref-counted intern store with arbitrary repeated tree syntax,
 // root collisions, capacity rejection and eviction. Independently expand
 // every resident graph and check against its inserted immutable tree shape.
 let stressChecks=0,stressRejections=0,stressEvictions=0;
 for(let seed=1;seed<=16;seed++){
   const R=rng(seed*73+91),c=new Cache("dag",7+R(25)),w=W(),expected=new Map();
   function t(d,j=0){if(!d||R(4)===0)return {j:-1,n:1};const a=t(d-1,j+1),b=R(3)===0?a:t(d-1,j+1);return {j,a,b,n:1+a.n+b.n}}
   function expand(G,i){const n=G.view(i);if(n.j<0)return {j:-1,n:1};const a=expand(G,n.a),b=expand(G,n.b);return {j:n.j,a,b,n:1+a.n+b.n}}
   for(let i=0;i<64;i++){const key="k"+R(11),r={key,meta:"m",F:new Map([[BigInt(i),1]]),slots:2,offset:0},tree=t(1+R(4));c.admit(r,tree,i,i,w);
     const stored=c.map.get(key);if(stored&&stored.origin===i)expected.set(i,tree);
     for(const e of c.map.values()){A(JSON.stringify(expand(c.G,e.root))===JSON.stringify(expected.get(e.origin)),"structural corruption");stressChecks++}
     c.audit();
   }
   stressRejections+=c.rejected;stressEvictions+=c.evictions;stressChecks+=c.finish(w);
 }
 function chooseGate(wd,w){const rows=profiles(wd,w,false);let best=-Infinity,g=-1;for(const r of rows){w.score+=r.x.length;const z=sum(r.x.map((v,i)=>v*beta[i]));if(z>best){best=z;g=r.j}}return g}
 const modes=["greedy","exact","gate_cold","tree_all","dag_all","tree_second","dag_second"];
 function simulate(data,cap,forced=false,subset=modes){
   const O=new Map(),baseline=new Map(),arms={},counts={root:0,hits:0,cert:0,paths:0,ref:0};
   function optimum(wd){if(!O.has(wd.id))O.set(wd.id,oracle(wd,wd.cost,wd.plan,wd.h));return O.get(wd.id)}
   for(const mode of subset){
     const caching=mode.startsWith("tree")||mode.startsWith("dag"),cache=caching?new Cache(mode.startsWith("dag")?"dag":"tree",cap):null,seen=new Map(),rows=[];let hitAudit=0;
     for(const wd of data.events){
       const w=W(),pending=[];let g=-1,policy,declared=null,hits=0,cross=0,builds=0,skips=0;
       if(mode==="greedy"||mode==="exact"){const r=compile(wd,wd.cost,wd.plan,wd.h,mode,w);policy={cursor:{G:null,ptr:r.tree}};builds++}
       else{
         g=chooseGate(wd,w);const parts=[];
         for(const b of [0,1]){
           const r=residualIndex(wd,g,b,w,forced,!!cache),old=cache?cache.get(r,w):null;let cursor,v;
           if(old){cursor=cache.cursor(old);v=old.relative+r.offset;hits++;cross+=Number(old.origin!==wd.id);
             const z=evalPlan(r.u,r.cost,r.fs,wd.h-1,{cursor});A(z.value===v&&v===oracle(r.u,r.cost,r.fs,wd.h-1),"invalid contract reuse");hitAudit++;
           }else{const c=compile(r.u,r.cost,r.fs,wd.h-1,"exact",w);cursor={G:null,ptr:c.tree};v=c.value;builds++;if(cache)pending.push({r,t:c.tree,v})}
           // Second-touch is an admission heuristic only. Even a collided
           // history bucket can never bypass exact content equality.
           if(cache){w.history++;seen.set(r.key,(seen.get(r.key)||0)+1)}
           parts.push({cursor,v})
         }
         w.inspect+=wd.plan.length;const stop=wd.plan.filter(f=>!f||f===wd.all).length,v=(parts[0].v+parts[1].v)/2-wd.cost[g];w.assembly++;
         if(v>stop){policy={g,parts:parts.map(z=>z.cursor)};declared=v}else{policy={cursor:{G:null,ptr:{j:-1,n:1}}};declared=stop}
       }
       // No eviction occurs between borrowing cached roots and execution.
       const p=evalPlan(wd,wd.cost,wd.plan,wd.h,policy),q=evalPlan(wd,wd.cost,wd.test,wd.h,policy),opt=optimum(wd);A(p.value<=opt);counts.cert+=p.cert+q.cert;
       if(declared!==null){A(p.value===declared);counts.root++}if(mode==="exact"){A(p.value===opt);counts.root++}
       if(mode==="gate_cold")baseline.set(wd.id,{p:p.value,q:q.value,paths:p.paths});
       else if(caching&&baseline.has(wd.id)){const b=baseline.get(wd.id);A(p.value===b.p&&q.value===b.q);for(let i=0;i<p.paths.length;i++){A(p.paths[i]===b.paths[i],"changed executed policy");counts.paths++}}
       // Commit cache writes after completing the current task. This is
       // sequential read-borrow semantics, not a concurrent pinning protocol.
       if(cache){for(const x of pending){w.admission++;if(mode.endsWith("_second")&&(seen.get(x.r.key)||0)<2){skips++;continue}cache.admit(x.r,x.t,x.v,wd.id,w)}cache.audit()}
       rows.push({id:wd.id,g,gate:Number(g===wd.hiddenGate),gross:q.value,plan:p.value,regret:opt-p.value,work:units(w),hits,cross,builds,skips,components:w,occupancy:cache?cache.used():0,treeEquivalent:cache?cache.treeNodes:0,physicalNodes:cache?(cache.G?cache.G.nodes.size:cache.treeNodes):0})
     }
     const totals={};for(const k of ["gross","plan","regret","work","hits","cross","builds","skips"])totals[k]=sum(rows.map(r=>r[k]));totals.gateAccuracy=mean(rows.map(r=>r.gate));totals.meanOccupancy=mean(rows.map(r=>r.occupancy));totals.meanTreeEquivalent=mean(rows.map(r=>r.treeEquivalent));totals.meanPhysicalNodes=mean(rows.map(r=>r.physicalNodes));
     if(cache){const close=W();totals.peak=cache.peak;totals.stagePeak=cache.stagePeak;totals.peakNodes=cache.peakNodes;totals.peakTreeEquivalent=cache.peakTreeEquivalent;totals.peakRoots=cache.peakRoots;totals.evictions=cache.evictions;totals.collisions=cache.collisions;totals.rejected=cache.rejected;totals.admitted=cache.admitted;totals.marginalNodes=cache.marginalNodes;counts.ref+=cache.finish(close);totals.teardownUnits=units(close);totals.work+=totals.teardownUnits}
     counts.hits+=hitAudit;arms[mode]=totals
   }
   return {seed:data.seed,kind:data.kind,shared:data.shared,cap,counts,arms}
 }
 const rows=[];for(const shared of [true,false])for(let s=38001;s<38007;s++){const d=session(s,shared,48,false);for(const cap of [64,128,256])rows.push(simulate(d,cap))}
 const forced=simulate(session(38101,true,24,false),64,true,["gate_cold","tree_all","dag_all"]);A(forced.arms.dag_all.collisions>0&&forced.arms.tree_all.collisions>0);
 const summary={};
 for(const shared of [true,false])for(const cap of [64,128,256]){const rs=rows.filter(r=>r.shared===shared&&r.cap===cap),a={};for(const mode of modes){const z=rs.map(r=>r.arms[mode]),v={};for(const k of Object.keys(z[0]))v[k]=mean(z.map(x=>x[k]));for(const p of [.0001,.001,.005])v["net_"+p]=mean(z.map(x=>x.gross-p*x.work));a[mode]=v}summary[(shared?"shared":"unrelated")+":"+cap]=a}
 return {evidence:"executed synthetic immutable policy DAG, exact residual cache and reference-count audit; no neural or measured latency",config:{sessionsPerPanel:6,requests:48,capacities:[64,128,256],gateModel:"frozen LDT25 full profile"},beta,cofactorChecks,witnessChecks,stress:{checks:stressChecks,rejections:stressRejections,evictions:stressEvictions},checks:Object.fromEntries(["root","hits","cert","paths","ref"].map(k=>[k,sum(rows.map(r=>r.counts[k]))])),summary,forced,rows,limits:"uniform independent bits, ordered remaining coordinates, same prior and exact residual multiset+cost+horizon metadata check as LDT25. Shared sessions have recurring banks; unrelated use fresh banks. Six seeds shared across panels and capacities. Cache capacity charges one root slot plus each residual map entry and each tree occurrence or unique DAG node. Logical slots not physical bytes. Candidate staging may transiently exceed cap; measured peak separate. Sequential requests: borrowed roots evaluated before eviction or writes; no concurrent protocol. Immutable intern nodes keyed by exact query index and child IDs; no cached answers or proof labels. Root record owns value/contract; structural sharing alone does not validate reuse. Work counts specified feature/cofactor/signature/DP operations, interning, refcount edits, admission, metadata, LRU/lookup/store/eviction and teardown. BigInt widths, actual object/Map overhead, key bytes, history memory, generation, evaluation and independent audits unpriced. No wall-clock claim, production attestation, native BPD intervention or confirmation."}
}
