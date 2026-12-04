/* LDT28B: support-normalized minimal certification lemmas. */
export function supportCampaign(){
 const A=(x,m="assertion")=>{if(!x)throw Error(m)},sum=a=>a.reduce((s,x)=>s+x,0),mean=a=>sum(a)/a.length;
 function rng(seed){let x=seed>>>0;return n=>{x^=x<<13;x^=x>>>17;x^=x<<5;return (x>>>0)%n}}
 function pop(x){let n=0;while(x){x&=x-1n;n++}return n}
 function W(){return {group:0,facts:0,reads:0,adds:0,pack:0,logic:0,decode:0,lookup:0,storeBytes:0,evictions:0,states:0,arcs:0,policy:0}}
 const units=w=>sum(Object.entries(w).filter(([k])=>k!=="storeBytes").map(([,v])=>v));
 function topology(m,h){
   const N=2**m,all=(1n<<BigInt(N))-1n,qs=Array.from({length:m},(_,j)=>{let q=0n;for(let x=0;x<N;x++)if(x>>j&1)q|=1n<<BigInt(x);return q});
   const states=[],index=new Map(),key=(k,b)=>k+":"+b;
   function add(k,b,S,d){const s=key(k,b);if(index.has(s)){const i=index.get(s);A(states[i].S===S);return i}const i=states.length;index.set(s,i);states.push({i,k,b,S,d,n:2**(m-d),arcs:[],bit:1n<<BigInt(i)});return i}
   add(0,0,all,0);
   for(const s of states){if(s.d===h)continue;for(let j=0;j<m;j++)if(!(s.k>>j&1)){let k=s.k|(1<<j),a=add(k,s.b,s.S&~qs[j],s.d+1),b=add(k,s.b|(1<<j),s.S&qs[j],s.d+1);s.arcs.push({j,a,b})}}
   const arcCount=sum(states.map(s=>s.arcs.length));return {m,h,N,all,qs,states,arcCount,payloadMathBytes:Math.ceil(N/8),stateBytes:Math.ceil(states.length/8)};
 }
 const Ts=[topology(6,3),topology(7,3),topology(8,4)];
 function mask(T,f){let x=0n;for(let i=0;i<T.N;i++)if(f(i))x|=1n<<BigInt(i);return x}
 function normalize(T,f){return f<(T.all^f)?f:T.all^f}
 function sample(T,R,family){
   const k=1+R(Math.min(4,T.m)),vs=[];while(vs.length<Math.max(k,3)){let j=R(T.m);if(!vs.includes(j))vs.push(j)}
   const t=family==="mixed"?R(4):family==="parity"?0:family==="and"?1:2,neg=R(2);
   return mask(T,x=>{const b=j=>x>>j&1;return (t===0?vs.slice(0,k).reduce((a,j)=>a^b(j),0):t===1?Number(vs.slice(0,k).every(j=>b(j))):t===2?b(vs[b(vs[0])?2:1]):R(2))^neg})
 }
 function session(seed,T,shared,length){
   const R=rng(seed*8191+20261130),family=["mixed","parity","and","mux"][seed%4],bank=Array.from({length:48},()=>sample(T,R,family)),events=[];
   for(let t=0;t<length;t++){const fs=Array.from({length:24},()=>shared&&R(100)<92?bank[R(bank.length)]:sample(T,R,family)).map(f=>R(2)?T.all^f:f);
     // Query cost is allowed to change on every request; coverage lemmas do not depend on it.
     const cost=Array.from({length:T.m},()=>1+R(3));events.push({id:t,fs,cost})
   }return {seed,T,shared,family,events}
 }
 function weights(T,fs,w){const F=new Map();for(const f of fs){w.group++;const z=normalize(T,f);F.set(z,(F.get(z)||0)+1)}return F}
 function fact(f,s,w){w.facts++;const z=f&s.S;return z===0n||z===s.S}
 function direct(T,F,w){const C=new Int32Array(T.states.length);for(const s of T.states){for(const [f,n] of F){if(fact(f,s,w)){C[s.i]+=n;w.adds++}}}return C}
 function denseColumn(T,f,w){const col=new Uint8Array(T.states.length);for(const s of T.states){col[s.i]=Number(fact(f,s,w));w.pack++}return col}
 function packedColumn(T,f,w){let col=0n;for(const s of T.states){if(fact(f,s,w)){col|=s.bit;w.pack++}}return col}
 class Cache{
   constructor(T,kind,cap){this.T=T;this.kind=kind;this.cap=cap;this.map=new Map();this.bytes=0;this.hits=0;this.misses=0;this.peak=0;this.evictions=0;this.slot=T.payloadMathBytes+(kind==="dense"?T.states.length:T.stateBytes)}
   get(f,w){
     w.lookup++;
     if(this.map.has(f)){const z=this.map.get(f);this.map.delete(f);this.map.set(f,z);this.hits++;return z}
     this.misses++;const z=this.kind==="dense"?denseColumn(this.T,f,w):packedColumn(this.T,f,w);
     if(this.slot<=this.cap){while(this.bytes+this.slot>this.cap){this.map.delete(this.map.keys().next().value);this.bytes-=this.slot;this.evictions++;w.evictions++}this.map.set(f,z);this.bytes+=this.slot;w.storeBytes+=this.slot;this.peak=Math.max(this.peak,this.bytes)}
     A(this.bytes===this.map.size*this.slot&&this.bytes<=this.cap);return z
   }
 }
 function columns(T,F,w,cache,kind){
   const C=new Int32Array(T.states.length);
   if(kind==="dense"){
     for(const [f,n] of F){const col=cache.get(f,w);for(let i=0;i<C.length;i++){w.reads++;if(col[i]){C[i]+=n;w.adds++}}}return C
   }
   // Each plane is a bitset over cube states. Add n*column as a binary
   // ripple-carry addition over the set bits of n, independently at all states.
   const P=Array(6).fill(0n);
   for(const [f,n] of F){const col=cache.get(f,w);let z=n,b=0;while(z){w.logic++;if(z&1){let carry=col,k=b;while(carry){A(k<P.length,"coverage overflow");const c=P[k]&carry;P[k]^=carry;carry=c;k++;w.logic+=3}}z>>=1;b++}}
   for(const s of T.states){let n=0;for(let i=0;i<P.length;i++){w.decode++;if(P[i]&s.bit)n+=2**i}C[s.i]=n}
   return C
 }
 // Independent producer: uses the ungrouped workload and does not share
 // semantic facts or the checker's coverage arrays.
 function produce(T,event){
   const V=Array(T.states.length),J=Array(T.states.length),C=Array(T.states.length);
   for(let i=T.states.length-1;i>=0;i--){const s=T.states[i];let c=0;for(const f of event.fs){const z=f&s.S;if(!z||z===s.S)c++}C[i]=c;let v=s.n*c,j=-1;
     for(const q of s.arcs){const x=V[q.a]+V[q.b]-s.n*event.cost[q.j];if(x>v){v=x;j=q.j}}V[i]=v;J[i]=j}
   function tree(i){const j=J[i];if(j<0)return {j:-1};const q=T.states[i].arcs.find(q=>q.j===j);return {j,a:tree(q.a),b:tree(q.b)}}
   return {V,C,tree:tree(0),lo:V[0],hi:V[0]};
 }
 function check(T,event,p,C,w){
   A(p.V.length===T.states.length,"record count");
   for(const s of T.states){w.states++;const v=p.V[s.i];A(Number.isSafeInteger(v)&&v>=s.n*C[s.i],"invalid stop bound");for(const q of s.arcs){w.arcs++;A(v>=p.V[q.a]+p.V[q.b]-s.n*event.cost[q.j],"invalid query bound")}}
   function lower(i,t){w.policy++;A(t&&Number.isInteger(t.j),"bad policy");const s=T.states[i];if(t.j===-1)return s.n*C[i];const q=s.arcs.find(q=>q.j===t.j);A(q,"illegal query");return lower(q.a,t.a)+lower(q.b,t.b)-s.n*event.cost[t.j]}
   const lo=lower(0,p.tree);A(lo===p.lo&&p.hi===p.V[0]&&lo===p.hi,"not exact optimal proof");return lo/T.N
 }
 const shapes=new Map();
 function shape(m,h){const k=m+":"+h;if(!shapes.has(k))shapes.set(k,topology(m,h));return shapes.get(k)}
 function core(w){return {...W(),support:0,restrict:0,pattern:0,lift:0,prep:0}}
 function bitSupport(T,f,w){
   const vars=[];for(let j=0;j<T.m;j++){w.support+=4;if(((f^(f>>BigInt(2**j)))&(T.all^T.qs[j]))!==0n)vars.push(j)}
   let z=f,m=T.m;
   // Keep the order of relevant variables, removing irrelevant coordinates.
   for(let j=T.m-1;j>=0;j--)if(!vars.includes(j)){
     const t=shape(m,0);z&=t.all^t.qs[j];w.restrict+=2;
     for(let k=j+1;k<m;k++){z=(z&~t.qs[k])|((z&t.qs[k])>>BigInt(2**(k-1)));w.restrict+=4}m--;
   }
   const u=shape(vars.length,Math.min(T.h,vars.length));A(z<=u.all);return {vars,u,f:normalize(u,z)};
 }
 function patterns(u,f,w){
   // Determine all minimal unanimous cubes through the maximum query depth.
   const C=new Uint8Array(u.states.length),index=new Map(),out=[];
   for(const s of u.states){C[s.i]=Number(fact(f,s,w));w.pattern++;index.set(s.k+":"+s.b,s.i)}
   for(const s of u.states)if(C[s.i]){
     let minimal=true;for(let j=0;j<u.m;j++)if(s.k>>j&1){w.pattern++;const k=s.k&~(1<<j),b=s.b&k;if(C[index.get(k+":"+b)]){minimal=false;break}}
     if(minimal){out.push([s.k,s.b]);w.pattern++}
   }return out
 }
 function prep(T,w){const z=Array(T.m).fill(0n),o=Array(T.m).fill(0n);
   for(const s of T.states)for(let j=0;j<T.m;j++){w.prep++;if(s.k>>j&1){if(s.b>>j&1)o[j]|=s.bit;else z[j]|=s.bit;w.prep++}}
   return {z,o,all:(1n<<BigInt(T.states.length))-1n}
 }
 class PatternIndex{
   constructor(cap){this.cap=cap;this.bytes=0;this.map=new Map();this.hits=0;this.misses=0;this.evictions=0;this.peak=0;this.prepared=new Set()}
   get(u,f,w){
     // Exact reduced function, ordered coordinates, depth. No hash-only match.
     const key=u.m+":"+u.h+":"+f.toString(16);w.lookup++;if(this.map.has(key)){const r=this.map.get(key);this.map.delete(key);this.map.set(key,r);this.hits++;return r.p}
     this.misses++;const topo=u.m+":"+u.h;if(!this.prepared.has(topo)){this.prepared.add(topo);w.prep+=u.states.length+u.arcCount+u.m*u.N}
     const p=patterns(u,f,w),n=2+Math.ceil(u.N/8)+2*p.length;
     if(n<=this.cap){while(this.bytes+n>this.cap){const k=this.map.keys().next().value;this.bytes-=this.map.get(k).n;this.map.delete(k);w.evictions++;this.evictions++}this.map.set(key,{p,n});this.bytes+=n;this.peak=Math.max(this.peak,this.bytes);w.storeBytes+=n}
     A(this.bytes<=this.cap);return p
   }
 }
 class SupportCache{
   constructor(T,cap,mode){this.T=T;this.mode=mode;this.fullCap=mode==="hybrid"?Math.floor(cap/2):0;this.patterns=new PatternIndex(cap-this.fullCap);this.full=new Map();this.bytes=0;this.peak=0;this.hits=0;this.misses=0;this.evictions=0;this.slot=T.payloadMathBytes+T.stateBytes;this.prep=null}
   get(f,w){
     if(!this.prep)this.prep=prep(this.T,w);
     if(this.mode==="hybrid"){w.lookup++;const r=this.full.get(f);if(r!==undefined){this.full.delete(f);this.full.set(f,r);this.hits++;return r}this.misses++}
     const {vars,u,f:z}=bitSupport(this.T,f,w),p=this.patterns.get(u,z,w);let col=0n;
     for(const [k,b] of p){let a=this.prep.all;for(let j=0;j<vars.length;j++){w.lift++;if(k>>j&1){a&=b>>j&1?this.prep.o[vars[j]]:this.prep.z[vars[j]];w.lift++}}col|=a;w.lift++}
     if(this.mode==="hybrid"&&this.slot<=this.fullCap){while(this.bytes+this.slot>this.fullCap){this.full.delete(this.full.keys().next().value);this.bytes-=this.slot;this.evictions++;w.evictions++}this.full.set(f,col);this.bytes+=this.slot;w.storeBytes+=this.slot}
     this.peak=Math.max(this.peak,this.bytes+this.patterns.bytes);A(this.bytes<=this.fullCap&&this.patterns.bytes<=this.patterns.cap);return col
   }
 }
 // Exact direct audit of the projection theorem, including a constant
 // function, moved support coordinates, complement and fully random functions.
 let projectionChecks=0,patternChecks=0,antichainChecks=0;
 for(let seed=1;seed<=24;seed++){
   const T=Ts[seed%3],R=rng(seed*973+19),f=seed%6===0?0n:seed%6===1?T.qs[R(T.m)]:sample(T,R,seed%2?"mixed":"mux"),w=core(),z=bitSupport(T,f,w);
   for(let x=0;x<T.N;x++){let y=0;for(let j=0;j<z.vars.length;j++)y|=(x>>z.vars[j]&1)<<j;
     // Normalization can complement the projected function, so compare
     // the XOR relative to the value at assignment zero.
     const a=Number((f>>BigInt(x))&1n)^Number(f&1n),b=Number((z.f>>BigInt(y))&1n)^Number(z.f&1n);A(a===b);projectionChecks++}
   const p=patterns(z.u,z.f,w);for(let i=0;i<p.length;i++)for(let j=0;j<p.length;j++)if(i!==j){A(!((p[i][0]&p[j][0])===p[i][0]&&(p[j][1]&p[i][0])===p[i][1]),"nonminimal cube");antichainChecks++}
   const c=new SupportCache(T,8192,"support");A(c.get(normalize(T,f),w)===packedColumn(T,f,W()));A(c.get(normalize(T,T.all^f),w)===packedColumn(T,f,W()));patternChecks+=2
 }
 // Independently move support variables and keep the reduced ordered
 // function fixed across a dimension and horizon change.
 let relocationChecks=0;
 for(let k=2;k<=4;k++){
   const a=topology(6,3),b=topology(8,4),f=mask(a,x=>Number((x&((1<<k)-1))===((1<<k)-1))),g=mask(b,x=>{for(let j=0;j<k;j++)if(!(x>>(2*j)&1))return 0;return 1}),u=bitSupport(a,f,core()),v=bitSupport(b,g,core());
   A(u.f===v.f&&u.vars.length===v.vars.length);relocationChecks++;
 }
 const modes=["direct","packed","support","hybrid"],rows=[];let coverageChecks=0,proofChecks=0;
 function run(data,cap){
   const T=data.T,proofs=data.events.map(e=>produce(T,e)),arms={};
   for(const mode of modes){
     const cache=mode==="direct"?null:mode==="packed"?new Cache(T,"packed",cap):new SupportCache(T,cap,mode),tot=core();let utility=0,distinct=0;
     for(let i=0;i<data.events.length;i++){const e=data.events[i],w=core(),F=weights(T,e.fs,w);distinct+=F.size;const C=mode==="direct"?direct(T,F,w):columns(T,F,w,cache,"packed");
       for(let j=0;j<C.length;j++){A(C[j]===proofs[i].C[j],"coverage disagreement");coverageChecks++}
       const v=check(T,e,proofs[i],C,w);A(v===proofs[i].lo/T.N);proofChecks++;utility+=v;for(const k of Object.keys(tot))tot[k]+=w[k]
     }
     arms[mode]={utility,distinct,work:units(tot),components:tot,fullHits:cache?cache.hits:0,fullMisses:cache?cache.misses:0,patternHits:cache instanceof SupportCache?cache.patterns.hits:0,patternMisses:cache instanceof SupportCache?cache.patterns.misses:0,peakBytes:cache?cache.peak:0,evictions:cache?cache.evictions+(cache instanceof SupportCache?cache.patterns.evictions:0):0}
   }
   return {seed:data.seed,shared:data.shared,m:T.m,h:T.h,family:data.family,cap,requests:data.events.length,arms}
 }
 for(const shared of [true,false])for(let seed=40201;seed<=40206;seed++){const data=session(seed,Ts[seed%2],shared,32);for(const cap of [2048,8192])rows.push(run(data,cap))}
 for(const shared of [true,false])for(let seed=40301;seed<=40304;seed++){const data=session(seed,Ts[2],shared,16);rows.push(run(data,8192))}
 const summary={};for(const wide of [false,true])for(const shared of [true,false])for(const cap of wide?[8192]:[2048,8192]){
   const a=rows.filter(r=>(r.m===8)===wide&&r.shared===shared&&r.cap===cap),key=(wide?"wide":"main")+":"+(shared?"shared":"novel")+":"+cap,out={};
   for(const mode of modes){const z=a.map(r=>r.arms[mode]);out[mode]={};for(const k of ["utility","distinct","work","fullHits","fullMisses","patternHits","patternMisses","peakBytes","evictions"])out[mode][k]=mean(z.map(r=>r[k]));out[mode].components=Object.fromEntries(Object.keys(z[0].components).map(k=>[k,mean(z.map(r=>r.components[k]))]))}summary[key]=out
 }
 return {evidence:"fresh finite support-projection and minimal-certificate antichain verification; no latency or native-model claim",config:{mainSessionsPerPanel:6,requests:32,wideSessionsPerPanel:4,wideRequests:16,capacities:[2048,8192]},checks:{projection:projectionChecks,patterns:patternChecks,antichain:antichainChecks,relocation:relocationChecks,coverage:coverageChecks,proofs:proofChecks},summary,rows,limits:"ordered support coordinates and fixed product prior topology. Every constant cube is a refinement of some minimal constant cube of its support projection; independent full coverage/proof audit. Depth-limited pattern key includes reduced dimension and min(h,k), so different depth keys are not blindly reused. Pattern payload proxy charges dimension/horizon header, reduced truth mask and two one-byte masks per minimal cube (m<=8); full bitmap charges truth mask and packed column. Hybrid fixed half-cap split. Precomputed support topologies charged once per used shape by node/arc/assignment proxy on pattern miss; lift masks charged once per session. Intermediate prep matrices, topology, actual object/key/index sizes and BigInt arithmetic width excluded from payload cap; no physical memory or timing claim. Direct and full-packed arms use same fresh stream and full topology. Producer, generator and independent audits unpriced. Fresh panel draws new functions but can have incidental equalities."}
}
