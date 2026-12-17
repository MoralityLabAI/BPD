/* LDT28C: dense-entropy controls and per-function guarded checker. */
export function entropyCampaign(){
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
 function denseRandom(T,R){return mask(T,()=>R(2))}
 function stream(seed,T,kind){
   const R=rng(seed*8191+20261130),pool=Array.from({length:48},()=>denseRandom(T,R)),seen=new Set(),events=[];let sparse=0,dense=0,repeat=0;
   for(let t=0;t<16;t++){const fs=[];for(let j=0;j<24;j++){
     let f;
     const isSparse=kind==="mixed"&&R(2)===0;
     if(isSparse){f=sample(T,R,["parity","and","mux"][R(3)]);sparse++}
     else {f=kind==="repeated_dense"&&R(100)<92?pool[R(pool.length)]:denseRandom(T,R);dense++}
     f=normalize(T,f);if(seen.has(f))repeat++;seen.add(f);fs.push(R(2)?T.all^f:f)
   }events.push({id:t,fs,cost:Array.from({length:T.m},()=>1+R(3))})}
   return {seed,T,kind,events,sparse,dense,repeat}
 }
 // Fixed rule selected before this control: for every exact function, reuse
 // a full bitmap if resident; otherwise only invoke the support-pattern
 // compiler if the exact support has at most four variables. Dense first
 // sightings are evaluated directly, and second sightings may be admitted.
 // This is an inexpensive hybrid, not an oracle choosing the cheapest arm.
 class Guard{
   constructor(T,cap){this.T=T;this.cap=cap;this.patterns=new PatternIndex(Math.floor(cap/4));this.fullCap=cap-this.patterns.cap;this.full=new Map();this.seen=new Map();this.bytes=0;this.peak=0;this.prep=null;this.slot=T.payloadMathBytes+T.stateBytes;this.hits=0;this.directs=0;this.admissions=0;this.supports=0;this.evictions=0}
   insert(f,col,w){if(this.slot>this.fullCap)return;while(this.bytes+this.slot>this.fullCap){this.full.delete(this.full.keys().next().value);this.bytes-=this.slot;w.evictions++;this.evictions++}this.full.set(f,col);this.bytes+=this.slot;w.storeBytes+=this.slot;this.admissions++}
   get(f,w){
     w.lookup++;if(this.full.has(f)){const c=this.full.get(f);this.full.delete(f);this.full.set(f,c);this.hits++;return c}
     // A bounded exact two-touch history for dense functions. Its logical
     // key bytes are recorded separately from the lemma payload budget.
     w.lookup++;const repeat=this.seen.has(f);if(repeat)this.seen.delete(f);this.seen.set(f,true);if(this.seen.size>128){this.seen.delete(this.seen.keys().next().value);w.evictions++}
     const vars=[];for(let j=0;j<this.T.m;j++){w.support+=4;if(((f^(f>>BigInt(2**j)))&(this.T.all^this.T.qs[j]))!==0n)vars.push(j)}
     if(vars.length>4){
       if(!repeat){this.directs++;return null}
       const c=packedColumn(this.T,f,w);this.insert(f,c,w);this.peak=Math.max(this.peak,this.bytes+this.patterns.bytes);return c
     }
     this.supports++;const z=bitSupport(this.T,f,w); // charge repeated support scan explicitly
     if(!this.prep)this.prep=prep(this.T,w);
     const p=this.patterns.get(z.u,z.f,w);let col=0n;
     for(const [k,b] of p){let a=this.prep.all;for(let j=0;j<z.vars.length;j++){w.lift++;if(k>>j&1){a&=b>>j&1?this.prep.o[z.vars[j]]:this.prep.z[z.vars[j]];w.lift++}}col|=a;w.lift++}
     this.insert(f,col,w);this.peak=Math.max(this.peak,this.bytes+this.patterns.bytes);return col
   }
   coverage(F,w){
     const T=this.T,C=new Int32Array(T.states.length),P=Array(6).fill(0n);let any=false;
     for(const [f,n] of F){const c=this.get(f,w);
       if(c===null){for(const s of T.states)if(fact(f,s,w)){C[s.i]+=n;w.adds++}continue}
       any=true;let z=n,b=0;while(z){w.logic++;if(z&1){let carry=c,k=b;while(carry){A(k<P.length);const x=P[k]&carry;P[k]^=carry;carry=x;k++;w.logic+=3}}z>>=1;b++}
     }
     if(any)for(const s of T.states){let n=0;for(let i=0;i<P.length;i++){w.decode++;if(P[i]&s.bit)n+=2**i}C[s.i]+=n;w.adds++}
     A(this.bytes<=this.fullCap&&this.patterns.bytes<=this.patterns.cap);return C
   }
 }
 const modes=["direct","packed","support","hybrid","guarded"],rows=[];let coverageChecks=0,proofChecks=0;
 for(const kind of ["unique_dense","repeated_dense","mixed"])for(let seed=40401;seed<=40404;seed++){
   const data=stream(seed,Ts[2],kind),T=data.T,cap=8192,proofs=data.events.map(e=>produce(T,e)),arms={};
   for(const mode of modes){const cache=mode==="direct"?null:mode==="packed"?new Cache(T,"packed",cap):mode==="guarded"?new Guard(T,cap):new SupportCache(T,cap,mode),tot=core();let utility=0;
     for(let i=0;i<data.events.length;i++){const e=data.events[i],w=core(),F=weights(T,e.fs,w),C=mode==="direct"?direct(T,F,w):mode==="guarded"?cache.coverage(F,w):columns(T,F,w,cache,"packed");
       for(let j=0;j<C.length;j++){A(C[j]===proofs[i].C[j]);coverageChecks++}
       const v=check(T,e,proofs[i],C,w);A(v===proofs[i].lo/T.N);proofChecks++;utility+=v;for(const k of Object.keys(tot))tot[k]+=w[k]
     }
     arms[mode]={utility,work:units(tot),components:tot,peakBytes:cache?cache.peak:0,fullHits:cache?cache.hits:0,patternHits:cache&&cache.patterns?cache.patterns.hits:0,patternMisses:cache&&cache.patterns?cache.patterns.misses:0,directFunctions:cache instanceof Guard?cache.directs:0,supportFunctions:cache instanceof Guard?cache.supports:0,admissions:cache instanceof Guard?cache.admissions:0,historyKeys:cache instanceof Guard?cache.seen.size:0}
   }
   rows.push({seed,kind,sparse:data.sparse,dense:data.dense,repeat:data.repeat,arms})
 }
 const summary={};for(const kind of ["unique_dense","repeated_dense","mixed"]){const z=rows.filter(r=>r.kind===kind),arms={};for(const mode of modes){const x=z.map(r=>r.arms[mode]);arms[mode]={};for(const k of Object.keys(x[0]).filter(k=>k!=="components"))arms[mode][k]=mean(x.map(r=>r[k]));arms[mode].components=Object.fromEntries(Object.keys(x[0].components).map(k=>[k,mean(x.map(r=>r.components[k]))]))}summary[kind]={meanRepeat:mean(z.map(r=>r.repeat)),arms}}
 return {evidence:"fresh high-entropy synthetic control and fixed-rule guarded coverage checker; no measured runtime",config:{seeds:4,requests:16,variables:8,horizon:4,cap:8192},checks:{coverage:coverageChecks,proofs:proofChecks},summary,rows,limits:"unique_dense draws fresh random masks, repeated_dense samples recurring 48-mask pool with 92% probability, mixed includes sparse parity/and/mux plus fresh dense masks. Same inputs across arms, four seeds repeated across kinds. Guard rule support<=4 and two-touch dense admission fixed before execution; full/pattern payload split 75/25. Dense history bounded to 128 exact mask keys (at most 4096 mask payload bytes plus metadata, outside 8192-byte lemma cache); report this extra overhead and count lookup/eviction, no equal-total-physical-memory claim. Full support scan charged including duplicated sparse scan. Pattern topology and lift prep charged as in B; actual BigInt widths, allocation, runtime, producer, generation and independent audits unpriced."}
}
