/* LDT28A: exact elementary coverage lemmas and packed workload aggregation. */
export function lemmaCampaign(){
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
 let topologyChecks=0,importChecks=0,rejections=0,monotoneChecks=0;
 // Validate cube masks by explicit assignment tests, and child partitions.
 for(const T of Ts)for(const s of T.states){let expected=0n;for(let x=0;x<T.N;x++){if((x&s.k)===s.b)expected|=1n<<BigInt(x);topologyChecks++}A(expected===s.S&&pop(s.S)===s.n);for(const q of s.arcs){A(!(T.states[q.a].S&T.states[q.b].S)&&(T.states[q.a].S|T.states[q.b].S)===s.S);topologyChecks++}}
 function importColumn(T,f,bits,w){A(typeof bits==="bigint"&&bits>=0n,"format");const correct=packedColumn(T,f,w);A(bits===correct,"incorrect imported lemma");return correct}
 function reject(fn){let bad=false;try{fn()}catch(e){bad=true}A(bad,"tamper accepted");rejections++}
 for(let seed=1;seed<=16;seed++){const T=Ts[seed%3],f=sample(T,rng(seed+123),"mixed"),w=W(),col=packedColumn(T,f,w);A(importColumn(T,f,col,W())===col);A(packedColumn(T,T.all^f,W())===col);importChecks+=2;
   reject(()=>importColumn(T,f,col^T.states[seed%T.states.length].bit,W()));
   for(const s of T.states)if(col&s.bit)for(const q of s.arcs){A((col&T.states[q.a].bit)&&(col&T.states[q.b].bit));monotoneChecks++}
 }
 {const T=Ts[0],event={fs:Array(24).fill(T.qs[0]),cost:Array(T.m).fill(1)},p=produce(T,event),C=direct(T,weights(T,event.fs,W()),W());A(check(T,event,p,C,W())===23);reject(()=>check(T,event,{...p,lo:p.lo+1},C,W()));const V=p.V.slice();V[0]--;reject(()=>check(T,event,{...p,V,hi:V[0]},C,W()));reject(()=>check(T,event,{...p,tree:{j:T.m}},C,W()))}
 const modes=["direct","dense","packed","packed_cold"],rows=[];let coverageChecks=0,proofChecks=0;
 function run(data,cap){
   const {T}=data,proofs=data.events.map(e=>produce(T,e)),arms={};
   for(const mode of modes){const cache=mode==="direct"?null:new Cache(T,mode==="dense"?"dense":"packed",mode==="packed_cold"?0:cap),tot=W();let utility=0,distinct=0;
     for(let i=0;i<data.events.length;i++){const e=data.events[i],w=W(),F=weights(T,e.fs,w);distinct+=F.size;const C=mode==="direct"?direct(T,F,w):columns(T,F,w,cache,mode==="dense"?"dense":"packed");
       for(let j=0;j<C.length;j++){A(C[j]===proofs[i].C[j],"coverage mismatch");coverageChecks++}
       const v=check(T,e,proofs[i],C,w);A(v===proofs[i].lo/T.N);proofChecks++;utility+=v;for(const k of Object.keys(tot))tot[k]+=w[k]
     }arms[mode]={utility,distinct,work:units(tot),components:tot,hits:cache?cache.hits:0,misses:cache?cache.misses:0,peakBytes:cache?cache.peak:0,evictions:cache?cache.evictions:0,columnBytes:cache?cache.slot:0}
   }
   return {seed:data.seed,shared:data.shared,m:T.m,h:T.h,family:data.family,cap,requests:data.events.length,arms};
 }
 for(const shared of [true,false])for(let seed=40001;seed<=40006;seed++){const T=Ts[seed%2],data=session(seed,T,shared,32);for(const cap of [2048,8192])rows.push(run(data,cap))}
 // Larger topology transfer: separate fresh sessions, more costly proofs.
 for(const shared of [true,false])for(let seed=40101;seed<=40102;seed++){const data=session(seed,Ts[2],shared,16);rows.push(run(data,8192))}
 const summary={};
 for(const wide of [false,true])for(const shared of [true,false])for(const cap of wide?[8192]:[2048,8192]){
   const a=rows.filter(r=>(r.m===8)===wide&&r.shared===shared&&r.cap===cap),key=(wide?"wide":"main")+":"+(shared?"shared":"novel")+":"+cap,out={};
   for(const mode of modes){const z=a.map(r=>r.arms[mode]);out[mode]={};for(const k of ["utility","distinct","work","hits","misses","peakBytes","evictions","columnBytes"])out[mode][k]=mean(z.map(r=>r[k]));out[mode].components=Object.fromEntries(Object.keys(z[0].components).map(k=>[k,mean(z.map(r=>r.components[k]))]))}
   summary[key]=out
 }
 return {evidence:"exact finite amortized checker, coverage columns and bitplane accumulation; no native-model or physical latency claim",config:{mainSessionsPerPanel:6,requests:32,wideSessionsPerPanel:2,wideRequests:16,capacities:[2048,8192],workloadSize:24},topologies:Ts.map(T=>({m:T.m,h:T.h,states:T.states.length,arcs:T.arcCount,truthBytes:T.payloadMathBytes,packedColumnBytes:T.stateBytes})),checks:{topology:topologyChecks,imports:importChecks,rejected:rejections,monotonicity:monotoneChecks,coverage:coverageChecks,proofs:proofChecks},summary,rows,limits:"uniform independent bits, complete cube topology shared across arms; coverage lemmas depend only on exact normalized function and fixed dimension/horizon/state enumeration, not query costs or workload weights. Internal columns computed by checker; untrusted imports recomputed in separate fixture, no malicious memory claim. LRU capacity counts truth mask plus dense/packed coverage payload bytes, excludes keys/object/Map/refcounts and working arrays. Store bytes reported separately, not counted in work proxy; work units charge grouping, semantic tests, dense reads/additions, packing, packed arithmetic, decoding, lookups, eviction and full proof traversal. BigInt operand widths, runtime allocation, topology construction, producer, final independent audit and timing excluded. Repeated capacity settings and family seeds not independent model roots. Novel panel has fresh function draws, incidental equality allowed. Synthetic development only."}
}
