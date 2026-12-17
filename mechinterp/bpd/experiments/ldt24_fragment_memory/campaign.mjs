/* LDT24: exact compositional policy fragments and bounded reuse. */
export function ldt24(){
  const assert=(x,m="assert")=>{if(!x)throw Error(m)},sum=a=>a.reduce((x,y)=>x+y,0),mean=a=>sum(a)/a.length;
  function rng(seed){let x=seed>>>0;return n=>{x^=x<<13;x^=x>>>17;x^=x<<5;return (x>>>0)%n}}
  function sort(a,cmp){for(let i=1;i<a.length;i++){const x=a[i];let j=i;while(j>0&&cmp(a[j-1],x)>0){a[j]=a[j-1];j--}a[j]=x}return a}
  function pop(x){let n=0;while(x){x&=x-1n;n++}return n}
  function universe(m){const N=2**m,all=(1n<<BigInt(N))-1n,qs=Array.from({length:m},(_,j)=>{let z=0n;for(let x=0;x<N;x++)if(x>>j&1)z|=1n<<BigInt(x);return z});return {m,N,all,qs}}
  function mask(U,f){let z=0n;for(let x=0;x<U.N;x++)if(f(x))z|=1n<<BigInt(x);return z}
  function bank(R,U,n){
    return Array.from({length:n},()=>{const v=[];while(v.length<4){const j=1+R(U.m-1);if(!v.includes(j))v.push(j)}const k=1+R(4),t=R(4),neg=R(2);return mask(U,x=>{const b=i=>x>>i&1;return (t===0?0:t===1?v.slice(0,k).reduce((a,j)=>a^b(j),0):t===2?Number(v.slice(0,k).every(j=>b(j))):b(v[b(v[0])?2:1]))^neg})})
  }
  function session(seed,shared,len=40){
    const R=rng(seed*8191+20261130),U=universe(6+R(2)),cost=Array.from({length:U.m},()=>1+R(2));cost[0]=1;
    const banks=Array.from({length:8},()=>bank(R,U,24)),tests=Array.from({length:8},()=>bank(R,U,48)),pairs=new Map(),events=[];
    for(let i=0;i<len;i++){
      let a=R(8),b=R(8);
      if(i%7===0&&events.length){const w=events[R(events.length)];a=w.a;b=w.b}
      const id=shared?a+":"+b:String(i);
      if(!pairs.has(id)){
        const join=(p,q)=>p.map((f,k)=>(f&~U.qs[0])|(q[k]&U.qs[0]));
        pairs.set(id,{...U,cost,h:3,id,a:shared?a:"a"+i,b:shared?b:"b"+i,scope:seed,plan:join(shared?banks[a]:bank(R,U,24),shared?banks[b]:bank(R,U,24)),test:join(shared?tests[a]:bank(R,U,48),shared?tests[b]:bank(R,U,48))});
      }
      events.push(pairs.get(id));
    }
    return {seed,shared,events};
  }
  class Cache{
    constructor(cap){this.cap=cap;this.map=new Map();this.slots=0}
    get(k,w){w.lookup++;const r=this.map.get(k);if(!r)return null;this.map.delete(k);this.map.set(k,r);return r}
    put(k,x,n,w){if(n>this.cap)return;if(this.map.has(k)){this.slots-=this.map.get(k).slots;this.map.delete(k)}while(this.slots+n>this.cap){const k0=this.map.keys().next().value;this.slots-=this.map.get(k0).slots;this.map.delete(k0);w.evictions++}this.map.set(k,{...x,slots:n});this.slots+=n;w.store+=n;assert(this.slots<=this.cap)}
  }
  const fresh=()=>({group:0,inspect:0,arcs:0,assembly:0,signature:0,lookup:0,store:0,evictions:0,validation:0});
  function compiler(w,mode,cache,registry,check){
    const weights=new Map(),memo=new Map(),cv=new Map(),work=fresh();let hits=0,cross=0,misses=0,registrations=0;
    for(const f of w.plan){work.group++;const z=f<(w.all^f)?f:w.all^f;weights.set(z,(weights.get(z)||0)+1)}
    function C(S){if(!cv.has(S)){let n=0;for(const [f,k] of weights){work.inspect++;const z=f&S;if(!z||z===S)n+=k}cv.set(S,n)}return cv.get(S)}
    function signature(S,d){
      const r=new Map();let offset=0;
      for(const [f,n] of weights){work.signature++;let z=f&S;if(!z||z===S){offset+=n;continue}if(z>(S^z))z=S^z;r.set(z,(r.get(z)||0)+n)}
      const pairs=sort([...r],(a,b)=>{work.signature++;return a[0]<b[0]?-1:a[0]>b[0]?1:0});
      const key=[w.scope,S.toString(16),d,w.cost.join(","),...pairs.map(([f,n])=>f.toString(16)+":"+n)].join("/");
      work.signature+=key.length;
      return {key:"g/"+key,offset};
    }
    function structural(S,d){
      const lo=S&~w.qs[0],hi=S&w.qs[0];if(lo&&hi)return null;
      const branch=hi?1:0,bank=branch?w.b:w.a,norm=branch?S>>1n:S,reg=w.scope+"/"+bank;
      if(!registry.has(reg)){
        const full=signature(branch?w.qs[0]:w.all&~w.qs[0],w.h-1);
        work.validation+=full.key.length;registry.add(reg);registrations++;
      }
      const key="h/"+[w.scope,bank,norm.toString(16),d,w.cost.join(",")].join("/");
      work.signature+=key.length;work.validation+=5+w.m;return {key,offset:0};
    }
    function solve(S,d){
      const k=S+":"+d;if(memo.has(k))return memo.get(k);
      let external=null;if(cache&&d>0){
        if(mode==="generic_all"||(mode==="generic_deep"&&d>=2))external=signature(S,d);
        if(mode==="handle_fragments"&&d>=2)external=structural(S,d);
      }
      const n=pop(S);
      if(external){const got=cache.get(external.key,work);if(got){hits++;cross+=Number(got.origin!==w.id);const out={v:got.relative+n*external.offset,j:got.j};check(w,S,d,out);memo.set(k,out);return out}misses++}
      let best={v:n*C(S),j:-1};
      if(d&&mode!=="stop")for(let j=0;j<w.m;j++){const a=S&~w.qs[j],b=S&w.qs[j];if(!a||!b)continue;work.arcs++;const v=(mode==="greedy"?pop(a)*C(a)+pop(b)*C(b):solve(a,d-1).v+solve(b,d-1).v)-n*w.cost[j];if(v>best.v)best={v,j}}
      memo.set(k,best);
      if(external)cache.put(external.key,{relative:best.v-n*external.offset,j:best.j,origin:w.id},1,work);
      return best;
    }
    const p=new Map();function walk(S,d){work.assembly++;const r=solve(S,d);p.set(S+":"+d,r.j);if(r.j>=0){walk(S&~w.qs[r.j],d-1);walk(S&w.qs[r.j],d-1)}}
    const v=solve(w.all,w.h).v;walk(w.all,w.h);
    return {p,v,work,units:sum(Object.values(work)),hits,cross,misses,registrations};
  }
  function oracle(w){
    const mem=new Map();
    function v(S,d){const k=S+":"+d;if(mem.has(k))return mem.get(k);let best={v:pop(S)*w.plan.reduce((a,f)=>a+Number(!(S&f)||(S&f)===S),0),j:-1};if(d)for(let j=0;j<w.m;j++){const a=S&~w.qs[j],b=S&w.qs[j];if(a&&b){const z=v(a,d-1).v+v(b,d-1).v-pop(S)*w.cost[j];if(z>best.v)best={v:z,j}}}mem.set(k,best);return best}
    v(w.all,w.h);return v;
  }
  function score(w,p){
    let pn=0,tn=0,cert=0,queries=0;
    for(let x=0;x<w.N;x++){
      let S=w.all,d=w.h,c=0;
      while(true){const j=p.get(S+":"+d);assert(j!==undefined,"policy missing");if(j<0)break;assert(d>0&&S&w.qs[j]&&S&~w.qs[j]);S=x>>j&1?S&w.qs[j]:S&~w.qs[j];d--;c+=w.cost[j];queries++}
      assert(S&(1n<<BigInt(x)));
      pn+=w.plan.reduce((a,f)=>a+Number(!(S&f)||(S&f)===S),0)-c;
      for(const f of w.test){const z=S&f;if(!z||z===S){assert(Number(z===S)===Number(!!(f&(1n<<BigInt(x)))));tn++;cert++}}
      tn-=w.test.length/w.plan.length*c;
    }
    return {plan:pn/w.N,test:tn/w.N*w.plan.length/w.test.length,cert,queries:queries/w.N};
  }
  function simulate(data,cap){
    const modes=["stop","greedy","exact","whole_handle","generic_all","generic_deep","handle_fragments"],arms={},O=new Map();let rootChecks=0,hitChecks=0,certChecks=0;
    function getO(w){if(!O.has(w.id))O.set(w.id,oracle(w));return O.get(w.id)}
    function check(w,S,d,r){const o=getO(w)(S,d);assert(r.v===o.v&&r.j===o.j,"fragment mismatch "+w.id);hitChecks++}
    for(const mode of modes){
      const cache=new Cache(cap),registry=new Set(),rows=[];
      for(const w of data.events){
        let r;
        if(mode==="whole_handle"){
          const work=fresh(),key="whole/"+w.scope+"/"+w.id;work.validation+=w.m+3;
          if(!registry.has(key)){registry.add(key);work.signature+=w.plan.reduce((n,f)=>n+f.toString(16).length+1,0)}
          const old=cache.get(key,work);
          if(old)r={p:old.p,v:old.v,work,hits:1,cross:0,misses:0,registrations:0};
          else{r=compiler(w,"exact",null,new Set(),check);for(const k of Object.keys(work))r.work[k]+=work[k];cache.put(key,{p:r.p,v:r.v},r.p.size,r.work);r.misses=1}
          r.units=sum(Object.values(r.work));
        }else r=compiler(w,mode,["generic_all","generic_deep","handle_fragments"].includes(mode)?cache:null,registry,check);
        const s=score(w,r.p);certChecks+=s.cert;
        if(!["stop","greedy"].includes(mode)){const o=getO(w)(w.all,w.h);assert(r.v===o.v&&s.plan===o.v/w.N);rootChecks++}
        rows.push({id:w.id,plan:s.plan,test:s.test,units:r.units,hits:r.hits,cross:r.cross,misses:r.misses,registrations:r.registrations,work:r.work,slots:cache.slots,queries:s.queries});
      }
      arms[mode]={gross:sum(rows.map(x=>x.test)),planning:sum(rows.map(x=>x.plan)),units:sum(rows.map(x=>x.units)),hits:sum(rows.map(x=>x.hits)),cross:sum(rows.map(x=>x.cross)),misses:sum(rows.map(x=>x.misses)),registrations:sum(rows.map(x=>x.registrations))};
    }
    return {seed:data.seed,shared:data.shared,capacity:cap,unique:new Set(data.events.map(w=>w.id)).size,rootChecks,hitChecks,certChecks,arms};
  }
  const rows=[];
  for(const shared of [true,false])for(let seed=33001;seed<33009;seed++){const d=session(seed,shared);for(const cap of [64,256])rows.push(simulate(d,cap))}
  const summary={};
  for(const shared of [true,false])for(const cap of [64,256]){
    const z=rows.filter(r=>r.shared===shared&&r.capacity===cap),arms={};
    for(const a of Object.keys(z[0].arms)){const x=z.map(r=>r.arms[a]);arms[a]={gross:mean(x.map(r=>r.gross)),units:mean(x.map(r=>r.units)),hits:mean(x.map(r=>r.hits)),cross:mean(x.map(r=>r.cross)),net001:mean(x.map(r=>r.gross-.001*r.units)),net0001:mean(x.map(r=>r.gross-.0001*r.units))}}
    summary[(shared?"shared":"unrelated")+":"+cap]={meanUnique:mean(z.map(r=>r.unique)),arms};
  }
  let approxChecks=0;const approxRows=[];
  function counts(w,fs){const c=new Map();for(const f of fs){const k=f<(w.all^f)?f:w.all^f;c.set(k,(c.get(k)||0)+1)}return c}
  function l1(a,b){return sum([...new Set([...a.keys(),...b.keys()])].map(k=>Math.abs((a.get(k)||0)-(b.get(k)||0))))}
  for(let seed=34001;seed<34049;seed++){
    const w=session(seed,true,2).events[0],base=compiler(w,"exact",null,new Set(),()=>{}),R=rng(seed*977+9),row={seed,arms:{}};
    for(const k of [1,2,4,8]){const p=w.plan.slice(),f=bank(R,w,k);for(let i=0;i<k;i++)p[i]=f[i];const z={...w,plan:p,test:p},old=score(z,base.p).plan,opt=oracle(z)(z.all,z.h).v/z.N,bound=l1(counts(w,w.plan),counts(w,p)),regret=opt-old;assert(regret>=0&&regret<=bound&&bound<=2*k);approxChecks+=3;row.arms[k]={regret,bound,accepted:bound<=2}}
    approxRows.push(row);
  }
  const approx={};for(const k of [1,2,4,8]){const x=approxRows.map(r=>r.arms[k]);approx[k]={meanRegret:mean(x.map(r=>r.regret)),meanBound:mean(x.map(r=>r.bound)),maxRegret:Math.max(...x.map(r=>r.regret)),accepted:x.filter(r=>r.accepted).length}}
  return {evidence:"synthetic exact finite fragment-cache simulation; no native model or measured runtime",config:{sessionsPerPanel:8,requests:40,capacity:[64,256]},summary,rootChecks:sum(rows.map(r=>r.rootChecks)),hitChecks:sum(rows.map(r=>r.hitChecks)),certificateChecks:sum(rows.map(r=>r.certChecks)),approxChecks,approx,approxRows,rows,limits:"same coordinates and uniform independent binary prior; structural bank IDs trusted by generator, not inferred or cryptographically authenticated. Exact cache hits independently checked. Cached records contain no output labels. Whole policy nodes and scalar DP records use a toy slot unit; key and registry bytes excluded. Units count grouped scans, arcs, assembly, explicit signature scans/sort/key characters, lookup, validation, store, eviction. Mask generation, oracle, evaluation and actual latency excluded. Shared workloads intentionally constructed for fragment reuse; unrelated controls use fresh banks."};
}
