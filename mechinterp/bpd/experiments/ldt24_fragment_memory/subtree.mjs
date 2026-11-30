/* LDT24: exact compositional policy fragments and bounded reuse. */
export function subtreeCampaign(){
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
  function branchMask(w,b,f){return b?(f&w.qs[0])>>1n:f&~w.qs[0]}
  function branchContract(w,b){
    const S=w.all&~w.qs[0],F=w.plan.map(f=>branchMask(w,b,f));
    const canonical=F.map(f=>(f<(S^f)?f:S^f).toString(16)).sort();
    return JSON.stringify([w.scope,w.cost,w.h-1,canonical]);
  }
  function compileBranch(w,b,work){
    const S0=w.all&~w.qs[0],weights=new Map(),memo=new Map(),cv=new Map();
    for(const f of w.plan){work.group++;let z=branchMask(w,b,f);if(z>(S0^z))z=S0^z;weights.set(z,(weights.get(z)||0)+1)}
    function C(S){if(!cv.has(S)){let n=0;for(const [f,k] of weights){work.inspect++;const z=f&S;if(!z||z===S)n+=k}cv.set(S,n)}return cv.get(S)}
    function solve(S,d){const k=S+":"+d;if(memo.has(k))return memo.get(k);let best={v:pop(S)*C(S),j:-1};if(d)for(let j=1;j<w.m;j++){const a=S&~w.qs[j],b=S&w.qs[j];if(!a||!b)continue;work.arcs++;const v=solve(a,d-1).v+solve(b,d-1).v-pop(S)*w.cost[j];if(v>best.v)best={v,j}}memo.set(k,best);return best}
    const p=new Map();function walk(S,d){work.assembly++;const z=solve(S,d);p.set(S+":"+d,z.j);if(z.j>=0){walk(S&~w.qs[z.j],d-1);walk(S&w.qs[z.j],d-1)}}
    const v=solve(S0,w.h-1).v;walk(S0,w.h-1);return {p,v};
  }
  function compileGate(w,cache,registry,work,audit,stats){
    const fragments=[];
    for(const b of [0,1]){
      const bank=b?w.b:w.a,key="subtree/"+[w.scope,bank,w.m,w.h-1,w.cost.join(",")].join("/");
      let r=null;
      if(cache){work.signature+=key.length;work.validation+=w.m+3;
        // Trusted bank identity: full contract audit is outside the priced simulation.
        const contract=branchContract(w,b);
        if(!registry.has(key)){registry.set(key,contract);work.signature+=contract.length+w.plan.length;stats.registrations++}
        else assert(registry.get(key)===contract,"invalid bank identity");
        r=cache.get(key,work);
        if(r){stats.hits++;stats.cross+=Number(r.origin!==w.id);audit(w,b,r)}
      }
      if(!r){r=compileBranch(w,b,work);stats.builds++;if(cache)cache.put(key,{...r,origin:w.id},r.p.size,work)}
      fragments.push(r);
    }
    work.inspect+=w.plan.length;const stop=w.N*w.plan.filter(f=>!f||f===w.all).length,gate=fragments[0].v+fragments[1].v-w.N*w.cost[0],p=new Map();work.assembly++;
    if(gate>stop){p.set(w.all+":"+w.h,0);for(const b of [0,1])for(const [k,j] of fragments[b].p){const [s,d]=k.split(":"),S=BigInt(s)<<BigInt(b);p.set(S+":"+d,j);work.assembly++}}
    else p.set(w.all+":"+w.h,-1);
    return {p,v:Math.max(stop,gate)};
  }
  function simulate(data,cap){
    const modes=["greedy","exact","whole_exact","gate_cold","whole_gate","subtree_handles"],arms={},O=new Map();let exactChecks=0,fragmentChecks=0,rootChecks=0,certChecks=0;
    function getO(w){if(!O.has(w.id))O.set(w.id,oracle(w));return O.get(w.id)}
    function audit(w,b,r){
      const root=b?w.qs[0]:w.all&~w.qs[0],v=getO(w)(root,w.h-1);assert(r.v===v.v,"subtree value mismatch");
      for(const [key,j] of r.p){const [s,d]=key.split(":"),S=BigInt(s)<<BigInt(b);assert(getO(w)(S,+d).j===j,"subtree action mismatch");fragmentChecks++}
    }
    for(const mode of modes){const cache=new Cache(cap),registry=new Map(),rows=[];
      for(const w of data.events){const work=fresh(),stats={hits:0,cross:0,builds:0,registrations:0};let r;
        if(mode==="exact"||mode==="greedy"){r=compiler(w,mode,null,new Set(),()=>{});for(const k of Object.keys(work))work[k]+=r.work[k];stats.builds++}
        else if(mode==="whole_exact"||mode==="whole_gate"){const key="whole/"+w.scope+"/"+w.id;work.validation+=w.m+3;work.signature+=key.length;
          if(!registry.has(key)){registry.set(key,true);work.signature+=w.plan.reduce((z,f)=>z+f.toString(16).length+1,0);stats.registrations++}
          const old=cache.get(key,work);if(old){r=old;stats.hits++}else{
            if(mode==="whole_exact"){r=compiler(w,"exact",null,new Set(),()=>{});for(const k of Object.keys(work))work[k]+=r.work[k];stats.builds++}
            else r=compileGate(w,null,registry,work,audit,stats);
            cache.put(key,{p:r.p,v:r.v},r.p.size,work);
          }
        }else r=compileGate(w,mode==="subtree_handles"?cache:null,registry,work,audit,stats);
        const o=getO(w),s=score(w,r.p);certChecks+=s.cert;
        if(mode!=="greedy")assert(s.plan===r.v/w.N,"realized exact value mismatch "+mode);
        if(mode==="exact"||mode==="whole_exact"){assert(r.v===o(w.all,w.h).v);exactChecks++}
        if(mode.includes("gate")||mode==="subtree_handles"){const C=w.N*w.plan.filter(f=>!f||f===w.all).length,g=o(w.all&~w.qs[0],w.h-1).v+o(w.qs[0],w.h-1).v-w.N*w.cost[0];assert(r.v===Math.max(C,g));rootChecks++}
        rows.push({id:w.id,gross:s.test,planning:s.plan,regret:o(w.all,w.h).v/w.N-s.plan,units:sum(Object.values(work)),...stats,queries:s.queries});
      }
      arms[mode]={};for(const k of ["gross","planning","regret","units","hits","cross","builds","registrations","queries"])arms[mode][k]=sum(rows.map(r=>r[k]));
    }
    return {seed:data.seed,shared:data.shared,capacity:cap,unique:new Set(data.events.map(w=>w.id)).size,exactChecks,fragmentChecks,rootChecks,certChecks,arms};
  }
  const rows=[];
  for(const shared of [true,false])for(let seed=35001;seed<35009;seed++){const d=session(seed,shared,40);for(const cap of [64,256])rows.push(simulate(d,cap))}
  const summary={};
  for(const shared of [true,false])for(const cap of [64,256]){const z=rows.filter(r=>r.shared===shared&&r.capacity===cap),arms={};
    for(const a of Object.keys(z[0].arms)){const x=z.map(r=>r.arms[a]);arms[a]={};for(const k of ["gross","planning","regret","units","hits","cross","builds","registrations","queries"])arms[a][k]=mean(x.map(r=>r[k]));arms[a].net001=mean(x.map(r=>r.gross-.001*r.units));arms[a].net0001=mean(x.map(r=>r.gross-.0001*r.units))}
    summary[(shared?"shared":"unrelated")+":"+cap]={meanUnique:mean(z.map(r=>r.unique)),arms};
  }
  return {evidence:"fresh synthetic gate-first compositional planner; exact within restricted policy class, no runtime or neural transfer claim",config:{sessionsPerPanel:8,requests:40,capacity:[64,256]},summary,exactChecks:sum(rows.map(r=>r.exactChecks)),fragmentChecks:sum(rows.map(r=>r.fragmentChecks)),restrictedRootChecks:sum(rows.map(r=>r.rootChecks)),certificateChecks:sum(rows.map(r=>r.certChecks)),rows,limits:"same fixed coordinates and uniform independent binary prior. Known gate x0 supplied; stop or query gate first then optimize, so restricted vs unrestricted exact. Trusted bank handle supplied by generator. Full contract recomputed offline on each hit for audit, only first registration charged; real attestation absent. Slot capacity counts stored policy nodes, no physical bytes or registry/key storage. Cost proxy counts grouped scans, query arcs, key length, registration, validation, lookup, insertions, eviction and assembly. Generator/masks and independent oracle/evaluation and some arithmetic not charged. New development sessions, not blind confirmation."};
}
