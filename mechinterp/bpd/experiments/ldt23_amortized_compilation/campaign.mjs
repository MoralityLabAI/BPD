/* LDT23: versioned policy caching and amortized compilation economics. */
export function ldt23(){
  const assert=(x,m="assertion")=>{if(!x)throw Error(m)},sum=a=>a.reduce((x,y)=>x+y,0),mean=a=>sum(a)/a.length;
  const pop=x=>{let n=0;while(x){x&=x-1n;n++}return n};
  function rng(seed){let x=seed>>>0;return n=>{x^=x<<13;x^=x>>>17;x^=x<<5;return (x>>>0)%n}}
  function shuffle(a,R){a=a.slice();for(let i=a.length-1;i>0;i--){const j=R(i+1);[a[i],a[j]]=[a[j],a[i]]}return a}
  function sample(R,m,family){
    function vars(k){return shuffle(Array.from({length:m},(_,i)=>i),R).slice(0,k)}
    const t=family==="mixed"?["parity","and","mux"][R(3)]:family;
    if(R(12)===0)return {t:"const",v:[],neg:R(2)};
    return {t,v:t==="mux"?vars(3):vars(1+R(Math.min(m,4))),neg:R(2)}
  }
  function evalf(f,x){const b=i=>x>>i&1;let y=0;if(f.t==="parity")y=f.v.reduce((a,i)=>a^b(i),0);else if(f.t==="and")y=Number(f.v.every(i=>b(i)));else if(f.t==="mux")y=b(f.v[b(f.v[0])?2:1]);else assert(f.t==="const");return y^f.neg}
  function makeTemplate(session,id,version){
    const R=rng(20261130+session*100003+id*811+version*7919),m=5+R(3),h=3,family=["parity","and","mux","mixed"][id%4],cost=Array.from({length:m},()=>1+R(2));
    const bank=Array.from({length:8+R(9)},()=>sample(R,m,family)),plan=Array.from({length:32},()=>bank[R(bank.length)]),test=Array.from({length:64},()=>sample(R,m,family));
    return {domain:session+":"+id,version,m,h,family,cost,plan,test}
  }
  function request(template,R,identity=false){
    const m=template.m,localToCanonical=identity?Array.from({length:m},(_,i)=>i):shuffle(Array.from({length:m},(_,i)=>i),R),canonicalToLocal=Array(m);
    localToCanonical.forEach((v,i)=>canonicalToLocal[v]=i);
    const change=f=>({t:f.t,v:f.v.map(j=>canonicalToLocal[j]),neg:f.neg^(identity?0:R(2))});
    const plan=template.plan.map(change),test=template.test.map(change),cost=localToCanonical.map(j=>template.cost[j]);
    return {...template,localToCanonical,canonicalToLocal,cost,plan:identity?plan:shuffle(plan,R),test:identity?test:shuffle(test,R)}
  }
  // Fixed insertion sort: comparison count is independent of JS engine version.
  function countedSort(a,cmp){for(let i=1;i<a.length;i++){const x=a[i];let j=i;while(j>0&&cmp(a[j-1],x)>0){a[j]=a[j-1];j--}a[j]=x}return a}
  function key(req,kind){
    let work=0;const map=kind==="canonical"?req.localToCanonical:Array.from({length:req.m},(_,i)=>i),cost=Array(req.m);
    for(let i=0;i<req.m;i++){cost[map[i]]=req.cost[i];work++}
    const fs=req.plan.map(f=>{let v=f.v.map(i=>{work++;return map[i]});if(kind==="canonical"&&f.t!=="mux"){countedSort(v,(a,b)=>{work++;return a-b})}work++;return f.t+":"+v.join(",")+(kind==="raw"?":"+f.neg:"")});
    if(kind==="canonical")countedSort(fs,(a,b)=>{work++;return a<b?-1:a>b?1:0});
    const k=JSON.stringify(["policy-v1","uniform-product","unanimity-count-minus-query-cost",req.domain,req.version,req.m,req.h,cost,fs]);work+=k.length;
    return {k,work}
  }
  function canonical(req){
    const cost=Array(req.m);for(let i=0;i<req.m;i++)cost[req.localToCanonical[i]]=req.cost[i];
    const conv=f=>({t:f.t,v:f.v.map(i=>req.localToCanonical[i]),neg:f.neg});
    return {...req,cost,plan:req.plan.map(conv),test:req.test.map(conv)}
  }
  // Registry accepts an issued identity only from a trusted adapter that
  // guarantees the workload descriptors. Metadata and map checks are local.
  // This does not authenticate an arbitrary caller's claim of semantics.
  function register(w){const a=key(request(w,rng(1),true),"canonical");return {domain:w.domain,version:w.version,m:w.m,h:w.h,cost:w.cost.slice(),key:a.k,registrationWork:a.work}}
  function validateHandle(req,record,issued){
    if(!issued||req.domain!==record.domain||req.version!==record.version||req.m!==record.m||req.h!==record.h||req.cost.length!==record.m||req.localToCanonical.length!==record.m)return false;
    const seen=new Set();for(let i=0;i<record.m;i++){const j=req.localToCanonical[i];if(!Number.isInteger(j)||j<0||j>=record.m||seen.has(j)||req.cost[i]!==record.cost[j])return false;seen.add(j)}
    return true
  }
  function engine(w){
    const {m,h,cost}=w,N=2**m,all=(1n<<BigInt(N))-1n,qs=Array.from({length:m},(_,j)=>{let q=0n;for(let x=0;x<N;x++)if(x>>j&1)q|=1n<<BigInt(x);return q});
    const masks=fs=>fs.map(f=>{let a=0n;for(let x=0;x<N;x++)if(evalf(f,x))a|=1n<<BigInt(x);return a});
    const plan=masks(w.plan),test=masks(w.test),weights=new Map();for(const f of plan){const z=f<(all^f)?f:all^f;weights.set(z,(weights.get(z)||0)+1)}
    function compile(arm){
      const cache=new Map(),memo=new Map(),work={grouping:plan.length,inspections:0,arcs:0,assembly:0};
      const size=S=>pop(S);
      function C(S){if(!cache.has(S)){let c=0;for(const [f,n] of weights){work.inspections++;if(!(S&f)||(S&f)===S)c+=n}cache.set(S,c)}return cache.get(S)}
      function choices(S){return qs.map((q,j)=>({j,a:S&~q,b:S&q})).filter(z=>z.a&&z.b)}
      function solve(S,d){const k=S+":"+d;if(memo.has(k))return memo.get(k);let b={v:size(S)*C(S),j:-1};if(d&&arm!=="stop")for(const q of choices(S)){work.arcs++;const v=(arm==="exact"?solve(q.a,d-1).v+solve(q.b,d-1).v:size(q.a)*C(q.a)+size(q.b)*C(q.b))-size(S)*cost[q.j];if(v>b.v)b={v,j:q.j}}memo.set(k,b);return b}
      const policy=new Map();
      function walk(S,d){work.assembly++;const j=solve(S,d).j;policy.set(S+":"+d,j);if(j>=0){walk(S&~qs[j],d-1);walk(S&qs[j],d-1)}}
      walk(all,h);
      return {policy,units:sum(Object.values(work)),states:policy.size,work}
    }
    function score(policy,actualTest=test){
      let pn=0,tn=0,queries=0,certificates=0;
      for(let truth=0;truth<N;truth++){let S=all,d=h,c=0;for(;;){const j=policy.get(S+":"+d);assert(j!==undefined);if(j<0)break;assert(d>0&&S&qs[j]&&S&~qs[j]);S=truth>>j&1?S&qs[j]:S&~qs[j];c+=cost[j];d--;queries++}
        assert(S&(1n<<BigInt(truth)));pn+=plan.reduce((a,f)=>a+Number(!(S&f)||(S&f)===S),0)-c;
        for(const f of actualTest){const z=S&f;if(!z||z===S){assert(Number(z===S)===Number(!!(f&(1n<<BigInt(truth)))));tn++;certificates++}}tn-=actualTest.length/plan.length*c;
      }
      return {plan:pn/N,test:tn/N*plan.length/actualTest.length,queries:queries/N,certificates}
    }
    const policies={};for(const a of ["stop","greedy","exact"]){const c=compile(a);policies[a]={...c,...score(c.policy)}}
    assert(policies.exact.plan>=policies.greedy.plan&&policies.greedy.plan>=policies.stop.plan);
    return {policies,score,N,distinct:weights.size}
  }
  let transferChecks=0,keyChecks=0,reuseChecks=0,handleChecks=0;
  for(let r=0;r<24;r++){
    const w=makeTemplate(30000+r,r%8,0),R=rng(7881+r),a=request(w,R,true),b=request(w,R),ka=key(a,"canonical"),kb=key(b,"canonical");assert(ka.k===kb.k);keyChecks++;
    const c=canonical(b);
    for(let x=0;x<2**w.m;x++){
      let local=0;for(let i=0;i<w.m;i++)local|=(x>>b.localToCanonical[i]&1)<<i;
      for(let j=0;j<b.plan.length;j++){assert(evalf(b.plan[j],local)===evalf(c.plan[j],x));transferChecks++}
    }
    const A=engine(w),B=engine(c);
    for(const name of ["stop","greedy","exact"]){assert(A.policies[name].plan===B.policies[name].plan&&A.policies[name].test===B.policies[name].test);transferChecks++;
      const reuse=B.score(A.policies[name].policy);assert(reuse.plan===A.policies[name].plan&&reuse.test===A.policies[name].test&&reuse.queries===A.policies[name].queries);reuseChecks++}
    const cost=b.cost.slice();cost[0]++;assert(key({...b,cost},"canonical").k!==ka.k);assert(key({...b,version:1},"canonical").k!==ka.k);keyChecks+=2;
    const rec=register(w),badmap=b.localToCanonical.slice();badmap[0]=badmap[1];
    assert(validateHandle(b,rec,true));assert(!validateHandle(b,rec,false));assert(!validateHandle({...b,version:1},rec,true));assert(!validateHandle({...b,cost},rec,true));assert(!validateHandle({...b,localToCanonical:badmap},rec,true));assert(!validateHandle({...b,h:b.h+1},rec,true));handleChecks+=6
  }
  function stream(session,length){
    const R=rng(session*10103+912),templates=Array.from({length:10},(_,id)=>[makeTemplate(session,id,0),makeTemplate(session,id,1)]),version=Array(10).fill(0),events=[];
    for(let t=0;t<length;t++){if(t===Math.floor(length*.55))for(const j of [0,2,5])version[j]=1;
      const phase=t<length/2?0:1,hot=phase===0?[0,1,2]:[5,6,7],id=R(100)<72?hot[R(3)]:R(10),template=templates[id][version[id]],alias=R(100)<30,req=request(template,R,alias);
      events.push({t,id,version:version[id],template,req})
    }return events
  }
  function prepareSession(session,length){
    const events=stream(session,length),prepared=new Map(),keys=new Map();let scoreChecks=0;
    for(const e of events){const id=e.id+":"+e.version;if(!prepared.has(id))prepared.set(id,{...engine(e.template),registration:register(e.template)});const a=key(e.req,"canonical"),b=key(e.req,"raw");keys.set(e.t,{canonical:a,raw:b});
      assert(a.k===prepared.get(id).registration.key);assert(validateHandle(e.req,prepared.get(id).registration,true));scoreChecks++}
    return {session,events,prepared,keys,scoreChecks}
  }
  function simulate(data,price,capacity,threshold,only=null){
    const {session,events,prepared,keys,scoreChecks}=data,length=events.length;
    const names=["stop_each","greedy_each","exact_each","raw_exact_lru","canonical_exact_lru","canonical_greedy_lru","canonical_upgrade","canonical_upgrade_freq","handle_exact_lru","handle_greedy_lru","handle_upgrade"],results={};
    for(const name of only||names){
      const cache=new Map(),seen=new Map(),version=new Map(),arrival=new Map(),registry=new Set(),tot={gross:0,units:0,net:0,hits:0,misses:0,builds:0,upgrades:0,evictions:0,invalidations:0,exactUses:0,greedyUses:0,stopUses:0,registrations:0,events:[]};let slots=0;
      const cached=name.includes("lru")||name.includes("upgrade"),raw=name==="raw_exact_lru",upgrade=name.includes("upgrade"),freq=name.endsWith("_freq"),handle=name.startsWith("handle");
      function remove(k,reason){const old=cache.get(k);if(!old)return;slots-=old.states;cache.delete(k);tot.units++;tot[reason]++}
      function put(k,v,t){
        if(v.states>capacity)return false;
        if(cache.has(k)){slots-=cache.get(k).states;cache.delete(k)}
        while(slots+v.states>capacity&&cache.size){let k0=[...cache.keys()][0];if(freq){let best=Infinity;for(const [key,a] of cache){tot.units++;const z=(seen.get(key)||0)/a.states;if(z<best){best=z;k0=key}}}remove(k0,"evictions")}
        cache.set(k,{...v,last:t});slots+=v.states;tot.units+=v.states;assert(slots<=capacity);return true
      }
      for(const e of events){const {t,id,req}=e,pre=prepared.get(id+":"+e.version),P=pre.policies;let before=tot.units,arm;
        if(!cached){arm=name.split("_")[0];tot.units+=P[arm].units;tot.builds++}
        else{
          let k;
          if(handle){
            const rec=pre.registration;assert(validateHandle(req,rec,true));k=JSON.stringify([rec.domain,rec.version]);
            if(!registry.has(k)){registry.add(k);tot.registrations++;tot.units+=rec.registrationWork}
            tot.units+=k.length+6+4*req.m+1;
          }else{const k0=keys.get(t)[raw?"raw":"canonical"];k=k0.k;tot.units+=k0.work+1}
          if(version.get(req.domain)!==undefined&&version.get(req.domain)!==req.version){
            for(const [key,a] of [...cache]){tot.units++;if(a.domain===req.domain)remove(key,"invalidations")}
          }
          version.set(req.domain,req.version);
          seen.set(k,(seen.get(k)||0)+1);const past=arrival.get(k)||[];past.push(t);arrival.set(k,past);tot.units++;
          let entry=cache.get(k);if(entry){tot.hits++;assert(entry.domain===req.domain&&entry.version===req.version);cache.delete(k);cache.set(k,entry)}else{tot.misses++;arm=upgrade||name.includes("greedy_lru")?"greedy":"exact";tot.units+=P[arm].units;tot.builds++;entry={arm,states:P[arm].states,domain:req.domain,version:req.version};put(k,entry,t)}
          arm=entry.arm;
          if(upgrade&&arm==="greedy"){
            const recent=past.filter(v=>v>=t-23).length;tot.units+=past.length+3;
            const maxExtra=Math.max(0,32-Math.min(...req.cost)-P.greedy.plan),m=req.m,h=req.h;
            let maxStates=0,comb=1;for(let d=0;d<=h;d++){if(d)comb=comb*(m-d+1)/d;maxStates+=comb*2**d}
            const compileUpper=32+maxStates*(32+m)+2**(h+1)-1;
            const demand=Math.max(0,recent-1);
            if(recent>=threshold&&demand*maxExtra>price*compileUpper){
              tot.units+=P.exact.units;tot.upgrades++;arm="exact";put(k,{arm,states:P.exact.states,domain:req.domain,version:req.version},t)
            }
          }
        }
        const p=P[arm];tot.gross+=p.test;tot[arm+"Uses"]++;tot.events.push({t,id,version:e.version,arm,utility:p.test,work:tot.units-before,slots});
      }
      tot.net=tot.gross-price*tot.units;assert(tot.exactUses+tot.greedyUses+tot.stopUses===length);results[name]=tot
    }
    return {session,length,price,capacity,scoreChecks,results}
  }
  let rentBuyChecks=0,maxRatio=0;
  for(let C=1;C<=30;C++)for(let s=1;s<=12;s++)for(let n=0;n<=60;n++){
    let paid=0,bought=false;for(let i=0;i<n;i++){if(bought)continue;if(paid+s>=C){paid+=C;bought=true}else paid+=s}
    const opt=Math.min(C,n*s);assert(paid<=2*opt);if(opt)maxRatio=Math.max(maxRatio,paid/opt);rentBuyChecks++
  }
  const drift={oldFunction:"x0",newFunction:"x1",oldQuery:0,newOptimalQuery:1,oldNetOnNew:-1,newOptimalNet:3,staleCertificateExample:{x0:0,x1:1,oldOutput:0,newOutput:1}};
  let tvChecks=0,sharp=false;
  const vals=(p,a)=>a===0?p[0]-1:a===1?p[1]-1:0;
  for(let a=0;a<=8;a++)for(let b=0;b<=8-a;b++)for(let c=0;c<=8;c++)for(let d=0;d<=8-c;d++){
    const P=[a,b,8-a-b],Q=[c,d,8-c-d],i=[0,1,2].reduce((i,j)=>vals(P,j)>vals(P,i)?j:i),best=Math.max(...[0,1,2].map(j=>vals(Q,j))),r=best-vals(Q,i),bound=sum(P.map((v,j)=>Math.abs(v-Q[j])));assert(r<=bound);sharp||=r===bound&&r>0;tvChecks++
  }assert(sharp);
  const prices=[.0001,.001,.005],capacities=[64,256],length=96;
  const dev=Array.from({length:4},(_,i)=>prepareSession(31001+i,length)),pilot=Array.from({length:8},(_,i)=>prepareSession(32001+i,length));
  const thresholds={};for(const price of prices)for(const cap of capacities){const k=price+":"+cap,arms=[2,4,8].map(t=>({t,net:mean(dev.map(s=>simulate(s,price,cap,t,["canonical_upgrade"]).results.canonical_upgrade.net))}));thresholds[k]={chosen:arms.reduce((a,b)=>b.net>a.net?b:a).t,dev:arms}}
  const rows=[];for(const price of prices)for(const cap of capacities)for(const s of pilot)rows.push(simulate(s,price,cap,thresholds[price+":"+cap].chosen));
  const summary={};for(const price of prices)for(const cap of capacities){const group=rows.filter(r=>r.price===price&&r.capacity===cap),names=Object.keys(group[0].results);summary[price+":"+cap]=Object.fromEntries(names.map(a=>[a,Object.fromEntries(["gross","units","net","hits","misses","builds","upgrades","evictions","invalidations","exactUses","greedyUses","stopUses","registrations"].map(k=>[k,mean(group.map(r=>r.results[a][k]))]))]))}
  // Full event histories can be regenerated; receipt retains all session-level
  // metrics and one full session trace per price/capacity for auditing.
  const compact=rows.map(r=>({...r,results:Object.fromEntries(Object.entries(r.results).map(([k,{events,...v}])=>[k,v]))}));
  const sampleTraces=rows.filter(r=>r.session===32001).map(r=>({session:r.session,price:r.price,capacity:r.capacity,events:Object.fromEntries(Object.entries(r.results).map(([k,v])=>[k,v.events]))}));
  return {evidence:"executed finite synthetic lifecycle simulation, exact truth tables and planning values; no native model or measured latency",config:{prices,capacities,length,devSessions:4,pilotSessions:8,templatesPerSession:10,cacheCapacityUnit:"policy tree nodes"},transferChecks,keyChecks,reuseChecks,handleChecks,rentBuyChecks,maxRatio,tvChecks,drift,thresholds,summary,rows:compact,sampleTraces,limits:"online decisions use past arrivals, current declared descriptors and cheap planning value; exact metrics precomputed for evaluation and charged on simulated compilation. Key work counts mapping, sort comparisons, descriptor length and lookups; solver counts grouped scans, arcs, assembly. Trusted handle mode registers full descriptor once and charges compact reference/metadata/permutation checks each time, assuming a trusted adapter attests workload identity; no real attestation or authentication was implemented. Registry metadata is outside policy-node capacity. Contract construction, bitmask generation, hashing/storage bytes, runtime, final certificate checking and policy execution costs are not fully charged. No neural fallback invoked. Version changes declared externally; silent drift outside true contract cannot be detected."}
}
