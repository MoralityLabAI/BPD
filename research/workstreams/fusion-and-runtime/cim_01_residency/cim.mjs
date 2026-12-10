// CIM-01 deterministic CPU-only trace accountant. Node.js 18+; no packages.
import {readFileSync} from 'node:fs';
import {createHash} from 'node:crypto';
import {fileURLToPath} from 'node:url';
import {resolve} from 'node:path';
function model() {
  const assert=(ok,msg)=>{if(!ok)throw new Error(msg)};
  // MB is decimal, exactly 1,000,000 bytes. All accounting is integer MB.
  const profiles=[
    {id:"mini450",dense:65,expert:10,n:16,top:2,depths:[1,4,16,32],caps:[0,64,85,128,225,512,2048]},
    {id:"moe500",dense:2500,expert:4950,n:50,top:2,depths:[1,2,4,8],caps:[0,8000,16000,32000,64000,96000,250000]}
  ];
  const seeds=[101,202,303], calibration=[11,22], regimes=["sticky","uniform","phase"], tokens=32;
  function rng(seed){let x=seed>>>0;return n=>{x=(Math.imul(x,1664525)+1013904223)>>>0;return Math.floor((x/4294967296)*n)}}
  function makeTrace(p,regime,seed,depth,layout,count=tokens){
    const rand=rng(seed),out=[];
    function pair(pool){const a=rand(pool.length),b=rand(pool.length-1);return [pool[a],pool[b>=a?b+1:b]]}
    const all=Array.from({length:p.n},(_,i)=>i);
    for(let t=0;t<count;t++){
      const sticky=regime==="sticky"?pair(all):null;
      const pool=regime==="phase"?Array.from({length:4},(_,j)=>(Math.floor(t/8)*4+j+seed)%p.n):all;
      for(let l=0;l<depth;l++){
        const suffix=layout==="untied"?"@"+l:"";
        const ids=sticky||pair(pool);
        out.push(["D"+suffix,p.dense],...ids.map(i=>["E"+i+suffix,p.expert]));
      }
    }
    return out;
  }
  function staticPins(traces,cap){
    const freq=new Map(),sizes=new Map();
    for(const tr of traces)for(const [id,mb] of tr){freq.set(id,(freq.get(id)||0)+1);sizes.set(id,mb)}
    const ordered=[...freq].sort((a,b)=>b[1]-a[1]||(a[0]<b[0]?-1:a[0]>b[0]?1:0));
    const set=new Set();let left=cap;
    for(const [id] of ordered){const mb=sizes.get(id);if(mb<=left){set.add(id);left-=mb}}
    return set;
  }
  // Each request is one weight block. Misses pay one external read; every
  // request incurs local use/compute. No speculative prefetch, writeback,
  // partial caching, KV cache, metadata, or activations are modeled.
  function simulate(trace,cap,policy="lru",pins=new Set()){
    assert(Number.isSafeInteger(cap)&&cap>=0,"bad capacity");
    assert(policy==="lru"||policy==="static","bad policy");
    const cache=new Map(),seen=new Map();
    let resident=0,peak=0,evictions=0,demand=0,external=0,misses=0;
    for(const [id,mb] of trace){
      assert(Number.isSafeInteger(mb)&&mb>0,"bad block size");
      assert(!seen.has(id)||seen.get(id)===mb,"inconsistent physical block size");
      seen.set(id,mb);demand+=mb;
      if(cache.has(id)){
        if(policy==="lru"){cache.delete(id);cache.set(id,mb)}
        continue;
      }
      external+=mb;misses++;
      if(mb>cap||(policy==="static"&&!pins.has(id)))continue;
      if(policy==="lru"){
        while(resident+mb>cap){
          const old=cache.keys().next().value;
          resident-=cache.get(old);cache.delete(old);evictions++;
        }
      }
      assert(resident+mb<=cap,"capacity exceeded");
      cache.set(id,mb);resident+=mb;peak=Math.max(peak,resident);
    }
    const unique=[...seen.values()].reduce((a,b)=>a+b,0);
    assert(external>=unique&&external<=demand,"traffic conservation");
    assert(peak<=cap,"peak exceeds capacity");
    return {requests:trace.length,misses,demand,external,unique,peak,evictions};
  }
  // Independent, deliberately simple reference for exhaustive small traces.
  function reference(trace,cap){
    let q=[],external=0;
    for(const [id,mb] of trace){
      const i=q.findIndex(v=>v[0]===id);
      if(i>=0){q.splice(i,1);q.push([id,mb]);continue}
      external+=mb;if(mb>cap)continue;
      while(q.reduce((a,v)=>a+v[1],0)+mb>cap)q.shift();
      q.push([id,mb]);
    }
    return external;
  }
  function tests(){
    const atoms=[["a",1],["b",2],["c",3]];
    let n=0;
    function enumerate(tr,left){
      for(let cap=0;cap<=6;cap++){
        assert(simulate(tr,cap).external===reference(tr,cap),"reference mismatch");n++;
      }
      if(left>0)for(const v of atoms)enumerate([...tr,v],left-1);
    }
    enumerate([],5);
    const tr=[["a",3],["b",2],["a",3],["c",2],["a",3]];
    assert(simulate(tr,0).external===13,"stream");
    assert(simulate(tr,7).external===7,"full cache");
    assert(simulate(tr,3,"static",new Set(["a"])).external===7,"static pins");
    assert(simulate([["a",1],["b",3],["a",1]],1).external===4,"oversize bypass");
    assert(staticPins([[["a",3],["a",3],["b",2]]],3).has("a"),"static frequency");
    const p=profiles[0];
    assert(JSON.stringify(makeTrace(p,"uniform",1,4,"tied"))===JSON.stringify(makeTrace(p,"uniform",1,4,"tied")),"trace replay");
    const x=makeTrace(p,"sticky",101,4,"tied"),y=makeTrace(p,"sticky",101,4,"untied");
    assert(x.length===y.length&&x.every((v,i)=>v[1]===y[i][1]),"matched schedule");
    return {exhaustive_reference_cases:n,hand_checks:7};
  }
  function run(){
    const checks=tests(),rows=[],traceCases=new Set();
    for(const p of profiles)for(const regime of regimes)for(const depth of p.depths)for(const layout of ["tied","untied"]){
      const train=calibration.map(s=>makeTrace(p,regime,s,depth,layout));
      for(const seed of seeds){
        const trace=makeTrace(p,regime,seed,depth,layout);
        traceCases.add([p.id,regime,depth,seed].join("/"));
        for(const cap of p.caps){
          const pins=staticPins(train,cap);
          for(const policy of ["lru","static"]){
            const v=simulate(trace,cap,policy,pins);
            assert(v.demand===tokens*depth*(p.dense+p.top*p.expert),"matched arithmetic");
            if(cap===0)assert(v.external===v.demand,"stream control");
            if(policy==="lru"&&cap>=(p.dense+p.n*p.expert)*(layout==="tied"?1:depth))assert(v.external===v.unique,"full cache");
            rows.push([p.id,regime,seed,depth,cap,layout,policy,v.requests,v.misses,v.demand,v.external,v.unique,v.peak,v.evictions]);
          }
        }
      }
    }
    const paired=new Map();
    for(const r of rows){
      const key=r.slice(0,5).join("/")+"/"+r[6],other=paired.get(key);
      if(other){assert(r[9]===other[9]&&r[7]===other[7],"dose mismatch");if(r[3]===1)assert(r[10]===other[10],"depth-one parity");}
      else paired.set(key,r);
    }
    assert(rows.length===2016&&paired.size===1008&&traceCases.size===72,"grid coverage");
    const selected=[
      ["mini450",32,85],["mini450",32,225],["mini450",32,2048],
      ["moe500",1,32000],["moe500",8,32000],["moe500",8,250000]
    ];
    const summaries=[];
    const mean=(rs,col)=>rs.reduce((s,r)=>s+r[col],0)/(rs.length*tokens);
    for(const [profile,depth,cap] of selected)for(const regime of regimes){
      const a=rows.filter(r=>r[0]===profile&&r[1]===regime&&r[3]===depth&&r[4]===cap);
      const group=(layout,policy)=>a.filter(r=>r[5]===layout&&r[6]===policy);
      const base=mean(a,9),t=mean(group("tied","lru"),10),u=mean(group("untied","lru"),10),s=mean(group("tied","static"),10);
      const round=x=>Math.round(x*1e6)/1e6;
      summaries.push({profile,depth,cap,regime,stream_MB_token:round(base),tied_lru_MB_token:round(t),untied_lru_MB_token:round(u),tied_static_MB_token:round(s),tied_lru_reduction_pct:round(100*(1-t/base))});
    }
    return {schema:"CIM-01-v1",evidence:"synthetic finite trace accounting; no model or silicon measurements",units:"decimal MB",tokens,profiles,seeds,calibration,regimes,checks,trace_cases:traceCases.size,paired_arms:paired.size,arms:rows.length,columns:["profile","regime","seed","depth","capacity_MB","layout","policy","requests","misses","demand_MB","external_MB","compulsory_MB","peak_MB","evictions"],rows,summaries};
  }
  return {run,simulate,makeTrace,staticPins,tests};
}
export {model};
if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const receipt = model().run();
  receipt.source_sha256 = createHash('sha256').update(readFileSync(fileURLToPath(import.meta.url))).digest('hex');
  console.log(JSON.stringify(receipt));
}
