/* BPD-FIBER-01: deterministic finite synthetic development gym. */
function campaign(mode) {
  "use strict";
  const D=6,N=1<<D,C=4,ROOTS=64,BASE=0x67140100;
  const range=n=>Array.from({length:n},(_,i)=>i);
  function pop(x){let n=0;while(x){x&=x-1;n++}return n}
  const chi=(a,x)=>pop(a&x)%2?-1:1;
  function rng(s){let x=s>>>0;if(!x)throw Error("zero seed");return n=>{x^=x<<13;x^=x>>>17;x^=x<<5;x>>>=0;return Math.floor(x/4294967296*n)}}
  function mix(x){x=Math.imul(x^(x>>>16),0x7feb352d);x=Math.imul(x^(x>>>15),0x846ca68b);return (x^(x>>>16))>>>0}
  function shuffle(n,r){let a=range(n);for(let i=n-1;i>0;i--){let j=r(i+1);[a[i],a[j]]=[a[j],a[i]]}return a}
  const sum=a=>a.reduce((x,y)=>x+y,0), sgn=x=>x<0?-1:1;
  function assert(x,m){if(!x)throw Error(m)}
  function coeff(xs,f){return range(N).map(a=>sum(xs.map(x=>f(x)*chi(a,x))))}
  function rank(co,k,maxdeg=D){return range(N).filter(a=>pop(a)<=maxdeg).sort((a,b)=>Math.abs(co[b])-Math.abs(co[a])||a-b).slice(0,k)}
  function predict(co,idx,x){return sum(idx.map(a=>co[a]*chi(a,x)))}
  const families=["switched_parity","three_parity_majority","low_order_majority","random_table"];
  function world(i){
    const seed=mix(BASE+i), r=rng(seed), family=families[r(families.length)];
    let table,parameters;
    const high=range(N).filter(x=>pop(x)>=2);
    const masks=(k,bank)=>shuffle(bank.length,r).slice(0,k).map(j=>bank[j]);
    if(family==="switched_parity"){
      const [a,b]=masks(2,high);
      parameters={a,b};
      table=range(C).map(c=>range(N).map(x=>(c%2?-1:1)*chi(c<2?a:b,x)));
    }else if(family==="three_parity_majority"||family==="low_order_majority"){
      const bank=family==="low_order_majority"?range(N).filter(x=>pop(x)===1):high;
      parameters=range(C).map(()=>({m:masks(3,bank),s:range(3).map(()=>r(2)?1:-1)}));
      table=parameters.map(p=>range(N).map(x=>sgn(sum(p.m.map((a,j)=>p.s[j]*chi(a,x))))));
    }else{
      parameters=null;table=range(C).map(()=>range(N).map(()=>r(2)?1:-1));
    }
    const split=range(C).map(()=>shuffle(N,r));
    return {i,seed,family,parameters,table,split};
  }
  const baseNames=["fiber1","low2","pooled3","knn5","direct_edges"];
  const names=["fiber3",...baseNames,"baseline_cv","random_a0","random_b0","random_a1","random_b1","random_a2","random_b2","random_a3","random_b3","oracle"];
  function fit(table,train){
    const co=train.map((xs,c)=>coeff(xs,x=>table[c][x]));
    const pool=range(N).map(a=>sum(co.map(v=>v[a])));
    const idx3=co.map(v=>rank(v,3)),idx1=co.map(v=>rank(v,1));
    const idxlow=co.map(v=>rank(v,N,2)),idxpool=rank(pool,3);
    const sets=train.map(xs=>new Set(xs));
    const edge=train.map((xs,c)=>range(D).map(j=>xs.filter(x=>!(x&(1<<j))&&sets[c].has(x^(1<<j))).map(x=>[x,table[c][x]*table[c][x^(1<<j)]])));
    function nearest(c,x){return train[c].slice().sort((a,b)=>pop(a^x)-pop(b^x)||a-b).slice(0,5)}
    function knn(c,x){return sum(nearest(c,x).map(z=>table[c][z]))}
    return function score(name,c,x,j){
      const y=x^(1<<j);
      if(name==="fiber3")return predict(co[c],idx3[c],y);
      if(name==="fiber1")return predict(co[c],idx1[c],y);
      if(name==="low2")return predict(co[c],idxlow[c],y);
      if(name==="pooled3")return predict(pool,idxpool,y);
      if(name==="knn5")return knn(c,y);
      if(name==="direct_edges"){
        const es=edge[c][j].slice().sort((a,b)=>pop((a[0]^x)&~(1<<j))-pop((b[0]^x)&~(1<<j))||a[0]-b[0]).slice(0,5);
        return es.length?knn(c,x)*sum(es.map(p=>p[1]))/es.length:knn(c,y);
      }
      throw Error("unknown policy");
    }
  }
  function cases(block){
    const out=[];
    block.forEach((xs,c)=>{const set=new Set(xs);for(const x of xs.slice().sort((a,b)=>a-b)){
      const js=range(D).filter(j=>set.has(x^(1<<j)));if(js.length<2)continue;
      for(const target of [-1,1])out.push({c,x,js,target});
    }});return out;
  }
  function choose(z,score){let best=z.js[0],v=-Infinity;for(const j of z.js){const a=z.target*score(z.c,z.x,j);if(a>v){best=j;v=a}}return best}
  function after(t,z,j){return t[z.c][z.x^(1<<j)]}
  function selectBaseline(w){
    const totals=Object.fromEntries(baseNames.map(n=>[n,0]));
    let n=0;
    for(const side of [0,1]){
      const train=w.split.map(xs=>xs.slice(side*16,side*16+16)),cal=w.split.map(xs=>xs.slice((1-side)*16,(1-side)*16+16)),f=fit(w.table,train);
      for(const z of cases(cal)){n++;for(const name of baseNames){const j=choose(z,(c,x,k)=>f(name,c,x,k));totals[name]+=+(after(w.table,z,j)===z.target)}}
    }
    const winner=baseNames.slice().sort((a,b)=>totals[b]-totals[a]||baseNames.indexOf(a)-baseNames.indexOf(b))[0];
    return {winner,n,totals};
  }
  function evaluate(w){
    const train=w.split.map(x=>x.slice(0,32)),dev=w.split.map(x=>x.slice(32));
    const cv=selectBaseline(w),f=fit(w.table,train),rows=cases(dev);
    const random=range(8).map(j=>rng(mix(w.seed^Math.imul(j+1,0x9e3779b9))));
    const stats=Object.fromEntries(names.map(n=>[n,{correct:0,recovered:0,corrupted:0,choices:""}]));
    let clean=0;
    for(const z of rows){
      const pre=w.table[z.c][z.x]===z.target;clean+=+pre;
      for(const name of names){
        let j;
        if(name==="oracle")j=choose(z,(c,x,k)=>w.table[c][x^(1<<k)]);
        else if(name.startsWith("random_"))j=z.js[random[2*Number(name.slice(-1))+(name.includes("_b")?1:0)](z.js.length)];
        else j=choose(z,(c,x,k)=>f(name==="baseline_cv"?cv.winner:name,c,x,k));
        assert(z.js.includes(j),"invalid action");
        assert(!train[z.c].includes(z.x)&&!train[z.c].includes(z.x^(1<<j)),"development leakage");
        assert(pop(z.x^(z.x^(1<<j)))===1,"dose");
        const ok=after(w.table,z,j)===z.target, a=stats[name];
        a.correct+=+ok;a.recovered+=+(!pre&&ok);a.corrupted+=+(pre&&!ok);a.choices+=String(j);
      }
    }
    for(const a of Object.values(stats))assert(a.correct===clean+a.recovered-a.corrupted,"accounting");
    assert(clean*2===rows.length,"balanced targets");
    assert(rows.length>0,"empty root");
    for(const name of names)assert(stats.oracle.correct>=stats[name].correct,"oracle ceiling");
    return {id:"fiber01-dev-"+w.i,seed:w.seed,family:w.family,parameters:w.parameters,table:w.table.map(a=>a.map(y=>y===1?"1":"0").join("")),split:w.split,cv,n:rows.length,clean,excluded_states:C*32-rows.length/2,stats};
  }
  function selftest(){
    let exactChecks=0;
    // An exact switched fiber fixture: pooled coefficients and coordinate covariance vanish.
    const a=7,b=56, t=range(C).map(c=>range(N).map(x=>(c%2?-1:1)*chi(c<2?a:b,x)));
    const co=t.map(row=>coeff(range(N),x=>row[x]));
    for(let k=0;k<N;k++){
      assert(sum(co.map(v=>v[k]))===0,"pool cancellation");exactChecks++;
      for(let c=0;c<C;c++){assert(co[c][k]===((k===(c<2?a:b))?(c%2?-N:N):0),"restricted coefficient");exactChecks++}
    }
    // General exact Fourier/edge identity for every generated truth table and candidate bit.
    for(let i=0;i<8;i++){
      const w=world(i);
      for(const row of w.table){
        const v=coeff(range(N),x=>row[x]);
        assert(sum(v.map(z=>z*z))===N*N,"Parseval");exactChecks++;
        for(let j=0;j<D;j++){
          const lhs=N*sum(range(N).map(x=>row[x]*row[x^(1<<j)]));
          const rhs=sum(v.map((z,k)=>z*z*chi(k,1<<j)));
          assert(lhs===rhs,"Walsh edge energy");exactChecks++;
        }
      }
    }
    // Synthetic replay root outside development cohort (no scored outcomes retained).
    const w=world(4096);const one=evaluate(w),two=evaluate(w);
    assert(JSON.stringify(one)===JSON.stringify(two),"replay");
    assert(w.split.every(xs=>new Set(xs).size===N),"partition");
    const pure=fit(t,range(C).map(()=>range(N)));
    for(let c=0;c<C;c++)for(let x=0;x<N;x++)for(let j=0;j<D;j++)assert(sgn(pure("fiber3",c,x,j))===t[c][x^(1<<j)],"full observation reconstruction");
    return {exact_integer_checks:exactChecks,full_observation_checks:C*N*D,replay:true,split_and_dose:true};
  }
  if(mode==="test")return selftest();
  if(mode!=="run")throw Error("use test or run");
  const tests=selftest(),roots=range(ROOTS).map(i=>evaluate(world(i)));
  assert(new Set(roots.map(r=>r.seed)).size===ROOTS,"seed collision");
  const metric=(rs,name,key)=>sum(rs.map(r=>r.stats[name][key]/r.n))/rs.length;
  function summarize(rs){
    return {roots:rs.length,cases:sum(rs.map(r=>r.n)),excluded_states:sum(rs.map(r=>r.excluded_states)),metrics:Object.fromEntries(names.map(n=>[n,{accuracy:metric(rs,n,"correct"),recovery:2*metric(rs,n,"recovered"),corruption:2*metric(rs,n,"corrupted")}]))};
  }
  const summary=summarize(roots);
  const groups=Object.fromEntries(families.map(f=>[f,summarize(roots.filter(r=>r.family===f))]));
  const pilot={schema_version:1,experiment_id:"BPD-FIBER-01",independent_unit:"independently seeded constructed Boolean world (four contexts); synthetic development only",alpha:"0.05",scientific_min_effect:"0.08",target_effect:"0.15",measurement_resolution:"0.01",sham_quantile:"0.95",sham_confidence:"0.95",planned_comparisons:1,confirm_units_planned:64,pilot_from_development_only:true,heldout_sealed:false,units_independent:true,pilot:roots.map(r=>({unit_id:r.id,paired_effect:(r.stats.fiber3.correct-r.stats.baseline_cv.correct)+"/"+r.n,sham_effects:range(4).map(j=>(r.stats["random_a"+j].correct-r.stats["random_b"+j].correct)+"/"+r.n)}))};
  return {schema:"BPD-FIBER-01/v1",tests,summary,groups,pilot,roots};
}
if (typeof module !== 'undefined') module.exports=campaign;
if (typeof require !== 'undefined' && require.main===module) {
  const mode=process.argv[2]==='--test'?'test':process.argv[2]==='--run'?'run':null;
  if(!mode) throw Error('Use --test or --run');
  process.stdout.write(JSON.stringify(campaign(mode),null,mode==='test'?2:0)+'\n');
}
