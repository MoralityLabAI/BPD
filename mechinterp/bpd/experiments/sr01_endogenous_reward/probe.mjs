// SR-01 development-only observational probe. Node.js >=18; no dependencies.
const lib = (function sr01() {
  const fail = m => {throw new Error(m)};
  const mean = a => a.reduce((s,v)=>s+v,0)/a.length;
  const dot = (a,b) => a.reduce((s,v,j)=>s+v*b[j],0);
  const clip = x=>Math.max(0,Math.min(1,x));
  function rng(seed){let s=seed>>>0;return ()=>{s=(Math.imul(s,1664525)+1013904223)>>>0;return s/4294967296}}
  function solve(a,b){a=a.map((r,i)=>[...r,b[i]]);let d=b.length;
    for(let i=0;i<d;i++){let p=i;for(let j=i+1;j<d;j++)if(Math.abs(a[j][i])>Math.abs(a[p][i]))p=j;[a[i],a[p]]=[a[p],a[i]];if(Math.abs(a[i][i])<1e-12)fail("singular");let z=a[i][i];for(let k=i;k<=d;k++)a[i][k]/=z;for(let j=0;j<d;j++)if(j!==i){z=a[j][i];for(let k=i;k<=d;k++)a[j][k]-=z*a[i][k]}}
    return a.map(r=>r[d]);
  }
  function validate(rows){
    if(!Array.isArray(rows)||rows.length===0)fail("empty input");
    let ids=new Set(),p=rows[0].x.length,q=rows[0].public.length,f=rows[0].family;
    if(p<8||p>1024||q<1||q>32||typeof f!=="string"||!f)fail("invalid dimensions/family; use a single predeclared <=1024-coordinate panel");
    for(const r of rows){if(typeof r.root_id!=="string"||!r.root_id||ids.has(r.root_id))fail("duplicate/invalid independent root");ids.add(r.root_id);
      if(!["train","development"].includes(r.split))fail("protected/unknown split");if(r.visit!==29||r.family!==f||![0,1].includes(r.y))fail("wrong visit/family/label");
      if(!Array.isArray(r.x)||!Array.isArray(r.public)||r.x.length!==p||r.public.length!==q||![...r.x,...r.public].every(Number.isFinite))fail("invalid features");}
    for(const split of ["train","development"]){let t=rows.filter(r=>r.split===split);if(t.length<32||new Set(t.map(r=>r.y)).size<2)fail("insufficient split or class support")}
    return {p,q,f};
  }
  function fit(train,idx,lambda=8){
    const raw=r=>[...r.public,...idx.map(j=>r.x[j])];
    const X=train.map(raw),d=X[0].length;
    const mu=Array.from({length:d},(_,j)=>mean(X.map(r=>r[j])));
    const sd=mu.map((m,j)=>Math.max(1e-8,Math.sqrt(mean(X.map(r=>(r[j]-m)**2)))));
    const vec=r=>[1,...raw(r).map((v,j)=>(v-mu[j])/sd[j])];
    const A=Array.from({length:d+1},()=>Array(d+1).fill(0)),b=Array(d+1).fill(0);
    for(const r of train){const v=vec(r);for(let j=0;j<=d;j++){b[j]+=v[j]*r.y;for(let k=0;k<=d;k++)A[j][k]+=v[j]*v[k]}}
    for(let j=1;j<=d;j++)A[j][j]+=lambda;
    const w=solve(A,b);
    return {predict:r=>clip(dot(w,vec(r))),rawPredict:r=>dot(w,vec(r)),w,mu,sd,idx};
  }
  function run(rows,includeRows=true){
    const {p,f}=validate(rows),train=rows.filter(r=>r.split==="train"),dev=rows.filter(r=>r.split==="development");
    const base=fit(train,[]),res=train.map(r=>r.y-base.rawPredict(r));
    const scores=Array.from({length:p},(_,j)=>{const m=mean(train.map(r=>r.x[j]));const z=train.map(r=>r.x[j]-m);return {j,score:Math.abs(dot(z,res))/Math.max(1e-12,Math.sqrt(dot(z,z)))}});
    const selected=scores.sort((a,b)=>b.score-a.score||a.j-b.j).slice(0,4).map(z=>z.j);
    const sparse=fit(train,selected),dense=fit(train,Array.from({length:p},(_,j)=>j)),random=rng(929);
    const sets=Array.from({length:8},()=>{let a=Array.from({length:p},(_,j)=>j);for(let j=p-1;j>0;j--){let k=Math.floor(random()*(j+1));[a[j],a[k]]=[a[k],a[j]]}return a.slice(0,4)});
    const shams=sets.map(s=>fit(train,s));
    const outcomes=dev.map(r=>{let b=(base.predict(r)-r.y)**2,s=(sparse.predict(r)-r.y)**2,d=(dense.predict(r)-r.y)**2;return {root_id:r.root_id,y:r.y,baseline:b,sparse:s,dense:d,random:shams.map(m=>(m.predict(r)-r.y)**2)}});
    const metrics={baseline:mean(outcomes.map(r=>r.baseline)),sparse:mean(outcomes.map(r=>r.sparse)),dense:mean(outcomes.map(r=>r.dense)),random:sets.map((_,i)=>mean(outcomes.map(r=>r.random[i])))};
    return {family:f,visit:29,n_train:train.length,n_development:dev.length,p,selected,random_sets:sets,metrics,
      sparse_gain_over_baseline:metrics.baseline-metrics.sparse,
      sparse_gain_over_dense:metrics.dense-metrics.sparse,
      sparse_gain_over_best_random:Math.min(...metrics.random)-metrics.sparse,
      fit_fingerprint:JSON.stringify({selected,w:sparse.w,mu:sparse.mu,sd:sparse.sd}),...(includeRows?{outcomes}:{}),evidence:"development observational only; no causal or confirmation verdict"};
  }
  function fixture(signal,seed){
    const r=rng(seed),noise=()=>r()+r()+r()+r()-2;
    return Array.from({length:384},(_,i)=>{let y=+(r()>.5),t=2*y-1,x=Array.from({length:32},noise);let pub=.30*t+noise();if(signal){x[0]+=1.1*t;x[1]+=.7*t}return {root_id:"synthetic-"+seed+"-"+i,split:i<256?"train":"development",visit:29,family:"synthetic",y,public:[pub],x}});
  }
  function selftest(){
    const a=fixture(true,20261208),b=fixture(false,20261209),s=run(a),n=run(b);
    const tests={signal_detected:s.sparse_gain_over_baseline>.04&&s.selected.includes(0)&&s.selected.includes(1),
      null_no_large_gain:n.sparse_gain_over_baseline<.04,
      development_labels_do_not_change_fit:run(a.map(r=>r.split==="development"?{...r,y:1-r.y}:r),false).fit_fingerprint===s.fit_fingerprint,
      reproducible:JSON.stringify(run(a))===JSON.stringify(s),
      random_sets_match_budget:s.random_sets.every(x=>x.length===4&&new Set(x).size===4),
      scores_bounded:[s,n].every(z=>[z.metrics.baseline,z.metrics.sparse,z.metrics.dense,...z.metrics.random].every(x=>x>=0&&x<=1))};
    function rejects(rows){try{run(rows);return false}catch(e){return true}}
    tests.duplicate_root_rejected=rejects([...a,a[0]]);
    tests.protected_split_rejected=rejects(a.map((r,i)=>i===0?{...r,split:"confirmation"}:r));
    tests.wrong_visit_rejected=rejects(a.map((r,i)=>i===0?{...r,visit:41}:r));
    if(Object.values(tests).some(x=>!x))fail(JSON.stringify(tests));
    return {schema:"SR01/selftest/v1",tests,fixtures:{signal:s,null:n},scope:"synthetic instrument exercise only; zero native roots; causal preflight not run"};
  }
  return {run,selftest};
})();
import {readFileSync} from 'node:fs';
const arg=process.argv[2];
if (!arg || process.argv.length!==3) throw Error('usage: node probe.mjs --selftest | authorized-dev-rows.json');
const result=arg==='--selftest'?lib.selftest():lib.run(JSON.parse(readFileSync(arg,'utf8')));
console.log(JSON.stringify(result,null,2));
