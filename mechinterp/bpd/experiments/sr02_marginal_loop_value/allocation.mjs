// SR-02: paired marginal loop allocation, Node >=18, dependency-free.
import {readFileSync} from 'node:fs';
const lib=(function sr02(){
  const mean=a=>a.reduce((s,x)=>s+x,0)/a.length;
  const dot=(a,b)=>a.reduce((s,x,j)=>s+x*b[j],0);
  const assert=(x,m)=>{if(!x)throw Error(m)};
  function rng(seed){let s=seed>>>0;return ()=>{s=(Math.imul(s,1664525)+1013904223)>>>0;return s/4294967296}}
  function solve(a,b){a=a.map((r,i)=>[...r,b[i]]);const d=b.length;for(let i=0;i<d;i++){let p=i;for(let j=i+1;j<d;j++)if(Math.abs(a[j][i])>Math.abs(a[p][i]))p=j;[a[i],a[p]]=[a[p],a[i]];let z=a[i][i];assert(Math.abs(z)>1e-10,"singular");for(let k=i;k<=d;k++)a[i][k]/=z;for(let j=0;j<d;j++)if(j!==i){z=a[j][i];for(let k=i;k<=d;k++)a[j][k]-=z*a[i][k]}}return a.map(r=>r[d]);}
  const N=32,B=16,K=4,P=32;
  function fixture(kind,seed){
    return Array.from({length:144},(_,i)=>{
      const r=rng((seed+Math.imul(i+1,2654435761))>>>0),u=()=>2*r()-1,noise=()=>.18*(u()+u());
      const world=.02*u();
      return {root_id:`${kind}-${i}`,split:i<64?"train":"development",family:kind,visit:29,cases:Array.from({length:N},(_,j)=>{
        const p=u(),v=u(),g=u(),x=Array.from({length:P},u);x[0]=v+noise();x[1]=g+noise();
        const p0=.5+.12*p+.10*v+world,delta=.08*p+(kind==="benefit"?.18*g:0);
        const z=r();return {id:j,public:[p],x,stop:+(z<p0),cont:+(z<p0+delta),public_oracle:.08*p,synthetic_oracle:delta};
      })};
    });
  }
  function validate(roots,synthetic){
    assert(Array.isArray(roots)&&roots.length,"empty roots");const ids=new Set(),family=roots[0].family,p=roots[0].cases[0].x.length,q=roots[0].cases[0].public.length;
    assert(p>=8&&p<=1024&&q>=1&&q<=32&&typeof family==="string"&&family,"bad dimensions");
    for(const r of roots){
      assert(typeof r.root_id==="string"&&r.root_id&&!ids.has(r.root_id),"duplicate/invalid root");ids.add(r.root_id);
      assert(["train","development"].includes(r.split)&&r.family===family&&r.visit===29,"protected split or inconsistent family/visit");
      assert(Array.isArray(r.cases)&&r.cases.length===N,"expected 32 predeclared decisions per independent world");
      const cs=new Set();for(const c of r.cases){assert(Number.isInteger(c.id)&&!cs.has(c.id),"duplicate case");cs.add(c.id);assert([0,1].includes(c.stop)&&[0,1].includes(c.cont),"invalid paired outcomes");assert(c.x.length===p&&c.public.length===q&&[...c.x,...c.public].every(Number.isFinite),"bad features");if(synthetic)assert(Number.isFinite(c.public_oracle)&&Number.isFinite(c.synthetic_oracle),"missing synthetic oracle");}
    }
    for(const s of ["train","development"])assert(roots.filter(r=>r.split===s).length>=32,"insufficient independent roots");
    return p;
  }
  function fit(rows,idx,target){
    const raw=c=>[...c.public,...idx.map(j=>c.x[j])],X=rows.map(raw),d=X[0].length,mu=Array.from({length:d},(_,j)=>mean(X.map(r=>r[j]))),sd=mu.map((m,j)=>Math.max(1e-8,Math.sqrt(mean(X.map(r=>(r[j]-m)**2))))),vec=c=>[1,...raw(c).map((v,j)=>(v-mu[j])/sd[j])];
    const A=Array.from({length:d+1},()=>Array(d+1).fill(0)),b=Array(d+1).fill(0);
    for(const c of rows){const v=vec(c),y=target(c);for(let j=0;j<=d;j++){b[j]+=v[j]*y;for(let k=0;k<=d;k++)A[j][k]+=v[j]*v[k]}}
    for(let j=1;j<=d;j++)A[j][j]+=8;
    const w=solve(A,b);return {score:c=>dot(w,vec(c)),fingerprint:{idx,w,mu,sd}};
  }
  function select(rows,p,target,base){
    const res=rows.map(c=>target(c)-base.score(c));
    return Array.from({length:p},(_,j)=>{const m=mean(rows.map(c=>c.x[j])),a=rows.map(c=>c.x[j]-m);return {j,s:Math.abs(dot(a,res))/Math.max(1e-12,Math.sqrt(dot(a,a)))}}).sort((a,b)=>b.s-a.s||a.j-b.j).slice(0,K).map(c=>c.j);
  }
  function top(cases,score){return cases.map(c=>({id:c.id,s:score(c)})).sort((a,b)=>b.s-a.s||a.id-b.id).slice(0,B).map(c=>c.id).sort((a,b)=>a-b);}
  function outcome(cases,mask){const a=new Set(mask);let stop=0,rep=0,cor=0,correct=0;for(const c of cases){stop+=c.stop;correct+=a.has(c.id)?c.cont:c.stop;if(a.has(c.id)){rep+=+(c.stop===0&&c.cont===1);cor+=+(c.stop===1&&c.cont===0)}}assert(correct===stop+rep-cor,"accounting");return {correct,rep,cor,mask};}
  function interval(a){const r=rng(8991),n=a.length,draw=Array.from({length:2000},()=>mean(Array.from({length:n},()=>a[Math.floor(r()*n)]))).sort((a,b)=>a-b);return [draw[50],draw[1949]];}
  function run(roots,synthetic=false){
    const p=validate(roots,synthetic),tr=roots.filter(r=>r.split==="train"),dev=roots.filter(r=>r.split==="development"),rows=tr.flatMap(r=>r.cases),delta=c=>c.cont-c.stop,base=fit(rows,[],delta),idx=select(rows,p,delta,base),sparse=fit(rows,idx,delta),dense=fit(rows,Array.from({length:p},(_,j)=>j),delta),valbase=fit(rows,[],c=>c.cont),val=fit(rows,select(rows,p,c=>c.cont,valbase),c=>c.cont),riskbase=fit(rows,[],c=>c.stop),risk=fit(rows,select(rows,p,c=>c.stop,riskbase),c=>c.stop);
    const random=rng(929),sets=Array.from({length:8},()=>{const a=Array.from({length:p},(_,j)=>j);for(let j=p-1;j>0;j--){const k=Math.floor(random()*(j+1));[a[j],a[k]]=[a[k],a[j]]}return a.slice(0,K)});
    const arms={public_fit:base.score,sparse:sparse.score,dense:dense.score,terminal_value:val.score,low_stop_value:c=>-risk.score(c)};
    sets.forEach((s,i)=>arms["random_"+i]=fit(rows,s,delta).score);
    if(synthetic){arms.public_oracle=c=>c.public_oracle;arms.expected_oracle=c=>c.synthetic_oracle;}
    arms.hindsight_oracle=delta;
    const outcomes=dev.map(r=>{const choices={};for(const [name,score] of Object.entries(arms))choices[name]=outcome(r.cases,top(r.cases,score));return {root_id:r.root_id,stop:r.cases.reduce((s,c)=>s+c.stop,0),paired:r.cases.map(c=>[c.id,c.stop,c.cont]),choices};});
    const metrics=Object.fromEntries(Object.keys(arms).map(k=>[k,{accuracy:mean(outcomes.map(r=>r.choices[k].correct/N)),repair:mean(outcomes.map(r=>r.choices[k].rep/N)),corruption:mean(outcomes.map(r=>r.choices[k].cor/N))}]));
    const dif=k=>outcomes.map(r=>(r.choices.sparse.correct-r.choices[k].correct)/N),contrasts=Object.fromEntries(Object.keys(arms).filter(k=>k!=="sparse").map(k=>[k,{mean:mean(dif(k)),bootstrap95:interval(dif(k))}]));
    const sham=outcomes.map(r=>Math.max(...sets.map((_,i)=>Math.abs(r.choices["random_"+i].correct-r.choices.public_fit.correct)/N)));
    const worstRandom=Math.min(...sets.map((_,i)=>contrasts["random_"+i].mean));
    return {n_train:tr.length,n_development:dev.length,cases_per_root:N,budget:B,panel:p,selected:idx,random_sets:sets,fit:sparse.fingerprint,metrics,contrasts,stop_accuracy:mean(outcomes.map(r=>r.stop/N)),sham_max:Math.max(...sham),sham_sample_max_coverage:1-.95**dev.length,screen:contrasts.public_fit.mean>=.04&&(!synthetic||contrasts.public_oracle.mean>=.04)&&worstRandom>=.04, min_gain_over_random:worstRandom,outcomes};
  }
  function selftest(){
    const a=fixture("benefit",202612081),b=fixture("value_only",202612082),s=run(a,true),n=run(b,true);
    const tests={
      planted_benefit_selected:s.selected.includes(1),
      benefit_over_public:s.contrasts.public_oracle.mean>.03,
      value_only_no_large_gain:n.contrasts.public_oracle.mean<.04,
      exact_budget:[s,n].every(z=>z.outcomes.every(r=>Object.values(r.choices).every(c=>c.mask.length===B&&new Set(c.mask).size===B))),
      oracle_ceiling:[s,n].every(z=>z.outcomes.every(r=>Object.values(r.choices).every(c=>c.correct<=r.choices.hindsight_oracle.correct))),
      accounting:[s,n].every(z=>z.outcomes.every(r=>Object.values(r.choices).every(c=>c.correct===r.stop+c.rep-c.cor))),
      train_only_fit:JSON.stringify(run(a.map(r=>r.split==="development"?{...r,cases:r.cases.map(c=>({...c,stop:1-c.stop,cont:1-c.cont}))}:r),true).fit)===JSON.stringify(s.fit),
      replay:JSON.stringify(run(a,true))===JSON.stringify(s)
    };
    function reject(x){try{run(x,true);return false}catch(e){return true}}
    tests.duplicate_root_rejected=reject([...a,a[0]]);
    tests.protected_split_rejected=reject(a.map((r,i)=>i===0?{...r,split:"confirmation"}:r));
    tests.duplicate_case_rejected=reject(a.map((r,i)=>i===0?{...r,cases:r.cases.map((c,j)=>j===1?{...c,id:0}:c)}:r));
    assert(Object.values(tests).every(Boolean),JSON.stringify(tests));
    return {schema:"SR02/selftest/v1",tests,fixtures:{benefit:s,value_only:n}};
  }
  return {run,selftest};
})();
const arg=process.argv[2];if(!arg||process.argv.length!==3)throw Error('usage: node allocation.mjs --selftest | authorized-dev-worlds.json');
console.log(JSON.stringify(arg==='--selftest'?lib.selftest():lib.run(JSON.parse(readFileSync(arg,'utf8')),false),null,2));
