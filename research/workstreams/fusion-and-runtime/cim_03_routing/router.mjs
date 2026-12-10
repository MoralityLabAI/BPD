// CIM-03 deterministic CPU synthetic router; Node 18+; no dependencies.
function experiment(){
  const N=8,T=16,E=32,ROOTS=64,TRAIN=128,LR=.1,LAMBDA=.5;
  const ok=(x,m)=>{if(!x)throw Error(m)};
  function rng(seed){let s=seed>>>0;return ()=>{s=(Math.imul(s,1664525)+1013904223)>>>0;return s/4294967296}}
  const int=(r,n)=>Math.floor(r()*n);
  function perm(r){let a=Array.from({length:N},(_,i)=>i);for(let i=N-1;i>0;i--){let j=int(r,i+1);[a[i],a[j]]=[a[j],a[i]]}return a}
  function episodes(r,n,local){return Array.from({length:n},()=>{let s=int(r,N);return Array.from({length:T},(_,t)=>{if(t){if(local){let z=r();s=z<.35?s:z<.65?(s+1)%N:z<.9?(s+N-1)%N:int(r,N)}else s=int(r,N)}return [s,r()]})})}
  function softmax(l){let m=Math.max(...l),a=l.map(x=>Math.exp(x-m)),z=a.reduce((s,x)=>s+x,0);return a.map(x=>x/z)}
  function gradient(l,valid,target,lambda){let p=softmax(l),z=p[valid[0]]+p[valid[1]];return p.map((v,j)=>v-(valid.includes(j)?v/z:0)+(target<0?0:lambda*v*(p[target]-(target===j?1:0))))}
  function logits(w,s,prev){return Array.from({length:N},(_,j)=>w[s*N+j]+w[(N+prev+1)*N+j])}
  function sample(p,u){let c=0;for(let j=0;j<N-1;j++){c+=p[j];if(u<c)return j}return N-1}
  function argmax(a,eligible=null){let k=-1;for(let j=0;j<N;j++)if((!eligible||eligible.includes(j))&&(k<0||a[j]>a[k]))k=j;return k}
  function fit(initial,train,valid,shift,arm){
    let w=initial.slice();
    for(const ep of train){let prev=-1;for(const [s,u] of ep){
      let l=logits(w,s,prev),p=softmax(l),j=sample(p,u),target=prev<0||arm==="baseline"?-1:arm==="local"?prev:(prev+shift)%N;
      let g=gradient(l,valid[s],target,LAMBDA);
      for(let k=0;k<N;k++){let delta=LR*g[k];w[s*N+k]-=delta;w[(N+prev+1)*N+k]-=delta}
      prev=j;
    }}ok(w.every(Number.isFinite),"nonfinite training");return w
  }
  function score(w,eps,valid,arm){
    let count=Array(N).fill(0),correct=0,perfect=0,miss1=0,miss2=0;
    for(const ep of eps){let prev=-1,cache=[],all=true;
      for(const [s] of ep){let l=logits(w,s,prev),j=argmax(l);
        if(arm==="heuristic"&&prev>=0&&l[j]-l[prev]<=.5)j=prev;
        if(arm==="oracle")j=valid[s].includes(prev)?prev:argmax(l,valid[s]);
        let good=valid[s].includes(j);correct+=+good;all&&=good;count[j]++;
        miss1+=+(prev!==j);let at=cache.indexOf(j);miss2+=+(at<0);if(at>=0)cache.splice(at,1);cache.push(j);if(cache.length>2)cache.shift();
        prev=j;
      }perfect+=+all;
    }
    ok(count.reduce((a,b)=>a+b,0)===E*T&&miss2<=miss1&&miss1>=E&&miss2>=E,"ledger");
    return {correct,perfect,miss1,miss2,count};
  }
  let gradChecks=0;const l=[-.7,.2,.1,.4,.5,-.2,.8,-.1],v=[1,4],eps=1e-5;
  for(let target of [-1,0,1,7]){const loss=x=>{let p=softmax(x);return -Math.log(p[1]+p[4])+(target<0?0:LAMBDA*(1-p[target]))};let g=gradient(l,v,target,LAMBDA);
    for(let j=0;j<N;j++){let a=l.slice(),b=l.slice();a[j]+=eps;b[j]-=eps;ok(Math.abs((loss(a)-loss(b))/(2*eps)-g[j])<1e-8,"gradient");gradChecks++}
  }
  const rows=[];
  for(let seed=7001;seed<=7064;seed++){
    let r=rng(seed),p=perm(r),valid=p.map((x,i)=>[x,p[(i+1)%N]]),shift=1+int(r,N-1),initial=Array.from({length:(2*N+1)*N},()=>.1*(r()-.5)),train=episodes(r,TRAIN,true),dev={local:episodes(r,E,true),iid:episodes(r,E,false)};
    let fits={};for(let arm of ["baseline","local","sham"])fits[arm]=fit(initial,train,valid,shift,arm);
    for(let regime of ["local","iid"])for(let arm of ["baseline","local","sham","heuristic","oracle"]){
      const out=score(fits[arm]||fits.baseline,dev[regime],valid,arm);
      if(arm==="oracle")ok(out.correct===T*E,"oracle invalid");
      rows.push({seed,regime,arm,...out})
    }
  }
  const summaries={};
  for(let regime of ["local","iid"])for(let arm of ["baseline","local","sham","heuristic","oracle"]){
    let a=rows.filter(x=>x.regime===regime&&x.arm===arm);
    let total=k=>a.reduce((z,x)=>z+x[k],0);
    summaries[regime+"/"+arm]={accuracy:total("correct")/(ROOTS*T*E),episode_success:total("perfect")/(ROOTS*E),miss1:total("miss1")/(ROOTS*T*E),miss2:total("miss2")/(ROOTS*T*E),mean_max_expert_share:a.reduce((z,x)=>z+Math.max(...x.count),0)/(ROOTS*T*E)};
  }
  const pilot=[];let qualityWorst=0,qualityFail=0,wins=0,ties=0,losses=0;
  for(let seed=7001;seed<=7064;seed++){
    const get=a=>rows.find(x=>x.seed===seed&&x.regime==="local"&&x.arm===a);
    const b=get("baseline"),c=get("local"),s=get("sham"),d=b.miss1-c.miss1,q=b.correct-c.correct;
    pilot.push({unit_id:String(seed),paired_effect:d+"/512",sham_effects:[(b.miss1-s.miss1)+"/512"]});
    qualityWorst=Math.max(qualityWorst,q/512);qualityFail+=+(q/512>.01);wins+=+(d>0);ties+=+(d===0);losses+=+(d<0);
  }
  const spec={schema_version:1,experiment_id:"CIM-03",independent_unit:"independently seeded synthetic skill-cycle world with one fit per arm",alpha:"0.05",scientific_min_effect:"0.05",target_effect:"0.15",measurement_resolution:"1/512",sham_quantile:"0.95",sham_confidence:"0.95",planned_comparisons:4,confirm_units_planned:64,pilot_from_development_only:true,heldout_sealed:false,units_independent:false,pilot};
  return {receipt:{schema:"CIM-03-v1",evidence:"synthetic development routing pilot",gradChecks,roots:ROOTS,trainEpisodesPerRoot:TRAIN,evalEpisodesPerRootRegime:E,steps:T,rows,summaries,primary:{wins,ties,losses,qualityWorst,qualityFail}},spec};
}
const r=experiment();
console.log(JSON.stringify(r));
