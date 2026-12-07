// CIM-04: deterministic CPU-only development gym, Node >=18.
function cim04(){
  const N=6,T=12,ROOTS=64,TRAIN=96,CAL=16,DEV=24,CAPS=[4,6],MARGINS=[0,.25,.5,1,2],LR=.12,LAMBDA=.75;
  const assert=(b,m)=>{if(!b)throw Error(m)};
  function stream(key){
    let h=2166136261;for(const c of key)h=Math.imul(h^c.charCodeAt(0),16777619)>>>0;
    let s=h||1;return ()=>{s^=s<<13;s^=s>>>17;s^=s<<5;return (s>>>0)/4294967296}
  }
  const draw=(r,n)=>Math.floor(r()*n);
  function shuffle(a,r){a=a.slice();for(let i=a.length-1;i>0;i--){const j=draw(r,i+1);[a[i],a[j]]=[a[j],a[i]]}return a}
  function eps(key,count,local){
    const r=stream(key);
    return Array.from({length:count},()=>{
      let s=draw(r,N);return Array.from({length:T},(_,i)=>{
        if(i){if(local){const z=r();s=z<.4?s:z<.65?(s+1)%N:z<.9?(s+N-1)%N:draw(r,N)}else s=draw(r,N)}
        const o=r()<.15?(s+1+draw(r,N-1))%N:s;
        return [s,o,r()]
      })
    })
  }
  function softmax(l){const m=Math.max(...l),p=l.map(x=>Math.exp(x-m)),z=p.reduce((a,b)=>a+b,0);return p.map(x=>x/z)}
  function gradient(p,v,c,lambda){
    const z=v.reduce((s,j)=>s+p[j],0),mean=p.reduce((s,x,j)=>s+x*c[j],0);
    return p.map((x,j)=>x-(v.includes(j)?x/z:0)+lambda*x*(c[j]-mean));
  }
  function features(obs,cap,cache){return [obs,N+CAPS.indexOf(cap),...cache.map(x=>N+CAPS.length+x)]}
  function logits(w,f){return Array.from({length:N},(_,j)=>f.reduce((a,i)=>a+w[i*N+j],0))}
  function cost(cache,j,sizes){return cache.includes(j)?0:sizes[j]}
  function next(cache,j,sizes,cap){
    const out=cache.filter(x=>x!==j);out.push(j);
    while(out.reduce((s,x)=>s+sizes[x],0)>cap)out.shift();
    assert(out.includes(j)&&new Set(out).size===out.length,"invalid cache");
    return out;
  }
  function sample(p,u){let z=0;for(let j=0;j<N-1;j++){z+=p[j];if(u<z)return j}return N-1}
  function init(key){const r=stream(key);return Array.from({length:(2*N+CAPS.length)*N},()=>.1*(r()-.5))}
  function fit(w0,train,sizes,valid,arm,shift){
    const w=w0.slice();let norm=0,n=0;
    for(const [ei,ep] of train.entries()){
      const cap=CAPS[ei%2];let cache=[];
      for(const [s,o,u] of ep){
        const f=features(o,cap,cache),p=softmax(logits(w,f)),j=sample(p,u);
        let c=Array.from({length:N},(_,k)=>cost(cache,k,sizes)/3);
        if(arm==="wrong")c=c.map((_,k)=>c[(k+shift)%N]);
        const lambda=arm==="base"?0:LAMBDA;
        const mean=p.reduce((a,v,k)=>a+v*c[k],0);
        norm+=Math.sqrt(p.reduce((a,v,k)=>a+(lambda*v*(c[k]-mean))**2,0));n++;
        const g=gradient(p,valid[s],c,lambda);
        for(const i of f)for(let k=0;k<N;k++)w[i*N+k]-=LR*g[k];
        cache=next(cache,j,sizes,cap);
      }
    }
    assert(w.every(Number.isFinite),"nonfinite weights");
    return {w,meanPenaltyGradient:norm/n};
  }
  function choose(l,cache,sizes,margin){
    const mx=Math.max(...l);let j=-1;
    for(let k=0;k<N;k++)if(l[k]>=mx-margin&&(j<0||cost(cache,k,sizes)<cost(cache,j,sizes)))j=k;
    assert(j>=0,"no allowed expert");return j
  }
  function scoreEpisode(w,ep,sizes,valid,cap,margin=0,oracle=false){
    let cache=[],bytes=0,correct=0,requests=Array(N).fill(0);
    for(const [s,o] of ep){
      let j;
      if(oracle){j=valid[s].slice().sort((a,b)=>cost(cache,a,sizes)-cost(cache,b,sizes)||a-b)[0]}
      else j=choose(logits(w,features(o,cap,cache)),cache,sizes,margin);
      bytes+=cost(cache,j,sizes);correct+=+valid[s].includes(j);requests[j]++;
      cache=next(cache,j,sizes,cap);
    }
    assert(bytes>=0&&bytes<=3*ep.length&&requests.reduce((a,b)=>a+b,0)===ep.length,"episode accounting");
    return [bytes,correct,...requests];
  }
  function calibrate(w,episodes,sizes,valid,cap){
    const grid=MARGINS.map(m=>{
      const rs=episodes.map(ep=>scoreEpisode(w,ep,sizes,valid,cap,m));
      return [m,rs.reduce((a,r)=>a+r[0],0),rs.reduce((a,r)=>a+r[1],0)]
    });
    const base=grid[0][2];
    const chosen=grid.filter(r=>base-r[2]<=.01*episodes.length*T).sort((a,b)=>a[1]-b[1]||a[0]-b[0])[0][0];
    return {chosen,grid};
  }
  function exact(ep,sizes,valid,cap){
    const memo=new Map();
    function dp(t,cache){
      if(t===ep.length)return 0;
      const key=t+":"+cache.join(",");if(memo.has(key))return memo.get(key);
      let best=Infinity;
      for(const j of valid[ep[t][0]])best=Math.min(best,cost(cache,j,sizes)+dp(t+1,next(cache,j,sizes,cap)));
      memo.set(key,best);return best;
    }
    const best=dp(0,[]);assert(Number.isInteger(best),"bad DP");return best;
  }
  // Independent reference enumerates valid routes, then simulates LRU with timestamps.
  function brute(ep,sizes,valid,cap){
    let best=Infinity;
    function enumerate(seq,t){
      if(t<ep.length){for(const j of valid[ep[t][0]])enumerate([...seq,j],t+1);return}
      const resident=new Map();let bytes=0;
      for(const [i,j] of seq.entries()){
        if(!resident.has(j))bytes+=sizes[j];resident.set(j,i);
        while([...resident.keys()].reduce((a,k)=>a+sizes[k],0)>cap){
          const old=[...resident].sort((a,b)=>a[1]-b[1])[0][0];resident.delete(old)
        }
      }best=Math.min(best,bytes)
    }
    enumerate([],0);return best;
  }
  function tests(){
    let grad=0,dp=0;
    const l=[-.4,.2,.1,.5,-.2,.7],v=[1,4],c=[0,1,1/3,2/3,0,1];
    for(const lambda of [0,.75]){
      const f=x=>{const p=softmax(x);return -Math.log(p[1]+p[4])+lambda*p.reduce((a,z,j)=>a+z*c[j],0)};
      const g=gradient(softmax(l),v,c,lambda);
      for(let j=0;j<N;j++){const a=l.slice(),b=l.slice();a[j]+=1e-5;b[j]-=1e-5;assert(Math.abs(g[j]-(f(a)-f(b))/2e-5)<1e-8,"gradient");grad++}
    }
    const sizes=[1,1,2,2,3,3],valid=[[0],[0,1],[1,2,3],[3,4],[4,5],[5,0,2]];
    function walk(seq,left){if(!left){const ep=seq.map(s=>[s,s,0]);for(const cap of CAPS){assert(exact(ep,sizes,valid,cap)===brute(ep,sizes,valid,cap),"DP mismatch");dp++}return}for(let j=0;j<N;j++)walk([...seq,j],left-1)}
    walk([],3);
    return {gradient_checks:grad,dp_bruteforce_checks:dp}
  }
  const checks=tests(),worlds=[],rows=[],raw={local:[],iid:[]};
  const arms=["base","heuristic","resident","wrong","replicate","greedy_oracle","exact_oracle"];
  for(let i=0;i<ROOTS;i++){
    const id="cim04-"+String(i).padStart(3,"0"),r=stream(id+"/geometry"),sizes=shuffle([1,1,2,2,3,3],r),p=shuffle([0,1,2,3,4,5],r),vcounts=shuffle([1,1,2,2,3,3],r);
    const valid=p.map((_,j)=>Array.from({length:vcounts[j]},(_,k)=>p[(j+k)%N])),shift=1+draw(r,N-1);
    const train=eps(id+"/train",TRAIN,true),cal=eps(id+"/calibration",CAL,true),dev={local:eps(id+"/development/local",DEV,true),iid:eps(id+"/development/iid",DEV,false)};
    const w=init(id+"/init/base"),base=fit(w,train,sizes,valid,"base",shift),resident=fit(w,train,sizes,valid,"resident",shift),wrong=fit(w,train,sizes,valid,"wrong",shift),replicate=fit(init(id+"/init/replicate"),train,sizes,valid,"base",shift);
    const calibration={};
    for(const cap of CAPS){
      const a=calibrate(base.w,cal,sizes,valid,cap),b=calibrate(replicate.w,cal,sizes,valid,cap);
      calibration[cap]={base:a,replicate:b};
      for(const regime of ["local","iid"]){
        const rs=Object.fromEntries(arms.map(k=>[k,[]]));
        for(const ep of dev[regime]){
          rs.base.push(scoreEpisode(base.w,ep,sizes,valid,cap));
          rs.heuristic.push(scoreEpisode(base.w,ep,sizes,valid,cap,a.chosen));
          rs.resident.push(scoreEpisode(resident.w,ep,sizes,valid,cap));
          rs.wrong.push(scoreEpisode(wrong.w,ep,sizes,valid,cap));
          rs.replicate.push(scoreEpisode(replicate.w,ep,sizes,valid,cap,b.chosen));
          rs.greedy_oracle.push(scoreEpisode(null,ep,sizes,valid,cap,0,true));
          const opt=exact(ep,sizes,valid,cap);rs.exact_oracle.push([opt,T]);
          for(const arm of arms.slice(0,-1)){const z=rs[arm].at(-1);if(z[1]===T)assert(z[0]>=opt,"violated perfect-route DP bound")}
        }
        for(const arm of arms){
          const xs=rs[arm],sum=k=>xs.reduce((a,x)=>a+x[k],0);
          rows.push({id,regime,cap,arm,cost:sum(0),correct:sum(1),perfect:xs.filter(x=>x[1]===T).length});
          raw[regime].push([id,cap,arm,xs.map(x=>x.slice(0,2))]);
        }
      }
    }
    worlds.push({id,sizes,valid,shift,calibration,penalty_grad_norm:{resident:resident.meanPenaltyGradient,wrong:wrong.meanPenaltyGradient}});
  }
  const summaries=[];
  for(const regime of ["local","iid"])for(const cap of CAPS)for(const arm of arms){
    const xs=rows.filter(x=>x.regime===regime&&x.cap===cap&&x.arm===arm),sum=k=>xs.reduce((a,x)=>a+x[k],0);
    assert(xs.length===ROOTS,"missing roots");
    summaries.push({regime,cap,arm,MiB_per_request:sum("cost")/(ROOTS*DEV*T),accuracy:sum("correct")/(ROOTS*DEV*T),episode_success:sum("perfect")/(ROOTS*DEV)});
  }
  const pilot=[],contrasts={};let meanQuality=0,qualityFailed=0,win=0,tie=0,loss=0;
  for(const w of worlds){
    const g=a=>rows.find(x=>x.id===w.id&&x.regime==="local"&&x.cap===4&&x.arm===a),h=g("heuristic"),a=g("resident"),rep=g("replicate");
    const d=h.cost-a.cost,q=h.correct-a.correct;
    pilot.push({unit_id:w.id,paired_effect:d+"/864",sham_effects:[(h.cost-rep.cost)+"/864"]});
    meanQuality+=q/(DEV*T*ROOTS);qualityFailed+=+(q/(DEV*T)>.01);win+=+(d>0);tie+=+(d===0);loss+=+(d<0);
    for(const arm of ["heuristic","base","wrong","replicate"]){const x=g(arm);contrasts[arm]=(contrasts[arm]||0)+(x.cost-a.cost)/(864*ROOTS);}
  }
  const spec={schema_version:1,experiment_id:"CIM-04",independent_unit:"domain-separated synthetic skill world",alpha:"0.05",scientific_min_effect:"0.05",target_effect:"0.12",measurement_resolution:"1/864",sham_quantile:"0.95",sham_confidence:"0.95",planned_comparisons:4,confirm_units_planned:64,pilot_from_development_only:true,heldout_sealed:false,units_independent:false,pilot};
  assert(rows.length===ROOTS*2*CAPS.length*arms.length,"grid incomplete");
  const receipt={schema:"CIM-04-v1",evidence:"synthetic development only",checks,roots:ROOTS,training_updates:ROOTS*4*TRAIN*T,scored_policy_decisions:ROOTS*2*2*6*DEV*T,offline_episodes:ROOTS*2*2*DEV,rows,worlds,summaries,primary:{meanQualityLoss:meanQuality,qualityFailed,win,tie,loss,contrasts},spec};
  return {receipt,raw};
}
import {writeFileSync,mkdirSync} from 'node:fs';
import {join} from 'node:path';
const out=process.argv[2]||'.';mkdirSync(out,{recursive:true});
const r=cim04();for(const [n,x] of [['receipt.json',r.receipt],['episodes_local.json',r.raw.local],['episodes_iid.json',r.raw.iid],['preflight_input.json',r.receipt.spec]])writeFileSync(join(out,n),JSON.stringify(x)+'\n');
