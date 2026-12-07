// CIM-05 CPU synthetic constrained-router pilot. Node >=18.
function cim05(){
  const N=6,T=12,ROOTS=64,CAPS=[4,6],WARM=96,BLOCKS=6,BLOCK=24,CTRL=32,CAL=48,DEV=32,LR=.12,LAMS=[0,.1,.25,.5,.75,1.5],MARGINS=[0,.25,.5,1,2],DEN=3*T*DEV;
  const assert=(x,m)=>{if(!x)throw Error(m)};
  function rng(key){let h=2166136261;for(const c of key)h=Math.imul(h^c.charCodeAt(0),16777619)>>>0;let s=h||1;return ()=>{s^=s<<13;s^=s>>>17;s^=s<<5;return (s>>>0)/4294967296}}
  const draw=(r,n)=>Math.floor(r()*n);
  function shuffle(a,r){a=a.slice();for(let i=a.length-1;i>0;i--){let j=draw(r,i+1);[a[i],a[j]]=[a[j],a[i]]}return a}
  function episodes(key,n,local){let r=rng(key);return Array.from({length:n},()=>{let s=draw(r,N);return Array.from({length:T},(_,i)=>{if(i){if(local){let z=r();s=z<.4?s:z<.65?(s+1)%N:z<.9?(s+N-1)%N:draw(r,N)}else s=draw(r,N)}let o=r()<.15?(s+1+draw(r,N-1))%N:s;return [s,o,r()]})})}
  function init(key){let r=rng(key);return Array.from({length:(2*N+2)*N},()=>.1*(r()-.5))}
  function probs(l){let m=Math.max(...l),p=l.map(x=>Math.exp(x-m)),z=p.reduce((a,b)=>a+b,0);return p.map(x=>x/z)}
  const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0);
  function expectedGrad(p,c){let m=dot(p,c);return p.map((v,j)=>v*(c[j]-m))}
  const norm=a=>Math.sqrt(dot(a,a));
  const feature=(o,cap,cache)=>[o,N+CAPS.indexOf(cap),...cache.map(j=>N+2+j)];
  const logits=(w,f)=>Array.from({length:N},(_,j)=>f.reduce((s,i)=>s+w[i*N+j],0));
  const cost=(cache,j,sizes)=>cache.includes(j)?0:sizes[j];
  function next(cache,j,sizes,cap){let a=cache.filter(x=>x!==j);a.push(j);while(a.reduce((s,x)=>s+sizes[x],0)>cap)a.shift();assert(a.includes(j)&&new Set(a).size===a.length,"cache");return a}
  function sample(p,u){let z=0;for(let j=0;j<N-1;j++){z+=p[j];if(u<z)return j}return N-1}
  function choose(l,cache,sizes,margin=0){let m=Math.max(...l),j=-1;for(let k=0;k<N;k++)if(l[k]>=m-margin&&(j<0||cost(cache,k,sizes)<cost(cache,j,sizes)))j=k;assert(j>=0,"choose");return j}
  function fixed(w0,eps,sizes,valid,lambda,offset=0){let w=w0.slice();for(const [i,ep] of eps.entries()){let cap=CAPS[(i+offset)%2],cache=[];for(const [s,o,u] of ep){let f=feature(o,cap,cache),p=probs(logits(w,f)),j=sample(p,u),v=valid[s],q=v.reduce((a,k)=>a+p[k],0),c=Array.from({length:N},(_,k)=>cost(cache,k,sizes)/3),g=expectedGrad(p,c);for(const k of f)for(let e=0;e<N;e++)w[k*N+e]-=LR*(p[e]-(v.includes(e)?p[e]/q:0)+lambda*g[e]);cache=next(cache,j,sizes,cap)}}assert(w.every(Number.isFinite),"fixed finite");return w}
  function score(w,ep,sizes,valid,cap,margin=0,oracle=false){let cache=[],b=0,c=0;for(const [s,o] of ep){let j=oracle?valid[s].slice().sort((a,b)=>cost(cache,a,sizes)-cost(cache,b,sizes)||a-b)[0]:choose(logits(w,feature(o,cap,cache)),cache,sizes,margin);b+=cost(cache,j,sizes);c+=+valid[s].includes(j);cache=next(cache,j,sizes,cap)}assert(b>=0&&b<=T*3,"cost bounds");return [b,c]}
  function aggregate(rs){return [rs.reduce((a,x)=>a+x[0],0),rs.reduce((a,x)=>a+x[1],0),rs.filter(x=>x[1]===T).length]}
  function evaluate(w,eps,sizes,valid,cap,margin=0){return aggregate(eps.map(ep=>score(w,ep,sizes,valid,cap,margin)))}
  function feasible(a,b,n){return b[1]-a[1]<=.01*n*T+1e-12&&b[2]-a[2]<=.02*n+1e-12}
  function calibrate(w,eps,sizes,valid,cap){let grid=MARGINS.map(m=>[m,...evaluate(w,eps,sizes,valid,cap,m)]),base=grid[0].slice(1);let chosen=grid.filter(x=>feasible(x.slice(1),base,eps.length)).sort((a,b)=>a[1]-b[1]||a[0]-b[0])[0];return {margin:chosen[0],totals:chosen.slice(1),grid}}
  function pick(candidates,base,n){return candidates.filter(x=>feasible(x.totals,base,n)).sort((a,b)=>a.totals[0]-b.totals[0]||a.order-b.order)[0]}
  function gradEpisode(states,mu,nu,wrong,shift,diag){
    let product=states.reduce((a,s)=>a*s.q,1),g=[];
    for(const s of states){
      let trueGrad=expectedGrad(s.p,s.c),use=trueGrad;
      if(wrong){
        let alt=expectedGrad(s.p,s.c.map((_,j)=>s.c[(j+shift)%N])),a=norm(trueGrad),b=norm(alt);
        if(a===0){use=alt.map(()=>0);diag.zero++}
        else if(b<1e-15){use=alt.map(()=>0);diag.unmatched++}
        else use=alt.map(v=>v*a/b);
        diag.maxError=Math.max(diag.maxError,Math.abs(norm(use)-a));diag.matched+=+(Math.abs(norm(use)-a)<1e-12);
      }
      const out=s.p.map((p,j)=>{const ind=+s.v.includes(j),dq=p*(ind-s.q);return (use[j]-mu*dq-nu*states.length*product*p*(ind/s.q-1))/Math.max(1,mu+nu)});
      g.push(out);
    }return g
  }
  function adaptive(w0,train,controller,sizes,valid,targets,wrong,shift){
    let w=w0.slice(),mus=[2,2],nus=[1,1],history=[],ck=[],diag={matched:0,zero:0,unmatched:0,maxError:0};
    for(let block=0;block<BLOCKS;block++){
      for(let i=0;i<BLOCK;i++){
        let ei=block*BLOCK+i,ci=ei%2,cap=CAPS[ci],cache=[],states=[];
        for(const [s,o,u] of train[ei]){let f=feature(o,cap,cache),p=probs(logits(w,f)),j=sample(p,u),v=valid[s],q=v.reduce((a,k)=>a+p[k],0),c=Array.from({length:N},(_,k)=>cost(cache,k,sizes)/3);states.push({f,p,v,q,c});cache=next(cache,j,sizes,cap)}
        let grads=gradEpisode(states,mus[ci],nus[ci],wrong,shift,diag);
        // Aggregate full-episode gradient: LR*T times mean objective gradient.
        for(let i=0;i<states.length;i++)for(const k of states[i].f)for(let e=0;e<N;e++)w[k*N+e]-=LR*grads[i][e];
      }
      assert(w.every(Number.isFinite),"adaptive finite");ck.push(w.slice());
      let record=[];
      for(let ci=0;ci<2;ci++){let cap=CAPS[ci],a=evaluate(w,controller[cap],sizes,valid,cap),b=targets[cap],m=mus[ci],n=nus[ci];mus[ci]=Math.max(0,Math.min(16,m+8*((b[1]-a[1])/(CTRL*T)-.01)));nus[ci]=Math.max(0,Math.min(16,n+4*((b[2]-a[2])/CTRL-.02)));record.push([cap,m,n,...a,mus[ci],nus[ci]])}
      history.push(record);
    }
    return {ck,history,diag}
  }
  function exact(ep,sizes,valid,cap){let memo=new Map();function dp(t,cache){if(t===ep.length)return 0;let key=t+":"+cache.join(",");if(memo.has(key))return memo.get(key);let b=Infinity;for(const j of valid[ep[t][0]])b=Math.min(b,cost(cache,j,sizes)+dp(t+1,next(cache,j,sizes,cap)));memo.set(key,b);return b}return dp(0,[])}
  function brute(ep,sizes,valid,cap){let best=Infinity;function rec(seq,t){if(t<ep.length){for(const j of valid[ep[t][0]])rec([...seq,j],t+1);return}let res=new Map(),b=0;for(const [i,j] of seq.entries()){if(!res.has(j))b+=sizes[j];res.set(j,i);while([...res.keys()].reduce((a,k)=>a+sizes[k],0)>cap)res.delete([...res].sort((a,b)=>a[1]-b[1])[0][0])}best=Math.min(best,b)}rec([],0);return best}
  function tests(){let gc=0,dp=0;const ls=[[.2,-.3,.7,0,-.4,.1],[-.2,.4,.1,.6,-.3,.2]],vs=[[1,4],[0,2,3]],cs=[[0,1,1/3,2/3,0,1],[1,0,1,0,2/3,1/3]],mu=2,nu=1;
    const states=ls.map((l,i)=>{let p=probs(l),v=vs[i];return {p,v,q:v.reduce((a,k)=>a+p[k],0),c:cs[i]}});
    const g=gradEpisode(states,mu,nu,false,0,{});
    const objective=xs=>{let ps=xs.map(probs),q=ps.map((p,i)=>vs[i].reduce((a,k)=>a+p[k],0));return (ps.reduce((a,p,i)=>a+dot(p,cs[i]),0)/xs.length+mu*(1-q.reduce((a,b)=>a+b,0)/xs.length)+nu*(1-q.reduce((a,b)=>a*b,1)))/Math.max(1,mu+nu)};
    for(let i=0;i<ls.length;i++)for(let j=0;j<N;j++){let a=ls.map(x=>x.slice()),b=ls.map(x=>x.slice());a[i][j]+=1e-5;b[i][j]-=1e-5;assert(Math.abs((objective(a)-objective(b))/2e-5-g[i][j]/ls.length)<1e-8,"surrogate gradient");gc++}
    const sizes=[1,1,2,2,3,3],valid=[[0],[0,1],[1,2,3],[3,4],[4,5],[5,0,2]];
    for(let a=0;a<N;a++)for(let b=0;b<N;b++)for(let c=0;c<N;c++)for(const cap of CAPS){let ep=[a,b,c].map(s=>[s,s,0]);assert(exact(ep,sizes,valid,cap)===brute(ep,sizes,valid,cap),"oracle");dp++}
    return {gradient_checks:gc,dp_checks:dp}
  }
  const checks=tests(),rows=[],worlds=[],raw={local4:[],local6:[],iid4:[],iid6:[]},pairs=[];
  const fixedNames=LAMS.map(x=>"fixed_"+x),adaNames=Array.from({length:BLOCKS},(_,i)=>"adaptive_"+(i+1)),wrongNames=Array.from({length:BLOCKS},(_,i)=>"wrong_"+(i+1));
  const arms=["inference","replicate",...fixedNames,...adaNames,...wrongNames,"adaptive_guard","wrong_guard","fixed_guard","greedy_oracle","exact_oracle"];
  for(let i=0;i<ROOTS;i++){
    let id="cim05-"+String(i).padStart(3,"0"),r=rng(id+"/geometry"),sizes=shuffle([1,1,2,2,3,3],r),p=shuffle([0,1,2,3,4,5],r),counts=shuffle([1,1,2,2,3,3],r),valid=p.map((_,j)=>Array.from({length:counts[j]},(_,k)=>p[(j+k)%N])),shift=1+draw(r,N-1);
    let warm=episodes(id+"/warm",WARM,true),train=episodes(id+"/train",BLOCKS*BLOCK,true),cal=episodes(id+"/cal",CAL,true),controller=Object.fromEntries(CAPS.map(c=>[c,episodes(id+"/ctrl/"+c,CTRL,true)])),dev={local:episodes(id+"/dev/local",DEV,true),iid:episodes(id+"/dev/iid",DEV,false)};
    let w0=fixed(init(id+"/init"),warm,sizes,valid,0),rep0=fixed(init(id+"/repinit"),warm,sizes,valid,0);
    let grid=LAMS.map(l=>fixed(w0,train,sizes,valid,l)),base=grid[0],rep=fixed(rep0,train,sizes,valid,0),targets=Object.fromEntries(CAPS.map(c=>[c,evaluate(base,controller[c],sizes,valid,c)]));
    let a=adaptive(w0,train,controller,sizes,valid,targets,false,shift),b=adaptive(w0,train,controller,sizes,valid,targets,true,shift);
    assert(b.diag.unmatched===0&&b.diag.maxError<1e-12&&b.diag.matched===BLOCKS*BLOCK*T,"sham norm parity");
    let calibrations={};
    for(const cap of CAPS){
      let ib=calibrate(base,cal,sizes,valid,cap),rb=calibrate(rep,cal,sizes,valid,cap),fallback={name:"inference",w:base,margin:ib.margin,totals:ib.totals,order:0};
      function candidates(names,weights){return [fallback,...names.map((name,j)=>({name,w:weights[j],margin:0,totals:evaluate(weights[j],cal,sizes,valid,cap),order:j+1}))]}
      let ag=candidates(adaNames,a.ck),wg=candidates(wrongNames,b.ck),fg=candidates(fixedNames,grid),ac=pick(ag,ib.totals,CAL),wc=pick(wg,ib.totals,CAL),fc=pick(fg,ib.totals,CAL);
      const strip=x=>({name:x.name,margin:x.margin,totals:x.totals,order:x.order});
      calibrations[cap]={inference:ib,replicate:rb,adaptive:ag.map(strip),wrong:wg.map(strip),fixed:fg.map(strip),chosen:{adaptive:strip(ac),wrong:strip(wc),fixed:strip(fc)}};
      let policy={inference:[base,ib.margin],replicate:[rep,rb.margin],adaptive_guard:[ac.w,ac.margin],wrong_guard:[wc.w,wc.margin],fixed_guard:[fc.w,fc.margin]};
      for(const [j,n] of fixedNames.entries())policy[n]=[grid[j],0];
      for(const [j,n] of adaNames.entries())policy[n]=[a.ck[j],0];
      for(const [j,n] of wrongNames.entries())policy[n]=[b.ck[j],0];
      for(const regime of ["local","iid"]){
        const eps=dev[regime],opts=eps.map(ep=>exact(ep,sizes,valid,cap));
        for(const arm of arms){
          let rs=arm==="exact_oracle"?opts.map(x=>[x,T]):arm==="greedy_oracle"?eps.map(ep=>score(null,ep,sizes,valid,cap,0,true)):eps.map(ep=>score(policy[arm][0],ep,sizes,valid,cap,policy[arm][1]));
          rs.forEach((x,j)=>{if(x[1]===T)assert(x[0]>=opts[j],"oracle lower bound")});
          let z=aggregate(rs);rows.push([id,regime,cap,arm,...z]);raw[regime+cap].push([id,arm,rs]);
        }
      }
    }
    worlds.push({id,sizes,valid,shift,targets,calibrations,adaptiveHistory:a.history,wrongHistory:b.history,sham:b.diag});
  }
  const summaries=[];
  for(const regime of ["local","iid"])for(const cap of CAPS)for(const arm of arms){let x=rows.filter(r=>r[1]===regime&&r[2]===cap&&r[3]===arm);assert(x.length===ROOTS,"coverage");let s=k=>x.reduce((a,r)=>a+r[k],0);summaries.push({regime,cap,arm,MiB:s(4)/(ROOTS*DEV*T),accuracy:s(5)/(ROOTS*DEV*T),perfect:s(6)/(ROOTS*DEV)})}
  let primary={wins:0,ties:0,losses:0,accuracyFailures:0,episodeFailures:0,meanAccuracyLoss:0,meanEpisodeLoss:0,normalizedGain:0},selection={};
  for(const w of worlds){let get=a=>rows.find(r=>r[0]===w.id&&r[1]==="local"&&r[2]===4&&r[3]===a),h=get("inference"),a=get("adaptive_guard"),s=get("replicate");let d=h[4]-a[4],q=(h[5]-a[5])/(DEV*T),e=(h[6]-a[6])/DEV;pairs.push([d,h[4]-s[4]]);primary.wins+=+(d>0);primary.ties+=+(d===0);primary.losses+=+(d<0);primary.accuracyFailures+=+(q>.01);primary.episodeFailures+=+(e>.02);primary.meanAccuracyLoss+=q/ROOTS;primary.meanEpisodeLoss+=e/ROOTS;primary.normalizedGain+=d/(ROOTS*DEN);
    for(const cap of CAPS)for(const kind of ["adaptive","wrong","fixed"]){let key=cap+"/"+kind,name=w.calibrations[cap].chosen[kind].name;selection[key]??={};selection[key][name]=(selection[key][name]||0)+1}
  }
  const spec={schema_version:1,experiment_id:"CIM-05",independent_unit:"domain-separated synthetic skill world",alpha:"0.05",scientific_min_effect:"0.05",target_effect:"0.12",measurement_resolution:"1/1152",sham_quantile:"0.95",sham_confidence:"0.95",planned_comparisons:24,confirm_units_planned:64,pilot_from_development_only:true,heldout_sealed:false,units_independent:false,pilot:worlds.map((w,i)=>({unit_id:w.id,paired_effect:pairs[i][0]+"/1152",sham_effects:[pairs[i][1]+"/1152"]}))};
  return {receipt:{schema:"CIM-05-v1",checks,roots:ROOTS,training_requests:ROOTS*(2*WARM+9*BLOCKS*BLOCK)*T,scored_policy_decisions:ROOTS*4*DEV*T*(arms.length-1),offline_episodes:ROOTS*4*DEV,arms,rows,summaries,primary,selection,sham_steps:worlds.reduce((s,w)=>s+w.sham.matched,0),sham_max_norm_error:Math.max(...worlds.map(w=>w.sham.maxError))},worlds,raw,spec,pairs}
}
import {mkdirSync,writeFileSync} from 'node:fs';
import {join} from 'node:path';
const out=process.argv[2]||'.';mkdirSync(out,{recursive:true});const r=cim05();for(const [n,x] of [['receipt.json',r.receipt],['calibration.json',r.worlds],['preflight_input.json',r.spec],...Object.entries(r.raw).map(([k,v])=>['episodes_'+k+'.json',v])])writeFileSync(join(out,n),JSON.stringify(x)+'\n');
