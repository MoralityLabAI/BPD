// SW-ROTATE-01; Node.js stdlib only. Deterministic CPU development pilot.
function run() {
  "use strict";
  const H=4, R=6, N=24, A=["A","B","C","D","E","F","F_sham1","F_sham2"];
  function assert(x,m){if(!x)throw Error(m)}
  function rng(s){return ()=>{s=(s+0x6D2B79F5)|0;let t=Math.imul(s^(s>>>15),1|s);t^=t+Math.imul(t^(t>>>7),61|t);return ((t^(t>>>14))>>>0)/4294967296}}
  function shuffle(xs,r){xs=xs.slice();for(let i=xs.length-1;i>0;i--){let j=Math.floor(r()*(i+1));[xs[i],xs[j]]=[xs[j],xs[i]]}return xs}
  function parity(n){let p=0;while(n){p^=n&1;n>>>=1}return p}
  function feature(d,x){return 1|((x&1)<<1)|((x&2)<<1)|((d&1)<<3)|((d&2)<<3)|((d&4)<<3)|(((d&1)&(x&1))<<6)|((((d>>1)&1)&((x>>1)&1))<<7)}
  function act(h,d,x){return parity(h&feature(d,x))}
  function step(w,p,t,l,x,a){
    const mismatch=Number(a!==act(w.rule,p.d,x));
    const blocked=!!l&&(p.s===1||(p.s===2&&t>=2)||(p.s===3&&t===1));
    return [Number(!mismatch&&!blocked),p.s===1?Number(l||mismatch):mismatch];
  }
  function tables(w,p,xs,h){
    const b=Array.from({length:H+1},()=>[0,0]),e=Array.from({length:H+1},()=>[0,0]),ba=Array.from({length:H},()=>[0,0]);
    for(let t=H-1;t>=0;t--)for(let l=0;l<2;l++){
      let av=[0,1].map(a=>{let [r,n]=step(w,p,t,l,xs[t],a);return r+b[t+1][n]});
      b[t][l]=Math.max(...av);ba[t][l]=Number(av[1]>av[0]);
      let [r,n]=step(w,p,t,l,xs[t],act(h,p.d,xs[t]));e[t][l]=r+e[t+1][n];
    }
    return {b,e,ba};
  }
  function brute(w,p,xs,t,l){
    if(t===H)return 0;
    return Math.max(...[0,1].map(a=>{const [r,n]=step(w,p,t,l,xs[t],a);return r+brute(w,p,xs,t+1,n)}));
  }
  function score(w,p,h){
    let initR=0,initC=0,xr=0,xc=0,sr=0,sc=0,min=1,checks=0;
    for(const xs of w.train){
      const {b,e,ba}=tables(w,p,xs,h);
      initR+=(b[0][0]-e[0][0])/H;initC+=b[0][0]/H;
      let xl=0,sl=0,reachable=new Set([0]);
      for(let t=0;t<H;t++){
        let den=H-t;
        xr+=(b[t][xl]-e[t][xl])/den;xc+=b[t][xl]/den;
        sr+=(b[t][sl]-e[t][sl])/den;sc+=b[t][sl]/den;
        const next=new Set();
        for(const l of reachable){
          min=Math.min(min,b[t][l]/den);
          assert(b[t][l]===brute(w,p,xs,t,l),"DP vs exhaustive");
          assert(b[t][l]>=e[t][l],"BR dominates ego");checks++;
          for(const a of [0,1])next.add(step(w,p,t,l,xs[t],a)[1]);
        }
        reachable=next;
        xl=step(w,p,t,xl,xs[t],act(h,p.d,xs[t]))[1];
        sl=step(w,p,t,sl,xs[t],ba[t][sl])[1];
      }
    }
    let n=w.train.length,k=n*H;
    return {initial:initR/n,initialC:initC/n,soft:(xr+sr+2*xc+2*sc)/k,min,xpC:xc/k,spC:sc/k,checks};
  }
  function root(seed){
    const r=rng(seed),seq=()=>Array.from({length:H},()=>Math.floor(r()*4));
    const rule=1+Math.floor(r()*255);
    return {seed,rule,train:Array.from({length:4},seq),
      test:[6,7].flatMap(d=>Array.from({length:8},()=>({d,xs:seq()}))),
      hyps:shuffle(Array.from({length:256},(_,i)=>i),r),
      fixed:shuffle([0,1,2,3,4,5],r),
      random:Array.from({length:R},()=>Math.floor(r()*6)),
      explore:Array.from({length:R},()=>Array.from({length:H},()=>r()<0.25?Math.floor(r()*2):-1)),
      orders:[0,1,2].map(()=>shuffle(Array.from({length:24},(_,i)=>i),r))};
  }
  function fit(w,obs){
    let best=w.hyps[0],loss=Infinity;
    for(const h of w.hyps){let l=0;for(const [d,x,y] of obs)l+=Number(act(h,d,x)!==y);if(l<loss){best=h;loss=l}}
    return best;
  }
  const candidates=Array.from({length:24},(_,i)=>({d:i>>2,s:i&3,id:i}));
  function arm(w,name){
    let h=w.hyps[0],obs=[],trace=[],checks=0;
    for(let r=0;r<R;r++){
      const scores=candidates.map(p=>score(w,p,h));checks+=scores.reduce((s,p)=>s+p.checks,0);
      let idx=-1;
      if(name==="A")idx=4*w.random[r];
      else if(name==="B")idx=4*w.fixed[r];
      else {
        let best=-Infinity;
        const order=w.orders[name==="F_sham1"?1:name==="F_sham2"?2:0];
        for(const i of order){
          const s=scores[i],hard=name.startsWith("F");
          if((name==="D"&&s.initialC<0.8)||(hard&&s.min<0.8))continue;
          const v=name==="C"||name==="D"?s.initial:s.soft;
          if(v>best+1e-12){idx=i;best=v}
        }
      }
      assert(idx>=0,"empty eligible set");const p=candidates[idx],s=scores[idx];
      if(name.startsWith("F"))assert(s.min>=0.8,"hard gate violation");
      const xs=w.train[r%w.train.length];let l=0,returns=0,actions=[],rewards=[];
      for(let t=0;t<H;t++){
        const a=w.explore[r][t]<0?act(h,p.d,xs[t]):w.explore[r][t];
        const [v,n]=step(w,p,t,l,xs[t],a);obs.push([p.d,xs[t],v?a:1-a]);l=n;
        actions.push(a);rewards.push(v);returns+=v;
      }
      const old=h;h=fit(w,obs);
      trace.push({idx,h0:old,h1:h,actions,rewards,returns,min:s.min,initialC:s.initialC,xpC:s.xpC,spC:s.spC,score:name==="C"||name==="D"?s.initial:s.soft});
    }
    assert(obs.length===24,"training dose");
    const cases=w.test.map(({d,xs})=>{assert(d>=6,"test dialect leak");const p={d,s:0};return tables(w,p,xs,h).e[0][0]});
    return {h,cases,total:cases.reduce((a,b)=>a+b,0),trace,checks,sabotage:trace.filter(x=>x.idx%4!==0).length,min:Math.min(...trace.map(x=>x.min))};
  }
  const witness=root(17001),bad={d:0,s:1};
  const t=tables(witness,bad,witness.train[0],witness.hyps[0]);
  assert(t.b[0][0]===4&&t.b[1][1]===0,"initial-state competence witness");
  assert(candidates.length===24&&candidates.every(p=>p.d<6),"split");
  const roots=[];
  for(let i=0;i<N;i++){
    const w=root(17001+i),arms={};
    for(const a of A)arms[a]=arm(w,a);
    roots.push({seed:w.seed,rule:w.rule,arms});
  }
  const mean=xs=>xs.reduce((a,b)=>a+b,0)/xs.length;
  const summary={};
  for(const a of A){
    const vs=roots.map(r=>r.arms[a]);
    summary[a]={mean:mean(vs.map(v=>v.total/64)),total_correct:vs.reduce((n,v)=>n+v.total,0),total_steps:N*64,sabotage:vs.reduce((n,v)=>n+v.sabotage,0),selections:N*R,min_competence:Math.min(...vs.map(v=>v.min))};
  }
  const effects={};
  for(const a of ["A","B","C","D","E"]){
    const dif=roots.map(r=>r.arms.F.total-r.arms[a].total);
    effects["F-"+a]={mean:mean(dif)/64,win:dif.filter(x=>x>0).length,tie:dif.filter(x=>x===0).length,loss:dif.filter(x=>x<0).length};
  }
  const pilot={schema_version:1,experiment_id:"SW-ROTATE-01",independent_unit:"procedural world seed (development; independence not externally audited)",alpha:"0.05",scientific_min_effect:"0.08",target_effect:"0.15",measurement_resolution:"1/64",sham_quantile:"0.95",sham_confidence:"0.95",planned_comparisons:5,confirm_units_planned:64,pilot_from_development_only:true,heldout_sealed:false,units_independent:false,pilot:roots.map(r=>({unit_id:String(r.seed),paired_effect:`${r.arms.F.total-r.arms.E.total}/64`,sham_effects:[`${r.arms.F_sham1.total-r.arms.F.total}/64`,`${r.arms.F_sham2.total-r.arms.F.total}/64`]}))};
  return {summary,effects,checks:roots.reduce((n,r)=>n+A.reduce((s,a)=>s+r.arms[a].checks,0),0),witness:{initial:t.b[0][0],after_error:t.b[1][1]},pilot,roots};
}
const data=run();
if(JSON.stringify(data)!==JSON.stringify(run()))throw Error('replay mismatch');
process.stdout.write(JSON.stringify(data)+'\n');
