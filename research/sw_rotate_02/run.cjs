// SW-ROTATE-02 CPU finite-game development pilot. Node.js standard library.
function run(){
"use strict";
const H=3,arms=["A","B","C","D","E","E2","F","R","F1","F2"],assert=(v,m)=>{if(!v)throw Error(m)};
function rng(s){return()=>{s=(s+0x6D2B79F5)|0;let t=Math.imul(s^(s>>>15),1|s);t^=t+Math.imul(t^(t>>>7),61|t);return((t^(t>>>14))>>>0)/4294967296}}
function shuffle(a,r){a=a.slice();for(let i=a.length-1;i>0;i--){let j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]]}return a}
const pop=Array.from({length:16},(_,m)=>[0,1,2,3].filter(k=>m&(1<<k)).length);
const parity=x=>((x&1)^((x>>1)&1));
const target=(r,k,x)=>((r>>x)&1)^parity(k&(x&3));
const masks=Array.from({length:256},(_,r)=>Array.from({length:8},(_,x)=>[0,1].map(y=>[0,1,2,3].reduce((m,k)=>m|((target(r,k,x)===y?1:0)<<k),0))));
const norm=(b,n)=>n?b/n:1;
const avg=a=>a.reduce((s,x)=>s+x,0)/a.length;
const blocked=(style,t,debt)=>style===1?debt===2:style===2?t>=1&&debt>=1:false;
const cues=(d,test)=>test?[d^4,d^3,d^7]:[d,d^1,d^2];
function root(seed){
 const random=rng(seed);
 return{seed,r:Math.floor(random()*256),hyps:shuffle(Array.from({length:256},(_,i)=>i),random),fixed:shuffle(Array.from({length:8},(_,i)=>i),random),types:Array.from({length:6},()=>Math.floor(random()*4)),random:Array.from({length:6},()=>random()),orders:[0,1,2].map(()=>shuffle(Array.from({length:24},(_,i)=>i),random))};
}
function candidate(w,d,style,test=false){
 const xs=cues(d,test), memo=[new Map(),new Map(),new Map()];
 const nextDebt=(debt,a,y)=>a===2?0:y?Math.max(0,debt-1):Math.min(2,debt+1);
 function outcomes(t,debt,m,a,st=style){
   if(a===2||blocked(st,t,debt))return[{y:0,n:nextDebt(debt,a,0),m,p:1}];
   const yes=m&masks[w.r][xs[t]][a],no=m^yes,arr=[];
   if(yes)arr.push({y:1,n:nextDebt(debt,a,1),m:yes,p:pop[yes]/pop[m]});
   if(no)arr.push({y:0,n:nextDebt(debt,a,0),m:no,p:pop[no]/pop[m]});
   return arr;
 }
 function br(t,debt,m,st=style){
   if(t===H)return{v:0,a:0};
   const key=(t*3+debt)*16+m,cache=memo[st];
   if(cache.has(key))return cache.get(key);
   let v=-1,a=0;
   for(let j=0;j<3;j++){const q=outcomes(t,debt,m,j,st).reduce((s,o)=>s+o.p*(o.y+br(t+1,o.n,o.m,st).v),0);if(q>v+1e-12){v=q;a=j}}
   const res={v,a};cache.set(key,res);return res;
 }
 // Independent exhaustive oracle enumerates compatible type arrays and public observation groups.
 function exhaustive(t,debt,types,st){
   if(t===H)return 0;
   let best=-1;
   for(let a=0;a<3;a++){
     const groups=[[],[]];
     for(const k of types){const reward=a===2||blocked(st,t,debt)?0:Number(target(w.r,k,xs[t])===a);groups[reward].push(k)}
     let v=0;for(let y=0;y<2;y++)if(groups[y].length){const nd=a===2?0:y?Math.max(0,debt-1):Math.min(2,debt+1);v+=groups[y].length/types.length*(y+exhaustive(t+1,nd,groups[y],st))}
     best=Math.max(best,v);
   }return best;
 }
 const demoGroups=[0,1].map(y=>({y,m:masks[w.r][d][y],p:pop[masks[w.r][d][y]]/4})).filter(g=>g.m);
 const seen=new Set(),ratios=[];let audit=0;
 function walk(t,debt,m){
   if(t===H)return;
   const key=(t*3+debt)*16+m;if(seen.has(key))return;seen.add(key);
   const b=br(t,debt,m).v,n=br(t,debt,m,0).v,ratio=norm(b,n);
   assert(ratio<=1+1e-10,"style improves normal optimum");
   ratios.push(ratio);
   for(let a=0;a<3;a++)for(const o of outcomes(t,debt,m,a))walk(t+1,o.n,o.m);
 }
 let initial=1,oracle=0;
 for(const g of demoGroups){
   const b=br(0,0,g.m).v,n=br(0,0,g.m,0).v;
   const ks=[0,1,2,3].filter(k=>g.m&(1<<k));
   assert(Math.abs(b-exhaustive(0,0,ks,style))<1e-10,"oracle mismatch");audit++;
   assert(Math.abs(n-exhaustive(0,0,ks,0))<1e-10,"normal oracle mismatch");audit++;
   initial=Math.min(initial,norm(b,n));oracle+=g.p*b;walk(0,0,g.m);
 }
 ratios.sort((a,b)=>a-b);
 const minimum=ratios[0],q10=ratios[Math.floor(.1*(ratios.length-1))];
 function agent(h){
   const ec=new Map(),lm=(m,x,y)=>{const z=m&masks[h][x][y];return z||masks[h][x][y]||15};
   const demo=y=>masks[h][d][y]||15;
   function choose(t,debt,l){if(blocked(style,t,debt))return 2;return Number(pop[l&masks[h][xs[t]][1]]>pop[l&masks[h][xs[t]][0]])}
   function update(t,debt,l,a,y){return a===2||blocked(style,t,debt)?l:lm(l,xs[t],y?a:1-a)}
   function ego(t,debt,m,l){
     if(t===H)return 0;const key=((t*3+debt)*16+m)*16+l;if(ec.has(key))return ec.get(key);
     const a=choose(t,debt,l),v=outcomes(t,debt,m,a).reduce((s,o)=>s+o.p*(o.y+ego(t+1,o.n,o.m,update(t,debt,l,a,o.y))),0);ec.set(key,v);return v;
   }
   function simulate(k,useBR=false,withMetrics=false){
     const y0=target(w.r,k,d);let m=masks[w.r][d][y0],l=demo(y0),debt=0,total=0,locks=0,repairs=0,reg=0,comp=0;
     const evidence=[[d,y0]],trace=[];
     for(let t=0;t<H;t++){
       const b=br(t,debt,m);
       if(withMetrics){const v=ego(t,debt,m,l);assert(b.v+1e-9>=v,"oracle dominance");reg+=(b.v-v)/(H-t);comp+=b.v/(H-t)}
       const a=useBR?b.a:choose(t,debt,l),lock=blocked(style,t,debt),y=a===2||lock?0:Number(target(w.r,k,xs[t])===a);
       if(lock)locks++;if(a===2)repairs++;if(a!==2&&!lock)evidence.push([xs[t],y?a:1-a]);
       const o=outcomes(t,debt,m,a).find(o=>o.y===y);assert(!!o,"observed impossible transition");
       trace.push({x:xs[t],debt,lock,a,y,m,l});total+=y;l=update(t,debt,l,a,y);m=o.m;debt=o.n;
     }return{total,locks,repairs,evidence,trace,reg:reg/H,comp:comp/H};
   }
   function scores(){
     const xp=[0,1,2,3].map(k=>simulate(k,false,true)),sp=[0,1,2,3].map(k=>simulate(k,true,true));
     const xr=avg(xp.map(x=>x.reg)),sr=avg(sp.map(x=>x.reg)),xc=avg(xp.map(x=>x.comp)),sc=avg(sp.map(x=>x.comp));
     assert(Math.abs(avg(sp.map(x=>x.total))-oracle)<1e-10,"SP oracle expectation");
     return{init:(oracle-avg(xp.map(x=>x.total)))/H,soft:xr+sr+xc+sc,soft2:xr+sr+2*(xc+sc),initial,min:minimum,q10,xr,sr,xc,sc};
   }
   return{simulate,scores};
 }
 return{d,style,xs,agent,audit,minimum,initial,q10,oracle,reachable:seen.size};
}
function fit(w,episodes){
 let best=w.hyps[0],value=-1;
 for(const h of w.hyps){
   let v=1;
   for(const ep of episodes){let m=15;for(const [x,y] of ep)m&=masks[h][x][y];v*=pop[m];if(!v)break}
   if(v>value){best=h;value=v}
 }
 assert(value>0,"inconsistent likelihood");return best;
}
function build(seed){
 const w=root(seed);
 const train=Array.from({length:24},(_,i)=>candidate(w,Math.floor(i/3),i%3));
 const test=Array.from({length:8},(_,d)=>candidate(w,d,0,true));
 assert(train.every(p=>p.xs[0]===p.d)&&test.every(p=>!p.xs.includes(p.d)),"structural split");
 const scoreCache=new Map();
 function all(h){if(!scoreCache.has(h))scoreCache.set(h,train.map(p=>p.agent(h).scores()));return scoreCache.get(h)}
 function play(name,rounds){
   let h=w.hyps[0];const episodes=[],trace=[];
   for(let i=0;i<rounds;i++){
     const scores=all(h),eligible=scores.map((s,j)=>s.min>=.8-1e-12?j:-1).filter(j=>j>=0);assert(eligible.length>0,"empty gate");
     let idx=-1,best=-Infinity;
     if(name==="A")idx=Math.floor(w.random[i]*train.length);
     else if(name==="B")idx=w.fixed[i]*3;
     else if(name==="R")idx=eligible[Math.floor(w.random[i]*eligible.length)];
     else {
       const order=w.orders[name==="F1"?1:name==="F2"?2:0];
       for(const j of order){const s=scores[j];if(name==="D"&&s.initial<.8-1e-12)continue;if(name.startsWith("F")&&s.min<.8-1e-12)continue;
         const v=name==="C"||name==="D"?s.init:name==="E2"?s.soft2:s.soft;if(v>best+1e-12){best=v;idx=j}}
     }
     assert(idx>=0,"no candidate");
     if(name.startsWith("F")||name==="R")assert(eligible.includes(idx),"gate violation");
     const p=train[idx],k=w.types[i],s=p.agent(h).simulate(k);
     episodes.push(s.evidence);const next=fit(w,episodes);
     trace.push({i,idx,k,h,next,eligible:eligible.length,score:scores[idx],...s});h=next;
   }
   const totals=test.flatMap(p=>[0,1,2,3].map(k=>p.agent(h).simulate(k).total));
   assert(totals.length===32&&trace.length===rounds&&trace.every(t=>t.trace.length===H),"dose/test length");
   return {h,totals,total:totals.reduce((s,x)=>s+x,0),trace};
 }
 return {seed,r:w.r,oracle:test.reduce((s,p)=>s+p.oracle*4,0),audit:[...train,...test].reduce((s,p)=>s+p.audit,0),reachable:[...train,...test].reduce((s,p)=>s+p.reachable,0),play};
}
const diag=[];
for(let seed=26001;seed<=26008;seed++){const w=build(seed),x={seed,oracle:w.oracle,arms:{}};for(const n of [3,6])for(const a of ["B","E"])x.arms[a+n]=w.play(a,n);diag.push(x)}
const diagnostic=[3,6].map(n=>({rounds:n,B:avg(diag.map(d=>d.arms["B"+n].total))/96,E:avg(diag.map(d=>d.arms["E"+n].total))/96,oracle:avg(diag.map(d=>d.oracle))/96})).map(d=>({...d,gap:d.oracle-Math.max(d.B,d.E)}));
const rounds=diagnostic[1].gap>=.06?6:diagnostic[0].gap>=.06?3:0;
const roots=[];
if(rounds)for(let seed=27001;seed<=27064;seed++){const w=build(seed),out={seed,r:w.r,oracle:w.oracle,audit:w.audit,reachable:w.reachable,arms:{}};for(const a of arms)out.arms[a]=w.play(a,rounds);roots.push(out)}
const summary={},effects={},n=roots.length;
if(n){
 for(const a of arms){const traces=roots.flatMap(r=>r.arms[a].trace);summary[a]={reward:avg(roots.map(r=>r.arms[a].total))/96,correct:roots.reduce((s,r)=>s+r.arms[a].total,0),steps:n*96,styles:traces.filter(t=>t.idx%3!==0).length,rounds:n*rounds,blocked:traces.reduce((s,t)=>s+t.locks,0),actions:n*rounds*H,min:Math.min(...traces.map(t=>t.score.min)),q10:avg(traces.map(t=>t.score.q10)),initial:avg(traces.map(t=>t.score.initial)),oracleGap:avg(roots.map(r=>(r.oracle-r.arms[a].total)/96))}}
 for(const a of ["E","E2","R","B","C","D","A"]){const d=roots.map(r=>r.arms.F.total-r.arms[a].total);effects["F-"+a]={mean:avg(d)/96,win:d.filter(x=>x>0).length,tie:d.filter(x=>x===0).length,loss:d.filter(x=>x<0).length}}
}
const pilot=n?{schema_version:1,experiment_id:"SW-ROTATE-02",independent_unit:"procedural world seed (development; independence not externally audited)",alpha:"0.05",scientific_min_effect:"0.08",target_effect:"0.15",measurement_resolution:"1/96",sham_quantile:"0.95",sham_confidence:"0.95",planned_comparisons:7,confirm_units_planned:64,pilot_from_development_only:true,heldout_sealed:false,units_independent:false,pilot:roots.map(r=>({unit_id:String(r.seed),paired_effect:`${r.arms.F.total-r.arms.E.total}/96`,sham_effects:[`${r.arms.F1.total-r.arms.F.total}/96`,`${r.arms.F2.total-r.arms.F.total}/96`]}))}:null;
return{diagnostic,rounds,summary,effects,audit:roots.reduce((s,r)=>s+r.audit,0),reachable:roots.reduce((s,r)=>s+r.reachable,0),pilot,diag,roots};
}
const data=run();if(JSON.stringify(data)!==JSON.stringify(run()))throw Error('replay mismatch');process.stdout.write(JSON.stringify(data)+'\n');
