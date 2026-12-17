// SW-ROTATE-04 | exact finite noisy convention pilot. Node.js standard library.
function run(){
"use strict";
const assert=(v,m)=>{if(!v)throw Error(m)},sum=a=>a.reduce((s,x)=>s+x,0),avg=a=>sum(a)/a.length;
const N=32,G=15,B=16,DEN=12*2*16**3,H=3;
const train=[[0,1,1,2],[0,2,2,1],[0,1,1,1],[0,2,2,2],[0,4,5,6],[0,1,4,5],[0,2,5,6],[0,1,2,6]],test=[[0,3,7,8],[0,7,8,3],[0,8,3,7],[0,3,8,7]];
const hs=Array.from({length:N},(_,h)=>h),prior=hs.map(()=>1),ids=Array.from({length:24},(_,i)=>i),eligible=ids.filter(i=>i%3===0),styles=[0,1,2];
function target(h,k,x){const a=h&1,b=(h>>1)&1;return [k,a^k,b^k,(a&b)^k,((h>>2)&1)^k,((h>>3)&1)^k,((h>>4)&1)^k,(a|b)^(a&k),a^(b&k)][x]}
function gcd(a,b){while(b){let c=a%b;a=b;b=c}return a}
function canon(w){const d=w.reduce(gcd);assert(d>0,"empty posterior");return w.map(x=>x/d)}
function dot(x,w){let n=0;for(let h=0;h<N;h++)n+=x[h]*w[h];assert(Number.isSafeInteger(n),"integer bound");return n}
const powers=[1,3,9,27],dig=(code,t)=>Math.floor(code/powers[t])%3,add=(code,t,y)=>code+(y+1)*powers[t];
function likelihood(xs,code,h,k){let n=1;for(let t=0;t<4;t++){let s=dig(code,t);if(s)n*=s-1===target(h,k,xs[t])?G:1}return n}
function codeOf(o,len){let c=0;for(let t=0;t<len;t++)c=add(c,t,(o>>t)&1);return c}
function structure(xs){
 const L=Array.from({length:81},(_,c)=>hs.map(h=>likelihood(xs,c,h,0)+likelihood(xs,c,h,1)));
 const T=Array.from({length:4},(_,t)=>Array.from({length:81},(_,c)=>hs.map(h=>[0,1].reduce((s,k)=>s+(target(h,k,xs[t])?likelihood(xs,c,h,k):0),0))));
 return {xs,L,T,full:Array.from({length:16},(_,o)=>L[codeOf(o,4)])};
}
const structs=train.map(structure),testStructs=test.map(structure);
assert(train.every(x=>x.slice(1).every(v=>![3,7,8].includes(v))),"test cue leakage");
const signatures=new Set(hs.map(h=>structs.map(s=>s.full.map(l=>l[h]).join(",")).join(";")));
assert(signatures.size===32,"train law fails identifiability");
let lawChecks=0;
for(const s of structs)for(const h of hs){assert(sum(s.full.map(l=>l[h]))===2*B**4,"channel normalization");lawChecks++}
const terms=[];
for(const s of testStructs)for(let t=1;t<4;t++)for(let o=0;o<(1<<t);o++){
 const c=codeOf(o,t),one=s.T[t][c],zero=s.L[c].map((n,h)=>n-one[h]);
 terms.push({zero,one,scale:B**(3-t)});
}
const vCache=new Map();
function readout(w,h=null){
 const key=w.join(",");
 if(h===null&&vCache.has(key))return vCache.get(key);
 let n=0;for(const q of terms){const a=dot(q.one,w)>dot(q.zero,w)?1:0;const vec=a?q.one:q.zero;n+=(h===null?dot(vec,w):vec[h])*q.scale}
 assert(Number.isSafeInteger(n),"test numerator bound");
 if(h!==null)return n;
 const v=n/(DEN*sum(w));vCache.set(key,v);return v;
}
const entropy=w=>{const t=sum(w);return -sum(w.map(x=>{const p=x/t;return p?p*Math.log2(p):0}))};
const eCache=new Map();
function next(w,j){const tot=sum(w)*2*B**4;return structs[j].full.map(l=>{const x=w.map((v,h)=>v*l[h]);assert(x.every(Number.isSafeInteger),"posterior weight bound");return {w:canon(x),p:sum(x)/tot}})}
const ex=(w,j,f)=>sum(next(w,j).map(x=>x.p*f(x.w)));
const seqids=Array.from({length:8},(_,j)=>j);
function plan(w,n,mode){
 if(!n)return readout(w);const key=mode+":"+n+":"+w.join(",");if(eCache.has(key))return eCache.get(key);
 let js=seqids;
 if(mode==="I"||mode==="T"){
   const vals=js.map(j=>mode==="I"?-ex(w,j,entropy):ex(w,j,readoutSafe)),m=Math.max(...vals);js=js.filter(j=>vals[j]>=m-1e-10);
 }
 const vals=js.map(j=>ex(w,j,z=>plan(z,n-1,mode))),v=mode==="O"?Math.max(...vals):avg(vals);eCache.set(key,v);return v;
}
function readoutSafe(w){return readout(w)}
function fixed(w,js){return js.length?ex(w,js[0],z=>fixed(z,js.slice(1))):readout(w)}
function fixedBest(n){let v=-1,best=[];for(const j of seqids)for(const k of n===1?[null]:seqids){const s=k===null?[j]:[j,k],z=fixed(prior,s);if(z>v+1e-12){v=z;best=s}}return {v,js:best}}
const diagnostic=[1,2].map(n=>{const x=fixedBest(n);return {episodes:n,prior:readout(prior),optimal:plan(prior,n,"O"),fixedCycle:avg(seqids.map(j=>fixed(prior,Array.from({length:n},(_,i)=>(j+i)%8)))),uniform:plan(prior,n,"R"),entropy:plan(prior,n,"I"),taskGreedy:plan(prior,n,"T"),bestFixed:x.v,bestSchedule:x.js}});
const frozen=[[.8919486229618391,.8081364298316962,.780706524848938],[.9280505842380838,.865629372914924,.8797435539211924]];
for(let i=0;i<2;i++){const x=diagnostic[i];[x.optimal,x.uniform,x.entropy].forEach((v,j)=>assert(Math.abs(v-frozen[i][j])<1e-9,"frozen diagnostic mismatch"))}
assert(diagnostic[0].optimal-diagnostic[0].entropy>=.08,"primary headroom");
let mixChecks=0;
for(const w of [prior,...[0,1,4,7].flatMap(j=>[0,3,10,15].map(o=>next(prior,j)[o].w))]){
 const actual=dot(hs.map(h=>readout(w,h)),w)/(DEN*sum(w));assert(Math.abs(actual-readout(w))<1e-12,"mixture vs true-rule readout");mixChecks++;
}
const blocked=(st,t,d)=>st===1?d===2:st===2?t>=2&&d>=1:false;
const nd=(d,a,o)=>a===2?0:a===o?Math.max(0,d-1):Math.min(2,d+1);
let brChecks=0,gateStates=0;
function game(s,style){
 const cache=hs.map(()=>new Map()),state=(t,d,c)=>(t*3+d)*81+c;
 function out(h,t,d,c,a){
  if(a===2||blocked(style,t,d))return [{p:1,d:a===2?0:Math.min(2,d+1),c}];
  return [0,1].map(o=>{const cc=add(c,t,o);return {p:s.L[cc][h]/(B*s.L[c][h]),d:nd(d,a,o),c:cc}})
 }
 function reward(h,t,d,c,a){if(a===2||blocked(style,t,d))return 0;const p=s.T[t][c][h]/s.L[c][h];return a?p:1-p}
 function br(h,t,d,c){if(t===4)return {v:0,a:0};const k=state(t,d,c),m=cache[h];if(m.has(k))return m.get(k);let v=-1,a=0;for(let j=0;j<3;j++){const q=reward(h,t,d,c,j)+sum(out(h,t,d,c,j).map(z=>z.p*br(h,t+1,z.d,z.c).v));if(q>v+1e-12){v=q;a=j}}const z={v,a};m.set(k,z);return z}
 // Independent exhaustive recursion over explicit latent types and noisy reports.
 function brute(h,t,d,c){
  if(t===4)return 0;
  const lk=[0,1].map(k=>likelihood(s.xs,c,h,k)),den=sum(lk);let best=-1;
  for(let a=0;a<3;a++){
   let v;
   if(a===2||blocked(style,t,d))v=brute(h,t+1,a===2?0:Math.min(2,d+1),c);
   else {v=sum(lk.map((q,k)=>q*Number(target(h,k,s.xs[t])===a)))/den;
    for(let o=0;o<2;o++){const p=sum(lk.map((q,k)=>q*(target(h,k,s.xs[t])===o?G:1)))/(B*den);v+=p*brute(h,t+1,nd(d,a,o),add(c,t,o))}
   }best=Math.max(best,v);
  }return best;
 }
 function gate(normal){
  const ratios=[];
  for(const h of hs){const seen=new Set();function walk(t,d,c){if(t===4)return;const key=state(t,d,c);if(seen.has(key))return;seen.add(key);const b=br(h,t,d,c).v,n=normal.br(h,t,d,c).v;assert(Math.abs(b-brute(h,t,d,c))<1e-10,"exhaustive BR disagreement");brChecks++;assert(b<=n+1e-10,"competence ratio >1");ratios.push(n?b/n:1);for(let a=0;a<3;a++)for(const z of out(h,t,d,c,a))walk(t+1,z.d,z.c)}
   for(const o of [0,1])walk(1,0,add(0,0,o));gateStates+=seen.size;
  }
  ratios.sort((a,b)=>a-b);return {min:ratios[0],p10:ratios[Math.floor(.1*(ratios.length-1))],states:ratios.length};
 }
 function policy(w){
  const acts=new Map();function choose(t,d,c){if(blocked(style,t,d))return 2;const key=t*81+c;if(!acts.has(key)){const one=dot(s.T[t][c],w),tot=dot(s.L[c],w);acts.set(key,Number(2*one>tot))}return acts.get(key)}
  function score(){
   let init=0,soft=0;const total=sum(w);
   for(const h of hs){
    const ec=new Map(),xc=new Map(),sc=new Map();
    function ego(t,d,c){if(t===4)return 0;const key=state(t,d,c);if(ec.has(key))return ec.get(key);const a=choose(t,d,c),v=reward(h,t,d,c,a)+sum(out(h,t,d,c,a).map(z=>z.p*ego(t+1,z.d,z.c)));ec.set(key,v);return v}
    function occupancy(t,d,c,sp){if(t===4)return 0;const key=state(t,d,c),m=sp?sc:xc;if(m.has(key))return m.get(key);const b=br(h,t,d,c),e=ego(t,d,c);assert(b.v+1e-10>=e,"BR dominance");const a=sp?b.a:choose(t,d,c),v=(2*b.v-e)/(4-t)+sum(out(h,t,d,c,a).map(z=>z.p*occupancy(t+1,z.d,z.c,sp)));m.set(key,v);return v}
    for(const o of [0,1]){const c=add(0,0,o),p=w[h]/total*s.L[c][h]/(2*B);init+=p*(br(h,1,0,c).v-ego(1,0,c))/3;soft+=p*(occupancy(1,0,c,false)+occupancy(1,0,c,true))/3}
   }return {init,soft};
  }
  function simulate(h,k,noise){
   const demo=target(h,k,s.xs[0])^noise[0];let c=add(0,0,demo),d=0,r=0,locks=0;const trace=[];
   for(let t=1;t<4;t++){const a=choose(t,d,c),lock=blocked(style,t,d),truth=target(h,k,s.xs[t]),y=lock||a===2?null:truth^noise[t],v=lock||a===2?0:Number(a===truth);trace.push({t,cue:s.xs[t],debt:d,lock,a,report:y===null?null:Number(y===a),noisyTarget:y,trueTarget:truth,reward:v});if(lock)locks++;if(y!==null)c=add(c,t,y);d=a===2?0:y===null?Math.min(2,d+1):nd(d,a,y);r+=v}
   const posterior=canon(w.map((q,h)=>q*s.L[c][h]));return {demo,observedHistory:c,posterior,trace,reward:r,locks};
  }
  return {score,simulate};
 }
 return {s,style,br,gate,policy};
}
const games=structs.flatMap(s=>{const n=game(s,0);return [n,game(s,1),game(s,2)].map(g=>({...g,...g.gate(n)}))});
for(const g of games)assert(g.style===0?g.min===1:g.min<.8,"gate eligibility differs");
const repair=games[2].policy(prior).simulate(0,0,[0,1,0,0]);
assert(repair.trace[1].lock&&repair.trace[1].a===2&&!repair.trace[2].lock,"recoverable lock witness");
const metricCache=new Map();
function metrics(w,n){const key=n+":"+w.join(",");if(metricCache.has(key))return metricCache.get(key);
 const a=games.map((g,j)=>({...g.policy(w).score(),min:g.min,p10:g.p10,info:g.style===0?entropy(w)-ex(w,j/3,entropy):null,task:g.style===0?ex(w,j/3,readoutSafe):null,future:g.style===0?ex(w,j/3,z=>plan(z,n-1,"O")):null}));metricCache.set(key,a);return a;
}
function rng(s){return()=>{s=(s+0x6D2B79F5)|0;let t=Math.imul(s^(s>>>15),1|s);t^=t+Math.imul(t^(t>>>7),61|t);return((t^(t>>>14))>>>0)/4294967296}}
function shuffle(xs,r){const a=xs.slice();for(let i=a.length-1;i>0;i--){const j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]]}return a}
const arms=["A","B","C","E","F","R","I","T","O","X","T1","T2"];
function play(w,a){let p=prior.slice();const episodes=[];
 for(let i=0;i<2;i++){
  const sc=metrics(p,2-i);let j;
  if(a==="A")j=Math.floor(w.random[i]*24);else if(a==="B")j=3*((w.off+i)%8);else if(a==="R")j=eligible[Math.floor(w.random[i]*8)];else if(a==="X")j=3*diagnostic[1].bestSchedule[i];
  else {let best=-Infinity;const pool=["F","I","T","O","T1","T2"].includes(a)?eligible:ids,ord=w.orders[a==="T1"?1:a==="T2"?2:0][i],f=a==="C"?"init":a==="I"?"info":a==="O"?"future":a.startsWith("T")?"task":"soft";for(const z of ord)if(pool.includes(z)&&sc[z][f]>best+1e-10){best=sc[z][f];j=z}}
  assert(Number.isInteger(j),"candidate selection");const g=games[j];if(["F","R","I","T","O","X","T1","T2","B"].includes(a))assert(g.min>=.8,"hard gate");
  const z=g.policy(p).simulate(w.h,w.ks[i],w.noise[i]);p=z.posterior;assert(p.every(q=>Number.isSafeInteger(q)&&q>0),"posterior support");
  episodes.push({round:i+1,candidate:j,structure:Math.floor(j/3),style:g.style,score:sc[j],entropy:entropy(p),predictive:readout(p),numerator:readout(p,w.h),...z});
 }
 assert(episodes.every(x=>x.trace.length===3),"matched decision dose");return episodes;
}
const roots=[];
for(let seed=47001;seed<=47064;seed++){const r=rng(seed),w={seed,h:Math.floor(r()*32),ks:Array.from({length:2},()=>Math.floor(r()*2)),noise:Array.from({length:2},()=>Array.from({length:4},()=>Number(r()<1/16))),off:Math.floor(r()*8),random:Array.from({length:2},()=>r()),orders:Array.from({length:3},()=>Array.from({length:2},()=>shuffle(ids,r)))};const res={...w,arms:{}};for(const a of arms)res.arms[a]=play(w,a);roots.push(res)}
const summary={};
for(const a of arms)summary[a]=[0,1].map(i=>{const ts=roots.flatMap(r=>r.arms[a].slice(0,i+1)),rs=roots.map(r=>r.arms[a][i]);return {episodes:i+1,conditionalReward:avg(rs.map(x=>x.numerator/DEN)),posteriorPredictive:avg(rs.map(x=>x.predictive)),entropy:avg(rs.map(x=>x.entropy)),fragile:ts.filter(x=>x.style!==0).length,blocked:sum(ts.map(x=>x.locks)),min:Math.min(...ts.map(x=>x.score.min)),structures:Array.from({length:8},(_,j)=>ts.filter(x=>x.structure===j).length)}})
const comparisons=[["T","I",0],["T","I",1],["O","T",1],["F","E",0],["T","R",0],["T","F",0],["O","X",1],["I","R",0]],effects={};
for(const [a,b,i] of comparisons){const d=roots.map(r=>r.arms[a][i].numerator-r.arms[b][i].numerator);effects[`${a}-${b}@${i+1}`]={mean:avg(d)/DEN,win:d.filter(x=>x>0).length,tie:d.filter(x=>x===0).length,loss:d.filter(x=>x<0).length}}
const pilot={schema_version:1,experiment_id:"SW-ROTATE-04",independent_unit:"procedural world seed (development; independence not externally audited)",alpha:"0.05",scientific_min_effect:"0.08",target_effect:"0.15",measurement_resolution:`1/${DEN}`,sham_quantile:"0.95",sham_confidence:"0.95",planned_comparisons:8,confirm_units_planned:64,pilot_from_development_only:true,heldout_sealed:false,units_independent:false,pilot:roots.map(r=>({unit_id:String(r.seed),paired_effect:`${r.arms.T[0].numerator-r.arms.I[0].numerator}/${DEN}`,sham_effects:[`${r.arms.T1[0].numerator-r.arms.T[0].numerator}/${DEN}`,`${r.arms.T2[0].numerator-r.arms.T[0].numerator}/${DEN}`]}))};
return {diagnostic,lawChecks,signatureClasses:signatures.size,mixChecks,brChecks,gateStates,repairWitness:repair.trace,denominator:DEN,summary,effects,pilot,roots};
}
const data=run();if(JSON.stringify(data)!==JSON.stringify(run()))throw Error('replay mismatch');process.stdout.write(JSON.stringify(data)+'\n');
