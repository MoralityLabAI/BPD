// SW-ROTATE-03 CPU finite-game pilot. Node.js standard library.
function run(){
"use strict";
const assert=(x,m)=>{if(!x)throw Error(m)}, avg=x=>x.reduce((a,b)=>a+b,0)/x.length;
const parity=x=>{let n=0;while(x){x&=x-1;n^=1}return n};
const pop=new Uint8Array(65536);for(let x=1;x<65536;x++)pop[x]=pop[x>>1]+(x&1);
const bits=m=>{const a=[];for(let z=0;z<16;z++)if(m&(1<<z))a.push(z);return a};
const mask=Array.from({length:4},(_,t)=>[0,1].map(y=>Array.from({length:16},(_,z)=>((z>>t)&1)===y?1<<z:0).reduce((a,b)=>a|b,0)));
const seq=(d,kind)=>kind===0?[d,d,d^1,d^2]:kind===1?[d,d^4,d^1,d^2]:[d,d^4,d^3,d^7];
const train=Array.from({length:16},(_,i)=>seq(i%8,i>>3)),test=Array.from({length:8},(_,d)=>seq(d,2));
assert(test.every(x=>train.every(y=>String(x)!==String(y))),"ordered train-test overlap");
const vector=(r,k,xs)=>xs.reduce((m,x,t)=>m|((((r>>x)&1)^parity(k&(x&3)))<<t),0);
function rows(xs,obs=15){const s=new Set();for(let b=0;b<16;b++){if(b&~obs)continue;let f=0,r=0;for(let t=0;t<4;t++)if(b&(1<<t)){f^=xs[t]&3;r^=1<<xs[t]}if(!f)s.add(r)}return [...s].sort((a,b)=>a-b)}
function join(a,b){return [...new Set(a.flatMap(x=>b.map(y=>x^y)))].sort((a,b)=>a-b)}
const rrows=train.map(x=>rows(x)),all=rrows.reduce(join,[0]),rank=s=>Math.log2(s.length);
const key=s=>s.join(",");
const valCache=new Map(),predRows=test.flatMap(xs=>[1,2,3].map(t=>Array.from({length:1<<t},(_,b)=>{let f=xs[t]&3,r=1<<xs[t];for(let j=0;j<t;j++)if(b&(1<<j)){f^=xs[j]&3;r^=1<<xs[j]}return f?null:r}).filter(x=>x!==null)));
function value(s){const k=key(s);if(!valCache.has(k))valCache.set(k,(24+predRows.filter(a=>a.some(x=>s.includes(x))).length)/48);return valCache.get(k)}
const transCache=new Map();
function next(s){const k=key(s);if(!transCache.has(k))transCache.set(k,rrows.map(r=>join(s,r)));return transCache.get(k)}
const dp=[new Map(),new Map(),new Map()];
function plan(s,n,mode=0){if(!n)return value(s);const k=n+":"+key(s),c=dp[mode];if(c.has(k))return c.get(k);let a=next(s);if(mode===2){const m=Math.max(...a.map(x=>x.length));a=a.filter(x=>x.length===m)}const vs=a.map(x=>plan(x,n-1,mode)),v=mode===0?Math.max(...vs):avg(vs);c.set(k,v);return v}
const signature=(r,xs)=>[0,1,2,3].map(k=>vector(r,k,xs)).sort((a,b)=>a-b).join(",");
const classes=new Map();let signatureChecks=0;
for(let r=0;r<256;r++){const sig=train.map(x=>signature(r,x)).join(";");if(!classes.has(sig))classes.set(sig,[]);classes.get(sig).push(r)}
for(const c of classes.values())for(const r of c)for(const rr of c)for(const xs of test){assert(signature(r,xs)===signature(rr,xs),"heldout signature counterexample");signatureChecks++}
assert(classes.size===64&&[...classes.values()].every(x=>x.length===4)&&rank(all)===6,"rank/signature certificate");
const budget=[1,2,3,4].map(n=>{const fixed=avg(Array.from({length:8},(_,off)=>{let s=[0];for(let i=0;i<n;i++)s=join(s,rrows[(i%2?8:0)+(off^i)]);return value(s)}));return {episodes:n,optimal:plan([0],n),fixed,eligibleRandom:plan([0],n,1),rankGreedy:plan([0],n,2),gap:plan([0],n)-Math.max(fixed,plan([0],n,1))}});
assert(budget[2].optimal===value(all)&&budget[2].gap>=.08&&budget.slice(0,2).every(b=>b.optimal<value(all)||b.gap<.08),"budget diagnostic");
const blocked=(st,t,d)=>st===1?d===2:st===2?t>=2&&d>=1:false;
const debtNext=(d,a,y)=>a===2?0:y?Math.max(0,d-1):Math.min(2,d+1);
function structure(xs){
 const zmap=Array.from({length:256},(_,r)=>Array.from({length:4},(_,k)=>vector(r,k,xs)));
 const coset=Array(16).fill(0);for(const z of zmap){const m=z.reduce((s,v)=>s|(1<<v),0);for(const v of z){assert(!coset[v]||coset[v]===m,"coset mismatch");coset[v]=m}}
 function distribution(rs){let m=0;const counts=Array(16).fill(0);for(const r of rs)for(const z of zmap[r]){m|=1<<z;counts[z]++}assert(bits(m).every(z=>counts[z]===4*rs.length/pop[m]),"nonuniform predictive law");return m}
 return{xs,zmap,coset,distribution};
}
let oracleChecks=0,reachable=0;
function game(str,style){
 const brMemo=new Map(),egoMemo=new Map(),stKey=(t,d,m)=>(t*3+d)*65536+m;
 function outs(t,d,m,a,st=style){if(a===2||blocked(st,t,d))return[{y:0,d:debtNext(d,a,0),m,p:1}];const out=[];for(let y=0;y<2;y++){const mm=m&mask[t][y?a:1-a];if(mm)out.push({y,d:debtNext(d,a,y),m:mm,p:pop[mm]/pop[m]})}return out}
 function br(t,d,m){if(t===4)return{v:0,a:0};const k=stKey(t,d,m);if(brMemo.has(k))return brMemo.get(k);let v=-1,a=0;for(let j=0;j<3;j++){const q=outs(t,d,m,j).reduce((s,o)=>s+o.p*(o.y+br(t+1,o.d,o.m).v),0);if(q>v+1e-12){v=q;a=j}}const res={v,a};brMemo.set(k,res);return res}
 function brute(t,d,vs){if(t===4)return 0;let best=-1;for(let a=0;a<3;a++){const groups=[[],[]];for(const z of vs){const y=a===2||blocked(style,t,d)?0:Number(((z>>t)&1)===a);groups[y].push(z)}let q=0;for(let y=0;y<2;y++)if(groups[y].length)q+=groups[y].length/vs.length*(y+brute(t+1,debtNext(d,a,y),groups[y]));best=Math.max(best,q)}return best}
 function choose(t,d,l){return blocked(style,t,d)?2:Number(pop[l&mask[t][1]]>pop[l&mask[t][0]])}
 function update(t,d,l,a,y){return a===2||blocked(style,t,d)?l:l&mask[t][y?a:1-a]}
 function ego(t,d,m,l){if(t===4)return 0;const k=stKey(t,d,m)*65536+l;if(egoMemo.has(k))return egoMemo.get(k);const a=choose(t,d,l),v=outs(t,d,m,a).reduce((s,o)=>{const ll=update(t,d,l,a,o.y);assert(ll&&!(o.m&~ll),"posterior lost true support");return s+o.p*(o.y+ego(t+1,o.d,o.m,ll))},0);egoMemo.set(k,v);return v}
 function simulate(z,l0,sp=false,metrics=false,detail=false){
  const demo=z&1;let m=str.coset[z]&mask[0][demo],l=l0&mask[0][demo],d=0,total=0,locks=0,observed=1,reg=0,comp=0;const trace=[];
  assert(m&&l&&!(m&~l),"invalid demonstration posterior");
  const init=metrics?(br(1,0,m).v-ego(1,0,m,l))/3:0;
  for(let t=1;t<4;t++){const b=br(t,d,m),lock=blocked(style,t,d);
   if(metrics){const e=ego(t,d,m,l);assert(b.v+1e-10>=e,"BR dominance");reg+=(b.v-e)/(4-t);comp+=b.v/(4-t)}
   const a=sp?b.a:choose(t,d,l),y=a===2||lock?0:Number(((z>>t)&1)===a);
   if(lock)locks++;if(a!==2&&!lock)observed|=1<<t;
   if(detail)trace.push({t,x:str.xs[t],d,m,l,lock,a,y});
   const o=outs(t,d,m,a).find(o=>o.y===y);assert(!!o,"invalid transition");
   l=update(t,d,l,a,y);m=o.m;d=o.d;total+=y;assert(m&&l&&!(m&~l),"post-transition support");
  }
  return{total,locks,observed,init,reg:reg/3,comp:comp/3,trace};
 }
 function gate(normal){
  const seen=new Set(),ratios=[];
  function walk(t,d,m){if(t===4)return;const k=stKey(t,d,m);if(seen.has(k))return;seen.add(k);const b=br(t,d,m).v,n=normal.br(t,d,m).v;assert(Math.abs(b-brute(t,d,bits(m)))<1e-10,"brute BR mismatch");oracleChecks++;assert(b<=n+1e-10,"relative competence");ratios.push(n?b/n:1);for(let a=0;a<3;a++)for(const o of outs(t,d,m,a))walk(t+1,o.d,o.m)}
  for(let z=0;z<16;z++)if(str.coset[z])walk(1,0,str.coset[z]&mask[0][z&1]);reachable+=seen.size;
  ratios.sort((a,b)=>a-b);return {min:ratios[0],p10:ratios[Math.floor(.1*(ratios.length-1))],states:seen.size};
 }
 return {str,style,br,simulate,gate};
}
const games=train.map(xs=>{const s=structure(xs),normal=game(s,0);return [normal,game(s,1),game(s,2)].map(g=>{const gate=g.gate(normal);assert(g.style===0?gate.min===1:gate.min<.8,"eligible set changed");return {...g,...gate}})}).flat();
const tests=test.map(xs=>game(structure(xs),0));
let posteriorChecks=0;
for(const s of [[0],rrows[8],join(rrows[9],rrows[10]),join(rrows[11],rrows[15]),all])for(const rr of [0,37,255]){
 const rs=Array.from({length:256},(_,i)=>i).filter(i=>s.every(v=>parity(v&(rr^i))===0));
 const got=avg(tests.map(g=>{const m=g.str.distribution(rs);return avg(bits(m).map(z=>g.simulate(z,m).total))/3}));
 assert(Math.abs(got-value(s))<1e-10,"posterior value vs explicit enumeration");posteriorChecks++;
}
const diagnostic={rank:rank(all),signatureClasses:classes.size,classSize:4,signatureChecks,oracleChecks,reachable,posteriorChecks,budget,knownRuleOracle:value(all),eligible:games.filter(g=>g.min>=.8).length};
function rng(s){return()=>{s=(s+0x6D2B79F5)|0;let t=Math.imul(s^(s>>>15),1|s);t^=t+Math.imul(t^(t>>>7),61|t);return((t^(t>>>14))>>>0)/4294967296}}
function shuffle(a,r){a=a.slice();for(let i=a.length-1;i>0;i--){const j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]]}return a}
const ids=games.map((_,i)=>i),eligible=ids.filter(i=>games[i].min>=.8),arms=["A","B","C","E","F","R","I","O","F1","F2"];
const scoresCache=new Map();
function scores(rs,s,n){
 const k=n+":"+rs.join(",");if(scoresCache.has(k))return scoresCache.get(k);
 const vals=games.map(g=>{
   const m=g.str.distribution(rs),zs=bits(m),xp=zs.map(z=>g.simulate(z,m,false,true)),sp=zs.map(z=>g.simulate(z,m,true,true));
   const newSpans=xp.map(x=>join(s,rows(g.str.xs,x.observed)));
   return{init:avg(xp.map(x=>x.init)),soft:avg(xp.map(x=>x.reg+x.comp))+avg(sp.map(x=>x.reg+x.comp)),info:avg(newSpans.map(x=>rank(x)-rank(s))),future:avg(newSpans.map(x=>plan(x,n-1))),min:g.min,p10:g.p10};
 });
 scoresCache.set(k,vals);return vals;
}
function play(w,a){
 let s=[0],rs=Array.from({length:256},(_,i)=>i);const trace=[];
 for(let i=0;i<3;i++){
   const sc=scores(rs,s,3-i);let idx;
   if(a==="A")idx=Math.floor(w.random[i]*ids.length);
   else if(a==="B")idx=3*((i%2?8:0)+(w.off^i));
   else if(a==="R")idx=eligible[Math.floor(w.random[i]*eligible.length)];
   else {const pool=a.startsWith("F")||a==="I"||a==="O"?eligible:ids,order=w.orders[a==="F1"?1:a==="F2"?2:0][i],f=a==="C"?"init":a==="I"?"info":a==="O"?"future":"soft";let best=-Infinity;for(const j of order)if(pool.includes(j)&&sc[j][f]>best+1e-12){idx=j;best=sc[j][f]}}
   assert(Number.isInteger(idx),"selection");const g=games[idx];if(a.startsWith("F")||["R","I","O"].includes(a))assert(g.min>=.8,"hard gate");
   const m=g.str.distribution(rs),z=g.str.zmap[w.r][w.ks[i]],x=g.simulate(z,m,false,false,true);
   const prev=rs.length;rs=rs.filter(r=>g.str.zmap[r].some(y=>((y^z)&x.observed)===0));s=join(s,rows(g.str.xs,x.observed));
   assert(rs.includes(w.r)&&rs.length===256/s.length,"posterior cardinality");
   trace.push({i,idx,structure:Math.floor(idx/3),style:g.style,k:w.ks[i],z,priorCount:prev,posteriorCount:rs.length,span:s,score:sc[idx],...x});
 }
 const totals=tests.flatMap(g=>{const m=g.str.distribution(rs);return g.str.zmap[w.r].map(z=>g.simulate(z,m).total)});
 assert(totals.length===32&&trace.length===3&&trace.every(x=>x.trace.length===3),"dose");
 return{total:totals.reduce((a,b)=>a+b,0),totals,expected:value(s),rank:rank(s),posterior:rs,trace};
}
const roots=[];
for(let seed=37001;seed<=37064;seed++){const r=rng(seed),w={seed,r:Math.floor(r()*256),ks:Array.from({length:3},()=>Math.floor(r()*4)),off:Math.floor(r()*8),random:Array.from({length:3},()=>r()),orders:Array.from({length:3},()=>Array.from({length:3},()=>shuffle(ids,r)))};const res={seed,rule:w.r,arms:{}};for(const a of arms)res.arms[a]=play(w,a);roots.push(res)}
const summary={},effects={};
for(const a of arms){const vs=roots.map(r=>r.arms[a]),ts=vs.flatMap(x=>x.trace);summary[a]={correct:vs.reduce((s,x)=>s+x.total,0),reward:avg(vs.map(x=>x.total))/96,expected:avg(vs.map(x=>x.expected)),rank:avg(vs.map(x=>x.rank)),fullRank:vs.filter(x=>x.rank===6).length,bridges:ts.filter(x=>x.structure>=8).length,fragile:ts.filter(x=>x.style!==0).length,blocked:ts.reduce((s,x)=>s+x.locks,0),min:Math.min(...ts.map(x=>x.score.min)),p10:avg(ts.map(x=>x.score.p10))}}
for(const [a,b] of [["F","E"],["F","R"],["F","B"],["F","C"],["F","A"],["I","F"],["O","I"]]){const d=roots.map(r=>r.arms[a].total-r.arms[b].total);effects[a+"-"+b]={mean:avg(d)/96,win:d.filter(x=>x>0).length,tie:d.filter(x=>x===0).length,loss:d.filter(x=>x<0).length}}
const pilot={schema_version:1,experiment_id:"SW-ROTATE-03",independent_unit:"procedural world seed (development; independence not externally audited)",alpha:"0.05",scientific_min_effect:"0.08",target_effect:"0.15",measurement_resolution:"1/96",sham_quantile:"0.95",sham_confidence:"0.95",planned_comparisons:7,confirm_units_planned:64,pilot_from_development_only:true,heldout_sealed:false,units_independent:false,pilot:roots.map(r=>({unit_id:String(r.seed),paired_effect:`${r.arms.F.total-r.arms.E.total}/96`,sham_effects:[`${r.arms.F1.total-r.arms.F.total}/96`,`${r.arms.F2.total-r.arms.F.total}/96`]}))};
return{diagnostic,summary,effects,pilot,roots};
}
const data=run();if(JSON.stringify(data)!==JSON.stringify(run()))throw Error('replay mismatch');process.stdout.write(JSON.stringify(data)+'\n');
