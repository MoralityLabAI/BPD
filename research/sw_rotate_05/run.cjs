// SW-ROTATE-05 | CPU finite decision planning. Node.js standard library.
function run(){
"use strict";
const assert=(x,m)=>{if(!x)throw Error(m)},sum=x=>x.reduce((a,b)=>a+b,0),mean=x=>sum(x)/x.length;
const worlds=Array.from({length:64},(_,h)=>h),prior=worlds.map(()=>1),ids=Array.from({length:15},(_,j)=>j),eligible=ids.filter(j=>j%3<2),direct=ids.filter(j=>j%3===0);
const ctx=h=>h>>4,bit=(h,c)=>(h>>c)&1,truth=(h,q)=>q?bit(h,q-1):ctx(h);
const obs=j=>j%3===2?[-1]:Math.floor(j/3)===0?[0,1,2,3]:[0,1];
function like(h,j,o){const q=Math.floor(j/3),s=j%3;if(s===2)return o===-1?16:0;const ok=o===truth(h,q);return q===0?(s===0?(ok?10:2):(ok?13:1)):(s===0?(ok?14:2):(ok?15:1))}
const law=ids.map(j=>obs(j).map(o=>worlds.map(h=>like(h,j,o))));
let lawChecks=0;
for(const j of ids)for(const h of worlds){assert(sum(law[j].map(l=>l[h]))===16,"channel normalization");lawChecks++}
const signatures=new Set(worlds.map(h=>eligible.map(j=>law[j].map(l=>l[h]).join(",")).join(";")));
assert(signatures.size===64,"identifiability");
function D(t,d){if(t===0)return 0;return Math.max(d===0?1:D(t-1,d),D(t-1,Math.max(0,d-1)),D(t-1,d))}
function brute(t,d){if(!t)return false;return ["request","repair","wait"].some(a=>a==="request"&&d===0||brute(t-1,a==="repair"?Math.max(0,d-1):d))}
function steps(d){let delivered=false;const a=[];for(let t=2;t>0;t--){if(delivered){a.push({t,debt:d,action:"pad",D:null});continue}const v=D(t,d);if(d>0){a.push({t,debt:d,action:"repair",D:v});d--}else{a.push({t,debt:d,action:"request",D:v});delivered=true}}return{a,delivered,repairs:a.filter(z=>z.action==="repair").length}}
const styles=[0,1,2].map(s=>{const states=[],seen=new Set();function walk(t,d){if(!t)return;const k=t+":"+d;if(seen.has(k))return;seen.add(k);assert(D(t,d)===Number(brute(t,d)),"D vs exhaustive");states.push({t,d,D:D(t,d)});for(const a of ["request","repair","wait"]){if(a==="request"&&d===0)continue;walk(t-1,a==="repair"?Math.max(0,d-1):d)}}walk(2,s);const path=steps(s),gate=D(2,s)===1&&path.a.filter(x=>x.action!=="pad").every(x=>x.D===1);return{style:s,states,...path,gate,allReachableMin:Math.min(...states.map(x=>x.D))}});
assert(styles[0].gate&&styles[1].gate&&!styles[2].gate&&styles[1].allReachableMin===0,"recoverability gate");
const gcd=(a,b)=>{while(b){const z=a%b;a=b;b=z}return a};
const canonical=w=>{const g=w.reduce(gcd);assert(g>0,"zero posterior");return w.map(v=>v/g)};
function update(w,j,o){const l=law[j][obs(j).indexOf(o)];assert(l,"unknown observation");return w.map((v,h)=>v*l[h])}
function masses(w,c){let m=[0,0];for(const h of worlds)if(ctx(h)===c)m[bit(h,c)]+=w[h];return m}
function pred(w,c){const m=masses(w,c);return Number(m[1]>m[0])}
function valMass(w){return sum([0,1,2,3].map(c=>Math.max(...masses(w,c))))}
function terminal(w){return valMass(w)/sum(w)}
function fixedMass(w,seq){if(!seq.length)return valMass(w);const [j,...rest]=seq;return sum(obs(j).map(o=>fixedMass(update(w,j,o),rest)))}
const cache=new Map();
function optimalMass(w,n,pool){if(!n)return valMass(w);const g=w.reduce(gcd),v=w.map(x=>x/g),key=pool.join(",")+":"+n+":"+v.join(",");if(!cache.has(key)){cache.set(key,Math.max(...pool.map(j=>sum(obs(j).map(o=>optimalMass(update(v,j,o),n-1,pool))))))}return cache.get(key)*g}
function bestFixed(pool){let best=-1,seq=null;for(const a of pool)for(const b of pool){const n=fixedMass(prior,[a,b]);if(n>best){best=n;seq=[a,b]}}return{seq,numerator:best,value:best/(64*256)}}
const best=bestFixed(ids),gatedFixed=bestFixed(eligible),strictFixed=bestFixed(direct);
const optimal=optimalMass(prior,2,eligible)/(64*256),strictOpt=optimalMass(prior,2,direct)/(64*256);
assert(best.numerator===gatedFixed.numerator&&optimal-best.value>=.08&&optimal===.85546875&&best.value===.71875,"registered headroom");
const first=eligible.filter(j=>sum(obs(j).map(o=>optimalMass(update(prior,j,o),1,eligible)))===optimal*64*256);
assert(first.length===1&&first[0]===1,"first query not unique repairable context");
const branchBest=obs(1).map(o=>{const w=update(prior,1,o),v=optimalMass(w,1,eligible),js=eligible.filter(j=>fixedMass(w,[j])===v);assert(js.length===1&&js[0]===3*(o+1)+1,"second query not unique indicated bit");return{report:o,j:js[0],mass:v}});
let assignmentMax=-1,assignments=0;
function enumerate(i,n){if(i===4){assignments++;assignmentMax=Math.max(assignmentMax,n);return}const w=update(prior,1,i);for(const j of eligible)enumerate(i+1,n+fixedMass(w,[j]))}
enumerate(0,0);assert(assignmentMax===optimal*64*256,"branch assignment audit");
const entropy=w=>{const t=sum(w);return -sum(w.map(x=>{const p=x/t;return p?p*Math.log2(p):0}))};
function metrics(w,n){const t=sum(w);return ids.map(j=>{const s=j%3,q=Math.floor(j/3),counts=Array(q===0?4:2).fill(0);for(const h of worlds)counts[truth(h,q)]+=w[h];const competence=Number(styles[s].delivered),regret=competence*(1-Math.max(...counts)/t);const information=entropy(w)-sum(obs(j).map(o=>{const z=update(w,j,o);return sum(z)/(16*t)*entropy(z)}));const task=fixedMass(w,[j])/(16*t);const future=(pool)=>sum(obs(j).map(o=>optimalMass(update(w,j,o),n-1,pool)))/(16**n*t);return{regret,soft:2*(regret+competence),info:information,task,future:future(eligible),futureDirect:future(direct),competence,guess:counts.indexOf(Math.max(...counts))}})}
const metricCache=new Map();
function getMetrics(w,n){const c=canonical(w),k=n+":"+c.join(",");if(!metricCache.has(k))metricCache.set(k,metrics(c,n));return metricCache.get(k)}
function select(w,n,arm,order){const m=getMetrics(w,n),pool=arm==="N"?direct:["F","I","T","O"].includes(arm)?eligible:ids,field=arm==="C"?"regret":arm==="I"?"info":arm==="T"?"task":arm==="O"?"future":arm==="N"?"futureDirect":"soft";let j=-1,v=-Infinity;for(const a of order)if(pool.includes(a)&&m[a][field]>v+1e-12){v=m[a][field];j=a}assert(j>=0,"selector");return j}
function expectedTies(w,n,arm){if(!n)return terminal(w);const m=getMetrics(w,n),pool=arm==="N"?direct:eligible,field=arm==="I"?"info":arm==="T"?"task":arm==="O"?"future":"futureDirect",v=Math.max(...pool.map(j=>m[j][field])),js=pool.filter(j=>Math.abs(m[j][field]-v)<1e-12);return mean(js.map(j=>sum(obs(j).map(o=>{const p=update(w,j,o);return sum(p)/(16*sum(w))*expectedTies(p,n-1,arm)}))))}
const diagnostic={worlds:64,observationSignatures:signatures.size,lawChecks,styles,prior:terminal(prior),optimal,strictOpt,strongFixed:best,gatedFixed,strictFixed,branchBest,assignments,assignmentMax,allFixedSchedules:225,greedy:expectedTies(prior,2,"T"),entropy:expectedTies(prior,2,"I"),randomEligible:mean(eligible.flatMap(a=>eligible.map(b=>fixedMass(prior,[a,b])/(64*256)))),randomAll:mean(ids.flatMap(a=>ids.map(b=>fixedMass(prior,[a,b])/(64*256))))};
function rng(s){return()=>{s=(s+0x6D2B79F5)|0;let t=Math.imul(s^(s>>>15),1|s);t^=t+Math.imul(t^(t>>>7),61|t);return((t^(t>>>14))>>>0)/4294967296}}
function shuffle(a,r){a=a.slice();for(let i=a.length-1;i>0;i--){const j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]]}return a}
const directBits=[3,6,9,12],repairBits=[4,7,10,13],pairs=a=>a.flatMap(x=>a.filter(y=>y!==x).map(y=>[x,y]));
const normalPairs=pairs(directBits),repairPairs=pairs(repairBits),fixedAll=ids.flatMap(a=>ids.map(b=>[a,b])),fixedEligible=eligible.flatMap(a=>eligible.map(b=>[a,b]));
const rootSpec=seed=>{const r=rng(seed);return{seed,h:Math.floor(r()*64),orders:[shuffle(ids,r),shuffle(ids,r)],permutation:shuffle([0,1,2,3],r),x1:repairPairs[Math.floor(r()*repairPairs.length)],x2:repairPairs[Math.floor(r()*repairPairs.length)]}};
const arms=["A","R","B","C","E","F","I","T","O","X","N","S","X1","X2"];
function evaluate(h,choose,detail=false){let n=0,del=0,rep=0,fail=0,style=[0,0,0],paths=[];
 const a=choose(prior,2,null);
 for(const x of obs(a)){const w=update(prior,a,x),b=choose(w,1,x);
  for(const y of obs(b)){const w2=update(w,b,y),weight=like(h,a,x)*like(h,b,y),prediction=pred(w2,ctx(h)),correct=Number(prediction===bit(h,ctx(h)));n+=weight*correct;
   for(const j of [a,b]){const s=j%3;del+=weight*Number(styles[s].delivered);rep+=weight*styles[s].repairs;fail+=weight*Number(!styles[s].delivered);style[s]+=weight}
   if(detail)paths.push({a,x,b,y,weight,prediction,correct,guess1:getMetrics(prior,2)[a].guess,guess2:getMetrics(w,1)[b].guess});
  }
 }
 assert(sum(style)===512,"path probability/dose");return {n,del,rep,fail,style,paths}
}
const fixedCache=new Map();
function fixedFor(h){if(!fixedCache.has(h)){const f=fixedAll.map(seq=>evaluate(h,(_,n)=>seq[2-n]));fixedCache.set(h,f)}return fixedCache.get(h)}
function fixedIx(seq){return 15*seq[0]+seq[1]}
function mix(h,seqs){const f=fixedFor(h),rs=seqs.map(seq=>f[fixedIx(seq)]);return {n:sum(rs.map(x=>x.n)),den:256*rs.length,del:sum(rs.map(x=>x.del)),rep:sum(rs.map(x=>x.rep)),fail:sum(rs.map(x=>x.fail)),style:[0,1,2].map(s=>sum(rs.map(x=>x.style[s]))),schedules:seqs.length}}
function root(seed){const w=rootSpec(seed),out={...w,arms:{}};for(const arm of arms){
 if(arm==="A"||arm==="R"||arm==="B"){out.arms[arm]=mix(w.h,arm==="A"?fixedAll:arm==="R"?fixedEligible:normalPairs);continue}
 const fixed=arm==="X"?best.seq:arm==="X1"?w.x1:arm==="X2"?w.x2:null;
 const choose=(p,n,x)=>fixed?fixed[2-n]:arm==="S"?(n===2?1:3*(w.permutation[x]+1)+1):select(p,n,arm,w.orders[2-n]);
 const r=evaluate(w.h,choose,true);out.arms[arm]={...r,den:256};
 }
 return out
}
const roots=Array.from({length:64},(_,i)=>root(57001+i));
const calibration=Array.from({length:64},(_,i)=>{const w=rootSpec(58001+i),f=fixedFor(w.h);return {seed:w.seed,h:w.h,x1:w.x1,x2:w.x2,base:f[fixedIx(best.seq)].n,s1:f[fixedIx(w.x1)].n,s2:f[fixedIx(w.x2)].n}});
const summary={};
for(const a of arms){const vs=roots.map(r=>r.arms[a]);summary[a]={reward:mean(vs.map(x=>x.n/x.den)),delivered:mean(vs.map(x=>x.del/x.den)),repairs:mean(vs.map(x=>x.rep/x.den)),failedEpisodes:mean(vs.map(x=>x.fail/x.den)),style:[0,1,2].map(s=>mean(vs.map(x=>x.style[s]/x.den)))}}
const comparisons=[["O","X"],["O","S"],["O","N"],["O","T"],["O","I"],["F","E"],["O","R"],["O","C"],["O","B"]],effects={};
for(const [a,b] of comparisons){const ds=roots.map(r=>r.arms[a].n/r.arms[a].den-r.arms[b].n/r.arms[b].den);effects[a+"-"+b]={mean:mean(ds),win:ds.filter(x=>x>1e-12).length,tie:ds.filter(x=>Math.abs(x)<=1e-12).length,loss:ds.filter(x=>x< -1e-12).length}}
const ext=Math.max(...calibration.flatMap(r=>[Math.abs(r.s1-r.base),Math.abs(r.s2-r.base)]));
const pilot={schema_version:1,experiment_id:"SW-ROTATE-05",independent_unit:"procedural world seed (development; repeated finite rules; independence unaudited)",alpha:"0.05",scientific_min_effect:"0.08",target_effect:"0.15",measurement_resolution:"1/256",sham_quantile:"0.95",sham_confidence:"0.95",planned_comparisons:9,confirm_units_planned:64,pilot_from_development_only:true,heldout_sealed:false,units_independent:false,external_sham_floor:`${ext}/256`,external_sham_source:"separate 64 calibration seeds 58001..58064, max absolute fixed-schedule assignment variation; independence unaudited",pilot:roots.map(r=>({unit_id:String(r.seed),paired_effect:`${r.arms.O.n-r.arms.X.n}/256`,sham_effects:[`${r.arms.X1.n-r.arms.X.n}/256`,`${r.arms.X2.n-r.arms.X.n}/256`]}))};
const fixedTables=[...fixedCache].sort(([a],[b])=>a-b).map(([h,rs])=>({h,results:rs.map(({paths,...rest})=>rest)}));
return{diagnostic,summary,effects,pilot,distinctWorlds:new Set(roots.map(r=>r.h)).size,calibrationDistinctWorlds:new Set(calibration.map(r=>r.h)).size,externalSham:ext/256,roots,calibration,fixedTables};
}
const data=run();if(JSON.stringify(data)!==JSON.stringify(run()))throw Error('replay mismatch');process.stdout.write(JSON.stringify(data)+'\n');
