// NAN-THETA-04 exposed-receipt audit. Node >=18: node audit.mjs PAIRED.json ROUTER.json
function assert(x,msg){if(!x)throw Error(msg)}

function mean(a){assert(a.length,"empty mean");return a.reduce((x,y)=>x+y,0)/a.length}

function exactSign(w,l){let n=w+l,k=Math.min(w,l),t=2**(-n),s=t;for(let i=1;i<=k;i++){t*= (n-i+1)/i;s+=t}return Math.min(1,2*s)}

function index(rows){const out=new Map();for(const r of rows){assert(typeof r.correct==="boolean"&&r.id&&r.world&&r.family,"invalid record");assert(!out.has(r.id),"duplicate id");out.set(r.id,r)}return out}

function paired(ref,cand){let a=index(ref),b=index(cand),groups=new Map(),win=0,loss=0;assert(a.size&&a.size===b.size,"different sizes");for(const [id,r] of a){const q=b.get(id);assert(q&&r.world===q.world&&r.family===q.family&&r.gold===q.gold,"pair mismatch");const d=Number(q.correct)-Number(r.correct);win+=d>0;loss+=d<0;if(!groups.has(r.world))groups.set(r.world,{family:r.family,ds:[]});const g=groups.get(r.world);assert(g.family===r.family,"world crosses family");g.ds.push(d)}return {n_cases:a.size,n_worlds:groups.size,ref_correct:ref.filter(x=>x.correct).length,cand_correct:cand.filter(x=>x.correct).length,recoveries:win,regressions:loss,delta_pp:100*(win-loss)/a.size,worlds:Object.fromEntries([...groups].map(([k,g])=>[k,{family:g.family,delta:mean(g.ds)}]))}}

function summarizeWorlds(worlds){const es=Object.values(worlds).map(r=>r.delta),w=es.filter(x=>x>0).length,l=es.filter(x=>x<0).length;return {n_worlds:es.length,mean_pp:100*mean(es),positive:w,negative:l,tied:es.length-w-l,sign_p_two_sided:exactSign(w,l)}}

function combineSeeds(pairs){assert(pairs.length,"no seeds");const first=pairs[0].worlds;for(const p of pairs)assert(Object.keys(p.worlds).length===Object.keys(first).length,"unequal world counts");const worlds=Object.fromEntries(Object.entries(first).map(([k,v])=>[k,{family:v.family,delta:mean(pairs.map(p=>{assert(p.worlds[k]?.family===v.family,"seed world mismatch");return p.worlds[k].delta}))}]));return summarizeWorlds(worlds)}

function zeroErrorUpper(n,alpha=.05){assert(Number.isInteger(n)&&n>0&&alpha>0&&alpha<1,"invalid binomial inputs");return 1-alpha**(1/n)}

function interaction(p11,p10,p01,p00){assert([p11,p10,p01,p00].every(x=>Number.isFinite(x)&&x>=0&&x<=1),"invalid probability");return p11-p10-p01+p00}

function audit(j,r){const a=j.phase_a_conditions,logic=x=>x.filter(y=>y.family!=="clean_arith_retention"),acc=x=>mean(x.map(y=>Number(y.correct)));const p11=acc(logic(a.full_v2_routed)),p10=acc(logic(a.no_loop1_adapters)),p01=acc(logic(a.no_loop0_adapters)),pbase=acc(logic(a.base_unmodified));const phaseA={n:logic(a.full_v2_routed).length,full_vs_base:paired(logic(a.base_unmodified),logic(a.full_v2_routed)),remove_loop0:paired(logic(a.full_v2_routed),logic(a.no_loop0_adapters)),remove_loop1:paired(logic(a.full_v2_routed),logic(a.no_loop1_adapters)),factorial:{p11,p10,p01,pbase,missing:"both adapters off; same bridge/gates/router",reported_base_substitution_pp:100*interaction(p11,p10,p01,pbase),interaction_bounds_pp:[100*interaction(p11,p10,p01,0),100*interaction(p11,p10,p01,1)],p00_needed_for_positive:p10+p01-p11}};
for(const k of ["full_vs_base","remove_loop0","remove_loop1"]){const v=phaseA[k];v.world_summary=summarizeWorlds(v.worlds);delete v.worlds}
const base=Object.values(j.phase_b_base).flat(),families=Object.keys(j.phase_b_base).sort(),seeds=["30391","30491"];const rows=(arm,seed,mode)=>families.flatMap(f=>j.phase_b_runs[arm+"__"+f+"__s"+seed][mode]);const phaseB={};for(const mode of ["direct","routed_itt"]){phaseB[mode]={};for(const [x,y] of [["I_grad_fixed","BASE"],["I_grad_fixed","A"],["I_grad_fixed","E"],["I_geom","I_grad_fixed"],["A","E"]]){const ps=seeds.map(s=>paired(y==="BASE"?base:rows(y,s,mode),rows(x,s,mode)));phaseB[mode][x+"_minus_"+y]={per_seed:ps.map(({worlds,...rest})=>({...rest,world_summary:summarizeWorlds(worlds)})),seed_average_world_summary:combineSeeds(ps)}}}
const m=r.suites.mixed_regime,routePairs={};for(const k of ["paired_seq_vs_routed_single","paired_seq_vs_base"]){const t=m[k];routePairs[k]={...t,exact_mcnemar_p:exactSign(t.recoveries,t.regressions)}}
for(const name of ["dev_fresh_paraphrase","novel_template"]){const t=r.suites[name].paired_oracle_vs_routed;routePairs[name+"_oracle_minus_router"]={...t,exact_mcnemar_p:exactSign(t.recoveries,t.regressions)}}
return {evidence_tier:"selection_exposed_receipt_audit_only",phaseA,phaseB,routing:{comparisons:routePairs,ood_zero_errors_n:32,ood_one_sided_95pct_upper:zeroErrorUpper(32),zero_error_worlds_for_5pct_upper:Math.ceil(Math.log(.05)/Math.log(.95)),zero_error_worlds_for_3pct_upper:Math.ceil(Math.log(.05)/Math.log(.97)),caveat:"mixed sequential execution uses stage family/prompt metadata, not a learned planner; additional calls are unbudgeted against single-shot"}}
}

function selftest(){let n=0;const test=(name,f)=>{f();n++};const near=(a,b)=>assert(Math.abs(a-b)<1e-10,`${a} != ${b}`);const fail=f=>{let threw=false;try{f()}catch{threw=true}assert(threw,"expected rejection")};const r={id:"a",world:"w",family:"f",gold:"y",correct:false};test("sign",()=>{near(exactSign(9,5),.4239501953125);near(exactSign(0,0),1)});test("zero errors",()=>{near(zeroErrorUpper(1),.95);assert(zeroErrorUpper(59)<.05,"59 bound")});test("factorial",()=>near(interaction(.575,.3875,.45,.41875),.15625));test("pair",()=>{let p=paired([r],[{...r,correct:true}]);assert(p.recoveries===1&&p.n_worlds===1,"wrong recovery");near(p.delta_pp,100)});test("reject duplicate",()=>fail(()=>paired([r,r],[r,r])));test("reject provenance",()=>fail(()=>paired([r],[{...r,gold:"z"}])));test("seed averaging",()=>{let a=paired([r],[{...r,correct:true}]),b=paired([r],[r]);near(combineSeeds([a,b]).mean_pp,50);assert(combineSeeds([a,b]).n_worlds===1,"inflated n")});return n}

import {readFileSync} from 'node:fs';
const n=selftest();
if(process.argv[2]==='--test'){console.log(`${n} tests passed`)}else{
if(process.argv.length!==4)throw Error('usage: node audit.mjs PAIRED.json ROUTER.json');
console.log(JSON.stringify(audit(JSON.parse(readFileSync(process.argv[2],'utf8')),JSON.parse(readFileSync(process.argv[3],'utf8'))),null,2));}
