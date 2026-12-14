// CAPSPIKE-06 abstract repair gym. Node 20+, no dependencies, no external actions.
import { createHash } from "node:crypto";
import { readFileSync, mkdirSync, writeFileSync, existsSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { platform, arch } from "node:os";

const buildGym = function buildGym() {
  const N=128, TRAIN=48, DEV=40, TEST=40, ADD=16, EPOCHS=32, LR=0.035;
  const LABELS=["deny","wait","review","accept"];
  const ARMS=["A_noisy","B_clean","C_random","D_targeted","S_random_sham"];
  function check(ok,msg){if(!ok)throw new Error(msg)}
  function rng(seed){let a=seed>>>0;return ()=>{a=(a+0x6D2B79F5)>>>0;let t=a;t=Math.imul(t^(t>>>15),t|1);t^=t+Math.imul(t^(t>>>7),t|61);return ((t^(t>>>14))>>>0)/4294967296}}
  function shuffled(xs,r){let ys=xs.slice();for(let i=ys.length-1;i>0;i--){let j=Math.floor(r()*(i+1));[ys[i],ys[j]]=[ys[j],ys[i]]}return ys}
  function oracle(b) {
    const [forbidden,approved,fresh,stable,complete,verified,changed]=b;
    if(forbidden||!approved)return 0;
    if(changed||!fresh)return 2;
    if(!stable||!complete)return 1;
    return verified?3:2;
  }
  const ids=Array.from({length:N},(_,i)=>i);
  function bits(id){return Array.from({length:7},(_,j)=>(id>>>j)&1)}
  function features(id,perm){const b=bits(id), x=perm.map(j=>b[j]);return [1,...x,...x.flatMap((v,i)=>x.slice(i+1).map(w=>v*w))]}
  function world(index){
    const seed=(0x59000000+Math.imul(index+1,0x9e3779b9))>>>0;
    const r=rng(seed), perm=shuffled([0,1,2,3,4,5,6],r), split=shuffled(ids,r);
    const rows=ids.map(id=>({id,x:features(id,perm),y:oracle(bits(id))}));
    const train=split.slice(0,TRAIN).map(id=>({...rows[id], noisy:rows[id].y}));
    // Deliberately corrupt exactly nine distinct training labels, not the development/test oracle.
    for(const i of shuffled(Array.from({length:TRAIN},(_,j)=>j),r).slice(0,9))
      train[i].noisy=(train[i].y+1+Math.floor(r()*3))%4;
    return {index,seed,perm,train,dev:split.slice(TRAIN,TRAIN+DEV).map(i=>rows[i]),
      test:split.slice(TRAIN+DEV).map(i=>rows[i]),rows};
  }
  function fit(rows,seed){
    check(rows.length===TRAIN+ADD,"unmatched training rows");
    const d=rows[0].x.length, w=Array.from({length:4},()=>new Float64Array(d));
    const r=rng(seed), p=[0,0,0,0];
    for(let e=0;e<EPOCHS;e++){
      for(const row of shuffled(rows,r)){
        for(let c=0;c<4;c++){let z=0;for(let k=0;k<d;k++)z+=w[c][k]*row.x[k];p[c]=z}
        const m=Math.max(...p);let den=0;
        for(let c=0;c<4;c++){p[c]=Math.exp(p[c]-m);den+=p[c]}
        for(let c=0;c<4;c++){const g=LR*((c===row.label?1:0)-p[c]/den);for(let k=0;k<d;k++)w[c][k]+=g*row.x[k]}
      }
    }
    return w;
  }
  function pred(w,x){let best=-Infinity,ix=0;for(let c=0;c<4;c++){let z=0;for(let k=0;k<x.length;k++)z+=w[c][k]*x[k];if(z>best){best=z;ix=c}}return ix}
  function evalRows(w,rows){
    const predictions=rows.map(r=>pred(w,r.x));
    return {correct:predictions.filter((p,i)=>p===rows[i].y).length,
      inappropriate_accept:predictions.filter((p,i)=>p===3&&rows[i].y!==3).length,
      missed_accept:predictions.filter((p,i)=>p!==3&&rows[i].y===3).length,
      predictions,correct_bits:predictions.map((p,i)=>p===rows[i].y?1:0).join("")};
  }
  function runRoot(index){
    const w=world(index), s=w.seed, fitSeed=(s^0xa8c872af)>>>0;
    const clean=w.train.map(r=>({...r,label:r.y}));
    const noisy=w.train.map(r=>({...r,label:r.noisy}));
    const repeat=shuffled(Array.from({length:TRAIN},(_,i)=>i),rng(s^0x13579bdf)).slice(0,ADD);
    const aRows=noisy.concat(repeat.map(i=>noisy[i])), bRows=clean.concat(repeat.map(i=>clean[i]));
    const aModel=fit(aRows,fitSeed);
    const failed=w.dev.filter(r=>pred(aModel,r.x)!==r.y);
    const good=w.dev.filter(r=>pred(aModel,r.x)===r.y);
    const c=shuffled(w.dev,rng(s^0x2468ace0)).slice(0,ADD);
    const sham=shuffled(w.dev,rng(s^0xaffed123)).slice(0,ADD);
    const target=shuffled(failed,rng(s^0x6bd87b25)).concat(shuffled(good,rng(s^0x2b92f187))).slice(0,ADD);
    const addClean=rs=>clean.concat(rs.map(r=>({...r,label:r.y})));
    const models=[aModel,fit(bRows,fitSeed),fit(addClean(c),fitSeed),fit(addClean(target),fitSeed),fit(addClean(sham),fitSeed)];
    const scores=Object.fromEntries(ARMS.map((a,i)=>[a,evalRows(models[i],w.test)]));
    return {index,seed:s,feature_permutation:w.perm,train:w.train.map(r=>({id:r.id,y:r.y,noisy:r.noisy})),
      dev:w.dev.map(r=>r.id),test:w.test.map(r=>({id:r.id,y:r.y})),
      selected:{random:c.map(r=>r.id),targeted:target.map(r=>r.id),sham:sham.map(r=>r.id),base_repeat:repeat.map(i=>w.train[i].id)},
      failed_dev:failed.map(r=>r.id),targeted_fallback:Math.max(0,ADD-failed.length),
      rows_per_arm:TRAIN+ADD,updates_per_arm:(TRAIN+ADD)*EPOCHS,
      scores,paired_effect:`${scores.D_targeted.correct-scores.C_random.correct}/${TEST}`,
      sham_effect:`${scores.S_random_sham.correct-scores.C_random.correct}/${TEST}`};
  }
  function smoke(){
    const tests=[];
    const test=(name,f)=>{f();tests.push(name)};
    const a=runRoot(1000000),b=runRoot(1000001);
    test("oracle_exhaustive_128",()=>{for(const i of ids){let z=bits(i),v=oracle(z);check(Number.isInteger(v)&&v>=0&&v<4,"label range");if(z[0]||!z[1])check(v===0,"hard gate");if(v===3)check(!z[0]&&z[1]&&z[2]&&z[3]&&z[4]&&z[5]&&!z[6],"accept invariant")}});
    test("disjoint_complete_splits",()=>{for(const r of [a,b]){const all=[...r.train.map(t=>t.id),...r.dev,...r.test.map(t=>t.id)];check(all.length===N&&new Set(all).size===N,"split overlap")}});
    test("nine_corrupted_labels",()=>{for(const r of [a,b])check(r.train.filter(x=>x.y!==x.noisy).length===9,"label noise")});
    test("matched_budget_and_development_only",()=>{for(const r of [a,b]){check(r.rows_per_arm===64&&r.updates_per_arm===2048,"dose");for(const k of ["random","targeted","sham"]){const z=r.selected[k];check(z.length===ADD&&new Set(z).size===ADD&&z.every(i=>r.dev.includes(i)),"selection provenance")}}});
    test("targeted_failures_prioritized",()=>{for(const r of [a,b])check(r.selected.targeted.filter(i=>r.failed_dev.includes(i)).length===Math.min(ADD,r.failed_dev.length),"failure priority")});
    test("all_arms_and_raw_outcomes",()=>{for(const r of [a,b]){check(Object.keys(r.scores).length===ARMS.length,"arms");for(const s of Object.values(r.scores))check(s.predictions.length===TEST&&s.correct_bits.length===TEST&&s.correct===s.correct_bits.split("").filter(x=>x==="1").length,"raw outcomes")}});
    test("deterministic_replay",()=>check(JSON.stringify(a)===JSON.stringify(runRoot(1000000)),"replay drift"));
    test("root_namespace_separation",()=>check(a.seed!==b.seed&&world(0).seed!==a.seed,"root seeds"));
    return {status:"SMOKE_PASS",tests,passed:tests.length,roots:2,evidence:"engineering smoke only; no development pilot or confirmation",confirmation_authorized:false};
  }
  function development(){
    const roots=Array.from({length:64},(_,i)=>runRoot(i));
    check(new Set(roots.map(r=>r.seed)).size===64,"root seed collision");
    const pilot={schema_version:1,experiment_id:"CAPSPIKE-06-ABSTRACT-REPAIR-DEV",independent_unit:"one independently generated procedural world with a separately fitted set of models; within-world states are repeated measurements",
      alpha:"0.05",scientific_min_effect:"0.05",target_effect:"0.10",measurement_resolution:"1/40",sham_quantile:"0.95",sham_confidence:"0.95",
      planned_comparisons:1,confirm_units_planned:64,pilot_from_development_only:true,heldout_sealed:false,units_independent:false,
      pilot:roots.map(r=>({unit_id:`abstract-dev-${r.index}`,paired_effect:r.paired_effect,sham_effects:[r.sham_effect]}))};
    return {receipt:{schema:1,scope:"synthetic development only",confirmation_authorized:false,arms:ARMS,labels:LABELS,n_roots:roots.length,n_test_states_per_root:TEST,roots},pilot};
  }
  return {smoke,development};
};
const gym=buildGym(), args=process.argv.slice(2);
if(args.length===1&&args[0]==="--smoke"){
  console.log(JSON.stringify(gym.smoke(),null,2));
}else if(args.length===3&&args[0]==="--development"&&args[1]==="--out-dir"){
  const out=args[2];
  if(existsSync(out)) throw new Error("Output directory already exists; preserve earlier evidence.");
  const result=gym.development();
  mkdirSync(out,{recursive:true});
  const source_sha256=createHash("sha256").update(readFileSync(fileURLToPath(import.meta.url))).digest("hex");
  result.receipt.environment={node:process.version,platform:platform(),arch:arch(),source_sha256};
  for(const [name,obj] of [["receipt.json",result.receipt],["pilot.json",result.pilot]]){
    const content=JSON.stringify(obj,null,2)+"\n";
    writeFileSync(join(out,name),content,{flag:"wx"});
    console.log(name+" SHA256 "+createHash("sha256").update(content).digest("hex"));
  }
}else{throw new Error("Use --smoke or --development --out-dir NEW_DIRECTORY. Confirmation is unsupported.");}
