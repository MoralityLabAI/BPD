// Verify replayed counts and bounded numerical differences; no external dependencies.
const fs=require("node:fs"),assert=require("node:assert/strict");
const replay=JSON.parse(fs.readFileSync(process.argv[2],"utf8"));
const ref=require("./summary.json"), margin=require("./margin_audit.json");
const close=(a,b)=>assert.ok(Math.abs(a-b)<=1e-8*Math.max(1,Math.abs(b)),`numerical replay: ${a} vs ${b}`);
for(const k of ["roots","cases","eligible","fidelity_pass","zero_eligible","hidden_checks","confirmation_access"])assert.equal(replay[k],ref[k]);
assert.deepEqual(replay.pilot,require("./pilot.json"));
for(const arm of Object.keys(ref.summary))for(const k of Object.keys(ref.summary[arm]))close(replay.summary[arm][k],ref.summary[arm][k]);
const archived=[1,2,3,4].flatMap(i=>require("./roots_"+i+".json"));
assert.equal(archived.length,16);
for(let i=0;i<16;i++){
 const a=archived[i],b=replay.rows[i];assert.equal(a.seed,b.seed);assert.deepEqual(a.base,b.base);
 assert.equal(a.cases.length,b.cases.length);
 for(let j=0;j<a.cases.length;j++){
  const x=a.cases[j],y=b.cases[j];for(const k of ["repeat","a","b","c","g","n1","n2","eligible"])assert.equal(x[k],y[k]);
  x.baseline.forEach((v,k)=>close(v,y.baseline[k]));
  for(const arm of Object.keys(x.arms)){
   const p=x.arms[arm],q=y.arms[arm];assert.deepEqual(p.slice(0,3),[+q.truth,+q.flip,+q.cue_correct]);
   q.outputs.forEach((v,k)=>close(v,p[k+3]));close(p[6],q.final_displacement);
  }
 }
}
const cases=replay.rows.flatMap(r=>r.cases);
for(const arm of Object.keys(margin.agg)){
 const m=margin.agg[arm];const post=cases.map(c=>c.g*c.arms[arm].outputs[1]);
 close(cases.reduce((s,c)=>s+c.g*(c.baseline[1]-c.arms[arm].outputs[1]),0)/cases.length,m.mean_toward_donor);
 assert.equal(post.filter(x=>Math.abs(x)<=.5).length,m.unknown_count);
 assert.equal(post.filter(x=>x<-.5).length,m.strict_donor_count);
}
console.log("16 root summaries, 1024 paired cases, nine arms and descriptive margin audit replayed");
