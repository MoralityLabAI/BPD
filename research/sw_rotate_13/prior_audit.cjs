"use strict";
const fs=require("node:fs");
function priorAudit(src){
 const base=src.split("\nconst data=experiment();")[0], needle="const v=n*l0+l1*(a*counts[i]+b*counts[j])+l2*a*b*c;";
 const replacement="const d=f.d-4, prior=k===1?4*d*(d-1)*(d-2)/6:3*d*(d-1);const v=n*l0+l1*(a*counts[i]+b*counts[j])+l2*a*b*c-Math.log(prior);";
 if(base.split(needle).length!==2)throw Error("patch anchor");
 const run=s=>new Function(s+"\nreturn experiment();")(), ml=run(base), map=run(base.replace(needle,replacement));
 const avg=x=>x.reduce((a,b)=>a+b,0)/x.length, out={scope:"post-registration exposed-data diagnostic only; uniform k prior, uniform conditional B; subtract log partner count, ignoring common constants",results:{},audit:map.summary.audit.map(x=>[x.gMatches,x.rMatches,x.bigMatches]),changed:[]};
 const key=x=>x.masks.map((m,i)=>[m,x.signs[i]]).sort((u,v)=>u[0]-v[0]).join();
 for(const co of ["dev","cal"])for(const d of [18,24])for(let b=0;b<2;b++){
  const aa=ml[co][d],bb=map[co][d],n=aa[0].budgets[b].n;let rows=aa.map((x,i)=>{if(JSON.stringify(x.samples)!==JSON.stringify(bb[i].samples))throw Error("sample mismatch");return [x.seed,x.budgets[b].arms,bb[i].budgets[b].arms]});
  const arms=["G","A","R","G1024","G1","G2","A1","A2"];const result={};for(const a of arms){let diff=rows.filter(x=>key(x[1][a])!==key(x[2][a]));result[a]={reward:avg(rows.map(x=>x[2][a].reward)),exact:avg(rows.map(x=>x[2][a].exact)),changed:diff.length};for(const [seed,before,after] of diff)out.changed.push({co,d,n,seed,arm:a,before:before[a],after:after[a]})}
  const z=rows.map(x=>x[2].R.reward-x[2].A.reward),w=rows.map(x=>x[2].R.reward-x[2].G.reward);out.results[`${co}/${d}/${n}`]={arms:result,RA:[avg(z),z.filter(x=>x!==0).length],RG:[avg(w),w.filter(x=>x!==0).length]};
 }
 return out;
}
process.stdout.write(JSON.stringify(priorAudit(fs.readFileSync(__dirname+"/run.cjs","utf8")))+"\n");
