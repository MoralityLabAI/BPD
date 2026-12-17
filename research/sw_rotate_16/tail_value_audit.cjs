"use strict";
const fs=require("node:fs"),path=require("node:path");
function diagnostic(source,dev,cal){
 const assert=(v,m)=>{if(!v)throw Error(m)},mean=a=>a.reduce((s,x)=>s+x,0)/a.length;
 const needle="return {shard,audit,summarize};";assert(source.split(needle).length===2,"anchor");
 const lib=new Function(source.split("\nif(require.main")[0].replace(needle,"return {setup,update,variance,work,pick,scores,vtail};")+"\nreturn library();")();
 const order=Array.from({length:10},(_,i)=>i);
 const result={scope:"post-registration exposed-data structural audit; exact expected terminal reward from the common three-query V posterior; no additional roots or gate change",dev:[],cal:[]};
 for(const [label,rows] of [["dev",dev],["cal",cal]])for(const row of rows){
  const L=row.labels.find(x=>x.origin==="V"&&x.h===3),p=Float64Array.from(L.p),m=lib.setup(row.e);
  function hybrid(pp,h){if(h===1)return Math.max(...lib.scores(m,pp,"R",lib.work()));const q=lib.pick(lib.variance(m,pp,lib.work()),order);let v=0;for(let c=0;c<=16;c++){const u=lib.update(m,pp,q,c);v+=u.z*hybrid(u.p,h-1)}return v}
  const V=lib.vtail(m,p,3),VR=hybrid(p,3),B2=L.values[L.v],B3=Math.max(...L.values);
  assert(Math.abs(V-row.decomposition.exact[0])<1e-10,"variance continuation");
  assert(VR>=V-1e-10&&B2>=VR-1e-10&&B3>=B2-1e-10,"nested policy value");
  result[label].push({seed:row.seed,e:row.e,V,VR,B2,B3,B3minusVR:B3-VR,B2minusVR:B2-VR,VRminusV:VR-V,B3minusV:B3-V});
 }
 result.summary={};for(const co of ["dev","cal"]){const rows=result[co];result.summary[co]=Object.fromEntries(["V","VR","B2","B3","B3minusVR","B2minusVR","VRminusV","B3minusV"].map(k=>[k,mean(rows.map(x=>x[k]))]));result.summary[co].maxB3minusVR=Math.max(...rows.map(x=>x.B3minusVR));result.summary[co].maxB3minusV=Math.max(...rows.map(x=>x.B3minusV));result.summary[co].positiveB3minusVR=rows.filter(x=>x.B3minusVR>1e-12).length;}
 return result;
}
const read=n=>fs.readFileSync(path.join(__dirname,n),"utf8");
const rows=co=>Array.from({length:4},(_,i)=>JSON.parse(read(co+"_"+i+".json"))).flat();
process.stdout.write(JSON.stringify(diagnostic(read("run.cjs"),rows("dev"),rows("cal")))+"\n");
