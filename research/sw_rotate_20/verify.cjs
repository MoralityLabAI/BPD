"use strict";
const fs=require("fs"),path=require("path"),crypto=require("crypto"),lib=require("./run.cjs")(),{analyze}=require("./analysis.cjs"),merge=require("./merge.cjs");
const read=n=>fs.readFileSync(path.join(__dirname,n),"utf8"),check=(x,m)=>{if(!x)throw Error(m)},digest=(s,algo)=>crypto.createHash(algo).update(s).digest("hex"),replay=process.argv.includes("--replay");
for(const line of read("SHA256SUMS").trim().split("\n")){const [h,n]=line.split("  ");check(digest(read(n),"sha256")===h,n+" hash")}
const parts=[];
for(const [co,start,name] of [["dev",0,"dev_analysis_0.json"],["dev",4,"dev_analysis_1.json"],["cal",0,"cal_analysis_0.json"],["cal",4,"cal_analysis_1.json"],["audit",0,"audit_analysis.json"]]){
 const names=co==="audit"?["audit.json"]:Array.from({length:4},(_,i)=>co+"_"+(start+i)+".json"),archived=JSON.parse(read(name)),files=names.map(n=>{const s=read(n);return[n,s,digest("blob "+Buffer.byteLength(s)+"\0"+s,"sha1")]});
 const plans=names.filter(n=>replay||archived.replayed.includes(n)).map(n=>[n,co,co==="audit"?0:8*Number(n.match(/_(\d+)\.json$/)[1])]);
 const r=analyze(lib,files,plans);r.replayed=archived.replayed;
 if(co==="audit"){r.auditChecks=lib.decode(files[0][1]).reduce((s,x)=>Object.fromEntries(Object.entries(x.checks).map(([k,v])=>[k,(s[k]||0)+v])),{})}
 check(JSON.stringify(r)===JSON.stringify(archived),name+" receipt");parts.push(r);
}
const {summary,pilot}=merge(parts);check(JSON.stringify(summary,null,2)+"\n"===read("summary.json"),"summary");check(JSON.stringify(pilot)+"\n"===read("pilot.json"),"pilot");
console.log(JSON.stringify({manifest:"pass",receipts:"pass",summary:"pass",pilot:"pass",replay,checks:summary.independentChecks}));
