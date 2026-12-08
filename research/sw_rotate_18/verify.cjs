"use strict";
const fs=require("fs"),path=require("path"),crypto=require("crypto"),lib=require("./run.cjs")(),diagnostics=require("./diagnostics.cjs");
const read=n=>fs.readFileSync(path.join(__dirname,n),"utf8"),check=(x,m)=>{if(!x)throw Error(m)},replay=process.argv.includes("--replay");
for(const line of read("SHA256SUMS").trim().split("\n")){const [hash,n]=line.split("  ");check(crypto.createHash("sha256").update(read(n)).digest("hex")===hash,n+" hash")}
const dev=[],cal=[];for(const [co,rows] of [["dev",dev],["cal",cal]])for(let i=0;i<4;i++){const n=co+"_"+i+".json",raw=read(n),r=JSON.parse(raw);check(r.length===16,"shard");if(replay)check(JSON.stringify(lib.shard(co,16*i,16))+"\n"===raw,n+" replay");rows.push(...r)}
const raw=read("audit.json"),audit=JSON.parse(raw);if(replay)check(JSON.stringify(lib.shard("audit",0,8))+"\n"===raw,"audit replay");
check(dev.length===64&&cal.length===64&&audit.length===8&&new Set([...dev,...cal,...audit].map(r=>r.seed)).size===136,"unique roots");
const {summary,pilot}=lib.summarize(dev,cal),saved=JSON.parse(read("summary.json"));check(JSON.stringify(pilot)+"\n"===read("pilot.json"),"pilot");
for(const k of Object.keys(summary))check(JSON.stringify(summary[k])===JSON.stringify(saved[k]),"summary "+k);
const auditChecks=lib.independent([...dev,...cal,...audit]);check(JSON.stringify(auditChecks)===JSON.stringify(saved.independentChecks),"independent score audit");
check(JSON.stringify(diagnostics(dev,cal),null,2)+"\n"===read("diagnostics.json"),"diagnostics");
console.log(JSON.stringify({checks:auditChecks,replay,manifest:"pass",summary:"pass",pilot:"pass",diagnostics:"pass"}));
