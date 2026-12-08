"use strict";
const fs=require("fs"),path=require("path"),crypto=require("crypto"),lib=require("./run.cjs")(),codec=require("./archive.cjs");
const read=n=>fs.readFileSync(path.join(__dirname,n),"utf8"),check=(x,m)=>{if(!x)throw Error(m)},replay=process.argv.includes("--replay");
for(const line of read("SHA256SUMS").trim().split("\n")){const [h,n]=line.split("  ");check(crypto.createHash("sha256").update(read(n)).digest("hex")===h,n+" hash")}
const dev=[],cal=[];for(const [co,rows] of [["dev",dev],["cal",cal]])for(let i=0;i<8;i++){const n=co+"_"+i+".json",raw=read(n),r=codec.decode(raw);check(r.length===8&&codec.encode(r)===raw,n+" codec");if(replay)check(codec.encode(lib.shard(co,8*i,8))===raw,n+" replay");rows.push(...r)}
const raw=read("audit.json"),audit=codec.decode(raw);check(audit.length===8&&codec.encode(audit)===raw,"audit codec");if(replay)check(codec.encode(lib.shard("audit",0,8))===raw,"audit replay");
check(new Set([...dev,...cal,...audit].map(r=>r.seed)).size===136,"unique roots");
const {summary,pilot}=lib.summarize(dev,cal),saved=JSON.parse(read("summary.json"));
check(JSON.stringify(pilot)+"\n"===read("pilot.json"),"pilot");
for(const k of Object.keys(summary)){if(k==="external"){check(Math.abs(summary[k]-saved[k])<=1e-9,"external rounding")}else check(JSON.stringify(summary[k])===JSON.stringify(saved[k]),"summary "+k)}
const totals=lib.independent([...dev,...cal,...audit]);check(JSON.stringify(totals)===JSON.stringify(saved.independentChecks),"score audit");console.log(JSON.stringify({totals,replay,manifest:"pass",summary:"pass",pilot:"pass"}));
