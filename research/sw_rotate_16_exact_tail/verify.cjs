"use strict";
const fs=require("fs"),path=require("path"),crypto=require("crypto"),lib=require("./run.cjs")();
const read=n=>fs.readFileSync(path.join(__dirname,n),"utf8"),check=(x,m)=>{if(!x)throw Error(m)};
for(const line of read("SHA256SUMS").trim().split("\n")){const [hash,n]=line.split("  ");check(crypto.createHash("sha256").update(read(n)).digest("hex")===hash,n+" hash")}
const dev={},cal={},replay=process.argv.includes("--replay");
for(const [co,obj] of [["dev",dev],["cal",cal]])for(const l of ["tiny","small"]){obj[l]=[];for(let i=0;i<4;i++){const n=l+"_"+co+"_"+i+".json",raw=read(n),rows=JSON.parse(raw);check(rows.length===16,"shard");if(replay)check(JSON.stringify(lib.shard(l,co,16*i,16))+"\n"===raw,n+" replay");obj[l].push(...rows)}}
const raw=read("audit.json"),audit=JSON.parse(raw);if(replay)check(JSON.stringify(lib.shard("tiny","audit",0,8))+"\n"===raw,"audit replay");
const {summary,pilot}=lib.summarize(dev,cal),saved=JSON.parse(read("summary.json"));check(JSON.stringify(pilot)+"\n"===read("pilot.json"),"pilot");
for(const k of Object.keys(summary))check(JSON.stringify(summary[k])===JSON.stringify(saved[k]),"summary "+k);
let actions=0,queries=0;
for(const rows of [dev.tiny,dev.small,cal.tiny,cal.small,audit]){check(new Set(rows.map(r=>r.seed)).size===rows.length,"unique roots");for(const r of rows)for(const x of Object.values(r.arms)){const z=x.cell===r.cell?x.signs[0]*r.signs[0]+x.signs[1]*r.signs[1]:0;check(x.reward===.5+.1875*z&&x.exact===Number(x.cell===r.cell&&z===2),"reward");actions++;queries+=x.trace.length;for(const [q,k] of x.trace)check(Number.isInteger(q)&&q>=0&&q<(x.trace.length===8?10:68)&&Number.isInteger(k)&&k>=0&&k<=16,"query")}}
check(actions===1856&&queries===20992,"receipt totals");
console.log(JSON.stringify({actions,queries,replay,manifest:"pass",summary:"pass",pilot:"pass"}));
