"use strict";
const fs=require("node:fs"),path=require("node:path"),crypto=require("node:crypto"),assert=require("node:assert/strict"),cp=require("node:child_process");
const read=n=>fs.readFileSync(path.join(__dirname,n),"utf8"),json=n=>JSON.parse(read(n)),lib=require("./run.cjs")(),replay=process.argv.includes("--replay");
const names=[];for(const line of read("SHA256SUMS").trim().split("\n")){const m=/^([0-9a-f]{64})  ([A-Za-z0-9_.-]+)$/.exec(line);assert(m);assert.equal(crypto.createHash("sha256").update(fs.readFileSync(path.join(__dirname,m[2]))).digest("hex"),m[1],m[2]);names.push(m[2]);}
assert.equal(new Set(names).size,names.length);assert.deepEqual(names.slice().sort(),fs.readdirSync(__dirname).filter(n=>n!=="SHA256SUMS").sort());
const rows={dev:[],cal:[]},audit=json("audit.json");
for(const co of ["dev","cal"])for(let i=0;i<4;i++){const n=co+"_"+i+".json",part=json(n);assert.equal(part.length,16);rows[co].push(...part);if(replay)assert.equal(JSON.stringify(lib.shard(co,i*16,16))+"\n",read(n),n)}
if(replay)assert.equal(JSON.stringify(lib.audit())+"\n",read("audit.json"));
const a=lib.summarize(rows.dev,rows.cal,audit);
assert.deepEqual(a.summary,json("summary.json"));assert.deepEqual(a.pilot,json("pilot.json"));
if(replay)assert.equal(cp.execFileSync(process.execPath,[path.join(__dirname,"tail_value_audit.cjs")],{encoding:"utf8",maxBuffer:8*1024*1024}),read("tail_value_audit.json"));
console.log(JSON.stringify({manifestFiles:names.length,aggregate:"pass",fullReplay:replay?"pass":"not_requested"}));
