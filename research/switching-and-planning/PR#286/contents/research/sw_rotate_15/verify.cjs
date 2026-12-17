"use strict";
const fs=require("node:fs"),path=require("node:path"),crypto=require("node:crypto"),assert=require("node:assert/strict");
const read=n=>fs.readFileSync(path.join(__dirname,n),"utf8");
const json=n=>JSON.parse(read(n));
const lib=require("./run.cjs")();
let names=[];for(const line of read("SHA256SUMS").trim().split("\n")){const m=/^([0-9a-f]{64})  ([A-Za-z0-9_.-]+)$/.exec(line);assert(m);assert.equal(crypto.createHash("sha256").update(fs.readFileSync(path.join(__dirname,m[2]))).digest("hex"),m[1],m[2]);names.push(m[2]);}
assert.equal(new Set(names).size,names.length);assert.deepEqual(names.slice().sort(),fs.readdirSync(__dirname).filter(n=>n!=="SHA256SUMS").sort());
const dev={},cal={},choices={},audit=json("audit.json");
for(const s of ["small","large"]){const f=json("fit_"+s+".json");choices[s]=f.choice;assert.equal(f.rows.length,32);
 for(const co of ["dev","cal"]){const rows=[];for(let j=0;j<4;j++){const n=co+"_"+s+"_"+j+".json",part=json(n);assert.equal(part.length,16);rows.push(...part);if(process.argv.includes("--replay"))assert.equal(JSON.stringify(lib.shard(s,co,16*j,16,f.choice))+"\n",read(n),n);} (co==="dev"?dev:cal)[s]=rows;}
 if(process.argv.includes("--replay"))assert.equal(JSON.stringify(lib.fit(s))+"\n",read("fit_"+s+".json"));
}
const a=lib.summarize(dev,cal,choices,audit);
assert.deepEqual(a.summary,json("summary.json"));assert.deepEqual(a.pilot,json("pilot.json"));
if(process.argv.includes("--replay"))assert.equal(JSON.stringify(lib.audit())+"\n",read("audit.json"));
console.log(JSON.stringify({manifestFiles:names.length,aggregate:"pass",fullReplay:process.argv.includes("--replay")?"pass":"not_requested"}));
