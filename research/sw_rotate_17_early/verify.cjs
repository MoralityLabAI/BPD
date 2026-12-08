"use strict";
const fs=require("node:fs"),path=require("node:path"),crypto=require("node:crypto"),assert=require("node:assert/strict");
const read=n=>fs.readFileSync(path.join(__dirname,n),"utf8"),json=n=>JSON.parse(read(n)),lib=require("./run.cjs")(),replay=process.argv.includes("--replay");
const names=[];for(const line of read("SHA256SUMS").trim().split("\n")){const m=/^([0-9a-f]{64})  ([A-Za-z0-9_.-]+)$/.exec(line);assert(m);assert.equal(crypto.createHash("sha256").update(fs.readFileSync(path.join(__dirname,m[2]))).digest("hex"),m[1],m[2]);names.push(m[2]);}
assert.equal(new Set(names).size,names.length);assert.deepEqual(names.slice().sort(),fs.readdirSync(__dirname).filter(n=>n!=="SHA256SUMS").sort());
const d=json("dev.json"),c=json("cal.json"),a=json("audit.json");assert.equal(d.rows.length,64);assert.equal(c.rows.length,64);assert.equal(a.rows.length,8);
const z=lib.summarize(d,c,a);assert.deepEqual(z.summary,json("summary.json"));assert.deepEqual(z.pilot,json("pilot.json"));
if(replay){for(const [n,x] of [["dev.json",lib.cohort("dev")],["cal.json",lib.cohort("cal")],["audit.json",lib.audit()]])assert.equal(JSON.stringify(x)+"\n",read(n),n);}
console.log(JSON.stringify({manifestFiles:names.length,aggregate:"pass",fullReplay:replay?"pass":"not_requested"}));
