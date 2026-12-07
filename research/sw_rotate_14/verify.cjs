"use strict";
const fs=require("node:fs"),path=require("node:path"),crypto=require("node:crypto"),assert=require("node:assert/strict");
const read=n=>fs.readFileSync(path.join(__dirname,n),"utf8");
const run=require("./run.cjs"),d=run();
assert.equal(JSON.stringify(d),JSON.stringify(run()),"full replay");
const compare=(n,x)=>assert.equal(read(n),JSON.stringify(x)+"\n",n);
compare("summary.json",d.summary);compare("pilot.json",d.pilot);compare("audit.json",d.audit);
for(const co of ["dev","cal"])for(const s of ["small","large"])for(let j=0;j<4;j++)compare(co+"_"+s+"_"+j+".json",d[co][s].slice(16*j,16*(j+1)));
let names=[];for(const line of read("SHA256SUMS").trim().split("\n")){const m=/^([0-9a-f]{64})  ([A-Za-z0-9_.-]+)$/.exec(line);assert(m);assert.equal(crypto.createHash("sha256").update(fs.readFileSync(path.join(__dirname,m[2]))).digest("hex"),m[1],m[2]);names.push(m[2]);}
assert.equal(new Set(names).size,names.length);assert.deepEqual(names.slice().sort(),fs.readdirSync(__dirname).filter(n=>n!=="SHA256SUMS").sort());
console.log(JSON.stringify({replay:"pass",dev:128,cal:128,audit:8,manifestFiles:names.length}));
