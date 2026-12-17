"use strict";
const fs=require("node:fs"),path=require("node:path"),assert=require("node:assert/strict"),{execFileSync}=require("node:child_process"),{createHash}=require("node:crypto");
const read=n=>fs.readFileSync(path.join(__dirname,n));
const manifest=JSON.parse(read("PROVENANCE.json"));
for(const [name,sha] of Object.entries(manifest.git_blobs)){
 const buf=read(name),header=Buffer.from("blob "+buf.length+"\0");
 assert.equal(createHash("sha1").update(header).update(buf).digest("hex"),sha);
}
for(const [name,sha] of Object.entries(manifest.sha256))assert.equal(createHash("sha256").update(read(name)).digest("hex"),sha);
const r=JSON.parse(read("receipt.json")),p=JSON.parse(read("pilot.json"));
const actual=JSON.parse(execFileSync(process.execPath,[path.join(__dirname,"gym.js")],{maxBuffer:8*1024*1024}));
assert.deepEqual(actual,r);
assert.equal(r.rows.length,64);assert.equal(new Set(r.rows.map(v=>v.seed)).size,64);
for(const [i,row] of r.rows.entries()){
 const x=row.primary,y=p.pilot[i];assert.equal(row.root,i);assert.equal(x.den,672);assert.equal(y.unit_id,"dev-"+i);
 assert.equal(y.paired_effect,(x.protected-x.shams[0])+"/672");
 assert.deepEqual(y.sham_effects,x.shams.slice(1).map(v=>(v-x.shams[0])+"/672"));
 assert.equal(x.protected,x.baseline-x.protected_corrupt+x.protected_recover);
 for(let k=0;k<4;k++)assert.equal(x.shams[k],x.baseline-x.sham_corrupt[k]+x.sham_recover[k]);
 for(let k=0;k<3;k++){assert.equal(row.counts[k].den,8*(k+1)*4*16);assert.equal(row.counts[k].pairDen,128);}
}
console.log("PASS: input hashes, exact replay, pilot derivation, root ledger, recovery accounting");
