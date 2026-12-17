"use strict";
const fs=require("node:fs"),path=require("node:path"),crypto=require("node:crypto"),cp=require("node:child_process"),assert=require("node:assert/strict");
const read=name=>fs.readFileSync(path.join(__dirname,name),"utf8");
const compare=(name,value)=>assert.equal(read(name),JSON.stringify(value)+"\n",name);
const code=read("run.cjs").split("\nconst data=experiment();")[0];
const run=new Function(code+"\nreturn experiment();");
const d=run();
assert.equal(JSON.stringify(d),JSON.stringify(run()),"full replay");
compare("summary.json",d.summary);compare("pilot.json",d.pilot);compare("audit.json",d.audit);
for(const co of ["dev","cal"])for(const n of [18,24])for(let j=0;j<4;j++)compare(co+"_"+n+"_"+j+".json",d[co][n].slice(j*16,(j+1)*16));
assert.equal(cp.execFileSync(process.execPath,[path.join(__dirname,"prior_audit.cjs")],{encoding:"utf8",maxBuffer:32*1024*1024}),read("prior_audit.json"));
let files=0;for(const line of read("SHA256SUMS").trim().split("\n")){const m=/^([0-9a-f]{64})  ([A-Za-z0-9_.-]+)$/.exec(line);assert(m,"manifest");assert.equal(crypto.createHash("sha256").update(fs.readFileSync(path.join(__dirname,m[2]))).digest("hex"),m[1],m[2]);files++;}
console.log(JSON.stringify({replay:"pass",manifestFiles:files,dev:128,cal:128,audit:8}));
