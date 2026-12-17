"use strict";
const fs=require("node:fs"),path=require("node:path"),crypto=require("node:crypto"),assert=require("node:assert/strict");
const read=n=>fs.readFileSync(path.join(__dirname,n),"utf8"),json=n=>JSON.parse(read(n)),replay=process.argv.includes("--replay");
const names=[];for(const line of read("SHA256SUMS").trim().split("\n")){const m=/^([0-9a-f]{64})  ([A-Za-z0-9_.-]+)$/.exec(line);assert(m);assert.equal(crypto.createHash("sha256").update(fs.readFileSync(path.join(__dirname,m[2]))).digest("hex"),m[1],m[2]);names.push(m[2]);}
assert.equal(new Set(names).size,names.length);assert.deepEqual(names.slice().sort(),fs.readdirSync(__dirname).filter(n=>n!=="SHA256SUMS").sort());
const c=json("compiled.json"),byte=x=>x.toString(16).padStart(2,"0"),word=x=>byte(x&255)+byte(x>>>8);
assert.equal(c.tables.flatMap(t=>t.rows.map(([i,m])=>word(i)+word(m))).join("")+"\n",read("policy.hex"));
assert.equal(c.tables.map(t=>t.dense).join("\n")+"\n",read("dense.txt"));
assert.deepEqual(require("./lookup.cjs").verify(),json("lookup_audit.json"));
if(replay){const a=require("./run.cjs")().run();for(const [n,v] of [["compiled.json",a.compiled],["dev.json",a.dev],["cal.json",a.cal],["summary.json",a.summary],["pilot.json",a.pilot]])assert.equal(JSON.stringify(v)+"\n",read(n),n)}
console.log(JSON.stringify({manifestFiles:names.length,lookup:"pass",fullReplay:replay?"pass":"not_requested"}));
