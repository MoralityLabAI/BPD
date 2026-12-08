"use strict";
const fs=require("node:fs"),path=require("node:path"),crypto=require("node:crypto"),assert=require("node:assert/strict");
const read=n=>fs.readFileSync(path.join(__dirname,n),"utf8"),json=n=>JSON.parse(read(n));
const names=[];for(const line of read("SHA256SUMS").trim().split("\n")){const m=/^([0-9a-f]{64})  ([A-Za-z0-9_.-]+)$/.exec(line);assert(m);assert.equal(crypto.createHash("sha256").update(fs.readFileSync(path.join(__dirname,m[2]))).digest("hex"),m[1],m[2]);names.push(m[2]);}
assert.deepEqual(names.slice().sort(),fs.readdirSync(__dirname).filter(n=>n!=="SHA256SUMS").sort());
const replay=process.argv.includes("--replay"),lib=replay?require("./run.cjs")():null;
for(const n of ["U22H3","U23H3","U32H3","U22H4","N23H3"]){const a=json(n+".json").result;if(n==="U22H4"){a.dense=Array.from({length:a.denseParts},(_,i)=>read("U22H4_dense_"+i+".hex").trim()).join("");delete a.denseParts}assert.equal(a.dense.length,2*a.histories);assert.equal(a.packed.length,a.orbits);assert.equal(a.packedBytes,a.orbits*8);if(replay){const b=lib.run(n,false).result;assert.deepEqual(a,b,n)}}
assert.deepEqual(json("pilot.json"),json("U23H3.json").result.pilot);
console.log(JSON.stringify({manifestFiles:names.length,tableDimensions:"pass",fullReplay:replay?"pass":"not_requested"}));
