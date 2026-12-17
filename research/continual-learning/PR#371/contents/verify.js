"use strict";
const fs = require("node:fs");
const path = require("node:path");
const assert = require("node:assert/strict");
const {execFileSync} = require("node:child_process");
const {createHash} = require("node:crypto");
const read = name => fs.readFileSync(path.join(__dirname,name));
const receipt = JSON.parse(read("receipt.json"));
const pilot = JSON.parse(read("pilot.json"));
const actual = JSON.parse(execFileSync(process.execPath,[path.join(__dirname,"gym.js")],{maxBuffer:4*1024*1024}));
assert.deepEqual(actual,receipt);
assert.equal(receipt.rows.length,64);
assert.equal(pilot.pilot.length,64);
for (const [i,r] of receipt.rows.entries()) {
  assert.equal(r.root,i);
  assert.equal(r.protected_old,11);
  assert.equal(r.protected_correct,1200);
  assert.equal(pilot.pilot[i].unit_id,"dev-"+i);
  assert.equal(pilot.pilot[i].paired_effect,(11-r.sham_old[0])+"/11");
  assert.deepEqual(pilot.pilot[i].sham_effects,r.sham_old.slice(1).map(v=>(v-r.sham_old[0])+"/11"));
}
const hashes={"preflight.py":"9b6ce098facb1265b067866a8b9d42902f2f6f85993e23963db9d362016af602","pilot.json":"a6fcf851ac83b92180eae18b3d938c8fa598f06da057d94837c0510a2c04efcf","preflight.json":"9b0ed10c96c7a659e9c3026d932a66328c80b19a9ff6b50d4465b1d3a2f193d9"};
for(const [name,expected] of Object.entries(hashes))assert.equal(createHash("sha256").update(read(name)).digest("hex"),expected);
console.log("Exact replay, root ledger and preflight hashes PASS");
