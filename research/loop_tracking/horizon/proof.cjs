// Counts only. The host independently derives the pair table before this step.
const fs = require("node:fs");
const {join} = require("node:path");
const assert = require("node:assert/strict");
const crypto = require("node:crypto");
const {groth16} = require("snarkjs");
const {poseidon4} = require("poseidon-lite");

const [mode, folder] = process.argv.slice(2);
const read = n => fs.readFileSync(join(folder,n),"utf8");
const json = n => JSON.parse(read(n));
const write = (name,data) => fs.writeFileSync(join(folder,name),JSON.stringify(data)+"\n",{flag:"wx"});
const sha = data => crypto.createHash("sha256").update(data).digest("hex");

async function run() {
    assert(["prove","verify"].includes(mode));
    const build = mode==="prove";
    const vk = json("vk.json");
    assert.equal(vk.nPublic,21);
    const text = read("paths.jsonl");
    const receipt = json("paths.json");
    assert.equal(sha(text), receipt.archive);
    const lines = text.trimEnd().split("\n");
    assert.equal(lines.length,100);
    const records = lines.map(line => JSON.parse(line));
    // Open the commitments for reproducibility on this public synthetic example.
    const salts = build ? lines.map(()=>BigInt("0x"+crypto.randomBytes(16).toString("hex")).toString())
                        : json("openings.json");
    assert.equal(salts.length,100);
    const batches = build ? [] : json("proofs.json");
    const totals = Array(6).fill(0);
    for (let start=0; start<100; start+=5) {
        const group = records.slice(start,start+5);
        const bits = group.map((r,i)=>{
            assert.equal(r.index,start+i);
            assert.equal(r.bits.length,128);
            assert(r.bits.every(b=>b===0||b===1));
            assert.deepEqual(r.bits.slice(112),r.live.concat(r.detached));
            return r.bits;
        });
        const nonce = salts.slice(start,start+5);
        const context = lines.slice(start,start+5).map(line=>{
            const d = sha(line);
            return [d.slice(0,32),d.slice(32)].map(s=>BigInt("0x"+s).toString());
        });
        const tags = bits.map((row,i)=>{
            const n = row.reduce((x,b,j)=>x+(BigInt(b)<<BigInt(j)),0n);
            assert(BigInt(nonce[i])>=0n && BigInt(nonce[i])<2n**128n);
            return poseidon4([...context[i].map(BigInt),n,BigInt(nonce[i])]).toString();
        });
        const counts = totals.map((_,j)=>group.reduce((n,row)=>n+row.counts.flat()[j],0));
        counts.forEach((n,j)=>{totals[j]+=n;});
        const expected = tags.concat(counts.map(String),context.flat());
        if (build) {
            const input = {bits,context,nonce};
            batches.push(await groth16.fullProve(input,"counts_js/counts.wasm","final.zkey"));
        }
        const {proof, publicSignals} = batches[start/5];
        assert.deepEqual(publicSignals,expected);
        assert(await groth16.verify(vk,expected,proof));
        if (!start) {
            const changed = expected.slice();
            changed[5] = String(Number(expected[5])+1);
            assert.equal(await groth16.verify(vk,changed,proof),false);
        }
    }
    assert.equal(batches.length,20);
    assert.deepEqual(totals,receipt.counts.flat());
    if (build) {
        write("openings.json",salts);
        write("proofs.json",batches);
    }
    console.log("Verified 20 proofs, 100 trajectories, live and detached counts",totals);
}
run().then(()=>process.exit(0),e=>{console.error(e);process.exit(1);});
