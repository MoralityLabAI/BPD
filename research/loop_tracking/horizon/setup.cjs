// Local test setup only. No external ceremony or deployment assurance.
const fs = require("node:fs");
const crypto = require("node:crypto");
const {curves, powersOfTau: tau, zKey} = require("snarkjs");

async function setup() {
    if (fs.existsSync("final.zkey")) throw Error("use a fresh scratch directory");
    const curve = await curves.getCurveFromName("bn128");
    const entropy = () => crypto.randomBytes(64).toString("hex");
    await tau.newAccumulator(curve, 12, "start.ptau");
    await tau.contribute("start.ptau", "local.ptau", "local dev", entropy());
    await tau.preparePhase2("local.ptau", "ready.ptau");
    await zKey.newZKey("counts.r1cs", "ready.ptau", "init.zkey");
    await zKey.contribute("init.zkey", "final.zkey", "local dev", entropy());
    if (!await zKey.verifyFromR1cs("counts.r1cs", "ready.ptau", "final.zkey")) {
        throw Error("setup verification failed");
    }
    const vk = await zKey.exportVerificationKey("final.zkey");
    fs.writeFileSync("vk.json", JSON.stringify(vk), {flag: "wx"});
    console.log("Development key checked against local R1CS and phase one.");
}
setup().then(() => process.exit(0), e => {console.error(e); process.exit(1);});
