// Recount the pinned public TRN-08 score table. No model calls or dependencies.
"use strict";
const norms = {
  "8-111-joint_bpd__learned@29": 0.299, "8-111-joint_bpd__learned@41": 0.266,
  "32-111-joint_bpd__learned@29": 0.310, "32-111-joint_bpd__learned@41": 0.267,
};
function recount(raw) {
  const rows = raw.trim().split(/\r?\n/).map(line => JSON.parse(line));
  if (rows.length !== 128) throw new Error("Expected 128 score rows");
  const groups = new Map();
  for (const x of rows) {
    if (typeof x.fit !== "string" || typeof x.root_id !== "string" ||
        ![29, 41].includes(x.visit) || !Number.isFinite(x.mse) || x.mse < 0 ||
        !Number.isFinite(x.zero_reference_mse) || x.zero_reference_mse <= 0) {
      throw new Error("Invalid score row");
    }
    const key = x.fit + "@" + x.visit;
    if (!groups.has(key)) groups.set(key, new Map());
    const g = groups.get(key);
    if (g.has(x.root_id)) throw new Error("Duplicate root " + x.root_id);
    g.set(x.root_id, x);
  }
  if (groups.size !== 32) throw new Error("Expected 32 fit/visit cells");
  const ratio = xs => xs.reduce((s, x) => s + x.mse, 0) /
    xs.reduce((s, x) => s + x.zero_reference_mse, 0);
  return [...groups].sort(([a], [b]) => a.localeCompare(b)).map(([cell, g]) => {
    const roots = [...g];
    if (roots.length !== 4) throw new Error("Expected four roots in " + cell);
    const relativeMse = ratio(roots.map(([, x]) => x));
    const leaveOneOut = Object.fromEntries(roots.map(([root]) => [
      root, ratio(roots.filter(([r]) => r !== root).map(([, x]) => x)),
    ]));
    const norm = norms[cell];
    return {cell, relativeMse, leaveOneOut, ...(norm === undefined ? {} : {
      normRatioRounded: norm,
      cosineFromRoundedNorm: (1 + norm * norm - relativeMse) / (2 * norm),
    })};
  });
}
if (require.main === module) {
  if (process.argv.length !== 3) throw new Error("Usage: node recount_trn08.cjs per-root-visit.jsonl");
  const {readFileSync} = require("node:fs");
  console.log(JSON.stringify(recount(readFileSync(process.argv[2], "utf8")), null, 2));
}
module.exports = {recount};
