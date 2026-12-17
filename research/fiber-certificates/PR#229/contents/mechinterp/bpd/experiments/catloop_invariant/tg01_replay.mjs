// Exact replay of the two TG-01 interval families. No model or fit dependency.
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { createReadStream } from "node:fs";
import { createInterface } from "node:readline";

const verifierSha = "5e184bb96ee112af169cbefb04a20e1da881cd95d2be7a52dbf044cf344f2aca";
const families = new Set(["rounded_invariant", "depth_boundary"]);
const widths = { train: 4, dev: 5, test: 6 };

function canonical(value) {
  if (Array.isArray(value)) return "[" + value.map(canonical).join(",") + "]";
  if (value === null || typeof value !== "object") return JSON.stringify(value);
  const entries = Object.keys(value).sort().map(key => JSON.stringify(key) + ":" + canonical(value[key]));
  return "{" + entries.join(",") + "}";
}

function digest(value) {
  return createHash("sha256").update(canonical(value)).digest("hex");
}

function roundedQuotient(numerator, denominator) {
  const quotient = numerator / denominator;
  return quotient + BigInt(2n * (numerator % denominator) >= denominator);
}

function regionImages(problem) {
  const scale = BigInt(problem.scale);
  const ranges = [[0n, scale / 4n], [3n * scale / 4n, scale]];
  const images = [];
  let failedCell = null;
  for (const [operator, [a, b]] of problem.endpoints.entries()) {
    for (const [bit, [lo, hi]] of ranges.entries()) {
      // Enumerate all source grid points rather than assuming monotonicity.
      let lower = scale;
      let upper = 0n;
      for (let x = lo; x <= hi; x++) {
        let y = roundedQuotient(BigInt(a) * (scale - x) + BigInt(b) * x, scale);
        if (problem.restore) y = roundedQuotient(y * y * (3n * scale - 2n * y), scale * scale);
        if (y < lower) lower = y;
        if (y > upper) upper = y;
      }
      images.push([Number(lower), Number(upper)]);
      const [destLo, destHi] = ranges[problem.destinations[operator][bit]];
      if (failedCell === null && (lower < destLo || upper > destHi)) failedCell = [operator, bit];
    }
  }
  return { images, failed_cell: failedCell };
}

function safeThrough(problem) {
  const scale = BigInt(problem.scale);
  let denominator = 1n;
  let current = [[0n, 0n], null];
  for (let depth = 1; depth <= problem.cap; depth++) {
    const next = [null, null];
    for (const [operator, [a, b]] of problem.endpoints.entries()) {
      for (const [bit, extrema] of current.entries()) {
        if (extrema === null) continue;
        const target = problem.destinations[operator][bit];
        for (const x of extrema) {
          const y = BigInt(a) * (denominator - x) + BigInt(b) * x;
          const [lo, hi] = next[target] ?? [y, y];
          next[target] = [y < lo ? y : lo, y > hi ? y : hi];
        }
      }
    }
    denominator *= scale;
    if ((next[0] && 2n * next[0][1] >= denominator) ||
        (next[1] && 2n * next[1][0] < denominator)) return depth - 1;
    current = next;
  }
  return problem.cap;
}

function passesDepth(problem, proposal) {
  if (proposal === null || typeof proposal !== "object" ||
      canonical(Object.keys(proposal).sort()) !== '["safe_through","word"]') return false;
  const safe = safeThrough(problem);
  if (proposal.safe_through !== safe) return false;
  if (safe === problem.cap) return proposal.word === null;
  const word = proposal.word;
  if (!Array.isArray(word) || word.length !== safe + 1 ||
      word.some(o => !Number.isInteger(o) || o < 0 || o >= problem.endpoints.length)) return false;
  let numerator = 0n;
  let denominator = 1n;
  let bit = 0;
  for (const operator of word) {
    const [a, b] = problem.endpoints[operator].map(BigInt);
    numerator = a * (denominator - numerator) + b * numerator;
    denominator *= BigInt(problem.scale);
    bit = problem.destinations[operator][bit];
  }
  return Number(2n * numerator >= denominator) !== bit;
}

const files = process.argv.slice(2);
if (files.length === 0) throw Error("usage: node tg01_replay.mjs TRAJECTORIES.jsonl [...]");
const bySplit = {};
const roots = new Map();
let replays = 0;
let agreed = 0;
for (const path of files) {
  const reader = createInterface({ input: createReadStream(path), crlfDelay: Infinity });
  for await (const line of reader) {
    // Python's verifier distinguishes integer JSON literals from floating ones.
    const row = JSON.parse(line, (_key, value, context) =>
      typeof value === "number" && /[.eE]/.test(context.source) ? { float: context.source } : value);
    if (!families.has(row.family)) continue;
    const { task_sha256: taskSha, ...task } = row.task;
    assert.equal(row.schema, "catloop.trajectory.v1");
    assert.equal(row.verifier_source_sha256, verifierSha);
    assert.equal(taskSha, digest(task));
    assert.equal(row.family, task.family);
    assert.equal(row.split, task.split);
    assert.equal(row.root_id, task.root_id);
    assert.equal(task.problem.width, widths[task.split]);
    assert.equal(task.root_id, "catloop-tail:" + digest({ family: task.family, problem: task.problem }));
    assert.equal(roots.get(row.root_id) ?? row.split, row.split);
    roots.set(row.root_id, row.split);
    const replayed = row.family === "rounded_invariant"
      ? canonical(row.proposal) === canonical(regionImages(task.problem))
      : passesDepth(task.problem, row.proposal);
    const split = bySplit[row.split] ??= {};
    const family = split[row.family] ??= { reviewed: 0, exactPasses: 0, agreed: 0 };
    family.reviewed++;
    family.exactPasses += Number(replayed);
    family.agreed += Number(replayed === row.verification.passed);
    replays++;
    agreed += Number(replayed === row.verification.passed);
  }
}
assert.equal(agreed, replays, "independent BPD replay disagrees with pinned verifier");
assert.ok(roots.size > 0, "no interval-family rows found");
console.log(JSON.stringify({
  schema: "bpd.catloop.tg01_exact_replay.v1",
  verifierSha,
  distinctRoots: roots.size,
  reviewed: replays,
  agreed,
  bySplit,
  modelCalls: 0,
  modelTrainingExecuted: false,
}, null, 2));
