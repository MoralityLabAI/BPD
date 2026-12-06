# Experiment synthesis addendum · 2026-12-06

[Base synthesis](https://github.com/MoralityLabAI/BPD/tree/1933bc90ca3e42a026644b6943c6ac7ad8d2f6d9/research/experiment_synthesis/2026-12-06). This addendum updates the recommendation without changing the earlier receipts.

| Record | Verified result | Limit |
|---|---|---|
| [LT-04 hosted CPU replay](https://github.com/MoralityLabAI/BPD/actions/runs/47663857591/job/146127287652) | 648 synthetic single-matrix edits; joint checkpoint/direction holdout: 34.9% exact from outputs, 53.1% terminal, 61.1% trajectory, 60.3% pulse. Eight Q/K and V/O witnesses had residual trajectories within 5.33e-15 despite differing edits. | Exact identification is ambiguous at the tested residual interface. |
| [LT-05 hosted CPU replay](https://github.com/MoralityLabAI/BPD/actions/runs/47663857594/job/146127287685) · [pinned implementation](https://github.com/MoralityLabAI/BPD/tree/02c43be30254d7eae05ad2f35c6c2ae368afbb66/Manifold/gym/looptrace01) | Joint checkpoint/support holdout: 17/560 output exact, 19/560 terminal, 20/560 trajectory, 47/560 pulse, 560/560 paired local hooks. Pulse recovered groups on 169/560; exact was 21/280 targeted and 26/280 sham. | Same probe recipe across checkpoints. Local projection observations on identical inputs span all 24 dimensions, so the hook arm is an instrumented upper reference. Conditional on true support size, an uninformed oracle-size guess expects 32.67/560; the auditor does not have that size. |
| [Inkling native Stage 0 receipt](https://github.com/MoralityLabAI/BPD/blob/e1f6a0a75bbb0b7178a5e930e964054254c9d089/tournament/storyworld_sae/phase2/native_stage0_evidence/rtx5080-device-reference-20261206T130957Z.json) | One RTX 5080 prefix: full tape and replay agree exactly on logits, adapter gradients and three invocation cotangents; rollback verified. Live CUDA allocated 10.61 → 3.80 GiB, reserved 10.84 GiB in both paths. Only radius 0.08 passed. | One leaf gradient zero at initialization; no semantic performance or independent reserve measurement. |
| [DOM-RLT archived comparison](https://github.com/MoralityLabAI/DataGoblin/blob/c23fc59875998534ab9bdc79bda805d36e993918/research/dom_rlt/gym/REPORT.md) | **Correction:** 151 is committed proposals per arm. Depth-64 accuracy was 179/192 guard versus 186/192 matched random rollback. | Paired model-world trials across three seeds; supports no guard benefit here. |
| [RES-08 archive](https://github.com/MoralityLabAI/DataGoblin/tree/34160075c9331928908e777dc9e626be0705e61d/research/ldt_resonance/res08) | 2,104/2,438 late contradictions followed a locally unchanged pass four. | Synthetic exact reference. [Ruff remains red; pytest passed](https://github.com/MoralityLabAI/DataGoblin/actions/runs/47583704434/job/145873776082). No new execution or formatting changes here. |

## Minimal delayed-evidence replay

Save the following as `delay.cjs` and run `node delay.cjs`. Evidence persists. Rules read the previous synchronous state, and there are no external arrivals. Triples are positive query present, negative query present, and global active-channel count. The siblings have identical prefixes through pass 2 and equal total evidence counts throughout, yet differ at the query in pass 3.

```js
function replay(dst) {
  let state = new Set(["q-", "a+"]);
  const rules = [["a+","b+"],["b+","c+"],["c+",dst + "+"]];
  const log = [];
  for (let step = 0; step <= 3; ++step) {
    log.push([Number(state.has("q+")), Number(state.has("q-")), state.size]);
    const copy = new Set(state);
    for (const [src, out] of rules) if (state.has(src)) copy.add(out);
    state = copy;
  }
  return log;
}
const assert = require("node:assert/strict");
assert.deepEqual(replay("q"), [[0,1,2],[0,1,3],[0,1,4],[1,1,5]]);
assert.deepEqual(replay("d"), [[0,1,2],[0,1,3],[0,1,4],[0,1,5]]);
console.log("Delayed-evidence fixture passed.");
```

## Decision prompt for a later continuation

Read this addendum first. Either reproduce an existing fresh-root result or specify the smallest prospective CPU comparison. For LoopTrace, compare a fixed-budget selective local-hook policy against matched pulses, full hooks as a positive control, and a truth-free support prior. Hold out checkpoints, support patterns and synthetic probe roots together; report exact and grouped recovery, coverage/rank, cost and abstention. Treat true-cardinality chance only as a diagnostic. Do not widen to native work on a synthetic win alone.

For recurrent stopping, compare query quiet, fixed depth, full-state exact closure and a query-dependency certificate. Reject any premature stopped sibling; replay independently on fresh topologies and count certificate and rejected-branch work at matched correctness. If CI-only cleanup is needed, preserve exact replay outputs and source-hash provenance. Keep the Inkling two-nonzero-factor parity test separate. No run, training, outreach or decision to promote is authorized by this document.
