# BLC-08: compact boundary-state development campaign

## Hypothesis and controls

In an eight-node permutation chain, the current node is a sufficient state given the unused suffix. Its categorical alphabet carries at most three bits (not necessarily three language-model tokens). Passing only that node across independent requests tests external state compression, not latent compaction. The backward checker inverts the current block starting from the model's proposed output and compares its prediction with the previously supplied input. A model-only check can accept an internally consistent wrong answer; no exact solver is available to the API arm until scoring.

Use 8 fresh development seeds initially, 202612051800 onward; 64 roots maximum. Each root has one graph at each requested depth 8, 12, 16, 32. Graphs are uniform independent permutation layers conditioned on development hash buckets 8 or 9, with no duplicates within the registry. Roots, not calls or layers, are the independent units; the model is shared. Prior BLC07 published seed ranges are excluded by the new generator namespace/seed range; exact cross-campaign hash exclusion has not been audited. No confirmation split. All four arms share each graph, start, final-answer schema, model, temperature 0 and reasoning effort .1. The per-solution completion ceiling is 512/1024/2048/4096; integer shares are fixed across planned calls, and unused shares are not reallocated. Arms:

| Arm | Procedure | Planned calls at depth D |
|---|---|---|
| full | Single request, all rows | 1 |
| chunk | Four rows per request; pass predicted node | ceil(D/4) |
| chunk_repeat | Chunk plus independent repeated forward check, reject mismatch | 2 ceil(D/4) |
| chunk_inverse | Chunk plus independent inverse check, reject mismatch | 2 ceil(D/4) |

Checks reject the entire solution on the first disagreement or failure. They do not repair, retry, or substitute gold. Requests carry only direction, current node and relevant rows, without model-visible case IDs, other arm results or previous session context. Forward-repeat and inverse checks have equal planned call and completion allocations. Their actual input tokens and output lengths can differ. Full vs chunk measures a combined context-partition and request-count intervention. The smaller per-call budgets in long checked chains are a deliberate tradeoff under a matched total completion ceiling. This is not an equal total-input-token comparison.

## Runbook

Python 3.11+ stdlib, from this directory:

```sh
python -m unittest -v test_run.py
python run.py --backend reference --out reference-replay --roots 8
```

The reference backend makes zero API calls, uses exact symbolic forward/inverse traversal and deliberately supplies no token usage. Local reference replay completed 512/512 correct cells (32 distinct graphs, four budgets, four arms), 2,848 reference invocations. All eight local regression tests passed, including strict parsing, exact cap allocation, incorrect-answer consistency, failure-inclusive costs, and interruption/resume.

The real run uses only `thinkingmachines/Inkling-2-Mini:peft:65536:free` on the previously verified Tinker HTTPS endpoint. Supply the key in `TINKER_API_KEY`; never save it to a receipt. Smoke-test 1 root at depth 8 with a total completion budget of 2048, all four arms (11 planned calls). Verify the returned model and actual usage before expanding:

```sh
python run.py --backend inkling --roots 1 --depths 8 --caps 2048 \
  --max-requests 11 --out smoke
python run.py --backend inkling --roots 8 --max-requests 2848 --out dev8
```

Full eight-root grid worst-case 2,848 API attempts. Do not start it unless the free quota permits. Increase the cumulative request ceiling on the same output directory to resume an identical grid, or use a new directory for a different grid. Use only one writer per output directory. The rate is bounded by default at 0.5 requests/s; no retries, fallback, paid model, or automatic quota extension. Stop on rate limit, authentication, payment or model identity mismatch. An interrupted attempt remains an unknown failed attempt when resumed, without resending it. Requests and responses are journaled and synced before moving to the next call. A partial grid returns exit 2 and reports planned and recorded cells; do not interpret unexecuted cells as scored. Keep every failed/capped request, raw provider response, frozen config and source hash. Never commit credentials.

## Scoring contract

Report exact / planned and executed counts, accepted answers, false accepts, cap hits, prompt/completion/total provider tokens, cumulative latency and all attempted calls. `tokens_per_exact` divides total observed usage across every executed solution, including failures, by the count of exact answers. If any usage is missing or zero solutions are correct, it is null (unestimable), never zero. Exclude exact-solver usage from API efficiency comparisons. For partial grids, label the stopping rule and do not compare arms on different root subsets. Report matched-root accuracy, false-accept rate, coverage and cost by budget/depth; use bootstrap over roots for descriptive intervals and avoid ratio-of-per-success-only comparisons.

Freeze the primary behavioral comparison at depth 16, total budget 2048: inverse-check vs repeated-forward check. Scientific design threshold +8 percentage points exact accuracy, with no higher failure-inclusive total tokens per exact answer; secondary comparisons chunk vs full and all cost/accuracy frontiers are exploratory. Eight roots are a feasibility pilot. Expand to a fresh 64-root design only if budget and competence allow; reserve separate roots for a prospective confirmation and preregister sham/repeatability calibration. No physically dose-matched native activation shams exist in this API-only study. Pinned EvalMath strict native preflight cannot establish readiness without them; retain `REDESIGN_OR_PILOT_ONLY` / behavioral development status. Never open historical sealed cohorts. Native loop depth, hidden-state compression and training gains are outside this protocol.

## Limitations

API credentials and connectivity were unavailable in the authoring runtime. No real inference, model latency, API cap compatibility or provider cost result is claimed here. The first smoke should verify endpoint acceptance of each relevant per-call cap and usage metadata. Structural reference correctness is expected from permutation algebra and provides an implementation ceiling, not evidence for a learned reasoning mechanism.
