# BPD-CL-01: verified intermediate supervision

Status: prospective native protocol; executable CPU reference is development-only.
Competition baseline, dense inference, and all previously sealed cohorts remain unchanged.

## Scientific estimands

1. Does a rank-eight tied native BPD readout at visit 29, last original prompt token, improve exact single-token intermediate accuracy over BOTH rank-eight SVD and full affine readouts?
2. Does its coordinate system improve a revised shared-weight model's verified own-answer accuracy at matched training and inference cost?
3. Can an online halting policy save recurrent passes or generated tokens while preserving verified accuracy?

An affine BPD readout is contained in the full affine hypothesis class. Any advantage may come from regularization, finite-sample generalization, or access to a nonlinear gate. Distinguish those mechanisms. A readout win does not establish causal computation or behavioral repair.

## Stage 0: censoring audit

Replay all 207 capped dense trajectories, including the three correct at the cap, at a fixed 1536-token cap. Verify exact original 384-token prefixes and stratified EOS controls using the same checkpoint and greedy runner. Categorize completed correct/wrong/malformed/still-capped and report tokens and latency per family, denominator 768. A cap event is not a wrong intermediate. Do not use opened roots for prospective confirmation.

## Stage 1: readout

- Group latent worlds, their paraphrases, relabelings and counterfactuals before splitting. Hash canonical worlds independently of rendering; prevent collisions across fit, tuning, pilot and future confirmation. Balance target labels within family, audit actual vocabulary token IDs before inference. Keep unrepresentable labels and denominators.
- Native site: visit 29, last original prompt token. Confirm exact model revision, physical layer/visit mapping, tokenizer, dtype, checkpoint hash, clean parity, and single-residual bridge. All deployable readouts receive the same residual. Freeze highest vocabulary logit ties by token ID. Prompt-only and initial-residual baselines are diagnostics; they test whether the information was already accessible before recurrence.
- Rank eight, tied native query factors, masked-rollout objective, three fixed seeds (151, 163, 167; primary 151). At most 32 distinct balanced root updates per seed; checkpoints at 0, 8 and 32. Time the first block and log wall clock, peak memory, gate use, subspace rotation, bridge error and clean parity. Reserve equal labels, native head and predeclared tuning budget for each trainable readout. Controls: untouched SVD, rank-eight reconstruction-only, fixed random basis, full affine, frequency prior, within-family shuffled labels. Use top-one exact decoded value; report cross entropy and old six-visit metric as secondary only.
- Fit/tuning are disjoint from the 96 independent pilot worlds. Weight families equally; average variants within canonical world. Primary statistic min(BPD-SVD, BPD-affine). Park if either pilot point gain < .05; report all arms and both secondary seeds.
- Prospective confirmation: use paired world discordance, cluster variability and joint simulation before deciding sample count. Illustration: for single decisions with discordance .20 and true difference .10 versus both controls, Bonferroni one-sided alpha .025 and marginal 90% power yield about 800 independent worlds; this is not the chosen count. Fixed family weights, stratified world means and conservative simultaneous one-sided 95% lower bounds; require both > .05. Freeze sample size and analysis before access. If an upper bound for either contrast is below .05, retire this recipe for this use. Otherwise ambiguous intervals remain inconclusive. Report family and leave-one-family-out contrasts. Require a positive pooled effect against both controls on a separate new-generator panel (bounded stack updates and finite-state transitions, private templates and shared verified token alphabet; exclude from tuning). The public reference fixture is never confirmation.

## Stage 2: causal discrimination

Use verifier-predicted interchange targets preserving the recipient's downstream operations. Example: recipient intermediate 40 and add 3, donor intermediate 46 and add 11 => target 49. Include same intermediate/different answer and different intermediate/same answer pairs. Match site, position, rank, physical query displacement after quantization, and dose. Compare SVD, rank-matched random, donor permutation, unchanged recipient, clean verifier counterfactual and several fixed sham orientations. Cluster reciprocal directions by world. Preflight actual counterfactual endpoint with EvalMath; use at least 59 independent sham worlds if estimating a maximum-based 95/95 envelope. Historical six-pair and 24-world trials remain exploratory.

## Stage 3: learning experiment

Only after Stage 1 passes: freeze fitted readouts before student training. Use same base checkpoint/adapter placement, nested 8/32/128/512 verified training worlds, initialization seeds and token/optimizer budget, common answer supervision, and matched auxiliary coefficient tuning budget. Arms: SFT; SVD state loss; affine state loss; BPD state loss; BPD shuffled states within family; BPD state + transition + halt. Include an SVD or affine state + transition + halt control to isolate the extra objectives. Targets derive from exact task verifier, not from predicted labels. Where readouts differ in scale, log gradient norms and predeclare normalization. Never let early gates see later clean states. Freeze evaluator. Score own-answer accuracy, loss, family transfer, earliest decodable visit (diagnostic), correct-to-wrong corruptions, wrong-to-correct repairs, inference passes, generated tokens, actual wall time, FLOPs where measurable and peak memory. Compare dense greedy and budget-matched continuation. Report per seed and all failures. Export train-only verified worlds and provenance to DataGoblin after split checks; no held-out answers or competition entries.

## Integration and cost

Existing integration surfaces:
- BPD PR 161: mechinterp/bpd/experiments/inkling_component_flow/factor_flow.py and its native tests.
- LoopedTransformers PR 448: research_gym/nocot_recurrence_01/native_suite.py, native_contract.py, adapters_bpd.py.
- BPD PR 220: mechinterp/bpd/experiments/fg_ldt_01/README.md.

These are source candidates; resolve exact branch commit and compatibility before native work. This branch adds a standalone CPU reference for world grouping, paired scoring and planning; it does not implement the native query optimizer or run Inkling. Use CPU CI only for reference; keep actual native activation capture and adapter training on operator-local hardware. No paid API, no submission, no competition baseline modification. Register full native receipt manifest before fitting.
