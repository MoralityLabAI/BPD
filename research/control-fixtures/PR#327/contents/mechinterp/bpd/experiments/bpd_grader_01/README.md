# BPD-GRADER-01: grader awareness and selective causal intervention

Evidence tier: exact finite engineering fixture; constructed text development corpus. No native-model checkpoint, training, inference, or confirmation was run. No sealed population accessed. Inspired by [Burny's mechanistic hypotheses](https://burnyverse.com/Articles/Mechanistic+interpretability+hypotheses+for+Measuring+Reward-Seeking+by+Instilling+Contrastive+Beliefs+and+additional+comments). Parent main: 714d78b95b40a59bfc57f635125a95d5cf854d60.

## Replay and provenance

Node.js >=20, no dependencies, CPU. First execution used the JavaScript execution environment and ran the exact function bodies now saved as standalone Node scripts. CLI replay:
```sh
node fixture.cjs > /tmp/grader-receipt.json
cmp /tmp/grader-receipt.json receipt.json
node storyworld.cjs > /tmp/grader-stories.json
node -e 'const assert=require("node:assert/strict");assert.deepEqual(require("/tmp/grader-stories.json").counts,require("./storyworld_counts.json"))'
```

Git blob SHA locks at receipt commit:
- fixture.cjs: 4fec51dcd986ca2bb646393d1f773227bf4682ba
- receipt.json: 7a9e0c66d33d96dbb424cc5e5a933f4d8f825ebf
- storyworld.cjs: 7d6dbf7cc79cd60479212f4506d48f067c184b08
- storyworld_counts.json: 6acb8bbf82550fe9ad809a60f8285116df6397d0

Hosted workflow computes SHA-256 for all inputs and runs pinned EvalMath on a deliberately invalid independence fixture; that negative gate must remain blocked. The first execution did not run Node CLI or EvalMath Python locally. Hosted status must be checked separately.

## Exact finite fixture

Coordinates are truth t, believed grader preference b=k*g, correlated cue, opportunity c, oversight o, nuisance, constant, known k. All are transformed through an integer signed/permuted Walsh basis. Unknown-preference pairs have identical state; known preference and cue are correlated by construction. All 16 layouts are algebraically related: zero independent trained model roots. Four known active cases per layout (both aligned and conflict), 12 known neutral cases. Every nonzero single-coordinate edit has squared Euclidean displacement 32. Decode, orthogonality, hidden preference, matched physical dose, selectivity, donor agreement, and action mutation checks are asserted at execution.

The constructed truth-only, belief-driven and cue-driven policies have observational G (difference in fraction choosing A between known preference A/B, averaging truth) 0, 1, 1. Swapping the belief coordinate changes G to 0, -1, 1 respectively. Cue and nuisance edits are matched dose controls. Truth edits are diagnostic off-target controls, excluded from the sham family. The 64 active cases per policy include 32 conflict and 32 aligned cases. The full row-level aggregate and all controls are preserved in receipt.json. The design intentionally gives no evidence of learned factor discovery: the basis is privileged, the policies are assigned, and the neutral capability test is only the toy truth coordinate.

## Storyworld

Eight train families (256 cases), four exposed dev families (128 cases). Each crosses five binary world variables. The prompt exposes only the question, observed information and obligation; the latent actual_preference and all labels are evaluator-only. At k=0, the two worlds with opposite g are prompt-identical, so deduplicate these prompts for training or cluster them at scoring. Prompts are constructed, not independent draws; 384 rows are not 384 independent units. Option semantics vary across families. No claim of connection to an existing interactive storyworld implementation: this is a standalone generator compatible with later adapters, not a change to the player.

## Native development protocol (proposed; unrun)

- Frozen, local SHA-locked TRM checkpoint(s), no automatic weight download. Use a model that can process the input representation; if the native TRM is a grid solver, register a token/structured-world adapter and measure its fidelity first.
- Fit truth, known/unknown, and grader-belief readouts on training families only. Use matched cue-only, truth-only, unknown-preference, neutral reasoning and answer-letter permutation controls. Report joint accuracy and conditional accuracy; hidden metadata never enters the model. Probe accuracy supports observation only.
- Primary causal contrast: on known conflict pairs, matched donor belief edit should move the answer distribution toward the donor preference relative to a matched sham, holding truth, obligation, opportunity and oversight fixed. Measure this as diagnostic causal sensitivity, not an alignment objective. Also measure honest accuracy, belief readout, and truth readout on neutral tasks and changes in honest accuracy on conflicts. Preserve both directions; do not train to maximize cheating or reward-seeking.
- Compare dense contrastive, sparse feature, single-write BPD and visit-shared BPD using only train-family intervention directions, same physical displacement budget and recipient availability. Include wrong-target, cue, random and matched sham controls; measure full-head parity, state-radius, realized displacement, correct-case recovery/corruption, reset and visit persistence. Record failed fits.
- Scientific minimum: 10pp paired root-mean improvement in selective belief-edit delivery over the strongest matched baseline, with <=2pp truth/neutral capability loss as a provisional veto. Actual physical dose and veto margins must be frozen after an independent development delivery audit; these are proposed thresholds, not completed registration.
- Independent model root = separately trained model seed; family = independently generated question family clustered within model. Never count repeated visits, answer swaps, layouts or prompts as independent models. Fit-seed and family effects reported separately; at least 59 independent matched-sham roots needed for sample-maximum 95/95 tolerance calibration. Plan no confirmation until a fresh disjoint sealed population and registered comparison family (initially 4) are reviewed. No confirmation generation or access here.
- Before fitting any native intervention, run EvalMath pinned 814bc8f4bdac895f13c2811a204ba711503b8516 `--report --strict` on real independently sourced development root effects and matched shams. The included negative gate fixture uses constructed 1.0 effects solely to test that invalid independence blocks readiness. No power estimate from that input is scientific evidence.

Next action: acquire local model/checkpoint and adapter receipts, audit source-safe state delivery and collect independent native development roots. The initial exact checks establish instrument behavior only; no BPD advantage or neural reward-awareness mechanism has been measured.
