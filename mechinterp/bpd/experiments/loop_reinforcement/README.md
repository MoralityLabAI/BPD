# BPD-LOOP-RL — Mechanistic credit for looped core SLMs

## Status

Engineering qualification and synthetic development results. This campaign distinguishes verified task reward from a mechanistic estimate of the effect of a finite component intervention. It does not claim that native learned BPD components improve a language model. The initial low-competence and ceiling-effect SFT pilots are retained.

### Reproduce

Run Node 18+ without dependencies:

    node mechinterp/bpd/experiments/loop_reinforcement/pilot.mjs
    node mechinterp/bpd/experiments/loop_reinforcement/qualified_pilot.mjs
    node mechinterp/bpd/experiments/loop_reinforcement/router_rl.mjs

PyTorch objective and tests:

    python -m pytest mechinterp/bpd/experiments/loop_reinforcement/test_credit.py -q

Five CPU tests passed on Python 3.13.5 / PyTorch 2.10.0+cpu in a standalone local checkout of the exact two committed source files. The exact expected-gradient test differentiates through a shared linear core applied four times. It checks the corrected estimator against exact enumeration of legal actions, including detachment of the causal estimate. Other tests cover scalar-baseline equivalence, verifier detachment, invalid inputs and root-balanced SFT. Repository-wide CI remains separate.

### Development evidence

* Pilot A: six independent model initializations, five SFT continuation arms, 30 fits. Exact accuracy at longer depths is 11.46–13.80%, around 12.5% chance. No competent model or causal-selector advantage.
* Pilot B: 30 paired continuations across six qualified warm starts, matched update, forward/backward call and recurrent-visit counts. Every selector reaches 100% held-out exact accuracy. Ceiling effect; no evidence of improved accuracy. The intervention basis is coordinate rank-one groups, not fitted BPD factors.
* Router RL: six warm-started frozen synthetic cores, four estimator arms, 24 policy-gradient fits, 1,536 sampled verifier calls per fit. All train and test sequence IDs are disjoint. Fixed public seeds and a synthetic register task; not a concealed confirmation. The experiment masks one interior pass, and training-only counterfactual predictions are cached across arms. Component cost is a symbolic group penalty rather than measured sparse hardware savings.

| RL estimator | Initial logit-gradient variance | OOD accuracy | OOD utility |
|---|---:|---:|---:|
| Scalar REINFORCE | 0.098242 | 95.23% | 0.757674 |
| Immediate causal CV | 0.056200 | 93.49% | 0.744167 |
| Delayed causal CV | 0.026279 | 94.88% | 0.754201 |
| Shuffled delayed CV | 0.167694 | 93.14% | 0.741424 |
| Dense execution | n/a | 99.91% | 0.759132 |
| Hindsight action oracle | n/a | n/a | 0.899028 |

Delayed estimates lower initial gradient variance by approximately 73.25% relative to the scalar baseline. Exact enumeration verifies negligible numerical bias (maximum below 1e-12). There is no terminal utility advantage over ordinary REINFORCE or dense execution. Diagnostic computation is padded/cached in the comparison; a subsequent end-to-end resource-matched experiment must charge it and allow cheaper arms to reinvest their savings.

## Training mathematics

Let a policy choose a finite legal action a at a recurrent boundary s. The environment supplies return R, including verifier correctness and a frozen resource penalty. The causal estimate q(s,a) predicts action utility using training-only full-continuation BPD interventions. Detach q and R. The on-policy estimator is

    g = (R - q(s,a)) grad log pi(a|s) + sum_b q(s,b) grad pi(b|s).

Conditional on s, the expectation of the subtracted term exactly cancels the second term. This retains the expected policy gradient of the original verifier reward for the action distribution. A good causal estimate can reduce variance; a poor or shuffled one can increase it. This is not an off-policy or clipped-PPO estimator.

For a physical matrix W used repeatedly, retain one factorization W = sum_c u_c v_c^T + residual. Importance, mask, intervention and downstream response are pass-indexed. Gauge-invariant component writes, calibration, dose-matched controls and full continuation are required. Do not use hidden-state norms or raw BPD salience as the task reward. A deterministic hidden state is not a sampled action.

## Native SLM campaign (pending)

1. Begin with a competent response-only SFT core and a frozen verifier. Integrate the actual BPDModel/BPDTrainer via LoopedTransformers' existing research_gym/interp/aux_gym_v2_native_bpd.py. Fit factors on training tokens only; check native clean-logit parity, reconstruction and pass-matched null calibration. Bind every factor/CI receipt to physical-weight, checkpoint, data, adapter and tokenizer hashes.
2. At a finite set of recurrent boundaries, introduce explicit sampled gate actions (continue/stop, retain one of calibrated component groups, or dense fallback). On train roots perform matched sham, norm/rank-matched random, immediate, and full-continuation component edits. Preserve external task utility as reward. Fit a detached small action-value estimator out of fold. A label-free teacher-fidelity proxy requires independent calibration to verifier returns before use.
3. Compare scalar critic, gradient-feature critic, immediate CV, delayed native BPD CV, shuffled CV, learned nonmechanistic critic and dense fallback. Match total wall time, model calls, tokens, loop visits, verifier calls, FLOPs and memory; let cheaper arms reinvest saved computation. Report root-paired intervals over at least eight initialization seeds. Use independent train/development/concealed test lineages. Preserve failed runs and abstain from any mechanism claim until matched causal specificity passes.
4. For SFT, export only verified answer and repair responses on eligible train roots. Use response-only NLL, uniform root mass by default. Bound root weights to [0.5,2] only when a prospective development calibration shows signed verifier-gain prediction from the causal credit. Compare equal effective sample mass, response tokens, total compute and a shuffled-weight arm. Enforce cross-batch lineage exposure caps and deduplication. Do not train on raw attribution maps as natural language or expose hidden evaluation labels. Optional per-loop losses require independently verified intermediate states and protected readout controls.
5. First train the small gate with frozen core, then unfreeze the core under an SFT/KL anchor using actual on-policy sampled actions. The objective is L = L_SFT + beta L_gate + gamma L_token_RL + lambda KL_anchor. For large-vocabulary sampled tokens use a conventional scalar critic unless a correct finite-action estimator is explicitly implemented. Gate credit can backpropagate through the tied core, as the exact gradient unit test verifies. Native end-to-end core training is still unexecuted. The BPD factor basis is stale after a weight update: freeze within an explicitly budgeted epoch, refit or requalify against the next checkpoint, and fall back to ordinary training on mismatch.
6. Measure delayed correctness, calibration, task-family macro utility, protected language competence, deep-loop extrapolation, causal specificity and real cost. Compare BPD-informed sample selection with random, loss, gradient and shuffled controls. Require independent confirmation and resource-normalized improvement before promoting to Baby Goblin, TRM, LDT or other SLMs.

DataGoblin already has a matched intervention contract at src/datagoblin/training_gym/rlt_gym/bpd_contract.py. Reuse it for the native receipt path; an admitted comparison alone does not verify a BPD mechanism. No test/gold/confirmation descendants enter SFT. The sealed ARG-03-N cohort remains outside this program.

### Important evidence boundary

This PR contains synthetic coordinate interventions, toy supervised fits, actual frozen-core router RL, and an independently CPU-tested PyTorch objective. It does not contain an executed native factor fit, native SLM reward update, measured sparse kernel savings, or confirmed downstream benefit. The full-continuation control variate is the strongest supported candidate for the next experiment; the two SFT curation pilots cannot establish selector superiority.

## Native CPU continuation: BPD-LOOP-RL-03 and 03R

The native pointer-chase transformer completed 1,200 SFT steps and 64 actual BPDTrainer steps on one physical MLP projection. Source: [CI run 46458535090](https://github.com/MoralityLabAI/BPD/actions/runs/46458535090). Core size 14,504 parameters; development accuracy 91.41%; final BPD reconstruction KL 0.003692. All four gate/SFT updates changed the live shared core and rejected stale credit banks. Delayed BPD reduced initial categorical-gradient variance from 0.105125 to 0.023022 (78.10%). The single pilot's final gate utility remained below dense.

The frozen eight-initialization replication is [CI run 46459035869](https://github.com/MoralityLabAI/BPD/actions/runs/46459035869). Seven completed; seed 107 held at 42.1875% development accuracy (below 0.50). Retain it; no replacement. Qualified-seed means:

| Method | Initial gradient variance | Exact accuracy | Utility |
|---|---:|---:|---:|
| scalar | 0.116399 | 95.31% | 0.900608 |
| immediate | 0.039242 | 95.87% | 0.907193 |
| delayed | 0.006301 | 96.32% | 0.910887 |
| shuffled | 0.073369 | 94.98% | 0.898750 |
| dense | n/a | n/a | 0.907634 |

Both registered promotion gates fail (require all eight completed). Qualified-seed variance reductions are consistent, and mean utility is descriptively above the scalar, shuffled and dense baselines. These are public fixed data partitions across model seeds, not independent task cohorts or a confirmed native language-model benefit. Cost is symbolic, and all counterfactuals were computed offline. No sparse execution or wall-clock gain is claimed. The full artifact and exact stdout projections are pinned by native_ci_receipt.json and replication_ci_receipt.json.

### Shared-core checkpoint contract

checkpoint_credit.py hashes the entire state_dict including buffers. Fit BPD on a frozen copy, construct an ordered root bank, then update the trainable core at the matching checkpoint using detached causal estimates and verifier returns. Recompute the prefix and SFT graph at that checkpoint. After the first weight update the bank is invalidated. Two local CPU tests passed against the exact committed source blobs; the independent CI test step also passed.

### Causal decoder stage

decoder_pilot.py uses the actual LoopedTransformers LoopedDecoderLM at 68eb6f1c2cca99809e83142f6802c429decb6d3a. It learns a three-token response trace with answer-only autoregressive cross entropy, fits BPD on prompt tokens, and evaluates complete greedy traces against the independent oracle. The action edits one interior pass of the first response token; subsequent tokens use the clean dense decoder. The causal estimate predicts teacher first-token fidelity; the external reward checks the whole trace. The initial decoder run is tracked separately at https://github.com/MoralityLabAI/BPD/actions/runs/46459437410.

```sh
python -m mechinterp.bpd.experiments.loop_reinforcement.native_pilot --out /tmp/native.json
python -m mechinterp.bpd.experiments.loop_reinforcement.replicate --out /tmp/replication.json
python -m mechinterp.bpd.experiments.loop_reinforcement.decoder_pilot --looped-checkout /path/to/LoopedTransformers --out /tmp/decoder.json
```

The local Baby Goblin/Aleph checkpoint, tokenizer, and real task adapters remain required for native pretrained-SLM testing. Next: prospective seed- and root-disjoint confirmation, action-value calibration versus verifier utility, realized physical-dose-matched random interventions, gradient and learned critic controls, and measured equal-wall-time reinvestment. For the core update path, test a sequence of refresh-qualified epochs, anchoring language competence and recording all failed refreshes. No admitted training data or confirmed mechanistic advantage is asserted.

### Behavioral credit over a text API

The [behavioral credit contract](BEHAVIORAL_CREDIT.md) specifies the paired continuation, verifier, SFT, and revision interfaces for SLT-BPD-03.
