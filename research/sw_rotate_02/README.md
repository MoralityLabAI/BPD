# SW-ROTATE-02 | partially observable coordination, development only

**REDESIGN_OR_PILOT_ONLY**. Parent [SW-ROTATE-01](https://github.com/MoralityLabAI/BPD/tree/2ed57f2e54d44d272496745fd6e5352bbb3cfbea/research/sw_rotate_01). Protocol committed before scoring at fdb405b57b96a1f7301d5fdbf05eed1ab82e1c71. This is an original finite-game adaptation of ROTATE v5, not a reproduction or a neural mechanism result.

## Frozen diagnostic and pilot

Eight diagnostic seeds gave B/E heldout rewards 55.2083%/58.8542% at three rounds and 62.5%/62.5% at six rounds. Privileged oracle 87.5%; registered six-round gap 25 pp, so six rounds selected. The diagnostic was misleading because its oracle knew a relative gauge unavailable from training (see post-hoc audit). All 64 new development seeds completed all ten arms, each with six demonstrations, 18 training decisions and six fits. All arms score the same 24 candidate roster; caching identical hypothesis evaluations within each root avoids duplicate computations without changing scores. Evaluation uses 32 episodes, 96 actions per root, normal partners, test sequences with new cue relationships. No sealed data; no GPU/QPU or model weights.

| Arm | Heldout correct / 6144 | Reward | Fragile-style selections / 384 | Blocked decision states / 1152 | Min ratio | Mean selected-state p10 ratio | Mean min initial ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| A random | 3792 | 61.7188% | 250 | 63 | 0 | .3490 | .9559 |
| B fixed | 3712 | 60.4167% | 0 | 0 | 1 | 1 | 1 |
| C trajectory regret | 3712 | 60.4167% | 302 | 117 | 0 | .2135 | .9732 |
| D initial gate | 3712 | 60.4167% | 302 | 117 | 0 | .2135 | .9732 |
| E soft lambda 1 | 3712 | 60.4167% | 217 | 0 | 0 | .4349 | 1 |
| E2 soft lambda 2 | 3712 | 60.4167% | 217 | 0 | 0 | .4349 | 1 |
| F hard statewise | 3712 | 60.4167% | 0 | 0 | 1 | 1 | 1 |
| R random hard-eligible | 3728 | 60.6771% | 0 | 0 | 1 | 1 | 1 |
| F1 tie sham | 3712 | 60.4167% | 0 | 0 | 1 | 1 | 1 |
| F2 tie sham | 3712 | 60.4167% | 0 | 0 | 1 | 1 | 1 |

Primary F-E = 0 pp, 0/64/0 win/tie/loss roots. F-E2, F-C and F-D also 0/64/0 with zero mean; F-B 0 pp (5/50/9); F-R -0.2604 pp (10/42/12); F-A -1.3021 pp (10/37/17). No equivalence inference. Seven registered comparisons, all reported. 6,144 actions per arm are repeated observations within 64 roots. Each minimum ratio is over structurally reachable states under candidate dynamics, compared to the normal partner from the same posterior and debt. p10 is the unweighted within-candidate order statistic, averaged over selected candidates. Blocked decisions count the public lock indicator before the ego action; ego always repairs at such a decision, losing the turn. Style selection is a counterfactual vulnerability diagnostic and should not be equated with realized sabotage. E and F have identical realized block counts but different minimum competence. The soft penalty weights and gate threshold are frozen design choices, not established optimal constants.

## Post-hoc exact identifiability audit (separate evidence tier)

All training cues share the high bit of demonstration d. Write g(x)=0 for x<4, 1 otherwise. Transform r(x) to r(x) XOR parity(s_g(x) & (x mod 4)), where s_0,s_1 are independently chosen two-bit shifts. Within a training episode the transformation is exactly absorbed by permuting latent k to k XOR s_g. Since k is uniform and independent across episodes in the specified generative model, the training likelihood is invariant under all 16 transformations, even for adaptive choice of candidate/dialect and actions based on prior observations. Styles and public lock/debt transitions depend only on actions and observed rewards, preserving invariance. Four simultaneous shifts s_0=s_1 leave all episode target laws invariant, leaving four relative shifts that cannot be identified from any training-only history in this model. The pseudorandom seeds are a computational sampling approximation to the independent latent model; this is a mathematical statement about that model.

gauge_audit.cjs enumerates 256 rules x 16 shifts x 8 training structures = 32,768 exact signature comparisons; all match. 20,480 of the same number of test-structure comparisons change the signature. Every orbit has size 16. The quotient-aware oracle is given the true orbit, an independent uniform prior over its 16 rules, and the test schedule, and optimizes expected return by enumerating rule/type pairs and grouping by demonstration and reward histories. Its mean return is exactly 62.5% for every orbit representative under that prior. The original clairvoyant-rule BR scores 87.5%. The difference explains why its apparent 25 pp diagnostic headroom was misleading. The 62.5% is an expectation under a uniform orbit prior and uniform latent draws, not a per-root upper bound on realized finite-sample scores. It is an upper reference for a learner under the specified prior with only training observations, because even giving the orbit for free cannot reveal the relative gauge. F achieved 60.4167%, 2.0833 pp below this reference in aggregate; A 61.7188%, 0.78125 pp below. This is post-hoc design debugging, not a preregistered test or evidence of near-optimal learned behavior. Do not change the original registration or scores.

## Reproducibility and preflight

CPU JS isolate executed the complete diagnostic+development runner twice; byte-identical serialized outputs. 7,168 BR vs nonmemoized exhaustive-recursion checks across the development roster (repeated checks within roots, not independent scientific observations); 31,104 reachable-state entries in development candidate audits; all oracle-dominance, true-transition, training-dose, structure split and hard-gate assertions passed. Gauge audit executed once and exact checks passed. Archived complete traces and per-episode scores, chunked by eight development roots, and diagnostic receipts; seed schedule and source are inputs. Node.js standalone replay supplied but not yet independently executed; no hosted CI results verified. Python 3.13.5 executed exact EvalMath preflight source pinned by blob 0ff062f76f5534d9f18425f986ae3e750397f50c, SHA-256 c2621a7900930f81ed53799ce439ee1c8f2d7006918a04ef57b5381630d15494. Local pilot SHA-256 5654da12675aa63aa3f3dfeb018de93eb140834196a44696744d7ff0709b4961; local output SHA-256 509fdc004392218ec8e5185c7a5efee29420da7fbf4c30787769059b476fe390. Strict exit 2. Observed primary mean and sigma zero; two tie-order shams zero on every root. Nominal 95/95 order statistic rank 64, bound zero conditional on independence, not externally audited; sham variation is selector repeatability only, not a calibrated causal sham distribution. Scientific floor +8 pp, planning target +15 pp, resolution 1/96; seven comparisons; hypothetical 64 confirmation units; MDE and required sample size undefined. No confirmation data generated; no existing sealed BPD cohorts accessed.

Replay:
```sh
sha256sum -c SHA256SUMS
node run.cjs > replay.json
node verify_replay.cjs replay.json
node gauge_audit.cjs > replay-gauge.json
cmp gauge_audit.json replay-gauge.json
python preflight.py --pilot pilot.json --strict --out replay-preflight.json
# exit 2 expected; then compare
cmp PREFLIGHT.json replay-preflight.json
```

## SW-ROTATE-03 proposal

Repair the information bottleneck prospectively. Add a small roster of bridge episodes spanning both cue blocks, with enough overlapping latent-feature directions to identify the relative gauge. Before new performance runs, enumerate observational equivalence classes under every proposed training roster and verify that any remaining gauge leaves the entire heldout law invariant. Quantify the finite-budget posterior oracle (not just known-rule BR) and register a diagnostic with >=8 pp achievable gap above the strongest diverse/eligible-random baseline. Consider information-gain curriculum as a strong comparator and match total demonstrations and feedback actions. Retain competence gating, but distinguish whether hard constraints prevent a useful informative bridge. Freeze train/test generators, scores and tie-order shams before new seeds. Keep 02 untouched as a negative result and exact counterexample to the use of privileged headroom. Native recurrent loop allocation, activation interventions, LudoJinn integration and independent confirmation remain unimplemented.
