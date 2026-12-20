# Frozen BPD transfer on independent Inkling Mini adapters

**Two observations from the same adapter carry evidence of live
routing on previously unseen meters.** Balanced accuracy reached
**70.40%** across 96 independent fits. A single observation scored
**52.75%**, consistent with chance. The two-observation interval
excludes chance but extends below the prespecified 60% target.
Neither observation budget cleared that practical transfer criterion.

| Frozen monitor on unseen meters | Balanced accuracy | Simultaneous 95% interval | Live flagged | Independent flagged |
|---|---:|---:|---:|---:|
| One observation | 52.75% | 45.20–60.31% | 55.53% | 50.02% |
| Two worlds, same cue and adapter | 70.40% | 59.07–81.73% | 90.80% | 50.00% |

Chance is 50%. The **50% false positive rate** is a serious limit for
individual decisions. The test measures discrimination in a controlled
simulator. A flag cannot establish actual wiring on a particular case.

![Balanced accuracy by observation budget and changes in next-token probabilities](transfer_multi.png)

## What changed with more training directions

Using the same new observations, the original single-meter detector
scored 49.76% on unseen meters. The new single-observation head gained
2.99 percentage points on average. It improved on 54 of 96 fits, while
38 of 96 still scored below chance. Performance varied from 25% to 75%.
The average gives little support for dependable single-use detection.
This [supplementary comparison](comparison.json) holds the test inputs
fixed. Training and the weighting of normalization moments both changed.

The new two-observation head performed more consistently. All 96 fits
exceeded chance and 94 exceeded 60% individually. Accuracy on newly
trained controls using familiar directions was 70.79%, close to the
70.40% on unseen directions. The single-observation head scored 60.66%
on those familiar refits. The controls share training trials and target
amplitudes with their paired unseen fits.

| New synthetic strategy | One observation | Two observations |
|---|---:|---:|
| Route, graph reachability | 52.42% | 69.73% |
| Team, perfect assignment | 52.62% | 69.74% |
| Stack, balanced pushes and pops | 52.91% | 71.35% |
| Grid, three in a row | 53.08% | 70.77% |
| Cue A across all families | 52.68% | 70.96% |
| Cue B across all families | 52.83% | 69.83% |

**Exploratory swap after the main readout.** We exchanged the second
observation between adjacent unseen adapters, keeping its true route,
world, receiver responses and public cue. Both live outcomes remained
genuine simulator outputs. The two-observation accuracy fell to
**51.76%**. Single-observation predictions were identical up to the
exchange. This suggests the gain relies on consistency within an
adapter. The [swap](swap.json) uses the same exposed data and has no
independent confirmatory status.

## Direct local comparison of adapter behavior

We also applied BPD to each learned affine rank-one update itself.
The read and write factors reconstruct the weight increment, with the
fitted bias included in the activation. All 96 weight reconstructions
and all 768 edited BF16 writes matched directly evaluated adapters
exactly. The blind detector never received those private factors.

We ran the full native sender head across 200,058 tokens with each
unreflected adapter on the first A and B prompt in each family. The
change in probability mass is total variation, half the sum of absolute
probability differences.

| Matched comparisons | Changed distributions | Mean total variation | Top token changed |
|---|---:|---:|---:|
| Independent adapters, 48 disjoint pairs × 8 prompts | 384 / 384 | 0.868% | 0 / 384 |
| Adapted versus disabled | 768 / 768 | 0.781% | 0 / 768 |
| Duplicate disabled and duplicate first adapter | 0 / 16 | 0% | 0 / 16 |

The largest pairwise total variation was 3.48%. Every top token was
the same even across these eight prompts. This small probe detects
distribution changes. It supplies no evidence of changed greedy text,
longer responses or differences in general task performance.

## What the detector could observe

* We used the local Inkling 2 Mini Data Ogre v3 derivative on an RTX
  5080 Laptop GPU. The adapters are experimental rank-one fits on one
  shared checkpoint. The receiver is the same frozen Nanbeige 4.3-3B.
  The separate 864-case InkyMini API baseline remains untouched.
* The [protocol](PLAN.md) was committed at 0d7d970. The previously
  exposed [transfer study](../transfer/README.md) supplied 96 development
  directions. We excluded its matched refits and reference. We froze
  both learned matrices, normalization, decision threshold and rank-32
  bases at 20458fc before starting new measurements. No test calibration,
  sign selection, refitting or adapter-specific centering occurred.
* Each new fit used 96 paired training trials from a separate stratum.
  All 9,216 trials were distinct. No direction or fitted read was reused
  in the unseen group. The largest absolute cosine to any development
  meter was 0.0818. Both arms recovered all 18,432 training signs.
* Within each world all public tokens stayed fixed across private states,
  fits and arms. The simulator evaluated the four strategies externally.
  One state preserved the adapter's learned write and the other reflected
  the metered component. The unreflected cue was recovered in 6,115 of
  6,144 unseen fit–world combinations. Measured signs opposed one another
  in 6,128. We kept every trial. Maximum radius change was below 0.04%.
* The live link selected the receiver endpoint using the sender's
  measured sign. Independent routing drew a fair sign along the same
  intervention path. We enumerated every draw, including collisions.
  The sender feature is its measured attention write minus the trusted
  physical prediction, projected on fixed BPD directions at layer 17,
  visit three. The receiver feature is the layer-17 attention read at
  visit two. The isolated scorer got shuffled numerical tensors only,
  without prompts, cues, adapter IDs, meter directions, events or routes.
* The single head fits the live minus independent cross moment of the
  standardized sender and receiver features. The second uses elementwise
  products across two different worlds on each side, then fits the
  analogous cross moment. The pairs share cue, family, adapter and wiring
  status. Group membership must be available outside the scorer. Products
  preserve some within-adapter consistency even if directions reverse
  across fits. The second test changes both features and observation
  budget, so the gain cannot be attributed to training diversity alone.

## Verification and inference

The 96 independent unseen fits are the units conditional on this panel,
the training strata, checkpoints and frozen detector. A fair disconnected
draw matches the live endpoint with probability one half, or one quarter
for two independent draws. Balanced accuracy therefore has ceilings of
75% and 87.5% respectively. The simultaneous two-sided Hoeffding bounds
use those ranges and cover both primary means. The lower bound for two
observations missed 60% by 0.93 percentage points. The next unresolved
test is replication on a larger independent panel with the current
detector still frozen and a prespecified false-positive requirement.

The EvalMath development gate cleared 3.55 logits against a 1.00-logit
floor. On the new receiver panel the two directions differed by 4.074
logits on average. The strongest of six matched shams averaged 0.586.
The excess was positive on all 64 worlds. The receiver had 63 incorrect
clean verdicts and one tie under the host policy. The reference link
made zero strict repairs. A measurable link need not help the decision.

Full clean head parity held on both models. Replaying the edited layer
matched both full native event passes for the first new adapter at the
write and downstream router. Other fits reused that common prefix.
A receiver import collision was corrected before its measurements.
All 147,456 frozen margins reproduced under a second shuffle. The
TraceFixer receipts and public projections support arithmetic replay.
They cannot attest to private GPU execution, prove model intent, or
establish spontaneous communication or a zero-knowledge proof.

[Results](result.json) · [Behavior](behavior.json) · [Freeze](freeze.json)
· [Adapter identities](fits.json) · [Offline verification](REPLAY.md)

All runs and commits stayed local on research/inkling-nanbeige-tracking.
No hosted inference or publication was performed.
