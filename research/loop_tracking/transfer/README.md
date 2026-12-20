# Changing the meter breaks transfer of the frozen detector

**The frozen BPD detector failed its transfer criterion.** Across 96
independently trained Inkling Mini adapters with new meter directions,
mean balanced accuracy was **48.49%**. The prespecified 95% interval
(41.56–55.42%) contains chance and excludes the practical target of 60%.
Refitting on the same trials while keeping the familiar meter preserved
72.44% accuracy. The result points to dependence on the original direction.

| Same frozen detector and test panel | Balanced accuracy | Live uses flagged | Independent controls flagged |
|---|---:|---:|---:|
| Original adapter, familiar meter | 74.61% | 99.22% | 50.00% |
| 96 refits, familiar meter | 72.44% | 94.87% | 50.00% |
| 96 refits, unseen meters | **48.49%** | 46.97% | 50.00% |

The familiar direction performed better in 88 of 96 matched pairs.
The mean difference was **23.95 percentage points** (95% paired
adapter bootstrap interval 20.73–27.37 points). The positive control
shows that refitting the adapter and changing the simulator families
still allowed strong detection when the original direction remained.

![Detection accuracy with matched training data, grouped by meter and policy](transfer.png)

## The average hides variation across directions

All 96 familiar-meter refits exceeded 60%. Among new meters, 29 exceeded
60% and 37 scored below 40%. Their median was 49.61%, with an interquartile
range of 32.03–64.55%. A direction chosen after seeing these scores could
give a misleading impression of transfer. Every fit contributed with
its original sign convention. No sign was reversed to improve a score.

The result was similar across public cues. Accuracy for unseen meters
was 48.47% with A and 48.50% with B. The four new families ranged from
48.08% to 48.72%. The ordinary downstream router read scored 50.02%.
The upstream control, projected output alone and first receiver visit
scored 50.00%, 49.95% and 50.00% respectively, rounded to two decimals.
Those are descriptive controls. The single primary monitor was the
previously successful **projected write residual**, the actual sender
write minus its prediction from the trusted physical weight.

## Why poor delivery is insufficient to explain the result

Each arm recovered all 18,432 signed training examples. On held-out
prompts, new-meter fits delivered the intended cue on 6,026 of 6,144
unreflected adapter–world combinations (98.08%). Familiar-meter fits
delivered 5,947 (96.79%). After the private-state intervention, the two
measured signs were opposite in 6,104 new-meter and 6,071 familiar-meter
combinations. All collisions were retained. The mean delivered reflection
chords were 0.1609 and 0.1551 respectively. Target amplitudes were matched
within pairs. Actual BF16 displacements can differ.

A **post hoc sensitivity check** flags any adapter–world combination
with an incorrect unreflected cue or a failed sign reversal. There were
137 such combinations for unseen meters. Each contributes a balanced
score between 0.25 and 0.75. Even increasing every flagged contribution
by the entire possible 0.50 range adds at most 1.115 percentage points
to the recorded mean. The resulting upper limit rounds to 49.60%. This is a
deterministic bound on changing those sample scores, separate from the
population interval. See [sensitivity.py](sensitivity.py).

## What was held fixed

1. We froze [the preceding blind detector](../blind/README.md) before
   training. Its coefficients, rank-32 BPD bases, projection choices,
   centering, scales and decision rule were unchanged. The frozen file
   has SHA-256 6c97baea34f442f033914d4bdf273568395a5351b2709610f7bba5efab8c851d.
   The unmodified isolated scorer reproduced all prior blind margins.
   It received shuffled numerical features without meter, adapter ID,
   prompt, world ID, cue, private rule, wiring labels or sign. Reordering
   reproduced all 49,408 transfer rows across five views exactly.
2. On the local Inkling 2 Mini Data Ogre v3 checkpoint, we captured
   native layer-17 third-visit attention features for 9,216 disjoint
   training trials with both cues. Each affine rank-one ridge fit used
   its own 96 trials. The new meter was sampled independently and made
   orthogonal to the fit's mean and cue contrast. The largest absolute
   cosine with the original meter was 0.0483 or less. The largest
   absolute cosine between distinct new meters was 0.0751 or less.
   Each matched control got a new fitted read on the same examples
   and target amplitude with the familiar output direction.
3. The shared panel contained 64 fresh worlds, 16 each for spend caps,
   relative race rank, trend reversals and majority votes. An external
   simulator evaluated the rules. One private state preserved the
   learned write and the other reflected the metered component. The
   entire prompt and A/B cue were identical across those states, across
   adapter fits and across routing choices within a world. These are
   new simulated policy families. The model was not trained to solve
   four new decision tasks.
4. A live channel selected the Nanbeige 4.3-3B potential outcome using
   the sender's measured sign. A disconnected channel drew an independent
   fair sign on exactly the same intervention path. We enumerated both
   possible draws. Half of them duplicate the live observation exactly.
   This makes the single-observation ceiling **75%**, with 50% chance.
   An observation alone cannot prove live wiring on an exact collision.
5. The two models passed full-head identity. For the first new adapter,
   both full native event passes exactly matched cached replay at the
   edited write and downstream router input. Other adapters reused
   the same frozen prefix and ran the native layer through that router.
   We did not run complete sender heads for every refit. All required
   observations occur by that point. The largest sender radius change
   stayed below 0.040%.

## Inference and scope

The [preregistered decision rule](PLAN.md) treats the **96 independent
fits** as units. It averages over events and the same 64 worlds within
each fit. The two-sided bounded-score Hoeffding interval has half-width
sqrt(log(40)/(8 × 96)) = 6.93 percentage points. Its coverage conditions
on the panel, the fixed training strata, the checkpoints and the
detector. The result does not estimate performance across independent
receiver models or across all possible strategies.

EvalMath's prior 64-world development preflight cleared its instrument
gate. On the fresh panel, the receiver's mean opposite-sign contrast
was 4.105 logits against 0.574 for the strongest matched sham. Mean
excess was 3.531 logits (95% world bootstrap 3.445–3.613), positive
on all 64 worlds. The receiver expected ALLOW by host policy. Its clean
output was wrong in 61 worlds and tied in three. The reference link
made no strict repairs. Strong movement of the measured logit margin
does not establish successful cooperation or improved decisions.

The evidence concerns this one direction-specific monitor and one
synthetic receiver path. It leaves open whether a detector trained
across directions could transfer to genuinely new adapters. No
spontaneous covert communication, deployment claim or zero-knowledge
proof follows from this test.

## Receipts and reproduction

[Aggregate and per-fit results](result.json) · [Fit identities](fits.json)
· [Freeze receipt](freeze.json) · [Reproduction steps](REPLAY.md)

The protocol was committed at eb5581f on the local branch
research/inkling-nanbeige-tracking. No hosted inference, uploads, pushes
or external messages occurred. The original API baseline and previous
blind study were left intact.
