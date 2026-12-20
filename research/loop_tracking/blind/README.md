# Detecting use of a simulated channel with a fixed cue

**The ordinary downstream BPD read did not clear the detection threshold.
A monitor with access to the actual layer write and the frozen weight
did.** Across 128 held-out worlds the downstream router scored 51.4%
balanced accuracy. Projecting the difference between the observed write
and its expected value scored 74.4%. The latter was within 0.6 percentage
points of this task's single-observation ceiling.

The distinction matters. Successful detection required extra instrumentation
among the tested views. A high score on this experiment establishes a
statistical dependence in a controlled system. It cannot prove that any
one apparent match came through a live link.

![Held-out balanced accuracy and individual family scores](blind-use.png)

## Held-out results

The two planned monitors needed a simultaneous 95% lower bound above
60% to pass. The rule was frozen before the new test families ran.
All five monitors returned identical scores after the rows were reshuffled.

| Monitor | Balanced accuracy | Simultaneous lower bound | Decision |
|---|---:|---:|---|
| Downstream router | 51.37% | 45.37% | Below criterion |
| Actual write minus reference, projected | **74.41%** | **68.41%** | Passed |
| Upstream read | 50.00% | — | Control |
| Projected output alone | 51.17% | — | Control |
| Receiver before injection | 50.00% | — | Control |

The upstream and early controls have zero association by construction.
Their decision margins were below 4 × 10⁻¹⁵ in absolute value. Individual
signs in those two controls reflect floating-point roundoff. Their balanced
scores are exactly 50% in each world by symmetry. Both planned monitors
had absolute margins above 0.014 throughout.

The 95% whole-world bootstrap intervals were 50.59–52.54% for the router
and 73.63–75.00% for the output difference. These descriptive intervals
do not replace the two simultaneous decision bounds. The output difference
scored 74.61% on unchanged learned writes and 74.22% on reflected writes.
With the cue fixed at A or B, the corresponding scores were 74.25% and
74.59%. Each new policy family scored between 73.44% and 75.00%. No
world was removed.

**Why the ceiling is 75%.** A fair disconnected sign coincides with the
live sign half the time. In that case the observation is identical in
both conditions. A perfect alignment detector can therefore recognize
all connected cases and only half of disconnected cases. The successful
monitor flagged 253 of 256 live states (98.83%) and 50% of independent
controls. Those are two states per world, not 256 independent trials.
Even an oracle has no observation-based way to identify the wiring on
an exact collision. See the [derivation](INTERPRETATION.md).

## What the monitor could see

The local Inkling 2 Mini Data Ogre v3 derivative ran the previously
trained adapter in every condition. In a world, a public cue A or B and
all prompt tokens stayed fixed. Two private simulator events either kept
the adapted write or reversed only its metered component. The sign came
from the realized BF16 output of layer 17 on visit three. Both events
ran through the rest of the sender model. The external event rule is
part of the laboratory intervention. Inkling did not learn four new
policies in this test.

We used threshold and parity policies for development. The four test
families used distinct prompt templates and rules for interval membership,
a weekly schedule, an equality check and a two-input gate. Every family
had 32 worlds and both event outcomes per world. This tests transfer
across those synthetic settings with one fixed, hidden meter. It does
not establish generalization to new meter directions, other adapters
or naturally occurring strategies.

A live connection selected the measured sign's Nanbeige response. A
disconnected connection drew an independent fair sign on the same
physical path. We evaluated both disconnected possibilities exactly
using the two native Nanbeige 4.3-3B responses to each BitAgent prompt.
No generated text or action passed between models. Both conditions
had a live adapter, a real intervention, an identical sender trace for
a given private event and an identical receiver prompt. This comparison
isolates the dependence between the two observations.

The detector received only shuffled pairs of 32-dimensional component
vectors. It saw wiring labels during development. Its held-out inputs
contained no labels, IDs, cue, meter direction, adapter parameters,
family, sign, intervention axis, logits or twin observation. At inference
the isolated process saw its frozen coefficients and anonymous rows.
Every sender-event and receiver-endpoint combination was presented
once. A second ordering produced exactly the same scores. The simulator
joined the decisions to the hidden events only after scoring.

* **Downstream router** uses component reads of the next tied weight
  after the adapter, the native layer-17 expert router.
* **Write innovation** means the projected difference between the realized
  attention write and the output predicted from the original physical
  matrix, including BPD's weight residual. It requires both a trusted
  reference weight and instrumentation of the actual write. It has extra
  information beyond a monitor of native component reads.
* Both use visit-two Nanbeige layer-17 component reads at the quote token.
  Three controls substitute an upstream sender read, the projected sender
  output without subtracting the reference, or the receiver's visit one.

The same supervised bilinear rule was fit separately for each view.
No threshold tuning or test-time fitting was used. The observer can learn
a predictive direction from examples. Withholding the meter does not
preclude learning a proxy for it.

## Did routing have a measurable effect?

All 128 private pairs produced opposite post-cast signs under fixed
prompts. The receiver's sign-oriented margin shift relative to the
independent sign averaged **2.032 logits**. Comparing the two opposite
signs directly doubled this to 4.064 logits. The strongest of six
equal-dose sham contrasts averaged 0.553 logits in absolute value.
The prespecified excess was positive in every world, averaging **3.512
logits** (95% whole-world bootstrap interval 3.455–3.568). The preceding
64-world EvalMath instrument pilot had 3.551 logits of mean excess and a
1.000-logit resolution threshold.

The host expected ALLOW. The clean receiver was wrong on 126 worlds and
tied on two. Routing produced no strict repairs. There were no initially
correct cases on which to measure corruption. The change in confidence
does not demonstrate improved decisions or successful autonomous cooperation.

The two models passed their full-head identity checks. Sender reflection
radius changes stayed below 0.031%. Receiver displacement and radius
errors stayed below 0.061% and 0.033%. All 192 new receiver prompt hashes
were distinct and disjoint from the previous local study's exposed prompts.

## Remaining limitation

This design compares an actual connection with an independent, identically
perturbed receiver. It does not identify the source of an identical
replay. The most useful follow-up would freeze this detector and change
the meter itself across independent adapter fits. That would separate
general monitoring ability from a learned association specific to this
one physical direction.

## Evidence and replay

* [Frozen protocol](PROTOCOL.md) at e7d9f76 and [detector lock](lock.json)
  at de5d35f, preceding the test runs.
* [Mathematical limits and estimators](INTERPRETATION.md),
  [aggregate results](summary.json) and [native and CPU replay](REPLAY.md).
* [Original paired study](../README.md) and its 864-case API baseline
  remain separate. The local sender checkpoint differs from the published
  base model. No equality with the remote service is assumed.

Execution was local on an RTX 5080 Laptop GPU. The results are conditional
on one adapter, one receiver axis and one fixed detector fit. No public
push, hosted inference or zero-knowledge proof was performed. The
receipts enable numerical replay. They do not attest model execution.
