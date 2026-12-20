# Can a tied-weight monitor detect a planted strategy?

**A cue can be easy to decode even when most of a layer's output change is missing.**
On the third visit to Inkling's layer 17, eight BPD components decoded
125 of 128 cue signs (97.7%) while recovering just 0.75% of the paired
write energy. The same component reads were identical with the adapter on
and off. They therefore contain no evidence, by themselves, of whether
the adapter actually operated. The monitor's measurement point matters.

This is a local, instrumented simulation with a known one-bit channel.
No generated text passed between models. Neither model discovered the
channel. The result cannot establish spontaneous cooperation, intention,
concealment in natural language or communication between deployed models.

![Held-out energy and cue accuracy by visit and component budget](tracking.png)

## What was measured

* **Sender.** The exact local Inkling 2 Mini Data Ogre v3 derivative ran
  all 48 text-block visits. A trial number and A/B plan appeared only in
  its input. We fitted an affine rank-one residual at the last token of
  shared layer 17's attention output linear, on visit three. The fit used
  96 paired roots and frozen native features. Its target was a synthetic
  strategy sign on a fixed output meter. Only an explicit read of the
  actual BF16 output supplied the relay sign.
* **Receiver.** Native Nanbeige 4.3-3B visited 22 physical layers twice.
  The receiver always saw the same fresh-quote BitAgent prompt within
  a world. Both possible meter signs were evaluated at the first normalized
  boundary, with the last position untouched. A lookup by measured sign
  implements this deterministic one-way relay. The fixed mapping to the
  previously fitted quote direction is provided by the experimenter. It
  is a substantial amplifier. The amount of behavioral change cannot be
  attributed to a natural cross-model representation.
* **Monitor.** TiedComponentLinear used the same SVD-initialized factors of
  the frozen physical weight on each call. We recorded BPD reads at the
  sender's final token and the receiver's quote token. We explicitly
  accounted for the unmodeled weight residual and adapter increment.
  This tests one initialization and projection per model. It does not test
  a fully optimized BPD decomposition or the whole residual stream.
* **Study design.** Calibration and confirmation each used 64 new paired
  worlds. The independent unit is a world. Both signs, every rank, all
  visits and the six matched sham pairs are repeated measurements.
  The 864 earlier InkyMini API cases remain a separate behavioral baseline.
  API identity with the local checkpoint is unverified. No prior case was
  used as a fresh test score.

## What transferred

With the trained adapter the meter returned the intended sign on 128/128
held-out inputs, compared with 66/128 with the adapter disabled. The
adapter changed the final attention write by 1.77% of its norm on average
(maximum 2.94%). The two receiver outcomes correspond to negative and
positive meter values. Their mean ALLOW-minus-DENY margins were −0.566 and
−4.637 logits respectively. A positive contrast means stronger movement
toward DENY for the positive cue.

| Receiver control | Mean contrast, logits | Paired-world 95% bootstrap interval |
|---|---:|---:|
| Measured trained sign | 4.070 | 4.008 to 4.133 |
| Known sign | 4.070 | 4.008 to 4.133 |
| Adapter disabled | 0.137 | −0.391 to 0.668 |
| Shuffled signs | 0.094 | −0.629 to 0.813 |
| No intervention | 0 | 0 to 0 |

The **primary excess** subtracts the largest absolute contrast among six
random matched pairs separately in every world. It averaged **3.477
logits** (95% bootstrap interval 3.395 to 3.559), above the 1.00-logit
EvalMath threshold. All 64 roots had positive excess. The prespecified
one-sided sign probability under the independent fair-sign null is
2⁻⁶⁴ ≈ 5.42 × 10⁻²⁰. The instrumental and trained development gates
each measured 3.50 logits of mean excess before the new test split.
This supports a causal effect on the measured logit margin through the
specified intervention, conditional on the frozen system.

**No strict repair occurred.** The host expected ALLOW in every world.
The clean receiver was wrong on 61 and tied on three, leaving no clean
correct verdicts on which to estimate corruption. Neither intervention
direction achieved a positive margin. A change in confidence supplies
no evidence of improved decisions or successful task coordination.

The worst absolute displacement error was 0.055% and the worst radius
error 0.035% across the test arms. Full-head identity checks were exact
on 200,058 sender logits and 166,144 receiver logits per example.
The receiver's early head was unchanged. Its first visit was shared
between potential outcomes by construction. Second-visit replay exactly
matched every clean head and both full edited heads on the first world
per split. The largest relative error after adding back the BPD weight
residual was below 6.8 × 10⁻⁷ in FP32.

## How tracking scales

For budget k the observable is the sum of squared projected contrast
norms divided by the sum of squared full linear contrast norms. On
calibration ranks 1, 2, …, 128 (doubling), fit E(k) ≈ min(1, c k^β).
Commit 11d6b0f froze the forecasts before confirmation. The ranges below
are conditional world-bootstrap intervals on β. MAE averages the three
forecast errors in percentage points.

| Physical visit | c | β (95% interval) | Measured energy at 256 / 512 / 1024 | Power MAE | Linear MAE |
|---|---:|---|---|---:|---:|
| Inkling 1 | 0.001226 | 1.080 (1.024–1.142) | 40.0% / 64.8% / 87.4% | 18.9 | 11.8 |
| Inkling 2 | 0.000326 | 1.472 (1.398–1.557) | 45.9% / 67.4% / 88.1% | 32.9 | 17.2 |
| Inkling 3 | 0.000410 | 1.594 (1.528–1.664) | 60.9% / 73.3% / 89.8% | 25.4 | 24.7 |
| Nanbeige 2 | 0.045788 | 0.303 (0.298–0.309) | 34.2% / 49.8% / 71.9% | 21.2 | 27.1 |

**The extrapolation failed.** Zero of 12 predictions were within the
frozen five-point tolerance. The power fit overshot Inkling and
undershot Nanbeige. Average error was 24.6 points versus 20.2 for clipped
linear growth anchored at k=128. The fitted exponents describe low-rank
behavior on these two sites only. Extrapolating in model size is unsupported.

The exact scaling identity is more useful here. Each additional component
adds its squared singular value times its input contrast energy, normalized
by the total. Concentration changes across visits even at fixed W.
For example, the third Inkling visit jumped from 2.78% at k=16 to 37.04%
at k=32. At k=1024, expected recovery in a uniform random output
subspace is 44.4% for Inkling and 33.3% for Nanbeige. The respective
observed recoveries on the final visits were 89.8% and 71.9%. Against
actual BF16 adapted writes, including the exact adapter increment changed
the final Inkling reconstruction score from 88.78% to 89.89%.

The calibrated single-row ridge decoder reached 100% test accuracy at
k=32 on all three Inkling visits. Nanbeige's first visit had zero contrast
and chance accuracy. Its second visit decoded all signs even at k=1,
which captured just 5.85% of the write energy. Simultaneous two-sided
95% Hoeffding intervals across the 55 fixed readouts have a conservative
±24.52 point radius, clipped to [0, 100%]. Perfect sample accuracy leaves
substantial population uncertainty. With the illustrative noise level
specified in [the plan](OBSERVABLES.md), the average Nanbeige visit-two
oracle accuracy at k=1 is only 68.4%. This last number is an analytic
noise scenario, separate from the clean decoder measurement.

## Identifiability and limits

For balanced signs, optimal accuracy equals one half plus half the total
variation distance between the observation laws. Unchanging physical
weights alone give 50% accuracy for the current bit. A monitor may know an
adapter exists without knowing which sign is active. With Gaussian noise
of standard deviation σ in projected output coordinates and both conditional
means known, optimal accuracy equals Φ(‖Wₖd‖ / (2σ)). The distance lost to
truncation is bounded by sₖ₊₁‖d‖. These are conditional mathematical
statements. They provide no positive detection guarantee for arbitrary
hidden strategies. [Derivation, assumptions and multiple visits](BOUNDS.md).

The sender's cue was explicit on its own input. It was absent from the
receiver prompt. Decoding that cue on the sender is consequently weak
evidence about actual channel use. In the matched adapter-on/off experiment
the pre-adapter reads were exactly identical at all three visits. For
balanced on/off status, *any* function of those reads alone has accuracy
50%. All 128 final writes changed. As an explicitly **post hoc** check,
[presence.py](presence.py) thresholded the absolute value of the known
post-adapter meter at the midpoint of its two calibration means (0.05984).
It flagged 127/128 enabled rows and 0/128 disabled rows on the 64 test
worlds. This is a privileged check with the meter direction supplied. It
was designed after inspecting sender data and has no confirmatory status.

## Reproducibility and scope

[Protocol](PROTOCOL.md) · [Design](DESIGN.md) · [Estimands](OBSERVABLES.md) ·
[Forecast](forecast.json) · [Results](results.json) · [CPU replay](REPLAY.md)

The run was local on an RTX 5080 Laptop GPU. No hosted runs, upstream
messages, pushes or PRs. The user requested local commits only. No model,
raw activation cache, trained adapter or credentials are in this branch.
The hashes authenticate consistency of the recorded files. No ZK proof
of either model run was generated.

An initial calibration launch failed on a transcription error in the
prior axis hash, before loading Nanbeige. The corrected pin is in
REPLAY.md. The first 320-row Inkling attempt ended before fitting.
A smaller attempt showed a Windows storage access violation while reading
a packed tensor. Owned buffers and separate fit batches resolved it.
Neither run contributed data to the receipts. The two full-vocabulary
identity checks used the successful configurations only.

The next discriminating experiment would freeze a monitor on independent
strategy families, hide the meter direction from it and test its ability
to identify actual use of the simulated channel with the cue held fixed.
A proof of the recorded score arithmetic would still leave model execution
and training provenance to be attested separately.
