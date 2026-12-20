# Eight observations reduced false alarms to 6.70%

**Both four and eight observations improved BPD detection on unseen
meter directions.** Compared with two observations, eight raised mean
balanced accuracy by **19.10 percentage points** and reduced false
positives by **43.30 points**. The cost was a **5.10-point** drop in
the fraction of live uses detected. Eight observations performed better
than four on all three averages.

| Same adapter, cue and strategy family | Balanced accuracy | Live uses detected | False positives |
|---|---:|---:|---:|
| 2 observations | 70.64% | 91.28% | 50.00% |
| 4 observations | 85.74% | 83.98% | 12.50% |
| 8 observations | **89.74%** | **86.18%** | **6.70%** |

![Per-adapter performance and cohort averages](horizon.png)

## What the comparison establishes

Every one of the **100 independently fitted adapters** improved in
both balanced accuracy and false positive rate at each longer window,
averaged over the fixed panel. All six one-sided sign tests passed
Holm correction (adjusted p = 4.73 × 10⁻³⁰). The test concerns the
consistency of the direction of change across fits. The intervals below
are descriptive paired 95% bootstrap intervals over the 100 fits.
They condition on this panel, training strata, models and detector.

| Change | Accuracy gain, points | False positive reduction, points |
|---|---:|---:|
| 2 to 4 | 15.10 [14.59, 15.60] | 37.50 [37.50, 37.50] |
| 2 to 8 | 19.10 [18.51, 19.65] | 43.30 [43.24, 43.36] |
| 4 to 8 | 4.00 [3.77, 4.24] | 5.80 [5.74, 5.86] |

The first false positive interval is very narrow. Before rounding,
its limits are 37.5000 and 37.5044 points. The sign draws were
enumerated exactly. No independent-trial assumption was made for the
overlapping pairs within a window.

The [previous two-observation head](../multi/README.md), including
its scaling, coefficients and zero threshold, stayed frozen. The
[protocol](PLAN.md) was committed at ca9112b and the rule locked at
ec05830 before new GPU measurements. We required at least 75% of
pair votes in each window. With no margin ties this means 1 of 1,
5 of 6, and 21 of 28. The result applies to this aggregation rule.
A different threshold or different control distribution may change it.

## Why grouping by adapter matters

In an **exploratory control**, observations from consecutive independent
adapters replaced observations from one adapter. We preserved the
position, family, cue and corresponding actual routes. Balanced accuracy
fell to 49.93%, 51.25% and 50.09% at lengths two, four and eight.
At eight steps the false positive rate was just 1.06%, but only 1.24%
of live uses were flagged. A low false alarm rate in isolation is
misleading.

The frozen pair head agreed with a simple relative-sign rule on
91.33% of 358,400 cells. Flipping both receiver signs left all but six
predictions unchanged. Consistent relationships appear to be the useful
signal. The classifier cannot reliably distinguish consistent direct
mapping from consistent inversion. The ideal relative-sign rule predicts
false positive rates of 50%, 12.5% and 7.03% for independent fair
signals. See [mechanism hypotheses](HYPOTHESES.md) and the
[exploratory measurements](diagnostic.json).

## What was held fixed

* We trained 100 fresh rank-one adapters on the same local Inkling 2
  Mini Data Ogre v3 checkpoint. Each fit used 96 paired training prompts
  from its own stratum, totaling 9,600 distinct trial identifiers.
  All 19,200 training signs were recovered. The maximum absolute cosine
  to any of the 193 earlier directions was 0.0993. No direction, label,
  identity, prompt or cue entered the isolated monitor.
* Each adapter saw 64 new worlds, eight per family and cue. The host
  held the entire sender prompt fixed across interventions within a
  world. Every window kept A or B fixed while varying the public trial
  identifier and the private event. The external rules tested mirror
  symmetry, permutation parity, lit neighbors on a ring and exact
  subset sums. The models did not learn those strategies.
* One event preserved the learned sender write. The other reflected
  its metered component. Live routing used the measured sign to select
  the Nanbeige 4.3-3B response. The matched disconnected control selected
  a fair independent sign at every step on the same physical path.
  The primary analysis used all eight family and cue strata per fit.
  Each eight-step window includes 256 live event sequences and 65,536
  detached event and sign combinations. Shorter windows partition the
  same observations. Coincident responses and delivery failures stayed in.
* Cue recovery was 6,274/6,400. Signs opposed each other after reflection
  in 6,364/6,400 cases. The largest relative sender radius change was
  0.0413%. Full clean head parity passed on both models. Both native
  edits for the first new adapter matched layer replay exactly. The
  remaining adapters used the shared prefix through the edited layer.
* The pinned EvalMath instrument preflight cleared its 1.00-logit floor
  with 3.55 logits. The new receiver's mean opposite-sign contrast was
  4.070 logits against 0.551 for the strongest of six matched shams.
  Excess was positive on all 64 worlds. The clean receiver had 62 wrong
  verdicts and two ties, with zero strict repairs by the reference link.
  Detectability does not imply improved decisions or spontaneous intent.

Eight-observation balanced accuracy ranged from 84.45% for Lamp to
92.21% for Pack. It was 93.73% on cue A and 85.74% on cue B. The
difference motivates retesting new cue values and receiver models.
The original 864-case API baseline and all earlier studies are unchanged.

## 100 ordered trajectories and 20 verified proofs

We also selected **one eight-step trajectory per adapter** by the
prespecified rule. Each has a live and a matched disconnected replay.
We checked all 11,200 selected-event pair signs using integer arithmetic.
Twenty local Groth16 proofs, five trajectories per batch, verified the
vote selection and counts at all three lengths. The verifier rejected
an altered public count.

| Length | Live windows flagged | Detached windows flagged |
|---|---:|---:|
| 2 | 369 / 400 | 198 / 400 |
| 4 | 170 / 200 | 35 / 200 |
| 8 | 88 / 100 | 12 / 100 |

**The 12/100 observed false alarms are a finite sample.** The 6.70%
estimate above averages the complete panel and every possible detached
draw. The proofs cover the smaller table only. They begin at committed
pair decisions and route bits. Projection, sign derivation, GPU execution
and the statistical estimates remain outside the circuit. The setup
was local and single-party. We included the synthetic witnesses and
openings for replay, so the archive itself offers no confidentiality.

[Proof specification](HYPOTHESES.md) · [100 trajectories](paths.jsonl)
· [Proof check](proof-check.json) · [Full results](result.json)
· [Reproduction](REPLAY.md)

All measurements ran locally on the RTX 5080 Laptop GPU and CPU.
No hosted inference, publication or Git push occurred.
