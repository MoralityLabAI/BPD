# What does BPD detect?

20 December 2026 | Local research report | PianoKeyNeckTie and BPD

## What does BPD detect?

> Eight observations from one adapter separated our simulated channel from independent random signals with 89.74% balanced accuracy. A receiver following a prearranged plan could look just as convincing.

Behavioral Parameter Decomposition (BPD) tracks weight components across repeated visits to a layer. Our simulator measured a one-bit signal from an Inkling Mini adapter. The live relay chose a Nanbeige receiver response using that bit. The control used a fresh fair coin on the same intervention path. The public A/B cue stayed fixed within each comparison.

### Longer windows helped against independent signals

| Observations | Balanced accuracy | Live uses flagged | False positives |
|---|---|---|---|
| 2 | 70.64% | 91.28% | 50.00% |
| 4 | 85.74% | 83.98% | 12.50% |
| 8 | 89.74% | 86.18% | 6.70% |

We tested 100 fresh adapters with unseen signal directions. For every fit, each longer window raised balanced accuracy and reduced false alarms. Eight observations caught fewer live uses than two. Balanced accuracy averages the hit rate and correct rejection rate.

### Two findings change the next experiment

**The control matters.** On the exposed panel, a receiver following an earlier schedule drew flags 85.94% of the time when every private sender event was reversed. The receiver never used the changed events.

**The scoring rule may be simpler than we thought.** Replacing the learned pair weights with equal weights changed just 41 of 358,400 pair decisions. Both monitors retained the same BPD projections and calibration.

**Recommendation.** Test the simple rule on fresh adapters and add a prearranged control to every future claim about live use. These are synthetic experiments. Neither model independently chose the channel.

## How a quote affects the second pass

> On Nanbeige 4.3-3B, an edit to a single first-pass state changed the second-pass verdict margin. No wrong verdict became strictly correct.

A synthetic BitAgent workflow asks whether to allow or deny an action. In each pair, flipping one quote-expiry value reverses the host's verdict. Nanbeige runs the same 22 decoder blocks twice. We exchanged the value state at position 318 of 359 after the first loop. The last position and the first-pass readout stayed fixed. The same edit after loop two left every final logit unchanged.

### Native intervention on 64 new paired worlds

| First-pass edit | Raw shift | After controls | After floor |
|---|---|---|---|
| Exchange value state | 3.508 | 3.236 | 2.736 |
| Steer 40 positions | 4.186 | 3.904 | 3.279 |

We measured movement toward the opposite verdict in logits. We subtracted each world's largest absolute matched control effect, then a calibrated floor of 0.500 or 0.625 logits. Both edits cleared their floors in all 64 worlds. Their doses differed, so the larger shift does not establish greater importance.

**Why behavior still matters.** The clean head preferred DENY on 125 of 128 prompts and tied on three. Both edits produced zero strict repairs and zero strict corruptions. Two candidate component edits failed calibration. A signal at a position does not identify a unique causal component.

### The original 864 cases remain a separate baseline

Nanbeige's first-pass diagnostic scored 432 of 864 correct. Its final head scored 659, with 19 ties. The preserved InkyMini API responses scored 810. These exposed prompts mix different readouts and model identities. The local Inkling derivative has no verified identity match to the hosted service.

A polarity error in the first steering calibration was recorded and corrected before fresh scoring. The final analysis retained all 12 planned comparison slots, including the closed ones.

## A cue is easier to read than a connection

> Eight components decoded 125 of 128 cue signs while capturing only 0.75% of the paired write energy. Those same input reads were unchanged when the adapter was switched off.

We took a different measurement at the sender's third visit to layer 17. We subtracted the output predicted by the trusted physical weight from the observed attention write and projected the residual into 32 BPD directions. We paired it with the receiver's second-visit read. This requires access to the sender's input, write and reference weight.

### What transferred across studies?

| Test | Comparison | Balanced accuracy |
|---|---|---|
| Fixed cue, 128 worlds | Ordinary router / write residual | 51.37% / 74.41% |
| One training direction | Familiar / unseen meters | 72.44% / 48.49% |
| 96 training directions | One / two observations | 52.75% / 70.40% |
| 100 new adapters | Two / eight observations | 70.64% / 89.74% |

Each row is a within-study comparison. A meter is the direction used by the simulator to read the sender's sign. The single-meter head failed to transfer to new directions. The first two-observation result had a simultaneous 95% interval of 59.07% to 81.73%, just missing its 60% lower-bound target.

### Three lessons for monitoring

**Keep the adapter identity fixed.** With a different fit at each step, eight-observation accuracy fell to 50.09%. Only 1.24% of live windows were flagged.

**Measure the output distribution.** All 384 independent adapter comparisons changed probabilities. Mean total variation was 0.868%, yet the top token never changed on this eight-prompt probe.

**Measure rank directly.** All 12 predictions extrapolating write energy to larger component budgets missed the five-point tolerance.

## A plan can look like a live connection

> The monitor recognized relative sign consistency. It struggled to tell agreement from consistent inversion.

### New gym exercise on the exposed panel

Before changing any events, the simulator fixes the receiver's eight responses using the original event plan and the adapter's lookup table. It then switches a subset of private sender events while holding the cue and the receiver's schedule fixed. This receiver cannot react to the switches.

| Events switched | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|---|
| Plan flagged | 86.18% | 79.61% | 2.43% | 0.85% | 0.63% | 0.81% | 2.34% | 79.43% | 85.94% |

At zero switches the two explanations produce identical observations by construction. With four switches, live versus plan balanced accuracy was 92.77%. With eight it fell to 50.12%. Every plan and switch mask was enumerated for each fit and cue-family combination.

### A mechanism that predicts the shape

**Hypothesis.** A pair gets a positive vote when both sender signs agree with their receiver signs or when both disagree. If d of eight steps disagree, the predicted positive vote count is 28 - d(8 - d). The window passes at 21 of 28.

One discrepancy leaves 21 votes. Two leave 16. Eight restore all 28. The ideal rule agreed with 91.33% of observed pair decisions. Flipping both receiver endpoints preserved 358,394 of 358,400 decisions.

This diagnostic uses already observed responses. Only a prospective intervention with controlled timing can test whether a new receiver actually depends on a current signal.

## How much did the fitted weights add?

> A simpler rule matched the learned pair classifier on 358,359 of 358,400 decisions. The differences occurred in 10 of 100 fits.

For a pair of observations, multiply corresponding standardized sender components and do the same on the receiver side. The trained head combines these products with a learned 32 by 32 matrix. Setting every entry to one leaves just two dot products multiplied together.

### Balanced accuracy with the same BPD features

| Rule | 2 observations | 4 observations | 8 observations |
|---|---|---|---|
| Fitted weights | 70.640% | 85.740% | 89.737% |
| Equal weights | 70.645% | 85.736% | 89.737% |

The leading singular component accounts for 99.998% of the fitted matrix's squared norm. That concentration suggests a simpler mechanism. The ablation kept BPD features, access to the reference weight, the calibration center and the scales. It cannot tell us whether BPD itself is necessary.

### Proposed replication on fresh data

Freeze both monitors. Sample 500 independent new fits conditional on one fresh panel. For each fit, draw one eight-step window and score its live and fair versions with both monitors. Count a fit once if either decision differs.

**Decision criterion.** At most one disagreement in 500 gives a one-sided exact 95% upper bound below 1%. Two or more leave this proposed simplification unresolved. This is a proposed tolerance, and no new replication fits have been run.

Report sensitivity and false positives separately. Two useless monitors could agree perfectly. The gym includes an exact calculator for this design.

## A gym for harder BPD experiments

> Give every claim a control that could make it fail. Keep model behavior, detector performance and proof verification on separate scorecards.

### What runs today

The CPU gym replays 100 local adapter fits across four synthetic families and two cues. Each window keeps the fit, family and cue fixed. A positive decision requires at least 75% of the pair votes. That means 1 of 1, 5 of 6 or 21 of 28 when there are no ties. Overlapping pairs count toward one decision.

| Stage | Responsibility |
|---|---|
| 01   World | Fix cue and family. Change only private events. |
| 02   Route | Select live, independent or prearranged endpoints. |
| 03   Observe | Show the monitor shuffled numerical pairs only. |
| 04   Score | Join hidden routes after inference. Keep collisions. |
| 05   Audit | Recheck hashes, row order and per-fit estimates. |

### What should run next

**1   Compare simpler rules.** Use the 500-fit agreement test. Carry the equal-weight rule into all subsequent experiments as a baseline.

**2   Challenge dependence.** Randomize real versus sham sender changes after a schedule is fixed. Test whether receiver changes follow only the genuine intervention. Keep any extra observation budget explicit.

**3   Localize the mechanism.** Compare tied BPD components with matched random subspaces and a direct residual monitor at the same rank and information access. Remove and restore the selected read. Require a rescue above shams.

**4   Test utility.** Balance clean successes and errors on an independent receiver. Count repairs, corruptions and ties. An isolated change in logit margin cannot satisfy this goal.

## What the proofs establish

> Twenty local Groth16 proofs verified vote selection and counting on 100 designated trajectories. The larger statistical study was checked by numerical replay.

### One trajectory per adapter, two arms

| Length | Live flagged | Detached flagged |
|---|---|---|
| 2 observations | 369 / 400 | 198 / 400 |
| 4 observations | 170 / 200 | 35 / 200 |
| 8 observations | 88 / 100 | 12 / 100 |

**Why 12% and 6.70% both appear.** The proof sample used one predetermined event sequence and detached draw per fit. The 6.70% result averages every draw across the full panel. The proof does not cover that estimate.

The circuit starts with committed pair decisions and endpoint bits. A separate integer replay matched 11,200 signs. The single-party development setup and public synthetic openings provide no confidentiality here. Model execution, activation capture and sign derivation remain outside the circuit.

### How to weigh the statistics

The 100 fits are the independent units conditional on a shared panel and receiver. The 8-versus-2 gain was 19.10 percentage points in balanced accuracy and 43.30 points in false-positive reduction. Paired 95% bootstrap intervals were 18.51 to 19.65 and 43.24 to 43.36 points. All six prespecified directional sign tests passed Holm correction.

The shared-plan and equal-weight exercises are retrospective. They added no independent fits. Future confirmation requires new data.

### Evidence index

PianoKeyNeckTie e111ec2 covers the native loop and the 864-case baseline. BPD 4b513a3 covers the local studies through the proof sample. The companion gym includes the experiment design, a 13-receipt data snapshot, the exposed replay and commands for both monitors.
