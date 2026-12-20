# BPD Gym

A small CPU lab for comparing monitors of a simulated one-bit channel in
looped language models. It starts with measured activations from 100
Inkling Mini adapter fits and one frozen Nanbeige receiver. All examples
are **exposed development data**. The gym does not operate a live channel,
train the models, issue tool actions or open held-out research cohorts.

[Research report](REPORT.md) · [Printable edition](BPD-report.pdf) ·
[Experiment design](DESIGN.md) · [First exercise](PROTOCOL.md) ·
[Checked numbers](evidence.json) · [Sources and methods](SOURCES.md)

## Start with the included panel

In the extracted ZIP, change into `research/loop_tracking/gym`. Run
Python 3.12 with NumPy 2.5.4 installed in the interpreter environment.
These commands use no network or hardware accelerator.

```powershell
python test_gym.py
python bpd_gym.py
python bpd_gym.py --rescore
python compare.py
python agreement.py
python evidence.py
```

- The first command tests the engine against exact examples, including
  a channel whose false-positive probability is known analytically.
- The default run verifies source data and reconstructs the original
  2/4/8 estimates per fit from frozen pair margins. It enumerates every
  plan and change mask, then checks the new [receipt](replay.json).
  It takes about ten seconds on the research machine.
- `--rescore` feeds all 358,400 numerical pairs to the original frozen
  scorer twice in different shuffled orders. It requires exact equality
  with the archive. Floating point library differences may affect this
  strict regression. The default run avoids that dependency.
- `compare.py` checks the all-ones ablation using the same BPD inputs.
  [Results](comparison.json) include all disagreements and the leading
  singular component's fraction of squared matrix norm.
- `agreement.py` computes the design for a **proposed** replication.
  It does not simulate evidence for it.
- `evidence.py` recomputes the report snapshot from 13 pinned receipts.
  The ZIP places two external aggregate source files in
  `../native_evidence`. In a full repository checkout instead pass
  `--pknt PATH` with the path to PianoKeyNeckTie's
  `research/nanbeige43_bitagent` folder. No other command needs PKNT.

The package also includes a Git bundle of the local BPD branch and a
patch from the pre-gym commit. Use the files as extracted for the
standalone replay. Preserve LF line endings on checked sources.

## Try another monitor

Use [alignment.py](alignment.py) as the smallest example. This invocation
writes a **new** receipt and refuses to overwrite a file.

```powershell
python bpd_gym.py --monitor alignment.py --params ../multi/detector.npz --out trial.json
```

The host gives the script a NumPy archive on stdin. The array `x`
has dimensions `[example, 2 observations, 2 sides, 32 components]`,
with the sender first. Numeric parameters from `--params` are optional.
The script sends a NumPy archive containing only a finite floating-point
vector `margin` on stdout. Positive values vote for a live link,
negative values against it. The long-window rule counts ties as half
a vote. Neither fitting nor row-dependent calibration is allowed.
All rows are presented without identity metadata. A second permutation
must agree exactly. Python -I constrains normal imports, but does not
sandbox a script. Run only code you trust. A permutation check alone
cannot detect every form of test-time adaptation.

## Use the engine on another dataset

```python
from engine import evaluate

rates, plan_flags = evaluate(margins, routes)
print(rates[8].mean(axis=(0, 1)))  # balanced accuracy, sensitivity, fair FPR
print(plan_flags.mean(axis=(0, 1)))  # d = 0 through 8
```

- `margins` has shape `[fits, strata, 28, 4, 4]`. Each stratum is one
  family and cue with eight distinct ordered worlds. Edges are the
  lexicographic pairs of positions. The last indices are
  `2*event_left + event_right` and `2*endpoint_left + endpoint_right`.
- `routes` has shape `[fits, strata, 8, 2]`. Each entry is the measured
  endpoint bit for one event. Include failures to change sign.
- `rates[k]` has shape `[fits, strata, 3]` for k in 2, 4 and 8.
  `plan_flags` has shape `[fits, strata, 9]`. Inputs are stateless
  potential outcomes. The exercise assumes a fixed sender panel and
  no feedback from the receiver. A dynamic system needs a new runner.

The CLI deliberately pins the original data for reproducible comparisons.
The array API handles new panels with the same design. Keep new results
separate and document the measurement source and split before scoring.
The next proposed native runs and their admission criteria are in
[DESIGN.md](DESIGN.md).

## Evidence limits

The supplied numerical projections are a small subset of an
instrumented simulator. They do not allow full native weight replays.
This package does not distribute checkpoint weights or private adapters.
The prior [proof specification](../horizon/HYPOTHESES.md) describes
the smaller 100-trajectory proof. The gym tests no new cryptographic
claim. No part of this archive attests a native GPU execution.
