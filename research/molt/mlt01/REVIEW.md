# MLT-01 independent implementation review

Date: 2026-12-09. Scope: the task instrument, cache evaluation runner, full-head
scoring, and interpretation contract before registered model training.

## Checks completed

[`test_tasks.py`](test_tasks.py) contains twelve passing checks. The task oracle
uses an independent table for each unary function. It exhausts all 40,960
combinations of the 1,024 five-operation words, two initial bits, and twenty
continuations. The registered list contains six reversible words and fourteen
words containing a reset.

The split assigns 827 operation words to training and 197 to development. Tests
verify its canonical SHA-256 encoding, partition disjointness, frozen roster
hash, and refusal to replace a changed roster. The 64 development pairs use 128
distinct full prefixes and have opposite boundary bits. Recipient states are
balanced. Each training prefix word remains outside the development partition.

All 33,080 training rows were checked against the independent oracle, including
current-state targets, final READ markers, and ignored padding targets. The
state labels serve as supervision through the eight-class output head. Inputs
contain the initial bit and operations; intermediate answers remain targets.

The scoring fixtures cover a perfect donor signature, a non-bit token winning
over the correct bit, corruption of a reset answer, recovery of a clean reset
error, and one erroneous reversible continuation. They check the complete
eight-way argmax, whole-signature counts, separate wrong-bit counts, recovery
accounting, and disagreement between equivalent words. The fourteen reset
continuations share recipient and donor truth. The six reversible continuations
carry the information needed to distinguish the two boundary bits.

The runner's cache expansion preserves the ordering `(prefix pair,
continuation)`: each prefix cache row is repeated twenty times, while the same
twenty suffixes are tiled for every pair. Read positions select the actual final
READ before any padding. Each condition receives a fresh cache allocation. The
same-state control's cyclic shift by two preserves the roster's alternating
recipient bits.

## Implementation smoke

A random-weight model at seed 101 was evaluated for each architecture on two
implementation-only pairs. This check trained zero models. Each plain arm
produced twelve conditions; U-MoLT produced fourteen. Every output array retained
all eight logits for each continuation.

| Check | Observed result |
|---|---|
| Identity continuation versus clean recipient | Exact logits in all arms |
| Complete donor cache versus clean donor | Exact logits in all arms |
| Full-prefix versus cached continuation | Maximum absolute logit difference 1.79e-7 |
| Full-prefix versus cached argmax | Zero disagreements |
| Saved prefix caches after evaluation | Hashes unchanged |
| Sham radius and displacement | Relative residuals below 1e-5 in every checked component |

The registered runner enforces its stricter geometry tolerance and records the
actual residuals for trained runs. The smoke establishes interface operation at
random weights. Registered outcomes come from the separately recorded fits.

## Review findings resolved before training

The first runner draft omitted explicit wrong-bit counts, joint reversible
signature counts, per-word counts, and recipient wrong-to-correct counts. These
fields now appear in the result object and have scoring fixtures.

A structural parity failure originally raised before returning completed
evaluation outputs. The runner now collects structural errors, returns full
logits and geometry, writes those artifacts, and raises after preservation. A
test injects a 0.01 error into the full-prefix reference logits and verifies
that evaluation returns the failed gate with all twelve conditions intact.

The clean-fidelity gate now requires at least 58 of 64 exact signatures for
both donor and recipient in each model. Every scheduled seed stays in the
report and planner input. Fits below that gate receive a fidelity limitation.

Package and discovery imports were reconciled for both test entry points. The
earlier import failures remain in the invocation history under `checks/`.

## Interpretation boundaries

Complete cache replacement reproduces the donor because the continuation sees
the donor's persistent prefix inputs. This gives an engineering replay check.
The scientific endpoint concerns the final-position graft while earlier cache
positions still contain recipient information.

The sham construction preserves donor displacement and endpoint radius for
each edited tensor and pair. It controls those geometric quantities. Its random
direction can still differ from a model-produced cache in higher-order
structure, so the measured contrast has that specific control scope.

All twenty continuation rows reduce to four unary functions. Their joint
signature tests consistency and reset execution as well as the carried bit.
Seed roots provide the independent units for an architecture-level claim;
prefixes and sham draws supply repeated measurements within each fitted model.
The fixed task corpus is shared across seeds.

Five-operation histories with frequent resets establish a bounded one-bit
instrument. Conclusions about long reasoning chains, other task families,
learned memory compression, or hybrid-decoding throughput require separate
experiments. Parameter counts and physical cache doses vary among these width-
and depth-matched architectures, so their raw transport rates remain
descriptive. The registered four within-architecture sham contrasts preserve
the primary comparison family.

The development pilot has three seed roots per architecture. Its 95/95 sham
envelope remains uncalibrated, and the readout is exposed during development.
The strict EvalMath receipt determines the next planning decision from actual
registered outcomes.

## Post-training receipt audit

The independent review reopened all twelve completed runs under
`results/pilot/`. It loaded each `outputs.npz` with pickle disabled and rebuilt
the recipient and donor truths from the frozen prefix words using the separate
unary truth-table oracle. Full-head argmax predictions supplied every scored
count. This audit avoided importing the runner's `score()` function.

All 150 condition summaries matched their JSON receipts, covering 192,000
continuation predictions and 1,536,000 saved logits. Checks included whole and
reversible signatures, reset recovery/corruption, per-word accuracy, non-bit and
wrong-bit outputs, equivalent-word disagreement, and per-pair primary bits.
Every recorded rational primary effect matched its recomputed numerator and
denominator. Artifact SHA-256 values and the recorded source hashes also
matched. Every saved logit was finite; all predictions selected one of the two
bit tokens.

The table reports exact twenty-word signatures out of 64 pairs per model.
`R / D` gives clean recipient and clean donor counts; complete donor-cache
replacement reproduces the clean donor count. The sham column contains its four
separate counts. Each gate is shown as `clean fidelity / structural checks`.

| Arm and seed | Clean R / D | Last KV | Four shams | Last K / V | Gates |
|---|---:|---:|---|---:|---|
| Residual 11 | 60 / 58 | 2 | 0, 0, 0, 0 | 0 / 0 | pass / pass |
| Residual 23 | 56 / 51 | 0 | 0, 0, 0, 1 | 0 / 0 | fail / pass |
| Residual 37 | 61 / 58 | 0 | 0, 0, 0, 0 | 0 / 0 | pass / pass |
| MoLT-R 11 | 61 / 60 | 3 | 0, 0, 0, 0 | 0 / 1 | pass / pass |
| MoLT-R 23 | 40 / 36 | 0 | 0, 0, 0, 0 | 0 / 0 | fail / pass |
| MoLT-R 37 | 60 / 56 | 1 | 1, 0, 1, 1 | 1 / 1 | fail / pass |
| MoLT-KV 11 | 23 / 19 | 1 | 0, 0, 0, 1 | 0 / 1 | fail / fail |
| MoLT-KV 23 | 61 / 58 | 0 | 0, 0, 0, 0 | 0 / 0 | pass / pass |
| MoLT-KV 37 | 59 / 59 | 1 | 0, 0, 0, 0 | 0 / 0 | pass / pass |
| U-MoLT 11 | 57 / 55 | 5 | 1, 1, 3, 1 | 0 / 3 | fail / pass |
| U-MoLT 23 | 62 / 61 | 13 | 2, 1, 1, 3 | 0 / 10 | pass / pass |
| U-MoLT 37 | 56 / 52 | 0 | 0, 0, 0, 0 | 0 / 0 | fail / pass |

Six fits satisfy the registered clean-fidelity gate. All twelve remain in the
scheduled-seed accounting. The mean primary effects are `7/768` for residual
looping, `13/768` for MoLT-R, `7/768` for MoLT-KV, and `59/768` for U-MoLT. These
correspond to +0.9115, +1.6927, +0.9115, and +7.6823 percentage points. Each mean
falls below the registered ten-point scientific minimum.

U-MoLT seed 23 gives a local effect of `45/256`, or +17.5781 percentage points,
with both gates passing. Its K-only graft transfers zero complete signatures;
the V-only graft transfers ten. The U-MoLT encoder-only counts are 2, 1, and 0
at seeds 11, 23, and 37, while decoder-only counts are zero at all seeds. These
diagnostic selections have their recorded individual doses. The cross-seed
variation and limited fit fidelity keep the result within development scope.

### Retained structural failure

MoLT-KV seed 11 exceeds the registered absolute logit parity tolerance. The
largest donor full-prefix versus cached error is
`2.5510787963867188e-5`, above the `2e-5` threshold. The corresponding recipient
error is `1.9788742065429688e-5`. Its full-head argmax predictions agree, both
identity and complete donor-cache replay remain exact, and the stored prefix
cache hashes remain unchanged. This row retains its failed structural gate and
receipts. Its partial-graft result lacks the protocol's required clearance for
causal interpretation.

### Intervention geometry

The four shams across all fits contain 23,040 edited tensor-by-pair blocks.
Receipts identify 6,144 identical endpoints, with zero radial-endpoint,
zero-base, or direction-fallback cases. Constant READ-derived slots account for
the expected unchanged components. Those blocks contribute zero directional
dose and remain part of the recorded intervention.

The largest recorded relative radius residual is `3.826783480052255e-8`; the
largest relative displacement residual is `2.419886864419728e-7`. Per-pair
aggregate radii and displacements also satisfy the registered tolerance. The
last-position joint graft corrupts three previously correct reset endpoints in
MoLT-R seed 23 and one in MoLT-KV seed 11. Other models have zero such reset
corruptions under that condition. Both affected fits fail the clean-fidelity
gate.

The residual and MoLT-R arms contain 18,880 parameters; MoLT-KV has 20,944, and
U-MoLT has 19,944. Their persistent prefix caches occupy 4,096 bytes in each
plain arm and 3,072 bytes in U-MoLT for this eight-token, two-loop configuration.
These dimensions describe this instrument and its actual intervention surface.

The generated `results/pilot/SUMMARY.json` reproduces the independently checked
mean effects and keeps all scheduled roots. Its MoLT-KV status preserves the
structural block, while the other architecture summaries retain their fidelity
limitations. All four strict EvalMath calls return exit 2 and
`REDESIGN_OR_PILOT_ONLY`, citing the exposed readout, uncalibrated sham quantile,
three-root pilot, and observed effect below the mechanism floor. The summary's
`analysis_complete=false` accompanies the recorded structural failure; every
scheduled output and integer-score audit is present.
