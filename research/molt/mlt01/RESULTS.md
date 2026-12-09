# MLT-01 results: partial cache transport remains a development signal

**Verdict: `REDESIGN_OR_PILOT_ONLY`.** U-MoLT's mean gain over its matched shams
was **7.6823 percentage points** across three fits. The registered minimum was
10 points. Each architecture included at least one fit below the clean-task
fidelity threshold, and one MoLT-KV fit failed the frozen FP32 logit-parity gate.

All twelve scheduled fits completed training and produced full evaluation
artifacts. The independent audit reconstructed **192,000 continuation
predictions**, covering **1,536,000 logits** in **150 model-condition groups**.
The complete raw outputs, including the failed run, remain in this bundle.

## Primary outcome

An exact signature requires every one of the 20 continuation predictions to
match the oracle state reached from the donor's boundary bit. The tested edit
copies the donor's K and V at the final prefix position into the recipient's
cache. Each architecture contributes 64 pairs at each of three seeds.

| Architecture | Joint KV exact signatures | Joint rate | Four shams pooled | Sham rate | Mean paired gain | Fits passing clean fidelity |
|---|---:|---:|---:|---:|---:|---:|
| Residual loop | 2/192 | 1.0417% | 1/768 | 0.1302% | +0.9115 pp | 2/3 |
| MoLT-R | 4/192 | 2.0833% | 3/768 | 0.3906% | +1.6927 pp | 1/3 |
| MoLT-KV | 2/192 | 1.0417% | 1/768 | 0.1302% | +0.9115 pp | 2/3 |
| U-MoLT | 18/192 | 9.3750% | 13/768 | 1.6927% | +7.6823 pp | 1/3 |

The table is descriptive. The independent unit is the training seed, providing
three units within each architecture. The same seed roster is paired across
architectures. Pooling 64 prefixes or 20 continuation words does not add
independent training roots. Width, block count, and training updates were fixed;
the architectures still have different parameters, cache layouts, and physical
edit doses.

![Registered model-root effects](figures/primary_effects.png)

The four strict EvalMath calls returned `REDESIGN_OR_PILOT_ONLY`, exit 2. Their
recorded reasons are an unsealed readout, an uncalibrated 95/95 sham envelope,
too few development model roots, and mean effects below the scientific floor.
The planner's normal-approximation numbers remain conditional planning outputs.
This experiment authorizes zero confirmation models. See the four
`PREFLIGHT_INPUT_*.json`, `PREFLIGHT_*.json`, and `PREFLIGHT_EXIT_*.json` receipts
under [results/pilot](results/pilot).

## Seed variation and task fidelity

The clean-task gate requires at least 58 of 64 exact signatures for both donor
and recipient. Every scheduled seed stays in the reported denominators.

| Architecture | Seed | Clean recipient | Clean donor | Joint KV | Shams 0, 1, 2, 3 | Gain | Clean gate |
|---|---:|---:|---:|---:|---|---:|---|
| Residual loop | 11 | 60/64 | 58/64 | 2/64 | 0, 0, 0, 0 | +3.1250 pp | Pass |
| Residual loop | 23 | 56/64 | 51/64 | 0/64 | 0, 0, 0, 1 | -0.3906 pp | Fail |
| Residual loop | 37 | 61/64 | 58/64 | 0/64 | 0, 0, 0, 0 | 0 pp | Pass |
| MoLT-R | 11 | 61/64 | 60/64 | 3/64 | 0, 0, 0, 0 | +4.6875 pp | Pass |
| MoLT-R | 23 | 40/64 | 36/64 | 0/64 | 0, 0, 0, 0 | 0 pp | Fail |
| MoLT-R | 37 | 60/64 | 56/64 | 1/64 | 1, 0, 1, 1 | +0.3906 pp | Fail |
| MoLT-KV | 11 | 23/64 | 19/64 | 1/64 | 0, 0, 0, 1 | +1.1719 pp | Fail |
| MoLT-KV | 23 | 61/64 | 58/64 | 0/64 | 0, 0, 0, 0 | 0 pp | Pass |
| MoLT-KV | 37 | 59/64 | 59/64 | 1/64 | 0, 0, 0, 0 | +1.5625 pp | Pass |
| U-MoLT | 11 | 57/64 | 55/64 | 5/64 | 1, 1, 3, 1 | +5.4688 pp | Fail |
| U-MoLT | 23 | 62/64 | 61/64 | 13/64 | 2, 1, 1, 3 | +17.5781 pp | Pass |
| U-MoLT | 37 | 56/64 | 52/64 | 0/64 | 0, 0, 0, 0 | 0 pp | Fail |

U-MoLT seed 23 has a local transfer effect with a passing clean-task gate.
Its other seeds show why a conclusion across trained models needs more work.
The current recipe leaves basic state prediction unstable across initialization
and batch order. The partial transplant can also leave relevant recipient state
in earlier cache positions. These are separate unresolved explanations for a
failed donor signature.

## Architecture and intervention scope

The experiment uses the released upstream classes at
[`16eac5a8af0ebdc72d1b1a3e38ff8fa6ddea5ac5`](https://github.com/hustvl/MoLT/tree/16eac5a8af0ebdc72d1b1a3e38ff8fa6ddea5ac5).
The residual baseline is `MoLTR` with `mola_layers=[]`. MoLT-KV restarts from
embeddings and reads preceding-loop memory at earlier positions; its current
depth slots belong to the current token. U-MoLT adds a decoder cache constructed
from encoder outputs. The adapter preserves these source contracts.

| Architecture | Parameters | Full eight-token cache per example | Scalars selected by last-position joint edit |
|---|---:|---:|---:|
| Residual loop | 18,880 | 4,096 bytes | 128 |
| MoLT-R | 18,880 | 4,096 bytes | 128 |
| MoLT-KV | 20,944 | 4,096 bytes | 128 |
| U-MoLT | 19,944 | 3,072 bytes | 96 |

The edit selects one of eight historical positions, or 12.5% of stored scalars.
Some selected entries are already equal between donor and recipient. These
zero-dose components remain visible in the geometry receipts.

The task has four unary operations on a bit: identity, flip, reset-to-zero, and
reset-to-one. All words of lengths one and two form the 20 continuations. Six
preserve dependence on the starting bit; fourteen contain a reset and check
whether the modified cache disrupts subsequent execution. There are four
distinct unary truth tables represented by these words. The scored signatures
therefore test consistency across equivalent forms as well as bit transfer.

Training and development use disjoint five-operation prefix words under the
frozen hash split. The training corpus contains 33,080 sequences across 827
prefix words. The development pool contains 197 words, from which the protocol
selects 128 distinct prefix tuples in 64 opposing-state pairs. Intermediate
state labels supervise an eight-class head; input sequences contain operations
and read markers. These short tasks establish a cache-interface pilot.

## Diagnostics and geometry

For U-MoLT, the pooled V-only graft recovered **13/192** exact donor signatures,
K-only recovered **0/192**, encoder-only recovered **3/192**, and decoder-only
recovered **0/192**. The joint edit recovered **18/192**. These registered
diagnostics have different physical doses and lack their own matched-sham
families, so their counts guide subsequent intervention design.

The four primary shams preserve both the endpoint radius and displacement of
each edited cache component for each example. The audit covers **23,040**
component-example-sham blocks. Of these, **6,144** have identical endpoints and
zero dose. The other special-case counters are zero. Maximum relative radius
error was **3.8268e-8**; maximum relative displacement error was **2.4199e-7**,
within the registered **2e-6** threshold.

Every whole-history donor graft exactly reproduced the donor's cached
continuation logits. Recipient identity replay was exact, and saved prefix
caches stayed unchanged. Complete-cache replacement transfers all persistent
prefix inputs and supplies an implementation control. Its task accuracy equals
the donor model's own clean accuracy.

## Preserved numerical failure

MoLT-KV seed 11 has one donor logit with full-prefix versus cached error
**2.5510787963867188e-5**, above the frozen **2e-5** tolerance. The recipient's
maximum was 1.9788742065429688e-5. Both channels had zero argmax disagreements.
The failed row remains marked `BLOCKED_STRUCTURAL_AUDIT`; the primary analysis
retains its outputs and returns exit 2.

The separate [numerical audit](results/numerical_audit.json) replayed the same
checkpoint in FP64. Before upstream's output cast, maximum full/cache readout
errors were **4.3521e-14** for donors and **4.0856e-14** for recipients. The public
FP32-cast outputs then matched exactly. Repeating prefix batches also left
cached outputs unchanged. These observations support FP32 accumulation as the
cause of this observed failure. The original gate and its threshold remain
unchanged.

## Validation and provenance

The local registration commit `d75f28d7dd4db9f20287d8b787b7ac45d9c64194` preceded
training. Its exact tree was published as
[`c3d14d1774cbe02ccfc0d1c30a616befc117436f`](https://github.com/MoralityLabAI/BPD/tree/c3d14d1774cbe02ccfc0d1c30a616befc117436f/research/molt/mlt01).
Both trees equal `7f64149238a94efbf172bed63ab957e2c18735fe`.
`REGISTRATION_PROVENANCE.json` records this mapping. Every run records the
source hashes, frozen roster hash, checkpoint hash, software versions, and
training command.

The final local suite has **25 passing tests**, including attention and cache
subcases at loop counts 1, 2, 4, and 8. Full-prefix causality, strict-prefix
feedback, complete-cache replay, the independent unary oracle, sham geometry,
full-head scoring, and failed-receipt retention are exercised.

All twelve saved checkpoints replayed with **zero output-logit error** on the
recorded host. Their original structural outcomes also reproduced, including
the failed MoLT-KV gate. `REPLAY_AUDIT.json` passes engineering reproduction
while preserving that scientific failure. The independent reviewer rebuilt all
150 condition summaries directly from NPZ arrays. All integer scores and
hashes matched.

Recorded training took **194.64 summed model-seconds** and evaluation took
**20.91 summed model-seconds**, with two CPU workers. The environment used
PyTorch 2.5.1+cpu, NumPy 2.3.5, Python 3.12.16, and one PyTorch thread per fit.
GPU training, Triton execution, hybrid latency measurement, larger language
models, and additional task families were unexecuted.

## Hosted numeric replay

The [hosted run at the first result commit](https://github.com/MoralityLabAI/BPD/actions/runs/48314572305)
verified the bundle, checked the external source, and passed its 24 tests. It
replayed all twelve checkpoints on GitHub's runner. **All 192,000 argmax
predictions and every integer condition metric matched the archived outputs.**
The underlying logits varied across hosts: maximum drift was
**7.43865966796875e-5**, and every model exceeded the frozen **1e-6** tolerance.
The hosted strict replay check therefore failed.

Within that hosted execution, every reported full-prefix/cache parity subgate
passed its 2e-5 threshold. MoLT-KV seed 11's measured parity status changed
across hosts, while its original failure remains in the experiment record.
Hosted replay receipts omit a standalone geometry-gate status, so the hosted
parity observation does not establish a complete structural pass.

The original replay-audit helper compared a combined pass flag with the original
structural flag, which obscured this distinction on a failed cross-host replay.
The updated helper reconstructs parity from its measured fields. Its added
regression test raises the local total to 25. All original hosted files remain
unchanged, and [AUDIT.json](results/hosted_48314572305/AUDIT.json) gives the
corrected interpretation with separate fields.

The hosted ZIP's SHA-256 matches GitHub's published digest:
`7346cbead3de04270c2bd407bd61eee7c62fde6adbdb566392d34ac8cd4039eb`.
The bundle includes the archive, extracted receipts, and compressed workflow
log under [results/hosted_48314572305](results/hosted_48314572305). The original
source commit was `714f401e757043c032e4514bf36b2379268d562f`. Neither the local
parity threshold nor the cross-host replay threshold was changed after these
observations.

## Next unresolved decision

The next experiment should first stabilize clean unary execution under a
separately registered training calibration, retaining every fit. That gives
partial-transplant failures a more reliable reference. A prospective cache
cut can then compare the final position with a fixed suffix of historical
positions, matching dose and preserving reset behavior. U-MoLT needs explicit
encoder and decoder cache accounting in that design. The present pilot supports
this bounded follow-up and leaves architecture-wide efficiency and deep
reasoning claims for their own experiments.
