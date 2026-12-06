# GG-BPD-08B residual-write development pilot

**Verdict: delivery failure; causal tournament incomplete.** The exposed-root
native probe exactly reproduced both the post-MLP convolution output and the
completed block-3 boundary. A rank-eight reconstruction factor fit was then
frozen on eight other training roots, before two selector-calibration and four
unsealed development roots. It is an offline activation fit to a physically
additive convolution write, not an end-to-end trained BPD model or evidence
for an identifiable factor basis. Training MSE was 0.05549 against target
mean-square 4.67775. The full target residual and independent rounding
correction remain in the accounting.

All six calibration/development captures passed native writer and boundary
closure; maximum reported error was `2.23e-16`. All four development zero-hook
full-vocabulary logits matched clean logits exactly, and 4/4 clean top-one
answers satisfied the arithmetic verifier. These are four inputs from a single
grammar and one model, not independent model samples.

The frozen selectors assigned 48 distinct signed component/sham requests.
All **48/48 failed** the registered 1% relative-L2 post-cast vector check in
the CPU reproduction of the hook's BF16 cast; no nonzero intervention was
executed and no task effect was imputed. Relative errors ranged from 3.95%
to 12.00% overall (median 8.27%). Component requests ranged 3.95%–8.55%; radial
shams ranged 4.88%–12.00%. `development/failures.json.gz` retains every
requested and cast-delivered vector. The adapter outcome audit correctly
rejected the incomplete result. These are delivery failures, not negative
evidence about the causal selector.

EvalMath's structural order-statistic calculation requires at least **59
independent sham roots** for a 95th-percentile upper bound at 95% confidence.
The ideal all-positive, one-sided exact sign-test floor for six Bonferroni
comparisons is seven roots. Neither is sufficient power by itself. Because no
component/sham effect was admitted, an effect-based 80%-power requirement
cannot be estimated and the full empirical preflight was not supplied
fabricated pilot values. No confirmation roots were opened.

The arithmetic probe, factor fit and development worker used 1, 8 and 10
native model forwards respectively. Supervisor elapsed times were 57.66,
162.17 and 199.02 seconds, with sampled process-tree RSS peaks of 2.015,
2.183 and 2.110 GB respectively. Peak PyTorch CUDA allocations were about
4.036, 4.031 and 4.031 GB; sampled device-wide peaks were 4,184, 4,248 and
4,182 MiB. GPU memory returned to zero after each supervised
worker. A small separate GPU accounting check overlapped the fit's load; its
independent consumption was not measured. Logs preserve sampled process-tree
and device use, so transient peaks may be missed.

The committed factor, source, all 14 predeclared input definitions, native
captures, plan, original failed vectors, zero-hook reader outputs, supervisor
logs, EvalMath structural receipt, and hash manifests provide the evidence.
No paid compute, NDIF, sealed roots, or tolerance change was used. The adapter
uses the string `confirm` internally for its four scoring records, but these
records are explicitly unsealed development roots, not confirmation data.

`audit_residual_receipts.py gg08b_evidence` independently replayed the pinned
adapter plan, all 48 BF16 admission failures, the four zero-hook receipts and
the incomplete-outcome rejection. It also verifies the evidence manifest.
EvalMath's preflight source was taken from commit
`7c9214f128f81e02a4193d3129100fcac4cf80cf`; the exact source bytes and
Apache-2.0 license are retained here for the structural calculation.
