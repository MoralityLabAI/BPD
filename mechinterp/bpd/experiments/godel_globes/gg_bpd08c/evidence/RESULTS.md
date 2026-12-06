# GG-BPD-08C quantization-aware calibration

**Development-only result; confirmation is not warranted.** All 48 GG-BPD-08B
BF16 failures replayed. The first three exposed-root lattice calibrations
failed their unchanged all-root primary gate; their complete plans and charts
are retained as v1–v3. An initial synthetic cosine test also failed and was
corrected; a later test invocation from the repository root failed to import
the module and passed from the correct directory. The fourth, adaptively
refined geometry passed the predeclared 5% dose gates on all four exposed
calibration roots. This is not independent validation of the adapted method.

At the 5% dose on these exposed roots, the exactly symmetric component
directions had minimum cosine 0.99005; the quantization-aware shams had
minimum cosine 0.99310. The maximum radial mismatch was 0.753% of nominal
dose. Independent BF16 rounding of the two signs had mean asymmetry 1.02%
of dose; the symmetric pairs had exact zero asymmetry. Offline gates passed
on 3/4 roots at 2%, 4/4 at 5%, and 0/4 at 10%. FP32 reader-local clean and
zero-edit calculations matched exactly. Its full nonlinear gap/beta changes
and Jacobian residuals are in the offline records; it is not a native FP32
model execution or task effect.

Four different, unsealed arithmetic roots were then run natively. All four
clean and zero-hook full-vocabulary logits matched exactly and all four clean
top-one answers were correct. At the primary 5% dose, 3/4 roots admitted all
four signed component/sham arms; the remaining root failed radial matching
(1.069% versus the 1% limit). The admitted pairs retained correct top-one in
all 12 arms, giving component-minus-sham correctness 0 on each of the three
complete roots. Their component and sham directional cosines were at least
0.9939 and 0.9945 respectively; their radial mismatches were 0.042%–0.717% of
nominal dose. Component and sham displacements were exactly delivered and
sign symmetric. The component projection into the fitted eight-factor output
span was 0.994–0.997 of its norm, versus 0.080–0.106 for the shams. This
unmatched factor-span projection is an important limit on causal attribution.
The three admitted component norms were approximately 95.0%–95.4% of nominal,
near the lower edge of the predeclared 5% dose band.

The 2% secondary dose admitted two roots, the 5% primary admitted three, and
the 10% dose admitted none: seven of twelve root-dose conditions failed a
geometry gate and were not executed. Across the five admitted conditions,
20 nonzero native arms ran. For example, on the first root the symmetric
component logit-contrast central response was -0.03169 at 2% and -0.00584 at
5%; its even midpoint shift was +0.03169 and +0.05755 respectively. This is
a descriptive finite-dose, finite-precision response, not a population claim.
The original frozen 1% vector-delivery threshold was not relaxed.

EvalMath processed the three actual complete primary root effects and returned
`REDESIGN_OR_PILOT_ONLY`: the mean and sample variation were both zero, the
sham tail is uncalibrated, the root count is too small, and common-grammar and
checkpoint independence and a sealed readout are not established. It gives no
meaningful empirical 80%-power sample estimate. At least 59 independent sham
roots are still required for the nonparametric 95th-percentile/95%-confidence
maximum bound. No zero effect was imputed for the failed primary root.

The first run used 28 native forwards in 324.91 supervisor seconds, with
sampled peak process-tree RSS 2.111 GB and peak PyTorch CUDA allocation
4.031 GB. The fixed-root archival replay used another 28 forwards in 277.36
seconds, with sampled RSS 2.117 GB and the same peak PyTorch allocation.
Device-wide sampled GPU use peaked at 9,575 MiB, including other GPU activity;
5,394 MiB remained device-wide after each worker exited. These are sampled
peaks, not exclusive GPU usage. No paid compute, NDIF or sealed roots were used.

The replay retained full logits and reproduced the initial plans, outcomes
and seven failures. The offline audit independently verified all four zero
logits, 20 arm endpoints, exact displacements, reader coverage and EvalMath
result. `accessibility-chart.png` shows the 10 pairwise projections of the
five-coordinate native accessibility chart; the machine-readable frame,
labels, residuals and admission flags are in `accessibility-chart.json.gz`.
The five displayed coordinates account for 67.4% of the plotted vectors'
energy; the full observed rank is 24. This is a descriptive SVD display, not
a geodesic atlas or proof of a five-dimensional manifold.
