# Pretrained Theta diagnostic geometry

The publisher-verified Theta-200M checkpoint was evaluated on the already
registered 12 fit and 12 development model/symbol roots, using direct
small-Qwen lens metadata and the fixed shuffled-key control from
`QWEN_DIRECT_LAPE_PLAN.md`. Both are diagnostic conditionings: neither is a
validated translation into the bundled Qwen3-8B LAPE space.

| Conditioning | Sampled rank | Theta capture | Matched PCA | Mean of four random bases |
| --- | ---: | ---: | ---: | ---: |
| Direct small-Qwen | 16 | 0.033211 | 0.510853 | 0.027271 |
| Shuffled key | 16 | 0.033545 | 0.510853 | 0.027271 |

Values are equal-root averages of squared gradient projection energy over
12 development roots, with 16 correlated gradient chunks per root. Direct
Theta exceeded random by 0.005940, below the registered +0.10 numerical
requirement, and was below PCA by 0.477642. The shuffled arm also missed
both numerical criteria. The observed direct-minus-shuffled difference was
-0.000334; this descriptive contrast is not a significance or equivalence
claim. No causal pilot follows from either result.

Both real Theta-200M probes passed exact residual initialization, CPU/CUDA
FP32 parity and the finite-difference and reverse-mode VJP thresholds. The
direct/shuffled half-step errors were 0.003632/0.004261, VJP errors
0.005659/0.004367, and CPU/CUDA maximum absolute differences
1.58e-5/1.84e-5. Actual sampled Jacobian ranks were both 16; the sampled
singular-spectrum entropy effective ranks were 10.607/10.199 and
participation ratios 6.592/6.802. These summarize the 16 sampled directions,
not the full Theta Jacobian. Per-root values, four random controls, spectra,
raw numerical witnesses and process telemetry are retained in
`receipts/theta_direct_geometry/`.

An independent Gram-eigendecomposition and QR audit reproduced all root
metrics within 1.0e-15; a separate audit recomputed the saved parity and VJP
witnesses. Each model ran under a separate admitted 3 GiB lease and exited 0;
the direct and shuffled runs peaked at 77 C and 81 C respectively, with
1,003 MiB maximum sampled GPU use. GPU memory and leases were released.

These are observational results on one unary algebra, not behavioral repair.
The architecture-disjoint translation and its alignment gate remain unrun;
therefore the scientific Theta component gate remains **not evaluated**,
even though both diagnostic arms miss its numerical thresholds. Do not infer
that a translated conditioning arm would have the same result.
