# FDN-04: analytic semantic delivery on the head-preserving fibre

## Exact construction

Use the signed fitted coordinate t(z)=sign*(w^T(z-center)). For each H token
split h=v+x into fixed row-space component v and null-space component x;
for L use x=l and no fixed component. Each variable block has radius r,
projected signed readout q, and angle phi between x and q. In a subspace of
dimension >=2, under common angular cap theta in [0,pi], Cauchy-Schwarz and
the spherical triangle inequality give the sharp block support
r*||q||*cos(max(phi-theta,0)). It is attained by the great-circle rotation
toward q, stopping at q when phi<=theta. Zero radius or readout contributes
zero. Sum the block supports and the fixed visible/center terms to obtain
U(theta). The lower endpoint uses the negative readout. U is continuous and
nondecreasing, so bisection certifies the least common angular cap achieving
the signed target, to numerical tolerance. This minimizes the maximum block
angle; it does not minimize total chord energy or guarantee a causal state.
The native blocks have dimension >1. Float64 support arithmetic uses 40
bisection iterations; float32 state delivery uses a 1e-5 target slack. This
is an analytical support theorem with numerical model-instance checks, not
an interval-arithmetic proof of every floating point value.

## Scope and results

Exposed FDN-03 development roots only (12 fit/symbol environments, 128
prefixes each). All parent weight digests and clean exact scores reproduced.
No new task families, no sealed confirmation. Protocol hashed before this
run but not committed prospectively. CPU FP32, one thread, 10.554 seconds
including model reconstruction, excluding process startup. Geometry float64.

| Angular cap | Reachable signed margin +0.25001 / 1536 |
|---|---:|
| 60 degrees | 66 |
| 90 degrees | 256 |
| 120 degrees | 939 |
| 180 degrees | 1280 |

1533/1536 can reach positive sign, including 18 already positive. 256 cannot
reach the slack-adjusted margin. Posthoc thresholds 0.05, 0.10, 0.15 and 0.20
are feasible for 1524,1513,1465,1373 respectively; do not use them to relabel
the frozen gate. Feasible-case median minimax angle 109.406 degrees, maximum
154.995 degrees. Main intervention abstains on infeasible states and reports
all cases ITT. Actual signed margin >=0.25: 1280/1536; strict negative to
positive crossings 1262. Geometry assertions pass for every root. Maximum
head change 9.537e-7, radius error 9.537e-7, matched sham chord error 1.322e-6.

| Arm | I/X target /3072 | Reset correct /3072 | Margin >=0.25 /1536 |
|---|---:|---:|---:|
| Clean | 72 | 3044 | 7 |
| Certified | 1243 | 3026 | 1280 |
| Sham 0 | 446 | 3049 | 7 |
| Sham 1 | 437 | 3047 | 7 |
| Sham 2 | 428 | 3040 | 7 |
| Sham 3 | 423 | 3047 | 7 |
| Head-visible axis + L random | 542 | 3029 | 10 |
| Full opposite donor, unmatched | 3072 | 3072 | 1536 |

Main minus four-sham mean: +26.3509 pp, all 12 positive, root SD 10.7406 pp.
Mean is 40.46% exact I/X counterfactual accuracy vs 14.11% matched shams.
Main adds 1171 desired responses and loses zero. Reset recovered 7, corrupted
25, net -18. Identity: 357/1536; flip: 886/1536. Among the 1280 feasible
recipients, main exact I/X is only 1240/2560 (48.4375%); even good scalar
delivery does not ensure the expected computation. The old fixed 60-degree
FDN-03 edit had 221 positive target occupancies and 545 target I/X outcomes;
the new angle is generally larger, so cross-experiment gains are not
dose-matched. The 4 new random shams match the new dose per block. Donor
violates head parity and is an unmatched diagnostic ceiling. Oracle-conditioned
sign is used; this does not establish an autonomous repair algorithm.

## Decision and evidence scope

Exact support construction validated with three unit tests, including 480
circle-cap grid comparisons of 8193 angles and antipodal, inactive and
minimum-cap cases. Neural observations are exposed-data exploration only.
The original 90% delivery gate still fails. Worst observed root sham-clean
change 23.046875 pp exceeds the hypothetical 20 pp target. The 95/95 tail
bound is uncalibrated (minimum 59 independent calibration roots). EvalMath
strict exit 2, REPAIR_INTERVENTION_DELIVERY, statistical gate blocked.
Conditional approximate power estimate does not license scaling. The next
experiment should characterize the future-equivalent state using two or more
coordinates fitted on training-only counterfactual futures, and compare
H-only/L-only support and head-null donor transports at matched actual dose.
Freeze a new protocol and fresh model/symbol roots before any empirical
claim. A lower margin may be evaluated prospectively, but cannot pass the
existing gate retroactively. Keep the exact support certificate as an
independent mathematical result.

## Replay

From a complete BPD checkout with CPU torch, run:

    python -m research.bpd_foundations.fdn03.causal --out runs/fdn03
    python -m unittest research.bpd_foundations.fdn04.test_certified -v
    python -m research.bpd_foundations.fdn04.certified --parent runs/fdn03/receipt.json --out runs/fdn04
    python -m research.bpd_foundations.fdn04.certified --parent runs/fdn03/receipt.json --out runs/fdn04-replay

Then run EvalMath preflight.py blob bc45006d675378ab963aae42dd3270939e25e150
with --pilot runs/fdn04/pilot.json --report --strict. Compare roots and
raw_sha256 across repeats; ignore wall seconds and compare parent weights
rather than parent receipt file hash when regenerating parent receipts.
Local Python 3.13.5, torch 2.10.0+cpu; native checked excerpt from BPD blob
bd77914c409e997bd343d47b1f6f0ba4d9915913, FDN03 causal blob
877ec48ae8cddce0251ac60e90a3b13c3382916f. DNS blocks a full checkout in the
container. Native imports use a local excerpt bridge; full-checkout and
hosted CI are unverified. Both same-host runs matched all root metrics and
12 raw digests exactly. Local test suite and compilation passed. A separate
postprocessing one-liner had a syntax error and was corrected; no fit or
raw output changed. Complete raw receipts and parent receipt in offline
ZIP; SHA256 receipts are committed. No weights, protected cohorts or GPU.
