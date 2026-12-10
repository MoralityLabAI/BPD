# FDN-03: head-null streaming counterfactual development

**Allocation: repair intervention delivery.** Scope: new development pilot inside a
single finite unary algebra. Twelve independently fitted model/symbol environments,
12 distinct token mappings, 128 prefixes per root, 4 successor operations each.
No confirmation cohort was generated or sealed. No GPU.

## Results
One CPU thread, 14,082 parameters, 128 training updates/root. 10.531 s
excluding process startup. Training/readout fitting uses only prefixes of
length 0..2. Intervene at length 3. Model receives only the next operation.
The oracle labels supply the target bit and intervention sign.

| Arm | I/X counterfactual exact argmax / 3072 | Reset exact / 3072 | Opposite decoded bit /1536 |
|---|---:|---:|---:|
| Clean | 72 | 3044 | 18 |
| Head-null H + L axis | 545 | 3025 | 221 |
| Sham 0 | 98 | 3055 | 14 |
| Sham 1 | 93 | 3050 | 18 |
| Sham 2 | 102 | 3050 | 14 |
| Sham 3 | 104 | 3052 | 17 |
| Head-visible axis + L random | 137 | 3033 | 23 |
| Opposite training donor (unmatched) | 3072 | 3072 | 1536 |

Primary: mean per-root main minus mean four-sham I/X counterfactual accuracy
+0.14510091145833334 (root SD .081713); all 12 positive, 7 above registered
+0.10 scientific minimum. No calibrated tail bound; observed maximum absolute
sham-clean contrast .046875. Causal effect is on counterfactual outcomes, not
improvement of the original task. Main axis produced 473 new desired I/X
responses, lost zero previously desired; resets recovered 7, corrupted 26.
Full-head maximum change 2.862e-6, H/L norm error <=2.385e-6; worst sham
chord mismatch <=2.862e-6, below 1e-4 tolerance. The visible head baseline
intentionally fails head parity, and full donor changes both head and dose:
neither is a head-null causal substitute.

Clean bit decode 1518/1536. Main opposite decode 221/1536, including possible
already-opposite clean states: this is final target-state occupancy, not
221 verified transitions across the boundary. Below the 90% delivery gate.
Descriptive posthoc: 217/442 I/X target outcomes among edited states decoded
as opposite, 328/2630 among the remainder; conditioning on post-treatment
readout cannot identify mediation. Identity 170/1536, flip 375/1536 after
main edit. Both lag full donor. Reset accuracy 3025/3072 versus clean
3044/3072; do not claim invariance. One root had zero opposite decoded states
after edit yet some counterfactual successor responses. A scalar decoder is
insufficient evidence of a unique causal coordinate.

## EvalMath
Executed the exact upstream preflight.py blob
bc45006d675378ab963aae42dd3270939e25e150 with --report --strict.
Exit 2, REPAIR_INTERVENTION_DELIVERY, pilot signal above science floor,
statistical gate blocked, no confirmation authorized. Root independence
is conditional on one fixed algebra; do not generalize across task families.
The 12-root sham tail is uncalibrated; 59 independent calibration roots
would be required for the registered 95/95 nonparametric tolerance bound.
The six-root approximate power estimate is conditional on the uncalibrated
variation floor and hypothetical target; it does not override those gates.

## Replay and provenance
Run from a complete BPD checkout:
    python -m py_compile research/bpd_foundations/fdn03/causal.py
    python -m research.bpd_foundations.fdn03.causal --out runs/fdn03
    python -m research.bpd_foundations.fdn03.causal --out runs/fdn03-replay
Run the above pinned EvalMath script on runs/fdn03/pilot.json with
--report --strict. Compare the receipt roots, weight digests and raw_sha256
fields across replays (wall time excluded). Both local runs matched exactly.
Python 3.13.5, Torch 2.10.0+cpu. The original full repository checkout was
unavailable due to container DNS; local run reused the FDN-02 native source
excerpt (parent BPD blob bd77914c409e997bd343d47b1f6f0ba4d9915913).
The source imports the canonical BPD module for full-checkout runs.
Hosted integration and cross-host numerical replay remain unverified.
Raw per-root files contain all 8 arms' logits, predictions, codes and states;
the offline replay bundle carries the full receipt and raw records.
Summary stores raw file and weight digests, aggregate arm certificates,
and per-root effects; the original protocol was written and hashed before
local readout but not pushed prospectively. No sealed historical data touched.

## FDN-04: mathematically certify semantic delivery before recurrence
On exposed FDN-03 roots, derive the attainable interval of the fitted
linear coordinate under the product of H head-null spheres and L spheres.
For H visible part v and null radius r, the maximum signed coordinate
contribution is the visible contribution plus r times the norm of the
projected signed readout. L has the analogous full-space support function.
Sum these to certify feasibility without a direction/angle search. Also
derive the support bound under the registered chord caps (spherical caps).
Find the smallest common angular cap that delivers a fixed positive target
margin when feasible, preserve actual per-token radii/head and match sham
chords. Report infeasible cases separately in ITT. Only after a fresh
delivery-qualified intervention, compare future operations with donor,
sham, and head controls. Avoid calibration spend before fixing delivery.
