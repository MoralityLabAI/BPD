# TRN-08 preliminary native intervention preflight

Status: **pilot only; native lens tournament not run**. The attached preflight
uses eight previously exposed prompt roots from an earlier native site-17
intervention, not fresh tournament roots and not the intermediate-token lens
accuracy endpoint. It cannot estimate the primary tournament contrast or
establish a calibrated sham floor for it.

The earlier development receipt contains BPD component deletion, equal-dose
rotated-sham and dense-reference clean-token log probabilities. The input
file uses one row per prompt root: paired effect = BPD log-probability change
minus rotated-sham log-probability change; sham effect = rotated-sham change
from dense. The observed mean paired effect is -0.0198965 nats; the largest
absolute sham change is 0.1756522 nats. Eight convenience prompts are not
verified independent sampled worlds. The source receipt's SHA-256 is
`b4a4fac2715b6f889b962db1b68d3d76b3c61be98a3666299ac054d998f52e8e`.
It was produced by a prior separate native replay and is not reproduced here.

EvalMath preflight source SHA-256:
`c2621a7900930f81ed53799ce439ee1c8f2d7006918a04ef57b5381630d15494`.
The 0.05-nat floor, 0.1-nat target, 16 comparisons and 64 hypothetical roots
are illustrative planning inputs, not a registered native-lens analysis.
The strict verdict is `REDESIGN_OR_PILOT_ONLY`: the held-out population is
unsealed, independence is unverified, the 95/95 sham quantile is uncalibrated,
and the observed mean fails the illustrative floor. In particular, the
normal-approximation world count in the machine receipt is **not** a power
estimate for the requested tournament. No confirmation is authorized by this
receipt. Fresh root-level lens outcomes and matched-sham calibration are needed.

Reproduce, using the pinned EvalMath copy:

```text
python skills/evalmath-mechinterp-power/scripts/preflight.py --pilot TRN08_PRIOR_PREFLIGHT_INPUT.json --out TRN08_PRIOR_PREFLIGHT.json --strict
```

The command exits 2 for the recorded pilot-only verdict. Paths in the command
are relative to their respective EvalMath and BPD source trees.
