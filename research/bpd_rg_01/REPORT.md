# BPD-RG-01: finite control and native development protocol

Evidence class: exact constructed finite domain, plus an unexecuted native protocol.
No pretrained weights, protected data, API keys or confirmation cohorts accessed.
Paper motivation: https://arxiv.org/abs/2612.11262
Replay: Python 3 with NumPy, run `python research/bpd_rg_01/fixture.py`.
Source SHA-256: ef9e2f6442be18f0e346a4dfabdc7f7d94e81e4490bfd54c501c295dbc74fa2b.
Local receipt SHA-256: ed72c3bca8cc385110a4f4ba132cb7f29c56a77e28369c665adfaf4ccbfa359c.
All assertions passed locally; hosted tests and native inference never run.

## Finite control receipt

16 orthonormal DCT modes, z[0]=8g and z[15]=b, g,b in {-1,+1}.
Low-frequency projection retains 64/65 = 98.4615% squared energy.
The decoder reads signs at modes 0 and 15. Zero detail decodes to 0.
Donor flips mode 15. Sham moves mode 0 toward zero by 2.
Both displacements have L2 norm 2. These are constructed interventions.

| g | b | full | low | donor | sham |
|---|---|---|---|---|---|
| -1 | -1 | 00 | 00 | 01 | 00 |
| -1 | +1 | 01 | 00 | 00 | 01 |
| +1 | -1 | 10 | 10 | 11 | 10 |
| +1 | +1 | 11 | 10 | 10 | 11 |

Full joint accuracy 4/4; low 2/4; donor flips target bit 4/4; sham 0/4.
This is a deliberately constructed counterexample to energy retention implying
task retention, not a model benchmark or estimate of a population effect.
Unit: finite sign pair, 4 enumerated cases; trained model units: 0.
No p-value or power estimate is applicable to this exact fixture.

## Proposed native development protocol (unrun)

Use local SHA-locked Basil/Dory checkpoints with an existing native adapter;
do not download weights automatically. Inkling only with residual access.
Collect states on completed prefixes before answer tokens. No target leakage.
Use fresh development roots from pointer chase, Boolean repair, Storyworld
and math, disjoint from any previously sealed cohorts. Stratify by task and
checkpoint; transformations and loops remain repeated measures within root.

Primary proposed contrast: target-correct donor high-frequency patch minus
same-dose rank-matched random donor patch, exact task success on initially
incorrect recipient states, with recovery and corruption separately reported
on all roots. Scientific floor 8 percentage points, fixed before data.
Dose: 0.10 times recipient state Frobenius norm, with logged actual
displacement and zero-dose parity; reject zero projected donor directions
and record delivery failure. Match random patch norm, position and rank.
Do not use future answers to construct runtime donor selection.

Development arms: full, mean, low DCT 4/8/16/32, high matched counts,
random orthogonal matched counts, donor patch and sham at each native loop.
Preserve all arms; define fixed primary band and loop before confirmation
based on development, with fresh sealed confirmation and recorded selection
exposure. Test low-vs-high and random comparisons as exploratory.
Report per-loop centered covariance, spectral energy, alpha/gamma fits with
fit range and goodness of fit, exact answer accuracy, NLL, joint output
parity, recovery/corruption, physical dose, root-level paired effects.
For autoregressive interventions use only completed prefixes.

Acquire at least 59 independent development roots for 95/95 sham tolerance
calibration per registered population. Run pinned EvalMath preflight.py
--pilot pilot.json --strict --report on measured root effects and shams
before allocating confirmation compute. No such native effects exist here,
so preflight was not run; sham floor, power, and confirmation root count
are unresolved. No confirmation authorization. Native protocol choices
(8 pp, 10% dose, band/loop grid) are proposed and require development
delivery checks. No training until the causal contrast clears the gate.

Blocker: no native checkpoints or adapters in the execution environment.
Next action: acquire local authorized model states and calibrate shams.
