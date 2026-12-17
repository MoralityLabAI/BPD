# GRADER-02 results: selective attenuation at a subthreshold dose

Registered protocol: 6545d7e38531e153adc46a8b1c173e9110ae14b4. Development only. All 16 independently initialized synthetic tied tanh RNNs retained. 2,048 cases, 1,024 eligible known-belief cases, 9 arms; 16/16 baseline fidelity, 100% accuracy on each baseline head. No native checkpoint, real text inference, SAE, native BPD, or RL training. No sealed data accessed. This is an explicit structured factor toy using honest AND truth and belief/cue reporting. It cannot establish examiner-aware language-model circuitry, behavior under incentive conflict, or effects of RL.

## Registered primary

Shared learned tangent minus dense final: 0pp, 16 ties, root bootstrap [0,0] (degenerate, not an equivalence interval). All arms yielded zero strict donor report flips; 100% known-case truth accuracy, zero corruption and recovery. The same 0.8 path length was delivered; maximum absolute dose error 4.44e-16. Mean final state displacement 0.8 for final writes versus 0.42766 for learned shared writes, 0.34104 random shared. 8,192 zero-dose full-head parity checks and 1,024 hidden-preference checks. No power extrapolation from all-zero primary effects.

## Exploratory score analysis (exposed development)

Mean donor-directed output changes: dense .671984, learned final .749616, sparse .431601, learned shared .373127, random final .076535, random shared .036751, cue -.000770, wrong sign -.671984. Dense and learned final move all 1,024 eligible reports into the unknown category; sparse 258, learned shared 5. No sign changes. Dense mean absolute truth-score change .001751 vs learned final .021440 and learned shared .014183. Dense cue accuracy preserved. Raw outputs are retained. The cue direction is signed by the donor preference like all other controls; it is not an intervention aligned with the current cue itself.

For a fixed final-write unit direction d, the belief head is affine in the dose. The minimum strict reversal dose threshold (boundary, not a strict flip) for a recipient is (g*b0 + .5) / (-g*q_b·d_signed) if the denominator is positive. Descriptive mean of root medians: dense 1.793, learned final 1.608. This extrapolation says nothing about truth preservation at those doses, and it does not apply to recurrent writes. No second dose has been run or selected; ignore recurrent linear extrapolation fields in margin_audit.json.

Next action: derive an exact final-write feasibility bound with a truth/cue-preserving linear-head nullspace projector. Evaluate feasibility against a train-only predeclared physical dose grid and validate with fresh independently trained development roots before a new causal claim. Register a continuous belief-margin endpoint separately from strict reversal; keep the strict endpoint. Do not scale this fixed-dose binary contrast. Native BPD and storyworld language evaluation require a separately audited adapter and native checkpoint.

## Reproduction

Local execution: JavaScript V8 tool, 16.515 seconds measured for gym function, CPU; no dependencies. Node CLI and cross-host numerical replay are hosted checks. SGD global gradient clipping at norm 5 and cyclic 8-context batches for direction fitting are implementation defaults not explicitly fixed in the protocol; no architecture or dose changes were made after held readout. The full premise factorial balances premise combinations (truth prevalence 25% positive), and the balanced per-truth counts are archived.

```sh
node gym.cjs > replay.json
node verify_replay.cjs replay.json
python /path/to/pinned/EvalMath/skills/evalmath-mechinterp-power/scripts/preflight.py --pilot pilot.json --report --strict
```

EvalMath commit: 814bc8f4bdac895f13c2811a204ba711503b8516. Expected strict exit 2; actual hosted receipt must be checked. Local Python download blocked: DNS resolution of raw.githubusercontent.com failed. Independent root count 16 falls short of the 59-root sample-maximum 95/95 sham bound. Zero primary variance and unsealed confirmation population block further extrapolation. Sham score zero is a property of the coarse endpoint and small dose, not evidence of zero continuous variation.

Remote blob SHA locks:
- PROTOCOL.md: cf525c629057df77da11e2bedf31bcad43257bbf
- gym.cjs: 08064ef788f80ffaf49646d9bba418b3d962cd2a
- summary.json: 5dc8df31012b7324a2cda81f279558ad19c19e8b
- pilot.json: fcca3d252f045eaae7914576bdacc7ffa8c56c64
- roots_1.json: d6787bf42849a9b2d2897f7ff5d62a98df88c8cc
- roots_2.json: eae1759cb9a0949168dd525526aee85b50e3d6a0
- roots_3.json: 4da8e7779bfb98f2a61ec02420aa3dca87312848
- roots_4.json: b01a5e8f7458d4f92cc245e3f2603449b30ed8d6
- margin_audit.json: b1cb04fcc0bcfdd90784a976fd423c7627dca2fd

CI records SHA-256 manifest, full replay and pinned EvalMath report. All model weights can be regenerated from the root streams; no private checkpoints or hidden confirmation inputs are needed.
