# RLT-MAXIMIN-03: matched joint-state geometry

**Development result:** the larger-budget joint H/L intervention reached 260/512 all-four reversible signatures (50.78125%), versus 179/512 (34.96094%) for L-only at identical combined per-token Euclidean chord. Paired gain +15.8203125 pp, 87 gains and 6 losses, four positive roots: +19.53125, +1.5625, +18.75, +23.4375 pp. This clears the registered +10 pp effect floor. It fails the separate 80% recovery gate. Do not commence a new learned recurrent lens or confirmation run on this evidence.

| Mode | All-four /512 | Full16 /512 | Full20 /512 | Reset correct /7168 | Gross reset corruption /7168 |
|---|---:|---:|---:|---:|---:|
| Clean | 2 | 2 | 2 | 7060 | 0 |
| Common H | 9 | 9 | 7 | 7066 | 59 |
| Common L | 7 | 7 | 4 | 7109 | 11 |
| Common joint | 15 | 14 | 8 | 7099 | 33 |
| Large L | 179 | 157 | 97 | 7119 | 31 |
| Large joint | 260 | 240 | 153 | 7116 | 38 |

Four independently fitted model/symbol roots within one unary algebra; 128 prefixes per root. All 20 one/two-step words per recipient. Counts are repeated within roots. All-four means II, IX, XI, XX simultaneously; Full16 is every two-step word. The oracle supplies the opposite bit. This is an outcome-informed privileged solver, not a trainable lens or generalizing policy. Two restart solutions per mode, 24 AdamW updates each, selected per recipient by actual minimum reversible full-head margin. All 31 arms per root, including both restarts, scalar and two random shams, retained. Large L random controls scored 1/512 each; joint controls 3/512 and 0/512. Scalar large L 26/512, scalar large joint 17/512. Joint improvement occurs in the optimized directions, not in the untrained centroid control.

## Geometry

Let H=v+x, with x in ker W for the entire 11-row output head W; rotate x and L on their own spheres. The combined per-token chord is B=sqrt(d_H^2+d_L^2). Common B=1.5 min(||x||,||L||), average 1.89951. Large B=1.5||L||, average 8.48527. At large dose joint H chord=min(B/sqrt(2),1.5||x||), remainder allocated in L. Mean H squared-chord fraction across tokens is 0.08414049. No recipient permits the full large B in H alone on both tokens even with the full diameter cap. The fixed allocation is one feasible choice, not a globally optimal split. The raw-state audit verifies head parity, both radii, individual and total chords after FP32 cast; maximum discrepancy 1.5380871687398212e-7. H may change during later native steps.

Joint Full16 accuracy is 46.875%; gross reset corruption is 0.5301%, within the 5 pp veto. The union of the two selected large-dose success masks is 266/512 (51.95%), still below 80%. The observed advantage supports testing the fixed joint allocation in further development. Small-dose localization is inconclusive; optimization degrees of freedom differ across allocations. None of these finite searches is an upper bound on the attainable set or a proof of impossibility.

## Compute decision

Pinned EvalMath commit 814bc8f4bdac895f13c2811a204ba711503b8516, preflight.py blob bc45006d675378ab963aae42dd3270939e25e150, --report --strict exited 2: CALIBRATE_SHAMS, PILOT_SIGNAL_ABOVE_FLOOR, statistical gate BLOCKED. Four roots, one comparison, 1/128 resolution, worst observed paired random-sham contrast 0.78125 pp. The 95/95 sham tail and held-out cohort are absent; hypothetical normal-power estimate of 8 roots is conditional and not confirmation authorization. The experiment's additional 80% all-four and Full16 gates fail. Prioritize an adaptive H/L energy allocation or better solver at matched combined B before commissioning large sham calibration or new lens training. Preserve the original registered outcome. No GPU, downloads, sealed data, remote model calls or merges.

## Replay and provenance

Registration commit c14e5b279f9c1b7fc6528f7e442e03a116f83a38; parent MAXIMIN-02 21ffae75c65dd4ae7adb003b4201fe2c2e25ace4. Source blob 750c2756b16c71671077230946e772003738773c. Four designated fresh seeds 1268301..1268304; no global seed-registry audit. Smoke 1268399 excluded. Python 3.13.5, PyTorch 2.10.0+cpu, NumPy 2.3.5, one thread. Local native excerpt bridge from the prior replay archive; parent experiment, FDN03 and preflight blob hashes verified. Full checkout blocked by GitHub DNS. Three unit tests passed. Smoke and smoke replay audited 79,360 endpoints each; same-host root and raw hashes matched. Main and replay audited 317,440 endpoints each, all root metadata (excluding receipt wall time), fitted-weight hashes and raw NPZ hashes matched exactly. Main 58.516 s; replay 58.905 s, excluding startup. Independent audit reconstructs labels, scores, recorded state geometry and restart selection, not native forward execution. Hosted CI and cross-host/full-checkout execution unverified.

From a full BPD checkout with CPU Torch and NumPy, use fresh output directories:

    python -m unittest research.bpd_foundations.rlt_maximin03.test_experiment -v
    python -m research.bpd_foundations.rlt_maximin03.experiment --smoke --out smoke
    python -m research.bpd_foundations.rlt_maximin03.audit smoke
    python -m research.bpd_foundations.rlt_maximin03.experiment --out main
    python -m research.bpd_foundations.rlt_maximin03.audit main
    python -m research.bpd_foundations.rlt_maximin03.experiment --out replay
    python -m research.bpd_foundations.rlt_maximin03.audit replay
    python /path/to/pinned/EvalMath/skills/evalmath-mechinterp-power/scripts/preflight.py --pilot main/pilot.json --report --strict --out main/preflight-report.json

Compare roots and raw_sha256 in receipt.json, ignoring wall_seconds. Offline archive contains actual raw witnesses, source bridge, exact upstream parent/source and preflight, both complete runs and independent audits, test logs and SHA-256 inventory. The archive is supplied in handoff; Git stores compact results and the archive manifest.
