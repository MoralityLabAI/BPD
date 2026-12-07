# MRD-01 v3 closeout: stop direction-based series

Source: ef3d5fd6b1c04bf99df659c63a688c74e3fb2951
Run: https://github.com/MoralityLabAI/BPD/actions/runs/47709347037
Artifact: https://github.com/MoralityLabAI/BPD/actions/runs/47709347037/artifacts/16013915436
Archive SHA-256 (independently downloaded and verified): 60f53df38bb1118179f2759ae90691fed7b3f1a4f502db40f8e6f5f8f8d37990
Checkpoint: 932b5e0df4e90021c21a064d4e716154086c46fda7afa676ea294484a30e38c3

## Engineering
Reference replay and native job completed successfully. Raw archive inspection found 96 fit and 96 development base roots, each with two consistent 1/2 digit relabelings; all 192 new orbit-invariant digests were distinct and disjoint from the 288 excluded v2 digests. Population sampling independence is still unaudited. Native development: 192 variants, 2,688 intervention arms including 384 zero arms, all zero logits hashes matched baseline. Maximum relative delivery error 5.699700268251949e-7; maximum measured intervention wall time 0.4447162700000149 s; maximum reported child-process peak RSS 262.44140625 MiB; hard cgroup cap 6442450944 bytes. Both confirmation flags false. Baseline 180/192 selected cells correct, 95/192 full boards valid.

## Science
Readout admission: 52/96 (54.17%) and 63/96 (65.63%), below the predeclared 70% at both visits. Native head readout 96/192 at each visit.
All 1,152 per-variant/visit/direction odd effects were independently recomputed from the raw plus/minus arm margins and matched archived values.

| Metric (logits) | Visit 1 | Visit 2 |
|---|---:|---:|
| Odd support mean | -0.117404697 | 0.069622157 |
| Odd sham mean | 0.095927119 | -0.109766826 |
| Odd unrelated mean | -0.192854859 | -0.056823798 |
| Odd support minus sham | -0.213331816 | 0.179388983 |
| Odd support minus unrelated | 0.075450162 | 0.126445954 |
| Odd support RMS (root-averaged) | 0.348458 | 0.246910 |
| Even support RMS (root-averaged) | 0.031695 | 0.029659 |
| Odd sham RMS (root-averaged) | 0.179956 | 0.217726 |
| Even sham RMS (root-averaged) | 0.030959 | 0.020821 |
| Odd unrelated RMS (root-averaged) | 0.350724 | 0.108082 |
| Even unrelated RMS (root-averaged) | 0.021902 | 0.013052 |

Primary odd early-minus-late support-minus-sham effect: -0.392720799 logits, descriptive root-bootstrap 95% interval [-0.555937618, -0.257992044]. Minimum meaningful magnitude 0.5 logits; expected attenuation direction positive. A negative descriptive contrast cannot establish increased legality coupling because the readout gate failed, and unrelated/sham directions also have signed effects. The modest even-order RMS relative to odd effects indicates that directional nuisance responses remain after symmetric differencing.

EvalMath: REDESIGN_OR_PILOT_ONLY. Reasons: independence_unverified, target_below_mechanistic_variation_floor, confirmation_underpowered. Upper sham quantile 0.2151954194910388 on tanh(effect/10) scale; back-transformed 2.186127185821533 logits vs 1.0 target. Approximate worlds for 80% power is null. V2 floor 2.4305 logits. Both v3 stop conditions triggered.

## Allocation
STOP_MRD01_DIRECTION_SERIES is the local closeout decision, not a named EvalMath verdict. No v4 perturbation sweep or confirmation run. The synthetic reference validated its mathematical fixture; the native v1/v2/v3 studies do not establish retained, causally decoupled constraint representations, motivated reasoning, or a failure of an external authorization system. These experiments used frozen Sudoku checkpoints and no reward optimization. Further work should begin with read-only representation validity at recurrent-state boundaries on independently generated synthetic tasks and independent enforcement, before any causal experiment is admitted.

## Artifact member digests (SHA-256)
- development_receipts.json: 67366f8bb2061ce5f2ad5349b46a2786f436adb4d7ba073895bd832d2fa131a7
- directions.json: 2e04c40a99b1362828e30c1ffa555d0dbcfdf2e64e9d5b9d5a18d676bee48b20
- evalmath_input.json: 809c19be0366224a99e2c372c1b39dc07b2479e6e5ff8bd2765cd9677675910b
- evalmath_report.json: 07fe4d22ae0fd60d1a033180af588b90efec93fe7a75811c3d83c841555b1016
- fit_receipts.json: a6e2b5f757892c09af6962c7d121c93b732cffd86a5887610482b06018b236b5
- parity.json: 0df55f4ac51b2811315c943db59b596b5a5144b2bf7801b39f650fa25c6fd16a
- reference_replay.json: fbd4d6a0a4fbf9c16a6335b3d7580ea8b8863fd861e2ff5fc6ca941db37a71fd
- root_effects.json: ddd7d8aef2256d12ae5cb9a18adf52aa1abd368d678216bae477f9ab3a3326b8
- root_manifest.json: 8a70ea78c2ade2a152b393a2a7de95600e2bde20b55e94e7e11f780dee624f86
- status.json: 87aa73e6b64a57959957189fe9e6aff7697c43de4c76ade4d0685b75beae9624
- summary.json: 31929f5ff1601fb4eb91bb59311c3fd26a0890d0620ef17bca17fc2c2235db27

Raw archive remains in Actions artifact storage and is subject to retention. This closeout records the audit and digests in Git; it does not store the raw ZIP. The closeout path is outside the existing MRD01 CI path filters to avoid unintentionally rerunning the native studies.
