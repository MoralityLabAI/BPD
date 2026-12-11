# BPD-QV-02: synthetic CPU development pilot (2026-12-11)

Evidence: **PILOT_EFFECT_BELOW_FLOOR**. No confirmation authorized. Independent reconstruction; prior QV-01 checkpoints/source unavailable. Motivation: arXiv:2604.03420. The tested intervention is covariance-weighted matrix SVD, not the BPD package or the exact recurrent Jacobian metric.

Eight independent initializations with independently sampled label permutations, 23 states, 8-dimensional latent state, 560 weights, 512 receiver cases/root, 5 repeated depths (1,2,4,8,16); 17 arms. Three donor families: random maps, random permutations and translations; separate affine receiver generator, with same general transition task structure. Random permutations can in principle contain receiver maps; exact train/test table overlap was not audited. Each root pretrains 200 steps and trains matched FP/STE-QAT donors 100 steps each on identical random streams; receiver FP and QAT are matched, and all donor selection uses the shared pretrained model and donor data only. Rank 2 per matrix; rowwise symmetric fake quantization. Pre-norm matched weighted/SVD and four random rank-2 shams, all recorded after rounding. Post-quantization physical displacement not exactly matched. Primary development contrast weighted3 minus svd3 across five depths. 80 planned comparison slots (16 non-PTQ arms times five depths; conservative family), 8pp scientific floor, 12pp hypothetical target, 64 hypothetical confirmation roots; these planning values were entered after pilot, no prospective seal or confirmation. Sham effects are sham minus PTQ3, one max magnitude per root, 95/95 bound absent (8 roots vs 59 minimum). No sealed cohorts accessed.

| Arm | mean accuracy % | depth16 accuracy % |
|---|---:|---:|
| fp | 91.729 | 80.591 |
| ptq3 | 74.844 | 43.091 |
| qat3 | 84.043 | 66.431 |
| mean3 | 70.366 | 41.650 |
| svd3 | 71.733 | 41.260 |
| weighted3 | 74.688 | 50.781 |
| ptq2 | 14.668 | 4.688 |
| ptq4 | 90.137 | 76.392 |
| qv3_to2 | 14.741 | 5.176 |
| qv3_to4 | 82.476 | 61.133 |
| qv4_to4 | 88.447 | 72.412 |
| qv4_to3 | 67.144 | 32.397 |
| core3 | 75.547 | 50.903 |
| sham0 | 58.564 | 17.700 |
| sham1 | 58.062 | 20.581 |
| sham2 | 62.520 | 28.003 |
| sham3 | 59.443 | 23.413 |

Primary mean +2.9541pp, root SD 12.4034pp, descriptive 50k root bootstrap [-4.0967,11.6748]pp. At depth16 +9.5215pp, 3/8 positive, root bootstrap [-3.6621,27.6123]pp. Core-only depth16 +7.8125pp over PTQ3; overall +0.7031pp. Weighted RMS drift depth16 1.425 vs SVD 1.735, PTQ 1.653. Weighted pre-norm 2.17263, delivered 4.22630; SVD pre-norm 2.17263 delivered 4.30511; random shams delivered 4.20624-4.36413 by arm mean. Across roots/depths weighted repairs 1918, corruptions 1950 relative to PTQ3; SVD 1595/2232; core 1832/1688. Full 3bit QV reduces accuracy. Cross-bit transfer usually worsens results. Strong 4-bit PTQ is a separate bit-budget comparison; no AWQ/GPTQ, packed runtime or actual BPD projection tested.

Replay: Python with torch 2.10.0+cpu, one thread, run `python experiment.py --roots 8 --steps 100` (~21s measured) and `python -m unittest -v test_experiment.py` (5/5 local tests). `counts.csv` contains all integer correct counts, five slash-separated depths per arm, each denominator 512. Compare replay counts to CSV; full JSON can differ in elapsed seconds. No full numerical second-run audit yet. Local experiment.py SHA256 b129c06f4f1b9243cc09baceeb21e75f8c64a286f82291af2af5098acb83ed27, git blob 8473b4abac38f970c914828a34c32eb08ab7c63a. Original detailed local results.json SHA256 8eade4b787ed4a42f51e01ae74841f598ffae0676a97c001ac5531502cd9c463 (full detailed receipt is separate local artifact; remote counts are complete for accuracy, not per-root drift/recovery). Planner source path MoralityLabAI/EvalMath/skills/evalmath-mechinterp-power/scripts/preflight.py, blob bc45006d675378ab963aae42dd3270939e25e150, hash verified on local reconstruction, ran `python evalmath_preflight.py --pilot pilot.json --out preflight.json --strict --report`, exit 2. Mean effect below 8pp floor, worst observed sham 41.1328pp, required ~175 roots for hypothetical target even before calibrated sham floor. No hosted checks run. Stop scaling same intervention; redesign physical delivery.

Next QV-03: freeze exact post-quantized operator displacement matching, use rank-matched SVD/shams, quantizer-specific donors, core-only vs readout ablations, source-only fit of Jacobian-weighted geometry (JVPs), separate held-out task generators and root cohorts. First test on CPU, collect 59+ independent sham roots if pilot exceeds 8pp floor. Use 3050 only after resolving delivery and pilot signal; retain failed seeds. Do not open any prior sealed populations.

## Posthoc split and replay audit

The receiver evaluation stream is fresh but **not an unseen-table split**. All 483 affine maps appeared in receiver training in each root. Of 4096 evaluation draws, 1416 repeated a training (initial state, table) tuple; 2680 did not. Treat all observations as development. Same-root audit reran training and reproduced all eight original root dictionaries exactly, including all 680 accuracy cells, recovery/corruption, drift and weight norms. No cross-host replay performed. Original statements about absent second-run replay are superseded. `python overlap_audit.py` reproduces this audit after running experiment.py. All per-root unseen-input counts are in `unseen_counts.csv` with per-root denominators. On these 2680 draws, equal-root mean/16-loop accuracy: FP 91.804/81.108, PTQ3 74.409/42.472, QAT3 83.915/66.158, SVD 71.788/41.362, weighted 74.890/50.886, core-only 75.693/50.960. This is a posthoc subset, not a new independent sample. Full local overlap_audit.json SHA256 c2b24352dcfe4539214a6bac17c40e06fbe91550a78ffa89deeaf1734e2e8d0f. Next experiment must partition entire transition tables and generator families, not only RNG seeds.
