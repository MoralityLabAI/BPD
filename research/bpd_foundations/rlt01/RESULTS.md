# RLT-01: causal writeback signal; Muon recipe stalls

Registered before model outcomes at be874f9b141e88176a951cc135b4ae0460b05f69. Frozen native TRM on one unary algebra, 12 independent model/symbol roots, 128 held-prefix recipients each, 20 continuations, 12 arms. 368,640 scored endpoints, correlated within root. 532 lens matrix parameters. No pretrained weights, GPU or protected cohort.

Primary D-B on joint I/X is +1/1536 = +0.065104 pp (4 gains, 3 losses; 1 positive, 1 negative, 10 tied roots). Misses +10 pp minimum and scalar/fitted-direction vetoes. D gross reset corruption 144/21504 (0.67%) passes 5 pp veto. Pinned EvalMath v2 report: PILOT_EFFECT_BELOW_FLOOR, exit 2, statistical gate BLOCKED; 1.5625 pp observed maximum sham contrast, no 95/95 tolerance bound, no confirmation sealed. Hypothetical normal-based resolution 10.18 pp with 64 roots assumes the scientific floor; it does not justify scaling a near-zero signal.

| Arm | Marginal I/X /3072 | Joint I/X /1536 | All reversible /1536 | Full signature /1536 | Reset /21504 |
|---|---:|---:|---:|---:|---:|
| clean | 87 | 3 | 0 | 0 | 21277 |
| A | 381 | 22 | 7 | 7 | 21183 |
| B | 168 | 9 | 6 | 6 | 21202 |
| C | 1206 | 155 | 9 | 9 | 21169 |
| D | 330 | 10 | 2 | 2 | 21192 |
| shuffled_D | 94 | 4 | 1 | 1 | 21268 |
| scalar | 518 | 28 | 7 | 6 | 21142 |
| fixed | 352 | 15 | 2 | 2 | 21279 |
| sham0 | 113 | 5 | 2 | 2 | 21252 |
| sham1 | 115 | 4 | 1 | 1 | 21268 |
| sham2 | 122 | 5 | 2 | 2 | 21269 |
| sham3 | 122 | 4 | 1 | 1 | 21281 |

Secondary C (causal AdamW) exceeds scalar by 22.40 pp marginal I/X and 8.27 pp joint I/X; exceeds A (observational AdamW) by 8.66 pp joint I/X; full signature only 9/1536. These descriptive signals motivate a fresh registered primary, not confirmation. C gross reset corruption 205/21504 (0.95%). C-D optimizer recipe gap on joint I/X 9.44 pp. Same nominal lr, 96 updates, identical initialization, different optimizer dynamics; no LR sweep and no proof of intrinsic Muon inferiority. Observational loss A/B .1057/.5726; causal loss C/D 3.3506/6.4159, consistent with incomplete optimization but no identified cause. Mean readout accuracy is high for all arms (counts in summary) and does not establish causality.

The RLT-inspired residual is rank four, applied once to L, oracle requested opposite bit, shared across training prefix lengths; it is not yet deployed at every physical layer, learned gating or repeated correction. Train-only target centroids; no evaluation future queries during fitting. A new trial should compare matched training convergence and actual parameter update RMS, with train-only optimizer calibration, fresh model roots, and an objective over two-step continuation consistency. Keep the scalar and fixed fitted baseline. Stop scaling current D-B recipe; no TPU/GPU or confirmation. Register new primary before opening fresh outcomes.

## Verification
Local CPU Python 3.13.5/Torch 2.10.0+cpu/NumPy 2.3.5, one thread, 42.51 s. Git clone blocked: Could not resolve host github.com. Local bridge transcribed native PureSudokuTRM methods (upstream blob bd77914c409e997bd343d47b1f6f0ba4d9915913) and FDN03 roster/roll/head (877ec48ae8cddce0251ac60e90a3b13c3382916f); full checkout parity not verified. Exact local lens Git blob c88e50bae0287eb95d67324b24a50c992bec39c2 matches remote; SHA256 in summary. Initial smoke passed with a tensor-scalar warning; final smoke after certificate instrumentation and detach fix passed; smoke excluded. Local unit tests 3/3 pass. Audit independently reconstructed finite labels, recomputed 368640 endpoint scores, checked every raw file digest and per-token L radius/chord max 2.3842e-6 <1e-4; H/head parity checked by runner and recorded, not reconstructed independently. Planner copied byte-for-byte with verified Git blob bc45006d675378ab963aae42dd3270939e25e150, exit 2. Hosted CI unverified. Summary and planner receipts are compact transcriptions of local output, with full NPZ/receipt available in transfer bundle, not committed binary data. See follow-up replay receipt for actual replay status.

## Replay from full BPD checkout
```sh
python -m unittest research.bpd_foundations.rlt01.test_lens -v
python -m research.bpd_foundations.rlt01.lens --smoke --out runs/rlt01-smoke
python -m research.bpd_foundations.rlt01.lens --out runs/rlt01
python -m research.bpd_foundations.rlt01.audit runs/rlt01
python -m research.bpd_foundations.rlt01.lens --out runs/rlt01-replay
python /path/to/EvalMath/skills/evalmath-mechinterp-power/scripts/preflight.py --pilot runs/rlt01/pilot.json --report --strict
```
Use pinned EvalMath 814bc8f4bdac895f13c2811a204ba711503b8516, retain strict exit. Compare raw/weight hashes and root scores excluding fit and run times; cross-host bitwise parity is not promised. Raw hashes in summary are a manifest, not a backup.
