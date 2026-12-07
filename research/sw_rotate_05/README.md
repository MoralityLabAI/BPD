# SW-ROTATE-05 | adaptive queries and deadline recoverability

**REDESIGN_OR_PILOT_ONLY.** Parent [SW-ROTATE-04](https://github.com/MoralityLabAI/BPD/tree/f42713fec45c29b30ee9442a156ddd4e69828036/research/sw_rotate_04). Registration 9dca66a0b98200a0b88beac3a0879036da1792cb; runner 340870505325f51608af56b3c988886de088ddb8. Development-only exact finite Bayesian decision task, not a reproduction of ROTATE, native model result or external family transfer.

## Structural result: adaptivity has a real value in this task

Four hidden contexts c and four latent independent bits, 64 equiprobable world hypotheses. Test discloses c and asks for bit b[c]. Context is hidden at training time; the ego chooses context or bit query, then obtains one noisy report if it can complete a request before the two-slot episode deadline. Direct partners deliver immediately; repairable partners need one repair before requesting, and have a more reliable report channel. Partners starting with debt 2 cannot deliver within two slots. Each arm gets two episodes/four physical slots, including padding after successful early requests. Reward for query guessing is private; inference receives only report. No sampled rule or actual test context is disclosed to the selector.

960 channel normalization checks; 64 distinct full eligible-roster observation-law signatures. Dynamic feasibility D(t,d) checked against independent exhaustive action recursion on all eight reachable not-yet-delivered states, counted separately by starting style. Direct and repairable pass deadline gate, irrecoverable fails. For debt1 at t=2, repair yields debt0 at t=1 and D=1; wasting a slot yields debt1 at t=1 and D=0. Thus this is a policy-reachable viability guarantee, not an arbitrary-state competence certificate. Direct-only adaptive comparison changes both eligible partner styles and noise reliability; it does not isolate a causal effect of repair by itself. XP and SP occupancies coincide before delivery; C/E/F share rankings over viable partners, so this ROTATE-inspired objective is a deliberately degenerate analogue.

All 225 ordered fixed schedules evaluated by exact integer probability mass recursion; best fixed sequence [4,7] queries bits 0 and 1 through repairable partners. Gated optimal two-step adaptive value is 14016/16384 = 85.546875%; best fixed 11776/16384 = 71.875%; exact gap 13.671875 pp. Independent enumeration of all 10,000 gated second-query assignments for the unique optimal first action agrees with Bellman DP. First query is repairable context (candidate 1); second choice after context report o is candidate 3*(o+1)+1, unique for each of four possible reports. This is a deliberately designed, fully specified finite family. Exact expectations exploit known model structure and test task distribution; no learner trained.

| Method | Uniform-prior expected reward |
|---|---:|
| No observations | 50% |
| Random all | 60.1389% |
| Entropy greedy | 60.9375% |
| Random eligible | 64.6875% |
| Best fixed direct | 68.75% |
| Best fixed all | 71.875% |
| One-step task greedy | 71.875% |
| Direct-only adaptive | 73.4375% |
| Repair-aware adaptive | 85.546875% |

## Registered sampled development readout

64 procedural seeds 57001..57064, 41 distinct finite h values. For each sampled h exact expectation over every two-episode report path, including analytic averaging of fixed schedules for A/R/B; deterministic arms use denominator 256. No Monte Carlo noise in the terminal conditional reward. Context and label sampling is unbalanced. Unit is seed, not report path; repeated finite rules and one generator family limit generalization. Same two-episode/four-slot physical budget, 15-candidate roster, shared posterior/metric computation and seeded tie orders. Recovery and fixed controls differ in repair/pad counts. Additional planning computation means no matched runtime claim.

| Arm | Conditional heldout reward | Mean deliveries | Mean repairs | Mean failed episodes |
|---|---:|---:|---:|---:|
| A random all | 64.8427% | 1.3333 | 2 | .6667 |
| R random eligible | 68.7085% | 2 | 1 | 0 |
| B fixed random direct distinct bits | 71.875% | 2 | 0 | 0 |
| C initial regret | 67.1875% | 2 | 1.03125 | 0 |
| E soft statewise | 67.1875% | 2 | 1.03125 | 0 |
| F recovery-gated soft | 67.1875% | 2 | 1.03125 | 0 |
| I entropy | 64.0625% | 2 | 2 | 0 |
| T one-step task greedy | 72.9492% | 2 | 2 | 0 |
| O optimal adaptive | 86.71875% | 2 | 2 | 0 |
| X strongest fixed | 83.3984% | 2 | 2 | 0 |
| N direct-only adaptive | 75.78125% | 2 | 0 | 0 |
| S scrambled routing | 63.3545% | 2 | 2 | 0 |
| X1 fixed-assignment sham | 69.6289% | 2 | 2 | 0 |
| X2 fixed-assignment sham | 69.6289% | 2 | 2 | 0 |

Nine declared contrasts in pp (win/tie/loss): O-X primary +3.3203 (30/0/34); O-S +23.3643 (23/15/26); O-N +10.9375 (64/0/0); O-T +13.7695 (39/0/25); O-I +22.65625 (32/0/32); F-E 0 (0/64/0); O-R +18.0103 (28/0/36); O-C +19.53125 (32/0/32); O-B +14.84375 (64/0/0). No equivalence or confirmatory inference. S keeps actual observations for inference and permutes only the selector routing; same report count and style. S is a directed ablation, not a random null. Fixed-assignment shams estimate context/label-sensitive comparator variation; they are not general mechanistic shams.

## Post-hoc balance audit (separate from registered outcomes)

42 of 64 sampled worlds have contexts 0 or 1, exactly the contexts covered by X. The original tie-to-zero readout makes unobserved-bit success 1 for bit0 and 0 for bit1; sampled truth is 0 in 36/64 worlds. Among the 22 uncovered contexts, 14 have true target 0. Thus fixed comparator is advantaged by the sample. POSTHOC_BALANCE.json verifies every sampled group against analytic conditional formulas. O(h)=(195+48*(1-b[c]))/256. X(h)=240/256 for c in {0,1}, otherwise 1-b[c]. Uniform prior averaging recovers exact 13.671875 pp; fair randomized terminal ties would leave sampled O=85.546875%, X=78.7109375%, gap 6.8359375 pp. This counterfactual is exposed-data diagnosis only; do not replace registered results. A balanced context/label readout across full rule families should be frozen prospectively.

## EvalMath and reproducibility

Exact upstream EvalMath preflight blob 0ff062f76f5534d9f18425f986ae3e750397f50c, SHA-256 c2621a7900930f81ed53799ce439ee1c8f2d7006918a04ef57b5381630d15494. Python 3.13.5 executed the locally reconstructed exact source after checking git blob identity; local pilot blob ac00a69b95187d3a29c29d772aaaf78e0294aa23 matches connector, SHA-256 7a158ce41abbf3d2717352c91fbadfff27e0bdadaaf8df6492bf87e14d8fa020. Strict exit 2, PREFLIGHT.json SHA-256 5b0402d800d7e52a2a1d61d04fd5ad272912a085a0c3a281dc9426654ecba9b4. Pilot primary +3.3203 pp, root sigma 28.8077 pp, matched sham max 93.75 pp; separate calibration seeds 58001..58064 (44 distinct h) reproduce the same maximum. Nominal 95/95 rank64 under independence, which is unaudited. Scientific floor 8 pp; actual variation floor 93.75 pp; 15 pp target below floor; no defined 80% sample size; approximate MDE 106.7658 pp at hypothetical 64 roots is outside possible positive reward difference. Unsealed development readout, no confirmation generated. Keep structural exact proof separate from sampled empirical result.

CPU JS isolate ran the full registered runner twice, byte-identical serialized outputs. Path receipts for deterministic arms contain all positive-probability report pairs, weights, predictions, outcomes and pre-request guesses; posterior reconstructible from candidate IDs and reports using source. Random A/R/B mixes compressed into shared fixed-schedule aggregate tables (all 225 schedules for each of 56 rules encountered across pilot and calibration); individual random-mix paths reconstructible from deterministic enumeration rather than duplicated in archive. This is a receipt storage choice. Calibration rows, all arms, exact diagnostics and post-hoc balance receipt included. No GPU, QPU, external model, protected cohort, standalone Node replay or hosted CI verified.

```sh
sha256sum -c SHA256SUMS
node run.cjs > replay.json
node verify_replay.cjs replay.json
python preflight.py --pilot pilot.json --strict --out replay-preflight.json
# Expected exit 2. Then:
cmp PREFLIGHT.json replay-preflight.json
```

## Next unresolved decision: SW-ROTATE-06

Use the constructive exact teacher without treating the pilot as confirmation. Design independent randomized rule-family roots, each with full context coverage and antithetic target labels within root; use fair ties or exact expected label accuracy prospectively. Vary public query naming, report noise and repair deadline so a recurrent student cannot memorize the four-way mapping. Freeze a family-level heldout law, compare matched fixed, shuffled routing, information gain and feedforward student, and export only public histories plus optimal action/value labels. Assess sample-matched and compute-matched recurrent student separately, preserve the exact oracle ceiling and independently calibrate non-inert matched nulls. No native transformer training authorized by this result alone.
