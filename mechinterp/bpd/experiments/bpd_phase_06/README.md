# BPD-PHASE-06: analytical routing challenge

Verdict: `REDESIGN_OR_PILOT_ONLY`. Development only, no confirmation release. Parent `652ac9ba287b8d6ca0d665580c35893c1836c757`.

## Experiment
Eight fresh shared-attention checkpoints (seeds 1009,1123,1249,1361,1481,1601,1723,1847), trained 500 steps each on the original 16-node pointer family, supervised at depths 1-4. Each checkpoint has a six-action bank built from three leading clean h4 PCA axes on 192 separate bank roots. All forced edits have L2 dose 0.15 times the median centered h4 radius; the zero action is available for abstention. Calibration uses 768 original-family graphs per checkpoint, and both 256-root readouts are frozen before fitting. Two noise magnitudes reuse roots and directions. There are 4096 distinct readout roots and 8192 root-dose cases, with eight training seeds as model-level units. Off-path distractor nodes in the shifted generator have random non-self edges; the correct path is unchanged. No shifted-family calibration, production BPD/Inkling checkpoints, GPU or sealed data.

The PHASE-05 context and blind features and ridge penalty are retained. Graph-only ridge sees one-hot adjacency, start and shallow node. Three analytical baselines use the correct shallow node computed from the task input by four graph lookups: maximize attention mass on that node, maximize one-hop mass on its successor, or maximize the shallow output margin on the node. These have extra explicit task-structure information but no terminal labels or deep rollout. Eight independent context permutations per seed use the same candidate heads, dimensions and doses, fitting and reading shuffled graph context. The gated arm uses predicted improvement >=0.05. The oracle uses readout labels and is a privileged ceiling; exact undo is a privileged unequal-dose control.

## ITT results (all 16 conditions per family, 4096 cases each)
| Policy | IID repair/harm/net | Shift repair/harm/net |
| --- | --- | --- |
| Context | 131/22/+109 | 24/32/-8 |
| Gated context | 128/14/+114 | 12/21/-9 |
| Route mass | 125/30/+95 | 49/19/+30 |
| Successor mass | 125/30/+95 | 51/19/+32 |
| Shallow head | 89/44/+45 | 34/25/+9 |
| Blind | 64/72/-8 | 33/21/+12 |
| Graph only | 55/76/-21 | 25/27/-2 |
| Fixed | 54/81/-27 | 21/35/-14 |
| Random | 55/70/-15 | 26/40/-14 |
| Bank oracle | 163/0/+163 | 70/0/+70 |
| Undo | 592/0/+592 | 221/0/+221 |

Original baseline 3504/4096; shifted baseline 3875/4096. All clean predictions correct and all forced and gated policies preserve them. Context versus blind +2.856 pp on iid, -0.488 pp shifted; versus route mass +0.342 pp (descriptive model bootstrap 95% [-0.244,+1.025]) on iid and -0.928 pp [-1.367,-0.439] shifted. Gated coverage 55.05% iid, 46.70% shifted. All 16 iid conditions eligible; only eight shifted conditions eligible because the other eight exceed the 95% baseline ceiling. On eligible shifted cases context net -7, route +15, successor +17, oracle +41 (2048 cases). Neither family clears the 2 pp minimum versus all eight registered primary comparators. The intervals are unadjusted descriptive model-level bootstraps; no equivalence or population significance claim.

## Split failure and sensitivity
The first aggregation stopped at the global split assertion. Three bank/fit roots overlapped *another* checkpoint's training set: seed 1009 fit, seed 1601 bank, seed 1847 fit. No readout root overlapped any new training, bank, fit or other readout root, and no bank/fit root overlapped its own training. Checked 18,240 prior public archived evaluation IDs; no matches. Old training IDs were not exhaustively reconstructed. Across new models 255,995 unique training roots (256,000 draws) and 11,776 distinct bank/fit/readout roots. The full registered cross-model split gate fails; all original results retained. The post-exposure sensitivity drops the three bank/fit owners, leaving five fits: iid context minus route +0.117 pp, shifted -0.859 pp. This does not rescue the mechanism gate. Initial summarizer is retained, with corrected analysis and overlap IDs in receipts. The initial protocol also had a duplicate `shams` key; the runner stopped before training, then the description key was renamed without changing design. `protocol_initial.json` preserves the original.

## EvalMath and replay
Read BPD AGENTS.md blob `5ac0ac8e066ed949485a7b14d287229eacc51236`, EvalMath skill blob `c1c60a502e0e512b77387056da4e1036c68b09dc`, preflight blob `0ff062f76f5534d9f18425f986ae3e750397f50c`. Preflight before generation used PHASE-05 paired checkpoint effects with proxy shams and returned strict exit 2. Post-pilot preflight compares context minus route across all conditions (mean -0.293 pp), using four paired shuffle-policy differences per model. Observed worst matched-sham difference 0.879 pp, 95/95 sham tail uncalibrated (8 models, need at least 59); mechanistic minimum 2 pp, family 16 primary comparisons, hypothetical 64 confirmation units, exact sign minimum 9. Post-pilot strict exit 2. No independent audit of model independence or sealed readout, no confirmation authorized.

CPU training plus scoring: 24.67 seconds across three sequential batches, max peak RSS 513732 KiB. Independent augmented least squares refit and frozen predictions passed all 32 conditions; every chosen action, packed outcome and graph path replayed. Full output-logit parity at all 12 depths: 147456 direct selected-action cases, max error 0.0. Max actual L2 dose error 6.13e-7. Undo replay passed. Audit shares feature/model code and does not retrain; no hosted CI or Lean run.

Replay from adjacent phase directories: `python run.py` trains all new models, `python summarize.py` aggregates (historical archive IDs are checked where available), `python audit.py` refits and replays the stored weights and arrays. `python preflight.py --pilot pilot.json --strict` and `python preflight.py --pilot pilot_post.json --strict` both intentionally exit 2. Use PHASE-02 requirements and CPU torch version. Restore archived artifacts before replay; regeneration may change checkpoint byte serialization or floating outputs across hosts. Full local archive includes training ID arrays, checkpoints, traces and per-seed receipts. The repository text/results archive contains the code, logs, protocols and paired readouts, with hashes for the local binaries. Native binary checkpoint replay requires local archive or regeneration.

Next: test a context-invariant selector using normalized local routing consistency and an explicit graph-shift/abstention gate, with information-budget-matched analytical baselines. On this synthetic task a symbolic shallow solve is cheap; require a domain where the local state cannot be recovered cheaply from input before drawing a neural intervention conclusion. No claim of equivalence or generalized phase law.
