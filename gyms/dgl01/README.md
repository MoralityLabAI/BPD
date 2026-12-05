# DGL-01 — Derived gluing and representation survival

Evidence class: exact finite-field synthetic benchmark, exposed-data replay. This gym is inspired by the derived gluing theme of [Exotic four-spheres detected by Khovanov homology](https://www.alphaxiv.org/pdf/2612.exotic-four-spheres-khovanov-homology). The companion mathematical proof note is in [MathCan PR #320](https://github.com/patrickdugan/MathCan/pull/320).

For R=F_7[t], two module actions A,B define D=A⊗I−I⊗B. For full-column-rank U, the number of surviving feature directions is rank([D U])−rank(D). A two-sided certificate verifies that number via surviving quotient witnesses and erased combinations. The exact local decoder P satisfies PU=I; its success is compatible with global loss of information in coker D.

## Replay (CPU; Python and NumPy)

Run from this directory using Python 3.10+ and NumPy (original replay environment: Python 3.13, NumPy 2.3.5).

    python dgl01.py --roots 256 --out receipts
    python export_eval.py
    python local_probe.py
    python -m unittest -v test_dgl01

Do not use python -O because the witness checker uses assertions. Generated cases, gold and model inputs are intentionally regenerated rather than committed. Compare receipts/cases.jsonl SHA-256 with receipts/original_summary.json. The original run produced 768 paired roots, 1536 verified witnesses, 763 discordant labels and 24576/24576 locally decoded samples. The independent checker shares the modular rank primitive with the generator; it certifies survival rank, not all other supplied metadata. Six local tests passed again during packaging.

## Families and partitions

- shift: change the right eigenvalue;
- same_spectrum: retain eigenvalues while changing Jordan type;
- same_rank: retain both module types, Jordan block profiles and D rank while changing relative alignment. One arm keeps every selected feature and the other loses every selected feature.

Within each pair A and U are identical. Train/dev/confirm have 384/192/192 distinct root IDs, with some overlap in matrix sizes. All splits are exposed synthetic data, including the split named confirm. They do not constitute a sealed scientific holdout. Only separately registered fresh seeds and families can support new held-out evaluation.

## BPD / LoopScope bridge

Start with a text-only pilot on the authorized Inkling-2-Mini endpoint. The seam-aware input is A,B,U over F_7 and the seam-blind input is A,U only. Request JSON containing survived and erased. Hide case IDs, family names and generator, receipts and gold from the model, reset contexts between arms, and avoid solver tools in unaided baselines. Report both per-arm exact accuracy and per-root both-correct accuracy, split by family and dimension. The seam-blind paired ceiling is 773/1536 on this replay, with no metadata leakage. Rank-only and Jordan-profile-only baselines cannot distinguish the same_rank pairs. Add a direct exact solver as the ceiling.

Neural activation analysis requires an authorized activation interface. Fit frozen local and seam-conditioned probe heads only on training data. Define downstream task outcomes, physically matched intervention doses, sham variation, full-head parity, state radius, actual displacement, correct-cell recovery/corruption, independent model roots, effect thresholds and multiplicity before native causal work. Read repository AGENTS.md and the EvalMath mechanistic-resolution skill and run its preflight on independent development-unit effects and matched shams before such work. This deterministic CPU algebra benchmark has no native interventions and no measured sham distribution, so the native preflight is not run or claimed. Do not disturb any protected cohorts.

The mathematical analogue for a recurrence is an observed product of Jacobians acting on selected feature tangents. Rank/singular-value analyses need a metric and registered threshold; finite interventions and task accuracy remain separate evidence. No neural model was trained or evaluated; no Lean run or topology proof verification was performed.
