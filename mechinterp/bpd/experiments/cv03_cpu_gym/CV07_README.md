# CV-07: hard native TRM opportunity gate

CV-06 hosted engineering passed on the pinned FP32 gaoxin492/step_21700 checkpoint. All 16 corrupted zero-edit inputs solved exactly; all 116 repair/sham rows also solved exactly. No accuracy headroom. The pilot mean paired blank-accuracy effect was zero and the mean row-level target-margin contrast was -0.044632 logits. Do not spend additional CV compute on this ceiling cohort.

## CV-06 receipt custody

- Run: https://github.com/MoralityLabAI/BPD/actions/runs/47743860623
- Raw artifact: https://github.com/MoralityLabAI/BPD/actions/runs/47743860623/artifacts/16026414398
- Artifact zip SHA-256: aa122fc6ac054b6a3798e7306dc58d727101ac737c94a50f1f4dbe390ac63875
- Native receipt SHA-256: 1fb6c504712b9b59f7ec4821fc909228450ed0fc660f5c54a5e38c201b5d6a96
- Compact durable summary: cv06_hosted_summary.json
- Independent replay: python audit_cv06_hosted.py /path/to/cv06-hosted-receipts.zip

Actual median CPU costs: root acquisition/cache/zero-score 0.43118s; paired fit 0.000936s; paired root scoring 0.42200s. The previous extensions were unequal-cost engineering probes. Independent receipt replay verifies 116 scores, 14 scored distinct roots (10 in pilot), 16 acquired roots, 19 paired fits, manifest custody, exact predictions, blank and target scores, recorded signed-vector and matched-dose gates. It does not independently rerun the checkpoint or establish scientific repair.

## Frozen CV-07 pilot

New seed namespace 2026120707, 16 diverse uniquely solvable Sudoku puzzles, 32 original clues and 29 after deletion of three clues while retaining unique solvability. Screen all new original and corrupted puzzles against the CV-06 roster and each other with repository Sudoku orbit checks. No filtering on model success. This screens prior CV-06 overlap, not all historical or training-corpus overlap.

Choose the original blank cell with smallest top-two corrupted-prefix logit gap, using only the corrupted H1 state and original blank mask. No gold answer selects the site. At the first H-cycle commit, compare clean-input continuation, corrupted zero edit, root-specific clean-minus-corrupt oracle pulse, seeded random matched-dose sham and reversed oracle. The oracle can see the paired clean state; it is diagnostic and not a deployable predictor. Physical dose is fixed at 0.5 times the original corrupted state norm. Exact cached/native zero-edit parity is checked on every root. Record raw per-root outcomes and signed delivery. Equal physical dose and zero off-site changes required.

Primary development opportunity gate, fixed before scoring:
1. At least six corrupted zero-edit boards fail whole-board exact match.
2. At least three roots lose blank accuracy on corruption.
3. Mean paired oracle-minus-random-sham blank accuracy at least 0.02.
4. Mean oracle-minus-zero-edit blank accuracy at least 0.02.

If any criterion fails, return REDESIGN_OR_PILOT_ONLY, report all roots and stop. If all pass, run CV-06's 40-row, ten-paired-fit grouped development pilot on the new roster, at the same site rule and dose, without extensions. A successful oracle is only a reason to try learning; it is not evidence that learned repair succeeds. The screen uses all 16 development roots, so any subsequent conditional fit results remain exploratory. Full EvalMath mechanistic preflight and independent confirmation remain required.

## CPU execution

Single thread, GPU disabled, inherited 3 GiB RLIMIT_AS before importing Torch, 25-second arm deadline and hosted hard outer timeout. Pinned CV-06 receipt is retrieved by the hosted workflow and verified before use. No confirmation files accessed.

    export PYTHONPATH="$PWD:/path/to/EvalMath/src"
    GYM=mechinterp/bpd/experiments/cv03_cpu_gym
    python -m unittest discover -s "$GYM" -p test_cv07.py -v
    python "$GYM/cv07.py" --checkpoint /path/to/step_21700 --prior /path/to/native_receipt.json --out runs/cv07/oracle_receipt.json

EvalMath dependency: f59c001152e37aad5e09095cc0a340b0089f53f1. Hosted execution: https://github.com/MoralityLabAI/BPD/actions/runs/47744589539. All next-step results conditional on actual receipt and gates. This is a development screen; no matched-budget allocation experiment yet.
