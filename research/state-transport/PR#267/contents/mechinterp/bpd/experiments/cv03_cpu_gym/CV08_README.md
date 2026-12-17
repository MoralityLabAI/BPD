# CV-08: coupled-state factorial native development screen

CV-06 established exact cached/native parity but had a whole-board accuracy ceiling. CV-07 used harder puzzles and found no gain from a single-cell clean-minus-corrupted oracle pulse. CV-08 tests full recurrent-state sufficiency and ongoing input corruption before training another adapter.

## Frozen design

- Checkpoint: gaoxin492/step_21700, SHA-256 932b5e0df4e90021c21a064d4e716154086c46fda7afa676ea294484a30e38c3; CPU FP32, single thread.
- Seed 2026120708; 24 fresh diverse unique-solution Sudoku roots, 32 clues in original input and 29 after deleting three clues.
- Pinned CV-06 and CV-07 raw receipts are used only as exclusion rosters. The native generator checks exact, digit-relabel and full Sudoku-orbit overlap against these rosters and new roots. No filtering by model outcome; no all-history/training-corpus novelty claim.
- Cache both clean and corrupt prefix states at the first H-cycle commit. Choose the descriptive target cell from the minimum corrupted-prefix top-two gap among original blanks.
- Resume all eight arms from the same boundary. Bits H,L,X indicate clean rather than corrupted full z_H, z_L and encoded input tensors respectively. E.g., 110 restores both states but keeps corrupted input. 001 restores the clean input with both corrupted states. 111 is a constructed clean endpoint, not evidence of a learned repair.
- Check exact selected-tensor bytes against donor cache, unchanged prefix caches, and 000/111 logit parity against independent native act_step on every root. Store raw predictions and source hashes, transplant edit norms, and per-arm CPU time.
- Primary score is accuracy on the same 49 original blank cells in every arm. Report whole-board exactness, target correctness and target margin as secondary outcomes. Report all 192 arms without selection.
- Factorial contrast for subset S is (1/4) times the sum of the eight mean arm scores multiplied by the products of the signed factor levels in S. Also report H/L difference-in-differences at corrupted X, and the X effect conditional on restored H/L. Recovery fraction divides a state-only gain by the positive mean 111-minus-000 gap, when defined.
- Development opportunity rule: at least six 000 whole-board failures, at least three roots with 111 blank accuracy greater than 000, and at least one of 100, 010, 110 with mean gain of at least 0.02 over 000. Select the largest qualifying gain for a later development hypothesis. This is an engineering threshold, not a significance gate, confirmation authorization, or evidence of learning.
- Descriptive paired 10,000-draw root bootstrap, fixed seed 2026120709. Intervals are unadjusted; multiple contrasts and development selection preclude a confirmatory interpretation.

The full clean state transplants have privileged access to the uncorrupted puzzle and restore all tokens. Their edit norms differ; no equal-dose sham or matched-budget estimator comparison is claimed. A useful state-only result would justify testing compressed, label-free estimators on fresh development roots. If clean input dominates, study persistent drive and input compensation before trying more single-site repair. No learned fits are run in CV-08.

## Run and audit

Use the CPU PyTorch runtime from .github/workflows/bpd-cv08-factorial-cpu.yml and EvalMath pinned at f59c001152e37aad5e09095cc0a340b0089f53f1. The job checks prior receipt hashes, source hashes, checkpoint bytes and all four tests. Single-process 3 GiB RLIMIT_AS, one thread, inherited 25-second per-arm timeout and outer hosted timeout.

    export PYTHONPATH="$PWD:/path/to/EvalMath/src"
    GYM=mechinterp/bpd/experiments/cv03_cpu_gym
    python -m unittest discover -s "$GYM" -p test_cv08.py -v
    python "$GYM/cv08.py" --checkpoint /path/to/step_21700 --prior06 /path/to/native_receipt.json --prior07 /path/to/oracle_receipt.json --out runs/cv08/factorial_receipt.json

The independent standard-library audit validates prior receipt identity, Sudoku solution uniqueness by its own solver, clue counts and deletion, exact roster overlap, all predictions and integer scores, recorded tensor hashes/norms, both endpoint parities, exact rational factorial means and the development gate. It does not reconstruct activation tensors or independently run the model. Run:

    python "$GYM/audit_cv08.py" cv08-hosted-receipts.zip cv06-hosted-receipts.zip cv07-hosted-receipts.zip

Native hosted run: https://github.com/MoralityLabAI/BPD/actions/runs/47745696090. No confirmation partition is opened.
