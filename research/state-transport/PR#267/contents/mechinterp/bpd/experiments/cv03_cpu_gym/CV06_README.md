# CV-06: native TRM CPU engineering pilot

Scope: engineering only. Frozen pretrained checkpoint gaoxin492/TinyRecursiveModels-Sudoku-Extreme-att, step_21700, SHA-256 932b5e0df4e90021c21a064d4e716154086c46fda7afa676ea294484a30e38c3. Uses the repository's PureSudokuTRM in FP32. No pretrained weights were available to the offline local runtime. Hosted workflow downloads the checkpoint and verifies SHA before safe weights-only loading.

Generate 12 development puzzles and 4 additional development puzzles using the existing diverse Sudoku generator, with 46 clues, unique solutions and within-roster Sudoku orbit checks for both clean and corrupted views. Corruption removes one additional clue while preserving unique solvability. No historical dataset or confirmation file is opened. Within-roster diversity is not an audit against training data or all historical experiments. No scientific independence claim.

Cache the first H-cycle commit for clean and corrupted input. Verify exact zero-edit cached continuation against native act_step. Fit a stochastic rank-one map from corrupted target-cell state to the normalized clean-minus-corrupted residual on training roots only. Sham uses a derangement of residual targets and identical initialization, minibatch sequence, rank and dose. Apply signed unit direction using observable corrupted state only; physical dose 0.1 times pre-state norm, patch at first original blank. FP32 delivered vector relative error <=1e-5, zero off-site change, pair actual-norm match <=1e-5. Evaluate blank accuracy, whole-board exact match, target-cell correctness and margin after remaining H cycles. Root-level paired blank-accuracy effect is primary diagnostic.

Five development splits, 2 seeds, 4 validation roots each: 40 paired score rows and 10 paired fits. Offline extensions add 4 roots across existing fits (40 rows), one extra seed per split (20 rows, 5 fits), or two more splits (16 rows, 4 fits). These are **unequal cost engineering probes**, not a matched-budget tournament. Pilot-measured median acquisition (including generation, prefix capture and zero baseline), fit and score CPU costs project each candidate's budget. Freeze advice before extension scoring. All extension data remain development-only; no reference-population MSE or confirmation decision. The zero signal floor is illustrative, not full EvalMath preflight. Default root acquisition remains conditional on passing the original planner's toy gate. Store raw fit factors, training manifests, pulse vector hashes, per-root score receipts and source hashes. Fresh-root rows are never inserted into existing training fits.

## Run (Linux/WSL)
Install CPU PyTorch, NumPy, and the pinned EvalMath sources at f59c001152e37aad5e09095cc0a340b0089f53f1. From repo root:

    export PYTHONPATH="$PWD:/path/to/EvalMath/src"
    GYM=mechinterp/bpd/experiments/cv03_cpu_gym
    python -m unittest discover -s "$GYM" -p test_cv06.py -v
    python "$GYM/cv06.py" --checkpoint /path/to/step_21700 --extensions --out runs/cv06/native_receipt.json

The runner sets 3 GiB RLIMIT_AS before importing PyTorch, one BLAS/PyTorch thread, disables GPU, and uses a 25-second SIGALRM with post-arm elapsed check. Single process, no workers. Signal may be delayed inside native library operations; hosted job adds a hard outer timeout. Local fixture is a separate randomly initialized attention model with repeated H/L cycles and correlated example boards. Its full engineering replay passed 4 tests; upstream-mini test was skipped because repo imports were unavailable offline. The run tested 19 paired fits and 116 paired score rows, exact cache parity and signed-vector delivery error at most 3.675e-7. Native execution and native scientific performance are unverified. The fixture's zero-effect outcome is uninformative for pretrained TRM. Full fixture receipt is in the standalone archive.

Hosted job .github/workflows/bpd-cv06-native-cpu.yml runs the exact-source mini test, checks allocator hashes and attempts the pinned checkpoint pilot. A failed download, hash, parity, dose, or resource gate must block native conclusions. Do not substitute the fixture as native evidence.
