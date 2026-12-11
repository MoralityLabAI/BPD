# Executable gym v1

The core 12-arm injection-only tournament is now implemented in gym.py; verify.py audits receipts and produces a conservative EvalMath input for development. Start from the repository root. No downloads or pretrained weights are needed. Existing THETA-02 hardware lease helper is used for CUDA. Requires Python with PyTorch, NumPy, and psutil.

    python -m research.bpd_foundations.theta03_circuit_local.gym --smoke --out runs/theta03-smoke
    python -m research.bpd_foundations.theta03_circuit_local.verify runs/theta03-smoke

On Neon use the existing VRAMorama run command with 3072M exclusive lease and CUDA_VISIBLE_DEVICES mapped to the RTX 3050. Then execute:

    python -m research.bpd_foundations.theta03_circuit_local.gym --device cuda --workers 2 --out runs/theta03-dev
    python -m research.bpd_foundations.theta03_circuit_local.verify runs/theta03-dev --preflight LOCAL_PINNED_EVALMATH_PREFLIGHT.py

Use a new output directory each run. An external watchdog and existing host resource supervisor must enforce the hard wall clock/thermal/host RAM limits independently; the internal guard polls cooperatively, not asynchronously, and cannot interrupt a hung kernel. Never resume blindly after a hard stop. The runner uses a 5.5-hour compute cutoff, 6 GB incremental process-tree RSS ceiling, 2 GiB host headroom, spawn workers (two threads each), at most two outstanding jobs and a single GPU consumer. CPU model training and SVD overlap GPU adaptation. On GPU the runner refuses missing/incorrect lease or non-3050 device, compares CPU and GPU base logits and trajectories, and enforces dose and base immutability. CUDA path is untested here.

## Scope and limitations

This implementation uses an architecture-equivalent standalone FP32 recurrent d48 model, four loops and exact 4x4 Sudoku enumeration. The 288 solved boards are partitioned by solution within each model root. Different model roots share the finite solution universe, so cross-world independence is not claimed. Before the full run, audit new seed IDs against historic registries without opening any sealed dataset. The fit-only comparator is selected before dev; if median fit clean accuracy <50% or repair accuracy outside 5–80%, stop before dev. Development query is not used in decoder or latent fitting.

The implemented 12-arm step-matched tournament includes PCA, TinyLoRA, direct, sparse BPD, random, learned linear, nonlinear uniform/gradient/BPD/shuffled, wrong-label dictionary (a deliberately corrupted target surrogate, not a different task family), and dense local ceiling. Donor fitting uses four SGD steps, snapshots at steps 1 and 4, and sign-paired directions; 32 donor episodes. Donor scoring has its own solution partition separate from adaptation support. Decoder uses dimensionless radius-scaled coordinates, preserving the identical linear tangent. Donor basis storage is charged as materialized FP32 bytes. The implementation is a first executable slice of the protocol: localization across other tensors, native parent checkpoint parity, full finite-difference delivery audit, wall-clock matched arms, independent sham calibration, permutation transfer and depth/coordinate frontier remain outstanding. A root preparation failure stops and records the completed count rather than silently discarding the root. Partial arm receipts are preserved. Full development execution must resolve protocol amendments, parent architecture parity, resource admission and independent root audit prospectively; do not call a successful run confirmation.

## Verified CPU engineering replay

Local container Torch 2.10.0+cpu, NumPy 2.3.5: 1 fit and 1 engineering dev root, all 24 arm deliveries passed and receipt audit exited 0, max dose error 4.880130291193274e-9; peak sampled tree RSS 763367424 bytes, elapsed 4.35548 s. All exact-board accuracies zero because the engineering recipe intentionally trains only two epochs. No scientific evidence or statistical power estimate follows. See smoke_execution.json. No hosted CI or GPU run. Native CUDA path remains the next engineering gate.
