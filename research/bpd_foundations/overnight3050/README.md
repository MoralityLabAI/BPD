# BPD-ATLAS-3050 execution and evidence

The source registrations are `PROTOCOL.md`, `DORY_SMOKE_REGISTRATION.md`,
`DORY_PILOT_REGISTRATION.md`, and the prospective
`DORY_PREFIX_AMENDMENT.md`. The atlas is a source-linked, non-exhaustive
collation of the four specified PR snapshots and the later continuation checks. Each row gives the immutable
source commit, path and Git blob; null means not established from that
receipt. The summaries are not labels or independent observations.

The later fixed-rank CPU gradient baselines and random-architecture
CPU/CUDA Theta engineering smoke are documented in
`CONTINUATION_RESULTS.md`, with the prospective plans and raw numerical
witnesses alongside them. Those earlier results did not use pretrained Theta.

The subsequent provisioned-checkpoint work is recorded in
`QWEN_INDEX_RESULTS.md`, `QWEN_DIRECT_LAPE_PLAN.md`,
`THETA_REAL_SMOKE_RESULTS.md`, and `THETA_DIRECT_GEOMETRY_RESULTS.md`.
The real Qwen index and pretrained Theta diagnostic are distinct from the
earlier synthetic engineering tests. `LAPE_FAMILY_RESULTS.md` records the
subsequently passed family-heldout alignment criterion.
`THETA_TRANSLATED_RESULTS.md` records the numerical shortfall and the
incomplete cross-device control checks; no causal claim follows. The
post-result discrimination check is in `LAPE_EXPLORATORY_RESULTS.md`.
The post-result PCA sensitivity check and research priorities are in
`PCA_ROOT_STABILITY_RESULTS.md` and `RESEARCH_ROADMAP.md`.
`HANDOFF_20261209.md` records the final input, test and statistical checks.
`LAPE_ADDITIONAL_FAMILIES_RESULTS.md` records the subsequent two-family
development extension of the already frozen translator.
`ONE_BLOCK_FRESH_RESULTS.md` reports a later fresh-root observation; the
attempted deeper-TRM gradients remain unscored after failed numerical checks.
`LAPE_INDEX_INVARIANCE_RESULTS.md` records a post-result diagnostic of the
already exposed six-family metadata and its layer-number grouping.
`LAPE_PROMPT_PERTURBATION_RESULTS.md` reports fixed wrapper and numeric-name
perturbations against the original stored targets.
`THETA_SUBSPACE_OVERLAP_RESULTS.md` reports a fixed-base comparison of the
previously sampled conditioning subspaces.
`LENS_BLOCK_ALLOCATION_RESULTS.md` reports a descriptive comparison between
their parameter-block energy and the two one-block gradient cohorts.
`FIT_BLOCK_SCALING_RESULTS.md` records the subsequent fit-only engineered
subspace diagnostic and matched random controls.
`LENS_BLOCK_ONLY_BASELINES_RESULTS.md` reports restricted rank-16 baselines,
including the strong low-dimensional random R-block control.
`R_BLOCK_RANK_SPECTRUM_RESULTS.md` gives the fixed nested-rank diagnostic.
`R_INPUT_COLUMN_RESULTS.md` identifies a simple coordinate control for the
observed rank-4 R-block concentration.
`LENS_INPUT_SCALE_RESULTS.md` reports the pre-intervention latent-input
scales that motivated a fixed computational counterfactual.
`TARGET_COLUMN_SUBSPACE_RESULTS.md` compares the target-coordinate control
with the fixed PCA, Theta and random subspaces.
`LENS_Z_SCALE_COUNTERFACTUAL_RESULTS.md` records a fixed forward/gradient
sensitivity check and the failed original-cohort derivative audit.
`Z_SCALE_MECHANISM_RESULTS.md` gives a post-result decomposition of the
audited fresh cohort's local gradient norms and tanh inputs.
`Z_GRADIENT_DECOMPOSITION_RESULTS.md` compares actual scaled gradients with
a fixed frozen-upstream algebraic reference.
`R_UPSTREAM_GRADIENT_RESULTS.md` directly audits the corresponding
per-example preactivation gradients on the fresh one-block roots.
`CONTINUATION_20261209_RESULTS.md` summarizes the later independent lanes,
including retained failures and their limits.

`ENGINEERING_PATH_RESULTS.md` records synthetic tests of the new LAPE cache,
architecture-provenance checks and source-linked retrieval-index path. Their
operating instructions are in `LAPE_CACHE.md`, `ARCHITECTURE_PROVENANCE.md`
and `SEMANTIC_INDEX.md`. No real Qwen index or native conditioning cache was
created in these tests.

The stopped Dory fit-root capture also has a fixed-plan descriptive feature
audit in `DORY_PARTIAL_GEOMETRY_RESULTS.md`. It adds no behavioral result or
independent root.

`LOCAL_RUNTIME_AUDIT.md` records the offline Qwen class import and the
incompatible Theta dependency combination found in an existing environment.

`FDN07_NATIVE_AUDIT_RESULTS.md` records a same-host reconstruction of the
historical Mean6 and Maximin6 native states and physical constraints.
`FDN07_SHAM_AUDIT_RESULTS.md` separately records the corresponding clean and
matched-sham reconstruction.
`FDN07_PREFLIGHT_REPLAY_RESULTS.md` binds those reconstructed root effects
and controls to a strict replay of the historical pinned EvalMath preflight.

`PROVISION_RESTART_RESULTS.md` records the earlier provisioning attempt and
82 C stop. `THERMAL_87_AMENDMENT.md` records the subsequent user-authorized
87 C limit, subject to any lower hardware threshold.

The 24-root CPU export and the independent first-chunk directional checks
are in `receipts/cpu_export/`. These are native lens gradients prepared
for observational geometry; no Theta model was loaded and the gradient
export is not evidence of behavioral improvement. The audit verifies one
fixed direction for the first chunk per root, not every direction or chunk.
The smoke roots and their independent audits are recorded separately.

Replay using a compatible local Python environment with NumPy, PyTorch and
psutil; do not download a model. Use fresh output directories, the registered
external watchdog and the same limits:

```text
python -m research.bpd_foundations.overnight3050.collect_pairs --selftest
python -m research.bpd_foundations.overnight3050.lape_bridge --selftest
python research/bpd_foundations/theta01/geometry.py --selftest
python -m unittest research.bpd_foundations.overnight3050.test_dory_design -v
python -m research.bpd_foundations.theta01.probe export --smoke --out OUT_SMOKE
python -m research.bpd_foundations.overnight3050.audit_export OUT_SMOKE 8
python -m research.bpd_foundations.theta01.probe export --out OUT_DEV
python -m research.bpd_foundations.overnight3050.audit_export OUT_DEV 128
```

Byte-for-byte hashes can depend on platform, serialization and library
versions. Compare root identities, numerical audit results and source hashes,
and record differences. The Dory smoke needs the exact local Q4 file and
native reader named in the registration and an externally admitted lease;
its machine-specific invocation is in the run receipt, not a portable model
download. Never reuse cached Dory features after the state from which they
were captured has changed.

The amended Theta `probe` command additionally requires
`--checkpoint-manifest`; CUDA also needs `--device cuda --lease-id` and
`--vramorama`, an admitted lease and an external watchdog. See
`THETA_CUDA_AMENDMENT.md` and `QWEN_GUARDS.md` for the new prerequisites;
the older command examples in the inherited protocols predate these guards.
