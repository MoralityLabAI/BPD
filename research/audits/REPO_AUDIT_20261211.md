# BPD repository audit, 11 December 2026

**Commit audited:** `85010e6fa516d3313508ce380a2ffe994c8a75f2` (`main`, PR #249, 2026-12-09)
**Scope:** read-only review covering engineering, CI and packaging, the core BPD engine, experiment-tree structure, scientific claims, and seal hygiene.
**Execution:** CPU only, with `CUDA_VISIBLE_DEVICES=""`. No sealed data was opened, no confirmation phase was invoked, and no one outside the project was contacted.

## Verdict

**The science process is strong. The engineering platform is weak.**

The repo reports negative results unusually honestly:
- every failed gate is kept;
- failed-fit roots stay in the ITT analysis;
- analysis bugs are disclosed (AMM-09 numerator, AMM-03 zero-variance READY).

Numbers agree across AGENTS.md, RESULTS files and receipts, and all README links resolve.

Around that discipline, the repo has grown into a sprawl. About 1,100 commits in 25 days produced:
- 162 copy-pasted workflows;
- about 160 independent dependency specifications;
- a root package that cannot be installed;
- a default test suite that is red on a clean clone;
- 276 unmerged remote branches;
- a 1.05 GiB pack.

Two problems also need prompt action:
- **Seal enforcement exists only in prose, not in code.**
- **Raw receipts held only as Actions artifacts are near expiry.**

| Area | Grade | One-line reason |
|---|---|---|
| Scientific integrity / negative reporting | **A-** | Honest ITT accounting with disclosed bugs; some stale positive framing remains |
| Statistical primitives | **A-** | MC p (+1, ties against the candidate) and Holm step-down are correct |
| Core engine semantics | **B-** | Readable and defensive, but raw, null, path and training interventions use inconsistent ablation rules |
| Reproducibility / provenance | **C+** | SHA locks are everywhere, but hashes depend on CRLF line endings, provenance uses short SHAs into a private repo, and raw receipts expire |
| Seal enforcement | **C** | Several confirmation and test paths are gated by filename or by a committed READY file |
| Engineering / CI / packaging | **D+** | Not installable, 8% of tests in default discovery, 162 bespoke workflows |
| Repo hygiene | **D** | Weights, zips and base64 blobs committed past .gitignore; 1.05 GiB pack; third-party PDFs committed |

## Verified by execution

| Check | Result |
|---|---|
| `pytest` (default `testpaths`) | **117 passed, 5 errors** in 303 s. All errors come from `arg03_preunseal/data/dev96_compact.json` being missing: it is masked by `mechinterp/dark_fiber_gyms/.gitignore: data/`. The fix commit `eed00a61` (branch `fix/arg03-preunseal-fixtures-20261116`) has been **unmerged for 25 days**. |
| `tools/check_version_layout.py --test` | **FAILS on Windows.** All 23/23 v1 engine files mismatch in the working tree (CRLF via `core.autocrlf=true`) and 0/23 mismatch as LF blobs. The checker hashes working-tree bytes, and `.gitattributes` pins `eol=lf` only for the `collatz_*` directories. |
| `python -m tournament self-test` | PASS (32 tests). However, the receipt `source_hashes` are keyed by OS-native `\` paths over CRLF bytes, so the receipt differs by host. |
| Syntax compile of all 811 tracked `.py` | 0 errors |
| Secrets scan (hf_/ghp_/sk-/AKIA/api_key/token) | None found. Workflows use only `GITHUB_TOKEN`. |
| GitHub Dependabot (reported on push) | **42 alerts on the default branch: 2 critical, 11 high, 18 moderate, 11 low.** These were not triaged in this audit. They most likely come from the per-experiment `requirements*.txt` pins. |

## Priority findings

### P0: act this week

1. **Actions-only raw receipts are expiring.** Eighteen workflows set `retention-days: 30`:
   - `arg03-preunseal`, `bpd-amm05` through `bpd-amm11` and their audits;
   - `cq02`, `cq06`, `fable-preflight`, `lg02`, `optimal-basis-lean`, `rlt-exit-audit-export`.

   For mid-November runs that means roughly December 18. The FC05 raw bundle (89.9 MB) is Actions-only at 90 days. Committed `results/` folders often hold only digests. Cross-host replay is documented as non-bit-exact (AMM-09: 27/49,152 bits changed), so re-running will not recover these receipts. Mirror them to the repo (≤100 MB) or to Hugging Face with a committed SHA/URI manifest. The exact expiry dates still need confirming via the Actions API.

2. **The seals are code-bypassable.**
   - `mechinterp/dark_fiber_gyms/arg03_roster.py` (`prepare`, about L103-111) writes `test.jsonl` from a hardcoded `TEST_SEED`. That is a regeneration of the sealed ARG-03-N role, which AGENTS.md forbids, and the only obstacle is having the external EvalMath and compactification roots. `grade --split test` has no release-manifest gate.
   - `mechinterp/dark_fiber_gyms/arg03_nanbeige.py` L553-561 checks `args.public_jsonl.name == "test.jsonl"` *after* `public_rows()` has already read the file. Renaming the file bypasses the gate, and the check never compares against the sealed SHA `ddd58021…`.
   - `amm03_geometry_memory/experiment.py admission()` (L134-150) accepts any preflight with `decision == READY_FOR_CONFIRMATION`. The committed `results/PREFLIGHT.json` is exactly that: the zero-variance pathology with `reasons: []`. So `--phase confirmation --preflight results/PREFLIGHT.json` passes admission. AMM-04 also lacks the release-manifest gate that AMM-05 through AMM-08 have.

   **Fix:** bind every confirmation or test path to a committed, human-approved release manifest that pins the expected SHA, and run the hash check *before* reading the file. Remove test emission from `arg03_roster.py prepare`.

3. **Merge the fixture fix** (`eed00a61`) and **normalize line endings**: add `* text=auto eol=lf` with binary overrides, or hash git blobs instead of working-tree bytes. Until then the advertised README commands fail on the maintainer's own platform.

### P1: core engine correctness (mechinterp/bpd)

4. **Raw and null interventions use different semantics** in `classify_transient_sustaining` (`analysis.py` L218-258, spot-checked).
   - **Raw:** uses `mode=ablation_mode`. With the default this means pass-mean replacement plus per-token sphere rescale.
   - **Null:** uses `override_read, scale=1.0`. This is a rotated-write subtraction with no sphere.

   `net_all_final = raw - null` drives the "sustaining" label and B4 edit ranking. The tests exercise only zero ablation without the sphere, so they do not catch this.
5. **The T=1 VPD parity claim is broader than the test.**
   - `vpd_single_pass_equivalent` uses `scope="per_pass"` (sources shaped `[B,1,P,C+1]`). The adversary's own header says VPD shares `[1,1,C+1]`.
   - `test_single_pass_reduces_identically_to_vpd` checks faithfulness, minimality, the masked forward and KL. It does not check the PGD scope or the sampler.
   - Either narrow the claim in `design_and_positioning.md` §1 or extend the test.
6. **Two different sphere-rescale rules** coexist:
   - training uses partial interpolation toward a batch-mean RMS;
   - interventions snap to the exact per-token RMS.

   `scale=2` amplification is renormalized away as a result. Separately, `compose_interventional_path` ignores `ablation_mode` (`scale_arg` is unused), so `transport_discrepancy` compares mismatched interventions.
7. **Silent adversary substitution.**
   - On clean-window steps, `adv_loss` is actually a stochastic sample.
   - Under the `per_pass` and `shared_pass_per_batch` scopes, any change in batch or window shape re-draws the sources and resets Adam, so the adversary is not persistent.
8. **The B1 unrolled baseline is handicapped** relative to tied BPD:
   - it has no warmup, LR decay, clipping or tolerances;
   - it supports zero ablation only;
   - only the tied model is warmed up in `bench_unrolled_vs_tied.py`.

   Comparisons against B1 therefore favour tied BPD. In addition, `calibrate_pass_tolerances` uses component 0 as the reference direction, but after training, component order is arbitrary.

Verified correct: MC p-value with +1 and ties counted against the candidate, Holm monotone step-down, PGD ascent signs, SVD init, the rank-1 coefficient, Frobenius-matched shams, and consistent pass indexing. The core contains no hardcoded paths or devices.

### P1: claims and documentation

9. **`DARK_FIBERS_CAMPAIGN_ADDENDUM.md` still "establishes five principal findings" and "empirically certif[ies] q∘F≈T∘q".** Later work undercuts this:
   - FSI-03: 0/16 task-level tests significant;
   - FSI-04: the random control is dose-confounded and donors *harmed* correct cells by −2.28pp;
   - the pre-unseal amendment: H2a causal specificity is unsupported.

   The addendum carries no superseded or qualified pointer, and README §3 links it without caveat.
10. **AMM-09 and AMM-09R1 positives carry no cross-reference** to AMM-10 and AMM-11, which show the learned policy is mostly cosine alignment (+1.9pp over cosine, below the +8pp floor).
11. **The README says DT01 is "native model results pending"**, but `depth_steering_gym/RESULTS_CI.md` reports native tiny-TRM results: 0/64 at held-out depths 8 and 12.
12. **`PAPER.md` abstract:** "9× (N=100→8,100)… R² 0.844→0.915". 100→8,100 is 81×, and 0.844 is the N=900 value. This needs an erratum; v014 should not be edited in place.
13. **`PROVENANCE.json`** uses 7-character SHAs into `LoopedTransformers`, which is private, so outsiders cannot verify them. Native manifests do not record command lines or library versions.

**What is actually established.**
- Exact finite-system and Lean results: COL-01, BPD-LG-02, v2 quotients.
- T=1 VPD parity on the tested terms.
- Older pretrained observations in PAPER v014 (receipts mirrored in VPD).

**AMM series tally.**
- 1 confirmed result, a *constructed* positive control (AMM-01R).
- 2 unconfirmed development positives, largely explained by cosine alignment.
- 1 exploratory result.
- 8 null or REDESIGN results.

**Not established:**
- any native or pretrained BPD mechanism;
- cross-model transfer;
- dark-fiber causal specificity (H2a);
- any confirmation-tier result beyond the synthetic control.

### P2: engineering platform

14. **The root package cannot be installed.** There is no `[build-system]`, and setuptools flat-layout discovery finds 17 top-level packages, so `pip install .` aborts. Dependencies:
   - root `pyproject` declares only `numpy>=1.26`, unpinned;
   - workflows install torch 2.5.1, 2.7.1 and 2.10.0, numpy 1.26 through 2.5, and Python 3.10 through 3.13;
   - 43 workflows have unpinned installs.
15. **Test discovery covers about 8%.** `testpaths` includes 19 of 226 test files. The remainder run only through per-experiment workflows, split between unittest and pytest. `test_experiment.py` appears 53 times (30 dirs lack `__init__.py`), so a repo-wide `pytest` run would hit import-name collisions.
16. **There are 162 workflows with no reusable template.** Of these:
   - 28 lack a `permissions:` block;
   - 28 trigger only on pushes to old dated `research/*` branches and are now dead;
   - 11 download artifacts from hardcoded run IDs and will fail when those artifacts expire;
   - checkout is SHA-pinned 61 times and tag-pinned 140 times;
   - `setup-python`, `upload-artifact` and `download-artifact` are tag-only;
   - only one workflow caches pip.

   Minor: the self-path filter in `bpd-nc10-cross-model.yml` points at a file that does not exist.
17. **Shared helpers are copy-pasted.**
   - `holm()` is redefined in 15 files and `bootstrap*()` in 16, while the shared `nulls.holm_adjust` goes unused.
   - There are about 90 local SHA/digest helpers, and canonical JSON is inconsistent (`tournament/trm_t03/tasks.py` omits `sort_keys`).
   - `amm03` through `amm07/models.py` are near-clones.
   - Several files are byte-identical copies (`preflight.py` ×5, `blc05/gym.py` = `blc06/gym.py`, ctc01 npz/jsonl).
18. **Imports are fragile.**
   - 49 `sys.path` hacks (mostly `parents[3]`);
   - 20 `spec_from_file_location` loads;
   - a live nc-series import chain (nc09_fixed12 → nc02/04/05/08, nc12 → nc02/04/06/10/11), so editing an "old" experiment silently changes frozen later ones.

### P2: hygiene

19. **Binaries are committed** despite `.gitignore`. `git ls-files -ci --exclude-standard` lists 41 files:
   - `notes/data/bpd_b4_v2_stage4_weights.pt` (24 MB);
   - 40 ncg02 `.pt` checkpoints.

   Also committed: `tournament/trm_ci/results/evidence.npz` (10.5 MB), `wb_rlt_04/run/rows.json` (8.3 MB), about 17 MB of `repair_portfolio` zips, `blc0x` tarballs, and six `.b64` blobs (gzip receipts, plus `cq08_dev_models.npz.b64` model parameters). The pack is **1.05 GiB**. Git LFS is not used.
20. **About 25 MB of third-party arXiv PDFs** sit in `papers/shared_weights_dark_fibers/literature/`, which raises a redistribution question. Replace them with links.
21. **Personal absolute paths** appear in `loopscope02/scripts/fiber_regime_controls.py` L52-53, `papers/shared_weights_dark_fibers/README.md` L56/65, `loopscope01/docs/registration.md` L51/202, and the root README (venv path).
22. **Branch sprawl:**
   - 376 remote branches: 276 unmerged, 100 merged but not deleted;
   - 1,229 commits across all branches in the last 7 days, but only 95 on `main`;
   - `main` has not moved since December 9.

   Most work never reaches the default branch, and the local `GitHub/BPD` checkout is 134 commits behind `origin/main`.
23. **Layout is about 55% consistent.** That is the share of experiment dirs with all of README, RESULTS, registration and tests. 16 dirs have no README, including edge_reconstruction (71 files). The parallel `v1/v2/v2b/v2c`, `mechinterp/bpd`, `experiments/`, `gyms/` and `Manifold/` trees overlap, and `qma/`, `storyworlds/` and `research/workstreams` are not indexed.

## Recommended sequence

1. **This week:**
   - mirror the expiring Actions receipts (P0-1);
   - code-enforce the seals (P0-2);
   - merge `eed00a61` and add LF normalization (P0-3).
2. **Next:**
   - fix the raw/null intervention mismatch and add tests under the default `pass_mean` + sphere config;
   - scope the T=1 parity claim;
   - add "qualified by" notes to the Dark Fibers addendum and the AMM-09/09R results;
   - publish a PAPER erratum.
3. **Platform:**
   - add `[build-system]` with explicit package discovery and a constraints/lock file;
   - add one repo-wide CI job (`pytest --import-mode=importlib`, with heavy or sealed tests marked);
   - consolidate the per-experiment workflows into a reusable `workflow_call` template with `permissions: contents: read` and SHA pins;
   - extract a `bpd_common` package (stats, hashing, receipts).
4. **Hygiene:**
   - untrack the ignored binaries and move them to HF with a URI manifest;
   - drop the PDFs;
   - add a pre-commit or CI guard for files over 1 MB;
   - prune the 100 merged branches;
   - replace the README changelog with an evidence-tier table plus a `RESULTS_LEDGER.md`, and move the verdict ledger out of AGENTS.md.
