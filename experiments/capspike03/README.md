# CAPSPIKE-03: autonomous feature-program discovery

Status: CPU developmental gym and baseline pilot. Parent CAPSPIKE-02C at
e605d38ce90a18fdbd4b5a146b93c73f996c5410 (draft PR #351).
No model training, API calls, protected-cohort access or native causal claim.

## Objective

Given labeled examples of a new synthetic world, produce a small reusable
scoring program to guide verified modular witness search. Measure feature
discovery cost separately from subsequent execution and compare against
automated feature search with the same information and runtime program
budget. A known useful statistic is a supplied inductive bias, not evidence
that a model autonomously invented it.

## Replay

From this directory with Python 3.13.5 and NumPy 2.3.5:

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest -v test_gym
    python -m py_compile gym.py test_gym.py
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python gym.py pilot > pilot.json
    python gym.py packet --split train --world 2 > packet.json
    python gym.py baseline --split dev --world 2
    python gym.py score --split train --world 2 --program program.json

The last command expects a valid JSON program (see below).
All public worlds are developmental, and the pilot-used worlds are exposed.
Never call these results sealed confirmation. No protected roots touched.

## World design

The independent unit is the world, with a latent family, permuted row
groups and residue offsets held fixed across examples. The model receives
six labeled support matrices and two labeled calibration matrices; no
family name, seed, group list, root identifier, query matrices or query
labels in the packet. Four independent sampled query tasks from that
world are held back until after the scoring program has been frozen.
All tasks have C m=b mod p, binary m, weight <= k, a planted witness,
12 rows and k=n/4. The exact verifier accepts any valid witness, whereas
AUROC measures ranking of the particular planted support.

| Split | Worlds | p | Support n | Query n |
|---|---:|---:|---:|---:|
| train | 48 | 5 | 24 | 24 |
| dev | 24 | 5 | 24 | 24 |
| transfer_mod | 24 | 7 | 24 | 24 |
| transfer_size | 24 | 5 | 24 | 48 |
| transfer_mix | 24 | 7 | 24 | 48 |

Public generator families: null; marginal bias towards a latent residue;
pairwise modular differences with latent offsets; triple modular sums;
weak pairwise correlations; mixed pairs/triples. Row permutation is fixed
per world, independently regenerated between worlds. Transfer_mod and
transfer_mix allow new labeled support at the new modulus; these measure
adaptation of the discovery policy, not zero-shot transfer of coefficients.
Transfer_size freezes a discovered program across support/query width.
The mixed lane is absent from the train split but its primitive operations
are in the public feature catalog. This is a compositional test, not a
genuinely unseen DSL. Since the generator is public and seeded, packet-only
is a protocol restriction rather than a secrecy guarantee. For live
discovery use new private evaluator seeds and opaque episode IDs, with
frozen provenance and separate authorization for confirmation.

## Program contract

Return JSON only, with one key, terms. An empty list is the abstention /
constant score program. Up to 12 terms, each with exactly op, rows, value,
weight. All row indices zero-based. Weight finite and in [-16,16], value
an integer in [0,p). No duplicate terms. Each feature scores a column j:

- freq: rows=[]; fraction of entries of column j equal to value.
- pair_diff: rows=[a,b] with a<b; indicator (C[b,j]-C[a,j]) mod p == value.
- triple_sum: rows=[a,b,c] all distinct, a<b; indicator
  (C[c,j]-C[a,j]-C[b,j]) mod p == value.

The score is the weighted sum. Rank descending with stable column-index
tie breaking. No arbitrary code execution or external IO. Example:

    {"terms":[{"op":"pair_diff","rows":[0,3],"value":2,"weight":1.0}]}

The program is fitted once per world and frozen for queries. Common backend
checks the top-k mask, then one ranked modular information set with free
weights 0..2. 100 ms execution deadline includes feature evaluation,
sorting, search and exact verification; excludes discovery, task generation
and diagnostic AUROC. Late solutions score zero. Report separate discovery
time, token cost, amortized cost and verification cost. This bounded search
is not a proof of optimality or a full solver; a stronger exact direct
dispatch baseline is needed before any compute advantage claim.

## CPU pilot

First ten worlds in each of the four non-train splits: 40 independent
worlds, 160 query tasks, four arms, 640 arm executions. Each world is
repeated across arms, and its four queries are clustered observations.
Mode marginal restricts the catalog to residue frequencies. Sparse uses
all catalog features, fits ridge on support after effect-based selection,
chooses width in {0,1,4,8,12} by calibration AUROC. Shuffled permutes
support labels while calibration labels stay intact, a negative engineering
control, not a physically matched model-intervention sham. Constant uses
no feature. All arms have the same search algorithm and deadline.
No late valid result was observed. One CPU host and fixed arm order;
timings are descriptive.

| Family | Query count | Constant | Marginal | Sparse | Shuffled |
|---|---:|---:|---:|---:|---:|
| Null | 24 | 6 | 7 | 6 | 7 |
| Marginal | 24 | 6 | 23 | 23 | 3 |
| Pair | 24 | 4 | 1 | 24 | 3 |
| Triple | 24 | 4 | 5 | 23 | 6 |
| Weak pair | 24 | 4 | 4 | 7 | 5 |
| Mixed | 40 | 0 | 0 | 40 | 0 |
| Total | 160 | 24 | 40 | 123 | 24 |

Sparse mixed: median six terms, 140.236 ms discovery per world,
0.192 ms execution per query. Pair: median four terms, 108.465 ms
discovery, 0.320 ms execution. Weak pair: median four terms, 115.238 ms
discovery, 1.221 ms execution. These are CPU-pilot medians, not matched
neural measurements. Sparse already saturates the mixed lane; focus
learning on low-information worlds or a fresh task where the useful
feature is absent from the supplied catalog. Compare any expanded DSL
against a baseline permitted the same operations.

The paired_summary.psv cells contain term count, solved 4-bit hexadecimal
mask, direct-top-k mask, mean AUROC. Bit i represents query index i.
The full local pilot JSON contains programs, task/packet hashes and
per-query timings, and can be regenerated with the replay command.
Full local pilot SHA-256:
9e571a3538f56de34c1067c78a76737bdce2814ef7f0f0afe03a935a93af114a
(only timing-dependent historical file hash; no exact timing replay claim).

Verification: five local unit tests passed; py_compile passed. All 144
public worlds regenerate deterministically, all 1,728 task hashes are
distinct and planted witnesses verify. Twenty ordered-search fixture
queries verified; malformed DSL and witness inputs rejected.
Source SHA-256:
- gym.py: 847fa7e73d01a9e5fe98986170be257d471e92f5847296f458a3a3a9e5edb32a
- test_gym.py: 933d97eb0ed0e328451e2ec818973b8ef746bfbbaaf703296faeb88f3709ddeb
- paired_summary.psv: 7acd3881b20fee22cc92269af63cc1c32d07c21327b731e49b4470f3373c0532
- public manifest: 89b22fd21cccb387ec04b90677d2d38f4cdedc73c9e7476f82d4d8e2546444c8
  digest([(world root, [task hashes in support,calibration,query order])
  for each registered world in SPLITS insertion order]).

No GPU, hosted CI, API calls, neural feature discovery or real
PocketGoblin integration tested. No paid spend. EvalMath skill reviewed.
This is an engineering timing/functional pilot; native intervention
dose, physical sham calibration and mechanistic preflight are not
applicable to these measurements. Do not claim a mechanism, readiness for
confirmation or general capability lower bound. World-clustered paired
uncertainty and independent fit-seed variance are required before scientific
interpretation of future model comparisons.

## Next run

Use free Inkling with packet-only access and exact program validation.
Compare base, existing specialized adapters, equal-information sparse
baseline, support-label shuffle and retrieval-only prior; include
failure rows in ITT. Match tool calls, available evidence, candidates
and term budget. Test on private evaluator-generated worlds if authorized.
No query feedback during a held-out episode. Develop stronger baselines
before RL, and calibrate train-only reward diversity. Store accepted
programs, feature schema, provenance and runtime cost in a local registry.
Distill into small models only if useful new feature programs or a cheaper
discovery policy emerge. Include automated discovery as teacher and a
root/token-matched oracle-supervision control. For native BPD analysis,
collect measured independent-root effects and matched shams and run
EvalMath preflight before a causal or confirmatory claim.

Do not equate a short program with its entire compute footprint. Count
the feature extraction, solver, verifier, discovery, context and registry
costs, as well as learned parameters.

---

## CAPSPIKE-03 Phases 1–7 Addendum

Full 7-phase developmental execution, paired receipts, and negative-result documentation are published in [REPORT.md](REPORT.md):

- **Phase 1 (`phase1_baseline.py`):** `18` matched arms across `capspike03-v1` (`6` analytical controls, `6` local GPU models including `SmolLM2-135M`, `Qwen3-0.6B`, `Dory-3.98B` NF4, and native `Aleph-1B-DataGoblin`, plus `6` free-tier Inkling-2-Mini runs at `$0.00`). Receipt: [phase1_model_discovery_baseline.json](receipts/phase1_model_discovery_baseline.json).
- **Phase 2 (`gym_v2.py`):** `capspike03-v2` hard compositional gym (`7` unseen structural families, `capspike03-dsl-v2`, fresh evaluator salts, opaque episode IDs, `confirmation_authorized = false`). Receipt: [phase2_v2_analytical_benchmark.json](receipts/phase2_v2_analytical_benchmark.json).
- **Phase 3 (`phase3_rl_discovery.py`):** Free-tier rank-32 LoRA GRPO RL (`$0.00`, `+23.2 pp` over untuned Inkling on held-out `capspike03-v2`, `+12.5 pp` over `v2_greedy_compositional` on `row_layout_shift` and `sparse_multi_mech`, zero `capspike03-v1` regression) and public HF PEFT backup (`AlephFunk/inkling-2-mini-capspike03-rl-lora`, commit `d43ce525c4b8fbc1f32a059606523adf1715851e`). Receipts: [phase3_free_inkling_rl.json](receipts/phase3_free_inkling_rl.json), [hf_capspike03_rl_adapter_manifest.json](receipts/hf_capspike03_rl_adapter_manifest.json).
- **Phase 4 (`phase4_bpd_mechinterp.py`):** Native `Dory-3.98B` 2-loop BPD unit-sphere geodesic analysis across `60` independent fresh worlds (`max_chord_discrepancy = 1.76e-5`, `max_radius_error = 1e-7`) + verbatim `EvalMath` `--strict --report` (`AUDIT_PROVENANCE` / `BLOCKED` / `NO_POSITIVE_PILOT_SIGNAL`). Receipt: [phase4_bpd_mechinterp_dory.json](receipts/phase4_bpd_mechinterp_dory.json).
- **Phase 5 (`phase5_pocketgoblin_skills.py`):** Persistent SQLite + FTS5 PocketGoblin skill compiler with zero-solve quarantine (`53.2%` solve vs `52.9%` classical and `51.8%` per-world analytical, `2.05x` faster stream wall time, break-even `N* = 5` vs per-world analytical). Receipt: [phase5_pocketgoblin_skill_compiler.json](receipts/phase5_pocketgoblin_skill_compiler.json).
- **Phase 6 (`phase6_distill_discovery.py`):** Controlled student distillation (`SmolLM2-135M` 3 seeds, `Qwen3-0.6B` NF4, `Dory-3.98B` NF4) with `0.0%` canonical collapse (`SmolLM2-135M T_teacher` reaches `39.6% ± 0.5%`, `94.1%` valid JSON, beating `T_analytical_matched` `24.1%` and `T_analytical_full` `28.9%`; `Dory-3.98B-NF4 T_teacher` reaches `30.4%` vs `24.1%` in 1 epoch). Receipt: [phase6_controlled_distillation.json](receipts/phase6_controlled_distillation.json).
- **Phase 7 (`phase7_compactification.py`):** Unified compactification frontier and BPD-guided symbolic extraction (`19.5x` candidate reduction, `+15.2 pp` over the 14.3K-param 2-loop recurrent net it was extracted from). Receipt: [phase7_compactification_frontier.json](receipts/phase7_compactification_frontier.json).
- **Tests (`test_capspike03.py`):** `12/12` local CPU unit tests (`test_gym` 5/5 + `test_capspike03` 7/7) and `16/16` CAPSPIKE-02 regression tests passing; `gym.py`, `test_gym.py`, and `paired_summary.psv` preserved unmodified.
