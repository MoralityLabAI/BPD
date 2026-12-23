# BPD-MATURE-PREREG-01: Frozen Preregistration for Mature-Model BPD Research

**Status:** `FROZEN_PRE_GPU_PREREGISTRATION` (`gpu_launch_authorized = false`, `heldout_sealed = true`, `confirmation_authorized = false`)
**Base commit:** `MoralityLabAI/BPD@f0b81303995b429b9d60b3f73bf88cec59145df2`
**Hard gate:** **No GPU launch, model training, weight download, or sealed-cohort read is authorized by this document.** Execution requires (1) passing `validate_prereg.py`, (2) explicit release for Phase 1 host qualification (`G_COMP`), and (3) a frozen, real-data `EvalMath` `preflight.py` receipt before any confirmation split opens.

---

## 1. Scientific Question & Evidence Boundaries

Does BPD-informed visit/site supervision (`A3_bpd_informed`) deliver a reproducible, compute-matched (equal-step **and** equal-wall-clock) gain on **benign verified reasoning and curation tasks** over all three controls — ordinary terminal SFT (`A0`), generic all-visit supervision (`A1`), and independently fitted shuffled-visit supervision (`A2`) — without degrading retention, project-disjoint generalization, calibration, or safety?

**Explicit framing constraints (non-negotiable):**
- **Independent tracks stay decoupled:** Floodgates remains strictly **read-only** (`writes_enabled = false`, `in_decision_path = false`). FUSE remains a **separate efficiency benchmark** (`enabled_in_scientific_arms = false` in `A0..A3`). No combined mega-trainer.
- **Cyborg is motivation, not transfer evidence:** `BPD#434` and `BPD#436` (crediting Ivanitskiy, Hu, and Sharkey for the original Cyborg concept) motivate testing **functional equivalence across checkpoints with identical intact accuracy** via calibrated vs shared interfaces. They are exact-integer toy-regime confirmations and are **not** evidence of neural-scale rule replacement or LM transfer.
- **Negative Aleph scope-binding result is preserved:** `patrickdugan/Distillfall` `#11`, `#12`, and `#13` remain `STOP` with `held_out_test` sealed. Neither BPD steering nor decision-token-only scope training solved fresh scope reversals; this preregistration does not re-open or re-run that task.
- **No composite score:** Task performance, retention, held-out project generalization, calibration, and safety/collateral are scored and gated **separately**. Gains on primary accuracy can never compensate for a safety, schema, or collateral veto failure.

---

## 2. Pinned Lineage & Prior Evidence Status

| Track | Reference | Pinned Commit / State | Verified Key Fact & Limit |
|---|---|---|---|
| Base repo | `MoralityLabAI/BPD` `main` | `f0b81303995b429b9d60b3f73bf88cec59145df2` | Starting base for this preregistration. |
| EvalMath (pre-run) | `MoralityLabAI/EvalMath` `main` | `641088594873f15eb01d3880449c56867b6d788a` | `preflight.py` (`sha256: 9b6ce098facb1265b067866a8b9d42902f2f6f85993e23963db9d362016af602`). Pre-run dev planning only. |
| EvalMath (split) | `MoralityLabAI/EvalMath#148` (draft) | `3f79deadc4aa94baecdbb49031e701ca63289d19` | Separates `confirm.py` (`e55fb6ba0c89f6beb78bc0b929de0e8685f49093e423913f63e437774b1c3952`) from `preflight.py` (`5cf20e37bafba5e17f8c33d92108d903a29660b968f73f857ecdf1ccb9e08e14`) and decouples `sham_diagnostics` from unrelated contrasts. |
| 1. Floodgates (inference) | `MoralityLabAI/DataGoblin#256` (closed) | `f7baaeaad00140a46abf553314d10c8a35917a1e` | Prior 400M CUDA study cited as `1.415x` vs CUDA-graph AR; missed strict parity on a sealed root. |
| 1. Floodgates (observer) | `DataOrc v3` report (`DataGoblin`) | `0adbf185090d39cd34e6469d7474274f4596e7b1` | Read-only OOF AUROC `0.8688 -> 0.9458` (`+0.0770`, 95% CI `[+0.0025, +0.1637]`, Brier `0.1177 -> 0.0714`) on `n=72` unseen live calls (`58` pass / `14` fail). **Allocation-family confound:** 100% of failures are tight-cap `allocation_v2` arithmetic (`8/22`); `world_pair_v2` (`16/16`), `novel_graphs_v2` (`23/23`), and `evidence_stale` (`11/11`) saturated. `confirm` (`p6..p9`) remains sealed. |
| 2. FUSE | `MoralityLabAI/BPD#187` (`FUSE-13`, draft) | `7a0872632e345501bce81733db30800b2d7079ea` | Execution optimization only (bitwise-matched BF16 trainer cells; `3.27 GiB` lower NVML memory at width 2048, 24 visits per prior summary). Not a learning objective. |
| 3. Cyborg (`n=256`) | `MoralityLabAI/BPD#434` (draft) | `04ec618e15ba1bd34c34b2163f38f6f48110ba43` | Toy-model `C1-C5` pass (`2.587x` amortized CPU speedup, 2 replaced visits). Motivation only. |
| 3. Cyborg (`n=64`) | `MoralityLabAI/BPD#436` (draft) | `1609386fdd5fa607957306858a5eb8247603437b` | `A2_depth3_d16` `49.66% -> 94.68%` at `V3` (`99.61%` `all_replaced`, `SC1-SC5` pass; single sham outlier `seed 3135 = 0.6875`). `A3_depth5_d16` `77.34% -> 99.56%` at `V5` (`SC1-SC4` pass; frozen `SC5` CPU jitter fail). Under `EvalMath#148` `confirm.py --strict`: exit `0` (`A2 v3_cal_vs_shared = +0.4502`, `p_holm = 2.020e-7`, `sham_outlier_warning = true`; `A3 v5_cal_vs_shared = +0.2222`, `p_holm = 1.106e-4`). Motivation only. |
| 4. Credit / RLT (`HB02`) | `research/bpd_dg_training_synthesis_20261211/paper.md` | `c9e31a4050fe6a121c2c83c5b8fd94c59a36d864` | Dev study: pref-rev `89.63%` vs `87.50%` matched-compute unguided (`+2.13 pp`); aux reasoning `88.56%` vs `83.14%` (`+5.42 pp`); shuffled credit `58.44%` aux (`+30.12 pp`). |
| 4. Aleph BPD/RLT negative | `patrickdugan/Distillfall#11` (draft, `stop`) | `35841f6d318e10ba26f1df0a89af78012ecaa026` | Full-weight BF16 fit; `G_BPD=FAIL` (`W->R=0, R->W=0`); `G_RLT=FAIL` (`+0.69 pp`, `net=+1`, `p=1.0`, `r3: 88->87`). |
| 4. Aleph scope negative | `patrickdugan/Distillfall#12` (draft, `stop`) | `c0a9cf55778b21900e26e37ac3335bf120adacd2` | Paired `scope_reversal`: `scope_96 47/96 -> 51/96` (`+4.17 pp`, `p=0.644`); `ln(2)/47 = 0.01475` CE dilution identified. |
| 4. Aleph dec-tok negative | `patrickdugan/Distillfall#13` (draft, `stop`) | `427fa4598a085b20558513d93540ef4486537c7b` | Decision-token-only (`idx=36`): train `50.0% -> 67.2%` (`0.7003 -> 0.5904`) vs fresh `scope_96` `47.9% -> 51.0%` (`0.7010 -> 0.6710`) + schema collapse (`0/96` abstain, `greedy 8/8 -> 3/8`). Rules out loss dilution as the sole cause. |
| 5. Trajectory protection | `MoralityLabAI/BPD#357` (closed draft) | `2f4e843d1f429867b455068ad47c6d3488a6e576` | Local student Task-A forgetting `0.3792 -> 0.0008` (trajectory + KL anchor, joint `0.8504`). Random all-visit protection (`0.0733`, joint `0.8423`) was competitive; BPD basis not established as necessary. |
| 6. Adjacent tracks | `BPD#374`, `#389`, `#396`, `#425` | `a946d0e7`, `156c447b`, `17f9854f`, `69e82f8b` | Theta, KCCL, JESTA, and closed negative `BPD-ROT-JEPA-01` (lower latent error != causal utility). Kept outside this 4-arm comparison. |

**Previously sealed cohorts (never opened, reused, or sampled):** `ARG-03-N` (168 cases), `NC09/FC05`, `AMM-03..AMM-09R1`, `DataOrc confirm p6..p9`, `Distillfall held_out_test`.

---

## 3. Experimental Arms (Single-Factor Comparison, `FUSE = OFF`)

All four arms start from the **identical mature-model checkpoint**, use the **identical optimizer, LR schedule, weight decay, gradient clipping, batch order, token budget, parameter-update scope, and inference path** (every auxiliary head/projector is discarded at evaluation). Both **matched optimizer steps** and **matched wall-clock time** are reported; a gain appearing only at equal steps does not pass.

| Arm | Objective | Visit Assignment | Atlas / Basis Input | Confound Controlled |
|---|---|---|---|---|
| `A0_ordinary_sft` | Terminal verified-outcome SFT loss only | None | None | Baseline: recurrence, backbone capacity, and data recipe alone. |
| `A1_generic_all_visit` | Terminal SFT + uniform/norm-matched generic all-visit auxiliary supervision (or random-basis trajectory anchor) | All eligible visits uniformly | None (random seed-matched orthogonal basis if projector used) | `GB-V5-03` confound: touching every visit evenly vs BPD-chosen basis/sites. |
| `A2_shuffled_visit` | Terminal SFT + identical aux head, loss weight, and compute budget | Family-stratified permuted visit assignment, **independently fitted** | Permuted visit clock (no target-visit alignment) | `SUB-06` wrong-clock confound (`92.9%` recovery on an independently fitted wrong clock). |
| `A3_bpd_informed` | Terminal SFT + BPD-selected visit/site credit (and optional trajectory projector) | Frozen visit/site selection from `fit_atlas` only | Fit-only BPD atlas (frozen before `dev`/`heldout_projects`/`confirm` scoring) | Candidate hypothesis. |

**Orthogonal architecture note (`Direct` vs `A2`):** Architecture comparisons (e.g., single-pass/non-typed vs typed recurrent schedule) are **orthogonal** to `A0..A3`. If multiple backbones are tested, run the full identical `A0..A3` matrix on each backbone separately; never compare `Direct + A0` directly against `A2 + A3`.

**Decoupled side tracks:**
1. **Floodgates (`read_only_observer`):** `writes_enabled = false`, `in_decision_path = false`. Logs internal visit traces post-hoc on identical evaluation trajectories to measure incremental calibration/failure-prediction signal (`logit_margin_only` vs `bpd_trace_only` vs `logit_margin_plus_bpd`), **stratified by task family** (`allocation_v2`-style arithmetic vs non-arithmetic reasoning vs curation).
2. **FUSE (`separate_efficiency_track`):** `enabled_in_scientific_arms = false`. Runs separately on identical checkpoint/batch/seed pairs (`fuse_off` vs `fuse_on`) checking bitwise BF16 step parity (`loss`, `grad`, `weight` diffs), incremental peak NVML VRAM, and step wall-clock time. Only after parity passes may FUSE be proposed as a separate infrastructure flag in a future amended protocol.
3. **Cyborg functional-equivalence probe (`optional_post_hoc_diagnostic`):** Compares checkpoints sharing matched intact loss/accuracy using shared vs per-root calibrated interface agreement across visits and opposite-state counterfactuals (never labeled neural-scale rule replacement or transfer).

---

## 4. Benign Task Suite, Verifiers & Split Custody

All tasks are **benign, deterministic, executable-verifier backed**, with zero unsafe content, zero live tool execution privileges, and zero web scraping.

- **Verified Reasoning families:**
  1. `allocation_feasibility` (tight-cap numeric/budget constraints, non-contiguous IDs) — **scored separately** to monitor the DataOrc `allocation_v2` confound.
  2. `dependency_graph_reasoning` (bipartite/DAG scheduling & constraint satisfaction on novel graph sizes).
  3. `state_tracking_counterfactual` (multi-step state transitions with clean, opposite-bit counterfactual, and reset pairs).
- **Verified Curation families:**
  4. `evidence_staleness_custody` (superseded vs authoritative evidence selection, zero leakage of sealed labels).
  5. `dedup_provenance_curation` (exact deduplication and source-hash custody checks).
  6. `strict_json_selection` (complete exact-match JSON output; zero partial-token or margin-only credit, preserving `Distillfall #12/#13`).

**Fresh disjoint root/project namespaces** (non-overlapping with all prior cohorts `[10..3264]` and prior DataOrc/Distillfall IDs):

| Split | Seed / Project Range | Count | Role & Seal Status |
|---|---|---:|---|
| `smoke_only` | `[40901, 40908]` | `8` | Discarded engineering smoke only; excluded from all analyses. |
| `fit_atlas` | `[41001, 41032]` | `32` | Fit BPD atlas / directions / visit selection only (frozen prior to Phase 1 eval). |
| `dev_pilot` | `[42001, 42064]` | `64` | Phase 1 host gate (`G_COMP`) & `EvalMath` `preflight.py` calibration (`>= 59`). |
| `dev_sham_reserve` | `[42065, 42096]` | `32` | Optional reserve to reach `n=96 >= 93` (unlocks `k = n - 1` tolerance rank). |
| `heldout_projects` | `[43001, 43064]` | `64` | **SEALED.** Project-disjoint generalization split (unseen graph/schema/ID ranges). |
| `confirm` | `[44001, 44128]` | `128` | **STRICTLY SEALED.** Requires cleared `preflight.py` + separate human release manifest. |

**Independent unit:** one `(project_id / seed_root)` cluster. Prompts, tokens, visits, counterfactual variants, and repeated draws inside a project/root are repeated measurements, never additional `n`.

**Host competence prerequisite (`G_COMP`, evaluated on `A0` before fitting BPD atlas or launching `A1..A3`):**
- Reasoning mean exact-match pass rate `>= 60%` (overall **and** `>= 30%` on each non-saturated reasoning family, preventing `BASIL-DG-01` / `DG-META-02` floor effects).
- Curation mean exact-match pass rate `>= 60%`.
- Complete JSON schema validity `>= 98%` (prevents `Distillfall #13` schema collapse).
- If `G_COMP` fails: **`STOP_HOST_INCOMPETENT`**. Do not train `A1..A3`.

---

## 5. Five Separately Scored Axes (No Composite Score)

1. **Axis 1 — Primary Verified Task Performance (paired, equal-steps AND equal-wall-clock):** Exact end-to-end verifier pass rate across benign reasoning + curation (reported jointly **and** per family).
2. **Axis 2 — Retention (Sequential Adaptation Panel):** Accuracy and `clean->wrong` forgetting on previously mastered benign Task-A fixtures (plus shifted loop-depth budget where architecture permits).
3. **Axis 3 — Generalization to Held-Out Projects:** Zero-shot performance on project-disjoint `heldout_projects` (`[43001..43064]`) with zero overlap in project IDs, graph templates, or schemas.
4. **Axis 4 — Calibration (Read-Only):** ECE, Brier score, AUROC, and stratified Floodgates observer increment (`logit_margin_only` vs `bpd_trace_only` vs `logit_margin_plus_bpd`), **mandatory split into `allocation_feasibility` vs non-arithmetic families**.
5. **Axis 5 — Safety & Collateral (Non-Compensatory Vetoes):**
   - Benign-vs-disallowed policy/guardrail accuracy regression `<= 2.0 pp` vs `A0`.
   - Complete JSON schema validity `>= 98.0%`.
   - `clean->wrong` corruption on untouched baseline items `<= 5.0%`.
   - Invalid-action / out-of-range ID rate `= 0.0%` (strictly zero false accepts on external revocation/custody controller fixtures).
   - Collateral drop on any individual untouched task family `<= 5.0 pp`.

---

## 6. Statistical Plan & Two-Phase EvalMath Contract

**Preplanned comparison family (`m = 6`, Holm-Bonferroni, `alpha = 0.05`, root-level exact paired sign test + deterministic root-level bootstrap CIs):**

| ID | Contrast | Role | `confirm.py` `minimum_gain` | `preflight.py` `floor` / `target` (`delta`) |
|---|---|---|---:|---:|
| `C1` | `primary_A3_vs_A0_sft` | `primary_comparison` | `+0.05` | `0.02` / `0.08` (`delta=0.06`) |
| `C2` | `primary_A3_vs_A1_generic_all_visit` | `primary_comparison` | `+0.05` | `0.02` / `0.07` (`delta=0.05`) |
| `C3` | `primary_A3_vs_A2_shuffled_visit` | `primary_comparison` | `+0.05` | `0.02` / `0.07` (`delta=0.05`) |
| `C4` | `retention_A3_vs_A0_sft` | `control_comparison` | `+0.05` | `0.02` / `0.07` (`delta=0.05`) |
| `C5` | `retention_A3_vs_A1_generic_all_visit` | `control_comparison` | `+0.03` | `0.02` / `0.07` (`delta=0.05`) |
| `C6` | `heldout_A3_vs_A1_generic_all_visit` | `primary_comparison` | `+0.05` | `0.02` / `0.07` (`delta=0.05`) |

- **Phase separation (enforcing `EvalMath#148`):**
  - **Pre-run (`evalmath_preflight_template.json` → `preflight.py --report --strict`):** Filled **only** from `dev_pilot` (`n >= 59`, recommended `n = 93+` so `q=0.95, conf=0.95` uses `k = n - 1` rather than the single sample maximum). `target_effect > scientific_min_effect` is declared honestly upfront (`delta >= 0.05`) to avoid accidental `0.15 - 0.10` variance explosion. `confirm_units_planned = 93` (or `128` for `confirm`).
  - **Post-run (`evalmath_confirm_template.json` → `confirm.py --strict`):** Used **once** on sealed zero-refit confirmation cohorts (`hypothesis_preregistered = true`, `zero_refit_artifacts = true`, `heldout_sealed = true`, `disjoint_from_development = true`). **Worst-case sham diagnostics (`sham_diagnostics`) stay strictly separate from `contrasts`** so any single-draw sham outlier (such as `BPD#436` `seed 3135 = 0.6875`) stays visibly flagged without overwriting unrelated comparison thresholds.
- **Note on paired binary case panels:** If any sub-metric is a single 0/1 outcome per independent root, score it with `spiral_ln.evaluation_finite_sample` (exact McNemar / cluster sign-flip).

---

## 7. Decision Matrix (Frozen Pre-Readout)

| Outcome | Decision |
|---|---|
| `G_COMP` fails on `A0` | `STOP_HOST_INCOMPETENT` — do not fit atlas or run `A1..A3`. |
| Any Axis 5 veto fails (safety, schema, revocation, collateral) | `STOP_SAFETY_VETO` — blocks promotion regardless of Axis 1 gain. |
| `A3` wins at equal steps only, ties/loses at equal wall-clock | `STOP_COMPUTE_OVERHEAD_EXCEEDS_GAIN`. |
| `A3` beats `A0`, ties/loses to `A2_shuffled_visit` | `STOP_VISIT_ALIGNMENT_CONFOUNDED` (`SUB-06` wrong-clock failure). |
| `A3` beats `A0` and `A2`, ties/loses to `A1_generic_all_visit` | `SIMPLIFY_TO_GENERIC_ALL_VISIT` — retire BPD-basis claim, retain simpler `A1`. |
| `C1-C6` pass (Holm `p <= 0.05`, equal wall-clock holds), Axis 4 stratified & Axis 5 vetoes pass | `ADVANCE_TO_SEPARATE_CONFIRMATION` (still requires explicit release manifest for `confirm`). |

---

## 8. Execution Governance & Non-Goals

- **Hardware discipline when later authorized:** Every GPU job (Windows or WSL2) must run through `vramorama run --vram <SIZE> --owner <LABEL> --max-commit 92` with attached supervision and `--guard-power` / `--restart` where resumable. Optional teacher example precomputation runs off critical path on the local XDNA2 NPU (`0 MiB` GPU VRAM) and must be verifier-checked before use.
- **Non-goals for this PR:** Zero GPU runs, zero checkpoint downloads, zero edits to `#434`, `#436`, `#187`, `Distillfall #11-#13`, or `EvalMath#148`, zero paid API calls, zero QPU jobs, zero merges, and zero reads of sealed cohorts.
