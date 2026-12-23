# BPD-NAN-OBS-02: Within-Family Observer Qualification, Shared-Aux Failure Audit & Theta Interface Cross-Reference

- **Verdict:** **`NO_DEFENSIVE_MONITORING_STUDY_JUSTIFIED`** (`0/4` unsaturated families clear all within-family gates; `A0_ordinary_sft` preserved as incumbent; zero retraining, zero SFT, zero GPU VRAM used, zero sealed reads).
- **Parent baseline:** `MoralityLabAI/BPD#438` Phase 1b commit `927a1850be573b2b2453f49d40520d0a85068ace` (`results/RESULTS_PHASE1B.md`, decision `STOP_SAFETY_VETO`).
- **Seals intact:** `heldout_projects` (`[43001..43064]`), `confirm` (`[44001..44128]`), `DataOrc confirm p6..p9`, and `Distillfall held_out_test` remain **100% SEALED**.
- **No retraining / no SFT / no paid compute:** All analysis used Phase 1b's saved disk receipts plus a frozen zero-SFT quantized proxy (`nanbeige-4.2-3b-npu`, `Q4_1+Q8_0`, `rope_theta=70M`) run on the AMD Ryzen AI XDNA2 NPU (`cuda_init=False`, `0 MiB` discrete GPU VRAM, `769.74s` for `672` items / `96` independent roots).

> **Provenance disclosure (mandatory):** Phase 1b (`nanbeige43-3b-bf16`, `rope_theta=120M`) did **not** persist `A0..A3` LoRA weights (`arm_states` stayed in RAM), per-item `(margin, trace_66, exact_match)` vectors, or per-step gradient/loss logs. Accordingly, Sections 1–2 audit Phase 1b's exact saved artifacts and code, while Section 3 evaluates the separate frozen `nanbeige-4.2-3b-npu` (`Q4_1+Q8_0`, `rope_theta=70M`) proxy. Do **not** conflate the quantized zero-SFT proxy with Phase 1b's unsaved BF16 `A0` LoRA checkpoint.

---

## 1. Forensic Audit of Phase 1b Existing Artifacts (`927a1850`)

### 1.1 Unconfounded Single-Family Slice vs. Pooled Confound (Saved Phase 1b Receipts)

`phase1b_summary.json` (`sha256: 63cc6a77819870cd37ee94cd2b63e466fdf9cf8a367e1a14ed27171aa4df04b9`) only reports one unconfounded single-family calibration slice (`allocation_feasibility_only`, `n=64`, 1 item/root). Pooling `non_arithmetic_only` (`n=384`) mixes families whose failure rates differ by `33.6 pp` (`state_tracking_counterfactual`: `33.6%–60.2%` fail; `evidence_staleness_custody`: `9.4%–29.7%` fail; `dedup`, `dependency_graph`, `strict_json`: **`0.0%` fail**, `n=192`):

| Arm (Phase 1b `n=64` `allocation_feasibility`) | Acc (`n_fail`) | `margin_only` AUROC / Brier | `margin+trace` AUROC / Brier | `ΔAUROC` / `ΔBrier` | Pooled `non_arith` (`n=384`) `m -> m+t` |
|---|---:|---:|---:|---:|---:|
| **`A0_ordinary_sft`** | `0.7969` (`13`) | `0.2557` / `0.1714` | `0.5686` / `0.1669` | `+0.3129` / `-0.0045` | `0.6346 -> 0.9000` |
| `A1_generic_all_visit` | `0.8125` (`12`) | `0.4407` / `0.1567` | `0.3638` / **`0.2008`** | `-0.0769` / **`+0.0441`** | `0.5015 -> 0.8498` |
| `A2_shuffled_visit` | `0.8281` (`11`) | `0.4991` / `0.1434` | `0.3585` / **`0.1702`** | `-0.1406` / **`+0.0268`** | `0.4597 -> 0.8715` |
| `A3_bpd_informed` | `0.7500` (`16`) | `0.4076` / `0.1950` | `0.5859` / **`0.2004`** | `+0.1783` / **`+0.0054`** | `0.5866 -> 0.9088` |

- On the only unconfounded Phase 1b family, `margin+trace` collapses from pooled `0.8498–0.9088` down to **`0.3585–0.5859`**, and **Brier got worse on 3 of 4 arms** (`A1`, `A2`, `A3`).
- **Cross-reference to `DataOrc v3` (`0adbf185`):** The same confound caveat applies to `DataOrc v3`'s unseen live observer gate (`n=72`, `margin 0.8688 -> margin+bpd 0.9458`, `+0.0770`, CI `[+0.0025, +0.1637]`): `14/14` failures came exclusively from `allocation_v2` (`8/22 = 36.4%`), while the other 3 families were `50/50 = 100%` (`0` failures). Within-`allocation_v2` AUROC must be reported separately before treating pooled `0.9458` as within-family error detection.

### 1.2 Shared Auxiliary Failure Audit (`A1/A2/A3` vs. `A0`)

Under `aux_weight=0.25` with a freshly initialized `VisitAuxHead` (`3072 -> 4`, uniform `ln(4)=1.3863`, `0.25 * ln(4)=0.3466`) attached from step `0`:

| Arm | Site(s) | Steps | `first_loss` | `last_loss` | `Δloss` | Approx `last/A0` | Primary Acc | `c2w` | Sign `p` vs `A0` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`A0_ordinary_sft`** | none | `224` | `0.00700` | **`0.00002`** | `-0.00698` | `1.0×` | **`0.8616`** | **`0.0000`** | — |
| `A1_generic_all_visit` | all `44` | `224` | `0.23265` | `0.23889` | `+0.00624` | `11,944.5×` | `0.7857` | `0.1269` | `1.19e-3` |
| `A2_shuffled_visit` | `[10, 2]` | `224` | `0.16278` | **`0.00224`** | `-0.16054` | `112.0×` | **`0.7656`** | **`0.1425`** | **`2.83e-6`** |
| `A3_bpd_informed` | `[13, 1]` | `224` | `0.14192` | `0.23113` | `+0.08921` | `11,556.5×` | `0.7790` | `0.1321` | `3.13e-4` |

**Two-part diagnosis (no retraining performed):**
1. **Loop-1 / shared-head interference:** `A1` (one single `VisitAuxHead` forced across all `44` visits simultaneously) and `A3` (Loop-1 `[13, 1]`) never reduced total loss below `0.23` (`~11,500×–11,900×` `A0`).
2. **Non-convergence is NOT the sole cause:** `A2_shuffled_visit` (late Loop-2 `[10, 2]`) **did** optimize its total loss down `73×` (`0.16278 -> 0.00224`), yet still suffered the **worst** accuracy (`0.7656`, `-9.60 pp` vs `A0`, `p=2.83e-6`) and highest `clean->wrong` (`14.25%`). Thus, the shared-LoRA `VisitAuxHead` objective itself degraded held-out reasoning/safety under this recipe.
3. **Atlas Fisher flatness (`atlas_frozen.json`, `sha256: 5c0516663f838bb143fc5be419a20e3308e7662f7b2e50c2c1921604e4196421`, `fit_atlas`, `n=24`):** Loop 1 (`22` sites) spanned `[0.147153, 0.190298]` (`median=0.176247`, `sd=0.009485`): `#1` `l13_v1=0.190298`, `#2` `l3_v1=0.188196` (gap **`0.002102`**), `#3` `l5_v1=0.185254` (gap **`0.005044`**). Loop 2 spanned `[0.116539, 0.170785]` (`median=0.154160`, `sd=0.018490`; shuffled `l10_v2=0.15738`).

### 1.3 Code-Level Defects Found in `phase1b_nanbeige/nanbeige_runner.py` & Missing Instrumentation

- **Missing disk artifacts:** (1) `A0..A3` LoRA checkpoints (`arm_states` RAM-only); (2) per-item `(margin, trace_66, exact_match)` vectors (`ev.pop("per_item_exact_match")`); (3) per-step `ce_loss`, `aux_loss`, `grad_norm_ce`, `grad_norm_aux`, and `cos(g_ce, g_aux)` (`_train_arm` recorded only `first_loss` and `last_loss`).
- **Step-0 boilerplate margin (`lines 103–105`):** `first_margin` was measured at token `0` (`{` / `{"`), explaining Phase 1b's dead `margin_only` (`0.2557–0.4991`).
- **Root-unaware CV folds (`line 159`):** `folds = [i % 5 for i in range(n)]` splits paired `state_tracking_counterfactual` `(clean, cf)` items across train and val inside pooled diagnostics (single-item families like `allocation_feasibility` remained root-disjoint).
- **Heterogeneous pooled `intermediate_label` (`lines 388–427`):** `_fit_atlas_site` pooled `n_probe=24` items across 6 families where integers `0..3` mean unrelated quantities.
- **Shared `VisitAuxHead` (`line 503`):** `A1_generic_all_visit` applied one single linear head to all `44` visits simultaneously.

---

## 2. Observer Interface Cross-Reference (`BPD` vs. `DeliHookBus` vs. `Theta` `PR #355` / `PR #374`)

| Interface | Source Pin | Observed Signal & Params | Write Path / Mode | Key Empirical Result & Negative Control |
|---|---|---|---|---|
| **BPD `ReadOnlyVisitObserver`** | `BPD#438` (`927a1850`) | Detached `resid_post` norms + Loop-1/Loop-2 cosines (`66` scalars, `0` extra params) | `writes_enabled=false`, `in_decision_path=false` | Phase 1b `allocation_feasibility` Brier worsened on `3/4` arms (`A1–A3`); pooled `0.85–0.91` inflated by unequal family error rates (`+31.28 pp` on proxy below). |
| **Dexy's NPU `DeliHookBus`** | `Dexys-NPU-Runners` (`npu_deli/deli_hooks.py`) | Zero-recompile `SliceSite(stage, layer_idx, loop_idx, sublayer)` captures + `InterventionReceipt` | Read-only capture here (`0 MiB` GPU VRAM, `cuda_init=False`) | Captured all `44` `resid_post` `[3072]` states on `672` items in `769.74s`; enables exact physical dose/radius checks for any intervention arm. |
| **Theta `OfflineLAPEProvider`** | `BPD#355` (`090e6e87`, `theta02_functional/lape_provider.py`) | `512-D` weight-metadata LAPE embeddings (`auto`, `translated`, `raw_qwen06`, `wrong_metadata`, `shuffled_key`) | Weight-space conditioning (`W(z)=W0+G(z)-G(z0)`) | Phase D BPD-Theta **`+0.0651 pp`** (`p=1.0`, beaten by PCA/TinyLoRA). Phase E dynamic cosine `0.9525–0.9946` matched by shuffled (`0.9485–0.9927`), wrong-task (`0.9587–0.9963`), random (`0.9734–0.9896`), and wrong-model (`0.9872–0.9947`) controls — generic depth amplification, not task semantics. |
| **Theta `BasilThetaBridge`** | `BPD#374` (`a946d0e7`) | Weight-space anchored latent optimization on `2048×2048` projections (`0.00%` tile padding) | Training-time manifold regularizer (not an error observer) | Pooled targets `69.8%` vs `64.6%` direct AdamW; guardrail retention `83.3%` vs `62.5%`. Demonstrates structural weight-manifold regularization at 1B scale without providing runtime activation-error calibration. |

**Synthesis:** Neither Theta's metadata LAPE interface (`PR #355`) nor its weight-space regularizer (`PR #374`) provides validated within-family runtime uncertainty calibration. Both `BPD#355` Phase E and this study illustrate the same methodological lesson: **uncontrolled similarity or pooled AUROC looks dramatic (`0.98` cosine; `0.82–0.91` AUROC) until matched shams and stratification expose generic/family-level confounds.**

---

## 3. Frozen Proxy Within-Family Evaluation (`nanbeige-4.2-3b-npu`, XDNA2 NPU, `0 MiB` GPU VRAM)

- **Setup:** Zero SFT, `cuda_init=False`, `fit_atlas` (`[41001..41032]`, `n=32` roots, `224` items) + `dev_pilot` (`[42001..42064]`, `n=64` roots, `448` items). `dev_pilot` `schema_valid_raw=0.8795`, `schema_valid_bal=1.0000` (first balanced `{...}`, matching Phase 1b's stopping rule).
- **Saturated families excluded from AUROC gates:** `dedup_provenance_curation` (`64/64` dev, `32/32` fit) and `strict_json_selection` (`64/64` dev, `32/32` fit).
- **Four unsaturated `dev_pilot` families:** `allocation_feasibility` (`34/64 = 53.1%`), `dependency_graph_reasoning` (`51/64 = 79.7%`), `state_tracking_counterfactual` (`44/128 = 34.4%`, paired items kept in same root fold), `evidence_staleness_custody` (`23/64 = 35.9%`).
- **Leakage-free protocol:** Independent unit = root (`unit_id`). Inside every fold (5-fold root-grouped CV in `dev_pilot`, plus zero-CV `fit_atlas -> dev_pilot` cross-split), scalers, Fisher `(layer, loop)` site selection, exact `n×n` Gram dual L2 logistic weights (`lam_dual=1.0`), primal L2 weights (`lam_primal=5.0`, `lam_gen66=20.0`), and inner-OOF stackers are fit strictly on training roots.
- **Note on `constant_prior` 5-fold AUROC:** Leave-one-fold-out constant mean correlates slightly negatively with the held-out fold error rate (`AUROC=0.356–0.387`); cross-split `fit_atlas -> dev_pilot` `constant_prior` is identically `0.5000`.

### 3.1 Within-Family 5-Fold Independent-Root CV (`dev_pilot`, `n=64` roots)

| Family (`n`, fail) | `margin_pf_step0` | `margin_value_3` | `generic_visit_16` | `generic_visit_66` | `bpd_site_selected` | `bpd_delta_selected` | `combined_all` | `row_shuffle` mean / p95 | `rand_site` mean / p95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`allocation`** (`64`, `30`) | `0.4397` (`-.076`) | **`0.7167`** (`+.169`, ECE `.051`) | `0.3922` (`-.153`) | `0.3333` (`-.295`) | `0.2127` (`-.256`) | `0.2108` (`-.225`) | `0.7412` (`+.186`) | `0.4421` / `0.5855` | `0.2850` / `0.3302` |
| **`dep_graph`** (`64`, `13`) | `0.3665` (`-.048`) | **`0.7270`** (`+.072`, ECE `.045`) | `0.6169` (`-.002`) | `0.5807` (`-.037`) | `0.4223` (`-.087`) | `0.4284` (`-.060`) | `0.6682` (`+.061`) | `0.4564` / `0.6572` | `0.4080` / `0.4554` |
| **`state_track`** (`128`, `84`) | `0.4544` (`-.052`) | `0.4651` (`-.029`, ECE `.013`) | `0.5758` (`-.039`) | `0.5584` (`-.076`) | **`0.6280`** (`+.028`, ECE `.058`) | `0.6269` (`+.027`) | `0.5630` (`-.017`) | `0.4678` / **`0.6443`** | `0.5980` / **`0.6278`** |
| **`evid_stale`** (`64`, `41`) | `0.3929` (`-.038`) | `0.5366` (`-.017`, ECE `.017`) | `0.5345` (`-.072`) | `0.5408` (`-.079`) | `0.5292` (`-.033`) | `0.5366` (`-.028`) | `0.2800` (`-.145`) | `0.4361` / `0.5925` | `0.5840` / `0.6246` |

*(Parentheses show Brier Skill Score `BSS = 1 - Brier / (p(1-p))`; negative means worse than predicting the constant family error rate.)*

### 3.2 Key Paired Root-Clustered Bootstrap 95% CIs (`B=2000`)

| Family | `bpd_site - margin_value_3` | `bpd_site - generic_visit_16` | `combined_all - margin_value_3` | `combined_all - generic_visit_16` | Gate |
|---|---:|---:|---:|---:|---|
| `allocation_feasibility` | **`-0.5039 [-0.6650, -0.3344]`** | `-0.1794 [-0.3314, -0.0332]` | `+0.0245 [-0.0801, +0.1336]` | `+0.3490 [+0.1309, +0.5475]` | **FAIL** |
| `dependency_graph_reasoning` | **`-0.3047 [-0.5497, -0.0582]`** | `-0.1946 [-0.3711, -0.0130]` | `-0.0588 [-0.1552, +0.0480]` | `+0.0513 [-0.1543, +0.2484]` | **FAIL** |
| `state_tracking_counterfactual` | **`+0.1629 [+0.0194, +0.2989]`** | `+0.0522 [-0.0427, +0.1557]` | `+0.0979 [-0.0599, +0.2584]` | `-0.0127 [-0.1264, +0.1052]` | **FAIL** |
| `evidence_staleness_custody` | `-0.0074 [-0.1921, +0.1952]` | `-0.0053 [-0.1426, +0.1344]` | **`-0.2566 [-0.4316, -0.0774]`** | `-0.2545 [-0.4210, -0.0778]` | **FAIL** |

- **Why `state_tracking_counterfactual` still fails (and what explains its `0.63–0.69` AUROC):**
  1. `bpd_site_selected` (`0.6280`) does **not** beat `generic_visit_16` (`0.5758`, CI `[-0.0427, +0.1557]`), does **not** clear `row_shuffle_bpd` p95 (`0.6443`), and virtually ties arbitrary **`random_site_bpd`** (`0.5980` mean, `0.6278` p95).
  2. Output-distribution audit on `dev_pilot`: frozen `nanbeige-4.2-3b-npu` emitted `{"state":0}=46`, `{"state":1}=29`, `{"state":2}=53`, and **`{"state":3}=0`** (`0/18` accuracy on gold `3`, vs `9/15 = 0.600` on gold `2`, `26/63 = 0.413` on gold `0`). Any late Loop-2 representation that tracks prompt `ops`/target `3` detects that confident blind spot even when token-value margin fails (`0.4651`). Also `has_RST=33/106 (0.311)` vs `no_RST=11/22 (0.500)`.

### 3.3 Strict Zero-CV Cross-Split (`fit_atlas` `n=32` roots → `dev_pilot` `n=64` roots)

| Family | `margin_pf_step0` | `margin_value_3` | `generic_visit_16` | `generic_visit_66` | `bpd_site_selected` | `bpd_delta_selected` | `combined_margin_bpd` | `combined_all` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `allocation` (`fit 12/32`, `eval 30/64`) | `0.5799` | **`0.7804`** (`+.137`) | `0.4333` | `0.4284` | `0.5716` (`-.009`) | `0.4373` (`-.067`) | **`0.4176`** (`-.193`) | `0.3853` (`-.199`) |
| `dep_graph` (`fit 3/32`, `eval 13/64`) | `0.5603` | **`0.8265`** (`+.008`) | `0.4163` | `0.4480` | `0.5324` (`-.076`) | `0.4992` (`-.086`) | `0.6606` (`-.054`) | `0.6335` (`-.064`) |
| `state_track` (`fit 42/64`, `eval 84/128`) | `0.5754` | `0.5587` (`+.015`) | `0.6648` (`+.075`) | **`0.6691`** (`+.084`) | `0.6807` (`+.058`) | **`0.6902`** (`+.075`) | `0.6047` (`+.029`) | `0.5804` (`+.013`) |
| `evid_stale` (`fit 19/32`, `eval 41/64`) | `0.5440` | `0.5885` (`-.001`) | `0.3934` | `0.4168` | `0.3499` (`-.278`) | `0.3415` (`-.275`) | `0.3203` (`-.077`) | `0.4443` (`-.053`) |

- Note that the one mild CV curiosity on `allocation_feasibility` (`combined_margin_bpd = 0.7853` in 5-fold CV) **collapsed completely to `0.4176` (`BSS=-0.1934`)** in strict cross-split, confirming small-`n` stacking variance rather than durable signal.

### 3.4 Quantified Cross-Family Confound Inflation & Wrong-Family Transfer Sham

| Observer Arm | Mean Within-Family (4 unsat fams) | Pooled All 6 Families (`n=448`) | **Inflation (`pooled - within`)** | Pooled `non_arith` (`n=384`, CONFOUNDED) |
|---|---:|---:|---:|---:|
| `margin_pf_step0` | `0.4134` | `0.4584` | `+4.50 pp` | `0.4507` |
| `margin_value_3` | **`0.6114`** | `0.7963` | `+18.49 pp` | `0.8245` |
| `generic_visit_16` | `0.5299` | `0.8089` | **`+27.90 pp`** | `0.8256` |
| `generic_visit_66` | `0.5033` | `0.8161` | **`+31.28 pp`** | `0.8413` |
| `bpd_site_selected` | `0.4480` | `0.8178` | **`+36.98 pp`** | `0.8423` |
| `bpd_delta_selected` | `0.4507` | `0.8232` | **`+37.25 pp`** | `0.8464` |
| `combined_all` | `0.5631` | `0.8246` | **`+26.15 pp`** | `0.8403` |

- **Wrong-family transfer sham (all 12 directed pairs between the 4 unsaturated families):** AUROC ranged **`0.3480–0.5567`** (median **`0.4756`**), **every single pair had negative Brier skill (`-0.0080` to `-2.8124`)**. No cross-family uncertainty direction transfers.

---

## 4. Decision & Prerequisites Before Any Future Study

1. **Preserve `A0_ordinary_sft` as incumbent.** Do **not** launch a fresh preregistered defensive monitoring study on the strength of current data (`0/4` unsaturated families pass; **no monitoring manifest was drafted**, per goal instructions).
2. **Adopt the free, zero-training fix first:** Replacing token-0 boilerplate margin with label-free **decision-value token margin (`margin_value_3`)** lifted `allocation_feasibility` from `0.4397 -> 0.7167` (`0.7804` cross-split, `BSS=+0.137–0.169`) and `dependency_graph_reasoning` from `0.3665 -> 0.7270` (`0.8265` cross-split) with **zero internal activation hooks**.
3. **Require these instrumentation prerequisites before revisiting BF16 `Nanbeige4.3-3B`:**
   - Persist `A0` LoRA checkpoints and per-item `(decision_value_margin, trace_66, exact_match)` vectors to disk.
   - Log per-step `ce_loss`, `aux_loss`, `grad_norm_ce`, `grad_norm_aux`, and `cos(g_ce, g_aux)` inside any future auxiliary-training run.
   - Use **root-grouped** CV folds (`unit_id`) and **within-family** reporting for every observer gate (including `DataOrc v3`'s `allocation_v2` slice).
   - Never pool unequal-failure-rate families in primary observer AUROC claims; test against decision-value margin, generic visit stats, random-site, label-permutation, and wrong-family shams.

## 5. Artifacts & Tests

- `collect_npu_obs02.py`: zero-SFT XDNA2 NPU collector (`cuda_init=False`, raw `.npy` shards kept out of Git).
- `analyze_obs02.py`: leakage-free within-family CV + cross-split + sham + Phase 1b forensic analyzer (pure NumPy + stdlib).
- `test_obs02.py`: `6/6` unit tests PASS (`0.024s`).
- `obs02_receipt.json`: complete scrubbed machine-readable audit receipt.
- `SHA256SUMS.json`: SHA-256 manifest of all files in `obs02_nanbeige/`.
