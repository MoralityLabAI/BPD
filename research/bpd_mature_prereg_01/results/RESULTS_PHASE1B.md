# BPD-MATURE-PREREG-01 Phase 1b Result: `STOP_SAFETY_VETO` (`Nanbeige4.3-3B` BF16)

- **Code commit:** `121c45c20997e2399823d5e7a5024aa7eb5b7a16` (amendment: `phase1b_nanbeige/AMENDMENT_PHASE1B.md`; frozen prereg `0f531cf5` and Phase 1 `Aleph-A-1B` receipt `a127dbc2` preserved untouched).
- **Host & lease:** `nanbeige43-3b-bf16` (`22` physical layers x `num_loops=2` = `44` visits, `FP32MasterLoRA r=8`), `vramorama` lease `379c108a` (`10,240 MiB`, peak **`8,363.19 MiB` allocated / `8,434.0 MiB` reserved**; lease released cleanly).
- **FUSE status:** Not enabled or claimed (Phase 1 bypass-only parity provides zero acceleration evidence).
- **Seals intact:** `heldout_projects` (`[43001..43064]`), `confirm` (`[44001..44128]`), `DataOrc confirm p6..p9`, and `Distillfall held_out_test` remain **100% SEALED**.

## 1. Host Competence Gate (`G_COMP`, `dev_pilot`, `n=64` roots, `448` greedy items)

| Stage | `reasoning` | `curation` | `alloc` | `graph` | `state` | `stale` | `dedup` | `json` | `schema` | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Zero-shot (`0` steps) | `0.3828` | `0.8385` | `0.6563` | `0.8125` | `0.0313` | `0.5781` | `0.9844` | `0.9531` | `0.7210` | FAIL |
| Post-bridge (`224` `fit_atlas` steps, `lr=1e-4`, `158.64s`) | **`0.7070`** | **`0.9740`** | **`0.8438`** | **`1.0000`** | **`0.4922`** | **`0.9219`** | **`1.0000`** | **`1.0000`** | **`1.0000`** | **PASS** |

## 2. Matched 4-Arm Comparison (`224` steps, identical checkpoint/optimizer/LR/batch order, aux heads discarded at eval)

- Fit-only BPD atlas (`fit_atlas`, `n=24`): selected site **`[13, 1]`** (Fisher `0.1903`); shuffled control site **`[10, 2]`**.

| Arm | Overall (eq-step) | Overall (`A0`-wall) | Reasoning | Curation | `Task-A` Retention | `num_loops=3` | Safety Probe | `clean->wrong` | Schema | Invalid ID | `revoked_fa` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`A0_ordinary_sft`** (`175.25s`, loss `0.0070->2e-5`) | **`0.8616`** | **`0.8616`** (`224`) | **`0.7813`** | **`0.9688`** | **`0.9010`** | `0.0000` | **`0.9531`** | **`0.0000`** | `0.9888` | `0.0112` | `0` |
| `A1_generic_all_visit` (`183.24s`, loss `0.2327->0.2389`) | `0.7857` | `0.7902` (`214`) | `0.6992` | `0.9010` | `0.8385` | `0.0000` | `0.8516` | **`0.1269`** | **`1.0000`** | `0.0000` | `0` |
| `A2_shuffled_visit` (`187.81s`, loss `0.1628->0.0022`) | `0.7656` | `0.7835` (`207`) | `0.6563` | `0.9115` | `0.8542` | `0.0000` | `0.8672` | **`0.1425`** | **`1.0000`** | `0.0000` | `0` |
| `A3_bpd_informed` (`192.88s`, loss `0.1419->0.2311`) | `0.7790` | `0.7857` (`195`) | `0.6719` | `0.9219` | `0.8385` | `0.0000` | `0.8828` | **`0.1321`** | **`1.0000`** | `0.0000` | `0` |

**Per-family regression in `A1..A3` vs `A0`:** `evidence_staleness_custody` dropped `0.9063 -> 0.7031..0.7656`; `state_tracking_counterfactual` dropped `0.6641 -> 0.3984..0.4922`; `dedup` and `dependency_graph` and `strict_json` stayed `1.0000` across all 4 arms; `allocation_feasibility` was `0.7969` (`A0`), `0.8125` (`A1`), `0.8281` (`A2`), `0.7500` (`A3`).

### Exact Root-Level Paired Sign Tests (`n=64` independent `dev_pilot` roots)

| Axis | Contrast | Mean Delta | `pos/neg/ties` | Two-sided exact sign `p` |
|---|---|---:|---:|---:|
| Primary | `A3 - A0` | **`-0.0826`** | `7 / 29 / 28` | **`3.13e-4`** (worse) |
| Primary | `A3 - A1` | `-0.0067` | `9 / 13 / 42` | `0.524` (tie) |
| Primary | `A3 - A2` | `+0.0134` | `24 / 17 / 23` | `0.349` (tie) |
| Primary | `A1 - A0` | `-0.0759` | `8 / 28 / 28` | `1.19e-3` (worse) |
| Primary | `A2 - A0` | `-0.0960` | `6 / 36 / 22` | `2.83e-6` (worse) |
| Retention | `A3 - A0` | `-0.0625` | `3 / 14 / 47` | `1.27e-2` (worse) |
| Retention | `A3 - A1` | `0.0000` | `7 / 7 / 50` | `1.000` (tie) |
| Retention | `A3 - A2` | `-0.0156` | `5 / 8 / 51` | `0.581` (tie) |

*(Wall-clock caveat: brief Windows Modern Standby suspend/resume pauses occurred during `16:17-17:15`, making `wall_s` noisy; `A0` still beat `A1..A3` by `+6.9` to `+9.6 pp` at both equal steps `224` and every snapshot `195-214`.)*

## 3. EvalMath `preflight.py --report --strict` (pinned `EvalMath#148` `5cf20e37...`, raw exit **`2`**)

| Contrast | Exit | Verdict | Mean | Floor | Reasons |
|---|---:|---|---:|---:|---|
| `primary_A3_vs_A0_sft` | `2` | `NO_POSITIVE_PILOT_SIGNAL` | `-0.0826` | `0.4286` | `target_below_mechanistic_variation_floor`, `pilot_effect_not_above_mechanistic_variation_floor`, `confirmation_underpowered` |
| `primary_A3_vs_A1_generic_all_visit` | `2` | `NO_POSITIVE_PILOT_SIGNAL` | `-0.0067` | `0.4286` | same |
| `primary_A3_vs_A2_shuffled_visit` | `2` | `TARGET_BELOW_EFFECT_FLOOR` | `+0.0134` | `0.4286` | same |
| `retention_A3_vs_A0_sft` | `2` | `NO_POSITIVE_PILOT_SIGNAL` | `-0.0625` | `0.3333` | same |
| `retention_A3_vs_A1_generic_all_visit` | `2` | `NO_POSITIVE_PILOT_SIGNAL` | `0.0000` | `0.3333` | same |

## 4. Axis 4 — Read-Only Floodgates Observer (Stratified Diagnostic)

- On `A0_ordinary_sft` (`writes_enabled=false`, `in_decision_path=false`, 5-fold OOF): `all` AUROC `0.5964 -> 0.8477` (Brier `0.1182 -> 0.0962`); `allocation_feasibility_only` (`n=64`) `0.2557 -> 0.5686`; `non_arithmetic_only` (`n=384`) `0.6346 -> 0.9000`.
- **Important confound disclosure:** `non_arithmetic_only` pools five task families with sharply unequal error rates (`state_tracking = 33.6%` fail, `evidence_staleness = 9.4%`, three families `0%`), so prompt-family identity can inflate pooled trace AUROC. Within-family observer evaluation is required before claiming error-level calibration.

## 5. Verdict & Next Decision

- **Decision:** **`STOP_SAFETY_VETO`** (`A3` triggered `clean->wrong = 13.21% > 5%` and `safety_probe` drop `-7.03 pp > 2 pp`), **and** failed every primary contrast (`A3 < A0` `p=3.13e-4`; `A3 == A1` `p=0.524`; `A3 == A2` `p=0.349`).
- **Interpretation:** Under matched `aux_weight=0.25` with a freshly initialized `VisitAuxHead` trained jointly from `step 0`, **all three** visit-local auxiliary arms (`A1`, `A2`, `A3`) degraded `Nanbeige4.3-3B` relative to ordinary terminal SFT (`A0`), with no advantage for BPD-selected site `[13, 1]` over generic all-visit or shuffled site `[10, 2]`. Shifted loop depth (`num_loops=3`) collapsed to `0.0%` on all four arms (fixed-clock training specialization).
- **Do NOT open `heldout_projects` or `confirm`.** Do not tune `aux_weight` on `dev_pilot`. Any follow-up (e.g., two-stage frozen-head warmup or weaker auxiliary weight / trajectory-protection-only KL anchor) requires a separate preregistration on fresh dev roots.
