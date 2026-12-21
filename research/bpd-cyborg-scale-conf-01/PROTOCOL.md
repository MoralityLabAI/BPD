# BPD-CYBORG-SCALE-CONF-01 Protocol: Sealed Confirmation of Wider Cyclic Cyborg Regimes (`A2_depth3_d16` & `A3_depth5_d16`)

**Status:** Frozen pre-readout sealed confirmation preregistration (committed strictly prior to training or evaluating any confirmation seed in `[3101..3164]` or `[3201..3264]`).
**Parent lineage:** Stacked strictly on `BPD-CYBORG-SCALE-01` (`#435`, commit `4c65caea40faffeec5a7a97c7c7275066df6ca82`). Zero modifications to `research/bpd-cyborg-01/`, `research/bpd-cyborg-02/`, `research/bpd-cyborg-03/`, `research/bpd-cyborg-04/` (`#434`, banked separately as-is), `research/bpd-cyborg-scale-01/`, `research/lean_mechinterp/lvmi02/`, or any other directory.
**Evidence boundary:** `evidence_status = "sealed_confirmation_cohort"`, `heldout_sealed = true`, `confirmation_authorized = true`.

---

## 1. Scope & Explicit Exclusions

This sealed confirmation tests **only** the two wider cyclic (`Z_4`, `d_model = 16`, `d_ff = 48`, `48D` persistent bundle) regimes that cleared `5/5` gates (`PASS_ALL_S1_S5`) in `BPD-CYBORG-SCALE-01` (`#435`):

1. **`A2_depth3_d16`:** `Z_4`, `D = 3` visits (`V2, V3` replaced; `2/3` visits in `all_replaced`), `d_model = 16`, `d_ff = 48` (`48D` bundle, `384` calibrated ints), `steps = 2400`.
2. **`A3_depth5_d16`:** `Z_4`, `D = 5` visits (`V2, V3, V4, V5` replaced; `4/5 = 80%` visits in `all_replaced`), `d_model = 16`, `d_ff = 48` (`48D` bundle, `768` calibrated ints), `steps = 3600`.

**Explicitly excluded from this confirmation:**
- `A1_depth5_d8` (`PARTIAL 2/5` in `#435`; not confirmed here).
- Non-abelian `B_S3_depth3_d16` (`PARTIAL 4/5` in `#435`; remains separate unconfirmed fresh development evidence only).

---

## 2. Disjoint Sealed Cohorts, Sample Size & Power Disclosure

| Regime | Reused `#435` Fit Roots (Frozen, Read-Only) | Sealed Confirmation Seeds (`n = 64`, Full ITT) | Persistent Bundle | Calibrated Ints (`(D-1) × K × d_b`) | Primary `N_cal` (Sens.) |
|---|---|---|---|---:|---|
| `A2_depth3_d16` | `[1911..1918]` (`n = 8`) | **`[3101..3164]`** (`n = 64`) | `48D` | `384` | `16` (`8, 16, 32`) |
| `A3_depth5_d16` | `[1921..1928]` (`n = 8`) | **`[3201..3264]`** (`n = 64`) | `48D` | `768` | `16` (`8, 16, 32`) |

**Strict seed disjointness:** `[3101..3164]` and `[3201..3264]` are disjoint from each other and from ALL prior cohorts:
- `LVMI-02` `transport_fit`: `[10..17]`
- `#428` / `CYBORG-01` exposed: `[101..112]`
- `#430` / `CYBORG-02` dev: `[301..364]`
- `#431` / `CYBORG-03` dev: `[401..464]`
- `#434` / `CYBORG-04` sealed confirmation: `[501..756]`
- `#435` discarded pre-freeze smoke seeds: `[991..996]`
- `#435` fit roots: `[1901..1928]` (`1901..1908`, `1911..1918`, `1921..1928`) and `[2901..2908]`
- `#435` dev roots: `[1001..1032]`, `[1101..1132]`, `[1201..1232]`, `[2001..2032]`

**Honest power disclosure for `n = 64` per regime:**
- `n = 64 >= 59` clears `EvalMath@64108859`'s `sham_quantile_uncalibrated` gate (`q = 0.95`, `confidence = 0.95`, since `0.95^59 < 0.05`).
- In `#435` (`n = 32` dev pilot), every core mechanism contrast (`v2_cal_vs_max_wrong_rules`, `vD_cal_vs_max_wrong_rules`, `vD_cal_vs_maxsham`) required only **`7` worlds** for 80% power in both `A2` and `A3`, so `n = 64` massively over-powers all core mechanism contrasts against non-isomorphic wrong rules and exact-`L2²` matched shams.
- Conversely, the zero-calibration `vs_shared` baseline contrasts were estimated at **`764` worlds** (`A2 v3_cal_vs_shared`, `#435` effect `+44.92 pp`) and **`544` worlds** (`A3 v5_cal_vs_shared`, `#435` effect `+16.02 pp`) for 80% power under `EvalMath@64108859`. Accordingly, `n = 64` **does NOT claim 80% pre-registered power on `vs_shared`**; `SC2` (`vs_shared` gain, Holm `p`, rescue rate, exact-`0%` count) is evaluated strictly as-registered and reported with exact bootstrap CIs and Holm-adjusted sign-test `p`-values.

---

## 3. Exact Reuse of Frozen `#435` Artifacts (Zero Refitting)

No fit root is retrained and no shared centroid/prototype is refitted. All confirmation roots reuse the exact read-only artifacts committed in `BPD-CYBORG-SCALE-01` (`#435`, `4c65caea40faffeec5a7a97c7c7275066df6ca82`), asserted by SHA-256 prior to evaluation:

- `research/bpd-cyborg-scale-01/scale_tasks.py`: `a00a3a9b9974b69f21950188921a3bcd6e7f728858b6b025cbcaba6271434283`
- `research/bpd-cyborg-scale-01/scale_interface.py`: `7830d9646800855bef4cc259d86d90c8a671f9d623abfa5224214b5a9db1c2b0`
- `research/bpd-cyborg-scale-01/results/fitted_shared/A2_depth3_d16_shared.json`: `a97fedcf93e7b85f402aacf7af57279b5e8d4774194a2fead0027e3e0956f899`
- `research/bpd-cyborg-scale-01/results/fitted_shared/A3_depth5_d16_shared.json`: `950a0121d57286af7a62e66d99c5275fa985b2a6e5768bdc9fadde0c56698734`

Training hyperparameters (`steps`, `lr = 0.015`, `aux_weight = 1.0`, `iit_weight = 2.0`, `clean_batch_size = 128`, `v1_iit_batch_size = 96`, `gradient_clip_norm = 2.0`, `reversible_sample_prob = 0.85`, float64 STE `scale = 64`), per-root independent initialization/RNG/clipping/AdamW, `N_cal = 16` (sensitivity `8, 32`) unlabeled `TRANSPORT_FIT_OPS` chained calibration (`op_chain_default = "fixed"` `REF0`, `0` `DEV_OPS`, `0` oracle labels, `0` readout-head queries), `full_bundle` replacement (`0%` complement leakage, Token 2 zeroed), non-isomorphic wrong-rule tables (`swap_ops`, `row_shift`), `4` state derangements, and `4` exact integer `L2²`-matched coordinate derangements are **100% identical** to `#435`.

**Zero-peeking execution rule:** All `128` confirmation models (`64` `A2` + `64` `A3`, trained in independent `32`-seed chunks with incremental per-seed JSON saves for reset/power-cap resilience) must finish training with `0`-mismatch exact-integer parity and `max_sum_abs < 2^53` **before** any confirmation evaluation runs. Zero drops, zero seed substitutions, full ITT.

---

## 4. Frozen Confirmation Gates (`SC1–SC6`, Mirroring `#435` `S1–S5` Verbatim — Zero Loosening)

Evaluated independently per regime (`A2_depth3_d16`, `A3_depth5_d16`):

- **`SC1` (Full-bundle preservation, reset safety & counterfactual takeover at `V2` and `VD`):** `rev_sim >= 90.0%`, `rst_sim >= 95.0%`, `rst_c2w <= 5.0%`, CF opposite-state `rev_sim >= 90.0%`, CF `same_state_c2w <= 5.0%` at both `V2` and `VD`.
- **`SC2` (Failure rescue & gain over zero-cal shared baseline at `VD`):** `cal_vD - shared_vD >= +15.0 pp` (Holm `p < 0.05`), rescues `>= 75.0%` of `shared_vD < 90%` roots to `>= 90%`, and exact-`0%` roots at `VD` `<= 1` (out of `64`). *(Note: `<= 1` is preserved verbatim from `#435`'s `n = 32` gate — strictly tighter per capita at `n = 64`!)*
- **`SC3` (Non-isomorphic algorithmic necessity & matched-dose shams at `V2` and `VD`):** Beats `max(swap_ops, row_shift)`, `max_permuted_proto`, and `max_matched_sham` by `>= +50.0 pp` at both `V2` and `VD` (Holm `p < 0.001` vs `max_wrong_rules` at both visits; exact `L2²` dose match verified).
- **`SC4` (Simultaneous `all_replaced` depth-chain stability — `2/3` in `A2`, `4/5 = 80%` in `A3`):** `all_replaced rev_sim >= 90.0%`, `rst_sim >= 95.0%`, `rst_c2w <= 5.0%`, and beats `all_replaced max_wrong_rules` by `>= +50.0 pp`.
- **`SC5` (Amortized CPU E2E speedup at `N = 1,000` trajectories INCL. calibration & `48D` encoder):**
  - `A2_depth3_d16` (`D = 3`): single-visit `V2, V3 >= 1.25×` AND `all_replaced` (`2/3`) `>= 2.00×`.
  - `A3_depth5_d16` (`D = 5`): single-visit `V2, V5 >= 1.15×` AND `all_replaced` (`4/5`) `>= 3.00×`.
- **`SC6` (Pinned `EvalMath@64108859 --report --strict` integrity):** Exact SHA-256 `9b6ce098facb1265b067866a8b9d42902f2f6f85993e23963db9d362016af602`, run with truthful confirmation inputs (`heldout_sealed = true`, `pilot_from_development_only = false`, `confirm_units_planned = 64`, `units_independent = true`). Raw strict exit code **`2`** is preserved verbatim (`evalmath_preflight.py@64108859` is a development-pilot-only planner that unconditionally emits `development_pilot_unverified` when `pilot_from_development_only = false`, matching `#434` `C6`). No input is falsified.
