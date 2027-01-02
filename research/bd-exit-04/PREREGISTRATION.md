# BD-EXIT-04 Preregistration — Cheap Stopping Head (#493) + Caterpillar Boundary Reuse (#491) + Multi-Token Decode

Committed and pushed **BEFORE** executing a single forward pass on `fresh04_st_test` or `fresh04_mt_test`.

## 1. Pinned Upstream Lineage & Mechanism
- **Upstream components combined:**
  - Typed `A->B->M->C` loop scheduling banked in [`LoopedTransformers` #519](https://github.com/MoralityLabAI/LoopedTransformers/pull/519) (`7dd71e22`) from [BPD #492](https://github.com/MoralityLabAI/BPD/pull/492) (`087f6005`).
  - Cheap hidden-state stopping head (`[h_k, dh_k, traj_k]`, zero online JVP) from [BPD #493](https://github.com/MoralityLabAI/BPD/pull/493) (`86228c57`).
  - Per-layer Caterpillar cached residual reuse (`h += alpha_v * cached_delta[phys]`) from [BPD #491](https://github.com/MoralityLabAI/BPD/pull/491) (`2bf1f2d1`).
- **Selective extra visits & `M4_1`-protected multi-token decode:** Difficult cases run to full `44v` exact depth. Single-token uses the full typed reuse ladder (`24v..44v` on Q1; `28v..44v` on Q2). Multi-token autoregressive JSON decode uses the `M4_1`-protected ladder (`32v/36v/40v/44v`, preserving final memory readout `M4_1` `v32..35` exact while reusing `A4_1..A4_3` and selectively `B4_1`) with matched `\n\n`-position prefill stopping heads trained strictly on `mt_train` (`48r/96p`) and calibrated on `mt_cal` (`36r/72p`).
- **Checkpoints (zero base-weight modification):** `AlephFunk/qwen-gimme-02-30m-checkpoints @ 051b3bacec69efaff875b9889216bba679101d5b` (`30m_q1_ord`, `30m_q2_ord`), native `Qwen3_5ForCausalLM` BF16 runner (`0.00e+00` hook parity) with `VisitIndexedHybridCache`.
- **Fresh disjoint held-out cohorts (`sealed_reads = 0`, all prior bands `#487`/`#488`/`#491`/`#492`/`#493` forbidden):**
  - `fresh04_st_test`: `120` brand-new roots (`240` plays, 6 balanced families, brand-new `sc_*` entity pool), SHA-256 `0344baaa8b07cd023fb4ee5d87972ef8f7ada6d270b339816caa0193e8049757`.
  - `fresh04_mt_test`: `90` brand-new roots (`180` unforced full multi-token JSON greedy generations across `mt_kv_recall`, `mt_kv_early_prior`, `mt_logic_dep`), SHA-256 `bd1046427caf295bd947c9d0d3acfec6fe6cf365dd443937cf012b7f9364315f`.
  - Seed band: `2028110001..2028190030`.

## 2. Frozen Stopping+Reuse Bundles (SHA-256 Locked)

| Arm | ST / MT Reuse Mode | Bundle SHA-256 | Weights `.npz` SHA-256 | Size | ST `cal` 44v | MT `cal` 44v Exact JSON |
|---|---|---|---|---:|---:|---:|
| `30m_q1_ord` | `reuse_a` / `reuse_a` | `783201c3b81951f7c4280836f28ba2bb91d0d376a6eb8736fa43ea3805cb2c26` | `360253830aa02ec4d676b84e965fdcf28a65d5fe30a11a7775dd1af370aef82f` | `1.02 MB` | `84.0%` | `68.1%` |
| `30m_q2_ord` | `reuse_a` / `reuse_a` | `65a819c73beea15c11c7776af12f0f36fc7b427d4a5be7a01a68814209ab09d6` | `4adac950aa2986671b04c1a30b258b37a1188c538d6c261e44429f131b0be21a` | `0.88 MB` | `86.1%` | `84.7%` |

## 3. Frozen 1-Parameter Thresholds (`st_cal` & `mt_cal` previews)

### `30m_q1_ord` (`st=reuse_a`, `mt=reuse_a`)
| Controller | ST `gate_ni_2pp` `tau` | ST `cal` V (Sav%) | ST `cal` Acc (Δ/WF) | ST `@25%` `tau` (Acc) | MT `mt_gate` `tau` | MT `cal` V (Sav%) | MT `cal` Exact (Δ/WF) |
|---|---:|---|---|---|---:|---|---|
| `resid_norm_reuse` | `0.8978` | 34.67 (21.2%) | 87.5% (+3.5/-4.2) | `0.8832` (86.1%) | `0.8493` (`@15%: 0.1814`) | 43.33 (1.5%) | 66.7% (-1.4/-4.2; `@15%`: 52.8%) |
| `stop_head_jvp_reuse` | `0.7767` | 31.58 (28.2%) | 86.8% (+2.8/-4.2) | `0.8484` (87.5%) | `0.8000` (`@15%: 0.2963`) | 43.50 (1.1%) | 66.7% (-1.4/-4.2; `@15%`: 52.8%) |
| `stop_head_reuse` | `0.9291` | 32.92 (25.2%) | 86.8% (+2.8/-4.2) | `0.9312` (86.8%) | `0.4860` (`@15%: 0.2950`) | 40.22 (8.6%) | 72.2% (+4.2/-12.5; `@15%`: 52.8%) |
| `stop_head_reuse_bpd` | `0.9292` | 32.92 (25.2%) | 86.8% (+2.8/-4.2) | `0.9314` (86.8%) | `0.4859` (`@15%: 0.2950`) | 40.22 (8.6%) | 72.2% (+4.2/-12.5; `@15%`: 52.8%) |
| `stop_head_skip` | `0.9669` | 39.44 (10.4%) | 84.7% (+0.7/-4.2) | `0.7482` (80.6%) | `1.0100` (`@15%: 0.1916`) | 44.00 (0.0%) | 68.1% (+0.0/+0.0; `@15%`: 54.2%) |
| `tuned_margin_reuse` | `0.9803` | 43.06 (2.1%) | 83.3% (-0.7/-4.2) | `0.8941` (84.7%) | — | — | — |

### `30m_q2_ord` (`st=reuse_a`, `mt=reuse_a`)
| Controller | ST `gate_ni_2pp` `tau` | ST `cal` V (Sav%) | ST `cal` Acc (Δ/WF) | ST `@25%` `tau` (Acc) | MT `mt_gate` `tau` | MT `cal` V (Sav%) | MT `cal` Exact (Δ/WF) |
|---|---:|---|---|---|---:|---|---|
| `resid_norm_reuse` | `0.8839` | 43.00 (2.3%) | 85.4% (-0.7/-4.2) | `0.7927` (72.9%) | `1.0100` (`@15%: 0.6529`) | 44.00 (0.0%) | 84.7% (+0.0/+0.0; `@15%`: 73.6%) |
| `stop_head_jvp_reuse` | `0.7958` | 32.69 (25.7%) | 86.8% (+0.7/-4.2) | `0.8214` (86.8%) | `0.7788` (`@15%: 0.6489`) | 43.67 (0.8%) | 83.3% (-1.4/-4.2; `@15%`: 73.6%) |
| `stop_head_reuse` | `0.8038` | 32.31 (26.6%) | 86.1% (+0.0/-4.2) | `0.8673` (86.8%) | `0.8323` (`@15%: 0.6842`) | 43.50 (1.1%) | 83.3% (-1.4/-4.2; `@15%`: 70.8%) |
| `stop_head_reuse_bpd` | `0.8039` | 32.31 (26.6%) | 86.1% (+0.0/-4.2) | `0.8671` (86.8%) | `0.8323` (`@15%: 0.6841`) | 43.50 (1.1%) | 83.3% (-1.4/-4.2; `@15%`: 70.8%) |
| `stop_head_skip` | `0.2994` | 29.39 (33.2%) | 84.7% (-1.4/-4.2) | `0.8945` (87.5%) | `0.7165` (`@15%: 0.7359`) | 36.44 (17.2%) | 83.3% (-1.4/-4.2; `@15%`: 83.3%) |
| `tuned_margin_reuse` | `0.8399` | 38.64 (12.2%) | 84.7% (-1.4/-4.2) | `0.6646` (74.3%) | — | — | — |

## 4. Exact Same Latency / Accuracy Deployment Promotion Gate (Both Single-Token & Multi-Token)
A controller promotes over `full_44v` ONLY IF on the fresh held-out cohort it satisfies ALL of:
1. Live CUDA-synchronized warm wall-clock savings `>= 20.0%` vs paired `full_44v`,
2. Exact accuracy loss `<= 2.0 pp` (`delta >= -0.02`; full all-field exact JSON match on multi-token decode!),
3. Paired 2,000-rep root-cluster bootstrap 95% CI lower bound `>= -2.0 pp`,
4. Worst-family regression `>= -5.0 pp`,
5. Non-trivial early-exit rate in `[5%, 95%]`.
Otherwise the deployment baseline remains **`KEEP_FULL_44V`**.
