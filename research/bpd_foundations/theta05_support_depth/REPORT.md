# BPD-THETA-05 · Support-Size Scaling vs Zero-Edit Recurrence-Depth Halting

**Headline result across `11` cached converged roots (`4` frontier + `7` dev post-hoc, zero base retraining):**
- **Part B (zero-edit label-free exact Sudoku-validity halting) clears `+10 pp` with `0.00 pp` corruption:** `sudoku_valid_rmax24` reaches **`+10.01 pp`** (`9.55` mean steps) and `sudoku_valid_rmax32` reaches **`+10.30 pp`** (`11.59` mean steps, **`11/11` roots strictly positive**: `+7.03` to `+17.19 pp`), with **`0.00 pp`** repair and clean corruption and **`+1.07 pp`** clean accuracy gain (`5.02` clean steps).
- **Part A (16× support scaling, strictly disjoint from `base_train` and queries) reduces overfitting but stays `< +5 pp`:** `attn_projs` at `n_adapt = 1024` (`68` boards: `20` `adapt_support` + `48` `donor_fit`), `dose = 0.03`, `40` steps lifts clean-safe transfer from `+1.92 pp` (`n=64`) to **`+4.83 pp`** (`10/11` roots positive, `0.99 pp` clean corr, `fit_d = +7.74 pp`, `2/11` roots `≥ +10 pp`). `sudoku_valid_rmax32` beats it on **`10/11` roots** (mean **`+5.469 pp`**).
- **No-verifier baseline (`prob_tau99_rmax16`):** **`+6.46 pp`** repair (`7.46` steps, `1.85 pp` repair corr) and **`-0.28 pp`** clean (`1.14 pp` clean corr).

- Branch: `research/bpd-theta05-support-and-depth` (from THETA-04 `daffc1702d96bf11e88f56115c411ec56e1b6744`; `theta03` and `theta04` unmodified)
- Receipt SHA-256: `8e7a00b61da5b26db1870c53bbad40508a5085f4163773253fdf9604c2b425e6`
- Diagnostic pilot only (`diagnostic_only: true`, `sealed_cohorts_touched: false`, `confirmation_authorized: false`)
- Hardware: RTX 3050 via `vramorama` (lease `b9bed6d3`), `79 °C` soft / `≤ 74 °C` resume / `84.5 °C` hard (`max_temp_c = 80.0 °C`, `max_vram_used_mib = 263.0 MiB`, `peak_tree_private_gb = 2.759 GB`, `min_host_avail_gb = 8.394 GiB`, `21` cooldowns / `656.903s`, `elapsed_s = 1,553.89s`).
- Scope: strictly isolated from `MoralityLabAI/BPD`'s pre-existing dependency/Dependabot alerts.

## Part A — Support-Size & Clean-Weight Scaling (`n = 11`, `bs = 64`, `lr = 0.015`)

Zero solution-board or puzzle overlap with `base_train` (`180`), `clean_query` (`20`), or `repair_query` (`20`) asserted per root from `payload["board_partition"]`:

| Site | `n_adapt` (boards) | `dose` | Steps | `cw` | `fit_d` (pp) | `q_d` mean (pp) | median (pp) | Clean corr (pp) | `≥ +10 pp` safe |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `inj_proj` | `64` (`20`) | `0.03` | 40 | 1 | `+15.06` | `+0.99` | `+0.78` | `1.21` | `0/11` |
| `inj_proj` | `256` (`20`) | `0.03` | 40 | 1 | `+5.97` | `+2.77` | `+3.12` | `0.92` | `0/11` |
| `inj_proj` | `512` (`68`) | `0.03` | 40 | 1 | `+5.40` | `+1.21` | `-0.78` | `1.06` | `0/11` |
| `inj_proj` | `1024` (`68`) | `0.03` | 40 | 1 | `+2.91` | `+2.63` | `+1.56` | `0.99` | `0/11` |
| `attn_projs` | `64` (`20`) | `0.03` | 40 | 1 | `+29.26` | `+1.92` | `+2.34` | `1.99` | `0/11` |
| `attn_projs` | `256` (`20`) | `0.03` | 40 | 1 | `+16.12` | `+1.92` | `+1.56` | `1.85` | `1/11` |
| `attn_projs` | `512` (`68`) | `0.03` | 40 | 1 | `+10.51` | `+4.26` | `+3.91` | `1.63` | `2/11` |
| **`attn_projs`** | **`1024` (`68`)** | **`0.03`** | **40** | **1** | **`+7.74`** | **`+4.83`** | **`+3.12`** | **`0.99`** | **`2/11`** |
| `attn_projs` | `1024` (`68`) | `0.10` | 40 | 1 | `+8.59` | `+1.35` | `+0.00` | `2.70` | `1/11` |
| `attn_projs` | `1024` (`68`) | `0.10` | 40 | 4 | — | `-0.92` | `-1.56` | `3.41` | `0/11` |
| `attn_projs` | `1024` (`68`) | `0.10` | 80 | 1 | — | `+1.56` | `+2.34` | `3.27` | `1/11` |
| `all_core` | `64` (`20`) | `0.03` | 40 | 1 | `+32.53` | `+1.21` | `+0.78` | `3.98` | `0/11` |
| `all_core` | `512` (`68`) | `0.03` | 40 | 1 | `+8.74` | `+2.49` | `+3.12` | `3.62` | `1/11` |
| `all_core` | `1024` (`68`) | `0.03` | 40 | 1 | `+9.16` | `+3.27` | `+3.91` | `2.56` | `2/11` |
| `all_core` | `1024` (`68`) | `0.10` | 40 | 1 | `+3.20` | `-4.76` | `-2.34` | `5.75` | `0/11` |
| `all_core` | `1024` (`68`) | `0.10` | 40 | 4 | — | `-10.01` | `-10.94` | `7.10` | `0/11` |

Full 44-config table (including `dose ∈ {0.10, 0.20}` for all `n_adapt`) is in [theta05_pilot_receipt.json](receipts/theta05_pilot_receipt.json). Increasing `n_adapt` from `64` (`20` boards) to `1024` (`68` boards) genuinely closes the `fit_d → q_d` memorization gap (`+29.26 → +1.92` vs `+7.74 → +4.83` for `attn_projs@0.03`), and `dose=0.03` consistently dominates `0.10` and `0.20`. Raising `clean_weight` to `4.0` at `dose=0.10` did not rescue `all_core` or `attn_projs`.

## Part B — Zero-Edit Recurrence Depth & Adaptive Halting (`n = 11`)

### Fixed-Depth Curve (zero weight edits)

| `r` | Repair exact | Δ repair (pp) | Repair CE | Clean exact | Clean corr (pp) | Contraction |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | `0.0249` | `-62.00` | `0.5340` | `0.3331` | `62.29` | `1.0000` |
| 2 | `0.3111` | `-33.38` | `0.2548` | `0.8331` | `12.64` | `0.8302` |
| 3 | `0.5547` | `-9.02` | `0.1634` | `0.9361` | `2.20` | `0.7373` |
| 4 (base) | `0.6449` | `+0.00` | `0.1645` | `0.9553` | `0.00` | `0.6996` |
| 5 | `0.6790` | `+3.41` | `0.1847` | `0.9567` | `0.21` | `0.6778` |
| 6 | `0.6918` | `+4.69` | `0.2072` | `0.9581` | `0.28` | `0.6638` |
| 8 | `0.7067` | `+6.18` | `0.2424` | `0.9546` | `0.71` | `0.6441` |
| 12 | `0.7095` | `+6.46` | `0.2740` | `0.9531` | `1.14` | `0.6198` |
| 16 | `0.7074` | `+6.25` | `0.2875` | `0.9474` | `1.63` | `0.6053` |
| 24 | `0.6875` | `+4.26` | `0.3041` | `0.9304` | `3.48` | `0.5879` |
| 32 | `0.6683` | `+2.34` | `0.3158` | `0.9070` | `5.68` | `0.5773` |

Fixed recurrence peaks at `r = 12` (`+6.46 pp`) then **drifts back down** by `r = 32` (`+2.34 pp`, `5.68 pp` clean corruption).

### Label-Free Adaptive Halting (zero weight edits)

| Policy | Rep exact | Δ rep (pp) | Rep steps | Rep halted | Rep corr (pp) | Cln exact | Δ cln (pp) | Cln steps | Cln corr (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `sudoku_valid_rmax8` | `0.7230` | **`+7.81`** | `5.30` | `0.703` | **`0.00`** | `0.9616` | `+0.64` | `4.17` | **`0.00`** |
| `sudoku_valid_rmax16` | `0.7408` | **`+9.59`** | `7.47` | `0.735` | **`0.00`** | `0.9645` | `+0.92` | `4.46` | **`0.00`** |
| `sudoku_valid_rmax24` | `0.7450` | **`+10.01`** | `9.55` | `0.741` | **`0.00`** | `0.9659` | `+1.07` | `4.75` | **`0.00`** |
| **`sudoku_valid_rmax32`** | **`0.7479`** | **`+10.30`** | **`11.59`** | **`0.745`** | **`0.00`** | **`0.9659`** | **`+1.07`** | **`5.02`** | **`0.00`** |
| `prob_tau90_rmax16` | `0.6960` | `+5.11` | `5.57` | `0.949` | `1.07` | `0.9581` | `+0.28` | `4.20` | `0.36` |
| `prob_tau99_rmax16` | `0.7095` | `+6.46` | `7.46` | `0.831` | `1.85` | `0.9524` | `-0.28` | `4.60` | `1.14` |

`sudoku_valid_rmax32` beats the *best* fixed depth (`r = 12`) by **`+3.84 pp`** and fixed `r = 32` by **`+7.96 pp`** because it captures valid intermediate states before recurrent drift corrupts them.

## Part C — Composition (`n_adapt = 1024`, `dose = 0.10` + depth / halting)

| Adapted site (`dose=0.10`) | `r=4` Δ rep (cln corr) | `r=8` Δ rep (cln corr) | `r=16` Δ rep (cln corr) | `sudoku_valid_rmax16` Δ rep (rep corr / cln corr) |
|---|---:|---:|---:|---:|
| Zero-edit baseline | `+0.00` (`0.00`) | `+6.18` (`0.71`) | `+6.25` (`1.63`) | **`+9.59`** (`0.00` / `0.00`) |
| `attn_projs` | `+1.35` (`2.70`) | `+2.98` (`5.18`) | `-10.80` (`15.20`) | `+10.94` (`6.25` / `1.92`) |
| `all_core` | `-4.76` (`5.75`) | `-8.03` (`11.86`) | `-30.33` (`35.94`) | `+2.84` (`12.93` / `4.26`) |

Weight edits at `dose = 0.10` destabilize deeper rollout dynamics rather than stacking cleanly with depth.

## Honest Scope & Decision

- On uniquely solvable 4×4 Sudoku, exact constraint validity is equivalent to exact correctness, which explains why `sudoku_valid_rmax*` achieves `0.00 pp` corruption (monotone state capture). When no exact verifier exists, `prob_tau99_rmax16` (`+6.46 pp`, `1.14 pp` clean corr) gives the honest no-verifier benchmark.
- **Implication:** For recurrent reasoning models, **verifier-gated test-time compute (`+10.30 pp`, `0.00 pp` corr)** far outperforms local weight-edit adaptation (`+4.83 pp` even at `16×` support) — and does so with zero parameter updates. Any future weight-edit BPD work should target **learned halting / attention-only low-dose updates (`attn_projs@0.03`)** on a fresh sealed split, not `inj_proj@0.01` on `64` boards.

## Files

- [run_theta05_pilot.py](run_theta05_pilot.py)
- [theta05_pilot_receipt.json](receipts/theta05_pilot_receipt.json)
- [theta05_telemetry.jsonl](receipts/theta05_telemetry.jsonl)
