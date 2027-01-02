# BD-EXIT-02 Preregistration (Locked BEFORE Held-Out `test` Execution)

- **Locked at (UTC):** `2027-01-02T00:25:16.738878+00:00`
- **Upstream pins:**
  - `#487 @ 8641085c3c850d8402c48dc44a5883b71abe843e14a7` (`runner_487_orig.py` SHA-256 `df8b32b513674dc51eee3244a781ff7dd7851da7b9decbe3b04895bdcc686673`)
  - `#488 @ 185f80c21aeda5d7dd7707b38324577a873ed820` (`runner_488_orig.py` SHA-256 `288ac6860144f6bd5782fe4e093f1726b016758afa9ca13d7fa5c502ab9d5042`)
  - Checkpoint mirror `AlephFunk/qwen-gimme-02-30m-checkpoints @ 051b3bacec69efaff875b9889216bba679101d5b` (zero extra training, BF16, zero paid compute).
- **Firewall:** `sealed_reads = 0`, fresh seed band `2027910001..2027960048` disjoint from `#487`, `#488`, and all sealed reserves.
- **Splits:** `train` = `96` roots / `192` plays (`02561f102f9322eff7fee1b556c806c9cab589111410dc069cdc23496b433b59`), `cal` = `72` roots / `144` plays (`ea559afaaef929d3ab0859608026ef1a117b99b8e07a7fac17c6441ec5883481`), `test` (UNTOUCHED) = `120` roots / `240` plays (`f9789e4423842c130afa13d1a18a5befe312819ede3f33fbe702490419eaeb99`).

## Frozen Policy Digests (Calibrated on `train`/`cal` ONLY)

| File | `bundle_sha256` | `cal` full acc | `tuned_margin@ni_2pp` (FLOP sav / acc) | `jvp_flux_6@ni_2pp` (FLOP sav / acc) | `margin_sel_jvp@ni_2pp` (FLOP sav / acc) |
|---|---|---:|---|---|---|
| `frozen_30m_q2_ord_typed.json` | `dda3d60df41fc8ab06d553bc48d92134544ad63c4758a060ac4f8dd803474cbf` | 85.4% | +7.6% / 85.4% | +17.0% / 85.4% | +4.0% / 85.4% |
| `frozen_30m_q2_ord_native_prefix.json` | `ba1e99235db5d68c030a85acf5268b88302e9014e9cff40af17b79add9af04fc` | 85.4% | +0.2% / 85.4% | -1.4% / 85.4% | -10.3% / 85.4% |
| `frozen_30m_q1_ord_typed.json` | `40a53cdbd187c02052a6771c80779f2ca2519060b4be18eb8f57d8ad46eef416` | 84.0% | +10.4% / 84.7% | +7.7% / 84.0% | +6.9% / 82.6% |
| `frozen_30m_q1_ord_native_prefix.json` | `1960e4f8b3a2b2797f2d1fdd0c57053c9bd171c417a483e8ca36f6f75cbea589` | 84.0% | +2.6% / 83.3% | +1.7% / 84.0% | -0.7% / 84.7% |

## Train/Cal Competence & Parity Receipt Digests

- `receipts/parity_r487_vs_r488.json` SHA-256 `9915f2c6113c15fa547c9a0ba4fc167f696a0ffd8420d8df025a267e0ff98c3a` (Q2 max |Δlogit| `2.48e-05`, Q1 `1.72e-05`, 12/12 argmax match each).
- `receipts/train_cal_extract_30m_q2_ord.json` SHA-256 `a16c542a4aec154998efa2c092bd01fc1fd1aab0188d151c3a87136ca84aa010` (weights `947c2e5bcf074ef5`, `train` full `82.8%`, `cal` full `85.4%`).
- `receipts/train_cal_extract_30m_q1_ord.json` SHA-256 `0374554c5c051f149e10c25cd8359ba101dfb638d82af6b60aa154e9965eb839` (weights `00f03ac87a0ed24a`, `train` full `87.0%`, `cal` full `84.0%`).

## Decision Rules (Frozen Before Held-Out `test`)

- **Promotion (`PROMOTE` vs `KEEP_FULL_44V`):** ALL must hold on live online held-out `test` execution (paired with `full_44v` in the same session, rotating per-play order):
  1. `wall_savings_pct >= 20.0%` (mean CUDA-synced total wall time including every probe, cache capture, stage recompute, JVP, candidate `lm_head`, and host transfer)
  2. `delta_acc >= -0.02` (`<= 2 pp` loss vs `full_44v`)
  3. `paired_root_bootstrap_95ci_lower >= -0.02` (2,000-rep root-cluster bootstrap noninferiority vs `full_44v`)
  4. `worst_family_delta >= -0.05` across all 6 families
  5. `0.05 <= early_exit_rate <= 0.95` for adaptive controllers (prohibits trivial all-exit / all-continue)
- **Attribution & LSA Banking:**
  - Bank **typed scheduling** in LSA if fixed `typed` (`A→B→M→C`) beats matched-depth fixed `native_prefix` (`→C8`) by `>= +2.0 pp`.
  - Bank **JVP** separately if `jvp_flux_6` or `margin_sel_jvp` achieves `PROMOTE` AND beats `tuned_margin` by `> +0.5 pp` net wall-clock savings with `>= -0.5 pp` accuracy delta at the same schedule & operating point.
- **Online test crossing:** `runner ∈ {r487, r488}` × `schedule ∈ {typed, native_prefix}` × `arm ∈ {30m_q2_ord, 30m_q1_ord}`. Because `r488`'s verbatim unbatched 3-dir `forward_ad` JVP measures `460–811 ms/stage` (19–51× slower than `r487` FD6), `r488` `jvp_flux_6` / `margin_sel_jvp` run on a deterministic stratified subset (`first 4 roots/family = 48 plays`) while `full_44v`, fixed references, and `tuned_margin` run on all `240` plays on both runners; exact `n` is printed on every row. Operating points executed online: `save_12v` (matching `#487`'s 12v-saved / `~32–33v` region alongside fixed `32v` references) and `ni_2pp` (best `cal` noninferiority point).
