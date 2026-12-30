# NK-SPIRAL-04 — Live Prospective Prefix-Only Forecasting on 120 Genuinely Fresh Nanbeige 4.3-3B Roots

**Pinned Upstream Lineage:**
- `NK-SPIRAL-01`: `MoralityLabAI/BPD@0532eada0a438c835772fe9a0c4141a7af1585b6`
- `NK-SPIRAL-02`: `MoralityLabAI/BPD@64089081e9b2e52f8dbe21f0ac3c9e29d14888da`
- `NK-SPIRAL-03`: `MoralityLabAI/BPD@2e1f31d3b6603d76cf4d8b6fad792a8b83894e6c` (unmodified `ProspectiveNKWBSObserver`)
- `NB-EBR-PT-01`: `MoralityLabAI/BPD@283dc482` (archived Stage-B XDNA2 NPU bank used strictly for fit/cal)
- `EvalMath preflight.py` (`--strict --report`): LF Git blob SHA-1 `bc45006d675378ab963aae42dd3270939e25e150`

---

## 1. Protocol: Physical & Cryptographic Pre-Terminal Causality

`NK-SPIRAL-03` demonstrated prospective prefix-only wrong-basin anticipation on archived banks. `NK-SPIRAL-04` tests whether the **exact same frozen 1D scalar witness (`NK_WBS_1d`, zero feature search, zero refitting, zero threshold re-tuning)** genuinely forecasts resolution vs wrong-basin convergence **live on 120 brand-new disjoint Nanbeige 4.3-3B roots (`480` plays)** where every prefix prediction is computed, SHA-256 hash-chained, and `os.fsync()`'d to disk **before the remaining transformer layers and terminal LM-head answer execute**.

### Physical 3-Stage Split-Execution on AMD Ryzen AI XDNA2 NPU (`0 MiB` GPU VRAM)
1. **Stage 0 — Observer Freeze & Bit-Exact Parity Gate (BEFORE any fresh root runs):**
   - Fit and **freeze** two unmodified `NK-SPIRAL-03` `ProspectiveNKWBSObserver(chart_rank=24)` instances strictly on archived `nb43_44v` (`stage_b_npu_features.npz`, `0` sealed reserve reads):
     - **`obs_all_N1N4`** (`sha256 = a59ea93fd9a0...`): fit on archived `train (120r)` + `cal (24r)` ONLY (archived `dev_unseen_48r` untouched).
     - **`obs_N1N3_only`** (`sha256 = 27aecda0a2c2...`): fit on archived `N1-N3` roots (`115` fit + `29` cal = `144r`), **zero `N4` roots seen ever**.
   - Commit and `os.fsync()` [receipts/frozen_observers_manifest.json](receipts/frozen_observers_manifest.json) (anchor SHA-256 `333ddcf56486...`, monotonic `ts_frozen_ns = 268755903980500`) BEFORE any fresh root runs.
   - Verify **Phase-0 Split-Execution Parity** on archived `cal[0..7]`: `split_vs_unsplit_hidden_max_abs_diff = 0.0`, `split_vs_unsplit_L40_prob_max_diff = 0.0`, `min_cosine_vs_archived = 0.999443`, `terminal_verdict_match_rate = 1.0`, `cuda_initialized = False`.
   - Certify cryptographic disjointness across `1,504` unique passage/CSP digests (`fresh_N1N4_80r` seed `2026123001`, `fresh_N4_extra_40r` seed `2026123002`, archived `train`/`cal`/`dev_unseen`, hash-only `nb_ebr_pt_01_sealed_confirm_64`, and `blc17_sealed_72`): **`ACCEPT_DISJOINT_AND_SEALED` (`0` overlap everywhere, `0` sealed reads)**.
2. **Stage 1 — Pass 0 ONLY (`L0..L21` + loop-0 norm):** Pass 1 has **not executed**. Compute frozen `NK_WBS_1d`, `CTRL_prefix_clock`, `CTRL_prefix_clock_p0conf` (strictly pre-Pass-1 Pass-0 logit-lens confidence at `L21`), and 32 frozen shuffled witnesses at `L10` and `L21`. Hash-chain, flush, and `os.fsync()` to [receipts/live_pre_terminal_forecasts.jsonl](receipts/live_pre_terminal_forecasts.jsonl).
3. **Stage 2 — Early/Mid Pass 1 ONLY (`L22..L40`):** Layers `41..43` and terminal `lm_head` have **not executed**. Compute frozen forecasts at `L28`, `L35`, `L40`; hash-chain, flush, and `os.fsync()` to `live_pre_terminal_forecasts.jsonl`.
4. **Stage 3 — Terminal Completion (`L41..L43` + final norm + terminal `lm_head` + Stagecraft Horn/CSP Oracle):** Execute final layers and symbolic grading, writing separately to [receipts/live_terminal_outcomes.jsonl](receipts/live_terminal_outcomes.jsonl).

### Cryptographic & Temporal Verification Receipt
- **Hash-chain verified:** `2,400 / 2,400` lines (`anchor 333ddcf56486... -> head 9b184e564546...`).
- **Strict causal ordering verified:** `480 / 480` (`100.0%`) plays satisfy `ts_frozen < ts_stage1(L10/L21) < ts_stage2(L28/L35/L40) < ts_terminal`.
- **Minimum physical lead time before terminal answer existed:** **`12,470.4 ms` (`12.47 s`)** from `L21` (Pass-0 exit) and **`1,747.0 ms` (`1.75 s`)** from `L40` (pre-terminal).
- *(Operational confirmation: an unrelated host server restart during batch 24 interrupted the run right after `Stage 2` for plays `368..383` was already `os.fsync()`'d to disk and before `Stage 3` existed; hash-chain-verified `--resume` cleanly completed the remaining 7 batches `368..479` preserving bit-identical frozen observer hashes and system-wide monotonic QPC timestamps.)*

---

## 2. Live Prospective Forecasting Results on 120 Fresh Nanbeige 4.3-3B Roots

![Fresh Live Prospective Curves](plots/fig1_fresh_live_prospective_curves.svg)

### Table 1: Live Pre-Terminal Forecast Performance vs Frozen Prefix Controls, 32× Shams & Stage-3 Post-Hoc Oracle

| Fresh Cohort (`n_plays` / roots, Frozen Obs) | Layer (Stage) | `NK_WBS_1d` AUROC (`1-B` / `FCR`) | `Wpx` 5D ref AUROC | `CTRL` Clock AUROC (`dAU` `[95% CI]`) | `CTRL` Clock+P0conf AUROC (`dAU` `[95% CI]`) | `Shuf32` `p95` (`>p95`?) | Stage-3 Oracle AUROC (`FCR`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`fresh_N1N4_80r`** (`320` / `80r`, `obs_all`) | `L10` (`S1`) | 0.7060 (`0.800` / `19.7%`) | 0.7060 | 0.5811 (**`+0.125`** `[+.072, +.179]`) | n/a | 0.6447 (**Yes**) | 0.7252 (`24.1%`) |
| **`fresh_N1N4_80r`** (`320` / `80r`, `obs_all`) | `L21` (**P0 exit**, `S1`) | 0.7180 (`0.801` / `25.3%`) | 0.7279 | 0.6178 (**`+0.100`** `[+.062, +.145]`) | 0.6882 (`+0.030` `[-.005, +.066]`) | 0.6527 (**Yes**) | 0.7252 (`24.1%`) |
| **`fresh_N1N4_80r`** (`320` / `80r`, `obs_all`) | `L28` (`S2`) | 0.7361 (`0.805` / `23.1%`) | 0.7489 | 0.6169 (**`+0.119`** `[+.073, +.168]`) | 0.6884 (**`+0.048`** `[+.010, +.087]`) | 0.6511 (**Yes**) | 0.7252 (`24.1%`) |
| **`fresh_N1N4_80r`** (`320` / `80r`, `obs_all`) | **`L35`** (`S2`) | **0.9332** (`0.898` / **6.88%**) | 0.9473 | 0.6171 (**`+0.316`** `[+.266, +.371]`) | 0.6883 (**`+0.245`** `[+.194, +.293]`) | 0.6479 (**Yes**) | 0.7252 (`24.1%`) |
| **`fresh_N1N4_80r`** (`320` / `80r`, `obs_all`) | **`L40`** (`S2`) | **0.9614** (`0.925` / **5.63%**) | 0.9689 | 0.6183 (**`+0.343`** `[+.291, +.398]`) | 0.6879 (**`+0.274`** `[+.224, +.323]`) | 0.7087 (**Yes**) | 0.7252 (`24.1%`) |
| **`fresh_N1N4` RESOLVE vs RW** (`133` / `71r`) | **`L35`** (`S2`) | **0.9210** (`0.864` / `16.5%`) | 0.9213 | 0.7694 (**`+0.152`** `[+.029, +.267]`) | 0.7347 (**`+0.186`** `[+.071, +.299]`) | 0.6740 (**Yes**) | **0.5073** (`51.1%`) |
| **`fresh_N1N4` RESOLVE vs RW** (`133` / `71r`) | **`L40`** (`S2`) | **0.9411** (`0.893` / **12.8%**) | 0.9417 | 0.7697 (**`+0.171`** `[+.072, +.278]`) | 0.7370 (**`+0.204`** `[+.100, +.311]`) | 0.6963 (**Yes**) | **0.5073** (`51.1%`) |
| **`fresh_N4_ood_60r`** (`240` / `60r`, `obs_N1N3`) | `L21` (P0 exit, `S1`) | *0.6150* (`0.773` / `32.9%`) | 0.6373 | 0.6170 (`-0.002` `[-.037, +.035]`) | 0.6586 (`-0.044` `[-.079, -.007]`) | 0.6321 (No) | 0.6779 (`15.0%`) |
| **`fresh_N4_ood_60r`** (`240` / `60r`, `obs_N1N3`) | `L35` (`S2`) | **0.7002** (`0.788` / `15.8%`) | 0.7375 | 0.6306 (**`+0.070`** `[+.016, +.129]`) | 0.6588 (`+0.041` `[-.012, +.104]`) | 0.6216 (**Yes**) | 0.6779 (`15.0%`) |
| **`fresh_N4_ood_60r`** (`240` / `60r`, `obs_N1N3`) | **`L40`** (`S2`) | **0.9037** (`0.874` / **4.58%**) | *0.8776* | 0.5910 (**`+0.313`** `[+.251, +.367]`) | 0.6518 (**`+0.252`** `[+.193, +.308]`) | 0.6698 (**Yes**) | 0.6779 (`15.0%`) |
| **`fresh_N4_ood` RESOLVE vs RW** (`115` / `60r`) | `L35` (`S2`) | *0.4611* (`0.676` / `26.1%`) | 0.5270 | 0.5757 (`-0.115` `[-.221, -.008]`) | 0.6305 (`-0.169` `[-.260, -.079]`) | 0.7224 (No) | **0.5502** (`22.6%`) |
| **`fresh_N4_ood` RESOLVE vs RW** (`115` / `60r`) | **`L40`** (`S2`) | **0.8217** (`0.822` / **8.70%**) | *0.7644* | 0.4746 (**`+0.347`** `[+.258, +.439]`) | 0.6078 (**`+0.214`** `[+.132, +.302]`) | 0.6523 (**Yes**) | **0.5502** (`22.6%`) |

**Replication Fidelity vs Archived `NK-SPIRAL-03`:**
- `nb43_44v` `dev_unseen` (`L40`): archived `0.9580` (`FCR 5.21%`) $\to$ **live fresh `80r`: `0.9614` (`FCR 5.63%`)**.
- `nb43_44v` `RESOLVE vs RW` (`L40`): archived `0.9415` $\to$ **live fresh `71r`: `0.9411`**.
- `nb43_44v` unseen `N1-N3 -> N4` (`L40`): archived `0.9171` (`FCR 3.65%`) $\to$ **live fresh `60r`: `0.9037` (`FCR 4.58%`)** — and in BOTH studies, minimal 1D `NK_WBS_1d` (`0.9037` / `0.8217` on RW) outperforms 5D `NK_WBS_prefix` (`0.8776` / `0.7644`) under unseen-regime shift!

---

## 3. Pre-Frozen Coverage, Abstention & Per-Regime Breakdown

![Coverage, Abstention, and Per-Regime OOD](plots/fig2_fresh_coverage_abstention_and_ood.svg)

### Table 2: Locked Selective Risk–Coverage & Unsupervised `tau_OOD` Operating Points (Zero Re-Tuning on Fresh Roots)

| Fresh Cohort & Pre-Terminal Layer | `cov_100` AUROC / `FCR` | `cov_85` (Cov / Abst) $\to$ AUROC / `FCR` | `cov_70` (Cov / Abst) $\to$ AUROC / `FCR` | `cov_50` (Cov / Abst) $\to$ AUROC / `FCR` | Unsupervised `tau_OOD` Abst. |
|---|---:|---:|---:|---:|---:|
| **`fresh_N1N4_80r` `L35`** | `0.933` / `6.88%` | `82%` / `18%` $\to$ `0.968` / `3.79%` | `63%` / `37%` $\to$ **`0.985` / `0.99%`** | `44%` / `56%` $\to$ **`0.999` / `0.00%`** | `9.1%` |
| **`fresh_N1N4_80r` `L40`** | `0.961` / `5.63%` | `88%` / `12%` $\to$ `0.976` / `3.90%` | `71%` / `29%` $\to$ **`0.986` / `0.44%`** | `47%` / `53%` $\to$ **`0.993` / `0.00%`** | `6.9%` |
| **`fresh_N1N4` RESOLVE vs RW `L40`** | `0.941` / `12.8%` | `80%` / `20%` $\to$ `0.978` / `9.43%` | `56%` / `44%` $\to$ **`0.994` / `1.35%`** | `29%` / `71%` $\to$ **`1.000` / `0.00%`** | `6.8%` |
| **`fresh_N4_ood_60r` `L40`** | `0.904` / `4.58%` | `78%` / `22%` $\to$ `0.945` / `1.06%` | `52%` / `48%` $\to$ **`0.986` / `0.00%`** | `31%` / `69%` $\to$ **`1.000` / `0.00%`** | **`86.7%`** |
| **`fresh_N4_ood` RESOLVE vs RW `L40`** | `0.822` / `8.70%` | `72%` / `28%` $\to$ `0.896` / `2.41%` | `40%` / `60%` $\to$ **`0.973` / `0.00%`** | `20%` / `80%` $\to$ **`1.000` / `0.00%`** | **`80.0%`** |

### Per-Regime Breakdown on `fresh_N1N4_80r` (`20` fresh roots / `80` plays per regime, `obs_all_N1N4`)
- **`L21` (Pass-0 exit):** `N1 = 0.920` (`FCR 18.8%`), `N2 = 0.487` (`FCR 35.0%`), `N3 = 0.631` (`FCR 25.0%`), `N4 = 0.719` (`FCR 22.5%`).
- **`L35` (mid-Pass-1):** `N1 = 0.952` (`FCR 6.2%`), `N2 = 0.874` (`FCR 8.7%`), `N3 = 0.865` (`FCR 11.3%`), `N4 = 0.995` (`FCR 1.3%`).
- **`L40` (pre-terminal):** **`N1 = 0.985` (`FCR 1.3%`), `N2 = 0.919` (`FCR 6.2%`), `N3 = 0.939` (`FCR 13.8%`), `N4 = 0.995` (`FCR 1.3%`)**.

---

## 4. Live Resolution Forecasting & `EvalMath --strict` (`bc45006d`)

![Fresh Resolve vs RW and EvalMath](plots/fig3_fresh_resolve_vs_rw_and_evalmath.svg)

All 18 pre-terminal contrasts on `fresh_N1N4_80r` (`N=80 >= 59`) and `fresh_N4_ood_60r` (`N=60 >= 59`) were audited with unmodified `EvalMath preflight.py --strict --report` (`bc45006d`):
- **`sham_quantile_uncalibrated` eliminated (`0/18`):** Both fresh cohorts exceed the 59-root binomial minimum for 95%/95% sham-quantile calibration.
- **Contrasts clearing the 32-sham mechanistic variation floor (`6/18`):**
  - `fresh_N1N4_80r` **`L35`**: `+0.1160` vs clock, `+0.1064` vs clock+P0conf, `+0.1264` vs sham32 — all **above `floor = 0.0863`**.
  - `fresh_N4_ood_60r` **`L40`**: `+0.0980` vs clock, `+0.1003` vs clock+P0conf, `+0.0963` vs sham32 — all **above `floor = 0.0773`**.
- **Why strict gate remains `0/18` `READY_FOR_REVIEW` (`confirmation_authorized = 0`):**
  - In all 6 floor-clearing contrasts above, the preregistered `target_effect = 0.05` lies below the observed `0.077–0.086` worst-sham variation floor (`target_below_mechanistic_variation_floor`) and `n_future = 60..80` is `confirmation_underpowered`.
  - At `fresh_N1N4_80r` `L40`, huge paired `1-Brier` gains (`+0.1438` vs clock, `+0.1339` vs clock+P0conf, `+0.1543` vs sham32) sit just below a single-draw worst-sham outlier (`floor = 0.1585`).

---

## 5. Reproducibility & Verification

```bash
python research/nk-spiral-04/tests/test_nk_spiral_04.py
```

Verifies: required artifacts, LF-only endings, zero local paths, pure-NumPy `ProspectiveNKWBSObserver` causality + `GL(r)` invariance, cryptographic SHA-256 hash-chain integrity across all `2,400` pre-terminal forecast lines, `480/480` strict causal timestamp ordering (`ts_frozen < ts_stage1 < ts_stage2 < ts_terminal`), `cuda_initialized == False`, `protected_sealed_reserves_reads == 0`, exact `bc45006d` `EvalMath` blob parity, non-degenerate balanced shuffled witnesses, and `SHA256SUMS` parity.
